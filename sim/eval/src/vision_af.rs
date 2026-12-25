//! End-to-end closed-loop Core 3 `PersonHead-Nano` -> `SubjectHint` -> 2D AF benchmark.
//!
//! Zero-leakage contract:
//! - `PersonHead-Nano` receives strictly the raw full-frame `RGB8` pixels (using the frozen
//!   `DecodeConfig::DEFAULT` thresholds from `train/thresholds.json`).
//! - Ground-truth human bounding boxes are used strictly by the oracle inside `sim/eval` to
//!   synthesize deterministic foreground/torso/background metric depth planes for the 2D
//!   forward-optics renderer and to score anchor/focus accuracy.
//! - `AfController` receives strictly the rendered noisy 2D [`gr_af_core::AfObservation`] plus
//!   the optional pixel-derived [`SubjectHint`].

use crate::eval2d::{
    default_candidate_params_2d, evaluate_rgbd_split, load_verified_calibration, par_map_indexed,
    rgbd_trial_seed, run_rgbd_trial, PreparedRgbdScene, RgbdEvalConfig, RgbdEvalError,
    RgbdSplitReport, RgbdTrialOutcome, DEFAULT_RGBD_THREADS,
};
use crate::metrics::{summarize_at_aperture, Scorecard};
use crate::optimize::ObjectiveWeights;
use gr_af_core::{BaselineAfController, HybridAfController, SubjectHint, SubjectKind};
use gr_af_vision::decode::{decode, AfAnchorKind, AfTarget, DecodeConfig, DecodeResult};
use gr_af_vision::person_head::{forward, HeadOutputs, ModelError, PersonHeadArena, INPUT_BYTES};
use gr_af_vision::preprocess::{letterbox_rgb_to_ycbcr_i8, PreprocessError};
use gr_af_vision::weights::{OwnedPersonHeadWeights, Q7LoadError};
use gr_fw::{CameraModel, CameraSpec};
use gr_sim_camera::{
    CalibratedExposure, CorrelationMode, PatchGeometry, ReadNoiseMode, ReadoutScratch,
    SensorNoiseCalibration, DEFAULT_EV_LADDER, MAX_APERTURE_F, MIN_APERTURE_F,
};
use gr_sim_world::{
    build_planar_patch, ci_fixture_rgb8_64x64, fnv1a_64, load_ci_fixture_patch, load_png_rgb8,
    load_rgbd_scene_patch, DataManifest, DatasetSplit, HumanBox, HumanSceneEntry, ManifestError,
    PdafZoneTag, PlanarPatchInput, RgbdError, RgbdPatchData, RgbdSceneEntry,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Default path to our self-trained `PersonHead-Nano` v1 `GRPHQ7` weights.
pub const DEFAULT_VISION_WEIGHTS_PATH: &str = "af/vision/weights/person_head_nano_v1.q7";

/// Realistic head-to-torso depth offset (meters) when a scene contains head/face/eye boxes.
const HUMAN_TORSO_OFFSET_M: f64 = 0.20;

#[derive(Debug, Error)]
pub enum VisionAfError {
    #[error(transparent)]
    Eval(#[from] RgbdEvalError),
    #[error(transparent)]
    Manifest(#[from] ManifestError),
    #[error(transparent)]
    Rgbd(#[from] RgbdError),
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to load GRPHQ7 weights from {path}: {err:?}")]
    WeightsLoad { path: String, err: Q7LoadError },
    #[error("failed to validate PersonHead-Nano weights from {path}: {err:?}")]
    WeightsValidate { path: String, err: ModelError },
    #[error("PersonHead-Nano preprocess error on {id}: {err:?}")]
    Preprocess { id: String, err: PreprocessError },
    #[error("invalid vision-AF config: {0}")]
    InvalidConfig(&'static str),
}

/// Thread-safe `PersonHead-Nano` INT8 detector wrapping validated `GRPHQ7` weights and the
/// frozen `DecodeConfig::DEFAULT` thresholds (bit-exact with ARMv7-A NEON).
pub struct PersonHeadDetector {
    weights: Box<OwnedPersonHeadWeights>,
    weights_sha256: String,
    weights_bytes: usize,
    decode_cfg: DecodeConfig,
}

impl PersonHeadDetector {
    /// Loads and validates a `GRPHQ7` v1 `.q7` file from disk.
    pub fn load_q7(path: impl AsRef<Path>) -> Result<Self, VisionAfError> {
        let path = path.as_ref();
        let raw = fs::read(path).map_err(|source| VisionAfError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_q7_bytes(&raw, &path.display().to_string(), DecodeConfig::DEFAULT)
    }

    /// Loads and validates `GRPHQ7` v1 weights from an in-memory byte slice.
    pub fn from_q7_bytes(
        raw: &[u8],
        label: &str,
        decode_cfg: DecodeConfig,
    ) -> Result<Self, VisionAfError> {
        let mut owned = Box::new(OwnedPersonHeadWeights::new());
        owned
            .load_from_q7_bytes(raw)
            .map_err(|err| VisionAfError::WeightsLoad {
                path: label.to_owned(),
                err,
            })?;
        let view = owned.as_weights();
        view.validate()
            .map_err(|err| VisionAfError::WeightsValidate {
                path: label.to_owned(),
                err,
            })?;
        Ok(Self {
            weights: owned,
            weights_sha256: hex::encode(Sha256::digest(raw)),
            weights_bytes: raw.len(),
            decode_cfg,
        })
    }

    pub fn weights_sha256(&self) -> &str {
        &self.weights_sha256
    }

    pub fn weights_bytes(&self) -> usize {
        self.weights_bytes
    }

    pub fn decode_config(&self) -> DecodeConfig {
        self.decode_cfg
    }

    /// Runs `PersonHead-Nano` on an interleaved row-major `RGB8` frame (`width * height * 3`).
    pub fn detect_rgb8(
        &self,
        id: &str,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> Result<DecodeResult, VisionAfError> {
        let mut input = Box::new([0i8; INPUT_BYTES]);
        let lb = letterbox_rgb_to_ycbcr_i8(rgb, width, height, &mut input).map_err(|err| {
            VisionAfError::Preprocess {
                id: id.to_owned(),
                err,
            }
        })?;
        let view = self.weights.as_weights();
        let validated = view
            .validate()
            .expect("weights already validated in PersonHeadDetector constructor");
        let mut arena = Box::new(PersonHeadArena::new());
        let mut heads = Box::new(HeadOutputs::new());
        forward(validated, &input, &mut arena, &mut heads);
        Ok(decode(&heads, lb, self.decode_cfg))
    }
}

/// Converts a `PersonHead-Nano` [`AfTarget`] into a normalized [`SubjectHint`] projected against
/// `roi_bbox_norm` (zero ground-truth fields).
pub fn subject_hint_from_target(target: &AfTarget, roi_bbox_norm: [f64; 4]) -> SubjectHint {
    let q = |v: u16| f64::from(v) / 65_535.0;
    let kind = match target.anchor {
        AfAnchorKind::HeadEyePlane => SubjectKind::Head,
        AfAnchorKind::PersonUpperTorso => SubjectKind::Person,
    };
    SubjectHint {
        kind,
        bbox_norm: [
            q(target.box_x0_q16),
            q(target.box_y0_q16),
            q(target.box_x1_q16),
            q(target.box_y1_q16),
        ],
        anchor_norm: [q(target.x_q16), q(target.y_q16)],
        confidence: q(target.score_q16),
        roi_bbox_norm,
    }
}

fn is_head_category(cat: &str) -> bool {
    matches!(cat, "head" | "face" | "eye")
}

fn point_in_box(pt: [f64; 2], b: &HumanBox) -> bool {
    let [x0, y0, x1, y1] = b.bbox_xyxy_norm;
    pt[0] >= x0 && pt[0] <= x1 && pt[1] >= y0 && pt[1] <= y1
}

fn classify_anchor(pt: [f64; 2], boxes: &[HumanBox]) -> (bool, bool) {
    let on_head = boxes
        .iter()
        .any(|b| is_head_category(&b.category) && point_in_box(pt, b));
    let on_any = on_head || boxes.iter().any(|b| point_in_box(pt, b));
    (on_head, on_any)
}

/// Deterministic realistic street/portrait `(d_head_m, d_body_m, d_bg_m)` planes derived solely
/// from `scene_id` (independent of camera body, controller, and EV).
pub fn human_scene_depth_planes(scene_id: &str, has_head_box: bool) -> (f64, f64, f64) {
    let h0 = fnv1a_64(scene_id);
    let h1 = h0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xbf58_476d_1ce4_e5b9;
    let u0 = ((h0 >> 11) as f64) / ((1u64 << 53) as f64);
    let u1 = ((h1 >> 11) as f64) / ((1u64 << 53) as f64);
    let d_head = 1.2 + 1.3 * u0;
    let d_body = if has_head_box {
        d_head + HUMAN_TORSO_OFFSET_M
    } else {
        d_head
    };
    let d_bg = 5.0 + 5.0 * u1;
    (d_head, d_body, d_bg)
}

fn paint_box_depth(depth: &mut [f32], w: usize, h: usize, bbox_px: [u32; 4], val: f32) {
    let x0 = (bbox_px[0] as usize).min(w);
    let y0 = (bbox_px[1] as usize).min(h);
    let x1 = (bbox_px[2] as usize).min(w);
    let y1 = (bbox_px[3] as usize).min(h);
    for y in y0..y1 {
        let row = &mut depth[y * w..y * w + w];
        for slot in &mut row[x0..x1] {
            *slot = val;
        }
    }
}

/// Configuration for [`run_vision_af_benchmark`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionAfConfig {
    pub data_dir: PathBuf,
    pub weights_path: PathBuf,
    pub ev_ladder: Vec<f64>,
    pub aperture_f: f64,
    pub noise_mode: ReadNoiseMode,
    pub corr_mode: CorrelationMode,
    pub geom: PatchGeometry,
    pub base_seed: u64,
    pub threads: usize,
    /// When `false`, `locked_holdout` scenes (human & RGB-D) are never loaded or evaluated.
    pub eval_holdout: bool,
}

impl Default for VisionAfConfig {
    fn default() -> Self {
        Self {
            data_dir: PathBuf::from("data"),
            weights_path: PathBuf::from(DEFAULT_VISION_WEIGHTS_PATH),
            ev_ladder: DEFAULT_EV_LADDER.to_vec(),
            aperture_f: 2.8,
            noise_mode: ReadNoiseMode::OpticalBlack,
            corr_mode: CorrelationMode::Zncc,
            geom: PatchGeometry::default(),
            base_seed: 20_261_224,
            threads: DEFAULT_RGBD_THREADS,
            eval_holdout: true,
        }
    }
}

impl VisionAfConfig {
    fn as_rgbd_cfg(&self) -> RgbdEvalConfig {
        RgbdEvalConfig {
            data_dir: self.data_dir.clone(),
            ev_ladder: self.ev_ladder.clone(),
            aperture_f: self.aperture_f,
            noise_mode: self.noise_mode,
            corr_mode: self.corr_mode,
            geom: self.geom,
            base_seed: self.base_seed,
            optimizer_seed: self.base_seed,
            hill_climb_iters: 0,
            threads: self.threads,
            weights: ObjectiveWeights::default(),
            eval_holdout: self.eval_holdout,
        }
    }
}

/// ROI anchor placement counts on a human split (oracle-scored).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HumanAnchorStats {
    pub scenes: usize,
    pub triggered_scenes: usize,
    pub head_anchor_scenes: usize,
    pub person_anchor_scenes: usize,
    pub active_partial_mask_scenes: usize,
    pub trigger_rate: f64,
    pub center_on_head_or_face: usize,
    pub center_on_any_subject: usize,
    pub center_on_bg: usize,
    /// Active vision ROI center (falls back to `(0.5, 0.5)` when `af_target` is `None`).
    pub vision_on_head_or_face: usize,
    pub vision_on_any_subject: usize,
    pub vision_on_bg: usize,
    /// Counts strictly among scenes where `PersonHead-Nano` emitted `af_target = Some(_)`.
    pub vision_triggered_on_head_or_face: usize,
    pub vision_triggered_on_any_subject: usize,
    pub vision_triggered_on_bg: usize,
}

/// Per-body closed-loop human vision->AF comparison against center-contrast ROI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HumanVisionBodyReport {
    pub model: CameraModel,
    pub center_stock: RgbdSplitReport,
    pub center_stock_subject_plane_hit_1c: f64,
    pub center_candidate: RgbdSplitReport,
    pub center_candidate_subject_plane_hit_1c: f64,
    pub vision_candidate: RgbdSplitReport,
    pub vision_candidate_subject_plane_hit_1c: f64,
}

/// Closed-loop human vision->AF report for one split group (`train_val` or `locked_holdout`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HumanVisionSplitReport {
    pub split: String,
    pub anchors: HumanAnchorStats,
    pub bodies: Vec<HumanVisionBodyReport>,
}

/// Per-body non-human RGB-D regression check (`SubjectHint` disabled vs enabled).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NonHumanBodyReport {
    pub model: CameraModel,
    pub candidate_no_hint: Scorecard,
    pub candidate_with_hint: Scorecard,
    pub delta_hit_1c: f64,
    pub delta_false_lock: f64,
    pub delta_bg_grab: f64,
    pub delta_p50_ms: f64,
    pub delta_mean_reversals: f64,
    pub changed_trials: usize,
}

/// Non-human RGB-D false-trigger and zero-regression report for one split group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NonHumanSplitReport {
    pub split: String,
    pub scenes: usize,
    pub triggered_scenes: usize,
    pub trigger_rate: f64,
    pub roi_overlapping_triggers: usize,
    pub active_partial_mask_triggers: usize,
    pub triggered_scene_ids: Vec<String>,
    pub bodies: Vec<NonHumanBodyReport>,
}

/// Full deterministic closed-loop vision->AF benchmark report (excludes wall-clock timing).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionAfReport {
    pub split_lock_sha256: String,
    pub calibration_sha256: String,
    pub weights_sha256: String,
    pub weights_bytes: usize,
    pub backend: String,
    pub person_score_thr_q16: u16,
    pub head_score_thr_q16: u16,
    pub nms_iou_thr_q16: u16,
    pub aperture_f: f64,
    pub noise_mode: ReadNoiseMode,
    pub corr_mode: CorrelationMode,
    pub ev_ladder: Vec<f64>,
    pub base_seed: u64,
    pub human_train_val: HumanVisionSplitReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub human_locked_holdout: Option<HumanVisionSplitReport>,
    pub rgbd_non_human_train_val: NonHumanSplitReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rgbd_non_human_locked_holdout: Option<NonHumanSplitReport>,
}

struct LoadedHumanScene {
    center_patch: RgbdPatchData,
    vision_patch: RgbdPatchData,
    hint: Option<SubjectHint>,
    d_head_m: f64,
    d_body_m: f64,
    target: Option<AfTarget>,
    center_cls: (bool, bool),
    vision_cls: (bool, bool),
}

fn subject_plane_hit_rate(
    outcomes: &[RgbdTrialOutcome],
    scenes: &[LoadedHumanScene],
    n_evs: usize,
    spec: &CameraSpec,
    aperture_f: f64,
) -> f64 {
    if outcomes.is_empty() {
        return 0.0;
    }
    let coc = spec.optics.coc_crit_um;
    let mut hits = 0usize;
    for (idx, tr) in outcomes.iter().enumerate() {
        let sc = &scenes[idx / n_evs];
        let z_head = spec.optics.extension_um(sc.d_head_m);
        let z_body = spec.optics.extension_um(sc.d_body_m);
        let z = tr.outcome.final_optical_um;
        if (z - z_head).abs() / aperture_f <= coc || (z - z_body).abs() / aperture_f <= coc {
            hits += 1;
        }
    }
    (hits as f64) / (outcomes.len() as f64)
}

fn eval_human_split(
    label: &str,
    entries: &[&HumanSceneEntry],
    detector: &PersonHeadDetector,
    cal: &SensorNoiseCalibration,
    regime_tags: &[String],
    cfg: &VisionAfConfig,
) -> Result<HumanVisionSplitReport, VisionAfError> {
    let loaded_res = par_map_indexed(entries, cfg.threads, |_, entry| {
        let img_path = cfg.data_dir.join(&entry.image_path);
        let rgb = load_png_rgb8(&entry.id, &img_path, entry.width, entry.height)?;
        let w = entry.width as usize;
        let h = entry.height as usize;

        // Detector sees ONLY raw RGB8 pixels.
        let det = detector.detect_rgb8(&entry.id, &rgb, w, h)?;
        let target = det.af_target;
        let vision_center = target.map_or([0.5, 0.5], |t| {
            [f64::from(t.x_q16) / 65_535.0, f64::from(t.y_q16) / 65_535.0]
        });

        // Oracle-only deterministic depth planes for the 2D forward-optics renderer.
        let has_head = entry.boxes.iter().any(|b| is_head_category(&b.category));
        let (d_head_m, d_body_m, d_bg_m) = human_scene_depth_planes(&entry.id, has_head);
        let mut depth_m = vec![d_bg_m as f32; w * h];
        for b in &entry.boxes {
            if b.category == "person" {
                paint_box_depth(&mut depth_m, w, h, b.bbox_xyxy_px, d_body_m as f32);
            }
        }
        for b in &entry.boxes {
            if is_head_category(&b.category) {
                paint_box_depth(&mut depth_m, w, h, b.bbox_xyxy_px, d_head_m as f32);
            }
        }

        let center_patch = build_planar_patch(&PlanarPatchInput {
            id: &entry.id,
            dataset: &entry.dataset,
            split: Some(entry.split),
            rgb8: &rgb,
            depth_m: &depth_m,
            width: w,
            height: h,
            center_norm: [0.5, 0.5],
            geom: cfg.geom,
            pdaf_zone: entry.primary_pdaf_zone,
            subject_depth_m: d_head_m,
            bg_depth_m: Some(d_bg_m),
            regime_tags: &entry.regime_tags,
        });
        let vision_patch = if target.is_some() {
            build_planar_patch(&PlanarPatchInput {
                id: &entry.id,
                dataset: &entry.dataset,
                split: Some(entry.split),
                rgb8: &rgb,
                depth_m: &depth_m,
                width: w,
                height: h,
                center_norm: vision_center,
                geom: cfg.geom,
                pdaf_zone: entry.primary_pdaf_zone,
                subject_depth_m: d_head_m,
                bg_depth_m: Some(d_bg_m),
                regime_tags: &entry.regime_tags,
            })
        } else {
            center_patch.clone()
        };
        let hint = target.map(|t| subject_hint_from_target(&t, vision_patch.roi_bbox_norm));
        Ok::<_, VisionAfError>(LoadedHumanScene {
            center_patch,
            vision_patch,
            hint,
            d_head_m,
            d_body_m,
            target,
            center_cls: classify_anchor([0.5, 0.5], &entry.boxes),
            vision_cls: classify_anchor(vision_center, &entry.boxes),
        })
    });
    let loaded: Vec<LoadedHumanScene> = loaded_res.into_iter().collect::<Result<_, _>>()?;

    let mut anchors = HumanAnchorStats {
        scenes: loaded.len(),
        ..HumanAnchorStats::default()
    };
    for sc in &loaded {
        if sc.center_cls.0 {
            anchors.center_on_head_or_face += 1;
        }
        if sc.center_cls.1 {
            anchors.center_on_any_subject += 1;
        } else {
            anchors.center_on_bg += 1;
        }
        if sc.vision_cls.0 {
            anchors.vision_on_head_or_face += 1;
        }
        if sc.vision_cls.1 {
            anchors.vision_on_any_subject += 1;
        } else {
            anchors.vision_on_bg += 1;
        }
        if let Some(t) = sc.target {
            anchors.triggered_scenes += 1;
            match t.anchor {
                AfAnchorKind::HeadEyePlane => anchors.head_anchor_scenes += 1,
                AfAnchorKind::PersonUpperTorso => anchors.person_anchor_scenes += 1,
            }
            if sc.vision_cls.0 {
                anchors.vision_triggered_on_head_or_face += 1;
            }
            if sc.vision_cls.1 {
                anchors.vision_triggered_on_any_subject += 1;
            } else {
                anchors.vision_triggered_on_bg += 1;
            }
        }
        if sc.hint.is_some_and(|h| h.active_partial_mask() != 0) {
            anchors.active_partial_mask_scenes += 1;
        }
    }
    if anchors.scenes > 0 {
        anchors.trigger_rate = (anchors.triggered_scenes as f64) / (anchors.scenes as f64);
    }

    let rgbd_cfg = cfg.as_rgbd_cfg();
    let n_evs = cfg.ev_ladder.len();
    let ap = cfg.aperture_f.clamp(MIN_APERTURE_F, MAX_APERTURE_F);
    let mut bodies = Vec::with_capacity(CameraModel::ALL.len());
    for model in CameraModel::ALL {
        let spec = model.spec();
        let exposures: Vec<CalibratedExposure> = cfg
            .ev_ladder
            .iter()
            .map(|&ev| cal.exposure_for(&spec, ev, ap, cfg.noise_mode))
            .collect();
        let params = default_candidate_params_2d(&spec);
        let center_scenes = par_map_indexed(&loaded, cfg.threads, |_, sc| {
            PreparedRgbdScene::new(&sc.center_patch, &spec, ap)
        });
        let vision_scenes = par_map_indexed(&loaded, cfg.threads, |_, sc| {
            PreparedRgbdScene::new(&sc.vision_patch, &spec, ap).with_subject_hint(sc.hint)
        });

        let (center_stock, cs_out) = evaluate_rgbd_split(
            &center_scenes,
            &spec,
            &exposures,
            regime_tags,
            &rgbd_cfg,
            BaselineAfController::new,
        );
        let (center_candidate, cc_out) = evaluate_rgbd_split(
            &center_scenes,
            &spec,
            &exposures,
            regime_tags,
            &rgbd_cfg,
            || HybridAfController::new(params),
        );
        let (vision_candidate, vc_out) = evaluate_rgbd_split(
            &vision_scenes,
            &spec,
            &exposures,
            regime_tags,
            &rgbd_cfg,
            || HybridAfController::new(params),
        );

        bodies.push(HumanVisionBodyReport {
            model,
            center_stock_subject_plane_hit_1c: subject_plane_hit_rate(
                &cs_out, &loaded, n_evs, &spec, ap,
            ),
            center_stock,
            center_candidate_subject_plane_hit_1c: subject_plane_hit_rate(
                &cc_out, &loaded, n_evs, &spec, ap,
            ),
            center_candidate,
            vision_candidate_subject_plane_hit_1c: subject_plane_hit_rate(
                &vc_out, &loaded, n_evs, &spec, ap,
            ),
            vision_candidate,
        });
    }

    Ok(HumanVisionSplitReport {
        split: label.to_owned(),
        anchors,
        bodies,
    })
}

fn eval_non_human_rgbd_split(
    label: &str,
    entries: &[&RgbdSceneEntry],
    detector: &PersonHeadDetector,
    cal: &SensorNoiseCalibration,
    manifest: &DataManifest,
    cfg: &VisionAfConfig,
) -> Result<NonHumanSplitReport, VisionAfError> {
    let bounds = manifest.depth_validity_bounds_m;
    let loaded_res = par_map_indexed(entries, cfg.threads, |_, entry| {
        let img_path = cfg.data_dir.join(&entry.image_path);
        let rgb = load_png_rgb8(&entry.id, &img_path, entry.width, entry.height)?;
        let det =
            detector.detect_rgb8(&entry.id, &rgb, entry.width as usize, entry.height as usize)?;
        let patch = load_rgbd_scene_patch(&cfg.data_dir, entry, bounds, cfg.geom, false)?;
        let hint = det
            .af_target
            .map(|t| subject_hint_from_target(&t, patch.roi_bbox_norm));
        Ok::<_, VisionAfError>((patch, hint))
    });
    let loaded: Vec<(RgbdPatchData, Option<SubjectHint>)> =
        loaded_res.into_iter().collect::<Result<_, _>>()?;

    let mut triggered_scene_ids = Vec::new();
    let mut roi_overlapping_triggers = 0usize;
    let mut active_partial_mask_triggers = 0usize;
    for (patch, hint) in &loaded {
        if let Some(h) = hint {
            triggered_scene_ids.push(patch.id.clone());
            if h.tile_mask_3x3() != 0 {
                roi_overlapping_triggers += 1;
            }
            if h.active_partial_mask() != 0 {
                active_partial_mask_triggers += 1;
            }
        }
    }
    let triggered_scenes = triggered_scene_ids.len();
    let trigger_rate = if loaded.is_empty() {
        0.0
    } else {
        (triggered_scenes as f64) / (loaded.len() as f64)
    };

    let rgbd_cfg = cfg.as_rgbd_cfg();
    let ap = cfg.aperture_f.clamp(MIN_APERTURE_F, MAX_APERTURE_F);
    let mut bodies = Vec::with_capacity(CameraModel::ALL.len());
    for model in CameraModel::ALL {
        let spec = model.spec();
        let exposures: Vec<CalibratedExposure> = cfg
            .ev_ladder
            .iter()
            .map(|&ev| cal.exposure_for(&spec, ev, ap, cfg.noise_mode))
            .collect();
        let params = default_candidate_params_2d(&spec);
        let mut scenes = par_map_indexed(&loaded, cfg.threads, |_, (patch, _)| {
            PreparedRgbdScene::new(patch, &spec, ap)
        });
        let (no_hint_rep, no_hint_out) = evaluate_rgbd_split(
            &scenes,
            &spec,
            &exposures,
            &manifest.required_rgbd_regime_tags,
            &rgbd_cfg,
            || HybridAfController::new(params),
        );
        for (sc, (_, hint)) in scenes.iter_mut().zip(&loaded) {
            sc.subject_hint = *hint;
        }
        let (with_hint_rep, with_hint_out) = evaluate_rgbd_split(
            &scenes,
            &spec,
            &exposures,
            &manifest.required_rgbd_regime_tags,
            &rgbd_cfg,
            || HybridAfController::new(params),
        );
        let changed_trials = no_hint_out
            .iter()
            .zip(&with_hint_out)
            .filter(|(a, b)| a != b)
            .count();
        let a = no_hint_rep.overall;
        let b = with_hint_rep.overall;
        bodies.push(NonHumanBodyReport {
            model,
            delta_hit_1c: b.crit_coc.hit_rate_1_0_coc - a.crit_coc.hit_rate_1_0_coc,
            delta_false_lock: b.crit_coc.false_lock_rate - a.crit_coc.false_lock_rate,
            delta_bg_grab: b.crit_coc.background_grab_rate - a.crit_coc.background_grab_rate,
            delta_p50_ms: b.p50_time_ms - a.p50_time_ms,
            delta_mean_reversals: b.mean_reversals - a.mean_reversals,
            candidate_no_hint: a,
            candidate_with_hint: b,
            changed_trials,
        });
    }

    Ok(NonHumanSplitReport {
        split: label.to_owned(),
        scenes: loaded.len(),
        triggered_scenes,
        trigger_rate,
        roi_overlapping_triggers,
        active_partial_mask_triggers,
        triggered_scene_ids,
        bodies,
    })
}

/// Runs the deterministic closed-loop `PersonHead-Nano` -> `SubjectHint` -> 2D AF benchmark on
/// cached human scenes (vs center-contrast ROI) and non-human RGB-D scenes (false-trigger and
/// zero-regression check).
pub fn run_vision_af_benchmark(cfg: &VisionAfConfig) -> Result<VisionAfReport, VisionAfError> {
    if cfg.ev_ladder.is_empty() || cfg.ev_ladder.iter().any(|e| !e.is_finite()) {
        return Err(VisionAfError::InvalidConfig(
            "ev_ladder must be non-empty and finite",
        ));
    }
    if !(MIN_APERTURE_F..=MAX_APERTURE_F).contains(&cfg.aperture_f) {
        return Err(VisionAfError::InvalidConfig(
            "aperture_f must be in [2.8, 16.0]",
        ));
    }
    let manifest = DataManifest::load(cfg.data_dir.join("manifest.json"))?;
    let cal = load_verified_calibration(&cfg.data_dir, &manifest)?;
    let detector = PersonHeadDetector::load_q7(&cfg.weights_path)?;
    let dcfg = detector.decode_config();

    let human_tv_entries: Vec<_> = manifest
        .human_in_split(DatasetSplit::Train)
        .chain(manifest.human_in_split(DatasetSplit::Val))
        .collect();
    let human_train_val = eval_human_split(
        "train_val",
        &human_tv_entries,
        &detector,
        &cal,
        &manifest.required_human_regime_tags,
        cfg,
    )?;
    let human_locked_holdout = if cfg.eval_holdout {
        let entries: Vec<_> = manifest
            .human_in_split(DatasetSplit::LockedHoldout)
            .collect();
        Some(eval_human_split(
            "locked_holdout",
            &entries,
            &detector,
            &cal,
            &manifest.required_human_regime_tags,
            cfg,
        )?)
    } else {
        None
    };

    let rgbd_tv_entries: Vec<_> = manifest
        .rgbd_in_split(DatasetSplit::Train)
        .chain(manifest.rgbd_in_split(DatasetSplit::Val))
        .collect();
    let rgbd_non_human_train_val = eval_non_human_rgbd_split(
        "train_val",
        &rgbd_tv_entries,
        &detector,
        &cal,
        &manifest,
        cfg,
    )?;
    let rgbd_non_human_locked_holdout = if cfg.eval_holdout {
        let entries: Vec<_> = manifest
            .rgbd_in_split(DatasetSplit::LockedHoldout)
            .collect();
        Some(eval_non_human_rgbd_split(
            "locked_holdout",
            &entries,
            &detector,
            &cal,
            &manifest,
            cfg,
        )?)
    } else {
        None
    };

    Ok(VisionAfReport {
        split_lock_sha256: manifest.split_policy.split_lock_sha256,
        calibration_sha256: manifest.sensor_noise_calibration.sha256,
        weights_sha256: detector.weights_sha256().to_owned(),
        weights_bytes: detector.weights_bytes(),
        backend: gr_af_vision::active_backend().to_owned(),
        person_score_thr_q16: dcfg.person_score_thr_q16,
        head_score_thr_q16: dcfg.head_score_thr_q16,
        nms_iou_thr_q16: dcfg.nms_iou_thr_q16,
        aperture_f: cfg.aperture_f,
        noise_mode: cfg.noise_mode,
        corr_mode: cfg.corr_mode,
        ev_ladder: cfg.ev_ladder.clone(),
        base_seed: cfg.base_seed,
        human_train_val,
        human_locked_holdout,
        rgbd_non_human_train_val,
        rgbd_non_human_locked_holdout,
    })
}

/// Per-body offline zero-cache vision->AF fixture smoke result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionAfFixtureBody {
    pub model: CameraModel,
    pub fixture_candidate: Scorecard,
    pub synthetic_center_candidate: Scorecard,
    pub synthetic_hinted_candidate: Scorecard,
}

/// Offline zero-cache vision->AF smoke report exercising real `.q7` inference on
/// `fixture_smoke_64x64` plus a deterministic 2-plane off-center `SubjectHint` steering scene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionAfFixtureSmoke {
    pub fixture_id: String,
    pub weights_sha256: String,
    pub weights_bytes: usize,
    pub backend: String,
    pub fixture_detections: usize,
    pub fixture_triggered: bool,
    pub noise_mode: ReadNoiseMode,
    pub ev_ladder: Vec<f64>,
    pub bodies: Vec<VisionAfFixtureBody>,
}

/// Generates a deterministic broadband-textured `320x240` 2-plane synthetic scene with a
/// foreground subject box at `2.4 m` on the left (`[0.06, 0.20, 0.25, 0.70]`, `~61 px` wide so
/// the center 3/9 tiles stay clear of 26.1 mm f/2.8 defocused-edge background bleed and distinct
/// from the `2.0 m` snap distance) and a busy background at `7.0 m` everywhere else (including
/// frame center `(0.5, 0.5)`).
fn synthesize_offcenter_subject_scene() -> (Vec<u8>, Vec<f32>, usize, usize, [f64; 4]) {
    let (w, h) = (320usize, 240usize);
    let bbox = [0.06, 0.20, 0.25, 0.70];
    let mut rgb = vec![0u8; w * h * 3];
    let mut depth = vec![7.0f32; w * h];
    for y in 0..h {
        let ny = (y as f64 + 0.5) / (h as f64);
        for x in 0..w {
            let nx = (x as f64 + 0.5) / (w as f64);
            let mut v = (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (y as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            v = (v ^ (v >> 30)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let noise = ((v >> 56) as f64) / 255.0;
            let bar = 0.5 + 0.5 * ((x as f64 * 0.43).sin() * (y as f64 * 0.17).cos());
            let lum = (30.0 + 190.0 * (0.55 * bar + 0.45 * noise)).clamp(0.0, 255.0) as u8;
            let i = y * w + x;
            rgb[i * 3] = lum;
            rgb[i * 3 + 1] = lum;
            rgb[i * 3 + 2] = lum;
            if nx >= bbox[0] && nx <= bbox[2] && ny >= bbox[1] && ny <= bbox[3] {
                depth[i] = 2.4;
            }
        }
    }
    (rgb, depth, w, h, bbox)
}

/// Runs the offline zero-cache closed-loop vision->AF smoke check using real `.q7` weights.
pub fn run_vision_af_fixture_smoke(
    data_dir: &Path,
    weights_path: &Path,
    noise_mode: ReadNoiseMode,
) -> Result<VisionAfFixtureSmoke, VisionAfError> {
    let manifest = DataManifest::load(data_dir.join("manifest.json"))?;
    let cal = load_verified_calibration(data_dir, &manifest)?;
    let detector = PersonHeadDetector::load_q7(weights_path)?;

    let fx_rgb = ci_fixture_rgb8_64x64();
    let fx_det = detector.detect_rgb8(&manifest.ci_fixture.id, &fx_rgb, 64, 64)?;
    let fx_geom = PatchGeometry {
        roi_w: 48,
        roi_h: 48,
        ..PatchGeometry::default()
    };
    let fx_patch = load_ci_fixture_patch(&manifest, fx_geom)?;
    let fx_hint = fx_det
        .af_target
        .map(|t| subject_hint_from_target(&t, fx_patch.roi_bbox_norm));

    let (syn_rgb, syn_depth, sw, sh, syn_bbox) = synthesize_offcenter_subject_scene();
    let syn_geom = PatchGeometry::default();
    let tags = vec!["synthetic_offcenter_head".to_owned()];
    let syn_center = build_planar_patch(&PlanarPatchInput {
        id: "synthetic_offcenter_head",
        dataset: "synthetic",
        split: None,
        rgb8: &syn_rgb,
        depth_m: &syn_depth,
        width: sw,
        height: sh,
        center_norm: [0.5, 0.5],
        geom: syn_geom,
        pdaf_zone: PdafZoneTag::PdafCenterImx293,
        subject_depth_m: 2.4,
        bg_depth_m: Some(7.0),
        regime_tags: &tags,
    });
    let anchor = [
        0.5 * (syn_bbox[0] + syn_bbox[2]),
        syn_bbox[1] + 0.45 * (syn_bbox[3] - syn_bbox[1]),
    ];
    let syn_steered = build_planar_patch(&PlanarPatchInput {
        id: "synthetic_offcenter_head",
        dataset: "synthetic",
        split: None,
        rgb8: &syn_rgb,
        depth_m: &syn_depth,
        width: sw,
        height: sh,
        center_norm: anchor,
        geom: syn_geom,
        pdaf_zone: PdafZoneTag::PdafMidImx571Only,
        subject_depth_m: 2.4,
        bg_depth_m: Some(7.0),
        regime_tags: &tags,
    });
    let syn_hint = SubjectHint {
        kind: SubjectKind::Head,
        bbox_norm: syn_bbox,
        anchor_norm: anchor,
        confidence: 0.85,
        roi_bbox_norm: syn_steered.roi_bbox_norm,
    };

    let ev_ladder = vec![12.0, 2.0];
    let base_seed = 20_261_224;
    let mut bodies = Vec::with_capacity(CameraModel::ALL.len());
    for model in CameraModel::ALL {
        let spec = model.spec();
        let params = default_candidate_params_2d(&spec);
        let exposures: Vec<_> = ev_ladder
            .iter()
            .map(|&ev| cal.exposure_for(&spec, ev, 2.8, noise_mode))
            .collect();
        let run_one = |scene: &PreparedRgbdScene| -> Scorecard {
            let mut scratch = ReadoutScratch::default();
            let mut ctrl = HybridAfController::new(params);
            let outs: Vec<_> = exposures
                .iter()
                .enumerate()
                .map(|(ei, exp)| {
                    let seed = rgbd_trial_seed(base_seed, model, &scene.id, ei);
                    run_rgbd_trial(
                        scene,
                        &spec,
                        exp,
                        CorrelationMode::Zncc,
                        seed,
                        &mut scratch,
                        &mut ctrl,
                    )
                    .outcome
                })
                .collect();
            summarize_at_aperture(&spec, 2.8, &outs)
        };
        let fx_scene = PreparedRgbdScene::new(&fx_patch, &spec, 2.8).with_subject_hint(fx_hint);
        let sc_center = PreparedRgbdScene::new(&syn_center, &spec, 2.8);
        let sc_hinted =
            PreparedRgbdScene::new(&syn_steered, &spec, 2.8).with_subject_hint(Some(syn_hint));
        bodies.push(VisionAfFixtureBody {
            model,
            fixture_candidate: run_one(&fx_scene),
            synthetic_center_candidate: run_one(&sc_center),
            synthetic_hinted_candidate: run_one(&sc_hinted),
        });
    }

    Ok(VisionAfFixtureSmoke {
        fixture_id: manifest.ci_fixture.id,
        weights_sha256: detector.weights_sha256().to_owned(),
        weights_bytes: detector.weights_bytes(),
        backend: gr_af_vision::active_backend().to_owned(),
        fixture_detections: fx_det.len(),
        fixture_triggered: fx_det.af_target.is_some(),
        noise_mode,
        ev_ladder,
        bodies,
    })
}

/// Formats a concise Markdown scoreboard for [`VisionAfReport`].
pub fn format_vision_af_markdown(rep: &VisionAfReport) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "# Closed-Loop Vision -> AF Scoreboard (`PersonHead-Nano` v1)"
    );
    let _ = writeln!(
        s,
        "- weights: `{} B`, sha256 `{}` (backend `{}`)",
        rep.weights_bytes, rep.weights_sha256, rep.backend
    );
    let _ = writeln!(
        s,
        "- thresholds (Q16): person `{}`, head `{}`, nms `{}` | f/{:.1} | noise `{}` | EVs `{:?}`",
        rep.person_score_thr_q16,
        rep.head_score_thr_q16,
        rep.nms_iou_thr_q16,
        rep.aperture_f,
        rep.noise_mode.label(),
        rep.ev_ladder
    );
    for sp in std::iter::once(&rep.human_train_val).chain(rep.human_locked_holdout.as_ref()) {
        let a = &sp.anchors;
        let _ = writeln!(s, "\n## Human `{}` ({} scenes)", sp.split, a.scenes);
        let _ = writeln!(
            s,
            "- Triggers: `{}/{}` ({:.1}%, head `{}`, person `{}`, partial-3x3-mask `{}`)",
            a.triggered_scenes,
            a.scenes,
            a.trigger_rate * 100.0,
            a.head_anchor_scenes,
            a.person_anchor_scenes,
            a.active_partial_mask_scenes
        );
        let _ = writeln!(
            s,
            "- Anchor H/F: center `{}/{}` -> vision `{}/{}` (triggered `{}`); any subject: `{}/{}` -> `{}/{}`; BG: `{}/{}` -> `{}/{}`",
            a.center_on_head_or_face,
            a.scenes,
            a.vision_on_head_or_face,
            a.scenes,
            a.vision_triggered_on_head_or_face,
            a.center_on_any_subject,
            a.scenes,
            a.vision_on_any_subject,
            a.scenes,
            a.center_on_bg,
            a.scenes,
            a.vision_on_bg,
            a.scenes
        );
        let _ = writeln!(
            s,
            "\n| Body | Mode | N | Head <=1.0c | Subj <=1.0c | FL% | BG% | P50 ms | Rev μ | Viol |"
        );
        let _ = writeln!(s, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|");
        for b in &sp.bodies {
            for (mode, sc, subj) in [
                (
                    "center-stock",
                    &b.center_stock.overall,
                    b.center_stock_subject_plane_hit_1c,
                ),
                (
                    "center-cand",
                    &b.center_candidate.overall,
                    b.center_candidate_subject_plane_hit_1c,
                ),
                (
                    "vision-cand",
                    &b.vision_candidate.overall,
                    b.vision_candidate_subject_plane_hit_1c,
                ),
            ] {
                let _ = writeln!(
                    s,
                    "| {} | {} | {} | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.1} | {:.2} | {} |",
                    b.model.code(),
                    mode,
                    sc.trials,
                    sc.crit_coc.hit_rate_1_0_coc * 100.0,
                    subj * 100.0,
                    sc.crit_coc.false_lock_rate * 100.0,
                    sc.crit_coc.background_grab_rate * 100.0,
                    sc.p50_time_ms,
                    sc.mean_reversals,
                    sc.safety_violations
                );
            }
        }
    }
    for sp in std::iter::once(&rep.rgbd_non_human_train_val)
        .chain(rep.rgbd_non_human_locked_holdout.as_ref())
    {
        let _ = writeln!(
            s,
            "\n## Non-Human RGB-D `{}` ({} scenes)",
            sp.split, sp.scenes
        );
        let _ = writeln!(
            s,
            "- False triggers: `{}/{}` ({:.1}%), ROI-overlapping `{}`, active partial-3x3-mask `{}`",
            sp.triggered_scenes,
            sp.scenes,
            sp.trigger_rate * 100.0,
            sp.roi_overlapping_triggers,
            sp.active_partial_mask_triggers
        );
        let _ = writeln!(
            s,
            "\n| Body | <=1.0c (no->hint) | FL% (no->hint) | BG% (no->hint) | P50 ms (no->hint) | Changed |"
        );
        let _ = writeln!(s, "|---|---:|---:|---:|---:|---:|");
        for b in &sp.bodies {
            let _ = writeln!(
                s,
                "| {} | {:.1}% -> {:.1}% | {:.1}% -> {:.1}% | {:.1}% -> {:.1}% | {:.1} -> {:.1} | {}/{} |",
                b.model.code(),
                b.candidate_no_hint.crit_coc.hit_rate_1_0_coc * 100.0,
                b.candidate_with_hint.crit_coc.hit_rate_1_0_coc * 100.0,
                b.candidate_no_hint.crit_coc.false_lock_rate * 100.0,
                b.candidate_with_hint.crit_coc.false_lock_rate * 100.0,
                b.candidate_no_hint.crit_coc.background_grab_rate * 100.0,
                b.candidate_with_hint.crit_coc.background_grab_rate * 100.0,
                b.candidate_no_hint.p50_time_ms,
                b.candidate_with_hint.p50_time_ms,
                b.changed_trials,
                b.candidate_no_hint.trials
            );
        }
    }
    s
}
