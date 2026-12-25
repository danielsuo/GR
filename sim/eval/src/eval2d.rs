//! Closed-loop 2D real-image RGB-D forward-optics benchmark, strict 3-way
//! (`train` / `val` / `locked_holdout`) hill-climber, Markdown scoreboard formatter,
//! and diagnostic crop exporter.
//!
//! Determinism: every `(model, scene_id, ev_idx)` trial derives an independent seed, noiseless
//! rendered frames are cached per integer optical pulse with fresh shot + read noise drawn per
//! exposure, and parallel worker threads (default `4`) store results into fixed index order so
//! JSON/Markdown outputs are byte-identical regardless of thread count or scheduling.

use crate::metrics::{summarize_at_aperture, Scorecard, TrialOutcome};
use crate::optimize::{objective_score, ObjectiveWeights};
use gr_af_core::{
    AfCommand, AfController, AfStatus, BaselineAfController, ControllerContext, FocusLimiter,
    HybridAfController, HybridAfParams, MotorDir, SubjectHint,
};
use gr_fw::{CameraModel, CameraSpec};
use gr_sim_camera::{
    compute_cdaf_2d, correlate_1d_rows, roi_has_any_pdaf, sample_observation_2d,
    split_pupil_k_pd_um_per_px, CachedPatchRenderer, CalibratedExposure, CorrelationMode,
    LeadscrewPlant, NoiseCalibrationError, PatchGeometry, PdafZoneInput, PlantConfig,
    ReadNoiseMode, ReadoutParams, ReadoutScratch, SensorNoiseCalibration, SimRng,
    SubjectMtfReference, DEFAULT_EV_LADDER, DEFAULT_SHUTTER_LAG_MS, MAX_APERTURE_F, MIN_APERTURE_F,
};
use gr_sim_world::{
    fnv1a_64, linear_to_srgb_u8, load_ci_fixture_patch, load_rgbd_scene_patch, write_rgb_png,
    DataManifest, DatasetSplit, ManifestError, PdafZoneTag, RgbdError, RgbdPatchData, ScenarioKind,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use thiserror::Error;

/// Maximum controller iterations per 2D trial (matches `metrics::run_trial`).
const MAX_TRIAL_STEPS: usize = 96;
/// Default worker thread cap for parallel 2D rendering/evaluation.
pub const DEFAULT_RGBD_THREADS: usize = 4;

#[derive(Debug, Error)]
pub enum RgbdEvalError {
    #[error(transparent)]
    Manifest(#[from] ManifestError),
    #[error(transparent)]
    Noise(#[from] NoiseCalibrationError),
    #[error(transparent)]
    Rgbd(#[from] RgbdError),
    #[error("I/O error at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("calibration SHA-256 mismatch at {path}: expected {expected}, got {actual}")]
    CalibrationChecksumMismatch {
        path: String,
        expected: String,
        actual: String,
    },
    #[error("invalid 2D eval config: {0}")]
    InvalidConfig(&'static str),
}

pub(crate) fn load_verified_calibration(
    data_dir: &Path,
    manifest: &DataManifest,
) -> Result<SensorNoiseCalibration, RgbdEvalError> {
    let path = data_dir.join(&manifest.sensor_noise_calibration.path);
    let raw = fs::read(&path).map_err(|source| RgbdEvalError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let actual = hex::encode(Sha256::digest(&raw));
    if actual != manifest.sensor_noise_calibration.sha256 {
        return Err(RgbdEvalError::CalibrationChecksumMismatch {
            path: path.display().to_string(),
            expected: manifest.sensor_noise_calibration.sha256.clone(),
            actual,
        });
    }
    let text = std::str::from_utf8(&raw).map_err(|e| RgbdEvalError::Io {
        path: path.display().to_string(),
        source: std::io::Error::new(std::io::ErrorKind::InvalidData, e),
    })?;
    Ok(SensorNoiseCalibration::from_json_str(text)?)
}

/// Deterministic order-preserving parallel map using bounded `std::thread::scope` workers.
pub(crate) fn par_map_indexed<T, R, F>(items: &[T], threads: usize, f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &T) -> R + Sync,
{
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    let n_workers = threads.max(1).min(n);
    if n_workers == 1 {
        return items.iter().enumerate().map(|(i, x)| f(i, x)).collect();
    }
    let next = AtomicUsize::new(0);
    let mut chunks: Vec<Vec<(usize, R)>> = Vec::with_capacity(n_workers);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..n_workers)
            .map(|_| {
                let next = &next;
                let f = &f;
                scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        local.push((i, f(i, &items[i])));
                    }
                    local
                })
            })
            .collect();
        for h in handles {
            chunks.push(h.join().expect("worker thread panicked"));
        }
    });
    let mut slots: Vec<Option<R>> = (0..n).map(|_| None).collect();
    for chunk in chunks {
        for (i, r) in chunk {
            slots[i] = Some(r);
        }
    }
    slots
        .into_iter()
        .map(|s| s.expect("every index computed"))
        .collect()
}

/// Body-specific prepared 2D RGB-D scene with noiseless frame cache and in-focus MTF50 reference.
pub struct PreparedRgbdScene {
    pub id: String,
    pub dataset: String,
    pub split: Option<DatasetSplit>,
    pub roi_bbox_norm: [f64; 4],
    pub pdaf_zone: PdafZoneTag,
    pub regime_tags: Vec<String>,
    pub subject_depth_m: f64,
    pub bg_depth_m: Option<f64>,
    pub subject_z_um: f64,
    pub bg_z_um: Option<f64>,
    pub is_occluded_composite: bool,
    pub subject_rect_roi: [usize; 4],
    /// Optional pixel-derived Core 3 vision hint attached to every [`gr_af_core::AfObservation`].
    pub subject_hint: Option<SubjectHint>,
    pub renderer: CachedPatchRenderer,
    mtf_ref: SubjectMtfReference,
    mtf_cache: Mutex<HashMap<i32, f64>>,
}

impl PreparedRgbdScene {
    pub fn new(patch: &RgbdPatchData, spec: &CameraSpec, aperture_f: f64) -> Self {
        Self::new_with_um_per_pulse(patch, spec, aperture_f, spec.nominal_um_per_pulse())
    }

    pub fn new_with_um_per_pulse(
        patch: &RgbdPatchData,
        spec: &CameraSpec,
        aperture_f: f64,
        um_per_pulse: f64,
    ) -> Self {
        let ap = aperture_f.clamp(MIN_APERTURE_F, MAX_APERTURE_F);
        let layered = patch.build_layered_patch(spec.optics);
        let subject_z_um = spec.optics.extension_um(patch.subject_depth_m);
        let bg_z_um = patch.bg_depth_m.map(|d| spec.optics.extension_um(d));
        let ref_frame = layered.render_frame(subject_z_um, ap, false);
        let sigma0 = patch.geom.system_sigma_px(&spec.optics, ap);
        let mtf_ref = SubjectMtfReference::from_in_focus_full(
            &ref_frame.full,
            &patch.geom,
            patch.subject_rect_roi,
            sigma0,
        );
        let need_pdaf = roi_has_any_pdaf(spec, patch.roi_bbox_norm);
        let renderer = CachedPatchRenderer::new(layered, ap, um_per_pulse, need_pdaf);
        Self {
            id: patch.id.clone(),
            dataset: patch.dataset.clone(),
            split: patch.split,
            roi_bbox_norm: patch.roi_bbox_norm,
            pdaf_zone: patch.pdaf_zone,
            regime_tags: patch.regime_tags.clone(),
            subject_depth_m: patch.subject_depth_m,
            bg_depth_m: patch.bg_depth_m,
            subject_z_um,
            bg_z_um,
            is_occluded_composite: patch.is_occluded_composite,
            subject_rect_roi: patch.subject_rect_roi,
            subject_hint: None,
            renderer,
            mtf_ref,
            mtf_cache: Mutex::new(HashMap::new()),
        }
    }

    /// Attaches an optional pixel-derived Core 3 [`SubjectHint`] to this prepared scene.
    pub fn with_subject_hint(mut self, hint: Option<SubjectHint>) -> Self {
        self.subject_hint = hint;
        self
    }

    /// Cross-spectral rendered subject MTF50 retention ratio in `[0, 1]` at `optical_pulse`.
    pub fn mtf50_ratio_at_pulse(&self, optical_pulse: i32, blur_diameter_um: f64) -> f64 {
        if let Some(&hit) = self
            .mtf_cache
            .lock()
            .expect("mtf cache mutex poisoned")
            .get(&optical_pulse)
        {
            return hit;
        }
        let frame = self.renderer.frame_at_pulse(optical_pulse);
        let ratio = self
            .mtf_ref
            .measure(&frame.full, blur_diameter_um)
            .mtf50_ratio;
        self.mtf_cache
            .lock()
            .expect("mtf cache mutex poisoned")
            .insert(optical_pulse, ratio);
        ratio
    }
}

/// Deterministic 64-bit trial seed independent of thread scheduling and split ordering.
pub fn rgbd_trial_seed(base_seed: u64, model: CameraModel, scene_id: &str, ev_idx: usize) -> u64 {
    let mut x = base_seed
        ^ fnv1a_64(scene_id).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ fnv1a_64(model.code()).rotate_left(17)
        ^ ((ev_idx as u64).wrapping_add(1)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Per-trial 2D RGB-D oracle outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RgbdTrialOutcome {
    pub scene_id: String,
    pub ev: f64,
    pub initial_optical_um: f64,
    pub outcome: TrialOutcome,
}

/// Executes one deterministic closed-loop 2D real-image AF trial.
///
/// `macro_mode` is always `false` so subject depth is never leaked through `ControllerContext`.
pub fn run_rgbd_trial(
    scene: &PreparedRgbdScene,
    spec: &CameraSpec,
    exposure: &CalibratedExposure,
    corr_mode: CorrelationMode,
    seed: u64,
    scratch: &mut ReadoutScratch,
    controller: &mut dyn AfController,
) -> RgbdTrialOutcome {
    let mut rng = SimRng::from_seed(seed);
    let max_drift = if spec.lens.backlash_pulses >= 20 {
        4
    } else {
        2
    };
    let drift = rng.int_inclusive(-max_drift, max_drift);
    let plant_cfg = PlantConfig::from_spec(spec).with_backlash_drift(drift);
    let um_pp = plant_cfg.um_per_pulse;

    // 70% moderate defocus (60..320 um away from target), 30% cold-start across 0.45 m..inf.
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
    let max_p = i32::from(spec.lens.soft_max_pulse);
    let init_pulse = ((init_um / um_pp).round() as i32).clamp(0, max_p);
    let init_dir = if rng.uniform(0.0, 1.0) < 0.5 {
        MotorDir::Near
    } else {
        MotorDir::Far
    };

    let mut plant = LeadscrewPlant::new(plant_cfg, init_pulse, init_dir);
    let initial_optical_um = plant.optical_um();
    let ctx = ControllerContext {
        profile: *gr_sim_camera::profile_for_model(spec.model),
        um_per_pulse: um_pp,
        aperture_f: exposure.aperture_f,
        snap_distance_m: 2.0,
        macro_mode: false,
        shutter_lag_ms: DEFAULT_SHUTTER_LAG_MS,
        operating_knob: None,
    };
    controller.reset(&ctx);

    let geom = scene.renderer.patch().geom();
    let dt = exposure.tier.frame_dt_ms();
    let mut observe = |plant: &LeadscrewPlant, t_ms: f64, coadd: u8, rng: &mut SimRng| {
        let frame = scene.renderer.frame_at_pulse(plant.optical_pulse());
        let mut obs = sample_observation_2d(
            &frame,
            plant,
            &ReadoutParams {
                spec,
                geom,
                exposure,
                roi_bbox_norm: scene.roi_bbox_norm,
                timestamp_ms: t_ms,
                coadded_frames: coadd,
                corr_mode,
                gyro_rad_s: [0.0, 0.0],
            },
            scratch,
            rng,
        );
        obs.subject_hint = scene.subject_hint;
        obs
    };

    // Deliver 2 pre-half-press live-view preview frames identically to every controller.
    for k in [-2.0, -1.0] {
        let pre = observe(&plant, k * dt, 1, &mut rng);
        controller.observe_preview(&pre);
    }

    plant.advance_time_ms(dt);
    let mut obs = observe(&plant, plant.time_ms(), 1, &mut rng);
    let mut status = AfStatus::Failed;

    for _ in 0..MAX_TRIAL_STEPS {
        match controller.step(&obs) {
            AfCommand::MoveTo {
                target_pulse,
                max_pps,
                flyby,
            } => {
                plant.move_to(target_pulse, max_pps, flyby);
                plant.advance_time_ms(dt);
                obs = observe(&plant, plant.time_ms(), 1, &mut rng);
            }
            AfCommand::MoveVia {
                via_pulse,
                target_pulse,
                max_pps,
            } => {
                plant.move_to(via_pulse, max_pps, true);
                plant.move_to(target_pulse, max_pps, false);
                plant.advance_time_ms(dt);
                obs = observe(&plant, plant.time_ms(), 1, &mut rng);
            }
            AfCommand::Capture { frames } => {
                let k = frames.clamp(1, 8);
                plant.advance_time_ms(f64::from(k) * dt);
                obs = observe(&plant, plant.time_ms(), k, &mut rng);
            }
            AfCommand::Finish(s) => {
                status = s;
                break;
            }
            AfCommand::MoveAndFinish {
                via_pulse,
                target_pulse,
                max_pps,
                status: s,
            } => {
                if let Some(via) = via_pulse {
                    plant.move_to(via, max_pps, true);
                }
                plant.move_to(target_pulse, max_pps, false);
                status = s;
                break;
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

    RgbdTrialOutcome {
        scene_id: scene.id.clone(),
        ev: exposure.ev,
        initial_optical_um,
        outcome: TrialOutcome {
            seed,
            model: spec.model,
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
    }
}

/// Per-regime scorecard tagged by `manifest.required_rgbd_regime_tags`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaggedScorecard {
    pub regime: String,
    pub scenes: usize,
    pub scorecard: Scorecard,
}

/// Per-EV scorecard entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvScorecard {
    pub ev: f64,
    pub iso: u32,
    pub scorecard: Scorecard,
}

/// Full breakdown of one controller over one RGB-D split × EV ladder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RgbdSplitReport {
    pub scenes: usize,
    pub overall: Scorecard,
    pub per_ev: Vec<EvScorecard>,
    pub per_regime: Vec<TaggedScorecard>,
}

/// Configuration for [`run_rgbd_benchmark`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RgbdEvalConfig {
    pub data_dir: PathBuf,
    pub ev_ladder: Vec<f64>,
    pub aperture_f: f64,
    pub noise_mode: ReadNoiseMode,
    pub corr_mode: CorrelationMode,
    pub geom: PatchGeometry,
    pub base_seed: u64,
    pub optimizer_seed: u64,
    pub hill_climb_iters: usize,
    pub threads: usize,
    pub weights: ObjectiveWeights,
    /// When `false`, `locked_holdout` scenes are never loaded or evaluated.
    pub eval_holdout: bool,
}

impl Default for RgbdEvalConfig {
    fn default() -> Self {
        Self {
            data_dir: PathBuf::from("data"),
            ev_ladder: DEFAULT_EV_LADDER.to_vec(),
            aperture_f: 2.8,
            noise_mode: ReadNoiseMode::OpticalBlack,
            corr_mode: CorrelationMode::Zncc,
            geom: PatchGeometry::default(),
            base_seed: 20_261_224,
            optimizer_seed: 20_261_224,
            hill_climb_iters: 24,
            threads: DEFAULT_RGBD_THREADS,
            weights: ObjectiveWeights::default(),
            eval_holdout: true,
        }
    }
}

/// Default initial 2D `HybridAfParams` (uses `FocusLimiter::Full` so normal-mode close-up
/// scenes down to MFD are reachable without leaking `macro_mode`).
pub fn default_candidate_params_2d(spec: &CameraSpec) -> HybridAfParams {
    let mut p = HybridAfParams::for_profile(gr_sim_camera::profile_for_model(spec.model));
    p.limiter = FocusLimiter::Full;
    p.budget_ms = 900.0;
    p.clamped_for(gr_sim_camera::profile_for_model(spec.model))
}

/// Evaluates a controller factory across `scenes x exposures` in parallel (deterministic order).
pub fn evaluate_rgbd_split<C, F>(
    scenes: &[PreparedRgbdScene],
    spec: &CameraSpec,
    exposures: &[CalibratedExposure],
    regime_tags: &[String],
    cfg: &RgbdEvalConfig,
    make_ctrl: F,
) -> (RgbdSplitReport, Vec<RgbdTrialOutcome>)
where
    C: AfController,
    F: Fn() -> C + Sync,
{
    let ap = cfg.aperture_f.clamp(MIN_APERTURE_F, MAX_APERTURE_F);
    let per_scene = par_map_indexed(scenes, cfg.threads, |_, scene| {
        let mut scratch = ReadoutScratch::default();
        let mut ctrl = make_ctrl();
        let mut out = Vec::with_capacity(exposures.len());
        for (ei, exp) in exposures.iter().enumerate() {
            let seed = rgbd_trial_seed(cfg.base_seed, spec.model, &scene.id, ei);
            out.push(run_rgbd_trial(
                scene,
                spec,
                exp,
                cfg.corr_mode,
                seed,
                &mut scratch,
                &mut ctrl,
            ));
        }
        out
    });

    let total = scenes.len() * exposures.len();
    let mut all_trials = Vec::with_capacity(total);
    let mut all_outcomes = Vec::with_capacity(total);
    let mut ev_buckets: Vec<Vec<TrialOutcome>> = (0..exposures.len())
        .map(|_| Vec::with_capacity(scenes.len()))
        .collect();
    let mut reg_buckets: Vec<Vec<TrialOutcome>> =
        (0..regime_tags.len()).map(|_| Vec::new()).collect();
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
        for (ei, tr) in s_trials.into_iter().enumerate() {
            all_outcomes.push(tr.outcome);
            ev_buckets[ei].push(tr.outcome);
            for &ri in &matching {
                reg_buckets[ri].push(tr.outcome);
            }
            all_trials.push(tr);
        }
    }

    let overall = summarize_at_aperture(spec, ap, &all_outcomes);
    let per_ev = exposures
        .iter()
        .zip(ev_buckets.iter())
        .map(|(exp, b)| EvScorecard {
            ev: exp.ev,
            iso: exp.iso,
            scorecard: summarize_at_aperture(spec, ap, b),
        })
        .collect();
    let per_regime = regime_tags
        .iter()
        .enumerate()
        .map(|(ri, tag)| TaggedScorecard {
            regime: tag.clone(),
            scenes: reg_scenes[ri],
            scorecard: summarize_at_aperture(spec, ap, &reg_buckets[ri]),
        })
        .collect();

    (
        RgbdSplitReport {
            scenes: scenes.len(),
            overall,
            per_ev,
            per_regime,
        },
        all_trials,
    )
}

fn mutate_params_2d(base: HybridAfParams, spec: &CameraSpec, rng: &mut SimRng) -> HybridAfParams {
    let mut p = base;
    match rng.int_inclusive(0, 9) {
        0 => p.alpha1 += rng.normal(0.0, 0.05),
        1 => p.min_pkr += rng.normal(0.0, 0.04),
        2 => p.min_hv_ratio += rng.normal(0.0, 0.04),
        3 => p.max_clipped_frac += rng.normal(0.0, 0.03),
        4 => p.pdaf_lock_sigma_dof += rng.normal(0.0, 0.10),
        5 => p.fg_lambda += rng.normal(0.0, 0.12),
        6 => p.seat_margin_pulses += rng.int_inclusive(-2, 2),
        7 => p.cdaf_min_peak_snr += rng.normal(0.0, 1.5),
        8 => p.cdaf_step_dof += rng.normal(0.0, 0.18),
        _ => p.budget_ms += rng.normal(0.0, 90.0),
    }
    p.clamped_for(gr_sim_camera::profile_for_model(spec.model))
}

/// Output of `train`-only hill-climbing and `val`-only checkpoint selection (never sees holdout).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RgbdHillClimbReport {
    pub iterations: usize,
    pub train_accepted_steps: usize,
    pub initial_train_score: f64,
    pub best_train_score: f64,
    pub initial_val_score: f64,
    pub selected_val_score: f64,
    pub initial_params: HybridAfParams,
    pub selected_params: HybridAfParams,
    pub selected_train: RgbdSplitReport,
    pub selected_val: RgbdSplitReport,
}

/// Tunes strictly on `train` and selects the best checkpoint strictly on `val`.
/// `locked_holdout` is not even accepted as a parameter (structural zero-leakage).
pub fn hill_climb_rgbd_body(
    spec: &CameraSpec,
    train: &[PreparedRgbdScene],
    val: &[PreparedRgbdScene],
    exposures: &[CalibratedExposure],
    regime_tags: &[String],
    initial: HybridAfParams,
    cfg: &RgbdEvalConfig,
) -> RgbdHillClimbReport {
    let init = initial.clamped_for(gr_sim_camera::profile_for_model(spec.model));
    let mut rng = SimRng::from_seed(cfg.optimizer_seed ^ fnv1a_64(spec.model.code()));

    let (init_train, _) = evaluate_rgbd_split(train, spec, exposures, regime_tags, cfg, || {
        HybridAfController::new(init)
    });
    let initial_train_score = objective_score(&init_train.overall, &cfg.weights);

    let mut best_train_params = init;
    let mut best_train_score = initial_train_score;
    let mut checkpoints = vec![init];
    let mut accepted = 0usize;

    // Phase 1: tune exclusively on `train`.
    for _ in 0..cfg.hill_climb_iters {
        let proposal = mutate_params_2d(best_train_params, spec, &mut rng);
        if proposal == best_train_params {
            continue;
        }
        let (rep, _) = evaluate_rgbd_split(train, spec, exposures, &[], cfg, || {
            HybridAfController::new(proposal)
        });
        let score = objective_score(&rep.overall, &cfg.weights);
        if score > best_train_score + 1e-6 {
            best_train_score = score;
            best_train_params = proposal;
            checkpoints.push(proposal);
            accepted += 1;
        }
    }

    // Phase 2: model-select exclusively on `val`.
    let mut initial_val_score = f64::NEG_INFINITY;
    let mut selected_val_score = f64::NEG_INFINITY;
    let mut selected_params = init;
    let mut selected_val = None;
    for (idx, &params) in checkpoints.iter().enumerate() {
        let (rep, _) = evaluate_rgbd_split(val, spec, exposures, regime_tags, cfg, || {
            HybridAfController::new(params)
        });
        let score = objective_score(&rep.overall, &cfg.weights);
        if idx == 0 {
            initial_val_score = score;
        }
        if score > selected_val_score + 1e-6 {
            selected_val_score = score;
            selected_params = params;
            selected_val = Some(rep);
        }
    }

    let selected_train = if selected_params == init {
        init_train
    } else {
        evaluate_rgbd_split(train, spec, exposures, regime_tags, cfg, || {
            HybridAfController::new(selected_params)
        })
        .0
    };

    RgbdHillClimbReport {
        iterations: cfg.hill_climb_iters,
        train_accepted_steps: accepted,
        initial_train_score,
        best_train_score,
        initial_val_score,
        selected_val_score,
        initial_params: init,
        selected_params,
        selected_train,
        selected_val: selected_val.expect("at least initial checkpoint"),
    }
}

/// Untouched `locked_holdout` evaluation for one camera body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RgbdHoldoutReport {
    pub stock: RgbdSplitReport,
    pub candidate_default: RgbdSplitReport,
    pub candidate_selected: RgbdSplitReport,
}

/// Full per-body 2D RGB-D benchmark report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RgbdModelReport {
    pub model: CameraModel,
    pub exposures: Vec<CalibratedExposure>,
    pub stock_train: RgbdSplitReport,
    pub stock_val: RgbdSplitReport,
    pub candidate_default_train: Scorecard,
    pub candidate_default_val: Scorecard,
    pub hill_climb: RgbdHillClimbReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub holdout: Option<RgbdHoldoutReport>,
}

/// Complete deterministic 2D RGB-D benchmark report (excludes wall-clock timing for
/// byte-identical reproducibility).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RgbdBenchReport {
    pub suite_name: String,
    pub manifest_schema_version: String,
    pub split_lock_sha256: String,
    pub calibration_sha256: String,
    pub aperture_f: f64,
    pub noise_mode: ReadNoiseMode,
    pub corr_mode: CorrelationMode,
    pub ev_ladder: Vec<f64>,
    pub geom: PatchGeometry,
    pub base_seed: u64,
    pub optimizer_seed: u64,
    pub weights: ObjectiveWeights,
    pub models: Vec<RgbdModelReport>,
}

pub(crate) fn load_split_patches(
    data_dir: &Path,
    manifest: &DataManifest,
    split: DatasetSplit,
    geom: PatchGeometry,
    threads: usize,
) -> Result<Vec<RgbdPatchData>, RgbdEvalError> {
    let entries: Vec<_> = manifest.rgbd_in_split(split).collect();
    let bounds = manifest.depth_validity_bounds_m;
    let res = par_map_indexed(&entries, threads, |_, e| {
        load_rgbd_scene_patch(data_dir, e, bounds, geom, false)
    });
    res.into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(RgbdEvalError::from)
}

/// Runs the full 3-body real-image 2D RGB-D benchmark and strict 3-way-split hill-climb.
pub fn run_rgbd_benchmark(cfg: &RgbdEvalConfig) -> Result<RgbdBenchReport, RgbdEvalError> {
    if cfg.ev_ladder.is_empty() {
        return Err(RgbdEvalError::InvalidConfig("ev_ladder must not be empty"));
    }
    if !(MIN_APERTURE_F..=MAX_APERTURE_F).contains(&cfg.aperture_f) {
        return Err(RgbdEvalError::InvalidConfig(
            "aperture_f must be in [2.8, 16.0]",
        ));
    }
    let manifest = DataManifest::load(cfg.data_dir.join("manifest.json"))?;
    let cal = load_verified_calibration(&cfg.data_dir, &manifest)?;

    let train_patches = load_split_patches(
        &cfg.data_dir,
        &manifest,
        DatasetSplit::Train,
        cfg.geom,
        cfg.threads,
    )?;
    let val_patches = load_split_patches(
        &cfg.data_dir,
        &manifest,
        DatasetSplit::Val,
        cfg.geom,
        cfg.threads,
    )?;
    let holdout_patches = if cfg.eval_holdout {
        Some(load_split_patches(
            &cfg.data_dir,
            &manifest,
            DatasetSplit::LockedHoldout,
            cfg.geom,
            cfg.threads,
        )?)
    } else {
        None
    };

    let regimes = &manifest.required_rgbd_regime_tags;
    let mut models = Vec::with_capacity(CameraModel::ALL.len());
    for model in CameraModel::ALL {
        let spec = model.spec();
        let exposures: Vec<CalibratedExposure> = cfg
            .ev_ladder
            .iter()
            .map(|&ev| cal.exposure_for(&spec, ev, cfg.aperture_f, cfg.noise_mode))
            .collect();

        let train_prep = par_map_indexed(&train_patches, cfg.threads, |_, p| {
            PreparedRgbdScene::new(p, &spec, cfg.aperture_f)
        });
        let val_prep = par_map_indexed(&val_patches, cfg.threads, |_, p| {
            PreparedRgbdScene::new(p, &spec, cfg.aperture_f)
        });

        let (stock_train, _) = evaluate_rgbd_split(
            &train_prep,
            &spec,
            &exposures,
            regimes,
            cfg,
            BaselineAfController::new,
        );
        let (stock_val, _) = evaluate_rgbd_split(
            &val_prep,
            &spec,
            &exposures,
            regimes,
            cfg,
            BaselineAfController::new,
        );

        let init_params = default_candidate_params_2d(&spec);
        let (cand_def_train, _) =
            evaluate_rgbd_split(&train_prep, &spec, &exposures, &[], cfg, || {
                HybridAfController::new(init_params)
            });
        let (cand_def_val, _) = evaluate_rgbd_split(&val_prep, &spec, &exposures, &[], cfg, || {
            HybridAfController::new(init_params)
        });

        let hill_climb = hill_climb_rgbd_body(
            &spec,
            &train_prep,
            &val_prep,
            &exposures,
            regimes,
            init_params,
            cfg,
        );
        // Free train/val frame caches before loading holdout for this body.
        drop(train_prep);
        drop(val_prep);

        let holdout = holdout_patches.as_ref().map(|hp| {
            let ho_prep = par_map_indexed(hp, cfg.threads, |_, p| {
                PreparedRgbdScene::new(p, &spec, cfg.aperture_f)
            });
            let (stock, _) = evaluate_rgbd_split(
                &ho_prep,
                &spec,
                &exposures,
                regimes,
                cfg,
                BaselineAfController::new,
            );
            let (candidate_default, _) =
                evaluate_rgbd_split(&ho_prep, &spec, &exposures, regimes, cfg, || {
                    HybridAfController::new(init_params)
                });
            let sel = hill_climb.selected_params;
            let candidate_selected = if sel == init_params {
                candidate_default.clone()
            } else {
                evaluate_rgbd_split(&ho_prep, &spec, &exposures, regimes, cfg, || {
                    HybridAfController::new(sel)
                })
                .0
            };
            RgbdHoldoutReport {
                stock,
                candidate_default,
                candidate_selected,
            }
        });

        models.push(RgbdModelReport {
            model,
            exposures,
            stock_train,
            stock_val,
            candidate_default_train: cand_def_train.overall,
            candidate_default_val: cand_def_val.overall,
            hill_climb,
            holdout,
        });
    }

    Ok(RgbdBenchReport {
        suite_name: manifest.suite_name,
        manifest_schema_version: manifest.schema_version,
        split_lock_sha256: manifest.split_policy.split_lock_sha256,
        calibration_sha256: manifest.sensor_noise_calibration.sha256,
        aperture_f: cfg.aperture_f,
        noise_mode: cfg.noise_mode,
        corr_mode: cfg.corr_mode,
        ev_ladder: cfg.ev_ladder.clone(),
        geom: cfg.geom,
        base_seed: cfg.base_seed,
        optimizer_seed: cfg.optimizer_seed,
        weights: cfg.weights,
        models,
    })
}

/// Offline CI smoke-test entry for one body over the generated `fixture_smoke_64x64`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FixtureBodySmoke {
    pub model: CameraModel,
    pub stock: Scorecard,
    pub candidate: Scorecard,
}

/// Offline CI 2D closed-loop smoke report (never reads `data/cache/`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RgbdFixtureSmokeReport {
    pub fixture_id: String,
    pub noise_mode: ReadNoiseMode,
    pub ev_ladder: Vec<f64>,
    pub bodies: Vec<FixtureBodySmoke>,
}

/// Runs closed-loop 2D forward optics on the generated `fixture_smoke_64x64` across all
/// 3 bodies × 6 EVs without touching `data/cache/`.
pub fn run_fixture_smoke_2d(
    data_dir: &Path,
    noise_mode: ReadNoiseMode,
) -> Result<RgbdFixtureSmokeReport, RgbdEvalError> {
    let manifest = DataManifest::load(data_dir.join("manifest.json"))?;
    let cal = load_verified_calibration(data_dir, &manifest)?;
    let geom = PatchGeometry {
        roi_w: 24,
        roi_h: 24,
        max_psf_radius_px: 16,
        ..PatchGeometry::default()
    };
    let patch = load_ci_fixture_patch(&manifest, geom)?;
    let cfg = RgbdEvalConfig {
        data_dir: data_dir.to_path_buf(),
        noise_mode,
        geom,
        threads: 1,
        ..RgbdEvalConfig::default()
    };
    let mut bodies = Vec::with_capacity(CameraModel::ALL.len());
    for model in CameraModel::ALL {
        let spec = model.spec();
        let exposures: Vec<_> = cfg
            .ev_ladder
            .iter()
            .map(|&ev| cal.exposure_for(&spec, ev, 2.8, noise_mode))
            .collect();
        let prep = [PreparedRgbdScene::new(&patch, &spec, 2.8)];
        let (stock, _) = evaluate_rgbd_split(
            &prep,
            &spec,
            &exposures,
            &[],
            &cfg,
            BaselineAfController::new,
        );
        let params = default_candidate_params_2d(&spec);
        let (cand, _) = evaluate_rgbd_split(&prep, &spec, &exposures, &[], &cfg, || {
            HybridAfController::new(params)
        });
        bodies.push(FixtureBodySmoke {
            model,
            stock: stock.overall,
            candidate: cand.overall,
        });
    }
    Ok(RgbdFixtureSmokeReport {
        fixture_id: patch.id,
        noise_mode,
        ev_ladder: cfg.ev_ladder,
        bodies,
    })
}

fn md_row(out: &mut String, label: &str, sc: &Scorecard) {
    let _ = writeln!(
        out,
        "| {label} | {} | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.3} | {:.1}% | {:.1}% | {:.1}% | {:.1} | {:.1} | {:.2} | {} |",
        sc.trials,
        sc.crit_coc.hit_rate_0_5_coc * 100.0,
        sc.crit_coc.hit_rate_1_0_coc * 100.0,
        sc.std_coc.hit_rate_1_0_coc * 100.0,
        sc.crit_coc.locked_hit_rate_1_0_coc * 100.0,
        sc.mean_mtf50_ratio,
        sc.crit_coc.false_lock_rate * 100.0,
        sc.crit_coc.background_grab_rate * 100.0,
        sc.snap_fallback_rate * 100.0,
        sc.p50_time_ms,
        sc.p95_time_ms,
        sc.mean_reversals,
        sc.safety_violations,
    );
}

const MD_HDR: &str = "| Label | N | <=0.5c | <=1.0c | <=1.0s | Lock<=1.0c | MTF50 | FL% | BG-grab% | Snap% | P50 ms | P95 ms | Rev | Viol |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";

/// Formats a complete, deterministic Markdown scoreboard from [`RgbdBenchReport`].
pub fn format_markdown_scoreboard(r: &RgbdBenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Ricoh GR 2D Real-Image RGB-D AF Benchmark Scoreboard\n"
    );
    let _ = writeln!(
        out,
        "- **Suite:** `{}` (schema `{}`), `split_lock_sha256`: `{}`",
        r.suite_name, r.manifest_schema_version, r.split_lock_sha256
    );
    let _ = writeln!(
        out,
        "- **Noise calibration:** `data/sensor_noise_calibration.json` (`{}`), mode = `{}`",
        r.calibration_sha256
            .get(..16)
            .unwrap_or(&r.calibration_sha256),
        r.noise_mode.label()
    );
    let _ = writeln!(
        out,
        "- **Optics:** `f/{:.1}`, ROI `{}x{}` (max pillbox radius `{} px`, `<= {}` depth layers), PDAF = `{:?}`, EV ladder = `{:?}`",
        r.aperture_f,
        r.geom.roi_w,
        r.geom.roi_h,
        r.geom.max_psf_radius_px,
        r.geom.max_layers,
        r.corr_mode,
        r.ev_ladder
    );
    let _ = writeln!(
        out,
        "- **CoC definitions:** `c` = pixel-critical (`8.0 um` KB588/KB609, `7.5 um` KB636); `s` = standard APS-C (`19.0 um`); `FL` = green-box `Locked` with `blur > 1.5c`.\n"
    );

    let has_holdout = r.models.iter().all(|m| m.holdout.is_some());
    let n_ev = r.ev_ladder.len();
    let split_title = if has_holdout {
        let n_sc = r
            .models
            .first()
            .and_then(|m| m.holdout.as_ref())
            .map_or(0, |h| h.stock.scenes);
        format!(
            "Untouched `locked_holdout` ({n_sc} scenes x {n_ev} EV = {} trials/body)",
            n_sc * n_ev
        )
    } else {
        let n_sc = r.models.first().map_or(0, |m| m.stock_val.scenes);
        format!("`val` ({n_sc} scenes x {n_ev} EV; `locked_holdout` skipped)")
    };
    let _ = writeln!(out, "## Overall — {split_title}\n");
    out.push_str(MD_HDR);
    for m in &r.models {
        let code = m.model.code();
        if let Some(ho) = &m.holdout {
            md_row(&mut out, &format!("{code} stock"), &ho.stock.overall);
            md_row(
                &mut out,
                &format!("{code} cand-default"),
                &ho.candidate_default.overall,
            );
            md_row(
                &mut out,
                &format!("{code} cand-selected"),
                &ho.candidate_selected.overall,
            );
        } else {
            md_row(
                &mut out,
                &format!("{code} stock (val)"),
                &m.stock_val.overall,
            );
            md_row(
                &mut out,
                &format!("{code} cand-default (val)"),
                &m.candidate_default_val,
            );
            md_row(
                &mut out,
                &format!("{code} cand-selected (val)"),
                &m.hill_climb.selected_val.overall,
            );
        }
    }

    let _ = writeln!(
        out,
        "\n## 3-Way Hill-Climb Progression (`train` -> `val`)\n"
    );
    let _ = writeln!(
        out,
        "| Body | Iters | Accepted | Train init -> best | Val init -> selected | Max PPS | Clamped |"
    );
    let _ = writeln!(out, "|---|---:|---:|---:|---:|---:|---:|");
    for m in &r.models {
        let hc = &m.hill_climb;
        let sc = m
            .holdout
            .as_ref()
            .map_or(&hc.selected_val.overall, |h| &h.candidate_selected.overall);
        let _ = writeln!(
            out,
            "| {} | {} | {} | {:.2} -> {:.2} | {:.2} -> {:.2} | {} | {} |",
            m.model.code(),
            hc.iterations,
            hc.train_accepted_steps,
            hc.initial_train_score,
            hc.best_train_score,
            hc.initial_val_score,
            hc.selected_val_score,
            sc.max_applied_pps,
            sc.clamped_cmds,
        );
    }

    let _ = writeln!(out, "\n## Calibrated Sensor Noise & Exposure Provenance\n");
    let _ = writeln!(
        out,
        "| Body | EV | Tier | Exp (us) | ISO | Underexp | Gain (DN/e-) | Read (DN) | Read (e-) | Extrap | Provenance |"
    );
    let _ = writeln!(out, "|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|");
    for m in &r.models {
        for e in &m.exposures {
            let _ = writeln!(
                out,
                "| {} | {:+.0} | {:?} | {} | {} | {:.2} | {:.3} | {:.2} | {:.2} | {} | {:?} |",
                m.model.code(),
                e.ev,
                e.tier,
                e.exposure_us,
                e.iso,
                e.underexposure,
                e.shot_gain_dn_per_e,
                e.read_sigma_dn,
                e.read_sigma_e,
                e.is_extrapolated,
                e.provenance,
            );
        }
    }

    for m in &r.models {
        let code = m.model.code();
        let (st, cd) = match &m.holdout {
            Some(ho) => (&ho.stock, &ho.candidate_selected),
            None => (&m.stock_val, &m.hill_climb.selected_val),
        };
        let _ = writeln!(out, "\n## {code} — Per-EV Breakdown\n");
        out.push_str(MD_HDR);
        for (se, ce) in st.per_ev.iter().zip(cd.per_ev.iter()) {
            md_row(&mut out, &format!("EV {:+.0} stock", se.ev), &se.scorecard);
            md_row(&mut out, &format!("EV {:+.0} cand", ce.ev), &ce.scorecard);
        }

        let _ = writeln!(out, "\n## {code} — Per-Regime Breakdown (all 15 regimes)\n");
        out.push_str(MD_HDR);
        for (sr, cr) in st.per_regime.iter().zip(cd.per_regime.iter()) {
            md_row(&mut out, &format!("`{}` stock", sr.regime), &sr.scorecard);
            md_row(&mut out, &format!("`{}` cand", cr.regime), &cr.scorecard);
        }
    }

    out
}

#[derive(Debug, Serialize)]
struct DiagSceneRecord {
    slot: String,
    scene_id: String,
    split: String,
    model: String,
    ev: f64,
    subject_depth_m: f64,
    bg_depth_m: Option<f64>,
    subject_z_um: f64,
    bg_z_um: Option<f64>,
    subject_rect_roi: [usize; 4],
    initial_z_um: f64,
    stock_z_um: f64,
    stock_status: AfStatus,
    stock_blur_um: f64,
    stock_mtf50: f64,
    stock_ms: f64,
    cand_z_um: f64,
    cand_status: AfStatus,
    cand_blur_um: f64,
    cand_mtf50: f64,
    cand_ms: f64,
    cdaf_curve_z_um: Vec<f64>,
    cdaf_curve_fv_hi: Vec<f64>,
    zncc_curve: Vec<f64>,
    sad_curve: Vec<f64>,
}

/// Exports representative rendered sRGB PNG crops (initial, stock, candidate, oracle, L/R pupil
/// anaglyph) plus CDAF/ZNCC curves JSON into `out_dir` for building a visual diagnostic sheet.
pub fn export_diagnostics(
    cfg: &RgbdEvalConfig,
    report: &RgbdBenchReport,
    out_dir: &Path,
) -> Result<(), RgbdEvalError> {
    fs::create_dir_all(out_dir).map_err(|source| RgbdEvalError::Io {
        path: out_dir.display().to_string(),
        source,
    })?;
    let manifest = DataManifest::load(cfg.data_dir.join("manifest.json"))?;
    let cal = load_verified_calibration(&cfg.data_dir, &manifest)?;
    let split = if cfg.eval_holdout {
        DatasetSplit::LockedHoldout
    } else {
        DatasetSplit::Val
    };
    let slots = [
        ("fg_busy_bg", CameraModel::Kb609, 1usize),
        ("horizontal_dominant", CameraModel::Kb588, 0usize),
        ("periodic_aliasing", CameraModel::Kb588, 1usize),
        ("dark_point_specular", CameraModel::Kb588, 2usize),
        ("pdaf_mid_imx571_only", CameraModel::Kb636, 1usize),
        ("low_contrast", CameraModel::Kb588, 3usize),
    ];

    let mut records = Vec::new();
    for (tag, model, ev_idx_req) in slots {
        let ev_idx = ev_idx_req.min(cfg.ev_ladder.len() - 1);
        let ev = cfg.ev_ladder[ev_idx];
        let spec = model.spec();
        let exp = cal.exposure_for(&spec, ev, cfg.aperture_f, cfg.noise_mode);
        let mrep = report
            .models
            .iter()
            .find(|m| m.model == model)
            .expect("model in report");
        let sel = mrep.hill_climb.selected_params;

        let mut best: Option<(
            f64,
            RgbdPatchData,
            PreparedRgbdScene,
            RgbdTrialOutcome,
            RgbdTrialOutcome,
        )> = None;
        for entry in manifest.rgbd_in_split(split).filter(|e| e.has_regime(tag)) {
            let patch = load_rgbd_scene_patch(
                &cfg.data_dir,
                entry,
                manifest.depth_validity_bounds_m,
                cfg.geom,
                true,
            )?;
            let prep = PreparedRgbdScene::new(&patch, &spec, cfg.aperture_f);
            let seed = rgbd_trial_seed(cfg.base_seed, model, &patch.id, ev_idx);
            let mut sc = ReadoutScratch::default();
            let mut st = BaselineAfController::new();
            let mut cd = HybridAfController::new(sel);
            let st_o = run_rgbd_trial(&prep, &spec, &exp, cfg.corr_mode, seed, &mut sc, &mut st);
            let cd_o = run_rgbd_trial(&prep, &spec, &exp, cfg.corr_mode, seed, &mut sc, &mut cd);
            // Prefer visually informative contrast between stock and candidate (with real gap for fg_busy_bg).
            let delta = (cd_o.outcome.mtf50_ratio - st_o.outcome.mtf50_ratio)
                + if tag == "fg_busy_bg" && st_o.outcome.closer_to_background {
                    1.0
                } else {
                    0.0
                };
            if best.as_ref().is_none_or(|b| delta > b.0) {
                best = Some((delta, patch, prep, st_o, cd_o));
            }
        }
        let Some((_, patch, prep, st_o, cd_o)) = best else {
            continue;
        };

        let rw = cfg.geom.roi_w as u32;
        let rh = cfg.geom.roi_h as u32;
        let gain = if tag == "dark_point_specular" {
            1.4
        } else {
            1.0
        };
        for (suffix, z) in [
            ("init", st_o.initial_optical_um),
            ("stock", st_o.outcome.final_optical_um),
            ("cand", cd_o.outcome.final_optical_um),
            ("oracle", prep.subject_z_um),
        ] {
            let rgb = patch.render_roi_srgb(spec.optics, z, cfg.aperture_f, gain);
            write_rgb_png(out_dir.join(format!("{tag}_{suffix}.png")), rw, rh, &rgb)?;
        }
        // Red/cyan L/R split-pupil anaglyph at initial defocus.
        let pupils = prep
            .renderer
            .patch()
            .render_full_and_pupils(st_o.initial_optical_um, cfg.aperture_f);
        let mut ana = Vec::with_capacity(pupils.full.len() * 3);
        for (&l, &r) in pupils.left.iter().zip(pupils.right.iter()) {
            let lu = linear_to_srgb_u8(l * gain);
            let ru = linear_to_srgb_u8(r * gain);
            ana.extend_from_slice(&[lu, ru, ru]);
        }
        write_rgb_png(out_dir.join(format!("{tag}_anaglyph.png")), rw, rh, &ana)?;

        // CDAF sweep curve covering both subject and background (if any).
        let z_min = prep
            .bg_z_um
            .map_or(prep.subject_z_um - 180.0, |b| {
                b.min(prep.subject_z_um) - 80.0
            })
            .max(0.0);
        let z_max = prep.bg_z_um.map_or(prep.subject_z_um + 180.0, |b| {
            b.max(prep.subject_z_um) + 80.0
        });
        let mut cz = Vec::new();
        let mut cfv = Vec::new();
        for i in 0..=32 {
            let z = z_min + (z_max - z_min) * (i as f64) / 32.0;
            let fr = prep.renderer.patch().render_frame(z, cfg.aperture_f, false);
            let (c, _) = compute_cdaf_2d(&fr.full, &cfg.geom, &exp, 1);
            cz.push(z);
            cfv.push(c.fv_hi);
        }

        // Center-tile 1D ZNCC/SAD curve at initial defocus.
        let pfr = prep
            .renderer
            .patch()
            .render_frame(st_o.initial_optical_um, cfg.aperture_f, true);
        let pl = pfr.pdaf_left.as_ref().expect("need_pdaf=true");
        let pr = pfr.pdaf_right.as_ref().expect("need_pdaf=true");
        let pw = cfg.geom.pdaf_w();
        let rpt = cfg.geom.pdaf_rows_per_tile.max(1);
        let lr: Vec<&[f32]> = (0..rpt)
            .map(|k| &pl[(rpt + k) * pw..(rpt + k + 1) * pw])
            .collect();
        let rr: Vec<&[f32]> = (0..rpt)
            .map(|k| &pr[(rpt + k) * pw..(rpt + k + 1) * pw])
            .collect();
        let half = cfg.geom.pdaf_half_lag();
        let corr = correlate_1d_rows(&PdafZoneInput {
            left_rows: &lr,
            right_rows: &rr,
            x_start: half + cfg.geom.roi_w / 3,
            x_end: half + (2 * cfg.geom.roi_w) / 3,
            max_lag: cfg.geom.pdaf_max_lag,
            pixel_var_est: exp.pixel_var_norm(0.15, 1),
            k_pd_um_per_px: split_pupil_k_pd_um_per_px(&spec.optics, cfg.aperture_f),
            mode: cfg.corr_mode,
        });

        records.push(DiagSceneRecord {
            slot: tag.to_owned(),
            scene_id: patch.id,
            split: split.manifest_token().to_owned(),
            model: model.code().to_owned(),
            ev,
            subject_depth_m: prep.subject_depth_m,
            bg_depth_m: prep.bg_depth_m,
            subject_z_um: prep.subject_z_um,
            bg_z_um: prep.bg_z_um,
            subject_rect_roi: prep.subject_rect_roi,
            initial_z_um: st_o.initial_optical_um,
            stock_z_um: st_o.outcome.final_optical_um,
            stock_status: st_o.outcome.status,
            stock_blur_um: st_o.outcome.blur_diameter_um,
            stock_mtf50: st_o.outcome.mtf50_ratio,
            stock_ms: st_o.outcome.time_to_lock_ms,
            cand_z_um: cd_o.outcome.final_optical_um,
            cand_status: cd_o.outcome.status,
            cand_blur_um: cd_o.outcome.blur_diameter_um,
            cand_mtf50: cd_o.outcome.mtf50_ratio,
            cand_ms: cd_o.outcome.time_to_lock_ms,
            cdaf_curve_z_um: cz,
            cdaf_curve_fv_hi: cfv,
            zncc_curve: corr.zncc_curve,
            sad_curve: corr.sad_curve,
        });
    }

    let json_path = out_dir.join("diag.json");
    fs::write(&json_path, serde_json::to_string_pretty(&records)?).map_err(|source| {
        RgbdEvalError::Io {
            path: json_path.display().to_string(),
            source,
        }
    })?;
    Ok(())
}
