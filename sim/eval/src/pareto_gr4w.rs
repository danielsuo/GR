//! Live pixel-to-pulse `GR4W v2` signed-`s8` (`zp = 0`) × `BayesAfController`
//! closed-loop synthesis evaluation on the Ricoh GR IV 2D RGB-D multi-rate
//! plant (`train` and `val` only; `holdout` is hard-refused).
//!
//! Executes the real `#![no_std]` integer [`gr_af_vision::gr4w::Gr4wModel`]
//! containers directly in Rust (zero PyTorch, zero precomputed prediction
//! files, zero `z_subj` / `tol.*` leakage, zero PDAF bleed into `SceneNet-U` /
//! `DefocusNet-2` / `DefocusNet-3`), with exact `W3A+` `a7_strict_64b` +
//! per-call `F7` + `sig_lat_ms` + measured-dirty-tile `U5` + cold-switch MoE +
//! `.ceil()` VD slip (incl. step-0 `WaitFrames` `sync_ms`) + `DB-120`
//! `6,930 mWh` / SI-`mJ` billing and `<= 2.5%` rolling 10 s pre-S1 coil duty.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use gr_af_core::profiles::ricoh_gr4 as gr4;
use gr_af_core::{
    AfFrameObs, AfqwFusionConfig, AfqwHeadKind, AfqwLikelihoodKind, AfqwObservation,
    AfqwSceneSignature, ConjBracketMode, ConjDfdObs, ConjSceneObs, ConjScheduleConfig, ConjSpObs,
    DarkStackFlushReason, FrameAfCommand, FrameOcclusionCues, NeuralCommitGuard, NeuralPolicyHint,
    ObsCalContext, ObsCalibratorSet, PolicyCalibrator, PreS1ParkMode, PreS1SceneMoveReq,
    PreS1SceneQuality, PreS1ShrinkageConfig, SensorModeRequest,
};
use gr_af_vision::gr4w::{Gr4wDeltaCache, Gr4wModel, Gr4wWorkspace};
use gr_sim_camera::CalibratedExposure;
use gr_sim_world::RgbdSceneEntry;
use serde::{Deserialize, Serialize};
use sha2::Digest;

use crate::afqw_eval::{mwh_to_mj, AfqwEvalError};
use crate::gr4w_features::{
    bill_gr4w_on_s1_latency, bill_u5_scene_frame, build_conj_policy_state_28,
    build_conj_policy_v3_state_28, build_policy_state_28, calibrate_scenenet_sigma_fg,
    compute_dfd2_features, compute_dfd3_features, compute_f7_cue, compute_sp_features,
    decode_zaf_raw_strips, make_scenenet_input, observable_hv_ratio, roi_xyxy_to_xywh,
    ConjPolicyStateInput, F7CueResult, Gr4wLvScene, LvOptics, PolicyObsHistory, DB120_CAPACITY_MWH,
    F7_NEON_FULL9_MS_800, GR4W_DFD2_CH, GR4W_DFD3_CH, GR4W_DFD_H, GR4W_DFD_W, GR4W_LV_C, GR4W_LV_H,
    GR4W_LV_W, GR4W_SP_CH, GR4W_SP_ROWS, GR4W_SP_TAPS, MJ_TO_MWH,
};

use super::*;

/// Cortex-A7 @ 800 MHz latency (`ms`) for computing a `96×128` phase-free
/// `AfqwSceneSignature` (`6 cycles/px`, matching `SCENE_SIG_A7_CYCLES`).
const GR4W_SIG_LAT_MS_800: f64 = ((GR4W_LV_W * GR4W_LV_H * 6) as f64) * 1e3 / 800_000_000.0;
const ON_S1_POWER_MW: f64 = 150.0;
const G4B_WINDOW_MS: f64 = 1_000.0;
const NOM_LASH_P: i32 = gr4::NOMINAL_BACKLASH_STEPS as i32;

/// Optional CLI/library specification for a `GR4W` synthesis run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Gr4wRunPaths {
    pub manifest: Option<PathBuf>,
    pub config: Option<PathBuf>,
    pub out_json: Option<PathBuf>,
}

impl Gr4wRunPaths {
    pub fn is_any(&self) -> bool {
        self.manifest.is_some() || self.config.is_some() || self.out_json.is_some()
    }
}

/// Pre-S1 preview execution mode for one synthesis arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gr4wPreMode {
    /// Strict `0 mW` pre-S1 (no pre-S1 motor, no pre-S1 ML compute).
    S1Only,
    /// `0` pre-S1 motor; async `SceneNet-U` during `1.0 s` preview (billed to pre-S1 compute).
    S1AsyncScene,
    /// Canonical `pareto.rs` `lead_ms = u + min(6*T_LV, 120 ms)` preview window.
    Pre120,
    /// `+G4b` `1.0 s` preview window (still strictly `<= 2.5%` rolling 10 s coil duty).
    PreG4b1s,
}

impl Gr4wPreMode {
    const fn uses_pre_motor(self) -> bool {
        matches!(self, Self::Pre120 | Self::PreG4b1s)
    }
    const fn window_ms(self) -> f64 {
        match self {
            Self::S1Only => 0.0,
            Self::Pre120 => 120.0,
            Self::S1AsyncScene | Self::PreG4b1s => G4B_WINDOW_MS,
        }
    }
}

/// Train-only-tuned fusion & commit-guard hyperparameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gr4wFusionTune {
    pub guard: NeuralCommitGuard,
    pub student_t_df: f64,
    pub scene_sig_scale: f64,
    pub scene_sig_floor_p: f64,
    pub scene_max_sig_p: f64,
    pub scene_pre_min_snr: f64,
    pub scene_pre_min_deadband_dof: f64,
    pub pre_min_saved_ms_per_mwh: f64,
    pub pre_seat_max_sig_dof: f64,
    pub sp_sig_scale: f64,
    pub sp_sig_floor_p: f64,
    pub sp_min_valid: f64,
    pub sp_max_alias: f64,
    pub sp_pre_max_sig_p: f64,
    pub sp_pre_min_snr: f64,
    pub sp_pre_trim: bool,
    pub sp_gain_info: f64,
    pub sp_f7_blend: bool,
    pub dfd_sig_scale: f64,
    pub dfd_sig_floor_p: f64,
    pub dfd_min_valid: f64,
    pub dfd_on_pdaf_miss: bool,
    pub dfd_pre_trim: bool,
    pub dfd_pre_max_sig_p: f64,
    pub dfd_lash_info: f64,
    pub scene_on_s1_only_no_pdaf: bool,
    pub pre_sp_before_classical: bool,
    pub use_scene_fg_mask: bool,
    pub sp_on_s1_max_calls: u8,
    pub dfd_on_s1_max_calls: u8,
    #[serde(default = "default_scene_min_conf")]
    pub scene_min_conf: f64,
    #[serde(default = "default_scene_max_p")]
    pub scene_max_p_rel: f64,
    #[serde(default)]
    pub sp_skip_if_tight_dof: f64,
    #[serde(default)]
    pub sp_alias_inflate: bool,
    #[serde(default = "default_dfd_max_sig")]
    pub dfd_on_s1_max_sig_p: f64,
}

const fn default_scene_min_conf() -> f64 {
    0.30
}
const fn default_scene_max_p() -> f64 {
    400.0
}
const fn default_dfd_max_sig() -> f64 {
    155.0
}

impl Default for Gr4wFusionTune {
    fn default() -> Self {
        Self {
            guard: NeuralCommitGuard::default(),
            student_t_df: 4.0,
            scene_sig_scale: 1.15,
            scene_sig_floor_p: 8.0,
            scene_max_sig_p: 90.0,
            scene_pre_min_snr: 0.70,
            scene_pre_min_deadband_dof: 1.5,
            pre_min_saved_ms_per_mwh: 800.0,
            pre_seat_max_sig_dof: 2.5,
            sp_sig_scale: 1.15,
            sp_sig_floor_p: 1.8,
            sp_min_valid: 0.40,
            sp_max_alias: 0.55,
            sp_pre_max_sig_p: 55.0,
            sp_pre_min_snr: 0.65,
            sp_pre_trim: true,
            sp_gain_info: 8.0,
            sp_f7_blend: true,
            dfd_sig_scale: 1.25,
            dfd_sig_floor_p: 3.5,
            dfd_min_valid: 0.40,
            dfd_on_pdaf_miss: true,
            dfd_pre_trim: true,
            dfd_pre_max_sig_p: 64.0,
            dfd_lash_info: 0.15,
            scene_on_s1_only_no_pdaf: true,
            pre_sp_before_classical: true,
            use_scene_fg_mask: true,
            sp_on_s1_max_calls: 4,
            dfd_on_s1_max_calls: 4,
            scene_min_conf: 0.30,
            scene_max_p_rel: 400.0,
            sp_skip_if_tight_dof: 0.0,
            sp_alias_inflate: true,
            dfd_on_s1_max_sig_p: 155.0,
        }
    }
}

/// Declarative specification of one arm in a `GR4W` synthesis run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gr4wArmSpec {
    pub id: String,
    pub tier: String,
    pub pre_mode: Gr4wPreMode,
    #[serde(default)]
    pub park_mode: PreS1ParkMode,
    /// Optional named [`PreS1ShrinkageConfig`] in [`Gr4wSuiteConfig::park_shrinks`] enabling
    /// empirical-Bayes H3-on-park shrinkage + Laplace/DoF utility fallback to `park_mode`.
    #[serde(default)]
    pub park_shrink: Option<String>,
    #[serde(default)]
    pub online_dr_cal: bool,
    /// Opt-in `#![no_std]` conjugate bracket-refine & separated-channel mode (`Off` default).
    #[serde(default)]
    pub conj_mode: ConjBracketMode,
    /// Optional named [`ConjScheduleConfig`] in [`Gr4wSuiteConfig::conj_schedules`].
    #[serde(default)]
    pub conj_schedule: Option<String>,
    /// Optional named scene-grouped OOF [`ObsCalibratorSet`] in [`Gr4wSuiteConfig::obs_cals`].
    #[serde(default)]
    pub obs_cal: Option<String>,
    /// Optional named scene-grouped OOF [`PolicyCalibrator`] in [`Gr4wSuiteConfig::policy_cals`].
    #[serde(default)]
    pub policy_cal: Option<String>,
    /// When true (with `conj_mode = "full"` and `policy_id`), stages a pre-step
    /// [`NeuralPolicyHint`] via [`BayesAfController::stage_conj_policy`]. Combined
    /// with `policy_v2 = false`, feeds W3D `PolicyNetS8 v1`'s native 28-D feature
    /// layout ([`build_policy_state_28`]) and suppresses v2-only `p_prefer_bracket`;
    /// combined with `policy_v2 = true`, feeds `PolicyNetS8 v2`'s native 28-D layout
    /// ([`build_conj_policy_state_28`]).
    #[serde(default)]
    pub stage_conj_policy: bool,
    /// When true (with `conj_mode = "full"` and `policy_id`), drives on-policy
    /// `PolicyNetS8 v2` from [`build_conj_policy_state_28`] + [`PolicyCalibrator`]
    /// (implies pre-step staging).
    #[serde(default)]
    pub policy_v2: bool,
    /// When true (with `conj_mode = "full"` and `policy_id`), drives regime-calibrated
    /// `PolicyNetS8 v3` from [`build_conj_policy_v3_state_28`] +
    /// [`PolicyCalibrator::calibrate_for_zone`] on both pre-step `SP`/`DfD` commits and
    /// post-fit `ConjBracket` Lorentzian peak commits (`audit_conj_bracket_lock`).
    #[serde(default)]
    pub policy_v3: bool,
    #[serde(default)]
    pub scene_id: Option<String>,
    #[serde(default)]
    pub scene_rung: Option<String>,
    #[serde(default)]
    pub scene_sync_s1: bool,
    #[serde(default)]
    pub sp_id: Option<String>,
    #[serde(default)]
    pub d2_id: Option<String>,
    #[serde(default)]
    pub d3_id: Option<String>,
    #[serde(default)]
    pub policy_id: Option<String>,
    #[serde(default = "default_f7_ms")]
    pub f7_full9_ms_800: f64,
    #[serde(default = "default_true")]
    pub use_guard: bool,
    #[serde(default)]
    pub tune: Option<String>,
    #[serde(default)]
    pub run_whip_pan: bool,
    #[serde(default)]
    pub record_diag: bool,
}

const fn default_f7_ms() -> f64 {
    F7_NEON_FULL9_MS_800
}
const fn default_true() -> bool {
    true
}

impl Gr4wArmSpec {
    fn has_ml(&self) -> bool {
        self.scene_id.is_some()
            || self.sp_id.is_some()
            || self.d2_id.is_some()
            || self.d3_id.is_some()
            || self.policy_id.is_some()
    }
}

/// JSON config passed via `--gr4w-config`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gr4wSuiteConfig {
    pub label: String,
    #[serde(default)]
    pub tunes: BTreeMap<String, Gr4wFusionTune>,
    #[serde(default)]
    pub conj_schedules: BTreeMap<String, ConjScheduleConfig>,
    #[serde(default)]
    pub park_shrinks: BTreeMap<String, PreS1ShrinkageConfig>,
    #[serde(default)]
    pub obs_cals: BTreeMap<String, ObsCalibratorSet>,
    #[serde(default)]
    pub policy_cals: BTreeMap<String, PolicyCalibrator>,
    /// Optional JSONL dump of scene-grouped observation residuals and on-policy
    /// `PolicyNetS8 v2` counterfactual rollouts (HARD-REFUSED unless `split == Train`).
    #[serde(default)]
    pub train_oof_dump: Option<PathBuf>,
    pub arms: Vec<Gr4wArmSpec>,
    #[serde(default)]
    pub include_nominal: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct W3apProfile {
    n_cores: u32,
    #[serde(default)]
    conditional_smp: bool,
    #[serde(default)]
    is_delta: bool,
    active_params: u64,
    total_resident_params: u64,
    total_ram_mib: f64,
    ms_800_warm: f64,
    ms_800_kf10: f64,
    ms_800_cold_switch: f64,
    e_mj_hot: f64,
    e_mj_cold_switch: f64,
    mw_sust_800: f64,
    #[serde(default)]
    hz_eff_800: f64,
}

#[derive(Debug, Deserialize)]
struct ManifestEntry {
    model_id: String,
    kind: String,
    file: String,
    sha256: String,
    profile: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct Gr4wManifest {
    exports: Vec<ManifestEntry>,
}

struct LoadedPack {
    bytes: Vec<u8>,
    sha256: String,
    crc32: u32,
    v2_ram_bytes: usize,
    profiles: BTreeMap<String, W3apProfile>,
}

impl LoadedPack {
    fn model(&self) -> Result<Gr4wModel<'_>, String> {
        Gr4wModel::parse(&self.bytes).map_err(|e| format!("GR4W parse: {e}"))
    }
    fn profile(&self, rung: Option<&str>) -> Result<&W3apProfile, String> {
        let key = rung.unwrap_or("default");
        self.profiles
            .get(key)
            .ok_or_else(|| format!("missing W3A+ profile rung '{key}'"))
    }
}

fn load_needed_packs(
    manifest_path: &Path,
    arms: &[Gr4wArmSpec],
) -> Result<BTreeMap<String, LoadedPack>, String> {
    let dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let txt = fs::read_to_string(manifest_path)
        .map_err(|e| format!("read manifest {}: {e}", manifest_path.display()))?;
    let man: Gr4wManifest =
        serde_json::from_str(&txt).map_err(|e| format!("parse manifest JSON: {e}"))?;
    let mut needed = std::collections::BTreeSet::new();
    for a in arms {
        for id in [&a.scene_id, &a.sp_id, &a.d2_id, &a.d3_id, &a.policy_id]
            .into_iter()
            .flatten()
        {
            needed.insert(id.clone());
        }
    }
    let mut out = BTreeMap::new();
    for e in man.exports {
        if !needed.contains(&e.model_id) {
            continue;
        }
        let p = dir.join(&e.file);
        let bytes = fs::read(&p).map_err(|err| format!("read {}: {err}", p.display()))?;
        let actual_sha = hex::encode(sha2::Sha256::digest(&bytes));
        if actual_sha != e.sha256 {
            return Err(format!(
                "SHA-256 mismatch on {}: {actual_sha} != {}",
                e.file, e.sha256
            ));
        }
        let m = Gr4wModel::parse(&bytes).map_err(|err| format!("parse {}: {err}", e.file))?;
        let (crc32, v2_ram_bytes) = (m.crc32(), m.total_ram_bytes());
        let mut profiles = BTreeMap::new();
        if e.kind == "scenenet" {
            let map: BTreeMap<String, W3apProfile> = serde_json::from_value(e.profile)
                .map_err(|err| format!("profile map {}: {err}", e.model_id))?;
            profiles = map;
        } else {
            let pr: W3apProfile = serde_json::from_value(e.profile)
                .map_err(|err| format!("profile {}: {err}", e.model_id))?;
            profiles.insert("default".to_string(), pr);
        }
        out.insert(
            e.model_id,
            LoadedPack {
                bytes,
                sha256: e.sha256,
                crc32,
                v2_ram_bytes,
                profiles,
            },
        );
    }
    for id in needed {
        if !out.contains_key(&id) {
            return Err(format!("requested GR4W model '{id}' not in manifest"));
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
struct CachedScenePred {
    pred: [f32; 19],
    sig: Option<AfqwSceneSignature>,
    is_kf_last: bool,
    expert_switched: bool,
    dirty_frac: f64,
    kf_ms: f64,
    kf_mj: f64,
    last_ms: f64,
    last_mj: f64,
    sust_mw: f64,
    n_forwards: u32,
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x.min(40.0)).exp())
    } else {
        let e = x.max(-40.0).exp();
        e / (1.0 + e)
    }
}

#[inline]
fn nom_opt_pulse(motor: i32, dir: MotorDir) -> i32 {
    match dir {
        MotorDir::Near => motor,
        MotorDir::Far => motor + NOM_LASH_P,
    }
}

#[inline]
fn likelihood_of(df: f64) -> AfqwLikelihoodKind {
    if df > 1.0 {
        AfqwLikelihoodKind::StudentT { df }
    } else {
        AfqwLikelihoodKind::Laplace
    }
}

fn run_live_scene_for_trial(
    model: &Gr4wModel<'_>,
    prof: &W3apProfile,
    lv: &Gr4wLvScene,
    roi: [f32; 4],
    setup: &Rgbd2dTrialSetup,
    ectx: Rgbd2dEvalCtx<'_>,
    use_u5: bool,
) -> Result<CachedScenePred, String> {
    let tol = Gr4PlantTolerance::sample(ectx.realism, setup.trial_seed);
    let af_ap = ectx.spec.optics.max_aperture_f;
    let plant = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
        start_optical_pulse: setup.start_opt,
        start_dir: setup.start_dir,
        ev: setup.ev,
        af_aperture_f: af_ap,
        shooting_aperture_f: ectx.cfg.shooting_aperture_f,
        s1_phase_u_ms: setup.s1_phase_u_ms,
        tol,
        l1_unlocked: true,
    });
    let idle = plant.idle_lv_mode();
    let (_, true_exp) = gr4_mode_exposures(
        ectx.cal,
        ectx.spec,
        setup.ev,
        af_ap,
        ectx.cfg.noise_mode,
        idle,
        tol,
    );
    let lens_rel = (plant.optical_pulse() - gr4::INFINITY_POS_STEPS) as f32;
    let start_p_rel =
        f64::from(nom_opt_pulse(plant.motor_pulse(), plant.dir()) - gr4::INFINITY_POS_STEPS)
            .clamp(0.0, 520.0);
    let mut rng = SimRng::from_seed(setup.trial_seed ^ 0x4752_3457_4C56_0001);
    let mut rgb = vec![0.0_f32; GR4W_LV_W * GR4W_LV_H * 3];
    let mut x6 = vec![0.0_f32; GR4W_LV_W * GR4W_LV_H * GR4W_LV_C];
    let mut ws = Gr4wWorkspace::for_model(model);

    let sig0 = lv.render_rgb01(lens_rel, &true_exp, setup.ev, (0, 0), &mut rng, &mut rgb);
    let (meta0, rtr0) = make_scenenet_input(&rgb, roi, setup.ev, start_p_rel, &mut x6);
    let e0 = model.route_expert(&rtr0).map_err(|e| e.to_string())?;
    let (kf_ms, kf_mj) = (prof.ms_800_cold_switch, prof.e_mj_cold_switch);

    if !use_u5 || !prof.is_delta {
        let out = model
            .infer_scene(e0, &x6, roi, &meta0, &mut ws.as_mut())
            .map_err(|e| e.to_string())?;
        return Ok(CachedScenePred {
            pred: out.pred,
            sig: sig0,
            is_kf_last: true,
            expert_switched: false,
            dirty_frac: 1.0,
            kf_ms,
            kf_mj,
            last_ms: kf_ms,
            last_mj: kf_mj,
            sust_mw: prof.mw_sust_800,
            n_forwards: 1,
        });
    }

    // Live 2-frame U5 execution: frame 0 mandatory keyframe, frame 1 noisy
    // micro-jittered LV frame measuring actual 16x16 dirty-tile fraction.
    let mut dc = Gr4wDeltaCache::for_model(model).map_err(|e| e.to_string())?;
    {
        let mut wm = ws.as_mut();
        let mut db = dc.as_bufs();
        let _ = model
            .infer_scene_u5_step(e0, &x6, roi, &meta0, true, (&mut wm, &mut db))
            .map_err(|e| e.to_string())?;
    }
    // Post-SRIC-SrGyro-aligned localized subject/handheld residual (0.42*H x
    // 0.42*W, +-1 px horizontal roll + N(0, 0.08) normalized RGB shot noise),
    // matching W3D `scenenet_u_pipeline.py:1679-1688`, measuring real 16x16
    // dirty-tile fraction and re-running the MoE router on the perturbed frame.
    let ph = (GR4W_LV_H as f64 * 0.42) as usize;
    let pw = (GR4W_LV_W as f64 * 0.42) as usize;
    let py = rng.int_inclusive(0, GR4W_LV_H.saturating_sub(ph).saturating_sub(1) as i32) as usize;
    let px = rng.int_inclusive(0, GR4W_LV_W.saturating_sub(pw).saturating_sub(1) as i32) as usize;
    let shift_x: isize = if (setup.trial_seed & 1) == 0 { 1 } else { -1 };
    let std_rgb = [0.229_f32, 0.224, 0.225];
    let mut rgb1 = rgb.clone();
    let mut x6_1 = x6.clone();
    for r in py..py + ph {
        for dc_x in 0..pw {
            let src_x = px + ((dc_x as isize - shift_x).rem_euclid(pw as isize) as usize);
            let dst_x = px + dc_x;
            for ch in 0..3 {
                let nz = rng.normal(0.0, 0.08) as f32;
                x6_1[(r * GR4W_LV_W + dst_x) * GR4W_LV_C + ch] =
                    x6[(r * GR4W_LV_W + src_x) * GR4W_LV_C + ch] + nz;
                rgb1[(r * GR4W_LV_W + dst_x) * 3 + ch] =
                    (rgb[(r * GR4W_LV_W + src_x) * 3 + ch] + nz * std_rgb[ch]).clamp(0.0, 1.0);
            }
        }
    }
    let sig1 = sig0;
    let (meta1, rtr1) = make_scenenet_input(&rgb1, roi, setup.ev, start_p_rel, &mut x6);
    x6.copy_from_slice(&x6_1);
    let e1 = model.route_expert(&rtr1).map_err(|e| e.to_string())?;
    let (out1, ds) = {
        let mut wm = ws.as_mut();
        let mut db = dc.as_bufs();
        model
            .infer_scene_u5_step(e1, &x6, roi, &meta1, false, (&mut wm, &mut db))
            .map_err(|e| e.to_string())?
    };
    let df = f64::from(ds.dirty_frac);
    let (last_ms, last_mj) = bill_u5_scene_frame(
        ds.is_keyframe,
        df,
        prof.ms_800_warm,
        prof.ms_800_cold_switch,
        prof.e_mj_hot,
        prof.e_mj_cold_switch,
    );
    // Conservative sustained mW: at least `prof.mw_sust_800`, scaled up for
    // measured dirty-tile fraction & >= 10% keyframe refresh at `hz_eff_800`.
    let kf_f = if ds.is_keyframe { 1.0 } else { 0.10 };
    let avg_ms = ((1.0 - kf_f) * last_ms + kf_f * kf_ms).max(prof.ms_800_kf10);
    let avg_mj = (1.0 - kf_f) * last_mj + kf_f * kf_mj;
    let hz = if prof.hz_eff_800 > 0.0 {
        prof.hz_eff_800.min(1_000.0 / avg_ms.max(1e-3))
    } else {
        (1_000.0 / avg_ms.max(1e-3)).min(20.0)
    };
    let sust_mw = prof.mw_sust_800.max(avg_mj * hz);
    Ok(CachedScenePred {
        pred: out1.pred,
        sig: sig1,
        is_kf_last: ds.is_keyframe,
        expert_switched: ds.expert_switched,
        dirty_frac: df,
        kf_ms,
        kf_mj,
        last_ms,
        last_mj,
        sust_mw,
        n_forwards: 2,
    })
}

#[derive(Clone)]
struct RoiSnap {
    pixels: Vec<f32>,
    motor_p: i32,
    dir: MotorDir,
    coadd: u8,
    nom_exp_scale: f64,
}

fn exp_match(src: &RoiSnap, dst: &RoiSnap) -> Vec<f32> {
    let r = (dst.nom_exp_scale / src.nom_exp_scale.max(1e-4)).clamp(0.1, 10.0) as f32;
    if (r - 1.0).abs() > 1e-3 {
        src.pixels.iter().map(|&v| (v * r).min(1.0)).collect()
    } else {
        src.pixels.clone()
    }
}

fn eff_dp_cmd(a: &RoiSnap, b: &RoiSnap) -> f32 {
    if a.dir == b.dir {
        (b.motor_p - a.motor_p) as f32
    } else {
        let dp = nom_opt_pulse(b.motor_p, b.dir) - nom_opt_pulse(a.motor_p, a.dir);
        let sgn = if dp >= 0 { 1 } else { -1 };
        (sgn * (dp.abs() + NOM_LASH_P)) as f32
    }
}

struct BoundArm<'a> {
    spec: &'a Gr4wArmSpec,
    tune: Gr4wFusionTune,
    conj_sched: ConjScheduleConfig,
    park_shrink: Option<PreS1ShrinkageConfig>,
    obs_cal: ObsCalibratorSet,
    policy_cal: PolicyCalibrator,
    scene_prof: Option<&'a W3apProfile>,
    sp: Option<(Gr4wModel<'a>, &'a W3apProfile)>,
    d2: Option<(Gr4wModel<'a>, &'a W3apProfile)>,
    d3: Option<(Gr4wModel<'a>, &'a W3apProfile)>,
    pol: Option<(Gr4wModel<'a>, &'a W3apProfile)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WhipMode {
    None,
    GyroWhipPanS1,
    SilentSceneJumpS1,
    PreS1PanDuringPreview,
}

impl WhipMode {
    const ALL_STRESS: [Self; 3] = [
        Self::GyroWhipPanS1,
        Self::SilentSceneJumpS1,
        Self::PreS1PanDuringPreview,
    ];
    const fn slug(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::GyroWhipPanS1 => "gyro_whip_pan_s1",
            Self::SilentSceneJumpS1 => "silent_scene_jump_s1",
            Self::PreS1PanDuringPreview => "pre_s1_pan_during_preview",
        }
    }
}

struct GFrame {
    fobs: AfFrameObs,
    true_exp: CalibratedExposure,
    roi: Option<RoiSnap>,
}

struct GFrameReq {
    mode: SensorModeRequest,
    coadd: u8,
    is_pre: bool,
    t_mid_ms: f64,
    delivery_ms: f64,
    true_blur_um: f64,
    obs_blur_um: f64,
    vel_pps: f64,
    gyro_ov: Option<[f64; 2]>,
    want_roi: bool,
}

struct GEnv<'a> {
    ectx: Rgbd2dEvalCtx<'a>,
    setup: &'a Rgbd2dTrialSetup,
    tol: Gr4PlantTolerance,
    af_ap: f64,
    use_raw: bool,
    stack_cap: u8,
}

fn sample_gframe(
    env: &GEnv<'_>,
    sc: &PreparedRgbdScene,
    pl: &Gr4MultiRatePlant,
    req: GFrameReq,
    ring: Option<&mut ZafWave2dRing>,
    scratch: &mut ReadoutScratch,
    rngs: (&mut SimRng, &mut SimRng),
) -> GFrame {
    let (rng, ml_rng) = rngs;
    let Rgbd2dEvalCtx { spec, cal, cfg, .. } = env.ectx;
    let (nom_exp, true_exp) = gr4_mode_exposures(
        cal,
        spec,
        env.setup.ev,
        env.af_ap,
        cfg.noise_mode,
        req.mode,
        env.tol,
    );
    let rel_p = pl.optical_pulse() - gr4::INFINITY_POS_STEPS;
    let frame = render_gr4_frame_2d(&sc.renderer, rel_p, req.true_blur_um);
    let raw_lr = if env.use_raw && ring.is_some() {
        render_gr4_pdaf_strips_2d(&sc.renderer, rel_p, req.true_blur_um, pl)
    } else {
        None
    };
    let in_pre = req.is_pre || req.t_mid_ms < 0.0;
    let gyro = if let Some(g) = req.gyro_ov {
        g
    } else if in_pre {
        env.setup.pre_s1_gyro
    } else {
        [
            env.setup.post_s1_gyro_rms * rng.standard_normal(),
            env.setup.post_s1_gyro_rms * rng.standard_normal(),
        ]
    };
    let exp_ms = f64::from(nom_exp.exposure_us) * 1e-3;
    let age_ms = if req.is_pre {
        (req.delivery_ms - req.t_mid_ms).max(0.5 * exp_ms)
    } else {
        0.5 * exp_ms * f64::from(req.coadd.max(1))
    };
    let rdp = Gr4Readout2dParams {
        geom: &cfg.geom,
        nominal_exposure: &nom_exp,
        true_exposure: &true_exp,
        roi_bbox_norm: sc.roi_bbox_norm,
        mode: req.mode,
        timestamp_ms: req.delivery_ms,
        coadded_frames: req.coadd,
        corr_mode: cfg.corr_mode,
        gyro_rad_s: gyro,
        is_pre_s1_cached: req.is_pre,
        frame_age_ms: age_ms,
        in_motion_blur_um: req.obs_blur_um,
        lens_velocity_pps: req.vel_pps,
        pan_parallax_bias_um: if in_pre && req.gyro_ov.is_none() {
            env.setup.pre_s1_pan_bias_um
        } else {
            0.0
        },
        subject_hint: None,
        raw_pdaf_lr: raw_lr.as_ref().map(|(l, r)| (l.as_slice(), r.as_slice())),
    };
    let fobs = if let Some(rg) = ring {
        sample_gr4_frame_2d_with_ring(&frame, pl, &rdp, scratch, Some(rg), env.stack_cap, rng)
    } else {
        sample_gr4_frame_2d(&frame, pl, &rdp, scratch, rng)
    };
    let roi = if req.want_roi && req.vel_pps.abs() < 1.0 {
        let mut pixels = vec![0.0_f32; frame.full.len()];
        true_exp.sample_noisy_into(&frame.full, &mut pixels, 1.0, req.coadd.max(1), ml_rng);
        Some(RoiSnap {
            pixels,
            motor_p: pl.motor_pulse(),
            dir: pl.dir(),
            coadd: req.coadd.max(1),
            nom_exp_scale: nom_exp.underexposure.max(1e-4),
        })
    } else {
        None
    };
    GFrame {
        fobs,
        true_exp,
        roi,
    }
}

fn apply_pre_cmd(
    plant: &mut Gr4MultiRatePlant,
    cmd: gr_af_core::PreTriggerMotorCmd,
    mut rem_lead: f64,
) -> (u32, f64, f64) {
    let mut moved = 0_u32;
    let mut elapsed = 0.0_f64;
    let mut legs = 1_u32;
    if let Some(via) = cmd.via_pulse {
        let r1 = plant.apply_pre_s1_move_at(rem_lead, PRE_TRIGGER_DUTY_WINDOW_MS, via, cmd.max_pps);
        moved += r1.motor_pulses_moved;
        elapsed += r1.elapsed_ms;
        legs = 2;
        rem_lead = (rem_lead - (gr4::MIN_COMPUTE_MS + r1.elapsed_ms)).max(0.0);
    }
    let r2 = plant.apply_pre_s1_move_at(
        rem_lead,
        PRE_TRIGGER_DUTY_WINDOW_MS,
        cmd.target_pulse,
        cmd.max_pps,
    );
    moved += r2.motor_pulses_moved;
    elapsed += r2.elapsed_ms;
    (
        moved,
        elapsed,
        f64::from(legs) * gr4::MIN_COMPUTE_MS + elapsed,
    )
}

#[derive(Debug, Clone, Copy, Default)]
struct DiagErr {
    head: u8, // 0=scene, 1=sp, 2=d2, 3=d3
    err_p: f64,
    sig_p: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum TrainOofRec {
    Obs {
        arm_id: String,
        model_id: String,
        scene_id: String,
        trial_idx: usize,
        alpha: f64,
        step: u32,
        is_pre: bool,
        head: &'static str, // "scene" | "sp" | "dfd2" | "dfd3"
        ev: f64,
        in_pdaf: bool,
        p_valid: f64,
        p_alias: f64,
        p_bimodal: f64,
        stack_k: u8,
        r_crit_p: f64,
        raw_val_p: f64,
        raw_sig_p: f64,
        true_val_p: f64,
    },
    Pol {
        arm_id: String,
        scene_id: String,
        trial_idx: usize,
        alpha: f64,
        step: u32,
        ev: f64,
        in_pdaf: bool,
        base_locked: bool,
        base_bracketed: bool,
        is_bracket_lock: bool,
        t_step_ms: f64,
        lock_dt_ms: f64,
        lock_hit: bool,
        lock_fl: bool,
        ep_hit: bool,
        ep_fl: bool,
        ep_rem_dt_ms: f64,
        ep_used_bracket: bool,
        state28: [f32; 28],
        state28_v3: [f32; 28],
    },
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct Gr4wTel {
    pub scene_calls: u64,
    pub sp_calls: u64,
    pub sp_outer_calls: u64,
    pub d2_calls: u64,
    pub d3_calls: u64,
    pub pol_calls: u64,
    pub f7_calls: u64,
    pub sig_checks: u64,
    pub moe_switches: u64,
    pub pre_moves: u64,
    pub pre_trims: u64,
    pub pre_flushes: u64,
    pub park_moves: u64,
    pub guided_hops: u64,
    pub h1_seeds: u64,
    pub pol_defers: u64,
    pub pol_abstains: u64,
    pub on_s1_acc: [u64; 3],
    pub on_s1_rej: [u64; 3],
    pub u5_kf_frames: u64,
    pub u5_dirty_sum: f64,
    pub u5_dirty_n: u64,
    #[serde(default)]
    pub conj_brackets: u64,
    #[serde(default)]
    pub conj_bracket_locks: u64,
    #[serde(default)]
    pub conj_sp_updates: u64,
    #[serde(default)]
    pub conj_sp_stack_repl: u64,
    #[serde(default)]
    pub conj_d2_updates: u64,
    #[serde(default)]
    pub conj_d3_updates: u64,
    #[serde(default)]
    pub conj_d3_repl: u64,
    #[serde(default)]
    pub conj_dark_waits: u64,
    #[serde(default)]
    pub conj_dark_flushes: u64,
    #[serde(default)]
    pub conj_pol_fast: u64,
    #[serde(default)]
    pub conj_pol_refines: u64,
    #[serde(default)]
    pub scene_shrunk_moves: u64,
    #[serde(default)]
    pub scene_fallback_parks: u64,
    #[serde(default)]
    pub dfd_ambiguity_guards: u64,
    #[serde(default)]
    pub bracket_pol_vetoes: u64,
    #[serde(default)]
    pub bracket_fg_ext: u64,
}

impl Gr4wTel {
    fn add(&mut self, o: &Self) {
        self.scene_calls += o.scene_calls;
        self.sp_calls += o.sp_calls;
        self.sp_outer_calls += o.sp_outer_calls;
        self.d2_calls += o.d2_calls;
        self.d3_calls += o.d3_calls;
        self.pol_calls += o.pol_calls;
        self.f7_calls += o.f7_calls;
        self.sig_checks += o.sig_checks;
        self.moe_switches += o.moe_switches;
        self.pre_moves += o.pre_moves;
        self.pre_trims += o.pre_trims;
        self.pre_flushes += o.pre_flushes;
        self.park_moves += o.park_moves;
        self.guided_hops += o.guided_hops;
        self.h1_seeds += o.h1_seeds;
        self.pol_defers += o.pol_defers;
        self.pol_abstains += o.pol_abstains;
        for i in 0..3 {
            self.on_s1_acc[i] += o.on_s1_acc[i];
            self.on_s1_rej[i] += o.on_s1_rej[i];
        }
        self.u5_kf_frames += o.u5_kf_frames;
        self.u5_dirty_sum += o.u5_dirty_sum;
        self.u5_dirty_n += o.u5_dirty_n;
        self.conj_brackets += o.conj_brackets;
        self.conj_bracket_locks += o.conj_bracket_locks;
        self.conj_sp_updates += o.conj_sp_updates;
        self.conj_sp_stack_repl += o.conj_sp_stack_repl;
        self.conj_d2_updates += o.conj_d2_updates;
        self.conj_d3_updates += o.conj_d3_updates;
        self.conj_d3_repl += o.conj_d3_repl;
        self.conj_dark_waits += o.conj_dark_waits;
        self.conj_dark_flushes += o.conj_dark_flushes;
        self.conj_pol_fast += o.conj_pol_fast;
        self.conj_pol_refines += o.conj_pol_refines;
        self.scene_shrunk_moves += o.scene_shrunk_moves;
        self.scene_fallback_parks += o.scene_fallback_parks;
        self.dfd_ambiguity_guards += o.dfd_ambiguity_guards;
        self.bracket_pol_vetoes += o.bracket_pol_vetoes;
        self.bracket_fg_ext += o.bracket_fg_ext;
    }
}

struct GTrial {
    lat_ms: f64,
    hit_crit: bool,
    false_lock: bool,
    pre_motor_mwh: f64,
    pre_comp_mwh: f64,
    post_mwh: f64,
    post_ml_mwh: f64,
    duty_pct: f64,
    ml_ms: f64,
    f7_ms: f64,
    slip_ms: f64,
    saf: u32,
    slew: u32,
    kin: u32,
    tel: Gr4wTel,
}

struct EpState {
    fg9: [f32; 9],
    hist: PolicyObsHistory,
    sp_prev: Option<(i32, MotorDir, f64, f64)>,
    last_sp_exp: Option<usize>,
    last_d2_exp: Option<usize>,
    last_d3_exp: Option<usize>,
    /// Last 2-frame `(s0_pose, s1_pose)` fused into `DfdChannel` (sets `supersedes_prev_d2`
    /// when the following `D3(s0, s1, s2)` shares those two frames; zero double-counting).
    last_d2_poses: Option<((i32, MotorDir), (i32, MotorDir))>,
    /// Last terminal `(motor_p, dir)` fused into `DfdChannel` (skips stationary re-fusion).
    last_dfd_end: Option<(i32, MotorDir)>,
    pol_warm: bool,
    roi_hist: Vec<RoiSnap>,
    sp_on_s1: u8,
    dfd_on_s1: u8,
    pre_sig: Option<AfqwSceneSignature>,
    need_sig_check: bool,
    cv_buf: Vec<f32>,
    d2_buf: Vec<f32>,
    d3_buf: Vec<f32>,
    sp_ws: Option<Gr4wWorkspace>,
    d2_ws: Option<Gr4wWorkspace>,
    d3_ws: Option<Gr4wWorkspace>,
}

impl EpState {
    fn new(arm: &BoundArm<'_>) -> Self {
        Self {
            fg9: [1.0; 9],
            hist: PolicyObsHistory::default(),
            sp_prev: None,
            last_sp_exp: None,
            last_d2_exp: None,
            last_d3_exp: None,
            last_d2_poses: None,
            last_dfd_end: None,
            pol_warm: false,
            roi_hist: Vec::with_capacity(3),
            sp_on_s1: 0,
            dfd_on_s1: 0,
            pre_sig: None,
            need_sig_check: false,
            cv_buf: if arm.sp.is_some() {
                vec![0.0; GR4W_SP_ROWS * GR4W_SP_TAPS * GR4W_SP_CH]
            } else {
                Vec::new()
            },
            d2_buf: if arm.d2.is_some() {
                vec![0.0; GR4W_DFD_H * GR4W_DFD_W * GR4W_DFD2_CH]
            } else {
                Vec::new()
            },
            d3_buf: if arm.d3.is_some() {
                vec![0.0; GR4W_DFD_H * GR4W_DFD_W * GR4W_DFD3_CH]
            } else {
                Vec::new()
            },
            sp_ws: arm.sp.as_ref().map(|(m, _)| Gr4wWorkspace::for_model(m)),
            d2_ws: arm.d2.as_ref().map(|(m, _)| Gr4wWorkspace::for_model(m)),
            d3_ws: arm.d3.as_ref().map(|(m, _)| Gr4wWorkspace::for_model(m)),
        }
    }

    fn apply_scene_meta(&mut self, sp: &CachedScenePred, use_fg: bool) {
        let m = decode_scene_meta(&sp.pred);
        self.hist.has_scene = true;
        self.hist.scene_fg_rel_p = m.fg_rel_p;
        self.hist.scene_fg_sig_p = m.fg_sig_p;
        self.hist.scene_bimodal = m.p_bimodal;
        self.hist.scene_spec_or_lowt = m.p_spec_or_lowt;
        self.hist.scene_conf = m.conf;
        if use_fg {
            self.fg9 = m.fg9;
        }
        self.pre_sig = sp.sig;
    }

    fn flush_scene_and_hist(&mut self) {
        self.fg9 = [1.0; 9];
        self.hist.has_scene = false;
        self.hist.scene_conf = 0.0;
        self.hist.scene_fg_rel_p = 0.0;
        self.hist.scene_fg_sig_p = 0.0;
        self.hist.scene_bimodal = 0.0;
        self.hist.scene_spec_or_lowt = 0.0;
        self.sp_prev = None;
        self.last_d2_poses = None;
        self.last_dfd_end = None;
        self.roi_hist.clear();
        self.pre_sig = None;
    }

    fn push_roi(&mut self, snap: RoiSnap) {
        if let Some(last) = self.roi_hist.last() {
            let dp = (nom_opt_pulse(snap.motor_p, snap.dir)
                - nom_opt_pulse(last.motor_p, last.dir))
            .abs();
            if dp < 3 {
                if let Some(slot) = self.roi_hist.last_mut() {
                    *slot = snap;
                }
                return;
            }
        }
        if self.roi_hist.len() >= 3 {
            self.roi_hist.remove(0);
        }
        self.roi_hist.push(snap);
    }
}

struct SpCallOut {
    raw_dp_p: f64,
    raw_sig_p: f64,
    dp_p: f64,
    sig_p: f64,
    g_hat: f64,
    p_valid: f64,
    p_alias: f64,
    p_bim: f64,
    stack_k: u8,
    f7: F7CueResult,
    lat_ms: f64,
    f7_ms: f64,
    e_mwh: f64,
    can_cal_gain: bool,
}

fn call_sp(
    arm: &BoundArm<'_>,
    ep: &mut EpState,
    fobs: &AfFrameObs,
    motor_p: i32,
    dir: MotorDir,
    tel: &mut Gr4wTel,
) -> Result<Option<SpCallOut>, String> {
    let Some((ref m, prof)) = arm.sp else {
        return Ok(None);
    };
    let Some(ref zr) = fobs.zaf_raw else {
        return Ok(None);
    };
    let Some((left, right, w, sk)) = decode_zaf_raw_strips(zr) else {
        return Ok(None);
    };
    let f7 = compute_f7_cue(
        zr,
        &ep.fg9,
        ep.hist.scene_bimodal,
        gr4::UM_PER_STEP,
        arm.spec.f7_full9_ms_800,
    );
    tel.f7_calls += u64::from(f7.calls);
    let cur_nom = nom_opt_pulse(motor_p, dir) - gr4::INFINITY_POS_STEPS;
    let (hp, dm, rev, dpp, sgp) = if let Some((pm, pd, pdp, psg)) = ep.sp_prev {
        let pnom = nom_opt_pulse(pm, pd) - gr4::INFINITY_POS_STEPS;
        (
            1.0_f32,
            (cur_nom - pnom) as f32,
            if pd != dir { 1.0 } else { 0.0 },
            pdp as f32,
            psg as f32,
        )
    } else {
        (0.0, 0.0, 0.0, 0.0, 60.0)
    };
    let hv = observable_hv_ratio(fobs);
    let meta16 = [
        fobs.obs.ev as f32,
        f32::from(sk),
        hv as f32,
        f7.dp_p as f32,
        f7.sig_p as f32,
        f7.conf as f32,
        f7.sec as f32,
        hp,
        dm,
        rev,
        dpp,
        sgp,
        if matches!(dir, MotorDir::Far) {
            1.0
        } else {
            0.0
        },
        cur_nom as f32,
        0.0,
        0.0,
    ];
    let meta = compute_sp_features(&left, &right, w, &ep.fg9, &meta16, &mut ep.cv_buf);
    let exp = m.route_expert(&meta).map_err(|e| e.to_string())?;
    let switched = ep.last_sp_exp.is_some_and(|pe| pe != exp);
    let is_cold = switched || ep.last_sp_exp.is_none();
    if switched {
        tel.moe_switches += 1;
    }
    ep.last_sp_exp = Some(exp);
    let ws = ep.sp_ws.as_mut().ok_or("missing sp workspace")?;
    let out = m
        .infer_split_pupil(exp, &ep.cv_buf, &meta, &mut ws.as_mut())
        .map_err(|e| e.to_string())?;
    tel.sp_calls += 1;

    let raw_dp_p = f64::from(out.pred[0]);
    let raw_sig_p = f64::from(out.pred[1]).exp();
    let mut dp_p = raw_dp_p;
    let mut sig_p = raw_sig_p;
    let g_hat = f64::from(out.pred[2]);
    // Exact SplitPupilNet-UT layout: [3]=logit_alias, [4]=logit_valid, [5]=logit_bimodal.
    let p_alias = sigmoid(f64::from(out.pred[3]));
    let p_valid = sigmoid(f64::from(out.pred[4]));
    let p_bim = sigmoid(f64::from(out.pred[5]));
    if arm.tune.sp_f7_blend && f7.valid && f7.conf >= 0.35 && f7.sig_p <= 16.0 {
        let diff = (dp_p - f7.dp_p).abs();
        if diff <= 2.5 * (sig_p + f7.sig_p).max(4.0) {
            let w1 = 1.0 / (sig_p * sig_p).max(1.0);
            let w2 = 1.0 / (f7.sig_p * f7.sig_p).max(1.0);
            dp_p = (w1 * dp_p + w2 * f7.dp_p) / (w1 + w2);
            sig_p = sig_p.min(f7.sig_p * 1.15);
        }
    }
    if arm.tune.sp_alias_inflate {
        sig_p *= (1.0 + 1.55 * p_alias * p_alias) * (1.0 + 0.12 * p_bim);
    }
    let ml_ms = if is_cold {
        prof.ms_800_cold_switch
    } else {
        prof.ms_800_warm
    };
    let ml_mj = if is_cold {
        prof.e_mj_cold_switch
    } else {
        prof.e_mj_hot
    };
    let f7_mwh = ON_S1_POWER_MW * f7.billed_ms / 3.6e6;
    let e_mwh = (ml_mj * MJ_TO_MWH).max(ON_S1_POWER_MW * ml_ms / 3.6e6) + f7_mwh;
    ep.hist.last_sp_valid = p_valid;
    ep.hist.last_sp_k = sk;
    ep.hist.last_sp_alias = p_alias;
    ep.hist.last_sp_sig_p = sig_p;
    ep.hist.last_sp_dp_p = dp_p;
    Ok(Some(SpCallOut {
        raw_dp_p,
        raw_sig_p,
        dp_p,
        sig_p,
        g_hat,
        p_valid,
        p_alias,
        p_bim,
        stack_k: sk.clamp(1, 8),
        f7,
        lat_ms: ml_ms + f7.billed_ms,
        f7_ms: f7.billed_ms,
        e_mwh,
        can_cal_gain: hp > 0.5 && rev < 0.5 && dm.abs() >= 12.0,
    }))
}

struct DfdCallOut {
    is_3: bool,
    supersedes_prev_d2: bool,
    d2_poses: Option<((i32, MotorDir), (i32, MotorDir))>,
    end_pose: (i32, MotorDir),
    dp_p: f64,
    sig_p: f64,
    lash_hat: f64,
    p_valid: f64,
    mixed_flank: bool,
    lat_ms: f64,
    e_mwh: f64,
}

fn call_dfd(
    arm: &BoundArm<'_>,
    ep: &mut EpState,
    ev: f64,
    hw: (usize, usize),
    allow_d3: bool,
    tel: &mut Gr4wTel,
) -> Result<Option<DfdCallOut>, String> {
    let n = ep.roi_hist.len();
    if allow_d3 && n >= 3 {
        if let Some((ref m, prof)) = arm.d3 {
            let (s0, s1, s2) = (
                &ep.roi_hist[n - 3],
                &ep.roi_hist[n - 2],
                &ep.roi_hist[n - 1],
            );
            let (i0, i1) = (exp_match(s0, s2), exp_match(s1, s2));
            let df = |d: MotorDir| {
                if matches!(d, MotorDir::Far) {
                    1.0_f32
                } else {
                    0.0
                }
            };
            let pr =
                |s: &RoiSnap| (nom_opt_pulse(s.motor_p, s.dir) - gr4::INFINITY_POS_STEPS) as f32;
            let meta12 = [
                ev as f32,
                f32::from(s2.coadd),
                eff_dp_cmd(s0, s1),
                eff_dp_cmd(s1, s2),
                df(s0.dir),
                df(s1.dir),
                df(s2.dir),
                pr(s0),
                pr(s1),
                pr(s2),
                0.0,
                0.0,
            ];
            let meta =
                compute_dfd3_features((&i0, &i1, &s2.pixels), hw, &ep.fg9, &meta12, &mut ep.d3_buf);
            let exp = m.route_expert(&meta).map_err(|e| e.to_string())?;
            let sw = ep.last_d3_exp.is_some_and(|pe| pe != exp);
            let cold = sw || ep.last_d3_exp.is_none();
            if sw {
                tel.moe_switches += 1;
            }
            ep.last_d3_exp = Some(exp);
            let ws = ep.d3_ws.as_mut().ok_or("missing d3 workspace")?;
            let out = m
                .infer_defocus(exp, &ep.d3_buf, &meta, &mut ws.as_mut())
                .map_err(|e| e.to_string())?;
            tel.d3_calls += 1;
            let ms = if cold {
                prof.ms_800_cold_switch
            } else {
                prof.ms_800_warm
            };
            let mj = if cold {
                prof.e_mj_cold_switch
            } else {
                prof.e_mj_hot
            };
            let pv = sigmoid(f64::from(out.pred[3]));
            let p01 = ((s0.motor_p, s0.dir), (s1.motor_p, s1.dir));
            let supersedes = ep.last_d2_poses == Some(p01);
            ep.hist.last_dfd_valid = pv;
            return Ok(Some(DfdCallOut {
                is_3: true,
                supersedes_prev_d2: supersedes,
                d2_poses: None,
                end_pose: (s2.motor_p, s2.dir),
                dp_p: f64::from(out.pred[0]),
                sig_p: f64::from(out.pred[1]).exp(),
                lash_hat: f64::from(out.pred[2]),
                p_valid: pv,
                mixed_flank: s0.dir != s1.dir || s1.dir != s2.dir,
                lat_ms: ms,
                e_mwh: (mj * MJ_TO_MWH).max(ON_S1_POWER_MW * ms / 3.6e6),
            }));
        }
    }
    if n >= 2 {
        if let Some((ref m, prof)) = arm.d2 {
            let (s0, s1) = (&ep.roi_hist[n - 2], &ep.roi_hist[n - 1]);
            let i0 = exp_match(s0, s1);
            let df = |d: MotorDir| {
                if matches!(d, MotorDir::Far) {
                    1.0_f32
                } else {
                    0.0
                }
            };
            let pr =
                |s: &RoiSnap| (nom_opt_pulse(s.motor_p, s.dir) - gr4::INFINITY_POS_STEPS) as f32;
            let meta10 = [
                ev as f32,
                f32::from(s1.coadd),
                eff_dp_cmd(s0, s1),
                df(s0.dir),
                df(s1.dir),
                pr(s0),
                pr(s1),
                0.0,
                0.0,
                0.0,
            ];
            let meta = compute_dfd2_features(&i0, &s1.pixels, hw, &ep.fg9, &meta10, &mut ep.d2_buf);
            let exp = m.route_expert(&meta).map_err(|e| e.to_string())?;
            let sw = ep.last_d2_exp.is_some_and(|pe| pe != exp);
            let cold = sw || ep.last_d2_exp.is_none();
            if sw {
                tel.moe_switches += 1;
            }
            ep.last_d2_exp = Some(exp);
            let ws = ep.d2_ws.as_mut().ok_or("missing d2 workspace")?;
            let out = m
                .infer_defocus(exp, &ep.d2_buf, &meta, &mut ws.as_mut())
                .map_err(|e| e.to_string())?;
            tel.d2_calls += 1;
            let ms = if cold {
                prof.ms_800_cold_switch
            } else {
                prof.ms_800_warm
            };
            let mj = if cold {
                prof.e_mj_cold_switch
            } else {
                prof.e_mj_hot
            };
            let pv = sigmoid(f64::from(out.pred[3]));
            ep.hist.last_dfd_valid = pv;
            return Ok(Some(DfdCallOut {
                is_3: false,
                supersedes_prev_d2: false,
                d2_poses: Some(((s0.motor_p, s0.dir), (s1.motor_p, s1.dir))),
                end_pose: (s1.motor_p, s1.dir),
                dp_p: f64::from(out.pred[0]),
                sig_p: f64::from(out.pred[1]).exp(),
                lash_hat: f64::from(out.pred[2]),
                p_valid: pv,
                mixed_flank: s0.dir != s1.dir,
                lat_ms: ms,
                e_mwh: (mj * MJ_TO_MWH).max(ON_S1_POWER_MW * ms / 3.6e6),
            }));
        }
    }
    Ok(None)
}

#[derive(Debug, Clone, Copy)]
struct DecodedSceneMeta {
    fg_rel_p: f64,
    fg_sig_p: f64,
    bg_rel_p: f64,
    p_bimodal: f64,
    p_spec_or_lowt: f64,
    conf: f64,
    fg9: [f32; 9],
}

/// Canonical decoder for `Gr4wSceneOut::pred[0..19]` (`[0..5]` = `p_fg, lsig_fg, p_bg, lsig_bg,
/// w_fg`, `[5..14]` = 3x3 `tile_fg` logits, `[14..19]` = `bimodal, specular, low_tex, conf, aux`).
/// Shared by `EpState::apply_scene_meta` and `build_conj_scene` so train OOF logging and live
/// closed-loop inference can never diverge on output indices.
fn decode_scene_meta(pred: &[f32; 19]) -> DecodedSceneMeta {
    let fg_rel_p = f64::from(pred[0]);
    let fg_sig_p = calibrate_scenenet_sigma_fg(fg_rel_p, f64::from(pred[1]), f64::from(pred[17]));
    let mut fg9 = [1.0_f32; 9];
    for (i, slot) in fg9.iter_mut().enumerate() {
        *slot = sigmoid(f64::from(pred[5 + i])) as f32;
    }
    DecodedSceneMeta {
        fg_rel_p,
        fg_sig_p,
        bg_rel_p: f64::from(pred[2]),
        p_bimodal: sigmoid(f64::from(pred[14])),
        p_spec_or_lowt: sigmoid(f64::from(pred[15])).max(sigmoid(f64::from(pred[16]))),
        conf: sigmoid(f64::from(pred[17])),
        fg9,
    }
}

fn build_conj_scene_from_cal(
    scene_cal: &gr_af_core::ObsCalibrator,
    scene_sig_floor_p: f64,
    sp: &CachedScenePred,
    fg9: [f32; 9],
    ev: f64,
    in_pdaf: bool,
    r_crit_um: f64,
) -> Option<ConjSceneObs> {
    let m = decode_scene_meta(&sp.pred);
    let (z_fg, sig_fg) = scene_cal.apply(
        m.fg_rel_p * gr4::UM_PER_STEP,
        (m.fg_sig_p * gr4::UM_PER_STEP).max(1.0),
        &ObsCalContext {
            ev,
            in_pdaf,
            p_valid: m.conf,
            p_alias: 0.0,
            p_bimodal: m.p_bimodal,
            stack_k: 1,
            r_crit_um,
        },
    )?;
    let max_z = f64::from(gr4::POS_MAX_STEPS - gr4::INFINITY_POS_STEPS) * gr4::UM_PER_STEP;
    let z_bg = (m.bg_rel_p * gr4::UM_PER_STEP).clamp(0.0, max_z);
    Some(ConjSceneObs {
        z_fg_um: z_fg.clamp(0.0, max_z),
        sigma_fg_um: sig_fg.max(scene_sig_floor_p * gr4::UM_PER_STEP),
        z_bg_um: z_bg,
        p_bimodal: m.p_bimodal,
        p_spec_lowt: m.p_spec_or_lowt,
        conf: m.conf,
        fg9,
        scene_sig: sp.sig,
        uses_phase: false,
    })
}

fn build_conj_scene(
    arm: &BoundArm<'_>,
    sp: &CachedScenePred,
    ep: &EpState,
    ev: f64,
    in_pdaf: bool,
    r_crit_um: f64,
) -> Option<ConjSceneObs> {
    build_conj_scene_from_cal(
        &arm.obs_cal.scene,
        arm.tune.scene_sig_floor_p,
        sp,
        ep.fg9,
        ev,
        in_pdaf,
        r_crit_um,
    )
}

/// Dispatches the exact trained 28-D feature vector for a pre-step staged `PolicyNetS8`:
/// `use_v2_schema = true` selects on-policy `PolicyNetS8 v2` ([`build_conj_policy_state_28`]);
/// `use_v2_schema = false` selects W3D `PolicyNetS8 v1` ([`build_policy_state_28`]).
fn build_staged_policy_features_28(
    use_v2_schema: bool,
    inp: &ConjPolicyStateInput<'_>,
) -> [f32; 28] {
    if use_v2_schema {
        build_conj_policy_state_28(inp)
    } else {
        build_policy_state_28(
            inp.snap,
            inp.hist,
            inp.ev,
            inp.elapsed_ms,
            inp.cur_dir,
            inp.has_pdaf,
            inp.hv_ratio,
        )
    }
}

/// Decodes 6 raw `Gr4wPolicyOut` logits for pre-step staging. W3D `PolicyNetS8 v1`'s
/// `logits[5]` is `p_prefer_dfd` (not `p_prefer_bracket`) and `logits[4]` scales by `220 ms`,
/// so `use_v2_schema = false` forces `p_prefer_bracket = 0.0` (never triggers v2's `>= 0.58`
/// bracket cue) and uses `220 ms` `pred_verify_dt_ms` matching `run_policy`.
fn decode_staged_policy_logits(
    use_v2_schema: bool,
    cal: &PolicyCalibrator,
    logits: &[f32; 6],
) -> Option<(NeuralPolicyHint, f64)> {
    if use_v2_schema {
        cal.calibrate(logits)
    } else {
        let mut v1_cal = *cal;
        if (v1_cal.dt_max_ms - PolicyCalibrator::default().dt_max_ms).abs() < 1e-9 {
            v1_cal.dt_max_ms = 220.0;
        }
        let (hint, _p_prefer_dfd) = v1_cal.calibrate(logits)?;
        Some((hint, 0.0))
    }
}

fn build_conj_sp(arm: &BoundArm<'_>, sr: &SpCallOut, ev: f64, r_crit_um: f64) -> Option<ConjSpObs> {
    let (dp_um, sig_um) = arm.obs_cal.sp.apply(
        sr.raw_dp_p * gr4::UM_PER_STEP,
        (sr.raw_sig_p * gr4::UM_PER_STEP).max(0.5),
        &ObsCalContext {
            ev,
            in_pdaf: true,
            p_valid: sr.p_valid,
            p_alias: sr.p_alias,
            p_bimodal: sr.p_bim,
            stack_k: sr.stack_k,
            r_crit_um,
        },
    )?;
    let gain_cue =
        (sr.can_cal_gain && (0.5..=1.6).contains(&sr.g_hat) && arm.tune.sp_gain_info > 0.0)
            .then_some((sr.g_hat, arm.tune.sp_gain_info));
    let f7_cue = (arm.tune.sp_f7_blend && sr.f7.valid && sr.f7.conf >= 0.30 && sr.f7.sig_p > 0.0)
        .then_some((
            sr.f7.dp_p * gr4::UM_PER_STEP,
            (sr.f7.sig_p * gr4::UM_PER_STEP).max(1.0),
            sr.f7.conf.clamp(0.0, 1.0),
            sr.f7.fg_pinned,
        ));
    Some(ConjSpObs {
        defocus_um: dp_um,
        sigma_um: sig_um.max(arm.tune.sp_sig_floor_p * gr4::UM_PER_STEP),
        gain_cue,
        p_valid: sr.p_valid,
        p_alias: sr.p_alias,
        p_bimodal: sr.p_bim,
        stack_k: sr.stack_k,
        f7_cue,
        in_pdaf_region: true,
    })
}

fn build_conj_dfd(
    arm: &BoundArm<'_>,
    dr: &DfdCallOut,
    ev: f64,
    in_pdaf: bool,
    p_bim: f64,
    r_crit_um: f64,
) -> Option<ConjDfdObs> {
    let cal = if dr.is_3 {
        &arm.obs_cal.dfd3
    } else {
        &arm.obs_cal.dfd2
    };
    let (dp_um, sig_um) = cal.apply(
        dr.dp_p * gr4::UM_PER_STEP,
        (dr.sig_p * gr4::UM_PER_STEP).max(0.5),
        &ObsCalContext {
            ev,
            in_pdaf,
            p_valid: dr.p_valid,
            p_alias: 0.0,
            p_bimodal: p_bim,
            stack_k: 1,
            r_crit_um,
        },
    )?;
    let lash_cue =
        (dr.mixed_flank && (-12.0..=12.0).contains(&dr.lash_hat) && arm.tune.dfd_lash_info > 0.0)
            .then_some((dr.lash_hat, arm.tune.dfd_lash_info));
    Some(ConjDfdObs {
        is_3frame: dr.is_3,
        supersedes_prev_d2: dr.supersedes_prev_d2,
        mixed_flank: dr.mixed_flank,
        defocus_um: dp_um,
        sigma_um: sig_um.max(arm.tune.dfd_sig_floor_p * gr4::UM_PER_STEP),
        lash_cue,
        p_valid: dr.p_valid,
        uses_phase: false,
    })
}

fn make_obs(
    head: AfqwHeadKind,
    dp_p: f64,
    sig_p: f64,
    df: f64,
    in_pdaf: bool,
    t_ms: f64,
    sig: Option<AfqwSceneSignature>,
) -> AfqwObservation {
    let s_um = (sig_p * gr4::UM_PER_STEP).max(1.0);
    AfqwObservation {
        head,
        mu_defocus_um: dp_p * gr4::UM_PER_STEP,
        sigma_cal_um: s_um,
        scale_um: s_um,
        likelihood: likelihood_of(df),
        in_pdaf_region: in_pdaf,
        uses_phase: head == AfqwHeadKind::SplitPupil,
        timestamp_ms: t_ms,
        scene_sig: sig,
    }
}

struct TrialReq<'a> {
    ectx: Rgbd2dEvalCtx<'a>,
    setup: &'a Rgbd2dTrialSetup,
    scene: &'a PreparedRgbdScene,
    lv: Option<&'a Gr4wLvScene>,
    pre_scene: &'a PreparedRgbdScene,
    pre_sc_pred: Option<CachedScenePred>,
    s1_sc_pred: Option<CachedScenePred>,
    whip: WhipMode,
    arm: &'a BoundArm<'a>,
    alpha: f64,
    kin_bound: (f64, f64),
    trial_idx: usize,
    record_diag: bool,
    record_oof: bool,
}

fn eval_gr4w_trial(req: &TrialReq<'_>) -> Result<(GTrial, Vec<DiagErr>, Vec<TrainOofRec>), String> {
    let Rgbd2dEvalCtx {
        spec, cfg, realism, ..
    } = req.ectx;
    let setup = req.setup;
    let arm = req.arm;
    let tune = arm.tune;
    let tol = Gr4PlantTolerance::sample(realism, setup.trial_seed);
    let mut rng = SimRng::from_seed(setup.trial_seed ^ 0x2D68_35AF_BEEF_1234);
    let mut ml_rng = SimRng::from_seed(setup.trial_seed ^ 0x4752_3457_9911_3344);
    let mut scratch = ReadoutScratch::default();
    let af_ap = spec.optics.max_aperture_f;
    let hw = (cfg.geom.full_h(), cfg.geom.full_w());

    let uses_pre_motor = arm.spec.pre_mode.uses_pre_motor();
    let bcfg = if uses_pre_motor {
        BayesAfConfig::with_pre_s1(req.alpha)
    } else {
        BayesAfConfig::s1_only(req.alpha)
    };
    let mut ctrl = BayesAfController::new(&gr_af_core::profiles::RICOH_GR4, bcfg);
    if arm.spec.park_mode != PreS1ParkMode::Off {
        ctrl.set_pre_s1_park(arm.spec.park_mode);
        if let Some(scfg) = arm.park_shrink {
            if !ctrl.set_pre_s1_shrinkage(Some(scfg)) {
                return Err("invalid PreS1ShrinkageConfig".into());
            }
        }
    }
    if arm.spec.online_dr_cal {
        ctrl.set_online_dr_cal(true);
    }
    let conj_full = arm.spec.conj_mode == ConjBracketMode::Full;
    if arm.spec.conj_mode.is_enabled() {
        if !ctrl.set_conj_bracket_with_schedule(arm.spec.conj_mode, arm.conj_sched) {
            return Err("invalid ConjScheduleConfig".into());
        }
        ctrl.set_conj_neural_channels(arm.sp.is_some(), arm.d2.is_some() || arm.d3.is_some());
    }
    let mut fcfg = AfqwFusionConfig::balanced();
    if arm.spec.has_ml() {
        fcfg.enable_pre_s1_scene = uses_pre_motor && arm.scene_prof.is_some();
        fcfg.enable_on_s1_split_pupil = arm.sp.is_some();
        fcfg.enable_on_s1_defocus = arm.d2.is_some() || arm.d3.is_some();
        fcfg.enable_on_s1_scene = arm.scene_prof.is_some()
            && (arm.spec.pre_mode == Gr4wPreMode::S1AsyncScene || arm.spec.scene_sync_s1);
        fcfg.pre_s1_max_sigma_um = tune.scene_max_sig_p * gr4::UM_PER_STEP;
        fcfg.pre_s1_min_snr_dz = tune.scene_pre_min_snr;
        fcfg.pre_s1_min_deadband_dof = tune.scene_pre_min_deadband_dof;
        fcfg.pre_s1_min_saved_ms_per_extra_mwh = tune.pre_min_saved_ms_per_mwh;
        fcfg.pre_s1_seat_max_sigma_dof = tune.pre_seat_max_sig_dof;
        fcfg.retain_pre_s1_soft_prior = true;
        ctrl.set_afqw_fusion(Some(fcfg));
        if arm.spec.use_guard {
            ctrl.set_neural_commit_guard(Some(tune.guard));
        }
    }

    let l1 = ctrl.supports_l1_fast_pdaf();
    let stack_cap = if arm.sp.is_some() {
        PHASE_WAVE_RING_SLOTS as u8
    } else {
        ctrl.phase_strip_stack_cap()
            .clamp(1, PHASE_WAVE_RING_SLOTS as u8)
    };
    let use_raw = ctrl.uses_phase_raw_strips() || arm.sp.is_some();
    let want_dfd = arm.d2.is_some() || arm.d3.is_some();
    let mut ring = ZafWave2dRing::with_raw_strips(use_raw);
    let mut plant = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
        start_optical_pulse: setup.start_opt,
        start_dir: setup.start_dir,
        ev: setup.ev,
        af_aperture_f: af_ap,
        shooting_aperture_f: cfg.shooting_aperture_f,
        s1_phase_u_ms: setup.s1_phase_u_ms,
        tol,
        l1_unlocked: l1,
    });
    let mut ctx = FrameControllerContext::for_profile(
        &gr_af_core::profiles::RICOH_GR4,
        cfg.shooting_aperture_f,
        cfg.t_s2_capture_overhead_ms,
    );
    ctx.af_aperture_f = af_ap;
    ctx.l1_fast_pdaf_unlocked = l1;
    ctrl.reset(&ctx);

    let env = GEnv {
        ectx: req.ectx,
        setup,
        tol,
        af_ap,
        use_raw,
        stack_cap,
    };
    let idle = plant.idle_lv_mode();
    let t_lv = idle.period_ms();
    let idle_exp_ms =
        exposure_time_s(&gr_af_core::profiles::RICOH_GR4, setup.ev, af_ap, idle) * 1e3;
    let pre_pan_fast =
        setup.pre_s1_gyro[0].hypot(setup.pre_s1_gyro[1]) > ZAF_RING_PAN_INVALIDATE_RAD_S;
    let jump_at_s1 = matches!(
        req.whip,
        WhipMode::GyroWhipPanS1 | WhipMode::SilentSceneJumpS1
    );
    let s1_gyro_ov = match req.whip {
        WhipMode::GyroWhipPanS1 => Some([0.65, 0.25]),
        WhipMode::SilentSceneJumpS1 => Some([0.01, 0.01]),
        WhipMode::None | WhipMode::PreS1PanDuringPreview => None,
    };
    let mut pending_pan_gyro = false;
    let mut ep = EpState::new(arm);
    let mut tel = Gr4wTel::default();
    let mut diags = Vec::new();
    let mut oofs: Vec<TrainOofRec> = Vec::new();
    let mut pre_comp_mwh = 0.0_f64;
    let r_crit_um = ctrl.belief_snapshot().r_crit_um;
    let r_crit_p = (r_crit_um / gr4::UM_PER_STEP).max(1.0);
    let true_pre_p = req.pre_scene.subject_z_um / gr4::UM_PER_STEP;
    let true_s1_p = req.scene.subject_z_um / gr4::UM_PER_STEP;

    let sample_s1_idle = |pl: &Gr4MultiRatePlant,
                          rg: &mut ZafWave2dRing,
                          sc: &mut ReadoutScratch,
                          r: &mut SimRng,
                          mr: &mut SimRng| {
        if jump_at_s1 {
            rg.clear();
        }
        let mut gf = sample_gframe(
            &env,
            req.scene,
            pl,
            GFrameReq {
                mode: idle,
                coadd: 1,
                is_pre: true,
                t_mid_ms: -pl.pre_s1_frame_age_ms(),
                delivery_ms: -pl.s1_phase_u_ms(),
                true_blur_um: 0.0,
                obs_blur_um: 0.0,
                vel_pps: 0.0,
                gyro_ov: s1_gyro_ov,
                want_roi: want_dfd,
            },
            Some(rg),
            sc,
            (r, mr),
        );
        gf.fobs.frame_age_ms = pl.pre_s1_frame_age_ms();
        gf
    };

    let on_s1_cache: Option<GFrame> = if uses_pre_motor && stack_cap > 1 {
        let is_g4b = arm.spec.pre_mode == Gr4wPreMode::PreG4b1s;
        let lead_ms = if is_g4b {
            G4B_WINDOW_MS
        } else {
            plant.s1_phase_u_ms() + (6.0 * t_lv).min(120.0)
        };
        let svr_slots = u32::from(idle.svr.saturating_add(1).min(8)).max(1);
        let n_stable = if is_g4b && arm.sp.is_some() && setup.ev <= -1.5 {
            8u32.div_ceil(svr_slots).max(2)
        } else {
            6u32.div_ceil(svr_slots).max(1)
        };
        let mut rem_lead = lead_ms;
        let mut total_moved = 0_u32;
        let mut last_pre_gf: Option<GFrame> = None;
        let mut classical_moved = false;

        // Pre-S1 SceneNet-U (live GR4W v2 integer forward, U5-billed).
        let mut sc_ready = false;
        let mut sc_lat_used = 0.0_f64;
        if !pre_pan_fast {
            if let Some(sp) = req.pre_sc_pred {
                let total_sc_ms = sp.kf_ms + if sp.n_forwards > 1 { sp.last_ms } else { 0.0 };
                let fits = if is_g4b {
                    total_sc_ms <= lead_ms
                } else {
                    // Keyframe may start on earliest stable frame (`lead_ms + (n_stable-1)*t_lv`).
                    sp.last_ms <= lead_ms && total_sc_ms <= lead_ms + f64::from(n_stable - 1) * t_lv
                };
                if fits {
                    sc_ready = true;
                    sc_lat_used = sp.last_ms;
                    tel.scene_calls += u64::from(sp.n_forwards);
                    if sp.expert_switched {
                        tel.moe_switches += 1;
                    }
                    if sp.n_forwards > 1 {
                        tel.u5_dirty_sum += sp.dirty_frac;
                        tel.u5_dirty_n += 1;
                        if sp.is_kf_last {
                            tel.u5_kf_frames += 1;
                        }
                    }
                    let call_mwh = if sp.n_forwards > 1 {
                        (sp.kf_mj + sp.last_mj) * MJ_TO_MWH
                    } else {
                        sp.kf_mj * MJ_TO_MWH
                    };
                    let sw_extra = (sp.kf_mj - sp.last_mj).max(0.0) * MJ_TO_MWH;
                    pre_comp_mwh += if is_g4b {
                        call_mwh.max(sp.sust_mw * G4B_WINDOW_MS / 3.6e6 + sw_extra)
                    } else {
                        call_mwh
                    };
                    ep.apply_scene_meta(&sp, tune.use_scene_fg_mask);
                    ep.need_sig_check = true;
                    if req.record_oof {
                        oofs.push(TrainOofRec::Obs {
                            arm_id: arm.spec.id.clone(),
                            model_id: arm.spec.scene_id.as_deref().unwrap_or("").to_owned(),
                            scene_id: req.pre_scene.id.clone(),
                            trial_idx: req.trial_idx,
                            alpha: req.alpha,
                            step: 0,
                            is_pre: true,
                            head: "scene",
                            ev: setup.ev,
                            in_pdaf: setup.has_pdaf,
                            p_valid: ep.hist.scene_conf,
                            p_alias: 0.0,
                            p_bimodal: ep.hist.scene_bimodal,
                            stack_k: 1,
                            r_crit_p,
                            raw_val_p: f64::from(sp.pred[0]),
                            raw_sig_p: ep.hist.scene_fg_sig_p,
                            true_val_p: true_pre_p,
                        });
                    }
                    if conj_full {
                        if let Some(cso) =
                            build_conj_scene(arm, &sp, &ep, setup.ev, setup.has_pdaf, r_crit_um)
                        {
                            ep.hist.scene_fg_rel_p = cso.z_fg_um / gr4::UM_PER_STEP;
                            ep.hist.scene_fg_sig_p = cso.sigma_fg_um / gr4::UM_PER_STEP;
                            let _ = ctrl.set_conj_scene(cso);
                        }
                    }
                    if req.record_diag {
                        let p_diag = if conj_full {
                            ep.hist.scene_fg_rel_p
                        } else {
                            f64::from(sp.pred[0])
                        };
                        diags.push(DiagErr {
                            head: 0,
                            err_p: p_diag - true_pre_p,
                            sig_p: ep.hist.scene_fg_sig_p,
                        });
                    }
                }
            }
        }

        for back in (0..n_stable).rev() {
            let deliv = lead_ms + f64::from(back) * t_lv;
            let mut gf = sample_gframe(
                &env,
                req.pre_scene,
                &plant,
                GFrameReq {
                    mode: idle,
                    coadd: 1,
                    is_pre: false,
                    t_mid_ms: -(deliv + 0.5 * idle_exp_ms),
                    delivery_ms: -deliv,
                    true_blur_um: 0.0,
                    obs_blur_um: 0.0,
                    vel_pps: 0.0,
                    gyro_ov: None,
                    want_roi: back == 0 && is_g4b && want_dfd && tune.dfd_pre_trim,
                },
                Some(&mut ring),
                &mut scratch,
                (&mut rng, &mut ml_rng),
            );
            gf.fobs.obs.timestamp_ms = -deliv;
            gf.fobs.frame_age_ms = 0.5 * idle_exp_ms;

            let defer_to_neural_sp = !pre_pan_fast
                && arm.spec.use_guard
                && tune.pre_sp_before_classical
                && arm.sp.is_some()
                && setup.has_pdaf;
            let defer_to_scene_shrink = !pre_pan_fast
                && arm.spec.use_guard
                && arm.park_shrink.is_some()
                && arm.scene_prof.is_some()
                && sc_ready;
            if !defer_to_neural_sp && !defer_to_scene_shrink {
                if let Some(pcmd) = ctrl.observe_pre_s1(&gf.fobs) {
                    let (mv, _, spent) = apply_pre_cmd(&mut plant, pcmd, rem_lead);
                    if mv > 0 {
                        total_moved += mv;
                        rem_lead = (rem_lead - spent).max(0.0);
                        ring.clear();
                        classical_moved = true;
                        break;
                    }
                }
            }
            if back == 0 {
                last_pre_gf = Some(gf);
            }
        }

        // Neural pre-S1 tracking (strictly zero moves during pre-S1 pan!).
        if !classical_moved && !pre_pan_fast && arm.spec.use_guard {
            if let Some(gf0) = last_pre_gf.as_ref() {
                let in_pdaf = gf0.fobs.obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
                // Deduct `SceneNet-U` latency once before sequential neural
                // consumers (`call_sp` reads `ep.fg9` / `scene_bimodal`).
                if sc_ready {
                    rem_lead = (rem_lead - sc_lat_used).max(0.0);
                }
                let mut did_sp_move = false;
                if in_pdaf && arm.sp.is_some() {
                    let m0 = plant.motor_pulse();
                    let d0 = plant.dir();
                    if let Some(sr) = call_sp(arm, &mut ep, &gf0.fobs, m0, d0, &mut tel)? {
                        pre_comp_mwh += sr.e_mwh;
                        rem_lead = (rem_lead - sr.lat_ms).max(0.0);
                        let after_lat = rem_lead;
                        let true_dp0 =
                            true_pre_p - f64::from(plant.optical_pulse() - gr4::INFINITY_POS_STEPS);
                        if req.record_oof {
                            oofs.push(TrainOofRec::Obs {
                                arm_id: arm.spec.id.clone(),
                                model_id: arm.spec.sp_id.as_deref().unwrap_or("").to_owned(),
                                scene_id: req.pre_scene.id.clone(),
                                trial_idx: req.trial_idx,
                                alpha: req.alpha,
                                step: 0,
                                is_pre: true,
                                head: "sp",
                                ev: setup.ev,
                                in_pdaf: true,
                                p_valid: sr.p_valid,
                                p_alias: sr.p_alias,
                                p_bimodal: sr.p_bim,
                                stack_k: sr.stack_k,
                                r_crit_p,
                                raw_val_p: sr.raw_dp_p,
                                raw_sig_p: sr.raw_sig_p,
                                true_val_p: true_dp0,
                            });
                        }
                        let cso_sp = if conj_full {
                            build_conj_sp(arm, &sr, setup.ev, r_crit_um)
                        } else {
                            None
                        };
                        let (use_dp, use_sig) = cso_sp.map_or(
                            (
                                sr.dp_p,
                                (sr.sig_p * tune.sp_sig_scale).max(tune.sp_sig_floor_p),
                            ),
                            |c| {
                                (
                                    c.defocus_um / gr4::UM_PER_STEP,
                                    c.sigma_um / gr4::UM_PER_STEP,
                                )
                            },
                        );
                        if sr.p_valid >= tune.sp_min_valid
                            && sr.p_alias < tune.sp_max_alias
                            && sr.sig_p <= tune.sp_pre_max_sig_p
                            && after_lat >= 12.0
                        {
                            if let Some(ref c) = cso_sp {
                                ctrl.record_conj_pre_s1_sp(c, m0, d0);
                            }
                            let obs = make_obs(
                                AfqwHeadKind::SplitPupil,
                                use_dp,
                                use_sig,
                                tune.student_t_df,
                                true,
                                gf0.fobs.obs.timestamp_ms,
                                ep.pre_sig,
                            );
                            let (cmd_opt, _) = ctrl.observe_pre_s1_neural_move(
                                &obs,
                                &gf0.fobs,
                                tune.sp_pre_min_snr,
                                0.75,
                                true,
                            );
                            if let Some(pcmd) = cmd_opt {
                                ep.sp_prev = Some((m0, d0, sr.dp_p, sr.sig_p));
                                let (mv, _, spent) = apply_pre_cmd(&mut plant, pcmd, after_lat);
                                if mv > 0 {
                                    total_moved += mv;
                                    rem_lead = (after_lat - spent).max(0.0);
                                    ring.clear();
                                    did_sp_move = true;
                                    // Optional +G4b 2nd stationary SP trim (cancels DR slope).
                                    if is_g4b
                                        && tune.sp_pre_trim
                                        && mv >= 14
                                        && rem_lead >= t_lv + 25.0
                                    {
                                        let t_trim = rem_lead - t_lv;
                                        let gft = sample_gframe(
                                            &env,
                                            req.pre_scene,
                                            &plant,
                                            GFrameReq {
                                                mode: idle,
                                                coadd: 1,
                                                is_pre: false,
                                                t_mid_ms: -(t_trim + 0.5 * idle_exp_ms),
                                                delivery_ms: -t_trim,
                                                true_blur_um: 0.0,
                                                obs_blur_um: 0.0,
                                                vel_pps: 0.0,
                                                gyro_ov: None,
                                                want_roi: false,
                                            },
                                            Some(&mut ring),
                                            &mut scratch,
                                            (&mut rng, &mut ml_rng),
                                        );
                                        let m1 = plant.motor_pulse();
                                        let d1 = plant.dir();
                                        if let Some(sr2) =
                                            call_sp(arm, &mut ep, &gft.fobs, m1, d1, &mut tel)?
                                        {
                                            pre_comp_mwh += sr2.e_mwh;
                                            let r2_lead = (t_trim - sr2.lat_ms).max(0.0);
                                            if sr2.can_cal_gain && sr2.p_valid >= tune.sp_min_valid
                                            {
                                                ctrl.fuse_external_dr_cal(
                                                    Some((sr2.g_hat, tune.sp_gain_info)),
                                                    None,
                                                );
                                            }
                                            if sr2.p_valid >= tune.sp_min_valid + 0.05
                                                && sr2.p_alias < tune.sp_max_alias
                                                && sr2.sig_p <= 22.0
                                                && r2_lead >= 12.0
                                            {
                                                let (dp2, sc2) = if conj_full {
                                                    if let Some(c2) = build_conj_sp(
                                                        arm, &sr2, setup.ev, r_crit_um,
                                                    ) {
                                                        ctrl.record_conj_pre_s1_sp(&c2, m1, d1);
                                                        (
                                                            c2.defocus_um / gr4::UM_PER_STEP,
                                                            c2.sigma_um / gr4::UM_PER_STEP,
                                                        )
                                                    } else {
                                                        (
                                                            sr2.dp_p,
                                                            (sr2.sig_p * tune.sp_sig_scale)
                                                                .max(tune.sp_sig_floor_p),
                                                        )
                                                    }
                                                } else {
                                                    (
                                                        sr2.dp_p,
                                                        (sr2.sig_p * tune.sp_sig_scale)
                                                            .max(tune.sp_sig_floor_p),
                                                    )
                                                };
                                                let o2 = make_obs(
                                                    AfqwHeadKind::SplitPupil,
                                                    dp2,
                                                    sc2,
                                                    tune.student_t_df,
                                                    true,
                                                    gft.fobs.obs.timestamp_ms,
                                                    ep.pre_sig,
                                                );
                                                if let (Some(tc), _) = ctrl
                                                    .observe_pre_s1_neural_move(
                                                        &o2,
                                                        &gft.fobs,
                                                        tune.sp_pre_min_snr,
                                                        0.5,
                                                        true,
                                                    )
                                                {
                                                    let (mv2, _, sp2) =
                                                        apply_pre_cmd(&mut plant, tc, r2_lead);
                                                    if mv2 > 0 {
                                                        total_moved += mv2;
                                                        rem_lead = (r2_lead - sp2).max(0.0);
                                                        ring.clear();
                                                        ep.sp_prev =
                                                            Some((m1, d1, sr2.dp_p, sr2.sig_p));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // SceneNet-U pre-S1 slew (outer_37 or when SP/PDAF did not move).
                if !did_sp_move && sc_ready {
                    if let Some(sp) = req.pre_sc_pred {
                        let cur_nom = f64::from(
                            nom_opt_pulse(plant.motor_pulse(), plant.dir())
                                - gr4::INFINITY_POS_STEPS,
                        );
                        let p_fg = f64::from(sp.pred[0]);
                        let sig_raw = calibrate_scenenet_sigma_fg(
                            p_fg,
                            f64::from(sp.pred[1]),
                            f64::from(sp.pred[17]),
                        );
                        let sc_conf = sigmoid(f64::from(sp.pred[17]));
                        let (p_fg, sig_c) = if conj_full {
                            (
                                ep.hist.scene_fg_rel_p,
                                ep.hist.scene_fg_sig_p.max(tune.scene_sig_floor_p),
                            )
                        } else {
                            (
                                p_fg,
                                (sig_raw * tune.scene_sig_scale).max(tune.scene_sig_floor_p),
                            )
                        };
                        let sc_ok = sc_conf >= tune.scene_min_conf
                            && sig_raw <= tune.scene_max_sig_p
                            && p_fg <= tune.scene_max_p_rel
                            && (p_fg <= 155.0 || sig_raw <= 32.0);
                        let dp_p = p_fg - cur_nom;
                        let obs = make_obs(
                            AfqwHeadKind::Scene,
                            dp_p,
                            sig_c,
                            tune.student_t_df,
                            in_pdaf,
                            gf0.fobs.obs.timestamp_ms,
                            sp.sig,
                        );
                        let eff_lead = rem_lead;
                        let (cmd_opt, used_scene) = if arm.park_shrink.is_some() {
                            let (c, _, sr) = ctrl.observe_pre_s1_scene_shrunk(PreS1SceneMoveReq {
                                obs: &obs,
                                fobs: &gf0.fobs,
                                scene_valid: sc_ok,
                                quality: PreS1SceneQuality {
                                    conf: sc_conf,
                                    p_bimodal: ep.hist.scene_bimodal,
                                    p_spec_lowt: ep.hist.scene_spec_or_lowt,
                                },
                                min_snr_dz: tune.scene_pre_min_snr,
                                min_deadband_dof: tune.scene_pre_min_deadband_dof,
                                record_soft_prior: true,
                            });
                            (c, sr.is_some_and(|r| r.used_scene))
                        } else if sc_ok {
                            (
                                ctrl.observe_pre_s1_neural_move(
                                    &obs,
                                    &gf0.fobs,
                                    tune.scene_pre_min_snr,
                                    tune.scene_pre_min_deadband_dof,
                                    true,
                                )
                                .0,
                                true,
                            )
                        } else {
                            (None, false)
                        };
                        if let Some(pcmd) = cmd_opt {
                            let s0_roi = gf0.roi.clone();
                            let (mv, _, spent) = apply_pre_cmd(&mut plant, pcmd, eff_lead);
                            if mv > 0 {
                                total_moved += mv;
                                rem_lead = (eff_lead - spent).max(0.0);
                                ring.clear();
                                // Optional +G4b phase-free D2-U 2-frame pre-S1 trim!
                                // Under `no_pdaf_guard`, reserve `!in_pdaf` pre-S1 `D2-U` trims for
                                // photon-starved low light (`ev < -2.2`) paired with either a
                                // confirmed scene-shrunk move or `alpha < 0.75` so unconfirmed
                                // near-biased `D2-U` never slews off `z_park_um`.
                                let np_pre_dfd_ok = !arm.conj_sched.no_pdaf_guard
                                    || in_pdaf
                                    || (setup.ev < -2.2 && (used_scene || req.alpha < 0.75));
                                if is_g4b
                                    && tune.dfd_pre_trim
                                    && arm.d2.is_some()
                                    && mv >= 6
                                    && rem_lead >= t_lv + 25.0
                                    && np_pre_dfd_ok
                                {
                                    if let Some(s0) = s0_roi {
                                        let t_trim = rem_lead - t_lv;
                                        let gft = sample_gframe(
                                            &env,
                                            req.pre_scene,
                                            &plant,
                                            GFrameReq {
                                                mode: idle,
                                                coadd: 1,
                                                is_pre: false,
                                                t_mid_ms: -(t_trim + 0.5 * idle_exp_ms),
                                                delivery_ms: -t_trim,
                                                true_blur_um: 0.0,
                                                obs_blur_um: 0.0,
                                                vel_pps: 0.0,
                                                gyro_ov: None,
                                                want_roi: true,
                                            },
                                            Some(&mut ring),
                                            &mut scratch,
                                            (&mut rng, &mut ml_rng),
                                        );
                                        if let Some(s1) = gft.roi.clone() {
                                            ep.push_roi(s0);
                                            ep.push_roi(s1);
                                            if let Some(dr) = call_dfd(
                                                arm, &mut ep, setup.ev, hw, false, &mut tel,
                                            )? {
                                                pre_comp_mwh += dr.e_mwh;
                                                let r2_lead = (t_trim - dr.lat_ms).max(0.0);
                                                if req.record_oof {
                                                    let tdp = true_pre_p
                                                        - f64::from(
                                                            plant.optical_pulse()
                                                                - gr4::INFINITY_POS_STEPS,
                                                        );
                                                    oofs.push(TrainOofRec::Obs {
                                                        arm_id: arm.spec.id.clone(),
                                                        model_id: arm
                                                            .spec
                                                            .d2_id
                                                            .as_deref()
                                                            .unwrap_or("")
                                                            .to_owned(),
                                                        scene_id: req.pre_scene.id.clone(),
                                                        trial_idx: req.trial_idx,
                                                        alpha: req.alpha,
                                                        step: 0,
                                                        is_pre: true,
                                                        head: "dfd2",
                                                        ev: setup.ev,
                                                        in_pdaf,
                                                        p_valid: dr.p_valid,
                                                        p_alias: 0.0,
                                                        p_bimodal: ep.hist.scene_bimodal,
                                                        stack_k: 1,
                                                        r_crit_p,
                                                        raw_val_p: dr.dp_p,
                                                        raw_sig_p: dr.sig_p,
                                                        true_val_p: tdp,
                                                    });
                                                }
                                                let np_d2_ok = !arm.conj_sched.no_pdaf_guard
                                                    || in_pdaf
                                                    || (dr.p_valid >= 0.60 && dr.sig_p <= 15.0);
                                                if dr.p_valid >= tune.dfd_min_valid
                                                    && dr.sig_p <= tune.dfd_pre_max_sig_p
                                                    && r2_lead >= 12.0
                                                    && np_d2_ok
                                                {
                                                    let (ddp, dsc) = if conj_full {
                                                        if let Some(cd) = build_conj_dfd(
                                                            arm,
                                                            &dr,
                                                            setup.ev,
                                                            in_pdaf,
                                                            ep.hist.scene_bimodal,
                                                            r_crit_um,
                                                        ) {
                                                            ep.last_d2_poses = dr.d2_poses;
                                                            ep.last_dfd_end = Some(dr.end_pose);
                                                            ctrl.record_conj_pre_s1_dfd(
                                                                &cd,
                                                                plant.motor_pulse(),
                                                                plant.dir(),
                                                            );
                                                            (
                                                                cd.defocus_um / gr4::UM_PER_STEP,
                                                                cd.sigma_um / gr4::UM_PER_STEP,
                                                            )
                                                        } else {
                                                            (
                                                                dr.dp_p,
                                                                (dr.sig_p * tune.dfd_sig_scale)
                                                                    .max(tune.dfd_sig_floor_p),
                                                            )
                                                        }
                                                    } else {
                                                        (
                                                            dr.dp_p,
                                                            (dr.sig_p * tune.dfd_sig_scale)
                                                                .max(tune.dfd_sig_floor_p),
                                                        )
                                                    };
                                                    let o2 = make_obs(
                                                        AfqwHeadKind::Defocus,
                                                        ddp,
                                                        dsc,
                                                        tune.student_t_df,
                                                        false,
                                                        gft.fobs.obs.timestamp_ms,
                                                        sp.sig,
                                                    );
                                                    if let (Some(tc), _) = ctrl
                                                        .observe_pre_s1_neural_move(
                                                            &o2, &gft.fobs, 0.75, 1.0, true,
                                                        )
                                                    {
                                                        let (mv2, _, sp2) =
                                                            apply_pre_cmd(&mut plant, tc, r2_lead);
                                                        if mv2 > 0 {
                                                            total_moved += mv2;
                                                            rem_lead = (r2_lead - sp2).max(0.0);
                                                            ring.clear();
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // Fallback park when `SP` deferred classical park (or `scene` did not fire)
                // and no neural pre-S1 move ran yet.
                if total_moved == 0
                    && arm.park_shrink.is_some()
                    && arm.spec.park_mode != PreS1ParkMode::Off
                {
                    if let Some(pcmd) = ctrl.observe_pre_s1(&gf0.fobs) {
                        let (mv, _, spent) = apply_pre_cmd(&mut plant, pcmd, rem_lead);
                        if mv > 0 {
                            total_moved += mv;
                            rem_lead = (rem_lead - spent).max(0.0);
                            ring.clear();
                        }
                    }
                }
            }
        }

        if total_moved > 0 {
            if rem_lead >= t_lv {
                let raw_c = (rem_lead / t_lv).floor() as u32;
                let last_u = (rem_lead - f64::from(raw_c) * t_lv).max(0.0);
                let max_after = if is_g4b && arm.sp.is_some() && setup.ev <= -1.5 {
                    8
                } else {
                    3
                };
                let completed = raw_c.clamp(1, max_after);
                let mut latest = None;
                for back in (0..completed).rev() {
                    let slot_u = last_u + f64::from(back) * t_lv;
                    let is_last = back == 0;
                    if jump_at_s1 && is_last {
                        ring.clear();
                    }
                    let fsc = if jump_at_s1 && !is_last {
                        req.pre_scene
                    } else {
                        req.scene
                    };
                    let mut gf = sample_gframe(
                        &env,
                        fsc,
                        &plant,
                        GFrameReq {
                            mode: idle,
                            coadd: 1,
                            is_pre: true,
                            t_mid_ms: -(slot_u + 0.5 * idle_exp_ms),
                            delivery_ms: -slot_u,
                            true_blur_um: 0.0,
                            obs_blur_um: 0.0,
                            vel_pps: 0.0,
                            gyro_ov: if is_last { s1_gyro_ov } else { None },
                            want_roi: is_last && want_dfd,
                        },
                        Some(&mut ring),
                        &mut scratch,
                        (&mut rng, &mut ml_rng),
                    );
                    gf.fobs.frame_age_ms = slot_u + 0.5 * idle_exp_ms;
                    latest = Some(gf);
                }
                latest
            } else {
                if req.whip == WhipMode::GyroWhipPanS1 {
                    pending_pan_gyro = true;
                }
                None
            }
        } else {
            Some(sample_s1_idle(
                &plant,
                &mut ring,
                &mut scratch,
                &mut rng,
                &mut ml_rng,
            ))
        }
    } else {
        // S1-only (0 pre-S1 motor).
        if arm.spec.pre_mode == Gr4wPreMode::S1AsyncScene && !pre_pan_fast {
            if let Some(sp) = req.pre_sc_pred {
                tel.scene_calls += u64::from(sp.n_forwards);
                if sp.expert_switched {
                    tel.moe_switches += 1;
                }
                if sp.n_forwards > 1 {
                    tel.u5_dirty_sum += sp.dirty_frac;
                    tel.u5_dirty_n += 1;
                    if sp.is_kf_last {
                        tel.u5_kf_frames += 1;
                    }
                }
                let call_mwh = if sp.n_forwards > 1 {
                    (sp.kf_mj + sp.last_mj) * MJ_TO_MWH
                } else {
                    sp.kf_mj * MJ_TO_MWH
                };
                let sw_extra = (sp.kf_mj - sp.last_mj).max(0.0) * MJ_TO_MWH;
                pre_comp_mwh += call_mwh.max(sp.sust_mw * G4B_WINDOW_MS / 3.6e6 + sw_extra);
                ep.apply_scene_meta(&sp, tune.use_scene_fg_mask);
                ep.need_sig_check = true;
                if req.record_diag {
                    diags.push(DiagErr {
                        head: 0,
                        err_p: f64::from(sp.pred[0]) - true_pre_p,
                        sig_p: ep.hist.scene_fg_sig_p,
                    });
                }
            }
        }
        let n_pre = gr4_pre_s1_stationary_ring_slots(
            idle,
            plant.s1_phase_u_ms(),
            setup.pre_s1_gyro[0].hypot(setup.pre_s1_gyro[1]),
            stack_cap,
        );
        if n_pre > 1 {
            let mut pre_rng = SimRng::from_seed(rng.next_u64() ^ 0x5A41_4632_4452_4E47);
            for back in (1..n_pre).rev() {
                let slot_u = plant.s1_phase_u_ms() + f64::from(back) * t_lv;
                let mut gf = sample_gframe(
                    &env,
                    req.scene,
                    &plant,
                    GFrameReq {
                        mode: idle,
                        coadd: 1,
                        is_pre: false,
                        t_mid_ms: -(slot_u + 0.5 * idle_exp_ms),
                        delivery_ms: -slot_u,
                        true_blur_um: 0.0,
                        obs_blur_um: 0.0,
                        vel_pps: 0.0,
                        gyro_ov: None,
                        want_roi: false,
                    },
                    Some(&mut ring),
                    &mut scratch,
                    (&mut pre_rng, &mut ml_rng),
                );
                gf.fobs.frame_age_ms = 0.5 * idle_exp_ms;
                let _ = ctrl.observe_pre_s1(&gf.fobs);
            }
        }
        let mut pre_gf = sample_gframe(
            &env,
            req.scene,
            &plant,
            GFrameReq {
                mode: idle,
                coadd: 1,
                is_pre: true,
                t_mid_ms: -plant.pre_s1_frame_age_ms(),
                delivery_ms: -plant.s1_phase_u_ms(),
                true_blur_um: 0.0,
                obs_blur_um: 0.0,
                vel_pps: 0.0,
                gyro_ov: s1_gyro_ov,
                want_roi: want_dfd,
            },
            (stack_cap > 1 || use_raw).then_some(&mut ring),
            &mut scratch,
            (&mut rng, &mut ml_rng),
        );
        pre_gf.fobs.frame_age_ms = plant.pre_s1_frame_age_ms();
        let mut live = pre_gf.fobs.clone();
        live.is_pre_s1_cached = false;
        let live_age = 0.5 * idle_exp_ms;
        live.frame_age_ms = live_age;
        let u_ms = plant.s1_phase_u_ms();
        if let Some(ref mut zp) = live.zaf_profile {
            zp.effective_age_ms = (zp.effective_age_ms - (u_ms as f32)).max(live_age as f32);
        }
        if let Some(ref mut zr) = live.zaf_raw {
            let sub = (u_ms * 4.0).round().clamp(0.0, 65_535.0) as u16;
            let mn = (live_age * 4.0).round().clamp(0.0, 65_535.0) as u16;
            zr.effective_age_q2 = zr.effective_age_q2.saturating_sub(sub).max(mn);
        }
        let _ = ctrl.observe_pre_s1(&live);
        Some(pre_gf)
    };

    let opt_s1_start = plant.optical_pulse();
    let s1_sync_ms = (t_lv - plant.s1_phase_u_ms()).max(0.0);
    let mut ml_ms_tot = 0.0_f64;
    let mut f7_ms_tot = 0.0_f64;
    let mut slip_ms_tot = 0.0_f64;
    let mut post_ml_mwh = 0.0_f64;
    let mut scene_staged_s1 = false;
    let mut sig_rgb = Vec::new();

    let mut stage_step = |gf: &GFrame,
                          pl: &Gr4MultiRatePlant,
                          ctrl: &mut BayesAfController,
                          ep: &mut EpState,
                          tel: &mut Gr4wTel,
                          diags: &mut Vec<DiagErr>,
                          ml_rng: &mut SimRng,
                          is_s1: bool|
     -> Result<(f64, f64, f64), String> {
        if !arm.spec.has_ml() || (conj_full && ctrl.conj_bracket_active()) {
            return Ok((0.0, 0.0, 0.0));
        }
        let mut lat = 0.0_f64;
        let mut f7m = 0.0_f64;
        let mut emwh = 0.0_f64;
        let fobs = &gf.fobs;
        let panning = fobs.gyro_omega_rad_s() > ZAF_RING_PAN_INVALIDATE_RAD_S;
        let mut jumped = false;
        if ep.need_sig_check {
            ep.need_sig_check = false;
            if let Some(lv) = req.lv {
                if sig_rgb.is_empty() {
                    sig_rgb.resize(GR4W_LV_W * GR4W_LV_H * 3, 0.0);
                }
                let lr = (pl.optical_pulse() - gr4::INFINITY_POS_STEPS) as f32;
                if let Some(csig) =
                    lv.render_rgb01(lr, &gf.true_exp, fobs.obs.ev, (0, 0), ml_rng, &mut sig_rgb)
                {
                    if let Some(ps) = ep.pre_sig {
                        jumped = ps.is_scene_jump(&csig, &fcfg);
                    }
                    ctrl.stage_afqw_scene_signature(csig);
                }
                tel.sig_checks += 1;
                lat += GR4W_SIG_LAT_MS_800;
                emwh += ON_S1_POWER_MW * GR4W_SIG_LAT_MS_800 / 3.6e6;
            }
        }
        if panning || jumped {
            let had_pre = ep.pre_sig.is_some();
            ep.flush_scene_and_hist();
            if conj_full {
                ctrl.flush_conj_on_discontinuity(if panning {
                    DarkStackFlushReason::GyroPan
                } else {
                    DarkStackFlushReason::SceneSignatureJump
                });
                if jumped || (panning && had_pre) {
                    tel.pre_flushes += 1;
                }
            }
            if panning {
                return Ok((lat, f7m, emwh));
            }
        }
        let in_pdaf = fobs.obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
        let cur_nom =
            f64::from(nom_opt_pulse(pl.motor_pulse(), pl.dir()) - gr4::INFINITY_POS_STEPS);
        let cur_true_dp = true_s1_p - f64::from(pl.optical_pulse() - gr4::INFINITY_POS_STEPS);

        // S1 async or sync SceneNet-U soft prior/guide (0 pre-S1 motor).
        if is_s1 && !scene_staged_s1 && (!tune.scene_on_s1_only_no_pdaf || !in_pdaf) {
            if arm.spec.pre_mode == Gr4wPreMode::S1AsyncScene && ep.hist.has_scene {
                scene_staged_s1 = true;
                if ep.hist.scene_conf >= tune.scene_min_conf
                    && ep.hist.scene_fg_sig_p <= tune.scene_max_sig_p
                    && ep.hist.scene_fg_rel_p <= tune.scene_max_p_rel
                {
                    if conj_full {
                        if let Some(ref sp) = req.pre_sc_pred {
                            if let Some(cso) =
                                build_conj_scene(arm, sp, ep, fobs.obs.ev, in_pdaf, r_crit_um)
                            {
                                ep.hist.scene_fg_rel_p = cso.z_fg_um / gr4::UM_PER_STEP;
                                ep.hist.scene_fg_sig_p = cso.sigma_fg_um / gr4::UM_PER_STEP;
                                let _ = ctrl.set_conj_scene(cso);
                            }
                        }
                    } else {
                        let sig_c = (ep.hist.scene_fg_sig_p * tune.scene_sig_scale)
                            .max(tune.scene_sig_floor_p);
                        let obs = make_obs(
                            AfqwHeadKind::Scene,
                            ep.hist.scene_fg_rel_p - cur_nom,
                            sig_c,
                            tune.student_t_df,
                            in_pdaf,
                            fobs.obs.timestamp_ms,
                            None,
                        );
                        let _ = ctrl.stage_afqw_observation(obs);
                    }
                }
            } else if arm.spec.scene_sync_s1 {
                if let Some(sp) = req.s1_sc_pred {
                    scene_staged_s1 = true;
                    tel.scene_calls += 1;
                    lat += sp.kf_ms;
                    emwh += sp.kf_mj * MJ_TO_MWH;
                    ep.apply_scene_meta(&sp, tune.use_scene_fg_mask);
                    if conj_full {
                        if let Some(cso) =
                            build_conj_scene(arm, &sp, ep, fobs.obs.ev, in_pdaf, r_crit_um)
                        {
                            ep.hist.scene_fg_rel_p = cso.z_fg_um / gr4::UM_PER_STEP;
                            ep.hist.scene_fg_sig_p = cso.sigma_fg_um / gr4::UM_PER_STEP;
                            let _ = ctrl.set_conj_scene(cso);
                        }
                    } else {
                        let sig_c = (ep.hist.scene_fg_sig_p * tune.scene_sig_scale)
                            .max(tune.scene_sig_floor_p);
                        let obs = make_obs(
                            AfqwHeadKind::Scene,
                            ep.hist.scene_fg_rel_p - cur_nom,
                            sig_c,
                            tune.student_t_df,
                            in_pdaf,
                            fobs.obs.timestamp_ms,
                            None,
                        );
                        let _ = ctrl.stage_afqw_observation(obs);
                    }
                }
            }
        }

        // On-S1 SplitPupilNet-UT (strictly inside PDAF only!).
        // In `conj_full`, never skip a fresh post-move pose or increased dark-stack `K`!
        let sp_skip_tight = !conj_full && tune.sp_skip_if_tight_dof > 0.0 && {
            let sn = ctrl.belief_snapshot();
            sn.phase_hits > 0 && sn.local_sigma_um <= tune.sp_skip_if_tight_dof * sn.r_crit_um
        };
        if in_pdaf && arm.sp.is_some() && !sp_skip_tight && ep.sp_on_s1 < tune.sp_on_s1_max_calls {
            if !setup.has_pdaf {
                tel.sp_outer_calls += 1;
            }
            let mp = pl.motor_pulse();
            let md = pl.dir();
            if let Some(sr) = call_sp(arm, ep, fobs, mp, md, tel)? {
                ep.sp_on_s1 += 1;
                lat += sr.lat_ms;
                f7m += sr.f7_ms;
                emwh += sr.e_mwh;
                let cal_sp_opt = if conj_full {
                    build_conj_sp(arm, &sr, fobs.obs.ev, r_crit_um)
                } else {
                    None
                };
                if req.record_diag {
                    let (edp, esg) = cal_sp_opt.map_or((sr.dp_p, sr.sig_p), |c| {
                        (
                            c.defocus_um / gr4::UM_PER_STEP,
                            c.sigma_um / gr4::UM_PER_STEP,
                        )
                    });
                    diags.push(DiagErr {
                        head: 1,
                        err_p: edp - cur_true_dp,
                        sig_p: esg,
                    });
                }
                if req.record_oof {
                    oofs.push(TrainOofRec::Obs {
                        arm_id: arm.spec.id.clone(),
                        model_id: arm.spec.sp_id.as_deref().unwrap_or("").to_owned(),
                        scene_id: req.scene.id.clone(),
                        trial_idx: req.trial_idx,
                        alpha: req.alpha,
                        step: ep.hist.step,
                        is_pre: false,
                        head: "sp",
                        ev: fobs.obs.ev,
                        in_pdaf: true,
                        p_valid: sr.p_valid,
                        p_alias: sr.p_alias,
                        p_bimodal: sr.p_bim,
                        stack_k: sr.stack_k,
                        r_crit_p,
                        raw_val_p: sr.raw_dp_p,
                        raw_sig_p: sr.raw_sig_p,
                        true_val_p: cur_true_dp,
                    });
                }
                if sr.p_valid >= tune.sp_min_valid && sr.p_alias < tune.sp_max_alias {
                    ep.hist.n_sp_obs += 1;
                    ep.sp_prev = Some((mp, md, sr.dp_p, sr.sig_p));
                    if conj_full {
                        if let Some(cso) = build_conj_sp(arm, &sr, fobs.obs.ev, r_crit_um) {
                            ep.hist.last_sp_dp_p = cso.defocus_um / gr4::UM_PER_STEP;
                            ep.hist.last_sp_sig_p = cso.sigma_um / gr4::UM_PER_STEP;
                            let _ = ctrl.stage_conj_sp(cso);
                        }
                    } else {
                        if sr.can_cal_gain {
                            ctrl.fuse_external_dr_cal(Some((sr.g_hat, tune.sp_gain_info)), None);
                        }
                        let sig_c = (sr.sig_p * tune.sp_sig_scale).max(tune.sp_sig_floor_p);
                        let obs = make_obs(
                            AfqwHeadKind::SplitPupil,
                            sr.dp_p,
                            sig_c,
                            tune.student_t_df,
                            true,
                            fobs.obs.timestamp_ms,
                            None,
                        );
                        let _ = ctrl.stage_afqw_observation(obs);
                    }
                }
            }
        }

        // On-S1 DefocusNet-2 / DefocusNet-3 (strictly phase-free!).
        if let Some(ref rs) = gf.roi {
            ep.push_roi(rs.clone());
            let sp_empty = if conj_full {
                ctrl.conj_channels().is_none_or(|c| c.sp_obs_count() == 0)
            } else {
                ctrl.belief_snapshot().phase_hits == 0
            };
            let new_pose = !conj_full
                || ep
                    .roi_hist
                    .last()
                    .is_some_and(|s| ep.last_dfd_end != Some((s.motor_p, s.dir)));
            let want_run = (!in_pdaf || (tune.dfd_on_pdaf_miss && sp_empty))
                && new_pose
                && !ctrl.conj_prefers_direct_bracket(fobs);
            if want_run && ep.dfd_on_s1 < tune.dfd_on_s1_max_calls && ep.roi_hist.len() >= 2 {
                if let Some(dr) = call_dfd(arm, ep, fobs.obs.ev, hw, true, tel)? {
                    ep.dfd_on_s1 += 1;
                    lat += dr.lat_ms;
                    emwh += dr.e_mwh;
                    let cal_dfd_opt = if conj_full {
                        build_conj_dfd(
                            arm,
                            &dr,
                            fobs.obs.ev,
                            in_pdaf,
                            ep.hist.scene_bimodal,
                            r_crit_um,
                        )
                    } else {
                        None
                    };
                    if req.record_diag {
                        let (edp, esg) = cal_dfd_opt.map_or((dr.dp_p, dr.sig_p), |c| {
                            (
                                c.defocus_um / gr4::UM_PER_STEP,
                                c.sigma_um / gr4::UM_PER_STEP,
                            )
                        });
                        diags.push(DiagErr {
                            head: if dr.is_3 { 3 } else { 2 },
                            err_p: edp - cur_true_dp,
                            sig_p: esg,
                        });
                    }
                    if req.record_oof {
                        let mid = (if dr.is_3 {
                            arm.spec.d3_id.as_deref()
                        } else {
                            arm.spec.d2_id.as_deref()
                        })
                        .unwrap_or("")
                        .to_owned();
                        oofs.push(TrainOofRec::Obs {
                            arm_id: arm.spec.id.clone(),
                            model_id: mid,
                            scene_id: req.scene.id.clone(),
                            trial_idx: req.trial_idx,
                            alpha: req.alpha,
                            step: ep.hist.step,
                            is_pre: false,
                            head: if dr.is_3 { "dfd3" } else { "dfd2" },
                            ev: fobs.obs.ev,
                            in_pdaf,
                            p_valid: dr.p_valid,
                            p_alias: 0.0,
                            p_bimodal: ep.hist.scene_bimodal,
                            stack_k: 1,
                            r_crit_p,
                            raw_val_p: dr.dp_p,
                            raw_sig_p: dr.sig_p,
                            true_val_p: cur_true_dp,
                        });
                    }
                    if dr.p_valid >= tune.dfd_min_valid && dr.sig_p <= tune.dfd_on_s1_max_sig_p {
                        if dr.is_3 {
                            ep.hist.n_dfd3_obs += 1;
                        } else {
                            ep.hist.n_dfd2_obs += 1;
                        }
                        if conj_full {
                            if let Some(cd) = build_conj_dfd(
                                arm,
                                &dr,
                                fobs.obs.ev,
                                in_pdaf,
                                ep.hist.scene_bimodal,
                                r_crit_um,
                            ) {
                                ep.last_d2_poses = dr.d2_poses;
                                ep.last_dfd_end = Some(dr.end_pose);
                                let _ = ctrl.stage_conj_dfd(cd);
                            }
                        } else {
                            if dr.mixed_flank {
                                ctrl.fuse_external_dr_cal(
                                    None,
                                    Some((dr.lash_hat, tune.dfd_lash_info)),
                                );
                            }
                            let sig_c = (dr.sig_p * tune.dfd_sig_scale).max(tune.dfd_sig_floor_p);
                            let obs = make_obs(
                                AfqwHeadKind::Defocus,
                                dr.dp_p,
                                sig_c,
                                tune.student_t_df,
                                false,
                                fobs.obs.timestamp_ms,
                                None,
                            );
                            let _ = ctrl.stage_afqw_observation(obs);
                        }
                    }
                }
            }
        }
        Ok((lat, f7m, emwh))
    };

    type PolForkSnap = (f64, bool, bool, f64, bool, [f32; 28], [f32; 28]);
    // Pre-step on-policy `PolicyNetS8 v2/v3` (+ optional `--split train` counterfactual recorder).
    let stage_policy_v2 = |fobs_opt: Option<&AfFrameObs>,
                           pl: &Gr4MultiRatePlant,
                           ctrl: &mut BayesAfController,
                           ep: &mut EpState,
                           tel: &mut Gr4wTel,
                           at_s1: bool|
     -> Result<(f64, f64, Option<PolForkSnap>), String> {
        let want_stage = conj_full
            && (arm.spec.policy_v3 || arm.spec.policy_v2 || arm.spec.stage_conj_policy)
            && arm.pol.is_some();
        let want_rec = conj_full && req.record_oof && arm.spec.record_diag;
        if !want_stage && !want_rec {
            return Ok((0.0, 0.0, None));
        }
        let Some(fobs) = fobs_opt else {
            return Ok((0.0, 0.0, None));
        };
        if !ctrl.prepare_conj_step(fobs, at_s1) {
            return Ok((0.0, 0.0, None));
        }
        let Some(post) = ctrl.conj_posterior() else {
            return Ok((0.0, 0.0, None));
        };
        if post.n_sensor_obs == 0 {
            return Ok((0.0, 0.0, None));
        }
        let (dsk, csnr) = ctrl.conj_stack_and_cdaf_snr().unwrap_or((1, 0.0));
        let rflags = ctrl.conj_regime_flags().unwrap_or((false, false, 0));
        let snap = ctrl.belief_snapshot();
        let in_pdaf = fobs.obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
        let occ = FrameOcclusionCues::from_frame(
            fobs,
            post.map_z_um - snap.opt_z_um,
            snap.r_crit_um,
            false,
        );
        let pinp = ConjPolicyStateInput {
            post: &post,
            snap: &snap,
            hist: &ep.hist,
            occ,
            dark_stack_k: dsk,
            cdaf_snr: csnr,
            ev: fobs.obs.ev,
            elapsed_ms: pl.time_ms,
            cur_dir: pl.dir(),
            has_pdaf: in_pdaf,
            hv_ratio: observable_hv_ratio(fobs),
        };
        let (st_rec, st_rec_v3) = if want_rec {
            (
                build_conj_policy_state_28(&pinp),
                build_conj_policy_v3_state_28(&pinp, req.alpha, rflags, None),
            )
        } else {
            ([0.0; 28], [0.0; 28])
        };
        let rec_info = if want_rec {
            // Evaluate exact 1-step commit outcome on a cloned plant (zero mutation of `pl`).
            let tgt_rel = (post.map_z_um / gr4::UM_PER_STEP).round() as i32;
            let tgt_opt =
                (gr4::INFINITY_POS_STEPS + tgt_rel).clamp(gr4::POS_MIN_STEPS, gr4::POS_MAX_STEPS);
            let cur_m = pl.motor_pulse();
            let cur_nom = nom_opt_pulse(cur_m, pl.dir());
            let dp_nom = tgt_opt - cur_nom;
            let lock_cmd = if dp_nom == 0 {
                FrameAfCommand::Finish(AfStatus::Locked)
            } else {
                let tgt_cmd = if dp_nom > 0 {
                    tgt_opt
                } else {
                    tgt_opt - NOM_LASH_P
                }
                .clamp(gr4::POS_MIN_STEPS, gr4::POS_MAX_STEPS);
                FrameAfCommand::MoveAndFinish {
                    via_pulse: None,
                    target_pulse: tgt_cmd,
                    max_pps: gr4::MAX_SLEW_SPS,
                    confirm_frame: false,
                    status: AfStatus::Locked,
                }
            };
            let mut fork = pl.clone();
            let t0 = fork.time_ms;
            let _ = fork.execute(lock_cmd);
            let e_um = (fork.optical_extension_um() - req.scene.subject_z_um).abs();
            let c_um = gr4_coc_um(e_um, cfg.shooting_aperture_f);
            Some((
                t0,
                c_um <= GR4_COC_CRIT_UM,
                c_um > GR4_COC_FALSE_LOCK_UM,
                (fork.time_ms - t0).max(0.0),
                in_pdaf,
                st_rec,
                st_rec_v3,
            ))
        } else {
            None
        };
        if !want_stage {
            return Ok((0.0, 0.0, rec_info));
        }
        let Some((ref pm, prof)) = arm.pol else {
            return Ok((0.0, 0.0, rec_info));
        };
        let st_infer = if arm.spec.policy_v3 {
            build_conj_policy_v3_state_28(&pinp, req.alpha, rflags, None)
        } else {
            build_staged_policy_features_28(arm.spec.policy_v2, &pinp)
        };
        let po = pm.infer_policy(&st_infer).map_err(|e| e.to_string())?;
        tel.pol_calls += 1;
        let cold = !ep.pol_warm;
        ep.pol_warm = true;
        let ms = if cold {
            prof.ms_800_cold_switch
        } else {
            prof.ms_800_warm
        };
        let mj = if cold {
            prof.e_mj_cold_switch
        } else {
            prof.e_mj_hot
        };
        let em = (mj * MJ_TO_MWH).max(ON_S1_POWER_MW * ms / 3.6e6);
        let decoded = if arm.spec.policy_v3 {
            arm.policy_cal.calibrate_for_zone(&po.pred, in_pdaf)
        } else {
            decode_staged_policy_logits(arm.spec.policy_v2, &arm.policy_cal, &po.pred)
        };
        if let Some((hint, p_brk)) = decoded {
            ctrl.stage_conj_policy(hint, p_brk);
        }
        Ok((ms, em, rec_info))
    };

    let run_policy = |cmd: FrameAfCommand,
                      fobs_opt: Option<&AfFrameObs>,
                      pl: &Gr4MultiRatePlant,
                      ctrl: &mut BayesAfController,
                      ep: &mut EpState,
                      tel: &mut Gr4wTel|
     -> Result<(FrameAfCommand, f64, f64), String> {
        if conj_full && (arm.spec.policy_v3 || arm.spec.policy_v2 || arm.spec.stage_conj_policy) {
            return Ok((cmd, 0.0, 0.0));
        }
        let Some((ref pm, prof)) = arm.pol else {
            return Ok((cmd, 0.0, 0.0));
        };
        let Some(fobs) = fobs_opt else {
            return Ok((cmd, 0.0, 0.0));
        };
        // Skip executing PolicyNetS8 on non-lock commands (zero discarded calls).
        if !matches!(
            cmd,
            FrameAfCommand::Finish(AfStatus::Locked)
                | FrameAfCommand::MoveAndFinish {
                    status: AfStatus::Locked,
                    ..
                }
        ) {
            return Ok((cmd, 0.0, 0.0));
        }
        let snap = ctrl.belief_snapshot();
        let in_pdaf = fobs.obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
        let st = build_policy_state_28(
            &snap,
            &ep.hist,
            fobs.obs.ev,
            pl.time_ms,
            pl.dir(),
            in_pdaf,
            observable_hv_ratio(fobs),
        );
        let po = pm.infer_policy(&st).map_err(|e| e.to_string())?;
        tel.pol_calls += 1;
        let cold = !ep.pol_warm;
        ep.pol_warm = true;
        let ms = if cold {
            prof.ms_800_cold_switch
        } else {
            prof.ms_800_warm
        };
        let mj = if cold {
            prof.e_mj_cold_switch
        } else {
            prof.e_mj_hot
        };
        let em = (mj * MJ_TO_MWH).max(ON_S1_POWER_MW * ms / 3.6e6);
        let hint = NeuralPolicyHint {
            p_hit_lock: sigmoid(f64::from(po.pred[0])),
            p_fl_lock: sigmoid(f64::from(po.pred[1])),
            p_hit_verify: sigmoid(f64::from(po.pred[2])),
            p_fl_verify: sigmoid(f64::from(po.pred[3])),
            pred_verify_dt_ms: (sigmoid(f64::from(po.pred[4])) * 220.0).clamp(4.0, 220.0),
        };
        let guarded = ctrl.guard_commit_with_policy(cmd, pl.time_ms, hint);
        Ok((guarded, ms, em))
    };

    let (mut s1_lat, s1_f7, mut s1_em) = if let Some(ref gf) = on_s1_cache {
        stage_step(
            gf,
            &plant,
            &mut ctrl,
            &mut ep,
            &mut tel,
            &mut diags,
            &mut ml_rng,
            true,
        )?
    } else {
        (0.0, 0.0, 0.0)
    };
    let mut pol_oofs: Vec<TrainOofRec> = Vec::new();
    let mut push_pol_rec = |ri: Option<PolForkSnap>,
                            c: &FrameAfCommand,
                            brk_now: bool,
                            is_brk_lock: bool,
                            step: u32,
                            ev: f64| {
        if let Some((t0, lhit, lfl, ldt, ipd, st, st_v3)) = ri {
            let locked_now = matches!(
                c,
                FrameAfCommand::Finish(AfStatus::Locked)
                    | FrameAfCommand::MoveAndFinish {
                        status: AfStatus::Locked,
                        ..
                    }
            );
            pol_oofs.push(TrainOofRec::Pol {
                arm_id: arm.spec.id.clone(),
                scene_id: req.scene.id.clone(),
                trial_idx: req.trial_idx,
                alpha: req.alpha,
                step,
                ev,
                in_pdaf: ipd,
                base_locked: locked_now,
                base_bracketed: brk_now,
                is_bracket_lock: is_brk_lock,
                t_step_ms: t0,
                lock_dt_ms: ldt,
                lock_hit: lhit,
                lock_fl: lfl,
                ep_hit: false,
                ep_fl: false,
                ep_rem_dt_ms: 0.0,
                ep_used_bracket: false,
                state28: st,
                state28_v3: st_v3,
            });
        }
    };

    // Post-fit `ConjBracket` Lorentzian peak audit for `PolicyNetS8 v3` (+ optional `--split train`
    // rollout recorder; exact measured profile latency/energy billing — `0.030 ms` warm / `0.031 ms`
    // cold-switch — and zero discarded calls when `policy_v3 = false`).
    let audit_bracket_v3 = |cmd: FrameAfCommand,
                            fobs: &AfFrameObs,
                            pl: &Gr4MultiRatePlant,
                            ctrl: &mut BayesAfController,
                            ep: &mut EpState,
                            tel: &mut Gr4wTel|
     -> Result<(FrameAfCommand, f64, f64, Option<PolForkSnap>), String> {
        let want_audit = conj_full && arm.spec.policy_v3 && arm.pol.is_some();
        let want_rec = conj_full && req.record_oof && arm.spec.record_diag;
        if !want_audit && !want_rec {
            return Ok((cmd, 0.0, 0.0, None));
        }
        let is_lock = matches!(
            cmd,
            FrameAfCommand::Finish(AfStatus::Locked)
                | FrameAfCommand::MoveAndFinish {
                    status: AfStatus::Locked,
                    ..
                }
        );
        if !is_lock {
            return Ok((cmd, 0.0, 0.0, None));
        }
        let Some(blk) = ctrl.last_conj_bracket_lock() else {
            return Ok((cmd, 0.0, 0.0, None));
        };
        let (dsk, csnr) = ctrl.conj_stack_and_cdaf_snr().unwrap_or((1, blk.prom_snr));
        let rflags = ctrl.conj_regime_flags().unwrap_or((false, false, 0));
        let snap = ctrl.belief_snapshot();
        let in_pdaf = fobs.obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
        let dummy_post = ctrl
            .conj_posterior()
            .unwrap_or(gr_af_core::ConjugatePosterior {
                map_z_um: blk.z_lock_um,
                total_sigma_um: blk.sig_um,
                sensor_sigma_um: blk.sig_um,
                p_in_crit: 0.5,
                p_false_lock: 0.2,
                n_sensor_obs: u16::from(blk.n_pts),
                has_sp: false,
                has_dfd: false,
                has_cdaf_peak: true,
                has_scene: ep.hist.has_scene,
            });
        let occ = FrameOcclusionCues::from_frame(
            fobs,
            blk.z_lock_um - snap.opt_z_um,
            snap.r_crit_um,
            false,
        );
        let pinp = ConjPolicyStateInput {
            post: &dummy_post,
            snap: &snap,
            hist: &ep.hist,
            occ,
            dark_stack_k: dsk,
            cdaf_snr: csnr,
            ev: fobs.obs.ev,
            elapsed_ms: pl.time_ms,
            cur_dir: pl.dir(),
            has_pdaf: in_pdaf,
            hv_ratio: observable_hv_ratio(fobs),
        };
        let st_v3 = build_conj_policy_v3_state_28(&pinp, req.alpha, rflags, Some(blk));
        let brk_rec = if want_rec {
            let mut fork = pl.clone();
            let t0 = fork.time_ms;
            let _ = fork.execute(cmd);
            let e_um = (fork.optical_extension_um() - req.scene.subject_z_um).abs();
            let c_um = gr4_coc_um(e_um, cfg.shooting_aperture_f);
            Some((
                t0,
                c_um <= GR4_COC_CRIT_UM,
                c_um > GR4_COC_FALSE_LOCK_UM,
                (fork.time_ms - t0).max(0.0),
                in_pdaf,
                build_conj_policy_state_28(&pinp),
                st_v3,
            ))
        } else {
            None
        };
        if !want_audit {
            return Ok((cmd, 0.0, 0.0, brk_rec));
        }
        let Some((ref pm, prof)) = arm.pol else {
            return Ok((cmd, 0.0, 0.0, brk_rec));
        };
        let po = pm.infer_policy(&st_v3).map_err(|e| e.to_string())?;
        tel.pol_calls += 1;
        let cold = !ep.pol_warm;
        ep.pol_warm = true;
        let ms = if cold {
            prof.ms_800_cold_switch
        } else {
            prof.ms_800_warm
        };
        let mj = if cold {
            prof.e_mj_cold_switch
        } else {
            prof.e_mj_hot
        };
        let em = (mj * MJ_TO_MWH).max(ON_S1_POWER_MW * ms / 3.6e6);
        let new_cmd =
            if let Some((hint, p_brk)) = arm.policy_cal.calibrate_for_zone(&po.pred, in_pdaf) {
                let out = ctrl.audit_conj_bracket_lock(hint, p_brk, fobs, cmd);
                if out != cmd {
                    tel.bracket_pol_vetoes += 1;
                    if ctrl.conj_bracket_active() {
                        tel.bracket_fg_ext += 1;
                    }
                }
                out
            } else {
                cmd
            };
        Ok((new_cmd, ms, em, brk_rec))
    };

    let (pv2_ms0, pv2_em0, ri0) = stage_policy_v2(
        on_s1_cache.as_ref().map(|g| &g.fobs),
        &plant,
        &mut ctrl,
        &mut ep,
        &mut tel,
        true,
    )?;
    s1_lat += pv2_ms0;
    s1_em += pv2_em0;
    let mut cmd = ctrl.on_s1(on_s1_cache.as_ref().map(|g| &g.fobs));
    push_pol_rec(
        ri0,
        &cmd,
        ctrl.conj_bracket_active(),
        false,
        ep.hist.step,
        setup.ev,
    );
    let (gcmd, pms, pem) = run_policy(
        cmd,
        on_s1_cache.as_ref().map(|g| &g.fobs),
        &plant,
        &mut ctrl,
        &mut ep,
        &mut tel,
    )?;
    cmd = gcmd;
    s1_lat += pms;
    s1_em += pem;
    {
        let is_fin = matches!(
            cmd,
            FrameAfCommand::Finish(_) | FrameAfCommand::MoveAndFinish { .. }
        );
        let s0_sync = matches!(cmd, FrameAfCommand::WaitFrames { .. }).then_some(s1_sync_ms);
        let (ex, sl) = bill_gr4w_on_s1_latency(
            s1_lat,
            gr4::MIN_COMPUTE_MS,
            plant.active_mode().period_ms(),
            is_fin,
            s0_sync,
        );
        plant.time_ms += ex + sl;
        plant.post_s1_mwh += s1_em;
        ml_ms_tot += ex;
        f7_ms_tot += s1_f7;
        slip_ms_tot += sl;
        post_ml_mwh += s1_em;
    }

    let mut final_status = AfStatus::Failed;
    for _ in 0..MAX_EPISODE_STEPS {
        let pb = plant.total_pulses;
        let tr = plant.execute(cmd);
        if plant.total_pulses != pb {
            ring.clear();
        }
        if let Some(st) = tr.finished {
            final_status = st;
            break;
        }
        ep.hist.step += 1;
        let g_ov = if pending_pan_gyro {
            pending_pan_gyro = false;
            Some([0.65, 0.25])
        } else {
            None
        };
        let gf = sample_gframe(
            &env,
            req.scene,
            &plant,
            GFrameReq {
                mode: plant.active_mode(),
                coadd: tr.coadd_frames,
                is_pre: false,
                t_mid_ms: tr.integration_mid_ms,
                delivery_ms: plant.time_ms,
                true_blur_um: tr.in_motion_blur_um,
                obs_blur_um: tr.obs_in_motion_blur_um,
                vel_pps: tr.lens_velocity_pps,
                gyro_ov: g_ov,
                want_roi: want_dfd && !(conj_full && ctrl.conj_bracket_active()),
            },
            Some(&mut ring),
            &mut scratch,
            (&mut rng, &mut ml_rng),
        );
        let (mut slat, sf7, mut sem) = stage_step(
            &gf,
            &plant,
            &mut ctrl,
            &mut ep,
            &mut tel,
            &mut diags,
            &mut ml_rng,
            false,
        )?;
        let (pv2_ms, pv2_em, ri) =
            stage_policy_v2(Some(&gf.fobs), &plant, &mut ctrl, &mut ep, &mut tel, false)?;
        slat += pv2_ms;
        sem += pv2_em;
        cmd = ctrl.step(&gf.fobs);
        push_pol_rec(
            ri,
            &cmd,
            ctrl.conj_bracket_active(),
            false,
            ep.hist.step,
            gf.fobs.obs.ev,
        );
        let (bcmd, bms, bem, bri) =
            audit_bracket_v3(cmd, &gf.fobs, &plant, &mut ctrl, &mut ep, &mut tel)?;
        cmd = bcmd;
        slat += bms;
        sem += bem;
        push_pol_rec(
            bri,
            &cmd,
            ctrl.conj_bracket_active(),
            true,
            ep.hist.step,
            gf.fobs.obs.ev,
        );
        let (gcmd, pms, pem) =
            run_policy(cmd, Some(&gf.fobs), &plant, &mut ctrl, &mut ep, &mut tel)?;
        cmd = gcmd;
        slat += pms;
        sem += pem;
        let is_fin = matches!(
            cmd,
            FrameAfCommand::Finish(_) | FrameAfCommand::MoveAndFinish { .. }
        );
        let (ex, sl) = bill_gr4w_on_s1_latency(
            slat,
            gr4::MIN_COMPUTE_MS,
            plant.active_mode().period_ms(),
            is_fin,
            None,
        );
        plant.time_ms += ex + sl;
        plant.post_s1_mwh += sem;
        ml_ms_tot += ex;
        f7_ms_tot += sf7;
        slip_ms_tot += sl;
        post_ml_mwh += sem;
    }

    if let Some(st) = ctrl.afqw_stats() {
        tel.pre_moves += u64::from(st.pre_s1_moves);
        tel.pre_flushes += u64::from(st.pre_s1_flushes);
        tel.guided_hops += u64::from(st.guided_hops);
        for i in 0..3 {
            tel.on_s1_acc[i] += u64::from(st.on_s1_accepted[i]);
            tel.on_s1_rej[i] += u64::from(st.on_s1_rejected[i]);
        }
    }
    if let Some(gs) = ctrl.neural_guard_stats() {
        tel.h1_seeds += u64::from(gs.h1_seeds);
        tel.pol_defers += u64::from(gs.policy_defers);
        tel.pol_abstains += u64::from(gs.policy_abstains);
        tel.pre_trims += u64::from(gs.pre_s1_trims);
    }
    if let Some(ps) = ctrl.pre_s1_park_stats() {
        tel.park_moves += u64::from(ps.park_moves);
        tel.pre_flushes += u64::from(ps.pan_flushes + ps.scene_jump_flushes);
        tel.scene_shrunk_moves += u64::from(ps.scene_shrunk_moves);
        tel.scene_fallback_parks += u64::from(ps.scene_fallback_parks);
    }
    let mut used_brk = false;
    if let Some(cs) = ctrl.conj_stats() {
        used_brk = cs.bracket_entries > 0;
        tel.conj_brackets += u64::from(cs.bracket_entries);
        tel.conj_bracket_locks += u64::from(cs.bracket_locks);
        tel.conj_sp_updates += u64::from(cs.sp_updates);
        tel.conj_sp_stack_repl += u64::from(cs.sp_stack_replacements);
        tel.conj_d2_updates += u64::from(cs.dfd_d2_updates);
        tel.conj_d3_updates += u64::from(cs.dfd_d3_updates);
        tel.conj_d3_repl += u64::from(cs.dfd_d3_replacements);
        tel.conj_dark_waits += u64::from(cs.dark_stack_waits);
        tel.conj_dark_flushes += u64::from(cs.dark_stack_flushes);
        tel.pol_defers += u64::from(cs.policy_vetoes);
        tel.pol_abstains += u64::from(cs.policy_aborts);
        tel.conj_pol_fast += u64::from(cs.policy_fast_locks);
        tel.conj_pol_refines += u64::from(cs.policy_refines);
        tel.dfd_ambiguity_guards += u64::from(cs.dfd_ambiguity_guards);
    }

    let err_um = (plant.optical_extension_um() - req.scene.subject_z_um).abs();
    let coc_um = gr4_coc_um(err_um, cfg.shooting_aperture_f);
    let locked = final_status == AfStatus::Locked;
    let hit_crit = locked && coc_um <= GR4_COC_CRIT_UM;
    let false_lock = locked && coc_um > GR4_COC_FALSE_LOCK_UM;
    let duty = plant.pre_s1_duty();
    let duty_ok = if uses_pre_motor {
        duty <= PRE_TRIGGER_MAX_DUTY + 1e-6
    } else {
        plant.extra_pre_s1_mwh == 0.0 && duty == 0.0
    };
    let min_slew = f64::from((plant.optical_pulse() - opt_s1_start).unsigned_abs()) * 1_000.0
        / f64::from(gr4::MAX_SLEW_SPS);
    let lb = if hit_crit {
        req.kin_bound.0
    } else {
        req.kin_bound.1
    };
    for rec in &mut pol_oofs {
        if let TrainOofRec::Pol {
            t_step_ms,
            ep_hit,
            ep_fl,
            ep_rem_dt_ms,
            ep_used_bracket,
            ..
        } = rec
        {
            *ep_hit = hit_crit;
            *ep_fl = false_lock;
            *ep_rem_dt_ms = (plant.time_ms - *t_step_ms).max(0.0);
            *ep_used_bracket = used_brk;
        }
    }
    oofs.extend(pol_oofs);

    Ok((
        GTrial {
            lat_ms: plant.time_ms,
            hit_crit,
            false_lock,
            pre_motor_mwh: plant.extra_pre_s1_mwh,
            pre_comp_mwh,
            post_mwh: plant.post_s1_mwh,
            post_ml_mwh,
            duty_pct: 100.0 * duty,
            ml_ms: ml_ms_tot,
            f7_ms: f7_ms_tot,
            slip_ms: slip_ms_tot,
            saf: u32::from(!(plant.safety().is_clean() && duty_ok)),
            slew: u32::from(plant.time_ms + 1e-6 < min_slew),
            kin: u32::from(locked && !false_lock && plant.time_ms + 1e-6 < lb),
            tel,
        },
        diags,
        oofs,
    ))
}

/// Full 6-metric Pareto hypervolume summary (both `QLE` and `QLF` 3D boxes).
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Gr4wHv {
    pub n_points: usize,
    pub hv50: f64,
    pub hv_fl5: f64,
    pub hv_fl2: f64,
    pub hv_fl1: f64,
    pub hv95: f64,
    /// `(p50_ms, miss_pct, energy_mj)` matching `AF-PARETO-2A` (`HV_REF_ENERGY_MJ`).
    pub hv3d_qle: f64,
    /// `(p50_ms, miss_pct, fl_pct)` matching `pareto.rs` / `W3D` (`HV_REF_FALSE_LOCK_PCT`).
    pub hv3d_qlf: f64,
}

#[derive(Debug, Clone, Copy)]
struct Pt5 {
    p50: f64,
    p95: f64,
    miss: f64,
    fl: f64,
    e_mj: f64,
}

fn hv_of(pts: &[Pt5]) -> Gr4wHv {
    let p50: Vec<(f64, f64)> = pts.iter().map(|p| (p.p50, p.miss)).collect();
    let fl5: Vec<(f64, f64)> = pts
        .iter()
        .filter(|p| p.fl <= 5.0 + 1e-9)
        .map(|p| (p.p50, p.miss))
        .collect();
    let fl2: Vec<(f64, f64)> = pts
        .iter()
        .filter(|p| p.fl <= 2.0 + 1e-9)
        .map(|p| (p.p50, p.miss))
        .collect();
    let fl1: Vec<(f64, f64)> = pts
        .iter()
        .filter(|p| p.fl <= 1.0 + 1e-9)
        .map(|p| (p.p50, p.miss))
        .collect();
    let p95: Vec<(f64, f64)> = pts.iter().map(|p| (p.p95, p.miss)).collect();
    let qle: Vec<(f64, f64, f64)> = pts.iter().map(|p| (p.p50, p.miss, p.e_mj)).collect();
    let qlf: Vec<(f64, f64, f64)> = pts.iter().map(|p| (p.p50, p.miss, p.fl)).collect();
    Gr4wHv {
        n_points: pts.len(),
        hv50: hypervolume_2d_normalized(&p50, HV_REF_P50_MS, HV_REF_MISS_CRIT_PCT),
        hv_fl5: hypervolume_2d_normalized(&fl5, HV_REF_P50_MS, HV_REF_MISS_CRIT_PCT),
        hv_fl2: hypervolume_2d_normalized(&fl2, HV_REF_P50_MS, HV_REF_MISS_CRIT_PCT),
        hv_fl1: hypervolume_2d_normalized(&fl1, HV_REF_P50_MS, HV_REF_MISS_CRIT_PCT),
        hv95: hypervolume_2d_normalized(&p95, HV_REF_P95_MS, HV_REF_MISS_CRIT_PCT),
        hv3d_qle: hypervolume_3d_normalized(
            &qle,
            HV_REF_P50_MS,
            HV_REF_MISS_CRIT_PCT,
            HV_REF_ENERGY_MJ,
        ),
        hv3d_qlf: hypervolume_3d_normalized(
            &qlf,
            HV_REF_P50_MS,
            HV_REF_MISS_CRIT_PCT,
            HV_REF_FALSE_LOCK_PCT,
        ),
    }
}

fn raw_pts(
    sweeps: &BTreeMap<(PlantRealism, &'static str), Vec<Vec<RawTrial>>>,
    realism: PlantRealism,
    ids: &[&str],
    idxs: &[usize],
) -> Vec<Pt5> {
    let nf = idxs.len().max(1) as f64;
    let mut out = Vec::new();
    for &id in ids {
        let Some(runs) = sweeps.get(&(realism, id)) else {
            continue;
        };
        for tr in runs {
            let mut lats: Vec<f64> = idxs.iter().map(|&i| tr[i].latency_ms).collect();
            lats.sort_by(f64::total_cmp);
            let h = idxs.iter().filter(|&&i| tr[i].hit_crit).count() as f64;
            let f = idxs.iter().filter(|&&i| tr[i].false_lock).count() as f64;
            let em = idxs
                .iter()
                .map(|&i| tr[i].extra_mwh + tr[i].post_s1_mwh)
                .sum::<f64>()
                / nf;
            out.push(Pt5 {
                p50: quantile_sorted(&lats, 0.50),
                p95: quantile_sorted(&lats, 0.95),
                miss: (100.0 - 100.0 * h / nf).clamp(0.0, 100.0),
                fl: 100.0 * f / nf,
                e_mj: mwh_to_mj(em),
            });
        }
    }
    out
}

#[derive(Debug, Clone, Serialize)]
pub struct Gr4wAlphaPt {
    pub config: String,
    pub alpha: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub hit_pct: f64,
    pub fl_pct: f64,
    pub pre_motor_mwh: f64,
    pub pre_comp_mwh: f64,
    pub post_mwh: f64,
    pub post_ml_mwh: f64,
    pub total_energy_mj: f64,
    pub db120_pct_per_shot: f64,
    pub pre_avg_mw: f64,
    pub mean_duty_pct: f64,
    pub max_duty_pct: f64,
    pub mean_ml_ms: f64,
    pub mean_f7_ms: f64,
    pub mean_slip_ms: f64,
}

fn summarize_pt(
    name: &str,
    alpha: f64,
    tr: &[GTrial],
    idxs: &[usize],
    win_ms: f64,
) -> (Gr4wAlphaPt, Pt5) {
    let nf = idxs.len().max(1) as f64;
    let mut lats: Vec<f64> = idxs.iter().map(|&i| tr[i].lat_ms).collect();
    lats.sort_by(f64::total_cmp);
    let p50 = quantile_sorted(&lats, 0.50);
    let p95 = quantile_sorted(&lats, 0.95);
    let hit = 100.0 * (idxs.iter().filter(|&&i| tr[i].hit_crit).count() as f64) / nf;
    let fl = 100.0 * (idxs.iter().filter(|&&i| tr[i].false_lock).count() as f64) / nf;
    let pm = idxs.iter().map(|&i| tr[i].pre_motor_mwh).sum::<f64>() / nf;
    let pc = idxs.iter().map(|&i| tr[i].pre_comp_mwh).sum::<f64>() / nf;
    let po = idxs.iter().map(|&i| tr[i].post_mwh).sum::<f64>() / nf;
    let pml = idxs.iter().map(|&i| tr[i].post_ml_mwh).sum::<f64>() / nf;
    let tot_mwh = pm + pc + po;
    let e_mj = mwh_to_mj(tot_mwh);
    let pre_mw = if win_ms > 0.0 {
        (pm + pc) * 3.6e6 / win_ms
    } else {
        0.0
    };
    let md = idxs.iter().map(|&i| tr[i].duty_pct).sum::<f64>() / nf;
    let xd = idxs.iter().map(|&i| tr[i].duty_pct).fold(0.0_f64, f64::max);
    let ml = idxs.iter().map(|&i| tr[i].ml_ms).sum::<f64>() / nf;
    let f7 = idxs.iter().map(|&i| tr[i].f7_ms).sum::<f64>() / nf;
    let sl = idxs.iter().map(|&i| tr[i].slip_ms).sum::<f64>() / nf;
    (
        Gr4wAlphaPt {
            config: name.to_string(),
            alpha,
            p50_ms: p50,
            p95_ms: p95,
            hit_pct: hit,
            fl_pct: fl,
            pre_motor_mwh: pm,
            pre_comp_mwh: pc,
            post_mwh: po,
            post_ml_mwh: pml,
            total_energy_mj: e_mj,
            db120_pct_per_shot: 100.0 * tot_mwh / DB120_CAPACITY_MWH,
            pre_avg_mw: pre_mw,
            mean_duty_pct: md,
            max_duty_pct: xd,
            mean_ml_ms: ml,
            mean_f7_ms: f7,
            mean_slip_ms: sl,
        },
        Pt5 {
            p50,
            p95,
            miss: (100.0 - hit).clamp(0.0, 100.0),
            fl,
            e_mj,
        },
    )
}

#[derive(Debug, Clone, Serialize)]
pub struct Gr4wArmMeta {
    pub id: String,
    pub tier: String,
    pub pre_mode: Gr4wPreMode,
    pub park_mode: PreS1ParkMode,
    pub online_dr_cal: bool,
    pub tune_name: String,
    pub active_params: u64,
    pub resident_params: u64,
    pub w3ap_ram_mib: f64,
    pub gr4w_v2_ram_mib: f64,
    pub max_cores: u32,
    pub conditional_smp: bool,
    pub f7_full9_ms_800: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Gr4wArmSlice {
    pub id: String,
    pub hv: Gr4wHv,
    pub union_sat_hv: Gr4wHv,
    pub union_sat_pre2_hv: Gr4wHv,
    pub union_sat_v3_hv: Gr4wHv,
    pub canonical: Gr4wAlphaPt,
    pub min_fl_pct: f64,
    pub max_fl_pct: f64,
    pub mean_fl_pct: f64,
    pub peak_hit_pct: f64,
    pub max_duty_pct: f64,
    pub points: Vec<Gr4wAlphaPt>,
    pub tel: Gr4wTel,
}

#[derive(Debug, Clone, Serialize)]
pub struct Gr4wSliceReport {
    pub realism: String,
    pub slice_id: String,
    pub n_trials: usize,
    pub baselines: BTreeMap<String, Gr4wHv>,
    pub arms: Vec<Gr4wArmSlice>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Gr4wWhipRow {
    pub mode: String,
    pub arm_id: String,
    pub hv: Gr4wHv,
    pub canon_hit_pct: f64,
    pub canon_fl_pct: f64,
    pub max_fl_pct: f64,
    pub canon_p50_ms: f64,
    pub pre_moves: u64,
    pub park_moves: u64,
    pub pre_flushes: u64,
    pub max_duty_pct: f64,
    pub safety_viol: u32,
    pub slew_undercut: u32,
    pub kin_undercut: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct Gr4wDiagRow {
    pub arm_id: String,
    pub head: String,
    pub n: usize,
    pub mae_p: f64,
    pub med_ae_p: f64,
    pub bias_p: f64,
    pub mean_sig_p: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Gr4wPackInfo {
    pub model_id: String,
    pub sha256: String,
    pub crc32_hex: String,
    pub v2_ram_bytes: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Gr4wReport {
    pub schema: String,
    pub label: String,
    pub split: ParetoSplit,
    pub holdout_accessed: bool,
    pub db120_capacity_mwh: f64,
    pub sig_lat_ms_800: f64,
    pub hv_refs: BTreeMap<String, f64>,
    pub packs: Vec<Gr4wPackInfo>,
    pub tunes: BTreeMap<String, Gr4wFusionTune>,
    pub arm_meta: Vec<Gr4wArmMeta>,
    pub live_scene_forwards_executed: u64,
    pub total_trials_audited: usize,
    pub total_safety_violations: u32,
    pub total_slew_undercuts: u32,
    pub total_kinematic_undercuts: u32,
    pub total_sp_outer_calls: u64,
    pub slices: Vec<Gr4wSliceReport>,
    pub whip_pan_dr: Vec<Gr4wWhipRow>,
    pub diagnostics_dr: Vec<Gr4wDiagRow>,
}

pub(super) struct ParetoGr4wInput<'a> {
    pub cfg: &'a ParetoConfig,
    pub spec: &'a CameraSpec,
    pub manifest: &'a DataManifest,
    pub cal: &'a SensorNoiseCalibration,
    pub scenes: &'a [PreparedRgbdScene],
    pub mtf_scenes: &'a [PreparedRgbdScene],
    pub setups: &'a [Rgbd2dTrialSetup],
    pub op_points: &'a [(String, f64)],
    pub canonical_idx: usize,
    pub s1_sweeps: &'a BTreeMap<(PlantRealism, &'static str), Vec<Vec<RawTrial>>>,
    pub pre_sweeps: &'a BTreeMap<(PlantRealism, &'static str), Vec<Vec<RawTrial>>>,
    pub kin_s1: &'a BTreeMap<PlantRealism, Vec<(f64, f64)>>,
    pub kin_pre: &'a BTreeMap<PlantRealism, Vec<(f64, f64)>>,
}

fn farthest_decoys(scenes: &[PreparedRgbdScene]) -> Vec<usize> {
    (0..scenes.len())
        .map(|i| {
            let zi = scenes[i].subject_z_um;
            (0..scenes.len())
                .filter(|&j| j != i)
                .max_by(|&a, &b| {
                    (scenes[a].subject_z_um - zi)
                        .abs()
                        .total_cmp(&(scenes[b].subject_z_um - zi).abs())
                })
                .unwrap_or(i)
        })
        .collect()
}

fn parse_and_validate_suite_config(
    cp: &Path,
    split: ParetoSplit,
) -> Result<Gr4wSuiteConfig, ParetoError> {
    if split == ParetoSplit::Holdout {
        return Err(ParetoError::Afqw(AfqwEvalError::HoldoutForbidden));
    }
    let ctxt =
        fs::read_to_string(cp).map_err(|e| ParetoError::Gr4w(format!("read config: {e}")))?;
    let mut suite: Gr4wSuiteConfig =
        serde_json::from_str(&ctxt).map_err(|e| ParetoError::Gr4w(format!("parse config: {e}")))?;
    if suite.train_oof_dump.is_some() && split != ParetoSplit::Train {
        return Err(ParetoError::Gr4w(format!(
            "train_oof_dump is strictly forbidden on split '{}' (train only)",
            split.slug()
        )));
    }
    for spec in &suite.arms {
        if spec.policy_v3 {
            if spec.policy_v2 {
                return Err(ParetoError::Gr4w(format!(
                    "arm '{}': policy_v3 and policy_v2 are mutually exclusive",
                    spec.id
                )));
            }
            if spec.policy_id.is_none() {
                return Err(ParetoError::Gr4w(format!(
                    "arm '{}': policy_v3 requires a non-null policy_id",
                    spec.id
                )));
            }
            if spec.conj_mode != ConjBracketMode::Full {
                return Err(ParetoError::Gr4w(format!(
                    "arm '{}': policy_v3 requires conj_mode = 'full'",
                    spec.id
                )));
            }
        }
    }
    suite.tunes.entry("default".to_string()).or_default();
    Ok(suite)
}

pub(super) fn run_rgbd_2d_gr4w(inp: &ParetoGr4wInput<'_>) -> Result<(), ParetoError> {
    if inp.cfg.split == ParetoSplit::Holdout {
        return Err(ParetoError::Afqw(AfqwEvalError::HoldoutForbidden));
    }
    let mp = inp
        .cfg
        .gr4w
        .manifest
        .as_ref()
        .ok_or_else(|| ParetoError::Gr4w("missing --gr4w-manifest".into()))?;
    let cp = inp
        .cfg
        .gr4w
        .config
        .as_ref()
        .ok_or_else(|| ParetoError::Gr4w("missing --gr4w-config".into()))?;
    let op = inp
        .cfg
        .gr4w
        .out_json
        .as_ref()
        .ok_or_else(|| ParetoError::Gr4w("missing --gr4w-out".into()))?;

    let suite = parse_and_validate_suite_config(cp, inp.cfg.split)?;

    let packs = load_needed_packs(mp, &suite.arms).map_err(ParetoError::Gr4w)?;
    let parsed_models: BTreeMap<String, Gr4wModel<'_>> = packs
        .iter()
        .map(|(k, p)| p.model().map(|m| (k.clone(), m)))
        .collect::<Result<_, _>>()
        .map_err(ParetoError::Gr4w)?;

    let need_lv = suite.arms.iter().any(|a| a.scene_id.is_some());
    let lv_scenes: Option<Vec<Gr4wLvScene>> = if need_lv {
        let opt = LvOptics {
            focal_mm: inp.spec.optics.focal_length_mm,
            af_aperture_f: inp.spec.optics.max_aperture_f,
            pixel_pitch_um: inp.spec.optics.pixel_pitch_um,
            um_per_pulse: gr4::UM_PER_STEP,
            sensor_width_px: 6_192.0,
        };
        let by_id: HashMap<&str, &RgbdSceneEntry> = inp
            .manifest
            .rgbd_scenes
            .iter()
            .map(|e| (e.id.as_str(), e))
            .collect();
        let mut v = Vec::with_capacity(inp.scenes.len());
        for sc in inp.scenes {
            let entry = by_id
                .get(sc.id.as_str())
                .ok_or_else(|| ParetoError::Gr4w(format!("missing manifest entry {}", sc.id)))?;
            v.push(Gr4wLvScene::from_rgbd_entry(&inp.cfg.data_dir, entry, opt)?);
        }
        Some(v)
    } else {
        None
    };

    let mut arm_meta = Vec::with_capacity(suite.arms.len());
    let mut bound_arms = Vec::with_capacity(suite.arms.len());
    for a in &suite.arms {
        let tname = a.tune.as_deref().unwrap_or("default");
        let tune = *suite
            .tunes
            .get(tname)
            .ok_or_else(|| ParetoError::Gr4w(format!("unknown tune '{tname}'")))?;
        let conj_sched = match a.conj_schedule.as_deref() {
            None => ConjScheduleConfig::default(),
            Some(sn) => {
                let s = *suite
                    .conj_schedules
                    .get(sn)
                    .ok_or_else(|| ParetoError::Gr4w(format!("unknown conj_schedule '{sn}'")))?;
                if !s.is_valid() {
                    return Err(ParetoError::Gr4w(format!("invalid conj_schedule '{sn}'")));
                }
                s
            }
        };
        let park_shrink = match a.park_shrink.as_deref() {
            None => None,
            Some(ps) => {
                let s = *suite
                    .park_shrinks
                    .get(ps)
                    .ok_or_else(|| ParetoError::Gr4w(format!("unknown park_shrink '{ps}'")))?;
                if !s.is_valid() {
                    return Err(ParetoError::Gr4w(format!("invalid park_shrink '{ps}'")));
                }
                if a.park_mode == PreS1ParkMode::Off {
                    return Err(ParetoError::Gr4w(format!(
                        "arm '{}' sets park_shrink '{ps}' with park_mode == off",
                        a.id
                    )));
                }
                Some(s)
            }
        };
        let obs_cal = match a.obs_cal.as_deref() {
            None => ObsCalibratorSet::identity(),
            Some(cn) => {
                let c = *suite
                    .obs_cals
                    .get(cn)
                    .ok_or_else(|| ParetoError::Gr4w(format!("unknown obs_cal '{cn}'")))?;
                if !c.is_valid() {
                    return Err(ParetoError::Gr4w(format!("invalid obs_cal '{cn}'")));
                }
                c
            }
        };
        let policy_cal = match a.policy_cal.as_deref() {
            None => PolicyCalibrator::identity(),
            Some(pn) => {
                let p = *suite
                    .policy_cals
                    .get(pn)
                    .ok_or_else(|| ParetoError::Gr4w(format!("unknown policy_cal '{pn}'")))?;
                if !p.is_valid() {
                    return Err(ParetoError::Gr4w(format!("invalid policy_cal '{pn}'")));
                }
                p
            }
        };
        let mut act_p = 0_u64;
        let mut res_p = 0_u64;
        let mut w3_ram = 0.0_f64;
        let mut v2_ram = 0_usize;
        let mut max_c = 0_u32;
        let mut cond = false;
        let mut add_p = |pk: &LoadedPack, pr: &W3apProfile| {
            act_p += pr.active_params;
            res_p += pr.total_resident_params;
            w3_ram += pr.total_ram_mib;
            v2_ram += pk.v2_ram_bytes;
            max_c = max_c.max(pr.n_cores);
            cond |= pr.conditional_smp;
        };
        let scene_prof = if let Some(ref id) = a.scene_id {
            let pk = &packs[id];
            let pr = pk
                .profile(a.scene_rung.as_deref().or(Some("U3_hyb_sp75")))
                .map_err(ParetoError::Gr4w)?;
            add_p(pk, pr);
            Some(pr)
        } else {
            None
        };
        let bind_one = |id_opt: &Option<String>,
                        acc: &mut dyn FnMut(&LoadedPack, &W3apProfile)|
         -> Result<Option<(Gr4wModel<'_>, &W3apProfile)>, ParetoError> {
            let Some(ref id) = *id_opt else {
                return Ok(None);
            };
            let pk = &packs[id];
            let pr = pk.profile(None).map_err(ParetoError::Gr4w)?;
            acc(pk, pr);
            Ok(Some((parsed_models[id], pr)))
        };
        let sp = bind_one(&a.sp_id, &mut add_p)?;
        let d2 = bind_one(&a.d2_id, &mut add_p)?;
        let d3 = bind_one(&a.d3_id, &mut add_p)?;
        let pol = bind_one(&a.policy_id, &mut add_p)?;
        arm_meta.push(Gr4wArmMeta {
            id: a.id.clone(),
            tier: a.tier.clone(),
            pre_mode: a.pre_mode,
            park_mode: a.park_mode,
            online_dr_cal: a.online_dr_cal,
            tune_name: tname.to_string(),
            active_params: act_p,
            resident_params: res_p,
            w3ap_ram_mib: w3_ram,
            gr4w_v2_ram_mib: (v2_ram as f64) / (1024.0 * 1024.0),
            max_cores: max_c,
            conditional_smp: cond,
            f7_full9_ms_800: a.f7_full9_ms_800,
        });
        bound_arms.push(BoundArm {
            spec: a,
            tune,
            conj_sched,
            park_shrink,
            obs_cal,
            policy_cal,
            scene_prof,
            sp,
            d2,
            d3,
            pol,
        });
    }

    let all_i: Vec<usize> = (0..inp.setups.len()).collect();
    let cen_i: Vec<usize> = inp
        .setups
        .iter()
        .enumerate()
        .filter(|(_, s)| s.has_pdaf)
        .map(|(i, _)| i)
        .collect();
    let out_i: Vec<usize> = inp
        .setups
        .iter()
        .enumerate()
        .filter(|(_, s)| !s.has_pdaf)
        .map(|(i, _)| i)
        .collect();
    let ev2_i: Vec<usize> = inp
        .setups
        .iter()
        .enumerate()
        .filter(|(_, s)| s.ev <= -2.0 + 1e-9)
        .map(|(i, _)| i)
        .collect();
    let ev0_i: Vec<usize> = inp
        .setups
        .iter()
        .enumerate()
        .filter(|(_, s)| s.ev <= 0.0 + 1e-9)
        .map(|(i, _)| i)
        .collect();
    let slice_defs: [(&str, &[usize]); 5] = [
        ("all", &all_i),
        ("central_63", &cen_i),
        ("outer_37", &out_i),
        ("ev_le_neg2", &ev2_i),
        ("ev_le_0", &ev0_i),
    ];

    let realisms: Vec<PlantRealism> = if suite.include_nominal {
        vec![PlantRealism::Nominal, PlantRealism::DomainRandomized]
    } else {
        vec![PlantRealism::DomainRandomized]
    };

    let mut live_sc_fwds = 0_u64;
    let mut tot_aud = 0_usize;
    let mut tot_saf = 0_u32;
    let mut tot_slew = 0_u32;
    let mut tot_kin = 0_u32;
    let mut tot_sp_out = 0_u64;
    let mut slices_out = Vec::new();
    let mut diags_out = Vec::new();
    let want_oof = suite.train_oof_dump.is_some() && inp.cfg.split == ParetoSplit::Train;
    let mut oof_all: Vec<TrainOofRec> = Vec::new();

    for realism in realisms {
        let ectx = Rgbd2dEvalCtx {
            spec: inp.spec,
            cal: inp.cal,
            cfg: inp.cfg,
            realism,
        };
        // Compute live Rust GR4W v2 SceneNet predictions once per (model, rung, use_u5, trial)
        // — strictly identical across the 11 alpha points of an arm.
        let mut sc_cache: HashMap<(String, String, bool), Vec<CachedScenePred>> = HashMap::new();
        for ba in &bound_arms {
            let Some(ref sid) = ba.spec.scene_id else {
                continue;
            };
            let rung = ba
                .spec
                .scene_rung
                .as_deref()
                .unwrap_or("U3_hyb_sp75")
                .to_string();
            let prof = ba
                .scene_prof
                .ok_or_else(|| ParetoError::Gr4w("missing scene prof".into()))?;
            let use_u5 = prof.is_delta && !ba.spec.scene_sync_s1;
            let key = (sid.clone(), rung, use_u5);
            if sc_cache.contains_key(&key) {
                continue;
            }
            let lvs = lv_scenes
                .as_ref()
                .ok_or_else(|| ParetoError::Gr4w("missing lv".into()))?;
            let m = &parsed_models[sid];
            let res = par_map_indexed(inp.setups, inp.cfg.threads, |_, st| {
                let sc = &inp.scenes[st.scene_idx];
                let roi = roi_xyxy_to_xywh(sc.roi_bbox_norm);
                run_live_scene_for_trial(m, prof, &lvs[st.scene_idx], roi, st, ectx, use_u5)
            });
            let mut vec = Vec::with_capacity(res.len());
            for r in res {
                let cp = r.map_err(ParetoError::Gr4w)?;
                live_sc_fwds += u64::from(cp.n_forwards);
                vec.push(cp);
            }
            sc_cache.insert(key, vec);
        }

        let mut runs: Vec<Vec<Vec<GTrial>>> = Vec::with_capacity(bound_arms.len());
        for ba in &bound_arms {
            let kin_ref = if ba.spec.pre_mode.uses_pre_motor() {
                &inp.kin_pre[&realism]
            } else {
                &inp.kin_s1[&realism]
            };
            let sc_vec = ba.spec.scene_id.as_ref().and_then(|sid| {
                let rung = ba
                    .spec
                    .scene_rung
                    .as_deref()
                    .unwrap_or("U3_hyb_sp75")
                    .to_string();
                let use_u5 = ba.scene_prof.is_some_and(|p| p.is_delta) && !ba.spec.scene_sync_s1;
                sc_cache.get(&(sid.clone(), rung, use_u5))
            });
            let mut per_a = Vec::with_capacity(inp.op_points.len());
            let mut arm_diags = Vec::new();
            for (pi, (_, alpha)) in inp.op_points.iter().enumerate() {
                let rec = ba.spec.record_diag
                    && realism == PlantRealism::DomainRandomized
                    && pi == inp.canonical_idx;
                let res = par_map_indexed(inp.setups, inp.cfg.threads, |ti, st| {
                    let sc = &inp.scenes[st.scene_idx];
                    let sp = sc_vec.map(|v| v[ti]);
                    eval_gr4w_trial(&TrialReq {
                        ectx,
                        setup: st,
                        scene: sc,
                        lv: lv_scenes.as_ref().map(|v| &v[st.scene_idx]),
                        pre_scene: sc,
                        pre_sc_pred: if ba.spec.scene_sync_s1 { None } else { sp },
                        s1_sc_pred: if ba.spec.scene_sync_s1 { sp } else { None },
                        whip: WhipMode::None,
                        arm: ba,
                        alpha: *alpha,
                        kin_bound: kin_ref[ti],
                        trial_idx: ti,
                        record_diag: rec,
                        record_oof: want_oof
                            && realism == PlantRealism::DomainRandomized
                            && ba.spec.record_diag,
                    })
                });
                let mut trs = Vec::with_capacity(res.len());
                for r in res {
                    let (t, ds, os) = r.map_err(ParetoError::Gr4w)?;
                    tot_aud += 1;
                    tot_saf += t.saf;
                    tot_slew += t.slew;
                    tot_kin += t.kin;
                    tot_sp_out += t.tel.sp_outer_calls;
                    trs.push(t);
                    arm_diags.extend(ds);
                    if !os.is_empty() {
                        oof_all.extend(os);
                    }
                }
                per_a.push(trs);
            }
            if !arm_diags.is_empty() {
                for (hi, hname) in [(0u8, "scene"), (1, "sp"), (2, "d2"), (3, "d3")] {
                    let mut aes: Vec<f64> = arm_diags
                        .iter()
                        .filter(|d| d.head == hi)
                        .map(|d| d.err_p.abs())
                        .collect();
                    if aes.is_empty() {
                        continue;
                    }
                    aes.sort_by(f64::total_cmp);
                    let nf = aes.len() as f64;
                    let bias = arm_diags
                        .iter()
                        .filter(|d| d.head == hi)
                        .map(|d| d.err_p)
                        .sum::<f64>()
                        / nf;
                    let msig = arm_diags
                        .iter()
                        .filter(|d| d.head == hi)
                        .map(|d| d.sig_p)
                        .sum::<f64>()
                        / nf;
                    diags_out.push(Gr4wDiagRow {
                        arm_id: ba.spec.id.clone(),
                        head: hname.to_string(),
                        n: aes.len(),
                        mae_p: aes.iter().sum::<f64>() / nf,
                        med_ae_p: quantile_sorted(&aes, 0.5),
                        bias_p: bias,
                        mean_sig_p: msig,
                    });
                }
            }
            runs.push(per_a);
        }

        let rslug = match realism {
            PlantRealism::Nominal => "nominal",
            PlantRealism::DomainRandomized => "domain_randomized",
        };
        for &(sid, idxs) in &slice_defs {
            if idxs.is_empty() {
                continue;
            }
            let sat_s1 = raw_pts(inp.s1_sweeps, realism, &SAT_ZERO_ML_S1_IDS, idxs);
            let sat_pre = raw_pts(inp.pre_sweeps, realism, &SAT_ZERO_ML_PRE_IDS, idxs);
            let mut baselines = BTreeMap::new();
            baselines.insert(
                "bayes_s1".into(),
                hv_of(&raw_pts(
                    inp.s1_sweeps,
                    realism,
                    &[BAYES_CLASSICAL_S1_ID],
                    idxs,
                )),
            );
            baselines.insert("sat_s1".into(), hv_of(&sat_s1));
            baselines.insert(
                "bayes_pre".into(),
                hv_of(&raw_pts(
                    inp.pre_sweeps,
                    realism,
                    &[BAYES_CLASSICAL_PRE_S1_ID],
                    idxs,
                )),
            );
            baselines.insert("sat_pre".into(), hv_of(&sat_pre));
            baselines.insert(
                "o_obs_s1".into(),
                hv_of(&raw_pts(
                    inp.s1_sweeps,
                    realism,
                    &[NOISY_BAYES_ORACLE_S1_ID],
                    idxs,
                )),
            );
            baselines.insert(
                "o_obs_pre".into(),
                hv_of(&raw_pts(
                    inp.pre_sweeps,
                    realism,
                    &[NOISY_BAYES_ORACLE_PRE_S1_ID],
                    idxs,
                )),
            );
            baselines.insert(
                "o_kin_s1".into(),
                hv_of(&raw_pts(
                    inp.s1_sweeps,
                    realism,
                    &[KINEMATIC_ORACLE_S1_ID],
                    idxs,
                )),
            );
            baselines.insert(
                "o_kin_pre".into(),
                hv_of(&raw_pts(
                    inp.pre_sweeps,
                    realism,
                    &[KINEMATIC_ORACLE_PRE_S1_ID],
                    idxs,
                )),
            );

            // Build Sat_Pre2 (d947453: Sat_Pre union Pre120 park), Sat_S1_v3 (Sat_S1 union
            // zero-ML S1 conj/drcal), Sat_Pre3_pre120 (Pre120-only: Sat_Pre2 union zero-ML
            // Pre120 conj/park), and Sat_Pre3 (full zero-ML non-regressive envelope:
            // Sat_Pre2 union Sat_S1_v3 union zero-ML Pre120 conj/park).
            let mut sat_pre2 = sat_pre.clone();
            let mut sat_s1_v3 = sat_s1.clone();
            let mut sat_pre3_pre120 = sat_pre.clone();
            let mut sat_pre3 = sat_pre.clone();
            sat_pre3.extend_from_slice(&sat_s1);
            let mut arm_pts_all = Vec::with_capacity(bound_arms.len());
            for (ba, per_a) in bound_arms.iter().zip(&runs) {
                let win = ba.spec.pre_mode.window_ms();
                let mut apts = Vec::with_capacity(inp.op_points.len());
                let mut p5s = Vec::with_capacity(inp.op_points.len());
                let mut tel = Gr4wTel::default();
                for ((cn, al), trs) in inp.op_points.iter().zip(per_a) {
                    let (ap, p5) = summarize_pt(cn, *al, trs, idxs, win);
                    for &i in idxs {
                        tel.add(&trs[i].tel);
                    }
                    apts.push(ap);
                    p5s.push(p5);
                }
                if !ba.spec.has_ml() {
                    if ba.spec.pre_mode == Gr4wPreMode::Pre120
                        && ba.spec.park_mode != PreS1ParkMode::Off
                        && !ba.spec.conj_mode.is_enabled()
                    {
                        sat_pre2.extend_from_slice(&p5s);
                        sat_pre3_pre120.extend_from_slice(&p5s);
                        sat_pre3.extend_from_slice(&p5s);
                    } else if ba.spec.pre_mode == Gr4wPreMode::S1Only
                        && (ba.spec.online_dr_cal || ba.spec.conj_mode.is_enabled())
                    {
                        sat_s1_v3.extend_from_slice(&p5s);
                        sat_pre3.extend_from_slice(&p5s);
                    } else if ba.spec.pre_mode == Gr4wPreMode::Pre120
                        && ba.spec.conj_mode.is_enabled()
                    {
                        sat_pre3_pre120.extend_from_slice(&p5s);
                        sat_pre3.extend_from_slice(&p5s);
                    }
                }
                arm_pts_all.push((apts, p5s, tel));
            }
            baselines.insert("sat_pre2".into(), hv_of(&sat_pre2));
            baselines.insert("sat_s1_v3".into(), hv_of(&sat_s1_v3));
            baselines.insert("sat_pre3_pre120".into(), hv_of(&sat_pre3_pre120));
            baselines.insert("sat_pre3".into(), hv_of(&sat_pre3));
            // Exact point-level Sat_Pre3 u P3_ML union (strictly P3 calibrated `p3c_*` + `p3p2_*`
            // arms) AND Sat_Pre3 u P4_ML union (P4 shrinkage + guarded `!has_pdaf` + `p4p3_*`).
            let mut union_pre3_p3ml = sat_pre3.clone();
            let mut union_pre3_p4ml = sat_pre3.clone();
            for (ba, (_, p5s, _)) in bound_arms.iter().zip(&arm_pts_all) {
                if !ba.spec.has_ml()
                    || ba.spec.conj_mode != ConjBracketMode::Full
                    || ba.spec.obs_cal.is_none()
                {
                    continue;
                }
                let is_p4_arm = ba.spec.park_shrink.is_some()
                    || ba.spec.policy_v3
                    || ba.conj_sched.no_pdaf_guard
                    || ba.conj_sched.sp_1step_guard;
                if !is_p4_arm
                    && (ba.spec.policy_id.is_none()
                        || (ba.spec.policy_v2 && ba.spec.policy_cal.is_some()))
                {
                    union_pre3_p3ml.extend_from_slice(p5s);
                }
                if is_p4_arm
                    && (ba.spec.policy_id.is_none()
                        || ((ba.spec.policy_v3 || ba.spec.policy_v2)
                            && ba.spec.policy_cal.is_some()))
                {
                    union_pre3_p4ml.extend_from_slice(p5s);
                }
            }
            baselines.insert("union_sat_pre3_p3ml".into(), hv_of(&union_pre3_p3ml));
            baselines.insert("union_sat_pre3_p4ml".into(), hv_of(&union_pre3_p4ml));

            let mut arm_slices = Vec::with_capacity(bound_arms.len());
            for (ba, (apts, p5s, tel)) in bound_arms.iter().zip(arm_pts_all) {
                let base_sat = if ba.spec.pre_mode.uses_pre_motor() {
                    &sat_pre
                } else {
                    &sat_s1
                };
                let base_sat2 = if ba.spec.pre_mode.uses_pre_motor() {
                    &sat_pre2
                } else {
                    &sat_s1
                };
                let base_sat3 = if ba.spec.pre_mode.uses_pre_motor() {
                    &sat_pre3
                } else {
                    &sat_s1_v3
                };
                let mut u1 = base_sat.clone();
                u1.extend_from_slice(&p5s);
                let mut u2 = base_sat2.clone();
                u2.extend_from_slice(&p5s);
                let mut u3 = base_sat3.clone();
                u3.extend_from_slice(&p5s);
                let canon = apts[inp.canonical_idx].clone();
                let min_fl = apts.iter().map(|p| p.fl_pct).fold(f64::INFINITY, f64::min);
                let max_fl = apts.iter().map(|p| p.fl_pct).fold(0.0_f64, f64::max);
                let mean_fl =
                    apts.iter().map(|p| p.fl_pct).sum::<f64>() / (apts.len().max(1) as f64);
                let pk_hit = apts.iter().map(|p| p.hit_pct).fold(0.0_f64, f64::max);
                let max_d = apts.iter().map(|p| p.max_duty_pct).fold(0.0_f64, f64::max);
                arm_slices.push(Gr4wArmSlice {
                    id: ba.spec.id.clone(),
                    hv: hv_of(&p5s),
                    union_sat_hv: hv_of(&u1),
                    union_sat_pre2_hv: hv_of(&u2),
                    union_sat_v3_hv: hv_of(&u3),
                    canonical: canon,
                    min_fl_pct: min_fl,
                    max_fl_pct: max_fl,
                    mean_fl_pct: mean_fl,
                    peak_hit_pct: pk_hit,
                    max_duty_pct: max_d,
                    points: apts,
                    tel,
                });
            }
            slices_out.push(Gr4wSliceReport {
                realism: rslug.to_string(),
                slice_id: sid.to_string(),
                n_trials: idxs.len(),
                baselines,
                arms: arm_slices,
            });
        }
    }

    // 3-mode whip-pan / silent-jump stress tests on DR for flagged arms.
    let mut whip_out = Vec::new();
    let whip_arms: Vec<&BoundArm<'_>> = bound_arms.iter().filter(|b| b.spec.run_whip_pan).collect();
    if !whip_arms.is_empty() {
        let ectx = Rgbd2dEvalCtx {
            spec: inp.spec,
            cal: inp.cal,
            cfg: inp.cfg,
            realism: PlantRealism::DomainRandomized,
        };
        let decoys = farthest_decoys(inp.scenes);
        let mut decoy_cache: HashMap<(String, String, bool), Vec<CachedScenePred>> = HashMap::new();
        for ba in &whip_arms {
            let Some(ref sid) = ba.spec.scene_id else {
                continue;
            };
            let rung = ba
                .spec
                .scene_rung
                .as_deref()
                .unwrap_or("U3_hyb_sp75")
                .to_string();
            let prof = ba
                .scene_prof
                .ok_or_else(|| ParetoError::Gr4w("missing scene prof".into()))?;
            let use_u5 = prof.is_delta && !ba.spec.scene_sync_s1;
            let key = (sid.clone(), rung, use_u5);
            if decoy_cache.contains_key(&key) {
                continue;
            }
            let lvs = lv_scenes
                .as_ref()
                .ok_or_else(|| ParetoError::Gr4w("missing lv".into()))?;
            let m = &parsed_models[sid];
            let res = par_map_indexed(inp.setups, inp.cfg.threads, |_, st| {
                let di = decoys[st.scene_idx];
                let dsc = &inp.scenes[di];
                let roi = roi_xyxy_to_xywh(dsc.roi_bbox_norm);
                run_live_scene_for_trial(m, prof, &lvs[di], roi, st, ectx, use_u5)
            });
            let mut vec = Vec::with_capacity(res.len());
            for r in res {
                let cp = r.map_err(ParetoError::Gr4w)?;
                live_sc_fwds += u64::from(cp.n_forwards);
                vec.push(cp);
            }
            decoy_cache.insert(key, vec);
        }
        for mode in WhipMode::ALL_STRESS {
            let wsetups: Vec<Rgbd2dTrialSetup> = inp
                .setups
                .iter()
                .map(|s| {
                    let mut ws = *s;
                    match mode {
                        WhipMode::GyroWhipPanS1 | WhipMode::SilentSceneJumpS1 => {
                            ws.pre_s1_gyro = [0.01, 0.01];
                            ws.pre_s1_pan_bias_um = 0.0;
                        }
                        WhipMode::PreS1PanDuringPreview => {
                            ws.pre_s1_gyro = [0.45, 0.20];
                        }
                        WhipMode::None => {}
                    }
                    ws
                })
                .collect();
            let wkin: Vec<(f64, f64)> = par_map_indexed(&wsetups, inp.cfg.threads, |_, st| {
                eval_rgbd_2d_kinematic_oracle(
                    st,
                    &inp.scenes[st.scene_idx],
                    &inp.mtf_scenes[st.scene_idx],
                    ectx,
                    true,
                )
                .1
            });
            for ba in &whip_arms {
                let dvec = ba.spec.scene_id.as_ref().and_then(|sid| {
                    let rung = ba
                        .spec
                        .scene_rung
                        .as_deref()
                        .unwrap_or("U3_hyb_sp75")
                        .to_string();
                    let use_u5 =
                        ba.scene_prof.is_some_and(|p| p.is_delta) && !ba.spec.scene_sync_s1;
                    decoy_cache.get(&(sid.clone(), rung, use_u5))
                });
                let mut apts = Vec::with_capacity(inp.op_points.len());
                let mut p5s = Vec::with_capacity(inp.op_points.len());
                let mut tel = Gr4wTel::default();
                let (mut wsaf, mut wslew, mut wkin_b) = (0u32, 0u32, 0u32);
                for (cn, al) in inp.op_points {
                    let res = par_map_indexed(&wsetups, inp.cfg.threads, |ti, st| {
                        let sc = &inp.scenes[st.scene_idx];
                        let use_decoy =
                            matches!(mode, WhipMode::GyroWhipPanS1 | WhipMode::SilentSceneJumpS1);
                        let psc = if use_decoy {
                            &inp.scenes[decoys[st.scene_idx]]
                        } else {
                            sc
                        };
                        eval_gr4w_trial(&TrialReq {
                            ectx,
                            setup: st,
                            scene: sc,
                            lv: lv_scenes.as_ref().map(|v| &v[st.scene_idx]),
                            pre_scene: psc,
                            pre_sc_pred: if use_decoy { dvec.map(|v| v[ti]) } else { None },
                            s1_sc_pred: None,
                            whip: mode,
                            arm: ba,
                            alpha: *al,
                            kin_bound: wkin[ti],
                            trial_idx: ti,
                            record_diag: false,
                            record_oof: false,
                        })
                    });
                    let mut trs = Vec::with_capacity(res.len());
                    for r in res {
                        let (t, _, _) = r.map_err(ParetoError::Gr4w)?;
                        tot_aud += 1;
                        wsaf += t.saf;
                        wslew += t.slew;
                        wkin_b += t.kin;
                        tot_sp_out += t.tel.sp_outer_calls;
                        tel.add(&t.tel);
                        trs.push(t);
                    }
                    let (ap, p5) =
                        summarize_pt(cn, *al, &trs, &all_i, ba.spec.pre_mode.window_ms());
                    apts.push(ap);
                    p5s.push(p5);
                }
                tot_saf += wsaf;
                tot_slew += wslew;
                tot_kin += wkin_b;
                let c = &apts[inp.canonical_idx];
                whip_out.push(Gr4wWhipRow {
                    mode: mode.slug().to_string(),
                    arm_id: ba.spec.id.clone(),
                    hv: hv_of(&p5s),
                    canon_hit_pct: c.hit_pct,
                    canon_fl_pct: c.fl_pct,
                    max_fl_pct: apts.iter().map(|p| p.fl_pct).fold(0.0_f64, f64::max),
                    canon_p50_ms: c.p50_ms,
                    pre_moves: tel.pre_moves,
                    park_moves: tel.park_moves,
                    pre_flushes: tel.pre_flushes,
                    max_duty_pct: apts.iter().map(|p| p.max_duty_pct).fold(0.0_f64, f64::max),
                    safety_viol: wsaf,
                    slew_undercut: wslew,
                    kin_undercut: wkin_b,
                });
            }
        }
    }

    let mut hv_refs = BTreeMap::new();
    hv_refs.insert("p50_ms".into(), HV_REF_P50_MS);
    hv_refs.insert("p95_ms".into(), HV_REF_P95_MS);
    hv_refs.insert("miss_pct".into(), HV_REF_MISS_CRIT_PCT);
    hv_refs.insert("fl_pct".into(), HV_REF_FALSE_LOCK_PCT);
    hv_refs.insert("energy_mj".into(), HV_REF_ENERGY_MJ);

    let report = Gr4wReport {
        schema: "gr4w_bayes_synthesis_v1".into(),
        label: suite.label,
        split: inp.cfg.split,
        holdout_accessed: false,
        db120_capacity_mwh: DB120_CAPACITY_MWH,
        sig_lat_ms_800: GR4W_SIG_LAT_MS_800,
        hv_refs,
        packs: packs
            .iter()
            .map(|(k, p)| Gr4wPackInfo {
                model_id: k.clone(),
                sha256: p.sha256.clone(),
                crc32_hex: format!("0x{:08x}", p.crc32),
                v2_ram_bytes: p.v2_ram_bytes,
            })
            .collect(),
        tunes: suite.tunes,
        arm_meta,
        live_scene_forwards_executed: live_sc_fwds,
        total_trials_audited: tot_aud,
        total_safety_violations: tot_saf,
        total_slew_undercuts: tot_slew,
        total_kinematic_undercuts: tot_kin,
        total_sp_outer_calls: tot_sp_out,
        slices: slices_out,
        whip_pan_dr: whip_out,
        diagnostics_dr: diags_out,
    };
    let json = serde_json::to_string_pretty(&report)
        .map_err(|e| ParetoError::Gr4w(format!("serialize report: {e}")))?;
    fs::write(op, json).map_err(|e| ParetoError::Gr4w(format!("write {}: {e}", op.display())))?;
    if let Some(ref dump_p) = suite.train_oof_dump {
        debug_assert_eq!(inp.cfg.split, ParetoSplit::Train);
        if let Some(par) = dump_p.parent() {
            fs::create_dir_all(par)
                .map_err(|e| ParetoError::Gr4w(format!("mkdir oof dump: {e}")))?;
        }
        let mut buf = String::new();
        for rec in &oof_all {
            let line = serde_json::to_string(rec)
                .map_err(|e| ParetoError::Gr4w(format!("ser oof: {e}")))?;
            buf.push_str(&line);
            buf.push('\n');
        }
        fs::write(dump_p, buf).map_err(|e| ParetoError::Gr4w(format!("write oof dump: {e}")))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pareto::{ParetoBenchmark, ParetoConfig, ParetoSplit};

    #[test]
    fn holdout_and_non_train_oof_dump_fail_closed_before_any_data_read() {
        // 1. Holdout split with GR4W enabled fails closed before touching data_dir or manifest.
        let mut cfg = ParetoConfig {
            split: ParetoSplit::Holdout,
            benchmark: ParetoBenchmark::Rgbd2d,
            data_dir: PathBuf::from("/nonexistent/sealed_holdout_must_never_open"),
            ..ParetoConfig::default()
        };
        cfg.gr4w.manifest = Some(PathBuf::from("/nonexistent/manifest.json"));
        let err = cfg
            .resolve_operating_points()
            .expect_err("holdout must fail closed");
        assert!(
            matches!(err, ParetoError::Afqw(AfqwEvalError::HoldoutForbidden)),
            "got {err:?}"
        );

        // 2. `train_oof_dump` is hard-refused on both `val` and `holdout` (zero disk writes).
        let tmp = std::env::temp_dir().join(format!("af_p3_oof_guard_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let cfg_p = tmp.join("suite_with_oof.json");
        let dump_p = tmp.join("must_never_exist.jsonl");
        fs::write(
            &cfg_p,
            format!(
                r#"{{"label":"guard","train_oof_dump":"{}","arms":[]}}"#,
                dump_p.display()
            ),
        )
        .unwrap();
        let eh = parse_and_validate_suite_config(&cfg_p, ParetoSplit::Holdout).unwrap_err();
        assert!(matches!(
            eh,
            ParetoError::Afqw(AfqwEvalError::HoldoutForbidden)
        ));
        let ev = parse_and_validate_suite_config(&cfg_p, ParetoSplit::Val).unwrap_err();
        assert!(format!("{ev}").contains("train_oof_dump"), "got {ev}");
        assert!(!dump_p.exists(), "dump file must never be created on val");
        assert!(parse_and_validate_suite_config(&cfg_p, ParetoSplit::Train).is_ok());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn build_conj_scene_matches_apply_scene_meta_on_all_19_distinct_outputs() {
        // P1-1: pin `pred[14..18]` (`bimodal, specular, low_tex, conf`) and `pred[5..14]`
        // (`tile_fg[0..9]`) distinct from `pred[4]` (`w_fg`) across both `decode_scene_meta`
        // (used by `apply_scene_meta`) and `build_conj_scene_from_cal` (incl. `bimodal_sigma_gain`).
        let pred: [f32; 19] = [
            42.0,  // [0] p_fg
            2.1,   // [1] lsig_fg
            135.0, // [2] p_bg
            2.9,   // [3] lsig_bg
            1.85,  // [4] w_fg (high positive; must NEVER be read as bimodal!)
            1.10, 0.95, 0.70, 0.45, 0.20, -0.15, -0.40, -0.75,
            -1.05, // [5..14] 9 tile_fg logits
            -1.25, // [14] bimodal logit (sigmoid ~ 0.2227 != sigmoid(1.85) ~ 0.8641)
            -2.10, // [15] specular logit
            -0.60, // [16] low_tex logit (max with [15] -> sigmoid(f64::from(-0.60_f32)) ~ 0.3543)
            0.80,  // [17] conf logit
            0.33,  // [18] aux
        ];
        let sp = CachedScenePred {
            pred,
            sig: None,
            is_kf_last: true,
            dirty_frac: 1.0,
            expert_switched: false,
            kf_ms: 1.0,
            kf_mj: 0.5,
            last_ms: 1.0,
            last_mj: 0.5,
            sust_mw: 1.0,
            n_forwards: 1,
        };
        let dec = decode_scene_meta(&pred);
        assert!((dec.p_bimodal - sigmoid(-1.25)).abs() < 1e-12);
        assert!((dec.p_bimodal - sigmoid(1.85)).abs() > 0.5);
        assert!((dec.p_spec_or_lowt - sigmoid(f64::from(-0.60_f32))).abs() < 1e-12);
        assert!((dec.p_spec_or_lowt - sigmoid(1.10)).abs() > 0.3);
        assert!((dec.conf - sigmoid(f64::from(0.80_f32))).abs() < 1e-12);
        for k in 0..9 {
            assert!((f64::from(dec.fg9[k]) - sigmoid(f64::from(pred[5 + k]))).abs() < 1e-6);
        }

        let cal = gr_af_core::ObsCalibrator {
            bimodal_sigma_gain: 0.20,
            ..gr_af_core::ObsCalibrator::default()
        };
        let obs = build_conj_scene_from_cal(&cal, 6.0, &sp, dec.fg9, 3.0, true, 15.0).unwrap();
        assert!((obs.p_bimodal - dec.p_bimodal).abs() < 1e-12);
        assert!((obs.p_spec_lowt - dec.p_spec_or_lowt).abs() < 1e-12);
        assert!((obs.conf - dec.conf).abs() < 1e-12);
        assert_eq!(obs.fg9, dec.fg9);
        // Verify `bimodal_sigma_gain` applied `sigmoid(pred[14])`, NOT `sigmoid(pred[4])`.
        let expected_sig = dec.fg_sig_p * gr4::UM_PER_STEP * (1.0 + 0.20 * sigmoid(-1.25));
        assert!((obs.sigma_fg_um - expected_sig).abs() < 1e-9);
    }

    #[test]
    fn staged_policy_dispatches_v1_vs_v2_feature_layout_and_output_semantics() {
        // P1-2: `use_v2_schema = false` (off-policy W3D Pol1) must emit `build_policy_state_28`
        // byte-for-byte with `p_prefer_bracket = 0.0` and 220 ms dt scale; `use_v2_schema = true`
        // (on-policy Pol2) must emit `build_conj_policy_state_28` and honor `logits[5]`.
        let post = gr_af_core::ConjugatePosterior {
            map_z_um: 180.0,
            sensor_sigma_um: 12.0,
            total_sigma_um: 11.5,
            p_in_crit: 0.72,
            p_false_lock: 0.05,
            has_sp: true,
            has_dfd: true,
            has_cdaf_peak: false,
            has_scene: true,
            n_sensor_obs: 2,
        };
        let snap = gr_af_core::BayesBeliefSnapshot {
            opt_z_um: 170.0,
            map_z_um: 180.0,
            local_sigma_um: 12.0,
            mass_in_crit: 0.72,
            mass_outside_fl: 0.05,
            r_crit_um: 15.0,
            r_fl_um: 28.0,
            um_per_step: gr4::UM_PER_STEP,
            phase_hits: 2,
            cdaf_len: 1,
            first_cdaf_fv: 1.0,
            best_cdaf_fv: 2.4,
            seated_flank: 1,
            gain_est: 1.03,
            lash_delta_steps: -0.4,
        };
        let hist = PolicyObsHistory {
            step: 2,
            has_scene: true,
            scene_fg_rel_p: 62.0,
            scene_fg_sig_p: 24.0,
            scene_bimodal: 0.25,
            scene_spec_or_lowt: 0.15,
            scene_conf: 0.78,
            n_sp_obs: 2,
            last_sp_dp_p: 3.5,
            last_sp_sig_p: 4.2,
            last_sp_alias: 0.08,
            last_sp_valid: 0.91,
            last_sp_k: 2,
            n_dfd2_obs: 1,
            n_dfd3_obs: 0,
            last_dfd_valid: 0.82,
        };
        let occ = FrameOcclusionCues {
            sec_peak: 0.12,
            spread_dof: 0.4,
            center_edge_ratio: 0.9,
            lr_asym: 0.05,
            pure_horiz_1d: false,
            near_fg_dz_um: None,
        };
        let inp = ConjPolicyStateInput {
            post: &post,
            snap: &snap,
            hist: &hist,
            occ,
            dark_stack_k: 2,
            cdaf_snr: 3.1,
            ev: 3.5,
            elapsed_ms: 48.0,
            cur_dir: gr_af_core::MotorDir::Near,
            has_pdaf: true,
            hv_ratio: 1.15,
        };
        let f_v1 = build_staged_policy_features_28(false, &inp);
        let f_v2 = build_staged_policy_features_28(true, &inp);
        let ref_v1 = build_policy_state_28(
            &snap,
            &hist,
            3.5,
            48.0,
            gr_af_core::MotorDir::Near,
            true,
            1.15,
        );
        let ref_v2 = build_conj_policy_state_28(&inp);
        assert_eq!(f_v1, ref_v1);
        assert_eq!(f_v2, ref_v2);
        let n_diff = f_v1
            .iter()
            .zip(f_v2.iter())
            .filter(|(a, b)| (*a - *b).abs() > 1e-6)
            .count();
        assert!(
            n_diff >= 20,
            "expected distinct schemas, only {n_diff} differed"
        );

        let logits = [0.6_f32, -1.1, 0.9, -1.5, 0.0, 2.2];
        let def_cal = PolicyCalibrator::default();
        let (h1, pb1) = decode_staged_policy_logits(false, &def_cal, &logits).unwrap();
        let (h2, pb2) = decode_staged_policy_logits(true, &def_cal, &logits).unwrap();
        assert_eq!(pb1, 0.0);
        assert!(pb2 > 0.88);
        assert!((h1.pred_verify_dt_ms - 110.0).abs() < 1e-6);
        assert!((h2.pred_verify_dt_ms - 0.5 * def_cal.dt_max_ms).abs() < 1e-6);
    }

    #[test]
    fn roi_xyxy_to_xywh_and_policy_v3_schema_and_zone_calibration_invariants() {
        // 1. `roi_xyxy_to_xywh`: exact xyxy -> [x0, y0, w, h] conversion, rail clamping,
        //    and degenerate/NaN safety.
        let r = roi_xyxy_to_xywh([0.15, 0.25, 0.65, 0.85]);
        assert!((r[0] - 0.15).abs() < 1e-6);
        assert!((r[1] - 0.25).abs() < 1e-6);
        assert!((r[2] - 0.50).abs() < 1e-6);
        assert!((r[3] - 0.60).abs() < 1e-6);
        let clamped = roi_xyxy_to_xywh([-0.3, 0.9, 1.4, 0.2]);
        assert!((0.0..=1.0).contains(&clamped[0]) && (0.0..=1.0).contains(&clamped[1]));
        assert!(clamped[2] > 0.0 && clamped[0] + clamped[2] <= 1.0 + 1e-6);
        assert!(clamped[3] > 0.0 && clamped[1] + clamped[3] <= 1.0 + 1e-6);
        let nan_r = roi_xyxy_to_xywh([f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.5]);
        assert!(nan_r.iter().all(|v| v.is_finite() && *v >= 0.0));

        // 2. Unified v3 state schema (`has_pdaf` vs `!has_pdaf` + `ConjBracketLockInfo` audit)
        //    remains finite, distinct from v1 & v2, and strictly bounded.
        let post = gr_af_core::ConjugatePosterior {
            map_z_um: 260.0,
            sensor_sigma_um: 22.0,
            total_sigma_um: 19.5,
            p_in_crit: 0.54,
            p_false_lock: 0.14,
            has_sp: false,
            has_dfd: true,
            has_cdaf_peak: false,
            has_scene: true,
            n_sensor_obs: 2,
        };
        let snap = gr_af_core::BayesBeliefSnapshot {
            opt_z_um: 240.0,
            map_z_um: 260.0,
            local_sigma_um: 22.0,
            mass_in_crit: 0.54,
            mass_outside_fl: 0.14,
            r_crit_um: 15.0,
            r_fl_um: 28.0,
            um_per_step: gr4::UM_PER_STEP,
            phase_hits: 0,
            cdaf_len: 3,
            first_cdaf_fv: 1.0,
            best_cdaf_fv: 3.4,
            seated_flank: 1,
            gain_est: 1.0,
            lash_delta_steps: 0.0,
        };
        let hist = PolicyObsHistory {
            step: 2,
            has_scene: true,
            scene_fg_rel_p: 135.0,
            scene_fg_sig_p: 28.0,
            scene_bimodal: 0.52,
            scene_spec_or_lowt: 0.22,
            scene_conf: 0.74,
            n_dfd2_obs: 1,
            n_dfd3_obs: 1,
            last_dfd_valid: 0.79,
            ..PolicyObsHistory::default()
        };
        let occ = FrameOcclusionCues {
            sec_peak: 0.18,
            spread_dof: 0.6,
            center_edge_ratio: 0.45,
            lr_asym: 0.08,
            pure_horiz_1d: false,
            near_fg_dz_um: None,
        };
        let inp = ConjPolicyStateInput {
            post: &post,
            snap: &snap,
            hist: &hist,
            occ,
            dark_stack_k: 1,
            cdaf_snr: 4.8,
            ev: 1.5,
            elapsed_ms: 92.0,
            cur_dir: gr_af_core::MotorDir::Near,
            has_pdaf: false,
            hv_ratio: 0.95,
        };
        let f_v2 = build_conj_policy_state_28(&inp);
        let f_v3_dfd = build_conj_policy_v3_state_28(&inp, 0.65, (true, false, 1), None);
        let blk = gr_af_core::ConjBracketLockInfo {
            z_lock_um: 310.0,
            sig_um: 5.5,
            prom_snr: 14.2,
            nb_snr: 9.4,
            pk_ratio: 1.48,
            center_edge_ratio: 0.28,
            n_pts: 6,
            is_fg_tile: false,
            is_lo_band: true,
            fg_swept: false,
        };
        let f_v3_brk = build_conj_policy_v3_state_28(&inp, 0.65, (false, true, 1), Some(blk));
        assert!(f_v3_dfd.iter().all(|v| v.is_finite()));
        assert!(f_v3_brk.iter().all(|v| v.is_finite()));
        assert_ne!(f_v2, f_v3_dfd);
        assert_ne!(f_v3_dfd, f_v3_brk);

        // 3. `PolicyCalibrator::calibrate_for_zone` preserves legacy identity (`no_pdaf: None`)
        //    and routes `!has_pdaf` strictly through `no_pdaf` when configured.
        let logits = [0.4_f32, -0.3, 0.5, -1.2, -0.2, 0.8];
        let id_cal = PolicyCalibrator::default();
        assert_eq!(
            id_cal.calibrate_for_zone(&logits, true),
            id_cal.calibrate(&logits)
        );
        assert_eq!(
            id_cal.calibrate_for_zone(&logits, false),
            id_cal.calibrate(&logits)
        );
        let mut z_cal = id_cal;
        let np = gr_af_core::PolicyZonePlatt {
            fl_lock_bias: 0.75,
            fl_lock_scale: 0.85,
            ..Default::default()
        };
        z_cal.no_pdaf = Some(np);
        assert!(z_cal.is_valid());
        let (h_pd, _) = z_cal.calibrate_for_zone(&logits, true).unwrap();
        let (h_np, _) = z_cal.calibrate_for_zone(&logits, false).unwrap();
        assert_eq!(
            h_pd.p_fl_lock,
            id_cal.calibrate(&logits).unwrap().0.p_fl_lock
        );
        assert!(h_np.p_fl_lock > h_pd.p_fl_lock + 0.12);

        // 4. Config validation rejects `policy_v2 && policy_v3` and `policy_v3` without `policy_id`,
        //    and preserves true-identity `policy_cal: null` (`policy_cal.is_none()`).
        let tmp =
            std::env::temp_dir().join(format!("gr4w_p4_cfg_test_{}.json", std::process::id()));
        for bad in [
            r#"{"label":"b1","arms":[{"id":"a","tier":"T3","label":"a","pre_mode":"s1_only","conj_mode":"full","policy_id":"p","policy_v2":true,"policy_v3":true}]}"#,
            r#"{"label":"b2","arms":[{"id":"a","tier":"T3","label":"a","pre_mode":"s1_only","conj_mode":"full","policy_v3":true}]}"#,
            r#"{"label":"b3","arms":[{"id":"a","tier":"T3","label":"a","pre_mode":"s1_only","conj_mode":"off","policy_id":"p","policy_v3":true}]}"#,
        ] {
            std::fs::write(&tmp, bad).unwrap();
            let err = format!(
                "{:?}",
                parse_and_validate_suite_config(&tmp, ParetoSplit::Val).unwrap_err()
            );
            assert!(err.contains("policy_v3"), "unexpected error: {err}");
        }
        let ok_id = r#"{"label":"ok","arms":[{"id":"id_arm","tier":"T3","label":"id","pre_mode":"s1_only","conj_mode":"full","policy_id":"p","policy_cal":null}]}"#;
        std::fs::write(&tmp, ok_id).unwrap();
        let parsed = parse_and_validate_suite_config(&tmp, ParetoSplit::Val).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(parsed.arms[0].policy_cal.is_none());
    }
}
