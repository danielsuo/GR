//! Live pixel-to-pulse `AFQW v1` closed-loop evaluation across any validated
//! [`CameraProfile`] (all 8 built-in profiles, `nom` & `DR`, S1-only & pre-S1):
//! 1. `scenarios_9_procedural`: exact 9-scenario `profile_eval` plant paired
//!    against `d5b03e0` `Baseline` + `HybridAfController` + `BayesAfController`
//!    (`Sat_S1`) and zero-ML classical-PDAF pre-S1 (`Bayes_Pre` / `Sat_Pre`),
//!    with defocused noisy procedural pixel buffers (zero semantic shortcut).
//! 2. `rgbd_2d` (when `--data-dir` is supplied): real RGB-D scenes (`train` or
//!    `val` only; `holdout` hard-refused) rendered through each camera profile's
//!    optics, PDAF coverage box, `LeadscrewPlant`, `SmallYccScene`, `48x32` ROI
//!    luma, and `9x116` split-pupil L/R strips.

use std::path::Path;

use gr_af_core::{
    AfFrameObs, AfqwSceneSignature, BayesAfConfig, FrameAfController, PreTriggerMotorCmd,
    SensorReadoutMode, PRE_TRIGGER_DUTY_WINDOW_MS, PRE_TRIGGER_MAX_DUTY, PRE_TRIGGER_MIN_STABLE_MS,
};
use gr_sim_camera::gr4_plant::ZAF_RING_PAN_INVALIDATE_RAD_S;
use gr_sim_camera::{
    sample_observation_2d, CalibratedExposure, CorrelationMode, PatchGeometry, ReadNoiseMode,
    ReadoutParams, ReadoutScratch, DEFAULT_EV_LADDER,
};
use gr_sim_world::{DataManifest, DatasetSplit};

use crate::afqw_eval::{
    bill_ml_step, build_variant_report, camera_spec_for_profile, compute_hv_summary,
    lv_raw_dims_for_profile, mwh_to_mj, sample_generic_split_pupil, sample_roi_luma_u8,
    summarize_diagnostics, AfqwAlphaPoint, AfqwBoundBundle, AfqwEvalError, AfqwHeadBundle,
    AfqwProfileLiveReport, AfqwProfileSuiteReport, AfqwRuntimeScratch, AfqwTelemetrySummary,
    AfqwVariantSpec, GenericStripReq, HvCoord, LiveHeadCall, PredSample, ProceduralFrameState,
    ProceduralProfileScene, SmallYccScene, VariantBuild, PRE_S1_REF_CADENCE_CALLS,
};
use crate::afqw_features::{
    DefocusFrameCausal, NonPhaseFrameMeta, SceneCausalInput, SplitPupilFrameCausal, YCC_LO_H,
    YCC_LO_W,
};
use crate::eval2d::{
    load_split_patches, load_verified_calibration, par_map_indexed, PreparedRgbdScene,
};
use crate::pareto::{ParetoSplit, MWH_TO_MJ};

use super::*;

const PROFILE_REF_P95_MS: f64 = 1_200.0;
const PROFILE_ALPHAS: [f64; 11] = [
    0.0, 0.10, 0.20, 0.30, 0.40, 0.55, 0.65, 0.75, 0.85, 0.93, 1.00,
];
const PROFILE_CANON_IDX: usize = 5;
const PRE_S1_LEAD_MS: f64 = 120.0;
const PRE_S1_MAX_DRIVE_MS: f64 = PRE_TRIGGER_MAX_DUTY * PRE_TRIGGER_DUTY_WINDOW_MS;

/// Options controlling optional live `AFQW v1` evaluation on [`CameraProfile`].
#[derive(Debug, Clone)]
pub struct ProfileAfqwOptions<'a> {
    pub bundle: &'a AfqwHeadBundle,
    /// Optional `data/` directory for the real-image 2D RGB-D 8-camera suite.
    pub data_dir: Option<&'a Path>,
    /// Locked split (`train` or `val`; `holdout` is always hard-refused).
    pub split: ParetoSplit,
    pub threads: usize,
}

#[derive(Debug, Clone)]
struct ProfLiveTrial {
    latency_ms: f64,
    locked: bool,
    hit_crit: bool,
    false_lock: bool,
    pre_s1_motor_mwh: f64,
    pre_s1_compute_mwh: f64,
    pre_s1_compute_4f_mwh: f64,
    post_s1_mwh: f64,
    post_s1_ml_compute_mwh: f64,
    pre_s1_duty_pct: f64,
    ml_compute_ms: f64,
    vd_slip_ms: f64,
    safety_viol: u32,
    slew_undercut: u32,
    kin_undercut: u32,
    tel: AfqwTelemetrySummary,
}

#[derive(Debug, Clone, Copy)]
struct ProfKinAudit {
    r_crit_steps: f64,
    r_fl_steps: f64,
    band_crit_ms: f64,
    band_fl_ms: f64,
    max_lash_steps: f64,
    max_sps_f: f64,
}

impl ProfKinAudit {
    fn new(profile: &CameraProfile, ap: f64, opts: &ProfileEvalOptions) -> Self {
        let um_per_step = PlantConfig::from_profile(profile).um_per_pulse.max(0.1);
        let max_sps_f = f64::from(
            profile
                .actuator()
                .max_velocity_at_temp_sps(Some(opts.ambient_temp_c))
                .max(1),
        );
        let r_crit_steps = (profile.lens.critical_half_dof_um(ap) / um_per_step).ceil();
        let r_fl_steps = (1.5 * profile.lens.critical_half_dof_um(ap) / um_per_step).ceil();
        let settle_ms = profile.actuator().settle_ms();
        Self {
            r_crit_steps,
            r_fl_steps,
            band_crit_ms: 1_000.0 * r_crit_steps / max_sps_f + settle_ms,
            band_fl_ms: 1_000.0 * r_fl_steps / max_sps_f + settle_ms,
            max_lash_steps: (profile.actuator().backlash_steps
                * if opts.domain_randomization { 1.25 } else { 1.0 })
            .ceil(),
            max_sps_f,
        }
    }

    fn is_kin_undercut(
        &self,
        outcome: (bool, bool, bool),
        latency_ms: f64,
        ok: (f64, u32),
        pre_budget_ms: f64,
    ) -> bool {
        let (locked, hit_crit, false_lock) = outcome;
        let (ok_lat_ms, ok_steps) = ok;
        if !locked || false_lock {
            return false;
        }
        let (r_steps, b_ms) = if hit_crit {
            (self.r_crit_steps, self.band_crit_ms)
        } else {
            (self.r_fl_steps, self.band_fl_ms)
        };
        (ok_steps as f64) > r_steps + self.max_lash_steps + 4.0
            && latency_ms + 1e-6 < (ok_lat_ms - b_ms - pre_budget_ms).max(0.0)
    }
}

fn card_to_coord(c: &ProfileScorecard) -> HvCoord {
    HvCoord {
        p50_ms: c.p50_lock_ms,
        p95_ms: c.p95_lock_ms,
        miss_pct: (100.0 - c.hit_crit_pct).clamp(0.0, 100.0),
        fl_pct: c.false_lock_pct,
        energy_mj: c.mean_energy_mj,
        energy_4f_mj: c.mean_energy_mj,
    }
}

fn non_phase_meta(obs: &AfObservation, ap: f64, is_pre: bool) -> NonPhaseFrameMeta {
    let exp_ms = f64::from(obs.exposure_us) * 1e-3;
    NonPhaseFrameMeta {
        af_aperture_f: ap,
        shooting_aperture_f: ap,
        frame_age_ms: 0.5 * exp_ms * f64::from(obs.coadded_frames.max(1)),
        mode_id: 9.0,
        svr: 0,
        is_pre_s1_cached: is_pre,
        in_motion_blur_um: 0.0,
        lens_velocity_pps: 0.0,
    }
}

fn wrap_pre_frame_obs(mut obs: AfObservation, ap: f64, has_pdaf: bool) -> AfFrameObs {
    obs.timestamp_ms = -PRE_S1_LEAD_MS;
    obs.frame_dt_ms = PRE_TRIGGER_MIN_STABLE_MS;
    AfFrameObs {
        obs,
        sensor_mode: SensorReadoutMode::Sm9Lv60,
        svr: 0,
        pdaf_enabled: has_pdaf,
        is_pre_s1_cached: false,
        frame_age_ms: 8.0,
        af_aperture_f: ap,
        shooting_aperture_f: ap,
        in_motion_blur_um: 0.0,
        lens_velocity_pps: 0.0,
        caf_gain_q13: [8192; 4],
        corr_curve: None,
        zaf_profile: None,
        zaf_raw: None,
        subject_prior: None,
    }
}

fn classical_pre_s1_probe(
    profile: &CameraProfile,
    ctx: &ControllerContext,
    alpha: f64,
    temp_c: f64,
    pre_obs: &AfObservation,
    ap: f64,
) -> Option<PreTriggerMotorCmd> {
    if !profile.phase_detect().is_present() {
        return None;
    }
    let mut probe = BayesAfController::new(profile, BayesAfConfig::with_pre_s1(alpha))
        .with_ambient_temp_c(temp_c);
    AfController::reset(&mut probe, ctx);
    let fobs = wrap_pre_frame_obs(pre_obs.clone(), ap, true);
    FrameAfController::observe_pre_s1(&mut probe, &fobs)
}

/// Applies a duty-capped (`<= 2.5%` of `10 s`) pre-S1 move on `plant`, returning
/// `(drive_ms, moved, post_s1_carry_ms)` while preserving exact mid-backlash state.
fn apply_capped_pre_s1_move(
    plant: &mut LeadscrewPlant,
    cmd: PreTriggerMotorCmd,
    eff_max_sps: u16,
    lead_ms: f64,
) -> (f64, bool, f64) {
    let min_p = i32::from(plant.config().lens.soft_min_pulse);
    let max_p = i32::from(plant.config().lens.soft_max_pulse);
    let cap = cmd.max_pps.min(eff_max_sps).max(1);
    let mut trial = plant.clone();
    let mut mv_ms = 0.0;
    if let Some(via) = cmd.via_pulse {
        mv_ms += trial
            .move_to(via.clamp(min_p, max_p), cap, false)
            .elapsed_ms;
    }
    mv_ms += trial
        .move_to(cmd.target_pulse.clamp(min_p, max_p), cap, false)
        .elapsed_ms;
    if mv_ms <= PRE_S1_MAX_DRIVE_MS + 1e-6 {
        let moved = trial.total_pulses() > plant.total_pulses();
        *plant = trial;
        let carry = (mv_ms - lead_ms.max(0.0)).max(0.0);
        (mv_ms, moved, carry)
    } else {
        // Hard plant-side 2.5% duty clamp: truncate direct step count to fit budget.
        let cur = plant.motor_pulse();
        let tgt = cmd.target_pulse.clamp(min_p, max_p);
        let settle = plant.config().base_settle_ms + plant.config().reversal_settle_ms + 8.0;
        let avail_ms = (PRE_S1_MAX_DRIVE_MS - settle).max(0.0);
        let max_steps = ((avail_ms * f64::from(cap) / 1_000.0).floor() as i32).max(0);
        let delta = (tgt - cur).clamp(-max_steps, max_steps);
        if delta == 0 {
            return (0.0, false, 0.0);
        }
        let mut t2 = plant.clone();
        let r = t2.move_to((cur + delta).clamp(min_p, max_p), cap, false);
        if r.elapsed_ms <= PRE_S1_MAX_DRIVE_MS + 1e-6 {
            let moved = t2.total_pulses() > plant.total_pulses();
            *plant = t2;
            (
                r.elapsed_ms,
                moved,
                (r.elapsed_ms - lead_ms.max(0.0)).max(0.0),
            )
        } else {
            (0.0, false, 0.0)
        }
    }
}

fn push_prof_diag(
    diags: &mut Vec<PredSample>,
    head: &'static str,
    truth: Option<(f64, &str)>,
    focus_ext_um: f64,
    fl_def_um: f64,
    call: &LiveHeadCall,
) {
    if let Some((subj_z_um, group)) = truth {
        diags.push(PredSample {
            head,
            group: group.to_owned(),
            pred_um: call.pred.mu_defocus_um,
            true_um: subj_z_um - focus_ext_um,
            anchor_um: call.anchor_mu_um,
            b_raw_um: call.pred.b_raw_um,
            b_cal_um: call.pred.b_cal_um,
            fl_def_um,
        });
    }
}

fn make_plant_cfg(profile: &CameraProfile, opts: &ProfileEvalOptions) -> (PlantConfig, u16) {
    let mut plant_cfg = PlantConfig::from_profile(profile);
    let eff_max_sps = profile
        .actuator()
        .max_velocity_at_temp_sps(Some(opts.ambient_temp_c));
    plant_cfg.lens.max_slew_pps = eff_max_sps;
    plant_cfg.lens.scan_max_pps = plant_cfg.lens.scan_max_pps.min(eff_max_sps);
    for r in &mut plant_cfg.lens.ramp {
        r.pps = r.pps.min(eff_max_sps);
    }
    (plant_cfg, eff_max_sps)
}

fn apply_af_cmd(
    plant: &mut LeadscrewPlant,
    cmd: AfCommand,
    eff_max_sps: u16,
    active_drive_ms: &mut f64,
    next_coadd: &mut u8,
) -> Option<AfStatus> {
    match cmd {
        AfCommand::MoveTo {
            target_pulse,
            max_pps,
            flyby,
        } => {
            *active_drive_ms += plant
                .move_to(target_pulse, max_pps.min(eff_max_sps), flyby)
                .elapsed_ms;
            None
        }
        AfCommand::MoveVia {
            via_pulse,
            target_pulse,
            max_pps,
        } => {
            let cap = max_pps.min(eff_max_sps);
            *active_drive_ms += plant.move_to(via_pulse, cap, false).elapsed_ms;
            *active_drive_ms += plant.move_to(target_pulse, cap, false).elapsed_ms;
            None
        }
        AfCommand::Capture { frames } => {
            *next_coadd = frames.clamp(1, 8);
            None
        }
        AfCommand::MoveAndFinish {
            via_pulse,
            target_pulse,
            max_pps,
            status,
        } => {
            let cap = max_pps.min(eff_max_sps);
            if let Some(via) = via_pulse {
                *active_drive_ms += plant.move_to(via, cap, false).elapsed_ms;
            }
            *active_drive_ms += plant.move_to(target_pulse, cap, false).elapsed_ms;
            Some(status)
        }
        AfCommand::Finish(status) => Some(status),
    }
}

fn summarize_prof_point(
    alpha: f64,
    trials: &[ProfLiveTrial],
) -> (AfqwAlphaPoint, AfqwTelemetrySummary) {
    let n = trials.len();
    let nf = n.max(1) as f64;
    let mut lats: Vec<f64> = trials.iter().map(|t| t.latency_ms).collect();
    lats.sort_by(f64::total_cmp);
    let mut hits = 0usize;
    let mut fls = 0usize;
    let mut pre_mot = 0.0;
    let mut pre_cmp = 0.0;
    let mut pre_4f = 0.0;
    let mut post = 0.0;
    let mut post_ml = 0.0;
    let mut max_duty = 0.0f64;
    let mut ml_ms = 0.0;
    let mut slip_ms = 0.0;
    let mut saf = 0u32;
    let mut slew = 0u32;
    let mut kin = 0u32;
    let mut tel = AfqwTelemetrySummary::default();
    for t in trials {
        hits += usize::from(t.hit_crit);
        fls += usize::from(t.false_lock);
        pre_mot += t.pre_s1_motor_mwh;
        pre_cmp += t.pre_s1_compute_mwh;
        pre_4f += t.pre_s1_compute_4f_mwh;
        post += t.post_s1_mwh;
        post_ml += t.post_s1_ml_compute_mwh;
        max_duty = max_duty.max(t.pre_s1_duty_pct);
        ml_ms += t.ml_compute_ms;
        slip_ms += t.vd_slip_ms;
        saf += t.safety_viol;
        slew += t.slew_undercut;
        kin += t.kin_undercut;
        tel.merge(&t.tel);
    }
    let m_pm = pre_mot / nf;
    let m_pc = pre_cmp / nf;
    let m_p4 = pre_4f / nf;
    let m_post = post / nf;
    let cname = if (alpha - 0.55).abs() < 1e-9 {
        "canonical".to_owned()
    } else {
        format!("alpha_{alpha:.2}")
    };
    (
        AfqwAlphaPoint {
            config_name: cname,
            alpha,
            n_trials: n,
            hit_crit_pct: 100.0 * (hits as f64) / nf,
            false_lock_pct: 100.0 * (fls as f64) / nf,
            p50_ms: percentile_sorted(&lats, 0.50),
            p95_ms: percentile_sorted(&lats, 0.95),
            mean_energy_mj: mwh_to_mj(m_pm + m_pc + m_post),
            mean_energy_4frame_mj: mwh_to_mj(m_pm + m_p4 + m_post),
            mean_pre_s1_motor_mwh: m_pm,
            mean_pre_s1_compute_mwh: m_pc,
            mean_post_s1_mwh: m_post,
            mean_post_s1_ml_compute_mwh: post_ml / nf,
            max_pre_s1_duty_pct: max_duty,
            mean_ml_compute_ms: ml_ms / nf,
            mean_vd_slip_ms: slip_ms / nf,
            safety_violations: saf,
            slew_undercuts: slew,
            kinematic_undercuts: kin,
        },
        tel,
    )
}

/// Shared plant-side frame-source adapter used by both `scenarios_9_procedural`
/// and `rgbd_2d` live-pixel profile episodes.
trait ProfileFrameSource {
    fn group_label(&self) -> &str;
    fn subject_z_at(&self, t_ms: f64) -> f64;
    fn gyro_at(&self, t_ms: f64) -> [f64; 2];
    fn sample_obs(
        &mut self,
        plant: &LeadscrewPlant,
        t_ms: f64,
        coadd: u8,
        rng: &mut SimRng,
    ) -> AfObservation;
    fn render_ycc(
        &mut self,
        plant: &LeadscrewPlant,
        t_ms: f64,
        ml_rng: &mut SimRng,
        out_ycc: &mut [u8],
    );
    fn render_roi(
        &mut self,
        plant: &LeadscrewPlant,
        t_ms: f64,
        coadd: u8,
        noise_buf: &mut Vec<f32>,
        ml_rng: &mut SimRng,
    ) -> [u8; crate::afqw_features::ROI_LUMA_W * crate::afqw_features::ROI_LUMA_H];
    fn render_sp(
        &mut self,
        plant: &LeadscrewPlant,
        obs: &AfObservation,
        t_ms: f64,
        coadd: u8,
        geom: &crate::afqw_features::CameraFeatureGeom,
        ml_rng: &mut SimRng,
    ) -> Option<SplitPupilFrameCausal>;
}

struct EpisodeCfg<'a> {
    profile: &'a CameraProfile,
    opts: &'a ProfileEvalOptions,
    ap: f64,
    eff_max_sps: u16,
    bound: &'a AfqwBoundBundle<'a>,
    variant: Option<AfqwVariantSpec>,
    uses_pre_s1: bool,
    alpha: f64,
    audit: ProfKinAudit,
    ok_lat_ms: f64,
    ok_steps: u32,
    record_diag: bool,
}

fn run_bayes_live_episode(
    ec: &EpisodeCfg<'_>,
    mut plant: LeadscrewPlant,
    src: &mut dyn ProfileFrameSource,
    rng: &mut SimRng,
    ml_rng: &mut SimRng,
    rt: &mut AfqwRuntimeScratch,
) -> Result<(ProfLiveTrial, Vec<PredSample>), AfqwEvalError> {
    let profile = ec.profile;
    let ap = ec.ap;
    let fl_def_um = 1.5 * profile.lens.coc_limit_um * ap;
    let mut ctx = ControllerContext::new(profile).with_aperture(ap);
    ctx.um_per_pulse = plant.config().um_per_pulse;
    if let Some(mode) = ec.opts.operating_mode {
        ctx = ctx.with_operating_mode(mode);
    }

    let mut ctrl = if ec.uses_pre_s1 {
        BayesAfController::new(profile, BayesAfConfig::with_pre_s1(ec.alpha))
            .with_ambient_temp_c(ec.opts.ambient_temp_c)
    } else {
        BayesAfController::for_profile_alpha(profile, ec.alpha)
            .with_ambient_temp_c(ec.opts.ambient_temp_c)
    };
    if let Some(v) = ec.variant {
        if !v.is_zero_ml() {
            ctrl.set_afqw_fusion(Some(v.fusion_config()));
        }
        if v.park_mode != gr_af_core::PreS1ParkMode::Off {
            ctrl.set_pre_s1_park(v.park_mode);
            if v.use_h3_pre {
                let _ =
                    ctrl.set_pre_s1_shrinkage(Some(gr_af_core::PreS1ShrinkageConfig::balanced()));
            }
        }
        if v.online_dr_cal {
            ctrl.set_online_dr_cal(true);
        }
        if v.conj_mode.is_enabled() {
            ctrl.set_conj_bracket(v.conj_mode);
        }
    }
    AfController::reset(&mut ctrl, &ctx);

    let park_mode = ec
        .variant
        .map_or(gr_af_core::PreS1ParkMode::Off, |v| v.park_mode);

    let want_h3_pre = ec
        .variant
        .is_some_and(|v| v.use_h3_pre && ec.bound.scene.is_some());
    let mut tel = AfqwTelemetrySummary::default();
    let mut diags = Vec::new();
    let mut pre_drive_ms = 0.0;
    let mut pre_carry_ms = 0.0;
    let mut pre_comp_mwh = 0.0;
    let mut pre_h3_unit_mwh = 0.0;
    let mut pre_h3_ran = false;
    let mut pre_steady = false;

    if ec.uses_pre_s1 {
        let g_pre = src.gyro_at(-PRE_S1_LEAD_MS);
        let omega_pre = if profile.imu().present {
            g_pre[0].hypot(g_pre[1])
        } else {
            0.0
        };
        if omega_pre <= ZAF_RING_PAN_INVALIDATE_RAD_S {
            pre_steady = true;
            let mut pre_rng = SimRng::from_seed(ml_rng.next_u64() ^ 0x5052_4553_3100_0001);
            let pre_obs = src.sample_obs(&plant, -PRE_S1_LEAD_MS, 1, &mut pre_rng);
            let classical_cmd = classical_pre_s1_probe(
                profile,
                &ctx,
                ec.alpha,
                ec.opts.ambient_temp_c,
                &pre_obs,
                ap,
            );
            if let Some(pcmd) = classical_cmd {
                let (mv, _, carry) =
                    apply_capped_pre_s1_move(&mut plant, pcmd, ec.eff_max_sps, PRE_S1_LEAD_MS);
                pre_drive_ms = mv;
                pre_carry_ms = carry;
                if want_h3_pre {
                    if let Some(sh) = ec.bound.scene.as_ref() {
                        pre_h3_unit_mwh = sh.cost.energy_mwh;
                    }
                }
            } else if want_h3_pre {
                if let Some(sh) = ec.bound.scene.as_ref() {
                    pre_h3_unit_mwh = sh.cost.energy_mwh;
                    if sh.cost.latency_ms <= PRE_S1_LEAD_MS {
                        let focus_ext = plant.optical_um();
                        src.render_ycc(&plant, -PRE_S1_LEAD_MS, ml_rng, &mut rt.ycc_buf);
                        let sig = AfqwSceneSignature::from_luma_u8(
                            &rt.ycc_buf[..YCC_LO_W * YCC_LO_H],
                            YCC_LO_W,
                            YCC_LO_H,
                            pre_obs.ev,
                        );
                        let in_pdaf = pre_obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
                        let inp = SceneCausalInput::from_af_obs(
                            &pre_obs,
                            ap,
                            ap,
                            &rt.ycc_buf,
                            &ec.bound.geom,
                        );
                        if let Some(call) = ec.bound.run_scene(
                            &inp,
                            in_pdaf,
                            -PRE_S1_LEAD_MS,
                            sig,
                            &mut rt.arena,
                        )? {
                            tel.h3_pre_calls += 1;
                            pre_comp_mwh += call.energy_mwh;
                            pre_h3_ran = true;
                            let truth = ec
                                .record_diag
                                .then(|| (src.subject_z_at(-PRE_S1_LEAD_MS), src.group_label()));
                            push_prof_diag(
                                &mut diags,
                                "H3_scene_pre_s1",
                                truth,
                                focus_ext,
                                fl_def_um,
                                &call,
                            );
                            let (pcmd_opt, _) = ctrl.observe_pre_s1_afqw(
                                &call.obs,
                                plant.motor_pulse(),
                                plant.dir(),
                                omega_pre,
                                PRE_TRIGGER_MIN_STABLE_MS,
                            );
                            if let Some(pcmd) = pcmd_opt {
                                let eff_lead = (PRE_S1_LEAD_MS - call.latency_ms).max(0.0);
                                let (mv, _, carry) = apply_capped_pre_s1_move(
                                    &mut plant,
                                    pcmd,
                                    ec.eff_max_sps,
                                    eff_lead,
                                );
                                pre_drive_ms = mv;
                                pre_carry_ms = carry;
                            }
                        }
                    }
                }
            } else if park_mode != gr_af_core::PreS1ParkMode::Off {
                let in_pdaf = pre_obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
                let (pcmd_opt, _) = ctrl.observe_pre_s1_park(&gr_af_core::PreS1ParkObs {
                    cur_cmd_pulse: pre_obs.commanded_pulse,
                    cur_dir: pre_obs.motor_dir,
                    gyro_omega_rad_s: omega_pre,
                    ev: pre_obs.ev,
                    mean_luma: pre_obs.cdaf.luma,
                    timestamp_ms: pre_obs.timestamp_ms,
                    frame_dt_ms: PRE_TRIGGER_MIN_STABLE_MS,
                    in_pdaf_region: in_pdaf,
                    scene_sig: None,
                });
                if let Some(pcmd) = pcmd_opt {
                    let (mv, moved, carry) =
                        apply_capped_pre_s1_move(&mut plant, pcmd, ec.eff_max_sps, PRE_S1_LEAD_MS);
                    pre_drive_ms = mv;
                    pre_carry_ms = carry;
                    if moved {
                        tel.pre_s1_moves += 1;
                    }
                }
            }
        }
    }

    let t_s1_start = plant.time_ms();
    if pre_carry_ms > 0.0 {
        plant.advance_time_ms(pre_carry_ms);
    }
    let opt_s1_start = plant.optical_pulse();
    let mut active_drive_ms = 0.0;
    let mut next_coadd = 1u8;
    let mut final_status = AfStatus::Failed;
    let mut h3_done = false;
    let mut need_sig_check = pre_h3_ran;
    let mut dfd_hist: Vec<(i32, DefocusFrameCausal)> = Vec::with_capacity(3);
    let mut sp_hist: Vec<SplitPupilFrameCausal> = Vec::with_capacity(2);
    let mut ml_compute_ms = 0.0;
    let mut vd_slip_ms = 0.0;
    let mut post_ml_mwh = 0.0;
    let compute_ms = (f64::from(profile.compute().fast_phase_budget_us) * 1e-3).clamp(0.15, 1.5);

    for _ in 0..MAX_PROFILE_STEPS {
        let t_now = plant.time_ms() - t_s1_start;
        let coadd = next_coadd;
        next_coadd = 1;
        let obs = src.sample_obs(&plant, t_now, coadd, rng);
        let t_vd = obs.frame_dt_ms / f64::from(coadd.max(1));
        plant.advance_time_ms(obs.frame_dt_ms);
        plant.advance_time_ms(compute_ms);

        let mut step_lat_ms = 0.0;
        let sig_mwh = 0.0;
        if let Some(v) = ec.variant {
            let in_pdaf = obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
            let omega = if profile.imu().present {
                obs.gyro_rad_s[0].hypot(obs.gyro_rad_s[1])
            } else {
                0.0
            };
            let panning = omega > ZAF_RING_PAN_INVALIDATE_RAD_S;
            let focus_ext = plant.optical_um();
            let truth_z = ec.record_diag.then(|| src.subject_z_at(t_now));
            let mut ycc_ready = false;
            let mut cur_sig = None;
            if need_sig_check {
                need_sig_check = false;
                src.render_ycc(&plant, t_now, ml_rng, &mut rt.ycc_buf);
                ycc_ready = true;
                cur_sig = AfqwSceneSignature::from_luma_u8(
                    &rt.ycc_buf[..YCC_LO_W * YCC_LO_H],
                    YCC_LO_W,
                    YCC_LO_H,
                    obs.ev,
                );
                if let Some(s) = cur_sig {
                    ctrl.stage_afqw_scene_signature(s);
                }
                tel.sig_checks += 1;
                // Fold `sig_lat_ms` into `step_lat_ms` so `bill_ml_step` bills
                // both latency (incl. `.ceil()` VD slip) and `sig_energy_mwh` once.
                step_lat_ms += ec.bound.sig_lat_ms;
            }
            if panning {
                dfd_hist.clear();
                sp_hist.clear();
            } else {
                if v.use_h3_on_s1 && !h3_done && ec.bound.scene.is_some() {
                    if !ycc_ready {
                        src.render_ycc(&plant, t_now, ml_rng, &mut rt.ycc_buf);
                        cur_sig = AfqwSceneSignature::from_luma_u8(
                            &rt.ycc_buf[..YCC_LO_W * YCC_LO_H],
                            YCC_LO_W,
                            YCC_LO_H,
                            obs.ev,
                        );
                    }
                    let inp =
                        SceneCausalInput::from_af_obs(&obs, ap, ap, &rt.ycc_buf, &ec.bound.geom);
                    if let Some(call) = ec.bound.run_scene(
                        &inp,
                        in_pdaf,
                        obs.timestamp_ms,
                        cur_sig,
                        &mut rt.arena,
                    )? {
                        h3_done = true;
                        tel.h3_on_s1_calls += 1;
                        step_lat_ms += call.latency_ms;
                        let _ = ctrl.stage_afqw_observation(call.obs);
                        push_prof_diag(
                            &mut diags,
                            "H3_scene_s1",
                            truth_z.map(|z| (z, src.group_label())),
                            focus_ext,
                            fl_def_um,
                            &call,
                        );
                    }
                }
                if v.use_h2 {
                    if let Some(need) = ec.bound.defocus_len() {
                        let cmd_p = obs.commanded_pulse;
                        if dfd_hist.last().is_none_or(|(p, _)| *p != cmd_p) {
                            let roi =
                                src.render_roi(&plant, t_now, coadd, &mut rt.noise_buf, ml_rng);
                            let df = DefocusFrameCausal::from_af_obs(
                                &obs,
                                non_phase_meta(&obs, ap, false),
                                roi,
                                &ec.bound.geom,
                            );
                            dfd_hist.push((cmd_p, df));
                            if dfd_hist.len() > need {
                                dfd_hist.remove(0);
                            }
                            if dfd_hist.len() == need {
                                let frames: Vec<_> =
                                    dfd_hist.iter().map(|(_, f)| f.clone()).collect();
                                if let Some(call) = ec.bound.run_defocus(
                                    &frames,
                                    in_pdaf,
                                    obs.timestamp_ms,
                                    &mut rt.arena,
                                )? {
                                    tel.h2_calls += 1;
                                    step_lat_ms += call.latency_ms;
                                    let _ = ctrl.stage_afqw_observation(call.obs);
                                    push_prof_diag(
                                        &mut diags,
                                        "H2_defocus_s1",
                                        truth_z.map(|z| (z, src.group_label())),
                                        focus_ext,
                                        fl_def_um,
                                        &call,
                                    );
                                }
                            }
                        }
                    }
                }
                if v.use_h1 && in_pdaf && ec.bound.split_pupil.is_some() {
                    if let Some(cur) =
                        src.render_sp(&plant, &obs, t_now, coadd, &ec.bound.geom, ml_rng)
                    {
                        let p1 = sp_hist.last().map(|p| cur.make_prev(p));
                        let p2 = (sp_hist.len() >= 2)
                            .then(|| cur.make_prev(&sp_hist[sp_hist.len() - 2]));
                        if let Some(call) = ec.bound.run_split_pupil(
                            &cur,
                            p1.as_ref(),
                            p2.as_ref(),
                            in_pdaf,
                            obs.timestamp_ms,
                            &mut rt.arena,
                        )? {
                            tel.h1_calls += 1;
                            step_lat_ms += call.latency_ms;
                            let _ = ctrl.stage_afqw_observation(call.obs);
                            push_prof_diag(
                                &mut diags,
                                "H1_split_pupil_s1",
                                truth_z.map(|z| (z, src.group_label())),
                                focus_ext,
                                fl_def_um,
                                &call,
                            );
                        }
                        sp_hist.push(cur);
                        if sp_hist.len() > 2 {
                            sp_hist.remove(0);
                        }
                    }
                }
            }
        }

        let cmd = AfController::step(&mut ctrl, &obs);
        let is_finish = matches!(cmd, AfCommand::Finish(_) | AfCommand::MoveAndFinish { .. });
        let (ex, sl, em) =
            bill_ml_step(step_lat_ms, compute_ms, t_vd, is_finish, ec.bound.power_mw);
        if ex + sl > 0.0 {
            plant.advance_time_ms(ex + sl);
        }
        ml_compute_ms += ex;
        vd_slip_ms += sl;
        post_ml_mwh += em + sig_mwh;

        if let Some(st) = apply_af_cmd(
            &mut plant,
            cmd,
            ec.eff_max_sps,
            &mut active_drive_ms,
            &mut next_coadd,
        ) {
            final_status = st;
            break;
        }
    }

    if let Some(st) = ctrl.afqw_stats() {
        tel.add_stats(&st);
    }
    let latency_ms = plant.time_ms() - t_s1_start;
    let hold_ms = (latency_ms - active_drive_ms).max(0.0);
    let act = profile.actuator();
    let comp = profile.compute();
    let base_post_mj = (act.drive_power_mw * active_drive_ms
        + act.hold_power_mw * hold_ms
        + comp.active_power_mw * (latency_ms * 0.15))
        * 1e-3;
    let post_s1_mwh = base_post_mj / MWH_TO_MJ + post_ml_mwh;
    let pre_s1_motor_mwh = act.drive_power_mw * pre_drive_ms / 3.6e6;
    let pre_s1_compute_4f_mwh = if want_h3_pre && pre_steady && pre_h3_unit_mwh > 0.0 {
        pre_comp_mwh.max(f64::from(PRE_S1_REF_CADENCE_CALLS) * pre_h3_unit_mwh)
    } else {
        pre_comp_mwh
    };
    let duty = pre_drive_ms / PRE_TRIGGER_DUTY_WINDOW_MS;
    let duty_clean = if ec.uses_pre_s1 {
        duty <= PRE_TRIGGER_MAX_DUTY + 1e-6
    } else {
        pre_drive_ms == 0.0
    };

    let t_exp_ms = latency_ms + profile.body.shutter_lag_ms();
    let abs_def = (src.subject_z_at(t_exp_ms) - plant.optical_um()).abs();
    let coc_um = profile.lens.coc_diameter_um(abs_def, ap);
    let locked = final_status == AfStatus::Locked;
    let hit_crit = locked && coc_um <= profile.lens.coc_limit_um;
    let false_lock = locked && coc_um > 1.5 * profile.lens.coc_limit_um;
    let min_slew_ms = f64::from((plant.optical_pulse() - opt_s1_start).unsigned_abs()) * 1_000.0
        / ec.audit.max_sps_f;
    let slew_bad = latency_ms + 1e-6 < min_slew_ms;
    let pre_budget_ms = if ec.uses_pre_s1 && pre_steady {
        PRE_S1_LEAD_MS.min(PRE_S1_MAX_DRIVE_MS)
    } else {
        0.0
    };
    let kin_bad = ec.audit.is_kin_undercut(
        (locked, hit_crit, false_lock),
        latency_ms,
        (ec.ok_lat_ms, ec.ok_steps),
        pre_budget_ms,
    );

    Ok((
        ProfLiveTrial {
            latency_ms,
            locked,
            hit_crit,
            false_lock,
            pre_s1_motor_mwh,
            pre_s1_compute_mwh: pre_comp_mwh,
            pre_s1_compute_4f_mwh,
            post_s1_mwh,
            post_s1_ml_compute_mwh: post_ml_mwh,
            pre_s1_duty_pct: 100.0 * duty,
            ml_compute_ms,
            vd_slip_ms,
            safety_viol: u32::from(plant.verify_invariants().is_err() || !duty_clean),
            slew_undercut: u32::from(slew_bad),
            kin_undercut: u32::from(kin_bad),
            tel,
        },
        diags,
    ))
}

struct ProcSource<'a> {
    profile: &'a CameraProfile,
    label: String,
    ap: f64,
    eff_ev: f64,
    dist_m: f64,
    vel_mps: f64,
    mfd_m: f64,
    stroke_um: f64,
    focus_shift_um: f64,
    bg_z_um: Option<f64>,
    contrast: f64,
    hv_ratio: f64,
    has_bg: bool,
    shake_rad_s: f64,
    phase_gain: f64,
    phase_bias_um: f64,
    tex_seed: u64,
    proc_scene: Option<ProceduralProfileScene>,
}

impl ProcSource<'_> {
    fn ensure_scene(&mut self) -> &ProceduralProfileScene {
        self.proc_scene.get_or_insert_with(|| {
            ProceduralProfileScene::new(
                self.tex_seed,
                self.profile,
                self.contrast,
                self.hv_ratio,
                self.dist_m,
                self.has_bg,
            )
        })
    }

    fn frame_state(&self, plant: &LeadscrewPlant, t_ms: f64, coadd: u8) -> ProceduralFrameState {
        ProceduralFrameState {
            aperture_f: self.ap,
            eff_ev: self.eff_ev,
            focus_ext_um: plant.optical_um(),
            subject_z_um: self.subject_z_at(t_ms),
            bg_z_um: self.bg_z_um,
            phase_gain: self.phase_gain,
            phase_bias_um: self.phase_bias_um,
            coadd,
        }
    }
}

impl ProfileFrameSource for ProcSource<'_> {
    fn group_label(&self) -> &str {
        &self.label
    }

    fn subject_z_at(&self, t_ms: f64) -> f64 {
        let d = (self.dist_m + self.vel_mps * (t_ms * 1e-3)).max(self.mfd_m * 1.05);
        (self.profile.lens.extension_um(d) + self.focus_shift_um).clamp(0.0, self.stroke_um * 0.96)
    }

    fn gyro_at(&self, t_ms: f64) -> [f64; 2] {
        [
            self.shake_rad_s * (0.019 * t_ms + 0.7).sin(),
            0.7 * self.shake_rad_s * (0.023 * t_ms + 1.9).cos(),
        ]
    }

    fn sample_obs(
        &mut self,
        plant: &LeadscrewPlant,
        t_ms: f64,
        coadd: u8,
        rng: &mut SimRng,
    ) -> AfObservation {
        let mut obs = synthesize_profile_obs(
            self.profile,
            plant,
            &SceneStimulus {
                aperture_f: self.ap,
                eff_ev: self.eff_ev,
                subject_z_um: self.subject_z_at(t_ms),
                bg_z_um: self.bg_z_um,
                contrast: self.contrast,
                hv_ratio: self.hv_ratio,
                gyro_true_rad_s: self.gyro_at(t_ms),
                phase_gain: self.phase_gain,
                phase_bias_um: self.phase_bias_um,
                coadd,
            },
            rng,
        );
        obs.timestamp_ms = t_ms;
        obs
    }

    fn render_ycc(
        &mut self,
        plant: &LeadscrewPlant,
        t_ms: f64,
        ml_rng: &mut SimRng,
        out_ycc: &mut [u8],
    ) {
        let st = self.frame_state(plant, t_ms, 1);
        let prof = self.profile;
        self.ensure_scene().render_ycc(prof, st, ml_rng, out_ycc);
    }

    fn render_roi(
        &mut self,
        plant: &LeadscrewPlant,
        t_ms: f64,
        coadd: u8,
        _noise_buf: &mut Vec<f32>,
        ml_rng: &mut SimRng,
    ) -> [u8; crate::afqw_features::ROI_LUMA_W * crate::afqw_features::ROI_LUMA_H] {
        let st = self.frame_state(plant, t_ms, coadd);
        let prof = self.profile;
        self.ensure_scene().render_roi_luma(prof, st, ml_rng)
    }

    fn render_sp(
        &mut self,
        plant: &LeadscrewPlant,
        obs: &AfObservation,
        t_ms: f64,
        coadd: u8,
        geom: &crate::afqw_features::CameraFeatureGeom,
        ml_rng: &mut SimRng,
    ) -> Option<SplitPupilFrameCausal> {
        let st = self.frame_state(plant, t_ms, coadd);
        let meta = non_phase_meta(obs, self.ap, false);
        let prof = self.profile;
        self.ensure_scene()
            .render_split_pupil(prof, obs, meta, st, geom, ml_rng)
    }
}

fn init_proc_trial<'a>(
    profile: &'a CameraProfile,
    scenario: ProfileScenarioKind,
    seed: u64,
    opts: &ProfileEvalOptions,
    ap: f64,
) -> (LeadscrewPlant, u16, ProcSource<'a>, SimRng, SimRng) {
    let raw_seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (u64::from(profile.camera_id_u32()) << 17)
        ^ (scenario as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
    let mut rng = SimRng::from_seed(raw_seed);
    let ml_rng = SimRng::from_seed(raw_seed ^ 0xAF02_8833_1144_7799);
    let (mut plant_cfg, eff_max_sps) = make_plant_cfg(profile, opts);
    let (phase_gain, phase_bias_um) = if opts.domain_randomization {
        let lash_scale = (profile.actuator().backlash_steps * 0.25).round() as i32;
        if lash_scale > 0 {
            plant_cfg = plant_cfg.with_backlash_drift(rng.int_inclusive(-lash_scale, lash_scale));
        }
        (
            1.0 + rng.uniform(-0.04, 0.04),
            rng.normal(0.0, 0.25 * profile.lens.coc_limit_um),
        )
    } else {
        (1.0, 0.0)
    };
    let stroke_um = profile.lens.normal_stroke_um().max(20.0);
    let mfd_m = profile.lens.min_focus_distance_m();
    let (base_ev, dist_m, vel_mps, contrast, hv_ratio, has_bg, shake_rad_s) = match scenario {
        ProfileScenarioKind::DaylightStatic => (
            12.0,
            rng.uniform((2.2 * mfd_m).max(0.9), 5.0),
            0.0,
            0.62,
            0.85,
            false,
            0.02,
        ),
        ProfileScenarioKind::PortraitWideOpen => (
            10.0,
            rng.uniform((1.8 * mfd_m).max(0.75), 2.2),
            0.0,
            0.55,
            0.80,
            false,
            0.03,
        ),
        ProfileScenarioKind::IndoorDim => (
            4.5,
            rng.uniform((2.0 * mfd_m).max(0.9), 3.5),
            0.0,
            0.48,
            0.78,
            false,
            0.04,
        ),
        ProfileScenarioKind::NightLowLight => (
            0.0,
            rng.uniform((2.5 * mfd_m).max(1.1), 4.5),
            0.0,
            0.42,
            0.75,
            false,
            0.05,
        ),
        ProfileScenarioKind::ApproachingSubject => {
            (10.5, rng.uniform(1.6, 3.6), -0.45, 0.58, 0.82, false, 0.04)
        }
        ProfileScenarioKind::HorizontalTexture => {
            (9.5, rng.uniform(1.0, 3.5), 0.0, 0.60, 0.08, false, 0.02)
        }
        ProfileScenarioKind::ForegroundBusyBg => {
            (10.0, rng.uniform(1.0, 2.0), 0.0, 0.56, 0.82, true, 0.03)
        }
        ProfileScenarioKind::CloseFocus => (
            9.0,
            rng.uniform((1.25 * mfd_m).max(0.25), (2.4 * mfd_m).max(0.75)),
            0.0,
            0.58,
            0.82,
            false,
            0.03,
        ),
        ProfileScenarioKind::HandshakeBurst => {
            (7.5, rng.uniform(1.1, 3.2), 0.0, 0.55, 0.80, false, 0.42)
        }
    };
    let eff_ev = profile.lens.effective_ev(base_ev, opts.nd_engaged);
    let focus_shift_um = profile.lens.focus_shift_um(ap);
    let bg_z_um = has_bg.then(|| profile.lens.extension_um(12.0).clamp(0.0, stroke_um * 0.5));
    let max_pos = profile.actuator().pos_max_steps.max(1);
    let init_frac = rng.uniform(0.05, 0.72);
    let init_pos = ((f64::from(max_pos) * init_frac).round() as i32).clamp(0, max_pos);
    let init_dir = if seed.is_multiple_of(2) {
        MotorDir::Far
    } else {
        MotorDir::Near
    };
    let plant = LeadscrewPlant::new(plant_cfg, init_pos, init_dir);
    let src = ProcSource {
        profile,
        label: format!("{scenario:?}"),
        ap,
        eff_ev,
        dist_m,
        vel_mps,
        mfd_m,
        stroke_um,
        focus_shift_um,
        bg_z_um,
        contrast,
        hv_ratio,
        has_bg,
        shake_rad_s,
        phase_gain,
        phase_bias_um,
        tex_seed: raw_seed,
        proc_scene: None,
    };
    (plant, eff_max_sps, src, rng, ml_rng)
}

struct RgbdSource<'a> {
    profile: &'a CameraProfile,
    spec: &'a gr_fw::CameraSpec,
    scene: &'a PreparedRgbdScene,
    ycc: Option<&'a SmallYccScene>,
    exp: &'a CalibratedExposure,
    patch_geom: &'a PatchGeometry,
    ap: f64,
    phase_gain: f64,
    phase_bias_um: f64,
    gyro: [f64; 2],
    scratch: ReadoutScratch,
}

impl ProfileFrameSource for RgbdSource<'_> {
    fn group_label(&self) -> &str {
        &self.scene.dataset
    }

    fn subject_z_at(&self, _t_ms: f64) -> f64 {
        self.scene.subject_z_um
    }

    fn gyro_at(&self, _t_ms: f64) -> [f64; 2] {
        self.gyro
    }

    fn sample_obs(
        &mut self,
        plant: &LeadscrewPlant,
        t_ms: f64,
        coadd: u8,
        rng: &mut SimRng,
    ) -> AfObservation {
        let frame = self.scene.renderer.frame_at_pulse(plant.optical_pulse());
        let mut obs = sample_observation_2d(
            &frame,
            plant,
            &ReadoutParams {
                spec: self.spec,
                geom: self.patch_geom,
                exposure: self.exp,
                roi_bbox_norm: self.scene.roi_bbox_norm,
                timestamp_ms: t_ms,
                coadded_frames: coadd,
                corr_mode: CorrelationMode::Zncc,
                gyro_rad_s: self.gyro,
            },
            &mut self.scratch,
            rng,
        );
        if (self.phase_gain - 1.0).abs() > 1e-12 || self.phase_bias_um.abs() > 1e-12 {
            for z in &mut obs.pdaf_zones {
                if z.in_pdaf_region {
                    z.phase_defocus_um = z.phase_defocus_um * self.phase_gain + self.phase_bias_um;
                }
            }
        }
        obs
    }

    fn render_ycc(
        &mut self,
        plant: &LeadscrewPlant,
        _t_ms: f64,
        ml_rng: &mut SimRng,
        out_ycc: &mut [u8],
    ) {
        if let Some(ycc) = self.ycc {
            ycc.render_ycc_128x96(
                self.profile,
                self.ap,
                plant.optical_um(),
                self.exp,
                ml_rng,
                out_ycc,
            );
        }
    }

    fn render_roi(
        &mut self,
        plant: &LeadscrewPlant,
        _t_ms: f64,
        coadd: u8,
        noise_buf: &mut Vec<f32>,
        ml_rng: &mut SimRng,
    ) -> [u8; crate::afqw_features::ROI_LUMA_W * crate::afqw_features::ROI_LUMA_H] {
        let frame = self.scene.renderer.frame_at_pulse(plant.optical_pulse());
        sample_roi_luma_u8(&frame, self.patch_geom, self.exp, coadd, noise_buf, ml_rng)
    }

    fn render_sp(
        &mut self,
        plant: &LeadscrewPlant,
        obs: &AfObservation,
        _t_ms: f64,
        coadd: u8,
        geom: &crate::afqw_features::CameraFeatureGeom,
        ml_rng: &mut SimRng,
    ) -> Option<SplitPupilFrameCausal> {
        let mut mask = 0u16;
        for z in &obs.pdaf_zones {
            if z.in_pdaf_region && z.zone_id < 9 {
                mask |= 1u16 << z.zone_id;
            }
        }
        if mask == 0 {
            return None;
        }
        let frame = self.scene.renderer.frame_at_pulse(plant.optical_pulse());
        sample_generic_split_pupil(
            &GenericStripReq {
                profile: self.profile,
                spec: self.spec,
                patch_geom: self.patch_geom,
                feat_geom: geom,
                frame: &frame,
                exp: self.exp,
                obs,
                meta: non_phase_meta(obs, self.ap, false),
                in_box_mask: mask,
                coadd,
            },
            ml_rng,
        )
    }
}

struct SuiteBuildCtx<'a> {
    suite_id: &'a str,
    frame_source: &'a str,
    n_trials: usize,
    bayes_s1_coords: &'a [HvCoord],
    sat_s1_coords: &'a [HvCoord],
    variants: &'a [AfqwVariantSpec],
    threads: usize,
}

fn run_suite_variants<F>(
    sctx: &SuiteBuildCtx<'_>,
    run_one: F,
) -> Result<AfqwProfileSuiteReport, AfqwEvalError>
where
    F: Fn(
            usize,
            Option<AfqwVariantSpec>,
            bool,
            f64,
            bool,
        ) -> Result<(ProfLiveTrial, Vec<PredSample>), AfqwEvalError>
        + Sync,
{
    let idxs: Vec<usize> = (0..sctx.n_trials).collect();
    let mut total_audited = 0usize;
    let mut total_saf = 0u32;
    let mut total_slew = 0u32;
    let mut total_kin = 0u32;
    let mut diags = Vec::new();

    // Zero-ML classical-PDAF pre-S1 Bayes baseline (identical to S1-only on zero-PDAF cameras).
    let mut b_pre_coords = Vec::with_capacity(PROFILE_ALPHAS.len());
    for &a in &PROFILE_ALPHAS {
        let res = par_map_indexed(&idxs, sctx.threads, |_, &ti| {
            run_one(ti, None, true, a, false)
        });
        let mut trials = Vec::with_capacity(res.len());
        for item in res {
            let (t, _) = item?;
            total_audited += 1;
            total_saf += t.safety_viol;
            total_slew += t.slew_undercut;
            total_kin += t.kin_undercut;
            let _ = t.locked;
            trials.push(t);
        }
        let (pt, _) = summarize_prof_point(a, &trials);
        b_pre_coords.push(pt.hv_coord());
    }
    let mut sat_pre_coords = Vec::with_capacity(sctx.sat_s1_coords.len() + b_pre_coords.len());
    sat_pre_coords.extend_from_slice(sctx.sat_s1_coords);
    sat_pre_coords.extend_from_slice(&b_pre_coords);

    let bayes_s1_hv = compute_hv_summary(sctx.bayes_s1_coords, PROFILE_REF_P95_MS);
    let sat_s1_hv = compute_hv_summary(sctx.sat_s1_coords, PROFILE_REF_P95_MS);
    let bayes_pre_s1_hv = compute_hv_summary(&b_pre_coords, PROFILE_REF_P95_MS);
    let sat_pre_s1_hv = compute_hv_summary(&sat_pre_coords, PROFILE_REF_P95_MS);

    let mut v_reports = Vec::with_capacity(sctx.variants.len());
    for &v in sctx.variants {
        let rec_var = matches!(
            v.id,
            "h1_split_pupil_s1" | "h2_defocus_s1" | "h3_scene_s1" | "h3_scene_pre_s1_balanced"
        );
        let mut pts = Vec::with_capacity(PROFILE_ALPHAS.len());
        let mut tel = AfqwTelemetrySummary::default();
        for (ai, &a) in PROFILE_ALPHAS.iter().enumerate() {
            let rec = rec_var && ai == PROFILE_CANON_IDX;
            let res = par_map_indexed(&idxs, sctx.threads, |_, &ti| {
                run_one(ti, Some(v), v.uses_pre_s1, a, rec)
            });
            let mut trials = Vec::with_capacity(res.len());
            for item in res {
                let (t, ds) = item?;
                total_audited += 1;
                total_saf += t.safety_viol;
                total_slew += t.slew_undercut;
                total_kin += t.kin_undercut;
                trials.push(t);
                diags.extend(ds);
            }
            let (pt, t) = summarize_prof_point(a, &trials);
            pts.push(pt);
            tel.merge(&t);
        }
        let (bhv, shv, sc) = if v.uses_pre_s1 {
            (&bayes_pre_s1_hv, &sat_pre_s1_hv, sat_pre_coords.as_slice())
        } else {
            (&bayes_s1_hv, &sat_s1_hv, sctx.sat_s1_coords)
        };
        v_reports.push(build_variant_report(VariantBuild {
            variant_id: v.id.to_owned(),
            uses_pre_s1: v.uses_pre_s1,
            preset: v.preset.slug().to_owned(),
            points: pts,
            canonical_idx: PROFILE_CANON_IDX,
            bayes_hv: bhv,
            sat_hv: shv,
            sat_coords: sc,
            ref_p95_ms: PROFILE_REF_P95_MS,
            telemetry: tel,
        }));
    }

    let mut sat_pre2_coords = sat_pre_coords.clone();
    let mut has_park = false;
    for vr in &v_reports {
        if vr.variant_id.starts_with("sat_pre2_park_") {
            has_park = true;
            sat_pre2_coords.extend(vr.points.iter().map(|p| p.hv_coord()));
        }
    }
    let sat_pre2_hv = if has_park {
        for vr in &mut v_reports {
            if vr.uses_pre_s1 {
                let mut u = sat_pre2_coords.clone();
                u.extend(vr.points.iter().map(|p| p.hv_coord()));
                vr.sat_pre2_union_hv = Some(compute_hv_summary(&u, PROFILE_REF_P95_MS));
            }
        }
        Some(compute_hv_summary(&sat_pre2_coords, PROFILE_REF_P95_MS))
    } else {
        None
    };

    let mut sat_s1_v3_coords = sctx.sat_s1_coords.to_vec();
    let mut sat_pre3_coords = sat_pre2_coords.clone();
    let mut has_v3_s1 = false;
    let mut has_v3_pre = false;
    for vr in &v_reports {
        if vr.variant_id.starts_with("sat_s1_v3_") {
            has_v3_s1 = true;
            sat_s1_v3_coords.extend(vr.points.iter().map(|p| p.hv_coord()));
            sat_pre3_coords.extend(vr.points.iter().map(|p| p.hv_coord()));
        } else if vr.variant_id.starts_with("sat_pre3_") {
            has_v3_pre = true;
            sat_pre3_coords.extend(vr.points.iter().map(|p| p.hv_coord()));
        }
    }
    let sat_s1_v3_hv = has_v3_s1.then(|| compute_hv_summary(&sat_s1_v3_coords, PROFILE_REF_P95_MS));
    let sat_pre3_hv =
        (has_v3_s1 || has_v3_pre).then(|| compute_hv_summary(&sat_pre3_coords, PROFILE_REF_P95_MS));
    let mut p4_shrunk_coords = Vec::new();
    for vr in &v_reports {
        if vr.variant_id.starts_with("h3_scene_pre_s1_shrunk_")
            || vr.variant_id.starts_with("h3_scene_pre_s1_conj_shrunk_")
        {
            p4_shrunk_coords.extend(vr.points.iter().map(|p| p.hv_coord()));
        }
    }
    let afqw_p4_shrunk_hv = (!p4_shrunk_coords.is_empty())
        .then(|| compute_hv_summary(&p4_shrunk_coords, PROFILE_REF_P95_MS));
    let sat_pre3_union_p4_hv =
        ((has_v3_s1 || has_v3_pre) && !p4_shrunk_coords.is_empty()).then(|| {
            let mut u = sat_pre3_coords;
            u.extend(p4_shrunk_coords);
            compute_hv_summary(&u, PROFILE_REF_P95_MS)
        });

    Ok(AfqwProfileSuiteReport {
        suite_id: sctx.suite_id.to_owned(),
        frame_source: sctx.frame_source.to_owned(),
        n_trials: sctx.n_trials,
        bayes_s1_hv,
        sat_s1_hv,
        bayes_pre_s1_hv,
        sat_pre_s1_hv,
        sat_pre2_hv,
        sat_s1_v3_hv,
        sat_pre3_hv,
        afqw_p4_shrunk_hv,
        sat_pre3_union_p4_hv,
        variants: v_reports,
        diagnostics: summarize_diagnostics(&diags),
        total_trials_audited: total_audited,
        total_safety_violations: total_saf,
        total_slew_undercuts: total_slew,
        total_kinematic_undercuts: total_kin,
    })
}

fn run_classical_rgbd_ctrl(
    opts: &ProfileEvalOptions,
    eff_max_sps: u16,
    mut plant: LeadscrewPlant,
    src: &mut RgbdSource<'_>,
    rng: &mut SimRng,
    ctrl: &mut dyn AfController,
) -> (f64, bool, bool, f64) {
    let profile = src.profile;
    let ap = src.ap;
    let mut ctx = ControllerContext::new(profile).with_aperture(ap);
    ctx.um_per_pulse = plant.config().um_per_pulse;
    if let Some(m) = opts.operating_mode {
        ctx = ctx.with_operating_mode(m);
    }
    ctrl.reset(&ctx);
    let compute_ms = (f64::from(profile.compute().fast_phase_budget_us) * 1e-3).clamp(0.15, 1.5);
    let mut active_drive_ms = 0.0;
    let mut next_coadd = 1u8;
    let mut status = AfStatus::Failed;
    for _ in 0..MAX_PROFILE_STEPS {
        let t_now = plant.time_ms();
        let coadd = next_coadd;
        next_coadd = 1;
        let obs = src.sample_obs(&plant, t_now, coadd, rng);
        plant.advance_time_ms(obs.frame_dt_ms);
        plant.advance_time_ms(compute_ms);
        let cmd = ctrl.step(&obs);
        if let Some(st) = apply_af_cmd(
            &mut plant,
            cmd,
            eff_max_sps,
            &mut active_drive_ms,
            &mut next_coadd,
        ) {
            status = st;
            break;
        }
    }
    let lat = plant.time_ms();
    let hold = (lat - active_drive_ms).max(0.0);
    let act = profile.actuator();
    let comp = profile.compute();
    let e_mj = (act.drive_power_mw * active_drive_ms
        + act.hold_power_mw * hold
        + comp.active_power_mw * (lat * 0.15))
        * 1e-3;
    let coc = profile
        .lens
        .coc_diameter_um((src.scene.subject_z_um - plant.optical_um()).abs(), ap);
    let locked = status == AfStatus::Locked;
    (
        lat,
        locked && coc <= profile.lens.coc_limit_um,
        locked && coc > 1.5 * profile.lens.coc_limit_um,
        e_mj,
    )
}

fn summarize_simple_coord(rows: &[(f64, bool, bool, f64)]) -> HvCoord {
    let nf = rows.len().max(1) as f64;
    let mut lats: Vec<f64> = rows.iter().map(|r| r.0).collect();
    lats.sort_by(f64::total_cmp);
    let hits = rows.iter().filter(|r| r.1).count() as f64;
    let fls = rows.iter().filter(|r| r.2).count() as f64;
    let e_mj = rows.iter().map(|r| r.3).sum::<f64>() / nf;
    HvCoord {
        p50_ms: percentile_sorted(&lats, 0.50),
        p95_ms: percentile_sorted(&lats, 0.95),
        miss_pct: (100.0 - 100.0 * hits / nf).clamp(0.0, 100.0),
        fl_pct: 100.0 * fls / nf,
        energy_mj: e_mj,
        energy_4f_mj: e_mj,
    }
}

struct RgbdSuiteReq<'a> {
    profile: &'a CameraProfile,
    opts: &'a ProfileEvalOptions,
    ap: f64,
    base_seed: u64,
    data_dir: &'a Path,
    split: ParetoSplit,
    bound: &'a AfqwBoundBundle<'a>,
    variants: &'a [AfqwVariantSpec],
    has_scene: bool,
    threads: usize,
}

fn run_profile_rgbd_suite(req: &RgbdSuiteReq<'_>) -> Result<AfqwProfileSuiteReport, AfqwEvalError> {
    let dsplit = req.split.dataset_split();
    if dsplit == DatasetSplit::LockedHoldout {
        return Err(AfqwEvalError::HoldoutForbidden);
    }
    let profile = req.profile;
    let ap = req.ap;
    let spec = camera_spec_for_profile(profile);
    let patch_geom = PatchGeometry::default();
    let manifest = DataManifest::load(req.data_dir.join("manifest.json"))
        .map_err(|e| AfqwEvalError::RgbdEval(e.to_string()))?;
    let cal = load_verified_calibration(req.data_dir, &manifest)
        .map_err(|e| AfqwEvalError::RgbdEval(e.to_string()))?;
    let patches = load_split_patches(req.data_dir, &manifest, dsplit, patch_geom, req.threads)
        .map_err(|e| AfqwEvalError::RgbdEval(e.to_string()))?;
    let um_per_step = PlantConfig::from_profile(profile).um_per_pulse;
    let scenes = par_map_indexed(&patches, req.threads, |_, p| {
        PreparedRgbdScene::new_with_um_per_pulse(p, &spec, ap, um_per_step)
    });
    let ycc_scenes: Option<Vec<SmallYccScene>> = if req.has_scene {
        let entries: Vec<_> = manifest.rgbd_in_split(dsplit).collect();
        let bounds = manifest.depth_validity_bounds_m;
        let (lv_w, _) = lv_raw_dims_for_profile(profile);
        let loaded = par_map_indexed(&entries, req.threads, |_, e| {
            SmallYccScene::from_rgbd_entry(req.data_dir, e, bounds, lv_w)
        });
        Some(loaded.into_iter().collect::<Result<Vec<_>, _>>()?)
    } else {
        None
    };
    let exposures: Vec<CalibratedExposure> = DEFAULT_EV_LADDER
        .iter()
        .map(|&ev| {
            let eff = profile.lens.effective_ev(ev, req.opts.nd_engaged);
            cal.exposure_for(&spec, eff, ap, ReadNoiseMode::OpticalBlack)
        })
        .collect();

    let mut setups = Vec::with_capacity(scenes.len() * exposures.len());
    for si in 0..scenes.len() {
        for ei in 0..exposures.len() {
            setups.push((si, ei));
        }
    }
    let init_one = |ti: usize| {
        let (si, ei) = setups[ti];
        let raw_seed = req.base_seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (u64::from(profile.camera_id_u32()) << 17)
            ^ (si as u64).wrapping_mul(0x517C_C1B7_2722_0A95)
            ^ (ei as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        let mut rng = SimRng::from_seed(raw_seed);
        let ml_rng = SimRng::from_seed(raw_seed ^ 0xAF03_5566_2211_9900);
        let (mut plant_cfg, eff_max_sps) = make_plant_cfg(profile, req.opts);
        let (phase_gain, phase_bias_um) = if req.opts.domain_randomization {
            let lash_scale = (profile.actuator().backlash_steps * 0.25).round() as i32;
            if lash_scale > 0 {
                plant_cfg =
                    plant_cfg.with_backlash_drift(rng.int_inclusive(-lash_scale, lash_scale));
            }
            (
                1.0 + rng.uniform(-0.04, 0.04),
                rng.normal(0.0, 0.25 * profile.lens.coc_limit_um),
            )
        } else {
            (1.0, 0.0)
        };
        let max_pos = profile.actuator().pos_max_steps.max(1);
        let init_frac = rng.uniform(0.05, 0.72);
        let init_pos = ((f64::from(max_pos) * init_frac).round() as i32).clamp(0, max_pos);
        let init_dir = if ti.is_multiple_of(2) {
            MotorDir::Far
        } else {
            MotorDir::Near
        };
        let plant = LeadscrewPlant::new(plant_cfg, init_pos, init_dir);
        let src = RgbdSource {
            profile,
            spec: &spec,
            scene: &scenes[si],
            ycc: ycc_scenes.as_ref().map(|ys| &ys[si]),
            exp: &exposures[ei],
            patch_geom: &patch_geom,
            ap,
            phase_gain,
            phase_bias_um,
            gyro: [0.015, -0.010],
            scratch: ReadoutScratch::default(),
        };
        (plant, eff_max_sps, src, rng, ml_rng)
    };

    let compute_ms = (f64::from(profile.compute().fast_phase_budget_us) * 1e-3).clamp(0.15, 1.5);
    let max_pos = profile.actuator().pos_max_steps.max(1);
    let idxs: Vec<usize> = (0..setups.len()).collect();
    let kin_bounds: Vec<(f64, u32)> = par_map_indexed(&idxs, req.threads, |_, &ti| {
        let (mut plant, eff_max_sps, src, _, _) = init_one(ti);
        let tgt = (src.scene.subject_z_um / um_per_step.max(0.1))
            .round()
            .clamp(0.0, f64::from(max_pos)) as i32;
        let r = plant.move_to(tgt, eff_max_sps, false);
        let dt = src.exp.tier.frame_dt_ms();
        (dt + compute_ms + r.elapsed_ms, plant.total_pulses() as u32)
    });

    let mut sat_s1_coords = Vec::new();
    let base_rows = par_map_indexed(&idxs, req.threads, |_, &ti| {
        let (plant, sps, mut src, mut rng, _) = init_one(ti);
        let mut c = BaselineAfController::new();
        run_classical_rgbd_ctrl(req.opts, sps, plant, &mut src, &mut rng, &mut c)
    });
    sat_s1_coords.push(summarize_simple_coord(&base_rows));
    for mode in OperatingMode::ALL {
        let mut mopts = *req.opts;
        mopts.operating_mode = Some(mode);
        let rows = par_map_indexed(&idxs, req.threads, |_, &ti| {
            let (plant, sps, mut src, mut rng, _) = init_one(ti);
            let mut c = HybridAfController::for_mode(profile, mode);
            run_classical_rgbd_ctrl(&mopts, sps, plant, &mut src, &mut rng, &mut c)
        });
        sat_s1_coords.push(summarize_simple_coord(&rows));
    }
    let mut bayes_s1_coords = Vec::with_capacity(PROFILE_ALPHAS.len());
    for &a in &PROFILE_ALPHAS {
        let rows = par_map_indexed(&idxs, req.threads, |_, &ti| {
            let (plant, sps, mut src, mut rng, _) = init_one(ti);
            let mut c = BayesAfController::for_profile_alpha(profile, a)
                .with_ambient_temp_c(req.opts.ambient_temp_c);
            run_classical_rgbd_ctrl(req.opts, sps, plant, &mut src, &mut rng, &mut c)
        });
        let cc = summarize_simple_coord(&rows);
        bayes_s1_coords.push(cc);
        sat_s1_coords.push(cc);
    }

    let audit = ProfKinAudit::new(profile, ap, req.opts);
    run_suite_variants(
        &SuiteBuildCtx {
            suite_id: &format!("rgbd_2d_{}", req.split.slug()),
            frame_source: "real_rgbd_2d_patch_and_small_ycc_128x96",
            n_trials: setups.len(),
            bayes_s1_coords: &bayes_s1_coords,
            sat_s1_coords: &sat_s1_coords,
            variants: req.variants,
            threads: req.threads,
        },
        |ti, var, uses_pre, alpha, rec| {
            let (plant, eff_max_sps, mut src, mut rng, mut ml_rng) = init_one(ti);
            let mut rt = AfqwRuntimeScratch::new(req.bound.max_arena);
            let (ok_lat_ms, ok_steps) = kin_bounds[ti];
            run_bayes_live_episode(
                &EpisodeCfg {
                    profile,
                    opts: req.opts,
                    ap,
                    eff_max_sps,
                    bound: req.bound,
                    variant: var,
                    uses_pre_s1: uses_pre,
                    alpha,
                    audit,
                    ok_lat_ms,
                    ok_steps,
                    record_diag: rec,
                },
                plant,
                &mut src,
                &mut rng,
                &mut ml_rng,
                &mut rt,
            )
        },
    )
}

/// Evaluates the full zero-ML [`ProfileParetoReport`] (bit-identical to
/// [`benchmark_camera_profile_pareto`]) plus attached live pixel-to-pulse
/// `AFQW v1` evaluation (`scenarios_9` and optional real-image `rgbd_2d`).
pub fn benchmark_camera_profile_pareto_with_afqw(
    profile: &CameraProfile,
    trials_per_scenario: usize,
    base_seed: u64,
    opts: &ProfileEvalOptions,
    afqw: &ProfileAfqwOptions<'_>,
) -> Result<ProfileParetoReport, AfqwEvalError> {
    benchmark_camera_profile_pareto_with_afqw_ext(
        profile,
        trials_per_scenario,
        base_seed,
        opts,
        afqw,
        &[],
        false,
    )
}

/// Opt-in zero-ML classical extension arms for `gr-sim profile --pareto` audits
/// (`train`/`val` only; `holdout` fails closed with [`AfqwEvalError::HoldoutForbidden`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct ProfileClassicalExt<'a> {
    pub park_modes: &'a [gr_af_core::PreS1ParkMode],
    pub online_dr_cal: bool,
    pub conj_bracket: bool,
}

/// Like [`benchmark_camera_profile_pareto_with_afqw`], additionally appending
/// opt-in zero-ML `Sat_Pre2` (`PreS1ParkMode`) and/or `Sat_S1_v2` (`OnlineDrCal`)
/// comparison arms (`train`/`val` only; `holdout` is hard-refused).
pub fn benchmark_camera_profile_pareto_with_afqw_ext(
    profile: &CameraProfile,
    trials_per_scenario: usize,
    base_seed: u64,
    opts: &ProfileEvalOptions,
    afqw: &ProfileAfqwOptions<'_>,
    park_modes: &[gr_af_core::PreS1ParkMode],
    online_dr_cal: bool,
) -> Result<ProfileParetoReport, AfqwEvalError> {
    benchmark_camera_profile_pareto_with_afqw_v3(
        profile,
        trials_per_scenario,
        base_seed,
        opts,
        afqw,
        ProfileClassicalExt {
            park_modes,
            online_dr_cal,
            conj_bracket: false,
        },
    )
}

/// Evaluates `gr-sim profile --pareto` with optional `AFQW v1` live arms and
/// opt-in zero-ML `Sat_Pre2` / `Sat_S1_v3` / `Sat_Pre3` ([`ProfileClassicalExt`])
/// arms (`train`/`val` only; `holdout` is hard-refused).
pub fn benchmark_camera_profile_pareto_with_afqw_v3(
    profile: &CameraProfile,
    trials_per_scenario: usize,
    base_seed: u64,
    opts: &ProfileEvalOptions,
    afqw: &ProfileAfqwOptions<'_>,
    ext: ProfileClassicalExt<'_>,
) -> Result<ProfileParetoReport, AfqwEvalError> {
    if afqw.split == ParetoSplit::Holdout {
        return Err(AfqwEvalError::HoldoutForbidden);
    }
    let mut report = benchmark_camera_profile_pareto(profile, trials_per_scenario, base_seed, opts);
    let mut bound = afqw.bundle.bind_for_camera(profile)?;
    // Single-rate `LeadscrewPlant` defines `optical_um() = optical_pulse * nominal_um_per_step()`
    // (infinity at pulse 0), unlike multi-rate `Gr4MultiRatePlant` (`image_plane_um_per_step`
    // relative to `INFINITY_POS_STEPS = -130`).
    bound.geom = crate::afqw_features::CameraFeatureGeom::for_single_rate_plant(profile);
    let mut variants = AfqwVariantSpec::matrix_for(afqw.bundle);
    variants.extend(AfqwVariantSpec::classical_ext(
        ext.park_modes,
        ext.online_dr_cal,
        ext.conj_bracket,
    ));
    variants.extend(AfqwVariantSpec::scene_shrunk_ext(
        afqw.bundle.has_scene(),
        ext.park_modes,
        ext.conj_bracket,
    ));
    let ap = profile
        .lens
        .clamp_f_number(opts.aperture_f.unwrap_or(profile.lens.min_f_number));
    let optics = AnalyticDefocusOptics::default();
    let (_, kin_trials) =
        evaluate_profile_kinematic_oracle(profile, trials_per_scenario, base_seed, opts, &optics);

    // Reconstruct exact zero-ML `bayes_s1` and `sat_s1` coordinate arrays for union HV.
    let mut sat_s1_coords = Vec::with_capacity(1 + OperatingMode::ALL.len() + PROFILE_ALPHAS.len());
    sat_s1_coords.push(card_to_coord(&report.baseline.canonical));
    for mode in OperatingMode::ALL {
        let mut mopts = *opts;
        mopts.operating_mode = Some(mode);
        let mut hc = HybridAfController::for_mode(profile, mode);
        let (sc, _) = evaluate_profile_controller(
            profile,
            trials_per_scenario,
            base_seed,
            &mopts,
            &optics,
            &mut hc,
        );
        sat_s1_coords.push(card_to_coord(&sc));
    }
    let mut bayes_s1_coords = Vec::with_capacity(PROFILE_ALPHAS.len());
    for &a in &PROFILE_ALPHAS {
        let mut bc = BayesAfController::for_profile_alpha(profile, a)
            .with_ambient_temp_c(opts.ambient_temp_c);
        let (sc, _) = evaluate_profile_controller(
            profile,
            trials_per_scenario,
            base_seed,
            opts,
            &optics,
            &mut bc,
        );
        let cc = card_to_coord(&sc);
        bayes_s1_coords.push(cc);
        sat_s1_coords.push(cc);
    }

    let mut pairs = Vec::with_capacity(ProfileScenarioKind::ALL.len() * trials_per_scenario);
    for sc in ProfileScenarioKind::ALL {
        for i in 0..trials_per_scenario {
            pairs.push((sc, base_seed + i as u64));
        }
    }
    let audit = ProfKinAudit::new(profile, ap, opts);
    let threads = afqw.threads.max(1);
    let scenarios_9 = run_suite_variants(
        &SuiteBuildCtx {
            suite_id: "scenarios_9_procedural",
            frame_source: "procedural_2layer_defocused_noisy_pixels",
            n_trials: pairs.len(),
            bayes_s1_coords: &bayes_s1_coords,
            sat_s1_coords: &sat_s1_coords,
            variants: &variants,
            threads,
        },
        |ti, var, uses_pre, alpha, rec| {
            let (sc, seed) = pairs[ti];
            let (plant, eff_max_sps, mut src, mut rng, mut ml_rng) =
                init_proc_trial(profile, sc, seed, opts, ap);
            let mut rt = AfqwRuntimeScratch::new(bound.max_arena);
            let ok = &kin_trials[ti];
            run_bayes_live_episode(
                &EpisodeCfg {
                    profile,
                    opts,
                    ap,
                    eff_max_sps,
                    bound: &bound,
                    variant: var,
                    uses_pre_s1: uses_pre,
                    alpha,
                    audit,
                    ok_lat_ms: ok.latency_ms,
                    ok_steps: ok.total_steps,
                    record_diag: rec,
                },
                plant,
                &mut src,
                &mut rng,
                &mut ml_rng,
                &mut rt,
            )
        },
    )?;

    let rgbd_2d = match afqw.data_dir {
        Some(data_dir) => Some(run_profile_rgbd_suite(&RgbdSuiteReq {
            profile,
            opts,
            ap,
            base_seed,
            data_dir,
            split: afqw.split,
            bound: &bound,
            variants: &variants,
            has_scene: afqw.bundle.has_scene(),
            threads,
        })?),
        None => None,
    };

    report.afqw_live = Some(AfqwProfileLiveReport {
        split: afqw.split.slug().to_owned(),
        holdout_accessed: false,
        h1_disabled_no_pdaf: bound.h1_disabled_no_pdaf,
        billing_model: "a7_strict_64b_full_additive_plus_ceil_vd_slip_and_pre_s1_lead_deduction"
            .to_owned(),
        heads: bound.infos,
        scenarios_9,
        rgbd_2d,
    });
    Ok(report)
}
