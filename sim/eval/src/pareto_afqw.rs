//! Live pixel-to-pulse `AFQW v1` closed-loop evaluation on the Ricoh GR IV
//! (`KB636`) real-image 2D RGB-D multi-rate plant, including `central_63_pdaf`,
//! `outer_37_no_pdaf`, `low_light_ev_le_0`, post-hoc domain-gap diagnostics,
//! and sudden whip-pan / S1 target-jump stress tests.
//!
//! Strictly zero synthetic `(MAE, Out%, ECE)` error-tuple injection and zero
//! access to `z_subj`, `tol.*`, or ground-truth depth inside any feature
//! extractor or controller input. `holdout` is hard-refused.

use gr_af_core::{AfFrameObs, AfqwSceneSignature, FrameAfCommand, SensorModeRequest};
use gr_sim_camera::CalibratedExposure;

use crate::afqw_eval::{
    bill_ml_step, build_variant_report, compute_hv_summary, lv_raw_dims_for_profile, mwh_to_mj,
    sample_roi_luma_u8, summarize_diagnostics, AfqwAlphaPoint, AfqwBoundBundle, AfqwEvalError,
    AfqwFusionPreset, AfqwHeadBundle, AfqwParetoReport, AfqwRuntimeScratch, AfqwSliceReport,
    AfqwTelemetrySummary, AfqwVariantSpec, AfqwWhipPanRow, HvCoord, PredSample, SmallYccScene,
    VariantBuild, PRE_S1_REF_CADENCE_CALLS,
};
use crate::afqw_features::{
    DefocusFrameCausal, SceneCausalInput, SplitPupilFrameCausal, ROI_LUMA_H, ROI_LUMA_W, YCC_LO_H,
    YCC_LO_W,
};

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WhipPanMode {
    None,
    /// Steady preview on a far-depth decoy scene, then sudden `0.70 rad/s`
    /// gyro whip-pan onto the true target scene right at S1.
    GyroWhipPanS1,
    /// Steady preview on a far-depth decoy scene, then sudden tripod-still
    /// subject/scene cut onto the true target scene at S1 (no gyro spike;
    /// exercises `AfqwSceneSignature` invalidation).
    SilentSceneJumpS1,
    /// Continuous `0.49 rad/s` pan throughout pre-S1 preview (must emit 0
    /// pre-S1 neural moves).
    PreS1PanDuringPreview,
}

impl WhipPanMode {
    const STRESS_ALL: [Self; 3] = [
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

#[derive(Debug, Clone)]
struct LiveTrial {
    latency_ms: f64,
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

struct LiveFrameReq {
    mode: SensorModeRequest,
    coadd: u8,
    is_pre: bool,
    t_mid_ms: f64,
    delivery_ms: f64,
    true_blur_um: f64,
    obs_blur_um: f64,
    vel_pps: f64,
    gyro_override: Option<[f64; 2]>,
    want_roi_luma: bool,
}

struct SampledLiveFrame {
    fobs: AfFrameObs,
    true_exp: CalibratedExposure,
    roi_luma: Option<[u8; ROI_LUMA_W * ROI_LUMA_H]>,
}

struct LiveTrialReq<'a> {
    ectx: Rgbd2dEvalCtx<'a>,
    setup: &'a Rgbd2dTrialSetup,
    scene: &'a PreparedRgbdScene,
    ycc: Option<&'a SmallYccScene>,
    pre_scene: &'a PreparedRgbdScene,
    pre_ycc: Option<&'a SmallYccScene>,
    whip: WhipPanMode,
    bound: &'a AfqwBoundBundle<'a>,
    variant: Option<AfqwVariantSpec>,
    alpha: f64,
    kin_bound: (f64, f64),
    record_diag: bool,
}

struct OnS1HeadState {
    h3_done: bool,
    dfd_hist: Vec<(i32, DefocusFrameCausal)>,
    sp_hist: Vec<SplitPupilFrameCausal>,
    need_sig_check: bool,
}

struct OnS1StepCtx<'a> {
    bound: &'a AfqwBoundBundle<'a>,
    variant: AfqwVariantSpec,
    ycc: Option<&'a SmallYccScene>,
    af_ap: f64,
    focus_ext_um: f64,
    fl_def_um: f64,
    /// Post-hoc scorer-only metadata (`None` unless `record_diag` is true).
    diag_truth: Option<(f64, &'a str)>,
}

fn render_sig_and_ycc(
    ycc: &SmallYccScene,
    af_ap: f64,
    focus_ext_um: f64,
    exp: &CalibratedExposure,
    ev: f64,
    ml_rng: &mut SimRng,
    out_ycc: &mut [u8],
) -> Option<AfqwSceneSignature> {
    ycc.render_ycc_128x96(
        &gr_af_core::profiles::RICOH_GR4,
        af_ap,
        focus_ext_um,
        exp,
        ml_rng,
        out_ycc,
    );
    AfqwSceneSignature::from_luma_u8(&out_ycc[..YCC_LO_W * YCC_LO_H], YCC_LO_W, YCC_LO_H, ev)
}

fn push_diag(
    diags: &mut Vec<PredSample>,
    head: &'static str,
    truth: Option<(f64, &str)>,
    focus_ext_um: f64,
    fl_def_um: f64,
    call: &crate::afqw_eval::LiveHeadCall,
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

struct OnS1Mut<'a> {
    ctrl: &'a mut BayesAfController,
    state: &'a mut OnS1HeadState,
    rt: &'a mut AfqwRuntimeScratch,
    ml_rng: &'a mut SimRng,
    tel: &'a mut AfqwTelemetrySummary,
    diags: &'a mut Vec<PredSample>,
}

/// Runs enabled live causal on-S1 `AFQW v1` heads for one delivered frame and
/// returns `(ml_latency_ms, extra_sig_energy_mwh)`.
fn stage_on_s1_heads(
    sctx: &OnS1StepCtx<'_>,
    sf: &SampledLiveFrame,
    m: &mut OnS1Mut<'_>,
) -> Result<(f64, f64), AfqwEvalError> {
    let fobs = &sf.fobs;
    let in_pdaf = fobs.obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
    let panning = fobs.gyro_omega_rad_s() > ZAF_RING_PAN_INVALIDATE_RAD_S;
    let mut step_lat_ms = 0.0;
    let sig_mwh = 0.0;
    let mut ycc_rendered = false;
    let mut cur_sig = None;

    if m.state.need_sig_check {
        m.state.need_sig_check = false;
        if let Some(ycc) = sctx.ycc {
            cur_sig = render_sig_and_ycc(
                ycc,
                sctx.af_ap,
                sctx.focus_ext_um,
                &sf.true_exp,
                fobs.obs.ev,
                m.ml_rng,
                &mut m.rt.ycc_buf,
            );
            ycc_rendered = true;
            if let Some(sig) = cur_sig {
                m.ctrl.stage_afqw_scene_signature(sig);
            }
            m.tel.sig_checks += 1;
            // Fold `sig_lat_ms` directly into `step_lat_ms` so `bill_ml_step`
            // charges both its latency (incl. `.ceil()` VD slip) and its exact
            // `sig_energy_mwh = power_mw * sig_lat_ms / 3.6e6` without double-billing.
            step_lat_ms += sctx.bound.sig_lat_ms;
        }
    }

    if panning {
        // Do not waste inference or inject stale features on a blurred pan frame;
        // reset frame histories so post-pan H1/H2 start cleanly.
        m.state.dfd_hist.clear();
        m.state.sp_hist.clear();
        return Ok((step_lat_ms, sig_mwh));
    }

    if sctx.variant.use_h3_on_s1 && !m.state.h3_done && sctx.bound.scene.is_some() {
        if let Some(ycc) = sctx.ycc {
            if !ycc_rendered {
                cur_sig = render_sig_and_ycc(
                    ycc,
                    sctx.af_ap,
                    sctx.focus_ext_um,
                    &sf.true_exp,
                    fobs.obs.ev,
                    m.ml_rng,
                    &mut m.rt.ycc_buf,
                );
            }
            let inp = SceneCausalInput::from_frame_obs(fobs, &m.rt.ycc_buf, &sctx.bound.geom);
            if let Some(call) = sctx.bound.run_scene(
                &inp,
                in_pdaf,
                fobs.obs.timestamp_ms,
                cur_sig,
                &mut m.rt.arena,
            )? {
                m.state.h3_done = true;
                m.tel.h3_on_s1_calls += 1;
                step_lat_ms += call.latency_ms;
                let _ = m.ctrl.stage_afqw_observation(call.obs);
                push_diag(
                    m.diags,
                    "H3_scene_s1",
                    sctx.diag_truth,
                    sctx.focus_ext_um,
                    sctx.fl_def_um,
                    &call,
                );
            }
        }
    }

    if sctx.variant.use_h2 {
        if let (Some(need), Some(roi)) = (sctx.bound.defocus_len(), sf.roi_luma) {
            let cmd_p = fobs.obs.commanded_pulse;
            let is_new_pos = m.state.dfd_hist.last().is_none_or(|(p, _)| *p != cmd_p);
            if is_new_pos {
                let df = DefocusFrameCausal::from_frame_obs(fobs, roi, &sctx.bound.geom);
                m.state.dfd_hist.push((cmd_p, df));
                if m.state.dfd_hist.len() > need {
                    m.state.dfd_hist.remove(0);
                }
                if m.state.dfd_hist.len() == need {
                    let frames: Vec<DefocusFrameCausal> =
                        m.state.dfd_hist.iter().map(|(_, f)| f.clone()).collect();
                    if let Some(call) = sctx.bound.run_defocus(
                        &frames,
                        in_pdaf,
                        fobs.obs.timestamp_ms,
                        &mut m.rt.arena,
                    )? {
                        m.tel.h2_calls += 1;
                        step_lat_ms += call.latency_ms;
                        let _ = m.ctrl.stage_afqw_observation(call.obs);
                        push_diag(
                            m.diags,
                            "H2_defocus_s1",
                            sctx.diag_truth,
                            sctx.focus_ext_um,
                            sctx.fl_def_um,
                            &call,
                        );
                    }
                }
            }
        }
    }

    if sctx.variant.use_h1 && in_pdaf && sctx.bound.split_pupil.is_some() && fobs.zaf_raw.is_some()
    {
        let cur = SplitPupilFrameCausal::from_frame_obs(fobs, &sctx.bound.geom);
        let p1 = m.state.sp_hist.last().map(|p| cur.make_prev(p));
        let p2 = if m.state.sp_hist.len() >= 2 {
            Some(cur.make_prev(&m.state.sp_hist[m.state.sp_hist.len() - 2]))
        } else {
            None
        };
        if let Some(call) = sctx.bound.run_split_pupil(
            &cur,
            p1.as_ref(),
            p2.as_ref(),
            in_pdaf,
            fobs.obs.timestamp_ms,
            &mut m.rt.arena,
        )? {
            m.tel.h1_calls += 1;
            step_lat_ms += call.latency_ms;
            let _ = m.ctrl.stage_afqw_observation(call.obs);
            push_diag(
                m.diags,
                "H1_split_pupil_s1",
                sctx.diag_truth,
                sctx.focus_ext_um,
                sctx.fl_def_um,
                &call,
            );
        }
        m.state.sp_hist.push(cur);
        if m.state.sp_hist.len() > 2 {
            m.state.sp_hist.remove(0);
        }
    }

    Ok((step_lat_ms, sig_mwh))
}

struct SampleEnv<'a> {
    ectx: Rgbd2dEvalCtx<'a>,
    setup: &'a Rgbd2dTrialSetup,
    tol: Gr4PlantTolerance,
    af_ap: f64,
    use_raw: bool,
    stack_cap: u8,
}

struct SampleBufs<'a> {
    ring: Option<&'a mut ZafWave2dRing>,
    scratch: &'a mut ReadoutScratch,
    noise_buf: &'a mut Vec<f32>,
    rng: &'a mut SimRng,
    ml_rng: &'a mut SimRng,
}

fn sample_live_frame(
    env: &SampleEnv<'_>,
    sc: &PreparedRgbdScene,
    pl: &Gr4MultiRatePlant,
    freq: LiveFrameReq,
    bufs: &mut SampleBufs<'_>,
) -> SampledLiveFrame {
    let Rgbd2dEvalCtx { spec, cal, cfg, .. } = env.ectx;
    let (nom_exp, true_exp) = gr4_mode_exposures(
        cal,
        spec,
        env.setup.ev,
        env.af_ap,
        cfg.noise_mode,
        freq.mode,
        env.tol,
    );
    let rel_pulse = pl.optical_pulse() - gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS;
    let frame = render_gr4_frame_2d(&sc.renderer, rel_pulse, freq.true_blur_um);
    let raw_lr_buf = if env.use_raw && bufs.ring.is_some() {
        render_gr4_pdaf_strips_2d(&sc.renderer, rel_pulse, freq.true_blur_um, pl)
    } else {
        None
    };
    let in_pre_pan = freq.is_pre || freq.t_mid_ms < 0.0;
    let gyro = if let Some(g) = freq.gyro_override {
        g
    } else if in_pre_pan {
        env.setup.pre_s1_gyro
    } else {
        [
            env.setup.post_s1_gyro_rms * bufs.rng.standard_normal(),
            env.setup.post_s1_gyro_rms * bufs.rng.standard_normal(),
        ]
    };
    let exp_ms = f64::from(nom_exp.exposure_us) * 1e-3;
    let age_ms = if freq.is_pre {
        (freq.delivery_ms - freq.t_mid_ms).max(0.5 * exp_ms)
    } else {
        0.5 * exp_ms * f64::from(freq.coadd.max(1))
    };
    let rd_params = Gr4Readout2dParams {
        geom: &cfg.geom,
        nominal_exposure: &nom_exp,
        true_exposure: &true_exp,
        roi_bbox_norm: sc.roi_bbox_norm,
        mode: freq.mode,
        timestamp_ms: freq.delivery_ms,
        coadded_frames: freq.coadd,
        corr_mode: cfg.corr_mode,
        gyro_rad_s: gyro,
        is_pre_s1_cached: freq.is_pre,
        frame_age_ms: age_ms,
        in_motion_blur_um: freq.obs_blur_um,
        lens_velocity_pps: freq.vel_pps,
        pan_parallax_bias_um: if in_pre_pan && freq.gyro_override.is_none() {
            env.setup.pre_s1_pan_bias_um
        } else {
            0.0
        },
        subject_hint: None,
        raw_pdaf_lr: raw_lr_buf
            .as_ref()
            .map(|(l, rr)| (l.as_slice(), rr.as_slice())),
    };
    let fobs = if let Some(rg) = bufs.ring.as_deref_mut() {
        sample_gr4_frame_2d_with_ring(
            &frame,
            pl,
            &rd_params,
            bufs.scratch,
            Some(rg),
            env.stack_cap,
            bufs.rng,
        )
    } else {
        sample_gr4_frame_2d(&frame, pl, &rd_params, bufs.scratch, bufs.rng)
    };
    let roi_luma = freq.want_roi_luma.then(|| {
        sample_roi_luma_u8(
            &frame,
            &cfg.geom,
            &true_exp,
            freq.coadd,
            bufs.noise_buf,
            bufs.ml_rng,
        )
    });
    SampledLiveFrame {
        fobs,
        true_exp,
        roi_luma,
    }
}

fn eval_rgbd_2d_afqw_trial(
    req: &LiveTrialReq<'_>,
    scratch: &mut ReadoutScratch,
    rt: &mut AfqwRuntimeScratch,
) -> Result<(LiveTrial, Vec<PredSample>), AfqwEvalError> {
    let Rgbd2dEvalCtx {
        spec, cfg, realism, ..
    } = req.ectx;
    let setup = req.setup;
    let tol = Gr4PlantTolerance::sample(realism, setup.trial_seed);
    let mut rng = SimRng::from_seed(setup.trial_seed ^ 0x2D68_35AF_BEEF_1234);
    let mut ml_rng = SimRng::from_seed(setup.trial_seed ^ 0xAF01_7722_9911_3344);
    let af_ap = spec.optics.max_aperture_f;
    let fl_def_um = GR4_COC_FALSE_LOCK_UM * cfg.shooting_aperture_f;

    let want_pre = req.variant.is_none_or(|v| v.uses_pre_s1);
    let bcfg = if want_pre {
        BayesAfConfig::with_pre_s1(req.alpha)
    } else {
        BayesAfConfig::s1_only(req.alpha)
    };
    let mut ctrl = BayesAfController::new(&gr_af_core::profiles::RICOH_GR4, bcfg);
    if let Some(v) = req.variant {
        ctrl.set_afqw_fusion(Some(v.fusion_config()));
    }

    let l1 = ctrl.supports_l1_fast_pdaf();
    let uses_pre_motor = ctrl.supports_pre_s1_mode0();
    let stack_cap = ctrl
        .phase_strip_stack_cap()
        .clamp(1, PHASE_WAVE_RING_SLOTS as u8);
    let use_raw = ctrl.uses_phase_raw_strips()
        || req
            .variant
            .is_some_and(|v| v.use_h1 && req.bound.split_pupil.is_some());
    let want_h2 = req
        .variant
        .is_some_and(|v| v.use_h2 && req.bound.defocus.is_some());
    let want_h3_pre = req
        .variant
        .is_some_and(|v| v.use_h3_pre && req.bound.scene.is_some());
    let mut zaf_ring = ZafWave2dRing::with_raw_strips(use_raw);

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

    let env = SampleEnv {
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
        WhipPanMode::GyroWhipPanS1 | WhipPanMode::SilentSceneJumpS1
    );
    let s1_gyro_override = match req.whip {
        WhipPanMode::GyroWhipPanS1 => Some([0.65, 0.25]),
        WhipPanMode::SilentSceneJumpS1 => Some([0.01, 0.01]),
        WhipPanMode::None | WhipPanMode::PreS1PanDuringPreview => None,
    };
    let mut pending_post_pan_gyro = false;

    let mut tel = AfqwTelemetrySummary::default();
    let mut diags = Vec::new();
    let mut pre_s1_compute_mwh = 0.0;
    let mut pre_h3_lat_ms = 0.0;
    let mut pre_h3_unit_mwh = 0.0;
    let mut pre_h3_ran = false;

    let on_s1_cache: Option<SampledLiveFrame> = if stack_cap > 1 && uses_pre_motor {
        let lead_ms = plant.s1_phase_u_ms() + (6.0 * t_lv).min(120.0);
        let svr_slots = u32::from(idle.svr.saturating_add(1).min(8)).max(1);
        let n_stable = 6u32.div_ceil(svr_slots).max(1);
        let mut pre_cmd_opt = None;
        let mut moved_by_h3 = false;
        for back in (0..n_stable).rev() {
            let deliv = lead_ms + f64::from(back) * t_lv;
            let mut sf = sample_live_frame(
                &env,
                req.pre_scene,
                &plant,
                LiveFrameReq {
                    mode: idle,
                    coadd: 1,
                    is_pre: false,
                    t_mid_ms: -(deliv + 0.5 * idle_exp_ms),
                    delivery_ms: -deliv,
                    true_blur_um: 0.0,
                    obs_blur_um: 0.0,
                    vel_pps: 0.0,
                    gyro_override: None,
                    want_roi_luma: false,
                },
                &mut SampleBufs {
                    ring: Some(&mut zaf_ring),
                    scratch,
                    noise_buf: &mut rt.noise_buf,
                    rng: &mut rng,
                    ml_rng: &mut ml_rng,
                },
            );
            sf.fobs.obs.timestamp_ms = -deliv;
            sf.fobs.frame_age_ms = 0.5 * idle_exp_ms;

            if back == 0 && want_h3_pre && !pre_pan_fast {
                if let (Some(ycc), Some(sh)) = (req.pre_ycc, req.bound.scene.as_ref()) {
                    pre_h3_unit_mwh = sh.cost.energy_mwh;
                    if sh.cost.latency_ms <= lead_ms {
                        let focus_ext = plant.optical_extension_um();
                        let sig = render_sig_and_ycc(
                            ycc,
                            af_ap,
                            focus_ext,
                            &sf.true_exp,
                            sf.fobs.obs.ev,
                            &mut ml_rng,
                            &mut rt.ycc_buf,
                        );
                        let in_pdaf = sf.fobs.obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
                        let inp = SceneCausalInput::from_frame_obs(
                            &sf.fobs,
                            &rt.ycc_buf,
                            &req.bound.geom,
                        );
                        if let Some(call) = req.bound.run_scene(
                            &inp,
                            in_pdaf,
                            sf.fobs.obs.timestamp_ms,
                            sig,
                            &mut rt.arena,
                        )? {
                            tel.h3_pre_calls += 1;
                            pre_s1_compute_mwh += call.energy_mwh;
                            pre_h3_lat_ms = call.latency_ms;
                            pre_h3_ran = true;
                            let _ = ctrl.stage_afqw_pre_s1(call.obs);
                            let truth = req.record_diag.then_some((
                                req.pre_scene.subject_z_um,
                                req.pre_scene.dataset.as_str(),
                            ));
                            push_diag(
                                &mut diags,
                                "H3_scene_pre_s1",
                                truth,
                                focus_ext,
                                fl_def_um,
                                &call,
                            );
                        }
                    }
                }
            }
            let moves_before = ctrl.afqw_stats().map_or(0, |s| s.pre_s1_moves);
            pre_cmd_opt = ctrl.observe_pre_s1(&sf.fobs);
            let moves_after = ctrl.afqw_stats().map_or(0, |s| s.pre_s1_moves);
            if pre_cmd_opt.is_some() {
                moved_by_h3 = moves_after > moves_before;
                break;
            }
        }
        let sample_s1_idle = |pl: &Gr4MultiRatePlant,
                              rg: &mut ZafWave2dRing,
                              sc: &mut ReadoutScratch,
                              nb: &mut Vec<f32>,
                              r: &mut SimRng,
                              mr: &mut SimRng| {
            if jump_at_s1 {
                rg.clear();
            }
            let mut sf = sample_live_frame(
                &env,
                req.scene,
                pl,
                LiveFrameReq {
                    mode: idle,
                    coadd: 1,
                    is_pre: true,
                    t_mid_ms: -pl.pre_s1_frame_age_ms(),
                    delivery_ms: -pl.s1_phase_u_ms(),
                    true_blur_um: 0.0,
                    obs_blur_um: 0.0,
                    vel_pps: 0.0,
                    gyro_override: s1_gyro_override,
                    want_roi_luma: want_h2,
                },
                &mut SampleBufs {
                    ring: Some(rg),
                    scratch: sc,
                    noise_buf: nb,
                    rng: r,
                    ml_rng: mr,
                },
            );
            sf.fobs.frame_age_ms = pl.pre_s1_frame_age_ms();
            sf
        };
        if let Some(pre_cmd) = pre_cmd_opt {
            let eff_lead = if moved_by_h3 {
                (lead_ms - pre_h3_lat_ms).max(0.0)
            } else {
                lead_ms
            };
            let mut rem_lead = eff_lead;
            let mut total_moved = 0u32;
            let mut total_elapsed = 0.0f64;
            let mut n_legs = 1u32;
            if let Some(via) = pre_cmd.via_pulse {
                let r1 = plant.apply_pre_s1_move_at(
                    rem_lead,
                    PRE_TRIGGER_DUTY_WINDOW_MS,
                    via,
                    pre_cmd.max_pps,
                );
                total_moved += r1.motor_pulses_moved;
                total_elapsed += r1.elapsed_ms;
                n_legs = 2;
                rem_lead = (rem_lead
                    - (gr_af_core::profiles::ricoh_gr4::MIN_COMPUTE_MS + r1.elapsed_ms))
                    .max(0.0);
            }
            let r2 = plant.apply_pre_s1_move_at(
                rem_lead,
                PRE_TRIGGER_DUTY_WINDOW_MS,
                pre_cmd.target_pulse,
                pre_cmd.max_pps,
            );
            total_moved += r2.motor_pulses_moved;
            total_elapsed += r2.elapsed_ms;
            if total_moved > 0 {
                zaf_ring.clear();
                let rem_before_s1 = eff_lead
                    - (f64::from(n_legs) * gr_af_core::profiles::ricoh_gr4::MIN_COMPUTE_MS
                        + total_elapsed);
                if rem_before_s1 >= t_lv {
                    let raw_completed = (rem_before_s1 / t_lv).floor() as u32;
                    let last_u = (rem_before_s1 - f64::from(raw_completed) * t_lv).max(0.0);
                    let completed_after = raw_completed.clamp(1, 3);
                    let mut latest = None;
                    for back in (0..completed_after).rev() {
                        let slot_u = last_u + f64::from(back) * t_lv;
                        let is_last = back == 0;
                        if jump_at_s1 && is_last {
                            zaf_ring.clear();
                        }
                        let frame_sc = if jump_at_s1 && !is_last {
                            req.pre_scene
                        } else {
                            req.scene
                        };
                        let mut sf = sample_live_frame(
                            &env,
                            frame_sc,
                            &plant,
                            LiveFrameReq {
                                mode: idle,
                                coadd: 1,
                                is_pre: true,
                                t_mid_ms: -(slot_u + 0.5 * idle_exp_ms),
                                delivery_ms: -slot_u,
                                true_blur_um: 0.0,
                                obs_blur_um: 0.0,
                                vel_pps: 0.0,
                                gyro_override: if is_last { s1_gyro_override } else { None },
                                want_roi_luma: is_last && want_h2,
                            },
                            &mut SampleBufs {
                                ring: Some(&mut zaf_ring),
                                scratch,
                                noise_buf: &mut rt.noise_buf,
                                rng: &mut rng,
                                ml_rng: &mut ml_rng,
                            },
                        );
                        sf.fobs.frame_age_ms = slot_u + 0.5 * idle_exp_ms;
                        latest = Some(sf);
                    }
                    latest
                } else {
                    if req.whip == WhipPanMode::GyroWhipPanS1 {
                        pending_post_pan_gyro = true;
                    }
                    None
                }
            } else {
                Some(sample_s1_idle(
                    &plant,
                    &mut zaf_ring,
                    scratch,
                    &mut rt.noise_buf,
                    &mut rng,
                    &mut ml_rng,
                ))
            }
        } else {
            Some(sample_s1_idle(
                &plant,
                &mut zaf_ring,
                scratch,
                &mut rt.noise_buf,
                &mut rng,
                &mut ml_rng,
            ))
        }
    } else {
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
                let mut sf = sample_live_frame(
                    &env,
                    req.scene,
                    &plant,
                    LiveFrameReq {
                        mode: idle,
                        coadd: 1,
                        is_pre: false,
                        t_mid_ms: -(slot_u + 0.5 * idle_exp_ms),
                        delivery_ms: -slot_u,
                        true_blur_um: 0.0,
                        obs_blur_um: 0.0,
                        vel_pps: 0.0,
                        gyro_override: None,
                        want_roi_luma: false,
                    },
                    &mut SampleBufs {
                        ring: Some(&mut zaf_ring),
                        scratch,
                        noise_buf: &mut rt.noise_buf,
                        rng: &mut pre_rng,
                        ml_rng: &mut ml_rng,
                    },
                );
                sf.fobs.frame_age_ms = 0.5 * idle_exp_ms;
                let _ = ctrl.observe_pre_s1(&sf.fobs);
            }
        }
        let mut pre_sf = sample_live_frame(
            &env,
            req.scene,
            &plant,
            LiveFrameReq {
                mode: idle,
                coadd: 1,
                is_pre: true,
                t_mid_ms: -plant.pre_s1_frame_age_ms(),
                delivery_ms: -plant.s1_phase_u_ms(),
                true_blur_um: 0.0,
                obs_blur_um: 0.0,
                vel_pps: 0.0,
                gyro_override: None,
                want_roi_luma: want_h2,
            },
            &mut SampleBufs {
                ring: (stack_cap > 1 || use_raw).then_some(&mut zaf_ring),
                scratch,
                noise_buf: &mut rt.noise_buf,
                rng: &mut rng,
                ml_rng: &mut ml_rng,
            },
        );
        pre_sf.fobs.frame_age_ms = plant.pre_s1_frame_age_ms();
        let mut obs_pre_live = pre_sf.fobs.clone();
        obs_pre_live.is_pre_s1_cached = false;
        let live_age_ms = 0.5 * idle_exp_ms;
        obs_pre_live.frame_age_ms = live_age_ms;
        let u_ms = plant.s1_phase_u_ms();
        if let Some(ref mut zp) = obs_pre_live.zaf_profile {
            zp.effective_age_ms = (zp.effective_age_ms - (u_ms as f32)).max(live_age_ms as f32);
        }
        if let Some(ref mut zr) = obs_pre_live.zaf_raw {
            let sub_q2 = (u_ms * 4.0).round().clamp(0.0, 65_535.0) as u16;
            let min_q2 = (live_age_ms * 4.0).round().clamp(0.0, 65_535.0) as u16;
            zr.effective_age_q2 = zr.effective_age_q2.saturating_sub(sub_q2).max(min_q2);
        }
        let _ = ctrl.observe_pre_s1(&obs_pre_live);
        Some(pre_sf)
    };

    let opt_s1_start = plant.optical_pulse();
    let mut head_state = OnS1HeadState {
        h3_done: false,
        dfd_hist: Vec::with_capacity(3),
        sp_hist: Vec::with_capacity(2),
        need_sig_check: pre_h3_ran,
    };
    let mut ml_compute_ms = 0.0;
    let mut vd_slip_ms = 0.0;
    let mut post_s1_ml_compute_mwh = 0.0;
    let diag_truth = req
        .record_diag
        .then_some((req.scene.subject_z_um, req.scene.dataset.as_str()));

    let (s1_lat, s1_sig_mwh) = if let (Some(v), Some(sf)) = (req.variant, on_s1_cache.as_ref()) {
        stage_on_s1_heads(
            &OnS1StepCtx {
                bound: req.bound,
                variant: v,
                ycc: req.ycc,
                af_ap,
                focus_ext_um: plant.optical_extension_um(),
                fl_def_um,
                diag_truth,
            },
            sf,
            &mut OnS1Mut {
                ctrl: &mut ctrl,
                state: &mut head_state,
                rt,
                ml_rng: &mut ml_rng,
                tel: &mut tel,
                diags: &mut diags,
            },
        )?
    } else {
        (0.0, 0.0)
    };
    let mut cmd = ctrl.on_s1(on_s1_cache.as_ref().map(|s| &s.fobs));
    let bill = |pl: &mut Gr4MultiRatePlant,
                c: &FrameAfCommand,
                lat: f64,
                sig_mwh: f64,
                ml_ms: &mut f64,
                slip_ms: &mut f64,
                ml_mwh: &mut f64| {
        let is_finish = matches!(
            c,
            FrameAfCommand::Finish(_) | FrameAfCommand::MoveAndFinish { .. }
        );
        let (ex, sl, em) = bill_ml_step(
            lat,
            gr_af_core::profiles::ricoh_gr4::MIN_COMPUTE_MS,
            pl.active_mode().period_ms(),
            is_finish,
            req.bound.power_mw,
        );
        pl.time_ms += ex + sl;
        pl.post_s1_mwh += em + sig_mwh;
        *ml_ms += ex;
        *slip_ms += sl;
        *ml_mwh += em + sig_mwh;
    };
    bill(
        &mut plant,
        &cmd,
        s1_lat,
        s1_sig_mwh,
        &mut ml_compute_ms,
        &mut vd_slip_ms,
        &mut post_s1_ml_compute_mwh,
    );

    let mut final_status = AfStatus::Failed;
    for _ in 0..MAX_EPISODE_STEPS {
        let pulses_before = plant.total_pulses;
        let tr = plant.execute(cmd);
        if plant.total_pulses != pulses_before {
            zaf_ring.clear();
        }
        if let Some(st) = tr.finished {
            final_status = st;
            break;
        }
        let active = plant.active_mode();
        let g_ov = if pending_post_pan_gyro {
            pending_post_pan_gyro = false;
            Some([0.65, 0.25])
        } else {
            None
        };
        let sf = sample_live_frame(
            &env,
            req.scene,
            &plant,
            LiveFrameReq {
                mode: active,
                coadd: tr.coadd_frames,
                is_pre: false,
                t_mid_ms: tr.integration_mid_ms,
                delivery_ms: plant.time_ms,
                true_blur_um: tr.in_motion_blur_um,
                obs_blur_um: tr.obs_in_motion_blur_um,
                vel_pps: tr.lens_velocity_pps,
                gyro_override: g_ov,
                want_roi_luma: want_h2,
            },
            &mut SampleBufs {
                ring: (stack_cap > 1 || use_raw).then_some(&mut zaf_ring),
                scratch,
                noise_buf: &mut rt.noise_buf,
                rng: &mut rng,
                ml_rng: &mut ml_rng,
            },
        );
        let (st_lat, st_sig_mwh) = if let Some(v) = req.variant {
            stage_on_s1_heads(
                &OnS1StepCtx {
                    bound: req.bound,
                    variant: v,
                    ycc: req.ycc,
                    af_ap,
                    focus_ext_um: plant.optical_extension_um(),
                    fl_def_um,
                    diag_truth,
                },
                &sf,
                &mut OnS1Mut {
                    ctrl: &mut ctrl,
                    state: &mut head_state,
                    rt,
                    ml_rng: &mut ml_rng,
                    tel: &mut tel,
                    diags: &mut diags,
                },
            )?
        } else {
            (0.0, 0.0)
        };
        cmd = ctrl.step(&sf.fobs);
        bill(
            &mut plant,
            &cmd,
            st_lat,
            st_sig_mwh,
            &mut ml_compute_ms,
            &mut vd_slip_ms,
            &mut post_s1_ml_compute_mwh,
        );
    }

    if let Some(st) = ctrl.afqw_stats() {
        tel.add_stats(&st);
    }
    let err_um = (plant.optical_extension_um() - req.scene.subject_z_um).abs();
    let coc_um = gr4_coc_um(err_um, cfg.shooting_aperture_f);
    let locked = final_status == AfStatus::Locked;
    let hit_crit = locked && coc_um <= GR4_COC_CRIT_UM;
    let false_lock = locked && coc_um > GR4_COC_FALSE_LOCK_UM;
    let duty = plant.pre_s1_duty();
    let duty_clean = if uses_pre_motor {
        duty <= PRE_TRIGGER_MAX_DUTY + 1e-6
    } else {
        plant.extra_pre_s1_mwh == 0.0 && duty == 0.0
    };
    let min_slew_ms = f64::from((plant.optical_pulse() - opt_s1_start).unsigned_abs()) * 1_000.0
        / f64::from(gr_af_core::profiles::ricoh_gr4::MAX_SLEW_SPS);
    let slew_bad = plant.time_ms + 1e-6 < min_slew_ms;
    let lb_ms = if hit_crit {
        req.kin_bound.0
    } else {
        req.kin_bound.1
    };
    let kin_bad = locked && !false_lock && plant.time_ms + 1e-6 < lb_ms;
    let pre_s1_compute_4f_mwh = if want_h3_pre && !pre_pan_fast && pre_h3_unit_mwh > 0.0 {
        pre_s1_compute_mwh.max(f64::from(PRE_S1_REF_CADENCE_CALLS) * pre_h3_unit_mwh)
    } else {
        pre_s1_compute_mwh
    };

    Ok((
        LiveTrial {
            latency_ms: plant.time_ms,
            hit_crit,
            false_lock,
            pre_s1_motor_mwh: plant.extra_pre_s1_mwh,
            pre_s1_compute_mwh,
            pre_s1_compute_4f_mwh,
            post_s1_mwh: plant.post_s1_mwh,
            post_s1_ml_compute_mwh,
            pre_s1_duty_pct: 100.0 * duty,
            ml_compute_ms,
            vd_slip_ms,
            safety_viol: u32::from(!(plant.safety().is_clean() && duty_clean)),
            slew_undercut: u32::from(slew_bad),
            kin_undercut: u32::from(kin_bad),
            tel,
        },
        diags,
    ))
}

fn summarize_live_slice(
    cname: &str,
    alpha: f64,
    trials: &[LiveTrial],
    idxs: &[usize],
) -> (AfqwAlphaPoint, AfqwTelemetrySummary) {
    let n = idxs.len();
    let nf = n.max(1) as f64;
    let mut lats: Vec<f64> = idxs.iter().map(|&i| trials[i].latency_ms).collect();
    lats.sort_by(f64::total_cmp);
    let mut hits = 0usize;
    let mut fls = 0usize;
    let mut pre_mot = 0.0;
    let mut pre_cmp = 0.0;
    let mut pre_cmp_4f = 0.0;
    let mut post = 0.0;
    let mut post_ml = 0.0;
    let mut max_duty = 0.0f64;
    let mut ml_ms = 0.0;
    let mut slip_ms = 0.0;
    let mut saf = 0u32;
    let mut slew = 0u32;
    let mut kin = 0u32;
    let mut tel = AfqwTelemetrySummary::default();
    for &i in idxs {
        let t = &trials[i];
        hits += usize::from(t.hit_crit);
        fls += usize::from(t.false_lock);
        pre_mot += t.pre_s1_motor_mwh;
        pre_cmp += t.pre_s1_compute_mwh;
        pre_cmp_4f += t.pre_s1_compute_4f_mwh;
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
    let m_pre_mot = pre_mot / nf;
    let m_pre_cmp = pre_cmp / nf;
    let m_pre_4f = pre_cmp_4f / nf;
    let m_post = post / nf;
    (
        AfqwAlphaPoint {
            config_name: cname.to_owned(),
            alpha,
            n_trials: n,
            hit_crit_pct: 100.0 * (hits as f64) / nf,
            false_lock_pct: 100.0 * (fls as f64) / nf,
            p50_ms: quantile_sorted(&lats, 0.50),
            p95_ms: quantile_sorted(&lats, 0.95),
            mean_energy_mj: mwh_to_mj(m_pre_mot + m_pre_cmp + m_post),
            mean_energy_4frame_mj: mwh_to_mj(m_pre_mot + m_pre_4f + m_post),
            mean_pre_s1_motor_mwh: m_pre_mot,
            mean_pre_s1_compute_mwh: m_pre_cmp,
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

fn raw_slice_coords(
    sweeps: &BTreeMap<(PlantRealism, &'static str), Vec<Vec<RawTrial>>>,
    realism: PlantRealism,
    ids: &[&str],
    idxs: &[usize],
) -> Vec<HvCoord> {
    let nf = idxs.len().max(1) as f64;
    let mut out = Vec::new();
    for &id in ids {
        let Some(runs) = sweeps.get(&(realism, id)) else {
            continue;
        };
        for trials in runs {
            let mut lats: Vec<f64> = idxs.iter().map(|&i| trials[i].latency_ms).collect();
            lats.sort_by(f64::total_cmp);
            let hits = idxs.iter().filter(|&&i| trials[i].hit_crit).count() as f64;
            let fls = idxs.iter().filter(|&&i| trials[i].false_lock).count() as f64;
            let extra = idxs.iter().map(|&i| trials[i].extra_mwh).sum::<f64>() / nf;
            let post = idxs.iter().map(|&i| trials[i].post_s1_mwh).sum::<f64>() / nf;
            let e_mj = mwh_to_mj(extra + post);
            out.push(HvCoord {
                p50_ms: quantile_sorted(&lats, 0.50),
                p95_ms: quantile_sorted(&lats, 0.95),
                miss_pct: (100.0 - 100.0 * hits / nf).clamp(0.0, 100.0),
                fl_pct: 100.0 * fls / nf,
                energy_mj: e_mj,
                energy_4f_mj: e_mj,
            });
        }
    }
    out
}

fn realism_slug(r: PlantRealism) -> &'static str {
    match r {
        PlantRealism::Nominal => "nominal",
        PlantRealism::DomainRandomized => "domain_randomized",
    }
}

pub(super) struct ParetoAfqwInput<'a> {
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

fn farthest_decoy_indices(scenes: &[PreparedRgbdScene]) -> Vec<usize> {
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

pub(super) fn run_rgbd_2d_afqw(
    inp: &ParetoAfqwInput<'_>,
) -> Result<AfqwParetoReport, AfqwEvalError> {
    if inp.cfg.split == ParetoSplit::Holdout {
        return Err(AfqwEvalError::HoldoutForbidden);
    }
    let bundle = AfqwHeadBundle::load(&inp.cfg.afqw)?;
    let profile = &gr_af_core::profiles::RICOH_GR4;
    let bound = bundle.bind_for_camera(profile)?;
    let variants = AfqwVariantSpec::matrix_for(&bundle);

    let ycc_scenes: Option<Vec<SmallYccScene>> = if bundle.has_scene() {
        let entries: Vec<_> = inp
            .manifest
            .rgbd_in_split(inp.cfg.split.dataset_split())
            .collect();
        let bounds = inp.manifest.depth_validity_bounds_m;
        let (lv_w, _) = lv_raw_dims_for_profile(profile);
        let loaded = par_map_indexed(&entries, inp.cfg.threads, |_, e| {
            SmallYccScene::from_rgbd_entry(&inp.cfg.data_dir, e, bounds, lv_w)
        });
        Some(loaded.into_iter().collect::<Result<Vec<_>, _>>()?)
    } else {
        None
    };

    let all_idx: Vec<usize> = (0..inp.setups.len()).collect();
    let central_idx: Vec<usize> = inp
        .setups
        .iter()
        .enumerate()
        .filter(|(_, s)| s.has_pdaf)
        .map(|(i, _)| i)
        .collect();
    let outer_idx: Vec<usize> = inp
        .setups
        .iter()
        .enumerate()
        .filter(|(_, s)| !s.has_pdaf)
        .map(|(i, _)| i)
        .collect();
    let low_ev_idx: Vec<usize> = inp
        .setups
        .iter()
        .enumerate()
        .filter(|(_, s)| s.ev <= 0.0 + 1e-9)
        .map(|(i, _)| i)
        .collect();
    let slice_defs: [(&str, &[usize]); 4] = [
        ("all", &all_idx),
        ("central_63_pdaf", &central_idx),
        ("outer_37_no_pdaf", &outer_idx),
        ("low_light_ev_le_0", &low_ev_idx),
    ];

    let mut slices = Vec::new();
    let mut diag_samples = Vec::new();
    let mut total_audited = 0usize;
    let mut total_saf = 0u32;
    let mut total_slew = 0u32;
    let mut total_kin = 0u32;

    for realism in [PlantRealism::Nominal, PlantRealism::DomainRandomized] {
        let ectx = Rgbd2dEvalCtx {
            spec: inp.spec,
            cal: inp.cal,
            cfg: inp.cfg,
            realism,
        };
        let mut var_runs: Vec<(AfqwVariantSpec, Vec<Vec<LiveTrial>>)> =
            Vec::with_capacity(variants.len());
        for &v in &variants {
            let kin_ref = if v.uses_pre_s1 {
                &inp.kin_pre[&realism]
            } else {
                &inp.kin_s1[&realism]
            };
            let record_this_var = realism == PlantRealism::DomainRandomized
                && matches!(
                    v.id,
                    "h1_split_pupil_s1"
                        | "h2_defocus_s1"
                        | "h3_scene_s1"
                        | "h3_scene_pre_s1_balanced"
                );
            let mut per_alpha = Vec::with_capacity(inp.op_points.len());
            for (pi, (_, alpha)) in inp.op_points.iter().enumerate() {
                let rec = record_this_var && pi == inp.canonical_idx;
                let res = par_map_indexed(inp.setups, inp.cfg.threads, |ti, st| {
                    let mut scratch = ReadoutScratch::default();
                    let mut rt = AfqwRuntimeScratch::new(bound.max_arena);
                    let sc = &inp.scenes[st.scene_idx];
                    let yc = ycc_scenes.as_ref().map(|ys| &ys[st.scene_idx]);
                    eval_rgbd_2d_afqw_trial(
                        &LiveTrialReq {
                            ectx,
                            setup: st,
                            scene: sc,
                            ycc: yc,
                            pre_scene: sc,
                            pre_ycc: yc,
                            whip: WhipPanMode::None,
                            bound: &bound,
                            variant: Some(v),
                            alpha: *alpha,
                            kin_bound: kin_ref[ti],
                            record_diag: rec,
                        },
                        &mut scratch,
                        &mut rt,
                    )
                });
                let mut trials = Vec::with_capacity(res.len());
                for item in res {
                    let (t, ds) = item?;
                    total_audited += 1;
                    total_saf += t.safety_viol;
                    total_slew += t.slew_undercut;
                    total_kin += t.kin_undercut;
                    trials.push(t);
                    diag_samples.extend(ds);
                }
                per_alpha.push(trials);
            }
            var_runs.push((v, per_alpha));
        }

        for &(sid, idxs) in &slice_defs {
            if idxs.is_empty() {
                continue;
            }
            let b_s1_c = raw_slice_coords(inp.s1_sweeps, realism, &[BAYES_CLASSICAL_S1_ID], idxs);
            let sat_s1_c = raw_slice_coords(inp.s1_sweeps, realism, &SAT_ZERO_ML_S1_IDS, idxs);
            let b_pre_c =
                raw_slice_coords(inp.pre_sweeps, realism, &[BAYES_CLASSICAL_PRE_S1_ID], idxs);
            let sat_pre_c = raw_slice_coords(inp.pre_sweeps, realism, &SAT_ZERO_ML_PRE_IDS, idxs);
            let bayes_s1_hv = compute_hv_summary(&b_s1_c, HV_REF_P95_MS);
            let sat_s1_hv = compute_hv_summary(&sat_s1_c, HV_REF_P95_MS);
            let bayes_pre_s1_hv = compute_hv_summary(&b_pre_c, HV_REF_P95_MS);
            let sat_pre_s1_hv = compute_hv_summary(&sat_pre_c, HV_REF_P95_MS);

            let mut v_reports = Vec::with_capacity(var_runs.len());
            for (v, per_alpha) in &var_runs {
                let mut pts = Vec::with_capacity(inp.op_points.len());
                let mut tel = AfqwTelemetrySummary::default();
                for ((cname, alpha), trials) in inp.op_points.iter().zip(per_alpha.iter()) {
                    let (pt, t) = summarize_live_slice(cname, *alpha, trials, idxs);
                    pts.push(pt);
                    tel.merge(&t);
                }
                let (bhv, shv, sc) = if v.uses_pre_s1 {
                    (&bayes_pre_s1_hv, &sat_pre_s1_hv, sat_pre_c.as_slice())
                } else {
                    (&bayes_s1_hv, &sat_s1_hv, sat_s1_c.as_slice())
                };
                v_reports.push(build_variant_report(VariantBuild {
                    variant_id: v.id.to_owned(),
                    uses_pre_s1: v.uses_pre_s1,
                    preset: v.preset.slug().to_owned(),
                    points: pts,
                    canonical_idx: inp.canonical_idx,
                    bayes_hv: bhv,
                    sat_hv: shv,
                    sat_coords: sc,
                    ref_p95_ms: HV_REF_P95_MS,
                    telemetry: tel,
                }));
            }
            slices.push(AfqwSliceReport {
                realism: realism_slug(realism).to_owned(),
                slice_id: sid.to_owned(),
                n_trials: idxs.len(),
                bayes_s1_hv,
                sat_s1_hv,
                bayes_pre_s1_hv,
                sat_pre_s1_hv,
                variants: v_reports,
            });
        }
    }

    // Sudden whip-pan / S1 target-jump stress test (DR, paired vs zero-ML Bayes Pre-S1).
    let mut whip_pan_dr = Vec::new();
    if bundle.has_scene() && inp.scenes.len() >= 2 {
        let decoys = farthest_decoy_indices(inp.scenes);
        let ectx = Rgbd2dEvalCtx {
            spec: inp.spec,
            cal: inp.cal,
            cfg: inp.cfg,
            realism: PlantRealism::DomainRandomized,
        };
        let mut arms: Vec<(&str, Option<AfqwVariantSpec>)> = vec![("bayes_pre_s1_zero_ml", None)];
        for preset in AfqwFusionPreset::PRE_S1_ALL {
            let id = match preset {
                AfqwFusionPreset::Balanced => "h3_scene_pre_s1_balanced",
                AfqwFusionPreset::EnergySaving => "h3_scene_pre_s1_energy_saving",
                AfqwFusionPreset::Fast => "h3_scene_pre_s1_fast",
                AfqwFusionPreset::NoDeadband => "h3_scene_pre_s1_no_deadband",
            };
            arms.push((
                id,
                Some(AfqwVariantSpec {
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
                }),
            ));
        }
        for mode in WhipPanMode::STRESS_ALL {
            let whip_setups: Vec<Rgbd2dTrialSetup> = inp
                .setups
                .iter()
                .map(|s| {
                    let mut ws = *s;
                    match mode {
                        WhipPanMode::GyroWhipPanS1 | WhipPanMode::SilentSceneJumpS1 => {
                            ws.pre_s1_gyro = [0.01, 0.01];
                            ws.pre_s1_pan_bias_um = 0.0;
                        }
                        WhipPanMode::PreS1PanDuringPreview => {
                            ws.pre_s1_gyro = [0.45, 0.20];
                        }
                        WhipPanMode::None => {}
                    }
                    ws
                })
                .collect();
            let whip_kin: Vec<(f64, f64)> =
                par_map_indexed(&whip_setups, inp.cfg.threads, |_, st| {
                    eval_rgbd_2d_kinematic_oracle(
                        st,
                        &inp.scenes[st.scene_idx],
                        &inp.mtf_scenes[st.scene_idx],
                        ectx,
                        true,
                    )
                    .1
                });
            for &(vid, var_opt) in &arms {
                let mut pts = Vec::with_capacity(inp.op_points.len());
                let mut tel = AfqwTelemetrySummary::default();
                for (cname, alpha) in inp.op_points {
                    let res = par_map_indexed(&whip_setups, inp.cfg.threads, |ti, st| {
                        let mut scratch = ReadoutScratch::default();
                        let mut rt = AfqwRuntimeScratch::new(bound.max_arena);
                        let sc = &inp.scenes[st.scene_idx];
                        let yc = ycc_scenes.as_ref().map(|ys| &ys[st.scene_idx]);
                        let pre_i = if mode == WhipPanMode::PreS1PanDuringPreview {
                            st.scene_idx
                        } else {
                            decoys[st.scene_idx]
                        };
                        let pre_sc = &inp.scenes[pre_i];
                        let pre_yc = ycc_scenes.as_ref().map(|ys| &ys[pre_i]);
                        eval_rgbd_2d_afqw_trial(
                            &LiveTrialReq {
                                ectx,
                                setup: st,
                                scene: sc,
                                ycc: yc,
                                pre_scene: pre_sc,
                                pre_ycc: pre_yc,
                                whip: mode,
                                bound: &bound,
                                variant: var_opt,
                                alpha: *alpha,
                                kin_bound: whip_kin[ti],
                                record_diag: false,
                            },
                            &mut scratch,
                            &mut rt,
                        )
                    });
                    let mut trials = Vec::with_capacity(res.len());
                    for item in res {
                        let (t, _) = item?;
                        total_audited += 1;
                        total_saf += t.safety_viol;
                        total_slew += t.slew_undercut;
                        total_kin += t.kin_undercut;
                        trials.push(t);
                    }
                    let (pt, t) = summarize_live_slice(cname, *alpha, &trials, &all_idx);
                    pts.push(pt);
                    tel.merge(&t);
                }
                let coords: Vec<_> = pts.iter().map(AfqwAlphaPoint::hv_coord).collect();
                let hv = compute_hv_summary(&coords, HV_REF_P95_MS);
                let canon = &pts[inp.canonical_idx.min(pts.len().saturating_sub(1))];
                let max_fl = pts.iter().map(|p| p.false_lock_pct).fold(0.0f64, f64::max);
                let mean_fl =
                    pts.iter().map(|p| p.false_lock_pct).sum::<f64>() / (pts.len().max(1) as f64);
                whip_pan_dr.push(AfqwWhipPanRow {
                    mode: mode.slug().to_owned(),
                    variant_id: vid.to_owned(),
                    n_trials: all_idx.len(),
                    canonical_hit_crit_pct: canon.hit_crit_pct,
                    canonical_false_lock_pct: canon.false_lock_pct,
                    canonical_p50_ms: canon.p50_ms,
                    canonical_p95_ms: canon.p95_ms,
                    canonical_energy_mj: canon.mean_energy_mj,
                    max_false_lock_pct_across_alphas: max_fl,
                    mean_false_lock_pct_across_alphas: mean_fl,
                    hv_2d_p50: hv.hv_2d_p50,
                    hv_2d_p50_fl_le_5: hv.hv_2d_p50_fl_le_5,
                    hv_3d_qle: hv.hv_3d_qle,
                    pre_s1_moves: tel.pre_s1_moves,
                    pre_s1_flushes: tel.pre_s1_flushes,
                    safety_violations: pts.iter().map(|p| p.safety_violations).sum(),
                    slew_undercuts: pts.iter().map(|p| p.slew_undercuts).sum(),
                    kinematic_undercuts: pts.iter().map(|p| p.kinematic_undercuts).sum(),
                });
            }
        }
    }

    Ok(AfqwParetoReport {
        split: inp.cfg.split.slug().to_owned(),
        holdout_accessed: false,
        billing_model: "a7_strict_64b_full_additive_plus_ceil_vd_slip_and_pre_s1_lead_deduction"
            .to_owned(),
        heads: bound.infos,
        slices,
        diagnostics_dr: summarize_diagnostics(&diag_samples),
        whip_pan_dr,
        total_trials_audited: total_audited,
        total_safety_violations: total_saf,
        total_slew_undercuts: total_slew,
        total_kinematic_undercuts: total_kin,
    })
}
