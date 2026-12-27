//! Camera-agnostic `BayesAfController` state, backlash-aware optical-plane pose tracking,
//! dual-band/multi-zone through-focus CDAF & EIG probing, SPRT decision gates, and generic
//! [`AfController`] implementation across all [`CameraProfile`] classes.

use super::*;
use crate::types::RoiPriority;

/// Smooth Gaussian 3×3 spot-tap kernel for [`RoiPriority::SpotTap`] (center = `1.0`, cardinals =
/// `0.36`, corners = `0.08`), keeping the tapped center dominant over corner foreground intrusions.
const SPOT_TAP_CENTRALITY: [f64; MAX_ZONE_TILES] =
    [0.08, 0.36, 0.08, 0.36, 1.00, 0.36, 0.08, 0.36, 0.08];

/// Normalizes `pkr` across `[0, 1]` correlation uniqueness and `[1, 4]` peak-ratio conventions.
#[inline]
pub(super) fn normalize_pkr(pkr: f64) -> f64 {
    if !pkr.is_finite() || pkr <= 0.0 {
        0.0
    } else if pkr > 1.0 {
        ((pkr - 1.0) / 1.75).clamp(0.0, 1.0)
    } else {
        pkr.clamp(0.0, 1.0)
    }
}

/// Extracted multi-zone phase measurement summary (`#![no_std]`, zero ground truth).
#[derive(Debug, Clone, Copy)]
pub(super) struct PhaseExtract {
    pub(super) valid: bool,
    /// Primary (foreground-aware when enabled) relative defocus `z* - z_lens` (`µm`).
    pub(super) defocus_um: f64,
    /// Calibrated 1-sigma measurement noise (`µm`, before slope/backlash tolerance).
    pub(super) sigma_um: f64,
    /// Optional competing depth-layer or harmonic-alias defocus `z_2 - z_lens` (`µm`).
    pub(super) alt_defocus_um: Option<f64>,
    /// 1-sigma uncertainty of `alt_defocus_um` (`µm`).
    pub(super) alt_sigma_um: f64,
    /// Foreground/primary layer mixture weight in `[0.50, 0.98]`.
    pub(super) primary_weight: f64,
    /// Effective signal SNR (above Barankin cliff when `>= 2.4`).
    pub(super) snr: f64,
    /// Secondary correlation peak ratio in `[0, 1]` (high on periodic grids/blinds).
    pub(super) sec_peak_ratio: f64,
    /// Clipped/saturated sample fraction in `[0, 1]`.
    pub(super) sat_fraction: f64,
    /// True when two well-separated spatial depth layers were observed across zones.
    pub(super) bimodal_fg_bg: bool,
    /// True when a foreground candidate is weak/ambiguous relative to a stronger far background.
    pub(super) ambiguous_layer: bool,
    /// True when periodic harmonic aliasing is active (`sec_peak_ratio >= 0.68`).
    pub(super) periodic_alias: bool,
    /// Maximum observable defocus reach of the phase correlation window (`µm`).
    pub(super) window_reach_um: f64,
}

impl PhaseExtract {
    pub(super) const NONE: Self = Self {
        valid: false,
        defocus_um: 0.0,
        sigma_um: 999.0,
        alt_defocus_um: None,
        alt_sigma_um: 999.0,
        primary_weight: 1.0,
        snr: 0.0,
        sec_peak_ratio: 0.0,
        sat_fraction: 0.0,
        bimodal_fg_bg: false,
        ambiguous_layer: false,
        periodic_alias: false,
        window_reach_um: 0.0,
    };
}

/// Depth-layer clustering entry for multi-zone foreground-aware disambiguation.
#[derive(Debug, Clone, Copy)]
pub(super) struct ZoneMeas {
    pub(super) dz_um: f64,
    pub(super) sigma_um: f64,
    pub(super) weight: f64,
    pub(super) centrality: f64,
    pub(super) snr: f64,
    pub(super) pkr: f64,
    pub(super) zone_idx: u8,
}

impl ZoneMeas {
    pub(super) const ZERO: Self = Self {
        dz_um: 0.0,
        sigma_um: 999.0,
        weight: 0.0,
        centrality: 0.0,
        snr: 0.0,
        pkr: 0.0,
        zone_idx: 0,
    };
}

/// Constant-velocity 1D target extension tracker (`α-β` / scalar Kalman velocity filter).
#[derive(Debug, Clone, Copy)]
pub(super) struct VelocityTracker {
    pub(super) count: u8,
    pub(super) last_t_ms: f64,
    pub(super) last_z_um: f64,
    pub(super) last_sigma_um: f64,
    pub(super) vel_um_per_ms: f64,
    pub(super) vel_sigma_um_per_ms: f64,
}

impl VelocityTracker {
    pub(super) const NEW: Self = Self {
        count: 0,
        last_t_ms: 0.0,
        last_z_um: 0.0,
        last_sigma_um: 999.0,
        vel_um_per_ms: 0.0,
        vel_sigma_um_per_ms: 0.0,
    };

    pub(super) fn observe(&mut self, t_ms: f64, z_um: f64, sigma_um: f64, max_vel: f64) {
        if !t_ms.is_finite() || !z_um.is_finite() || sigma_um > 85.0 {
            return;
        }
        if self.count == 0 {
            self.count = 1;
            self.last_t_ms = t_ms;
            self.last_z_um = z_um;
            self.last_sigma_um = sigma_um;
            self.vel_um_per_ms = 0.0;
            self.vel_sigma_um_per_ms = 0.25;
            return;
        }
        let dt = t_ms - self.last_t_ms;
        if !(6.0..=320.0).contains(&dt) {
            if dt > 320.0 {
                self.last_t_ms = t_ms;
                self.last_z_um = z_um;
                self.last_sigma_um = sigma_um;
                self.vel_um_per_ms *= 0.3;
            }
            return;
        }
        let dz = z_um - self.last_z_um;
        let v_raw = dz / dt;
        let v_meas_sd = (sigma_um.hypot(self.last_sigma_um) / dt).max(0.04);
        // Innovation gate: reject depth-layer switches or harmonic jumps (`|v_raw| > max_vel` or huge jump).
        if v_raw.abs() > max_vel * 1.45 {
            self.last_t_ms = t_ms;
            self.last_z_um = z_um;
            self.last_sigma_um = sigma_um;
            self.vel_um_per_ms *= 0.25;
            return;
        }
        // Bayesian shrinkage toward stationary prior `v ~ N(0, sigma_prior^2)` so static noisy
        // scenes never hallucinate velocity lead while genuine approaching walkers (> 2.2 sigma) lock on!
        let snr_v = v_raw.abs() / v_meas_sd;
        if self.count == 1 {
            let prior_sd = 0.38;
            let p2 = prior_sd * prior_sd;
            let m2 = v_meas_sd * v_meas_sd;
            let shrink = if snr_v >= 2.0 {
                p2 / (p2 + m2)
            } else {
                0.25 * p2 / (p2 + m2)
            };
            self.vel_um_per_ms = (shrink * v_raw).clamp(-max_vel, max_vel);
            self.vel_sigma_um_per_ms = (p2 * m2 / (p2 + m2)).sqrt().min(max_vel);
        } else {
            let pred_var = self.vel_sigma_um_per_ms.powi(2) + (0.0025 * dt).powi(2);
            let m2 = v_meas_sd * v_meas_sd;
            let innov = (v_raw - self.vel_um_per_ms).abs() / (pred_var + m2).sqrt().max(1e-6);
            if innov <= 3.6 {
                let k = pred_var / (pred_var + m2);
                self.vel_um_per_ms = (self.vel_um_per_ms + k * (v_raw - self.vel_um_per_ms))
                    .clamp(-max_vel, max_vel);
                self.vel_sigma_um_per_ms = ((1.0 - k) * pred_var).sqrt().max(0.03);
            } else {
                self.vel_um_per_ms *= 0.4;
                self.vel_sigma_um_per_ms = 0.35;
            }
        }
        self.count = self.count.saturating_add(1);
        self.last_t_ms = t_ms;
        self.last_z_um = z_um;
        self.last_sigma_um = sigma_um;
    }

    #[inline]
    pub(super) fn confident_vel(&self) -> f64 {
        if self.count < 2 {
            return 0.0;
        }
        let z = self.vel_um_per_ms.abs() / self.vel_sigma_um_per_ms.max(0.04);
        if z < 1.55 {
            0.0
        } else {
            let gate = ((z - 1.35) / 1.5).clamp(0.0, 1.0);
            self.vel_um_per_ms * gate
        }
    }
}

/// Active CDAF/DfD search phase machine (zero scattered booleans).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SearchPhase {
    /// Phase-driven or initial multimodal acquisition.
    Acquire,
    /// Backlash-free unidirectional flyby sweep covering high-probability contrast intervals.
    FlybySweep { dir: MotorDir, reversed_once: bool },
    /// Fine 3-point local peak bracket around a confirmed contrast maximum.
    PeakRefine { center_um: i32, stage: u8 },
    /// Post-slew verification read checking residual phase/contrast error before green-box lock.
    VerifySlew,
}

use super::PreS1Ledger;

/// Camera-agnostic `#![no_std]` zero-ML Bayesian autofocus controller.
///
/// Consumes [`CameraProfile`] directly for all optical, sensor, phase-detect, actuator, backlash,
/// temperature-derating, IMU, and CoC parameters. Holds zero heap allocations and zero learned
/// weights.
#[derive(Debug, Clone)]
pub struct BayesAfController {
    pub(super) cfg: BayesAfConfig,
    pub(super) profile: CameraProfile,
    pub(super) posterior: BayesPosterior1D,
    pub(super) cdaf_hist: [CdafRecord; MAX_CDAF_HISTORY],
    pub(super) cdaf_len: usize,
    pub(super) ref_luma: f64,
    /// Open-loop nominal optical pulse tracked through Krasnosel'skii-Pokrovskii backlash play.
    pub(super) opt_nom_pulse: i32,
    pub(super) last_cmd_pulse: i32,
    pub(super) last_dir: MotorDir,
    /// `+1` definitely seated on `Near` flank (`0` backlash error), `-1` seated on `Far` flank
    /// (`0` relative error for continued `Far` moves), `0` inside/uncertain deadband.
    pub(super) seated_flank: i8,
    /// Whether the lens pose has been initialized from the first frame.
    pub(super) pose_init: bool,
    pub(super) inf_pulse: i32,
    pub(super) um_per_step: f64,
    pub(super) af_aperture_f: f64,
    pub(super) shooting_aperture_f: f64,
    /// Critical sharpness half-DoF radius (`µm`).
    pub(super) r_crit_um: f64,
    /// Standard DoF half-radius (`µm`).
    pub(super) r_std_um: f64,
    /// Catastrophic false-lock half-radius (`µm`).
    pub(super) r_fl_um: f64,
    /// Shutter release lag (`ms`) for `AfController` motion lead projection.
    pub(super) shutter_lag_ms: f64,
    pub(super) l1_fast_pdaf: bool,
    pub(super) phase: SearchPhase,
    pub(super) vel: VelocityTracker,
    pub(super) pre_s1: PreS1Ledger,
    /// Online Bayesian-shrunk phase slope estimate (`1.0` prior).
    pub(super) gain_est: f64,
    /// Previous same-flank high-SNR phase sample `(opt_z_um, dz_meas_um, sigma_um)` for verification.
    pub(super) prev_phase: Option<(f64, f64, f64, i8)>,
    /// Number of post-S1 steps executed.
    pub(super) step_idx: u16,
    /// Elapsed post-S1 time (`ms`).
    pub(super) last_post_t_ms: f64,
    /// Count of valid post-S1 phase observations.
    pub(super) phase_hits: u8,
    /// Count of consecutive phase-empty frames (triggers fast switch to pure DfD/CDAF).
    pub(super) phase_misses: u8,
    /// Count of slews executed.
    pub(super) slew_count: u8,
    /// Count of stationary coadd waits executed (bounds low-light stalling).
    pub(super) wait_count: u8,
    /// True if unresolved multi-zone foreground/background ambiguity persists.
    pub(super) fg_bg_unresolved: bool,
    /// Strongest detected near-foreground layer extension (`µm`) and confidence `[0, 1]`.
    pub(super) fg_candidate: Option<(f64, f64)>,
    /// True if pre-S1 phase correlation displayed periodic secondary-peak ambiguity.
    pub(super) periodic_seen: bool,
    /// Active CDAF sweep peak value & location along current unidirectional sweep.
    pub(super) sweep_peak_sig: f64,
    pub(super) sweep_peak_sd: f64,
    pub(super) sweep_peak_z_um: f64,
    pub(super) sweep_min_sig: f64,
    pub(super) sweep_decline_cnt: u8,
    /// Tracks whether the ROI had zero in-box PDAF zones (`PhaseDetectSpec::None` or outer-37%).
    pub(super) roi_no_pdaf: bool,
    /// True when the ROI lies inside hardware PDAF geometry in normal mode at `EV >= 3.5` (so zero
    /// phase hits + 4 flat CDAF poses indicates blank wall/sky rather than outer-37% or low light).
    pub(super) bright_in_pdaf_cov: bool,
    /// Macro mode flag.
    pub(super) macro_mode: bool,
    /// True once online 2-frame same-flank Bayesian slope update tightened `gain_est`.
    pub(super) gain_adapted: bool,
    /// Count of low-light `SM=9` `SVR` exposure doublings performed during acquisition.
    pub(super) svr_shifts: u8,
    /// Count of disjoint out-of-window phase-capture hops performed during acquisition.
    pub(super) oow_hops: u8,
    /// Initial optical extension `z_0` at S1 (`µm`), anchoring scan & CDAF harmonic veto.
    pub(super) start_z_um: f64,
    /// Vetoed periodic-harmonic pose (`µm`) refuted by post-slew contrast drop.
    pub(super) vetoed_z_um: Option<f64>,
    /// Alternate correlation harmonic extension (`µm`) for instant 1-step periodic recovery.
    pub(super) alt_harmonic_z_um: Option<f64>,
    /// Multi-zone depth-layer conflict posterior mass `[0, 0.5]` across `> r_fl` depth splits.
    pub(super) layer_conflict: f64,
    /// Continuous sub-grid conjugate Gaussian mean (`µm`) preventing grid-bin aliasing on cameras
    /// with tight pixel-critical CoC (`r_crit < dz_grid`, e.g. 40 MP f/2 & 50 mm f/1.4).
    pub(super) sub_mean_um: f64,
    /// Continuous sub-grid conjugate Gaussian precision (`µm^-2`; `0.0` before first phase update).
    pub(super) sub_prec: f64,
    /// Region-of-interest depth-layer priority (`AutoArea` default = byte-identical foreground
    /// promotion; `SpotTap` = center-weighted tapped plane without peripheral foreground hijack).
    pub(super) roi_priority: RoiPriority,
    /// Optional, fail-closed `AFQW v1` neural fusion state (`None` = exact zero-ML `d5b03e0`).
    pub(super) afqw: Option<super::afqw::AfqwFusionState>,
    /// Optional zero-ML optics-derived pre-S1 resting park (`None` = bit-exact `b18c852`).
    pub(super) park: Option<super::park::PreS1ParkState>,
    /// Optional 2-step observable phase-gain/backlash updater (`None` = bit-exact `b18c852`).
    pub(super) dr_cal: Option<super::park::OnlineDrCal>,
    /// Optional conjugate bracket-refine + non-double-counted `SP`/`DfD`/`CDAF`/`Scene`
    /// channels + pan-flushed `K <= 8` dark-stack window (`None` = bit-exact `d947453`).
    pub(super) conj: Option<alloc::boxed::Box<super::conj::ConjRuntime>>,
}

impl BayesAfController {
    /// Creates a new zero-ML [`BayesAfController`] for `profile` and `cfg`.
    pub fn new(profile: &CameraProfile, cfg: BayesAfConfig) -> Self {
        let mut s = Self {
            cfg,
            profile: *profile,
            posterior: BayesPosterior1D::new(0.0, profile.lens.normal_stroke_um().max(100.0)),
            cdaf_hist: [CdafRecord::ZERO; MAX_CDAF_HISTORY],
            cdaf_len: 0,
            ref_luma: 0.0,
            opt_nom_pulse: profile.actuator().home_pos_steps,
            last_cmd_pulse: profile.actuator().home_pos_steps,
            last_dir: MotorDir::Near,
            seated_flank: 1,
            pose_init: false,
            inf_pulse: profile.actuator().infinity_pos_steps,
            um_per_step: profile.nominal_um_per_step().max(0.1),
            af_aperture_f: profile.lens.min_f_number,
            shooting_aperture_f: profile.lens.min_f_number,
            r_crit_um: profile.lens.critical_half_dof_um(profile.lens.min_f_number),
            r_std_um: profile
                .lens
                .half_dof_um(profile.lens.min_f_number, profile.lens.coc_standard_um),
            r_fl_um: 1.5 * profile.lens.critical_half_dof_um(profile.lens.min_f_number),
            shutter_lag_ms: 0.0,
            l1_fast_pdaf: false,
            phase: SearchPhase::Acquire,
            vel: VelocityTracker::NEW,
            pre_s1: PreS1Ledger::NEW,
            gain_est: 1.0,
            prev_phase: None,
            step_idx: 0,
            last_post_t_ms: 0.0,
            phase_hits: 0,
            phase_misses: 0,
            slew_count: 0,
            wait_count: 0,
            fg_bg_unresolved: false,
            fg_candidate: None,
            periodic_seen: false,
            sweep_peak_sig: f64::NEG_INFINITY,
            sweep_peak_sd: 1.0,
            sweep_peak_z_um: 0.0,
            sweep_min_sig: f64::INFINITY,
            sweep_decline_cnt: 0,
            roi_no_pdaf: !profile.phase_detect().is_present(),
            bright_in_pdaf_cov: false,
            macro_mode: false,
            gain_adapted: false,
            svr_shifts: 0,
            oow_hops: 0,
            start_z_um: 0.0,
            vetoed_z_um: None,
            alt_harmonic_z_um: None,
            layer_conflict: 0.0,
            sub_mean_um: 0.0,
            sub_prec: 0.0,
            roi_priority: RoiPriority::AutoArea,
            afqw: None,
            park: None,
            dr_cal: None,
            conj: None,
        };
        s.init_for_context(&ControllerContext::new(profile), false);
        s
    }

    /// Creates a canonical S1-only controller for `profile` at Pareto parameter `alpha ∈ [0, 1]`.
    pub fn for_profile_alpha(profile: &CameraProfile, alpha: f64) -> Self {
        Self::new(profile, BayesAfConfig::s1_only(alpha))
    }

    /// Creates a controller configured for a standard [`OperatingMode`] (`LowPower` enforces zero
    /// pre-S1 actuation).
    pub fn for_mode(profile: &CameraProfile, mode: OperatingMode) -> Self {
        Self::new(
            profile,
            BayesAfConfig::from_knob(OperatingKnob::from_mode(mode)),
        )
    }

    /// Sets ambient temperature (`°C`) for cold-temperature velocity derating.
    pub fn with_ambient_temp_c(mut self, temp_c: f64) -> Self {
        self.cfg.ambient_temp_c = temp_c.is_finite().then_some(temp_c);
        self
    }

    /// Configures multi-zone ROI depth-layer priority ([`RoiPriority::AutoArea`] default vs.
    /// [`RoiPriority::SpotTap`] user-tap center priority; preserved across `reset`).
    #[inline]
    #[must_use]
    pub const fn with_roi_priority(mut self, priority: RoiPriority) -> Self {
        self.roi_priority = priority;
        self
    }

    /// Updates multi-zone ROI depth-layer priority in place (preserved across `reset`).
    #[inline]
    pub fn set_roi_priority(&mut self, priority: RoiPriority) {
        self.roi_priority = priority;
    }

    /// Returns the active multi-zone [`RoiPriority`].
    #[inline]
    #[must_use]
    pub const fn roi_priority(&self) -> RoiPriority {
        self.roi_priority
    }

    #[inline]
    pub(super) const fn auto_foreground_enabled(&self) -> bool {
        self.cfg.levers.multizone_foreground && matches!(self.roi_priority, RoiPriority::AutoArea)
    }

    /// Returns `true` under [`RoiPriority::SpotTap`] when a pooled CDAF crest is driven by sharp
    /// peripheral outer-ring tiles (`ti != 4`, corners or cardinals) while the unclipped center
    /// tile `4` stays hollow (e.g. foreground branch/edge intruding into a background tap).
    #[inline]
    fn is_hollow_spot_peripheral_peak(&self, pk: &CdafRecord) -> bool {
        if !matches!(self.roi_priority, RoiPriority::SpotTap)
            || !pk.has_tiles
            || pk.tile_clip[4] >= 0.05
        {
            return false;
        }
        let c4 = f64::from(pk.tile_sig_hi[4]).max(0.0);
        let sd4 = f64::from(pk.tile_sd_hi[4]).max(1e-12);
        let mut periph_max = 0.0_f64;
        for ti in 0..MAX_ZONE_TILES {
            if ti != 4 && pk.tile_clip[ti] < 0.05 {
                periph_max = periph_max.max(f64::from(pk.tile_sig_hi[ti]).max(0.0));
            }
        }
        periph_max > 8.0 * sd4 && c4 < 0.22 * periph_max
    }

    /// Read-only access to the controller's active configuration.
    #[inline]
    pub const fn config(&self) -> &BayesAfConfig {
        &self.cfg
    }

    /// Read-only access to the current 1D optical-extension posterior.
    #[inline]
    pub const fn posterior(&self) -> &BayesPosterior1D {
        &self.posterior
    }

    /// Summarizes the current 1D focus posterior against the active aperture's CoC bounds.
    pub fn posterior_summary(&self) -> PosteriorSummary {
        let cdaf_w = if self.phase_hits == 0 {
            1.0
        } else if self.periodic_seen {
            0.30
        } else {
            0.0
        };
        self.posterior
            .summarize_weighted(self.r_crit_um, self.r_std_um, self.r_fl_um, cdaf_w)
    }

    pub(super) fn init_for_context(&mut self, ctx: &ControllerContext, frame_coc_scale: bool) {
        self.profile = ctx.profile;
        if let Some(knob) = ctx.operating_knob {
            // Preserve caller's `cfg.pre_s1_tracking` across a `LowPower -> Normal` transition;
            // `cfg.pre_s1_enabled()` enforces `pre_s1_tracking && !low_power` everywhere.
            self.cfg.low_power = knob.low_power;
            self.cfg.alpha = knob.quality_weight.clamp(0.0, 1.0);
        }
        let act = self.profile.actuator();
        // Multi-rate `FrameAfController` measures flange extension from `act.infinity_pos_steps`;
        // generic single-rate `AfController` maps `[0, pos_max_steps]` with `nominal_um_per_step()`.
        self.inf_pulse = if frame_coc_scale {
            act.infinity_pos_steps
        } else {
            0
        };
        self.um_per_step = if ctx.um_per_pulse.is_finite() && ctx.um_per_pulse > 0.05 {
            ctx.um_per_pulse
        } else {
            self.profile.nominal_um_per_step().max(0.1)
        };
        self.shooting_aperture_f = self.profile.lens.clamp_f_number(ctx.aperture_f);
        self.af_aperture_f = self.profile.lens.min_f_number;
        self.macro_mode = ctx.macro_mode;
        if frame_coc_scale {
            // Standard multi-rate frame Pareto contract: critical = 0.6 * coc_std (11.4 µm on APS-C
            // 19 µm DoF), standard = coc_std (19 µm), catastrophic false lock = (30/19) * coc_std.
            let coc_std = self.profile.lens.coc_standard_um.max(4.0);
            let coc_crit = (0.6 * coc_std).max(self.profile.lens.coc_limit_um);
            let coc_fl = (30.0 / 19.0) * coc_std;
            self.r_crit_um = self
                .profile
                .lens
                .half_dof_um(self.shooting_aperture_f, coc_crit);
            self.r_std_um = self
                .profile
                .lens
                .half_dof_um(self.shooting_aperture_f, coc_std);
            self.r_fl_um = self
                .profile
                .lens
                .half_dof_um(self.shooting_aperture_f, coc_fl);
            self.shutter_lag_ms = 0.0;
        } else {
            let coc_crit = self.profile.lens.coc_limit_um.max(2.0);
            let coc_std = self.profile.lens.coc_standard_um.max(coc_crit);
            let coc_fl = 1.5 * coc_crit;
            self.r_crit_um = self
                .profile
                .lens
                .half_dof_um(self.shooting_aperture_f, coc_crit);
            self.r_std_um = self
                .profile
                .lens
                .half_dof_um(self.shooting_aperture_f, coc_std);
            self.r_fl_um = self
                .profile
                .lens
                .half_dof_um(self.shooting_aperture_f, coc_fl);
            self.shutter_lag_ms = ctx.shutter_lag_ms.clamp(0.0, 120.0);
        }

        let max_ext = f64::from((act.pos_max_steps - self.inf_pulse).max(4)) * self.um_per_step;
        let stroke = max_ext.max(50.0);
        self.posterior.reset(0.0, stroke);
        self.cdaf_len = 0;
        self.ref_luma = 0.0;
        self.pose_init = false;
        self.opt_nom_pulse = act.home_pos_steps;
        self.last_cmd_pulse = act.home_pos_steps;
        self.last_dir = MotorDir::Near;
        self.seated_flank = 1;
        self.phase = SearchPhase::Acquire;
        self.vel = VelocityTracker::NEW;
        self.pre_s1 = PreS1Ledger::NEW;
        self.gain_est = 1.0;
        self.prev_phase = None;
        self.step_idx = 0;
        self.last_post_t_ms = 0.0;
        self.phase_hits = 0;
        self.phase_misses = 0;
        self.slew_count = 0;
        self.wait_count = 0;
        self.fg_bg_unresolved = false;
        self.fg_candidate = None;
        self.periodic_seen = false;
        self.sweep_peak_sig = f64::NEG_INFINITY;
        self.sweep_peak_sd = 1.0;
        self.sweep_peak_z_um = 0.0;
        self.sweep_min_sig = f64::INFINITY;
        self.sweep_decline_cnt = 0;
        self.roi_no_pdaf = !self.profile.phase_detect().is_present();
        self.bright_in_pdaf_cov = false;
        self.gain_adapted = false;
        self.svr_shifts = 0;
        self.oow_hops = 0;
        self.start_z_um = 0.0;
        self.vetoed_z_um = None;
        self.alt_harmonic_z_um = None;
        self.layer_conflict = 0.0;
        self.sub_mean_um = 0.0;
        self.sub_prec = 0.0;
        if let Some(ref mut st) = self.afqw {
            st.reset_episode();
        }
        if let Some(ref mut st) = self.park {
            st.reset_episode();
        }
        if self.dr_cal.is_some() {
            let ln = self.lash_nom();
            let lm = self.lash_margin();
            let ups = self.um_per_step;
            if let Some(ref mut dc) = self.dr_cal {
                dc.reset(ln, lm, ups);
            }
        }
        if self.conj.is_some() {
            self.reset_conj_runtime();
        }
    }

    /// Thin-lens normal vs macro active CDAF/window-hop scan ceiling (`µm`): `f^2 / (d_min - f)`
    /// across any focal length (`15 mm..50 mm+`), expanding dynamically to full actuator stroke
    /// whenever high-band contrast is rising near the soft boundary.
    #[inline]
    pub(super) fn active_scan_max_um(&self) -> f64 {
        let z_max = self.posterior.z_max_um();
        let d_soft: f64 = if self.macro_mode { 0.165 } else { 0.285 };
        let d_eff = d_soft.max(self.profile.lens.macro_min_focus_distance_m());
        let z_lens_env = self.profile.lens.extension_um(d_eff);
        let z_start_pad = self.start_z_um + (3.2 * self.r_fl_um).max(200.0);
        z_lens_env.max(z_start_pad).min(z_max)
    }

    /// Computes robust empirical CDAF high-band noise `esd` across `self.cdaf_hist` by combining
    /// reported per-frame `sd_hi` with off-peak first-difference variance `sqrt(mean(Δy^2 / 2))`,
    /// eliminating false locks under natural-image texture dispersion, flicker, and read-noise DR.
    pub(super) fn empirical_cdaf_sd(&self, order: &[usize], best_pos: usize, base_sd: f64) -> f64 {
        let mut esd = base_sd.max(1e-12);
        if order.len() < 4 || !self.cfg.levers.lorentz_dfd_cdaf {
            return esd;
        }
        let mut wsq = 0.0f64;
        let mut wn = 0u32;
        for p in 1..order.len() {
            if p + 2 <= best_pos || p >= best_pos + 3 {
                let r1 = &self.cdaf_hist[order[p]];
                let r0 = &self.cdaf_hist[order[p - 1]];
                // Only include reasonably spaced off-peak pairs (`<= 2.6 * w_hi`).
                if (r1.z_um - r0.z_um).abs() <= 2.6 * r1.w_hi_um.max(30.0) {
                    let d = r1.sig_hi - r0.sig_hi;
                    wsq += 0.5 * d * d;
                    wn += 1;
                }
            }
        }
        if wn >= 2 {
            esd = esd.max((wsq / f64::from(wn)).sqrt());
        }
        esd
    }

    #[inline]
    pub(super) fn lash_nom(&self) -> i32 {
        super::actuator_lash_nom(self.profile.actuator())
    }

    /// Safe backlash-clearing margin covering `±40%` unit-to-unit backlash tolerance (`0` on VCM).
    #[inline]
    pub(super) fn lash_margin(&self) -> i32 {
        super::actuator_lash_margin(self.profile.actuator())
    }

    #[inline]
    pub(crate) fn kp_pose(&self) -> super::KpActuatorPose {
        super::KpActuatorPose {
            opt_nom_pulse: self.opt_nom_pulse,
            last_cmd_pulse: self.last_cmd_pulse,
            last_dir: self.last_dir,
            seated_flank: self.seated_flank,
            pose_init: self.pose_init,
            inf_pulse: self.inf_pulse,
            um_per_step: self.um_per_step,
        }
    }

    #[inline]
    pub(crate) const fn calibrated_pose_geometry(&self) -> (i32, f64) {
        (self.inf_pulse, self.um_per_step)
    }

    #[inline]
    pub(crate) const fn current_seated_flank(&self) -> i8 {
        self.seated_flank
    }

    #[inline]
    pub(crate) const fn current_phase_gain(&self) -> f64 {
        self.gain_est
    }

    #[inline]
    pub(crate) const fn active_shooting_aperture(&self) -> f64 {
        self.shooting_aperture_f
    }

    #[inline]
    pub(crate) const fn crit_dof_and_step_um(&self) -> (f64, f64) {
        (self.r_crit_um, self.um_per_step)
    }

    #[inline]
    pub(crate) fn posterior_domain_um(&self) -> (f64, f64) {
        (self.posterior.z_min_um(), self.posterior.z_max_um())
    }

    #[inline]
    pub(crate) const fn active_profile(&self) -> CameraProfile {
        self.profile
    }

    pub(crate) fn flush_belief_preserving_pose(&mut self) {
        let (z_lo, z_hi) = self.posterior_domain_um();
        self.posterior.reset(z_lo, z_hi);
        self.cdaf_len = 0;
        self.phase_hits = 0;
        self.phase_misses = 0;
        self.prev_phase = None;
        self.sub_mean_um = 0.0;
        self.sub_prec = 0.0;
    }

    #[inline]
    fn dr_lash_delta(&self) -> f64 {
        self.dr_cal
            .as_ref()
            .map_or(0.0, super::park::OnlineDrCal::lash_delta_steps)
    }

    /// Uncertainty (`µm`, 1-sigma) in absolute open-loop optical pose from unverified backlash.
    #[inline]
    pub(super) fn pose_lash_sigma_um(&self) -> f64 {
        let l = self.lash_nom();
        if l == 0 || self.seated_flank > 0 {
            0.0
        } else if let Some(ref dc) = self.dr_cal {
            if self.seated_flank < 0 {
                dc.lash_sigma_steps() * self.um_per_step
            } else {
                0.26 * f64::from(l) * self.um_per_step
            }
        } else {
            self.kp_pose().pose_lash_sigma_um(self.profile.actuator())
        }
    }

    /// Maximum legal slew rate (`sps`) respecting cold-temperature actuator derating.
    #[inline]
    pub(crate) fn max_slew_sps(&self) -> u16 {
        super::KpActuatorPose::max_slew_sps(self.profile.actuator(), self.cfg.ambient_temp_c)
    }

    /// Legal contrast-scan rate (`sps`).
    #[inline]
    pub(super) fn scan_sps(&self) -> u16 {
        let max_s = self.max_slew_sps();
        if self.cfg.levers.eig_flyby_schedule {
            max_s
        } else {
            self.profile.actuator().scan_velocity_sps.clamp(1, max_s)
        }
    }

    /// Synchronizes open-loop Krasnosel'skii-Pokrovskii play state with observed `(cmd, dir)`.
    pub(crate) fn sync_pose(&mut self, commanded_pulse: i32, motor_dir: MotorDir) {
        let was_init = self.pose_init;
        let mut kp = self.kp_pose();
        kp.sync(self.profile.actuator(), commanded_pulse, motor_dir);
        self.opt_nom_pulse = kp.opt_nom_pulse;
        self.last_cmd_pulse = kp.last_cmd_pulse;
        self.last_dir = kp.last_dir;
        self.seated_flank = kp.seated_flank;
        self.pose_init = kp.pose_init;
        if !was_init {
            self.start_z_um = self.opt_z_um();
        }
    }

    #[inline]
    pub(crate) fn opt_z_um(&self) -> f64 {
        self.kp_pose().opt_z_um(self.dr_lash_delta())
    }

    #[inline]
    pub(crate) fn clamp_cmd_pulse(&self, p: i32) -> i32 {
        super::KpActuatorPose::clamp_pos(self.profile.actuator(), p)
    }

    /// Predicts the nominal optical landing pulse after executing `(via, target_pulse)` under the
    /// exact same Krasnosel'skii-Pokrovskii play operator as [`Self::sync_pose`] (handling both
    /// 2-leg `MoveVia`, unseated `pk_flank == 0`, near-`pos_min_steps` single-leg `Far` fallbacks,
    /// and 1-step VCM hysteresis).
    #[inline]
    pub(crate) fn predict_landing_opt_pulse(&self, via: Option<i32>, target_pulse: i32) -> i32 {
        self.kp_pose()
            .predict_landing_opt_pulse(self.profile.actuator(), via, target_pulse)
    }

    /// Converts a target optical extension `z_um` into a clamped optical pulse in
    /// `[inf_pulse, pos_max_steps]`.
    #[inline]
    pub(super) fn z_to_opt_pulse(&self, z_um: f64) -> i32 {
        self.kp_pose().z_to_opt_pulse(self.profile.actuator(), z_um)
    }

    /// Plans a motor command `(via_pulse, target_pulse)` to place the optical plane at `target_z_um`.
    pub(crate) fn plan_move_to_z(&self, target_z_um: f64, seat_near: bool) -> (Option<i32>, i32) {
        self.kp_pose().plan_move_to_z(
            self.profile.actuator(),
            target_z_um,
            seat_near,
            self.dr_lash_delta(),
        )
    }

    /// Plans an exact flank-preserving move to `target_z_um` on the same seated flank
    /// (`want_flank > 0` = Near, `want_flank < 0` = Far) on which `target_z_um` was measured,
    /// cancelling arbitrary unknown per-unit backlash `L_true ∈ [0, lash + margin]` to `0.0 µm`
    /// identically (and emitting zero `via` reversals on near-zero-lash VCM `lash == 0`).
    pub(super) fn plan_move_on_flank(
        &self,
        target_z_um: f64,
        want_flank: i8,
    ) -> (Option<i32>, i32) {
        let act = self.profile.actuator();
        let lash = self.lash_nom();
        if lash == 0 || want_flank == 0 {
            return self.plan_move_to_z(target_z_um, false);
        }
        let seat_p = lash + self.lash_margin();
        let cur_z = self.opt_z_um();
        let dz_p = ((target_z_um - cur_z) / self.um_per_step).round() as i32;
        if want_flank > 0 {
            let tgt = if self.seated_flank > 0 {
                self.clamp_cmd_pulse(self.last_cmd_pulse + dz_p)
            } else {
                self.clamp_cmd_pulse(self.z_to_opt_pulse(target_z_um))
            };
            if self.seated_flank > 0 && tgt >= self.last_cmd_pulse {
                return (None, tgt);
            }
            if self.seated_flank < 0 && tgt - self.last_cmd_pulse >= seat_p {
                return (None, tgt);
            }
            let via = (tgt - seat_p).max(act.pos_min_steps);
            if tgt - via >= (lash + 2).min(seat_p) && via != self.last_cmd_pulse {
                return (Some(via), tgt);
            }
            return self.plan_move_to_z(target_z_um, true);
        }
        // `want_flank < 0`: preserve Far flank (`cmd = opt_nom - lash`).
        let tgt = if self.seated_flank < 0 {
            self.clamp_cmd_pulse(self.last_cmd_pulse + dz_p)
        } else {
            self.clamp_cmd_pulse(self.z_to_opt_pulse(target_z_um) - lash)
        };
        if self.seated_flank < 0 && tgt <= self.last_cmd_pulse {
            return (None, tgt);
        }
        if self.seated_flank > 0 && self.last_cmd_pulse - tgt >= seat_p {
            return (None, tgt);
        }
        let via = (tgt + seat_p).min(act.pos_max_steps);
        if via - tgt >= (lash + 2).min(seat_p) && via != self.last_cmd_pulse {
            return (Some(via), tgt);
        }
        self.plan_move_to_z(target_z_um, false)
    }

    /// Computes calibrated Pareto stopping/abort thresholds from continuous `alpha ∈ [0, 1]`.
    ///
    /// Returns `(p_crit_req, p_fl_max, min_llr_lock, max_budget_ms, allow_direct_commit)`.
    pub(super) fn decision_thresholds(&self) -> (f64, f64, f64, f64, bool) {
        let a = self.cfg.alpha.clamp(0.0, 1.0);
        if !self.cfg.levers.calibrated_sprt {
            // Uncalibrated fixed stopping baseline (ablates AC 1c cleanly).
            let p_req = 0.25 + 0.45 * a;
            return (p_req, 0.22, 1.2, 420.0, a <= 0.35);
        }
        // Smooth, strictly monotone calibration spanning the full speed/quality/energy frontier:
        // - alpha = 0.00..0.15: ultra-fast 1-shot lock (`p50 ~ 35 ms`, minimum energy & reversals)
        // - alpha = 0.35..0.60: optimal knee (1-shot when certain, 2-shot damped verify when needed)
        // - alpha = 0.75..0.90: strict high-accuracy (`hit_crit` ceiling, `FL <= 1..2%`)
        // - alpha = 0.95..1.00: certified green-box (`FL < 1%`, honest amber fallback on split/noise)
        let p_crit_req = 0.16 + 0.73 * a.powf(0.82);
        let mut p_fl_max = 0.42 * (0.0025_f64 / 0.42).powf(a.powf(0.90));
        if let Some(g) = self.afqw.as_ref().and_then(|s| s.guard) {
            p_fl_max = (p_fl_max * g.fl_guard_scale.clamp(0.05, 4.0)).clamp(1e-4, 0.95);
        }
        let min_llr_lock = 1.05 + 3.95 * a.powf(1.15);
        let base_budget = if self.cfg.low_power {
            110.0 + 280.0 * a
        } else {
            95.0 + 585.0 * a.powf(1.10)
        };
        // Allow direct 1-shot lock whenever predicted post-move uncertainty strictly meets both
        // `p_crit_req` and `p_fl_max` (at high alpha only ultra-close, backlash-free poses pass;
        // at alpha >= 0.88 always demand at least 1 closed-loop verify frame).
        let allow_direct = a < 0.88;
        (
            p_crit_req,
            p_fl_max,
            min_llr_lock,
            base_budget,
            allow_direct,
        )
    }

    /// Ingests dual-band (plus optional directional H/V and 3x3 tiled) CDAF observation into the
    /// through-focus contrast history and updates `posterior.log_cdaf`.
    pub(super) fn ingest_cdaf(
        &mut self,
        cdaf: &CdafSample,
        z_lens_um: f64,
        in_motion_blur_um: f64,
        gyro_smear_px: f64,
        coadd: u8,
        use_lorentz_width: bool,
    ) {
        if !cdaf.fv_hi.is_finite() || !cdaf.fv_lo.is_finite() {
            return;
        }
        // Exact quadratic gradient-energy exposure & flicker invariance: `fv - nf = E[(ΔI)^2]`
        // scales as `luma^2` across sensor readout modes (`60..400 Hz`), `SVR` exposure shifts,
        // and mains flicker. Always subtract `nf` BEFORE scaling so flat white noise stays strictly
        // zero-mean (`E[(fv - nf) * luma_sq] == 0`) with matched variance `sd^2 * luma_sq^2`.
        let luma = if cdaf.luma.is_finite() && cdaf.luma > 2.5e-4 {
            cdaf.luma
        } else {
            0.0
        };
        if self.ref_luma <= 0.0 && luma > 0.0 {
            self.ref_luma = luma;
        }
        // Exposure-invariance rescaling (`fv_sig ∝ luma^2`) strictly when AE changed brightness
        // across an ISO-ceiling readout/SVR switch (`>= 1.4x` luma jump, e.g. `SM=9 SVR=3 -> CAF`);
        // smaller defocus-induced ROI boundary luma drift is left untouched across all apertures.
        let luma_sq = if self.cfg.levers.lorentz_dfd_cdaf && self.ref_luma > 0.0 && luma > 0.0 {
            let ratio = (self.ref_luma / luma).clamp(0.125, 8.0);
            if !(0.71..=1.40).contains(&ratio) {
                ratio * ratio
            } else {
                1.0
            }
        } else {
            1.0
        };

        let nf_hi = cdaf.noise_floor_est.max(1e-12);
        let (
            mut sig_hi,
            mut sd_hi,
            mut sig_lo,
            mut sd_lo,
            has_tiles,
            tile_sig_hi,
            tile_sd_hi,
            tile_clip,
        ) = if let Some(det) = &cdaf.detail {
            let nf_lo = det.noise_floor_lo_est.max(1e-12);
            let mut t_sig = [0.0f32; MAX_ZONE_TILES];
            let mut t_sd = [1.0f32; MAX_ZONE_TILES];
            let mut t_clip = [0.0f32; MAX_ZONE_TILES];
            let mut clean_hi = 0.0f64;
            let mut clean_lo = 0.0f64;
            let mut clean_nf = 0.0f64;
            let mut clean_w = 0.0f64;
            let mut clipped_cnt = 0usize;
            let spot_tap = matches!(self.roi_priority, RoiPriority::SpotTap);
            let spot_lo_ratio = (nf_lo / nf_hi.max(1e-12)).clamp(0.25, 4.0);
            let (mut spot_hi, mut spot_lo, mut spot_nf, mut spot_w, mut spot_w2) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for ti in 0..MAX_ZONE_TILES {
                let cf = det.tile_clipped_frac[ti].clamp(0.0, 1.0);
                t_clip[ti] = cf as f32;
                let tnf = det.tile_noise_floor[ti].max(1e-12);
                let tex_raw = det.tile_fv_hi[ti] - tnf;
                let tsd_raw = ((2.0 * tnf * tnf + 4.0 * tex_raw.max(0.0) * tnf) / 140.0)
                    .sqrt()
                    .max(1e-12);
                t_sig[ti] = (tex_raw * luma_sq) as f32;
                t_sd[ti] = (tsd_raw * luma_sq).max(1e-12) as f32;
                if spot_tap {
                    // Constant 9-tile smooth Gaussian tap domain (zero mid-sweep discontinuity if
                    // a single tile crosses `SPECULAR_TILE_CLIP_GATE` while `clipped_fraction < 0.42`).
                    let sw = SPOT_TAP_CENTRALITY[ti];
                    spot_hi += sw * (det.tile_fv_hi[ti] - tnf);
                    spot_lo += sw * (det.tile_fv_lo[ti] - tnf * spot_lo_ratio);
                    spot_nf += sw * tnf;
                    spot_w += sw;
                    spot_w2 += sw * sw;
                }
                if cf >= SPECULAR_TILE_CLIP_GATE {
                    clipped_cnt += 1;
                } else {
                    let tile_c = if spot_tap {
                        SPOT_TAP_CENTRALITY[ti]
                    } else {
                        ZONE_CENTRALITY[ti]
                    };
                    let w = tile_c * (1.0 - 1.5 * cf).clamp(0.2, 1.0);
                    let tnf_lo = if spot_tap { tnf * spot_lo_ratio } else { tnf };
                    clean_hi += w * (det.tile_fv_hi[ti] - tnf);
                    clean_lo += w * (det.tile_fv_lo[ti] - tnf_lo);
                    clean_nf += w * tnf;
                    clean_w += w;
                }
            }

            // Keep a constant full-ROI spatial integration domain across `z` so sharpening a single
            // bright tile past `SPECULAR_TILE_CLIP_GATE` (or crossing an H/V SNR threshold) never
            // introduces a mid-sweep step discontinuity; drop saturated tiles only on genuinely
            // blown-out frames (`clipped_fraction >= 0.42`). Under `RoiPriority::SpotTap`, use the
            // constant 9-tile center-weighted sum below `0.42` clip (leaving `AutoArea` untouched).
            if self.cfg.levers.lorentz_dfd_cdaf
                && clipped_cnt > 0
                && det.clipped_fraction >= 0.42
                && clean_w > 1.2
            {
                let sh = (clean_hi / clean_w) * luma_sq;
                let sl = (clean_lo / clean_w) * luma_sq;
                let cnf = (clean_nf / clean_w).max(1e-12);
                let scale = (9.0 / ((9 - clipped_cnt).max(1) as f64)).sqrt();
                let sdh = (det.noise_sd_hi_est.max(0.02 * cnf) * scale * luma_sq).max(1e-12);
                let sdl = (det.noise_sd_lo_est.max(0.03 * cnf) * scale * luma_sq).max(1e-12);
                (sh, sdh, sl, sdl, true, t_sig, t_sd, t_clip)
            } else if self.cfg.levers.lorentz_dfd_cdaf && spot_tap && spot_w > 1.2 {
                let sh = (spot_hi / spot_w) * luma_sq;
                let sl = (spot_lo / spot_w) * luma_sq;
                let cnf = (spot_nf / spot_w).max(1e-12);
                let scale = (9.0 * spot_w2 / (spot_w * spot_w)).sqrt();
                let sdh = (det.noise_sd_hi_est.max(0.02 * cnf) * scale * luma_sq).max(1e-12);
                let sdl = (det.noise_sd_lo_est.max(0.03 * cnf) * scale * luma_sq).max(1e-12);
                (sh, sdh, sl, sdl, true, t_sig, t_sd, t_clip)
            } else if self.cfg.levers.lorentz_dfd_cdaf {
                let sdh0 = det.noise_sd_hi_est.max(1e-12);
                let sdl0 = det.noise_sd_lo_est.max(1e-12);
                (
                    (0.5 * (det.fv_hi_h + det.fv_hi_v) - nf_hi) * luma_sq,
                    sdh0 * luma_sq,
                    (0.5 * (det.fv_lo_h + det.fv_lo_v) - nf_lo) * luma_sq,
                    sdl0 * luma_sq,
                    true,
                    t_sig,
                    t_sd,
                    t_clip,
                )
            } else {
                (
                    cdaf.fv_hi - nf_hi,
                    det.noise_sd_hi_est.max(1e-12),
                    cdaf.fv_lo - nf_lo,
                    det.noise_sd_lo_est.max(1e-12),
                    false,
                    t_sig,
                    t_sd,
                    t_clip,
                )
            }
        } else {
            let k_sqrt = f64::from(coadd.clamp(1, 8)).sqrt();
            let sh_raw = cdaf.fv_hi - nf_hi;
            let sl_raw = cdaf.fv_lo - nf_hi;
            let sdh = ((0.09 * nf_hi + 0.025 * sh_raw.max(0.0)) / k_sqrt * luma_sq).max(1e-12);
            let sdl = ((0.08 * nf_hi + 0.025 * sl_raw.max(0.0)) / k_sqrt * luma_sq).max(1e-12);
            (
                sh_raw * luma_sq,
                sdh,
                sl_raw * luma_sq,
                sdl,
                false,
                [0.0; MAX_ZONE_TILES],
                [1.0; MAX_ZONE_TILES],
                [0.0; MAX_ZONE_TILES],
            )
        };

        // Inflate uncertainty gently for DR read-noise variation (`0.8..1.4x`), motion blur & flicker.
        let dr_inflate = 1.25 + 0.12 * gyro_smear_px.min(6.0);
        sd_hi = (sd_hi * dr_inflate).hypot(0.018 * sig_hi.abs()).max(1e-12);
        sd_lo = (sd_lo * dr_inflate).hypot(0.020 * sig_lo.abs()).max(1e-12);
        // Clamp slightly negative noise-subtracted excursions gently.
        sig_hi = sig_hi.max(-2.5 * sd_hi);
        sig_lo = sig_lo.max(-2.5 * sd_lo);

        let ap_scale = (self.af_aperture_f / 2.8).clamp(0.25, 8.0);
        let base_hi = if use_lorentz_width {
            50.0 * ap_scale
        } else {
            NOMINAL_CDAF_SIGMA_HI_UM * ap_scale
        };
        let w_hi_um = base_hi.hypot(0.45 * in_motion_blur_um.max(0.0)).max(12.0);
        let w_lo_um = if use_lorentz_width {
            (2.7 * w_hi_um).max(40.0)
        } else {
            (NOMINAL_CDAF_SIGMA_LO_UM * ap_scale)
                .hypot(0.45 * in_motion_blur_um.max(0.0))
                .max(35.0)
        };

        let rec = CdafRecord {
            z_um: z_lens_um,
            sig_hi,
            sd_hi,
            sig_lo,
            sd_lo,
            w_hi_um,
            w_lo_um,
            flank: self.seated_flank,
            has_tiles,
            tile_sig_hi,
            tile_sd_hi,
            tile_clip,
        };

        // Merge with an existing record if taken at nearly identical pose on same flank (`< 2.5 µm`).
        for i in 0..self.cdaf_len {
            let prev = &mut self.cdaf_hist[i];
            if prev.flank == rec.flank && (prev.z_um - rec.z_um).abs() < 2.5 {
                let w0 = 1.0 / (prev.sd_hi * prev.sd_hi).max(1e-24);
                let w1 = 1.0 / (rec.sd_hi * rec.sd_hi).max(1e-24);
                prev.sig_hi = (w0 * prev.sig_hi + w1 * rec.sig_hi) / (w0 + w1);
                prev.sd_hi = (1.0 / (w0 + w1)).sqrt();
                let wl0 = 1.0 / (prev.sd_lo * prev.sd_lo).max(1e-24);
                let wl1 = 1.0 / (rec.sd_lo * rec.sd_lo).max(1e-24);
                prev.sig_lo = (wl0 * prev.sig_lo + wl1 * rec.sig_lo) / (wl0 + wl1);
                prev.sd_lo = (1.0 / (wl0 + wl1)).sqrt();
                if rec.has_tiles {
                    for ti in 0..MAX_ZONE_TILES {
                        let tw0 = 1.0 / f64::from(prev.tile_sd_hi[ti]).powi(2).max(1e-24);
                        let tw1 = 1.0 / f64::from(rec.tile_sd_hi[ti]).powi(2).max(1e-24);
                        prev.tile_sig_hi[ti] = ((tw0 * f64::from(prev.tile_sig_hi[ti])
                            + tw1 * f64::from(rec.tile_sig_hi[ti]))
                            / (tw0 + tw1)) as f32;
                        prev.tile_sd_hi[ti] = (1.0 / (tw0 + tw1)).sqrt().max(1e-12) as f32;
                    }
                }
                self.posterior.recompute_cdaf_likelihood(
                    &self.cdaf_hist[..self.cdaf_len],
                    self.cfg.levers.lorentz_dfd_cdaf,
                );
                return;
            }
        }

        if self.cdaf_len < MAX_CDAF_HISTORY {
            self.cdaf_hist[self.cdaf_len] = rec;
            self.cdaf_len += 1;
        } else {
            // Drop oldest sample to preserve bounded `#![no_std]` memory.
            let mut k = 1usize;
            while k < MAX_CDAF_HISTORY {
                self.cdaf_hist[k - 1] = self.cdaf_hist[k];
                k += 1;
            }
            self.cdaf_hist[MAX_CDAF_HISTORY - 1] = rec;
        }

        // Update running sweep peak/valley statistics.
        if sig_hi > self.sweep_peak_sig {
            self.sweep_peak_sig = sig_hi;
            self.sweep_peak_sd = sd_hi;
            self.sweep_peak_z_um = z_lens_um;
            self.sweep_decline_cnt = 0;
        } else if self.sweep_peak_sig - sig_hi > 1.8 * sd_hi.hypot(self.sweep_peak_sd) {
            self.sweep_decline_cnt = self.sweep_decline_cnt.saturating_add(1);
        }
        if sig_hi < self.sweep_min_sig {
            self.sweep_min_sig = sig_hi;
        }

        self.posterior.recompute_cdaf_likelihood(
            &self.cdaf_hist[..self.cdaf_len],
            self.cfg.levers.lorentz_dfd_cdaf,
        );
    }

    /// Analytic 3-point linearized inverse-Lorentzian / log-parabolic peak estimator across stored
    /// CDAF history (invariant to unknown contrast amplitude `A` AND unknown blur width `w`!).
    ///
    /// When `multizone_foreground` is enabled and coherent unclipped foreground tiles exhibit a
    /// distinct, high-SNR closer peak (`z_fg > z_global + 1.8 * r_crit_um`), returns `z_fg` so
    /// outer-37% CDAF-only multi-layer scenes lock on the near subject instead of background.
    /// Returns `(peak_z_um, sigma_um, prominence_snr, seated_flank)` for a verified bracketed crest.
    fn peak_flank_tuple(z: f64, sig: f64, prom: f64, flank: i8) -> (f64, f64, f64, i8) {
        (z, sig, prom, flank)
    }

    pub(super) fn bracketed_cdaf_peak(&self) -> Option<(f64, f64, f64, i8)> {
        if self.cdaf_len < 3 {
            return None;
        }
        // Sort indices by z_um (insertion sort on <= 24 fixed elements).
        let mut order = [0usize; MAX_CDAF_HISTORY];
        for (i, slot) in order.iter_mut().enumerate().take(self.cdaf_len) {
            *slot = i;
        }
        for i in 1..self.cdaf_len {
            let key = order[i];
            let kz = self.cdaf_hist[key].z_um;
            let mut j = i;
            while j > 0 && self.cdaf_hist[order[j - 1]].z_um > kz {
                order[j] = order[j - 1];
                j -= 1;
            }
            order[j] = key;
        }
        let idx = &order[..self.cdaf_len];

        // Multi-zone per-tile foreground peak check: if >= 2 center/cardinal unclipped tiles have
        // an interior peak strictly closer (larger z) than the global peak, select the foreground peak!
        // Disabled under `RoiPriority::SpotTap` so edge foreground tiles never hijack a bg tap.
        if self.auto_foreground_enabled() && self.cdaf_hist[0].has_tiles {
            if let Some((fz, fs, fp)) = self.find_tiled_cdaf_foreground_peak(idx) {
                let last_fl = self.cdaf_hist[self.cdaf_len - 1].flank;
                return Some(Self::peak_flank_tuple(fz, fs, fp, last_fl));
            }
        }

        // Find highest-contrast interior point with both left & right drops above noise.
        let mut best_k = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        for (pos, &hi) in idx.iter().enumerate() {
            let v = self.cdaf_hist[hi].sig_hi;
            if v > best_v {
                best_v = v;
                best_k = pos;
            }
            if v < min_v {
                min_v = v;
            }
        }
        let pk = &self.cdaf_hist[idx[best_k]];
        let esd = self.empirical_cdaf_sd(idx, best_k, pk.sd_hi);
        let net = (best_v - min_v).max(0.0);
        let prom_snr = net / esd;
        let peak_snr = best_v / esd;
        let rel_prom = net / best_v.max(1e-12);
        let a = self.cfg.alpha.clamp(0.0, 1.0);
        // Guard against sub-quantization featureless sky/wall (`fv_hi < 1.2e-5` when normalized
        // `luma` is reported: corresponds to `< 0.9 / 255` DN RMS gradient — zero lockable edge).
        if self.ref_luma > 0.0 && best_v < 1.2e-5 {
            return None;
        }
        // Optical-infinity stop monotone-Lorentzian crest (`best_k == 0`, `pk.z_um ≈ z_min`, OR
        // `best_k == 1` turning over within `1.6 * r_crit` of `z_min` where only 1 narrow step
        // fits before infinity): no real scene lies at negative distance beyond infinity (`z < 0`),
        // so a steep `>= 72%` prominence, `>= 12 sigma` 3-step climb into `z_min` pins true focus!
        if (best_k == 0
            || (best_k == 1
                && self.cdaf_hist[idx[0]].z_um - self.posterior.z_min_um()
                    <= (1.35 * self.um_per_step).max(10.0)
                && pk.z_um - self.posterior.z_min_um() <= 1.65 * self.r_crit_um
                && best_v >= self.cdaf_hist[idx[0]].sig_hi))
            && self.cfg.levers.lorentz_dfd_cdaf
            && idx.len() >= best_k + 4
            && (best_k == 1
                || pk.z_um - self.posterior.z_min_um() <= (1.35 * self.um_per_step).max(10.0))
            && prom_snr >= 12.0
            && rel_prom >= 0.72
        {
            let r1 = &self.cdaf_hist[idx[best_k + 1]];
            let r2 = &self.cdaf_hist[idx[best_k + 2]];
            let r3 = &self.cdaf_hist[idx[best_k + 3]];
            let mono_steep = best_v >= r1.sig_hi * 1.28 + 2.8 * esd
                && r1.sig_hi >= r2.sig_hi * 1.20 + 2.0 * esd
                && r2.sig_hi >= r3.sig_hi + 1.2 * esd
                && r1.z_um - pk.z_um <= 5.5 * self.r_crit_um;
            if mono_steep {
                let z_inf = if best_k == 1 {
                    let r0 = &self.cdaf_hist[idx[0]];
                    interp_three_point_peak(
                        r0.z_um, r0.sig_hi, pk.z_um, best_v, r1.z_um, r1.sig_hi, true,
                    )
                } else {
                    self.posterior.z_min_um() + 0.35 * self.um_per_step
                }
                .clamp(self.posterior.z_min_um(), self.posterior.z_max_um());
                return Some(Self::peak_flank_tuple(
                    z_inf,
                    (0.45 * self.r_crit_um).max(3.5),
                    prom_snr,
                    pk.flank,
                ));
            }
        }
        // Peakedness vs sample median rejects flat defocused plateaus (`best/median ~ 1.1..1.25`)
        // without over-penalizing genuine optical Lorentzian peaks (`best/median >= 2.2`) whose
        // nearest discrete sample happens to sit slightly down the shoulder!
        let plateau_reject = if self.cfg.levers.lorentz_dfd_cdaf && idx.len() >= 5 {
            let mut vals = [0.0f64; MAX_CDAF_HISTORY];
            let nv = idx.len().min(MAX_CDAF_HISTORY);
            for (k, &hi) in idx.iter().take(nv).enumerate() {
                vals[k] = self.cdaf_hist[hi].sig_hi;
            }
            for i in 1..nv {
                let mut j = i;
                while j > 0 && vals[j] < vals[j - 1] {
                    vals.swap(j, j - 1);
                    j -= 1;
                }
            }
            let med_v = vals[nv / 2].max(0.0);
            med_v > 0.0 && best_v < (1.28 + 0.16 * a) * med_v
        } else {
            false
        };
        let strict_fl = (a - 0.85).max(0.0) / 0.15;
        if plateau_reject
            || best_k == 0
            || best_k + 1 >= idx.len()
            || prom_snr < 3.70 + 1.90 * a + 2.8 * strict_fl
            || peak_snr < 4.30 + 1.90 * a + 2.8 * strict_fl
            || rel_prom < 0.32 + 0.14 * a + 0.10 * strict_fl
        {
            return None;
        }
        // Require verified two-sided crest falloff measured against empirical off-peak `esd`, with
        // either >= 2 dropped samples on the trailing side or 1 unmistakable deep (> 42%) drop!
        let mut max_drop_l = 0.0f64;
        let mut cnt_drop_l = 0u8;
        let mut min_val_l = best_v;
        for &li in &idx[..best_k] {
            let r = &self.cdaf_hist[li];
            let sd = esd.max(r.sd_hi);
            let d = (best_v - r.sig_hi) / sd;
            max_drop_l = max_drop_l.max(d);
            min_val_l = min_val_l.min(r.sig_hi);
            if d >= 2.1 && (best_v - r.sig_hi) >= 0.20 * net && (best_v - r.sig_hi) >= 0.14 * best_v
            {
                cnt_drop_l = cnt_drop_l.saturating_add(1);
            }
        }
        let mut max_drop_r = 0.0f64;
        let mut cnt_drop_r = 0u8;
        let mut min_val_r = best_v;
        for &ri in &idx[best_k + 1..] {
            let r = &self.cdaf_hist[ri];
            let sd = esd.max(r.sd_hi);
            let d = (best_v - r.sig_hi) / sd;
            max_drop_r = max_drop_r.max(d);
            min_val_r = min_val_r.min(r.sig_hi);
            if d >= 2.1 && (best_v - r.sig_hi) >= 0.20 * net && (best_v - r.sig_hi) >= 0.14 * best_v
            {
                cnt_drop_r = cnt_drop_r.saturating_add(1);
            }
        }
        let rel_l = (best_v - min_val_l) / best_v.max(1e-12);
        let rel_r = (best_v - min_val_r) / best_v.max(1e-12);
        // Check trailing side (direction of most recent probe) for 2-drop confirmation unless drop
        // is already deep (> 42% of peak and > 2x prominence at alpha < 0.65) or sweep hit boundary.
        let last_z = self.cdaf_hist[self.cdaf_len - 1].z_um;
        let trailing_cnt = if last_z >= pk.z_um {
            cnt_drop_r
        } else {
            cnt_drop_l
        };
        let trailing_rel = if last_z >= pk.z_um { rel_r } else { rel_l };
        let deep_single = a < 0.68 && prom_snr >= 9.5 && trailing_rel >= 0.40;
        let rail_pad = (0.75 * pk.w_hi_um).clamp(18.0, 52.0);
        let at_rail = (last_z - self.posterior.z_min_um()).abs() < 14.0
            || (last_z - self.active_scan_max_um()).abs() < 14.0
            || (last_z < pk.z_um && pk.z_um - self.posterior.z_min_um() <= rail_pad)
            || (last_z > pk.z_um && self.active_scan_max_um() - pk.z_um <= rail_pad);
        // Combined with the `best_v / median_v` Lorentzian peakedness test above, moderate
        // per-side falloff (`19..24%`, `32%` on unmoved seed `idx == 0`, `15%` when rail-pinched)
        // captures every true outer-37% and horizontal-stripe peak while holding FL <= 1.5%!
        let seed_pk = idx[best_k] == 0;
        let base_rel = if seed_pk {
            0.31 + 0.08 * a
        } else {
            0.19 + 0.05 * a
        };
        let min_rel_l = if pk.z_um - self.posterior.z_min_um() <= 2.4 * self.r_crit_um {
            0.15
        } else {
            base_rel
        };
        let min_rel_r = if self.active_scan_max_um() - pk.z_um <= 2.4 * self.r_crit_um {
            0.15
        } else {
            base_rel
        };
        let min_drop_side = if seed_pk { 3.3 } else { 2.3 + 0.5 * a };
        if cnt_drop_l == 0
            || cnt_drop_r == 0
            || (trailing_cnt < 2 && !deep_single && !at_rail)
            || max_drop_l < min_drop_side
            || max_drop_r < min_drop_side
            || rel_l < min_rel_l
            || rel_r < min_rel_r
        {
            return None;
        }
        // Under `RoiPriority::SpotTap`, reject a hollow peripheral-corner peak where center tile 4
        // (unclipped) sits far below the corner tiles that generated the pooled contrast crest.
        if self.is_hollow_spot_peripheral_peak(pk) {
            return None;
        }
        // Foreground-still-rising guard (`multizone_foreground`, disabled for `SpotTap`).
        if self.auto_foreground_enabled() && pk.has_tiles {
            let rightmost = &self.cdaf_hist[idx[idx.len() - 1]];
            if rightmost.has_tiles
                && rightmost.z_um > pk.z_um + 0.5 * pk.w_hi_um
                && rightmost.z_um < pk.z_um + 9.0 * pk.w_hi_um
            {
                let mut rising_fg = 0u8;
                for &ti in &[4usize, 1, 3, 5, 7] {
                    if rightmost.tile_clip[ti] < 0.03 {
                        let v_pk = f64::from(pk.tile_sig_hi[ti]);
                        let v_rm = f64::from(rightmost.tile_sig_hi[ti]);
                        let sd_rm = f64::from(rightmost.tile_sd_hi[ti])
                            .max(f64::from(pk.tile_sd_hi[ti]))
                            .max(1e-12);
                        if v_rm >= 6.5 * sd_rm && v_rm > v_pk * 1.32 + 3.0 * sd_rm {
                            rising_fg += if ti == 4 { 2 } else { 1 };
                        }
                    }
                }
                if rising_fg >= 2 {
                    return None;
                }
            }
        }

        // Prefer same-flank immediate neighbors (`[20, 260] µm`) so unknown per-unit backlash
        // cancels out completely from the 3-point inverse-Lorentzian peak interpolation!
        let min_sep = (0.30 * pk.w_hi_um).max(12.0);
        let max_sep = (4.2 * pk.w_hi_um).max(220.0);
        let mut lk_opt = None;
        for pos in (0..best_k).rev() {
            let r = &self.cdaf_hist[idx[pos]];
            let dz = pk.z_um - r.z_um;
            if dz >= min_sep && dz <= max_sep && (r.flank == pk.flank || pk.flank == 0) {
                lk_opt = Some(pos);
                break;
            }
        }
        let mut rk_opt = None;
        for (off, &ri) in idx[best_k + 1..].iter().enumerate() {
            let r = &self.cdaf_hist[ri];
            let dz = r.z_um - pk.z_um;
            if dz >= min_sep && dz <= max_sep && (r.flank == pk.flank || pk.flank == 0) {
                rk_opt = Some(best_k + 1 + off);
                break;
            }
        }
        let lk = lk_opt.unwrap_or(best_k - 1);
        let rk = rk_opt.unwrap_or(best_k + 1);
        let left = &self.cdaf_hist[idx[lk]];
        let right = &self.cdaf_hist[idx[rk]];
        // Subtract baseline floor `min_v` so background pedestal never biases inverse-Lorentzian peak!
        let base_fl = min_v.max(0.0);
        let yl = (left.sig_hi - base_fl).max(0.04 * net);
        let y0 = (pk.sig_hi - base_fl).max(0.08 * net);
        let yr = (right.sig_hi - base_fl).max(0.04 * net);
        let z_est = interp_three_point_peak(
            left.z_um,
            yl,
            pk.z_um,
            y0,
            right.z_um,
            yr,
            self.cfg.levers.lorentz_dfd_cdaf,
        );
        let half_span = 0.5 * (right.z_um - left.z_um).max(8.0);
        let same_flank = left.flank == pk.flank && pk.flank == right.flank && pk.flank != 0;
        let flank_err = if same_flank {
            0.0
        } else {
            self.pose_lash_sigma_um()
        };
        let eff_drop = max_drop_l.min(max_drop_r).max(1.5);
        let sigma = (0.42 * half_span / eff_drop.sqrt())
            .hypot(0.09 * half_span)
            .hypot(flank_err)
            .max(2.5);
        Some(Self::peak_flank_tuple(
            z_est.clamp(self.posterior.z_min_um(), self.posterior.z_max_um()),
            sigma,
            prom_snr,
            pk.flank,
        ))
    }

    /// Detects a closer (larger-`z`) interior through-focus CDAF peak supported by unclipped
    /// foreground sub-tiles when a busy far background produces a stronger whole-ROI peak.
    fn find_tiled_cdaf_foreground_peak(&self, sorted_idx: &[usize]) -> Option<(f64, f64, f64)> {
        if sorted_idx.len() < 4 {
            return None;
        }
        // Global peak z.
        let mut g_best = f64::NEG_INFINITY;
        let mut g_z = 0.0f64;
        for &hi in sorted_idx {
            if self.cdaf_hist[hi].sig_hi > g_best {
                g_best = self.cdaf_hist[hi].sig_hi;
                g_z = self.cdaf_hist[hi].z_um;
            }
        }
        let min_sep = (2.0 * self.r_crit_um).max(55.0);
        let mut tile_peaks = [(0.0f64, 0.0f64, 0.0f64); MAX_ZONE_TILES];
        let mut n_fg = 0usize;
        for (ti, &cent) in ZONE_CENTRALITY.iter().enumerate().take(MAX_ZONE_TILES) {
            if self.cdaf_hist[sorted_idx[0]].tile_clip[ti] >= SPECULAR_TILE_CLIP_GATE as f32 {
                continue;
            }
            let mut best_p = 0usize;
            let mut best_v = f64::NEG_INFINITY;
            let mut min_v = f64::INFINITY;
            let mut max_sd = 1e-12f64;
            for (pos, &hi) in sorted_idx.iter().enumerate() {
                let v = f64::from(self.cdaf_hist[hi].tile_sig_hi[ti]);
                let sd = f64::from(self.cdaf_hist[hi].tile_sd_hi[ti]).max(1e-12);
                max_sd = max_sd.max(sd);
                if v > best_v {
                    best_v = v;
                    best_p = pos;
                }
                if v < min_v {
                    min_v = v;
                }
            }
            let pk_sd = f64::from(self.cdaf_hist[sorted_idx[best_p]].tile_sd_hi[ti])
                .max(0.75 * max_sd)
                .max(1e-12);
            let prom_v = (best_v - min_v).max(0.0);
            let prom = prom_v / pk_sd;
            if best_p == 0
                || best_p + 1 >= sorted_idx.len()
                || best_v < 7.0 * pk_sd
                || prom < 5.2
                || prom_v < 0.36 * best_v.max(1e-12)
            {
                continue;
            }
            let z0 = self.cdaf_hist[sorted_idx[best_p]].z_um;
            if z0 <= g_z + min_sep {
                continue;
            }
            let rl = &self.cdaf_hist[sorted_idx[best_p - 1]];
            let rr = &self.cdaf_hist[sorted_idx[best_p + 1]];
            let vl = f64::from(rl.tile_sig_hi[ti]);
            let vr = f64::from(rr.tile_sig_hi[ti]);
            let sdl = pk_sd.max(f64::from(rl.tile_sd_hi[ti]));
            let sdr = pk_sd.max(f64::from(rr.tile_sd_hi[ti]));
            if best_v - vl < (2.3 * sdl).max(0.18 * best_v)
                || best_v - vr < (2.3 * sdr).max(0.18 * best_v)
            {
                continue;
            }
            let zl = rl.z_um;
            let zr = rr.z_um;
            let zp = interp_three_point_peak(zl, vl, z0, best_v, zr, vr, true);
            let span = 0.5 * (zr - zl).max(10.0);
            tile_peaks[n_fg] = (zp, cent * prom, span);
            n_fg += 1;
        }
        // Require >= 2 mutually consistent foreground tiles (with center/cardinal support) so a
        // single noisy or specular corner tile can never hijack a clean scene.
        if n_fg < 2 {
            return None;
        }
        let cluster_tol = (1.6 * self.r_crit_um).max(45.0);
        let mut best_w = 0.0f64;
        let mut best_z = 0.0f64;
        let mut best_cnt = 0usize;
        let mut best_span = 40.0f64;
        for i in 0..n_fg {
            let (zi, _, _) = tile_peaks[i];
            let mut sw = 0.0f64;
            let mut sz = 0.0f64;
            let mut sp = 0.0f64;
            let mut cnt = 0usize;
            for &(zj, wj, spj) in &tile_peaks[..n_fg] {
                if (zj - zi).abs() <= cluster_tol {
                    sw += wj;
                    sz += wj * zj;
                    sp += wj * spj;
                    cnt += 1;
                }
            }
            if cnt >= 2 && sw > best_w {
                best_w = sw;
                best_z = sz / sw;
                best_span = sp / sw;
                best_cnt = cnt;
            }
        }
        if best_cnt >= 2 && best_w >= 11.0 {
            let sig = (0.35 * best_span).max(6.0);
            Some((
                best_z.clamp(self.posterior.z_min_um(), self.posterior.z_max_um()),
                sig,
                best_w / (best_cnt as f64),
            ))
        } else {
            None
        }
    }

    /// Multi-zone depth-layer clustering over `PdafZoneSample`s (`#![no_std]`, zero heap).
    pub(super) fn extract_zone_phase(
        &self,
        zones: &[PdafZoneSample],
        k_pd_um: f64,
    ) -> PhaseExtract {
        let mut meas = [ZoneMeas::ZERO; MAX_ZONE_TILES];
        let mut n = 0usize;
        let mut any_in_box = false;
        let mut clip_sum = 0.0f64;
        let mut clip_w = 0.0f64;
        let mut clean_exists = false;
        let gate_c = self
            .profile
            .phase_detect()
            .array()
            .map_or(2.2, |a| (0.42 * a.contrast_gate_primary).clamp(1.6, 3.2));

        let spot_tap = matches!(self.roi_priority, RoiPriority::SpotTap);
        let zone_passes_contrast = |z: &PdafZoneSample, c_min: f64, pkr: f64| -> bool {
            if c_min >= gate_c && !(z.confidence < 0.04 && c_min < 1.8 * gate_c) {
                return true;
            }
            // Under `SpotTap` (keeping default `AutoArea` byte-identical), a heavily defocused
            // masked-phase zone can carry low high-band contrast while still reporting strong,
            // unambiguous, tightly calibrated phase correlation.
            spot_tap
                && c_min >= 0.5
                && z.confidence.is_finite()
                && z.confidence >= 0.45
                && pkr >= 0.25
                && z.pkr > 1.25
                && z.sigma_um.is_finite()
                && z.sigma_um > 0.0
                && z.sigma_um <= 80.0
        };

        for z in zones {
            if !z.in_pdaf_region {
                continue;
            }
            any_in_box = true;
            let cf = z.clipped_fraction.clamp(0.0, 1.0);
            let rw = z.roi_weight.clamp(0.1, 1.5);
            clip_sum += rw * cf;
            clip_w += rw;
            let c = z.contrast_l.min(z.contrast_r);
            if cf < SPECULAR_TILE_CLIP_GATE
                && (c >= gate_c || zone_passes_contrast(z, c, normalize_pkr(z.pkr)))
                && z.sigma_um < 450.0
            {
                clean_exists = true;
            }
        }
        if !any_in_box {
            return PhaseExtract::NONE;
        }

        let cross_type = self.profile.phase_detect().has_vertical_disparity();
        for (idx, z) in zones.iter().enumerate() {
            if n >= MAX_ZONE_TILES || !z.in_pdaf_region {
                continue;
            }
            if !z.phase_defocus_um.is_finite() || !z.sigma_um.is_finite() || z.sigma_um >= 650.0 {
                continue;
            }
            let cf = z.clipped_fraction.clamp(0.0, 1.0);
            if self.cfg.levers.heavy_tail_phase && clean_exists && cf >= SPECULAR_TILE_CLIP_GATE {
                continue;
            }
            if !cross_type && z.hv_ratio < 0.08 {
                continue;
            }
            let c = 0.5 * (z.contrast_l + z.contrast_r);
            let c_min = z.contrast_l.min(z.contrast_r);
            let pkr = normalize_pkr(z.pkr);
            if !zone_passes_contrast(z, c_min, pkr) {
                continue;
            }
            let snr = (c / 4.2).max(k_pd_um / z.sigma_um.max(2.0));
            let clip_w_fac = if self.cfg.levers.heavy_tail_phase {
                (1.0 - 1.8 * cf).clamp(0.08, 1.0)
            } else {
                1.0
            };
            let pkr_fac = if self.cfg.levers.heavy_tail_phase {
                (0.20 + 0.80 * pkr).clamp(0.20, 1.0)
            } else {
                1.0
            };
            let sig = (z.sigma_um / (clip_w_fac * pkr_fac).sqrt()).clamp(1.2, 650.0);
            let zi = (z.zone_id as usize).min(MAX_ZONE_TILES - 1);
            let cent = if spot_tap {
                let rw = if z.roi_weight.is_finite() {
                    z.roi_weight.clamp(0.12, 1.0)
                } else {
                    0.5
                };
                if zones.len() == MAX_ZONE_TILES {
                    SPOT_TAP_CENTRALITY[zi] * rw * rw
                } else {
                    rw * rw
                }
            } else if zones.len() == MAX_ZONE_TILES {
                ZONE_CENTRALITY[zi]
            } else {
                z.roi_weight.clamp(0.35, 1.0)
            };
            let w = cent * clip_w_fac * pkr_fac / (sig * sig).max(4.0);
            meas[n] = ZoneMeas {
                dz_um: z.phase_defocus_um,
                sigma_um: sig,
                weight: w,
                centrality: cent,
                snr,
                pkr,
                zone_idx: if spot_tap && zones.len() == MAX_ZONE_TILES {
                    zi as u8
                } else {
                    (idx.min(8)) as u8
                },
            };
            n += 1;
        }

        let sat_frac = if clip_w > 1e-6 {
            (clip_sum / clip_w).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let reach_um = self
            .profile
            .phase_detect()
            .array()
            .map_or(500.0, |a| f64::from(a.max_disparity_px.max(8)) * k_pd_um);

        if n == 0 {
            return PhaseExtract {
                sat_fraction: sat_frac,
                window_reach_um: reach_um,
                ..PhaseExtract::NONE
            };
        }

        // Cluster zones into depth layers to reject isolated Barankin outliers AND separate
        // foreground subject layers from higher-contrast far-background distractor layers.
        // Under `RoiPriority::SpotTap`, anchor clustering on the clean tapped center zone so
        // sharper peripheral edge foreground tiles never hijack a center-on-background tap, while
        // keeping default `RoiPriority::AutoArea` literally byte-identical.
        let spot_anchor = if matches!(self.roi_priority, RoiPriority::SpotTap) {
            let mut best_c = None;
            for (k, mk) in meas[..n].iter().enumerate() {
                if mk.snr < 2.4 || mk.pkr < 0.28 {
                    continue;
                }
                let is_3x3_center = zones.len() == MAX_ZONE_TILES && mk.zone_idx == 4;
                let score = if is_3x3_center {
                    mk.centrality + 1.0
                } else {
                    mk.centrality
                };
                if best_c.is_none_or(|(_, bs)| score > bs) {
                    best_c = Some((k, score));
                }
            }
            best_c.map(|(k, _)| k)
        } else {
            None
        };
        let mut best_w = 0.0f64;
        let mut best_mask = 0u16;
        for i in 0..n {
            let tol = (1.65 * self.r_crit_um)
                .max(2.2 * meas[i].sigma_um.min(55.0))
                .max(36.0);
            let mut m = 0u16;
            let mut sw = 0.0f64;
            for (j, mj) in meas[..n].iter().enumerate() {
                if (mj.dz_um - meas[i].dz_um).abs() <= tol {
                    m |= 1u16 << j;
                    sw += mj.weight;
                }
            }
            let rank_w = if spot_anchor.is_some_and(|ak| ((m >> ak) & 1) != 0) {
                2.5 * sw
            } else {
                sw
            };
            if rank_w > best_w {
                best_w = rank_w;
                best_mask = m;
            }
        }
        let (dom_dz, dom_sig, dom_snr, dom_pkr, dom_cent, dom_cnt) =
            summarize_zone_cluster(&meas[..n], best_mask);

        // Require coherent signal above Barankin cliff when only a single noisy tile fired.
        if dom_cnt == 1 && n >= 3 && dom_snr < 2.2 && dom_pkr < 0.35 {
            return PhaseExtract {
                sat_fraction: sat_frac,
                window_reach_um: reach_um,
                ..PhaseExtract::NONE
            };
        }

        let sec_est = (1.0 - dom_pkr).clamp(0.0, 1.0);
        if !self.auto_foreground_enabled() {
            return PhaseExtract {
                valid: true,
                defocus_um: dom_dz,
                sigma_um: dom_sig,
                alt_defocus_um: None,
                alt_sigma_um: 999.0,
                primary_weight: 1.0,
                snr: dom_snr,
                sec_peak_ratio: sec_est,
                sat_fraction: sat_frac,
                bimodal_fg_bg: false,
                ambiguous_layer: false,
                periodic_alias: self.cfg.levers.heavy_tail_phase && sec_est >= 0.87,
                window_reach_um: reach_um,
            };
        }

        // Look for a distinct NEARER foreground cluster (`fg_dz > dom_dz + layer_sep`, since larger
        // optical extension `z = z_lens + dz` corresponds to closer subject distance!).
        let layer_sep = (1.75 * self.r_crit_um).max(42.0);
        let mut fg_best_score = 0.0f64;
        let mut fg_mask = 0u16;
        for i in 0..n {
            if ((best_mask >> i) & 1) != 0 || meas[i].dz_um <= dom_dz + layer_sep {
                continue;
            }
            // Reject low-SNR / low-uniqueness isolated Barankin noise or periodic alias outliers.
            if meas[i].snr < 2.35 || meas[i].pkr < 0.28 {
                continue;
            }
            let tol = (1.65 * self.r_crit_um)
                .max(2.0 * meas[i].sigma_um.min(50.0))
                .max(36.0);
            let mut m = 0u16;
            let mut sc = 0.0f64;
            for (j, mj) in meas[..n].iter().enumerate() {
                if ((best_mask >> j) & 1) == 0
                    && mj.dz_um > dom_dz + 0.75 * layer_sep
                    && (mj.dz_um - meas[i].dz_um).abs() <= tol
                    && mj.snr >= 1.9
                {
                    m |= 1u16 << j;
                    sc += mj.centrality * mj.snr * (0.3 + 0.7 * mj.pkr);
                }
            }
            if sc > fg_best_score {
                fg_best_score = sc;
                fg_mask = m;
            }
        }

        // Also check if `dom_dz` itself is already the nearer layer and a strong farther background
        // cluster sits behind it (to track bimodal uncertainty without shifting away from foreground).
        let mut bg_mask = 0u16;
        let mut bg_w = 0.0f64;
        for (j, mj) in meas[..n].iter().enumerate() {
            if ((best_mask >> j) & 1) == 0
                && mj.dz_um < dom_dz - layer_sep
                && mj.snr >= 2.2
                && mj.pkr >= 0.25
            {
                bg_mask |= 1u16 << j;
                bg_w += mj.weight;
            }
        }

        if fg_mask != 0 {
            let (fg_dz, fg_sig, fg_snr, fg_pkr, fg_cent, fg_cnt) =
                summarize_zone_cluster(&meas[..n], fg_mask);
            // Check whether the center tile (index 4 in a 3x3 grid) belongs to `fg_mask`.
            let center_in_fg = (0..n).any(|j| {
                ((fg_mask >> j) & 1) != 0 && zones.len() == MAX_ZONE_TILES && meas[j].zone_idx == 4
            });
            let strong_fg = (fg_cnt >= 2 && fg_snr >= 2.8 && fg_pkr >= 0.30)
                || (center_in_fg && fg_snr >= 3.8 && fg_pkr >= 0.42 && fg_sig <= 35.0);
            let plausible_fg = !strong_fg
                && ((fg_cnt >= 2 && fg_snr >= 2.1)
                    || (fg_cent >= 0.88 && fg_snr >= 3.1 && fg_pkr >= 0.36));
            if strong_fg {
                // Promote closer foreground subject over higher-contrast far background!
                let pw = if fg_cnt >= dom_cnt || center_in_fg {
                    0.86
                } else {
                    0.72
                };
                return PhaseExtract {
                    valid: true,
                    defocus_um: fg_dz,
                    sigma_um: fg_sig,
                    alt_defocus_um: Some(dom_dz),
                    alt_sigma_um: dom_sig,
                    primary_weight: pw,
                    snr: fg_snr,
                    sec_peak_ratio: (1.0 - fg_pkr).clamp(0.0, 1.0),
                    sat_fraction: sat_frac,
                    bimodal_fg_bg: true,
                    ambiguous_layer: fg_cnt < 2 && !center_in_fg,
                    periodic_alias: sec_est >= 0.88 && fg_cnt == 1,
                    window_reach_um: reach_um,
                };
            } else if plausible_fg {
                // Retain dominant cluster as primary but inject secondary foreground mode so strict
                // alpha points verify before committing a potential background-grab false lock.
                let _ = dom_cent;
                return PhaseExtract {
                    valid: true,
                    defocus_um: dom_dz,
                    sigma_um: dom_sig,
                    alt_defocus_um: Some(fg_dz),
                    alt_sigma_um: fg_sig,
                    primary_weight: 0.66,
                    snr: dom_snr,
                    sec_peak_ratio: sec_est,
                    sat_fraction: sat_frac,
                    bimodal_fg_bg: true,
                    ambiguous_layer: true,
                    periodic_alias: false,
                    window_reach_um: reach_um,
                };
            }
        }

        if bg_mask != 0 && bg_w > 0.22 * best_w {
            let (bg_dz, bg_sig, _, _, _, bg_cnt) = summarize_zone_cluster(&meas[..n], bg_mask);
            let pw = if dom_cnt > bg_cnt { 0.92 } else { 0.80 };
            return PhaseExtract {
                valid: true,
                defocus_um: dom_dz,
                sigma_um: dom_sig,
                alt_defocus_um: Some(bg_dz),
                alt_sigma_um: bg_sig,
                primary_weight: pw,
                snr: dom_snr,
                sec_peak_ratio: sec_est,
                sat_fraction: sat_frac,
                bimodal_fg_bg: true,
                ambiguous_layer: dom_cnt == 1 && bg_cnt >= 3,
                periodic_alias: false,
                window_reach_um: reach_um,
            };
        }

        PhaseExtract {
            valid: true,
            defocus_um: dom_dz,
            sigma_um: dom_sig,
            alt_defocus_um: None,
            alt_sigma_um: 999.0,
            primary_weight: 1.0,
            snr: dom_snr,
            sec_peak_ratio: sec_est,
            sat_fraction: sat_frac,
            bimodal_fg_bg: false,
            ambiguous_layer: false,
            periodic_alias: self.cfg.levers.heavy_tail_phase && sec_est >= 0.72,
            window_reach_um: reach_um,
        }
    }

    /// Chooses the optimal stationary or active EIG CDAF probe target (`µm`) when phase is absent
    /// or ambiguous.
    pub(super) fn choose_eig_cdaf_target(&mut self, cur_z_um: f64, s: &PosteriorSummary) -> f64 {
        let z_min = self.posterior.z_min_um();
        let z_max = self.posterior.z_max_um();
        let last = if self.cdaf_len > 0 {
            self.cdaf_hist[self.cdaf_len - 1]
        } else {
            CdafRecord::ZERO
        };
        let w_hi = last.w_hi_um.max(16.0);
        let w_lo = last.w_lo_um.max(50.0);
        let snr_hi = last.sig_hi / last.sd_hi.max(1e-12);
        let snr_lo = last.sig_lo / last.sd_lo.max(1e-12);

        // Baseline B0: fixed coarse unidirectional sweep.
        if !self.cfg.levers.eig_flyby_schedule {
            let step = (1.15 * w_hi).max(2.0 * self.um_per_step);
            let dir = match self.phase {
                SearchPhase::FlybySweep { dir, .. } => dir,
                _ => {
                    let d = if cur_z_um + step <= z_max {
                        MotorDir::Near
                    } else {
                        MotorDir::Far
                    };
                    self.phase = SearchPhase::FlybySweep {
                        dir: d,
                        reversed_once: false,
                    };
                    d
                }
            };
            let cand = cur_z_um + f64::from(dir.sign()) * step;
            if cand >= z_min && cand <= z_max {
                return cand;
            }
            let opp = if dir == MotorDir::Near {
                MotorDir::Far
            } else {
                MotorDir::Near
            };
            self.phase = SearchPhase::FlybySweep {
                dir: opp,
                reversed_once: true,
            };
            return (cur_z_um + f64::from(opp.sign()) * step).clamp(z_min, z_max);
        }

        // 1. If periodic phase produced 2..3 discrete candidate modes, probe the highest-posterior
        //    unvisited mode directly to collapse trimodal ambiguity in 1 frame!
        if self.periodic_seen {
            if let Some(z2) = s.second_mode_um {
                if s.second_mode_ratio >= 0.30 {
                    let visited_map = self.visited_within(s.map_um, 0.7 * w_hi);
                    let visited_z2 = self.visited_within(z2, 0.7 * w_hi);
                    if !visited_map {
                        return s.map_um;
                    }
                    if !visited_z2 {
                        return z2;
                    }
                }
            }
        }

        // 2. If 3-point bracket already captured the contrast peak, refine right at the peak!
        if let Some((zp, _, _, _)) = self.bracketed_cdaf_peak() {
            if !self.visited_within(zp, (0.45 * self.r_crit_um).max(self.um_per_step)) {
                self.phase = SearchPhase::PeakRefine {
                    center_um: zp.round() as i32,
                    stage: 1,
                };
                return zp;
            }
        }

        // 2b. Optional single-shot AFQW-guided EIG hop (strictly bypassed when `afqw` is `None`).
        if self.afqw.is_some() {
            if let Some(z_hop) = self.take_afqw_guided_hop(cur_z_um, w_hi) {
                return z_hop;
            }
        }

        // Clean unidirectional backlash-free EIG flyby across `[z_min, z_soft_hi]` (lifting
        // `z_soft_hi -> z_max` whenever contrast rises near the soft ceiling or when the normal
        // stroke has been swept without a bracketed crest):
        // - Base stride `s0 = 2.65 * r_crit_um` (`~85 µm = 11.6p` on GR IV f/2.8, scaling with
        //   every camera's `f_number * coc_crit`), tightened to `0.74 * s0` near an active crest
        //   and widened to `1.45 * s0` on the flat Lorentzian tail (`sig_hi << sig_lo`).
        // - Immediate 2-frame analytic wrong-way flip at `cdaf_len == 2` if `sig_hi` (or dual-band
        //   `sig_hi + 0.25 * sig_lo`) declines on step 1, avoiding scanning the wrong side!
        let _ = (s, w_lo, snr_lo, snr_hi);
        let mut best_k = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        let mut floor_v = f64::INFINITY;
        let mut min_z = cur_z_um;
        let mut max_z = cur_z_um;
        let mut order = [0usize; MAX_CDAF_HISTORY];
        let m = self.cdaf_len.min(MAX_CDAF_HISTORY);
        for (k, slot) in order.iter_mut().enumerate().take(m) {
            *slot = k;
            let r = &self.cdaf_hist[k];
            if r.sig_hi > best_v {
                best_v = r.sig_hi;
                best_k = k;
            }
            floor_v = floor_v.min(r.sig_hi);
            min_z = min_z.min(r.z_um);
            max_z = max_z.max(r.z_um);
        }
        let esd = if m > 0 {
            self.empirical_cdaf_sd(&order[..m], best_k, self.cdaf_hist[best_k].sd_hi)
        } else {
            last.sd_hi.max(1e-12)
        };
        let net = if m >= 2 {
            (best_v - floor_v).max(0.0)
        } else {
            0.0
        };
        let ncur = (last.sig_hi - floor_v).max(0.0);
        let s0 = (2.25 * self.r_crit_um).max(3.5 * self.um_per_step);
        let step = if net >= 4.0 * esd && ncur >= 0.48 * net {
            // Active peak zone: Fisher-info-optimal `~1.55 * r_crit` (`~8p`) stride for sub-CoC
            // 3-point same-flank inverse-Lorentzian interpolation!
            (0.70 * s0).max(2.5 * self.um_per_step)
        } else if net < 3.0 * esd || (best_k + 1 == m && last.sig_hi * 6.5 < last.sig_lo.max(0.0)) {
            // Flat Lorentzian far tail: accelerate coverage by 1.45x while staying guaranteed to
            // sample inside every `±2 * r_crit` contrast crest!
            (1.45 * s0).min(3.85 * self.r_crit_um).max(s0)
        } else {
            s0
        };

        let z_soft = self.active_scan_max_um();
        let rising_now = m >= 2
            && best_k + 1 == m
            && net >= 2.0 * esd
            && last.sig_hi >= 1.08 * self.cdaf_hist[0].sig_hi.max(0.0);
        let (dir, rev_once) = match self.phase {
            SearchPhase::FlybySweep { dir, reversed_once } => (dir, reversed_once),
            _ => {
                // Choose initial direction: if we already have >= 2 contrast observations, follow
                // the rising gradient immediately; otherwise stay on the active motor flank (preferring
                // Far from the mid/macro range since natural street/portrait mass concentrates nearer
                // infinity than macro, saving 30-50 ms and 35% scan energy!).
                let room_near = (z_soft - cur_z_um).max(0.0);
                let room_far = (cur_z_um - z_min).max(0.0);
                let grad_dir = if m >= 2 {
                    let prev = self.cdaf_hist[m - 2];
                    let dz_prev = last.z_um - prev.z_um;
                    let dv_prev = (last.sig_hi + 0.22 * last.sig_lo.max(0.0))
                        - (prev.sig_hi + 0.22 * prev.sig_lo.max(0.0));
                    if dz_prev.abs() >= 2.0 * self.um_per_step && dv_prev.abs() >= 1.4 * esd {
                        Some(if (dz_prev > 0.0) == (dv_prev > 0.0) {
                            MotorDir::Near
                        } else {
                            MotorDir::Far
                        })
                    } else {
                        None
                    }
                } else {
                    None
                };
                let d = if room_near < 0.85 * s0 {
                    MotorDir::Far
                } else if room_far < 0.85 * s0 {
                    MotorDir::Near
                } else if let Some(gd) = grad_dir {
                    gd
                } else if let Some(nd) = self.afqw_initial_sweep_dir(cur_z_um) {
                    nd
                } else if room_far >= 0.42 * (z_soft - z_min) {
                    MotorDir::Far
                } else if self.last_dir == MotorDir::Near && room_near >= 0.55 * room_far {
                    MotorDir::Near
                } else if self.last_dir == MotorDir::Far && room_far >= 0.55 * room_near {
                    MotorDir::Far
                } else if room_near >= room_far {
                    MotorDir::Near
                } else {
                    MotorDir::Far
                };
                self.phase = SearchPhase::FlybySweep {
                    dir: d,
                    reversed_once: false,
                };
                (d, false)
            }
        };

        // 2-frame analytic dual-band wrong-way reversal: if the initial probe step strictly dropped
        // high-band (or combined dual-band `hi + 0.25 * lo`), flip immediately across the higher pose!
        if !rev_once && (2..=3).contains(&m) && best_k + 1 < m {
            let r0 = self.cdaf_hist[best_k];
            let moved_dir = if last.z_um >= r0.z_um {
                MotorDir::Near
            } else {
                MotorDir::Far
            };
            let s_a = r0.sig_hi + 0.25 * r0.sig_lo.max(0.0);
            let s_b = last.sig_hi + 0.25 * last.sig_lo.max(0.0);
            let hi_drop = r0.sig_hi >= 3.0 * esd && (last.sig_hi + esd) < 0.90 * r0.sig_hi;
            let lo_drop = last.sig_hi <= r0.sig_hi && s_a >= 4.5 * esd && (s_b + esd) < 0.93 * s_a;
            if moved_dir == dir && (hi_drop || lo_drop) {
                let opp = if dir == MotorDir::Near {
                    MotorDir::Far
                } else {
                    MotorDir::Near
                };
                let anchor = if opp == MotorDir::Near { max_z } else { min_z };
                let alt = (anchor + f64::from(opp.sign()) * s0).clamp(z_min, z_soft);
                if (alt - r0.z_um).abs() >= 0.45 * s0 {
                    self.phase = SearchPhase::FlybySweep {
                        dir: opp,
                        reversed_once: true,
                    };
                    return alt;
                }
            }
        }

        // Under `RoiPriority::SpotTap`, if the initial sweep arm just passed a rejected hollow
        // corner-only crest on one side of `first_z`, reverse immediately to probe the unvisited
        // side of `first_z` instead of sweeping the rest of that arm away from target.
        if !rev_once && best_k + 1 < m {
            let pk = self.cdaf_hist[best_k];
            let first_z = self.cdaf_hist[0].z_um;
            let unvisited_opp = (dir == MotorDir::Near
                && pk.z_um > first_z
                && min_z >= first_z - 0.5 * s0
                && first_z > z_min + s0)
                || (dir == MotorDir::Far
                    && pk.z_um < first_z
                    && max_z <= first_z + 0.5 * s0
                    && first_z < z_soft - s0);
            if unvisited_opp
                && last.sig_hi < 0.65 * pk.sig_hi
                && self.is_hollow_spot_peripheral_peak(&pk)
            {
                let opp = if dir == MotorDir::Near {
                    MotorDir::Far
                } else {
                    MotorDir::Near
                };
                let alt = (first_z + f64::from(opp.sign()) * s0).clamp(z_min, z_soft);
                if (alt - first_z).abs() >= 2.2 * self.um_per_step {
                    self.phase = SearchPhase::FlybySweep {
                        dir: opp,
                        reversed_once: true,
                    };
                    return alt;
                }
            }
        }

        let hi_bound = if (dir == MotorDir::Near && rising_now)
            || (rev_once && dir == MotorDir::Near && min_z <= z_min + 0.8 * s0 && net < 4.2 * esd)
        {
            z_max
        } else {
            z_soft
        };
        let nxt = (cur_z_um + f64::from(dir.sign()) * step).clamp(z_min, hi_bound);
        if (nxt - cur_z_um).abs() >= 2.2 * self.um_per_step {
            self.phase = SearchPhase::FlybySweep {
                dir,
                reversed_once: rev_once,
            };
            return nxt;
        }

        // Hit rail without locking: flip once across `start_z_um` to cover the opposite arm!
        if !rev_once {
            let opp = if dir == MotorDir::Near {
                MotorDir::Far
            } else {
                MotorDir::Near
            };
            let anchor = if opp == MotorDir::Near { max_z } else { min_z };
            let alt_hi = if opp == MotorDir::Near && min_z <= z_min + 0.8 * s0 {
                z_max
            } else {
                z_soft
            };
            let alt = (anchor + f64::from(opp.sign()) * s0).clamp(z_min, alt_hi);
            if (alt - anchor).abs() >= 2.5 * self.um_per_step {
                self.phase = SearchPhase::FlybySweep {
                    dir: opp,
                    reversed_once: true,
                };
                return alt;
            }
        }
        // Both sides of `[z_min, z_soft]` covered without a bracketed crest: extend into close
        // macro `[z_soft, z_max]` whenever contrast is rising toward `max_z` or remains flat!
        let max_is_rising = best_k == m.saturating_sub(1)
            || (self.cdaf_hist[best_k].z_um >= max_z - 1.2 * s0 && best_v >= 2.2 * esd);
        if max_z + 0.65 * s0 < z_max && (max_is_rising || net < 5.2 * esd || self.macro_mode) {
            self.phase = SearchPhase::FlybySweep {
                dir: MotorDir::Near,
                reversed_once: true,
            };
            return (max_z + s0).min(z_max);
        }
        cur_z_um
    }

    pub(super) fn visited_within(&self, z_um: f64, radius_um: f64) -> bool {
        self.cdaf_hist[..self.cdaf_len]
            .iter()
            .any(|r| (r.z_um - z_um).abs() <= radius_um)
    }

    /// Selects the closest disjoint phase-detection capture window center when the ROI has PDAF
    /// in adequate light (`EV >= 1.5`) but frame 0 observed no in-window phase peak (e.g. a
    /// `1,500 µm` macro <-> infinity cold-start exceeding `±max_disparity * K_pd`). Tiles the
    /// active stroke in `1.55 * reach_um` steps so any out-of-window target enters `±0.8 * reach`
    /// in 1..2 fast `SM=23` jumps instead of a 20-step blind CDAF sweep.
    pub(super) fn next_uncovered_phase_window(&self, cur_z_um: f64) -> Option<f64> {
        let k_pd = self
            .profile
            .phase_detect()
            .phase_slope_um_per_px(self.af_aperture_f)?;
        let max_disp = self
            .profile
            .phase_detect()
            .array()
            .map_or(20.0, |a| f64::from(a.max_disparity_px.clamp(8, 32)));
        let reach = (max_disp * k_pd).clamp(160.0, 950.0);
        let z_min = self.posterior.z_min_um();
        let z_max = self.posterior.z_max_um();
        if z_max - z_min <= 1.6 * reach {
            return None;
        }
        let cover = 0.84 * reach;
        // Minimum-time-to-CoC 1-hop priority windows before full stroke tiling:
        // - Starting deep in macro (`cur_z > 1.15 * reach`, normal mode): hop straight to the
        //   far/street window center `0.38 * reach` (~190 µm -> covers `[0, 686 µm]` = 0.5m..∞ in 1 hop!).
        // - Starting near infinity (`cur_z < 0.95 * reach`, macro mode): hop straight to close-macro
        //   window `0.72 * z_max` (then `1.55 * reach`, `z_max - 0.38 * reach`) -> 1-hop macro capture!
        // - Starting near infinity (normal mode): hop to portrait/close window `1.42 * reach` (~705 µm),
        //   then close-macro window `2.85 * reach` (~1,415 µm) -> captures `dist_macro_close` in 1-2 hops!
        let priorities: [f64; 5] = if self.macro_mode && self.start_z_um < 1.1 * reach {
            [
                (z_min + 1.55 * reach).min(z_max - 0.3 * reach),
                (z_min + 3.05 * reach).min(z_max - 0.3 * reach),
                (z_min + 4.55 * reach).min(z_max - 0.25 * reach),
                (z_max - 0.35 * reach).max(z_min + 0.3 * reach),
                (z_min + 0.38 * reach).min(z_max),
            ]
        } else if self.start_z_um > 1.15 * reach {
            [
                (z_min + 0.38 * reach).min(z_max),
                (z_min + 1.65 * reach).min(z_max - 0.3 * reach),
                (self.start_z_um - 1.55 * reach).clamp(z_min + 0.3 * reach, z_max - 0.3 * reach),
                (self.start_z_um + 1.50 * reach).clamp(z_min + 0.3 * reach, z_max - 0.25 * reach),
                (z_max - 0.38 * reach).max(z_min + 0.3 * reach),
            ]
        } else {
            [
                (z_min + 1.45 * reach).min(z_max - 0.3 * reach),
                (z_min + 2.90 * reach).min(z_max - 0.25 * reach),
                (z_min + 4.35 * reach).min(z_max - 0.22 * reach),
                (z_max - 0.35 * reach).max(z_min + 0.3 * reach),
                (z_min + 0.38 * reach).min(z_max),
            ]
        };
        priorities.into_iter().find(|&cand| {
            !self.visited_within(cand, cover)
                && (cand - cur_z_um).abs() >= (0.45 * reach).max(4.0 * self.um_per_step)
        })
    }

    /// Computes asymmetric one-sided damped target `z_um` for a verify-then-trim phase slew so the
    /// residual trim stays in the SAME motor direction (zero reversal, zero unknown-backlash error!).
    pub(super) fn damped_slew_target(
        &self,
        cur_z_um: f64,
        est_z_um: f64,
        sigma_meas_um: f64,
    ) -> f64 {
        if !self.cfg.levers.eig_flyby_schedule {
            return est_z_um;
        }
        let dz = est_z_um - cur_z_um;
        let adz = dz.abs();
        if adz <= 3.6 * self.r_crit_um {
            return est_z_um;
        }
        let lash = self.lash_nom();
        if dz < 0.0 && lash > 0 {
            // Moving Far on a geared stepper over a long slew (`> 3.6 * r_crit`): reserve only a
            // light margin above `est_z_um` so ~65% of units land directly inside `r_crit` (1-slew
            // `Finish(Locked)` with zero 2nd move!) while low-slope units finish with a tiny 2-4 step
            // zero-reversal Far-on-Far residual trim!
            let lash_buf = if self.seated_flank < 0 {
                0.0
            } else {
                0.22 * f64::from(lash) * self.um_per_step
            };
            let slope_buf = if adz > 260.0 {
                (0.055 * (adz - 180.0)).min(48.0)
            } else {
                0.0
            };
            let damp = (lash_buf + slope_buf + 0.15 * sigma_meas_um.min(20.0)).min(0.22 * adz);
            let total_unc = lash_buf.hypot(0.10 * adz).hypot(sigma_meas_um);
            if total_unc > 0.90 * self.r_crit_um && damp >= 0.45 * self.r_crit_um {
                (est_z_um + damp).clamp(self.posterior.z_min_um(), self.posterior.z_max_um())
            } else {
                est_z_um
            }
        } else if dz > 0.0 && adz > 420.0 {
            // Moving Near over a very long slew: slight undershoot avoids overshoot-induced reversal
            // under +12% unit phase-slope tolerance while landing medium slews in 1 shot.
            let damp = (0.055 * (adz - 300.0)).min(48.0);
            (est_z_um - damp).clamp(self.posterior.z_min_um(), self.posterior.z_max_um())
        } else {
            est_z_um
        }
    }

    /// Evaluates whether a single open-loop move directly to `target_z_um` satisfies calibrated
    /// posterior-mass-in-CoC and false-lock probability without waiting for a post-slew frame.
    pub(super) fn can_commit_one_shot(
        &self,
        cur_z_um: f64,
        target_z_um: f64,
        s: &PosteriorSummary,
        seat_near: bool,
    ) -> bool {
        if self.phase_hits == 0 {
            return false;
        }
        let (p_req, p_fl_max, min_llr, _, allow_direct) = self.decision_thresholds();
        if !allow_direct || s.peak_llr_nats < min_llr {
            return false;
        }
        if self.fg_bg_unresolved && self.cfg.alpha >= 0.22 {
            return false;
        }
        if self.periodic_seen && (s.second_mode_ratio >= 0.18 || self.cfg.alpha >= 0.20) {
            return false;
        }
        let dz = target_z_um - cur_z_um;
        let adz = dz.abs();
        // Always bound residual unit phase-slope DR uncertainty across open-loop displacement `adz`
        // (`±8.8%` prior, `±3.5%` after 2-frame online adaptation): permits crisp direct 1-shot
        // commits on short/medium slews while requiring a fast 5 ms post-slew verify read on huge
        // `350..1,500 µm` macro/infinity jumps where `0.09 * adz > r_crit`!
        let slope_sd = (if self.gain_adapted { 0.036 } else { 0.088 }) * adz;
        let lash_sd = if self.lash_nom() == 0
            || seat_near
            || (dz >= 0.0 && self.seated_flank > 0)
            || (dz < 0.0 && self.seated_flank < 0)
        {
            0.0
        } else {
            0.28 * f64::from(self.lash_nom()) * self.um_per_step
        };
        let quant_sd = 0.29 * self.um_per_step;
        let eff_sig = s.local_sigma_um.max(slope_sd);
        let post_sd = eff_sig.hypot(lash_sd).hypot(quant_sd).max(1.0);
        let p_in_crit =
            gauss_central_prob(self.r_crit_um / post_sd) * (1.0 - 0.5 * s.second_mode_ratio);
        let p_out_fl = (1.0 - gauss_central_prob(self.r_fl_um / post_sd))
            .max(s.mass_outside_fl)
            .max(0.55 * self.layer_conflict);
        p_in_crit >= p_req && p_out_fl <= p_fl_max
    }

    /// Evaluates whether the current stationary pose is ready for immediate `Finish(Locked)`.
    pub(super) fn can_lock_here(&self, cur_z_um: f64, s: &PosteriorSummary) -> bool {
        // Pure-CDAF trajectories (`phase_hits == 0`) lock exclusively via verified two-sided
        // `bracketed_cdaf_peak` (prevents false locks on unbracketed shoulders or flat noise!).
        if self.phase_hits == 0 {
            return false;
        }
        let (p_req, p_fl_max, min_llr, _, _) = self.decision_thresholds();
        if s.peak_llr_nats < min_llr {
            return false;
        }
        if self.fg_bg_unresolved && self.cfg.alpha >= 0.35 && self.slew_count < 2 {
            return false;
        }
        let target = 0.5 * (s.map_um + s.local_mean_um);
        let err = (target - cur_z_um).abs();
        let max_err = (0.58 - 0.20 * self.cfg.alpha) * self.r_crit_um;
        if err > max_err.max(0.65 * self.um_per_step) {
            return false;
        }
        s.mass_in_crit >= p_req && s.mass_outside_fl <= p_fl_max
    }

    /// Checks two-sided Wald SPRT hopeless-SNR early abort (saves hundreds of ms of `p95` tail
    /// latency and motor energy in `EV -4` low-contrast starvation while preventing noise false locks).
    pub(super) fn should_early_abort_sprt(
        &self,
        elapsed_ms: f64,
        ev: f64,
        s: &PosteriorSummary,
    ) -> bool {
        if !self.cfg.levers.calibrated_sprt {
            return false;
        }
        let a = self.cfg.alpha.clamp(0.0, 1.0);
        // Never abort on the first two reads or when any plausible signal exists.
        if self.step_idx < 3 || self.phase_hits > 0 {
            return false;
        }
        let mut max_hi_snr = 0.0f64;
        let mut max_lo_snr = 0.0f64;
        for r in &self.cdaf_hist[..self.cdaf_len] {
            max_hi_snr = max_hi_snr.max(r.sig_hi / r.sd_hi.max(1e-12));
            max_lo_snr = max_lo_snr.max(r.sig_lo / r.sd_lo.max(1e-12));
        }
        // In deep darkness (`EV <= -1.5`), if >= 3 distinct poses show pure sensor noise
        // (`max_snr < 2.2` and `peak_llr < 1.1`), additional blind sweeps cannot produce a reliable
        // green-box lock — abort honestly to `SnapFallback`.
        if ev <= -1.5
            && self.cdaf_len >= 3
            && max_hi_snr < 2.15
            && max_lo_snr < 2.25
            && s.peak_llr_nats < 1.05
            && elapsed_ms >= 95.0 + 110.0 * a
        {
            return true;
        }
        // In bright/indoor light (`EV >= 3.5`) with the ROI inside active PDAF coverage, if >= 4
        // distinct poses confirm flat, non-rising noise-only contrast AND zero phase hits (blank
        // sky or featureless wall), abort cleanly to `SnapFallback` rather than racking ~2,800 µm
        // across the stroke. Excluded for dim light (`EV < 3.5`), outer-37% phase-blind ROIs, and
        // pure-CDAF bodies (`PhaseDetectSpec::None`) so close-up/dim CDAF sweeps never abort early.
        if self.bright_in_pdaf_cov
            && ev >= 3.5
            && self.cdaf_len >= 4
            && max_hi_snr < 2.25
            && max_lo_snr < 2.35
            && s.peak_llr_nats < 1.30
        {
            let hist = &self.cdaf_hist[..self.cdaf_len];
            let (mut z_lo, mut z_hi) = (hist[0].z_um, hist[0].z_um);
            let (mut hi_min, mut hi_max) = (hist[0], hist[0]);
            let (mut lo_min, mut lo_max) = (hist[0], hist[0]);
            for &r in &hist[1..] {
                z_lo = z_lo.min(r.z_um);
                z_hi = z_hi.max(r.z_um);
                if r.sig_hi < hi_min.sig_hi {
                    hi_min = r;
                }
                if r.sig_hi > hi_max.sig_hi {
                    hi_max = r;
                }
                if r.sig_lo < lo_min.sig_lo {
                    lo_min = r;
                }
                if r.sig_lo > lo_max.sig_lo {
                    lo_max = r;
                }
            }
            let hi_mod =
                (hi_max.sig_hi - hi_min.sig_hi) / hi_max.sd_hi.hypot(hi_min.sd_hi).max(1e-12);
            let lo_mod =
                (lo_max.sig_lo - lo_min.sig_lo) / lo_max.sd_lo.hypot(lo_min.sd_lo).max(1e-12);
            let last = hist[self.cdaf_len - 1];
            let prev = hist[self.cdaf_len - 2];
            let rising_tail = (last.sig_lo - prev.sig_lo) > 1.6 * last.sd_lo.hypot(prev.sd_lo)
                || (last.sig_hi - prev.sig_hi) > 1.6 * last.sd_hi.hypot(prev.sd_hi);
            if (z_hi - z_lo) >= (3.5 * self.r_crit_um).max(90.0)
                && !rising_tail
                && hi_mod < 2.8
                && lo_mod < 2.8
            {
                return true;
            }
        }
        // At any EV, if we have sampled >= 8 poses spanning the stroke and contrast never rose above
        // noise, abort cleanly rather than false-locking on white noise.
        self.cdaf_len >= 8 && max_hi_snr < 2.4 && max_lo_snr < 2.5 && s.peak_llr_nats < 1.4
    }
}

pub(super) fn summarize_zone_cluster(
    meas: &[ZoneMeas],
    mask: u16,
) -> (f64, f64, f64, f64, f64, usize) {
    let mut sw = 0.0f64;
    let mut sdz = 0.0f64;
    let mut sprec = 0.0f64;
    let mut ssnr_sq = 0.0f64;
    let mut spkr = 0.0f64;
    let mut max_cent = 0.0f64;
    let mut cnt = 0usize;
    for (j, m) in meas.iter().enumerate() {
        if ((mask >> j) & 1) != 0 {
            sw += m.weight;
            sdz += m.weight * m.dz_um;
            sprec += 1.0 / (m.sigma_um * m.sigma_um).max(2.0);
            ssnr_sq += m.snr * m.snr;
            spkr += m.weight * m.pkr;
            max_cent = max_cent.max(m.centrality);
            cnt += 1;
        }
    }
    if cnt == 0 || sw <= 0.0 {
        return (0.0, 999.0, 0.0, 0.0, 0.0, 0);
    }
    let dz = sdz / sw;
    // Measure intra-cluster scatter for heavy-tailed robustness.
    let mut svar = 0.0f64;
    for (j, m) in meas.iter().enumerate() {
        if ((mask >> j) & 1) != 0 {
            let d = m.dz_um - dz;
            svar += m.weight * d * d;
        }
    }
    let scatter = if cnt >= 2 {
        (svar / (sw * (cnt as f64))).sqrt()
    } else {
        0.0
    };
    let sig = (1.0 / sprec.max(1e-9)).sqrt().hypot(scatter).max(1.4);
    (dz, sig, ssnr_sq.sqrt(), spkr / sw, max_cent, cnt)
}

/// Exact 3-point non-uniform sub-step peak interpolator using inverse-Lorentzian regression
/// `1 / y(z) = c0 + c1*z + c2*z^2` (invariant to contrast amplitude `A` AND blur width `w`!),
/// blended with log-parabolic interpolation `ln y(z)` (exact for Gaussian PSFs).
pub(super) fn interp_three_point_peak(
    z0: f64,
    y0: f64,
    z1: f64,
    y1: f64,
    z2: f64,
    y2: f64,
    inv_lorentz: bool,
) -> f64 {
    let lo = z0.min(z2);
    let hi = z0.max(z2);
    let quad_vertex = |f0: f64, f1: f64, f2: f64, expect_pos_curv: bool| -> Option<f64> {
        let d01 = z0 - z1;
        let d02 = z0 - z2;
        let d12 = z1 - z2;
        if d01.abs() < 1e-6 || d02.abs() < 1e-6 || d12.abs() < 1e-6 {
            return None;
        }
        // Divided differences of f(z) on (z0, z1, z2).
        let f01 = (f1 - f0) / (z1 - z0);
        let f12 = (f2 - f1) / (z2 - z1);
        let a = (f12 - f01) / (z2 - z0);
        if (expect_pos_curv && a <= 1e-18) || (!expect_pos_curv && a >= -1e-18) {
            return None;
        }
        let b = f01 - a * (z0 + z1);
        let zv = -0.5 * b / a;
        let max_off = 0.65 * (hi - lo);
        Some(zv.clamp((z1 - max_off).max(lo), (z1 + max_off).min(hi)))
    };

    if inv_lorentz && y0 > 0.0 && y1 > 0.0 && y2 > 0.0 {
        let floor = 0.08 * y1;
        let g0 = 1.0 / y0.max(floor);
        let g1 = 1.0 / y1.max(floor);
        let g2 = 1.0 / y2.max(floor);
        let lor = quad_vertex(g0, g1, g2, true);
        let lga = quad_vertex(
            y0.max(floor).ln(),
            y1.max(floor).ln(),
            y2.max(floor).ln(),
            false,
        );
        match (lor, lga) {
            (Some(a), Some(b)) => return 0.55 * a + 0.45 * b,
            (Some(a), None) => return a,
            (None, Some(b)) => return b,
            (None, None) => {}
        }
    }
    quad_vertex(y0, y1, y2, false).unwrap_or(z1)
}

impl Default for BayesAfController {
    fn default() -> Self {
        Self::for_profile_alpha(&RICOH_GR4, 0.55)
    }
}

// =============================================================================
// Camera-agnostic `AfController` implementation (any `&CameraProfile`)
// =============================================================================

impl BayesAfController {
    /// Exact 2-point Pentland dual-band Gaussian Depth-from-Defocus estimator from same-flank
    /// CDAF history (`z_hat = 0.5*(z1+z2) + (sigma^2/(z1-z2))*ln(s1/s2)`), returning
    /// `(z_hat_um, sigma_z_um, hi_confirmed, flank)`. Pure `no_std`, zero heap allocation.
    fn estimate_cdaf_gaussian_dfd(&self) -> Option<(f64, f64, bool, i8)> {
        if self.cdaf_len < 2 {
            return None;
        }
        let n = self.cdaf_len;
        let z_min = self.posterior.z_min_um();
        let z_max = self.posterior.z_max_um();
        let mut best_i = 0usize;
        for i in 1..n {
            let lhs = self.cdaf_hist[i].sig_hi + 0.55 * self.cdaf_hist[i].sig_lo;
            let rhs = self.cdaf_hist[best_i].sig_hi + 0.55 * self.cdaf_hist[best_i].sig_lo;
            if lhs > rhs {
                best_i = i;
            }
        }
        let b = self.cdaf_hist[best_i];
        let w_hi = b.w_hi_um.max(10.0);
        let w_lo = b.w_lo_um.max(32.0);
        let b_snr_hi = b.sig_hi / b.sd_hi.max(1e-9);
        let b_snr_lo = b.sig_lo / b.sd_lo.max(1e-9);
        if b_snr_lo < 5.5 && b_snr_hi < 6.5 {
            return None;
        }
        let hi_peak = b.sig_hi > 0.55 * b.sig_lo.max(1e-9) && b_snr_hi >= 8.0;
        let spot_tap = matches!(self.roi_priority, RoiPriority::SpotTap);
        let two_sided_b = !spot_tap || {
            let has_lower = self.cdaf_hist[..n]
                .iter()
                .any(|r| r.z_um < b.z_um - 0.85 * self.um_per_step);
            let has_higher = self.cdaf_hist[..n]
                .iter()
                .any(|r| r.z_um > b.z_um + 0.85 * self.um_per_step);
            (has_lower || b.z_um <= z_min + 1.1 * self.um_per_step)
                && (has_higher || b.z_um >= z_max - 1.1 * self.um_per_step)
        };
        let mut best: Option<(f64, f64, bool, i8)> = None;
        for j in 0..n {
            if j == best_i {
                continue;
            }
            let o = self.cdaf_hist[j];
            let same_flank = self.lash_nom() == 0 || (b.flank != 0 && b.flank == o.flank);
            let lash_pen = if same_flank {
                0.0
            } else {
                0.30 * f64::from(self.lash_nom()) * self.um_per_step
            };
            let dz = b.z_um - o.z_um;
            let sep = dz.abs();
            let o_snr_hi = o.sig_hi / o.sd_hi.max(1e-9);
            // Reject flat zero-slope far-tail pedestal pairs (`b.sig_hi == o.sig_hi` with low
            // `hi/lo` ratio) without discarding symmetric crest-straddling pairs.
            let hi_flat_pedestal = !hi_peak && (b.sig_hi - o.sig_hi) < 1.2 * b.sd_hi.hypot(o.sd_hi);
            if !hi_flat_pedestal
                && b_snr_hi >= 7.0
                && o_snr_hi >= 4.8
                && sep >= 0.28 * w_hi
                && sep <= 3.5 * w_hi
            {
                let ratio = (b.sig_hi / o.sig_hi).ln();
                let mid = 0.5 * (b.z_um + o.z_um);
                let zh = mid + (w_hi * w_hi / dz) * ratio;
                if zh.is_finite() && zh >= z_min - 0.5 * w_hi && zh <= z_max + 0.5 * w_hi {
                    // Residual flicker after luma normalization is `< 0.7%`; propagate exact Cramér-Rao sd.
                    let rel_sd = (1.0 / b_snr_hi).hypot(1.0 / o_snr_hi).hypot(0.010);
                    let width_pen = if two_sided_b {
                        0.0
                    } else {
                        0.35 * (zh - mid).abs()
                    };
                    let zs = ((w_hi * w_hi / sep) * rel_sd)
                        .hypot(lash_pen)
                        .hypot(width_pen)
                        .max(0.7);
                    let ok_hi =
                        hi_peak && same_flank && (two_sided_b || b.sig_hi <= 1.22 * o.sig_hi);
                    if best
                        .is_none_or(|(_, bs, bhi, _)| (ok_hi && !bhi) || (ok_hi == bhi && zs < bs))
                    {
                        best = Some((zh.clamp(z_min, z_max), zs, ok_hi, b.flank));
                    }
                }
            } else if b_snr_lo >= 5.5 && sep >= 0.22 * w_lo && sep <= 3.5 * w_lo {
                let o_snr_lo = o.sig_lo / o.sd_lo.max(1e-9);
                let lo_flat_pedestal = (b.sig_lo - o.sig_lo) < 1.8 * b.sd_lo.hypot(o.sd_lo)
                    && b.sig_hi < 0.50 * b.sig_lo;
                if o_snr_lo >= 4.2 && !lo_flat_pedestal {
                    let ratio = (b.sig_lo / o.sig_lo).ln();
                    let zh = 0.5 * (b.z_um + o.z_um) + (w_lo * w_lo / dz) * ratio;
                    if zh.is_finite() && zh >= z_min - 0.5 * w_lo && zh <= z_max + 0.5 * w_lo {
                        let rel_sd = (1.0 / b_snr_lo).hypot(1.0 / o_snr_lo).hypot(0.012);
                        let zs = ((w_lo * w_lo / sep) * rel_sd).hypot(lash_pen).max(2.0);
                        if best.is_none_or(|(_, bs, bhi, _)| !bhi && zs < bs) {
                            best = Some((zh.clamp(z_min, z_max), zs, false, b.flank));
                        }
                    }
                }
            }
        }
        best
    }

    /// Profile-general active CDAF probe scheduler: takes a single `0.85 * w_lo` gradient probe
    /// the instant the wide low-frequency basin is detected, and sweeps with `2.2 * w_lo` stride
    /// outside the basin so `PhaseDetectSpec::None` compacts cover a `3,000 µm` stroke in `<= 8`
    /// unidirectional flyby frames (zero wasted reversals!).
    fn choose_profile_cdaf_probe(&mut self, cur_z_um: f64, s: &PosteriorSummary) -> f64 {
        if !self.cfg.levers.eig_flyby_schedule || self.cdaf_len == 0 {
            return self.choose_eig_cdaf_target(cur_z_um, s);
        }
        let z_min = self.posterior.z_min_um();
        let z_max = self.posterior.z_max_um();
        let last = self.cdaf_hist[self.cdaf_len - 1];
        let w_lo = last.w_lo_um.max(36.0);
        let snr_lo = last.sig_lo / last.sd_lo.max(1e-9);
        // Check if a neighboring pose already confirmed a flat pedestal (e.g. far Gaussian tail
        // with small non-zero background offset): skip tiny local steps and sweep into the peak!
        let local_pedestal_flat = self.cdaf_len >= 2
            && self.cdaf_hist[..self.cdaf_len - 1].iter().any(|rec| {
                let sep = (last.z_um - rec.z_um).abs();
                sep >= 0.20 * w_lo
                    && sep <= 1.50 * w_lo
                    && (last.sig_lo - rec.sig_lo).abs() < 2.2 * last.sd_lo.hypot(rec.sd_lo)
                    && (last.sig_hi - rec.sig_hi).abs() < 2.2 * last.sd_hi.hypot(rec.sd_hi)
            });
        if snr_lo >= 5.5 && !local_pedestal_flat {
            let step = (0.82 * w_lo).max(2.0 * self.um_per_step);
            let fwd = cur_z_um + step;
            if fwd <= z_max && !self.visited_within(fwd, 0.30 * w_lo) {
                return fwd;
            }
            let bwd = (cur_z_um - step).max(z_min);
            if !self.visited_within(bwd, 0.30 * w_lo) {
                return bwd;
            }
        }
        // When every sample so far is pure low-SNR noise in bright/indoor light inside active PDAF
        // coverage (yet zero phase hits), use a bounded local probe stride first so blank sky and
        // flat walls abort cleanly within a few hundred µm instead of racking ~2,800 µm, while
        // outer-37% phase-blind ROIs, dim scenes, and CDAF-only bodies keep the full `2.85 * w_lo`
        // wide-basin capture stride across the stroke.
        let all_noise_so_far = self.bright_in_pdaf_cov
            && self.cdaf_len <= 3
            && self.cdaf_hist[..self.cdaf_len].iter().all(|r| {
                r.sig_hi < 2.25 * r.sd_hi.max(1e-9) && r.sig_lo < 2.35 * r.sd_lo.max(1e-9)
            });
        // Wide-basin capture sweep (`2.85 * w_lo` guarantees >= 1 sample inside `±1.425 * w_lo`,
        // where `exp(-0.5 * 1.425^2) = 0.36` of peak amplitude, covering full stroke in <= 8 frames).
        let stride = if all_noise_so_far {
            (1.25 * w_lo).min(170.0).max(3.0 * self.um_per_step)
        } else {
            (2.85 * w_lo).max(3.0 * self.um_per_step)
        };
        let dir = match self.phase {
            SearchPhase::FlybySweep { dir, .. } => dir,
            _ => {
                // Sweep toward the closer end first to avoid an unnecessary second reversal!
                let d = if cur_z_um - z_min <= z_max - cur_z_um && cur_z_um > z_min + 0.7 * stride {
                    MotorDir::Far
                } else {
                    MotorDir::Near
                };
                self.phase = SearchPhase::FlybySweep {
                    dir: d,
                    reversed_once: false,
                };
                d
            }
        };
        let cand = cur_z_um + f64::from(dir.sign()) * stride;
        if cand >= z_min && cand <= z_max && !self.visited_within(cand, 0.45 * stride) {
            return cand;
        }
        // Reached boundary or already-probed region: jump past visited span in opposite direction!
        let opp = if dir == MotorDir::Near {
            MotorDir::Far
        } else {
            MotorDir::Near
        };
        self.phase = SearchPhase::FlybySweep {
            dir: opp,
            reversed_once: true,
        };
        let mut lo_v = cur_z_um;
        let mut hi_v = cur_z_um;
        for rec in self.cdaf_hist.iter().take(self.cdaf_len) {
            lo_v = lo_v.min(rec.z_um);
            hi_v = hi_v.max(rec.z_um);
        }
        if opp == MotorDir::Near {
            (hi_v + stride).min(z_max)
        } else {
            (lo_v - stride).max(z_min)
        }
    }

    /// Selects an unvisited flanking verification pose closing a two-sided 3-point bracket around
    /// the strongest observed CDAF sample whenever a nominal DfD/EIG target quantizes to the
    /// already-commanded pulse before lock confidence is satisfied (prevents premature frame-4/5
    /// `SnapFallback` on clean textured CDAF-only taps).
    pub(super) fn choose_cdaf_flanking_probe(&self, cur_z_um: f64) -> Option<f64> {
        if self.cdaf_len == 0 {
            return None;
        }
        let z_min = self.posterior.z_min_um();
        let z_max = self.posterior.z_max_um();
        let mut best = self.cdaf_hist[0];
        let mut min_z = best.z_um;
        let mut max_z = best.z_um;
        for &r in &self.cdaf_hist[1..self.cdaf_len] {
            if r.sig_hi + 0.45 * r.sig_lo > best.sig_hi + 0.45 * best.sig_lo {
                best = r;
            }
            min_z = min_z.min(r.z_um);
            max_z = max_z.max(r.z_um);
        }
        if best.sig_hi < 3.2 * best.sd_hi.max(1e-9) && best.sig_lo < 3.8 * best.sd_lo.max(1e-9) {
            return None;
        }
        let flank = (1.6 * self.r_crit_um)
            .max(0.65 * best.w_hi_um)
            .max(2.0 * self.um_per_step);
        let tol = (0.85 * self.um_per_step).max(0.28 * flank);
        let has_left = self.cdaf_hist[..self.cdaf_len]
            .iter()
            .any(|r| r.z_um < best.z_um - tol);
        let has_right = self.cdaf_hist[..self.cdaf_len]
            .iter()
            .any(|r| r.z_um > best.z_um + tol);
        let left_cand = (best.z_um - flank).max(z_min);
        let right_cand = (best.z_um + flank).min(z_max);
        let mut near_l = z_min;
        let mut near_l_v = 0.0_f64;
        let mut near_r = z_max;
        let mut near_r_v = 0.0_f64;
        for &r in &self.cdaf_hist[..self.cdaf_len] {
            if r.z_um < best.z_um - 0.85 * self.um_per_step && r.z_um >= near_l {
                near_l = r.z_um;
                near_l_v = r.sig_hi + 0.35 * r.sig_lo;
            }
            if r.z_um > best.z_um + 0.85 * self.um_per_step && r.z_um <= near_r {
                near_r = r.z_um;
                near_r_v = r.sig_hi + 0.35 * r.sig_lo;
            }
        }
        let (mid_1, mid_2) = if near_l_v >= near_r_v {
            (0.5 * (best.z_um + near_l), 0.5 * (best.z_um + near_r))
        } else {
            (0.5 * (best.z_um + near_r), 0.5 * (best.z_um + near_l))
        };
        // Prefer the open unbracketed side of `best.z_um` first, then bisect the sharper shoulder!
        let cands = if !has_left && has_right {
            [
                left_cand,
                z_min,
                mid_1,
                right_cand,
                mid_2,
                (max_z + 2.2 * best.w_lo_um.max(36.0)).min(z_max),
                (min_z - 2.2 * best.w_lo_um.max(36.0)).max(z_min),
            ]
        } else {
            [
                right_cand,
                left_cand,
                mid_1,
                mid_2,
                z_min,
                (max_z + 2.2 * best.w_lo_um.max(36.0)).min(z_max),
                (min_z - 2.2 * best.w_lo_um.max(36.0)).max(z_min),
            ]
        };
        let min_step = (1.15 * self.um_per_step).max(0.22 * flank);
        cands.into_iter().find(|&c| {
            (c - cur_z_um).abs() >= 0.85 * self.um_per_step && !self.visited_within(c, min_step)
        })
    }
}

impl AfController for BayesAfController {
    fn name(&self) -> &str {
        "bayes_classical"
    }

    fn reset(&mut self, ctx: &ControllerContext) {
        self.init_for_context(ctx, false);
    }

    fn step(&mut self, obs: &AfObservation) -> AfCommand {
        self.step_idx = self.step_idx.saturating_add(1);
        self.af_aperture_f = self.profile.lens.clamp_f_number(obs.aperture_f);
        self.sync_pose(obs.commanded_pulse, obs.motor_dir);
        let cur_z = self.opt_z_um();

        let omega = if self.profile.imu().present {
            obs.gyro_rad_s[0].hypot(obs.gyro_rad_s[1])
        } else {
            0.0
        };
        let exp_s = (f64::from(obs.exposure_us) * 1e-6).max(1e-5);
        let smear_px = if self.cfg.levers.motion_imu_update {
            omega * exp_s * self.profile.px_per_rad()
        } else {
            0.0
        };

        // Motion propagation across inter-frame `dt`.
        if self.cfg.levers.motion_imu_update && self.step_idx > 1 {
            let dt = (obs.timestamp_ms - self.last_post_t_ms).clamp(0.0, 250.0);
            if dt > 0.5 && self.phase_hits > 0 {
                let v = self.vel.confident_vel();
                let diff = if v.abs() > 0.01 {
                    (self.vel.vel_sigma_um_per_ms * dt).clamp(1.0, 35.0)
                } else {
                    (0.015 * dt).clamp(0.0, 5.0)
                };
                if v.abs() > 0.01 || diff >= 2.2 {
                    self.posterior.predict_motion(v * dt, diff);
                }
                if self.sub_prec > 0.0 {
                    self.sub_mean_um = (self.sub_mean_um + v * dt)
                        .clamp(self.posterior.z_min_um(), self.posterior.z_max_um());
                    let cur_var = 1.0 / self.sub_prec + diff * diff;
                    self.sub_prec = 1.0 / cur_var.max(0.25);
                }
            }
        }
        self.last_post_t_ms = obs.timestamp_ms;

        // 1. Ingest dual-band CDAF (Gaussian/Lorentzian profile-scaled by aperture).
        if self.afqw.is_some() {
            if self.step_idx == 1 {
                let _ = self.check_afqw_scene_continuity(omega, obs.ev, obs.cdaf.luma, None);
            } else {
                self.check_afqw_post_s1_guide(omega);
            }
        }
        if self.park.is_some() && self.step_idx == 1 {
            let _ = self.check_park_continuity(omega, obs.ev, obs.cdaf.luma, None);
        }
        self.ingest_cdaf(&obs.cdaf, cur_z, 0.0, smear_px, obs.coadded_frames, false);

        // 2. Ingest multi-zone PDAF if present (`PhaseDetectSpec::None` degrades seamlessly to CDAF).
        let has_pd = self.profile.phase_detect().is_present()
            && obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
        self.roi_no_pdaf = !has_pd;
        self.bright_in_pdaf_cov = obs.ev.is_finite()
            && obs.ev >= 3.5
            && !self.macro_mode
            && self.profile.phase_detect().array().is_some_and(|arr| {
                obs.roi_norm[0].is_finite()
                    && obs.roi_norm[1].is_finite()
                    && arr.contains_normalized(obs.roi_norm[0], obs.roi_norm[1])
            });
        let k_pd = self
            .profile
            .phase_detect()
            .phase_slope_um_per_px(self.af_aperture_f)
            .unwrap_or(24.0)
            .max(2.0);
        let pex = if has_pd {
            self.extract_zone_phase(&obs.pdaf_zones, k_pd)
        } else {
            PhaseExtract::NONE
        };

        if pex.valid {
            // Online 2-frame same-flank phase-slope (`gain_est`) update: cancels up to ±12% DR
            // phase-slope tolerance after the first acquisition slew on any camera profile!
            if self.cfg.levers.heavy_tail_phase
                && self.seated_flank > 0
                && !pex.periodic_alias
                && !pex.bimodal_fg_bg
                && self.vel.confident_vel().abs() < 0.08
            {
                if let Some((prev_z, prev_dz, prev_sig, prev_flank)) = self.prev_phase {
                    let step_um = cur_z - prev_z;
                    if prev_flank > 0 && step_um.abs() >= (4.0 * self.r_crit_um).max(90.0) {
                        let comb_sig = prev_sig.hypot(pex.sigma_um);
                        if comb_sig < 0.14 * step_um.abs() {
                            let g_obs = (prev_dz - pex.defocus_um) / step_um;
                            if (0.76..=1.28).contains(&g_obs) {
                                let prior_var = 0.10_f64.powi(2);
                                let obs_var =
                                    (comb_sig / step_um.abs()).powi(2).max(0.025_f64.powi(2));
                                let w = prior_var / (prior_var + obs_var);
                                self.gain_est = (1.0 + w * (g_obs - 1.0)).clamp(0.82, 1.22);
                                self.gain_adapted = true;
                            }
                        }
                    }
                }
                self.prev_phase = Some((cur_z, pex.defocus_um, pex.sigma_um, self.seated_flank));
            }
            if self.dr_cal.is_some()
                && self.cfg.levers.heavy_tail_phase
                && !pex.periodic_alias
                && !pex.bimodal_fg_bg
                && pex.snr >= 2.8
                && self.vel.confident_vel().abs() < 0.08
                && omega <= GYRO_PAN_GATE_RAD_S
            {
                let min_span = (2.0 * self.r_crit_um).max(6.0 * self.um_per_step);
                let cmd_p = self.last_cmd_pulse;
                let fl = self.seated_flank;
                if let Some(ref mut dc) = self.dr_cal {
                    let (ug, _) = dc.observe(cmd_p, pex.defocus_um, pex.sigma_um, fl, min_span);
                    if ug {
                        self.gain_est = dc.gain_est();
                        self.gain_adapted = true;
                    }
                }
            }
            let g_inv = 1.0 / self.gain_est.clamp(0.80, 1.25);
            let corr_dz = pex.defocus_um * g_inv;
            let corr_sig = pex.sigma_um * g_inv;

            // Once seated on canonical `Near` flank (or on zero-lash VCM/Linear), backlash pose
            // uncertainty vanishes; scale rotational smear by `r_crit_um` across pixel pitches.
            let lash_sig = if self.seated_flank > 0 {
                0.0
            } else {
                self.pose_lash_sigma_um()
            };
            let hyst_sig =
                (0.25 * self.profile.actuator().hysteresis_steps * self.um_per_step).max(0.15);
            let pos_sig = hyst_sig
                .hypot(lash_sig)
                .hypot(0.06 * self.r_crit_um * smear_px.min(6.0));
            let slope_tol = if self.gain_adapted { 0.035 } else { 0.085 };
            let total_sig = corr_sig
                .hypot(pos_sig)
                .hypot(slope_tol * corr_dz.abs())
                .max(0.5);
            let eps = (0.006 + 0.30 * (-(0.35 * pex.snr * pex.snr)).exp()).clamp(0.004, 0.40);
            let z_meas = cur_z + corr_dz;
            if let Some(alt_dz) = pex.alt_defocus_um {
                let alt_corr = alt_dz * g_inv;
                let alt_sig = (pex.alt_sigma_um * g_inv)
                    .hypot(pos_sig)
                    .hypot(slope_tol * alt_corr.abs())
                    .max(2.5);
                self.posterior.update_phase_bimodal(
                    z_meas,
                    total_sig,
                    cur_z + alt_corr,
                    alt_sig,
                    pex.primary_weight,
                    eps,
                );
            } else {
                self.posterior.update_phase_point(
                    z_meas,
                    total_sig,
                    eps,
                    self.cfg.levers.heavy_tail_phase,
                    1.0,
                );
            }
            // Update exact sub-grid conjugate Gaussian posterior on primary mode so tight-CoC
            // cameras (`r_crit < dz_grid`) achieve sub-micrometer MAP and calibrated `P_hit`/`P_fl`.
            if !pex.periodic_alias {
                let z_clamped = z_meas.clamp(self.posterior.z_min_um(), self.posterior.z_max_um());
                let obs_var = total_sig * total_sig;
                if self.sub_prec <= 0.0 {
                    self.sub_mean_um = z_clamped;
                    self.sub_prec = 1.0 / obs_var;
                } else {
                    let innov_sd = (obs_var + 1.0 / self.sub_prec).sqrt();
                    if (z_clamped - self.sub_mean_um).abs() > 3.8 * innov_sd {
                        // Unmodeled target motion or initial slope offset resolved post-slew:
                        // re-center cleanly onto the close-range measurement.
                        self.sub_mean_um = z_clamped;
                        self.sub_prec = 1.0 / obs_var;
                    } else {
                        let p_new = self.sub_prec + 1.0 / obs_var;
                        self.sub_mean_um =
                            (self.sub_prec * self.sub_mean_um + z_clamped / obs_var) / p_new;
                        self.sub_prec = p_new;
                    }
                }
            }
            if self.cfg.levers.motion_imu_update && !pex.periodic_alias {
                // Pass `total_sig` (including `slope_tol * |corr_dz|`) so a large-slew phase-slope
                // tolerance offset on sub-micron Dual-Pixel sensors is never mistaken for velocity!
                let t_sample = obs.timestamp_ms - 0.5 * exp_s * 1e3;
                self.vel.observe(t_sample, z_meas, total_sig, 2.5);
            }
            self.phase_hits = self.phase_hits.saturating_add(1);
            self.phase_misses = 0;
        } else {
            self.phase_misses = self.phase_misses.saturating_add(1);
            if self.cfg.levers.heavy_tail_phase
                && self.profile.phase_detect().is_present()
                && pex.window_reach_um > 40.0
                && obs.ev >= 1.5
            {
                self.posterior
                    .update_phase_window_miss(cur_z, pex.window_reach_um, 0.70);
            }
        }

        if self.afqw.is_some() {
            self.drain_afqw_on_s1(cur_z, self.step_idx == 1);
        }

        let s = self.posterior_summary();
        let (p_req, p_fl_max, min_llr, max_budget_ms, allow_direct) = self.decision_thresholds();
        let a = self.cfg.alpha.clamp(0.0, 1.0);
        let max_pps = self.max_slew_sps();
        // Scale time budget naturally with camera frame cadence and actuator speed.
        let cam_budget_ms = max_budget_ms
            .max(6.5 * obs.frame_dt_ms)
            .min(if self.cfg.low_power { 420.0 } else { 780.0 });
        let v = if self.cfg.levers.motion_imu_update {
            self.vel.confident_vel()
        } else {
            0.0
        };
        let v_sd = if self.phase_hits >= 2 {
            if v.abs() > 0.01 {
                self.vel.vel_sigma_um_per_ms.min(0.08)
            } else {
                0.02
            }
        } else if a < 0.25 {
            0.10
        } else {
            0.35
        };

        // Resolve sub-grid continuous posterior `(target_now, sub_sd)` when active.
        // `obs` is exposed at `t_now`; readout completes `frame_dt_ms` later before actuation/shutter.
        let (target_now, sub_sd_opt) = if self.sub_prec > 0.0 {
            (
                self.sub_mean_um,
                Some((1.0 / self.sub_prec).sqrt().max(0.4)),
            )
        } else {
            (0.55 * s.map_um + 0.45 * s.local_mean_um, None)
        };
        let post_read_lag_ms = obs.frame_dt_ms + self.shutter_lag_ms;
        let shutter_lead = v * post_read_lag_ms;
        let target_exp =
            (target_now + shutter_lead).clamp(self.posterior.z_min_um(), self.posterior.z_max_um());
        let lash_here = if self.seated_flank > 0 {
            0.0
        } else {
            self.pose_lash_sigma_um()
        };

        // 1. Check exact stationary lock (`Finish(Locked)` — zero extra actuator move or energy!).
        if self.conj_bracket_active() {
            if let Some(bcmd) =
                self.try_conj_bracket_single_rate(obs, cur_z, pex.valid, cam_budget_ms)
            {
                return bcmd;
            }
        }
        if let Some(sub_sd) = sub_sd_opt {
            let eff_sd = sub_sd
                .hypot(lash_here)
                .hypot(v_sd * post_read_lag_ms)
                .max(0.4);
            let err_here = (cur_z - target_exp).abs();
            let p_hit_here = gauss_band_prob(err_here, self.r_crit_um, eff_sd);
            let p_fl_here = 1.0 - gauss_band_prob(err_here, self.r_fl_um, eff_sd);
            // Enforce >= 2 frames when `alpha >= 0.25` to verify target velocity & DR slope/lash,
            // and allow quantized-optimal lock when no neighboring step can beat `cur_z`!
            let vel_checked = self.phase_hits >= 2 || a < 0.25;
            let step_limited = err_here <= 0.52 * self.um_per_step
                && eff_sd <= (0.55 - 0.15 * a) * self.r_crit_um
                && p_fl_here <= (p_fl_max * 1.4).max(0.018);
            if vel_checked
                && !pex.periodic_alias
                && ((p_hit_here >= p_req && p_fl_here <= p_fl_max) || step_limited)
            {
                return AfCommand::Finish(AfStatus::Locked);
            }
        } else if self.can_lock_here(cur_z, &s) && shutter_lead.abs() <= 0.35 * self.r_crit_um {
            return AfCommand::Finish(AfStatus::Locked);
        }

        // 2. Pure-CDAF dual-band Pentland Gaussian DfD + 3-point bracketed peak lock
        //    (`PhaseDetectSpec::None`, 1D-blind horizontal texture, and sub-`min_ev` scenes).
        let cdaf_dfd = if !pex.valid && self.cfg.levers.eig_flyby_schedule {
            self.estimate_cdaf_gaussian_dfd()
        } else {
            None
        };
        if !pex.valid {
            // 2a. Sub-step 2-point / multi-point Gaussian DfD lock once high-frequency peak confirmed!
            if let Some((zp, zsig, hi_confirmed, pk_flank)) = cdaf_dfd {
                if hi_confirmed {
                    let (via, tgt) = self.plan_move_on_flank(zp, pk_flank);
                    let land_opt = self.predict_landing_opt_pulse(via, tgt);
                    let q_err =
                        (f64::from(land_opt - self.inf_pulse) * self.um_per_step - zp).abs();
                    let p_hit = gauss_band_prob(q_err, self.r_crit_um, zsig);
                    let p_fl = 1.0 - gauss_band_prob(q_err, self.r_fl_um, zsig);
                    let step_ok = q_err <= 0.52 * self.um_per_step
                        && zsig <= (0.62 - 0.18 * a) * self.r_crit_um
                        && p_fl <= (p_fl_max * 1.6).max(0.025);
                    if (p_hit >= (p_req - 0.08).max(0.50) && p_fl <= p_fl_max * 1.25) || step_ok {
                        if via.is_none() && tgt == self.last_cmd_pulse {
                            return AfCommand::Finish(AfStatus::Locked);
                        }
                        return AfCommand::MoveAndFinish {
                            via_pulse: via,
                            target_pulse: tgt,
                            max_pps,
                            status: AfStatus::Locked,
                        };
                    }
                }
            }
            // 2b. Classical 3-point parabolic bracket fallback (`B0` or irregular contrast profiles).
            if let Some((zp, zsig, prom_snr, pk_flank)) = self.bracketed_cdaf_peak() {
                let post_sd = zsig.hypot(0.29 * self.um_per_step).max(0.8);
                let p_fl = 1.0 - gauss_central_prob(self.r_fl_um / post_sd);
                if prom_snr >= 2.8 + 2.4 * a {
                    let (via, tgt) = self.plan_move_on_flank(zp, pk_flank);
                    if zsig > (0.62 - 0.22 * a) * self.r_crit_um
                        && obs.timestamp_ms + 2.2 * obs.frame_dt_ms < cam_budget_ms
                        && !self.visited_within(zp, 0.55 * self.r_crit_um)
                        && (via.is_some() || tgt != self.last_cmd_pulse)
                    {
                        self.slew_count = self.slew_count.saturating_add(1);
                        return self.emit_af_move(via, tgt, max_pps, false);
                    }
                    let tight_ok =
                        p_fl <= p_fl_max * 1.5 || post_sd <= (1.05 - 0.42 * a) * self.r_crit_um;
                    if tight_ok {
                        if via.is_none() && tgt == self.last_cmd_pulse {
                            return AfCommand::Finish(AfStatus::Locked);
                        }
                        return AfCommand::MoveAndFinish {
                            via_pulse: via,
                            target_pulse: tgt,
                            max_pps,
                            status: AfStatus::Locked,
                        };
                    }
                }
            }
        }

        // 3. Budget / SPRT early-abort check.
        if self.should_early_abort_sprt(obs.timestamp_ms, obs.ev, &s) {
            return AfCommand::Finish(AfStatus::SnapFallback);
        }
        if obs.timestamp_ms >= cam_budget_ms || self.step_idx >= 32 {
            if let Some(sub_sd) = sub_sd_opt {
                let seat = self.lash_nom() > 0 && (target_exp < cur_z || self.seated_flank <= 0);
                let (via, tgt) = self.plan_move_to_z(target_exp, seat);
                let land_opt = self.predict_landing_opt_pulse(via, tgt);
                let q_err =
                    (f64::from(land_opt - self.inf_pulse) * self.um_per_step - target_exp).abs();
                let p_fl_end = 1.0 - gauss_band_prob(q_err, self.r_fl_um, sub_sd);
                if p_fl_end <= p_fl_max {
                    if via.is_none() && tgt == self.last_cmd_pulse {
                        return AfCommand::Finish(AfStatus::Locked);
                    }
                    return AfCommand::MoveAndFinish {
                        via_pulse: via,
                        target_pulse: tgt,
                        max_pps,
                        status: AfStatus::Locked,
                    };
                }
            }
            return AfCommand::Finish(AfStatus::SnapFallback);
        }

        // 4. Phase-guided trajectory & coadd scheduling (`MaskedPixel1D`, `DualPixel`, `QuadPd`).
        if pex.valid {
            // Fixed-point velocity lead across actual actuator move time + shutter lag.
            let mut move_ms = 0.0f64;
            let mut lead_z = target_exp;
            for _ in 0..3 {
                let dp_est = ((lead_z - cur_z).abs() / self.um_per_step).round() as u32;
                move_ms = if dp_est == 0 {
                    0.0
                } else {
                    self.profile.actuator().drive_time_ms(dp_est, max_pps)
                };
                lead_z = (target_now + v * (post_read_lag_ms + move_ms))
                    .clamp(self.posterior.z_min_um(), self.posterior.z_max_um());
            }
            let dz = lead_z - cur_z;
            let adz = dz.abs();
            let sub_sd = sub_sd_opt.unwrap_or(s.local_sigma_um);

            // Low-SNR phase: coadd frames when posterior `sub_sd > 0.48 * r_crit` near target,
            // reaching sub-CoC precision without wasted actuator reversals.
            if self.cfg.levers.eig_flyby_schedule
                && sub_sd > (0.56 - 0.14 * a) * self.r_crit_um
                && adz <= 1.8 * pex.sigma_um.max(self.r_crit_um)
                && self.wait_count < 2 + u8::from(a >= 0.45)
                && obs.timestamp_ms + 3.0 * obs.frame_dt_ms < cam_budget_ms
            {
                let ratio = (sub_sd / ((0.40 - 0.08 * a) * self.r_crit_um).max(0.8)).powi(2);
                let k = (ratio.ceil() as u8).clamp(2, if self.cfg.low_power { 3 } else { 4 });
                self.wait_count = self.wait_count.saturating_add(1);
                return AfCommand::Capture { frames: k };
            }

            // Always seat final `Near` flank on steppers with backlash so ±4p DR backlash cancels
            // identically to zero; zero-lash VCM/Linear drives (`lash_nom() == 0`) issue zero `via`!
            let want_seat = self.lash_nom() > 0 && (dz < 0.0 || self.seated_flank <= 0);
            let (via, tgt) = self.plan_move_to_z(lead_z, want_seat);
            let land_opt = self.predict_landing_opt_pulse(via, tgt);
            let land_z = f64::from(land_opt - self.inf_pulse) * self.um_per_step;
            let q_err = (land_z - lead_z).abs();
            let slope_rem = if self.gain_adapted { 0.035 } else { 0.095 };
            let post_sd = sub_sd
                .hypot(slope_rem * adz)
                .hypot(v_sd * (post_read_lag_ms + move_ms))
                .max(0.4);
            let p_crit_post = gauss_band_prob(q_err, self.r_crit_um, post_sd);
            let p_fl_post = 1.0 - gauss_band_prob(q_err, self.r_fl_um, post_sd);
            let motion_ok = self.phase_hits >= 2 || a < 0.25;
            let step_ok = self.phase_hits >= 2
                && q_err <= 0.52 * self.um_per_step
                && post_sd <= (0.55 - 0.16 * a) * self.r_crit_um
                && p_fl_post <= (p_fl_max * 1.4).max(0.018);
            if motion_ok
                && (allow_direct || self.slew_count >= 1 || self.wait_count >= 1)
                && !pex.periodic_alias
                && ((p_crit_post >= p_req && p_fl_post <= p_fl_max) || step_ok)
            {
                if via.is_none() && tgt == self.last_cmd_pulse {
                    return AfCommand::Finish(AfStatus::Locked);
                }
                return AfCommand::MoveAndFinish {
                    via_pulse: via,
                    target_pulse: tgt,
                    max_pps,
                    status: AfStatus::Locked,
                };
            }

            // Otherwise slew onto `Near` flank + capture 1 verification frame (measuring target
            // velocity, calibrating DR slope, and landing within `r_crit` so verify locks cleanly).
            let slew_z = (target_now + v * (move_ms + obs.frame_dt_ms))
                .clamp(self.posterior.z_min_um(), self.posterior.z_max_um());
            let need_seat = self.lash_nom() > 0 && (slew_z < cur_z || self.seated_flank <= 0);
            let (s_via, s_tgt) = self.plan_move_to_z(slew_z, need_seat);
            self.slew_count = self.slew_count.saturating_add(1);
            if s_via.is_none() && s_tgt == self.last_cmd_pulse {
                if self.wait_count < 3 {
                    self.wait_count = self.wait_count.saturating_add(1);
                    let k = if sub_sd > 0.55 * self.r_crit_um { 2 } else { 1 };
                    return AfCommand::Capture { frames: k };
                }
                if p_fl_post <= p_fl_max {
                    return AfCommand::Finish(AfStatus::Locked);
                }
                return AfCommand::Finish(AfStatus::SnapFallback);
            }
            return self.emit_af_move(s_via, s_tgt, max_pps, false);
        }

        // 5. Pure dual-band DfD / EIG CDAF trajectory (`PhaseDetectSpec::None` e.g. `ref_compact_cdaf`,
        //    1D-blind `HorizontalTexture`, and sub-`min_ev` low-light): uses analytic 2-point
        //    Gaussian DfD jump inside the wide `w_lo` capture basin + max-stride flyby outside!
        if self.conj.is_some() {
            if let Some(bcmd) =
                self.try_conj_bracket_single_rate(obs, cur_z, pex.valid, cam_budget_ms)
            {
                return bcmd;
            }
        }
        let next_z = if let Some((zp, _zsig, hi_confirmed, _flk)) = cdaf_dfd {
            let w_hi = if self.cdaf_len > 0 {
                self.cdaf_hist[self.cdaf_len - 1].w_hi_um.max(12.0)
            } else {
                32.0
            };
            let plus = zp + 0.65 * w_hi;
            let minus = (zp - 0.65 * w_hi).max(self.posterior.z_min_um());
            if !self.visited_within(zp, 0.35 * w_hi) {
                zp
            } else if !hi_confirmed || !self.visited_within(plus, 0.30 * w_hi) {
                if plus <= self.posterior.z_max_um() && !self.visited_within(plus, 0.30 * w_hi) {
                    plus
                } else if !self.visited_within(minus, 0.30 * w_hi) {
                    minus
                } else {
                    self.choose_cdaf_flanking_probe(cur_z)
                        .unwrap_or_else(|| self.choose_profile_cdaf_probe(cur_z, &s))
                }
            } else if !self.visited_within(minus, 0.30 * w_hi) {
                minus
            } else {
                self.choose_cdaf_flanking_probe(cur_z)
                    .unwrap_or_else(|| self.choose_profile_cdaf_probe(cur_z, &s))
            }
        } else {
            self.choose_profile_cdaf_probe(cur_z, &s)
        };
        let seat_cdaf =
            self.lash_nom() > 0 && cdaf_dfd.is_some() && (next_z < cur_z || self.seated_flank <= 0);
        let (mut via, mut tgt) = self.plan_move_to_z(next_z, seat_cdaf);
        let scan_pps = if self.cfg.levers.eig_flyby_schedule && !self.cfg.low_power {
            max_pps
        } else {
            self.scan_sps()
        };
        self.slew_count = self.slew_count.saturating_add(1);
        if via.is_none() && tgt == self.last_cmd_pulse {
            if s.peak_llr_nats >= min_llr && s.mass_outside_fl <= p_fl_max {
                return AfCommand::Finish(AfStatus::Locked);
            }
            if obs.timestamp_ms + 1.5 * obs.frame_dt_ms < cam_budget_ms && self.step_idx < 30 {
                if let Some(fz) = self.choose_cdaf_flanking_probe(cur_z) {
                    let seat_fl = self.lash_nom() > 0 && (fz < cur_z || self.seated_flank <= 0);
                    let (fv, ft) = self.plan_move_to_z(fz, seat_fl);
                    if fv.is_some() || ft != self.last_cmd_pulse {
                        via = fv;
                        tgt = ft;
                    }
                }
            }
            if via.is_none() && tgt == self.last_cmd_pulse {
                return AfCommand::Finish(AfStatus::SnapFallback);
            }
        }
        self.emit_af_move(via, tgt, scan_pps, true)
    }
}

impl BayesAfController {
    fn emit_af_move(
        &mut self,
        via: Option<i32>,
        target_pulse: i32,
        max_pps: u16,
        flyby: bool,
    ) -> AfCommand {
        let tgt = self.clamp_cmd_pulse(target_pulse);
        if let Some(vp) = via {
            let v = self.clamp_cmd_pulse(vp);
            if v != self.last_cmd_pulse && v != tgt {
                // Advance internal Prandtl-Ishlinskii backlash state through the intermediate
                // pullback `v` so the subsequent `sync_pose(tgt, Near)` tracks the second leg!
                let via_dir = if v > self.last_cmd_pulse {
                    MotorDir::Near
                } else {
                    MotorDir::Far
                };
                self.sync_pose(v, via_dir);
                return AfCommand::MoveVia {
                    via_pulse: v,
                    target_pulse: tgt,
                    max_pps,
                };
            }
        }
        AfCommand::MoveTo {
            target_pulse: tgt,
            max_pps,
            flyby,
        }
    }
}
