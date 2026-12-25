use crate::cdaf2d::{
    coarse_tile_status, fit_masked_peak, insert_sorted, masked_peak_snr, select_near_tile_cluster,
    Cdaf2dPoint, ClusterParams, PeakFitParams, ALL_TILES_MASK,
};
#[cfg(not(feature = "std"))]
use crate::math::FloatExt;
use crate::profile::{CameraProfile, OperatingKnob, OperatingMode};
use crate::profiles::RICOH_GR4;
use crate::types::{
    plan_canonical_near_via, AfCommand, AfController, AfFrameRateTier, AfObservation, AfStatus,
    ControllerContext, FocusLimiter, MotorDir, PdafZoneSample,
    NOMINAL_CDAF_SIGMA_HI_UM as CDAF_SIGMA_HI_UM, NOMINAL_CDAF_SIGMA_LO_UM as CDAF_SIGMA_LO_UM,
};
use alloc::collections::VecDeque;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

fn default_ctx() -> ControllerContext {
    ControllerContext::new(&RICOH_GR4)
}

/// Estimates open-loop optical pulse from `commanded_pulse`, `motor_dir`, and nominal backlash.
fn nominal_optical_pulse(obs: &AfObservation, nominal_lash: u16) -> i32 {
    match obs.motor_dir {
        MotorDir::Near => obs.commanded_pulse,
        MotorDir::Far => obs.commanded_pulse + i32::from(nominal_lash),
    }
}

#[inline]
fn nominal_lash_u16(act: &crate::ActuatorSpec) -> u16 {
    act.nominal_backlash_steps_i32()
        .clamp(0, i32::from(u16::MAX)) as u16
}

/// Converts a desired optical pulse into a 1-leg motor target with nominal backlash compensation
/// (no 2-rev canonical-flank seating, so unknown drift `ε_B` remains uncancelled).
fn one_leg_nominal_motor_target(
    ctx: &ControllerContext,
    obs: &AfObservation,
    desired_opt_pulse: i32,
) -> i32 {
    let lash_u16 = nominal_lash_u16(ctx.profile.actuator());
    let lash = i32::from(lash_u16);
    let cur_opt = nominal_optical_pulse(obs, lash_u16);
    let raw = if desired_opt_pulse > cur_opt {
        desired_opt_pulse
    } else if desired_opt_pulse < cur_opt {
        desired_opt_pulse - lash
    } else {
        obs.commanded_pulse
    };
    ctx.profile.actuator().clamp_pos(raw)
}

// =============================================================================
// Stock-modeled Ricoh GR controller (baseline)
// =============================================================================

#[derive(Debug, Clone, Copy)]
enum StockPhase {
    Init,
    FineConfirm {
        dir: i32,
        step_pulses: i32,
        prev_fv: f64,
        best_opt: i32,
        iter: u32,
        flipped: bool,
    },
    FullSweep {
        best_fv: f64,
        best_opt: i32,
        drops: u32,
        step_pulses: i32,
        max_opt: i32,
    },
}

/// Baseline controller modeling stock Ricoh GR `AfArbitrate` (`Zaf` -> mandatory `Caf` wobble):
/// - Single-frame PDAF using the stock `480/69` dual-L/R contrast gate and raw contrast-argmax
///   zone selection (no `pkr` alias gate, no specular clipping mask, no foreground clustering).
/// - Undamped `α = 1.0` jump + 1-leg nominal backlash compensation (leaves `ε_B` residual).
/// - Mandatory terminal CDAF hill-climb + 1-step reversal even on high-confidence PDAF.
/// - No default `SwFocusLimiter`, no gyro CDAF veto, no reciprocal-defocus shutter-lag lead,
///   and no Smart Snap fallback on failure (returns `AfStatus::Failed`).
/// - Uses each model's actual `CafTable` `confirm_steps` / `contrast_thr` / `defoc_cap` ratios
///   so GR IV's tighter stock low-light CAF tuning is faithfully reflected.
#[derive(Debug, Clone)]
pub struct BaselineAfController {
    ctx: ControllerContext,
    phase: StockPhase,
}

impl Default for BaselineAfController {
    fn default() -> Self {
        Self {
            ctx: default_ctx(),
            phase: StockPhase::Init,
        }
    }
}

impl BaselineAfController {
    pub fn new() -> Self {
        Self::default()
    }

    fn pick_stock_pdaf<'a>(&self, obs: &'a AfObservation) -> Option<&'a PdafZoneSample> {
        let gate = self
            .ctx
            .profile
            .phase_detect()
            .array()?
            .contrast_gate_primary; // 480 / 69 ≈ 6.96
        obs.pdaf_zones
            .iter()
            .filter(|z| {
                z.in_pdaf_region
                    && z.contrast_l >= gate
                    && z.contrast_r >= gate
                    && z.confidence >= 0.45
                    && z.sigma_um <= 32.0
            })
            .max_by(|a, b| {
                let ca = a.contrast_l.min(a.contrast_r);
                let cb = b.contrast_l.min(b.contrast_r);
                ca.total_cmp(&cb)
            })
    }

    fn start_full_sweep(&mut self, obs: &AfObservation) -> AfCommand {
        let tier = AfFrameRateTier::from_ev(obs.ev);
        let row = tier.caf_row();
        // GR IV's smaller defoc_cap trims worst-case sweep excursion in dim light.
        let cap_ratio =
            (self.ctx.profile.contrast_scan().defoc_cap_um[row] / 9200.0).clamp(0.35, 1.0);
        let full_max = self.ctx.profile.actuator().pos_max_steps.max(1);
        let max_opt = if self.ctx.macro_mode {
            full_max
        } else {
            ((full_max as f64) * cap_ratio).round() as i32
        }
        .clamp(40.min(full_max), full_max);
        let step_pulses = ((70.0 / self.ctx.um_per_pulse).round() as i32).max(3);
        let cur_opt = nominal_optical_pulse(obs, nominal_lash_u16(self.ctx.profile.actuator()));
        self.phase = StockPhase::FullSweep {
            best_fv: -1.0,
            best_opt: 0,
            drops: 0,
            step_pulses,
            max_opt,
        };
        let start_target = if cur_opt > step_pulses {
            0
        } else {
            step_pulses
        };
        AfCommand::MoveTo {
            target_pulse: one_leg_nominal_motor_target(&self.ctx, obs, start_target),
            max_pps: self.ctx.profile.actuator().max_velocity_sps,
            flyby: true,
        }
    }
}

impl AfController for BaselineAfController {
    fn name(&self) -> &str {
        "stock"
    }

    fn reset(&mut self, ctx: &ControllerContext) {
        self.ctx = *ctx;
        self.phase = StockPhase::Init;
    }

    fn step(&mut self, obs: &AfObservation) -> AfCommand {
        let lens = self.ctx.profile.actuator();
        let cur_opt = nominal_optical_pulse(obs, nominal_lash_u16(lens));
        let timeout_ms = if self.ctx.macro_mode { 1800.0 } else { 1200.0 };
        if obs.timestamp_ms >= timeout_ms {
            return AfCommand::Finish(AfStatus::Failed);
        }

        match self.phase {
            StockPhase::Init => {
                if let Some(z) = self.pick_stock_pdaf(obs) {
                    let dp = (z.phase_defocus_um / self.ctx.um_per_pulse).round() as i32;
                    let tgt_opt = (cur_opt + dp).clamp(0, lens.pos_max_steps);
                    let step_pulses = ((24.0 / self.ctx.um_per_pulse).round() as i32).max(2);
                    self.phase = StockPhase::FineConfirm {
                        dir: 1,
                        step_pulses,
                        prev_fv: -1.0,
                        best_opt: tgt_opt,
                        iter: 0,
                        flipped: false,
                    };
                    AfCommand::MoveTo {
                        target_pulse: one_leg_nominal_motor_target(&self.ctx, obs, tgt_opt),
                        max_pps: lens.max_velocity_sps,
                        flyby: false,
                    }
                } else {
                    self.start_full_sweep(obs)
                }
            }
            StockPhase::FineConfirm {
                mut dir,
                step_pulses,
                mut prev_fv,
                mut best_opt,
                iter,
                mut flipped,
            } => {
                let fv = obs.cdaf.fv_hi;
                if prev_fv < 0.0 {
                    prev_fv = fv;
                    best_opt = cur_opt;
                } else if fv < prev_fv * 0.96 {
                    if iter == 1 && !flipped {
                        dir = -dir;
                        flipped = true;
                    } else {
                        let target_pulse = one_leg_nominal_motor_target(&self.ctx, obs, best_opt);
                        return AfCommand::MoveAndFinish {
                            via_pulse: None,
                            target_pulse,
                            max_pps: lens.scan_velocity_sps,
                            status: AfStatus::Locked,
                        };
                    }
                } else if fv > prev_fv {
                    prev_fv = fv;
                    best_opt = cur_opt;
                }

                if iter >= 10 {
                    return AfCommand::Finish(AfStatus::Failed);
                }
                let next_opt = (cur_opt + dir * step_pulses).clamp(0, lens.pos_max_steps);
                self.phase = StockPhase::FineConfirm {
                    dir,
                    step_pulses,
                    prev_fv,
                    best_opt,
                    iter: iter + 1,
                    flipped,
                };
                AfCommand::MoveTo {
                    target_pulse: one_leg_nominal_motor_target(&self.ctx, obs, next_opt),
                    max_pps: lens.scan_velocity_sps,
                    flyby: false,
                }
            }
            StockPhase::FullSweep {
                mut best_fv,
                mut best_opt,
                mut drops,
                step_pulses,
                max_opt,
            } => {
                let tier = AfFrameRateTier::from_ev(obs.ev);
                let row = tier.caf_row();
                // GR III/IIIx confirm_steps drops to 9-10 in dim light -> weaker noise gate;
                // GR IV keeps 18-19 -> stricter noise gate.
                let confirm = f64::from(self.ctx.profile.contrast_scan().confirm_steps[row]);
                let min_ratio = 1.10 + 0.015 * confirm;
                let fv = 0.65 * obs.cdaf.fv_hi + 0.35 * obs.cdaf.fv_lo;
                if fv > best_fv * 1.03 {
                    best_fv = fv;
                    best_opt = cur_opt;
                    drops = 0;
                } else if best_fv > 0.0 && fv < best_fv * 0.88 {
                    drops += 1;
                    if drops >= 2 && best_fv > obs.cdaf.noise_floor_est * min_ratio {
                        let target_pulse = one_leg_nominal_motor_target(&self.ctx, obs, best_opt);
                        return AfCommand::MoveAndFinish {
                            via_pulse: None,
                            target_pulse,
                            max_pps: lens.scan_velocity_sps,
                            status: AfStatus::Locked,
                        };
                    }
                }
                if cur_opt >= max_opt {
                    return AfCommand::Finish(AfStatus::Failed);
                }
                let next_opt = (cur_opt + step_pulses).min(max_opt);
                self.phase = StockPhase::FullSweep {
                    best_fv,
                    best_opt,
                    drops,
                    step_pulses,
                    max_opt,
                };
                AfCommand::MoveTo {
                    target_pulse: one_leg_nominal_motor_target(&self.ctx, obs, next_opt),
                    max_pps: lens.scan_velocity_sps,
                    flyby: true,
                }
            }
        }
    }
}

// =============================================================================
// Candidate hybrid AF controller
// =============================================================================

/// Tunable parameters for [`HybridAfController`], always clamped to verified physical bounds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HybridAfParams {
    /// Under-damped first-jump gain factor in `[0.55, 0.96]`.
    pub alpha1: f64,
    /// Minimum PDAF peak-to-second-peak uniqueness ratio (`pkr`) to reject periodic aliasing.
    pub min_pkr: f64,
    /// Minimum horizontal-gradient ratio (`hv_ratio`) to accept 1D PDAF.
    pub min_hv_ratio: f64,
    /// Maximum zone clipped-pixel fraction before masking out specular/neon zones.
    pub max_clipped_frac: f64,
    /// Maximum fused PDAF `sigma_um` for direct zero-wobble PDAF lock (in units of `δz'_crit`).
    pub pdaf_lock_sigma_dof: f64,
    /// Saturating-SNR foreground-priority weight `λ_fg`.
    pub fg_lambda: f64,
    /// Extra pullback margin (pulses) beyond nominal backlash for 2-rev canonical-flank seating.
    pub seat_margin_pulses: i32,
    /// Rotational gyro smear threshold (px) above which a CDAF sample is vetoed.
    pub gyro_veto_px: f64,
    /// Minimum noise-subtracted CDAF peak SNR to emit green-box `AfStatus::Locked`.
    pub cdaf_min_peak_snr: f64,
    /// CDAF fine fly-by step size in units of `δz'_crit`.
    pub cdaf_step_dof: f64,
    /// Software focus limiter preset (auto-overridden when `macro_mode == true`).
    pub limiter: FocusLimiter,
    /// Search time budget (ms) before bounded Smart Snap fallback (non-macro).
    pub budget_ms: f64,
    /// Requested slew speed (pps) — always clamped to `<= profile.actuator().max_velocity_sps`.
    pub slew_pps: u16,
    /// Requested CDAF scan speed (pps) — always clamped to `<= profile.actuator().scan_velocity_sps`.
    pub scan_pps: u16,
    /// Enable honest amber Smart Snap fallback on low-contrast/timeout instead of red fail.
    pub smart_snap: bool,
}

impl HybridAfParams {
    pub fn for_profile(profile: &CameraProfile) -> Self {
        Self {
            alpha1: 0.84,
            min_pkr: 0.22,
            min_hv_ratio: 0.12,
            max_clipped_frac: 0.15,
            pdaf_lock_sigma_dof: 0.65,
            fg_lambda: 0.35,
            seat_margin_pulses: if profile.actuator().requires_anti_backlash() {
                6
            } else {
                0
            },
            gyro_veto_px: 1.8,
            cdaf_min_peak_snr: 8.0,
            cdaf_step_dof: 1.15,
            limiter: FocusLimiter::Street,
            budget_ms: 480.0,
            slew_pps: profile.actuator().max_velocity_sps,
            scan_pps: profile.actuator().scan_velocity_sps,
            smart_snap: true,
        }
    }

    /// Clamps every parameter to safe, physically valid bounds for `profile`.
    pub fn clamped_for(mut self, profile: &CameraProfile) -> Self {
        let act = profile.actuator();
        let min_seat = if act.requires_anti_backlash() { 2 } else { 0 };
        let max_slew = act.max_velocity_sps.max(1);
        let max_scan = act.scan_velocity_sps.max(1);
        self.alpha1 = self.alpha1.clamp(0.55, 0.96);
        self.min_pkr = self.min_pkr.clamp(0.18, 0.45);
        self.min_hv_ratio = self.min_hv_ratio.clamp(0.10, 0.35);
        self.max_clipped_frac = self.max_clipped_frac.clamp(0.05, 0.25);
        self.pdaf_lock_sigma_dof = self.pdaf_lock_sigma_dof.clamp(0.35, 1.10);
        self.fg_lambda = self.fg_lambda.clamp(0.05, 1.0);
        self.seat_margin_pulses = self.seat_margin_pulses.clamp(min_seat, 16);
        self.gyro_veto_px = self.gyro_veto_px.clamp(1.0, 4.5);
        self.cdaf_min_peak_snr = self.cdaf_min_peak_snr.clamp(6.0, 18.0);
        self.cdaf_step_dof = self.cdaf_step_dof.clamp(0.8, 2.0);
        self.budget_ms = self.budget_ms.clamp(220.0, 900.0);
        self.slew_pps = self.slew_pps.clamp(500.min(max_slew), max_slew);
        self.scan_pps = self.scan_pps.clamp(500.min(max_scan), max_scan);
        self
    }
}

#[derive(Debug, Clone, Copy)]
struct FusedPdaf {
    defocus_um: f64,
    sigma_um: f64,
    pkr: f64,
    n_zones: usize,
    ok: bool,
    worth_coadd: bool,
    subject_filtered: bool,
}

#[derive(Debug, Clone, Copy)]
struct CdafPoint {
    pulse: i32,
    z_um: f64,
    sig_hi: f64,
    sig_lo: f64,
    use_lo: bool,
}

#[derive(Debug, Clone, Copy)]
enum CandPhase {
    Init {
        coadded: bool,
    },
    PdafRefine {
        coadded: bool,
        attempts: u8,
    },
    /// First DfD sample after seating inside the focus-limiter window on the `Near` flank.
    DfdProbeA {
        retries: u8,
        recheck_pdaf: bool,
    },
    /// Second DfD sample separated by a DoF-scaled step on the `Near` flank.
    DfdProbeB {
        a: CdafPoint,
        retries: u8,
    },
    /// Unidirectional `Near`-flank CDAF fly-by scan collecting 3-pt log-Gaussian brackets.
    CdafScan {
        step_pulses: i32,
        max_pulse: i32,
        retries: u8,
        coarse: bool,
    },
    /// 2D multi-tile monotonic `Near`-flank coarse CDAF sweep (when `CdafDetail` is present).
    Cdaf2dCoarse {
        start_pulse: i32,
        step_pulses: i32,
        primary_max: i32,
        max_pulse: i32,
        allow_pdaf_handoff: bool,
        can_fallback_far: bool,
        retries: u8,
    },
    /// 2D multi-tile monotonic `Near`-flank fine bracket over the selected near-subject tile mask.
    Cdaf2dFine {
        mask: u16,
        win_lo: i32,
        win_hi: i32,
        step_pulses: i32,
        retries: u8,
    },
}

/// Running 2D CDAF signal-envelope tracker (includes `Far`-flank initial probe for fast
/// noise-floor bailout and cold-start far-fallback decisions without polluting `Near`-flank fits).
#[derive(Debug, Clone, Copy)]
struct Cdaf2dProbeStats {
    probes: u8,
    max_lo_snr: f64,
    max_hi_snr: f64,
    max_tile_snr: f64,
    min_z_um: f64,
    max_z_um: f64,
    init_z_um: f64,
    init_tile_lo: [f64; 9],
    has_init_tiles: bool,
}

impl Default for Cdaf2dProbeStats {
    fn default() -> Self {
        Self {
            probes: 0,
            max_lo_snr: 0.0,
            max_hi_snr: 0.0,
            max_tile_snr: 0.0,
            min_z_um: f64::INFINITY,
            max_z_um: f64::NEG_INFINITY,
            init_z_um: 0.0,
            init_tile_lo: [0.0; 9],
            has_init_tiles: false,
        }
    }
}

impl Cdaf2dProbeStats {
    fn record(&mut self, obs: &AfObservation, pt: &Cdaf2dPoint, z_est_um: f64, is_init: bool) {
        if let Some(d) = obs.cdaf.detail.as_ref() {
            let lo_snr =
                (obs.cdaf.fv_lo - d.noise_floor_lo_est).max(0.0) / d.noise_sd_lo_est.max(1e-12);
            let hi_snr =
                (obs.cdaf.fv_hi - obs.cdaf.noise_floor_est).max(0.0) / d.noise_sd_hi_est.max(1e-12);
            self.max_lo_snr = self.max_lo_snr.max(lo_snr);
            self.max_hi_snr = self.max_hi_snr.max(hi_snr);
            for t in 0..9 {
                let ts = (pt.tile_lo[t] / pt.tile_sd_lo[t]).max(pt.tile_hi[t] / pt.tile_sd_hi[t]);
                self.max_tile_snr = self.max_tile_snr.max(ts);
            }
        }
        self.probes = self.probes.saturating_add(1);
        self.min_z_um = self.min_z_um.min(z_est_um);
        self.max_z_um = self.max_z_um.max(z_est_um);
        if is_init {
            self.init_z_um = z_est_um;
            self.init_tile_lo = pt.tile_lo;
            self.has_init_tiles = true;
        }
    }

    fn span_um(&self) -> f64 {
        if self.probes < 2 {
            0.0
        } else {
            (self.max_z_um - self.min_z_um).max(0.0)
        }
    }

    /// True if at least one tile in `mask` had clearly higher low-band contrast at the closer
    /// `init_z_um` than at `pt` (indicating a possible nearer foreground plane beyond `pt`).
    fn init_has_stronger_near_tile(&self, pt: &Cdaf2dPoint, mask: u16) -> bool {
        if !self.has_init_tiles || self.init_z_um <= pt.z_um + 40.0 {
            return false;
        }
        (0..9).any(|t| {
            if (mask & (1 << t)) == 0 {
                return false;
            }
            let iv = self.init_tile_lo[t];
            let cv = pt.tile_lo[t];
            iv > cv * 1.15 && (iv - cv) > 2.5 * pt.tile_sd_lo[t]
        })
    }
}

/// Candidate hybrid AF controller combining:
/// - Specular-masked, `hv_ratio`- and `pkr`-gated multi-zone PDAF with saturating-SNR
///   closest-subject clustering (`U(g)`) and adaptive `K = 4` temporal co-adding.
/// - Reciprocal-defocus (`u = 1/z'`) weighted-regression axial predictor with `3.2σ` motion gate
///   and leaf-shutter-lag lead.
/// - Under-damped unidirectional first jump + 2-reversal canonical `Near`-flank seating
///   (eliminating both nominal backlash and unknown drift `ε_B`).
/// - `SwFocusLimiter` (with automatic `macro_mode` override), SR-gyro CDAF sample veto,
///   2-frame dual-band DfD log-slope jump + DoF-scaled 3-point log-Gaussian peak fit.
/// - Bounded honest amber Smart Snap fallback (`AfStatus::SnapFallback`).
#[derive(Debug, Clone)]
pub struct HybridAfController {
    base_params: HybridAfParams,
    pre_applied_knob: Option<OperatingKnob>,
    params: HybridAfParams,
    ctx: ControllerContext,
    phase: CandPhase,
    /// Bounded ring buffer of `(t_ms, z_est_um, sigma_um)` for reciprocal-defocus velocity prediction.
    z_ring: VecDeque<(f64, f64, f64)>,
    /// Collected CDAF samples along the current monotonic `Near`-flank scan.
    scan_pts: Vec<CdafPoint>,
    /// Collected 2D 3x3 multi-tile CDAF samples sorted by `pulse` (populated lazily on 2D `STAT`).
    scan_2d: Vec<Cdaf2dPoint>,
    /// Running 2D CDAF signal envelope across probes (including initial `Far`-flank frame).
    probe_2d: Cdaf2dProbeStats,
    /// Whether the controller has verified the lens is seated on the canonical `Near` flank.
    on_near_flank: bool,
}

impl HybridAfController {
    pub fn new(params: HybridAfParams) -> Self {
        Self {
            base_params: params,
            pre_applied_knob: None,
            params,
            ctx: default_ctx(),
            phase: CandPhase::Init { coadded: false },
            z_ring: VecDeque::with_capacity(Self::Z_RING_CAP),
            scan_pts: Vec::with_capacity(32),
            scan_2d: Vec::new(),
            probe_2d: Cdaf2dProbeStats::default(),
            on_near_flank: true,
        }
    }

    pub const fn params(&self) -> &HybridAfParams {
        &self.params
    }

    fn dz_crit(&self) -> f64 {
        self.ctx
            .profile
            .lens
            .half_dof_um(self.ctx.aperture_f, self.ctx.profile.lens.coc_limit_um)
    }

    fn limiter_pulses(&self) -> (i32, i32) {
        let (lo_um, hi_um) = self
            .params
            .limiter
            .bounds_um(&self.ctx.profile, self.ctx.macro_mode);
        let max_p = self.ctx.profile.actuator().pos_max_steps;
        let lo = ((lo_um / self.ctx.um_per_pulse).floor() as i32).clamp(0, max_p);
        let hi = ((hi_um / self.ctx.um_per_pulse).ceil() as i32).clamp(lo, max_p);
        (lo, hi)
    }

    fn est_optical_um(&self, obs: &AfObservation) -> f64 {
        let p = if self.on_near_flank && obs.motor_dir == MotorDir::Near {
            obs.commanded_pulse
        } else {
            nominal_optical_pulse(obs, nominal_lash_u16(self.ctx.profile.actuator()))
        };
        f64::from(p) * self.ctx.um_per_pulse
    }

    fn move_canonical(
        &mut self,
        obs: &AfObservation,
        target_opt: i32,
        pps: u16,
        flyby: bool,
    ) -> AfCommand {
        let lens = self.ctx.profile.actuator();
        let target = lens.clamp_pos(target_opt);
        let pps = lens.clamp_velocity_sps(pps);
        let via = plan_canonical_near_via(
            lens,
            obs.commanded_pulse,
            obs.motor_dir,
            target,
            self.params.seat_margin_pulses,
        );
        self.on_near_flank = true;
        match via {
            Some(v) => AfCommand::MoveVia {
                via_pulse: v,
                target_pulse: target,
                max_pps: pps,
            },
            None => AfCommand::MoveTo {
                target_pulse: target,
                max_pps: pps,
                flyby,
            },
        }
    }

    fn finish_canonical(
        &mut self,
        obs: &AfObservation,
        target_opt: i32,
        pps: u16,
        status: AfStatus,
    ) -> AfCommand {
        let lens = self.ctx.profile.actuator();
        let target = lens.clamp_pos(target_opt);
        let pps = lens.clamp_velocity_sps(pps);
        let via = plan_canonical_near_via(
            lens,
            obs.commanded_pulse,
            obs.motor_dir,
            target,
            self.params.seat_margin_pulses,
        );
        self.on_near_flank = true;
        if via.is_none() && target == obs.commanded_pulse {
            AfCommand::Finish(status)
        } else {
            AfCommand::MoveAndFinish {
                via_pulse: via,
                target_pulse: target,
                max_pps: pps,
                status,
            }
        }
    }

    fn smart_snap_or_fail(&mut self, obs: &AfObservation) -> AfCommand {
        if !self.params.smart_snap || self.ctx.macro_mode {
            return AfCommand::Finish(AfStatus::Failed);
        }
        let h_std = self
            .ctx
            .profile
            .lens
            .hyperfocal_m(self.ctx.aperture_f, self.ctx.profile.lens.coc_standard_um);
        let s_snap = self.ctx.snap_distance_m.min(h_std);
        let z_snap = self.ctx.profile.lens.extension_um(s_snap);
        let (lo, hi) = self.limiter_pulses();
        let snap_p = ((z_snap / self.ctx.um_per_pulse).round() as i32).clamp(lo, hi);
        self.finish_canonical(obs, snap_p, self.params.slew_pps, AfStatus::SnapFallback)
    }

    /// Multi-zone PDAF fusion with specular mask, `hv_ratio`/`pkr` gating, and saturating-SNR
    /// closest-subject clustering.
    fn fuse_pdaf(&self, obs: &AfObservation) -> FusedPdaf {
        if !self.ctx.profile.phase_detect().is_present() {
            return FusedPdaf {
                defocus_um: 0.0,
                sigma_um: f64::INFINITY,
                pkr: 0.0,
                n_zones: 0,
                ok: false,
                subject_filtered: false,
                worth_coadd: false,
            };
        }
        let mut valid: [PdafZoneSample; 16] = [PdafZoneSample {
            zone_id: 0,
            in_pdaf_region: false,
            phase_defocus_um: 0.0,
            confidence: 0.0,
            contrast_l: 0.0,
            contrast_r: 0.0,
            sigma_um: 999.0,
            pkr: 0.0,
            hv_ratio: 0.0,
            clipped_fraction: 0.0,
            roi_weight: 0.0,
        }; 16];
        let mut n = 0usize;
        let mut marginal_count = 0usize;
        let min_c = if obs.coadded_frames > 1 { 4.8 } else { 5.2 };

        for &z in &obs.pdaf_zones {
            if !z.in_pdaf_region
                || z.hv_ratio < self.params.min_hv_ratio
                || z.clipped_fraction > self.params.max_clipped_frac
            {
                continue;
            }
            let c_min = z.contrast_l.min(z.contrast_r);
            if z.pkr >= self.params.min_pkr
                && c_min >= min_c
                && z.sigma_um <= 65.0
                && z.confidence >= 0.20
            {
                if n < valid.len() {
                    valid[n] = z;
                    n += 1;
                }
            } else if c_min >= 3.2 && z.sigma_um <= 130.0 && z.sigma_um >= 18.0 && z.pkr >= 0.08 {
                // Dim/noisy (not crisp periodic alias, which has low sigma_um & low pkr).
                marginal_count += 1;
            }
        }

        let is_2d = obs.cdaf.detail.is_some();
        if n == 0 {
            return FusedPdaf {
                defocus_um: 0.0,
                sigma_um: 999.0,
                pkr: 0.0,
                n_zones: 0,
                ok: false,
                worth_coadd: marginal_count >= 2,
                subject_filtered: false,
            };
        }

        // Apply optional Core 3 SubjectHint on 2D 3x3 subwindows (zone_id 0..9).
        // When `subject_hint` is absent, invalid, disjoint, or covers all 9 tiles,
        // `subj_mask == 0` and behavior is bit-identical to the unhinted path.
        let subj_mask = if is_2d {
            obs.subject_hint.map_or(0, |h| h.active_partial_mask())
        } else {
            0
        };
        let subj_weights = if subj_mask != 0 {
            obs.subject_hint.map_or([1.0; 9], |h| h.tile_weights_3x3())
        } else {
            [1.0; 9]
        };
        let mut subject_filtered = false;
        if subj_mask != 0 {
            let mut subj_valid = [valid[0]; 16];
            let mut ns = 0usize;
            for &z in &valid[..n] {
                if usize::from(z.zone_id) < 9 && (subj_mask & (1 << z.zone_id)) != 0 {
                    subj_valid[ns] = z;
                    ns += 1;
                }
            }
            let strong_single = ns == 1
                && subj_mask.count_ones() <= 4
                && subj_valid[0].confidence >= 0.55
                && subj_valid[0].pkr >= 0.30;
            if ns >= 2 || strong_single {
                valid[..ns].copy_from_slice(&subj_valid[..ns]);
                n = ns;
                subject_filtered = true;
            } else {
                // Suppress background-only PDAF lock while the hinted subject tiles are
                // defocused, weak, or outside the PDAF box; let CDAF sweep onto the subject (and
                // fall back to all-tile CDAF if the subject tiles are truly featureless).
                return FusedPdaf {
                    defocus_um: 0.0,
                    sigma_um: 999.0,
                    pkr: 0.0,
                    n_zones: 0,
                    ok: false,
                    worth_coadd: marginal_count >= 2,
                    subject_filtered: false,
                };
            }
        }

        // Sort by estimated defocus and group into 1D depth clusters.
        let slice = &mut valid[..n];
        slice.sort_by(|a, b| a.phase_defocus_um.total_cmp(&b.phase_defocus_um));

        let z_lens = self.est_optical_um(obs);
        let dz_crit = self.dz_crit();
        let cluster_gap = if is_2d { 1.6 * dz_crit } else { 65.0 };
        let z_cap = self
            .ctx
            .profile
            .lens
            .extension_um(if is_2d { 0.30 } else { 0.60 });
        let s0 = 4.0;

        let mut best_u = -1.0;
        let mut best_multi = false;
        let mut best = FusedPdaf {
            defocus_um: 0.0,
            sigma_um: 999.0,
            pkr: 0.0,
            n_zones: 0,
            ok: false,
            worth_coadd: marginal_count >= 2,
            subject_filtered,
        };

        let mut i = 0;
        while i < n {
            let mut j = i + 1;
            while j < n
                && (slice[j].phase_defocus_um - slice[j - 1].phase_defocus_um) <= cluster_gap
            {
                j += 1;
            }
            let cluster = &slice[i..j];
            let mut w_sum = 0.0;
            let mut d_sum = 0.0;
            let mut snr_sq = 0.0;
            let mut pos_sum = 0.0;
            let mut pkr_sum = 0.0;
            for z in cluster {
                let w = 1.0 / (z.sigma_um * z.sigma_um).max(4.0);
                w_sum += w;
                d_sum += w * z.phase_defocus_um;
                let snr = z.contrast_l.min(z.contrast_r);
                snr_sq += snr * snr;
                let tw = if subj_mask != 0 && usize::from(z.zone_id) < 9 {
                    subj_weights[usize::from(z.zone_id)]
                } else {
                    1.0
                };
                pos_sum += z.roi_weight * tw;
                pkr_sum += z.pkr;
            }
            let cnt = cluster.len();
            let d_hat = d_sum / w_sum;
            let mut sig_hat = (1.0 / w_sum).sqrt();
            if is_2d && cnt >= 2 {
                let mut var_d = 0.0;
                for z in cluster {
                    let dd = z.phase_defocus_um - d_hat;
                    var_d += dd * dd;
                }
                sig_hat = sig_hat.hypot((var_d / ((cnt * (cnt - 1)) as f64)).sqrt());
            }
            let s_g = snr_sq.sqrt();
            let z_g = (z_lens + d_hat).max(0.0);
            let w_pos = pos_sum / (cnt as f64);
            let sat = 1.0 - (-(s_g / s0).powi(2)).exp();
            let fg_boost = 1.0 + self.params.fg_lambda * (z_g.min(z_cap) / dz_crit);
            let count_gate = if cnt >= 2 || n == 1 { 1.0 } else { 0.35 };
            let u = sat * fg_boost * w_pos * count_gate;
            let count_ok = if is_2d {
                cnt >= 2
                    || (n == 1 && cluster[0].confidence >= 0.75 && cluster[0].pkr >= 0.35)
                    || (subject_filtered
                        && cnt == 1
                        && cluster[0].confidence >= 0.55
                        && cluster[0].pkr >= 0.30)
            } else {
                cnt >= 2 || n == 1
            };
            let is_multi = !is_2d || cnt >= 2;
            if (is_multi && !best_multi) || (is_multi == best_multi && u > best_u) {
                best_multi = is_multi;
                best_u = u;
                best = FusedPdaf {
                    defocus_um: d_hat,
                    sigma_um: sig_hat,
                    pkr: pkr_sum / (cnt as f64),
                    n_zones: cnt,
                    ok: sig_hat <= 38.0 && count_ok,
                    worth_coadd: sig_hat > self.params.pdaf_lock_sigma_dof * dz_crit
                        || marginal_count >= 2,
                    subject_filtered,
                };
            }
            i = j;
        }
        best
    }

    const Z_RING_CAP: usize = 8;

    fn push_z_sample(&mut self, t_ms: f64, z_um: f64, sigma_um: f64) {
        if self.z_ring.len() >= Self::Z_RING_CAP {
            self.z_ring.pop_front();
        }
        self.z_ring.push_back((t_ms, z_um, sigma_um));
    }

    /// Weighted linear regression in reciprocal defocus `u = 1/z'`.
    /// Returns predicted target `z'(t_target_ms)` with a `3.2σ` motion gate and `±160 µm` cap.
    fn predict_z_um(&self, fallback_z_um: f64, lead_ms: f64) -> f64 {
        if self.z_ring.len() < 3 {
            return fallback_z_um;
        }
        let mut sw = 0.0;
        let mut st = 0.0;
        let mut su = 0.0;
        for &(t_ms, z_um, sig_um) in &self.z_ring {
            let z = z_um.max(35.0);
            let u = 1.0 / z;
            let sig_u = sig_um / (z * z);
            let w = 1.0 / (sig_u * sig_u).max(1e-14);
            let t = t_ms * 1e-3;
            sw += w;
            st += w * t;
            su += w * u;
        }
        if sw <= 0.0 {
            return fallback_z_um;
        }
        let tm = st / sw;
        let um = su / sw;
        let mut sxx = 0.0;
        let mut sxy = 0.0;
        for &(t_ms, z_um, sig_um) in &self.z_ring {
            let z = z_um.max(35.0);
            let u = 1.0 / z;
            let sig_u = sig_um / (z * z);
            let w = 1.0 / (sig_u * sig_u).max(1e-14);
            let dt = t_ms * 1e-3 - tm;
            sxx += w * dt * dt;
            sxy += w * dt * (u - um);
        }
        if sxx <= 1e-12 {
            return fallback_z_um;
        }
        let u_dot = sxy / sxx;
        let mut sd_u_dot = (1.0 / sxx).sqrt();
        // Inflate slope uncertainty by reduced chi-squared when a cluster switch or K_pd step
        // breaks linearity (leaves genuine constant-velocity linear u(t) motion untouched).
        if self.z_ring.len() >= 4 {
            let mut chi2 = 0.0;
            for &(t_ms, z_um, sig_um) in &self.z_ring {
                let z = z_um.max(35.0);
                let u = 1.0 / z;
                let sig_u = sig_um / (z * z);
                let w = 1.0 / (sig_u * sig_u).max(1e-14);
                let r = (u - um) - u_dot * (t_ms * 1e-3 - tm);
                chi2 += w * r * r;
            }
            let red = chi2 / ((self.z_ring.len() - 2) as f64);
            if red > 1.0 {
                sd_u_dot *= red.sqrt();
            }
        }
        if u_dot.abs() / sd_u_dot <= 3.2 {
            return fallback_z_um;
        }
        let z_now = fallback_z_um.max(35.0);
        let u_now = 1.0 / z_now;
        let u_pred = (u_now + u_dot * (lead_ms * 1e-3)).max(1.0 / 4500.0);
        let z_pred = 1.0 / u_pred;
        let delta = (z_pred - fallback_z_um).clamp(-160.0, 160.0);
        fallback_z_um + delta
    }

    fn read_cdaf_point(&self, obs: &AfObservation, retries: u8) -> Result<CdafPoint, ()> {
        let smear = if self.ctx.profile.imu().present
            && obs.gyro_rad_s[0].is_finite()
            && obs.gyro_rad_s[1].is_finite()
        {
            obs.gyro_smear_px(self.ctx.profile.px_per_rad())
        } else {
            0.0
        };
        let use_lo = if smear > self.params.gyro_veto_px {
            if retries < 3 {
                return Err(());
            }
            // After 3 vetoed frames, fall back to shake-tolerant low-frequency band only if
            // smear is moderate (<= 5.0 px); otherwise reject the frame.
            if smear > 5.0 {
                return Err(());
            }
            true
        } else {
            false
        };
        let luma = obs.cdaf.luma.max(0.1);
        let nf = obs.cdaf.noise_floor_est;
        let sig_hi = (obs.cdaf.fv_hi / luma - nf).max(0.0);
        let sig_lo = (obs.cdaf.fv_lo / luma - nf).max(0.0);
        Ok(CdafPoint {
            pulse: obs.commanded_pulse,
            z_um: f64::from(obs.commanded_pulse) * self.ctx.um_per_pulse,
            sig_hi,
            sig_lo,
            use_lo,
        })
    }

    fn cdaf_noise_sd(&self, obs: &AfObservation) -> f64 {
        (0.08 * obs.cdaf.noise_floor_est).max(0.25)
    }

    fn ring_sigma(&self, obs: &AfObservation, p: FusedPdaf) -> f64 {
        if obs.cdaf.detail.is_some() {
            // Include systematic half-disc K_pd nonlinearity at large defocus so a lens jump
            // refining a static target is not mistaken for axial subject velocity.
            p.sigma_um
                .hypot(0.10 * p.defocus_um.abs())
                .max(0.20 * self.dz_crit())
        } else {
            p.sigma_um
        }
    }

    fn read_cdaf2d_point(&self, obs: &AfObservation, retries: u8) -> Result<Cdaf2dPoint, ()> {
        let d = obs.cdaf.detail.as_ref().ok_or(())?;
        let smear = if self.ctx.profile.imu().present
            && obs.gyro_rad_s[0].is_finite()
            && obs.gyro_rad_s[1].is_finite()
        {
            obs.gyro_smear_px(self.ctx.profile.px_per_rad())
        } else {
            0.0
        };
        let use_lo_only = if smear > self.params.gyro_veto_px {
            if retries < 3 || smear > 5.0 {
                return Err(());
            }
            true
        } else {
            false
        };
        Ok(Cdaf2dPoint::from_obs(
            obs,
            d,
            self.ctx.um_per_pulse,
            use_lo_only,
        ))
    }

    fn next_unsampled_pulse(&self, from: i32, step: i32, limit: i32) -> Option<i32> {
        let mut p = (from + step).min(limit);
        while p <= limit {
            if self.scan_2d.binary_search_by_key(&p, |x| x.pulse).is_err() {
                return Some(p);
            }
            if p >= limit {
                return None;
            }
            p = (p + step).min(limit);
        }
        None
    }

    fn cdaf2d_step_pulses(&self, cur_z_um: f64, frame_dt_ms: f64) -> i32 {
        let ap_scale = (self.ctx.aperture_f / 2.8).max(1.0);
        let dz_crit = self.dz_crit();
        let step_um = if frame_dt_ms <= 40.0 {
            if cur_z_um < 400.0 * ap_scale {
                // Fine-enough single-pass step across far/street/portrait to resolve ~50 um FG/BG
                // separation and 25..40 um outdoor subjects without a second fine-pass reversal pair.
                (1.9 * self.params.cdaf_step_dof * dz_crit).clamp(42.0 * ap_scale, 64.0 * ap_scale)
            } else if cur_z_um < 900.0 * ap_scale {
                150.0 * ap_scale
            } else {
                185.0 * ap_scale
            }
        } else if frame_dt_ms <= 80.0 {
            if cur_z_um < 40.0 * ap_scale {
                48.0 * ap_scale
            } else if cur_z_um < 550.0 * ap_scale {
                76.0 * ap_scale
            } else {
                135.0 * ap_scale
            }
        } else if cur_z_um < 450.0 * ap_scale {
            92.0 * ap_scale
        } else {
            135.0 * ap_scale
        };
        ((step_um / self.ctx.um_per_pulse).round() as i32).max(4)
    }

    fn finish_cdaf2d_lock(
        &mut self,
        obs: &AfObservation,
        peak_p: i32,
        lo: i32,
        hi: i32,
    ) -> AfCommand {
        let target = peak_p.clamp(lo, hi);
        if obs.motor_dir == MotorDir::Near && target < obs.commanded_pulse {
            let back_um = f64::from(obs.commanded_pulse - target) * self.ctx.um_per_pulse;
            if back_um <= 0.50 * self.dz_crit() {
                return AfCommand::Finish(AfStatus::Locked);
            }
        }
        self.finish_canonical(obs, target, self.params.slew_pps, AfStatus::Locked)
    }

    fn enter_cdaf2d(&mut self, obs: &AfObservation, allow_pdaf_handoff: bool) -> AfCommand {
        let (lo, hi) = self.limiter_pulses();
        self.scan_2d.clear();
        self.probe_2d = Cdaf2dProbeStats::default();
        let cur_z = self.est_optical_um(obs);
        if let Ok(pt) = self.read_cdaf2d_point(obs, 0) {
            self.probe_2d.record(obs, &pt, cur_z, true);
            if obs.motor_dir == MotorDir::Near {
                insert_sorted(&mut self.scan_2d, pt);
            }
        }
        // At slow live-view frame rates (15 / 7.5 fps), only ~5-7 frames fit in the budget,
        // so anchor the sweep near the current lens position when already focused close,
        // keeping a one-shot far fallback if the curve falls monotonically from the anchor.
        let start_base = if obs.frame_dt_ms > 40.0 && cur_z > 380.0 {
            (((cur_z - 320.0) / self.ctx.um_per_pulse).round() as i32).clamp(lo, hi)
        } else {
            lo
        };
        let start_z = f64::from(start_base) * self.ctx.um_per_pulse;
        let step_pulses = self.cdaf2d_step_pulses(start_z, obs.frame_dt_ms);
        let primary_um = self
            .ctx
            .profile
            .lens
            .extension_um(0.35_f64.max(self.ctx.profile.lens.min_focus_distance_mm * 1e-3));
        let primary_max = ((primary_um / self.ctx.um_per_pulse).ceil() as i32).clamp(lo, hi);

        self.phase = CandPhase::Cdaf2dCoarse {
            start_pulse: start_base,
            step_pulses,
            primary_max,
            max_pulse: hi,
            allow_pdaf_handoff,
            can_fallback_far: start_base > lo,
            retries: 0,
        };
        let start = if obs.motor_dir == MotorDir::Near && obs.commanded_pulse == start_base {
            (start_base + step_pulses).min(hi)
        } else {
            start_base
        };
        self.move_canonical(obs, start, self.params.slew_pps, true)
    }

    fn begin_cdaf2d_fine(
        &mut self,
        obs: &AfObservation,
        coarse_step_pulses: i32,
        remaining_ms: f64,
    ) -> AfCommand {
        let (lo, hi) = self.limiter_pulses();
        let dz_crit = self.dz_crit();
        let coarse_um = f64::from(coarse_step_pulses) * self.ctx.um_per_pulse;
        let subject_mask = obs.subject_hint.map_or(0, |h| h.active_partial_mask());
        let cp = ClusterParams {
            cluster_gap_um: (0.95 * coarse_um).max(2.2 * dz_crit),
            fg_lambda: self.params.fg_lambda,
            dz_crit,
            z_cap_um: self
                .ctx
                .profile
                .lens
                .extension_um(0.30_f64.max(self.ctx.profile.lens.min_focus_distance_mm * 1e-3)),
            max_clipped_frac: self.params.max_clipped_frac,
            min_tile_snr: (0.45 * self.params.cdaf_min_peak_snr).max(3.2),
            subject_mask,
        };
        let Some(cl) = select_near_tile_cluster(&self.scan_2d, &cp) else {
            return self.smart_snap_or_fail(obs);
        };
        let local_step = self
            .cdaf2d_step_pulses(cl.z_um, obs.frame_dt_ms)
            .min(coarse_step_pulses.max(4));
        let center_p = ((cl.z_um / self.ctx.um_per_pulse).round() as i32).clamp(lo, hi);
        let half_span = ((0.65 * f64::from(local_step)).round() as i32).max(4);
        let win_lo = (center_p - half_span).clamp(lo, hi);
        let win_hi = (center_p + half_span).clamp(win_lo, hi);

        // Single-pass fast lock: if the winning cluster is already tightly bracketed
        // (e.g. from the 0..400 um adaptive zone), re-cluster at a tight 2.0*dz_crit gap
        // so closely spaced FG/BG are not merged by a wider late-sweep `coarse_um`, then
        // skip the fine pass and its 2 reversals.
        let (tight_mask, tight_lo, tight_hi) =
            select_near_tile_cluster(
                &self.scan_2d,
                &ClusterParams {
                    cluster_gap_um: 2.0 * dz_crit,
                    fg_lambda: self.params.fg_lambda,
                    dz_crit,
                    z_cap_um: self.ctx.profile.lens.extension_um(
                        0.30_f64.max(self.ctx.profile.lens.min_focus_distance_mm * 1e-3),
                    ),
                    max_clipped_frac: self.params.max_clipped_frac,
                    min_tile_snr: (0.55 * self.params.cdaf_min_peak_snr).max(3.8),
                    subject_mask,
                },
            )
            .filter(|c| (c.z_um - cl.z_um).abs() <= coarse_um && c.mask.count_ones() >= 2)
            .map_or((cl.mask, win_lo, win_hi), |c| {
                let cp = ((c.z_um / self.ctx.um_per_pulse).round() as i32).clamp(lo, hi);
                let wlo = (cp - half_span).clamp(lo, hi);
                (c.mask, wlo, (cp + half_span).clamp(wlo, hi))
            });
        let tight_fp = PeakFitParams {
            mask: tight_mask,
            win_lo_pulse: tight_lo,
            win_hi_pulse: tight_hi,
            lo_bound_pulse: lo,
            min_peak_snr: self.params.cdaf_min_peak_snr,
            max_bracket_step_um: 2.9 * dz_crit,
            max_bracket_step_lo_um: if obs.frame_dt_ms > 40.0 {
                4.8 * dz_crit
            } else {
                2.9 * dz_crit
            },
            max_edge_step_um: 2.3 * dz_crit,
            um_per_pulse: self.ctx.um_per_pulse,
        };
        if let Some(peak_p) = fit_masked_peak(&self.scan_2d, &tight_fp) {
            return self.finish_cdaf2d_lock(obs, peak_p, lo, hi);
        }

        // Skip a doomed fine-pass reversal pair when the selected cluster lacks enough SNR to
        // ever satisfy `fit_masked_peak`.
        let (prom_snr, peak_snr) = masked_peak_snr(&self.scan_2d, cl.mask);
        if peak_snr < 0.70 * self.params.cdaf_min_peak_snr
            && prom_snr < 0.55 * self.params.cdaf_min_peak_snr
        {
            return self.smart_snap_or_fail(obs);
        }

        let step_mult = if obs.frame_dt_ms > 80.0 { 1.75 } else { 1.25 };
        let fine_step = ((self.params.cdaf_step_dof * step_mult * dz_crit / self.ctx.um_per_pulse)
            .round() as i32)
            .max(2);

        if remaining_ms < obs.frame_dt_ms + 20.0 {
            return self.finish_cdaf2d_or_snap(obs, cl.mask, win_lo, win_hi, fine_step);
        }

        let start = if self
            .scan_2d
            .binary_search_by_key(&win_lo, |x| x.pulse)
            .is_err()
        {
            Some(win_lo)
        } else {
            self.next_unsampled_pulse(win_lo, fine_step, win_hi)
        };
        let Some(target) = start else {
            return self.finish_cdaf2d_or_snap(obs, cl.mask, win_lo, win_hi, fine_step);
        };
        self.phase = CandPhase::Cdaf2dFine {
            mask: cl.mask,
            win_lo,
            win_hi,
            step_pulses: fine_step,
            retries: 0,
        };
        self.move_canonical(obs, target, self.params.slew_pps, true)
    }

    fn finish_cdaf2d_or_snap(
        &mut self,
        obs: &AfObservation,
        mask: u16,
        win_lo: i32,
        win_hi: i32,
        fine_step: i32,
    ) -> AfCommand {
        let (lo, hi) = self.limiter_pulses();
        let dz_crit = self.dz_crit();
        // Re-cluster inside the refined samples so closely spaced FG/BG (40..100 um apart,
        // merged during the coarse sweep) separate cleanly onto the nearer foreground tiles.
        let subject_mask = obs.subject_hint.map_or(0, |h| h.active_partial_mask());
        let refined_mask =
            select_near_tile_cluster(
                &self.scan_2d,
                &ClusterParams {
                    cluster_gap_um: 1.8 * dz_crit,
                    fg_lambda: self.params.fg_lambda,
                    dz_crit,
                    z_cap_um: self.ctx.profile.lens.extension_um(
                        0.30_f64.max(self.ctx.profile.lens.min_focus_distance_mm * 1e-3),
                    ),
                    max_clipped_frac: self.params.max_clipped_frac,
                    min_tile_snr: (0.55 * self.params.cdaf_min_peak_snr).max(3.8),
                    subject_mask,
                },
            )
            .filter(|c| {
                let cp = (c.z_um / self.ctx.um_per_pulse).round() as i32;
                cp >= win_lo && cp <= win_hi && c.mask.count_ones() >= 2
            })
            .map_or(mask, |c| c.mask);

        let max_step_um = (f64::from(fine_step) * self.ctx.um_per_pulse * 2.1).max(3.3 * dz_crit);
        let max_step_lo_um = max_step_um.max(if obs.frame_dt_ms > 40.0 {
            5.2 * dz_crit
        } else {
            3.8 * dz_crit
        });
        let fp = PeakFitParams {
            mask: refined_mask,
            win_lo_pulse: win_lo,
            win_hi_pulse: win_hi,
            lo_bound_pulse: lo,
            min_peak_snr: self.params.cdaf_min_peak_snr,
            max_bracket_step_um: max_step_um,
            max_bracket_step_lo_um: max_step_lo_um,
            max_edge_step_um: 2.3 * dz_crit,
            um_per_pulse: self.ctx.um_per_pulse,
        };
        if let Some(peak_p) = fit_masked_peak(&self.scan_2d, &fp) {
            return self.finish_cdaf2d_lock(obs, peak_p, lo, hi);
        }
        self.smart_snap_or_fail(obs)
    }

    fn enter_cdaf_fallback(&mut self, obs: &AfObservation) -> AfCommand {
        if obs.cdaf.detail.is_some() {
            return self.enter_cdaf2d(obs, true);
        }
        let (lo, hi) = self.limiter_pulses();
        self.scan_pts.clear();

        if self.ctx.macro_mode {
            // Coarse monotonic sweep across full stroke (re-checks PDAF on every frame once
            // inside PDAF capture range!).
            let step = ((240.0 / self.ctx.um_per_pulse).round() as i32).max(12);
            self.phase = CandPhase::CdafScan {
                step_pulses: step,
                max_pulse: hi,
                retries: 0,
                coarse: true,
            };
            let cur = nominal_optical_pulse(obs, nominal_lash_u16(self.ctx.profile.actuator()));
            let start = if cur > hi / 2 {
                lo
            } else {
                (cur + step).min(hi)
            };
            return self.move_canonical(obs, start, self.params.slew_pps, true);
        }

        // Seat cleanly inside the SwFocusLimiter window on the canonical Near flank for DfD.
        let cur = nominal_optical_pulse(obs, nominal_lash_u16(self.ctx.profile.actuator()));
        let probe_step = ((1.8 * self.dz_crit() / self.ctx.um_per_pulse).round() as i32).max(3);
        let start = if cur >= lo && cur + probe_step <= hi && obs.motor_dir == MotorDir::Near {
            cur
        } else {
            // Start near the middle-far third of the street window so DfD catches the target.
            (lo + (hi - lo) / 3).min((hi - probe_step).max(lo))
        };
        if start == obs.commanded_pulse && obs.motor_dir == MotorDir::Near {
            self.phase = CandPhase::DfdProbeA {
                retries: 0,
                recheck_pdaf: false,
            };
            self.step_dfd_a(obs, 0, false)
        } else {
            // Only re-check PDAF at DfD entry when slewing in from outside the limiter window
            // (avoids PdafRefine <-> DfdProbeA ping-pong on borderline-sigma in-window PDAF).
            self.phase = CandPhase::DfdProbeA {
                retries: 0,
                recheck_pdaf: cur < lo || cur > hi,
            };
            self.move_canonical(obs, start, self.params.slew_pps, false)
        }
    }

    fn step_dfd_a(&mut self, obs: &AfObservation, retries: u8, recheck_pdaf: bool) -> AfCommand {
        if recheck_pdaf {
            let p = self.fuse_pdaf(obs);
            if p.ok && p.pkr >= self.params.min_pkr {
                return self.handle_pdaf_initial(obs, p);
            }
        }

        let pt = match self.read_cdaf_point(obs, retries) {
            Ok(pt) => pt,
            Err(()) if retries < 4 => {
                self.phase = CandPhase::DfdProbeA {
                    retries: retries + 1,
                    recheck_pdaf: false,
                };
                return AfCommand::Capture { frames: 1 };
            }
            Err(()) => return self.smart_snap_or_fail(obs),
        };
        let (lo, hi) = self.limiter_pulses();
        let snr_lo = pt.sig_lo / self.cdaf_noise_sd(obs);
        if snr_lo < 2.5 {
            if matches!(
                self.ctx.profile.phase_detect(),
                crate::profile::PhaseDetectSpec::None
            ) && obs.ev >= 0.0
            {
                // Pure-CDAF body: cover strokes wider than `3 * sigma_lo` (e.g. 23 mm f/2 where
                // `[lo, hi]` spans ~6.6 * sigma_lo) with coarse `2.4 * sigma_lo` basin hops, then
                // bail honestly to Smart Snap on a genuinely featureless wall.
                let sigma_lo = CDAF_SIGMA_LO_UM * (self.ctx.aperture_f / 2.8).clamp(0.25, 8.0);
                let hop = ((2.4 * sigma_lo / self.ctx.um_per_pulse).round() as i32).max(6);
                let next = obs.commanded_pulse + hop;
                if next <= hi {
                    self.phase = CandPhase::DfdProbeA {
                        retries: 0,
                        recheck_pdaf: false,
                    };
                    return self.move_canonical(obs, next, self.params.slew_pps, false);
                }
            }
            // Check one midpoint probe if we're far from the center of the street window
            // (e.g. 26 mm 880 um street range); otherwise early-exit to Smart Snap on flat wall.
            let mid = lo + (hi - lo) / 2;
            if (obs.commanded_pulse - mid).abs() > ((120.0 / self.ctx.um_per_pulse) as i32)
                && obs.commanded_pulse < mid
                && obs.ev >= 3.0
            {
                self.phase = CandPhase::DfdProbeA {
                    retries: 0,
                    recheck_pdaf: false,
                };
                return self.move_canonical(obs, mid, self.params.slew_pps, false);
            }
            return self.smart_snap_or_fail(obs);
        }

        let probe_step = ((1.8 * self.dz_crit() / self.ctx.um_per_pulse).round() as i32).max(3);
        let next = (obs.commanded_pulse + probe_step).min(hi);
        if next <= obs.commanded_pulse {
            return self.smart_snap_or_fail(obs);
        }
        self.phase = CandPhase::DfdProbeB { a: pt, retries: 0 };
        self.move_canonical(obs, next, self.params.scan_pps, true)
    }

    fn handle_pdaf_initial(&mut self, obs: &AfObservation, p: FusedPdaf) -> AfCommand {
        let z_lens = self.est_optical_um(obs);
        let z_obs = z_lens + p.defocus_um;
        if obs.motor_dir == MotorDir::Near {
            self.push_z_sample(obs.timestamp_ms, z_obs, self.ring_sigma(obs, p));
        }

        let (lo_p, hi_p) = self.limiter_pulses();
        let dz_crit = self.dz_crit();
        let z_tgt = self.predict_z_um(z_obs, 35.0 + self.ctx.shutter_lag_ms);
        let e0 = z_tgt - z_lens;

        if e0.abs() <= 0.35 * dz_crit
            && p.sigma_um <= 0.40 * dz_crit
            && obs.motor_dir == MotorDir::Near
        {
            return AfCommand::Finish(AfStatus::Locked);
        }

        // Gain-scheduled under-damped jump to avoid overshoot when moving Near.
        let gain = if e0 >= 0.0 {
            self.params.alpha1
        } else {
            // When reversing, slightly undershoot toward the far side so the refinement step
            // stays strictly unidirectional (+1) with zero extra reversal!
            (2.0 - self.params.alpha1).clamp(1.0, 1.15)
        };
        let tgt_um = z_lens + gain * e0;
        let tgt_p = ((tgt_um / self.ctx.um_per_pulse).round() as i32).clamp(lo_p, hi_p);
        self.phase = CandPhase::PdafRefine {
            coadded: false,
            attempts: 1,
        };
        self.move_canonical(obs, tgt_p, self.params.slew_pps, false)
    }

    /// Fits a 3-point log-Gaussian peak over the last 3 monotonic `Near`-flank CDAF samples.
    fn try_fit_peak(&self, obs: &AfObservation) -> Option<i32> {
        let n = self.scan_pts.len();
        if n < 3 {
            return None;
        }
        let p0 = self.scan_pts[n - 3];
        let p1 = self.scan_pts[n - 2];
        let p2 = self.scan_pts[n - 1];
        let any_lo = p0.use_lo || p1.use_lo || p2.use_lo;
        let ap_scale = (self.ctx.aperture_f / 2.8).clamp(0.25, 8.0);
        let (f0, f1, f2, expected_sigma) = if any_lo {
            (p0.sig_lo, p1.sig_lo, p2.sig_lo, CDAF_SIGMA_LO_UM * ap_scale)
        } else {
            (p0.sig_hi, p1.sig_hi, p2.sig_hi, CDAF_SIGMA_HI_UM * ap_scale)
        };
        let noise_sd = self.cdaf_noise_sd(obs);
        let snr = f1 / noise_sd;
        if snr < self.params.cdaf_min_peak_snr || f0 <= 1e-3 || f2 <= 1e-3 {
            return None;
        }
        // Require a genuine peak with significant post-peak drop (and clear pre-peak rise).
        let drop_frac = if any_lo { 0.96 } else { 0.90 };
        if !(f1 > f0 && f2 < (drop_frac * f1).min(f1 - 3.0 * noise_sd)) {
            return None;
        }
        let (x0, x1, x2) = (p0.z_um, p1.z_um, p2.z_um);
        let (y0, y1, y2) = (f0.ln(), f1.ln(), f2.ln());
        let h1 = x1 - x0;
        let h2 = x2 - x1;
        if h1 <= 1e-6 || h2 <= 1e-6 {
            return None;
        }
        // Exact quadratic through (x0, y0), (x1, y1), (x2, y2): y'' = -kappa = -1/sigma^2.
        let s1 = (y1 - y0) / h1;
        let s2 = (y2 - y1) / h2;
        let a = (s2 - s1) / (h1 + h2); // 0.5 * y''
        let kappa = -2.0 * a;
        let k_nom = 1.0 / (expected_sigma * expected_sigma);
        if kappa < 0.25 * k_nom || kappa > 3.5 * k_nom {
            return None;
        }
        let z_peak = 0.5 * (x0 + x1) - s1 / (2.0 * a);
        if z_peak < x0 || z_peak > x2 {
            return None;
        }
        Some((z_peak / self.ctx.um_per_pulse).round() as i32)
    }
}

impl AfController for HybridAfController {
    fn name(&self) -> &str {
        "candidate"
    }

    fn reset(&mut self, ctx: &ControllerContext) {
        self.ctx = *ctx;
        self.params = match ctx.operating_knob.or(self.pre_applied_knob) {
            Some(knob) => self.base_params.with_operating_knob(&ctx.profile, knob),
            None => self.base_params.clamped_for(&ctx.profile),
        };
        self.phase = CandPhase::Init { coadded: false };
        self.z_ring.clear();
        self.scan_pts.clear();
        self.scan_2d.clear();
        self.probe_2d = Cdaf2dProbeStats::default();
        self.on_near_flank = false;
    }

    fn observe_preview(&mut self, obs: &AfObservation) {
        // Only record velocity-ring samples on the canonical Near flank so an uncalibrated
        // Far->Near backlash deadband shift is never mistaken for subject motion.
        if obs.motor_dir != MotorDir::Near {
            return;
        }
        let p = self.fuse_pdaf(obs);
        if p.ok && p.sigma_um <= 25.0 {
            let z_obs = self.est_optical_um(obs) + p.defocus_um;
            self.push_z_sample(obs.timestamp_ms, z_obs, self.ring_sigma(obs, p));
        }
    }

    fn step(&mut self, obs: &AfObservation) -> AfCommand {
        let is_2d = obs.cdaf.detail.is_some();
        let budget = if self.ctx.macro_mode {
            1400.0
        } else if is_2d {
            // In 7.5 fps SuperLow live view (133 ms/frame), allow up to 8 frames (<= 1067 ms,
            // still strictly below stock's 1200 ms timeout) so coarse+fine CDAF can complete.
            self.params.budget_ms.max(8.0 * obs.frame_dt_ms).min(1200.0)
        } else if matches!(
            self.ctx.profile.phase_detect(),
            crate::profile::PhaseDetectSpec::None
        ) {
            // Pure-CDAF / DfD bodies have no initial PDAF jump; scale the sweep budget with the
            // active limiter stroke in DoF steps (capped at the same 1,200 ms ceiling as baseline).
            let (lo, hi) = self.limiter_pulses();
            let step_p = ((self.params.cdaf_step_dof * self.dz_crit() / self.ctx.um_per_pulse)
                .round() as i32)
                .max(2);
            let n_steps = f64::from(((hi - lo).max(1) / step_p).max(8));
            self.params
                .budget_ms
                .max((0.75 * n_steps + 4.0) * obs.frame_dt_ms.max(8.0))
                .min(1200.0)
        } else {
            self.params.budget_ms
        };
        if obs.timestamp_ms >= budget {
            match self.phase {
                CandPhase::Cdaf2dFine {
                    mask,
                    win_lo,
                    win_hi,
                    step_pulses,
                    ..
                } => {
                    if let Ok(pt) = self.read_cdaf2d_point(obs, 3) {
                        insert_sorted(&mut self.scan_2d, pt);
                    }
                    return self.finish_cdaf2d_or_snap(obs, mask, win_lo, win_hi, step_pulses);
                }
                CandPhase::Cdaf2dCoarse { step_pulses, .. } => {
                    if let Ok(pt) = self.read_cdaf2d_point(obs, 3) {
                        insert_sorted(&mut self.scan_2d, pt);
                    }
                    return self.begin_cdaf2d_fine(obs, step_pulses, 0.0);
                }
                _ => return self.smart_snap_or_fail(obs),
            }
        }

        let coadd_frames: u8 = if is_2d && obs.frame_dt_ms > 50.0 {
            2
        } else {
            4
        };
        let coadd_extra = f64::from(coadd_frames - 1);

        match self.phase {
            CandPhase::Init { coadded } => {
                self.on_near_flank = obs.motor_dir == MotorDir::Near;
                let p = self.fuse_pdaf(obs);
                if p.ok && p.pkr >= self.params.min_pkr {
                    return self.handle_pdaf_initial(obs, p);
                }
                let allow_init_coadd = !(is_2d && obs.frame_dt_ms > 80.0 && p.n_zones == 0);
                if !coadded
                    && allow_init_coadd
                    && p.worth_coadd
                    && obs.timestamp_ms + coadd_extra * obs.frame_dt_ms < budget
                {
                    self.phase = CandPhase::Init { coadded: true };
                    return AfCommand::Capture {
                        frames: coadd_frames,
                    };
                }
                self.enter_cdaf_fallback(obs)
            }
            CandPhase::PdafRefine { coadded, attempts } => {
                let p = self.fuse_pdaf(obs);
                let dz_crit = self.dz_crit();
                let lock_sig = self.params.pdaf_lock_sigma_dof * dz_crit;
                if p.ok && p.pkr >= self.params.min_pkr {
                    let z_lens = self.est_optical_um(obs);
                    let z_obs = z_lens + p.defocus_um;
                    if obs.motor_dir == MotorDir::Near {
                        self.push_z_sample(obs.timestamp_ms, z_obs, self.ring_sigma(obs, p));
                    }

                    if p.sigma_um <= lock_sig {
                        let (lo_p, hi_p) = self.limiter_pulses();
                        let est_move_ms = 22.0;
                        let z_tgt = self.predict_z_um(z_obs, est_move_ms + self.ctx.shutter_lag_ms);
                        let dx = z_tgt - z_lens;
                        // If still far away (e.g. large K_pd error after macro jump or 2D
                        // half-disc asymmetry), take one more refinement step before locking.
                        let refine_thr = if is_2d { 2.0 * dz_crit } else { 140.0 };
                        if dx.abs() > refine_thr && attempts < 3 {
                            let tgt_p =
                                ((z_lens + 0.90 * dx) / self.ctx.um_per_pulse).round() as i32;
                            self.phase = CandPhase::PdafRefine {
                                coadded: false,
                                attempts: attempts + 1,
                            };
                            return self.move_canonical(
                                obs,
                                tgt_p.clamp(lo_p, hi_p),
                                self.params.slew_pps,
                                false,
                            );
                        }
                        let in_place_ok = if is_2d {
                            // Avoid a 2-reversal canonical pullback for a <= 0.55*dz_crit (~1-pulse)
                            // backward nudge when already seated on the Near flank inside 1.0c.
                            dx <= 0.35 * dz_crit && dx >= -0.55 * dz_crit
                        } else {
                            dx.abs() <= 0.35 * dz_crit
                        };
                        if in_place_ok && obs.motor_dir == MotorDir::Near {
                            return AfCommand::Finish(AfStatus::Locked);
                        }
                        let tgt_p =
                            ((z_tgt / self.ctx.um_per_pulse).round() as i32).clamp(lo_p, hi_p);
                        if (f64::from(tgt_p) * self.ctx.um_per_pulse - z_tgt).abs() > dz_crit {
                            return self.smart_snap_or_fail(obs);
                        }
                        return self.finish_canonical(
                            obs,
                            tgt_p,
                            self.params.slew_pps,
                            AfStatus::Locked,
                        );
                    }
                    if attempts < 3 && p.defocus_um.abs() > 60.0 {
                        let (lo_p, hi_p) = self.limiter_pulses();
                        let tgt_p =
                            ((z_lens + 0.85 * p.defocus_um) / self.ctx.um_per_pulse).round() as i32;
                        self.phase = CandPhase::PdafRefine {
                            coadded: false,
                            attempts: attempts + 1,
                        };
                        return self.move_canonical(
                            obs,
                            tgt_p.clamp(lo_p, hi_p),
                            self.params.slew_pps,
                            false,
                        );
                    }
                }
                if !coadded
                    && p.worth_coadd
                    && obs.timestamp_ms + coadd_extra * obs.frame_dt_ms < budget
                {
                    self.phase = CandPhase::PdafRefine {
                        coadded: true,
                        attempts,
                    };
                    return AfCommand::Capture {
                        frames: coadd_frames,
                    };
                }
                if is_2d {
                    self.enter_cdaf2d(obs, false)
                } else {
                    self.enter_cdaf_fallback(obs)
                }
            }
            CandPhase::DfdProbeA {
                retries,
                recheck_pdaf,
            } => self.step_dfd_a(obs, retries, recheck_pdaf),
            CandPhase::DfdProbeB { a, retries } => {
                let b = match self.read_cdaf_point(obs, retries) {
                    Ok(pt) => pt,
                    Err(()) if retries < 4 => {
                        self.phase = CandPhase::DfdProbeB {
                            a,
                            retries: retries + 1,
                        };
                        return AfCommand::Capture { frames: 1 };
                    }
                    Err(()) => return self.smart_snap_or_fail(obs),
                };
                let (lo_p, hi_p) = self.limiter_pulses();
                let noise_sd = self.cdaf_noise_sd(obs);
                if a.sig_lo < 2.5 * noise_sd && b.sig_lo < 2.5 * noise_sd {
                    return self.smart_snap_or_fail(obs);
                }
                // 2-frame Gaussian log-slope DfD estimate on the wide low-frequency band:
                // ln(F_b / F_a) = (z_b - z_a) * (z* - 0.5*(z_a + z_b)) / sigma_lo^2.
                let dz = (b.z_um - a.z_um).max(1.0);
                let fa = a.sig_lo.max(noise_sd * 0.5);
                let fb = b.sig_lo.max(noise_sd * 0.5);
                let slope = (fb / fa).ln() / dz;
                let z_mid = 0.5 * (a.z_um + b.z_um);
                let sigma_lo = CDAF_SIGMA_LO_UM * (self.ctx.aperture_f / 2.8).clamp(0.25, 8.0);
                let z_dfd = z_mid + slope * sigma_lo * sigma_lo;

                let dz_crit = self.dz_crit();
                let step_pulses = ((self.params.cdaf_step_dof * dz_crit / self.ctx.um_per_pulse)
                    .round() as i32)
                    .max(2);
                let start_um = z_dfd - 2.6 * dz_crit;
                let start_p = ((start_um / self.ctx.um_per_pulse).round() as i32).clamp(lo_p, hi_p);
                let max_p = (start_p + step_pulses * 12).min(hi_p);

                self.scan_pts.clear();
                self.phase = CandPhase::CdafScan {
                    step_pulses,
                    max_pulse: max_p,
                    retries: 0,
                    coarse: false,
                };
                // If already just before the bracket and rising, keep moving forward (0 rev!).
                if start_p <= b.pulse
                    && b.sig_hi > a.sig_hi
                    && (b.pulse - start_p) <= step_pulses * 2
                {
                    self.scan_pts.push(a);
                    self.scan_pts.push(b);
                    let next = (b.pulse + step_pulses).min(max_p);
                    self.move_canonical(obs, next, self.params.scan_pps, true)
                } else {
                    self.move_canonical(obs, start_p, self.params.slew_pps, false)
                }
            }
            CandPhase::CdafScan {
                step_pulses,
                max_pulse,
                retries,
                coarse,
            } => {
                if coarse {
                    let p = self.fuse_pdaf(obs);
                    if p.ok && p.pkr >= self.params.min_pkr {
                        return self.handle_pdaf_initial(obs, p);
                    }
                }
                let pt = match self.read_cdaf_point(obs, retries) {
                    Ok(pt) => pt,
                    Err(()) if retries < 4 => {
                        self.phase = CandPhase::CdafScan {
                            step_pulses,
                            max_pulse,
                            retries: retries + 1,
                            coarse,
                        };
                        return AfCommand::Capture { frames: 1 };
                    }
                    Err(()) => return self.smart_snap_or_fail(obs),
                };

                if coarse {
                    let noise_sd = self.cdaf_noise_sd(obs);
                    if pt.sig_lo > 6.0 * noise_sd {
                        let (lo_p, hi_p) = self.limiter_pulses();
                        let fine_step = ((self.params.cdaf_step_dof * self.dz_crit()
                            / self.ctx.um_per_pulse)
                            .round() as i32)
                            .max(2);
                        let start_p = (pt.pulse - step_pulses).clamp(lo_p, hi_p);
                        let end_p = (pt.pulse + step_pulses).clamp(start_p, hi_p);
                        self.scan_pts.clear();
                        self.phase = CandPhase::CdafScan {
                            step_pulses: fine_step,
                            max_pulse: end_p,
                            retries: 0,
                            coarse: false,
                        };
                        return self.move_canonical(obs, start_p, self.params.slew_pps, false);
                    }
                } else {
                    self.scan_pts.push(pt);
                    if let Some(peak_p) = self.try_fit_peak(obs) {
                        let (lo_p, hi_p) = self.limiter_pulses();
                        let clamped = peak_p.clamp(lo_p, hi_p);
                        // 2-reversal canonical Near-flank seating cancels backlash + drift.
                        return self.finish_canonical(
                            obs,
                            clamped,
                            self.params.scan_pps,
                            AfStatus::Locked,
                        );
                    }
                }

                if obs.commanded_pulse >= max_pulse {
                    return self.smart_snap_or_fail(obs);
                }
                let next = (obs.commanded_pulse + step_pulses).min(max_pulse);
                self.phase = CandPhase::CdafScan {
                    step_pulses,
                    max_pulse,
                    retries: 0,
                    coarse,
                };
                self.move_canonical(
                    obs,
                    next,
                    if coarse {
                        self.params.slew_pps
                    } else {
                        self.params.scan_pps
                    },
                    true,
                )
            }
            CandPhase::Cdaf2dCoarse {
                start_pulse,
                step_pulses,
                primary_max,
                max_pulse,
                allow_pdaf_handoff,
                can_fallback_far,
                retries,
            } => {
                let subj_mask = obs.subject_hint.map_or(0, |h| h.active_partial_mask());
                if allow_pdaf_handoff {
                    let p = self.fuse_pdaf(obs);
                    // Require broad >= 5-tile agreement so a 3-4 tile busy background cannot
                    // hijack a coarse sweep before reaching a closer defocused foreground,
                    // or verified agreement strictly inside an active SubjectHint mask.
                    let subj_handoff = p.subject_filtered
                        && (p.n_zones >= 2 || (p.n_zones == 1 && subj_mask.count_ones() <= 2));
                    if p.ok && p.pkr >= self.params.min_pkr && (p.n_zones >= 5 || subj_handoff) {
                        return self.handle_pdaf_initial(obs, p);
                    }
                }
                let pt = match self.read_cdaf2d_point(obs, retries) {
                    Ok(pt) => pt,
                    Err(()) if retries < 4 => {
                        self.phase = CandPhase::Cdaf2dCoarse {
                            start_pulse,
                            step_pulses,
                            primary_max,
                            max_pulse,
                            allow_pdaf_handoff,
                            can_fallback_far,
                            retries: retries + 1,
                        };
                        return AfCommand::Capture { frames: 1 };
                    }
                    Err(()) => return self.smart_snap_or_fail(obs),
                };
                let cur = obs.commanded_pulse;
                let cur_z = f64::from(cur) * self.ctx.um_per_pulse;
                self.probe_2d.record(obs, &pt, cur_z, false);
                insert_sorted(&mut self.scan_2d, pt);

                // Early noise-floor bailout: if multi-position probes stay buried in sensor noise,
                // bail directly to honest amber Smart Snap instead of sweeping to timeout.
                let pr = self.probe_2d;
                let noise_bail = if obs.frame_dt_ms > 40.0 {
                    (pr.probes >= 2
                        && pr.span_um() >= 90.0
                        && pr.max_lo_snr < 3.6
                        && pr.max_hi_snr < 3.6
                        && pr.max_tile_snr < 3.4)
                        || (pr.probes >= 3
                            && pr.max_lo_snr < 4.2
                            && pr.max_hi_snr < 4.2
                            && pr.max_tile_snr < 3.6)
                } else {
                    pr.probes >= 3
                        && pr.span_um() >= 180.0
                        && pr.max_lo_snr < 2.8
                        && pr.max_hi_snr < 2.8
                        && pr.max_tile_snr < 3.1
                };
                if noise_bail {
                    return self.smart_snap_or_fail(obs);
                }

                let next_step = self.cdaf2d_step_pulses(cur_z, obs.frame_dt_ms);
                let focus_mask = if subj_mask != 0 {
                    subj_mask
                } else {
                    ALL_TILES_MASK
                };
                let st = coarse_tile_status(&self.scan_2d, start_pulse, cur, focus_mask);
                let near_hint = pr.init_has_stronger_near_tile(&pt, ALL_TILES_MASK);
                let remaining_ms = budget - obs.timestamp_ms;

                // One-shot far fallback when a slow-FPS close-anchored sweep starts strictly past
                // the subject (broad >= 6-tile drop, avoiding 2-4 BG tiles pulling away from a
                // closer defocused foreground).
                if can_fallback_far
                    && st.count == 2
                    && st.roi_peak_at_start
                    && st.falling >= 6
                    && st.rising == 0
                    && !near_hint
                {
                    let (lo, _) = self.limiter_pulses();
                    if remaining_ms >= 2.2 * (obs.frame_dt_ms + 12.0) + 40.0 && lo < start_pulse {
                        let far_step = self.cdaf2d_step_pulses(
                            f64::from(lo) * self.ctx.um_per_pulse,
                            obs.frame_dt_ms,
                        );
                        self.phase = CandPhase::Cdaf2dCoarse {
                            start_pulse: lo,
                            step_pulses: far_step,
                            primary_max: start_pulse,
                            max_pulse: start_pulse,
                            allow_pdaf_handoff,
                            can_fallback_far: false,
                            retries: 0,
                        };
                        return self.move_canonical(obs, lo, self.params.slew_pps, true);
                    }
                }

                let flat_bail = !near_hint
                    && st.active == 0
                    && st.rising == 0
                    && ((st.count >= 4 && st.span_um >= 240.0 && st.roi_ratio < 1.15)
                        || (obs.frame_dt_ms > 40.0
                            && st.count >= 3
                            && st.span_um >= 140.0
                            && (st.roi_prom_snr < 2.5 || st.roi_ratio < 1.12)));
                if flat_bail {
                    return self.smart_snap_or_fail(obs);
                }

                let fine_frames = if obs.frame_dt_ms > 80.0 { 2.0 } else { 2.5 };
                let fine_reserve_ms = fine_frames * (obs.frame_dt_ms + 12.0) + 40.0;

                // Stop once textured tiles have peaked & dropped and no unpeaked/rising tile (or
                // stronger closer initial probe) hints at a nearer foreground plane.
                let base_done = st.rising == 0
                    && !near_hint
                    && (st.dropped >= 7
                        || (st.dropped >= 6 && st.unpeaked_bright <= 1)
                        || (st.dropped >= 3 && st.dropped >= st.active && st.unpeaked_bright == 0)
                        || (st.dropped >= 2
                            && st.dropped >= st.active
                            && st.roi_dropped
                            && st.unpeaked_bright == 0)
                        || (st.roi_dropped
                            && st.roi_past_um >= 180.0
                            && st.dropped >= 3
                            && st.unpeaked_bright <= 1));
                let all_done = if subj_mask == 0 {
                    base_done
                } else {
                    let subj_cnt = subj_mask.count_ones() as usize;
                    let subj_near_hint = pr.init_has_stronger_near_tile(&pt, subj_mask);
                    let subj_done = st.focus_rising == 0
                        && !subj_near_hint
                        && st.roi_dropped
                        && st.roi_past_um >= 100.0
                        && (st.focus_dropped >= subj_cnt
                            || (st.focus_dropped >= 2 && st.focus_dropped >= st.focus_active));
                    let subj_flat_fallback =
                        st.focus_active == 0 && st.focus_rising == 0 && st.span_um >= 240.0;
                    subj_done
                        || (base_done
                            && (st.focus_dropped >= 1 || st.roi_dropped || subj_flat_fallback))
                };
                let primary_done = cur >= primary_max && (st.dropped >= 1 || st.rising == 0);
                let time_to_refine = remaining_ms <= fine_reserve_ms
                    && self.scan_2d.len() >= 3
                    && (st.rising < 2 || remaining_ms <= 1.8 * (obs.frame_dt_ms + 12.0));
                if all_done || primary_done || time_to_refine || cur >= max_pulse {
                    // Never lock onto a far background peak on budget exhaustion when the initial
                    // probe already saw a clearly stronger tile at a closer focus position.
                    if time_to_refine && !all_done && !primary_done && near_hint && cur < max_pulse
                    {
                        return self.smart_snap_or_fail(obs);
                    }
                    return self.begin_cdaf2d_fine(obs, step_pulses, remaining_ms);
                }

                let limit = if cur < primary_max {
                    primary_max
                } else {
                    max_pulse
                };
                let Some(next) = self.next_unsampled_pulse(cur, next_step, limit) else {
                    return self.begin_cdaf2d_fine(obs, step_pulses, remaining_ms);
                };
                self.phase = CandPhase::Cdaf2dCoarse {
                    start_pulse,
                    step_pulses: next_step,
                    primary_max,
                    max_pulse,
                    allow_pdaf_handoff,
                    can_fallback_far,
                    retries: 0,
                };
                self.move_canonical(obs, next, self.params.slew_pps, true)
            }
            CandPhase::Cdaf2dFine {
                mask,
                win_lo,
                win_hi,
                step_pulses,
                retries,
            } => {
                let pt = match self.read_cdaf2d_point(obs, retries) {
                    Ok(pt) => pt,
                    Err(()) if retries < 4 => {
                        self.phase = CandPhase::Cdaf2dFine {
                            mask,
                            win_lo,
                            win_hi,
                            step_pulses,
                            retries: retries + 1,
                        };
                        return AfCommand::Capture { frames: 1 };
                    }
                    Err(()) => {
                        return self.finish_cdaf2d_or_snap(obs, mask, win_lo, win_hi, step_pulses);
                    }
                };
                insert_sorted(&mut self.scan_2d, pt);

                let cur = obs.commanded_pulse;
                if cur >= win_hi {
                    return self.finish_cdaf2d_or_snap(obs, mask, win_lo, win_hi, step_pulses);
                }
                let Some(next) = self.next_unsampled_pulse(cur, step_pulses, win_hi) else {
                    return self.finish_cdaf2d_or_snap(obs, mask, win_lo, win_hi, step_pulses);
                };
                self.phase = CandPhase::Cdaf2dFine {
                    mask,
                    win_lo,
                    win_hi,
                    step_pulses,
                    retries: 0,
                };
                self.move_canonical(obs, next, self.params.scan_pps, true)
            }
        }
    }
}

impl HybridAfParams {
    /// Builds profile-scaled parameters tuned for a discrete Pareto [`OperatingMode`].
    pub fn for_mode(profile: &CameraProfile, mode: OperatingMode) -> Self {
        Self::for_knob(profile, OperatingKnob::from_mode(mode))
    }

    /// Applies a continuous Pareto [`OperatingKnob`] to an existing parameter set.
    pub fn with_operating_knob(mut self, profile: &CameraProfile, knob: OperatingKnob) -> Self {
        let q = knob.quality_weight.clamp(0.0, 1.0);
        let s = 1.0 - q;
        self.pdaf_lock_sigma_dof *= 0.75 + 0.55 * s;
        self.cdaf_step_dof *= 0.75 + 0.50 * s;
        self.budget_ms *= if knob.low_power {
            0.70 + 0.30 * q
        } else {
            0.65 + 0.75 * q
        };
        if !profile.actuator().requires_anti_backlash() {
            self.seat_margin_pulses = 0;
        }
        if knob.low_power {
            self.slew_pps = self
                .slew_pps
                .min(profile.actuator().scan_velocity_sps.max(1));
        }
        self.clamped_for(profile)
    }

    /// Builds profile-scaled parameters tuned by a continuous [`OperatingKnob`].
    pub fn for_knob(profile: &CameraProfile, knob: OperatingKnob) -> Self {
        Self::for_profile(profile).with_operating_knob(profile, knob)
    }
}

impl HybridAfController {
    /// Builds a [`HybridAfController`] initialized from `profile`'s physical defaults.
    pub fn for_profile(profile: &CameraProfile) -> Self {
        Self::new(HybridAfParams::for_profile(profile))
    }

    /// Builds a [`HybridAfController`] from a [`CameraProfile`] and [`OperatingMode`].
    pub fn for_mode(profile: &CameraProfile, mode: OperatingMode) -> Self {
        Self::for_knob(profile, OperatingKnob::from_mode(mode))
    }

    /// Builds a [`HybridAfController`] from a [`CameraProfile`] and [`OperatingKnob`]
    /// without double-scaling if `ControllerContext::operating_knob` also carries a mode.
    pub fn for_knob(profile: &CameraProfile, knob: OperatingKnob) -> Self {
        let base = HybridAfParams::for_profile(profile);
        let mut ctrl = Self::new(base);
        ctrl.pre_applied_knob = Some(knob);
        ctrl.params = base.with_operating_knob(profile, knob);
        ctrl
    }
}
