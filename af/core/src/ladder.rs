//! `#![no_std]` Ricoh GR IV (`ricoh_gr4`, `v1.21`) byte-faithful stock baseline and Day-0 ablation
//! ladder (`BaselineFrameController` -> `+L4` -> `+L4+L2` -> `+L4+L2+L1`), parameterized by a dimensionless
//! confidence/stopping threshold `alpha ∈ [0.0, 1.0]` to sweep each rung's full speed-vs-accuracy
//! Pareto frontier.

#[cfg(not(feature = "std"))]
use crate::math::FloatExt;
use crate::profile::{ActuatorSpec, CameraProfile, OperatingKnob, OperatingMode};
use crate::readout::{
    default_caf_mode_from_gains, idle_lv_mode, phase_snr, AfFrameObs, FrameAfCommand,
    FrameAfController, FrameControllerContext, SensorModeRequest, SensorReadoutMode,
    CAF_DARK_SVR1_GAIN_Q13, CAF_ENTRY_GAIN_Q13,
};
use crate::types::{
    plan_canonical_near_via, AfObservation, AfStatus, MotorDir, PdafZoneSample, SubjectHint,
};
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

/// Maximum closed-loop CDAF samples retained per scan (stack/small-vec bounded).
const MAX_CAF_SAMPLES: usize = 36;

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

/// Estimates open-loop optical pulse from `commanded_pulse`, `motor_dir`, and nominal `10p` lash.
#[inline]
fn fine_scan_step(ctx: &FrameControllerContext) -> i32 {
    ((117.12 / ctx.base.um_per_pulse.max(0.1)).round() as i32).max(2)
}

fn effective_gyro_smear_px(ctx: &FrameControllerContext, obs: &AfObservation) -> f64 {
    if !ctx.base.profile.imu().present
        || !obs.gyro_rad_s[0].is_finite()
        || !obs.gyro_rad_s[1].is_finite()
    {
        return 0.0;
    }
    obs.gyro_smear_px(ctx.base.profile.px_per_rad())
}

fn nominal_opt_pulse(obs: &AfObservation, actuator: &ActuatorSpec) -> i32 {
    match obs.motor_dir {
        MotorDir::Near => obs.commanded_pulse,
        MotorDir::Far => obs.commanded_pulse + actuator.nominal_backlash_steps_i32(),
    }
}

/// Converts a desired optical pulse into a 1-leg motor target with nominal `10p` backlash
/// pre-compensation (leaves unknown unit backlash drift `ε_B` uncancelled).
fn one_leg_motor_target(
    ctx: &FrameControllerContext,
    obs: &AfObservation,
    desired_opt: i32,
) -> i32 {
    let lens = ctx.base.profile.actuator();
    let lash = lens.nominal_backlash_steps_i32();
    let cur_opt = nominal_opt_pulse(obs, lens);
    let raw = if desired_opt > cur_opt {
        desired_opt
    } else if desired_opt < cur_opt {
        desired_opt - lash
    } else {
        obs.commanded_pulse
    };
    lens.clamp_pos(raw)
}

/// Clamps a target optical pulse inside GR IV's focusable optical domain `[inf_pulse, soft_max]`.
#[inline]
fn clamp_opt_pulse(ctx: &FrameControllerContext, opt_pulse: i32) -> i32 {
    opt_pulse.clamp(ctx.inf_pulse, ctx.base.profile.actuator().pos_max_steps)
}

/// Extracts noise-subtracted high-band CDAF signal and 1-sigma sampling uncertainty.
///
/// Honors [`crate::types::CdafDetail`]'s exact axis normalization (`E[fv_hi_h | noise] =
/// E[fv_hi_v | noise] = noise_floor_est`, `fv_hi = 0.5 * (fv_hi_h + fv_hi_v)`) so flat pure-noise
/// frames have zero-mean residual (`peak_snr ~ |N(0, 1)|`) regardless of `include_vertical`, ISO,
/// sensor mode, or partial `tile_mask`.
pub fn extract_cdaf_fv(obs: &AfObservation, include_vertical: bool, tile_mask: u16) -> (f64, f64) {
    if let Some(d) = &obs.cdaf.detail {
        if tile_mask != 0 && tile_mask != SubjectHint::ALL_TILES_MASK {
            let mut sig = 0.0_f64;
            let mut sum_nf_sq = 0.0_f64;
            let mut n = 0.0_f64;
            for ti in 0..9usize {
                if (tile_mask & (1 << ti)) != 0 && d.tile_clipped_frac[ti] < 0.35 {
                    let nf = d.tile_noise_floor[ti].max(1e-12);
                    sig += d.tile_fv_hi[ti] - nf;
                    sum_nf_sq += nf * nf;
                    n += 1.0;
                }
            }
            if n > 0.0 {
                // Averaging `n` of 9 subwindows scales sampling SD by `sqrt(9 / n)`; clamp to
                // non-negative after averaging so multi-tile masks have zero bias on pure noise.
                let sd_roi = d.noise_sd_hi_est * (9.0 / n).sqrt();
                let sd_tiles = (sum_nf_sq.sqrt() / n) * 0.05;
                return ((sig / n).max(0.0), sd_roi.max(sd_tiles).max(1e-12));
            }
        }
        let (raw_fv, sd_scale) = if include_vertical {
            (0.5 * (d.fv_hi_h + d.fv_hi_v), 1.0)
        } else {
            // Stock `ContrastH1Data` is horizontal-band dominated with weaker vertical coupling;
            // convex weights `(1, 0.35) / 1.35` preserve unit additive noise-floor expectation.
            const W_H: f64 = 1.0 / 1.35;
            const W_V: f64 = 0.35 / 1.35;
            let sd_k = (2.0 * (W_H * W_H + W_V * W_V)).sqrt();
            (W_H * d.fv_hi_h + W_V * d.fv_hi_v, sd_k)
        };
        let nf = obs.cdaf.noise_floor_est.max(1e-12);
        let sig = (raw_fv - nf).max(0.0);
        let sd = (d.noise_sd_hi_est * sd_scale).max(1e-12);
        (sig, sd)
    } else {
        let nf = obs.cdaf.noise_floor_est.max(1e-12);
        let sig = (obs.cdaf.fv_hi - nf).max(0.0);
        let sd =
            ((0.085 * nf + 0.025 * sig) / f64::from(obs.coadded_frames.max(1)).sqrt()).max(1e-12);
        (sig, sd)
    }
}

/// Rescales a pre-switch `SM=9` seed CDAF sample onto the post-switch CAF readout's brightness
/// scale (`fv_sig ∝ luma²`) when shorter `T_VD(CAF)` underexposes past the ISO ceiling (e.g.
/// `EV -4` `SM=9 SVR=3` -> `SM=20 SVR=1`). No-op when AE holds matched brightness across modes.
#[inline]
fn align_seed_caf_sample_luma(
    samples: &mut [(i32, f64)],
    seed_luma: &mut Option<f64>,
    cur_luma: f64,
) {
    if let Some(l0) = seed_luma.take() {
        if samples.len() == 1 && l0 > 1e-3 && cur_luma > 1e-4 {
            let ratio = cur_luma / l0;
            if !(0.92..=1.08).contains(&ratio) {
                samples[0].1 *= (ratio * ratio).clamp(1e-3, 64.0);
            }
        }
    }
}

/// Parabolic 3-point sub-step peak interpolation across `(p0, y0), (p1, y1), (p2, y2)` with
/// `p0 < p1 < p2` and `y1 >= max(y0, y2)`. Works for non-uniform pulse spacings (e.g. lash step).
fn parabolic_peak_pulse(p0: i32, y0: f64, p1: i32, y1: f64, p2: i32, y2: f64) -> i32 {
    if !(p0 < p1 && p1 < p2) || y1 < y0 || y1 < y2 {
        return p1;
    }
    let x0 = f64::from(p0 - p1);
    let x2 = f64::from(p2 - p1);
    // Use log-FV for Gaussian-like CDAF response when positive.
    let (f0, f1, f2) = if y0 > 1e-9 && y1 > 1e-9 && y2 > 1e-9 {
        (y0.ln(), y1.ln(), y2.ln())
    } else {
        (y0, y1, y2)
    };
    let d0 = f0 - f1;
    let d2 = f2 - f1;
    let denom = x0 * d2 - x2 * d0;
    if denom.abs() <= 1e-12 {
        return p1;
    }
    let num = x0 * x0 * d2 - x2 * x2 * d0;
    let offset = (0.5 * num / denom).clamp(0.65 * x0, 0.65 * x2);
    p1 + (offset.round() as i32)
}

/// Refines the argmax in a collected `(opt_pulse, fv)` trace via its closest left/right neighbors.
fn refine_trace_peak(samples: &[(i32, f64)]) -> (i32, f64, f64) {
    if samples.is_empty() {
        return (0, 0.0, 0.0);
    }
    let mut best_p = samples[0].0;
    let mut best_fv = samples[0].1;
    let mut min_fv = samples[0].1;
    for &(p, fv) in &samples[1..] {
        if fv > best_fv {
            best_fv = fv;
            best_p = p;
        }
        if fv < min_fv {
            min_fv = fv;
        }
    }
    let mut left: Option<(i32, f64)> = None;
    let mut right: Option<(i32, f64)> = None;
    for &(p, fv) in samples {
        if p < best_p && left.is_none_or(|(lp, _)| p > lp) {
            left = Some((p, fv));
        } else if p > best_p && right.is_none_or(|(rp, _)| p < rp) {
            right = Some((p, fv));
        }
    }
    let refined = match (left, right) {
        (Some((lp, lf)), Some((rp, rf))) => parabolic_peak_pulse(lp, lf, best_p, best_fv, rp, rf),
        _ => best_p,
    };
    (refined, best_fv, (best_fv - min_fv).max(0.0))
}

// =============================================================================
// Rung 1: Byte-faithful Stock Ricoh GR IV v1.21 (`BaselineFrameController`)
// =============================================================================

/// Threshold configuration for [`BaselineFrameController`]. `BaselineScanParams::canonical()` (`alpha = 0.50`)
/// matches exact retail GR IV `v1.21` parameters; varying `alpha ∈ [0, 1]` sweeps stock's
/// confidence/confirmation thresholds without changing its architecture.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BaselineScanParams {
    pub alpha: f64,
    pub min_zaf_conf: f64,
    pub max_zaf_sigma_um: f64,
    /// Contrast-gate scale relative to stock `480 / 69` (`1.0` canonical).
    pub contrast_gate_scale: f64,
    /// Minimum mandatory Phase 2 fine-CAF `16p @ 1,500 pps` steps (`3` in stock v1.21).
    pub min_fine_steps: u8,
    /// Maximum Phase 2 fine-CAF steps when CDAF continues climbing past step 3.
    pub max_fine_steps: u8,
    /// Allow one corrective `SM=9` ZAF re-slew if verify residual exceeds threshold.
    pub verify_reslew_um: Option<f64>,
    /// Minimum CDAF peak prominence SNR to report green-box `AfStatus::Locked`.
    pub min_caf_peak_snr: f64,
    /// Coarse pure-CAF fallback step size in pulses (`60p` stock canonical).
    pub coarse_step_pulses: i32,
    /// Timeout ceiling (ms) before reporting red-box `AfStatus::Failed`.
    pub timeout_ms: f64,
}

impl Default for BaselineScanParams {
    fn default() -> Self {
        Self::canonical()
    }
}

impl BaselineScanParams {
    /// Exact retail GR IV `v1.21` operating point (`alpha = 0.50`).
    pub const fn canonical() -> Self {
        Self {
            alpha: 0.50,
            min_zaf_conf: 0.35,
            max_zaf_sigma_um: 48.0,
            contrast_gate_scale: 1.0,
            min_fine_steps: 3,
            max_fine_steps: 6,
            verify_reslew_um: None,
            min_caf_peak_snr: 2.5,
            coarse_step_pulses: 60,
            timeout_ms: 1_200.0,
        }
    }

    /// Smooth stock threshold sweep over `alpha ∈ [0.0, 1.0]` (`0.50` == [`Self::canonical`]).
    pub fn from_alpha(alpha: f64) -> Self {
        let a = alpha.clamp(0.0, 1.0);
        if (a - 0.50).abs() < 1e-6 {
            return Self::canonical();
        }
        let max_fine = (lerp(3.0, 10.0, a).round() as u8).max(3);
        let coarse = (lerp(84.0, 36.0, a).round() as i32).clamp(24, 100);
        let verify_reslew_um = if a >= 0.72 {
            Some(lerp(55.0, 28.0, (a - 0.72) / 0.28))
        } else {
            None
        };
        Self {
            alpha: a,
            min_zaf_conf: lerp(0.14, 0.62, a),
            max_zaf_sigma_um: lerp(85.0, 24.0, a),
            contrast_gate_scale: lerp(0.65, 1.35, a),
            min_fine_steps: 3,
            max_fine_steps: max_fine,
            verify_reslew_um,
            min_caf_peak_snr: lerp(1.2, 6.5, a),
            coarse_step_pulses: coarse,
            timeout_ms: 1_200.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StockState {
    Phase1Zaf,
    Phase1Verify {
        reslewed: bool,
    },
    Phase2FineCaf {
        dir: i32,
        steps_done: u8,
        flipped: bool,
        drops: u8,
    },
    PureCafCoarse {
        dir: i32,
        drops: u8,
        max_opt: i32,
        flipped: bool,
    },
    PureCafFine {
        dir: i32,
        center_opt: i32,
        steps_done: u8,
    },
}

/// Byte-faithful Stock Ricoh GR IV `v1.21` Hybrid AF-S (`ZafProcess` -> mandatory `CafProcess`)
/// and pure-CAF fallback controller:
/// 1. Async S1 arrival wait (`T_LV - u`) + fresh `SM=9` (`SVR = 0/1/3/7`) ZAF read + `1.0 ms` CPU.
/// 2. Primary `2,500 pps` ZAF slew (1-leg nominal `10p` lash) + `5.0 ms` settle.
/// 3. Post-move `SM=9` ZAF verify + `1.0 ms` CPU.
/// 4. Mandatory retail CAF mode switch (`SM=26` 400 Hz @ `EV +12`, `SM=23` 200 Hz @ `EV +6`,
///    `SM=21` 100 Hz @ `EV +5`, `SM=20` 50 Hz @ `EV +2/0`, `SM=20 SVR=1` 25 Hz @ `EV -2`; 1 masked
///    `VD_caf`) + `3 x 16p @ 1,500 pps` fine CDAF hill-climb + `10p` backlash reversal + `5.0 ms`
///    settle (+ 1 `VD_caf` dark confirm when `SM=20 SVR=1`).
/// 5. Pure-CAF fallback in `SM=26/23/21/20` at `1,500 pps` on outer-37% ROI, horizontal stripes,
///    or low-confidence PDAF.
#[derive(Debug, Clone)]
pub struct BaselineFrameController {
    params: BaselineScanParams,
    ctx: FrameControllerContext,
    state: StockState,
    caf_mode: SensorModeRequest,
    caf_samples: Vec<(i32, f64)>,
    seed_caf_luma: Option<f64>,
    last_noise_sd: f64,
    zaf_verified: bool,
}

impl Default for BaselineFrameController {
    fn default() -> Self {
        Self::new()
    }
}

impl BaselineFrameController {
    pub fn new() -> Self {
        Self::with_params(BaselineScanParams::canonical())
    }

    pub fn from_alpha(alpha: f64) -> Self {
        Self::with_params(BaselineScanParams::from_alpha(alpha))
    }

    pub fn with_params(params: BaselineScanParams) -> Self {
        Self {
            params,
            ctx: FrameControllerContext::for_ricoh_gr4(2.8, 45.0),
            state: StockState::Phase1Zaf,
            caf_mode: SensorModeRequest::new(SensorReadoutMode::Sm26Caf400, 0),
            caf_samples: Vec::with_capacity(MAX_CAF_SAMPLES),
            seed_caf_luma: None,
            last_noise_sd: 1.0,
            zaf_verified: false,
        }
    }

    pub const fn params(&self) -> &BaselineScanParams {
        &self.params
    }

    fn pick_baseline_phase<'a>(&self, frame: &'a AfFrameObs) -> Option<&'a PdafZoneSample> {
        if !frame.pdaf_enabled {
            return None;
        }
        let base_gate = self
            .ctx
            .base
            .profile
            .phase_detect()
            .array()?
            .contrast_gate_primary;
        let gate = base_gate * self.params.contrast_gate_scale;
        frame
            .obs
            .pdaf_zones
            .iter()
            .filter(|z| {
                z.in_pdaf_region
                    && z.contrast_l >= gate
                    && z.contrast_r >= gate
                    && z.confidence >= self.params.min_zaf_conf
                    && z.sigma_um <= self.params.max_zaf_sigma_um
            })
            .max_by(|a, b| {
                let ca = a.contrast_l.min(a.contrast_r);
                let cb = b.contrast_l.min(b.contrast_r);
                ca.total_cmp(&cb)
            })
    }

    fn record_caf(&mut self, frame: &AfFrameObs) -> (i32, f64) {
        align_seed_caf_sample_luma(
            &mut self.caf_samples,
            &mut self.seed_caf_luma,
            frame.obs.cdaf.luma,
        );
        let opt = nominal_opt_pulse(&frame.obs, self.ctx.base.profile.actuator());
        let (fv, sd) = extract_cdaf_fv(&frame.obs, false, 0);
        self.last_noise_sd = sd;
        if self.caf_samples.len() < MAX_CAF_SAMPLES {
            self.caf_samples.push((opt, fv));
        }
        (opt, fv)
    }

    fn dark_confirm_needed(&self) -> bool {
        matches!(self.caf_mode.mode, SensorReadoutMode::Sm20Caf50) && self.caf_mode.svr >= 1
    }

    fn finish_phase2_caf(&mut self, frame: &AfFrameObs, anchor_opt: i32) -> FrameAfCommand {
        let (peak_opt, best_fv, prom) = refine_trace_peak(&self.caf_samples);
        let peak_snr = best_fv / self.last_noise_sd.max(1e-9);
        let prom_snr = prom / self.last_noise_sd.max(1e-9);
        // If Phase 2 CDAF found a genuine contrast peak, move to it; if dark/noisy flat CDAF
        // after valid ZAF, reverse back to the ZAF verify anchor `anchor_opt`.
        let chosen_opt = if prom_snr >= 1.5 {
            clamp_opt_pulse(&self.ctx, peak_opt)
        } else {
            clamp_opt_pulse(&self.ctx, anchor_opt)
        };
        let status =
            if self.zaf_verified || peak_snr >= self.params.min_caf_peak_snr || prom_snr >= 1.5 {
                AfStatus::Locked
            } else {
                AfStatus::Failed
            };
        let target_motor = one_leg_motor_target(&self.ctx, &frame.obs, chosen_opt);
        FrameAfCommand::MoveAndFinish {
            via_pulse: None,
            target_pulse: target_motor,
            max_pps: self.ctx.base.profile.actuator().scan_velocity_sps,
            confirm_frame: self.dark_confirm_needed(),
            status,
        }
    }

    fn enter_pure_caf(&mut self, frame: &AfFrameObs) -> FrameAfCommand {
        self.caf_mode = default_caf_mode_from_gains(&frame.caf_gain_q13);
        self.caf_samples.clear();
        self.seed_caf_luma = None;
        let (cur_opt, _) = self.record_caf(frame);
        if self.caf_mode.normalized() != frame.active_mode().normalized() {
            self.seed_caf_luma = Some(frame.obs.cdaf.luma);
        }
        let row = self.caf_mode.mode.caf_table_row(self.caf_mode.svr);
        let pos_max = self.ctx.base.profile.actuator().pos_max_steps;
        let max_span = (pos_max - self.ctx.inf_pulse).max(1);
        let min_span =
            ((1_171.2 / self.ctx.base.um_per_pulse.max(0.1)).round() as i32).clamp(1, max_span);
        let cap_um = self.ctx.base.profile.contrast_scan().defoc_cap_um[row].max(1_200.0);
        let span_p =
            ((cap_um / self.ctx.base.um_per_pulse).round() as i32).clamp(min_span, max_span);
        let max_opt = if self.ctx.base.macro_mode {
            self.ctx.base.profile.actuator().pos_max_steps
        } else {
            (self.ctx.inf_pulse + span_p).min(self.ctx.base.profile.actuator().pos_max_steps)
        };
        // Sweep from near-infinity outward when starting deep in near range, else sweep Near.
        let step = self.params.coarse_step_pulses;
        let (dir, next_opt) = if cur_opt > self.ctx.inf_pulse + (max_opt - self.ctx.inf_pulse) / 2 {
            (-1, (cur_opt - step).max(self.ctx.inf_pulse))
        } else {
            (1, (cur_opt + step).min(max_opt))
        };
        self.state = StockState::PureCafCoarse {
            dir,
            drops: 0,
            max_opt,
            flipped: false,
        };
        let target = one_leg_motor_target(&self.ctx, &frame.obs, next_opt);
        FrameAfCommand::SwitchThenMove {
            mode_req: self.caf_mode,
            target_pulse: target,
            max_pps: self.ctx.base.profile.actuator().scan_velocity_sps,
            flyby: true,
        }
    }
}

impl FrameAfController for BaselineFrameController {
    fn name(&self) -> &str {
        "stock_gr4_v121"
    }

    fn supports_l1_fast_pdaf(&self) -> bool {
        false
    }

    fn reset(&mut self, ctx: &FrameControllerContext) {
        self.ctx = *ctx;
        self.state = StockState::Phase1Zaf;
        self.caf_mode = SensorModeRequest::new(SensorReadoutMode::Sm26Caf400, 0);
        self.caf_samples.clear();
        self.seed_caf_luma = None;
        self.last_noise_sd = 1.0;
        self.zaf_verified = false;
    }

    fn on_s1(&mut self, _cached_lv: Option<&AfFrameObs>) -> FrameAfCommand {
        // Stock GR IV v1.21 always syncs to the next SM=9 LV VD and integrates a fresh ZAF frame.
        FrameAfCommand::WaitFrames {
            mode_req: None,
            coadd_frames: 1,
            discard_inflight: true,
        }
    }

    fn step(&mut self, frame: &AfFrameObs) -> FrameAfCommand {
        let timeout = if self.ctx.base.macro_mode {
            1_800.0
        } else {
            self.params.timeout_ms
        };
        if frame.obs.timestamp_ms >= timeout {
            return FrameAfCommand::Finish(AfStatus::Failed);
        }
        let lens = *self.ctx.base.profile.actuator();
        let cur_opt = nominal_opt_pulse(&frame.obs, &lens);

        match self.state {
            StockState::Phase1Zaf => {
                if let Some(z) = self.pick_baseline_phase(frame) {
                    let dp = (z.phase_defocus_um / self.ctx.base.um_per_pulse).round() as i32;
                    let tgt_opt = clamp_opt_pulse(&self.ctx, cur_opt + dp);
                    let target = one_leg_motor_target(&self.ctx, &frame.obs, tgt_opt);
                    self.state = StockState::Phase1Verify { reslewed: false };
                    FrameAfCommand::MoveTo {
                        target_pulse: target,
                        max_pps: self.ctx.base.profile.actuator().max_velocity_sps,
                        flyby: false,
                        in_motion_read: false,
                        mode_req: None, // Stock ZAF never leaves SM=9.
                    }
                } else {
                    self.enter_pure_caf(frame)
                }
            }
            StockState::Phase1Verify { reslewed } => {
                let verify_zaf = self.pick_baseline_phase(frame).copied();
                self.zaf_verified = verify_zaf.is_some_and(|z| z.phase_defocus_um.abs() <= 90.0);
                if !reslewed {
                    if let (Some(thr_um), Some(z)) = (self.params.verify_reslew_um, verify_zaf) {
                        if z.phase_defocus_um.abs() > thr_um {
                            let dp =
                                (z.phase_defocus_um / self.ctx.base.um_per_pulse).round() as i32;
                            let tgt_opt = clamp_opt_pulse(&self.ctx, cur_opt + dp);
                            let target = one_leg_motor_target(&self.ctx, &frame.obs, tgt_opt);
                            if target != frame.obs.commanded_pulse {
                                self.state = StockState::Phase1Verify { reslewed: true };
                                return FrameAfCommand::MoveTo {
                                    target_pulse: target,
                                    max_pps: self.ctx.base.profile.actuator().max_velocity_sps,
                                    flyby: false,
                                    in_motion_read: false,
                                    mode_req: None,
                                };
                            }
                        }
                    }
                }
                // Mandatory Phase 2 CAF switch via retail Q13 gain ladder (ISO 6400 entry + ISO 1600 stepdown).
                self.caf_mode = default_caf_mode_from_gains(&frame.caf_gain_q13);
                self.caf_samples.clear();
                self.seed_caf_luma = None;
                self.record_caf(frame);
                if self.caf_mode.normalized() != frame.active_mode().normalized() {
                    self.seed_caf_luma = Some(frame.obs.cdaf.luma);
                }
                // Probe 1 continues in `motor_dir` by exact `16p` (staying inside soft bounds).
                let preferred = frame.obs.motor_dir.sign();
                let next_motor = frame.obs.commanded_pulse + preferred * fine_scan_step(&self.ctx);
                let dir = if (self.ctx.base.profile.actuator().pos_min_steps
                    ..=self.ctx.base.profile.actuator().pos_max_steps)
                    .contains(&next_motor)
                {
                    preferred
                } else {
                    -preferred
                };
                let target =
                    lens.clamp_pos(frame.obs.commanded_pulse + dir * fine_scan_step(&self.ctx));
                self.state = StockState::Phase2FineCaf {
                    dir,
                    steps_done: 1,
                    flipped: false,
                    drops: 0,
                };
                // Stock Stage 6 (1 masked VD_caf mode switch) -> Stage 7 step 1 (16p @ 1,500 pps + VD_caf).
                FrameAfCommand::SwitchThenMove {
                    mode_req: self.caf_mode,
                    target_pulse: target,
                    max_pps: self.ctx.base.profile.actuator().scan_velocity_sps,
                    flyby: true,
                }
            }
            StockState::Phase2FineCaf {
                mut dir,
                steps_done,
                mut flipped,
                mut drops,
            } => {
                align_seed_caf_sample_luma(
                    &mut self.caf_samples,
                    &mut self.seed_caf_luma,
                    frame.obs.cdaf.luma,
                );
                let anchor_opt = self.caf_samples.first().map_or(cur_opt, |s| s.0);
                let prev_best = self.caf_samples.iter().map(|s| s.1).fold(0.0_f64, f64::max);
                let (_, fv) = self.record_caf(frame);
                let climbing = fv > prev_best + 0.35 * self.last_noise_sd;
                if climbing {
                    drops = 0;
                } else {
                    drops = drops.saturating_add(1);
                }

                // After step 1, if FV dropped below the ZAF verify point, flip direction to bracket
                // across the peak (consumes 10p lash + 6p on step 2, reaches +6p past peak on step 3).
                if steps_done == 1 && !climbing && !flipped {
                    dir = -dir;
                    flipped = true;
                    drops = 0;
                }

                let reached_min = steps_done >= self.params.min_fine_steps;
                let reached_max = steps_done >= self.params.max_fine_steps;
                let next_raw = frame.obs.commanded_pulse + dir * fine_scan_step(&self.ctx);
                let hit_bound = !(self.ctx.base.profile.actuator().pos_min_steps
                    ..=self.ctx.base.profile.actuator().pos_max_steps)
                    .contains(&next_raw);

                if reached_max || (reached_min && (!climbing || drops >= 1 || hit_bound)) {
                    return self.finish_phase2_caf(frame, anchor_opt);
                }

                let next_dir = if hit_bound && !flipped {
                    flipped = true;
                    -dir
                } else if hit_bound {
                    return self.finish_phase2_caf(frame, anchor_opt);
                } else {
                    dir
                };
                let target = lens
                    .clamp_pos(frame.obs.commanded_pulse + next_dir * fine_scan_step(&self.ctx));
                self.state = StockState::Phase2FineCaf {
                    dir: next_dir,
                    steps_done: steps_done + 1,
                    flipped,
                    drops,
                };
                FrameAfCommand::MoveTo {
                    target_pulse: target,
                    max_pps: self.ctx.base.profile.actuator().scan_velocity_sps,
                    flyby: true,
                    in_motion_read: false,
                    mode_req: None,
                }
            }
            StockState::PureCafCoarse {
                dir,
                mut drops,
                max_opt,
                flipped,
            } => {
                align_seed_caf_sample_luma(
                    &mut self.caf_samples,
                    &mut self.seed_caf_luma,
                    frame.obs.cdaf.luma,
                );
                let start_opt = self.caf_samples.first().map_or(cur_opt, |s| s.0);
                let prev_best = self.caf_samples.iter().map(|s| s.1).fold(0.0_f64, f64::max);
                let (_, fv) = self.record_caf(frame);
                if fv > prev_best + 0.6 * self.last_noise_sd {
                    drops = 0;
                } else if prev_best > 2.2 * self.last_noise_sd {
                    drops = drops.saturating_add(1);
                }
                let next_opt = cur_opt + dir * self.params.coarse_step_pulses;
                let out_of_range = next_opt < self.ctx.inf_pulse || next_opt > max_opt;
                // If we hit one boundary without confirming a peak, sweep the opposite half too.
                if out_of_range
                    && !flipped
                    && drops < 2
                    && self.caf_samples.len() + 8 < MAX_CAF_SAMPLES
                {
                    let rev = -dir;
                    let alt = start_opt + rev * self.params.coarse_step_pulses;
                    if alt >= self.ctx.inf_pulse && alt <= max_opt {
                        self.state = StockState::PureCafCoarse {
                            dir: rev,
                            drops: 0,
                            max_opt,
                            flipped: true,
                        };
                        return FrameAfCommand::MoveTo {
                            target_pulse: one_leg_motor_target(&self.ctx, &frame.obs, alt),
                            max_pps: self.ctx.base.profile.actuator().scan_velocity_sps,
                            flyby: true,
                            in_motion_read: false,
                            mode_req: None,
                        };
                    }
                }
                if drops >= 2 || out_of_range || self.caf_samples.len() + 5 >= MAX_CAF_SAMPLES {
                    let (coarse_peak, best_fv, _) = refine_trace_peak(&self.caf_samples);
                    let peak_snr = best_fv / self.last_noise_sd.max(1e-9);
                    if peak_snr < self.params.min_caf_peak_snr * 0.8 {
                        return FrameAfCommand::Finish(AfStatus::Failed);
                    }
                    let center = clamp_opt_pulse(&self.ctx, coarse_peak);
                    let start = clamp_opt_pulse(&self.ctx, center - fine_scan_step(&self.ctx));
                    self.state = StockState::PureCafFine {
                        dir: 1,
                        center_opt: center,
                        steps_done: 0,
                    };
                    return FrameAfCommand::MoveTo {
                        target_pulse: one_leg_motor_target(&self.ctx, &frame.obs, start),
                        max_pps: self.ctx.base.profile.actuator().scan_velocity_sps,
                        flyby: true,
                        in_motion_read: false,
                        mode_req: None,
                    };
                }
                self.state = StockState::PureCafCoarse {
                    dir,
                    drops,
                    max_opt,
                    flipped,
                };
                FrameAfCommand::MoveTo {
                    target_pulse: one_leg_motor_target(&self.ctx, &frame.obs, next_opt),
                    max_pps: self.ctx.base.profile.actuator().scan_velocity_sps,
                    flyby: true,
                    in_motion_read: false,
                    mode_req: None,
                }
            }
            StockState::PureCafFine {
                dir,
                center_opt,
                steps_done,
            } => {
                self.record_caf(frame);
                if steps_done >= 2 {
                    let (peak_opt, best_fv, _) = refine_trace_peak(&self.caf_samples);
                    let peak_snr = best_fv / self.last_noise_sd.max(1e-9);
                    if peak_snr < self.params.min_caf_peak_snr {
                        return FrameAfCommand::Finish(AfStatus::Failed);
                    }
                    let final_opt = clamp_opt_pulse(&self.ctx, peak_opt);
                    return FrameAfCommand::MoveAndFinish {
                        via_pulse: None,
                        target_pulse: one_leg_motor_target(&self.ctx, &frame.obs, final_opt),
                        max_pps: self.ctx.base.profile.actuator().scan_velocity_sps,
                        confirm_frame: self.dark_confirm_needed(),
                        status: AfStatus::Locked,
                    };
                }
                let next_opt = clamp_opt_pulse(
                    &self.ctx,
                    center_opt + (i32::from(steps_done) * dir) * fine_scan_step(&self.ctx),
                );
                self.state = StockState::PureCafFine {
                    dir,
                    center_opt,
                    steps_done: steps_done + 1,
                };
                FrameAfCommand::MoveTo {
                    target_pulse: one_leg_motor_target(&self.ctx, &frame.obs, next_opt),
                    max_pps: self.ctx.base.profile.actuator().scan_velocity_sps,
                    flyby: true,
                    in_motion_read: false,
                    mode_req: None,
                }
            }
        }
    }
}

// =============================================================================
// Day-0 GR IV Ablation Ladder (`+L4` -> `+L4+L2` -> `+L4+L2+L1`)
// =============================================================================

/// Ordered rungs of the Day-0 GR IV `RTOS`-only AF controller ablation ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HybridLadderRung {
    /// Rung 1: Byte-faithful stock GR IV `v1.21` (`BaselineFrameController`).
    StockV121,
    /// Rung 2: `+L4` confidence-gated 1-shot closed-loop phase lock (skip redundant Phase 2 CAF).
    L4SkipCaf,
    /// Rung 3: `+L4 + L2` cached pre-S1 idle LiveView phase buffer with IMU gyro & age gating.
    L4L2PreS1,
    /// Rung 4: `+L4 + L2 + L1` EV/SNR-gated `SM=23` `200 Hz` / `SM=21` `100 Hz` ZAF verify &
    /// `SM=26` `400 Hz` CAF fallback (3-site `RTOS` gate patch; stock SPI registers).
    L4L2L1FastVerify,
}

impl HybridLadderRung {
    pub const ALL: [Self; 4] = [
        Self::StockV121,
        Self::L4SkipCaf,
        Self::L4L2PreS1,
        Self::L4L2L1FastVerify,
    ];

    pub const fn id(self) -> &'static str {
        match self {
            Self::StockV121 => "stock_gr4_v121",
            Self::L4SkipCaf => "day0_l4",
            Self::L4L2PreS1 => "day0_l4_l2",
            Self::L4L2L1FastVerify => "day0_l4_l2_l1",
        }
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::StockV121 => "1. Stock GR IV v1.21",
            Self::L4SkipCaf => "2. +L4 (1-shot phase, skip CAF tail)",
            Self::L4L2PreS1 => "3. +L4+L2 (gyro/age-gated pre-S1 LV)",
            Self::L4L2L1FastVerify => "4. +L4+L2+L1 (200/100 Hz verify + 400 Hz CAF)",
        }
    }

    pub const fn has_l2(self) -> bool {
        matches!(self, Self::L4L2PreS1 | Self::L4L2L1FastVerify)
    }

    pub const fn has_l1(self) -> bool {
        matches!(self, Self::L4L2L1FastVerify)
    }
}

/// Configuration for [`HybridLadderController`] (Rungs 2–4: `+L4`, `+L4+L2`, `+L4+L2+L1`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HybridLadderParams {
    pub rung: HybridLadderRung,
    /// Dimensionless Pareto threshold `alpha ∈ [0.0, 1.0]` (`0` = fastest, `1` = highest accuracy
    /// / strictest false-lock suppression).
    pub alpha: f64,
    pub min_pdaf_conf: f64,
    pub max_pdaf_sigma_um: f64,
    pub max_lock_sigma_um: f64,
    pub min_pkr: f64,
    pub min_hv_ratio: f64,
    pub max_clipped_frac: f64,
    /// Post-slew residual tolerance (µm) at `f/2.8` to lock immediately with zero micro-trim.
    pub verify_lock_tol_um: f64,
    /// Maximum post-slew residual (µm) eligible for single `MoveAndFinish` micro-trim without an
    /// additional verify exposure (`±12%` slope error stays `< 0.12 * direct_trim_max_um`).
    pub direct_trim_max_um: f64,
    /// Maximum closed-loop PDAF verify exposures (`0` = aggressive unverified jump, `1..=3` normal).
    pub max_verify_reads: u8,
    /// Whether to seat final focus moves on the canonical `+1` (`Near`) flank (cancels `±4p` lash).
    pub canonical_near_seat: bool,
    /// Pullback margin in pulses beyond nominal `10p` lash when seating (`5p` cancels `±4p` drift).
    pub seat_margin_pulses: i32,
    /// Maximum gyro angular rate (rad/s) allowed to trust a pre-S1 cached LV frame (`L2`).
    pub pre_s1_max_gyro_rad_s: f64,
    /// Maximum rotational smear (px) allowed to trust a pre-S1 cached LV frame (`L2`).
    pub pre_s1_max_smear_px: f64,
    /// Maximum frame age `u + 0.5 * T_exp` (ms) allowed to trust a pre-S1 cached LV frame (`L2`).
    pub pre_s1_max_age_ms: f64,
    /// Minimum reference 1-row IMX571 SNR to select `SM=23` `200 Hz` for PDAF (`L1`).
    pub l1_min_sm23_snr: f64,
    /// Minimum measured zone contrast to select `SM=21` `100 Hz` in `EV +2..+5` (`L1`).
    pub l1_min_sm21_contrast: f64,
    /// Diagnostic override forcing `SM=23` regardless of EV (always `false` in production/Day-0;
    /// used in unit tests to verify photon-starvation degradation at `EV <= +2`).
    pub force_sm23_all_ev: bool,
    /// Coarse CDAF fallback step in pulses (`1,500 pps`).
    pub caf_coarse_step_pulses: i32,
    /// Minimum CDAF peak SNR required to emit green-box `AfStatus::Locked`.
    pub caf_min_peak_snr: f64,
    /// Gyro smear veto threshold (px) during CDAF sampling.
    pub caf_gyro_veto_px: f64,
    /// Enable 2-frame stationary co-add in low light (`EV <= 1.5`) when single-frame PDAF is marginal.
    pub allow_low_light_coadd: bool,
    /// Search budget (ms) before failing cleanly rather than hunting indefinitely.
    pub budget_ms: f64,
}

impl HybridLadderParams {
    /// Smoothly maps `alpha ∈ [0.0, 1.0]` onto a consistent Day-0 controller parameter vector for
    /// `rung` (`L4SkipCaf`, `L4L2PreS1`, or `L4L2L1FastVerify`). All three rungs share identical
    /// thresholds at the same `alpha` so any Pareto shift comes purely from the enabled lever.
    pub fn from_alpha(rung: HybridLadderRung, alpha: f64) -> Self {
        let a = alpha.clamp(0.0, 1.0);
        let max_verify_reads = if a < 0.08 {
            0
        } else if a < 0.48 {
            1
        } else if a < 0.82 {
            2
        } else {
            3
        };
        Self {
            rung,
            alpha: a,
            min_pdaf_conf: lerp(0.18, 0.36, a),
            max_pdaf_sigma_um: lerp(72.0, 58.0, a),
            max_lock_sigma_um: lerp(38.0, 13.5, a),
            min_pkr: lerp(0.13, 0.28, a),
            min_hv_ratio: 0.12,
            max_clipped_frac: 0.20,
            verify_lock_tol_um: lerp(27.0, 7.5, a),
            direct_trim_max_um: lerp(150.0, 38.0, a),
            max_verify_reads,
            canonical_near_seat: a >= 0.28,
            seat_margin_pulses: 5,
            pre_s1_max_gyro_rad_s: 0.085,
            pre_s1_max_smear_px: 1.5,
            pre_s1_max_age_ms: 42.0,
            l1_min_sm23_snr: 8.0,
            l1_min_sm21_contrast: lerp(13.0, 18.0, a),
            force_sm23_all_ev: false,
            caf_coarse_step_pulses: (lerp(72.0, 34.0, a).round() as i32).clamp(24, 90),
            caf_min_peak_snr: lerp(2.0, 9.5, a),
            caf_gyro_veto_px: 2.0,
            allow_low_light_coadd: a >= 0.68,
            budget_ms: lerp(340.0, 950.0, a),
        }
    }

    /// Canonical balanced knee operating point (`alpha = 0.55`).
    pub fn canonical(rung: HybridLadderRung) -> Self {
        Self::from_alpha(rung, 0.55)
    }
}

#[derive(Debug, Clone, Copy)]
struct FusedPhase {
    defocus_um: f64,
    sigma_um: f64,
    contrast: f64,
    pkr: f64,
    valid: bool,
    marginal_for_coadd: bool,
}

impl FusedPhase {
    const fn invalid(marginal_for_coadd: bool) -> Self {
        Self {
            defocus_um: 0.0,
            sigma_um: 999.0,
            contrast: 0.0,
            pkr: 0.0,
            valid: false,
            marginal_for_coadd,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Day0State {
    Initial,
    Verify {
        reads_done: u8,
    },
    CafCoarse {
        dir: i32,
        drops: u8,
        min_opt: i32,
        max_opt: i32,
        veto_retries: u8,
        flipped: bool,
    },
    CafFine {
        center_opt: i32,
        step_p: i32,
        probe_idx: u8,
        veto_retries: u8,
    },
}

/// `#![no_std]` Day-0 GR IV controller implementing Rungs 2 (`+L4`), 3 (`+L4+L2`), and
/// 4 (`+L4+L2+L1`) of the RTOS-only Pareto ablation ladder.
#[derive(Debug, Clone)]
pub struct HybridLadderController {
    params: HybridLadderParams,
    ctx: FrameControllerContext,
    state: Day0State,
    coadded_initial: bool,
    caf_mode: SensorModeRequest,
    caf_samples: Vec<(i32, f64)>,
    seed_caf_luma: Option<f64>,
    last_noise_sd: f64,
}

impl HybridLadderController {
    pub fn new(params: HybridLadderParams) -> Self {
        Self {
            params,
            ctx: FrameControllerContext::for_ricoh_gr4(2.8, 45.0),
            state: Day0State::Initial,
            coadded_initial: false,
            caf_mode: SensorModeRequest::new(SensorReadoutMode::Sm26Caf400, 0),
            caf_samples: Vec::with_capacity(MAX_CAF_SAMPLES),
            seed_caf_luma: None,
            last_noise_sd: 1.0,
        }
    }

    pub fn from_alpha(rung: HybridLadderRung, alpha: f64) -> Self {
        Self::new(HybridLadderParams::from_alpha(rung, alpha))
    }

    pub const fn params(&self) -> &HybridLadderParams {
        &self.params
    }

    fn subject_mask(frame: &AfFrameObs) -> u16 {
        frame
            .subject_prior
            .or(frame.obs.subject_hint)
            .map_or(0, |h| h.active_partial_mask())
    }

    /// Foreground-aware, alias/specular/horizontal-stripe-safe multi-zone PDAF fusion.
    fn fuse_pdaf(&self, frame: &AfFrameObs, is_verify: bool) -> FusedPhase {
        if !frame.pdaf_enabled {
            return FusedPhase::invalid(false);
        }
        let gate = if frame.obs.coadded_frames > 1 {
            4.6
        } else {
            5.0
        };
        let min_conf = self.params.min_pdaf_conf;
        let subj_mask = Self::subject_mask(frame);
        let sigma_cap = if is_verify {
            self.params.max_pdaf_sigma_um * 1.15
        } else {
            self.params.max_pdaf_sigma_um
        };

        let mut cands: [(f64, f64, f64, f64, f64); 9] = [(0.0, 999.0, 0.0, 0.0, 0.0); 9];
        let mut n = 0usize;
        let mut marginal = false;

        for z in &frame.obs.pdaf_zones {
            if !z.in_pdaf_region || n >= 9 {
                continue;
            }
            if subj_mask != 0 && z.zone_id < 9 && (subj_mask & (1 << z.zone_id)) == 0 {
                continue;
            }
            if z.hv_ratio < self.params.min_hv_ratio
                || z.clipped_fraction > self.params.max_clipped_frac
            {
                continue;
            }
            let c_min = z.contrast_l.min(z.contrast_r);
            if c_min >= gate * 0.55 && z.pkr >= self.params.min_pkr * 0.8 && z.sigma_um <= 110.0 {
                marginal = true;
            }
            if c_min < gate
                || z.pkr < self.params.min_pkr
                || z.confidence < min_conf
                || z.sigma_um > sigma_cap
            {
                continue;
            }
            cands[n] = (
                z.phase_defocus_um,
                z.sigma_um.max(1.5),
                c_min,
                z.pkr,
                z.roi_weight.max(0.25),
            );
            n += 1;
        }

        if n == 0 {
            return FusedPhase::invalid(marginal);
        }

        // Near-subject cluster selection: sort by descending `phase_defocus_um` (larger z' = closer)
        // and prefer the nearest coherent cluster when foreground & background separate by > 55 µm.
        for i in 1..n {
            let mut j = i;
            while j > 0 && cands[j].0 > cands[j - 1].0 {
                cands.swap(j, j - 1);
                j -= 1;
            }
        }

        let mut best_score = -1.0_f64;
        let mut best = FusedPhase::invalid(false);
        let max_def = cands[0].0;
        let min_def = cands[n - 1].0;
        let split_scene = (max_def - min_def) > 55.0 && n >= 3;

        for i in 0..n {
            let seed_d = cands[i].0;
            let seed_tol = (2.6 * cands[i].1).clamp(24.0, 95.0);
            let mut w_sum = 0.0;
            let mut d_sum = 0.0;
            let mut c_max = 0.0_f64;
            let mut pkr_sum = 0.0;
            let mut count = 0usize;
            for &(d, sd, c, pkr, rw) in &cands[..n] {
                if (d - seed_d).abs() <= seed_tol {
                    let w = rw / (sd * sd);
                    w_sum += w;
                    d_sum += w * d;
                    c_max = c_max.max(c);
                    pkr_sum += w * pkr;
                    count += 1;
                }
            }
            if w_sum <= 0.0 {
                continue;
            }
            let mean_d = d_sum / w_sum;
            // Require >= 2 supporting zones for a near-cluster preference when >= 3 zones exist
            // so a single noisy outlier cannot hijack a clean majority cluster.
            let near_bonus = if split_scene && (count >= 2 || n == 2) {
                let rel = ((mean_d - min_def) / (max_def - min_def).max(1.0)).clamp(0.0, 1.0);
                1.0 + 2.4 * rel
            } else {
                1.0
            };
            let score = (count as f64) * w_sum.sqrt() * near_bonus;
            if score > best_score {
                best_score = score;
                best = FusedPhase {
                    defocus_um: mean_d,
                    // Conservative inter-zone correlation floor (0.55x single-zone sigma).
                    sigma_um: (1.0 / w_sum.sqrt()).max(0.55 * cands[i].1),
                    contrast: c_max,
                    pkr: pkr_sum / w_sum,
                    valid: true,
                    marginal_for_coadd: false,
                };
            }
        }
        best
    }

    /// Returns `true` when the active ROI is strictly outside PDAF coverage or purely horizontal
    /// (so waiting for another PDAF frame is wasted time).
    fn pdaf_structurally_unavailable(&self, frame: &AfFrameObs) -> bool {
        if frame.obs.pdaf_zones.is_empty() {
            return true;
        }
        let any_in = frame.obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
        if !any_in {
            return true;
        }
        frame.pdaf_enabled
            && frame
                .obs
                .pdaf_zones
                .iter()
                .filter(|z| z.in_pdaf_region)
                .all(|z| z.hv_ratio < 0.10)
    }

    /// Selects the fastest reliable post-slew PDAF verify readout mode:
    /// - Without L1: always stock idle LV `SM=9` (`SVR = 0/1/3/7`).
    /// - With L1: selects `SM=23` (`199.96 Hz / 5.001 ms`) at `EV >= +5` when IMX571 1-row
    ///   `SNR(EV, SM=23) >= 8.0` (`EV +12 -> 36.8`, `EV +6 -> 10.0`), `SM=21` (`100.03 Hz /
    ///   9.997 ms`) in `EV +1.8..+5` on high-contrast targets, and `SM=9` (+ `SVR`) in dim light
    ///   so short-exposure readout never starves photons.
    fn select_pdaf_verify_mode(
        &self,
        frame: &AfFrameObs,
        measured_contrast: f64,
    ) -> SensorModeRequest {
        let lv = idle_lv_mode(frame.obs.ev, frame.af_aperture_f);
        if !self.params.rung.has_l1() {
            return lv;
        }
        let sm23 = SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0);
        if self.params.force_sm23_all_ev {
            return sm23;
        }
        let snr23 = phase_snr(
            &self.ctx.base.profile,
            frame.obs.ev,
            frame.af_aperture_f,
            sm23,
            48.0,
            0.35,
            self.ctx.base.profile.sensor().read_noise_e,
        );
        // Scale by observed contrast on low-contrast indoor subjects so EV +6 low-contrast doesn't
        // drop below the correlation cliff in a 5 ms exposure.
        let contrast_ok = frame.obs.ev >= 8.5 || measured_contrast >= 9.5;
        if frame.obs.ev >= 5.0 && snr23 >= self.params.l1_min_sm23_snr && contrast_ok {
            return sm23;
        }
        let sm21 = SensorModeRequest::new(SensorReadoutMode::Sm21Caf100, 0);
        let snr21_3row = phase_snr(
            &self.ctx.base.profile,
            frame.obs.ev,
            frame.af_aperture_f,
            sm21,
            144.0,
            0.50,
            self.ctx.base.profile.sensor().read_noise_e,
        );
        if frame.obs.ev >= 1.8
            && snr21_3row >= 7.0
            && measured_contrast >= self.params.l1_min_sm21_contrast
        {
            return sm21;
        }
        lv
    }

    /// Selects the CDAF fallback sensor mode (`SM=26` 400 Hz kept down to `EV +5.61` in L1;
    /// stock retail stepdown ladder in L4/L2).
    fn select_caf_mode(&self, frame: &AfFrameObs) -> SensorModeRequest {
        if !self.params.rung.has_l1() {
            return default_caf_mode_from_gains(&frame.caf_gain_q13);
        }
        if self.params.force_sm23_all_ev {
            return SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0);
        }
        let g = &frame.caf_gain_q13;
        if g[0] < CAF_ENTRY_GAIN_Q13 {
            // Keep SM=26 400 Hz all the way down to EV_100 +5.61 (ISO 6400).
            SensorModeRequest::new(SensorReadoutMode::Sm26Caf400, 0)
        } else if g[1] < CAF_ENTRY_GAIN_Q13 {
            SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0)
        } else if g[2] < CAF_ENTRY_GAIN_Q13 {
            SensorModeRequest::new(SensorReadoutMode::Sm21Caf100, 0)
        } else if g[3] < CAF_DARK_SVR1_GAIN_Q13 {
            SensorModeRequest::new(SensorReadoutMode::Sm20Caf50, 0)
        } else {
            SensorModeRequest::new(SensorReadoutMode::Sm20Caf50, 1)
        }
    }

    /// Issues a focus move to `desired_opt` (canonical Near-flank seated when enabled, else 1-leg
    /// nominal lash), hiding any `mode_req` 1-VD switch mask inside the motor slew.
    fn move_to_opt(
        &self,
        frame: &AfFrameObs,
        desired_opt: i32,
        max_pps: u16,
        mode_req: Option<SensorModeRequest>,
    ) -> FrameAfCommand {
        let opt = clamp_opt_pulse(&self.ctx, desired_opt);
        let lens = self.ctx.base.profile.actuator();
        let req = mode_req.filter(|&r| r.normalized() != frame.active_mode());
        if self.params.canonical_near_seat {
            let target = lens.clamp_pos(opt);
            if let Some(via) = plan_canonical_near_via(
                lens,
                frame.obs.commanded_pulse,
                frame.obs.motor_dir,
                target,
                self.params.seat_margin_pulses,
            ) {
                return FrameAfCommand::MoveVia {
                    via_pulse: via,
                    target_pulse: target,
                    max_pps,
                    mode_req: req,
                };
            }
            return FrameAfCommand::MoveTo {
                target_pulse: target,
                max_pps,
                flyby: false,
                in_motion_read: false,
                mode_req: req,
            };
        }
        FrameAfCommand::MoveTo {
            target_pulse: one_leg_motor_target(&self.ctx, &frame.obs, opt),
            max_pps,
            flyby: false,
            in_motion_read: false,
            mode_req: req,
        }
    }

    /// Issues a terminal focus move (or immediate `Finish` if already at `desired_opt`).
    fn move_and_lock(&self, frame: &AfFrameObs, desired_opt: i32, max_pps: u16) -> FrameAfCommand {
        let opt = clamp_opt_pulse(&self.ctx, desired_opt);
        let lens = self.ctx.base.profile.actuator();
        if self.params.canonical_near_seat {
            let target = lens.clamp_pos(opt);
            if frame.obs.motor_dir == MotorDir::Near && frame.obs.commanded_pulse == target {
                return FrameAfCommand::Finish(AfStatus::Locked);
            }
            let via = plan_canonical_near_via(
                lens,
                frame.obs.commanded_pulse,
                frame.obs.motor_dir,
                target,
                self.params.seat_margin_pulses,
            );
            FrameAfCommand::MoveAndFinish {
                via_pulse: via,
                target_pulse: target,
                max_pps,
                confirm_frame: false,
                status: AfStatus::Locked,
            }
        } else {
            let target = one_leg_motor_target(&self.ctx, &frame.obs, opt);
            if target == frame.obs.commanded_pulse {
                FrameAfCommand::Finish(AfStatus::Locked)
            } else {
                FrameAfCommand::MoveAndFinish {
                    via_pulse: None,
                    target_pulse: target,
                    max_pps,
                    confirm_frame: false,
                    status: AfStatus::Locked,
                }
            }
        }
    }

    fn launch_from_pdaf(&mut self, frame: &AfFrameObs, p: FusedPhase) -> FrameAfCommand {
        let lens = *self.ctx.base.profile.actuator();
        let cur_opt = nominal_opt_pulse(&frame.obs, &lens);
        let ap_scale = (self.ctx.shooting_aperture_f / 2.8).clamp(1.0, 4.0);
        let lock_tol = self.params.verify_lock_tol_um * ap_scale;
        let dp = (p.defocus_um / self.ctx.base.um_per_pulse).round() as i32;
        let tgt_opt = clamp_opt_pulse(&self.ctx, cur_opt + dp);

        // Already in critical focus on a fresh, seated, high-confidence frame.
        if !frame.is_pre_s1_cached
            && p.defocus_um.abs() <= lock_tol
            && p.sigma_um <= self.params.max_lock_sigma_um * ap_scale
            && (!self.params.canonical_near_seat || frame.obs.motor_dir == MotorDir::Near)
        {
            return FrameAfCommand::Finish(AfStatus::Locked);
        }

        // Ultra-fast unverified open-loop endpoint (`alpha < 0.08`): locks right after 1 slew
        // (fast on nominal plant, vulnerable to ±12% slope randomization — demonstrating why
        // 5 ms SM=23 closed-loop verify dominates under domain randomization).
        if self.params.max_verify_reads == 0
            && p.sigma_um <= self.params.max_lock_sigma_um * ap_scale
        {
            return self.move_and_lock(
                frame,
                tgt_opt,
                self.ctx.base.profile.actuator().max_velocity_sps,
            );
        }

        let verify_mode = self.select_pdaf_verify_mode(frame, p.contrast);
        self.state = Day0State::Verify { reads_done: 1 };
        self.move_to_opt(
            frame,
            tgt_opt,
            self.ctx.base.profile.actuator().max_velocity_sps,
            Some(verify_mode),
        )
    }

    fn enter_caf_fallback(&mut self, frame: &AfFrameObs, local_around_cur: bool) -> FrameAfCommand {
        self.caf_mode = self.select_caf_mode(frame);
        self.caf_samples.clear();
        self.seed_caf_luma = None;
        let cur_opt = nominal_opt_pulse(&frame.obs, self.ctx.base.profile.actuator());
        let mask = Self::subject_mask(frame);
        let (fv, sd) = extract_cdaf_fv(&frame.obs, true, mask);
        self.last_noise_sd = sd;
        let smear = effective_gyro_smear_px(&self.ctx, &frame.obs);
        let pre_ok = !frame.is_pre_s1_cached
            || (frame.gyro_omega_rad_s() <= self.params.pre_s1_max_gyro_rad_s
                && frame.frame_age_ms <= self.params.pre_s1_max_age_ms);
        if pre_ok && smear <= self.params.caf_gyro_veto_px {
            self.caf_samples.push((cur_opt, fv));
            if self.caf_mode.normalized() != frame.active_mode().normalized() {
                self.seed_caf_luma = Some(frame.obs.cdaf.luma);
            }
        }

        if local_around_cur {
            // Post-PDAF local symmetric 3-point fine CDAF bracket (`center - step`, `center`,
            // `center + step`) instead of abandoning the verified PDAF neighborhood.
            let step_p = fine_scan_step(&self.ctx).max(4);
            let start_opt = clamp_opt_pulse(&self.ctx, cur_opt - step_p);
            self.caf_samples.clear();
            self.seed_caf_luma = None;
            self.state = Day0State::CafFine {
                center_opt: cur_opt,
                step_p,
                probe_idx: 0,
                veto_retries: 0,
            };
            let req = (self.caf_mode.normalized() != frame.active_mode()).then_some(self.caf_mode);
            return FrameAfCommand::MoveTo {
                target_pulse: one_leg_motor_target(&self.ctx, &frame.obs, start_opt),
                max_pps: self.ctx.base.profile.actuator().scan_velocity_sps,
                flyby: true,
                in_motion_read: false,
                mode_req: req,
            };
        }

        let step = self.params.caf_coarse_step_pulses;
        let (min_opt, max_opt) = if self.ctx.base.macro_mode {
            (
                self.ctx.inf_pulse,
                self.ctx.base.profile.actuator().pos_max_steps,
            )
        } else {
            // Street-to-close range covering 0.25 m..inf (~1,440 um = 197p) on initial search.
            let span = if self.params.alpha >= 0.75 { 320 } else { 220 };
            (
                self.ctx.inf_pulse,
                (self.ctx.inf_pulse + span).min(self.ctx.base.profile.actuator().pos_max_steps),
            )
        };
        let mid = (min_opt + max_opt) / 2;
        let (dir, next_opt) = if cur_opt > mid {
            (-1, (cur_opt - step).max(min_opt))
        } else {
            (1, (cur_opt + step).min(max_opt))
        };
        self.state = Day0State::CafCoarse {
            dir,
            drops: 0,
            min_opt,
            max_opt,
            veto_retries: 0,
            flipped: false,
        };
        let req = (self.caf_mode.normalized() != frame.active_mode()).then_some(self.caf_mode);
        FrameAfCommand::MoveTo {
            target_pulse: one_leg_motor_target(&self.ctx, &frame.obs, next_opt),
            max_pps: self.ctx.base.profile.actuator().scan_velocity_sps,
            flyby: true,
            in_motion_read: false,
            mode_req: req,
        }
    }
}

impl FrameAfController for HybridLadderController {
    fn name(&self) -> &str {
        self.params.rung.id()
    }

    fn supports_l1_fast_pdaf(&self) -> bool {
        self.params.rung.has_l1()
    }

    fn reset(&mut self, ctx: &FrameControllerContext) {
        self.ctx = *ctx;
        self.state = Day0State::Initial;
        self.coadded_initial = false;
        self.caf_mode = SensorModeRequest::new(SensorReadoutMode::Sm26Caf400, 0);
        self.caf_samples.clear();
        self.seed_caf_luma = None;
        self.last_noise_sd = 1.0;
    }

    fn on_s1(&mut self, cached_lv: Option<&AfFrameObs>) -> FrameAfCommand {
        if !self.params.rung.has_l2() {
            return FrameAfCommand::WaitFrames {
                mode_req: None,
                coadd_frames: 1,
                discard_inflight: true,
            };
        }
        let Some(cached) = cached_lv else {
            return FrameAfCommand::WaitFrames {
                mode_req: None,
                coadd_frames: 1,
                discard_inflight: false,
            };
        };

        // L2 IMU gyro pan/shake & frame-age staleness gate.
        let omega = cached.gyro_omega_rad_s();
        let smear_px = effective_gyro_smear_px(&self.ctx, &cached.obs);
        if omega > self.params.pre_s1_max_gyro_rad_s || smear_px > self.params.pre_s1_max_smear_px {
            // Camera was actively panning: discard both cached and smeared in-flight frames.
            // With L1 in bright/indoor light, switch directly to SM=23 (5+5=10 ms vs 25 ms SM=9).
            let fast_fresh = if self.params.rung.has_l1()
                && (self.params.force_sm23_all_ev || cached.obs.ev >= 5.5)
            {
                Some(SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0))
            } else {
                None
            };
            return FrameAfCommand::WaitFrames {
                mode_req: fast_fresh,
                coadd_frames: 1,
                discard_inflight: true,
            };
        }

        if cached.frame_age_ms > self.params.pre_s1_max_age_ms {
            // Stale low-light frame: consume the fresher in-flight VD at `T_LV - u` (or force SM=23
            // in the blind-SM=23 diagnostic mode).
            let req = self
                .params
                .force_sm23_all_ev
                .then_some(SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0));
            return FrameAfCommand::WaitFrames {
                mode_req: req,
                coadd_frames: 1,
                discard_inflight: false,
            };
        }

        if self.params.force_sm23_all_ev {
            return FrameAfCommand::WaitFrames {
                mode_req: Some(SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0)),
                coadd_frames: 1,
                discard_inflight: false,
            };
        }

        let p = self.fuse_pdaf(cached, false);
        if p.valid {
            return self.launch_from_pdaf(cached, p);
        }

        if self.pdaf_structurally_unavailable(cached) || !p.marginal_for_coadd {
            // Cached pre-S1 LV already proves PDAF is absent or well below threshold (with static
            // IMU & fresh age): start CAF immediately at t = 0 instead of wasting 25-200 ms on a
            // duplicate SM=9 wait.
            return self.enter_caf_fallback(cached, false);
        }

        // Marginal/dim cached LV: wait only `T_LV - u` for the already-integrating in-flight VD.
        FrameAfCommand::WaitFrames {
            mode_req: None,
            coadd_frames: 1,
            discard_inflight: false,
        }
    }

    fn step(&mut self, frame: &AfFrameObs) -> FrameAfCommand {
        let budget = if self.ctx.base.macro_mode {
            self.params.budget_ms.max(1_200.0)
        } else {
            self.params.budget_ms
        };
        if frame.obs.timestamp_ms >= budget {
            return FrameAfCommand::Finish(AfStatus::Failed);
        }
        let lens = *self.ctx.base.profile.actuator();
        let cur_opt = nominal_opt_pulse(&frame.obs, &lens);
        let ap_scale = (self.ctx.shooting_aperture_f / 2.8).clamp(1.0, 4.0);

        match self.state {
            Day0State::Initial => {
                let p = self.fuse_pdaf(frame, false);
                if p.valid {
                    return self.launch_from_pdaf(frame, p);
                }
                if !self.coadded_initial
                    && self.params.allow_low_light_coadd
                    && p.marginal_for_coadd
                    && frame.obs.ev <= 1.5
                    && !self.params.force_sm23_all_ev
                {
                    self.coadded_initial = true;
                    return FrameAfCommand::WaitFrames {
                        mode_req: None,
                        coadd_frames: 2,
                        discard_inflight: false,
                    };
                }
                self.enter_caf_fallback(frame, false)
            }
            Day0State::Verify { reads_done } => {
                let p = self.fuse_pdaf(frame, true);
                if p.valid {
                    let abs_res = p.defocus_um.abs();
                    let lock_tol = self.params.verify_lock_tol_um * ap_scale;
                    let lock_sig = self.params.max_lock_sigma_um * ap_scale;
                    // L4 1-shot closed-loop phase lock: zero Phase 2 CAF switch/wobble/reversal!
                    if abs_res <= lock_tol && p.sigma_um <= lock_sig {
                        if self.params.canonical_near_seat && frame.obs.motor_dir != MotorDir::Near
                        {
                            return self.move_and_lock(
                                frame,
                                cur_opt,
                                self.ctx.base.profile.actuator().max_velocity_sps,
                            );
                        }
                        return FrameAfCommand::Finish(AfStatus::Locked);
                    }
                    let dp = (p.defocus_um / self.ctx.base.um_per_pulse).round() as i32;
                    let tgt_opt = clamp_opt_pulse(&self.ctx, cur_opt + dp);
                    if abs_res <= self.params.direct_trim_max_um * ap_scale
                        && p.sigma_um <= lock_sig
                    {
                        return self.move_and_lock(
                            frame,
                            tgt_opt,
                            self.ctx.base.profile.actuator().max_velocity_sps,
                        );
                    }
                    if reads_done < self.params.max_verify_reads {
                        let next_mode = self.select_pdaf_verify_mode(frame, p.contrast);
                        self.state = Day0State::Verify {
                            reads_done: reads_done + 1,
                        };
                        return self.move_to_opt(
                            frame,
                            tgt_opt,
                            self.ctx.base.profile.actuator().max_velocity_sps,
                            Some(next_mode),
                        );
                    }
                    if p.sigma_um <= lock_sig * 1.15 && p.pkr >= self.params.min_pkr {
                        return self.move_and_lock(
                            frame,
                            tgt_opt,
                            self.ctx.base.profile.actuator().max_velocity_sps,
                        );
                    }
                } else if frame.sensor_mode != SensorReadoutMode::Sm9Lv60
                    && !self.params.force_sm23_all_ev
                    && reads_done <= self.params.max_verify_reads
                {
                    // Fast verify mode had insufficient SNR on this patch: recover in full SM=9 LV.
                    let lv = idle_lv_mode(frame.obs.ev, frame.af_aperture_f);
                    self.state = Day0State::Verify {
                        reads_done: reads_done + 1,
                    };
                    return FrameAfCommand::WaitFrames {
                        mode_req: Some(lv),
                        coadd_frames: 1,
                        discard_inflight: false,
                    };
                }
                self.enter_caf_fallback(frame, true)
            }
            Day0State::CafCoarse {
                dir,
                mut drops,
                min_opt,
                max_opt,
                veto_retries,
                flipped,
            } => {
                let smear = effective_gyro_smear_px(&self.ctx, &frame.obs);
                if smear > self.params.caf_gyro_veto_px && veto_retries < 2 {
                    self.state = Day0State::CafCoarse {
                        dir,
                        drops,
                        min_opt,
                        max_opt,
                        veto_retries: veto_retries + 1,
                        flipped,
                    };
                    return FrameAfCommand::WaitFrames {
                        mode_req: None,
                        coadd_frames: 1,
                        discard_inflight: false,
                    };
                }
                align_seed_caf_sample_luma(
                    &mut self.caf_samples,
                    &mut self.seed_caf_luma,
                    frame.obs.cdaf.luma,
                );
                let start_opt = self.caf_samples.first().map_or(cur_opt, |s| s.0);
                let mask = Self::subject_mask(frame);
                let (fv, sd) = extract_cdaf_fv(&frame.obs, true, mask);
                self.last_noise_sd = sd;
                let prev_best = self.caf_samples.iter().map(|s| s.1).fold(0.0_f64, f64::max);
                if self.caf_samples.len() < MAX_CAF_SAMPLES {
                    self.caf_samples.push((cur_opt, fv));
                }
                if fv > prev_best + 0.7 * sd {
                    drops = 0;
                } else if prev_best > (self.params.caf_min_peak_snr * 0.75).max(2.0) * sd
                    && fv < prev_best * 0.88
                {
                    drops = drops.saturating_add(1);
                }

                let step = self.params.caf_coarse_step_pulses;
                // Immediate gradient flip: if sample 1 dropped sharply from a clear sample 0 flank,
                // reverse right away instead of walking to the boundary first.
                if !flipped
                    && self.caf_samples.len() == 2
                    && prev_best > 2.8 * sd
                    && fv < prev_best * 0.86
                {
                    let rev = -dir;
                    let alt = start_opt + rev * step;
                    if alt >= min_opt && alt <= max_opt {
                        self.state = Day0State::CafCoarse {
                            dir: rev,
                            drops: 0,
                            min_opt,
                            max_opt,
                            veto_retries: 0,
                            flipped: true,
                        };
                        return FrameAfCommand::MoveTo {
                            target_pulse: one_leg_motor_target(&self.ctx, &frame.obs, alt),
                            max_pps: self.ctx.base.profile.actuator().scan_velocity_sps,
                            flyby: true,
                            in_motion_read: false,
                            mode_req: None,
                        };
                    }
                }
                let next_opt = cur_opt + dir * step;
                let out_of_range = next_opt < min_opt || next_opt > max_opt;
                if out_of_range
                    && !flipped
                    && drops < 2
                    && self.caf_samples.len() + 8 < MAX_CAF_SAMPLES
                {
                    let rev = -dir;
                    let alt = start_opt + rev * step;
                    if alt >= min_opt && alt <= max_opt {
                        self.state = Day0State::CafCoarse {
                            dir: rev,
                            drops: 0,
                            min_opt,
                            max_opt,
                            veto_retries: 0,
                            flipped: true,
                        };
                        return FrameAfCommand::MoveTo {
                            target_pulse: one_leg_motor_target(&self.ctx, &frame.obs, alt),
                            max_pps: self.ctx.base.profile.actuator().scan_velocity_sps,
                            flyby: true,
                            in_motion_read: false,
                            mode_req: None,
                        };
                    }
                }
                if drops >= 2 || out_of_range || self.caf_samples.len() + 5 >= MAX_CAF_SAMPLES {
                    let (peak_opt, best_fv, prom) = refine_trace_peak(&self.caf_samples);
                    let peak_snr = best_fv / sd.max(1e-9);
                    let prom_snr = prom / sd.max(1e-9);
                    if peak_snr < self.params.caf_min_peak_snr * 0.75 || prom_snr < 1.4 {
                        return FrameAfCommand::Finish(AfStatus::Failed);
                    }
                    let fine_step = (step / 3).clamp(8, fine_scan_step(&self.ctx));
                    let center = clamp_opt_pulse(&self.ctx, peak_opt);
                    let first = clamp_opt_pulse(&self.ctx, center - fine_step);
                    self.state = Day0State::CafFine {
                        center_opt: center,
                        step_p: fine_step,
                        probe_idx: 0,
                        veto_retries: 0,
                    };
                    return FrameAfCommand::MoveTo {
                        target_pulse: one_leg_motor_target(&self.ctx, &frame.obs, first),
                        max_pps: self.ctx.base.profile.actuator().scan_velocity_sps,
                        flyby: true,
                        in_motion_read: false,
                        mode_req: None,
                    };
                }

                self.state = Day0State::CafCoarse {
                    dir,
                    drops,
                    min_opt,
                    max_opt,
                    veto_retries: 0,
                    flipped,
                };
                FrameAfCommand::MoveTo {
                    target_pulse: one_leg_motor_target(&self.ctx, &frame.obs, next_opt),
                    max_pps: self.ctx.base.profile.actuator().scan_velocity_sps,
                    flyby: true,
                    in_motion_read: false,
                    mode_req: None,
                }
            }
            Day0State::CafFine {
                center_opt,
                step_p,
                probe_idx,
                veto_retries,
            } => {
                let smear = effective_gyro_smear_px(&self.ctx, &frame.obs);
                if smear > self.params.caf_gyro_veto_px && veto_retries < 2 {
                    self.state = Day0State::CafFine {
                        center_opt,
                        step_p,
                        probe_idx,
                        veto_retries: veto_retries + 1,
                    };
                    return FrameAfCommand::WaitFrames {
                        mode_req: None,
                        coadd_frames: 1,
                        discard_inflight: false,
                    };
                }
                let mask = Self::subject_mask(frame);
                let (fv, sd) = extract_cdaf_fv(&frame.obs, true, mask);
                self.last_noise_sd = sd;
                if self.caf_samples.len() < MAX_CAF_SAMPLES {
                    self.caf_samples.push((cur_opt, fv));
                }
                // Three fine probes: `center - step`, `center`, `center + step`.
                if probe_idx >= 2 {
                    let (peak_opt, best_fv, prom) = refine_trace_peak(&self.caf_samples);
                    let peak_snr = best_fv / sd.max(1e-9);
                    let prom_snr = prom / sd.max(1e-9);
                    if peak_snr < self.params.caf_min_peak_snr
                        || prom_snr < (0.35 * self.params.caf_min_peak_snr).max(1.5)
                    {
                        return FrameAfCommand::Finish(AfStatus::Failed);
                    }
                    return self.move_and_lock(
                        frame,
                        peak_opt,
                        self.ctx.base.profile.actuator().max_velocity_sps,
                    );
                }
                let next_opt = if probe_idx == 0 {
                    center_opt
                } else {
                    clamp_opt_pulse(&self.ctx, center_opt + step_p)
                };
                self.state = Day0State::CafFine {
                    center_opt,
                    step_p,
                    probe_idx: probe_idx + 1,
                    veto_retries: 0,
                };
                FrameAfCommand::MoveTo {
                    target_pulse: one_leg_motor_target(&self.ctx, &frame.obs, next_opt),
                    max_pps: self.ctx.base.profile.actuator().scan_velocity_sps,
                    flyby: true,
                    in_motion_read: false,
                    mode_req: None,
                }
            }
        }
    }
}

/// Polymorphic `#![no_std]` wrapper spanning all 4 Day-0 GR IV ablation rungs under a uniform
/// `(rung, alpha)` constructor.
#[derive(Debug, Clone)]
pub enum LadderController {
    Stock(BaselineFrameController),
    Day0(HybridLadderController),
}

impl LadderController {
    pub fn from_alpha(rung: HybridLadderRung, alpha: f64) -> Self {
        match rung {
            HybridLadderRung::StockV121 => Self::Stock(BaselineFrameController::from_alpha(alpha)),
            _ => Self::Day0(HybridLadderController::from_alpha(rung, alpha)),
        }
    }

    pub fn canonical(rung: HybridLadderRung) -> Self {
        match rung {
            HybridLadderRung::StockV121 => Self::Stock(BaselineFrameController::new()),
            _ => Self::Day0(HybridLadderController::new(HybridLadderParams::canonical(
                rung,
            ))),
        }
    }
}

impl FrameAfController for LadderController {
    fn name(&self) -> &str {
        match self {
            Self::Stock(c) => c.name(),
            Self::Day0(c) => c.name(),
        }
    }

    fn supports_l1_fast_pdaf(&self) -> bool {
        match self {
            Self::Stock(c) => c.supports_l1_fast_pdaf(),
            Self::Day0(c) => c.supports_l1_fast_pdaf(),
        }
    }

    fn reset(&mut self, ctx: &FrameControllerContext) {
        match self {
            Self::Stock(c) => c.reset(ctx),
            Self::Day0(c) => c.reset(ctx),
        }
    }

    fn observe_pre_s1(&mut self, obs: &AfFrameObs) -> Option<crate::readout::PreTriggerMotorCmd> {
        match self {
            Self::Stock(c) => c.observe_pre_s1(obs),
            Self::Day0(c) => c.observe_pre_s1(obs),
        }
    }

    fn on_s1(&mut self, cached_lv: Option<&AfFrameObs>) -> FrameAfCommand {
        match self {
            Self::Stock(c) => c.on_s1(cached_lv),
            Self::Day0(c) => c.on_s1(cached_lv),
        }
    }

    fn step(&mut self, obs: &AfFrameObs) -> FrameAfCommand {
        match self {
            Self::Stock(c) => c.step(obs),
            Self::Day0(c) => c.step(obs),
        }
    }
}

impl BaselineScanParams {
    pub fn for_profile(profile: &CameraProfile) -> Self {
        let coarse =
            ((439.20 / profile.lens.image_plane_um_per_step.max(0.1)).round() as i32).max(6);
        Self {
            coarse_step_pulses: coarse,
            ..Self::default()
        }
    }
}

impl BaselineFrameController {
    pub fn for_profile(profile: &CameraProfile) -> Self {
        Self::with_params(BaselineScanParams::for_profile(profile))
    }
}

impl HybridLadderParams {
    pub fn for_mode(profile: &CameraProfile, mode: OperatingMode) -> Self {
        Self::for_knob(profile, OperatingKnob::from_mode(mode))
    }

    pub fn for_knob(profile: &CameraProfile, knob: OperatingKnob) -> Self {
        let q = knob.quality_weight.clamp(0.0, 1.0);
        let rung = if knob.low_power {
            HybridLadderRung::L4L2PreS1
        } else {
            HybridLadderRung::L4L2L1FastVerify
        };
        let mut p = Self::from_alpha(rung, q);
        let act = profile.actuator();
        if !act.requires_anti_backlash() {
            p.canonical_near_seat = false;
            p.seat_margin_pulses = 0;
        }
        let dof_scale =
            (profile.lens.critical_half_dof_um(profile.lens.min_f_number) / 21.0).clamp(0.35, 3.0);
        p.verify_lock_tol_um *= dof_scale;
        p.max_lock_sigma_um *= dof_scale.sqrt();
        p.caf_coarse_step_pulses = ((p.caf_coarse_step_pulses as f64)
            * (7.32 / profile.lens.image_plane_um_per_step.max(0.1)))
        .round()
        .clamp(4.0, 240.0) as i32;
        if profile.imu().present {
            p.pre_s1_max_gyro_rad_s = profile.imu().pan_veto_rad_s;
        }
        p
    }
}

impl HybridLadderController {
    pub fn for_mode(profile: &CameraProfile, mode: OperatingMode) -> Self {
        Self::new(HybridLadderParams::for_mode(profile, mode))
    }

    pub fn for_knob(profile: &CameraProfile, knob: OperatingKnob) -> Self {
        Self::new(HybridLadderParams::for_knob(profile, knob))
    }
}
