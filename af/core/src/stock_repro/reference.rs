//! Clean-room reference-camera stock AF baselines:
//! - [`RefDualPixelStockAf`]: full-frame Dual-Pixel direct-defocus proportional-predictive
//!   VCM/USM-class servo AF (`ref_ff_dualpixel`).
//! - [`RefCompactCdafStockAf`]: classical 60/120 Hz contrast-only 3-phase hill-climb with
//!   backlash-compensated `+/-2` step probe, 3-point parabolic fit, unidirectional finish,
//!   and `+/-1.5` step AF-C micro-wobble clearing `14`-step reversal (`ref_compact_cdaf`).

use super::{
    cdaf_snr, finite_f32, finite_f64, luma_to_dn, parabolic_peak_3pt, round_half_away_i32,
    StockAfConfig, StockAfDescriptor, StockAreaMode, StockDetection, StockFocusMode, StockFrameObs,
    StockPlantBounds, StockProvenance, StockRoi, StockStepOutput, StockSubjectPart,
};
use crate::profile::CameraProfile;
use crate::types::{AfCommand, AfStatus, MotorDir};
use serde::{Deserialize, Serialize};

pub const REF_DUALPIXEL_DESCRIPTOR: StockAfDescriptor = StockAfDescriptor {
    profile_id: "ref_ff_dualpixel",
    label: "Reference FF Dual-Pixel Servo (Literature Model)",
    short_label: "FF Dual-Pixel Servo",
    mechanism_summary: "100%-fill 1D horizontal Dual-Pixel closed-loop PDAF at 120 Hz with \
        2-frame AF-S confirm, adaptive alpha-beta-gamma AF-C servo, and CDAF fallback only on \
        pure horizontal edges (no obstacle mask, lens-only).",
    provenance: StockProvenance::ReferenceLiterature,
    detection:
        "60 Hz simultaneous auto-subject + eye/face/head/body priority (no mutual exclusion)",
    tracking: "Velocity-predicted ROI coast (600 ms occlusion hold, 1,500 ms exit hold)",
    fusion: "Full-frame 1D Dual-Pixel PDAF (g=0.96, 0.65/0.85 DoF lock); CDAF only below c=0.15",
    drive: "8,000 sps (62.5 mm/s) low-lash VCM/USM servo, 2.0 ms overhead, 0.20 DoF deadband",
    has_eye_af: true,
    has_subject_dnn: true,
    uses_obstacle_mask: false,
    uses_axial_ibis: false,
};

pub const REF_COMPACT_CDAF_DESCRIPTOR: StockAfDescriptor = StockAfDescriptor {
    profile_id: "ref_compact_cdaf",
    label: "Reference Compact CDAF (Literature Model)",
    short_label: "Compact CDAF Climb",
    mechanism_summary: "Classical 60/120 Hz isotropic contrast-only 3-phase hill-climb (0% PDAF): \
        backlash-compensated +/-2-step probe, 4-step coarse sweep, 1-step fine 3-pt parabolic fit \
        with unidirectional finish, and +/-1.5-step AF-C micro-wobble (no obstacle mask, lens-only).",
    provenance: StockProvenance::ReferenceLiterature,
    detection: "15 Hz classical face-box only (no eye or animal/vehicle DNN)",
    tracking: "Centroid/color-histogram patch tracker (200 ms hold, 400 ms exit, no depth gate)",
    fusion: "0% PDAF; unsigned isotropic contrast (8% wobble / 35% re-climb in AF-C, zero lead)",
    drive: "1,800 slew / 1,200 scan sps stepper, 14-step backlash cleared on every reversal",
    has_eye_af: false,
    has_subject_dnn: false,
    uses_obstacle_mask: false,
    uses_axial_ibis: false,
};

const DP_GAIN_AFS: f64 = 0.96;
const DP_TAU_PD_HI: f64 = 0.35;
const DP_TAU_PD_LO: f64 = 0.15;
const DP_EPS_LOCK_AFS: f64 = 0.65;
const DP_EPS_LOCK_AFC: f64 = 0.85;
const DP_EPS_DEADBAND: f64 = 0.20;
const DP_OVERHEAD_MS: f64 = 2.0;
const DP_ALPHA: f64 = 0.72;
const DP_BETA: f64 = 0.35;
const DP_GAMMA: f64 = 0.06;
const DP_HOLD_MS: f64 = 600.0;
const DP_EXIT_MS: f64 = 1_500.0;
const DP_DETECT_PERIOD_MS: f64 = 1_000.0 / 60.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DpState {
    Phase,
    CdafFallback,
    Done,
}

/// Full-frame Dual-Pixel proportional-predictive VCM/USM-class reference controller.
#[derive(Debug, Clone, Copy)]
pub struct RefDualPixelStockAf {
    state: DpState,
    confirm_frames: u8,
    phase_steps: u8,
    filter_init: bool,
    z_hat_um: f64,
    v_hat_um_s: f64,
    a_hat_um_s2: f64,
    occl_ms: f64,
    last_detect_ms: f64,
    detect_init: bool,
    active_roi: StockRoi,
    roi_vx: f32,
    roi_vy: f32,
    has_subject: bool,
    selected_part: Option<StockSubjectPart>,
    active_id: u16,
    miss_ms: f64,
    cdaf_dir: i32,
    cdaf_best_p: i32,
    cdaf_best_fv: f64,
    cdaf_prev: (i32, f64),
    cdaf_prev2: (i32, f64),
    cdaf_drops: u8,
    cdaf_reversed: bool,
    cdaf_samples: u16,
}

impl RefDualPixelStockAf {
    pub fn new(cfg: &StockAfConfig) -> Self {
        let (w, h) = match cfg.area {
            StockAreaMode::Pinpoint => (0.03, 0.04),
            StockAreaMode::Zone | StockAreaMode::AutoAreaCenter => (0.28, 0.28),
            StockAreaMode::AutoArea | StockAreaMode::WideTracking => (0.90, 0.90),
            StockAreaMode::SinglePoint | StockAreaMode::Tracking => (0.06, 0.08),
        };
        Self {
            state: DpState::Phase,
            confirm_frames: 0,
            phase_steps: 0,
            filter_init: false,
            z_hat_um: 0.0,
            v_hat_um_s: 0.0,
            a_hat_um_s2: 0.0,
            occl_ms: 0.0,
            last_detect_ms: 0.0,
            detect_init: false,
            active_roi: StockRoi::from_center_size(0.5, 0.5, w, h),
            roi_vx: 0.0,
            roi_vy: 0.0,
            has_subject: false,
            selected_part: None,
            active_id: 0,
            miss_ms: 0.0,
            cdaf_dir: 1,
            cdaf_best_p: 0,
            cdaf_best_fv: -1.0,
            cdaf_prev: (0, 0.0),
            cdaf_prev2: (0, 0.0),
            cdaf_drops: 0,
            cdaf_reversed: false,
            cdaf_samples: 0,
        }
    }

    /// Number of phase-drive moves issued since reset.
    #[inline]
    pub const fn phase_steps(&self) -> u8 {
        self.phase_steps
    }

    fn part_rank(part: StockSubjectPart) -> u8 {
        match part {
            StockSubjectPart::EyeLeft | StockSubjectPart::EyeRight => 5,
            StockSubjectPart::Face => 4,
            StockSubjectPart::Head | StockSubjectPart::Helmet | StockSubjectPart::Cockpit => 3,
            StockSubjectPart::Body => 2,
            StockSubjectPart::Whole => 1,
        }
    }

    fn update_tracking(&mut self, obs: &StockFrameObs<'_>, dt_ms: f64) {
        if let Some([tx, ty]) = obs.tap_xy {
            let (w, h) = (self.active_roi.width(), self.active_roi.height());
            self.active_roi = StockRoi::from_center_size(tx, ty, w, h);
            self.has_subject = false;
            self.selected_part = None;
            self.miss_ms = 0.0;
            self.filter_init = false;
            self.occl_ms = 0.0;
        }
        let now = finite_f64(obs.timestamp_ms, 0.0);
        let run_det = !self.detect_init || (now - self.last_detect_ms) >= DP_DETECT_PERIOD_MS - 0.5;
        if !run_det {
            if self.has_subject && self.miss_ms > 0.0 && self.miss_ms <= DP_HOLD_MS {
                self.coast_roi(dt_ms);
            }
            return;
        }
        let elapsed_s = if self.detect_init {
            ((now - self.last_detect_ms).max(dt_ms) * 1e-3) as f32
        } else {
            (dt_ms * 1e-3) as f32
        };
        self.detect_init = true;
        self.last_detect_ms = now;

        // Simultaneous auto-subject + eye/face/head/body (no mutual exclusion).
        let mut best: Option<(&StockDetection, f32)> = None;
        for d in obs.detections {
            if !d.roi.is_valid() || !d.score.is_finite() || d.score < 0.25 {
                continue;
            }
            let same_bonus = if self.has_subject && d.candidate_id == self.active_id {
                0.35
            } else {
                0.0
            };
            let rank = f32::from(Self::part_rank(d.part)) * 2.0 + d.score + same_bonus;
            if best.is_none_or(|(_, br)| rank > br) {
                best = Some((d, rank));
            }
        }
        if let Some((det, _)) = best {
            let (ox, oy) = self.active_roi.center();
            let (nx, ny) = det.roi.clamp_unit().center();
            if self.has_subject && det.candidate_id == self.active_id && elapsed_s > 1e-4 {
                self.roi_vx = ((nx - ox) / elapsed_s).clamp(-3.0, 3.0);
                self.roi_vy = ((ny - oy) / elapsed_s).clamp(-3.0, 3.0);
            } else {
                self.roi_vx = 0.0;
                self.roi_vy = 0.0;
            }
            self.active_roi = det.roi.clamp_unit();
            self.has_subject = true;
            self.selected_part = Some(det.part);
            self.active_id = det.candidate_id;
            self.miss_ms = 0.0;
        } else if self.has_subject {
            self.miss_ms += f64::from(elapsed_s) * 1_000.0;
            if self.miss_ms <= DP_HOLD_MS {
                // Non-detect sub-ticks already coasted by their own `dt_ms`.
                self.coast_roi(dt_ms);
            } else if self.miss_ms > DP_EXIT_MS {
                self.has_subject = false;
                self.selected_part = None;
                self.roi_vx = 0.0;
                self.roi_vy = 0.0;
            }
        } else {
            let (w, h) = (self.active_roi.width(), self.active_roi.height());
            self.active_roi = StockRoi::from_center_size(
                finite_f64(obs.roi_norm[0], 0.5) as f32,
                finite_f64(obs.roi_norm[1], 0.5) as f32,
                w,
                h,
            );
        }
    }

    fn coast_roi(&mut self, dt_ms: f64) {
        let dt_s = (dt_ms * 1e-3) as f32;
        let (cx, cy) = self.active_roi.center();
        self.active_roi = StockRoi::from_center_size(
            cx + self.roi_vx * dt_s,
            cy + self.roi_vy * dt_s,
            self.active_roi.width(),
            self.active_roi.height(),
        );
    }

    fn reduce_pdaf(
        obs: &StockFrameObs<'_>,
        profile: &CameraProfile,
        roi: StockRoi,
        dof_um: f64,
    ) -> Option<(f64, f64)> {
        let (cx, cy) = roi.center();
        if !profile
            .body
            .phase_detect
            .contains_normalized(f64::from(cx), f64::from(cy))
        {
            return None;
        }
        // Sub-cell center/pupil-weighted spatial binning: anchor on the strongest
        // center-weighted valid zone, then pool only zones agreeing with that anchor
        // within `3 * half_dof` so background corners inside a face/body box do not
        // pull shallow-DoF focus off the subject (still unmasked: a foreground
        // occluder covering the center zone still captures the anchor).
        let zone_weight = |z: &crate::types::PdafZoneSample| -> Option<(f64, f64)> {
            if !z.in_pdaf_region || !z.phase_defocus_um.is_finite() || !z.confidence.is_finite() {
                return None;
            }
            let hv = finite_f64(z.hv_ratio, 1.0).clamp(0.0, 1.0);
            if hv <= 0.05 {
                return None;
            }
            let c_eff = (z.confidence.clamp(0.0, 1.0) * hv).clamp(0.0, 1.0);
            let rw = finite_f64(z.roi_weight, 1.0).clamp(0.05, 1.0);
            let w = c_eff * rw * rw;
            (w > 0.0).then_some((c_eff, w))
        };
        let mut anchor: Option<(f64, f64)> = None;
        for z in obs.pdaf_zones {
            if let Some((_, w)) = zone_weight(z) {
                if anchor.is_none_or(|(_, bw)| w > bw) {
                    anchor = Some((z.phase_defocus_um, w));
                }
            }
        }
        let (anchor_z, _) = anchor?;
        let gate_um = (3.0 * dof_um).max(15.0);
        let mut w_sum = 0.0;
        let mut z_sum = 0.0;
        let mut c_sum = 0.0;
        for z in obs.pdaf_zones {
            if let Some((c_eff, w)) = zone_weight(z) {
                if (z.phase_defocus_um - anchor_z).abs() <= gate_um {
                    w_sum += w;
                    z_sum += w * z.phase_defocus_um;
                    c_sum += w * c_eff;
                }
            }
        }
        if w_sum <= 0.0 {
            None
        } else {
            Some((z_sum / w_sum, (c_sum / w_sum).clamp(0.0, 1.0)))
        }
    }

    fn move_ms(delta_steps: u32, pps: u16) -> f64 {
        if delta_steps == 0 {
            0.0
        } else {
            DP_OVERHEAD_MS + (f64::from(delta_steps) / f64::from(pps.max(1))) * 1_000.0
        }
    }

    pub(crate) fn step(
        &mut self,
        obs: &StockFrameObs<'_>,
        cfg: &StockAfConfig,
        bounds: &StockPlantBounds,
        profile: &CameraProfile,
        max_pps: u16,
    ) -> StockStepOutput {
        let dt_ms = obs.safe_dt_ms(1_000.0 / 120.0);
        self.update_tracking(obs, dt_ms);
        let cur_p = bounds.clamp_pos(obs.commanded_pulse);
        let dof_um = bounds.half_dof_um(obs.aperture_f);
        let low_light = finite_f64(obs.ev, 8.0) < -4.0;

        if matches!(
            cfg.mode,
            StockFocusMode::Snap | StockFocusMode::FullPressSnap
        ) {
            let tgt = bounds.distance_to_pulse(cfg.snap_distance.meters(), bounds.um_per_pulse);
            let dp = tgt.abs_diff(cur_p);
            return self.out(
                AfCommand::MoveAndFinish {
                    via_pulse: None,
                    target_pulse: tgt,
                    max_pps,
                    status: AfStatus::Locked,
                },
                Some(AfStatus::Locked),
                false,
                low_light,
                Self::move_ms(dp, max_pps),
            );
        }

        let is_cont = matches!(
            cfg.mode,
            StockFocusMode::AfC | StockFocusMode::AfF | StockFocusMode::Movie
        );
        if !is_cont && self.state == DpState::Done {
            return self.out(
                AfCommand::Finish(AfStatus::Locked),
                Some(AfStatus::Locked),
                true,
                low_light,
                0.0,
            );
        }

        let pd = Self::reduce_pdaf(obs, profile, self.active_roi, dof_um);
        if let Some((dz_um, conf)) = pd {
            if conf >= DP_TAU_PD_LO {
                self.state = DpState::Phase;
                if !is_cont {
                    if dz_um.abs() <= DP_EPS_LOCK_AFS * dof_um && conf >= DP_TAU_PD_HI {
                        self.confirm_frames = self.confirm_frames.saturating_add(1);
                        if self.confirm_frames >= 2 {
                            self.state = DpState::Done;
                            return self.out(
                                AfCommand::Finish(AfStatus::Locked),
                                Some(AfStatus::Locked),
                                true,
                                low_light,
                                0.0,
                            );
                        }
                        return self.out(
                            AfCommand::Capture { frames: 1 },
                            None,
                            true,
                            low_light,
                            0.0,
                        );
                    }
                    self.confirm_frames = 0;
                    let gain = if conf >= DP_TAU_PD_HI {
                        DP_GAIN_AFS
                    } else {
                        0.75
                    };
                    let step_p = round_half_away_i32(gain * dz_um / bounds.um_per_pulse);
                    if step_p == 0 {
                        self.confirm_frames = 2;
                        self.state = DpState::Done;
                        return self.out(
                            AfCommand::Finish(AfStatus::Locked),
                            Some(AfStatus::Locked),
                            true,
                            low_light,
                            0.0,
                        );
                    }
                    let tgt = bounds.clamp_pos(cur_p.saturating_add(step_p));
                    self.phase_steps = self.phase_steps.saturating_add(1);
                    return self.out(
                        AfCommand::MoveTo {
                            target_pulse: tgt,
                            max_pps,
                            flyby: false,
                        },
                        None,
                        true,
                        low_light,
                        Self::move_ms(tgt.abs_diff(cur_p), max_pps),
                    );
                }

                // Continuous 120 Hz adaptive alpha-beta-gamma servo in absolute extension (um).
                let cur_z = f64::from(cur_p - bounds.inf_pulse) * bounds.um_per_pulse;
                let meas_z = cur_z + dz_um;
                let dt_s = (dt_ms * 1e-3).clamp(0.001, 0.5);
                if !self.filter_init {
                    self.z_hat_um = meas_z;
                    self.v_hat_um_s = 0.0;
                    self.a_hat_um_s2 = 0.0;
                    self.filter_init = true;
                    self.occl_ms = 0.0;
                } else {
                    let z_pred = self.z_hat_um
                        + self.v_hat_um_s * dt_s
                        + 0.5 * self.a_hat_um_s2 * dt_s * dt_s;
                    let v_pred = self.v_hat_um_s + self.a_hat_um_s2 * dt_s;
                    let innov = meas_z - z_pred;
                    if innov.abs() > 14.0 * dof_um {
                        self.occl_ms += dt_ms;
                        if self.occl_ms < DP_HOLD_MS {
                            // Coast with damped velocity and zeroed acceleration clamped to the
                            // physical stroke so a held jump cannot integrate away to an endstop.
                            let z_lo =
                                f64::from(bounds.pos_min - bounds.inf_pulse) * bounds.um_per_pulse;
                            let z_hi =
                                f64::from(bounds.pos_max - bounds.inf_pulse) * bounds.um_per_pulse;
                            self.a_hat_um_s2 = 0.0;
                            self.v_hat_um_s *= 1.0 - (4.0 * dt_s).min(0.8);
                            self.z_hat_um =
                                (self.z_hat_um + self.v_hat_um_s * dt_s).clamp(z_lo, z_hi);
                        } else {
                            // Re-seed cleanly after occlusion hold expires instead of injecting
                            // a multi-hundred-ms step jump into velocity and acceleration.
                            self.occl_ms = 0.0;
                            self.z_hat_um = meas_z;
                            self.v_hat_um_s = 0.0;
                            self.a_hat_um_s2 = 0.0;
                        }
                    } else {
                        self.occl_ms = 0.0;
                        let scale = (0.6 + 0.4 * conf).clamp(0.4, 1.0);
                        let a = (DP_ALPHA * scale).clamp(0.2, 0.95);
                        let b = (DP_BETA * scale).clamp(0.05, 0.6);
                        let g = (DP_GAMMA * scale).clamp(0.0, 0.15);
                        self.z_hat_um = z_pred + a * innov;
                        self.v_hat_um_s = (v_pred + (b / dt_s) * innov).clamp(-80_000.0, 80_000.0);
                        self.a_hat_um_s2 = (self.a_hat_um_s2 + (2.0 * g / (dt_s * dt_s)) * innov)
                            .clamp(-200_000.0, 200_000.0);
                    }
                }
                let lead_s = (DP_OVERHEAD_MS + dt_ms) * 1e-3;
                let z_cmd = self.z_hat_um + self.v_hat_um_s * lead_s;
                let err_um = z_cmd - cur_z;
                let status = (dz_um.abs() <= DP_EPS_LOCK_AFC * dof_um).then_some(AfStatus::Locked);
                if err_um.abs() <= DP_EPS_DEADBAND * dof_um {
                    return self.out(
                        AfCommand::Capture { frames: 1 },
                        status,
                        true,
                        low_light,
                        0.0,
                    );
                }
                let dp = round_half_away_i32(err_um / bounds.um_per_pulse);
                let tgt = bounds.clamp_pos(cur_p.saturating_add(dp));
                if tgt == cur_p {
                    return self.out(
                        AfCommand::Capture { frames: 1 },
                        status,
                        true,
                        low_light,
                        0.0,
                    );
                }
                self.phase_steps = self.phase_steps.saturating_add(1);
                return self.out(
                    AfCommand::MoveTo {
                        target_pulse: tgt,
                        max_pps,
                        flyby: true,
                    },
                    status,
                    true,
                    low_light,
                    Self::move_ms(tgt.abs_diff(cur_p), max_pps),
                );
            }
        }

        // In continuous AF with an active phase track, hold briefly across transient single-frame
        // low-light PDAF dropouts (using the existing `DP_HOLD_MS` grace window) before stepping
        // a `2 * DoF` CDAF sweep; fresh phase-blind targets (`!filter_init`, e.g. horizontal
        // blinds) still enter CDAF fallback immediately on frame 0.
        if is_cont && self.filter_init && self.state == DpState::Phase {
            self.occl_ms += dt_ms;
            if self.occl_ms < DP_HOLD_MS {
                let dt_s = (dt_ms * 1e-3).clamp(0.001, 0.5);
                let z_lo = f64::from(bounds.pos_min - bounds.inf_pulse) * bounds.um_per_pulse;
                let z_hi = f64::from(bounds.pos_max - bounds.inf_pulse) * bounds.um_per_pulse;
                self.a_hat_um_s2 = 0.0;
                self.v_hat_um_s *= 1.0 - (4.0 * dt_s).min(0.8);
                self.z_hat_um = (self.z_hat_um + self.v_hat_um_s * dt_s).clamp(z_lo, z_hi);
                return self.out(
                    AfCommand::Capture { frames: 1 },
                    None,
                    false,
                    low_light,
                    0.0,
                );
            }
        }

        // CDAF fallback (pure horizontal edge / c_pd < 0.15).
        if self.state != DpState::CdafFallback {
            self.cdaf_best_fv = -1.0;
            self.cdaf_best_p = cur_p;
            self.cdaf_drops = 0;
            self.cdaf_reversed = false;
        }
        self.state = DpState::CdafFallback;
        let fv = cdaf_snr(
            obs.cdaf.fv_hi,
            obs.cdaf.noise_floor_est,
            luma_to_dn(obs.cdaf.luma),
        );
        self.cdaf_samples = self.cdaf_samples.saturating_add(1);
        if fv > self.cdaf_best_fv {
            self.cdaf_best_fv = fv;
            self.cdaf_best_p = cur_p;
            self.cdaf_drops = 0;
        } else if self.cdaf_best_fv > 2.0 && fv <= 0.85 * self.cdaf_best_fv {
            self.cdaf_drops = self.cdaf_drops.saturating_add(1);
        }
        let scan_pps = max_pps.clamp(1, 6_000);
        if self.cdaf_drops >= 2 && self.cdaf_best_fv > 2.0 {
            let pk = if self.cdaf_prev.0 == self.cdaf_best_p {
                round_half_away_i32(parabolic_peak_3pt(
                    (f64::from(self.cdaf_prev2.0), self.cdaf_prev2.1),
                    (f64::from(self.cdaf_prev.0), self.cdaf_prev.1),
                    (f64::from(cur_p), fv),
                ))
            } else {
                self.cdaf_best_p
            };
            let tgt = bounds.clamp_pos(pk);
            self.cdaf_drops = 0;
            if is_cont {
                return self.out(
                    AfCommand::MoveTo {
                        target_pulse: tgt,
                        max_pps,
                        flyby: false,
                    },
                    Some(AfStatus::Locked),
                    false,
                    low_light,
                    Self::move_ms(tgt.abs_diff(cur_p), max_pps),
                );
            }
            self.state = DpState::Done;
            return self.out(
                AfCommand::MoveAndFinish {
                    via_pulse: None,
                    target_pulse: tgt,
                    max_pps,
                    status: AfStatus::Locked,
                },
                Some(AfStatus::Locked),
                false,
                low_light,
                Self::move_ms(tgt.abs_diff(cur_p), max_pps),
            );
        }
        self.cdaf_prev2 = self.cdaf_prev;
        self.cdaf_prev = (cur_p, fv);
        let stride = round_half_away_i32((2.0 * dof_um) / bounds.um_per_pulse).max(2);
        let next = cur_p.saturating_add(self.cdaf_dir * stride);
        if next > bounds.pos_max || next < bounds.pos_min {
            if !self.cdaf_reversed {
                self.cdaf_reversed = true;
                self.cdaf_dir = -self.cdaf_dir;
                let tgt = bounds.clamp_pos(cur_p.saturating_add(self.cdaf_dir * stride));
                return self.out(
                    AfCommand::MoveTo {
                        target_pulse: tgt,
                        max_pps: scan_pps,
                        flyby: true,
                    },
                    None,
                    false,
                    low_light,
                    Self::move_ms(tgt.abs_diff(cur_p), scan_pps),
                );
            }
            if !is_cont {
                return self.out(
                    AfCommand::Finish(AfStatus::Failed),
                    Some(AfStatus::Failed),
                    false,
                    low_light,
                    0.0,
                );
            }
            self.cdaf_reversed = false;
            self.cdaf_dir = -self.cdaf_dir;
        }
        let tgt = bounds.clamp_pos(next);
        self.out(
            AfCommand::MoveTo {
                target_pulse: tgt,
                max_pps: scan_pps,
                flyby: true,
            },
            None,
            false,
            low_light,
            Self::move_ms(tgt.abs_diff(cur_p), scan_pps),
        )
    }

    fn out(
        &self,
        command: AfCommand,
        status: Option<AfStatus>,
        pdaf_active: bool,
        low_light_flag: bool,
        estimated_move_ms: f64,
    ) -> StockStepOutput {
        StockStepOutput {
            command,
            status,
            active_roi: self.active_roi,
            has_active_roi: true,
            tracker_lost: false,
            selected_part: self.selected_part,
            requested_readout_hz: 120.0,
            pdaf_active,
            low_light_flag,
            release_allowed: status == Some(AfStatus::Locked),
            wobble_half_amp_steps: 0,
            commanded_pps: 0,
            estimated_move_ms,
            scan_pass: u8::from(self.cdaf_reversed),
            waiting_target_switch: self.occl_ms > 0.0,
            axial_shift_um: 0.0,
            obstacle_mask_applied: false,
        }
    }
}

/// Operating phase of [`RefCompactCdafStockAf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefCompactPhase {
    ProbeStart,
    ProbeNear,
    ProbeFar,
    CoarseSweep,
    FineSeek,
    FineSweep,
    Locked,
    WobbleNear,
    WobbleFar,
    Failed,
}

const COMPACT_PROBE_STEPS: i32 = 2;
const COMPACT_COARSE_STEPS: i32 = 4;
const COMPACT_FINE_HALF_SPAN: i32 = 6;
const COMPACT_SCAN_PPS: u16 = 1_200;
const COMPACT_FINISH_MARGIN: i32 = 2;
const COMPACT_WOBBLE_HALF_OPT: f64 = 1.5;
const COMPACT_WOBBLE_DROP: f64 = 0.08;
const COMPACT_RECLIMB_DROP: f64 = 0.35;
const COMPACT_SETTLE_MS: f64 = 6.0;
const COMPACT_FACE_PERIOD_MS: f64 = 1_000.0 / 15.0;
const COMPACT_HOLD_MS: f64 = 200.0;
const COMPACT_EXIT_MS: f64 = 400.0;

/// Classical 60/120 Hz contrast-only compact AF controller (`0%` PDAF).
#[derive(Debug, Clone, Copy)]
pub struct RefCompactCdafStockAf {
    phase: RefCompactPhase,
    pose_init: bool,
    est_opt: i32,
    est_mot: i32,
    probe_center_opt: i32,
    fv_center: f64,
    fv_near: f64,
    dir: i32,
    best_opt: i32,
    best_fv: f64,
    drops: u8,
    coarse_reversed: bool,
    fine_end_opt: i32,
    fine_samples: [(i32, f32); 16],
    fine_len: u8,
    locked_opt: i32,
    locked_fv: f64,
    wobble_center_opt: f64,
    wobble_near_fv: f64,
    wobble_accum_ms: f64,
    last_backlash_comp_steps: i32,
    active_roi: StockRoi,
    selected_part: Option<StockSubjectPart>,
    has_face: bool,
    tracker_lost: bool,
    last_face_ms: f64,
    face_init: bool,
    miss_ms: f64,
}

impl RefCompactCdafStockAf {
    pub fn new(cfg: &StockAfConfig) -> Self {
        let (w, h) = match cfg.area {
            StockAreaMode::Pinpoint => (0.05, 0.07),
            StockAreaMode::Zone | StockAreaMode::AutoAreaCenter => (0.35, 0.35),
            StockAreaMode::AutoArea | StockAreaMode::WideTracking => (0.70, 0.65),
            StockAreaMode::SinglePoint | StockAreaMode::Tracking => (0.10, 0.12),
        };
        Self {
            phase: RefCompactPhase::ProbeStart,
            pose_init: false,
            est_opt: 0,
            est_mot: 0,
            probe_center_opt: 0,
            fv_center: 0.0,
            fv_near: 0.0,
            dir: 1,
            best_opt: 0,
            best_fv: -1.0,
            drops: 0,
            coarse_reversed: false,
            fine_end_opt: 0,
            fine_samples: [(0, 0.0); 16],
            fine_len: 0,
            locked_opt: 0,
            locked_fv: 0.0,
            wobble_center_opt: 0.0,
            wobble_near_fv: 0.0,
            wobble_accum_ms: 0.0,
            last_backlash_comp_steps: 0,
            active_roi: StockRoi::from_center_size(0.5, 0.5, w, h),
            selected_part: None,
            has_face: false,
            tracker_lost: false,
            last_face_ms: 0.0,
            face_init: false,
            miss_ms: 0.0,
        }
    }

    #[inline]
    pub const fn phase(&self) -> RefCompactPhase {
        self.phase
    }

    /// Backlash-clearance steps added on the most recent commanded move (`0` if same flank).
    #[inline]
    pub const fn last_backlash_comp_steps(&self) -> i32 {
        self.last_backlash_comp_steps
    }

    fn sync_pose(&mut self, cmd: i32, dir: MotorDir, lash: i32) {
        if !self.pose_init {
            self.est_mot = cmd;
            self.est_opt = match dir {
                MotorDir::Near => cmd,
                MotorDir::Far => cmd.saturating_add(lash),
            };
            self.pose_init = true;
            return;
        }
        if cmd > self.est_mot {
            self.est_opt = self.est_opt.max(cmd);
        } else if cmd < self.est_mot {
            self.est_opt = self.est_opt.min(cmd.saturating_add(lash));
        }
        self.est_mot = cmd;
    }

    /// Computes a backlash-compensated motor target so `target_opt` clears the full deadband
    /// on every reversal (canonical `+1` Near flank: `opt in [mot, mot + lash]`).
    fn motor_for_opt(&mut self, target_opt: i32, lash: i32, bounds: &StockPlantBounds) -> i32 {
        let (raw, comp) = if target_opt > self.est_opt {
            (target_opt, (self.est_opt - self.est_mot).max(0))
        } else if target_opt < self.est_opt {
            let need = (lash - (self.est_opt - self.est_mot)).max(0);
            (target_opt.saturating_sub(lash), need)
        } else {
            (self.est_mot, 0)
        };
        self.last_backlash_comp_steps = comp;
        bounds.clamp_pos(raw)
    }

    fn move_ms(delta_steps: u32, pps: u16) -> f64 {
        if delta_steps == 0 {
            0.0
        } else {
            COMPACT_SETTLE_MS + (f64::from(delta_steps) / f64::from(pps.max(1))) * 1_000.0
        }
    }

    fn update_tracking(&mut self, obs: &StockFrameObs<'_>, dt_ms: f64) {
        if let Some([tx, ty]) = obs.tap_xy {
            let (w, h) = (self.active_roi.width(), self.active_roi.height());
            self.active_roi = StockRoi::from_center_size(tx, ty, w, h);
            self.has_face = false;
            self.selected_part = None;
            self.tracker_lost = false;
            self.miss_ms = 0.0;
        }
        let now = finite_f64(obs.timestamp_ms, 0.0);
        if !self.face_init || (now - self.last_face_ms) >= COMPACT_FACE_PERIOD_MS - 0.5 {
            let elapsed = if self.face_init {
                (now - self.last_face_ms).max(dt_ms)
            } else {
                dt_ms
            };
            self.face_init = true;
            self.last_face_ms = now;
            // Classical 15 Hz face-box only: ignores eyes and non-human subjects.
            let mut best_face: Option<&StockDetection> = None;
            for d in obs.detections {
                if d.is_human
                    && d.part == StockSubjectPart::Face
                    && d.roi.is_valid()
                    && d.score.is_finite()
                    && d.score >= 0.4
                    && best_face.is_none_or(|b| d.score > b.score)
                {
                    best_face = Some(d);
                }
            }
            if let Some(f) = best_face {
                self.active_roi = f.roi.clamp_unit();
                self.selected_part = Some(StockSubjectPart::Face);
                self.has_face = true;
                self.tracker_lost = false;
                self.miss_ms = 0.0;
                return;
            }
            if self.has_face {
                self.miss_ms += elapsed;
                if self.miss_ms > COMPACT_EXIT_MS {
                    self.has_face = false;
                    self.selected_part = None;
                    self.tracker_lost = true;
                }
                return;
            }
        } else if self.has_face {
            return;
        }

        if let Some((roi, sim)) = obs.patch_track {
            let sim = finite_f32(sim, 0.0);
            if roi.is_valid() && sim >= 0.55 {
                self.active_roi = roi.clamp_unit();
                self.tracker_lost = false;
                self.miss_ms = 0.0;
            } else {
                self.miss_ms += dt_ms;
                if self.miss_ms > COMPACT_HOLD_MS {
                    self.tracker_lost = true;
                }
            }
        } else {
            let (w, h) = (self.active_roi.width(), self.active_roi.height());
            self.active_roi = StockRoi::from_center_size(
                finite_f64(obs.roi_norm[0], 0.5) as f32,
                finite_f64(obs.roi_norm[1], 0.5) as f32,
                w,
                h,
            );
        }
    }

    fn fit_fine_peak(&self) -> i32 {
        let n = usize::from(self.fine_len);
        if n == 0 {
            return self.best_opt;
        }
        let mut bi = 0usize;
        for i in 1..n {
            if self.fine_samples[i].1 > self.fine_samples[bi].1 {
                bi = i;
            }
        }
        if bi > 0 && bi + 1 < n {
            let a = self.fine_samples[bi - 1];
            let b = self.fine_samples[bi];
            let c = self.fine_samples[bi + 1];
            round_half_away_i32(parabolic_peak_3pt(
                (f64::from(a.0), f64::from(a.1)),
                (f64::from(b.0), f64::from(b.1)),
                (f64::from(c.0), f64::from(c.1)),
            ))
        } else {
            self.fine_samples[bi].0
        }
    }

    pub(crate) fn step(
        &mut self,
        obs: &StockFrameObs<'_>,
        cfg: &StockAfConfig,
        bounds: &StockPlantBounds,
        max_pps: u16,
    ) -> StockStepOutput {
        let dt_ms = obs.safe_dt_ms(1_000.0 / 60.0);
        self.update_tracking(obs, dt_ms);
        let lash = round_half_away_i32(bounds.backlash_steps).max(0);
        let cur_m = bounds.clamp_pos(obs.commanded_pulse);
        self.sync_pose(cur_m, obs.motor_dir, lash);
        let cur_opt = self.est_opt;
        let scan_pps = max_pps.clamp(1, COMPACT_SCAN_PPS);
        let low_light = finite_f64(obs.ev, 8.0) < 0.0;
        let is_cont = matches!(
            cfg.mode,
            StockFocusMode::AfC | StockFocusMode::AfF | StockFocusMode::Movie
        );

        if matches!(
            cfg.mode,
            StockFocusMode::Snap | StockFocusMode::FullPressSnap
        ) {
            let tgt = bounds.distance_to_pulse(cfg.snap_distance.meters(), bounds.um_per_pulse);
            let via = bounds.clamp_pos(tgt.saturating_sub(lash + COMPACT_FINISH_MARGIN));
            let via_opt = (via < tgt).then_some(via);
            let dp = cur_m.abs_diff(via) + tgt.abs_diff(via);
            return self.out(
                AfCommand::MoveAndFinish {
                    via_pulse: via_opt,
                    target_pulse: tgt,
                    max_pps,
                    status: AfStatus::Locked,
                },
                Some(AfStatus::Locked),
                60.0,
                low_light,
                0,
                Self::move_ms(dp, max_pps),
            );
        }

        // Isotropic unsigned contrast (never reads pdaf_zones).
        let fv_raw = 0.65 * finite_f64(obs.cdaf.fv_hi, 0.0).max(0.0)
            + 0.35 * finite_f64(obs.cdaf.fv_lo, 0.0).max(0.0);
        let fv = cdaf_snr(fv_raw, obs.cdaf.noise_floor_est, luma_to_dn(obs.cdaf.luma));
        self.last_backlash_comp_steps = 0;

        match self.phase {
            RefCompactPhase::ProbeStart => {
                self.probe_center_opt = cur_opt;
                self.fv_center = fv;
                self.best_opt = cur_opt;
                self.best_fv = fv;
                self.drops = 0;
                self.coarse_reversed = false;
                self.fine_len = 0;
                let tgt_opt = (cur_opt + COMPACT_PROBE_STEPS).min(bounds.pos_max);
                let tgt_m = self.motor_for_opt(tgt_opt, lash, bounds);
                self.phase = RefCompactPhase::ProbeNear;
                self.out(
                    AfCommand::MoveTo {
                        target_pulse: tgt_m,
                        max_pps: scan_pps,
                        flyby: false,
                    },
                    None,
                    120.0,
                    low_light,
                    COMPACT_PROBE_STEPS,
                    Self::move_ms(tgt_m.abs_diff(cur_m), scan_pps),
                )
            }
            RefCompactPhase::ProbeNear => {
                self.fv_near = fv;
                if fv > self.best_fv {
                    self.best_fv = fv;
                    self.best_opt = cur_opt;
                }
                let tgt_opt = (self.probe_center_opt - COMPACT_PROBE_STEPS).max(bounds.pos_min);
                let tgt_m = self.motor_for_opt(tgt_opt, lash, bounds);
                self.phase = RefCompactPhase::ProbeFar;
                self.out(
                    AfCommand::MoveTo {
                        target_pulse: tgt_m,
                        max_pps: scan_pps,
                        flyby: false,
                    },
                    None,
                    120.0,
                    low_light,
                    COMPACT_PROBE_STEPS,
                    Self::move_ms(tgt_m.abs_diff(cur_m), scan_pps),
                )
            }
            RefCompactPhase::ProbeFar => {
                if fv > self.best_fv {
                    self.best_fv = fv;
                    self.best_opt = cur_opt;
                }
                if self.fv_center > 2.0 && self.fv_center >= self.fv_near && self.fv_center >= fv {
                    // Already straddling the peak: enter fine sweep from infinity side.
                    return self.begin_fine(cur_m, lash, scan_pps, low_light, bounds);
                }
                self.dir = if self.fv_near >= fv { 1 } else { -1 };
                self.phase = RefCompactPhase::CoarseSweep;
                let tgt_opt =
                    bounds.clamp_pos(cur_opt.saturating_add(self.dir * COMPACT_COARSE_STEPS));
                let tgt_m = self.motor_for_opt(tgt_opt, lash, bounds);
                self.out(
                    AfCommand::MoveTo {
                        target_pulse: tgt_m,
                        max_pps: scan_pps,
                        flyby: false,
                    },
                    None,
                    120.0,
                    low_light,
                    0,
                    Self::move_ms(tgt_m.abs_diff(cur_m), scan_pps),
                )
            }
            RefCompactPhase::CoarseSweep => {
                if fv > self.best_fv {
                    self.best_fv = fv;
                    self.best_opt = cur_opt;
                    self.drops = 0;
                } else if self.best_fv > 2.0 && fv <= 0.80 * self.best_fv {
                    self.drops = self.drops.saturating_add(1);
                }
                if self.drops >= 2 && self.best_fv > 2.0 {
                    return self.begin_fine(cur_m, lash, scan_pps, low_light, bounds);
                }
                let next_opt = cur_opt.saturating_add(self.dir * COMPACT_COARSE_STEPS);
                let next_m = self.motor_for_opt(bounds.clamp_pos(next_opt), lash, bounds);
                // Also treat a clamped no-op motor target (`next_m == cur_m`) as hitting the rail:
                // when `cur_m == pos_min` under negative backlash, `cur_opt = pos_min + lash` can
                // stay inside `[pos_min, pos_max]` while `motor_for_opt` clamps back to `pos_min`.
                if next_opt > bounds.pos_max || next_opt < bounds.pos_min || next_m == cur_m {
                    if !self.coarse_reversed {
                        self.coarse_reversed = true;
                        self.dir = -self.dir;
                        self.drops = 0;
                        let tgt_opt = bounds
                            .clamp_pos(cur_opt.saturating_add(self.dir * COMPACT_COARSE_STEPS));
                        let tgt_m = self.motor_for_opt(tgt_opt, lash, bounds);
                        return self.out(
                            AfCommand::MoveTo {
                                target_pulse: tgt_m,
                                max_pps: scan_pps,
                                flyby: false,
                            },
                            None,
                            120.0,
                            low_light,
                            0,
                            Self::move_ms(tgt_m.abs_diff(cur_m), scan_pps),
                        );
                    }
                    if self.best_fv > 2.0 {
                        return self.begin_fine(cur_m, lash, scan_pps, low_light, bounds);
                    }
                    self.phase = RefCompactPhase::Failed;
                    return self.out(
                        AfCommand::Finish(AfStatus::Failed),
                        Some(AfStatus::Failed),
                        60.0,
                        low_light,
                        0,
                        0.0,
                    );
                }
                let tgt_m = self.motor_for_opt(next_opt, lash, bounds);
                self.out(
                    AfCommand::MoveTo {
                        target_pulse: tgt_m,
                        max_pps: scan_pps,
                        flyby: false,
                    },
                    None,
                    120.0,
                    low_light,
                    0,
                    Self::move_ms(tgt_m.abs_diff(cur_m), scan_pps),
                )
            }
            RefCompactPhase::FineSeek | RefCompactPhase::FineSweep => {
                self.phase = RefCompactPhase::FineSweep;
                let idx = usize::from(self.fine_len);
                if idx < self.fine_samples.len() {
                    self.fine_samples[idx] = (cur_opt, fv as f32);
                    self.fine_len += 1;
                }
                if fv > self.best_fv {
                    self.best_fv = fv;
                    self.best_opt = cur_opt;
                }
                if cur_opt < self.fine_end_opt
                    && usize::from(self.fine_len) < self.fine_samples.len()
                {
                    let tgt_m = self.motor_for_opt(cur_opt + 1, lash, bounds);
                    return self.out(
                        AfCommand::MoveTo {
                            target_pulse: tgt_m,
                            max_pps: scan_pps,
                            flyby: false,
                        },
                        None,
                        120.0,
                        low_light,
                        0,
                        Self::move_ms(tgt_m.abs_diff(cur_m), scan_pps),
                    );
                }
                let peak = bounds.clamp_pos(self.fit_fine_peak());
                // Always overshoot by backlash + 2 and finish monotonically from infinity side.
                let via = bounds.clamp_pos(peak.saturating_sub(lash + COMPACT_FINISH_MARGIN));
                self.last_backlash_comp_steps = lash;
                self.locked_opt = peak;
                self.locked_fv = self.best_fv.max(fv);
                self.wobble_center_opt = f64::from(peak);
                self.wobble_accum_ms = 0.0;
                self.est_opt = peak;
                self.est_mot = peak;
                self.phase = RefCompactPhase::Locked;
                let dp = cur_m.abs_diff(via) + peak.abs_diff(via);
                let cmd = if is_cont {
                    if via < peak {
                        AfCommand::MoveVia {
                            via_pulse: via,
                            target_pulse: peak,
                            max_pps,
                        }
                    } else {
                        AfCommand::MoveTo {
                            target_pulse: peak,
                            max_pps,
                            flyby: false,
                        }
                    }
                } else {
                    AfCommand::MoveAndFinish {
                        via_pulse: (via < peak).then_some(via),
                        target_pulse: peak,
                        max_pps,
                        status: AfStatus::Locked,
                    }
                };
                self.out(
                    cmd,
                    Some(AfStatus::Locked),
                    60.0,
                    low_light,
                    0,
                    Self::move_ms(dp, max_pps),
                )
            }
            RefCompactPhase::Locked => {
                if !is_cont {
                    return self.out(
                        AfCommand::Finish(AfStatus::Locked),
                        Some(AfStatus::Locked),
                        60.0,
                        low_light,
                        0,
                        0.0,
                    );
                }
                let drop = if self.locked_fv > 1e-6 {
                    (self.locked_fv - fv) / self.locked_fv
                } else {
                    0.0
                };
                if drop > COMPACT_RECLIMB_DROP {
                    self.phase = RefCompactPhase::ProbeStart;
                    return self.out(
                        AfCommand::Capture { frames: 1 },
                        None,
                        120.0,
                        low_light,
                        0,
                        0.0,
                    );
                }
                if drop > COMPACT_WOBBLE_DROP {
                    self.wobble_accum_ms += dt_ms;
                    // 15-20 Hz wobble cadence (50 ms period).
                    if self.wobble_accum_ms >= 50.0 - 0.5 {
                        self.wobble_accum_ms = 0.0;
                        let near_opt = bounds.clamp_pos(round_half_away_i32(
                            self.wobble_center_opt + COMPACT_WOBBLE_HALF_OPT,
                        ));
                        let tgt_m = self.motor_for_opt(near_opt, lash, bounds);
                        self.phase = RefCompactPhase::WobbleNear;
                        return self.out(
                            AfCommand::MoveTo {
                                target_pulse: tgt_m,
                                max_pps: scan_pps,
                                flyby: false,
                            },
                            None,
                            60.0,
                            low_light,
                            2,
                            Self::move_ms(tgt_m.abs_diff(cur_m), scan_pps),
                        );
                    }
                } else {
                    self.wobble_accum_ms = 0.0;
                    if fv > self.locked_fv {
                        self.locked_fv = fv;
                    }
                }
                self.out(
                    AfCommand::Capture { frames: 1 },
                    Some(AfStatus::Locked),
                    60.0,
                    low_light,
                    0,
                    0.0,
                )
            }
            RefCompactPhase::WobbleNear => {
                self.wobble_near_fv = fv;
                let far_opt = bounds.clamp_pos(libm::floor(
                    self.wobble_center_opt - COMPACT_WOBBLE_HALF_OPT + 0.5,
                ) as i32);
                let tgt_m = self.motor_for_opt(far_opt, lash, bounds);
                self.phase = RefCompactPhase::WobbleFar;
                self.out(
                    AfCommand::MoveTo {
                        target_pulse: tgt_m,
                        max_pps: scan_pps,
                        flyby: false,
                    },
                    None,
                    60.0,
                    low_light,
                    2,
                    Self::move_ms(tgt_m.abs_diff(cur_m), scan_pps),
                )
            }
            RefCompactPhase::WobbleFar => {
                let shift = if self.wobble_near_fv > fv * 1.02 {
                    COMPACT_WOBBLE_HALF_OPT
                } else if fv > self.wobble_near_fv * 1.02 {
                    -COMPACT_WOBBLE_HALF_OPT
                } else {
                    0.0
                };
                self.wobble_center_opt = (self.wobble_center_opt + shift)
                    .clamp(f64::from(bounds.pos_min), f64::from(bounds.pos_max));
                let tgt_opt = bounds.clamp_pos(round_half_away_i32(self.wobble_center_opt));
                let tgt_m = self.motor_for_opt(tgt_opt, lash, bounds);
                self.locked_opt = tgt_opt;
                self.locked_fv = self.wobble_near_fv.max(fv).max(self.locked_fv * 0.9);
                self.phase = RefCompactPhase::Locked;
                self.out(
                    AfCommand::MoveTo {
                        target_pulse: tgt_m,
                        max_pps: scan_pps,
                        flyby: false,
                    },
                    (shift == 0.0).then_some(AfStatus::Locked),
                    60.0,
                    low_light,
                    2,
                    Self::move_ms(tgt_m.abs_diff(cur_m), scan_pps),
                )
            }
            RefCompactPhase::Failed => {
                if is_cont {
                    self.phase = RefCompactPhase::ProbeStart;
                    self.out(
                        AfCommand::Capture { frames: 1 },
                        None,
                        60.0,
                        low_light,
                        0,
                        0.0,
                    )
                } else {
                    self.out(
                        AfCommand::Finish(AfStatus::Failed),
                        Some(AfStatus::Failed),
                        60.0,
                        low_light,
                        0,
                        0.0,
                    )
                }
            }
        }
    }

    fn begin_fine(
        &mut self,
        cur_m: i32,
        lash: i32,
        scan_pps: u16,
        low_light: bool,
        bounds: &StockPlantBounds,
    ) -> StockStepOutput {
        let start_opt = bounds.clamp_pos(self.best_opt - COMPACT_FINE_HALF_SPAN);
        self.fine_end_opt = bounds.clamp_pos(self.best_opt + COMPACT_FINE_HALF_SPAN);
        self.fine_len = 0;
        self.phase = RefCompactPhase::FineSeek;
        // Seat on the Near flank from the infinity side before 1-step forward fine sweep.
        let via = bounds.clamp_pos(start_opt.saturating_sub(lash + COMPACT_FINISH_MARGIN));
        self.last_backlash_comp_steps = lash;
        self.est_opt = start_opt;
        self.est_mot = start_opt;
        let (cmd, dp) = if via < start_opt {
            (
                AfCommand::MoveVia {
                    via_pulse: via,
                    target_pulse: start_opt,
                    max_pps: scan_pps,
                },
                cur_m.abs_diff(via) + start_opt.abs_diff(via),
            )
        } else {
            (
                AfCommand::MoveTo {
                    target_pulse: start_opt,
                    max_pps: scan_pps,
                    flyby: false,
                },
                cur_m.abs_diff(start_opt),
            )
        };
        self.out(cmd, None, 120.0, low_light, 0, Self::move_ms(dp, scan_pps))
    }

    fn out(
        &self,
        command: AfCommand,
        status: Option<AfStatus>,
        hz: f32,
        low_light_flag: bool,
        wobble_half_amp_steps: i32,
        estimated_move_ms: f64,
    ) -> StockStepOutput {
        StockStepOutput {
            command,
            status,
            active_roi: self.active_roi,
            has_active_roi: !self.tracker_lost,
            tracker_lost: self.tracker_lost,
            selected_part: self.selected_part,
            requested_readout_hz: hz,
            pdaf_active: false,
            low_light_flag,
            release_allowed: status == Some(AfStatus::Locked),
            wobble_half_amp_steps,
            commanded_pps: 0,
            estimated_move_ms,
            scan_pass: u8::from(self.coarse_reversed),
            waiting_target_switch: false,
            axial_shift_um: 0.0,
            obstacle_mask_applied: false,
        }
    }
}
