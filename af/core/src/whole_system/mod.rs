//! Camera-agnostic `#![no_std]`, zero-heap, `#![forbid(unsafe_code)]` whole-system cooperative
//! autofocus stages (Stages 1, 3, and 4) coupling Stage-2 subject/eye/obstacle mask & sticky ID
//! tracking (`af/vision::tracker`) with [`crate::BayesAfController`]:
//!
//! - **Stage 1 ([`wake_rest`]):** [`WakeRestGate`] implementing the 3 battery-clean idle/preview
//!   power modes ([`IdlePowerMode::ZeroIdleReturnHome`], [`IdlePowerMode::RaiseToShoot`],
//!   [`IdlePowerMode::ContinuousTrack`]), reusing [`crate::PreS1ParkMode`],
//!   [`crate::PreS1ParkPrior::shrink_scene`], and [`crate::expected_laplace_dist_gain_um`] with
//!   exact SI-mJ motor + CPU energy and rolling `10 s <= 2.5%` motor-duty accounting.
//! - **Stage 3 ([`fusion`]):** [`CooperativeOpticalFuser`] with `R×C <= 16×16`
//!   `subject_weight * (1 - obstacle_ignore)` outlier-trimmed phase & multi-band contrast reducers,
//!   `<= 3`-peak non-averaging Bayesian disambiguation + damped `~85–90%` wide-bump first jumps,
//!   and non-double-counted `K <= 4` Student-t/Cauchy cross-zone borrowed inner phase,
//!   whip-pan/track-ID-flushed `reframe_cosine` [`ReframeMemory`], and coarse wide heavy-tailed
//!   [`SizeDistanceBackup`].
//! - **Stage 4 ([`servo`]):** Wobble-free [`ContinuousAfServo`] (2×2 `(z_um, vz_um_s)` Student-t
//!   Kalman tracker with constant-radial-speed shutter-lag lead, close-range acceleration clamping,
//!   DoF-scaled zero-wobble stationary hysteresis, and `<= 500 ms` `TrackStatus::CoastingOccluded`
//!   occluder-rejecting coasting) and zero-search-lag [`FullPressSnapResolver`].

#![forbid(unsafe_code)]

pub mod cdaf_q16;
pub mod fusion;
pub mod servo;
pub mod wake_rest;

use crate::profile::LensSpec;
use serde::{Deserialize, Serialize};

pub use fusion::{
    estimate_two_frame_masked_dfd, fuse_cross_zone_anchors, reduce_masked_contrast,
    reduce_masked_contrast_centered, reduce_masked_phase, reduce_masked_phase_centered,
    resolve_multi_peak_phase, ContrastCellObs, CooperativeFusionInput, CooperativeFusionOutput,
    CooperativeOpticalFuser, CrossZoneFusionResult, CrossZonePhaseAnchor, FusionSource,
    MaskSupportStatus, MaskWeights, MaskedContrastReduction, MaskedDfdEstimate,
    MaskedPhaseReduction, MultiPeakContext, MultiPeakPhaseObs, MultiPeakResolution, PhaseCellObs,
    PhasePeakCandidate, ReframeMemory, ReframeProjection, SizeDistanceBackup, Stage3FusionConfig,
    MASK_GRID_MAX_CELLS, MASK_GRID_MAX_SIDE, MAX_CROSS_ZONE_ANCHORS, MAX_MASKED_DARK_STACK,
    MAX_PHASE_PEAKS,
};
pub use servo::{
    AfcContrastObs, AfcFrameInput, AfcOpticalObs, AfcState, AfcStepOutput, ContinuousAfConfig,
    ContinuousAfServo, ContinuousAfStats, FullPressSnapConfig, FullPressSnapInput,
    FullPressSnapResolver, SnapDecisionKind, SnapFallbackReason, SnapResolution,
    TrackedSnapEstimate,
};
pub use wake_rest::{
    IdlePowerMode, WakeRestConfig, WakeRestDecision, WakeRestEnergyLedger, WakeRestGate,
    WakeRestObs, WakeRestOutput, WakeRestTarget,
};

/// Explicit Stage-2 subject tracker lifecycle state consumed by Stage-3 fusion and Stage-4 AF-C /
/// Full-Press Snap (1-to-1 with `af/vision::tracker::TrackState`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrackStatus {
    /// No active locked target.
    #[default]
    Searching = 0,
    /// Actively tracking a verified subject with persistent non-zero `track_id`.
    Locked = 1,
    /// Subject temporarily occluded by a foreground passerby/pole (`<= max_coast_ms`); `track_id`
    /// is preserved and intruding optical reads must be rejected while coasting.
    CoastingOccluded = 2,
    /// Same `track_id` carried across camera focus-and-reframe (incl. into phase-blind outer 37%).
    Reframed = 3,
    /// Previous target expired past `max_coast_ms` or was flushed by a fast whip-pan.
    Lost = 4,
}

// =============================================================================
// Shared `#![no_std]` panic-free ordered-clamp & thin-lens optical wrappers
// (delegating strictly to `LensSpec` with boundary guards against NaN/inverted
// inputs — zero duplicate optics formulas!)
// =============================================================================

/// Total-order, panic-free floating-point clamp (never panics even if `lo > hi`).
#[inline]
pub(crate) fn clamp_ordered(x: f64, lo: f64, hi: f64) -> f64 {
    let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
    if !x.is_finite() {
        return a;
    }
    x.max(a).min(b)
}

/// Sanitizes an aperture f-number against `lens.[min_f_number, max_f_number]` without panicking on
/// unvalidated or non-finite inputs.
#[inline]
pub(crate) fn safe_f_number(lens: &LensSpec, f_number: f64) -> f64 {
    let min_ok = lens.min_f_number.is_finite() && lens.min_f_number > 0.0;
    let max_ok = lens.max_f_number.is_finite() && lens.max_f_number > 0.0;
    match (min_ok, max_ok) {
        (true, true) if lens.min_f_number <= lens.max_f_number => {
            if f_number.is_finite() {
                lens.clamp_f_number(f_number).clamp(0.5, 128.0)
            } else {
                lens.min_f_number.clamp(0.5, 128.0)
            }
        }
        (true, true) => {
            clamp_ordered(f_number, lens.max_f_number, lens.min_f_number).clamp(0.5, 128.0)
        }
        (true, false) => lens.min_f_number.clamp(0.5, 128.0),
        _ => {
            if f_number.is_finite() && f_number > 0.0 {
                f_number.clamp(0.5, 128.0)
            } else {
                2.8
            }
        }
    }
}

#[inline]
pub(crate) fn safe_critical_half_dof_um(lens: &LensSpec, f_number: f64) -> f64 {
    let coc = if lens.coc_limit_um.is_finite() && lens.coc_limit_um > 0.0 {
        lens.coc_limit_um
    } else {
        10.0
    };
    let d = lens.half_dof_um(f_number, coc);
    if d.is_finite() && d > 0.0 {
        d.clamp(1.0, 10_000.0)
    } else {
        14.0
    }
}

#[inline]
pub(crate) fn safe_standard_half_dof_um(lens: &LensSpec, f_number: f64) -> f64 {
    let crit = safe_critical_half_dof_um(lens, f_number);
    let coc = if lens.coc_standard_um.is_finite() && lens.coc_standard_um > 0.0 {
        lens.coc_standard_um
    } else {
        19.0
    };
    let d = lens.half_dof_um(f_number, coc);
    if d.is_finite() && d > 0.0 {
        d.max(crit).min(20_000.0)
    } else {
        crit
    }
}

#[inline]
pub(crate) fn safe_extension_um(lens: &LensSpec, distance_m: f64) -> f64 {
    if !lens.focal_length_mm.is_finite()
        || lens.focal_length_mm <= 0.0
        || !distance_m.is_finite()
        || distance_m <= 0.0
    {
        return 0.0;
    }
    let ext = lens.extension_um(distance_m);
    if ext.is_finite() && ext >= 0.0 {
        ext.min(200_000.0)
    } else {
        0.0
    }
}

#[inline]
pub(crate) fn safe_normal_stroke_um(lens: &LensSpec) -> f64 {
    if !lens.focal_length_mm.is_finite()
        || lens.focal_length_mm <= 0.0
        || !lens.min_focus_distance_mm.is_finite()
        || lens.min_focus_distance_mm <= lens.focal_length_mm
    {
        return 1_000.0;
    }
    let s = lens.normal_stroke_um();
    if s.is_finite() && s > 0.0 {
        s.clamp(10.0, 200_000.0)
    } else {
        1_000.0
    }
}

#[inline]
pub(crate) fn safe_macro_stroke_um(lens: &LensSpec) -> f64 {
    let ns = safe_normal_stroke_um(lens);
    if !lens.focal_length_mm.is_finite()
        || lens.focal_length_mm <= 0.0
        || !lens.macro_min_focus_distance_mm.is_finite()
        || lens.macro_min_focus_distance_mm <= lens.focal_length_mm
    {
        return ns;
    }
    let s = lens.macro_stroke_um();
    if s.is_finite() && s > 0.0 {
        s.max(ns).min(200_000.0)
    } else {
        ns
    }
}

/// Inverse of [`LensSpec::extension_um`]: `s = f + f^2 / z'` in meters (`None` near `z' == 0`).
#[inline]
pub(crate) fn distance_m_from_extension_um(lens: &LensSpec, z_um: f64) -> Option<f64> {
    if !lens.focal_length_mm.is_finite()
        || lens.focal_length_mm <= 0.0
        || !z_um.is_finite()
        || z_um <= 1e-6
    {
        return None;
    }
    let f_mm = lens.focal_length_mm;
    let d_mm = f_mm + (f_mm * f_mm * 1_000.0) / z_um;
    let d_m = d_mm * 1e-3;
    (d_m.is_finite() && d_m > 0.0).then_some(d_m)
}

/// Exact rectilinear focus-plane projection under axial distance ratio `d_target = d_ref * ratio`
/// (`ratio = cos(Δθ)` for center->outer focus-and-reframe; `ratio = cos(θ_target)/cos(θ_anchor)`
/// for cross-zone inner-PDAF borrowing), evaluated via [`LensSpec::extension_um`].
#[inline]
pub(crate) fn project_extension_by_depth_ratio(
    lens: &LensSpec,
    z_ref_um: f64,
    depth_ratio: f64,
    max_z_um: f64,
) -> Option<f64> {
    if !z_ref_um.is_finite()
        || z_ref_um < 0.0
        || !depth_ratio.is_finite()
        || depth_ratio <= 0.0
        || !max_z_um.is_finite()
        || max_z_um <= 0.0
    {
        return None;
    }
    if z_ref_um <= 1e-4 {
        return Some(0.0);
    }
    let d_ref_m = distance_m_from_extension_um(lens, z_ref_um)?;
    let f_m = lens.focal_length_mm * 1e-3;
    let d_proj_m = (d_ref_m * depth_ratio).max(f_m * 1.05);
    let z_proj = safe_extension_um(lens, d_proj_m);
    z_proj
        .is_finite()
        .then_some(clamp_ordered(z_proj, 0.0, max_z_um))
}

// =============================================================================
// Seamless `BayesAfController` Stage 1 / 3 / 4 integration (`feature = "alloc"`)
// Zero impact on default-off `BayesAfController` state or `da1bbd41` behavior.
// =============================================================================

#[cfg(feature = "alloc")]
mod controller_bridge {
    use super::*;
    use crate::bayes::BayesAfController;
    use crate::types::{AfCommand, AfObservation, AfStatus, MotorDir};

    impl BayesAfController {
        /// Evaluates one Stage-1 [`WakeRestGate`] idle/preview tick synchronized with this
        /// controller's calibrated geometry, profile bounds, cold-derated slew cap, and open-loop
        /// Krasnosel'skii-Pokrovskii backlash state.
        pub fn step_wake_rest(
            &mut self,
            gate: &mut WakeRestGate,
            obs: &WakeRestObs,
        ) -> WakeRestOutput {
            let (inf_p, ups) = self.calibrated_pose_geometry();
            gate.sync_geometry(inf_p, ups);
            self.sync_pose(obs.commanded_pulse, obs.motor_dir);
            let out = gate.step(obs);
            if let Some(cmd) = out.motor_cmd {
                self.commit_planned_move(cmd.via_pulse, cmd.target_pulse);
            }
            if out.flushed_belief {
                self.flush_belief_preserving_pose();
            }
            out
        }

        /// Executes one Stage-3 mask-filtered cooperative AF-S step on [`BayesAfController`]:
        /// routes all emitted moves through this controller's exact travel bounds, cold-derated
        /// slew rate, and one-way backlash planner, blocks false green locks on multi-peak
        /// ambiguity or coarse size-only backups, automatically stores confirmed locks into
        /// `fuser.reframe_memory_mut()`, and falls back cleanly to contrast bracket / honest
        /// `SnapFallback` when phase is absent or unfocusable.
        pub fn step_masked_af_s(
            &mut self,
            fuser: &mut CooperativeOpticalFuser,
            stage3: &CooperativeFusionInput<'_>,
            obs: &AfObservation,
        ) -> (AfCommand, CooperativeFusionOutput) {
            self.sync_pose(obs.commanded_pulse, obs.motor_dir);
            let cur_z = self.opt_z_um();
            let mut inp = *stage3;
            inp.cur_z_um = cur_z;
            inp.seated_flank = self.current_seated_flank();
            inp.gain_est = self.current_phase_gain();
            if inp.aperture_f <= 0.0 || !inp.aperture_f.is_finite() {
                inp.aperture_f = self.active_shooting_aperture();
            }
            let out = fuser.fuse_frame(&inp);

            // Emit a travel-, slew-, and backlash-disciplined command from the fused Stage-3
            // estimate through `plan_move_to_z` (leaving `self.posterior` untouched unless falling
            // through to the classical controller below).
            if out.has_estimate {
                if out.lock_permitted {
                    let (cmd, landing_z) = self.emit_whole_system_lock_or_move(out.target_z_um);
                    if matches!(
                        cmd,
                        AfCommand::Finish(AfStatus::Locked)
                            | AfCommand::MoveAndFinish {
                                status: AfStatus::Locked,
                                ..
                            }
                    ) && inp.track_id != 0
                    {
                        let _ = fuser.notify_confirmed_lock(
                            inp.track_id,
                            landing_z,
                            out.sigma_um,
                            inp.timestamp_ms,
                        );
                    }
                    return (cmd, out);
                }

                // Move toward damped huge-defocus jump, 2-peak disambiguation probe, borrowed/reframe
                // plane, 2-frame masked DfD estimate, or coarse size-backup first jump (never locking!).
                let (r_crit, ups) = self.crit_dof_and_step_um();
                // Once inside the local contrast peak basin on pure CDAF (or after visiting an
                // unverified borrowed cross-zone plane), close the two-sided 3-point bracket
                // directly instead of bouncing on interior DfD or back onto `zb`.
                let local_bracket_src = matches!(
                    out.source,
                    FusionSource::MaskedContrastPeak
                        | FusionSource::MaskedDfd
                        | FusionSource::SizeBackup
                ) || (out.source == FusionSource::BorrowedInnerPhase
                    && fuser.borrowed_needs_local_bracket());
                let cmd_z = if local_bracket_src
                    && fuser.cdaf_pose_count() >= 2
                    && (out.command_z_um - cur_z).abs() <= 4.5 * r_crit.max(ups)
                {
                    let dir_sign = out.dfd.map_or(1.0, |d| f64::from(d.direction_sign));
                    fuser.next_contrast_bracket_z(cur_z, r_crit, ups, dir_sign)
                } else {
                    out.command_z_um
                };
                if (cmd_z - cur_z).abs() >= (0.65 * r_crit).max(ups) {
                    // Preserve one-way approach (no intermediate pullback during damped first jump
                    // or probe move).
                    let cmd = self.emit_whole_system_slew(cmd_z, false, false);
                    return (cmd, out);
                }

                // Already at candidate plane (e.g. after size-backup / DfD jump in outer-37% or
                // CDAF-only): take a short one-way contrast/blur bracket step to confirm peak, or
                // coadd in dim steady light when direct phase needs stacking.
                let gyro_steady_for_stack = !inp.whip_pan
                    && (!fuser.profile().imu().present
                        || (inp.gyro_omega_rad_s.is_finite()
                            && inp.gyro_omega_rad_s.abs() <= crate::bayes::GYRO_PAN_GATE_RAD_S));
                if out.source == FusionSource::DirectMaskedPhase
                    && !out.damped_huge_defocus
                    && !out.needs_disambig_probe
                    && inp.ev.is_finite()
                    && inp.ev <= 1.5
                    && gyro_steady_for_stack
                    && out.dark_stack_frames < MAX_MASKED_DARK_STACK
                {
                    return (AfCommand::Capture { frames: 1 }, out);
                }
                // If repeated contrast probes already confirmed a flat zero-modulation region
                // (e.g. blank wall with a coarse `SizeBackup` prior), abstain cleanly instead of
                // spinning in zero-delta `Capture { frames: 1 }`.
                if fuser.low_contrast_abstain() {
                    return (AfCommand::Finish(AfStatus::SnapFallback), out);
                }
                if out.contrast.valid {
                    let dir_sign = out.dfd.map_or(
                        if self.current_seated_flank() < 0 {
                            -1.0
                        } else {
                            1.0
                        },
                        |d| f64::from(d.direction_sign),
                    );
                    let next_z = fuser.next_contrast_bracket_z(cur_z, r_crit, ups, dir_sign);
                    let cmd = self.emit_whole_system_slew(next_z, false, true);
                    return (cmd, out);
                }
            }

            // If repeated Stage-3 contrast probes already confirmed a flat zero-modulation region
            // (blank wall/sky), abstain cleanly without triggering a full-stroke classical sweep.
            if fuser.low_contrast_abstain() {
                return (AfCommand::Finish(AfStatus::SnapFallback), out);
            }

            // Fallback: substitute mask-filtered CDAF (when valid) into the classical controller
            // step with stripped conflicting raw PDAF zones so clutter never leaks in.
            let mut clean_obs = obs.clone();
            clean_obs.pdaf_zones.clear();
            if let Some(masked_cdaf) = out.contrast.to_cdaf_sample() {
                clean_obs.cdaf = masked_cdaf;
            }
            let cmd = crate::types::AfController::step(self, &clean_obs);
            (cmd, out)
        }

        /// Executes one Stage-4 wobble-free Continuous AF step through [`ContinuousAfServo`],
        /// synchronizing this controller's exact profile bounds, slew cap, and open-loop KP pose.
        pub fn step_continuous_af(
            &mut self,
            servo: &mut ContinuousAfServo,
            inp: &AfcFrameInput,
        ) -> AfcStepOutput {
            self.step_continuous_af_with_contrast(servo, inp, None)
        }

        /// Executes one Stage-4 wobble-free Continuous AF step with an optional phase-blind
        /// [`AfcContrastObs`] channel, synchronizing profile bounds, slew cap, and KP pose.
        pub fn step_continuous_af_with_contrast(
            &mut self,
            servo: &mut ContinuousAfServo,
            inp: &AfcFrameInput,
            contrast: Option<AfcContrastObs>,
        ) -> AfcStepOutput {
            let (inf_p, ups) = self.calibrated_pose_geometry();
            servo.sync_geometry(inf_p, ups);
            self.sync_pose(inp.commanded_pulse, inp.motor_dir);
            let out = servo.step_with_contrast(inp, contrast);
            match out.command {
                AfCommand::MoveTo { target_pulse, .. } => {
                    self.commit_planned_move(None, target_pulse);
                }
                AfCommand::MoveVia {
                    via_pulse,
                    target_pulse,
                    ..
                } => {
                    self.commit_planned_move(Some(via_pulse), target_pulse);
                }
                AfCommand::MoveAndFinish {
                    via_pulse,
                    target_pulse,
                    ..
                } => {
                    self.commit_planned_move(via_pulse, target_pulse);
                }
                AfCommand::Capture { .. } | AfCommand::Finish(_) => {}
            }
            out
        }

        /// Resolves a zero-search-lag Stage-4 Full-Press Snap directly through this controller's
        /// active profile, calibrated geometry, and backlash-disciplined KP pose (automatically
        /// pulling `servo.snap_estimate()` when `inp.tracked` is `None`).
        pub fn resolve_full_press_snap(
            &mut self,
            resolver: &FullPressSnapResolver,
            servo: Option<&ContinuousAfServo>,
            inp: &FullPressSnapInput,
        ) -> SnapResolution {
            self.sync_pose(inp.commanded_pulse, inp.motor_dir);
            let mut req = *inp;
            if req.tracked.is_none() {
                req.tracked = servo.and_then(ContinuousAfServo::snap_estimate);
            }
            let mut kp = self.kp_pose();
            let profile = self.active_profile();
            let res = resolver.resolve_with_pose(&profile, &mut kp, &req);
            if let AfCommand::MoveAndFinish {
                via_pulse,
                target_pulse,
                ..
            } = res.command
            {
                self.commit_planned_move(via_pulse, target_pulse);
            }
            res
        }

        fn commit_planned_move(&mut self, via: Option<i32>, target_pulse: i32) {
            let tgt = self.clamp_cmd_pulse(target_pulse);
            if let Some(vp) = via {
                let v = self.clamp_cmd_pulse(vp);
                let prev = self.kp_pose().last_cmd_pulse;
                let dir_v = if v >= prev {
                    MotorDir::Near
                } else {
                    MotorDir::Far
                };
                self.sync_pose(v, dir_v);
            }
            let prev = self.kp_pose().last_cmd_pulse;
            let dir_t = if tgt >= prev {
                MotorDir::Near
            } else {
                MotorDir::Far
            };
            self.sync_pose(tgt, dir_t);
        }

        fn emit_whole_system_slew(
            &mut self,
            target_z_um: f64,
            seat_near: bool,
            flyby: bool,
        ) -> AfCommand {
            let (z_lo, z_hi) = self.posterior_domain_um();
            let zc = clamp_ordered(target_z_um, z_lo, z_hi);
            let prev_cmd = self.kp_pose().last_cmd_pulse;
            let (via, tgt) = self.plan_move_to_z(zc, seat_near);
            let max_pps = self.max_slew_sps();
            let clean_via = via.filter(|&v| v != prev_cmd && v != tgt);
            if let Some(via_pulse) = clean_via {
                self.commit_planned_move(Some(via_pulse), tgt);
                AfCommand::MoveVia {
                    via_pulse,
                    target_pulse: tgt,
                    max_pps,
                }
            } else if tgt != prev_cmd {
                self.commit_planned_move(None, tgt);
                AfCommand::MoveTo {
                    target_pulse: tgt,
                    max_pps,
                    flyby,
                }
            } else {
                AfCommand::Capture { frames: 1 }
            }
        }

        fn emit_whole_system_lock_or_move(&mut self, target_z_um: f64) -> (AfCommand, f64) {
            let (z_lo, z_hi) = self.posterior_domain_um();
            let zc = clamp_ordered(target_z_um, z_lo, z_hi);
            let cur_z = self.opt_z_um();
            let (r_crit, ups) = self.crit_dof_and_step_um();
            let err = (zc - cur_z).abs();
            // Already within sub-step / tight DoF tolerance on a known flank -> immediate lock.
            if err <= (0.42 * r_crit).max(0.60 * ups) && self.current_seated_flank() != 0 {
                return (AfCommand::Finish(AfStatus::Locked), cur_z);
            }
            // If continuing strictly Far while already seated on the Far flank (e.g. Move 2 of a
            // damped macro->infinity 2-move lock!), preserve the Far flank with zero reversal!
            let seat_near = !(self.current_seated_flank() < 0 && zc < cur_z);
            let prev_cmd = self.kp_pose().last_cmd_pulse;
            let (via, tgt) = self.plan_move_to_z(zc, seat_near);
            let clean_via = via.filter(|&v| v != prev_cmd && v != tgt);
            let max_pps = self.max_slew_sps();
            if tgt == prev_cmd && clean_via.is_none() {
                return (AfCommand::Finish(AfStatus::Locked), cur_z);
            }
            self.commit_planned_move(clean_via, tgt);
            let landing_z = self.opt_z_um();
            (
                AfCommand::MoveAndFinish {
                    via_pulse: clean_via,
                    target_pulse: tgt,
                    max_pps,
                    status: AfStatus::Locked,
                },
                landing_z,
            )
        }
    }
}
