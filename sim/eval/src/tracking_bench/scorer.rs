//! Pure, closed-form, arm-agnostic 3D ground-truth episode scorer.
//!
//! Sealed completely outside every causal controller: consumes only the
//! post-episode sequence of `(GtFrame, ObsFrame)` records and produces
//! mathematically self-consistent split latency (`id_ms`, `settle_ms`),
//! ground-truth retention (`held_pct`, `visible_held_pct`, `occluded_held_pct`,
//! `sharp_pct`), `drops`, `swaps`, coherent `relock` (`re_id_ms <= re_settle_ms
//! == relock_ms`, `unresolved_losses`), `rms_depth_err_cm`, `stop_overshoot_um`,
//! `tap_drift_px_p95`, and `flat_false_lock`.
//!
//! Guaranteed per-episode invariants:
//! - When `settle_ms` is `Some(s)`, `id_ms` is `Some(i)` with `0.0 < i <= s`.
//! - `visible_frames + occluded_frames == eval_frames`.
//! - `visible_held_frames + occluded_held_frames == held_frames`.
//! - `0.0 <= sharp_pct <= held_pct <= 100.0`.
//! - `drops == relock_events.len() + unresolved_losses` and `swaps <= drops`.
//! - `drops == 0 && swaps == 0 => relock_events.is_empty() && unresolved_losses == 0`.
//! - For every [`RelockEvent`]: `0.0 <= re_id_ms <= re_settle_ms == relock_ms`.

use crate::whole_system::ShootingMode;
use gr_af_core::AfStatus;
use serde::{Deserialize, Serialize};

use super::{CrossoverSelectMode, FlatTrapKind, TrackingScenario};

/// Visibility threshold below which an in-frame target is classified as
/// occluded (behind a solid pillar/pole or behind a closer crossing person).
pub const VIS_OCCLUDED_THRESH: f64 = 0.35;
/// Consecutive unheld/hijacked frames required to confirm a genuine lock loss
/// (debounces isolated single-frame photon-noise blips while starting the loss
/// episode at the exact first unheld frame).
pub const LOSS_DEBOUNCE_FRAMES: usize = 2;
/// Canonical reference frame width (`px`) for `tap_drift_px` evaluation.
pub const EVAL_REF_WIDTH_PX: f64 = 640.0;
/// Canonical reference frame height (`px`) for `tap_drift_px` evaluation.
pub const EVAL_REF_HEIGHT_PX: f64 = 480.0;
/// Post-stop monitoring window (`ms`) for `stop_overshoot_um`.
const STOP_OVERSHOOT_WINDOW_MS: f64 = 450.0;
/// Maximum clamped distance (`m`) when computing `rms_depth_err_cm` so
/// near-infinity focus planes stay well-conditioned.
const MAX_DEPTH_ERR_CLAMP_M: f64 = 15.0;
/// Maximum number of distractors/occluders tracked per frame.
pub const MAX_GT_DISTRACTORS: usize = 3;

/// Category of non-target object capable of hijacking tracker or focus.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistractorKind {
    /// Distinct non-target person crossing in front of or behind `gt_target`.
    OtherPerson,
    /// Solid pillar/pole, foreground fence/branches, or peripheral near edge.
    ForegroundObstacle,
}

/// Exact 3D ground-truth state of one distractor or foreground occluder.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GtDistractor {
    pub kind: DistractorKind,
    /// Normalized `[x0, y0, x1, y1]` primary bounding box (face/head or obstacle).
    pub box_xyxy: [f64; 4],
    /// Optional full body box `[x0, y0, x1, y1]` for a crossing person.
    pub body_box: Option<[f64; 4]>,
    /// True physical distance (`m`).
    pub z_m: f64,
    /// True optical image-plane extension from infinity (`µm`).
    pub z_ext_um: f64,
    /// Geometric opacity in `[0.0, 1.0]` (`1.0` for solid pillar or person,
    /// `~0.30–0.40` for see-through chain-link fence or fine branches).
    pub opacity: f64,
}

/// Ground-truth abrupt depth stop event (on `erratic_sprint_and_stop`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GtStopEvent {
    pub stop_id: u8,
    pub t_stop_ms: f64,
    pub z_stop_ext_um: f64,
    /// `+1.0` after an approaching sprint (extension was increasing; overshoot
    /// drives even nearer `z_actual > z_stop`), `-1.0` after a receding burst.
    pub approach_sign: f64,
}

/// Exact per-frame 3D ground-truth state (never exposed to causal controllers).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GtFrame {
    /// Distinct target segment ID (increments when a whip-pan replaces the
    /// scene with a brand-new subject at a new depth).
    pub segment_id: u8,
    /// Whether the target is inside the camera sensor frame.
    pub in_frame: bool,
    /// Whether a real focusable surface exists (`false` on flat wall / smooth sky).
    pub focusable: bool,
    /// Primary target box `[x0, y0, x1, y1]` (head/face for person; patch for tap).
    pub target_box: [f64; 4],
    /// Optional eye sub-box `[x0, y0, x1, y1]` for human subjects.
    pub target_eye_box: Option<[f64; 4]>,
    /// Optional head+torso box `[x0, y0, x1, y1]` for human subjects.
    pub target_body_box: Option<[f64; 4]>,
    /// True continuous target depth (`m`).
    pub z_gt_m: f64,
    /// True continuous image-plane focus extension from infinity (`µm`).
    pub z_gt_ext_um: f64,
    /// Exact z-buffered visible fraction of `target_box` in `[0.0, 1.0]`,
    /// accounting for solid pillars/poles, any closer crossing person
    /// (`z_other < z_gt`), and partial see-through fence/branch overlays.
    pub visible_frac: f64,
    /// Active distractors and foreground occluders on this frame.
    pub distractors: [Option<GtDistractor>; MAX_GT_DISTRACTORS],
    /// Exact world-ray ground-truth tap anchor `[x, y]` in `[0, 1]^2` for
    /// tapped trials (rotates with camera gyro pan; follows subject on tapped
    /// moving person).
    pub tap_anchor_xy: Option<[f64; 2]>,
    /// Active abrupt-stop overshoot measurement window, when inside one.
    pub stop_event: Option<GtStopEvent>,
}

/// Strictly arm-agnostic observable output of controller + physical plant on one frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ObsFrame {
    /// Timestamp when the sensor frame finished readout and arrived at controller (`ms`, `> 0`).
    pub t_delivery_ms: f64,
    /// Stage-2 vision/tracker target-identification compute latency on this frame (`ms`, `>= 0`).
    pub vision_id_cpu_ms: f64,
    /// Total frame period (`ms`, `> 0`).
    pub dt_ms: f64,
    /// Exact continuous-time timestamp when the physical actuator + backlash +
    /// axial sensor shift completed arrival for this frame (`ms`, `>= t_delivery_ms`).
    pub t_phys_arrival_ms: f64,
    /// Controller holds an active focus/tracking ROI (`TrackStatus != Searching | Lost`).
    pub has_active_roi: bool,
    /// Controller asserts causal target identification on this frame.
    pub target_identified: bool,
    /// Reported normalized focus/tracking ROI `[x0, y0, x1, y1]`.
    pub roi_box: [f64; 4],
    /// True physical lens optical extension including backlash (`µm`).
    pub z_lens_opt_um: f64,
    /// True physical axial sensor-shift back-focus offset (`µm`).
    pub z_axial_shift_um: f64,
    /// True physical focus distance corresponding to `z_lens_opt_um + z_axial_shift_um` (`m`).
    pub z_actual_m: f64,
    /// True when physical lens motor + backlash + axial shift have arrived
    /// (not mid-initial-slew or unseated reversal).
    pub physically_settled: bool,
    /// Terminal or per-frame AF confirmation status (`Some(Locked)` = green beep).
    pub reported_status: Option<AfStatus>,
}

impl ObsFrame {
    /// Combined physical focus extension `z_lens_opt_um + z_axial_shift_um` (`µm`).
    #[inline]
    pub fn z_actual_um(&self) -> f64 {
        self.z_lens_opt_um + self.z_axial_shift_um
    }

    /// Causal target-ID timestamp `t_delivery_ms + vision_id_cpu_ms` (`ms`).
    #[inline]
    pub fn t_causal_id_ms(&self) -> f64 {
        (self.t_delivery_ms + self.vision_id_cpu_ms.max(0.0)).max(1e-3)
    }
}

/// Paired per-frame ground-truth and observable state for post-hoc scoring.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrameTraceRecord {
    pub gt: GtFrame,
    pub obs: ObsFrame,
}

/// Episode-level physical and energy metadata supplied alongside frame traces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpisodeMeta {
    pub arm_id: String,
    pub is_oracle: bool,
    pub camera_id: String,
    pub scenario: TrackingScenario,
    pub shooting_mode: ShootingMode,
    pub crossover_mode: Option<CrossoverSelectMode>,
    pub flat_trap: Option<FlatTrapKind>,
    pub scene_asset_id: String,
    pub trial_index: usize,
    pub seed: u64,
    /// Standard half-depth-of-field `aperture_f * coc_standard_um` (`LensSpec::half_dof_um`, `µm`).
    pub std_half_dof_um: f64,
    /// Pixel-critical half-depth-of-field `aperture_f * coc_limit_um` (`LensSpec::critical_half_dof_um`, `µm`).
    pub crit_half_dof_um: f64,
    /// Full usable lens extension stroke (`µm`) for hunt detection.
    pub stroke_um: f64,
    pub native_readout_hz: f64,
    pub episode_duration_s: f64,
    pub active_cpu_mj: f64,
    pub active_motor_mj: f64,
    pub axial_coil_mj: f64,
    pub preview_mj: f64,
    pub max_preview_duty_pct: f64,
    pub max_thermal_duty_pct: f64,
    pub safety_violations: u32,
    pub slew_violations: u32,
    pub duty_violations: u32,
    pub thermal_violations: u32,
}

/// One resolved ground-truth re-lock event following a confirmed drop or swap.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RelockEvent {
    /// Timestamp when ground-truth lock was first lost (`ms`).
    pub t_loss_ms: f64,
    /// Stopwatch origin: `t_loss_ms` if target was visible at loss, or exact
    /// `t_reemerge_ms` when target re-emerged from opaque occlusion (`ms`).
    pub t_clock_start_ms: f64,
    /// Time from `t_clock_start_ms` until spatial hold returned on `gt_target` (`ms`).
    pub re_id_ms: f64,
    /// Time from `t_clock_start_ms` until BOTH spatially held AND physically
    /// focus-settled within DoF of `z_gt` (`ms`, equal to `relock_ms`).
    pub re_settle_ms: f64,
    /// Total ground-truth re-lock latency (`ms`, strictly `== re_settle_ms >= re_id_ms >= 0`).
    pub relock_ms: f64,
    /// Whether the loss occurred while `gt_target` was hidden behind an opaque occluder.
    pub lost_while_occluded: bool,
    /// Whether the system latched onto a wrong person or foreground obstacle during the loss.
    pub was_swap: bool,
}

/// Complete, invariant-checked ground-truth score for one episode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpisodeScore {
    pub meta: EpisodeMeta,
    pub total_frames: usize,
    pub eval_frames: usize,
    pub visible_frames: usize,
    pub occluded_frames: usize,
    pub held_frames: usize,
    pub visible_held_frames: usize,
    pub occluded_held_frames: usize,
    pub sharp_frames: usize,
    pub focusable_episode: bool,
    /// Causal time to first valid target identification (`None` when never identified or unfocusable).
    pub id_ms: Option<f64>,
    /// True physical lens + backlash + axial-shift arrival (`None` when never settled or unfocusable).
    pub settle_ms: Option<f64>,
    /// `100 * held_frames / eval_frames` across all in-frame post-acquisition ticks.
    pub held_pct: f64,
    /// `100 * visible_held_frames / visible_frames` (`visible_frac >= 0.35`).
    pub visible_held_pct: Option<f64>,
    /// `100 * occluded_held_frames / occluded_frames` (behind pillar/pole or closer crossing person).
    pub occluded_held_pct: Option<f64>,
    /// `100 * sharp_frames / eval_frames` (`held && in_dof(z_actual, z_gt)`).
    pub sharp_pct: f64,
    /// Confirmed ground-truth lock-loss count (`== relock_events.len() + unresolved_losses`).
    pub drops: u32,
    /// Confirmed wrong-person or foreground-obstacle hijack count (`<= drops`).
    pub swaps: u32,
    /// Confirmed losses that never recovered both spatial hold and in-DoF focus.
    pub unresolved_losses: u32,
    /// Resolved recovery events (empty whenever `drops == 0 && swaps == 0`).
    pub relock_events: Vec<RelockEvent>,
    /// Root-mean-square depth error (`cm`) across focusable in-frame post-acquisition ticks.
    pub rms_depth_err_cm: Option<f64>,
    /// Per-stop physical optical overshoot samples (`µm`) on `erratic_sprint_and_stop`.
    pub stop_overshoots_um: Vec<f64>,
    /// 95th-percentile tap-box drift (`px` on `640×480` reference) on tapped episodes.
    pub tap_drift_px_p95: Option<f64>,
    /// False green confirmation or hunt on `tap_flat_low_contrast` (`Some(bool)` on that scenario).
    pub flat_false_lock: Option<bool>,
    /// Honest non-green refusal without hunt on unfocusable flat/sky (`Some(bool)` when unfocusable).
    pub flat_honest_refusal: Option<bool>,
    /// Visible focus hunt (`>= 2` large direction reversals or sweep `> 35%` on flat/sky).
    pub visible_hunt: bool,
    /// Total AF energy (`CPU + motor + axial coil + preview`, `mJ`).
    pub total_energy_mj: f64,
    /// Mean AF power (`mJ / s == mW`) over `episode_duration_s`.
    pub energy_mj_per_sec: f64,
}

impl EpisodeScore {
    /// Verifies all mathematical coherence invariants on this episode.
    pub fn check_invariants(&self) -> Result<(), String> {
        if let Some(s) = self.settle_ms {
            let Some(i) = self.id_ms else {
                return Err(format!("settle_ms={s:.3} present while id_ms is None"));
            };
            if !(i > 0.0 && i.is_finite() && s.is_finite() && i <= s + 1e-9) {
                return Err(format!(
                    "violated 0 < id_ms <= settle_ms: id={i:.4}, settle={s:.4}"
                ));
            }
        }
        if let Some(i) = self.id_ms {
            if !(i > 0.0 && i.is_finite()) {
                return Err(format!("non-positive id_ms={i:.4}"));
            }
        }
        if self.visible_frames + self.occluded_frames != self.eval_frames {
            return Err(format!(
                "frame partition mismatch: vis={} + occ={} != eval={}",
                self.visible_frames, self.occluded_frames, self.eval_frames
            ));
        }
        if self.visible_held_frames + self.occluded_held_frames != self.held_frames {
            return Err(format!(
                "held partition mismatch: vis_held={} + occ_held={} != held={}",
                self.visible_held_frames, self.occluded_held_frames, self.held_frames
            ));
        }
        if self.sharp_frames > self.held_frames || self.held_frames > self.eval_frames {
            return Err(format!(
                "count ordering violated: sharp={} <= held={} <= eval={}",
                self.sharp_frames, self.held_frames, self.eval_frames
            ));
        }
        if !(0.0..=100.0 + 1e-9).contains(&self.held_pct)
            || !(0.0..=100.0 + 1e-9).contains(&self.sharp_pct)
            || self.sharp_pct > self.held_pct + 1e-9
        {
            return Err(format!(
                "pct ordering violated: sharp_pct={:.4}, held_pct={:.4}",
                self.sharp_pct, self.held_pct
            ));
        }
        let expected_drops =
            (self.relock_events.len() as u32).saturating_add(self.unresolved_losses);
        if self.drops != expected_drops {
            return Err(format!(
                "drops={} != relocks={} + unresolved={}",
                self.drops,
                self.relock_events.len(),
                self.unresolved_losses
            ));
        }
        if self.swaps > self.drops {
            return Err(format!("swaps={} > drops={}", self.swaps, self.drops));
        }
        if self.drops == 0 && self.swaps == 0 && !self.relock_events.is_empty() {
            return Err("drops==0 && swaps==0 must have 0 relock events".to_owned());
        }
        if self.drops > 0 && self.held_frames >= self.eval_frames {
            return Err(format!(
                "drops={} requires held_frames={} < eval_frames={}",
                self.drops, self.held_frames, self.eval_frames
            ));
        }
        for (idx, ev) in self.relock_events.iter().enumerate() {
            if !(ev.re_id_ms >= 0.0
                && ev.re_settle_ms >= ev.re_id_ms - 1e-9
                && (ev.relock_ms - ev.re_settle_ms).abs() <= 1e-9
                && ev.relock_ms.is_finite())
            {
                return Err(format!(
                    "relock[{idx}] incoherent: re_id={:.4}, re_settle={:.4}, relock={:.4}",
                    ev.re_id_ms, ev.re_settle_ms, ev.relock_ms
                ));
            }
        }
        Ok(())
    }
}

#[inline]
pub fn box_area(b: [f64; 4]) -> f64 {
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
}

#[inline]
pub fn box_center(b: [f64; 4]) -> [f64; 2] {
    [0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])]
}

#[inline]
fn box_intersection(a: [f64; 4], b: [f64; 4]) -> f64 {
    let ix = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let iy = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    ix * iy
}

/// Exact intersection-over-union in `[0.0, 1.0]` between two `[x0, y0, x1, y1]` boxes.
#[inline]
pub fn box_iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let inter = box_intersection(a, b);
    if inter <= 0.0 {
        return 0.0;
    }
    let union = (box_area(a) + box_area(b) - inter).max(1e-12);
    (inter / union).clamp(0.0, 1.0)
}

#[inline]
fn point_in_expanded_box(pt: [f64; 2], b: [f64; 4], pad_frac: f64) -> bool {
    let w = (b[2] - b[0]).max(1e-6);
    let h = (b[3] - b[1]).max(1e-6);
    let px = w * pad_frac;
    let py = h * pad_frac;
    pt[0] >= b[0] - px && pt[0] <= b[2] + px && pt[1] >= b[1] - py && pt[1] <= b[3] + py
}

/// Computes exact z-buffered `visible_frac in [0.0, 1.0]` of `target_box` at
/// depth `z_target_m` against all active distractors/occluders (solid pillar,
/// pole, closer crossing person `z_other < z_target_m`, and partial see-through
/// fence/branch overlays) over a `16×16` sub-cell raster of `target_box`.
pub fn compute_z_buffered_visible_frac(
    target_box: [f64; 4],
    z_target_m: f64,
    distractors: &[Option<GtDistractor>; MAX_GT_DISTRACTORS],
) -> f64 {
    const N: usize = 16;
    let tw = (target_box[2] - target_box[0]).max(0.0);
    let th = (target_box[3] - target_box[1]).max(0.0);
    if tw <= 1e-9 || th <= 1e-9 {
        return 0.0;
    }
    let mut vis_sum = 0.0_f64;
    for r in 0..N {
        let y = target_box[1] + ((r as f64) + 0.5) / (N as f64) * th;
        for c in 0..N {
            let x = target_box[0] + ((c as f64) + 0.5) / (N as f64) * tw;
            let mut transmittance = 1.0_f64;
            for d in distractors.iter().flatten() {
                // Only strictly nearer objects (`z_d < z_target`) can occlude the target.
                if d.z_m + 1e-3 >= z_target_m || d.opacity <= 0.0 {
                    continue;
                }
                let hits_primary = x >= d.box_xyxy[0]
                    && x <= d.box_xyxy[2]
                    && y >= d.box_xyxy[1]
                    && y <= d.box_xyxy[3];
                let hits_body = d
                    .body_box
                    .is_some_and(|bb| x >= bb[0] && x <= bb[2] && y >= bb[1] && y <= bb[3]);
                if hits_primary || hits_body {
                    transmittance *= (1.0 - d.opacity.clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    if transmittance <= 1e-6 {
                        transmittance = 0.0;
                        break;
                    }
                }
            }
            vis_sum += transmittance;
        }
    }
    (vis_sum / ((N * N) as f64)).clamp(0.0, 1.0)
}

/// Scale-appropriate symmetric spatial alignment between reported `roi` and a
/// ground-truth target box: rejects inflated full-frame boxes and off-target
/// corner grazes while accepting accurate eye, face/head, person, or tap boxes.
fn box_aligns_scale_aware(roi: [f64; 4], target: [f64; 4]) -> bool {
    let ra = box_area(roi);
    let ta = box_area(target);
    if ra <= 1e-8 || ta <= 1e-8 {
        return false;
    }
    let ratio = ra / ta;
    let iou = box_iou(roi, target);
    if iou >= 0.25 && (0.08..=4.0).contains(&ratio) {
        return true;
    }
    let rc = box_center(roi);
    point_in_expanded_box(rc, target, 0.12) && (0.10..=3.2).contains(&ratio) && iou >= 0.10
}

fn roi_aligns_with_gt(roi: [f64; 4], gt: &GtFrame) -> bool {
    if box_aligns_scale_aware(roi, gt.target_box) {
        return true;
    }
    if let Some(eye) = gt.target_eye_box {
        let ra = box_area(roi);
        let ta = box_area(gt.target_box).max(1e-8);
        let ea = box_area(eye).max(1e-8);
        let eye_cov = box_intersection(roi, eye) / ea;
        let rc = box_center(roi);
        if (box_iou(roi, eye) >= 0.20
            || (eye_cov >= 0.50 && point_in_expanded_box(rc, gt.target_box, 0.05)))
            && ra <= 1.6 * ta
        {
            return true;
        }
    }
    if let Some(body) = gt.target_body_box {
        let ba = box_area(body).max(1e-8);
        let ratio = box_area(roi) / ba;
        if box_iou(roi, body) >= 0.30 && (0.18..=2.4).contains(&ratio) {
            return true;
        }
    }
    false
}

fn roi_aligns_with_distractor(roi: [f64; 4], d: &GtDistractor) -> bool {
    if box_aligns_scale_aware(roi, d.box_xyxy) {
        return true;
    }
    if let Some(body) = d.body_box {
        let ba = box_area(body).max(1e-8);
        let ratio = box_area(roi) / ba;
        if box_iou(roi, body) >= 0.30 && (0.18..=2.4).contains(&ratio) {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, Copy)]
struct FrameVerdict {
    spatially_held: bool,
    in_dof: bool,
    hijacked_person: bool,
    hijacked_obstacle: bool,
}

/// Evaluates one frame with 100% arm-agnostic spatial + 3D depth crossover rules.
fn classify_frame(gt: &GtFrame, obs: &ObsFrame, std_half_dof_um: f64) -> FrameVerdict {
    let r_std = std_half_dof_um.max(1.0);
    let z_act = obs.z_actual_um();
    let err_gt = (z_act - gt.z_gt_ext_um).abs();
    let in_dof = gt.focusable && err_gt <= r_std;

    if !obs.has_active_roi {
        return FrameVerdict {
            spatially_held: false,
            in_dof,
            hijacked_person: false,
            hijacked_obstacle: false,
        };
    }

    let raw_on_gt = roi_aligns_with_gt(obs.roi_box, gt);
    let mut hijacked_person = false;
    let mut hijacked_obstacle = false;

    for d in gt.distractors.iter().flatten() {
        let sep_um = (d.z_ext_um - gt.z_gt_ext_um).abs();
        let depth_distinct = sep_um > 1.6 * r_std;
        let err_d = (z_act - d.z_ext_um).abs();
        let focus_on_d =
            gt.focusable && depth_distinct && err_d <= 1.35 * r_std && err_d + 0.5 * r_std < err_gt;

        match d.kind {
            DistractorKind::OtherPerson => {
                let on_other = roi_aligns_with_distractor(obs.roi_box, d);
                if on_other && !raw_on_gt {
                    // Box jumped cleanly off target onto the other person.
                    hijacked_person = true;
                } else if on_other && raw_on_gt && focus_on_d {
                    // Two walkers overlap in (x, y) at distinct depths (`z_1 != z_2`):
                    // pulling focus onto the other walker's plane is a real swap,
                    // whereas keeping focus on `z_gt` while aligned with `gt_target`
                    // stays genuinely held and sharp through the crossover!
                    hijacked_person = true;
                }
            }
            DistractorKind::ForegroundObstacle => {
                let inter_frac =
                    box_intersection(obs.roi_box, d.box_xyxy) / box_area(obs.roi_box).max(1e-8);
                if !raw_on_gt
                    && (roi_aligns_with_distractor(obs.roi_box, d)
                        || (inter_frac >= 0.40 && focus_on_d))
                {
                    hijacked_obstacle = true;
                } else if raw_on_gt && inter_frac >= 0.20 && focus_on_d {
                    // Box overlaps foreground pillar/pole/fence and focus snapped to the obstacle plane.
                    hijacked_obstacle = true;
                }
            }
        }
    }

    // Spatial hold is broken when the box left `gt_target` OR swapped onto the
    // crossing person (including depth-confirmed swap during 2D silhouette overlap)
    // OR jumped onto a solid/foreground obstacle's depth.
    let spatially_held = raw_on_gt && !hijacked_person && !hijacked_obstacle;

    FrameVerdict {
        spatially_held,
        in_dof,
        hijacked_person,
        hijacked_obstacle,
    }
}

#[derive(Debug, Clone, Copy)]
struct PendingLoss {
    streak: usize,
    t_loss_ms: f64,
    lost_while_occluded: bool,
    t_clock_start_ms: Option<f64>,
    saw_swap: bool,
    confirmed: bool,
    t_re_id_ms: Option<f64>,
}

fn percentile_f64(vals: &mut [f64], q: f64) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f64::total_cmp);
    let idx = ((vals.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    Some(vals[idx.min(vals.len() - 1)])
}

/// Counts large optical direction reversals and total optical travel span (`µm`).
fn detect_visible_hunt(
    trace: &[FrameTraceRecord],
    std_half_dof_um: f64,
    stroke_um: f64,
) -> (bool, u32) {
    if trace.len() < 3 {
        return (false, 0);
    }
    let rev_thresh = (1.8 * std_half_dof_um).max(0.05 * stroke_um).max(18.0);
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    let mut anchor = trace[0].obs.z_actual_um();
    let mut dir: i8 = 0;
    let mut reversals = 0u32;
    for rec in trace {
        let z = rec.obs.z_actual_um();
        z_min = z_min.min(z);
        z_max = z_max.max(z);
        let dz = z - anchor;
        if dir == 0 {
            if dz.abs() >= rev_thresh {
                dir = if dz > 0.0 { 1 } else { -1 };
                anchor = z;
            }
        } else if (dir > 0 && z > anchor) || (dir < 0 && z < anchor) {
            anchor = z;
        } else if (dir > 0 && anchor - z >= rev_thresh) || (dir < 0 && z - anchor >= rev_thresh) {
            reversals = reversals.saturating_add(1);
            dir = -dir;
            anchor = z;
        }
    }
    let span = (z_max - z_min).max(0.0);
    let unfocusable = trace.iter().any(|r| !r.gt.focusable);
    let hunt = if unfocusable {
        reversals >= 2 || span > 0.35 * stroke_um.max(50.0)
    } else {
        reversals >= 3
    };
    (hunt, reversals)
}

/// Scores a single episode from its complete post-hoc `(GtFrame, ObsFrame)` trace.
pub fn score_episode_trace(meta: EpisodeMeta, trace: &[FrameTraceRecord]) -> EpisodeScore {
    let focusable_episode = trace.iter().any(|r| r.gt.in_frame && r.gt.focusable);
    let r_std = meta.std_half_dof_um.max(1.0);

    // 1. Causal target-ID latency (`id_ms`) and true physical arrival latency (`settle_ms`).
    let mut id_ms: Option<f64> = None;
    let mut id_frame_idx: Option<usize> = None;
    let mut settle_ms: Option<f64> = None;
    let mut settle_frame_idx: Option<usize> = None;

    if focusable_episode {
        for (idx, rec) in trace.iter().enumerate() {
            if !rec.gt.in_frame || !rec.gt.focusable {
                continue;
            }
            let v = classify_frame(&rec.gt, &rec.obs, r_std);
            if id_ms.is_none() && rec.obs.target_identified && v.spatially_held {
                let t_id = rec.obs.t_causal_id_ms();
                id_ms = Some(t_id);
                id_frame_idx = Some(idx);
            }
            if let Some(t_id) = id_ms {
                if settle_ms.is_none() && v.spatially_held && v.in_dof && rec.obs.physically_settled
                {
                    let t_set = rec.obs.t_phys_arrival_ms.max(t_id);
                    settle_ms = Some(t_set);
                    settle_frame_idx = Some(idx);
                    break;
                }
            }
        }
    }

    // 2. Ground-truth retention:
    //    - On continuous `AfContinuous` episodes: across ALL in-frame post-acquisition ticks
    //      (including occluded frames behind a solid pillar/pole OR behind a closer crossing
    //      person!; starts at 0 if never acquired so a blind controller scores 0% held).
    //    - On single-shot `AfSingle` / `FullPressSnap` episodes: at the terminal captured
    //      still-photo exposure (`trace.len() - 1`), while convergence speed is scored directly
    //      via `id_ms` and physical `settle_ms` above (eliminating search-step dilution).
    let eval_start = match meta.shooting_mode {
        ShootingMode::AfContinuous => id_frame_idx.unwrap_or(0),
        ShootingMode::AfSingle | ShootingMode::FullPressSnap => trace.len().saturating_sub(1),
    };
    let mut visible_frames = 0usize;
    let mut occluded_frames = 0usize;
    let mut visible_held_frames = 0usize;
    let mut occluded_held_frames = 0usize;
    let mut sharp_frames = 0usize;
    let mut sq_err_cm_sum = 0.0_f64;
    let mut depth_err_n = 0usize;

    for rec in trace.iter().skip(eval_start) {
        if !rec.gt.in_frame {
            continue;
        }
        let v = classify_frame(&rec.gt, &rec.obs, r_std);
        let is_occluded = rec.gt.visible_frac < VIS_OCCLUDED_THRESH;
        if is_occluded {
            occluded_frames += 1;
            if v.spatially_held {
                occluded_held_frames += 1;
            }
        } else {
            visible_frames += 1;
            if v.spatially_held {
                visible_held_frames += 1;
            }
        }
        if v.spatially_held && v.in_dof {
            sharp_frames += 1;
        }
        if rec.gt.focusable {
            let za = rec.obs.z_actual_m.clamp(0.05, MAX_DEPTH_ERR_CLAMP_M);
            let zg = rec.gt.z_gt_m.clamp(0.05, MAX_DEPTH_ERR_CLAMP_M);
            let err_cm = 100.0 * (za - zg);
            sq_err_cm_sum += err_cm * err_cm;
            depth_err_n += 1;
        }
    }

    let eval_frames = visible_frames + occluded_frames;
    let held_frames = visible_held_frames + occluded_held_frames;
    let (held_pct, sharp_pct) = if eval_frames > 0 {
        (
            100.0 * (held_frames as f64) / (eval_frames as f64),
            100.0 * (sharp_frames as f64) / (eval_frames as f64),
        )
    } else {
        (0.0, 0.0)
    };
    let visible_held_pct = if visible_frames > 0 {
        Some(100.0 * (visible_held_frames as f64) / (visible_frames as f64))
    } else {
        None
    };
    let occluded_held_pct = if occluded_frames > 0 {
        Some(100.0 * (occluded_held_frames as f64) / (occluded_frames as f64))
    } else {
        None
    };
    let rms_depth_err_cm = if depth_err_n > 0 {
        Some((sq_err_cm_sum / (depth_err_n as f64)).sqrt())
    } else {
        None
    };

    // 3. Exact coherent Drops, Swaps, and Re-lock (`re_id_ms <= re_settle_ms == relock_ms`).
    //    Evaluated from initial lock (`settle_frame_idx`, or `id_frame_idx` when spatial ID
    //    succeeded before lock) across all in-frame focusable ticks.
    let mut drops = 0u32;
    let mut swaps = 0u32;
    let mut unresolved_losses = 0u32;
    let mut relock_events = Vec::new();

    if matches!(
        meta.shooting_mode,
        ShootingMode::AfSingle | ShootingMode::FullPressSnap
    ) {
        if id_frame_idx.is_some() {
            if let Some(last) = trace.last() {
                if last.gt.in_frame && last.gt.focusable {
                    let v = classify_frame(&last.gt, &last.obs, r_std);
                    if !v.spatially_held {
                        drops = 1;
                        unresolved_losses = 1;
                        if v.hijacked_person || v.hijacked_obstacle {
                            swaps = 1;
                        }
                    }
                }
            }
        }
    } else if let Some(lock_start) = settle_frame_idx.or(id_frame_idx) {
        let mut active_seg = trace[lock_start].gt.segment_id;
        let mut pending: Option<PendingLoss> = None;

        for rec in trace.iter().skip(lock_start + 1) {
            if !rec.gt.in_frame || !rec.gt.focusable {
                continue;
            }
            let v = classify_frame(&rec.gt, &rec.obs, r_std);
            let is_occ = rec.gt.visible_frac < VIS_OCCLUDED_THRESH;
            let swap_now = v.hijacked_person || v.hijacked_obstacle;
            let t_now = rec.obs.t_delivery_ms;

            // If a whip-pan introduced a new subject segment and the previous
            // segment was cleanly held before exiting the frame, treat re-entry
            // as a post-whip-pan recovery only if the controller fails to hold.
            if rec.gt.segment_id != active_seg {
                if let Some(p) = pending.take() {
                    if p.confirmed {
                        unresolved_losses = unresolved_losses.saturating_add(1);
                    }
                }
                active_seg = rec.gt.segment_id;
            }

            match pending.as_mut() {
                None => {
                    if !v.spatially_held {
                        let confirmed = LOSS_DEBOUNCE_FRAMES <= 1;
                        if confirmed {
                            drops = drops.saturating_add(1);
                            if swap_now {
                                swaps = swaps.saturating_add(1);
                            }
                        }
                        pending = Some(PendingLoss {
                            streak: 1,
                            t_loss_ms: t_now,
                            lost_while_occluded: is_occ,
                            t_clock_start_ms: if is_occ { None } else { Some(t_now) },
                            saw_swap: swap_now,
                            confirmed,
                            t_re_id_ms: None,
                        });
                    }
                }
                Some(p) => {
                    // Latch ground-truth re-emergence timestamp the instant an
                    // occluded-at-loss target becomes visible again.
                    if p.t_clock_start_ms.is_none() && !is_occ {
                        p.t_clock_start_ms = Some(t_now);
                    }

                    if !p.confirmed {
                        if !v.spatially_held {
                            p.streak += 1;
                            p.saw_swap |= swap_now;
                            if p.streak >= LOSS_DEBOUNCE_FRAMES {
                                p.confirmed = true;
                                drops = drops.saturating_add(1);
                                if p.saw_swap {
                                    swaps = swaps.saturating_add(1);
                                }
                            }
                        } else {
                            // Isolated 1-frame noise blip: recovered immediately, not a drop.
                            pending = None;
                        }
                    } else {
                        if swap_now && !p.saw_swap {
                            p.saw_swap = true;
                            swaps = swaps.saturating_add(1);
                        }
                        if v.spatially_held {
                            if p.t_re_id_ms.is_none() {
                                p.t_re_id_ms = Some(rec.obs.t_causal_id_ms());
                            }
                            if v.in_dof && rec.obs.physically_settled {
                                let t_id_rec =
                                    p.t_re_id_ms.unwrap_or_else(|| rec.obs.t_causal_id_ms());
                                let t_set_rec = rec.obs.t_phys_arrival_ms.max(t_id_rec);
                                // If recovered before full re-emergence, clamp clock origin so
                                // hidden duration is never billed and latency clamps cleanly to 0 ms.
                                let start = p.t_clock_start_ms.unwrap_or(t_set_rec);
                                let re_id_ms = (t_id_rec - start).max(0.0);
                                let re_settle_ms = (t_set_rec - start).max(re_id_ms);
                                relock_events.push(RelockEvent {
                                    t_loss_ms: p.t_loss_ms,
                                    t_clock_start_ms: start,
                                    re_id_ms,
                                    re_settle_ms,
                                    relock_ms: re_settle_ms,
                                    lost_while_occluded: p.lost_while_occluded,
                                    was_swap: p.saw_swap,
                                });
                                pending = None;
                            }
                        } else {
                            // Lost spatial alignment again before focus settled; require fresh re-ID.
                            p.t_re_id_ms = None;
                        }
                    }
                }
            }
        }

        if let Some(p) = pending {
            if p.confirmed {
                unresolved_losses = unresolved_losses.saturating_add(1);
            }
        }
    }

    // 4. Abrupt-stop physical overshoot (`µm`) on `erratic_sprint_and_stop`.
    let mut stop_overshoots_um = Vec::new();
    let mut seen_stops: Vec<(u8, f64)> = Vec::new();
    for rec in trace {
        if let Some(st) = rec.gt.stop_event {
            let dt = rec.obs.t_phys_arrival_ms - st.t_stop_ms;
            if (0.0..=STOP_OVERSHOOT_WINDOW_MS).contains(&dt) {
                let over = ((rec.obs.z_actual_um() - st.z_stop_ext_um) * st.approach_sign).max(0.0);
                if let Some((_, cur)) = seen_stops.iter_mut().find(|(id, _)| *id == st.stop_id) {
                    *cur = cur.max(over);
                } else {
                    seen_stops.push((st.stop_id, over));
                }
            }
        }
    }
    for (_, ov) in seen_stops {
        stop_overshoots_um.push(ov);
    }

    // 5. Tap-box drift (`px` on 640×480 reference) across all in-frame ticks with a tap anchor.
    let mut tap_drifts = Vec::new();
    for rec in trace {
        if !rec.gt.in_frame {
            continue;
        }
        if let Some(anchor) = rec.gt.tap_anchor_xy {
            let drift_px = if rec.obs.has_active_roi {
                let rc = box_center(rec.obs.roi_box);
                let dx = (rc[0] - anchor[0]) * EVAL_REF_WIDTH_PX;
                let dy = (rc[1] - anchor[1]) * EVAL_REF_HEIGHT_PX;
                dx.hypot(dy)
            } else {
                // Lost tap box on an in-frame tapped point receives a bounded frame-radius penalty.
                0.25 * EVAL_REF_WIDTH_PX
            };
            tap_drifts.push(drift_px);
        }
    }
    let tap_drift_px_p95 = percentile_f64(&mut tap_drifts, 0.95);

    // 6. Visible hunt and flat/low-contrast false-lock + honest-refusal evaluation.
    let (visible_hunt, _rev) = detect_visible_hunt(trace, r_std, meta.stroke_um);
    let any_green = trace
        .iter()
        .any(|r| r.obs.reported_status == Some(AfStatus::Locked));
    let final_rec = trace.last();
    let final_green_out_of_dof = final_rec.is_some_and(|r| {
        r.obs.reported_status == Some(AfStatus::Locked)
            && (!r.gt.focusable || (r.obs.z_actual_um() - r.gt.z_gt_ext_um).abs() > r_std)
    });

    let (flat_false_lock, flat_honest_refusal) = match meta.flat_trap {
        Some(trap) if trap.is_unfocusable() => {
            let false_lock = any_green || visible_hunt;
            (Some(false_lock), Some(!false_lock))
        }
        Some(_) => {
            // 1D edge or repeating stripes: false lock if green outside DoF or visible hunt.
            let false_lock = final_green_out_of_dof || visible_hunt;
            (Some(false_lock), None)
        }
        None => (None, None),
    };

    // 7. Exact energy rate (`mJ / s`).
    let total_energy_mj =
        (meta.active_cpu_mj + meta.active_motor_mj + meta.axial_coil_mj + meta.preview_mj).max(0.0);
    let dur_s = meta.episode_duration_s.max(1e-3);
    let energy_mj_per_sec = total_energy_mj / dur_s;

    EpisodeScore {
        meta,
        total_frames: trace.len(),
        eval_frames,
        visible_frames,
        occluded_frames,
        held_frames,
        visible_held_frames,
        occluded_held_frames,
        sharp_frames,
        focusable_episode,
        id_ms,
        settle_ms,
        held_pct,
        visible_held_pct,
        occluded_held_pct,
        sharp_pct,
        drops,
        swaps,
        unresolved_losses,
        relock_events,
        rms_depth_err_cm,
        stop_overshoots_um,
        tap_drift_px_p95,
        flat_false_lock,
        flat_honest_refusal,
        visible_hunt,
        total_energy_mj,
        energy_mj_per_sec,
    }
}
