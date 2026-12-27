//! Aggregated [`TrackingScorecard`], deterministic JSON persistence
//! (`--save-json`), headroom ranking against `oracle_ceiling`, and concise
//! terminal / Markdown scoreboards.

use crate::whole_system::{GrmkWeightReceipt, ShootingMode};
use gr_af_core::stock_repro::{FujiAfcCustomSet, StockProvenance};
use gr_sim_camera::whole_system::BatterySpec;
use gr_sim_world::DatasetSplit;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use super::compare::{
    compute_composite, CompositeBreakdown, CompositeWeights, ID_P50_CAP_MS, RELOCK_P50_CAP_MS,
    SETTLE_P50_CAP_MS, SETTLE_P95_CAP_MS,
};
use super::controllers::TrackingArmInfo;
use super::scorer::EpisodeScore;
use super::stock_repro_arm::{stock_descriptor_for_profile, stock_provenance_slug, StockAfFamily};
use super::world::TrackingSceneBank;
use super::{
    battery_spec_for_camera, native_af_readout_hz, AxialShiftPolicy, CrossoverSelectMode,
    TrackingBenchConfig, TrackingBenchError, TrackingScenario, TrackingSuite, ARM_ORACLE_CEILING,
    ARM_STOCK_BASELINE, ARM_STOCK_REPRO, ARM_WHOLE_SYSTEM, TAP_SHOOTING_MODES,
    TRACKING_BENCH_SCHEMA_VERSION,
};

/// Exact aggregated ground-truth scorecard over any slice of [`EpisodeScore`]s.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TrackingScorecard {
    pub trials: usize,
    pub focusable_trials: usize,
    /// Median causal sensor-arrival + vision/tracker target-ID latency (`ms`).
    pub id_ms_p50: Option<f64>,
    /// 95th-percentile causal target-ID latency (`ms`).
    pub id_ms_p95: Option<f64>,
    /// Percentage of focusable trials where target was never identified (`[0, 100]`).
    pub unidentified_pct: f64,
    /// Cap-clamped, miss-imputed `id_ms` p50 (`ms` in `[0, ID_P50_CAP_MS]`; each unidentified
    /// focusable trial imputed at `ID_P50_CAP_MS`) used for strictly monotone composite scoring.
    pub imputed_id_ms_p50: Option<f64>,
    /// Median true physical lens + backlash + axial-shift arrival latency (`ms`; settled trials).
    pub settle_ms_p50: Option<f64>,
    /// 95th-percentile true physical arrival latency (`ms`; settled trials).
    pub settle_ms_p95: Option<f64>,
    /// Percentage of focusable trials that never achieved physical focus settle (`[0, 100]`).
    pub unsettled_pct: f64,
    /// Cap-clamped, miss-imputed `settle_ms` p50 (`ms` in `[0, SETTLE_P50_CAP_MS]`; `>= imputed_id_ms_p50`).
    pub imputed_settle_ms_p50: Option<f64>,
    /// Cap-clamped, miss-imputed `settle_ms` p95 (`ms` in `[0, SETTLE_P95_CAP_MS]`; `>= imputed_settle_ms_p50`).
    pub imputed_settle_ms_p95: Option<f64>,
    /// Ground-truth spatial retention across all in-frame post-acquisition ticks (`%`).
    pub held_pct: f64,
    /// Retention on visible ticks (`visible_frac >= 0.35`, `%`).
    pub visible_held_pct: Option<f64>,
    /// Retention on occluded ticks (behind pillar/pole or closer crossing person, `%`).
    pub occluded_held_pct: Option<f64>,
    /// Ground-truth sharp retention (`held && in_dof(z_actual, z_gt)`, `%`).
    pub sharp_pct: f64,
    /// Confirmed ground-truth lock losses per 100 episodes.
    pub drops_per_100: f64,
    /// Confirmed wrong-person or foreground-obstacle hijacks per 100 episodes.
    pub swaps_per_100: f64,
    pub total_drops: u32,
    pub total_swaps: u32,
    pub relock_count: u32,
    pub unresolved_loss_count: u32,
    /// Percentage of confirmed lock losses that never re-locked (`0.0` when `total_drops == 0`).
    pub unresolved_loss_rate: f64,
    /// Median ground-truth recovery latency from `t_loss` or `t_reemerge` (`None` when `relock_count == 0`).
    pub relock_ms_p50: Option<f64>,
    /// Cap-clamped, unresolved-imputed `relock_ms` p50 (`ms` in `[0, RELOCK_P50_CAP_MS]`; each
    /// unresolved loss imputed at `RELOCK_P50_CAP_MS`) used for strictly monotone composite scoring.
    pub imputed_relock_ms_p50: Option<f64>,
    /// 95th-percentile ground-truth recovery latency (`None` when `relock_count == 0`).
    pub relock_ms_p95: Option<f64>,
    /// Median split re-ID recovery latency (`<= re_settle_ms_p50`).
    pub re_id_ms_p50: Option<f64>,
    /// Median split physical re-settle recovery latency (`== relock_ms_p50`).
    pub re_settle_ms_p50: Option<f64>,
    /// Mean root-mean-square continuous depth error (`cm`).
    pub rms_depth_err_cm: Option<f64>,
    /// 95th-percentile physical optical overshoot at abrupt stops (`µm`, `erratic_sprint_and_stop`).
    pub stop_overshoot_um_p95: Option<f64>,
    /// 95th-percentile tap-box drift (`px` on 640×480 reference).
    pub tap_drift_px_p95: Option<f64>,
    /// False green confirmation or hunt percentage on `tap_flat_low_contrast` (`%`).
    pub flat_false_lock_pct: Option<f64>,
    /// Honest refusal percentage on unfocusable flat wall & smooth sky (`%`).
    pub flat_honest_refusal_pct: Option<f64>,
    /// Visible focus hunt percentage across all episodes in this slice (`%`).
    pub visible_hunt_pct: f64,
    /// Mean AF power (`mJ / s`) across episodes.
    pub energy_mj_per_sec: f64,
    /// Estimated photos per full battery charge (per-camera CIPA cycle average).
    pub shots_per_charge: f64,
    pub cipa_baseline_shots: f64,
    pub max_preview_duty_pct: f64,
    pub max_thermal_duty_pct: f64,
    pub safety_violations: u32,
    pub slew_violations: u32,
    pub duty_violations: u32,
    pub thermal_violations: u32,
    /// Transparent `[0, 100]` hillclimb composite score.
    pub composite_score: f64,
    pub composite_breakdown: CompositeBreakdown,
}

fn quantile_sorted(sorted: &[f64], q: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    Some(sorted[idx.min(sorted.len() - 1)])
}

/// Aggregates a slice of [`EpisodeScore`]s into a [`TrackingScorecard`].
pub fn summarize_episodes(
    episodes: &[&EpisodeScore],
    batteries: &BTreeMap<String, BatterySpec>,
    weights: &CompositeWeights,
) -> TrackingScorecard {
    let n = episodes.len();
    if n == 0 {
        return TrackingScorecard::default();
    }
    let nf = n as f64;

    let mut focusable_trials = 0usize;
    let mut ids = Vec::with_capacity(n);
    let mut settles = Vec::with_capacity(n);
    let mut eval_f = 0usize;
    let mut vis_f = 0usize;
    let mut occ_f = 0usize;
    let mut held_f = 0usize;
    let mut vis_held_f = 0usize;
    let mut occ_held_f = 0usize;
    let mut sharp_f = 0usize;
    let mut total_drops = 0u32;
    let mut total_swaps = 0u32;
    let mut unresolved_loss_count = 0u32;
    let mut relocks = Vec::new();
    let mut re_ids = Vec::new();
    let mut re_settles = Vec::new();
    let mut rms_sum = 0.0_f64;
    let mut rms_n = 0usize;
    let mut stop_ov = Vec::new();
    let mut tap_drifts = Vec::new();
    let mut flat_n = 0usize;
    let mut flat_fl = 0usize;
    let mut flat_unfoc_n = 0usize;
    let mut flat_honest = 0usize;
    let mut hunts = 0usize;
    let mut energy_sum = 0.0_f64;
    let mut dur_sum = 0.0_f64;
    let mut max_prev_duty = 0.0_f64;
    let mut max_therm_duty = 0.0_f64;
    let mut safety_v = 0u32;
    let mut slew_v = 0u32;
    let mut duty_v = 0u32;
    let mut therm_v = 0u32;
    let mut per_cam_mj: BTreeMap<&str, (usize, f64)> = BTreeMap::new();

    for ep in episodes {
        if ep.focusable_episode {
            focusable_trials += 1;
            if let Some(i) = ep.id_ms {
                ids.push(i);
            }
            if let Some(s) = ep.settle_ms {
                settles.push(s);
            }
            eval_f += ep.eval_frames;
            vis_f += ep.visible_frames;
            occ_f += ep.occluded_frames;
            held_f += ep.held_frames;
            vis_held_f += ep.visible_held_frames;
            occ_held_f += ep.occluded_held_frames;
            sharp_f += ep.sharp_frames;
        }
        total_drops = total_drops.saturating_add(ep.drops);
        total_swaps = total_swaps.saturating_add(ep.swaps);
        unresolved_loss_count = unresolved_loss_count.saturating_add(ep.unresolved_losses);
        for ev in &ep.relock_events {
            relocks.push(ev.relock_ms);
            re_ids.push(ev.re_id_ms);
            re_settles.push(ev.re_settle_ms);
        }
        if let Some(r) = ep.rms_depth_err_cm {
            rms_sum += r;
            rms_n += 1;
        }
        stop_ov.extend_from_slice(&ep.stop_overshoots_um);
        if let Some(d) = ep.tap_drift_px_p95 {
            tap_drifts.push(d);
        }
        if let Some(fl) = ep.flat_false_lock {
            flat_n += 1;
            flat_fl += usize::from(fl);
        }
        if let Some(hr) = ep.flat_honest_refusal {
            flat_unfoc_n += 1;
            flat_honest += usize::from(hr);
        }
        hunts += usize::from(ep.visible_hunt);
        energy_sum += ep.total_energy_mj;
        dur_sum += ep.meta.episode_duration_s.max(1e-3);
        max_prev_duty = max_prev_duty.max(ep.meta.max_preview_duty_pct);
        max_therm_duty = max_therm_duty.max(ep.meta.max_thermal_duty_pct);
        safety_v = safety_v.saturating_add(ep.meta.safety_violations);
        slew_v = slew_v.saturating_add(ep.meta.slew_violations);
        duty_v = duty_v.saturating_add(ep.meta.duty_violations);
        therm_v = therm_v.saturating_add(ep.meta.thermal_violations);

        let entry = per_cam_mj
            .entry(ep.meta.camera_id.as_str())
            .or_insert((0, 0.0));
        entry.0 += 1;
        entry.1 += ep.total_energy_mj;
    }

    ids.sort_by(f64::total_cmp);
    settles.sort_by(f64::total_cmp);
    relocks.sort_by(f64::total_cmp);
    re_ids.sort_by(f64::total_cmp);
    re_settles.sort_by(f64::total_cmp);
    stop_ov.sort_by(f64::total_cmp);
    tap_drifts.sort_by(f64::total_cmp);

    let miss_ids = focusable_trials.saturating_sub(ids.len());
    let miss_settles = focusable_trials.saturating_sub(settles.len());
    let unidentified_pct = if focusable_trials > 0 {
        100.0 * (miss_ids as f64) / (focusable_trials as f64)
    } else {
        0.0
    };
    let unsettled_pct = if focusable_trials > 0 {
        100.0 * (miss_settles as f64) / (focusable_trials as f64)
    } else {
        0.0
    };
    let relock_count = relocks.len() as u32;
    let unresolved_loss_rate = if total_drops > 0 {
        100.0 * f64::from(unresolved_loss_count) / f64::from(total_drops)
    } else {
        0.0
    };
    let imputed_id_ms_p50 = quantile_imputed_capped(&ids, miss_ids, 0.50, ID_P50_CAP_MS);
    let imputed_settle_ms_p50 =
        quantile_imputed_capped(&settles, miss_settles, 0.50, SETTLE_P50_CAP_MS);
    let imputed_settle_ms_p95 =
        quantile_imputed_capped(&settles, miss_settles, 0.95, SETTLE_P95_CAP_MS);
    let imputed_relock_ms_p50 = quantile_imputed_capped(
        &relocks,
        unresolved_loss_count as usize,
        0.50,
        RELOCK_P50_CAP_MS,
    );

    let (cipa_baseline_shots, shots_per_charge) = {
        let mut sb = 0.0_f64;
        let mut se = 0.0_f64;
        let mut nc = 0usize;
        for (cid, (cnt, tot_mj)) in &per_cam_mj {
            if let Some(bat) = batteries.get(*cid) {
                let mean_mj = tot_mj / (*cnt as f64);
                sb += bat.cipa_baseline_shots;
                se += bat.shots_for_added_mj(mean_mj);
                nc += 1;
            }
        }
        if nc > 0 {
            (sb / (nc as f64), se / (nc as f64))
        } else {
            (0.0, 0.0)
        }
    };

    let mut sc = TrackingScorecard {
        trials: n,
        focusable_trials,
        id_ms_p50: quantile_sorted(&ids, 0.50),
        id_ms_p95: quantile_sorted(&ids, 0.95),
        unidentified_pct,
        imputed_id_ms_p50,
        settle_ms_p50: quantile_sorted(&settles, 0.50),
        settle_ms_p95: quantile_sorted(&settles, 0.95),
        unsettled_pct,
        imputed_settle_ms_p50,
        imputed_settle_ms_p95,
        held_pct: if eval_f > 0 {
            100.0 * (held_f as f64) / (eval_f as f64)
        } else {
            0.0
        },
        visible_held_pct: if vis_f > 0 {
            Some(100.0 * (vis_held_f as f64) / (vis_f as f64))
        } else {
            None
        },
        occluded_held_pct: if occ_f > 0 {
            Some(100.0 * (occ_held_f as f64) / (occ_f as f64))
        } else {
            None
        },
        sharp_pct: if eval_f > 0 {
            100.0 * (sharp_f as f64) / (eval_f as f64)
        } else {
            0.0
        },
        drops_per_100: 100.0 * f64::from(total_drops) / nf,
        swaps_per_100: 100.0 * f64::from(total_swaps) / nf,
        total_drops,
        total_swaps,
        relock_count,
        unresolved_loss_count,
        unresolved_loss_rate,
        relock_ms_p50: quantile_sorted(&relocks, 0.50),
        imputed_relock_ms_p50,
        relock_ms_p95: quantile_sorted(&relocks, 0.95),
        re_id_ms_p50: quantile_sorted(&re_ids, 0.50),
        re_settle_ms_p50: quantile_sorted(&re_settles, 0.50),
        rms_depth_err_cm: if rms_n > 0 {
            Some(rms_sum / (rms_n as f64))
        } else {
            None
        },
        stop_overshoot_um_p95: quantile_sorted(&stop_ov, 0.95),
        tap_drift_px_p95: quantile_sorted(&tap_drifts, 0.95),
        flat_false_lock_pct: if flat_n > 0 {
            Some(100.0 * (flat_fl as f64) / (flat_n as f64))
        } else {
            None
        },
        flat_honest_refusal_pct: if flat_unfoc_n > 0 {
            Some(100.0 * (flat_honest as f64) / (flat_unfoc_n as f64))
        } else {
            None
        },
        visible_hunt_pct: 100.0 * (hunts as f64) / nf,
        energy_mj_per_sec: if dur_sum > 0.0 {
            energy_sum / dur_sum
        } else {
            0.0
        },
        shots_per_charge,
        cipa_baseline_shots,
        max_preview_duty_pct: max_prev_duty,
        max_thermal_duty_pct: max_therm_duty,
        safety_violations: safety_v,
        slew_violations: slew_v,
        duty_violations: duty_v,
        thermal_violations: therm_v,
        composite_score: 0.0,
        composite_breakdown: CompositeBreakdown::default(),
    };
    let bd = compute_composite(&sc, weights);
    sc.composite_score = bd.composite_score;
    sc.composite_breakdown = bd;
    sc
}

/// Strictly monotone cap-clamped, miss-imputed quantile (`p` in `[0, 1]`): maps each
/// observed event `t` to `t.clamp(0.0, cap)` and appends `miss_count` censored failures at
/// `cap` before linear-interpolated quantile evaluation. Turning any succeeded event (even
/// one with `t > cap`) into a miss/unresolved drop shifts its coordinate from `min(t, cap)`
/// to `cap`, so every quantile is provably non-decreasing and latency utility is non-increasing.
pub fn quantile_imputed_capped(
    sorted_observed: &[f64],
    miss_count: usize,
    p: f64,
    cap: f64,
) -> Option<f64> {
    let total = sorted_observed.len().saturating_add(miss_count);
    if total == 0 {
        return None;
    }
    let at = |idx: usize| -> f64 { sorted_observed.get(idx).map_or(cap, |v| v.clamp(0.0, cap)) };
    if total == 1 {
        return Some(at(0));
    }
    let idx = p.clamp(0.0, 1.0) * ((total - 1) as f64);
    let lo = (idx.floor() as usize).min(total - 1);
    let hi = (idx.ceil() as usize).min(total - 1);
    let frac = idx - (lo as f64);
    Some(at(lo) + frac * (at(hi) - at(lo)))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmReportRow {
    pub arm: TrackingArmInfo,
    pub overall: TrackingScorecard,
    pub dynamic_suite: TrackingScorecard,
    pub tap_suite: TrackingScorecard,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraReportRow {
    pub arm_id: String,
    pub is_oracle: bool,
    pub camera_id: String,
    pub display_name: String,
    pub native_readout_hz: f64,
    pub phase_detect_present: bool,
    pub battery_pack: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stock_family: Option<StockAfFamily>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stock_provenance: Option<StockProvenance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stock_short_label: Option<String>,
    pub scorecard: TrackingScorecard,
}

/// Owned, serializable metadata snapshot of [`gr_af_core::stock_repro::StockAfDescriptor`]
/// for one evaluated camera.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StockReproDescriptorRow {
    pub camera_id: String,
    pub descriptor_profile_id: String,
    pub family: StockAfFamily,
    pub label: String,
    pub short_label: String,
    pub provenance: StockProvenance,
    pub has_eye_af: bool,
    pub has_subject_dnn: bool,
    pub uses_obstacle_mask: bool,
    pub uses_axial_ibis: bool,
}

/// Per-camera head-to-head delta row comparing `whole_system` against faithful
/// `stock_repro` (and `oracle_ceiling` when present).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StockReproDeltaRow {
    pub camera_id: String,
    pub family: StockAfFamily,
    pub short_label: String,
    pub provenance: StockProvenance,
    pub stock_repro_composite: f64,
    pub whole_system_composite: f64,
    pub delta_composite: f64,
    pub oracle_composite: Option<f64>,
    pub stock_repro_sharp_pct: f64,
    pub whole_system_sharp_pct: f64,
    pub delta_sharp_pct: f64,
    pub stock_repro_settle_ms_p50: Option<f64>,
    pub whole_system_settle_ms_p50: Option<f64>,
    pub stock_repro_thermal_duty_pct: f64,
    pub stock_repro_safety_violations: u32,
    pub stock_repro_thermal_violations: u32,
    pub whole_beats_stock_repro: bool,
}

/// Compact `(arm, camera, scenario)` slice row powering the full 11x12
/// `stock_repro` vs `whole_system` vs `oracle_ceiling` head-to-head matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraScenarioRow {
    pub arm_id: String,
    pub camera_id: String,
    pub scenario: TrackingScenario,
    pub composite_score: f64,
    pub sharp_pct: f64,
    pub held_pct: f64,
    pub occluded_held_pct: Option<f64>,
    pub id_ms_p50: Option<f64>,
    pub settle_ms_p50: Option<f64>,
    pub settle_ms_p95: Option<f64>,
    pub imputed_settle_ms_p50: Option<f64>,
    pub relock_ms_p50: Option<f64>,
    pub drops_per_100: f64,
    pub swaps_per_100: f64,
    pub rms_depth_err_cm: Option<f64>,
    pub tap_drift_px_p95: Option<f64>,
    pub flat_false_lock_pct: Option<f64>,
    pub max_thermal_duty_pct: f64,
    pub safety_violations: u32,
    pub slew_violations: u32,
    pub thermal_violations: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScenarioReportRow {
    pub arm_id: String,
    pub is_oracle: bool,
    pub scenario: TrackingScenario,
    pub suite: TrackingSuite,
    pub scorecard: TrackingScorecard,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrossoverModeRow {
    pub arm_id: String,
    pub mode: CrossoverSelectMode,
    pub scorecard: TrackingScorecard,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TapModeRow {
    pub arm_id: String,
    pub shooting_mode: ShootingMode,
    pub scorecard: TrackingScorecard,
}

/// Ranked remaining headroom gap between `whole_system` and `oracle_ceiling`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeadroomOpportunity {
    pub rank: usize,
    pub scenario: TrackingScenario,
    pub stock_composite: f64,
    pub whole_system_composite: f64,
    pub oracle_composite: f64,
    pub composite_headroom: f64,
    pub sharp_gap_pct: f64,
    pub held_gap_pct: f64,
    pub occluded_held_gap_pct: Option<f64>,
    pub settle_p50_gap_ms: Option<f64>,
    pub dominant_limiter: String,
}

/// Complete, bit-exact reproducible JSON report emitted by `gr-sim tracking-bench`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackingBenchReport {
    pub schema_version: String,
    pub split: DatasetSplit,
    pub quick: bool,
    pub seed: u64,
    pub domain_randomization: bool,
    pub ambient_temp_c: f64,
    pub axial_shift: AxialShiftPolicy,
    #[serde(default)]
    pub verified_profiles: bool,
    #[serde(default)]
    pub fuji_afc_set: FujiAfcCustomSet,
    pub trials_per_scenario: usize,
    pub scene_source: String,
    pub split_lock_sha256: Option<String>,
    pub scene_ids_sha256: String,
    pub n_unique_physical_scenes: usize,
    pub loaded_file_count: usize,
    pub holdout_files_touched: usize,
    pub camera_ids: Vec<String>,
    pub scenario_slugs: Vec<String>,
    pub composite_weights: CompositeWeights,
    pub grmk_receipts: Vec<GrmkWeightReceipt>,
    #[serde(default)]
    pub stock_repro_descriptors: Vec<StockReproDescriptorRow>,
    pub arms: Vec<ArmReportRow>,
    pub per_camera: Vec<CameraReportRow>,
    pub per_scenario: Vec<ScenarioReportRow>,
    #[serde(default)]
    pub per_camera_scenario: Vec<CameraScenarioRow>,
    #[serde(default)]
    pub stock_repro_deltas: Vec<StockReproDeltaRow>,
    pub crossover_modes: Vec<CrossoverModeRow>,
    pub tap_modes: Vec<TapModeRow>,
    pub headroom_ranking: Vec<HeadroomOpportunity>,
}

impl TrackingBenchReport {
    /// Looks up the overall [`TrackingScorecard`] for `arm_id`.
    pub fn arm_scorecard(&self, arm_id: &str) -> Option<&TrackingScorecard> {
        self.arms
            .iter()
            .find(|a| a.arm.id == arm_id)
            .map(|a| &a.overall)
    }

    /// Looks up the per-camera [`TrackingScorecard`] for `(arm_id, camera_id)`.
    pub fn camera_scorecard(&self, arm_id: &str, camera_id: &str) -> Option<&TrackingScorecard> {
        self.per_camera
            .iter()
            .find(|r| r.arm_id == arm_id && r.camera_id == camera_id)
            .map(|r| &r.scorecard)
    }

    /// Looks up the per-scenario [`TrackingScorecard`] for `(arm_id, scenario)`.
    pub fn scenario_scorecard(
        &self,
        arm_id: &str,
        scenario: TrackingScenario,
    ) -> Option<&TrackingScorecard> {
        self.per_scenario
            .iter()
            .find(|r| r.arm_id == arm_id && r.scenario == scenario)
            .map(|r| &r.scorecard)
    }

    /// Looks up the compact `(arm_id, camera_id, scenario)` matrix row.
    pub fn camera_scenario_row(
        &self,
        arm_id: &str,
        camera_id: &str,
        scenario: TrackingScenario,
    ) -> Option<&CameraScenarioRow> {
        self.per_camera_scenario
            .iter()
            .find(|r| r.arm_id == arm_id && r.camera_id == camera_id && r.scenario == scenario)
    }
}

pub(super) fn build_tracking_report(
    config: &TrackingBenchConfig,
    bank: &TrackingSceneBank,
    arm_infos: &[TrackingArmInfo],
    all_scores: &[EpisodeScore],
) -> TrackingBenchReport {
    let weights = CompositeWeights::CANONICAL;
    let mut batteries = BTreeMap::new();
    for cam in &config.cameras {
        batteries.insert(cam.id.as_str().to_owned(), battery_spec_for_camera(cam));
    }

    let mut arms = Vec::with_capacity(arm_infos.len());
    let mut per_camera = Vec::new();
    let mut per_scenario = Vec::new();
    let mut per_camera_scenario =
        Vec::with_capacity(arm_infos.len() * config.cameras.len() * config.scenarios.len());
    let mut crossover_modes = Vec::new();
    let mut tap_modes = Vec::new();
    let stock_repro_descriptors: Vec<StockReproDescriptorRow> = config
        .cameras
        .iter()
        .map(|cam| {
            let (family, desc) = stock_descriptor_for_profile(cam, config.verified_profiles);
            StockReproDescriptorRow {
                camera_id: cam.id.as_str().to_owned(),
                descriptor_profile_id: desc.profile_id.to_owned(),
                family,
                label: desc.label.to_owned(),
                short_label: desc.short_label.to_owned(),
                provenance: desc.provenance,
                has_eye_af: desc.has_eye_af,
                has_subject_dnn: desc.has_subject_dnn,
                uses_obstacle_mask: desc.uses_obstacle_mask,
                uses_axial_ibis: desc.uses_axial_ibis,
            }
        })
        .collect();

    for info in arm_infos {
        let arm_eps: Vec<&EpisodeScore> = all_scores
            .iter()
            .filter(|e| e.meta.arm_id == info.id)
            .collect();
        let overall = summarize_episodes(&arm_eps, &batteries, &weights);
        let dyn_eps: Vec<&EpisodeScore> = arm_eps
            .iter()
            .copied()
            .filter(|e| e.meta.scenario.suite() == TrackingSuite::DynamicTracking)
            .collect();
        let tap_eps: Vec<&EpisodeScore> = arm_eps
            .iter()
            .copied()
            .filter(|e| e.meta.scenario.suite() == TrackingSuite::TapAnywhere)
            .collect();
        let dynamic_suite = summarize_episodes(&dyn_eps, &batteries, &weights);
        let tap_suite = summarize_episodes(&tap_eps, &batteries, &weights);

        for cam in &config.cameras {
            let cid = cam.id.as_str();
            let slice: Vec<&EpisodeScore> = arm_eps
                .iter()
                .copied()
                .filter(|e| e.meta.camera_id == cid)
                .collect();
            let bat = batteries.get(cid);
            let (stock_family, stock_provenance, stock_short_label) = if info.id == ARM_STOCK_REPRO
            {
                let (fam, desc) = stock_descriptor_for_profile(cam, config.verified_profiles);
                (
                    Some(fam),
                    Some(desc.provenance),
                    Some(desc.short_label.to_owned()),
                )
            } else {
                (None, None, None)
            };
            per_camera.push(CameraReportRow {
                arm_id: info.id.clone(),
                is_oracle: info.is_oracle,
                camera_id: cid.to_owned(),
                display_name: cam.display_name.as_str().to_owned(),
                native_readout_hz: native_af_readout_hz(cam),
                phase_detect_present: cam.phase_detect().is_present(),
                battery_pack: bat.map_or_else(String::new, |b| b.pack_name.clone()),
                stock_family,
                stock_provenance,
                stock_short_label,
                scorecard: summarize_episodes(&slice, &batteries, &weights),
            });
            for &scen in &config.scenarios {
                let cs_slice: Vec<&EpisodeScore> = slice
                    .iter()
                    .copied()
                    .filter(|e| e.meta.scenario == scen)
                    .collect();
                let cs = summarize_episodes(&cs_slice, &batteries, &weights);
                per_camera_scenario.push(CameraScenarioRow {
                    arm_id: info.id.clone(),
                    camera_id: cid.to_owned(),
                    scenario: scen,
                    composite_score: cs.composite_score,
                    sharp_pct: cs.sharp_pct,
                    held_pct: cs.held_pct,
                    occluded_held_pct: cs.occluded_held_pct,
                    id_ms_p50: cs.id_ms_p50,
                    settle_ms_p50: cs.settle_ms_p50,
                    settle_ms_p95: cs.settle_ms_p95,
                    imputed_settle_ms_p50: cs.imputed_settle_ms_p50,
                    relock_ms_p50: cs.relock_ms_p50,
                    drops_per_100: cs.drops_per_100,
                    swaps_per_100: cs.swaps_per_100,
                    rms_depth_err_cm: cs.rms_depth_err_cm,
                    tap_drift_px_p95: cs.tap_drift_px_p95,
                    flat_false_lock_pct: cs.flat_false_lock_pct,
                    max_thermal_duty_pct: cs.max_thermal_duty_pct,
                    safety_violations: cs.safety_violations,
                    slew_violations: cs.slew_violations,
                    thermal_violations: cs.thermal_violations,
                });
            }
        }

        for &scen in &config.scenarios {
            let slice: Vec<&EpisodeScore> = arm_eps
                .iter()
                .copied()
                .filter(|e| e.meta.scenario == scen)
                .collect();
            per_scenario.push(ScenarioReportRow {
                arm_id: info.id.clone(),
                is_oracle: info.is_oracle,
                scenario: scen,
                suite: scen.suite(),
                scorecard: summarize_episodes(&slice, &batteries, &weights),
            });
        }

        for mode in CrossoverSelectMode::ALL {
            let slice: Vec<&EpisodeScore> = arm_eps
                .iter()
                .copied()
                .filter(|e| e.meta.crossover_mode == Some(mode))
                .collect();
            if !slice.is_empty() {
                crossover_modes.push(CrossoverModeRow {
                    arm_id: info.id.clone(),
                    mode,
                    scorecard: summarize_episodes(&slice, &batteries, &weights),
                });
            }
        }

        for mode in TAP_SHOOTING_MODES {
            let slice: Vec<&EpisodeScore> = arm_eps
                .iter()
                .copied()
                .filter(|e| {
                    e.meta.scenario.suite() == TrackingSuite::TapAnywhere
                        && e.meta.shooting_mode == mode
                })
                .collect();
            if !slice.is_empty() {
                tap_modes.push(TapModeRow {
                    arm_id: info.id.clone(),
                    shooting_mode: mode,
                    scorecard: summarize_episodes(&slice, &batteries, &weights),
                });
            }
        }

        arms.push(ArmReportRow {
            arm: info.clone(),
            overall,
            dynamic_suite,
            tap_suite,
        });
    }

    // Rank scenario headroom from `whole_system` to causal `oracle_ceiling`.
    let mut headroom_ranking = Vec::new();
    for &scen in &config.scenarios {
        let ws = per_scenario
            .iter()
            .find(|r| r.arm_id == ARM_WHOLE_SYSTEM && r.scenario == scen);
        let orc = per_scenario
            .iter()
            .find(|r| r.arm_id == ARM_ORACLE_CEILING && r.scenario == scen);
        let stk = per_scenario
            .iter()
            .find(|r| r.arm_id == ARM_STOCK_BASELINE && r.scenario == scen);
        if let (Some(w), Some(o)) = (ws, orc) {
            let ws_sc = &w.scorecard;
            let or_sc = &o.scorecard;
            let gap = (or_sc.composite_score - ws_sc.composite_score).max(0.0);
            let occ_gap = match (or_sc.occluded_held_pct, ws_sc.occluded_held_pct) {
                (Some(a), Some(b)) => Some((a - b).max(0.0)),
                _ => None,
            };
            let set_gap = match (ws_sc.settle_ms_p50, or_sc.settle_ms_p50) {
                (Some(wm), Some(om)) => Some((wm - om).max(0.0)),
                _ => None,
            };
            let dominant_limiter = diagnose_limiter(ws_sc, or_sc);
            headroom_ranking.push(HeadroomOpportunity {
                rank: 0,
                scenario: scen,
                stock_composite: stk.map_or(0.0, |s| s.scorecard.composite_score),
                whole_system_composite: ws_sc.composite_score,
                oracle_composite: or_sc.composite_score,
                composite_headroom: gap,
                sharp_gap_pct: (or_sc.sharp_pct - ws_sc.sharp_pct).max(0.0),
                held_gap_pct: (or_sc.held_pct - ws_sc.held_pct).max(0.0),
                occluded_held_gap_pct: occ_gap,
                settle_p50_gap_ms: set_gap,
                dominant_limiter,
            });
        }
    }
    headroom_ranking.sort_by(|a, b| {
        b.composite_headroom
            .total_cmp(&a.composite_headroom)
            .then_with(|| a.scenario.slug().cmp(b.scenario.slug()))
    });
    for (idx, item) in headroom_ranking.iter_mut().enumerate() {
        item.rank = idx + 1;
    }

    let mut grmk_receipts: Vec<GrmkWeightReceipt> = config
        .grmk_weights
        .iter()
        .map(|w| w.receipt.clone())
        .collect();
    grmk_receipts.sort_by_key(|r| r.tier);

    let mut stock_repro_deltas = Vec::with_capacity(stock_repro_descriptors.len());
    for drow in &stock_repro_descriptors {
        let sr = per_camera
            .iter()
            .find(|r| r.arm_id == ARM_STOCK_REPRO && r.camera_id == drow.camera_id);
        let ws = per_camera
            .iter()
            .find(|r| r.arm_id == ARM_WHOLE_SYSTEM && r.camera_id == drow.camera_id);
        let orc = per_camera
            .iter()
            .find(|r| r.arm_id == ARM_ORACLE_CEILING && r.camera_id == drow.camera_id);
        if let (Some(sr), Some(ws)) = (sr, ws) {
            let delta_composite = ws.scorecard.composite_score - sr.scorecard.composite_score;
            stock_repro_deltas.push(StockReproDeltaRow {
                camera_id: drow.camera_id.clone(),
                family: drow.family,
                short_label: drow.short_label.clone(),
                provenance: drow.provenance,
                stock_repro_composite: sr.scorecard.composite_score,
                whole_system_composite: ws.scorecard.composite_score,
                delta_composite,
                oracle_composite: orc.map(|o| o.scorecard.composite_score),
                stock_repro_sharp_pct: sr.scorecard.sharp_pct,
                whole_system_sharp_pct: ws.scorecard.sharp_pct,
                delta_sharp_pct: ws.scorecard.sharp_pct - sr.scorecard.sharp_pct,
                stock_repro_settle_ms_p50: sr.scorecard.settle_ms_p50,
                whole_system_settle_ms_p50: ws.scorecard.settle_ms_p50,
                stock_repro_thermal_duty_pct: sr.scorecard.max_thermal_duty_pct,
                stock_repro_safety_violations: sr.scorecard.safety_violations,
                stock_repro_thermal_violations: sr.scorecard.thermal_violations,
                whole_beats_stock_repro: delta_composite > 0.0,
            });
        }
    }

    TrackingBenchReport {
        schema_version: TRACKING_BENCH_SCHEMA_VERSION.to_owned(),
        split: config.split,
        quick: config.quick,
        seed: config.seed,
        domain_randomization: config.domain_randomization,
        ambient_temp_c: config.ambient_temp_c,
        axial_shift: config.axial_shift,
        verified_profiles: config.verified_profiles,
        fuji_afc_set: config.fuji_afc_set,
        trials_per_scenario: config.trials_per_scenario,
        scene_source: bank.source_mode.clone(),
        split_lock_sha256: bank.split_lock_sha256.clone(),
        scene_ids_sha256: bank.scene_ids_sha256.clone(),
        n_unique_physical_scenes: bank.n_unique_physical_scenes,
        loaded_file_count: bank.loaded_file_count,
        holdout_files_touched: bank.holdout_files_touched,
        camera_ids: config
            .cameras
            .iter()
            .map(|c| c.id.as_str().to_owned())
            .collect(),
        scenario_slugs: config
            .scenarios
            .iter()
            .map(|s| s.slug().to_owned())
            .collect(),
        composite_weights: weights,
        grmk_receipts,
        stock_repro_descriptors,
        arms,
        per_camera,
        per_scenario,
        per_camera_scenario,
        stock_repro_deltas,
        crossover_modes,
        tap_modes,
        headroom_ranking,
    }
}

fn diagnose_limiter(ws: &TrackingScorecard, orc: &TrackingScorecard) -> String {
    let held_gap = (orc.held_pct - ws.held_pct).max(0.0);
    let sharp_only_gap = ((orc.sharp_pct - ws.sharp_pct) - held_gap).max(0.0);
    let occ_gap = match (orc.occluded_held_pct, ws.occluded_held_pct) {
        (Some(a), Some(b)) => (a - b).max(0.0),
        _ => 0.0,
    };
    if ws.swaps_per_100 >= 25.0 || occ_gap >= 15.0 {
        "Stage-2 occlusion coast & crossover identity/depth separation (af/vision::tracker + af/core::servo)".to_owned()
    } else if held_gap >= sharp_only_gap && held_gap >= 8.0 {
        "Stage-2 2D motion/re-ID acquisition & whip-pan recovery cadence (af/vision::tracker)"
            .to_owned()
    } else if ws.unsettled_pct >= 12.0 {
        "Stage-3/4 phase-blind contrast/DfD & single-move snap convergence (af/core::whole_system)"
            .to_owned()
    } else if ws.stop_overshoot_um_p95.unwrap_or(0.0) >= 60.0 || sharp_only_gap >= 8.0 {
        "Stage-4 radial velocity/deceleration servo & contrast-only pursuit bandwidth (af/core::servo)".to_owned()
    } else if ws.flat_false_lock_pct.unwrap_or(0.0) > 1.0 {
        "Stage-3/4 multi-peak stripe & 1D-edge lock-permission gate (af/core::fusion + bayes)"
            .to_owned()
    } else {
        "Stage-3/4 initial settle latency & backlash-aware damping (af/core::fusion + servo)"
            .to_owned()
    }
}

/// Saves a deterministic pretty-printed JSON report to `path`.
pub fn save_report_json(
    report: &TrackingBenchReport,
    path: &Path,
) -> Result<(), TrackingBenchError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|source| TrackingBenchError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
    }
    let body = serde_json::to_string_pretty(report).map_err(|source| TrackingBenchError::Json {
        path: path.display().to_string(),
        source,
    })?;
    fs::write(path, format!("{body}\n")).map_err(|source| TrackingBenchError::Io {
        path: path.display().to_string(),
        source,
    })
}

/// Loads a saved [`TrackingBenchReport`] from `path`.
pub fn load_report_json(path: &Path) -> Result<TrackingBenchReport, TrackingBenchError> {
    let raw = fs::read_to_string(path).map_err(|source| TrackingBenchError::Io {
        path: path.display().to_string(),
        source,
    })?;
    serde_json::from_str(&raw).map_err(|source| TrackingBenchError::Json {
        path: path.display().to_string(),
        source,
    })
}

fn fmt_opt(v: Option<f64>, width: usize, prec: usize) -> String {
    match v {
        Some(x) => format!("{x:>width$.prec$}"),
        None => format!("{:>width$}", "-"),
    }
}

/// Renders a compact terminal scoreboard for a completed benchmark run.
pub fn format_tracking_summary_table(rep: &TrackingBenchReport) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "=== gr-sim tracking-bench | split={}{} | source={} | profiles={} | fuji={:?} | cams={} | scens={} | holdout_touched={} ===",
        rep.split.manifest_token(),
        if rep.quick { " (quick)" } else { "" },
        rep.scene_source,
        if rep.verified_profiles { "verified" } else { "standard" },
        rep.fuji_afc_set,
        rep.camera_ids.len(),
        rep.scenario_slugs.len(),
        rep.holdout_files_touched
    );
    let _ = writeln!(
        s,
        "{:<24} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>7} {:>7} {:>6} {:>6} {:>6} {:>6} {:>6} {:>4}",
        "Arm",
        "Comp",
        "Sharp%",
        "Held%",
        "OccH%",
        "ID50",
        "Set50",
        "Set95",
        "Relk50",
        "Drop",
        "Swap",
        "Drift",
        "FlatFL",
        "Shots",
        "Viol"
    );
    let _ = writeln!(s, "{}", "-".repeat(126));
    for a in &rep.arms {
        let sc = &a.overall;
        let _ = writeln!(
            s,
            "{:<24} {:>6.2} {:>6.1} {:>6.1} {:>6} {:>6} {:>7} {:>7} {:>7} {:>6.1} {:>6.1} {:>6} {:>6} {:>6.1} {:>4}",
            a.arm.id,
            sc.composite_score,
            sc.sharp_pct,
            sc.held_pct,
            fmt_opt(sc.occluded_held_pct, 6, 1),
            fmt_opt(sc.id_ms_p50, 6, 1),
            fmt_opt(sc.settle_ms_p50, 7, 1),
            fmt_opt(sc.settle_ms_p95, 7, 1),
            fmt_opt(sc.relock_ms_p50, 7, 1),
            sc.drops_per_100,
            sc.swaps_per_100,
            fmt_opt(sc.tap_drift_px_p95, 6, 1),
            fmt_opt(sc.flat_false_lock_pct, 6, 1),
            sc.shots_per_charge,
            sc.safety_violations
        );
    }

    let _ = writeln!(
        s,
        "\nPer-Camera (stock_baseline -> whole_system -> oracle_ceiling):"
    );
    let _ = writeln!(
        s,
        "  {:<26} {:>5} {:>7} {:>7} {:>7} {:>6} {:>6} {:>6} {:>7} {:>7} {:>6} {:>6}",
        "Camera",
        "Hz",
        "Stock",
        "Whole",
        "Oracle",
        "Sharp%",
        "Held%",
        "ID50",
        "Set50",
        "Relk50",
        "mJ/s",
        "Shots"
    );
    for cid in &rep.camera_ids {
        let ws = rep
            .per_camera
            .iter()
            .find(|r| r.arm_id == ARM_WHOLE_SYSTEM && &r.camera_id == cid);
        let stk = rep.camera_scorecard(ARM_STOCK_BASELINE, cid);
        let orc = rep.camera_scorecard(ARM_ORACLE_CEILING, cid);
        if let Some(w) = ws {
            let sc = &w.scorecard;
            let _ = writeln!(
                s,
                "  {:<26} {:>5.0} {:>7} {:>7.2} {:>7} {:>6.1} {:>6.1} {:>6} {:>7} {:>7} {:>6.1} {:>6.1}",
                cid,
                w.native_readout_hz,
                fmt_opt(stk.map(|x| x.composite_score), 7, 2),
                sc.composite_score,
                fmt_opt(orc.map(|x| x.composite_score), 7, 2),
                sc.sharp_pct,
                sc.held_pct,
                fmt_opt(sc.id_ms_p50, 6, 1),
                fmt_opt(sc.settle_ms_p50, 7, 1),
                fmt_opt(sc.relock_ms_p50, 7, 1),
                sc.energy_mj_per_sec,
                sc.shots_per_charge
            );
        }
    }

    if !rep.stock_repro_deltas.is_empty() {
        let wins = rep
            .stock_repro_deltas
            .iter()
            .filter(|d| d.whole_beats_stock_repro)
            .count();
        let _ = writeln!(
            s,
            "\nPer-Camera Faithful Stock (stock_repro vs whole_system vs oracle_ceiling | whole wins {wins}/{}):",
            rep.stock_repro_deltas.len()
        );
        let _ = writeln!(
            s,
            "  {:<26} {:<20} {:>7} {:>7} {:>7} {:>7} {:>6} {:>6} {:>7} {:>7} {:>6} {:>4}",
            "Camera",
            "Provenance",
            "Repro",
            "Whole",
            "Delta",
            "Oracle",
            "RShp%",
            "WShp%",
            "RSet50",
            "WSet50",
            "RThm%",
            "RVio"
        );
        for d in &rep.stock_repro_deltas {
            let _ = writeln!(
                s,
                "  {:<26} {:<20} {:>7.2} {:>7.2} {:>+7.2} {:>7} {:>6.1} {:>6.1} {:>7} {:>7} {:>6.1} {:>4}",
                d.camera_id,
                stock_provenance_slug(d.provenance),
                d.stock_repro_composite,
                d.whole_system_composite,
                d.delta_composite,
                fmt_opt(d.oracle_composite, 7, 2),
                d.stock_repro_sharp_pct,
                d.whole_system_sharp_pct,
                fmt_opt(d.stock_repro_settle_ms_p50, 7, 1),
                fmt_opt(d.whole_system_settle_ms_p50, 7, 1),
                d.stock_repro_thermal_duty_pct,
                d.stock_repro_safety_violations
            );
        }
    }

    let _ = writeln!(
        s,
        "\nPer-Scenario (stock_baseline / stock_repro -> whole_system -> oracle_ceiling):"
    );
    let _ = writeln!(
        s,
        "  {:<36} {:>7} {:>7} {:>7} {:>7} {:>6} {:>6} {:>6} {:>7} {:>7} {:>6} {:>6}",
        "Scenario",
        "Stock",
        "Repro",
        "Whole",
        "Oracle",
        "Sharp%",
        "Held%",
        "OccH%",
        "Set50",
        "Relk50",
        "Swap",
        "Unres%"
    );
    for row in rep
        .per_scenario
        .iter()
        .filter(|r| r.arm_id == ARM_WHOLE_SYSTEM)
    {
        let sc = &row.scorecard;
        let stk = rep.scenario_scorecard(ARM_STOCK_BASELINE, row.scenario);
        let sr = rep.scenario_scorecard(ARM_STOCK_REPRO, row.scenario);
        let orc = rep.scenario_scorecard(ARM_ORACLE_CEILING, row.scenario);
        let _ = writeln!(
            s,
            "  {:<36} {:>7} {:>7} {:>7.2} {:>7} {:>6.1} {:>6.1} {:>6} {:>7} {:>7} {:>6.1} {:>6.1}",
            row.scenario.slug(),
            fmt_opt(stk.map(|x| x.composite_score), 7, 2),
            fmt_opt(sr.map(|x| x.composite_score), 7, 2),
            sc.composite_score,
            fmt_opt(orc.map(|x| x.composite_score), 7, 2),
            sc.sharp_pct,
            sc.held_pct,
            fmt_opt(sc.occluded_held_pct, 6, 1),
            fmt_opt(sc.settle_ms_p50, 7, 1),
            fmt_opt(sc.relock_ms_p50, 7, 1),
            sc.swaps_per_100,
            sc.unresolved_loss_rate
        );
    }

    if !rep.headroom_ranking.is_empty() {
        let _ = writeln!(
            s,
            "\nTop Headroom Opportunities (whole_system -> oracle_ceiling):"
        );
        for h in rep.headroom_ranking.iter().take(5) {
            let _ = writeln!(
                s,
                "  {}. {:<35} headroom={:+.2} pts (whole {:.2} vs oracle {:.2}; sharp gap {:.1} pp, held gap {:.1} pp) — {}",
                h.rank,
                h.scenario.slug(),
                h.composite_headroom,
                h.whole_system_composite,
                h.oracle_composite,
                h.sharp_gap_pct,
                h.held_gap_pct,
                h.dominant_limiter
            );
        }
    }
    s
}

/// Renders a full Markdown baseline and headroom report.
pub fn format_tracking_markdown(rep: &TrackingBenchReport) -> String {
    let mut md = String::new();
    let _ = writeln!(
        md,
        "# Autofocus Tracking & Tap-Anywhere Benchmark (`split = {}`)\n",
        rep.split.manifest_token()
    );
    let _ = writeln!(
        md,
        "- **Schema:** `{}` | **Seed:** `{}` | **Source:** `{}` | **Unique physical scenes:** `{}` | **Loaded files:** `{}` | **Holdout files touched:** `{}`",
        rep.schema_version,
        rep.seed,
        rep.scene_source,
        rep.n_unique_physical_scenes,
        rep.loaded_file_count,
        rep.holdout_files_touched
    );
    let (n_dyn, n_tap) = rep
        .scenario_slugs
        .iter()
        .fold(
            (0usize, 0usize),
            |(d, t), slug| match TrackingScenario::from_slug(slug).map(TrackingScenario::suite) {
                Some(TrackingSuite::DynamicTracking) => (d + 1, t),
                Some(TrackingSuite::TapAnywhere) => (d, t + 1),
                None => (d, t),
            },
        );
    let _ = writeln!(
        md,
        "- **Cameras:** `{}` | **Scenarios:** `{}` ({} dynamic tracking + {} arbitrary tap-anywhere) | **Profiles:** `{}` | **Fuji AF-C set:** `{:?}` | **Domain randomization:** `{}` | **Axial shift:** `{:?}`\n",
        rep.camera_ids.len(),
        rep.scenario_slugs.len(),
        n_dyn,
        n_tap,
        if rep.verified_profiles { "verified" } else { "standard" },
        rep.fuji_afc_set,
        rep.domain_randomization,
        rep.axial_shift
    );

    let _ = writeln!(md, "## Overall Arm Scorecard\n");
    let _ = writeln!(
        md,
        "| Arm | Oracle | Composite | Sharp % | Held % | Vis Held % | Occ Held % | ID p50/p95 (ms) | Settle p50/p95 (ms) | Relock p50/p95 (ms) | Re-ID / Re-settle p50 | Drops/100 | Swaps/100 | Unres % | RMS cm | Stop Ov p95 (µm) | Tap Drift p95 (px) | Flat FL % | mJ/s | Shots | Safety |"
    );
    let _ = writeln!(
        md,
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    );
    for a in &rep.arms {
        let sc = &a.overall;
        let _ = writeln!(
            md,
            "| `{}` | {} | {:.2} | {:.1} | {:.1} | {} | {} | {} / {} | {} / {} | {} / {} | {} / {} | {:.1} | {:.1} | {:.1} | {} | {} | {} | {} | {:.1} | {:.1} | {} |",
            a.arm.id,
            if a.arm.is_oracle { "yes" } else { "no" },
            sc.composite_score,
            sc.sharp_pct,
            sc.held_pct,
            fmt_opt(sc.visible_held_pct, 1, 1),
            fmt_opt(sc.occluded_held_pct, 1, 1),
            fmt_opt(sc.id_ms_p50, 1, 1),
            fmt_opt(sc.id_ms_p95, 1, 1),
            fmt_opt(sc.settle_ms_p50, 1, 1),
            fmt_opt(sc.settle_ms_p95, 1, 1),
            fmt_opt(sc.relock_ms_p50, 1, 1),
            fmt_opt(sc.relock_ms_p95, 1, 1),
            fmt_opt(sc.re_id_ms_p50, 1, 1),
            fmt_opt(sc.re_settle_ms_p50, 1, 1),
            sc.drops_per_100,
            sc.swaps_per_100,
            sc.unresolved_loss_rate,
            fmt_opt(sc.rms_depth_err_cm, 1, 1),
            fmt_opt(sc.stop_overshoot_um_p95, 1, 1),
            fmt_opt(sc.tap_drift_px_p95, 1, 1),
            fmt_opt(sc.flat_false_lock_pct, 1, 1),
            sc.energy_mj_per_sec,
            sc.shots_per_charge,
            sc.safety_violations
        );
    }

    let _ = writeln!(
        md,
        "\n## Per-Camera Results (`whole_system` vs `stock_baseline` & `oracle_ceiling`)\n"
    );
    let _ = writeln!(
        md,
        "| Camera | Hz | Phase | Stock | Whole-System | Gain | Oracle | Headroom | Sharp % | Held % | Occ Held % | ID p50 (ms) | Settle p50/p95 (ms) | Relock p50 (ms) | Swaps/100 | mJ/s | Shots | Safety |"
    );
    let _ = writeln!(
        md,
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    );
    for cid in &rep.camera_ids {
        if let Some(w) = rep
            .per_camera
            .iter()
            .find(|r| r.arm_id == ARM_WHOLE_SYSTEM && &r.camera_id == cid)
        {
            let sc = &w.scorecard;
            let stk = rep
                .camera_scorecard(ARM_STOCK_BASELINE, cid)
                .map_or(0.0, |x| x.composite_score);
            let orc = rep
                .camera_scorecard(ARM_ORACLE_CEILING, cid)
                .map(|x| x.composite_score);
            let _ = writeln!(
                md,
                "| `{}` | {:.0} | {} | {:.2} | {:.2} | {:+.2} | {} | {} | {:.1} | {:.1} | {} | {} | {} / {} | {} | {:.1} | {:.1} | {:.1} | {} |",
                cid,
                w.native_readout_hz,
                if w.phase_detect_present { "yes" } else { "no" },
                stk,
                sc.composite_score,
                sc.composite_score - stk,
                fmt_opt(orc, 1, 2),
                fmt_opt(orc.map(|o| (o - sc.composite_score).max(0.0)), 1, 2),
                sc.sharp_pct,
                sc.held_pct,
                fmt_opt(sc.occluded_held_pct, 1, 1),
                fmt_opt(sc.id_ms_p50, 1, 1),
                fmt_opt(sc.settle_ms_p50, 1, 1),
                fmt_opt(sc.settle_ms_p95, 1, 1),
                fmt_opt(sc.relock_ms_p50, 1, 1),
                sc.swaps_per_100,
                sc.energy_mj_per_sec,
                sc.shots_per_charge,
                sc.safety_violations
            );
        }
    }

    if !rep.stock_repro_deltas.is_empty() {
        let _ = writeln!(
            md,
            "\n## Per-Camera Faithful Stock (`stock_repro` vs `whole_system` & `oracle_ceiling`)\n"
        );
        let _ = writeln!(
            md,
            "| Camera | Stock Model | Provenance | `stock_repro` | `whole_system` | Delta | Oracle | Repro Sharp % | Whole Sharp % | Repro Settle p50 | Whole Settle p50 | Repro Therm % | Repro Viol (Therm) |"
        );
        let _ = writeln!(
            md,
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        );
        for d in &rep.stock_repro_deltas {
            let _ = writeln!(
                md,
                "| `{}` | {} | `{}` | {:.2} | {:.2} | {:+.2} | {} | {:.1} | {:.1} | {} | {} | {:.1} | {} ({}) |",
                d.camera_id,
                d.short_label,
                stock_provenance_slug(d.provenance),
                d.stock_repro_composite,
                d.whole_system_composite,
                d.delta_composite,
                fmt_opt(d.oracle_composite, 1, 2),
                d.stock_repro_sharp_pct,
                d.whole_system_sharp_pct,
                fmt_opt(d.stock_repro_settle_ms_p50, 1, 1),
                fmt_opt(d.whole_system_settle_ms_p50, 1, 1),
                d.stock_repro_thermal_duty_pct,
                d.stock_repro_safety_violations,
                d.stock_repro_thermal_violations
            );
        }
    }

    let _ = writeln!(
        md,
        "\n## Per-Scenario Results (`whole_system` vs `stock_baseline` & `oracle_ceiling`)\n"
    );
    let _ = writeln!(
        md,
        "| Scenario | Suite | Stock | Whole-System | Gain | Oracle | Headroom | Sharp % | Held % | Occ Held % | ID p50 | Settle p50 | Relock p50 | Drops/100 | Swaps/100 | Unres % | RMS cm | Stop Ov p95 | Drift p95 | Flat FL % |"
    );
    let _ = writeln!(
        md,
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    );
    for row in rep
        .per_scenario
        .iter()
        .filter(|r| r.arm_id == ARM_WHOLE_SYSTEM)
    {
        let sc = &row.scorecard;
        let stk = rep
            .scenario_scorecard(ARM_STOCK_BASELINE, row.scenario)
            .map_or(0.0, |x| x.composite_score);
        let orc = rep
            .scenario_scorecard(ARM_ORACLE_CEILING, row.scenario)
            .map(|x| x.composite_score);
        let _ = writeln!(
            md,
            "| `{}` | {} | {:.2} | {:.2} | {:+.2} | {} | {} | {:.1} | {:.1} | {} | {} | {} | {} | {:.1} | {:.1} | {:.1} | {} | {} | {} | {} |",
            row.scenario.slug(),
            row.suite.slug(),
            stk,
            sc.composite_score,
            sc.composite_score - stk,
            fmt_opt(orc, 1, 2),
            fmt_opt(orc.map(|o| (o - sc.composite_score).max(0.0)), 1, 2),
            sc.sharp_pct,
            sc.held_pct,
            fmt_opt(sc.occluded_held_pct, 1, 1),
            fmt_opt(sc.id_ms_p50, 1, 1),
            fmt_opt(sc.settle_ms_p50, 1, 1),
            fmt_opt(sc.relock_ms_p50, 1, 1),
            sc.drops_per_100,
            sc.swaps_per_100,
            sc.unresolved_loss_rate,
            fmt_opt(sc.rms_depth_err_cm, 1, 1),
            fmt_opt(sc.stop_overshoot_um_p95, 1, 1),
            fmt_opt(sc.tap_drift_px_p95, 1, 1),
            fmt_opt(sc.flat_false_lock_pct, 1, 1),
        );
    }

    if !rep.crossover_modes.is_empty() {
        let _ = writeln!(md, "\n## `pillar_and_crowd_crossover` Sub-Modes (`auto`, `tap_person_1`, `tap_person_2`)\n");
        let _ = writeln!(
            md,
            "| Arm | Sub-Mode | Composite | Sharp % | Held % | Vis Held % | Occ Held % | Drops/100 | Swaps/100 | Relock p50 (ms) | Unres % |"
        );
        let _ = writeln!(md, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
        for r in &rep.crossover_modes {
            let sc = &r.scorecard;
            let _ = writeln!(
                md,
                "| `{}` | `{}` | {:.2} | {:.1} | {:.1} | {} | {} | {:.1} | {:.1} | {} | {:.1} |",
                r.arm_id,
                r.mode.slug(),
                sc.composite_score,
                sc.sharp_pct,
                sc.held_pct,
                fmt_opt(sc.visible_held_pct, 1, 1),
                fmt_opt(sc.occluded_held_pct, 1, 1),
                sc.drops_per_100,
                sc.swaps_per_100,
                fmt_opt(sc.relock_ms_p50, 1, 1),
                sc.unresolved_loss_rate
            );
        }
    }

    if !rep.tap_modes.is_empty() {
        let _ = writeln!(
            md,
            "\n## Tap-Anywhere by Shooting Mode (`AF-S`, `AF-C`, `Full-Press Snap`)\n"
        );
        let _ = writeln!(
            md,
            "| Arm | Mode | Composite | Sharp % | Held % | ID p50 (ms) | Settle p50 (ms) | Tap Drift p95 (px) | Flat FL % | Flat Refusal % |"
        );
        let _ = writeln!(md, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|");
        for r in &rep.tap_modes {
            let sc = &r.scorecard;
            let _ = writeln!(
                md,
                "| `{}` | `{}` | {:.2} | {:.1} | {:.1} | {} | {} | {} | {} | {} |",
                r.arm_id,
                r.shooting_mode.slug(),
                sc.composite_score,
                sc.sharp_pct,
                sc.held_pct,
                fmt_opt(sc.id_ms_p50, 1, 1),
                fmt_opt(sc.settle_ms_p50, 1, 1),
                fmt_opt(sc.tap_drift_px_p95, 1, 1),
                fmt_opt(sc.flat_false_lock_pct, 1, 1),
                fmt_opt(sc.flat_honest_refusal_pct, 1, 1),
            );
        }
    }

    if !rep.headroom_ranking.is_empty() {
        let _ = writeln!(
            md,
            "\n## Ranked Hillclimb Headroom (`whole_system` to `oracle_ceiling`)\n"
        );
        for h in rep.headroom_ranking.iter().take(5) {
            let _ = writeln!(
                md,
                "{}. **`{}`** — `+{:.2}` composite pts headroom (`{:.2}` -> `{:.2}`, stock `{:.2}`; sharp gap `{:.1}` pp, held gap `{:.1}` pp): {}",
                h.rank,
                h.scenario.slug(),
                h.composite_headroom,
                h.whole_system_composite,
                h.oracle_composite,
                h.stock_composite,
                h.sharp_gap_pct,
                h.held_gap_pct,
                h.dominant_limiter
            );
        }
    }
    md
}
