//! Plain-English per-100-photos Shooter & Battery Scorecard, gap decomposition,
//! deterministic JSON report, and acronym-free Markdown renderer.

use super::cooperative::{GrmkWeightReceipt, Stop18kReceipt};
use super::runner::{ArmDescriptor, WholeSystemTrialOutcome};
use super::scenes::LoadedSceneBank;
use super::{
    ScenarioFamily, ShootingMode, WholeSystemConfig, ARM_COOP_GRMK_MED_16X16,
    ARM_COOP_GRMK_MED_4X4, ARM_COOP_GRMK_MED_8X8, ARM_COOP_GRMK_NANO_16X16,
    ARM_COOP_GRMK_SMALL_16X16, ARM_COOP_GRMK_SMALL_4X4, ARM_COOP_GRMK_SMALL_8X8,
    ARM_COOP_GRMK_SMALL_STOP18K_16X16, ARM_COOP_ZERO_WEIGHT_16X16, ARM_COOP_ZERO_WEIGHT_4X4,
    ARM_COOP_ZERO_WEIGHT_8X8, ARM_KINEMATIC_ORACLE, ARM_ORACLE_MASK_16X16, ARM_ORACLE_MASK_4X4,
    ARM_ORACLE_MASK_8X8, ARM_STOCK_STYLE, ARM_UPGRADED_DA1BBD41, WHOLE_SYSTEM_SCHEMA_VERSION,
};
use gr_sim_camera::whole_system::{BatterySpec, MaskGranularity, PowerMode};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Aggregated plain-English per-100-photos shooter & battery scorecard.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ShooterScorecard {
    pub trials: usize,
    pub sharp_per_100: f64,
    pub pixel_sharp_per_100: f64,
    pub median_lock_ms: f64,
    pub p95_lock_ms: f64,
    pub false_green_beeps_per_100: f64,
    pub severe_false_beeps_per_100: f64,
    pub snap_fallback_per_100: f64,
    pub failed_per_100: f64,
    pub visible_hunts_per_100: f64,
    pub raw_sweep_over_35_per_100: f64,
    pub wrong_target_grabs_per_100: f64,
    pub occluder_snaps_per_100: Option<f64>,
    pub tracking_drops_per_100: f64,
    pub mean_tracking_iou: f64,
    pub honest_abstain_per_100: Option<f64>,
    pub unfocusable_trials: usize,
    pub afc_still_wobble_rms_steps: Option<f64>,
    pub afc_still_wobble_reversals_per_s: Option<f64>,
    pub wobble_trials: usize,
    pub mean_roi_pdaf_fraction: f64,
    pub mean_mtf50_ratio: f64,
    pub active_cpu_mj_per_photo: f64,
    pub active_motor_mj_per_photo: f64,
    pub idle_preview_event_mj_per_photo: f64,
    pub idle_preview_carry_mj_per_photo: f64,
    pub idle_preview_mj_per_photo: f64,
    pub total_energy_mj_per_photo: f64,
    pub carry_idle_power_mw: f64,
    pub walk_whip_pan_5s_mw: Option<f64>,
    pub cipa_baseline_shots: f64,
    pub est_shots_per_charge: f64,
    pub shots_lost_vs_cipa: f64,
    pub idle_only_shots_lost: f64,
    pub max_preview_duty_pct: f64,
    pub safety_violations: u32,
    pub slew_violations: u32,
    pub preview_duty_violations: u32,
    pub kinematic_oracle_undercuts: u32,
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Summarizes a slice of trial outcomes into a [`ShooterScorecard`].
///
/// When `batteries` is supplied, `est_shots_per_charge` is computed cleanly per
/// camera from that camera's exact mean energy per photo (`capacity_mj /
/// (cipa_base_mj + mean_af_mj)`) and then averaged across cameras (avoiding
/// Jensen's-inequality bias from averaging `1 / E_i` across single trials).
pub fn summarize_trials(
    outcomes: &[&WholeSystemTrialOutcome],
    batteries: &BTreeMap<String, BatterySpec>,
) -> ShooterScorecard {
    let n = outcomes.len();
    if n == 0 {
        return ShooterScorecard::default();
    }
    let nf = n as f64;
    let per100 = |cnt: usize| 100.0 * (cnt as f64) / nf;

    let mut sharp = 0usize;
    let mut px_sharp = 0usize;
    let mut fl = 0usize;
    let mut fl_sev = 0usize;
    let mut hunts = 0usize;
    let mut raw_sweep = 0usize;
    let mut wrong = 0usize;
    let mut occ_n = 0usize;
    let mut occ_snap = 0usize;
    let mut drops = 0usize;
    let mut sum_iou = 0.0;
    let mut unfoc_n = 0usize;
    let mut abstain_n = 0usize;
    let mut wob_n = 0usize;
    let mut sum_wob_rms = 0.0;
    let mut sum_wob_rps = 0.0;
    let mut sum_pd_frac = 0.0;
    let mut sum_mtf = 0.0;
    let mut sum_cpu = 0.0;
    let mut sum_mot = 0.0;
    let mut sum_ev_mj = 0.0;
    let mut sum_ca_mj = 0.0;
    let mut sum_idle_mj = 0.0;
    let mut sum_tot_mj = 0.0;
    let mut sum_carry_mw = 0.0;
    let mut walk_n = 0usize;
    let mut sum_walk_mw = 0.0;
    let mut max_duty = 0.0_f64;
    let mut safety_v = 0u32;
    let mut slew_v = 0u32;
    let mut duty_v = 0u32;
    let mut undercuts = 0u32;
    let mut snap_fb = 0usize;
    let mut failed_n = 0usize;
    let mut locks = Vec::with_capacity(n);
    let mut per_cam_energy: BTreeMap<&str, (usize, f64, f64)> = BTreeMap::new();

    for o in outcomes {
        sharp += usize::from(o.sharp);
        px_sharp += usize::from(o.pixel_sharp);
        fl += usize::from(o.false_green_beep);
        fl_sev += usize::from(o.severe_false_beep);
        match o.status {
            gr_af_core::AfStatus::SnapFallback => snap_fb += 1,
            gr_af_core::AfStatus::Failed => failed_n += 1,
            gr_af_core::AfStatus::Locked => {}
        }
        hunts += usize::from(o.visible_hunt);
        raw_sweep += usize::from(o.raw_sweep_over_35);
        wrong += usize::from(o.wrong_target_grab);
        if o.has_occluder {
            occ_n += 1;
            occ_snap += usize::from(o.snapped_to_occluder);
        }
        drops += usize::from(o.tracking_drop);
        sum_iou += o.tracking_iou;
        if o.is_unfocusable {
            unfoc_n += 1;
            abstain_n += usize::from(o.honest_abstain);
        }
        if let (Some(rms), Some(rps)) = (o.afc_wobble_rms_steps, o.afc_wobble_reversals_per_s) {
            wob_n += 1;
            sum_wob_rms += rms;
            sum_wob_rps += rps;
        }
        sum_pd_frac += o.roi_pdaf_fraction;
        sum_mtf += o.mtf50_ratio;
        sum_cpu += o.energy.active_cpu_mj;
        sum_mot += o.energy.active_motor_mj;
        sum_ev_mj += o.energy.idle_preview_event_mj;
        sum_ca_mj += o.energy.idle_preview_carry_mj;
        sum_idle_mj += o.energy.idle_preview_total_mj;
        sum_tot_mj += o.energy.total_af_energy_mj;
        sum_carry_mw += o.energy.carry_idle_power_mw;
        if o.is_walk_whip_pan_5s {
            walk_n += 1;
            sum_walk_mw += o.energy.carry_idle_power_mw;
        }
        max_duty = max_duty.max(o.max_preview_duty_pct);
        safety_v = safety_v.saturating_add(o.safety_violations);
        slew_v = slew_v.saturating_add(o.slew_violations);
        duty_v = duty_v.saturating_add(o.preview_duty_violations);
        undercuts = undercuts.saturating_add(u32::from(o.kinematic_oracle_undercut));
        locks.push(o.lock_time_ms);

        let entry = per_cam_energy
            .entry(o.camera_id.as_str())
            .or_insert((0, 0.0, 0.0));
        entry.0 += 1;
        entry.1 += o.energy.total_af_energy_mj;
        entry.2 += o.energy.idle_preview_total_mj;
    }

    locks.sort_by(f64::total_cmp);

    let (cipa_base, est_shots, shots_lost, idle_lost) = if !batteries.is_empty() {
        let mut sb = 0.0;
        let mut se = 0.0;
        let mut sl = 0.0;
        let mut si = 0.0;
        let mut nc = 0usize;
        for (cid, (cnt, tot, idle)) in &per_cam_energy {
            if let Some(bat) = batteries.get(*cid) {
                let mean_tot = tot / (*cnt as f64);
                let mean_idle = idle / (*cnt as f64);
                let es = bat.shots_for_added_mj(mean_tot);
                let is = bat.shots_for_added_mj(mean_idle);
                sb += bat.cipa_baseline_shots;
                se += es;
                sl += bat.cipa_baseline_shots - es;
                si += bat.cipa_baseline_shots - is;
                nc += 1;
            }
        }
        if nc > 0 {
            let d = nc as f64;
            (sb / d, se / d, sl / d, si / d)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        }
    } else {
        let sb = outcomes
            .iter()
            .map(|o| o.energy.cipa_baseline_shots)
            .sum::<f64>()
            / nf;
        let se = outcomes
            .iter()
            .map(|o| o.energy.est_shots_per_charge)
            .sum::<f64>()
            / nf;
        let sl = outcomes
            .iter()
            .map(|o| o.energy.shots_lost_vs_cipa)
            .sum::<f64>()
            / nf;
        let si = outcomes
            .iter()
            .map(|o| o.energy.idle_only_shots_lost)
            .sum::<f64>()
            / nf;
        (sb, se, sl, si)
    };

    let opt_mean = |sum: f64, cnt: usize| {
        if cnt > 0 {
            Some(sum / (cnt as f64))
        } else {
            None
        }
    };

    ShooterScorecard {
        trials: n,
        sharp_per_100: per100(sharp),
        pixel_sharp_per_100: per100(px_sharp),
        median_lock_ms: percentile_sorted(&locks, 0.50),
        p95_lock_ms: percentile_sorted(&locks, 0.95),
        false_green_beeps_per_100: per100(fl),
        severe_false_beeps_per_100: per100(fl_sev),
        snap_fallback_per_100: per100(snap_fb),
        failed_per_100: per100(failed_n),
        visible_hunts_per_100: per100(hunts),
        raw_sweep_over_35_per_100: per100(raw_sweep),
        wrong_target_grabs_per_100: per100(wrong),
        occluder_snaps_per_100: opt_mean(100.0 * (occ_snap as f64), occ_n),
        tracking_drops_per_100: per100(drops),
        mean_tracking_iou: sum_iou / nf,
        honest_abstain_per_100: opt_mean(100.0 * (abstain_n as f64), unfoc_n),
        unfocusable_trials: unfoc_n,
        afc_still_wobble_rms_steps: opt_mean(sum_wob_rms, wob_n),
        afc_still_wobble_reversals_per_s: opt_mean(sum_wob_rps, wob_n),
        wobble_trials: wob_n,
        mean_roi_pdaf_fraction: sum_pd_frac / nf,
        mean_mtf50_ratio: sum_mtf / nf,
        active_cpu_mj_per_photo: sum_cpu / nf,
        active_motor_mj_per_photo: sum_mot / nf,
        idle_preview_event_mj_per_photo: sum_ev_mj / nf,
        idle_preview_carry_mj_per_photo: sum_ca_mj / nf,
        idle_preview_mj_per_photo: sum_idle_mj / nf,
        total_energy_mj_per_photo: sum_tot_mj / nf,
        carry_idle_power_mw: sum_carry_mw / nf,
        walk_whip_pan_5s_mw: opt_mean(sum_walk_mw, walk_n),
        cipa_baseline_shots: cipa_base,
        est_shots_per_charge: est_shots,
        shots_lost_vs_cipa: shots_lost,
        idle_only_shots_lost: idle_lost,
        max_preview_duty_pct: max_duty,
        safety_violations: safety_v,
        slew_violations: slew_v,
        preview_duty_violations: duty_v,
        kinematic_oracle_undercuts: undercuts,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraBatterySummary {
    pub camera_id: String,
    pub display_name: String,
    pub phase_coverage_pct: f64,
    pub shutter_lag_ms: f64,
    pub battery: BatterySpec,
    pub capacity_mj: f64,
    pub cipa_base_mj_per_shot: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmScorecardRow {
    pub arm_id: String,
    pub display_name: String,
    pub is_oracle: bool,
    pub granularity: MaskGranularity,
    pub scorecard: ShooterScorecard,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PowerModeScorecardRow {
    pub power_mode: PowerMode,
    pub is_control: bool,
    pub arm_id: String,
    pub is_oracle: bool,
    pub scorecard: ShooterScorecard,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScenarioScorecardRow {
    pub scenario: ScenarioFamily,
    pub scenario_label: String,
    pub arm_id: String,
    pub is_oracle: bool,
    pub scorecard: ShooterScorecard,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModeScorecardRow {
    pub shooting_mode: ShootingMode,
    pub mode_label: String,
    pub arm_id: String,
    pub is_oracle: bool,
    pub scorecard: ShooterScorecard,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraScorecardRow {
    pub camera_id: String,
    pub camera_name: String,
    pub arm_id: String,
    pub is_oracle: bool,
    pub scorecard: ShooterScorecard,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatteryScorecardRow {
    pub camera_id: String,
    pub camera_name: String,
    pub power_mode: PowerMode,
    pub is_control: bool,
    pub arm_id: String,
    pub is_oracle: bool,
    pub scorecard: ShooterScorecard,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaskGranularityRow {
    pub scope: String,
    pub camera_id: String,
    pub granularity: MaskGranularity,
    pub arm_id: String,
    pub is_oracle: bool,
    pub scorecard: ShooterScorecard,
}

/// Exact gap decomposition: Stock -> Upgraded `da1bbd41` -> Full 4-Stage
/// Zero-Weight -> Best Causal 4-Stage -> Oracle Mask `16×16` -> Kinematic Motor Oracle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GapDecompositionRow {
    pub slice_kind: String,
    pub slice_id: String,
    pub slice_label: String,
    pub best_causal_arm_id: String,
    pub stock_sharp_per_100: f64,
    pub upgraded_sharp_per_100: f64,
    pub coop_zero_sharp_per_100: f64,
    pub best_causal_sharp_per_100: f64,
    pub oracle_mask_sharp_per_100: f64,
    pub kinematic_sharp_per_100: f64,
    pub gain_focus_loop_sharp: f64,
    pub gain_whole_system_vs_stock_sharp: f64,
    pub gain_trained_mask_over_zero_sharp: f64,
    pub headroom_mask_tracking_sharp: f64,
    pub remaining_to_oracle_mask_sharp: f64,
    pub residual_to_motor_sharp: f64,
    pub stock_p50_lock_ms: f64,
    pub upgraded_p50_lock_ms: f64,
    pub coop_zero_p50_lock_ms: f64,
    pub best_causal_p50_lock_ms: f64,
    pub oracle_mask_p50_lock_ms: f64,
    pub kinematic_p50_lock_ms: f64,
    pub stock_false_beeps_per_100: f64,
    pub upgraded_false_beeps_per_100: f64,
    pub best_causal_false_beeps_per_100: f64,
    pub oracle_mask_false_beeps_per_100: f64,
    pub stock_wrong_target_per_100: f64,
    pub upgraded_wrong_target_per_100: f64,
    pub best_causal_wrong_target_per_100: f64,
    pub oracle_mask_wrong_target_per_100: f64,
    pub stock_tracking_drops_per_100: f64,
    pub upgraded_tracking_drops_per_100: f64,
    pub best_causal_tracking_drops_per_100: f64,
    pub oracle_mask_tracking_drops_per_100: f64,
}

/// Complete deterministic JSON-serializable whole-system benchmark report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WholeSystemReport {
    pub schema_version: String,
    pub split: String,
    pub split_lock_sha256: String,
    pub scene_source: String,
    pub n_scenes_loaded: usize,
    pub n_unique_physical_scenes: usize,
    pub scene_ids_sha256: String,
    pub loaded_file_count: usize,
    pub holdout_files_touched: usize,
    pub domain_randomization: bool,
    pub ambient_temp_c: f64,
    pub seed: u64,
    pub trials_per_scenario: usize,
    pub primary_power_mode: PowerMode,
    pub power_modes: Vec<PowerMode>,
    pub best_causal_arm_id: String,
    #[serde(default)]
    pub grmk_weight_receipts: Vec<GrmkWeightReceipt>,
    #[serde(default)]
    pub stop18k_receipt: Option<Stop18kReceipt>,
    pub arms: Vec<ArmDescriptor>,
    pub cameras: Vec<CameraBatterySummary>,
    pub total_trials_executed: usize,
    pub total_safety_violations: u32,
    pub total_slew_violations: u32,
    pub total_preview_duty_violations: u32,
    pub total_kinematic_oracle_undercuts: u32,
    pub overall_by_arm: Vec<ArmScorecardRow>,
    pub overall_by_power_mode: Vec<PowerModeScorecardRow>,
    pub by_scenario: Vec<ScenarioScorecardRow>,
    pub by_mode: Vec<ModeScorecardRow>,
    pub by_camera: Vec<CameraScorecardRow>,
    pub by_camera_and_power_mode: Vec<BatteryScorecardRow>,
    pub mask_granularity_comparison: Vec<MaskGranularityRow>,
    pub gap_decomposition: Vec<GapDecompositionRow>,
}

pub(crate) fn build_report(
    cfg: &WholeSystemConfig,
    bank: &LoadedSceneBank,
    arms: &[ArmDescriptor],
    outcomes: &[WholeSystemTrialOutcome],
) -> WholeSystemReport {
    let mut batteries = BTreeMap::new();
    let mut cameras = Vec::with_capacity(cfg.cameras.len());
    for cam in &cfg.cameras {
        let bat = BatterySpec::for_profile(cam);
        let cid = cam.id.as_str().to_owned();
        cameras.push(CameraBatterySummary {
            camera_id: cid.clone(),
            display_name: cam.display_name.as_str().to_owned(),
            phase_coverage_pct: 100.0 * cam.phase_detect().coverage_area_fraction(),
            shutter_lag_ms: cam.body.shutter_lag_ms(),
            capacity_mj: bat.capacity_mj(),
            cipa_base_mj_per_shot: bat.cipa_base_mj_per_shot(),
            battery: bat.clone(),
        });
        batteries.insert(cid, bat);
    }

    let ppm = cfg.primary_power_mode;
    let filter_sum = |pred: &dyn Fn(&WholeSystemTrialOutcome) -> bool| -> ShooterScorecard {
        let v: Vec<&WholeSystemTrialOutcome> = outcomes.iter().filter(|o| pred(o)).collect();
        summarize_trials(&v, &batteries)
    };

    let mut overall_by_arm = Vec::new();
    for arm in arms {
        let sc = filter_sum(&|o| o.power_mode == ppm && o.arm_id == arm.id);
        overall_by_arm.push(ArmScorecardRow {
            arm_id: arm.id.clone(),
            display_name: arm.display_name.clone(),
            is_oracle: arm.is_oracle,
            granularity: arm.granularity,
            scorecard: sc,
        });
    }

    let best_causal_arm_id = overall_by_arm
        .iter()
        .filter(|r| !r.is_oracle && r.granularity == MaskGranularity::Fine16x16)
        .max_by(|a, b| {
            a.scorecard
                .sharp_per_100
                .total_cmp(&b.scorecard.sharp_per_100)
        })
        .map_or_else(
            || ARM_COOP_ZERO_WEIGHT_16X16.to_owned(),
            |r| r.arm_id.clone(),
        );

    let core_arm_ids = [
        ARM_STOCK_STYLE,
        ARM_UPGRADED_DA1BBD41,
        ARM_COOP_ZERO_WEIGHT_16X16,
        ARM_COOP_GRMK_NANO_16X16,
        ARM_COOP_GRMK_SMALL_16X16,
        ARM_COOP_GRMK_MED_16X16,
        ARM_COOP_GRMK_SMALL_STOP18K_16X16,
        ARM_ORACLE_MASK_16X16,
        ARM_KINEMATIC_ORACLE,
    ];
    let mut overall_by_power_mode = Vec::new();
    for &pm in &cfg.power_modes {
        for arm in arms
            .iter()
            .filter(|a| core_arm_ids.contains(&a.id.as_str()))
        {
            let sc = filter_sum(&|o| o.power_mode == pm && o.arm_id == arm.id);
            overall_by_power_mode.push(PowerModeScorecardRow {
                power_mode: pm,
                is_control: pm.is_control(),
                arm_id: arm.id.clone(),
                is_oracle: arm.is_oracle,
                scorecard: sc,
            });
        }
    }

    let mut by_scenario = Vec::new();
    for scen in ScenarioFamily::ALL {
        for arm in arms {
            let sc =
                filter_sum(&|o| o.power_mode == ppm && o.scenario == scen && o.arm_id == arm.id);
            by_scenario.push(ScenarioScorecardRow {
                scenario: scen,
                scenario_label: scen.plain_label().to_owned(),
                arm_id: arm.id.clone(),
                is_oracle: arm.is_oracle,
                scorecard: sc,
            });
        }
    }

    let mut by_mode = Vec::new();
    for mode in ShootingMode::ALL {
        for arm in arms {
            let sc = filter_sum(&|o| {
                o.power_mode == ppm && o.shooting_mode == mode && o.arm_id == arm.id
            });
            by_mode.push(ModeScorecardRow {
                shooting_mode: mode,
                mode_label: mode.plain_label().to_owned(),
                arm_id: arm.id.clone(),
                is_oracle: arm.is_oracle,
                scorecard: sc,
            });
        }
    }

    let mut by_camera = Vec::new();
    for cam in &cfg.cameras {
        let cid = cam.id.as_str();
        for arm in arms {
            let sc =
                filter_sum(&|o| o.power_mode == ppm && o.camera_id == cid && o.arm_id == arm.id);
            by_camera.push(CameraScorecardRow {
                camera_id: cid.to_owned(),
                camera_name: cam.display_name.as_str().to_owned(),
                arm_id: arm.id.clone(),
                is_oracle: arm.is_oracle,
                scorecard: sc,
            });
        }
    }

    let mut by_camera_and_power_mode = Vec::new();
    for cam in &cfg.cameras {
        let cid = cam.id.as_str();
        for &pm in &cfg.power_modes {
            for arm in arms
                .iter()
                .filter(|a| core_arm_ids.contains(&a.id.as_str()))
            {
                let sc =
                    filter_sum(&|o| o.power_mode == pm && o.camera_id == cid && o.arm_id == arm.id);
                by_camera_and_power_mode.push(BatteryScorecardRow {
                    camera_id: cid.to_owned(),
                    camera_name: cam.display_name.as_str().to_owned(),
                    power_mode: pm,
                    is_control: pm.is_control(),
                    arm_id: arm.id.clone(),
                    is_oracle: arm.is_oracle,
                    scorecard: sc,
                });
            }
        }
    }

    let mask_ids = [
        ARM_COOP_ZERO_WEIGHT_16X16,
        ARM_COOP_ZERO_WEIGHT_8X8,
        ARM_COOP_ZERO_WEIGHT_4X4,
        ARM_COOP_GRMK_SMALL_16X16,
        ARM_COOP_GRMK_SMALL_8X8,
        ARM_COOP_GRMK_SMALL_4X4,
        ARM_COOP_GRMK_MED_16X16,
        ARM_COOP_GRMK_MED_8X8,
        ARM_COOP_GRMK_MED_4X4,
        ARM_ORACLE_MASK_16X16,
        ARM_ORACLE_MASK_8X8,
        ARM_ORACLE_MASK_4X4,
    ];
    let mut mask_granularity_comparison = Vec::new();
    for (scope, clutter_only) in [("overall", false), ("clutter_and_obstacles", true)] {
        for arm in arms.iter().filter(|a| mask_ids.contains(&a.id.as_str())) {
            let sc = filter_sum(&|o| {
                o.power_mode == ppm
                    && o.arm_id == arm.id
                    && (!clutter_only || o.scenario == ScenarioFamily::ClutterAndObstacles)
            });
            mask_granularity_comparison.push(MaskGranularityRow {
                scope: scope.to_owned(),
                camera_id: "all".to_owned(),
                granularity: arm.granularity,
                arm_id: arm.id.clone(),
                is_oracle: arm.is_oracle,
                scorecard: sc,
            });
        }
        if clutter_only {
            for cam in &cfg.cameras {
                let cid = cam.id.as_str();
                for arm in arms.iter().filter(|a| mask_ids.contains(&a.id.as_str())) {
                    let sc = filter_sum(&|o| {
                        o.power_mode == ppm
                            && o.camera_id == cid
                            && o.arm_id == arm.id
                            && o.scenario == ScenarioFamily::ClutterAndObstacles
                    });
                    mask_granularity_comparison.push(MaskGranularityRow {
                        scope: scope.to_owned(),
                        camera_id: cid.to_owned(),
                        granularity: arm.granularity,
                        arm_id: arm.id.clone(),
                        is_oracle: arm.is_oracle,
                        scorecard: sc,
                    });
                }
            }
        }
    }

    let make_gap = |kind: &str,
                    id: &str,
                    label: &str,
                    pred: &dyn Fn(&WholeSystemTrialOutcome) -> bool|
     -> GapDecompositionRow {
        let st = filter_sum(&|o| o.power_mode == ppm && o.arm_id == ARM_STOCK_STYLE && pred(o));
        let up =
            filter_sum(&|o| o.power_mode == ppm && o.arm_id == ARM_UPGRADED_DA1BBD41 && pred(o));
        let cz = filter_sum(&|o| {
            o.power_mode == ppm && o.arm_id == ARM_COOP_ZERO_WEIGHT_16X16 && pred(o)
        });
        let bc = filter_sum(&|o| o.power_mode == ppm && o.arm_id == best_causal_arm_id && pred(o));
        let om =
            filter_sum(&|o| o.power_mode == ppm && o.arm_id == ARM_ORACLE_MASK_16X16 && pred(o));
        let km =
            filter_sum(&|o| o.power_mode == ppm && o.arm_id == ARM_KINEMATIC_ORACLE && pred(o));
        let grmk_arm_ids: Vec<&str> = arms
            .iter()
            .filter(|a| !a.is_oracle && a.id.starts_with("coop_grmk_"))
            .map(|a| a.id.as_str())
            .collect();
        let gain_trained_over_zero = grmk_arm_ids
            .iter()
            .map(|&gid| {
                filter_sum(&|o| o.power_mode == ppm && o.arm_id == gid && pred(o)).sharp_per_100
            })
            .reduce(f64::max)
            .map_or(0.0, |best_grmk| best_grmk - cz.sharp_per_100);
        GapDecompositionRow {
            slice_kind: kind.to_owned(),
            slice_id: id.to_owned(),
            slice_label: label.to_owned(),
            best_causal_arm_id: best_causal_arm_id.clone(),
            stock_sharp_per_100: st.sharp_per_100,
            upgraded_sharp_per_100: up.sharp_per_100,
            coop_zero_sharp_per_100: cz.sharp_per_100,
            best_causal_sharp_per_100: bc.sharp_per_100,
            oracle_mask_sharp_per_100: om.sharp_per_100,
            kinematic_sharp_per_100: km.sharp_per_100,
            gain_focus_loop_sharp: up.sharp_per_100 - st.sharp_per_100,
            gain_whole_system_vs_stock_sharp: bc.sharp_per_100 - st.sharp_per_100,
            gain_trained_mask_over_zero_sharp: gain_trained_over_zero,
            headroom_mask_tracking_sharp: om.sharp_per_100 - up.sharp_per_100,
            remaining_to_oracle_mask_sharp: om.sharp_per_100 - bc.sharp_per_100,
            residual_to_motor_sharp: km.sharp_per_100 - om.sharp_per_100,
            stock_p50_lock_ms: st.median_lock_ms,
            upgraded_p50_lock_ms: up.median_lock_ms,
            coop_zero_p50_lock_ms: cz.median_lock_ms,
            best_causal_p50_lock_ms: bc.median_lock_ms,
            oracle_mask_p50_lock_ms: om.median_lock_ms,
            kinematic_p50_lock_ms: km.median_lock_ms,
            stock_false_beeps_per_100: st.false_green_beeps_per_100,
            upgraded_false_beeps_per_100: up.false_green_beeps_per_100,
            best_causal_false_beeps_per_100: bc.false_green_beeps_per_100,
            oracle_mask_false_beeps_per_100: om.false_green_beeps_per_100,
            stock_wrong_target_per_100: st.wrong_target_grabs_per_100,
            upgraded_wrong_target_per_100: up.wrong_target_grabs_per_100,
            best_causal_wrong_target_per_100: bc.wrong_target_grabs_per_100,
            oracle_mask_wrong_target_per_100: om.wrong_target_grabs_per_100,
            stock_tracking_drops_per_100: st.tracking_drops_per_100,
            upgraded_tracking_drops_per_100: up.tracking_drops_per_100,
            best_causal_tracking_drops_per_100: bc.tracking_drops_per_100,
            oracle_mask_tracking_drops_per_100: om.tracking_drops_per_100,
        }
    };

    let mut gap_decomposition = Vec::new();
    gap_decomposition.push(make_gap(
        "overall",
        "all",
        "All cameras & scenarios",
        &|_| true,
    ));
    for mode in ShootingMode::ALL {
        gap_decomposition.push(make_gap("mode", mode.slug(), mode.plain_label(), &|o| {
            o.shooting_mode == mode
        }));
    }
    for scen in ScenarioFamily::ALL {
        gap_decomposition.push(make_gap(
            "scenario",
            scen.slug(),
            scen.plain_label(),
            &|o| o.scenario == scen,
        ));
    }
    for cam in &cfg.cameras {
        let cid = cam.id.as_str();
        gap_decomposition.push(make_gap("camera", cid, cam.display_name.as_str(), &|o| {
            o.camera_id == cid
        }));
    }

    let total_safety_violations = outcomes.iter().map(|o| o.safety_violations).sum();
    let total_slew_violations = outcomes.iter().map(|o| o.slew_violations).sum();
    let total_preview_duty_violations = outcomes.iter().map(|o| o.preview_duty_violations).sum();
    let total_kinematic_oracle_undercuts = outcomes
        .iter()
        .map(|o| u32::from(o.kinematic_oracle_undercut))
        .sum();

    WholeSystemReport {
        schema_version: WHOLE_SYSTEM_SCHEMA_VERSION.to_owned(),
        split: bank.split.manifest_token().to_owned(),
        split_lock_sha256: bank.split_lock_sha256.clone(),
        scene_source: bank.scene_source.clone(),
        n_scenes_loaded: bank.scenes.len(),
        n_unique_physical_scenes: bank.n_unique_physical_scenes,
        scene_ids_sha256: bank.scene_ids_sha256.clone(),
        loaded_file_count: bank.loaded_file_count,
        holdout_files_touched: bank.holdout_files_touched,
        domain_randomization: cfg.domain_randomization,
        ambient_temp_c: cfg.ambient_temp_c,
        seed: cfg.seed,
        trials_per_scenario: cfg.trials_per_scenario,
        primary_power_mode: ppm,
        power_modes: cfg.power_modes.clone(),
        best_causal_arm_id,
        grmk_weight_receipts: {
            let mut v: Vec<GrmkWeightReceipt> =
                cfg.grmk_weights.iter().map(|w| w.receipt.clone()).collect();
            v.sort_by_key(|r| r.tier);
            v.dedup_by_key(|r| r.tier);
            v
        },
        stop18k_receipt: cfg.stop18k_weights.as_ref().map(|w| w.receipt.clone()),
        arms: arms.to_vec(),
        cameras,
        total_trials_executed: outcomes.len(),
        total_safety_violations,
        total_slew_violations,
        total_preview_duty_violations,
        total_kinematic_oracle_undercuts,
        overall_by_arm,
        overall_by_power_mode,
        by_scenario,
        by_mode,
        by_camera,
        by_camera_and_power_mode,
        mask_granularity_comparison,
        gap_decomposition,
    }
}

fn fmt_opt(v: Option<f64>, decimals: usize) -> String {
    match v {
        Some(x) => format!("{x:.decimals$}"),
        None => "—".to_owned(),
    }
}

/// Renders a plain-English, acronym-free per-100-photos Shooter & Battery
/// Scorecard Markdown report directly from [`WholeSystemReport`].
pub fn format_whole_system_markdown(r: &WholeSystemReport) -> String {
    let mut s = String::with_capacity(16_384);
    let _ = writeln!(
        s,
        "# Whole-System Autofocus & Battery Scorecard (split: `{}`)\n",
        r.split
    );
    let _ = writeln!(
        s,
        "- **Scenes:** {} scenes ({} unique physical scenes, source: `{}`, {} files read, **{} holdout files touched**)",
        r.n_scenes_loaded,
        r.n_unique_physical_scenes,
        r.scene_source,
        r.loaded_file_count,
        r.holdout_files_touched
    );
    let _ = writeln!(
        s,
        "- **Split lock SHA-256:** `{}` · **Scene IDs SHA-256:** `{}`",
        r.split_lock_sha256, r.scene_ids_sha256
    );
    let _ = writeln!(
        s,
        "- **Scope:** {} cameras × 8 scenarios × 3 shooting modes × {} sequences/scenario (seed `{}`, unit-tolerance variation: `{}`, ambient `{:.1} °C`, primary power mode: **{}**)",
        r.cameras.len(),
        r.trials_per_scenario,
        r.seed,
        if r.domain_randomization { "on" } else { "off" },
        r.ambient_temp_c,
        r.primary_power_mode.plain_label()
    );
    let _ = writeln!(
        s,
        "- **Integrity checks ({} total trials):** safety violations = **{}**, speed-limit violations = **{}**, preview duty-cap violations = **{}**, motor-oracle undercuts = **{}**\n",
        r.total_trials_executed,
        r.total_safety_violations,
        r.total_slew_violations,
        r.total_preview_duty_violations,
        r.total_kinematic_oracle_undercuts
    );
    let _ = writeln!(
        s,
        "> **How to read this:** Every photo rate is out of **100 photos**. *Sharp* means inside standard viewing depth of field when the shutter actually opens (after shutter-release lag). *False green beep* means the camera confirmed green lock on an out-of-focus photo (honest amber snap fallback and red fail never count as false green beeps). *Visible hunt* means 2 or more large focus reversals or more than 35% of the lens stroke spent in extra back-and-forth travel beyond the direct move. Rows marked `[ceiling]` are **diagnostic upper bounds (`is_oracle: true`), not deployable controllers**.\n"
    );

    // 1. Overall scorecard
    let _ = writeln!(
        s,
        "## 1. Overall Shooter Scorecard ({})\n",
        r.primary_power_mode.plain_label()
    );
    let _ = writeln!(
        s,
        "| System | Role | Sharp / 100 | Pixel-sharp / 100 | Median lock (ms) | 95th-pct lock (ms) | False green beeps / 100 | Visible hunts / 100 | Wrong-target grabs / 100 | Tracking drops / 100 | Still wobble (steps, rev/s) | Energy / photo (mJ) | Shots / charge (vs base) |"
    );
    let _ = writeln!(
        s,
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    );
    for row in &r.overall_by_arm {
        let sc = &row.scorecard;
        let role = if row.is_oracle {
            "Diagnostic ceiling"
        } else {
            "Deployable"
        };
        let _ = writeln!(
            s,
            "| {} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {} / {} | {:.1} | {:.1} (-{:.2}) |",
            row.display_name,
            role,
            sc.sharp_per_100,
            sc.pixel_sharp_per_100,
            sc.median_lock_ms,
            sc.p95_lock_ms,
            sc.false_green_beeps_per_100,
            sc.visible_hunts_per_100,
            sc.wrong_target_grabs_per_100,
            sc.tracking_drops_per_100,
            fmt_opt(sc.afc_still_wobble_rms_steps, 2),
            fmt_opt(sc.afc_still_wobble_reversals_per_s, 2),
            sc.total_energy_mj_per_photo,
            sc.est_shots_per_charge,
            sc.shots_lost_vs_cipa
        );
    }

    // 2. Gap decomposition by shooting mode & scenario
    let _ = writeln!(
        s,
        "\n## 2. Where the Gains Come From (Sharp Photos per 100 & Median Lock ms)\n"
    );
    let _ = writeln!(
        s,
        "| Slice | Stock | Old focus-only | New 4-stage (0 KB) | Best causal (`{}`) | Gain vs stock | Mask+track ceiling | Remaining to mask ceiling | Motor-only ceiling | Stock → Best causal → Motor lock (ms) |",
        r.best_causal_arm_id
    );
    let _ = writeln!(s, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for g in &r.gap_decomposition {
        if g.slice_kind == "camera" {
            continue;
        }
        let _ = writeln!(
            s,
            "| {} | {:.1} | {:.1} | {:.1} | {:.1} | {:+.1} | {:.1} | {:+.1} | {:.1} | {:.0} → {:.0} → {:.0} |",
            g.slice_label,
            g.stock_sharp_per_100,
            g.upgraded_sharp_per_100,
            g.coop_zero_sharp_per_100,
            g.best_causal_sharp_per_100,
            g.gain_whole_system_vs_stock_sharp,
            g.oracle_mask_sharp_per_100,
            g.remaining_to_oracle_mask_sharp,
            g.kinematic_sharp_per_100,
            g.stock_p50_lock_ms,
            g.best_causal_p50_lock_ms,
            g.kinematic_p50_lock_ms
        );
    }

    // 3. Per-camera gap decomposition
    let _ = writeln!(
        s,
        "\n## 3. Per-Camera Comparison (All {} Cameras)\n",
        r.cameras.len()
    );
    let _ = writeln!(
        s,
        "| Camera | Phase area | Stock | Old focus-only | New 4-stage (0 KB) | Best causal | Gain vs stock | Mask 16×16 ceiling | Motor ceiling | Wrong-target (Stock → Best → Mask) |"
    );
    let _ = writeln!(s, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for g in r
        .gap_decomposition
        .iter()
        .filter(|g| g.slice_kind == "camera")
    {
        let cov = r
            .cameras
            .iter()
            .find(|c| c.camera_id == g.slice_id)
            .map_or(0.0, |c| c.phase_coverage_pct);
        let _ = writeln!(
            s,
            "| {} | {:.1}% | {:.1} | {:.1} | {:.1} | {:.1} | {:+.1} | {:.1} | {:.1} | {:.1} → {:.1} → {:.1} |",
            g.slice_label,
            cov,
            g.stock_sharp_per_100,
            g.upgraded_sharp_per_100,
            g.coop_zero_sharp_per_100,
            g.best_causal_sharp_per_100,
            g.gain_whole_system_vs_stock_sharp,
            g.oracle_mask_sharp_per_100,
            g.kinematic_sharp_per_100,
            g.stock_wrong_target_per_100,
            g.best_causal_wrong_target_per_100,
            g.oracle_mask_wrong_target_per_100
        );
    }

    // 4. Mask granularity comparison (16×16 vs 8×8 vs 4×4, causal & diagnostic ceiling)
    let _ = writeln!(
        s,
        "\n## 4. Fine 16×16 Mask vs. Coarse 8×8 & 4×4 Hardware Tile Grids\n"
    );
    let _ = writeln!(
        s,
        "| Scope | System | Oracle? | Mask grid | Sharp / 100 | Pixel-sharp / 100 | False green beeps / 100 | Wrong-target grabs / 100 | Median lock (ms) |"
    );
    let _ = writeln!(s, "|---|---|:---:|---|---:|---:|---:|---:|---:|");
    for row in r
        .mask_granularity_comparison
        .iter()
        .filter(|m| m.camera_id == "all")
    {
        let sc = &row.scorecard;
        let scope_lbl = if row.scope == "clutter_and_obstacles" {
            "Clutter & obstacles only"
        } else {
            "All 8 scenarios"
        };
        let _ = writeln!(
            s,
            "| {} | `{}` | {} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} |",
            scope_lbl,
            row.arm_id,
            if row.is_oracle { "yes" } else { "no" },
            row.granularity.plain_label(),
            sc.sharp_per_100,
            sc.pixel_sharp_per_100,
            sc.false_green_beeps_per_100,
            sc.wrong_target_grabs_per_100,
            sc.median_lock_ms
        );
    }

    // 5. Battery & power modes (per camera, best causal 4-stage system)
    let bat_arm = if r
        .by_camera_and_power_mode
        .iter()
        .any(|b| b.arm_id == r.best_causal_arm_id)
    {
        r.best_causal_arm_id.as_str()
    } else {
        ARM_UPGRADED_DA1BBD41
    };
    let _ = writeln!(
        s,
        "\n## 5. Battery & Idle-Preview Power Modes (`{bat_arm}`, 30 s Shot Cycle)\n"
    );
    let _ = writeln!(
        s,
        "| Camera | Power mode | Sharp / 100 | Active CPU (mJ) | Active motor (mJ) | Idle preview (mJ) | Total AF (mJ) | 5 s walk/pan (mW) | Base shots | Est. shots / charge | Shots lost |"
    );
    let _ = writeln!(s, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for row in r
        .by_camera_and_power_mode
        .iter()
        .filter(|b| b.arm_id == bat_arm)
    {
        let sc = &row.scorecard;
        let _ = writeln!(
            s,
            "| {} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {} | {:.0} | {:.1} | {:.2} |",
            row.camera_name,
            row.power_mode.plain_label(),
            sc.sharp_per_100,
            sc.active_cpu_mj_per_photo,
            sc.active_motor_mj_per_photo,
            sc.idle_preview_mj_per_photo,
            sc.total_energy_mj_per_photo,
            fmt_opt(sc.walk_whip_pan_5s_mw, 1),
            sc.cipa_baseline_shots,
            sc.est_shots_per_charge,
            sc.shots_lost_vs_cipa
        );
    }

    if !r.grmk_weight_receipts.is_empty() || r.stop18k_receipt.is_some() {
        let _ = writeln!(
            s,
            "\n## 5b. Compact On-Camera Model Memory, Speed & Energy Receipts (800 MHz Reference Core)\n"
        );
        let _ = writeln!(
            s,
            "| Model tier | Zero point | Weight size (KB) | Scratch RAM (KB) | Total RAM (KB) | Active ops (M) | Time / tick (ms) | Energy / tick on GR IV (mJ) | Checksum |"
        );
        let _ = writeln!(s, "|---|---:|---:|---:|---:|---:|---:|---:|---|");
        for w in &r.grmk_weight_receipts {
            let _ = writeln!(
                s,
                "| Mask & identity net `{}` (C={}, B={}, E={}) | {} | {:.1} | {:.1} | {:.1} | {:.3} | {:.2} | {:.3} | `{}` |",
                w.tier.slug(),
                w.channels,
                w.num_blocks,
                w.num_experts,
                w.zero_point,
                w.weight_bytes as f64 / 1024.0,
                w.scratch_bytes as f64 / 1024.0,
                w.sram_bytes as f64 / 1024.0,
                w.active_macs as f64 / 1e6,
                w.latency_ms_800mhz,
                w.energy_mj_gr4_tick,
                w.crc32_hex
            );
        }
        if let Some(ref st) = r.stop18k_receipt {
            let gr4_w = gr_af_core::profiles::RICOH_GR4.compute().active_power_mw * 1e-3;
            let sha_prefix = st.sha256.get(..10).unwrap_or(st.sha256.as_str());
            let _ = writeln!(
                s,
                "| Tiny stopping check (18 KB class) | 0 | {:.1} | 0.5 | {:.1} | {:.4} | {:.3} | {:.4} | `{}` |",
                st.weight_bytes as f64 / 1024.0,
                (st.weight_bytes as f64 / 1024.0) + 0.5,
                st.active_macs as f64 / 1e6,
                st.latency_ms_800mhz,
                st.latency_ms_800mhz * gr4_w,
                sha_prefix
            );
        }
    }

    // 6. Pitch-dark honest-abstain & brief-obstacle snap summary
    let _ = writeln!(
        s,
        "\n## 6. Pitch-Dark Honest Abstain (EV -6) & Brief-Obstacle Snap Check\n"
    );
    let _ = writeln!(
        s,
        "| System | Amber snap fallback (/ 100) | Red fail (/ 100) | Honest abstain on EV -6 (/ 100) | Snapped onto passing obstacle (/ 100) | Tracking drops (/ 100) |"
    );
    let _ = writeln!(s, "|---|---:|---:|---:|---:|---:|");
    for row in &r.overall_by_arm {
        let sc = &row.scorecard;
        let _ = writeln!(
            s,
            "| {} | {:.1} | {:.1} | {} | {} | {:.1} |",
            row.display_name,
            sc.snap_fallback_per_100,
            sc.failed_per_100,
            fmt_opt(sc.honest_abstain_per_100, 1),
            fmt_opt(sc.occluder_snaps_per_100, 1),
            sc.tracking_drops_per_100
        );
    }

    s
}
