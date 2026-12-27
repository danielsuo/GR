//! Transparent Hillclimb Composite Score (`[0, 100]`) and automated
//! `KEEP / DISCARD` non-regression gate (`--save-json` & `--compare`).
//!
//! Every term, weight, normalization scale, and hard guardrail is public,
//! deterministic, and serialized in the report so hillclimb iterations cannot
//! game aggregate scores by leaving losses unresolved, failing to settle,
//! regressing a single scenario or camera, draining battery, or violating
//! actuator/duty/thermal safety.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::report::{TrackingBenchReport, TrackingScorecard};
use super::world::MAX_THERMAL_DUTY_PCT;
use super::{ARM_STOCK_BASELINE, ARM_STOCK_REPRO, TRACKING_BENCH_SCHEMA_VERSION};

/// Normalization scales converting physical metrics into `[0, 100]` utilities.
pub const SETTLE_P50_CAP_MS: f64 = 400.0;
pub const SETTLE_P95_CAP_MS: f64 = 700.0;
pub const ID_P50_CAP_MS: f64 = 150.0;
pub const RELOCK_P50_CAP_MS: f64 = 400.0;
pub const SWAPS_PER_100_CAP: f64 = 100.0;
pub const TAP_DRIFT_P95_CAP_PX: f64 = 40.0;

/// Public additive weights of the Hillclimb Composite Score (sum = `1.00`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CompositeWeights {
    pub sharp_pct: f64,
    pub held_pct: f64,
    pub settle_ms_p50: f64,
    pub settle_ms_p95: f64,
    pub id_ms_p50: f64,
    pub relock_ms_p50: f64,
    pub swaps_per_100: f64,
    pub tap_drift_px_p95: f64,
    pub flat_false_lock_pct: f64,
}

impl CompositeWeights {
    pub const CANONICAL: Self = Self {
        sharp_pct: 0.24,
        held_pct: 0.18,
        settle_ms_p50: 0.12,
        settle_ms_p95: 0.08,
        id_ms_p50: 0.07,
        relock_ms_p50: 0.10,
        swaps_per_100: 0.09,
        tap_drift_px_p95: 0.06,
        flat_false_lock_pct: 0.06,
    };
}

impl Default for CompositeWeights {
    fn default() -> Self {
        Self::CANONICAL
    }
}

/// Per-component `[0, 100]` utility breakdown and weighted total (`[0, 100]`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CompositeBreakdown {
    pub sharp_utility: f64,
    pub held_utility: f64,
    pub settle_p50_utility: f64,
    pub settle_p95_utility: f64,
    pub id_p50_utility: f64,
    pub relock_p50_utility: f64,
    pub swaps_utility: f64,
    pub tap_drift_utility: f64,
    pub flat_false_lock_utility: f64,
    pub composite_score: f64,
}

#[inline]
fn bounded_cost_utility(val: f64, cap: f64) -> f64 {
    if !val.is_finite() || cap <= 0.0 {
        return 0.0;
    }
    (100.0 * (1.0 - (val.max(0.0) / cap))).clamp(0.0, 100.0)
}

#[inline]
fn weights_equal(a: &CompositeWeights, b: &CompositeWeights) -> bool {
    [
        (a.sharp_pct, b.sharp_pct),
        (a.held_pct, b.held_pct),
        (a.settle_ms_p50, b.settle_ms_p50),
        (a.settle_ms_p95, b.settle_ms_p95),
        (a.id_ms_p50, b.id_ms_p50),
        (a.relock_ms_p50, b.relock_ms_p50),
        (a.swaps_per_100, b.swaps_per_100),
        (a.tap_drift_px_p95, b.tap_drift_px_p95),
        (a.flat_false_lock_pct, b.flat_false_lock_pct),
    ]
    .iter()
    .all(|(x, y)| x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-12)
}

/// Computes the transparent `[0, 100]` composite score for `sc`.
///
/// Strict anti-gaming monotonicity guarantees:
/// - `id_p50_utility`, `settle_p50_utility`, `settle_p95_utility`, and
///   `relock_p50_utility` evaluate the cap-clamped, miss-imputed quantiles
///   (`imputed_*_ms_p*`, where every unidentified trial, unsettled trial, or
///   unresolved loss is padded at the term's cap before quantile selection)
///   AND multiply by `(1 - miss_pct / 100)`. Aborting a slow focus attempt or
///   permanently dropping a slow re-lock shifts `min(t_k, CAP) -> CAP` and
///   strictly lowers `ok_frac`, so selective non-settle or permanent drop can
///   never increase any utility term.
/// - Zero drops and zero swaps earn `100.0 * (1 - unidentified_pct / 100)`, so
///   a blind controller that never identifies the target earns `0.0` rather
///   than a spurious zero-drop bonus.
/// - On per-scenario slices where an optional domain metric is absent (e.g.
///   `flat_false_lock_pct` on non-flat scenarios), only active terms contribute
///   and their weights are renormalized cleanly to `1.0`.
pub fn compute_composite(sc: &TrackingScorecard, w: &CompositeWeights) -> CompositeBreakdown {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    let mut add = |weight: f64, util: f64| {
        let u = util.clamp(0.0, 100.0);
        num += weight * u;
        den += weight;
        u
    };

    let has_focusable = sc.focusable_trials > 0;
    let sharp_utility = if has_focusable {
        add(w.sharp_pct, sc.sharp_pct)
    } else {
        100.0
    };
    let held_utility = if has_focusable {
        add(w.held_pct, sc.held_pct)
    } else {
        100.0
    };

    let settle_ok = (1.0 - sc.unsettled_pct.clamp(0.0, 100.0) / 100.0).clamp(0.0, 1.0);
    let settle_p50_utility = if has_focusable {
        let raw = sc
            .imputed_settle_ms_p50
            .map_or(0.0, |ms| bounded_cost_utility(ms, SETTLE_P50_CAP_MS));
        add(w.settle_ms_p50, settle_ok * raw)
    } else {
        100.0
    };
    let settle_p95_utility = if has_focusable {
        let raw = sc
            .imputed_settle_ms_p95
            .map_or(0.0, |ms| bounded_cost_utility(ms, SETTLE_P95_CAP_MS));
        add(w.settle_ms_p95, settle_ok * raw)
    } else {
        100.0
    };

    let id_ok = (1.0 - sc.unidentified_pct.clamp(0.0, 100.0) / 100.0).clamp(0.0, 1.0);
    let id_p50_utility = if has_focusable {
        let raw = sc
            .imputed_id_ms_p50
            .map_or(0.0, |ms| bounded_cost_utility(ms, ID_P50_CAP_MS));
        add(w.id_ms_p50, id_ok * raw)
    } else {
        100.0
    };

    let relock_p50_utility = if has_focusable {
        let util = if sc.total_drops == 0 && sc.total_swaps == 0 {
            100.0 * id_ok
        } else {
            let resolved_frac =
                (1.0 - sc.unresolved_loss_rate.clamp(0.0, 100.0) / 100.0).clamp(0.0, 1.0);
            // Scale by `id_ok * resolved_frac` and 0.95 ceiling so 0 drops strictly beats
            // any >= 1 drop at every identification rate `id_ok` in `(0, 1]`.
            let speed = sc
                .imputed_relock_ms_p50
                .map_or(0.0, |ms| 0.95 * bounded_cost_utility(ms, RELOCK_P50_CAP_MS));
            id_ok * resolved_frac * speed
        };
        add(w.relock_ms_p50, util)
    } else {
        100.0
    };

    let swaps_utility = if has_focusable {
        add(
            w.swaps_per_100,
            bounded_cost_utility(sc.swaps_per_100, SWAPS_PER_100_CAP),
        )
    } else {
        100.0
    };

    let tap_drift_utility = match sc.tap_drift_px_p95 {
        Some(px) => add(
            w.tap_drift_px_p95,
            bounded_cost_utility(px, TAP_DRIFT_P95_CAP_PX),
        ),
        None => 100.0,
    };

    let flat_false_lock_utility = match sc.flat_false_lock_pct {
        Some(pct) => add(w.flat_false_lock_pct, (100.0 - pct).clamp(0.0, 100.0)),
        None => 100.0,
    };

    let composite_score = if den > 0.0 {
        (num / den).clamp(0.0, 100.0)
    } else {
        0.0
    };

    CompositeBreakdown {
        sharp_utility,
        held_utility,
        settle_p50_utility,
        settle_p95_utility,
        id_p50_utility,
        relock_p50_utility,
        swaps_utility,
        tap_drift_utility,
        flat_false_lock_utility,
        composite_score,
    }
}

/// Automated hillclimb decision returned by [`compare_reports`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum GateVerdict {
    Keep,
    Discard,
}

impl GateVerdict {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Keep => "KEEP",
            Self::Discard => "DISCARD",
        }
    }

    #[inline]
    pub const fn is_keep(self) -> bool {
        matches!(self, Self::Keep)
    }
}

/// Configurable non-regression thresholds for `--compare <baseline.json>`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HillclimbGatePolicy {
    /// Minimum required gain on primary arm `composite_score` (`+0.15` pts default).
    pub min_composite_gain: f64,
    /// Maximum allowed per-scenario composite regression (`1.50` pts default).
    pub max_scenario_composite_drop: f64,
    /// Maximum allowed per-scenario `sharp_pct` regression (`3.0` pp default).
    pub max_scenario_sharp_drop_pct: f64,
    /// Maximum allowed per-camera composite regression (`1.50` pts default).
    pub max_camera_composite_drop: f64,
    /// Maximum allowed aggregate `shots_per_charge` reduction (`3.0%` default).
    pub max_shots_regression_pct: f64,
    /// Maximum allowed aggregate `energy_mj_per_sec` increase (`15.0%` default).
    pub max_energy_increase_pct: f64,
    /// Hard preview motor rolling-10s duty ceiling (`2.5%`).
    pub max_preview_duty_pct: f64,
    /// Hard actuator/voice-coil thermal duty ceiling (`85.0%`).
    pub max_thermal_duty_pct: f64,
    /// Maximum allowed `flat_false_lock_pct` regression (`1.0` pp default).
    pub max_flat_false_lock_increase_pct: f64,
    /// Maximum allowed `swaps_per_100` regression (`2.0` per 100 default).
    pub max_swaps_increase_per_100: f64,
    /// Maximum allowed `tap_drift_px_p95` regression (`1.5` px default).
    pub max_tap_drift_increase_px: f64,
}

impl Default for HillclimbGatePolicy {
    fn default() -> Self {
        Self {
            min_composite_gain: 0.15,
            max_scenario_composite_drop: 1.50,
            max_scenario_sharp_drop_pct: 3.0,
            max_camera_composite_drop: 1.50,
            max_shots_regression_pct: 3.0,
            max_energy_increase_pct: 15.0,
            max_preview_duty_pct: 2.5,
            max_thermal_duty_pct: MAX_THERMAL_DUTY_PCT,
            max_flat_false_lock_increase_pct: 1.0,
            max_swaps_increase_per_100: 2.0,
            max_tap_drift_increase_px: 1.5,
        }
    }
}

/// One named pass/fail check evaluated by [`compare_reports`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuardrailCheck {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

/// Before/after delta row for one per-camera or per-scenario slice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SliceDeltaRow {
    pub key: String,
    pub baseline_composite: f64,
    pub candidate_composite: f64,
    pub delta_composite: f64,
    pub delta_sharp_pct: f64,
    pub delta_held_pct: f64,
    pub delta_id_ms_p50: Option<f64>,
    pub delta_settle_ms_p50: Option<f64>,
    pub delta_relock_ms_p50: Option<f64>,
    pub delta_swaps_per_100: f64,
    pub candidate_vs_stock_composite: Option<f64>,
    #[serde(default)]
    pub candidate_vs_stock_repro_composite: Option<f64>,
    pub candidate_safety_violations: u32,
    pub regressed_beyond_floor: bool,
}

/// Cross-arm delta summary (stock, modular, whole-system, GRMK, oracle).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmComparisonRow {
    pub arm_id: String,
    pub is_oracle: bool,
    pub baseline_composite: Option<f64>,
    pub candidate_composite: f64,
    pub delta_composite: Option<f64>,
    pub delta_vs_stock: f64,
    #[serde(default)]
    pub delta_vs_stock_repro: Option<f64>,
    pub sharp_pct: f64,
    pub held_pct: f64,
    pub settle_ms_p50: Option<f64>,
    pub safety_violations: u32,
}

/// Full structured `--compare` verdict and delta table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComparisonReport {
    pub verdict: GateVerdict,
    pub primary_arm: String,
    pub baseline_composite: f64,
    pub candidate_composite: f64,
    pub delta_composite: f64,
    pub delta_sharp_pct: f64,
    pub delta_held_pct: f64,
    pub delta_id_ms_p50: Option<f64>,
    pub delta_settle_ms_p50: Option<f64>,
    pub delta_settle_ms_p95: Option<f64>,
    pub delta_relock_ms_p50: Option<f64>,
    pub delta_swaps_per_100: f64,
    pub delta_tap_drift_px_p95: Option<f64>,
    pub delta_flat_false_lock_pct: Option<f64>,
    pub delta_energy_mj_per_sec: f64,
    pub delta_shots_per_charge: f64,
    pub candidate_vs_stock_composite: Option<f64>,
    #[serde(default)]
    pub candidate_vs_stock_repro_composite: Option<f64>,
    /// Diagnostic check: `Some(true)` when `primary_arm` beats aggregate `stock_repro`
    /// composite score (kept non-blocking so hillclimbing can still `KEEP` genuine
    /// gains on slices where faithful stock currently leads).
    #[serde(default)]
    pub beats_faithful_stock: Option<bool>,
    pub headroom_to_oracle_composite: Option<f64>,
    pub arm_rows: Vec<ArmComparisonRow>,
    pub per_camera: Vec<SliceDeltaRow>,
    pub per_scenario: Vec<SliceDeltaRow>,
    pub guardrails: Vec<GuardrailCheck>,
    pub failure_reasons: Vec<String>,
}

#[inline]
fn opt_delta(base: Option<f64>, cand: Option<f64>) -> Option<f64> {
    match (base, cand) {
        (Some(b), Some(c)) => Some(c - b),
        _ => None,
    }
}

/// Compares a candidate [`TrackingBenchReport`] against a saved `baseline` on
/// `primary_arm` (default [`super::ARM_WHOLE_SYSTEM`]) and returns `KEEP` iff the
/// composite improves by at least `policy.min_composite_gain` with zero hard
/// guardrail or per-scenario/per-camera floor violations.
pub fn compare_reports(
    baseline: &TrackingBenchReport,
    candidate: &TrackingBenchReport,
    primary_arm: &str,
    policy: &HillclimbGatePolicy,
) -> ComparisonReport {
    let mut guardrails = Vec::new();
    let mut failures = Vec::new();
    let mut record = |name: &str, passed: bool, detail: String| {
        if !passed {
            failures.push(format!("{name}: {detail}"));
        }
        guardrails.push(GuardrailCheck {
            name: name.to_owned(),
            passed,
            detail,
        });
    };

    // 1. Strict suite, config, & provenance compatibility (prevents comparing mismatched
    //    `scene_source`, `seed`, `trials_per_scenario`, `domain_randomization`, `ambient_temp_c`,
    //    `axial_shift`, `split_lock_sha256`, `scene_ids_sha256`, or `composite_weights`).
    let mut mismatch: Vec<&'static str> = Vec::new();
    if baseline.schema_version != TRACKING_BENCH_SCHEMA_VERSION
        || candidate.schema_version != TRACKING_BENCH_SCHEMA_VERSION
    {
        mismatch.push("schema_version");
    }
    if baseline.split != candidate.split {
        mismatch.push("split");
    }
    if baseline.camera_ids != candidate.camera_ids {
        mismatch.push("camera_ids");
    }
    if baseline.scenario_slugs != candidate.scenario_slugs {
        mismatch.push("scenario_slugs");
    }
    if baseline.scene_source != candidate.scene_source {
        mismatch.push("scene_source");
    }
    if baseline.seed != candidate.seed {
        mismatch.push("seed");
    }
    if baseline.trials_per_scenario != candidate.trials_per_scenario {
        mismatch.push("trials_per_scenario");
    }
    if baseline.domain_randomization != candidate.domain_randomization {
        mismatch.push("domain_randomization");
    }
    if !baseline.ambient_temp_c.is_finite()
        || !candidate.ambient_temp_c.is_finite()
        || (baseline.ambient_temp_c - candidate.ambient_temp_c).abs() > 1e-9
    {
        mismatch.push("ambient_temp_c");
    }
    if baseline.axial_shift != candidate.axial_shift {
        mismatch.push("axial_shift");
    }
    if baseline.verified_profiles != candidate.verified_profiles {
        mismatch.push("verified_profiles");
    }
    if baseline.fuji_afc_set != candidate.fuji_afc_set {
        mismatch.push("fuji_afc_set");
    }
    if baseline.split_lock_sha256 != candidate.split_lock_sha256 {
        mismatch.push("split_lock_sha256");
    }
    if baseline.scene_ids_sha256 != candidate.scene_ids_sha256 {
        mismatch.push("scene_ids_sha256");
    }
    if !weights_equal(&baseline.composite_weights, &candidate.composite_weights) {
        mismatch.push("composite_weights");
    }
    let compat = mismatch.is_empty();
    record(
        "suite_compatibility",
        compat,
        if compat {
            format!(
                "split={}, source={}, seed={}, trials={}, dr={}, temp={:.1}C, axial={:?}, verified={}, fuji={:?}, cams={}, scens={}",
                candidate.split.manifest_token(),
                candidate.scene_source,
                candidate.seed,
                candidate.trials_per_scenario,
                candidate.domain_randomization,
                candidate.ambient_temp_c,
                candidate.axial_shift,
                candidate.verified_profiles,
                candidate.fuji_afc_set,
                candidate.camera_ids.len(),
                candidate.scenario_slugs.len()
            )
        } else {
            format!("mismatched [{}]", mismatch.join(", "))
        },
    );

    let holdout_clean = candidate.split != gr_sim_world::DatasetSplit::LockedHoldout
        && candidate.holdout_files_touched == 0
        && baseline.holdout_files_touched == 0;
    record(
        "holdout_untouched",
        holdout_clean,
        format!(
            "split={}, holdout_files_touched={}",
            candidate.split.manifest_token(),
            candidate.holdout_files_touched
        ),
    );

    let base_arm = baseline.arm_scorecard(primary_arm);
    let cand_arm = candidate.arm_scorecard(primary_arm);
    let (Some(base_sc), Some(cand_sc)) = (base_arm, cand_arm) else {
        record(
            "primary_arm_present",
            false,
            format!("missing primary arm '{primary_arm}' in baseline or candidate"),
        );
        return ComparisonReport {
            verdict: GateVerdict::Discard,
            primary_arm: primary_arm.to_owned(),
            baseline_composite: 0.0,
            candidate_composite: 0.0,
            delta_composite: 0.0,
            delta_sharp_pct: 0.0,
            delta_held_pct: 0.0,
            delta_id_ms_p50: None,
            delta_settle_ms_p50: None,
            delta_settle_ms_p95: None,
            delta_relock_ms_p50: None,
            delta_swaps_per_100: 0.0,
            delta_tap_drift_px_p95: None,
            delta_flat_false_lock_pct: None,
            delta_energy_mj_per_sec: 0.0,
            delta_shots_per_charge: 0.0,
            candidate_vs_stock_composite: None,
            candidate_vs_stock_repro_composite: None,
            beats_faithful_stock: None,
            headroom_to_oracle_composite: None,
            arm_rows: Vec::new(),
            per_camera: Vec::new(),
            per_scenario: Vec::new(),
            guardrails,
            failure_reasons: failures,
        };
    };

    // 2. Hard zero safety/slew/duty/thermal violations on `primary_arm` (diagnostic
    //    `stock_baseline` / modular ablation thermal violations are reported separately in
    //    `arm_rows` without masking or falsely failing `primary_arm`).
    let cand_viol = cand_sc
        .safety_violations
        .saturating_add(cand_sc.slew_violations)
        .saturating_add(cand_sc.duty_violations)
        .saturating_add(cand_sc.thermal_violations);
    record(
        "zero_safety_violations",
        cand_viol == 0,
        format!(
            "safety={}, slew={}, duty={}, thermal={}",
            cand_sc.safety_violations,
            cand_sc.slew_violations,
            cand_sc.duty_violations,
            cand_sc.thermal_violations
        ),
    );

    // 3. Preview duty, thermal, and battery/energy caps.
    record(
        "preview_duty_cap",
        cand_sc.max_preview_duty_pct <= policy.max_preview_duty_pct + 1e-6,
        format!(
            "{:.2}% <= {:.2}%",
            cand_sc.max_preview_duty_pct, policy.max_preview_duty_pct
        ),
    );
    record(
        "thermal_duty_cap",
        cand_sc.max_thermal_duty_pct <= policy.max_thermal_duty_pct + 1e-6,
        format!(
            "{:.2}% <= {:.2}%",
            cand_sc.max_thermal_duty_pct, policy.max_thermal_duty_pct
        ),
    );

    let shots_drop_pct = if base_sc.shots_per_charge > 1e-6 {
        100.0 * (base_sc.shots_per_charge - cand_sc.shots_per_charge) / base_sc.shots_per_charge
    } else {
        0.0
    };
    record(
        "battery_shots_floor",
        cand_sc.shots_per_charge > 0.0 && shots_drop_pct <= policy.max_shots_regression_pct + 1e-6,
        format!(
            "{:.1} -> {:.1} shots ({:+.2}%, max drop {:.2}%)",
            base_sc.shots_per_charge,
            cand_sc.shots_per_charge,
            -shots_drop_pct,
            policy.max_shots_regression_pct
        ),
    );

    let energy_inc_pct = if base_sc.energy_mj_per_sec > 1.0 {
        100.0 * (cand_sc.energy_mj_per_sec - base_sc.energy_mj_per_sec) / base_sc.energy_mj_per_sec
    } else {
        (cand_sc.energy_mj_per_sec - base_sc.energy_mj_per_sec).max(0.0)
    };
    record(
        "energy_rate_cap",
        energy_inc_pct <= policy.max_energy_increase_pct + 1e-6,
        format!(
            "{:.2} -> {:.2} mJ/s ({:+.2}%, max + {:.2}%)",
            base_sc.energy_mj_per_sec,
            cand_sc.energy_mj_per_sec,
            energy_inc_pct,
            policy.max_energy_increase_pct
        ),
    );

    // 4. Tail-risk guardrails (swaps, tap drift, flat false locks, outperforms stock).
    let d_swaps = cand_sc.swaps_per_100 - base_sc.swaps_per_100;
    record(
        "swaps_non_regression",
        d_swaps <= policy.max_swaps_increase_per_100 + 1e-6,
        format!(
            "{:.2} -> {:.2} /100 ({:+.2}, max +{:.2})",
            base_sc.swaps_per_100,
            cand_sc.swaps_per_100,
            d_swaps,
            policy.max_swaps_increase_per_100
        ),
    );

    let d_drift = opt_delta(base_sc.tap_drift_px_p95, cand_sc.tap_drift_px_p95);
    if let Some(dd) = d_drift {
        record(
            "tap_drift_non_regression",
            dd <= policy.max_tap_drift_increase_px + 1e-6,
            format!(
                "delta={dd:+.2} px (max +{:.2} px)",
                policy.max_tap_drift_increase_px
            ),
        );
    }

    let d_flat = opt_delta(base_sc.flat_false_lock_pct, cand_sc.flat_false_lock_pct);
    if let Some(df) = d_flat {
        record(
            "flat_false_lock_non_regression",
            df <= policy.max_flat_false_lock_increase_pct + 1e-6,
            format!(
                "delta={df:+.2} pp (max +{:.2} pp)",
                policy.max_flat_false_lock_increase_pct
            ),
        );
    }

    let stock_sc = candidate.arm_scorecard(ARM_STOCK_BASELINE);
    let cand_vs_stock = stock_sc.map(|s| cand_sc.composite_score - s.composite_score);
    if let Some(vs_stock) = cand_vs_stock {
        if primary_arm != ARM_STOCK_BASELINE {
            record(
                "beats_stock_baseline",
                vs_stock > 0.0,
                format!("candidate - stock = {vs_stock:+.2} composite pts"),
            );
        }
    }

    let stock_repro_sc = candidate.arm_scorecard(ARM_STOCK_REPRO);
    let cand_vs_stock_repro = stock_repro_sc.map(|s| cand_sc.composite_score - s.composite_score);
    let beats_faithful_stock = cand_vs_stock_repro.map(|d| d > 0.0);

    // 5. Per-camera and per-scenario regression floors.
    let base_cam: BTreeMap<&str, &TrackingScorecard> = baseline
        .per_camera
        .iter()
        .filter(|r| r.arm_id == primary_arm)
        .map(|r| (r.camera_id.as_str(), &r.scorecard))
        .collect();
    let stock_cam: BTreeMap<&str, f64> = candidate
        .per_camera
        .iter()
        .filter(|r| r.arm_id == ARM_STOCK_BASELINE)
        .map(|r| (r.camera_id.as_str(), r.scorecard.composite_score))
        .collect();
    let repro_cam: BTreeMap<&str, f64> = candidate
        .per_camera
        .iter()
        .filter(|r| r.arm_id == ARM_STOCK_REPRO)
        .map(|r| (r.camera_id.as_str(), r.scorecard.composite_score))
        .collect();
    let mut per_camera = Vec::new();
    let mut worst_cam: Option<(String, f64, u32)> = None;
    for row in candidate
        .per_camera
        .iter()
        .filter(|r| r.arm_id == primary_arm)
    {
        if let Some(bsc) = base_cam.get(row.camera_id.as_str()) {
            let csc = &row.scorecard;
            let dc = csc.composite_score - bsc.composite_score;
            let bad = dc < -policy.max_camera_composite_drop - 1e-6 || csc.safety_violations > 0;
            if bad && worst_cam.as_ref().is_none_or(|(_, w, _)| dc < *w) {
                worst_cam = Some((row.camera_id.clone(), dc, csc.safety_violations));
            }
            per_camera.push(SliceDeltaRow {
                key: row.camera_id.clone(),
                baseline_composite: bsc.composite_score,
                candidate_composite: csc.composite_score,
                delta_composite: dc,
                delta_sharp_pct: csc.sharp_pct - bsc.sharp_pct,
                delta_held_pct: csc.held_pct - bsc.held_pct,
                delta_id_ms_p50: opt_delta(bsc.id_ms_p50, csc.id_ms_p50),
                delta_settle_ms_p50: opt_delta(bsc.settle_ms_p50, csc.settle_ms_p50),
                delta_relock_ms_p50: opt_delta(bsc.relock_ms_p50, csc.relock_ms_p50),
                delta_swaps_per_100: csc.swaps_per_100 - bsc.swaps_per_100,
                candidate_vs_stock_composite: stock_cam
                    .get(row.camera_id.as_str())
                    .map(|s| csc.composite_score - s),
                candidate_vs_stock_repro_composite: repro_cam
                    .get(row.camera_id.as_str())
                    .map(|s| csc.composite_score - s),
                candidate_safety_violations: csc.safety_violations,
                regressed_beyond_floor: bad,
            });
        }
    }
    let expected_cams = baseline.camera_ids.len();
    let cam_rows_complete = per_camera.len() == expected_cams
        && baseline
            .camera_ids
            .iter()
            .all(|cid| per_camera.iter().any(|r| &r.key == cid));
    record(
        "per_camera_regression_floor",
        cam_rows_complete && worst_cam.is_none(),
        if !cam_rows_complete {
            format!(
                "incomplete per_camera slices: matched {} of {} expected cameras",
                per_camera.len(),
                expected_cams
            )
        } else if let Some((cid, dc, viol)) = worst_cam {
            if dc >= -policy.max_camera_composite_drop - 1e-6 && viol > 0 {
                format!("camera '{cid}' had {viol} safety violation(s) (delta {dc:+.2} pts)")
            } else {
                format!(
                    "camera '{cid}' dropped {dc:+.2} pts (floor -{:.2}, safety={viol})",
                    policy.max_camera_composite_drop
                )
            }
        } else {
            format!(
                "all {} cameras >= -{:.2} pts",
                per_camera.len(),
                policy.max_camera_composite_drop
            )
        },
    );

    let base_scen: BTreeMap<&str, &TrackingScorecard> = baseline
        .per_scenario
        .iter()
        .filter(|r| r.arm_id == primary_arm)
        .map(|r| (r.scenario.slug(), &r.scorecard))
        .collect();
    let stock_scen: BTreeMap<&str, f64> = candidate
        .per_scenario
        .iter()
        .filter(|r| r.arm_id == ARM_STOCK_BASELINE)
        .map(|r| (r.scenario.slug(), r.scorecard.composite_score))
        .collect();
    let repro_scen: BTreeMap<&str, f64> = candidate
        .per_scenario
        .iter()
        .filter(|r| r.arm_id == ARM_STOCK_REPRO)
        .map(|r| (r.scenario.slug(), r.scorecard.composite_score))
        .collect();
    let mut per_scenario = Vec::new();
    let mut worst_scen: Option<(String, String)> = None;
    for row in candidate
        .per_scenario
        .iter()
        .filter(|r| r.arm_id == primary_arm)
    {
        let slug = row.scenario.slug();
        if let Some(bsc) = base_scen.get(slug) {
            let csc = &row.scorecard;
            let dc = csc.composite_score - bsc.composite_score;
            let ds = csc.sharp_pct - bsc.sharp_pct;
            let bad = dc < -policy.max_scenario_composite_drop - 1e-6
                || ds < -policy.max_scenario_sharp_drop_pct - 1e-6
                || csc.safety_violations > 0;
            if bad && worst_scen.is_none() {
                worst_scen = Some((
                    slug.to_owned(),
                    format!(
                        "d_comp={dc:+.2}, d_sharp={ds:+.2} pp, viol={}",
                        csc.safety_violations
                    ),
                ));
            }
            per_scenario.push(SliceDeltaRow {
                key: slug.to_owned(),
                baseline_composite: bsc.composite_score,
                candidate_composite: csc.composite_score,
                delta_composite: dc,
                delta_sharp_pct: ds,
                delta_held_pct: csc.held_pct - bsc.held_pct,
                delta_id_ms_p50: opt_delta(bsc.id_ms_p50, csc.id_ms_p50),
                delta_settle_ms_p50: opt_delta(bsc.settle_ms_p50, csc.settle_ms_p50),
                delta_relock_ms_p50: opt_delta(bsc.relock_ms_p50, csc.relock_ms_p50),
                delta_swaps_per_100: csc.swaps_per_100 - bsc.swaps_per_100,
                candidate_vs_stock_composite: stock_scen.get(slug).map(|s| csc.composite_score - s),
                candidate_vs_stock_repro_composite: repro_scen
                    .get(slug)
                    .map(|s| csc.composite_score - s),
                candidate_safety_violations: csc.safety_violations,
                regressed_beyond_floor: bad,
            });
        }
    }
    let expected_scens = baseline.scenario_slugs.len();
    let scen_rows_complete = per_scenario.len() == expected_scens
        && baseline
            .scenario_slugs
            .iter()
            .all(|sid| per_scenario.iter().any(|r| &r.key == sid));
    record(
        "per_scenario_regression_floor",
        scen_rows_complete && worst_scen.is_none(),
        if !scen_rows_complete {
            format!(
                "incomplete per_scenario slices: matched {} of {} expected scenarios",
                per_scenario.len(),
                expected_scens
            )
        } else if let Some((sid, why)) = worst_scen {
            format!("scenario '{sid}' regressed ({why})")
        } else {
            format!(
                "all {} scenarios >= -{:.2} pts & >= -{:.1} pp sharp",
                per_scenario.len(),
                policy.max_scenario_composite_drop,
                policy.max_scenario_sharp_drop_pct
            )
        },
    );

    // 6. Net composite improvement gate.
    let delta_composite = cand_sc.composite_score - base_sc.composite_score;
    record(
        "composite_improvement",
        delta_composite >= policy.min_composite_gain - 1e-9,
        format!(
            "{:.2} -> {:.2} ({:+.2} pts, need >= {:+.2})",
            base_sc.composite_score,
            cand_sc.composite_score,
            delta_composite,
            policy.min_composite_gain
        ),
    );

    // 7. Cross-arm summary (stock vs modular vs whole-system vs GRMK vs oracle).
    let stock_comp = stock_sc.map_or(0.0, |s| s.composite_score);
    let arm_rows = candidate
        .arms
        .iter()
        .map(|a| {
            let b = baseline.arm_scorecard(&a.arm.id).map(|s| s.composite_score);
            ArmComparisonRow {
                arm_id: a.arm.id.clone(),
                is_oracle: a.arm.is_oracle,
                baseline_composite: b,
                candidate_composite: a.overall.composite_score,
                delta_composite: b.map(|bv| a.overall.composite_score - bv),
                delta_vs_stock: a.overall.composite_score - stock_comp,
                delta_vs_stock_repro: stock_repro_sc
                    .map(|s| a.overall.composite_score - s.composite_score),
                sharp_pct: a.overall.sharp_pct,
                held_pct: a.overall.held_pct,
                settle_ms_p50: a.overall.settle_ms_p50,
                safety_violations: a.overall.safety_violations,
            }
        })
        .collect();

    let headroom = candidate
        .arm_scorecard(super::ARM_ORACLE_CEILING)
        .map(|o| (o.composite_score - cand_sc.composite_score).max(0.0));

    let verdict = if failures.is_empty() {
        GateVerdict::Keep
    } else {
        GateVerdict::Discard
    };

    ComparisonReport {
        verdict,
        primary_arm: primary_arm.to_owned(),
        baseline_composite: base_sc.composite_score,
        candidate_composite: cand_sc.composite_score,
        delta_composite,
        delta_sharp_pct: cand_sc.sharp_pct - base_sc.sharp_pct,
        delta_held_pct: cand_sc.held_pct - base_sc.held_pct,
        delta_id_ms_p50: opt_delta(base_sc.id_ms_p50, cand_sc.id_ms_p50),
        delta_settle_ms_p50: opt_delta(base_sc.settle_ms_p50, cand_sc.settle_ms_p50),
        delta_settle_ms_p95: opt_delta(base_sc.settle_ms_p95, cand_sc.settle_ms_p95),
        delta_relock_ms_p50: opt_delta(base_sc.relock_ms_p50, cand_sc.relock_ms_p50),
        delta_swaps_per_100: d_swaps,
        delta_tap_drift_px_p95: d_drift,
        delta_flat_false_lock_pct: d_flat,
        delta_energy_mj_per_sec: cand_sc.energy_mj_per_sec - base_sc.energy_mj_per_sec,
        delta_shots_per_charge: cand_sc.shots_per_charge - base_sc.shots_per_charge,
        candidate_vs_stock_composite: cand_vs_stock,
        candidate_vs_stock_repro_composite: cand_vs_stock_repro,
        beats_faithful_stock,
        headroom_to_oracle_composite: headroom,
        arm_rows,
        per_camera,
        per_scenario,
        guardrails,
        failure_reasons: failures,
    }
}

fn fmt_opt_d(v: Option<f64>) -> String {
    match v {
        Some(x) => format!("{x:+6.1}"),
        None => "     -".to_owned(),
    }
}

/// Renders a concise terminal delta table and final `KEEP` / `DISCARD` banner.
pub fn format_comparison_table(cmp: &ComparisonReport) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "\n=== AF Hillclimb Gate ({}) -> {} | Composite {:.2} -> {:.2} ({:+.2} pts) ===",
        cmp.primary_arm,
        cmp.verdict.as_str(),
        cmp.baseline_composite,
        cmp.candidate_composite,
        cmp.delta_composite
    );
    let _ = writeln!(
        s,
        "Overall deltas: Sharp {:+.2} pp | Held {:+.2} pp | ID p50 {} ms | Settle p50/p95 {}/{} ms | Relock p50 {} ms | Swaps {:+.2}/100 | Drift {} px | FlatFL {} pp | Power {:+.2} mJ/s | Shots {:+.1}",
        cmp.delta_sharp_pct,
        cmp.delta_held_pct,
        fmt_opt_d(cmp.delta_id_ms_p50),
        fmt_opt_d(cmp.delta_settle_ms_p50),
        fmt_opt_d(cmp.delta_settle_ms_p95),
        fmt_opt_d(cmp.delta_relock_ms_p50),
        cmp.delta_swaps_per_100,
        fmt_opt_d(cmp.delta_tap_drift_px_p95),
        fmt_opt_d(cmp.delta_flat_false_lock_pct),
        cmp.delta_energy_mj_per_sec,
        cmp.delta_shots_per_charge,
    );
    if !cmp.arm_rows.is_empty() {
        let _ = writeln!(s, "\nArms (stock vs modular/whole-system vs oracle):");
        let _ = writeln!(
            s,
            "  {:<26} {:>7} {:>7} {:>8} {:>8} {:>7} {:>7} {:>5}",
            "Arm", "Comp", "dBase", "vsStock", "vsRepro", "Sharp%", "Held%", "Viol"
        );
        for a in &cmp.arm_rows {
            let tag = if a.is_oracle { " [oracle]" } else { "" };
            let _ = writeln!(
                s,
                "  {:<26} {:>7.2} {:>7} {:>+8.2} {:>8} {:>6.1}% {:>6.1}% {:>5}",
                format!("{}{tag}", a.arm_id),
                a.candidate_composite,
                fmt_opt_d(a.delta_composite),
                a.delta_vs_stock,
                fmt_opt_d(a.delta_vs_stock_repro),
                a.sharp_pct,
                a.held_pct,
                a.safety_violations
            );
        }
    }
    if !cmp.per_camera.is_empty() {
        let _ = writeln!(s, "\nPer-Camera Deltas ({}):", cmp.primary_arm);
        let _ = writeln!(
            s,
            "  {:<26} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>8} {:>8} {:>4}",
            "Camera",
            "Base",
            "Cand",
            "dComp",
            "dSharp",
            "dHeld",
            "dSet50",
            "vsStock",
            "vsRepro",
            "Gate"
        );
        for r in &cmp.per_camera {
            let _ = writeln!(
                s,
                "  {:<26} {:>7.2} {:>7.2} {:>+7.2} {:>+7.2} {:>+7.2} {:>7} {:>8} {:>8} {:>4}",
                r.key,
                r.baseline_composite,
                r.candidate_composite,
                r.delta_composite,
                r.delta_sharp_pct,
                r.delta_held_pct,
                fmt_opt_d(r.delta_settle_ms_p50),
                fmt_opt_d(r.candidate_vs_stock_composite),
                fmt_opt_d(r.candidate_vs_stock_repro_composite),
                if r.regressed_beyond_floor {
                    "FAIL"
                } else {
                    "OK"
                }
            );
        }
    }
    if !cmp.per_scenario.is_empty() {
        let _ = writeln!(s, "\nPer-Scenario Deltas ({}):", cmp.primary_arm);
        let _ = writeln!(
            s,
            "  {:<36} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>8} {:>8} {:>4}",
            "Scenario",
            "Base",
            "Cand",
            "dComp",
            "dSharp",
            "dHeld",
            "dSet50",
            "vsStock",
            "vsRepro",
            "Gate"
        );
        for r in &cmp.per_scenario {
            let _ = writeln!(
                s,
                "  {:<36} {:>7.2} {:>7.2} {:>+7.2} {:>+7.2} {:>+7.2} {:>7} {:>8} {:>8} {:>4}",
                r.key,
                r.baseline_composite,
                r.candidate_composite,
                r.delta_composite,
                r.delta_sharp_pct,
                r.delta_held_pct,
                fmt_opt_d(r.delta_settle_ms_p50),
                fmt_opt_d(r.candidate_vs_stock_composite),
                fmt_opt_d(r.candidate_vs_stock_repro_composite),
                if r.regressed_beyond_floor {
                    "FAIL"
                } else {
                    "OK"
                }
            );
        }
    }
    if let Some(vs_repro) = cmp.candidate_vs_stock_repro_composite {
        let cam_total = cmp
            .per_camera
            .iter()
            .filter(|r| r.candidate_vs_stock_repro_composite.is_some())
            .count();
        let cam_wins = cmp
            .per_camera
            .iter()
            .filter(|r| {
                r.candidate_vs_stock_repro_composite
                    .is_some_and(|d| d > 0.0)
            })
            .count();
        let _ = writeln!(
            s,
            "\nFaithful stock check (diagnostic): beats_faithful_stock={} | candidate - stock_repro = {vs_repro:+.2} pts ({cam_wins}/{cam_total} cameras)",
            if vs_repro > 0.0 { "PASS" } else { "TRAIL" }
        );
    }
    let _ = writeln!(s, "\nGuardrails:");
    for g in &cmp.guardrails {
        let _ = writeln!(
            s,
            "  [{}] {}: {}",
            if g.passed { "PASS" } else { "FAIL" },
            g.name,
            g.detail
        );
    }
    let _ = writeln!(s, "VERDICT: {}", cmp.verdict.as_str());
    s
}
