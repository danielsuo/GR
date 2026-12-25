use crate::metrics::{evaluate_suite, RegimeScorecard, Scorecard, SeedSplit};
use gr_af_core::{HybridAfController, HybridAfParams};
use gr_fw::{CameraModel, CameraSpec};
use gr_sim_camera::{ForwardOpticsEvaluator, SimRng};
use serde::{Deserialize, Serialize};

/// Scalar objective weights used strictly on `train` (search) and `val` (model selection).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ObjectiveWeights {
    pub w_hit_0_5_crit: f64,
    pub w_hit_1_0_crit: f64,
    pub w_mtf50: f64,
    pub w_false_lock_penalty: f64,
    pub w_bg_grab_extra_penalty: f64,
    pub w_p50_ms_penalty: f64,
    pub w_p95_ms_penalty: f64,
    pub w_reversal_penalty: f64,
}

impl Default for ObjectiveWeights {
    fn default() -> Self {
        Self {
            w_hit_0_5_crit: 35.0,
            w_hit_1_0_crit: 45.0,
            w_mtf50: 25.0,
            w_false_lock_penalty: 180.0,
            w_bg_grab_extra_penalty: 60.0,
            w_p50_ms_penalty: 0.04,
            w_p95_ms_penalty: 0.02,
            w_reversal_penalty: 2.0,
        }
    }
}

/// Computes the deterministic scalar fitness of a [`Scorecard`].
/// Any mechanical safety violation yields `-1e9`.
pub fn objective_score(sc: &Scorecard, w: &ObjectiveWeights) -> f64 {
    if sc.safety_violations > 0 {
        return -1e9;
    }
    w.w_hit_0_5_crit * sc.crit_coc.hit_rate_0_5_coc
        + w.w_hit_1_0_crit * sc.crit_coc.hit_rate_1_0_coc
        + w.w_mtf50 * sc.mean_mtf50_ratio
        - w.w_false_lock_penalty * sc.crit_coc.false_lock_rate
        - w.w_bg_grab_extra_penalty * sc.crit_coc.background_grab_rate
        - w.w_p50_ms_penalty * sc.p50_time_ms
        - w.w_p95_ms_penalty * sc.p95_time_ms
        - w.w_reversal_penalty * sc.mean_reversals
}

/// Configuration for the deterministic 3-way-split hill-climber.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HillClimbConfig {
    pub split: SeedSplit,
    pub optimizer_seed: u64,
    pub iterations: usize,
    pub weights: ObjectiveWeights,
}

impl Default for HillClimbConfig {
    fn default() -> Self {
        Self {
            split: SeedSplit::default_exhaustive(),
            optimizer_seed: 20_261_224,
            iterations: 24,
            weights: ObjectiveWeights::default(),
        }
    }
}

/// Output of a strict 3-way-split hill-climb run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HillClimbReport {
    pub model: CameraModel,
    pub split: SeedSplit,
    pub iterations: usize,
    pub train_accepted_steps: usize,
    pub initial_train_score: f64,
    pub best_train_score: f64,
    pub initial_val_score: f64,
    pub selected_val_score: f64,
    pub selected_params: HybridAfParams,
    /// Evaluated **once** on `split.locked_holdout()` after `val` selection completes.
    pub holdout_scorecard: Scorecard,
    pub holdout_per_regime: Vec<RegimeScorecard>,
}

fn mutate_params(base: HybridAfParams, spec: &CameraSpec, rng: &mut SimRng) -> HybridAfParams {
    let mut p = base;
    match rng.int_inclusive(0, 7) {
        0 => p.alpha1 += rng.normal(0.0, 0.05),
        1 => p.pdaf_lock_sigma_dof += rng.normal(0.0, 0.08),
        2 => p.fg_lambda += rng.normal(0.0, 0.08),
        3 => p.seat_margin_pulses += rng.int_inclusive(-2, 2),
        4 => p.gyro_veto_px += rng.normal(0.0, 0.35),
        5 => p.cdaf_min_peak_snr += rng.normal(0.0, 1.2),
        6 => p.cdaf_step_dof += rng.normal(0.0, 0.15),
        _ => p.budget_ms += rng.normal(0.0, 45.0),
    }
    p.clamped_for(gr_sim_camera::profile_for_model(spec.model))
}

/// Runs deterministic stochastic hill-climbing strictly on `cfg.split.train()`, selects the
/// best checkpoint (including `initial`) strictly on `cfg.split.val()`, and evaluates
/// `cfg.split.locked_holdout()` exactly once for the final report.
pub fn hill_climb(
    spec: CameraSpec,
    initial: HybridAfParams,
    cfg: &HillClimbConfig,
    optics: &dyn ForwardOpticsEvaluator,
) -> HillClimbReport {
    let mut rng = SimRng::from_seed(cfg.optimizer_seed);
    let init = initial.clamped_for(gr_sim_camera::profile_for_model(spec.model));

    let mut ctrl = HybridAfController::new(init);
    let (init_train_sc, _) = evaluate_suite(spec, cfg.split.train(), optics, &mut ctrl);
    let initial_train_score = objective_score(&init_train_sc, &cfg.weights);

    let mut best_train_params = init;
    let mut best_train_score = initial_train_score;
    let mut checkpoints = vec![init];
    let mut accepted = 0usize;

    // Phase 1: tune exclusively on `train`.
    for _ in 0..cfg.iterations {
        let proposal = mutate_params(best_train_params, &spec, &mut rng);
        let mut cand = HybridAfController::new(proposal);
        let (sc, _) = evaluate_suite(spec, cfg.split.train(), optics, &mut cand);
        let score = objective_score(&sc, &cfg.weights);
        if score > best_train_score + 1e-6 {
            best_train_score = score;
            best_train_params = proposal;
            checkpoints.push(proposal);
            accepted += 1;
        }
    }

    // Phase 2: model-select exclusively on `val` (guards against train-seed overfitting).
    let mut initial_val_score = f64::NEG_INFINITY;
    let mut selected_val_score = f64::NEG_INFINITY;
    let mut selected_params = init;
    for (idx, &params) in checkpoints.iter().enumerate() {
        let mut cand = HybridAfController::new(params);
        let (val_sc, _) = evaluate_suite(spec, cfg.split.val(), optics, &mut cand);
        let val_score = objective_score(&val_sc, &cfg.weights);
        if idx == 0 {
            initial_val_score = val_score;
        }
        if val_score > selected_val_score + 1e-6 {
            selected_val_score = val_score;
            selected_params = params;
        }
    }

    // Phase 3: single untouched evaluation on `locked_holdout`.
    let mut final_ctrl = HybridAfController::new(selected_params);
    let (holdout_scorecard, holdout_per_regime) =
        evaluate_suite(spec, cfg.split.locked_holdout(), optics, &mut final_ctrl);

    HillClimbReport {
        model: spec.model,
        split: cfg.split,
        iterations: cfg.iterations,
        train_accepted_steps: accepted,
        initial_train_score,
        best_train_score,
        initial_val_score,
        selected_val_score,
        selected_params,
        holdout_scorecard,
        holdout_per_regime,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::SeedRange;
    use gr_sim_camera::AnalyticDefocusOptics;

    #[test]
    fn hill_climb_is_byte_identical_clamps_bounds_and_never_peeks_holdout() {
        let optics = AnalyticDefocusOptics::default();
        let spec = CameraModel::Kb609.spec(); // 1500 pps cap (strictest of the 3 bodies)
        let mut unsafe_init =
            HybridAfParams::for_profile(gr_sim_camera::profile_for_model(spec.model));
        unsafe_init.slew_pps = 9999;
        unsafe_init.scan_pps = 5000;
        unsafe_init.seat_margin_pulses = 500;
        unsafe_init.alpha1 = 2.5;

        let split_a = SeedSplit::new(
            SeedRange::new(0, 140),
            SeedRange::new(500, 640),
            SeedRange::new(10_000, 10_280),
        )
        .unwrap();
        let cfg_a = HillClimbConfig {
            split: split_a,
            optimizer_seed: 77,
            iterations: 8,
            weights: ObjectiveWeights::default(),
        };

        let r1 = hill_climb(spec, unsafe_init, &cfg_a, &optics);
        let r2 = hill_climb(spec, unsafe_init, &cfg_a, &optics);
        let j1 = serde_json::to_vec(&r1).unwrap();
        let j2 = serde_json::to_vec(&r2).unwrap();
        assert_eq!(j1, j2, "two runs must produce byte-identical JSON metrics");

        // Physical bounds strictly clamped.
        assert!(r1.selected_params.slew_pps <= spec.lens.max_slew_pps);
        assert!(r1.selected_params.scan_pps <= spec.lens.scan_max_pps);
        assert!(r1.selected_params.seat_margin_pulses <= 16);
        assert!(r1.selected_params.alpha1 <= 0.96);
        assert_eq!(r1.holdout_scorecard.safety_violations, 0);
        assert_eq!(r1.holdout_scorecard.clamped_cmds, 0);
        assert!(r1.holdout_scorecard.max_applied_pps <= spec.lens.max_slew_pps);
        assert!(r1.selected_val_score >= r1.initial_val_score);

        // Changing `locked_holdout` seeds must NOT change `selected_params` (zero leakage).
        let split_b = SeedSplit::new(
            SeedRange::new(0, 140),
            SeedRange::new(500, 640),
            SeedRange::new(90_000, 90_280),
        )
        .unwrap();
        let cfg_b = HillClimbConfig {
            split: split_b,
            ..cfg_a
        };
        let r3 = hill_climb(spec, unsafe_init, &cfg_b, &optics);
        assert_eq!(r1.selected_params, r3.selected_params);
    }
}
