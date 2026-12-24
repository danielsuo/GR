//! Strict 3-way (`train` / `val` / `locked_holdout`) closed-loop AF scorer,
//! CoC + MTF50 + false-lock + latency/mechanics oracle, deterministic
//! hill-climber, and `gr-sim` CLI.

mod metrics;
mod optimize;

pub use metrics::{
    evaluate_regime, evaluate_suite, run_trial, CocScorecard, FalseLockKind, RegimeScorecard,
    Scorecard, SeedRange, SeedSplit, SeedSplitError, TrialOutcome,
};
pub use optimize::{
    hill_climb, objective_score, HillClimbConfig, HillClimbReport, ObjectiveWeights,
};
