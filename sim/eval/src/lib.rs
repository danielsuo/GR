//! Strict 3-way (`train` / `val` / `locked_holdout`) closed-loop AF scorer,
//! CoC + MTF50 + false-lock + latency/mechanics oracle, deterministic
//! hill-climber, and `gr-sim` CLI.

mod eval2d;
mod metrics;
mod optimize;

pub use eval2d::{
    default_candidate_params_2d, evaluate_rgbd_split, export_diagnostics,
    format_markdown_scoreboard, hill_climb_rgbd_body, rgbd_trial_seed, run_fixture_smoke_2d,
    run_rgbd_benchmark, run_rgbd_trial, EvScorecard, FixtureBodySmoke, PreparedRgbdScene,
    RgbdBenchReport, RgbdEvalConfig, RgbdEvalError, RgbdFixtureSmokeReport, RgbdHillClimbReport,
    RgbdHoldoutReport, RgbdModelReport, RgbdSplitReport, RgbdTrialOutcome, TaggedScorecard,
    DEFAULT_RGBD_THREADS,
};
pub use metrics::{
    evaluate_regime, evaluate_suite, run_trial, summarize_at_aperture, CocScorecard, FalseLockKind,
    RegimeScorecard, Scorecard, SeedRange, SeedSplit, SeedSplitError, TrialOutcome,
};
pub use optimize::{
    hill_climb, objective_score, HillClimbConfig, HillClimbReport, ObjectiveWeights,
};
