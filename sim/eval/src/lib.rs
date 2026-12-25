//! Strict 3-way (`train` / `val` / `locked_holdout`) closed-loop AF scorer,
//! CoC + MTF50 + false-lock + latency/mechanics oracle, deterministic
//! hill-climber, and `gr-sim` CLI.

mod eval2d;
mod metrics;
mod optimize;
pub mod pareto;
pub mod profile_eval;
mod vision_af;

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
pub use pareto::{
    format_pareto_markdown, hypervolume_2d_normalized, hypervolume_3d_normalized,
    pareto_front_2d_min, pareto_front_3d_min, run_gr4_pareto, BenchmarkParetoReport,
    FamilyFrontierSummary, FrontierMember, Gr4ParetoReport, Headline67pRow, HypervolumeRef,
    ParetoBenchmark, ParetoConfig, ParetoError, ParetoPoint, ParetoSplit, SliceGapRow,
    DEFAULT_FALSE_LOCK_CAP_PCT, DEFAULT_REGIME_TOTAL_SEEDS, DEFAULT_T_S2_CAPTURE_OVERHEAD_MS,
    FROZEN_PRESETS,
};
pub use profile_eval::{
    benchmark_camera_profile, evaluate_profile_controller, phase_detect_tag, run_profile_trial,
    summarize_profile_trials, ProfileBenchReport, ProfileEvalOptions, ProfileModeRow,
    ProfileScenarioKind, ProfileScorecard, ProfileTrialOutcome,
};
pub use vision_af::{
    format_vision_af_markdown, human_scene_depth_planes, run_vision_af_benchmark,
    run_vision_af_fixture_smoke, subject_hint_from_target, HumanAnchorStats, HumanVisionBodyReport,
    HumanVisionSplitReport, NonHumanBodyReport, NonHumanSplitReport, PersonHeadDetector,
    VisionAfConfig, VisionAfError, VisionAfFixtureBody, VisionAfFixtureSmoke, VisionAfReport,
    DEFAULT_VISION_WEIGHTS_PATH,
};
