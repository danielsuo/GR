use clap::{Parser, Subcommand, ValueEnum};
use gr_af_core::{BaselineAfController, HybridAfController, HybridAfParams};
use gr_fw::CameraModel;
use gr_sim_camera::{
    load_camera_profile, AnalyticDefocusOptics, CorrelationMode, ReadNoiseMode, DEFAULT_EV_LADDER,
};
use gr_sim_eval::{
    benchmark_camera_profile, evaluate_suite, export_diagnostics, format_markdown_scoreboard,
    format_pareto_markdown, format_vision_af_markdown, hill_climb, run_fixture_smoke_2d,
    run_gr4_pareto, run_rgbd_benchmark, run_vision_af_benchmark, run_vision_af_fixture_smoke,
    HillClimbConfig, HillClimbReport, ObjectiveWeights, ParetoBenchmark, ParetoConfig, ParetoSplit,
    ProfileEvalOptions, ProfileScenarioKind, ProfileScorecard, RegimeScorecard, RgbdEvalConfig,
    Scorecard, SeedRange, SeedSplit, VisionAfConfig, DEFAULT_FALSE_LOCK_CAP_PCT,
    DEFAULT_REGIME_TOTAL_SEEDS, DEFAULT_RGBD_THREADS, DEFAULT_T_S2_CAPTURE_OVERHEAD_MS,
    DEFAULT_VISION_WEIGHTS_PATH,
};
use serde::Serialize;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliNoiseMode {
    /// Raw pre-NR masked optical-black (OB) read noise + unattenuated Poisson shot scaling.
    Ob,
    /// Active-area post-NR PTC shot gain + empirical deep-shadow read-noise attenuation.
    Active,
}

impl From<CliNoiseMode> for ReadNoiseMode {
    fn from(m: CliNoiseMode) -> Self {
        match m {
            CliNoiseMode::Ob => Self::OpticalBlack,
            CliNoiseMode::Active => Self::ActiveAreaPostNr,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliCorrMode {
    Zncc,
    Sad,
}

impl From<CliCorrMode> for CorrelationMode {
    fn from(m: CliCorrMode) -> Self {
        match m {
            CliCorrMode::Zncc => Self::Zncc,
            CliCorrMode::Sad => Self::Sad,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliParetoSplit {
    Train,
    Val,
    Holdout,
}

impl From<CliParetoSplit> for ParetoSplit {
    fn from(s: CliParetoSplit) -> Self {
        match s {
            CliParetoSplit::Train => Self::Train,
            CliParetoSplit::Val => Self::Val,
            CliParetoSplit::Holdout => Self::Holdout,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliParetoBench {
    #[value(name = "2d")]
    Rgbd2d,
    Regimes,
    Both,
}

impl From<CliParetoBench> for ParetoBenchmark {
    fn from(b: CliParetoBench) -> Self {
        match b {
            CliParetoBench::Rgbd2d => Self::Rgbd2d,
            CliParetoBench::Regimes => Self::Regimes,
            CliParetoBench::Both => Self::Both,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run the real-image 2D depth-layered split-pupil/CDAF RGB-D benchmark & hill-climber.
    Rgbd {
        /// Path to the `data/` directory containing `manifest.json` and `sensor_noise_calibration.json`.
        #[arg(long, default_value = "data")]
        data_dir: PathBuf,

        /// Run only the offline generated `fixture_smoke_64x64` 2D smoke test (no cache).
        #[arg(long)]
        fixture_only: bool,

        /// Skip loading and evaluating `locked_holdout` (for train/val iteration only).
        #[arg(long)]
        skip_holdout: bool,

        /// Read-noise calibration mode: `ob` (raw optical-black, default) or `active` (post-NR).
        #[arg(long, value_enum, default_value_t = CliNoiseMode::Ob)]
        noise_mode: CliNoiseMode,

        /// 1D PDAF phase-correlation metric: `zncc` (default) or `sad`.
        #[arg(long, value_enum, default_value_t = CliCorrMode::Zncc)]
        corr_mode: CliCorrMode,

        /// Lens aperture f-number in `[2.8, 16.0]`.
        #[arg(long, default_value_t = 2.8)]
        aperture: f64,

        /// Comma-separated EV ladder (default `12,6,2,0,-2,-4`).
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        evs: Option<Vec<f64>>,

        /// Deterministic hill-climb iterations on `train` (45 scenes); 0 skips search.
        #[arg(long, default_value_t = 24)]
        hill_climb_iters: usize,

        /// Base trial PRNG seed.
        #[arg(long, default_value_t = 20_261_224)]
        base_seed: u64,

        /// Optimizer PRNG seed.
        #[arg(long, default_value_t = 20_261_224)]
        optimizer_seed: u64,

        /// Parallel worker thread count (default 4).
        #[arg(long, default_value_t = DEFAULT_RGBD_THREADS)]
        threads: usize,

        /// Optional path to write deterministic JSON report (excludes wall-clock timing).
        #[arg(long)]
        json_out: Option<PathBuf>,

        /// Optional path to write deterministic Markdown scoreboard.
        #[arg(long)]
        md_out: Option<PathBuf>,

        /// Optional directory to export representative rendered RGB crops + `diag.json`.
        #[arg(long)]
        diag_dir: Option<PathBuf>,

        /// Print per-EV and 15-regime breakdown to stdout.
        #[arg(long)]
        per_regime: bool,
    },
    /// Run closed-loop Core 3 PersonHead-Nano -> SubjectHint -> 2D AF benchmark.
    VisionAf {
        /// Path to the `data/` directory containing `manifest.json` and `sensor_noise_calibration.json`.
        #[arg(long, default_value = "data")]
        data_dir: PathBuf,

        /// Path to the self-trained `GRPHQ7` v1 `.q7` weights file.
        #[arg(long, default_value = DEFAULT_VISION_WEIGHTS_PATH)]
        weights: PathBuf,

        /// Run only the offline zero-cache fixture + synthetic off-center steering smoke test.
        #[arg(long)]
        fixture_only: bool,

        /// Skip loading and evaluating `locked_holdout` (for train/val iteration only).
        #[arg(long)]
        skip_holdout: bool,

        /// Read-noise calibration mode: `ob` (raw optical-black, default) or `active` (post-NR).
        #[arg(long, value_enum, default_value_t = CliNoiseMode::Ob)]
        noise_mode: CliNoiseMode,

        /// 1D PDAF phase-correlation metric: `zncc` (default) or `sad`.
        #[arg(long, value_enum, default_value_t = CliCorrMode::Zncc)]
        corr_mode: CliCorrMode,

        /// Lens aperture f-number in `[2.8, 16.0]`.
        #[arg(long, default_value_t = 2.8)]
        aperture: f64,

        /// Comma-separated EV ladder (default `12,6,2,0,-2,-4`).
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        evs: Option<Vec<f64>>,

        /// Base trial PRNG seed.
        #[arg(long, default_value_t = 20_261_224)]
        base_seed: u64,

        /// Parallel worker thread count (default 4).
        #[arg(long, default_value_t = DEFAULT_RGBD_THREADS)]
        threads: usize,

        /// Optional path to write deterministic JSON report (excludes wall-clock timing).
        #[arg(long)]
        json_out: Option<PathBuf>,

        /// Optional path to write deterministic Markdown scoreboard.
        #[arg(long)]
        md_out: Option<PathBuf>,
    },
    /// Map the Ricoh GR IV (KB636, v1.21) AF speed-vs-accuracy Pareto frontier & physics ceiling.
    Pareto {
        /// Locked 30/20/50 split (`train`, `val`, or sealed `holdout`; sweeps/tuning refused on `holdout`).
        #[arg(long, value_enum, default_value_t = CliParetoSplit::Val)]
        split: CliParetoSplit,

        /// Benchmark family: `2d` (150 real RGB-D scenes), `regimes` (14 stress regimes), or `both`.
        #[arg(long, value_enum, default_value_t = CliParetoBench::Both)]
        benchmark: CliParetoBench,

        /// Path to `data/` containing `manifest.json` and `sensor_noise_calibration.json`.
        #[arg(long, default_value = "data")]
        data_dir: PathBuf,

        /// Capture aperture f-number in `[2.8, 16.0]` for CoC evaluation (AF reads out at `f/2.8`).
        #[arg(long, default_value_t = 2.8)]
        aperture: f64,

        /// Parameterized S2 capture-release overhead in ms added for `s1_to_shutter_p50_ms`.
        #[arg(long, default_value_t = DEFAULT_T_S2_CAPTURE_OVERHEAD_MS)]
        s2_overhead_ms: f64,

        /// Catastrophic false-lock (`CoC > 30 um`) cap (%) for constrained 2D Pareto fronts.
        #[arg(long, default_value_t = DEFAULT_FALSE_LOCK_CAP_PCT)]
        false_lock_cap_pct: f64,

        /// Comma-separated EV ladder for `2d` (default `12,6,2,0,-2,-4`).
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        evs: Option<Vec<f64>>,

        /// Read-noise calibration mode for `2d`: `ob` (default) or `active`.
        #[arg(long, value_enum, default_value_t = CliNoiseMode::Ob)]
        noise_mode: CliNoiseMode,

        /// 1D PDAF phase-correlation metric for `2d`: `zncc` (default) or `sad`.
        #[arg(long, value_enum, default_value_t = CliCorrMode::Zncc)]
        corr_mode: CliCorrMode,

        /// Total seeds per synthetic regime across 30/20/50 (`train`/`val`/`holdout`).
        #[arg(long, default_value_t = DEFAULT_REGIME_TOTAL_SEEDS)]
        regime_seeds: u64,

        /// Base deterministic trial PRNG seed.
        #[arg(long, default_value_t = 20_261_224)]
        base_seed: u64,

        /// Parallel worker thread count.
        #[arg(long, default_value_t = DEFAULT_RGBD_THREADS)]
        threads: usize,

        /// Custom comma-separated `alpha` sweep in `[0, 1]` (`train`/`val` only; refused on `holdout`).
        #[arg(long, value_delimiter = ',')]
        alpha_grid: Option<Vec<f64>>,

        /// Fit `FrontierTune` via multi-objective Pareto hypervolume search (`--split train` only; refused on `val`/`holdout`).
        #[arg(long)]
        tune: bool,

        /// Multi-objective hypervolume optimizer proposals when `--tune` is enabled (default 24).
        #[arg(long, default_value_t = 24)]
        tune_iters: usize,

        /// Named frozen presets to evaluate (e.g. `rapid,fast,snappy,canonical,strict,accurate,precision`).
        #[arg(long, value_delimiter = ',')]
        presets: Option<Vec<String>>,

        /// Include cumulative zero-ML classical lever ablation rungs `B0..=B6` (`train`/`val` only; refused on `holdout`).
        #[arg(long)]
        ablate: bool,

        /// Optional `AFQW v1` `H3_scene` (`scenenet`) checkpoint for live pixel-to-pulse eval (`train`/`val` only).
        #[arg(long)]
        afqw_scene: Option<PathBuf>,

        /// Optional `AFQW v1` `H2_defocus` (`defocus2`/`defocus3`) checkpoint for live pixel-to-pulse eval (`train`/`val` only).
        #[arg(long)]
        afqw_defocus: Option<PathBuf>,

        /// Optional `AFQW v1` `H1_split_pupil` checkpoint for live pixel-to-pulse eval (`train`/`val` only).
        #[arg(long)]
        afqw_split_pupil: Option<PathBuf>,

        /// Optional `GR4W v2` manifest JSON for live `GR4W` × `Bayes` synthesis (`train`/`val` only).
        #[arg(long)]
        gr4w_manifest: Option<PathBuf>,

        /// Optional `GR4W v2` suite config JSON (`train`/`val` only).
        #[arg(long)]
        gr4w_config: Option<PathBuf>,

        /// Optional output JSON path for `GR4W v2` synthesis report (`train`/`val` only).
        #[arg(long)]
        gr4w_out: Option<PathBuf>,

        /// Optional path to write deterministic JSON Pareto report.
        #[arg(long)]
        out_json: Option<PathBuf>,

        /// Optional path to write Markdown Pareto report & per-regime gap-to-physics leaderboard.
        #[arg(long)]
        out_md: Option<PathBuf>,
    },

    /// Camera-agnostic closed-loop AF benchmark for any built-in `CameraProfile` or `af/profiles/*.toml`.
    Profile {
        /// Built-in preset id (e.g. `ricoh_gr4`, `fuji_x100vi`, `fuji_xt30iii`, `ref_ff_dualpixel`, `ref_compact_cdaf`), `all`, or path to a `.toml` profile.
        #[arg(long, default_value = "all")]
        camera: String,

        /// List built-in camera profile IDs and key hardware parameters, then exit.
        #[arg(long)]
        list: bool,

        /// Optional zoom focal length override in mm (for zoom lenses such as `fuji_xt30iii_xc15_45`).
        #[arg(long)]
        zoom_mm: Option<f64>,

        /// Optional aperture f-number override (defaults to wide-open at the active focal length).
        #[arg(long)]
        aperture: Option<f64>,

        /// Engage the profile's built-in ND filter if present.
        #[arg(long)]
        nd: bool,

        /// Ambient temperature in degrees Celsius (activates cold-temp actuator velocity derate).
        #[arg(long, default_value_t = 22.0)]
        ambient_temp_c: f64,

        /// Enable body-to-body domain randomization (backlash, phase slope, zero-point).
        #[arg(long)]
        dr: bool,

        /// Trials per camera profile across the 9 canonical scenarios.
        #[arg(long, default_value_t = 140)]
        trials: u64,

        /// Starting deterministic PRNG seed.
        #[arg(long, default_value_t = 10_000)]
        start_seed: u64,

        /// Evaluate all 6 `OperatingMode` speed-vs-quality presets per profile.
        #[arg(long)]
        all_modes: bool,

        /// Evaluate the zero-ML classical Pareto frontier (`Baseline`, `Hybrid`, `BayesAfController`) + `O_obs` & `O_kin` oracles.
        #[arg(long)]
        pareto: bool,

        /// Optional `AFQW v1` `H3_scene` (`scenenet`) checkpoint for live pixel-to-pulse `--pareto` eval (`train`/`val` only).
        #[arg(long)]
        afqw_scene: Option<PathBuf>,

        /// Optional `AFQW v1` `H2_defocus` (`defocus2`/`defocus3`) checkpoint for live pixel-to-pulse `--pareto` eval (`train`/`val` only).
        #[arg(long)]
        afqw_defocus: Option<PathBuf>,

        /// Optional `AFQW v1` `H1_split_pupil` checkpoint for live pixel-to-pulse `--pareto` eval (`train`/`val` only; auto-disabled on zero-PDAF cameras).
        #[arg(long)]
        afqw_split_pupil: Option<PathBuf>,

        /// Also evaluate all 3 zero-ML optics-derived `PreS1ParkMode` (`Sat_Pre2`) arms alongside `--afqw-*` (`train`/`val` only).
        #[arg(long)]
        pre_s1_park_all: bool,

        /// Also evaluate the zero-ML 2-step `OnlineDrCal` (`Sat_S1_v2`) arm alongside `--afqw-*` (`train`/`val` only).
        #[arg(long)]
        online_dr_cal: bool,

        /// Also evaluate the zero-ML optics-derived `ConjBracket` (`Sat_S1_v3` / `Sat_Pre3`) arms (`train`/`val` only; `holdout` refused).
        #[arg(long)]
        conj_bracket: bool,

        /// Optional `data/` directory to also run the real-image 2D RGB-D live `AFQW` suite per profile.
        #[arg(long)]
        data_dir: Option<PathBuf>,

        /// Locked split for live `AFQW` profile evaluation (`train` or `val`; `holdout` is hard-refused).
        #[arg(long, value_enum, default_value_t = CliParetoSplit::Val)]
        split: CliParetoSplit,

        /// Parallel worker thread count for live `AFQW` profile evaluation.
        #[arg(long, default_value_t = DEFAULT_RGBD_THREADS)]
        threads: usize,

        /// Optional path to write deterministic JSON report.
        #[arg(long)]
        json_out: Option<PathBuf>,
    },

    /// Run the camera-agnostic whole-system multi-frame AF-S / AF-C / Full-Press Snap & battery benchmark.
    WholeSystem {
        /// Camera preset ID, `all` (all 8 built-in profiles), or path to a `.toml` profile.
        #[arg(long, default_value = "all")]
        camera: String,

        /// Locked dataset split (`train` or `val`; `holdout` fails closed with `HoldoutForbidden`).
        #[arg(long, value_enum, default_value_t = CliParetoSplit::Val)]
        split: CliParetoSplit,

        /// Directory containing `manifest.json` (and `cache/rgbd/` unless `--manifest-only`).
        #[arg(long, default_value = "data")]
        data_dir: PathBuf,

        /// Offline mode: use `<data-dir>/manifest.json` metadata without reading cached PNG/depth files.
        #[arg(long)]
        manifest_only: bool,

        /// Sequences per (camera, scenario, shooting mode, power mode).
        #[arg(long, default_value_t = gr_sim_eval::whole_system::DEFAULT_TRIALS_PER_SCENARIO)]
        trials_per_scenario: usize,

        /// Deterministic benchmark seed.
        #[arg(long, default_value_t = gr_sim_eval::whole_system::DEFAULT_WHOLE_SYSTEM_SEED)]
        seed: u64,

        /// Disable per-unit backlash, phase-slope, bias, slew, and readout-jitter randomization.
        #[arg(long)]
        no_dr: bool,

        /// Ambient temperature in degrees Celsius (applies actuator cold-temperature derating).
        #[arg(long, default_value_t = 22.0)]
        ambient_temp_c: f64,

        /// Evaluate only the primary `zero_idle_return_home` power mode (skip the other 3).
        #[arg(long)]
        primary_power_only: bool,

        /// Skip single-factor and coarse-tile ablation arms (run core 16×16 arms only).
        #[arg(long)]
        no_ablations: bool,

        /// Optional trained `GRMK v1` NANO (`~38 KB` SRAM) Stage-2 mask + re-ID weights.
        #[arg(long)]
        grmk_nano: Option<PathBuf>,

        /// Optional trained `GRMK v1` SMALL (`~250 KB` SRAM) Stage-2 mask + re-ID weights.
        #[arg(long)]
        grmk_small: Option<PathBuf>,

        /// Optional trained `GRMK v1` MED (`~1.5 MB` SRAM) Stage-2 mask + re-ID weights.
        #[arg(long)]
        grmk_med: Option<PathBuf>,

        /// Optional trained `~18 KB` signed-`s8` `AFQW v1` stopping-confidence head.
        #[arg(long)]
        afqw_stop18k: Option<PathBuf>,

        /// Parallel worker thread count (`1..=64`).
        #[arg(long, default_value_t = gr_sim_eval::whole_system::DEFAULT_WHOLE_SYSTEM_THREADS)]
        threads: usize,

        /// Optional path to write deterministic JSON scorecard report.
        #[arg(long)]
        out_json: Option<PathBuf>,

        /// Optional path to write plain-English Markdown scorecard report.
        #[arg(long)]
        out_md: Option<PathBuf>,
    },

    /// Run the deterministic autofocus tracking & tap-anywhere hillclimbing benchmark (11 cameras x 12 scenarios).
    TrackingBench {
        /// Camera selector: `all` (all 11 cameras), `quick` (4 representative cameras), preset ID/alias, comma list, or `.toml`.
        #[arg(long, default_value = "all")]
        camera: String,

        /// Dataset split (`train` default, `val`, or sealed `holdout` which fails closed without `--unlock-holdout`).
        #[arg(long, value_enum, default_value_t = CliParetoSplit::Train)]
        split: CliParetoSplit,

        /// Explicit one-shot safety gate required to evaluate `--split holdout` (never use during hillclimbing).
        #[arg(long)]
        unlock_holdout: bool,

        /// Optional `data/` directory containing `manifest.json` (reuses real RGB-D cache when present).
        #[arg(long)]
        data_dir: Option<PathBuf>,

        /// Force deterministic offline physics mode even when cached RGB-D files exist in `--data-dir`.
        #[arg(long)]
        offline: bool,

        /// Fast inner-loop preset (`< 5 s` release: 4 representative cameras x all 12 scenarios).
        #[arg(long)]
        quick: bool,

        /// Scenario selector: `all` (6 dynamic + 6 tap), `dynamic`, `tap`, or comma-separated scenario slugs.
        #[arg(long, default_value = "all")]
        scenario: String,

        /// Episodes per `(camera, scenario)` (defaults to 6, or 3 with `--quick`).
        #[arg(long)]
        trials_per_scenario: Option<usize>,

        /// Deterministic benchmark base seed.
        #[arg(long, default_value_t = gr_sim_eval::tracking_bench::DEFAULT_TRACKING_BENCH_SEED)]
        seed: u64,

        /// Disable per-unit backlash, phase-gain, bias, and readout-jitter domain randomization.
        #[arg(long)]
        no_dr: bool,

        /// Ambient temperature in degrees Celsius (applies cold-temperature actuator velocity derating).
        #[arg(long, default_value_t = 22.0)]
        ambient_temp_c: f64,

        /// Enable slew-limited `±160 um` axial sensor-shift vernier trim on stabilized bodies.
        #[arg(long)]
        axial_shift: bool,

        /// Run built-in cameras on clean-room `gr_af_core::profiles::verified` physical plants.
        #[arg(long)]
        verified_profiles: bool,

        /// Fujifilm AF-C Custom Setting (`1..=5`, default `1`) for `stock_repro` on X-Processor 5 bodies.
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=5))]
        fuji_afc_set: u8,

        /// Include factorized `modular_tracker_only` and `modular_servo_only` ablation arms.
        #[arg(long)]
        include_modular: bool,

        /// Skip the causal `oracle_ceiling` reference arm.
        #[arg(long)]
        no_oracle: bool,

        /// Optional trained `GRMK v1` NANO Stage-2 mask + re-ID weights.
        #[arg(long)]
        grmk_nano: Option<PathBuf>,

        /// Optional trained `GRMK v1` SMALL Stage-2 mask + re-ID weights.
        #[arg(long)]
        grmk_small: Option<PathBuf>,

        /// Optional trained `GRMK v1` MED Stage-2 mask + re-ID weights.
        #[arg(long)]
        grmk_med: Option<PathBuf>,

        /// Parallel worker thread count (`1..=64`; bit-exact across thread counts).
        #[arg(long, default_value_t = gr_sim_eval::tracking_bench::default_tracking_bench_threads())]
        threads: usize,

        /// Write deterministic JSON report (excludes wall-clock timing) for `--compare` gating.
        #[arg(long)]
        save_json: Option<PathBuf>,

        /// Optional path to write full Markdown baseline & headroom report.
        #[arg(long)]
        out_md: Option<PathBuf>,

        /// Compare this run against a saved baseline JSON and exit 0 on `KEEP`, 2 on `DISCARD`.
        #[arg(long)]
        compare: Option<PathBuf>,

        /// Primary arm evaluated by `--compare` (default `whole_system`).
        #[arg(long, default_value = gr_sim_eval::tracking_bench::ARM_WHOLE_SYSTEM)]
        compare_arm: String,

        /// Minimum composite score gain required for `KEEP` when `--compare` is set.
        #[arg(long, default_value_t = 0.15)]
        min_composite_gain: f64,
    },
}

#[derive(Debug, Parser)]
#[command(
    name = "gr-sim",
    about = "Deterministic closed-loop camera AF benchmark & 3-way-split hill-climber"
)]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,

    /// Optional camera profile preset id or `.toml` path to benchmark in camera-agnostic mode.
    #[arg(long)]
    camera: Option<String>,

    /// Optional zoom focal length override in mm when `--camera` is set.
    #[arg(long)]
    zoom_mm: Option<f64>,
    /// Holdout trials per camera (default 14000 = 1000/regime across 14 regimes).
    #[arg(long, default_value_t = 14_000)]
    holdout_trials: u64,

    /// Start seed for locked_holdout (must stay disjoint from train and val).
    #[arg(long, default_value_t = 10_000)]
    holdout_start: u64,

    /// Train trials per camera when --hill-climb-iters > 0.
    #[arg(long, default_value_t = 2_800)]
    train_trials: u64,

    /// Validation trials per camera when --hill-climb-iters > 0.
    #[arg(long, default_value_t = 2_800)]
    val_trials: u64,

    /// Number of deterministic hill-climb iterations on train (0 skips optimization).
    #[arg(long, default_value_t = 16)]
    hill_climb_iters: usize,

    /// Optimizer PRNG seed.
    #[arg(long, default_value_t = 20_261_224)]
    optimizer_seed: u64,

    /// Optional path to write full deterministic JSON summary (excludes wall-clock timing).
    #[arg(long)]
    json_out: Option<PathBuf>,

    /// Print per-regime breakdown for every camera model.
    #[arg(long)]
    per_regime: bool,
}

#[derive(Debug, Serialize)]
struct ModelReport {
    model: CameraModel,
    stock_holdout: Scorecard,
    stock_per_regime: Vec<RegimeScorecard>,
    candidate_default_holdout: Scorecard,
    candidate_default_per_regime: Vec<RegimeScorecard>,
    hill_climb: Option<HillClimbReport>,
}

#[derive(Debug, Serialize)]
struct BenchSummary {
    split: SeedSplit,
    models: Vec<ModelReport>,
}

fn print_row(label: &str, sc: &Scorecard) {
    println!(
        "{label:<22} {:>6} {:>6.1}% {:>6.1}% {:>6.1}% {:>6.1}% {:>5.1}% {:>5.1}% {:>6.1} {:>6.1} {:>5.2}/{:<3.0} {:>6.1} {:>5.3}",
        sc.trials,
        sc.crit_coc.hit_rate_0_5_coc * 100.0,
        sc.crit_coc.hit_rate_1_0_coc * 100.0,
        sc.std_coc.hit_rate_1_0_coc * 100.0,
        sc.crit_coc.false_lock_rate * 100.0,
        sc.crit_coc.background_grab_rate * 100.0,
        sc.crit_coc.noise_false_lock_rate * 100.0,
        sc.p50_time_ms,
        sc.p95_time_ms,
        sc.mean_reversals,
        sc.p95_reversals,
        sc.mean_pulses,
        sc.mean_mtf50_ratio,
    );
}

fn print_header() {
    println!(
        "{:<22} {:>6} {:>7} {:>7} {:>7} {:>7} {:>6} {:>6} {:>6} {:>6} {:>9} {:>6} {:>5}",
        "Model / Controller",
        "N",
        "<=0.5c",
        "<=1.0c",
        "<=1.0s",
        "FL%",
        "BG%",
        "Noise%",
        "P50ms",
        "P95ms",
        "Rev μ/p95",
        "Pulses",
        "MTF50"
    );
    println!("{}", "-".repeat(118));
}

fn run_rgbd_cli(cmd: Command) -> Result<(), Box<dyn std::error::Error>> {
    let Command::Rgbd {
        data_dir,
        fixture_only,
        skip_holdout,
        noise_mode,
        corr_mode,
        aperture,
        evs,
        hill_climb_iters,
        base_seed,
        optimizer_seed,
        threads,
        json_out,
        md_out,
        diag_dir,
        per_regime,
    } = cmd
    else {
        return run_vision_af_cli(cmd);
    };

    let t0 = Instant::now();
    if fixture_only {
        let smoke = run_fixture_smoke_2d(&data_dir, noise_mode.into())?;
        println!(
            "=== gr-sim rgbd --fixture-only | {} | noise={} | EVs={:?} ===",
            smoke.fixture_id,
            smoke.noise_mode.label(),
            smoke.ev_ladder
        );
        print_header();
        for b in &smoke.bodies {
            let code = b.model.code();
            print_row(&format!("{code} stock"), &b.stock);
            print_row(&format!("{code} cand-2d"), &b.candidate);
        }
        println!(
            "Fixture smoke completed in {:.3} s",
            t0.elapsed().as_secs_f64()
        );
        if let Some(path) = &json_out {
            fs::write(path, serde_json::to_string_pretty(&smoke)?)?;
        }
        return Ok(());
    }

    let cfg = RgbdEvalConfig {
        data_dir,
        ev_ladder: evs.unwrap_or_else(|| DEFAULT_EV_LADDER.to_vec()),
        aperture_f: aperture,
        noise_mode: noise_mode.into(),
        corr_mode: corr_mode.into(),
        base_seed,
        optimizer_seed,
        hill_climb_iters,
        threads: threads.max(1),
        eval_holdout: !skip_holdout,
        ..RgbdEvalConfig::default()
    };
    let report = run_rgbd_benchmark(&cfg)?;
    let elapsed = t0.elapsed();

    let mode_lbl = if skip_holdout {
        "train/val ONLY (locked_holdout NOT loaded)"
    } else {
        "locked_holdout (75 scenes)"
    };
    println!(
        "=== gr-sim rgbd | {} | f/{:.1} | noise={} | corr={:?} | threads={} | {mode_lbl} ===",
        report.suite_name,
        report.aperture_f,
        report.noise_mode.label(),
        report.corr_mode,
        cfg.threads
    );
    print_header();
    for m in &report.models {
        let code = m.model.code();
        let hc = &m.hill_climb;
        if let Some(ho) = &m.holdout {
            print_row(&format!("{code} stock"), &ho.stock.overall);
            print_row(
                &format!("{code} cand-default"),
                &ho.candidate_default.overall,
            );
            print_row(
                &format!("{code} cand-selected"),
                &ho.candidate_selected.overall,
            );
        } else {
            print_row(&format!("{code} stock [tr]"), &m.stock_train.overall);
            print_row(&format!("{code} cand-sel [tr]"), &hc.selected_train.overall);
            print_row(&format!("{code} stock [va]"), &m.stock_val.overall);
            print_row(&format!("{code} cand-sel [va]"), &hc.selected_val.overall);
        }
        println!(
            "  [{code} hc] iters={} acc={} train {:.2}->{:.2} val {:.2}->{:.2}",
            hc.iterations,
            hc.train_accepted_steps,
            hc.initial_train_score,
            hc.best_train_score,
            hc.initial_val_score,
            hc.selected_val_score,
        );
        if per_regime {
            let (lbl, st, cd) = match &m.holdout {
                Some(ho) => ("holdout", &ho.stock, &ho.candidate_selected),
                None => ("train", &m.stock_train, &hc.selected_train),
            };
            println!("  --- {code} {lbl} per-EV ---");
            for (se, ce) in st.per_ev.iter().zip(cd.per_ev.iter()) {
                print_row(&format!("  S:EV{:+.0}", se.ev), &se.scorecard);
                print_row(&format!("  C:EV{:+.0}", ce.ev), &ce.scorecard);
            }
            println!("  --- {code} {lbl} per-regime ---");
            for (sr, cr) in st.per_regime.iter().zip(cd.per_regime.iter()) {
                let short: String = sr.regime.chars().take(18).collect();
                print_row(&format!("  S:{short}"), &sr.scorecard);
                print_row(&format!("  C:{short}"), &cr.scorecard);
            }
        }
        println!("{}", "-".repeat(118));
    }
    println!(
        "Completed 2D RGB-D benchmark in {:.3} s",
        elapsed.as_secs_f64()
    );

    if let Some(path) = &json_out {
        fs::write(path, serde_json::to_string_pretty(&report)?)?;
        println!("Wrote JSON report to {}", path.display());
    }
    if let Some(path) = &md_out {
        fs::write(path, format_markdown_scoreboard(&report))?;
        println!("Wrote Markdown scoreboard to {}", path.display());
    }
    if let Some(dir) = &diag_dir {
        export_diagnostics(&cfg, &report, dir)?;
        println!("Exported diagnostic crops to {}", dir.display());
    }
    Ok(())
}

fn run_vision_af_cli(cmd: Command) -> Result<(), Box<dyn std::error::Error>> {
    let Command::VisionAf {
        data_dir,
        weights,
        fixture_only,
        skip_holdout,
        noise_mode,
        corr_mode,
        aperture,
        evs,
        base_seed,
        threads,
        json_out,
        md_out,
    } = cmd
    else {
        unreachable!("dispatched only for Command::VisionAf");
    };

    let t0 = Instant::now();
    if fixture_only {
        let smoke = run_vision_af_fixture_smoke(&data_dir, &weights, noise_mode.into())?;
        println!(
            "=== gr-sim vision-af --fixture-only | {} | weights={} ({} B) | dets={} triggered={} ===",
            smoke.fixture_id,
            &smoke.weights_sha256[..16],
            smoke.weights_bytes,
            smoke.fixture_detections,
            smoke.fixture_triggered,
        );
        print_header();
        for b in &smoke.bodies {
            let code = b.model.code();
            print_row(&format!("{code} fx-cand"), &b.fixture_candidate);
            print_row(&format!("{code} syn-center"), &b.synthetic_center_candidate);
            print_row(&format!("{code} syn-hinted"), &b.synthetic_hinted_candidate);
        }
        println!(
            "Vision-AF fixture smoke completed in {:.3} s",
            t0.elapsed().as_secs_f64()
        );
        if let Some(path) = &json_out {
            fs::write(path, serde_json::to_string_pretty(&smoke)?)?;
        }
        return Ok(());
    }

    let cfg = VisionAfConfig {
        data_dir,
        weights_path: weights,
        ev_ladder: evs.unwrap_or_else(|| DEFAULT_EV_LADDER.to_vec()),
        aperture_f: aperture,
        noise_mode: noise_mode.into(),
        corr_mode: corr_mode.into(),
        base_seed,
        threads,
        eval_holdout: !skip_holdout,
        ..VisionAfConfig::default()
    };
    let report = run_vision_af_benchmark(&cfg)?;
    let md = format_vision_af_markdown(&report);
    print!("{md}");
    println!(
        "\nVision-AF benchmark completed in {:.3} s",
        t0.elapsed().as_secs_f64()
    );
    if let Some(path) = &json_out {
        fs::write(path, serde_json::to_string_pretty(&report)?)?;
        println!("Wrote JSON report to {}", path.display());
    }
    if let Some(path) = &md_out {
        fs::write(path, md)?;
        println!("Wrote Markdown scoreboard to {}", path.display());
    }
    Ok(())
}

fn run_pareto_cli(cmd: Command) -> Result<(), Box<dyn std::error::Error>> {
    let Command::Pareto {
        split,
        benchmark,
        data_dir,
        aperture,
        s2_overhead_ms,
        false_lock_cap_pct,
        evs,
        noise_mode,
        corr_mode,
        regime_seeds,
        base_seed,
        threads,
        alpha_grid,
        tune,
        tune_iters,
        presets,
        ablate,
        afqw_scene,
        afqw_defocus,
        afqw_split_pupil,
        gr4w_manifest,
        gr4w_config,
        gr4w_out,
        out_json,
        out_md,
    } = cmd
    else {
        unreachable!("run_pareto_cli called on non-pareto subcommand");
    };

    let cfg = ParetoConfig {
        split: split.into(),
        benchmark: benchmark.into(),
        data_dir,
        shooting_aperture_f: aperture,
        t_s2_capture_overhead_ms: s2_overhead_ms,
        false_lock_cap_pct,
        ev_ladder: evs.unwrap_or_else(|| DEFAULT_EV_LADDER.to_vec()),
        noise_mode: noise_mode.into(),
        corr_mode: corr_mode.into(),
        base_seed,
        regime_total_seeds: regime_seeds,
        threads,
        custom_alpha_grid: alpha_grid,
        tune_selection: tune,
        tune_iters,
        frozen_preset_names: presets,
        include_classical_ablation: ablate,
        afqw: gr_sim_eval::AfqwPaths {
            scene: afqw_scene,
            defocus: afqw_defocus,
            split_pupil: afqw_split_pupil,
        },
        gr4w: gr_sim_eval::Gr4wRunPaths {
            manifest: gr4w_manifest,
            config: gr4w_config,
            out_json: gr4w_out,
        },
        ..ParetoConfig::default()
    };
    if (cfg.afqw.is_any() || cfg.gr4w.is_any()) && cfg.split == ParetoSplit::Holdout {
        return Err(Box::new(gr_sim_eval::AfqwEvalError::HoldoutForbidden));
    }

    let t0 = Instant::now();
    let report = run_gr4_pareto(&cfg)?;
    let md = format_pareto_markdown(&report);
    print!("{md}");
    println!(
        "GR IV Pareto evaluation (split={}, benchmark={}) completed in {:.3} s",
        cfg.split.slug(),
        cfg.benchmark.slug(),
        t0.elapsed().as_secs_f64()
    );
    if let Some(path) = &out_json {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, serde_json::to_string_pretty(&report)?)?;
        println!(
            "Wrote deterministic JSON Pareto report to {}",
            path.display()
        );
    }
    if let Some(path) = &out_md {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, md)?;
        println!("Wrote Markdown Pareto report to {}", path.display());
    }
    Ok(())
}

fn run_profile_cli(cmd: Command) -> Result<(), Box<dyn std::error::Error>> {
    let Command::Profile {
        camera,
        list,
        zoom_mm,
        aperture,
        nd,
        ambient_temp_c,
        dr,
        trials,
        start_seed,
        all_modes,
        pareto,
        afqw_scene,
        afqw_defocus,
        afqw_split_pupil,
        pre_s1_park_all,
        online_dr_cal,
        conj_bracket,
        data_dir,
        split,
        threads,
        json_out,
    } = cmd
    else {
        unreachable!()
    };

    if list {
        for p in gr_af_core::profiles::ALL {
            println!(
                "{:<24} {:<34} f={:>4.1}mm F/{:<3.1} pitch={:.2}um coc={:.1}um lash={:.1}st",
                p.id.as_str(),
                p.display_name.as_str(),
                p.lens.focal_length_mm,
                p.lens.min_f_number,
                p.sensor().pixel_pitch_um,
                p.lens.coc_limit_um,
                p.actuator().backlash_steps,
            );
        }
        return Ok(());
    }

    let mut profiles: Vec<gr_af_core::CameraProfile> = if camera.eq_ignore_ascii_case("all") {
        gr_af_core::profiles::ALL.iter().map(|p| **p).collect()
    } else {
        vec![load_camera_profile(&camera)?]
    };
    if let Some(fl) = zoom_mm {
        profiles = profiles
            .into_iter()
            .map(|p| p.with_zoom_mm(fl))
            .collect::<Result<Vec<_>, _>>()?;
    }

    let n_scen = ProfileScenarioKind::ALL.len() as u64;
    let trials_per_scenario = (trials.max(n_scen).div_ceil(n_scen)) as usize;
    let opts = ProfileEvalOptions {
        aperture_f: aperture,
        nd_engaged: nd,
        ambient_temp_c,
        domain_randomization: dr,
        operating_mode: None,
    };

    let afqw_paths = gr_sim_eval::AfqwPaths {
        scene: afqw_scene,
        defocus: afqw_defocus,
        split_pupil: afqw_split_pupil,
    };
    let afqw_split: ParetoSplit = split.into();
    let has_ext = pre_s1_park_all || online_dr_cal || conj_bracket;
    if afqw_paths.is_any() || has_ext {
        if afqw_split == ParetoSplit::Holdout {
            return Err(Box::new(gr_sim_eval::AfqwEvalError::HoldoutForbidden));
        }
        if !pareto {
            return Err("--afqw-* / --pre-s1-park-all / --online-dr-cal / --conj-bracket on `gr-sim profile` requires --pareto".into());
        }
    }
    let park_modes: &[gr_af_core::PreS1ParkMode] = if pre_s1_park_all {
        &[
            gr_af_core::PreS1ParkMode::Hyperfocal,
            gr_af_core::PreS1ParkMode::ExpectedTravel,
            gr_af_core::PreS1ParkMode::LogDistance,
        ]
    } else {
        &[]
    };
    let afqw_bundle = if afqw_paths.is_any() {
        Some(gr_sim_eval::AfqwHeadBundle::load(&afqw_paths)?)
    } else if has_ext {
        Some(gr_sim_eval::AfqwHeadBundle::empty())
    } else {
        None
    };

    if pareto {
        println!(
            "=== gr-sim profile --pareto | camera={camera} | {trials_per_scenario}/scenario x {n_scen} (seed={start_seed}) | temp={ambient_temp_c:.1}C | nd={nd} | dr={dr} ==="
        );
        println!(
            "{:<24} {:<15} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>18} {:>5}",
            "Camera",
            "PD",
            "Hyb3D",
            "Bay3D",
            "Sat3D",
            "BayFL2",
            "Bay95",
            "Okin3D",
            "Bayes Hit/FL/p50",
            "Safe"
        );
        let mut reps = Vec::with_capacity(profiles.len());
        for p in &profiles {
            let r = if let Some(ref bundle) = afqw_bundle {
                gr_sim_eval::benchmark_camera_profile_pareto_with_afqw_v3(
                    p,
                    trials_per_scenario,
                    start_seed,
                    &opts,
                    &gr_sim_eval::ProfileAfqwOptions {
                        bundle,
                        data_dir: data_dir.as_deref(),
                        split: afqw_split,
                        threads,
                    },
                    gr_sim_eval::ProfileClassicalExt {
                        park_modes,
                        online_dr_cal,
                        conj_bracket,
                    },
                )?
            } else {
                gr_sim_eval::benchmark_camera_profile_pareto(
                    p,
                    trials_per_scenario,
                    start_seed,
                    &opts,
                )
            };
            let c = &r.bayes_classical.canonical;
            println!(
                "{:<24} {:<15} {:>7.4} {:>7.4} {:>7.4} {:>7.4} {:>7.4} {:>7.4} {:>5.1}%/{:>4.2}%/{:>4.0}ms {:>2}/{}",
                r.camera_id,
                r.phase_detect_kind,
                r.hybrid_classical.hv_3d_qle,
                r.bayes_classical.hv_3d_qle,
                r.saturated_classical.hv_3d_qle,
                r.bayes_classical.hv_2d_p50_fl_le_2,
                r.bayes_classical.hv_2d_p95,
                r.kinematic_oracle.hv_3d_qle,
                c.hit_crit_pct,
                c.false_lock_pct,
                c.p50_lock_ms,
                r.total_safety_violations,
                r.total_kinematic_undercuts,
            );
            reps.push(r);
        }
        if let Some(path) = json_out {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            std::fs::write(&path, serde_json::to_string_pretty(&reps)? + "\n")?;
            eprintln!("wrote profile Pareto JSON to {}", path.display());
        }
        return Ok(());
    }

    println!(
        "=== gr-sim profile | camera={camera} | {trials_per_scenario}/scenario x {n_scen} (seed={start_seed}) | temp={ambient_temp_c:.1}C | nd={nd} | dr={dr} ==="
    );
    println!(
        "{:<28} {:>5} {:>7} {:>7} {:>7} {:>6} {:>7} {:>7} {:>6} {:>7} {:>6}",
        "Profile / Controller",
        "N",
        "<=1.0c",
        "<=1.0s",
        "FL%",
        "CoCum",
        "P50ms",
        "P95ms",
        "Rev",
        "Steps",
        "MTF50"
    );
    let show = |label: &str, sc: &ProfileScorecard| {
        let trunc = if label.len() > 28 {
            &label[..28]
        } else {
            label
        };
        println!(
            "{trunc:<28} {:>5} {:>6.1}% {:>6.1}% {:>6.2}% {:>6.1} {:>7.1} {:>7.1} {:>6.2} {:>7.1} {:>6.3}",
            sc.trials,
            sc.hit_crit_pct,
            sc.hit_std_pct,
            sc.false_lock_pct,
            sc.median_coc_um,
            sc.p50_lock_ms,
            sc.p95_lock_ms,
            sc.mean_reversals,
            sc.mean_steps,
            sc.mean_mtf50_ratio,
        );
    };
    let mut reports = Vec::new();
    for p in &profiles {
        let r = benchmark_camera_profile(p, trials_per_scenario, start_seed, &opts, all_modes);
        show(&format!("{}/base", r.camera_id), &r.baseline);
        show(&format!("{}/hybrid", r.camera_id), &r.hybrid);
        for m in &r.operating_modes {
            show(&format!("{}/{}", r.camera_id, m.mode.slug()), &m.scorecard);
        }
        reports.push(r);
    }
    if let Some(path) = &json_out {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, serde_json::to_string_pretty(&reports)?)?;
        println!("Wrote profile evaluation JSON to {}", path.display());
    }
    Ok(())
}

fn run_whole_system_cli(cmd: Command) -> Result<(), Box<dyn std::error::Error>> {
    use gr_sim_camera::whole_system::PowerMode;
    use gr_sim_eval::whole_system::{
        format_whole_system_markdown, run_whole_system_benchmark, GrmkTier, LoadedGrmkWeights,
        LoadedStop18kWeights, SceneSource, WholeSystemConfig, WholeSystemError,
    };
    use gr_sim_world::DatasetSplit;

    let Command::WholeSystem {
        camera,
        split,
        data_dir,
        manifest_only,
        trials_per_scenario,
        seed,
        no_dr,
        ambient_temp_c,
        primary_power_only,
        no_ablations,
        grmk_nano,
        grmk_small,
        grmk_med,
        afqw_stop18k,
        threads,
        out_json,
        out_md,
    } = cmd
    else {
        unreachable!("run_whole_system_cli called with non-WholeSystem command");
    };

    // Fail closed on `--split holdout` BEFORE any filesystem read (including weights, camera TOML, or manifest).
    let ds_split = match split {
        CliParetoSplit::Train => DatasetSplit::Train,
        CliParetoSplit::Val => DatasetSplit::Val,
        CliParetoSplit::Holdout => return Err(Box::new(WholeSystemError::HoldoutForbidden)),
    };

    let mut grmk_weights = Vec::new();
    if let Some(ref p) = grmk_nano {
        grmk_weights.push(LoadedGrmkWeights::load_file(GrmkTier::Nano, p)?);
    }
    if let Some(ref p) = grmk_small {
        grmk_weights.push(LoadedGrmkWeights::load_file(GrmkTier::Small, p)?);
    }
    if let Some(ref p) = grmk_med {
        grmk_weights.push(LoadedGrmkWeights::load_file(GrmkTier::Med, p)?);
    }
    let stop18k_weights = match afqw_stop18k {
        Some(ref p) => Some(LoadedStop18kWeights::load_file(p)?),
        None => None,
    };

    let cameras = if camera.trim().eq_ignore_ascii_case("all") {
        gr_af_core::profiles::ALL.iter().map(|p| **p).collect()
    } else {
        vec![load_camera_profile(&camera)?]
    };

    let scene_source = if manifest_only {
        SceneSource::ManifestMetadata {
            manifest_path: data_dir.join("manifest.json"),
        }
    } else {
        SceneSource::RealRgbdCache { data_dir }
    };

    let power_modes = if primary_power_only {
        vec![PowerMode::ZeroIdleReturnHome]
    } else {
        PowerMode::ALL.to_vec()
    };

    let cfg = WholeSystemConfig {
        split: ds_split,
        scene_source,
        cameras,
        trials_per_scenario,
        seed,
        domain_randomization: !no_dr,
        ambient_temp_c,
        primary_power_mode: PowerMode::ZeroIdleReturnHome,
        power_modes,
        include_ablations: !no_ablations,
        grmk_weights,
        stop18k_weights,
        threads,
        ..WholeSystemConfig::default()
    };

    let t0 = Instant::now();
    let report = run_whole_system_benchmark(&cfg)?;
    let md = format_whole_system_markdown(&report);
    print!("{md}");
    println!(
        "\nWhole-system benchmark (split={}, source={}, trials={}) completed in {:.3} s",
        report.split,
        report.scene_source,
        report.total_trials_executed,
        t0.elapsed().as_secs_f64()
    );
    if let Some(path) = &out_json {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, serde_json::to_string_pretty(&report)?)?;
        println!(
            "Wrote deterministic JSON whole-system report to {}",
            path.display()
        );
    }
    if let Some(path) = &out_md {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, md)?;
        println!(
            "Wrote plain-English Markdown scorecard to {}",
            path.display()
        );
    }
    Ok(())
}

fn run_tracking_bench_cli(cmd: Command) -> Result<(), Box<dyn std::error::Error>> {
    use gr_sim_eval::tracking_bench::{
        compare_reports, format_comparison_table, format_tracking_markdown,
        format_tracking_summary_table, fuji_afc_set_from_index, load_report_json,
        resolve_tracking_cameras_with_profiles, run_tracking_benchmark, save_report_json,
        AxialShiftPolicy, HillclimbGatePolicy, TrackingBenchConfig, TrackingBenchError,
        TrackingScenario, TrackingSceneSource, DEFAULT_TRACKING_TRIALS_PER_SCENARIO,
        QUICK_TRACKING_TRIALS_PER_SCENARIO,
    };
    use gr_sim_eval::whole_system::{GrmkTier, LoadedGrmkWeights};
    use gr_sim_world::DatasetSplit;

    let Command::TrackingBench {
        camera,
        split,
        unlock_holdout,
        data_dir,
        offline,
        quick,
        scenario,
        trials_per_scenario,
        seed,
        no_dr,
        ambient_temp_c,
        axial_shift,
        verified_profiles,
        fuji_afc_set,
        include_modular,
        no_oracle,
        grmk_nano,
        grmk_small,
        grmk_med,
        threads,
        save_json,
        out_md,
        compare,
        compare_arm,
        min_composite_gain,
    } = cmd
    else {
        unreachable!("run_tracking_bench_cli called with non-TrackingBench command");
    };

    // Fail closed on sealed `--split holdout` BEFORE any filesystem access.
    let ds_split = match split {
        CliParetoSplit::Train => DatasetSplit::Train,
        CliParetoSplit::Val => DatasetSplit::Val,
        CliParetoSplit::Holdout => {
            if !unlock_holdout {
                return Err(Box::new(TrackingBenchError::HoldoutSealed));
            }
            DatasetSplit::LockedHoldout
        }
    };

    let cam_sel = if quick && camera.trim().eq_ignore_ascii_case("all") {
        "quick"
    } else {
        camera.as_str()
    };
    let cameras = resolve_tracking_cameras_with_profiles(cam_sel, verified_profiles)?;
    let fuji_set = fuji_afc_set_from_index(fuji_afc_set)?;

    let scen_trim = scenario.trim();
    let scenarios = if scen_trim.eq_ignore_ascii_case("all") {
        TrackingScenario::ALL.to_vec()
    } else if scen_trim.eq_ignore_ascii_case("dynamic") {
        TrackingScenario::DYNAMIC.to_vec()
    } else if scen_trim.eq_ignore_ascii_case("tap") {
        TrackingScenario::TAP.to_vec()
    } else {
        let mut list = Vec::new();
        for tok in scen_trim.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            let sc = TrackingScenario::from_slug(t).ok_or_else(|| {
                TrackingBenchError::InvalidConfig(format!("unknown scenario '{t}'"))
            })?;
            if !list.contains(&sc) {
                list.push(sc);
            }
        }
        list
    };

    let scene_source = match data_dir {
        Some(dir) => TrackingSceneSource::resolve_data_dir(dir, offline)?,
        None => {
            let default_manifest = PathBuf::from("data/manifest.json");
            if !offline && PathBuf::from("data/cache/rgbd").is_dir() && default_manifest.is_file() {
                TrackingSceneSource::RealRgbdCache {
                    data_dir: PathBuf::from("data"),
                }
            } else if default_manifest.is_file() {
                TrackingSceneSource::ManifestOffline {
                    manifest_path: default_manifest,
                }
            } else {
                TrackingSceneSource::PureOffline
            }
        }
    };

    let mut grmk_weights = Vec::new();
    if let Some(ref p) = grmk_nano {
        grmk_weights.push(LoadedGrmkWeights::load_file(GrmkTier::Nano, p)?);
    }
    if let Some(ref p) = grmk_small {
        grmk_weights.push(LoadedGrmkWeights::load_file(GrmkTier::Small, p)?);
    }
    if let Some(ref p) = grmk_med {
        grmk_weights.push(LoadedGrmkWeights::load_file(GrmkTier::Med, p)?);
    }

    let n_trials = trials_per_scenario.unwrap_or(if quick {
        QUICK_TRACKING_TRIALS_PER_SCENARIO
    } else {
        DEFAULT_TRACKING_TRIALS_PER_SCENARIO
    });

    let cfg = TrackingBenchConfig {
        split: ds_split,
        unlock_holdout,
        scene_source,
        cameras,
        scenarios,
        trials_per_scenario: n_trials,
        seed,
        domain_randomization: !no_dr,
        ambient_temp_c,
        axial_shift: if axial_shift {
            AxialShiftPolicy::AutoIbisVernier
        } else {
            AxialShiftPolicy::Off
        },
        verified_profiles,
        fuji_afc_set: fuji_set,
        include_modular,
        include_oracle: !no_oracle,
        grmk_weights,
        quick,
        threads,
    };

    let t0 = Instant::now();
    let report = run_tracking_benchmark(&cfg)?;
    let elapsed_s = t0.elapsed().as_secs_f64();

    print!("{}", format_tracking_summary_table(&report));
    println!("Wall-clock: {elapsed_s:.3} s (threads={threads})");

    if let Some(ref path) = save_json {
        save_report_json(&report, path)?;
        println!("Saved deterministic JSON report to {}", path.display());
    }
    if let Some(ref path) = out_md {
        let md = format_tracking_markdown(&report);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, md)?;
        println!("Saved Markdown report to {}", path.display());
    }
    if let Some(ref base_path) = compare {
        let baseline = load_report_json(base_path)?;
        let policy = HillclimbGatePolicy {
            min_composite_gain,
            ..HillclimbGatePolicy::default()
        };
        let cmp = compare_reports(&baseline, &report, &compare_arm, &policy);
        print!("{}", format_comparison_table(&cmp));
        if !cmp.verdict.is_keep() {
            std::process::exit(2);
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if let Some(cmd) = args.command {
        return match cmd {
            Command::Pareto { .. } => run_pareto_cli(cmd),
            Command::Profile { .. } => run_profile_cli(cmd),
            Command::WholeSystem { .. } => run_whole_system_cli(cmd),
            Command::TrackingBench { .. } => run_tracking_bench_cli(cmd),
            other => run_rgbd_cli(other),
        };
    }
    if let Some(camera) = args.camera {
        return run_profile_cli(Command::Profile {
            camera,
            list: false,
            zoom_mm: args.zoom_mm,
            aperture: None,
            nd: false,
            ambient_temp_c: 22.0,
            dr: false,
            trials: args.holdout_trials,
            start_seed: args.holdout_start,
            all_modes: false,
            pareto: false,
            afqw_scene: None,
            afqw_defocus: None,
            afqw_split_pupil: None,
            pre_s1_park_all: false,
            online_dr_cal: false,
            conj_bracket: false,
            data_dir: None,
            split: CliParetoSplit::Val,
            threads: DEFAULT_RGBD_THREADS,
            json_out: args.json_out,
        });
    }
    let val_start = args.train_trials.max(5_000);
    let val_end = val_start
        .checked_add(args.val_trials)
        .ok_or("val seed range overflows u64")?;
    let holdout_end = args
        .holdout_start
        .checked_add(args.holdout_trials)
        .ok_or("holdout seed range overflows u64")?;
    let split = SeedSplit::new(
        SeedRange::new(0, args.train_trials),
        SeedRange::new(val_start, val_end),
        SeedRange::new(args.holdout_start, holdout_end),
    )?;

    let t0 = Instant::now();
    let optics = AnalyticDefocusOptics::default();
    let mut reports = Vec::with_capacity(CameraModel::ALL.len());

    for model in CameraModel::ALL {
        let spec = model.spec();
        let mut stock = BaselineAfController::new();
        let (stock_holdout, stock_per_regime) =
            evaluate_suite(spec, split.locked_holdout(), &optics, &mut stock);

        let init_params = HybridAfParams::for_profile(gr_sim_camera::profile_for_model(spec.model));
        let mut cand = HybridAfController::new(init_params);
        let (candidate_default_holdout, candidate_default_per_regime) =
            evaluate_suite(spec, split.locked_holdout(), &optics, &mut cand);

        let hc = if args.hill_climb_iters > 0 {
            let cfg = HillClimbConfig {
                split,
                optimizer_seed: args.optimizer_seed,
                iterations: args.hill_climb_iters,
                weights: ObjectiveWeights::default(),
            };
            Some(hill_climb(spec, init_params, &cfg, &optics))
        } else {
            None
        };

        reports.push(ModelReport {
            model,
            stock_holdout,
            stock_per_regime,
            candidate_default_holdout,
            candidate_default_per_regime,
            hill_climb: hc,
        });
    }
    let elapsed = t0.elapsed();

    println!(
        "=== gr-sim | 14-regime locked holdout [{}, {}) | train [{}, {}) | val [{}, {}) ===",
        split.locked_holdout().start,
        split.locked_holdout().end,
        split.train().start,
        split.train().end,
        split.val().start,
        split.val().end,
    );
    println!(
        "CoC: crit = 8.0 um (KB588/KB609) / 7.5 um (KB636), std = 19.0 um; FL = Locked & |err| > 1.5x crit CoC"
    );
    println!(
        "{:<22} {:>6} {:>7} {:>7} {:>7} {:>7} {:>6} {:>6} {:>6} {:>6} {:>9} {:>6} {:>5}",
        "Model / Controller",
        "N",
        "<=0.5c",
        "<=1.0c",
        "<=1.0s",
        "FL%",
        "BG%",
        "Noise%",
        "P50ms",
        "P95ms",
        "Rev μ/p95",
        "Pulses",
        "MTF50"
    );
    println!("{}", "-".repeat(118));

    for r in &reports {
        let code = r.model.code();
        print_row(&format!("{code} stock"), &r.stock_holdout);
        print_row(
            &format!("{code} cand-default"),
            &r.candidate_default_holdout,
        );
        if let Some(hc) = &r.hill_climb {
            print_row(&format!("{code} cand-tuned"), &hc.holdout_scorecard);
            println!(
                "  [{code} hill-climb] iters={} accepted={} train {:.2}->{:.2} val {:.2}->{:.2} total_pulses={} safety_viol={} max_pps={}",
                hc.iterations,
                hc.train_accepted_steps,
                hc.initial_train_score,
                hc.best_train_score,
                hc.initial_val_score,
                hc.selected_val_score,
                hc.holdout_scorecard.total_pulses,
                hc.holdout_scorecard.safety_violations,
                hc.holdout_scorecard.max_applied_pps,
            );
        }
        if args.per_regime {
            let best_per = r
                .hill_climb
                .as_ref()
                .map_or(&r.candidate_default_per_regime, |h| &h.holdout_per_regime);
            println!("  --- {code} per-regime (stock vs selected candidate) ---");
            for (sr, cr) in r.stock_per_regime.iter().zip(best_per.iter()) {
                print_row(&format!("  S:{}", sr.scenario.label()), &sr.scorecard);
                print_row(&format!("  C:{}", cr.scenario.label()), &cr.scorecard);
            }
        }
        println!("{}", "-".repeat(118));
    }

    let total_holdout: usize = reports
        .iter()
        .map(|r| {
            r.stock_holdout.trials
                + r.candidate_default_holdout.trials
                + r.hill_climb
                    .as_ref()
                    .map_or(0, |h| h.holdout_scorecard.trials)
        })
        .sum();
    println!(
        "Completed {total_holdout} locked-holdout trials (+ train/val hill-climb) in {:.3} s",
        elapsed.as_secs_f64()
    );

    if let Some(path) = &args.json_out {
        let summary = BenchSummary {
            split,
            models: reports,
        };
        let json = serde_json::to_string_pretty(&summary)?;
        fs::write(path, json)?;
        println!("Wrote deterministic JSON summary to {}", path.display());
    }

    Ok(())
}
