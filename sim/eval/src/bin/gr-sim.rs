use clap::Parser;
use gr_af_core::{CandidateController, CandidateParams, StockController};
use gr_fw::CameraModel;
use gr_sim_camera::AnalyticDefocusOptics;
use gr_sim_eval::{
    evaluate_suite, hill_climb, HillClimbConfig, HillClimbReport, ObjectiveWeights,
    RegimeScorecard, Scorecard, SeedRange, SeedSplit,
};
use serde::Serialize;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Parser)]
#[command(
    name = "gr-sim",
    about = "Deterministic 14-regime closed-loop Ricoh GR AF benchmark & 3-way-split hill-climber"
)]
struct Args {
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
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
        let mut stock = StockController::new();
        let (stock_holdout, stock_per_regime) =
            evaluate_suite(spec, split.locked_holdout(), &optics, &mut stock);

        let init_params = CandidateParams::for_spec(&spec);
        let mut cand = CandidateController::new(init_params);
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
