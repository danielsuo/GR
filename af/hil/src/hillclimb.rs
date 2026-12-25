//! Safe interleaved `Stock`-vs-`Candidate` trust-region Pareto hill-climber.
//!
//! Runs strictly inside a bounded trial budget (default `<= 60` tethered trials,
//! `0` mechanical shutter actuations) through [`GuardedTransport`]:
//! - Randomizes initial actuator defocus `p_0` within `[pos_min, pos_max]` across
//!   a validation scene pool (explicitly refusing `holdout` split labels).
//! - Interleaves paired `Stock` control trials with `Candidate` proposals on
//!   identical `(scene_index, initial_pos_steps, f_number)` tuples so ambient
//!   drift and hard scenes cancel in paired differences.
//! - Tracks closed-loop sharpness (`mtf50_retention`), lock latency (`lock_ms`),
//!   actuator energy (`energy_mj`), false-lock rate, and 2D `(quality, lock_ms)`
//!   dominated Pareto hypervolume.
//! - Immediately rolls back any candidate that increases false-lock rate above the
//!   safety margin or violates latency ceiling, shrinking the trust-region radius.
//! - Reverts the device cleanly to `Stock` on termination (or errors) unless
//!   `keep_winner_loaded` is explicitly requested and the winner beat `Stock`.

use serde::{Deserialize, Serialize};

use crate::safety::GuardedTransport;
use crate::sysid::BodyCalibration;
use crate::transport::{
    ControllerSlot, HotSwapReceipt, PhaseSensorKind, TetherError, TetherTransport, TrialOutcome,
    TrialRequest, TuneVector,
};

/// Configuration for a safe interleaved A/B trust-region Pareto hill-climb.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HillClimbConfig {
    /// Dataset/scene split label; `"holdout"` is unconditionally rejected.
    pub split_label: String,
    /// Hard total tethered trial budget (counting BOTH `Stock` and `Candidate` trials).
    pub max_trials: usize,
    /// Number of paired evaluation scenes per candidate evaluation mini-batch.
    pub batch_size: usize,
    /// Number of distinct validation scenes available on the rig/sim.
    pub scene_count: u32,
    /// Reference latency ceiling (`ms`) used for normalized Pareto utility & HV.
    pub latency_ref_ms: f64,
    /// Reference energy ceiling (`mJ`) used for 3D energy tie-breaking.
    pub energy_ref_mj: f64,
    /// Minimum utility improvement required to promote a candidate over incumbent.
    pub min_accept_gain: f64,
    /// Maximum tolerated false-lock rate increase over incumbent during search.
    pub max_false_lock_slack: f64,
    /// Initial dimensionless trust-region radius (`0.05..=1.0`).
    pub initial_radius: f64,
    /// Minimum trust-region radius before early convergence stop.
    pub min_radius: f64,
    /// Deterministic PRNG seed for randomized initial defocus `p_0` and scene order.
    pub seed: u64,
    /// Optional aperture menu cycled across trials (`f_number`); empty uses lens open + +2 EV stops.
    pub apertures: Vec<f64>,
    /// Leave winning candidate active on exit (default `false` -> auto-revert to `Stock`).
    pub keep_winner_loaded: bool,
}

impl Default for HillClimbConfig {
    fn default() -> Self {
        Self {
            split_label: "val".to_string(),
            max_trials: 60,
            batch_size: 4,
            scene_count: 12,
            latency_ref_ms: 400.0,
            energy_ref_mj: 250.0,
            min_accept_gain: 0.004,
            max_false_lock_slack: 0.02,
            initial_radius: 0.55,
            min_radius: 0.04,
            seed: 0xAF01_6899,
            apertures: Vec::new(),
            keep_winner_loaded: false,
        }
    }
}

/// Aggregated closed-loop Pareto metrics over a set of trials.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ParetoMetrics {
    pub trial_count: usize,
    /// Mean normalized MTF50 retention (`0.0..=1.0`, higher is sharper).
    pub mean_quality: f64,
    /// Mean S1-to-lock latency (`ms`, lower is faster).
    pub mean_lock_ms: f64,
    /// Mean actuator energy (`mJ`, lower is cooler/longer battery).
    pub mean_energy_mj: f64,
    /// Fraction of trials with missed/false lock (`0.0..=1.0`, lower is safer).
    pub false_lock_rate: f64,
    /// Scalarized Pareto utility (`higher is better`, in `[0.0, 1.0]`).
    pub utility: f64,
    /// 2D dominated Pareto hypervolume against `(quality=0, lock_ms=latency_ref_ms)`.
    pub hypervolume_2d: f64,
}

/// One logged iteration of the interleaved A/B trust-region search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HillClimbStep {
    pub step_index: usize,
    pub coordinate: String,
    pub radius: f64,
    pub candidate_tune: TuneVector,
    pub candidate_metrics: ParetoMetrics,
    pub paired_stock_metrics: Option<ParetoMetrics>,
    pub accepted: bool,
    pub rollback_reason: Option<String>,
    pub swap_latency_us: u32,
}

/// Final report from [`run_hillclimb`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HillClimbReport {
    pub camera_id: String,
    pub lens_id: String,
    pub split_label: String,
    pub seeded_from_calibration: bool,
    pub initial_tune: TuneVector,
    pub best_tune: TuneVector,
    pub initial_candidate_metrics: ParetoMetrics,
    pub best_candidate_metrics: ParetoMetrics,
    pub interleaved_stock_metrics: ParetoMetrics,
    /// Paired `Candidate - Stock` utility advantage of the final winner.
    pub utility_gain_vs_initial: f64,
    pub utility_gain_vs_stock: f64,
    pub total_trials: usize,
    pub candidate_trials: usize,
    pub stock_trials: usize,
    pub accepted_steps: usize,
    pub rolled_back_steps: usize,
    pub max_hotswap_latency_us: u32,
    pub shutter_actuations: u32,
    pub safety_violations: u64,
    pub reverted_to_stock: bool,
    pub history: Vec<HillClimbStep>,
}

/// Evaluates `outcomes` into [`ParetoMetrics`] against `(latency_ref_ms, energy_ref_mj)`.
pub fn summarize_pareto(
    outcomes: &[TrialOutcome],
    latency_ref_ms: f64,
    energy_ref_mj: f64,
) -> ParetoMetrics {
    if outcomes.is_empty() {
        return ParetoMetrics {
            trial_count: 0,
            mean_quality: 0.0,
            mean_lock_ms: latency_ref_ms,
            mean_energy_mj: energy_ref_mj,
            false_lock_rate: 1.0,
            utility: 0.0,
            hypervolume_2d: 0.0,
        };
    }
    let n = outcomes.len() as f64;
    let lat_ref = latency_ref_ms.max(10.0);
    let eng_ref = energy_ref_mj.max(1.0);
    let mean_quality = outcomes
        .iter()
        .map(TrialOutcome::mtf50_retention)
        .sum::<f64>()
        / n;
    let mean_lock_ms = outcomes
        .iter()
        .map(|o| o.lock_latency_ms.max(0.0))
        .sum::<f64>()
        / n;
    let mean_energy_mj = outcomes.iter().map(|o| o.energy_mj.max(0.0)).sum::<f64>() / n;
    let false_locks = outcomes.iter().filter(|o| o.is_false_lock()).count();
    let false_lock_rate = false_locks as f64 / n;

    let speed_score = (1.0 - (mean_lock_ms / lat_ref)).clamp(0.0, 1.0);
    let energy_score = (1.0 - (mean_energy_mj / eng_ref)).clamp(0.0, 1.0);
    // Sharpness-first Pareto utility with speed, energy, and false-lock penalty.
    let raw_utility =
        0.72 * mean_quality + 0.22 * speed_score + 0.06 * energy_score - 0.35 * false_lock_rate;
    let utility = raw_utility.clamp(0.0, 1.0);
    let q_eff = (mean_quality * (1.0 - 0.5 * false_lock_rate)).clamp(0.0, 1.0);
    let hypervolume_2d = compute_2d_hv(&[(q_eff, speed_score)]);

    ParetoMetrics {
        trial_count: outcomes.len(),
        mean_quality,
        mean_lock_ms,
        mean_energy_mj,
        false_lock_rate,
        utility,
        hypervolume_2d,
    }
}

/// Computes dominated 2D hypervolume in `[0, 1]^2` relative to origin `(0, 0)`.
pub fn compute_2d_hv(points: &[(f64, f64)]) -> f64 {
    let mut pts: Vec<(f64, f64)> = points
        .iter()
        .filter(|(q, s)| q.is_finite() && s.is_finite() && *q > 0.0 && *s > 0.0)
        .map(|(q, s)| (q.clamp(0.0, 1.0), s.clamp(0.0, 1.0)))
        .collect();
    if pts.is_empty() {
        return 0.0;
    }
    pts.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut area = 0.0;
    let mut best_s = 0.0;
    for (q, s) in pts {
        if s > best_s {
            area += q * (s - best_s);
            best_s = s;
        }
    }
    area
}

/// Evaluates a fixed [`TuneVector`] across a deterministic validation batch
/// (used for before/after comparison and DR-to-nominal gap verification).
pub fn evaluate_tune_on_suite<T: TetherTransport>(
    transport: &mut GuardedTransport<T>,
    tune: &TuneVector,
    suite: &[TrialRequest],
    latency_ref_ms: f64,
    energy_ref_mj: f64,
) -> Result<ParetoMetrics, TetherError> {
    let payload = tune.to_hotswap_payload()?;
    let _ = transport.hot_swap(&payload)?;
    let _ = transport.set_controller_slot(ControllerSlot::Candidate)?;
    let mut outcomes = Vec::with_capacity(suite.len());
    for req in suite {
        outcomes.push(transport.run_af_trial(req)?);
    }
    let _ = transport.set_controller_slot(ControllerSlot::Stock)?;
    Ok(summarize_pareto(&outcomes, latency_ref_ms, energy_ref_mj))
}

/// Builds a deterministic randomized-start validation trial suite inside `[pos_min, pos_max]`.
pub fn build_trial_suite(
    pos_min_steps: i32,
    pos_max_steps: i32,
    min_f_number: f64,
    max_f_number: f64,
    scene_count: u32,
    trial_count: usize,
    seed: u64,
) -> Vec<TrialRequest> {
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let lo = pos_min_steps + ((pos_max_steps - pos_min_steps) / 20);
    let hi = (pos_max_steps - ((pos_max_steps - pos_min_steps) / 20)).max(lo + 1);
    let span = (hi - lo) as u64 + 1;
    let f_mid = (min_f_number * std::f64::consts::SQRT_2).clamp(min_f_number, max_f_number);
    let f_stop = (min_f_number * 2.0).clamp(min_f_number, max_f_number);
    let f_menu = [min_f_number, min_f_number, f_mid, f_stop];
    let n_scenes = scene_count.max(1);

    let mut out = Vec::with_capacity(trial_count);
    for i in 0..trial_count {
        let r0 = next_u64(&mut rng);
        let r1 = next_u64(&mut rng);
        let init_pos = lo + (r0 % span) as i32;
        let f_number = f_menu[i % f_menu.len()];
        out.push(TrialRequest {
            scene_index: (i as u32) % n_scenes,
            initial_pos_steps: init_pos,
            roi_x_norm: 0.5,
            roi_y_norm: 0.5,
            f_number,
            capture_raw_still: false,
            trial_seed: r1,
        });
    }
    out
}

/// Runs the safe interleaved `Stock`-vs-`Candidate` trust-region Pareto hill-climber.
///
/// If `calibration` is provided, its [`crate::sysid::CalibrationStamp`] is first
/// validated against `transport` (failing closed if the body or attached lens
/// changed!), then evaluated against the uncalibrated nominal baseline so even a
/// degraded calibration can never regress safety.
#[allow(clippy::too_many_lines)]
pub fn run_hillclimb<T: TetherTransport>(
    transport: &mut GuardedTransport<T>,
    cfg: &HillClimbConfig,
    calibration: Option<&BodyCalibration>,
) -> Result<HillClimbReport, TetherError> {
    let split = cfg.split_label.trim();
    if !split.eq_ignore_ascii_case("val") && !split.eq_ignore_ascii_case("train") {
        return Err(TetherError::InvalidArgument(format!(
            "hill-climbing split `{split}` is forbidden; only `val` or `train` is permitted (never `holdout`)"
        )));
    }
    if !cfg.min_radius.is_finite() || cfg.min_radius <= 0.0 || cfg.min_radius > 0.5 {
        return Err(TetherError::InvalidArgument(format!(
            "hillclimb min_radius {} must be finite in (0.0, 0.5]",
            cfg.min_radius
        )));
    }
    if !cfg.initial_radius.is_finite() || cfg.initial_radius < cfg.min_radius {
        return Err(TetherError::InvalidArgument(format!(
            "hillclimb initial_radius {} must be finite and >= min_radius {}",
            cfg.initial_radius, cfg.min_radius
        )));
    }
    if cfg.max_trials < 6 {
        return Err(TetherError::InvalidArgument(
            "hillclimb max_trials must be >= 6".to_string(),
        ));
    }
    if cfg.batch_size == 0 {
        return Err(TetherError::InvalidArgument(
            "hillclimb batch_size must be >= 1".to_string(),
        ));
    }

    if let Some(cal) = calibration {
        cal.stamp.validate_against(transport)?;
    }

    let caps = transport.caps().clone();
    let lim = transport.limits().clone();
    let violations_before = transport.audit().rejected_commands;
    let shutter_before = transport.audit().shutter_actuations;
    let stroke = f64::from(lim.pos_max_steps - lim.pos_min_steps).max(60.0);
    let max_lash = (caps.lens.nominal_backlash_steps * 2.2 + 8.0).clamp(6.0, 48.0);
    let default_fine = if caps.phase_kind.has_phase() {
        2.5
    } else {
        4.5
    };
    let initial_tune = TuneVector::nominal(caps.lens.nominal_backlash_steps, default_fine)
        .clamped(max_lash, stroke);

    // Fixed paired evaluation anchor mini-batch for variance-reduced comparisons.
    let batch_n = cfg.batch_size.min(cfg.max_trials / 4).max(2);
    let mut anchor_batch = build_trial_suite(
        lim.pos_min_steps,
        lim.pos_max_steps,
        caps.lens.min_f_number,
        caps.lens.max_f_number,
        cfg.scene_count,
        batch_n,
        cfg.seed,
    );
    if !cfg.apertures.is_empty() {
        for (i, req) in anchor_batch.iter_mut().enumerate() {
            req.f_number = cfg.apertures[i % cfg.apertures.len()]
                .clamp(caps.lens.min_f_number, caps.lens.max_f_number);
        }
    }

    let mut total_trials = 0usize;
    let mut stock_outcomes: Vec<TrialOutcome> = Vec::new();
    let mut cand_trials = 0usize;
    let mut max_swap_us = 0u32;
    let mut history: Vec<HillClimbStep> = Vec::new();
    let mut accepted_steps = 0usize;
    let mut rolled_back_steps = 0usize;

    // Step 0: Interleaved paired baseline — alternating Stock and initial Candidate
    // on identical anchor requests.
    let init_swap = swap_tune(transport, &initial_tune, &mut max_swap_us)?;
    let _ = init_swap;
    let mut init_cand_outcomes = Vec::with_capacity(batch_n);
    for (k, req) in anchor_batch.iter().enumerate() {
        if total_trials + 2 > cfg.max_trials {
            break;
        }
        // Interleave order AB / BA to cancel monotonic thermal/lighting drift.
        if k % 2 == 0 {
            let _ = transport.set_controller_slot(ControllerSlot::Stock)?;
            stock_outcomes.push(transport.run_af_trial(req)?);
            let _ = transport.set_controller_slot(ControllerSlot::Candidate)?;
            init_cand_outcomes.push(transport.run_af_trial(req)?);
        } else {
            let _ = transport.set_controller_slot(ControllerSlot::Candidate)?;
            init_cand_outcomes.push(transport.run_af_trial(req)?);
            let _ = transport.set_controller_slot(ControllerSlot::Stock)?;
            stock_outcomes.push(transport.run_af_trial(req)?);
        }
        total_trials += 2;
        cand_trials += 1;
    }

    let initial_metrics =
        summarize_pareto(&init_cand_outcomes, cfg.latency_ref_ms, cfg.energy_ref_mj);
    let mut best_tune = initial_tune;
    let mut best_metrics = initial_metrics;

    // Step 1 (optional): Evaluate calibration-seeded candidate if provided.
    if let Some(cal) = calibration {
        if total_trials + anchor_batch.len() <= cfg.max_trials {
            let cal_tune = cal.to_tune_vector(stroke).clamped(max_lash, stroke);
            let rcpt = swap_tune(transport, &cal_tune, &mut max_swap_us)?;
            let (c_out, s_out) = run_interleaved_eval(
                transport,
                &anchor_batch,
                cfg.max_trials - total_trials,
                true,
                history.len(),
            )?;
            cand_trials += c_out.len();
            total_trials += c_out.len() + s_out.len();
            let paired_stock = if s_out.is_empty() {
                None
            } else {
                let sm = summarize_pareto(&s_out, cfg.latency_ref_ms, cfg.energy_ref_mj);
                stock_outcomes.extend(s_out);
                Some(sm)
            };
            let cm = summarize_pareto(&c_out, cfg.latency_ref_ms, cfg.energy_ref_mj);
            let (ok, reason) = accept_gate(&best_metrics, &cm, cfg);
            if ok {
                best_tune = cal_tune;
                best_metrics = cm;
                accepted_steps += 1;
            } else {
                let _ = swap_tune(transport, &best_tune, &mut max_swap_us)?;
                rolled_back_steps += 1;
            }
            history.push(HillClimbStep {
                step_index: history.len(),
                coordinate: "sysid_seed".to_string(),
                radius: cfg.initial_radius,
                candidate_tune: cal_tune,
                candidate_metrics: cm,
                paired_stock_metrics: paired_stock,
                accepted: ok,
                rollback_reason: reason,
                swap_latency_us: rcpt.swap_latency_us,
            });
        }
    }

    // Step 2: Coordinate trust-region Pareto search with interleaved Stock sentinel controls.
    let coords = search_coordinates(
        caps.phase_kind,
        caps.lens.nominal_backlash_steps,
        calibration.is_some(),
    );
    let mut radius = if calibration.is_some() {
        (cfg.initial_radius * 0.45).clamp(cfg.min_radius, 0.5)
    } else {
        cfg.initial_radius.clamp(cfg.min_radius, 1.0)
    };
    let mut coord_cursor = 0usize;
    let mut dirs: Vec<f64> = vec![1.0; coords.len()];
    let mut flipped_axis = false;
    let mut rejections_in_cycle = 0usize;

    while total_trials + anchor_batch.len() <= cfg.max_trials && radius >= cfg.min_radius {
        let (name, base_scale) = coords[coord_cursor];
        let sign = dirs[coord_cursor];
        let delta = sign * radius * base_scale;
        let proposal = perturb_tune(best_tune, name, delta, max_lash, stroke);

        // Skip zero-effect boundary-clamped proposals without wasting tethered trials.
        if tunes_nearly_equal(&proposal, &best_tune) {
            if !flipped_axis {
                dirs[coord_cursor] = -sign;
                flipped_axis = true;
            } else {
                dirs[coord_cursor] = -sign;
                flipped_axis = false;
                coord_cursor = (coord_cursor + 1) % coords.len();
            }
            rejections_in_cycle += 1;
            if rejections_in_cycle >= 2 * coords.len() {
                radius *= 0.55;
                rejections_in_cycle = 0;
            }
            continue;
        }

        let rcpt = swap_tune(transport, &proposal, &mut max_swap_us)?;
        // Include 1 interleaved paired Stock sentinel every other step so Stock
        // drift is monitored throughout the session while conserving trial budget.
        let remaining = cfg.max_trials - total_trials;
        let include_stock = history.len().is_multiple_of(2) && (remaining > anchor_batch.len());
        let (c_out, s_out) = run_interleaved_eval(
            transport,
            &anchor_batch,
            remaining,
            include_stock,
            history.len(),
        )?;
        cand_trials += c_out.len();
        total_trials += c_out.len() + s_out.len();
        let paired_stock = if s_out.is_empty() {
            None
        } else {
            let sm = summarize_pareto(&s_out, cfg.latency_ref_ms, cfg.energy_ref_mj);
            stock_outcomes.extend(s_out);
            Some(sm)
        };

        let cm = summarize_pareto(&c_out, cfg.latency_ref_ms, cfg.energy_ref_mj);
        let (ok, reason) = accept_gate(&best_metrics, &cm, cfg);
        if ok {
            best_tune = proposal;
            best_metrics = cm;
            accepted_steps += 1;
            flipped_axis = false;
            rejections_in_cycle = 0;
            // Advance to next coordinate while preserving this axis's winning sign.
            coord_cursor = (coord_cursor + 1) % coords.len();
        } else {
            rolled_back_steps += 1;
            // Immediately re-install `best_tune` in the Candidate slot on rejection
            // (mirrors Step 1 rollback so the live Candidate slot never retains a reject).
            let _ = swap_tune(transport, &best_tune, &mut max_swap_us)?;
            // Probe the opposite sign on this coordinate before advancing (works regardless
            // of whether the preferred sign entering this axis was `+1.0` or `-1.0`!).
            if !flipped_axis {
                dirs[coord_cursor] = -sign;
                flipped_axis = true;
            } else {
                dirs[coord_cursor] = -sign;
                flipped_axis = false;
                coord_cursor = (coord_cursor + 1) % coords.len();
            }
            rejections_in_cycle += 1;
            if rejections_in_cycle >= 2 * coords.len() {
                radius *= 0.55;
                rejections_in_cycle = 0;
            }
        }

        history.push(HillClimbStep {
            step_index: history.len(),
            coordinate: name.to_string(),
            radius,
            candidate_tune: proposal,
            candidate_metrics: cm,
            paired_stock_metrics: paired_stock,
            accepted: ok,
            rollback_reason: reason,
            swap_latency_us: rcpt.swap_latency_us,
        });
    }

    let stock_metrics = summarize_pareto(&stock_outcomes, cfg.latency_ref_ms, cfg.energy_ref_mj);
    let beat_stock = best_metrics.utility >= stock_metrics.utility
        && best_metrics.false_lock_rate <= stock_metrics.false_lock_rate + cfg.max_false_lock_slack;

    let reverted_to_stock = if cfg.keep_winner_loaded && beat_stock {
        let _ = swap_tune(transport, &best_tune, &mut max_swap_us)?;
        let _ = transport.set_controller_slot(ControllerSlot::Candidate)?;
        false
    } else {
        let _ = transport.revert_to_stock()?;
        true
    };

    let safety_violations = transport
        .audit()
        .rejected_commands
        .saturating_sub(violations_before);
    let shutter_used = transport
        .audit()
        .shutter_actuations
        .saturating_sub(shutter_before);

    Ok(HillClimbReport {
        camera_id: caps.camera_id,
        lens_id: caps.lens.lens_id,
        split_label: cfg.split_label.clone(),
        seeded_from_calibration: calibration.is_some(),
        initial_tune,
        best_tune,
        initial_candidate_metrics: initial_metrics,
        best_candidate_metrics: best_metrics,
        interleaved_stock_metrics: stock_metrics,
        utility_gain_vs_initial: best_metrics.utility - initial_metrics.utility,
        utility_gain_vs_stock: best_metrics.utility - stock_metrics.utility,
        total_trials,
        candidate_trials: cand_trials,
        stock_trials: stock_outcomes.len(),
        accepted_steps,
        rolled_back_steps,
        max_hotswap_latency_us: max_swap_us,
        shutter_actuations: shutter_used,
        safety_violations,
        reverted_to_stock,
        history,
    })
}

fn swap_tune<T: TetherTransport>(
    transport: &mut GuardedTransport<T>,
    tune: &TuneVector,
    max_swap_us: &mut u32,
) -> Result<HotSwapReceipt, TetherError> {
    let payload = tune.to_hotswap_payload()?;
    let rcpt = transport.hot_swap(&payload)?;
    *max_swap_us = (*max_swap_us).max(rcpt.swap_latency_us);
    Ok(rcpt)
}

fn run_interleaved_eval<T: TetherTransport>(
    transport: &mut GuardedTransport<T>,
    batch: &[TrialRequest],
    budget_left: usize,
    include_one_stock_sentinel: bool,
    step_idx: usize,
) -> Result<(Vec<TrialOutcome>, Vec<TrialOutcome>), TetherError> {
    let mut cand = Vec::with_capacity(batch.len());
    let mut stock = Vec::new();
    let mut used = 0usize;
    let sentinel_slot = if batch.is_empty() {
        0
    } else {
        step_idx % batch.len()
    };

    for (i, req) in batch.iter().enumerate() {
        if include_one_stock_sentinel && i == sentinel_slot && used + 2 <= budget_left {
            let _ = transport.set_controller_slot(ControllerSlot::Stock)?;
            stock.push(transport.run_af_trial(req)?);
            used += 1;
        }
        if used >= budget_left {
            break;
        }
        let _ = transport.set_controller_slot(ControllerSlot::Candidate)?;
        cand.push(transport.run_af_trial(req)?);
        used += 1;
    }
    Ok((cand, stock))
}

fn accept_gate(
    incumbent: &ParetoMetrics,
    candidate: &ParetoMetrics,
    cfg: &HillClimbConfig,
) -> (bool, Option<String>) {
    if candidate.trial_count == 0 {
        return (false, Some("empty evaluation batch".to_string()));
    }
    if candidate.false_lock_rate > incumbent.false_lock_rate + cfg.max_false_lock_slack {
        return (
            false,
            Some(format!(
                "false-lock rate {:.3} > incumbent {:.3} + slack {:.3}",
                candidate.false_lock_rate, incumbent.false_lock_rate, cfg.max_false_lock_slack
            )),
        );
    }
    if candidate.mean_lock_ms > cfg.latency_ref_ms * 1.15
        && candidate.mean_lock_ms > incumbent.mean_lock_ms
    {
        return (
            false,
            Some(format!(
                "lock latency {:.1} ms exceeds ceiling {:.1} ms",
                candidate.mean_lock_ms,
                cfg.latency_ref_ms * 1.15
            )),
        );
    }
    let gain = candidate.utility - incumbent.utility;
    if gain >= cfg.min_accept_gain {
        (true, None)
    } else {
        (
            false,
            Some(format!(
                "utility delta {gain:+.4} < min_accept_gain {:.4}",
                cfg.min_accept_gain
            )),
        )
    }
}

fn search_coordinates(
    phase: PhaseSensorKind,
    nominal_backlash: f64,
    calibrated: bool,
) -> Vec<(&'static str, f64)> {
    if phase.has_phase() {
        let lash_scale = if nominal_backlash < 1.5 { 1.4 } else { 7.5 };
        let mut axes = vec![
            ("zero_point_steps", 4.5),
            ("backlash_steps", lash_scale),
            ("phase_gain_corr", 0.26),
            ("focus_shift_steps_per_stop", 2.4),
        ];
        if calibrated {
            axes.push(("damping", 0.20));
            axes.push(("slew_fraction", 0.15));
        }
        axes
    } else {
        // Pure CDAF/DfD coordinate basis (never touches unused phase gain).
        vec![
            ("backlash_steps", 7.5),
            ("zero_point_steps", 4.0),
            ("focus_shift_steps_per_stop", 2.6),
            ("fine_step_steps", 4.0),
            ("slew_fraction", 0.18),
            ("damping", 0.20),
        ]
    }
}

fn perturb_tune(
    mut t: TuneVector,
    coord: &str,
    delta: f64,
    max_lash: f64,
    stroke: f64,
) -> TuneVector {
    match coord {
        "zero_point_steps" => t.zero_point_steps += delta,
        "backlash_steps" => t.backlash_steps += delta,
        "phase_gain_corr" => t.phase_gain_corr += delta,
        "focus_shift_steps_per_stop" => t.focus_shift_steps_per_stop += delta,
        "damping" => t.damping += delta,
        "slew_fraction" => t.slew_fraction += delta,
        "fine_step_steps" => t.fine_step_steps += delta,
        "conf_threshold" => t.conf_threshold += delta,
        _ => {}
    }
    t.clamped(max_lash, stroke)
}

fn tunes_nearly_equal(a: &TuneVector, b: &TuneVector) -> bool {
    (a.phase_gain_corr - b.phase_gain_corr).abs() < 1e-4
        && (a.zero_point_steps - b.zero_point_steps).abs() < 1e-3
        && (a.backlash_steps - b.backlash_steps).abs() < 1e-3
        && (a.focus_shift_steps_per_stop - b.focus_shift_steps_per_stop).abs() < 1e-3
        && (a.damping - b.damping).abs() < 1e-4
        && (a.slew_fraction - b.slew_fraction).abs() < 1e-4
        && (a.fine_step_steps - b.fine_step_steps).abs() < 1e-3
        && (a.conf_threshold - b.conf_threshold).abs() < 1e-4
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
