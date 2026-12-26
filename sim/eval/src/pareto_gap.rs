//! Oracle gap decomposition, lever/negative ablation tables, per-regime slice HVs,
//! and self-explaining Markdown rendering for [`super::Gr4ParetoReport`].

use std::fmt::Write as _;

use super::*;

/// Counts per-trial causal-observability undercuts across every non-false-lock locked trial
/// (`coc <= GR4_COC_FALSE_LOCK_UM`, covering both `hit_crit` and `11.4 < coc <= 30 µm`) against the
/// exact per-trial minimum kinematic band-entry time `(min_crit_band_ms, min_fl_band_ms)` produced
/// by [`evaluate_kinematic_oracle`] (`KINEMATIC_ORACLE_S1` for S1-only controllers,
/// `KINEMATIC_ORACLE_PRE_S1` for pre-S1 motor controllers).
pub(super) fn count_kinematic_undercuts(
    trials: &[RawTrial],
    kin_bounds_ms: &[(f64, f64)],
) -> (u32, usize) {
    let mut bad = 0u32;
    let n = trials.len().min(kin_bounds_ms.len());
    for (t, &(min_crit_ms, min_fl_ms)) in trials.iter().zip(kin_bounds_ms.iter()) {
        if !t.locked || t.false_lock {
            continue;
        }
        let lb_ms = if t.hit_crit { min_crit_ms } else { min_fl_ms };
        if t.latency_ms + 1e-6 < lb_ms {
            bad = bad.saturating_add(1);
        }
    }
    (bad, n)
}

pub(super) fn build_gap_decompositions(
    points: &[ParetoPoint],
    zero_ml_aux: &[ParetoPoint],
    families: &[FamilyFrontierSummary],
) -> Vec<RealismGapDecomposition> {
    let mut all_pts: Vec<ParetoPoint> = Vec::with_capacity(points.len() + zero_ml_aux.len());
    all_pts.extend_from_slice(points);
    all_pts.extend_from_slice(zero_ml_aux);
    let mut out = Vec::new();
    for realism in [PlantRealism::Nominal, PlantRealism::DomainRandomized] {
        let find = |id: &str| {
            families
                .iter()
                .find(|f| f.realism == realism && f.family_id == id)
        };
        let (Some(cls), Some(nb), Some(kin)) = (
            find(BAYES_CLASSICAL_S1_ID),
            find(NOISY_BAYES_ORACLE_S1_ID),
            find(KINEMATIC_ORACLE_S1_ID),
        ) else {
            continue;
        };
        let stock = find(HybridLadderRung::StockV121.id());
        let blind = find(BLIND_BAYES_ORACLE_S1_ID).unwrap_or(cls);
        let prior_env = envelope_hv_for_ids(&all_pts, realism, &PRIOR_ZERO_ML_S1_IDS);
        let sat_env = envelope_hv_for_ids(&all_pts, realism, &SAT_ZERO_ML_S1_IDS);
        let mk = |name: &str,
                  fe: fn(&EnvelopeHv) -> f64,
                  ff: fn(&FamilyFrontierSummary) -> f64|
         -> ThreeBucketGap {
            ThreeBucketGap::compute(
                name,
                stock.map_or(0.0, ff),
                fe(&prior_env),
                fe(&sat_env),
                Some(ff(blind)),
                ff(nb),
                ff(kin),
            )
        };
        let mut gaps = vec![
            mk("hv_2d_p50", |e| e.hv_2d_p50, |f| f.hv_2d_p50),
            mk("hv_2d_p95", |e| e.hv_2d_p95, |f| f.hv_2d_p95),
            mk(
                "hv_2d_p50_fl_le_5pct",
                |e| e.hv_fl_le_5,
                |f| f.hv_2d_p50_fl_le_5,
            ),
            mk(
                "hv_2d_p50_fl_le_2pct",
                |e| e.hv_fl_le_2,
                |f| f.hv_2d_p50_fl_le_2,
            ),
            mk(
                "hv_2d_p50_fl_le_1pct",
                |e| e.hv_fl_le_1,
                |f| f.hv_2d_p50_fl_le_1,
            ),
            mk("hv_3d_qle", |e| e.hv_3d_qle, |f| f.hv_3d_qle),
            mk("hv_4d_full", |e| e.hv_4d, |f| f.hv_4d),
        ];
        if let (Some(nb_pre), Some(kin_pre)) = (
            find(NOISY_BAYES_ORACLE_PRE_S1_ID),
            find(KINEMATIC_ORACLE_PRE_S1_ID),
        ) {
            let pp = envelope_hv_for_ids(&all_pts, realism, &PRIOR_ZERO_ML_PRE_IDS);
            let sp = envelope_hv_for_ids(&all_pts, realism, &SAT_ZERO_ML_PRE_IDS);
            // No separate blind pre-S1 oracle runs; pass `None` rather than echoing `sp.hv_*`.
            gaps.push(ThreeBucketGap::compute(
                "pre_s1_hv_3d_qle",
                stock.map_or(0.0, |f| f.hv_3d_qle),
                pp.hv_3d_qle,
                sp.hv_3d_qle,
                None,
                nb_pre.hv_3d_qle,
                kin_pre.hv_3d_qle,
            ));
            gaps.push(ThreeBucketGap::compute(
                "pre_s1_hv_2d_p50_fl_le_5pct",
                stock.map_or(0.0, |f| f.hv_2d_p50_fl_le_5),
                pp.hv_fl_le_5,
                sp.hv_fl_le_5,
                None,
                nb_pre.hv_2d_p50_fl_le_5,
                kin_pre.hv_2d_p50_fl_le_5,
            ));
            gaps.push(ThreeBucketGap::compute(
                "pre_s1_hv_2d_p95",
                stock.map_or(0.0, |f| f.hv_2d_p95),
                pp.hv_2d_p95,
                sp.hv_2d_p95,
                None,
                nb_pre.hv_2d_p95,
                kin_pre.hv_2d_p95,
            ));
        }
        out.push(RealismGapDecomposition { realism, gaps });
    }
    out
}

pub(super) fn build_negative_ablations(
    ablation_families: &[FamilyFrontierSummary],
) -> Vec<LeverAblationRow> {
    let mut out = Vec::new();
    for realism in [PlantRealism::Nominal, PlantRealism::DomainRandomized] {
        let Some(b6) = ablation_families
            .iter()
            .find(|s| s.realism == realism && s.family_id == BAYES_ABLATION_RUNGS[6].1)
        else {
            continue;
        };
        for (idx, nk) in NegativeLeverKind::ALL.iter().enumerate() {
            let Some(f) = ablation_families
                .iter()
                .find(|s| s.realism == realism && s.family_id == nk.id())
            else {
                continue;
            };
            out.push(LeverAblationRow {
                realism,
                rung: (idx + 1) as u8,
                family_id: nk.id().to_string(),
                label: nk.label().to_string(),
                hv_2d_p50: f.hv_2d_p50,
                delta_hv_2d_p50: f.hv_2d_p50 - b6.hv_2d_p50,
                hv_2d_p50_fl_le_5: f.hv_2d_p50_fl_le_5,
                delta_hv_2d_p50_fl_le_5: f.hv_2d_p50_fl_le_5 - b6.hv_2d_p50_fl_le_5,
                hv_2d_p50_fl_le_2: f.hv_2d_p50_fl_le_2,
                hv_2d_p50_fl_le_1: f.hv_2d_p50_fl_le_1,
                delta_hv_2d_p50_fl_le_1: f.hv_2d_p50_fl_le_1 - b6.hv_2d_p50_fl_le_1,
                hv_2d_p95: f.hv_2d_p95,
                delta_hv_2d_p95: f.hv_2d_p95 - b6.hv_2d_p95,
                hv_3d_qle: f.hv_3d_qle,
                delta_hv_3d_qle: f.hv_3d_qle - b6.hv_3d_qle,
                hv_4d: f.hv_4d,
                delta_hv_4d: f.hv_4d - b6.hv_4d,
                canonical_p50_ms: f.canonical.p50_ms,
                canonical_p95_ms: f.canonical.p95_ms,
                canonical_hit_crit_pct: f.canonical.hit_crit_11_4um_pct,
                canonical_false_lock_pct: f.canonical.false_lock_30um_pct,
                canonical_energy_mj: f.canonical.energy_mj,
            });
        }
    }
    out
}

pub(super) fn build_lever_ablations(families: &[FamilyFrontierSummary]) -> Vec<LeverAblationRow> {
    let mut out = Vec::new();
    for realism in [PlantRealism::Nominal, PlantRealism::DomainRandomized] {
        let mut prev: Option<&FamilyFrontierSummary> = None;
        for &(rung, fid, label) in &BAYES_ABLATION_RUNGS {
            let Some(f) = families
                .iter()
                .find(|s| s.realism == realism && s.family_id == fid)
            else {
                continue;
            };
            out.push(LeverAblationRow {
                realism,
                rung,
                family_id: fid.to_string(),
                label: label.to_string(),
                hv_2d_p50: f.hv_2d_p50,
                delta_hv_2d_p50: prev.map_or(0.0, |p| f.hv_2d_p50 - p.hv_2d_p50),
                hv_2d_p50_fl_le_5: f.hv_2d_p50_fl_le_5,
                delta_hv_2d_p50_fl_le_5: prev
                    .map_or(0.0, |p| f.hv_2d_p50_fl_le_5 - p.hv_2d_p50_fl_le_5),
                hv_2d_p50_fl_le_2: f.hv_2d_p50_fl_le_2,
                hv_2d_p50_fl_le_1: f.hv_2d_p50_fl_le_1,
                delta_hv_2d_p50_fl_le_1: prev
                    .map_or(0.0, |p| f.hv_2d_p50_fl_le_1 - p.hv_2d_p50_fl_le_1),
                hv_2d_p95: f.hv_2d_p95,
                delta_hv_2d_p95: prev.map_or(0.0, |p| f.hv_2d_p95 - p.hv_2d_p95),
                hv_3d_qle: f.hv_3d_qle,
                delta_hv_3d_qle: prev.map_or(0.0, |p| f.hv_3d_qle - p.hv_3d_qle),
                hv_4d: f.hv_4d,
                delta_hv_4d: prev.map_or(0.0, |p| f.hv_4d - p.hv_4d),
                canonical_p50_ms: f.canonical.p50_ms,
                canonical_p95_ms: f.canonical.p95_ms,
                canonical_hit_crit_pct: f.canonical.hit_crit_11_4um_pct,
                canonical_false_lock_pct: f.canonical.false_lock_30um_pct,
                canonical_energy_mj: f.canonical.energy_mj,
            });
            prev = Some(f);
        }
    }
    out
}

/// Computes 3D `(quality, p50_ms, energy_mj)` dominated hypervolume across all non-oracle points
/// of `ids` restricted to the trial subset selected by `pick`.
pub(super) fn slice_hv3_for_ids(
    realism: PlantRealism,
    sweep_trials: &BTreeMap<(PlantRealism, &'static str), Vec<Vec<RawTrial>>>,
    ids: &[&str],
    pick: &impl Fn(&[RawTrial]) -> Vec<RawTrial>,
) -> f64 {
    let mut coords = Vec::new();
    for &fid in ids {
        let Some(sweeps) = sweep_trials.get(&(realism, fid)) else {
            continue;
        };
        for tr in sweeps {
            let sub = pick(tr);
            if sub.is_empty() {
                continue;
            }
            let pt = summarize_trials(
                TrialSummaryMeta {
                    family_id: fid,
                    family_label: fid,
                    config_name: "slice",
                    alpha: 0.55,
                    realism,
                    is_oracle: false,
                    uses_pre_s1_cache: fid != HybridLadderRung::StockV121.id(),
                    uses_pre_s1_motor: false,
                    uses_l1_fast_pdaf: fid != HybridLadderRung::StockV121.id(),
                },
                &sub,
            );
            coords.push((pt.p50_ms, pt.miss_crit_pct(), pt.total_energy_mj()));
        }
    }
    hypervolume_3d_normalized(
        &coords,
        HV_REF_P50_MS,
        HV_REF_MISS_CRIT_PCT,
        HV_REF_ENERGY_MJ,
    )
}

pub(super) fn should_record_s1_sweep(fid: &str) -> bool {
    SAT_ZERO_ML_S1_IDS.contains(&fid)
        || matches!(
            fid,
            BLIND_BAYES_ORACLE_S1_ID | NOISY_BAYES_ORACLE_S1_ID | KINEMATIC_ORACLE_S1_ID
        )
}

pub(super) fn build_regime_three_bucket_row(
    slice_id: &str,
    realism: PlantRealism,
    canonical_trials: &BTreeMap<(PlantRealism, &'static str), Vec<RawTrial>>,
    sweep_trials: &BTreeMap<(PlantRealism, &'static str), Vec<Vec<RawTrial>>>,
    pick: impl Fn(&[RawTrial]) -> Vec<RawTrial>,
) -> Option<RegimeThreeBucketRow> {
    let summ = |fid: &'static str, is_oracle: bool, pre_s1: bool| -> Option<ParetoPoint> {
        let full = canonical_trials.get(&(realism, fid))?;
        let sub = pick(full);
        if sub.is_empty() {
            return None;
        }
        Some(summarize_trials(
            TrialSummaryMeta {
                family_id: fid,
                family_label: fid,
                config_name: "canonical",
                alpha: 0.55,
                realism,
                is_oracle,
                uses_pre_s1_cache: fid != HybridLadderRung::StockV121.id(),
                uses_pre_s1_motor: pre_s1,
                uses_l1_fast_pdaf: fid != HybridLadderRung::StockV121.id(),
            },
            &sub,
        ))
    };
    let stock = summ(HybridLadderRung::StockV121.id(), false, false)?;
    // Strictly zero-ML F7 (`F7_RAW_ZERO_ML_ID`, falling back to `F7RawPyramid` only if absent).
    let f7 = summ(F7_RAW_ZERO_ML_ID, false, false)
        .or_else(|| summ(FrontierRung::F7RawPyramid.id(), false, false))?;
    let bay = summ(BAYES_CLASSICAL_S1_ID, false, false)?;
    let bay_pre = summ(BAYES_CLASSICAL_PRE_S1_ID, false, true)?;
    let blind = summ(BLIND_BAYES_ORACLE_S1_ID, true, false)?;
    let obs = summ(NOISY_BAYES_ORACLE_S1_ID, true, false)?;
    let kin = summ(KINEMATIC_ORACLE_S1_ID, true, false)?;

    // Anchor Buckets A/B/C on the saturated zero-ML classical S1 ceiling (`SAT_ZERO_ML_S1_IDS`)
    // rather than `Bayes` alone so regimes already solved by zero-ML `Day-0`, `F1..F4`, or `F7`
    // are never miscounted as ML-only Bucket C or "irreducible" Bucket B.
    let mut sat_hit = bay.hit_crit_11_4um_pct;
    let mut sat_p50 = bay.p50_ms;
    let mut sat_p95 = bay.p95_ms;
    for &cid in &SAT_ZERO_ML_S1_IDS {
        if let Some(cp) = summ(cid, false, false) {
            sat_hit = sat_hit.max(cp.hit_crit_11_4um_pct);
            sat_p50 = sat_p50.min(cp.p50_ms);
            sat_p95 = sat_p95.min(cp.p95_ms);
        }
    }

    // Enforce exact monotone nested envelope `eff_sat <= eff_blind <= eff_obs <= kin` so
    // `Bucket A + Bucket B + Bucket C == O_kin - eff_sat` identically on Hit%, p50, p95, and 3D HV.
    let eff_sat_hit = sat_hit.min(kin.hit_crit_11_4um_pct);
    let eff_blind_hit = eff_sat_hit
        .max(blind.hit_crit_11_4um_pct)
        .min(kin.hit_crit_11_4um_pct);
    let eff_obs_hit = eff_blind_hit
        .max(obs.hit_crit_11_4um_pct)
        .min(kin.hit_crit_11_4um_pct);

    let eff_sat_p50 = sat_p50.max(kin.p50_ms);
    let eff_blind_p50 = eff_sat_p50.min(blind.p50_ms).max(kin.p50_ms);
    let eff_obs_p50 = eff_blind_p50.min(obs.p50_ms).max(kin.p50_ms);

    let eff_sat_p95 = sat_p95.max(kin.p95_ms);
    let eff_blind_p95 = eff_sat_p95.min(blind.p95_ms).max(kin.p95_ms);
    let eff_obs_p95 = eff_blind_p95.min(obs.p95_ms).max(kin.p95_ms);

    let sat_hv3 = slice_hv3_for_ids(realism, sweep_trials, &SAT_ZERO_ML_S1_IDS, &pick);
    let blind_hv3_raw =
        slice_hv3_for_ids(realism, sweep_trials, &[BLIND_BAYES_ORACLE_S1_ID], &pick);
    let obs_hv3_raw = slice_hv3_for_ids(realism, sweep_trials, &[NOISY_BAYES_ORACLE_S1_ID], &pick);
    let kin_hv3_raw = slice_hv3_for_ids(realism, sweep_trials, &[KINEMATIC_ORACLE_S1_ID], &pick);
    let kin_hv3 = kin_hv3_raw.max(obs_hv3_raw).max(sat_hv3);
    let eff_obs_hv3 = obs_hv3_raw.clamp(sat_hv3, kin_hv3);
    let eff_blind_hv3 = blind_hv3_raw.clamp(sat_hv3, eff_obs_hv3);

    Some(RegimeThreeBucketRow {
        slice_id: slice_id.to_string(),
        realism,
        n_trials: bay.n_trials,
        stock_hit_pct: stock.hit_crit_11_4um_pct,
        stock_p50_ms: stock.p50_ms,
        stock_p95_ms: stock.p95_ms,
        stock_fl_pct: stock.false_lock_30um_pct,
        prior_f7_hit_pct: f7.hit_crit_11_4um_pct,
        prior_f7_p50_ms: f7.p50_ms,
        prior_f7_p95_ms: f7.p95_ms,
        prior_f7_fl_pct: f7.false_lock_30um_pct,
        prior_f7_mj: (f7.post_s1_mwh_per_shot + f7.extra_mwh_per_shot) * MWH_TO_MJ,
        bayes_s1_hit_pct: bay.hit_crit_11_4um_pct,
        bayes_s1_p50_ms: bay.p50_ms,
        bayes_s1_p95_ms: bay.p95_ms,
        bayes_s1_fl_pct: bay.false_lock_30um_pct,
        bayes_s1_mj: (bay.post_s1_mwh_per_shot + bay.extra_mwh_per_shot) * MWH_TO_MJ,
        sat_s1_hit_pct: sat_hit,
        sat_s1_p50_ms: sat_p50,
        sat_s1_p95_ms: sat_p95,
        sat_s1_hv3: sat_hv3,
        bayes_pres1_hit_pct: bay_pre.hit_crit_11_4um_pct,
        bayes_pres1_p50_ms: bay_pre.p50_ms,
        bayes_pres1_fl_pct: bay_pre.false_lock_30um_pct,
        blind_oracle_hit_pct: blind.hit_crit_11_4um_pct,
        blind_oracle_p50_ms: blind.p50_ms,
        blind_oracle_fl_pct: blind.false_lock_30um_pct,
        blind_oracle_hv3_raw: blind_hv3_raw,
        o_obs_hit_pct: obs.hit_crit_11_4um_pct,
        o_obs_p50_ms: obs.p50_ms,
        o_obs_p95_ms: obs.p95_ms,
        o_obs_fl_pct: obs.false_lock_30um_pct,
        o_obs_hv3_raw: obs_hv3_raw,
        o_kin_hit_pct: kin.hit_crit_11_4um_pct,
        o_kin_p50_ms: kin.p50_ms,
        o_kin_p95_ms: kin.p95_ms,
        o_kin_hv3: kin_hv3,
        bucket_a_hit_pp: (eff_blind_hit - eff_sat_hit).max(0.0),
        bucket_a_p50_ms: (eff_sat_p50 - eff_blind_p50).max(0.0),
        bucket_a_p95_ms: (eff_sat_p95 - eff_blind_p95).max(0.0),
        bucket_a_hv3: (eff_blind_hv3 - sat_hv3).max(0.0),
        bucket_b_hit_pp: (kin.hit_crit_11_4um_pct - eff_obs_hit).max(0.0),
        bucket_b_p50_ms: (eff_obs_p50 - kin.p50_ms).max(0.0),
        bucket_b_p95_ms: (eff_obs_p95 - kin.p95_ms).max(0.0),
        bucket_b_hv3: (kin_hv3 - eff_obs_hv3).max(0.0),
        bucket_c_hit_pp: (eff_obs_hit - eff_blind_hit).max(0.0),
        bucket_c_p50_ms: (eff_blind_p50 - eff_obs_p50).max(0.0),
        bucket_c_p95_ms: (eff_blind_p95 - eff_obs_p95).max(0.0),
        bucket_c_hv3: (eff_obs_hv3 - eff_blind_hv3).max(0.0),
    })
}

/// Renders a self-explaining Markdown report from [`Gr4ParetoReport`].
pub fn format_pareto_markdown(rep: &Gr4ParetoReport) -> String {
    let mut s = String::with_capacity(16_384);
    let _ = writeln!(
        s,
        "# Ricoh GR IV (`KB636`, `v1.21`) AF Speed-vs-Accuracy Pareto Frontier (`split = {}`)\n",
        rep.split.slug()
    );
    let _ = writeln!(
        s,
        "- **Camera / Baseline:** {} — {}\n\
         - **Apertures:** AF wide-open `f/{:.1}`, capture CoC evaluated at `f/{:.1}` (`crit <= 11.4 µm`, `DoF <= 19.0 µm`, `false-lock > 30.0 µm`)\n\
         - **S2 Capture Overhead:** `t_s2_capture_overhead_ms = {:.1} ms` (`{}`)\n\
         - **False-Lock Cap (2D Fronts):** `false_lock_30um_pct <= {:.1}%` (plus unconstrained 2D `p50`/`p95` and 3D `(p50, miss_crit, false_lock)` fronts)\n\
         - **Hypervolume Reference Nadir:** `p50 <= {:.0} ms`, `p95 <= {:.0} ms`, `miss_crit <= {:.0}%`, `false_lock <= {:.0}%` (normalized `[0, 1]`; higher is better)\n\
         - **Domain Randomization:** `±12%` PDAF slope, `±4p` backlash (`6..=14p`), `0.8–1.4×` read noise, `±1.5p` (`±10.98 µm`) zero-point offset",
        rep.camera_model,
        rep.firmware_baseline,
        rep.af_aperture_f,
        rep.shooting_aperture_f,
        rep.t_s2_capture_overhead_ms,
        rep.t_s2_capture_overhead_provenance,
        rep.false_lock_cap_pct,
        rep.hypervolume_reference.ref_p50_ms,
        rep.hypervolume_reference.ref_p95_ms,
        rep.hypervolume_reference.ref_miss_crit_pct,
        rep.hypervolume_reference.ref_false_lock_pct,
    );
    let _ = writeln!(
        s,
        "- **Split Discipline:** `holdout_sealed = {}`, `tune_selection = {}`, `base_seed = {}`{}{}\n",
            rep.holdout_sealed,
            rep.tune_selection,
            rep.base_seed,
            rep.split_lock_sha256
                .as_deref()
                .map_or_else(String::new, |h| {
                    format!(", `split_lock_sha256 = {}`", &h[..16.min(h.len())])
                }),
            rep.vision_weights_sha256
                .as_deref()
                .map_or_else(String::new, |h| {
                    format!(
                        ", `person_head_nano_sha256 = {}` (`{}` scenes detected)",
                        &h[..16.min(h.len())],
                        rep.vision_detected_scenes.unwrap_or(0)
                    )
                }),
        );
    if let Some(tr) = &rep.tune_report {
        let _ = writeln!(
            s,
            "- **Train-Only Multi-Objective HV Tune:** `{}` evals (`{}` accepted), objective `{:.4} -> {:.4}` (`train_regimes_hv_dr = {:?}`, `train_rgbd_hv_dr = {:?}`)\n",
            tr.evaluations,
            tr.accepted_steps,
            tr.initial_objective,
            tr.best_objective,
            tr.train_regimes_hv_p50_dr,
            tr.train_rgbd_hv_p50_dr,
        );
    }

    let _ = writeln!(
        s,
        "## 1. Headline `67p` (`0.7 m -> ∞`, `f/2.8`) Calibration Anchor vs GR IV v1.21 Reference Timeline\n"
    );
    let _ = writeln!(
        s,
        "| EV_100 | Ref Stock | Sim Stock p50 | Δ (ms) | +L4+L2+L1 | **F5 Frontier** | F6 Pre-S1 (opt-in) | S1->Shut Stock -> F5 | Physics (cold / pre-S1) |"
    );
    let _ = writeln!(s, "|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for r in &rep.headline_67p_anchor {
        let _ = writeln!(
            s,
            "| `EV {:+.0}` | {:.1} | {:.1} | {:+.2} | {:.1} | **{:.1}** | {:.1} | {:.1} -> **{:.1}** | {:.1} / {:.1} |",
            r.ev,
            r.ref_stock_ms,
            r.sim_stock_p50_ms,
            r.stock_delta_ms,
            r.sim_l4_l2_l1_p50_ms,
            r.sim_frontier_f5_p50_ms,
            r.sim_frontier_f6_pres1_p50_ms,
            r.sim_stock_shutter_p50_ms,
            r.sim_frontier_f5_shutter_p50_ms,
            r.physics_no_pre_s1_p50_ms,
            r.physics_with_pre_s1_p50_ms,
        );
    }
    let _ = writeln!(s);

    for (sec_idx, bench) in [&rep.rgbd_2d, &rep.regimes_14]
        .into_iter()
        .flatten()
        .enumerate()
    {
        let sec = sec_idx + 2;
        let title = if bench.benchmark_id == "rgbd_2d" {
            format!(
                "Real RGB-D 2D Forward-Optics Benchmark (`{}` scenes, `{}` trials/point)",
                bench.n_scenes_or_regimes, bench.trials_per_point
            )
        } else {
            format!(
                "14-Regime Stress Benchmark (`{}` regimes, `{}` trials/point)",
                bench.n_scenes_or_regimes, bench.trials_per_point
            )
        };
        let _ = writeln!(
            s,
            "## {sec}. {title} — Safety Violations: `{}` | Kinematic Undercuts: `{}`\n",
            bench.total_safety_violations, bench.total_kinematic_undercuts
        );

        let is_pre_s1_fam = |fid: &str| {
            fid == FrontierRung::F6PreS1Mode0.id()
                || fid == FrontierRung::F7PreS1Mode0.id()
                || fid == BAYES_CLASSICAL_PRE_S1_ID
        };

        for realism in [PlantRealism::Nominal, PlantRealism::DomainRandomized] {
            let _ = writeln!(
                s,
                "### Day-0 + M2C/M2D Frontier Ablation Ladder & Hypervolume (`{}`, zero-pre-S1-motor; opt-in F6/F7+PreS1 separated below)\n",
                realism.slug()
            );
            let _ = writeln!(
                s,
                "| Controller Curve | HV(p50) | Gap Closed% | HV(p50,FL<=cap) | HV(p95) | HV(3D) | 3D Gap% | Canon p50 / p95 (ms) | S1->Shut p50 | Hit<11.4% | Hit<19% | FL>30% | Med/p95 CoC (µm) | MTF50 | +mWh (duty%) |"
            );
            let _ = writeln!(
                s,
                "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
            );
            for f in bench
                .families
                .iter()
                .filter(|f| f.realism == realism && !is_pre_s1_fam(&f.family_id))
            {
                let c = &f.canonical;
                let _ = writeln!(
                    s,
                    "| {} | {:.4} | {:+.1}% | {:.4} | {:.4} | {:.4} | {:+.1}% | {:.1} / {:.1} | {:.1} | {:.1}% | {:.1}% | {:.2}% | {:.1} / {:.1} | {:.3} | {:.4} ({:.2}%) |",
                    f.family_label,
                    f.hv_2d_p50,
                    f.pct_gap_closed_p50,
                    f.hv_2d_p50_capped,
                    f.hv_2d_p95,
                    f.hv_3d,
                    f.pct_gap_closed_3d,
                    c.p50_ms,
                    c.p95_ms,
                    c.s1_to_shutter_p50_ms,
                    c.hit_crit_11_4um_pct,
                    c.hit_dof_19um_pct,
                    c.false_lock_30um_pct,
                    c.median_coc_um,
                    c.p95_coc_um,
                    c.median_mtf50_ratio,
                    c.extra_mwh_per_shot,
                    c.max_pre_s1_duty_pct,
                );
            }
            for f in bench
                .families
                .iter()
                .filter(|f| f.realism == realism && is_pre_s1_fam(&f.family_id))
            {
                let c = &f.canonical;
                let _ = writeln!(
                    s,
                    "| *[Opt-in Pre-S1]* {} | {:.4} | {:+.1}% | {:.4} | {:.4} | {:.4} | {:+.1}% | {:.1} / {:.1} | {:.1} | {:.1}% | {:.1}% | {:.2}% | {:.1} / {:.1} | {:.3} | {:.4} ({:.2}%) |",
                    f.family_label,
                    f.hv_2d_p50,
                    f.pct_gap_closed_p50,
                    f.hv_2d_p50_capped,
                    f.hv_2d_p95,
                    f.hv_3d,
                    f.pct_gap_closed_3d,
                    c.p50_ms,
                    c.p95_ms,
                    c.s1_to_shutter_p50_ms,
                    c.hit_crit_11_4um_pct,
                    c.hit_dof_19um_pct,
                    c.false_lock_30um_pct,
                    c.median_coc_um,
                    c.p95_coc_um,
                    c.median_mtf50_ratio,
                    c.extra_mwh_per_shot,
                    c.max_pre_s1_duty_pct,
                );
            }
            let _ = writeln!(s);

            if !bench.ev_leaderboard.is_empty() {
                let _ = writeln!(
                    s,
                    "#### Per-EV Gap-to-Physics Breakdown (`{}`)\n",
                    realism.slug()
                );
                let _ = writeln!(
                    s,
                    "| EV | N | Stock p50 (Hit%) | M2A +L4+L2+L1 p50 (Hit%, FL%) | **M2C F5 p50 / p95 (Hit%, FL%)** | Opt-in F6 p50 (Hit%, +mWh) | Physics pre-S1 | F5 Closed% |"
                );
                let _ = writeln!(s, "|:---|---:|---:|---:|---:|---:|---:|---:|");
                for r in bench.ev_leaderboard.iter().filter(|r| r.realism == realism) {
                    let _ = writeln!(
                        s,
                        "| `{}` | {} | {:.1} ({:.1}%) | {:.1} ({:.1}%, {:.2}%) | **{:.1}** / {:.1} (**{:.1}%**, {:.2}%) | {:.1} ({:.1}%, {:.4}) | {:.1} ({:.1}%) | {:.1}% |",
                        r.slice_id,
                        r.n_trials,
                        r.stock_p50_ms,
                        r.stock_hit_crit_pct,
                        r.day0_best_p50_ms,
                        r.day0_best_hit_crit_pct,
                        r.day0_best_false_lock_pct,
                        r.frontier_f5_p50_ms,
                        r.frontier_f5_p95_ms,
                        r.frontier_f5_hit_crit_pct,
                        r.frontier_f5_false_lock_pct,
                        r.frontier_f6_pres1_p50_ms,
                        r.frontier_f6_pres1_hit_crit_pct,
                        r.frontier_f6_pres1_extra_mwh,
                        r.physics_with_pre_s1_p50_ms,
                        r.physics_with_pre_s1_hit_crit_pct,
                        r.frontier_f5_pct_latency_gap_closed,
                    );
                }
                let _ = writeln!(s);
            }

            let _ = writeln!(
                s,
                "#### Per-Regime Gap-to-Physics Leaderboard (`{}`, sorted by remaining latency gap)\n",
                realism.slug()
            );
            let _ = writeln!(
                s,
                "| Regime | N | Stock p50 (Hit%, FL%) | M2A +L4+L2+L1 p50 (Hit%, FL%) | **M2C F5 p50 / p95 (Hit%, FL%, MTF50)** | Opt-in F6 p50 (Hit%, +mWh) | Physics pre-S1 | F5 Gap / Closed% |"
            );
            let _ = writeln!(s, "|:---|---:|---:|---:|---:|---:|---:|---:|");
            for r in bench
                .regime_leaderboard
                .iter()
                .filter(|r| r.realism == realism)
            {
                let _ = writeln!(
                    s,
                    "| `{}` | {} | {:.1} ({:.1}%, {:.1}%) | {:.1} ({:.1}%, {:.2}%) | **{:.1}** / {:.1} (**{:.1}%**, {:.2}%, {:.3}) | {:.1} ({:.1}%, {:.4}) | {:.1} | {:+.1} ms ({:.1}%) |",
                    r.slice_id,
                    r.n_trials,
                    r.stock_p50_ms,
                    r.stock_hit_crit_pct,
                    r.stock_false_lock_pct,
                    r.day0_best_p50_ms,
                    r.day0_best_hit_crit_pct,
                    r.day0_best_false_lock_pct,
                    r.frontier_f5_p50_ms,
                    r.frontier_f5_p95_ms,
                    r.frontier_f5_hit_crit_pct,
                    r.frontier_f5_false_lock_pct,
                    r.frontier_f5_mtf50,
                    r.frontier_f6_pres1_p50_ms,
                    r.frontier_f6_pres1_hit_crit_pct,
                    r.frontier_f6_pres1_extra_mwh,
                    r.physics_with_pre_s1_p50_ms,
                    r.frontier_f5_p50_ms - r.physics_with_pre_s1_p50_ms,
                    r.frontier_f5_pct_latency_gap_closed,
                );
            }
            let _ = writeln!(s);
        }
    }
    s
}
