use gr_af_core::{AfCommand, AfController, AfStatus};
use gr_fw::{CameraModel, CameraSpec};
use gr_sim_camera::{ForwardOpticsEvaluator, LeadscrewPlant, SimRng};
use gr_sim_world::{RegimeCategory, ScenarioKind, TrialScene};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum controller iterations per trial to guarantee termination even for buggy controllers.
const MAX_TRIAL_STEPS: usize = 96;

/// Half-open deterministic seed interval `[start, end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeedRange {
    pub start: u64,
    pub end: u64,
}

impl SeedRange {
    pub const fn new(start: u64, end: u64) -> Self {
        Self { start, end }
    }

    pub const fn len(self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }

    pub const fn overlaps(self, other: Self) -> bool {
        !self.is_empty() && !other.is_empty() && self.start < other.end && other.start < self.end
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum SeedSplitError {
    #[error("seed split {name} is empty: [{start}, {end})")]
    Empty {
        name: &'static str,
        start: u64,
        end: u64,
    },
    #[error("seed splits {a} and {b} overlap")]
    Overlapping { a: &'static str, b: &'static str },
}

#[derive(Deserialize)]
struct RawSeedSplit {
    train: SeedRange,
    val: SeedRange,
    locked_holdout: SeedRange,
}

/// Strict, pairwise-disjoint 3-way seed split: tune on `train`, model-select on `val`,
/// and report final metrics on untouched `locked_holdout`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawSeedSplit")]
pub struct SeedSplit {
    train: SeedRange,
    val: SeedRange,
    locked_holdout: SeedRange,
}

impl TryFrom<RawSeedSplit> for SeedSplit {
    type Error = SeedSplitError;

    fn try_from(raw: RawSeedSplit) -> Result<Self, Self::Error> {
        Self::new(raw.train, raw.val, raw.locked_holdout)
    }
}

impl SeedSplit {
    /// Default exhaustive split: 2,800 train (200/regime), 2,800 val (200/regime),
    /// 14,000 locked holdout (1,000/regime per camera).
    pub const fn default_exhaustive() -> Self {
        Self {
            train: SeedRange::new(0, 2_800),
            val: SeedRange::new(5_000, 7_800),
            locked_holdout: SeedRange::new(10_000, 24_000),
        }
    }

    pub fn new(
        train: SeedRange,
        val: SeedRange,
        locked_holdout: SeedRange,
    ) -> Result<Self, SeedSplitError> {
        for (name, r) in [
            ("train", train),
            ("val", val),
            ("locked_holdout", locked_holdout),
        ] {
            if r.is_empty() {
                return Err(SeedSplitError::Empty {
                    name,
                    start: r.start,
                    end: r.end,
                });
            }
        }
        if train.overlaps(val) {
            return Err(SeedSplitError::Overlapping {
                a: "train",
                b: "val",
            });
        }
        if train.overlaps(locked_holdout) {
            return Err(SeedSplitError::Overlapping {
                a: "train",
                b: "locked_holdout",
            });
        }
        if val.overlaps(locked_holdout) {
            return Err(SeedSplitError::Overlapping {
                a: "val",
                b: "locked_holdout",
            });
        }
        Ok(Self {
            train,
            val,
            locked_holdout,
        })
    }

    pub const fn train(&self) -> SeedRange {
        self.train
    }

    pub const fn val(&self) -> SeedRange {
        self.val
    }

    pub const fn locked_holdout(&self) -> SeedRange {
        self.locked_holdout
    }
}

/// Classification of a green-box `AfStatus::Locked` false lock (`|err| > 1.5 * CoC`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FalseLockKind {
    None,
    BackgroundGrab,
    NoiseOrAlias,
}

/// Per-trial oracle outcome evaluated at the leaf-shutter exposure midpoint.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrialOutcome {
    pub seed: u64,
    pub model: CameraModel,
    pub scenario: ScenarioKind,
    pub status: AfStatus,
    pub final_optical_um: f64,
    pub target_um_at_exposure: f64,
    pub defocus_err_um: f64,
    pub blur_diameter_um: f64,
    pub closer_to_background: bool,
    pub mtf50_ratio: f64,
    pub time_to_lock_ms: f64,
    pub reversals: u32,
    pub total_pulses: u64,
    pub clamped_cmds: u32,
    pub max_applied_pps: u16,
    pub safety_ok: bool,
}

impl TrialOutcome {
    pub fn classify_false_lock(&self, coc_um: f64) -> FalseLockKind {
        if self.status != AfStatus::Locked || self.blur_diameter_um <= 1.5 * coc_um {
            return FalseLockKind::None;
        }
        if self.closer_to_background {
            FalseLockKind::BackgroundGrab
        } else {
            FalseLockKind::NoiseOrAlias
        }
    }
}

/// CoC-referenced accuracy & false-lock scorecard (`blur = |z_final - z*| / N` vs `coc_um`,
/// equivalently `|z_final - z*|` vs `half_dof_um = N * coc_um`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CocScorecard {
    pub coc_um: f64,
    pub half_dof_um: f64,
    /// Fraction of all trials (including honest Smart Snap) with `|err| <= 0.5 * CoC`.
    pub hit_rate_0_5_coc: f64,
    /// Fraction of all trials (including honest Smart Snap) with `|err| <= 1.0 * CoC`.
    pub hit_rate_1_0_coc: f64,
    /// Fraction of trials with `AfStatus::Locked` AND `|err| <= 0.5 * CoC`.
    pub locked_hit_rate_0_5_coc: f64,
    /// Fraction of trials with `AfStatus::Locked` AND `|err| <= 1.0 * CoC`.
    pub locked_hit_rate_1_0_coc: f64,
    /// Fraction of trials with `AfStatus::Locked` AND `1.0 * CoC < |err| <= 1.5 * CoC`.
    pub soft_miss_lock_rate: f64,
    /// Fraction of trials with `AfStatus::Locked` AND `|err| > 1.5 * CoC`.
    pub false_lock_rate: f64,
    /// Subset of `false_lock_rate` closer to the distracting background plane than foreground.
    pub background_grab_rate: f64,
    /// Remaining `false_lock_rate` (noise, aliasing, specular, shake, backlash, or motion lag).
    pub noise_false_lock_rate: f64,
}

/// Aggregate locked-holdout (or train/val) scorecard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scorecard {
    pub trials: usize,
    pub green_lock_rate: f64,
    pub snap_fallback_rate: f64,
    pub fail_rate: f64,
    /// Pixel-critical CoC (`8.0 µm` GR III/IIIx, `7.5 µm` GR IV).
    pub crit_coc: CocScorecard,
    /// Standard APS-C CoC (`19.0 µm`).
    pub std_coc: CocScorecard,
    pub p50_time_ms: f64,
    pub p95_time_ms: f64,
    pub mean_time_ms: f64,
    pub mean_reversals: f64,
    pub p95_reversals: f64,
    pub mean_pulses: f64,
    pub total_pulses: u64,
    pub mean_mtf50_ratio: f64,
    pub p50_mtf50_ratio: f64,
    pub safety_violations: u64,
    pub clamped_cmds: u64,
    pub max_applied_pps: u16,
}

/// Per-regime breakdown entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegimeScorecard {
    pub scenario: ScenarioKind,
    pub category: RegimeCategory,
    pub scorecard: Scorecard,
}

/// Executes a single deterministic closed-loop AF trial.
pub fn run_trial(
    spec: CameraSpec,
    scenario: ScenarioKind,
    seed: u64,
    optics: &dyn ForwardOpticsEvaluator,
    controller: &mut dyn AfController,
) -> TrialOutcome {
    let mut rng = SimRng::from_seed(seed);
    let scene = TrialScene::sample(spec, scenario, &mut rng);
    let mut plant = LeadscrewPlant::new(
        scene.plant_cfg,
        scene.initial_optical_pulse,
        scene.initial_dir,
    );
    let ctx = scene.controller_context();
    controller.reset(&ctx);

    // Deliver 2 pre-half-press live-view ring-buffer frames identically to every controller.
    let dt = scene.tier.frame_dt_ms();
    for k in [-2.0, -1.0] {
        let pre = scene.observe(&plant, k * dt, 1, &mut rng);
        controller.observe_preview(&pre);
    }

    // Initial live-view exposure/readout after half-press.
    plant.advance_time_ms(dt);
    let mut obs = scene.observe(&plant, plant.time_ms(), 1, &mut rng);
    let mut status = AfStatus::Failed;

    for _ in 0..MAX_TRIAL_STEPS {
        match controller.step(&obs) {
            AfCommand::MoveTo {
                target_pulse,
                max_pps,
                flyby,
            } => {
                plant.move_to(target_pulse, max_pps, flyby);
                plant.advance_time_ms(dt);
                obs = scene.observe(&plant, plant.time_ms(), 1, &mut rng);
            }
            AfCommand::MoveVia {
                via_pulse,
                target_pulse,
                max_pps,
            } => {
                plant.move_to(via_pulse, max_pps, true);
                plant.move_to(target_pulse, max_pps, false);
                plant.advance_time_ms(dt);
                obs = scene.observe(&plant, plant.time_ms(), 1, &mut rng);
            }
            AfCommand::Capture { frames } => {
                let k = frames.clamp(1, 8);
                plant.advance_time_ms(f64::from(k) * dt);
                obs = scene.observe(&plant, plant.time_ms(), k, &mut rng);
            }
            AfCommand::Finish(s) => {
                status = s;
                break;
            }
            AfCommand::MoveAndFinish {
                via_pulse,
                target_pulse,
                max_pps,
                status: s,
            } => {
                if let Some(via) = via_pulse {
                    plant.move_to(via, max_pps, true);
                }
                plant.move_to(target_pulse, max_pps, false);
                status = s;
                break;
            }
        }
    }

    let final_optical_um = plant.optical_um();
    let target_um_at_exposure = scene.subject_z_um(plant.time_ms() + scene.shutter_lag_ms);
    let defocus_err_um = final_optical_um - target_um_at_exposure;
    let sharp = optics.evaluate_sharpness(&spec.optics, scene.aperture_f, defocus_err_um);
    let closer_to_background = scene
        .bg_plane
        .is_some_and(|(z_bg, _)| (final_optical_um - z_bg).abs() < defocus_err_um.abs());

    TrialOutcome {
        seed,
        model: spec.model,
        scenario,
        status,
        final_optical_um,
        target_um_at_exposure,
        defocus_err_um,
        blur_diameter_um: sharp.blur_diameter_um,
        closer_to_background,
        mtf50_ratio: sharp.mtf50_ratio,
        time_to_lock_ms: plant.time_ms(),
        reversals: plant.reversals(),
        total_pulses: plant.total_pulses(),
        clamped_cmds: plant.clamped_pulse_cmds() + plant.clamped_pps_cmds(),
        max_applied_pps: plant.max_applied_pps(),
        safety_ok: plant.verify_invariants().is_ok(),
    }
}

/// Evaluates a single regime across every seed in `seeds`.
pub fn evaluate_regime(
    spec: CameraSpec,
    scenario: ScenarioKind,
    seeds: SeedRange,
    optics: &dyn ForwardOpticsEvaluator,
    controller: &mut dyn AfController,
) -> Scorecard {
    let mut outcomes = Vec::with_capacity(seeds.len() as usize);
    for seed in seeds.start..seeds.end {
        outcomes.push(run_trial(spec, scenario, seed, optics, controller));
    }
    summarize(&spec, &outcomes)
}

/// Evaluates the full 14-regime matrix evenly across `seeds` (round-robin by index so
/// `14_000` seeds yields exactly `1,000` trials per regime).
pub fn evaluate_suite(
    spec: CameraSpec,
    seeds: SeedRange,
    optics: &dyn ForwardOpticsEvaluator,
    controller: &mut dyn AfController,
) -> (Scorecard, Vec<RegimeScorecard>) {
    let n_regimes = ScenarioKind::ALL.len();
    let total = seeds.len() as usize;
    let mut all = Vec::with_capacity(total);
    let mut buckets: Vec<Vec<TrialOutcome>> = (0..n_regimes)
        .map(|_| Vec::with_capacity(total / n_regimes + 1))
        .collect();

    for (idx, seed) in (seeds.start..seeds.end).enumerate() {
        let r = idx % n_regimes;
        let scenario = ScenarioKind::ALL[r];
        let out = run_trial(spec, scenario, seed, optics, controller);
        all.push(out);
        buckets[r].push(out);
    }

    let overall = summarize(&spec, &all);
    let per_regime = ScenarioKind::ALL
        .iter()
        .zip(buckets.iter())
        .map(|(&scenario, bucket)| RegimeScorecard {
            scenario,
            category: scenario.category(),
            scorecard: summarize(&spec, bucket),
        })
        .collect();
    (overall, per_regime)
}

fn summarize_coc(outcomes: &[TrialOutcome], aperture_f: f64, coc_um: f64) -> CocScorecard {
    let n = outcomes.len();
    if n == 0 {
        return CocScorecard {
            coc_um,
            half_dof_um: aperture_f * coc_um,
            hit_rate_0_5_coc: 0.0,
            hit_rate_1_0_coc: 0.0,
            locked_hit_rate_0_5_coc: 0.0,
            locked_hit_rate_1_0_coc: 0.0,
            soft_miss_lock_rate: 0.0,
            false_lock_rate: 0.0,
            background_grab_rate: 0.0,
            noise_false_lock_rate: 0.0,
        };
    }
    let (mut h05, mut h10, mut lh05, mut lh10, mut soft, mut bg, mut noise) =
        (0usize, 0, 0, 0, 0, 0, 0);
    for o in outcomes {
        let b = o.blur_diameter_um;
        let in05 = b <= 0.5 * coc_um;
        let in10 = b <= coc_um;
        if in05 {
            h05 += 1;
        }
        if in10 {
            h10 += 1;
        }
        if o.status == AfStatus::Locked {
            if in05 {
                lh05 += 1;
            }
            if in10 {
                lh10 += 1;
            } else if b <= 1.5 * coc_um {
                soft += 1;
            } else if o.closer_to_background {
                bg += 1;
            } else {
                noise += 1;
            }
        }
    }
    let inv = 1.0 / (n as f64);
    CocScorecard {
        coc_um,
        half_dof_um: aperture_f * coc_um,
        hit_rate_0_5_coc: (h05 as f64) * inv,
        hit_rate_1_0_coc: (h10 as f64) * inv,
        locked_hit_rate_0_5_coc: (lh05 as f64) * inv,
        locked_hit_rate_1_0_coc: (lh10 as f64) * inv,
        soft_miss_lock_rate: (soft as f64) * inv,
        false_lock_rate: ((bg + noise) as f64) * inv,
        background_grab_rate: (bg as f64) * inv,
        noise_false_lock_rate: (noise as f64) * inv,
    }
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = ((sorted.len() - 1) as f64) * q.clamp(0.0, 1.0);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

fn summarize(spec: &CameraSpec, outcomes: &[TrialOutcome]) -> Scorecard {
    summarize_at_aperture(spec, spec.optics.max_aperture_f, outcomes)
}

/// Summarizes trial outcomes against `spec`'s critical and standard APS-C CoC at `aperture_f`.
pub fn summarize_at_aperture(
    spec: &CameraSpec,
    aperture_f: f64,
    outcomes: &[TrialOutcome],
) -> Scorecard {
    let n = outcomes.len();
    let ap = aperture_f;
    let crit_coc = summarize_coc(outcomes, ap, spec.optics.coc_crit_um);
    let std_coc = summarize_coc(outcomes, ap, spec.optics.coc_std_um);
    if n == 0 {
        return Scorecard {
            trials: 0,
            green_lock_rate: 0.0,
            snap_fallback_rate: 0.0,
            fail_rate: 0.0,
            crit_coc,
            std_coc,
            p50_time_ms: 0.0,
            p95_time_ms: 0.0,
            mean_time_ms: 0.0,
            mean_reversals: 0.0,
            p95_reversals: 0.0,
            mean_pulses: 0.0,
            total_pulses: 0,
            mean_mtf50_ratio: 0.0,
            p50_mtf50_ratio: 0.0,
            safety_violations: 0,
            clamped_cmds: 0,
            max_applied_pps: 0,
        };
    }

    let (mut locked, mut snap, mut fail) = (0usize, 0, 0);
    let mut times = Vec::with_capacity(n);
    let mut revs = Vec::with_capacity(n);
    let mut mtfs = Vec::with_capacity(n);
    let mut time_sum = 0.0;
    let mut rev_sum = 0u64;
    let mut total_pulses = 0u64;
    let mut mtf_sum = 0.0;
    let mut safety_violations = 0u64;
    let mut clamped_cmds = 0u64;
    let mut max_applied_pps = 0u16;

    for o in outcomes {
        match o.status {
            AfStatus::Locked => locked += 1,
            AfStatus::SnapFallback => snap += 1,
            AfStatus::Failed => fail += 1,
        }
        times.push(o.time_to_lock_ms);
        revs.push(f64::from(o.reversals));
        mtfs.push(o.mtf50_ratio);
        time_sum += o.time_to_lock_ms;
        rev_sum += u64::from(o.reversals);
        total_pulses += o.total_pulses;
        mtf_sum += o.mtf50_ratio;
        if !o.safety_ok {
            safety_violations += 1;
        }
        clamped_cmds += u64::from(o.clamped_cmds);
        max_applied_pps = max_applied_pps.max(o.max_applied_pps);
    }

    times.sort_unstable_by(f64::total_cmp);
    revs.sort_unstable_by(f64::total_cmp);
    mtfs.sort_unstable_by(f64::total_cmp);
    let inv = 1.0 / (n as f64);

    Scorecard {
        trials: n,
        green_lock_rate: (locked as f64) * inv,
        snap_fallback_rate: (snap as f64) * inv,
        fail_rate: (fail as f64) * inv,
        crit_coc,
        std_coc,
        p50_time_ms: percentile_sorted(&times, 0.50),
        p95_time_ms: percentile_sorted(&times, 0.95),
        mean_time_ms: time_sum * inv,
        mean_reversals: (rev_sum as f64) * inv,
        p95_reversals: percentile_sorted(&revs, 0.95),
        mean_pulses: (total_pulses as f64) * inv,
        total_pulses,
        mean_mtf50_ratio: mtf_sum * inv,
        p50_mtf50_ratio: percentile_sorted(&mtfs, 0.50),
        safety_violations,
        clamped_cmds,
        max_applied_pps,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gr_af_core::{HybridAfController, HybridAfParams};
    use gr_sim_camera::AnalyticDefocusOptics;

    #[test]
    fn horizontal_blinds_1d_pdaf_blindness_zero_false_locks() {
        let optics = AnalyticDefocusOptics::default();
        for model in CameraModel::ALL {
            let spec = model.spec();
            // Confirm raw PDAF confidence is low on both IMX293 and IMX571 even at 10 EV.
            let mut rng = SimRng::from_seed(42);
            let scene = TrialScene::sample(spec, ScenarioKind::HorizontalBlinds, &mut rng);
            assert_eq!(scene.ev, 10.0);
            let plant = LeadscrewPlant::new(
                scene.plant_cfg,
                scene.initial_optical_pulse,
                scene.initial_dir,
            );
            let obs = scene.observe(&plant, 0.0, 1, &mut rng);
            for z in &obs.pdaf_zones {
                assert!(
                    z.confidence <= 0.05 && z.hv_ratio == 0.0,
                    "{model}: unexpected PDAF confidence {}",
                    z.confidence
                );
            }

            // 500 trials per camera: 0.0% false-lock rate, clean CDAF or Smart-Snap fallback.
            let mut ctrl = HybridAfController::new(HybridAfParams::for_profile(
                gr_sim_camera::profile_for_model(spec.model),
            ));
            let sc = evaluate_regime(
                spec,
                ScenarioKind::HorizontalBlinds,
                SeedRange::new(50_000, 50_500),
                &optics,
                &mut ctrl,
            );
            assert_eq!(
                sc.crit_coc.false_lock_rate, 0.0,
                "{model}: crit false_lock_rate={}",
                sc.crit_coc.false_lock_rate
            );
            assert_eq!(sc.std_coc.false_lock_rate, 0.0);
            assert_eq!(sc.fail_rate, 0.0, "{model}: unexpected red fail");
            assert!(
                sc.green_lock_rate > 0.5,
                "{model}: expected CDAF fallback locks, got {}",
                sc.green_lock_rate
            );
            assert_eq!(sc.safety_violations, 0);
        }
    }

    #[test]
    fn seed_split_rejects_empty_and_overlapping_ranges() {
        assert!(SeedSplit::new(
            SeedRange::new(0, 0),
            SeedRange::new(10, 20),
            SeedRange::new(30, 40),
        )
        .is_err());
        assert_eq!(
            SeedSplit::new(
                SeedRange::new(0, 100),
                SeedRange::new(99, 200),
                SeedRange::new(300, 400),
            ),
            Err(SeedSplitError::Overlapping {
                a: "train",
                b: "val"
            })
        );
        assert_eq!(
            SeedSplit::new(
                SeedRange::new(0, 100),
                SeedRange::new(100, 200),
                SeedRange::new(150, 400),
            ),
            Err(SeedSplitError::Overlapping {
                a: "val",
                b: "locked_holdout"
            })
        );
        assert_eq!(
            SeedSplit::new(
                SeedRange::new(0, 500),
                SeedRange::new(600, 700),
                SeedRange::new(400, 550),
            ),
            Err(SeedSplitError::Overlapping {
                a: "train",
                b: "locked_holdout"
            })
        );
        let bad_json = r#"{"train":{"start":0,"end":100},"val":{"start":50,"end":200},"locked_holdout":{"start":300,"end":400}}"#;
        assert!(serde_json::from_str::<SeedSplit>(bad_json).is_err());
        let empty_json = r#"{"train":{"start":0,"end":0},"val":{"start":10,"end":20},"locked_holdout":{"start":30,"end":40}}"#;
        assert!(serde_json::from_str::<SeedSplit>(empty_json).is_err());
        assert!(SeedSplit::new(
            SeedRange::new(0, 100),
            SeedRange::new(100, 200),
            SeedRange::new(200, 300),
        )
        .is_ok());
    }

    #[test]
    fn scorecard_partitions_locked_trials_exactly() {
        let optics = AnalyticDefocusOptics::default();
        let spec = CameraModel::Kb588.spec();
        let mut ctrl = HybridAfController::new(HybridAfParams::for_profile(
            gr_sim_camera::profile_for_model(spec.model),
        ));
        let (sc, per) = evaluate_suite(spec, SeedRange::new(0, 280), &optics, &mut ctrl);
        assert_eq!(per.len(), 14);
        assert!(per.iter().all(|r| r.scorecard.trials == 20));
        for c in [sc.crit_coc, sc.std_coc] {
            assert!(
                (c.false_lock_rate - (c.background_grab_rate + c.noise_false_lock_rate)).abs()
                    < 1e-12
            );
            let sum = c.locked_hit_rate_1_0_coc + c.soft_miss_lock_rate + c.false_lock_rate;
            assert!((sum - sc.green_lock_rate).abs() < 1e-12);
        }
        assert!((sc.green_lock_rate + sc.snap_fallback_rate + sc.fail_rate - 1.0).abs() < 1e-12);
    }
}
