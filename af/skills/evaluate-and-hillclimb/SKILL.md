---
name: evaluate-and-hillclimb
description: Evaluate autofocus controllers and quantized models in closed loop using CoC, MTF50, false-lock, hunt, lock-ms, and energy-mJ metrics, 2D/3D Pareto frontiers and hypervolume, nominal+DR sweeps, paired A/B gates, and strict val-only hill-climbing with holdout audits. Use when benchmarking, comparing, or tuning AF candidates. Don't use for scene construction (use build-world) or model training (use train-models).
---

# Evaluate and Hill-Climb Autofocus

Open-loop phase MAE is a diagnostic, **never** a ship gate. A model with lower
average MAE can stall or *hurt* closed-loop AF if its tail errors are
overconfident (triggering false locks), if it flips sign near focus (causing
backlash reversals), or if its latency slips past a sensor `VD` tick. Always
promote candidates on **closed-loop** multi-objective Pareto metrics.

## Core Formulas & Invariants

### Closed-Loop vs. Open-Loop Gap & Core Metrics

Evaluate every trial at the **capture exposure midpoint**
`t_eval = t_finish + t_shutter_lag + 0.5 * t_exp_cap`, under the exact same
controller-blind oracle:

| Metric | Definition | Direction / Gate |
|---|---|---|
| `hit_crit_pct` (CoC) | Emits `Lock` with `CoC = abs(Δz') / N_eff <= c_crit` (also `hit_std_pct`) | Maximize (`miss_pct = 100 - hit_crit_pct`) |
| `mtf50_ratio` | `MTF50(t_eval) / MTF50(peak)` on 2D defocused image | Maximize (catches focus shift & PSF asymmetry) |
| `false_lock_pct` | Controller emits `Lock` while `CoC > c_fail` (catastrophic blur) | Hard safety cap (default `<= 1.0%`) |
| `hunt` / reversals | Mean direction reversals & excess motor travel per trial | Minimize (visible viewfinder pumping & wear) |
| `lock_ms` (p50, p95) | Half-press to `Lock`/`Fail`, snapped to `VD` frame sync | Minimize (p95 exposes dark/macro stalls) |
| `energy_mJ` | `(P_drive*t_move + P_hold*t_hold + P_cpu*t_cpu) / 1000` | Minimize (`1 mWh = 3,600 mJ`) |

*Note:* Abstaining (`Fail`) on an impossible scene is **not** a false lock,
whereas emitting `Lock` on a blurry frame is — always report both `hit_crit_pct`
and `false_lock_pct` so a candidate cannot game one by refusing everything or
locking blindly.

### 2D / 3D Pareto Frontier & Dominated Hypervolume

Filter to **feasible** points (`false_lock_pct <= false_lock_cap_pct`) before
computing dominance. In minimization coordinates, `a` dominates `b` iff
`∀i: a_i <= b_i` and `∃i: a_i < b_i`.

- **2D `(quality, speed)`:** Minimize `(miss_pct, lock_ms)` against reference
  point `R_2D = (100.0 %, 500.0 ms)` (plus `p95` ref `1,000.0 ms`).
  Exact normalized `HV_2D ∈ [0, 1]` via sorted staircase sweep divided by
  `100 * 500`.
- **3D `(quality, speed, energy)`:** Minimize `(miss_pct, lock_ms, energy_mJ)`
  against `R_3D = (100.0 %, 500.0 ms, 500.0 mJ)`. Exact `HV_3D ∈ [0, 1]` via
  `z`-slice sweep: sort unique `energy_mJ` values ascending and sum
  `HV_2D(active_xy) * (z_{k+1} - z_k) / 500.0`.
- **Frozen presets:** Sweep `α ∈ [0, 1]` on `train`/`val` only; freeze named
  operating points (`rapid`, `fast`, `snappy`, `canonical`, `strict`,
  `accurate`, `precision`) for holdout audits.

### Nominal + DR Robustness & Hardware Benchmarking

- **Dual realism:** Every report evaluates **both** `nominal` and
  `domain_randomized` (`±12%` phase gain, `±40%` backlash, `0.8–1.4×` read
  noise, `±1.5`-step cal offset). Reject candidates that gain on `nominal`
  while regressing `domain_randomized` HV or breaching the DR false-lock cap.
- **Hardware microbench:** Pair closed-loop runs with `--weights model.afqw`
  and `--checkpoint checkpoint.json` to measure active/total MACs, weight &
  RAM bytes vs. `ComputeEnvelope`, estimated target cycles/latency/mJ, host
  throughput, and FP32-vs-quantized MAE/max error. On target silicon or
  emulation, verify cycle counts and `<= 1 LSB` parity against Rust `af/vision`.

### Paired A/B Statistical Gates

Run baseline and candidate on **identical** trial seeds (common random numbers)
to cancel scene-to-scene variance:

- **Paired bootstrap CI:** Resample per-trial differences `d_i = cand_i - base_i`
  (e.g. `1,000+` draws) and report the `95%` CI for `Δin_focus_pp`,
  `Δlock_ms`, and `Δenergy_mJ`. Require the CI to exclude `0` in the favorable
  direction (or stay within tolerance for non-inferiority).
- **Rare-event false locks:** At `p = 1%`, `N = 100` has `SE = 1.0 pp` (too
  noisy); use `N >= 2,800` on `val` and `N >= 14,000` on `holdout` (or paired
  McNemar / exact binomial bounds) before claiming a false-lock reduction.
- **Regression gate:** Pass `--baseline prev.json --fail-on-regression` with
  explicit `--max-hv-regression` and `--max-fl-regression-pp`.

### Strict `val`-Only Hill-Climbing, Holdout Audit & Tethered HIL

1. **Mutate / fit on `train`:** `--tune` is allowed **only** on `--split train`.
2. **Select on `val`:** Run `--alpha-grid` sweeps, ablations, and checkpoint
   selection on `--split val` (default). Keep a single-change ablation log.
3. **Audit `holdout` once:** [`af/scripts/bench.py`](../../scripts/bench.py)
   blocks `--split holdout` unless `--confirm-holdout-audit` is passed, and
   forbids `--tune` and `--alpha-grid` sweeps on `holdout`.
4. **Optional tethered HIL loop:** Once a frozen preset wins in sim, validate
   on a real body with interleaved Stock-vs-Candidate A/B trials, bidirectional
   MTF50 self-labeling, and strict motor/thermal/battery/shutter interlocks
   (see `af/skills/tether-and-calibrate/` and `af/hil/`; camera-specific
   firmware shims live under `fw/hil/`).

## Workflow & Commands

```bash
# 1. Fast offline val benchmark + 2D/3D Pareto HV + model microbench
./af/scripts/bench.sh --smoke --camera ricoh_gr4 --split val \
  --weights /tmp/run_gr4/model.afqw --checkpoint /tmp/run_gr4/checkpoint.json \
  --out-dir /tmp/bench_base

# 2. Real workspace Rust simulator (gr-sim-eval) when compiled
./af/scripts/bench.sh --camera ricoh_gr4 --split val --sim-backend gr-sim \
  --trials-per-regime 200 --out-dir /tmp/bench_grsim

# 3. Baseline-vs-candidate regression diff gate
./af/scripts/bench.sh --smoke --camera ricoh_gr4 --split val \
  --baseline /tmp/bench_base/bench_report.json --fail-on-regression \
  --out-dir /tmp/bench_cand

# 4. One-shot frozen-preset holdout audit (never use for tuning!)
./af/scripts/bench.sh --camera ricoh_gr4 --split holdout \
  --confirm-holdout-audit --presets rapid,canonical,precision \
  --out-dir /tmp/bench_holdout_audit
```

## Worked Examples

- **Masked-PDAF compact (Ricoh GR IV, `ricoh_gr4`):** `bench.py` invokes
  `gr-sim pareto` when available (converting `mWh -> mJ` via `× 3,600`) and
  tags `analytic_reference` otherwise. Watch `near_peak_backlash_reversal`
  (`10`-step lash -> anti-backlash seat cuts false locks) and
  `night_street_speculars` (`EV -3`–`-4` tail p95). (For `fuji_x100vi`, check
  `--nd-engaged` for the `-4 EV` ND penalty; for `fuji_xt30iii`, compare
  `--lens xf_23mm_f2` vs `--lens xc_15_45mm_ois --focal-length-mm 45`.)
- **Dual-Pixel + VCM mirrorless (`ref_ff_dualpixel`):** Because `lash = 0.5`
  (`<= 1.0` step), anti-backlash is skipped. `HV_3D` matters especially here:
  VCM hold power and `450 mW` compute penalize unnecessary extra `VD` waits,
  and `approaching_walker` dominates `f/1.4` `miss_pct` if velocity lead lags.
- **CDAF-only compact (`ref_compact_cdaf`):** Every trial starts with a
  multi-frame probe/DfD bracket, so `lock_ms` and `energy_mJ` sit higher than
  PDAF; evaluate against a CDAF baseline (never compare raw `HV` across
  different cameras as if they shared optics) and watch reversal count on
  `low_contrast_skin_concrete` and `night_street_speculars`.

## Verification Checklist

- [ ] `bench_report.json` records `closed_loop.backend` (`gr-sim` vs `analytic_reference`), `split`, `seed`, and `camera.camera_id`.
- [ ] Both `nominal` and `domain_randomized` meet `false_lock_pct <= false_lock_cap_pct`.
- [ ] Capped `hv_2d_capped_norm` and `hv_3d_capped_norm` (alongside uncapped `hv_2d_norm` / `hv_3d_norm`) use fixed reference bounds.
- [ ] Paired A/B 95% CIs use matched seeds; no `holdout` run occurred during tuning/selection.
- [ ] Quantized model fits `ComputeEnvelope` latency, RAM, and storage with `>= 15%` `VD` headroom.

## Anti-Patterns

- **Shipping on open-loop MAE alone:** Misses uncalibrated `sigma`, false locks, hunting, and `VD` frame slips.
- **Peeking at `holdout` iteratively ("just one more tweak"):** Turns `holdout` into `val` and invalidates generalization claims.
- **Collapsing Pareto to one unweighted mean (or omitting `false_lock_pct`):** Hides a `3%` catastrophic false-lock spike behind a `5 ms` speedup.
- **Mixing `analytic_reference` and `gr-sim` numbers in one diff:** Always compare baseline and candidate on the same `sim_backend`, camera, and seed.
- **Comparing unpaired random seeds on small `N`:** Drowns real `0.5–1.0 pp` gains in scene-sampling noise.
