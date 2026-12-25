---
name: train-models
description: Train, distill, and QAT-quantize camera-agnostic autofocus models in pure-functional JAX with heteroscedastic uncertainty, valid_mask multi-task losses, forward-optics DR, MoE load balancing, INT8/INT4/mixed export, and anti-oracle-leakage checks. Use when running or modifying AF training and weight export. Don't use for dataset curation (use source-data) or closed-loop benchmarking (use evaluate-and-hillclimb).
---

# Train and Quantize Autofocus Models (JAX)

**JAX** is the single canonical training framework for `af/` (paired with
**Rust** for `af/{core,vision,data,hil}`, `sim/*`, and `fw/*`). Training code
in [`af/scripts/train.py`](../../scripts/train.py) is pure-functional (`jax`,
`jax.numpy`, `jax.lax`, `jax.jit`, `jax.value_and_grad`, `jax.random.key`,
`jax.custom_vjp`, `jax.sharding`) and depends only on `jax` and `numpy`
([`af/scripts/requirements.txt`](../../scripts/requirements.txt)).

## Core Formulas & Invariants

### Multi-Task Heteroscedastic Loss & `valid_mask`

A closed-loop AF controller needs **calibrated uncertainty**, not just a point
estimate: an overconfident wrong jump causes a false lock or reversal. Predict
`9` outputs (`mu`, `log_sigma`, `inv_depth`, `fg_logit`, `conf_logit`,
`box[4]`) with `log_sigma` clamped to `[-4.0, 2.5]` and normalize defocus by
the camera's physical scale (`half_dof` / step pitch):

- **Heteroscedastic Laplace NLL** (robust to heavy-tailed specular/occlusion
  outliers vs. Gaussian `r^2`):
  `L_def = sqrt((mu - y)^2 + 1e-6) / exp(s) + s`, where `s = clip(log_sigma, -4, 2.5)`.
- **Permissive teacher distillation** (`TEACHER_PRIOR` bit, `1<<5`):
  `L_tch = sqrt((mu - mu_t)^2 + 1e-6) / sigma_t + 0.25 * (s - log(sigma_t))^2`
  (`sigma_t >= 0.05`). Only distill from SPDX-permissive teachers (e.g.
  `Apache-2.0`/`MIT`/`BSD`); never inherit `CC-BY-NC` weights.
- **Auxiliary heads:** `L_dep = SmoothL1(inv_depth, β=0.25)`,
  `L_fg = BCEWithLogits`, `L_cnf = BCEWithLogits`,
  `L_box = mean(SmoothL1(box, β=0.1))`. Default weights: `1.0` defocus,
  `0.35` teacher, `0.30` depth, `0.25` fg, `0.25` conf, `0.20` box.
- **Masked reduction (no `NaN` on empty heads):**
  `masked_mean(v, m) = where(sum(m) > 0, sum(v * m) / max(sum(m), 1), 0)`.
  Replace missing/non-finite targets with safe finite values *before*
  multiplying by `m = 0` because `0.0 * NaN == NaN` in JAX `grad`.

### Forward-Optics Domain Randomization

Train across randomized `phase_gain_scale` (`±12%`), `cal_offset_steps`
(`±1.5`), `read_noise_scale` (`0.8–1.4×`), EV (`-4` to `+12`), aperture,
veiling glare, and (for zooms) focal length `f` + `N_min(f)`. Re-draw noise
once per exposure in linear light; keep DR parameters strictly out of `obs` so
the model learns to widen `sigma` when SNR drops or strips clip.

### Sparse-MoE Load Balancing & Data-per-Expert Floor

- **Sparse top-`k` dispatch:** Route via `probs = softmax(router(h))`,
  `top_v, top_i = lax.top_k(probs, k)`. Keep `gates = top_v` when `k == 1`
  (Switch-Transformer unnormalized gate so `∂gates/∂router != 0`; normalizing
  `top_v / top_v == 1` kills the router's task-loss gradient) and renormalize
  `gates = top_v / sum(top_v)` for `k > 1`. Execute only the `k` selected
  experts (`e_w[top_i]`) with residual `h2 = h1 + sum_k gates_k * expert_k(h1)`.
- **Switch auxiliary loss:**
  `L_aux = λ * E * sum_e (stop_gradient(f_e) * p_e)`, where `f_e` is the
  fraction of valid routed slots sent to expert `e` and `p_e` is its mean
  router probability (minimized at uniform `1/E`, preventing expert collapse).
- **Data floor:** Require `N_train * top_k / E >= 10,000` before trusting an
  MoE over an active-parameter-matched dense model; otherwise reduce `E` or
  collect more unique scenes.

### Pure-JAX STE QAT, Sharding & `AFQW` v1 Export

- **Symmetric per-output-channel quantization** (no `-128`/`-8` asymmetry):
  `scale = max(max_j |w_ij| / qmax, 1e-8)` (`f32`), `q = clip(round_half_away(w / scale), -qmax, qmax)`
  with `qmax = 127` (`int8`) or `7` (`int4`). Biases use symmetric Q16.16
  `int32` (`scale = 65536.0`).
- **Modes:** `int8` (all 8-bit), `int4` (all 4-bit), `mixed` (keeps sensitive
  `stem`, `router`, and `head` in `int8`; compresses `body` and `expert_*` to
  `int4` — best accuracy-per-byte for MoE).
- **`jax.custom_vjp` STE:** Warm up in FP32 for the first half of training
  (`--qat-start-epoch -1` -> `epochs // 2`), then enable fake-quantization in
  the forward pass with identity gradient `g` in the backward pass. Use
  `jax.random.key(seed)` (never legacy global RNG), pure-JAX decoupled AdamW
  with cosine decay (`--min-lr-ratio 0.1`), and global-norm grad clipping.
- **Single-to-multi-device parallelism:** `train.py` builds a 1D
  `Mesh(devices, ("data",))`, replicates `params`/`opt_state` (`P()`), shards
  batches along `P("data")` (padding the tail with `sample_valid = 0` and all
  label masks `0` to avoid `jax.jit` recompiles), and works identically on CPU,
  GPU (`jax[cuda12]`), and TPU (`jax[tpu]`).
- **Export & LSB parity:** Write 8-byte-aligned, CRC-32-checked `AFQW` v1
  (`model.afqw`) atomically via `.part` -> rename, reload it, and verify
  dequantized reference parity (and `<= 1 LSB` / bit-exact integer parity when
  lowering into Rust `af/vision` runtime kernels).

### Hard `obs`-vs-`gt` Anti-Oracle-Leakage & Calibration

- **Fail-closed allowlist:** Every key in `obs` must be in `ALLOWED_OBS_KEYS`
  and must **not** match oracle patterns (`gt`, `target`, `true_`, `oracle`,
  `defocus_um`, `depth_m`, `cal_offset`, `phase_gain`, `backlash_true`, etc.).
- **Split fence:** Reject any `holdout` / `locked_holdout` / `test_holdout`
  record in `--data-dir` or `--val-dir` with non-zero exit.
- **Post-QAT calibration:** Check `z = |mu - y| / sigma` on `corpus_val`
  (for a calibrated Laplace, `E[z] ≈ 1.0`, median `z ≈ ln(2) = 0.693`, and
  `P(z <= 3) ≈ 95.0%`). Fit any scalar temperature `s -> s + log(T)` on `val`
  only, never on `holdout`.

## Workflow & Commands

```bash
# Install canonical JAX dependencies (CPU; swap jax[cuda12] or jax[tpu] as needed)
pip install -r af/scripts/requirements.txt

# Train + mixed-precision STE QAT + AFQW v1 export (deterministic seed)
python3 -B af/scripts/train.py --camera ricoh_gr4 --family moe \
  --active-params 8000 --experts 4 --top-k 1 --quant mixed \
  --epochs 12 --seed 20261224 --data-dir /tmp/af_smoke_gr4 --out-dir /tmp/run_gr4

# Multi-device data-parallel smoke on 2 virtual CPU devices (or real GPU/TPU)
XLA_FLAGS=--xla_force_host_platform_device_count=2 python3 -B af/scripts/train.py \
  --camera ref_ff_dualpixel --family split_pupil --num-devices 2 \
  --data-dir /tmp/af_smoke_ff --out-dir /tmp/run_ff

# Offline CRC-32 & schema check on exported weights (no JAX; pass --camera <id>)
python3 -B af/scripts/train.py --camera ricoh_gr4 --verify-export /tmp/run_gr4/model.afqw
```

## Worked Examples

- **Masked-PDAF compact (Ricoh GR IV, `ricoh_gr4`):** `in_dim = 39`
  (`split_pupil`) or `70` (`moe`). Train `moe` with `--quant mixed` (INT8
  `stem`/`router`/`head`, INT4 experts) so `EV -4` and specular experts stay
  compact inside `16 MiB` storage. Peripheral samples have `PHASE_OBS = 0`;
  `moe` keeps training them via LV/DfD features while `split_pupil` skips them
  cleanly. (On `fuji_x100vi` `in_dim = 45` and `fuji_xt30iii` `in_dim = 41`,
  pass `--lens xc_15_45mm_ois --focal-length-mm 45` to match zoom optics.)
- **Dual-Pixel + VCM mirrorless (`ref_ff_dualpixel`):** `in_dim = 47`
  (`split_pupil`). High `f/1.4` SNR and `100%` pair density reward tighter
  `int8` QAT on the phase head and multi-device `jax.sharding` across GPU/TPU
  over large M2/M3 corpora; include `TEACHER_PRIOR` + `SUBJECT_BOX` on `scene`.
- **CDAF-only compact (`ref_compact_cdaf`):** `PHASE_OBS = 0` everywhere;
  `--family auto` selects `defocus` (`in_dim = 46`), while explicit
  `--family split_pupil` fails cleanly (or exits `0` with `status=skipped`
  under `--allow-empty`). Keep `DFD_PAIR` (`1<<9`) and `CONFIDENCE` (`1<<8`)
  active so flat/low-contrast frames predict wide `sigma` instead of guessing.

## Pre-Scale Saturation & Motivation Gate

Before committing compute to any large training sweep, run
[`af/scripts/motivate_training.py`](../../scripts/motivate_training.py) on
`train`/`val` only (`holdout` is unconditionally blocked, with no override).
Never motivate a run from open-loop MAE/MSE alone — a head must pass **all 6
gates** (fail-closed `GO` / `NO-GO`):

- [ ] **G1 — Classical saturation & ceiling:** Best zero-ML classical frontier
  is saturated (marginal lever gain `< +0.002 HV`), and the head's `0`-error
  ceiling at `1.5 ms` clears `ΔHV50_max >= +0.010` and `ΔHV95_max >= +0.015`
  (keep S1-only and duty-capped pre-S1 frontiers strictly separate).
- [ ] **G2 — Non-redundant marginal value:** Exact `2^5` coalition analysis
  shows `Shapley(HV50) >= +0.005`, `LOO(HV50) >= +0.005`, or
  `LOO(HV95) >= +0.010` (not subsumed by cheaper/other heads).
- [ ] **G3 — Latency & QAT feasibility:** Target INT8 `P_active` fits
  `latency_ms <= latency_max*` (with `ceil()` VD-slip billing) and
  `ram_budget_bytes`; matched INT8 STE-QAT vs. FP32 has `rel_mae_gap <= 10%`
  and `ΔHV50` drop `<= 0.005`.
- [ ] **G4 — Non-saturated scaling slope:** Matched-schedule converged
  `L(N, P) = E_inf + A·N^(-α) + B·P^(-β)` fit has `R² >= 0.80`, diagnosis in
  `{DATA-BOUND, CAPACITY-BOUND}`, remaining reducible share `>= 5%` (95% CI
  `> 0`), `E_inf < MAE*`, and projected target `<= MAE*`.
- [ ] **G5 — Closed-loop translation (no mirage):** Projected `ΔHV50 >= +0.010`
  (95% CI `> 0`, `>= +0.005` over best cheap local run), `ΔHV95 >= +0.015`,
  `ΔHV50(FL<=5%) >= 0`, and calibrated `ECE <= ECE*` (reject
  `OBJECTIVE/CALIBRATION-BOUND` heads where MAE drops but HV stalls).
- [ ] **G6 — Hygiene & pre-registration:** `holdout_accessed = false`, zero
  oracle/safety/slew violations, MoE `N * top_k / K >= 10,000`, and a
  pre-registered failure regime, target `(MAE, ECE, latency_ms)`, predicted
  `+ΔHV` [95% CI], cheapest falsification run, and compute budget.

```bash
python3 -B af/scripts/motivate_training.py --camera ricoh_gr4 --mode sensitivity --seed 20261225 --out-json /tmp/sens.json --out-md /tmp/sens.md
python3 -B af/scripts/motivate_training.py --camera ricoh_gr4 --mode scaling --runs-json /tmp/runs.json --sensitivity-json /tmp/sens.json --out-json /tmp/scal.json
python3 -B af/scripts/motivate_training.py --camera ricoh_gr4 --mode gate --sensitivity-json /tmp/sens.json --scaling-json /tmp/scal.json --out-json /tmp/gate.json
```

## Verification Checklist

- [ ] Zero oracle/GT keys in `obs`; zero `holdout` records in `train` or `val` shards.
- [ ] Training loss is finite, `NaN`/corrupt records are logged in `train_report.json` `skip_counts`, and masked-out heads produce zero gradient.
- [ ] Same `--seed` and device count reproduce identical `model.afqw` `SHA-256`.
- [ ] `train.py --verify-export` passes CRC-32 and reload parity; `quant_error` is checked against FP32 (and `<= 1 LSB` after lowering to `af/vision`).
- [ ] `corpus_val` uncertainty is calibrated (`E[|mu - y| / sigma] ≈ 1.0`); MoE routing is non-collapsed.

## Anti-Patterns

- **Optimizing Gaussian MSE or MAE without `log_sigma`:** Specular outliers dominate gradients and the controller cannot tell a guess from a lock.
- **Multiplying `NaN` targets by `mask = 0` inside `jax.grad`:** Produces `NaN` gradients; sanitize targets at load time or with `jnp.where` before the loss.
- **Quantizing `router` or `head` to INT4 via PTQ only:** Flips MoE expert assignments and biases sub-pixel `mu`; use `--quant mixed` with STE QAT.
- **Using `round`-to-even in JAX while exporting `round_half_away`:** Introduces silent 1-LSB drift between QAT, `AFQW`, and Rust `af/vision`.
- **Maintaining parallel training frameworks:** Splits QAT/export parity and doubles drift; keep JAX as the single canonical trainer.
