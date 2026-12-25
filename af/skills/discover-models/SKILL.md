---
name: discover-models
description: Decompose autofocus modeling across phase strips, 2-3 frame DfD, scene/subject priors, and closed-loop policy; search classical, compact neural, and active-parameter-matched Sparse-MoE architectures in JAX sized to MAC/cycle, RAM/storage, mJ/lock, and data budgets. Use when choosing or sizing an AF model family. Don't use for loss/QAT tuning (use train-models) or closed-loop Pareto gating (use evaluate-and-hillclimb).
---

# Discover and Size Autofocus Models

Match every autofocus sub-problem to the smallest architecture that moves the
**closed-loop** Pareto frontier inside the camera's `ComputeEnvelope` and
available dataset size. Prototype and sweep candidates in **JAX** (canonical
training framework; [`af/scripts/train.py`](../../scripts/train.py)), then
export quantized integer weights for `#![no_std]` Rust inference in `af/vision`
with LSB parity verification.

## Core Formulas & Invariants

### Four-Way Problem Decomposition

Never collapse all of AF into one monolithic end-to-end network running at the
fastest sensor tick. Split by rate, input modality, and failure mode:

| Sub-problem | Family | Typical Rate | Inputs (`obs` only) | Outputs |
|---|---|---|---|---|
| Split-pupil phase | `split_pupil` | `120–400 Hz` | L/R strips, ZNCC/SAD lags, clip mask, EV, gyro | `(Δz_mu, log_sigma, conf)` |
| 2–3 frame DfD | `defocus` | `30–120 Hz` | LV luma sequence, `delta_step`, dual-band CDAF | Signed `(Δz_mu, log_sigma)` |
| Scene / subject prior | `scene` | `5–30 Hz` (on-demand) | Defocused LV frame, ROI, exposure/lens meta | `inv_depth`, `fg_mask`, `subj_box` |
| Closed-loop policy | `af/core` + `moe` | Per frame / `VD` | Fused posterior, velocity, backlash state, `α` | `Move(target)`, `Hold`, `Lock`, `Fail` |

### Architecture Search Space (Simple -> Expressive)

Always beat the classical baseline at matched latency before adding parameters:

| Tier | Candidates | Best Role | Hardware / Quantization Note |
|---|---|---|---|
| Classical | ZNCC, SAD, phase-only corr., heteroscedastic MLE, parabolic CDAF, Kalman/EKF | High-SNR 1-shot phase, sub-pixel peak, tracking, fallback | `< 50 kMAC`, zero training data; fails on bimodal occlusion & `EV -4` |
| Compact MLP / TCN | Residual MLP, dilated 1D TCN, depthwise-sep 1D conv | Phase-strip denoiser, confidence calibrator, 2–3 step residual | Tiny SRAM, SIMD-friendly, trivial INT8/INT4 QAT |
| 2D Conv | MobileNetV2/V3 (inverted residual), compact ConvNeXt (7×7 DW) | `defocus` (DfD) and `scene` subject/eye/fg heads | Favor 3×3/1×1 + ReLU over SiLU/GELU/LayerNorm on integer-only CPUs |
| Sequence / Global | Tiny SSM (selective/linear scan), hybrid MobileViT / linear attn | Multi-frame temporal stacking, global occlusion context | Watch `O(L^2)` softmax & state-cache RAM; keep SSM recurrence in INT16/32 |
| Sparse-MoE | `moe` (shared stem + `top-k` of `E` experts + shared head) | Regime specialization (daylight, `EV -4`, specular, macro, blinds) | Decouples **total** capacity (storage/RAM) from **active** MACs/lock |

### Hardware Roofline Sizing (MACs, Cycles, RAM, Storage, Energy)

Compute hard ceilings directly from `CameraProfile.compute` before launching a
JAX sweep:

```text
MAC_max   = (clock_mhz * 1e6 * latency_budget_us * 1e-6) / cycles_per_mac_int8
t_inf_us  = (active_macs * cycles_per_mac_int8) / clock_mhz
E_inf_mJ  = active_power_mw * t_inf_us * 1e-6
W_bytes   = sum_l (params_l * bits_l / 8) + scale_and_bias_overhead
RAM_bytes = W_resident + 2 * max_activation_bytes + temporal_cache_bytes
```

- **Roofline check:** Also bound by memory bandwidth
  `t_mem_us = W_active_bytes / bw_MB_per_s`. At batch `1`, dense MLPs and MoE
  experts are often **bandwidth-bound** (arithmetic intensity `≈ 1 MAC/weight`),
  so INT4 cuts both storage and DRAM traffic `~2×` even when compute stays INT8.
- **On-demand vs. idle duty cycle:** `E_lock = N_calls * E_inf_mJ + E_motor`.
  Keep `idle_power_mw = 0` (wake on half-press or motion trigger); a `150 mW`
  model running continuously for `30 s` burns `4,500 mJ` vs `0.75 mJ` for one
  `5 ms` on-demand call (`6,000×` difference).
- **Frame-sync (`VD`) cliff:** A `5.1 ms` model on a `200 Hz` (`5.0 ms`) loop
  costs `10.0 ms` (a full dropped frame). Leave `>= 15%` headroom below the
  tick period, or run `scene` asynchronously during the lens slew.

### Active-Parameter-Matched Sparse-MoE & Scaling Laws

- **Fair comparison:** Compare MoE against a dense model at **equal active
  parameters / active MACs** (not equal total parameters). In
  [`af/scripts/train.py`](../../scripts/train.py), `--active-params` solves for
  `hidden_dim` / `expert_dim` so `stem + router + top_k * expert + head`
  matches the dense budget.
- **Data-per-expert floor (`~10K`):** Effective examples per expert is
  `N_eff = N_train * top_k / E`. Sparse-MoE shifts the accuracy-per-FLOP
  frontier **only once `N_eff >= 10,000`** diverse examples (with balanced
  routing). Below `~10K/expert`, experts overfit and underperform a matched
  dense model; `train.py` flags this explicitly.
- **Capacity-vs-data scaling:** Follow a power-law check
  `L(P, D) ≈ L_irred + A * P^(-α) + B * D^(-β)` across 3–4 log-spaced
  `--active-params` points in JAX. For AF, `L_irred` is set by the Cramér-Rao
  photon/noise bound and `CoC` — once `L` nears `L_irred`, stop scaling the
  model and invest in multi-frame stacking, better uncertainty, or optics data.
  Rule of thumb: target `>= 10–20` unique scenes/crops per `1K` dense params
  before scaling up, and count **unique images**, not repeated EV augmentations.
- **MoE switching cost:** On-device, `top_k = 1` minimizes weight-fetch bytes
  and avoids blending two experts' quantization scales; flush or atomically
  invalidate temporal delta caches when the routed expert changes.

## Workflow & Commands

1. Read the target camera's `ComputeEnvelope` and derive `MAC_max`, `W_bytes`,
   and `E_inf_mJ`.
2. Sweep dense vs. active-parameter-matched `moe` in JAX on `train`/`val`
   shards (`--family auto` picks `split_pupil` on PDAF, `defocus` on CDAF-only).
3. Microbenchmark exported `AFQW` v1 weights against the camera's latency, RAM,
   and storage budgets with [`af/scripts/bench.py`](../../scripts/bench.py).

```bash
# Compare dense vs active-param-matched 8-expert top-1 MoE in JAX
python3 -B af/scripts/train.py --camera ricoh_gr4 --family split_pupil \
  --active-params 16000 --quant mixed --data-dir /tmp/af_smoke_gr4 --out-dir /tmp/m_dense
python3 -B af/scripts/train.py --camera ricoh_gr4 --family moe \
  --active-params 16000 --experts 8 --top-k 1 --quant mixed \
  --data-dir /tmp/af_smoke_gr4 --out-dir /tmp/m_moe

# Check MACs, estimated target latency/energy, RAM/storage fit, and quant error
./af/scripts/bench.sh --smoke --camera ricoh_gr4 --weights /tmp/m_moe/model.afqw \
  --checkpoint /tmp/m_moe/checkpoint.json --out-dir /tmp/b_moe
```

## Worked Examples

| Profile | Envelope (`clock`, `cyc/MAC`, budget) | `MAC_max` / `E_max` | RAM / Storage | Recommended Architecture |
|---|---|---:|---:|---|
| `ricoh_gr4` (masked-PDAF compact, Ricoh GR IV) | `800 MHz` ARMv7 NEON, `0.485`, `15 ms` (`5 ms` tick) | `24.74 MMAC` (`8.25`/tick) / `2.25 mJ` | `80 / 16 MiB` | Classical ZNCC + tiny INT8 `split_pupil` (`< 2 ms`); on-demand INT4-mixed `top_k=1` `moe` (`E=8–32` once `N_train >= 80K–320K`) |
| `ref_ff_dualpixel` (Dual-Pixel + VCM mirrorless) | `1,500 MHz` AArch64+NPU, `0.08`, `5 ms` | `93.75 MMAC` / `2.25 mJ` | `256 / 128 MiB` | Dense 1D/2D `split_pupil` TCN/ConvNeXt at `240 Hz` + async `scene` eye/subject head (`192×128`) + large `moe` (`E=16–64`, `top_k=1–2`) |
| `ref_compact_cdaf` (CDAF-only compact) | `1,000 MHz` ARMv8 NEON, `0.25`, `8 ms` | `32.00 MMAC` / `1.60 mJ` | `64 / 16 MiB` | No `split_pupil`; 2–3 frame `defocus` (DfD) MobileNet/MLP + dual-band CDAF + lightweight `scene` foreground prior |

*(X-Trans compacts `fuji_x100vi` and `fuji_xt30iii` estimate `1,200 MHz`,
`0.12 cyc/MAC`, `6 ms` -> `60.0 MMAC` / `2.40 mJ`, `256 / 64 MiB`; note
`fuji_x100vi`'s tighter `12.2 µm` half-DoF and slower unit-focus lens favor
higher 1-shot accuracy over extra micro-steps, while `fuji_xt30iii` + zoom
benefits from conditioning on focal length and `N_min(f)`.)*

## Verification Checklist

- [ ] Candidate beats classical ZNCC/CDAF baseline on `val` closed-loop, not just open-loop MAE.
- [ ] `t_inf_us <= 0.85 * latency_budget_us`, `W_bytes <= storage_budget_bytes`, `RAM_bytes <= ram_budget_bytes`.
- [ ] MoE is compared against an **active-parameter-matched** dense baseline and satisfies `N_train * top_k / E >= 10,000` before promotion.
- [ ] `CDAF-only` profiles route to `defocus`/`scene`/`moe` (never `split_pupil`).
- [ ] All ops map cleanly to integer-only kernels in `af/vision` (no hidden FP32/heap/dynamic shapes).

## Anti-Patterns

- **Comparing 64M-total MoE only to a tiny dense model (or on 5K samples):** Confounds compute with capacity or starves experts below `10K/expert`.
- **Picking architectures by FP32 desktop FLOPs alone:** Ignores batch-1 DRAM bandwidth, `VD` frame-slip cliffs, and INT8/INT4-unfriendly activations.
- **Running `scene` continuously during idle preview:** Drains the battery for frames the user never shoots.
- **Scaling parameters past the Cramér-Rao photon floor:** Cannot extract phase from zero-SNR `EV -4` frames without stacking or longer exposure.
