---
name: build-world
description: Construct physically grounded autofocus simulation worlds with multi-layer depth/alpha occlusion, linear-light HDR speculars, motion and gyro trajectories, adversarial stress regimes, tolerance domain randomization, and locked 3-way splits. Use when authoring AF benchmarks, scenes, or domain-randomization specs. Don't use for upstream dataset licensing (use source-data) or scoring/hill-climbing (use evaluate-and-hillclimb).
---

# Build an Autofocus Simulation World

An AF controller only generalizes to real cameras if its world reproduces the
failure modes that defeat single-plane Gaussian benchmarks: semi-transparent
defocused occluders, unclipped HDR speculars, periodic aliasing, horizontal
edges, moving subjects, hand shake, and per-unit manufacturing drift.

## Core Formulas & Invariants

### Multi-Layer Depth/Alpha Occlusion Planes

Quantize scene depth into `K` layers (typically `K <= 8`) in **image-plane
extension** `z_ext_um = f^2 / (s - f)` — never uniform meters, because `0.2 m`
to `0.3 m` spans far more defocus than `10 m` to `100 m`. Split only when a
layer spans at least `min_layer_span_um` (e.g. `10 µm`).

For each layer `k` (sorted front-to-back, nearest first), convolve **both**
premultiplied linear radiance `α_k * L_k` and alpha `α_k` with the layer's PSF
`h_k` (circular pillbox for CDAF/MTF50; left/right half-disc for split-pupil):

```text
C_k = (α_k * L_k) * h_k,    A_k = α_k * h_k
C_out <- C_out + T * C_k,   T   <- T * (1 - A_k)    # init C_out = 0, T = 1
```

- **Why front-to-back Porter-Duff:** A sharp foreground never bleeds into a
  blurred background, while a defocused foreground silhouette (`A_k < 1`)
  semi-transparently reveals the sharp background behind it (producing genuine
  bimodal phase-correlation curves and background-grab traps).
- **Numerical stability:** For large radii (`r > 4 px`), use `f64` horizontal
  row-prefix-sum scanlines (`O(R)` per pixel) so `10^4:1` HDR speculars never
  suffer catastrophic `f32` cancellation. For small radii (`r <= 4 px`), use
  equal-area polar quadrature for sub-`0.005 px` centroid accuracy.

### Linear-Light HDR & Speculars

- Keep scene radiance in linear units before PSF convolution, then apply
  exposure scaling, shot + read + row noise, and hard ADC clipping **last**.
- Include point/small-area speculars at `10×–10^4×` diffuse 18% grey. When
  defocused to radius `r`, a specular's peak scales as `1 / (π r^2)`: a `500×`
  highlight still clips or dominates CDAF gradients at `r = 10 px`
  (`500 / 314 ≈ 1.59×`), creating false sharpness peaks on bokeh rims.
- Add veiling glare / backlight flare as an additive linear floor `L_flare`
  (lowers Michelson contrast without changing edge geometry, punishing
  un-normalized SAD and raw CDAF thresholds).

### Motion & Gyro Trajectories

- **Subject depth motion:** Advance `s(t) = max(s_mfd, s_0 + v * t + 0.5 * a * t^2)`
  continuously through every exposure and evaluate oracle blur at the **exposure
  midpoint** `t_eval = t_finish + t_shutter_lag + 0.5 * t_exp_cap`. Note axial
  image-plane speed scales as `|dz'/dt| = f^2 * |v| / (s - f)^2` (a `1.2 m/s`
  walker at `1.2 m` moves `4×` faster in focus steps than at `2.4 m`).
- **Camera shake & pan:** Combine physiological tremor (`4–12 Hz`,
  `0.01–0.05 rad/s`) with deliberate pans (`0.14–0.50 rad/s`). Convert to
  pixel shift `Δx_px = (f_mm * 1000 / p_um) * ω_residual * Δt` after applying
  the profile's stabilization (`none`, `ibis`, `lens_ois`, `ibis_plus_ois`).

### Adversarial Regime Taxonomy (14-Regime Matrix)

Cover every failure axis explicitly (mirrors `sim/world/src/scenario.rs` and
[`af/scripts/bench.py`](../../scripts/bench.py)):

| Category | Regimes | Primary Failure Mode Tested |
|---|---|---|
| Lighting / SNR (5) | `bright_daylight`, `shaded_overcast`, `dim_indoor`, `night_street_speculars`, `strong_backlight_flare` | Low-light (`EV -4`) photon starvation, specular bokeh bias, backlit veiling glare |
| Optical / Geometry (6) | `macro_infinity_jump`, `foreground_busy_background`, `horizontal_blinds`, `periodic_brick_aliasing`, `low_contrast_skin_concrete`, `off_center_roi` | Macro stroke, occlusion background grab, 1D-PDAF blind axis, repetitive cycle-slip, flat texture, outside-PDAF fallback |
| Motion / Control (3) | `approaching_walker`, `pan_and_gyro_shake`, `near_peak_backlash_reversal` | Fast-moving lag/lead, stack-smear & pan flush, bidirectional backlash deadband |

### Tolerance Domain Randomization (DR)

Draw hidden per-trial manufacturing/thermal tolerances from an **isolated**
PRNG stream (never perturbing the scene RNG, and **never** exposed in `obs`):

| Parameter | Nominal | Typical DR Range | Physical Cause |
|---|---:|---:|---|
| `phase_gain_scale` | `1.0` | `[0.88, 1.12]` (`±12%`) | Microlens/pupil tolerance, zoom/temp drift |
| `backlash_steps` | `L_nom` | `0.6–1.4 × L_nom` (e.g. `±4` on `10`) | Leadscrew wear, grease viscosity, gravity |
| `read_noise_scale` | `1.0` | `[0.80, 1.40]` | Sensor heating, die-to-die variation |
| `cal_offset_steps` | `0.0` | `[-1.5, +1.5]` steps | PDAF-to-sensor flange/shim zero-point error |

### Locked 3-Way `train` / `val` / `holdout` Split Design

- **Target ratio:** `30% train / 20% val / 50% locked_holdout` (large holdout
  keeps rare `<= 1%` false-lock confidence intervals tight).
- **Disjoint by construction:** Reject empty or overlapping seed ranges at
  construction (e.g. `SPEC.md`: `[0, 2800)`, `[5000, 7800)`, `[10000, 24000)`).
  For real-image manifests, group by scene/room/author and pin a
  `split_lock_sha256` verified on every load.
- **No peeking:** Fit/mutate on `train`, select checkpoints/hyperparameters on
  `val`, and audit `holdout` **once** on frozen named presets.

## Workflow & Commands

1. Verify the locked manifest and offline 2D fixture renderer (zero cache needed).
2. Run both `nominal` and `domain_randomized` sweeps across all 14 regimes on
   `--split train` or `--split val` via [`af/scripts/bench.sh`](../../scripts/bench.sh).
3. Inspect per-regime slices to confirm no single regime is trivially 100% or
   unsolvably 0% (compare against the Cramér-Rao + motor-slew physics ceiling).

```bash
# Offline dataset manifest & 2D forward-optics fixture checks
python3 -B data/fetch_and_verify.py --fixture-only --cache-dir /nonexistent
cargo run -p gr-sim-eval --bin gr-sim -- rgbd --fixture-only

# Fast 14-regime nominal + DR check on val (never holdout during design)
./af/scripts/bench.sh --smoke --camera ricoh_gr4 --split val --out-dir /tmp/world_gr4
```

## Worked Examples

- **Masked-PDAF compact (Ricoh GR IV, `ricoh_gr4`):** `18.3 mm f/2.8`,
  `3.76 µm`, `62.53%` PDAF. A `0.10 m → ∞` macro jump spans `4,099.0 µm`
  (`~560` steps); at `ω = 0.14 rad/s` over `5 ms`, raw shift is `3.41 px`
  (reduced by IBIS). `off_center_roi` at `0.55` area fraction stays inside GR
  IV PDAF (`0.6253`) but falls outside `ricoh_gr3` (`0.2635`), exercising
  CDAF fallback. DR varies backlash over `6–14` steps and offset `±10.98 µm`.
- **Dual-Pixel + VCM mirrorless (`ref_ff_dualpixel`):** `50 mm f/1.4`,
  `6.00 µm`, `90%` coverage. A `0.40 m → ∞` jump spans `7,142.9 µm`
  (`~1,429` steps); raw `0.14 rad/s × 5 ms` shift is `5.83 px`. Because `f^2`
  is `7.47×` larger than `18.3 mm`, `approaching_walker` at `1.2 m` requires
  aggressive velocity-lead prediction, and `foreground_busy_background` creates
  huge translucent foreground discs needing `max_psf_radius_px >= 28`.
- **CDAF-only compact (`ref_compact_cdaf`):** `23 mm f/2.0`, `3.91 µm`, no
  IBIS, no PDAF. `0.15 m → ∞` spans `4,165.4 µm` (`~490` steps); raw
  `0.14 rad/s × 5 ms` shift is `4.12 px` (uncompensated). `horizontal_blinds`
  is **not** a blind spot for 2D vertical-gradient CDAF, whereas
  `night_street_speculars` (bokeh-rim false peaks) and `low_contrast_skin_concrete`
  dominate error.

## Verification Checklist

- [ ] Depth layers are quantized in `z_ext_um` and composited front-to-back with premultiplied alpha.
- [ ] PSF convolution runs in linear light before noise and hard ADC clipping.
- [ ] All 14 regimes (including low-light, specular, repetitive, occlusion, backlit, low-contrast, macro, fast-moving) are represented.
- [ ] DR uses an isolated seed stream and zero DR fields leak into `obs`.
- [ ] `train` / `val` / `holdout` splits are disjoint, grouped, and hash-locked.

## Anti-Patterns

- **Single-plane or post-hoc depth-weighted Gaussian blur:** Eliminates occlusion halos and bimodal background-grab physics.
- **Quantizing depth layers uniformly in meters:** Wastes layers near infinity and collapses macro/portrait focus planes.
- **Evaluating blur at `t_finish` instead of `t_finish + shutter_lag`:** Hides motion-tracking lag on fast-moving subjects.
- **Tuning solely on `nominal` plants:** Overfits to exact `gain = 1.0` and `cal_offset = 0`, collapsing under `±12%` / `±1.5`-step DR.
- **Tiny `holdout` splits (e.g. 10%):** Cannot statistically distinguish `0.5%` from `1.5%` catastrophic false-lock rate.
