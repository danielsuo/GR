---
name: model-lens-and-camera
description: Derive, compose, and validate a camera-agnostic CameraProfile covering optics, CFA, sensor noise, phase-detect physics, actuator kinematics, body-vs-lens separation, zoom variable aperture, stabilization, latency, energy, and per-body sys-ID. Use when onboarding a new camera body or lens or calibrating a plant model. Don't use for scene generation (use build-world) or firmware patching under fw/.
---

# Model a Lens and Camera (`CameraProfile`)

Represent every camera as a pure, unit-explicit (`_mm`, `_um`, `_hz`, `_ev`,
`_mw`, `_us`) `CameraProfile` separated into a **body** (`SensorSpec`,
`PhaseDetectSpec`, `ImuSpec`, `ComputeEnvelope`, `MountKind`) and a **lens**
(`LensSpec` owning `ActuatorSpec`, OIS, zoom range, and optional built-in ND).
Keep `af/` strictly free of firmware addresses, register offsets, and RTOS
symbols; firmware integration belongs under `fw/hooks/` and `fw/hil/`.

## Core Formulas & Invariants

### Optics: Thin/Thick Lens, CoC, PSF, Focus Shift & Breathing

- **Axial image-plane extension (from infinity):** `z_ext = f^2 / (s - f)`
  (for thick lenses, measure `s` from the front principal plane `H` and add
  inter-nodal offset `HH'` when converting to sensor-plane MFD).
- **Circle of confusion & half-DoF:** `CoC = |Δz'| / N_eff`, where
  `N_eff = N * (1 + m / P)` (`m` magnification, `P` pupil magnification;
  `N_eff ≈ N` outside macro). Half-DoF is `±N_eff * c`. Track both
  pixel-critical `c_crit ≈ 2 * p` (or `3 * p`) and standard format `c_std`
  (`19 µm` APS-C, `30 µm` full-frame).
- **Defocus PSF & MTF50:** Use a **circular pillbox** disc (radius
  `r = CoC / (2p)`), not a Gaussian, convolved with an in-focus lens + Airy
  diffraction kernel `σ_0 = hypot(σ_base, 0.42 * λ * N / p)` (`λ = 0.55 µm`).
  Pillbox OTF `2 J_1(π ν CoC) / (π ν CoC)` has real zeros (spurious resolution)
  and flat-top bokeh rings that Gaussians miss.
- **Focus shift & breathing:** Spherical aberration shifts peak focus when
  stopping down (`Δz_shift ≈ k_shift * log2(N_cap / N_af) * 2` stops); focus
  breathing scales effective FOV by `1 + β * (z_ext / z_max)` (typically larger
  on internal-focus and zoom lenses than telecentric designs).
- **Built-in ND filter:** Engaging an `n`-stop ND (e.g. 2-stop on Ricoh GR,
  4-stop on `fuji_x100vi`) sets `EV_eff = EV - n` (`16×` fewer photons at 4
  stops) unless the camera retracts the ND during AF.

### Body vs. Interchangeable Lens & Variable-Aperture Zooms

- **Separation:** `MountKind::Fixed` forbids lens swaps;
  `MountKind::Interchangeable` composes `CameraProfile.with_lens(lens)` with
  mount-name checking. The actuator and `has_ois` live inside `LensSpec`
  because swapping a lens changes step pitch, backlash, slew rate, and OIS.
- **Focus group:** `unit_focus` moves the entire optical cell (heavier, slower,
  higher lash, lower close-range aberration shift); `internal_focus` /
  `rear_focus` moves a tiny element (much faster, lower lash, more breathing).
- **Zoom scaling:** For `f ∈ [f_wide, f_tele]`, track `N_min(f)`, `MFD(f)`, and
  varifocal shift. At `f_tele`, `z_ext ∝ f^2`, `K_pd(f) ∝ N_min(f)`, and
  photon flux drops as `(N_wide / N_tele)^2` (`f/3.5 -> f/5.6` is `-1.36 EV`,
  `2.56×` fewer photons).

### Sensor CFA, Noise & Clipping

- **CFA patterns:** `bayer_2x2` (50% G, 2-px period), `xtrans_6x6` (20/36 =
  55.6% G, 6-px aperiodic tile with 2×2 G cores and green-site masked PDAF;
  never apply 2×2 RGGB packing or binning), `quad_bayer_4x4`, and `monochrome`
  (no CFA loss, `~2–3×` luminance sensitivity).
- **Noise variance (in `e-^2`):**
  `σ_tot^2 = n_pe + i_dark * t_exp + σ_read^2 + σ_row^2`. Calibrate `σ_read`
  from masked optical-black (pre-NR) pixels as well as active-area PTC (post-NR)
  so low-light SNR is not overstated. Model hard ADC clipping at `saturation_e`
  / `adc_clip` (clipped pixels carry zero phase gradient and bias centroids).

### Phase-Detect Physics

For symmetric left/right semicircular half-pupils, centroid separation is
`d = 8r / (3π) = (4 / (3π)) * (Δz' / N)`, giving:

`K_pd = (3π / 4) * N * p / b   [µm / px]` (sign flips across focus; `b` = pupil baseline factor).

| Kind | Fill / Density | Axes | Blind Spot & Tradeoff |
|---|---|---|---|
| `none` (CDAF) | `0%` | 2D (via LV) | No signed 1-shot phase; needs 2–3 frame DfD or contrast bracket |
| `masked_pixel_1d` | `~0.8–4%` | Horizontal | ~50% masked light loss, blind to horizontal-only lines, sparse in dark |
| `dual_pixel` | `100%` | Horizontal | Full-fill high SNR, dense sub-pixel phase; still weak on pure horizontal edges |
| `quad_pd` | `100%` | H + V (2×2) | Cross-type (handles horizontal blinds); higher readout/crosstalk cost |

### Actuator Kinematics, Stabilization, Latency & Energy

- **Trapezoidal slew:** With `d_ramp = v_max^2 / a`,
  `t_move = d / v_max + v_max / a` if `d >= d_ramp` else `2 * sqrt(d / a)`,
  plus `t_settle`. Apply `cold_temp_derate ∈ (0, 1]` at low temperature.
- **Actuator types:** `stepper` (open-loop leadscrew, notable backlash `3–28`
  steps, `0 mW` hold after coil release — use canonical-flank anti-backlash
  seat `via = target - (lash + margin)` when `lash > 1` step); `vcm` / `linear`
  (low lash `~0–0.5` step, fast, slight magnetic hysteresis, **non-zero hold
  power** — skip anti-backlash reversal because it wastes time and energy);
  `piezo` (high speed, zero hold power, temperature-sensitive step size).
- **IMU & stabilization:** Raw angular-rate shift is
  `Δx_px = (f_mm * 1000 / p_um) * ω * Δt`.
  - `none`: full `Δx_px` reaches the sensor; align strips digitally or flush
    multi-frame stacks above the pan threshold.
  - `ibis`: shifts the sensor (pitch/yaw/roll); subtract **residual** shift
    (gyro minus actuator motion), never raw gyro, or you double-compensate.
  - `lens_ois`: shifts an optical group (pitch/yaw only); adds mount-bus
    latency (`~1–2 ms`) and slight off-axis pupil/shading shift.
  - `ibis_plus_ois`: coordinated split; use fused residual telemetry.
- **Multi-rate latency & battery energy:** Bill `t_exp + t_readout + t_compute`
  snapped to sensor frame-sync (`VD`) boundaries (`ceil` slip when compute
  overruns a frame period). Energy per lock:
  `E_mJ = (P_drive * t_move_ms + P_hold * t_hold_ms + P_cpu * t_cpu_ms) / 1000`
  (`1 mWh = 3,600 mJ`). On-demand `150 mW × 5 ms = 0.75 mJ` vs continuous idle
  `150 mW × 30 s = 4,500 mJ` (`1.25 mWh`) — **idle compute dominates battery**.
- **Per-body sys-ID (`< 30` sweeps):** Run bidirectional through-focus MTF50
  brackets to fit `backlash = (peak_fwd - peak_rev)`, `K_pd` slope, zero-point
  offset, `focus_shift(N)`, and dark-frame `σ_read`/`σ_row` (see
  `af/skills/tether-and-calibrate/` for tethered HIL workflows).

## Workflow & Commands

1. Inspect built-in presets or add `af/profiles/<manufacturer>-<model>.toml` (loaded and
   validated strictly by [`af/scripts/af_common.py`](../../scripts/af_common.py)).
2. Mark any uncalibrated actuator specs with `actuator.is_estimated = true`.
3. Verify physical scaling (CoC, `K_pd`, zoom, lens swap, stabilization) via
   [`af/scripts/bench.py`](../../scripts/bench.py).

```bash
python3 -B af/scripts/af_common.py list-cameras --camera fuji_x100vi
./af/scripts/bench.sh --smoke --camera fuji_xt30iii --lens xc_15_45mm_ois \
  --focal-length-mm 45 --out-dir /tmp/bench_xt30_45
```

## Worked Examples

| Profile | Optics / CFA / Stab | `K_pd` (µm/px) | Half-DoF (`c_crit`) | Actuator & Example Slew |
|---|---|---:|---:|---|
| `ricoh_gr4` (masked-PDAF compact, Ricoh GR IV) | `18.3 mm f/2.8`, `3.76 µm` Bayer, IBIS, 2-stop ND | `24.81` | `21.0 µm` (`2.87` st) | Stepper `2,500 sps`, lash `10`; `0.7 m→∞` = `67.1` st (`36.8 ms`) |
| `fuji_x100vi` (X-Trans fixed compact) | `23 mm f/2.0`, `3.04 µm` X-Trans 6×6, IBIS, 4-stop ND | `14.33` | `12.2 µm` (`1.52` st) | Unit-focus stepper `1,800 sps`*, lash `16`* (tighter CoC `6.1 µm`) |
| `fuji_xt30iii` + `xf_23mm_f2` / `xc_15_45mm_ois` | `3.76 µm` X-Trans 6×6, X-mount, `none` / `lens_ois` | `17.72` / `31.01→49.61` | `15.0` / `26.25→42.0 µm` | IF stepper `6,000 sps`* (lash `3`*) / zoom `f/3.5→5.6` (`-1.36 EV`) |
| `ref_ff_dualpixel` (Dual-Pixel + VCM mirrorless) | `50 mm f/1.4`, `6.00 µm` Bayer, IBIS | `19.79` | `16.8 µm` (`3.36` st) | VCM `12,000 sps`, lash `0.5` (no anti-lash); `1.5 m→∞` = `344.8` st (`34.7 ms`) |
| `ref_compact_cdaf` (CDAF-only compact) | `23 mm f/2.0`, `3.91 µm` Bayer, `none` | `0` (none) | `15.6 µm` (`1.84` st) | Stepper `3,000 sps`, lash `12`; `1.0 m→∞` = `63.7` st (`31.2 ms`) |

*\*Uncalibrated physical estimates; replace with per-body sys-ID when tethered.*

## Verification Checklist

- [ ] `focal_length_mm > 0`, `min_f_number <= max_f_number`, `pos_min < pos_max`, non-negative noise/backlash.
- [ ] `phase_detect.kind == "none"` sets `strip_len = strip_rows = pair_density = coverage_frac = 0`.
- [ ] Narrower aperture monotonically increases `half_dof_um` and `K_pd` while lowering photon flux as `1/N^2`.
- [ ] Fixed mounts reject `with_lens`; zoom `at_focal_length` is idempotent and bounded by `focal_range_mm`.
- [ ] Zero firmware addresses, register offsets, or proprietary symbols in the profile.

## Anti-Patterns

- **Hardcoding one camera's constants in controllers:** Breaks `f/1.4` VCMs, `3.04 µm` sensors, and CDAF-only bodies.
- **Using Gaussian blur for defocus:** Misses flat-top bokeh discs, OTF zeros, and specular ring bias.
- **Running stepper anti-backlash on a VCM:** Adds wasted reversals, settle latency, and coil energy for `<= 1`-step lash.
- **Subtracting raw gyro when IBIS/OIS is active:** Double-counts compensated motion and smears stacked phase strips.
- **Using active-area post-NR read noise alone:** Hides true `EV -4` noise floor; always compare against optical-black.
