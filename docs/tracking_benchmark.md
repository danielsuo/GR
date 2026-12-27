# Autofocus Tracking & Tap-Anywhere Hillclimbing Benchmark (`gr-sim tracking-bench`)

`gr-sim tracking-bench` (`gr_sim_eval::tracking_bench`) is the deterministic,
zero-leakage hillclimbing benchmark for evaluating and iterating on the
`#![no_std]` subject tracker (`gr_af_vision`) and cooperative focus, servo,
snap, and power-governance loop (`gr_af_core`) across all 11 camera profiles
and 12 multi-event scenarios.

## Quick Start

```bash
# Fast inner-loop sweep (< 5 s release: 4 representative cameras x 12 scenarios)
cargo run --locked --release -p gr-sim-eval --bin gr-sim -- \
  tracking-bench --split train --quick

# Save canonical 11-camera x 12-scenario train baseline (~12 s release)
cargo run --locked --release -p gr-sim-eval --bin gr-sim -- \
  tracking-bench --split train --save-json /tmp/af_train_base.json

# Run with real SHA-256-verified RGB-D scene cache and factorized ablations
cargo run --locked --release -p gr-sim-eval --bin gr-sim -- \
  tracking-bench --split train --data-dir data --include-modular \
  --save-json /tmp/af_train_rgbd.json --out-md /tmp/af_train_rgbd.md

# Gate a candidate firmware or weight change (exit 0 = KEEP, exit 2 = DISCARD)
cargo run --locked --release -p gr-sim-eval --bin gr-sim -- \
  tracking-bench --split train --compare /tmp/af_train_base.json

# Run on clean-room verified physical plants (and optional Fujifilm AF-C Custom Set 1..=5)
cargo run --locked --release -p gr-sim-eval --bin gr-sim -- \
  tracking-bench --split train --offline --verified-profiles --fuji-afc-set 1 \
  --save-json /tmp/af_train_verified.json

# Evaluate optional signed-s8 GRMK v1 Stage-2 mask + re-ID weights (save baseline, then gate candidate)
cargo run --locked --release -p gr-sim-eval --bin gr-sim -- \
  tracking-bench --split train --grmk-nano path/to/base_nano.grmk \
  --save-json /tmp/af_train_grmk_base.json
cargo run --locked --release -p gr-sim-eval --bin gr-sim -- \
  tracking-bench --split train --grmk-nano path/to/cand_nano.grmk \
  --compare /tmp/af_train_grmk_base.json --compare-arm whole_system_grmk_nano
```

### Split Discipline

- `--split train` (default): used for all day-to-day firmware/model hillclimbing and bottleneck analysis (`holdout_files_touched == 0`).
- `--split val`: disjoint physical-scene validation partition for infrequent checkpoint checks (`holdout_files_touched == 0`).
- `--split holdout`: sealed final audit partition. Fails closed with `TrackingBenchError::HoldoutSealed` unless `--unlock-holdout` is explicitly passed; never invoke during hillclimbing.

## Cameras (11 Profiles, 60–240 Hz)

`--camera all` evaluates all 11 built-in profiles (`ricoh_gr4`, `ricoh_gr3`,
`ricoh_gr3x`, `fuji_x100vi`, `fuji_xt30iii`, `fuji_xt30iii_xc15_45`,
`ref_ff_dualpixel`, `ref_compact_cdaf`, `panasonic_gm1_12_32`,
`panasonic_gm1_12_32_tele`, and `panasonic_gm5_12_32`), spanning 60 Hz hybrid
PDAF, 120 Hz wide-coverage/Dual-Pixel PDAF, 60 Hz contrast-only, and 240 Hz
contrast-only bodies with profile-exact lens backlash, slew ramps, cold derate,
phase coverage geometry, minimum focus distance, aperture floors, and CIPA
battery budgets. `--camera` also accepts `quick`, any comma-separated ID from
the 12-entry `gr_af_core::profiles::ALL_CAMERA_PROFILES` registry (`--camera all`
matches the 11-camera `LAB_CAMERA_PROFILES` roster; the 12th lab-alias profile
`panasonic_gm5_12_32_tele` remains selectable via `--camera`), or a `.toml`
profile path. Single-camera runs derive identical per-trial seeds as full-roster
runs so `--camera ricoh_gr4` matches the `ricoh_gr4` slice of `--camera all`
bit-for-bit. Passing `--verified-profiles` resolves every built-in preset via
`gr_af_core::profiles::verified::verified_profile_by_id` (e.g. Ricoh GR III /
IIIx / IV `1,500` / `2,000` / `2,500` pps & `5`-pulse backlash, Panasonic
H-FS12032 `28,800` pps & `1.261` / `1.408` µm/step, and Fujifilm X100VI
`16.88 mm/s` vs X-T30 III `43.4` / `35.5 mm/s`) while leaving custom `.toml`
profiles untouched; `--fuji-afc-set 1..=5` (default `1`) selects the factory
Fujifilm AF-C Custom Setting for `stock_repro` on X-Processor 5 bodies.

## Scenario Suites (12 Scenarios)

### Dynamic Tracking Suite (360–600 frames at native 60–240 Hz, AF-C)

Normalized trajectory progress `tau = frame_idx / (frame_count - 1)` spans
`360` frames (`6.0 s`) at `60 Hz`, `480` frames (`4.0 s`) at `120 Hz`, and `600`
frames (`2.5 s`) at `240 Hz` (keeping total ticks bounded while intentionally
stressing `240 Hz` GM1/GM5 contrast-only pursuit at higher physical radial speed,
e.g. `~10.7 m/s` on `erratic_sprint_and_stop`'s terminal burst vs `~4.47 m/s` at
`60 Hz`).

1. `erratic_sprint_and_stop`: lateral zig-zag paired with `4.2 m <-> 0.95 m` approach/recede bursts and abrupt stationary stops (scores `stop_overshoot_um_p95`).
2. `pillar_and_crowd_crossover`: solid foreground pillar occlusion plus an opposite-direction second person crossing both in front of and behind the tracked person at distinct depths, evaluated evenly across `auto`, `tap_person_1`, and `tap_person_2`.
3. `walk_behind_fence`: continuous 3D subject walk behind thin foreground mesh/branches (periodic stripe distraction and foreground-bar rejection).
4. `dim_cafe_walk`: low-light `EV -0.5..+1.5` 3D walk with handheld IMU tremor and warm specular background bokeh discs.
5. `approaching_weave_and_pole`: continuous 3D approach with lateral weave and brief opaque pole occlusion.
6. `whip_pan_and_corner_reframe`: smooth camera pan moving the subject out of central phase-detect coverage into a phase-blind outer corner, followed by a fast whip-pan and re-acquisition.

### Arbitrary Tap-Anywhere Suite (AF-S, AF-C, and Full-Press Snap)

7. `tap_distant_bg`: background landmark (`5.8–10.5 m`; default `7.2 ± 0.56 m` under per-trial jitter) adjacent to a closer peripheral edge.
8. `tap_midground`: mid-distance non-semantic object (`2.05–3.45 m`; default `2.55 ± 0.20 m`) under small handheld drift.
9. `tap_near_fg`: close foreground subject near minimum focus distance (`max(0.52 m, MFD_safe)..0.94 m`; default `max(0.72 ± 0.06 m, MFD_safe)`).
10. `tap_flat_low_contrast`: uniform wall, smooth sky, 1D horizontal edge, and periodic stripes (scores `tap_drift_px_p95`, `flat_false_lock_pct`, `flat_honest_refusal_pct`, and visible hunt).
11. `tap_narrow_fence_gap`: background target tapped through a narrow gap between closer foreground wires/bars.
12. `tap_moving_subject_with_distractor`: user-tapped moving person crossed by a closer distractor.

## Ground-Truth Metrics, Invariants & Gate

Causal controllers implement `TrackingController` and receive only strictly
causal `CausalVisionObs` and `CausalTrackingObs` (zero ground-truth fields).
An explicit diagnostic `oracle_ceiling` arm (`is_oracle == true`) executes
under the exact same lens backlash, ramp/slew, and axial-shift kinematics to
quantify remaining headroom.

Every episode is scored by the identical arm-agnostic `score_episode_trace`
and checked fail-closed for coherence:

- **Split latency:** `id_ms_p50/p95` (sensor delivery + vision compute to first valid spatial ID; `unidentified_pct` tracked separately) and `settle_ms_p50/p95` (true physical lens + backlash + axial shift arrival inside depth of field; strict `0 < id_ms <= settle_ms` on every episode; note raw subset-conditioned `id_ms_p95` can exceed raw `settle_ms_p95` when late-identified runs never settle within the episode and instead enter `unsettled_pct`), paired with miss-imputed `imputed_id_ms_p50`, `imputed_settle_ms_p50`, and `imputed_settle_ms_p95` (strict `0 < imputed_id_ms_p50 <= imputed_settle_ms_p50 <= imputed_settle_ms_p95`).
- **3D retention & exact `N * c` depth of field:** `held_pct`, decomposed into `visible_held_pct` and `occluded_held_pct` using exact z-buffered `visible_frac(t)` (occluded when `< 0.35`, behind either a solid pillar/pole or a closer crossing person), and `sharp_pct` (`held && |z_actual - z_gt| <= std_half_dof_um`, where `std_half_dof_um = LensSpec::half_dof_um(N, coc_standard_um) = N * coc_standard_um` and `crit_half_dof_um = LensSpec::critical_half_dof_um(N) = N * coc_limit_um`; strict `0 <= sharp_pct <= held_pct <= 100`).
- **Drops, swaps & re-lock:** `drops_per_100`, `swaps_per_100` (wrong-person and foreground-obstacle hijacks), `re_id_ms_p50 <= re_settle_ms_p50 == relock_ms_p50` (plus `relock_ms_p95` and miss-imputed `imputed_relock_ms_p50`, measured from `t_loss` when visible or `t_reemerge` when lost behind an opaque occluder), and `unresolved_loss_rate` (`drops == relock_count + unresolved_losses`; `drops == 0 && swaps == 0 => relock_count == 0`).
- **Accuracy, stability, power & unmasked safety:** `rms_depth_err_cm` (using the exact algebraic inverse of `LensSpec::extension_um`), `stop_overshoot_um_p95`, `tap_drift_px_p95` (on `640x480` reference; note `160.0 px` equals `scorer.rs`'s `0.25 * 640 px` lost-ROI floor on `!has_active_roi` frames), `flat_false_lock_pct` (detecting periodic/flat traps purely from causal phase PKR and contrast peak width — zero ground-truth flags on `CausalTrackingObs`), `energy_mj_per_sec`, `shots_per_charge`, `max_preview_duty_pct` (`<= 2.5%` rolling 1.0 s window), `max_thermal_duty_pct` (`<= 85%` undiscounted rolling 2.0 s winding window), and `safety_violations` (auditing raw unmasked `AfCommand` bounds, temperature-derated slew, preview duty, and sustained thermal duty; `0` on `whole_system` offline — with `31` thermal frames on `panasonic_gm1_12_32` under `real_rgbd_cache`, which `--compare` intentionally gates as `DISCARD` until cleared — and `0` on `oracle_ceiling`, while `stock_baseline`'s un-gated CDAF wobble hunt honestly trips the 2.0 s thermal cap).
- **Monotone composite & strict `--compare` gate:** `CompositeWeights::CANONICAL` weights `sharp_pct` (0.24), `held_pct` (0.18), miss-imputed `imputed_settle_ms_p50` (0.12, cap 400 ms, scaled by `1 - unsettled_pct/100`), `imputed_settle_ms_p95` (0.08, cap 700 ms, scaled by `1 - unsettled_pct/100`), `imputed_id_ms_p50` (0.07, cap 150 ms, scaled by `1 - unidentified_pct/100`), `imputed_relock_ms_p50` (0.10, cap 400 ms, scaled by `0.95 * (1 - unidentified_pct/100) * (1 - unresolved_loss_rate/100)`; when `total_drops == 0 && total_swaps == 0`, equals `100 - unidentified_pct` so a never-acquiring controller gets `0` and `0` drops strictly beats `>= 1` drop at every ID rate), `swaps_per_100` (0.09, cap 100), `tap_drift_px_p95` (0.06, cap 40 px), and `flat_false_lock_pct` (0.06) — summing to `1.00`, so aborting a slow run or never re-locking after a drop can never inflate any latency utility. `--compare <baseline.json>` fails closed (`DISCARD`, exit `2`) on any suite/config/provenance mismatch (`split`, `scene_source`, `seed`, `trials_per_scenario`, `domain_randomization`, `ambient_temp_c`, `axial_shift`, `verified_profiles`, `fuji_afc_set`, `split_lock_sha256`, `scene_ids_sha256`, `composite_weights`, camera/scenario sets, or missing slice rows) and outputs `KEEP` (exit `0`) only when composite improves by at least `--min-composite-gain` (default `+0.15`) and all 14 safety, holdout, duty, thermal, battery, swap, drift, flat-lock, per-camera (`>= -1.50` pts), and per-scenario (`>= -1.50` pts, `>= -3.0` pp sharp) guardrails pass. It also emits a non-blocking diagnostic `beats_faithful_stock` check and per-camera/per-scenario `vsRepro` deltas against `stock_repro` (keeping schema `1.0.0` backward-compatible via `#[serde(default)]` on the new fields).

## Canonical `--split train` Baseline (`seed = 20261227`, `holdout_files_touched = 0`)

| Source | Arm | Composite | Sharp % | Held % | Occ Held % | ID p50 (ms) | Settle p50/p95 (ms) | Relock p50 (ms) | Swaps/100 | Flat FL % | Shots | Max Therm % | Viol |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `manifest_offline` | `stock_baseline` | 34.16 | 23.4 | 32.3 | 4.9 | 10.2 | 56.5 / 1093.6 | 66.7 | 14.5 | 34.1 | 290.4 | 100.0 | 3640 |
| `manifest_offline` | `stock_repro` | 40.87 | 33.6 | 67.1 | 17.7 | 18.2 | 115.3 / 2275.3 | 81.8 | 47.1 | 31.8 | 289.8 | 99.3 | 2324 |
| `manifest_offline` | `modular_tracker_only` | 53.05 | 55.4 | 72.9 | 19.4 | 18.3 | 64.5 / 1148.9 | 100.9 | 48.6 | 33.3 | 290.6 | 31.4 | 0 |
| `manifest_offline` | `modular_servo_only` | 34.40 | 18.2 | 31.0 | 19.5 | 10.4 | 56.0 / 1076.6 | 1964.9 | 13.6 | 2.3 | 290.6 | 95.3 | 124 |
| `manifest_offline` | `whole_system` | **59.90** | **58.7** | **71.3** | **19.5** | **18.2** | **57.1 / 741.0** | **69.0** | **10.4** | **2.3** | **290.5** | **80.7** | **0** |
| `manifest_offline` | `oracle_ceiling` | 96.84 | 99.3 | 100.0 | 100.0 | 10.2 | 34.7 / 128.3 | - | 0.0 | 0.0 | 290.8 | 31.3 | 0 |
| `manifest_offline` (`--verified-profiles`) | `stock_baseline` | 34.73 | 25.5 | 31.6 | 4.8 | 10.2 | 28.3 / 1141.8 | 50.1 | 16.7 | 37.1 | 290.5 | 78.6 | 0 |
| `manifest_offline` (`--verified-profiles`) | `stock_repro` | 43.57 | 39.3 | 66.9 | 16.8 | 18.2 | 48.2 / 2192.1 | 52.6 | 86.2 | 34.8 | 289.8 | 90.1 | 8403 |
| `manifest_offline` (`--verified-profiles`) | `whole_system` | **61.13** | **61.0** | **71.4** | **19.5** | **18.2** | **32.8 / 676.8** | **67.8** | **11.9** | **0.8** | **290.6** | **28.0** | **0** |
| `manifest_offline` (`--verified-profiles`) | `oracle_ceiling` | 98.19 | 99.9 | 100.0 | 100.0 | 10.2 | 23.5 / 53.3 | - | 0.0 | 0.0 | 290.8 | 4.4 | 0 |
| `real_rgbd_cache` | `stock_baseline` | 26.17 | 19.1 | 29.1 | 5.2 | 18.1 | 78.4 / 4101.5 | 119.5 | 18.5 | 34.1 | 290.4 | 100.0 | 3539 |
| `real_rgbd_cache` | `stock_repro` | 29.91 | 16.6 | 37.6 | 6.8 | 18.6 | 96.8 / 2722.0 | 83.5 | 29.3 | 31.8 | 289.7 | 98.8 | 2313 |
| `real_rgbd_cache` | `modular_tracker_only` | 35.18 | 30.6 | 40.9 | 13.8 | 19.1 | 62.3 / 1786.0 | 151.2 | 26.8 | 33.3 | 290.6 | 32.8 | 0 |
| `real_rgbd_cache` | `modular_servo_only` | 34.76 | 18.5 | 31.0 | 19.2 | 10.4 | 55.4 / 1027.0 | 1886.1 | 13.6 | 2.3 | 290.6 | 98.2 | 174 |
| `real_rgbd_cache` | `whole_system` | **39.96** | **33.0** | **40.6** | **13.5** | **19.1** | **57.5 / 1103.0** | **150.3** | **9.9** | **2.3** | **290.5** | **91.0** | **31** |
| `real_rgbd_cache` | `oracle_ceiling` | 96.84 | 99.3 | 100.0 | 100.0 | 10.2 | 34.7 / 128.3 | - | 0.0 | 0.0 | 290.8 | 31.3 | 0 |
| `real_rgbd_cache` (`--verified-profiles`) | `stock_baseline` | 25.94 | 21.0 | 28.2 | 4.1 | 14.4 | 37.7 / 4502.6 | 109.1 | 21.8 | 37.1 | 290.5 | 78.6 | 0 |
| `real_rgbd_cache` (`--verified-profiles`) | `stock_repro` | 29.76 | 20.0 | 37.6 | 6.9 | 18.6 | 50.6 / 2476.8 | 60.8 | 54.2 | 34.8 | 289.7 | 90.1 | 15106 |
| `real_rgbd_cache` (`--verified-profiles`) | `whole_system` | **41.72** | **34.2** | **40.8** | **14.0** | **19.0** | **34.9 / 1030.9** | **134.4** | **10.5** | **0.8** | **290.6** | **25.7** | **0** |
| `real_rgbd_cache` (`--verified-profiles`) | `oracle_ceiling` | 98.19 | 99.9 | 100.0 | 100.0 | 10.2 | 23.5 / 53.3 | - | 0.0 | 0.0 | 290.8 | 4.4 | 0 |

### Faithful Per-Camera Stock AF (`stock_repro`, `gr_af_core::stock_repro::StockCameraAf`)

`stock_repro` runs every camera's clean-room `#![no_std]` `StockCameraAf` with strictly causal, capability-gated observations (zero obstacle-mask weighting, zero axial IBIS focus, zero PDAF on contrast-only bodies, zero eye boxes when `!has_eye_af`, zero body/DNN detections when `!has_subject_dnn`, causal `64×48` `box_average_luma` grid for Ricoh's frozen `8×8` SSD tracker, causal `8×8` YCbCr `patch_track` for inanimate AF-C taps on non-Ricoh bodies, independent-RNG mid-band Lorentzian `unmasked_fv_mid` for 3-band CDAF, `exposure_mid_delay_ms: None` matching `runner.rs`'s instantaneous readout at `plant.z_actual_um()`, causal phase-cell waveform contrast, EV-derived ISO/exposure, and Ricoh `200/400 Hz` fly-by CAF sub-stepping capped at `max_contrast_rate_hz`). Raw `AfCommand`s are forwarded unmasked to `TrackingPlant` (preset `FullPressSnap` reports `AfStatus::SnapFallback` to match all other arms' no-green-beep convention). All `stock_repro` violations above — and at `-5 °C` (`2081` standard, `9123` verified) — are strictly sustained 2.0 s thermal duty (`slew = 0`, `duty = 0`, `0` OOB pulses, `0` NaN); counts include Ricoh `200/400 Hz` sub-ticks (incremented once per `advance_physics(sub_dt_ms)` call, while `max_thermal_duty_pct` stays exact over the 2,000 ms sliding window).

| Camera | Provenance | Off Std (`R / W / O`) | Off Ver (`R / W / O`) | RGB-D Std (`R / W / O`) | RGB-D Ver (`R / W / O`) | Off Ver Settle p50 (`R / W`, ms) |
|---|---|---:|---:|---:|---:|---:|
| `ricoh_gr4` | `firmware_verified` | 34.40 / 61.65 / 97.65 | 36.62 / 62.04 / 97.79 | 24.49 / 44.65 / 97.65 | 24.64 / 45.13 / 97.79 | 232.7 / 38.5 |
| `ricoh_gr3` | `firmware_verified` | 29.32 / 62.02 / 97.32 | 38.54 / 61.99 / 97.57 | 25.07 / 43.47 / 97.32 | 27.00 / 46.22 / 97.57 | 185.5 / 44.0 |
| `ricoh_gr3x` | `firmware_verified` | 30.71 / 56.90 / 96.66 | 32.43 / 60.58 / 97.33 | 24.32 / 40.70 / 96.66 | 25.13 / 43.25 / 97.33 | 252.3 / 48.2 |
| `fuji_x100vi` | `firmware_plus_spec` | 31.43 / 59.79 / 98.01 | 50.91 / 64.11 / 98.10 | 25.42 / 38.96 / 98.01 | 36.79 / 40.64 / 98.10 | 32.2 / 33.4 |
| `fuji_xt30iii` | `firmware_plus_spec` | 53.77 / 60.75 / 98.55 | 55.10 / 61.15 / 98.73 | 38.41 / 43.59 / 98.55 | 38.94 / 42.63 / 98.73 | 19.8 / 21.7 |
| `fuji_xt30iii_xc15_45` | `firmware_plus_spec` | 52.85 / 63.80 / 98.61 | 54.56 / 65.19 / 98.83 | 39.89 / 49.62 / 98.61 | 40.49 / 49.07 / 98.83 | 17.9 / 18.7 |
| `ref_ff_dualpixel` | `reference_literature` | 39.47 / 61.27 / 98.02 | 39.47 / 61.27 / 98.02 | 28.48 / 40.32 / 98.02 | 28.48 / 40.32 / 98.02 | 28.2 / 32.2 |
| `ref_compact_cdaf` | `reference_literature` | 32.42 / 58.10 / 97.10 | 32.42 / 58.10 / 97.10 | 24.38 / 34.43 / 97.10 | 24.38 / 34.43 / 97.10 | 942.3 / 91.7 |
| `panasonic_gm1_12_32` | `firmware_verified` | 54.60 / 59.17 / 96.55 | 53.72 / 60.18 / 99.16 | 34.61 / 39.07 / 96.55 | 33.30 / 42.38 / 99.16 | 12.6 / 18.3 |
| `panasonic_gm1_12_32_tele` | `firmware_verified` | 42.74 / 53.71 / 92.09 | 42.17 / 57.67 / 98.79 | 24.69 / 31.42 / 92.09 | 27.31 / 39.02 / 98.79 | 137.7 / 36.0 |
| `panasonic_gm5_12_32` | `firmware_verified` | 55.69 / 57.49 / 96.63 | 52.14 / 59.72 / 99.16 | 35.62 / 39.38 / 96.63 | 32.63 / 41.61 / 99.16 | 13.3 / 18.3 |

While `whole_system` leads `stock_repro` on `11/11` camera aggregates, faithful stock already strictly beats `whole_system` on `20/132` (offline std), `22/132` (offline verified), `28/132` (RGB-D std, plus `1` exact tie on `fuji_xt30iii_xc15_45` / `tap_distant_bg`), and `31/132` (RGB-D verified, plus `1` exact tie on `fuji_xt30iii_xc15_45` / `tap_distant_bg`) `(camera, scenario)` cells — including aggregate `walk_behind_fence` in all four runs (`22.99` vs `20.38`, `27.37` vs `21.50`, `12.84` vs `10.55`, `15.64` vs `10.79`), Panasonic GM1/GM5 240 Hz dynamic tracking (`whip_pan_and_corner_reframe`, `erratic_sprint_and_stop`, `pillar_and_crowd_crossover`), Fujifilm X-T30 III / X100VI settle speed (`17.9–32.2 ms`), and real-RGB-D `tap_*` specificity (e.g. `ricoh_gr4` `tap_midground` `81.68` vs `40.23` verified). Note that `ref_ff_dualpixel` holds `76.1%` offline with `28.2 ms` settle p50, while its `11.2%` AF-C sharpness reflects `RefDualPixelStockAf` (`af/core/src/stock_repro/reference.rs`) not resetting `v_hat`/`a_hat` after its `600 ms` innovation hold following 50 mm f/1.4 disparity saturation; and on standard `fuji_x100vi`, the legacy `18`-step (`238 µm`) backlash triggers `350 ms` innovation holds (`8.3%` sharp, `386.9 ms`) that disappear under `--verified-profiles` (`4` steps / `8.0 µm`, `47.4%` sharp, `32.2 ms`).

### Top-5 Ranked `#![no_std]` Hillclimb Opportunities (`--split train`)

1. **`walk_behind_fence` (`+76.90` pts offline / `+86.72` pts real RGB-D headroom; `20.38` / `10.55` vs `97.27` oracle):** foreground slats fragment initial Stage-2 portrait proposals (`Sharp = 16.2%`, `Held = 30.4%` offline) and leak foreground-bar swaps; high leverage for slat-tolerant proposal pooling, `GRMK` obstacle-ignore training, and Stage-3 bimodal foreground-bar rejection.
2. **`pillar_and_crowd_crossover` (`+57.19` pts offline / `+61.16` pts real RGB-D headroom; `40.26` / `36.29` vs `97.45` oracle):** `Occ Held = 13.9%` (`Sharp = 42.9%`, `Held = 47.6%`) with elevated cross-person swaps and unresolved post-occlusion losses; high leverage for velocity-propagated occlusion coasting plus appearance-embedding + depth-continuity association across crossing subjects.
3. **Real-photo `tap_*` specificity & `tap_moving_subject_with_distractor` (`+30.11` / `+56.41` pts headroom; `67.51` / `41.21` vs `97.62` oracle):** on real RGB-D background clutter, `select_tap` occasionally over-promotes static background texture taps (`tap_distant_bg`, `tap_midground`, `tap_near_fg`) into false `SemanticTap` snaps (`246.8 px` `tap_drift_px_p95`), and `tap_narrow_fence_gap` has `+30.07` / `+35.04` pts gap-aperture headroom; tighten semantic-tap center/appearance gating while preserving `LandmarkTap` and `SpotTap` rigidity.
4. **`dim_cafe_walk` & `whip_pan_and_corner_reframe` (`+25.75` / `+56.22` pts and `+16.11` / `+44.77` pts headroom):** low-light `EV -0.5..+1.5` noise and specular bokeh discs cause repeated low-EV drops (`Sharp = 52.2%`, `Held = 75.3%`), while outer phase-blind corners test `CrossZoneLink` and 2-frame DfD handoff outside PDAF coverage.
5. **`erratic_sprint_and_stop` & 240 Hz contrast-only servo thermal pacing (`+24.01` / `+57.30` pts headroom; `73.25` / `39.95` vs `97.26` oracle):** `Sharp = 57.6%` vs `99%+` oracle, and on `panasonic_gm1_12_32` (`59.17` offline, `0` viol; `39.07` real RGB-D, `31` thermal frames at `91.0%` 2.0 s duty) + `panasonic_gm1_12_32_tele` (`53.71` offline / `31.42` real RGB-D) smarter deceleration gating and thermal-budgeted 240 Hz CDAF re-bracketing directly lift sharpness while driving real-RGB-D thermal violations to `0`.
