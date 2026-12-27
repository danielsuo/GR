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
bit-for-bit.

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
- **Monotone composite & strict `--compare` gate:** `CompositeWeights::CANONICAL` weights `sharp_pct` (0.24), `held_pct` (0.18), miss-imputed `imputed_settle_ms_p50` (0.12, cap 400 ms, scaled by `1 - unsettled_pct/100`), `imputed_settle_ms_p95` (0.08, cap 700 ms, scaled by `1 - unsettled_pct/100`), `imputed_id_ms_p50` (0.07, cap 150 ms, scaled by `1 - unidentified_pct/100`), `imputed_relock_ms_p50` (0.10, cap 400 ms, scaled by `0.95 * (1 - unidentified_pct/100) * (1 - unresolved_loss_rate/100)`; when `total_drops == 0 && total_swaps == 0`, equals `100 - unidentified_pct` so a never-acquiring controller gets `0` and `0` drops strictly beats `>= 1` drop at every ID rate), `swaps_per_100` (0.09, cap 100), `tap_drift_px_p95` (0.06, cap 40 px), and `flat_false_lock_pct` (0.06) — summing to `1.00`, so aborting a slow run or never re-locking after a drop can never inflate any latency utility. `--compare <baseline.json>` fails closed (`DISCARD`, exit `2`) on any suite/config/provenance mismatch (`split`, `scene_source`, `seed`, `trials_per_scenario`, `domain_randomization`, `ambient_temp_c`, `axial_shift`, `split_lock_sha256`, `scene_ids_sha256`, `composite_weights`, camera/scenario sets, or missing slice rows) and outputs `KEEP` (exit `0`) only when composite improves by at least `--min-composite-gain` (default `+0.15`) and all 14 safety, holdout, duty, thermal, battery, swap, drift, flat-lock, per-camera (`>= -1.50` pts), and per-scenario (`>= -1.50` pts, `>= -3.0` pp sharp) guardrails pass.

## Canonical `--split train` Baseline (`seed = 20261227`, `holdout_files_touched = 0`)

| Source | Arm | Composite | Sharp % | Held % | Occ Held % | ID p50 (ms) | Settle p50/p95 (ms) | Relock p50 (ms) | Swaps/100 | Flat FL % | Shots | Max Therm % | Viol |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `manifest_offline` | `stock_baseline` | 34.16 | 23.4 | 32.3 | 4.9 | 10.2 | 56.5 / 1093.6 | 66.7 | 14.5 | 34.1 | 290.4 | 100.0 | 3640 |
| `manifest_offline` | `modular_tracker_only` | 53.05 | 55.4 | 72.9 | 19.4 | 18.3 | 64.5 / 1148.9 | 100.9 | 48.6 | 33.3 | 290.6 | 31.4 | 0 |
| `manifest_offline` | `modular_servo_only` | 34.40 | 18.2 | 31.0 | 19.5 | 10.4 | 56.0 / 1076.6 | 1964.9 | 13.6 | 2.3 | 290.6 | 95.3 | 124 |
| `manifest_offline` | `whole_system` | **59.90** | **58.7** | **71.3** | **19.5** | **18.2** | **57.1 / 741.0** | **69.0** | **10.4** | **2.3** | **290.5** | **80.7** | **0** |
| `manifest_offline` | `oracle_ceiling` | 96.84 | 99.3 | 100.0 | 100.0 | 10.2 | 34.7 / 128.3 | - | 0.0 | 0.0 | 290.8 | 31.3 | 0 |
| `real_rgbd_cache` | `stock_baseline` | 26.17 | 19.1 | 29.1 | 5.2 | 18.1 | 78.4 / 4101.5 | 119.5 | 18.5 | 34.1 | 290.4 | 100.0 | 3539 |
| `real_rgbd_cache` | `modular_tracker_only` | 35.18 | 30.6 | 40.9 | 13.8 | 19.1 | 62.3 / 1786.0 | 151.2 | 26.8 | 33.3 | 290.6 | 32.8 | 0 |
| `real_rgbd_cache` | `modular_servo_only` | 34.76 | 18.5 | 31.0 | 19.2 | 10.4 | 55.4 / 1027.0 | 1886.1 | 13.6 | 2.3 | 290.6 | 98.2 | 174 |
| `real_rgbd_cache` | `whole_system` | **39.96** | **33.0** | **40.6** | **13.5** | **19.1** | **57.5 / 1103.0** | **150.3** | **9.9** | **2.3** | **290.5** | **91.0** | **31** |
| `real_rgbd_cache` | `oracle_ceiling` | 96.84 | 99.3 | 100.0 | 100.0 | 10.2 | 34.7 / 128.3 | - | 0.0 | 0.0 | 290.8 | 31.3 | 0 |

### Top-5 Ranked `#![no_std]` Hillclimb Opportunities (`--split train`)

1. **`walk_behind_fence` (`+76.90` pts offline / `+86.72` pts real RGB-D headroom; `20.38` / `10.55` vs `97.27` oracle):** foreground slats fragment initial Stage-2 portrait proposals (`Sharp = 16.2%`, `Held = 30.4%` offline) and leak foreground-bar swaps; high leverage for slat-tolerant proposal pooling, `GRMK` obstacle-ignore training, and Stage-3 bimodal foreground-bar rejection.
2. **`pillar_and_crowd_crossover` (`+57.19` pts offline / `+61.16` pts real RGB-D headroom; `40.26` / `36.29` vs `97.45` oracle):** `Occ Held = 13.9%` (`Sharp = 42.9%`, `Held = 47.6%`) with elevated cross-person swaps and unresolved post-occlusion losses; high leverage for velocity-propagated occlusion coasting plus appearance-embedding + depth-continuity association across crossing subjects.
3. **Real-photo `tap_*` specificity & `tap_moving_subject_with_distractor` (`+30.11` / `+56.41` pts headroom; `67.51` / `41.21` vs `97.62` oracle):** on real RGB-D background clutter, `select_tap` occasionally over-promotes static background texture taps (`tap_distant_bg`, `tap_midground`, `tap_near_fg`) into false `SemanticTap` snaps (`246.8 px` `tap_drift_px_p95`), and `tap_narrow_fence_gap` has `+30.07` / `+35.04` pts gap-aperture headroom; tighten semantic-tap center/appearance gating while preserving `LandmarkTap` and `SpotTap` rigidity.
4. **`dim_cafe_walk` & `whip_pan_and_corner_reframe` (`+25.75` / `+56.22` pts and `+16.11` / `+44.77` pts headroom):** low-light `EV -0.5..+1.5` noise and specular bokeh discs cause repeated low-EV drops (`Sharp = 52.2%`, `Held = 75.3%`), while outer phase-blind corners test `CrossZoneLink` and 2-frame DfD handoff outside PDAF coverage.
5. **`erratic_sprint_and_stop` & 240 Hz contrast-only servo thermal pacing (`+24.01` / `+57.30` pts headroom; `73.25` / `39.95` vs `97.26` oracle):** `Sharp = 57.6%` vs `99%+` oracle, and on `panasonic_gm1_12_32` (`59.17` offline, `0` viol; `39.07` real RGB-D, `31` thermal frames at `91.0%` 2.0 s duty) + `panasonic_gm1_12_32_tele` (`53.71` offline / `31.42` real RGB-D) smarter deceleration gating and thermal-budgeted 240 Hz CDAF re-bracketing directly lift sharpness while driving real-RGB-D thermal violations to `0`.
