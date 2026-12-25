# GR Architecture & Evaluation Specification

Camera-agnostic autofocus research stack (`af/`) paired with device-free firmware inspection,
safety-fenced hook verification (`fw/`), and closed-loop simulation (`sim/`) for the Ricoh GR III
(`KB588`, v2.21), GR IIIx (`KB609`, v1.71), and GR IV (`KB636`, v1.21), plus reference and
cross-vendor camera profiles (Fujifilm X100VI, Fujifilm X-T30 III + XF 23 mm f/2 & XC 15–45 mm OIS,
full-frame 50 mm f/1.4 Dual-Pixel + VCM, and 23 mm f/2.0 compact CDAF-only).

## 1. Repository Layout & Dependency Boundaries

```text
af/core/         gr-af-core     #![no_std] (+ optional alloc/std/embedded-abi) CameraProfile, OperatingMode, AfController, baseline/hybrid/multi-rate/frontier controllers
af/vision/       gr-af-vision   #![no_std] (+ optional alloc/std/neon) SplitPupilNet, DefocusNet, SceneNet, SubjectHeadNet, FocusMoE, AFNN v1 container, scalar + Cortex-A7 NEON
af/profiles/                    Declarative CameraProfile TOML presets (1:1 parity with gr_af_core::profiles::*)
af/skills/                      Reusable autofocus research playbooks (data, optics/plant, model discovery, training, eval)
af/scripts/                     Camera-agnostic benchmark, training, and smoke-verification scripts
fw/              gr-fw          Read-only Ricoh GR container validator, 8-partition safety fence, clean-room CameraSpec
fw/hooks/        gr-fw-hooks    Freestanding Ricoh GR III/IIIx/IV A7RTOS code-cave hooks & linker scripts (bridges to gr-af-core embedded-abi)
cli/             gr-cli         Local firmware verifier, backup/SD stager, patch dry-run & `gr profiles` inspector
wasm/            gr-wasm        #![forbid(unsafe_code)] wasm-bindgen bridge over gr-fw & gr-af-core::profiles
sim/camera/      gr-sim-camera  Optics/MTF50, KP backlash plant, CameraProfile TOML loader, sensor noise, PDAF/CDAF, gyro
sim/world/       gr-sim-world   14-regime scenes, FocusBracketReplay/DngBracketSweep, JSONL trace, manifest loader
sim/eval/        gr-sim-eval    Locked 3-way scorer, Pareto evaluator, multi-camera profile benchmark, `gr-sim` CLI
sim/cpu/core3/   gr-core3-qemu  Linux ARMv7/NEON parity & HTTP Range/206 runner (qemu-arm -cpu cortex-a7)
sim/cpu/rtos/    gr-sim-cpu-rtos Unicorn ARM32 A7RTOS execution harness (GPL-isolated strictly to this crate)
data/                           Dataset manifest, calibration & split metadata; large assets in gitignored cache/
```

**Compile-time oracle & firmware isolation:** `af/core` depends only on `libm` and `serde` (zero
dependency on `fw/*` or `sim/*`); `af/vision` depends only on `gr-af-core` and `no_std`
`thiserror` (`thiserror/std` gated on `std`; zero dependency on `fw/*` or `sim/*`). `af/` contains zero firmware crates,
firmware virtual addresses, or firmware
partition/debug symbols — all firmware and RTOS hook specifics live strictly in `fw/` and
`fw/hooks/`. `CameraProfile` decomposes cleanly into `BodySpec` (`MountKind`, `ShutterKind`,
`Stabilization`, `SensorSpec` incl. `CfaPattern`, `PhaseDetectSpec::{None, MaskedPixel1D,
DualPixel, QuadPd}`, `ImuSpec`, `ComputeEnvelope`) and `LensSpec` (`FocusMechanism`, optional
variable-aperture zoom range, focus shift, breathing, CoC limits, built-in ND, in-lens OIS, and
`ActuatorSpec` with `Stepper | Vcm | Linear | Piezo`, backlash, hysteresis, and cold-temperature
velocity derate), composable via `CameraProfile::with_lens` and `with_zoom_mm`. Every
`af/profiles/*.toml` preset is locked field-for-field to `gr_af_core::profiles::*` by automated
parity tests, and `scripts/check_clean.py` enforces the full dependency and symbol boundary.

## 2. `AfObservation -> AfCommand` Contract

Every controller (Rust `no_std` or emulated ARM32 RTOS) implements `gr_af_core::AfController`:

- `reset(&mut self, ctx: &ControllerContext)` — static per-shot config (`CameraProfile`, nominal
  `um_per_pulse`, `aperture_f`, `snap_distance_m`, `macro_mode`, `shutter_lag_ms`, and optional
  `OperatingKnob` / `OperatingMode` speed-vs-quality setting).
- `observe_preview(&mut self, obs: &AfObservation)` — optional pre-half-press live-view frames
  (`timestamp_ms < 0`).
- `step(&mut self, obs: &AfObservation) -> AfCommand` — consumes one observable frame and returns:
  `MoveTo { target_pulse, max_pps, flyby }`, `MoveVia { via_pulse, target_pulse, max_pps }`
  (two-leg canonical-flank seating without an intermediate exposure), `Capture { frames }`
  (co-add `1..=8` frames), `Finish(AfStatus)`, or `MoveAndFinish { via_pulse, target_pulse, max_pps, status }`.

`AfObservation` exposes **only** camera-observable telemetry: `timestamp_ms`, open-loop
`commanded_pulse`, `motor_dir`, `roi_norm`, multi-zone 1D `PdafZoneSample`s (`in_pdaf_region`,
`phase_defocus_um`, `confidence`, `contrast_l/r`, `sigma_um`, `pkr`, `hv_ratio`,
`clipped_fraction`, `roi_weight`), dual-band `CdafSample` (`fv_hi`, `fv_lo`, `luma`,
`noise_floor_est`), `ev`, `iso`, `exposure_us`, `frame_dt_ms`, `coadded_frames`, `gyro_rad_s`,
and `aperture_f`. True optical plane, true backlash drift, subject/background depth, and regime
labels are excluded. `LeadscrewPlant` independently clamps every command to
`[soft_min_pulse, soft_max_pulse]` and `[1, max_slew_pps]`.

`AfStatus` distinguishes `Locked` (green box), `SnapFallback` (honest amber Smart Snap), and
`Failed` (red box). Real-image 2D split-pupil renderers and on-camera DNG focus brackets plug in
through `ForwardOpticsEvaluator` and `FocusBracketReplay` (`DngBracketSweep` JSONL).

## 3. 3-Way `train` / `val` / `locked_holdout` Protocol

- **Disjoint splits:** `SeedSplit` rejects empty or overlapping ranges at construction (default:
  `train = [0, 2800)`, `val = [5000, 7800)`, `locked_holdout = [10000, 24000)` — 1,000 trials per
  regime per camera). Dataset manifests use locked `train` / `val` / `locked_holdout` partitions
  (30/20/50 target) with unique IDs.
- **No peeking:** `hill_climb` mutates and accepts candidates strictly on `train`, selects the
  winning checkpoint strictly on `val`, and evaluates `locked_holdout` **once** for reporting.
- **14-regime matrix:** 5 lighting/SNR (bright daylight, shaded/overcast, dim indoor, night
  speculars, strong backlight/flare), 6 optical/geometry (macro↔∞ jump, foreground + busy
  background, pure horizontal blinds, periodic brick/grille aliasing, low-contrast skin/concrete,
  off-center ROI), and 3 motion/control (approaching walker, pan + SR-gyro shake, near-peak
  backlash reversal in both directions).
- **Oracle metrics (at exposure midpoint `t_finish + shutter_lag_ms`):** reported for both
  pixel-critical CoC (`8.0 µm` GR III/IIIx, `7.5 µm` GR IV) and standard APS-C CoC (`19.0 µm`):
  hit rate `≤ 0.5× CoC` and `≤ 1.0× CoC` (all trials and `Locked`-only), `false_lock_rate`
  (`AfStatus::Locked` with blur `> 1.5× CoC`, split into `background_grab_rate` +
  `noise_false_lock_rate`), `mtf50_ratio` (`0..1` vs in-focus peak), P50/P95 time-to-lock (ms),
  mean/P95 reversals, total pulses, and mechanical safety violations (must be `0`).

## 4. Hard Firmware Safety Fence & Clean-Room Policy

- **Forbidden partitions:** `gr_fw::PartitionSafetyPolicy` and `PatchSpec` unconditionally reject
  writes to `BOOTPARA`, `DRAMPARA`, `PARTPARA`, `M0`, `BOOT`, `CPU`, `SRIC`, and `FDRVPARA` with
  `Err(SafetyViolation::ForbiddenPartition(_))`, as well as partition headers and checksum tails.
- **Hardware limits:** Never weaken motor stepping-rate/stroke limits (`2000` pps GR III, `1500`
  pps GR IIIx, `2500` pps GR IV), battery limits, or thermal limits.
- **Read-only & clean-room:** `gr-fw` ships no flashable `fwdc*.bin` packer/writer. Zero
  proprietary firmware bytes, binary dumps, or debug unlock tokens may ever be committed;
  binary-backed tests read external user-supplied images via `GR_FW_DIR` and skip when unset.
