---
name: tether-and-calibrate
description: Onboard any digital camera into the camera-agnostic af/hil tethered live-loop autofocus flywheel—auditing USB (PTP/MTP/CDC-ACM/UVC/gPhoto2) and Wi-Fi/BLE surfaces, classifying Tier 0/1/2 DeviceCaps, implementing a TetherTransport or af-hil-rpc RAM agent and RTOS/ISP mailbox, setting non-bypassable SafetyLimits (including per-lens interchangeable-lens switching), and running zero-shutter-wear focus brackets, <30-sweep per-body system ID, labeled sensor collection, and safe interleaved A/B Pareto hill-climbing. Use when tethering a new or existing camera body/lens, collecting self-labeled real-sensor AF shards, identifying per-unit actuator/phase tolerances, or live A/B hill-climbing AF models and tunes. Don't use for pure offline dataset training, optical profile authoring without hardware/tether loops, or any persistent firmware flashing.
---

# Tether and Calibrate (`af/hil`)

Use this skill to connect a physical or simulated camera to `af/hil` (`gr-af-hil` + `af-hil` CLI), calibrate unit-specific optical/actuator tolerances in under 30 sweeps, collect self-labeled real-sensor shards, and hill-climb candidate AF models or tunes safely against the stock baseline. Keep camera-agnostic logic inside `af/hil/` and isolate any vendor/firmware target glue under `fw/hil/<target>/`.

## 1. Non-Negotiable Safety Rules

1. **Always route through `GuardedTransport<T>`**: never expose unguarded actuator, shutter, or hot-swap calls. Load `SafetyLimits` from a built-in profile (`ricoh_gr4`, `ricoh_gr3`, `ricoh_gr3x`, `fuji_x100vi`, `fuji_xt30iii`, `ref_ff_dualpixel`, `ref_compact_cdaf`) or a strict TOML file (unknown keys and unsafe bounds fail closed).
2. **Zero persistent-flash writes**: stage any on-camera agent, model, or tune strictly in volatile RAM (`tmpfs` + shared DRAM). Block `/dev/mtd*`, `/dev/mmcblk0*` (including unnormalized paths and symlinks), firmware-updater filenames, flash utilities, vendor factory/service triggers, and bootloader/calibration/MCU partitions. Power-cycling must always restore 100% stock firmware.
3. **Zero mechanical-shutter wear by default**: set `max_shutter_actuations = 0` so brackets, system ID, and A/B trials run on electronic live-view / raw phase streams; raise the budget explicitly only when capturing sparse RAW still anchors.
4. **Actuator, thermal, battery, and cold-weather protection**: enforce `[pos_min_steps, pos_max_steps]` soft stops inside hardware travel, single-step slew caps (`step_to_chunked` splits long bracket repositions monotonically into `<= max_single_step_delta` sub-moves), warm and cold (`<= 5.0 C`) velocity limits, inter-move cooldown and reversal settle times, rolling 10 s coil duty-cycle caps, thermal abort cutout (`>= max_temp_deci_c`), and minimum battery SoC.
5. **Dual-sided CRC32 and dead-man watchdog**: validate IEEE-802.3 CRC32 on every `af-hil-rpc` frame, hot-swap payload, and shared-RAM mailbox command. Maintain a periodic heartbeat lease (`500..=1500 ms`) with a wall-clock read timeout on the daemon; on error, timeout, silent host stall, or cable drop, both host and device immediately revert `ControllerSlot` to `Stock`.
6. **Interchangeable-lens invalidation**: record `CalibrationStamp` `(camera_id, body_serial, firmware_version, lens_id, calibration_generation)` in every calibration and verify `attached_lens_id` on every health check. On lens swap (`TetherError::LensChanged`), revert to `Stock`, switch `SafetyLimits` to the newly mounted `LensSafetyProfile` via `acknowledge_lens_swap()`, and reject cached calibrations until re-identified.

## 2. Step 1 — Audit Transport Surfaces & Classify Tier

Inspect documented SDKs, USB descriptors (`lsusb -v`), PTP `GetDeviceInfo` opcode/property tables (`gphoto2 --list-all-config`), Wi-Fi HTTP/WebSocket routes, and Linux gadget/V4L2 nodes (`usb_f_acm`, `/dev/video*`, `/dev/v4l-subdev*`). Verify both ends of every command path—user-space daemons often parse legacy focus opcodes that the downstream RTOS/ISP command dispatcher drops.

| Tier | `TetherTier` | Required `CapabilityFlags` | Supported `af-hil` Loop |
| :--- | :--- | :--- | :--- |
| **0** | `Tier0Stock` | `af_trigger`, `live_view_stream`, optional `raw_still_capture` | Read-only stock benchmarking, live-view/RAW MTF50 logging, EXIF/MakerNote audit |
| **1** | `Tier1RamAgent` | Tier 0 + `ram_hot_swap` (`< 50 ms`), `on_silicon_bench`, `hardware_watchdog` | Zero-reboot quantized model/tune RAM swap and on-silicon hardware-timer profiling |
| **2** | `Tier2LiveLoop` | Tier 1 + `exact_step_control`, `ab_controller_switch`, optional `raw_phase_stream`, `af_trace_stream` | Self-labeled bidirectional focus brackets, `< 30`-sweep sys-ID, real-sensor shard collection, interleaved A/B Pareto hill-climb |

Populate `DeviceCaps` honestly: `ColorFilterKind` (`Bayer2x2`, `XTrans6x6`, `Monochrome`), `PhaseSensorKind` (`None`, `MaskedPixel1D`, `DualPixel`, `QuadPd`), `ActuatorKind` (`Stepper`, `Vcm`, `Linear`, `Piezo`), `AttachedLensInfo` (including soft stops, warm/cold velocity, aperture range, and `um_per_step`), `has_imu`, `has_ibis`, and `interchangeable_lens`.

## 3. Step 2 — Implement `TetherTransport` or `af-hil-rpc` Agent

- **Host-side adapter (Tier 0 / PTP / `libcamera`)**: implement `gr_af_hil::TetherTransport` directly in `fw/hil/<target>/` and wrap with `GuardedTransport::connect(adapter, safety_limits)`. Return `TetherError::UnsupportedCapability` for operations above the body's tier.
- **On-camera RAM daemon (Tier 1/2)**: wrap your device handler in `gr_af_hil::RpcServer` and connect from the host with `GuardedTransport::connect(RpcClient::new(reader, writer), safety_limits)`. `af-hil-rpc` v1 (`AFHR`, LE length-prefixed + IEEE-CRC32, max `20 MiB` payload via `MAX_RPC_PAYLOAD_BYTES`) runs unchanged over any `Read + Write` byte stream: raw-mode USB-C CDC-ACM (`/dev/ttyGS0` <-> `/dev/ttyACM0`, configured with ConfigFS + `stty raw -echo`), 5 GHz Wi-Fi / UNIX stream sockets (with read timeout polling `poll_watchdog()`), SSH/stdio pipes, or `duplex_pair()` in tests. Gate any synthetic simulator behind an explicit `--sim-backend` flag so live transports fail closed if unattached.
  - **Double-buffered `< 50 ms` hot-swap**: hold two pre-aligned RAM slots `[slot0, slot1]`; release the old standby buffer, verify payload CRC32 and container invariants in the standby slot, then flip an `AtomicUsize` index with `Release` ordering (`0` flash writes, `2x` peak RAM, corrupted blobs leave the active slot running).
  - **On-silicon benchmark (`bench_model`)**: run `warmup_iters` + `measure_iters` pinned on the target core, read the always-on architectural counter (or PMU cycle counter when kernel-enabled), and return `(timer_hz, median_ticks, p99_ticks, median_us, p99_us, output_crc32)` so host simulation and target SIMD/NEON parity are verified bit-exact.
  - **Tier 2 RTOS/ISP shared-RAM mailbox**: place a fixed-offset, non-cached mailbox struct in reserved volatile DRAM with: (a) magic + version + active slot (`0 = Stock`, `1 = Candidate`) + capped heartbeat deadline; (b) command tuple `(cmd_seq, target_steps, velocity_sps, cmd_crc32)` staged to private stack before CRC32 verification and `(cmd_ack_seq, cmd_status)` ordered by `DMB SY`; (c) writer seqlock (`odd` while writing, `DMB SY`, `even` on commit) guarding a circular raw `u16` phase-strip ring, zero-copy live-view YCC descriptor, and CRC32-framed AF trace record. Re-enforce soft stops, warm/cold velocity, slew, reversal settle, cooldown, coil duty, thermal/battery floors, command CRC32, and watchdog revert **inside the RTOS/ISP hook itself**, matching the stock lens-driver calling convention and busy check.

## 4. Step 3 — Author & Verify `SafetyLimits`

Create `safety.toml` (inspect defaults via `af-hil --camera <slug> probe`) and confirm every bound against the lens mechanism before enabling motion:

```toml
[safety]
profile_id = "my_camera"
pos_min_steps = -160           # >= actuator soft min, buffered from hard mechanical stops
pos_max_steps = 400            # <= actuator soft max
max_single_step_delta = 64     # per-command slew cap; brackets auto-chunk via step_to_chunked
min_velocity_sps = 60
max_velocity_sps = 2500
cold_max_velocity_sps = 1500   # derated limit at <= cold_temp_deci_c (lubricant viscosity)
cold_temp_deci_c = 50          # 5.0 C in 0.1 C units
clamp_velocity = true
duty_window_ms = 10000
max_duty_ms = 2000             # <= 20% rolling coil on-time for steppers (<= 35% for VCM/linear)
min_cooldown_ms = 5
reversal_settle_ms = 5         # >= 5-12 ms for gear-train steppers; 1-3 ms for direct VCM/linear
max_shutter_actuations = 0     # 0 = electronic LV only
min_battery_soc_pct = 20
max_temp_deci_c = 420          # 42.0 C thermal abort + Stock revert
allow_flash_writes = false     # MUST be false (true is rejected by parser)
max_hotswap_bytes = 16777216   # <= 20 MiB MAX_RPC_PAYLOAD_BYTES
max_hotswap_latency_us = 50000 # <= 50 ms hot-swap budget
heartbeat_timeout_ms = 500
max_bracket_gyro_rad_s = 0.040
```

For interchangeable-lens bodies, leave `expected_lens_id = ""` and append one `[[lens]]` entry per verified lens (all 18 required `LensSafetyProfile` keys: `lens_id`, `focal_length_mm`, `min_f_number`, `max_f_number`, `um_per_step`, `actuator`, `pos_min_steps`, `pos_max_steps`, `max_single_step_delta`, `min_velocity_sps`, `max_velocity_sps`, `cold_max_velocity_sps`, `duty_window_ms`, `max_duty_ms`, `min_cooldown_ms`, `reversal_settle_ms`, `nominal_backlash_steps`, `has_ois`); when `[[lens]]` is non-empty, any unregistered lens fails closed at `connect()` and `acknowledge_lens_swap()`.

## 5. Step 4 — Bracket Oracle, `< 30`-Sweep Sys-ID, Shards & A/B Hill-Climb

Run the full closed-loop CLI pipeline against `--transport sim` first (to validate profile limits and convergence), then switch to `--transport serial:/dev/ttyACM0`, `--transport unix:<sock>`, or `--transport "spawn:<agent-cmd>"` (pass `--lens <lens_id>` on interchangeable-lens bodies or `--safety-toml safety.toml` for custom limits):

```sh
# 1. Probe DeviceCaps, active lens_id, health, and active SafetyLimits
cargo run -p gr-af-hil --bin af-hil -- --camera ricoh_gr4 --transport sim probe

# 2. Bidirectional self-labeled focus bracket (Lorentzian + 3-pt parabolic MTF50 fit, <=0.35 step RMSE)
cargo run -p gr-af-hil --bin af-hil -- --camera ricoh_gr4 --transport sim \
  bracket --start -80 --end 240 --stride 4 --out /tmp/bracket.json

# 3. <30-sweep per-body system ID (backlash, phase slope k_pd, zero-point, focus shift, noise scale)
cargo run -p gr-af-hil --bin af-hil -- --camera ricoh_gr4 --transport sim --dr \
  calibrate --max-sweeps 24 --out /tmp/body_cal.json

# 4. Collect af/data-compatible labeled real-sensor shards + manifest with valid_mask bitmask
cargo run -p gr-af-hil --bin af-hil -- --camera ricoh_gr4 --transport sim \
  collect --scenes 4 --stride 4 --out-dir /tmp/real_shards

# 5. Hot-swap quantized model (<50 ms, 0 flash writes) and benchmark via on-silicon timer
cargo run -p gr-af-hil --bin af-hil -- --camera ricoh_gr4 --transport serial:/dev/ttyACM0 \
  bench-model --model /tmp/split_pupil.gr4n --schema-tag gr4n_v1 --iters 32

# 6. Safe interleaved Stock-vs-Candidate trust-region Pareto hill-climb (<=60 trials, 0 violations)
cargo run -p gr-af-hil --bin af-hil -- --camera ricoh_gr4 --transport sim --dr \
  hillclimb --calibration /tmp/body_cal.json --max-trials 60 --out /tmp/hillclimb.json

# 7. Emergency / end-of-session revert to 100% Stock (also runs automatically on Drop/timeout)
cargo run -p gr-af-hil --bin af-hil -- --camera ricoh_gr4 --transport serial:/dev/ttyACM0 revert
```

### Interpreting Oracle, Sys-ID & Hill-Climb Diagnostics

- **Motion & tripod-slip rejection**: `run_focus_bracket` separates true actuator backlash (`L = p*_+ - p*_- >= 0`, identical curve shape shifted horizontally) from scene motion or tripod slip (IMU gyro above `max_gyro_rad_s`, Lorentzian HWHM asymmetry, peak-height drift, or negative `L` beyond fit noise), returning `TetherError::SceneMotionRejected` so corrupted labels never enter training shards (`VALID_LV_SHARPNESS | VALID_PHASE_DISPARITY | VALID_PHASE_STRIP | VALID_IMU_GYRO | VALID_RAW_ANCHOR`).
- **Graceful sensor/actuator degradation**: on CDAF-only bodies (`PhaseSensorKind::None`, e.g. `ref_compact_cdaf`), `identify_body` skips phase-slope regression and sets `phase_status = PhaseCalStatus::NotApplicableCdafOnly` with `phase_slope_px_per_step = None`, `phase_gain_scale = None`, and `zero_point_steps = None` while still recovering backlash (`<= 0.4` step), photographic-stop aperture focus shift (`2 * log2(f / f_open)`), and read-noise scale in `< 30` sweeps. On direct-drive VCM/linear lenses (`ref_ff_dualpixel`, `fuji_xt30iii` with `xf_90mm_f2_r_lm_wr`), verify backlash converges near `0..1` step without sign-clipping bias.
- **Fine-tune & hot-swap**: merge `collect` JSONL shards (filtered by `valid_mask`, keeping `SensorObsRecord` inputs separate from `SelfLabeledGt` targets) into offline training to close the sim-to-real gap, export a quantized container, and verify `bench-model` `p99_us` and `output_crc32` before enabling closed-loop trials.
- **Safe A/B acceptance gate**: `run_hillclimb` allows only `val`/`train` splits (rejecting `holdout`), validates `CalibrationStamp`, runs paired interleaved `Stock` and `Candidate` trials from randomized defocus starts, shrinks the trust-region radius on rejected proposals while immediately re-installing `best_tune`, and rolls back any candidate whose false-lock rate exceeds `best + max_false_lock_slack` or whose lock latency/coil energy regresses beyond Pareto guardrails.

## 6. Worked Camera-Family Recipes

1. **Dual-OS RTOS + Linux AMP cameras (e.g., Ricoh GR IV — see `fw/hil/ricoh-gr-iv/`)**:
   - *Tier 0*: audit stock `mtpd` PTP opcodes and Wi-Fi HTTP/WS routes for S1/S2, MJPEG live view, and DNG MakerNote readout; confirm whether RTOS drops host focus-step subcommands.
   - *Stage A (Tier 1)*: copy verified static ARMv7 `af-camd` from SD into volatile `/run/af-camd` `tmpfs`, configure ConfigFS `usb_f_acm.ko` (`/dev/ttyGS0`, `stty raw -echo`) or 5 GHz 11ax/UNIX stream, hot-swap quantized models in `< 50 ms`, and time NEON inference with the architectural counter (`0` flash writes).
   - *Stage B (Tier 2)*: place a small soft-float Thumb-2 hook in a verified read-only code cave plus a sequence-locked, CRC32-checked shared-RAM mailbox to enforce pulse/velocity/slew/duty/thermal bounds in RTOS, export raw `u16` phase strips + live-view YCC + canonical AF trace, and gate Stock-vs-Candidate per trial; prove all interlocks under ARMv7 Unicorn and `qemu-arm` before bench use.
2. **USB PTP/MTP & `libgphoto2` compacts/mirrorless (e.g., Fujifilm X100VI fixed-lens, X-T30 III X-mount, full-frame Dual-Pixel)**:
   - Implement `TetherTransport` over PTP/gPhoto2 (`ManualFocusDrive` / step properties, electronic live-view frames, and lens-ID polling). For `XTrans6x6` sensors, compute ROI MTF50 on green-site luminance without `Bayer2x2`-only assumptions. On interchangeable mounts (`fuji_xt30iii`), register per-lens `[[lens]]` entries (e.g., fast internal-focus stepper `xf_23mm_f2_r_wr`, direct linear-motor `xf_90mm_f2_r_lm_wr`, and unit-focus `xf_35mm_f1_4_r` with wider backlash and tighter `20%` duty cap) and re-run `calibrate` after every `acknowledge_lens_swap()`.
3. **Linux `libcamera` / V4L2 cameras (Raspberry Pi HQ/Camera Module 3, embedded ISP rigs)**:
   - Drive the lens subdevice (`V4L2_CID_FOCUS_ABSOLUTE` on `/dev/v4l-subdev*`, typically `Vcm`/`Piezo`) and stream raw Bayer/YUV + `AfPause`/`LensPosition` metadata via `libcamera`, optionally pulling PDAF pixel planes from the CSI-2 embedded/PDAF pad. Serve `af-hil-rpc` directly from a RAM daemon with `max_shutter_actuations = 0` and thermal readout from `/sys/class/thermal` for full Tier 2 brackets, sys-ID, shard capture, and A/B hill-climbing.

