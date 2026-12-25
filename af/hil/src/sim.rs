//! Camera-agnostic physical `SimTransport` testbed implementing [`TetherTransport`].
//!
//! Simulates any [`CameraHilProfile`] (`ricoh_gr4`, `ricoh_gr3`, `ricoh_gr3x`,
//! `ref_ff_dualpixel`, `ref_compact_cdaf`, `fuji_x100vi`, `fuji_xt30iii`, or custom)
//! with hidden manufacturing/unit [`BodyTolerance`], directional backlash hysteresis,
//! Lorentzian through-focus MTF50 + spherical-aberration focus shift, raw `u16`
//! split-pupil phase strips (masked-1D / Dual-Pixel / Quad-PD, or absent on CDAF-only),
//! Bayer / X-Trans 6x6 / Monochrome CFA scaling, IMU gyro + IBIS suppression,
//! interchangeable-lens swaps, and safety fault injection.

use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::safety::CameraHilProfile;
use crate::transport::{
    ActuatorKind, AfTraceBlob, AttachedLensInfo, BenchReceipt, BenchRequest, ColorFilterKind,
    ControllerSlot, DeviceCaps, DeviceHealth, HotSwapPayload, HotSwapReceipt, HotSwapSlot,
    LiveSnapshot, LiveViewObs, PhaseSensorKind, PhaseStripObs, RawStillAnchor, StepReceipt,
    TetherError, TetherTransport, TrialOutcome, TrialRequest, TuneVector,
};

/// Hidden per-unit manufacturing/thermal tolerances on a physical camera + lens.
/// Never exposed through `TetherTransport` observations.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BodyTolerance {
    /// Multiplicative scale on `nominal_phase_slope_px_per_step` (e.g. `0.85..=1.18`).
    pub phase_gain_scale: f64,
    /// True directional actuator backlash (`steps`, `>= 0.0`).
    pub backlash_steps: f64,
    /// Additive phase-to-image (or CDAF settle-bias) zero-point offset (`steps`).
    pub zero_point_steps: f64,
    /// True spherical-aberration aperture focus shift (`steps / stop`).
    pub focus_shift_steps_per_stop: f64,
    /// Multiplicative sensor input-referred read-noise scale (e.g. `0.75..=1.60`).
    pub read_noise_scale: f64,
}

impl BodyTolerance {
    /// Exact zero-tolerance nominal unit matching [`CameraHilProfile`].
    pub fn nominal_for(profile: &CameraHilProfile) -> Self {
        Self {
            phase_gain_scale: 1.0,
            backlash_steps: profile.caps.lens.nominal_backlash_steps,
            zero_point_steps: 0.0,
            focus_shift_steps_per_stop: 0.0,
            read_noise_scale: 1.0,
        }
    }

    /// Severe deterministic out-of-factory-tolerance unit drawn from `seed` for
    /// testing `< 30`-sweep sys-ID and `<= 60`-trial hill-climbing.
    pub fn sample_dr(profile: &CameraHilProfile, seed: u64) -> Self {
        let mut rng = DetRng::new(seed ^ 0xD1B5_4A32_D192_ED03);
        let sign_g = if rng.uniform() < 0.5 { -1.0 } else { 1.0 };
        let sign_z = if rng.uniform() < 0.5 { -1.0 } else { 1.0 };
        let sign_l = if rng.uniform() < 0.5 { -1.0 } else { 1.0 };
        let sign_f = if rng.uniform() < 0.5 { -1.0 } else { 1.0 };
        let nom_l = profile.caps.lens.nominal_backlash_steps;
        let backlash_steps = match profile.caps.lens.actuator {
            ActuatorKind::Stepper => (nom_l + sign_l * (3.2 + 1.8 * rng.uniform())).max(1.0),
            ActuatorKind::Vcm | ActuatorKind::Linear | ActuatorKind::Piezo => {
                (nom_l + sign_l * (0.25 + 0.30 * rng.uniform())).clamp(0.05, 1.8)
            }
        };
        Self {
            phase_gain_scale: 1.0 + sign_g * (0.11 + 0.06 * rng.uniform()),
            backlash_steps,
            zero_point_steps: sign_z * (1.8 + 1.2 * rng.uniform()),
            focus_shift_steps_per_stop: profile.nominal_focus_shift_steps_per_stop
                + sign_f * (0.85 + 0.55 * rng.uniform()),
            read_noise_scale: 0.85 + 0.65 * rng.uniform(),
        }
    }
}

/// Synthetic stationary or moving real-world target scene on the simulated bench.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SimScene {
    /// True zero-lash open-aperture focus peak position (`steps`).
    pub true_focus_steps: f64,
    /// Scene illumination (`EV`, e.g. `-2.0..=+13.0`).
    pub ev: f64,
    /// Intrinsic scene MTF50 contrast (`0.15..=0.95`).
    pub contrast: f64,
    /// Continuous focus-plane velocity (`steps / sample`, `0.0` = stationary).
    pub drift_steps_per_sample: f64,
    /// External camera shake angular rate before IBIS (`rad/s`).
    pub shake_gyro_rad_s: f64,
}

/// Deterministic fault injection knobs for testing `GuardedTransport` interlocks.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SimFaults {
    /// Force simulated persistent flash write count (triggers `FlashWriteForbidden`).
    pub inject_flash_writes: u32,
    /// Override hot-swap latency (`µs`; `> 50_000` triggers `HotSwapLatencyExceeded`).
    pub inject_hotswap_latency_us: Option<u32>,
    /// Disconnect next command (`TetherError::Disconnected`).
    pub disconnect_next: bool,
    /// Corrupt next snapshot trace CRC-32.
    pub corrupt_next_trace_crc: bool,
    /// Suppress simulated host-to-device inter-move idle time to test `CooldownNotElapsed`.
    pub zero_inter_move_gap: bool,
}

/// Camera-agnostic physics-based simulated tether transport.
pub struct SimTransport {
    profile: CameraHilProfile,
    tolerance: BodyTolerance,
    scenes: Vec<SimScene>,
    active_scene: SimScene,
    sample_in_scene: u64,
    rng: DetRng,
    // Mechanical state: `commanded_pos` in `[pos_min, pos_max]` and physical play-box
    // `physical_pos` satisfying `commanded_pos - backlash <= physical_pos <= commanded_pos`.
    commanded_pos: i32,
    physical_pos: f64,
    last_dir: i8,
    f_number: f64,
    device_ts_ms: u64,
    temp_deci_c: i16,
    battery_soc_pct: u8,
    cumulative_coil_ms: f64,
    shutter_actuations: u32,
    active_slot: ControllerSlot,
    stock_tune: TuneVector,
    candidate_tune: TuneVector,
    active_model: Vec<u8>,
    model_crc32: u32,
    model_generation: u32,
    tune_generation: u32,
    heartbeat_deadline_ms: u64,
    watchdog_reverts: u32,
    revert_calls: u32,
    frame_id: u64,
    trace_seq: u32,
    pub faults: SimFaults,
}

impl SimTransport {
    /// Constructs a new `SimTransport` for `profile` with hidden `tolerance` and `seed`.
    pub fn new(profile: CameraHilProfile, tolerance: BodyTolerance, seed: u64) -> Self {
        let scenes = default_scenes(&profile, seed);
        let active_scene = scenes[0];
        let default_fine = if profile.caps.phase_kind.has_phase() {
            2.5
        } else {
            4.5
        };
        let stock_tune =
            TuneVector::nominal(profile.caps.lens.nominal_backlash_steps, default_fine);
        let f_number = profile.caps.lens.min_f_number;
        let mid_pos = (profile.caps.lens.pos_min_steps + profile.caps.lens.pos_max_steps) / 4;
        Self {
            profile,
            tolerance,
            scenes,
            active_scene,
            sample_in_scene: 0,
            rng: DetRng::new(seed),
            commanded_pos: mid_pos,
            physical_pos: f64::from(mid_pos),
            last_dir: -1,
            f_number,
            device_ts_ms: 1_000,
            temp_deci_c: 240, // 24.0 C
            battery_soc_pct: 88,
            cumulative_coil_ms: 0.0,
            shutter_actuations: 0,
            active_slot: ControllerSlot::Stock,
            stock_tune,
            candidate_tune: stock_tune,
            active_model: Vec::new(),
            model_crc32: 0,
            model_generation: 0,
            tune_generation: 0,
            heartbeat_deadline_ms: 10_000,
            watchdog_reverts: 0,
            revert_calls: 0,
            frame_id: 0,
            trace_seq: 0,
            faults: SimFaults::default(),
        }
    }

    pub fn profile(&self) -> &CameraHilProfile {
        &self.profile
    }

    pub const fn tolerance(&self) -> BodyTolerance {
        self.tolerance
    }

    pub fn set_scene(&mut self, scene: SimScene) {
        self.active_scene = scene;
        self.sample_in_scene = 0;
    }

    pub fn select_scene_index(&mut self, index: usize) -> SimScene {
        let s = self.scenes[index % self.scenes.len()];
        self.set_scene(s);
        s
    }

    pub fn set_temperature_deci_c(&mut self, temp_deci_c: i16) {
        self.temp_deci_c = temp_deci_c;
    }

    pub fn set_battery_soc_pct(&mut self, soc_pct: u8) {
        self.battery_soc_pct = soc_pct;
    }

    /// Advances simulated monotonic clock without touching actuator (for cooldown/watchdog tests).
    pub fn advance_clock_ms(&mut self, delta_ms: u64) {
        self.device_ts_ms = self.device_ts_ms.saturating_add(delta_ms);
        self.check_device_watchdog();
    }

    /// Simulates mounting a different lens (and its physical tolerances) on an
    /// interchangeable-lens camera body (e.g. `fuji_xt30iii`).
    pub fn mount_lens(&mut self, lens: AttachedLensInfo, new_tolerance: BodyTolerance) {
        self.f_number = self.f_number.clamp(lens.min_f_number, lens.max_f_number);
        self.commanded_pos = self
            .commanded_pos
            .clamp(lens.pos_min_steps, lens.pos_max_steps);
        self.physical_pos = f64::from(self.commanded_pos);
        let default_fine = if self.profile.caps.phase_kind.has_phase() {
            2.5
        } else {
            4.5
        };
        self.stock_tune = TuneVector::nominal(lens.nominal_backlash_steps, default_fine);
        self.profile.caps.lens = lens;
        self.tolerance = new_tolerance;
        self.scenes = default_scenes(&self.profile, 0x51A7_1E25);
        self.active_scene = self.scenes[0];
    }

    pub const fn revert_calls(&self) -> u32 {
        self.revert_calls
    }

    pub const fn active_slot(&self) -> ControllerSlot {
        self.active_slot
    }

    /// Instantaneous true physical focus peak including aperture focus shift and scene drift.
    /// Uses standard photographic full f-stops (`2 * log2(f / f_open)`).
    fn current_true_peak(&self) -> f64 {
        let stops = 2.0
            * (self.f_number / self.profile.caps.lens.min_f_number)
                .max(1.0)
                .log2();
        self.active_scene.true_focus_steps
            + stops * self.tolerance.focus_shift_steps_per_stop
            + (self.sample_in_scene as f64) * self.active_scene.drift_steps_per_sample
    }

    /// Characteristic Lorentzian HWHM (`steps`) scaling with `f_number * coc / um_per_step`.
    fn current_hwhm_steps(&self) -> f64 {
        let lens = &self.profile.caps.lens;
        let dof_um = self.f_number * self.profile.caps.coc_crit_um * 2.4;
        (dof_um / lens.um_per_step.max(0.5)).clamp(3.0, 90.0)
    }

    /// CFA Nyquist peak MTF50 ceiling (X-Trans 6x6 and Monochrome avoid 2x2 Bayer OLPF softening).
    fn peak_mtf50_for_scene(&self, scene: &SimScene) -> f64 {
        let cfa_peak = match self.profile.caps.cfa_kind {
            ColorFilterKind::Bayer2x2 => 0.34,
            ColorFilterKind::XTrans6x6 => 0.36,
            ColorFilterKind::Monochrome => 0.40,
        };
        cfa_peak * scene.contrast.clamp(0.12, 1.0)
    }

    /// Exact play-box backlash update: moving `+` engages at `physical = cmd - L`;
    /// moving `-` engages at `physical = cmd`. Thus forward peak occurs at
    /// `cmd = p*_true + L` and reverse peak occurs at `cmd = p*_true`, so
    /// `p*_+ - p*_- == +L`.
    fn drive_internal(&mut self, target_steps: i32, velocity_sps: u32) -> StepReceipt {
        let start = self.commanded_pos;
        let delta = target_steps - start;
        let dir: i8 = if delta > 0 {
            1
        } else if delta < 0 {
            -1
        } else {
            0
        };
        let reversed = dir != 0 && self.last_dir != 0 && dir != self.last_dir;
        let sps = velocity_sps.max(1);
        let drive_ms = if delta == 0 {
            0.0
        } else {
            let rev_extra = if reversed {
                f64::from(self.profile.safety.reversal_settle_ms)
            } else {
                0.0
            };
            (f64::from(delta.unsigned_abs()) / f64::from(sps)) * 1_000.0
                + self.profile.settle_ms
                + rev_extra
        };
        let move_end_ts = self.device_ts_ms.saturating_add(drive_ms.ceil() as u64);
        let idle_after_ms = if self.faults.zero_inter_move_gap {
            0
        } else {
            u64::from(
                self.profile
                    .safety
                    .min_cooldown_ms
                    .max(self.profile.safety.reversal_settle_ms),
            )
        };
        self.device_ts_ms = move_end_ts.saturating_add(idle_after_ms);
        self.commanded_pos = target_steps;
        let lash = self.tolerance.backlash_steps.max(0.0);
        let cmd_f = f64::from(target_steps);
        if self.physical_pos < cmd_f - lash {
            self.physical_pos = cmd_f - lash;
        } else if self.physical_pos > cmd_f {
            self.physical_pos = cmd_f;
        }
        if dir != 0 {
            self.last_dir = dir;
        }
        self.cumulative_coil_ms += drive_ms;
        // Energy in mJ = power (mW) * time (ms) / 1000.
        let energy_mj = self.profile.actuator_drive_mw * drive_ms * 1e-3;
        StepReceipt {
            start_pos_steps: start,
            final_pos_steps: target_steps,
            applied_velocity_sps: sps,
            direction: dir,
            drive_ms,
            energy_mj,
            reversed,
            device_ts_ms: move_end_ts,
        }
    }

    fn noiseless_mtf50_at(&self, physical_pos: f64, true_peak: f64, scene: &SimScene) -> f64 {
        let base = 0.020 * scene.contrast.clamp(0.15, 1.0);
        let amp = self.peak_mtf50_for_scene(scene);
        let w = self.current_hwhm_steps();
        let u = (physical_pos - true_peak) / w;
        base + amp / (1.0 + u * u)
    }

    fn sample_live_snapshot(&mut self, advance_drift: bool) -> LiveSnapshot {
        self.frame_id += 1;
        let lv_dt = (self.profile.lv_frame_ms.round() as u64).max(4);
        self.device_ts_ms = self.device_ts_ms.saturating_add(lv_dt);

        let scene = self.active_scene;
        let true_peak = self.current_true_peak();
        if advance_drift {
            self.sample_in_scene += 1;
        }

        let defocus_steps = self.physical_pos - true_peak;
        let read_e = self.profile.caps.nominal_read_noise_e * self.tolerance.read_noise_scale;
        let stops_down = (self.f_number / self.profile.caps.lens.min_f_number)
            .max(1.0)
            .log2();
        let eff_ev = scene.ev - 2.0 * stops_down;
        let flux_factor = 2.0_f64.powf((eff_ev - 6.0) * 0.5).clamp(0.04, 12.0);
        let gain_iso = (100.0 * (1.2 / flux_factor).clamp(1.0, 64.0)).round() as u32;
        let exposure_us = (16_000.0 / flux_factor.clamp(0.5, 16.0)).round() as u32;
        let mean_luma = (0.38 * (flux_factor / (1.0 + flux_factor))).clamp(0.01, 0.92);

        // Read + shot noise in ADU (normalized so gain = iso / 100 and shot_var = mean_luma * 4.0).
        let shot_var_e2 = mean_luma * 4.0;
        let true_sigma_e = (read_e * read_e + shot_var_e2).sqrt();
        let iso_gain = f64::from(gain_iso) / 100.0;
        // Finite-patch sample std jitter (~4% relative, unbiased in variance).
        let noise_sigma_adu =
            (true_sigma_e * iso_gain * (1.0 + 0.04 * self.rng.normal())).max(0.05);

        let mtf_noise = (0.0018 * self.tolerance.read_noise_scale
            / flux_factor.sqrt().clamp(0.35, 2.5))
            * self.rng.normal();
        let mtf50_cpp = (self.noiseless_mtf50_at(self.physical_pos, true_peak, &scene) + mtf_noise)
            .clamp(0.005, 0.50);
        let tenengrad = (mtf50_cpp * mtf50_cpp * 1_000.0).max(0.0);

        let imu_gyro_rad_s = if self.profile.caps.flags.has_imu {
            // IBIS damps residual optical blur but body IMU still observes shake directly.
            let floor = if self.profile.caps.flags.has_ibis {
                0.0025
            } else {
                0.0035
            };
            let g = (scene.shake_gyro_rad_s + floor * self.rng.normal().abs()).max(0.0);
            Some(g)
        } else {
            None
        };

        // Compact 8x8 deterministic defocused ROI luma patch.
        let sharpness_norm = (mtf50_cpp / 0.40).clamp(0.0, 1.0);
        let mut luma_patch = Vec::with_capacity(64);
        for py in 0..8u8 {
            for px in 0..8u8 {
                let edge = if (3..=5).contains(&px) ^ (py >= 4) {
                    1.0
                } else {
                    -1.0
                };
                let val = 128.0
                    + 72.0 * scene.contrast * sharpness_norm * edge
                    + 2.5 * self.tolerance.read_noise_scale * self.rng.normal();
                luma_patch.push(val.round().clamp(0.0, 255.0) as u8);
            }
        }

        // Raw split-pupil `u16` phase strip (strictly `None` on CDAF-only cameras!).
        let phase = if self.profile.caps.phase_kind.has_phase()
            && self.profile.caps.flags.raw_phase_stream
        {
            Some(self.sample_phase_strip(defocus_steps, flux_factor, scene.contrast))
        } else {
            None
        };

        // Compact 32-byte CRC32-authenticated AF trace record.
        let trace = if self.profile.caps.flags.af_trace_stream {
            self.trace_seq = self.trace_seq.wrapping_add(1);
            let mut payload = Vec::with_capacity(32);
            payload.extend_from_slice(b"AFTR");
            payload.extend_from_slice(&self.trace_seq.to_le_bytes());
            payload.extend_from_slice(&(self.frame_id as u32).to_le_bytes());
            payload.extend_from_slice(&self.commanded_pos.to_le_bytes());
            payload.extend_from_slice(&((mtf50_cpp * 1e5).round() as u32).to_le_bytes());
            payload.extend_from_slice(&exposure_us.to_le_bytes());
            payload.extend_from_slice(&gain_iso.to_le_bytes());
            payload.extend_from_slice(&[
                self.active_slot.as_u8(),
                self.profile.caps.phase_kind.as_u8(),
                0,
                0,
            ]);
            let mut crc32 = crc32fast::hash(&payload);
            if self.faults.corrupt_next_trace_crc {
                self.faults.corrupt_next_trace_crc = false;
                crc32 ^= 0x0000_0100;
            }
            Some(AfTraceBlob {
                schema: "af_hil_trace_v1".to_string(),
                seq: self.trace_seq,
                crc32,
                payload,
            })
        } else {
            None
        };

        LiveSnapshot {
            commanded_pos_steps: self.commanded_pos,
            live_view: LiveViewObs {
                frame_id: self.frame_id,
                device_ts_ms: self.device_ts_ms,
                width_px: self.profile.caps.lv_width_px,
                height_px: self.profile.caps.lv_height_px,
                mtf50_cpp,
                tenengrad,
                contrast: scene.contrast,
                mean_luma,
                noise_sigma_adu,
                saturated_frac: 0.0,
                exposure_us,
                gain_iso,
                f_number: self.f_number,
                ev: scene.ev,
                imu_gyro_rad_s,
                luma_patch,
            },
            phase,
            trace,
        }
    }

    fn sample_phase_strip(
        &mut self,
        defocus_steps: f64,
        flux_factor: f64,
        contrast: f64,
    ) -> PhaseStripObs {
        let caps = &self.profile.caps;
        let true_slope = caps.nominal_phase_slope_px_per_step * self.tolerance.phase_gain_scale;
        // Phase detector quality scaling: Dual-Pixel & Quad-PD have ~2.4x higher fill SNR than
        // sparse 1D masked pixels.
        let arch_snr = match caps.phase_kind {
            PhaseSensorKind::None => 0.0,
            PhaseSensorKind::MaskedPixel1D => 1.0,
            PhaseSensorKind::DualPixel => 2.4,
            PhaseSensorKind::QuadPd => 2.8,
        };
        let snr = (arch_snr * contrast * flux_factor.sqrt()
            / self.tolerance.read_noise_scale.max(0.3))
        .clamp(0.15, 25.0);
        let sigma_px = (0.042 / snr).clamp(0.004, 0.35);
        // Note: aperture focus shift offsets the image peak relative to open-aperture phase zero
        // already encoded in `defocus_steps = physical - true_peak`; `zero_point_steps` is the
        // body's PDAF-to-sensor calibration error.
        let true_disp = true_slope * (defocus_steps - self.tolerance.zero_point_steps);
        let disparity_px = true_disp + sigma_px * self.rng.normal();
        let confidence = (snr / (snr + 0.55)).clamp(0.08, 0.99);

        // Emit compact 32-pair raw `u16` L/R waveform window shifted by `disparity_px`.
        let n_pairs = 32usize.min(caps.phase_pairs_per_row as usize);
        let clip = caps.phase_adc_clip.max(1023);
        let mid = f64::from(clip) * 0.42;
        let amp = f64::from(clip) * 0.24 * contrast.clamp(0.1, 1.0);
        let pix_noise = f64::from(clip) * 0.004 * self.tolerance.read_noise_scale;
        let mut left_u16 = Vec::with_capacity(n_pairs);
        let mut right_u16 = Vec::with_capacity(n_pairs);
        let mut sat_cnt = 0usize;
        for i in 0..n_pairs {
            let x = i as f64;
            let xl = x - 0.5 * disparity_px;
            let xr = x + 0.5 * disparity_px;
            let sig = |u: f64| -> f64 {
                let g1 = (-0.055 * (u - 11.0).powi(2)).exp();
                let g2 = (-0.080 * (u - 21.0).powi(2)).exp();
                mid + amp * (g1 - 0.65 * g2)
            };
            let lv = (sig(xl) + pix_noise * self.rng.normal())
                .round()
                .clamp(64.0, f64::from(clip)) as u16;
            let rv = (sig(xr) + pix_noise * self.rng.normal())
                .round()
                .clamp(64.0, f64::from(clip)) as u16;
            if lv >= clip {
                sat_cnt += 1;
            }
            if rv >= clip {
                sat_cnt += 1;
            }
            left_u16.push(lv);
            right_u16.push(rv);
        }
        let saturated_frac = if n_pairs == 0 {
            0.0
        } else {
            sat_cnt as f64 / (2 * n_pairs) as f64
        };

        PhaseStripObs {
            ring_slot: (self.frame_id & 7) as u8,
            valid_ring_slots: (self.frame_id.min(8)) as u8,
            row_index: (caps.phase_rows / 2),
            pairs_per_row: n_pairs as u16,
            adc_clip: clip,
            left_u16,
            right_u16,
            saturated_frac,
            disparity_px,
            confidence,
        }
    }

    /// Executes a realistic closed-loop AF lock trial using `tune` (zero oracle access:
    /// the controller sees ONLY noisy phase disparity and/or live-view MTF50, plus
    /// commanded actuator positions and `tune`).
    #[allow(clippy::too_many_lines)]
    fn execute_closed_loop_trial(
        &mut self,
        slot: ControllerSlot,
        tune: TuneVector,
        req: &TrialRequest,
    ) -> TrialOutcome {
        let saved_rng = self.rng;
        self.rng = DetRng::new(req.trial_seed ^ (u64::from(req.scene_index) << 32));
        let scene = self.select_scene_index(req.scene_index as usize);
        let lim_min = self.profile.caps.lens.pos_min_steps;
        let lim_max = self.profile.caps.lens.pos_max_steps;
        let max_sps = if self.temp_deci_c <= self.profile.safety.cold_temp_deci_c {
            self.profile.caps.lens.cold_max_velocity_sps
        } else {
            self.profile.caps.lens.max_velocity_sps
        };
        let slew_sps = ((f64::from(max_sps) * tune.slew_fraction).round() as u32)
            .clamp(self.profile.safety.min_velocity_sps, max_sps);

        // Reset to requested initial position at open aperture (AF runs wide-open, then
        // stops down for capture — making focus-shift compensation physically essential!).
        let f_open = self.profile.caps.lens.min_f_number;
        let f_capture = req
            .f_number
            .clamp(f_open, self.profile.caps.lens.max_f_number);
        let capture_stops = 2.0 * (f_capture / f_open).max(1.0).log2();

        // Pre-position to initial_pos_steps (not counted toward S1->lock latency).
        self.f_number = f_open;
        let init_pos = req.initial_pos_steps.clamp(lim_min, lim_max);
        let _ = self.drive_internal(init_pos, max_sps);
        let mut lock_ms = 0.0_f64;
        let mut active_coil_ms = 0.0_f64;
        let mut energy_mj = 0.0_f64;
        let mut moves = 0u16;
        let mut reversals = 0u16;
        let mut last_trace_crc = None;
        let mut converged = false;

        let drive_step = |this: &mut Self,
                          target: i32,
                          lm: &mut f64,
                          cm: &mut f64,
                          em: &mut f64,
                          mv: &mut u16,
                          rv: &mut u16| {
            let clamped = target.clamp(lim_min, lim_max);
            if clamped == this.commanded_pos {
                return;
            }
            let r = this.drive_internal(clamped, slew_sps);
            *lm += r.drive_ms;
            *cm += r.drive_ms;
            *em += r.energy_mj;
            *mv += 1;
            if r.reversed {
                *rv += 1;
            }
        };

        if self.profile.caps.phase_kind.has_phase() {
            let nom_slope = self.profile.caps.nominal_phase_slope_px_per_step.max(1e-4);
            // 2-step phase-detect jump with directional backlash and focus-shift compensation.
            // Open-loop phase errors (uncalibrated gain, zero-point, backlash mismatch, and
            // stopped-down spherical aberration) directly impact final lock accuracy and
            // hunting latency — matching real hybrid PDAF cameras.
            for iter in 0..2 {
                let snap = self.sample_live_snapshot(false);
                lock_ms += self.profile.lv_frame_ms;
                last_trace_crc = snap.trace.as_ref().map(|t| t.crc32);
                let Some(pd) = snap.phase else {
                    break;
                };
                if pd.confidence < tune.conf_threshold * 0.5 {
                    break;
                }
                // Estimated physical defocus `physical - true_peak_open`:
                let est_defocus =
                    (pd.disparity_px / nom_slope) * tune.phase_gain_corr + tune.zero_point_steps;
                let shift_comp = if iter == 1 {
                    capture_stops * tune.focus_shift_steps_per_stop
                } else {
                    0.0
                };
                let step_gain = if iter == 0 { tune.damping } else { 1.0 };
                let desired_phys_delta = -step_gain * est_defocus + shift_comp;
                if desired_phys_delta.abs() < 0.35 && iter == 1 {
                    converged = true;
                    break;
                }
                // Backlash-aware command translation from current engagement state:
                // if last_dir > 0, physical ~= cmd - L; if last_dir < 0, physical ~= cmd.
                let new_dir: i8 = if desired_phys_delta >= 0.0 { 1 } else { -1 };
                let lash_comp = match (self.last_dir, new_dir) {
                    (-1, 1) => tune.backlash_steps,
                    (1, -1) => -tune.backlash_steps,
                    _ => 0.0,
                };
                // Skip unnecessary anti-lash flip on sub-step VCM/linear actuators.
                let eff_lash = if tune.backlash_steps < 0.9
                    && !matches!(self.profile.caps.lens.actuator, ActuatorKind::Stepper)
                {
                    lash_comp * 0.85
                } else {
                    lash_comp
                };
                let target =
                    (f64::from(self.commanded_pos) + desired_phys_delta + eff_lash).round() as i32;
                drive_step(
                    self,
                    target,
                    &mut lock_ms,
                    &mut active_coil_ms,
                    &mut energy_mj,
                    &mut moves,
                    &mut reversals,
                );
                converged = true;
            }
        } else {
            // Pure CDAF controller (no phase sensor): coarse-to-fine contrast climb +
            // 3-point parabolic vertex landing + backlash-compensated return & focus-shift offset.
            let stroke_f = f64::from(lim_max - lim_min).max(100.0);
            let step = (stroke_f / 20.0)
                .max(tune.fine_step_steps * 4.0)
                .clamp(8.0, 40.0);
            let snap0 = self.sample_live_snapshot(false);
            lock_ms += self.profile.lv_frame_ms;
            let mut prev_pos = self.commanded_pos;
            let mut prev_fv = snap0.live_view.mtf50_cpp;
            let mut dir: f64 = if init_pos > (lim_min + lim_max) / 2 {
                -1.0
            } else {
                1.0
            };
            let mut best_pos = prev_pos;
            let mut best_fv = prev_fv;
            let mut best_dir = dir;
            let mut hist: Vec<(f64, f64)> = vec![(f64::from(prev_pos), prev_fv)];

            for iter in 0..28 {
                let raw_next = (f64::from(prev_pos) + dir * step).round() as i32;
                let next_pos = raw_next.clamp(lim_min, lim_max);
                if next_pos == prev_pos {
                    dir = -dir;
                    continue;
                }
                drive_step(
                    self,
                    next_pos,
                    &mut lock_ms,
                    &mut active_coil_ms,
                    &mut energy_mj,
                    &mut moves,
                    &mut reversals,
                );
                let snap = self.sample_live_snapshot(false);
                lock_ms += self.profile.lv_frame_ms;
                last_trace_crc = snap.trace.as_ref().map(|t| t.crc32);
                let fv = snap.live_view.mtf50_cpp;
                if fv > best_fv {
                    best_fv = fv;
                    best_pos = next_pos;
                    best_dir = dir;
                }
                hist.push((f64::from(next_pos), fv));
                if fv + 0.002 < prev_fv {
                    if iter == 0 {
                        // Initial probe went downhill: reverse direction at coarse stride.
                        dir = -dir;
                    } else {
                        // Passed peak! Reverse to land on peak with tune's backlash compensation.
                        let peak_cmd = if hist.len() >= 3 {
                            let n = hist.len();
                            let (a, b, c) = (hist[n - 3], hist[n - 2], hist[n - 1]);
                            if b.1 >= a.1 && b.1 >= c.1 {
                                let x1 = a.0 - b.0;
                                let x3 = c.0 - b.0;
                                let y1 = a.1 - b.1;
                                let y3 = c.1 - b.1;
                                let den = 2.0 * (x1 * y3 - x3 * y1);
                                if den.abs() > 1e-9 {
                                    b.0 + ((x1 * x1 * y3 - x3 * x3 * y1) / den).clamp(-step, step)
                                } else {
                                    f64::from(best_pos)
                                }
                            } else {
                                f64::from(best_pos)
                            }
                        } else {
                            f64::from(best_pos)
                        };
                        // Only apply directional backlash fix when returning in opposite direction:
                        // +1 sweep peaked at `p*_true + L`, returning -1 needs `cmd = peak - L`;
                        // -1 sweep peaked at `p*_true`, returning +1 needs `cmd = peak + L`.
                        let lash_fix = -best_dir * tune.backlash_steps;
                        let shift_fix = capture_stops * tune.focus_shift_steps_per_stop;
                        let land = (peak_cmd + lash_fix + tune.zero_point_steps + shift_fix).round()
                            as i32;
                        drive_step(
                            self,
                            land,
                            &mut lock_ms,
                            &mut active_coil_ms,
                            &mut energy_mj,
                            &mut moves,
                            &mut reversals,
                        );
                        converged = true;
                        break;
                    }
                }
                prev_pos = next_pos;
                prev_fv = fv;
            }
            if !converged {
                drive_step(
                    self,
                    best_pos,
                    &mut lock_ms,
                    &mut active_coil_ms,
                    &mut energy_mj,
                    &mut moves,
                    &mut reversals,
                );
                converged = true;
            }
        }

        // Evaluate final locked sharpness at capture aperture (via 0-wear LV or optional RAW).
        // Evaluate at open aperture when checking acute defocus sensitivity, blended with
        // capture-aperture focus-shift position (`true_peak` at `f_capture`).
        self.f_number = f_capture;
        let true_peak_capture = self.current_true_peak();
        // Measure MTF50 with open-aperture critical CoC sensitivity around `true_peak_capture`
        // (analogous to 100%-crop magnified LV focus check).
        self.f_number = f_open;
        let reference_peak_mtf50 =
            self.noiseless_mtf50_at(true_peak_capture, true_peak_capture, &scene);
        let lock_mtf50 = (self.noiseless_mtf50_at(self.physical_pos, true_peak_capture, &scene)
            + 0.0012 * self.rng.normal())
        .clamp(0.005, reference_peak_mtf50);
        self.f_number = f_capture;

        let mut shutter_used = false;
        if req.capture_raw_still {
            self.shutter_actuations = self.shutter_actuations.saturating_add(1);
            shutter_used = true;
        }

        // Advance time by realistic inter-trial S1 half-press rest (~500 ms, scaled to coil on-time)
        // so 60-trial sessions stay comfortably inside rolling 20% coil duty budgets.
        let rest_ms = ((active_coil_ms * 5.0).ceil() as u64).max(300);
        self.device_ts_ms = self.device_ts_ms.saturating_add(rest_ms);
        // Keep device watchdog refreshed for the duration of the trial itself.
        self.heartbeat_deadline_ms = self
            .heartbeat_deadline_ms
            .saturating_add(rest_ms + lock_ms as u64);
        self.rng = saved_rng;

        TrialOutcome {
            slot,
            scene_index: req.scene_index,
            initial_pos_steps: init_pos,
            final_pos_steps: self.commanded_pos,
            converged,
            lock_latency_ms: lock_ms,
            lock_mtf50_cpp: lock_mtf50,
            reference_peak_mtf50_cpp: reference_peak_mtf50,
            move_count: moves,
            reversal_count: reversals,
            active_coil_ms,
            energy_mj,
            f_number: f_capture,
            ev: scene.ev,
            shutter_used,
            trace_crc32: last_trace_crc,
        }
    }

    fn check_device_watchdog(&mut self) {
        if self.device_ts_ms > self.heartbeat_deadline_ms
            && (self.active_slot == ControllerSlot::Candidate
                || self.model_generation > 0
                || self.tune_generation > 0)
        {
            self.active_slot = ControllerSlot::Stock;
            self.candidate_tune = self.stock_tune;
            self.active_model.clear();
            self.model_crc32 = 0;
            self.model_generation = 0;
            self.tune_generation = 0;
            self.watchdog_reverts = self.watchdog_reverts.saturating_add(1);
        }
    }

    fn check_disconnect(&mut self) -> Result<(), TetherError> {
        if self.faults.disconnect_next {
            self.faults.disconnect_next = false;
            return Err(TetherError::Disconnected(
                "simulated tether cable disconnect".to_string(),
            ));
        }
        Ok(())
    }

    fn build_health(&self) -> DeviceHealth {
        DeviceHealth {
            device_ts_ms: self.device_ts_ms,
            temp_deci_c: self.temp_deci_c,
            battery_soc_pct: self.battery_soc_pct,
            position_steps: self.commanded_pos,
            cumulative_coil_ms: self.cumulative_coil_ms.round() as u64,
            shutter_actuations: self.shutter_actuations,
            flash_write_count: self.faults.inject_flash_writes,
            active_slot: self.active_slot,
            watchdog_reverts: self.watchdog_reverts,
            model_generation: self.model_generation,
            tune_generation: self.tune_generation,
            attached_lens_id: self.profile.caps.lens.lens_id.clone(),
            ibis_active: self.profile.caps.flags.has_ibis,
        }
    }
}

impl TetherTransport for SimTransport {
    fn probe(&mut self) -> Result<DeviceCaps, TetherError> {
        self.check_disconnect()?;
        Ok(self.profile.caps.clone())
    }

    fn health(&mut self) -> Result<DeviceHealth, TetherError> {
        self.check_disconnect()?;
        self.check_device_watchdog();
        Ok(self.build_health())
    }

    fn heartbeat(&mut self, ttl_ms: u32) -> Result<DeviceHealth, TetherError> {
        self.check_disconnect()?;
        self.check_device_watchdog();
        self.heartbeat_deadline_ms = self.device_ts_ms.saturating_add(u64::from(ttl_ms.max(50)));
        Ok(self.build_health())
    }

    fn step_to(
        &mut self,
        target_steps: i32,
        max_velocity_sps: u32,
    ) -> Result<StepReceipt, TetherError> {
        self.check_disconnect()?;
        self.check_device_watchdog();
        let lens = &self.profile.caps.lens;
        if target_steps < lens.pos_min_steps || target_steps > lens.pos_max_steps {
            return Err(TetherError::DeviceRejected {
                code: 4002,
                message: format!(
                    "device soft-stop reject: {target_steps} outside [{}, {}]",
                    lens.pos_min_steps, lens.pos_max_steps
                ),
            });
        }
        let rcpt = self.drive_internal(target_steps, max_velocity_sps);
        // Ensure a minimal rest window prevents artificial duty saturation across multi-sweep sys-ID
        // unless zero_inter_move_gap is active (used by cooldown/duty-cycle safety rejection tests).
        if !self.faults.zero_inter_move_gap && rcpt.drive_ms > 1.0 {
            let rest = ((rcpt.drive_ms * 5.0).ceil() as u64).min(250);
            self.device_ts_ms = self.device_ts_ms.saturating_add(rest);
        }
        // Extend simulated device-side lease on authorized fresh steps within an active session.
        if self.device_ts_ms <= self.heartbeat_deadline_ms + 300 {
            self.heartbeat_deadline_ms = self
                .device_ts_ms
                .saturating_add(u64::from(self.profile.safety.heartbeat_timeout_ms));
        }
        Ok(rcpt)
    }

    fn set_aperture(&mut self, f_number: f64) -> Result<f64, TetherError> {
        self.check_disconnect()?;
        let lens = &self.profile.caps.lens;
        self.f_number = f_number.clamp(lens.min_f_number, lens.max_f_number);
        Ok(self.f_number)
    }

    fn capture_snapshot(&mut self) -> Result<LiveSnapshot, TetherError> {
        self.check_disconnect()?;
        self.check_device_watchdog();
        Ok(self.sample_live_snapshot(true))
    }

    fn capture_raw_still(&mut self) -> Result<RawStillAnchor, TetherError> {
        self.check_disconnect()?;
        self.check_device_watchdog();
        self.shutter_actuations = self.shutter_actuations.saturating_add(1);
        let true_peak = self.current_true_peak();
        let scene = self.active_scene;
        let raw_mtf50_cpp = (self.noiseless_mtf50_at(self.physical_pos, true_peak, &scene)
            + 0.0006 * self.rng.normal())
        .clamp(0.005, 0.50);
        let mut h = Sha256::new();
        h.update(self.profile.caps.camera_id.as_bytes());
        h.update(self.shutter_actuations.to_le_bytes());
        h.update(self.commanded_pos.to_le_bytes());
        Ok(RawStillAnchor {
            capture_id: u64::from(self.shutter_actuations),
            position_steps: self.commanded_pos,
            raw_mtf50_cpp,
            f_number: self.f_number,
            exposure_us: 8_000,
            gain_iso: 100,
            cfa_kind: self.profile.caps.cfa_kind,
            is_native_raw: true,
            shutter_actuated: true,
            exif_af_tags: vec![(0x0001, self.commanded_pos as u32)],
            raw_sha256: hex::encode(h.finalize()),
        })
    }

    fn hot_swap(&mut self, payload: &HotSwapPayload) -> Result<HotSwapReceipt, TetherError> {
        self.check_disconnect()?;
        let computed = crc32fast::hash(&payload.data);
        if computed != payload.crc32 {
            return Err(TetherError::CrcMismatch {
                expected: payload.crc32,
                actual: computed,
            });
        }
        let generation = match payload.slot {
            HotSwapSlot::Tune => {
                let tune = TuneVector::from_json_bytes(&payload.data)?;
                self.candidate_tune = tune;
                self.tune_generation = self.tune_generation.saturating_add(1);
                self.tune_generation
            }
            HotSwapSlot::Model => {
                self.active_model.clone_from(&payload.data);
                self.model_crc32 = computed;
                self.model_generation = self.model_generation.saturating_add(1);
                self.model_generation
            }
        };
        let swap_latency_us = match self.faults.inject_hotswap_latency_us {
            Some(us) => us,
            None => 180 + ((payload.data.len() as u32) / 1024).min(12_000),
        };
        Ok(HotSwapReceipt {
            slot: payload.slot,
            generation,
            verified_crc32: computed,
            byte_len: payload.data.len() as u32,
            swap_latency_us,
            flash_writes: self.faults.inject_flash_writes,
        })
    }

    fn bench_model(&mut self, req: &BenchRequest) -> Result<BenchReceipt, TetherError> {
        self.check_disconnect()?;
        let hz = self.profile.caps.bench_timer_hz.max(1_000_000);
        let work_bytes = self.active_model.len().max(64) as u64;
        let median_ticks = 4_000 + work_bytes * 6;
        let p99_ticks = median_ticks + median_ticks / 20;
        let tick_to_us = 1_000_000.0 / (hz as f64);
        let mut h = crc32fast::Hasher::new();
        h.update(&self.model_crc32.to_le_bytes());
        h.update(&req.input_seed.to_le_bytes());
        h.update(&self.active_model);
        Ok(BenchReceipt {
            backend: "sim-timer".to_string(),
            model_generation: self.model_generation,
            timer_hz: hz,
            iterations: req.measure_iters,
            median_ticks,
            p99_ticks,
            median_us: (median_ticks as f64) * tick_to_us,
            p99_us: (p99_ticks as f64) * tick_to_us,
            output_crc32: h.finalize(),
        })
    }

    fn set_controller_slot(&mut self, slot: ControllerSlot) -> Result<ControllerSlot, TetherError> {
        self.check_disconnect()?;
        self.check_device_watchdog();
        self.active_slot = slot;
        Ok(self.active_slot)
    }

    fn run_af_trial(&mut self, req: &TrialRequest) -> Result<TrialOutcome, TetherError> {
        self.check_disconnect()?;
        self.check_device_watchdog();
        let slot = self.active_slot;
        let tune = match slot {
            ControllerSlot::Stock => self.stock_tune,
            ControllerSlot::Candidate => self.candidate_tune,
        };
        Ok(self.execute_closed_loop_trial(slot, tune, req))
    }

    fn revert_to_stock(&mut self) -> Result<DeviceHealth, TetherError> {
        self.revert_calls = self.revert_calls.saturating_add(1);
        self.active_slot = ControllerSlot::Stock;
        self.candidate_tune = self.stock_tune;
        self.active_model.clear();
        self.model_crc32 = 0;
        self.model_generation = 0;
        self.tune_generation = 0;
        self.f_number = self.profile.caps.lens.min_f_number;
        Ok(self.build_health())
    }
}

fn default_scenes(profile: &CameraHilProfile, seed: u64) -> Vec<SimScene> {
    let mut rng = DetRng::new(seed ^ 0xA5A5_5A5A_F0F0_0F0F);
    let lo = f64::from(profile.caps.lens.pos_min_steps);
    let hi = f64::from(profile.caps.lens.pos_max_steps);
    let span = (hi - lo).max(120.0);
    // Keep true focus peaks well interior so bidirectional brackets always enclose them.
    let inner_lo = lo + 0.22 * span;
    let inner_hi = hi - 0.22 * span;
    let ev_table = [11.0, 9.0, 7.5, 6.0, 4.5, 3.0, 1.5, 0.5, 10.0, 8.0, 5.0, 2.5];
    let c_table = [
        0.85, 0.72, 0.65, 0.80, 0.55, 0.68, 0.50, 0.45, 0.90, 0.62, 0.75, 0.58,
    ];
    let mut scenes = Vec::with_capacity(12);
    for i in 0..12 {
        let frac = ((i as f64) + 0.25 + 0.5 * rng.uniform()) / 12.0;
        let peak = inner_lo + frac * (inner_hi - inner_lo);
        scenes.push(SimScene {
            true_focus_steps: peak,
            ev: ev_table[i],
            contrast: c_table[i],
            drift_steps_per_sample: 0.0,
            shake_gyro_rad_s: 0.002,
        });
    }
    scenes
}

#[derive(Debug, Clone, Copy)]
struct DetRng {
    state: u64,
}

impl DetRng {
    const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().clamp(1e-12, 1.0 - 1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}
