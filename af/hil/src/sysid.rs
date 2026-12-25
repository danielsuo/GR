//! `< 30`-sweep per-body system identification (zero shutter wear, zero external rig).
//!
//! Identifies a specific physical camera + lens unit's manufacturing tolerances:
//! 1. Directional actuator backlash `backlash_steps` (`<= 0.4` step target; handles
//!    both multi-step leadscrew steppers and sub-step VCM / linear motors),
//! 2. On-sensor phase-to-step slope `phase_slope_px_per_step` and multiplicative
//!    `phase_gain_scale` (`<= 1.5%` target; degrades cleanly to `None` on CDAF-only),
//! 3. Phase-to-image zero-point offset `zero_point_steps` (`<= 0.3` step target;
//!    degrades cleanly to `None` on CDAF-only),
//! 4. Spherical-aberration aperture focus shift `focus_shift_steps_per_stop`
//!    (`dp* / d(log2(f / f_open))`),
//! 5. Input-referred sensor read-noise multiplier `read_noise_scale`.
//!
//! Every [`BodyCalibration`] carries a [`CalibrationStamp`] binding `(camera_id,
//! body_serial, lens_id, firmware_version, calibration_generation)` so swapping
//! lenses on an interchangeable-lens mount (e.g. `fuji_xt30iii`) automatically
//! invalidates stale calibration before a single closed-loop trial can use it.

use serde::{Deserialize, Serialize};

use crate::bracket::{run_focus_bracket, BracketConfig};
use crate::safety::GuardedTransport;
use crate::transport::{ActuatorKind, PhaseSensorKind, TetherError, TetherTransport, TuneVector};

/// Hard default sweep budget ceiling for per-body system ID (`< 30` sweeps).
pub const MAX_SYSID_SWEEPS: usize = 29;

/// Identity stamp binding a [`BodyCalibration`] to a specific body + attached lens.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalibrationStamp {
    pub schema: String,
    pub camera_id: String,
    pub body_serial: String,
    pub lens_id: String,
    pub firmware_version: String,
    pub calibration_generation: u32,
}

impl CalibrationStamp {
    /// Verifies that this calibration still matches the connected body and mounted lens.
    pub fn validate_against<T: TetherTransport>(
        &self,
        transport: &GuardedTransport<T>,
    ) -> Result<(), TetherError> {
        let caps = transport.caps();
        if self.camera_id != caps.camera_id || self.body_serial != caps.body_serial {
            return Err(TetherError::InvalidArgument(format!(
                "calibration stamped for `{}/{}` cannot be applied to `{}/{}`",
                self.camera_id, self.body_serial, caps.camera_id, caps.body_serial
            )));
        }
        if self.lens_id != caps.lens.lens_id {
            return Err(TetherError::LensChanged {
                expected: self.lens_id.clone(),
                actual: caps.lens.lens_id.clone(),
            });
        }
        if self.calibration_generation != transport.calibration_generation() {
            return Err(TetherError::LensChanged {
                expected: format!("{}@gen{}", self.lens_id, self.calibration_generation),
                actual: format!(
                    "{}@gen{}",
                    caps.lens.lens_id,
                    transport.calibration_generation()
                ),
            });
        }
        Ok(())
    }
}

/// Phase-calibration status, explicitly distinguishing calibrated PDAF/Dual-Pixel/Quad-PD
/// bodies from CDAF-only bodies (`PhaseSensorKind::None`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseCalStatus {
    Calibrated,
    NotApplicableCdafOnly,
    InsufficientPhaseSamples,
}

/// Configuration for `< 30`-sweep per-body system ID.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SysIdConfig {
    /// Number of open-aperture bidirectional brackets (each = 2 unidirectional sweeps).
    pub open_aperture_brackets: usize,
    /// Number of stopped-down bidirectional brackets for focus-shift ID (each = 2 sweeps).
    pub stopped_down_brackets: usize,
    /// Aperture stops down from `min_f_number` for focus-shift measurement (default `2.0`).
    pub focus_shift_stops: f64,
    /// Number of stationary dark/low-signal noise snapshots (0 actuator sweeps).
    pub noise_frames: usize,
    /// Half-span of each bracket around approximate focus center (`steps`).
    pub half_span_steps: i32,
    /// Step stride within each bracket (`steps`).
    pub stride_steps: i32,
    /// Hard unidirectional sweep ceiling (must be `< 30`).
    pub max_sweeps: usize,
    /// Optional per-bracket target centers (`steps`); auto-placed across stroke if empty.
    pub center_hints_steps: Vec<i32>,
}

impl Default for SysIdConfig {
    fn default() -> Self {
        Self {
            open_aperture_brackets: 5,
            stopped_down_brackets: 3,
            focus_shift_stops: 2.0,
            noise_frames: 24,
            half_span_steps: 36,
            stride_steps: 3,
            max_sweeps: 24,
            center_hints_steps: Vec::new(),
        }
    }
}

/// Identified per-body + per-lens physical parameters and uncertainty diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyCalibration {
    pub stamp: CalibrationStamp,
    pub phase_kind: PhaseSensorKind,
    pub actuator_kind: ActuatorKind,
    pub phase_status: PhaseCalStatus,
    /// Identified directional backlash (`steps`, `>= 0.0`).
    pub backlash_steps: f64,
    /// Standard error of `backlash_steps` across accepted brackets (`steps`).
    pub backlash_se_steps: f64,
    /// Whether anti-backlash reversal is omitted (`true` for `< 0.9`-step VCM/linear).
    pub low_lash_skip_reversal: bool,
    /// Identified phase slope `d(disparity_px)/d(step)` (`None` on CDAF-only).
    pub phase_slope_px_per_step: Option<f64>,
    /// Multiplicative phase sensitivity ratio `slope / nominal_slope` (`None` on CDAF-only).
    pub phase_gain_scale: Option<f64>,
    /// Identified phase-to-image zero-point offset (`steps`; at `p = p*_dir`,
    /// `disparity_px = -slope * zero_point_steps`; `None` on CDAF-only).
    pub zero_point_steps: Option<f64>,
    /// Phase linear-fit residual RMSE in steps (`None` on CDAF-only).
    pub phase_fit_rmse_steps: Option<f64>,
    /// Number of unsaturated phase samples used in regression (`0` on CDAF-only).
    pub phase_sample_count: usize,
    /// Identified spherical-aberration focus shift (`steps / stop`, `dp* / d(stops)`).
    pub focus_shift_steps_per_stop: f64,
    /// Identified input-referred sensor read-noise multiplier (`1.0` = nominal).
    pub read_noise_scale: f64,
    /// Total unidirectional bracket sweeps executed (guaranteed `< 30`).
    pub sweeps_used: usize,
    /// Number of brackets rejected for scene motion (retried within `max_sweeps`).
    pub rejected_motion_brackets: usize,
    /// Mechanical shutter actuations consumed (`0` under default 0-wear LV).
    pub shutter_actuations: u32,
}

impl BodyCalibration {
    /// Converts identified physical parameters into a closed-loop [`TuneVector`]
    /// tailored to the camera's phase architecture and actuator class.
    pub fn to_tune_vector(&self, stroke_steps: f64) -> TuneVector {
        let phase_gain_corr = match self.phase_gain_scale {
            Some(g) if g.is_finite() && g > 0.25 => 1.0 / g,
            _ => 1.0,
        };
        let zero_point_steps = self.zero_point_steps.unwrap_or(0.0);
        let default_fine = if self.phase_kind.has_phase() {
            if self.low_lash_skip_reversal {
                1.5
            } else {
                2.5
            }
        } else {
            // Pure CDAF scales fine bracket step with read noise.
            (3.2 * self.read_noise_scale.sqrt()).clamp(2.0, 9.0)
        };
        let damping = if self.phase_kind.has_phase() {
            if self.low_lash_skip_reversal {
                0.98
            } else {
                0.94
            }
        } else {
            0.88
        };
        TuneVector {
            phase_gain_corr,
            zero_point_steps,
            backlash_steps: self.backlash_steps.max(0.0),
            focus_shift_steps_per_stop: self.focus_shift_steps_per_stop,
            noise_scale: self.read_noise_scale.clamp(0.4, 3.5),
            damping,
            slew_fraction: 0.96,
            fine_step_steps: default_fine,
            conf_threshold: (0.22 * self.read_noise_scale.sqrt()).clamp(0.10, 0.55),
        }
        .clamped(48.0, stroke_steps.max(100.0))
    }
}

/// Runs `< 30`-sweep per-body system identification through [`GuardedTransport`].
pub fn identify_body<T: TetherTransport>(
    transport: &mut GuardedTransport<T>,
    cfg: &SysIdConfig,
    mut scene_hook: impl FnMut(&mut GuardedTransport<T>, usize, bool) -> Result<i32, TetherError>,
) -> Result<BodyCalibration, TetherError> {
    if cfg.max_sweeps == 0 || cfg.max_sweeps > MAX_SYSID_SWEEPS {
        return Err(TetherError::InvalidArgument(format!(
            "sys-ID max_sweeps {} must be in 1..={MAX_SYSID_SWEEPS} (< 30 sweeps)",
            cfg.max_sweeps
        )));
    }
    if cfg.open_aperture_brackets < 2 {
        return Err(TetherError::InvalidArgument(
            "sys-ID needs >= 2 open_aperture_brackets".to_string(),
        ));
    }
    if cfg.stride_steps <= 0 || cfg.half_span_steps < cfg.stride_steps * 3 {
        return Err(TetherError::InvalidArgument(
            "sys-ID half_span_steps must be >= 3 * stride_steps".to_string(),
        ));
    }

    let caps = transport.caps().clone();
    let lim = transport.limits().clone();
    let shutter_before = transport.audit().shutter_actuations;
    let f_open = caps.lens.min_f_number;
    // Standard photographic full f-stops: `stops = 2 * log2(f / f_open)` (so +2.0 EV stops
    // from f/2.8 is f/5.6 = f_open * 2^(stops / 2), not f/11.2).
    let f_stopped = (f_open * 2.0_f64.powf(0.5 * cfg.focus_shift_stops.max(0.5)))
        .clamp(f_open, caps.lens.max_f_number);
    let actual_stops = 2.0 * (f_stopped / f_open).log2();
    let preload = ((caps.lens.nominal_backlash_steps.ceil() as i32) + 10).clamp(10, 48);
    let sps = lim.max_velocity_sps;

    let mut sweeps_used = 0usize;
    let mut rejected_motion = 0usize;
    let mut backlash_samples: Vec<f64> = Vec::new();
    // Linear-regime phase pairs: (x = commanded_pos - peak_dir, y = disparity_px, weight)
    let mut phase_pairs: Vec<(f64, f64, f64)> = Vec::new();
    let mut open_peaks_by_idx: Vec<(usize, f64)> = Vec::new();
    let mut shift_deltas: Vec<f64> = Vec::new();

    // 1. Open-aperture bidirectional focus brackets (backlash + phase slope + zero-point).
    let mut target_i = 0usize;
    while open_peaks_by_idx.len() < cfg.open_aperture_brackets && sweeps_used + 2 <= cfg.max_sweeps
    {
        let center_hint = if let Some(&c) = cfg.center_hints_steps.get(target_i) {
            let _ = scene_hook(transport, target_i, false)?;
            c
        } else {
            scene_hook(transport, target_i, false)?
        };
        let (start, end) = clamp_window(
            center_hint,
            cfg.half_span_steps,
            lim.pos_min_steps,
            lim.pos_max_steps,
            preload,
        );
        let mut bcfg = BracketConfig::zero_wear(
            format!("sysid_open_{target_i}"),
            start,
            end,
            cfg.stride_steps,
            preload,
            sps,
        );
        bcfg.f_number = Some(f_open);

        sweeps_used += 2;
        match run_focus_bracket(transport, &bcfg) {
            Ok(res) => {
                backlash_samples.push(res.signed_backlash_steps);
                // Physical peak approached from reverse (zero-lash side) is `reverse_fit.peak_steps`;
                // consensus midpoint `0.5*(p*_+ + p*_-)` cuts peak noise by sqrt(2).
                open_peaks_by_idx.push((target_i, res.consensus_midpoint_steps));
                if caps.phase_kind.has_phase() {
                    collect_linear_phase_pairs(
                        &res.forward_samples,
                        res.forward_fit.peak_steps,
                        f64::from(cfg.half_span_steps) * 0.78,
                        &mut phase_pairs,
                    );
                    collect_linear_phase_pairs(
                        &res.reverse_samples,
                        res.reverse_fit.peak_steps,
                        f64::from(cfg.half_span_steps) * 0.78,
                        &mut phase_pairs,
                    );
                }
                target_i += 1;
            }
            Err(TetherError::SceneMotionRejected { .. }) => {
                rejected_motion += 1;
                target_i += 1;
            }
            Err(e) => return Err(e),
        }
    }

    if backlash_samples.is_empty() {
        return Err(TetherError::SceneMotionRejected {
            reason: "all open-aperture sys-ID brackets were rejected for scene motion".to_string(),
        });
    }

    // 2. Stopped-down paired brackets on identical stationary scenes -> aperture focus shift.
    if actual_stops > 0.25 && cfg.stopped_down_brackets > 0 {
        for &(scene_idx, open_mid) in open_peaks_by_idx.iter().take(cfg.stopped_down_brackets) {
            if sweeps_used + 2 > cfg.max_sweeps {
                break;
            }
            let _ = scene_hook(transport, scene_idx, true)?;
            // Slightly wider bracket because HWHM grows with f_number.
            let wider_half = ((f64::from(cfg.half_span_steps) * 1.35).round() as i32)
                .min((lim.pos_max_steps - lim.pos_min_steps) / 3);
            let (start, end) = clamp_window(
                open_mid.round() as i32,
                wider_half.max(cfg.half_span_steps),
                lim.pos_min_steps,
                lim.pos_max_steps,
                preload,
            );
            let mut bcfg = BracketConfig::zero_wear(
                format!("sysid_stopped_{scene_idx}"),
                start,
                end,
                cfg.stride_steps,
                preload,
                sps,
            );
            bcfg.f_number = Some(f_stopped);
            sweeps_used += 2;
            match run_focus_bracket(transport, &bcfg) {
                Ok(res) => {
                    backlash_samples.push(res.signed_backlash_steps);
                    shift_deltas.push((res.consensus_midpoint_steps - open_mid) / actual_stops);
                }
                Err(TetherError::SceneMotionRejected { .. }) => {
                    rejected_motion += 1;
                }
                Err(e) => return Err(e),
            }
        }
        // Restore open aperture after stopped-down characterization.
        let _ = transport.set_aperture(f_open)?;
    }

    // 3. Sensor read-noise scale identification from stationary dark-gated LV captures
    //    (0 actuator sweeps, 0 mechanical shutter actuations).
    let read_noise_scale = estimate_read_noise_scale(
        transport,
        f_stopped,
        cfg.noise_frames.max(4),
        caps.nominal_read_noise_e,
    )?;
    let _ = transport.set_aperture(f_open)?;

    // 4. Aggregate robust trimmed/weighted estimates.
    let (backlash_raw, backlash_se) = trimmed_mean_and_se(&backlash_samples);
    let backlash_steps = backlash_raw.max(0.0);
    let low_lash_skip_reversal = matches!(
        caps.lens.actuator,
        ActuatorKind::Vcm | ActuatorKind::Linear | ActuatorKind::Piezo
    ) && backlash_steps < 0.95;

    let (
        phase_status,
        phase_slope_px_per_step,
        phase_gain_scale,
        zero_point_steps,
        phase_fit_rmse_steps,
    ) = if !caps.phase_kind.has_phase() {
        (
            PhaseCalStatus::NotApplicableCdafOnly,
            None,
            None,
            None,
            None,
        )
    } else if phase_pairs.len() < 8 {
        (
            PhaseCalStatus::InsufficientPhaseSamples,
            None,
            None,
            None,
            None,
        )
    } else {
        // Model: disparity_px = slope * ((p - p*_dir) - zero_point_steps)
        //      = slope * x + intercept, so zero_point_steps = -intercept / slope.
        // (Convention: positive zero_point_steps means phase reads zero at `p = p* + zp`.)
        let (slope, intercept, rmse_px) = huber_weighted_line_fit(&phase_pairs);
        if !slope.is_finite() || slope.abs() < 1e-5 {
            (
                PhaseCalStatus::InsufficientPhaseSamples,
                None,
                None,
                None,
                None,
            )
        } else {
            let gain = if caps.nominal_phase_slope_px_per_step.abs() > 1e-9 {
                slope / caps.nominal_phase_slope_px_per_step
            } else {
                1.0
            };
            let zp = -intercept / slope;
            let rmse_steps = rmse_px / slope.abs();
            (
                PhaseCalStatus::Calibrated,
                Some(slope),
                Some(gain),
                Some(zp),
                Some(rmse_steps),
            )
        }
    };

    let focus_shift_steps_per_stop = if shift_deltas.is_empty() {
        0.0
    } else {
        trimmed_mean_and_se(&shift_deltas).0
    };

    let shutter_used = transport
        .audit()
        .shutter_actuations
        .saturating_sub(shutter_before);

    Ok(BodyCalibration {
        stamp: CalibrationStamp {
            schema: "af_hil_body_cal_v1".to_string(),
            camera_id: caps.camera_id,
            body_serial: caps.body_serial,
            lens_id: caps.lens.lens_id,
            firmware_version: caps.firmware_version,
            calibration_generation: transport.calibration_generation(),
        },
        phase_kind: caps.phase_kind,
        actuator_kind: caps.lens.actuator,
        phase_status,
        backlash_steps,
        backlash_se_steps: backlash_se,
        low_lash_skip_reversal,
        phase_slope_px_per_step,
        phase_gain_scale,
        zero_point_steps,
        phase_fit_rmse_steps,
        phase_sample_count: phase_pairs.len(),
        focus_shift_steps_per_stop,
        read_noise_scale,
        sweeps_used,
        rejected_motion_brackets: rejected_motion,
        shutter_actuations: shutter_used,
    })
}

fn clamp_window(center: i32, half: i32, lo: i32, hi: i32, preload: i32) -> (i32, i32) {
    let inner_lo = (lo + preload).min(hi - 16);
    let inner_hi = (hi - preload).max(inner_lo + 16);
    let mut start = center.saturating_sub(half);
    let mut end = center.saturating_add(half);
    if start < inner_lo {
        end = (end + (inner_lo - start)).min(inner_hi);
        start = inner_lo;
    }
    if end > inner_hi {
        start = (start - (end - inner_hi)).max(inner_lo);
        end = inner_hi;
    }
    (start.max(lo), end.min(hi))
}

fn collect_linear_phase_pairs(
    samples: &[crate::transport::LiveSnapshot],
    peak_steps: f64,
    max_abs_defocus_steps: f64,
    out: &mut Vec<(f64, f64, f64)>,
) {
    for snap in samples {
        let Some(pd) = &snap.phase else {
            continue;
        };
        if !pd.disparity_px.is_finite()
            || !pd.confidence.is_finite()
            || pd.confidence < 0.20
            || pd.saturated_frac > 0.25
        {
            continue;
        }
        let x = f64::from(snap.commanded_pos_steps) - peak_steps;
        if x.abs() <= max_abs_defocus_steps {
            let w = pd.confidence * pd.confidence;
            out.push((x, pd.disparity_px, w));
        }
    }
}

/// Iteratively reweighted Huber linear regression `y = slope * x + intercept`.
fn huber_weighted_line_fit(pts: &[(f64, f64, f64)]) -> (f64, f64, f64) {
    let mut weights: Vec<f64> = pts.iter().map(|p| p.2.max(1e-6)).collect();
    let mut slope = 0.0_f64;
    let mut intercept = 0.0_f64;

    for iter in 0..8 {
        let mut sw = 0.0;
        let mut sx = 0.0;
        let mut sy = 0.0;
        for (p, &w) in pts.iter().zip(weights.iter()) {
            sw += w;
            sx += w * p.0;
            sy += w * p.1;
        }
        if sw < 1e-12 {
            break;
        }
        let mx = sx / sw;
        let my = sy / sw;
        let mut sxx = 0.0;
        let mut sxy = 0.0;
        for (p, &w) in pts.iter().zip(weights.iter()) {
            let dx = p.0 - mx;
            sxx += w * dx * dx;
            sxy += w * dx * (p.1 - my);
        }
        if sxx < 1e-12 {
            break;
        }
        slope = sxy / sxx;
        intercept = my - slope * mx;

        if iter < 7 {
            let mut abs_res: Vec<f64> = pts
                .iter()
                .map(|p| (p.1 - (slope * p.0 + intercept)).abs())
                .collect();
            abs_res.sort_by(|a, b| a.total_cmp(b));
            let mad = abs_res[abs_res.len() / 2] * 1.4826;
            let delta = (1.5 * mad).max(1e-4);
            for (i, p) in pts.iter().enumerate() {
                let r = (p.1 - (slope * p.0 + intercept)).abs();
                let huber = if r <= delta { 1.0 } else { delta / r };
                weights[i] = p.2.max(1e-6) * huber;
            }
        }
    }

    let mut sw = 0.0;
    let mut sr2 = 0.0;
    for p in pts {
        let r = p.1 - (slope * p.0 + intercept);
        let w = p.2.max(1e-6);
        sw += w;
        sr2 += w * r * r;
    }
    let rmse = if sw > 0.0 { (sr2 / sw).sqrt() } else { 0.0 };
    (slope, intercept, rmse)
}

fn estimate_read_noise_scale<T: TetherTransport>(
    transport: &mut GuardedTransport<T>,
    stopped_f: f64,
    n_frames: usize,
    nominal_read_e: f64,
) -> Result<f64, TetherError> {
    // Stop down to minimize photon shot fraction so `noise_sigma_adu` is read-noise dominated,
    // then subtract the modeled Poisson shot variance `shot_var = mean_luma * shot_k` using
    // the camera's normalized ADU-per-electron gain `1.0` (`sigma_tot^2 = (s * sigma_read0)^2 + shot_var`).
    let _ = transport.set_aperture(stopped_f)?;
    let nom_e = nominal_read_e.max(0.25);
    let mut estimates = Vec::with_capacity(n_frames);
    for _ in 0..n_frames {
        let snap = transport.capture_snapshot()?;
        let lv = &snap.live_view;
        if !lv.noise_sigma_adu.is_finite() || lv.noise_sigma_adu <= 0.0 {
            continue;
        }
        // Conversion normalized so 1.0 ADU == 1.0 e- at ISO 100 (`gain = iso / 100`),
        // and shot variance in e-^2 is `mean_luma * 4.0` in stopped-down shadow ROI.
        let iso_gain = (f64::from(lv.gain_iso.max(50)) / 100.0).max(0.5);
        let sigma_e = lv.noise_sigma_adu / iso_gain;
        let shot_var_e2 = (lv.mean_luma.clamp(0.0, 1.0)) * 4.0;
        let read_var_e2 = (sigma_e * sigma_e - shot_var_e2).max(0.04 * nom_e * nom_e);
        estimates.push((read_var_e2.sqrt() / nom_e).clamp(0.35, 4.0));
    }
    if estimates.is_empty() {
        return Ok(1.0);
    }
    Ok(trimmed_mean_and_se(&estimates).0)
}

fn trimmed_mean_and_se(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    if vals.len() <= 2 {
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / vals.len() as f64;
        return (mean, (var / vals.len() as f64).sqrt());
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let trim = if sorted.len() >= 6 { 1 } else { 0 };
    let slice = &sorted[trim..sorted.len() - trim];
    let n = slice.len() as f64;
    let mean = slice.iter().sum::<f64>() / n;
    let var = if slice.len() > 1 {
        slice.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    (mean, (var / n).sqrt())
}
