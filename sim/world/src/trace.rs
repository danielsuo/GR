use gr_af_core::{
    AfCommand, AfController, AfObservation, AfStatus, CdafSample, ControllerContext, MotorDir,
    PdafZoneSample,
};
use gr_fw::{CameraModel, CameraSpec};
use gr_sim_camera::{LeadscrewPlant, PlantConfig};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, Write};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum TraceError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSONL parse error on line {line}: {source}")]
    JsonLine {
        line: usize,
        #[source]
        source: serde_json::Error,
    },
    #[error("JSON serialization error: {0}")]
    JsonWrite(#[from] serde_json::Error),
    #[error("focus bracket sweep {sweep_id:?} has no valid points")]
    EmptyBracket { sweep_id: String },
    #[error("focus bracket sweep {sweep_id:?} has non-positive peak MTF50 ({peak})")]
    InvalidPeakMtf50 { sweep_id: String, peak: f64 },
}

/// JSONL telemetry record aligned with `EnableAfDebugDataSave` (`P/C/Z/O`) and `CAF_Debug`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AfTraceRecord {
    pub frame_idx: u32,
    pub timestamp_ms: f64,
    pub lens_pulse: i32,
    pub motor_dir: MotorDir,
    pub roi_norm: [f64; 2],
    pub pdaf_zones: Vec<PdafZoneSample>,
    pub cdaf_fv_hi: f64,
    pub cdaf_fv_lo: f64,
    pub cdaf_luma: f64,
    pub cdaf_noise_floor_est: f64,
    pub ev: f64,
    pub iso: u32,
    pub exposure_us: u32,
    pub frame_dt_ms: f64,
    pub gyro_rad_s: [f64; 2],
    pub aperture_f: f64,
    /// Optional `EnableAfDebugDataSave` stream tag (e.g. `"PCZO"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_mask: Option<String>,
    /// Optional `CAF_Debug DispCurrentState` label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caf_state: Option<String>,
}

impl AfTraceRecord {
    pub fn from_observation(frame_idx: u32, obs: &AfObservation) -> Self {
        Self {
            frame_idx,
            timestamp_ms: obs.timestamp_ms,
            lens_pulse: obs.commanded_pulse,
            motor_dir: obs.motor_dir,
            roi_norm: obs.roi_norm,
            pdaf_zones: obs.pdaf_zones.clone(),
            cdaf_fv_hi: obs.cdaf.fv_hi,
            cdaf_fv_lo: obs.cdaf.fv_lo,
            cdaf_luma: obs.cdaf.luma,
            cdaf_noise_floor_est: obs.cdaf.noise_floor_est,
            ev: obs.ev,
            iso: obs.iso,
            exposure_us: obs.exposure_us,
            frame_dt_ms: obs.frame_dt_ms,
            gyro_rad_s: obs.gyro_rad_s,
            aperture_f: obs.aperture_f,
            stream_mask: None,
            caf_state: None,
        }
    }

    pub fn to_observation(&self) -> AfObservation {
        AfObservation {
            timestamp_ms: self.timestamp_ms,
            commanded_pulse: self.lens_pulse,
            motor_dir: self.motor_dir,
            roi_norm: self.roi_norm,
            pdaf_zones: self.pdaf_zones.clone(),
            cdaf: CdafSample {
                fv_hi: self.cdaf_fv_hi,
                fv_lo: self.cdaf_fv_lo,
                luma: self.cdaf_luma,
                noise_floor_est: self.cdaf_noise_floor_est,
                detail: None,
            },
            ev: self.ev,
            iso: self.iso,
            exposure_us: self.exposure_us,
            frame_dt_ms: self.frame_dt_ms,
            coadded_frames: 1,
            gyro_rad_s: self.gyro_rad_s,
            aperture_f: self.aperture_f,
            subject_hint: None,
        }
    }
}

/// One stop in a real-camera or rendered 2D focus-bracket sweep pairing a pulse
/// position with measured foreground-ROI DNG MTF50 and `EnableAfDebugDataSave`/`CAF_Debug` data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DngBracketPoint {
    pub pulse: i32,
    pub approach_dir: MotorDir,
    pub dng_mtf50_cy_px: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dng_ref: Option<String>,
    pub telemetry: AfTraceRecord,
}

/// Complete JSONL-serializable focus-bracket sweep for 2D split-pupil renders and real DNGs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DngBracketSweep {
    pub sweep_id: String,
    pub model: CameraModel,
    pub aperture_f: f64,
    pub macro_mode: bool,
    pub snap_distance_m: f64,
    /// Optional known subject distance in meters (enables `um_per_pulse` calibration).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject_distance_m: Option<f64>,
    pub points: Vec<DngBracketPoint>,
}

/// Pluggable focus-bracket replay seam consumed by [`replay_bracket`].
///
/// Implemented by [`DngBracketSweep`] for real-camera DNG brackets and directly implementable
/// by a real-photo + depth-map 2D split-pupil renderer without trait churn.
pub trait FocusBracketReplay {
    fn camera_spec(&self) -> CameraSpec;
    fn aperture_f(&self) -> f64;
    fn macro_mode(&self) -> bool;
    fn snap_distance_m(&self) -> f64;
    fn peak_pulse(&self) -> i32;
    fn peak_mtf50_cy_px(&self) -> f64;
    fn mtf50_at_optical_pulse(&self, optical_pulse: i32) -> f64;
    fn sample_at_optical_pulse(
        &self,
        optical_pulse: i32,
        plant: &LeadscrewPlant,
        coadded_frames: u8,
    ) -> AfObservation;
}

impl DngBracketSweep {
    pub fn validate(&self) -> Result<(), TraceError> {
        if self.points.is_empty() {
            return Err(TraceError::EmptyBracket {
                sweep_id: self.sweep_id.clone(),
            });
        }
        let peak = self.peak_mtf50_cy_px();
        if !peak.is_finite() || peak <= 0.0 {
            return Err(TraceError::InvalidPeakMtf50 {
                sweep_id: self.sweep_id.clone(),
                peak,
            });
        }
        Ok(())
    }

    /// Returns canonical `Near`-approach points sorted by pulse (falling back to all points if
    /// the sweep contains only `Far`-approach captures).
    fn canonical_sorted(&self) -> Vec<&DngBracketPoint> {
        let mut pts: Vec<&DngBracketPoint> = self
            .points
            .iter()
            .filter(|p| p.approach_dir == MotorDir::Near)
            .collect();
        if pts.is_empty() {
            pts = self.points.iter().collect();
        }
        pts.sort_by_key(|p| p.pulse);
        pts
    }
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

impl FocusBracketReplay for DngBracketSweep {
    fn camera_spec(&self) -> CameraSpec {
        self.model.spec()
    }

    fn aperture_f(&self) -> f64 {
        self.aperture_f
    }

    fn macro_mode(&self) -> bool {
        self.macro_mode
    }

    fn snap_distance_m(&self) -> f64 {
        self.snap_distance_m
    }

    fn peak_pulse(&self) -> i32 {
        self.canonical_sorted()
            .into_iter()
            .max_by(|a, b| a.dng_mtf50_cy_px.total_cmp(&b.dng_mtf50_cy_px))
            .map_or(0, |p| p.pulse)
    }

    fn peak_mtf50_cy_px(&self) -> f64 {
        self.canonical_sorted()
            .into_iter()
            .map(|p| p.dng_mtf50_cy_px)
            .fold(0.0_f64, f64::max)
    }

    fn mtf50_at_optical_pulse(&self, optical_pulse: i32) -> f64 {
        let pts = self.canonical_sorted();
        let Some(first) = pts.first() else {
            return 0.0;
        };
        if optical_pulse <= first.pulse {
            return first.dng_mtf50_cy_px;
        }
        for w in pts.windows(2) {
            if optical_pulse <= w[1].pulse {
                let span = (w[1].pulse - w[0].pulse).max(1) as f64;
                let t = ((optical_pulse - w[0].pulse) as f64) / span;
                return lerp(w[0].dng_mtf50_cy_px, w[1].dng_mtf50_cy_px, t);
            }
        }
        pts.last().map_or(0.0, |p| p.dng_mtf50_cy_px)
    }

    fn sample_at_optical_pulse(
        &self,
        optical_pulse: i32,
        plant: &LeadscrewPlant,
        coadded_frames: u8,
    ) -> AfObservation {
        let pts = self.canonical_sorted();
        let nearest = pts
            .iter()
            .min_by_key(|p| p.pulse.abs_diff(optical_pulse))
            .expect("DngBracketSweep::validate must be called before replay");
        let mut obs = nearest.telemetry.to_observation();
        // Interpolate CDAF and PDAF defocus smoothly between bracketing stops when available.
        for w in pts.windows(2) {
            if w[0].pulse <= optical_pulse && optical_pulse <= w[1].pulse && w[1].pulse > w[0].pulse
            {
                let t = (f64::from(optical_pulse) - f64::from(w[0].pulse))
                    / (f64::from(w[1].pulse) - f64::from(w[0].pulse));
                obs.cdaf.fv_hi = lerp(w[0].telemetry.cdaf_fv_hi, w[1].telemetry.cdaf_fv_hi, t);
                obs.cdaf.fv_lo = lerp(w[0].telemetry.cdaf_fv_lo, w[1].telemetry.cdaf_fv_lo, t);
                if obs.pdaf_zones.len() == w[0].telemetry.pdaf_zones.len()
                    && w[0].telemetry.pdaf_zones.len() == w[1].telemetry.pdaf_zones.len()
                {
                    for (i, z) in obs.pdaf_zones.iter_mut().enumerate() {
                        z.phase_defocus_um = lerp(
                            w[0].telemetry.pdaf_zones[i].phase_defocus_um,
                            w[1].telemetry.pdaf_zones[i].phase_defocus_um,
                            t,
                        );
                    }
                }
                break;
            }
        }
        obs.timestamp_ms = plant.time_ms();
        obs.commanded_pulse = plant.motor_pulse();
        obs.motor_dir = plant.dir();
        obs.coadded_frames = coadded_frames.clamp(1, 8);
        obs
    }
}

/// Calibration parameters extracted from a [`DngBracketSweep`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BracketCalibration {
    pub peak_pulse_near: Option<i32>,
    pub peak_pulse_far: Option<i32>,
    pub peak_mtf50_cy_px: f64,
    /// Estimated deadband backlash `peak_pulse_near - peak_pulse_far` when both passes exist.
    pub estimated_backlash_pulses: Option<i32>,
    /// Estimated `um_per_pulse` when `subject_distance_m` is known and `peak_pulse_near > 0`.
    pub estimated_um_per_pulse: Option<f64>,
}

pub fn calibrate_from_bracket(sweep: &DngBracketSweep) -> Result<BracketCalibration, TraceError> {
    sweep.validate()?;
    let peak_for = |dir: MotorDir| {
        sweep
            .points
            .iter()
            .filter(|p| p.approach_dir == dir)
            .max_by(|a, b| a.dng_mtf50_cy_px.total_cmp(&b.dng_mtf50_cy_px))
            .map(|p| p.pulse)
    };
    let peak_near = peak_for(MotorDir::Near);
    let peak_far = peak_for(MotorDir::Far);
    let estimated_backlash_pulses = match (peak_near, peak_far) {
        (Some(n), Some(f)) => Some(n - f),
        _ => None,
    };
    let estimated_um_per_pulse = match (peak_near, sweep.subject_distance_m) {
        (Some(n), Some(d)) if n > 0 && d.is_finite() => {
            Some(sweep.model.spec().optics.extension_um(d) / f64::from(n))
        }
        _ => None,
    };
    Ok(BracketCalibration {
        peak_pulse_near: peak_near,
        peak_pulse_far: peak_far,
        peak_mtf50_cy_px: sweep.peak_mtf50_cy_px(),
        estimated_backlash_pulses,
        estimated_um_per_pulse,
    })
}

/// Outcome of driving an [`AfController`] closed-loop over a [`FocusBracketReplay`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BracketReplayOutcome {
    pub status: AfStatus,
    pub final_optical_pulse: i32,
    pub peak_pulse: i32,
    pub mtf50_cy_px: f64,
    pub mtf50_ratio: f64,
    pub time_to_lock_ms: f64,
    pub reversals: u32,
    pub total_pulses: u64,
    pub safety_ok: bool,
}

/// Drives `controller` closed-loop through a [`LeadscrewPlant`] backed by `bracket`.
pub fn replay_bracket(
    bracket: &dyn FocusBracketReplay,
    controller: &mut dyn AfController,
    plant_cfg: PlantConfig,
    initial_optical_pulse: i32,
    initial_dir: MotorDir,
) -> BracketReplayOutcome {
    let spec = bracket.camera_spec();
    let mut plant = LeadscrewPlant::new(plant_cfg, initial_optical_pulse, initial_dir);
    let ctx = ControllerContext {
        profile: *gr_sim_camera::profile_for_model(spec.model),
        um_per_pulse: plant_cfg.um_per_pulse,
        aperture_f: bracket.aperture_f(),
        snap_distance_m: bracket.snap_distance_m(),
        macro_mode: bracket.macro_mode(),
        shutter_lag_ms: 45.0,
        operating_knob: None,
    };
    controller.reset(&ctx);

    let mut obs = bracket.sample_at_optical_pulse(plant.optical_pulse(), &plant, 1);
    let dt = obs.frame_dt_ms.max(1.0);
    plant.advance_time_ms(dt);
    obs.timestamp_ms = plant.time_ms();

    let mut status = AfStatus::Failed;
    for _ in 0..96 {
        match controller.step(&obs) {
            AfCommand::MoveTo {
                target_pulse,
                max_pps,
                flyby,
            } => {
                plant.move_to(target_pulse, max_pps, flyby);
                plant.advance_time_ms(dt);
                obs = bracket.sample_at_optical_pulse(plant.optical_pulse(), &plant, 1);
            }
            AfCommand::MoveVia {
                via_pulse,
                target_pulse,
                max_pps,
            } => {
                plant.move_to(via_pulse, max_pps, true);
                plant.move_to(target_pulse, max_pps, false);
                plant.advance_time_ms(dt);
                obs = bracket.sample_at_optical_pulse(plant.optical_pulse(), &plant, 1);
            }
            AfCommand::Capture { frames } => {
                let k = frames.clamp(1, 8);
                plant.advance_time_ms(f64::from(k) * dt);
                obs = bracket.sample_at_optical_pulse(plant.optical_pulse(), &plant, k);
            }
            AfCommand::Finish(s) => {
                status = s;
                break;
            }
            AfCommand::MoveAndFinish {
                via_pulse,
                target_pulse,
                max_pps,
                status: s,
            } => {
                if let Some(via) = via_pulse {
                    plant.move_to(via, max_pps, true);
                }
                plant.move_to(target_pulse, max_pps, false);
                status = s;
                break;
            }
        }
    }

    let mtf50 = bracket.mtf50_at_optical_pulse(plant.optical_pulse());
    let peak_mtf = bracket.peak_mtf50_cy_px().max(1e-12);
    BracketReplayOutcome {
        status,
        final_optical_pulse: plant.optical_pulse(),
        peak_pulse: bracket.peak_pulse(),
        mtf50_cy_px: mtf50,
        mtf50_ratio: (mtf50 / peak_mtf).clamp(0.0, 1.0),
        time_to_lock_ms: plant.time_ms(),
        reversals: plant.reversals(),
        total_pulses: plant.total_pulses(),
        safety_ok: plant.verify_invariants().is_ok(),
    }
}

/// One open-loop command emitted while replaying a recorded [`AfTraceRecord`] sequence.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TraceReplayStep {
    pub frame_idx: u32,
    pub timestamp_ms: f64,
    pub command: AfCommand,
}

/// Replays recorded [`AfTraceRecord`] frames open-loop through `controller` until completion.
pub fn replay_trace(
    ctx: &ControllerContext,
    records: &[AfTraceRecord],
    controller: &mut dyn AfController,
) -> Vec<TraceReplayStep> {
    controller.reset(ctx);
    let mut steps = Vec::with_capacity(records.len());
    for rec in records {
        let obs = rec.to_observation();
        if rec.timestamp_ms < 0.0 {
            controller.observe_preview(&obs);
            continue;
        }
        let command = controller.step(&obs);
        steps.push(TraceReplayStep {
            frame_idx: rec.frame_idx,
            timestamp_ms: rec.timestamp_ms,
            command,
        });
        if matches!(
            command,
            AfCommand::Finish(_) | AfCommand::MoveAndFinish { .. }
        ) {
            break;
        }
    }
    steps
}

/// Reads newline-delimited JSON records (skipping blank lines), reporting 1-based line numbers.
pub fn read_jsonl<T: DeserializeOwned>(reader: impl BufRead) -> Result<Vec<T>, TraceError> {
    let mut out = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item = serde_json::from_str(trimmed).map_err(|source| TraceError::JsonLine {
            line: idx + 1,
            source,
        })?;
        out.push(item);
    }
    Ok(out)
}

/// Writes records as newline-delimited JSON.
pub fn write_jsonl<T: Serialize>(mut writer: impl Write, items: &[T]) -> Result<(), TraceError> {
    for item in items {
        serde_json::to_writer(&mut writer, item)?;
        writer.write_all(b"\n")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gr_af_core::{HybridAfController, HybridAfParams};
    use std::io::Cursor;

    fn make_point(
        pulse: i32,
        dir: MotorDir,
        peak_opt: i32,
        um_pp: f64,
        lash: i32,
    ) -> DngBracketPoint {
        let opt = if dir == MotorDir::Near {
            pulse
        } else {
            pulse + lash
        };
        let err_um = f64::from(opt - peak_opt) * um_pp;
        let mtf = 0.30 * (-0.5 * (err_um / 35.0).powi(2)).exp();
        let fv_hi = 3.0 + 100.0 * (-0.5 * (err_um / 38.0).powi(2)).exp();
        let fv_lo = 3.0 + 100.0 * (-0.5 * (err_um / 140.0).powi(2)).exp();
        DngBracketPoint {
            pulse,
            approach_dir: dir,
            dng_mtf50_cy_px: mtf,
            dng_ref: Some(format!("R000{pulse:04}.DNG")),
            telemetry: AfTraceRecord {
                frame_idx: 0,
                timestamp_ms: 16.67,
                lens_pulse: pulse,
                motor_dir: dir,
                roi_norm: [0.5, 0.5],
                pdaf_zones: vec![PdafZoneSample {
                    zone_id: 0,
                    in_pdaf_region: true,
                    phase_defocus_um: -err_um,
                    confidence: 0.9,
                    contrast_l: 20.0,
                    contrast_r: 20.0,
                    sigma_um: 5.0,
                    pkr: 0.65,
                    hv_ratio: 0.8,
                    clipped_fraction: 0.0,
                    roi_weight: 1.0,
                }],
                cdaf_fv_hi: fv_hi,
                cdaf_fv_lo: fv_lo,
                cdaf_luma: 1.0,
                cdaf_noise_floor_est: 3.0,
                ev: 10.0,
                iso: 200,
                exposure_us: 4_000,
                frame_dt_ms: 16.67,
                gyro_rad_s: [0.0, 0.0],
                aperture_f: 2.8,
                stream_mask: Some("PCZO".to_owned()),
                caf_state: None,
            },
        }
    }

    #[test]
    fn dng_bracket_jsonl_roundtrip_calibration_and_closed_loop_replay() {
        let spec = CameraModel::Kb588.spec();
        let um_pp = spec.nominal_um_per_pulse();
        let peak = 20;
        let mut points = Vec::new();
        for p in (0..=40).step_by(2) {
            points.push(make_point(p, MotorDir::Near, peak, um_pp, 28));
        }
        for p in (-28..=12).step_by(2) {
            points.push(make_point(p, MotorDir::Far, peak, um_pp, 28));
        }
        let sweep = DngBracketSweep {
            sweep_id: "synth-gr3-001".to_owned(),
            model: CameraModel::Kb588,
            aperture_f: 2.8,
            macro_mode: false,
            snap_distance_m: 2.0,
            subject_distance_m: Some(1.46),
            points,
        };

        let mut buf = Vec::new();
        write_jsonl(&mut buf, std::slice::from_ref(&sweep)).unwrap();
        let decoded: Vec<DngBracketSweep> = read_jsonl(Cursor::new(&buf)).unwrap();
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0], sweep);

        let cal = calibrate_from_bracket(&decoded[0]).unwrap();
        assert_eq!(cal.peak_pulse_near, Some(20));
        assert_eq!(cal.peak_pulse_far, Some(-8));
        assert_eq!(cal.estimated_backlash_pulses, Some(28));
        assert!(cal.estimated_um_per_pulse.unwrap() > 10.0);

        let mut ctrl = HybridAfController::new(HybridAfParams::for_profile(
            gr_sim_camera::profile_for_model(spec.model),
        ));
        let out = replay_bracket(
            &decoded[0],
            &mut ctrl,
            PlantConfig::from_spec(&spec),
            34,
            MotorDir::Near,
        );
        assert_eq!(out.status, AfStatus::Locked);
        assert_eq!(out.final_optical_pulse, peak);
        assert!((out.mtf50_ratio - 1.0).abs() < 1e-9);
        assert!(out.safety_ok);

        // Open-loop AfTraceRecord JSONL replay.
        let recs: Vec<AfTraceRecord> = decoded[0]
            .points
            .iter()
            .take(3)
            .map(|p| p.telemetry.clone())
            .collect();
        let ctx = ControllerContext {
            profile: *gr_sim_camera::profile_for_model(spec.model),
            um_per_pulse: um_pp,
            aperture_f: 2.8,
            snap_distance_m: 2.0,
            macro_mode: false,
            shutter_lag_ms: 45.0,
            operating_knob: None,
        };
        let steps = replay_trace(&ctx, &recs, &mut ctrl);
        assert!(!steps.is_empty());
    }
}
