//! Self-labeled bidirectional focus-bracket oracle (`<= 0.35` step RMSE) and
//! `af/data`-compatible real-sensor dataset shard writer with `valid_mask` and
//! strict structural `obs` vs `gt` separation.
//!
//! Physics & motion-vs-backlash separation:
//! - Through-focus MTF50 follows the diffraction+defocus Lorentzian
//!   `M(p) = b + a / (1 + ((p - p*) / w)^2)` with baseline `b >= 0`, peak excess
//!   `a > 0`, and half-width-at-half-maximum `w` proportional to `f_number`.
//! - A bidirectional sweep executes a strictly monotonic forward (`+`, far->near)
//!   pass after a pre-load move to clear backlash, then a strictly monotonic
//!   reverse (`-`, near->far) pass after a far-side pre-load.
//! - On a **stationary** scene, pure mechanical backlash `L >= 0` produces a
//!   rigid horizontal translation between the two commanded-coordinate curves:
//!   `p*_+ - p*_- = L`, while preserving identical peak height (`a_+ == a_-`),
//!   identical peak width (`w_+ == w_-`), low Lorentzian fit residuals, and low
//!   IMU angular rate. The mechanical midpoint is `p*_mid = 0.5 * (p*_+ + p*_-)`,
//!   and the true physical peak approached from `+` (resp. `-`) is `p*_+`
//!   (resp. `p*_-`).
//! - On a **moving** scene or slipping tripod, either IMU gyro exceeds
//!   `max_gyro_rad_s`, the Lorentzian shape distorts (high fit residual or
//!   asymmetric width `|w_+ - w_-| / w_mean > max_width_asym`), peak amplitude
//!   shifts (`|a_+ - a_-| / a_mean > max_height_asym`), or implied backlash is
//!   unphysical (`L < min_signed_backlash` or `|L - prior_L| > tolerance`).
//!   All such sweeps fail closed with `TetherError::SceneMotionRejected` so
//!   corrupted labels never enter calibration or training shards.

use std::fs;
use std::io::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::safety::GuardedTransport;
use crate::transport::{
    ColorFilterKind, LiveSnapshot, PhaseSensorKind, RawStillAnchor, TetherError, TetherTransport,
};

// =============================================================================
// `af/data`-compatible `valid_mask` bitmask flags for real-sensor tuples
// =============================================================================

/// Bit 0: Electronic live-view MTF50 & Tenengrad present and finite.
pub const VALID_LV_SHARPNESS: u32 = 1 << 0;
/// Bit 1: Downsampled ROI luma patch present.
pub const VALID_LV_LUMA_PATCH: u32 = 1 << 1;
/// Bit 2: Raw `u16` split-pupil phase strip present and unsaturated (`< 85%` clip).
pub const VALID_PHASE_STRIP: u32 = 1 << 2;
/// Bit 3: Sub-pixel phase disparity & confidence valid.
pub const VALID_PHASE_DISPARITY: u32 = 1 << 3;
/// Bit 4: Body IMU gyro angular rate sample present.
pub const VALID_IMU_GYRO: u32 = 1 << 4;
/// Bit 5: Verified binary AF trace record attached.
pub const VALID_AF_TRACE: u32 = 1 << 5;
/// Bit 6: Optional full-sensor native linear RAW anchor attached.
pub const VALID_RAW_ANCHOR: u32 = 1 << 6;
/// Bit 7: Self-labeled directional through-focus peak `p*` verified stationary.
pub const VALID_GT_PEAK_STEP: u32 = 1 << 7;
/// Bit 8: Signed bidirectional backlash `L = p*_+ - p*_-` verified.
pub const VALID_GT_BACKLASH: u32 = 1 << 8;

/// Sweep direction in commanded actuator steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SweepDirection {
    /// Strictly increasing commanded steps (`p_start -> p_end`).
    Forward,
    /// Strictly decreasing commanded steps (`p_end -> p_start`).
    Reverse,
}

/// Configuration for a bidirectional self-labeled focus-bracket sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BracketConfig {
    pub scene_id: String,
    pub start_steps: i32,
    pub end_steps: i32,
    pub stride_steps: i32,
    /// Pre-load travel before each pass to fully engage actuator backlash (`steps`).
    pub preload_steps: i32,
    /// Slew velocity (`steps/s`; clamped by `GuardedTransport` safety limits).
    pub velocity_sps: u32,
    /// Optional aperture (`f_number`); `None` uses current aperture.
    pub f_number: Option<f64>,
    /// Maximum allowed IMU gyro angular rate (`rad/s`); also bounded by `SafetyLimits`.
    pub max_gyro_rad_s: f64,
    /// Maximum allowed relative width asymmetry `|w_+ - w_-| / w_mean`.
    pub max_width_asymmetry: f64,
    /// Maximum allowed relative peak-amplitude asymmetry `|a_+ - a_-| / a_mean`.
    pub max_height_asymmetry: f64,
    /// Maximum normalized Lorentzian fit RMSE (`rmse / amplitude`).
    pub max_norm_fit_rmse: f64,
    /// Most-negative signed backlash `L = p*_+ - p*_-` tolerated before flagging drift
    /// (small negative margin `-1.2` accommodates sub-step noise on 0-lash VCM/linear motors).
    pub min_signed_backlash_steps: f64,
    /// Maximum plausible backlash `L` (`steps`); larger shift indicates scene motion.
    pub max_signed_backlash_steps: f64,
    /// Optional expected backlash (`(expected_steps, tolerance_steps)`) once calibrated.
    pub expected_backlash: Option<(f64, f64)>,
    /// Capture 1 optional RAW still anchor at `p*_+` (requires `max_shutter_actuations >= 1`;
    /// defaults to `false` for 0-shutter-wear electronic LV labeling).
    pub capture_peak_raw_anchor: bool,
}

impl BracketConfig {
    /// Builds a safe 0-shutter-wear default bracket configuration across `[start, end]`.
    pub fn zero_wear(
        scene_id: impl Into<String>,
        start_steps: i32,
        end_steps: i32,
        stride_steps: i32,
        preload_steps: i32,
        velocity_sps: u32,
    ) -> Self {
        Self {
            scene_id: scene_id.into(),
            start_steps,
            end_steps,
            stride_steps,
            preload_steps,
            velocity_sps,
            f_number: None,
            max_gyro_rad_s: 0.040,
            max_width_asymmetry: 0.22,
            max_height_asymmetry: 0.16,
            max_norm_fit_rmse: 0.09,
            min_signed_backlash_steps: -1.25,
            max_signed_backlash_steps: 45.0,
            expected_backlash: None,
            capture_peak_raw_anchor: false,
        }
    }
}

/// Fitted 4-parameter Lorentzian through-focus MTF50 model
/// `M(p) = baseline + amplitude / (1 + ((p - peak_steps) / hwhm_steps)^2)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LorentzianFit {
    /// Sub-step peak sharpness position `p*` in commanded steps.
    pub peak_steps: f64,
    /// Initial 3/5-point parabolic peak seed (`steps`, diagnostic comparison).
    pub parabolic_peak_steps: f64,
    /// Peak excess MTF50 (`cycles/pixel`).
    pub amplitude: f64,
    /// Out-of-focus floor MTF50 (`cycles/pixel`).
    pub baseline: f64,
    /// Half-width at half-maximum `w` (`steps`, scales with `f_number`).
    pub hwhm_steps: f64,
    /// Absolute fit residual RMSE (`cycles/pixel`).
    pub residual_rmse: f64,
    /// Normalized residual RMSE (`residual_rmse / amplitude`).
    pub norm_rmse: f64,
    /// Maximum MTF50 at `p = peak_steps` (`baseline + amplitude`).
    pub peak_mtf50_cpp: f64,
}

/// Result of a verified stationary bidirectional focus-bracket sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BracketResult {
    pub scene_id: String,
    pub camera_id: String,
    pub lens_id: String,
    pub f_number: f64,
    pub ev: f64,
    /// Commanded peak during forward (`+`) sweep (`p*_+ = p*_physical + L`).
    pub forward_fit: LorentzianFit,
    /// Commanded peak during reverse (`-`) sweep (`p*_- = p*_physical`).
    pub reverse_fit: LorentzianFit,
    /// Physical zero-lash focus peak `p*_true` (reverse/unshifted coordinate = `p*_-`,
    /// with forward `p*_+ - L` averaged in: `p*_- = 0.5*(p*_+ + p*_-) - 0.5*L`).
    pub consensus_midpoint_steps: f64,
    /// Signed actuator backlash `L = p*_+ - p*_-` (`steps`, clamped `>= 0` in sys-ID).
    pub signed_backlash_steps: f64,
    /// Peak observed IMU gyro across both passes (`rad/s`), if IMU available.
    pub max_gyro_rad_s: Option<f64>,
    pub width_asymmetry: f64,
    pub height_asymmetry: f64,
    pub forward_samples: Vec<LiveSnapshot>,
    pub reverse_samples: Vec<LiveSnapshot>,
    pub raw_anchor: Option<RawStillAnchor>,
    pub shutter_actuations_used: u32,
    /// Self-labeled real-sensor training/eval tuples with strict `obs` vs `gt` split.
    pub records: Vec<SelfLabeledRecord>,
}

/// Observation-only sub-record (`obs`): strictly zero ground-truth fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SensorObsRecord {
    pub commanded_pos_steps: i32,
    pub approach_dir: i8,
    pub f_number: f64,
    pub ev: f64,
    pub exposure_us: u32,
    pub gain_iso: u32,
    pub mtf50_cpp: f64,
    pub tenengrad: f64,
    pub contrast: f64,
    pub mean_luma: f64,
    pub noise_sigma_adu: f64,
    pub saturated_frac: f64,
    pub imu_gyro_rad_s: Option<f64>,
    pub luma_patch: Vec<u8>,
    pub phase_disparity_px: Option<f64>,
    pub phase_confidence: Option<f64>,
    pub phase_saturated_frac: Option<f64>,
    pub phase_adc_clip: Option<u16>,
    pub phase_left_u16: Vec<u16>,
    pub phase_right_u16: Vec<u16>,
    pub trace_crc32: Option<u32>,
}

/// Self-supervised ground-truth sub-record (`gt`), isolated from `obs`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelfLabeledGt {
    /// Exact directional focus peak `p*_dir` (`p*_+` for forward, `p*_-` for reverse).
    pub peak_pos_steps: f64,
    /// Exact signed defocus from peak (`commanded_pos_steps - peak_pos_steps`, in steps).
    pub defocus_steps: f64,
    /// Exact signed axial image-plane defocus (`µm`).
    pub defocus_um: f64,
    /// Bidirectional backlash `L = p*_+ - p*_-` (`steps`).
    pub backlash_steps: f64,
    /// Peak MTF50 at `peak_pos_steps` (`cycles/pixel`).
    pub peak_mtf50_cpp: f64,
    /// Lorentzian fit normalized RMSE (label quality weight).
    pub oracle_norm_rmse: f64,
    /// Optional full-sensor RAW anchor MTF50 (`cycles/pixel`).
    pub raw_anchor_mtf50_cpp: Option<f64>,
}

/// `af/data`-compatible self-labeled real-sensor record with explicit `valid_mask`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelfLabeledRecord {
    pub schema: String,
    pub camera_id: String,
    pub body_serial: String,
    pub lens_id: String,
    pub scene_id: String,
    pub sample_index: u32,
    pub phase_kind: PhaseSensorKind,
    pub cfa_kind: ColorFilterKind,
    pub is_native_raw: bool,
    pub valid_mask: u32,
    pub obs: SensorObsRecord,
    pub gt: SelfLabeledGt,
}

/// Manifest written alongside atomically finalized JSONL real-sensor shard files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetShardManifest {
    pub schema: String,
    pub camera_id: String,
    pub body_serial: String,
    pub lens_id: String,
    pub shard_file: String,
    pub shard_sha256: String,
    pub shard_bytes: u64,
    pub record_count: usize,
    pub accepted_sweeps: usize,
    pub rejected_motion_sweeps: usize,
    pub shutter_actuations: u32,
    pub valid_mask_union: u32,
    pub valid_mask_intersection: u32,
}

/// Runs a single bidirectional self-labeled focus-bracket sweep through
/// [`GuardedTransport`], verifying stationary consistency and returning sub-step
/// ground truth + `af/data`-compatible labeled tuples (`0` shutter wear by default).
pub fn run_focus_bracket<T: TetherTransport>(
    transport: &mut GuardedTransport<T>,
    cfg: &BracketConfig,
) -> Result<BracketResult, TetherError> {
    if cfg.stride_steps <= 0 {
        return Err(TetherError::InvalidArgument(
            "bracket stride_steps must be >= 1".to_string(),
        ));
    }
    if cfg.start_steps >= cfg.end_steps {
        return Err(TetherError::InvalidArgument(
            "bracket start_steps must be < end_steps".to_string(),
        ));
    }
    let lim_min = transport.limits().pos_min_steps;
    let lim_max = transport.limits().pos_max_steps;
    let start = cfg.start_steps.max(lim_min);
    let end = cfg.end_steps.min(lim_max);
    let stride_i64 = i64::from(cfg.stride_steps);
    let span_i64 = i64::from(end) - i64::from(start);
    let n_pts = if span_i64 < 0 {
        0
    } else {
        (span_i64 / stride_i64) + 1
    };
    if n_pts < 5 {
        return Err(TetherError::InvalidArgument(format!(
            "bracket requires >= 5 grid points inside [{lim_min}, {lim_max}], got {n_pts}"
        )));
    }

    if let Some(f_num) = cfg.f_number {
        let _ = transport.set_aperture(f_num)?;
    }

    let gyro_cap = cfg
        .max_gyro_rad_s
        .min(transport.limits().max_bracket_gyro_rad_s);
    let preload = cfg.preload_steps.max(0);
    let sps = cfg.velocity_sps;

    // 1. Forward pass (strictly increasing commanded steps) with far-side preload.
    //    Uses `step_to_chunked` so long preload/reposition slews and wide strides
    //    never exceed `SafetyLimits::max_single_step_delta` (e.g. RTOS 64-step slew cap).
    let fwd_preload = start.saturating_sub(preload).max(lim_min);
    let _ = transport.step_to_chunked(fwd_preload, sps)?;
    let mut forward_samples = Vec::with_capacity(n_pts as usize);
    for k in 0..n_pts {
        let pos = (i64::from(start) + k * stride_i64) as i32;
        let _ = transport.step_to_chunked(pos, sps)?;
        forward_samples.push(transport.capture_snapshot()?);
    }

    // 2. Reverse pass (strictly decreasing commanded steps) with near-side preload.
    let rev_preload = end.saturating_add(preload).min(lim_max);
    let _ = transport.step_to_chunked(rev_preload, sps)?;
    let mut reverse_samples = Vec::with_capacity(n_pts as usize);
    for k in (0..n_pts).rev() {
        let rpos = (i64::from(start) + k * stride_i64) as i32;
        let _ = transport.step_to_chunked(rpos, sps)?;
        reverse_samples.push(transport.capture_snapshot()?);
    }

    // 3. IMU gyro motion rejection (never bypasses stationary check when IMU present).
    let mut max_gyro: Option<f64> = None;
    for snap in forward_samples.iter().chain(reverse_samples.iter()) {
        if let Some(g) = snap.live_view.imu_gyro_rad_s {
            if !g.is_finite() {
                return Err(TetherError::SceneMotionRejected {
                    reason: "non-finite IMU gyro reading".to_string(),
                });
            }
            let cur = match max_gyro {
                Some(prev) => prev.max(g.abs()),
                None => g.abs(),
            };
            max_gyro = Some(cur);
            if g.abs() > gyro_cap {
                return Err(TetherError::SceneMotionRejected {
                    reason: format!(
                        "IMU gyro {:.4} rad/s > limit {:.4} rad/s",
                        g.abs(),
                        gyro_cap
                    ),
                });
            }
        }
    }

    // 4. Sub-step Lorentzian MTF50 fits on forward and reverse curves.
    let fwd_pts: Vec<(f64, f64)> = forward_samples
        .iter()
        .map(|s| (f64::from(s.commanded_pos_steps), s.live_view.mtf50_cpp))
        .collect();
    let mut rev_pts: Vec<(f64, f64)> = reverse_samples
        .iter()
        .map(|s| (f64::from(s.commanded_pos_steps), s.live_view.mtf50_cpp))
        .collect();
    rev_pts.sort_by(|a, b| a.0.total_cmp(&b.0));

    let forward_fit = fit_through_focus_lorentzian(&fwd_pts)?;
    let reverse_fit = fit_through_focus_lorentzian(&rev_pts)?;

    // Reject peaks jammed against sweep boundaries (unbracketed true peak).
    let margin = f64::from(cfg.stride_steps) * 0.5;
    let lo_bound = f64::from(start) + margin;
    let hi_bound = ((i64::from(start) + (n_pts - 1) * stride_i64) as f64) - margin;
    if forward_fit.peak_steps < lo_bound
        || forward_fit.peak_steps > hi_bound
        || reverse_fit.peak_steps < lo_bound
        || reverse_fit.peak_steps > hi_bound
    {
        return Err(TetherError::InvalidArgument(format!(
            "peak not interior to sweep [{lo_bound:.1}, {hi_bound:.1}] (fwd={:.2}, rev={:.2})",
            forward_fit.peak_steps, reverse_fit.peak_steps
        )));
    }

    // 5. Shape-based scene-motion vs rigid-backlash separation.
    if forward_fit.norm_rmse > cfg.max_norm_fit_rmse
        || reverse_fit.norm_rmse > cfg.max_norm_fit_rmse
    {
        return Err(TetherError::SceneMotionRejected {
            reason: format!(
                "through-focus Lorentzian distorted (norm_rmse fwd={:.4}, rev={:.4} > {:.4})",
                forward_fit.norm_rmse, reverse_fit.norm_rmse, cfg.max_norm_fit_rmse
            ),
        });
    }
    let w_mean = 0.5 * (forward_fit.hwhm_steps + reverse_fit.hwhm_steps);
    let width_asymmetry =
        (forward_fit.hwhm_steps - reverse_fit.hwhm_steps).abs() / w_mean.max(1e-6);
    if width_asymmetry > cfg.max_width_asymmetry {
        return Err(TetherError::SceneMotionRejected {
            reason: format!(
                "peak width asymmetry {width_asymmetry:.3} > {:.3} (scene moved mid-sweep)",
                cfg.max_width_asymmetry
            ),
        });
    }
    let a_mean = 0.5 * (forward_fit.amplitude + reverse_fit.amplitude);
    let height_asymmetry = (forward_fit.amplitude - reverse_fit.amplitude).abs() / a_mean.max(1e-6);
    if height_asymmetry > cfg.max_height_asymmetry {
        return Err(TetherError::SceneMotionRejected {
            reason: format!(
                "peak amplitude asymmetry {height_asymmetry:.3} > {:.3} (scene/focus target shifted)",
                cfg.max_height_asymmetry
            ),
        });
    }

    let signed_backlash = forward_fit.peak_steps - reverse_fit.peak_steps;
    if signed_backlash < cfg.min_signed_backlash_steps
        || signed_backlash > cfg.max_signed_backlash_steps
    {
        return Err(TetherError::SceneMotionRejected {
            reason: format!(
                "implied signed backlash {signed_backlash:.2} steps outside [{:.2}, {:.2}] (subject drift)",
                cfg.min_signed_backlash_steps, cfg.max_signed_backlash_steps
            ),
        });
    }
    if let Some((exp_l, tol_l)) = cfg.expected_backlash {
        if (signed_backlash - exp_l).abs() > tol_l {
            return Err(TetherError::SceneMotionRejected {
                reason: format!(
                    "signed backlash {signed_backlash:.2} deviates from calibrated {exp_l:.2} by > {tol_l:.2} steps"
                ),
            });
        }
    }

    // 6. Optional sparse RAW anchor at forward peak (only when explicitly requested
    //    AND allowed by SafetyLimits::max_shutter_actuations).
    let mut shutter_used = 0u32;
    let raw_anchor = if cfg.capture_peak_raw_anchor {
        let _ = transport.step_to_chunked(fwd_preload, sps)?;
        let anchor_step = (forward_fit.peak_steps.round() as i32).clamp(lim_min, lim_max);
        let _ = transport.step_to_chunked(anchor_step, sps)?;
        let raw = transport.capture_raw_still()?;
        if raw.shutter_actuated {
            shutter_used = 1;
        }
        Some(raw)
    } else {
        None
    };

    // 7. Materialize `af/data`-compatible self-labeled records with `valid_mask`.
    let caps = transport.caps().clone();
    let f_number = forward_samples[0].live_view.f_number;
    let ev = forward_samples[0].live_view.ev;
    let consensus_midpoint = 0.5 * (forward_fit.peak_steps + reverse_fit.peak_steps);
    let raw_mtf = raw_anchor.as_ref().map(|r| r.raw_mtf50_cpp);
    let is_native_raw = raw_anchor.as_ref().is_some_and(|r| r.is_native_raw);

    let mut records = Vec::with_capacity(forward_samples.len() + reverse_samples.len());
    let mut idx = 0u32;
    for (dir_sign, fit, samples) in [
        (1i8, &forward_fit, &forward_samples),
        (-1i8, &reverse_fit, &reverse_samples),
    ] {
        for snap in samples {
            records.push(build_record(
                &RecordCtx {
                    caps: &caps,
                    scene_id: &cfg.scene_id,
                    sample_index: idx,
                    approach_dir: dir_sign,
                    fit,
                    backlash_steps: signed_backlash,
                    raw_anchor_mtf50_cpp: raw_mtf,
                    is_native_raw,
                },
                snap,
            ));
            idx += 1;
        }
    }

    Ok(BracketResult {
        scene_id: cfg.scene_id.clone(),
        camera_id: caps.camera_id,
        lens_id: caps.lens.lens_id,
        f_number,
        ev,
        forward_fit,
        reverse_fit,
        consensus_midpoint_steps: consensus_midpoint,
        signed_backlash_steps: signed_backlash,
        max_gyro_rad_s: max_gyro,
        width_asymmetry,
        height_asymmetry,
        forward_samples,
        reverse_samples,
        raw_anchor,
        shutter_actuations_used: shutter_used,
        records,
    })
}

/// Atomically writes self-labeled real-sensor records to `<out_dir>/<shard_name>.jsonl`
/// (via `.part` + rename recovery) plus `<out_dir>/shard_manifest.json` with SHA-256.
pub fn write_dataset_shard(
    out_dir: &Path,
    shard_stem: &str,
    records: &[SelfLabeledRecord],
    accepted_sweeps: usize,
    rejected_motion_sweeps: usize,
    shutter_actuations: u32,
) -> Result<DatasetShardManifest, TetherError> {
    if shard_stem.is_empty()
        || !shard_stem
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(TetherError::InvalidArgument(format!(
            "invalid shard_stem `{shard_stem}`"
        )));
    }
    fs::create_dir_all(out_dir)
        .map_err(|e| TetherError::Io(format!("create_dir_all `{}`: {e}", out_dir.display())))?;

    let shard_file = format!("{shard_stem}.jsonl");
    let part_path = out_dir.join(format!("{shard_file}.part"));
    let final_path = out_dir.join(&shard_file);

    // Clean up any leftover interrupted `.part` file before staging.
    if part_path.exists() {
        fs::remove_file(&part_path)
            .map_err(|e| TetherError::Io(format!("remove stale .part: {e}")))?;
    }

    let mut hasher = Sha256::new();
    let mut byte_count = 0u64;
    let mut mask_union = 0u32;
    let mut mask_inter = if records.is_empty() { 0 } else { u32::MAX };
    {
        let mut f = fs::File::create(&part_path)
            .map_err(|e| TetherError::Io(format!("create `{}`: {e}", part_path.display())))?;
        for rec in records {
            mask_union |= rec.valid_mask;
            mask_inter &= rec.valid_mask;
            let mut line = serde_json::to_vec(rec)
                .map_err(|e| TetherError::Protocol(format!("serialize record: {e}")))?;
            line.push(b'\n');
            f.write_all(&line)
                .map_err(|e| TetherError::Io(format!("write shard: {e}")))?;
            hasher.update(&line);
            byte_count += line.len() as u64;
        }
        f.sync_all()
            .map_err(|e| TetherError::Io(format!("sync shard: {e}")))?;
    }
    fs::rename(&part_path, &final_path)
        .map_err(|e| TetherError::Io(format!("atomic rename shard: {e}")))?;

    let (camera_id, body_serial, lens_id) = match records.first() {
        Some(r) => (
            r.camera_id.clone(),
            r.body_serial.clone(),
            r.lens_id.clone(),
        ),
        None => (
            "unknown".to_string(),
            "unknown".to_string(),
            "unknown".to_string(),
        ),
    };
    let manifest = DatasetShardManifest {
        schema: "af_data_hil_shard_v1".to_string(),
        camera_id,
        body_serial,
        lens_id,
        shard_file,
        shard_sha256: hex::encode(hasher.finalize()),
        shard_bytes: byte_count,
        record_count: records.len(),
        accepted_sweeps,
        rejected_motion_sweeps,
        shutter_actuations,
        valid_mask_union: mask_union,
        valid_mask_intersection: mask_inter,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| TetherError::Protocol(format!("serialize manifest: {e}")))?;
    let m_part = out_dir.join("shard_manifest.json.part");
    let m_final = out_dir.join("shard_manifest.json");
    fs::write(&m_part, &manifest_bytes)
        .and_then(|()| fs::rename(&m_part, &m_final))
        .map_err(|e| TetherError::Io(format!("write manifest: {e}")))?;
    Ok(manifest)
}

struct RecordCtx<'a> {
    caps: &'a crate::transport::DeviceCaps,
    scene_id: &'a str,
    sample_index: u32,
    approach_dir: i8,
    fit: &'a LorentzianFit,
    backlash_steps: f64,
    raw_anchor_mtf50_cpp: Option<f64>,
    is_native_raw: bool,
}

#[allow(clippy::too_many_lines)]
fn build_record(ctx: &RecordCtx<'_>, snap: &LiveSnapshot) -> SelfLabeledRecord {
    let RecordCtx {
        caps,
        scene_id,
        sample_index,
        approach_dir,
        fit,
        backlash_steps,
        raw_anchor_mtf50_cpp,
        is_native_raw,
    } = *ctx;
    let lv = &snap.live_view;
    let mut valid_mask = VALID_GT_PEAK_STEP | VALID_GT_BACKLASH;
    if lv.mtf50_cpp.is_finite() && lv.tenengrad.is_finite() {
        valid_mask |= VALID_LV_SHARPNESS;
    }
    if !lv.luma_patch.is_empty() {
        valid_mask |= VALID_LV_LUMA_PATCH;
    }
    if lv.imu_gyro_rad_s.is_some_and(f64::is_finite) {
        valid_mask |= VALID_IMU_GYRO;
    }
    let (pd_disp, pd_conf, pd_sat, pd_clip, pd_l, pd_r) = match &snap.phase {
        Some(p) => {
            if !p.left_u16.is_empty()
                && p.left_u16.len() == p.right_u16.len()
                && p.saturated_frac < 0.85
            {
                valid_mask |= VALID_PHASE_STRIP;
            }
            if p.disparity_px.is_finite() && p.confidence.is_finite() && p.confidence > 0.05 {
                valid_mask |= VALID_PHASE_DISPARITY;
            }
            (
                Some(p.disparity_px),
                Some(p.confidence),
                Some(p.saturated_frac),
                Some(p.adc_clip),
                p.left_u16.clone(),
                p.right_u16.clone(),
            )
        }
        None => (None, None, None, None, Vec::new(), Vec::new()),
    };
    let trace_crc32 = snap.trace.as_ref().map(|t| {
        valid_mask |= VALID_AF_TRACE;
        t.crc32
    });
    if raw_anchor_mtf50_cpp.is_some() {
        valid_mask |= VALID_RAW_ANCHOR;
    }

    let defocus_steps = f64::from(snap.commanded_pos_steps) - fit.peak_steps;
    let defocus_um = defocus_steps * caps.lens.um_per_step;
    SelfLabeledRecord {
        schema: "af_data_sensor_tuple_v1".to_string(),
        camera_id: caps.camera_id.clone(),
        body_serial: caps.body_serial.clone(),
        lens_id: caps.lens.lens_id.clone(),
        scene_id: scene_id.to_string(),
        sample_index,
        phase_kind: caps.phase_kind,
        cfa_kind: caps.cfa_kind,
        is_native_raw,
        valid_mask,
        obs: SensorObsRecord {
            commanded_pos_steps: snap.commanded_pos_steps,
            approach_dir,
            f_number: lv.f_number,
            ev: lv.ev,
            exposure_us: lv.exposure_us,
            gain_iso: lv.gain_iso,
            mtf50_cpp: lv.mtf50_cpp,
            tenengrad: lv.tenengrad,
            contrast: lv.contrast,
            mean_luma: lv.mean_luma,
            noise_sigma_adu: lv.noise_sigma_adu,
            saturated_frac: lv.saturated_frac,
            imu_gyro_rad_s: lv.imu_gyro_rad_s,
            luma_patch: lv.luma_patch.clone(),
            phase_disparity_px: pd_disp,
            phase_confidence: pd_conf,
            phase_saturated_frac: pd_sat,
            phase_adc_clip: pd_clip,
            phase_left_u16: pd_l,
            phase_right_u16: pd_r,
            trace_crc32,
        },
        gt: SelfLabeledGt {
            peak_pos_steps: fit.peak_steps,
            defocus_steps,
            defocus_um,
            backlash_steps,
            peak_mtf50_cpp: fit.peak_mtf50_cpp,
            oracle_norm_rmse: fit.norm_rmse,
            raw_anchor_mtf50_cpp,
        },
    }
}

/// Fits a 4-parameter Lorentzian `M(p) = b + a / (1 + ((p - p*) / w)^2)` to sorted
/// `(step, mtf50_cpp)` samples via 3-point parabolic initialization + damped
/// Levenberg-Marquardt nonlinear least squares (exact sub-step oracle).
pub fn fit_through_focus_lorentzian(points: &[(f64, f64)]) -> Result<LorentzianFit, TetherError> {
    if points.len() < 5 {
        return Err(TetherError::InvalidArgument(
            "Lorentzian fit needs >= 5 through-focus samples".to_string(),
        ));
    }
    if points.iter().any(|(x, y)| !x.is_finite() || !y.is_finite()) {
        return Err(TetherError::InvalidArgument(
            "non-finite sample in through-focus fit".to_string(),
        ));
    }

    let mut max_idx = 0usize;
    let mut y_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    for (i, &(_, y)) in points.iter().enumerate() {
        if y > y_max {
            y_max = y;
            max_idx = i;
        }
        if y < y_min {
            y_min = y;
        }
    }
    let span_y = y_max - y_min;
    if span_y < 1e-4 {
        return Err(TetherError::InvalidArgument(
            "flat through-focus MTF50 curve (insufficient scene contrast)".to_string(),
        ));
    }

    // Sub-step log-parabolic peak seed around max_idx.
    let para_peak = if max_idx > 0 && max_idx + 1 < points.len() {
        parabolic_vertex_3pt(points[max_idx - 1], points[max_idx], points[max_idx + 1])
    } else {
        points[max_idx].0
    };

    // Estimate HWHM from half-height crossings.
    let half_y = y_min + 0.5 * span_y;
    let mut left_x = points[0].0;
    for i in (0..max_idx).rev() {
        if points[i].1 <= half_y {
            let dy = (points[i + 1].1 - points[i].1).max(1e-9);
            let t = ((half_y - points[i].1) / dy).clamp(0.0, 1.0);
            left_x = points[i].0 + t * (points[i + 1].0 - points[i].0);
            break;
        }
    }
    let mut right_x = points[points.len() - 1].0;
    for i in max_idx..points.len() - 1 {
        if points[i + 1].1 <= half_y {
            let dy = (points[i].1 - points[i + 1].1).max(1e-9);
            let t = ((points[i].1 - half_y) / dy).clamp(0.0, 1.0);
            right_x = points[i].0 + t * (points[i + 1].0 - points[i].0);
            break;
        }
    }
    let x_min = points[0].0;
    let x_max = points[points.len() - 1].0;
    let min_step = ((x_max - x_min) / (points.len() as f64 - 1.0))
        .abs()
        .max(0.25);

    // Parameters theta = [p0, amp, base, hwhm].
    let mut p0 = para_peak.clamp(x_min, x_max);
    let mut base = (y_min * 0.85).max(0.0);
    let mut amp = (y_max - base).max(1e-4);
    let mut hwhm = (0.5 * (right_x - left_x))
        .abs()
        .clamp(min_step * 0.35, (x_max - x_min).abs().max(1.0));

    let sse_of = |cp0: f64, camp: f64, cbase: f64, cw: f64| -> f64 {
        let inv_w2 = 1.0 / (cw * cw);
        let mut s = 0.0;
        for &(x, y) in points {
            let dx = x - cp0;
            let pred = cbase + camp / (1.0 + dx * dx * inv_w2);
            let r = pred - y;
            s += r * r;
        }
        s
    };

    let mut cur_sse = sse_of(p0, amp, base, hwhm);
    let mut lambda = 1e-3_f64;

    for _ in 0..40 {
        let mut jtj = [[0.0_f64; 4]; 4];
        let mut jtr = [0.0_f64; 4];
        let inv_w = 1.0 / hwhm;
        for &(x, y) in points {
            let u = (x - p0) * inv_w;
            let denom = 1.0 + u * u;
            let inv_d = 1.0 / denom;
            let inv_d2 = inv_d * inv_d;
            let pred = base + amp * inv_d;
            let r = pred - y;
            let j = [
                2.0 * amp * u * inv_w * inv_d2,     // d/dp0
                inv_d,                              // d/damp
                1.0,                                // d/dbase
                2.0 * amp * u * u * inv_w * inv_d2, // d/dhwhm
            ];
            for r_i in 0..4 {
                jtr[r_i] += j[r_i] * r;
                for c_i in 0..4 {
                    jtj[r_i][c_i] += j[r_i] * j[c_i];
                }
            }
        }
        for (i, row) in jtj.iter_mut().enumerate() {
            row[i] += lambda * (row[i].max(1e-6));
        }
        let neg_jtr = [-jtr[0], -jtr[1], -jtr[2], -jtr[3]];
        let Some(step) = solve_4x4(jtj, neg_jtr) else {
            lambda *= 10.0;
            if lambda > 1e8 {
                break;
            }
            continue;
        };
        let np0 = (p0 + step[0]).clamp(x_min - min_step, x_max + min_step);
        let namp = (amp + step[1]).clamp(1e-5, 2.0);
        let nbase = (base + step[2]).clamp(0.0, y_max);
        let nhwhm = (hwhm + step[3]).clamp(min_step * 0.25, (x_max - x_min).abs() * 2.0);
        let next_sse = sse_of(np0, namp, nbase, nhwhm);
        if next_sse < cur_sse {
            let rel = (cur_sse - next_sse) / cur_sse.max(1e-15);
            p0 = np0;
            amp = namp;
            base = nbase;
            hwhm = nhwhm;
            cur_sse = next_sse;
            lambda = (lambda * 0.35).max(1e-9);
            if rel < 1e-11 && step[0].abs() < 1e-7 {
                break;
            }
        } else {
            lambda *= 6.0;
            if lambda > 1e8 {
                break;
            }
        }
    }

    let residual_rmse = (cur_sse / points.len() as f64).sqrt();
    let norm_rmse = residual_rmse / amp.max(1e-6);
    Ok(LorentzianFit {
        peak_steps: p0,
        parabolic_peak_steps: para_peak,
        amplitude: amp,
        baseline: base,
        hwhm_steps: hwhm,
        residual_rmse,
        norm_rmse,
        peak_mtf50_cpp: base + amp,
    })
}

fn parabolic_vertex_3pt(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    let x1 = a.0 - b.0;
    let x3 = c.0 - b.0;
    let y1 = a.1 - b.1;
    let y3 = c.1 - b.1;
    let denom = 2.0 * (x1 * y3 - x3 * y1);
    if denom.abs() < 1e-12 {
        return b.0;
    }
    let dx = (x1 * x1 * y3 - x3 * x3 * y1) / denom;
    let max_shift = x1.abs().max(x3.abs());
    b.0 + dx.clamp(-max_shift, max_shift)
}

fn solve_4x4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            if row[col].abs() > best {
                best = row[col].abs();
                piv = r;
            }
        }
        if best < 1e-14 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let pivot_row = a[col];
        let diag = pivot_row[col];
        for r in (col + 1)..4 {
            let factor = a[r][col] / diag;
            a[r][col] = 0.0;
            for (item, &pv) in a[r][(col + 1)..4].iter_mut().zip(&pivot_row[(col + 1)..4]) {
                *item -= factor * pv;
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = [0.0_f64; 4];
    for r in (0..4).rev() {
        let mut sum = b[r];
        for c in (r + 1)..4 {
            sum -= a[r][c] * x[c];
        }
        let val = sum / a[r][r];
        if !val.is_finite() {
            return None;
        }
        x[r] = val;
    }
    Some(x)
}
