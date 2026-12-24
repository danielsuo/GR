//! Empirical 14-bit DNG-calibrated IMX293 / IMX571 photon-transfer-curve (PTC) noise model.
//!
//! Loads strictly from the committed `data/sensor_noise_calibration.json` (containing only
//! empirical measurements derived from real Ricoh GR DNGs; zero third-party published PTC
//! coefficients are embedded or read here).
//!
//! ## Read-noise modes & high-ISO honesty
//! - [`ReadNoiseMode::OpticalBlack`] (default): conservative raw pre-NR floor derived from
//!   top masked optical-black (OB) rows (`imx293_top_ob_read_sigma_dn_all` on `eff_iso 100..800`)
//!   and pre-NR shot gain (`imx293_gr_shot_gain_detrend_eff_iso_le_250`, scaled at `1.0 stop/stop`
//!   above `eff_iso 250` so PPU raw NR does not artificially suppress Poisson shot variance).
//!   Above `eff_iso 800`, extrapolates with an ISO-invariant input-referred read-noise floor
//!   `sigma_read_e = sigma_ob(800) / g(800)` and marks `is_extrapolated = true`.
//! - [`ReadNoiseMode::ActiveAreaPostNr`]: uses `imx293_gr_shot_gain_detrend_all_clean` over
//!   `eff_iso 100..800` and scales OB read noise by the empirical `rn_ptc_dn / ob_std_dn` ratio
//!   interpolated in `log2(eff_iso)` from clean deep-shadow (`mu_min_dn <= 15`, `hh_to_det >= 0.7`,
//!   `rn_ptc_dn > 0`) IMX293 DNG points, capturing companion-ISP baked-in raw NR. Above
//!   `eff_iso 800`, extrapolates both gain and read sigma at `1.0 stop/stop`.
//! - **IMX571 (GR IV `KB636`):** no public Bayer GR IV DNG is available in the suite, so base
//!   saturation span, conversion gain, and base read noise are anchored on the single real
//!   IMX571-family `gr4_mono_kb636_variant` DNG (mapping CFA-less effective base ISO 160 to Bayer
//!   base ISO 100 for the same pixel diode/FWC) and scaled with a two-component CMOS read-noise
//!   model `sigma_dn(G) = hypot(sigma_pre_e * g_base * G, sigma_post_dn)` using
//!   `OpticsSpec::read_noise_e` as the high-gain input-referred floor.

use crate::rng::SimRng;
use gr_af_core::AfFrameRateTier;
use gr_fw::{CameraSpec, SensorKind};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use thiserror::Error;

/// Standard 6-EV benchmark ladder spanning bright daylight to extreme low light.
pub const DEFAULT_EV_LADDER: [f64; 6] = [12.0, 6.0, 2.0, 0.0, -2.0, -4.0];

/// Highlight headroom factor mapping scene-linear `1.0` diffuse white into 14-bit ADC full scale
/// (`2^(-0.5)`, matching the `-0.5 EV` native `BaselineExposure` observed on GR DNGs).
pub const DEFAULT_WHITE_HEADROOM: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Minimum electronic/leaf-shutter live-view exposure duration in seconds (`1/4000 s`).
const MIN_LV_EXPOSURE_S: f64 = 1.0 / 4000.0;
/// Maximum `mu_min_dn` for an IMX293 PTC intercept to be trusted as a deep-shadow read-noise point.
const DEEP_SHADOW_MAX_MU_DN: f64 = 15.0;
/// Minimum `hh_to_det` ratio to exclude texture-contaminated PTC points (e.g. `gr3_pb12_iso100`).
const MIN_CLEAN_HH_TO_DET: f64 = 0.70;
/// Normalized ADC threshold at or above which a pixel is counted as saturated/clipped.
pub const ADC_CLIP_THRESHOLD: f32 = 0.98;
/// Lower clamp on signed black-level-subtracted normalized ADC values (keeps dark read noise
/// symmetric and unbiased for CDAF noise-floor subtraction while bounding extreme outliers).
const SIGNED_ADC_FLOOR: f32 = -0.5;

/// Read-noise calibration regime selected for 2D sensor simulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadNoiseMode {
    /// Raw pre-NR masked optical-black (OB) read noise + unattenuated Poisson shot scaling.
    OpticalBlack,
    /// Active-area post-NR PTC shot gain and deep-shadow read-noise attenuation ratio.
    ActiveAreaPostNr,
}

impl ReadNoiseMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::OpticalBlack => "optical_black",
            Self::ActiveAreaPostNr => "active_area_post_nr",
        }
    }
}

/// Explicit provenance tag indicating whether an ISO's noise parameters are inside the
/// empirically measured DNG range or physically extrapolated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoiseProvenance {
    /// Inside the measured IMX293 DNG effective-ISO fit range (`100..=800`).
    EmpiricalDngFit,
    /// Above the measured IMX293 DNG range; scaled with `1.0 stop/stop` ISO-invariant gain.
    EmpiricalDngExtrapolated,
    /// IMX571-family Monochrome DNG base anchor + two-component CMOS gain scaling (no Bayer DNG).
    Imx571MonoBaseAnchorCmosScaled,
}

/// Power-law fit `value(iso) = value_at_eff_iso_100 * (iso / 100)^log2_slope_per_stop`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Log2IsoFit {
    pub n_samples: usize,
    pub eff_iso_range: [f64; 2],
    pub value_at_eff_iso_100: f64,
    pub log2_slope_per_stop: f64,
    pub rmse_log2_stops: f64,
}

impl Log2IsoFit {
    pub fn eval(&self, eff_iso: f64) -> f64 {
        let stops = (eff_iso.max(100.0) / 100.0).log2();
        self.value_at_eff_iso_100 * (self.log2_slope_per_stop * stops).exp2()
    }

    fn is_valid(&self) -> bool {
        self.n_samples > 0
            && self.eff_iso_range[0] > 0.0
            && self.eff_iso_range[1] >= self.eff_iso_range[0]
            && self.value_at_eff_iso_100.is_finite()
            && self.value_at_eff_iso_100 > 0.0
            && self.log2_slope_per_stop.is_finite()
            && self.log2_slope_per_stop > 0.0
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RawImx293Point {
    eff_iso: f64,
    hh_to_det: f64,
    ob_std_dn: f64,
    rn_ptc_dn: f64,
    mu_min_dn: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct RawScalingFits {
    imx293_gr_shot_gain_detrend_all_clean: Log2IsoFit,
    imx293_gr_shot_gain_detrend_eff_iso_le_250: Log2IsoFit,
    imx293_top_ob_read_sigma_dn_all: Log2IsoFit,
    imx293_points: Vec<RawImx293Point>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum RawBlackLevel {
    Scalar(f64),
    Array(Vec<f64>),
}

impl RawBlackLevel {
    fn mean(&self) -> Option<f64> {
        match self {
            Self::Scalar(v) if v.is_finite() && *v >= 0.0 => Some(*v),
            Self::Array(vs) if !vs.is_empty() && vs.iter().all(|v| v.is_finite() && *v >= 0.0) => {
                Some(vs.iter().sum::<f64>() / (vs.len() as f64))
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RawExif {
    effective_analog_iso_inferred: f64,
    black_level: RawBlackLevel,
    white_level: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct RawOpticalBlack {
    status: String,
    std_dn_5sig: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct RawPtcFit {
    shot_gain_dn_per_e: f64,
    read_sigma_dn: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct RawPtcChannel {
    status: String,
    fit_detrend: RawPtcFit,
}

#[derive(Debug, Clone, Deserialize)]
struct RawSample {
    model_key: String,
    exif: RawExif,
    optical_black_top: RawOpticalBlack,
    empirical_ptc: BTreeMap<String, RawPtcChannel>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawCalibration {
    schema_version: String,
    empirical_iso_scaling_fits: RawScalingFits,
    samples: Vec<RawSample>,
}

#[derive(Debug, Error)]
pub enum NoiseCalibrationError {
    #[error("failed to read sensor noise calibration {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse sensor noise calibration JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported calibration schema_version {0:?} (expected \"1.0.0\")")]
    UnsupportedSchema(String),
    #[error("invalid calibration field: {0}")]
    Invalid(&'static str),
}

/// Validated empirical IMX293 / IMX571-family noise calibration loaded from
/// `data/sensor_noise_calibration.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SensorNoiseCalibration {
    pub imx293_sat_dn: f64,
    pub imx293_gain_all_clean: Log2IsoFit,
    pub imx293_gain_le_250: Log2IsoFit,
    pub imx293_ob_read_sigma: Log2IsoFit,
    /// Sorted `(eff_iso, rn_ptc_dn / ob_std_dn)` ratios from clean deep-shadow IMX293 DNGs.
    pub imx293_active_to_ob_ratios: Vec<(f64, f64)>,
    pub imx571_sat_dn: f64,
    pub imx571_base_gain_dn_per_e: f64,
    pub imx571_base_ob_read_sigma_dn: f64,
    pub imx571_base_active_read_sigma_dn: f64,
    pub white_headroom: f64,
}

impl SensorNoiseCalibration {
    /// Loads and validates `data/sensor_noise_calibration.json`.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, NoiseCalibrationError> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|source| NoiseCalibrationError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_json_str(&text)
    }

    /// Parses and validates a calibration JSON payload.
    pub fn from_json_str(json: &str) -> Result<Self, NoiseCalibrationError> {
        let raw: RawCalibration = serde_json::from_str(json)?;
        if raw.schema_version != "1.0.0" {
            return Err(NoiseCalibrationError::UnsupportedSchema(raw.schema_version));
        }
        let fits = raw.empirical_iso_scaling_fits;
        if !fits.imx293_gr_shot_gain_detrend_all_clean.is_valid()
            || !fits.imx293_gr_shot_gain_detrend_eff_iso_le_250.is_valid()
            || !fits.imx293_top_ob_read_sigma_dn_all.is_valid()
        {
            return Err(NoiseCalibrationError::Invalid(
                "non-positive or malformed IMX293 log2 ISO fit",
            ));
        }

        // Group clean deep-shadow active-area-to-OB read-noise ratios by effective ISO.
        let mut grouped: BTreeMap<u32, (f64, usize)> = BTreeMap::new();
        for pt in &fits.imx293_points {
            if pt.eff_iso > 0.0
                && pt.hh_to_det >= MIN_CLEAN_HH_TO_DET
                && pt.mu_min_dn <= DEEP_SHADOW_MAX_MU_DN
                && pt.ob_std_dn > 0.0
                && pt.rn_ptc_dn > 0.0
            {
                let key = pt.eff_iso.round() as u32;
                let entry = grouped.entry(key).or_insert((0.0, 0));
                entry.0 += pt.rn_ptc_dn / pt.ob_std_dn;
                entry.1 += 1;
            }
        }
        if grouped.is_empty() {
            return Err(NoiseCalibrationError::Invalid(
                "no clean deep-shadow IMX293 active-area read-noise points",
            ));
        }
        let imx293_active_to_ob_ratios: Vec<(f64, f64)> = grouped
            .into_iter()
            .map(|(iso, (sum, cnt))| (f64::from(iso), (sum / (cnt as f64)).clamp(0.1, 2.0)))
            .collect();

        // Base-ISO IMX293 saturation span (mean WL - BL across eff_iso == 100 samples).
        let mut sat_sum = 0.0;
        let mut sat_cnt = 0usize;
        let mut imx571_anchor: Option<(f64, f64, f64, f64)> = None;
        for s in &raw.samples {
            let Some(bl) = s.exif.black_level.mean() else {
                return Err(NoiseCalibrationError::Invalid("invalid black_level"));
            };
            let span = s.exif.white_level - bl;
            if !span.is_finite() || span <= 1000.0 {
                return Err(NoiseCalibrationError::Invalid(
                    "invalid white_level - black_level span",
                ));
            }
            if (s.model_key == "gr3_kb588" || s.model_key == "gr3x_kb609")
                && (s.exif.effective_analog_iso_inferred - 100.0).abs() < 1.0
            {
                sat_sum += span;
                sat_cnt += 1;
            } else if s.model_key == "gr4_mono_kb636_variant"
                && s.optical_black_top.status == "ok"
                && s.optical_black_top.std_dn_5sig > 0.0
            {
                if let Some(y_ch) = s.empirical_ptc.get("Y") {
                    if y_ch.status == "ok"
                        && y_ch.fit_detrend.shot_gain_dn_per_e > 0.0
                        && y_ch.fit_detrend.read_sigma_dn > 0.0
                    {
                        imx571_anchor = Some((
                            span,
                            y_ch.fit_detrend.shot_gain_dn_per_e,
                            s.optical_black_top.std_dn_5sig,
                            y_ch.fit_detrend.read_sigma_dn,
                        ));
                    }
                }
            }
        }
        if sat_cnt == 0 {
            return Err(NoiseCalibrationError::Invalid(
                "missing base-ISO IMX293 DNG sample",
            ));
        }
        let Some((
            imx571_sat_dn,
            imx571_base_gain_dn_per_e,
            imx571_base_ob_read_sigma_dn,
            imx571_base_active_read_sigma_dn,
        )) = imx571_anchor
        else {
            return Err(NoiseCalibrationError::Invalid(
                "missing IMX571-family gr4_mono_kb636_variant DNG anchor",
            ));
        };

        Ok(Self {
            imx293_sat_dn: sat_sum / (sat_cnt as f64),
            imx293_gain_all_clean: fits.imx293_gr_shot_gain_detrend_all_clean,
            imx293_gain_le_250: fits.imx293_gr_shot_gain_detrend_eff_iso_le_250,
            imx293_ob_read_sigma: fits.imx293_top_ob_read_sigma_dn_all,
            imx293_active_to_ob_ratios,
            imx571_sat_dn,
            imx571_base_gain_dn_per_e,
            imx571_base_ob_read_sigma_dn,
            imx571_base_active_read_sigma_dn,
            white_headroom: DEFAULT_WHITE_HEADROOM,
        })
    }

    /// Interpolates the empirical IMX293 active-area-to-OB read-noise ratio in `log2(eff_iso)`.
    pub fn active_to_ob_ratio(&self, eff_iso: f64) -> f64 {
        let pts = &self.imx293_active_to_ob_ratios;
        if eff_iso <= pts[0].0 {
            return pts[0].1;
        }
        for w in pts.windows(2) {
            if eff_iso <= w[1].0 {
                let t = (eff_iso.log2() - w[0].0.log2()) / (w[1].0.log2() - w[0].0.log2());
                return w[0].1 + t * (w[1].1 - w[0].1);
            }
        }
        pts[pts.len() - 1].1
    }

    /// Computes live-view exposure, effective ISO, and calibrated Poisson-Gaussian PTC parameters
    /// for `(spec, ev, aperture_f, mode)` using `EV_100 = log2(N^2 / t_100)`.
    pub fn exposure_for(
        &self,
        spec: &CameraSpec,
        ev: f64,
        aperture_f: f64,
        mode: ReadNoiseMode,
    ) -> CalibratedExposure {
        let tier = AfFrameRateTier::from_ev(ev);
        let max_exp_s = tier.frame_dt_ms() * 0.95 * 1e-3;
        self.exposure_for_window(spec, ev, aperture_f, mode, tier, max_exp_s)
    }

    /// Computes calibrated Poisson-Gaussian PTC parameters with an explicit sensor frame-period
    /// integration ceiling `T_exp <= max_exp_s` (e.g. `5.001 ms` in GR IV `SM=23` `199.96 Hz`,
    /// `9.997 ms` in `SM=21` `100.03 Hz`, `2.500 ms` in `SM=26` `400.00 Hz`, or `16.675*(SVR+1) ms`
    /// in `SM=9` still LiveView).
    pub fn exposure_for_max_exp_s(
        &self,
        spec: &CameraSpec,
        ev: f64,
        aperture_f: f64,
        mode: ReadNoiseMode,
        max_exp_s: f64,
    ) -> CalibratedExposure {
        let tier = AfFrameRateTier::from_ev(ev);
        let cap_s = max_exp_s.max(MIN_LV_EXPOSURE_S);
        self.exposure_for_window(spec, ev, aperture_f, mode, tier, cap_s)
    }

    fn exposure_for_window(
        &self,
        spec: &CameraSpec,
        ev: f64,
        aperture_f: f64,
        mode: ReadNoiseMode,
        tier: AfFrameRateTier,
        max_exp_s: f64,
    ) -> CalibratedExposure {
        let n = aperture_f.clamp(spec.optics.max_aperture_f, 16.0);
        let t_100_s = (n * n) / ev.exp2();
        let exp_s = t_100_s.clamp(MIN_LV_EXPOSURE_S, max_exp_s);
        let exposure_us = (exp_s * 1e6).round().max(1.0) as u32;

        let req_gain = (t_100_s / exp_s).max(1.0);
        let req_iso = 100.0 * req_gain;
        let max_iso = match spec.pdaf.sensor {
            SensorKind::Imx293Fsi => 102_400.0,
            SensorKind::Imx571Bsi => 204_800.0,
        };
        let eff_iso = req_iso.clamp(100.0, max_iso);
        let underexposure = if req_iso > max_iso {
            max_iso / req_iso
        } else {
            1.0
        };
        let gain_ratio = eff_iso / 100.0;

        let (sat_dn, shot_gain_dn_per_e, read_sigma_dn, provenance, is_extrapolated) = match spec
            .pdaf
            .sensor
        {
            SensorKind::Imx293Fsi => {
                let cal_hi = self.imx293_ob_read_sigma.eff_iso_range[1]; // 800
                let in_range = eff_iso <= cal_hi;
                let (g, rn) = match mode {
                    ReadNoiseMode::OpticalBlack => {
                        let g_hi = self.imx293_gain_le_250.eff_iso_range[1]; // 250
                        let g_at = |iso: f64| {
                            if iso <= g_hi {
                                self.imx293_gain_le_250.eval(iso)
                            } else {
                                self.imx293_gain_le_250.eval(g_hi) * (iso / g_hi)
                            }
                        };
                        let g = g_at(eff_iso);
                        let rn = if in_range {
                            self.imx293_ob_read_sigma.eval(eff_iso)
                        } else {
                            let rn_e_floor = self.imx293_ob_read_sigma.eval(cal_hi) / g_at(cal_hi);
                            rn_e_floor * g
                        };
                        (g, rn)
                    }
                    ReadNoiseMode::ActiveAreaPostNr => {
                        let g = if in_range {
                            self.imx293_gain_all_clean.eval(eff_iso)
                        } else {
                            self.imx293_gain_all_clean.eval(cal_hi) * (eff_iso / cal_hi)
                        };
                        let ob_rn = if in_range {
                            self.imx293_ob_read_sigma.eval(eff_iso)
                        } else {
                            self.imx293_ob_read_sigma.eval(cal_hi) * (eff_iso / cal_hi)
                        };
                        let rn = ob_rn * self.active_to_ob_ratio(eff_iso);
                        (g, rn)
                    }
                };
                let prov = if in_range {
                    NoiseProvenance::EmpiricalDngFit
                } else {
                    NoiseProvenance::EmpiricalDngExtrapolated
                };
                (self.imx293_sat_dn, g, rn, prov, !in_range)
            }
            SensorKind::Imx571Bsi => {
                let g_base = self.imx571_base_gain_dn_per_e;
                let g_raw = g_base * gain_ratio;
                let pre_e = spec.optics.read_noise_e;
                let (g, rn) = match mode {
                    ReadNoiseMode::OpticalBlack => {
                        let base_rn = self.imx571_base_ob_read_sigma_dn;
                        let post_sq = (base_rn * base_rn - (pre_e * g_base).powi(2)).max(0.0);
                        let rn = ((pre_e * g_raw).powi(2) + post_sq).sqrt();
                        (g_raw, rn)
                    }
                    ReadNoiseMode::ActiveAreaPostNr => {
                        let base_rn = self.imx571_base_active_read_sigma_dn;
                        let post_sq = (base_rn * base_rn - (pre_e * g_base).powi(2)).max(0.0);
                        let rn_cmos = ((pre_e * g_raw).powi(2) + post_sq).sqrt();
                        // Scale high-ISO PPU NR attenuation relative to base ISO 100 ratio
                        // (shared SC2000A/PPU companion-ISP pipeline; exact anchor at ISO 100).
                        let nr_rel = (self.active_to_ob_ratio(eff_iso)
                            / self.active_to_ob_ratio(100.0))
                        .clamp(0.25, 1.0);
                        let cal_hi = self.imx293_gain_all_clean.eff_iso_range[1];
                        let iso_c = eff_iso.min(cal_hi);
                        let g_nr_rel = (self.imx293_gain_all_clean.eval(iso_c)
                            / (self.imx293_gain_all_clean.value_at_eff_iso_100 * (iso_c / 100.0)))
                            .clamp(0.25, 1.0);
                        (g_raw * g_nr_rel, rn_cmos * nr_rel)
                    }
                };
                (
                    self.imx571_sat_dn,
                    g,
                    rn,
                    NoiseProvenance::Imx571MonoBaseAnchorCmosScaled,
                    eff_iso > 100.0,
                )
            }
        };

        let read_sigma_e = read_sigma_dn / shot_gain_dn_per_e;
        let shot_a_norm = shot_gain_dn_per_e / sat_dn;
        let read_sigma_norm = read_sigma_dn / sat_dn;
        CalibratedExposure {
            ev,
            aperture_f: n,
            tier,
            exposure_us,
            iso: eff_iso.round() as u32,
            eff_iso,
            gain_ratio,
            underexposure,
            sat_dn,
            shot_gain_dn_per_e,
            read_sigma_dn,
            read_sigma_e,
            shot_a_norm,
            read_var_norm: read_sigma_norm * read_sigma_norm,
            white_headroom: self.white_headroom,
            mode,
            provenance,
            is_extrapolated,
        }
    }
}

/// Per-exposure Poisson-Gaussian sensor noise parameters in both 14-bit DN and normalized
/// `[0, 1]` ADC units (`var(y) = (shot_a_norm * max(y, 0) + read_var_norm) / coadded_frames`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalibratedExposure {
    pub ev: f64,
    pub aperture_f: f64,
    pub tier: AfFrameRateTier,
    pub exposure_us: u32,
    pub iso: u32,
    pub eff_iso: f64,
    pub gain_ratio: f64,
    pub underexposure: f64,
    pub sat_dn: f64,
    pub shot_gain_dn_per_e: f64,
    pub read_sigma_dn: f64,
    pub read_sigma_e: f64,
    pub shot_a_norm: f64,
    pub read_var_norm: f64,
    pub white_headroom: f64,
    pub mode: ReadNoiseMode,
    pub provenance: NoiseProvenance,
    pub is_extrapolated: bool,
}

impl CalibratedExposure {
    /// Returns a copy with input-referred read noise scaled by `read_noise_scale` (used for
    /// per-trial domain randomization while keeping the unscaled instance for controller-visible
    /// nominal noise-floor estimates).
    #[inline]
    pub fn with_read_noise_scale(mut self, read_noise_scale: f64) -> Self {
        let s = read_noise_scale.max(0.05);
        self.read_sigma_dn *= s;
        self.read_sigma_e *= s;
        self.read_var_norm *= s * s;
        self
    }

    /// Expected normalized-ADC pixel variance at mean signal `mu_norm` after averaging `coadd`
    /// independent frames.
    #[inline]
    pub fn pixel_var_norm(&self, mu_norm: f64, coadd: u8) -> f64 {
        let k = f64::from(coadd.clamp(1, 8));
        (self.shot_a_norm * mu_norm.clamp(0.0, 1.0) + self.read_var_norm) / k
    }

    /// Expected normalized-ADC mean signal for scene-linear radiance `lin` and optical
    /// `throughput` (`1.0` for full-aperture CDAF, `0.5` for masked half-pupil PDAF).
    #[inline]
    pub fn signal_scale(&self, throughput: f64) -> f64 {
        self.white_headroom * self.underexposure * throughput
    }

    /// Applies deterministic Poisson-Gaussian shot + read noise and 14-bit ADC saturation
    /// (`<= 1.0`, signed black-subtracted floor `-0.5`) to `src` linear radiance pixels.
    pub fn sample_noisy_into(
        &self,
        src: &[f32],
        dst: &mut [f32],
        throughput: f64,
        coadd: u8,
        rng: &mut SimRng,
    ) {
        debug_assert_eq!(src.len(), dst.len());
        let scale = self.signal_scale(throughput);
        let inv_k = 1.0 / f64::from(coadd.clamp(1, 8));
        let a = self.shot_a_norm * inv_k;
        let b = self.read_var_norm * inv_k;
        for (&lin, out) in src.iter().zip(dst.iter_mut()) {
            let mu = (f64::from(lin).max(0.0)) * scale;
            // Clamp shot-noise variance at full-well saturation; still draw RNG for determinism.
            let mu_well = mu.min(1.0);
            let sd = (a * mu_well + b).sqrt();
            let y = (mu + sd * rng.standard_normal()) as f32;
            *out = y.clamp(SIGNED_ADC_FLOOR, 1.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gr_fw::CameraModel;

    fn repo_cal_path() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/sensor_noise_calibration.json")
    }

    #[test]
    fn loads_real_calibration_and_matches_empirical_ptc_and_modes() {
        let cal = SensorNoiseCalibration::load(repo_cal_path()).unwrap();
        assert!((cal.imx293_sat_dn - 16_250.0).abs() < 5.0);
        assert!((cal.imx571_sat_dn - 16_253.0).abs() < 1.0);
        assert!((cal.imx571_base_gain_dn_per_e - 0.59622).abs() < 1e-5);
        assert!((cal.imx571_base_ob_read_sigma_dn - 1.752).abs() < 1e-5);
        assert_eq!(cal.imx293_active_to_ob_ratios.len(), 3); // eff ISO 100, 625, 800

        let gr3 = CameraModel::Kb588.spec();
        let gr4 = CameraModel::Kb636.spec();

        let mut prev_var = 0.0;
        for &ev in &DEFAULT_EV_LADDER {
            let ob = cal.exposure_for(&gr3, ev, 2.8, ReadNoiseMode::OpticalBlack);
            let nr = cal.exposure_for(&gr3, ev, 2.8, ReadNoiseMode::ActiveAreaPostNr);
            let v_ob = ob.pixel_var_norm(0.18 * ob.white_headroom, 1);
            assert!(v_ob > prev_var, "noise must rise as EV drops (ev={ev})");
            prev_var = v_ob;
            assert!(
                nr.read_sigma_dn < ob.read_sigma_dn,
                "active-area post-NR read sigma should be below OB at ev={ev}: {} vs {}",
                nr.read_sigma_dn,
                ob.read_sigma_dn
            );
            if ev >= 6.0 {
                assert_eq!(ob.provenance, NoiseProvenance::EmpiricalDngFit);
                assert!(!ob.is_extrapolated);
            } else {
                assert_eq!(ob.provenance, NoiseProvenance::EmpiricalDngExtrapolated);
                assert!(ob.is_extrapolated);
            }
        }

        // At EV 12 (ISO 100), IMX571 matches its exact empirical OB anchor; at EV -4, BSI IMX571
        // has lower pixel noise variance than FSI IMX293.
        let g4_12 = cal.exposure_for(&gr4, 12.0, 2.8, ReadNoiseMode::OpticalBlack);
        assert_eq!(g4_12.iso, 100);
        assert!((g4_12.read_sigma_dn - 1.752).abs() < 1e-9);
        assert_eq!(
            g4_12.provenance,
            NoiseProvenance::Imx571MonoBaseAnchorCmosScaled
        );
        let g3_m4 = cal.exposure_for(&gr3, -4.0, 2.8, ReadNoiseMode::OpticalBlack);
        let g4_m4 = cal.exposure_for(&gr4, -4.0, 2.8, ReadNoiseMode::OpticalBlack);
        assert!(g4_m4.pixel_var_norm(0.12, 1) < g3_m4.pixel_var_norm(0.12, 1));
        assert!(
            (g3_m4.pixel_var_norm(0.12, 4) * 4.0 - g3_m4.pixel_var_norm(0.12, 1)).abs() < 1e-12
        );
    }

    #[test]
    fn rejects_wrong_schema_version() {
        let err = SensorNoiseCalibration::from_json_str(
            r#"{"schema_version":"2.0.0","empirical_iso_scaling_fits":{
                "imx293_gr_shot_gain_detrend_all_clean":{"n_samples":1,"eff_iso_range":[100,800],"value_at_eff_iso_100":1.0,"log2_slope_per_stop":1.0,"rmse_log2_stops":0.1},
                "imx293_gr_shot_gain_detrend_eff_iso_le_250":{"n_samples":1,"eff_iso_range":[100,250],"value_at_eff_iso_100":1.0,"log2_slope_per_stop":1.0,"rmse_log2_stops":0.1},
                "imx293_top_ob_read_sigma_dn_all":{"n_samples":1,"eff_iso_range":[100,800],"value_at_eff_iso_100":1.0,"log2_slope_per_stop":1.0,"rmse_log2_stops":0.1},
                "imx293_points":[]},"samples":[]}"#,
        )
        .unwrap_err();
        assert!(matches!(err, NoiseCalibrationError::UnsupportedSchema(_)));
    }
}
