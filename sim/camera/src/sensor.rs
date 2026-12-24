//! Sensor readout, IMX293/IMX571 noise scaling, 1D L/R masked-pixel PDAF, dual-band
//! SC2000A `STAT` CDAF, and SR-gyro smear simulation.

use crate::plant::LeadscrewPlant;
use crate::rng::SimRng;
use gr_af_core::{
    AfFrameRateTier, AfObservation, CdafSample, PdafZoneSample, NOMINAL_CDAF_SIGMA_HI_UM,
    NOMINAL_CDAF_SIGMA_LO_UM,
};
use gr_fw::{CameraSpec, OpticsSpec};
use serde::{Deserialize, Serialize};

/// High-frequency CDAF Gaussian half-width (`σ_hi`) in micrometers at f/2.8.
pub const CDAF_SIGMA_HI_UM: f64 = NOMINAL_CDAF_SIGMA_HI_UM;
/// Low-frequency CDAF Gaussian half-width (`σ_lo`) in micrometers at f/2.8 (DfD capture basin).
pub const CDAF_SIGMA_LO_UM: f64 = NOMINAL_CDAF_SIGMA_LO_UM;
/// Default leaf-shutter release lag from AF lock to exposure midpoint (ms).
pub const DEFAULT_SHUTTER_LAG_MS: f64 = 45.0;

/// Relative sensor SNR model for IMX293 (FSI) vs IMX571 (BSI), normalized to IMX293 = `1.0`.
/// Can be replaced or scaled from `data/sensor_noise_calibration.json` once calibrated.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SensorNoiseModel {
    pub quantum_efficiency: f64,
    pub read_noise_e: f64,
    pub snr_gain: f64,
}

impl SensorNoiseModel {
    pub fn from_optics(optics: &OpticsSpec) -> Self {
        let snr_gain =
            (optics.quantum_efficiency / 0.50).sqrt() * (1.5 / optics.read_noise_e).powf(0.25);
        Self {
            quantum_efficiency: optics.quantum_efficiency,
            read_noise_e: optics.read_noise_e,
            snr_gain,
        }
    }
}

/// Maps scene EV and 4-tier live-view AF frame-rate tier to `(exposure_us, iso)`.
pub fn live_view_exposure_and_iso(ev: f64, tier: AfFrameRateTier) -> (u32, u32) {
    let max_exp_us = (tier.frame_dt_ms() * 950.0) as u32;
    let (exp, iso) = if ev >= 11.0 {
        (2_000, 100)
    } else if ev >= 7.0 {
        (8_000, 200)
    } else if ev >= 4.0 {
        (15_000, 800)
    } else if ev >= 1.5 {
        (30_000, 3200)
    } else if ev >= -0.25 {
        (60_000, 6400)
    } else {
        (120_000, 12800)
    };
    (exp.min(max_exp_us), iso)
}

/// Instantaneous physical scene stimulus presented to the camera sensor at one exposure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameStimulus {
    pub spec: CameraSpec,
    pub timestamp_ms: f64,
    pub z_fg_um: f64,
    pub bg_plane: Option<(f64, f64)>,
    pub fg_zone_count: usize,
    pub roi_norm: [f64; 2],
    pub aperture_f: f64,
    pub ev: f64,
    pub iso: u32,
    pub exposure_us: u32,
    pub tier: AfFrameRateTier,
    pub k_pd_err: f64,
    pub pdaf_base_sigma_um: f64,
    pub pdaf_contrast: f64,
    pub hv_ratio: f64,
    pub periodic_alias: Option<(f64, f64)>,
    pub specular_zones: usize,
    pub cdaf_sig_amp: f64,
    pub cdaf_noise_floor: f64,
    pub cdaf_noise_floor_est: f64,
    pub base_gyro_rad_s: f64,
    pub shake_burst: (f64, f64, f64),
}

/// Samples a single observable [`AfObservation`] (3x3 1D L/R PDAF + dual-band CDAF `STAT` +
/// SR-gyro angular velocity) from `plant` and `stim`, preserving exact deterministic RNG order.
pub fn sample_sensor_frame(
    plant: &LeadscrewPlant,
    stim: &FrameStimulus,
    coadded_frames: u8,
    rng: &mut SimRng,
) -> AfObservation {
    let k = coadded_frames.clamp(1, 8);
    let sqrt_k = f64::from(k).sqrt();
    let z_lens = plant.optical_um();

    // SR-gyro angular velocity (rad/s) during exposure.
    let (p_spike, s_lo, s_hi) = stim.shake_burst;
    let omega = if p_spike > 0.0 && rng.bernoulli(p_spike) {
        rng.uniform(s_lo, s_hi)
    } else {
        (stim.base_gyro_rad_s + rng.normal(0.0, stim.base_gyro_rad_s * 0.35)).abs()
    };
    let angle = rng.uniform(0.0, std::f64::consts::TAU);
    let gyro_rad_s = [omega * angle.cos(), omega * angle.sin()];
    let smear_px = omega * (f64::from(stim.exposure_us) * 1e-6) * stim.spec.optics.px_per_rad();

    // 3x3 multi-zone 1D PDAF observation.
    let mut pdaf_zones = Vec::with_capacity(9);
    const OFFSETS: [(f64, f64, f64); 9] = [
        (0.0, 0.0, 1.0),
        (-0.015, 0.0, 0.92),
        (0.015, 0.0, 0.92),
        (0.0, -0.015, 0.90),
        (0.0, 0.015, 0.90),
        (-0.025, -0.025, 0.78),
        (0.025, -0.025, 0.78),
        (-0.025, 0.025, 0.78),
        (0.025, 0.025, 0.78),
    ];

    for (idx, &(dx, dy, roi_weight)) in OFFSETS.iter().enumerate() {
        let zx = (stim.roi_norm[0] + dx).clamp(0.0, 1.0);
        let zy = (stim.roi_norm[1] + dy).clamp(0.0, 1.0);
        if !stim.spec.pdaf.contains_normalized(zx, zy) {
            pdaf_zones.push(PdafZoneSample {
                zone_id: idx as u8,
                in_pdaf_region: false,
                phase_defocus_um: 0.0,
                confidence: 0.0,
                contrast_l: 0.0,
                contrast_r: 0.0,
                sigma_um: 999.0,
                pkr: 0.0,
                hv_ratio: stim.hv_ratio,
                clipped_fraction: 0.0,
                roi_weight,
            });
            continue;
        }

        // 1D horizontal-only PDAF blindness on horizontal stripes (both IMX293 & IMX571).
        if stim.spec.pdaf.horizontal_disparity_only && stim.hv_ratio < 0.10 {
            let noise_c = rng.uniform(0.1, 0.8);
            pdaf_zones.push(PdafZoneSample {
                zone_id: idx as u8,
                in_pdaf_region: true,
                phase_defocus_um: rng.uniform(-300.0, 300.0),
                confidence: rng.uniform(0.0, 0.05),
                contrast_l: noise_c,
                contrast_r: noise_c * rng.uniform(0.8, 1.2),
                sigma_um: 999.0,
                pkr: rng.uniform(0.01, 0.07),
                hv_ratio: stim.hv_ratio,
                clipped_fraction: 0.0,
                roi_weight,
            });
            continue;
        }

        let (z_target, c_mult) = match stim.bg_plane {
            Some((z_bg, mult)) if idx >= stim.fg_zone_count => (z_bg, mult),
            _ => (stim.z_fg_um, 1.0),
        };
        let err = z_target - z_lens;
        // Beyond ~1600 um defocus, masked-pixel 1D PDAF waveform blurs and grows noisy.
        let defocus_growth = 1.0 + err.abs() / 420.0;
        let eff_sd = (stim.pdaf_base_sigma_um * defocus_growth) / (sqrt_k * c_mult.sqrt());
        let base_c = stim.pdaf_contrast * c_mult * sqrt_k / (1.0 + err.abs() / 1400.0);
        let contrast_l = (base_c * (1.0 + rng.normal(0.0, 0.08))).max(0.05);
        let contrast_r = (base_c * (1.0 + rng.normal(0.0, 0.08))).max(0.05);

        // Clipped neon/point-light speculars create bright, biased asymmetric bokeh discs.
        if idx >= 9usize.saturating_sub(stim.specular_zones) {
            let bias_sign = if rng.bernoulli(0.5) { 1.0 } else { -1.0 };
            let bias = bias_sign * rng.uniform(110.0, 220.0);
            pdaf_zones.push(PdafZoneSample {
                zone_id: idx as u8,
                in_pdaf_region: true,
                phase_defocus_um: err * (1.0 + stim.k_pd_err) + bias + rng.normal(0.0, eff_sd),
                confidence: 0.78,
                contrast_l: contrast_l * 3.8,
                contrast_r: contrast_r * 3.2,
                sigma_um: (eff_sd * 0.45).max(8.0),
                pkr: 0.42,
                hv_ratio: stim.hv_ratio,
                clipped_fraction: rng.uniform(0.28, 0.65),
                roi_weight,
            });
            continue;
        }

        if let Some((alias_um, alias_p)) = stim.periodic_alias {
            let aliased = rng.bernoulli(alias_p);
            let shift = if aliased {
                if rng.bernoulli(0.5) {
                    alias_um
                } else {
                    -alias_um
                }
            } else {
                0.0
            };
            let pkr = if aliased {
                rng.uniform(0.06, 0.14)
            } else {
                rng.uniform(0.12, 0.18)
            };
            pdaf_zones.push(PdafZoneSample {
                zone_id: idx as u8,
                in_pdaf_region: true,
                phase_defocus_um: err * (1.0 + stim.k_pd_err) + shift + rng.normal(0.0, eff_sd),
                confidence: 0.72,
                contrast_l,
                contrast_r,
                sigma_um: eff_sd,
                pkr,
                hv_ratio: stim.hv_ratio,
                clipped_fraction: 0.01,
                roi_weight,
            });
            continue;
        }

        // Extreme defocus or low-light outlier cliff.
        let outlier = (eff_sd > 55.0 && rng.bernoulli(((eff_sd - 45.0) / 80.0).min(0.85)))
            || err.abs() > 2600.0;
        let (meas_err, pkr, conf) = if outlier {
            (
                rng.uniform(-350.0, 350.0),
                rng.uniform(0.05, 0.15),
                rng.uniform(0.05, 0.22),
            )
        } else {
            let m = err * (1.0 + stim.k_pd_err) + rng.normal(0.0, eff_sd);
            let pkr = (0.68 - eff_sd / 110.0 + rng.normal(0.0, 0.04)).clamp(0.08, 0.92);
            let conf = (1.0 / (1.0 + (eff_sd / 28.0).powi(2))).clamp(0.0, 0.99);
            (m, pkr, conf)
        };

        pdaf_zones.push(PdafZoneSample {
            zone_id: idx as u8,
            in_pdaf_region: true,
            phase_defocus_um: meas_err,
            confidence: conf,
            contrast_l,
            contrast_r,
            sigma_um: eff_sd,
            pkr,
            hv_ratio: stim.hv_ratio,
            clipped_fraction: rng.uniform(0.0, 0.04),
            roi_weight,
        });
    }

    // Dual-band CDAF contrast integral (with rotational smear attenuation & flicker).
    let atten_hi = (-(smear_px / 2.2).powi(2)).exp();
    let atten_lo = (-(smear_px / 6.5).powi(2)).exp();
    let err_fg = z_lens - stim.z_fg_um;
    let mut clean_hi =
        stim.cdaf_sig_amp * (-0.5 * (err_fg / CDAF_SIGMA_HI_UM).powi(2)).exp() * atten_hi;
    let mut clean_lo =
        stim.cdaf_sig_amp * (-0.5 * (err_fg / CDAF_SIGMA_LO_UM).powi(2)).exp() * atten_lo;
    if let Some((z_bg, mult)) = stim.bg_plane {
        let err_bg = z_lens - z_bg;
        // Background leaks into the ROI bandpass integral, producing a taller second peak.
        let bg_amp = stim.cdaf_sig_amp * (0.45 * mult);
        clean_hi += bg_amp * (-0.5 * (err_bg / CDAF_SIGMA_HI_UM).powi(2)).exp() * atten_hi;
        clean_lo += bg_amp * (-0.5 * (err_bg / CDAF_SIGMA_LO_UM).powi(2)).exp() * atten_lo;
    }
    let flicker = (1.0 + rng.normal(0.0, 0.035)).max(0.75);
    let nf = stim.cdaf_noise_floor;
    let sd_hi = (0.08 * nf + 0.02 * clean_hi) / sqrt_k;
    let sd_lo = (0.07 * nf + 0.02 * clean_lo) / sqrt_k;
    let fv_hi = (flicker * (clean_hi + nf) + rng.normal(0.0, sd_hi)).max(1e-3);
    let fv_lo = (flicker * (clean_lo + nf) + rng.normal(0.0, sd_lo)).max(1e-3);
    let luma = (flicker * (1.0 + rng.normal(0.0, 0.005))).max(0.1);

    AfObservation {
        timestamp_ms: stim.timestamp_ms,
        commanded_pulse: plant.motor_pulse(),
        motor_dir: plant.dir(),
        roi_norm: stim.roi_norm,
        pdaf_zones,
        cdaf: CdafSample {
            fv_hi,
            fv_lo,
            luma,
            noise_floor_est: stim.cdaf_noise_floor_est,
            detail: None,
        },
        ev: stim.ev,
        iso: stim.iso,
        exposure_us: stim.exposure_us,
        frame_dt_ms: stim.tier.frame_dt_ms(),
        coadded_frames: k,
        gyro_rad_s,
        aperture_f: stim.aperture_f,
        subject_hint: None,
    }
}
