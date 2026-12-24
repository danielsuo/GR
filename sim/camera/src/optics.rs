use gr_fw::OpticsSpec;
use serde::{Deserialize, Serialize};

/// Rendered foreground-subject sharpness summary returned by a [`ForwardOpticsEvaluator`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OpticsSample {
    /// Geometric defocus blur-circle diameter `b = |Δz'| / N` in micrometers.
    pub blur_diameter_um: f64,
    /// In-focus peak MTF50 in cycles per pixel.
    pub peak_mtf50_cy_px: f64,
    /// Achieved MTF50 in cycles per pixel at the given defocus.
    pub mtf50_cy_px: f64,
    /// Ratio `mtf50_cy_px / peak_mtf50_cy_px` in `[0.0, 1.0]`.
    pub mtf50_ratio: f64,
}

/// Pluggable forward-optics sharpness evaluator seam.
///
/// Ships [`AnalyticDefocusOptics`] (diffraction/lens+pixel Gaussian in-focus PSF multiplied
/// by the circular-aperture pillbox defocus OTF `2 J_1(π b f) / (π b f)`). A real-image
/// 2D split-pupil + depth-map renderer can plug in by implementing this exact trait.
pub trait ForwardOpticsEvaluator {
    fn evaluate_sharpness(
        &self,
        optics: &OpticsSpec,
        aperture_f: f64,
        defocus_um: f64,
    ) -> OpticsSample;
}

/// Physical circular-aperture defocus MTF50 model.
///
/// Combines an in-focus Gaussian system PSF (`σ_0` in µm, capturing diffraction at `λ = 0.55 µm`,
/// lens aberrations, and pixel aperture) with the geometric pillbox defocus OTF
/// `H_def(f) = 2 J_1(π b f) / (π b f)` clamped at its first zero (`x_0 ≈ 3.8317`) to exclude
/// spurious phase-reversed resolution.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AnalyticDefocusOptics {
    /// Reference wavelength in micrometers (default `0.55 µm`, green).
    pub wavelength_um: f64,
    /// Residual lens + pixel-aperture Gaussian sigma in pixels (default `0.62 px`).
    pub base_sigma_px: f64,
}

impl Default for AnalyticDefocusOptics {
    fn default() -> Self {
        Self {
            wavelength_um: 0.55,
            base_sigma_px: 0.62,
        }
    }
}

/// First positive zero of `J_1(x)`.
const J1_FIRST_ZERO: f64 = 3.831_705_970_207_512;

/// Computes `2 * J_1(x) / x` accurately on `[0, J1_FIRST_ZERO]` via convergent power series
/// (max truncation error `< 1e-12` at `x = 3.8317`), returning `0.0` at or past the first zero.
#[inline]
fn jinc_first_lobe(x: f64) -> f64 {
    if x <= 1e-6 {
        return 1.0;
    }
    if x >= J1_FIRST_ZERO {
        return 0.0;
    }
    let z = -0.25 * x * x;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..=10 {
        let kf = k as f64;
        term *= z / (kf * (kf + 1.0));
        sum += term;
    }
    sum.clamp(0.0, 1.0)
}

impl ForwardOpticsEvaluator for AnalyticDefocusOptics {
    fn evaluate_sharpness(
        &self,
        optics: &OpticsSpec,
        aperture_f: f64,
        defocus_um: f64,
    ) -> OpticsSample {
        let n = aperture_f.max(1.0);
        let blur_um = defocus_um.abs() / n;
        // Airy disk Gaussian approximation sigma_diff ≈ 0.42 * lambda * N.
        let sigma_diff_um = 0.42 * self.wavelength_um * n;
        let sigma_base_um = self.base_sigma_px * optics.pixel_pitch_um;
        let sigma0_um = sigma_diff_um.hypot(sigma_base_um);

        // Gaussian MTF(f) = exp(-2 * pi^2 * sigma0^2 * f^2) == 0.5 at f_peak.
        let two_pi_sq_s2 =
            2.0 * std::f64::consts::PI * std::f64::consts::PI * sigma0_um * sigma0_um;
        let f_peak_cy_um = (std::f64::consts::LN_2 / two_pi_sq_s2).sqrt();
        let peak_mtf50_cy_px = f_peak_cy_um * optics.pixel_pitch_um;

        if blur_um <= 1e-9 {
            return OpticsSample {
                blur_diameter_um: 0.0,
                peak_mtf50_cy_px,
                mtf50_cy_px: peak_mtf50_cy_px,
                mtf50_ratio: 1.0,
            };
        }

        // MTF(f) is strictly decreasing from 1.0 at f=0 to <= 0.5 at hi.
        let pi_b = std::f64::consts::PI * blur_um;
        let mut lo = 0.0;
        let mut hi = f_peak_cy_um.min(J1_FIRST_ZERO / pi_b);
        for _ in 0..28 {
            let mid = 0.5 * (lo + hi);
            let mtf = (-two_pi_sq_s2 * mid * mid).exp() * jinc_first_lobe(pi_b * mid);
            if mtf > 0.5 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let f50_cy_um = 0.5 * (lo + hi);
        let ratio = (f50_cy_um / f_peak_cy_um).clamp(0.0, 1.0);
        OpticsSample {
            blur_diameter_um: blur_um,
            peak_mtf50_cy_px,
            mtf50_cy_px: f50_cy_um * optics.pixel_pitch_um,
            mtf50_ratio: ratio,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gr_fw::CameraModel;

    #[test]
    fn mtf50_ratio_is_unit_at_focus_symmetric_and_strictly_decreasing() {
        let eval = AnalyticDefocusOptics::default();
        let optics = CameraModel::Kb588.spec().optics;
        let s0 = eval.evaluate_sharpness(&optics, 2.8, 0.0);
        assert!((s0.mtf50_ratio - 1.0).abs() < 1e-12);
        assert!(s0.peak_mtf50_cy_px > 0.15 && s0.peak_mtf50_cy_px < 0.5);

        let mut prev = s0.mtf50_ratio;
        for dz in [5.0, 11.2, 22.4, 33.6, 53.2, 100.0, 300.0, 1000.0] {
            let pos = eval.evaluate_sharpness(&optics, 2.8, dz);
            let neg = eval.evaluate_sharpness(&optics, 2.8, -dz);
            assert_eq!(pos.mtf50_ratio, neg.mtf50_ratio);
            assert!(
                pos.mtf50_ratio < prev,
                "dz={dz}: {} >= {prev}",
                pos.mtf50_ratio
            );
            assert!(pos.mtf50_ratio >= 0.0);
            prev = pos.mtf50_ratio;
        }
        // At 1 CoC_crit (22.4 um -> b = 8 um), sharpness is still meaningfully high (~0.6-0.9).
        let s_crit = eval.evaluate_sharpness(&optics, 2.8, 22.4);
        assert!(s_crit.mtf50_ratio > 0.6 && s_crit.mtf50_ratio < 0.95);
        // At severe defocus (300 um), sharpness collapses below 0.15.
        assert!(eval.evaluate_sharpness(&optics, 2.8, 300.0).mtf50_ratio < 0.15);
    }
}
