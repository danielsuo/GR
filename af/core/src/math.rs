//! Minimal `no_std` `f64` math shim backed by `libm` when the `std` feature is disabled.

#[cfg(not(feature = "std"))]
pub(crate) trait FloatExt {
    fn round(self) -> f64;
    fn floor(self) -> f64;
    fn sqrt(self) -> f64;
    fn exp2(self) -> f64;
    fn log2(self) -> f64;
    fn ceil(self) -> f64;
    fn exp(self) -> f64;
    fn ln(self) -> f64;
    fn hypot(self, other: f64) -> f64;
    fn powi(self, n: i32) -> f64;
    #[cfg(feature = "alloc")]
    fn powf(self, n: f64) -> f64;
}

#[cfg(not(feature = "std"))]
impl FloatExt for f64 {
    #[inline]
    fn round(self) -> f64 {
        libm::round(self)
    }
    #[inline]
    fn floor(self) -> f64 {
        libm::floor(self)
    }
    #[inline]
    fn sqrt(self) -> f64 {
        libm::sqrt(self)
    }
    #[inline]
    fn exp2(self) -> f64 {
        libm::exp2(self)
    }
    #[inline]
    fn log2(self) -> f64 {
        libm::log2(self)
    }
    #[inline]
    fn ceil(self) -> f64 {
        libm::ceil(self)
    }
    #[inline]
    fn exp(self) -> f64 {
        libm::exp(self)
    }
    #[inline]
    fn ln(self) -> f64 {
        libm::log(self)
    }
    #[inline]
    fn hypot(self, other: f64) -> f64 {
        libm::hypot(self, other)
    }
    #[inline]
    fn powi(self, n: i32) -> f64 {
        libm::pow(self, f64::from(n))
    }
    #[cfg(feature = "alloc")]
    #[inline]
    fn powf(self, n: f64) -> f64 {
        libm::pow(self, n)
    }
}

/// Deterministic `libm`-backed `exp(x)` for `f32` (identical across `std` and `no_std`).
#[inline]
pub fn exp_f32(x: f32) -> f32 {
    libm::expf(x)
}

/// Deterministic `libm`-backed natural log `ln(x)` for `f32`.
#[inline]
pub fn ln_f32(x: f32) -> f32 {
    libm::logf(x)
}

/// Deterministic `libm`-backed `sqrt(x)` for `f32`.
#[inline]
pub fn sqrt_f32(x: f32) -> f32 {
    libm::sqrtf(x)
}

/// Deterministic `libm`-backed `tanh(x)` for `f32`.
#[inline]
pub fn tanh_f32(x: f32) -> f32 {
    libm::tanhf(x)
}

/// Deterministic `libm`-backed `exp(x)` for `f64` (identical across `std` and `no_std`).
#[inline]
pub fn exp_f64(x: f64) -> f64 {
    libm::exp(x)
}

/// Deterministic `libm`-backed natural log `ln(x)` for `f64`.
#[inline]
pub fn ln_f64(x: f64) -> f64 {
    libm::log(x)
}

/// Deterministic `libm`-backed `ln(Gamma(x))` for `f64` (used for Student-t normalization).
#[inline]
pub fn lgamma_f64(x: f64) -> f64 {
    libm::lgamma(x)
}
