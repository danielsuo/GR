//! Minimal `no_std` `f64` math shim backed by `libm` when the `std` feature is disabled.

#[cfg(any(not(feature = "std"), feature = "cave"))]
pub(crate) trait FloatExt {
    fn round(self) -> f64;
    fn floor(self) -> f64;
    fn sqrt(self) -> f64;
    fn exp2(self) -> f64;
    fn log2(self) -> f64;
    #[cfg(not(feature = "cave"))]
    fn ceil(self) -> f64;
    #[cfg(not(feature = "cave"))]
    fn exp(self) -> f64;
    #[cfg(not(feature = "cave"))]
    fn ln(self) -> f64;
    #[cfg(not(feature = "cave"))]
    fn hypot(self, other: f64) -> f64;
    #[cfg(not(feature = "cave"))]
    fn powi(self, n: i32) -> f64;
}

#[cfg(any(not(feature = "std"), feature = "cave"))]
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
    #[cfg(not(feature = "cave"))]
    #[inline]
    fn ceil(self) -> f64 {
        libm::ceil(self)
    }
    #[cfg(not(feature = "cave"))]
    #[inline]
    fn exp(self) -> f64 {
        libm::exp(self)
    }
    #[cfg(not(feature = "cave"))]
    #[inline]
    fn ln(self) -> f64 {
        libm::log(self)
    }
    #[cfg(not(feature = "cave"))]
    #[inline]
    fn hypot(self, other: f64) -> f64 {
        libm::hypot(self, other)
    }
    #[cfg(not(feature = "cave"))]
    #[inline]
    fn powi(self, n: i32) -> f64 {
        libm::pow(self, f64::from(n))
    }
}
