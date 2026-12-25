//! Minimal `no_std` `f64` math shim backed by `libm` when the `std` feature is disabled.

#[cfg(not(feature = "std"))]
pub(crate) trait FloatExt {
    fn round(self) -> f64;
    fn floor(self) -> f64;
    fn sqrt(self) -> f64;
    fn exp2(self) -> f64;
    fn log2(self) -> f64;
    #[cfg(feature = "alloc")]
    fn ceil(self) -> f64;
    #[cfg(feature = "alloc")]
    fn exp(self) -> f64;
    #[cfg(feature = "alloc")]
    fn ln(self) -> f64;
    #[cfg(feature = "alloc")]
    fn hypot(self, other: f64) -> f64;
    #[cfg(feature = "alloc")]
    fn powi(self, n: i32) -> f64;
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
    #[cfg(feature = "alloc")]
    #[inline]
    fn ceil(self) -> f64 {
        libm::ceil(self)
    }
    #[cfg(feature = "alloc")]
    #[inline]
    fn exp(self) -> f64 {
        libm::exp(self)
    }
    #[cfg(feature = "alloc")]
    #[inline]
    fn ln(self) -> f64 {
        libm::log(self)
    }
    #[cfg(feature = "alloc")]
    #[inline]
    fn hypot(self, other: f64) -> f64 {
        libm::hypot(self, other)
    }
    #[cfg(feature = "alloc")]
    #[inline]
    fn powi(self, n: i32) -> f64 {
        libm::pow(self, f64::from(n))
    }
}
