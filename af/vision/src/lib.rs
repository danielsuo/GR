//! Core 3 ARMv7-A Cortex-A7 NEON `q7x8` INT8 convolution kernels for
//! `PersonHead-Nano` (depthwise 3x3 CHW8 `4+4+1` + pointwise 1x1 `4x32` +
//! saturating `vqrdmulh.s32`/`vrshl.s32` requantization) alongside a portable
//! scalar `i32`-accumulated reference (zero ARMv8.2 `SDOT`).

pub mod q7x8;
