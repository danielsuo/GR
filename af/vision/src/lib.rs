//! companion core ARMv7-A Cortex-A7 NEON `q7x8` INT8 `PersonHead-Nano` detector and
//! convolution kernels alongside a portable, bit-exact scalar `i32` reference.
//!
//! - With `--no-default-features` (or `--no-default-features --features neon`),
//!   the crate compiles as pure `core`-only `#![no_std]` with zero heap
//!   allocations (`kernels`, `person_head`, `decode`, `preprocess`, `weights`).
//! - With `feature = "alloc"` (enabled by default via `std`), the legacy
//!   `Vec`-backed `q7x8` block helpers used by `gr-core3-parity` are also
//!   exposed unchanged for 1:1 drop-in compatibility.

#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod afnn;
pub mod afqw;
pub mod decode;
pub mod gr4w;
pub mod models;
/// Target-specific ARM NEON execution backends (`cortex_a7`).
pub mod neon {
    pub use crate::afnn as cortex_a7;
}
pub mod kernels;
pub mod person_head;
pub mod preprocess;
#[cfg(feature = "alloc")]
pub mod q7x8;
pub mod tracker;
pub mod weights;

/// Active kernel backend label for the current build target.
pub const fn active_backend() -> &'static str {
    if cfg!(all(target_arch = "arm", feature = "neon")) {
        "armv7-neon"
    } else {
        "scalar-ref"
    }
}

pub use models::{
    DefocusNet, DefocusPred, FocusMoE, FocusMoEPred, FrameSliceU8, SceneNet, ScenePrior,
    SplitPupilNet, SplitPupilPred, SubjectHeadNet, SubjectHeadPred, TensorSliceI8,
    VisionModelError,
};
