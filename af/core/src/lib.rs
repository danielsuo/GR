#![no_std]

//! `#![no_std]` (`+ alloc`) autofocus contract and controllers for Ricoh GR
//! III (`KB588`), GR IIIx (`KB609`), and GR IV (`KB636`).
//!
//! This crate intentionally has **zero** dependency on `sim/camera`,
//! `sim/world`, or `sim/eval`, enforcing at compile time that controllers can
//! observe only [`AfObservation`] and [`ControllerContext`] and never hidden
//! ground-truth scene or plant state.

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod cdaf2d;
mod controller;
#[cfg(not(feature = "std"))]
mod math;
mod types;

pub use controller::{CandidateController, CandidateParams, StockController};
pub use types::{
    plan_canonical_near_via, AfCommand, AfController, AfFrameRateTier, AfObservation, AfStatus,
    CdafDetail, CdafSample, ControllerContext, FocusLimiter, MotorDir, PdafZoneSample, SubjectHint,
    SubjectKind, NOMINAL_CDAF_SIGMA_HI_UM, NOMINAL_CDAF_SIGMA_LO_UM,
};
