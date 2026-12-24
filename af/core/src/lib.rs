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
pub mod gr4;
mod gr4_controllers;
#[cfg(not(feature = "std"))]
mod math;
mod types;

pub use controller::{CandidateController, CandidateParams, StockController};
pub use gr4::{
    gr4_caf_gain_q13, gr4_decide_caf_rate, gr4_distance_to_pulses_from_inf, gr4_exposure_time_s,
    gr4_idle_lv_mode, gr4_motor_drive_ms, gr4_motor_drive_profile, gr4_pdaf_flux_e_per_s,
    gr4_pdaf_photoelectrons, gr4_pdaf_snr, gr4_retail_caf_mode, gr4_retail_caf_mode_from_gains,
    gr4_stepdown_caf_rate, AfFrameObs, Gr4AfCommand, Gr4AfController, Gr4ControllerContext,
    Gr4ModeTiming, Gr4PdspClass, Gr4SensorMode, Gr4SyncClock, PdafCorrCurve, PreS1MotorCmd,
    SensorModeRequest, SubjectPrior, GR4_CAF_DARK_SVR1_GAIN_Q13, GR4_CAF_ENTRY_GAIN_Q13,
    GR4_CAF_SCAN_PPS, GR4_CAF_STEPDOWN_GAIN_Q13, GR4_COARSE_CAF_STEP_PULSES,
    GR4_FINE_CAF_STEP_PULSES, GR4_GAIN_Q13_UNITY, GR4_IMX571_READ_NOISE_E, GR4_INF_PULSE,
    GR4_MIN_COMPUTE_MS, GR4_NOMINAL_BACKLASH_PULSES, GR4_PDAF_FLUX_EV2_E_PER_S, GR4_RAMP_MS,
    GR4_SETTLE_MS, GR4_SOFT_MAX_PULSE, GR4_SOFT_MIN_PULSE, GR4_UM_PER_PULSE,
    GR4_USABLE_STROKE_PULSES, GR4_ZAF_COMPUTE_MS, GR4_ZAF_SLEW_PPS, PDAF_CORR_CURVE_BINS,
};
pub use gr4_controllers::{
    extract_cdaf_fv, Gr4Day0Controller, Gr4Day0Params, Gr4Day0Rung, Gr4LadderController,
    StockGr4Params, StockGr4V121,
};
pub use types::{
    plan_canonical_near_via, AfCommand, AfController, AfFrameRateTier, AfObservation, AfStatus,
    CdafDetail, CdafSample, ControllerContext, FocusLimiter, MotorDir, PdafZoneSample, SubjectHint,
    SubjectKind, NOMINAL_CDAF_SIGMA_HI_UM, NOMINAL_CDAF_SIGMA_LO_UM,
};
