#![no_std]

//! `#![no_std]` (`+ alloc`) autofocus contract and controllers for Ricoh GR
//! III (`KB588`), GR IIIx (`KB609`), and GR IV (`KB636`).
//!
//! This crate intentionally has **zero** dependency on `sim/camera`,
//! `sim/world`, or `sim/eval`, enforcing at compile time that controllers can
//! observe only [`AfObservation`] and [`ControllerContext`] and never hidden
//! ground-truth scene or plant state.

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

#[cfg(feature = "alloc")]
mod cdaf2d;
#[cfg(feature = "alloc")]
mod controller;
pub mod gr4;
#[cfg(feature = "alloc")]
mod gr4_controllers;
pub mod gr4_frontier;
#[cfg(not(feature = "std"))]
mod math;
mod types;

#[cfg(feature = "alloc")]
pub use controller::{CandidateController, CandidateParams, StockController};
pub use gr4::{
    decode_core3_seqlock_prior, decode_core3_seqlock_q16, encode_zaf_strip_u16,
    gr4_aperture_stopdown_ms, gr4_caf_gain_q13, gr4_decide_caf_rate,
    gr4_distance_to_pulses_from_inf, gr4_exposure_time_s, gr4_idle_lv_mode,
    gr4_mode0_pre_s1_move_energy, gr4_motor_drive_ms, gr4_motor_drive_profile,
    gr4_pdaf_flux_e_per_s, gr4_pdaf_photoelectrons, gr4_pdaf_snr, gr4_retail_caf_mode,
    gr4_retail_caf_mode_from_gains, gr4_s2_break_color_avg_ms, gr4_s2_shutter_open_breakdown,
    gr4_stepdown_caf_rate, Core3PriorQ16, Core3SeqlockBox, Core3SeqlockFallback, Core3SeqlockRead,
    Gr4AfCommand, Gr4ControllerContext, Gr4ModeTiming, Gr4PdspClass, Gr4S2LatencyBreakdown,
    Gr4SensorMode, Gr4SyncClock, Gr4ZafRawStrips, PdafCorrCurve, PreS1MotorCmd, SensorModeRequest,
    SubjectPrior, ZafCorrProfile49, GR4_APERTURE_SETTLE_TOTAL_MS, GR4_APERTURE_STEP_PPS,
    GR4_APERTURE_STOPDOWN_PULSES, GR4_CAF_DARK_SVR1_GAIN_Q13, GR4_CAF_ENTRY_GAIN_Q13,
    GR4_CAF_SCAN_PPS, GR4_CAF_STEPDOWN_GAIN_Q13, GR4_COARSE_CAF_STEP_PULSES, GR4_COLD_MAX_PPS,
    GR4_CORE3_SEQLOCK_MAGIC, GR4_CORE3_SEQLOCK_MAX_AGE_FRAMES, GR4_CORE3_SEQLOCK_MAX_BOXES,
    GR4_CORE3_SEQLOCK_MAX_RETRIES, GR4_CORE3_SEQLOCK_VERSION, GR4_FINE_CAF_STEP_PULSES,
    GR4_GAIN_Q13_UNITY, GR4_IMX571_READ_NOISE_E, GR4_INF_PULSE, GR4_MIN_COMPUTE_MS,
    GR4_MODE0_6STEP_ACCEL_EXTRA_MS, GR4_NOMINAL_BACKLASH_PULSES, GR4_PDAF_FLUX_EV2_E_PER_S,
    GR4_PRE_S1_COIL_W_HIGH, GR4_PRE_S1_COIL_W_LOW, GR4_PRE_S1_COIL_W_TYP,
    GR4_PRE_S1_DEADBAND_PULSES, GR4_PRE_S1_DUTY_WINDOW_MS, GR4_PRE_S1_MAX_DUTY,
    GR4_PRE_S1_MIN_COOLDOWN_MS, GR4_PRE_S1_MIN_PERIOD_MS, GR4_PRE_S1_MIN_STABLE_MS,
    GR4_PRIMARY_RO_CAVE_BYTES, GR4_PYRAMID_RO_EXT_ADDR, GR4_PYRAMID_RO_EXT_BYTES, GR4_RAMP_MS,
    GR4_S2_OPEN_BASE_MS, GR4_S2_SLVSEC_REINIT_MS, GR4_S2_SVR_PENALTY_MS,
    GR4_SECONDARY_RO_CAVE_BYTES, GR4_SETTLE_MS, GR4_SOFT_MAX_PULSE, GR4_SOFT_MIN_PULSE,
    GR4_TOTAL_RO_CAVE_BYTES, GR4_UM_PER_PULSE, GR4_USABLE_STROKE_PULSES, GR4_ZAF_COMPUTE_MS,
    GR4_ZAF_CORR_TAPS, GR4_ZAF_RAW_CAP, GR4_ZAF_RAW_MAX_ROWS, GR4_ZAF_RAW_MAX_W, GR4_ZAF_SLEW_PPS,
    GR4_ZAF_U16_CLIP, GR4_ZAF_U16_PEDESTAL, GR4_ZAF_U16_SCALE, GR4_ZAF_WAVE_RING_SLOTS,
    PDAF_CORR_CURVE_BINS,
};
#[cfg(feature = "alloc")]
pub use gr4::{AfFrameObs, Gr4AfController};
#[cfg(feature = "alloc")]
pub use gr4_controllers::{
    extract_cdaf_fv, Gr4Day0Controller, Gr4Day0Params, Gr4Day0Rung, Gr4LadderController,
    StockGr4Params, StockGr4V121,
};
pub use gr4_frontier::{
    gr4_correlate_raw_strips, gr4_frontier_state_bytes, gr4_upgrade_zaf_with_raw,
    Gr4FrontierController, Gr4FrontierCtx, Gr4FrontierFrame, Gr4FrontierParams, Gr4FrontierRung,
    Gr4FrontierTune, Gr4RawPyramidEst, FRONTIER_POST_BINS, RAW_PYR_FULL, RAW_PYR_MULTISCALE,
    RAW_PYR_NEAR_CLUSTER,
};
pub use types::{
    plan_canonical_near_via, AfCommand, AfFrameRateTier, AfStatus, CdafDetail, CdafSample,
    ControllerContext, FocusLimiter, MotorDir, PdafZoneSample, SubjectHint, SubjectKind,
    NOMINAL_CDAF_SIGMA_HI_UM, NOMINAL_CDAF_SIGMA_LO_UM,
};
#[cfg(feature = "alloc")]
pub use types::{AfController, AfObservation};
