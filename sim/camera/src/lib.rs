//! Ricoh GR III (`KB588`), GR IIIx (`KB609`), and GR IV (`KB636`) camera physics plant:
//! stepping-motor & leadscrew backlash hysteresis, defocus optics / MTF50, IMX293/IMX571
//! noise scaling, 1D L/R PDAF + dual-band CDAF `STAT` readout, 4-tier live-view FPS ladder,
//! SR-gyro smear, and deterministic PRNG.

mod optics;
mod plant;
mod rng;
mod sensor;

pub use gr_af_core::{
    plan_canonical_near_via, AfCommand, AfController, AfFrameRateTier, AfObservation, AfStatus,
    CdafSample, ControllerContext, FocusLimiter, MotorDir, PdafZoneSample,
};
pub use optics::{AnalyticDefocusOptics, ForwardOpticsEvaluator, OpticsSample};
pub use plant::{LeadscrewPlant, MoveReceipt, PlantConfig, SafetyBoundsViolation};
pub use rng::{SimRng, SplitMix64};
pub use sensor::{
    live_view_exposure_and_iso, sample_sensor_frame, FrameStimulus, SensorNoiseModel,
    CDAF_SIGMA_HI_UM, CDAF_SIGMA_LO_UM, DEFAULT_SHUTTER_LAG_MS,
};
