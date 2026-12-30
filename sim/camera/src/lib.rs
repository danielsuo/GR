//! Ricoh GR III (`KB588`), GR IIIx (`KB609`), and GR IV (`KB636`) camera physics plant:
//! stepping-motor & leadscrew backlash hysteresis, defocus optics / MTF50, IMX293/IMX571
//! noise scaling, 1D L/R PDAF + dual-band CDAF `STAT` readout, 4-tier live-view FPS ladder,
//! SR-gyro smear, and deterministic PRNG.

pub mod gr4_plant;
mod noise;
mod optics;
mod optics2d;
mod plant;
pub mod profile_loader;
mod rng;
mod sensor;
mod stats2d;
pub mod whole_system;

pub use gr_af_core::{
    plan_canonical_near_via, profiles, ActuatorKind, ActuatorSpec, AfCommand, AfController,
    AfFrameRateTier, AfObservation, AfStatus, BodySpec, CameraProfile, CdafDetail, CdafSample,
    CfaPattern, ComputeEnvelope, ComputeIsa, ControllerContext, FocusLimiter, ImuSpec,
    LensSpec as ProfileLensSpec, MotorDir, OperatingKnob, OperatingMode, PdafZoneSample,
    PhaseArraySpec, PhaseDetectSpec, ProfileError, SensorSpec, Stabilization,
};
pub use noise::{
    CalibratedExposure, Log2IsoFit, NoiseCalibrationError, NoiseProvenance, ReadNoiseMode,
    SensorNoiseCalibration, ADC_CLIP_THRESHOLD, DEFAULT_EV_LADDER, DEFAULT_WHITE_HEADROOM,
};
pub use optics::{AnalyticDefocusOptics, ForwardOpticsEvaluator, OpticsSample};
pub use optics2d::{
    inpaint_invalid, split_pupil_k_pd_um_per_px, CachedPatchRenderer, LayeredScenePatch,
    NoiselessFrame, OccludedPatchInput, PatchGeometry, RenderedPupils2d, MAX_APERTURE_F,
    MIN_APERTURE_F,
};
pub use plant::{LeadscrewPlant, MoveReceipt, PlantConfig, SafetyBoundsViolation};
pub use profile_loader::{
    actuator_from_fw_lens, fw_lens_from_profile, fw_optics_from_profile, load_camera_profile,
    load_camera_profile_file, lookup_preset_profile, parse_camera_profile_toml, preset_ids,
    profile_for_model, profile_toml_stem, workspace_profiles_dir, ProfileLoadError,
};
pub use rng::{SimRng, SplitMix64};
pub use sensor::{
    live_view_exposure_and_iso, sample_sensor_frame, FrameStimulus, SensorNoiseModel,
    CDAF_SIGMA_HI_UM, CDAF_SIGMA_LO_UM, DEFAULT_SHUTTER_LAG_MS,
};
pub use stats2d::{
    compute_cdaf_2d, correlate_1d_rows, roi_has_any_pdaf, roi_tile_centers_norm,
    sample_observation_2d, CorrelationMode, PdafZoneInput, PhaseCorrelationResult, ReadoutParams,
    ReadoutScratch, RenderedPatchEvaluator, SubjectMtfReference, PDAF_HALF_PUPIL_THROUGHPUT,
};
