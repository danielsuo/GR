//! Camera-agnostic `#![no_std]` autofocus research core.
//!
//! Zero dependency on firmware (`fw/*`) or simulator (`sim/*`) crates, zero `unsafe` code,
//! and optional `alloc` / `std` / `embedded-abi` features:
//! - [`profile`] & [`profiles`]: unit-explicit [`CameraProfile`] (`BodySpec`, `LensSpec`,
//!   `SensorSpec`, `PhaseDetectSpec`, `ActuatorSpec`, `ImuSpec`, `ComputeEnvelope`,
//!   `OperatingMode`, `OperatingKnob`) plus validated `const` presets mirroring `af/profiles/*.toml`.
//! - [`types`] & [`controller`]: closed-loop `AfController` trait, `BaselineAfController`, and
//!   phase + contrast/DfD + belief + backlash-aware `HybridAfController`.
//! - [`cdaf2d`]: `#![no_std]` 2D directional contrast & multi-zone focus-value helpers.
//! - [`readout`], [`ladder`], & [`frontier`]: multi-rate sensor readout & photon-budget models,
//!   lock-free vision seqlock decoder, raw `u16` split-pupil phase-strip pyramid correlator,
//!   ablation ladder, and fixed-point zero-FP/zero-heap `FrontierController`.

#![no_std]
#![cfg_attr(not(feature = "embedded-abi"), forbid(unsafe_code))]
#![cfg_attr(feature = "embedded-abi", deny(unsafe_code))]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod bayes;
#[cfg(feature = "alloc")]
pub mod cdaf2d;
#[cfg(feature = "alloc")]
pub mod controller;
pub mod frontier;
#[cfg(feature = "alloc")]
pub mod ladder;
pub mod math;
pub mod profile;
pub mod profiles;
pub mod readout;
pub mod types;

pub use bayes::{
    expected_laplace_dist_gain_um, gauss_band_prob, gauss_central_prob, AfqwFusionConfig,
    AfqwFusionDecision, AfqwFusionStats, AfqwHeadKind, AfqwLikelihoodKind, AfqwObservation,
    AfqwSceneSignature, BayesAfConfig, BayesBeliefSnapshot, BayesLevers, BayesPosterior1D,
    HeteroscedasticUpdate, NeuralCommitGuard, NeuralGuardStats, NeuralPolicyHint, OnlineDrCal,
    OnlineDrCalSnapshot, OnlineDrCalStep, PhaseTapUpdate, PosteriorSummary, PreS1ParkMode,
    PreS1ParkPrior, PreS1ParkStats, AFQW_ON_S1_SIGMA_HARD_CAP_UM, AFQW_SCENE_SIG_CELLS,
};
#[cfg(feature = "alloc")]
pub use bayes::{BayesAfController, PreS1ParkObs};
#[cfg(feature = "alloc")]
pub use controller::*;
pub use frontier::*;
#[cfg(feature = "alloc")]
pub use ladder::*;
pub use profile::*;
pub use readout::*;
pub use types::*;
