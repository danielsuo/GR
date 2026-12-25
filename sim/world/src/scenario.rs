use gr_af_core::{AfFrameRateTier, AfObservation, ControllerContext, MotorDir};
use gr_fw::CameraSpec;
use gr_sim_camera::{
    live_view_exposure_and_iso, sample_sensor_frame, FrameStimulus, LeadscrewPlant, PlantConfig,
    SensorNoiseModel, SimRng, DEFAULT_SHUTTER_LAG_MS,
};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Grouping of the 14 exhaustive AF evaluation regimes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegimeCategory {
    LightingSnr,
    OpticalGeometry,
    MotionControl,
}

/// Exhaustive 14-regime AF benchmark matrix (5 lighting/SNR, 6 optical/geometry, 3 motion/control).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScenarioKind {
    // Lighting / SNR (5)
    BrightDaylight,
    ShadedOvercast,
    DimIndoor,
    NightStreetSpeculars,
    StrongBacklightFlare,
    // Optical / geometry traps (6)
    MacroInfinityJump,
    ForegroundBusyBackground,
    HorizontalBlinds,
    PeriodicBrickAliasing,
    LowContrastSkinConcrete,
    OffCenterRoi,
    // Motion / control traps (3)
    ApproachingWalker,
    PanAndGyroShake,
    NearPeakBacklashReversal,
}

impl ScenarioKind {
    pub const ALL: [Self; 14] = [
        Self::BrightDaylight,
        Self::ShadedOvercast,
        Self::DimIndoor,
        Self::NightStreetSpeculars,
        Self::StrongBacklightFlare,
        Self::MacroInfinityJump,
        Self::ForegroundBusyBackground,
        Self::HorizontalBlinds,
        Self::PeriodicBrickAliasing,
        Self::LowContrastSkinConcrete,
        Self::OffCenterRoi,
        Self::ApproachingWalker,
        Self::PanAndGyroShake,
        Self::NearPeakBacklashReversal,
    ];

    pub const fn category(self) -> RegimeCategory {
        match self {
            Self::BrightDaylight
            | Self::ShadedOvercast
            | Self::DimIndoor
            | Self::NightStreetSpeculars
            | Self::StrongBacklightFlare => RegimeCategory::LightingSnr,
            Self::MacroInfinityJump
            | Self::ForegroundBusyBackground
            | Self::HorizontalBlinds
            | Self::PeriodicBrickAliasing
            | Self::LowContrastSkinConcrete
            | Self::OffCenterRoi => RegimeCategory::OpticalGeometry,
            Self::ApproachingWalker | Self::PanAndGyroShake | Self::NearPeakBacklashReversal => {
                RegimeCategory::MotionControl
            }
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::BrightDaylight => "bright_daylight",
            Self::ShadedOvercast => "shaded_overcast",
            Self::DimIndoor => "dim_indoor",
            Self::NightStreetSpeculars => "night_speculars",
            Self::StrongBacklightFlare => "backlight_flare",
            Self::MacroInfinityJump => "macro_inf_jump",
            Self::ForegroundBusyBackground => "fg_busy_bg",
            Self::HorizontalBlinds => "horiz_blinds",
            Self::PeriodicBrickAliasing => "periodic_alias",
            Self::LowContrastSkinConcrete => "low_contrast",
            Self::OffCenterRoi => "off_center_roi",
            Self::ApproachingWalker => "approaching_walker",
            Self::PanAndGyroShake => "pan_gyro_shake",
            Self::NearPeakBacklashReversal => "backlash_reversal",
        }
    }
}

impl fmt::Display for ScenarioKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Hidden ground-truth scene instance for a single trial (never passed to `AfController`).
#[derive(Debug, Clone)]
pub struct TrialScene {
    pub scenario: ScenarioKind,
    pub spec: CameraSpec,
    pub plant_cfg: PlantConfig,
    pub initial_optical_pulse: i32,
    pub initial_dir: MotorDir,
    pub aperture_f: f64,
    pub ev: f64,
    pub iso: u32,
    pub exposure_us: u32,
    pub tier: AfFrameRateTier,
    pub roi_norm: [f64; 2],
    pub macro_mode: bool,
    pub snap_distance_m: f64,
    pub shutter_lag_ms: f64,
    /// Subject distance at `t = 0` in meters.
    pub subject_dist0_m: f64,
    /// Subject approaching speed in m/s (positive = moving closer).
    pub approach_speed_mps: f64,
    /// Optional distracting background plane extension `z_bg` (µm) and contrast multiplier.
    pub bg_plane: Option<(f64, f64)>,
    /// Number of the 9 zones covering the foreground when `bg_plane` is present.
    pub fg_zone_count: usize,
    /// Per-unit PDAF defocus-gain calibration error (`K_pd` fractional bias).
    pub k_pd_err: f64,
    /// Base single-frame PDAF 1-sigma noise (µm) at zero defocus (already scaled by sensor QE).
    pub pdaf_base_sigma_um: f64,
    /// Base 1D horizontal PDAF contrast (SNR-like units).
    pub pdaf_contrast: f64,
    /// Horizontal-gradient / total-gradient ratio (`0.0` on pure horizontal blinds).
    pub hv_ratio: f64,
    /// Optional periodic aliasing shift magnitude (µm) and probability.
    pub periodic_alias: Option<(f64, f64)>,
    /// Number of zones contaminated by clipped neon/point-light speculars.
    pub specular_zones: usize,
    /// CDAF foreground peak signal amplitude.
    pub cdaf_sig_amp: f64,
    /// True additive CDAF noise floor (includes veiling glare/flare if any).
    pub cdaf_noise_floor: f64,
    /// Controller-visible noise-floor estimate (includes small ±3% calibration error).
    pub cdaf_noise_floor_est: f64,
    /// Baseline angular rate (rad/s) and burst shake `(prob, min_rad_s, max_rad_s)`.
    pub base_gyro_rad_s: f64,
    pub shake_burst: (f64, f64, f64),
}

impl TrialScene {
    /// Deterministically samples a scene for `(spec, scenario)` using `rng`.
    pub fn sample(spec: CameraSpec, scenario: ScenarioKind, rng: &mut SimRng) -> Self {
        let base_cfg = PlantConfig::from_spec(&spec);
        let max_drift = if spec.lens.backlash_pulses >= 20 {
            3
        } else {
            1
        };
        let mut drift = rng.int_inclusive(-max_drift, max_drift);
        let aperture_f = spec.optics.max_aperture_f;
        let um_pp = base_cfg.um_per_pulse;

        // BSI IMX571 enjoys higher QE (0.65 vs 0.50) and lower read noise (1.1 vs 1.5 e-).
        let snr_gain = SensorNoiseModel::from_optics(&spec.optics).snr_gain;

        let mut roi_norm = [rng.uniform(0.36, 0.64), rng.uniform(0.36, 0.64)];
        let mut macro_mode = false;
        let mut approach_speed_mps = 0.0;
        let mut bg_plane = None;
        let mut fg_zone_count = 9;
        let mut hv_ratio = rng.uniform(0.45, 0.90);
        let mut periodic_alias = None;
        let mut specular_zones = 0;
        let mut base_gyro_rad_s = 0.004; // ~0.23 deg/s steady hold
        let mut shake_burst = (0.04, 0.05, 0.10);
        let mut initial_dir = MotorDir::Near;
        let mut init_um = rng.uniform(0.0, 90.0);
        let mut k_pd_err = rng.normal(0.0, 0.06).clamp(-0.18, 0.18);

        let (ev, subject_dist0_m, pdaf_sd, pdaf_c, c_sig, c_nf) = match scenario {
            ScenarioKind::BrightDaylight => (
                rng.uniform(12.0, 15.0),
                rng.uniform(0.90, 4.0),
                5.5 / snr_gain,
                28.0 * snr_gain,
                120.0,
                2.5 / snr_gain,
            ),
            ScenarioKind::ShadedOvercast => (
                rng.uniform(7.0, 10.0),
                rng.uniform(0.90, 3.5),
                8.0 / snr_gain,
                19.0 * snr_gain,
                85.0,
                4.0 / snr_gain,
            ),
            ScenarioKind::DimIndoor => {
                let ev = rng.uniform(1.0, 4.0);
                let dim = (4.0 - ev) / 3.0; // 0 at EV 4, 1 at EV 1
                (
                    ev,
                    rng.uniform(1.0, 3.0),
                    (18.0 + 18.0 * dim) / snr_gain,
                    (11.0 - 4.2 * dim) * snr_gain,
                    (42.0 - 18.0 * dim) * snr_gain,
                    (10.0 + 12.0 * dim) / snr_gain,
                )
            }
            ScenarioKind::NightStreetSpeculars => {
                let ev = rng.uniform(-1.0, 2.0);
                specular_zones = 3;
                (
                    ev,
                    rng.uniform(1.2, 3.2),
                    30.0 / snr_gain,
                    8.5 * snr_gain,
                    28.0 * snr_gain,
                    18.0 / snr_gain,
                )
            }
            ScenarioKind::StrongBacklightFlare => {
                let bg_m = rng.uniform(8.0, 25.0);
                bg_plane = Some((spec.optics.extension_um(bg_m), 3.8));
                fg_zone_count = 4;
                (
                    rng.uniform(9.0, 13.0),
                    rng.uniform(1.1, 2.4),
                    11.5 / snr_gain,
                    9.5 * snr_gain, // veiling glare depresses foreground contrast
                    40.0,
                    14.0, // lifted flare floor
                )
            }
            ScenarioKind::MacroInfinityJump => {
                // In the single-linear-pitch normal-stroke model, [0, soft_max_pulse] spans
                // infinity to mfd_normal_m (10 cm GR III/IV, 20 cm GR IIIx); 6-10 cm macro
                // awaits DngBracketSweep macro-curve calibration, so close targets stay
                // strictly reachable inside [mfd_normal_m + 0.5 cm, max(20 cm, mfd + 6 cm)].
                let close_lo = spec.optics.mfd_normal_m + 0.005;
                let close_hi = 0.20_f64.max(spec.optics.mfd_normal_m + 0.06);
                let close_m = rng.uniform(close_lo, close_hi);
                let far_m = rng.uniform(1.5, 12.0);
                if rng.bernoulli(0.5) {
                    // Close macro -> street/infinity jump (normal street mode).
                    init_um = spec.optics.extension_um(close_m);
                    macro_mode = false;
                    (
                        rng.uniform(6.0, 11.0),
                        far_m,
                        9.0 / snr_gain,
                        18.0 * snr_gain,
                        90.0,
                        4.5 / snr_gain,
                    )
                } else {
                    // Infinity -> close macro jump (user engages Macro mode -> limiter override).
                    init_um = rng.uniform(0.0, 40.0);
                    macro_mode = true;
                    (
                        rng.uniform(6.0, 11.0),
                        close_m,
                        9.0 / snr_gain,
                        18.0 * snr_gain,
                        90.0,
                        4.5 / snr_gain,
                    )
                }
            }
            ScenarioKind::ForegroundBusyBackground => {
                let bg_m = rng.uniform(8.0, 22.0);
                bg_plane = Some((spec.optics.extension_um(bg_m), 5.0));
                fg_zone_count = 3;
                (
                    rng.uniform(7.0, 11.0),
                    rng.uniform(1.2, 2.2),
                    9.0 / snr_gain,
                    12.0 * snr_gain,
                    50.0,
                    5.0 / snr_gain,
                )
            }
            ScenarioKind::HorizontalBlinds => {
                // Pure horizontal stripes at 10 EV: zero horizontal-gradient energy -> 1D PDAF
                // is completely blind on both IMX293 and IMX571, while 2D CDAF sees vertical edges.
                hv_ratio = 0.0;
                k_pd_err = 0.0;
                shake_burst = (0.0, 0.0, 0.0);
                (
                    10.0,
                    rng.uniform(1.0, 2.8),
                    999.0,
                    0.0,
                    95.0,
                    3.0 / snr_gain,
                )
            }
            ScenarioKind::PeriodicBrickAliasing => {
                periodic_alias = Some((145.0, 0.75));
                (
                    rng.uniform(7.0, 10.0),
                    rng.uniform(1.0, 2.8),
                    8.0 / snr_gain,
                    22.0 * snr_gain,
                    90.0,
                    4.0 / snr_gain,
                )
            }
            ScenarioKind::LowContrastSkinConcrete => {
                let ev = rng.uniform(-1.0, 3.0);
                (
                    ev,
                    rng.uniform(1.5, 2.5),
                    120.0 / snr_gain,
                    1.6 * snr_gain,
                    2.5,
                    32.0 / snr_gain,
                )
            }
            ScenarioKind::OffCenterRoi => {
                let band = rng.next_f64();
                let side = if rng.bernoulli(0.5) { 0.0 } else { 1.0 };
                roi_norm = if band < 0.50 {
                    // Mid-periphery: outside IMX293 (0.249..0.751), inside IMX571 (0.061..0.939).
                    let x = rng.uniform(0.11, 0.20);
                    [
                        if side == 0.0 { x } else { 1.0 - x },
                        rng.uniform(0.28, 0.72),
                    ]
                } else if band < 0.75 {
                    // Outer corner: outside both IMX293 and IMX571 PDAF rectangles.
                    let x = rng.uniform(0.02, 0.045);
                    let y = rng.uniform(0.03, 0.10);
                    [if side == 0.0 { x } else { 1.0 - x }, y]
                } else {
                    // Inner edge: inside both IMX293 and IMX571.
                    let x = rng.uniform(0.30, 0.40);
                    [
                        if side == 0.0 { x } else { 1.0 - x },
                        rng.uniform(0.30, 0.70),
                    ]
                };
                (
                    rng.uniform(8.0, 11.0),
                    rng.uniform(1.0, 3.0),
                    8.0 / snr_gain,
                    18.0 * snr_gain,
                    85.0,
                    4.0 / snr_gain,
                )
            }
            ScenarioKind::ApproachingWalker => {
                approach_speed_mps = rng.uniform(1.2, 1.8);
                let s0 = rng.uniform(1.5, 2.6);
                init_um = (spec.optics.extension_um(s0) - rng.uniform(80.0, 180.0)).max(0.0);
                (
                    rng.uniform(8.0, 11.0),
                    s0,
                    7.5 / snr_gain,
                    20.0 * snr_gain,
                    95.0,
                    4.0 / snr_gain,
                )
            }
            ScenarioKind::PanAndGyroShake => {
                // Weak horizontal-gradient target forces CDAF so gyro shake spikes hit CDAF.
                hv_ratio = 0.06;
                base_gyro_rad_s = 0.008; // ~0.46 deg/s between spikes
                shake_burst = (0.30, 0.07, 0.16); // 4..9 deg/s spikes
                (
                    rng.uniform(6.0, 9.0),
                    rng.uniform(1.0, 2.8),
                    999.0,
                    1.0,
                    80.0,
                    4.5 / snr_gain,
                )
            }
            ScenarioKind::NearPeakBacklashReversal => {
                let s0 = rng.uniform(1.0, 2.5);
                let z0 = spec.optics.extension_um(s0);
                let big_drift = if spec.lens.backlash_pulses >= 20 {
                    4
                } else {
                    2
                };
                drift = rng.int_inclusive(-big_drift, big_drift);
                let offset_um = rng.uniform(25.0, 90.0);
                if rng.bernoulli(0.5) {
                    // Near -> Far reversal: start on Near flank past the peak.
                    initial_dir = MotorDir::Near;
                    init_um = z0 + offset_um;
                } else {
                    // Far -> Near reversal: start on Far flank slightly before the peak.
                    initial_dir = MotorDir::Far;
                    init_um = (z0 - offset_um).max(0.0);
                }
                (
                    rng.uniform(8.0, 11.0),
                    s0,
                    6.5 / snr_gain,
                    22.0 * snr_gain,
                    95.0,
                    3.5 / snr_gain,
                )
            }
        };

        let tier = AfFrameRateTier::from_ev(ev);
        let (exposure_us, iso) = exposure_and_iso(ev, tier, scenario);
        let plant_cfg = base_cfg.with_backlash_drift(drift);
        let initial_optical_pulse = spec.lens.clamp_pulse((init_um / um_pp).round() as i32);
        let nf_est = c_nf * (1.0 + rng.normal(0.0, 0.03).clamp(-0.08, 0.08));

        Self {
            scenario,
            spec,
            plant_cfg,
            initial_optical_pulse,
            initial_dir,
            aperture_f,
            ev,
            iso,
            exposure_us,
            tier,
            roi_norm,
            macro_mode,
            snap_distance_m: 2.0,
            shutter_lag_ms: DEFAULT_SHUTTER_LAG_MS,
            subject_dist0_m,
            approach_speed_mps,
            bg_plane,
            fg_zone_count,
            k_pd_err,
            pdaf_base_sigma_um: pdaf_sd,
            pdaf_contrast: pdaf_c,
            hv_ratio,
            periodic_alias,
            specular_zones,
            cdaf_sig_amp: c_sig,
            cdaf_noise_floor: c_nf,
            cdaf_noise_floor_est: nf_est,
            base_gyro_rad_s,
            shake_burst,
        }
    }

    pub fn controller_context(&self) -> ControllerContext {
        ControllerContext {
            profile: *gr_sim_camera::profile_for_model(self.spec.model),
            um_per_pulse: self.plant_cfg.um_per_pulse,
            aperture_f: self.aperture_f,
            snap_distance_m: self.snap_distance_m,
            macro_mode: self.macro_mode,
            shutter_lag_ms: self.shutter_lag_ms,
            operating_knob: None,
        }
    }

    /// True foreground subject image-plane extension (µm) at time `t_ms`.
    pub fn subject_z_um(&self, t_ms: f64) -> f64 {
        let min_d = if self.macro_mode {
            self.spec.optics.mfd_normal_m + 0.002
        } else {
            0.82
        };
        let s_m = (self.subject_dist0_m - self.approach_speed_mps * (t_ms * 1e-3)).max(min_d);
        self.spec.optics.extension_um(s_m)
    }

    /// Generates an observable frame at `timestamp_ms` from the current `plant` state.
    pub fn observe(
        &self,
        plant: &LeadscrewPlant,
        timestamp_ms: f64,
        coadded_frames: u8,
        rng: &mut SimRng,
    ) -> AfObservation {
        let stim = FrameStimulus {
            spec: self.spec,
            timestamp_ms,
            z_fg_um: self.subject_z_um(timestamp_ms),
            bg_plane: self.bg_plane,
            fg_zone_count: self.fg_zone_count,
            roi_norm: self.roi_norm,
            aperture_f: self.aperture_f,
            ev: self.ev,
            iso: self.iso,
            exposure_us: self.exposure_us,
            tier: self.tier,
            k_pd_err: self.k_pd_err,
            pdaf_base_sigma_um: self.pdaf_base_sigma_um,
            pdaf_contrast: self.pdaf_contrast,
            hv_ratio: self.hv_ratio,
            periodic_alias: self.periodic_alias,
            specular_zones: self.specular_zones,
            cdaf_sig_amp: self.cdaf_sig_amp,
            cdaf_noise_floor: self.cdaf_noise_floor,
            cdaf_noise_floor_est: self.cdaf_noise_floor_est,
            base_gyro_rad_s: self.base_gyro_rad_s,
            shake_burst: self.shake_burst,
        };
        sample_sensor_frame(plant, &stim, coadded_frames, rng)
    }
}

fn exposure_and_iso(ev: f64, tier: AfFrameRateTier, scenario: ScenarioKind) -> (u32, u32) {
    if scenario == ScenarioKind::PanAndGyroShake {
        // 1/60 s live-view integration so 4..9 deg/s shake produces realistic 9..29 px smear.
        return (16_000, 400);
    }
    live_view_exposure_and_iso(ev, tier)
}
