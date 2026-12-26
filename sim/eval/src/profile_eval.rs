//! Camera-agnostic closed-loop autofocus evaluator consuming any validated [`CameraProfile`]
//! (built-in `af/core::profiles::*` or declarative `af/profiles/*.toml`).
//!
//! Exercises all four [`PhaseDetectSpec`] kinds (`None` CDAF-only, `MaskedPixel1D`, `DualPixel`,
//! `QuadPd`), all four [`ActuatorKind`]s (`Stepper`, `Vcm`, `Linear`, `Piezo`), all four
//! [`Stabilization`] modes (`None`, `Ibis`, `LensOis`, `CoordinatedIbisOis`), missing vs present
//! [`gr_af_core::ImuSpec`], built-in ND filters, cold-temperature velocity derating, variable zoom
//! focal lengths, and all six [`OperatingMode`] Pareto presets.

use crate::oracles::{
    evaluate_kinematic_oracle, KinematicOracleInput, NoisyBayesOracleController, NoisyBayesSideInfo,
};
use crate::pareto::{hypervolume_2d_normalized, hypervolume_3d_normalized};
use gr_af_core::{
    ActuatorKind, AfCommand, AfController, AfObservation, AfStatus, BaselineAfController,
    BayesAfController, CameraProfile, CdafSample, CfaPattern, ComputeIsa, ControllerContext,
    HybridAfController, MotorDir, MountKind, OperatingMode, PdafZoneSample, PhaseDetectSpec,
    Stabilization,
};
use gr_sim_camera::{
    fw_optics_from_profile, AnalyticDefocusOptics, ForwardOpticsEvaluator, LeadscrewPlant,
    PlantConfig, SimRng,
};
use serde::{Deserialize, Serialize};

const MAX_PROFILE_STEPS: usize = 96;

/// Canonical camera-agnostic scene scenarios covering bright/low-light, fast motion, portrait,
/// macro, horizontal-stripe 1D-phase blindness, foreground/background bimodal clutter, and shake.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProfileScenarioKind {
    DaylightStatic,
    PortraitWideOpen,
    IndoorDim,
    NightLowLight,
    ApproachingSubject,
    HorizontalTexture,
    ForegroundBusyBg,
    CloseFocus,
    HandshakeBurst,
}

impl ProfileScenarioKind {
    pub const ALL: [Self; 9] = [
        Self::DaylightStatic,
        Self::PortraitWideOpen,
        Self::IndoorDim,
        Self::NightLowLight,
        Self::ApproachingSubject,
        Self::HorizontalTexture,
        Self::ForegroundBusyBg,
        Self::CloseFocus,
        Self::HandshakeBurst,
    ];
}

/// Optional environmental / shooting overrides for a profile closed-loop evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProfileEvalOptions {
    /// Override shooting/AF aperture (`None` = wide open `profile.lens.min_f_number`).
    pub aperture_f: Option<f64>,
    /// Engage built-in ND filter (attenuates photon flux by `profile.lens.built_in_nd_stops`).
    pub nd_engaged: bool,
    /// Ambient temperature in degrees Celsius (applies `ActuatorSpec::max_velocity_at_temp_sps`).
    pub ambient_temp_c: f64,
    /// Enable per-unit backlash & phase-slope domain randomization.
    pub domain_randomization: bool,
    /// Pareto operating mode (`None` = profile default; `Some(m)` = explicit preset).
    pub operating_mode: Option<OperatingMode>,
}

impl Default for ProfileEvalOptions {
    fn default() -> Self {
        Self {
            aperture_f: None,
            nd_engaged: false,
            ambient_temp_c: 22.0,
            domain_randomization: false,
            operating_mode: None,
        }
    }
}

/// Single closed-loop trial outcome on an arbitrary [`CameraProfile`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProfileTrialOutcome {
    pub scenario: ProfileScenarioKind,
    pub seed: u64,
    pub status: AfStatus,
    pub abs_defocus_um: f64,
    pub coc_um: f64,
    pub mtf50_ratio: f64,
    pub hit_crit: bool,
    pub hit_std: bool,
    pub false_lock: bool,
    pub latency_ms: f64,
    pub active_drive_ms: f64,
    pub energy_mj: f64,
    pub total_steps: u32,
    pub reversals: u32,
    pub via_commands: u32,
    pub max_phase_sigma_um: f64,
    pub first_phase_sigma_um: Option<f64>,
    pub safety_violations: u32,
}

/// Aggregated closed-loop metrics for a `(CameraProfile, AfController)` evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileScorecard {
    pub trials: usize,
    pub lock_rate_pct: f64,
    pub hit_crit_pct: f64,
    pub hit_std_pct: f64,
    pub false_lock_pct: f64,
    pub median_coc_um: f64,
    pub mean_mtf50_ratio: f64,
    pub p50_lock_ms: f64,
    pub p95_lock_ms: f64,
    pub mean_steps: f64,
    pub mean_reversals: f64,
    pub total_via_commands: u32,
    pub mean_first_phase_sigma_um: Option<f64>,
    pub mean_energy_mj: f64,
    pub safety_violations: u32,
}

/// Per-operating-mode row in [`ProfileBenchReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileModeRow {
    pub mode: OperatingMode,
    pub scorecard: ProfileScorecard,
}

/// Complete JSON-serializable multi-camera evaluation report for `--camera <preset|path.toml>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileBenchReport {
    pub camera_id: String,
    pub display_name: String,
    pub mount: MountKind,
    pub lens_name: String,
    pub focal_length_mm: f64,
    pub aperture_f: f64,
    pub cfa: CfaPattern,
    pub phase_detect_kind: &'static str,
    pub actuator_kind: ActuatorKind,
    pub backlash_steps: f64,
    pub stabilization: Stabilization,
    pub imu_present: bool,
    pub compute_isa: ComputeIsa,
    pub coc_limit_um: f64,
    pub critical_half_dof_um: f64,
    pub standard_half_dof_um: f64,
    pub trials_per_scenario: usize,
    pub baseline: ProfileScorecard,
    pub hybrid: ProfileScorecard,
    pub operating_modes: Vec<ProfileModeRow>,
}

pub const fn phase_detect_tag(pd: &PhaseDetectSpec) -> &'static str {
    match pd {
        PhaseDetectSpec::None => "none",
        PhaseDetectSpec::MaskedPixel1D(_) => "masked_pixel_1d",
        PhaseDetectSpec::DualPixel(_) => "dual_pixel",
        PhaseDetectSpec::QuadPd(_) => "quad_pd",
    }
}

fn frame_dt_ms_for_ev(profile: &CameraProfile, eff_ev: f64) -> f64 {
    let lv_hz = profile.sensor().live_view_rate_hz.max(5.0);
    let max_hz = profile.sensor().max_contrast_rate_hz.max(lv_hz);
    let min_hz = profile.sensor().min_live_view_rate_hz.clamp(2.0, lv_hz);
    let phase_hz = profile
        .phase_detect()
        .array()
        .map_or(lv_hz, |a| a.tick_rate_hz.max(lv_hz));
    let raw_hz: f64 = if eff_ev >= 9.0 {
        phase_hz.max(max_hz.min(240.0))
    } else if eff_ev >= 5.0 {
        phase_hz.min(120.0).max(lv_hz)
    } else if eff_ev >= 1.5 {
        lv_hz
    } else if eff_ev >= -1.0 {
        (0.5 * lv_hz).max(min_hz)
    } else {
        min_hz.max(12.0)
    };
    1_000.0 / raw_hz.max(1.0)
}

struct SceneStimulus {
    aperture_f: f64,
    eff_ev: f64,
    subject_z_um: f64,
    bg_z_um: Option<f64>,
    contrast: f64,
    hv_ratio: f64,
    gyro_true_rad_s: [f64; 2],
    phase_gain: f64,
    phase_bias_um: f64,
    coadd: u8,
}

fn synthesize_profile_obs(
    profile: &CameraProfile,
    plant: &LeadscrewPlant,
    stim: &SceneStimulus,
    rng: &mut SimRng,
) -> AfObservation {
    let SceneStimulus {
        aperture_f,
        eff_ev,
        subject_z_um,
        bg_z_um,
        contrast,
        hv_ratio,
        gyro_true_rad_s,
        phase_gain,
        phase_bias_um,
        coadd,
    } = *stim;
    let base_dt_ms = frame_dt_ms_for_ev(profile, eff_ev);
    let coadd_n = f64::from(coadd.clamp(1, 8));
    let frame_dt_ms = base_dt_ms * coadd_n;
    // Per-frame integration time is bounded by single-frame `base_dt_ms`; summing `coadd_n`
    // independent frames accumulates signal linearly (`coadd_n`) and both shot + read variance
    // linearly (`coadd_n`), yielding exact `sqrt(coadd_n)` SNR gain without double-counting.
    let t_exp_s = (base_dt_ms * 1e-3).min((aperture_f * aperture_f) / (eff_ev - 2.5).exp2());

    // Effective residual rotational shake after IBIS / Lens OIS / Coordinated IBIS+OIS.
    let atten = profile.stabilization_residual_factor();
    let residual_gyro = [gyro_true_rad_s[0] * atten, gyro_true_rad_s[1] * atten];
    let residual_omega = residual_gyro[0].hypot(residual_gyro[1]);
    let smear_px = residual_omega * t_exp_s * profile.px_per_rad();
    let smear_atten = 1.0 / (1.0 + 0.35 * smear_px * smear_px);

    // Reported gyro respects `profile.imu().present` (missing IMU reports clean zeros, never NaN).
    let gyro_obs = if profile.imu().present {
        let g_sd = profile.imu().gyro_noise_rad_s;
        [
            residual_gyro[0] + rng.normal(0.0, g_sd),
            residual_gyro[1] + rng.normal(0.0, g_sd),
        ]
    } else {
        [0.0, 0.0]
    };

    let lens_z_um = plant.optical_um();
    let defocus_um = subject_z_um - lens_z_um;
    let s = profile.sensor();
    let photon_rate = 320.0
        * s.quantum_efficiency
        * s.cfa.luma_site_fraction()
        * (s.pixel_pitch_um / 3.76).powi(2)
        * (eff_ev - 2.0).exp2()
        * (2.8 / aperture_f).powi(2);
    let n_pe_single = (photon_rate * t_exp_s).max(0.05);
    let n_pe = n_pe_single * coadd_n;
    let read_var_single =
        s.read_noise_e.powi(2) + s.row_noise_e.powi(2) + s.dark_current_e_per_s * t_exp_s;
    let shot_var = n_pe * s.shot_noise_gain.max(0.0);
    let read_var = read_var_single * coadd_n;
    let pixel_snr = n_pe / (shot_var + read_var).max(1e-12).sqrt();

    // Phase-detect synthesis (strictly empty on `PhaseDetectSpec::None`).
    let mut pdaf_zones = Vec::new();
    match profile.phase_detect() {
        PhaseDetectSpec::None => {}
        pd @ (PhaseDetectSpec::MaskedPixel1D(_)
        | PhaseDetectSpec::DualPixel(_)
        | PhaseDetectSpec::QuadPd(_)) => {
            let arr = pd.array().expect("phase array present");
            let is_cross = matches!(pd, PhaseDetectSpec::QuadPd(_));
            let orient_factor = if is_cross {
                1.0
            } else {
                (hv_ratio / 0.45).clamp(0.02, 1.0)
            };
            // Effective phase collection scales with pair_density, pupil_throughput, and strip area.
            let density_gain = (arr.pair_density.clamp(1e-5, 1.0) / 0.00053)
                .sqrt()
                .min(18.0);
            let throughput_gain = (arr.pupil_throughput.clamp(0.05, 1.0) / 0.5).sqrt();
            let strip_gain = (f64::from(arr.strip_length_px) * f64::from(arr.strip_rows)
                / (116.0 * 8.0))
                .sqrt()
                .clamp(0.5, 4.0);
            let snr_pd = (pixel_snr
                * contrast
                * orient_factor
                * density_gain
                * throughput_gain
                * strip_gain
                * smear_atten.sqrt()
                * 1.35)
                .max(0.01);
            let k_pd_um = arr.phase_slope_um_per_px(aperture_f).max(2.0);
            let max_range_um = f64::from(arr.max_disparity_px) * k_pd_um * 3.5;
            if eff_ev >= arr.min_ev && defocus_um.abs() <= max_range_um && orient_factor >= 0.15 {
                let sigma_um = (k_pd_um / snr_pd.max(0.15)).clamp(0.6, 950.0);
                let corr_contrast = (arr.contrast_gate_primary * (snr_pd / 1.8)).clamp(0.2, 240.0);
                let n_zones = if bg_z_um.is_some() { 5usize } else { 4usize };
                for zi in 0..n_zones {
                    let is_bg = bg_z_um.is_some() && zi >= 3;
                    let target_z = if is_bg {
                        bg_z_um.unwrap_or(subject_z_um)
                    } else {
                        subject_z_um
                    };
                    let true_err = target_z - lens_z_um;
                    let meas = true_err * phase_gain + phase_bias_um + rng.normal(0.0, sigma_um);
                    let gx = (zi as f64 + 0.5) / (n_zones as f64);
                    let roi_weight = (1.0 - 0.6 * (gx - 0.5).abs()).clamp(0.4, 1.0);
                    pdaf_zones.push(PdafZoneSample {
                        zone_id: zi as u8,
                        in_pdaf_region: true,
                        phase_defocus_um: meas,
                        confidence: (0.25 + 0.72 * (snr_pd / (snr_pd + 1.8)) * orient_factor)
                            .clamp(0.05, 0.99),
                        contrast_l: corr_contrast,
                        contrast_r: corr_contrast,
                        sigma_um,
                        pkr: (1.05 + 1.85 * orient_factor * (snr_pd / (snr_pd + 1.5)))
                            .clamp(1.0, 4.0),
                        hv_ratio: if is_cross {
                            hv_ratio.max(0.85)
                        } else {
                            hv_ratio
                        },
                        clipped_fraction: 0.0,
                        roi_weight,
                    });
                }
            }
        }
    }

    // Dual-band CDAF / DfD contrast integral across all profiles (including CDAF-only),
    // scaling capture-basin half-widths linearly with aperture (`b = |dz| / N`).
    let ap_scale = (aperture_f / 2.8).clamp(0.25, 8.0);
    let sigma_hi = gr_af_core::NOMINAL_CDAF_SIGMA_HI_UM * ap_scale;
    let sigma_lo = gr_af_core::NOMINAL_CDAF_SIGMA_LO_UM * ap_scale;
    let smear_lo = (-(smear_px / 6.5).powi(2)).exp();
    let amp = 160.0 * contrast * (pixel_snr / (pixel_snr + 4.0)).clamp(0.06, 0.98);
    let mut clean_hi = amp * (-0.5 * (defocus_um / sigma_hi).powi(2)).exp() * smear_atten;
    let mut clean_lo = amp * (-0.5 * (defocus_um / sigma_lo).powi(2)).exp() * smear_lo;
    if let Some(bz) = bg_z_um {
        let eb = bz - lens_z_um;
        let bg_amp = 0.55 * amp;
        clean_hi += bg_amp * (-0.5 * (eb / sigma_hi).powi(2)).exp() * smear_atten;
        clean_lo += bg_amp * (-0.5 * (eb / sigma_lo).powi(2)).exp() * smear_lo;
    }
    let noise_floor = (2.5 + 1.8 * read_var_single.sqrt() / coadd_n.sqrt()).max(0.8);
    let sd_hi = (0.08 * noise_floor + 0.02 * clean_hi) / coadd_n.sqrt();
    let sd_lo = (0.07 * noise_floor + 0.02 * clean_lo) / coadd_n.sqrt();
    let flicker = (1.0 + rng.normal(0.0, 0.02)).max(0.8);
    let fv_hi = (flicker * (clean_hi + noise_floor) + rng.normal(0.0, sd_hi)).max(1e-3);
    let fv_lo = (flicker * (clean_lo + noise_floor) + rng.normal(0.0, sd_lo)).max(1e-3);
    let luma = (flicker * (1.0 + rng.normal(0.0, 0.005))).max(0.1);
    let exposure_us = (t_exp_s * 1.0e6).round().clamp(10.0, 2_000_000.0) as u32;
    let iso = (100.0 * 2.0_f64.powf((8.0 - eff_ev).clamp(0.0, 9.0))).round() as u32;

    AfObservation {
        timestamp_ms: plant.time_ms(),
        commanded_pulse: plant.motor_pulse(),
        motor_dir: plant.dir(),
        roi_norm: [0.5, 0.5],
        pdaf_zones,
        cdaf: CdafSample {
            fv_hi,
            fv_lo,
            luma,
            noise_floor_est: noise_floor,
            detail: None,
        },
        ev: eff_ev,
        iso,
        exposure_us,
        frame_dt_ms,
        coadded_frames: coadd.clamp(1, 8),
        gyro_rad_s: gyro_obs,
        aperture_f,
        subject_hint: None,
    }
}

/// Runs a single deterministic closed-loop autofocus trial on any validated [`CameraProfile`].
pub fn run_profile_trial(
    profile: &CameraProfile,
    scenario: ProfileScenarioKind,
    seed: u64,
    opts: &ProfileEvalOptions,
    optics: &dyn ForwardOpticsEvaluator,
    controller: &mut dyn AfController,
) -> ProfileTrialOutcome {
    let mut rng = SimRng::from_seed(
        seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (u64::from(profile.camera_id_u32()) << 17)
            ^ (scenario as u64).wrapping_mul(0x517C_C1B7_2722_0A95),
    );
    let aperture_f = profile
        .lens
        .clamp_f_number(opts.aperture_f.unwrap_or(profile.lens.min_f_number));
    let mut plant_cfg = PlantConfig::from_profile(profile);
    // Apply cold-temperature velocity derate strictly through `ActuatorSpec`.
    let eff_max_sps = profile
        .actuator()
        .max_velocity_at_temp_sps(Some(opts.ambient_temp_c));
    plant_cfg.lens.max_slew_pps = eff_max_sps;
    plant_cfg.lens.scan_max_pps = plant_cfg.lens.scan_max_pps.min(eff_max_sps);
    for r in &mut plant_cfg.lens.ramp {
        r.pps = r.pps.min(eff_max_sps);
    }

    let (phase_gain, phase_bias_um) = if opts.domain_randomization {
        let lash_scale = (profile.actuator().backlash_steps * 0.25).round() as i32;
        if lash_scale > 0 {
            let drift = rng.int_inclusive(-lash_scale, lash_scale);
            plant_cfg = plant_cfg.with_backlash_drift(drift);
        }
        (
            1.0 + rng.uniform(-0.04, 0.04),
            rng.normal(0.0, 0.25 * profile.lens.coc_limit_um),
        )
    } else {
        (1.0, 0.0)
    };

    let stroke_um = profile.lens.normal_stroke_um().max(20.0);
    let mfd_m = profile.lens.min_focus_distance_m();
    let (base_ev, dist_m, vel_mps, contrast, hv_ratio, has_bg, shake_rad_s) = match scenario {
        ProfileScenarioKind::DaylightStatic => (
            12.0,
            rng.uniform((2.2 * mfd_m).max(0.9), 5.0),
            0.0,
            0.62,
            0.85,
            false,
            0.02,
        ),
        ProfileScenarioKind::PortraitWideOpen => (
            10.0,
            rng.uniform((1.8 * mfd_m).max(0.75), 2.2),
            0.0,
            0.55,
            0.80,
            false,
            0.03,
        ),
        ProfileScenarioKind::IndoorDim => (
            4.5,
            rng.uniform((2.0 * mfd_m).max(0.9), 3.5),
            0.0,
            0.48,
            0.78,
            false,
            0.04,
        ),
        ProfileScenarioKind::NightLowLight => (
            0.0,
            rng.uniform((2.5 * mfd_m).max(1.1), 4.5),
            0.0,
            0.42,
            0.75,
            false,
            0.05,
        ),
        ProfileScenarioKind::ApproachingSubject => {
            (10.5, rng.uniform(1.6, 3.6), -0.45, 0.58, 0.82, false, 0.04)
        }
        ProfileScenarioKind::HorizontalTexture => {
            (9.5, rng.uniform(1.0, 3.5), 0.0, 0.60, 0.08, false, 0.02)
        }
        ProfileScenarioKind::ForegroundBusyBg => {
            (10.0, rng.uniform(1.0, 2.0), 0.0, 0.56, 0.82, true, 0.03)
        }
        ProfileScenarioKind::CloseFocus => (
            9.0,
            rng.uniform((1.25 * mfd_m).max(0.25), (2.4 * mfd_m).max(0.75)),
            0.0,
            0.58,
            0.82,
            false,
            0.03,
        ),
        ProfileScenarioKind::HandshakeBurst => {
            (7.5, rng.uniform(1.1, 3.2), 0.0, 0.55, 0.80, false, 0.42)
        }
    };
    let eff_ev = profile.lens.effective_ev(base_ev, opts.nd_engaged);

    // Account for spherical-aberration focus shift when stopped down (`2 * log2(N / N_min)`).
    let focus_shift_um = profile.lens.focus_shift_um(aperture_f);
    let subject_z_at = |t_ms: f64| -> f64 {
        let d = (dist_m + vel_mps * (t_ms * 1e-3)).max(mfd_m * 1.05);
        (profile.lens.extension_um(d) + focus_shift_um).clamp(0.0, stroke_um * 0.96)
    };
    let bg_z_um = has_bg.then(|| profile.lens.extension_um(12.0).clamp(0.0, stroke_um * 0.5));

    // Deterministic initial lens position spread across stroke (including opposite Far flank).
    let max_pos = profile.actuator().pos_max_steps.max(1);
    let init_frac = rng.uniform(0.05, 0.72);
    let init_pos = ((f64::from(max_pos) * init_frac).round() as i32).clamp(0, max_pos);
    let init_dir = if seed.is_multiple_of(2) {
        MotorDir::Far
    } else {
        MotorDir::Near
    };
    let mut plant = LeadscrewPlant::new(plant_cfg, init_pos, init_dir);

    let mut ctx = ControllerContext::new(profile).with_aperture(aperture_f);
    ctx.um_per_pulse = plant_cfg.um_per_pulse;
    if let Some(mode) = opts.operating_mode {
        ctx = ctx.with_operating_mode(mode);
    }
    controller.reset(&ctx);

    let mut active_drive_ms = 0.0_f64;
    let mut via_commands = 0u32;
    let mut max_phase_sigma_um = 0.0_f64;
    let mut first_phase_sigma_um: Option<f64> = None;
    let mut next_coadd = 1u8;
    let mut final_status = AfStatus::Failed;

    for _ in 0..MAX_PROFILE_STEPS {
        let t_now = plant.time_ms();
        let gyro_true = [
            shake_rad_s * (0.019 * t_now + 0.7).sin(),
            0.7 * shake_rad_s * (0.023 * t_now + 1.9).cos(),
        ];
        let obs = synthesize_profile_obs(
            profile,
            &plant,
            &SceneStimulus {
                aperture_f,
                eff_ev,
                subject_z_um: subject_z_at(t_now),
                bg_z_um,
                contrast,
                hv_ratio,
                gyro_true_rad_s: gyro_true,
                phase_gain,
                phase_bias_um,
                coadd: next_coadd,
            },
            &mut rng,
        );
        next_coadd = 1;
        plant.advance_time_ms(obs.frame_dt_ms);
        if let Some(z0) = obs.pdaf_zones.first() {
            if first_phase_sigma_um.is_none() {
                first_phase_sigma_um = Some(z0.sigma_um);
            }
            max_phase_sigma_um = max_phase_sigma_um.max(z0.sigma_um);
        }
        // Account for per-step compute budget (sub-millisecond on fast SoCs).
        let compute_ms =
            (f64::from(profile.compute().fast_phase_budget_us) * 1e-3).clamp(0.15, 1.5);
        plant.advance_time_ms(compute_ms);

        match controller.step(&obs) {
            AfCommand::MoveTo {
                target_pulse,
                max_pps,
                flyby,
            } => {
                let r = plant.move_to(target_pulse, max_pps.min(eff_max_sps), flyby);
                active_drive_ms += r.elapsed_ms;
            }
            AfCommand::MoveVia {
                via_pulse,
                target_pulse,
                max_pps,
            } => {
                via_commands += 1;
                let cap = max_pps.min(eff_max_sps);
                let r1 = plant.move_to(via_pulse, cap, false);
                let r2 = plant.move_to(target_pulse, cap, false);
                active_drive_ms += r1.elapsed_ms + r2.elapsed_ms;
            }
            AfCommand::Capture { frames } => {
                next_coadd = frames.clamp(1, 8);
            }
            AfCommand::MoveAndFinish {
                via_pulse,
                target_pulse,
                max_pps,
                status,
            } => {
                let cap = max_pps.min(eff_max_sps);
                if let Some(via) = via_pulse {
                    via_commands += 1;
                    active_drive_ms += plant.move_to(via, cap, false).elapsed_ms;
                }
                active_drive_ms += plant.move_to(target_pulse, cap, false).elapsed_ms;
                final_status = status;
                break;
            }
            AfCommand::Finish(status) => {
                final_status = status;
                break;
            }
        }
    }

    let latency_ms = plant.time_ms();
    let hold_ms = (latency_ms - active_drive_ms).max(0.0);
    let act = profile.actuator();
    let comp = profile.compute();
    let energy_mj = (act.drive_power_mw * active_drive_ms
        + act.hold_power_mw * hold_ms
        + comp.active_power_mw * (latency_ms * 0.15))
        * 1e-3;

    let t_exp_ms = latency_ms + profile.body.shutter_lag_ms();
    let true_z = subject_z_at(t_exp_ms);
    let abs_defocus_um = (true_z - plant.optical_um()).abs();
    let coc_um = profile.lens.coc_diameter_um(abs_defocus_um, aperture_f);
    let fw_opt = fw_optics_from_profile(profile);
    let mtf50_ratio = optics
        .evaluate_sharpness(&fw_opt, aperture_f, true_z - plant.optical_um())
        .mtf50_ratio;
    let locked = final_status == AfStatus::Locked;
    let hit_crit = locked && coc_um <= profile.lens.coc_limit_um;
    let hit_std = locked && coc_um <= profile.lens.coc_standard_um;
    let false_lock = locked && coc_um > (1.5 * profile.lens.coc_limit_um);

    ProfileTrialOutcome {
        scenario,
        seed,
        status: final_status,
        abs_defocus_um,
        coc_um,
        mtf50_ratio,
        hit_crit,
        hit_std,
        false_lock,
        latency_ms,
        active_drive_ms,
        energy_mj,
        total_steps: plant.total_pulses().min(u64::from(u32::MAX)) as u32,
        reversals: plant.reversals(),
        via_commands,
        max_phase_sigma_um,
        first_phase_sigma_um,
        safety_violations: u32::from(plant.verify_invariants().is_err()),
    }
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Summarizes a slice of [`ProfileTrialOutcome`]s into a [`ProfileScorecard`].
pub fn summarize_profile_trials(outcomes: &[ProfileTrialOutcome]) -> ProfileScorecard {
    let n = outcomes.len();
    if n == 0 {
        return ProfileScorecard {
            trials: 0,
            lock_rate_pct: 0.0,
            hit_crit_pct: 0.0,
            hit_std_pct: 0.0,
            false_lock_pct: 0.0,
            median_coc_um: 0.0,
            mean_mtf50_ratio: 0.0,
            p50_lock_ms: 0.0,
            p95_lock_ms: 0.0,
            mean_steps: 0.0,
            mean_reversals: 0.0,
            total_via_commands: 0,
            mean_first_phase_sigma_um: None,
            mean_energy_mj: 0.0,
            safety_violations: 0,
        };
    }
    let nf = n as f64;
    let locked = outcomes
        .iter()
        .filter(|o| o.status == AfStatus::Locked)
        .count();
    let hit_crit = outcomes.iter().filter(|o| o.hit_crit).count();
    let hit_std = outcomes.iter().filter(|o| o.hit_std).count();
    let false_lock = outcomes.iter().filter(|o| o.false_lock).count();
    let mut cocs: Vec<f64> = outcomes.iter().map(|o| o.coc_um).collect();
    cocs.sort_by(f64::total_cmp);
    let mut lats: Vec<f64> = outcomes.iter().map(|o| o.latency_ms).collect();
    lats.sort_by(f64::total_cmp);
    let sigmas: Vec<f64> = outcomes
        .iter()
        .filter_map(|o| o.first_phase_sigma_um)
        .collect();
    let mean_first_phase_sigma_um =
        (!sigmas.is_empty()).then(|| sigmas.iter().sum::<f64>() / (sigmas.len() as f64));

    ProfileScorecard {
        trials: n,
        lock_rate_pct: 100.0 * (locked as f64) / nf,
        hit_crit_pct: 100.0 * (hit_crit as f64) / nf,
        hit_std_pct: 100.0 * (hit_std as f64) / nf,
        false_lock_pct: 100.0 * (false_lock as f64) / nf,
        median_coc_um: percentile_sorted(&cocs, 0.50),
        mean_mtf50_ratio: outcomes.iter().map(|o| o.mtf50_ratio).sum::<f64>() / nf,
        p50_lock_ms: percentile_sorted(&lats, 0.50),
        p95_lock_ms: percentile_sorted(&lats, 0.95),
        mean_steps: outcomes
            .iter()
            .map(|o| f64::from(o.total_steps))
            .sum::<f64>()
            / nf,
        mean_reversals: outcomes.iter().map(|o| f64::from(o.reversals)).sum::<f64>() / nf,
        total_via_commands: outcomes.iter().map(|o| o.via_commands).sum(),
        mean_first_phase_sigma_um,
        mean_energy_mj: outcomes.iter().map(|o| o.energy_mj).sum::<f64>() / nf,
        safety_violations: outcomes.iter().map(|o| o.safety_violations).sum(),
    }
}

/// Evaluates `controller` across all 9 canonical [`ProfileScenarioKind`]s x `trials_per_scenario`.
pub fn evaluate_profile_controller(
    profile: &CameraProfile,
    trials_per_scenario: usize,
    base_seed: u64,
    opts: &ProfileEvalOptions,
    optics: &dyn ForwardOpticsEvaluator,
    controller: &mut dyn AfController,
) -> (ProfileScorecard, Vec<ProfileTrialOutcome>) {
    let mut out = Vec::with_capacity(ProfileScenarioKind::ALL.len() * trials_per_scenario);
    for sc in ProfileScenarioKind::ALL {
        for i in 0..trials_per_scenario {
            out.push(run_profile_trial(
                profile,
                sc,
                base_seed + i as u64,
                opts,
                optics,
                controller,
            ));
        }
    }
    let card = summarize_profile_trials(&out);
    (card, out)
}

/// Evaluates baseline, default hybrid, and (optionally) all 6 [`OperatingMode`] presets on `profile`.
pub fn benchmark_camera_profile(
    profile: &CameraProfile,
    trials_per_scenario: usize,
    base_seed: u64,
    opts: &ProfileEvalOptions,
    include_all_modes: bool,
) -> ProfileBenchReport {
    let optics = AnalyticDefocusOptics::default();
    let ap = profile
        .lens
        .clamp_f_number(opts.aperture_f.unwrap_or(profile.lens.min_f_number));
    let mut base_ctrl = BaselineAfController::new();
    let (baseline, _) = evaluate_profile_controller(
        profile,
        trials_per_scenario,
        base_seed,
        opts,
        &optics,
        &mut base_ctrl,
    );
    let mut hyb_ctrl = match opts.operating_mode {
        Some(m) => HybridAfController::for_mode(profile, m),
        None => HybridAfController::for_profile(profile),
    };
    let (hybrid, _) = evaluate_profile_controller(
        profile,
        trials_per_scenario,
        base_seed,
        opts,
        &optics,
        &mut hyb_ctrl,
    );

    let mut operating_modes = Vec::new();
    if include_all_modes {
        for mode in OperatingMode::ALL {
            let mut mopts = *opts;
            mopts.operating_mode = Some(mode);
            let mut mc = HybridAfController::for_mode(profile, mode);
            let (scorecard, _) = evaluate_profile_controller(
                profile,
                trials_per_scenario,
                base_seed,
                &mopts,
                &optics,
                &mut mc,
            );
            operating_modes.push(ProfileModeRow { mode, scorecard });
        }
    }

    ProfileBenchReport {
        camera_id: profile.id.as_str().to_owned(),
        display_name: profile.display_name.as_str().to_owned(),
        mount: profile.body.mount,
        lens_name: profile.lens.name.as_str().to_owned(),
        focal_length_mm: profile.lens.focal_length_mm,
        aperture_f: ap,
        cfa: profile.sensor().cfa,
        phase_detect_kind: phase_detect_tag(profile.phase_detect()),
        actuator_kind: profile.actuator().kind,
        backlash_steps: profile.actuator().backlash_steps,
        stabilization: profile.effective_stabilization(),
        imu_present: profile.imu().present,
        compute_isa: profile.compute().isa,
        coc_limit_um: profile.lens.coc_limit_um,
        critical_half_dof_um: profile.lens.critical_half_dof_um(ap),
        standard_half_dof_um: profile.lens.half_dof_um(ap, profile.lens.coc_standard_um),
        trials_per_scenario,
        baseline,
        hybrid,
        operating_modes,
    }
}

/// Normalized Pareto hypervolume & canonical summary for one family on a [`CameraProfile`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileParetoFamily {
    pub family_id: String,
    pub is_oracle: bool,
    pub n_points: usize,
    pub hv_2d_p50: f64,
    pub hv_2d_p50_fl_le_5: f64,
    pub hv_2d_p50_fl_le_2: f64,
    pub hv_2d_p95: f64,
    pub hv_3d_qle: f64,
    pub canonical: ProfileScorecard,
}

/// Complete camera-agnostic Pareto saturation & oracle comparison report for any [`CameraProfile`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileParetoReport {
    pub camera_id: String,
    pub display_name: String,
    pub phase_detect_kind: &'static str,
    pub actuator_kind: ActuatorKind,
    pub backlash_steps: f64,
    pub aperture_f: f64,
    pub domain_randomization: bool,
    pub trials_per_point: usize,
    pub baseline: ProfileParetoFamily,
    pub hybrid_classical: ProfileParetoFamily,
    pub bayes_classical: ProfileParetoFamily,
    pub saturated_classical: ProfileParetoFamily,
    pub noisy_bayes_oracle: ProfileParetoFamily,
    pub kinematic_oracle: ProfileParetoFamily,
    pub delta_hv3d_vs_hybrid: f64,
    pub delta_hv_fl2_vs_hybrid: f64,
    pub delta_hv95_vs_hybrid: f64,
    pub total_safety_violations: u32,
    pub total_kinematic_undercuts: u32,
    /// Optional live pixel-to-pulse `AFQW v1` evaluation (omitted when no
    /// `--afqw-*` checkpoint is loaded so zero-ML JSON stays byte-identical).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub afqw_live: Option<crate::afqw_eval::AfqwProfileLiveReport>,
}

#[path = "profile_afqw.rs"]
mod profile_afqw;
pub use profile_afqw::{
    benchmark_camera_profile_pareto_with_afqw, benchmark_camera_profile_pareto_with_afqw_ext,
    benchmark_camera_profile_pareto_with_afqw_v3, ProfileAfqwOptions, ProfileClassicalExt,
};

fn summarize_profile_family(
    family_id: &str,
    is_oracle: bool,
    cards: &[ProfileScorecard],
    canonical_idx: usize,
) -> ProfileParetoFamily {
    const REF_P50_MS: f64 = 500.0;
    const REF_P95_MS: f64 = 1_200.0;
    const REF_MISS_PCT: f64 = 100.0;
    const REF_ENERGY_MJ: f64 = crate::pareto::HV_REF_ENERGY_MJ;

    let hv_cap = |cap: f64| {
        let pts: Vec<_> = cards
            .iter()
            .filter(|c| c.false_lock_pct <= cap + 1e-9)
            .map(|c| (c.p50_lock_ms, 100.0 - c.hit_crit_pct))
            .collect();
        hypervolume_2d_normalized(&pts, REF_P50_MS, REF_MISS_PCT)
    };
    let c50: Vec<_> = cards
        .iter()
        .map(|c| (c.p50_lock_ms, 100.0 - c.hit_crit_pct))
        .collect();
    let c95: Vec<_> = cards
        .iter()
        .map(|c| (c.p95_lock_ms, 100.0 - c.hit_crit_pct))
        .collect();
    let c3d: Vec<_> = cards
        .iter()
        .map(|c| (c.p50_lock_ms, 100.0 - c.hit_crit_pct, c.mean_energy_mj))
        .collect();
    ProfileParetoFamily {
        family_id: family_id.to_owned(),
        is_oracle,
        n_points: cards.len(),
        hv_2d_p50: hypervolume_2d_normalized(&c50, REF_P50_MS, REF_MISS_PCT),
        hv_2d_p50_fl_le_5: hv_cap(5.0),
        hv_2d_p50_fl_le_2: hv_cap(2.0),
        hv_2d_p95: hypervolume_2d_normalized(&c95, REF_P95_MS, REF_MISS_PCT),
        hv_3d_qle: hypervolume_3d_normalized(&c3d, REF_P50_MS, REF_MISS_PCT, REF_ENERGY_MJ),
        canonical: cards[canonical_idx.min(cards.len() - 1)].clone(),
    }
}

fn evaluate_profile_kinematic_oracle(
    profile: &CameraProfile,
    trials_per_scenario: usize,
    base_seed: u64,
    opts: &ProfileEvalOptions,
    optics: &dyn ForwardOpticsEvaluator,
) -> (ProfileScorecard, Vec<ProfileTrialOutcome>) {
    let aperture_f = profile
        .lens
        .clamp_f_number(opts.aperture_f.unwrap_or(profile.lens.min_f_number));
    let fw_opt = fw_optics_from_profile(profile);
    let mut out = Vec::with_capacity(ProfileScenarioKind::ALL.len() * trials_per_scenario);
    for scenario in ProfileScenarioKind::ALL {
        for idx in 0..trials_per_scenario {
            let seed = base_seed + idx as u64;
            let mut rng = SimRng::from_seed(
                seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (u64::from(profile.camera_id_u32()) << 17)
                    ^ (scenario as u64).wrapping_mul(0x517C_C1B7_2722_0A95),
            );
            let mut plant_cfg = PlantConfig::from_profile(profile);
            if opts.domain_randomization {
                let lash_scale = (profile.actuator().backlash_steps * 0.25).round() as i32;
                if lash_scale > 0 {
                    let drift = rng.int_inclusive(-lash_scale, lash_scale);
                    plant_cfg = plant_cfg.with_backlash_drift(drift);
                }
                let _ = rng.uniform(-0.04, 0.04);
                let _ = rng.normal(0.0, 0.25 * profile.lens.coc_limit_um);
            }
            let stroke_um = profile.lens.normal_stroke_um().max(20.0);
            let mfd_m = profile.lens.min_focus_distance_m();
            let (base_ev, dist_m, vel_mps) = match scenario {
                ProfileScenarioKind::DaylightStatic => {
                    (12.0, rng.uniform((2.2 * mfd_m).max(0.9), 5.0), 0.0)
                }
                ProfileScenarioKind::PortraitWideOpen => {
                    (10.0, rng.uniform((1.8 * mfd_m).max(0.75), 2.2), 0.0)
                }
                ProfileScenarioKind::IndoorDim => {
                    (4.5, rng.uniform((2.0 * mfd_m).max(0.9), 3.5), 0.0)
                }
                ProfileScenarioKind::NightLowLight => {
                    (0.0, rng.uniform((2.5 * mfd_m).max(1.1), 4.5), 0.0)
                }
                ProfileScenarioKind::ApproachingSubject => (10.5, rng.uniform(1.6, 3.6), -0.45),
                ProfileScenarioKind::HorizontalTexture => (9.5, rng.uniform(1.0, 3.5), 0.0),
                ProfileScenarioKind::ForegroundBusyBg => (10.0, rng.uniform(1.0, 2.0), 0.0),
                ProfileScenarioKind::CloseFocus => (
                    9.0,
                    rng.uniform((1.25 * mfd_m).max(0.25), (2.4 * mfd_m).max(0.75)),
                    0.0,
                ),
                ProfileScenarioKind::HandshakeBurst => (7.5, rng.uniform(1.1, 3.2), 0.0),
            };
            let eff_ev = profile.lens.effective_ev(base_ev, opts.nd_engaged);
            let focus_shift_um = profile.lens.focus_shift_um(aperture_f);
            let z0 =
                (profile.lens.extension_um(dist_m) + focus_shift_um).clamp(0.0, stroke_um * 0.96);
            let z1 = (profile
                .lens
                .extension_um((dist_m + vel_mps * 0.05).max(mfd_m * 1.05))
                + focus_shift_um)
                .clamp(0.0, stroke_um * 0.96);
            let vel_um_per_ms = (z1 - z0) / 50.0;
            let max_pos = profile.actuator().pos_max_steps.max(1);
            let init_frac = rng.uniform(0.05, 0.72);
            let init_pos = ((f64::from(max_pos) * init_frac).round() as i32).clamp(0, max_pos);
            let init_dir = if seed.is_multiple_of(2) {
                MotorDir::Far
            } else {
                MotorDir::Near
            };
            let mut plant = LeadscrewPlant::new(plant_cfg, init_pos, init_dir);
            let first_frame_ms = frame_dt_ms_for_ev(profile, eff_ev);
            let kin = evaluate_kinematic_oracle(&KinematicOracleInput {
                profile,
                start_opt_steps: plant.optical_pulse(),
                start_dir: init_dir,
                true_backlash_steps: i32::from(plant_cfg.true_backlash_pulses),
                target_ext_um_at_s1: z0 + vel_um_per_ms * first_frame_ms,
                target_vel_um_per_ms: vel_um_per_ms,
                shooting_aperture_f: aperture_f,
                coc_crit_um: profile.lens.coc_limit_um,
                coc_std_um: profile.lens.coc_standard_um,
                coc_false_lock_um: 1.5 * profile.lens.coc_limit_um,
                shutter_lag_ms: profile.body.shutter_lag_ms(),
                allow_pre_s1_motor: false,
                ambient_temp_c: Some(opts.ambient_temp_c),
                frame_plant_kinematics: false,
            });
            // Execute the exact 1-frame + 1-leg actuator move on `LeadscrewPlant` (identical plant
            // ramp/settle physics as `run_profile_trial` so per-trial undercut comparison is exact!).
            plant.advance_time_ms(first_frame_ms);
            let lash = i32::from(plant_cfg.true_backlash_pulses);
            let cur_opt = plant.optical_pulse();
            let act = profile.actuator();
            let tgt_cmd = if kin.final_opt_steps > cur_opt {
                kin.final_opt_steps
            } else if kin.final_opt_steps < cur_opt {
                (kin.final_opt_steps - lash).max(act.pos_min_steps)
            } else {
                init_pos
            };
            let eff_max_sps = act
                .max_velocity_at_temp_sps(Some(opts.ambient_temp_c))
                .max(1);
            let act_ms = if tgt_cmd != init_pos {
                plant.move_to(tgt_cmd, eff_max_sps, false).elapsed_ms
            } else {
                0.0
            };
            let total_ms = plant.time_ms();
            let true_z = (z0 + vel_um_per_ms * (total_ms + profile.body.shutter_lag_ms()))
                .clamp(0.0, stroke_um * 0.96);
            let abs_err = (true_z - plant.optical_um()).abs();
            let coc_um = profile.lens.coc_diameter_um(abs_err, aperture_f);
            let mtf = optics
                .evaluate_sharpness(&fw_opt, aperture_f, true_z - plant.optical_um())
                .mtf50_ratio;
            let hold_ms = (total_ms - act_ms).max(0.0);
            let energy_mj = (act.drive_power_mw * act_ms
                + act.hold_power_mw * hold_ms
                + profile.compute().active_power_mw * (total_ms * 0.15))
                * 1e-3;
            out.push(ProfileTrialOutcome {
                scenario,
                seed,
                status: AfStatus::Locked,
                abs_defocus_um: abs_err,
                coc_um,
                mtf50_ratio: mtf,
                hit_crit: coc_um <= profile.lens.coc_limit_um,
                hit_std: coc_um <= profile.lens.coc_standard_um,
                false_lock: coc_um > 1.5 * profile.lens.coc_limit_um,
                latency_ms: total_ms,
                active_drive_ms: act_ms,
                energy_mj,
                total_steps: plant.total_pulses().min(u64::from(u32::MAX)) as u32,
                reversals: 0,
                via_commands: 0,
                max_phase_sigma_um: 0.0,
                first_phase_sigma_um: None,
                safety_violations: 0,
            });
        }
    }
    (summarize_profile_trials(&out), out)
}

/// Evaluates the full zero-ML classical Pareto frontier (`Baseline`, `HybridAfController` 6-mode
/// sweep, `BayesAfController` 11-alpha sweep, joint saturated envelope) plus `O_obs` and `O_kin`
/// on any validated [`CameraProfile`], verifying zero safety and zero kinematic-undercut violations.
pub fn benchmark_camera_profile_pareto(
    profile: &CameraProfile,
    trials_per_scenario: usize,
    base_seed: u64,
    opts: &ProfileEvalOptions,
) -> ProfileParetoReport {
    const ALPHAS: [f64; 11] = [
        0.0, 0.10, 0.20, 0.30, 0.40, 0.55, 0.65, 0.75, 0.85, 0.93, 1.00,
    ];
    let optics = AnalyticDefocusOptics::default();
    let ap = profile
        .lens
        .clamp_f_number(opts.aperture_f.unwrap_or(profile.lens.min_f_number));
    let (kin_card, kin_trials) =
        evaluate_profile_kinematic_oracle(profile, trials_per_scenario, base_seed, opts, &optics);

    let um_per_step = PlantConfig::from_profile(profile).um_per_pulse.max(0.1);
    let max_sps_f = f64::from(
        profile
            .actuator()
            .max_velocity_at_temp_sps(Some(opts.ambient_temp_c))
            .max(1),
    );
    let r_crit_steps = (profile.lens.critical_half_dof_um(ap) / um_per_step).ceil();
    let r_fl_steps = (1.5 * profile.lens.critical_half_dof_um(ap) / um_per_step).ceil();
    let settle_ms = profile.actuator().settle_ms();
    let band_crit_ms = 1_000.0 * r_crit_steps / max_sps_f + settle_ms;
    let band_fl_ms = 1_000.0 * r_fl_steps / max_sps_f + settle_ms;
    let max_lash_steps = (profile.actuator().backlash_steps
        * if opts.domain_randomization { 1.25 } else { 1.0 })
    .ceil();
    // Audit every non-false-lock locked trial (both `hit_crit` and `coc_limit < coc <= 1.5*coc_limit`,
    // and including zero-step `total_steps == 0` commits!) against `O_kin`.
    let count_undercuts = |trials: &[ProfileTrialOutcome]| -> u32 {
        trials
            .iter()
            .zip(kin_trials.iter())
            .filter(|(t, ok)| {
                if t.status != AfStatus::Locked || t.false_lock {
                    return false;
                }
                let (r_steps, b_ms) = if t.hit_crit {
                    (r_crit_steps, band_crit_ms)
                } else {
                    (r_fl_steps, band_fl_ms)
                };
                ok.total_steps as f64 > r_steps + max_lash_steps + 4.0
                    && t.latency_ms + 1e-6 < (ok.latency_ms - b_ms).max(0.0)
            })
            .count() as u32
    };

    let mut total_safety = 0u32;
    let mut total_undercuts = 0u32;

    let mut base_ctrl = BaselineAfController::new();
    let (base_card, base_tr) = evaluate_profile_controller(
        profile,
        trials_per_scenario,
        base_seed,
        opts,
        &optics,
        &mut base_ctrl,
    );
    total_safety += base_card.safety_violations;
    total_undercuts += count_undercuts(&base_tr);

    let mut hybrid_cards = Vec::with_capacity(OperatingMode::ALL.len());
    for mode in OperatingMode::ALL {
        let mut mopts = *opts;
        mopts.operating_mode = Some(mode);
        let mut hc = HybridAfController::for_mode(profile, mode);
        let (sc, tr) = evaluate_profile_controller(
            profile,
            trials_per_scenario,
            base_seed,
            &mopts,
            &optics,
            &mut hc,
        );
        total_safety += sc.safety_violations;
        total_undercuts += count_undercuts(&tr);
        hybrid_cards.push(sc);
    }

    let mut bayes_cards = Vec::with_capacity(ALPHAS.len());
    for &a in &ALPHAS {
        let mut bc = BayesAfController::for_profile_alpha(profile, a)
            .with_ambient_temp_c(opts.ambient_temp_c);
        let (sc, tr) = evaluate_profile_controller(
            profile,
            trials_per_scenario,
            base_seed,
            opts,
            &optics,
            &mut bc,
        );
        total_safety += sc.safety_violations;
        total_undercuts += count_undercuts(&tr);
        bayes_cards.push(sc);
    }

    // Quarantined clairvoyant-likelihood noisy-observation Bayes oracle (`O_obs`): receives the
    // exact same noisy sensor stream and zero ground-truth `z*`, plus per-trial generative nuisance
    // parameters (foreground zone bitmask, unit backlash/gain/offset under DR, and scene velocity).
    let oracle_side_for = |scenario: ProfileScenarioKind, seed: u64| -> NoisyBayesSideInfo {
        let mut rng = SimRng::from_seed(
            seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (u64::from(profile.camera_id_u32()) << 17)
                ^ (scenario as u64).wrapping_mul(0x517C_C1B7_2722_0A95),
        );
        let mut plant_cfg = PlantConfig::from_profile(profile);
        let (phase_gain, phase_bias_um) = if opts.domain_randomization {
            let lash_scale = (profile.actuator().backlash_steps * 0.25).round() as i32;
            if lash_scale > 0 {
                let drift = rng.int_inclusive(-lash_scale, lash_scale);
                plant_cfg = plant_cfg.with_backlash_drift(drift);
            }
            (
                1.0 + rng.uniform(-0.04, 0.04),
                rng.normal(0.0, 0.25 * profile.lens.coc_limit_um),
            )
        } else {
            (1.0, 0.0)
        };
        let stroke_um = profile.lens.normal_stroke_um().max(20.0);
        let mfd_m = profile.lens.min_focus_distance_m();
        let (dist_m, vel_mps, has_bg): (f64, f64, bool) = match scenario {
            ProfileScenarioKind::DaylightStatic => {
                (rng.uniform((2.2 * mfd_m).max(0.9), 5.0), 0.0, false)
            }
            ProfileScenarioKind::PortraitWideOpen => {
                (rng.uniform((1.8 * mfd_m).max(0.75), 2.2), 0.0, false)
            }
            ProfileScenarioKind::IndoorDim => {
                (rng.uniform((2.0 * mfd_m).max(0.9), 3.5), 0.0, false)
            }
            ProfileScenarioKind::NightLowLight => {
                (rng.uniform((2.5 * mfd_m).max(1.1), 4.5), 0.0, false)
            }
            ProfileScenarioKind::ApproachingSubject => (rng.uniform(1.6, 3.6), -0.45, false),
            ProfileScenarioKind::HorizontalTexture => (rng.uniform(1.0, 3.5), 0.0, false),
            ProfileScenarioKind::ForegroundBusyBg => (rng.uniform(1.0, 2.0), 0.0, true),
            ProfileScenarioKind::CloseFocus => (
                rng.uniform((1.25 * mfd_m).max(0.25), (2.4 * mfd_m).max(0.75)),
                0.0,
                false,
            ),
            ProfileScenarioKind::HandshakeBurst => (rng.uniform(1.1, 3.2), 0.0, false),
        };
        let vel_um_per_ms = if vel_mps.abs() > 1e-9 {
            let focus_shift_um = profile.lens.focus_shift_um(ap);
            let z0 =
                (profile.lens.extension_um(dist_m) + focus_shift_um).clamp(0.0, stroke_um * 0.96);
            let z1 = (profile
                .lens
                .extension_um((dist_m + vel_mps * 0.05).max(mfd_m * 1.05))
                + focus_shift_um)
                .clamp(0.0, stroke_um * 0.96);
            (z1 - z0) / 50.0
        } else {
            0.0
        };
        let mut side = NoisyBayesSideInfo::blind_gaussian();
        side.ambient_temp_c = Some(opts.ambient_temp_c);
        side.cdaf_w_hi_f28_um = gr_af_core::NOMINAL_CDAF_SIGMA_HI_UM;
        side.cdaf_w_lo_f28_um = gr_af_core::NOMINAL_CDAF_SIGMA_LO_UM;
        // 5-zone `ForegroundBusyBg` puts foreground in zones `0..3` (`0b0111`) and background in
        // `3..5`; all 4-zone single-depth scenarios keep all 4 valid zones (`0b1111`).
        side.subject_tile_mask = if has_bg { 0b0000_0111 } else { 0b0000_1111 };
        side.true_backlash_steps = Some(i32::from(plant_cfg.true_backlash_pulses));
        side.true_phase_gain_scale = phase_gain;
        side.true_cal_offset_um = phase_bias_um;
        side.true_vel_um_per_ms = Some(vel_um_per_ms);
        side
    };

    let mut oobs_cards = Vec::with_capacity(ALPHAS.len());
    for &a in &ALPHAS {
        let mut out = Vec::with_capacity(ProfileScenarioKind::ALL.len() * trials_per_scenario);
        for sc in ProfileScenarioKind::ALL {
            for i in 0..trials_per_scenario {
                let seed = base_seed + i as u64;
                let side = oracle_side_for(sc, seed);
                let mut oc = NoisyBayesOracleController::new(profile, a, false, side);
                out.push(run_profile_trial(profile, sc, seed, opts, &optics, &mut oc));
            }
        }
        let sc = summarize_profile_trials(&out);
        total_safety += sc.safety_violations;
        oobs_cards.push(sc);
    }

    let mut sat_cards = Vec::with_capacity(1 + hybrid_cards.len() + bayes_cards.len());
    sat_cards.push(base_card.clone());
    sat_cards.extend(hybrid_cards.iter().cloned());
    sat_cards.extend(bayes_cards.iter().cloned());
    let sat_canon_idx = 1 + hybrid_cards.len() + 5;

    let baseline = summarize_profile_family("baseline", false, &[base_card], 0);
    let hybrid_classical = summarize_profile_family("hybrid_classical", false, &hybrid_cards, 2);
    let bayes_classical = summarize_profile_family("bayes_classical_s1", false, &bayes_cards, 5);
    let saturated_classical =
        summarize_profile_family("saturated_classical_s1", false, &sat_cards, sat_canon_idx);
    let noisy_bayes_oracle =
        summarize_profile_family("noisy_bayes_oracle_s1", true, &oobs_cards, 5);
    let kinematic_oracle = summarize_profile_family("kinematic_oracle_s1", true, &[kin_card], 0);

    let delta_hv3d_vs_hybrid = saturated_classical.hv_3d_qle - hybrid_classical.hv_3d_qle;
    let delta_hv_fl2_vs_hybrid =
        saturated_classical.hv_2d_p50_fl_le_2 - hybrid_classical.hv_2d_p50_fl_le_2;
    let delta_hv95_vs_hybrid = saturated_classical.hv_2d_p95 - hybrid_classical.hv_2d_p95;

    ProfileParetoReport {
        camera_id: profile.id.as_str().to_owned(),
        display_name: profile.display_name.as_str().to_owned(),
        phase_detect_kind: phase_detect_tag(profile.phase_detect()),
        actuator_kind: profile.actuator().kind,
        backlash_steps: profile.actuator().backlash_steps,
        aperture_f: ap,
        domain_randomization: opts.domain_randomization,
        trials_per_point: ProfileScenarioKind::ALL.len() * trials_per_scenario,
        baseline,
        hybrid_classical,
        bayes_classical,
        saturated_classical,
        noisy_bayes_oracle,
        kinematic_oracle,
        delta_hv3d_vs_hybrid,
        delta_hv_fl2_vs_hybrid,
        delta_hv95_vs_hybrid,
        total_safety_violations: total_safety,
        total_kinematic_undercuts: total_undercuts,
        afqw_live: None,
    }
}
