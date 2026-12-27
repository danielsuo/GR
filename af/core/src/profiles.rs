//! Built-in `#![no_std]` camera & interchangeable-lens profiles matching `af/profiles/*.toml`
//! field-for-field (enforced by automated TOML <-> `const` parity tests), plus firmware-verified
//! Micro Four Thirds presets in [`ALL_CAMERA_PROFILES`]:
//!
//! - [`RICOH_GR4`] (`ricoh_gr4`) — Ricoh GR IV, 18.3 mm f/2.8, 25.7 MP APS-C BSI masked-1D PDAF + stepper + IBIS
//! - [`RICOH_GR3`] (`ricoh_gr3`) — Ricoh GR III, 18.3 mm f/2.8, 24.2 MP APS-C FSI masked-1D PDAF + stepper + IBIS
//! - [`RICOH_GR3X`] (`ricoh_gr3x`) — Ricoh GR IIIx, 26.1 mm f/2.8, 24.2 MP APS-C FSI masked-1D PDAF + stepper + IBIS
//! - [`FUJI_X100VI`] (`fuji_x100vi`) — Fujifilm X100VI, 23 mm f/2 II unit-focus (4-stop ND, leaf), 40.2 MP X-Trans 6x6 + IBIS
//! - [`FUJI_XT30III`] (`fuji_xt30iii`) — Fujifilm X-T30 III (26.1 MP X-Trans 6x6, no IBIS, X-mount) + XF 23mm f/2 R WR internal-focus
//! - [`FUJI_XT30III_XC15_45`] (`fuji_xt30iii_xc15_45`) — Fujifilm X-T30 III + XC 15-45mm f/3.5-5.6 OIS PZ zoom (lens OIS)
//! - [`REF_FF_DUALPIXEL`] (`ref_ff_dualpixel`) — Reference 50 mm f/1.4 full-frame Dual-Pixel + low-lash VCM + IBIS
//! - [`REF_COMPACT_CDAF`] (`ref_compact_cdaf`) — Reference 23 mm f/2.0 APS-C CDAF-only (`PhaseDetectSpec::None`) + stepper
//! - [`PANASONIC_GM1_12_32`] (`panasonic_gm1_12_32`) — Panasonic Lumix DMC-GM1 + H-FS12032 12-32 mm (12.02 mm f/3.54 / T3.93, 240 Hz CDAF, 0 DFD, 1,570 steps)
//! - [`PANASONIC_GM5_12_32`] (`panasonic_gm5_12_32`) — Panasonic Lumix DMC-GM5 + H-FS12032 12-32 mm (12.02 mm f/3.54 / T3.93, EVF power budget, 240 Hz CDAF, 0 DFD)
//! - [`PANASONIC_GM1_12_32_TELE`] (`panasonic_gm1_12_32_tele`) — DMC-GM1 + H-FS12032 tele endpoint (32.0 mm f/5.6 / T6.08, 0.281 m MFD, 2,591 steps)
//! - [`PANASONIC_GM5_12_32_TELE`] (`panasonic_gm5_12_32_tele`) — DMC-GM5 + H-FS12032 tele endpoint (32.0 mm f/5.6 / T6.08, 0.281 m MFD, 2,591 steps)
//!
//! Exact, unpinned clean-room verified [`CameraProfile`] presets and extended physical
//! specification sheets for all 12 cameras live in [`verified`] (`VERIFIED_CAMERA_PROFILES`,
//! `ALL_VERIFIED_SPECS`, `verified_profile_by_id`, `physical_spec_by_id`). The top-level
//! [`ALL_CAMERA_PROFILES`] presets stay matched to `af/profiles/*.toml` and existing
//! downstream `fw`/`sim` plant calibrations until their atomic cross-crate cutover.
//!
//! Non-Ricoh profiles combine published optical/sensor/compute specifications with clearly
//! documented physical model estimates for uncalibrated internal actuator/noise parameters.
//! Zero proprietary firmware bytes, virtual addresses, register offsets, or debug symbols.

use crate::profile::{
    ActuatorKind, ActuatorSpec, BodySpec, CameraProfile, CfaPattern, ComputeEnvelope, ComputeIsa,
    ContrastScanSpec, FocusMechanism, ImuSpec, LensSpec, MountKind, PhaseArraySpec,
    PhaseDetectSpec, ProfileStr, RampStepSpec, SensorSpec, ShutterKind, Stabilization,
};

/// Standard Micro Four Thirds format circle-of-confusion diameter in micrometers.
pub const STANDARD_MFT_COC_UM: f64 = 15.0;
/// Standard APS-C format circle-of-confusion diameter in micrometers.
pub const STANDARD_APSC_COC_UM: f64 = 19.0;
/// Standard 35 mm full-frame format circle-of-confusion diameter in micrometers.
pub const STANDARD_FF_COC_UM: f64 = 30.0;

/// Ricoh GR III / GR IIIx shared contrast-scan table.
pub const RICOH_GR3_CONTRAST_SCAN: ContrastScanSpec = ContrastScanSpec {
    confirm_steps: [23, 23, 15, 10, 9, 9],
    defoc_cap_um: [2500.0, 2500.0, 9200.0, 14500.0, 7641.0, 4819.0],
    fine_step_steps: 14,
    coarse_step_steps: 48,
};

/// Ricoh GR IV contrast-scan table.
pub const RICOH_GR4_CONTRAST_SCAN: ContrastScanSpec = ContrastScanSpec {
    confirm_steps: [18, 21, 14, 18, 19, 19],
    defoc_cap_um: [1405.0, 3447.0, 5684.0, 4889.0, 2993.0, 1894.0],
    fine_step_steps: 16,
    coarse_step_steps: 60,
};

/// Ricoh GR III / GR IIIx 24.2 MP FSI APS-C 1D horizontal masked-pixel PDAF array (`26.35%` area).
pub const RICOH_GR3_PHASE_ARRAY: PhaseArraySpec = PhaseArraySpec {
    strip_length_px: 96,
    strip_rows: 8,
    max_disparity_px: 20,
    pairs_per_row: 251,
    num_rows: 11,
    grid_cols: 16,
    grid_rows: 11,
    pair_density: 0.00023,
    coverage_x0_norm: 0.2491665310329861,
    coverage_x1_norm: 0.7509999593098959,
    coverage_y0_norm: 0.2375,
    coverage_y1_norm: 0.7625,
    pupil_throughput: 0.5,
    base_length_ratio: 0.4244131815783876,
    ref_phase_slope_f28_um_per_px: 25.795617282720755,
    ref_flux_ev2_e_per_s: 188.0,
    min_ev: -1.0,
    tick_rate_hz: 60.0,
    max_tick_rate_hz: 60.0,
    compute_latency_us: 1_200,
    adc_pedestal_u16: 16_384,
    adc_scale_u16: 32_768,
    adc_clip_u16: 48_497,
    ring_slots: 4,
    contrast_gate_primary: 6.956521739130435,
    contrast_gate_secondary: 8.695652173913043,
};

/// Ricoh GR IV 25.7 MP BSI APS-C 1D horizontal masked-pixel PDAF array (`62.53%` area).
pub const RICOH_GR4_PHASE_ARRAY: PhaseArraySpec = PhaseArraySpec {
    strip_length_px: 116,
    strip_rows: 8,
    max_disparity_px: 24,
    pairs_per_row: 453,
    num_rows: 15,
    grid_cols: 16,
    grid_rows: 14,
    pair_density: 0.00053,
    coverage_x0_norm: 0.06136949327256945,
    coverage_x1_norm: 0.9392764621310764,
    coverage_y0_norm: 0.1446222941080729,
    coverage_y1_norm: 0.8568313598632812,
    pupil_throughput: 0.5,
    base_length_ratio: 0.4244131815783876,
    ref_phase_slope_f28_um_per_px: 24.806015596682873,
    ref_flux_ev2_e_per_s: 226.5,
    min_ev: -4.0,
    tick_rate_hz: 59.97,
    max_tick_rate_hz: 199.96,
    compute_latency_us: 1_000,
    adc_pedestal_u16: 16_384,
    adc_scale_u16: 32_768,
    adc_clip_u16: 48_497,
    ring_slots: 8,
    contrast_gate_primary: 6.956521739130435,
    contrast_gate_secondary: 8.695652173913043,
};

/// Ricoh GR IV (`ricoh_gr4`) — 18.3 mm f/2.8..f/16, 25.7 MP BSI APS-C, masked-1D PDAF, 2500 sps stepper, 5-axis IBIS.
pub const RICOH_GR4: CameraProfile = CameraProfile {
    id: ProfileStr::new("ricoh_gr4"),
    display_name: ProfileStr::new("Ricoh GR IV"),
    body: BodySpec {
        mount: MountKind::Fixed,
        shutter: ShutterKind::Leaf,
        stabilization: Stabilization::Ibis,
        ibis_max_shift_um: 450.0,
        shutter_lag_us: 45_000,
        capture_open_base_us: 17_000,
        default_snap_distance_mm: 2_000.0,
        has_focus_limiter: true,
        sensor: SensorSpec {
            width_mm: 23.3,
            height_mm: 15.5,
            active_width_px: 6192,
            active_height_px: 4128,
            pixel_pitch_um: 3.76,
            cfa: CfaPattern::Bayer2x2,
            quantum_efficiency: 0.65,
            read_noise_e: 1.1,
            shot_noise_gain: 1.0,
            dark_current_e_per_s: 0.08,
            row_noise_e: 0.25,
            full_well_e: 50_000.0,
            saturation_code_u16: 16_383,
            base_iso: 100.0,
            max_iso: 204_800.0,
            live_view_width_px: 128,
            live_view_height_px: 96,
            live_view_rate_hz: 59.97,
            max_contrast_rate_hz: 400.0,
            min_live_view_rate_hz: 7.5,
            min_exposure_us: 125,
            max_af_exposure_us: 133_400,
            ev_min_ev: -4.0,
            ev_max_ev: 18.0,
        },
        phase_detect: PhaseDetectSpec::MaskedPixel1D(RICOH_GR4_PHASE_ARRAY),
        imu: ImuSpec {
            present: true,
            axes: 5,
            sample_rate_hz: 500.0,
            gyro_noise_rad_s: 0.0025,
            pan_veto_rad_s: 0.55,
        },
        compute: ComputeEnvelope {
            isa: ComputeIsa::Armv7Neon,
            af_cores: 1,
            clock_mhz: 800,
            has_npu_dsp: false,
            peak_int8_gops: 6.4,
            active_latency_budget_us: 15_000,
            fast_phase_budget_us: 2_000,
            ram_cap_bytes: 83_886_080,
            storage_cap_bytes: 134_217_728,
            active_power_mw: 380.0,
            idle_power_mw: 0.0,
        },
        contrast_scan: RICOH_GR4_CONTRAST_SCAN,
    },
    lens: LensSpec {
        name: ProfileStr::new("GR 18.3mm f/2.8"),
        focus_mechanism: FocusMechanism::InternalFocus,
        focal_length_mm: 18.3,
        focal_range_mm: None,
        min_f_number: 2.8,
        zoom_min_f_range: None,
        zoom_mfd_range_mm: None,
        max_f_number: 16.0,
        min_focus_distance_mm: 100.0,
        macro_min_focus_distance_mm: 60.0,
        image_plane_um_per_step: 7.32,
        focus_shift_um_per_stop: 0.0,
        breathing_pct_at_mfd: 1.8,
        coc_limit_um: 7.5,
        coc_standard_um: STANDARD_APSC_COC_UM,
        built_in_nd_stops: 2.0,
        has_ois: false,
        ois_max_shift_um: 0.0,
        aperture_settle_us: 27_900,
        actuator: ActuatorSpec {
            kind: ActuatorKind::Stepper,
            pos_min_steps: -160,
            pos_max_steps: 400,
            hard_min_steps: -176,
            hard_max_steps: 416,
            home_pos_steps: -83,
            infinity_pos_steps: -130,
            max_velocity_sps: 2500,
            scan_velocity_sps: 1500,
            cold_max_velocity_sps: 1500,
            cold_derate_below_c: 5.0,
            accel_sps2: 500_000.0,
            ramp_us: 5_000,
            settle_us: 5_000,
            settle_steps: 5,
            wobble_steps: 8,
            backlash_steps: 10.0,
            hysteresis_steps: 0.5,
            drive_power_mw: 1_000.0,
            hold_power_mw: 0.0,
            ramp_table: [
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 500,
                },
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 800,
                },
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 1000,
                },
                RampStepSpec {
                    steps: 0,
                    velocity_sps: 2500,
                },
            ],
        },
    },
};

/// Ricoh GR III (`ricoh_gr3`) — 18.3 mm f/2.8..f/16, 24.2 MP FSI APS-C, masked-1D PDAF, 2000 sps stepper, 3-axis IBIS.
pub const RICOH_GR3: CameraProfile = CameraProfile {
    id: ProfileStr::new("ricoh_gr3"),
    display_name: ProfileStr::new("Ricoh GR III"),
    body: BodySpec {
        mount: MountKind::Fixed,
        shutter: ShutterKind::Leaf,
        stabilization: Stabilization::Ibis,
        ibis_max_shift_um: 380.0,
        shutter_lag_us: 45_000,
        capture_open_base_us: 112_000,
        default_snap_distance_mm: 2_000.0,
        has_focus_limiter: false,
        sensor: SensorSpec {
            width_mm: 23.5,
            height_mm: 15.6,
            active_width_px: 6000,
            active_height_px: 4000,
            pixel_pitch_um: 3.91,
            cfa: CfaPattern::Bayer2x2,
            quantum_efficiency: 0.5,
            read_noise_e: 1.5,
            shot_noise_gain: 1.0,
            dark_current_e_per_s: 0.14,
            row_noise_e: 0.35,
            full_well_e: 45_000.0,
            saturation_code_u16: 16_383,
            base_iso: 100.0,
            max_iso: 102_400.0,
            live_view_width_px: 128,
            live_view_height_px: 96,
            live_view_rate_hz: 60.0,
            max_contrast_rate_hz: 60.0,
            min_live_view_rate_hz: 7.5,
            min_exposure_us: 125,
            max_af_exposure_us: 133_333,
            ev_min_ev: -2.0,
            ev_max_ev: 18.0,
        },
        phase_detect: PhaseDetectSpec::MaskedPixel1D(RICOH_GR3_PHASE_ARRAY),
        imu: ImuSpec {
            present: true,
            axes: 3,
            sample_rate_hz: 500.0,
            gyro_noise_rad_s: 0.003,
            pan_veto_rad_s: 0.55,
        },
        compute: ComputeEnvelope {
            isa: ComputeIsa::Armv7Neon,
            af_cores: 1,
            clock_mhz: 600,
            has_npu_dsp: false,
            peak_int8_gops: 4.8,
            active_latency_budget_us: 15_000,
            fast_phase_budget_us: 2_500,
            ram_cap_bytes: 67_108_864,
            storage_cap_bytes: 67_108_864,
            active_power_mw: 340.0,
            idle_power_mw: 0.0,
        },
        contrast_scan: RICOH_GR3_CONTRAST_SCAN,
    },
    lens: LensSpec {
        name: ProfileStr::new("GR 18.3mm f/2.8 III"),
        focus_mechanism: FocusMechanism::UnitFocus,
        focal_length_mm: 18.3,
        focal_range_mm: None,
        min_f_number: 2.8,
        zoom_min_f_range: None,
        zoom_mfd_range_mm: None,
        max_f_number: 16.0,
        min_focus_distance_mm: 100.0,
        macro_min_focus_distance_mm: 60.0,
        image_plane_um_per_step: 11.61197254614873,
        focus_shift_um_per_stop: 0.0,
        breathing_pct_at_mfd: 2.1,
        coc_limit_um: 8.0,
        coc_standard_um: STANDARD_APSC_COC_UM,
        built_in_nd_stops: 2.0,
        has_ois: false,
        ois_max_shift_um: 0.0,
        aperture_settle_us: 30_000,
        actuator: ActuatorSpec {
            kind: ActuatorKind::Stepper,
            pos_min_steps: -127,
            pos_max_steps: 353,
            hard_min_steps: -142,
            hard_max_steps: 363,
            home_pos_steps: -85,
            infinity_pos_steps: 0,
            max_velocity_sps: 2000,
            scan_velocity_sps: 1000,
            cold_max_velocity_sps: 1200,
            cold_derate_below_c: 5.0,
            accel_sps2: 333_333.0,
            ramp_us: 6_000,
            settle_us: 10_000,
            settle_steps: 10,
            wobble_steps: 8,
            backlash_steps: 28.0,
            hysteresis_steps: 0.75,
            drive_power_mw: 440.0,
            hold_power_mw: 0.0,
            ramp_table: [
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 500,
                },
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 800,
                },
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 1000,
                },
                RampStepSpec {
                    steps: 0,
                    velocity_sps: 2000,
                },
            ],
        },
    },
};

/// Ricoh GR IIIx (`ricoh_gr3x`) — 26.1 mm f/2.8..f/16, 24.2 MP FSI APS-C, masked-1D PDAF, 1500 sps stepper, 3-axis IBIS.
pub const RICOH_GR3X: CameraProfile = CameraProfile {
    id: ProfileStr::new("ricoh_gr3x"),
    display_name: ProfileStr::new("Ricoh GR IIIx"),
    body: RICOH_GR3.body,
    lens: LensSpec {
        name: ProfileStr::new("GR 26.1mm f/2.8"),
        focus_mechanism: FocusMechanism::UnitFocus,
        focal_length_mm: 26.1,
        focal_range_mm: None,
        min_f_number: 2.8,
        zoom_min_f_range: None,
        zoom_mfd_range_mm: None,
        max_f_number: 16.0,
        min_focus_distance_mm: 200.0,
        macro_min_focus_distance_mm: 120.0,
        image_plane_um_per_step: 10.911675000496809,
        focus_shift_um_per_stop: 0.0,
        breathing_pct_at_mfd: 2.4,
        coc_limit_um: 8.0,
        coc_standard_um: STANDARD_APSC_COC_UM,
        built_in_nd_stops: 2.0,
        has_ois: false,
        ois_max_shift_um: 0.0,
        aperture_settle_us: 30_000,
        actuator: ActuatorSpec {
            kind: ActuatorKind::Stepper,
            pos_min_steps: -100,
            pos_max_steps: 359,
            hard_min_steps: -110,
            hard_max_steps: 369,
            home_pos_steps: -58,
            infinity_pos_steps: 0,
            max_velocity_sps: 1500,
            scan_velocity_sps: 1000,
            cold_max_velocity_sps: 1000,
            cold_derate_below_c: 5.0,
            accel_sps2: 250_000.0,
            ramp_us: 6_000,
            settle_us: 10_000,
            settle_steps: 10,
            wobble_steps: 10,
            backlash_steps: 28.0,
            hysteresis_steps: 0.75,
            drive_power_mw: 460.0,
            hold_power_mw: 0.0,
            ramp_table: [
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 500,
                },
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 800,
                },
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 1000,
                },
                RampStepSpec {
                    steps: 0,
                    velocity_sps: 1500,
                },
            ],
        },
    },
};

/// Shared X-Processor 5 class compute envelope (public 64-bit quad-core ARM + AI/DSP tier;
/// latency/RAM/power figures are clean-room physical model envelopes).
pub const FUJI_XPROC5_COMPUTE: ComputeEnvelope = ComputeEnvelope {
    isa: ComputeIsa::Arm64Neon,
    af_cores: 4,
    clock_mhz: 1200,
    has_npu_dsp: true,
    peak_int8_gops: 256.0,
    active_latency_budget_us: 8_000,
    fast_phase_budget_us: 1_000,
    ram_cap_bytes: 268_435_456,
    storage_cap_bytes: 536_870_912,
    active_power_mw: 620.0,
    idle_power_mw: 0.0,
};

/// Panasonic Venus Engine compute envelope for DMC-GM1 (dual-core AM34/MN103S RTOS + ARMv7-A,
/// DMW-BLH7 5.0 Wh / 680 mAh battery, no EVF).
pub const PANASONIC_GM1_COMPUTE: ComputeEnvelope = ComputeEnvelope {
    isa: ComputeIsa::Armv7Neon,
    af_cores: 1,
    clock_mhz: 480,
    has_npu_dsp: false,
    peak_int8_gops: 3.2,
    active_latency_budget_us: 14_000,
    fast_phase_budget_us: 2_500,
    ram_cap_bytes: 33_554_432,
    storage_cap_bytes: 33_554_432,
    active_power_mw: 360.0,
    idle_power_mw: 0.0,
};

/// Panasonic Venus Engine compute envelope for DMC-GM5 (same Venus Engine + DMW-BLH7 5.0 Wh /
/// 680 mAh battery class, plus 1.166M-dot EVF live-view power budget).
pub const PANASONIC_GM5_COMPUTE: ComputeEnvelope = ComputeEnvelope {
    isa: ComputeIsa::Armv7Neon,
    af_cores: 1,
    clock_mhz: 480,
    has_npu_dsp: false,
    peak_int8_gops: 3.2,
    active_latency_budget_us: 14_000,
    fast_phase_budget_us: 2_500,
    ram_cap_bytes: 33_554_432,
    storage_cap_bytes: 33_554_432,
    active_power_mw: 420.0,
    idle_power_mw: 60.0,
};

/// Composable camera bodies for interchangeable-lens attachment via [`CameraProfile::with_lens`].
pub mod bodies {
    use super::*;

    /// Fujifilm X-T30 III body — 26.1 MP APS-C BSI X-Trans CMOS 4 (`23.5x15.6 mm`, `6240x4160`,
    /// `3.76 um`), no IBIS (`Stabilization::None`), interchangeable X-mount, 425-zone green-site
    /// masked PDAF, X-Processor 5 compute envelope.
    pub const FUJI_XT30III_BODY: BodySpec = BodySpec {
        mount: MountKind::Interchangeable,
        shutter: ShutterKind::FocalPlane,
        stabilization: Stabilization::None,
        ibis_max_shift_um: 0.0,
        shutter_lag_us: 38_000,
        capture_open_base_us: 68_000,
        default_snap_distance_mm: 2_000.0,
        has_focus_limiter: true,
        sensor: SensorSpec {
            width_mm: 23.5,
            height_mm: 15.6,
            active_width_px: 6240,
            active_height_px: 4160,
            pixel_pitch_um: 3.76,
            cfa: CfaPattern::XTrans6x6,
            quantum_efficiency: 0.64,
            read_noise_e: 1.15,
            shot_noise_gain: 1.0,
            dark_current_e_per_s: 0.09,
            row_noise_e: 0.22,
            full_well_e: 48_000.0,
            saturation_code_u16: 16_383,
            base_iso: 160.0,
            max_iso: 51_200.0,
            live_view_width_px: 192,
            live_view_height_px: 128,
            live_view_rate_hz: 60.0,
            max_contrast_rate_hz: 240.0,
            min_live_view_rate_hz: 7.5,
            min_exposure_us: 100,
            max_af_exposure_us: 133_333,
            ev_min_ev: -6.0,
            ev_max_ev: 19.0,
        },
        phase_detect: PhaseDetectSpec::MaskedPixel1D(PhaseArraySpec {
            strip_length_px: 128,
            strip_rows: 8,
            max_disparity_px: 24,
            pairs_per_row: 520,
            num_rows: 34,
            grid_cols: 25,
            grid_rows: 17,
            pair_density: 0.0014,
            coverage_x0_norm: 0.05,
            coverage_x1_norm: 0.95,
            coverage_y0_norm: 0.05,
            coverage_y1_norm: 0.95,
            pupil_throughput: 0.5,
            base_length_ratio: 0.4244131815783876,
            ref_phase_slope_f28_um_per_px: 24.806015596682873,
            ref_flux_ev2_e_per_s: 235.0,
            min_ev: -6.0,
            tick_rate_hz: 120.0,
            max_tick_rate_hz: 240.0,
            compute_latency_us: 650,
            adc_pedestal_u16: 4_096,
            adc_scale_u16: 49_152,
            adc_clip_u16: 52_265,
            ring_slots: 8,
            contrast_gate_primary: 5.5,
            contrast_gate_secondary: 7.5,
        }),
        imu: ImuSpec {
            present: true,
            axes: 3,
            sample_rate_hz: 500.0,
            gyro_noise_rad_s: 0.0025,
            pan_veto_rad_s: 0.6,
        },
        compute: FUJI_XPROC5_COMPUTE,
        contrast_scan: ContrastScanSpec::GENERIC,
    };

    /// Reference 45 MP 35 mm full-frame Dual-Pixel mirrorless body with 5-axis IBIS.
    pub const REF_FF_DUALPIXEL_BODY: BodySpec = BodySpec {
        mount: MountKind::Interchangeable,
        shutter: ShutterKind::FocalPlane,
        stabilization: Stabilization::Ibis,
        ibis_max_shift_um: 650.0,
        shutter_lag_us: 30_000,
        capture_open_base_us: 52_000,
        default_snap_distance_mm: 3_000.0,
        has_focus_limiter: true,
        sensor: SensorSpec {
            width_mm: 36.0,
            height_mm: 24.0,
            active_width_px: 8192,
            active_height_px: 5464,
            pixel_pitch_um: 4.39,
            cfa: CfaPattern::Bayer2x2,
            quantum_efficiency: 0.72,
            read_noise_e: 1.0,
            shot_noise_gain: 1.0,
            dark_current_e_per_s: 0.05,
            row_noise_e: 0.18,
            full_well_e: 72_000.0,
            saturation_code_u16: 16_383,
            base_iso: 100.0,
            max_iso: 102_400.0,
            live_view_width_px: 192,
            live_view_height_px: 128,
            live_view_rate_hz: 120.0,
            max_contrast_rate_hz: 240.0,
            min_live_view_rate_hz: 15.0,
            min_exposure_us: 62,
            max_af_exposure_us: 66_667,
            ev_min_ev: -6.5,
            ev_max_ev: 20.0,
        },
        phase_detect: PhaseDetectSpec::DualPixel(PhaseArraySpec {
            strip_length_px: 160,
            strip_rows: 12,
            max_disparity_px: 32,
            pairs_per_row: 8192,
            num_rows: 5464,
            grid_cols: 45,
            grid_rows: 31,
            pair_density: 1.0,
            coverage_x0_norm: 0.01,
            coverage_x1_norm: 0.99,
            coverage_y0_norm: 0.01,
            coverage_y1_norm: 0.99,
            pupil_throughput: 0.5,
            base_length_ratio: 0.5,
            ref_phase_slope_f28_um_per_px: 24.584,
            ref_flux_ev2_e_per_s: 360.0,
            min_ev: -6.5,
            tick_rate_hz: 120.0,
            max_tick_rate_hz: 240.0,
            compute_latency_us: 450,
            adc_pedestal_u16: 1_024,
            adc_scale_u16: 60_000,
            adc_clip_u16: 59_824,
            ring_slots: 8,
            contrast_gate_primary: 3.0,
            contrast_gate_secondary: 4.5,
        }),
        imu: ImuSpec {
            present: true,
            axes: 6,
            sample_rate_hz: 1000.0,
            gyro_noise_rad_s: 0.0015,
            pan_veto_rad_s: 0.75,
        },
        compute: ComputeEnvelope {
            isa: ComputeIsa::Arm64DotProd,
            af_cores: 4,
            clock_mhz: 1500,
            has_npu_dsp: true,
            peak_int8_gops: 512.0,
            active_latency_budget_us: 6_000,
            fast_phase_budget_us: 800,
            ram_cap_bytes: 268_435_456,
            storage_cap_bytes: 536_870_912,
            active_power_mw: 750.0,
            idle_power_mw: 0.0,
        },
        contrast_scan: ContrastScanSpec::GENERIC,
    };

    /// Panasonic Lumix DMC-GM1 body — 16.0 MP Micro Four Thirds Live MOS (`17.3x13.0 mm`,
    /// `4592x3448`, `3.75 um`, Bayer 2x2), 240 Hz contrast-only (`PhaseDetectSpec::None`, 0 DFD),
    /// no IBIS (`Stabilization::None`), interchangeable MFT mount, DMW-BLH7 5.0 Wh / 680 mAh
    /// battery class.
    pub const PANASONIC_GM1_BODY: BodySpec = BodySpec {
        mount: MountKind::Interchangeable,
        shutter: ShutterKind::FocalPlane,
        stabilization: Stabilization::None,
        ibis_max_shift_um: 0.0,
        shutter_lag_us: 45_000,
        capture_open_base_us: 60_000,
        default_snap_distance_mm: 2_000.0,
        has_focus_limiter: false,
        sensor: SensorSpec {
            width_mm: 17.3,
            height_mm: 13.0,
            active_width_px: 4592,
            active_height_px: 3448,
            pixel_pitch_um: 3.75,
            cfa: CfaPattern::Bayer2x2,
            quantum_efficiency: 0.56,
            read_noise_e: 2.2,
            shot_noise_gain: 1.0,
            dark_current_e_per_s: 0.14,
            row_noise_e: 0.35,
            full_well_e: 36_000.0,
            saturation_code_u16: 4_095,
            base_iso: 200.0,
            max_iso: 25_600.0,
            live_view_width_px: 192,
            live_view_height_px: 144,
            live_view_rate_hz: 60.0,
            max_contrast_rate_hz: 240.0,
            min_live_view_rate_hz: 15.0,
            min_exposure_us: 62,
            max_af_exposure_us: 133_333,
            ev_min_ev: -4.0,
            ev_max_ev: 18.0,
        },
        phase_detect: PhaseDetectSpec::None,
        imu: ImuSpec::NONE,
        compute: PANASONIC_GM1_COMPUTE,
        contrast_scan: ContrastScanSpec::GENERIC,
    };

    /// Panasonic Lumix DMC-GM5 body — same 16.0 MP Micro Four Thirds 240 Hz contrast-only
    /// sensor/MFT stack as [`PANASONIC_GM1_BODY`] with EVF live-view power budget (`PANASONIC_GM5_COMPUTE`).
    pub const PANASONIC_GM5_BODY: BodySpec = BodySpec {
        compute: PANASONIC_GM5_COMPUTE,
        ..PANASONIC_GM1_BODY
    };
}

/// Composable interchangeable-lens specifications for [`CameraProfile::with_lens`].
pub mod lenses {
    use super::*;

    /// Fujinon `XF 23mm f/2 R WR` — lightweight internal-focus prime (fast quiet stepping motor,
    /// low 3-step backlash, 220 mm MFD, no OIS; actuator kinematics are physical estimates).
    pub const FUJI_XF_23_F2_R_WR: LensSpec = LensSpec {
        name: ProfileStr::new("XF 23mm f/2 R WR"),
        focus_mechanism: FocusMechanism::InternalFocus,
        focal_length_mm: 23.0,
        focal_range_mm: None,
        min_f_number: 2.0,
        zoom_min_f_range: None,
        zoom_mfd_range_mm: None,
        max_f_number: 16.0,
        min_focus_distance_mm: 220.0,
        macro_min_focus_distance_mm: 220.0,
        image_plane_um_per_step: 5.837121946589903,
        focus_shift_um_per_stop: 1.2,
        breathing_pct_at_mfd: 1.6,
        coc_limit_um: 7.5,
        coc_standard_um: STANDARD_APSC_COC_UM,
        built_in_nd_stops: 0.0,
        has_ois: false,
        ois_max_shift_um: 0.0,
        aperture_settle_us: 18_000,
        actuator: ActuatorSpec {
            kind: ActuatorKind::Stepper,
            pos_min_steps: -40,
            pos_max_steps: 460,
            hard_min_steps: -56,
            hard_max_steps: 476,
            home_pos_steps: -24,
            infinity_pos_steps: 0,
            max_velocity_sps: 4800,
            scan_velocity_sps: 3200,
            cold_max_velocity_sps: 3600,
            cold_derate_below_c: 0.0,
            accel_sps2: 1_920_000.0,
            ramp_us: 2_500,
            settle_us: 2_500,
            settle_steps: 3,
            wobble_steps: 5,
            backlash_steps: 3.0,
            hysteresis_steps: 0.35,
            drive_power_mw: 280.0,
            hold_power_mw: 0.0,
            ramp_table: [
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 1200,
                },
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 2400,
                },
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 3600,
                },
                RampStepSpec {
                    steps: 0,
                    velocity_sps: 4800,
                },
            ],
        },
    };

    /// Fujinon `XC 15-45mm f/3.5-5.6 OIS PZ` — variable-aperture power-zoom (`15..=45 mm`,
    /// `f/3.5..=5.6` wide open, `130..=350 mm` MFD) with in-lens OIS and internal-focus stepper.
    pub const FUJI_XC_15_45_OIS_PZ: LensSpec = LensSpec {
        name: ProfileStr::new("XC 15-45mm f/3.5-5.6 OIS PZ"),
        focus_mechanism: FocusMechanism::InternalFocus,
        focal_length_mm: 15.0,
        focal_range_mm: Some([15.0, 45.0]),
        min_f_number: 3.5,
        zoom_min_f_range: Some([3.5, 5.6]),
        zoom_mfd_range_mm: Some([130.0, 350.0]),
        max_f_number: 22.0,
        min_focus_distance_mm: 130.0,
        macro_min_focus_distance_mm: 130.0,
        image_plane_um_per_step: 4.076086956521739,
        focus_shift_um_per_stop: 0.8,
        breathing_pct_at_mfd: 2.0,
        coc_limit_um: 7.5,
        coc_standard_um: STANDARD_APSC_COC_UM,
        built_in_nd_stops: 0.0,
        has_ois: true,
        ois_max_shift_um: 320.0,
        aperture_settle_us: 22_000,
        actuator: ActuatorSpec {
            kind: ActuatorKind::Stepper,
            pos_min_steps: -40,
            pos_max_steps: 480,
            hard_min_steps: -56,
            hard_max_steps: 496,
            home_pos_steps: -24,
            infinity_pos_steps: 0,
            max_velocity_sps: 3600,
            scan_velocity_sps: 2400,
            cold_max_velocity_sps: 2600,
            cold_derate_below_c: 0.0,
            accel_sps2: 1_200_000.0,
            ramp_us: 3_000,
            settle_us: 3_500,
            settle_steps: 4,
            wobble_steps: 6,
            backlash_steps: 4.0,
            hysteresis_steps: 0.4,
            drive_power_mw: 310.0,
            hold_power_mw: 0.0,
            ramp_table: [
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 900,
                },
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 1800,
                },
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 2700,
                },
                RampStepSpec {
                    steps: 0,
                    velocity_sps: 3600,
                },
            ],
        },
    };

    /// Reference `50mm f/1.4 VCM` — fast full-frame prime driven by a 0.5-step-lash VCM.
    pub const REF_FF_50_F14_VCM: LensSpec = LensSpec {
        name: ProfileStr::new("Reference 50mm f/1.4 VCM"),
        focus_mechanism: FocusMechanism::FloatingGroup,
        focal_length_mm: 50.0,
        focal_range_mm: None,
        min_f_number: 1.4,
        zoom_min_f_range: None,
        zoom_mfd_range_mm: None,
        max_f_number: 16.0,
        min_focus_distance_mm: 450.0,
        macro_min_focus_distance_mm: 450.0,
        image_plane_um_per_step: 7.8125,
        focus_shift_um_per_stop: 3.5,
        breathing_pct_at_mfd: 2.8,
        coc_limit_um: 8.8,
        coc_standard_um: STANDARD_FF_COC_UM,
        built_in_nd_stops: 0.0,
        has_ois: false,
        ois_max_shift_um: 0.0,
        aperture_settle_us: 14_000,
        actuator: ActuatorSpec {
            kind: ActuatorKind::Vcm,
            pos_min_steps: -40,
            pos_max_steps: 800,
            hard_min_steps: -60,
            hard_max_steps: 820,
            home_pos_steps: 0,
            infinity_pos_steps: 0,
            max_velocity_sps: 8000,
            scan_velocity_sps: 6000,
            cold_max_velocity_sps: 7200,
            cold_derate_below_c: -5.0,
            accel_sps2: 5_333_333.0,
            ramp_us: 1_500,
            settle_us: 1_200,
            settle_steps: 1,
            wobble_steps: 4,
            backlash_steps: 0.5,
            hysteresis_steps: 0.2,
            drive_power_mw: 240.0,
            hold_power_mw: 35.0,
            ramp_table: [
                RampStepSpec {
                    steps: 1,
                    velocity_sps: 4000,
                },
                RampStepSpec {
                    steps: 1,
                    velocity_sps: 6000,
                },
                RampStepSpec {
                    steps: 1,
                    velocity_sps: 7200,
                },
                RampStepSpec {
                    steps: 0,
                    velocity_sps: 8000,
                },
            ],
        },
    };

    /// Panasonic Lumix G Vario `12-32mm f/3.5-5.6 ASPH. MEGA O.I.S.` (`H-FS12032`, Zone 0 wide
    /// endpoint: `12.02 mm`, `24 mm` eq., `f/3.54`, `T3.93`, `0.184 m` MFD, `1,570` focus steps,
    /// internal-focus 240 Hz stepper, MEGA O.I.S.).
    pub const PANASONIC_H_FS12032: LensSpec = LensSpec {
        name: ProfileStr::new("Lumix G Vario 12-32mm f/3.5-5.6 ASPH. MEGA O.I.S."),
        focus_mechanism: FocusMechanism::InternalFocus,
        focal_length_mm: 12.02,
        focal_range_mm: Some([12.02, 32.0]),
        min_f_number: 3.54,
        zoom_min_f_range: Some([3.54, 5.6]),
        zoom_mfd_range_mm: Some([184.0, 281.0]),
        max_f_number: 22.0,
        min_focus_distance_mm: 184.0,
        macro_min_focus_distance_mm: 184.0,
        image_plane_um_per_step: 0.5350955488084453,
        focus_shift_um_per_stop: 0.6,
        breathing_pct_at_mfd: 1.8,
        coc_limit_um: 7.5,
        coc_standard_um: STANDARD_MFT_COC_UM,
        built_in_nd_stops: 0.0,
        has_ois: true,
        ois_max_shift_um: 280.0,
        aperture_settle_us: 20_000,
        actuator: ActuatorSpec {
            kind: ActuatorKind::Stepper,
            pos_min_steps: 0,
            pos_max_steps: 1_570,
            hard_min_steps: -16,
            hard_max_steps: 1_586,
            home_pos_steps: 0,
            infinity_pos_steps: 0,
            max_velocity_sps: 2_400,
            scan_velocity_sps: 1_800,
            cold_max_velocity_sps: 1_400,
            cold_derate_below_c: 5.0,
            accel_sps2: 960_000.0,
            ramp_us: 2_500,
            settle_us: 4_000,
            settle_steps: 4,
            wobble_steps: 8,
            backlash_steps: 6.0,
            hysteresis_steps: 0.4,
            drive_power_mw: 300.0,
            hold_power_mw: 0.0,
            ramp_table: [
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 600,
                },
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 1_200,
                },
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 1_800,
                },
                RampStepSpec {
                    steps: 0,
                    velocity_sps: 2_400,
                },
            ],
        },
    };

    /// Panasonic Lumix G Vario `12-32mm f/3.5-5.6 ASPH. MEGA O.I.S.` (`H-FS12032`, Zone 31 tele
    /// endpoint: `32.0 mm`, `64 mm` eq., `f/5.6`, `T6.08`, `0.281 m` MFD, `2,591` focus steps).
    pub const PANASONIC_H_FS12032_TELE: LensSpec = LensSpec {
        focal_length_mm: 32.0,
        min_f_number: 5.6,
        min_focus_distance_mm: 281.0,
        macro_min_focus_distance_mm: 281.0,
        image_plane_um_per_step: 1.5872056345800025,
        actuator: ActuatorSpec {
            pos_max_steps: 2_591,
            hard_max_steps: 2_607,
            ..PANASONIC_H_FS12032.actuator
        },
        ..PANASONIC_H_FS12032
    };
}

/// Fujifilm X100VI (`fuji_x100vi`) — 40.2 MP APS-C BSI X-Trans CMOS 5 HR (`3.04 um`, `XTrans6x6`),
/// fixed `23 mm f/2.0-f/16` II unit-focus lens (100 mm MFD, 4-stop ND, leaf shutter), 5-axis IBIS,
/// 425-zone green-site masked PDAF, X-Processor 5 compute envelope.
pub const FUJI_X100VI: CameraProfile = CameraProfile {
    id: ProfileStr::new("fuji_x100vi"),
    display_name: ProfileStr::new("Fujifilm X100VI"),
    body: BodySpec {
        mount: MountKind::Fixed,
        shutter: ShutterKind::Leaf,
        stabilization: Stabilization::Ibis,
        ibis_max_shift_um: 520.0,
        shutter_lag_us: 35_000,
        capture_open_base_us: 64_000,
        default_snap_distance_mm: 2_000.0,
        has_focus_limiter: true,
        sensor: SensorSpec {
            width_mm: 23.5,
            height_mm: 15.7,
            active_width_px: 7728,
            active_height_px: 5152,
            pixel_pitch_um: 3.04,
            cfa: CfaPattern::XTrans6x6,
            quantum_efficiency: 0.66,
            read_noise_e: 1.05,
            shot_noise_gain: 1.0,
            dark_current_e_per_s: 0.07,
            row_noise_e: 0.2,
            full_well_e: 34_000.0,
            saturation_code_u16: 16_383,
            base_iso: 125.0,
            max_iso: 51_200.0,
            live_view_width_px: 192,
            live_view_height_px: 128,
            live_view_rate_hz: 60.0,
            max_contrast_rate_hz: 240.0,
            min_live_view_rate_hz: 7.5,
            min_exposure_us: 100,
            max_af_exposure_us: 133_333,
            ev_min_ev: -5.0,
            ev_max_ev: 19.0,
        },
        phase_detect: PhaseDetectSpec::MaskedPixel1D(PhaseArraySpec {
            strip_length_px: 128,
            strip_rows: 8,
            max_disparity_px: 24,
            pairs_per_row: 640,
            num_rows: 34,
            grid_cols: 25,
            grid_rows: 17,
            pair_density: 0.0011,
            coverage_x0_norm: 0.06,
            coverage_x1_norm: 0.94,
            coverage_y0_norm: 0.08,
            coverage_y1_norm: 0.92,
            pupil_throughput: 0.5,
            base_length_ratio: 0.4244131815783876,
            ref_phase_slope_f28_um_per_px: 20.0559347781702,
            ref_flux_ev2_e_per_s: 162.0,
            min_ev: -5.0,
            tick_rate_hz: 120.0,
            max_tick_rate_hz: 240.0,
            compute_latency_us: 650,
            adc_pedestal_u16: 4_096,
            adc_scale_u16: 49_152,
            adc_clip_u16: 52_265,
            ring_slots: 8,
            contrast_gate_primary: 5.5,
            contrast_gate_secondary: 7.5,
        }),
        imu: ImuSpec {
            present: true,
            axes: 5,
            sample_rate_hz: 500.0,
            gyro_noise_rad_s: 0.0022,
            pan_veto_rad_s: 0.6,
        },
        compute: FUJI_XPROC5_COMPUTE,
        contrast_scan: ContrastScanSpec::GENERIC,
    },
    lens: LensSpec {
        name: ProfileStr::new("Fujinon 23mm f/2 II"),
        focus_mechanism: FocusMechanism::UnitFocus,
        focal_length_mm: 23.0,
        focal_range_mm: None,
        min_f_number: 2.0,
        zoom_min_f_range: None,
        zoom_mfd_range_mm: None,
        max_f_number: 16.0,
        min_focus_distance_mm: 100.0,
        macro_min_focus_distance_mm: 100.0,
        image_plane_um_per_step: 13.211788211788212,
        focus_shift_um_per_stop: 1.8,
        breathing_pct_at_mfd: 3.2,
        coc_limit_um: 6.1,
        coc_standard_um: STANDARD_APSC_COC_UM,
        built_in_nd_stops: 4.0,
        has_ois: false,
        ois_max_shift_um: 0.0,
        aperture_settle_us: 24_000,
        actuator: ActuatorSpec {
            kind: ActuatorKind::Stepper,
            pos_min_steps: -60,
            pos_max_steps: 520,
            hard_min_steps: -76,
            hard_max_steps: 536,
            home_pos_steps: -36,
            infinity_pos_steps: 0,
            max_velocity_sps: 1800,
            scan_velocity_sps: 1100,
            cold_max_velocity_sps: 1200,
            cold_derate_below_c: 5.0,
            accel_sps2: 276_923.0,
            ramp_us: 6_500,
            settle_us: 7_000,
            settle_steps: 10,
            wobble_steps: 8,
            backlash_steps: 18.0,
            hysteresis_steps: 0.7,
            drive_power_mw: 520.0,
            hold_power_mw: 0.0,
            ramp_table: [
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 450,
                },
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 800,
                },
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 1100,
                },
                RampStepSpec {
                    steps: 0,
                    velocity_sps: 1800,
                },
            ],
        },
    },
};

/// Fujifilm X-T30 III + `XF 23mm f/2 R WR` (`fuji_xt30iii`) — 26.1 MP X-Trans CMOS 4 (no IBIS,
/// interchangeable X-mount) paired with the fast low-lash internal-focus 23 mm f/2 prime.
pub const FUJI_XT30III: CameraProfile = CameraProfile {
    id: ProfileStr::new("fuji_xt30iii"),
    display_name: ProfileStr::new("Fujifilm X-T30 III + XF 23mm f/2 R WR"),
    body: bodies::FUJI_XT30III_BODY,
    lens: lenses::FUJI_XF_23_F2_R_WR,
};

/// Fujifilm X-T30 III + `XC 15-45mm f/3.5-5.6 OIS PZ` (`fuji_xt30iii_xc15_45`) — same X-T30 III
/// unstabilized body paired with the OIS variable-aperture zoom (`Stabilization::LensOis`).
pub const FUJI_XT30III_XC15_45: CameraProfile = CameraProfile {
    id: ProfileStr::new("fuji_xt30iii_xc15_45"),
    display_name: ProfileStr::new("Fujifilm X-T30 III + XC 15-45mm f/3.5-5.6 OIS PZ"),
    body: bodies::FUJI_XT30III_BODY,
    lens: lenses::FUJI_XC_15_45_OIS_PZ,
};

/// Reference 50 mm f/1.4 full-frame Dual-Pixel + VCM (`ref_ff_dualpixel`) — 100%-fill split-pupil
/// Dual-Pixel CMOS AF, 0.5-step-backlash VCM, 5-axis IBIS.
pub const REF_FF_DUALPIXEL: CameraProfile = CameraProfile {
    id: ProfileStr::new("ref_ff_dualpixel"),
    display_name: ProfileStr::new("Reference 50mm f/1.4 FF Dual-Pixel"),
    body: bodies::REF_FF_DUALPIXEL_BODY,
    lens: lenses::REF_FF_50_F14_VCM,
};

/// Reference 23 mm f/2.0 APS-C CDAF-only compact (`ref_compact_cdaf`) — `PhaseDetectSpec::None`
/// (zero phase strips; pure contrast / DfD closed-loop), 1800 sps stepper with 14-step backlash.
pub const REF_COMPACT_CDAF: CameraProfile = CameraProfile {
    id: ProfileStr::new("ref_compact_cdaf"),
    display_name: ProfileStr::new("Reference 23mm f/2.0 Compact CDAF"),
    body: BodySpec {
        mount: MountKind::Fixed,
        shutter: ShutterKind::Leaf,
        stabilization: Stabilization::None,
        ibis_max_shift_um: 0.0,
        shutter_lag_us: 42_000,
        capture_open_base_us: 95_000,
        default_snap_distance_mm: 2_000.0,
        has_focus_limiter: true,
        sensor: SensorSpec {
            width_mm: 23.5,
            height_mm: 15.6,
            active_width_px: 6000,
            active_height_px: 4000,
            pixel_pitch_um: 3.91,
            cfa: CfaPattern::Bayer2x2,
            quantum_efficiency: 0.6,
            read_noise_e: 1.3,
            shot_noise_gain: 1.0,
            dark_current_e_per_s: 0.1,
            row_noise_e: 0.28,
            full_well_e: 48_000.0,
            saturation_code_u16: 16_383,
            base_iso: 100.0,
            max_iso: 51_200.0,
            live_view_width_px: 160,
            live_view_height_px: 120,
            live_view_rate_hz: 60.0,
            max_contrast_rate_hz: 120.0,
            min_live_view_rate_hz: 7.5,
            min_exposure_us: 125,
            max_af_exposure_us: 133_333,
            ev_min_ev: -2.0,
            ev_max_ev: 18.0,
        },
        phase_detect: PhaseDetectSpec::None,
        imu: ImuSpec {
            present: true,
            axes: 3,
            sample_rate_hz: 250.0,
            gyro_noise_rad_s: 0.0035,
            pan_veto_rad_s: 0.55,
        },
        compute: ComputeEnvelope {
            isa: ComputeIsa::Armv7Neon,
            af_cores: 1,
            clock_mhz: 600,
            has_npu_dsp: false,
            peak_int8_gops: 4.8,
            active_latency_budget_us: 16_000,
            fast_phase_budget_us: 3_000,
            ram_cap_bytes: 33_554_432,
            storage_cap_bytes: 33_554_432,
            active_power_mw: 300.0,
            idle_power_mw: 0.0,
        },
        contrast_scan: ContrastScanSpec::GENERIC,
    },
    lens: LensSpec {
        name: ProfileStr::new("Reference 23mm f/2.0"),
        focus_mechanism: FocusMechanism::UnitFocus,
        focal_length_mm: 23.0,
        focal_range_mm: None,
        min_f_number: 2.0,
        zoom_min_f_range: None,
        zoom_mfd_range_mm: None,
        max_f_number: 16.0,
        min_focus_distance_mm: 200.0,
        macro_min_focus_distance_mm: 100.0,
        image_plane_um_per_step: 7.861733571216176,
        focus_shift_um_per_stop: 0.5,
        breathing_pct_at_mfd: 1.5,
        coc_limit_um: 7.8,
        coc_standard_um: STANDARD_APSC_COC_UM,
        built_in_nd_stops: 0.0,
        has_ois: false,
        ois_max_shift_um: 0.0,
        aperture_settle_us: 25_000,
        actuator: ActuatorSpec {
            kind: ActuatorKind::Stepper,
            pos_min_steps: -50,
            pos_max_steps: 380,
            hard_min_steps: -64,
            hard_max_steps: 396,
            home_pos_steps: -30,
            infinity_pos_steps: 0,
            max_velocity_sps: 1800,
            scan_velocity_sps: 1200,
            cold_max_velocity_sps: 1200,
            cold_derate_below_c: 5.0,
            accel_sps2: 360_000.0,
            ramp_us: 5_000,
            settle_us: 6_000,
            settle_steps: 8,
            wobble_steps: 8,
            backlash_steps: 14.0,
            hysteresis_steps: 0.6,
            drive_power_mw: 380.0,
            hold_power_mw: 0.0,
            ramp_table: [
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 500,
                },
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 850,
                },
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 1200,
                },
                RampStepSpec {
                    steps: 0,
                    velocity_sps: 1800,
                },
            ],
        },
    },
};

/// Panasonic Lumix DMC-GM1 + `H-FS12032` (`panasonic_gm1_12_32`) — 12.02 mm wide (`24 mm` eq.,
/// `f/3.54`, `T3.93`, `0.184 m` MFD, `1,570` steps), 16.0 MP `17.3x13.0 mm` (`3.75 um`) MFT Live MOS,
/// 240 Hz contrast-only (`PhaseDetectSpec::None`, 0 DFD), no IBIS, MEGA O.I.S., DMW-BLH7 5.0 Wh /
/// 680 mAh battery.
pub const PANASONIC_GM1_12_32: CameraProfile = CameraProfile {
    id: ProfileStr::new("panasonic_gm1_12_32"),
    display_name: ProfileStr::new("Panasonic Lumix DMC-GM1 + 12-32mm f/3.5-5.6"),
    body: bodies::PANASONIC_GM1_BODY,
    lens: lenses::PANASONIC_H_FS12032,
};

/// Panasonic Lumix DMC-GM5 + `H-FS12032` (`panasonic_gm5_12_32`) — same 12-32 mm / 16 MP 240 Hz
/// MFT stack as [`PANASONIC_GM1_12_32`] with EVF live-view power budget and GM5 body ID.
pub const PANASONIC_GM5_12_32: CameraProfile = CameraProfile {
    id: ProfileStr::new("panasonic_gm5_12_32"),
    display_name: ProfileStr::new("Panasonic Lumix DMC-GM5 + 12-32mm f/3.5-5.6"),
    body: bodies::PANASONIC_GM5_BODY,
    lens: lenses::PANASONIC_H_FS12032,
};

/// Panasonic Lumix DMC-GM1 + `H-FS12032` tele endpoint (`panasonic_gm1_12_32_tele`) — 32.0 mm
/// (`64 mm` eq., `f/5.6`, `T6.08`, `0.281 m` MFD, `2,591` steps Zone 31).
pub const PANASONIC_GM1_12_32_TELE: CameraProfile = CameraProfile {
    id: ProfileStr::new("panasonic_gm1_12_32_tele"),
    display_name: ProfileStr::new("Panasonic Lumix DMC-GM1 + 12-32mm @ 32mm f/5.6"),
    body: bodies::PANASONIC_GM1_BODY,
    lens: lenses::PANASONIC_H_FS12032_TELE,
};

/// Panasonic Lumix DMC-GM5 + `H-FS12032` tele endpoint (`panasonic_gm5_12_32_tele`) — 32.0 mm
/// (`64 mm` eq., `f/5.6`, `T6.08`, `0.281 m` MFD, `2,591` steps Zone 31).
pub const PANASONIC_GM5_12_32_TELE: CameraProfile = CameraProfile {
    id: ProfileStr::new("panasonic_gm5_12_32_tele"),
    display_name: ProfileStr::new("Panasonic Lumix DMC-GM5 + 12-32mm @ 32mm f/5.6"),
    body: bodies::PANASONIC_GM5_BODY,
    lens: lenses::PANASONIC_H_FS12032_TELE,
};

/// The three Ricoh GR family profiles in `[GR III, GR IIIx, GR IV]` order.
pub const RICOH_GR_ALL: [&CameraProfile; 3] = [&RICOH_GR3, &RICOH_GR3X, &RICOH_GR4];

/// All built-in benchmark camera profiles, each backed by `af/profiles/<id>.toml`.
pub const ALL: [&CameraProfile; 8] = [
    &RICOH_GR4,
    &RICOH_GR3,
    &RICOH_GR3X,
    &FUJI_X100VI,
    &FUJI_XT30III,
    &FUJI_XT30III_XC15_45,
    &REF_FF_DUALPIXEL,
    &REF_COMPACT_CDAF,
];

/// Complete registry of all supported built-in `#![no_std]` camera profiles (the 8 benchmark
/// presets in [`ALL`] plus the firmware-verified Panasonic Lumix GM1/GM5 12-32 mm MFT profiles).
pub const ALL_CAMERA_PROFILES: [&CameraProfile; 12] = [
    &RICOH_GR4,
    &RICOH_GR3,
    &RICOH_GR3X,
    &FUJI_X100VI,
    &FUJI_XT30III,
    &FUJI_XT30III_XC15_45,
    &REF_FF_DUALPIXEL,
    &REF_COMPACT_CDAF,
    &PANASONIC_GM1_12_32,
    &PANASONIC_GM5_12_32,
    &PANASONIC_GM1_12_32_TELE,
    &PANASONIC_GM5_12_32_TELE,
];

/// Looks up a built-in [`CameraProfile`] by its canonical `id` across [`ALL_CAMERA_PROFILES`].
pub fn profile_by_id(id: &str) -> Option<&'static CameraProfile> {
    ALL_CAMERA_PROFILES
        .iter()
        .copied()
        .find(|p| p.id.as_str() == id)
}

/// Looks up a built-in [`CameraProfile`] by its canonical `id` (matching `af/profiles/<id>.toml`).
pub fn by_id(id: &str) -> Option<&'static CameraProfile> {
    ALL.iter().copied().find(|p| p.id.as_str() == id)
}

/// Resolves a built-in profile by canonical `id` or case/hyphen-insensitive CLI shorthand alias
/// (`gr4`, `gr3`, `gr3x`, `x100vi`, `xt30iii`, `xt30iii-zoom`, `gm1`, `gm5`, `ff-dp`,
/// `dualpixel`, `cdaf`) in zero-allocation `#![no_std]`.
pub fn by_id_or_alias(name: &str) -> Option<&'static CameraProfile> {
    let trimmed = name.trim();
    if let Some(p) = profile_by_id(trimmed) {
        return Some(p);
    }
    let raw = trimmed.as_bytes();
    if raw.is_empty() || raw.len() > 48 {
        return None;
    }
    let mut norm = [0u8; 48];
    let mut i = 0usize;
    while i < raw.len() {
        let b = raw[i];
        norm[i] = if b == b'-' {
            b'_'
        } else {
            b.to_ascii_lowercase()
        };
        i += 1;
    }
    let key = core::str::from_utf8(&norm[..raw.len()]).ok()?;
    if let Some(p) = profile_by_id(key) {
        return Some(p);
    }
    match key {
        "gr4" | "griv" | "gr_iv" => Some(&RICOH_GR4),
        "gr3" | "griii" | "gr_iii" => Some(&RICOH_GR3),
        "gr3x" | "griiix" | "gr_iiix" => Some(&RICOH_GR3X),
        "x100vi" | "fujifilm_x100vi" => Some(&FUJI_X100VI),
        "xt30iii" | "x_t30_iii" | "fujifilm_xt30iii" | "xt30iii_xf23" | "fuji_xt30iii_xf23" => {
            Some(&FUJI_XT30III)
        }
        "xt30iii_zoom" | "xt30iii_xc15_45" | "fuji_xt30iii_zoom" | "fujifilm_xt30iii_xc15_45" => {
            Some(&FUJI_XT30III_XC15_45)
        }
        "gm1" | "dmc_gm1" | "lumix_gm1" | "panasonic_gm1" => Some(&PANASONIC_GM1_12_32),
        "gm5" | "dmc_gm5" | "lumix_gm5" | "panasonic_gm5" => Some(&PANASONIC_GM5_12_32),
        "gm1_tele" | "panasonic_gm1_tele" | "gm1_12_32_tele" => Some(&PANASONIC_GM1_12_32_TELE),
        "gm5_tele" | "panasonic_gm5_tele" | "gm5_12_32_tele" => Some(&PANASONIC_GM5_12_32_TELE),
        "ff_dualpixel" | "ff_dp" | "dualpixel" => Some(&REF_FF_DUALPIXEL),
        "compact_cdaf" | "cdaf" => Some(&REF_COMPACT_CDAF),
        _ => None,
    }
}

/// Ricoh GR IV (`ricoh_gr4`) profile-specific optical/actuator timing presets, derived from
/// [`RICOH_GR4`] without duplicating lens/sensor/phase specs or leaking any firmware addresses.
pub mod ricoh_gr4 {
    use super::{RICOH_GR4, RICOH_GR4_PHASE_ARRAY};

    pub const POS_MIN_STEPS: i32 = RICOH_GR4.lens.actuator.pos_min_steps;
    pub const POS_MAX_STEPS: i32 = RICOH_GR4.lens.actuator.pos_max_steps;
    pub const USABLE_STROKE_STEPS: u32 = (POS_MAX_STEPS - POS_MIN_STEPS) as u32;
    pub const INFINITY_POS_STEPS: i32 = RICOH_GR4.lens.actuator.infinity_pos_steps;
    pub const UM_PER_STEP: f64 = RICOH_GR4.lens.image_plane_um_per_step;
    pub const MAX_SLEW_SPS: u16 = RICOH_GR4.lens.actuator.max_velocity_sps;
    pub const SCAN_SPS: u16 = RICOH_GR4.lens.actuator.scan_velocity_sps;
    pub const COLD_MAX_SPS: u16 = RICOH_GR4.lens.actuator.cold_max_velocity_sps;
    pub const RAMP_MS: f64 = RICOH_GR4.lens.actuator.ramp_us as f64 * 1e-3;
    pub const SETTLE_MS: f64 = RICOH_GR4.lens.actuator.settle_us as f64 * 1e-3;
    pub const NOMINAL_BACKLASH_STEPS: u16 = 10;
    pub const FINE_SCAN_STEP: i32 = 16;
    pub const COARSE_SCAN_STEP: i32 = 60;
    pub const PHASE_COMPUTE_MS: f64 = RICOH_GR4_PHASE_ARRAY.compute_latency_us as f64 * 1e-3;
    pub const MIN_COMPUTE_MS: f64 = 0.8;
    pub const READ_NOISE_E: f64 = RICOH_GR4.body.sensor.read_noise_e;
    pub const PHASE_FLUX_EV2_E_PER_S: f64 = RICOH_GR4_PHASE_ARRAY.ref_flux_ev2_e_per_s;
    pub const PHASE_ADC_CLIP_U16: u16 = RICOH_GR4_PHASE_ARRAY.adc_clip_u16;
    pub const CAPTURE_OPEN_BASE_MS: f64 = RICOH_GR4.body.capture_open_base_us as f64 * 1e-3;
    pub const SVR_RESET_PENALTY_MS: f64 = 18.0;
    pub const LINK_REINIT_MS: f64 = 3.0;
    pub const STEPPER_6STEP_ACCEL_EXTRA_MS: f64 = 2.767;
    /// Leaf-shutter iris stopdown step count from `f/2.8` in `1/3-EV` stops (`f/2.8..=f/16`).
    pub const APERTURE_STOPDOWN_STEPS: [u8; 17] = [
        0, 0, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72,
    ];
    pub const APERTURE_STEP_SPS: f64 = 20_250_000.0 / ((118u32 << 7) as f64);
    pub const APERTURE_SETTLE_TOTAL_MS: f64 = 20.0;
}

/// Exact, unpinned clean-room verified [`CameraProfile`] presets and extended physical
/// specification sheets covering all 12 built-in cameras in [`ALL_CAMERA_PROFILES`].
///
/// The top-level [`ALL_CAMERA_PROFILES`] constants retain byte-exact compatibility with
/// `af/profiles/*.toml`, `fw` model tables, calibrated `sim/camera` GR IV timelines, and
/// `sim/wasm` assertions until an atomic cross-crate cutover. Callers wanting the full
/// clean-room verified physical constants (including fields outside the compact
/// `CameraProfile` TOML schema: macro pitch/range, minimum drive rate, optical vs. total
/// stroke, discrete start/stop command overhead, aperture-normalized PDAF/CDAF EV,
/// Face vs. Face/Eye capability, and CIPA LCD/LVF shot ratings) should read from this module.
pub mod verified {
    use super::*;
    use serde::Serialize;

    /// Clean-room verified optical, actuator, sensitivity, and capability sheet for one profile.
    #[derive(Debug, Clone, Copy, PartialEq, Serialize)]
    pub struct VerifiedPhysicalSpec {
        pub profile_id: &'static str,
        pub focal_length_mm: f64,
        pub min_f_number_exact: f64,
        pub t_stop_open: Option<f64>,
        pub um_per_step_inf: f64,
        pub um_per_step_mfd_or_macro: f64,
        pub um_per_step_tele_range: Option<[f64; 2]>,
        pub macro_range_mm: Option<[f64; 2]>,
        pub optical_stroke_steps: u32,
        pub total_stroke_steps: u32,
        pub tele_optical_stroke_steps: Option<u32>,
        pub max_velocity_sps: u16,
        pub scan_velocity_sps: u16,
        pub cold_max_velocity_sps: u16,
        pub min_velocity_sps: u16,
        pub self_start_velocity_sps: u16,
        pub max_velocity_mm_s: f64,
        pub tele_max_velocity_mm_s: Option<f64>,
        pub accel_m_s2: f64,
        pub tele_accel_m_s2: Option<f64>,
        pub decel_sps2: f64,
        pub pre_excite_ms: f64,
        pub post_stop_ms: f64,
        pub reversal_settle_ms: f64,
        pub cmd_latency_us: u32,
        pub move_overhead_ms: f64,
        pub backlash_steps: f64,
        pub pdaf_coverage_pct: f64,
        pub pdaf_pair_density: f64,
        pub pdaf_min_ev_open: Option<f64>,
        pub cdaf_min_ev_open: f64,
        pub pdaf_min_ev_tele: Option<f64>,
        pub cdaf_min_ev_tele: Option<f64>,
        pub max_contrast_rate_hz: f64,
        pub has_face_af: bool,
        pub has_eye_af: bool,
        pub has_subject_dnn: bool,
        pub cipa_lcd_shots: Option<u16>,
        pub cipa_lvf_shots: Option<u16>,
        pub lvf_lcd_off_active_power_mw: f64,
        pub lvf_lcd_off_idle_power_mw: f64,
    }

    const fn with_xtrans_pdaf(mut body: BodySpec, min_ev: f64) -> BodySpec {
        body.sensor.ev_min_ev = min_ev;
        body.phase_detect = match body.phase_detect {
            PhaseDetectSpec::MaskedPixel1D(mut arr) => {
                // ~1/12 X-Trans 6x6 PDAF pixel fraction -> 0.0417 L/R pair density.
                arr.pair_density = 0.0417;
                arr.coverage_x0_norm = 0.01;
                arr.coverage_x1_norm = 0.99;
                arr.coverage_y0_norm = 0.01;
                arr.coverage_y1_norm = 0.99;
                arr.min_ev = min_ev;
                PhaseDetectSpec::MaskedPixel1D(arr)
            }
            other => other,
        };
        body
    }

    const fn with_dual_pixel_min_ev(mut body: BodySpec, min_ev: f64) -> BodySpec {
        body.sensor.ev_min_ev = min_ev;
        body.phase_detect = match body.phase_detect {
            PhaseDetectSpec::DualPixel(mut arr) => {
                arr.min_ev = min_ev;
                PhaseDetectSpec::DualPixel(arr)
            }
            other => other,
        };
        body
    }

    /// Verified Ricoh GR IV (`2,500/1,500/60 pps`, `9.09 um/pls` normal / `9.71` macro,
    /// `5`-pls backlash, `62.53%` PDAF, `400 Hz` max CAF scan, `6-15 cm` macro).
    pub const RICOH_GR4: CameraProfile = CameraProfile {
        lens: LensSpec {
            image_plane_um_per_step: 9.09,
            actuator: ActuatorSpec {
                infinity_pos_steps: -80,
                scan_velocity_sps: 2_500,
                backlash_steps: 5.0,
                ramp_table: [
                    RampStepSpec {
                        steps: 1,
                        velocity_sps: 500,
                    },
                    RampStepSpec {
                        steps: 2,
                        velocity_sps: 1_200,
                    },
                    RampStepSpec {
                        steps: 3,
                        velocity_sps: 2_000,
                    },
                    RampStepSpec {
                        steps: 0,
                        velocity_sps: 2_500,
                    },
                ],
                ..super::RICOH_GR4.lens.actuator
            },
            ..super::RICOH_GR4.lens
        },
        ..super::RICOH_GR4
    };

    /// Verified Ricoh GR III (`1,500/1,000/100 pps`, `10.00 um/pls` normal / `9.80` macro,
    /// `5`-pls backlash, `26.35%` PDAF, `200 Hz` max CAF scan, `6-12 cm` macro).
    pub const RICOH_GR3: CameraProfile = CameraProfile {
        body: BodySpec {
            sensor: SensorSpec {
                max_contrast_rate_hz: 200.0,
                ..super::RICOH_GR3.body.sensor
            },
            ..super::RICOH_GR3.body
        },
        lens: LensSpec {
            image_plane_um_per_step: 10.0,
            actuator: ActuatorSpec {
                pos_min_steps: -100,
                pos_max_steps: 359,
                hard_min_steps: -110,
                hard_max_steps: 369,
                home_pos_steps: -58,
                infinity_pos_steps: -55,
                max_velocity_sps: 1_500,
                scan_velocity_sps: 1_500,
                cold_max_velocity_sps: 1_000,
                accel_sps2: 300_000.0,
                ramp_us: 5_000,
                settle_us: 5_000,
                backlash_steps: 5.0,
                ramp_table: [
                    RampStepSpec {
                        steps: 1,
                        velocity_sps: 500,
                    },
                    RampStepSpec {
                        steps: 1,
                        velocity_sps: 800,
                    },
                    RampStepSpec {
                        steps: 1,
                        velocity_sps: 1_000,
                    },
                    RampStepSpec {
                        steps: 0,
                        velocity_sps: 1_500,
                    },
                ],
                ..super::RICOH_GR3.lens.actuator
            },
            ..super::RICOH_GR3.lens
        },
        ..super::RICOH_GR3
    };

    /// Verified Ricoh GR IIIx (`2,000/1,000/60 pps`, `10.00 um/pls` normal / `9.90` macro,
    /// `5`-pls backlash, `26.35%` PDAF, `200 Hz` max CAF scan, `12-24 cm` macro).
    pub const RICOH_GR3X: CameraProfile = CameraProfile {
        body: BodySpec {
            sensor: SensorSpec {
                max_contrast_rate_hz: 200.0,
                ..super::RICOH_GR3X.body.sensor
            },
            ..super::RICOH_GR3X.body
        },
        lens: LensSpec {
            image_plane_um_per_step: 10.0,
            actuator: ActuatorSpec {
                pos_min_steps: -127,
                pos_max_steps: 353,
                hard_min_steps: -142,
                hard_max_steps: 363,
                home_pos_steps: -85,
                infinity_pos_steps: -72,
                max_velocity_sps: 2_000,
                scan_velocity_sps: 2_000,
                cold_max_velocity_sps: 1_000,
                accel_sps2: 400_000.0,
                ramp_us: 5_000,
                settle_us: 5_000,
                backlash_steps: 5.0,
                ramp_table: [
                    RampStepSpec {
                        steps: 1,
                        velocity_sps: 500,
                    },
                    RampStepSpec {
                        steps: 1,
                        velocity_sps: 800,
                    },
                    RampStepSpec {
                        steps: 1,
                        velocity_sps: 1_000,
                    },
                    RampStepSpec {
                        steps: 0,
                        velocity_sps: 2_000,
                    },
                ],
                ..super::RICOH_GR3X.lens.actuator
            },
            ..super::RICOH_GR3X.lens
        },
        ..super::RICOH_GR3X
    };

    /// Verified Fujifilm X100VI (`23.66 mm`, `2.010->1.898 um/step` [mean `1.954`],
    /// `8,400 sps = 16.88 mm/s`, `1.08 m/s^2`, `15.55 ms` overhead, `0.0417` PDAF pair density,
    /// `-5.0 EV` PDAF at `f/2.0`).
    pub const FUJI_X100VI: CameraProfile = CameraProfile {
        body: with_xtrans_pdaf(super::FUJI_X100VI.body, -5.0),
        lens: LensSpec {
            focal_length_mm: 23.66,
            image_plane_um_per_step: 2.01,
            actuator: ActuatorSpec {
                pos_min_steps: -848,
                pos_max_steps: 3_294,
                hard_min_steps: -864,
                hard_max_steps: 3_310,
                home_pos_steps: -202,
                infinity_pos_steps: -202,
                max_velocity_sps: 8_400,
                scan_velocity_sps: 2_600,
                cold_max_velocity_sps: 7_400,
                accel_sps2: 538_397.0,
                ramp_us: 14_887,
                settle_us: 10_000,
                backlash_steps: 4.0,
                ramp_table: [
                    RampStepSpec {
                        steps: 3,
                        velocity_sps: 2_000,
                    },
                    RampStepSpec {
                        steps: 12,
                        velocity_sps: 4_200,
                    },
                    RampStepSpec {
                        steps: 24,
                        velocity_sps: 6_400,
                    },
                    RampStepSpec {
                        steps: 0,
                        velocity_sps: 8_400,
                    },
                ],
                ..super::FUJI_X100VI.lens.actuator
            },
            ..super::FUJI_X100VI.lens
        },
        ..super::FUJI_X100VI
    };

    /// Verified Fujinon `XF 23mm f/2 R WR` (`3.10 um/step`, `14,000 sps = 43.4 mm/s`,
    /// `12.9 m/s^2`, `16.0 ms` move overhead, `220 mm` MFD).
    pub const FUJI_XF_23_F2_R_WR: LensSpec = LensSpec {
        image_plane_um_per_step: 3.10,
        actuator: ActuatorSpec {
            pos_max_steps: 866,
            hard_max_steps: 882,
            max_velocity_sps: 14_000,
            scan_velocity_sps: 4_880,
            cold_max_velocity_sps: 12_000,
            accel_sps2: 4_169_708.0,
            ramp_us: 3_398,
            settle_us: 2_000,
            settle_steps: 2,
            backlash_steps: 2.0,
            ramp_table: [
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 4_000,
                },
                RampStepSpec {
                    steps: 4,
                    velocity_sps: 7_500,
                },
                RampStepSpec {
                    steps: 6,
                    velocity_sps: 11_000,
                },
                RampStepSpec {
                    steps: 0,
                    velocity_sps: 14_000,
                },
            ],
            ..super::lenses::FUJI_XF_23_F2_R_WR.actuator
        },
        ..super::lenses::FUJI_XF_23_F2_R_WR
    };

    /// Verified Fujinon `XC 15-45mm f/3.5-5.6 OIS PZ` (`15.32..43.68 mm` optical,
    /// `2.538->1.515 um/step` wide / `4.103->2.905 um/step` tele, `14,000 sps`,
    /// `35.52-57.44 mm/s`, `10.58-17.11 m/s^2`, `12.41 ms` move overhead).
    pub const FUJI_XC_15_45_OIS_PZ: LensSpec = LensSpec {
        focal_length_mm: 15.32,
        focal_range_mm: Some([15.32, 43.68]),
        image_plane_um_per_step: 2.538,
        actuator: ActuatorSpec {
            pos_max_steps: 1_514,
            hard_max_steps: 1_530,
            max_velocity_sps: 14_000,
            scan_velocity_sps: 14_000,
            cold_max_velocity_sps: 14_000,
            accel_sps2: 4_169_708.0,
            ramp_us: 3_398,
            settle_us: 2_000,
            settle_steps: 2,
            backlash_steps: 2.5,
            ramp_table: [
                RampStepSpec {
                    steps: 2,
                    velocity_sps: 4_000,
                },
                RampStepSpec {
                    steps: 4,
                    velocity_sps: 7_500,
                },
                RampStepSpec {
                    steps: 6,
                    velocity_sps: 11_000,
                },
                RampStepSpec {
                    steps: 0,
                    velocity_sps: 14_000,
                },
            ],
            ..super::lenses::FUJI_XC_15_45_OIS_PZ.actuator
        },
        ..super::lenses::FUJI_XC_15_45_OIS_PZ
    };

    /// Verified Fujifilm X-T30 III + `XF 23mm f/2 R WR` (`-5.0 EV` PDAF at `f/2.0`).
    pub const FUJI_XT30III: CameraProfile = CameraProfile {
        body: with_xtrans_pdaf(super::bodies::FUJI_XT30III_BODY, -5.0),
        lens: FUJI_XF_23_F2_R_WR,
        ..super::FUJI_XT30III
    };

    /// Verified Fujifilm X-T30 III + `XC 15-45mm f/3.5-5.6 OIS PZ` (`-3.39 EV` PDAF at `f/3.5`).
    pub const FUJI_XT30III_XC15_45: CameraProfile = CameraProfile {
        body: with_xtrans_pdaf(super::bodies::FUJI_XT30III_BODY, -3.39),
        lens: FUJI_XC_15_45_OIS_PZ,
        ..super::FUJI_XT30III_XC15_45
    };

    /// Reference 50 mm f/1.4 full-frame Dual-Pixel profile (`-6.5 EV` at `f/1.2`
    /// aperture-normalized to `-6.06 EV` at `f/1.4`).
    pub const REF_FF_DUALPIXEL: CameraProfile = CameraProfile {
        body: with_dual_pixel_min_ev(super::REF_FF_DUALPIXEL.body, -6.06),
        ..super::REF_FF_DUALPIXEL
    };

    /// Reference 23 mm f/2.0 APS-C compact CDAF-only profile (unchanged from published baseline).
    pub const REF_COMPACT_CDAF: CameraProfile = super::REF_COMPACT_CDAF;

    /// DMC-GM5 compute envelope with LCD off during LVF use (no `+60 mW` penalty; published
    /// CIPA rating is `260` LVF vs. `250` LCD shots).
    pub const PANASONIC_GM5_LVF_COMPUTE: ComputeEnvelope = ComputeEnvelope {
        active_power_mw: 360.0,
        idle_power_mw: 0.0,
        ..super::PANASONIC_GM5_COMPUTE
    };

    /// Verified `H-FS12032` Zone 0 wide lens (`12.478 mm`, `f/3.498`, `T3.604`, `200 mm` MFD,
    /// `882` optical / `1,570` total steps `[-472, +1,098]`, `1.261 um/step`,
    /// `28,800` slew / `24,000` scan sps).
    pub const PANASONIC_H_FS12032: LensSpec = LensSpec {
        focal_length_mm: 12.478,
        focal_range_mm: Some([12.478, 30.721]),
        min_f_number: 3.498,
        zoom_min_f_range: Some([3.498, 5.603]),
        zoom_mfd_range_mm: Some([200.0, 300.0]),
        min_focus_distance_mm: 200.0,
        macro_min_focus_distance_mm: 200.0,
        image_plane_um_per_step: 1.261,
        breathing_pct_at_mfd: -1.56,
        actuator: ActuatorSpec {
            pos_min_steps: -472,
            pos_max_steps: 1_098,
            hard_min_steps: -488,
            hard_max_steps: 1_114,
            max_velocity_sps: 28_800,
            scan_velocity_sps: 24_000,
            cold_max_velocity_sps: 14_400,
            accel_sps2: 2_640_000.0,
            ramp_us: 6_250,
            wobble_steps: 11,
            ramp_table: [
                RampStepSpec {
                    steps: 27,
                    velocity_sps: 12_960,
                },
                RampStepSpec {
                    steps: 39,
                    velocity_sps: 18_460,
                },
                RampStepSpec {
                    steps: 51,
                    velocity_sps: 23_960,
                },
                RampStepSpec {
                    steps: 0,
                    velocity_sps: 28_800,
                },
            ],
            ..super::lenses::PANASONIC_H_FS12032.actuator
        },
        ..super::lenses::PANASONIC_H_FS12032
    };

    /// Verified `H-FS12032` Zone 31 tele lens (`30.721 mm`, `f/5.603`, `T5.804`, `300 mm` MFD,
    /// `2,944` optical / `3,797` total steps `[-409, +3,388]`, `1.408 um/step`).
    pub const PANASONIC_H_FS12032_TELE: LensSpec = LensSpec {
        focal_length_mm: 30.721,
        min_f_number: 5.603,
        min_focus_distance_mm: 300.0,
        macro_min_focus_distance_mm: 300.0,
        image_plane_um_per_step: 1.408,
        breathing_pct_at_mfd: -4.26,
        actuator: ActuatorSpec {
            pos_min_steps: -409,
            pos_max_steps: 3_388,
            hard_min_steps: -425,
            hard_max_steps: 3_404,
            wobble_steps: 21,
            ..PANASONIC_H_FS12032.actuator
        },
        ..PANASONIC_H_FS12032
    };

    /// Verified DMC-GM5 body with LCD-off LVF compute power budget.
    pub const PANASONIC_GM5_BODY: BodySpec = BodySpec {
        compute: PANASONIC_GM5_LVF_COMPUTE,
        ..super::bodies::PANASONIC_GM5_BODY
    };

    /// Verified DMC-GM1 + `H-FS12032` wide preset (`12.478 mm`, `f/3.498`, `28,800` sps).
    pub const PANASONIC_GM1_12_32: CameraProfile = CameraProfile {
        lens: PANASONIC_H_FS12032,
        ..super::PANASONIC_GM1_12_32
    };

    /// Verified DMC-GM5 + `H-FS12032` wide preset (`12.478 mm`, `f/3.498`, LCD-off LVF `360/0 mW`).
    pub const PANASONIC_GM5_12_32: CameraProfile = CameraProfile {
        body: PANASONIC_GM5_BODY,
        lens: PANASONIC_H_FS12032,
        ..super::PANASONIC_GM5_12_32
    };

    /// Verified DMC-GM1 + `H-FS12032` tele preset (`30.721 mm`, `f/5.603`, `3,797` total steps).
    pub const PANASONIC_GM1_12_32_TELE: CameraProfile = CameraProfile {
        lens: PANASONIC_H_FS12032_TELE,
        ..super::PANASONIC_GM1_12_32_TELE
    };

    /// Verified DMC-GM5 + `H-FS12032` tele preset (`30.721 mm`, `f/5.603`, LCD-off LVF `360/0 mW`).
    pub const PANASONIC_GM5_12_32_TELE: CameraProfile = CameraProfile {
        body: PANASONIC_GM5_BODY,
        lens: PANASONIC_H_FS12032_TELE,
        ..super::PANASONIC_GM5_12_32_TELE
    };

    /// All 12 built-in profiles with exact unpinned clean-room physical constants,
    /// aligned 1:1 with [`super::ALL_CAMERA_PROFILES`].
    pub const VERIFIED_CAMERA_PROFILES: [&CameraProfile; 12] = [
        &RICOH_GR4,
        &RICOH_GR3,
        &RICOH_GR3X,
        &FUJI_X100VI,
        &FUJI_XT30III,
        &FUJI_XT30III_XC15_45,
        &REF_FF_DUALPIXEL,
        &REF_COMPACT_CDAF,
        &PANASONIC_GM1_12_32,
        &PANASONIC_GM5_12_32,
        &PANASONIC_GM1_12_32_TELE,
        &PANASONIC_GM5_12_32_TELE,
    ];

    /// Extended clean-room physical sheets aligned 1:1 with [`super::ALL_CAMERA_PROFILES`].
    pub const ALL_VERIFIED_SPECS: [VerifiedPhysicalSpec; 12] = [
        VerifiedPhysicalSpec {
            profile_id: "ricoh_gr4",
            focal_length_mm: 18.3,
            min_f_number_exact: 2.8,
            t_stop_open: None,
            um_per_step_inf: 9.09,
            um_per_step_mfd_or_macro: 9.71,
            um_per_step_tele_range: None,
            macro_range_mm: Some([60.0, 150.0]),
            optical_stroke_steps: 480,
            total_stroke_steps: 560,
            tele_optical_stroke_steps: None,
            max_velocity_sps: 2_500,
            scan_velocity_sps: 2_500,
            cold_max_velocity_sps: 1_500,
            min_velocity_sps: 60,
            self_start_velocity_sps: 500,
            max_velocity_mm_s: 22.73,
            tele_max_velocity_mm_s: None,
            accel_m_s2: 4.55,
            tele_accel_m_s2: None,
            decel_sps2: 500_000.0,
            pre_excite_ms: 5.0,
            post_stop_ms: 5.0,
            reversal_settle_ms: 5.0,
            cmd_latency_us: 0,
            move_overhead_ms: 10.0,
            backlash_steps: 5.0,
            pdaf_coverage_pct: 62.53,
            pdaf_pair_density: 0.00053,
            pdaf_min_ev_open: Some(-4.0),
            cdaf_min_ev_open: -4.0,
            pdaf_min_ev_tele: None,
            cdaf_min_ev_tele: None,
            max_contrast_rate_hz: 400.0,
            has_face_af: true,
            has_eye_af: true,
            has_subject_dnn: false,
            cipa_lcd_shots: None,
            cipa_lvf_shots: None,
            lvf_lcd_off_active_power_mw: 380.0,
            lvf_lcd_off_idle_power_mw: 0.0,
        },
        VerifiedPhysicalSpec {
            profile_id: "ricoh_gr3",
            focal_length_mm: 18.3,
            min_f_number_exact: 2.8,
            t_stop_open: None,
            um_per_step_inf: 10.00,
            um_per_step_mfd_or_macro: 9.80,
            um_per_step_tele_range: None,
            macro_range_mm: Some([60.0, 120.0]),
            optical_stroke_steps: 414,
            total_stroke_steps: 459,
            tele_optical_stroke_steps: None,
            max_velocity_sps: 1_500,
            scan_velocity_sps: 1_500,
            cold_max_velocity_sps: 1_000,
            min_velocity_sps: 100,
            self_start_velocity_sps: 500,
            max_velocity_mm_s: 15.00,
            tele_max_velocity_mm_s: None,
            accel_m_s2: 3.00,
            tele_accel_m_s2: None,
            decel_sps2: 300_000.0,
            pre_excite_ms: 5.0,
            post_stop_ms: 5.0,
            reversal_settle_ms: 10.0,
            cmd_latency_us: 0,
            move_overhead_ms: 10.0,
            backlash_steps: 5.0,
            pdaf_coverage_pct: 26.35,
            pdaf_pair_density: 0.00023,
            pdaf_min_ev_open: Some(-1.0),
            cdaf_min_ev_open: -2.0,
            pdaf_min_ev_tele: None,
            cdaf_min_ev_tele: None,
            max_contrast_rate_hz: 200.0,
            has_face_af: true,
            has_eye_af: true,
            has_subject_dnn: false,
            cipa_lcd_shots: None,
            cipa_lvf_shots: None,
            lvf_lcd_off_active_power_mw: 340.0,
            lvf_lcd_off_idle_power_mw: 0.0,
        },
        VerifiedPhysicalSpec {
            profile_id: "ricoh_gr3x",
            focal_length_mm: 26.1,
            min_f_number_exact: 2.8,
            t_stop_open: None,
            um_per_step_inf: 10.00,
            um_per_step_mfd_or_macro: 9.90,
            um_per_step_tele_range: None,
            macro_range_mm: Some([120.0, 240.0]),
            optical_stroke_steps: 425,
            total_stroke_steps: 480,
            tele_optical_stroke_steps: None,
            max_velocity_sps: 2_000,
            scan_velocity_sps: 2_000,
            cold_max_velocity_sps: 1_000,
            min_velocity_sps: 60,
            self_start_velocity_sps: 500,
            max_velocity_mm_s: 20.00,
            tele_max_velocity_mm_s: None,
            accel_m_s2: 4.00,
            tele_accel_m_s2: None,
            decel_sps2: 400_000.0,
            pre_excite_ms: 5.0,
            post_stop_ms: 5.0,
            reversal_settle_ms: 10.0,
            cmd_latency_us: 0,
            move_overhead_ms: 10.0,
            backlash_steps: 5.0,
            pdaf_coverage_pct: 26.35,
            pdaf_pair_density: 0.00023,
            pdaf_min_ev_open: Some(-1.0),
            cdaf_min_ev_open: -2.0,
            pdaf_min_ev_tele: None,
            cdaf_min_ev_tele: None,
            max_contrast_rate_hz: 200.0,
            has_face_af: true,
            has_eye_af: true,
            has_subject_dnn: false,
            cipa_lcd_shots: None,
            cipa_lvf_shots: None,
            lvf_lcd_off_active_power_mw: 340.0,
            lvf_lcd_off_idle_power_mw: 0.0,
        },
        VerifiedPhysicalSpec {
            profile_id: "fuji_x100vi",
            focal_length_mm: 23.66,
            min_f_number_exact: 2.0,
            t_stop_open: None,
            um_per_step_inf: 2.010,
            um_per_step_mfd_or_macro: 1.898,
            um_per_step_tele_range: None,
            macro_range_mm: None,
            optical_stroke_steps: 2_868,
            total_stroke_steps: 4_142,
            tele_optical_stroke_steps: None,
            max_velocity_sps: 8_400,
            scan_velocity_sps: 2_600,
            cold_max_velocity_sps: 7_400,
            min_velocity_sps: 1_400,
            self_start_velocity_sps: 2_000,
            max_velocity_mm_s: 16.88,
            tele_max_velocity_mm_s: None,
            accel_m_s2: 1.08,
            tele_accel_m_s2: None,
            decel_sps2: 538_397.0,
            pre_excite_ms: 5.0,
            post_stop_ms: 10.0,
            reversal_settle_ms: 10.0,
            cmd_latency_us: 300,
            move_overhead_ms: 15.545,
            backlash_steps: 4.0,
            pdaf_coverage_pct: 96.04,
            pdaf_pair_density: 0.0417,
            pdaf_min_ev_open: Some(-5.0),
            cdaf_min_ev_open: -2.0,
            pdaf_min_ev_tele: None,
            cdaf_min_ev_tele: None,
            max_contrast_rate_hz: 240.0,
            has_face_af: true,
            has_eye_af: true,
            has_subject_dnn: true,
            cipa_lcd_shots: None,
            cipa_lvf_shots: None,
            lvf_lcd_off_active_power_mw: 620.0,
            lvf_lcd_off_idle_power_mw: 0.0,
        },
        VerifiedPhysicalSpec {
            profile_id: "fuji_xt30iii",
            focal_length_mm: 23.0,
            min_f_number_exact: 2.0,
            t_stop_open: None,
            um_per_step_inf: 3.10,
            um_per_step_mfd_or_macro: 3.10,
            um_per_step_tele_range: None,
            macro_range_mm: None,
            optical_stroke_steps: 866,
            total_stroke_steps: 906,
            tele_optical_stroke_steps: None,
            max_velocity_sps: 14_000,
            scan_velocity_sps: 4_880,
            cold_max_velocity_sps: 12_000,
            min_velocity_sps: 3_520,
            self_start_velocity_sps: 4_000,
            max_velocity_mm_s: 43.4,
            tele_max_velocity_mm_s: None,
            accel_m_s2: 12.9,
            tele_accel_m_s2: None,
            decel_sps2: 4_169_708.0,
            pre_excite_ms: 5.0,
            post_stop_ms: 2.0,
            reversal_settle_ms: 2.0,
            cmd_latency_us: 5_000,
            move_overhead_ms: 16.005,
            backlash_steps: 2.0,
            pdaf_coverage_pct: 96.04,
            pdaf_pair_density: 0.0417,
            pdaf_min_ev_open: Some(-5.0),
            cdaf_min_ev_open: -2.0,
            pdaf_min_ev_tele: None,
            cdaf_min_ev_tele: None,
            max_contrast_rate_hz: 240.0,
            has_face_af: true,
            has_eye_af: true,
            has_subject_dnn: true,
            cipa_lcd_shots: None,
            cipa_lvf_shots: None,
            lvf_lcd_off_active_power_mw: 620.0,
            lvf_lcd_off_idle_power_mw: 0.0,
        },
        VerifiedPhysicalSpec {
            profile_id: "fuji_xt30iii_xc15_45",
            focal_length_mm: 15.32,
            min_f_number_exact: 3.5,
            t_stop_open: None,
            um_per_step_inf: 2.538,
            um_per_step_mfd_or_macro: 1.515,
            um_per_step_tele_range: Some([4.103, 2.905]),
            macro_range_mm: None,
            optical_stroke_steps: 1_514,
            total_stroke_steps: 1_554,
            tele_optical_stroke_steps: Some(1_759),
            max_velocity_sps: 14_000,
            scan_velocity_sps: 14_000,
            cold_max_velocity_sps: 14_000,
            min_velocity_sps: 3_520,
            self_start_velocity_sps: 4_000,
            max_velocity_mm_s: 35.52,
            tele_max_velocity_mm_s: Some(57.44),
            accel_m_s2: 10.58,
            tele_accel_m_s2: Some(17.11),
            decel_sps2: 4_169_708.0,
            pre_excite_ms: 5.0,
            post_stop_ms: 2.0,
            reversal_settle_ms: 2.0,
            cmd_latency_us: 3_000,
            move_overhead_ms: 12.405,
            backlash_steps: 2.5,
            pdaf_coverage_pct: 96.04,
            pdaf_pair_density: 0.0417,
            pdaf_min_ev_open: Some(-3.39),
            cdaf_min_ev_open: -0.39,
            pdaf_min_ev_tele: Some(-2.03),
            cdaf_min_ev_tele: Some(0.97),
            max_contrast_rate_hz: 240.0,
            has_face_af: true,
            has_eye_af: true,
            has_subject_dnn: true,
            cipa_lcd_shots: None,
            cipa_lvf_shots: None,
            lvf_lcd_off_active_power_mw: 620.0,
            lvf_lcd_off_idle_power_mw: 0.0,
        },
        VerifiedPhysicalSpec {
            profile_id: "ref_ff_dualpixel",
            focal_length_mm: 50.0,
            min_f_number_exact: 1.4,
            t_stop_open: None,
            um_per_step_inf: 7.8125,
            um_per_step_mfd_or_macro: 7.8125,
            um_per_step_tele_range: None,
            macro_range_mm: None,
            optical_stroke_steps: 800,
            total_stroke_steps: 840,
            tele_optical_stroke_steps: None,
            max_velocity_sps: 8_000,
            scan_velocity_sps: 6_000,
            cold_max_velocity_sps: 7_200,
            min_velocity_sps: 200,
            self_start_velocity_sps: 4_000,
            max_velocity_mm_s: 62.5,
            tele_max_velocity_mm_s: None,
            accel_m_s2: 41.7,
            tele_accel_m_s2: None,
            decel_sps2: 5_333_333.0,
            pre_excite_ms: 0.8,
            post_stop_ms: 1.2,
            reversal_settle_ms: 1.2,
            cmd_latency_us: 0,
            move_overhead_ms: 2.0,
            backlash_steps: 0.5,
            pdaf_coverage_pct: 96.04,
            pdaf_pair_density: 1.0,
            pdaf_min_ev_open: Some(-6.06),
            cdaf_min_ev_open: -4.0,
            pdaf_min_ev_tele: None,
            cdaf_min_ev_tele: None,
            max_contrast_rate_hz: 240.0,
            has_face_af: true,
            has_eye_af: true,
            has_subject_dnn: true,
            cipa_lcd_shots: None,
            cipa_lvf_shots: None,
            lvf_lcd_off_active_power_mw: 750.0,
            lvf_lcd_off_idle_power_mw: 0.0,
        },
        VerifiedPhysicalSpec {
            profile_id: "ref_compact_cdaf",
            focal_length_mm: 23.0,
            min_f_number_exact: 2.0,
            t_stop_open: None,
            um_per_step_inf: 7.861733571216176,
            um_per_step_mfd_or_macro: 7.861733571216176,
            um_per_step_tele_range: None,
            macro_range_mm: Some([100.0, 200.0]),
            optical_stroke_steps: 380,
            total_stroke_steps: 430,
            tele_optical_stroke_steps: None,
            max_velocity_sps: 1_800,
            scan_velocity_sps: 1_200,
            cold_max_velocity_sps: 1_200,
            min_velocity_sps: 100,
            self_start_velocity_sps: 500,
            max_velocity_mm_s: 14.15,
            tele_max_velocity_mm_s: None,
            accel_m_s2: 2.83,
            tele_accel_m_s2: None,
            decel_sps2: 360_000.0,
            pre_excite_ms: 0.0,
            post_stop_ms: 6.0,
            reversal_settle_ms: 6.0,
            cmd_latency_us: 0,
            move_overhead_ms: 6.0,
            backlash_steps: 14.0,
            pdaf_coverage_pct: 0.0,
            pdaf_pair_density: 0.0,
            pdaf_min_ev_open: None,
            cdaf_min_ev_open: -2.0,
            pdaf_min_ev_tele: None,
            cdaf_min_ev_tele: None,
            max_contrast_rate_hz: 120.0,
            has_face_af: true,
            has_eye_af: false,
            has_subject_dnn: false,
            cipa_lcd_shots: None,
            cipa_lvf_shots: None,
            lvf_lcd_off_active_power_mw: 300.0,
            lvf_lcd_off_idle_power_mw: 0.0,
        },
        VerifiedPhysicalSpec {
            profile_id: "panasonic_gm1_12_32",
            focal_length_mm: 12.478,
            min_f_number_exact: 3.498,
            t_stop_open: Some(3.604),
            um_per_step_inf: 1.261,
            um_per_step_mfd_or_macro: 1.261,
            um_per_step_tele_range: None,
            macro_range_mm: None,
            optical_stroke_steps: 882,
            total_stroke_steps: 1_570,
            tele_optical_stroke_steps: None,
            max_velocity_sps: 28_800,
            scan_velocity_sps: 24_000,
            cold_max_velocity_sps: 14_400,
            min_velocity_sps: 960,
            self_start_velocity_sps: 12_960,
            max_velocity_mm_s: 34.0,
            tele_max_velocity_mm_s: None,
            accel_m_s2: 3.33,
            tele_accel_m_s2: None,
            decel_sps2: 5_760_000.0,
            pre_excite_ms: 0.0,
            post_stop_ms: 4.0,
            reversal_settle_ms: 4.0,
            cmd_latency_us: 0,
            move_overhead_ms: 4.0,
            backlash_steps: 6.0,
            pdaf_coverage_pct: 0.0,
            pdaf_pair_density: 0.0,
            pdaf_min_ev_open: None,
            cdaf_min_ev_open: -4.0,
            pdaf_min_ev_tele: None,
            cdaf_min_ev_tele: None,
            max_contrast_rate_hz: 240.0,
            has_face_af: true,
            has_eye_af: false,
            has_subject_dnn: false,
            cipa_lcd_shots: None,
            cipa_lvf_shots: None,
            lvf_lcd_off_active_power_mw: 360.0,
            lvf_lcd_off_idle_power_mw: 0.0,
        },
        VerifiedPhysicalSpec {
            profile_id: "panasonic_gm5_12_32",
            focal_length_mm: 12.478,
            min_f_number_exact: 3.498,
            t_stop_open: Some(3.604),
            um_per_step_inf: 1.261,
            um_per_step_mfd_or_macro: 1.261,
            um_per_step_tele_range: None,
            macro_range_mm: None,
            optical_stroke_steps: 882,
            total_stroke_steps: 1_570,
            tele_optical_stroke_steps: None,
            max_velocity_sps: 28_800,
            scan_velocity_sps: 24_000,
            cold_max_velocity_sps: 14_400,
            min_velocity_sps: 960,
            self_start_velocity_sps: 12_960,
            max_velocity_mm_s: 34.0,
            tele_max_velocity_mm_s: None,
            accel_m_s2: 3.33,
            tele_accel_m_s2: None,
            decel_sps2: 5_760_000.0,
            pre_excite_ms: 0.0,
            post_stop_ms: 4.0,
            reversal_settle_ms: 4.0,
            cmd_latency_us: 0,
            move_overhead_ms: 4.0,
            backlash_steps: 6.0,
            pdaf_coverage_pct: 0.0,
            pdaf_pair_density: 0.0,
            pdaf_min_ev_open: None,
            cdaf_min_ev_open: -4.0,
            pdaf_min_ev_tele: None,
            cdaf_min_ev_tele: None,
            max_contrast_rate_hz: 240.0,
            has_face_af: true,
            has_eye_af: true,
            has_subject_dnn: false,
            cipa_lcd_shots: Some(250),
            cipa_lvf_shots: Some(260),
            lvf_lcd_off_active_power_mw: 360.0,
            lvf_lcd_off_idle_power_mw: 0.0,
        },
        VerifiedPhysicalSpec {
            profile_id: "panasonic_gm1_12_32_tele",
            focal_length_mm: 30.721,
            min_f_number_exact: 5.603,
            t_stop_open: Some(5.804),
            um_per_step_inf: 1.408,
            um_per_step_mfd_or_macro: 1.408,
            um_per_step_tele_range: None,
            macro_range_mm: None,
            optical_stroke_steps: 2_944,
            total_stroke_steps: 3_797,
            tele_optical_stroke_steps: None,
            max_velocity_sps: 28_800,
            scan_velocity_sps: 24_000,
            cold_max_velocity_sps: 14_400,
            min_velocity_sps: 960,
            self_start_velocity_sps: 12_960,
            max_velocity_mm_s: 39.0,
            tele_max_velocity_mm_s: None,
            accel_m_s2: 3.72,
            tele_accel_m_s2: None,
            decel_sps2: 5_760_000.0,
            pre_excite_ms: 0.0,
            post_stop_ms: 4.0,
            reversal_settle_ms: 4.0,
            cmd_latency_us: 0,
            move_overhead_ms: 4.0,
            backlash_steps: 6.0,
            pdaf_coverage_pct: 0.0,
            pdaf_pair_density: 0.0,
            pdaf_min_ev_open: None,
            cdaf_min_ev_open: -4.0,
            pdaf_min_ev_tele: None,
            cdaf_min_ev_tele: None,
            max_contrast_rate_hz: 240.0,
            has_face_af: true,
            has_eye_af: false,
            has_subject_dnn: false,
            cipa_lcd_shots: None,
            cipa_lvf_shots: None,
            lvf_lcd_off_active_power_mw: 360.0,
            lvf_lcd_off_idle_power_mw: 0.0,
        },
        VerifiedPhysicalSpec {
            profile_id: "panasonic_gm5_12_32_tele",
            focal_length_mm: 30.721,
            min_f_number_exact: 5.603,
            t_stop_open: Some(5.804),
            um_per_step_inf: 1.408,
            um_per_step_mfd_or_macro: 1.408,
            um_per_step_tele_range: None,
            macro_range_mm: None,
            optical_stroke_steps: 2_944,
            total_stroke_steps: 3_797,
            tele_optical_stroke_steps: None,
            max_velocity_sps: 28_800,
            scan_velocity_sps: 24_000,
            cold_max_velocity_sps: 14_400,
            min_velocity_sps: 960,
            self_start_velocity_sps: 12_960,
            max_velocity_mm_s: 39.0,
            tele_max_velocity_mm_s: None,
            accel_m_s2: 3.72,
            tele_accel_m_s2: None,
            decel_sps2: 5_760_000.0,
            pre_excite_ms: 0.0,
            post_stop_ms: 4.0,
            reversal_settle_ms: 4.0,
            cmd_latency_us: 0,
            move_overhead_ms: 4.0,
            backlash_steps: 6.0,
            pdaf_coverage_pct: 0.0,
            pdaf_pair_density: 0.0,
            pdaf_min_ev_open: None,
            cdaf_min_ev_open: -4.0,
            pdaf_min_ev_tele: None,
            cdaf_min_ev_tele: None,
            max_contrast_rate_hz: 240.0,
            has_face_af: true,
            has_eye_af: true,
            has_subject_dnn: false,
            cipa_lcd_shots: Some(250),
            cipa_lvf_shots: Some(260),
            lvf_lcd_off_active_power_mw: 360.0,
            lvf_lcd_off_idle_power_mw: 0.0,
        },
    ];

    /// Looks up an exact unpinned [`CameraProfile`] by canonical `id`.
    pub fn verified_profile_by_id(id: &str) -> Option<&'static CameraProfile> {
        VERIFIED_CAMERA_PROFILES
            .iter()
            .copied()
            .find(|p| p.id.as_str() == id)
    }

    /// Looks up the extended [`VerifiedPhysicalSpec`] by canonical `id`.
    pub fn physical_spec_by_id(id: &str) -> Option<&'static VerifiedPhysicalSpec> {
        ALL_VERIFIED_SPECS.iter().find(|s| s.profile_id == id)
    }
}
