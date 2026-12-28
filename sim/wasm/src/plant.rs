//! Camera hardware customization, stateless identical-stimulus photon-noise RNG, physical lens
//! actuator with hysteresis/backlash, causal 16×16 forward-optics sensor, and CIPA battery model.

use crate::scene::{SceneFrame, SurfaceLayer};
use crate::sensor_shift::{SensorShiftCapability, SensorShiftStage};
use gr_af_core::{
    profiles, CameraProfile, CdafDetail, CdafSample, ContrastCellObs, MaskWeights, MotorDir,
    MultiPeakPhaseObs, PdafZoneSample, PhaseArraySpec, PhaseCellObs, PhaseDetectSpec,
    PhasePeakCandidate, Stabilization,
};

const MWH_TO_MJ: f64 = 3_600.0;
const CIPA_INTER_SHOT_S: f64 = 30.0;
/// Fine ROI sampling grid side (`16×16 = 256` cells).
pub const ROI_GRID_SIDE: usize = 16;
pub const ROI_GRID_CELLS: usize = ROI_GRID_SIDE * ROI_GRID_SIDE;

/// Ordered Autofocus Lab camera profiles backed by the firmware-verified / primary-spec physical
/// constants in [`gr_af_core::profiles::verified`]: indices `0..=7` preserve the canonical
/// `gr_af_core::profiles::ALL` ordering, and indices `8..=10` append the 240 Hz contrast-only
/// Panasonic Lumix GM1 (wide + tele) and GM5 Micro Four Thirds presets.
pub const LAB_CAMERA_PROFILES: [&CameraProfile; 11] = [
    &profiles::verified::RICOH_GR4,
    &profiles::verified::RICOH_GR3,
    &profiles::verified::RICOH_GR3X,
    &profiles::verified::FUJI_X100VI,
    &profiles::verified::FUJI_XT30III,
    &profiles::verified::FUJI_XT30III_XC15_45,
    &profiles::verified::REF_FF_DUALPIXEL,
    &profiles::verified::REF_COMPACT_CDAF,
    &profiles::verified::PANASONIC_GM1_12_32,
    &profiles::verified::PANASONIC_GM1_12_32_TELE,
    &profiles::verified::PANASONIC_GM5_12_32,
];

/// Resolves an Autofocus Lab verified camera profile by index via
/// [`profiles::verified::verified_profile_by_id`] (clamped safely to [`LAB_CAMERA_PROFILES`]).
#[inline]
pub fn lab_camera_profile(camera_idx: usize) -> &'static CameraProfile {
    let fallback = LAB_CAMERA_PROFILES[camera_idx.min(LAB_CAMERA_PROFILES.len() - 1)];
    profiles::verified::verified_profile_by_id(fallback.id.as_str()).unwrap_or(fallback)
}

/// Resolves the extended [`profiles::verified::VerifiedPhysicalSpec`] for a camera profile.
#[inline]
pub fn lab_physical_spec(
    profile: &CameraProfile,
) -> Option<&'static profiles::verified::VerifiedPhysicalSpec> {
    profiles::verified::physical_spec_by_id(profile.id.as_str())
}

/// Canonical `28 mm`-equivalent rectilinear pinhole reference (18.3 mm on 23.5×15.6 mm APS-C).
pub const REF_PINHOLE_FOCAL_MM: f64 = 18.3;
pub const REF_PINHOLE_SENSOR_W_MM: f64 = 23.5;
pub const REF_PINHOLE_SENSOR_H_MM: f64 = 15.6;
/// Reference horizontal tangent ratio `sensor_w_mm / focal_mm = 2 * tan(HFoV_ref / 2)`.
pub const REF_PINHOLE_FOV_X: f64 = REF_PINHOLE_SENSOR_W_MM / REF_PINHOLE_FOCAL_MM;
/// Bounds for custom focal-length and sensor-width overrides in Autofocus Lab.
pub const CUSTOM_FOCAL_RANGE_MM: [f64; 2] = [10.0, 135.0];
pub const CUSTOM_SENSOR_W_RANGE_MM: [f64; 2] = [8.0, 44.0];
/// Minimum and maximum finite pinhole magnification factor relative to `28 mm eq.`
/// (covers the full `[10..=135 mm] × [8..=44 mm]` custom domain `0.292×..=21.670×` unclamped;
/// mirrored identically in `web/af-lab/lab.js`).
pub const PINHOLE_FOV_SCALE_RANGE: [f64; 2] = [0.25, 24.0];

/// Exact rectilinear horizontal field of view in degrees: `2 * atan(sensor_w_mm / (2 * focal_mm))`.
#[inline]
pub fn horizontal_fov_deg_from(sensor_w_mm: f64, focal_mm: f64) -> f64 {
    let sw = sensor_w_mm.max(1.0);
    let f = focal_mm.max(1.0);
    2.0 * (sw / (2.0 * f)).atan().to_degrees()
}

/// Exact rectilinear horizontal field of view in degrees for a [`CameraProfile`].
#[inline]
pub fn horizontal_fov_deg(profile: &CameraProfile) -> f64 {
    horizontal_fov_deg_from(profile.body.sensor.width_mm, profile.lens.focal_length_mm)
}

/// Exact `35 mm`-equivalent (43.267 mm diagonal) focal length in `mm` for a [`CameraProfile`].
#[inline]
pub fn equiv35_focal_mm(profile: &CameraProfile) -> f64 {
    let diag = profile
        .body
        .sensor
        .width_mm
        .hypot(profile.body.sensor.height_mm)
        .max(4.0);
    profile.lens.focal_length_mm * (43.266_615 / diag)
}

/// Exact rectilinear pinhole magnification relative to the `28 mm`-equivalent reference:
/// `tan_half_ref / tan_half_cam = (focal_mm / sensor_w_mm) / (18.3 / 23.5)`.
#[inline]
pub fn pinhole_fov_scale_from_fov_x(fov_x_sw_over_f: f64) -> f64 {
    if !fov_x_sw_over_f.is_finite() || fov_x_sw_over_f <= 0.0 {
        return 1.0;
    }
    (REF_PINHOLE_FOV_X / fov_x_sw_over_f)
        .clamp(PINHOLE_FOV_SCALE_RANGE[0], PINHOLE_FOV_SCALE_RANGE[1])
}

/// Exact rectilinear pinhole magnification relative to `28 mm eq.` for a [`CameraProfile`].
#[inline]
pub fn pinhole_fov_scale(profile: &CameraProfile) -> f64 {
    let f = profile.lens.focal_length_mm.max(1.0);
    let sw = profile.body.sensor.width_mm.max(1.0);
    pinhole_fov_scale_from_fov_x(sw / f)
}

/// Expandable hardware overrides applied cleanly atop any of the built-in [`CameraProfile`]s.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HardwareOverrides {
    /// Custom shooting aperture f-number (`None` = camera's wide-open `lens.min_f_number`).
    pub aperture_f: Option<f64>,
    /// Custom lens focal length in `mm` (`10.0..=135.0`; `None` = camera's mounted lens focal length).
    pub focal_length_mm: Option<f64>,
    /// Custom sensor active width in `mm` (`8.0..=44.0`; `None` = camera's native sensor width).
    pub sensor_width_mm: Option<f64>,
    /// Custom on-sensor phase-detect frame area percentage `0.0..=98.0` (`None` = native sensor).
    pub phase_area_pct: Option<f64>,
    /// Lens focus-motor speed multiplier `0.25..=2.50` (`1.0` = native lens actuator).
    pub motor_speed_scale: f64,
    /// Sensor-shift hardware mount availability (`AutoFromBody` by default).
    pub sensor_shift_capability: SensorShiftCapability,
}

impl Default for HardwareOverrides {
    fn default() -> Self {
        Self {
            aperture_f: None,
            focal_length_mm: None,
            sensor_width_mm: None,
            phase_area_pct: None,
            motor_speed_scale: 1.0,
            sensor_shift_capability: SensorShiftCapability::AutoFromBody,
        }
    }
}

/// Applies validated user hardware overrides to one of [`LAB_CAMERA_PROFILES`] (`0..11`).
pub fn resolve_camera_profile(camera_idx: usize, ov: &HardwareOverrides) -> (CameraProfile, f64) {
    let base = *lab_camera_profile(camera_idx);
    let mut profile = base;

    // 0a. Custom sensor active width (`8..=44 mm`), scaling height/pitch/CoC proportionally so
    //     sensor aspect ratio and Nyquist/standard circle-of-confusion remain physically coherent.
    if let Some(raw_sw) = ov.sensor_width_mm {
        if raw_sw.is_finite() && raw_sw > 0.0 {
            let sw = raw_sw.clamp(CUSTOM_SENSOR_W_RANGE_MM[0], CUSTOM_SENSOR_W_RANGE_MM[1]);
            if (sw - base.body.sensor.width_mm).abs() > 1e-3 {
                let ratio = sw / base.body.sensor.width_mm.max(4.0);
                profile.body.sensor.width_mm = sw;
                profile.body.sensor.height_mm = (base.body.sensor.height_mm * ratio).max(4.0);
                profile.body.sensor.pixel_pitch_um =
                    (base.body.sensor.pixel_pitch_um * ratio).max(0.8);
                profile.lens.coc_limit_um = (base.lens.coc_limit_um * ratio).max(1.5);
                profile.lens.coc_standard_um =
                    (base.lens.coc_standard_um * ratio).max(profile.lens.coc_limit_um);
            }
        }
    }

    // 0b. Custom lens focal length (`10..=135 mm`), using native zoom interpolation when inside a
    //     mounted zoom's range and thin-lens extension/step-pitch scaling otherwise.
    if let Some(raw_f) = ov.focal_length_mm {
        if raw_f.is_finite() && raw_f > 0.0 {
            let f = raw_f.clamp(CUSTOM_FOCAL_RANGE_MM[0], CUSTOM_FOCAL_RANGE_MM[1]);
            if (f - base.lens.focal_length_mm).abs() > 1e-3 {
                let zoomed = profile
                    .lens
                    .focal_range_mm
                    .filter(|&[w, t]| f >= w && f <= t)
                    .and_then(|_| profile.lens.at_focal_length_mm(f).ok());
                if let Some(zl) = zoomed {
                    profile.lens = zl;
                } else {
                    profile.lens.focal_length_mm = f;
                    profile.lens.focal_range_mm = None;
                    profile.lens.zoom_min_f_range = None;
                    profile.lens.zoom_mfd_range_mm = None;
                    profile.lens.min_focus_distance_mm =
                        profile.lens.min_focus_distance_mm.max(f * 5.0);
                    profile.lens.macro_min_focus_distance_mm = profile
                        .lens
                        .macro_min_focus_distance_mm
                        .max(f * 3.5)
                        .min(profile.lens.min_focus_distance_mm);
                    let focus_steps =
                        f64::from(profile.lens.actuator.focus_stroke_from_inf_steps().max(1));
                    profile.lens.image_plane_um_per_step =
                        (profile.lens.normal_stroke_um() / focus_steps).max(0.05);
                }
            }
        }
    }

    // 1. Lens motor speed scale (preserving actuator invariant `cold <= max`, `scan <= max`).
    let speed = if ov.motor_speed_scale.is_finite() {
        ov.motor_speed_scale.clamp(0.25, 2.50)
    } else {
        1.0
    };
    if (speed - 1.0).abs() > 1e-4 {
        let scale_sps =
            |v: u16| -> u16 { ((f64::from(v) * speed).round()).clamp(120.0, 65_000.0) as u16 };
        let max_v = scale_sps(base.lens.actuator.max_velocity_sps);
        profile.lens.actuator.max_velocity_sps = max_v;
        profile.lens.actuator.scan_velocity_sps =
            scale_sps(base.lens.actuator.scan_velocity_sps).min(max_v);
        profile.lens.actuator.cold_max_velocity_sps =
            scale_sps(base.lens.actuator.cold_max_velocity_sps).min(max_v);
        for (dst, src) in profile
            .lens
            .actuator
            .ramp_table
            .iter_mut()
            .zip(base.lens.actuator.ramp_table.iter())
        {
            dst.velocity_sps = scale_sps(src.velocity_sps).min(max_v);
        }
    }

    // 2. Phase-detect coverage area override (`0%` -> pure contrast-only; `> 0%` -> centered rect).
    if let Some(raw_pct) = ov.phase_area_pct {
        if raw_pct.is_finite() {
            let pct = raw_pct.clamp(0.0, 98.0);
            if pct < 0.5 {
                profile.body.phase_detect = PhaseDetectSpec::None;
            } else {
                let frac = (pct / 100.0).clamp(0.01, 0.98);
                let half = (0.5 * frac.sqrt()).clamp(0.05, 0.495);
                let mut arr = match base.body.phase_detect.array() {
                    Some(a) => *a,
                    None => profiles::RICOH_GR4_PHASE_ARRAY,
                };
                arr.coverage_x0_norm = (0.5 - half).clamp(0.005, 0.49);
                arr.coverage_x1_norm = (0.5 + half).clamp(0.51, 0.995);
                arr.coverage_y0_norm = (0.5 - half).clamp(0.005, 0.49);
                arr.coverage_y1_norm = (0.5 + half).clamp(0.51, 0.995);
                profile.body.phase_detect = match base.body.phase_detect {
                    PhaseDetectSpec::DualPixel(_) => PhaseDetectSpec::DualPixel(arr),
                    PhaseDetectSpec::QuadPd(_) => PhaseDetectSpec::QuadPd(arr),
                    PhaseDetectSpec::MaskedPixel1D(_) | PhaseDetectSpec::None => {
                        PhaseDetectSpec::MaskedPixel1D(arr)
                    }
                };
            }
        }
    }

    // 3. Aperture override, clamped strictly to the mounted lens's authentic physical range
    //    `[min_f_number, max_f_number]` (e.g. GR IV f/2.8–f/16, X100VI f/2–f/16, 15-45 f/3.5–f/22,
    //    Full-Frame 50 mm f/1.4–f/16).
    let min_f = profile.lens.min_f_number.max(0.7);
    let max_f = profile.lens.max_f_number.max(min_f);
    let aperture_f = match ov.aperture_f {
        Some(f) if f.is_finite() && f > 0.0 => f.clamp(min_f, max_f),
        _ => min_f,
    };

    // Boundary invariant: fall back to unmodified base if any custom combination fails validate().
    if profile.validate().is_err() {
        return (base, base.lens.min_f_number);
    }
    (profile, aperture_f)
}

/// Returns whether a built-in body natively ships in-body X-Y sensor-shift stabilization.
pub const fn body_has_native_ibis(profile: &CameraProfile) -> bool {
    matches!(
        profile.body.stabilization,
        Stabilization::Ibis | Stabilization::CoordinatedIbisOis
    ) && profile.body.ibis_max_shift_um > 0.0
}

/// Returns whether a built-in body exposes a verified electronic viewfinder rating or idle budget
/// (e.g. Panasonic GM5's LCD-off LVF, whose verified `idle_power_mw` is `0.0` with `260` LVF shots).
pub fn body_has_evf(profile: &CameraProfile) -> bool {
    lab_physical_spec(profile)
        .and_then(|s| s.cipa_lvf_shots)
        .is_some()
        || profile.body.compute.idle_power_mw > 0.0
}

/// Returns the active phase-detect coverage rectangle `[x0, y0, x1, y1]` (`[0; 4]` if none).
pub fn pdaf_rect_norm(profile: &CameraProfile) -> Option<[f64; 4]> {
    let a: &PhaseArraySpec = profile.body.phase_detect.array()?;
    Some([
        a.coverage_x0_norm,
        a.coverage_y0_norm,
        a.coverage_x1_norm,
        a.coverage_y1_norm,
    ])
}

/// Thin-lens inverse mapping from image-plane extension `z_um` to subject distance `m`.
pub fn extension_um_to_distance_m(profile: &CameraProfile, aperture_f: f64, z_um: f64) -> f64 {
    let shift = profile.lens.focus_shift_um(aperture_f);
    let z_corr = (z_um - shift).max(0.25);
    let f_mm = profile.lens.focal_length_mm.max(4.0);
    // z_um = 1000 * f^2 / (s_mm - f) => s_mm = f + 1000 * f^2 / z_um
    let s_mm = f_mm + (1_000.0 * f_mm * f_mm) / z_corr;
    (s_mm * 1e-3).clamp(0.06, 999.0)
}

/// Forward optical extension `z_um` for a subject at `distance_m` including aperture focus shift.
pub fn distance_m_to_extension_um(
    profile: &CameraProfile,
    aperture_f: f64,
    distance_m: f64,
) -> f64 {
    let d = distance_m.clamp(0.06, 1_000.0);
    let shift = profile.lens.focus_shift_um(aperture_f);
    (profile.lens.extension_um(d) + shift).clamp(0.0, profile.lens.macro_stroke_um().max(500.0))
}

/// Exact thin-lens Depth-of-Field band (`near_m..far_m`) and hyperfocal distance (`m`) at
/// `(profile, aperture_f, focus_distance_m)` using the camera format's standard circle of confusion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DofBand {
    pub near_m: f64,
    /// Far depth-of-field limit in meters (`>= 999.0` denotes optical infinity `∞`).
    pub far_m: f64,
    /// Hyperfocal distance in meters (`H = f + f^2 / (N * c)`).
    pub hyperfocal_m: f64,
    /// Standard format circle of confusion diameter (`µm`, `19 µm` APS-C, `30 µm` full-frame).
    pub coc_std_um: f64,
    /// Critical pixel-level circle of confusion diameter (`µm`).
    pub coc_crit_um: f64,
}

pub fn compute_dof_band(
    profile: &CameraProfile,
    aperture_f: f64,
    focus_distance_m: f64,
) -> DofBand {
    let coc_std = profile.lens.coc_standard_um.max(10.0);
    let coc_crit = profile.lens.coc_limit_um.max(5.0);
    let f_m = (profile.lens.focal_length_mm.max(4.0)) * 1e-3;
    let h_m = profile
        .lens
        .hyperfocal_m(aperture_f, coc_std)
        .clamp(0.15, 500.0);
    let s_m = focus_distance_m.clamp(0.08, 999.0);
    let h_sub = (h_m - f_m).max(0.05);
    let s_sub = (s_m - f_m).max(0.01);
    let near_m = ((h_sub * s_m) / (h_sub + s_sub)).clamp(0.05, s_m);
    let far_m = if s_m >= h_m {
        999.0
    } else {
        ((h_sub * s_m) / (h_sub - s_sub).max(1e-4)).clamp(s_m, 999.0)
    };
    DofBand {
        near_m,
        far_m,
        hyperfocal_m: h_m,
        coc_std_um: coc_std,
        coc_crit_um: coc_crit,
    }
}

/// Converts a sensor-plane blur circle diameter (`µm`) to full-sensor pixels and 640-px viewfinder
/// blur radius (`px`, directly honoring physical sensor width `mm` across APS-C vs Full-Frame!).
pub fn coc_um_to_sensor_and_vf_px(
    profile: &CameraProfile,
    coc_um: f64,
    vf_width_px: f64,
) -> (f64, f64) {
    let pitch = profile.body.sensor.pixel_pitch_um.max(1.0);
    let sensor_px = coc_um.max(0.0) / pitch;
    let sensor_w_um = (profile.body.sensor.width_mm.max(4.0)) * 1_000.0;
    // Viewfinder circle diameter in display pixels (`coc_um / sensor_w_um * vf_width_px`).
    let vf_diam_px = (coc_um.max(0.0) / sensor_w_um) * vf_width_px.max(160.0);
    (sensor_px, vf_diam_px)
}

/// Canonical standard circle-of-confusion diameter (`µm`) shared across DoF band, sharpness %,
/// lock/miss grading, focus peaking, and 100-shot batch scoring (single source of truth).
#[inline]
pub fn standard_coc_um(profile: &CameraProfile) -> f64 {
    profile.lens.coc_standard_um.max(6.0)
}

/// Canonical false-lock circle-of-confusion threshold (`1.40 × standard_coc_um`), strictly derived
/// from the camera format's `coc_standard_um` so no frame can ever claim green Sharp lock while far
/// outside the displayed DoF band or showing low sharpness %.
#[inline]
pub fn false_lock_coc_um(profile: &CameraProfile) -> f64 {
    standard_coc_um(profile) * 1.40
}

/// Converts a circle-of-confusion diameter (`µm`) to normalized perceptual sharpness `[0, 1]`
/// anchored to `standard_coc_um(profile)` (`100%` on-plane, `>= 86%` pin-sharp `<= 0.5× CoC`,
/// `>= 61%` across the entire `[near_m, far_m]` DoF & focus-peaking band, `< 44%` on a miss).
pub fn coc_to_sharpness(profile: &CameraProfile, coc_um: f64) -> f64 {
    let std_coc = standard_coc_um(profile);
    let ratio = coc_um.max(0.0) / std_coc;
    (1.0 / (1.0 + 0.65 * ratio * ratio)).clamp(0.0, 1.0)
}

// =============================================================================
// Stateless identical-stimulus SplitMix64 / Box-Muller RNG
// =============================================================================

#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
pub fn uniform01(seed: u64, frame_idx: u64, slot: u64) -> f64 {
    let k = seed
        ^ frame_idx.wrapping_mul(0xD134_2543_DE82_EF95)
        ^ slot.wrapping_mul(0xA24B_AED4_963E_E407);
    let bits = splitmix64(k) >> 11;
    ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
}

/// Deterministic zero-mean, unit-variance Gaussian draw keyed strictly by `(seed, frame_idx, slot)`.
#[inline]
pub fn unit_normal(seed: u64, frame_idx: u64, slot: u64) -> f64 {
    let u1 = uniform01(seed, frame_idx, slot.wrapping_mul(2)).clamp(1e-12, 1.0 - 1e-12);
    let u2 = uniform01(seed, frame_idx, slot.wrapping_mul(2).wrapping_add(1));
    let r = (-2.0 * u1.ln()).sqrt();
    r * (core::f64::consts::TAU * u2).cos()
}

// =============================================================================
// Battery pack & CIPA DC-002 shots-per-charge accounting (all built-in bodies)
// =============================================================================

/// Battery pack & CIPA baseline parameters matching the whole-system benchmark table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatteryModel {
    pub pack_name: &'static str,
    pub capacity_mwh: f64,
    pub cipa_baseline_shots: f64,
    /// Optional published electronic-viewfinder (LCD-off) CIPA shot rating (e.g. GM5 `260`).
    pub cipa_evf_shots: Option<f64>,
    pub cipa_base_mj_per_shot: f64,
}

impl BatteryModel {
    pub fn for_profile(profile: &CameraProfile) -> Self {
        let (pack_name, capacity_mwh, default_lcd_shots) = match profile.id.as_str() {
            "ricoh_gr4" => ("Ricoh DB-120 (6.9 Wh)", 6_930.0, 250.0),
            "ricoh_gr3" | "ricoh_gr3x" => ("Ricoh DB-110 (4.9 Wh)", 4_860.0, 200.0),
            "fuji_x100vi" => ("Fujifilm NP-W126S (8.7 Wh)", 8_700.0, 310.0),
            "fuji_xt30iii" | "fuji_xt30iii_xc15_45" => {
                ("Fujifilm NP-W126S (8.7 Wh)", 8_700.0, 425.0)
            }
            "ref_ff_dualpixel" => ("Full-Frame 16.0 Wh", 16_000.0, 500.0),
            "ref_compact_cdaf" => ("Compact 5.0 Wh", 5_000.0, 220.0),
            "panasonic_gm1_12_32" | "panasonic_gm1_12_32_tele" => {
                ("Panasonic DMW-BLH7 (5.0 Wh)", 5_000.0, 230.0)
            }
            "panasonic_gm5_12_32" | "panasonic_gm5_12_32_tele" => {
                ("Panasonic DMW-BLH7 (5.0 Wh)", 5_000.0, 250.0)
            }
            _ => ("Standard 6.0 Wh", 6_000.0, 250.0),
        };
        let spec = lab_physical_spec(profile);
        let cipa_baseline_shots = spec
            .and_then(|s| s.cipa_lcd_shots)
            .map_or(default_lcd_shots, f64::from);
        let cipa_evf_shots = spec.and_then(|s| s.cipa_lvf_shots).map(f64::from);
        let cap_mj = capacity_mwh * MWH_TO_MJ;
        Self {
            pack_name,
            capacity_mwh,
            cipa_baseline_shots,
            cipa_evf_shots,
            cipa_base_mj_per_shot: cap_mj / cipa_baseline_shots,
        }
    }

    pub fn capacity_mj(&self) -> f64 {
        self.capacity_mwh * MWH_TO_MJ
    }

    /// Estimated shots per full battery charge given extra AF + tracking + sensor-shift + idle mJ/shot.
    pub fn estimate_shots_per_charge(&self, added_af_mj_per_shot: f64) -> f64 {
        let extra = if added_af_mj_per_shot.is_finite() {
            added_af_mj_per_shot.max(0.0)
        } else {
            0.0
        };
        (self.capacity_mj() / (self.cipa_base_mj_per_shot + extra))
            .clamp(1.0, self.cipa_baseline_shots)
    }

    /// Computes added 30 s CIPA inter-shot standby/preview energy (`mJ`) for the 4 battery modes:
    /// - `0`: Sleep until press + post-macro home (`~0.0 mW` carry + rare post-macro home move)
    /// - `1`: Wake on camera raise (`~0.25 mW` IMU wake + single bounded raise pre-focus)
    /// - `2`: Gentle pan-gated live track (`~12 Hz` when steady, sleeps on pan/walk, `<= 2.5%` duty)
    /// - `3`: Always awake (ungated full-rate preview compute + motor + sensor-shift hold drain)
    pub fn inter_shot_idle_mj(
        &self,
        profile: &CameraProfile,
        battery_mode: u8,
        tracking_enabled: bool,
        vernier_active: bool,
        post_macro_home_mj: f64,
    ) -> f64 {
        let clock_scale =
            (800.0 / f64::from(profile.compute().clock_mhz.max(200))).clamp(0.35, 2.2);
        let cpu_mw = profile.compute().active_power_mw.max(80.0);
        let evf_idle_mw = profile.compute().idle_power_mw.max(0.0);
        match battery_mode {
            0 => post_macro_home_mj.max(0.0),
            1 => {
                // 0.2 mW IMU gesture monitor over 30 s + one 18 ms pre-focus wake on raise.
                let imu_mj = 0.2 * CIPA_INTER_SHOT_S;
                let one_wake_mj = cpu_mw * 0.018 * clock_scale + 9.5;
                imu_mj + one_wake_mj + post_macro_home_mj.max(0.0)
            }
            2 => {
                // Pan-gated ~12 Hz tracking active only during ~3.5 s steady framing of the 30 s cycle.
                let duty = if tracking_enabled {
                    0.022 * clock_scale
                } else {
                    0.010
                };
                let steady_s = 3.6;
                let cpu_idle_mj = cpu_mw * duty.min(0.08) * steady_s;
                let evf_mj = evf_idle_mw * steady_s;
                let motor_mj = 26.0;
                let coil_mj = if vernier_active { 42.0 * steady_s } else { 0.0 };
                cpu_idle_mj + evf_mj + motor_mj + coil_mj + 0.2 * CIPA_INTER_SHOT_S
            }
            _ => {
                // Naive Always-On: runs tracking + AF + actuator hold across the entire 30 s interval.
                let cpu_frac = if tracking_enabled { 0.34 } else { 0.22 };
                let cpu_mj = cpu_mw * cpu_frac * CIPA_INTER_SHOT_S;
                let evf_mj = evf_idle_mw * CIPA_INTER_SHOT_S;
                let motor_mj = 85.0 * CIPA_INTER_SHOT_S;
                let coil_mj = if vernier_active {
                    115.0 * CIPA_INTER_SHOT_S
                } else {
                    0.0
                };
                cpu_mj + evf_mj + motor_mj + coil_mj
            }
        }
    }
}

// =============================================================================
// Physical main-lens actuator plant (backlash, finite slew, stroke/slew safety)
// =============================================================================

/// Physical lens actuator state for one camera instance (hidden true optical plane + open-loop pulse).
///
/// Uses the exact same `(inf_pulse, um_per_step)` hardware coordinate frame as
/// `gr_af_core`'s `KpActuatorPose::from_profile` (e.g. `RICOH_GR4`: `inf_pulse = -130`,
/// `image_plane_um_per_step = 7.32 µm/step`), so `ContinuousAfServo`, `FullPressSnapResolver`,
/// `WakeRestGate`, and `CooperativeOpticalFuser` map pulses <-> `z_um` with zero bias across
/// all 8+ camera profiles and every distance `0.06 m..∞`.
#[derive(Debug, Clone)]
pub struct LensPlant {
    pub inf_pulse: i32,
    pub um_per_step: f64,
    pub pos_min: i32,
    pub pos_max: i32,
    pub max_sps: u16,
    /// Open-loop commanded motor pulse (visible to controller).
    pub commanded_pulse: i32,
    /// Pending slew target (when a large jump spans multiple 60 Hz ticks).
    pending_via: Option<i32>,
    pending_target: i32,
    pending_sps: u16,
    /// Fractional-step remainder carried across continuous same-direction, same-speed sub-ticks
    /// so `floor(sps * dt)` never truncates scan velocity (e.g. `800 pps` at `2.38 ms` = `1.905`).
    step_frac: f64,
    /// True physical optical-plane pulse after gear backlash deadband (plant-internal only).
    true_optical_pulse: f64,
    /// True mechanical backlash width in pulses (nominal + deterministic per-body tolerance).
    actual_backlash_steps: f64,
    pub motor_dir: MotorDir,
    last_nonzero_sign: i32,
    pub reversals: u32,
    pub total_travel_steps: u32,
    pub max_visited_pulse: i32,
    pub min_visited_pulse: i32,
    pub motor_energy_mj: f64,
    pub motor_active_ms: f64,
    /// Exact drive duration (`ms`) consumed inside the most recent [`Self::advance`] call.
    pub last_step_drive_ms: f64,
    pub elapsed_ms: f64,
    pub safety_violations: u32,
    pub slew_violations: u32,
}

impl LensPlant {
    /// Resolves `(inf_pulse, um_per_step)` identically to `gr_af_core::KpActuatorPose::from_profile`.
    pub fn pose_params(profile: &CameraProfile) -> (i32, f64) {
        let act = profile.actuator();
        let pos_min = act.pos_min_steps.min(act.pos_max_steps);
        let pos_max = act.pos_max_steps.max(pos_min + 1);
        let inf_pulse = act.infinity_pos_steps.clamp(pos_min, pos_max - 1);
        let raw_ups = if profile.lens.image_plane_um_per_step.is_finite()
            && profile.lens.image_plane_um_per_step > 0.0
        {
            profile.lens.image_plane_um_per_step
        } else {
            profile.nominal_um_per_step()
        };
        let um_per_step = if raw_ups.is_finite() && raw_ups > 0.0 {
            raw_ups.max(0.05)
        } else {
            1.0
        };
        (inf_pulse, um_per_step)
    }

    pub fn new(profile: &CameraProfile, start_z_um: f64, body_seed: u64) -> Self {
        let act = profile.actuator();
        let (inf_pulse, um_per_step) = Self::pose_params(profile);
        let nominal_lash = f64::from(act.nominal_backlash_steps_i32().max(0));
        // Deterministic per-body backlash drift (~±22% on geared steppers, 0 on direct-drive VCM/linear).
        let drift = if act.requires_anti_backlash() && nominal_lash > 0.5 {
            let u = uniform01(body_seed, 0, 777) * 2.0 - 1.0;
            (u * (nominal_lash * 0.24).min(3.2)).clamp(-3.5, 3.5)
        } else {
            0.0
        };
        let actual_lash = (nominal_lash + drift).max(0.0);
        let pos_min = act.pos_min_steps.min(act.pos_max_steps);
        let pos_max = act.pos_max_steps.max(pos_min + 1);
        let z0 = if start_z_um.is_finite() {
            start_z_um.max(0.0)
        } else {
            0.0
        };
        let start_p = (inf_pulse + (z0 / um_per_step).round() as i32).clamp(inf_pulse, pos_max);
        Self {
            inf_pulse,
            um_per_step,
            pos_min,
            pos_max,
            max_sps: act.max_velocity_sps.max(100),
            commanded_pulse: start_p,
            pending_via: None,
            pending_target: start_p,
            pending_sps: act.max_velocity_sps.max(100),
            step_frac: 0.0,
            true_optical_pulse: f64::from(start_p),
            actual_backlash_steps: actual_lash,
            motor_dir: MotorDir::Near,
            last_nonzero_sign: 0,
            reversals: 0,
            total_travel_steps: 0,
            max_visited_pulse: start_p,
            min_visited_pulse: start_p,
            motor_energy_mj: 0.0,
            motor_active_ms: 0.0,
            last_step_drive_ms: 0.0,
            elapsed_ms: 0.0,
            safety_violations: 0,
            slew_violations: 0,
        }
    }

    /// Converts an image-plane extension `z_um >= 0` into a physical optical pulse in
    /// `[inf_pulse, pos_max]` (exact inverse of [`Self::pulse_to_z_um`]).
    #[inline]
    pub fn z_um_to_pulse(&self, z_um: f64) -> i32 {
        let z = if z_um.is_finite() { z_um.max(0.0) } else { 0.0 };
        let steps = (z / self.um_per_step).round().clamp(0.0, 1_000_000.0) as i32;
        self.inf_pulse
            .saturating_add(steps)
            .clamp(self.inf_pulse, self.pos_max)
    }

    /// Converts a physical optical pulse into signed image-plane extension `z_um` (exact match to
    /// `KpActuatorPose`: `(pulse - inf_pulse) * image_plane_um_per_step`).
    #[inline]
    pub fn pulse_to_z_um(&self, optical_pulse: f64) -> f64 {
        // Signed past infinity (`optical_pulse < inf_pulse`), matching `KpActuatorPose::opt_z_um`,
        // so past-infinity defocus and phase/contrast gradients never flatten at `0.0`.
        (optical_pulse - f64::from(self.inf_pulse)) * self.um_per_step
    }

    /// Returns whether this camera uses a non-zero `infinity_pos_steps` or distinct single-rate
    /// `nominal_um_per_step` (true for `RICOH_GR4`: `inf = -130, ups = 7.32, nom = 10.248`).
    #[inline]
    pub fn needs_single_rate_adapter(&self, profile: &CameraProfile) -> bool {
        let nom = profile.nominal_um_per_step().max(0.05);
        self.inf_pulse != 0 || (self.um_per_step - nom).abs() > 1e-4
    }

    /// Projects the current commanded pulse into generic single-rate `AfController` coordinates
    /// (`[0, pos_max_steps]` at `profile.nominal_um_per_step()`, preserving backlash flank).
    pub fn to_single_rate_pulse(&self, profile: &CameraProfile) -> i32 {
        if !self.needs_single_rate_adapter(profile) {
            return self.commanded_pulse;
        }
        let nom = profile.nominal_um_per_step().max(0.05);
        let lash = profile.actuator().nominal_backlash_steps_i32().max(0);
        let opt_z = self.estimated_open_loop_z_um(profile);
        let sr_opt = ((opt_z / nom).round() as i32).clamp(0, self.pos_max);
        match self.motor_dir {
            MotorDir::Near => sr_opt,
            MotorDir::Far => (sr_opt - lash).clamp(self.pos_min, self.pos_max),
        }
    }

    /// Maps a target pulse produced by a generic single-rate `AfController` (`BaselineAfController`
    /// or `BayesAfController`) back into physical `KpActuatorPose` actuator coordinates.
    pub fn from_single_rate_target(&self, profile: &CameraProfile, sr_target: i32) -> i32 {
        if !self.needs_single_rate_adapter(profile) {
            return sr_target.clamp(self.pos_min, self.pos_max);
        }
        let nom = profile.nominal_um_per_step().max(0.05);
        let lash = profile.actuator().nominal_backlash_steps_i32().max(0);
        let sr_cur = self.to_single_rate_pulse(profile);
        if sr_target == sr_cur {
            return self.commanded_pulse;
        }
        if sr_target > sr_cur {
            // Moving Near: controller lands seated at optical `sr_target * nom`.
            self.z_um_to_pulse(f64::from(sr_target.max(0)) * nom)
        } else {
            // Moving Far (1-leg): controller intends optical `(sr_target + lash) * nom`.
            let opt_z = f64::from((sr_target + lash).max(0)) * nom;
            (self.z_um_to_pulse(opt_z) - lash).clamp(self.pos_min, self.pos_max)
        }
    }

    /// Maps a 2-leg `(via_pulse, target_pulse)` from a generic single-rate `AfController` into
    /// physical `KpActuatorPose` coordinates (preserving full anti-backlash pullback seating).
    pub fn from_single_rate_via(
        &self,
        profile: &CameraProfile,
        sr_via: i32,
        sr_target: i32,
    ) -> (i32, i32) {
        if !self.needs_single_rate_adapter(profile) {
            return (
                sr_via.clamp(self.pos_min, self.pos_max),
                sr_target.clamp(self.pos_min, self.pos_max),
            );
        }
        let nom = profile.nominal_um_per_step().max(0.05);
        let lash = profile.actuator().nominal_backlash_steps_i32().max(0);
        let phys_target = self.z_um_to_pulse(f64::from(sr_target.max(0)) * nom);
        let pullback_um = f64::from((sr_target - sr_via).max(0)) * nom;
        let pullback_steps = ((pullback_um / self.um_per_step).round() as i32).max(lash + 4);
        let phys_via = (phys_target - pullback_steps).clamp(self.pos_min, phys_target);
        (phys_via, phys_target)
    }

    /// True physical lens image-plane extension (`µm`, excluding sensor shift).
    pub fn true_lens_z_um(&self) -> f64 {
        self.pulse_to_z_um(self.true_optical_pulse)
    }

    /// Controller-estimated open-loop lens extension (`µm`, strictly causal).
    pub fn estimated_open_loop_z_um(&self, profile: &CameraProfile) -> f64 {
        let lash = profile.actuator().nominal_backlash_steps_i32().max(0);
        let opt_p = match self.motor_dir {
            MotorDir::Near => self.commanded_pulse,
            MotorDir::Far => self.commanded_pulse + lash,
        };
        self.pulse_to_z_um(f64::from(opt_p))
    }

    pub const fn is_slewing(&self) -> bool {
        self.pending_via.is_some() || self.commanded_pulse != self.pending_target
    }

    /// Issues a validated 1- or 2-leg motor target command (clamped strictly to actuator limits).
    pub fn command_move(
        &mut self,
        profile: &CameraProfile,
        via: Option<i32>,
        target: i32,
        req_sps: u16,
    ) {
        let act = profile.actuator();
        let clamped_target = target.clamp(self.pos_min, self.pos_max);
        if clamped_target != target {
            // Controllers already clamp; guard catches any out-of-range bug immediately.
            self.safety_violations += 1;
        }
        let clamped_via = via.map(|v| {
            let cv = v.clamp(self.pos_min, self.pos_max);
            if cv != v {
                self.safety_violations += 1;
            }
            cv
        });
        let sps = act.clamp_velocity_sps(req_sps.max(1)).min(self.max_sps);
        if req_sps > self.max_sps {
            self.slew_violations += 1;
        }
        let next_via = clamped_via.filter(|&v| v != self.commanded_pulse);
        let first_goal = next_via.unwrap_or(clamped_target);
        let first_diff = first_goal - self.commanded_pulse;
        let same_dir = first_diff != 0
            && (if first_diff > 0 {
                MotorDir::Near
            } else {
                MotorDir::Far
            }) == self.motor_dir;
        if sps != self.pending_sps || !same_dir {
            self.step_frac = 0.0;
        }
        self.pending_via = next_via;
        self.pending_target = clamped_target;
        self.pending_sps = sps;
    }

    /// Advances physical actuator kinematics by `dt_ms` along any pending 1- or 2-leg move.
    pub fn advance(&mut self, profile: &CameraProfile, dt_ms: f64) {
        let dt = dt_ms.clamp(0.5, 250.0);
        self.elapsed_ms += dt;
        if !self.is_slewing() {
            self.step_frac = 0.0;
            self.last_step_drive_ms = 0.0;
            return;
        }
        let act = profile.actuator();
        let sps = self.pending_sps.clamp(1, self.max_sps);
        let raw_budget = f64::from(sps) * (dt * 1e-3) + self.step_frac;
        let (mut budget_steps, next_frac) = if raw_budget >= 1.0 {
            let whole = raw_budget.floor() as i32;
            (whole, (raw_budget - f64::from(whole)).clamp(0.0, 1.0))
        } else {
            (1, 0.0)
        };
        let init_budget = budget_steps;
        let mut moved_steps = 0i32;

        // Leg 1: optional anti-backlash pullback (`via_pulse`).
        if let Some(via) = self.pending_via {
            let used = self.execute_sub_leg(act, via, sps, budget_steps);
            moved_steps += used;
            budget_steps -= used;
            if self.commanded_pulse == via {
                self.pending_via = None;
            }
        }
        // Leg 2: primary target pulse.
        if self.pending_via.is_none()
            && budget_steps > 0
            && self.commanded_pulse != self.pending_target
        {
            moved_steps += self.execute_sub_leg(act, self.pending_target, sps, budget_steps);
        }
        self.step_frac = if moved_steps == init_budget {
            next_frac
        } else {
            0.0
        };
        self.last_step_drive_ms = if moved_steps > 0 {
            ((f64::from(moved_steps) / f64::from(sps)) * 1_000.0).clamp(0.1, dt)
        } else {
            0.0
        };
    }

    fn execute_sub_leg(
        &mut self,
        act: &gr_af_core::ActuatorSpec,
        goal: i32,
        sps: u16,
        budget: i32,
    ) -> i32 {
        let diff = goal - self.commanded_pulse;
        if diff == 0 || budget <= 0 {
            return 0;
        }
        let step = diff.clamp(-budget, budget);
        let new_cmd = (self.commanded_pulse + step).clamp(self.pos_min, self.pos_max);
        let actual_step = new_cmd - self.commanded_pulse;
        if actual_step == 0 {
            return 0;
        }
        let sign = actual_step.signum();
        // Count significant direction reversals (> 3 steps filters tiny thermal quantization).
        if actual_step.abs() >= 3 {
            if self.last_nonzero_sign != 0 && sign != self.last_nonzero_sign {
                self.reversals += 1;
            }
            self.last_nonzero_sign = sign;
        }
        self.motor_dir = if sign > 0 {
            MotorDir::Near
        } else {
            MotorDir::Far
        };
        self.commanded_pulse = new_cmd;
        // Exact two-flank play/hysteresis law:
        // optical_pulse stays inside [cmd, cmd + actual_backlash_steps]; pushing Near drags the
        // lower stop up (`opt = max(opt, cmd)`), pulling Far drags the upper stop down
        // (`opt = min(opt, cmd + lash)`). Canonical 2-leg Near seating cancels `actual_backlash`!
        let cmd_f = f64::from(new_cmd);
        if sign > 0 {
            self.true_optical_pulse = self.true_optical_pulse.max(cmd_f);
        } else {
            self.true_optical_pulse = self
                .true_optical_pulse
                .min(cmd_f + self.actual_backlash_steps);
        }
        self.max_visited_pulse = self.max_visited_pulse.max(new_cmd);
        self.min_visited_pulse = self.min_visited_pulse.min(new_cmd);
        let abs_u = actual_step.unsigned_abs();
        self.total_travel_steps = self.total_travel_steps.saturating_add(abs_u);
        self.motor_energy_mj += act.drive_energy_mj(abs_u, sps);
        self.motor_active_ms += act.drive_time_ms(abs_u, sps).min(250.0);
        actual_step.abs()
    }

    /// True while the stepper/VCM is still slewing toward a pending via or target pulse.
    pub fn is_in_transit(&self) -> bool {
        self.pending_via.is_some() || self.pending_target != self.commanded_pulse
    }

    /// Cancels any residual in-flight target once single-shot lock is latched so the motor
    /// holds dead-still at its locked pulse.
    pub fn freeze_at_current(&mut self) {
        self.pending_via = None;
        self.pending_target = self.commanded_pulse;
    }

    /// True if focus visibly hunted back and forth (`>= 3` reversals and `> 22%` stroke excursion,
    /// excluding clean small 2-leg anti-backlash seating).
    pub fn visible_hunt(&self) -> bool {
        let stroke = (self.pos_max - self.pos_min).max(1) as f64;
        let span = (self.max_visited_pulse - self.min_visited_pulse).max(0) as f64;
        let travel = f64::from(self.total_travel_steps);
        (self.reversals >= 3 && travel > 0.36 * stroke)
            || (self.reversals >= 2 && span > 0.55 * stroke && travel > span * 1.48)
    }
}

// =============================================================================
// Causal 16×16 ROI forward-optics observation generator
// =============================================================================

/// Complete strictly-causal optical observation bundle for one frame over `roi_norm`.
pub struct RoiOpticalObs {
    pub phase_cells: [PhaseCellObs; ROI_GRID_CELLS],
    pub contrast_cells: [ContrastCellObs; ROI_GRID_CELLS],
    pub multi_peak: Option<MultiPeakPhaseObs>,
    pub pdaf_zones: Vec<PdafZoneSample>,
    pub cdaf: CdafSample,
    /// Unmasked physical mid-band contrast focus value (`sigma_mid = sqrt(sigma_hi * sigma_lo)`)
    /// drawn from an independent RNG slot (`1_300 + idx`) for 3-band stock contrast AF.
    pub fv_mid: f64,
    pub roi_pdaf_fraction: f64,
    pub exposure_us: u32,
    pub iso: u32,
    pub mean_luma: f64,
    pub snr_db: f64,
    pub readout_fps: f64,
}

/// Parameters for one causal ROI sensor observation (zero controller internals leaked into plant).
pub struct ObserveParams<'a> {
    pub profile: &'a CameraProfile,
    pub aperture_f: f64,
    pub scene: &'a SceneFrame,
    pub effective_z_um: f64,
    pub roi: [f64; 4],
    pub shift: &'a SensorShiftStage,
    pub coadd_frames: u8,
    pub seed: u64,
    pub frame_idx: u64,
}

/// Generates a strictly causal noisy optical observation at `effective_z_um = z_lens + z_sensor`.
pub fn observe_roi(p: &ObserveParams<'_>) -> RoiOpticalObs {
    let profile = p.profile;
    let scene = p.scene;
    let coadd = f64::from(p.coadd_frames.clamp(1, 8));
    let ev_eff = scene.ev - 2.0 * (p.aperture_f / 2.8).max(0.35).log2();

    // Standard 1/3-stop camera exposure & sensitivity schedule across EV -4..+15.
    let exp_ms =
        (16.6 * 2.0_f64.powf(((4.0 - scene.ev) * 0.45).clamp(-3.0, 3.0))).clamp(1.0, 133.0);
    let exposure_us = (exp_ms * 1_000.0).round() as u32;
    let max_iso = profile.body.sensor.max_iso.clamp(6_400.0, 51_200.0);
    let raw_iso = (100.0 * 2.0_f64.powf((9.0 - ev_eff).clamp(0.0, 9.0))).clamp(100.0, max_iso);
    const STD_ISOS: [u32; 28] = [
        100, 125, 160, 200, 250, 320, 400, 500, 640, 800, 1_000, 1_250, 1_600, 2_000, 2_500, 3_200,
        4_000, 5_000, 6_400, 8_000, 10_000, 12_800, 16_000, 20_000, 25_600, 32_000, 40_000, 51_200,
    ];
    let iso = STD_ISOS
        .iter()
        .copied()
        .filter(|&v| f64::from(v) <= max_iso * 1.02)
        .min_by(|&a, &b| {
            (f64::from(a) - raw_iso)
                .abs()
                .total_cmp(&(f64::from(b) - raw_iso).abs())
        })
        .unwrap_or(100);

    // Rotational camera-shake smear in pixels, attenuated when LateralIbis is active.
    let omega = scene.gyro_rad_s[0].hypot(scene.gyro_rad_s[1]);
    let raw_smear_px = omega * (exp_ms * 1e-3) * profile.px_per_rad() * 0.12;
    let ibis_factor = p.shift.gyro_smear_factor(scene.gyro_rad_s, exp_ms);
    let smear_px = raw_smear_px * ibis_factor;
    let smear_atten = 1.0 / (1.0 + 0.42 * smear_px * smear_px);

    // Textbook Poisson shot + Gaussian read-noise SNR: `S / sqrt(S + K * sigma_read^2)`.
    let qe = profile.body.sensor.quantum_efficiency.clamp(0.25, 0.95);
    let rn = profile.body.sensor.read_noise_e.clamp(0.6, 8.0);
    let pitch_area = (profile.body.sensor.pixel_pitch_um / 3.76)
        .powi(2)
        .clamp(0.4, 3.5);
    let sig_e =
        28.0 * qe * pitch_area * 2.0_f64.powf((ev_eff - 1.5).clamp(-6.5, 9.0)) * (exp_ms / 16.6);
    let tot_e = sig_e * coadd;
    let var_e = (tot_e + coadd * (rn * rn * 6.5 + 1.5)).max(1.0);
    let cell_snr_base = (tot_e / var_e.sqrt()).clamp(0.05, 160.0);

    let ortho_gain = p.shift.lateral_orthogonal_gain(omega);
    let has_cross_pd = profile.body.phase_detect.has_vertical_disparity();
    let is_dense_pd = profile.body.phase_detect.is_dense_split_pupil();
    let pd_arr = profile.body.phase_detect.array();
    let dense_boost = if is_dense_pd { 1.45 } else { 1.0 };

    let crit_half = profile.lens.critical_half_dof_um(p.aperture_f).max(6.0);
    let dof_scale = (crit_half / 14.0).clamp(0.45, 3.2);
    let sigma_hi = 38.0 * (p.aperture_f / 2.8).clamp(0.45, 4.0);
    let sigma_lo = 215.0 * dof_scale;
    let sigma_mid = (sigma_hi * sigma_lo).sqrt();
    let noise_floor = (0.76 + 5.2 / cell_snr_base.max(0.25)) / coadd.sqrt();

    let rx0 = p.roi[0].clamp(0.0, 0.96);
    let ry0 = p.roi[1].clamp(0.0, 0.96);
    let rw = (p.roi[2] - rx0).clamp(0.04, 1.0 - rx0);
    let rh = (p.roi[3] - ry0).clamp(0.04, 1.0 - ry0);

    let mut phase_cells = [PhaseCellObs::INVALID; ROI_GRID_CELLS];
    let mut contrast_cells = [ContrastCellObs::isotropic(0.0, 0.0, 0.0, 0.0); ROI_GRID_CELLS];
    let mut pdaf_in_count = 0usize;
    let mut luma_sum = 0.0;

    // Accumulate strictly physical wave-correlation modes (zero dependence on semantic layer!).
    let mut primary_def_sum = 0.0;
    let mut primary_w = 0.0;
    let mut alias_def_sum = 0.0;
    let mut alias_w = 0.0;
    let mut max_abs_def = 0.0_f64;

    // Also build 3×3 subwindow aggregates for stock/Bayes AfObservation.
    let mut sub_fv = [0.0_f64; 9];
    let mut sub_fv_lo = [0.0_f64; 9];
    let mut sub_clip = [0.0_f64; 9];
    let mut sub_cnt = [0.0_f64; 9];
    let mut sub_h = 0.0;
    let mut sub_v = 0.0;
    let mut sub_lo_h = 0.0;
    let mut sub_lo_v = 0.0;
    let mut sub_lo_sum = 0.0;
    let mut sub_mid_sum = 0.0;
    let mut clip_sum = 0.0;
    let mut z_pd_def = [0.0_f64; 9];
    let mut z_pd_w = [0.0_f64; 9];
    let mut z_pd_sig = [0.0_f64; 9];
    let mut z_pd_hv = [0.0_f64; 9];
    let mut z_pd_pkr = [0.0_f64; 9];
    let mut z_pd_clip = [0.0_f64; 9];
    let mut z_pd_contrast = [0.0_f64; 9];
    let mut z_pd_in = [false; 9];

    for r in 0..ROI_GRID_SIDE {
        let ny = ry0 + ((r as f64 + 0.5) / ROI_GRID_SIDE as f64) * rh;
        let zr = (r * 3) / ROI_GRID_SIDE;
        for c in 0..ROI_GRID_SIDE {
            let nx = rx0 + ((c as f64 + 0.5) / ROI_GRID_SIDE as f64) * rw;
            let zc = (c * 3) / ROI_GRID_SIDE;
            let zi = zr * 3 + zc;
            let idx = r * ROI_GRID_SIDE + c;
            let sp = scene.sample_point(nx, ny);
            let z_true = distance_m_to_extension_um(profile, p.aperture_f, sp.distance_m);
            let true_def = z_true - p.effective_z_um;
            luma_sum += sp.luma;
            clip_sum += sp.clipped;

            // --- Dual-band contrast cell (all cameras, all zones) ---
            let n_hi = unit_normal(p.seed, p.frame_idx, 100 + idx as u64);
            let n_lo = unit_normal(p.seed, p.frame_idx, 500 + idx as u64);
            let amp = 34.0 * sp.contrast * (cell_snr_base / (cell_snr_base + 1.8)) * smear_atten;
            // Exact dual-band Lorentzian/Gaussian focus response (preserves physical wide-blur tail).
            let r_hi = true_def / sigma_hi;
            let r_lo = true_def / sigma_lo;
            let g_hi = (-0.5 * r_hi * r_hi).exp();
            let g_lo = 0.72 * (-0.5 * r_lo * r_lo).exp() + 0.28 / (1.0 + 0.45 * r_lo * r_lo);
            // Specular clipping flattens fine peak slightly while inflating false contrast floor.
            let clip_boost = 1.0 + 0.55 * sp.clipped;
            let fv_hi = (amp * clip_boost * (0.88 * g_hi + 0.12 * g_lo)
                + noise_floor * (1.0 + 0.28 * n_hi))
                .max(0.05);
            let fv_lo = (amp * 1.15 * clip_boost * g_lo + noise_floor * 0.85 * (1.0 + 0.24 * n_lo))
                .max(0.05);
            // Independent-slot physical mid-band response for 3-band stock contrast AF (keeps
            // `fv_hi`, `fv_lo`, and phase RNG draws bit-identical).
            let n_mid = unit_normal(p.seed, p.frame_idx, 1_300 + idx as u64);
            let r_mid = true_def / sigma_mid;
            let g_mid = 0.80 * (-0.5 * r_mid * r_mid).exp() + 0.20 / (1.0 + 0.55 * r_mid * r_mid);
            let fv_mid_cell = (amp * 1.05 * clip_boost * g_mid
                + noise_floor * 0.92 * (1.0 + 0.26 * n_mid))
                .max(0.05);
            sub_mid_sum += fv_mid_cell;
            let hv = sp.hv_ratio.clamp(0.0, 1.0);
            contrast_cells[idx] = ContrastCellObs {
                fv_hi_h: fv_hi * hv,
                fv_hi_v: fv_hi * (1.0 - hv),
                fv_lo_h: fv_lo * hv,
                fv_lo_v: fv_lo * (1.0 - hv),
                luma: sp.luma,
                noise_floor_hi: noise_floor,
                noise_floor_lo: noise_floor * 0.85,
                clipped_fraction: sp.clipped,
            };
            sub_fv[zi] += fv_hi;
            sub_fv_lo[zi] += fv_lo;
            sub_clip[zi] += sp.clipped;
            sub_lo_sum += fv_lo;
            sub_h += fv_hi * hv;
            sub_v += fv_hi * (1.0 - hv);
            sub_lo_h += fv_lo * hv;
            sub_lo_v += fv_lo * (1.0 - hv);
            sub_cnt[zi] += 1.0;

            // --- Phase-detect cell (only inside camera's phase coverage rectangle) ---
            if let Some(arr) = pd_arr {
                if arr.contains_normalized(nx, ny) {
                    pdaf_in_count += 1;
                    z_pd_in[zi] = true;
                    // Effective phase-visible edge ratio: cross-type QuadPd sees all orientations;
                    // LateralIbis half-pixel diagonal quadrature recovers horizontal-only blinds.
                    let eff_hv = if has_cross_pd {
                        0.88
                    } else {
                        (sp.hv_ratio + ortho_gain * (1.0 - sp.hv_ratio)).clamp(0.0, 1.0)
                    };
                    let min_ev_ok = scene.ev >= arr.min_ev - 1.1 * coadd.log2();
                    // Wide-defocus correlation attenuation (still yields a wide phase bump on macro jumps).
                    let defoc_atten = 1.0 / (1.0 + (true_def.abs() / 1_250.0).powi(2));
                    let pd_snr = (cell_snr_base * 0.42).min(18.0)
                        * dense_boost
                        * sp.contrast
                        * (eff_hv.max(0.0) * 1.35).sqrt()
                        * smear_atten
                        * (0.28 + 0.72 * defoc_atten);

                    if min_ev_ok && pd_snr >= 0.95 && eff_hv >= 0.14 && sp.contrast >= 0.12 {
                        let slope = arr.phase_slope_um_per_px(p.aperture_f).max(6.0);
                        let cal_floor = (crit_half * 0.45).clamp(8.0, 22.0);
                        let base_sigma = (cal_floor.max(slope * (0.52 / pd_snr.max(0.5)))
                            + 0.020 * true_def.abs()
                            + 3.5 * smear_px)
                            .clamp(8.0, 420.0);
                        let n_pd = unit_normal(p.seed, p.frame_idx, 900 + idx as u64);

                        // Periodic stripe phase aliasing (attenuated by LateralIbis quadrature shift).
                        let eff_alias =
                            (sp.periodic_alias * (1.0 - 0.72 * ortho_gain)).clamp(0.0, 0.95);
                        let alias_shift = if eff_alias > 0.48 && true_def.abs() > crit_half * 1.8 {
                            // Un-gated single-peak phase latches onto the wrong periodic peak!
                            let sign = if true_def >= 0.0 { 1.0 } else { -1.0 };
                            sign * sp.alias_offset_um
                        } else {
                            0.0
                        };
                        // Clipped neon/glare biases un-gated phase readout.
                        let clip_bias = if sp.clipped > 0.5 { 85.0 } else { 0.0 };
                        let meas_def = true_def + n_pd * base_sigma + clip_bias;
                        let raw_stock_def = meas_def + alias_shift;
                        let pkr = if eff_alias > 0.15 {
                            (2.4 - 1.55 * eff_alias).clamp(1.03, 2.4)
                        } else {
                            (1.35 + 0.42 * pd_snr).clamp(1.2, 5.5)
                        };
                        let conf = ((pd_snr - 0.75) / (pd_snr + 2.4)
                            * (1.0 - 0.35 * sp.clipped)
                            * (0.65 + 0.35 * defoc_atten))
                            .clamp(0.08, 0.98);

                        // Cell phase observation: when periodic aliasing is strong, individual cell
                        // peaks split cleanly unless multi-peak resolution is enabled downstream.
                        let cell_def = if eff_alias > 0.48 && true_def.abs() > crit_half * 1.8 {
                            raw_stock_def
                        } else {
                            meas_def
                        };
                        let mut cell = PhaseCellObs::new(cell_def, base_sigma, conf);
                        cell.pkr = pkr;
                        cell.hv_ratio = eff_hv;
                        cell.clipped_fraction = sp.clipped;
                        phase_cells[idx] = cell;

                        max_abs_def = max_abs_def.max(meas_def.abs());
                        primary_def_sum += meas_def * conf;
                        primary_w += conf;
                        if eff_alias > 0.38 {
                            let sign = if true_def >= 0.0 { 1.0 } else { -1.0 };
                            alias_def_sum +=
                                (meas_def + sign * sp.alias_offset_um) * conf * eff_alias;
                            alias_w += conf * eff_alias;
                        }

                        // Stock zone aggregates favor high raw contrast (causing realistic fence/glare grabs).
                        let cw = (sp.contrast * (1.0 + 0.9 * sp.clipped) * pd_snr).max(0.1);
                        z_pd_def[zi] += raw_stock_def * cw;
                        z_pd_sig[zi] += base_sigma * cw;
                        z_pd_hv[zi] += eff_hv * cw;
                        z_pd_pkr[zi] += pkr * cw;
                        z_pd_clip[zi] += sp.clipped * cw;
                        z_pd_contrast[zi] += (4.5 + 4.8 * pd_snr * sp.contrast) * cw;
                        z_pd_w[zi] += cw;
                    }
                }
            }
        }
    }

    // Populate explicit 2-peak phase observation strictly on repeating periodic stripes (all other
    // scenes — including fence clutter and wide macro-to-street jumps — flow through Stage-3's
    // `reduce_masked_phase` + built-in `wide_bump_damping` so masked obstacle rejection is exact!).
    let _ = max_abs_def;
    let multi_peak = if alias_w > 1.2 && primary_w > 1.2 && (alias_w / primary_w) > 0.50 {
        let d_true = primary_def_sum / primary_w;
        let d_alias = alias_def_sum / alias_w;
        let ratio = (alias_w / primary_w).clamp(0.50, 0.96);
        let sig = (crit_half * 1.15).clamp(10.0, 90.0);
        // Identical neutral mask affinity (0.80) on both periodic peaks so Stage-3
        // `resolve_multi_peak_phase` must disambiguate using causal contrast/blur/dither evidence!
        let cands = [
            PhasePeakCandidate::new(d_true, sig, 0.87, 0.80),
            PhasePeakCandidate::new(d_alias, sig * 1.06, (0.87 * ratio).clamp(0.45, 0.85), 0.80),
        ];
        Some(MultiPeakPhaseObs::from_peaks(&cands, 2.4, false))
    } else {
        None
    };

    // Build 3×3 stock/Bayes PdafZoneSample vector.
    let mut pdaf_zones = Vec::with_capacity(9);
    if pd_arr.is_some() {
        for zi in 0..9 {
            let central = if zi == 4 {
                1.0
            } else if zi % 2 == 1 {
                0.78
            } else {
                0.58
            };
            if z_pd_in[zi] && z_pd_w[zi] > 0.0 {
                let w = z_pd_w[zi];
                let contrast_lr = (z_pd_contrast[zi] / w).clamp(0.5, 95.0);
                // Power-SNR zone correlation confidence `net^2 / (net^2 + 8^2)`: preserves the
                // low-light `~0.30` threshold near `contrast_lr = 10` while letting bright-daylight
                // zones (`contrast_lr = 40..95`) reach the true `0.95..0.97` ceiling instead of
                // stalling at `0.867` below `StockCameraAf`'s `conf * hv_ratio` phase-jump gate.
                let net_c = (contrast_lr - 4.5).max(0.0);
                let conf = ((net_c * net_c) / (net_c * net_c + 64.0)).clamp(0.05, 0.97);
                pdaf_zones.push(PdafZoneSample {
                    zone_id: zi as u8,
                    in_pdaf_region: true,
                    phase_defocus_um: z_pd_def[zi] / w,
                    confidence: conf,
                    contrast_l: contrast_lr,
                    contrast_r: contrast_lr * 0.98,
                    sigma_um: (z_pd_sig[zi] / w).clamp(3.0, 450.0),
                    pkr: z_pd_pkr[zi] / w,
                    hv_ratio: z_pd_hv[zi] / w,
                    clipped_fraction: z_pd_clip[zi] / w,
                    roi_weight: central,
                });
            } else {
                pdaf_zones.push(PdafZoneSample {
                    zone_id: zi as u8,
                    in_pdaf_region: z_pd_in[zi],
                    phase_defocus_um: 0.0,
                    confidence: 0.0,
                    contrast_l: 0.0,
                    contrast_r: 0.0,
                    sigma_um: 999.0,
                    pkr: 1.0,
                    hv_ratio: 0.0,
                    clipped_fraction: 0.0,
                    roi_weight: central,
                });
            }
        }
    }

    let mut tile_fv_hi = [0.0_f64; 9];
    let mut tile_fv_lo = [0.0_f64; 9];
    let mut tile_clipped_frac = [0.0_f64; 9];
    let tile_noise_floor = [noise_floor; 9];
    let mut fv_hi_total = 0.0;
    for zi in 0..9 {
        let c = sub_cnt[zi].max(1.0);
        tile_fv_hi[zi] = sub_fv[zi] / c;
        tile_fv_lo[zi] = sub_fv_lo[zi] / c;
        tile_clipped_frac[zi] = (sub_clip[zi] / c).clamp(0.0, 1.0);
        fv_hi_total += tile_fv_hi[zi];
    }
    let n_cells = ROI_GRID_CELLS as f64;
    let mean_luma = (luma_sum / n_cells).clamp(0.0, 1.0);
    let clip_frac = (clip_sum / n_cells).clamp(0.0, 1.0);
    let cdaf = CdafSample {
        fv_hi: fv_hi_total / 9.0,
        fv_lo: sub_lo_sum / n_cells,
        luma: mean_luma,
        noise_floor_est: noise_floor,
        detail: Some(CdafDetail {
            fv_hi_h: sub_h / n_cells,
            fv_hi_v: sub_v / n_cells,
            fv_lo_h: sub_lo_h / n_cells,
            fv_lo_v: sub_lo_v / n_cells,
            noise_floor_lo_est: noise_floor * 0.85,
            noise_sd_hi_est: noise_floor * 0.25,
            noise_sd_lo_est: noise_floor * 0.22,
            tile_fv_hi,
            tile_fv_lo,
            tile_noise_floor,
            tile_clipped_frac,
            luma_p99: if clip_frac > 0.02 {
                0.99
            } else {
                (mean_luma * 1.45).min(0.95)
            },
            noise_sigma_est: (0.04 / cell_snr_base.max(0.25)).clamp(0.002, 0.35),
            clipped_fraction: clip_frac,
        }),
    };

    let snr_db = (20.0 * cell_snr_base.max(0.1).log10()).clamp(-20.0, 48.0);
    let max_fps = if matches!(profile.body.phase_detect, PhaseDetectSpec::None) {
        profile.body.sensor.max_contrast_rate_hz.clamp(60.0, 240.0)
    } else {
        profile.body.sensor.live_view_rate_hz.clamp(60.0, 120.0)
    };
    let readout_fps = (1_000.0 / exp_ms.max(1_000.0 / max_fps)).clamp(7.5, max_fps);

    RoiOpticalObs {
        phase_cells,
        contrast_cells,
        multi_peak,
        pdaf_zones,
        cdaf,
        fv_mid: sub_mid_sum / n_cells,
        roi_pdaf_fraction: pdaf_in_count as f64 / n_cells,
        exposure_us,
        iso,
        mean_luma,
        snr_db,
        readout_fps,
    }
}

/// Causal single-tile inner-zone phase readout at a Stage-2 `CrossZoneLink` anchor `(nx, ny)`.
/// Returns `(defocus_um, sigma_um)` iff `(nx, ny)` genuinely lies inside active phase coverage.
pub fn observe_inner_phase_anchor(
    p: &ObserveParams<'_>,
    nx: f64,
    ny: f64,
    anchor_slot: u64,
) -> Option<(f64, f64)> {
    let arr = p.profile.body.phase_detect.array()?;
    if !arr.contains_normalized(nx, ny) || p.scene.ev < arr.min_ev {
        return None;
    }
    let sp = p.scene.sample_point(nx, ny);
    let ortho = p
        .shift
        .lateral_orthogonal_gain(p.scene.gyro_rad_s[0].hypot(p.scene.gyro_rad_s[1]));
    let eff_hv = if p.profile.body.phase_detect.has_vertical_disparity() {
        0.88
    } else {
        (sp.hv_ratio + ortho * (1.0 - sp.hv_ratio)).clamp(0.0, 1.0)
    };
    if sp.contrast < 0.18 || eff_hv < 0.16 {
        return None;
    }
    let z_true = distance_m_to_extension_um(p.profile, p.aperture_f, sp.distance_m);
    let true_def = z_true - p.effective_z_um;
    let ev_factor = 2.0_f64.powf(((p.scene.ev - 4.0) * 0.25).clamp(-1.8, 1.5));
    let slope = arr.phase_slope_um_per_px(p.aperture_f).max(6.0);
    let sigma = (slope * 0.42 / (ev_factor * sp.contrast.max(0.3)) + 0.05 * true_def.abs())
        .clamp(6.0, 260.0);
    let noise = unit_normal(p.seed, p.frame_idx, 1_800 + anchor_slot);
    Some((true_def + noise * sigma, sigma))
}

/// Diagnostic-only (`Perfect-Mask Ceiling`, `is_oracle = true`) `16×16` subject/obstacle mask.
/// Never called by any causal preset; never exposes target distance or lens error.
pub fn diagnostic_oracle_mask(scene: &SceneFrame, roi: [f64; 4], grid_side: u8) -> MaskWeights {
    let mut subj = [0u8; ROI_GRID_CELLS];
    let mut obs = [0u8; ROI_GRID_CELLS];
    let rx0 = roi[0].clamp(0.0, 0.96);
    let ry0 = roi[1].clamp(0.0, 0.96);
    let rw = (roi[2] - rx0).clamp(0.04, 1.0 - rx0);
    let rh = (roi[3] - ry0).clamp(0.04, 1.0 - ry0);
    let target_layer = scene.eval_target().1.layer;
    for r in 0..ROI_GRID_SIDE {
        let ny = ry0 + ((r as f64 + 0.5) / ROI_GRID_SIDE as f64) * rh;
        for c in 0..ROI_GRID_SIDE {
            let nx = rx0 + ((c as f64 + 0.5) / ROI_GRID_SIDE as f64) * rw;
            let idx = r * ROI_GRID_SIDE + c;
            let layer = scene.sample_point(nx, ny).layer;
            let other_walker = matches!(
                (target_layer, layer),
                (SurfaceLayer::Subject, SurfaceLayer::Distractor)
                    | (SurfaceLayer::Distractor, SurfaceLayer::Subject)
            );
            if layer.is_obstacle() || other_walker {
                subj[idx] = 24;
                obs[idx] = 252;
            } else if layer == target_layer {
                subj[idx] = 248;
                obs[idx] = 0;
            } else {
                subj[idx] = 0;
                obs[idx] = 96;
            }
        }
    }
    let fine = MaskWeights::fine_16x16(subj, obs);
    let side = grid_side.clamp(4, 16);
    if side == 16 {
        fine
    } else if let Some(coarse) = fine.project_to_tiles(side, side) {
        expand_coarse_to_16x16(&coarse)
    } else {
        fine
    }
}

/// Expands a quantized `S×S` (`8×8` or `4×4`) tile mask onto the `16×16` sensor grid so coarse
/// hardware tile granularity faithfully exhibits real tile-border obstacle/background bleed.
pub fn expand_coarse_to_16x16(coarse: &MaskWeights) -> MaskWeights {
    let cr = (coarse.rows() as usize).clamp(1, ROI_GRID_SIDE);
    let cc = (coarse.cols() as usize).clamp(1, ROI_GRID_SIDE);
    let mut subj = [0u8; ROI_GRID_CELLS];
    let mut obs = [0u8; ROI_GRID_CELLS];
    for r in 0..ROI_GRID_SIDE {
        let tr = (r * cr) / ROI_GRID_SIDE;
        for c in 0..ROI_GRID_SIDE {
            let tc = (c * cc) / ROI_GRID_SIDE;
            let ti = tr * cc + tc;
            let oi = r * ROI_GRID_SIDE + c;
            subj[oi] = coarse.subject_weight[ti];
            obs[oi] = coarse.obstacle_ignore[ti];
        }
    }
    MaskWeights::fine_16x16(subj, obs)
}
