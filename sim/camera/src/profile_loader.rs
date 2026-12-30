//! Canonical [`CameraProfile`] resolver and TOML loader (`af/profiles/*.toml`)
//! shared by `sim/camera` and `sim/eval`.

use gr_af_core::profiles::{self, RICOH_GR3, RICOH_GR3X, RICOH_GR4};
use gr_af_core::{ActuatorSpec, CameraProfile, ProfileError, RampStepSpec};
use gr_fw::{CameraModel, LensSpec as FwLensSpec, OpticsSpec as FwOpticsSpec};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Typed error returned by [`load_camera_profile`] and [`parse_camera_profile_toml`].
#[derive(Debug, Error)]
pub enum ProfileLoadError {
    #[error(
        "unknown camera profile '{spec}' (expected one of {} or a path to a .toml file)",
        preset_ids().join(", ")
    )]
    UnknownProfile { spec: String },
    #[error("failed to read camera profile TOML {}: {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid camera profile TOML in {origin}: {message}")]
    Toml { origin: String, message: String },
    #[error("invalid camera profile in {origin}: {source}")]
    Validation {
        origin: String,
        #[source]
        source: ProfileError,
    },
}

/// Returns all built-in camera profile IDs in canonical order.
pub fn preset_ids() -> Vec<&'static str> {
    profiles::ALL.iter().map(|p| p.id.as_str()).collect()
}

/// Returns the workspace `af/profiles/` directory containing declarative TOML presets.
pub fn workspace_profiles_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("af")
        .join("profiles")
}

/// Maps a Ricoh GR firmware [`CameraModel`] to its canonical `#![no_std]` [`CameraProfile`].
pub const fn profile_for_model(model: CameraModel) -> &'static CameraProfile {
    match model {
        CameraModel::Kb588 => &RICOH_GR3,
        CameraModel::Kb609 => &RICOH_GR3X,
        CameraModel::Kb636 => &RICOH_GR4,
    }
}

/// Maps a built-in profile ID to its canonical Apotelyt-style `af/profiles/`
/// TOML filename stem (e.g. `ricoh_gr4` -> `ricoh-gr-iv`; generic `ref_*`
/// presets keep their existing stem).
pub fn profile_toml_stem(id: &str) -> &str {
    match id {
        "ricoh_gr3" => "ricoh-gr-iii",
        "ricoh_gr3x" => "ricoh-gr-iiix",
        "ricoh_gr4" => "ricoh-gr-iv",
        "fuji_x100vi" => "fujifilm-x100vi",
        "fuji_xt30iii" => "fujifilm-x-t30-iii",
        "fuji_xt30iii_xc15_45" => "fujifilm-x-t30-iii-xc15-45",
        other => other,
    }
}

/// Looks up a built-in [`CameraProfile`] by canonical ID, Apotelyt slug, or
/// short CLI alias.
#[inline]
pub fn lookup_preset_profile(name: &str) -> Option<&'static CameraProfile> {
    if let Some(p) = profiles::by_id_or_alias(name) {
        return Some(p);
    }
    let mapped = match name.trim().to_ascii_lowercase().as_str() {
        "ricoh-gr-iii" => "ricoh_gr3",
        "ricoh-gr-iiix" => "ricoh_gr3x",
        "ricoh-gr-iv" => "ricoh_gr4",
        "fujifilm-x-t30-iii" => "fuji_xt30iii",
        "fujifilm-x-t30-iii-xc15-45" => "fuji_xt30iii_xc15_45",
        _ => return None,
    };
    profiles::by_id(mapped)
}

/// Parses and validates a [`CameraProfile`] from a TOML string (rejects unknown
/// fields via `#[serde(deny_unknown_fields)]` and enforces all physical bounds).
pub fn parse_camera_profile_toml(
    toml_src: &str,
    origin: &str,
) -> Result<CameraProfile, ProfileLoadError> {
    let profile: CameraProfile = toml::from_str(toml_src).map_err(|e| ProfileLoadError::Toml {
        origin: origin.to_owned(),
        message: e.to_string(),
    })?;
    profile
        .validate()
        .map_err(|source| ProfileLoadError::Validation {
            origin: origin.to_owned(),
            source,
        })?;
    Ok(profile)
}

/// Loads and validates a [`CameraProfile`] from a `.toml` path on disk.
pub fn load_camera_profile_file(path: &Path) -> Result<CameraProfile, ProfileLoadError> {
    let raw = std::fs::read_to_string(path).map_err(|source| ProfileLoadError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    parse_camera_profile_toml(&raw, &path.display().to_string())
}

/// Resolves `--camera <preset|path.toml>`: accepts any built-in preset ID/alias
/// or an explicit path to a `.toml` profile file (never silently falls back).
pub fn load_camera_profile(spec: &str) -> Result<CameraProfile, ProfileLoadError> {
    let trimmed = spec.trim();
    let looks_like_path = trimmed.ends_with(".toml")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || Path::new(trimmed).is_file();
    if looks_like_path {
        return load_camera_profile_file(Path::new(trimmed));
    }
    lookup_preset_profile(trimmed)
        .copied()
        .ok_or_else(|| ProfileLoadError::UnknownProfile {
            spec: trimmed.to_owned(),
        })
}

/// Converts a [`gr_fw::LensSpec`] to a [`gr_af_core::ActuatorSpec`] for Ricoh
/// plant callers, preserving exact soft/hard bounds, velocity, and backlash.
pub const fn actuator_from_fw_lens(lens: &FwLensSpec) -> ActuatorSpec {
    let pos_min = lens.soft_min_pulse as i32;
    let pos_max = lens.soft_max_pulse as i32;
    let home_raw = lens.hp_pulse as i32;
    let home = if home_raw < pos_min {
        pos_min
    } else if home_raw > pos_max {
        pos_max
    } else {
        home_raw
    };
    let inf = if pos_min <= 0 && pos_max >= 0 {
        0
    } else {
        pos_min
    };
    let max_v = lens.max_slew_pps;
    let scan_v = if lens.scan_max_pps <= max_v {
        lens.scan_max_pps
    } else {
        max_v
    };
    const fn clamp_v(v: u16, hi: u16) -> u16 {
        if v > hi {
            hi
        } else {
            v
        }
    }
    ActuatorSpec {
        pos_min_steps: pos_min,
        pos_max_steps: pos_max,
        hard_min_steps: lens.hard_min_pulse as i32,
        hard_max_steps: lens.hard_max_pulse as i32,
        infinity_pos_steps: inf,
        home_pos_steps: home,
        max_velocity_sps: max_v,
        scan_velocity_sps: scan_v,
        cold_max_velocity_sps: if max_v > 1500 { 1500 } else { max_v },
        settle_steps: lens.settle_pulses,
        wobble_steps: lens.wobble_pulses,
        backlash_steps: lens.backlash_pulses as f64,
        ramp_table: [
            RampStepSpec {
                steps: lens.ramp[0].pulses,
                velocity_sps: clamp_v(lens.ramp[0].pps, max_v),
            },
            RampStepSpec {
                steps: lens.ramp[1].pulses,
                velocity_sps: clamp_v(lens.ramp[1].pps, max_v),
            },
            RampStepSpec {
                steps: lens.ramp[2].pulses,
                velocity_sps: clamp_v(lens.ramp[2].pps, max_v),
            },
            RampStepSpec {
                steps: lens.ramp[3].pulses,
                velocity_sps: clamp_v(lens.ramp[3].pps, max_v),
            },
        ],
        ..RICOH_GR4.lens.actuator
    }
}

/// Projects a [`CameraProfile`] into a [`gr_fw::LensSpec`] for the discrete-step
/// Krasnosel'skii-Pokrovskii play-operator actuator plant.
pub fn fw_lens_from_profile(profile: &CameraProfile) -> FwLensSpec {
    use gr_fw::{MotorDriver, RampStep};
    let a = profile.actuator();
    let clamp_i16 = |v: i32| v.clamp(i32::from(i16::MIN) + 1, i32::from(i16::MAX) - 1) as i16;
    let has_explicit_ramp = a.ramp_table.iter().any(|r| r.steps > 0);
    let ramp = if has_explicit_ramp {
        [
            RampStep {
                pulses: a.ramp_table[0].steps,
                pps: a.ramp_table[0].velocity_sps.max(1),
            },
            RampStep {
                pulses: a.ramp_table[1].steps,
                pps: a.ramp_table[1].velocity_sps.max(1),
            },
            RampStep {
                pulses: a.ramp_table[2].steps,
                pps: a.ramp_table[2].velocity_sps.max(1),
            },
            RampStep {
                pulses: a.ramp_table[3].steps,
                pps: a.ramp_table[3].velocity_sps.max(1),
            },
        ]
    } else if a.requires_anti_backlash() {
        let max_v = a.max_velocity_sps.max(1);
        let s1 = (max_v / 3).max(400.min(max_v)).max(1);
        let s2 = (max_v / 2).max(s1).min(max_v);
        let s3 = ((u32::from(max_v) * 3 / 4) as u16).max(s2).min(max_v);
        [
            RampStep { pulses: 2, pps: s1 },
            RampStep { pulses: 2, pps: s2 },
            RampStep { pulses: 2, pps: s3 },
            RampStep {
                pulses: 0,
                pps: max_v,
            },
        ]
    } else {
        // Direct-drive VCM / linear / piezo actuators accelerate directly to slew rate.
        [RampStep {
            pulses: 0,
            pps: a.max_velocity_sps.max(1),
        }; 4]
    };
    let lash = a.backlash_steps.round().clamp(0.0, 1024.0) as u16;
    let stroke = (a.pos_max_steps - a.pos_min_steps).clamp(1, 60_000) as u16;
    FwLensSpec {
        driver: MotorDriver::Bu24026Gu,
        max_slew_pps: a.max_velocity_sps,
        scan_max_pps: a.scan_velocity_sps,
        ramp,
        soft_min_pulse: clamp_i16(a.pos_min_steps),
        soft_max_pulse: clamp_i16(a.pos_max_steps),
        hard_min_pulse: clamp_i16(a.hard_min_steps),
        hard_max_pulse: clamp_i16(a.hard_max_steps),
        hp_pulse: clamp_i16(a.home_pos_steps),
        backlash_pulses: lash,
        settle_pulses: a.settle_steps,
        barrel_stroke_pulses: stroke,
        wobble_pulses: a.wobble_steps,
        sensitivity_a: -0.35,
        sensitivity_b: -0.30,
    }
}

/// Projects a [`CameraProfile`]'s optical & sensor parameters into an [`FwOpticsSpec`]
/// for [`crate::ForwardOpticsEvaluator`] and [`crate::SensorNoiseModel`].
pub fn fw_optics_from_profile(profile: &CameraProfile) -> FwOpticsSpec {
    let s = profile.sensor();
    let l = &profile.lens;
    FwOpticsSpec {
        focal_length_mm: l.focal_length_mm,
        max_aperture_f: l.min_f_number,
        sensor_width_mm: s.width_mm,
        sensor_height_mm: s.height_mm,
        active_width_px: s.active_width_px,
        active_height_px: s.active_height_px,
        pixel_pitch_um: s.pixel_pitch_um,
        coc_crit_um: l.coc_limit_um,
        coc_std_um: l.coc_standard_um,
        mfd_normal_m: l.min_focus_distance_m(),
        mfd_macro_m: l.macro_min_focus_distance_m(),
        quantum_efficiency: s.quantum_efficiency,
        read_noise_e: s.read_noise_e,
    }
}
