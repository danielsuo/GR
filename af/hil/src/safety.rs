//! Non-bypassable `GuardedTransport<T>` safety interlock wrapper, declarative
//! `SafetyLimits` (with strict zero-silent-default TOML loader), interchangeable-lens
//! per-lens safety overrides, and built-in camera profiles (`ricoh_gr4`, `ricoh_gr3`,
//! `ricoh_gr3x`, `ref_ff_dualpixel`, `ref_compact_cdaf`, `fuji_x100vi`, `fuji_xt30iii`,
//! `panasonic_gm1_12_32`, `panasonic_gm5_12_32`).

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::toml_lite::{
    opt_bool, opt_f64, opt_str, opt_table_array, parse_toml, reject_unknown_keys, req_bool,
    req_f64, req_i16, req_i32, req_str, req_u32, req_u8, req_usize, TomlError, TomlTable,
};
use crate::transport::{
    ActuatorKind, AttachedLensInfo, BenchReceipt, BenchRequest, CapabilityFlags, ColorFilterKind,
    ControllerSlot, DeviceCaps, DeviceHealth, HotSwapPayload, HotSwapReceipt, LinkKind,
    LiveSnapshot, PhaseSensorKind, RawStillAnchor, SafetyViolationKind, StepReceipt, TetherError,
    TetherTier, TetherTransport, TrialOutcome, TrialRequest,
};

/// Per-lens actuator safety limits for interchangeable-lens mounts (e.g. X-mount,
/// Micro Four Thirds).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LensSafetyProfile {
    pub lens_id: String,
    pub focal_length_mm: f64,
    pub min_f_number: f64,
    pub max_f_number: f64,
    pub um_per_step: f64,
    pub actuator: ActuatorKind,
    pub pos_min_steps: i32,
    pub pos_max_steps: i32,
    pub max_single_step_delta: u32,
    pub min_velocity_sps: u32,
    pub max_velocity_sps: u32,
    pub cold_max_velocity_sps: u32,
    pub duty_window_ms: u32,
    pub max_duty_ms: u32,
    pub min_cooldown_ms: u32,
    pub reversal_settle_ms: u32,
    pub nominal_backlash_steps: f64,
    pub has_ois: bool,
    /// Optional minimum focus distance in meters (e.g. `0.20` m at 12-20 mm and
    /// `0.30` m at 21-32 mm on Panasonic `H-FS12032`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_focus_distance_m: Option<f64>,
}

impl LensSafetyProfile {
    pub fn to_attached_info(&self) -> AttachedLensInfo {
        AttachedLensInfo {
            lens_id: self.lens_id.clone(),
            focal_length_mm: self.focal_length_mm,
            min_f_number: self.min_f_number,
            max_f_number: self.max_f_number,
            um_per_step: self.um_per_step,
            actuator: self.actuator,
            pos_min_steps: self.pos_min_steps,
            pos_max_steps: self.pos_max_steps,
            max_velocity_sps: self.max_velocity_sps,
            cold_max_velocity_sps: self.cold_max_velocity_sps,
            nominal_backlash_steps: self.nominal_backlash_steps,
            has_ois: self.has_ois,
        }
    }

    pub fn validate(&self) -> Result<(), TetherError> {
        if self.lens_id.trim().is_empty() {
            return Err(cfg_err("lens_id must not be empty"));
        }
        if self.pos_min_steps >= self.pos_max_steps {
            return Err(cfg_err("lens pos_min_steps must be < pos_max_steps"));
        }
        if self.min_velocity_sps == 0
            || self.min_velocity_sps > self.max_velocity_sps
            || self.cold_max_velocity_sps < self.min_velocity_sps
            || self.cold_max_velocity_sps > self.max_velocity_sps
        {
            return Err(cfg_err("lens velocity limits invalid"));
        }
        if self.max_single_step_delta == 0 {
            return Err(cfg_err("lens max_single_step_delta must be > 0"));
        }
        if self.duty_window_ms == 0
            || self.max_duty_ms == 0
            || self.max_duty_ms > self.duty_window_ms
        {
            return Err(cfg_err("lens duty_window_ms / max_duty_ms invalid"));
        }
        if !self.focal_length_mm.is_finite()
            || self.focal_length_mm <= 0.0
            || !self.min_f_number.is_finite()
            || !self.max_f_number.is_finite()
            || self.min_f_number <= 0.5
            || self.min_f_number > self.max_f_number
            || !self.um_per_step.is_finite()
            || self.um_per_step <= 0.0
            || !self.nominal_backlash_steps.is_finite()
            || self.nominal_backlash_steps < 0.0
        {
            return Err(cfg_err("lens optical parameters invalid"));
        }
        if let Some(mfd) = self.min_focus_distance_m {
            if !mfd.is_finite() || mfd <= 0.0 {
                return Err(cfg_err("lens min_focus_distance_m must be finite and > 0"));
            }
        }
        Ok(())
    }
}

/// Hard safety envelope enforced on every `GuardedTransport<T>` operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SafetyLimits {
    pub profile_id: String,
    /// Soft focus stop lower bound (inclusive, signed actuator steps).
    pub pos_min_steps: i32,
    /// Soft focus stop upper bound (inclusive, signed actuator steps).
    pub pos_max_steps: i32,
    /// Maximum single-command travel magnitude in actuator steps.
    pub max_single_step_delta: u32,
    /// Minimum valid actuator speed (`steps/s`).
    pub min_velocity_sps: u32,
    /// Warm actuator speed cap (`steps/s`, `temp_deci_c > cold_temp_deci_c`).
    pub max_velocity_sps: u32,
    /// Cold-derated actuator speed cap (`steps/s`, `temp_deci_c <= cold_temp_deci_c`).
    pub cold_max_velocity_sps: u32,
    /// Cold-derate threshold in `0.1 °C` (e.g. `50` = `5.0 °C`).
    pub cold_temp_deci_c: i16,
    /// When `true`, caller velocities above warm/cold cap are clamped down;
    /// when `false`, velocities above warm/cold cap fail closed immediately.
    pub clamp_velocity: bool,
    /// Rolling window for actuator coil duty-cycle accounting (`ms`).
    pub duty_window_ms: u32,
    /// Maximum cumulative energized coil time allowed inside `duty_window_ms` (`ms`).
    pub max_duty_ms: u32,
    /// Minimum inter-move cooldown between consecutive actuator commands (`ms`).
    pub min_cooldown_ms: u32,
    /// Minimum settle pause enforced before reversing actuator travel direction (`ms`).
    pub reversal_settle_ms: u32,
    /// Maximum mechanical shutter actuations permitted in one session.
    /// Defaults to **`0`** across all presets (100% electronic-LV zero-shutter-wear).
    pub max_shutter_actuations: u32,
    /// Minimum battery state-of-charge floor (`%`); breaching aborts & reverts to stock.
    pub min_battery_soc_pct: u8,
    /// Maximum operating temperature ceiling (`0.1 °C`); breaching aborts & reverts.
    pub max_temp_deci_c: i16,
    /// Hard zero-flash fence: MUST be `false` (any `true` fails validation).
    pub allow_flash_writes: bool,
    /// Maximum hot-swap payload size (`bytes`).
    pub max_hotswap_bytes: usize,
    /// Maximum permitted hot-swap staging + flip latency (`µs`; `50_000` = `50 ms`).
    pub max_hotswap_latency_us: u32,
    /// Dead-man heartbeat lease timeout (`ms`); expiry reverts device to `Stock`.
    pub heartbeat_timeout_ms: u32,
    /// Maximum allowed IMU gyro rate (`rad/s`) during stationary focus brackets.
    pub max_bracket_gyro_rad_s: f64,
    /// Active expected lens identifier (empty only when unpinned before first probe).
    pub expected_lens_id: String,
    /// Optional registered per-lens envelopes for interchangeable-lens mounts.
    pub lens_table: BTreeMap<String, LensSafetyProfile>,
}

const SAFETY_TOML_KEYS: &[&str] = &[
    "profile_id",
    "pos_min_steps",
    "pos_max_steps",
    "max_single_step_delta",
    "min_velocity_sps",
    "max_velocity_sps",
    "cold_max_velocity_sps",
    "cold_temp_deci_c",
    "clamp_velocity",
    "duty_window_ms",
    "max_duty_ms",
    "min_cooldown_ms",
    "reversal_settle_ms",
    "max_shutter_actuations",
    "min_battery_soc_pct",
    "max_temp_deci_c",
    "allow_flash_writes",
    "max_hotswap_bytes",
    "max_hotswap_latency_us",
    "heartbeat_timeout_ms",
    "max_bracket_gyro_rad_s",
    "expected_lens_id",
    "lens",
];

const LENS_TOML_KEYS: &[&str] = &[
    "lens_id",
    "focal_length_mm",
    "min_f_number",
    "max_f_number",
    "um_per_step",
    "actuator",
    "pos_min_steps",
    "pos_max_steps",
    "max_single_step_delta",
    "min_velocity_sps",
    "max_velocity_sps",
    "cold_max_velocity_sps",
    "duty_window_ms",
    "max_duty_ms",
    "min_cooldown_ms",
    "reversal_settle_ms",
    "nominal_backlash_steps",
    "has_ois",
    "min_focus_distance_m",
];

/// Verified Panasonic Lumix G Vario 12-32 mm f/3.5-5.6 (`H-FS12032`, v1.20)
/// wide-end (12 mm, zone 0) focus-group stroke in steps.
pub const H_FS12032_STROKE_MIN_STEPS: i32 = 1_570;
/// Verified Panasonic `H-FS12032` tele-end (32 mm, zone 31) focus-group stroke in steps.
pub const H_FS12032_STROKE_MAX_STEPS: i32 = 3_797;
/// Verified Panasonic `H-FS12032` minimum focus distance across 12-20 mm (zones 0..=17).
pub const H_FS12032_MFD_WIDE_M: f64 = 0.20;
/// Verified Panasonic `H-FS12032` minimum focus distance across 21-32 mm (zones 18..=31).
pub const H_FS12032_MFD_TELE_M: f64 = 0.30;

/// One optical/stroke entry from the verified 32-zone `H-FS12032` zoom table.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MftZoomZone {
    pub zone: u8,
    pub focal_length_mm: u16,
    pub open_f_number: f64,
    pub t_stop: f64,
    pub focus_stroke_steps: i32,
    pub min_focus_distance_m: f64,
}

const fn z(
    zone: u8,
    focal_length_mm: u16,
    open_f_number: f64,
    t_stop: f64,
    focus_stroke_steps: i32,
    min_focus_distance_m: f64,
) -> MftZoomZone {
    MftZoomZone {
        zone,
        focal_length_mm,
        open_f_number,
        t_stop,
        focus_stroke_steps,
        min_focus_distance_m,
    }
}

/// Verified 32-zone optical and focus-group stroke table for the Panasonic
/// Lumix G Vario 12-32 mm f/3.5-5.6 ASPH. MEGA O.I.S. (`H-FS12032`, v1.20).
///
/// Zones `0..=17` cover `12-20 mm` (`0.20 m` MFD, stroke `1,570 -> 2,704`);
/// zones `18..=31` cover `21-32 mm` (`0.30 m` MFD, peaking at `2,707` at zone
/// 18, dipping to `2,431` at zone 21, and climbing to `3,797` at the 32 mm
/// tele endpoint; zone 31 reports nominal `31 mm` in the table).
pub const H_FS12032_ZOOM_ZONES: [MftZoomZone; 32] = [
    z(0, 12, 3.50, 3.60, 1570, 0.20),
    z(1, 13, 3.51, 3.61, 1578, 0.20),
    z(2, 13, 3.55, 3.65, 1608, 0.20),
    z(3, 13, 3.60, 3.71, 1652, 0.20),
    z(4, 14, 3.67, 3.76, 1700, 0.20),
    z(5, 14, 3.71, 3.81, 1751, 0.20),
    z(6, 15, 3.77, 3.87, 1805, 0.20),
    z(7, 15, 3.81, 3.92, 1861, 0.20),
    z(8, 16, 3.87, 3.97, 1918, 0.20),
    z(9, 16, 3.92, 4.03, 1976, 0.20),
    z(10, 16, 3.98, 4.08, 2038, 0.20),
    z(11, 17, 4.03, 4.14, 2104, 0.20),
    z(12, 17, 4.09, 4.20, 2177, 0.20),
    z(13, 18, 4.17, 4.26, 2257, 0.20),
    z(14, 18, 4.21, 4.32, 2348, 0.20),
    z(15, 19, 4.27, 4.38, 2449, 0.20),
    z(16, 20, 4.59, 4.70, 2572, 0.20),
    z(17, 20, 4.67, 4.77, 2704, 0.20),
    z(18, 21, 4.74, 4.84, 2707, 0.30),
    z(19, 22, 4.81, 4.91, 2590, 0.30),
    z(20, 22, 4.88, 4.99, 2450, 0.30),
    z(21, 23, 4.97, 5.06, 2431, 0.30),
    z(22, 24, 5.04, 5.14, 2547, 0.30),
    z(23, 25, 5.11, 5.22, 2666, 0.30),
    z(24, 25, 5.19, 5.29, 2788, 0.30),
    z(25, 26, 5.27, 5.37, 2914, 0.30),
    z(26, 27, 5.34, 5.44, 3042, 0.30),
    z(27, 28, 5.41, 5.51, 3180, 0.30),
    z(28, 28, 5.48, 5.59, 3321, 0.30),
    z(29, 29, 5.54, 5.66, 3475, 0.30),
    z(30, 30, 5.60, 5.74, 3640, 0.30),
    z(31, 31, 5.60, 5.80, 3797, 0.30),
];

/// Looks up the verified [`MftZoomZone`] for an `H-FS12032` focal length in
/// `12..=32 mm` (returning the highest-indexed zone sharing that integer focal
/// length, and zone 31 for the `32 mm` tele endpoint).
pub fn h_fs12032_zone_for_focal_mm(focal_mm: u16) -> Option<MftZoomZone> {
    if !(12..=32).contains(&focal_mm) {
        return None;
    }
    if focal_mm == 32 {
        return Some(H_FS12032_ZOOM_ZONES[31]);
    }
    H_FS12032_ZOOM_ZONES
        .iter()
        .copied()
        .rfind(|entry| entry.focal_length_mm == focal_mm)
}

impl SafetyLimits {
    /// Canonical list of all built-in camera profile IDs.
    pub const BUILTIN_PROFILES: [&'static str; 9] = [
        "ricoh_gr4",
        "ricoh_gr3",
        "ricoh_gr3x",
        "ref_ff_dualpixel",
        "ref_compact_cdaf",
        "fuji_x100vi",
        "fuji_xt30iii",
        "panasonic_gm1_12_32",
        "panasonic_gm5_12_32",
    ];

    /// Looks up default safety limits for a built-in profile ID.
    pub fn for_profile(profile_id: &str) -> Result<Self, TetherError> {
        Ok(CameraHilProfile::builtin(profile_id)?.safety)
    }

    /// Looks up safety limits for a built-in profile and specific attached lens ID.
    pub fn for_profile_and_lens(profile_id: &str, lens_id: &str) -> Result<Self, TetherError> {
        let mut limits = Self::for_profile(profile_id)?;
        limits.apply_registered_lens(lens_id)?;
        Ok(limits)
    }

    /// Re-scopes actuator/velocity/duty limits to a registered interchangeable lens.
    pub fn apply_registered_lens(&mut self, lens_id: &str) -> Result<(), TetherError> {
        if self.lens_table.is_empty() {
            if self.expected_lens_id == lens_id {
                return Ok(());
            }
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::LensMismatch,
                detail: format!(
                    "fixed-lens profile `{}` expects `{}`, got `{lens_id}`",
                    self.profile_id, self.expected_lens_id
                ),
            });
        }
        let Some(lp) = self.lens_table.get(lens_id).cloned() else {
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::LensMismatch,
                detail: format!(
                    "unregistered lens `{lens_id}` on profile `{}` (known: {:?})",
                    self.profile_id,
                    self.lens_table.keys().collect::<Vec<_>>()
                ),
            });
        };
        lp.validate()?;
        self.pos_min_steps = lp.pos_min_steps;
        self.pos_max_steps = lp.pos_max_steps;
        self.max_single_step_delta = lp.max_single_step_delta;
        self.min_velocity_sps = lp.min_velocity_sps;
        self.max_velocity_sps = lp.max_velocity_sps;
        self.cold_max_velocity_sps = lp.cold_max_velocity_sps;
        self.duty_window_ms = lp.duty_window_ms;
        self.max_duty_ms = lp.max_duty_ms;
        self.min_cooldown_ms = lp.min_cooldown_ms;
        self.reversal_settle_ms = lp.reversal_settle_ms;
        self.expected_lens_id = lp.lens_id;
        self.validate()
    }

    /// Validates all safety invariants, failing closed on any unsafe or degenerate field.
    pub fn validate(&self) -> Result<(), TetherError> {
        if self.profile_id.trim().is_empty() {
            return Err(cfg_err("profile_id must not be empty"));
        }
        if self.allow_flash_writes {
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::FlashWriteForbidden,
                detail: "allow_flash_writes=true is unconditionally forbidden in af/hil"
                    .to_string(),
            });
        }
        if self.pos_min_steps >= self.pos_max_steps {
            return Err(cfg_err("pos_min_steps must be strictly < pos_max_steps"));
        }
        if self.max_single_step_delta == 0 {
            return Err(cfg_err("max_single_step_delta must be > 0"));
        }
        if self.min_velocity_sps == 0 || self.min_velocity_sps > self.max_velocity_sps {
            return Err(cfg_err("min_velocity_sps must be in 1..=max_velocity_sps"));
        }
        if self.cold_max_velocity_sps < self.min_velocity_sps
            || self.cold_max_velocity_sps > self.max_velocity_sps
        {
            return Err(cfg_err(
                "cold_max_velocity_sps must be in min_velocity_sps..=max_velocity_sps",
            ));
        }
        if self.cold_temp_deci_c >= self.max_temp_deci_c {
            return Err(cfg_err("cold_temp_deci_c must be < max_temp_deci_c"));
        }
        if self.duty_window_ms == 0
            || self.max_duty_ms == 0
            || self.max_duty_ms > self.duty_window_ms
        {
            return Err(cfg_err("max_duty_ms must be in 1..=duty_window_ms"));
        }
        if self.min_battery_soc_pct == 0 || self.min_battery_soc_pct > 100 {
            return Err(cfg_err("min_battery_soc_pct must be in 1..=100"));
        }
        if self.max_hotswap_bytes == 0 || self.max_hotswap_bytes > crate::rpc::MAX_RPC_PAYLOAD_BYTES
        {
            return Err(cfg_err(
                "max_hotswap_bytes must be in 1..=20971520 (MAX_RPC_PAYLOAD_BYTES)",
            ));
        }
        if self.max_hotswap_latency_us == 0 || self.max_hotswap_latency_us > 50_000 {
            return Err(cfg_err(
                "max_hotswap_latency_us must be in 1..=50000 (< 50 ms hot-swap budget)",
            ));
        }
        if self.heartbeat_timeout_ms < 50 || self.heartbeat_timeout_ms > 30_000 {
            return Err(cfg_err("heartbeat_timeout_ms must be in 50..=30000"));
        }
        if !self.max_bracket_gyro_rad_s.is_finite() || self.max_bracket_gyro_rad_s <= 0.0 {
            return Err(cfg_err("max_bracket_gyro_rad_s must be finite and > 0"));
        }
        for lp in self.lens_table.values() {
            lp.validate()?;
        }
        Ok(())
    }

    /// Parses and strictly validates `SafetyLimits` from a TOML string
    /// (supports top-level keys or a `[safety]` table, plus optional `[[lens]]` entries).
    pub fn from_toml_str(src: &str) -> Result<Self, TetherError> {
        let root = parse_toml(src).map_err(toml_err)?;
        let (tbl, prefix): (&TomlTable, &str) = match root.get("safety") {
            Some(crate::toml_lite::TomlVal::Table(sub)) => {
                reject_unknown_keys(&root, "", &["safety", "lens"]).map_err(toml_err)?;
                (sub, "safety")
            }
            Some(_) => {
                return Err(cfg_err("`safety` must be a TOML table"));
            }
            None => (&root, ""),
        };
        reject_unknown_keys(tbl, prefix, SAFETY_TOML_KEYS).map_err(toml_err)?;

        if !prefix.is_empty() && root.contains_key("lens") && tbl.contains_key("lens") {
            return Err(cfg_err(
                "specify either top-level `[[lens]]` or `[[safety.lens]]`, not both",
            ));
        }
        let lens_entries = if root.contains_key("lens") && !prefix.is_empty() {
            opt_table_array(&root, "", "lens").map_err(toml_err)?
        } else {
            opt_table_array(tbl, prefix, "lens").map_err(toml_err)?
        };
        let mut lens_table = BTreeMap::new();
        for (i, lt) in lens_entries.into_iter().enumerate() {
            let lp_prefix = format!("lens[{i}]");
            reject_unknown_keys(lt, &lp_prefix, LENS_TOML_KEYS).map_err(toml_err)?;
            let act_str = req_str(lt, &lp_prefix, "actuator").map_err(toml_err)?;
            let actuator = parse_actuator(&act_str)?;
            let lp = LensSafetyProfile {
                lens_id: req_str(lt, &lp_prefix, "lens_id").map_err(toml_err)?,
                focal_length_mm: req_f64(lt, &lp_prefix, "focal_length_mm").map_err(toml_err)?,
                min_f_number: req_f64(lt, &lp_prefix, "min_f_number").map_err(toml_err)?,
                max_f_number: req_f64(lt, &lp_prefix, "max_f_number").map_err(toml_err)?,
                um_per_step: req_f64(lt, &lp_prefix, "um_per_step").map_err(toml_err)?,
                actuator,
                pos_min_steps: req_i32(lt, &lp_prefix, "pos_min_steps").map_err(toml_err)?,
                pos_max_steps: req_i32(lt, &lp_prefix, "pos_max_steps").map_err(toml_err)?,
                max_single_step_delta: req_u32(lt, &lp_prefix, "max_single_step_delta")
                    .map_err(toml_err)?,
                min_velocity_sps: req_u32(lt, &lp_prefix, "min_velocity_sps").map_err(toml_err)?,
                max_velocity_sps: req_u32(lt, &lp_prefix, "max_velocity_sps").map_err(toml_err)?,
                cold_max_velocity_sps: req_u32(lt, &lp_prefix, "cold_max_velocity_sps")
                    .map_err(toml_err)?,
                duty_window_ms: req_u32(lt, &lp_prefix, "duty_window_ms").map_err(toml_err)?,
                max_duty_ms: req_u32(lt, &lp_prefix, "max_duty_ms").map_err(toml_err)?,
                min_cooldown_ms: req_u32(lt, &lp_prefix, "min_cooldown_ms").map_err(toml_err)?,
                reversal_settle_ms: req_u32(lt, &lp_prefix, "reversal_settle_ms")
                    .map_err(toml_err)?,
                nominal_backlash_steps: req_f64(lt, &lp_prefix, "nominal_backlash_steps")
                    .map_err(toml_err)?,
                has_ois: req_bool(lt, &lp_prefix, "has_ois").map_err(toml_err)?,
                min_focus_distance_m: opt_f64(lt, &lp_prefix, "min_focus_distance_m")
                    .map_err(toml_err)?,
            };
            if lens_table.insert(lp.lens_id.clone(), lp).is_some() {
                return Err(cfg_err("duplicate lens_id in [[lens]] table"));
            }
        }

        let clamp_velocity = opt_bool(tbl, prefix, "clamp_velocity")
            .map_err(toml_err)?
            .unwrap_or(false);
        let max_bracket_gyro_rad_s = opt_f64(tbl, prefix, "max_bracket_gyro_rad_s")
            .map_err(toml_err)?
            .unwrap_or(0.035);
        let expected_lens_id = opt_str(tbl, prefix, "expected_lens_id")
            .map_err(toml_err)?
            .unwrap_or_else(String::new);

        let limits = Self {
            profile_id: req_str(tbl, prefix, "profile_id").map_err(toml_err)?,
            pos_min_steps: req_i32(tbl, prefix, "pos_min_steps").map_err(toml_err)?,
            pos_max_steps: req_i32(tbl, prefix, "pos_max_steps").map_err(toml_err)?,
            max_single_step_delta: req_u32(tbl, prefix, "max_single_step_delta")
                .map_err(toml_err)?,
            min_velocity_sps: req_u32(tbl, prefix, "min_velocity_sps").map_err(toml_err)?,
            max_velocity_sps: req_u32(tbl, prefix, "max_velocity_sps").map_err(toml_err)?,
            cold_max_velocity_sps: req_u32(tbl, prefix, "cold_max_velocity_sps")
                .map_err(toml_err)?,
            cold_temp_deci_c: req_i16(tbl, prefix, "cold_temp_deci_c").map_err(toml_err)?,
            clamp_velocity,
            duty_window_ms: req_u32(tbl, prefix, "duty_window_ms").map_err(toml_err)?,
            max_duty_ms: req_u32(tbl, prefix, "max_duty_ms").map_err(toml_err)?,
            min_cooldown_ms: req_u32(tbl, prefix, "min_cooldown_ms").map_err(toml_err)?,
            reversal_settle_ms: req_u32(tbl, prefix, "reversal_settle_ms").map_err(toml_err)?,
            max_shutter_actuations: req_u32(tbl, prefix, "max_shutter_actuations")
                .map_err(toml_err)?,
            min_battery_soc_pct: req_u8(tbl, prefix, "min_battery_soc_pct").map_err(toml_err)?,
            max_temp_deci_c: req_i16(tbl, prefix, "max_temp_deci_c").map_err(toml_err)?,
            allow_flash_writes: req_bool(tbl, prefix, "allow_flash_writes").map_err(toml_err)?,
            max_hotswap_bytes: req_usize(tbl, prefix, "max_hotswap_bytes").map_err(toml_err)?,
            max_hotswap_latency_us: req_u32(tbl, prefix, "max_hotswap_latency_us")
                .map_err(toml_err)?,
            heartbeat_timeout_ms: req_u32(tbl, prefix, "heartbeat_timeout_ms").map_err(toml_err)?,
            max_bracket_gyro_rad_s,
            expected_lens_id,
            lens_table,
        };
        limits.validate()?;
        Ok(limits)
    }

    /// Reads and strictly validates `SafetyLimits` from a TOML file on disk.
    pub fn from_toml_file(path: &Path) -> Result<Self, TetherError> {
        let src = fs::read_to_string(path)
            .map_err(|e| TetherError::Io(format!("read `{}`: {e}", path.display())))?;
        Self::from_toml_str(&src)
    }

    /// Serializes `SafetyLimits` into canonical TOML (round-trip identical).
    pub fn to_toml_string(&self) -> String {
        let mut s = format!(
            "[safety]\n\
             profile_id = \"{}\"\n\
             pos_min_steps = {}\n\
             pos_max_steps = {}\n\
             max_single_step_delta = {}\n\
             min_velocity_sps = {}\n\
             max_velocity_sps = {}\n\
             cold_max_velocity_sps = {}\n\
             cold_temp_deci_c = {}\n\
             clamp_velocity = {}\n\
             duty_window_ms = {}\n\
             max_duty_ms = {}\n\
             min_cooldown_ms = {}\n\
             reversal_settle_ms = {}\n\
             max_shutter_actuations = {}\n\
             min_battery_soc_pct = {}\n\
             max_temp_deci_c = {}\n\
             allow_flash_writes = {}\n\
             max_hotswap_bytes = {}\n\
             max_hotswap_latency_us = {}\n\
             heartbeat_timeout_ms = {}\n\
             max_bracket_gyro_rad_s = {:.6}\n\
             expected_lens_id = \"{}\"\n",
            self.profile_id,
            self.pos_min_steps,
            self.pos_max_steps,
            self.max_single_step_delta,
            self.min_velocity_sps,
            self.max_velocity_sps,
            self.cold_max_velocity_sps,
            self.cold_temp_deci_c,
            self.clamp_velocity,
            self.duty_window_ms,
            self.max_duty_ms,
            self.min_cooldown_ms,
            self.reversal_settle_ms,
            self.max_shutter_actuations,
            self.min_battery_soc_pct,
            self.max_temp_deci_c,
            self.allow_flash_writes,
            self.max_hotswap_bytes,
            self.max_hotswap_latency_us,
            self.heartbeat_timeout_ms,
            self.max_bracket_gyro_rad_s,
            self.expected_lens_id,
        );
        for lp in self.lens_table.values() {
            let act = match lp.actuator {
                ActuatorKind::Stepper => "stepper",
                ActuatorKind::Vcm => "vcm",
                ActuatorKind::Linear => "linear",
                ActuatorKind::Piezo => "piezo",
            };
            s.push_str(&format!(
                "\n[[lens]]\n\
                 lens_id = \"{}\"\n\
                 focal_length_mm = {:.4}\n\
                 min_f_number = {:.2}\n\
                 max_f_number = {:.2}\n\
                 um_per_step = {:.4}\n\
                 actuator = \"{}\"\n\
                 pos_min_steps = {}\n\
                 pos_max_steps = {}\n\
                 max_single_step_delta = {}\n\
                 min_velocity_sps = {}\n\
                 max_velocity_sps = {}\n\
                 cold_max_velocity_sps = {}\n\
                 duty_window_ms = {}\n\
                 max_duty_ms = {}\n\
                 min_cooldown_ms = {}\n\
                 reversal_settle_ms = {}\n\
                 nominal_backlash_steps = {:.4}\n\
                 has_ois = {}\n",
                lp.lens_id,
                lp.focal_length_mm,
                lp.min_f_number,
                lp.max_f_number,
                lp.um_per_step,
                act,
                lp.pos_min_steps,
                lp.pos_max_steps,
                lp.max_single_step_delta,
                lp.min_velocity_sps,
                lp.max_velocity_sps,
                lp.cold_max_velocity_sps,
                lp.duty_window_ms,
                lp.max_duty_ms,
                lp.min_cooldown_ms,
                lp.reversal_settle_ms,
                lp.nominal_backlash_steps,
                lp.has_ois,
            ));
            if let Some(mfd) = lp.min_focus_distance_m {
                s.push_str(&format!("min_focus_distance_m = {mfd:.4}\n"));
            }
        }
        s
    }

    /// Maximum permitted velocity at `temp_deci_c` (applies cold-temp derate).
    pub const fn max_velocity_for_temp(&self, temp_deci_c: i16) -> u32 {
        if temp_deci_c <= self.cold_temp_deci_c {
            self.cold_max_velocity_sps
        } else {
            self.max_velocity_sps
        }
    }
}

/// Complete declarative camera HIL profile (physical capabilities + safety envelope).
/// Contains only physical optical/sensor/actuator parameters — zero firmware addresses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraHilProfile {
    pub caps: DeviceCaps,
    pub safety: SafetyLimits,
    /// Active coil power draw during stepping (`mW`, used for physical energy modeling).
    pub actuator_drive_mw: f64,
    /// Base per-move acceleration + settle latency (`ms`).
    pub settle_ms: f64,
    /// Base live-view frame interval (`ms`).
    pub lv_frame_ms: f64,
    /// Nominal spherical-aberration focus shift (`steps / stop`).
    pub nominal_focus_shift_steps_per_stop: f64,
}

impl CameraHilProfile {
    /// Returns a verified built-in camera HIL profile by canonical slug.
    pub fn builtin(profile_id: &str) -> Result<Self, TetherError> {
        let profile = match profile_id {
            "ricoh_gr4" => build_fixed_profile(FixedSpec {
                id: "ricoh_gr4",
                fw: "1.21",
                lens_id: "gr_18_3mm_f2_8_iv",
                link: LinkKind::UsbCdcAcm,
                phase: PhaseSensorKind::MaskedPixel1D,
                cfa: ColorFilterKind::Bayer2x2,
                act: ActuatorKind::Stepper,
                focal_mm: 18.3,
                min_f: 2.8,
                max_f: 16.0,
                um_per_step: 7.32,
                pitch_um: 3.76,
                coc_um: 7.5,
                w_px: 6192,
                h_px: 4128,
                lv_w: 736,
                lv_h: 512,
                pd_rows: 15,
                pd_pairs: 453,
                pd_clip: 48_497,
                pd_slope: 0.145,
                read_e: 1.1,
                pos_min: -160,
                pos_max: 400,
                min_sps: 60,
                max_sps: 2500,
                cold_sps: 1500,
                backlash: 10.0,
                focus_shift: 0.35,
                duty_win_ms: 10_000,
                max_duty_ms: 2_000,
                cooldown_ms: 5,
                rev_settle_ms: 5,
                drive_mw: 1000.0,
                settle_ms: 5.0,
                lv_ms: 16.67,
                timer_hz: 40_000_000,
                has_imu: true,
                has_ibis: true,
                max_gyro: 0.040,
                max_step_delta: Some(64),
                max_temp_deci_c: 420,
                hb_timeout_ms: 500,
            }),
            "ricoh_gr3" => build_fixed_profile(FixedSpec {
                id: "ricoh_gr3",
                fw: "2.21",
                lens_id: "gr_18_3mm_f2_8_iii",
                link: LinkKind::UsbCdcAcm,
                phase: PhaseSensorKind::MaskedPixel1D,
                cfa: ColorFilterKind::Bayer2x2,
                act: ActuatorKind::Stepper,
                focal_mm: 18.3,
                min_f: 2.8,
                max_f: 16.0,
                um_per_step: 7.50,
                pitch_um: 3.91,
                coc_um: 8.0,
                w_px: 6000,
                h_px: 4000,
                lv_w: 720,
                lv_h: 480,
                pd_rows: 12,
                pd_pairs: 384,
                pd_clip: 16_383,
                pd_slope: 0.138,
                read_e: 1.5,
                pos_min: -127,
                pos_max: 353,
                min_sps: 60,
                max_sps: 2000,
                cold_sps: 1200,
                backlash: 28.0,
                focus_shift: 0.40,
                duty_win_ms: 10_000,
                max_duty_ms: 2_200,
                cooldown_ms: 6,
                rev_settle_ms: 8,
                drive_mw: 950.0,
                settle_ms: 8.0,
                lv_ms: 16.67,
                timer_hz: 40_000_000,
                has_imu: true,
                has_ibis: true,
                max_gyro: 0.040,
                max_step_delta: None,
                max_temp_deci_c: 600,
                hb_timeout_ms: 1_500,
            }),
            "ricoh_gr3x" => build_fixed_profile(FixedSpec {
                id: "ricoh_gr3x",
                fw: "1.71",
                lens_id: "gr_26_1mm_f2_8_iiix",
                link: LinkKind::UsbCdcAcm,
                phase: PhaseSensorKind::MaskedPixel1D,
                cfa: ColorFilterKind::Bayer2x2,
                act: ActuatorKind::Stepper,
                focal_mm: 26.1,
                min_f: 2.8,
                max_f: 16.0,
                um_per_step: 8.20,
                pitch_um: 3.91,
                coc_um: 8.0,
                w_px: 6000,
                h_px: 4000,
                lv_w: 720,
                lv_h: 480,
                pd_rows: 12,
                pd_pairs: 384,
                pd_clip: 16_383,
                pd_slope: 0.152,
                read_e: 1.5,
                pos_min: -100,
                pos_max: 359,
                min_sps: 60,
                max_sps: 1500,
                cold_sps: 1000,
                backlash: 28.0,
                focus_shift: 0.45,
                duty_win_ms: 10_000,
                max_duty_ms: 2_200,
                cooldown_ms: 6,
                rev_settle_ms: 8,
                drive_mw: 980.0,
                settle_ms: 8.0,
                lv_ms: 16.67,
                timer_hz: 40_000_000,
                has_imu: true,
                has_ibis: true,
                max_gyro: 0.038,
                max_step_delta: None,
                max_temp_deci_c: 600,
                hb_timeout_ms: 1_500,
            }),
            "ref_ff_dualpixel" => build_fixed_profile(FixedSpec {
                id: "ref_ff_dualpixel",
                fw: "1.0.0",
                lens_id: "ref_50mm_f1_4_vcm",
                link: LinkKind::UsbPtp,
                phase: PhaseSensorKind::DualPixel,
                cfa: ColorFilterKind::Bayer2x2,
                act: ActuatorKind::Vcm,
                focal_mm: 50.0,
                min_f: 1.4,
                max_f: 16.0,
                um_per_step: 4.50,
                pitch_um: 4.39,
                coc_um: 8.8,
                w_px: 8192,
                h_px: 5464,
                lv_w: 1024,
                lv_h: 680,
                pd_rows: 24,
                pd_pairs: 512,
                pd_clip: 65_500,
                pd_slope: 0.240,
                read_e: 1.0,
                pos_min: -200,
                pos_max: 800,
                min_sps: 100,
                max_sps: 6000,
                cold_sps: 4500,
                backlash: 0.5,
                focus_shift: 0.65,
                duty_win_ms: 10_000,
                max_duty_ms: 4_000,
                cooldown_ms: 2,
                rev_settle_ms: 2,
                drive_mw: 650.0,
                settle_ms: 2.5,
                lv_ms: 8.33,
                timer_hz: 24_000_000,
                has_imu: true,
                has_ibis: true,
                max_gyro: 0.035,
                max_step_delta: None,
                max_temp_deci_c: 600,
                hb_timeout_ms: 1_500,
            }),
            "ref_compact_cdaf" => build_fixed_profile(FixedSpec {
                id: "ref_compact_cdaf",
                fw: "1.0.0",
                lens_id: "ref_23mm_f2_0_cdaf",
                link: LinkKind::V4l2Libcamera,
                phase: PhaseSensorKind::None,
                cfa: ColorFilterKind::Bayer2x2,
                act: ActuatorKind::Stepper,
                focal_mm: 23.0,
                min_f: 2.0,
                max_f: 16.0,
                um_per_step: 6.00,
                pitch_um: 3.76,
                coc_um: 7.5,
                w_px: 6000,
                h_px: 4000,
                lv_w: 640,
                lv_h: 480,
                pd_rows: 0,
                pd_pairs: 0,
                pd_clip: 0,
                pd_slope: 0.0,
                read_e: 1.4,
                pos_min: -120,
                pos_max: 420,
                min_sps: 60,
                max_sps: 2400,
                cold_sps: 1600,
                backlash: 8.0,
                focus_shift: 0.30,
                duty_win_ms: 10_000,
                max_duty_ms: 3_000,
                cooldown_ms: 4,
                rev_settle_ms: 5,
                drive_mw: 800.0,
                settle_ms: 4.5,
                lv_ms: 16.67,
                timer_hz: 19_200_000,
                has_imu: false,
                has_ibis: false,
                max_gyro: 0.030,
                max_step_delta: None,
                max_temp_deci_c: 600,
                hb_timeout_ms: 1_500,
            }),
            "fuji_x100vi" => build_fixed_profile(FixedSpec {
                id: "fuji_x100vi",
                fw: "1.20",
                lens_id: "fujinon_23mm_f2_ii_fixed",
                link: LinkKind::UsbPtp,
                phase: PhaseSensorKind::MaskedPixel1D,
                cfa: ColorFilterKind::XTrans6x6,
                act: ActuatorKind::Stepper,
                focal_mm: 23.0,
                min_f: 2.0,
                max_f: 16.0,
                um_per_step: 6.10,
                pitch_um: 3.04,
                coc_um: 6.1,
                w_px: 7728,
                h_px: 5152,
                lv_w: 1024,
                lv_h: 682,
                pd_rows: 18,
                pd_pairs: 512,
                pd_clip: 61_440,
                pd_slope: 0.195,
                read_e: 1.05,
                pos_min: -150,
                pos_max: 520,
                min_sps: 60,
                max_sps: 2200,
                cold_sps: 1400,
                backlash: 11.0,
                focus_shift: 0.55,
                duty_win_ms: 10_000,
                max_duty_ms: 2_600,
                cooldown_ms: 5,
                rev_settle_ms: 6,
                drive_mw: 1050.0,
                settle_ms: 5.5,
                lv_ms: 16.67,
                timer_hz: 24_000_000,
                has_imu: true,
                has_ibis: true,
                max_gyro: 0.038,
                max_step_delta: None,
                max_temp_deci_c: 600,
                hb_timeout_ms: 1_500,
            }),
            "fuji_xt30iii" => build_fuji_xt30iii(),
            "panasonic_gm1_12_32" => build_panasonic_gm("panasonic_gm1_12_32", "SIM-PANASONIC_GM1"),
            "panasonic_gm5_12_32" => build_panasonic_gm("panasonic_gm5_12_32", "SIM-PANASONIC_GM5"),
            other => {
                return Err(TetherError::InvalidArgument(format!(
                    "unknown camera profile `{other}` (built-in: {:?})",
                    SafetyLimits::BUILTIN_PROFILES
                )));
            }
        };
        profile.safety.validate()?;
        Ok(profile)
    }

    /// Switches an interchangeable-lens profile to a registered lens ID.
    pub fn with_lens(mut self, lens_id: &str) -> Result<Self, TetherError> {
        self.safety.apply_registered_lens(lens_id)?;
        if let Some(lp) = self.safety.lens_table.get(lens_id) {
            self.caps.lens = lp.to_attached_info();
        }
        Ok(self)
    }
}

struct FixedSpec {
    id: &'static str,
    fw: &'static str,
    lens_id: &'static str,
    link: LinkKind,
    phase: PhaseSensorKind,
    cfa: ColorFilterKind,
    act: ActuatorKind,
    focal_mm: f64,
    min_f: f64,
    max_f: f64,
    um_per_step: f64,
    pitch_um: f64,
    coc_um: f64,
    w_px: u32,
    h_px: u32,
    lv_w: u32,
    lv_h: u32,
    pd_rows: u16,
    pd_pairs: u16,
    pd_clip: u16,
    pd_slope: f64,
    read_e: f64,
    pos_min: i32,
    pos_max: i32,
    min_sps: u32,
    max_sps: u32,
    cold_sps: u32,
    backlash: f64,
    focus_shift: f64,
    duty_win_ms: u32,
    max_duty_ms: u32,
    cooldown_ms: u32,
    rev_settle_ms: u32,
    drive_mw: f64,
    settle_ms: f64,
    lv_ms: f64,
    timer_hz: u64,
    has_imu: bool,
    has_ibis: bool,
    max_gyro: f64,
    max_step_delta: Option<u32>,
    max_temp_deci_c: i16,
    hb_timeout_ms: u32,
}

fn build_fixed_profile(s: FixedSpec) -> CameraHilProfile {
    let span = (s.pos_max - s.pos_min).unsigned_abs();
    let lens = AttachedLensInfo {
        lens_id: s.lens_id.to_string(),
        focal_length_mm: s.focal_mm,
        min_f_number: s.min_f,
        max_f_number: s.max_f,
        um_per_step: s.um_per_step,
        actuator: s.act,
        pos_min_steps: s.pos_min,
        pos_max_steps: s.pos_max,
        max_velocity_sps: s.max_sps,
        cold_max_velocity_sps: s.cold_sps,
        nominal_backlash_steps: s.backlash,
        has_ois: false,
    };
    let flags = CapabilityFlags {
        af_trigger: true,
        live_view_stream: true,
        raw_still_capture: true,
        ram_hot_swap: true,
        on_silicon_bench: true,
        hardware_watchdog: true,
        exact_step_control: true,
        raw_phase_stream: s.phase.has_phase(),
        af_trace_stream: true,
        ab_controller_switch: true,
        has_imu: s.has_imu,
        has_ibis: s.has_ibis,
        interchangeable_lens: false,
    };
    let caps = DeviceCaps {
        camera_id: s.id.to_string(),
        body_serial: format!("SIM-{}", s.id.to_ascii_uppercase()),
        firmware_version: s.fw.to_string(),
        tier: TetherTier::Tier2LiveLoop,
        link: s.link,
        phase_kind: s.phase,
        cfa_kind: s.cfa,
        pixel_pitch_um: s.pitch_um,
        coc_crit_um: s.coc_um,
        active_width_px: s.w_px,
        active_height_px: s.h_px,
        lv_width_px: s.lv_w,
        lv_height_px: s.lv_h,
        phase_rows: s.pd_rows,
        phase_pairs_per_row: s.pd_pairs,
        phase_adc_clip: s.pd_clip,
        nominal_phase_slope_px_per_step: s.pd_slope,
        nominal_read_noise_e: s.read_e,
        bench_timer_hz: s.timer_hz,
        max_hotswap_bytes: 16 * 1024 * 1024,
        flags,
        lens,
    };
    let safety = SafetyLimits {
        profile_id: s.id.to_string(),
        pos_min_steps: s.pos_min,
        pos_max_steps: s.pos_max,
        max_single_step_delta: s.max_step_delta.unwrap_or(span),
        min_velocity_sps: s.min_sps,
        max_velocity_sps: s.max_sps,
        cold_max_velocity_sps: s.cold_sps,
        cold_temp_deci_c: 50,
        clamp_velocity: true,
        duty_window_ms: s.duty_win_ms,
        max_duty_ms: s.max_duty_ms,
        min_cooldown_ms: s.cooldown_ms,
        reversal_settle_ms: s.rev_settle_ms,
        max_shutter_actuations: 0,
        min_battery_soc_pct: 20,
        max_temp_deci_c: s.max_temp_deci_c,
        allow_flash_writes: false,
        max_hotswap_bytes: 16 * 1024 * 1024,
        max_hotswap_latency_us: 50_000,
        heartbeat_timeout_ms: s.hb_timeout_ms,
        max_bracket_gyro_rad_s: s.max_gyro,
        expected_lens_id: s.lens_id.to_string(),
        lens_table: BTreeMap::new(),
    };
    CameraHilProfile {
        caps,
        safety,
        actuator_drive_mw: s.drive_mw,
        settle_ms: s.settle_ms,
        lv_frame_ms: s.lv_ms,
        nominal_focus_shift_steps_per_stop: s.focus_shift,
    }
}

fn build_fuji_xt30iii() -> CameraHilProfile {
    // 26.1 MP (6240x4160, 3.76 um) X-Trans CMOS 4 (6x6), no IBIS, interchangeable X-mount.
    let xf23_f2 = LensSafetyProfile {
        lens_id: "xf_23mm_f2_r_wr".to_string(),
        focal_length_mm: 23.0,
        min_f_number: 2.0,
        max_f_number: 16.0,
        um_per_step: 5.40,
        actuator: ActuatorKind::Stepper,
        pos_min_steps: -140,
        pos_max_steps: 480,
        max_single_step_delta: 620,
        min_velocity_sps: 80,
        max_velocity_sps: 3600,
        cold_max_velocity_sps: 2400,
        duty_window_ms: 10_000,
        max_duty_ms: 3_200,
        min_cooldown_ms: 3,
        reversal_settle_ms: 4,
        nominal_backlash_steps: 4.0,
        has_ois: false,
        min_focus_distance_m: None,
    };
    let xf35_f14 = LensSafetyProfile {
        lens_id: "xf_35mm_f1_4_r".to_string(),
        focal_length_mm: 35.0,
        min_f_number: 1.4,
        max_f_number: 16.0,
        um_per_step: 8.10,
        actuator: ActuatorKind::Stepper,
        pos_min_steps: -90,
        pos_max_steps: 340,
        max_single_step_delta: 430,
        min_velocity_sps: 60,
        max_velocity_sps: 1800,
        cold_max_velocity_sps: 1100,
        duty_window_ms: 10_000,
        max_duty_ms: 2_000,
        min_cooldown_ms: 6,
        reversal_settle_ms: 8,
        nominal_backlash_steps: 14.0,
        has_ois: false,
        min_focus_distance_m: None,
    };
    let xf90_f2_lm = LensSafetyProfile {
        lens_id: "xf_90mm_f2_r_lm_wr".to_string(),
        focal_length_mm: 90.0,
        min_f_number: 2.0,
        max_f_number: 16.0,
        um_per_step: 4.00,
        actuator: ActuatorKind::Linear,
        pos_min_steps: -220,
        pos_max_steps: 900,
        max_single_step_delta: 1120,
        min_velocity_sps: 120,
        max_velocity_sps: 7500,
        cold_max_velocity_sps: 5500,
        duty_window_ms: 10_000,
        max_duty_ms: 4_200,
        min_cooldown_ms: 2,
        reversal_settle_ms: 2,
        nominal_backlash_steps: 0.3,
        has_ois: false,
        min_focus_distance_m: None,
    };
    let default_lens = xf23_f2.to_attached_info();
    let mut lens_table = BTreeMap::new();
    lens_table.insert(xf23_f2.lens_id.clone(), xf23_f2.clone());
    lens_table.insert(xf35_f14.lens_id.clone(), xf35_f14);
    lens_table.insert(xf90_f2_lm.lens_id.clone(), xf90_f2_lm);

    let caps = DeviceCaps {
        camera_id: "fuji_xt30iii".to_string(),
        body_serial: "SIM-FUJI_XT30III".to_string(),
        firmware_version: "1.00".to_string(),
        tier: TetherTier::Tier2LiveLoop,
        link: LinkKind::UsbPtp,
        phase_kind: PhaseSensorKind::MaskedPixel1D,
        cfa_kind: ColorFilterKind::XTrans6x6,
        pixel_pitch_um: 3.76,
        coc_crit_um: 7.5,
        active_width_px: 6240,
        active_height_px: 4160,
        lv_width_px: 1024,
        lv_height_px: 682,
        phase_rows: 16,
        phase_pairs_per_row: 448,
        phase_adc_clip: 61_440,
        nominal_phase_slope_px_per_step: 0.175,
        nominal_read_noise_e: 1.12,
        bench_timer_hz: 24_000_000,
        max_hotswap_bytes: 16 * 1024 * 1024,
        flags: CapabilityFlags {
            af_trigger: true,
            live_view_stream: true,
            raw_still_capture: true,
            ram_hot_swap: true,
            on_silicon_bench: true,
            hardware_watchdog: true,
            exact_step_control: true,
            raw_phase_stream: true,
            af_trace_stream: true,
            ab_controller_switch: true,
            has_imu: false,
            has_ibis: false,
            interchangeable_lens: true,
        },
        lens: default_lens,
    };
    let safety = SafetyLimits {
        profile_id: "fuji_xt30iii".to_string(),
        pos_min_steps: xf23_f2.pos_min_steps,
        pos_max_steps: xf23_f2.pos_max_steps,
        max_single_step_delta: xf23_f2.max_single_step_delta,
        min_velocity_sps: xf23_f2.min_velocity_sps,
        max_velocity_sps: xf23_f2.max_velocity_sps,
        cold_max_velocity_sps: xf23_f2.cold_max_velocity_sps,
        cold_temp_deci_c: 50,
        clamp_velocity: true,
        duty_window_ms: xf23_f2.duty_window_ms,
        max_duty_ms: xf23_f2.max_duty_ms,
        min_cooldown_ms: xf23_f2.min_cooldown_ms,
        reversal_settle_ms: xf23_f2.reversal_settle_ms,
        max_shutter_actuations: 0,
        min_battery_soc_pct: 20,
        max_temp_deci_c: 600,
        allow_flash_writes: false,
        max_hotswap_bytes: 16 * 1024 * 1024,
        max_hotswap_latency_us: 50_000,
        heartbeat_timeout_ms: 1_500,
        max_bracket_gyro_rad_s: 0.025, // tighter without IBIS
        expected_lens_id: xf23_f2.lens_id,
        lens_table,
    };
    CameraHilProfile {
        caps,
        safety,
        actuator_drive_mw: 900.0,
        settle_ms: 4.0,
        lv_frame_ms: 16.67,
        nominal_focus_shift_steps_per_stop: 0.42,
    }
}

fn h_fs12032_stop_profile(
    lens_id: &str,
    focal_length_mm: f64,
    min_f_number: f64,
    pos_max_steps: i32,
    um_per_step: f64,
    min_focus_distance_m: f64,
) -> LensSafetyProfile {
    // Stroke, open aperture, f/22 min aperture, and 0.20/0.30 m MFD are
    // verified from H-FS12032 v1.20; `um_per_step` is a thin-lens
    // `f^2 / (mfd - f) / stroke` estimate and `nominal_backlash_steps` /
    // velocity caps are conservative estimates refined by `identify_body`.
    LensSafetyProfile {
        lens_id: lens_id.to_string(),
        focal_length_mm,
        min_f_number,
        max_f_number: 22.0,
        um_per_step,
        actuator: ActuatorKind::Stepper,
        pos_min_steps: 0,
        pos_max_steps,
        max_single_step_delta: 512,
        min_velocity_sps: 40,
        max_velocity_sps: 2_400,
        cold_max_velocity_sps: 1_400,
        // Conservative 20% duty cap: stock Wi-Fi `getstate` exposes no die temp.
        duty_window_ms: 10_000,
        max_duty_ms: 2_000,
        min_cooldown_ms: 10,
        reversal_settle_ms: 15,
        nominal_backlash_steps: 6.0,
        has_ois: true,
        min_focus_distance_m: Some(min_focus_distance_m),
    }
}

fn build_panasonic_gm(profile_id: &str, body_serial: &str) -> CameraHilProfile {
    // 16.0 MP (4592x3448, 17.3x13.0 mm, 3.77 um) 4/3 Live MOS, pure CDAF
    // (0% PDAF, no DFD), no IBIS, interchangeable Micro Four Thirds mount,
    // paired with ringless H-FS12032 12-32 mm f/3.5-5.6 MEGA O.I.S.
    // Zero-flash Tier 0 stock Wi-Fi `cam.cgi` tether (VGA 640x480 ~30 fps).
    let z12 = h_fs12032_stop_profile(
        "panasonic_h_fs12032_12mm",
        12.0,
        3.50,
        H_FS12032_STROKE_MIN_STEPS,
        0.4879,
        H_FS12032_MFD_WIDE_M,
    );
    let z20 = h_fs12032_stop_profile(
        "panasonic_h_fs12032_20mm",
        20.0,
        4.67,
        2_704,
        0.8218,
        H_FS12032_MFD_WIDE_M,
    );
    let z21 = h_fs12032_stop_profile(
        "panasonic_h_fs12032_21mm",
        21.0,
        4.74,
        2_707,
        0.5839,
        H_FS12032_MFD_TELE_M,
    );
    let z32 = h_fs12032_stop_profile(
        "panasonic_h_fs12032_32mm",
        32.0,
        5.60,
        H_FS12032_STROKE_MAX_STEPS,
        1.0063,
        H_FS12032_MFD_TELE_M,
    );
    let default_lens = z12.to_attached_info();
    let mut lens_table = BTreeMap::new();
    for lp in [z12.clone(), z20, z21, z32] {
        lens_table.insert(lp.lens_id.clone(), lp);
    }

    let caps = DeviceCaps {
        camera_id: profile_id.to_string(),
        body_serial: body_serial.to_string(),
        firmware_version: "1.10".to_string(),
        tier: TetherTier::Tier0Stock,
        link: LinkKind::WifiStream,
        phase_kind: PhaseSensorKind::None,
        cfa_kind: ColorFilterKind::Bayer2x2,
        pixel_pitch_um: 3.77,
        coc_crit_um: 7.54,
        active_width_px: 4592,
        active_height_px: 3448,
        lv_width_px: 640,
        lv_height_px: 480,
        phase_rows: 0,
        phase_pairs_per_row: 0,
        phase_adc_clip: 0,
        nominal_phase_slope_px_per_step: 0.0,
        nominal_read_noise_e: 2.2, // physical estimate for 16 MP 4/3 Live MOS
        bench_timer_hz: 0,
        max_hotswap_bytes: 0,
        flags: CapabilityFlags {
            af_trigger: true,
            live_view_stream: true,
            raw_still_capture: true,
            ram_hot_swap: false,
            on_silicon_bench: false,
            hardware_watchdog: false,
            // Closed-loop relative `cam.cgi` stepping with `ok,<cur>,<max>` readback.
            exact_step_control: true,
            raw_phase_stream: false,
            af_trace_stream: false,
            ab_controller_switch: false,
            has_imu: false,
            has_ibis: false,
            interchangeable_lens: true,
        },
        lens: default_lens,
    };
    let safety = SafetyLimits {
        profile_id: profile_id.to_string(),
        pos_min_steps: z12.pos_min_steps,
        pos_max_steps: z12.pos_max_steps,
        max_single_step_delta: z12.max_single_step_delta,
        min_velocity_sps: z12.min_velocity_sps,
        max_velocity_sps: z12.max_velocity_sps,
        cold_max_velocity_sps: z12.cold_max_velocity_sps,
        cold_temp_deci_c: 50,
        clamp_velocity: true,
        duty_window_ms: z12.duty_window_ms,
        max_duty_ms: z12.max_duty_ms,
        min_cooldown_ms: z12.min_cooldown_ms,
        reversal_settle_ms: z12.reversal_settle_ms,
        max_shutter_actuations: 0,
        // 4.9 Wh DMW-BLH7 drains rapidly on continuous 2.4 GHz Wi-Fi.
        min_battery_soc_pct: 25,
        max_temp_deci_c: 550,
        allow_flash_writes: false,
        // Minimum valid schema bound; `caps.flags.ram_hot_swap == false` blocks all hot-swaps.
        max_hotswap_bytes: 1,
        max_hotswap_latency_us: 50_000,
        // Matches the 1-2 s `mode=getstate` Wi-Fi keepalive cadence.
        heartbeat_timeout_ms: 2_000,
        max_bracket_gyro_rad_s: 0.025,
        expected_lens_id: z12.lens_id,
        lens_table,
    };
    CameraHilProfile {
        caps,
        safety,
        actuator_drive_mw: 650.0,
        settle_ms: 6.0,
        lv_frame_ms: 33.33,
        nominal_focus_shift_steps_per_stop: 0.35,
    }
}

/// Cumulative audit counters maintained by [`GuardedTransport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SafetyAudit {
    pub steps_executed: u64,
    pub velocity_clamps: u64,
    pub rejected_commands: u64,
    pub auto_reverts: u64,
    pub shutter_actuations: u32,
    pub flash_writes_observed: u32,
    pub hot_swaps_completed: u32,
    pub max_hotswap_latency_us: u32,
    pub rolling_coil_ms: f64,
    pub total_coil_ms: f64,
    pub total_energy_mj: f64,
    pub calibration_generation: u32,
    pub active_lens_id: String,
    pub active_slot: ControllerSlot,
}

#[derive(Debug, Clone, Copy)]
struct DutyEvent {
    end_ts_ms: u64,
    coil_ms: f64,
}

/// Non-bypassable safety wrapper around any [`TetherTransport`].
///
/// Intentionally exposes **no** `&mut T` or `into_inner()` escape hatch,
/// enforces every [`SafetyLimits`] check before/after dispatching to `T`,
/// reverts to `Stock` on any thermal/battery/flash/heartbeat/disconnect fault,
/// and issues a best-effort `revert_to_stock()` in [`Drop`] whenever candidate
/// state or model/tune overrides were activated.
pub struct GuardedTransport<T: TetherTransport> {
    inner: T,
    limits: SafetyLimits,
    caps: DeviceCaps,
    duty_ring: VecDeque<DutyEvent>,
    last_move_end_ms: Option<u64>,
    last_move_dir: i8,
    last_heartbeat_ms: u64,
    dirty_non_stock: bool,
    audit: SafetyAudit,
}

impl<T: TetherTransport> GuardedTransport<T> {
    /// Validates `limits`, probes the device, pins/validates attached lens,
    /// establishes the initial heartbeat lease, and verifies baseline health.
    pub fn connect(mut inner: T, mut limits: SafetyLimits) -> Result<Self, TetherError> {
        limits.validate()?;
        let caps = inner.probe()?;
        if limits.expected_lens_id.is_empty() {
            if limits.lens_table.is_empty() {
                limits.expected_lens_id = caps.lens.lens_id.clone();
            } else if let Err(e) = limits.apply_registered_lens(&caps.lens.lens_id) {
                let _ = inner.revert_to_stock();
                return Err(e);
            }
        } else if caps.lens.lens_id != limits.expected_lens_id {
            let _ = inner.revert_to_stock();
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::LensMismatch,
                detail: format!(
                    "expected lens `{}`, device reports `{}`",
                    limits.expected_lens_id, caps.lens.lens_id
                ),
            });
        }
        // Intersect soft stops and max velocity with the lens's own hardware limits.
        limits.pos_min_steps = limits.pos_min_steps.max(caps.lens.pos_min_steps);
        limits.pos_max_steps = limits.pos_max_steps.min(caps.lens.pos_max_steps);
        limits.max_velocity_sps = limits.max_velocity_sps.min(caps.lens.max_velocity_sps);
        limits.cold_max_velocity_sps = limits
            .cold_max_velocity_sps
            .min(caps.lens.cold_max_velocity_sps)
            .min(limits.max_velocity_sps);
        if let Err(e) = limits.validate() {
            let _ = inner.revert_to_stock();
            return Err(e);
        }

        let health = match inner.heartbeat(limits.heartbeat_timeout_ms) {
            Ok(h) => h,
            Err(e) => {
                let _ = inner.revert_to_stock();
                return Err(e);
            }
        };
        let mut guarded = Self {
            inner,
            audit: SafetyAudit {
                steps_executed: 0,
                velocity_clamps: 0,
                rejected_commands: 0,
                auto_reverts: 0,
                shutter_actuations: health.shutter_actuations,
                flash_writes_observed: health.flash_write_count,
                hot_swaps_completed: 0,
                max_hotswap_latency_us: 0,
                rolling_coil_ms: 0.0,
                total_coil_ms: 0.0,
                total_energy_mj: 0.0,
                calibration_generation: 1,
                active_lens_id: caps.lens.lens_id.clone(),
                active_slot: health.active_slot,
            },
            last_heartbeat_ms: health.device_ts_ms,
            limits,
            caps,
            duty_ring: VecDeque::new(),
            last_move_end_ms: None,
            last_move_dir: 0,
            dirty_non_stock: health.active_slot == ControllerSlot::Candidate
                || health.model_generation > 0
                || health.tune_generation > 0,
        };
        guarded.check_health_or_revert(&health, false)?;
        Ok(guarded)
    }

    pub fn limits(&self) -> &SafetyLimits {
        &self.limits
    }

    pub fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    pub fn audit(&self) -> &SafetyAudit {
        &self.audit
    }

    /// Monotonic counter bumped whenever an interchangeable lens is re-acknowledged;
    /// invalidates any calibration stamped under an earlier lens.
    pub fn calibration_generation(&self) -> u32 {
        self.audit.calibration_generation
    }

    /// Explicitly acknowledges a lens swap on an interchangeable-lens camera,
    /// reverting to stock, re-probing `DeviceCaps`, loading the new lens's
    /// registered `SafetyLimits` (failing closed if unregistered), and bumping
    /// `calibration_generation`.
    pub fn acknowledge_lens_swap(&mut self) -> Result<&DeviceCaps, TetherError> {
        let _ = self.revert_to_stock();
        let new_caps = self.transport_call(|t| t.probe())?;
        if !new_caps.flags.interchangeable_lens {
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::LensMismatch,
                detail: format!(
                    "camera `{}` does not support interchangeable lenses",
                    new_caps.camera_id
                ),
            });
        }
        // Stage and validate updated limits on a clone before committing so any
        // validation error leaves `self.limits` untouched and consistent.
        let mut next_limits = self.limits.clone();
        next_limits.apply_registered_lens(&new_caps.lens.lens_id)?;
        next_limits.pos_min_steps = next_limits.pos_min_steps.max(new_caps.lens.pos_min_steps);
        next_limits.pos_max_steps = next_limits.pos_max_steps.min(new_caps.lens.pos_max_steps);
        next_limits.max_velocity_sps = next_limits
            .max_velocity_sps
            .min(new_caps.lens.max_velocity_sps);
        next_limits.cold_max_velocity_sps = next_limits
            .cold_max_velocity_sps
            .min(new_caps.lens.cold_max_velocity_sps)
            .min(next_limits.max_velocity_sps);
        next_limits.validate()?;

        let lens_changed = new_caps.lens.lens_id != self.audit.active_lens_id;
        self.limits = next_limits;
        if lens_changed {
            // Only reset rolling coil-duty accounting when a physically different lens
            // was mounted (prevents resetting the thermal/duty cap on the same actuator).
            self.audit.calibration_generation = self.audit.calibration_generation.saturating_add(1);
            self.audit.active_lens_id = new_caps.lens.lens_id.clone();
            self.duty_ring.clear();
            self.audit.rolling_coil_ms = 0.0;
            self.last_move_end_ms = None;
            self.last_move_dir = 0;
        }
        self.caps = new_caps;
        let _ = self.heartbeat()?;
        Ok(&self.caps)
    }

    /// Queries and verifies device health (checking heartbeat, thermal, battery,
    /// zero-flash, shutter budget, and attached-lens invariants).
    pub fn health(&mut self) -> Result<DeviceHealth, TetherError> {
        let h = self.transport_call(|t| t.health())?;
        self.check_health_or_revert(&h, true)?;
        Ok(h)
    }

    /// Refreshes the dead-man heartbeat lease.
    pub fn heartbeat(&mut self) -> Result<DeviceHealth, TetherError> {
        let ttl = self.limits.heartbeat_timeout_ms;
        let h = self.transport_call(|t| t.heartbeat(ttl))?;
        self.check_health_or_revert(&h, false)?;
        self.last_heartbeat_ms = h.device_ts_ms;
        Ok(h)
    }

    /// Keeps the heartbeat alive automatically when past 40% of `heartbeat_timeout_ms`,
    /// or aborts + reverts immediately if the lease already expired.
    fn preflight(&mut self) -> Result<DeviceHealth, TetherError> {
        let h = self.transport_call(|t| t.health())?;
        self.check_health_or_revert(&h, true)?;
        let elapsed = h.device_ts_ms.saturating_sub(self.last_heartbeat_ms);
        if elapsed * 5 >= u64::from(self.limits.heartbeat_timeout_ms) * 2 {
            let ttl = self.limits.heartbeat_timeout_ms;
            let refreshed = self.transport_call(|t| t.heartbeat(ttl))?;
            self.check_health_or_revert(&refreshed, false)?;
            self.last_heartbeat_ms = refreshed.device_ts_ms;
            return Ok(refreshed);
        }
        Ok(h)
    }

    /// Hardware-and-host-fenced absolute focus step command (Tier 2).
    pub fn step_to(
        &mut self,
        target_steps: i32,
        requested_velocity_sps: u32,
    ) -> Result<StepReceipt, TetherError> {
        if !self.caps.flags.exact_step_control {
            self.audit.rejected_commands += 1;
            return Err(TetherError::UnsupportedCapability {
                op: "step_to",
                required: TetherTier::Tier2LiveLoop,
                actual: self.caps.tier,
            });
        }
        let h = self.preflight()?;

        if target_steps < self.limits.pos_min_steps || target_steps > self.limits.pos_max_steps {
            self.audit.rejected_commands += 1;
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::SoftStopOutOfRange,
                detail: format!(
                    "target {target_steps} outside soft stops [{}, {}]",
                    self.limits.pos_min_steps, self.limits.pos_max_steps
                ),
            });
        }

        let delta = i64::from(target_steps) - i64::from(h.position_steps);
        let abs_delta = delta.unsigned_abs();
        if abs_delta > u64::from(self.limits.max_single_step_delta) {
            self.audit.rejected_commands += 1;
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::StepDeltaExceeded,
                detail: format!(
                    "step delta {abs_delta} exceeds max_single_step_delta {}",
                    self.limits.max_single_step_delta
                ),
            });
        }

        if requested_velocity_sps < self.limits.min_velocity_sps {
            self.audit.rejected_commands += 1;
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::VelocityOutOfRange,
                detail: format!(
                    "velocity {requested_velocity_sps} sps < min_velocity_sps {}",
                    self.limits.min_velocity_sps
                ),
            });
        }

        let is_cold = h.temp_deci_c <= self.limits.cold_temp_deci_c;
        let max_sps = self.limits.max_velocity_for_temp(h.temp_deci_c);
        let applied_sps = if requested_velocity_sps > max_sps {
            if self.limits.clamp_velocity {
                self.audit.velocity_clamps += 1;
                max_sps
            } else {
                self.audit.rejected_commands += 1;
                return Err(TetherError::SafetyViolation {
                    kind: if is_cold {
                        SafetyViolationKind::ColdVelocityExceeded
                    } else {
                        SafetyViolationKind::VelocityOutOfRange
                    },
                    detail: format!(
                        "velocity {requested_velocity_sps} sps > limit {max_sps} sps at {:.1} C",
                        f64::from(h.temp_deci_c) * 0.1
                    ),
                });
            }
        } else {
            requested_velocity_sps
        };

        let next_dir: i8 = if delta > 0 {
            1
        } else if delta < 0 {
            -1
        } else {
            0
        };
        if next_dir != 0 {
            if let Some(prev_end) = self.last_move_end_ms {
                let is_reversal = self.last_move_dir != 0 && next_dir != self.last_move_dir;
                let required_gap = if is_reversal {
                    u64::from(
                        self.limits
                            .min_cooldown_ms
                            .max(self.limits.reversal_settle_ms),
                    )
                } else {
                    u64::from(self.limits.min_cooldown_ms)
                };
                let gap = h.device_ts_ms.saturating_sub(prev_end);
                if gap < required_gap {
                    self.audit.rejected_commands += 1;
                    return Err(TetherError::SafetyViolation {
                        kind: SafetyViolationKind::CooldownNotElapsed,
                        detail: format!(
                            "inter-move gap {gap} ms < required {required_gap} ms (reversal={is_reversal})"
                        ),
                    });
                }
            }
        }

        let mut predicted_coil_ms = 0.0_f64;
        if next_dir != 0 {
            // Predict energized coil duration and enforce rolling window cap BEFORE driving.
            let predicted_ms = (abs_delta as f64 / f64::from(applied_sps)) * 1_000.0
                + f64::from(self.limits.reversal_settle_ms);
            predicted_coil_ms = predicted_ms;
            self.prune_duty(h.device_ts_ms);
            let rolling: f64 = self.duty_ring.iter().map(|e| e.coil_ms).sum();
            if rolling + predicted_ms > f64::from(self.limits.max_duty_ms) {
                self.audit.rejected_commands += 1;
                return Err(TetherError::SafetyViolation {
                    kind: SafetyViolationKind::CoilDutyExceeded,
                    detail: format!(
                        "rolling coil duty {:.1} ms + predicted {:.1} ms > cap {} ms / {} ms window",
                        rolling, predicted_ms, self.limits.max_duty_ms, self.limits.duty_window_ms
                    ),
                });
            }
        }

        let receipt = self.transport_call(|t| t.step_to(target_steps, applied_sps))?;
        let charged_ms = if receipt.drive_ms.is_finite() && receipt.drive_ms >= 0.0 {
            receipt.drive_ms.max(predicted_coil_ms)
        } else {
            predicted_coil_ms
        };
        if next_dir != 0 || charged_ms > 0.0 {
            let end_ts = receipt.device_ts_ms.max(h.device_ts_ms);
            self.prune_duty(end_ts);
            if charged_ms > 0.0 {
                self.duty_ring.push_back(DutyEvent {
                    end_ts_ms: end_ts,
                    coil_ms: charged_ms,
                });
            }
            self.last_move_end_ms = Some(end_ts);
            let eff_dir = if receipt.direction != 0 {
                receipt.direction
            } else {
                next_dir
            };
            if eff_dir != 0 {
                self.last_move_dir = eff_dir;
            }
            self.audit.total_coil_ms += charged_ms;
            self.audit.rolling_coil_ms = self.duty_ring.iter().map(|e| e.coil_ms).sum();
        }
        if receipt.energy_mj.is_finite() && receipt.energy_mj > 0.0 {
            self.audit.total_energy_mj += receipt.energy_mj;
        }
        self.audit.steps_executed += 1;
        Ok(receipt)
    }

    /// Moves monotonically to `target_steps` in sub-moves of at most
    /// `limits.max_single_step_delta` (respecting soft stops, velocity/cold derate,
    /// inter-move cooldown, rolling coil-duty cap, and automatic heartbeat refresh).
    pub fn step_to_chunked(
        &mut self,
        target_steps: i32,
        requested_velocity_sps: u32,
    ) -> Result<StepReceipt, TetherError> {
        if target_steps < self.limits.pos_min_steps || target_steps > self.limits.pos_max_steps {
            return self.step_to(target_steps, requested_velocity_sps);
        }
        let max_chunk = i64::from(self.limits.max_single_step_delta.max(1));
        let mut h = self.heartbeat()?;
        let delta_total = i64::from(target_steps) - i64::from(h.position_steps);
        if delta_total == 0 {
            return self.step_to(target_steps, requested_velocity_sps);
        }
        let mut cur = h.position_steps;
        let mut cur_ts = h.device_ts_ms;
        let mut last_rcpt: Option<StepReceipt> = None;
        while cur != target_steps {
            let rem = i64::from(target_steps) - i64::from(cur);
            let step = rem.clamp(-max_chunk, max_chunk);
            let next = (i64::from(cur) + step) as i32;
            // On live real-time transports (where `device_ts_ms` advances with real hardware
            // time rather than discrete simulation steps), wait out any remaining inter-move
            // cooldown or reversal-settle gap (`<= 12 ms`); on `SimTransport` this is a no-op.
            if let Some(prev_end) = self.last_move_end_ms {
                let next_dir: i8 = if step > 0 { 1 } else { -1 };
                let is_rev = self.last_move_dir != 0 && next_dir != self.last_move_dir;
                let req_gap = if is_rev {
                    u64::from(
                        self.limits
                            .min_cooldown_ms
                            .max(self.limits.reversal_settle_ms),
                    )
                } else {
                    u64::from(self.limits.min_cooldown_ms)
                };
                let have = cur_ts.saturating_sub(prev_end);
                if have < req_gap {
                    std::thread::sleep(std::time::Duration::from_millis(
                        (req_gap - have).saturating_add(1).min(250),
                    ));
                }
            }
            let rcpt = self.step_to(next, requested_velocity_sps)?;
            cur_ts = rcpt.device_ts_ms;
            // Refresh lease proactively between slew chunks so bounded multi-chunk travel
            // stays within `heartbeat_timeout_ms` while stalled callers still expire.
            if rcpt.device_ts_ms.saturating_sub(self.last_heartbeat_ms)
                >= u64::from(self.limits.heartbeat_timeout_ms) / 3
            {
                h = self.heartbeat()?;
                cur_ts = h.device_ts_ms;
            }
            if rcpt.final_pos_steps == cur && next != cur {
                return Err(TetherError::Protocol(format!(
                    "step_to_chunked made zero progress from {cur} toward {next}"
                )));
            }
            cur = rcpt.final_pos_steps;
            last_rcpt = Some(rcpt);
        }
        match last_rcpt {
            Some(r) => Ok(r),
            None => self.step_to(target_steps, requested_velocity_sps),
        }
    }

    /// Sets optical aperture within attached lens `[min_f_number, max_f_number]`.
    pub fn set_aperture(&mut self, f_number: f64) -> Result<f64, TetherError> {
        if !f_number.is_finite()
            || f_number < self.caps.lens.min_f_number - 1e-6
            || f_number > self.caps.lens.max_f_number + 1e-6
        {
            self.audit.rejected_commands += 1;
            return Err(TetherError::InvalidArgument(format!(
                "f/{f_number:.2} outside lens range [f/{:.2}, f/{:.2}]",
                self.caps.lens.min_f_number, self.caps.lens.max_f_number
            )));
        }
        let _ = self.preflight()?;
        let clamped = f_number.clamp(self.caps.lens.min_f_number, self.caps.lens.max_f_number);
        self.transport_call(|t| t.set_aperture(clamped))
    }

    /// Captures a 0-shutter-wear electronic live-view (+ optional raw phase + trace) snapshot.
    pub fn capture_snapshot(&mut self) -> Result<LiveSnapshot, TetherError> {
        if !self.caps.flags.live_view_stream {
            self.audit.rejected_commands += 1;
            return Err(TetherError::UnsupportedCapability {
                op: "capture_snapshot",
                required: TetherTier::Tier0Stock,
                actual: self.caps.tier,
            });
        }
        let _ = self.preflight()?;
        let snap = self.transport_call(|t| t.capture_snapshot())?;
        if let Some(trace) = &snap.trace {
            let actual = crc32fast::hash(&trace.payload);
            if actual != trace.crc32 {
                self.audit.rejected_commands += 1;
                return Err(TetherError::CrcMismatch {
                    expected: trace.crc32,
                    actual,
                });
            }
        }
        Ok(snap)
    }

    /// Captures a still RAW + EXIF/MakerNote anchor, gated strictly by
    /// `limits.max_shutter_actuations` (`0` by default — fails closed before firing!).
    pub fn capture_raw_still(&mut self) -> Result<RawStillAnchor, TetherError> {
        if !self.caps.flags.raw_still_capture {
            self.audit.rejected_commands += 1;
            return Err(TetherError::UnsupportedCapability {
                op: "capture_raw_still",
                required: TetherTier::Tier0Stock,
                actual: self.caps.tier,
            });
        }
        let h = self.preflight()?;
        let used = self.audit.shutter_actuations.max(h.shutter_actuations);
        if used >= self.limits.max_shutter_actuations {
            self.audit.rejected_commands += 1;
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::ShutterBudgetExceeded,
                detail: format!(
                    "mechanical shutter budget exhausted ({used}/{}); default is 0-wear electronic LV",
                    self.limits.max_shutter_actuations
                ),
            });
        }
        let raw = self.transport_call(|t| t.capture_raw_still())?;
        if raw.shutter_actuated {
            self.audit.shutter_actuations = used.saturating_add(1);
        }
        Ok(raw)
    }

    /// Validates payload size and IEEE CRC-32, performs atomic RAM hot-swap (Tier 1/2),
    /// and verifies `flash_writes == 0` and `swap_latency_us <= max_hotswap_latency_us`
    /// (reverting to stock immediately on breach).
    pub fn hot_swap(&mut self, payload: &HotSwapPayload) -> Result<HotSwapReceipt, TetherError> {
        if !self.caps.flags.ram_hot_swap {
            self.audit.rejected_commands += 1;
            return Err(TetherError::UnsupportedCapability {
                op: "hot_swap",
                required: TetherTier::Tier1RamAgent,
                actual: self.caps.tier,
            });
        }
        if payload.data.is_empty() || payload.data.len() > self.limits.max_hotswap_bytes {
            self.audit.rejected_commands += 1;
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::HotSwapTooLarge,
                detail: format!(
                    "payload size {} B outside 1..={} B",
                    payload.data.len(),
                    self.limits.max_hotswap_bytes
                ),
            });
        }
        let computed = crc32fast::hash(&payload.data);
        if computed != payload.crc32 {
            self.audit.rejected_commands += 1;
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::BadPayloadCrc,
                detail: format!(
                    "payload CRC 0x{:08x} != computed 0x{computed:08x}",
                    payload.crc32
                ),
            });
        }
        let _ = self.preflight()?;
        let receipt = self.transport_call(|t| t.hot_swap(payload))?;
        self.dirty_non_stock = true;
        if receipt.flash_writes != 0 {
            self.audit.flash_writes_observed =
                self.audit.flash_writes_observed.max(receipt.flash_writes);
            self.force_revert();
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::FlashWriteForbidden,
                detail: format!(
                    "hot_swap reported {} persistent flash writes (must be 0)",
                    receipt.flash_writes
                ),
            });
        }
        if receipt.verified_crc32 != computed {
            self.force_revert();
            return Err(TetherError::CrcMismatch {
                expected: computed,
                actual: receipt.verified_crc32,
            });
        }
        if receipt.swap_latency_us > self.limits.max_hotswap_latency_us {
            self.force_revert();
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::HotSwapLatencyExceeded,
                detail: format!(
                    "hot_swap took {} us > limit {} us",
                    receipt.swap_latency_us, self.limits.max_hotswap_latency_us
                ),
            });
        }
        self.audit.hot_swaps_completed += 1;
        self.audit.max_hotswap_latency_us = self
            .audit
            .max_hotswap_latency_us
            .max(receipt.swap_latency_us);
        Ok(receipt)
    }

    /// Runs an on-silicon hardware-timer inference benchmark (Tier 1/2).
    pub fn bench_model(&mut self, req: &BenchRequest) -> Result<BenchReceipt, TetherError> {
        if !self.caps.flags.on_silicon_bench {
            self.audit.rejected_commands += 1;
            return Err(TetherError::UnsupportedCapability {
                op: "bench_model",
                required: TetherTier::Tier1RamAgent,
                actual: self.caps.tier,
            });
        }
        if req.measure_iters == 0 {
            self.audit.rejected_commands += 1;
            return Err(TetherError::InvalidArgument(
                "measure_iters must be >= 1".to_string(),
            ));
        }
        let _ = self.preflight()?;
        self.transport_call(|t| t.bench_model(req))
    }

    /// Switches per-trial closed-loop controller between `Stock` and `Candidate` (Tier 2).
    pub fn set_controller_slot(
        &mut self,
        slot: ControllerSlot,
    ) -> Result<ControllerSlot, TetherError> {
        if slot == ControllerSlot::Candidate && !self.caps.flags.ab_controller_switch {
            self.audit.rejected_commands += 1;
            return Err(TetherError::UnsupportedCapability {
                op: "set_controller_slot(candidate)",
                required: TetherTier::Tier2LiveLoop,
                actual: self.caps.tier,
            });
        }
        let _ = self.preflight()?;
        let applied = self.transport_call(|t| t.set_controller_slot(slot))?;
        self.audit.active_slot = applied;
        if applied == ControllerSlot::Candidate {
            self.dirty_non_stock = true;
        }
        Ok(applied)
    }

    /// Executes one safety-gated closed-loop AF lock trial.
    pub fn run_af_trial(&mut self, req: &TrialRequest) -> Result<TrialOutcome, TetherError> {
        if !self.caps.flags.af_trigger {
            self.audit.rejected_commands += 1;
            return Err(TetherError::UnsupportedCapability {
                op: "run_af_trial",
                required: TetherTier::Tier0Stock,
                actual: self.caps.tier,
            });
        }
        if req.initial_pos_steps < self.limits.pos_min_steps
            || req.initial_pos_steps > self.limits.pos_max_steps
        {
            self.audit.rejected_commands += 1;
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::SoftStopOutOfRange,
                detail: format!(
                    "trial initial_pos {} outside [{}, {}]",
                    req.initial_pos_steps, self.limits.pos_min_steps, self.limits.pos_max_steps
                ),
            });
        }
        if !(0.0..=1.0).contains(&req.roi_x_norm) || !(0.0..=1.0).contains(&req.roi_y_norm) {
            self.audit.rejected_commands += 1;
            return Err(TetherError::InvalidArgument(
                "trial roi_x_norm and roi_y_norm must lie in [0.0, 1.0]".to_string(),
            ));
        }
        let h = self.preflight()?;
        if req.capture_raw_still {
            let used = self.audit.shutter_actuations.max(h.shutter_actuations);
            if used >= self.limits.max_shutter_actuations {
                self.audit.rejected_commands += 1;
                return Err(TetherError::SafetyViolation {
                    kind: SafetyViolationKind::ShutterBudgetExceeded,
                    detail: format!(
                        "trial requested raw still but shutter budget is {used}/{}",
                        self.limits.max_shutter_actuations
                    ),
                });
            }
        }
        self.prune_duty(h.device_ts_ms);
        let rolling: f64 = self.duty_ring.iter().map(|e| e.coil_ms).sum();
        if rolling >= f64::from(self.limits.max_duty_ms) {
            self.audit.rejected_commands += 1;
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::CoilDutyExceeded,
                detail: format!(
                    "rolling coil duty {:.1} ms >= cap {} ms before trial",
                    rolling, self.limits.max_duty_ms
                ),
            });
        }

        let outcome = self.transport_call(|t| t.run_af_trial(req))?;
        let post = self.transport_call(|t| t.health())?;
        if outcome.active_coil_ms > 0.0 {
            let lock_end_ms = h
                .device_ts_ms
                .saturating_add(outcome.lock_latency_ms.max(0.0).ceil() as u64)
                .min(post.device_ts_ms);
            self.prune_duty(post.device_ts_ms);
            self.duty_ring.push_back(DutyEvent {
                end_ts_ms: lock_end_ms,
                coil_ms: outcome.active_coil_ms,
            });
            self.last_move_end_ms = Some(lock_end_ms);
            self.audit.total_coil_ms += outcome.active_coil_ms;
            self.audit.rolling_coil_ms = self.duty_ring.iter().map(|e| e.coil_ms).sum();
        }
        self.audit.total_energy_mj += outcome.energy_mj.max(0.0);
        if outcome.shutter_used {
            self.audit.shutter_actuations = self.audit.shutter_actuations.saturating_add(1);
        }
        self.check_health_or_revert(&post, false)?;
        // Refresh lease after potentially multi-frame AF trial and validate health.
        let ttl = self.limits.heartbeat_timeout_ms;
        let hb = self.transport_call(|t| t.heartbeat(ttl))?;
        self.last_heartbeat_ms = hb.device_ts_ms;
        self.check_health_or_revert(&hb, false)?;
        Ok(outcome)
    }

    /// Explicitly restores stock controller, unloads RAM overrides, and stops motion.
    pub fn revert_to_stock(&mut self) -> Result<DeviceHealth, TetherError> {
        let h = self.inner.revert_to_stock()?;
        self.dirty_non_stock = false;
        self.audit.active_slot = ControllerSlot::Stock;
        self.last_heartbeat_ms = h.device_ts_ms;
        if h.flash_write_count != 0 {
            self.audit.flash_writes_observed = h.flash_write_count;
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::FlashWriteForbidden,
                detail: format!(
                    "device reported {} flash writes during revert",
                    h.flash_write_count
                ),
            });
        }
        Ok(h)
    }

    fn transport_call<R>(
        &mut self,
        f: impl FnOnce(&mut T) -> Result<R, TetherError>,
    ) -> Result<R, TetherError> {
        match f(&mut self.inner) {
            Ok(v) => Ok(v),
            Err(err) => {
                if matches!(
                    err,
                    TetherError::Io(_)
                        | TetherError::Protocol(_)
                        | TetherError::Disconnected(_)
                        | TetherError::HeartbeatExpired { .. }
                        | TetherError::CrcMismatch { .. }
                        | TetherError::SafetyViolation { .. }
                        | TetherError::LensChanged { .. }
                ) {
                    self.force_revert();
                }
                Err(err)
            }
        }
    }

    fn check_health_or_revert(
        &mut self,
        h: &DeviceHealth,
        check_heartbeat: bool,
    ) -> Result<(), TetherError> {
        self.audit.flash_writes_observed =
            self.audit.flash_writes_observed.max(h.flash_write_count);
        self.audit.shutter_actuations = self.audit.shutter_actuations.max(h.shutter_actuations);
        self.audit.active_slot = h.active_slot;

        if h.flash_write_count != 0 {
            self.force_revert();
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::FlashWriteForbidden,
                detail: format!(
                    "observed {} persistent flash writes (hard invariant: 0)",
                    h.flash_write_count
                ),
            });
        }
        if h.attached_lens_id != self.limits.expected_lens_id {
            self.audit.calibration_generation = self.audit.calibration_generation.saturating_add(1);
            self.force_revert();
            return Err(TetherError::LensChanged {
                expected: self.limits.expected_lens_id.clone(),
                actual: h.attached_lens_id.clone(),
            });
        }
        if h.battery_soc_pct < self.limits.min_battery_soc_pct {
            self.force_revert();
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::BatteryTooLow,
                detail: format!(
                    "battery {}% < floor {}%",
                    h.battery_soc_pct, self.limits.min_battery_soc_pct
                ),
            });
        }
        if h.temp_deci_c >= self.limits.max_temp_deci_c {
            self.force_revert();
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::ThermalAbort,
                detail: format!(
                    "temperature {:.1} C >= ceiling {:.1} C",
                    f64::from(h.temp_deci_c) * 0.1,
                    f64::from(self.limits.max_temp_deci_c) * 0.1
                ),
            });
        }
        if check_heartbeat {
            let elapsed = h.device_ts_ms.saturating_sub(self.last_heartbeat_ms);
            if elapsed > u64::from(self.limits.heartbeat_timeout_ms) {
                self.force_revert();
                return Err(TetherError::HeartbeatExpired {
                    elapsed_ms: elapsed,
                    limit_ms: u64::from(self.limits.heartbeat_timeout_ms),
                });
            }
        }
        if h.shutter_actuations > self.limits.max_shutter_actuations {
            self.force_revert();
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::ShutterBudgetExceeded,
                detail: format!(
                    "device shutter count {} exceeds budget {}",
                    h.shutter_actuations, self.limits.max_shutter_actuations
                ),
            });
        }
        Ok(())
    }

    fn force_revert(&mut self) {
        self.audit.rejected_commands += 1;
        self.audit.auto_reverts += 1;
        if let Ok(h) = self.inner.revert_to_stock() {
            self.audit.flash_writes_observed =
                self.audit.flash_writes_observed.max(h.flash_write_count);
            self.audit.active_slot = h.active_slot;
            if h.active_slot == ControllerSlot::Stock
                && h.model_generation == 0
                && h.tune_generation == 0
            {
                self.dirty_non_stock = false;
            }
        }
    }

    fn prune_duty(&mut self, now_ms: u64) {
        let win = u64::from(self.limits.duty_window_ms);
        while let Some(front) = self.duty_ring.front() {
            if now_ms.saturating_sub(front.end_ts_ms) > win {
                let _ = self.duty_ring.pop_front();
            } else {
                break;
            }
        }
    }
}

impl GuardedTransport<crate::sim::SimTransport> {
    /// Updates the external simulated target scene (never bypasses actuator guards).
    pub fn sim_set_scene(&mut self, scene: crate::sim::SimScene) {
        self.inner.set_scene(scene);
    }

    /// Selects a pre-built simulated target scene by index.
    pub fn sim_select_scene(&mut self, index: usize) -> crate::sim::SimScene {
        self.inner.select_scene_index(index)
    }

    /// Injects ambient/barrel temperature (`0.1 C`) on the simulated body.
    pub fn sim_set_temperature_deci_c(&mut self, temp_deci_c: i16) {
        self.inner.set_temperature_deci_c(temp_deci_c);
    }

    /// Injects battery state-of-charge (`%`) on the simulated body.
    pub fn sim_set_battery_soc_pct(&mut self, soc_pct: u8) {
        self.inner.set_battery_soc_pct(soc_pct);
    }

    /// Advances simulated monotonic wall clock without driving the actuator.
    pub fn sim_advance_clock_ms(&mut self, delta_ms: u64) {
        self.inner.advance_clock_ms(delta_ms);
    }

    /// Sets simulated transport/hardware fault-injection knobs for safety testing.
    pub fn sim_set_faults(&mut self, faults: crate::sim::SimFaults) {
        self.inner.faults = faults;
    }

    /// Simulates a physical bayonet lens swap on the simulated body.
    pub fn sim_mount_lens(&mut self, lens: AttachedLensInfo, tolerance: crate::sim::BodyTolerance) {
        self.inner.mount_lens(lens, tolerance);
    }

    /// Inspects the simulated device's actual active controller slot (read-only oracle).
    pub const fn sim_active_slot(&self) -> ControllerSlot {
        self.inner.active_slot()
    }
}

impl<T: TetherTransport> Drop for GuardedTransport<T> {
    fn drop(&mut self) {
        if self.dirty_non_stock || self.audit.active_slot == ControllerSlot::Candidate {
            let _ = self.inner.revert_to_stock();
            self.dirty_non_stock = false;
            self.audit.active_slot = ControllerSlot::Stock;
        }
    }
}

fn parse_actuator(s: &str) -> Result<ActuatorKind, TetherError> {
    match s {
        "stepper" => Ok(ActuatorKind::Stepper),
        "vcm" => Ok(ActuatorKind::Vcm),
        "linear" => Ok(ActuatorKind::Linear),
        "piezo" => Ok(ActuatorKind::Piezo),
        other => Err(cfg_err(&format!("unknown actuator `{other}`"))),
    }
}

fn toml_err(e: TomlError) -> TetherError {
    cfg_err(&e.to_string())
}

fn cfg_err(msg: &str) -> TetherError {
    TetherError::SafetyViolation {
        kind: SafetyViolationKind::ConfigInvalid,
        detail: msg.to_string(),
    }
}
