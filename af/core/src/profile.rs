//! Camera-agnostic `#![no_std]` physical hardware model ([`CameraProfile`]),
//! typed unit-explicit optical/sensor/phase/actuator/IMU/compute sub-specs,
//! composable interchangeable-lens attachment, and Pareto [`OperatingMode`].
//!
//! Zero dependency on `std`, `alloc`, `toml`, `fw/`, or `sim/`.

#[cfg(not(feature = "std"))]
use crate::math::FloatExt;
use core::fmt;
use core::str;
use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Maximum UTF-8 byte length of a [`ProfileStr`] identifier or display name.
pub const PROFILE_STR_MAX_BYTES: usize = 64;
/// Number of frame-rate rows in [`ContrastScanSpec`].
pub const CONTRAST_SCAN_TIERS: usize = 6;
/// Number of velocity-ramp entries in [`ActuatorSpec::ramp_table`].
pub const ACTUATOR_RAMP_STAGES: usize = 4;
/// Ideal semicircular L/R split-pupil centroid base-length ratio `4 / (3 * pi)`.
pub const SEMICIRCULAR_BASE_LENGTH_RATIO: f64 = 4.0 / (3.0 * core::f64::consts::PI);

/// Fixed-capacity inline UTF-8 string usable in both `const` `#![no_std]` profiles
/// and `serde` (TOML / JSON) serialization without `alloc`.
#[derive(Clone, Copy, Eq)]
pub struct ProfileStr {
    buf: [u8; PROFILE_STR_MAX_BYTES],
    len: u8,
}

impl ProfileStr {
    /// Constructs a [`ProfileStr`] at compile time; panics at compile time if
    /// `s.len() > PROFILE_STR_MAX_BYTES`.
    pub const fn new(s: &str) -> Self {
        let bytes = s.as_bytes();
        assert!(bytes.len() <= PROFILE_STR_MAX_BYTES);
        let mut buf = [0u8; PROFILE_STR_MAX_BYTES];
        let mut i = 0usize;
        while i < bytes.len() {
            buf[i] = bytes[i];
            i += 1;
        }
        Self {
            buf,
            len: bytes.len() as u8,
        }
    }

    /// Fallible constructor rejecting strings longer than [`PROFILE_STR_MAX_BYTES`].
    pub fn try_from_str(s: &str) -> Result<Self, ProfileError> {
        let bytes = s.as_bytes();
        if bytes.len() > PROFILE_STR_MAX_BYTES {
            return Err(ProfileError::StringTooLong {
                len: bytes.len(),
                max: PROFILE_STR_MAX_BYTES,
            });
        }
        let mut buf = [0u8; PROFILE_STR_MAX_BYTES];
        buf[..bytes.len()].copy_from_slice(bytes);
        Ok(Self {
            buf,
            len: bytes.len() as u8,
        })
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        let n = (self.len as usize).min(PROFILE_STR_MAX_BYTES);
        let Ok(s) = str::from_utf8(&self.buf[..n]) else {
            return "";
        };
        s
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl PartialEq for ProfileStr {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl core::hash::Hash for ProfileStr {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.as_str().hash(state);
    }
}

impl PartialEq<&str> for ProfileStr {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl fmt::Debug for ProfileStr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

impl fmt::Display for ProfileStr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for ProfileStr {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ProfileStr {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ProfileStrVisitor;
        impl Visitor<'_> for ProfileStrVisitor {
            type Value = ProfileStr;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "a UTF-8 string of at most {PROFILE_STR_MAX_BYTES} bytes")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                ProfileStr::try_from_str(v).map_err(E::custom)
            }
        }
        deserializer.deserialize_str(ProfileStrVisitor)
    }
}

/// Deterministic non-zero 32-bit FNV-1a camera identifier derived from `id`
/// (used in `AFNN` container headers; `0` is reserved for camera-agnostic models).
pub const fn camera_id_hash(id: &str) -> u32 {
    let bytes = id.as_bytes();
    let mut h: u32 = 0x811c_9dc5;
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= bytes[i] as u32;
        h = h.wrapping_mul(0x0100_0193);
        i += 1;
    }
    if h == 0 {
        1
    } else {
        h
    }
}

/// Typed validation failure for [`CameraProfile`] and its sub-specs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileError {
    EmptyField(&'static str),
    InvalidIdentifier,
    StringTooLong { len: usize, max: usize },
    InvalidLens(&'static str),
    InvalidSensor(&'static str),
    InvalidPhaseDetect(&'static str),
    InvalidActuator(&'static str),
    InvalidImu(&'static str),
    InvalidCompute(&'static str),
    InvalidBody(&'static str),
    InvalidContrastScan(&'static str),
    FixedLensBodyCannotSwapLens,
    LensIsNotZoom,
    ZoomOutOfRange,
}

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyField(name) => write!(f, "profile field `{name}` must not be empty"),
            Self::InvalidIdentifier => {
                write!(f, "profile `id` must contain only `[a-z0-9_-]`")
            }
            Self::StringTooLong { len, max } => {
                write!(f, "profile string length {len} exceeds {max} bytes")
            }
            Self::InvalidLens(msg) => write!(f, "invalid LensSpec: {msg}"),
            Self::InvalidSensor(msg) => write!(f, "invalid SensorSpec: {msg}"),
            Self::InvalidPhaseDetect(msg) => write!(f, "invalid PhaseDetectSpec: {msg}"),
            Self::InvalidActuator(msg) => write!(f, "invalid ActuatorSpec: {msg}"),
            Self::InvalidImu(msg) => write!(f, "invalid ImuSpec: {msg}"),
            Self::InvalidCompute(msg) => write!(f, "invalid ComputeEnvelope: {msg}"),
            Self::InvalidBody(msg) => write!(f, "invalid BodySpec: {msg}"),
            Self::InvalidContrastScan(msg) => write!(f, "invalid ContrastScanSpec: {msg}"),
            Self::FixedLensBodyCannotSwapLens => {
                write!(
                    f,
                    "cannot attach an interchangeable lens to a fixed-lens body"
                )
            }
            Self::LensIsNotZoom => write!(f, "lens has a fixed prime focal length (no zoom range)"),
            Self::ZoomOutOfRange => write!(
                f,
                "requested zoom focal_length_mm is outside focal_range_mm"
            ),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for ProfileError {}

/// Lens-to-body mechanical mount topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MountKind {
    /// Permanently integrated lens + body (e.g. Ricoh GR III/IIIx/IV, Fujifilm X100VI).
    Fixed,
    /// Interchangeable lens mount (e.g. Fujifilm X-mount X-T30 III, full-frame mirrorless).
    Interchangeable,
}

/// Primary still-capture shutter mechanism.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShutterKind {
    /// In-lens leaf shutter.
    Leaf,
    /// Focal-plane mechanical/EFCS curtain shutter.
    FocalPlane,
    /// Rolling or global electronic shutter only.
    Electronic,
}

/// Optical/sensor image stabilization mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stabilization {
    /// Unstabilized (e.g. Fujifilm X-T30 III with unstabilized prime).
    None,
    /// In-body sensor-shift image stabilization (IBIS).
    Ibis,
    /// In-lens optical image stabilization (OIS, e.g. XC 15-45mm f/3.5-5.6 OIS PZ on X-T30 III).
    LensOis,
    /// Coordinated IBIS + lens OIS.
    #[serde(rename = "ibis_plus_ois")]
    CoordinatedIbisOis,
}

/// Optical focus-group architecture inside a [`LensSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FocusMechanism {
    /// Entire optical cell translates together (compact primes like X100VI 23mm f/2 II).
    UnitFocus,
    /// Lightweight internal group moves within a fixed barrel (e.g. XF 23mm f/2 R WR).
    InternalFocus,
    /// Multi-group coordinated floating focus (fast large-aperture primes).
    FloatingGroup,
}

/// Sensor color-filter-array (CFA) mosaic geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CfaPattern {
    /// Standard 2x2 Bayer mosaic (50% green, 25% red, 25% blue).
    #[serde(rename = "bayer_2x2")]
    Bayer2x2,
    /// Aperiodic 6x6 X-Trans mosaic (20/36 = 55.6% green, 8/36 red, 8/36 blue; e.g. Fujifilm X).
    #[serde(rename = "xtrans_6x6")]
    XTrans6x6,
    /// 4x4 Quad-Bayer binned/remosaic color filter array (50% green).
    #[serde(rename = "quad_bayer_4x4")]
    QuadBayer4x4,
    /// Panchromatic monochrome sensor without color filter array.
    Monochrome,
}

impl CfaPattern {
    /// Fraction of photosites contributing primary luminance/green sampling.
    pub const fn luma_site_fraction(self) -> f64 {
        match self {
            Self::Bayer2x2 | Self::QuadBayer4x4 => 0.5,
            Self::XTrans6x6 => 20.0 / 36.0,
            Self::Monochrome => 1.0,
        }
    }
}

/// Focus actuator physical drive technology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActuatorKind {
    /// Leadscrew stepping motor (STM; discrete pulses, non-trivial gear/nut backlash).
    Stepper,
    /// Voice-coil motor (VCM; continuous Lorentz force, near-zero backlash, non-zero hold power).
    Vcm,
    /// Direct-drive linear magnetic motor (near-zero backlash, high slew rate).
    Linear,
    /// Ultrasonic / piezoelectric actuator (USM/SWM/XD piezo; fast, zero hold power, minimal lash).
    Piezo,
}

/// One stage of a stepping/drive acceleration ramp (`steps == 0` denotes cruise stage).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RampStepSpec {
    pub steps: u16,
    pub velocity_sps: u16,
}

/// Focus actuator kinematics, safety bounds, backlash/hysteresis, thermal derate, and power.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActuatorSpec {
    pub kind: ActuatorKind,
    /// Soft minimum focus position in steps (enforced by plant and controller).
    pub pos_min_steps: i32,
    /// Soft maximum focus position in steps (near/macro limit).
    pub pos_max_steps: i32,
    /// Hard mechanical end-stop minimum in steps (`<= pos_min_steps`).
    pub hard_min_steps: i32,
    /// Hard mechanical end-stop maximum in steps (`>= pos_max_steps`).
    pub hard_max_steps: i32,
    /// Optical/photo-interrupter home sensor position in steps.
    pub home_pos_steps: i32,
    /// Nominal infinity focus position in steps (`pos_min_steps <= infinity_pos_steps < pos_max_steps`).
    pub infinity_pos_steps: i32,
    /// Maximum warm slew velocity in steps/s.
    pub max_velocity_sps: u16,
    /// Maximum contrast-scan velocity in steps/s (`<= max_velocity_sps`).
    pub scan_velocity_sps: u16,
    /// Cold-derated maximum velocity in steps/s (`<= max_velocity_sps`).
    pub cold_max_velocity_sps: u16,
    /// Ambient/barrel temperature threshold in Celsius below which `cold_max_velocity_sps` applies.
    pub cold_derate_below_c: f64,
    /// Symmetric slew acceleration/deceleration in steps/s^2.
    pub accel_sps2: f64,
    /// Nominal symmetric acceleration/deceleration ramp overhead in microseconds.
    pub ramp_us: u32,
    /// Post-stop mechanical damping settle time in microseconds.
    pub settle_us: u32,
    /// Equivalent decel/settle step count for discrete stepping timing.
    pub settle_steps: u16,
    /// Contrast confirmation wobble amplitude in steps.
    pub wobble_steps: u16,
    /// Nominal directional backlash deadband in steps (`0.0` for backlash-free, `0.5` low-lash VCM).
    pub backlash_steps: f64,
    /// Residual magnetic/friction hysteresis uncertainty in steps (`>= 0.0`).
    pub hysteresis_steps: f64,
    /// Active coil/actuator power draw during motion in milliwatts.
    pub drive_power_mw: f64,
    /// Stationary holding power draw in milliwatts (`0.0` for detent stepper/piezo).
    pub hold_power_mw: f64,
    /// 4-stage ramp schedule (final entry `steps == 0`, `velocity_sps <= max_velocity_sps`).
    pub ramp_table: [RampStepSpec; ACTUATOR_RAMP_STAGES],
}

impl ActuatorSpec {
    /// Clamps a requested focus position strictly inside `[pos_min_steps, pos_max_steps]`
    /// (panic-free even on unvalidated inverted bounds).
    #[inline]
    pub fn clamp_pos(&self, pos_steps: i32) -> i32 {
        let (lo, hi) = if self.pos_min_steps <= self.pos_max_steps {
            (self.pos_min_steps, self.pos_max_steps)
        } else {
            (self.pos_max_steps, self.pos_min_steps)
        };
        pos_steps.max(lo).min(hi)
    }

    /// Clamps a requested velocity to `[1, max_velocity_sps]` (panic-free when `max == 0`).
    #[inline]
    pub fn clamp_velocity_sps(&self, velocity_sps: u16) -> u16 {
        velocity_sps.clamp(1, self.max_velocity_sps.max(1))
    }

    /// Temperature-aware peak velocity cap in steps/s (applies cold derate below `cold_derate_below_c`).
    #[inline]
    pub fn max_velocity_at_temp_sps(&self, temp_c: Option<f64>) -> u16 {
        match temp_c {
            Some(t) if t < self.cold_derate_below_c => self.cold_max_velocity_sps,
            _ => self.max_velocity_sps,
        }
    }

    /// Full soft-limit stroke in steps (`pos_max_steps - pos_min_steps`).
    #[inline]
    pub const fn usable_stroke_steps(&self) -> u32 {
        (self.pos_max_steps - self.pos_min_steps) as u32
    }

    /// Positive focusable stroke from `infinity_pos_steps` to `pos_max_steps` in steps.
    #[inline]
    pub const fn focus_stroke_from_inf_steps(&self) -> u32 {
        (self.pos_max_steps - self.infinity_pos_steps) as u32
    }

    /// Whether bidirectional canonical-flank anti-backlash reversals are warranted.
    ///
    /// Returns `false` for zero/sub-step backlash (`<= 0.5` steps) and for low-lash
    /// (`<= 1.0` step) direct-drive `Vcm` / `Linear` / `Piezo` actuators so they never
    /// waste latency or reversals on unnecessary stepper pullback moves.
    #[inline]
    pub fn requires_anti_backlash(&self) -> bool {
        if self.backlash_steps <= 0.5 {
            return false;
        }
        match self.kind {
            ActuatorKind::Stepper => true,
            ActuatorKind::Vcm | ActuatorKind::Linear | ActuatorKind::Piezo => {
                self.backlash_steps > 1.0
            }
        }
    }

    /// Nearest integer nominal backlash in steps (`0` when `!requires_anti_backlash()`).
    #[inline]
    pub fn nominal_backlash_steps_i32(&self) -> i32 {
        if !self.requires_anti_backlash() {
            0
        } else {
            (self.backlash_steps.round() as i32).max(0)
        }
    }

    #[inline]
    pub const fn ramp_ms(&self) -> f64 {
        (self.ramp_us as f64) * 1e-3
    }

    #[inline]
    pub const fn settle_ms(&self) -> f64 {
        (self.settle_us as f64) * 1e-3
    }

    /// Trapezoidal/triangular actuator move duration in milliseconds (including post-stop settle).
    pub fn drive_time_ms(&self, delta_steps: u32, velocity_sps: u16) -> f64 {
        if delta_steps == 0 {
            return 0.0;
        }
        let clamped = self.clamp_velocity_sps(velocity_sps);
        let d = f64::from(delta_steps);
        let v = f64::from(clamped) * 1e-3;
        let settle = self.settle_ms();
        let ramp = self.ramp_ms();
        if ramp <= 0.0 {
            return d / v + settle;
        }
        let v_max = f64::from(self.max_velocity_sps) * 1e-3;
        let a = v_max / ramp;
        let d_tri = (v * v) / a;
        let move_ms = if d >= d_tri {
            d / v + v / a
        } else {
            2.0 * (d / a).sqrt()
        };
        move_ms + settle
    }

    /// Electrical energy consumed by a single actuator move in millijoules (`mW * s`).
    pub fn drive_energy_mj(&self, delta_steps: u32, velocity_sps: u16) -> f64 {
        if delta_steps == 0 {
            return 0.0;
        }
        let active_ms = (self.drive_time_ms(delta_steps, velocity_sps) - self.settle_ms()).max(0.0);
        self.drive_power_mw * (active_ms * 1e-3)
    }

    pub fn validate(&self) -> Result<(), ProfileError> {
        if self.pos_min_steps >= self.pos_max_steps {
            return Err(ProfileError::InvalidActuator(
                "pos_min_steps must be < pos_max_steps",
            ));
        }
        if self.hard_min_steps > self.pos_min_steps || self.hard_max_steps < self.pos_max_steps {
            return Err(ProfileError::InvalidActuator(
                "hard bounds must enclose [pos_min_steps, pos_max_steps]",
            ));
        }
        if self.home_pos_steps < self.hard_min_steps || self.home_pos_steps > self.hard_max_steps {
            return Err(ProfileError::InvalidActuator(
                "home_pos_steps must lie within hard bounds",
            ));
        }
        if self.infinity_pos_steps < self.pos_min_steps
            || self.infinity_pos_steps >= self.pos_max_steps
        {
            return Err(ProfileError::InvalidActuator(
                "infinity_pos_steps must satisfy pos_min_steps <= infinity_pos_steps < pos_max_steps",
            ));
        }
        if self.pos_max_steps <= 0 {
            return Err(ProfileError::InvalidActuator("pos_max_steps must be > 0"));
        }
        if self.max_velocity_sps == 0
            || self.scan_velocity_sps == 0
            || self.cold_max_velocity_sps == 0
        {
            return Err(ProfileError::InvalidActuator("velocities must be > 0 sps"));
        }
        if self.scan_velocity_sps > self.max_velocity_sps
            || self.cold_max_velocity_sps > self.max_velocity_sps
        {
            return Err(ProfileError::InvalidActuator(
                "scan_velocity_sps and cold_max_velocity_sps must be <= max_velocity_sps",
            ));
        }
        if !self.cold_derate_below_c.is_finite() {
            return Err(ProfileError::InvalidActuator(
                "cold_derate_below_c must be finite",
            ));
        }
        if !is_pos(self.accel_sps2) {
            return Err(ProfileError::InvalidActuator("accel_sps2 must be > 0"));
        }
        if !is_non_neg(self.backlash_steps) || !is_non_neg(self.hysteresis_steps) {
            return Err(ProfileError::InvalidActuator(
                "backlash_steps and hysteresis_steps must be >= 0",
            ));
        }
        if !is_non_neg(self.drive_power_mw) || !is_non_neg(self.hold_power_mw) {
            return Err(ProfileError::InvalidActuator(
                "drive_power_mw and hold_power_mw must be >= 0",
            ));
        }
        for stage in &self.ramp_table {
            if stage.velocity_sps == 0 || stage.velocity_sps > self.max_velocity_sps {
                return Err(ProfileError::InvalidActuator(
                    "ramp_table velocity_sps must lie in 1..=max_velocity_sps",
                ));
            }
        }
        if self.ramp_table[ACTUATOR_RAMP_STAGES - 1].steps != 0 {
            return Err(ProfileError::InvalidActuator(
                "final ramp_table cruise entry must have steps == 0",
            ));
        }
        Ok(())
    }
}

/// Unit-explicit optical & focus-actuator specification for a fixed or interchangeable lens.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LensSpec {
    pub name: ProfileStr,
    pub focus_mechanism: FocusMechanism,
    /// Active focal length in millimeters.
    pub focal_length_mm: f64,
    /// Optional `[wide_mm, tele_mm]` zoom range (`None` for fixed-focal primes).
    pub focal_range_mm: Option<[f64; 2]>,
    /// Widest aperture f-number at the active focal length (`min_f_number <= max_f_number`).
    pub min_f_number: f64,
    /// Optional `[wide_f, tele_f]` widest f-number endpoints for variable-aperture zooms.
    pub zoom_min_f_range: Option<[f64; 2]>,
    /// Optional `[wide_mfd_mm, tele_mfd_mm]` minimum focus distance endpoints for zooms.
    pub zoom_mfd_range_mm: Option<[f64; 2]>,
    /// Narrowest aperture f-number (e.g. `16.0`, `22.0`).
    pub max_f_number: f64,
    /// Normal minimum focus distance in millimeters.
    pub min_focus_distance_mm: f64,
    /// Macro/close-up minimum focus distance in millimeters (`<= min_focus_distance_mm`).
    pub macro_min_focus_distance_mm: f64,
    /// Nominal image-plane axial focus travel per actuator step in micrometers/step.
    pub image_plane_um_per_step: f64,
    /// Residual spherical-aberration focus shift in micrometers per stop closed from wide open.
    pub focus_shift_um_per_stop: f64,
    /// Focus breathing: signed percentage change in effective focal length at MFD (`%`).
    pub breathing_pct_at_mfd: f64,
    /// Pixel-critical circle-of-confusion limit diameter in micrometers.
    pub coc_limit_um: f64,
    /// Format-standard circle-of-confusion diameter in micrometers (`19.0` APS-C, `30.0` FF).
    pub coc_standard_um: f64,
    /// Built-in neutral-density filter attenuation in EV stops (`0.0` if absent, `4.0` X100VI).
    pub built_in_nd_stops: f64,
    /// Whether this lens contains in-lens optical image stabilization (OIS).
    pub has_ois: bool,
    /// Maximum OIS focal-plane lateral shift compensation in micrometers (`0.0` when `!has_ois`).
    pub ois_max_shift_um: f64,
    /// Iris stop-down actuation + settle time in microseconds.
    pub aperture_settle_us: u32,
    /// Integrated focus-group actuator.
    pub actuator: ActuatorSpec,
}

impl LensSpec {
    /// Normal minimum focus distance in meters.
    #[inline]
    pub const fn min_focus_distance_m(&self) -> f64 {
        self.min_focus_distance_mm * 1e-3
    }

    /// Macro minimum focus distance in meters.
    #[inline]
    pub const fn macro_min_focus_distance_m(&self) -> f64 {
        self.macro_min_focus_distance_mm * 1e-3
    }

    /// Clamps an aperture f-number into `[min_f_number, max_f_number]` (panic-free even on
    /// unvalidated inverted or non-finite bounds).
    #[inline]
    pub fn clamp_f_number(&self, f_number: f64) -> f64 {
        let a = if self.min_f_number.is_finite() && self.min_f_number > 0.0 {
            self.min_f_number
        } else {
            2.8
        };
        let b = if self.max_f_number.is_finite() && self.max_f_number > 0.0 {
            self.max_f_number
        } else {
            a.max(16.0)
        };
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        if f_number.is_finite() {
            f_number.clamp(lo, hi)
        } else {
            lo
        }
    }

    /// Thin-lens image-plane extension from infinity in micrometers: `f^2 / (s - f)`.
    pub fn extension_um(&self, distance_m: f64) -> f64 {
        if !distance_m.is_finite() {
            return 0.0;
        }
        let s_mm = distance_m * 1000.0;
        let denom = (s_mm - self.focal_length_mm).max(1e-3);
        (self.focal_length_mm * self.focal_length_mm / denom) * 1000.0
    }

    /// Breathing-adjusted effective focal length in millimeters at `distance_m`.
    pub fn effective_focal_length_mm(&self, distance_m: f64) -> f64 {
        if self.breathing_pct_at_mfd == 0.0 || !distance_m.is_finite() {
            return self.focal_length_mm;
        }
        let ext_mfd = self.normal_stroke_um().max(1e-6);
        let frac = (self.extension_um(distance_m) / ext_mfd).clamp(0.0, 1.5);
        self.focal_length_mm * (1.0 + 0.01 * self.breathing_pct_at_mfd * frac)
    }

    /// Spherical-aberration focus-plane shift in micrometers when stopped down to `f_number`
    /// relative to wide-open `min_f_number` (`0.0` at `min_f_number`).
    pub fn focus_shift_um(&self, f_number: f64) -> f64 {
        if self.focus_shift_um_per_stop == 0.0 {
            return 0.0;
        }
        let n = self.clamp_f_number(f_number);
        let stops = 2.0 * (n / self.min_f_number).max(1.0).log2();
        self.focus_shift_um_per_stop * stops
    }

    /// Image-plane half depth-of-focus `delta_z' = N * c` in micrometers.
    #[inline]
    pub fn half_dof_um(&self, f_number: f64, coc_um: f64) -> f64 {
        f_number * coc_um
    }

    /// Pixel-critical half depth-of-focus `N * coc_limit_um` in micrometers.
    #[inline]
    pub fn critical_half_dof_um(&self, f_number: f64) -> f64 {
        f_number * self.coc_limit_um
    }

    /// Circle-of-confusion blur diameter `|defocus_um| / N` in micrometers.
    #[inline]
    pub fn coc_diameter_um(&self, defocus_um: f64, f_number: f64) -> f64 {
        defocus_um.abs() / f_number.max(0.5)
    }

    /// Hyperfocal distance `H = f^2 / (N * c) + f` in meters.
    pub fn hyperfocal_m(&self, f_number: f64, coc_um: f64) -> f64 {
        let c_mm = coc_um / 1000.0;
        (self.focal_length_mm * self.focal_length_mm / (f_number * c_mm) + self.focal_length_mm)
            / 1000.0
    }

    /// Normal-mode image-plane focus stroke from infinity to `min_focus_distance_mm` in `um`.
    #[inline]
    pub fn normal_stroke_um(&self) -> f64 {
        self.extension_um(self.min_focus_distance_m())
    }

    /// Macro-mode image-plane focus stroke from infinity to `macro_min_focus_distance_mm` in `um`.
    #[inline]
    pub fn macro_stroke_um(&self) -> f64 {
        self.extension_um(self.macro_min_focus_distance_m())
    }

    /// Converts subject distance in meters into actuator steps from `infinity_pos_steps`.
    #[inline]
    pub fn distance_to_steps_from_inf(&self, distance_m: f64) -> i32 {
        (self.extension_um(distance_m) / self.image_plane_um_per_step).round() as i32
    }

    /// Effective scene EV reaching the sensor when the built-in ND filter is engaged.
    #[inline]
    pub fn effective_ev(&self, scene_ev: f64, nd_engaged: bool) -> f64 {
        if nd_engaged {
            scene_ev - self.built_in_nd_stops
        } else {
            scene_ev
        }
    }

    /// Whether this lens supports variable focal-length zoom.
    #[inline]
    pub const fn is_zoom(&self) -> bool {
        self.focal_range_mm.is_some()
    }

    /// Returns a copy of this zoom lens set to `focal_mm`, interpolating widest aperture,
    /// MFD, and image-plane step pitch across the zoom range.
    pub fn at_focal_length_mm(&self, focal_mm: f64) -> Result<Self, ProfileError> {
        let Some([f_wide, f_tele]) = self.focal_range_mm else {
            return Err(ProfileError::LensIsNotZoom);
        };
        if !focal_mm.is_finite() || focal_mm < f_wide || focal_mm > f_tele {
            return Err(ProfileError::ZoomOutOfRange);
        }
        let span = (f_tele - f_wide).max(1e-9);
        let t = ((focal_mm - f_wide) / span).clamp(0.0, 1.0);
        let mut out = *self;
        out.focal_length_mm = focal_mm;
        if let Some([n_wide, n_tele]) = self.zoom_min_f_range {
            out.min_f_number = (n_wide + t * (n_tele - n_wide)).min(out.max_f_number);
        }
        if let Some([mfd_wide, mfd_tele]) = self.zoom_mfd_range_mm {
            let mfd = mfd_wide + t * (mfd_tele - mfd_wide);
            out.min_focus_distance_mm = mfd;
            out.macro_min_focus_distance_mm = mfd;
        }
        let focus_steps = f64::from(out.actuator.focus_stroke_from_inf_steps().max(1));
        out.image_plane_um_per_step = out.normal_stroke_um() / focus_steps;
        out.validate()?;
        Ok(out)
    }

    pub fn validate(&self) -> Result<(), ProfileError> {
        if self.name.is_empty() {
            return Err(ProfileError::EmptyField("lens.name"));
        }
        if !is_pos(self.focal_length_mm) {
            return Err(ProfileError::InvalidLens("focal_length_mm must be > 0"));
        }
        if let Some([w, t]) = self.focal_range_mm {
            if !is_pos(w) || !is_pos(t) || w >= t {
                return Err(ProfileError::InvalidLens(
                    "focal_range_mm must satisfy 0 < wide < tele",
                ));
            }
            if self.focal_length_mm < w || self.focal_length_mm > t {
                return Err(ProfileError::InvalidLens(
                    "focal_length_mm must lie within focal_range_mm",
                ));
            }
        } else if self.zoom_min_f_range.is_some() || self.zoom_mfd_range_mm.is_some() {
            return Err(ProfileError::InvalidLens(
                "zoom_min_f_range / zoom_mfd_range_mm require focal_range_mm",
            ));
        }
        if !is_pos(self.min_f_number)
            || !is_pos(self.max_f_number)
            || self.min_f_number > self.max_f_number
        {
            return Err(ProfileError::InvalidLens(
                "aperture range must satisfy 0 < min_f_number <= max_f_number",
            ));
        }
        if let Some([nw, nt]) = self.zoom_min_f_range {
            if !is_pos(nw) || !is_pos(nt) || nw > nt || nt > self.max_f_number {
                return Err(ProfileError::InvalidLens(
                    "zoom_min_f_range must satisfy 0 < wide <= tele <= max_f_number",
                ));
            }
        }
        if !is_pos(self.min_focus_distance_mm)
            || !is_pos(self.macro_min_focus_distance_mm)
            || self.min_focus_distance_mm <= self.focal_length_mm * 1.05
            || self.macro_min_focus_distance_mm <= self.focal_length_mm * 1.05
            || self.macro_min_focus_distance_mm > self.min_focus_distance_mm
        {
            return Err(ProfileError::InvalidLens(
                "focus distances must exceed focal_length_mm and satisfy macro <= normal",
            ));
        }
        if let Some([mw, mt]) = self.zoom_mfd_range_mm {
            let [fw, ft] = self
                .focal_range_mm
                .unwrap_or([self.focal_length_mm, self.focal_length_mm]);
            if !is_pos(mw) || !is_pos(mt) || mw > mt || mw <= fw * 1.05 || mt <= ft * 1.05 {
                return Err(ProfileError::InvalidLens(
                    "zoom_mfd_range_mm must satisfy 0 < wide <= tele and exceed focal_range_mm * 1.05",
                ));
            }
        }
        if !is_pos(self.image_plane_um_per_step) {
            return Err(ProfileError::InvalidLens(
                "image_plane_um_per_step must be > 0",
            ));
        }
        if !self.focus_shift_um_per_stop.is_finite() {
            return Err(ProfileError::InvalidLens(
                "focus_shift_um_per_stop must be finite",
            ));
        }
        if !self.breathing_pct_at_mfd.is_finite()
            || self.breathing_pct_at_mfd <= -50.0
            || self.breathing_pct_at_mfd >= 50.0
        {
            return Err(ProfileError::InvalidLens(
                "breathing_pct_at_mfd must lie in (-50, 50)",
            ));
        }
        if !is_pos(self.coc_limit_um)
            || !is_pos(self.coc_standard_um)
            || self.coc_standard_um < self.coc_limit_um
        {
            return Err(ProfileError::InvalidLens(
                "CoC limits must satisfy 0 < coc_limit_um <= coc_standard_um",
            ));
        }
        if !is_non_neg(self.built_in_nd_stops) || self.built_in_nd_stops > 16.0 {
            return Err(ProfileError::InvalidLens(
                "built_in_nd_stops must lie in [0, 16]",
            ));
        }
        if !is_non_neg(self.ois_max_shift_um)
            || (self.has_ois && self.ois_max_shift_um <= 0.0)
            || (!self.has_ois && self.ois_max_shift_um > 0.0)
        {
            return Err(ProfileError::InvalidLens(
                "ois_max_shift_um must be > 0 iff has_ois is true",
            ));
        }
        self.actuator.validate()
    }
}

/// Image sensor geometry, CFA, noise/saturation parameters, and live-view timing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorSpec {
    pub width_mm: f64,
    pub height_mm: f64,
    pub active_width_px: u32,
    pub active_height_px: u32,
    pub pixel_pitch_um: f64,
    pub cfa: CfaPattern,
    pub quantum_efficiency: f64,
    /// Input-referred read noise at high conversion gain in electrons rms (`>= 0`).
    pub read_noise_e: f64,
    /// Shot-noise variance gain relative to ideal Poisson (`1.0` nominal, `> 0`).
    pub shot_noise_gain: f64,
    /// Thermal dark current at 25 C in electrons/pixel/s (`>= 0`).
    pub dark_current_e_per_s: f64,
    /// Horizontal row-banding noise in electrons rms (`>= 0`).
    pub row_noise_e: f64,
    /// Linear full-well capacity in electrons (`> 0`).
    pub full_well_e: f64,
    /// Raw ADC saturation code (`> 0`, e.g. `16383` 14-bit, `65535` 16-bit).
    pub saturation_code_u16: u16,
    pub base_iso: f64,
    pub max_iso: f64,
    /// AF/vision live-view stream width in pixels.
    pub live_view_width_px: u16,
    /// AF/vision live-view stream height in pixels.
    pub live_view_height_px: u16,
    /// Nominal live-view frame rate in Hz.
    pub live_view_rate_hz: f64,
    /// Peak windowed contrast-AF readout frame rate in Hz (`>= live_view_rate_hz`).
    pub max_contrast_rate_hz: f64,
    /// Minimum dim-light slow-shutter live-view rate in Hz (`<= live_view_rate_hz`).
    pub min_live_view_rate_hz: f64,
    /// Shortest AF electronic-shutter integration time in microseconds.
    pub min_exposure_us: u32,
    /// Longest single-frame AF integration time in microseconds (`>= min_exposure_us`).
    pub max_af_exposure_us: u32,
    /// Minimum rated AF luminance in EV_100.
    pub ev_min_ev: f64,
    /// Maximum rated AF luminance in EV_100.
    pub ev_max_ev: f64,
}

impl SensorSpec {
    /// Sensor diagonal in millimeters.
    pub fn diagonal_mm(&self) -> f64 {
        (self.width_mm * self.width_mm + self.height_mm * self.height_mm).sqrt()
    }

    /// Nyquist-derived 2-pixel critical CoC diameter in micrometers (`2 * pixel_pitch_um`).
    #[inline]
    pub const fn nyquist_coc_um(&self) -> f64 {
        2.0 * self.pixel_pitch_um
    }

    /// Total effective per-pixel read + row + dark noise in electrons rms for `exposure_us`.
    pub fn total_read_noise_e(&self, exposure_us: f64) -> f64 {
        let dark_var = self.dark_current_e_per_s * (exposure_us.max(0.0) * 1e-6);
        (self.read_noise_e * self.read_noise_e + self.row_noise_e * self.row_noise_e + dark_var)
            .sqrt()
    }

    pub fn validate(&self) -> Result<(), ProfileError> {
        if !is_pos(self.width_mm) || !is_pos(self.height_mm) {
            return Err(ProfileError::InvalidSensor(
                "width_mm and height_mm must be > 0",
            ));
        }
        if self.active_width_px == 0 || self.active_height_px == 0 {
            return Err(ProfileError::InvalidSensor(
                "active_width_px and active_height_px must be > 0",
            ));
        }
        if !is_pos(self.pixel_pitch_um) {
            return Err(ProfileError::InvalidSensor("pixel_pitch_um must be > 0"));
        }
        if !is_pos(self.quantum_efficiency) || self.quantum_efficiency > 1.0 {
            return Err(ProfileError::InvalidSensor(
                "quantum_efficiency must lie in (0, 1]",
            ));
        }
        if !is_non_neg(self.read_noise_e)
            || !is_non_neg(self.dark_current_e_per_s)
            || !is_non_neg(self.row_noise_e)
        {
            return Err(ProfileError::InvalidSensor(
                "read_noise_e, dark_current_e_per_s, and row_noise_e must be >= 0",
            ));
        }
        if !is_pos(self.shot_noise_gain) {
            return Err(ProfileError::InvalidSensor("shot_noise_gain must be > 0"));
        }
        if !is_pos(self.full_well_e) || self.saturation_code_u16 == 0 {
            return Err(ProfileError::InvalidSensor(
                "full_well_e and saturation_code_u16 must be > 0",
            ));
        }
        if !is_pos(self.base_iso) || !is_pos(self.max_iso) || self.base_iso > self.max_iso {
            return Err(ProfileError::InvalidSensor(
                "ISO bounds must satisfy 0 < base_iso <= max_iso",
            ));
        }
        if self.live_view_width_px == 0 || self.live_view_height_px == 0 {
            return Err(ProfileError::InvalidSensor(
                "live_view_width_px and live_view_height_px must be > 0",
            ));
        }
        if !is_pos(self.min_live_view_rate_hz)
            || !is_pos(self.live_view_rate_hz)
            || !is_pos(self.max_contrast_rate_hz)
            || self.min_live_view_rate_hz > self.live_view_rate_hz
            || self.live_view_rate_hz > self.max_contrast_rate_hz
        {
            return Err(ProfileError::InvalidSensor(
                "frame rates must satisfy 0 < min_live_view_rate_hz <= live_view_rate_hz <= max_contrast_rate_hz",
            ));
        }
        if self.min_exposure_us == 0 || self.min_exposure_us > self.max_af_exposure_us {
            return Err(ProfileError::InvalidSensor(
                "exposure bounds must satisfy 0 < min_exposure_us <= max_af_exposure_us",
            ));
        }
        if !self.ev_min_ev.is_finite()
            || !self.ev_max_ev.is_finite()
            || self.ev_min_ev >= self.ev_max_ev
        {
            return Err(ProfileError::InvalidSensor(
                "EV bounds must satisfy ev_min_ev < ev_max_ev",
            ));
        }
        Ok(())
    }
}

/// Geometry, phase-to-defocus physics, timing, and ADC parameters of an on-sensor phase array.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhaseArraySpec {
    /// Per-zone correlation strip length in phase samples.
    pub strip_length_px: u16,
    /// Number of phase-pair rows pooled per zone strip.
    pub strip_rows: u8,
    /// Maximum symmetric correlation search lag in phase samples (`taps = 2 * max_disparity_px + 1`).
    pub max_disparity_px: u16,
    /// Number of phase-pair sites across one active sensor phase row.
    pub pairs_per_row: u32,
    /// Number of active phase-pair rows across the frame.
    pub num_rows: u32,
    /// Logical AF phase grid columns (e.g. `16` GR, `25` Fuji 425-zone, `45` FF Dual-Pixel).
    pub grid_cols: u16,
    /// Logical AF phase grid rows (e.g. `14` GR IV, `17` Fuji 425-zone, `31` FF Dual-Pixel).
    pub grid_rows: u16,
    /// Fraction of active photosites providing phase pairs in `(0, 1]` (`1.0` for Dual-Pixel/Quad-PD).
    pub pair_density: f64,
    /// Normalized active phase coverage left edge in `[0, 1]`.
    pub coverage_x0_norm: f64,
    /// Normalized active phase coverage right edge in `[0, 1]`.
    pub coverage_x1_norm: f64,
    /// Normalized active phase coverage top edge in `[0, 1]`.
    pub coverage_y0_norm: f64,
    /// Normalized active phase coverage bottom edge in `[0, 1]`.
    pub coverage_y1_norm: f64,
    /// Per-sub-pupil optical throughput relative to an unmasked pixel in `(0, 1]`.
    pub pupil_throughput: f64,
    /// Effective sub-pupil centroid separation as a fraction of exit-pupil diameter `D = f / N`.
    pub base_length_ratio: f64,
    /// Reference defocus-to-disparity slope (`um/px`) at `f_number = 2.8` (`p * 2.8 / base_length_ratio`).
    pub ref_phase_slope_f28_um_per_px: f64,
    /// Reference per-site photoelectron flux at `EV_100 = +2.0`, `f/2.8`, 18% grey (`e-/px/s`).
    pub ref_flux_ev2_e_per_s: f64,
    /// Minimum rated phase-detect sensitivity in EV_100.
    pub min_ev: f64,
    /// Nominal phase-detect tick rate in Hz.
    pub tick_rate_hz: f64,
    /// Peak high-rate phase-detect tick rate in Hz (`>= tick_rate_hz`).
    pub max_tick_rate_hz: f64,
    /// Per-tick phase-correlation compute latency in microseconds.
    pub compute_latency_us: u32,
    /// Raw `u16` strip black-level pedestal code.
    pub adc_pedestal_u16: u16,
    /// Raw `u16` strip unit-white scale above pedestal.
    pub adc_scale_u16: u16,
    /// Raw `u16` strip specular saturation/clipping threshold (`> adc_pedestal_u16`).
    pub adc_clip_u16: u16,
    /// Temporal raw-strip ring buffer capacity for stationary low-light stacking (`>= 1`).
    pub ring_slots: u8,
    /// Primary normalized L/R waveform contrast acceptance threshold.
    pub contrast_gate_primary: f64,
    /// Secondary high-confidence L/R waveform contrast threshold (`>= contrast_gate_primary`).
    pub contrast_gate_secondary: f64,
}

impl PhaseArraySpec {
    /// Total phase-detect pair count across the frame.
    #[inline]
    pub const fn total_pairs(&self) -> u64 {
        (self.pairs_per_row as u64) * (self.num_rows as u64)
    }

    /// Number of discrete integer correlation lags (`2 * max_disparity_px + 1`).
    #[inline]
    pub const fn correlation_taps(&self) -> usize {
        (self.max_disparity_px as usize) * 2 + 1
    }

    #[inline]
    pub fn coverage_width_fraction(&self) -> f64 {
        self.coverage_x1_norm - self.coverage_x0_norm
    }

    #[inline]
    pub fn coverage_height_fraction(&self) -> f64 {
        self.coverage_y1_norm - self.coverage_y0_norm
    }

    /// Fraction of sensor frame area covered by phase-detect sites.
    #[inline]
    pub fn coverage_area_fraction(&self) -> f64 {
        self.coverage_width_fraction() * self.coverage_height_fraction()
    }

    /// Whether a normalized frame coordinate `(nx, ny)` in `[0, 1]^2` lies inside coverage.
    #[inline]
    pub fn contains_normalized(&self, nx: f64, ny: f64) -> bool {
        (self.coverage_x0_norm..=self.coverage_x1_norm).contains(&nx)
            && (self.coverage_y0_norm..=self.coverage_y1_norm).contains(&ny)
    }

    /// Defocus-to-disparity slope (`um/px`) at `f_number`: `k_pd(N) = p * N / base_length_ratio`.
    #[inline]
    pub fn phase_slope_um_per_px(&self, f_number: f64) -> f64 {
        self.ref_phase_slope_f28_um_per_px * (f_number / 2.8)
    }

    /// Encodes a linear unit-white sample into a raw `u16` phase-strip sample using this array's
    /// pedestal and scale (matching `adc_clip_u16` at 98% of full scale).
    #[inline]
    pub fn encode_strip_sample_u16(&self, sample: f64) -> u16 {
        if !sample.is_finite() {
            return self.adc_pedestal_u16;
        }
        let code = f64::from(self.adc_pedestal_u16) + sample * f64::from(self.adc_scale_u16);
        code.round().clamp(0.0, f64::from(u16::MAX)) as u16
    }

    pub fn validate(&self) -> Result<(), ProfileError> {
        if self.strip_length_px < 8 || self.strip_rows == 0 {
            return Err(ProfileError::InvalidPhaseDetect(
                "strip_length_px must be >= 8 and strip_rows >= 1",
            ));
        }
        if self.max_disparity_px == 0
            || self.max_disparity_px.saturating_mul(2) >= self.strip_length_px
        {
            return Err(ProfileError::InvalidPhaseDetect(
                "max_disparity_px must satisfy 0 < 2 * max_disparity_px < strip_length_px",
            ));
        }
        if self.pairs_per_row == 0
            || self.num_rows == 0
            || self.grid_cols == 0
            || self.grid_rows == 0
        {
            return Err(ProfileError::InvalidPhaseDetect(
                "pairs_per_row, num_rows, grid_cols, and grid_rows must be > 0",
            ));
        }
        if !is_pos(self.pair_density) || self.pair_density > 1.0 {
            return Err(ProfileError::InvalidPhaseDetect(
                "pair_density must lie in (0, 1]",
            ));
        }
        if !is_non_neg(self.coverage_x0_norm)
            || !is_non_neg(self.coverage_y0_norm)
            || !is_pos(self.coverage_x1_norm)
            || !is_pos(self.coverage_y1_norm)
            || self.coverage_x1_norm > 1.0
            || self.coverage_y1_norm > 1.0
            || self.coverage_x0_norm >= self.coverage_x1_norm
            || self.coverage_y0_norm >= self.coverage_y1_norm
        {
            return Err(ProfileError::InvalidPhaseDetect(
                "coverage bounds must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1",
            ));
        }
        if !is_pos(self.pupil_throughput) || self.pupil_throughput > 1.0 {
            return Err(ProfileError::InvalidPhaseDetect(
                "pupil_throughput must lie in (0, 1]",
            ));
        }
        if !is_pos(self.base_length_ratio) || self.base_length_ratio >= 1.0 {
            return Err(ProfileError::InvalidPhaseDetect(
                "base_length_ratio must lie in (0, 1)",
            ));
        }
        if !is_pos(self.ref_phase_slope_f28_um_per_px) || !is_pos(self.ref_flux_ev2_e_per_s) {
            return Err(ProfileError::InvalidPhaseDetect(
                "ref_phase_slope_f28_um_per_px and ref_flux_ev2_e_per_s must be > 0",
            ));
        }
        if !self.min_ev.is_finite() {
            return Err(ProfileError::InvalidPhaseDetect("min_ev must be finite"));
        }
        if !is_pos(self.tick_rate_hz)
            || !is_pos(self.max_tick_rate_hz)
            || self.tick_rate_hz > self.max_tick_rate_hz
        {
            return Err(ProfileError::InvalidPhaseDetect(
                "tick rates must satisfy 0 < tick_rate_hz <= max_tick_rate_hz",
            ));
        }
        if self.adc_scale_u16 == 0 || self.adc_clip_u16 <= self.adc_pedestal_u16 {
            return Err(ProfileError::InvalidPhaseDetect(
                "adc_scale_u16 must be > 0 and adc_clip_u16 > adc_pedestal_u16",
            ));
        }
        if self.ring_slots == 0 {
            return Err(ProfileError::InvalidPhaseDetect("ring_slots must be >= 1"));
        }
        if !is_pos(self.contrast_gate_primary)
            || !is_pos(self.contrast_gate_secondary)
            || self.contrast_gate_secondary < self.contrast_gate_primary
        {
            return Err(ProfileError::InvalidPhaseDetect(
                "contrast gates must satisfy 0 < primary <= secondary",
            ));
        }
        Ok(())
    }
}

/// On-sensor focal-plane phase-detection architecture.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[cfg_attr(feature = "alloc", derive(Deserialize))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PhaseDetectSpec {
    /// Contrast-detect / Depth-from-Defocus only (zero phase-detect strips).
    None,
    /// Sparse 1D horizontal half-shielded (masked) phase-detect pixels (e.g. Ricoh GR, Fujifilm X).
    #[serde(rename = "masked_pixel_1d")]
    MaskedPixel1D(PhaseArraySpec),
    /// Dense 100%-fill split-photodiode Dual-Pixel CMOS AF (horizontal L/R sub-pixels).
    DualPixel(PhaseArraySpec),
    /// Dense 2x2-microlens Quad-PD (cross-type horizontal + vertical sub-pupil phase).
    QuadPd(PhaseArraySpec),
}

impl PhaseDetectSpec {
    #[inline]
    pub const fn is_present(&self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    pub const fn is_dense_split_pupil(&self) -> bool {
        matches!(self, Self::DualPixel(_) | Self::QuadPd(_))
    }

    /// True only for cross-type phase architectures (`QuadPd`) sensitive to pure horizontal edges.
    #[inline]
    pub const fn has_vertical_disparity(&self) -> bool {
        matches!(self, Self::QuadPd(_))
    }

    #[inline]
    pub const fn array(&self) -> Option<&PhaseArraySpec> {
        match self {
            Self::None => None,
            Self::MaskedPixel1D(a) | Self::DualPixel(a) | Self::QuadPd(a) => Some(a),
        }
    }

    #[inline]
    pub const fn strip_length_px(&self) -> u16 {
        match self.array() {
            Some(a) => a.strip_length_px,
            None => 0,
        }
    }

    #[inline]
    pub const fn strip_rows(&self) -> u8 {
        match self.array() {
            Some(a) => a.strip_rows,
            None => 0,
        }
    }

    #[inline]
    pub fn contains_normalized(&self, nx: f64, ny: f64) -> bool {
        self.array().is_some_and(|a| a.contains_normalized(nx, ny))
    }

    #[inline]
    pub fn coverage_area_fraction(&self) -> f64 {
        self.array()
            .map_or(0.0, PhaseArraySpec::coverage_area_fraction)
    }

    #[inline]
    pub const fn total_pairs(&self) -> u64 {
        match self.array() {
            Some(a) => a.total_pairs(),
            None => 0,
        }
    }

    #[inline]
    pub fn phase_slope_um_per_px(&self, f_number: f64) -> Option<f64> {
        self.array().map(|a| a.phase_slope_um_per_px(f_number))
    }

    pub fn validate(&self) -> Result<(), ProfileError> {
        match self {
            Self::None => Ok(()),
            Self::MaskedPixel1D(a) => a.validate(),
            Self::DualPixel(a) | Self::QuadPd(a) => {
                a.validate()?;
                if a.pair_density < 0.25 {
                    return Err(ProfileError::InvalidPhaseDetect(
                        "dual_pixel / quad_pd pair_density must be >= 0.25",
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Inertial measurement unit (gyro/accelerometer) capabilities for motion gating & delta warping.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImuSpec {
    pub present: bool,
    pub axes: u8,
    pub sample_rate_hz: f64,
    /// Gyroscope angular-rate white noise floor in rad/s rms.
    pub gyro_noise_rad_s: f64,
    /// Angular-rate threshold in rad/s above which temporal strip stacking / CDAF pans veto.
    pub pan_veto_rad_s: f64,
}

impl ImuSpec {
    /// Disabled IMU constant for cameras without an accessible gyro.
    pub const NONE: Self = Self {
        present: false,
        axes: 0,
        sample_rate_hz: 0.0,
        gyro_noise_rad_s: 0.0,
        pan_veto_rad_s: 0.0,
    };

    pub fn validate(&self) -> Result<(), ProfileError> {
        if self.present {
            if self.axes == 0 || self.axes > 9 {
                return Err(ProfileError::InvalidImu(
                    "present IMU must have axes in 1..=9",
                ));
            }
            if !is_pos(self.sample_rate_hz) || !is_pos(self.pan_veto_rad_s) {
                return Err(ProfileError::InvalidImu(
                    "present IMU must have sample_rate_hz > 0 and pan_veto_rad_s > 0",
                ));
            }
            if !is_non_neg(self.gyro_noise_rad_s) {
                return Err(ProfileError::InvalidImu("gyro_noise_rad_s must be >= 0"));
            }
        } else if self.axes != 0
            || self.sample_rate_hz != 0.0
            || self.gyro_noise_rad_s != 0.0
            || self.pan_veto_rad_s != 0.0
        {
            return Err(ProfileError::InvalidImu(
                "absent IMU must zero axes, sample_rate_hz, gyro_noise_rad_s, and pan_veto_rad_s",
            ));
        }
        Ok(())
    }
}

/// Target instruction-set architecture for on-camera AF & vision compute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeIsa {
    Scalar32,
    Armv7Neon,
    Arm64Neon,
    Arm64DotProd,
    RiscvVector,
    X86Simd,
}

/// Embedded SoC / ISP compute, memory, storage, latency, and power envelope.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComputeEnvelope {
    pub isa: ComputeIsa,
    pub af_cores: u8,
    pub clock_mhz: u32,
    /// Dedicated neural/vision DSP or NPU accelerator available alongside CPU cores
    /// (e.g. X-Processor 5's AI/DSP engine, modern mirrorless NPUs).
    pub has_npu_dsp: bool,
    /// Peak sustainable INT8 throughput available to AF inference in GOPS.
    pub peak_int8_gops: f64,
    /// Per-frame async scene/subject inference latency budget in microseconds.
    pub active_latency_budget_us: u32,
    /// On-press synchronous phase/DfD inference latency budget in microseconds.
    pub fast_phase_budget_us: u32,
    /// Hard resident RAM cap for AF models + activation arena + caches in bytes.
    pub ram_cap_bytes: u64,
    /// Hard non-volatile storage cap for bundled AF model banks in bytes.
    pub storage_cap_bytes: u64,
    /// Active AF compute power draw during inference in milliwatts.
    pub active_power_mw: f64,
    /// Idle background AF compute power draw between locks in milliwatts (`0.0` on-demand).
    pub idle_power_mw: f64,
}

impl ComputeEnvelope {
    pub fn validate(&self) -> Result<(), ProfileError> {
        if self.af_cores == 0 || self.clock_mhz == 0 {
            return Err(ProfileError::InvalidCompute(
                "af_cores and clock_mhz must be > 0",
            ));
        }
        if !is_pos(self.peak_int8_gops) {
            return Err(ProfileError::InvalidCompute("peak_int8_gops must be > 0"));
        }
        if self.active_latency_budget_us == 0
            || self.fast_phase_budget_us == 0
            || self.fast_phase_budget_us > self.active_latency_budget_us
        {
            return Err(ProfileError::InvalidCompute(
                "latency budgets must satisfy 0 < fast_phase_budget_us <= active_latency_budget_us",
            ));
        }
        if self.ram_cap_bytes == 0 || self.storage_cap_bytes == 0 {
            return Err(ProfileError::InvalidCompute(
                "ram_cap_bytes and storage_cap_bytes must be > 0",
            ));
        }
        if !is_non_neg(self.active_power_mw) || !is_non_neg(self.idle_power_mw) {
            return Err(ProfileError::InvalidCompute(
                "active_power_mw and idle_power_mw must be >= 0",
            ));
        }
        Ok(())
    }
}

/// Per-rate-tier contrast-AF scan tuning (`[High0, High1, Mid, Low, SuperLow0, SuperLow1]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContrastScanSpec {
    /// Fine contrast-confirmation excursion per frame-rate tier in actuator steps.
    pub confirm_steps: [u16; CONTRAST_SCAN_TIERS],
    /// Coarse contrast-sweep range cap per frame-rate tier in image-plane micrometers.
    pub defoc_cap_um: [f64; CONTRAST_SCAN_TIERS],
    /// Primary fine post-phase contrast bracket step in actuator steps (`> 0`).
    pub fine_step_steps: u16,
    /// Primary coarse full-range contrast sweep step in actuator steps (`>= fine_step_steps`).
    pub coarse_step_steps: u16,
}

impl ContrastScanSpec {
    /// Camera-general default contrast-scan parameters.
    pub const GENERIC: Self = Self {
        confirm_steps: [12, 12, 10, 10, 9, 9],
        defoc_cap_um: [9200.0, 9200.0, 9200.0, 9200.0, 7200.0, 5200.0],
        fine_step_steps: 10,
        coarse_step_steps: 36,
    };

    pub fn validate(&self) -> Result<(), ProfileError> {
        if self.fine_step_steps == 0 || self.coarse_step_steps < self.fine_step_steps {
            return Err(ProfileError::InvalidContrastScan(
                "0 < fine_step_steps <= coarse_step_steps required",
            ));
        }
        let mut i = 0usize;
        while i < CONTRAST_SCAN_TIERS {
            if self.confirm_steps[i] == 0 || !is_pos(self.defoc_cap_um[i]) {
                return Err(ProfileError::InvalidContrastScan(
                    "confirm_steps and defoc_cap_um must be positive and finite",
                ));
            }
            i += 1;
        }
        Ok(())
    }
}

/// Camera body specification (mount, shutter, IBIS, sensor, phase-detect, IMU, and compute).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[cfg_attr(feature = "alloc", derive(Deserialize))]
#[serde(deny_unknown_fields)]
pub struct BodySpec {
    pub mount: MountKind,
    pub shutter: ShutterKind,
    /// Body-side sensor-shift stabilization (`None` or `Ibis`; combines with `lens.has_ois`).
    pub stabilization: Stabilization,
    /// Maximum IBIS sensor-shift compensation in micrometers (`> 0` iff `stabilization == Ibis`).
    pub ibis_max_shift_um: f64,
    /// Shutter release lag from AF lock to exposure midpoint in microseconds.
    pub shutter_lag_us: u32,
    /// Open-aperture AF-lock-to-shutter-open baseline overhead in microseconds.
    pub capture_open_base_us: u32,
    /// Default zone/snap fallback focus distance in millimeters.
    pub default_snap_distance_mm: f64,
    /// Whether the body exposes a built-in software focus-range limiter by default.
    pub has_focus_limiter: bool,
    pub sensor: SensorSpec,
    pub phase_detect: PhaseDetectSpec,
    pub imu: ImuSpec,
    pub compute: ComputeEnvelope,
    pub contrast_scan: ContrastScanSpec,
}

impl BodySpec {
    #[inline]
    pub const fn shutter_lag_ms(&self) -> f64 {
        (self.shutter_lag_us as f64) * 1e-3
    }

    #[inline]
    pub const fn capture_open_base_ms(&self) -> f64 {
        (self.capture_open_base_us as f64) * 1e-3
    }

    #[inline]
    pub const fn default_snap_distance_m(&self) -> f64 {
        self.default_snap_distance_mm * 1e-3
    }

    pub fn validate(&self) -> Result<(), ProfileError> {
        match self.stabilization {
            Stabilization::None => {
                if !is_non_neg(self.ibis_max_shift_um) || self.ibis_max_shift_um > 0.0 {
                    return Err(ProfileError::InvalidBody(
                        "ibis_max_shift_um must be 0 when body stabilization is `none`",
                    ));
                }
            }
            Stabilization::Ibis => {
                if !is_pos(self.ibis_max_shift_um) {
                    return Err(ProfileError::InvalidBody(
                        "ibis_max_shift_um must be > 0 when body stabilization is `ibis`",
                    ));
                }
                if !self.imu.present {
                    return Err(ProfileError::InvalidBody(
                        "body IBIS requires imu.present == true",
                    ));
                }
            }
            Stabilization::LensOis | Stabilization::CoordinatedIbisOis => {
                return Err(ProfileError::InvalidBody(
                    "body.stabilization must be `none` or `ibis` (lens OIS is declared on LensSpec)",
                ));
            }
        }
        if !is_pos(self.default_snap_distance_mm) {
            return Err(ProfileError::InvalidBody(
                "default_snap_distance_mm must be > 0",
            ));
        }
        self.sensor.validate()?;
        self.phase_detect.validate()?;
        self.imu.validate()?;
        self.compute.validate()?;
        self.contrast_scan.validate()
    }
}

/// Complete camera-agnostic autofocus hardware profile combining a [`BodySpec`] and [`LensSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[cfg_attr(feature = "alloc", derive(Deserialize))]
#[serde(deny_unknown_fields)]
pub struct CameraProfile {
    pub id: ProfileStr,
    pub display_name: ProfileStr,
    pub body: BodySpec,
    pub lens: LensSpec,
}

impl CameraProfile {
    /// Deterministic non-zero 32-bit FNV-1a camera identifier (for `AFNN` container headers).
    #[inline]
    pub fn camera_id_u32(&self) -> u32 {
        camera_id_hash(self.id.as_str())
    }

    #[inline]
    pub const fn sensor(&self) -> &SensorSpec {
        &self.body.sensor
    }

    #[inline]
    pub const fn phase_detect(&self) -> &PhaseDetectSpec {
        &self.body.phase_detect
    }

    #[inline]
    pub const fn actuator(&self) -> &ActuatorSpec {
        &self.lens.actuator
    }

    #[inline]
    pub const fn imu(&self) -> &ImuSpec {
        &self.body.imu
    }

    #[inline]
    pub const fn compute(&self) -> &ComputeEnvelope {
        &self.body.compute
    }

    #[inline]
    pub const fn contrast_scan(&self) -> &ContrastScanSpec {
        &self.body.contrast_scan
    }

    /// Focal-plane angular scale in pixels per radian (`f / p`).
    #[inline]
    pub fn px_per_rad(&self) -> f64 {
        (self.lens.focal_length_mm * 1000.0) / self.body.sensor.pixel_pitch_um
    }

    /// Nominal single-rate linear pitch (`um/step`) mapping `[0, pos_max_steps]` onto
    /// `[0, lens.normal_stroke_um()]`.
    #[inline]
    pub fn nominal_um_per_step(&self) -> f64 {
        self.lens.normal_stroke_um() / f64::from(self.lens.actuator.pos_max_steps)
    }

    /// Effective combined body + lens stabilization system.
    #[inline]
    pub const fn effective_stabilization(&self) -> Stabilization {
        match (self.body.stabilization, self.lens.has_ois) {
            (Stabilization::Ibis, true) => Stabilization::CoordinatedIbisOis,
            (Stabilization::Ibis, false) => Stabilization::Ibis,
            (_, true) => Stabilization::LensOis,
            (_, false) => Stabilization::None,
        }
    }

    /// Effective combined maximum lateral stabilization shift at the focal plane in `um`.
    #[inline]
    pub const fn effective_stabilization_shift_um(&self) -> f64 {
        self.body.ibis_max_shift_um + self.lens.ois_max_shift_um
    }

    /// Residual uncompensated angular-shake factor in `(0, 1]` given body IBIS, lens OIS, and IMU.
    ///
    /// - Unstabilized (`Stabilization::None`): `1.0` (full raw shake reaches the focal plane).
    /// - Lens OIS (`Stabilization::LensOis`): `0.42` (~1.25-stop optical angular rejection during AF).
    /// - Body IBIS (`Stabilization::Ibis`): `0.35` (~1.5-stop 5-axis rejection during AF).
    /// - Coordinated IBIS + OIS: `0.25` (~2.0-stop dual rejection during AF).
    #[inline]
    pub const fn stabilization_residual_factor(&self) -> f64 {
        match self.effective_stabilization() {
            Stabilization::None => 1.0,
            Stabilization::LensOis => 0.42,
            Stabilization::Ibis => 0.35,
            Stabilization::CoordinatedIbisOis => 0.25,
        }
    }

    /// Composes an interchangeable-mount [`BodySpec`] with a [`LensSpec`], synchronizing the
    /// pixel-critical CoC limit with the body sensor's Nyquist pitch if tighter.
    pub fn with_lens(
        id: &str,
        display_name: &str,
        body: BodySpec,
        mut lens: LensSpec,
    ) -> Result<Self, ProfileError> {
        if body.mount != MountKind::Interchangeable {
            return Err(ProfileError::FixedLensBodyCannotSwapLens);
        }
        let body_nyquist_coc = (body.sensor.nyquist_coc_um() * 10.0).round() * 0.1;
        if body_nyquist_coc > 0.0 && body_nyquist_coc < lens.coc_limit_um {
            lens.coc_limit_um = body_nyquist_coc;
        }
        let profile = Self {
            id: ProfileStr::try_from_str(id)?,
            display_name: ProfileStr::try_from_str(display_name)?,
            body,
            lens,
        };
        profile.validate()?;
        Ok(profile)
    }

    /// Returns a copy of this profile zoomed to `focal_mm` (updating aperture, MFD, step pitch,
    /// and checking phase/optics consistency).
    pub fn with_zoom_mm(&self, focal_mm: f64) -> Result<Self, ProfileError> {
        let mut out = *self;
        out.lens = self.lens.at_focal_length_mm(focal_mm)?;
        out.validate()?;
        Ok(out)
    }

    /// Returns a copy of this profile with IMU disabled (for graceful-degradation simulation/test).
    /// Also disables body IBIS (and fixed-lens OIS, which shares the body IMU), leaving the profile
    /// strictly valid under [`Self::validate`].
    pub fn without_imu(&self) -> Self {
        let mut out = *self;
        out.body.imu = ImuSpec::NONE;
        if out.body.stabilization == Stabilization::Ibis {
            out.body.stabilization = Stabilization::None;
            out.body.ibis_max_shift_um = 0.0;
        }
        if out.body.mount == MountKind::Fixed && out.lens.has_ois {
            out.lens.has_ois = false;
            out.lens.ois_max_shift_um = 0.0;
            if out.body.stabilization == Stabilization::LensOis {
                out.body.stabilization = Stabilization::None;
            }
        }
        out
    }

    /// Returns a copy of this profile with phase detection disabled (`PhaseDetectSpec::None`).
    pub fn without_phase_detect(&self) -> Self {
        let mut out = *self;
        out.body.phase_detect = PhaseDetectSpec::None;
        out
    }

    /// Validates all cross-field physical, optical, safety, and dimensional invariants.
    pub fn validate(&self) -> Result<(), ProfileError> {
        if self.id.is_empty() {
            return Err(ProfileError::EmptyField("id"));
        }
        if !self
            .id
            .as_str()
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
        {
            return Err(ProfileError::InvalidIdentifier);
        }
        if self.display_name.is_empty() {
            return Err(ProfileError::EmptyField("display_name"));
        }
        self.body.validate()?;
        self.lens.validate()?;
        if self.lens.has_ois && self.body.mount == MountKind::Fixed && !self.body.imu.present {
            return Err(ProfileError::InvalidLens(
                "fixed-lens OIS requires an onboard IMU",
            ));
        }
        Ok(())
    }
}

/// Six canonical Pareto operating modes along the `(speed, accuracy, energy)` frontier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperatingMode {
    /// Minimum time-to-lock (`alpha = 0.00`), aggressive single-shot phase/DfD termination.
    Instant,
    /// Action / street fast lock (`alpha = 0.20`), minimal confirmation overhead.
    Fast,
    /// Default knee-of-frontier trade-off (`alpha = 0.55`).
    Balanced,
    /// Tight critical-CoC confirmation with low false-lock ceiling (`alpha = 0.75`).
    Strict,
    /// Maximum critical-CoC accuracy and conservative multi-frame verification (`alpha = 1.00`).
    Precision,
    /// Battery-conscious mode (`alpha = 0.45`, minimizes motor travel & disables pre-press drive).
    LowPower,
}

impl OperatingMode {
    pub const ALL: [Self; 6] = [
        Self::Instant,
        Self::Fast,
        Self::Balanced,
        Self::Strict,
        Self::Precision,
        Self::LowPower,
    ];

    pub const fn slug(self) -> &'static str {
        match self {
            Self::Instant => "instant",
            Self::Fast => "fast",
            Self::Balanced => "balanced",
            Self::Strict => "strict",
            Self::Precision => "precision",
            Self::LowPower => "low_power",
        }
    }

    pub fn from_slug(s: &str) -> Option<Self> {
        match s {
            "instant" => Some(Self::Instant),
            "fast" => Some(Self::Fast),
            "balanced" => Some(Self::Balanced),
            "strict" => Some(Self::Strict),
            "precision" => Some(Self::Precision),
            "low_power" => Some(Self::LowPower),
            _ => None,
        }
    }

    /// Canonical speed-vs-quality weight in `[0.0, 1.0]` (`0.0` = fastest, `1.0` = highest quality).
    pub const fn quality_weight(self) -> f64 {
        match self {
            Self::Instant => 0.00,
            Self::Fast => 0.20,
            Self::Balanced => 0.55,
            Self::Strict => 0.75,
            Self::Precision => 1.00,
            Self::LowPower => 0.45,
        }
    }

    /// Whether this operating mode prioritizes minimizing actuator & idle energy.
    pub const fn is_low_power(self) -> bool {
        matches!(self, Self::LowPower)
    }
}

/// Continuous or discrete Pareto speed-vs-quality controller setting.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OperatingKnob {
    /// Continuous speed-vs-quality preference in `[0.0, 1.0]` (`0` = fastest, `1` = sharpest).
    pub quality_weight: f64,
    /// Optional low-power constraint capping speculative slew velocity and pre-press tracking.
    pub low_power: bool,
}

impl Default for OperatingKnob {
    fn default() -> Self {
        Self::from_mode(OperatingMode::Balanced)
    }
}

impl OperatingKnob {
    pub const fn from_mode(mode: OperatingMode) -> Self {
        Self {
            quality_weight: mode.quality_weight(),
            low_power: mode.is_low_power(),
        }
    }

    /// Clamps an arbitrary continuous speed-vs-quality scalar into `[0.0, 1.0]`.
    pub fn continuous(quality_weight: f64) -> Self {
        let q = if quality_weight.is_finite() {
            quality_weight.clamp(0.0, 1.0)
        } else {
            OperatingMode::Balanced.quality_weight()
        };
        Self {
            quality_weight: q,
            low_power: false,
        }
    }
}

#[inline]
fn is_pos(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

#[inline]
fn is_non_neg(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}
