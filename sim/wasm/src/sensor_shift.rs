//! Physically parameterized sensor-shift autofocus mechanics, optics, and SI-mJ voice-coil billing.
//!
//! Models the four sensor-plane actuation modes with hard physical travel, slew-rate, bandwidth,
//! duty-cycle, and flexure/voice-coil power laws:
//! - [`SensorShiftMode::Off`]: fixed sensor plane (`0 µm` X/Y/Z, `0 mJ` coil energy).
//! - [`SensorShiftMode::LateralIbis`]: X-Y voice-coil sensor shift within `±ibis_max_shift_um`
//!   providing rotational shake cancellation in dim light plus controlled half-pixel orthogonal
//!   and quadrature micro-shift that resolves horizontal-only edge blindness and attenuates
//!   periodic-stripe spatial phase aliasing.
//! - [`SensorShiftMode::AxialMicroDither`]: high-speed `±20 µm` Z back-focus two-frame micro-step
//!   giving an instant, backlash-free focus-direction sign and local slope in phase-blind outer
//!   zones and `0%`-phase cameras without oscillating the main lens group.
//! - [`SensorShiftMode::AxialVernierTrim`]: Contax-AX-style fast `±160 µm` Z voice-coil back-focus
//!   stage for fine focus convergence and continuous micro-tracking, paired with mandatory coarse
//!   lens-motor jumps and smooth desaturation/recentering for multi-millimeter travel.

use gr_af_core::{CameraProfile, Stabilization};

/// Hard physical travel limit of [`SensorShiftMode::AxialMicroDither`] (`±20.0 µm`).
pub const MAX_MICRO_DITHER_UM: f64 = 20.0;
/// Hard physical travel limit of [`SensorShiftMode::AxialVernierTrim`] (`±160.0 µm`).
pub const MAX_VERNIER_STROKE_UM: f64 = 160.0;
/// Fallback lateral shift limit (`µm`) when simulating what-if lateral shift on a non-IBIS body.
pub const WHAT_IF_LATERAL_MAX_UM: f64 = 400.0;
/// Maximum lateral voice-coil slew rate (`µm / ms`; ~180 Hz closed-loop bandwidth).
pub const MAX_LATERAL_SLEW_UM_PER_MS: f64 = 110.0;
/// Maximum axial micro-dither voice-coil slew rate (`µm / ms`; `±20 µm` in `< 1.2 ms`).
pub const MAX_DITHER_SLEW_UM_PER_MS: f64 = 36.0;
/// Maximum axial vernier voice-coil slew rate (`µm / ms`; `160 µm` in `2.0 ms`).
pub const MAX_VERNIER_SLEW_UM_PER_MS: f64 = 80.0;
/// Desaturation threshold (`µm`) above which [`SensorShiftMode::AxialVernierTrim`] offloads
/// accumulated Z offset back to the main lens actuator and recenters to save holding power.
pub const VERNIER_RECENTER_THRESHOLD_UM: f64 = 96.0;
/// Maximum safe continuous voice-coil thermal duty fraction (`85%`).
pub const MAX_COIL_DUTY_FRACTION: f64 = 0.85;
/// Reference APS-C sensor area (`mm^2`) used to scale moving sensor-assembly mass and coil power.
const REF_APSC_AREA_MM2: f64 = 23.5 * 15.6;

/// Sensor-plane actuation mode selectable independently per AF system.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum SensorShiftMode {
    /// Fixed sensor plane; all focus motion uses the main lens group.
    #[default]
    Off = 0,
    /// In-body X-Y voice-coil shift: dark-frame shake stabilization + half-pixel orthogonal/quadrature probe.
    LateralIbis = 1,
    /// Fast `±20 µm` two-frame sensor-plane Z micro-step for instant backlash-free focus-direction sign.
    AxialMicroDither = 2,
    /// Fast `±160 µm` Contax-AX-style sensor-plane Z fine-focus & continuous micro-tracking stage.
    AxialVernierTrim = 3,
}

impl SensorShiftMode {
    pub const ALL: [Self; 4] = [
        Self::Off,
        Self::LateralIbis,
        Self::AxialMicroDither,
        Self::AxialVernierTrim,
    ];

    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::LateralIbis,
            2 => Self::AxialMicroDither,
            3 => Self::AxialVernierTrim,
            _ => Self::Off,
        }
    }

    pub const fn axial_limit_um(self) -> f64 {
        match self {
            Self::Off | Self::LateralIbis => 0.0,
            Self::AxialMicroDither => MAX_MICRO_DITHER_UM,
            Self::AxialVernierTrim => MAX_VERNIER_STROKE_UM,
        }
    }

    pub const fn max_axial_slew_um_per_ms(self) -> f64 {
        match self {
            Self::Off | Self::LateralIbis => 0.0,
            Self::AxialMicroDither => MAX_DITHER_SLEW_UM_PER_MS,
            Self::AxialVernierTrim => MAX_VERNIER_SLEW_UM_PER_MS,
        }
    }
}

/// Camera-level sensor-shift hardware availability override (in expandable hardware drawer).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum SensorShiftCapability {
    /// Use the camera body's real hardware flag (X-Y IBIS native on IBIS bodies; what-if on non-IBIS).
    #[default]
    AutoFromBody = 0,
    /// Enable full X-Y + Z experimental sensor-shift stage (marked what-if on non-IBIS bodies).
    FullStageWhatIf = 1,
    /// Lock the sensor mount mechanically (disables all sensor-shift actuation even if selected).
    LockedOff = 2,
}

impl SensorShiftCapability {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::FullStageWhatIf,
            2 => Self::LockedOff,
            _ => Self::AutoFromBody,
        }
    }
}

/// Honest hardware provenance reported to the UI for every `(camera, mode, capability)` tuple.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ShiftProvenance {
    /// Sensor-shift is off (or mechanically locked off).
    #[default]
    Inactive = 0,
    /// Camera body ships real multi-axis X-Y in-body voice-coil stabilization (GR IV/III/IIIx, X100VI, FF).
    NativeLateralIbis = 1,
    /// Camera body ships X-Y IBIS, with an experimental Z back-focus voice-coil axis simulated.
    ExperimentalAxialOnIbis = 2,
    /// Camera body has no in-body sensor shift (X-T30 III, Compact); simulated as "What-if hardware".
    SimulatedWhatIf = 3,
}

impl ShiftProvenance {
    pub const fn resolve(
        profile: &CameraProfile,
        requested: SensorShiftMode,
        capability: SensorShiftCapability,
    ) -> (SensorShiftMode, Self) {
        if matches!(capability, SensorShiftCapability::LockedOff)
            || matches!(requested, SensorShiftMode::Off)
        {
            return (SensorShiftMode::Off, Self::Inactive);
        }
        let body_has_ibis = matches!(
            profile.body.stabilization,
            Stabilization::Ibis | Stabilization::CoordinatedIbisOis
        ) && profile.body.ibis_max_shift_um > 0.0;
        let prov = match (body_has_ibis, requested) {
            (true, SensorShiftMode::LateralIbis) => Self::NativeLateralIbis,
            (true, SensorShiftMode::AxialMicroDither | SensorShiftMode::AxialVernierTrim) => {
                Self::ExperimentalAxialOnIbis
            }
            (false, _) => Self::SimulatedWhatIf,
            (true, SensorShiftMode::Off) => Self::Inactive,
        };
        (requested, prov)
    }
}

/// Causal two-frame Z micro-dither observation result (zero ground-truth access).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MicroDitherReading {
    /// `true` once both `+d` and `-d` micro-step frames have been observed at the same lens pose.
    pub valid: bool,
    /// Signed estimated defocus `z_target - z_lens` (`µm`, positive = focus closer).
    pub defocus_um: f64,
    /// Calibrated 1-sigma uncertainty (`µm`) derived from local contrast SNR and dither step size.
    pub sigma_um: f64,
    /// Direction sign confidence in `[0.0, 1.0]`.
    pub confidence: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct DitherPairState {
    phase: u8,
    anchor_lens_pulse: i32,
    pos_z_um: f64,
    pos_fv_hi: f64,
    pos_fv_lo: f64,
    last_reading: MicroDitherReading,
    failed_pairs: u8,
}

/// Real-time physical sensor-shift stage state and SI-mJ energy ledger for one camera instance.
#[derive(Debug, Clone)]
pub struct SensorShiftStage {
    pub active_mode: SensorShiftMode,
    pub provenance: ShiftProvenance,
    /// Moving sensor-assembly mass multiplier relative to APS-C (`~1.0` APS-C, `~2.36` full-frame).
    mass_scale: f64,
    /// Sensor pixel pitch (`µm`) for half-pixel orthogonal lateral probe steps.
    pixel_pitch_um: f64,
    /// Focal length (`mm`) for converting rotational shake into lateral sensor compensation.
    focal_length_mm: f64,
    /// Maximum legal lateral shift magnitude (`µm`).
    lateral_max_um: f64,
    /// Maximum legal axial Z shift magnitude (`µm`).
    axial_max_um: f64,
    /// Current lateral `(x, y)` sensor shift (`µm`).
    pub xy_um: [f64; 2],
    /// Current axial Z back-focus shift (`µm`, positive = sensor shifted back = closer focus).
    pub z_um: f64,
    /// Most recent commanded axial Z target (`µm`, bounded to stroke) for settle detection.
    axial_goal_um: f64,
    /// Physical axial voice-coil transit time (`ms`) on the most recent axial move.
    pub last_axial_move_ms: f64,
    /// Peak absolute axial shift reached during current episode (`µm`).
    pub peak_abs_z_um: f64,
    /// Peak absolute lateral shift reached during current episode (`µm`).
    pub peak_abs_xy_um: f64,
    /// Quadrature phase toggle (`0` or `1`) for half-pixel orthogonal/anti-alias shift.
    quadrature_phase: u8,
    /// Cumulative active X-Y and Z coil drive times (`ms`) and elapsed active episode time (`ms`).
    active_drive_ms: f64,
    axial_drive_ms: f64,
    elapsed_ms: f64,
    /// Cumulative voice-coil electrical energy billed during active focus (`mJ`).
    pub coil_energy_mj: f64,
    /// Instantaneous voice-coil power on the latest frame (`mW`).
    pub last_power_mw: f64,
    /// Number of times a coarse target exceeded `±axial_max_um` and had to be handed to the lens.
    pub coarse_handoffs: u32,
    /// Number of smooth recentering offloads performed by `AxialVernierTrim`.
    pub recenter_count: u32,
    /// Hard invariant violation counters (must always remain `0`).
    pub stroke_violations: u32,
    pub slew_violations: u32,
    pub duty_violations: u32,
    lateral_stepped_this_tick: bool,
    dither: DitherPairState,
}

impl SensorShiftStage {
    pub fn new(
        profile: &CameraProfile,
        requested: SensorShiftMode,
        capability: SensorShiftCapability,
    ) -> Self {
        let (active_mode, provenance) = ShiftProvenance::resolve(profile, requested, capability);
        let area_mm2 = (profile.body.sensor.width_mm * profile.body.sensor.height_mm).max(20.0);
        let mass_scale = (area_mm2 / REF_APSC_AREA_MM2).clamp(0.45, 3.2);
        let lateral_max_um = match active_mode {
            SensorShiftMode::LateralIbis | SensorShiftMode::AxialVernierTrim => {
                if profile.body.ibis_max_shift_um > 1.0 {
                    profile.body.ibis_max_shift_um.min(1_200.0)
                } else {
                    WHAT_IF_LATERAL_MAX_UM
                }
            }
            SensorShiftMode::Off | SensorShiftMode::AxialMicroDither => 0.0,
        };
        let axial_max_um = active_mode.axial_limit_um();
        Self {
            active_mode,
            provenance,
            mass_scale,
            pixel_pitch_um: profile.body.sensor.pixel_pitch_um.clamp(1.0, 12.0),
            focal_length_mm: profile.lens.focal_length_mm.clamp(4.0, 600.0),
            lateral_max_um,
            axial_max_um,
            xy_um: [0.0, 0.0],
            z_um: 0.0,
            axial_goal_um: 0.0,
            last_axial_move_ms: 0.0,
            peak_abs_z_um: 0.0,
            peak_abs_xy_um: 0.0,
            quadrature_phase: 0,
            active_drive_ms: 0.0,
            axial_drive_ms: 0.0,
            elapsed_ms: 0.0,
            coil_energy_mj: 0.0,
            last_power_mw: 0.0,
            coarse_handoffs: 0,
            recenter_count: 0,
            stroke_violations: 0,
            slew_violations: 0,
            duty_violations: 0,
            lateral_stepped_this_tick: false,
            dither: DitherPairState::default(),
        }
    }

    pub fn reset_episode(&mut self) {
        self.xy_um = [0.0, 0.0];
        self.z_um = 0.0;
        self.axial_goal_um = 0.0;
        self.last_axial_move_ms = 0.0;
        self.peak_abs_z_um = 0.0;
        self.peak_abs_xy_um = 0.0;
        self.quadrature_phase = 0;
        self.active_drive_ms = 0.0;
        self.axial_drive_ms = 0.0;
        self.elapsed_ms = 0.0;
        self.coil_energy_mj = 0.0;
        self.last_power_mw = 0.0;
        self.coarse_handoffs = 0;
        self.recenter_count = 0;
        self.stroke_violations = 0;
        self.slew_violations = 0;
        self.duty_violations = 0;
        self.lateral_stepped_this_tick = false;
        self.dither = DitherPairState::default();
    }

    /// True while the axial voice-coil stage is still slewing toward its commanded offset or is
    /// mid-dither (within 1.5 µm physical settle tolerance once arrived).
    pub fn is_axial_in_transit(&self) -> bool {
        self.dither.phase != 0
            || (matches!(
                self.active_mode,
                SensorShiftMode::AxialMicroDither | SensorShiftMode::AxialVernierTrim
            ) && (self.axial_goal_um - self.z_um).abs() > 1.5)
    }

    pub const fn axial_limit_um(&self) -> f64 {
        self.axial_max_um
    }

    pub const fn lateral_limit_um(&self) -> f64 {
        self.lateral_max_um
    }

    pub fn duty_fraction(&self) -> f64 {
        if self.elapsed_ms <= 1e-6 {
            0.0
        } else {
            (self.active_drive_ms.max(self.axial_drive_ms) / self.elapsed_ms).clamp(0.0, 1.0)
        }
    }

    /// True when active lateral X-Y gyro shake compensation is engaged (`LateralIbis` or full
    /// 3-axis X-Y + Z `AxialVernierTrim`).
    pub const fn has_lateral_stabilization(&self) -> bool {
        matches!(
            self.active_mode,
            SensorShiftMode::LateralIbis | SensorShiftMode::AxialVernierTrim
        )
    }

    /// Residual rotational smear multiplier after closed-loop X-Y IBIS (`1.0` = unstabilized).
    ///
    /// Physically bounded by `lateral_max_um`: tiny handheld tremor (`<= 0.35 rad/s`) is suppressed
    /// by ~3.6 stops (`0.08×`), moderate pan partially saturates the stage, and fast whip-pans
    /// (`> 1.5 rad/s`) saturate `±ibis_max_shift_um` and pass through unstabilized.
    pub fn gyro_smear_factor(&self, gyro_rad_s: [f64; 2], exposure_ms: f64) -> f64 {
        if !self.has_lateral_stabilization() || self.lateral_max_um <= 0.0 {
            return 1.0;
        }
        let omega = gyro_rad_s[0].hypot(gyro_rad_s[1]);
        if !omega.is_finite() || omega <= 1e-5 {
            return 1.0;
        }
        let required_shift_um = omega * (exposure_ms.max(1.0) * 1e-3) * self.focal_length_mm * 1e3;
        if required_shift_um <= self.lateral_max_um * 0.75 {
            // Closed-loop voice-coil servo residual (~8–15% depending on angular rate).
            (0.08 + 0.14 * (omega / 0.8).min(1.0)).clamp(0.08, 1.0)
        } else {
            let compensated = (self.lateral_max_um * 0.85) / required_shift_um.max(1e-6);
            (1.0 - 0.82 * compensated).clamp(0.12, 1.0)
        }
    }

    /// Orthogonal half-pixel shift coupling (`0.0..=0.58`) converting pure horizontal edges into
    /// phase-correlatable quadrature gradients and suppressing periodic-stripe spatial aliasing.
    pub fn lateral_orthogonal_gain(&self, gyro_omega_rad_s: f64) -> f64 {
        if !self.has_lateral_stabilization() {
            return 0.0;
        }
        // During rapid panning (> 1.1 rad/s), sub-pixel quadrature pairing degrades gracefully.
        let motion_atten = (1.0 - (gyro_omega_rad_s / 1.35).clamp(0.0, 1.0)).max(0.0);
        0.58 * motion_atten
    }

    /// Updates lateral X-Y stage position and bills realistic X-Y voice-coil mJ for one tick.
    pub fn step_lateral(
        &mut self,
        gyro_rad_s: [f64; 2],
        exposure_ms: f64,
        frame_dt_ms: f64,
        active: bool,
    ) {
        let dt = frame_dt_ms.clamp(0.5, 250.0);
        if !self.has_lateral_stabilization() {
            self.xy_um = [0.0, 0.0];
            if matches!(self.active_mode, SensorShiftMode::Off) {
                self.last_power_mw = 0.0;
            }
            return;
        }
        self.elapsed_ms += dt;
        self.lateral_stepped_this_tick = true;
        if !active {
            // Smoothly park when idle/asleep (`0 mW` coil hold when parked on flexures).
            self.move_xy_clamped([0.0, 0.0], dt, false);
            return;
        }
        self.quadrature_phase ^= 1;
        let exp_s = exposure_ms.clamp(0.5, 133.4) * 1e-3;
        // Counter-shift for rotational tremor + alternating 0.5-pixel diagonal quadrature probe.
        let half_px = 0.5
            * self.pixel_pitch_um
            * if self.quadrature_phase == 1 {
                1.0
            } else {
                -1.0
            };
        let req_x = (-gyro_rad_s[0] * exp_s * self.focal_length_mm * 1e3 + half_px)
            .clamp(-self.lateral_max_um, self.lateral_max_um);
        let req_y = (-gyro_rad_s[1] * exp_s * self.focal_length_mm * 1e3 + half_px)
            .clamp(-self.lateral_max_um, self.lateral_max_um);
        self.move_xy_clamped([req_x, req_y], dt, true);
    }

    fn move_xy_clamped(&mut self, target_xy: [f64; 2], dt_ms: f64, bill_hold: bool) {
        let max_step = MAX_LATERAL_SLEW_UM_PER_MS * dt_ms;
        let dx_raw = target_xy[0].clamp(-self.lateral_max_um, self.lateral_max_um) - self.xy_um[0];
        let dy_raw = target_xy[1].clamp(-self.lateral_max_um, self.lateral_max_um) - self.xy_um[1];
        let dist = dx_raw.hypot(dy_raw);
        let (cand_dx, cand_dy) = if dist > max_step && dist > 1e-9 {
            let s = max_step / dist;
            (dx_raw * s, dy_raw * s)
        } else {
            (dx_raw, dy_raw)
        };
        let cand_mag = cand_dx.hypot(cand_dy);
        let projected_drive_ms = if cand_mag > 0.05 {
            (cand_mag / MAX_LATERAL_SLEW_UM_PER_MS).clamp(0.25, dt_ms * 0.50)
        } else {
            0.0
        };
        // Gate active lateral slew *before* moving the stage if projected thermal duty would
        // approach the voice-coil cap; every executed move is billed and accounted honestly.
        let duty_yield = cand_mag > 0.05
            && self.elapsed_ms > 50.0
            && self.active_drive_ms + projected_drive_ms
                > self.elapsed_ms * (MAX_COIL_DUTY_FRACTION * 0.92);
        let (dx, dy) = if duty_yield {
            (0.0, 0.0)
        } else {
            (cand_dx, cand_dy)
        };
        self.xy_um[0] = (self.xy_um[0] + dx).clamp(-self.lateral_max_um, self.lateral_max_um);
        self.xy_um[1] = (self.xy_um[1] + dy).clamp(-self.lateral_max_um, self.lateral_max_um);
        let step_mag = dx.hypot(dy);
        let mag = self.xy_um[0].hypot(self.xy_um[1]);
        self.peak_abs_xy_um = self.peak_abs_xy_um.max(mag);
        if self.xy_um[0].abs() > self.lateral_max_um + 1e-6
            || self.xy_um[1].abs() > self.lateral_max_um + 1e-6
        {
            self.stroke_violations += 1;
        }
        if step_mag > max_step + 1e-5 {
            self.slew_violations += 1;
        }
        if bill_hold || step_mag > 0.05 {
            let frac = if self.lateral_max_um > 0.0 {
                (mag / self.lateral_max_um).clamp(0.0, 1.0)
            } else {
                0.0
            };
            // X-Y voice-coil suspension bias (~24 mW APS-C) + flexure deflection I^2*R + dynamic move mJ.
            let hold_mw = self.mass_scale * (24.0 + 72.0 * frac * frac);
            let move_mj = if step_mag > 0.05 {
                self.mass_scale * (0.0035 * step_mag + 0.14)
            } else {
                0.0
            };
            let e_mj = hold_mw * (dt_ms * 1e-3) + move_mj;
            self.coil_energy_mj += e_mj;
            self.last_power_mw = e_mj / (dt_ms * 1e-3);
            if step_mag > 0.05 {
                let drive_ms = (step_mag / MAX_LATERAL_SLEW_UM_PER_MS).clamp(0.25, dt_ms * 0.50);
                self.active_drive_ms += drive_ms;
            }
            self.check_duty_guard();
        } else {
            self.last_power_mw = 0.0;
        }
    }

    /// Feeds the latest causal noisy contrast observation into the `±20 µm` two-frame axial
    /// micro-dither estimator and returns any newly completed direction/defocus reading.
    pub fn observe_micro_dither(
        &mut self,
        lens_pulse: i32,
        fv_hi: f64,
        fv_lo: f64,
        noise_floor: f64,
        crit_half_dof_um: f64,
    ) -> MicroDitherReading {
        if !matches!(
            self.active_mode,
            SensorShiftMode::AxialMicroDither | SensorShiftMode::AxialVernierTrim
        ) {
            return MicroDitherReading::default();
        }
        if self.dither.anchor_lens_pulse != lens_pulse {
            self.dither.phase = 0;
            self.dither.failed_pairs = 0;
            self.dither.last_reading = MicroDitherReading::default();
            return MicroDitherReading::default();
        }
        if self.dither.phase == 1 {
            self.dither.pos_fv_hi = fv_hi.max(0.0);
            self.dither.pos_fv_lo = fv_lo.max(0.0);
            return MicroDitherReading::default();
        }
        if self.dither.phase == 2 {
            let dz = (self.dither.pos_z_um - self.z_um).abs();
            self.dither.phase = 0;
            if dz < 4.0 {
                return MicroDitherReading::default();
            }
            let nf = noise_floor.max(0.35);
            let hi_p = (self.dither.pos_fv_hi - 0.6 * nf).max(1e-3);
            let hi_m = (fv_hi.max(0.0) - 0.6 * nf).max(1e-3);
            let lo_p = (self.dither.pos_fv_lo - 0.5 * nf).max(1e-3);
            let lo_m = (fv_lo.max(0.0) - 0.5 * nf).max(1e-3);
            let hi_mean = 0.5 * (hi_p + hi_m);
            let lo_mean = 0.5 * (lo_p + lo_m);
            let snr_hi = hi_mean / nf;
            let snr_lo = lo_mean / nf;
            if snr_hi < 0.90 && snr_lo < 1.10 {
                self.dither.failed_pairs = self.dither.failed_pairs.saturating_add(1);
                return MicroDitherReading::default();
            }
            // Exact Gaussian focus-curve log-slope inversion:
            // FV(z) = A * exp(-(z - z*)^2 / (2 * w^2)) => z* - z0 = w^2 * ln(FV+/FV-) / dz.
            // Use high-band near focus and low-band in moderate/wide blur (strictly causal!).
            let dof_scale = (crit_half_dof_um / 14.0).clamp(0.45, 3.2);
            let w_hi = 40.0 * dof_scale;
            let w_lo = 165.0 * dof_scale;
            let log_hi = (hi_p / hi_m).ln().clamp(-2.5, 2.5);
            let log_lo = (lo_p / lo_m).ln().clamp(-2.5, 2.5);
            let est_hi = (w_hi * w_hi * log_hi / dz).clamp(-900.0, 900.0);
            let est_lo = (w_lo * w_lo * log_lo / dz).clamp(-2_200.0, 2_200.0);
            // Blend toward high-band when sharp high-frequency contrast is already prominent,
            // and toward low-band when heavily defocused (`hi_mean << lo_mean`).
            let sharpness_ratio = (hi_mean / lo_mean.max(1e-3)).clamp(0.0, 1.0);
            let alpha_hi = if snr_hi > 1.25 && sharpness_ratio > 0.34 {
                ((sharpness_ratio - 0.26) / 0.42).clamp(0.20, 0.95)
            } else {
                0.0
            };
            let center_z = 0.5 * (self.dither.pos_z_um + self.z_um);
            let snr_eff = snr_hi.max(snr_lo);
            // Bound single-pair dither step by measured SNR so low-light photon noise on wide-DoF
            // lenses (e.g. 15 mm f/3.5 at EV -1.5) never flings the lens into the macro rail (`B4`).
            let max_pair_jump = if snr_eff < 4.0 {
                (crit_half_dof_um.max(12.0) * (2.2 + 1.35 * snr_eff)).clamp(90.0, 480.0)
            } else {
                1_400.0
            };
            let mut raw_defocus = (alpha_hi * est_hi + (1.0 - alpha_hi) * est_lo + center_z)
                .clamp(-max_pair_jump, max_pair_jump);
            // In wide Lorentzian blur (`alpha_hi == 0`, low high-band contrast), log-slope gives
            // exact sign while flattening magnitude: maintain brisk approach stride toward the peak.
            if alpha_hi < 0.05 && log_lo.abs() > 0.015 && sharpness_ratio < 0.36 && snr_eff >= 1.8 {
                let min_stride = (crit_half_dof_um * 4.2).clamp(60.0, 210.0);
                if raw_defocus.abs() < min_stride {
                    raw_defocus = log_lo.signum() * min_stride;
                }
            }
            let diff_z = ((hi_p - hi_m).abs().max((lo_p - lo_m).abs())) / (0.32 * nf);
            let conf = ((snr_eff / (snr_eff + 1.8)) * (diff_z / (diff_z + 1.1)).clamp(0.15, 1.0))
                .clamp(0.0, 0.96);
            let valid = conf >= 0.16 && diff_z >= 0.50;
            if valid {
                self.dither.failed_pairs = 0;
            } else {
                self.dither.failed_pairs = self.dither.failed_pairs.saturating_add(1);
            }
            let sigma = (crit_half_dof_um.max(12.0) * (1.15 + 1.9 / snr_eff.sqrt())
                + 0.20 * raw_defocus.abs())
            .clamp(8.0, 650.0);
            let reading = MicroDitherReading {
                valid,
                defocus_um: raw_defocus,
                sigma_um: sigma,
                confidence: conf,
            };
            self.dither.last_reading = reading;
            return reading;
        }
        MicroDitherReading::default()
    }

    /// Commands the next frame's `±20 µm` micro-dither step (`+d` then `-d`, never exceeding
    /// `MAX_MICRO_DITHER_UM` or the active thermal duty cap) at `lens_pulse`.
    pub fn arm_micro_dither(
        &mut self,
        lens_pulse: i32,
        crit_half_dof_um: f64,
        frame_dt_ms: f64,
    ) -> bool {
        if !matches!(
            self.active_mode,
            SensorShiftMode::AxialMicroDither | SensorShiftMode::AxialVernierTrim
        ) {
            return false;
        }
        // Respect voice-coil thermal duty headroom.
        if self.elapsed_ms > 40.0 && self.duty_fraction() > MAX_COIL_DUTY_FRACTION * 0.75 {
            self.recenter_axial(frame_dt_ms);
            return false;
        }
        // After 2 inconclusive dither pairs at the same lens pulse, yield cleanly to coarse bracket.
        if self.dither.anchor_lens_pulse == lens_pulse && self.dither.failed_pairs >= 2 {
            self.recenter_axial(frame_dt_ms);
            return false;
        }
        let amp = (0.95 * crit_half_dof_um).clamp(10.0, MAX_MICRO_DITHER_UM.min(self.axial_max_um));
        if self.dither.anchor_lens_pulse != lens_pulse || self.dither.phase == 0 {
            let center = if matches!(self.active_mode, SensorShiftMode::AxialVernierTrim)
                && self.dither.failed_pairs == 0
            {
                self.z_um.clamp(
                    -(self.axial_max_um - amp).max(0.0),
                    (self.axial_max_um - amp).max(0.0),
                )
            } else {
                0.0
            };
            let target = (center + amp).clamp(-self.axial_max_um, self.axial_max_um);
            self.move_axial_clamped(target, frame_dt_ms);
            self.dither.anchor_lens_pulse = lens_pulse;
            self.dither.phase = 1;
            self.dither.pos_z_um = self.z_um;
            true
        } else if self.dither.phase == 1 {
            let target =
                (self.dither.pos_z_um - 2.0 * amp).clamp(-self.axial_max_um, self.axial_max_um);
            self.move_axial_clamped(target, frame_dt_ms);
            self.dither.phase = 2;
            true
        } else {
            self.dither.phase = 0;
            false
        }
    }

    /// Cancels any active micro-dither and smoothly recenters `z_um -> 0.0` (e.g. on lock or lens jump).
    pub fn recenter_axial(&mut self, frame_dt_ms: f64) {
        self.dither.phase = 0;
        if self.axial_max_um <= 0.0 {
            self.z_um = 0.0;
            return;
        }
        if self.z_um.abs() > 0.05 {
            self.move_axial_clamped(0.0, frame_dt_ms);
        } else {
            self.z_um = 0.0;
            self.lateral_stepped_this_tick = false;
            if !self.has_lateral_stabilization() {
                self.last_power_mw = 0.0;
            }
        }
    }

    /// Splits a desired combined focus extension `desired_total_z_um` between the fast `±160 µm`
    /// axial sensor-plane vernier and the coarse main lens motor:
    /// - Small residuals within `±160 µm` (and below recenter threshold when holding) are snapped
    ///   in `< 2 ms` by the sensor voice-coil alone with zero gear backlash (`need_lens_move = false`).
    /// - Large jumps (e.g. Macro-to-Street `> 1,000 µm`) are immediately handed off to the main
    ///   lens actuator (`coarse_handoffs += 1`) while the sensor stage recenters toward `0 µm`.
    /// - Sustained deflection past `VERNIER_RECENTER_THRESHOLD_UM` (`96 µm`) smoothly offloads to
    ///   the lens (`recenter_count += 1`) so the vernier keeps bidirectional headroom and avoids
    ///   continuous peak coil holding draw.
    pub fn plan_vernier_split(
        &mut self,
        desired_total_z_um: f64,
        est_lens_opt_z_um: f64,
        frame_dt_ms: f64,
        allow_recenter_offload: bool,
    ) -> (bool, f64) {
        if !matches!(self.active_mode, SensorShiftMode::AxialVernierTrim)
            || !desired_total_z_um.is_finite()
            || !est_lens_opt_z_um.is_finite()
        {
            return (true, desired_total_z_um);
        }
        self.dither.phase = 0;
        let residual_um = desired_total_z_um - est_lens_opt_z_um;
        let limit = self.axial_max_um;
        // Guard thermal duty: if near cap, offload cleanly to main lens and recenter.
        if self.elapsed_ms > 40.0 && self.duty_fraction() > MAX_COIL_DUTY_FRACTION * 0.78 {
            self.recenter_count += 1;
            self.move_axial_clamped(0.0, frame_dt_ms);
            return (true, desired_total_z_um);
        }
        if residual_um.abs() <= limit {
            // If held far off-center during continuous tracking, hand coarse offset to lens and
            // recenter smoothly while keeping `z_lens + z_sensor == desired_total_z_um`.
            if allow_recenter_offload && residual_um.abs() > VERNIER_RECENTER_THRESHOLD_UM {
                self.recenter_count += 1;
                // Hold the in-stroke residual on this frame and queue recentering to 0 µm for
                // `advance_pending_axial`, which runs alongside `LensPlant::advance` at the start
                // of the next tick so `z_lens + z_sensor` stays at `desired_total_z_um` without a
                // 1-frame defocus drop before the lens steps.
                self.move_axial_clamped(residual_um, frame_dt_ms);
                self.axial_goal_um = 0.0;
                return (true, desired_total_z_um);
            }
            self.move_axial_clamped(residual_um, frame_dt_ms);
            (false, est_lens_opt_z_um)
        } else {
            // Coarse travel exceeds physical ±160 µm sensor stroke: mandatory lens-motor handoff!
            // Recenter sensor toward 0 µm during the coarse lens slew so full ±160 µm fine-trim
            // margin is ready for final backlash-free convergence on arrival.
            self.coarse_handoffs += 1;
            self.move_axial_clamped(0.0, frame_dt_ms);
            (true, desired_total_z_um)
        }
    }

    /// Directly trims residual error at the current lens position (e.g. post-lens-step quantization
    /// & backlash polish), strictly clamped to `[-axial_max_um, +axial_max_um]` and slew limits.
    pub fn apply_vernier_trim(&mut self, target_z_um: f64, frame_dt_ms: f64) {
        if !matches!(self.active_mode, SensorShiftMode::AxialVernierTrim) {
            return;
        }
        self.dither.phase = 0;
        let clamped = if target_z_um.is_finite() {
            target_z_um.clamp(-self.axial_max_um, self.axial_max_um)
        } else {
            0.0
        };
        self.move_axial_clamped(clamped, frame_dt_ms);
    }

    /// Advances any unfinished axial voice-coil slew toward `axial_goal_um` at the start of a
    /// sub-tick and clears stale `last_axial_move_ms` when no axial displacement occurs.
    pub fn advance_pending_axial(&mut self, sub_dt_ms: f64) {
        self.last_axial_move_ms = 0.0;
        if self.axial_max_um > 0.0 && (self.axial_goal_um - self.z_um).abs() > 0.25 {
            self.move_axial_clamped(self.axial_goal_um, sub_dt_ms);
        }
    }

    /// Clears any active micro-dither phase without erasing `last_axial_move_ms` or `axial_goal_um`.
    pub fn cancel_dither(&mut self) {
        self.dither.phase = 0;
    }

    /// Freezes the sensor-shift stage after a completed Single-Shot (AF-S) lock or during Focus
    /// Lock (AF-L): cancels any micro-dither, preserves any still-in-flight `axial_goal_um` until
    /// physical arrival (`advance_pending_axial`), and resets instantaneous coil power to `0.0 mW`.
    pub fn freeze_post_lock(&mut self) {
        self.lateral_stepped_this_tick = false;
        self.dither.phase = 0;
        if (self.axial_goal_um - self.z_um).abs() <= 0.25 {
            self.axial_goal_um = self.z_um;
        }
        self.last_axial_move_ms = 0.0;
        self.last_power_mw = 0.0;
    }

    /// Bills holding power for one frame while `AxialVernierTrim` holds a non-zero Z offset.
    /// Returns `true` if thermal duty protection required recentering `z_um` to `0.0` so the
    /// caller can offload the released axial offset onto the main lens motor seamlessly.
    pub fn hold_axial_tick(&mut self, frame_dt_ms: f64, active: bool) -> bool {
        if !matches!(
            self.active_mode,
            SensorShiftMode::AxialMicroDither | SensorShiftMode::AxialVernierTrim
        ) {
            self.lateral_stepped_this_tick = false;
            return false;
        }
        if !active {
            self.recenter_axial(frame_dt_ms);
            return false;
        }
        let had_lateral = self.lateral_stepped_this_tick;
        self.lateral_stepped_this_tick = false;
        let dt = frame_dt_ms.clamp(0.5, 250.0);
        if !had_lateral {
            self.elapsed_ms += dt;
            self.last_power_mw = 0.0;
        }
        if self.z_um.abs() > 0.1 {
            // Respect Z-coil thermal duty: if sustained spring hold approaches duty cap, signal
            // caller to offload onto the main lens motor and park cleanly at `0.0 µm`.
            let frac = (self.z_um.abs() / self.axial_max_um.max(1.0)).clamp(0.0, 1.0);
            let add_drive_ms = dt * (0.08 + 0.32 * frac * frac);
            if self.elapsed_ms > 50.0
                && self.axial_drive_ms + add_drive_ms
                    > self.elapsed_ms * (MAX_COIL_DUTY_FRACTION * 0.86)
            {
                self.z_um = 0.0;
                self.recenter_count += 1;
                return true;
            }
            let hold_mw = self.axial_hold_power_mw(self.z_um);
            let e_mj = hold_mw * (dt * 1e-3);
            self.coil_energy_mj += e_mj;
            self.last_power_mw += hold_mw;
            self.axial_drive_ms += add_drive_ms;
            self.check_duty_guard();
        }
        false
    }

    fn axial_hold_power_mw(&self, z_um: f64) -> f64 {
        match self.active_mode {
            SensorShiftMode::Off | SensorShiftMode::LateralIbis => 0.0,
            SensorShiftMode::AxialMicroDither => {
                let frac = (z_um.abs() / MAX_MICRO_DITHER_UM).clamp(0.0, 1.0);
                self.mass_scale * (18.0 + 48.0 * frac * frac)
            }
            SensorShiftMode::AxialVernierTrim => {
                // Holding sensor assembly against Z-flexure stiffness k_z: I ∝ |z|, P = I^2 R ∝ z^2.
                // APS-C: ~34 mW servo bias + up to 226 mW at full ±160 µm (~260 mW peak; ~610 mW FF).
                let frac = (z_um.abs() / MAX_VERNIER_STROKE_UM).clamp(0.0, 1.0);
                self.mass_scale * (34.0 + 226.0 * frac * frac)
            }
        }
    }

    fn move_axial_clamped(&mut self, requested_z_um: f64, frame_dt_ms: f64) {
        let had_lateral = self.lateral_stepped_this_tick;
        self.lateral_stepped_this_tick = false;
        let dt = frame_dt_ms.clamp(0.5, 250.0);
        if !had_lateral {
            self.elapsed_ms += dt;
            self.last_power_mw = 0.0;
        }
        let max_slew = self.active_mode.max_axial_slew_um_per_ms();
        let max_delta = max_slew * dt;
        let bounded = requested_z_um.clamp(-self.axial_max_um, self.axial_max_um);
        self.axial_goal_um = bounded;
        let delta = (bounded - self.z_um).clamp(-max_delta, max_delta);
        let new_z = (self.z_um + delta).clamp(-self.axial_max_um, self.axial_max_um);
        let step_abs = (new_z - self.z_um).abs();
        self.z_um = new_z;
        self.peak_abs_z_um = self.peak_abs_z_um.max(new_z.abs());

        if self.z_um.abs() > self.axial_max_um + 1e-6 {
            self.stroke_violations += 1;
        }
        if step_abs > max_delta + 1e-5 {
            self.slew_violations += 1;
        }

        let move_time_ms = if max_slew > 0.0 {
            (step_abs / max_slew).clamp(0.0, dt * 0.72)
        } else {
            0.0
        };
        self.last_axial_move_ms = move_time_ms;
        let hold_mw = self.axial_hold_power_mw(new_z);
        // Dynamic voice-coil copper + acceleration dissipation (`~0.85 mJ` per ±20 µm dither step,
        // `~4.8 mJ` per full 160 µm vernier snap on APS-C; scales with sensor-assembly mass).
        let dyn_mj = if step_abs > 0.05 {
            let per_um = match self.active_mode {
                SensorShiftMode::AxialMicroDither => 0.024,
                SensorShiftMode::AxialVernierTrim => 0.028,
                SensorShiftMode::Off | SensorShiftMode::LateralIbis => 0.0,
            };
            self.mass_scale * (0.28 + per_um * step_abs)
        } else {
            0.0
        };
        let total_mj = hold_mw * (dt * 1e-3) + dyn_mj;
        self.coil_energy_mj += total_mj;
        self.last_power_mw += total_mj / (dt * 1e-3);
        let hold_frac = if self.axial_max_um > 0.0 {
            (new_z.abs() / self.axial_max_um).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let duty_ms = (move_time_ms + dt * 0.20 * hold_frac * hold_frac).min(dt * 0.48);
        self.axial_drive_ms += duty_ms;
        self.check_duty_guard();
    }

    fn check_duty_guard(&mut self) {
        if self.elapsed_ms >= 100.0 && self.duty_fraction() > MAX_COIL_DUTY_FRACTION + 1e-6 {
            self.duty_violations += 1;
        }
    }
}
