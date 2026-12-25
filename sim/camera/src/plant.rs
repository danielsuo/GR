use gr_af_core::MotorDir;
use gr_fw::{CameraSpec, LensSpec};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Configuration for the discrete-pulse stepping-motor & leadscrew plant.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlantConfig {
    pub lens: LensSpec,
    /// Image-plane optical shift per pulse in micrometers.
    pub um_per_pulse: f64,
    /// True physical deadband backlash in pulses (may differ from nominal `lens.backlash_pulses`
    /// to model thermal/wear drift `ε_B`).
    pub true_backlash_pulses: u16,
    /// Fixed mechanical damping settle after a non-flyby stop (ms), added to `settle_pulses` time.
    pub base_settle_ms: f64,
    /// Extra mechanical dwell/settle on a direction reversal (ms), on top of lash-pulse travel.
    pub reversal_settle_ms: f64,
}

impl PlantConfig {
    pub fn from_spec(spec: &CameraSpec) -> Self {
        let reversal_settle_ms = if spec.lens.settle_pulses <= 5 {
            10.0
        } else {
            18.0
        };
        Self {
            lens: spec.lens,
            um_per_pulse: spec.nominal_um_per_pulse(),
            true_backlash_pulses: spec.lens.backlash_pulses,
            base_settle_ms: 2.0,
            reversal_settle_ms,
        }
    }

    /// Constructs an actuator plant directly from any camera-agnostic [`gr_af_core::CameraProfile`],
    /// supporting unit-focus & internal-focus steppers, low-lash VCMs, linear motors, and piezos.
    pub fn from_profile(profile: &gr_af_core::CameraProfile) -> Self {
        let act = profile.actuator();
        let lens = crate::profile_loader::fw_lens_from_profile(profile);
        let reversal_settle_ms = if !act.requires_anti_backlash() {
            // Near-zero-lash VCM / linear / piezo drives have no gear-train reversal slap.
            0.0
        } else if act.settle_steps <= 5 {
            10.0
        } else {
            18.0
        };
        Self {
            lens,
            um_per_pulse: profile.nominal_um_per_step(),
            true_backlash_pulses: act.backlash_steps.round().clamp(0.0, 1024.0) as u16,
            base_settle_ms: act.settle_ms(),
            reversal_settle_ms,
        }
    }

    pub fn with_backlash_drift(mut self, drift_pulses: i32) -> Self {
        let b = (i32::from(self.lens.backlash_pulses) + drift_pulses).clamp(0, 128);
        self.true_backlash_pulses = b as u16;
        self
    }

    /// Nominal backlash deadband width in micrometers.
    pub fn true_backlash_um(&self) -> f64 {
        f64::from(self.true_backlash_pulses) * self.um_per_pulse
    }
}

/// Telemetry returned by a single [`LeadscrewPlant::move_to`] call.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MoveReceipt {
    pub applied_target_pulse: i32,
    pub applied_pps: u16,
    pub motor_pulses_moved: u32,
    pub optical_pulses_moved: i32,
    pub reversed: bool,
    pub pulse_clamped: bool,
    pub pps_clamped: bool,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum SafetyBoundsViolation {
    #[error("motor pulse {pulse} exceeded soft bounds [{min}, {max}]")]
    MotorOutOfSoftBounds { pulse: i32, min: i16, max: i16 },
    #[error("optical pulse {pulse} hit or exceeded hard stops [{min}, {max}]")]
    OpticalOutOfHardStops { pulse: i32, min: i16, max: i16 },
    #[error("applied stepping rate {pps} exceeded max_slew_pps {max}")]
    PpsExceeded { pps: u16, max: u16 },
}

/// Exact discrete-pulse leadscrew plant using the Krasnosel'skii-Pokrovskii play operator.
///
/// Canonical `+1` (`MotorDir::Near`) flank convention:
/// - Invariant: `motor_pulse <= optical_pulse <= motor_pulse + B`.
/// - Engaged on `Near` flank: `optical_pulse == motor_pulse`.
/// - Engaged on `Far` flank: `optical_pulse == motor_pulse + B`.
/// - Reversing direction consumes *exact* `B` pulses with zero optical movement before the
///   opposite flank engages, and partial reversals inside the deadband are tracked accurately.
#[derive(Debug, Clone)]
pub struct LeadscrewPlant {
    cfg: PlantConfig,
    motor_pulse: i32,
    optical_pulse: i32,
    dir: MotorDir,
    time_ms: f64,
    reversals: u32,
    total_pulses: u64,
    clamped_pulse_cmds: u32,
    clamped_pps_cmds: u32,
    min_motor_pulse: i32,
    max_motor_pulse: i32,
    max_applied_pps: u16,
}

impl LeadscrewPlant {
    /// Creates a plant with the optical plane at `initial_optical_pulse` engaged on `initial_dir`.
    pub fn new(cfg: PlantConfig, initial_optical_pulse: i32, initial_dir: MotorDir) -> Self {
        let opt = cfg.lens.clamp_pulse(initial_optical_pulse);
        let b = i32::from(cfg.true_backlash_pulses);
        let motor = match initial_dir {
            MotorDir::Near => opt,
            MotorDir::Far => cfg.lens.clamp_pulse(opt - b),
        };
        // Keep the play-operator invariant even if `opt - b` clamped at `soft_min`.
        let opt = opt.clamp(motor, motor + b);
        Self {
            cfg,
            motor_pulse: motor,
            optical_pulse: opt,
            dir: initial_dir,
            time_ms: 0.0,
            reversals: 0,
            total_pulses: 0,
            clamped_pulse_cmds: 0,
            clamped_pps_cmds: 0,
            min_motor_pulse: motor,
            max_motor_pulse: motor,
            max_applied_pps: 0,
        }
    }

    pub const fn config(&self) -> &PlantConfig {
        &self.cfg
    }

    pub const fn motor_pulse(&self) -> i32 {
        self.motor_pulse
    }

    pub const fn optical_pulse(&self) -> i32 {
        self.optical_pulse
    }

    pub fn optical_um(&self) -> f64 {
        f64::from(self.optical_pulse) * self.cfg.um_per_pulse
    }

    pub const fn dir(&self) -> MotorDir {
        self.dir
    }

    pub const fn time_ms(&self) -> f64 {
        self.time_ms
    }

    pub const fn reversals(&self) -> u32 {
        self.reversals
    }

    pub const fn total_pulses(&self) -> u64 {
        self.total_pulses
    }

    pub const fn clamped_pulse_cmds(&self) -> u32 {
        self.clamped_pulse_cmds
    }

    pub const fn clamped_pps_cmds(&self) -> u32 {
        self.clamped_pps_cmds
    }

    pub const fn max_applied_pps(&self) -> u16 {
        self.max_applied_pps
    }

    pub fn advance_time_ms(&mut self, dt_ms: f64) {
        self.time_ms += dt_ms.max(0.0);
    }

    /// Moves the stepper motor to `requested_pulse` at up to `requested_pps`, strictly clamping
    /// both to the model's verified soft stroke and `max_slew_pps`.
    pub fn move_to(
        &mut self,
        requested_pulse: i32,
        requested_pps: u16,
        flyby: bool,
    ) -> MoveReceipt {
        let target = self.cfg.lens.clamp_pulse(requested_pulse);
        let pps = self.cfg.lens.clamp_pps(requested_pps);
        let pulse_clamped = target != requested_pulse;
        let pps_clamped = pps != requested_pps;
        if pulse_clamped {
            self.clamped_pulse_cmds += 1;
        }
        if pps_clamped {
            self.clamped_pps_cmds += 1;
        }

        let delta = target - self.motor_pulse;
        if delta == 0 {
            return MoveReceipt {
                applied_target_pulse: target,
                applied_pps: pps,
                motor_pulses_moved: 0,
                optical_pulses_moved: 0,
                reversed: false,
                pulse_clamped,
                pps_clamped,
                elapsed_ms: 0.0,
            };
        }

        let new_dir = if delta > 0 {
            MotorDir::Near
        } else {
            MotorDir::Far
        };
        let reversed = new_dir != self.dir;
        if reversed {
            self.reversals += 1;
        }
        self.dir = new_dir;

        let b = i32::from(self.cfg.true_backlash_pulses);
        let prev_opt = self.optical_pulse;
        self.optical_pulse = match new_dir {
            MotorDir::Near => self.optical_pulse.max(target),
            MotorDir::Far => self.optical_pulse.min(target + b),
        };
        self.motor_pulse = target;
        self.min_motor_pulse = self.min_motor_pulse.min(target);
        self.max_motor_pulse = self.max_motor_pulse.max(target);
        self.max_applied_pps = self.max_applied_pps.max(pps);

        let moved = delta.unsigned_abs();
        self.total_pulses += u64::from(moved);

        let mut elapsed_ms = self.ramp_duration_ms(moved, pps);
        if !flyby {
            let decel_pps = f64::from(self.cfg.lens.scan_max_pps.min(pps).max(500));
            elapsed_ms += 1000.0 * f64::from(self.cfg.lens.settle_pulses) / decel_pps
                + self.cfg.base_settle_ms;
        }
        if reversed {
            elapsed_ms += self.cfg.reversal_settle_ms;
        }
        self.time_ms += elapsed_ms;

        MoveReceipt {
            applied_target_pulse: target,
            applied_pps: pps,
            motor_pulses_moved: moved,
            optical_pulses_moved: self.optical_pulse - prev_opt,
            reversed,
            pulse_clamped,
            pps_clamped,
            elapsed_ms,
        }
    }

    /// Computes a canonical `+1` (`Near`) flank approach: returns `Some(via_pulse)` when a
    /// pullback is needed so the final leg always finishes moving `Near` with the deadband
    /// fully taken up, canceling both `nominal_lash` and unknown drift `ε_B <= margin_pulses`.
    pub fn plan_canonical_near_via(
        lens: &LensSpec,
        current_motor_pulse: i32,
        current_dir: MotorDir,
        target_pulse: i32,
        margin_pulses: i32,
    ) -> Option<i32> {
        let act = crate::profile_loader::actuator_from_fw_lens(lens);
        gr_af_core::plan_canonical_near_via(
            &act,
            current_motor_pulse,
            current_dir,
            target_pulse,
            margin_pulses,
        )
    }

    /// Executes a canonical `+1` flank seated move (0 reversals if already advancing `Near`,
    /// 2 reversals if pulling back from `Near`, 1 reversal if advancing from `Far`).
    pub fn seat_canonical_near(
        &mut self,
        target_pulse: i32,
        margin_pulses: i32,
        max_pps: u16,
    ) -> MoveReceipt {
        if let Some(via) = Self::plan_canonical_near_via(
            &self.cfg.lens,
            self.motor_pulse,
            self.dir,
            target_pulse,
            margin_pulses,
        ) {
            self.move_to(via, max_pps, true);
        }
        self.move_to(target_pulse, max_pps, false)
    }

    /// Verifies that the plant never violated soft stroke limits, hard stops, or `max_slew_pps`.
    pub fn verify_invariants(&self) -> Result<(), SafetyBoundsViolation> {
        let l = &self.cfg.lens;
        if self.min_motor_pulse < i32::from(l.soft_min_pulse) {
            return Err(SafetyBoundsViolation::MotorOutOfSoftBounds {
                pulse: self.min_motor_pulse,
                min: l.soft_min_pulse,
                max: l.soft_max_pulse,
            });
        }
        if self.max_motor_pulse > i32::from(l.soft_max_pulse) {
            return Err(SafetyBoundsViolation::MotorOutOfSoftBounds {
                pulse: self.max_motor_pulse,
                min: l.soft_min_pulse,
                max: l.soft_max_pulse,
            });
        }
        if self.optical_pulse <= i32::from(l.hard_min_pulse)
            || self.optical_pulse >= i32::from(l.hard_max_pulse)
        {
            return Err(SafetyBoundsViolation::OpticalOutOfHardStops {
                pulse: self.optical_pulse,
                min: l.hard_min_pulse,
                max: l.hard_max_pulse,
            });
        }
        if self.max_applied_pps > l.max_slew_pps {
            return Err(SafetyBoundsViolation::PpsExceeded {
                pps: self.max_applied_pps,
                max: l.max_slew_pps,
            });
        }
        Ok(())
    }

    fn ramp_duration_ms(&self, pulses: u32, pps_cap: u16) -> f64 {
        let mut rem = pulses;
        let mut ms = 0.0;
        for step in &self.cfg.lens.ramp {
            if rem == 0 {
                break;
            }
            let rate = f64::from(step.pps.min(pps_cap).max(1));
            let take = if step.pulses == 0 {
                rem
            } else {
                rem.min(u32::from(step.pulses))
            };
            ms += 1000.0 * f64::from(take) / rate;
            rem -= take;
        }
        if rem > 0 {
            ms += 1000.0 * f64::from(rem) / f64::from(pps_cap.max(1));
        }
        ms
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gr_fw::CameraModel;

    #[test]
    fn backlash_hysteresis_exact_deadband_and_two_rev_cancellation() {
        for (model, expected_lash) in [
            (CameraModel::Kb588, 28i32),
            (CameraModel::Kb609, 28i32),
            (CameraModel::Kb636, 10i32),
        ] {
            let spec = model.spec();
            let cfg = PlantConfig::from_spec(&spec);
            assert_eq!(i32::from(cfg.true_backlash_pulses), expected_lash);
            let pps = spec.lens.max_slew_pps;

            // 1. Step-by-step reversal consumes exact `expected_lash` pulses with 0 optical motion.
            let mut plant = LeadscrewPlant::new(cfg, 100, MotorDir::Near);
            for k in 1..=expected_lash {
                let r = plant.move_to(100 - k, pps, true);
                assert_eq!(r.optical_pulses_moved, 0, "{model} moved at k={k}");
                assert_eq!(plant.optical_pulse(), 100);
            }
            // The (lash + 1)-th pulse moves the optical plane by exactly -1.
            let r = plant.move_to(100 - expected_lash - 1, pps, false);
            assert_eq!(r.optical_pulses_moved, -1);
            assert_eq!(plant.optical_pulse(), 99);

            // Reversing back toward Near also consumes exact `expected_lash` pulses.
            let r_back = plant.move_to(100 - 1, pps, true);
            assert_eq!(r_back.optical_pulses_moved, 0);
            assert_eq!(plant.optical_pulse(), 99);
            let r_fwd = plant.move_to(100, pps, false);
            assert_eq!(r_fwd.optical_pulses_moved, 1);
            assert_eq!(plant.optical_pulse(), 100);

            // 2. Naive reversal from 100 -> 60 misses by exact lash_um.
            let mut naive = LeadscrewPlant::new(cfg, 100, MotorDir::Near);
            naive.move_to(60, pps, false);
            let target_um = 60.0 * cfg.um_per_pulse;
            let naive_err_um = naive.optical_um() - target_um;
            assert!(
                (naive_err_um - cfg.true_backlash_um()).abs() < 1e-9,
                "{model}: got {naive_err_um}, expected {}",
                cfg.true_backlash_um()
            );

            // 3. 2-reversal canonical Near-flank seating cancels BOTH nominal lash and unknown
            //    drift eps_B in [-5, +5] to exact 0.0 um error.
            for drift in [-5, 0, 5] {
                let drifted = cfg.with_backlash_drift(drift);
                let mut seated = LeadscrewPlant::new(drifted, 100, MotorDir::Near);
                seated.seat_canonical_near(60, 8, pps);
                assert_eq!(seated.reversals(), 2);
                assert_eq!(seated.optical_pulse(), 60);
                assert!((seated.optical_um() - target_um).abs() < 1e-12);
                seated.verify_invariants().unwrap();
            }

            // 4. Unidirectional advance from Near flank takes 0 reversals and 0 error.
            let mut uni = LeadscrewPlant::new(cfg, 20, MotorDir::Near);
            uni.seat_canonical_near(60, 8, pps);
            assert_eq!(uni.reversals(), 0);
            assert_eq!(uni.optical_pulse(), 60);
        }
    }

    #[test]
    fn partial_reversal_and_hard_stop_pps_clamping() {
        let spec = CameraModel::Kb588.spec();
        let cfg = PlantConfig::from_spec(&spec);
        let mut plant = LeadscrewPlant::new(cfg, 50, MotorDir::Near);
        plant.move_to(40, 1000, true); // -10 inside 28-pulse deadband
        assert_eq!(plant.optical_pulse(), 50);
        plant.move_to(55, 1000, false); // +10 takes up play, +5 moves optics
        assert_eq!(plant.optical_pulse(), 55);

        let r_hi = plant.move_to(9999, 9000, false);
        assert!(r_hi.pulse_clamped && r_hi.pps_clamped);
        assert_eq!(
            r_hi.applied_target_pulse,
            i32::from(spec.lens.soft_max_pulse)
        );
        assert_eq!(r_hi.applied_pps, spec.lens.max_slew_pps);

        let r_lo = plant.move_to(-9999, 0, false);
        assert!(r_lo.pulse_clamped && r_lo.pps_clamped);
        assert_eq!(
            r_lo.applied_target_pulse,
            i32::from(spec.lens.soft_min_pulse)
        );
        assert_eq!(r_lo.applied_pps, 1);
        plant.verify_invariants().unwrap();
    }
}
