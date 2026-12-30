//! Pure-integer `Q16` (`#![no_std]`, zero-float, zero-heap, zero-panic, zero-`unsafe`)
//! contrast-AF, wobble-suppression, stationary-hysteresis, and sustained thermal-pacing
//! kernel mirroring [`super::servo::ContinuousAfConfig::balanced`] for soft-float
//! embedded RTOS targets.
//!
//! Uses only 32-bit hardware division and 64-bit multiply/shift/compare (zero 64-bit
//! division, zero `f32`/`f64`, zero `libm`).

#![forbid(unsafe_code)]

/// `1.0` in unsigned `Q16` fixed-point.
pub const Q16_ONE: u32 = 1 << 16;
/// `0.72` (`stationary_deadband_std_dof`) in `Q16` (`round(0.72 * 65536)`).
pub const STATIONARY_DB_STD_DOF_Q16: u32 = 47_186;
/// `1.45` (`stationary_deadband_crit_dof`) in `Q16` (`round(1.45 * 65536)`).
pub const STATIONARY_DB_CRIT_DOF_Q16: u32 = 95_027;
/// `2.60` (`stationary_deadband_sigma`) in `Q16` (`round(2.60 * 65536)`).
pub const STATIONARY_DB_SIGMA_Q16: u32 = 170_394;
/// `0.32` (`tracking_deadband_crit_dof`) in `Q16` (`round(0.32 * 65536)`).
pub const TRACKING_DB_CRIT_DOF_Q16: u32 = 20_972;
/// `1.90` bilateral shoulder drop SNR threshold in `Q16` (`round(1.90 * 65536)`).
pub const SHOULDER_SNR_SYM_Q16: u32 = 124_518;
/// `1.10` asymmetric weaker-shoulder drop SNR threshold in `Q16`.
pub const SHOULDER_SNR_MIN_Q16: u32 = 72_090;
/// `3.20` asymmetric stronger-shoulder drop SNR threshold in `Q16`.
pub const SHOULDER_SNR_MAX_Q16: u32 = 209_715;
/// Consecutive unidirectional out-of-deadband frames required to break stationary hold.
pub const STATIONARY_BREAK_FRAMES: u8 = 3;
/// Consecutive confirmed post-peak drops required to trigger monotonic-fall early reversal.
pub const MONOTONIC_FALL_FRAMES: u8 = 3;
/// Sustained winding thermal-pacing window (`2,000 ms`) and budget (`1,500 ms`, `75%`).
pub const THERMAL_WINDOW_MS: u32 = 2_000;
pub const THERMAL_BUDGET_MS: u32 = 1_500;
/// Maximum single-slew duration chunk (`1,100 ms`).
pub const MAX_SINGLE_SLEW_MS: u32 = 1_100;

/// Bitflags returned by [`CdafQ16State::observe_scan`].
pub const CDAF_Q16_FLAG_SPIKE_REJECTED: u32 = 1 << 0;
pub const CDAF_Q16_FLAG_PEAK_UPDATED: u32 = 1 << 1;
pub const CDAF_Q16_FLAG_EARLY_REVERSE: u32 = 1 << 2;
pub const CDAF_Q16_FLAG_FLANKS_CONFIRMED: u32 = 1 << 3;
pub const CDAF_Q16_FLAG_IN_DEADBAND: u32 = 1 << 4;

/// Fixed 64-byte, 4-byte-aligned, zero-initializable `Q16` CDAF/wobble/AF-C state.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CdafQ16State {
    // 0..12: 3-sample contrast ring for single-frame spike rejection.
    pub ring_fv: [u32; 3],
    // 12..24: confirmed peak contrast, noise SD, and previous filtered contrast.
    pub peak_fv: u32,
    pub peak_sd: u32,
    pub prev_filt_fv: u32,
    // 24..36: lowest observed far-side (pos < peak) and near-side (pos > peak) shoulders.
    pub far_shoulder_fv: u32,
    pub near_shoulder_fv: u32,
    pub last_deadband_q16: u32,
    // 36..44: smoothed measurement sigma (Q16 steps/um) and thermal bucket timestamp (ms).
    pub sigma_ema_q16: u32,
    pub thermal_last_ms: u32,
    // 44..56: positions (signed actuator steps) and thermal/shoulder scalars.
    pub peak_pos: i16,
    pub far_shoulder_pos: i16,
    pub near_shoulder_pos: i16,
    pub locked_pos: i16,
    pub thermal_used_ms: u16,
    pub max_shoulder_steps: u16,
    // 56..64: compact counters & status flags (total = 64 B exact).
    pub sample_count: u8,
    pub fall_streak: u8,
    pub break_streak: u8,
    pub break_dir: u8,  // 0 = none, 1 = near (+), 2 = far (-)
    pub seated_dir: u8, // 0 = near (+), 1 = far (-)
    pub has_far_shoulder: u8,
    pub has_near_shoulder: u8,
    pub flags: u8, // bit 0 = tracking_motion, bit 1 = has_lock, bit 2 = early_rev_latched
}

const _: () = assert!(core::mem::size_of::<CdafQ16State>() == 64);
const _: () = assert!(core::mem::align_of::<CdafQ16State>() == 4);

/// Input sample for one contrast-AF scan tick.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CdafQ16Sample {
    pub fv_hi: u32,
    /// Optional companion low-band contrast (`0` disables companion-band check).
    pub fv_lo: u32,
    /// 1-sigma contrast noise estimate (clamped to `>= 1`).
    pub noise_sd: u32,
    /// Current actuator position in steps.
    pub pos_steps: i16,
    /// Maximum shoulder offset from peak (steps) accepted for symmetric flank confirmation.
    pub max_shoulder_steps: u16,
}

const _: () = assert!(core::mem::size_of::<CdafQ16Sample>() == 16);

/// Input parameters for [`stationary_deadband_q16`] and [`CdafQ16State::should_retrigger`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DeadbandQ16Params {
    pub r_std_q16: u32,
    pub r_crit_q16: u32,
    pub sigma_q16: u32,
    pub step_unit_q16: u32,
    pub backlash_q16: u32,
    pub tracking_motion: u8,
    pub reserved: [u8; 3],
}

const _: () = assert!(core::mem::size_of::<DeadbandQ16Params>() == 24);

#[inline]
const fn mul_q16_sat(a_q16: u32, b_q16: u32) -> u32 {
    let prod = ((a_q16 as u64) * (b_q16 as u64)) >> 16;
    if prod > u32::MAX as u64 {
        u32::MAX
    } else {
        prod as u32
    }
}

#[inline]
const fn median3(a: u32, b: u32, c: u32) -> u32 {
    if a <= b {
        if b <= c {
            b
        } else if a <= c {
            c
        } else {
            a
        }
    } else if a <= c {
        a
    } else if b <= c {
        c
    } else {
        b
    }
}

/// Checks `drop >= k * sqrt(2) * sd` (matching `hypot(sd, sd)` in `servo.rs:709`)
/// via exact squared integer arithmetic without division or overflow:
/// `100 * drop^2 >= 2 * k_sq_x100 * sd^2`.
#[inline]
const fn drop_meets_snr_sq(drop: u32, sd: u32, k_sq_x100: u32) -> bool {
    let s = if sd == 0 { 1 } else { sd };
    // Clamp into 26 bits so `2048 * x^2 < 2^63` (no u128, no overflow).
    let (d_s, s_s) = if drop > 0x03ff_ffff || s > 0x03ff_ffff {
        ((drop >> 6) as u64, ((s >> 6) | 1) as u64)
    } else {
        (drop as u64, s as u64)
    };
    let lhs = 100u64.saturating_mul(d_s * d_s);
    let rhs = (2u64 * (k_sq_x100 as u64)).saturating_mul(s_s * s_s);
    lhs >= rhs
}

/// Computes `max(0.72 * r_std, 1.45 * r_crit, 2.60 * sigma, 2.0 * step_unit)` in `Q16`,
/// matching `ContinuousAfServo::stationary_deadband_um`.
#[inline]
pub const fn stationary_deadband_q16(p: &DeadbandQ16Params) -> u32 {
    let a = mul_q16_sat(STATIONARY_DB_STD_DOF_Q16, p.r_std_q16);
    let b = mul_q16_sat(STATIONARY_DB_CRIT_DOF_Q16, p.r_crit_q16);
    let c = mul_q16_sat(STATIONARY_DB_SIGMA_Q16, p.sigma_q16);
    let d = p.step_unit_q16.saturating_mul(2);
    let m1 = if a >= b { a } else { b };
    let m2 = if c >= d { c } else { d };
    if m1 >= m2 {
        m1
    } else {
        m2
    }
}

/// Computes active motion-tracking deadband `max(0.32 * r_crit, step_unit)` in `Q16`.
#[inline]
pub const fn tracking_deadband_q16(p: &DeadbandQ16Params) -> u32 {
    let a = mul_q16_sat(TRACKING_DB_CRIT_DOF_Q16, p.r_crit_q16);
    if a >= p.step_unit_q16 {
        a
    } else {
        p.step_unit_q16
    }
}

/// Checks bilateral shoulder confirmation matching `servo.rs:712`:
/// `(dl >= 1.9 && dr >= 1.9) || (min(dl, dr) >= 1.1 && max(dl, dr) >= 3.2)`.
#[inline]
pub const fn flanks_confirmed_q16(drop_far: u32, drop_near: u32, noise_sd: u32) -> bool {
    let sym =
        drop_meets_snr_sq(drop_far, noise_sd, 361) && drop_meets_snr_sq(drop_near, noise_sd, 361);
    if sym {
        return true;
    }
    let (lo, hi) = if drop_far <= drop_near {
        (drop_far, drop_near)
    } else {
        (drop_near, drop_far)
    };
    drop_meets_snr_sq(lo, noise_sd, 121) && drop_meets_snr_sq(hi, noise_sd, 1024)
}

impl CdafQ16State {
    /// Resets scan/wobble tracking state while preserving the 2.0 s thermal bucket.
    pub fn reset_scan(&mut self, seated_dir: u8, max_shoulder_steps: u16) {
        let th_last = self.thermal_last_ms;
        let th_used = self.thermal_used_ms;
        *self = Self {
            thermal_last_ms: th_last,
            thermal_used_ms: th_used,
            max_shoulder_steps: if max_shoulder_steps == 0 {
                24
            } else {
                max_shoulder_steps
            },
            seated_dir: seated_dir & 1,
            far_shoulder_fv: u32::MAX,
            near_shoulder_fv: u32::MAX,
            ..Self::default()
        };
    }

    /// Feeds one CDAF scan sample through:
    /// 1. 3-sample median + companion-band single-frame spike rejection,
    /// 2. peak & bilateral shoulder tracking,
    /// 3. symmetric flank confirmation (`>= 1.9 sigma` or `1.1 / 3.2 sigma`),
    /// 4. monotonic-fall early reversal (`>= 3` consecutive confirmed drops past `1.9 sigma`).
    pub fn observe_scan(&mut self, s: &CdafQ16Sample) -> u32 {
        let sd = if s.noise_sd == 0 { 1 } else { s.noise_sd };
        if s.max_shoulder_steps != 0 {
            self.max_shoulder_steps = s.max_shoulder_steps;
        } else if self.max_shoulder_steps == 0 {
            self.max_shoulder_steps = 24;
        }

        // Shift 3-sample ring (ring_fv[0] oldest, ring_fv[2] newest).
        self.ring_fv[0] = self.ring_fv[1];
        self.ring_fv[1] = self.ring_fv[2];
        self.ring_fv[2] = s.fv_hi;
        self.sample_count = self.sample_count.saturating_add(1);

        let mut out = 0u32;
        let filt = if self.sample_count < 3 {
            s.fv_hi
        } else {
            let med = median3(self.ring_fv[0], self.ring_fv[1], self.ring_fv[2]);
            // Flag a single-frame spike when raw `fv_hi` (or the just-passed middle sample)
            // jumps > 3 * sd above the 3-sample median, or when companion low-band is
            // supplied and `fv_hi > 4 * fv_lo + 4 * sd`.
            let spike_thr = sd.saturating_mul(3);
            let companion_spike = s.fv_lo != 0
                && s.fv_hi
                    > s.fv_lo
                        .saturating_mul(4)
                        .saturating_add(sd.saturating_mul(4));
            if self.ring_fv[1].saturating_sub(med) > spike_thr
                || (s.fv_hi.saturating_sub(med) > spike_thr && companion_spike)
            {
                out |= CDAF_Q16_FLAG_SPIKE_REJECTED;
            }
            if companion_spike && med > self.prev_filt_fv {
                self.prev_filt_fv
            } else {
                med
            }
        };

        // Update confirmed peak (require >= 2 samples or 3-sample median so a lone spike
        // cannot latch a bogus peak once scanning is underway).
        if self.sample_count == 1 {
            self.peak_fv = filt;
            self.peak_sd = sd;
            self.peak_pos = s.pos_steps;
            self.prev_filt_fv = filt;
            self.far_shoulder_fv = u32::MAX;
            self.near_shoulder_fv = u32::MAX;
            self.has_far_shoulder = 0;
            self.has_near_shoulder = 0;
            self.fall_streak = 0;
            return out | CDAF_Q16_FLAG_PEAK_UPDATED;
        }

        if filt > self.peak_fv
            && (self.sample_count >= 3 || filt.saturating_sub(self.peak_fv) <= sd.saturating_mul(3))
        {
            // Preserve the old peak as a shoulder on the side we climbed from if inside span.
            let old_pos = self.peak_pos;
            let old_fv = self.peak_fv;
            self.peak_fv = filt;
            self.peak_sd = sd;
            self.peak_pos = s.pos_steps;
            self.fall_streak = 0;
            self.flags &= !(1 << 2);
            self.record_shoulder(old_pos, old_fv);
            self.prune_shoulders();
            out |= CDAF_Q16_FLAG_PEAK_UPDATED;
        } else {
            self.record_shoulder(s.pos_steps, filt);
            let step_drop_thr = sd;
            let peak_drop = self.peak_fv.saturating_sub(filt);
            let eff_sd = if sd > self.peak_sd { sd } else { self.peak_sd };
            if filt < self.prev_filt_fv
                && self.prev_filt_fv.saturating_sub(filt) >= step_drop_thr
                && drop_meets_snr_sq(peak_drop, eff_sd, 361)
            {
                self.fall_streak = self.fall_streak.saturating_add(1);
            } else if filt > self.prev_filt_fv.saturating_add(step_drop_thr) {
                self.fall_streak = 0;
            }
            if self.fall_streak >= MONOTONIC_FALL_FRAMES {
                self.flags |= 1 << 2;
                out |= CDAF_Q16_FLAG_EARLY_REVERSE;
            }
        }

        self.prev_filt_fv = filt;

        if self.has_confirmed_flanks(sd) {
            out |= CDAF_Q16_FLAG_FLANKS_CONFIRMED;
        }
        out
    }

    fn record_shoulder(&mut self, pos: i16, fv: u32) {
        let span = i32::from(self.max_shoulder_steps);
        let delta = i32::from(pos) - i32::from(self.peak_pos);
        if delta < 0 && -delta <= span {
            if self.has_far_shoulder == 0 || fv < self.far_shoulder_fv {
                self.far_shoulder_fv = fv;
                self.far_shoulder_pos = pos;
                self.has_far_shoulder = 1;
            }
        } else if delta > 0
            && delta <= span
            && (self.has_near_shoulder == 0 || fv < self.near_shoulder_fv)
        {
            self.near_shoulder_fv = fv;
            self.near_shoulder_pos = pos;
            self.has_near_shoulder = 1;
        }
    }

    fn prune_shoulders(&mut self) {
        let span = i32::from(self.max_shoulder_steps);
        if self.has_far_shoulder != 0 {
            let d = i32::from(self.peak_pos) - i32::from(self.far_shoulder_pos);
            if d <= 0 || d > span {
                self.has_far_shoulder = 0;
                self.far_shoulder_fv = u32::MAX;
            }
        }
        if self.has_near_shoulder != 0 {
            let d = i32::from(self.near_shoulder_pos) - i32::from(self.peak_pos);
            if d <= 0 || d > span {
                self.has_near_shoulder = 0;
                self.near_shoulder_fv = u32::MAX;
            }
        }
    }

    /// Returns `true` when both far and near shoulders are present within
    /// `max_shoulder_steps` and satisfy [`flanks_confirmed_q16`].
    pub const fn has_confirmed_flanks(&self, cur_sd: u32) -> bool {
        if self.has_far_shoulder == 0 || self.has_near_shoulder == 0 {
            return false;
        }
        let eff_sd = if cur_sd > self.peak_sd {
            cur_sd
        } else {
            self.peak_sd
        };
        let df = self.peak_fv.saturating_sub(self.far_shoulder_fv);
        let dn = self.peak_fv.saturating_sub(self.near_shoulder_fv);
        flanks_confirmed_q16(df, dn, eff_sd)
    }

    /// Evaluates AF-C retrigger / wobble hysteresis for signed `error_q16`
    /// (`> 0` = near, `< 0` = far), adding seated-flank backlash hysteresis
    /// when reversing away from `self.seated_dir`.
    /// Returns `true` iff the caller should break hold and retrigger/move.
    pub fn should_retrigger(&mut self, error_q16: i32, p: &DeadbandQ16Params) -> bool {
        // 3/4 * old + 1/4 * new integer EMA on sigma.
        self.sigma_ema_q16 = if self.sigma_ema_q16 == 0 {
            p.sigma_q16
        } else {
            (self.sigma_ema_q16 - (self.sigma_ema_q16 >> 2)).saturating_add(p.sigma_q16 >> 2)
        };
        let mut eff = *p;
        eff.sigma_q16 = self.sigma_ema_q16;
        let tracking = p.tracking_motion != 0;
        if tracking {
            self.flags |= 1;
        } else {
            self.flags &= !1;
        }
        let base_db = if tracking {
            tracking_deadband_q16(&eff)
        } else {
            stationary_deadband_q16(&eff)
        };
        let want_dir: u8 = if error_q16 > 0 {
            1 // near (seated_dir == 0)
        } else if error_q16 < 0 {
            2 // far (seated_dir == 1)
        } else {
            0
        };
        let is_reversal =
            (want_dir == 1 && self.seated_dir == 1) || (want_dir == 2 && self.seated_dir == 0);
        // Add half-backlash seated-flank hysteresis on reversals (full when stationary).
        let lash_add = if !is_reversal {
            0
        } else if tracking {
            p.backlash_q16 >> 1
        } else {
            p.backlash_q16
        };
        let db = base_db.saturating_add(lash_add);
        self.last_deadband_q16 = db;

        let mag = error_q16.unsigned_abs();
        if want_dir == 0 || mag <= db {
            self.break_streak = 0;
            self.break_dir = 0;
            return false;
        }
        if self.break_dir == want_dir {
            self.break_streak = self.break_streak.saturating_add(1);
        } else {
            self.break_dir = want_dir;
            self.break_streak = 1;
        }
        let needed = if tracking {
            if is_reversal {
                2
            } else {
                1
            }
        } else {
            STATIONARY_BREAK_FRAMES
        };
        self.break_streak >= needed
    }

    /// Checks (and optionally commits) a `drive_ms` slew against the 2.0 s
    /// sustained winding thermal governor (`<= 1,500 ms / 2,000 ms`, `75%`,
    /// single-slew `<= 1,100 ms`) using a zero-division leaky bucket.
    pub fn thermal_check(&mut self, now_ms: u32, drive_ms: u32, commit: bool) -> bool {
        if drive_ms > MAX_SINGLE_SLEW_MS {
            return false;
        }
        let elapsed = now_ms.wrapping_sub(self.thermal_last_ms);
        // 75% decay rate: 3 ms credit per 4 ms elapsed (exact shift, zero udiv).
        let credit = if elapsed >= THERMAL_WINDOW_MS {
            THERMAL_BUDGET_MS
        } else {
            (elapsed * 3) >> 2
        };
        let cur = u32::from(self.thermal_used_ms).saturating_sub(credit);
        let next = cur.saturating_add(drive_ms);
        if next > THERMAL_BUDGET_MS {
            return false;
        }
        if commit {
            self.thermal_used_ms = next as u16;
            self.thermal_last_ms = if elapsed >= THERMAL_WINDOW_MS {
                now_ms
            } else {
                // Advance only by consumed 4-ms quanta so sub-4ms ticks never lose credit.
                self.thermal_last_ms.wrapping_add(elapsed & !3u32)
            };
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::whole_system::servo::ContinuousAfConfig;

    #[test]
    fn deadband_matches_continuous_af_config_balanced() {
        let cfg = ContinuousAfConfig::balanced();
        let to_q16 = |v: f64| (v * 65_536.0 + 0.5) as u32;
        for (r_std, r_crit, sigma, step) in [
            (55.0, 22.0, 8.0, 9.09),
            (30.0, 25.0, 5.0, 9.09),
            (40.0, 18.0, 20.0, 9.09),
            (10.0, 5.0, 2.0, 9.09),
        ] {
            let p = DeadbandQ16Params {
                r_std_q16: to_q16(r_std),
                r_crit_q16: to_q16(r_crit),
                sigma_q16: to_q16(sigma),
                step_unit_q16: to_q16(step),
                backlash_q16: 0,
                tracking_motion: 0,
                reserved: [0; 3],
            };
            let ref_f64 = (cfg.stationary_deadband_std_dof * r_std)
                .max(cfg.stationary_deadband_crit_dof * r_crit)
                .max(cfg.stationary_deadband_sigma * sigma)
                .max(2.0 * step);
            let got_f64 = f64::from(stationary_deadband_q16(&p)) / 65_536.0;
            assert!(
                (got_f64 - ref_f64).abs() < 0.002,
                "got={got_f64} ref={ref_f64}"
            );
            let trk_ref = (cfg.tracking_deadband_crit_dof * r_crit).max(step);
            let trk_got = f64::from(tracking_deadband_q16(&p)) / 65_536.0;
            assert!((trk_got - trk_ref).abs() < 0.002);
        }
    }

    #[test]
    fn rejects_single_frame_spike_and_triggers_early_reversal_with_flanks() {
        let mut st = CdafQ16State::default();
        st.reset_scan(0, 40);
        let mk = |pos: i16, fv_hi: u32| CdafQ16Sample {
            fv_hi,
            fv_lo: 0,
            noise_sd: 10,
            pos_steps: pos,
            max_shoulder_steps: 40,
        };
        let _ = st.observe_scan(&mk(0, 100));
        let _ = st.observe_scan(&mk(5, 105));
        let _ = st.observe_scan(&mk(10, 900)); // lone spike
        let f_after = st.observe_scan(&mk(15, 110));
        assert_ne!(f_after & CDAF_Q16_FLAG_SPIKE_REJECTED, 0);
        assert!(st.peak_fv <= 110, "spike leaked into peak: {}", st.peak_fv);

        // Climb to a genuine crest at 300, then fall monotonically for 3+ confirmed steps.
        let _ = st.observe_scan(&mk(20, 220));
        let _ = st.observe_scan(&mk(25, 300));
        let f_crest = st.observe_scan(&mk(30, 300));
        assert_eq!(st.peak_fv, 300);
        assert_eq!(f_crest & CDAF_Q16_FLAG_FLANKS_CONFIRMED, 0);

        let _ = st.observe_scan(&mk(35, 250));
        let f_d1 = st.observe_scan(&mk(40, 200));
        assert_ne!(f_d1 & CDAF_Q16_FLAG_FLANKS_CONFIRMED, 0);
        let _ = st.observe_scan(&mk(45, 150));
        let f_d3 = st.observe_scan(&mk(50, 100));
        assert_ne!(f_d3 & CDAF_Q16_FLAG_EARLY_REVERSE, 0);
    }

    #[test]
    fn retrigger_enforces_break_frames_and_seated_flank_backlash() {
        let mut st = CdafQ16State::default();
        st.reset_scan(0, 24); // seated near (+)
        let p = DeadbandQ16Params {
            r_std_q16: 4 * Q16_ONE,
            r_crit_q16: 2 * Q16_ONE,
            sigma_q16: Q16_ONE,
            step_unit_q16: Q16_ONE,
            backlash_q16: 5 * Q16_ONE,
            tracking_motion: 0,
            reserved: [0; 3],
        };
        // Base deadband = max(2.88, 2.90, 2.60, 2.0) = 2.90 steps.
        // Same-flank +4 steps needs 3 consecutive frames.
        assert!(!st.should_retrigger(4 * Q16_ONE as i32, &p));
        assert!(!st.should_retrigger(4 * Q16_ONE as i32, &p));
        assert!(st.should_retrigger(4 * Q16_ONE as i32, &p));
        // Opposite-flank -6 steps is absorbed by 2.90 + 5.0 = 7.90 backlash hysteresis.
        for _ in 0..5 {
            assert!(!st.should_retrigger(-6 * Q16_ONE as i32, &p));
        }
        // -9 steps breaks after 3 consecutive frames.
        assert!(!st.should_retrigger(-9 * Q16_ONE as i32, &p));
        assert!(!st.should_retrigger(-9 * Q16_ONE as i32, &p));
        assert!(st.should_retrigger(-9 * Q16_ONE as i32, &p));
    }

    #[test]
    fn thermal_governor_caps_single_slew_and_sustained_budget() {
        let mut st = CdafQ16State::default();
        assert!(!st.thermal_check(0, 1_101, true));
        assert!(st.thermal_check(0, 1_000, true));
        assert!(st.thermal_check(0, 500, true));
        assert!(!st.thermal_check(0, 1, true));
        // After 400 ms, 300 ms credit decays (75%).
        assert!(st.thermal_check(400, 300, true));
        assert!(!st.thermal_check(400, 1, false));
        // Reset preserves thermal bucket.
        st.reset_scan(1, 24);
        assert_eq!(st.thermal_used_ms, 1_500);
    }
}
