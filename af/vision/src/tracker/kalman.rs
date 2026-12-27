//! Pure fixed-point integer 2D box+scale constant-velocity Kalman filter,
//! rectilinear perspective gyro ego-motion predictor, ray-angle cosine math,
//! and whip-pan discriminator (`#![no_std]`, zero FP, zero heap).

use super::types::{
    GyroSample, PointQ16, RectQ16, TrackerConfig, TrackerOptics, MAX_FOCAL_UM, MAX_OMEGA_URAD_S,
    MAX_SENSOR_UM, MIN_FOCAL_UM, MIN_SENSOR_UM, Q15_UNIT, Q16_ONE,
};

/// Fixed-point fractional shift (`Q20 = Q16 << 4`) preventing sub-LSB dead-zones at 120 Hz.
const POS_SHIFT: u32 = 4;
const MAX_Q20: i64 = (Q16_ONE as i64) << POS_SHIFT;
/// Maximum world velocity magnitude (`4.0` full-frame widths/sec in `Q16/s`).
const MAX_VEL_Q16_S: i64 = (Q16_ONE as i64) * 4;
/// Maximum fractional scale rate (`+/- 2.0 / s` in `Q16/s`).
const MAX_SCALE_RATE_Q16_S: i64 = (Q16_ONE as i64) * 2;
/// Sub-pixel position deadband for semantic/default updates (`~0.45 px` at `640` width).
const SEMANTIC_POS_DEADBAND_Q20: i64 = 48 << POS_SHIFT;
/// Sub-pixel velocity deadband for semantic/default updates (`~0.95 px` at `640` width).
const SEMANTIC_VEL_DEADBAND_Q20: i64 = 96 << POS_SHIFT;
/// Sub-pixel position deadband for non-semantic landmark updates (`~0.85 px` at `640` width).
const LANDMARK_POS_DEADBAND_Q20: i64 = 88 << POS_SHIFT;
/// Velocity excitation deadband for non-semantic landmark updates (`~1.4 px` at `640` width).
const LANDMARK_VEL_DEADBAND_Q20: i64 = 144 << POS_SHIFT;
/// Sub-pixel box-size innovation deadband preventing fractional scale-rate chatter.
const SIZE_RATE_DEADBAND_Q20: i64 = 96 << POS_SHIFT;
/// Right/bottom border clamp threshold in `Q16` (`Q16_ONE - 1`).
const BORDER_HI_Q16: u16 = (Q16_ONE - 1) as u16;
/// Canonical unit (`1.0`) for pinhole ray tangent vectors (`Q14`, `16_384`).
/// Keeps all ray norms & dot products strictly inside 64-bit integers (`<= 7.1e17 < i64::MAX`)
/// across the full `0.5..=2000 mm` focal and `0.5..=200 mm` sensor domain (zero 128-bit div/sqrt).
const RAY_SHIFT: u32 = 14;
const RAY_ONE: i64 = 1 << RAY_SHIFT;

/// Rounded signed 64-bit division `round(num / den)` for `den > 0`.
#[inline]
const fn div_round_i64(num: i64, den: i64) -> i64 {
    let half = den / 2;
    if num >= 0 {
        (num + half) / den
    } else {
        (num - half) / den
    }
}

/// Converts a normalized `Q16` sensor point to pinhole tangent coordinates
/// `(tan(θ_x), tan(θ_y))` in `Q16` (`65_536 == 1.0`).
#[inline]
pub fn point_to_ray_tan_q16(p: PointQ16, optics: &TrackerOptics) -> (i64, i64) {
    let (tx14, ty14) = point_to_ray_tan_q14(p, optics);
    (tx14 << 2, ty14 << 2)
}

#[inline]
fn point_to_ray_tan_q14(p: PointQ16, optics: &TrackerOptics) -> (i64, i64) {
    // Clamp raw public fields to `[MIN..=MAX]` so direct calls on unvalidated `TrackerOptics`
    // remain strictly bounded (`|tx|, |ty| <= 200 * 16_384 = 3_276_800`, zero 64-bit overflow).
    let f = i64::from(optics.focal_length_um.clamp(MIN_FOCAL_UM, MAX_FOCAL_UM));
    let sw = i64::from(optics.sensor_w_um.clamp(MIN_SENSOR_UM, MAX_SENSOR_UM));
    let sh = i64::from(optics.sensor_h_um.clamp(MIN_SENSOR_UM, MAX_SENSOR_UM));
    let den = i64::from(Q16_ONE) * f;
    let dx = i64::from(p.x_q16) * 2 - i64::from(Q16_ONE);
    let dy = i64::from(p.y_q16) * 2 - i64::from(Q16_ONE);
    let tx = div_round_i64(dx * (RAY_ONE / 2) * sw, den);
    let ty = div_round_i64(dy * (RAY_ONE / 2) * sh, den);
    (tx, ty)
}

/// Pairwise rectilinear ray geometry between a reference point `from` and `to`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RayPairMetrics {
    /// Cosine of 3D angular separation `cos(Δθ)` in `Q15` (`32_768 == 1.0`).
    pub cos_delta_q15: u16,
    /// Axial focus-plane ratio `cos(θ_to) / cos(θ_from)` in `Q15` (`32_768 == 1.0`).
    pub depth_ratio_q15: u16,
    /// 3D angular separation `Δθ` in milliradians (`0..=3_142`).
    pub angle_mrad: u16,
}

/// Pure-integer `atan2(y, x)` for `y >= 0` in milliradians (`0..=3_142`, error `<= 1.5 mrad`).
#[inline]
fn atan2_pos_mrad(y: u64, x: i64) -> u16 {
    if y == 0 {
        return if x >= 0 { 0 } else { 3_142 };
    }
    let ax = x.unsigned_abs();
    let (num, den, swap) = if y <= ax {
        (y, ax, false)
    } else {
        (ax, y, true)
    };
    let shr = 16u32.saturating_sub(num.leading_zeros());
    let d = (den >> shr).max(1);
    let u_q15 = (((num >> shr) << 15) + d / 2) / d;
    let u = u_q15.min(32_768) as i64;
    let one_minus_u = 32_768 - u;
    let corr_urad = 244_700 + ((66_300 * u) >> 15);
    let term_urad = 785_398 + ((one_minus_u * corr_urad) >> 15);
    let base_urad = (u * term_urad) >> 15;
    let quad_urad = if swap {
        1_570_796 - base_urad
    } else {
        base_urad
    };
    let full_urad = if x >= 0 {
        quad_urad
    } else {
        3_141_593 - quad_urad
    };
    ((full_urad.max(0) + 500) / 1_000).min(3_142) as u16
}

/// Computes exact fixed-point 3D pinhole ray angle, `cos(Δθ)`, and axial depth-plane ratio
/// between `from` and `to` (64-bit integer only, bit-exact across all architectures, zero FP).
pub fn compute_ray_pair(from: PointQ16, to: PointQ16, optics: &TrackerOptics) -> RayPairMetrics {
    let (xa, ya) = point_to_ray_tan_q14(from, optics);
    let (xb, yb) = point_to_ray_tan_q14(to, optics);
    let z2 = RAY_ONE * RAY_ONE;

    let len_a = ((xa * xa + ya * ya + z2) as u64).isqrt().max(1);
    let len_b = ((xb * xb + yb * yb + z2) as u64).isqrt().max(1);

    let dot = xa * xb + ya * yb + z2;
    let denom = len_a * len_b;

    let cos_delta_q15 = if dot <= 0 {
        0
    } else {
        let num = (dot as u64) * u64::from(Q15_UNIT);
        ((num + denom / 2) / denom).min(u64::from(Q15_UNIT)) as u16
    };

    let depth_ratio_q15 =
        ((len_a * u64::from(Q15_UNIT) + len_b / 2) / len_b).clamp(1, u64::from(u16::MAX)) as u16;

    let cx = RAY_ONE * (ya - yb);
    let cy = RAY_ONE * (xb - xa);
    let cz = xa * yb - ya * xb;
    let max_c = cx
        .unsigned_abs()
        .max(cy.unsigned_abs())
        .max(cz.unsigned_abs());
    let c_shr = if max_c > (1u64 << 30) {
        (64 - max_c.leading_zeros()).saturating_sub(30)
    } else {
        0
    };
    let cxs = cx >> c_shr;
    let cys = cy >> c_shr;
    let czs = cz >> c_shr;
    let cross_norm = ((cxs * cxs) as u64 + (cys * cys) as u64 + (czs * czs) as u64).isqrt();
    let angle_mrad = atan2_pos_mrad(cross_norm, dot >> c_shr);

    RayPairMetrics {
        cos_delta_q15,
        depth_ratio_q15,
        angle_mrad,
    }
}

/// Predicts normalized `Q16` image-plane ego-motion shift `(dx_q16, dy_q16)` of a stationary
/// world point currently at `p` under camera rotation `gyro` and rectilinear `optics`.
///
/// Exact first-order perspective rotational flow:
/// - `d(tan θ_x) = -(1 + tan²θ_x) d_yaw + tan θ_x tan θ_y d_pitch + tan θ_y d_roll`
/// - `d(tan θ_y) = +(1 + tan²θ_y) d_pitch - tan θ_x tan θ_y d_yaw - tan θ_x d_roll`
pub fn predict_gyro_shift_q16(p: PointQ16, optics: &TrackerOptics, gyro: GyroSample) -> (i32, i32) {
    let (raw_dp, raw_dy, raw_dr) = gyro.integrated_urad();
    if raw_dp == 0 && raw_dy == 0 && raw_dr == 0 {
        return (0, 0);
    }
    // Clamp integrated angles to `[-1e8, +1e8]` µrad and optics to `[MIN..=MAX]` so direct calls
    // on unvalidated `GyroSample`/`TrackerOptics` never overflow (`|num| <= 3.47e18 < i64::MAX`).
    let d_pitch = raw_dp.clamp(-MAX_OMEGA_URAD_S, MAX_OMEGA_URAD_S);
    let d_yaw = raw_dy.clamp(-MAX_OMEGA_URAD_S, MAX_OMEGA_URAD_S);
    let d_roll = raw_dr.clamp(-MAX_OMEGA_URAD_S, MAX_OMEGA_URAD_S);

    let (tx, ty) = point_to_ray_tan_q14(p, optics);
    let txc = tx.clamp(-8 * RAY_ONE, 8 * RAY_ONE);
    let tyc = ty.clamp(-8 * RAY_ONE, 8 * RAY_ONE);
    let one_sq = RAY_ONE * RAY_ONE;

    let dtx_urad = (-(one_sq + txc * txc) * d_yaw + (txc * tyc) * d_pitch) / one_sq
        + ((tyc * d_roll) >> RAY_SHIFT);
    let dty_urad = ((one_sq + tyc * tyc) * d_pitch - (txc * tyc) * d_yaw) / one_sq
        - ((txc * d_roll) >> RAY_SHIFT);

    // Pure 64-bit scaling: `f <= 2e6, sw >= 500` -> `((f_q16 << 10) / sw) << 10 <= 2.75e14 << u64::MAX`.
    let f_um = u64::from(optics.focal_length_um.clamp(MIN_FOCAL_UM, MAX_FOCAL_UM));
    let sw_um = u64::from(optics.sensor_w_um.clamp(MIN_SENSOR_UM, MAX_SENSOR_UM));
    let sh_um = u64::from(optics.sensor_h_um.clamp(MIN_SENSOR_UM, MAX_SENSOR_UM));
    let f_q16 = f_um * u64::from(Q16_ONE);
    let gain_x_q20 = ((((f_q16 << 10) / sw_um) << 10) / 1_000_000) as i64;
    let gain_y_q20 = ((((f_q16 << 10) / sh_um) << 10) / 1_000_000) as i64;

    let lim = (Q16_ONE as i64) * 4;
    let scale_q20 = |d_urad: i64, g_q20: i64| -> i32 {
        let q = match d_urad.checked_mul(g_q20) {
            Some(p) => p.saturating_add(1 << 19) >> 20,
            None if (d_urad > 0) == (g_q20 > 0) => lim,
            None => -lim,
        };
        q.clamp(-lim, lim) as i32
    };
    (
        scale_q20(dtx_urad, gain_x_q20),
        scale_q20(dty_urad, gain_y_q20),
    )
}

/// Whip-pan vs. intentional focus-and-reframe discriminator state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WhipPanDetector {
    /// Consecutive microseconds spent above `whip_pan_speed_urad_s`.
    fast_pan_us: u32,
    /// Decaying angular-sweep accumulator during rapid pan bursts (`µrad`).
    burst_sweep_urad: u64,
}

impl WhipPanDetector {
    pub const fn new() -> Self {
        Self {
            fast_pan_us: 0,
            burst_sweep_urad: 0,
        }
    }

    pub fn reset(&mut self) {
        self.fast_pan_us = 0;
        self.burst_sweep_urad = 0;
    }

    /// Updates whip-pan telemetry with `gyro` and returns `true` iff active tracks must flush.
    pub fn observe(&mut self, gyro: GyroSample, cfg: &TrackerConfig) -> bool {
        let speed = gyro.pan_tilt_speed_urad_s();
        let dt = gyro.dt_us.min(1_000_000);
        let step_urad = ((u128::from(speed) * u128::from(dt) + 500_000) / 1_000_000)
            .min(u128::from(u64::MAX)) as u64;

        // Instantaneous massive single-frame angular jump resets immediately.
        if step_urad >= cfg.whip_pan_sweep_urad {
            self.reset();
            return true;
        }

        // Exact overflow-free `floor(whip_pan_speed_urad_s * 3 / 4)` across `0..=u64::MAX`.
        let brisk_speed_thr = (cfg.whip_pan_speed_urad_s / 4)
            .saturating_mul(3)
            .saturating_add(((cfg.whip_pan_speed_urad_s & 3) * 3) / 4);

        if speed >= cfg.whip_pan_speed_urad_s {
            self.fast_pan_us = self.fast_pan_us.saturating_add(dt);
            self.burst_sweep_urad = self.burst_sweep_urad.saturating_add(step_urad);
            let extreme =
                speed >= cfg.whip_pan_speed_urad_s.saturating_mul(2) && self.fast_pan_us >= 8_000;
            let sustained = self.fast_pan_us >= 45_000;
            let swept = self.burst_sweep_urad >= cfg.whip_pan_sweep_urad;
            if extreme || sustained || swept {
                self.reset();
                return true;
            }
        } else if speed >= brisk_speed_thr {
            // Borderline brisk pan: accumulate partial sweep without resetting timer abruptly.
            self.fast_pan_us = self.fast_pan_us.saturating_sub(dt / 2);
            self.burst_sweep_urad = self.burst_sweep_urad.saturating_add(step_urad / 2);
            if self.burst_sweep_urad >= cfg.whip_pan_sweep_urad {
                self.reset();
                return true;
            }
        } else {
            // Calm hold or controlled focus-and-reframe: decay burst accumulator cleanly.
            self.fast_pan_us = 0;
            let decay = ((u128::from(cfg.whip_pan_sweep_urad) * u128::from(dt)) / 250_000)
                .min(u128::from(u64::MAX)) as u64;
            self.burst_sweep_urad = self.burst_sweep_urad.saturating_sub(decay.max(1));
        }
        false
    }
}

/// Fixed-point 2D constant-velocity bounding-box + scale Kalman filter with gyro compensation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KalmanBox2D {
    cx_q20: i64,
    cy_q20: i64,
    vx_q16_s: i64,
    vy_q16_s: i64,
    w_q20: i64,
    h_q20: i64,
    scale_rate_q16_s: i64,
    /// Position uncertainty in `Q16` units (`16..=32_768`).
    pos_unc_q16: u32,
    /// Velocity uncertainty in `Q16/s` units (`64..=65_535`).
    vel_unc_q16: u32,
    /// Size uncertainty in `Q16` units (`16..=32_768`).
    size_unc_q16: u32,
    /// Cumulative gyro-predicted 2D shift `(dx_q16, dy_q16)` since lock.
    pub accum_gyro_shift_q16: [i32; 2],
    /// Signed consecutive same-direction innovation streak per axis (`[-8, 8]`) gating
    /// non-semantic world-velocity excitation against single-frame noise hops.
    vel_streak: [i8; 2],
    initialized: bool,
}

/// Result of one [`KalmanBox2D::predict`] step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KalmanPrediction {
    pub bbox: RectQ16,
    pub gyro_shift_q16: (i32, i32),
    /// `true` when predicted center moved well outside sensor boundaries.
    pub exited_frame: bool,
}

/// Internal per-update noise/damping policy separating semantic detections from patch landmarks.
#[derive(Clone, Copy)]
struct UpdateMode {
    non_semantic: bool,
    /// Correlation peak uniqueness quality (`Q8 0..=255`; `255` for verified semantic detections).
    uniqueness_q8: u8,
    /// Optional immutable `[width_q16, height_q16]` suppressing scale breathing on tap landmarks.
    fixed_size_q16: Option<[u16; 2]>,
}

impl UpdateMode {
    const SEMANTIC: Self = Self {
        non_semantic: false,
        uniqueness_q8: 255,
        fixed_size_q16: None,
    };
}

#[inline]
const fn damp_velocity_tau(v_q16_s: i64, dt_us: i64, tau_us: i64) -> i64 {
    if v_q16_s == 0 || dt_us <= 0 {
        return v_q16_s;
    }
    (v_q16_s * tau_us) / (tau_us + dt_us)
}

#[inline]
const fn advance_sign_streak(prev: i8, sign: i8) -> i8 {
    if sign > 0 {
        if prev > 0 {
            if prev < 8 {
                prev + 1
            } else {
                8
            }
        } else {
            1
        }
    } else if sign < 0 {
        if prev < 0 {
            if prev > -8 {
                prev - 1
            } else {
                -8
            }
        } else {
            -1
        }
    } else {
        0
    }
}

impl KalmanBox2D {
    pub const fn new() -> Self {
        Self {
            cx_q20: 0,
            cy_q20: 0,
            vx_q16_s: 0,
            vy_q16_s: 0,
            w_q20: 0,
            h_q20: 0,
            scale_rate_q16_s: 0,
            pos_unc_q16: 512,
            vel_unc_q16: 4_096,
            size_unc_q16: 512,
            accum_gyro_shift_q16: [0, 0],
            vel_streak: [0, 0],
            initialized: false,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Initializes the filter state on a newly acquired bounding box.
    pub fn init(&mut self, bbox: RectQ16) {
        let c = bbox.center();
        self.cx_q20 = i64::from(c.x_q16) << POS_SHIFT;
        self.cy_q20 = i64::from(c.y_q16) << POS_SHIFT;
        self.vx_q16_s = 0;
        self.vy_q16_s = 0;
        self.w_q20 = i64::from(bbox.width_q16().max(2)) << POS_SHIFT;
        self.h_q20 = i64::from(bbox.height_q16().max(2)) << POS_SHIFT;
        self.scale_rate_q16_s = 0;
        self.pos_unc_q16 = 600;
        self.vel_unc_q16 = 8_192;
        self.size_unc_q16 = 600;
        self.accum_gyro_shift_q16 = [0, 0];
        self.vel_streak = [0, 0];
        self.initialized = true;
    }

    #[inline]
    pub const fn is_initialized(&self) -> bool {
        self.initialized
    }

    #[inline]
    pub fn velocity_q16_per_s(&self) -> [i32; 2] {
        [self.vx_q16_s as i32, self.vy_q16_s as i32]
    }

    #[inline]
    pub fn set_velocity_q16_per_s(&mut self, vel: [i32; 2]) {
        self.vx_q16_s = i64::from(vel[0]).clamp(-MAX_VEL_Q16_S, MAX_VEL_Q16_S);
        self.vy_q16_s = i64::from(vel[1]).clamp(-MAX_VEL_Q16_S, MAX_VEL_Q16_S);
    }

    #[inline]
    pub const fn pos_uncertainty_q16(&self) -> u32 {
        self.pos_unc_q16
    }

    #[inline]
    pub(super) const fn has_pending_motion(&self) -> bool {
        self.vel_streak[0] != 0 || self.vel_streak[1] != 0
    }

    /// Current filtered bounding box clamped cleanly to `[0, 65_535]`.
    pub fn current_box(&self) -> RectQ16 {
        if !self.initialized {
            return RectQ16::EMPTY;
        }
        let cx = ((self.cx_q20 + (1 << (POS_SHIFT - 1))) >> POS_SHIFT) as i32;
        let cy = ((self.cy_q20 + (1 << (POS_SHIFT - 1))) >> POS_SHIFT) as i32;
        let w = ((self.w_q20 + (1 << (POS_SHIFT - 1))) >> POS_SHIFT).max(2) as i32;
        let h = ((self.h_q20 + (1 << (POS_SHIFT - 1))) >> POS_SHIFT).max(2) as i32;
        RectQ16::from_center_size_clamped(cx, cy, w, h, 2)
    }

    /// Propagates box position & scale forward by `gyro.dt_us`, applying exact pinhole gyro
    /// ego-motion plus world constant-velocity prediction (lightly damped when `coasting`).
    pub fn predict(
        &mut self,
        optics: &TrackerOptics,
        gyro: GyroSample,
        coasting: bool,
    ) -> KalmanPrediction {
        self.predict_inner(optics, gyro, coasting, false, None)
    }

    /// Propagates a non-semantic `LandmarkTap` box with fixed dimensions and exponential world-
    /// velocity damping (retaining full coasting momentum across brief occlusions once verified).
    pub(super) fn predict_landmark(
        &mut self,
        optics: &TrackerOptics,
        gyro: GyroSample,
        coasting: bool,
        fixed_size_q16: [u16; 2],
    ) -> KalmanPrediction {
        self.predict_inner(optics, gyro, coasting, true, Some(fixed_size_q16))
    }

    /// Propagates a `SpotTap` box strictly via pinhole [`GyroSample`] rotational flow with zero
    /// world velocity and exact locked `[width_q16, height_q16]` (`0` stationary drift/breathing).
    pub(super) fn predict_spot_pinned(
        &mut self,
        optics: &TrackerOptics,
        gyro: GyroSample,
        fixed_size_q16: [u16; 2],
    ) -> KalmanPrediction {
        self.vx_q16_s = 0;
        self.vy_q16_s = 0;
        self.scale_rate_q16_s = 0;
        self.vel_streak = [0, 0];
        self.predict_inner(optics, gyro, false, true, Some(fixed_size_q16))
    }

    fn predict_inner(
        &mut self,
        optics: &TrackerOptics,
        gyro: GyroSample,
        coasting: bool,
        damp_active_vel: bool,
        fixed_size_q16: Option<[u16; 2]>,
    ) -> KalmanPrediction {
        if !self.initialized {
            return KalmanPrediction {
                bbox: RectQ16::EMPTY,
                gyro_shift_q16: (0, 0),
                exited_frame: false,
            };
        }
        if let Some([fw, fh]) = fixed_size_q16 {
            self.w_q20 = i64::from(fw.max(2)) << POS_SHIFT;
            self.h_q20 = i64::from(fh.max(2)) << POS_SHIFT;
            self.scale_rate_q16_s = 0;
        }
        let dt_us = i64::from(gyro.dt_us.min(1_000_000));
        let cur_center = self.current_box().center();
        let (gx_q16, gy_q16) = predict_gyro_shift_q16(cur_center, optics, gyro);

        self.accum_gyro_shift_q16[0] = self.accum_gyro_shift_q16[0]
            .saturating_add(gx_q16)
            .max(-((Q16_ONE as i32) * 4))
            .min((Q16_ONE as i32) * 4);
        self.accum_gyro_shift_q16[1] = self.accum_gyro_shift_q16[1]
            .saturating_add(gy_q16)
            .max(-((Q16_ONE as i32) * 4))
            .min((Q16_ONE as i32) * 4);

        // World motion increment in Q20: `(v_q16_s << 4) * dt_us / 1_000_000`.
        let dx_vel_q20 = ((self.vx_q16_s << POS_SHIFT) * dt_us) / 1_000_000;
        let dy_vel_q20 = ((self.vy_q16_s << POS_SHIFT) * dt_us) / 1_000_000;

        self.cx_q20 = self
            .cx_q20
            .saturating_add((i64::from(gx_q16)) << POS_SHIFT)
            .saturating_add(dx_vel_q20);
        self.cy_q20 = self
            .cy_q20
            .saturating_add((i64::from(gy_q16)) << POS_SHIFT)
            .saturating_add(dy_vel_q20);

        // Scale propagation (disabled on fixed-size tap boxes and while coasting).
        if fixed_size_q16.is_none() && !coasting && self.scale_rate_q16_s != 0 && dt_us > 0 {
            let ds_q16 = ((self.scale_rate_q16_s * dt_us) / 1_000_000).clamp(-16_384, 16_384);
            let dw = ((i128::from(self.w_q20) * i128::from(ds_q16)) >> 16) as i64;
            let dh = ((i128::from(self.h_q20) * i128::from(ds_q16)) >> 16) as i64;
            self.w_q20 = (self.w_q20 + dw).clamp(32, MAX_Q20);
            self.h_q20 = (self.h_q20 + dh).clamp(32, MAX_Q20);
        }

        if coasting && dt_us > 0 {
            // Mild acceleration-uncertainty damping (~4% per 100 ms) prevents runaway on long coasts
            // while retaining >88% of true walking velocity across a 300 ms occlusion.
            let damp_num = (1_000_000 - (dt_us * 4 / 10).min(250_000)).max(750_000);
            self.vx_q16_s = (self.vx_q16_s * damp_num) / 1_000_000;
            self.vy_q16_s = (self.vy_q16_s * damp_num) / 1_000_000;
            self.scale_rate_q16_s = (self.scale_rate_q16_s * 7) / 8;
        } else if damp_active_vel && dt_us > 0 {
            // Continuous non-semantic velocity decay (`tau = 850 ms` during prediction, tightened
            // to `tau = 90 ms` whenever innovations fall inside the deadband) prevents open-loop
            // drift amplification while keeping steady-state pan lag under 3 px.
            self.vx_q16_s = damp_velocity_tau(self.vx_q16_s, dt_us, 850_000);
            self.vy_q16_s = damp_velocity_tau(self.vy_q16_s, dt_us, 850_000);
        }

        // Check whether predicted center swept past the sensor edge by more than half box width.
        let half_w = self.w_q20 / 2;
        let half_h = self.h_q20 / 2;
        let exited_frame = self.cx_q20 < -half_w
            || self.cx_q20 > MAX_Q20 + half_w
            || self.cy_q20 < -half_h
            || self.cy_q20 > MAX_Q20 + half_h;

        // Absorb outward world velocity on sensor-border contact so a subsequent border-clamped
        // observation never reverses the velocity sign into a wall-to-wall ricochet.
        if self.cx_q20 <= half_w && self.vx_q16_s < 0 {
            self.vx_q16_s = 0;
            self.vel_streak[0] = 0;
            if !coasting && gx_q16 == 0 && half_w <= MAX_Q20 / 2 {
                self.cx_q20 = self.cx_q20.max(half_w);
            }
        } else if self.cx_q20 >= MAX_Q20 - half_w && self.vx_q16_s > 0 {
            self.vx_q16_s = 0;
            self.vel_streak[0] = 0;
            if !coasting && gx_q16 == 0 && half_w <= MAX_Q20 / 2 {
                self.cx_q20 = self.cx_q20.min(MAX_Q20 - half_w);
            }
        }
        if self.cy_q20 <= half_h && self.vy_q16_s < 0 {
            self.vy_q16_s = 0;
            self.vel_streak[1] = 0;
            if !coasting && gy_q16 == 0 && half_h <= MAX_Q20 / 2 {
                self.cy_q20 = self.cy_q20.max(half_h);
            }
        } else if self.cy_q20 >= MAX_Q20 - half_h && self.vy_q16_s > 0 {
            self.vy_q16_s = 0;
            self.vel_streak[1] = 0;
            if !coasting && gy_q16 == 0 && half_h <= MAX_Q20 / 2 {
                self.cy_q20 = self.cy_q20.min(MAX_Q20 - half_h);
            }
        }

        // Soft-clamp center slightly outside frame edges during active tracking.
        self.cx_q20 = self.cx_q20.max(-half_w).min(MAX_Q20 + half_w);
        self.cy_q20 = self.cy_q20.max(-half_h).min(MAX_Q20 + half_h);

        // Grow covariance linearly with `dt_us` plus proportional gyro-scale/parallax uncertainty
        // during active pans (`0` when stationary) so verified visual updates promptly correct
        // residual gyro calibration or translational parallax error.
        let q_gyro = (gx_q16.unsigned_abs().saturating_add(gy_q16.unsigned_abs())) / 6;
        let q_pos = (((dt_us as u64) * 3_600 / 1_000_000) as u32)
            .saturating_add(8)
            .saturating_add(q_gyro);
        let q_vel = ((dt_us as u64) * 12_000 / 1_000_000) as u32 + 16;
        let q_sz = if fixed_size_q16.is_some() {
            0
        } else {
            ((dt_us as u64) * 2_000 / 1_000_000) as u32 + 4
        };
        self.pos_unc_q16 = self.pos_unc_q16.saturating_add(q_pos).min(32_768);
        self.vel_unc_q16 = self.vel_unc_q16.saturating_add(q_vel).min(65_535);
        self.size_unc_q16 = self.size_unc_q16.saturating_add(q_sz).min(32_768);

        KalmanPrediction {
            bbox: self.current_box(),
            gyro_shift_q16: (gx_q16, gy_q16),
            exited_frame,
        }
    }

    /// Measurement update with observed `meas_box`, measurement confidence `meas_conf_q16`,
    /// and elapsed time since the previous measurement `meas_dt_us` (never called while occluded).
    pub fn update(&mut self, meas_box: RectQ16, meas_conf_q16: u16, meas_dt_us: u32) {
        self.update_inner(meas_box, meas_conf_q16, meas_dt_us, UpdateMode::SEMANTIC);
    }

    /// Damped, deadbanded measurement update for non-semantic `LandmarkTap` / template-only tracks.
    ///
    /// Scales velocity gain by correlation peak uniqueness (`uniqueness_q8`), requires two
    /// consecutive same-sign significant innovations before exciting world velocity from rest,
    /// decays velocity rapidly when stationary or low-uniqueness, and keeps box size fixed when
    /// `fixed_size_q16` is supplied.
    pub(super) fn update_non_semantic(
        &mut self,
        meas_box: RectQ16,
        meas_conf_q16: u16,
        meas_dt_us: u32,
        uniqueness_q8: u8,
        fixed_size_q16: Option<[u16; 2]>,
    ) {
        self.update_inner(
            meas_box,
            meas_conf_q16,
            meas_dt_us,
            UpdateMode {
                non_semantic: true,
                uniqueness_q8,
                fixed_size_q16,
            },
        );
    }

    fn update_inner(
        &mut self,
        meas_box: RectQ16,
        meas_conf_q16: u16,
        meas_dt_us: u32,
        mode: UpdateMode,
    ) {
        if !meas_box.is_valid() {
            return;
        }
        if !self.initialized {
            self.init(meas_box);
            if let Some([fw, fh]) = mode.fixed_size_q16 {
                self.w_q20 = i64::from(fw.max(2)) << POS_SHIFT;
                self.h_q20 = i64::from(fh.max(2)) << POS_SHIFT;
            }
            return;
        }
        // Higher measurement confidence -> lower observation noise `r_pos` (sharper on high-PSR
        // `LandmarkTap` corners so sub-pixel anchored matches track smooth pans without lag).
        let conf = u32::from(meas_conf_q16.max(4_096));
        let base_r: u64 = if mode.non_semantic && mode.uniqueness_q8 >= 192 {
            200
        } else {
            380
        };
        let r_pos = ((base_r * u64::from(Q16_ONE)) / u64::from(conf)).clamp(120, 8_192) as u32;
        let r_sz = (r_pos * 3 / 2).min(12_288);

        // Kalman gain in Q10 (`0..=1024`): `K = P / (P + R)`.
        let min_k_pos: u64 = if mode.non_semantic && mode.uniqueness_q8 >= 192 {
            704
        } else {
            128
        };
        let k_pos_q10 = ((u64::from(self.pos_unc_q16) << 10)
            / u64::from(self.pos_unc_q16 + r_pos).max(1))
        .clamp(min_k_pos, 960) as i64;
        let k_sz_q10 = ((u64::from(self.size_unc_q16) << 10)
            / u64::from(self.size_unc_q16 + r_sz).max(1))
        .clamp(96, 896) as i64;

        let prev_cx_q20 = self.cx_q20;
        let prev_cy_q20 = self.cy_q20;
        let half_w = self.w_q20 / 2;
        let half_h = self.h_q20 / 2;

        let mc = meas_box.center();
        let mcx_q20 = i64::from(mc.x_q16) << POS_SHIFT;
        let mcy_q20 = i64::from(mc.y_q16) << POS_SHIFT;
        let raw_innov_x = mcx_q20 - prev_cx_q20;
        let raw_innov_y = mcy_q20 - prev_cy_q20;

        let (pos_db, vel_db) = if mode.non_semantic {
            (LANDMARK_POS_DEADBAND_Q20, LANDMARK_VEL_DEADBAND_Q20)
        } else {
            (SEMANTIC_POS_DEADBAND_Q20, SEMANTIC_VEL_DEADBAND_Q20)
        };
        let innov_x_q20 = if raw_innov_x.abs() <= pos_db {
            0
        } else {
            raw_innov_x
        };
        let innov_y_q20 = if raw_innov_y.abs() <= pos_db {
            0
        } else {
            raw_innov_y
        };

        // Detect border-clamped observations (including 1/2-LSB odd-width center rounding) so
        // frame-edge clipping never injects an inward rebound innovation into `vx_q16_s` / `vy_q16_s`.
        let clamped_x = (meas_box.x0_q16 == 0 && prev_cx_q20 <= half_w && raw_innov_x >= -16)
            || (meas_box.x1_q16 >= BORDER_HI_Q16
                && prev_cx_q20 >= MAX_Q20 - half_w
                && raw_innov_x <= 16);
        let clamped_y = (meas_box.y0_q16 == 0 && prev_cy_q20 <= half_h && raw_innov_y >= -16)
            || (meas_box.y1_q16 >= BORDER_HI_Q16
                && prev_cy_q20 >= MAX_Q20 - half_h
                && raw_innov_y <= 16);

        self.cx_q20 = (self.cx_q20 + ((k_pos_q10 * innov_x_q20) >> 10)).clamp(0, MAX_Q20);
        self.cy_q20 = (self.cy_q20 + ((k_pos_q10 * innov_y_q20) >> 10)).clamp(0, MAX_Q20);

        let prev_w = self.w_q20.max(32);
        let prev_h = self.h_q20.max(32);
        let (innov_w, innov_h) = if let Some([fw, fh]) = mode.fixed_size_q16 {
            self.w_q20 = i64::from(fw.max(2)) << POS_SHIFT;
            self.h_q20 = i64::from(fh.max(2)) << POS_SHIFT;
            self.scale_rate_q16_s = 0;
            (0, 0)
        } else {
            let mw_q20 = i64::from(meas_box.width_q16().max(2)) << POS_SHIFT;
            let mh_q20 = i64::from(meas_box.height_q16().max(2)) << POS_SHIFT;
            let iw = mw_q20 - self.w_q20;
            let ih = mh_q20 - self.h_q20;
            if iw.abs() > pos_db {
                self.w_q20 = (self.w_q20 + ((k_sz_q10 * iw) >> 10)).clamp(32, MAX_Q20);
            }
            if ih.abs() > pos_db {
                self.h_q20 = (self.h_q20 + ((k_sz_q10 * ih) >> 10)).clamp(32, MAX_Q20);
            }
            (iw, ih)
        };

        // Update world velocity from gyro-subtracted residual innovation.
        if meas_dt_us >= 2_000 {
            let dt_i64 = i64::from(meas_dt_us.min(1_000_000));
            let dt = i128::from(dt_i64);
            let r_vel = if mode.non_semantic {
                10_000u32
            } else {
                6_000u32
            };
            let raw_k_vel = ((u64::from(self.vel_unc_q16) << 10)
                / u64::from(self.vel_unc_q16 + r_vel).max(1))
            .clamp(96, if mode.non_semantic { 512 } else { 640 });
            let k_vel_q10 = if mode.non_semantic {
                ((raw_k_vel * u64::from(mode.uniqueness_q8)) / 255) as i128
            } else {
                raw_k_vel as i128
            };

            // Guard against partial-occlusion leading-edge clipping (e.g. a face sliding behind a
            // vertical pillar, pole, or crossing person): when width drops >= 25% in one step while
            // height holds within 25% (unlike isotropic depth retreat), the clipped centroid jumps
            // backward against true motion — preserve `vx_q16_s` instead of reversing it.
            let clip_hold_x = !mode.non_semantic
                && mode.fixed_size_q16.is_none()
                && meas_dt_us <= 200_000
                && innov_w * 4 <= -prev_w
                && innov_h * 4 >= -prev_h
                && self.vx_q16_s != 0
                && (raw_innov_x > 0) != (self.vx_q16_s > 0);
            let clip_hold_y = !mode.non_semantic
                && mode.fixed_size_q16.is_none()
                && meas_dt_us <= 200_000
                && innov_h * 4 <= -prev_h
                && innov_w * 4 >= -prev_w
                && self.vy_q16_s != 0
                && (raw_innov_y > 0) != (self.vy_q16_s > 0);

            // X-axis velocity update with border-clamp absorption, sub-pixel deadband, and
            // consecutive-sign excitation gating on non-semantic / low-uniqueness updates.
            if clamped_x {
                self.vx_q16_s = 0;
                self.vel_streak[0] = 0;
            } else if clip_hold_x {
                // Retain pre-occlusion velocity through the leading-edge clip.
            } else if raw_innov_x.abs() <= vel_db || (mode.non_semantic && mode.uniqueness_q8 < 48)
            {
                self.vel_streak[0] = 0;
                let tau = if mode.non_semantic { 90_000 } else { 320_000 };
                self.vx_q16_s = damp_velocity_tau(self.vx_q16_s, dt_i64, tau);
            } else {
                let sx = if raw_innov_x > 0 { 1 } else { -1 };
                self.vel_streak[0] = advance_sign_streak(self.vel_streak[0], sx);
                if !mode.non_semantic
                    || self.vel_streak[0].unsigned_abs() >= 2
                    || (self.vx_q16_s != 0 && (self.vx_q16_s > 0) != (raw_innov_x > 0))
                {
                    let dvx = ((k_vel_q10 * (i128::from(raw_innov_x) >> POS_SHIFT) * 1_000_000)
                        / (dt * 1_024)) as i64;
                    let base_vx = if mode.non_semantic && mode.uniqueness_q8 < 160 {
                        damp_velocity_tau(self.vx_q16_s, dt_i64, 180_000)
                    } else {
                        self.vx_q16_s
                    };
                    self.vx_q16_s = (base_vx + dvx).clamp(-MAX_VEL_Q16_S, MAX_VEL_Q16_S);
                } else {
                    self.vx_q16_s = damp_velocity_tau(self.vx_q16_s, dt_i64, 140_000);
                }
            }

            // Y-axis velocity update (symmetric).
            if clamped_y {
                self.vy_q16_s = 0;
                self.vel_streak[1] = 0;
            } else if clip_hold_y {
                // Retain pre-occlusion velocity through the leading-edge clip.
            } else if raw_innov_y.abs() <= vel_db || (mode.non_semantic && mode.uniqueness_q8 < 48)
            {
                self.vel_streak[1] = 0;
                let tau = if mode.non_semantic { 90_000 } else { 320_000 };
                self.vy_q16_s = damp_velocity_tau(self.vy_q16_s, dt_i64, tau);
            } else {
                let sy = if raw_innov_y > 0 { 1 } else { -1 };
                self.vel_streak[1] = advance_sign_streak(self.vel_streak[1], sy);
                if !mode.non_semantic
                    || self.vel_streak[1].unsigned_abs() >= 2
                    || (self.vy_q16_s != 0 && (self.vy_q16_s > 0) != (raw_innov_y > 0))
                {
                    let dvy = ((k_vel_q10 * (i128::from(raw_innov_y) >> POS_SHIFT) * 1_000_000)
                        / (dt * 1_024)) as i64;
                    let base_vy = if mode.non_semantic && mode.uniqueness_q8 < 160 {
                        damp_velocity_tau(self.vy_q16_s, dt_i64, 180_000)
                    } else {
                        self.vy_q16_s
                    };
                    self.vy_q16_s = (base_vy + dvy).clamp(-MAX_VEL_Q16_S, MAX_VEL_Q16_S);
                } else {
                    self.vy_q16_s = damp_velocity_tau(self.vy_q16_s, dt_i64, 140_000);
                }
            }

            // Fractional log-scale innovation `0.5 * (dw/w + dh/h)` (disabled on fixed-size taps).
            if mode.fixed_size_q16.is_none() {
                if innov_w.abs() <= SIZE_RATE_DEADBAND_Q20
                    && innov_h.abs() <= SIZE_RATE_DEADBAND_Q20
                {
                    self.scale_rate_q16_s = (self.scale_rate_q16_s * 3) / 4;
                } else {
                    let sw_q16 = (i128::from(innov_w) << 16) / i128::from(prev_w);
                    let sh_q16 = (i128::from(innov_h) << 16) / i128::from(prev_h);
                    let s_innov_q16 = (sw_q16 + sh_q16) / 2;
                    let dvs = ((s_innov_q16 * 1_000_000) / (dt * 4)) as i64;
                    self.scale_rate_q16_s = (self.scale_rate_q16_s * 3 / 4 + dvs)
                        .clamp(-MAX_SCALE_RATE_Q16_S, MAX_SCALE_RATE_Q16_S);
                }
            }

            if k_vel_q10 > 0 {
                self.vel_unc_q16 = (((1_024 - k_vel_q10 as u64) * u64::from(self.vel_unc_q16))
                    >> 10)
                    .max(256) as u32;
            }
        }

        self.pos_unc_q16 =
            (((1_024 - k_pos_q10 as u64) * u64::from(self.pos_unc_q16)) >> 10).max(64) as u32;
        if mode.fixed_size_q16.is_none() {
            self.size_unc_q16 =
                (((1_024 - k_sz_q10 as u64) * u64::from(self.size_unc_q16)) >> 10).max(64) as u32;
        }
    }
}
