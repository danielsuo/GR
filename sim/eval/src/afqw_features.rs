//! Strictly observation-only causal `AFDSHD01` `physics_res` feature extractors
//! matching `af/scripts/af_common.py::extract_afds_physics_batch` element-for-element.
//!
//! # Leakage & phase-isolation boundary
//! - Nothing in this module imports or accepts `z_subj`, ground-truth depth maps,
//!   `Gr4PlantTolerance`, or any plant-internal state.
//! - [`SceneCausalInput`] (`H3_scene`) and [`DefocusFrameCausal`] (`H2_defocus`)
//!   contain **zero** phase-detection fields; their `from_frame_obs` /
//!   `from_af_obs` constructors read only `cdaf`, rendered non-phase pixels, and
//!   the 20 phase-free telemetry columns (`AFDS_NON_PHASE_SCALAR_COLS`).
//! - Only [`SplitPupilFrameCausal`] (`H1_split_pupil`) reads `zaf_raw`,
//!   `zaf_profile`, `pdaf_zones`, and the 6 phase scalar columns.

#![forbid(unsafe_code)]

use gr_af_core::{
    AfFrameObs, AfObservation, CameraProfile, CdafSample, MotorDir, SensorReadoutMode,
    PHASE_CORR_TAPS, PHASE_RAW_MAX_ROWS,
};
use gr_af_vision::afqw::{
    AFDS_DEFOCUS2_IN_DIM, AFDS_DEFOCUS3_IN_DIM, AFDS_SCENENET_IN_DIM, AFDS_SPLIT_PUPIL_IN_DIM,
};
use thiserror::Error;

pub const STRIP_ROWS: usize = PHASE_RAW_MAX_ROWS; // 9
pub const STRIP_W: usize = 116;
pub const CDAF_DIM: usize = 50;
pub const SCALAR_DIM: usize = 26;
pub const NON_PHASE_SCALAR_DIM: usize = 20;
pub const SCENE_SCALAR_DIM: usize = 12;
pub const PREV_SCALAR_DIM: usize = 10;
pub const ZONE_DIM: usize = 10;
pub const ROI_LUMA_W: usize = 48;
pub const ROI_LUMA_H: usize = 32;
pub const YCC_LO_W: usize = 128;
pub const YCC_LO_H: usize = 96;
pub const SCENE_SPATIAL_W: usize = 64;
pub const SCENE_SPATIAL_H: usize = 48;
pub const SCENE_DEFAULT_PRIOR_DEPTH_M: f64 = 2.0;

/// Exact 20 non-phase indices of `AFDSHD01` `scalar[0..26]` (omits phase cols
/// `17, 21, 22, 23, 24, 25`).
pub const AFDS_NON_PHASE_SCALAR_COLS: [usize; NON_PHASE_SCALAR_DIM] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20,
];

/// 33-node dual-band Lorentzian DfD profile-likelihood grid (`µm`), matching
/// `af_common.py::DFD_LORENTZ_GRID_UM`.
pub const DFD_LORENTZ_GRID_UM: [f64; 33] = [
    -1200.0, -900.0, -680.0, -520.0, -400.0, -310.0, -240.0, -185.0, -140.0, -105.0, -75.0, -52.0,
    -34.0, -20.0, -10.0, -4.0, 0.0, 4.0, 10.0, 20.0, 34.0, 52.0, 75.0, 105.0, 140.0, 185.0, 240.0,
    310.0, 400.0, 520.0, 680.0, 900.0, 1200.0,
];

#[derive(Debug, Error, Clone, PartialEq)]
pub enum AfqwFeatureError {
    #[error("defocus_scale_um must be positive and finite (got {0})")]
    InvalidDefocusScale(f64),
    #[error("defocus sequence length must be 2 or 3 (got {0})")]
    InvalidDefocusLen(usize),
    #[error("ycc_128x96 length mismatch: expected {expected}, got {actual}")]
    InvalidYccLen { expected: usize, actual: usize },
}

/// Public, nominal camera geometry constants used by causal feature extraction
/// (zero per-unit tolerances or ground truth).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraFeatureGeom {
    pub um_per_step: f64,
    pub backlash_steps: f64,
    pub pixel_pitch_um: f64,
    pub fallback_k_pd_um_per_px: f64,
    pub infinity_pos_steps: i32,
    pub focal_length_mm: f64,
}

impl CameraFeatureGeom {
    /// Builds multi-rate / `AFDSHD01` feature geometry from a validated public
    /// [`CameraProfile`], pairing `lens.image_plane_um_per_step` with
    /// `actuator.infinity_pos_steps` (e.g. `7.32 µm/step` at `-130` on
    /// `ricoh_gr4`, matching `Gr4MultiRatePlant`, `af/data`, and `af_common.py`).
    pub fn from_profile(profile: &CameraProfile) -> Self {
        let min_f = profile.lens.min_f_number;
        let fb_kpd = profile
            .phase_detect()
            .phase_slope_um_per_px(min_f)
            .unwrap_or(0.0);
        Self {
            um_per_step: profile.lens.image_plane_um_per_step,
            backlash_steps: profile.actuator().backlash_steps.max(0.0),
            pixel_pitch_um: profile.sensor().pixel_pitch_um,
            fallback_k_pd_um_per_px: fb_kpd,
            infinity_pos_steps: profile.actuator().infinity_pos_steps,
            focal_length_mm: profile.lens.focal_length_mm,
        }
    }

    /// Builds feature geometry for the single-rate `LeadscrewPlant` convention
    /// (`optical_um = optical_pulse * profile.nominal_um_per_step()`, infinity
    /// at pulse `0`, mapping `[0, pos_max_steps]` onto `[0, normal_stroke_um]`).
    pub fn for_single_rate_plant(profile: &CameraProfile) -> Self {
        Self {
            um_per_step: profile.nominal_um_per_step(),
            infinity_pos_steps: 0,
            ..Self::from_profile(profile)
        }
    }
}

/// Extracted `physics_res` features with an NHWC `u8` spatial tensor
/// (`defocus2`, `defocus3`, `scenenet`).
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedPhysicsU8 {
    pub x: Vec<f32>,
    pub img: Vec<u8>,
    pub cond: [f32; 6],
    pub anchor_mu_um: f32,
    pub anchor_sig_um: f32,
    pub nom_opt_um: f32,
}

/// Extracted `physics_res` features with an NWC `f32` spatial tensor
/// (`split_pupil`, rounded to IEEE binary16 matching `af_common.py`).
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedPhysicsF32 {
    pub x: Vec<f32>,
    pub img: Vec<f32>,
    pub cond: [f32; 6],
    pub anchor_mu_um: f32,
    pub anchor_sig_um: f32,
    pub nom_opt_um: f32,
}

/// Strictly phase-free causal input for `H3_scene` (`scenenet`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneCausalInput<'a> {
    /// Planar CHW BT.601 full-range `YCbCr` (`3 * 96 * 128 = 36_864` bytes).
    pub ycc_128x96: &'a [u8],
    /// `[ev, log2_iso, exp_ms, af_f, shoot_f, fl_mm, cmd_rel_p, dir, roi_x, roi_y, gx, gy]`.
    pub scalar12: [f32; SCENE_SCALAR_DIM],
}

/// Strictly phase-free telemetry metadata for single-rate [`AfObservation`] packing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonPhaseFrameMeta {
    pub af_aperture_f: f64,
    pub shooting_aperture_f: f64,
    pub frame_age_ms: f64,
    pub mode_id: f32,
    pub svr: u8,
    pub is_pre_s1_cached: bool,
    pub in_motion_blur_um: f64,
    pub lens_velocity_pps: f64,
}

/// Strictly phase-free causal single-frame input for `H2_defocus` (`defocus2`/`defocus3`).
#[derive(Debug, Clone, PartialEq)]
pub struct DefocusFrameCausal {
    pub cdaf: [f32; CDAF_DIM],
    pub scalar_non_phase: [f32; NON_PHASE_SCALAR_DIM],
    pub roi_luma: [u8; ROI_LUMA_W * ROI_LUMA_H],
}

/// Causal single-frame input for `H1_split_pupil` (phase-dependent).
#[derive(Debug, Clone, PartialEq)]
pub struct SplitPupilFrameCausal {
    pub left_sum: [u32; STRIP_ROWS * STRIP_W],
    pub right_sum: [u32; STRIP_ROWS * STRIP_W],
    pub left_clip: [u32; STRIP_ROWS * 4],
    pub right_clip: [u32; STRIP_ROWS * 4],
    pub strip_meta: [u16; 12],
    pub taps49: [f32; PHASE_CORR_TAPS],
    pub zaf_valid_mask: u64,
    pub zones: [f32; 9 * ZONE_DIM],
    pub cdaf: [f32; CDAF_DIM],
    pub scalar26: [f32; SCALAR_DIM],
    pub has_phase: bool,
    pub best_defocus_um: f32,
    pub best_conf: f32,
    pub cmd_rel_pulse: f32,
    pub motor_dir_f: f32,
    pub timestamp_ms: f32,
    pub mode_id: f32,
    pub stack_n: u16,
}

/// Compact causal history summary of one prior `H1_split_pupil` frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitPupilPrev {
    pub scalar: [f32; PREV_SCALAR_DIM],
    pub taps49: [f32; PHASE_CORR_TAPS],
}

#[inline]
pub fn finite_f32(v: f64) -> f32 {
    if v.is_finite() {
        (v as f32).clamp(-1.0e9, 1.0e9)
    } else {
        0.0
    }
}

#[inline]
fn nan0(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

#[inline]
fn dir_to_f32(d: MotorDir) -> f32 {
    match d {
        MotorDir::Near => 1.0,
        MotorDir::Far => -1.0,
    }
}

#[inline]
pub fn mode_sm_id(m: SensorReadoutMode) -> f32 {
    match m {
        SensorReadoutMode::Sm9Lv60 => 9.0,
        SensorReadoutMode::Sm20Caf50 => 20.0,
        SensorReadoutMode::Sm21Caf100 => 21.0,
        SensorReadoutMode::Sm23Caf200 => 23.0,
        SensorReadoutMode::Sm26Caf400 => 26.0,
    }
}

/// Rounds a finite `f32` to IEEE-754 binary16 (round-to-nearest-even) and back
/// to `f32`, matching `numpy`'s `.astype(np.float16).astype(np.float32)`.
#[inline]
pub fn round_f32_to_f16(x: f32) -> f32 {
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000;
    let abs = bits & 0x7FFF_FFFF;
    if abs >= 0x7F80_0000 {
        return x;
    }
    if abs >= 0x477F_E000 {
        return f32::from_bits(sign | 0x7F80_0000);
    }
    if abs < 0x3300_0001 {
        return f32::from_bits(sign);
    }
    let h_abs: u16 = if abs < 0x3880_0000 {
        let exp = (abs >> 23) as i32;
        let mant = (abs & 0x007F_FFFF) | 0x0080_0000;
        let shift = (113 - exp + 13) as u32;
        let q = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let inc = u32::from(rem > half || (rem == half && (q & 1) != 0));
        (q + inc) as u16
    } else {
        let mant_round = (abs & 0x0000_1FFF) > 0x0000_1000
            || ((abs & 0x0000_1FFF) == 0x0000_1000 && (abs & 0x0000_2000) != 0);
        let base = (abs - 0x3800_0000) >> 13;
        (base + u32::from(mant_round)) as u16
    };
    let h_exp = u32::from(h_abs >> 10);
    let h_mant = u32::from(h_abs & 0x03FF);
    if h_exp == 0 {
        if h_mant == 0 {
            f32::from_bits(sign)
        } else {
            let v = (h_mant as f32) * (1.0 / 16_777_216.0);
            if sign != 0 {
                -v
            } else {
                v
            }
        }
    } else if h_exp == 31 {
        f32::from_bits(sign | 0x7F80_0000)
    } else {
        f32::from_bits(sign | ((h_exp + 112) << 23) | (h_mant << 13))
    }
}

/// Packs a causal [`CdafSample`] into the 50-element `AFDSHD01` layout
/// (matching `af/data/src/build.rs::pack_cdaf`).
pub fn pack_cdaf(c: &CdafSample) -> [f32; CDAF_DIM] {
    let mut out = [0.0f32; CDAF_DIM];
    out[0] = finite_f32(c.fv_hi);
    out[1] = finite_f32(c.fv_lo);
    out[2] = finite_f32(c.luma);
    out[3] = finite_f32(c.noise_floor_est);
    if let Some(d) = &c.detail {
        out[4] = finite_f32(d.fv_hi_h);
        out[5] = finite_f32(d.fv_hi_v);
        out[6] = finite_f32(d.fv_lo_h);
        out[7] = finite_f32(d.fv_lo_v);
        out[8] = finite_f32(d.noise_floor_lo_est);
        out[9] = finite_f32(d.noise_sd_hi_est);
        out[10] = finite_f32(d.noise_sd_lo_est);
        out[11] = finite_f32(d.luma_p99);
        out[12] = finite_f32(d.noise_sigma_est);
        out[13] = finite_f32(d.clipped_fraction);
        for i in 0..9 {
            out[14 + i] = finite_f32(d.tile_fv_hi[i]);
            out[23 + i] = finite_f32(d.tile_fv_lo[i]);
            out[32 + i] = finite_f32(d.tile_noise_floor[i]);
            out[41 + i] = finite_f32(d.tile_clipped_frac[i]);
        }
    }
    out
}

impl<'a> SceneCausalInput<'a> {
    /// Packs `H3_scene` strictly from non-phase fields of [`AfFrameObs`] and a
    /// rendered `128x96` planar CHW `YCbCr` preview buffer.
    pub fn from_frame_obs(fo: &AfFrameObs, ycc_128x96: &'a [u8], geom: &CameraFeatureGeom) -> Self {
        Self::from_af_obs(
            &fo.obs,
            fo.af_aperture_f,
            fo.shooting_aperture_f,
            ycc_128x96,
            geom,
        )
    }

    /// Packs `H3_scene` strictly from non-phase fields of [`AfObservation`].
    pub fn from_af_obs(
        o: &AfObservation,
        af_aperture_f: f64,
        shooting_aperture_f: f64,
        ycc_128x96: &'a [u8],
        geom: &CameraFeatureGeom,
    ) -> Self {
        let cmd_rel = (o.commanded_pulse - geom.infinity_pos_steps) as f32;
        Self {
            ycc_128x96,
            scalar12: [
                finite_f32(o.ev),
                finite_f32((o.iso.max(1) as f64).log2()),
                finite_f32(f64::from(o.exposure_us) * 1e-3),
                finite_f32(af_aperture_f),
                finite_f32(shooting_aperture_f),
                finite_f32(geom.focal_length_mm),
                cmd_rel,
                dir_to_f32(o.motor_dir),
                finite_f32(o.roi_norm[0]),
                finite_f32(o.roi_norm[1]),
                finite_f32(o.gyro_rad_s[0]),
                finite_f32(o.gyro_rad_s[1]),
            ],
        }
    }
}

impl DefocusFrameCausal {
    /// Packs `H2_defocus` strictly from non-phase fields of [`AfFrameObs`]
    /// (never touches `pdaf_zones`, `zaf_raw`, `zaf_profile`, or `pdaf_enabled`).
    pub fn from_frame_obs(
        fo: &AfFrameObs,
        roi_luma: [u8; ROI_LUMA_W * ROI_LUMA_H],
        geom: &CameraFeatureGeom,
    ) -> Self {
        Self::from_af_obs(
            &fo.obs,
            NonPhaseFrameMeta {
                af_aperture_f: fo.af_aperture_f,
                shooting_aperture_f: fo.shooting_aperture_f,
                frame_age_ms: fo.frame_age_ms,
                mode_id: mode_sm_id(fo.sensor_mode),
                svr: fo.svr,
                is_pre_s1_cached: fo.is_pre_s1_cached,
                in_motion_blur_um: fo.in_motion_blur_um,
                lens_velocity_pps: fo.lens_velocity_pps,
            },
            roi_luma,
            geom,
        )
    }

    /// Packs `H2_defocus` strictly from non-phase fields of [`AfObservation`].
    pub fn from_af_obs(
        o: &AfObservation,
        meta: NonPhaseFrameMeta,
        roi_luma: [u8; ROI_LUMA_W * ROI_LUMA_H],
        geom: &CameraFeatureGeom,
    ) -> Self {
        let cmd_rel = (o.commanded_pulse - geom.infinity_pos_steps) as f32;
        let scalar_non_phase = [
            finite_f32(o.ev),                              // 0
            finite_f32((o.iso.max(1) as f64).log2()),      // 1
            o.exposure_us as f32,                          // 2
            finite_f32(o.frame_dt_ms),                     // 3
            finite_f32(meta.frame_age_ms),                 // 4
            finite_f32(meta.af_aperture_f),                // 5
            finite_f32(meta.shooting_aperture_f),          // 6
            finite_f32(geom.focal_length_mm),              // 7
            cmd_rel,                                       // 8
            dir_to_f32(o.motor_dir),                       // 9
            finite_f32(o.roi_norm[0]),                     // 10
            finite_f32(o.roi_norm[1]),                     // 11
            finite_f32(o.gyro_rad_s[0]),                   // 12
            finite_f32(o.gyro_rad_s[1]),                   // 13
            meta.mode_id,                                  // 14
            f32::from(meta.svr),                           // 15
            f32::from(o.coadded_frames),                   // 16
            if meta.is_pre_s1_cached { 1.0 } else { 0.0 }, // 18 (skips 17=pdaf_enabled)
            finite_f32(meta.in_motion_blur_um),            // 19
            finite_f32(meta.lens_velocity_pps),            // 20 (skips 21..=25)
        ];
        Self {
            cdaf: pack_cdaf(&o.cdaf),
            scalar_non_phase,
            roi_luma,
        }
    }
}

impl SplitPupilFrameCausal {
    /// Packs `H1_split_pupil` from a causal [`AfFrameObs`] (matching
    /// `af/data/src/build.rs::pack_gr4_step`).
    pub fn from_frame_obs(fo: &AfFrameObs, geom: &CameraFeatureGeom) -> Self {
        let mut left_sum = [0u32; STRIP_ROWS * STRIP_W];
        let mut right_sum = [0u32; STRIP_ROWS * STRIP_W];
        let mut left_clip = [0u32; STRIP_ROWS * 4];
        let mut right_clip = [0u32; STRIP_ROWS * 4];
        let mut strip_meta = [0u16; 12];
        let mut has_phase = false;
        let mut stack_n = 0u16;

        if let Some(raw) = &fo.zaf_raw {
            let sw = usize::from(raw.strip_w).min(STRIP_W);
            let n_rows = (3 * usize::from(raw.rpt_full)).min(STRIP_ROWS);
            for r in 0..n_rows {
                let src_off = r * usize::from(raw.strip_w);
                let dst_off = r * STRIP_W;
                if src_off + sw <= raw.left_sum.len() {
                    left_sum[dst_off..dst_off + sw]
                        .copy_from_slice(&raw.left_sum[src_off..src_off + sw]);
                    right_sum[dst_off..dst_off + sw]
                        .copy_from_slice(&raw.right_sum[src_off..src_off + sw]);
                }
                left_clip[r * 4..r * 4 + 4].copy_from_slice(&raw.left_clip[r]);
                right_clip[r * 4..r * 4 + 4].copy_from_slice(&raw.right_clip[r]);
            }
            stack_n = u16::from(raw.stack_n);
            strip_meta = [
                raw.k_pd_q6,
                raw.clip_u16,
                raw.effective_age_q2,
                raw.in_box_mask,
                u16::from(raw.strip_w),
                u16::from(raw.roi_w),
                u16::from(raw.half_lag_pad),
                u16::from(raw.max_lag),
                u16::from(raw.rpt_full),
                u16::from(raw.rpt_active),
                stack_n,
                u16::from(raw.stacked_slots),
            ];
            has_phase = raw.stack_n > 0 && raw.in_box_mask != 0;
        }

        let mut taps49 = [0.0f32; PHASE_CORR_TAPS];
        let mut zaf_valid_mask = 0u64;
        let (mut lag_step, mut tap_sig, mut lr_asym, mut sat_frac, mut valid_slots) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        if let Some(zp) = &fo.zaf_profile {
            for (i, &t) in zp.taps.iter().enumerate() {
                taps49[i] = nan0(t);
            }
            zaf_valid_mask = zp.valid_mask;
            lag_step = finite_f32(f64::from(zp.lag_step_um));
            tap_sig = finite_f32(f64::from(zp.tap_noise_sigma));
            lr_asym = finite_f32(f64::from(zp.lr_asymmetry));
            sat_frac = finite_f32(f64::from(zp.sat_fraction));
            valid_slots = f32::from(zp.valid_ring_slots);
        }

        let mut zones = [0.0f32; 9 * ZONE_DIM];
        let mut best_conf = 0.0f32;
        let mut best_defocus_um = 0.0f32;
        for z in &fo.obs.pdaf_zones {
            let zi = usize::from(z.zone_id);
            if zi >= 9 {
                continue;
            }
            let o = zi * ZONE_DIM;
            zones[o] = if z.in_pdaf_region { 1.0 } else { 0.0 };
            zones[o + 1] = finite_f32(z.phase_defocus_um);
            zones[o + 2] = finite_f32(z.confidence);
            zones[o + 3] = finite_f32(z.contrast_l);
            zones[o + 4] = finite_f32(z.contrast_r);
            zones[o + 5] = finite_f32(z.sigma_um);
            zones[o + 6] = finite_f32(z.pkr);
            zones[o + 7] = finite_f32(z.hv_ratio);
            zones[o + 8] = finite_f32(z.clipped_fraction);
            zones[o + 9] = finite_f32(z.roi_weight);
            let conf_f = finite_f32(z.confidence);
            if z.in_pdaf_region && conf_f > best_conf {
                best_conf = conf_f;
                best_defocus_um = finite_f32(z.phase_defocus_um);
            }
        }

        let o = &fo.obs;
        let cmd_rel = (o.commanded_pulse - geom.infinity_pos_steps) as f32;
        let dir_f = dir_to_f32(o.motor_dir);
        let sm = mode_sm_id(fo.sensor_mode);
        let scalar26 = [
            finite_f32(o.ev),
            finite_f32((o.iso.max(1) as f64).log2()),
            o.exposure_us as f32,
            finite_f32(o.frame_dt_ms),
            finite_f32(fo.frame_age_ms),
            finite_f32(fo.af_aperture_f),
            finite_f32(fo.shooting_aperture_f),
            finite_f32(geom.focal_length_mm),
            cmd_rel,
            dir_f,
            finite_f32(o.roi_norm[0]),
            finite_f32(o.roi_norm[1]),
            finite_f32(o.gyro_rad_s[0]),
            finite_f32(o.gyro_rad_s[1]),
            sm,
            f32::from(fo.svr),
            f32::from(o.coadded_frames),
            if fo.pdaf_enabled { 1.0 } else { 0.0 },
            if fo.is_pre_s1_cached { 1.0 } else { 0.0 },
            finite_f32(fo.in_motion_blur_um),
            finite_f32(fo.lens_velocity_pps),
            lag_step,
            tap_sig,
            lr_asym,
            sat_frac,
            valid_slots,
        ];

        Self {
            left_sum,
            right_sum,
            left_clip,
            right_clip,
            strip_meta,
            taps49,
            zaf_valid_mask,
            zones,
            cdaf: pack_cdaf(&o.cdaf),
            scalar26,
            has_phase,
            best_defocus_um,
            best_conf,
            cmd_rel_pulse: cmd_rel,
            motor_dir_f: dir_f,
            timestamp_ms: finite_f32(o.timestamp_ms),
            mode_id: sm,
            stack_n,
        }
    }

    /// Builds the relative [`SplitPupilPrev`] record from `prev` to `self`
    /// (matching `af/data/src/build.rs::make_prev_scalar`).
    pub fn make_prev(&self, prev: &Self) -> SplitPupilPrev {
        SplitPupilPrev {
            scalar: [
                self.cmd_rel_pulse - prev.cmd_rel_pulse,
                prev.motor_dir_f,
                prev.best_defocus_um,
                prev.best_conf,
                prev.cdaf[0],
                prev.cdaf[1],
                prev.cdaf[3],
                (self.timestamp_ms - prev.timestamp_ms).max(0.0),
                prev.mode_id,
                f32::from(prev.stack_n),
            ],
            taps49: prev.taps49,
        }
    }
}

fn scale_scalar26(s: &[f32; SCALAR_DIM]) -> [f32; SCALAR_DIM] {
    let mut sf = [0.0f32; SCALAR_DIM];
    for (i, &v) in s.iter().enumerate() {
        sf[i] = nan0(v);
    }
    [
        sf[0] / 10.0,
        sf[1] / 10.0,
        sf[2].max(0.0).ln_1p() / 10.0,
        sf[3].max(0.0).ln_1p() / 5.0,
        sf[4].max(0.0).ln_1p() / 5.0,
        sf[5] / 8.0,
        sf[6] / 8.0,
        sf[7] / 50.0,
        sf[8] / 200.0,
        sf[9],
        sf[10] - 0.5,
        sf[11] - 0.5,
        sf[12].clamp(-5.0, 5.0),
        sf[13].clamp(-5.0, 5.0),
        sf[14] / 30.0,
        sf[15].max(0.0).ln_1p() / 3.0,
        sf[16] / 8.0,
        sf[17],
        sf[18],
        sf[19].max(0.0).ln_1p() / 5.0,
        sf[20] / 2500.0,
        sf[21] / 50.0,
        sf[22].max(0.0).ln_1p(),
        sf[23].clamp(-2.0, 2.0),
        sf[24].clamp(0.0, 1.0),
        sf[25] / 8.0,
    ]
}

#[inline]
fn nominal_opt_rel_um_1(cmd_rel_p: f32, motor_dir: f32, um_per_step: f64, lash: f64) -> f32 {
    let l = lash.max(0.0) as f32;
    let opt = cmd_rel_p + if motor_dir < 0.0 { l } else { 0.0 };
    opt * (um_per_step as f32)
}

fn nominal_opt_rel_um_seq(cmd: &[f32], mdir: &[f32], um_per_step: f64, lash: f64, out: &mut [f32]) {
    let l = lash.max(0.0) as f32;
    let us = um_per_step as f32;
    out[0] = cmd[0] + if mdir[0] < 0.0 { l } else { 0.0 };
    for t in 1..cmd.len() {
        out[t] = out[t - 1].clamp(cmd[t], cmd[t] + l);
    }
    for v in out.iter_mut().take(cmd.len()) {
        *v *= us;
    }
}

struct GradLap {
    gx2: Vec<f32>,
    gy2: Vec<f32>,
    g2: Vec<f32>,
    lap2: Vec<f32>,
}

fn edge_grad_lap_sq(img: &[f32], h: usize, w: usize, want_grad: bool) -> GradLap {
    let n = h * w;
    let mut gx2 = if want_grad {
        vec![0.0f32; n]
    } else {
        Vec::new()
    };
    let mut gy2 = if want_grad {
        vec![0.0f32; n]
    } else {
        Vec::new()
    };
    let mut g2 = if want_grad {
        vec![0.0f32; n]
    } else {
        Vec::new()
    };
    let mut lap2 = vec![0.0f32; n];
    for y in 0..h {
        let ym = y.saturating_sub(1) * w;
        let yc = y * w;
        let yp = (y + 1).min(h - 1) * w;
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let c = img[yc + x];
            let l = img[yc + xm];
            let r = img[yc + xp];
            let u = img[ym + x];
            let d = img[yp + x];
            let lap = u + d + l + r - 4.0 * c;
            lap2[yc + x] = lap * lap;
            if want_grad {
                let gx = 0.5 * (r - l);
                let gy = 0.5 * (d - u);
                let gxs = gx * gx;
                let gys = gy * gy;
                gx2[yc + x] = gxs;
                gy2[yc + x] = gys;
                g2[yc + x] = gxs + gys;
            }
        }
    }
    GradLap { gx2, gy2, g2, lap2 }
}

fn downsample_2x2(img: &[f32], h: usize, w: usize) -> Vec<f32> {
    let nh = h / 2;
    let nw = w / 2;
    let mut out = vec![0.0f32; nh * nw];
    for y in 0..nh {
        let r0 = (2 * y) * w;
        let r1 = r0 + w;
        for x in 0..nw {
            let x0 = 2 * x;
            out[y * nw + x] =
                0.25 * (img[r0 + x0] + img[r0 + x0 + 1] + img[r1 + x0] + img[r1 + x0 + 1]);
        }
    }
    out
}

#[inline]
fn rect_mean(img: &[f32], stride: usize, y0: usize, x0: usize, bh: usize, bw: usize) -> f32 {
    let mut s = 0.0f64;
    for y in y0..y0 + bh {
        let row = &img[y * stride + x0..y * stride + x0 + bw];
        for &v in row {
            s += f64::from(v);
        }
    }
    (s / ((bh * bw) as f64)) as f32
}

#[inline]
fn rect_mean_std(
    img: &[f32],
    stride: usize,
    y0: usize,
    x0: usize,
    bh: usize,
    bw: usize,
) -> (f32, f32) {
    let m = f64::from(rect_mean(img, stride, y0, x0, bh, bw));
    let mut v = 0.0f64;
    for y in y0..y0 + bh {
        let row = &img[y * stride + x0..y * stride + x0 + bw];
        for &px in row {
            let d = f64::from(px) - m;
            v += d * d;
        }
    }
    (m as f32, (v / ((bh * bw) as f64)).max(0.0).sqrt() as f32)
}

fn tile_means(img: &[f32], stride: usize, gy: usize, gx: usize, bh: usize, bw: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(gy * gx);
    for ty in 0..gy {
        for tx in 0..gx {
            out.push(rect_mean(img, stride, ty * bh, tx * bw, bh, bw));
        }
    }
    out
}

struct CdafPhysics {
    cols: [f32; 14],
    net_hi: f32,
    net_lo: f32,
    sd_hi: f32,
    sd_lo: f32,
    log_hi: f32,
    log_lo: f32,
}

fn cdaf_physics_cols(cd: &[f32; CDAF_DIM]) -> CdafPhysics {
    let nf_hi = cd[3].max(0.0);
    let nf_lo = if cd[8] > 0.0 { cd[8] } else { nf_hi };
    let sd_hi = cd[9].max(1e-9);
    let sd_lo = cd[10].max(1e-9);
    let net_hi = cd[0] - nf_hi;
    let net_lo = cd[1] - nf_lo;
    let net_hh = cd[4] - nf_hi;
    let net_hv = cd[5] - nf_hi;
    let net_lh = cd[6] - nf_lo;
    let net_lv = cd[7] - nf_lo;
    let luma = cd[2].max(1e-4);
    let luma_sq = luma * luma;
    let fl_hi = (0.5 * sd_hi).max(1e-9);
    let fl_lo = (0.5 * sd_lo).max(1e-9);
    let log_hi = net_hi.max(fl_hi).ln();
    let log_lo = net_lo.max(fl_lo).ln();
    let log_hh = net_hh.max(fl_hi).ln();
    let log_hv = net_hv.max(fl_hi).ln();
    let log_lh = net_lh.max(fl_lo).ln();
    let log_lv = net_lv.max(fl_lo).ln();
    let log_luma = luma.ln();
    let cols = [
        log_hi / 10.0,
        log_lo / 10.0,
        ((log_hi - log_lo) / 4.0).clamp(-4.0, 4.0),
        (log_hi - 2.0 * log_luma) / 10.0,
        (log_lo - 2.0 * log_luma) / 10.0,
        ((net_hi / sd_hi).asinh() / 5.0).clamp(-4.0, 4.0),
        ((net_lo / sd_lo).asinh() / 5.0).clamp(-4.0, 4.0),
        ((log_hh - log_hv) / 4.0).clamp(-4.0, 4.0),
        ((log_lh - log_lv) / 4.0).clamp(-4.0, 4.0),
        log_luma / 5.0,
        nf_hi.max(1e-10).ln() / 10.0,
        sd_hi.max(1e-10).ln() / 10.0,
        cd[11].max(1e-4).ln() / 5.0,
        cd[13].clamp(0.0, 1.0),
    ];
    CdafPhysics {
        cols,
        net_hi: net_hi / luma_sq,
        net_lo: net_lo / luma_sq,
        sd_hi: sd_hi / luma_sq,
        sd_lo: sd_lo / luma_sq,
        log_hi,
        log_lo,
    }
}

struct StripView<'a> {
    left: &'a [f32],
    right: &'a [f32],
    vl: &'a [f32],
    vr: &'a [f32],
    stride: usize,
    r0: usize,
    r1: usize,
    x0: usize,
    width: usize,
}

fn row_zncc_curve(
    sv: &StripView<'_>,
    max_lag: usize,
    var_n: f32,
    sym_pad: Option<usize>,
) -> Vec<f32> {
    let width = sv.width;
    let use_sym = sym_pad.is_some_and(|sp| width >= 2 * sp + 8 && max_lag <= 2 * sp);
    let mut out = vec![0.0f32; 2 * max_lag + 1];
    let ml = max_lag as isize;
    for (li, d) in (-ml..=ml).enumerate() {
        let (ls, rs, cnt) = if use_sym {
            let sp = sym_pad.unwrap_or(0) as isize;
            // Python floor division (`d // 2`), NOT truncating division.
            let dl = d.div_euclid(2);
            let dr = d - dl;
            let zw = width - 2 * (sp as usize);
            ((sp - dl) as usize, (sp + dr) as usize, zw)
        } else if d >= 0 {
            let du = d as usize;
            if width < du + 4 {
                continue;
            }
            (0, du, width - du)
        } else {
            let du = (-d) as usize;
            if width < du + 4 {
                continue;
            }
            (du, 0, width - du)
        };
        let mut num = 0.0f32;
        let mut den_l = 0.0f32;
        let mut den_r = 0.0f32;
        let mut ws_tot = 0.0f32;
        let mut active_rows = 0.0f32;
        for r in sv.r0..sv.r1 {
            let base = r * sv.stride + sv.x0;
            let a = &sv.left[base + ls..base + ls + cnt];
            let b = &sv.right[base + rs..base + rs + cnt];
            let vla = &sv.vl[base + ls..base + ls + cnt];
            let vrb = &sv.vr[base + rs..base + rs + cnt];
            let mut ws = 0.0f32;
            let mut sa = 0.0f32;
            let mut sb = 0.0f32;
            for i in 0..cnt {
                let w = vla[i] * vrb[i];
                ws += w;
                sa += a[i] * w;
                sb += b[i] * w;
            }
            if ws <= 0.5 {
                continue;
            }
            let inv = 1.0 / ws.max(1.0);
            let ma = sa * inv;
            let mb = sb * inv;
            for i in 0..cnt {
                let w = vla[i] * vrb[i];
                let am = (a[i] - ma) * w;
                let bm = (b[i] - mb) * w;
                num += am * bm;
                den_l += am * am;
                den_r += bm * bm;
            }
            ws_tot += ws;
            active_rows += 1.0;
        }
        let dof = (ws_tot - active_rows).max(1.0);
        let reg = 0.5 * dof * var_n;
        let denom = ((den_l + reg) * (den_r + reg)).max(1e-20).sqrt();
        out[li] = (num / denom).clamp(-1.0, 1.0);
    }
    out
}

struct CorrAnalysis {
    mu_um: f32,
    disp_px: f32,
    pk_val: f32,
    pkr: f32,
    at_edge: bool,
    cues: [f32; 12],
}

fn analyze_corr_curve(
    curve: &[f32],
    lag_step_px: f32,
    k_pd: f32,
    defocus_scale_um: f32,
    valid_mask: Option<&[bool]>,
) -> CorrAnalysis {
    let n_lags = curve.len();
    let center = (n_lags - 1) / 2;
    let is_v = |i: usize| valid_mask.is_none_or(|m| m[i]);
    let mut any_v = false;
    let mut pk_i = 0usize;
    let mut best_hi = f32::NEG_INFINITY;
    let mut min_lo = f32::INFINITY;
    for (i, &c) in curve.iter().enumerate() {
        let v = is_v(i);
        if v {
            any_v = true;
        }
        let ch = if v { c } else { -1e9 };
        let cl = if v { c } else { 1e9 };
        if ch > best_hi {
            best_hi = ch;
            pk_i = i;
        }
        if cl < min_lo {
            min_lo = cl;
        }
    }
    let y0 = if any_v { curve[pk_i] } else { 0.0 };
    let min_y = if any_v { min_lo } else { 0.0 };
    let im = pk_i.saturating_sub(1);
    let ip = (pk_i + 1).min(n_lags - 1);
    let at_edge = pk_i == 0 || pk_i == n_lags - 1 || !is_v(im) || !is_v(ip);
    let ym = curve[im];
    let yp = curve[ip];
    let denom = ym - 2.0 * y0 + yp;
    let ok_par = any_v && !at_edge && denom < -1e-6;
    let sub = if ok_par {
        (0.5 * (ym - yp) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let curv = if ok_par { (-denom).max(0.0) } else { 0.0 };
    let disp_px = if any_v {
        ((pk_i as f32) - (center as f32) + sub) * lag_step_px
    } else {
        0.0
    };
    let mu_um = disp_px * k_pd;

    let mut pk2_i = 0usize;
    let mut pk2_raw = f32::NEG_INFINITY;
    for (i, &c) in curve.iter().enumerate() {
        let s = if i.abs_diff(pk_i) <= 2 || !is_v(i) {
            -1e9
        } else {
            c
        };
        if s > pk2_raw {
            pk2_raw = s;
            pk2_i = i;
        }
    }
    let has_pk2 = pk2_raw > -1e8;
    let pk2_val = if has_pk2 { pk2_raw } else { min_y };
    let pk2_mu_um = if has_pk2 {
        ((pk2_i as f32) - (center as f32)) * lag_step_px * k_pd
    } else {
        mu_um
    };
    let span = (y0 - min_y).max(0.25);
    let pkr = if any_v {
        ((y0 - pk2_val) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let pk2_ratio = (pk2_val.max(0.0) / y0.max(0.05)).clamp(0.0, 1.0);

    let mut n_peaks = 0u32;
    if n_lags >= 3 {
        let thr = min_y + 0.35 * (y0 - min_y).max(0.15);
        for i in 1..n_lags - 1 {
            let mid = curve[i];
            let l = curve[i - 1];
            let r = curve[i + 1];
            if is_v(i) && mid >= l && mid >= r && (mid > l || mid > r) && mid > thr {
                n_peaks += 1;
            }
        }
    }

    let mut ex_sum = 0.0f32;
    let mut ex = vec![0.0f32; n_lags];
    for (i, &c) in curve.iter().enumerate() {
        if is_v(i) {
            let e = (10.0 * (c - y0)).clamp(-60.0, 0.0).exp();
            ex[i] = e;
            ex_sum += e;
        }
    }
    let inv_ex = 1.0 / ex_sum.max(1e-12);
    let mut soft_px = 0.0f32;
    for (i, &e) in ex.iter().enumerate() {
        let p = e * inv_ex;
        let lag = ((i as f32) - (center as f32)) * lag_step_px;
        soft_px += p * lag;
    }
    let mut soft_var = 0.0f32;
    for (i, &e) in ex.iter().enumerate() {
        let p = e * inv_ex;
        let d = ((i as f32) - (center as f32)) * lag_step_px - soft_px;
        soft_var += p * d * d;
    }
    let soft_mu_um = soft_px * k_pd;
    let soft_std_um = soft_var.max(0.0).sqrt() * k_pd;

    let cues = [
        (mu_um / defocus_scale_um).clamp(-12.0, 12.0),
        y0.clamp(-1.0, 1.0),
        pk2_val.clamp(-1.0, 1.0),
        (pk2_mu_um / defocus_scale_um).clamp(-12.0, 12.0),
        pkr,
        pk2_ratio,
        ((n_peaks as f32) / 8.0).clamp(0.0, 2.0),
        curv.clamp(0.0, 4.0),
        if at_edge { 1.0 } else { 0.0 },
        (soft_mu_um / defocus_scale_um).clamp(-12.0, 12.0),
        soft_std_um.max(0.0).ln_1p() / 6.0,
        sub.clamp(-0.5, 0.5),
    ];
    CorrAnalysis {
        mu_um,
        disp_px,
        pk_val: y0,
        pkr,
        at_edge,
        cues,
    }
}

fn box_bin_1d(
    arr: &[f32],
    mask: &[f32],
    n_rows: usize,
    width: usize,
    bw: usize,
) -> (Vec<f32>, Vec<f32>) {
    let m = width / bw;
    let thr = (bw / 2).max(1) as f32;
    let mut out_a = vec![0.0f32; n_rows * m];
    let mut out_m = vec![0.0f32; n_rows * m];
    for r in 0..n_rows {
        let rb = r * width;
        let ob = r * m;
        for j in 0..m {
            let mut s = 0.0f32;
            let mut ms = 0.0f32;
            for k in 0..bw {
                let mk = mask[rb + j * bw + k];
                s += arr[rb + j * bw + k] * mk;
                ms += mk;
            }
            out_a[ob + j] = s / ms.max(1.0);
            out_m[ob + j] = if ms >= thr { 1.0 } else { 0.0 };
        }
    }
    (out_a, out_m)
}

/// Extracts `H1_split_pupil` (`469` scalar features + `[116, 20]` NWC spatial).
pub fn extract_split_pupil_physics(
    cur: &SplitPupilFrameCausal,
    prev1: Option<&SplitPupilPrev>,
    prev2: Option<&SplitPupilPrev>,
    geom: &CameraFeatureGeom,
    defocus_scale_um: f64,
) -> Result<ExtractedPhysicsF32, AfqwFeatureError> {
    if !defocus_scale_um.is_finite() || defocus_scale_um <= 0.0 {
        return Err(AfqwFeatureError::InvalidDefocusScale(defocus_scale_um));
    }
    let ds = defocus_scale_um as f32;
    let mut sc_raw = [0.0f32; SCALAR_DIM];
    for (i, &v) in cur.scalar26.iter().enumerate() {
        sc_raw[i] = nan0(v);
    }
    let sc = scale_scalar26(&sc_raw);
    let fb_kpd = if sc_raw[21] > 0.0 {
        sc_raw[21]
    } else {
        (geom.fallback_k_pd_um_per_px as f32).max(1.0)
    };

    let sm = &cur.strip_meta;
    let k_pd = if sm[0] > 0 {
        f32::from(sm[0]) / 64.0
    } else {
        fb_kpd.max(1.0)
    };
    let stack_n = f32::from(sm[10]).max(1.0);
    let inv_stack = 1.0 / stack_n;
    let rpt_full = if sm[8] > 0 {
        usize::from(sm[8]).clamp(1, STRIP_ROWS)
    } else {
        STRIP_ROWS / 3
    };
    let rpt_act = if sm[9] > 0 {
        usize::from(sm[9]).min(rpt_full)
    } else {
        rpt_full
    };
    let in_box = u32::from(sm[3]);
    let sw = if sm[4] > 0 {
        usize::from(sm[4]).min(STRIP_W)
    } else {
        STRIP_W
    };

    let mut ls = [0.0f32; STRIP_ROWS * STRIP_W];
    let mut rs = [0.0f32; STRIP_ROWS * STRIP_W];
    let mut lc_bits = [0.0f32; STRIP_ROWS * STRIP_W];
    let mut rc_bits = [0.0f32; STRIP_ROWS * STRIP_W];
    let mut geom_f = [0.0f32; STRIP_ROWS * STRIP_W];
    let mut vl = [0.0f32; STRIP_ROWS * STRIP_W];
    let mut vr = [0.0f32; STRIP_ROWS * STRIP_W];

    for r in 0..STRIP_ROWS {
        let row_ok = r < 3 * rpt_full && (r % rpt_full) < rpt_act;
        let ty = (r / rpt_full).min(2);
        let ty_ok = if in_box > 0 {
            ((in_box >> (3 * ty)) & 7) != 0
        } else {
            true
        };
        for x in 0..STRIP_W {
            let idx = r * STRIP_W + x;
            ls[idx] = (cur.left_sum[idx] as f32) * inv_stack;
            rs[idx] = (cur.right_sum[idx] as f32) * inv_stack;
            let lc = ((cur.left_clip[r * 4 + (x >> 5)] >> (x & 31)) & 1) as f32;
            let rc = ((cur.right_clip[r * 4 + (x >> 5)] >> (x & 31)) & 1) as f32;
            lc_bits[idx] = lc;
            rc_bits[idx] = rc;
            let g = if row_ok && ty_ok && x < sw { 1.0 } else { 0.0 };
            geom_f[idx] = g;
            vl[idx] = (1.0 - lc) * g;
            vr[idx] = (1.0 - rc) * g;
        }
    }

    let mut d2_vals = Vec::with_capacity(STRIP_ROWS * (STRIP_W - 2));
    let mut gx2_sum = 0.0f32;
    let mut v2_cnt = 0.0f32;
    for r in 0..STRIP_ROWS {
        let rb = r * STRIP_W;
        for x in 1..STRIP_W - 1 {
            let ok = vl[rb + x - 1]
                * vl[rb + x]
                * vl[rb + x + 1]
                * vr[rb + x - 1]
                * vr[rb + x]
                * vr[rb + x + 1]
                > 0.5;
            if ok {
                let d2l = ls[rb + x + 1] - 2.0 * ls[rb + x] + ls[rb + x - 1];
                let d2r = rs[rb + x + 1] - 2.0 * rs[rb + x] + rs[rb + x - 1];
                d2_vals.push(0.5 * (d2l * d2l + d2r * d2r));
                let gx = 0.5 * (ls[rb + x + 1] - ls[rb + x - 1]);
                gx2_sum += gx * gx;
                v2_cnt += 1.0;
            }
        }
    }
    let med = if d2_vals.is_empty() {
        0.0f32
    } else {
        d2_vals.sort_by(f32::total_cmp);
        let m = d2_vals.len() / 2;
        if d2_vals.len().is_multiple_of(2) {
            0.5 * (d2_vals[m - 1] + d2_vals[m])
        } else {
            d2_vals[m]
        }
    };
    let var_n = (med / (6.0 * std::f32::consts::LN_2)).max(1e-10);
    let gx_cnt = v2_cnt.max(1.0);
    let net_gx2 = (gx2_sum - 0.5 * var_n * gx_cnt).max(0.0);

    let full_view = |l, r, vla, vrb, w| StripView {
        left: l,
        right: r,
        vl: vla,
        vr: vrb,
        stride: w,
        r0: 0,
        r1: STRIP_ROWS,
        x0: 0,
        width: w,
    };
    let c1 = row_zncc_curve(&full_view(&ls, &rs, &vl, &vr, STRIP_W), 24, var_n, Some(12));
    let (l2, vl2) = box_bin_1d(&ls, &vl, STRIP_ROWS, STRIP_W, 2);
    let (r2, vr2) = box_bin_1d(&rs, &vr, STRIP_ROWS, STRIP_W, 2);
    let m2 = STRIP_W / 2;
    let c2 = row_zncc_curve(&full_view(&l2, &r2, &vl2, &vr2, m2), 16, var_n * 0.5, None);
    let (l4, vl4) = box_bin_1d(&ls, &vl, STRIP_ROWS, STRIP_W, 4);
    let (r4, vr4) = box_bin_1d(&rs, &vr, STRIP_ROWS, STRIP_W, 4);
    let c4 = row_zncc_curve(
        &full_view(&l4, &r4, &vl4, &vr4, STRIP_W / 4),
        12,
        var_n * 0.25,
        None,
    );
    let (l8, vl8) = box_bin_1d(&ls, &vl, STRIP_ROWS, STRIP_W, 8);
    let (r8, vr8) = box_bin_1d(&rs, &vr, STRIP_ROWS, STRIP_W, 8);
    let c8 = row_zncc_curve(
        &full_view(&l8, &r8, &vl8, &vr8, STRIP_W / 8),
        8,
        var_n * 0.125,
        None,
    );

    let a1 = analyze_corr_curve(&c1, 1.0, k_pd, ds, None);
    let a2 = analyze_corr_curve(&c2, 2.0, k_pd, ds, None);
    let a4 = analyze_corr_curve(&c4, 4.0, k_pd, ds, None);
    let a8 = analyze_corr_curve(&c8, 8.0, k_pd, ds, None);

    let mut sub_arr = [0.0f32; 18];
    for tx in 0..3 {
        let x0 = ((tx * m2) / 3).saturating_sub(4);
        let x1 = (((tx + 1) * m2) / 3 + 4).min(m2);
        let sv = StripView {
            left: &l2,
            right: &r2,
            vl: &vl2,
            vr: &vr2,
            stride: m2,
            r0: 0,
            r1: STRIP_ROWS,
            x0,
            width: x1 - x0,
        };
        let ct = row_zncc_curve(&sv, 8, var_n * 0.5, None);
        let at = analyze_corr_curve(&ct, 2.0, k_pd, ds, None);
        sub_arr[tx * 3] = (at.mu_um / ds).clamp(-10.0, 10.0);
        sub_arr[tx * 3 + 1] = at.pk_val;
        sub_arr[tx * 3 + 2] = at.pkr;
    }
    for ty_i in 0..3 {
        let r0 = (ty_i * STRIP_ROWS) / 3;
        let r1 = (r0 + 1).max(((ty_i + 1) * STRIP_ROWS) / 3);
        let sv = StripView {
            left: &l2,
            right: &r2,
            vl: &vl2,
            vr: &vr2,
            stride: m2,
            r0,
            r1,
            x0: 0,
            width: m2,
        };
        let ct = row_zncc_curve(&sv, 10, var_n * 0.5, None);
        let at = analyze_corr_curve(&ct, 2.0, k_pd, ds, None);
        sub_arr[9 + ty_i * 3] = (at.mu_um / ds).clamp(-10.0, 10.0);
        sub_arr[9 + ty_i * 3 + 1] = at.pk_val;
        sub_arr[9 + ty_i * 3 + 2] = at.pkr;
    }

    let crb_px = if net_gx2 > 1e-9 {
        (2.0 * var_n / net_gx2).sqrt().min(40.0)
    } else {
        40.0
    };
    let scale_sig = |an: &CorrAnalysis, bw: f32| -> f32 {
        let mis = (1.0 - an.pk_val).clamp(0.0, 1.5);
        let base_px = crb_px.hypot(0.14 * bw + 0.06 * an.disp_px.abs() + 0.5 * bw * mis);
        let sig = base_px * k_pd;
        let amb = if an.pkr < 0.25 {
            1.0 + 3.0 * (0.25 - an.pkr)
        } else {
            1.0
        };
        let sig = if an.at_edge {
            (sig * 2.5).max(250.0)
        } else {
            sig * amb
        };
        sig.clamp(4.0, 1500.0)
    };
    let sigs = [
        scale_sig(&a1, 1.0),
        scale_sig(&a2, 2.0),
        scale_sig(&a4, 4.0),
        scale_sig(&a8, 8.0),
    ];
    let ans = [&a1, &a2, &a4, &a8];
    let wts = [1.15f32, 1.05, 0.95, 0.85];
    let mut bi = 0usize;
    let mut best_sc = f32::NEG_INFINITY;
    for i in 0..4 {
        let s = if !ans[i].at_edge {
            ans[i].pk_val.max(0.0) * (0.3 + ans[i].pkr) * wts[i]
        } else {
            -0.1
        };
        if s > best_sc {
            best_sc = s;
            bi = i;
        }
    }
    let ok1 = a1.pk_val >= 0.25 && !a1.at_edge && a1.pkr >= 0.15;
    let (anc_mu, anc_sig, anc_scale) = if ok1 {
        (a1.mu_um, sigs[0], 0.0f32)
    } else if best_sc > 0.08 {
        (ans[bi].mu_um, sigs[bi], (bi as f32) / 3.0)
    } else {
        (0.0, 500.0, -1.0)
    };

    let (mut g_sum, mut lc_sum, mut rc_sum) = (0.0f32, 0.0f32, 0.0f32);
    let (mut l_cnt, mut r_cnt, mut l_sum, mut r_sum) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for i in 0..STRIP_ROWS * STRIP_W {
        g_sum += geom_f[i];
        lc_sum += lc_bits[i] * geom_f[i];
        rc_sum += rc_bits[i] * geom_f[i];
        l_cnt += vl[i];
        r_cnt += vr[i];
        l_sum += ls[i] * vl[i];
        r_sum += rs[i] * vr[i];
    }
    let g_cnt = g_sum.max(1.0);
    let l_cnt = l_cnt.max(1.0);
    let r_cnt = r_cnt.max(1.0);
    let l_mean = l_sum / l_cnt;
    let r_mean = r_sum / r_cnt;
    let (mut l_vsum, mut r_vsum) = (0.0f32, 0.0f32);
    for i in 0..STRIP_ROWS * STRIP_W {
        let dl = ls[i] - l_mean;
        let dr = rs[i] - r_mean;
        l_vsum += dl * dl * vl[i];
        r_vsum += dr * dr * vr[i];
    }
    let l_var = l_vsum / l_cnt;
    let r_var = r_vsum / r_cnt;
    let stats = [
        lc_sum / g_cnt,
        rc_sum / g_cnt,
        (l_mean - r_mean) / (l_mean.abs() + r_mean.abs() + 1e-3),
        (l_var / var_n - 1.0).max(0.0).ln_1p() / 5.0,
        (r_var / var_n - 1.0).max(0.0).ln_1p() / 5.0,
        l_var.max(0.0).sqrt().ln_1p() / 10.0,
        r_var.max(0.0).sqrt().ln_1p() / 10.0,
        var_n.sqrt().ln_1p() / 10.0,
        (crb_px * k_pd).ln_1p() / 6.0,
        k_pd / 30.0,
        (anc_mu / ds).clamp(-12.0, 12.0),
        anc_sig.ln_1p() / 6.0,
        anc_scale,
        ((a1.mu_um - a2.mu_um) / ds).clamp(-8.0, 8.0),
        ((a2.mu_um - a4.mu_um) / ds).clamp(-8.0, 8.0),
        ((a4.mu_um - a8.mu_um) / ds).clamp(-8.0, 8.0),
    ];

    // Spatial NWC [116, 20] = [ln(9), rn(9), cl_col(1), cr_col(1)], f16-rounded.
    let mut img = vec![0.0f32; STRIP_W * (2 * STRIP_ROWS + 2)];
    let c_stride = 2 * STRIP_ROWS + 2;
    for r in 0..STRIP_ROWS {
        let rb = r * STRIP_W;
        let (mut sl, mut sr, mut cl, mut cr) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for x in 0..STRIP_W {
            sl += ls[rb + x] * vl[rb + x];
            sr += rs[rb + x] * vr[rb + x];
            cl += vl[rb + x];
            cr += vr[rb + x];
        }
        let lm = sl / cl.max(1.0);
        let rm = sr / cr.max(1.0);
        let mut sv = 0.0f32;
        for x in 0..STRIP_W {
            let lcr = (ls[rb + x] - lm) * vl[rb + x];
            let rcr = (rs[rb + x] - rm) * vr[rb + x];
            sv += lcr * lcr + rcr * rcr;
        }
        let s_std = (sv / (cl + cr).max(1.0) + var_n + 1e-6).sqrt();
        for x in 0..STRIP_W {
            let lcr = (ls[rb + x] - lm) * vl[rb + x];
            let rcr = (rs[rb + x] - rm) * vr[rb + x];
            img[x * c_stride + r] = round_f32_to_f16((lcr / s_std).clamp(-6.0, 6.0));
            img[x * c_stride + STRIP_ROWS + r] = round_f32_to_f16((rcr / s_std).clamp(-6.0, 6.0));
        }
    }
    for x in 0..STRIP_W {
        let (mut clc, mut crc) = (0.0f32, 0.0f32);
        for r in 0..STRIP_ROWS {
            let idx = r * STRIP_W + x;
            clc += lc_bits[idx] * geom_f[idx];
            crc += rc_bits[idx] * geom_f[idx];
        }
        img[x * c_stride + 2 * STRIP_ROWS] = round_f32_to_f16(clc / (STRIP_ROWS as f32));
        img[x * c_stride + 2 * STRIP_ROWS + 1] = round_f32_to_f16(crc / (STRIP_ROWS as f32));
    }

    // ZAF 49-tap profile.
    let mut taps_m = [0.0f32; PHASE_CORR_TAPS];
    let mut zbits = [false; PHASE_CORR_TAPS];
    let mut valid_n = 0u32;
    for i in 0..PHASE_CORR_TAPS {
        let b = ((cur.zaf_valid_mask >> i) & 1) != 0;
        zbits[i] = b;
        if b {
            taps_m[i] = nan0(cur.taps49[i]);
            valid_n += 1;
        }
    }
    let lag_um = if sc_raw[21] > 0.0 { sc_raw[21] } else { k_pd };
    let at_zaf = analyze_corr_curve(&taps_m, 1.0, lag_um, ds, Some(&zbits));
    let valid_frac = (valid_n as f32) / (PHASE_CORR_TAPS as f32);

    // 9-zone PDAF summary.
    let mut z_s = [0.0f32; 72];
    let mut bz = 0usize;
    let mut bz_conf = f32::NEG_INFINITY;
    let mut zw_sum = 0.0f32;
    let mut zw_num = 0.0f32;
    let mut z_near_raw = -1e9f32;
    let mut z_clean = [0.0f32; 9 * ZONE_DIM];
    for (i, &v) in cur.zones.iter().enumerate() {
        z_clean[i] = nan0(v);
    }
    for zi in 0..9 {
        let z = &z_clean[zi * ZONE_DIM..(zi + 1) * ZONE_DIM];
        let in_pd = z[0] > 0.5;
        let zc = if in_pd { z[2] } else { -1.0 };
        if zc > bz_conf {
            bz_conf = zc;
            bz = zi;
        }
        if in_pd && z[2] > 0.1 {
            let s = z[5].max(5.0);
            let w = z[2] / (s * s);
            zw_sum += w;
            zw_num += w * z[1];
        }
        if in_pd && z[2] > 0.2 && z[1] > z_near_raw {
            z_near_raw = z[1];
        }
        let o = zi * 8;
        z_s[o] = z[0];
        z_s[o + 1] = (z[1] / ds).clamp(-12.0, 12.0);
        z_s[o + 2] = z[2].clamp(-1.0, 2.0);
        z_s[o + 3] = z[3].max(0.0).ln_1p() / 5.0;
        z_s[o + 4] = z[5].max(0.0).ln_1p() / 6.0;
        z_s[o + 5] = z[6].clamp(0.0, 5.0) / 5.0;
        z_s[o + 6] = z[8].clamp(0.0, 1.0);
        z_s[o + 7] = z[9].clamp(0.0, 1.0);
    }
    let (cls_mu, cls_sig) = if bz_conf > 0.0 {
        (
            z_clean[bz * ZONE_DIM + 1],
            z_clean[bz * ZONE_DIM + 5].max(1.0),
        )
    } else {
        (0.0, 500.0)
    };
    let z_wmu = if zw_sum > 0.0 {
        zw_num / zw_sum.max(1e-12)
    } else {
        0.0
    };
    let z_near = if z_near_raw > -1e8 {
        z_near_raw
    } else {
        cls_mu
    };

    let mut cd_raw = [0.0f32; CDAF_DIM];
    for (i, &v) in cur.cdaf.iter().enumerate() {
        cd_raw[i] = nan0(v);
    }
    let cdp = cdaf_physics_cols(&cd_raw);
    let nom_opt_um =
        nominal_opt_rel_um_1(sc_raw[8], sc_raw[9], geom.um_per_step, geom.backlash_steps);
    let um_step_f = geom.um_per_step as f32;

    let encode_prev = |p: Option<&SplitPupilPrev>| -> [f32; 10] {
        let (has_p, ps) = match p {
            Some(pr) => {
                let mut a = [0.0f32; PREV_SCALAR_DIM];
                for (i, &v) in pr.scalar.iter().enumerate() {
                    a[i] = nan0(v);
                }
                (1.0f32, a)
            }
            None => (0.0f32, [0.0f32; PREV_SCALAR_DIM]),
        };
        let dp_cmd = ps[0];
        let prev_cmd = sc_raw[8] - dp_cmd;
        let prev_opt = nominal_opt_rel_um_1(prev_cmd, ps[1], geom.um_per_step, geom.backlash_steps);
        let d_opt_um = nom_opt_um - prev_opt;
        let prop_um = if has_p > 0.5 { ps[2] - d_opt_um } else { 0.0 };
        let p_net_hi = (ps[4] - ps[6].max(0.0)).max(1e-9);
        let p_net_lo = (ps[5] - ps[6].max(0.0)).max(1e-9);
        let dl_hi = if has_p > 0.5 {
            ((cdp.log_hi - p_net_hi.ln()) / 4.0).clamp(-4.0, 4.0)
        } else {
            0.0
        };
        let dl_lo = if has_p > 0.5 {
            ((cdp.log_lo - p_net_lo.ln()) / 4.0).clamp(-4.0, 4.0)
        } else {
            0.0
        };
        [
            has_p,
            (dp_cmd * um_step_f / ds).clamp(-10.0, 10.0),
            (d_opt_um / ds).clamp(-10.0, 10.0),
            ps[1],
            (prop_um / ds).clamp(-12.0, 12.0),
            ps[3].clamp(0.0, 1.0),
            dl_hi,
            dl_lo,
            ps[7].max(0.0).ln_1p() / 5.0,
            ps[9] / 8.0,
        ]
    };
    let pf1 = encode_prev(prev1);
    let pf2 = encode_prev(prev2);
    let mut pt1 = [0.0f32; PHASE_CORR_TAPS];
    if let Some(p1) = prev1 {
        for (i, &v) in p1.taps49.iter().enumerate() {
            pt1[i] = nan0(v);
        }
    }

    let fl_mm = sc_raw[7].max(1.0);
    let af_f = sc_raw[5].max(0.5);
    let focus_diop = (nom_opt_um / (fl_mm * fl_mm)).clamp(-2.0, 20.0);
    let opt_cues = [
        (nom_opt_um / ds).clamp(-15.0, 15.0),
        ((nom_opt_um + anc_mu) / ds).clamp(-15.0, 15.0),
        (cls_mu / ds).clamp(-12.0, 12.0),
        cls_sig.ln_1p() / 6.0,
        (z_wmu / ds).clamp(-12.0, 12.0),
        (z_near / ds).clamp(-12.0, 12.0),
        (1.0 / af_f).clamp(0.0, 2.0),
        focus_diop.max(0.0).ln_1p() / 3.0,
    ];

    let mut x = Vec::with_capacity(AFDS_SPLIT_PUPIL_IN_DIM);
    x.extend_from_slice(&c1);
    x.extend_from_slice(&c2);
    x.extend_from_slice(&c4);
    x.extend_from_slice(&c8);
    x.extend_from_slice(&a1.cues);
    x.extend_from_slice(&a2.cues);
    x.extend_from_slice(&a4.cues);
    x.extend_from_slice(&a8.cues);
    x.extend_from_slice(&sub_arr);
    x.extend_from_slice(&stats);
    x.extend_from_slice(&taps_m);
    x.push(valid_frac);
    x.extend_from_slice(&at_zaf.cues);
    x.extend_from_slice(&pt1);
    x.extend_from_slice(&pf1);
    x.extend_from_slice(&pf2);
    x.extend_from_slice(&z_s);
    x.extend_from_slice(&sc);
    x.extend_from_slice(&cdp.cols);
    x.extend_from_slice(&opt_cues);
    for &m in sm {
        x.push(f32::from(m).ln_1p() / 10.0);
    }
    for v in &mut x {
        *v = nan0(*v);
    }
    debug_assert_eq!(x.len(), AFDS_SPLIT_PUPIL_IN_DIM);

    Ok(ExtractedPhysicsF32 {
        x,
        img,
        cond: [sc_raw[10], sc_raw[11], sc[0], sc[5], sc[7], k_pd / 30.0],
        anchor_mu_um: anc_mu,
        anchor_sig_um: anc_sig,
        nom_opt_um,
    })
}

struct LorentzPair {
    z0: f64,
    z1: f64,
    f0: f64,
    f1: f64,
    sd0: f64,
    sd1: f64,
    w: f64,
}

fn lorentz_pair_solve(p: LorentzPair, ds: f64) -> [f32; 8] {
    let dz = p.z1 - p.z0;
    let mid = 0.5 * (p.z0 + p.z1);
    let fp0 = p.f0.max((0.5 * p.sd0).max(1e-9));
    let fp1 = p.f1.max((0.5 * p.sd1).max(1e-9));
    let log_r = (fp1 / fp0).ln().clamp(-6.0, 6.0);
    let r = log_r.exp();
    let valid_dz = dz.abs() >= 2.0;
    let valid = valid_dz && p.f0 > 1.5 * p.sd0 && p.f1 > 1.5 * p.sd1;
    let dz_safe = if valid_dz { dz } else { 1.0 };
    let slope = if valid_dz { log_r / dz_safe } else { 0.0 };
    let a = 1.0 - r;
    let hb = p.z0 - r * p.z1;
    let disc = r * dz * dz - a * a * p.w * p.w;
    let disc_norm = (disc / (dz * dz + p.w * p.w).max(1.0)).clamp(-4.0, 4.0);
    let near_eq = a.abs() < 1e-3;
    let a_safe = if near_eq { 1.0 } else { a };
    let sq = disc.max(0.0).sqrt();
    let r_p = if near_eq { mid } else { (hb + sq) / a_safe };
    let r_m = if near_eq { mid } else { (hb - sq) / a_safe };
    let (z_near, z_far, z_gauss) = if valid {
        let (zn, zf) = if (r_p - mid).abs() <= (r_m - mid).abs() {
            (r_p, r_m)
        } else {
            (r_m, r_p)
        };
        (zn, zf, mid + p.w * p.w * slope)
    } else {
        (0.0, 0.0, 0.0)
    };
    let sig_lr = ((p.sd0 / fp0).powi(2) + (p.sd1 / fp1).powi(2)).sqrt();
    let sig_z = if valid {
        ((p.w * p.w / dz_safe.abs()) * sig_lr).clamp(4.0, 2000.0)
    } else {
        1000.0
    };
    [
        (log_r / 3.0) as f32,
        (slope * 100.0).clamp(-8.0, 8.0) as f32,
        (z_near / ds).clamp(-10.0, 10.0) as f32,
        (z_far / ds).clamp(-10.0, 10.0) as f32,
        (z_gauss / ds).clamp(-10.0, 10.0) as f32,
        disc_norm as f32,
        if valid && disc >= 0.0 { 1.0 } else { 0.0 },
        (sig_z.ln_1p() / 6.0) as f32,
    ]
}

fn lorentz_triple_solve(z: [f64; 3], f: [f64; 3], sd: [f64; 3], ds: f64) -> [f32; 8] {
    let fp = [
        f[0].max((0.5 * sd[0]).max(1e-9)),
        f[1].max((0.5 * sd[1]).max(1e-9)),
        f[2].max((0.5 * sd[2]).max(1e-9)),
    ];
    let (d01, d12, d02) = (z[1] - z[0], z[2] - z[1], z[2] - z[0]);
    let ok_z = d01.abs() >= 2.0 && d12.abs() >= 2.0 && d02.abs() >= 2.0;
    let ok_s = f[0] > 1.5 * sd[0] && f[1] > 1.5 * sd[1] && f[2] > 1.5 * sd[2];
    let ok = ok_z && ok_s;
    let (s01, s12, s02) = if ok_z {
        (d01, d12, d02)
    } else {
        (1.0, 1.0, 1.0)
    };

    let fmax = fp[0].max(fp[1]).max(fp[2]).max(1e-9);
    let u = [fmax / fp[0], fmax / fp[1], fmax / fp[2]];
    let m01 = (u[1] - u[0]) / s01;
    let m12 = (u[2] - u[1]) / s12;
    let a_inv = (m12 - m01) / s02;
    let b_inv = m01 - a_inv * (z[0] + z[1]);
    let c_inv = u[0] - a_inv * z[0] * z[0] - b_inv * z[0];
    let ok_inv = ok && a_inv > 1e-7;
    let ai_s = if ok_inv { a_inv } else { 1.0 };
    let v_inv = if ok_inv { -0.5 * b_inv / ai_s } else { 0.0 };
    let u_min = c_inv - 0.25 * b_inv * b_inv / ai_s;
    let w_hat = if ok_inv && u_min > 0.0 {
        (u_min / ai_s).sqrt()
    } else {
        0.0
    };

    let lf = [
        (fp[0] / fmax).ln(),
        (fp[1] / fmax).ln(),
        (fp[2] / fmax).ln(),
    ];
    let lm01 = (lf[1] - lf[0]) / s01;
    let lm12 = (lf[2] - lf[1]) / s12;
    let a_log = (lm12 - lm01) / s02;
    let b_log = lm01 - a_log * (z[0] + z[1]);
    let ok_log = ok && a_log < -1e-7;
    let v_log = if ok_log { -0.5 * b_log / a_log } else { 0.0 };

    let mut ord = [0usize, 1, 2];
    ord.sort_by(|&a, &b| z[a].total_cmp(&z[b]));
    let bracket = ok_z && f[ord[1]] > f[ord[0]] && f[ord[1]] > f[ord[2]];
    [
        (v_inv / ds).clamp(-10.0, 10.0) as f32,
        (a_inv * 1e4).asinh().clamp(-8.0, 8.0) as f32,
        (w_hat.clamp(0.0, 2000.0).ln_1p() / 6.0) as f32,
        if ok_inv { 1.0 } else { 0.0 },
        (v_log / ds).clamp(-10.0, 10.0) as f32,
        (-a_log * 1e4).asinh().clamp(-8.0, 8.0) as f32,
        if ok_log { 1.0 } else { 0.0 },
        if bracket { 1.0 } else { 0.0 },
    ]
}

fn dfd_band_ll(z: &[f64], fv: &[f64], sd: &[f64], wv: &[f64]) -> [f64; 33] {
    let t_len = z.len();
    let sc = sd.iter().copied().fold(1e-12_f64, f64::max);
    let mut fn_v = [0.0f64; 3];
    let mut iv = [0.0f64; 3];
    for t in 0..t_len {
        fn_v[t] = fv[t] / sc;
        iv[t] = 1.0 / (sd[t] / sc).powi(2).max(1e-6);
    }
    let nu = 12.0;
    let mut out = [0.0f64; 33];
    for (gi, &g) in DFD_LORENTZ_GRID_UM.iter().enumerate() {
        let mut k = [0.0f64; 3];
        let mut num = 0.0;
        let mut den = 0.0;
        for t in 0..t_len {
            let u = (z[t] - g) / wv[t];
            let kt = 1.0 / (1.0 + u * u);
            k[t] = kt;
            num += iv[t] * fn_v[t] * kt;
            den += iv[t] * kt * kt;
        }
        let a_hat = (num / den.max(1e-18)).max(0.0);
        let mut chi2 = 0.0;
        for t in 0..t_len {
            let r = fn_v[t] - a_hat * k[t];
            chi2 += iv[t] * r * r;
        }
        out[gi] = -0.5 * (nu + 1.0) * (chi2 / nu).ln_1p();
    }
    out
}

/// Extracts strictly phase-free `H2_defocus` features (`T=2` -> `328`,
/// `T=3` -> `510`, plus `[32, 48, T]` NHWC `u8` spatial tensor).
pub fn extract_defocus_physics(
    frames: &[DefocusFrameCausal],
    geom: &CameraFeatureGeom,
    defocus_scale_um: f64,
) -> Result<ExtractedPhysicsU8, AfqwFeatureError> {
    if !defocus_scale_um.is_finite() || defocus_scale_um <= 0.0 {
        return Err(AfqwFeatureError::InvalidDefocusScale(defocus_scale_um));
    }
    let t_len = frames.len();
    if t_len != 2 && t_len != 3 {
        return Err(AfqwFeatureError::InvalidDefocusLen(t_len));
    }
    let ds = defocus_scale_um;
    let dsf = ds as f32;
    let last = t_len - 1;

    let mut cd_seq = [[0.0f32; CDAF_DIM]; 3];
    let mut sc_zero = [[0.0f32; SCALAR_DIM]; 3];
    let mut sc_np_scaled = [[0.0f32; NON_PHASE_SCALAR_DIM]; 3];
    let mut cdps = Vec::with_capacity(t_len);
    let mut cmd_seq = [0.0f32; 3];
    let mut dir_seq = [0.0f32; 3];

    for (t, fr) in frames.iter().enumerate() {
        for (i, &v) in fr.cdaf.iter().enumerate() {
            cd_seq[t][i] = nan0(v);
        }
        for (ni, &col) in AFDS_NON_PHASE_SCALAR_COLS.iter().enumerate() {
            sc_zero[t][col] = nan0(fr.scalar_non_phase[ni]);
        }
        let s26 = scale_scalar26(&sc_zero[t]);
        for (ni, &col) in AFDS_NON_PHASE_SCALAR_COLS.iter().enumerate() {
            sc_np_scaled[t][ni] = s26[col];
        }
        cdps.push(cdaf_physics_cols(&cd_seq[t]));
        cmd_seq[t] = sc_zero[t][8];
        dir_seq[t] = sc_zero[t][9];
    }

    let mut opt_seq = [0.0f32; 3];
    nominal_opt_rel_um_seq(
        &cmd_seq[..t_len],
        &dir_seq[..t_len],
        geom.um_per_step,
        geom.backlash_steps,
        &mut opt_seq[..t_len],
    );
    let nom_opt_um = opt_seq[last];
    let mut z_rel_f = [0.0f32; 3];
    let mut z_rel = [0.0f64; 3];
    let mut fh = [0.0f64; 3];
    let mut fl = [0.0f64; 3];
    let mut sh = [0.0f64; 3];
    let mut sl = [0.0f64; 3];
    let mut wh_f = [0.0f32; 3];
    let mut wl_f = [0.0f32; 3];
    let mut wh = [0.0f64; 3];
    let mut wl = [0.0f64; 3];
    let pitch_ratio = (geom.pixel_pitch_um / 3.76) as f32;
    for t in 0..t_len {
        z_rel_f[t] = opt_seq[t] - nom_opt_um;
        z_rel[t] = f64::from(z_rel_f[t]);
        fh[t] = f64::from(cdps[t].net_hi);
        fl[t] = f64::from(cdps[t].net_lo);
        sh[t] = f64::from(cdps[t].sd_hi)
            .hypot(0.02 * fh[t].abs())
            .max(1e-12);
        sl[t] = f64::from(cdps[t].sd_lo)
            .hypot(0.02 * fl[t].abs())
            .max(1e-12);
        let af_f = sc_zero[t][5].max(0.5);
        let ap_scale = (af_f / 2.8).clamp(0.25, 8.0) * pitch_ratio;
        let blur_um = sc_zero[t][19].max(0.0);
        wh_f[t] = (50.0 * ap_scale).hypot(0.45 * blur_um).max(12.0);
        wl_f[t] = (2.7 * wh_f[t]).max(40.0);
        wh[t] = f64::from(wh_f[t]).max(8.0);
        wl[t] = f64::from(wl_f[t]).max(20.0);
    }

    let mut dfd_feat = Vec::with_capacity(if t_len == 3 { 103 } else { 55 });
    let push_pair = |out: &mut Vec<f32>, i: usize, j: usize| {
        out.extend_from_slice(&lorentz_pair_solve(
            LorentzPair {
                z0: z_rel[i],
                z1: z_rel[j],
                f0: fh[i],
                f1: fh[j],
                sd0: sh[i],
                sd1: sh[j],
                w: 0.5 * (wh[i] + wh[j]),
            },
            ds,
        ));
        out.extend_from_slice(&lorentz_pair_solve(
            LorentzPair {
                z0: z_rel[i],
                z1: z_rel[j],
                f0: fl[i],
                f1: fl[j],
                sd0: sl[i],
                sd1: sl[j],
                w: 0.5 * (wl[i] + wl[j]),
            },
            ds,
        ));
    };
    push_pair(&mut dfd_feat, last - 1, last);
    if t_len == 3 {
        push_pair(&mut dfd_feat, 0, 1);
        push_pair(&mut dfd_feat, 0, 2);
        dfd_feat.extend_from_slice(&lorentz_triple_solve(z_rel, fh, sh, ds));
        dfd_feat.extend_from_slice(&lorentz_triple_solve(z_rel, fl, sl, ds));
    }

    let ll_h = dfd_band_ll(&z_rel[..t_len], &fh[..t_len], &sh[..t_len], &wh[..t_len]);
    let ll_l = dfd_band_ll(&z_rel[..t_len], &fl[..t_len], &sl[..t_len], &wl[..t_len]);
    let mut ll = [0.0f64; 33];
    let mut ll_max = f64::NEG_INFINITY;
    for i in 0..33 {
        ll[i] = ll_h[i] + ll_l[i];
        if ll[i] > ll_max {
            ll_max = ll[i];
        }
    }
    let mut ll_rel = [0.0f64; 33];
    let mut ll_rel_min = f64::INFINITY;
    let mut lp = [0.0f64; 33];
    let mut lp_max = f64::NEG_INFINITY;
    for i in 0..33 {
        ll_rel[i] = ll[i] - ll_max;
        if ll_rel[i] < ll_rel_min {
            ll_rel_min = ll_rel[i];
        }
        let g = DFD_LORENTZ_GRID_UM[i] / 900.0;
        lp[i] = ll_rel[i] - 0.5 * g * g;
        if lp[i] > lp_max {
            lp_max = lp[i];
        }
    }
    let mut post = [0.0f64; 33];
    let mut p_sum = 0.0;
    let mut pk_i = 0usize;
    let mut best_lp = f64::NEG_INFINITY;
    for i in 0..33 {
        let lpi = lp[i] - lp_max;
        if lpi > best_lp {
            best_lp = lpi;
            pk_i = i;
        }
        post[i] = lpi.clamp(-60.0, 0.0).exp();
        p_sum += post[i];
    }
    let inv_p = 1.0 / p_sum.max(1e-12);
    let mut post_mu = 0.0;
    for i in 0..33 {
        post[i] *= inv_p;
        post_mu += post[i] * DFD_LORENTZ_GRID_UM[i];
    }
    let mut post_var = 0.0;
    for i in 0..33 {
        let d = DFD_LORENTZ_GRID_UM[i] - post_mu;
        post_var += post[i] * d * d;
    }
    let post_std = (post_var.max(0.0) + 144.0).sqrt();
    let map_mu = DFD_LORENTZ_GRID_UM[pk_i];
    let z_min = z_rel[..t_len].iter().copied().fold(f64::INFINITY, f64::min);
    let z_max = z_rel[..t_len]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let span_z = z_max - z_min;
    let mut max_snr = f64::NEG_INFINITY;
    for t in 0..t_len {
        max_snr = max_snr.max(fh[t] / sh[t]).max(fl[t] / sl[t]);
    }
    let info_ok = span_z >= 4.0 && max_snr > 2.0;
    let anc_mu = if info_ok { post_mu as f32 } else { 0.0 };
    let anc_sig = (if info_ok { post_std } else { 500.0 }).clamp(8.0, 1500.0) as f32;
    let ll_span = (-ll_rel_min / 20.0).clamp(0.0, 5.0);
    for &v in &ll_rel {
        dfd_feat.push((v / 10.0).clamp(-4.0, 0.0) as f32);
    }
    dfd_feat.extend_from_slice(&[
        (f64::from(anc_mu) / ds).clamp(-10.0, 10.0) as f32,
        (map_mu / ds).clamp(-10.0, 10.0) as f32,
        (f64::from(anc_sig).ln_1p() / 6.0) as f32,
        ll_span as f32,
        if info_ok { 1.0 } else { 0.0 },
        (span_z / ds).clamp(0.0, 10.0) as f32,
    ]);

    // 3x3 tile noise-subtracted log-contrast & 2-frame Gaussian DfD.
    let mut t_nh = [[0.0f32; 9]; 3];
    let mut t_lhi = [[0.0f32; 9]; 3];
    let mut t_llo = [[0.0f32; 9]; 3];
    let mut t_sd_hi = [0.0f32; 3];
    for t in 0..t_len {
        let sdh = (cd_seq[t][9] * 3.0).max(1e-9);
        let sdl = (cd_seq[t][10] * 3.0).max(1e-9);
        t_sd_hi[t] = sdh;
        for i in 0..9 {
            let nf = cd_seq[t][32 + i].max(0.0);
            let nh = cd_seq[t][14 + i] - nf;
            let nl = cd_seq[t][23 + i] - nf;
            t_nh[t][i] = nh;
            t_lhi[t][i] = nh.max((0.5 * sdh).max(1e-9)).ln();
            t_llo[t][i] = nl.max((0.5 * sdl).max(1e-9)).ln();
        }
    }
    let dz_last = z_rel_f[last] - z_rel_f[last - 1];
    let ok_dz = dz_last.abs() >= 2.0;
    let dz_s = if ok_dz { dz_last } else { 1.0 };

    // 3-scale edge-padded spatial gradient & Laplacian on 32x48 ROI luma.
    let mut tg = Vec::with_capacity(t_len);
    let mut tl1 = Vec::with_capacity(t_len);
    let mut tl2 = Vec::with_capacity(t_len);
    let mut tl4 = Vec::with_capacity(t_len);
    let mut tm = Vec::new();
    let mut luma_f = vec![0.0f32; ROI_LUMA_H * ROI_LUMA_W];
    for (t, fr) in frames.iter().enumerate() {
        for (i, &b) in fr.roi_luma.iter().enumerate() {
            luma_f[i] = f32::from(b) / 255.0;
        }
        let gl1 = edge_grad_lap_sq(&luma_f, ROI_LUMA_H, ROI_LUMA_W, true);
        let luma2 = downsample_2x2(&luma_f, ROI_LUMA_H, ROI_LUMA_W);
        let gl2 = edge_grad_lap_sq(&luma2, ROI_LUMA_H / 2, ROI_LUMA_W / 2, false);
        let luma4 = downsample_2x2(&luma2, ROI_LUMA_H / 2, ROI_LUMA_W / 2);
        let gl4 = edge_grad_lap_sq(&luma4, ROI_LUMA_H / 4, ROI_LUMA_W / 4, false);
        let log_tiles = |v: Vec<f32>| v.into_iter().map(|m| (m + 1e-6).ln()).collect::<Vec<_>>();
        tg.push(log_tiles(tile_means(&gl1.g2, ROI_LUMA_W, 4, 6, 8, 8)));
        tl1.push(log_tiles(tile_means(&gl1.lap2, ROI_LUMA_W, 4, 6, 8, 8)));
        tl2.push(log_tiles(tile_means(&gl2.lap2, ROI_LUMA_W / 2, 4, 6, 4, 4)));
        tl4.push(log_tiles(tile_means(&gl4.lap2, ROI_LUMA_W / 4, 2, 3, 4, 4)));
        if t == last {
            tm = tile_means(&luma_f, ROI_LUMA_W, 4, 6, 8, 8);
        }
    }

    let expected = if t_len == 2 {
        AFDS_DEFOCUS2_IN_DIM
    } else {
        AFDS_DEFOCUS3_IN_DIM
    };
    let mut x = Vec::with_capacity(expected);
    x.extend_from_slice(&dfd_feat);
    for c in &cdps {
        x.extend_from_slice(&c.cols);
    }
    for (&cur, &prev) in t_lhi[last].iter().zip(&t_lhi[last - 1]) {
        x.push((cur - prev).clamp(-6.0, 6.0) / 3.0);
    }
    for (&cur, &prev) in t_llo[last].iter().zip(&t_llo[last - 1]) {
        x.push((cur - prev).clamp(-6.0, 6.0) / 3.0);
    }
    for i in 0..9 {
        x.push(((t_lhi[last][i] - t_llo[last][i]) / 4.0).clamp(-4.0, 4.0));
    }
    for i in 0..9 {
        let dlh = (t_lhi[last][i] - t_lhi[last - 1][i]).clamp(-6.0, 6.0);
        let zg = if ok_dz
            && t_nh[last][i] > 1.5 * t_sd_hi[last]
            && t_nh[last - 1][i] > 1.5 * t_sd_hi[last - 1]
        {
            -0.5 * dz_last + wh_f[last] * wh_f[last] * (dlh / dz_s)
        } else {
            0.0
        };
        x.push((zg / dsf).clamp(-10.0, 10.0));
    }
    for i in 0..9 {
        x.push(cd_seq[last][41 + i].clamp(0.0, 1.0));
    }
    for s in sc_np_scaled.iter().take(t_len) {
        x.extend_from_slice(s);
    }
    let um_step_f = geom.um_per_step as f32;
    for t in 1..t_len {
        let dp_c = (cmd_seq[t] - cmd_seq[t - 1]) * um_step_f;
        let dp_o = opt_seq[t] - opt_seq[t - 1];
        let sgn = if dp_o > 0.0 {
            1.0
        } else if dp_o < 0.0 {
            -1.0
        } else {
            0.0
        };
        let rev = if dir_seq[t] * dir_seq[t - 1] < 0.0 {
            1.0
        } else {
            0.0
        };
        x.extend_from_slice(&[
            (dp_c / dsf).clamp(-10.0, 10.0),
            (dp_o / dsf).clamp(-10.0, 10.0),
            sgn,
            rev,
        ]);
    }
    let fl_mm = sc_zero[last][7].max(1.0);
    let af_f_last = sc_zero[last][5].max(0.5);
    let focus_diop = (nom_opt_um / (fl_mm * fl_mm)).clamp(-2.0, 20.0);
    x.extend_from_slice(&[
        (nom_opt_um / dsf).clamp(-15.0, 15.0),
        ((nom_opt_um + anc_mu) / dsf).clamp(-15.0, 15.0),
        wh_f[last] / 100.0,
        wl_f[last] / 200.0,
        (1.0 / af_f_last).clamp(0.0, 2.0),
        focus_diop.max(0.0).ln_1p() / 3.0,
    ]);
    x.extend_from_slice(&tm);
    for &v in &tg[last] {
        x.push(v / 6.0);
    }
    for i in 0..24 {
        x.push((tl1[last][i] - tl2[last][i]) / 4.0);
    }
    if t_len == 3 {
        for (&cur, &prev) in t_lhi[1].iter().zip(&t_lhi[0]) {
            x.push((cur - prev).clamp(-6.0, 6.0) / 3.0);
        }
        for (&cur, &prev) in t_llo[1].iter().zip(&t_llo[0]) {
            x.push((cur - prev).clamp(-6.0, 6.0) / 3.0);
        }
    }
    for t in 1..t_len {
        for (&cur, &prev) in tg[t].iter().zip(&tg[t - 1]) {
            x.push((cur - prev) / 3.0);
        }
        for (&cur, &prev) in tl1[t].iter().zip(&tl1[t - 1]) {
            x.push((cur - prev) / 3.0);
        }
        for (&cur, &prev) in tl2[t].iter().zip(&tl2[t - 1]) {
            x.push((cur - prev) / 3.0);
        }
        for (&cur, &prev) in tl4[t].iter().zip(&tl4[t - 1]) {
            x.push((cur - prev) / 3.0);
        }
    }
    for v in &mut x {
        *v = nan0(*v);
    }
    debug_assert_eq!(x.len(), expected);

    let mut img = vec![0u8; ROI_LUMA_H * ROI_LUMA_W * t_len];
    for p in 0..ROI_LUMA_H * ROI_LUMA_W {
        for (t, fr) in frames.iter().enumerate() {
            img[p * t_len + t] = fr.roi_luma[p];
        }
    }

    Ok(ExtractedPhysicsU8 {
        x,
        img,
        cond: [
            sc_zero[last][10],
            sc_zero[last][11],
            sc_zero[last][0] / 10.0,
            af_f_last / 8.0,
            ((opt_seq[last] - opt_seq[last - 1]) / dsf).clamp(-5.0, 5.0),
            wh_f[last] / 100.0,
        ],
        anchor_mu_um: anc_mu,
        anchor_sig_um: anc_sig,
        nom_opt_um,
    })
}

/// Extracts strictly phase-free `H3_scene` features (`362` scalar features +
/// `[48, 64, 4]` NHWC `u8` spatial tensor).
pub fn extract_scene_physics(
    input: &SceneCausalInput<'_>,
    geom: &CameraFeatureGeom,
    defocus_scale_um: f64,
) -> Result<ExtractedPhysicsU8, AfqwFeatureError> {
    if !defocus_scale_um.is_finite() || defocus_scale_um <= 0.0 {
        return Err(AfqwFeatureError::InvalidDefocusScale(defocus_scale_um));
    }
    let plane = YCC_LO_H * YCC_LO_W;
    if input.ycc_128x96.len() != 3 * plane {
        return Err(AfqwFeatureError::InvalidYccLen {
            expected: 3 * plane,
            actual: input.ycc_128x96.len(),
        });
    }
    let dsf = defocus_scale_um as f32;
    let mut sc_raw = [0.0f32; SCENE_SCALAR_DIM];
    for (i, &v) in input.scalar12.iter().enumerate() {
        sc_raw[i] = nan0(v);
    }
    let af_f = sc_raw[3].max(0.5);
    let fl_mm = sc_raw[5].max(1.0);
    let nom_opt_um =
        nominal_opt_rel_um_1(sc_raw[6], sc_raw[7], geom.um_per_step, geom.backlash_steps);
    let ext_2m_um = (fl_mm * fl_mm * 1000.0)
        / ((SCENE_DEFAULT_PRIOR_DEPTH_M as f32) * 1000.0 - fl_mm).max(100.0);
    let focus_diop = (nom_opt_um / (fl_mm * fl_mm)).clamp(-2.0, 20.0);
    let roi_nx = sc_raw[8].clamp(0.0, 1.0);
    let roi_ny = sc_raw[9].clamp(0.0, 1.0);
    let sc = [
        sc_raw[0] / 10.0,
        sc_raw[1] / 10.0,
        sc_raw[2].max(0.0).ln_1p() / 5.0,
        sc_raw[3] / 8.0,
        sc_raw[4] / 8.0,
        sc_raw[5] / 50.0,
        sc_raw[6] / 200.0,
        sc_raw[7],
        roi_nx - 0.5,
        roi_ny - 0.5,
        sc_raw[10].clamp(-5.0, 5.0),
        sc_raw[11].clamp(-5.0, 5.0),
        (nom_opt_um / dsf).clamp(-15.0, 15.0),
        focus_diop.max(0.0).ln_1p() / 3.0,
        (1.0 / af_f).clamp(0.0, 2.0),
        (ext_2m_um / dsf).clamp(0.0, 10.0),
        (roi_nx - 0.5).hypot(roi_ny - 0.5),
        (roi_ny - 0.5) * (roi_ny - 0.5),
    ];

    let y_u8 = &input.ycc_128x96[..plane];
    let cb_u8 = &input.ycc_128x96[plane..2 * plane];
    let cr_u8 = &input.ycc_128x96[2 * plane..3 * plane];
    let mut yy = vec![0.0f32; plane];
    let mut cb = vec![0.0f32; plane];
    let mut cr = vec![0.0f32; plane];
    for i in 0..plane {
        yy[i] = f32::from(y_u8[i]) / 255.0;
        cb[i] = f32::from(cb_u8[i]) / 255.0 - 0.5;
        cr[i] = f32::from(cr_u8[i]) / 255.0 - 0.5;
    }

    let gl1 = edge_grad_lap_sq(&yy, YCC_LO_H, YCC_LO_W, true);
    let y2 = downsample_2x2(&yy, YCC_LO_H, YCC_LO_W);
    let gl2 = edge_grad_lap_sq(&y2, 48, 64, false);
    let y4 = downsample_2x2(&y2, 48, 64);
    let gl4 = edge_grad_lap_sq(&y4, 24, 32, false);

    let log_t = |v: Vec<f32>| v.into_iter().map(|m| (m + 1e-6).ln()).collect::<Vec<_>>();
    let ym = tile_means(&yy, YCC_LO_W, 6, 8, 16, 16);
    let yg = log_t(tile_means(&gl1.g2, YCC_LO_W, 6, 8, 16, 16));
    let yl1 = log_t(tile_means(&gl1.lap2, YCC_LO_W, 6, 8, 16, 16));
    let yl2 = log_t(tile_means(&gl2.lap2, 64, 6, 8, 8, 8));
    let yl4 = log_t(tile_means(&gl4.lap2, 32, 6, 8, 4, 4));
    // Matches `cb[:, :126].reshape(4, 24, 6, 21).mean(axis=(1, 3))`.
    let cbm = tile_means(&cb, YCC_LO_W, 4, 6, 24, 21);
    let crm = tile_means(&cr, YCC_LO_W, 4, 6, 24, 21);

    let v_y = tile_means(&yy, YCC_LO_W, 8, 1, 12, 128);
    let v_g = log_t(tile_means(&gl1.g2, YCC_LO_W, 8, 1, 12, 128));
    let v_l1 = log_t(tile_means(&gl1.lap2, YCC_LO_W, 8, 1, 12, 128));
    let v_l2 = log_t(tile_means(&gl2.lap2, 64, 8, 1, 6, 64));
    let g_l1 = (rect_mean(&gl1.lap2, YCC_LO_W, 0, 0, YCC_LO_H, YCC_LO_W) + 1e-6).ln();
    let g_l2 = (rect_mean(&gl2.lap2, 64, 0, 0, 48, 64) + 1e-6).ln();

    let cx = ((roi_nx * 128.0) as i32).clamp(16, 112) as usize;
    let cy = ((roi_ny * 96.0) as i32).clamp(16, 80) as usize;
    let x0 = cx - 16;
    let y0 = cy - 16;
    let mut roi_feats = [0.0f32; 80];
    for ty in 0..4 {
        for tx in 0..4 {
            let k = ty * 4 + tx;
            roi_feats[k] = rect_mean(&yy, YCC_LO_W, y0 + ty * 8, x0 + tx * 8, 8, 8);
            let rg = (rect_mean(&gl1.g2, YCC_LO_W, y0 + ty * 8, x0 + tx * 8, 8, 8) + 1e-6).ln();
            let rl1 = (rect_mean(&gl1.lap2, YCC_LO_W, y0 + ty * 8, x0 + tx * 8, 8, 8) + 1e-6).ln();
            let rl2 =
                (rect_mean(&gl2.lap2, 64, y0 / 2 + ty * 4, x0 / 2 + tx * 4, 4, 4) + 1e-6).ln();
            roi_feats[16 + k] = rg / 6.0;
            roi_feats[32 + k] = (rl1 - rl2) / 4.0;
            roi_feats[48 + k] = (rl1 - g_l1) / 4.0;
        }
    }
    let (iy_m, iy_s) = rect_mean_std(&yy, YCC_LO_W, y0 + 8, x0 + 8, 16, 16);
    let (cy8_m, cy8_s) = rect_mean_std(&yy, YCC_LO_W, y0 + 12, x0 + 12, 8, 8);
    let il1 =
        (f64::from(rect_mean(&gl1.lap2, YCC_LO_W, y0 + 8, x0 + 8, 16, 16)) + 1e-6).ln() as f32;
    let il2 =
        (f64::from(rect_mean(&gl2.lap2, 64, y0 / 2 + 4, x0 / 2 + 4, 8, 8)) + 1e-6).ln() as f32;
    let cl1 =
        (f64::from(rect_mean(&gl1.lap2, YCC_LO_W, y0 + 12, x0 + 12, 8, 8)) + 1e-6).ln() as f32;
    let igx = (f64::from(rect_mean(&gl1.gx2, YCC_LO_W, y0 + 8, x0 + 8, 16, 16)) + 1e-6).ln() as f32;
    let igy = (f64::from(rect_mean(&gl1.gy2, YCC_LO_W, y0 + 8, x0 + 8, 16, 16)) + 1e-6).ln() as f32;
    let mut hi_cnt = 0u32;
    let mut lo_cnt = 0u32;
    for y in y0 + 8..y0 + 24 {
        for x in x0 + 8..x0 + 24 {
            let v = yy[y * YCC_LO_W + x];
            if v > 0.95 {
                hi_cnt += 1;
            }
            if v < 0.05 {
                lo_cnt += 1;
            }
        }
    }
    let (icb_m, icb_s) = rect_mean_std(&cb, YCC_LO_W, y0 + 8, x0 + 8, 16, 16);
    let (icr_m, icr_s) = rect_mean_std(&cr, YCC_LO_W, y0 + 8, x0 + 8, 16, 16);
    roi_feats[64..80].copy_from_slice(&[
        iy_m,
        iy_s,
        cy8_m,
        cy8_s,
        il1 / 6.0,
        (il1 - il2) / 4.0,
        (il1 - g_l1) / 4.0,
        (il2 - g_l2) / 4.0,
        (cl1 - il1) / 4.0,
        (igx - igy) / 4.0,
        (hi_cnt as f32) / 256.0,
        (lo_cnt as f32) / 256.0,
        icb_m,
        icr_m,
        icb_s,
        icr_s,
    ]);

    let mut x = Vec::with_capacity(AFDS_SCENENET_IN_DIM);
    x.extend_from_slice(&sc);
    x.extend_from_slice(&ym);
    for &v in &yg {
        x.push(v / 6.0);
    }
    for i in 0..48 {
        x.push((yl1[i] - yl2[i]) / 4.0);
    }
    for i in 0..48 {
        x.push((yl2[i] - yl4[i]) / 4.0);
    }
    x.extend_from_slice(&cbm);
    x.extend_from_slice(&crm);
    x.extend_from_slice(&v_y);
    for &v in &v_g {
        x.push(v / 6.0);
    }
    for i in 0..8 {
        x.push((v_l1[i] - v_l2[i]) / 4.0);
    }
    x.extend_from_slice(&roi_feats);
    for v in &mut x {
        *v = nan0(*v);
    }
    debug_assert_eq!(x.len(), AFDS_SCENENET_IN_DIM);

    // 48x64 NHWC u8: [Y, Cb, Cr, full-res 96x128 log-Laplacian sharpness].
    let mut img = vec![0u8; SCENE_SPATIAL_H * SCENE_SPATIAL_W * 4];
    for y in 0..SCENE_SPATIAL_H {
        let r0 = (2 * y) * YCC_LO_W;
        let r1 = r0 + YCC_LO_W;
        for x_i in 0..SCENE_SPATIAL_W {
            let x2 = 2 * x_i;
            let o = (y * SCENE_SPATIAL_W + x_i) * 4;
            let avg_u8 = |p: &[u8]| -> u8 {
                ((u32::from(p[r0 + x2])
                    + u32::from(p[r0 + x2 + 1])
                    + u32::from(p[r1 + x2])
                    + u32::from(p[r1 + x2 + 1]))
                    / 4) as u8
            };
            img[o] = avg_u8(y_u8);
            img[o + 1] = avg_u8(cb_u8);
            img[o + 2] = avg_u8(cr_u8);
            let m_l1 = 0.25
                * (gl1.lap2[r0 + x2]
                    + gl1.lap2[r0 + x2 + 1]
                    + gl1.lap2[r1 + x2]
                    + gl1.lap2[r1 + x2 + 1]);
            let hi_l = (m_l1 + 1e-6).ln();
            img[o + 3] = ((hi_l + 13.8) * (255.0 / 15.0)).clamp(0.0, 255.0) as u8;
        }
    }

    Ok(ExtractedPhysicsU8 {
        x,
        img,
        cond: [
            roi_nx,
            roi_ny,
            sc_raw[0] / 10.0,
            af_f / 8.0,
            focus_diop.max(0.0).ln_1p() / 3.0,
            fl_mm / 50.0,
        ],
        anchor_mu_um: ext_2m_um - nom_opt_um,
        anchor_sig_um: dsf,
        nom_opt_um,
    })
}
