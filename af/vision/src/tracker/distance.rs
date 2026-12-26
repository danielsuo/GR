//! Camera-agnostic pinhole apparent-size coarse distance backup
//! ([`SizeDistancePrior`]) with heavy-tailed log-uncertainty (`#![no_std]`,
//! pure fixed-point integer math, panic-free across all focal lengths/crops).

use super::types::{
    EyeKeypoint, RectQ16, SizeAnchorSource, SizeDistancePrior, TargetKind, TrackerOptics, Q16_ONE,
};

/// Minimum reported object distance (`20 mm = 20_000 µm`).
pub const MIN_SIZE_PRIOR_Z_UM: u64 = 20_000;
/// Maximum reported object distance (`200 m = 200_000_000 µm`).
pub const MAX_SIZE_PRIOR_Z_UM: u64 = 200_000_000;

/// Canonical population-mean biometric reference sizes in micrometers.
const PHYS_IPD_UM: u64 = 63_000; // 63 mm inter-pupillary distance
const PHYS_EYE_WIDTH_UM: u64 = 28_000; // 28 mm palpebral fissure / eye-socket width
const PHYS_FACE_HEIGHT_UM: u64 = 185_000; // 185 mm face height
const PHYS_FACE_WIDTH_UM: u64 = 140_000; // 140 mm bizygomatic face width
const PHYS_HEAD_HEIGHT_UM: u64 = 225_000; // 225 mm full head height
const PHYS_HEAD_WIDTH_UM: u64 = 155_000; // 155 mm head breadth
const PHYS_PERSON_HEIGHT_UM: u64 = 1_680_000; // 1.68 m standing height
const PHYS_PERSON_WIDTH_UM: u64 = 430_000; // 430 mm shoulder/torso width

/// Border-touch margin (`~1.5%` of frame width/height in `Q16`) marking partial edge crops.
const BORDER_MARGIN_Q16: u16 = 983;

/// Fixed-point log-sigma constants in `Q12` (`4096 == 1.0` natural-log unit).
const LOG_SIG_IPD_Q12: u16 = 737; // 0.18
const LOG_SIG_FACE_Q12: u16 = 1_065; // 0.26
const LOG_SIG_HEAD_Q12: u16 = 1_188; // 0.29
const LOG_SIG_EYE_Q12: u16 = 1_311; // 0.32
const LOG_SIG_PERSON_Q12: u16 = 1_597; // 0.39
const LOG_SIG_TAP_ANCHOR_Q12: u16 = 1_024; // 0.25
const LOG_SIG_MAX_Q12: u16 = 4_915; // 1.20

/// Optical phase-confirmed distance & apparent-scale anchor for a tracked target
/// (cleared automatically whenever `track_id` resets or switches).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PhaseScaleAnchor {
    /// Confirmed object distance in micrometers (`MIN..=MAX`).
    pub z_anchor_um: u64,
    /// Geometric-mean normalized scale `isqrt(w_q16 * h_q16)` at the moment of anchoring.
    pub ref_scale_q16: u16,
    /// Effective focal length (`µm`) at the moment of anchoring (compensates zoom changes).
    pub ref_focal_um: u32,
    /// Anchor measurement confidence (`Q16`).
    pub confidence_q16: u16,
    /// Frames elapsed since the anchor was recorded.
    pub age_frames: u32,
}

/// Complete observed biometric/box geometry passed to [`estimate_size_distance_prior`].
#[derive(Debug, Clone, Copy)]
pub struct SizePriorInput {
    pub kind: TargetKind,
    pub target_box: RectQ16,
    pub head_or_face_box: Option<RectQ16>,
    pub person_box: Option<RectQ16>,
    pub left_eye: Option<EyeKeypoint>,
    pub right_eye: Option<EyeKeypoint>,
    pub track_conf_q16: u16,
    pub phase_anchor: Option<PhaseScaleAnchor>,
}

/// Clamps a raw pinhole distance `z_um` into `[max(MIN_SIZE_PRIOR_Z_UM, 1.05 * f), MAX_SIZE_PRIOR_Z_UM]`
/// so long lenses (`f > 20 mm`) never emit non-physical `z_est_um <= f` on extreme close-ups.
#[inline]
fn clamp_object_distance_um(z_raw: u128, focal_um: u32) -> u64 {
    let f = u128::from(focal_um);
    let min_z = u128::from(MIN_SIZE_PRIOR_Z_UM).max(f + f / 20);
    z_raw.max(min_z).min(u128::from(MAX_SIZE_PRIOR_Z_UM)) as u64
}

/// Exact thin-lens pinhole object distance `z = f * (1 + S_phys / s_img)` in `µm`,
/// where `s_img = (span_q16 / 65535) * sensor_axis_um`. Zero overflow (`u128`).
#[inline]
fn pinhole_distance_um(
    phys_size_um: u64,
    span_q16: u16,
    sensor_axis_um: u32,
    focal_um: u32,
) -> u64 {
    if span_q16 == 0 || sensor_axis_um == 0 || focal_um == 0 {
        return MAX_SIZE_PRIOR_Z_UM;
    }
    let f = u128::from(focal_um);
    let num = f * u128::from(phys_size_um) * u128::from(Q16_ONE);
    let den = u128::from(span_q16) * u128::from(sensor_axis_um);
    clamp_object_distance_um(f.saturating_add((num + den / 2) / den), focal_um)
}

/// Heavy-tailed radial `sigma_um` from `(z_est_um, log_sigma_q12)` via exact 4th-order
/// integer series `exp(s) - 1 ≈ s + s²/2 + s³/6 + s⁴/24` (with `1.15×` Student-t tail factor).
#[inline]
fn heavy_tail_sigma_um(z_est_um: u64, log_sigma_q12: u16) -> u64 {
    let s = u128::from(log_sigma_q12.min(LOG_SIG_MAX_Q12)); // Q12
    let s2 = (s * s) >> 12; // Q12
    let s3 = (s2 * s) >> 12; // Q12
    let s4 = (s3 * s) >> 12; // Q12
    let exp_m1_q12 = s + s2 / 2 + s3 / 6 + s4 / 24;
    // 1.15x heavy-tailed inflation (`* 294 / 256`) so coarse backup never over-commits.
    let tail_q12 = (exp_m1_q12 * 294 + 128) >> 8;
    let sig = (u128::from(z_est_um) * tail_q12 + 2_048) >> 12;
    sig.max(1_000).min(u128::from(MAX_SIZE_PRIOR_Z_UM)) as u64
}

/// Physical aspect ratio `(w_mm / h_mm)` in `Q10` (`1024 == 1.0`) for `rect` on `optics`.
#[inline]
fn physical_aspect_w_over_h_q10(rect: RectQ16, optics: &TrackerOptics) -> u32 {
    let w_phys = u64::from(rect.width_q16()) * u64::from(optics.sensor_w_um);
    let h_phys = u64::from(rect.height_q16()) * u64::from(optics.sensor_h_um);
    if h_phys == 0 {
        return 1_024;
    }
    (((w_phys << 10) + h_phys / 2) / h_phys).min(65_535) as u32
}

/// Attenuates coarse-backup confidence as `log_sigma_q12` widens, and caps at `0.78`
/// (`51_118` Q16) to reflect inherent anthropometric scale ambiguity.
#[inline]
fn calibrate_confidence_q16(track_conf_q16: u16, log_sigma_q12: u16, partial: bool) -> u16 {
    // Factor = 4096 / (4096 + 2 * log_sigma_q12), in [0.29, 0.74].
    let den = 4_096u64 + 2 * u64::from(log_sigma_q12);
    let base = (u64::from(track_conf_q16) * 4_096 + den / 2) / den;
    let adj = if partial { (base * 3) / 4 } else { base };
    adj.min(51_118) as u16
}

/// Computes camera-agnostic pinhole [`SizeDistancePrior`] for the current tracked target.
///
/// - Strictly finite & panic-free across all focal lengths (`0.5..=2000 mm`), sensor formats,
///   apertures, 1-pixel targets, and partial border crops.
/// - Widens `sigma_um` & `log_sigma_q12` and sets `is_partial_or_turned = true` on turned/profile
///   heads or border-touching partial crops.
/// - Returns [`SizeDistancePrior::NONE`] (`confidence_q16 == 0`) on unanchored [`TargetKind::GenericTap`]
///   targets of unknown real-world scale; enables relative-scale backup iff previously anchored
///   via optical phase on the same `track_id`.
pub fn estimate_size_distance_prior(
    inp: &SizePriorInput,
    optics: &TrackerOptics,
) -> SizeDistancePrior {
    if !inp.target_box.is_valid() || inp.track_conf_q16 == 0 {
        return SizeDistancePrior::NONE;
    }
    if optics.validate().is_err() {
        return SizeDistancePrior::NONE;
    }

    // Generic tap-to-track objects have unknown physical dimensions: disable size backup
    // completely unless optical phase has already calibrated scale on this exact track_id.
    if inp.kind == TargetKind::GenericTap {
        let Some(anchor) = inp.phase_anchor else {
            return SizeDistancePrior::NONE;
        };
        if anchor.z_anchor_um == 0
            || anchor.ref_scale_q16 == 0
            || anchor.ref_focal_um == 0
            || anchor.confidence_q16 == 0
        {
            return SizeDistancePrior::NONE;
        }
        let cur_scale = inp.target_box.area_u64().isqrt().max(1);
        let (bh, bv) = inp.target_box.border_contact(BORDER_MARGIN_Q16);
        let partial = bh || bv;
        // z_cur = z_anchor * (ref_scale / cur_scale) * (f_cur / f_ref).
        let num = u128::from(anchor.z_anchor_um)
            * u128::from(anchor.ref_scale_q16)
            * u128::from(optics.focal_length_um);
        let den = u128::from(cur_scale) * u128::from(anchor.ref_focal_um);
        let z_est_um = clamp_object_distance_um((num + den / 2) / den, optics.focal_length_um);
        let age_pen = (anchor.age_frames.min(120) * 10) as u16;
        let crop_pen = if partial { 900 } else { 0 };
        let log_sigma_q12 = LOG_SIG_TAP_ANCHOR_Q12
            .saturating_add(age_pen)
            .saturating_add(crop_pen)
            .min(LOG_SIG_MAX_Q12);
        let sigma_um = heavy_tail_sigma_um(z_est_um, log_sigma_q12);
        let joint_conf =
            ((u32::from(inp.track_conf_q16) * u32::from(anchor.confidence_q16)).isqrt()) as u16;
        let confidence_q16 = calibrate_confidence_q16(joint_conf, log_sigma_q12, partial);
        if confidence_q16 == 0 {
            return SizeDistancePrior::NONE;
        }
        return SizeDistancePrior {
            z_est_um,
            sigma_um,
            log_sigma_q12,
            confidence_q16,
            source: SizeAnchorSource::PhaseAnchoredTap,
            is_partial_or_turned: partial,
            is_coarse_backup: true,
        };
    }

    // 1. Frontal inter-pupillary distance (when both left & right eyes are confidently observed).
    if let (Some(le), Some(re)) = (inp.left_eye, inp.right_eye) {
        if le.score_q16 >= 16_384 && re.score_q16 >= 16_384 {
            // Physical millimeter IPD on sensor: sqrt((dx*Sw)^2 + (dy*Sh)^2) / Q16_ONE.
            let dx_um = u128::from(le.center.x_q16.abs_diff(re.center.x_q16))
                * u128::from(optics.sensor_w_um);
            let dy_um = u128::from(le.center.y_q16.abs_diff(re.center.y_q16))
                * u128::from(optics.sensor_h_um);
            let ipd_img_q16 = (dx_um * dx_um + dy_um * dy_um).isqrt();
            if ipd_img_q16 >= u128::from(optics.sensor_w_um) * 16 {
                // Detect yaw foreshortening via IPD / head_width ratio (frontal ≈ 0.34..0.52).
                let mut turned = false;
                if let Some(hb) = inp.head_or_face_box {
                    let hw_q16 = u128::from(hb.width_q16().max(1)) * u128::from(optics.sensor_w_um);
                    let ratio_q10 = ((ipd_img_q16 << 10) / hw_q16.max(1)) as u32;
                    // Foreshortened (< 0.24) or asymmetric relative to head center -> turned head.
                    let mid_x = (u32::from(le.center.x_q16) + u32::from(re.center.x_q16)) / 2;
                    let asym = mid_x.abs_diff(u32::from(hb.center().x_q16));
                    if ratio_q10 < 246 || asym > u32::from(hb.width_q16()) / 5 {
                        turned = true;
                    }
                }
                if !turned {
                    let f = u128::from(optics.focal_length_um);
                    let num = f * u128::from(PHYS_IPD_UM) * u128::from(Q16_ONE);
                    let z_raw = f.saturating_add((num + ipd_img_q16 / 2) / ipd_img_q16);
                    let z_est_um = clamp_object_distance_um(z_raw, optics.focal_length_um);
                    let crop = inp.head_or_face_box.is_some_and(|hb| {
                        let (bh, bv) = hb.border_contact(BORDER_MARGIN_Q16);
                        bh || bv
                    });
                    // Tiny sub-percent IPD increases pixel-quantization variance.
                    let small_pen = if le.center.x_q16.abs_diff(re.center.x_q16) < 1_024 {
                        480
                    } else {
                        0
                    };
                    let crop_pen = if crop { 360 } else { 0 };
                    let log_sigma_q12 = LOG_SIG_IPD_Q12
                        .saturating_add(small_pen)
                        .saturating_add(crop_pen)
                        .min(LOG_SIG_MAX_Q12);
                    let sigma_um = heavy_tail_sigma_um(z_est_um, log_sigma_q12);
                    let confidence_q16 =
                        calibrate_confidence_q16(inp.track_conf_q16, log_sigma_q12, crop);
                    return SizeDistancePrior {
                        z_est_um,
                        sigma_um,
                        log_sigma_q12,
                        confidence_q16,
                        source: SizeAnchorSource::InterPupillary,
                        is_partial_or_turned: crop,
                        is_coarse_backup: true,
                    };
                }
                // Turned head with foreshortened IPD: fall through to vertical face/head height
                // with explicit `turned` uncertainty widening rather than over-estimating distance.
            }
        }
    }

    // 2. Face or Head box (either directly tracked or parent of a single/turned Eye).
    let face_or_head = match inp.kind {
        TargetKind::Face => Some((inp.target_box, true)),
        TargetKind::Head => Some((inp.target_box, false)),
        TargetKind::Eye(_) => inp.head_or_face_box.map(|b| (b, false)),
        TargetKind::Person | TargetKind::GenericTap => None,
    };

    if let Some((hb, is_face)) = face_or_head {
        if hb.is_valid() {
            let (crop_h, crop_v) = hb.border_contact(BORDER_MARGIN_Q16);
            let aspect_q10 = physical_aspect_w_over_h_q10(hb, optics);
            // Frontal head/face aspect w/h ≈ 0.65..0.90 (666..922 Q10). Narrow (< 0.56) or
            // very wide (> 1.15) or lone-eye detection indicates turned/tilted/partial head.
            let single_eye = inp.left_eye.is_some() ^ inp.right_eye.is_some();
            let foreshortened_ipd = match (inp.left_eye, inp.right_eye) {
                (Some(le), Some(re)) => {
                    let dx = u32::from(le.center.x_q16.abs_diff(re.center.x_q16));
                    let mid = (u32::from(le.center.x_q16) + u32::from(re.center.x_q16)) / 2;
                    let asym = mid.abs_diff(u32::from(hb.center().x_q16));
                    dx * 1_024 < u32::from(hb.width_q16().max(1)) * 246
                        || asym > u32::from(hb.width_q16()) / 5
                }
                _ => false,
            };
            let turned = single_eye || foreshortened_ipd || !(573..=1_178).contains(&aspect_q10);
            let partial = crop_h || crop_v || turned;

            let (phys_h, phys_w, base_sig, source) = if is_face {
                (
                    PHYS_FACE_HEIGHT_UM,
                    PHYS_FACE_WIDTH_UM,
                    LOG_SIG_FACE_Q12,
                    SizeAnchorSource::FaceSize,
                )
            } else {
                (
                    PHYS_HEAD_HEIGHT_UM,
                    PHYS_HEAD_WIDTH_UM,
                    LOG_SIG_HEAD_Q12,
                    SizeAnchorSource::HeadSize,
                )
            };

            // Use the uncropped axis when touching one border (vertical height is also invariant
            // to horizontal head yaw).
            let z_est_um = if crop_v && !crop_h {
                pinhole_distance_um(
                    phys_w,
                    hb.width_q16(),
                    optics.sensor_w_um,
                    optics.focal_length_um,
                )
            } else {
                pinhole_distance_um(
                    phys_h,
                    hb.height_q16(),
                    optics.sensor_h_um,
                    optics.focal_length_um,
                )
            };

            let mut log_sigma_q12 = base_sig;
            if turned {
                log_sigma_q12 = log_sigma_q12.saturating_add(740); // +0.18
            }
            if crop_h || crop_v {
                log_sigma_q12 = log_sigma_q12.saturating_add(980); // +0.24
            }
            if crop_h && crop_v {
                log_sigma_q12 = log_sigma_q12.saturating_add(620); // +0.15
            }
            if hb.height_q16() < 1_310 {
                log_sigma_q12 = log_sigma_q12.saturating_add(410); // tiny distant head
            }
            log_sigma_q12 = log_sigma_q12.min(LOG_SIG_MAX_Q12);
            let sigma_um = heavy_tail_sigma_um(z_est_um, log_sigma_q12);
            let confidence_q16 =
                calibrate_confidence_q16(inp.track_conf_q16, log_sigma_q12, partial);
            return SizeDistancePrior {
                z_est_um,
                sigma_um,
                log_sigma_q12,
                confidence_q16,
                source,
                is_partial_or_turned: partial,
                is_coarse_backup: true,
            };
        }
    }

    // 3. Standalone single Eye box (no parent face/head box supplied).
    if matches!(inp.kind, TargetKind::Eye(_)) {
        let eb = inp.target_box;
        let (crop_h, crop_v) = eb.border_contact(BORDER_MARGIN_Q16);
        let partial = crop_h || crop_v || (inp.left_eye.is_none() || inp.right_eye.is_none());
        let z_est_um = pinhole_distance_um(
            PHYS_EYE_WIDTH_UM,
            eb.width_q16(),
            optics.sensor_w_um,
            optics.focal_length_um,
        );
        let mut log_sigma_q12 = LOG_SIG_EYE_Q12;
        if partial {
            log_sigma_q12 = log_sigma_q12.saturating_add(660);
        }
        if crop_h || crop_v {
            log_sigma_q12 = log_sigma_q12.saturating_add(820);
        }
        log_sigma_q12 = log_sigma_q12.min(LOG_SIG_MAX_Q12);
        let sigma_um = heavy_tail_sigma_um(z_est_um, log_sigma_q12);
        let confidence_q16 = calibrate_confidence_q16(inp.track_conf_q16, log_sigma_q12, partial);
        return SizeDistancePrior {
            z_est_um,
            sigma_um,
            log_sigma_q12,
            confidence_q16,
            source: SizeAnchorSource::EyeWidth,
            is_partial_or_turned: partial,
            is_coarse_backup: true,
        };
    }

    // 4. Person body / upper-torso fallback.
    let pb = inp.person_box.unwrap_or(inp.target_box);
    let (crop_h, crop_v) = pb.border_contact(BORDER_MARGIN_Q16);
    let aspect_q10 = physical_aspect_w_over_h_q10(pb, optics);
    // Waist-up / portrait crop typically touches the bottom border or has w/h > 0.55.
    let waist_up = crop_v || aspect_q10 > 563;
    let partial = crop_h || crop_v;
    let z_est_um = if waist_up && !crop_h {
        pinhole_distance_um(
            PHYS_PERSON_WIDTH_UM,
            pb.width_q16(),
            optics.sensor_w_um,
            optics.focal_length_um,
        )
    } else {
        pinhole_distance_um(
            PHYS_PERSON_HEIGHT_UM,
            pb.height_q16(),
            optics.sensor_h_um,
            optics.focal_length_um,
        )
    };
    let mut log_sigma_q12 = LOG_SIG_PERSON_Q12;
    if partial {
        log_sigma_q12 = log_sigma_q12.saturating_add(980);
    }
    if crop_h && crop_v {
        log_sigma_q12 = log_sigma_q12.saturating_add(740);
    }
    log_sigma_q12 = log_sigma_q12.min(LOG_SIG_MAX_Q12);
    let sigma_um = heavy_tail_sigma_um(z_est_um, log_sigma_q12);
    let confidence_q16 = calibrate_confidence_q16(inp.track_conf_q16, log_sigma_q12, partial);
    SizeDistancePrior {
        z_est_um,
        sigma_um,
        log_sigma_q12,
        confidence_q16,
        source: SizeAnchorSource::PersonTorso,
        is_partial_or_turned: partial,
        is_coarse_backup: true,
    }
}
