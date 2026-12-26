//! Strict, zero-copy, zero-heap, fail-closed `AFQW v1` binary container parser.

use super::json::{mark_seen, JsonCursor};
use super::{
    align_up8, bits_for_layer, compute_afqw_crc32, expected_mlp_feature_dim,
    physics_res_encoder_spec, AfdsKind, AfqwArch, AfqwArchKind, AfqwError, AfqwFamily,
    AfqwFeatNorm, AfqwInputShape, AfqwLossKind, AfqwModel, AfqwMoeInit, AfqwQuantMode, AfqwTensor,
    SigmaCalMode, SigmaCalibration, AFQW_ALIGN, AFQW_FLAG_HAS_MOE_ROUTER, AFQW_HEADER_BYTES,
    AFQW_MAGIC, AFQW_MAX_BYTES, AFQW_MAX_CAL_KNOTS, AFQW_MAX_EXPERTS, AFQW_MAX_FEAT_NORM,
    AFQW_MAX_META_BYTES, AFQW_MAX_TENSORS, AFQW_OUT_DIM, AFQW_VERSION,
};

#[derive(Clone, Copy)]
struct RawTensorDesc<'a> {
    name: &'a str,
    rows: usize,
    cols: usize,
    bits: u8,
    w_offset: usize,
    w_bytes: usize,
    s_offset: usize,
    s_bytes: usize,
    b_offset: usize,
    b_bytes: usize,
}

impl<'a> RawTensorDesc<'a> {
    const EMPTY: Self = Self {
        name: "",
        rows: 0,
        cols: 0,
        bits: 0,
        w_offset: 0,
        w_bytes: 0,
        s_offset: 0,
        s_bytes: 0,
        b_offset: 0,
        b_bytes: 0,
    };
}

#[derive(Default)]
struct RawArch<'a> {
    in_dim: Option<usize>,
    hidden_dim: Option<usize>,
    expert_dim: Option<usize>,
    out_dim: Option<usize>,
    num_experts: Option<usize>,
    top_k: Option<usize>,
    defocus_scale_um: Option<f64>,
    active_params: Option<u64>,
    total_params: Option<u64>,
    active_macs: Option<u64>,
    total_macs: Option<u64>,
    arch_kind: Option<AfqwArchKind>,
    afds_kind: Option<&'a str>,
    spatial_ndim: usize,
    spatial_shape: [usize; 3],
    has_spatial_shape: bool,
    cond_dim: Option<usize>,
    base_c: Option<usize>,
    loss_kind: Option<AfqwLossKind>,
    student_t_df: Option<f64>,
    residual_anchor: bool,
    moe_init: Option<AfqwMoeInit>,
    unit_gate_top1: bool,
}

struct ParsedInputShape<'a> {
    shape: AfqwInputShape<'a>,
    explicit_uses_phase: Option<bool>,
}

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn parse_input_shape<'a>(cur: &mut JsonCursor<'a>) -> Result<ParsedInputShape<'a>, AfqwError> {
    let mut seen = 0u32;
    let mut feature_dim = None;
    let mut phase_strip_len = None;
    let mut phase_strip_rows = None;
    let mut lv_width_px = None;
    let mut lv_height_px = None;
    let mut has_phase = None;
    let mut cfa_pattern = None;
    let mut explicit_uses_phase: Option<bool> = None;

    cur.parse_object(|c, key| match key {
        "feature_dim" => {
            mark_seen(&mut seen, 0)?;
            feature_dim = Some(c.parse_usize()?);
            Ok(())
        }
        "phase_strip_len" => {
            mark_seen(&mut seen, 1)?;
            phase_strip_len = Some(c.parse_usize()?);
            Ok(())
        }
        "phase_strip_rows" => {
            mark_seen(&mut seen, 2)?;
            phase_strip_rows = Some(c.parse_usize()?);
            Ok(())
        }
        "lv_width_px" => {
            mark_seen(&mut seen, 3)?;
            lv_width_px = Some(c.parse_usize()?);
            Ok(())
        }
        "lv_height_px" => {
            mark_seen(&mut seen, 4)?;
            lv_height_px = Some(c.parse_usize()?);
            Ok(())
        }
        "has_phase" => {
            mark_seen(&mut seen, 5)?;
            has_phase = Some(c.parse_bool()?);
            Ok(())
        }
        "cfa_pattern" => {
            mark_seen(&mut seen, 6)?;
            cfa_pattern = Some(c.parse_str()?);
            Ok(())
        }
        "uses_phase" => {
            mark_seen(&mut seen, 7)?;
            let v = c.parse_bool()?;
            explicit_uses_phase = Some(explicit_uses_phase.unwrap_or(false) || v);
            Ok(())
        }
        "phase_channel_present" => {
            mark_seen(&mut seen, 8)?;
            let v = c.parse_bool()?;
            explicit_uses_phase = Some(explicit_uses_phase.unwrap_or(false) || v);
            Ok(())
        }
        "phase_ok" => {
            mark_seen(&mut seen, 9)?;
            let v = c.parse_bool()?;
            explicit_uses_phase = Some(explicit_uses_phase.unwrap_or(false) || v);
            Ok(())
        }
        "phase_dim" => {
            mark_seen(&mut seen, 10)?;
            let v = c.parse_usize()?;
            explicit_uses_phase = Some(explicit_uses_phase.unwrap_or(false) || v > 0);
            Ok(())
        }
        _ => Err(AfqwError::InvalidMetadata("unknown input_shape key")),
    })?;

    let shape = AfqwInputShape {
        feature_dim: feature_dim.ok_or(AfqwError::InvalidMetadata("missing feature_dim"))?,
        phase_strip_len: phase_strip_len
            .ok_or(AfqwError::InvalidMetadata("missing phase_strip_len"))?,
        phase_strip_rows: phase_strip_rows
            .ok_or(AfqwError::InvalidMetadata("missing phase_strip_rows"))?,
        lv_width_px: lv_width_px.ok_or(AfqwError::InvalidMetadata("missing lv_width_px"))?,
        lv_height_px: lv_height_px.ok_or(AfqwError::InvalidMetadata("missing lv_height_px"))?,
        has_phase: has_phase.ok_or(AfqwError::InvalidMetadata("missing has_phase"))?,
        cfa_pattern: cfa_pattern.ok_or(AfqwError::InvalidMetadata("missing cfa_pattern"))?,
    };
    if shape.lv_width_px == 0 || shape.lv_height_px == 0 || shape.cfa_pattern.is_empty() {
        return Err(AfqwError::InvalidMetadata(
            "invalid live-view dimensions or empty cfa_pattern",
        ));
    }
    if !shape.has_phase && (shape.phase_strip_len > 0 || shape.phase_strip_rows > 0) {
        return Err(AfqwError::PhaseLeakage(
            "has_phase=false header declares non-zero phase strip dimensions",
        ));
    }
    if shape.has_phase && (shape.phase_strip_len == 0 || shape.phase_strip_rows == 0) {
        return Err(AfqwError::InvalidMetadata(
            "has_phase=true header declares zero phase strip dimensions",
        ));
    }
    Ok(ParsedInputShape {
        shape,
        explicit_uses_phase,
    })
}

fn parse_arch<'a>(cur: &mut JsonCursor<'a>) -> Result<RawArch<'a>, AfqwError> {
    let mut seen = 0u32;
    let mut a = RawArch::default();
    cur.parse_object(|c, key| match key {
        "in_dim" => {
            mark_seen(&mut seen, 0)?;
            a.in_dim = Some(c.parse_usize()?);
            Ok(())
        }
        "hidden_dim" => {
            mark_seen(&mut seen, 1)?;
            a.hidden_dim = Some(c.parse_usize()?);
            Ok(())
        }
        "expert_dim" => {
            mark_seen(&mut seen, 2)?;
            a.expert_dim = Some(c.parse_usize()?);
            Ok(())
        }
        "out_dim" => {
            mark_seen(&mut seen, 3)?;
            a.out_dim = Some(c.parse_usize()?);
            Ok(())
        }
        "num_experts" => {
            mark_seen(&mut seen, 4)?;
            a.num_experts = Some(c.parse_usize()?);
            Ok(())
        }
        "top_k" => {
            mark_seen(&mut seen, 5)?;
            a.top_k = Some(c.parse_usize()?);
            Ok(())
        }
        "defocus_scale_um" => {
            mark_seen(&mut seen, 6)?;
            a.defocus_scale_um = Some(c.parse_f64()?);
            Ok(())
        }
        "active_params" => {
            mark_seen(&mut seen, 7)?;
            a.active_params = Some(c.parse_u64()?);
            Ok(())
        }
        "total_params" => {
            mark_seen(&mut seen, 8)?;
            a.total_params = Some(c.parse_u64()?);
            Ok(())
        }
        "active_macs" => {
            mark_seen(&mut seen, 9)?;
            a.active_macs = Some(c.parse_u64()?);
            Ok(())
        }
        "total_macs" => {
            mark_seen(&mut seen, 10)?;
            a.total_macs = Some(c.parse_u64()?);
            Ok(())
        }
        "arch_kind" => {
            mark_seen(&mut seen, 11)?;
            let s = c.parse_str()?;
            a.arch_kind =
                Some(AfqwArchKind::parse(s).ok_or(AfqwError::InvalidArch("unknown arch_kind"))?);
            Ok(())
        }
        "afds_kind" => {
            mark_seen(&mut seen, 12)?;
            a.afds_kind = Some(c.parse_str()?);
            Ok(())
        }
        "spatial_shape" => {
            mark_seen(&mut seen, 13)?;
            a.has_spatial_shape = true;
            c.parse_array(|ac| {
                if a.spatial_ndim >= 3 {
                    return Err(AfqwError::InvalidArch("spatial_shape rank > 3"));
                }
                a.spatial_shape[a.spatial_ndim] = ac.parse_usize()?;
                a.spatial_ndim += 1;
                Ok(())
            })
        }
        "cond_dim" => {
            mark_seen(&mut seen, 14)?;
            a.cond_dim = Some(c.parse_usize()?);
            Ok(())
        }
        "base_c" => {
            mark_seen(&mut seen, 15)?;
            a.base_c = Some(c.parse_usize()?);
            Ok(())
        }
        "loss_kind" => {
            mark_seen(&mut seen, 16)?;
            let s = c.parse_str()?;
            a.loss_kind =
                Some(AfqwLossKind::parse(s).ok_or(AfqwError::InvalidArch("unknown loss_kind"))?);
            Ok(())
        }
        "student_t_df" => {
            mark_seen(&mut seen, 17)?;
            a.student_t_df = Some(c.parse_f64()?);
            Ok(())
        }
        "residual_anchor" => {
            mark_seen(&mut seen, 18)?;
            a.residual_anchor = c.parse_bool()?;
            Ok(())
        }
        "moe_init" => {
            mark_seen(&mut seen, 19)?;
            let s = c.parse_str()?;
            a.moe_init =
                Some(AfqwMoeInit::parse(s).ok_or(AfqwError::InvalidArch("unknown moe_init"))?);
            Ok(())
        }
        "unit_gate_top1" => {
            mark_seen(&mut seen, 20)?;
            a.unit_gate_top1 = c.parse_bool()?;
            Ok(())
        }
        _ => Err(AfqwError::InvalidArch("unknown arch key")),
    })?;
    Ok(a)
}

fn parse_tensor_desc<'a>(cur: &mut JsonCursor<'a>) -> Result<RawTensorDesc<'a>, AfqwError> {
    let mut seen = 0u32;
    let mut d = RawTensorDesc::EMPTY;
    cur.parse_object(|c, key| match key {
        "name" => {
            mark_seen(&mut seen, 0)?;
            d.name = c.parse_str()?;
            Ok(())
        }
        "rows" => {
            mark_seen(&mut seen, 1)?;
            d.rows = c.parse_usize()?;
            Ok(())
        }
        "cols" => {
            mark_seen(&mut seen, 2)?;
            d.cols = c.parse_usize()?;
            Ok(())
        }
        "bits" => {
            mark_seen(&mut seen, 3)?;
            let b = c.parse_u64()?;
            if b != 4 && b != 8 {
                return Err(AfqwError::TensorShapeMismatch);
            }
            d.bits = b as u8;
            Ok(())
        }
        "w_offset" => {
            mark_seen(&mut seen, 4)?;
            d.w_offset = c.parse_usize()?;
            Ok(())
        }
        "w_bytes" => {
            mark_seen(&mut seen, 5)?;
            d.w_bytes = c.parse_usize()?;
            Ok(())
        }
        "s_offset" => {
            mark_seen(&mut seen, 6)?;
            d.s_offset = c.parse_usize()?;
            Ok(())
        }
        "s_bytes" => {
            mark_seen(&mut seen, 7)?;
            d.s_bytes = c.parse_usize()?;
            Ok(())
        }
        "b_offset" => {
            mark_seen(&mut seen, 8)?;
            d.b_offset = c.parse_usize()?;
            Ok(())
        }
        "b_bytes" => {
            mark_seen(&mut seen, 9)?;
            d.b_bytes = c.parse_usize()?;
            Ok(())
        }
        _ => Err(AfqwError::InvalidMetadata("unknown tensor descriptor key")),
    })?;
    if seen != 0x3FF {
        return Err(AfqwError::InvalidMetadata(
            "missing tensor descriptor field",
        ));
    }
    if d.rows == 0 || d.cols == 0 || d.name.is_empty() {
        return Err(AfqwError::TensorShapeMismatch);
    }
    Ok(d)
}

fn parse_calibration<'a>(cur: &mut JsonCursor<'a>) -> Result<SigmaCalibration<'a>, AfqwError> {
    let mut seen = 0u32;
    let mut cal = SigmaCalibration::default();
    let mut nx = 0usize;
    let mut ny = 0usize;
    cur.parse_object(|c, key| match key {
        "mode" => {
            mark_seen(&mut seen, 0)?;
            let s = c.parse_str()?;
            cal.mode = SigmaCalMode::parse(s)
                .ok_or(AfqwError::InvalidCalibration("unknown calibration mode"))?;
            Ok(())
        }
        "temp" => {
            mark_seen(&mut seen, 1)?;
            cal.temp = c.parse_f64()?;
            Ok(())
        }
        "log_b_knots" => {
            mark_seen(&mut seen, 2)?;
            c.parse_array(|ac| {
                if nx >= AFQW_MAX_CAL_KNOTS {
                    return Err(AfqwError::CapacityExceeded("calibration knots"));
                }
                cal.log_b_knots[nx] = ac.parse_f64()?;
                nx += 1;
                Ok(())
            })
        }
        "log_b_cal_knots" => {
            mark_seen(&mut seen, 3)?;
            c.parse_array(|ac| {
                if ny >= AFQW_MAX_CAL_KNOTS {
                    return Err(AfqwError::CapacityExceeded("calibration knots"));
                }
                cal.log_b_cal_knots[ny] = ac.parse_f64()?;
                ny += 1;
                Ok(())
            })
        }
        "n_fit" => {
            mark_seen(&mut seen, 4)?;
            cal.n_fit = c.parse_u64()?;
            Ok(())
        }
        "loss_kind" => {
            mark_seen(&mut seen, 5)?;
            let s = c.parse_str()?;
            cal.loss_kind =
                AfqwLossKind::parse(s).ok_or(AfqwError::InvalidCalibration("unknown loss_kind"))?;
            Ok(())
        }
        "student_t_df" => {
            mark_seen(&mut seen, 6)?;
            cal.student_t_df = c.parse_f64()?;
            Ok(())
        }
        "mad_factor" => {
            mark_seen(&mut seen, 7)?;
            cal.mad_factor = c.parse_f64()?;
            Ok(())
        }
        "fit_split" => {
            mark_seen(&mut seen, 8)?;
            cal.fit_split = c.parse_str()?;
            Ok(())
        }
        _ => Err(AfqwError::InvalidCalibration("unknown calibration key")),
    })?;
    if nx != ny {
        return Err(AfqwError::InvalidCalibration(
            "knot arrays must have equal length",
        ));
    }
    cal.n_knots = nx;
    cal.validate()?;
    Ok(cal)
}

fn parse_feat_norm(cur: &mut JsonCursor<'_>) -> Result<AfqwFeatNorm, AfqwError> {
    let mut seen = 0u32;
    let mut mean = [0.0f32; AFQW_MAX_FEAT_NORM];
    let mut std = [1.0f32; AFQW_MAX_FEAT_NORM];
    let mut nm = 0usize;
    let mut ns = 0usize;
    cur.parse_object(|c, key| match key {
        "mean" => {
            mark_seen(&mut seen, 0)?;
            c.parse_array(|ac| {
                if nm >= AFQW_MAX_FEAT_NORM {
                    return Err(AfqwError::CapacityExceeded("feat_norm length"));
                }
                let v = ac.parse_f64()?;
                let vf = v as f32;
                if !v.is_finite() || !vf.is_finite() {
                    return Err(AfqwError::InvalidFeatNorm("non-finite mean"));
                }
                mean[nm] = vf;
                nm += 1;
                Ok(())
            })
        }
        "std" => {
            mark_seen(&mut seen, 1)?;
            c.parse_array(|ac| {
                if ns >= AFQW_MAX_FEAT_NORM {
                    return Err(AfqwError::CapacityExceeded("feat_norm length"));
                }
                let v = ac.parse_f64()?;
                let vf = v as f32;
                if !v.is_finite() || v <= 0.0 || !vf.is_finite() || vf <= 0.0 {
                    return Err(AfqwError::InvalidFeatNorm("std must be finite and > 0"));
                }
                std[ns] = vf;
                ns += 1;
                Ok(())
            })
        }
        _ => Err(AfqwError::InvalidFeatNorm("unknown feat_norm key")),
    })?;
    if seen != 0x3 {
        return Err(AfqwError::InvalidFeatNorm("missing mean or std"));
    }
    if nm != ns {
        return Err(AfqwError::InvalidFeatNorm("mean and std length mismatch"));
    }
    Ok(AfqwFeatNorm { len: nm, mean, std })
}

fn build_and_validate_arch(
    family: AfqwFamily,
    raw: RawArch<'_>,
    input_shape: &AfqwInputShape<'_>,
    explicit_uses_phase: Option<bool>,
    flags: u16,
) -> Result<AfqwArch, AfqwError> {
    let arch_kind = raw.arch_kind.unwrap_or(AfqwArchKind::Mlp);
    let in_dim = raw.in_dim.ok_or(AfqwError::InvalidArch("missing in_dim"))?;
    let hidden_dim = raw
        .hidden_dim
        .ok_or(AfqwError::InvalidArch("missing hidden_dim"))?;
    let expert_dim = raw
        .expert_dim
        .ok_or(AfqwError::InvalidArch("missing expert_dim"))?;
    let out_dim = raw
        .out_dim
        .ok_or(AfqwError::InvalidArch("missing out_dim"))?;
    let num_experts = raw
        .num_experts
        .ok_or(AfqwError::InvalidArch("missing num_experts"))?;
    let top_k = raw.top_k.ok_or(AfqwError::InvalidArch("missing top_k"))?;
    let defocus_scale_um = raw
        .defocus_scale_um
        .ok_or(AfqwError::InvalidArch("missing defocus_scale_um"))?;
    let loss_kind = raw.loss_kind.unwrap_or(AfqwLossKind::Laplace);
    let student_t_df = raw.student_t_df.unwrap_or(4.0);
    let moe_init = raw.moe_init.unwrap_or(AfqwMoeInit::Cold);
    let cond_dim = raw.cond_dim.unwrap_or(6);
    let base_c = raw.base_c.unwrap_or(0);

    if num_experts == 0 || num_experts > AFQW_MAX_EXPERTS || top_k == 0 || top_k > num_experts {
        return Err(AfqwError::ExpertOutOfRange);
    }
    if in_dim == 0 || hidden_dim == 0 {
        return Err(AfqwError::InvalidArch("in_dim and hidden_dim must be > 0"));
    }
    if !defocus_scale_um.is_finite() || defocus_scale_um <= 0.0 {
        return Err(AfqwError::InvalidArch(
            "defocus_scale_um must be finite and > 0",
        ));
    }
    if !student_t_df.is_finite() || student_t_df <= 1.0 {
        return Err(AfqwError::InvalidArch(
            "student_t_df must be finite and > 1",
        ));
    }

    let afds_kind = match arch_kind {
        AfqwArchKind::Mlp => {
            if let Some(s) = raw.afds_kind {
                if !s.is_empty() {
                    if s == "split_pupil"
                        && matches!(family, AfqwFamily::Defocus | AfqwFamily::Scene)
                    {
                        return Err(AfqwError::PhaseLeakage(
                            "non-phase MLP declares afds_kind=split_pupil",
                        ));
                    }
                    return Err(AfqwError::InvalidArch("mlp must not set afds_kind"));
                }
            }
            if raw.has_spatial_shape && raw.spatial_ndim != 0 {
                return Err(AfqwError::InvalidArch("mlp must have empty spatial_shape"));
            }
            if out_dim != AFQW_OUT_DIM {
                return Err(AfqwError::InvalidArch("mlp out_dim must equal 9"));
            }
            if family != AfqwFamily::Moe && (num_experts != 1 || top_k != 1) {
                return Err(AfqwError::InvalidArch(
                    "dense mlp requires num_experts=1 and top_k=1",
                ));
            }
            None
        }
        AfqwArchKind::PhysicsRes => {
            let ks = raw
                .afds_kind
                .ok_or(AfqwError::InvalidArch("missing afds_kind"))?;
            let k = AfdsKind::parse(ks).ok_or(AfqwError::InvalidArch("unknown afds_kind"))?;
            if out_dim != 2 && out_dim != AFQW_OUT_DIM {
                return Err(AfqwError::InvalidArch("physics_res out_dim must be 2 or 9"));
            }
            match (family, k) {
                (AfqwFamily::Defocus | AfqwFamily::Scene, AfdsKind::SplitPupil) => {
                    return Err(AfqwError::PhaseLeakage(
                        "non-phase family declares afds_kind=split_pupil",
                    ));
                }
                (AfqwFamily::SplitPupil, AfdsKind::SplitPupil)
                | (AfqwFamily::Defocus, AfdsKind::Defocus2 | AfdsKind::Defocus3)
                | (AfqwFamily::Scene, AfdsKind::SceneNet)
                | (AfqwFamily::Moe, _) => {}
                _ => {
                    return Err(AfqwError::InvalidArch(
                        "model_family disagrees with afds_kind",
                    ));
                }
            }
            if !k.uses_phase() && in_dim > k.canonical_in_dim() {
                return Err(AfqwError::PhaseLeakage(
                    "non-phase physics_res in_dim exceeds canonical phase-free width",
                ));
            }
            let _ = physics_res_encoder_spec(
                k,
                &raw.spatial_shape[..raw.spatial_ndim],
                base_c,
                cond_dim,
            )?;
            Some(k)
        }
    };

    let arch = AfqwArch {
        family,
        in_dim,
        hidden_dim,
        expert_dim,
        out_dim,
        num_experts,
        top_k,
        defocus_scale_um,
        arch_kind,
        afds_kind,
        spatial_ndim: raw.spatial_ndim,
        spatial_shape: raw.spatial_shape,
        cond_dim,
        base_c,
        loss_kind,
        student_t_df,
        residual_anchor: raw.residual_anchor,
        moe_init,
        unit_gate_top1: raw.unit_gate_top1,
    };

    if (arch.is_moe() || arch.arch_kind == AfqwArchKind::PhysicsRes) && arch.expert_dim == 0 {
        return Err(AfqwError::InvalidArch("expert_dim must be > 0"));
    }
    if ((flags & AFQW_FLAG_HAS_MOE_ROUTER) != 0) != arch.is_moe() {
        return Err(AfqwError::MoeFlagMismatch);
    }

    // Phase-isolation validation against `input_shape`.
    let uses_phase = match arch.arch_kind {
        AfqwArchKind::PhysicsRes => afds_kind.is_some_and(AfdsKind::uses_phase),
        AfqwArchKind::Mlp => match family {
            AfqwFamily::SplitPupil => true,
            AfqwFamily::Defocus | AfqwFamily::Scene => false,
            AfqwFamily::Moe => input_shape.has_phase,
        },
    };
    if uses_phase && !input_shape.has_phase {
        return Err(AfqwError::PhaseLeakage(
            "phase-dependent model header has has_phase=false",
        ));
    }
    if !uses_phase && explicit_uses_phase == Some(true) {
        return Err(AfqwError::PhaseLeakage(
            "non-phase model header declares active phase input",
        ));
    }
    let exp_feat_dim = expected_mlp_feature_dim(family, input_shape);
    if input_shape.feature_dim != exp_feat_dim {
        if !uses_phase && input_shape.feature_dim > exp_feat_dim {
            return Err(AfqwError::PhaseLeakage(
                "non-phase input_shape.feature_dim exceeds phase-free width",
            ));
        }
        return Err(AfqwError::InvalidMetadata(
            "input_shape.feature_dim disagrees with family/camera geometry",
        ));
    }
    if arch.arch_kind == AfqwArchKind::Mlp && arch.in_dim != exp_feat_dim {
        if !uses_phase && arch.in_dim > exp_feat_dim {
            return Err(AfqwError::PhaseLeakage(
                "non-phase MLP in_dim exceeds phase-free feature_dim",
            ));
        }
        return Err(AfqwError::InvalidArch(
            "MLP in_dim disagrees with input_shape.feature_dim",
        ));
    }

    // Verify optional declared param/MAC counts match exact geometry.
    let (ap, tp) = arch.param_counts()?;
    let (am, tm) = arch.mac_counts()?;
    if raw.active_params.is_some_and(|v| v != ap)
        || raw.total_params.is_some_and(|v| v != tp)
        || raw.active_macs.is_some_and(|v| v != am)
        || raw.total_macs.is_some_and(|v| v != tm)
    {
        return Err(AfqwError::InvalidArch(
            "declared param/MAC counts disagree with layer geometry",
        ));
    }

    // Ensure inference scratch arena fits fixed bounds without overflow.
    match arch.arch_kind {
        AfqwArchKind::Mlp => {
            let _ = super::infer::mlp_arena_f64_len(&arch)?;
        }
        AfqwArchKind::PhysicsRes => {
            let _ = super::infer::physics_res_arena_f32_len(&arch)?;
        }
    }
    Ok(arch)
}

fn slice_checked<'a>(
    payload: &'a [u8],
    off: usize,
    len: usize,
    spans: &mut [(usize, usize); AFQW_MAX_TENSORS * 3],
    n_spans: &mut usize,
) -> Result<&'a [u8], AfqwError> {
    if !off.is_multiple_of(AFQW_ALIGN) {
        return Err(AfqwError::InvalidTensorSlice);
    }
    let end = off.checked_add(len).ok_or(AfqwError::InvalidTensorSlice)?;
    let aligned_end = align_up8(end).ok_or(AfqwError::InvalidTensorSlice)?;
    if aligned_end > payload.len() {
        return Err(AfqwError::InvalidTensorSlice);
    }
    if payload[end..aligned_end].iter().any(|&b| b != 0) {
        return Err(AfqwError::NonZeroPadding);
    }
    for &(s0, s1) in &spans[..*n_spans] {
        if off < s1 && s0 < aligned_end {
            return Err(AfqwError::InvalidTensorSlice);
        }
    }
    spans[*n_spans] = (off, aligned_end);
    *n_spans += 1;
    Ok(&payload[off..end])
}

fn validate_weights(raw: &[u8], count: usize, bits: u8) -> Result<(), AfqwError> {
    if bits == 8 {
        if raw.len() != count {
            return Err(AfqwError::TensorShapeMismatch);
        }
        if raw.contains(&0x80) {
            return Err(AfqwError::ForbiddenQuantValue);
        }
        return Ok(());
    }
    let expected = count.div_ceil(2);
    if raw.len() != expected {
        return Err(AfqwError::TensorShapeMismatch);
    }
    let full_pairs = count / 2;
    for &b in &raw[..full_pairs] {
        if (b & 0x0F) == 0 || (b & 0xF0) == 0 {
            return Err(AfqwError::ForbiddenQuantValue);
        }
    }
    if (count & 1) != 0 {
        let last = raw[full_pairs];
        if (last & 0x0F) == 0 {
            return Err(AfqwError::ForbiddenQuantValue);
        }
        if (last & 0xF0) != 0 {
            return Err(AfqwError::NonZeroPadding);
        }
    }
    Ok(())
}

pub(super) fn parse_afqw(bytes: &[u8]) -> Result<AfqwModel<'_>, AfqwError> {
    if bytes.len() < AFQW_HEADER_BYTES || bytes.len() > AFQW_MAX_BYTES {
        return Err(AfqwError::InvalidLength(bytes.len()));
    }
    if bytes[..4] != AFQW_MAGIC {
        return Err(AfqwError::BadMagic);
    }
    let version = read_u16_le(bytes, 4);
    if version != AFQW_VERSION {
        return Err(AfqwError::UnsupportedVersion(version));
    }
    let flags = read_u16_le(bytes, 6);
    let total_bytes = read_u32_le(bytes, 8);
    let header_crc = read_u32_le(bytes, 12);
    let meta_len = read_u32_le(bytes, 16) as usize;
    let pay_off = read_u32_le(bytes, 20) as usize;
    let n_tensors_hdr = read_u32_le(bytes, 24) as usize;
    let reserved = read_u32_le(bytes, 28);

    if reserved != 0 || (flags & !AFQW_FLAG_HAS_MOE_ROUTER) != 0 {
        return Err(AfqwError::InvalidFlags);
    }
    if (total_bytes as usize) != bytes.len() || !bytes.len().is_multiple_of(AFQW_ALIGN) {
        return Err(AfqwError::TotalBytesMismatch);
    }
    let actual_crc = compute_afqw_crc32(bytes);
    if actual_crc != header_crc {
        return Err(AfqwError::CrcMismatch {
            expected: header_crc,
            actual: actual_crc,
        });
    }
    if meta_len == 0 || meta_len > AFQW_MAX_META_BYTES {
        return Err(AfqwError::InvalidPayloadOffset);
    }
    let meta_end = AFQW_HEADER_BYTES
        .checked_add(meta_len)
        .ok_or(AfqwError::InvalidPayloadOffset)?;
    let expected_pay_off = align_up8(meta_end).ok_or(AfqwError::InvalidPayloadOffset)?;
    if pay_off != expected_pay_off || pay_off > bytes.len() {
        return Err(AfqwError::InvalidPayloadOffset);
    }
    if bytes[meta_end..pay_off].iter().any(|&b| b != 0) {
        return Err(AfqwError::NonZeroPadding);
    }
    if n_tensors_hdr > AFQW_MAX_TENSORS {
        return Err(AfqwError::TensorCountMismatch);
    }

    let mut cur = JsonCursor::new(&bytes[AFQW_HEADER_BYTES..meta_end])?;
    let mut seen = 0u32;
    let mut schema = None;
    let mut camera_id = None;
    let mut lens_id = "";
    let mut family = None;
    let mut quant_mode = None;
    let mut parsed_shape = None;
    let mut raw_arch = None;
    let mut descs = [RawTensorDesc::EMPTY; AFQW_MAX_TENSORS];
    let mut n_descs = 0usize;
    let mut has_tensors = false;
    let mut calibration = SigmaCalibration::default();
    let mut feat_norm: Option<AfqwFeatNorm> = None;
    let mut root_uses_phase: Option<bool> = None;

    cur.parse_object(|c, key| match key {
        "schema" => {
            mark_seen(&mut seen, 0)?;
            schema = Some(c.parse_str()?);
            Ok(())
        }
        "camera_id" => {
            mark_seen(&mut seen, 1)?;
            camera_id = Some(c.parse_str()?);
            Ok(())
        }
        "lens_id" => {
            mark_seen(&mut seen, 2)?;
            lens_id = c.parse_str()?;
            Ok(())
        }
        "model_family" => {
            mark_seen(&mut seen, 3)?;
            let s = c.parse_str()?;
            family = Some(
                AfqwFamily::parse(s).ok_or(AfqwError::InvalidMetadata("unknown model_family"))?,
            );
            Ok(())
        }
        "quant_mode" => {
            mark_seen(&mut seen, 4)?;
            let s = c.parse_str()?;
            quant_mode = Some(
                AfqwQuantMode::parse(s).ok_or(AfqwError::InvalidMetadata("unknown quant_mode"))?,
            );
            Ok(())
        }
        "input_shape" => {
            mark_seen(&mut seen, 5)?;
            parsed_shape = Some(parse_input_shape(c)?);
            Ok(())
        }
        "arch" => {
            mark_seen(&mut seen, 6)?;
            raw_arch = Some(parse_arch(c)?);
            Ok(())
        }
        "tensors" => {
            mark_seen(&mut seen, 7)?;
            has_tensors = true;
            c.parse_array(|ac| {
                if n_descs >= AFQW_MAX_TENSORS {
                    return Err(AfqwError::TensorCountMismatch);
                }
                descs[n_descs] = parse_tensor_desc(ac)?;
                n_descs += 1;
                Ok(())
            })
        }
        "calibration" => {
            mark_seen(&mut seen, 8)?;
            calibration = parse_calibration(c)?;
            Ok(())
        }
        "feat_norm" => {
            mark_seen(&mut seen, 9)?;
            feat_norm = Some(parse_feat_norm(c)?);
            Ok(())
        }
        "phase_channel_present" => {
            mark_seen(&mut seen, 10)?;
            let v = c.parse_bool()?;
            root_uses_phase = Some(root_uses_phase.unwrap_or(false) || v);
            Ok(())
        }
        "uses_phase" => {
            mark_seen(&mut seen, 11)?;
            let v = c.parse_bool()?;
            root_uses_phase = Some(root_uses_phase.unwrap_or(false) || v);
            Ok(())
        }
        _ => Err(AfqwError::InvalidMetadata("unknown top-level metadata key")),
    })?;
    cur.expect_eof()?;

    if schema != Some("afqw/v1") {
        return Err(AfqwError::UnsupportedSchema);
    }
    let camera_id = camera_id.ok_or(AfqwError::InvalidMetadata("missing camera_id"))?;
    if camera_id.is_empty() {
        return Err(AfqwError::InvalidMetadata("empty camera_id"));
    }
    let family = family.ok_or(AfqwError::InvalidMetadata("missing model_family"))?;
    let quant_mode = quant_mode.ok_or(AfqwError::InvalidMetadata("missing quant_mode"))?;
    let parsed_shape = parsed_shape.ok_or(AfqwError::InvalidMetadata("missing input_shape"))?;
    let raw_arch = raw_arch.ok_or(AfqwError::InvalidMetadata("missing arch"))?;
    if !has_tensors || n_descs != n_tensors_hdr {
        return Err(AfqwError::TensorCountMismatch);
    }

    let explicit_uses_phase = match (parsed_shape.explicit_uses_phase, root_uses_phase) {
        (None, None) => None,
        (a, b) => Some(a.unwrap_or(false) || b.unwrap_or(false)),
    };
    let arch = build_and_validate_arch(
        family,
        raw_arch,
        &parsed_shape.shape,
        explicit_uses_phase,
        flags,
    )?;

    if let Some(ref fnorm) = feat_norm {
        if fnorm.len != arch.in_dim {
            return Err(AfqwError::InvalidFeatNorm(
                "feat_norm length must match arch.in_dim",
            ));
        }
    }

    let (expected, n_expected) = arch.expected_layers()?;
    if n_descs != n_expected {
        return Err(AfqwError::TensorNameMismatch);
    }

    let payload = &bytes[pay_off..];
    let mut tensors = [AfqwTensor::EMPTY; AFQW_MAX_TENSORS];
    let mut filled = [false; AFQW_MAX_TENSORS];
    let mut spans = [(0usize, 0usize); AFQW_MAX_TENSORS * 3];
    let mut n_spans = 0usize;

    for d in &descs[..n_descs] {
        let Some(slot) = expected[..n_expected].iter().position(|e| e.name == d.name) else {
            return Err(AfqwError::TensorNameMismatch);
        };
        if filled[slot] {
            return Err(AfqwError::DuplicateTensor);
        }
        let exp = expected[slot];
        if d.rows != exp.rows
            || d.cols != exp.cols
            || d.bits != bits_for_layer(exp.name, quant_mode)
        {
            return Err(AfqwError::TensorShapeMismatch);
        }
        let count = d
            .rows
            .checked_mul(d.cols)
            .ok_or(AfqwError::TensorShapeMismatch)?;
        let sb_len = d
            .rows
            .checked_mul(4)
            .ok_or(AfqwError::TensorShapeMismatch)?;
        if d.s_bytes != sb_len || d.b_bytes != sb_len {
            return Err(AfqwError::TensorShapeMismatch);
        }
        let wb = slice_checked(payload, d.w_offset, d.w_bytes, &mut spans, &mut n_spans)?;
        let sb = slice_checked(payload, d.s_offset, d.s_bytes, &mut spans, &mut n_spans)?;
        let bb = slice_checked(payload, d.b_offset, d.b_bytes, &mut spans, &mut n_spans)?;
        validate_weights(wb, count, d.bits)?;
        for &chunk in sb.as_chunks::<4>().0 {
            let s = f32::from_le_bytes(chunk);
            if !s.is_finite() || s <= 0.0 {
                return Err(AfqwError::InvalidScale);
            }
        }
        for &chunk in bb.as_chunks::<4>().0 {
            let bq = i32::from_le_bytes(chunk);
            if bq == i32::MIN {
                return Err(AfqwError::ForbiddenQuantValue);
            }
        }
        tensors[slot] = AfqwTensor {
            name: exp.name,
            rows: d.rows,
            cols: d.cols,
            bits: d.bits,
            w: wb,
            scales: sb,
            bias_q: bb,
        };
        filled[slot] = true;
    }

    if filled[..n_expected].iter().any(|&f| !f) {
        return Err(AfqwError::TensorNameMismatch);
    }

    Ok(AfqwModel {
        camera_id,
        lens_id,
        quant_mode,
        input_shape: parsed_shape.shape,
        arch,
        tensors,
        n_tensors: n_expected,
        raw_bytes_len: bytes.len(),
        calibration,
        feat_norm,
    })
}
