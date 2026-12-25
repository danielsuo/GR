//! Camera-agnostic `#![no_std]` neural autofocus model families backed by
//! validated [`AfnnModel`] containers and [`CameraProfile`] optical/sensor
//! geometry (`SplitPupilNet`, `DefocusNet`, `SceneNet`, `SubjectHeadNet`, and
//! `FocusMoE`).
//!
//! Every wrapper:
//! 1. Validates [`ModelSlot`], `camera_id_hash` (`0` = any profile, or exact
//!    profile hash), and resident RAM budget against [`CameraProfile::compute`].
//! 2. Checks runtime strip/frame dimensions against the container's declared
//!    [`InputShapeDesc`] before touching the caller-supplied arena, returning
//!    a typed [`VisionModelError`] — never panicking on arbitrary strip lengths
//!    (`64..=4096`) or live-view sizes, or when [`PhaseDetectSpec::None`] is active.
//! 3. Converts unit-normalized quantized model outputs (`Q8` sub-pixel phase
//!    disparity or `Q8` normalized CoC defocus) into physical image-plane `µm`
//!    and actuator steps via [`CameraProfile`].

#![forbid(unsafe_code)]

use gr_af_core::{CameraProfile, PhaseDetectSpec};
use thiserror::Error;

use crate::afnn::{
    AfnnError, AfnnModel, InputShapeDesc, ModelSlot, RunReport, TensorDesc, TensorDtype,
};
use crate::decode::{decode, DecodeConfig, DecodeResult};
use crate::person_head::{self, HeadOutputs, ModelError, PersonHeadArena, ValidatedWeights};
use crate::preprocess::{
    letterbox_rgb_to_ycbcr_i8, letterbox_rgb_to_ycbcr_i8_sized, normalize_split_pupil_u16_to_i8,
    PreprocessError,
};

/// Shaped `(h, w, c)` signed `i8` input tensor slice.
#[derive(Debug, Clone, Copy)]
pub struct TensorSliceI8<'a> {
    pub data: &'a [i8],
    pub h: u16,
    pub w: u16,
    pub c: u16,
}

/// Shaped `(h, w, c)` unsigned `u8` input frame slice (luma, YCbCr, or sRGB).
#[derive(Debug, Clone, Copy)]
pub struct FrameSliceU8<'a> {
    pub data: &'a [u8],
    pub h: u16,
    pub w: u16,
    pub c: u16,
}

/// Typed error returned by camera-agnostic `af/vision` model families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum VisionModelError {
    #[error(transparent)]
    Afnn(#[from] AfnnError),
    #[error(transparent)]
    Preprocess(#[from] PreprocessError),
    #[error(transparent)]
    PersonHead(#[from] ModelError),
    #[error("camera profile has no phase-detection hardware (PhaseDetectSpec::None)")]
    PhaseDetectUnavailable,
    #[error("missing required graph input tensor ordinal {ordinal}")]
    MissingInputTensor { ordinal: usize },
    #[error("missing required graph output tensor ordinal {ordinal}")]
    MissingOutputTensor { ordinal: usize },
    #[error("invalid runtime aperture f/{aperture_x100}e-2")]
    InvalidAperture { aperture_x100: u32 },
}

fn require_io(model: &AfnnModel<'_>) -> Result<(InputShapeDesc, InputShapeDesc), VisionModelError> {
    let inp = model
        .input_shape(0)
        .ok_or(VisionModelError::MissingInputTensor { ordinal: 0 })?;
    let out = model
        .output_shape(0)
        .ok_or(VisionModelError::MissingOutputTensor { ordinal: 0 })?;
    let min_out_bytes: usize = match out.dtype {
        TensorDtype::I32 => 8,
        TensorDtype::I8 | TensorDtype::U8 => 2,
        other => {
            return Err(VisionModelError::Afnn(AfnnError::InvalidTensorDtype(
                other as u8,
            )))
        }
    };
    if (out.byte_len as usize) < min_out_bytes {
        return Err(VisionModelError::Afnn(AfnnError::BufferTooSmall {
            name: "output head tensor",
            needed: min_out_bytes,
            actual: out.byte_len as usize,
        }));
    }
    Ok((inp, out))
}

fn read_output_head_i32(arena: &[u8], out: TensorDesc) -> Result<(i32, u16), VisionModelError> {
    let r = out.range();
    if arena.len() < r.end {
        return Err(VisionModelError::Afnn(AfnnError::ArenaTooSmall {
            needed: r.end,
            actual: arena.len(),
        }));
    }
    let bytes = &arena[r];
    match out.dtype {
        TensorDtype::I32 => {
            if bytes.len() < 8 {
                return Err(VisionModelError::Afnn(AfnnError::BufferTooSmall {
                    name: "output head tensor",
                    needed: 8,
                    actual: bytes.len(),
                }));
            }
            let v0 = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let raw = i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            Ok((v0, raw.clamp(0, 65_535) as u16))
        }
        TensorDtype::I8 => {
            if bytes.len() < 2 {
                return Err(VisionModelError::Afnn(AfnnError::BufferTooSmall {
                    name: "output head tensor",
                    needed: 2,
                    actual: bytes.len(),
                }));
            }
            let v0 = i32::from(bytes[0] as i8) << 4;
            let v1 = ((i32::from(bytes[1] as i8) + 128) << 8).clamp(0, 65_535) as u16;
            Ok((v0, v1))
        }
        TensorDtype::U8 => {
            if bytes.len() < 2 {
                return Err(VisionModelError::Afnn(AfnnError::BufferTooSmall {
                    name: "output head tensor",
                    needed: 2,
                    actual: bytes.len(),
                }));
            }
            let v0 = (i32::from(bytes[0]) - 128) << 4;
            let v1 = (u16::from(bytes[1]) << 8) | u16::from(bytes[1]);
            Ok((v0, v1))
        }
        other => Err(VisionModelError::Afnn(AfnnError::InvalidTensorDtype(
            other as u8,
        ))),
    }
}

fn copy_i8_into_arena(arena: &mut [u8], t: TensorDesc, src: &[i8]) -> Result<(), AfnnError> {
    let r = t.range();
    if arena.len() < r.end {
        return Err(AfnnError::ArenaTooSmall {
            needed: r.end,
            actual: arena.len(),
        });
    }
    if src.len() != r.len() {
        return Err(AfnnError::BufferTooSmall {
            name: "input tensor",
            needed: r.len(),
            actual: src.len(),
        });
    }
    for (d, &s) in arena[r].iter_mut().zip(src.iter()) {
        *d = s as u8;
    }
    Ok(())
}

fn copy_u16_into_arena(arena: &mut [u8], t: TensorDesc, src: &[u16]) -> Result<(), AfnnError> {
    let r = t.range();
    if arena.len() < r.end {
        return Err(AfnnError::ArenaTooSmall {
            needed: r.end,
            actual: arena.len(),
        });
    }
    if src.len() * 2 != r.len() {
        return Err(AfnnError::BufferTooSmall {
            name: "u16 input tensor",
            needed: r.len(),
            actual: src.len() * 2,
        });
    }
    let dst = &mut arena[r];
    for (i, &v) in src.iter().enumerate() {
        let le = v.to_le_bytes();
        dst[i * 2] = le[0];
        dst[i * 2 + 1] = le[1];
    }
    Ok(())
}

// ============================================================================
// 1. SplitPupilNet — arbitrary strip-length phase disparity & uncertainty head
// ============================================================================

/// Physical phase prediction from [`SplitPupilNet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitPupilPred {
    /// Raw sub-pixel disparity in signed `Q8` pixels (`1/256 px`).
    pub disparity_q8: i32,
    /// Image-plane defocus in `µm`, scaled by `profile.phase_detect().phase_slope_um_per_px(f)`.
    pub defocus_um: f64,
    /// Image-plane defocus uncertainty in `µm` (`>= 0`).
    pub sigma_um: f64,
    /// Equivalent actuator step delta (`defocus_um / profile.nominal_um_per_step()`).
    pub delta_steps: f64,
    /// Normalized confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Fraction of saturated strip samples in `[0.0, 1.0]`.
    pub clipped_fraction: f64,
}

/// Camera-agnostic split-pupil phase network (`MaskedPixel1D`, `DualPixel`, `QuadPd`).
pub struct SplitPupilNet<'a> {
    model: AfnnModel<'a>,
    input: InputShapeDesc,
    output: InputShapeDesc,
}

impl<'a> SplitPupilNet<'a> {
    /// Loads and validates a [`ModelSlot::SplitPupilNet`] `AFNN` container for `profile`.
    ///
    /// Rejects [`PhaseDetectSpec::None`], mismatched `camera_id_hash`, oversized RAM,
    /// and mismatched strip length (`input.w != profile.phase_detect().strip_length_px()`).
    pub fn for_profile(bytes: &'a [u8], profile: &CameraProfile) -> Result<Self, VisionModelError> {
        let arr = profile
            .phase_detect()
            .array()
            .ok_or(VisionModelError::PhaseDetectUnavailable)?;
        let model = AfnnModel::parse_for_profile(bytes, profile)?;
        model.check_slot(ModelSlot::SplitPupilNet)?;
        let (input, output) = require_io(&model)?;
        // Either `(1, strip_len, 2, I8)` normalized interleaved L/R or dual `(1, strip_len, 1, U16)` cost-vol inputs.
        match input.dtype {
            TensorDtype::I8 => {
                model.validate_tensor_shape(
                    input.tensor_index,
                    1,
                    arr.strip_length_px,
                    2,
                    TensorDtype::I8,
                )?;
            }
            TensorDtype::U16 => {
                model.validate_tensor_shape(
                    input.tensor_index,
                    1,
                    arr.strip_length_px,
                    1,
                    TensorDtype::U16,
                )?;
                let in1 = model
                    .input_shape(1)
                    .ok_or(VisionModelError::MissingInputTensor { ordinal: 1 })?;
                model.validate_tensor_shape(
                    in1.tensor_index,
                    1,
                    arr.strip_length_px,
                    1,
                    TensorDtype::U16,
                )?;
            }
            other => {
                return Err(VisionModelError::Afnn(AfnnError::InvalidTensorDtype(
                    other as u8,
                )));
            }
        }
        Ok(Self {
            model,
            input,
            output,
        })
    }

    pub const fn model(&self) -> &AfnnModel<'a> {
        &self.model
    }

    pub const fn strip_length_px(&self) -> u16 {
        self.input.w
    }

    /// Evaluates a raw `u16` left/right split-pupil strip pair and converts the
    /// sub-pixel disparity into physical `defocus_um` and `delta_steps` for `profile`.
    pub fn infer_strip(
        &self,
        profile: &CameraProfile,
        aperture_f: f64,
        left: &[u16],
        right: &[u16],
        arena: &mut [u8],
    ) -> Result<SplitPupilPred, VisionModelError> {
        self.model.check_profile(profile)?;
        if !aperture_f.is_finite() || aperture_f <= 0.0 {
            return Err(VisionModelError::InvalidAperture { aperture_x100: 0 });
        }
        let arr = match profile.phase_detect() {
            PhaseDetectSpec::None => return Err(VisionModelError::PhaseDetectUnavailable),
            spec => spec
                .array()
                .ok_or(VisionModelError::PhaseDetectUnavailable)?,
        };
        let expected_w = usize::from(self.input.w);
        if left.len() != expected_w || right.len() != expected_w {
            let bad_len = if left.len() != expected_w {
                left.len()
            } else {
                right.len()
            };
            let actual_w = u16::try_from(bad_len.min(65_535)).unwrap_or(u16::MAX);
            return Err(VisionModelError::Afnn(AfnnError::InputShapeMismatch {
                tensor: self.input.tensor_index,
                eh: 1,
                ew: self.input.w,
                ec: self.input.c,
                ed: self.input.dtype as u8,
                ah: 1,
                aw: actual_w,
                ac: self.input.c,
                ad: self.input.dtype as u8,
            }));
        }
        let clipped_fraction = match self.input.dtype {
            TensorDtype::I8 => {
                let t0 = self.model.tensor(self.input.tensor_index)?;
                let r = t0.range();
                if arena.len() < r.end {
                    return Err(VisionModelError::Afnn(AfnnError::ArenaTooSmall {
                        needed: r.end,
                        actual: arena.len(),
                    }));
                }
                // Zero-allocation chunked delegation to `normalize_split_pupil_u16_to_i8`
                // so every strip length (1..=65_535) shares a single exact transfer curve.
                let clipped =
                    normalize_u16_pair_into_u8_as_i8(left, right, arr.adc_clip_u16, &mut arena[r])?;
                clipped as f64 / ((expected_w * 2) as f64)
            }
            TensorDtype::U16 => {
                let t0 = self.model.tensor(self.input.tensor_index)?;
                let in1 = self
                    .model
                    .input_shape(1)
                    .ok_or(VisionModelError::MissingInputTensor { ordinal: 1 })?;
                let t1 = self.model.tensor(in1.tensor_index)?;
                copy_u16_into_arena(arena, t0, left)?;
                copy_u16_into_arena(arena, t1, right)?;
                let clip = arr.adc_clip_u16.max(1);
                let c = left.iter().filter(|&&v| v >= clip).count()
                    + right.iter().filter(|&&v| v >= clip).count();
                c as f64 / ((expected_w * 2) as f64)
            }
            other => {
                return Err(VisionModelError::Afnn(AfnnError::InvalidTensorDtype(
                    other as u8,
                )));
            }
        };

        let _ = self.model.run_expert(arena, 0)?;
        let out_t = self.model.tensor(self.output.tensor_index)?;
        let (disp_q8, conf_q16) = read_output_head_i32(arena, out_t)?;
        let slope = profile
            .phase_detect()
            .phase_slope_um_per_px(aperture_f)
            .ok_or(VisionModelError::PhaseDetectUnavailable)?;
        let disp_px = (disp_q8 as f64) * (1.0 / 256.0);
        let defocus_um = disp_px * slope;
        let confidence = (f64::from(conf_q16) / 65_535.0).clamp(0.0, 1.0);
        let sigma_um = (slope.abs() * (0.04 + 0.35 * (1.0 - confidence))).max(0.5);
        let um_per_step = profile.nominal_um_per_step().max(1e-6);
        Ok(SplitPupilPred {
            disparity_q8: disp_q8,
            defocus_um,
            sigma_um,
            delta_steps: defocus_um / um_per_step,
            confidence,
            clipped_fraction,
        })
    }
}

fn normalize_u16_pair_into_u8_as_i8(
    left: &[u16],
    right: &[u16],
    adc_clip_u16: u16,
    dst_u8: &mut [u8],
) -> Result<usize, PreprocessError> {
    const CHUNK_PX: usize = 512;
    if adc_clip_u16 == 0 {
        return Err(PreprocessError::InvalidAdcClip { adc_clip_u16 });
    }
    if left.is_empty() {
        return Err(PreprocessError::InvalidDimensions {
            width: 0,
            height: 1,
        });
    }
    if left.len() != right.len() {
        return Err(PreprocessError::BufferLenMismatch {
            expected: left.len(),
            actual: right.len(),
        });
    }
    let expected = left
        .len()
        .checked_mul(2)
        .ok_or(PreprocessError::InvalidDimensions {
            width: left.len(),
            height: 2,
        })?;
    if dst_u8.len() != expected {
        return Err(PreprocessError::BufferLenMismatch {
            expected,
            actual: dst_u8.len(),
        });
    }
    let mut buf = [0i8; CHUNK_PX * 2];
    let mut clipped = 0usize;
    let mut off = 0usize;
    while off < left.len() {
        let n = (left.len() - off).min(CHUNK_PX);
        let slice = &mut buf[..n * 2];
        clipped += normalize_split_pupil_u16_to_i8(
            &left[off..off + n],
            &right[off..off + n],
            adc_clip_u16,
            slice,
        )?;
        for (d, &s) in dst_u8[off * 2..(off + n) * 2].iter_mut().zip(slice.iter()) {
            *d = s as u8;
        }
        off += n;
    }
    Ok(clipped)
}

// ============================================================================
// 2. DefocusNet — phase-free / hybrid depth-from-defocus over arbitrary LV dims
// ============================================================================

/// Physical depth-from-defocus estimate from [`DefocusNet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DefocusPred {
    /// Signed CoC-normalized defocus in `Q8` half-DoF units.
    pub defocus_dof_q8: i32,
    /// Image-plane defocus in `µm`, scaled by `aperture_f * profile.lens.coc_limit_um`.
    pub defocus_um: f64,
    /// Equivalent actuator step delta (`defocus_um / profile.nominal_um_per_step()`).
    pub delta_steps: f64,
    /// Normalized confidence in `[0.0, 1.0]`.
    pub confidence: f64,
}

/// Camera-agnostic single/two-frame depth-from-defocus model (works on all
/// profiles including [`PhaseDetectSpec::None`] contrast-only cameras and both
/// Bayer and X-Trans sensors via luminance/YCC patches).
pub struct DefocusNet<'a> {
    model: AfnnModel<'a>,
    input: InputShapeDesc,
    output: InputShapeDesc,
}

impl<'a> DefocusNet<'a> {
    pub fn for_profile(bytes: &'a [u8], profile: &CameraProfile) -> Result<Self, VisionModelError> {
        let model = AfnnModel::parse_for_profile(bytes, profile)?;
        model.check_slot(ModelSlot::DefocusNet)?;
        let (input, output) = require_io(&model)?;
        if input.dtype != TensorDtype::I8 {
            return Err(VisionModelError::Afnn(AfnnError::InvalidTensorDtype(
                input.dtype as u8,
            )));
        }
        Ok(Self {
            model,
            input,
            output,
        })
    }

    pub const fn input_shape(&self) -> InputShapeDesc {
        self.input
    }

    /// Evaluates a `(h, w, c)` `i8` defocus patch (e.g. `c = 1` single-frame luma,
    /// `c = 2` two-frame DfD pair, or `c = 3`/`6` YCbCr) and scales to `defocus_um`.
    pub fn infer_patch(
        &self,
        profile: &CameraProfile,
        aperture_f: f64,
        patch: TensorSliceI8<'_>,
        arena: &mut [u8],
    ) -> Result<DefocusPred, VisionModelError> {
        self.model.check_profile(profile)?;
        if !aperture_f.is_finite() || aperture_f <= 0.0 {
            return Err(VisionModelError::InvalidAperture { aperture_x100: 0 });
        }
        let t0 = self.model.validate_tensor_shape(
            self.input.tensor_index,
            patch.h,
            patch.w,
            patch.c,
            TensorDtype::I8,
        )?;
        copy_i8_into_arena(arena, t0, patch.data)?;
        let _ = self.model.run_expert(arena, 0)?;
        let out_t = self.model.tensor(self.output.tensor_index)?;
        let (dof_q8, conf_q16) = read_output_head_i32(arena, out_t)?;
        let half_dof_um = profile.lens.critical_half_dof_um(aperture_f);
        let defocus_um = (dof_q8 as f64) * (1.0 / 256.0) * half_dof_um;
        let um_per_step = profile.nominal_um_per_step().max(1e-6);
        Ok(DefocusPred {
            defocus_dof_q8: dof_q8,
            defocus_um,
            delta_steps: defocus_um / um_per_step,
            confidence: (f64::from(conf_q16) / 65_535.0).clamp(0.0, 1.0),
        })
    }
}

// ============================================================================
// 3. SceneNet — async live-view scene/illumination/subject-prior encoder
// ============================================================================

/// Camera-agnostic live-view scene prior emitted by [`SceneNet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScenePrior {
    /// Subject distance/defocus prior in `µm` relative to current focus.
    pub defocus_prior_um: f64,
    /// Confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Active expert executed (`0` for dense `SceneNet`).
    pub active_expert: u16,
}

/// Camera-agnostic live-view scene & defocus-prior model accepting arbitrary
/// container-declared `(h, w, c)` luma/YCbCr dimensions (Bayer or X-Trans LV).
pub struct SceneNet<'a> {
    model: AfnnModel<'a>,
    input: InputShapeDesc,
    output: InputShapeDesc,
}

impl<'a> SceneNet<'a> {
    pub fn for_profile(bytes: &'a [u8], profile: &CameraProfile) -> Result<Self, VisionModelError> {
        let model = AfnnModel::parse_for_profile(bytes, profile)?;
        model.check_slot(ModelSlot::SceneNet)?;
        let (input, output) = require_io(&model)?;
        if input.dtype != TensorDtype::I8 {
            return Err(VisionModelError::Afnn(AfnnError::InvalidTensorDtype(
                input.dtype as u8,
            )));
        }
        Ok(Self {
            model,
            input,
            output,
        })
    }

    pub const fn input_shape(&self) -> InputShapeDesc {
        self.input
    }

    /// Runs `SceneNet` on an unsigned live-view luma (`c = 1`) or YCbCr (`c = 3`)
    /// frame matching the container's declared `(h, w, c)` shape.
    pub fn infer_live_view_u8(
        &self,
        profile: &CameraProfile,
        aperture_f: f64,
        lv: FrameSliceU8<'_>,
        arena: &mut [u8],
    ) -> Result<ScenePrior, VisionModelError> {
        self.model.check_profile(profile)?;
        if !aperture_f.is_finite() || aperture_f <= 0.0 {
            return Err(VisionModelError::InvalidAperture { aperture_x100: 0 });
        }
        let t0 = self.model.validate_tensor_shape(
            self.input.tensor_index,
            lv.h,
            lv.w,
            lv.c,
            TensorDtype::I8,
        )?;
        let r = t0.range();
        if arena.len() < r.end {
            return Err(VisionModelError::Afnn(AfnnError::ArenaTooSmall {
                needed: r.end,
                actual: arena.len(),
            }));
        }
        if lv.data.len() != r.len() {
            return Err(VisionModelError::Preprocess(
                PreprocessError::BufferLenMismatch {
                    expected: r.len(),
                    actual: lv.data.len(),
                },
            ));
        }
        for (d, &s) in arena[r].iter_mut().zip(lv.data.iter()) {
            *d = ((i16::from(s) - 128) as i8) as u8;
        }
        let rep = self.model.run_expert(arena, 0)?;
        let out_t = self.model.tensor(self.output.tensor_index)?;
        let (dof_q8, conf_q16) = read_output_head_i32(arena, out_t)?;
        let half_dof_um = profile.lens.critical_half_dof_um(aperture_f);
        Ok(ScenePrior {
            defocus_prior_um: (dof_q8 as f64) * (1.0 / 256.0) * half_dof_um,
            confidence: (f64::from(conf_q16) / 65_535.0).clamp(0.0, 1.0),
            active_expert: rep.active_expert,
        })
    }

    /// Letterboxes an arbitrary `(src_w, src_h)` sRGB live-view image (any aspect
    /// ratio, Bayer or X-Trans) into the model's `(h, w, 3)` YCbCr `i8` input
    /// using caller-provided `lv_scratch_i8` (`h * w * 3` bytes, zero heap).
    pub fn infer_rgb_letterbox(
        &self,
        profile: &CameraProfile,
        aperture_f: f64,
        rgb: FrameSliceU8<'_>,
        lv_scratch_i8: &mut [i8],
        arena: &mut [u8],
    ) -> Result<ScenePrior, VisionModelError> {
        self.model.check_profile(profile)?;
        if !aperture_f.is_finite() || aperture_f <= 0.0 {
            return Err(VisionModelError::InvalidAperture { aperture_x100: 0 });
        }
        if rgb.c != 3 {
            return Err(VisionModelError::Preprocess(
                PreprocessError::InvalidDimensions {
                    width: usize::from(rgb.w),
                    height: usize::from(rgb.h),
                },
            ));
        }
        let t0 = self.model.validate_tensor_shape(
            self.input.tensor_index,
            self.input.h,
            self.input.w,
            3,
            TensorDtype::I8,
        )?;
        let _ = letterbox_rgb_to_ycbcr_i8_sized(
            rgb.data,
            usize::from(rgb.w),
            usize::from(rgb.h),
            usize::from(self.input.w),
            usize::from(self.input.h),
            lv_scratch_i8,
        )?;
        copy_i8_into_arena(arena, t0, lv_scratch_i8)?;
        let rep = self.model.run_expert(arena, 0)?;
        let out_t = self.model.tensor(self.output.tensor_index)?;
        let (dof_q8, conf_q16) = read_output_head_i32(arena, out_t)?;
        Ok(ScenePrior {
            defocus_prior_um: (dof_q8 as f64)
                * (1.0 / 256.0)
                * profile.lens.critical_half_dof_um(aperture_f),
            confidence: (f64::from(conf_q16) / 65_535.0).clamp(0.0, 1.0),
            active_expert: rep.active_expert,
        })
    }
}

// ============================================================================
// 4. SubjectHeadNet — camera-agnostic subject/person/head/eye detector
// ============================================================================

/// Subject anchor output from [`SubjectHeadNet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubjectHeadPred {
    /// Normalized `[0, 65535]` (`Q16`) anchor X in source sensor coordinates.
    pub anchor_x_q16: u16,
    /// Normalized `[0, 65535]` (`Q16`) anchor Y in source sensor coordinates.
    pub anchor_y_q16: u16,
    /// Confidence in `[0, 65535]` (`Q16`).
    pub score_q16: u16,
    /// Number of valid decoded detections.
    pub num_detections: u8,
}

/// Camera-agnostic subject/head detector supporting both the compact `q7x8`
/// `PersonHead-Nano` weights (letterboxed from any profile LV aspect ratio) and
/// arbitrary-resolution [`ModelSlot::SubjectHeadNet`] `AFNN` containers.
pub enum SubjectHeadNet<'a> {
    PersonHeadNano(ValidatedWeights<'a>),
    Afnn {
        model: AfnnModel<'a>,
        input: InputShapeDesc,
        output: InputShapeDesc,
    },
}

impl<'a> SubjectHeadNet<'a> {
    /// Wraps validated `PersonHead-Nano` weights for any [`CameraProfile`].
    pub const fn from_person_head(weights: ValidatedWeights<'a>) -> Self {
        Self::PersonHeadNano(weights)
    }

    /// Loads a [`ModelSlot::SubjectHeadNet`] `AFNN` v1 container for `profile`.
    pub fn from_afnn(bytes: &'a [u8], profile: &CameraProfile) -> Result<Self, VisionModelError> {
        let model = AfnnModel::parse_for_profile(bytes, profile)?;
        model.check_slot(ModelSlot::SubjectHeadNet)?;
        let (input, output) = require_io(&model)?;
        if input.dtype != TensorDtype::I8 {
            return Err(VisionModelError::Afnn(AfnnError::InvalidTensorDtype(
                input.dtype as u8,
            )));
        }
        Ok(Self::Afnn {
            model,
            input,
            output,
        })
    }

    /// Runs `PersonHead-Nano` on an arbitrary `(src_w, src_h)` sRGB live-view
    /// frame (4:3, 3:2, 16:9, or 1:1) and returns full decoded targets in
    /// normalized sensor coordinates.
    pub fn detect_rgb(
        weights: ValidatedWeights<'_>,
        rgb: FrameSliceU8<'_>,
        cfg: DecodeConfig,
        arena: &mut PersonHeadArena,
    ) -> Result<DecodeResult, VisionModelError> {
        if rgb.c != 3 {
            return Err(VisionModelError::Preprocess(
                PreprocessError::InvalidDimensions {
                    width: usize::from(rgb.w),
                    height: usize::from(rgb.h),
                },
            ));
        }
        let mut input = [0i8; person_head::INPUT_BYTES];
        let lb = letterbox_rgb_to_ycbcr_i8(
            rgb.data,
            usize::from(rgb.w),
            usize::from(rgb.h),
            &mut input,
        )?;
        let mut heads = HeadOutputs::new();
        person_head::forward(weights, &input, arena, &mut heads);
        Ok(decode(&heads, lb, cfg))
    }

    /// Evaluates an [`SubjectHeadNet::Afnn`] container on a `(h, w, c)` `i8` frame.
    pub fn infer_afnn_i8(
        &self,
        profile: &CameraProfile,
        frame: TensorSliceI8<'_>,
        arena: &mut [u8],
    ) -> Result<SubjectHeadPred, VisionModelError> {
        match self {
            Self::Afnn {
                model,
                input,
                output,
            } => {
                model.check_profile(profile)?;
                let t0 = model.validate_tensor_shape(
                    input.tensor_index,
                    frame.h,
                    frame.w,
                    frame.c,
                    TensorDtype::I8,
                )?;
                copy_i8_into_arena(arena, t0, frame.data)?;
                let _ = model.run_expert(arena, 0)?;
                let out_t = model.tensor(output.tensor_index)?;
                let (xy_packed, score_q16) = read_output_head_i32(arena, out_t)?;
                let ux = (xy_packed & 0xFFFF) as u16;
                let uy = ((xy_packed >> 16) & 0xFFFF) as u16;
                Ok(SubjectHeadPred {
                    anchor_x_q16: ux,
                    anchor_y_q16: uy,
                    score_q16,
                    num_detections: u8::from(score_q16 > 0),
                })
            }
            Self::PersonHeadNano(_) => Err(VisionModelError::Afnn(AfnnError::ModelSlotMismatch {
                expected: ModelSlot::SubjectHeadNet as u8,
                actual: 0xFF,
            })),
        }
    }
}

// ============================================================================
// 5. FocusMoE — routed 1-of-K sparse mixture-of-experts specialist bank
// ============================================================================

/// Routed `1`-of-`K` focus specialist output from [`FocusMoE`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FocusMoEPred {
    /// Physical image-plane defocus estimate in `µm`.
    pub defocus_um: f64,
    /// Equivalent actuator step delta for `profile`.
    pub delta_steps: f64,
    /// Normalized confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Execution telemetry (`active_expert`, `top2_experts`, `layers_executed`).
    pub report: RunReport,
}

/// Camera-agnostic `1`-of-`K` Sparse-MoE autofocus model bank (regime routing
/// across low-light, macro, backlit/specular, periodic, portrait, and tracking
/// experts under `profile.compute().ram_cap_bytes`).
pub struct FocusMoE<'a> {
    model: AfnnModel<'a>,
    input: InputShapeDesc,
    output: InputShapeDesc,
}

impl<'a> FocusMoE<'a> {
    pub fn for_profile(bytes: &'a [u8], profile: &CameraProfile) -> Result<Self, VisionModelError> {
        let model = AfnnModel::parse_for_profile(bytes, profile)?;
        model.check_slot(ModelSlot::FocusMoE)?;
        let (input, output) = require_io(&model)?;
        if input.dtype != TensorDtype::I8 {
            return Err(VisionModelError::Afnn(AfnnError::InvalidTensorDtype(
                input.dtype as u8,
            )));
        }
        Ok(Self {
            model,
            input,
            output,
        })
    }

    pub const fn num_experts(&self) -> u16 {
        self.model.header().num_experts
    }

    pub const fn input_shape(&self) -> InputShapeDesc {
        self.input
    }

    /// Routes `router_feat` through the embedded `U5a` `1`-of-`K` router (with
    /// hysteresis against `prev_expert`) and runs the winning expert on `input`.
    pub fn infer_routed(
        &self,
        profile: &CameraProfile,
        aperture_f: f64,
        router_feat: &[i8],
        prev_expert: Option<u16>,
        input: TensorSliceI8<'_>,
        arena: &mut [u8],
    ) -> Result<FocusMoEPred, VisionModelError> {
        self.model.check_profile(profile)?;
        if !aperture_f.is_finite() || aperture_f <= 0.0 {
            return Err(VisionModelError::InvalidAperture { aperture_x100: 0 });
        }
        let t0 = self.model.validate_tensor_shape(
            self.input.tensor_index,
            input.h,
            input.w,
            input.c,
            TensorDtype::I8,
        )?;
        copy_i8_into_arena(arena, t0, input.data)?;
        let report = if self.model.header().has_moe_router() {
            self.model.run_routed(arena, router_feat, prev_expert)?
        } else {
            self.model.run_expert(arena, 0)?
        };
        let out_t = self.model.tensor(self.output.tensor_index)?;
        let (dof_q8, conf_q16) = read_output_head_i32(arena, out_t)?;
        let defocus_um =
            (dof_q8 as f64) * (1.0 / 256.0) * profile.lens.critical_half_dof_um(aperture_f);
        let um_per_step = profile.nominal_um_per_step().max(1e-6);
        Ok(FocusMoEPred {
            defocus_um,
            delta_steps: defocus_um / um_per_step,
            confidence: (f64::from(conf_q16) / 65_535.0).clamp(0.0, 1.0),
            report,
        })
    }
}
