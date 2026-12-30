//! Typed harnesses for verified stock ARM32 + VFPv4 + NEON AF, lens, and
//! runtime model-ID routines in Ricoh GR III `v2.21`, GR IIIx `v1.71`, and
//! GR IV `v1.21` `A7RTOS`, plus runtime config helpers for the compiled
//! freestanding C++17 code caves in `gr-fw-hooks`.

use gr_fw_hooks::{
    gr4_v121::{GR4_ZAF_CONF_CFG_VA, GR4_ZAF_CONF_TEL_VA},
    SwFocusLimiterConfig, SwFocusLimiterTelemetry, ZafConfConfig, ZafConfTelemetry,
    SW_FOCUS_LIMITER_CFG_VA, SW_FOCUS_LIMITER_TEL_VA, ZAF_CONF_CFG_VA, ZAF_CONF_TEL_VA,
};
use serde::{Deserialize, Serialize};

use crate::error::EmuError;
use crate::firmware::{AddrRange, FirmwareModel, ProjectId};
use crate::harness::{CallSpec, RtosHarness, StubAction};

// ---- Verified GR III v2.21 & GR IIIx v1.71 A7RTOS virtual addresses --------
pub const GR3_ZAF_CONTRAST_FIRST_DIFF_VA: u32 = 0x533e_aa54;
pub const GR3_ZAF_CALC_SAD_AND_SSD_VA: u32 = 0x533e_ac00;
pub const GR3_ZAF_SHIFTED_LR_CONTRAST_VA: u32 = 0x5341_bba4;
pub const GR3_ZAF_SCALE_CONTRAST_THRESH_VA: u32 = 0x5341_ccc4;
pub const GR3_ZAF_SELECT_BETTER_CAND_VA: u32 = 0x5341_d7b8;
pub const GR3_CAF_REFINE_PEAK_INDEX_VA: u32 = 0x5340_e4ac;
pub const GR3_CAF_PROJ_GET_DETECT_PARAM_VA: u32 = 0x5341_b5d8;
pub const GR3_CAF_PROJ_GET_SCAN_PARAM_VA: u32 = 0x5341_b69c;
pub const GR3_AF_OTHER_GET_FOCUS_LIMIT_VA: u32 = 0x533f_136c;
pub const GR3_CAF_UPDATE_FOCUS_LIMIT_VA: u32 = 0x533f_4a50;
pub const GR3_COMM_PROP_GET_FOCAL_MM_VA: u32 = 0x5355_64f4;
pub const GR3_COMM_PROP_IS_GR3X_FOCAL_VA: u32 = 0x5355_6570;
pub const GR3_SYS_CONFIG_SETUP_PROJECT_VA: u32 = 0x536b_7718;
pub const GR3_SYS_CONFIG_GET_PROJECT_VA: u32 = 0x536b_7ac4;
pub const GR3_FOCUS_GET_HP_COARSE_PPS_VA: u32 = 0x5370_0660;
pub const GR3_FOCUS_GET_HP_FINE_PPS_VA: u32 = 0x5370_07a0;
pub const GR3_FOCUS_GET_HP_DRIVE_TABLE_VA: u32 = 0x5370_07e8;
pub const GR3_FOCUS_GET_HP_BACKOFF_PULSES_VA: u32 = 0x5370_0820;

// GR3/3x RTOS/singleton boundary stubs and initialized global addresses.
const GR3_STUB_CAF_GET_CTX_VA: u32 = 0x533e_b33c;
const GR3_STUB_AF_GET_FOCUS_MODE_VA: u32 = 0x533f_1cc8;
const GR3_STUB_GET_COMM_MGR_VA: u32 = 0x5352_879c;
const GR3_STUB_GET_PROJECT_ID_VA: u32 = 0x5354_a68c;
const GR3_STUB_GET_BOARD_VER_VA: u32 = 0x5354_a868;
const GR3_STUB_PF_SYS_ACCESS_VA: u32 = 0x5356_52a4;
const GR3_STUB_DEBUG_LOG_VA: u32 = 0x536b_b94c;
const GR3_STUB_ASSERT_CHECK_VA: u32 = 0x536b_d594;
const GR3_STUB_CAF_VFN_NOTIFY_LIMIT_VA: u32 = 0x5354_1324; // stock `mov r0, #1; bx lr`
const GR3_DATA_PROJECT_TYPE_VA: u32 = 0x5501_8d38;
const GR3_BSS_BOARD_VERSION_VA: u32 = 0x5536_d320;

// ---- Verified GR IV v1.21 A7RTOS virtual addresses -------------------------
pub const GR4_ZAF_CONTRAST_FIRST_DIFF_VA: u32 = 0x5360_b584;
pub const GR4_ZAF_CALC_SAD_AND_SSD_VA: u32 = 0x5360_b750;
pub const GR4_ZAF_EVAL_CONTRAST_GATE_VA: u32 = 0x5363_4228;
pub const GR4_ZAF_SELECT_BETTER_CAND_VA: u32 = 0x5363_4c3c;
pub const GR4_ZAF_PHASE_TO_DEFOCUS_UM_VA: u32 = 0x5363_6690;

/// Output of `ZafCorrelationBase::CalcSadAndSsd` (GR3/3x `0x533eac00`, GR4 `0x5360b750`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZafSadSsdOutput {
    pub sad: u32,
    pub ssd: u32,
    pub instructions: u64,
}

/// Executes stock ARMv7 NEON 16-bit L/R PDAF phase-correlation SAD + SSD on
/// GR III `v2.21`, GR IIIx `v1.71`, or GR IV `v1.21`.
pub fn exec_zaf_calc_sad_and_ssd(
    harness: &mut RtosHarness,
    left: &[u16],
    right: &[u16],
) -> Result<ZafSadSsdOutput, EmuError> {
    assert_eq!(left.len(), right.len(), "L/R waveform lengths must match");
    let model = require_model(harness)?;
    let entry_va = match model {
        FirmwareModel::Gr3V221 | FirmwareModel::Gr3xV171 => {
            assert!(!left.is_empty(), "GR3 CalcSadAndSsd requires count >= 1");
            GR3_ZAF_CALC_SAD_AND_SSD_VA
        }
        FirmwareModel::Gr4V121 => GR4_ZAF_CALC_SAD_AND_SSD_VA,
    };

    harness.reset_scratch()?;
    let self_buf = harness.alloc_scratch(16, 8)?;
    let left_buf = harness.alloc_u16_waveform(left)?;
    let right_buf = harness.alloc_u16_waveform(right)?;
    let out_buf = harness.alloc_scratch(8, 8)?;
    let out_sad_va = out_buf.start;
    let out_ssd_va = out_buf.start + 4;

    let spec = CallSpec::new(
        entry_va,
        [
            self_buf.start,
            left_buf.start,
            right_buf.start,
            left.len() as u32,
        ],
    )
    .with_stack_args(vec![out_sad_va, out_ssd_va])
    .with_allowed_writes(vec![out_buf]);

    let outcome = harness.call(&spec)?;
    Ok(ZafSadSsdOutput {
        sad: harness.read_u32(out_sad_va)?,
        ssd: harness.read_u32(out_ssd_va)?,
        instructions: outcome.instructions_executed,
    })
}

/// Output of a symmetric integer-lag sweep `d in [-max_lag, +max_lag]` executed
/// via stock ARMv7 NEON `ZafCorrelationBase::CalcSadAndSsd`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZafSadSsdSweepOutput {
    pub sad_curve: Vec<u32>,
    pub ssd_curve: Vec<u32>,
    pub total_instructions: u64,
    pub calls: u32,
}

/// Executes stock ARMv7 NEON `ZafCorrelationBase::CalcSadAndSsd` across all
/// `2 * max_lag + 1` symmetric integer shifts `d in [-max_lag, +max_lag]`,
/// comparing `left_strip[half_lag - d_l .. +window_len]` against
/// `right_strip[half_lag + d_r .. +window_len]` (`d_l = d.div_euclid(2)`,
/// `d_r = d - d_l`, `half_lag = max_lag.div_ceil(2)`).
pub fn exec_zaf_calc_sad_and_ssd_sweep(
    harness: &mut RtosHarness,
    left_strip: &[u16],
    right_strip: &[u16],
    window_len: usize,
    max_lag: usize,
) -> Result<ZafSadSsdSweepOutput, EmuError> {
    let half_lag = max_lag.div_ceil(2);
    assert_eq!(left_strip.len(), right_strip.len());
    assert!(window_len >= 1);
    assert!(left_strip.len() >= window_len + 2 * half_lag);

    let model = require_model(harness)?;
    let entry_va = match model {
        FirmwareModel::Gr3V221 | FirmwareModel::Gr3xV171 => GR3_ZAF_CALC_SAD_AND_SSD_VA,
        FirmwareModel::Gr4V121 => GR4_ZAF_CALC_SAD_AND_SSD_VA,
    };

    harness.reset_scratch()?;
    let self_buf = harness.alloc_scratch(16, 8)?;
    let left_buf = harness.alloc_u16_waveform(left_strip)?;
    let right_buf = harness.alloc_u16_waveform(right_strip)?;
    let out_buf = harness.alloc_scratch(8, 8)?;
    let out_sad_va = out_buf.start;
    let out_ssd_va = out_buf.start + 4;

    let n_lags = 2 * max_lag + 1;
    let d_max = max_lag as isize;
    let mut sad_curve = Vec::with_capacity(n_lags);
    let mut ssd_curve = Vec::with_capacity(n_lags);
    let mut total_instructions = 0u64;

    let mut spec = CallSpec::new(entry_va, [self_buf.start, 0, 0, window_len as u32])
        .with_stack_args(vec![out_sad_va, out_ssd_va])
        .with_allowed_writes(vec![out_buf]);

    for d in -d_max..=d_max {
        let d_l = d.div_euclid(2);
        let d_r = d - d_l;
        let ls = (half_lag as isize - d_l) as u32;
        let rs = (half_lag as isize + d_r) as u32;
        spec.args[1] = left_buf.start + 2 * ls;
        spec.args[2] = right_buf.start + 2 * rs;
        let outcome = harness.call(&spec)?;
        sad_curve.push(harness.read_u32(out_sad_va)?);
        ssd_curve.push(harness.read_u32(out_ssd_va)?);
        total_instructions += outcome.instructions_executed;
    }

    Ok(ZafSadSsdSweepOutput {
        sad_curve,
        ssd_curve,
        total_instructions,
        calls: n_lags as u32,
    })
}

/// Exact mathematical oracle for `ZafCorrelationBase::CalcSadAndSsd`.
pub fn reference_sad_and_ssd(left: &[u16], right: &[u16]) -> (u32, u32) {
    let mut sad = 0u32;
    let mut ssd = 0u32;
    for (&l, &r) in left.iter().zip(right.iter()) {
        let d = u32::from(l.abs_diff(r));
        sad = sad.wrapping_add(d);
        ssd = ssd.wrapping_add(d.wrapping_mul(d));
    }
    (sad, ssd)
}

/// Output of GR III/IIIx `ZafContrast::CalcShiftedLrContrast` (`0x5341bba4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gr3ShiftedContrastOutput {
    pub left_contrast: u32,
    pub right_contrast: u32,
    pub mean_contrast: u32,
    pub instructions: u64,
}

/// Executes GR III `v2.21` / GR IIIx `v1.71` `ZafContrast::CalcShiftedLrContrast`
/// (`0x5341bba4`, calling NEON `ZafContrastBase::CalcFirstDiff` `0x533eaa54` for
/// L and R channels; R call at `0x5341bc0c` is hookable by `zaf_conf_neon_mlp.cpp`).
pub fn exec_gr3_zaf_shifted_lr_contrast(
    harness: &mut RtosHarness,
    left: &[u16],
    right: &[u16],
    shift: i16,
    allow_zaf_telemetry_write: bool,
) -> Result<Gr3ShiftedContrastOutput, EmuError> {
    assert_eq!(left.len(), right.len());
    assert!(left.len() > shift.unsigned_abs() as usize + 1);
    harness.reset_scratch()?;
    let self_buf = harness.alloc_scratch(32, 8)?;
    let left_buf = harness.alloc_u16_waveform(left)?;
    let right_buf = harness.alloc_u16_waveform(right)?;
    let out_buf = harness.alloc_scratch(12, 8)?;

    let mut allowed = vec![out_buf];
    if allow_zaf_telemetry_write {
        allowed.push(zaf_conf_tel_range());
    }

    let spec = CallSpec::new(
        GR3_ZAF_SHIFTED_LR_CONTRAST_VA,
        [
            self_buf.start,
            left_buf.start,
            right_buf.start,
            left.len() as u32,
        ],
    )
    .with_stack_args(vec![(i32::from(shift)) as u32, out_buf.start])
    .with_allowed_writes(allowed);

    let outcome = harness.call(&spec)?;
    Ok(Gr3ShiftedContrastOutput {
        left_contrast: harness.read_u32(out_buf.start)?,
        right_contrast: harness.read_u32(out_buf.start + 4)?,
        mean_contrast: harness.read_u32(out_buf.start + 8)?,
        instructions: outcome.instructions_executed,
    })
}

/// Output of GR IV `v1.21` `ZafContrast::EvaluateContrastGate` (`0x53634228`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gr4ContrastGateOutput {
    pub gate_passed: bool,
    pub threshold: u16,
    pub left_contrast: u32,
    pub right_contrast: u32,
    pub left_flag: bool,
    pub right_flag: bool,
    pub latched_gate: bool,
    pub instructions: u64,
}

/// Executes GR IV `v1.21` `ZafContrast::EvaluateContrastGate` (`0x53634228`),
/// invoking stock `__aeabi_uidiv` (`0x53154aa4`) against `.rodata` threshold
/// tables (`480 / 69` @ `0x53ee3100`/`0x53ee3150`) and stock NEON
/// `ZafContrastBase::CalcFirstDiff` (`0x5360b584`) for L and R channels.
pub fn exec_gr4_zaf_contrast_gate(
    harness: &mut RtosHarness,
    mode_index: u8,
    left: &[u16],
    right: &[u16],
    allow_zaf_telemetry_write: bool,
) -> Result<Gr4ContrastGateOutput, EmuError> {
    assert_eq!(left.len(), right.len());
    assert!(left.len() >= 2);
    harness.reset_scratch()?;
    let self_buf = harness.alloc_scratch(32, 8)?;
    harness.write_u8(self_buf.start + 0x04, mode_index)?;
    let left_buf = harness.alloc_u16_waveform(left)?;
    let right_buf = harness.alloc_u16_waveform(right)?;

    let mut allowed = vec![AddrRange::new(self_buf.start + 0x08, self_buf.start + 0x18)];
    if allow_zaf_telemetry_write {
        allowed.push(gr4_zaf_conf_tel_range());
    }

    let spec = CallSpec::new(
        GR4_ZAF_EVAL_CONTRAST_GATE_VA,
        [
            self_buf.start,
            left_buf.start,
            right_buf.start,
            left.len() as u32,
        ],
    )
    .with_allowed_writes(allowed);

    let outcome = harness.call(&spec)?;
    Ok(Gr4ContrastGateOutput {
        gate_passed: outcome.r0 != 0,
        threshold: harness.read_u16(self_buf.start + 0x08)?,
        left_contrast: harness.read_u32(self_buf.start + 0x0c)?,
        right_contrast: harness.read_u32(self_buf.start + 0x10)?,
        left_flag: harness.read_u8(self_buf.start + 0x14)? != 0,
        right_flag: harness.read_u8(self_buf.start + 0x15)? != 0,
        latched_gate: harness.read_u8(self_buf.start + 0x16)? != 0,
        instructions: outcome.instructions_executed,
    })
}

/// Exact first-difference contrast `sum_{i=0}^{n-2} |w[i] - w[i+1]|`.
pub fn reference_first_diff(samples: &[u16]) -> u32 {
    samples
        .windows(2)
        .map(|w| u32::from(w[0].abs_diff(w[1])))
        .sum()
}

/// Input to `ZafCorrelation::SelectBetterCandidate` (GR3/3x `0x5341d7b8`, GR4 `0x53634c3c`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZafCandidateInput {
    pub has_existing_best: bool,
    pub best_sad: u32,
    pub best_contrast: u32,
    pub best_tag: u32,
    pub cand_sad: u32,
    pub cand_contrast: u32,
    pub cand_tag: u32,
}

/// Output of `ZafCorrelation::SelectBetterCandidate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZafCandidateOutput {
    pub replaced: bool,
    pub has_best: bool,
    pub selected_sad: u32,
    pub selected_contrast: u32,
    pub selected_tag: u32,
    pub instructions: u64,
    pub write_count: usize,
}

/// Executes stock `ZafCorrelation::SelectBetterCandidate` on GR III `v2.21`,
/// GR IIIx `v1.71` (`0x5341d7b8`), or GR IV `v1.21` (`0x53634c3c`).
pub fn exec_zaf_select_better_candidate(
    harness: &mut RtosHarness,
    input: ZafCandidateInput,
) -> Result<ZafCandidateOutput, EmuError> {
    let model = require_model(harness)?;
    harness.reset_scratch()?;

    let (entry_va, has_off, tag_off, contrast_off, sad_off, sad_arg_off, obj_size) = match model {
        FirmwareModel::Gr3V221 | FirmwareModel::Gr3xV171 => (
            GR3_ZAF_SELECT_BETTER_CAND_VA,
            0x1d,
            0x1a8,
            0x1d0,
            0x1e4,
            0x10,
            0x200,
        ),
        FirmwareModel::Gr4V121 => (
            GR4_ZAF_SELECT_BETTER_CAND_VA,
            0x13,
            0x11c,
            0x144,
            0x150,
            0x08,
            0x170,
        ),
    };

    let obj = harness.alloc_scratch(obj_size, 8)?;
    harness.write_u8(obj.start + has_off, u8::from(input.has_existing_best))?;
    harness.write_u32(obj.start + tag_off, input.best_tag)?;
    harness.write_u32(obj.start + contrast_off, input.best_contrast)?;
    harness.write_u32(obj.start + sad_off, input.best_sad)?;

    let cand_a = harness.alloc_scratch(16, 8)?;
    let cand_b = harness.alloc_scratch(16, 8)?;
    let cand_c = harness.alloc_scratch(12, 8)?;
    let cand_d = harness.alloc_scratch(24, 8)?;
    harness.write_u32(cand_a.start, input.cand_tag)?;
    harness.write_u32(cand_c.start + 0x08, input.cand_contrast)?;
    harness.write_u32(cand_d.start + sad_arg_off, input.cand_sad)?;

    let spec = CallSpec::new(
        entry_va,
        [obj.start, cand_a.start, cand_b.start, cand_c.start],
    )
    .with_stack_args(vec![cand_d.start])
    .with_allowed_writes(vec![obj]);

    let outcome = harness.call(&spec)?;
    let selected_tag = harness.read_u32(obj.start + tag_off)?;
    Ok(ZafCandidateOutput {
        replaced: !outcome.non_stack_writes.is_empty(),
        has_best: harness.read_u8(obj.start + has_off)? != 0,
        selected_sad: harness.read_u32(obj.start + sad_off)?,
        selected_contrast: harness.read_u32(obj.start + contrast_off)?,
        selected_tag,
        instructions: outcome.instructions_executed,
        write_count: outcome.non_stack_writes.len(),
    })
}

/// Executes GR III/IIIx `ZafCorrelation::ScaleContrastThreshold` (`0x5341ccc4`),
/// reading base thresholds from `.rodata` `0x53c1fe98` and scaling by `0.6x`
/// (`af_mode=0`), `1x` (`1/2`), `2x` (`3`), or `3x` (`4`).
pub fn exec_gr3_zaf_scale_contrast_threshold(
    harness: &mut RtosHarness,
    af_mode: u8,
    sensitivity_index: u8,
) -> Result<(u16, u64), EmuError> {
    harness.reset_scratch()?;
    let obj = harness.alloc_scratch(0x200, 8)?;
    let op_acc = harness.alloc_scratch(0x220, 8)?;
    let op_cfg = harness.alloc_scratch(0x40, 8)?;
    harness.write_u32(obj.start + 0x0c, op_acc.start)?;
    harness.write_u32(obj.start + 0x10, op_cfg.start)?;
    harness.write_u8(op_acc.start + 0x214, sensitivity_index)?;
    harness.write_u8(op_cfg.start + 0x29, af_mode)?;

    let out_slot = AddrRange::new(obj.start + 0x1ee, obj.start + 0x1f0);
    let spec = CallSpec::new(GR3_ZAF_SCALE_CONTRAST_THRESH_VA, [obj.start, 0, 0, 0])
        .with_allowed_writes(vec![out_slot]);
    let outcome = harness.call(&spec)?;
    Ok((
        harness.read_u16(obj.start + 0x1ee)?,
        outcome.instructions_executed,
    ))
}

/// Executes GR IV `v1.21` VFPv4 cubic polynomial `ZafDefocus::PhaseToDefocusUm`
/// (`0x53636690`), evaluating `x * (c0 + c1*x + c2*x^2)` for `x = phase_px *
/// pitch_scale` from `.rodata` `0x53ee2258` with symmetric half-away-from-zero
/// rounding and `[-65535, +65535]` saturation (zero memory writes).
pub fn exec_gr4_zaf_phase_to_defocus_um(
    harness: &mut RtosHarness,
    phase_px: i32,
    pitch_scale: f32,
    group_index: u8,
    sub_band: u8,
) -> Result<(i32, u64), EmuError> {
    harness.reset_scratch()?;
    let obj = harness.alloc_scratch(16, 8)?;
    let sensor_info = harness.alloc_scratch(0x80, 8)?;
    harness.write_u32(obj.start + 0x04, sensor_info.start)?;
    harness.write_u8(obj.start + 0x08, group_index)?;
    harness.write_u8(sensor_info.start + 0x55, sub_band & 1)?;
    harness.write_f32(sensor_info.start + 120, pitch_scale)?;

    let spec = CallSpec::new(
        GR4_ZAF_PHASE_TO_DEFOCUS_UM_VA,
        [obj.start, phase_px as u32, 0, 0],
    );
    let outcome = harness.call(&spec)?;
    Ok((outcome.r0_i32(), outcome.instructions_executed))
}

/// Executes GR III/IIIx VFPv4 `CafDetection::RefinePeakIndex` (`0x5340e4ac`) on
/// a single-precision CDAF focus-value curve (zero memory writes).
pub fn exec_gr3_caf_refine_peak_index(
    harness: &mut RtosHarness,
    fv_curve: &[f32],
    candidate_index: u32,
) -> Result<(u32, u64), EmuError> {
    assert!((candidate_index as usize) < fv_curve.len());
    harness.reset_scratch()?;
    let mut curve_bytes = Vec::with_capacity(fv_curve.len() * 4);
    for &v in fv_curve {
        curve_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let curve_buf = harness.alloc_scratch_init(&curve_bytes, 8)?;
    let obj = harness.alloc_scratch(0x20, 8)?;
    harness.write_u32(obj.start + 0x04, curve_buf.start)?;
    harness.write_u32(obj.start + 0x10, candidate_index)?;

    let spec = CallSpec::new(GR3_CAF_REFINE_PEAK_INDEX_VA, [obj.start, 0, 0, 0]);
    let outcome = harness.call(&spec)?;
    Ok((outcome.r0, outcome.instructions_executed))
}

/// Output of GR III/IIIx `CafProjectDependData` parameter lookup (`0x5341b5d8` / `0x5341b69c`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CafProjectParams {
    pub detect_param: u32,
    pub scan_param: u32,
    pub total_instructions: u64,
}

fn with_scoped_stubs<T, F>(
    harness: &mut RtosHarness,
    stubs: &[(u32, &'static str, StubAction)],
    f: F,
) -> Result<T, EmuError>
where
    F: FnOnce(&mut RtosHarness) -> Result<T, EmuError>,
{
    for (va, name, action) in stubs {
        harness.register_stub(*va, *name, action.clone());
    }
    let res = f(harness);
    for (va, _, _) in stubs {
        harness.remove_stub(*va);
    }
    res
}

/// Executes GR III/IIIx `CafProjectDependData::GetDetectParam` (`0x5341b5d8`)
/// and `GetScanParam` (`0x5341b69c`) against initialized `.data` tables
/// (`0x550130d8..0x55013108`) for `focus_mode` (`0` = Normal, `1` = Macro,
/// `2` = Snap/Infinity), traversing the real unstubbed project-type chain
/// `0x533f248c -> 0x535653b0 -> SystemConfig::GetProjectType (0x536b7ac4)`
/// reading `[0x55018d38]` (`1` = `KB588` GR III, `0` = `KB609` GR IIIx).
pub fn exec_gr3_caf_project_depend_params(
    harness: &mut RtosHarness,
    focus_mode: u32,
) -> Result<CafProjectParams, EmuError> {
    harness.reset_scratch()?;
    let ctx = harness.alloc_scratch(0x20, 8)?;
    let af_other = harness.alloc_scratch(0x20, 8)?;
    let sys_if = harness.alloc_scratch(0x10, 8)?;
    harness.write_u32(ctx.start + 0x18, af_other.start)?;
    harness.write_u32(af_other.start + 0x10, sys_if.start)?;

    let (det, scan) = with_scoped_stubs(
        harness,
        &[
            (
                GR3_STUB_CAF_GET_CTX_VA,
                "CafContext::Instance",
                StubAction::ReturnConst(ctx.start),
            ),
            (
                GR3_STUB_AF_GET_FOCUS_MODE_VA,
                "AfOtherAccess::GetFocusMode",
                StubAction::ReturnConst(focus_mode),
            ),
        ],
        |h| {
            let det = h.call(&CallSpec::new(GR3_CAF_PROJ_GET_DETECT_PARAM_VA, [0; 4]))?;
            let scan = h.call(&CallSpec::new(GR3_CAF_PROJ_GET_SCAN_PARAM_VA, [0; 4]))?;
            Ok((det, scan))
        },
    )?;

    Ok(CafProjectParams {
        detect_param: det.r0,
        scan_param: scan.r0,
        total_instructions: det.instructions_executed + scan.instructions_executed,
    })
}

/// Output of GR III/IIIx `FocusControl` lens stepper home-position getters
/// (`0x53700660`, `0x537007a0`, `0x537007e8`, `0x53700820`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocusStepperHpParams {
    pub coarse_speed_pps: u32,
    pub fine_speed_pps: u32,
    pub backoff_pulses: u32,
    pub drive_table_va: u32,
    pub total_instructions: u64,
}

/// Executes the four GR III/IIIx `FocusControl` stepper homing getters,
/// traversing the real unstubbed `0x535653b0 -> SystemConfig::GetProjectType
/// (0x536b7ac4)` branch on `[0x55018d38]`.
pub fn exec_gr3_focus_stepper_hp_params(
    harness: &mut RtosHarness,
) -> Result<FocusStepperHpParams, EmuError> {
    harness.reset_scratch()?;
    let pf_holder = harness.alloc_scratch(0x10, 8)?;
    let sys_if = harness.alloc_scratch(0x10, 8)?;
    harness.write_u32(pf_holder.start + 0x08, sys_if.start)?;

    let (coarse, fine, backoff, table) = with_scoped_stubs(
        harness,
        &[(
            GR3_STUB_PF_SYS_ACCESS_VA,
            "PfSystemAccess::Instance",
            StubAction::ReturnConst(pf_holder.start),
        )],
        |h| {
            let coarse = h.call(&CallSpec::new(GR3_FOCUS_GET_HP_COARSE_PPS_VA, [0; 4]))?;
            let fine = h.call(&CallSpec::new(GR3_FOCUS_GET_HP_FINE_PPS_VA, [0; 4]))?;
            let backoff = h.call(&CallSpec::new(GR3_FOCUS_GET_HP_BACKOFF_PULSES_VA, [0; 4]))?;
            let table = h.call(&CallSpec::new(GR3_FOCUS_GET_HP_DRIVE_TABLE_VA, [0; 4]))?;
            Ok((coarse, fine, backoff, table))
        },
    )?;

    Ok(FocusStepperHpParams {
        coarse_speed_pps: coarse.r0,
        fine_speed_pps: fine.r0,
        backoff_pulses: backoff.r0,
        drive_table_va: table.r0,
        total_instructions: coarse.instructions_executed
            + fine.instructions_executed
            + backoff.instructions_executed
            + table.instructions_executed,
    })
}

/// Complete runtime `KB588` (GR III 18.3 mm) vs `KB609` (GR IIIx 26.1 mm)
/// model-ID execution probe on the unified GR III / GR IIIx `A7RTOS` image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuntimeModelProbeOutput {
    pub stubbed_project_id: u32,
    pub project_type_enum: u8,
    pub focal_length_mm: f32,
    pub is_gr3x_focal: bool,
    pub caf_params_by_mode: [CafProjectParams; 3],
    pub focus_stepper_hp: FocusStepperHpParams,
    pub total_instructions: u64,
}

/// Executes real stock `SystemConfig::SetupProjectType` (`0x536b7718`),
/// `SystemConfig::GetProjectType` (`0x536b7ac4`),
/// `CommonPropertyManager::GetFocalLengthMmWithOutAdapter` (`0x535564f4`),
/// `CommonPropertyManager::IsGr3xFocalLength` (`0x53556570`), and
/// `CafProjectDependData` (`0x5341b5d8`/`0x5341b69c`) with `GetProjectId`
/// (`0x5354a68c`) returning `project_id` (`588` = GR III, `609` = GR IIIx).
pub fn exec_gr3_runtime_model_probe(
    harness: &mut RtosHarness,
    project_id: ProjectId,
) -> Result<RuntimeModelProbeOutput, EmuError> {
    harness.reset_data_segment()?;
    harness.write_u8(GR3_BSS_BOARD_VERSION_VA, 0)?;
    harness.reset_scratch()?;

    // Confirm `.data` starts in uninitialized `ProjectType_Max == 2`.
    debug_assert_eq!(harness.read_u8(GR3_DATA_PROJECT_TYPE_VA)?, 2);

    let comm_mgr_holder = harness.alloc_scratch(16, 8)?;
    let comm_mgr = harness.alloc_scratch(16, 8)?;
    harness.write_u32(comm_mgr_holder.start, comm_mgr.start)?;

    let (setup, get_ty, get_fl, is_3x) = with_scoped_stubs(
        harness,
        &[
            (
                GR3_STUB_GET_COMM_MGR_VA,
                "CommManager::Instance",
                StubAction::ReturnConst(comm_mgr_holder.start),
            ),
            (
                GR3_STUB_GET_BOARD_VER_VA,
                "CommProp::GetBoardVersion",
                StubAction::ReturnConst(1),
            ),
            (
                GR3_STUB_GET_PROJECT_ID_VA,
                "CommProp::GetProjectId",
                StubAction::ReturnConst(project_id.code()),
            ),
            (
                GR3_STUB_DEBUG_LOG_VA,
                "DebugLog::Printf",
                StubAction::ReturnVoid,
            ),
            (
                GR3_STUB_ASSERT_CHECK_VA,
                "SystemConfig::Assert",
                StubAction::ReturnVoid,
            ),
        ],
        |h| {
            let setup = h.call(
                &CallSpec::new(GR3_SYS_CONFIG_SETUP_PROJECT_VA, [0; 4]).with_allowed_writes(vec![
                    AddrRange::new(GR3_DATA_PROJECT_TYPE_VA, GR3_DATA_PROJECT_TYPE_VA + 1),
                    AddrRange::new(GR3_BSS_BOARD_VERSION_VA, GR3_BSS_BOARD_VERSION_VA + 1),
                ]),
            )?;
            let get_ty = h.call(&CallSpec::new(GR3_SYS_CONFIG_GET_PROJECT_VA, [0; 4]))?;
            let get_fl = h.call(&CallSpec::new(GR3_COMM_PROP_GET_FOCAL_MM_VA, [0; 4]))?;
            let is_3x = h.call(&CallSpec::new(GR3_COMM_PROP_IS_GR3X_FOCAL_VA, [0; 4]))?;
            Ok((setup, get_ty, get_fl, is_3x))
        },
    )?;

    let is_gr3x = is_3x.r0 != 0;
    let m0 = exec_gr3_caf_project_depend_params(harness, 0)?;
    let m1 = exec_gr3_caf_project_depend_params(harness, 1)?;
    let m2 = exec_gr3_caf_project_depend_params(harness, 2)?;
    let focus_stepper_hp = exec_gr3_focus_stepper_hp_params(harness)?;

    let total_instructions = setup.instructions_executed
        + get_ty.instructions_executed
        + get_fl.instructions_executed
        + is_3x.instructions_executed
        + m0.total_instructions
        + m1.total_instructions
        + m2.total_instructions
        + focus_stepper_hp.total_instructions;

    Ok(RuntimeModelProbeOutput {
        stubbed_project_id: project_id.code(),
        project_type_enum: get_ty.r0 as u8,
        focal_length_mm: get_fl.s0_f32(),
        is_gr3x_focal: is_gr3x,
        caf_params_by_mode: [m0, m1, m2],
        focus_stepper_hp,
        total_instructions,
    })
}

/// Input state for GR III/IIIx `CafProcess::UpdateFocusLimitState` (`0x533f4a50`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CafFocusLimitInput {
    /// Raw stock `SwFocusLimiter` property value (`0` in stock UI; `1..=3` if enabled).
    pub stock_prop_mode: u8,
    /// `CafProcess[+0xc474]` (`1` = AF limiter eligible).
    pub af_area_state: u32,
    /// `CafProcess[+0xc484]` (`2` = Near/Far range limiter armed).
    pub range_substate: u32,
    /// `CafProcess[+0xc45e]` (`0` -> notify arg `1` Near, `1` -> notify arg `2` Far).
    pub far_side_flag: bool,
    /// `CafProcess[+0x0ffc]` previous scan-range state.
    pub prev_scan_state: u32,
}

/// Output state of GR III/IIIx `CafProcess::UpdateFocusLimitState` (`0x533f4a50`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CafFocusLimitOutput {
    pub macro_limit_active: bool,
    pub range_limit_notified: bool,
    pub scan_state: u32,
    pub instructions: u64,
}

/// Executes GR III/IIIx `CafProcess::UpdateFocusLimitState` (`0x533f4a50`),
/// calling stock `AfOtherAccess::GetFocusLimitMode` (`0x533f136c`) at
/// `0x533f4a6c` (hooked by `sw_focus_limiter.cpp` in patched runs).
pub fn exec_gr3_caf_update_focus_limit(
    harness: &mut RtosHarness,
    input: CafFocusLimitInput,
    allow_limiter_telemetry_write: bool,
) -> Result<CafFocusLimitOutput, EmuError> {
    const CAF_OBJ_SIZE: u32 = 0x15000;
    const PROP_GETTER_STUB_VA: u32 = 0x5354_c254;

    harness.reset_scratch()?;
    let caf = harness.alloc_scratch(CAF_OBJ_SIZE, 16)?;
    let vtable = harness.alloc_scratch(0x24, 8)?;
    let af_other = harness.alloc_scratch(0x40, 8)?;
    let prop_obj = harness.alloc_scratch(0x10, 8)?;

    // Wire `caf->vtable[+0x1c]` to a stock no-op leaf (`mov r0, #1; bx lr`) and
    // `caf[+0x50] -> af_other[+0x18] -> prop_obj`.
    harness.write_u32(vtable.start + 0x1c, GR3_STUB_CAF_VFN_NOTIFY_LIMIT_VA)?;
    harness.write_u32(caf.start, vtable.start)?;
    harness.write_u32(caf.start + 0x50, af_other.start)?;
    harness.write_u32(af_other.start + 0x18, prop_obj.start)?;
    harness.write_u32(af_other.start + 0x2c, 0)?; // take uncached `bl 0x5354c254` path

    harness.write_u32(caf.start + 0x0ffc, input.prev_scan_state)?;
    harness.write_u32(caf.start + 0xc474, input.af_area_state)?;
    harness.write_u32(caf.start + 0xc484, input.range_substate)?;
    harness.write_u8(caf.start + 0xc45e, u8::from(input.far_side_flag))?;

    let mut allowed = vec![
        AddrRange::new(caf.start + 0x0ffc, caf.start + 0x1000),
        AddrRange::new(caf.start + 0xc47b, caf.start + 0xc47c),
        AddrRange::new(caf.start + 0x14ea5, caf.start + 0x14ea6),
    ];
    if allow_limiter_telemetry_write {
        allowed.push(sw_focus_limiter_tel_range());
    }

    let spec = CallSpec::new(GR3_CAF_UPDATE_FOCUS_LIMIT_VA, [caf.start, 0, 0, 0])
        .with_allowed_writes(allowed);
    let outcome = with_scoped_stubs(
        harness,
        &[(
            PROP_GETTER_STUB_VA,
            "AfProp::GetSwFocusLimiterMode",
            StubAction::ReturnConst(u32::from(input.stock_prop_mode)),
        )],
        |h| h.call(&spec),
    )?;

    Ok(CafFocusLimitOutput {
        macro_limit_active: harness.read_u8(caf.start + 0x14ea5)? != 0,
        range_limit_notified: harness.read_u8(caf.start + 0xc47b)? != 0,
        scan_state: harness.read_u32(caf.start + 0x0ffc)?,
        instructions: outcome.instructions_executed,
    })
}

// ---- Freestanding C++17 code-cave runtime control/telemetry helpers ---------

pub const fn sw_focus_limiter_tel_range() -> AddrRange {
    AddrRange::new(
        SW_FOCUS_LIMITER_TEL_VA,
        SW_FOCUS_LIMITER_TEL_VA + SwFocusLimiterTelemetry::BYTE_LEN as u32,
    )
}

pub const fn zaf_conf_tel_range() -> AddrRange {
    AddrRange::new(
        ZAF_CONF_TEL_VA,
        ZAF_CONF_TEL_VA + ZafConfTelemetry::BYTE_LEN as u32,
    )
}

pub const fn gr4_zaf_conf_tel_range() -> AddrRange {
    AddrRange::new(
        GR4_ZAF_CONF_TEL_VA,
        GR4_ZAF_CONF_TEL_VA + ZafConfTelemetry::BYTE_LEN as u32,
    )
}

fn zaf_conf_vas(harness: &RtosHarness) -> (u32, u32) {
    if harness.image().model == Some(FirmwareModel::Gr4V121) {
        (GR4_ZAF_CONF_CFG_VA, GR4_ZAF_CONF_TEL_VA)
    } else {
        (ZAF_CONF_CFG_VA, ZAF_CONF_TEL_VA)
    }
}

pub fn set_sw_focus_limiter_config(
    harness: &mut RtosHarness,
    cfg: SwFocusLimiterConfig,
) -> Result<(), EmuError> {
    harness.write_bytes(SW_FOCUS_LIMITER_CFG_VA, &cfg.to_le_bytes())?;
    harness.write_bytes(
        SW_FOCUS_LIMITER_TEL_VA,
        &[0u8; SwFocusLimiterTelemetry::BYTE_LEN],
    )
}

pub fn read_sw_focus_limiter_telemetry(
    harness: &RtosHarness,
) -> Result<SwFocusLimiterTelemetry, EmuError> {
    Ok(SwFocusLimiterTelemetry::from_le_bytes(
        harness.read_array::<{ SwFocusLimiterTelemetry::BYTE_LEN }>(SW_FOCUS_LIMITER_TEL_VA)?,
    ))
}

pub fn set_zaf_conf_config(harness: &mut RtosHarness, cfg: ZafConfConfig) -> Result<(), EmuError> {
    let (cfg_va, tel_va) = zaf_conf_vas(harness);
    harness.write_bytes(cfg_va, &cfg.to_le_bytes())?;
    harness.write_bytes(tel_va, &[0u8; ZafConfTelemetry::BYTE_LEN])
}

pub fn read_zaf_conf_telemetry(harness: &RtosHarness) -> Result<ZafConfTelemetry, EmuError> {
    let (_, tel_va) = zaf_conf_vas(harness);
    Ok(ZafConfTelemetry::from_le_bytes(
        harness.read_array::<{ ZafConfTelemetry::BYTE_LEN }>(tel_va)?,
    ))
}

fn require_model(harness: &RtosHarness) -> Result<FirmwareModel, EmuError> {
    harness.image().model.ok_or_else(|| EmuError::Setup {
        detail: "stock AF wrapper requires a loaded FirmwareModel image".into(),
    })
}
