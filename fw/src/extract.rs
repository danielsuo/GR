use crate::model::{CafTable, CameraModel, FirmwareManifest, RampStep, CAF_TIER_COUNT};
use crate::partition::{
    parse_partitions, sha256_hex, verify_unpacked_checksum, FwError, PartitionKind, PartitionTable,
    RTOS_LOAD_VA,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

// Verified GR III v2.21 / GR IIIx v1.71 A7RTOS virtual addresses.
const GR3_CAF_NOISE_BASE_VA: u32 = 0x53c1_ea08;
const GR3_CAF_ISO_GAIN_Q13_VA: u32 = 0x53c1_ea30;
const GR3_CAF_CONFIRM_VA: u32 = 0x53c1_ea6c;
const GR3_CAF_ROWS_VA: u32 = 0x53c1_eaac;
const GR3_CAF_CURVE_VA: u32 = 0x53c1_eca8;
const GR3_ZAF_Y_ROWS_VA: u32 = 0x53c1_ff90;
const GR3_ZAF_AV_DISP_VA: u32 = 0x53c2_0704;
const GR3_ZAF_X0_MOVW_VA: u32 = 0x5342_685c;
const GR3_ZAF_X1_MOVW_VA: u32 = 0x5342_6868;
const GR3_ZAF_SAMPLES_MOVW_VA: u32 = 0x5342_9c28;
const GR3_SNAP_PRESETS_VA: u32 = 0x53b5_dca8;
const GR3_KB588_SENS_A_VA: u32 = 0x53f0_7400;
const GR3_KB588_SENS_B_VA: u32 = 0x53f0_7410;
const GR3_KB609_SENS_A_VA: u32 = 0x53f0_7ba4;
const GR3_KB609_SENS_B_VA: u32 = 0x53f0_7bb4;
const GR3_KB588_RAMP_VA: u32 = 0x53f0_7c68;
const GR3_KB609_RAMP_VA: u32 = 0x53f0_7e84;

// Verified GR IV v1.21 4-column A7RTOS virtual addresses.
const GR4_CAF_CONFIRM_VA: u32 = 0x53ee_0dc0;
const GR4_CAF_CONTRAST_THR_VA: u32 = 0x53ee_0e70;
const GR4_CAF_WOBBLE_VA: u32 = 0x53ee_0fd0;
const GR4_CAF_NOISE_BASE_VA: u32 = 0x53ee_0fd8;
const GR4_CAF_NOISE_SLOPE_VA: u32 = 0x53ee_1088;
const GR4_CAF_SW_LIM_FAR_VA: u32 = 0x53ee_1148;
const GR4_CAF_ISO_GAIN_Q13_VA: u32 = 0x53ee_1178;
const GR4_CAF_SW_LIM_NEAR_VA: u32 = 0x53ee_1228;
const GR4_CAF_CURVE_OFFSET_VA: u32 = 0x53ee_12c8;
const GR4_CAF_CURVE_SLOPE_VA: u32 = 0x53ee_13f8;
const GR4_CAF_DEFOC_CAP_VA: u32 = 0x53ee_147c;

const GR4_ZAF_DEFOCUS_POLY_VA: u32 = 0x53ee_2258;
const GR4_ZAF_ACTIVE_WIDTH_VA: u32 = 0x53ee_2360;
const GR4_ZAF_X0_VA: u32 = 0x53ee_2ff0;
const GR4_ZAF_COLS_VA: u32 = 0x53ee_3000;
const GR4_ZAF_X1_VA: u32 = 0x53ee_3020;
const GR4_ZAF_SHADING_MODE_VA: u32 = 0x53ee_3030;
const GR4_ZAF_PAIRS_PER_ROW_VA: u32 = 0x53ee_304c;
const GR4_ZAF_ROWS_VA: u32 = 0x53ee_30f0;
const GR4_ZAF_CORR_NUM1_VA: u32 = 0x53ee_3100;
const GR4_ZAF_CORR_DEN_VA: u32 = 0x53ee_3150;
const GR4_ZAF_AV_DISP_VA: u32 = 0x53ee_3158;
const GR4_ZAF_CORR_NUM2_VA: u32 = 0x53ee_3470;
const GR4_ZAF_Y_ROWS_VA: u32 = 0x53ee_347c;
const GR4_SNAP_PRESETS_VA: u32 = 0x53de_6a50;

// GR IV LensFocusControl 4-column tables (col 0 = KB609, col 1 = KB588, col 2 = KB636).
const GR4_LENS_HARD_MIN_VA: u32 = 0x5421_3628;
const GR4_LENS_MAX_SLEW_VA: u32 = 0x5421_3640;
const GR4_LENS_SCAN_MAX_VA: u32 = 0x5421_3660;
const GR4_LENS_BACKLASH_VA: u32 = 0x5421_3688;
const GR4_LENS_HP_VA: u32 = 0x5421_36a0;
const GR4_LENS_BARREL_STROKE_VA: u32 = 0x5421_36b0;
const GR4_LENS_SOFT_MIN_VA: u32 = 0x5421_36b8;
const GR4_LENS_SENS_B_VA: u32 = 0x5421_36c8;
const GR4_LENS_SETTLE_VA: u32 = 0x5421_36e8;
const GR4_LENS_SENS_A_VA: u32 = 0x5421_375c;
const GR4_LENS_SOFT_MAX_VA: u32 = 0x5421_3928;
const GR4_LENS_HARD_MAX_VA: u32 = 0x5421_3944;

const AV_DISPARITY_LEN: usize = 97;
const ISO_GAIN_LEN: usize = 9;

/// Read-only validated unpacked firmware image.
pub struct FirmwareImage {
    manifest: FirmwareManifest,
    sha256: String,
    table: PartitionTable,
    rtos_offset: usize,
    rtos_len: usize,
    bytes: Vec<u8>,
}

/// ZAF (PDAF) geometry and threshold values extracted directly from `A7RTOS`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractedZafConfig {
    pub active_width_px: Option<u32>,
    pub x0_norm: u32,
    pub x1_norm: u32,
    pub pairs_per_row: u32,
    pub logical_cols: Option<u32>,
    pub y_rows_norm: Vec<u32>,
    pub shading_mode: Option<u8>,
    pub corr_gates: Option<(u16, u16, u16)>,
    pub defocus_poly_normal: Option<[f32; 3]>,
    pub defocus_poly_macro: Option<[f32; 3]>,
    pub av_max_disparity: Vec<i16>,
}

/// Lens actuator constants extracted directly from `A7RTOS`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractedLensParams {
    pub max_slew_pps: u16,
    pub scan_max_pps: u16,
    pub ramp: Option<[RampStep; 4]>,
    pub soft_min_pulse: Option<i16>,
    pub soft_max_pulse: Option<i16>,
    pub hard_min_pulse: Option<i16>,
    pub hard_max_pulse: Option<i16>,
    pub hp_pulse: Option<i16>,
    pub backlash_pulses: Option<u16>,
    pub settle_pulses: Option<u16>,
    pub barrel_stroke_pulses: Option<u16>,
    pub wobble_pulses: Option<u16>,
    pub sensitivity_a: f32,
    pub sensitivity_b: f32,
}

/// Bundle of AF/CAF/ZAF/Lens/Snap parameters extracted from a single validated firmware image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractedAfTables {
    pub model: CameraModel,
    pub caf: CafTable,
    pub iso_gain_q13: [u32; ISO_GAIN_LEN],
    pub zaf: ExtractedZafConfig,
    pub lens: ExtractedLensParams,
    pub snap_presets_cm: [u32; 8],
    pub sw_focus_limiter_bounds: Option<(u32, u32)>,
}

/// Side-by-side `KB588`/`KB609`/`KB636` tables extracted from GR IV's 4-column Rosetta Stone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractedGr4Rosetta {
    pub kb588: ExtractedAfTables,
    pub kb609: ExtractedAfTables,
    pub kb636: ExtractedAfTables,
}

impl FirmwareImage {
    /// Opens `dir/<manifest.unpacked_filename>` read-only and verifies exact byte length,
    /// `sum_u32_le == 0`, SHA-256, and partition table structure.
    pub fn open_from_dir(dir: impl AsRef<Path>, model: CameraModel) -> Result<Self, FwError> {
        let path = dir.as_ref().join(model.manifest().unpacked_filename);
        Self::open_verified(path, model)
    }

    /// Opens `path` read-only and verifies it against `model.manifest()`.
    pub fn open_verified(path: impl AsRef<Path>, model: CameraModel) -> Result<Self, FwError> {
        let path = path.as_ref();
        let expected = model.manifest().unpacked_len;
        let meta_len = fs::metadata(path)
            .map_err(|source| FwError::Io {
                path: path.display().to_string(),
                source,
            })?
            .len();
        if meta_len != expected as u64 {
            return Err(FwError::LengthMismatch {
                expected,
                actual: usize::try_from(meta_len).unwrap_or(usize::MAX),
            });
        }
        let bytes = fs::read(path).map_err(|source| FwError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_bytes_verified(bytes, model)
    }

    /// Validates an already-loaded unpacked firmware buffer against `model.manifest()`.
    pub fn from_bytes_verified(bytes: Vec<u8>, model: CameraModel) -> Result<Self, FwError> {
        let manifest = model.manifest();
        if bytes.len() != manifest.unpacked_len {
            return Err(FwError::LengthMismatch {
                expected: manifest.unpacked_len,
                actual: bytes.len(),
            });
        }
        verify_unpacked_checksum(&bytes)?;
        let sha256 = sha256_hex(&bytes);
        if sha256 != manifest.unpacked_sha256 {
            return Err(FwError::Sha256Mismatch {
                expected: manifest.unpacked_sha256.to_owned(),
                actual: sha256,
            });
        }
        let table = parse_partitions(&bytes)?;
        if table.entries.len() != manifest.expected_partition_count {
            return Err(FwError::PartitionCountMismatch {
                expected: manifest.expected_partition_count,
                actual: table.entries.len(),
            });
        }
        let res_count = table.res_entries.len() as u32;
        if res_count != manifest.expected_res_entries {
            return Err(FwError::ResCountMismatch {
                expected: manifest.expected_res_entries,
                actual: res_count,
            });
        }
        let rtos = table
            .get(PartitionKind::Rtos)
            .ok_or(FwError::MissingPartition(PartitionKind::Rtos))?;
        if rtos.payload_offset != manifest.rtos_payload_offset
            || rtos.payload_len != manifest.rtos_payload_len
        {
            return Err(FwError::LengthMismatch {
                expected: manifest.rtos_payload_len,
                actual: rtos.payload_len,
            });
        }
        Ok(Self {
            manifest,
            sha256,
            rtos_offset: rtos.payload_offset,
            rtos_len: rtos.payload_len,
            table,
            bytes,
        })
    }

    pub const fn manifest(&self) -> FirmwareManifest {
        self.manifest
    }

    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    pub fn partitions(&self) -> &PartitionTable {
        &self.table
    }

    /// Returns a read-only view of a partition's payload bytes.
    pub fn partition_payload(&self, kind: PartitionKind) -> Result<&[u8], FwError> {
        let entry = self
            .table
            .get(kind)
            .ok_or(FwError::MissingPartition(kind))?;
        Ok(&self.bytes[entry.payload_offset..entry.end_offset()])
    }

    /// Computes the SHA-256 hex digest of a partition's payload.
    pub fn partition_sha256(&self, kind: PartitionKind) -> Result<String, FwError> {
        Ok(sha256_hex(self.partition_payload(kind)?))
    }

    /// Returns a read-only slice mapped at `A7RTOS` virtual address `va` (`base = 0x5300_0000`).
    pub fn rtos_slice(&self, va: u32, len: usize) -> Result<&[u8], FwError> {
        let end_va = RTOS_LOAD_VA.saturating_add(self.rtos_len as u32);
        let rel =
            va.checked_sub(RTOS_LOAD_VA)
                .map(|v| v as usize)
                .ok_or(FwError::VaOutOfRange {
                    va,
                    len,
                    base: RTOS_LOAD_VA,
                    end: end_va,
                })?;
        let rel_end =
            rel.checked_add(len)
                .filter(|&e| e <= self.rtos_len)
                .ok_or(FwError::VaOutOfRange {
                    va,
                    len,
                    base: RTOS_LOAD_VA,
                    end: end_va,
                })?;
        Ok(&self.bytes[self.rtos_offset + rel..self.rtos_offset + rel_end])
    }

    fn read_u8(&self, va: u32) -> Result<u8, FwError> {
        Ok(self.rtos_slice(va, 1)?[0])
    }

    fn read_u16(&self, va: u32) -> Result<u16, FwError> {
        let s = self.rtos_slice(va, 2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn read_i16(&self, va: u32) -> Result<i16, FwError> {
        let s = self.rtos_slice(va, 2)?;
        Ok(i16::from_le_bytes([s[0], s[1]]))
    }

    fn read_u32(&self, va: u32) -> Result<u32, FwError> {
        let s = self.rtos_slice(va, 4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_f32(&self, va: u32) -> Result<f32, FwError> {
        Ok(f32::from_bits(self.read_u32(va)?))
    }

    fn read_snap_presets(&self, va: u32) -> Result<[u32; 8], FwError> {
        let mut out = [0u32; 8];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.read_u32(va + (i as u32) * 4)?;
        }
        Ok(out)
    }

    fn read_i16_vec(&self, va: u32, count: usize) -> Result<Vec<i16>, FwError> {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(self.read_i16(va + (i as u32) * 2)?);
        }
        Ok(out)
    }

    /// Extracts verified AF/CAF/ZAF/Lens/Snap tables for this firmware image's own model.
    pub fn extract_af_tables(&self) -> Result<ExtractedAfTables, FwError> {
        match self.manifest.model {
            CameraModel::Kb588 | CameraModel::Kb609 => self.extract_gr3_family(self.manifest.model),
            CameraModel::Kb636 => self.extract_gr4_column(CameraModel::Kb636),
        }
    }

    /// Extracts all three published model columns (`KB588`, `KB609`, `KB636`) from GR IV's
    /// 4-column `CafProjectDependData`, `ZafOperationConfig`, and `LensFocusControl` tables.
    pub fn extract_gr4_rosetta(&self) -> Result<ExtractedGr4Rosetta, FwError> {
        if self.manifest.model != CameraModel::Kb636 {
            return Err(FwError::UnsupportedModel(self.manifest.model.to_string()));
        }
        Ok(ExtractedGr4Rosetta {
            kb588: self.extract_gr4_column(CameraModel::Kb588)?,
            kb609: self.extract_gr4_column(CameraModel::Kb609)?,
            kb636: self.extract_gr4_column(CameraModel::Kb636)?,
        })
    }

    fn extract_gr3_family(&self, model: CameraModel) -> Result<ExtractedAfTables, FwError> {
        let mut confirm_steps = [0u32; CAF_TIER_COUNT];
        let mut contrast_thr = [0f32; CAF_TIER_COUNT];
        let mut defoc_cap = [0f32; CAF_TIER_COUNT];
        let mut noise_base = [0f32; CAF_TIER_COUNT];
        let mut noise_slope = [0f32; CAF_TIER_COUNT];
        let mut curve_slope = [0f32; CAF_TIER_COUNT];
        let mut curve_offset = [0f32; CAF_TIER_COUNT];

        for i in 0..CAF_TIER_COUNT {
            let idx = i as u32;
            noise_base[i] = self.read_f32(GR3_CAF_NOISE_BASE_VA + idx * 4)?;
            confirm_steps[i] = self.read_u32(GR3_CAF_CONFIRM_VA + idx * 8)?;
            let row_va = GR3_CAF_ROWS_VA + idx * 16;
            noise_slope[i] = self.read_f32(row_va)?;
            contrast_thr[i] = self.read_f32(row_va + 8)?;
            defoc_cap[i] = self.read_f32(row_va + 12)?;
            let curve_va = GR3_CAF_CURVE_VA + idx * 8;
            curve_slope[i] = self.read_f32(curve_va)?;
            curve_offset[i] = self.read_f32(curve_va + 4)?;
        }

        let mut iso_gain_q13 = [0u32; ISO_GAIN_LEN];
        for (i, slot) in iso_gain_q13.iter_mut().enumerate() {
            *slot = self.read_u32(GR3_CAF_ISO_GAIN_Q13_VA + (i as u32) * 4)?;
        }

        let x0_lo = decode_arm_mov_imm16(
            GR3_ZAF_X0_MOVW_VA,
            self.read_u32(GR3_ZAF_X0_MOVW_VA)?,
            false,
        )?;
        let x0_hi = decode_arm_mov_imm16(
            GR3_ZAF_X0_MOVW_VA + 4,
            self.read_u32(GR3_ZAF_X0_MOVW_VA + 4)?,
            true,
        )?;
        let x1_lo = decode_arm_mov_imm16(
            GR3_ZAF_X1_MOVW_VA,
            self.read_u32(GR3_ZAF_X1_MOVW_VA)?,
            false,
        )?;
        let x1_hi = decode_arm_mov_imm16(
            GR3_ZAF_X1_MOVW_VA + 4,
            self.read_u32(GR3_ZAF_X1_MOVW_VA + 4)?,
            true,
        )?;
        let lr_samples = decode_arm_mov_imm16(
            GR3_ZAF_SAMPLES_MOVW_VA,
            self.read_u32(GR3_ZAF_SAMPLES_MOVW_VA)?,
            false,
        )?;

        let mut y_rows_norm = Vec::with_capacity(11);
        for i in 0..11u32 {
            y_rows_norm.push(self.read_u32(GR3_ZAF_Y_ROWS_VA + i * 4)?);
        }

        let (ramp_va, sens_a_va, sens_b_va) = match model {
            CameraModel::Kb588 => (GR3_KB588_RAMP_VA, GR3_KB588_SENS_A_VA, GR3_KB588_SENS_B_VA),
            CameraModel::Kb609 => (GR3_KB609_RAMP_VA, GR3_KB609_SENS_A_VA, GR3_KB609_SENS_B_VA),
            CameraModel::Kb636 => unreachable!("handled by extract_gr4_column"),
        };
        let mut ramp = [RampStep { pulses: 0, pps: 0 }; 4];
        for (i, step) in ramp.iter_mut().enumerate() {
            let va = ramp_va + (i as u32) * 8;
            step.pulses = self.read_u16(va)?;
            step.pps = self.read_u16(va + 2)?;
        }

        Ok(ExtractedAfTables {
            model,
            caf: CafTable {
                confirm_steps,
                contrast_thr,
                defoc_cap,
                noise_base,
                noise_slope,
                curve_slope,
                curve_offset,
            },
            iso_gain_q13,
            zaf: ExtractedZafConfig {
                active_width_px: None,
                x0_norm: (u32::from(x0_hi) << 16) | u32::from(x0_lo),
                x1_norm: (u32::from(x1_hi) << 16) | u32::from(x1_lo),
                pairs_per_row: u32::from(lr_samples) / 2,
                logical_cols: None,
                y_rows_norm,
                shading_mode: None,
                corr_gates: None,
                defocus_poly_normal: None,
                defocus_poly_macro: None,
                av_max_disparity: self.read_i16_vec(GR3_ZAF_AV_DISP_VA, AV_DISPARITY_LEN)?,
            },
            lens: ExtractedLensParams {
                max_slew_pps: ramp[3].pps,
                scan_max_pps: ramp[2].pps,
                ramp: Some(ramp),
                soft_min_pulse: None,
                soft_max_pulse: None,
                hard_min_pulse: None,
                hard_max_pulse: None,
                hp_pulse: None,
                backlash_pulses: None,
                settle_pulses: None,
                barrel_stroke_pulses: None,
                wobble_pulses: None,
                sensitivity_a: self.read_f32(sens_a_va)?,
                sensitivity_b: self.read_f32(sens_b_va)?,
            },
            snap_presets_cm: self.read_snap_presets(GR3_SNAP_PRESETS_VA)?,
            sw_focus_limiter_bounds: None,
        })
    }

    fn extract_gr4_column(&self, model: CameraModel) -> Result<ExtractedAfTables, FwError> {
        let c = model.gr4_caf_zaf_col() as u32;
        let lc = model.gr4_lens_col() as u32;

        let mut confirm_steps = [0u32; CAF_TIER_COUNT];
        let mut contrast_thr = [0f32; CAF_TIER_COUNT];
        let mut defoc_cap = [0f32; CAF_TIER_COUNT];
        let mut noise_base = [0f32; CAF_TIER_COUNT];
        let mut noise_slope = [0f32; CAF_TIER_COUNT];
        let mut curve_slope = [0f32; CAF_TIER_COUNT];
        let mut curve_offset = [0f32; CAF_TIER_COUNT];

        for i in 0..CAF_TIER_COUNT {
            let off = (i as u32) * 16 + c * 4;
            confirm_steps[i] = self.read_u32(GR4_CAF_CONFIRM_VA + off)?;
            contrast_thr[i] = self.read_f32(GR4_CAF_CONTRAST_THR_VA + off)?;
            defoc_cap[i] = self.read_f32(GR4_CAF_DEFOC_CAP_VA + off)?;
            noise_base[i] = self.read_f32(GR4_CAF_NOISE_BASE_VA + off)?;
            noise_slope[i] = self.read_f32(GR4_CAF_NOISE_SLOPE_VA + off)?;
            curve_slope[i] = self.read_f32(GR4_CAF_CURVE_SLOPE_VA + off)?;
            curve_offset[i] = self.read_f32(GR4_CAF_CURVE_OFFSET_VA + off)?;
        }

        let mut iso_gain_q13 = [0u32; ISO_GAIN_LEN];
        for (i, slot) in iso_gain_q13.iter_mut().enumerate() {
            *slot = self.read_u32(GR4_CAF_ISO_GAIN_Q13_VA + (i as u32) * 16 + c * 4)?;
        }

        let rows = self.read_u32(GR4_ZAF_ROWS_VA + c * 4)?;
        let mut y_rows_norm = Vec::with_capacity(rows.min(15) as usize);
        let y_base = GR4_ZAF_Y_ROWS_VA + c * 60;
        for i in 0..rows.min(15) {
            y_rows_norm.push(self.read_u32(y_base + i * 4)?);
        }

        let poly_va = GR4_ZAF_DEFOCUS_POLY_VA + c * 24;
        let defocus_poly_normal = [
            self.read_f32(poly_va)?,
            self.read_f32(poly_va + 4)?,
            self.read_f32(poly_va + 8)?,
        ];
        let defocus_poly_macro = [
            self.read_f32(poly_va + 12)?,
            self.read_f32(poly_va + 16)?,
            self.read_f32(poly_va + 20)?,
        ];

        let disp_va = GR4_ZAF_AV_DISP_VA + c * (AV_DISPARITY_LEN as u32) * 2;
        let sw_near = self.read_u32(GR4_CAF_SW_LIM_NEAR_VA + c * 4)?;
        let sw_far = self.read_u32(GR4_CAF_SW_LIM_FAR_VA + c * 4)?;

        Ok(ExtractedAfTables {
            model,
            caf: CafTable {
                confirm_steps,
                contrast_thr,
                defoc_cap,
                noise_base,
                noise_slope,
                curve_slope,
                curve_offset,
            },
            iso_gain_q13,
            zaf: ExtractedZafConfig {
                active_width_px: Some(self.read_u32(GR4_ZAF_ACTIVE_WIDTH_VA + c * 4)?),
                x0_norm: self.read_u32(GR4_ZAF_X0_VA + c * 4)?,
                x1_norm: self.read_u32(GR4_ZAF_X1_VA + c * 4)?,
                pairs_per_row: self.read_u32(GR4_ZAF_PAIRS_PER_ROW_VA + c * 4)?,
                logical_cols: Some(self.read_u32(GR4_ZAF_COLS_VA + c * 4)?),
                y_rows_norm,
                shading_mode: Some(self.read_u8(GR4_ZAF_SHADING_MODE_VA + c)?),
                corr_gates: Some((
                    self.read_u16(GR4_ZAF_CORR_NUM1_VA + c * 2)?,
                    self.read_u16(GR4_ZAF_CORR_NUM2_VA + c * 2)?,
                    self.read_u16(GR4_ZAF_CORR_DEN_VA + c * 2)?,
                )),
                defocus_poly_normal: Some(defocus_poly_normal),
                defocus_poly_macro: Some(defocus_poly_macro),
                av_max_disparity: self.read_i16_vec(disp_va, AV_DISPARITY_LEN)?,
            },
            lens: ExtractedLensParams {
                max_slew_pps: self.read_u16(GR4_LENS_MAX_SLEW_VA + lc * 2)?,
                scan_max_pps: self.read_u16(GR4_LENS_SCAN_MAX_VA + lc * 2)?,
                ramp: None,
                soft_min_pulse: Some(self.read_i16(GR4_LENS_SOFT_MIN_VA + lc * 2)?),
                soft_max_pulse: Some(self.read_i16(GR4_LENS_SOFT_MAX_VA + lc * 2)?),
                hard_min_pulse: Some(self.read_i16(GR4_LENS_HARD_MIN_VA + lc * 2)?),
                hard_max_pulse: Some(self.read_i16(GR4_LENS_HARD_MAX_VA + lc * 2)?),
                hp_pulse: Some(self.read_i16(GR4_LENS_HP_VA + lc * 2)?),
                backlash_pulses: Some(self.read_u16(GR4_LENS_BACKLASH_VA + lc * 2)?),
                settle_pulses: Some(self.read_u16(GR4_LENS_SETTLE_VA + lc * 2)?),
                barrel_stroke_pulses: Some(self.read_u16(GR4_LENS_BARREL_STROKE_VA + lc * 2)?),
                wobble_pulses: Some(self.read_u16(GR4_CAF_WOBBLE_VA + c * 2)?),
                sensitivity_a: self.read_f32(GR4_LENS_SENS_A_VA + lc * 4)?,
                sensitivity_b: self.read_f32(GR4_LENS_SENS_B_VA + lc * 4)?,
            },
            snap_presets_cm: self.read_snap_presets(GR4_SNAP_PRESETS_VA)?,
            sw_focus_limiter_bounds: Some((sw_near, sw_far)),
        })
    }
}

/// Decodes the 16-bit immediate from an ARMv7-A A1 `MOVW` (`0x0300_0000`) or `MOVT` (`0x0340_0000`).
fn decode_arm_mov_imm16(va: u32, insn: u32, is_top: bool) -> Result<u16, FwError> {
    let expected_op = if is_top { 0x0340_0000 } else { 0x0300_0000 };
    if (insn & 0x0ff0_0000) != expected_op || (insn >> 28) == 0xf {
        return Err(FwError::UnexpectedInstruction {
            va,
            insn,
            expected: if is_top { "MOVT" } else { "MOVW" },
        });
    }
    let imm4 = (insn >> 16) & 0xf;
    let imm12 = insn & 0xfff;
    Ok(((imm4 << 12) | imm12) as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arm_movw_movt_decoder_extracts_imm16_and_rejects_other_opcodes() {
        assert_eq!(decode_arm_mov_imm16(0, 0xe30a_1bcd, false).unwrap(), 0xabcd);
        assert_eq!(decode_arm_mov_imm16(0, 0xe341_1234, true).unwrap(), 0x1234);
        assert!(decode_arm_mov_imm16(0, 0xe341_1234, false).is_err());
        assert!(decode_arm_mov_imm16(0, 0xf300_0000, false).is_err());
    }
}
