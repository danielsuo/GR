//! Complete offline `raw2dng` Adobe DNG 1.4 encoder (`SPEC.md` §2.5, §6):
//!
//! - 512-byte `{iCatCh}` trailer parser & exact file-size validator (`DSCFxxxx.RAW` / `.DAK`)
//! - Optional Long Exposure NR `.DAK` dark-frame subtraction with `ImageHistory` provenance
//! - Paired `DSCFxxxx.JPG` EXIF, portrait `Orientation`, Fujifilm AWB `AsShotNeutral`, XMP
//!   Film-Simulation/Grain reference packet, and GPS SubIFD embedding
//! - `FIF1` `LSCIQ.BIN` / `LENIQ.BIN` `(4e, 12m)` bias-7 minifloat -> big-endian DNG 1.4
//!   `OpcodeList2` (4 per-CFA-phase `GainMap` opcodes, Opcode ID `9`) with edge-clamped resampling
//! - Opt-in `LENIQ.BIN` -> big-endian DNG 1.4 `OpcodeList3` (`WarpRectilinear`, Opcode ID `1`)
//! - Full pre-finalize TIFF/IFD/strip/pixel/`RawDataUniqueID` round-trip self-check (`§6.5`)

use serde::{Deserialize, Serialize};

use super::constants::{
    sha256_bytes, DEFAULT_MAX_LSC_GAIN, ICATCH_BPP_16, ICATCH_MAGIC, ICATCH_TYPE_BAYER_RAW,
    RAW_TRAILER_SIZE, TARGET_CAMERA_MAKE, TARGET_CAMERA_MODEL, TARGET_UNIQUE_CAMERA_MODEL,
};
use super::error::{Result, X5Error};
use super::exif::{ExifMetadata, GpsMetadata, SRational, URational};
use super::fif1::{LeniqArchive, LscArchive, LscTable, WarpRectilinearParams};

// ---------------------------------------------------------------------------
// Bayer CFA phase & 512-byte `{iCatCh}` trailer parser (`SPEC.md` §2.5, §6.1)
// ---------------------------------------------------------------------------

/// 2x2 Bayer first-pixel CFA phase stored at `trailer[0x09]` (`SPEC.md` §2.5, §6.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum CfaPattern {
    /// `cfa_id = 0`: `GRBG` -> TIFF/EP `[1, 0, 2, 1]`
    Grbg = 0,
    /// `cfa_id = 1`: `RGGB` -> TIFF/EP `[0, 1, 1, 2]`
    Rggb = 1,
    /// `cfa_id = 2`: `BGGR` -> TIFF/EP `[2, 1, 1, 0]`
    Bggr = 2,
    /// `cfa_id = 3`: `GBRG` -> TIFF/EP `[1, 2, 0, 1]`
    Gbrg = 3,
}

impl CfaPattern {
    pub const fn from_id(id: u8) -> Option<Self> {
        match id {
            0 => Some(Self::Grbg),
            1 => Some(Self::Rggb),
            2 => Some(Self::Bggr),
            3 => Some(Self::Gbrg),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Grbg => "GRBG",
            Self::Rggb => "RGGB",
            Self::Bggr => "BGGR",
            Self::Gbrg => "GBRG",
        }
    }

    /// TIFF/EP `CFAPattern` (`33422`) 4-byte encoding (`0 = Red, 1 = Green, 2 = Blue`).
    pub const fn tiff_cfa_bytes(self) -> [u8; 4] {
        match self {
            Self::Grbg => [1, 0, 2, 1],
            Self::Rggb => [0, 1, 1, 2],
            Self::Bggr => [2, 1, 1, 0],
            Self::Gbrg => [1, 2, 0, 1],
        }
    }

    /// Map each 2x2 Bayer phase `[(0,0), (0,1), (1,0), (1,1)]` (`(top, left)`) to its `LSCIQ`
    /// channel index in `[c0=R, c1=Gr, c2=B, c3=Gb]` (`c1 ≈ c3` green pair, `SPEC.md` §6.3).
    pub const fn lsc_channel_for_phase(self) -> [usize; 4] {
        match self {
            Self::Rggb => [0, 1, 3, 2], // R,  Gr, Gb, B
            Self::Grbg => [1, 0, 2, 3], // Gr, R,  B,  Gb
            Self::Bggr => [2, 3, 1, 0], // B,  Gb, Gr, R
            Self::Gbrg => [3, 2, 0, 1], // Gb, B,  R,  Gr
        }
    }
}

/// Validated 512-byte `{iCatCh}` footer appended by `icatImgFileWrite` (`VA 0x401a21d4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IcatchTrailer {
    pub subtype: u8,
    pub cfa: CfaPattern,
    pub bits_per_pixel: u8,
    pub image_type: u8,
    pub reserved_attr: u32,
    pub byte_stride: u16,
    pub even_w: u16,
    pub buf_h: u16,
    pub active_w: u16,
    pub active_h: u16,
}

impl IcatchTrailer {
    /// Parse and validate a 512-byte `{iCatCh}` trailer slice (`SPEC.md` §2.5, §6.1).
    pub fn parse(trailer: &[u8]) -> Result<Self> {
        if trailer.len() != RAW_TRAILER_SIZE {
            return Err(X5Error::RawTrailerInvalid(format!(
                "trailer length {} != {RAW_TRAILER_SIZE}",
                trailer.len()
            )));
        }
        if trailer[0..8] != ICATCH_MAGIC {
            return Err(X5Error::RawTrailerInvalid(
                "missing '{iCatCh}' 8-byte ASCII magic at EOF-512".to_string(),
            ));
        }
        let subtype = trailer[0x08];
        let cfa_id = trailer[0x09];
        let cfa = CfaPattern::from_id(cfa_id).ok_or_else(|| {
            X5Error::RawTrailerInvalid(format!("invalid CFA phase id {cfa_id} (expected 0..=3)"))
        })?;
        let bits_per_pixel = trailer[0x0A];
        if bits_per_pixel != ICATCH_BPP_16 {
            return Err(X5Error::RawTrailerInvalid(format!(
                "unsupported bits_per_pixel {bits_per_pixel} (expected 16)"
            )));
        }
        let image_type = trailer[0x0B];
        if image_type != ICATCH_TYPE_BAYER_RAW {
            return Err(X5Error::RawTrailerInvalid(format!(
                "unsupported iCatch image_type 0x{image_type:02x} (expected 0x12 Bayer RAW)"
            )));
        }
        let reserved_attr =
            u32::from_le_bytes([trailer[0x0C], trailer[0x0D], trailer[0x0E], trailer[0x0F]]);
        let byte_stride = u16::from_le_bytes([trailer[0x10], trailer[0x11]]);
        let buf_h = u16::from_le_bytes([trailer[0x12], trailer[0x13]]);
        let active_w = u16::from_le_bytes([trailer[0x14], trailer[0x15]]);
        let active_h = u16::from_le_bytes([trailer[0x16], trailer[0x17]]);

        if active_w == 0 || active_h == 0 {
            return Err(X5Error::RawTrailerInvalid(format!(
                "active dimensions {active_w}x{active_h} must be non-zero"
            )));
        }
        if !byte_stride.is_multiple_of(2) {
            return Err(X5Error::RawTrailerInvalid(format!(
                "byte_stride {byte_stride} must be even (16-bit samples)"
            )));
        }
        let min_stride = (active_w as usize) * 2;
        if (byte_stride as usize) < min_stride {
            return Err(X5Error::RawTrailerInvalid(format!(
                "byte_stride {byte_stride} < active_w * 2 ({min_stride})"
            )));
        }
        let even_w = byte_stride / 2;
        if buf_h < active_h {
            return Err(X5Error::RawTrailerInvalid(format!(
                "buf_h {buf_h} < active_h {active_h}"
            )));
        }

        Ok(Self {
            subtype,
            cfa,
            bits_per_pixel,
            image_type,
            reserved_attr,
            byte_stride,
            even_w,
            buf_h,
            active_w,
            active_h,
        })
    }

    /// Exact byte length of the 16-bit LE Bayer pixel payload (`byte_stride * buf_h`).
    pub fn pixel_bytes_len(&self) -> Result<usize> {
        (self.byte_stride as usize)
            .checked_mul(self.buf_h as usize)
            .ok_or_else(|| X5Error::RawTrailerInvalid("pixel payload size overflow".to_string()))
    }

    /// Exact expected `.RAW` / `.DAK` file length (`byte_stride * buf_h + 512`).
    pub fn expected_file_len(&self) -> Result<usize> {
        self.pixel_bytes_len()?
            .checked_add(RAW_TRAILER_SIZE)
            .ok_or_else(|| X5Error::RawTrailerInvalid("total RAW size overflow".to_string()))
    }
}

/// Validated `DSCFxxxx.RAW` / `DSCFxxxx.DAK` view splitting pixels and 512-byte `{iCatCh}` footer.
#[derive(Debug, Clone, Copy)]
pub struct ParsedRaw<'a> {
    pub pixels_le: &'a [u8],
    pub trailer: IcatchTrailer,
}

/// Parse and strictly validate a complete `DSCFxxxx.RAW` or `DSCFxxxx.DAK` file (`SPEC.md` §6.1).
pub fn parse_raw_file(raw_bytes: &[u8]) -> Result<ParsedRaw<'_>> {
    if raw_bytes.len() <= RAW_TRAILER_SIZE {
        return Err(X5Error::RawTrailerInvalid(format!(
            "file is {} bytes (must exceed 512-byte {{iCatCh}} trailer)",
            raw_bytes.len()
        )));
    }
    let split = raw_bytes.len() - RAW_TRAILER_SIZE;
    let trailer = IcatchTrailer::parse(&raw_bytes[split..])?;
    let expected = trailer.expected_file_len()?;
    if raw_bytes.len() != expected {
        return Err(X5Error::RawSizeMismatch {
            expected,
            actual: raw_bytes.len(),
        });
    }
    Ok(ParsedRaw {
        pixels_le: &raw_bytes[..split],
        trailer,
    })
}

/// Build a canonical 512-byte `{iCatCh}` trailer matching `icatImgFileWrite` (`VA 0x401a21d4`).
/// Useful for round-trip tests and diagnostic tooling.
pub fn encode_icatch_trailer(active_w: u16, active_h: u16, cfa: CfaPattern) -> Result<[u8; 512]> {
    if active_w == 0 || active_h == 0 {
        return Err(X5Error::RawTrailerInvalid(
            "active dimensions must be non-zero".to_string(),
        ));
    }
    let even_w = (active_w as u32 + 1) & !1;
    let byte_stride_u32 = even_w * 2;
    if byte_stride_u32 > u16::MAX as u32 {
        return Err(X5Error::RawTrailerInvalid(format!(
            "byte_stride {byte_stride_u32} exceeds u16::MAX"
        )));
    }
    let byte_stride = byte_stride_u32 as u16;
    let mut t = [0u8; RAW_TRAILER_SIZE];
    t[0..8].copy_from_slice(&ICATCH_MAGIC);
    t[0x08] = 0x00;
    t[0x09] = cfa as u8;
    t[0x0A] = ICATCH_BPP_16;
    t[0x0B] = ICATCH_TYPE_BAYER_RAW;
    t[0x10..0x12].copy_from_slice(&byte_stride.to_le_bytes());
    t[0x12..0x14].copy_from_slice(&active_h.to_le_bytes());
    t[0x14..0x16].copy_from_slice(&active_w.to_le_bytes());
    t[0x16..0x18].copy_from_slice(&active_h.to_le_bytes());
    Ok(t)
}

// ---------------------------------------------------------------------------
// DNG 1.4 `OpcodeList2` (`GainMap`) & `OpcodeList3` (`WarpRectilinear`) (BE!)
// ---------------------------------------------------------------------------

const DNG_OPCODE_WARP_RECTILINEAR: u32 = 1;
const DNG_OPCODE_GAIN_MAP: u32 = 9;
const DNG_OPCODE_SPEC_1_3_0_0: [u8; 4] = [1, 3, 0, 0];
const DNG_OPCODE_FLAG_OPTIONAL: u32 = 1;

/// Encode four big-endian DNG 1.4 `GainMap` opcodes (Opcode ID `9`, version `1.3.0.0`, `flags = 1`)
/// for `OpcodeList2` (`51009`), one per 2x2 Bayer phase `(Top, Left) in {(0,0),(0,1),(1,0),(1,1)}`
/// with edge-clamped resampling over `[0, 0, active_h, active_w]` (`SPEC.md` §6.3).
pub fn encode_opcode_list2_gain_maps(
    table: &LscTable,
    cfa: CfaPattern,
    active_w: u32,
    active_h: u32,
    max_gain: f32,
) -> Result<Vec<u8>> {
    if table.is_template_placeholder() {
        return Err(X5Error::LscInvalid(format!(
            "{}: refusing to encode uncalibrated 0x6FFE template placeholder as GainMap",
            table.name
        )));
    }
    let map_points_v = table.grid_h as u32;
    let map_points_h = table.grid_w as u32;
    let spacing_v = 1.0f64 / ((map_points_v - 1) as f64);
    let spacing_h = 1.0f64 / ((map_points_h - 1) as f64);

    let gain_bytes = (map_points_v as usize)
        .checked_mul(map_points_h as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| X5Error::LscInvalid("GainMap payload overflow".to_string()))?;
    // 10 x u32 (40) + 4 x f64 (32) + 1 x u32 MapPlanes (4) + V*H*4 f32 gains = 76 + gain_bytes.
    let param_bytes = 76usize
        .checked_add(gain_bytes)
        .ok_or_else(|| X5Error::LscInvalid("GainMap parameter length overflow".to_string()))?;
    let param_bytes_u32 = u32::try_from(param_bytes)
        .map_err(|_| X5Error::LscInvalid("GainMap parameter length > u32::MAX".to_string()))?;

    let phases: [(u32, u32); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];
    let chan_map = cfa.lsc_channel_for_phase();

    let mut out = Vec::with_capacity(4 + 4 * (16 + param_bytes));
    out.extend_from_slice(&4u32.to_be_bytes()); // OpcodeCount = 4

    for (&(top, left), &ch) in phases.iter().zip(chan_map.iter()) {
        let gains = table.resample_channel_edge_clamped(ch, active_w, active_h, max_gain)?;
        debug_assert_eq!(gains.len() * 4, gain_bytes);

        // Opcode header (16 B, big-endian)
        out.extend_from_slice(&DNG_OPCODE_GAIN_MAP.to_be_bytes());
        out.extend_from_slice(&DNG_OPCODE_SPEC_1_3_0_0);
        out.extend_from_slice(&DNG_OPCODE_FLAG_OPTIONAL.to_be_bytes());
        out.extend_from_slice(&param_bytes_u32.to_be_bytes());

        // GainMap VariableParameters (big-endian, Adobe DNG 1.4 §7 pp. 86–87)
        out.extend_from_slice(&top.to_be_bytes()); // Top
        out.extend_from_slice(&left.to_be_bytes()); // Left
        out.extend_from_slice(&active_h.to_be_bytes()); // Bottom
        out.extend_from_slice(&active_w.to_be_bytes()); // Right
        out.extend_from_slice(&0u32.to_be_bytes()); // Plane = 0
        out.extend_from_slice(&1u32.to_be_bytes()); // Planes = 1
        out.extend_from_slice(&2u32.to_be_bytes()); // RowPitch = 2
        out.extend_from_slice(&2u32.to_be_bytes()); // ColPitch = 2
        out.extend_from_slice(&map_points_v.to_be_bytes()); // MapPointsV (60)
        out.extend_from_slice(&map_points_h.to_be_bytes()); // MapPointsH (80)
        out.extend_from_slice(&spacing_v.to_be_bytes()); // MapSpacingV (1/59)
        out.extend_from_slice(&spacing_h.to_be_bytes()); // MapSpacingH (1/79)
        out.extend_from_slice(&0.0f64.to_be_bytes()); // MapOriginV (0.0)
        out.extend_from_slice(&0.0f64.to_be_bytes()); // MapOriginH (0.0)
        out.extend_from_slice(&1u32.to_be_bytes()); // MapPlanes = 1
        for g in gains {
            out.extend_from_slice(&g.to_be_bytes());
        }
    }
    Ok(out)
}

/// Encode a big-endian DNG 1.4 `WarpRectilinear` opcode (Opcode ID `1`, version `1.3.0.0`,
/// `flags = 1` optional, 3 RGB planes) for `OpcodeList3` (`51022` / `0xC74E`, `SPEC.md` §6.4).
pub fn encode_opcode_list3_warp_rectilinear(params: &WarpRectilinearParams) -> Result<Vec<u8>> {
    if !params.center_x.is_finite()
        || !params.center_y.is_finite()
        || !(0.0..=1.0).contains(&params.center_x)
        || !(0.0..=1.0).contains(&params.center_y)
    {
        return Err(X5Error::LeniqInvalid(
            "WarpRectilinear optical center outside [0.0, 1.0]".to_string(),
        ));
    }
    // NumPlanes (4) + 3 * 6 * f64 (144) + cx,cy 2 * f64 (16) = 164 bytes.
    const PARAM_BYTES: u32 = 4 + 3 * 6 * 8 + 2 * 8;
    let mut out = Vec::with_capacity(4 + 16 + PARAM_BYTES as usize);
    out.extend_from_slice(&1u32.to_be_bytes()); // OpcodeCount = 1
    out.extend_from_slice(&DNG_OPCODE_WARP_RECTILINEAR.to_be_bytes());
    out.extend_from_slice(&DNG_OPCODE_SPEC_1_3_0_0);
    out.extend_from_slice(&DNG_OPCODE_FLAG_OPTIONAL.to_be_bytes());
    out.extend_from_slice(&PARAM_BYTES.to_be_bytes());
    out.extend_from_slice(&3u32.to_be_bytes()); // NumPlanes = 3
    for plane in &params.planes {
        for &kr in plane {
            if !kr.is_finite() {
                return Err(X5Error::LeniqInvalid(
                    "non-finite WarpRectilinear radial coefficient".to_string(),
                ));
            }
            out.extend_from_slice(&kr.to_be_bytes());
        }
        out.extend_from_slice(&0.0f64.to_be_bytes()); // kt0 = 0
        out.extend_from_slice(&0.0f64.to_be_bytes()); // kt1 = 0
    }
    out.extend_from_slice(&params.center_x.to_be_bytes());
    out.extend_from_slice(&params.center_y.to_be_bytes());
    Ok(out)
}

// ---------------------------------------------------------------------------
// Fujifilm X half (`X-HF1`) Ver.2.00 dual-illuminant DNG 1.4 color & Film Sim profile (§6.2)
// ---------------------------------------------------------------------------

/// StdA (`CalibrationIlluminant1 = 17`, 2856 K) CIE XYZ -> X-HF1 linear camera matrix (`x 10000`),
/// derived from the X half Ver.2.00 ISP linear color characterization (identical to in-camera `C2`).
pub const COLOR_MATRIX1_STDA: [SRational; 9] = [
    SRational::new(9534, 10000),
    SRational::new(-2571, 10000),
    SRational::new(-2395, 10000),
    SRational::new(-7079, 10000),
    SRational::new(17626, 10000),
    SRational::new(422, 10000),
    SRational::new(-1655, 10000),
    SRational::new(2797, 10000),
    SRational::new(5655, 10000),
];

/// D65 (`CalibrationIlluminant2 = 21`, 6504 K) CIE XYZ -> X-HF1 linear camera matrix (`x 10000`),
/// derived from the X half Ver.2.00 ISP linear color characterization (identical to in-camera `C2`).
pub const COLOR_MATRIX2_D65: [SRational; 9] = [
    SRational::new(6110, 10000),
    SRational::new(-749, 10000),
    SRational::new(-1132, 10000),
    SRational::new(-5919, 10000),
    SRational::new(15361, 10000),
    SRational::new(243, 10000),
    SRational::new(-3582, 10000),
    SRational::new(5374, 10000),
    SRational::new(3915, 10000),
];

/// D50 `ForwardMatrix1` (`50964`) / `ForwardMatrix2` (`50965`): white-balanced linear camera RGB
/// -> CIE XYZ D50 (`M_sRGB->D50 * CCM_PROVIA`; row sums `[9642, 10000, 8249] / 10000 = D50`, 0.0
/// white-point error, median `ΔE00 = 0.0032`, byte-identical to in-camera `C2`).
pub const FORWARD_MATRIX_D50: [SRational; 9] = [
    SRational::new(7372, 10000),
    SRational::new(-421, 10000),
    SRational::new(2691, 10000),
    SRational::new(2832, 10000),
    SRational::new(6350, 10000),
    SRational::new(818, 10000),
    SRational::new(2085, 10000),
    SRational::new(-7058, 10000),
    SRational::new(13222, 10000),
];

/// Fallback D65 `AsShotNeutral` `[1/g_R, 1.0, 1/g_B]` matching X-HF1 6504 K WB locus
/// (`[3825, 10000, 6232] / 10000`, byte-identical to in-camera `C2`).
pub const DEFAULT_D65_AS_SHOT_NEUTRAL: [URational; 3] = [
    URational::new(3825, 10000),
    URational::new(10000, 10000),
    URational::new(6232, 10000),
];

/// Embedded DNG 1.4 `ProfileName` (`50936` / `0xC6F8`) shared by in-camera and offline DNGs.
pub const XHF1_DNG_PROFILE_NAME: &str = "Fujifilm X half";

/// Map Fujifilm MakerNote `FilmMode` (`0x1401`, emitted by stock X-HF1 `0x40537784..0x405377e4`)
/// onto the exact `AsShotProfileName` (`50934`) emitted by in-camera `v2.0.0-x.5.1` (`C2` + `C3b`).
///
/// X-HF1 color `FilmMode` encodings: `0x0000` PROVIA/Standard (`"Fujifilm X half"`),
/// `0x0200` Velvia/Vivid, `0x0120` ASTIA/Soft, `0x0600` CLASSIC CHROME, `0x0B00` REALA ACE,
/// `0x0800` CLASSIC Neg., `0x0A00` NOSTALGIC Neg., `0x0700` ETERNA/Cinema.
pub const fn fuji_film_mode_profile_name(film_mode: u16) -> Option<&'static str> {
    match film_mode {
        0x0000 => Some(XHF1_DNG_PROFILE_NAME),
        0x0100 | 0x0110 | 0x0120 | 0x0130 => Some("Fujifilm X half - ASTIA/Soft"),
        0x0200 | 0x0300 => Some("Fujifilm X half - Velvia/Vivid"),
        0x0600 => Some("Fujifilm X half - CLASSIC CHROME"),
        0x0700 => Some("Fujifilm X half - ETERNA/Cinema"),
        0x0800 => Some("Fujifilm X half - CLASSIC Neg."),
        0x0A00 => Some("Fujifilm X half - NOSTALGIC Neg."),
        0x0B00 => Some("Fujifilm X half - REALA ACE"),
        _ => None,
    }
}

/// Map Fujifilm MakerNote `Saturation` (`0x1003`, emitted by stock X-HF1 `0x405376d8..0x40537730`)
/// for the 5 monochrome and sepia Film Simulations onto the exact `AsShotProfileName` (`50934`)
/// emitted by in-camera `v2.0.0-x.5.1` (`C2` + `C3b`).
///
/// X-HF1 monochrome/sepia `0x1003` encodings: `0x0500` `ACROS`, `0x0502` `ACROS+Ye Filter`,
/// `0x0501` `ACROS+R Filter`, `0x0503` `ACROS+G Filter`, and `0x0310` `Sepia`.
pub const fn fuji_saturation_profile_name(saturation: u16) -> Option<&'static str> {
    match saturation {
        0x0310 => Some("Fujifilm X half - Sepia"),
        0x0500 => Some("Fujifilm X half - ACROS"),
        0x0501 => Some("Fujifilm X half - ACROS+R Filter"),
        0x0502 => Some("Fujifilm X half - ACROS+Ye Filter"),
        0x0503 => Some("Fujifilm X half - ACROS+G Filter"),
        _ => None,
    }
}

/// Resolve the active Film Simulation `AsShotProfileName` (`50934`) across all 13 X half Film
/// Simulations (8 color via MakerNote `0x1401` + 5 monochrome/sepia via MakerNote `0x1003`).
pub const fn fuji_makernote_profile_name(
    film_mode: Option<u16>,
    saturation: Option<u16>,
) -> Option<&'static str> {
    if let Some(sat) = saturation {
        if let Some(name) = fuji_saturation_profile_name(sat) {
            return Some(name);
        }
    }
    match film_mode {
        Some(fm) => fuji_film_mode_profile_name(fm),
        None => None,
    }
}

/// Map EXIF `FNumber` (`f/2.8..f/11`, 1/3-EV stops) onto X-HF1 `curAvEntry` (`0..=12`), matching
/// firmware `LSC_GAIN = (85 - curAvEntry)%` (`0x401f3f10`).
pub fn xhf1_av_entry_for_f_number(f_number: Option<f64>) -> u32 {
    const STOPS: [f64; 13] = [
        2.8, 3.2, 3.6, 4.0, 4.5, 5.0, 5.6, 6.4, 7.1, 8.0, 9.0, 10.0, 11.0,
    ];
    let Some(f) = f_number.filter(|v| v.is_finite() && *v > 0.0) else {
        return 0;
    };
    let mut best = 0usize;
    let mut best_diff = f64::INFINITY;
    for (idx, &s) in STOPS.iter().enumerate() {
        let d = (f - s).abs();
        if d < best_diff {
            best_diff = d;
            best = idx;
        }
    }
    best as u32
}

/// Encode `BOOTLIQ:LSCIQ1.BIN` (`80×60×4` `(4e,12m)` mini-float) into a `77,172`-byte big-endian
/// DNG 1.4 `OpcodeList2` (`51009` / `0xC741`) with firmware radial aperture attenuation
/// `q8 = ((85 - av_entry) * 256) / 100`, `S(x,y) = 1 - ((256 - q8)/256) * r_norm^2`,
/// `gain = clamp(base_gain * S(x,y), 1.0, max_gain)` (`av_entry = 0..=12`, matching stock
/// `0x40102f1c..0x40102f7c` and in-camera `C3b` within `<= 1 ULP`).
pub fn encode_opcode_list2_bootliq_lsciq1(
    table: &LscTable,
    cfa: CfaPattern,
    active_w: u32,
    active_h: u32,
    av_entry: u32,
    max_gain: f32,
) -> Result<Vec<u8>> {
    if active_w < 2 || active_h < 2 {
        return Err(X5Error::LscInvalid(format!(
            "active raw region {active_w}x{active_h} too small for GainMap"
        )));
    }
    let cap = if max_gain.is_finite() && max_gain >= 1.0 {
        max_gain as f64
    } else {
        DEFAULT_MAX_LSC_GAIN as f64
    };
    // Fixed-point Q20 radial attenuation matching in-camera C3b (`patch_v1.rs` literal
    // `0x6bdb229a = round(2^52 / (256 * 9722))`) for the canonical 80×60 `BOOTLIQ:LSCIQ1` grid.
    const C3B_INV_AP_SCALE_80X60: u64 = 0x6bdb_229a;
    let av = av_entry.min(12);
    let q8 = ((85 - av) * 256) / 100;
    let drop_q8 = (256 - q8) as u64;
    let drop_frac = (256 - q8) as f64 / 256.0;
    let gw = table.grid_w as usize;
    let gh = table.grid_h as usize;
    let gxm = (gw - 1) as f64;
    let gym = (gh - 1) as f64;
    let r2_max = gxm * gxm + gym * gym;
    let spacing_v = 1.0f64 / gym;
    let spacing_h = 1.0f64 / gxm;
    let map_bytes = (gw * gh) * 4;
    let param_bytes = 76 + map_bytes;
    let mut out = Vec::with_capacity(4 + 4 * (16 + param_bytes));
    out.extend_from_slice(&4u32.to_be_bytes());
    let chan_for_phase = cfa.lsc_channel_for_phase();
    for (phase_idx, &(top, left)) in [(0u32, 0u32), (0, 1), (1, 0), (1, 1)].iter().enumerate() {
        let ch = chan_for_phase[phase_idx];
        out.extend_from_slice(&DNG_OPCODE_GAIN_MAP.to_be_bytes());
        out.extend_from_slice(&DNG_OPCODE_SPEC_1_3_0_0);
        out.extend_from_slice(&DNG_OPCODE_FLAG_OPTIONAL.to_be_bytes());
        out.extend_from_slice(&(param_bytes as u32).to_be_bytes());
        out.extend_from_slice(&top.to_be_bytes());
        out.extend_from_slice(&left.to_be_bytes());
        out.extend_from_slice(&active_h.to_be_bytes());
        out.extend_from_slice(&active_w.to_be_bytes());
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(&2u32.to_be_bytes());
        out.extend_from_slice(&2u32.to_be_bytes());
        out.extend_from_slice(&(gh as u32).to_be_bytes());
        out.extend_from_slice(&(gw as u32).to_be_bytes());
        out.extend_from_slice(&spacing_v.to_be_bytes());
        out.extend_from_slice(&spacing_h.to_be_bytes());
        out.extend_from_slice(&0.0f64.to_be_bytes());
        out.extend_from_slice(&0.0f64.to_be_bytes());
        out.extend_from_slice(&1u32.to_be_bytes());
        for y in 0..gh {
            let dy = 2.0 * (y as f64) - gym;
            for x in 0..gw {
                let dx = 2.0 * (x as f64) - gxm;
                let base_g = super::fif1::decode_minifloat_4e12m(table.samples[y * gw + x][ch]);
                let scale = if gw == 80 && gh == 60 {
                    let dxi = 2 * (x as i64) - 79;
                    let dyi = 2 * (y as i64) - 59;
                    let r2 = (dxi * dxi + dyi * dyi) as u64;
                    let s_q20 = (1u64 << 20) - ((drop_q8 * r2 * C3B_INV_AP_SCALE_80X60) >> 32);
                    (s_q20 as f64) / ((1u64 << 20) as f64)
                } else {
                    1.0 - drop_frac * ((dx * dx + dy * dy) / r2_max)
                };
                let g = (base_g * scale).clamp(1.0, cap) as f32;
                out.extend_from_slice(&g.to_be_bytes());
            }
        }
    }
    Ok(out)
}

/// X-HF1 fixed Fujinon 10.8 mm f/2.8 (32 mm eq.) prime lens constants.
const XHF1_FOCAL_LENGTH: URational = URational::new(108, 10);
const XHF1_FOCAL_LENGTH_35MM: u16 = 32;
const XHF1_LENS_INFO: [URational; 4] = [
    URational::new(108, 10),
    URational::new(108, 10),
    URational::new(28, 10),
    URational::new(28, 10),
];

// ---------------------------------------------------------------------------
// `raw2dng` conversion options, inputs, encoder, and integrity self-check
// ---------------------------------------------------------------------------

/// Options controlling offline `DSCFxxxx.RAW -> DSCFxxxx.DNG` DNG 1.4 encoding (`SPEC.md` §6).
#[derive(Debug, Clone)]
pub struct DngOptions {
    /// Original raw basename (e.g. `"DSCF0001.RAW"`) written to `OriginalRawFileName` (`50827`).
    /// Any leading directory components are stripped automatically so host paths never leak.
    pub original_filename: Option<String>,
    /// Override per-2x2-CFA `BlackLevel` (`50714` / `0xC61A`). Auto-detected from bit alignment if `None`.
    pub black_level: Option<[u16; 4]>,
    /// Override `WhiteLevel` (`50717`). Auto-detected (`4095` 12-bit LSB vs `65520`/`65535` MSB) if `None`.
    pub white_level: Option<u16>,
    /// Override TIFF `Orientation` (`274`, `1..=8`). Propagated from paired JPEG (default `6`) if `None`.
    pub orientation: Option<u16>,
    /// Subtract matching `.DAK` dark frame when supplied (`default: true`, `SPEC.md` §6.1).
    pub subtract_dak: bool,
    /// Upper clamp applied to decoded `LSCIQ` minifloat corner gains (`default: 4.0`, `§6.3`).
    pub max_lsc_gain: f32,
    /// Emit opt-in `OpcodeList3` `WarpRectilinear` when `LENIQ.BIN` is supplied (`default: false`, `§6.4`).
    pub embed_warp: bool,
}

impl Default for DngOptions {
    fn default() -> Self {
        Self {
            original_filename: None,
            black_level: None,
            white_level: None,
            orientation: None,
            subtract_dak: true,
            max_lsc_gain: DEFAULT_MAX_LSC_GAIN,
            embed_warp: false,
        }
    }
}

/// Optional companion inputs for a single `DSCFxxxx.RAW` conversion (`SPEC.md` §6.1).
#[derive(Debug, Default, Clone, Copy)]
pub struct Raw2DngInputs<'a> {
    /// Required `DSCFxxxx.RAW` bytes (16-bit LE Bayer + 512-B `{iCatCh}` footer).
    pub raw_bytes: &'a [u8],
    /// Optional Long Exposure NR `DSCFxxxx.DAK` dark-frame bytes.
    pub dak_bytes: Option<&'a [u8]>,
    /// Optional paired `DSCFxxxx.JPG` bytes for EXIF/GPS/WB/Film-Sim metadata.
    pub jpeg_bytes: Option<&'a [u8]>,
    /// Optional `A:\RO_RES\IQ\LSCIQ.BIN` `FIF1` archive for `OpcodeList2` `GainMap`.
    pub lsciq_bytes: Option<&'a [u8]>,
    /// Optional `A:\RO_RES\IQ\LENIQ.BIN` `FIF1` archive for `OpcodeList3` `WarpRectilinear`
    /// (and fallback `LSCIQ2..3.BIN` shading if `lsciq_bytes` is omitted).
    pub leniq_bytes: Option<&'a [u8]>,
}

/// Completed DNG 1.4 output plus verified conversion receipt.
#[derive(Debug, Clone)]
pub struct Raw2DngOutput {
    pub dng_bytes: Vec<u8>,
    pub trailer: IcatchTrailer,
    pub orientation: u16,
    pub black_level: [u16; 4],
    pub white_level: u16,
    pub raw_data_unique_id: [u8; 16],
    pub dak_subtracted: bool,
    pub lsc_table_applied: Option<String>,
    pub warp_applied: bool,
    pub exif_embedded: bool,
    pub gps_embedded: bool,
}

/// Auto-detect Sony IMX283 12-bit LSB (`4095`, factory OB `200`) vs 14-bit (`16383`, OB `800`) vs
/// 16-bit MSB (`65520`/`65535`, factory OB `200 << 4 = 3200`, matching X-HF1 `0x402cd9a0` /
/// `0x4060f688` and in-camera `v2.0.0-x.5.1` `C2`) from the unpacked 16-bit LE buffer (`§6.2`).
fn detect_levels(
    pixels_le: &[u8],
    trailer: &IcatchTrailer,
    black_override: Option<[u16; 4]>,
    white_override: Option<u16>,
) -> ([u16; 4], u16) {
    let mut max_val = 0u16;
    let mut low4_or = 0u16;
    for pair in pixels_le.chunks_exact(2) {
        let v = u16::from_le_bytes([pair[0], pair[1]]);
        if v > max_val {
            max_val = v;
        }
        low4_or |= v & 0x000F;
    }

    // Detect 12-bit `[0..4095]` left-shifted by 4 into a 16-bit container (`low4_or == 0`,
    // `WhiteLevel = 0xFFF0 = 65520`) BEFORE `max_val <= 4095 / 16383` so pitch-dark / lens-cap
    // `4864×3648` X-HF1 frames (`max_val <= 4095`) and dark 16-bit MSB frames (`max_val <= 16383`)
    // never misclassify as 12-bit LSB or 14-bit.
    let is_native_xhf1_msb = trailer.bits_per_pixel == 16
        && trailer.active_w == 4_864
        && trailer.active_h == 3_648
        && low4_or == 0;

    let white =
        white_override.unwrap_or(if is_native_xhf1_msb || (low4_or == 0 && max_val > 4_095) {
            65_520
        } else if max_val <= 4_095 {
            4_095
        } else if max_val <= 16_383 {
            16_383
        } else {
            65_535
        });

    let black = black_override.unwrap_or(if white <= 4_095 {
        [200, 200, 200, 200]
    } else if white <= 16_383 {
        [800, 800, 800, 800]
    } else {
        [3_200, 3_200, 3_200, 3_200]
    });

    (black, white)
}

/// Subtract matching `.DAK` dark frame: `clamp(raw[y,x] - dak[y,x] + pedestal[phase], 0, 65535)`.
fn subtract_dark_frame(
    raw: &ParsedRaw<'_>,
    dak_bytes: &[u8],
    black_level: [u16; 4],
) -> Result<Vec<u8>> {
    let dak = parse_raw_file(dak_bytes).map_err(|e| X5Error::DakMismatch(e.to_string()))?;
    if dak.trailer.byte_stride != raw.trailer.byte_stride
        || dak.trailer.buf_h != raw.trailer.buf_h
        || dak.trailer.active_w != raw.trailer.active_w
        || dak.trailer.active_h != raw.trailer.active_h
        || dak.trailer.cfa != raw.trailer.cfa
    {
        return Err(X5Error::DakMismatch(format!(
            "RAW ({}x{} stride {} {}) != DAK ({}x{} stride {} {})",
            raw.trailer.active_w,
            raw.trailer.active_h,
            raw.trailer.byte_stride,
            raw.trailer.cfa.as_str(),
            dak.trailer.active_w,
            dak.trailer.active_h,
            dak.trailer.byte_stride,
            dak.trailer.cfa.as_str(),
        )));
    }

    let even_w = raw.trailer.even_w as usize;
    let buf_h = raw.trailer.buf_h as usize;
    let mut out = vec![0u8; raw.pixels_le.len()];
    for y in 0..buf_h {
        let row_phase = (y & 1) * 2;
        let row_off = y * even_w * 2;
        for x in 0..even_w {
            let off = row_off + x * 2;
            let rv = u16::from_le_bytes([raw.pixels_le[off], raw.pixels_le[off + 1]]) as i32;
            let dv = u16::from_le_bytes([dak.pixels_le[off], dak.pixels_le[off + 1]]) as i32;
            let ped = black_level[row_phase + (x & 1)] as i32;
            let corrected = (rv - dv + ped).clamp(0, u16::MAX as i32) as u16;
            let bytes = corrected.to_le_bytes();
            out[off] = bytes[0];
            out[off + 1] = bytes[1];
        }
    }
    Ok(out)
}

/// Resolve portrait-aware TIFF `Orientation` (`274`) for the vertically mounted IMX283 (`§6.2`).
fn resolve_orientation(
    override_orientation: Option<u16>,
    exif_orientation: Option<u16>,
    trailer: &IcatchTrailer,
) -> Result<u16> {
    if let Some(o) = override_orientation {
        if !(1..=8).contains(&o) {
            return Err(X5Error::DngSelfCheck(format!(
                "invalid Orientation override {o} (expected 1..=8)"
            )));
        }
        return Ok(o);
    }
    // Native IMX283 readout is landscape (4864x3648) mounted vertically in X-HF1; default upright
    // vertical hold rotates 90 deg CW (`Orientation = 6`) into 3648x4864 3:4 portrait.
    if trailer.even_w >= trailer.buf_h {
        Ok(match exif_orientation {
            // Paired X-HF1 JPEG already baked vertical hold as `1`: rotate un-rotated sensor 90 CW.
            None | Some(1) => 6,
            Some(3) => 8,
            // Preserve explicit portrait orientations (6 or 8) directly when reported un-baked.
            Some(o @ (2 | 4 | 5 | 6 | 7 | 8)) => o,
            Some(_) => 6,
        })
    } else {
        Ok(exif_orientation.unwrap_or(1))
    }
}

fn sanitize_basename(name: &str) -> Option<String> {
    let base = name.rsplit(['/', '\\']).next()?;
    if base.is_empty()
        || base.len() > 128
        || base == "."
        || base == ".."
        || !base.bytes().all(|b| (0x20..=0x7E).contains(&b))
    {
        return None;
    }
    Some(base.to_string())
}

fn build_fuji_xmp(exif: &ExifMetadata) -> Option<Vec<u8>> {
    if exif.fuji_film_mode.is_none()
        && exif.fuji_saturation.is_none()
        && exif.fuji_grain_roughness.is_none()
        && exif.fuji_grain_size.is_none()
        && exif.fuji_white_balance.is_none()
    {
        return None;
    }
    let mut attrs = String::new();
    if let Some(fm) = exif.fuji_film_mode {
        attrs.push_str(&format!(" x5:FujiFilmMode=\"0x{fm:04x}\""));
    }
    if let Some(sat) = exif.fuji_saturation {
        attrs.push_str(&format!(" x5:FujiSaturation=\"0x{sat:04x}\""));
    }
    if let Some(gr) = exif.fuji_grain_roughness {
        attrs.push_str(&format!(" x5:FujiGrainRoughness=\"{gr}\""));
    }
    if let Some(gs) = exif.fuji_grain_size {
        attrs.push_str(&format!(" x5:FujiGrainSize=\"{gs}\""));
    }
    if let Some(wb) = exif.fuji_white_balance {
        attrs.push_str(&format!(" x5:FujiWhiteBalance=\"0x{wb:04x}\""));
    }
    let xml = format!(
        "<?xpacket begin=\"\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\
<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\
<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\
<rdf:Description rdf:about=\"\" xmlns:x5=\"https://github.com/libimg/camera/ns/x5/1.0/\"{attrs}/>\
</rdf:RDF></x:xmpmeta><?xpacket end=\"r\"?>"
    );
    Some(xml.into_bytes())
}

/// Convert a single `DSCFxxxx.RAW` capture (and optional `.DAK`, `.JPG`, `LSCIQ.BIN`, `LENIQ.BIN`)
/// into a self-checked Adobe DNG 1.4 file (`SPEC.md` §6).
pub fn convert_raw_to_dng(
    inputs: &Raw2DngInputs<'_>,
    options: &DngOptions,
) -> Result<Raw2DngOutput> {
    let raw = parse_raw_file(inputs.raw_bytes)?;
    let (black_level, white_level) = detect_levels(
        raw.pixels_le,
        &raw.trailer,
        options.black_level,
        options.white_level,
    );
    if white_level == 0 || black_level.iter().any(|&b| b >= white_level) {
        return Err(X5Error::DngSelfCheck(format!(
            "invalid dynamic range: BlackLevel={black_level:?} must all be < WhiteLevel={white_level}"
        )));
    }

    // `RawDataUniqueID` (50781): first 16 bytes of SHA-256 of the source `.RAW` file (§6.5).
    let raw_sha = sha256_bytes(inputs.raw_bytes);
    let mut raw_data_unique_id = [0u8; 16];
    raw_data_unique_id.copy_from_slice(&raw_sha[..16]);

    // Optional `.DAK` dark-frame subtraction (§6.1).
    let subtracted_buf = match (inputs.dak_bytes, options.subtract_dak) {
        (Some(dak), true) => Some(subtract_dark_frame(&raw, dak, black_level)?),
        _ => None,
    };
    let dak_subtracted = subtracted_buf.is_some();
    let final_pixels: &[u8] = subtracted_buf.as_deref().unwrap_or(raw.pixels_le);

    // Optional paired JPEG EXIF / GPS / Fujifilm MakerNote (§6.1).
    let exif = match inputs.jpeg_bytes {
        Some(jpg) => Some(super::exif::parse_jpeg_exif(jpg)?),
        None => None,
    };
    let f_number_f64 = exif
        .as_ref()
        .and_then(|e| e.f_number)
        .and_then(URational::to_f64);
    let orientation = resolve_orientation(
        options.orientation,
        exif.as_ref().and_then(|e| e.orientation),
        &raw.trailer,
    )?;

    // Optional `LSCIQ.BIN` / `LENIQ.BIN` -> `OpcodeList2` (`GainMap`) & `OpcodeList3` (`WarpRectilinear`).
    let lsc_archive = match inputs.lsciq_bytes {
        Some(b) => Some(LscArchive::parse(b)?),
        None => None,
    };
    let leniq_archive = match inputs.leniq_bytes {
        Some(b) => Some(LeniqArchive::parse(b)?),
        None => None,
    };

    let selected_lsc: Option<&LscTable> = lsc_archive
        .as_ref()
        .and_then(|a| a.select_table(f_number_f64))
        .or_else(|| {
            leniq_archive
                .as_ref()
                .and_then(|a| a.select_lsc_table(f_number_f64))
        });

    let mut lsc_table_applied = None;
    let opcode_list2 = if let Some(table) =
        selected_lsc.filter(|_| raw.trailer.active_w >= 2 && raw.trailer.active_h >= 2)
    {
        lsc_table_applied = Some(table.name.clone());
        if table.name == "LSCIQ1.BIN" {
            let av = xhf1_av_entry_for_f_number(f_number_f64);
            Some(encode_opcode_list2_bootliq_lsciq1(
                table,
                raw.trailer.cfa,
                raw.trailer.active_w as u32,
                raw.trailer.active_h as u32,
                av,
                options.max_lsc_gain,
            )?)
        } else {
            Some(encode_opcode_list2_gain_maps(
                table,
                raw.trailer.cfa,
                raw.trailer.active_w as u32,
                raw.trailer.active_h as u32,
                options.max_lsc_gain,
            )?)
        }
    } else {
        None
    };

    let opcode_list3 = if options.embed_warp {
        let warp = if let Some(ref leniq) = leniq_archive {
            leniq.fit_warp_rectilinear(f_number_f64)?
        } else {
            WarpRectilinearParams::XHF1_FACTORY_LDC0_CA0
        };
        Some(encode_opcode_list3_warp_rectilinear(&warp)?)
    } else {
        None
    };
    let warp_applied = opcode_list3.is_some();

    // Assemble SubIFDs (ExifIFD + optional GPSInfo) and primary IFD0.
    let exif_entries = build_exif_ifd_entries(exif.as_ref());
    let gps_entries = exif
        .as_ref()
        .and_then(|e| e.gps.as_ref())
        .map(build_gps_ifd_entries)
        .filter(|v| !v.is_empty());
    let exif_embedded = exif.is_some();
    let gps_embedded = gps_entries.is_some();

    let mut ifd0 = Vec::<TiffTag>::with_capacity(44);
    ifd0.push(TiffTag::long(254, &[0])); // NewSubFileType: full-res primary raw
    ifd0.push(TiffTag::long(256, &[raw.trailer.even_w as u32])); // ImageWidth
    ifd0.push(TiffTag::long(257, &[raw.trailer.buf_h as u32])); // ImageLength
    ifd0.push(TiffTag::short(258, &[16])); // BitsPerSample = 16
    ifd0.push(TiffTag::short(259, &[1])); // Compression = 1 (unpacked 16-bit LE)
    ifd0.push(TiffTag::short(262, &[32803])); // PhotometricInterpretation = CFA
    ifd0.push(TiffTag::ascii(271, TARGET_CAMERA_MAKE));
    ifd0.push(TiffTag::ascii(272, TARGET_CAMERA_MODEL));
    ifd0.push(TiffTag::long(273, &[0])); // StripOffsets (patched after header layout)
    ifd0.push(TiffTag::short(274, &[orientation])); // Orientation
    ifd0.push(TiffTag::short(277, &[1])); // SamplesPerPixel = 1
    ifd0.push(TiffTag::long(278, &[raw.trailer.buf_h as u32])); // RowsPerStrip
    let strip_byte_count = u32::try_from(final_pixels.len())
        .map_err(|_| X5Error::DngSelfCheck("pixel strip exceeds 32-bit TIFF limit".to_string()))?;
    ifd0.push(TiffTag::long(279, &[strip_byte_count])); // StripByteCounts
    ifd0.push(TiffTag::rational(282, &[URational::new(300, 1)])); // XResolution
    ifd0.push(TiffTag::rational(283, &[URational::new(300, 1)])); // YResolution
    ifd0.push(TiffTag::short(284, &[1])); // PlanarConfiguration = Chunky
    ifd0.push(TiffTag::short(296, &[2])); // ResolutionUnit = Inch
    ifd0.push(TiffTag::ascii(
        305,
        &format!("x.5 raw2dng {}", env!("CARGO_PKG_VERSION")),
    ));
    if let Some(dt) = exif
        .as_ref()
        .and_then(|e| e.date_time.as_deref().or(e.date_time_original.as_deref()))
    {
        ifd0.push(TiffTag::ascii(306, dt));
    }
    if let Some(xmp) = exif.as_ref().and_then(build_fuji_xmp) {
        ifd0.push(TiffTag::byte(700, &xmp));
    }
    ifd0.push(TiffTag::short(33421, &[2, 2])); // CFARepeatPatternDim
    ifd0.push(TiffTag::byte(33422, &raw.trailer.cfa.tiff_cfa_bytes())); // CFAPattern
    ifd0.push(TiffTag::long(34665, &[0])); // ExifIFD pointer (patched after layout)
    if gps_entries.is_some() {
        ifd0.push(TiffTag::long(34853, &[0])); // GPSInfo pointer (patched after layout)
    }
    if dak_subtracted {
        ifd0.push(TiffTag::ascii(
            37395,
            "x.5 raw2dng: Long Exposure NR dark frame (.DAK) subtracted",
        ));
    }

    // DNG 1.4 tags (50706..51041)
    ifd0.push(TiffTag::byte(50706, &[1, 4, 0, 0])); // DNGVersion = 1.4.0.0
    ifd0.push(TiffTag::byte(50707, &[1, 3, 0, 0])); // DNGBackwardVersion = 1.3.0.0
    ifd0.push(TiffTag::ascii(50708, TARGET_UNIQUE_CAMERA_MODEL));
    ifd0.push(TiffTag::byte(50710, &[0, 1, 2])); // CFAPlaneColor = RGB
    ifd0.push(TiffTag::short(50711, &[1])); // CFALayout = Rectangular
    ifd0.push(TiffTag::short(50713, &[2, 2])); // BlackLevelRepeatDim (0xC619)
    ifd0.push(TiffTag::long(50714, &black_level.map(u32::from))); // BlackLevel (0xC61A)
    ifd0.push(TiffTag::long(50717, &[white_level as u32])); // WhiteLevel
    ifd0.push(TiffTag::rational(
        50718,
        &[URational::new(1, 1), URational::new(1, 1)],
    )); // DefaultScale
    ifd0.push(TiffTag::long(50719, &[0, 0])); // DefaultCropOrigin
    ifd0.push(TiffTag::long(
        50720,
        &[raw.trailer.active_w as u32, raw.trailer.active_h as u32],
    )); // DefaultCropSize
    ifd0.push(TiffTag::srational(50721, &COLOR_MATRIX1_STDA)); // ColorMatrix1 (StdA)
    ifd0.push(TiffTag::srational(50722, &COLOR_MATRIX2_D65)); // ColorMatrix2 (D65)
    ifd0.push(TiffTag::rational(
        50727,
        &[
            URational::new(1, 1),
            URational::new(1, 1),
            URational::new(1, 1),
        ],
    )); // AnalogBalance
    let as_shot_neutral = exif
        .as_ref()
        .and_then(|e| e.fuji_as_shot_neutral)
        .unwrap_or(DEFAULT_D65_AS_SHOT_NEUTRAL);
    ifd0.push(TiffTag::rational(50728, &as_shot_neutral)); // AsShotNeutral
    ifd0.push(TiffTag::rational(50734, &[URational::new(1, 1)])); // LinearResponseLimit
    if let Some(serial) = exif.as_ref().and_then(|e| e.body_serial_number.as_deref()) {
        ifd0.push(TiffTag::ascii(50735, serial)); // CameraSerialNumber
    }
    let lens_info = exif
        .as_ref()
        .and_then(|e| e.lens_specification)
        .unwrap_or(XHF1_LENS_INFO);
    ifd0.push(TiffTag::rational(50736, &lens_info)); // LensInfo
    ifd0.push(TiffTag::short(50778, &[17])); // CalibrationIlluminant1 = Standard light A
    ifd0.push(TiffTag::short(50779, &[21])); // CalibrationIlluminant2 = D65
    ifd0.push(TiffTag::byte(50781, &raw_data_unique_id)); // RawDataUniqueID
    if let Some(orig) = options
        .original_filename
        .as_deref()
        .and_then(sanitize_basename)
    {
        let mut nul_terminated = orig.into_bytes();
        nul_terminated.push(0);
        ifd0.push(TiffTag::byte(50827, &nul_terminated)); // OriginalRawFileName (UTF-8 + NUL)
    }
    ifd0.push(TiffTag::long(
        50829,
        &[
            0,
            0,
            raw.trailer.active_h as u32,
            raw.trailer.active_w as u32,
        ],
    )); // ActiveArea [top, left, bottom, right]
    if let Some(profile_name) = exif
        .as_ref()
        .and_then(|e| fuji_makernote_profile_name(e.fuji_film_mode, e.fuji_saturation))
    {
        ifd0.push(TiffTag::ascii(50934, profile_name)); // AsShotProfileName (active Film Sim)
    }
    ifd0.push(TiffTag::ascii(50936, XHF1_DNG_PROFILE_NAME)); // ProfileName
    ifd0.push(TiffTag::long(50941, &[0])); // ProfileEmbedPolicy = allow copying
    ifd0.push(TiffTag::srational(50964, &FORWARD_MATRIX_D50)); // ForwardMatrix1 (D50)
    ifd0.push(TiffTag::srational(50965, &FORWARD_MATRIX_D50)); // ForwardMatrix2 (D50)
    if let Some(op2) = opcode_list2 {
        ifd0.push(TiffTag::undefined(51009, op2)); // OpcodeList2 (4 x GainMap)
    }
    if let Some(op3) = opcode_list3 {
        ifd0.push(TiffTag::undefined(51022, op3)); // OpcodeList3 (0xC74E: WarpRectilinear)
    }

    let dng_bytes = serialize_dng_tiff(
        &mut ifd0,
        &exif_entries,
        gps_entries.as_deref(),
        final_pixels,
    )?;

    // Mandatory pre-finalize self-check (§6.5): TIFF header, sorted IFDs, in-bounds offsets,
    // bit-exact pixel round-trip, RawDataUniqueID match, and big-endian OpcodeList validation.
    verify_dng_integrity(&dng_bytes, final_pixels, &raw_data_unique_id)?;

    Ok(Raw2DngOutput {
        dng_bytes,
        trailer: raw.trailer,
        orientation,
        black_level,
        white_level,
        raw_data_unique_id,
        dak_subtracted,
        lsc_table_applied,
        warp_applied,
        exif_embedded,
        gps_embedded,
    })
}

fn build_exif_ifd_entries(exif: Option<&ExifMetadata>) -> Vec<TiffTag> {
    let mut tags = Vec::new();
    if let Some(e) = exif {
        if let Some(v) = e.exposure_time {
            tags.push(TiffTag::rational(0x829A, &[v]));
        }
        if let Some(v) = e.f_number {
            tags.push(TiffTag::rational(0x829D, &[v]));
        }
        if let Some(v) = e.exposure_program {
            tags.push(TiffTag::short(0x8822, &[v]));
        }
        if let Some(iso) = e.iso_speed {
            let iso16 = iso.min(u16::MAX as u32) as u16;
            tags.push(TiffTag::short(0x8827, &[iso16]));
            if iso > u16::MAX as u32 {
                tags.push(TiffTag::short(0x8830, &[3])); // RecommendedExposureIndex / ISO
                tags.push(TiffTag::long(0x8833, &[iso]));
            }
        }
        tags.push(TiffTag::undefined(0x9000, b"0231".to_vec())); // ExifVersion 2.31
        if let Some(ref s) = e.date_time_original {
            tags.push(TiffTag::ascii(0x9003, s));
        }
        if let Some(ref s) = e.date_time_digitized {
            tags.push(TiffTag::ascii(0x9004, s));
        }
        if let Some(ref s) = e.offset_time_original {
            tags.push(TiffTag::ascii(0x9011, s));
        }
        if let Some(v) = e.exposure_bias {
            tags.push(TiffTag::srational(0x9204, &[v]));
        }
        if let Some(v) = e.metering_mode {
            tags.push(TiffTag::short(0x9207, &[v]));
        }
        if let Some(v) = e.flash {
            tags.push(TiffTag::short(0x9209, &[v]));
        }
        tags.push(TiffTag::rational(
            0x920A,
            &[e.focal_length.unwrap_or(XHF1_FOCAL_LENGTH)],
        ));
        if let Some(ref s) = e.sub_sec_time_original {
            tags.push(TiffTag::ascii(0x9291, s));
        }
        if let Some(v) = e.white_balance {
            tags.push(TiffTag::short(0xA403, &[v]));
        }
        tags.push(TiffTag::short(
            0xA405,
            &[e.focal_length_35mm.unwrap_or(XHF1_FOCAL_LENGTH_35MM)],
        ));
        if let Some(ref s) = e.body_serial_number {
            tags.push(TiffTag::ascii(0xA431, s));
        }
        tags.push(TiffTag::rational(
            0xA432,
            &e.lens_specification.unwrap_or(XHF1_LENS_INFO),
        ));
        tags.push(TiffTag::ascii(
            0xA433,
            e.lens_make.as_deref().unwrap_or(TARGET_CAMERA_MAKE),
        ));
        tags.push(TiffTag::ascii(
            0xA434,
            e.lens_model.as_deref().unwrap_or("FUJINON 10.8mm f/2.8"),
        ));
    } else {
        tags.push(TiffTag::undefined(0x9000, b"0231".to_vec()));
        tags.push(TiffTag::rational(0x920A, &[XHF1_FOCAL_LENGTH]));
        tags.push(TiffTag::short(0xA405, &[XHF1_FOCAL_LENGTH_35MM]));
        tags.push(TiffTag::rational(0xA432, &XHF1_LENS_INFO));
        tags.push(TiffTag::ascii(0xA433, TARGET_CAMERA_MAKE));
        tags.push(TiffTag::ascii(0xA434, "FUJINON 10.8mm f/2.8"));
    }
    tags.sort_by_key(|t| t.tag);
    tags
}

fn build_gps_ifd_entries(gps: &GpsMetadata) -> Vec<TiffTag> {
    let mut tags = Vec::new();
    tags.push(TiffTag::byte(
        0x0000,
        &gps.version_id.unwrap_or([2, 3, 0, 0]),
    ));
    if let (Some(r), Some(lat)) = (gps.latitude_ref.as_deref(), gps.latitude.as_ref()) {
        tags.push(TiffTag::ascii(0x0001, r));
        tags.push(TiffTag::rational(0x0002, lat));
    }
    if let (Some(r), Some(lon)) = (gps.longitude_ref.as_deref(), gps.longitude.as_ref()) {
        tags.push(TiffTag::ascii(0x0003, r));
        tags.push(TiffTag::rational(0x0004, lon));
    }
    if let Some(alt) = gps.altitude {
        tags.push(TiffTag::byte(0x0005, &[gps.altitude_ref.unwrap_or(0)]));
        tags.push(TiffTag::rational(0x0006, &[alt]));
    }
    if let Some(ref ts) = gps.timestamp {
        tags.push(TiffTag::rational(0x0007, ts));
    }
    if let Some(ref ds) = gps.datestamp {
        tags.push(TiffTag::ascii(0x001D, ds));
    }
    tags.sort_by_key(|t| t.tag);
    tags
}

// ---------------------------------------------------------------------------
// Minimal deterministic little-endian TIFF 6.0 / DNG 1.4 writer & verifier
// ---------------------------------------------------------------------------

struct TiffTag {
    tag: u16,
    ty: u16,
    count: u32,
    bytes: Vec<u8>,
}

impl TiffTag {
    fn byte(tag: u16, data: &[u8]) -> Self {
        Self {
            tag,
            ty: 1,
            count: data.len() as u32,
            bytes: data.to_vec(),
        }
    }

    fn ascii(tag: u16, s: &str) -> Self {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        Self {
            tag,
            ty: 2,
            count: bytes.len() as u32,
            bytes,
        }
    }

    fn short(tag: u16, vals: &[u16]) -> Self {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            tag,
            ty: 3,
            count: vals.len() as u32,
            bytes,
        }
    }

    fn long(tag: u16, vals: &[u32]) -> Self {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            tag,
            ty: 4,
            count: vals.len() as u32,
            bytes,
        }
    }

    fn rational(tag: u16, vals: &[URational]) -> Self {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for v in vals {
            bytes.extend_from_slice(&v.num.to_le_bytes());
            bytes.extend_from_slice(&v.den.to_le_bytes());
        }
        Self {
            tag,
            ty: 5,
            count: vals.len() as u32,
            bytes,
        }
    }

    fn undefined(tag: u16, bytes: Vec<u8>) -> Self {
        Self {
            tag,
            ty: 7,
            count: bytes.len() as u32,
            bytes,
        }
    }

    fn srational(tag: u16, vals: &[SRational]) -> Self {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for v in vals {
            bytes.extend_from_slice(&v.num.to_le_bytes());
            bytes.extend_from_slice(&v.den.to_le_bytes());
        }
        Self {
            tag,
            ty: 10,
            count: vals.len() as u32,
            bytes,
        }
    }
}

fn pad4(buf: &mut Vec<u8>) {
    while !buf.len().is_multiple_of(4) {
        buf.push(0);
    }
}

/// Write a sorted IFD into `buf`, appending out-of-line values aligned to 4 bytes, and return the
/// IFD start offset plus a map of `(tag, value_field_file_offset)` for pointer fixups.
fn emit_ifd(buf: &mut Vec<u8>, tags: &[TiffTag]) -> Result<(u32, Vec<(u16, usize)>)> {
    pad4(buf);
    let ifd_off = u32::try_from(buf.len())
        .map_err(|_| X5Error::DngSelfCheck("IFD offset exceeds u32::MAX".to_string()))?;
    let count = u16::try_from(tags.len())
        .map_err(|_| X5Error::DngSelfCheck("IFD entry count exceeds u16::MAX".to_string()))?;
    buf.extend_from_slice(&count.to_le_bytes());

    let table_start = buf.len();
    buf.resize(table_start + tags.len() * 12 + 4, 0); // +4 for next_ifd = 0

    let mut value_slots = Vec::with_capacity(tags.len());
    for (i, t) in tags.iter().enumerate() {
        let eoff = table_start + i * 12;
        buf[eoff..eoff + 2].copy_from_slice(&t.tag.to_le_bytes());
        buf[eoff + 2..eoff + 4].copy_from_slice(&t.ty.to_le_bytes());
        buf[eoff + 4..eoff + 8].copy_from_slice(&t.count.to_le_bytes());
        value_slots.push((t.tag, eoff + 8));
        if t.bytes.len() <= 4 {
            buf[eoff + 8..eoff + 8 + t.bytes.len()].copy_from_slice(&t.bytes);
        } else {
            pad4(buf);
            let data_off = u32::try_from(buf.len()).map_err(|_| {
                X5Error::DngSelfCheck("tag payload offset exceeds u32::MAX".to_string())
            })?;
            buf[eoff + 8..eoff + 12].copy_from_slice(&data_off.to_le_bytes());
            buf.extend_from_slice(&t.bytes);
        }
    }
    Ok((ifd_off, value_slots))
}

fn serialize_dng_tiff(
    ifd0: &mut [TiffTag],
    exif_ifd: &[TiffTag],
    gps_ifd: Option<&[TiffTag]>,
    pixels_le: &[u8],
) -> Result<Vec<u8>> {
    ifd0.sort_by_key(|t| t.tag);
    let mut buf = Vec::with_capacity(pixels_le.len().saturating_add(96 * 1024));
    // TIFF 6.0 little-endian header: `"II"`, magic `42`, IFD0 offset `8`.
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());

    let (ifd0_off, slots) = emit_ifd(&mut buf, ifd0)?;
    debug_assert_eq!(ifd0_off, 8);

    let (exif_off, _) = emit_ifd(&mut buf, exif_ifd)?;
    let gps_off = match gps_ifd {
        Some(g) => Some(emit_ifd(&mut buf, g)?.0),
        None => None,
    };

    pad4(&mut buf);
    let strip_off = u32::try_from(buf.len())
        .map_err(|_| X5Error::DngSelfCheck("strip offset exceeds u32::MAX".to_string()))?;
    let total_len = buf
        .len()
        .checked_add(pixels_le.len())
        .ok_or_else(|| X5Error::DngSelfCheck("DNG size overflow".to_string()))?;
    let _ = u32::try_from(total_len).map_err(|_| {
        X5Error::DngSelfCheck("total DNG size exceeds 32-bit TIFF limit".to_string())
    })?;
    buf.extend_from_slice(pixels_le);

    for (tag, slot) in slots {
        match tag {
            273 => buf[slot..slot + 4].copy_from_slice(&strip_off.to_le_bytes()),
            34665 => buf[slot..slot + 4].copy_from_slice(&exif_off.to_le_bytes()),
            34853 => {
                if let Some(goff) = gps_off {
                    buf[slot..slot + 4].copy_from_slice(&goff.to_le_bytes());
                }
            }
            _ => {}
        }
    }

    Ok(buf)
}

/// Summary returned by [`verify_dng_integrity`] (`SPEC.md` §6.5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedDngSummary {
    pub width: u32,
    pub height: u32,
    pub active_area: [u32; 4],
    pub default_crop_size: [u32; 2],
    pub orientation: u16,
    pub cfa_pattern: [u8; 4],
    pub dng_version: [u8; 4],
    pub strip_offset: u32,
    pub strip_byte_count: u32,
    pub gain_map_count: u32,
    pub warp_opcode_count: u32,
}

/// Independently parse and validate a generated DNG 1.4 file (`SPEC.md` §6.5):
///
/// 1. Little-endian TIFF header (`II*\0`), strictly ascending unique tags in IFD0, ExifIFD, and
///    GPSInfo (when present), `next_ifd == 0`, and all out-of-line payloads in bounds.
/// 2. Bit-exact pixel strip round-trip against `expected_pixels_le`.
/// 3. `RawDataUniqueID` (`50781`) matches `expected_raw_uid`, `DNGVersion == 1.4.0.0`, and any
///    `OpcodeList2` / `OpcodeList3` payload parses cleanly as big-endian DNG 1.4 opcodes with
///    strictly positive finite `GainMap` values.
pub fn verify_dng_integrity(
    dng: &[u8],
    expected_pixels_le: &[u8],
    expected_raw_uid: &[u8; 16],
) -> Result<VerifiedDngSummary> {
    if dng.len() < 16 || &dng[0..4] != b"II\x2a\x00" {
        return Err(X5Error::DngSelfCheck(
            "invalid little-endian TIFF header".to_string(),
        ));
    }
    let ifd0_off = u32::from_le_bytes([dng[4], dng[5], dng[6], dng[7]]) as usize;
    let ifd0 = audit_sorted_ifd(dng, ifd0_off, "IFD0")?;

    let mut width = None;
    let mut height = None;
    let mut bps = None;
    let mut compression = None;
    let mut photo = None;
    let mut orientation = None;
    let mut strip_offset = None;
    let mut strip_byte_count = None;
    let mut cfa_pattern = None;
    let mut dng_version = None;
    let mut raw_uid = None;
    let mut active_area = None;
    let mut default_crop_size = None;
    let mut exif_ptr = None;
    let mut gps_ptr = None;
    let mut gain_map_count = 0u32;
    let mut warp_opcode_count = 0u32;

    let u32_le = |s: &[u8], o: usize| u32::from_le_bytes([s[o], s[o + 1], s[o + 2], s[o + 3]]);
    let u16_le = |s: &[u8], o: usize| u16::from_le_bytes([s[o], s[o + 1]]);

    for (tag, ty, cnt, val) in ifd0 {
        match tag {
            256 if ty == 4 && cnt == 1 => width = Some(u32_le(val, 0)),
            257 if ty == 4 && cnt == 1 => height = Some(u32_le(val, 0)),
            258 if ty == 3 && cnt == 1 => bps = Some(u16_le(val, 0)),
            259 if ty == 3 && cnt == 1 => compression = Some(u16_le(val, 0)),
            262 if ty == 3 && cnt == 1 => photo = Some(u16_le(val, 0)),
            273 if ty == 4 && cnt == 1 => strip_offset = Some(u32_le(val, 0)),
            274 if ty == 3 && cnt == 1 => orientation = Some(u16_le(val, 0)),
            279 if ty == 4 && cnt == 1 => strip_byte_count = Some(u32_le(val, 0)),
            33422 if ty == 1 && cnt == 4 => cfa_pattern = Some([val[0], val[1], val[2], val[3]]),
            34665 if ty == 4 && cnt == 1 => exif_ptr = Some(u32_le(val, 0) as usize),
            34853 if ty == 4 && cnt == 1 => gps_ptr = Some(u32_le(val, 0) as usize),
            50706 if ty == 1 && cnt == 4 => dng_version = Some([val[0], val[1], val[2], val[3]]),
            50713 if !(ty == 3 && cnt == 2 && u16_le(val, 0) == 2 && u16_le(val, 2) == 2) => {
                return Err(X5Error::DngSelfCheck(
                    "invalid BlackLevelRepeatDim (50713)".to_string(),
                ));
            }
            50714 if !(matches!(ty, 3..=5) && cnt == 4) => {
                return Err(X5Error::DngSelfCheck(
                    "invalid BlackLevel (50714) count/type".to_string(),
                ));
            }
            50715 => {
                return Err(X5Error::DngSelfCheck(
                    "unexpected BlackLevelDeltaH (50715) without repeat dim".to_string(),
                ));
            }
            50720 if ty == 4 && cnt == 2 => {
                default_crop_size = Some([u32_le(val, 0), u32_le(val, 4)]);
            }
            50781 if ty == 1 && cnt == 16 => {
                let mut id = [0u8; 16];
                id.copy_from_slice(val);
                raw_uid = Some(id);
            }
            50829 if ty == 4 && cnt == 4 => {
                active_area = Some([
                    u32_le(val, 0),
                    u32_le(val, 4),
                    u32_le(val, 8),
                    u32_le(val, 12),
                ]);
            }
            51009 if ty == 7 => gain_map_count = audit_opcode_list2(val)?,
            51022 if ty == 7 => warp_opcode_count = audit_opcode_list3(val)?,
            _ => {}
        }
    }

    if let Some(ep) = exif_ptr {
        let _ = audit_sorted_ifd(dng, ep, "ExifIFD")?;
    }
    if let Some(gp) = gps_ptr {
        let _ = audit_sorted_ifd(dng, gp, "GPSInfo")?;
    }

    let dng_version = dng_version
        .ok_or_else(|| X5Error::DngSelfCheck("missing DNGVersion (50706)".to_string()))?;
    if dng_version != [1, 4, 0, 0] {
        return Err(X5Error::DngSelfCheck(format!(
            "unexpected DNGVersion {dng_version:?}"
        )));
    }
    if bps != Some(16) || compression != Some(1) || photo != Some(32803) {
        return Err(X5Error::DngSelfCheck(
            "unexpected BitsPerSample/Compression/PhotometricInterpretation".to_string(),
        ));
    }
    let raw_uid = raw_uid
        .ok_or_else(|| X5Error::DngSelfCheck("missing RawDataUniqueID (50781)".to_string()))?;
    if &raw_uid != expected_raw_uid {
        return Err(X5Error::DngSelfCheck(
            "RawDataUniqueID mismatch".to_string(),
        ));
    }

    let so = strip_offset
        .ok_or_else(|| X5Error::DngSelfCheck("missing StripOffsets".to_string()))?
        as usize;
    let sbc = strip_byte_count
        .ok_or_else(|| X5Error::DngSelfCheck("missing StripByteCounts".to_string()))?
        as usize;
    let strip_end = so
        .checked_add(sbc)
        .ok_or_else(|| X5Error::DngSelfCheck("strip bounds overflow".to_string()))?;
    let strip = dng
        .get(so..strip_end)
        .ok_or_else(|| X5Error::DngSelfCheck("strip out of DNG bounds".to_string()))?;
    if strip != expected_pixels_le {
        return Err(X5Error::DngSelfCheck(
            "strip pixel round-trip mismatch".to_string(),
        ));
    }

    Ok(VerifiedDngSummary {
        width: width.ok_or_else(|| X5Error::DngSelfCheck("missing ImageWidth".to_string()))?,
        height: height.ok_or_else(|| X5Error::DngSelfCheck("missing ImageLength".to_string()))?,
        active_area: active_area
            .ok_or_else(|| X5Error::DngSelfCheck("missing ActiveArea".to_string()))?,
        default_crop_size: default_crop_size
            .ok_or_else(|| X5Error::DngSelfCheck("missing DefaultCropSize".to_string()))?,
        orientation: orientation
            .ok_or_else(|| X5Error::DngSelfCheck("missing Orientation".to_string()))?,
        cfa_pattern: cfa_pattern
            .ok_or_else(|| X5Error::DngSelfCheck("missing CFAPattern".to_string()))?,
        dng_version,
        strip_offset: so as u32,
        strip_byte_count: sbc as u32,
        gain_map_count,
        warp_opcode_count,
    })
}

type AuditedIfdEntry<'a> = (u16, u16, u32, &'a [u8]);

fn audit_sorted_ifd<'a>(
    dng: &'a [u8],
    ifd_off: usize,
    label: &str,
) -> Result<Vec<AuditedIfdEntry<'a>>> {
    let hdr = dng
        .get(ifd_off..ifd_off + 2)
        .ok_or_else(|| X5Error::DngSelfCheck(format!("{label}: IFD offset out of bounds")))?;
    let count = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
    if count == 0 {
        return Err(X5Error::DngSelfCheck(format!("{label}: empty IFD")));
    }
    let table_start = ifd_off + 2;
    let next_off = table_start
        .checked_add(count * 12)
        .ok_or_else(|| X5Error::DngSelfCheck(format!("{label}: table overflow")))?;
    let next_slice = dng
        .get(next_off..next_off + 4)
        .ok_or_else(|| X5Error::DngSelfCheck(format!("{label}: truncated IFD table")))?;
    if next_slice != [0, 0, 0, 0] {
        return Err(X5Error::DngSelfCheck(format!(
            "{label}: non-zero next_ifd pointer"
        )));
    }

    let mut prev_tag: Option<u16> = None;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let eoff = table_start + i * 12;
        let tag = u16::from_le_bytes([dng[eoff], dng[eoff + 1]]);
        let ty = u16::from_le_bytes([dng[eoff + 2], dng[eoff + 3]]);
        let cnt = u32::from_le_bytes([dng[eoff + 4], dng[eoff + 5], dng[eoff + 6], dng[eoff + 7]]);
        if let Some(p) = prev_tag {
            if tag <= p {
                return Err(X5Error::DngSelfCheck(format!(
                    "{label}: IFD tags not strictly sorted ({p} >= {tag})"
                )));
            }
        }
        prev_tag = Some(tag);
        let unit: usize = match ty {
            1 | 2 | 7 => 1,
            3 => 2,
            4 | 9 => 4,
            5 | 10 => 8,
            _ => {
                return Err(X5Error::DngSelfCheck(format!(
                    "{label}: unknown TIFF type {ty} on tag {tag}"
                )));
            }
        };
        let byte_len = (cnt as usize)
            .checked_mul(unit)
            .ok_or_else(|| X5Error::DngSelfCheck(format!("{label}: tag {tag} size overflow")))?;
        let val = if byte_len <= 4 {
            &dng[eoff + 8..eoff + 8 + byte_len]
        } else {
            let voff =
                u32::from_le_bytes([dng[eoff + 8], dng[eoff + 9], dng[eoff + 10], dng[eoff + 11]])
                    as usize;
            let vend = voff
                .checked_add(byte_len)
                .ok_or_else(|| X5Error::DngSelfCheck(format!("{label}: tag {tag} end overflow")))?;
            dng.get(voff..vend).ok_or_else(|| {
                X5Error::DngSelfCheck(format!("{label}: tag {tag} value out of bounds"))
            })?
        };
        out.push((tag, ty, cnt, val));
    }
    Ok(out)
}

fn audit_opcode_list2(buf: &[u8]) -> Result<u32> {
    if buf.len() < 4 {
        return Err(X5Error::DngSelfCheck("OpcodeList2 < 4 bytes".to_string()));
    }
    let count = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]);
    if count != 4 {
        return Err(X5Error::DngSelfCheck(format!(
            "OpcodeList2 count {count} != 4 GainMaps"
        )));
    }
    let mut pos = 4usize;
    for _ in 0..count {
        let hdr = buf
            .get(pos..pos + 16)
            .ok_or_else(|| X5Error::DngSelfCheck("truncated GainMap header".to_string()))?;
        let id = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let pbytes = u32::from_be_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
        if id != DNG_OPCODE_GAIN_MAP || pbytes < 76 {
            return Err(X5Error::DngSelfCheck("invalid GainMap opcode".to_string()));
        }
        pos += 16;
        let params = buf
            .get(pos..pos + pbytes)
            .ok_or_else(|| X5Error::DngSelfCheck("truncated GainMap parameters".to_string()))?;
        let mp_v = u32::from_be_bytes([params[32], params[33], params[34], params[35]]) as usize;
        let mp_h = u32::from_be_bytes([params[36], params[37], params[38], params[39]]) as usize;
        let mp_p = u32::from_be_bytes([params[72], params[73], params[74], params[75]]) as usize;
        let expected_pbytes = mp_v
            .checked_mul(mp_h)
            .and_then(|n| n.checked_mul(mp_p))
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(76))
            .ok_or_else(|| X5Error::DngSelfCheck("GainMap grid size overflow".to_string()))?;
        if expected_pbytes != pbytes {
            return Err(X5Error::DngSelfCheck(
                "GainMap grid byte mismatch".to_string(),
            ));
        }
        for gbytes in params[76..].chunks_exact(4) {
            let g = f32::from_be_bytes([gbytes[0], gbytes[1], gbytes[2], gbytes[3]]);
            if !g.is_finite() || g <= 0.0 {
                return Err(X5Error::DngSelfCheck(format!(
                    "invalid non-positive/NaN GainMap value {g}"
                )));
            }
        }
        pos += pbytes;
    }
    if pos != buf.len() {
        return Err(X5Error::DngSelfCheck(
            "trailing bytes in OpcodeList2".to_string(),
        ));
    }
    Ok(count)
}

fn audit_opcode_list3(buf: &[u8]) -> Result<u32> {
    if buf.len() < 4 {
        return Err(X5Error::DngSelfCheck("OpcodeList3 < 4 bytes".to_string()));
    }
    let count = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]);
    if count != 1 || buf.len() != 4 + 16 + 164 {
        return Err(X5Error::DngSelfCheck(
            "unexpected OpcodeList3 WarpRectilinear length".to_string(),
        ));
    }
    let id = u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]);
    let pbytes = u32::from_be_bytes([buf[16], buf[17], buf[18], buf[19]]);
    let nplanes = u32::from_be_bytes([buf[20], buf[21], buf[22], buf[23]]);
    if id != DNG_OPCODE_WARP_RECTILINEAR || pbytes != 164 || nplanes != 3 {
        return Err(X5Error::DngSelfCheck(
            "invalid WarpRectilinear opcode header".to_string(),
        ));
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::super::exif::parse_jpeg_exif;
    use super::*;

    fn trailer_for(w: u16, h: u16, bpp: u8) -> IcatchTrailer {
        IcatchTrailer {
            subtype: 0,
            cfa: CfaPattern::Rggb,
            bits_per_pixel: bpp,
            image_type: 0,
            reserved_attr: 0,
            byte_stride: w.saturating_mul(2),
            even_w: w,
            buf_h: h,
            active_w: w,
            active_h: h,
        }
    }

    fn le_bytes(samples: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn detect_levels_uses_factory_ob_and_classifies_dark_16bit_msb_before_12_and_14_bit() {
        let small = trailer_for(16, 12, 16);
        let native = trailer_for(4_864, 3_648, 16);

        assert_eq!(
            detect_levels(&le_bytes(&[200, 1_501, 4_095]), &small, None, None),
            ([200; 4], 4_095)
        );
        assert_eq!(
            detect_levels(&le_bytes(&[200, 1_503, 3_901]), &native, None, None),
            ([200; 4], 4_095)
        );
        assert_eq!(
            detect_levels(&le_bytes(&[800, 9_005, 15_001]), &small, None, None),
            ([800; 4], 16_383)
        );
        // Dark 16-bit MSB frame (low4_or == 0, 4095 < max <= 16383) must not become 14-bit.
        assert_eq!(
            detect_levels(&le_bytes(&[3_200, 6_400, 12_800]), &small, None, None),
            ([3_200; 4], 65_520)
        );
        // Pitch-dark / lens-cap native 4864x3648 16-bit MSB frame (max <= 4095, low4_or == 0)
        // must not become 12-bit LSB.
        assert_eq!(
            detect_levels(&le_bytes(&[3_184, 3_200, 3_520]), &native, None, None),
            ([3_200; 4], 65_520)
        );
        assert_eq!(
            detect_levels(&le_bytes(&[3_200, 65_520]), &native, None, None),
            ([3_200; 4], 65_520)
        );
        assert_eq!(
            detect_levels(&le_bytes(&[3_200, 60_003]), &small, None, None),
            ([3_200; 4], 65_535)
        );
    }

    fn build_minimal_fuji_jpeg(film_mode: Option<u16>, saturation: Option<u16>) -> Vec<u8> {
        let mut mn_entries: Vec<(u16, u16)> = Vec::new();
        if let Some(sat) = saturation {
            mn_entries.push((0x1003, sat));
        }
        if let Some(fm) = film_mode {
            mn_entries.push((0x1401, fm));
        }
        let mut mn = Vec::new();
        mn.extend_from_slice(b"FUJIFILM");
        mn.extend_from_slice(&12u32.to_le_bytes());
        mn.extend_from_slice(&(mn_entries.len() as u16).to_le_bytes());
        for (tag, val) in &mn_entries {
            mn.extend_from_slice(&tag.to_le_bytes());
            mn.extend_from_slice(&3u16.to_le_bytes());
            mn.extend_from_slice(&1u32.to_le_bytes());
            mn.extend_from_slice(&val.to_le_bytes());
            mn.extend_from_slice(&[0, 0]);
        }
        mn.extend_from_slice(&0u32.to_le_bytes());

        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&42u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes());
        tiff.extend_from_slice(&1u16.to_le_bytes());
        tiff.extend_from_slice(&0x8769u16.to_le_bytes());
        tiff.extend_from_slice(&4u16.to_le_bytes());
        tiff.extend_from_slice(&1u32.to_le_bytes());
        tiff.extend_from_slice(&26u32.to_le_bytes());
        tiff.extend_from_slice(&0u32.to_le_bytes());
        tiff.extend_from_slice(&1u16.to_le_bytes());
        tiff.extend_from_slice(&0x927Cu16.to_le_bytes());
        tiff.extend_from_slice(&7u16.to_le_bytes());
        tiff.extend_from_slice(&(mn.len() as u32).to_le_bytes());
        tiff.extend_from_slice(&44u32.to_le_bytes());
        tiff.extend_from_slice(&0u32.to_le_bytes());
        tiff.extend_from_slice(&mn);

        let app1_len = (2 + 6 + tiff.len()) as u16;
        let mut jpg = vec![0xFF, 0xD8, 0xFF, 0xE1];
        jpg.extend_from_slice(&app1_len.to_be_bytes());
        jpg.extend_from_slice(b"Exif\0\0");
        jpg.extend_from_slice(&tiff);
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        jpg
    }

    #[test]
    fn makernote_0x1003_maps_all_five_monochrome_and_sepia_profiles_into_dng() {
        let cases = [
            (0x0500, "Fujifilm X half - ACROS"),
            (0x0502, "Fujifilm X half - ACROS+Ye Filter"),
            (0x0501, "Fujifilm X half - ACROS+R Filter"),
            (0x0503, "Fujifilm X half - ACROS+G Filter"),
            (0x0310, "Fujifilm X half - Sepia"),
        ];
        let mut raw = le_bytes(&[3_200u16; 16 * 12]);
        raw[0..2].copy_from_slice(&12_800u16.to_le_bytes());
        raw.extend_from_slice(&encode_icatch_trailer(16, 12, CfaPattern::Rggb).unwrap());

        for (sat, expected) in cases {
            assert_eq!(fuji_saturation_profile_name(sat), Some(expected));
            let jpg = build_minimal_fuji_jpeg(Some(0x0000), Some(sat));
            let meta = parse_jpeg_exif(&jpg).unwrap();
            assert_eq!(meta.fuji_saturation, Some(sat));
            let out = convert_raw_to_dng(
                &Raw2DngInputs {
                    raw_bytes: &raw,
                    jpeg_bytes: Some(&jpg),
                    ..Default::default()
                },
                &DngOptions::default(),
            )
            .unwrap();
            assert_eq!(out.black_level, [3_200; 4]);
            assert_eq!(out.white_level, 65_520);
            let mut needle = expected.as_bytes().to_vec();
            needle.push(0);
            assert!(
                out.dng_bytes.windows(needle.len()).any(|w| w == needle),
                "DNG missing AsShotProfileName {expected:?} for 0x1003=0x{sat:04x}"
            );
        }
        assert_eq!(fuji_saturation_profile_name(0x0000), None);
        assert_eq!(
            fuji_makernote_profile_name(Some(0x0000), Some(0x0000)),
            fuji_film_mode_profile_name(0x0000)
        );
    }
}
