//! Pure-Rust, bounds-checked, cycle-free JPEG `APP1` EXIF / GPS / Fujifilm MakerNote reader
//! (`SPEC.md` §6.1, §6.2).

use super::error::{Result, X5Error};

/// Unsigned TIFF `RATIONAL` (`num / den`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct URational {
    pub num: u32,
    pub den: u32,
}

impl URational {
    pub const fn new(num: u32, den: u32) -> Self {
        Self { num, den }
    }

    pub fn to_f64(self) -> Option<f64> {
        if self.den == 0 {
            None
        } else {
            let v = (self.num as f64) / (self.den as f64);
            v.is_finite().then_some(v)
        }
    }
}

/// Signed TIFF `SRATIONAL` (`num / den`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SRational {
    pub num: i32,
    pub den: i32,
}

impl SRational {
    pub const fn new(num: i32, den: i32) -> Self {
        Self { num, den }
    }
}

/// GPS metadata extracted from the paired `DSCFxxxx.JPG` GPS SubIFD (`0x8825`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GpsMetadata {
    pub version_id: Option<[u8; 4]>,
    pub latitude_ref: Option<String>,
    pub latitude: Option<[URational; 3]>,
    pub longitude_ref: Option<String>,
    pub longitude: Option<[URational; 3]>,
    pub altitude_ref: Option<u8>,
    pub altitude: Option<URational>,
    pub timestamp: Option<[URational; 3]>,
    pub datestamp: Option<String>,
}

impl GpsMetadata {
    pub fn is_empty(&self) -> bool {
        self.latitude.is_none()
            && self.longitude.is_none()
            && self.altitude.is_none()
            && self.timestamp.is_none()
            && self.datestamp.is_none()
    }
}

/// Parsed shooting metadata from a paired `DSCFxxxx.JPG` sidecar (`SPEC.md` §6.1, §6.2).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExifMetadata {
    pub make: Option<String>,
    pub model: Option<String>,
    pub orientation: Option<u16>,
    pub date_time: Option<String>,
    pub date_time_original: Option<String>,
    pub date_time_digitized: Option<String>,
    pub sub_sec_time_original: Option<String>,
    pub offset_time_original: Option<String>,
    pub exposure_time: Option<URational>,
    pub f_number: Option<URational>,
    pub iso_speed: Option<u32>,
    pub exposure_bias: Option<SRational>,
    pub exposure_program: Option<u16>,
    pub metering_mode: Option<u16>,
    pub flash: Option<u16>,
    pub focal_length: Option<URational>,
    pub focal_length_35mm: Option<u16>,
    pub white_balance: Option<u16>,
    pub lens_make: Option<String>,
    pub lens_model: Option<String>,
    pub lens_specification: Option<[URational; 4]>,
    pub body_serial_number: Option<String>,
    /// Fujifilm MakerNote per-shot `AsShotNeutral` (`[G/R, 1/1, G/B]`) when present.
    pub fuji_as_shot_neutral: Option<[URational; 3]>,
    /// Fujifilm MakerNote white-balance preset (`0x1002`).
    pub fuji_white_balance: Option<u16>,
    /// Fujifilm MakerNote Saturation / Monochrome (`ACROS` + filter) / `Sepia` tag (`0x1003`).
    pub fuji_saturation: Option<u16>,
    /// Fujifilm MakerNote Film Mode / Simulation (`0x1401`), preserved in embedded XMP.
    pub fuji_film_mode: Option<u16>,
    /// Fujifilm MakerNote Grain Effect Roughness (`0x1047`, signed), preserved in embedded XMP.
    pub fuji_grain_roughness: Option<i32>,
    /// Fujifilm MakerNote Grain Effect Size (`0x104C`), preserved in embedded XMP.
    pub fuji_grain_size: Option<u16>,
    pub gps: Option<GpsMetadata>,
}

#[derive(Debug, Clone, Copy)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    fn u16(self, buf: &[u8], off: usize) -> Option<u16> {
        let s = buf.get(off..off + 2)?;
        Some(match self {
            Self::Little => u16::from_le_bytes([s[0], s[1]]),
            Self::Big => u16::from_be_bytes([s[0], s[1]]),
        })
    }

    fn u32(self, buf: &[u8], off: usize) -> Option<u32> {
        let s = buf.get(off..off + 4)?;
        Some(match self {
            Self::Little => u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
            Self::Big => u32::from_be_bytes([s[0], s[1], s[2], s[3]]),
        })
    }

    fn i32(self, buf: &[u8], off: usize) -> Option<i32> {
        self.u32(buf, off).map(|v| v as i32)
    }
}

const TYPE_BYTE: u16 = 1;
const TYPE_ASCII: u16 = 2;
const TYPE_SHORT: u16 = 3;
const TYPE_LONG: u16 = 4;
const TYPE_RATIONAL: u16 = 5;
const TYPE_UNDEFINED: u16 = 7;
const TYPE_SLONG: u16 = 9;
const TYPE_SRATIONAL: u16 = 10;

const MAX_IFD_ENTRIES: usize = 512;
const MAX_ASCII_LEN: usize = 256;

fn type_unit_size(ty: u16) -> Option<usize> {
    match ty {
        TYPE_BYTE | TYPE_ASCII | TYPE_UNDEFINED => Some(1),
        TYPE_SHORT => Some(2),
        TYPE_LONG | TYPE_SLONG => Some(4),
        TYPE_RATIONAL | TYPE_SRATIONAL => Some(8),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy)]
struct IfdEntry<'a> {
    tag: u16,
    ty: u16,
    count: usize,
    data: &'a [u8],
    endian: Endian,
}

impl<'a> IfdEntry<'a> {
    fn ascii(&self) -> Option<String> {
        if self.ty != TYPE_ASCII || self.data.is_empty() || self.data.len() > MAX_ASCII_LEN {
            return None;
        }
        let end = self
            .data
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.data.len());
        let trimmed = &self.data[..end];
        if trimmed.is_empty() || !trimmed.iter().all(|&b| (0x20..=0x7E).contains(&b)) {
            return None;
        }
        let s = core::str::from_utf8(trimmed).ok()?.trim();
        (!s.is_empty()).then(|| s.to_string())
    }

    fn u16_first(&self) -> Option<u16> {
        if self.ty == TYPE_SHORT && self.count >= 1 {
            self.endian.u16(self.data, 0)
        } else {
            None
        }
    }

    fn u32_first(&self) -> Option<u32> {
        match self.ty {
            TYPE_LONG if self.count >= 1 => self.endian.u32(self.data, 0),
            TYPE_SHORT if self.count >= 1 => self.endian.u16(self.data, 0).map(u32::from),
            _ => None,
        }
    }

    fn i32_first(&self) -> Option<i32> {
        match self.ty {
            TYPE_SLONG if self.count >= 1 => self.endian.i32(self.data, 0),
            TYPE_LONG if self.count >= 1 => self.endian.u32(self.data, 0).map(|v| v as i32),
            TYPE_SHORT if self.count >= 1 => self.endian.u16(self.data, 0).map(i32::from),
            _ => None,
        }
    }

    fn urational(&self, idx: usize) -> Option<URational> {
        if self.ty != TYPE_RATIONAL || idx >= self.count {
            return None;
        }
        let off = idx.checked_mul(8)?;
        let num = self.endian.u32(self.data, off)?;
        let den = self.endian.u32(self.data, off + 4)?;
        (den != 0).then_some(URational { num, den })
    }

    fn srational_first(&self) -> Option<SRational> {
        if self.ty != TYPE_SRATIONAL || self.count < 1 {
            return None;
        }
        let num = self.endian.i32(self.data, 0)?;
        let den = self.endian.i32(self.data, 4)?;
        (den != 0).then_some(SRational { num, den })
    }
}

/// Iterate one TIFF IFD with strict bounds checks and capped entry count (no `next_ifd` chase,
/// making cyclic IFD pointers structurally impossible).
fn read_ifd<'a>(tiff: &'a [u8], endian: Endian, ifd_off: usize) -> Option<Vec<IfdEntry<'a>>> {
    let count = endian.u16(tiff, ifd_off)? as usize;
    if count > MAX_IFD_ENTRIES {
        return None;
    }
    let table_start = ifd_off.checked_add(2)?;
    let table_bytes = count.checked_mul(12)?;
    let _table_end = table_start.checked_add(table_bytes)?;
    if _table_end > tiff.len() {
        return None;
    }

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let eoff = table_start + i * 12;
        let tag = endian.u16(tiff, eoff)?;
        let ty = endian.u16(tiff, eoff + 2)?;
        let cnt = endian.u32(tiff, eoff + 4)? as usize;
        let Some(unit) = type_unit_size(ty) else {
            continue;
        };
        let Some(byte_len) = cnt.checked_mul(unit) else {
            continue;
        };
        let data = if byte_len <= 4 {
            tiff.get(eoff + 8..eoff + 8 + byte_len)?
        } else {
            let val_off = endian.u32(tiff, eoff + 8)? as usize;
            let val_end = val_off.checked_add(byte_len)?;
            let Some(slice) = tiff.get(val_off..val_end) else {
                continue;
            };
            slice
        };
        out.push(IfdEntry {
            tag,
            ty,
            count: cnt,
            data,
            endian,
        });
    }
    Some(out)
}

/// Parse EXIF, GPS, and Fujifilm MakerNote metadata from a JPEG byte slice (`DSCFxxxx.JPG`).
///
/// Validates the JPEG `SOI` marker (`FF D8`), locates the `APP1` `Exif\0\0` segment (returning
/// empty metadata if a valid JPEG carries no EXIF segment), and extracts all `SPEC.md` §6.1 tags.
pub fn parse_jpeg_exif(jpeg: &[u8]) -> Result<ExifMetadata> {
    if jpeg.len() < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return Err(X5Error::ExifInvalid(
            "missing JPEG SOI marker (0xFFD8)".to_string(),
        ));
    }

    let mut pos = 2usize;
    while pos + 4 <= jpeg.len() {
        if jpeg[pos] != 0xFF {
            break;
        }
        // Skip optional 0xFF fill bytes (ITU-T T.81 §B.1.1.2).
        while pos < jpeg.len() && jpeg[pos] == 0xFF {
            pos += 1;
        }
        if pos >= jpeg.len() {
            break;
        }
        let marker = jpeg[pos];
        pos += 1;

        // SOS (0xDA) starts entropy-coded scan; EOI (0xD9) ends image.
        if marker == 0xDA || marker == 0xD9 {
            break;
        }
        // Standalone markers without length.
        if marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        if pos + 2 > jpeg.len() {
            return Err(X5Error::ExifInvalid(
                "truncated JPEG segment length".to_string(),
            ));
        }
        let seg_len = u16::from_be_bytes([jpeg[pos], jpeg[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > jpeg.len() {
            return Err(X5Error::ExifInvalid(
                "JPEG segment length out of bounds".to_string(),
            ));
        }
        let payload = &jpeg[pos + 2..pos + seg_len];
        pos += seg_len;

        if marker == 0xE1 && payload.len() >= 14 && &payload[..6] == b"Exif\0\0" {
            return parse_exif_tiff(&payload[6..]);
        }
    }

    Ok(ExifMetadata::default())
}

/// Parse an EXIF TIFF payload (starting at `"II*\0"` or `"MM\0*"`).
pub fn parse_exif_tiff(tiff: &[u8]) -> Result<ExifMetadata> {
    if tiff.len() < 8 {
        return Err(X5Error::ExifInvalid(
            "EXIF TIFF header < 8 bytes".to_string(),
        ));
    }
    let endian = match &tiff[0..2] {
        b"II" => Endian::Little,
        b"MM" => Endian::Big,
        _ => {
            return Err(X5Error::ExifInvalid(
                "invalid EXIF TIFF byte-order mark".to_string(),
            ));
        }
    };
    if endian.u16(tiff, 2) != Some(42) {
        return Err(X5Error::ExifInvalid(
            "invalid EXIF TIFF magic != 42".to_string(),
        ));
    }
    let ifd0_off = endian
        .u32(tiff, 4)
        .ok_or_else(|| X5Error::ExifInvalid("missing IFD0 offset".to_string()))?
        as usize;
    let ifd0 = read_ifd(tiff, endian, ifd0_off)
        .ok_or_else(|| X5Error::ExifInvalid("corrupt or out-of-bounds EXIF IFD0".to_string()))?;

    let mut meta = ExifMetadata::default();
    let mut exif_ifd_off: Option<usize> = None;
    let mut gps_ifd_off: Option<usize> = None;

    for e in &ifd0 {
        match e.tag {
            0x010F => meta.make = e.ascii(),
            0x0110 => meta.model = e.ascii(),
            0x0112 => meta.orientation = e.u16_first().filter(|&o| (1..=8).contains(&o)),
            0x0132 => meta.date_time = e.ascii(),
            0x8769 => exif_ifd_off = e.u32_first().map(|v| v as usize),
            0x8825 => gps_ifd_off = e.u32_first().map(|v| v as usize),
            _ => {}
        }
    }

    if let Some(entries) = exif_ifd_off.and_then(|off| read_ifd(tiff, endian, off)) {
        for e in &entries {
            match e.tag {
                0x829A => meta.exposure_time = e.urational(0),
                0x829D => meta.f_number = e.urational(0),
                0x8822 => meta.exposure_program = e.u16_first(),
                0x8827 | 0x8833 => {
                    if meta.iso_speed.is_none() {
                        meta.iso_speed = e.u32_first();
                    }
                }
                0x9003 => meta.date_time_original = e.ascii(),
                0x9004 => meta.date_time_digitized = e.ascii(),
                0x9011 => meta.offset_time_original = e.ascii(),
                0x9204 => meta.exposure_bias = e.srational_first(),
                0x9207 => meta.metering_mode = e.u16_first(),
                0x9209 => meta.flash = e.u16_first(),
                0x920A => meta.focal_length = e.urational(0),
                0x927C => parse_fuji_makernote(e.data, &mut meta),
                0x9291 => meta.sub_sec_time_original = e.ascii(),
                0xA403 => meta.white_balance = e.u16_first(),
                0xA405 => meta.focal_length_35mm = e.u16_first(),
                0xA431 => meta.body_serial_number = e.ascii(),
                0xA432 => {
                    if let (Some(a), Some(b), Some(c), Some(d)) = (
                        e.urational(0),
                        e.urational(1),
                        e.urational(2),
                        e.urational(3),
                    ) {
                        meta.lens_specification = Some([a, b, c, d]);
                    }
                }
                0xA433 => meta.lens_make = e.ascii(),
                0xA434 => meta.lens_model = e.ascii(),
                _ => {}
            }
        }
    }

    if let Some(entries) = gps_ifd_off.and_then(|off| read_ifd(tiff, endian, off)) {
        let mut gps = GpsMetadata::default();
        for e in &entries {
            match e.tag {
                0x0000 if (e.ty == TYPE_BYTE || e.ty == TYPE_UNDEFINED) && e.data.len() == 4 => {
                    gps.version_id = Some([e.data[0], e.data[1], e.data[2], e.data[3]]);
                }
                0x0001 => {
                    gps.latitude_ref = e.ascii().filter(|s| matches!(s.as_str(), "N" | "S"));
                }
                0x0002 => {
                    if let (Some(d), Some(m), Some(s)) =
                        (e.urational(0), e.urational(1), e.urational(2))
                    {
                        gps.latitude = Some([d, m, s]);
                    }
                }
                0x0003 => {
                    gps.longitude_ref = e.ascii().filter(|s| matches!(s.as_str(), "E" | "W"));
                }
                0x0004 => {
                    if let (Some(d), Some(m), Some(s)) =
                        (e.urational(0), e.urational(1), e.urational(2))
                    {
                        gps.longitude = Some([d, m, s]);
                    }
                }
                0x0005 if e.ty == TYPE_BYTE && !e.data.is_empty() => {
                    gps.altitude_ref = Some(e.data[0]);
                }
                0x0006 => gps.altitude = e.urational(0),
                0x0007 => {
                    if let (Some(h), Some(m), Some(s)) =
                        (e.urational(0), e.urational(1), e.urational(2))
                    {
                        gps.timestamp = Some([h, m, s]);
                    }
                }
                0x001D => gps.datestamp = e.ascii(),
                _ => {}
            }
        }
        if !gps.is_empty() {
            meta.gps = Some(gps);
        }
    }

    Ok(meta)
}

/// Parse Fujifilm MakerNote (`"FUJIFILM" || u32_le(ifd_offset)`, self-relative little-endian).
fn parse_fuji_makernote(mn: &[u8], meta: &mut ExifMetadata) {
    if mn.len() < 14 || &mn[..8] != b"FUJIFILM" {
        return;
    }
    let Some(ifd_off) = Endian::Little.u32(mn, 8).map(|v| v as usize) else {
        return;
    };
    let Some(entries) = read_ifd(mn, Endian::Little, ifd_off) else {
        return;
    };
    for e in &entries {
        match e.tag {
            0x1002 => meta.fuji_white_balance = e.u16_first(),
            0x1003 => meta.fuji_saturation = e.u16_first(),
            0x1047 => meta.fuji_grain_roughness = e.i32_first(),
            0x104C => meta.fuji_grain_size = e.u16_first(),
            0x1401 => meta.fuji_film_mode = e.u16_first(),
            // `WB_GRBLevels` (`0x2FF0` as-shot `[G, R, B]`, `SHORT` or `LONG`) or `0x2000`
            // (`WB_GRGBLevelsAuto`, fallback): `AsShotNeutral = [G/R, 1, G/B]`.
            0x2FF0 | 0x2000 if matches!(e.ty, TYPE_SHORT | TYPE_LONG) && e.count >= 3 => {
                if e.tag == 0x2000 && meta.fuji_as_shot_neutral.is_some() {
                    continue;
                }
                let read_chan = |idx: usize| -> u32 {
                    if e.ty == TYPE_SHORT {
                        Endian::Little.u16(e.data, idx * 2).unwrap_or(0) as u32
                    } else {
                        Endian::Little.u32(e.data, idx * 4).unwrap_or(0)
                    }
                };
                let (g, r, b) = if e.count >= 4 {
                    let g1 = read_chan(0);
                    let r = read_chan(1);
                    let g2 = read_chan(2);
                    let b = read_chan(3);
                    (
                        if g2 > 0 {
                            (g1 / 2) + (g2 / 2) + ((g1 & g2) & 1)
                        } else {
                            g1
                        },
                        r,
                        b,
                    )
                } else {
                    (read_chan(0), read_chan(1), read_chan(2))
                };
                if g > 0 && r > 0 && b > 0 {
                    meta.fuji_as_shot_neutral = Some([
                        URational::new(g, r),
                        URational::new(1, 1),
                        URational::new(g, b),
                    ]);
                }
            }
            _ => {}
        }
    }
}
