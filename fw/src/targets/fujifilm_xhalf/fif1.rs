//! iCatch `FIF1` archive parser (`COLD.BIN`, `LSCIQ.BIN`, `LENIQ.BIN`), `(4e, 12m)` bias-7
//! minifloat lens-shading decoder with edge-clamped resampling, and `LENIQ` distortion fitter
//! (`SPEC.md` §2.3, §6.3, §6.4).

use super::constants::{
    sha256_bytes, COLDDATA_MEMBER_NAME, COLDDATA_RETAIL_FLAG_OFFSET, COLDDATA_SIZE,
    COLDDATA_STOCK_USB_NIBBLE, COLDDATA_USB_MODE_OFFSET, COLD_BIN_COLDDATA_OFFSET,
    LSC_PLACEHOLDER_SAMPLE,
};
use super::error::{Result, X5Error};

const FIF1_HEADER_SIZE: usize = 0x10;
const FIF1_DIR_ENTRY_SIZE: usize = 0x10;
const FIF1_ALIGN: usize = 0x40;
const FIF1_MAGIC_WORD: u16 = 0x13F6;
const FIF1_ASCII_MAGIC: &[u8; 4] = b"FIF1";
const FIF1_MAX_ENTRIES: usize = 1_024;

const BLOCK6500_MAGIC: &[u8; 4] = b"6500";
const BLOCK6500_HEADER_SIZE: usize = 0x18;
const BLOCK6500_ID_LSC: u16 = 0x0020;
const BLOCK6500_ID_CA: u16 = 0x0021;
const BLOCK6500_ID_CFC: u16 = 0x002A;
const BLOCK6500_ID_LDC: u16 = 0x0037;

const PAR0_MAGIC: &[u8; 4] = b"PAR0";
const DAT0_MAGIC: &[u8; 4] = b"DAT0";
const LSC_MAX_GRID_DIM: usize = 512;

fn align64(n: usize) -> Option<usize> {
    n.checked_add(FIF1_ALIGN - 1).map(|v| v & !(FIF1_ALIGN - 1))
}

/// Directory entry metadata within a parsed [`Fif1Archive`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fif1EntryMeta {
    pub name: String,
    pub offset: usize,
    pub size: usize,
}

/// Borrowed view of a single `FIF1` archive member.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fif1Entry<'a> {
    pub name: &'a str,
    pub offset: usize,
    pub data: &'a [u8],
}

/// Validated iCatch `FIF1` archive (`COLD.BIN`, `LSCIQ.BIN`, `LENIQ.BIN`).
#[derive(Debug, Clone)]
pub struct Fif1Archive<'a> {
    raw: &'a [u8],
    header_checksum: u16,
    header_size_tag: u16,
    entries: Vec<Fif1EntryMeta>,
    computed_end: usize,
}

impl<'a> Fif1Archive<'a> {
    /// Parse and validate a `FIF1` archive byte slice with checked arithmetic.
    pub fn parse(raw: &'a [u8]) -> Result<Self> {
        if raw.len() < FIF1_ALIGN {
            return Err(X5Error::Fif1Invalid(format!(
                "archive too small: {} bytes (need >= {FIF1_ALIGN})",
                raw.len()
            )));
        }

        let header_checksum = u16::from_le_bytes([raw[0], raw[1]]);
        let magic_word = u16::from_le_bytes([raw[2], raw[3]]);
        let reserved = u16::from_le_bytes([raw[4], raw[5]]);
        let header_size_tag = u16::from_le_bytes([raw[6], raw[7]]);

        if magic_word != FIF1_MAGIC_WORD || reserved != 0 || &raw[8..12] != FIF1_ASCII_MAGIC {
            return Err(X5Error::Fif1Invalid(
                "missing 0x13f6 / FIF1 archive magic".to_string(),
            ));
        }

        let entry_count = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
        if entry_count == 0 || entry_count > FIF1_MAX_ENTRIES {
            return Err(X5Error::Fif1Invalid(format!(
                "entry count {entry_count} outside valid range 1..={FIF1_MAX_ENTRIES}"
            )));
        }

        let dir_bytes = entry_count
            .checked_mul(FIF1_DIR_ENTRY_SIZE)
            .and_then(|n| n.checked_add(FIF1_HEADER_SIZE))
            .ok_or_else(|| X5Error::Fif1Invalid("directory size overflow".to_string()))?;
        let data_start = align64(dir_bytes)
            .ok_or_else(|| X5Error::Fif1Invalid("directory alignment overflow".to_string()))?;

        if data_start > raw.len() {
            return Err(X5Error::Fif1Invalid(format!(
                "directory end 0x{data_start:x} exceeds archive length 0x{:x}",
                raw.len()
            )));
        }

        let mut entries = Vec::with_capacity(entry_count);
        let mut cursor = data_start;
        for i in 0..entry_count {
            let rec_off = FIF1_HEADER_SIZE + i * FIF1_DIR_ENTRY_SIZE;
            let name_raw = &raw[rec_off..rec_off + 12];
            let name_len = name_raw.iter().position(|&b| b == 0).unwrap_or(12);
            if name_len == 0 {
                return Err(X5Error::Fif1Invalid(format!("entry {i} has empty name")));
            }
            // Trailing bytes past first NUL must be zero.
            if name_raw[name_len..].iter().any(|&b| b != 0) {
                return Err(X5Error::Fif1Invalid(format!(
                    "entry {i} has non-zero bytes after NUL in name"
                )));
            }
            if !name_raw[..name_len]
                .iter()
                .all(|&b| b.is_ascii_graphic() && b != b'/' && b != b'\\')
            {
                return Err(X5Error::Fif1Invalid(format!(
                    "entry {i} contains invalid filename characters"
                )));
            }
            let name = core::str::from_utf8(&name_raw[..name_len])
                .map_err(|_| X5Error::Fif1Invalid(format!("entry {i} name is not ASCII")))?
                .to_string();

            let size = u32::from_le_bytes([
                raw[rec_off + 12],
                raw[rec_off + 13],
                raw[rec_off + 14],
                raw[rec_off + 15],
            ]) as usize;

            let end_unaligned = cursor
                .checked_add(size)
                .ok_or_else(|| X5Error::Fif1Invalid(format!("entry {name} offset overflow")))?;
            let padded_size = align64(size)
                .ok_or_else(|| X5Error::Fif1Invalid(format!("entry {name} pad overflow")))?;
            let next_cursor = cursor
                .checked_add(padded_size)
                .ok_or_else(|| X5Error::Fif1Invalid(format!("entry {name} stride overflow")))?;

            if end_unaligned > raw.len() || next_cursor > raw.len() {
                return Err(X5Error::Fif1Invalid(format!(
                    "entry {name} (0x{cursor:x}..0x{next_cursor:x}) exceeds archive size 0x{:x}",
                    raw.len()
                )));
            }

            entries.push(Fif1EntryMeta {
                name,
                offset: cursor,
                size,
            });
            cursor = next_cursor;
        }

        // Small FIF1 archives (such as COLD.BIN) store `total_bytes - 8` at `+0x06`,
        // while archives >= 64 KiB (or pre-packed IQ archives) store `0xFFFF`.
        if header_size_tag != 0xFFFF {
            let expected_total = (header_size_tag as usize) + 8;
            if expected_total != cursor || expected_total != raw.len() {
                return Err(X5Error::Fif1Invalid(format!(
                    "header size tag 0x{header_size_tag:04x} implies {expected_total} B, but layout is {cursor} B (file {} B)",
                    raw.len()
                )));
            }
        } else if cursor != raw.len() {
            return Err(X5Error::Fif1Invalid(format!(
                "archive has {} unexpected trailing bytes past 0x{cursor:x}",
                raw.len() - cursor
            )));
        }

        Ok(Self {
            raw,
            header_checksum,
            header_size_tag,
            entries,
            computed_end: cursor,
        })
    }

    pub fn header_checksum(&self) -> u16 {
        self.header_checksum
    }

    pub fn header_size_tag(&self) -> u16 {
        self.header_size_tag
    }

    pub fn total_len(&self) -> usize {
        self.computed_end
    }

    pub fn entries(&self) -> &[Fif1EntryMeta] {
        &self.entries
    }

    pub fn entry(&self, name: &str) -> Option<Fif1Entry<'_>> {
        self.entries
            .iter()
            .find(|e| e.name == name)
            .map(|e| Fif1Entry {
                name: e.name.as_str(),
                offset: e.offset,
                data: &self.raw[e.offset..e.offset + e.size],
            })
    }
}

// ---------------------------------------------------------------------------
// COLD.BIN (`HDR3[00]`) & embedded `COLDDATA.BIN` @ +0x80 (SPEC.md §2.3, §3.3.3)
// ---------------------------------------------------------------------------

/// Parsed `A:\RO_RES\COLD.BIN` (`FIF1`) including embedded `1,024`-B `COLDDATA.BIN` at `+0x80`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColdBinInfo {
    pub total_size: usize,
    pub entry_count: usize,
    pub cold_bin_sha256: [u8; 32],
    pub colddata_offset: usize,
    pub colddata: [u8; COLDDATA_SIZE],
    pub colddata_sha256: [u8; 32],
    /// Factory/retail byte `COLDDATA[0x0a]` (`0x00` pre-calib template, `!= 0` retail ship-out).
    pub retail_flag: u8,
    /// USB mode halfword `u16 COLDDATA[0x6a]` (low nibble `8` = stock retail USB; `!= 8` = APITEST).
    pub usb_mode: u16,
}

impl ColdBinInfo {
    /// Parse `COLD.BIN` as a `FIF1` archive and validate its embedded `1,024`-B `COLDDATA.BIN`.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let fif = Fif1Archive::parse(bytes)
            .map_err(|e| X5Error::BackupColdInvalid(format!("COLD.BIN FIF1 invalid: {e}")))?;

        let member = fif.entry(COLDDATA_MEMBER_NAME).ok_or_else(|| {
            X5Error::BackupColdInvalid(format!(
                "COLD.BIN missing mandatory {COLDDATA_MEMBER_NAME} member"
            ))
        })?;

        if member.offset != COLD_BIN_COLDDATA_OFFSET {
            return Err(X5Error::BackupColdInvalid(format!(
                "COLD.BIN {COLDDATA_MEMBER_NAME} at offset 0x{:x} (expected 0x{COLD_BIN_COLDDATA_OFFSET:x})",
                member.offset
            )));
        }
        if member.data.len() != COLDDATA_SIZE {
            return Err(X5Error::BackupColdInvalid(format!(
                "COLD.BIN {COLDDATA_MEMBER_NAME} is {} bytes (expected {COLDDATA_SIZE})",
                member.data.len()
            )));
        }

        let mut colddata = [0u8; COLDDATA_SIZE];
        colddata.copy_from_slice(member.data);
        let retail_flag = colddata[COLDDATA_RETAIL_FLAG_OFFSET];
        let usb_mode = u16::from_le_bytes([
            colddata[COLDDATA_USB_MODE_OFFSET],
            colddata[COLDDATA_USB_MODE_OFFSET + 1],
        ]);

        Ok(Self {
            total_size: fif.total_len(),
            entry_count: fif.entries().len(),
            cold_bin_sha256: sha256_bytes(bytes),
            colddata_offset: member.offset,
            colddata,
            colddata_sha256: sha256_bytes(&colddata),
            retail_flag,
            usb_mode,
        })
    }

    /// Returns `true` when `(COLDDATA[0x6a] & 0x0f) == 8` (stock retail USB Card Reader / PTP).
    pub const fn is_stock_usb_mode(&self) -> bool {
        (self.usb_mode & 0x0F) == COLDDATA_STOCK_USB_NIBBLE
    }

    /// Returns `true` when `(COLDDATA[0x6a] & 0x0f) != 8` (normal-mode `2aad:6500` APITEST active).
    pub const fn is_retail_apitest_enabled(&self) -> bool {
        !self.is_stock_usb_mode()
    }
}

// ---------------------------------------------------------------------------
// 16-bit unsigned `(4e, 12m)` bias-7 minifloat & `LSCIQ.BIN` (§6.3)
// ---------------------------------------------------------------------------

/// Decode an iCatch `LSCIQ` 16-bit unsigned `(4e, 12m)` bias-7 minifloat gain (`SPEC.md` §6.3):
///
/// `gain(v) = (1.0 + (v & 0x0FFF) / 4096.0) * 2.0^(((v >> 12) & 0x0F) - 7)`
///
/// Exact landmarks: `0x7000 -> 1.0`, `0x6FFE -> 0.999755859375`, `0xAFFF -> 15.998046875`.
pub fn decode_minifloat_4e12m(v: u16) -> f64 {
    let mant = (v & 0x0FFF) as f64;
    let exp = ((v >> 12) & 0x0F) as i32 - 7;
    let scale = if exp >= 0 {
        (1u32 << (exp as u32)) as f64
    } else {
        1.0 / ((1u32 << ((-exp) as u32)) as f64)
    };
    (1.0 + mant / 4096.0) * scale
}

/// Validated `6500` block header (`0x00..0x18`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Block6500Header {
    block_id: u16,
    version: u16,
    flags: u64,
    body_len: usize,
    checksum: u32,
}

fn parse_block6500_header(data: &[u8]) -> core::result::Result<Block6500Header, String> {
    if data.len() < BLOCK6500_HEADER_SIZE {
        return Err(format!("block too short: {} B", data.len()));
    }
    if &data[0..4] != BLOCK6500_MAGIC {
        return Err("missing '6500' block magic".to_string());
    }
    let block_id = u16::from_le_bytes([data[4], data[5]]);
    let version = u16::from_le_bytes([data[6], data[7]]);
    let flags = u64::from_le_bytes([
        data[8], data[9], data[10], data[11], data[12], data[13], data[14], data[15],
    ]);
    let body_len = u32::from_le_bytes([data[16], data[17], data[18], data[19]]) as usize;
    let checksum = u32::from_le_bytes([data[20], data[21], data[22], data[23]]);
    let expected_total = BLOCK6500_HEADER_SIZE
        .checked_add(body_len)
        .ok_or_else(|| "body_len overflow".to_string())?;
    if expected_total != data.len() {
        return Err(format!(
            "body_len 0x{body_len:x} + 0x18 != member size 0x{:x}",
            data.len()
        ));
    }
    Ok(Block6500Header {
        block_id,
        version,
        flags,
        body_len,
        checksum,
    })
}

/// Parsed `6500` block `0x0020` lens-shading gain table (e.g. `80 x 60 x 4` `(4e,12m)` samples).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LscTable {
    pub name: String,
    pub grid_w: u16,
    pub grid_h: u16,
    pub ref_w: u16,
    pub ref_h: u16,
    pub mantissa_bits: u16,
    pub act_w: u16,
    pub act_h: u16,
    pub checksum: u32,
    /// Row-major `grid_h * grid_w` nodes of 4 interleaved channel samples `[c0, c1, c2, c3]`
    /// (`c0` = R, `c1` = Gr, `c2` = B, `c3` = Gb; `c1 ≈ c3` green pair, `SPEC.md` §6.3).
    pub samples: Vec<[u16; 4]>,
}

impl LscTable {
    /// Parse a single `6500` block `0x0020` LSC member (typically `38,464` B).
    pub fn parse(name: &str, data: &[u8]) -> Result<Self> {
        let hdr = parse_block6500_header(data)
            .map_err(|e| X5Error::LscInvalid(format!("{name}: {e}")))?;
        if hdr.block_id != BLOCK6500_ID_LSC || hdr.version != 1 {
            return Err(X5Error::LscInvalid(format!(
                "{name}: expected block_id=0x0020 ver=1, got 0x{:04x} ver={}",
                hdr.block_id, hdr.version
            )));
        }
        if data.len() < 0x40 || &data[0x18..0x1C] != PAR0_MAGIC {
            return Err(X5Error::LscInvalid(format!("{name}: missing PAR0 chunk")));
        }
        let par_len = u32::from_le_bytes([data[0x1C], data[0x1D], data[0x1E], data[0x1F]]) as usize;
        if par_len != 0x18 {
            return Err(X5Error::LscInvalid(format!(
                "{name}: unexpected PAR0 length {par_len} (expected 24)"
            )));
        }

        let grid_w = u16::from_le_bytes([data[0x20], data[0x21]]);
        let grid_h = u16::from_le_bytes([data[0x22], data[0x23]]);
        let ref_w = u16::from_le_bytes([data[0x24], data[0x25]]);
        let ref_h = u16::from_le_bytes([data[0x26], data[0x27]]);
        let mantissa_bits = u16::from_le_bytes([data[0x2A], data[0x2B]]);
        let act_w = u16::from_le_bytes([data[0x2C], data[0x2D]]);
        let act_h = u16::from_le_bytes([data[0x2E], data[0x2F]]);

        if grid_w < 2
            || grid_h < 2
            || (grid_w as usize) > LSC_MAX_GRID_DIM
            || (grid_h as usize) > LSC_MAX_GRID_DIM
        {
            return Err(X5Error::LscInvalid(format!(
                "{name}: invalid LSC grid dimensions {grid_w}x{grid_h}"
            )));
        }
        if ref_w < 2 || ref_h < 2 {
            return Err(X5Error::LscInvalid(format!(
                "{name}: invalid LSC reference domain {ref_w}x{ref_h}"
            )));
        }
        if mantissa_bits != 12 {
            return Err(X5Error::LscInvalid(format!(
                "{name}: unsupported mantissa_bits {mantissa_bits} (expected 12)"
            )));
        }

        if &data[0x38..0x3C] != DAT0_MAGIC {
            return Err(X5Error::LscInvalid(format!("{name}: missing DAT0 chunk")));
        }
        let dat_len = u32::from_le_bytes([data[0x3C], data[0x3D], data[0x3E], data[0x3F]]) as usize;
        let nodes = (grid_w as usize)
            .checked_mul(grid_h as usize)
            .ok_or_else(|| X5Error::LscInvalid(format!("{name}: grid overflow")))?;
        let expected_dat_len = nodes
            .checked_mul(8)
            .ok_or_else(|| X5Error::LscInvalid(format!("{name}: DAT0 overflow")))?;
        if dat_len != expected_dat_len || data.len() != 0x40 + expected_dat_len {
            return Err(X5Error::LscInvalid(format!(
                "{name}: DAT0 length 0x{dat_len:x} != expected 0x{expected_dat_len:x}"
            )));
        }

        let mut samples = Vec::with_capacity(nodes);
        let payload = &data[0x40..];
        for i in 0..nodes {
            let base = i * 8;
            samples.push([
                u16::from_le_bytes([payload[base], payload[base + 1]]),
                u16::from_le_bytes([payload[base + 2], payload[base + 3]]),
                u16::from_le_bytes([payload[base + 4], payload[base + 5]]),
                u16::from_le_bytes([payload[base + 6], payload[base + 7]]),
            ]);
        }

        Ok(Self {
            name: name.to_string(),
            grid_w,
            grid_h,
            ref_w,
            ref_h,
            mantissa_bits,
            act_w,
            act_h,
            checksum: hdr.checksum,
            samples,
        })
    }

    /// Returns `true` iff every sample is the stock `0x6FFE` (`0.99976x`) factory placeholder.
    pub fn is_template_placeholder(&self) -> bool {
        self.samples
            .iter()
            .all(|node| node.iter().all(|&v| v == LSC_PLACEHOLDER_SAMPLE))
    }

    /// Returns `true` if this is a per-unit factory table (`LSCAAN*.BIN`).
    pub fn is_per_unit(&self) -> bool {
        self.name.starts_with("LSCAAN")
    }

    /// Returns `(min_raw, max_raw)` across all `grid_w * grid_h * 4` samples.
    pub fn raw_min_max(&self) -> (u16, u16) {
        let mut mn = u16::MAX;
        let mut mx = u16::MIN;
        for node in &self.samples {
            for &v in node {
                mn = mn.min(v);
                mx = mx.max(v);
            }
        }
        (mn, mx)
    }

    /// Decode and resample one LSC channel (`0..4`) over the full active box
    /// `[0, 0, active_h, active_w]` with centered alignment and **edge-clamped border extension**
    /// (`SPEC.md` §6.3), capping each gain at `max_gain`.
    ///
    /// - When `(ref_w, ref_h) == (active_w, active_h)`, emits all `grid_h * grid_w` nodes directly
    ///   without interpolation loss.
    /// - When `ref_w < active_w` or `ref_h < active_h` (e.g. `LSCIQN1..3` `4608x3456` on a
    ///   `4864x3648` or `5472x3648` capture), extends border gains smoothly to the outer edges so
    ///   pixels outside `(ref_w, ref_h)` never drop to an abrupt `1.0x` step (DNG 1.4 §7).
    /// - When `ref_w > active_w` or `ref_h > active_h` (e.g. `5472x3648` reference on a `4864x3648`
    ///   3:4 crop), samples the centered `(active_w, active_h)` sub-window onto `grid_h * grid_w`.
    pub fn resample_channel_edge_clamped(
        &self,
        channel: usize,
        active_w: u32,
        active_h: u32,
        max_gain: f32,
    ) -> Result<Vec<f32>> {
        if channel >= 4 {
            return Err(X5Error::LscInvalid(format!(
                "LSC channel index {channel} out of range 0..4"
            )));
        }
        if active_w < 2 || active_h < 2 {
            return Err(X5Error::LscInvalid(format!(
                "active frame {active_w}x{active_h} too small for GainMap (need >= 2x2)"
            )));
        }
        if !max_gain.is_finite() || max_gain < 1.0 {
            return Err(X5Error::LscInvalid(format!(
                "max_lsc_gain {max_gain} must be finite and >= 1.0"
            )));
        }

        let gw = self.grid_w as usize;
        let gh = self.grid_h as usize;
        let cap = max_gain as f64;

        if self.ref_w as u32 == active_w && self.ref_h as u32 == active_h {
            return Ok(self
                .samples
                .iter()
                .map(|node| decode_minifloat_4e12m(node[channel]).min(cap) as f32)
                .collect());
        }

        let ref_w_f = self.ref_w as f64;
        let ref_h_f = self.ref_h as f64;
        let act_w_f = active_w as f64;
        let act_h_f = active_h as f64;
        // Center `(ref_w, ref_h)` onto `(active_w, active_h)` in pixel-span coordinates.
        let origin_x = (ref_w_f - act_w_f) * 0.5;
        let origin_y = (ref_h_f - act_h_f) * 0.5;
        let ref_max_x = (self.ref_w - 1) as f64;
        let ref_max_y = (self.ref_h - 1) as f64;
        let act_max_x = (active_w - 1) as f64;
        let act_max_y = (active_h - 1) as f64;
        let grid_max_x = (gw - 1) as f64;
        let grid_max_y = (gh - 1) as f64;

        let mut out = Vec::with_capacity(gw * gh);
        for v in 0..gh {
            let ay = (v as f64 / grid_max_y) * act_max_y;
            let ry = (ay + origin_y).clamp(0.0, ref_max_y);
            let gy = ((ry / ref_max_y) * grid_max_y).clamp(0.0, grid_max_y);
            let y0 = (gy.floor() as usize).min(gh - 1);
            let y1 = (y0 + 1).min(gh - 1);
            let ty = gy - (y0 as f64);

            for h in 0..gw {
                let ax = (h as f64 / grid_max_x) * act_max_x;
                let rx = (ax + origin_x).clamp(0.0, ref_max_x);
                let gx = ((rx / ref_max_x) * grid_max_x).clamp(0.0, grid_max_x);
                let x0 = (gx.floor() as usize).min(gw - 1);
                let x1 = (x0 + 1).min(gw - 1);
                let tx = gx - (x0 as f64);

                let g00 = decode_minifloat_4e12m(self.samples[y0 * gw + x0][channel]);
                let g10 = decode_minifloat_4e12m(self.samples[y0 * gw + x1][channel]);
                let g01 = decode_minifloat_4e12m(self.samples[y1 * gw + x0][channel]);
                let g11 = decode_minifloat_4e12m(self.samples[y1 * gw + x1][channel]);

                let top = g00 + (g10 - g00) * tx;
                let bot = g01 + (g11 - g01) * tx;
                let val = (top + (bot - top) * ty).min(cap);
                out.push(val as f32);
            }
        }
        Ok(out)
    }
}

/// Parsed `A:\RO_RES\IQ\LSCIQ.BIN` `FIF1` archive (`LSCAAN0..12.BIN` + `LSCIQN1..3.BIN`).
#[derive(Debug, Clone)]
pub struct LscArchive {
    pub tables: Vec<LscTable>,
}

impl LscArchive {
    /// Parse an `LSCIQ.BIN` `FIF1` archive — or a standalone `6500` block `0x0020` LSC member
    /// such as resident `BOOTLIQ:LSCIQ1.BIN` (`38,464` B) — into its `0x0020` LSC tables.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() >= 6
            && &bytes[0..4] == BLOCK6500_MAGIC
            && u16::from_le_bytes([bytes[4], bytes[5]]) == BLOCK6500_ID_LSC
        {
            return Ok(Self {
                tables: vec![LscTable::parse("LSCIQ1.BIN", bytes)?],
            });
        }
        let fif = Fif1Archive::parse(bytes)?;
        let mut tables = Vec::new();
        for meta in fif.entries() {
            let entry = fif
                .entry(&meta.name)
                .ok_or_else(|| X5Error::LscInvalid("missing FIF1 entry".to_string()))?;
            if entry.data.len() >= 6
                && &entry.data[0..4] == BLOCK6500_MAGIC
                && u16::from_le_bytes([entry.data[4], entry.data[5]]) == BLOCK6500_ID_LSC
            {
                tables.push(LscTable::parse(&meta.name, entry.data)?);
            }
        }
        if tables.is_empty() {
            return Err(X5Error::LscInvalid(
                "FIF1 archive contains zero 6500/0x0020 LSC tables".to_string(),
            ));
        }
        Ok(Self { tables })
    }

    /// Returns `true` if at least one per-unit `LSCAAN*.BIN` table holds calibrated (non-`0x6FFE`) gains.
    pub fn has_calibrated_per_unit(&self) -> bool {
        self.tables
            .iter()
            .any(|t| t.is_per_unit() && !t.is_template_placeholder())
    }

    /// Select the best non-placeholder LSC table for the shot's EXIF `FNumber` (`SPEC.md` §6.3).
    ///
    /// Prefers per-unit factory-calibrated `LSCAAN*.BIN` tables (never returning a `0x6FFE`
    /// placeholder table), otherwise falls back to aperture-matched nominal `LSCIQN1..3.BIN`
    /// (X-HF1 10.8 mm stops: f/2.8 -> N1, f/4..f/5.6 -> N2, f/8..f/11 -> N3; default N3 when
    /// `FNumber` is unknown to avoid over-correcting stopped-down shots). Returns `None` if all
    /// tables in the archive are `0x6FFE` placeholders.
    pub fn select_table(&self, f_number: Option<f64>) -> Option<&LscTable> {
        let stop_idx = aperture_band(f_number);

        // 1. Calibrated per-unit `LSCAAN*` tables (skipping stock `0x6FFE` template placeholders).
        let calibrated_per_unit: Vec<&LscTable> = self
            .tables
            .iter()
            .filter(|t| t.is_per_unit() && !t.is_template_placeholder())
            .collect();
        if !calibrated_per_unit.is_empty() {
            let preferred_name = match stop_idx {
                0 => "LSCAAN0.BIN",
                1 => "LSCAAN4.BIN",
                _ => "LSCAAN8.BIN",
            };
            if let Some(&t) = calibrated_per_unit
                .iter()
                .find(|t| t.name == preferred_name)
            {
                return Some(t);
            }
            return Some(calibrated_per_unit[0]);
        }

        // 2. Nominal aperture-indexed optical tables (`LSCIQN1..3.BIN` or `LSCIQ2..3.BIN`).
        let nominal_candidates: &[&str] = match stop_idx {
            0 => &["LSCIQN1.BIN", "LSCIQ2.BIN", "LSCIQN2.BIN", "LSCIQN3.BIN"],
            1 => &["LSCIQN2.BIN", "LSCIQ2.BIN", "LSCIQN3.BIN", "LSCIQN1.BIN"],
            _ => &["LSCIQN3.BIN", "LSCIQ3.BIN", "LSCIQN2.BIN", "LSCIQN1.BIN"],
        };
        for &want in nominal_candidates {
            if let Some(t) = self
                .tables
                .iter()
                .find(|t| t.name == want && !t.is_template_placeholder())
            {
                return Some(t);
            }
        }

        self.tables.iter().find(|t| !t.is_template_placeholder())
    }
}

/// Map EXIF `FNumber` onto X-HF1's 3-band optical table index (`0` wide, `1` mid, `2` stopped-down).
fn aperture_band(f_number: Option<f64>) -> usize {
    match f_number {
        Some(f) if f.is_finite() && f > 0.0 && f <= 3.4 => 0,
        Some(f) if f.is_finite() && f > 3.4 && f <= 6.3 => 1,
        _ => 2,
    }
}

// ---------------------------------------------------------------------------
// `LENIQ.BIN` (`LDC1..3.BIN`, `CA1..3.BIN`, `LSCIQ2..3.BIN`) -> WarpRectilinear (§6.4)
// ---------------------------------------------------------------------------

/// Parsed `6500` block `0x0037` 2D lens-distortion displacement grid (`LDC*.BIN`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LdcTable {
    pub name: String,
    pub step_x_log2: u8,
    pub step_y_log2: u8,
    pub grid_w: u8,
    pub grid_h: u8,
    pub ref_w: u16,
    pub ref_h: u16,
    /// Row-major `grid_h * grid_w` signed `(dx, dy)` fixed-point displacement vectors (Q10.5 px).
    pub displacements: Vec<(i16, i16)>,
}

impl LdcTable {
    pub fn parse(name: &str, data: &[u8]) -> Result<Self> {
        let hdr = parse_block6500_header(data)
            .map_err(|e| X5Error::LeniqInvalid(format!("{name}: {e}")))?;
        if hdr.block_id != BLOCK6500_ID_LDC || hdr.version != 1 {
            return Err(X5Error::LeniqInvalid(format!(
                "{name}: expected block_id=0x0037 ver=1, got 0x{:04x} ver={}",
                hdr.block_id, hdr.version
            )));
        }
        if data.len() < 0x40 || &data[0x18..0x1C] != PAR0_MAGIC {
            return Err(X5Error::LeniqInvalid(format!("{name}: missing PAR0")));
        }
        let par_len = u32::from_le_bytes([data[0x1C], data[0x1D], data[0x1E], data[0x1F]]) as usize;
        let dat_off = 0x20usize
            .checked_add(par_len)
            .ok_or_else(|| X5Error::LeniqInvalid(format!("{name}: PAR0 overflow")))?;
        if par_len < 0x0C || dat_off + 8 > data.len() {
            return Err(X5Error::LeniqInvalid(format!(
                "{name}: invalid PAR0 length {par_len}"
            )));
        }

        let step_x_log2 = data[0x20];
        let step_y_log2 = data[0x21];
        let grid_w = data[0x22];
        let grid_h = data[0x23];
        let ref_w = u16::from_le_bytes([data[0x24], data[0x25]]);
        let ref_h = u16::from_le_bytes([data[0x26], data[0x27]]);

        if !(4..=12).contains(&step_x_log2)
            || !(4..=12).contains(&step_y_log2)
            || grid_w < 4
            || grid_h < 4
            || ref_w < 16
            || ref_h < 16
        {
            return Err(X5Error::LeniqInvalid(format!(
                "{name}: invalid LDC geometry grid={grid_w}x{grid_h} ref={ref_w}x{ref_h}"
            )));
        }

        if &data[dat_off..dat_off + 4] != DAT0_MAGIC {
            return Err(X5Error::LeniqInvalid(format!("{name}: missing DAT0")));
        }
        let dat_len = u32::from_le_bytes([
            data[dat_off + 4],
            data[dat_off + 5],
            data[dat_off + 6],
            data[dat_off + 7],
        ]) as usize;
        let nodes = (grid_w as usize) * (grid_h as usize);
        let expected = nodes * 4;
        if dat_len != expected || dat_off + 8 + expected != data.len() {
            return Err(X5Error::LeniqInvalid(format!(
                "{name}: DAT0 length 0x{dat_len:x} != expected 0x{expected:x}"
            )));
        }

        let payload = &data[dat_off + 8..];
        let mut displacements = Vec::with_capacity(nodes);
        for i in 0..nodes {
            let b = i * 4;
            let dx = i16::from_le_bytes([payload[b], payload[b + 1]]);
            let dy = i16::from_le_bytes([payload[b + 2], payload[b + 3]]);
            displacements.push((dx, dy));
        }

        Ok(Self {
            name: name.to_string(),
            step_x_log2,
            step_y_log2,
            grid_w,
            grid_h,
            ref_w,
            ref_h,
            displacements,
        })
    }

    /// Fit DNG 1.4 radial polynomial `[kr0, kr1, kr2, kr3]` (`r` normalized to corner radius `1.0`)
    /// via 3x3 normal-equation least squares with unit center scale `kr0 = 1.0`.
    pub fn fit_radial_polynomial(&self) -> [f64; 4] {
        // Fixed-point displacement scale: 1/32 pixel (Q10.5) in SPCA6500 LDC mesh.
        const LDC_SUBPIXEL_SCALE: f64 = 1.0 / 32.0;

        let step_x = (1u32 << (self.step_x_log2 as u32)) as f64;
        let step_y = (1u32 << (self.step_y_log2 as u32)) as f64;
        let half_w = (self.ref_w as f64) * 0.5;
        let half_h = (self.ref_h as f64) * 0.5;
        let r_max = half_w.hypot(half_h);
        if r_max <= 0.0 {
            return [1.0, 0.0, 0.0, 0.0];
        }

        // Active columns/rows covering `[0..ref_w]` and `[0..ref_h]` (excluding right pad columns).
        let active_cols =
            (((self.ref_w as f64) / step_x).round() as usize + 1).min(self.grid_w as usize);
        let active_rows =
            (((self.ref_h as f64) / step_y).round() as usize + 1).min(self.grid_h as usize);

        // Model: src/dst - 1 = kr1 * r^2 + kr2 * r^4 + kr3 * r^6 (with kr0 = 1.0).
        let mut ata = [[0.0f64; 3]; 3];
        let mut atb = [0.0f64; 3];
        let mut used = 0usize;

        for row in 0..active_rows {
            let y = (row as f64) * step_y - half_h;
            for col in 0..active_cols {
                let x = (col as f64) * step_x - half_w;
                let r_px = x.hypot(y);
                let r = r_px / r_max;
                if !(0.05..=0.98).contains(&r) {
                    continue;
                }
                let (dx_q, dy_q) = self.displacements[row * (self.grid_w as usize) + col];
                let dx = (dx_q as f64) * LDC_SUBPIXEL_SCALE;
                let dy = (dy_q as f64) * LDC_SUBPIXEL_SCALE;
                // Radial projection delta_r / r_px = (x*dx + y*dy) / r_px^2.
                let rel = (x * dx + y * dy) / (r_px * r_px);
                let r2 = r * r;
                let basis = [r2, r2 * r2, r2 * r2 * r2];
                for i in 0..3 {
                    atb[i] += basis[i] * rel;
                    for j in 0..3 {
                        ata[i][j] += basis[i] * basis[j];
                    }
                }
                used += 1;
            }
        }
        // Small Tikhonov regularization for numerical stability on higher-order terms.
        for (i, row) in ata.iter_mut().enumerate() {
            row[i] += 1e-6;
        }

        if used < 6 {
            return [1.0, 0.0, 0.0, 0.0];
        }
        match solve_3x3(ata, atb) {
            Some([k1, k2, k3])
                if k1.is_finite()
                    && k2.is_finite()
                    && k3.is_finite()
                    && k1.abs() < 0.5
                    && k2.abs() < 0.5
                    && k3.abs() < 0.5 =>
            {
                [1.0, k1, k2, k3]
            }
            _ => [1.0, 0.0, 0.0, 0.0],
        }
    }
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut pivot = col;
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            if row[col].abs() > a[pivot][col].abs() {
                pivot = r;
            }
        }
        if a[pivot][col].abs() < 1e-15 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        let pivot_row = a[col];
        let diag = pivot_row[col];
        for r in (col + 1)..3 {
            let factor = a[r][col] / diag;
            for (cell, &pv) in a[r][col..3].iter_mut().zip(&pivot_row[col..3]) {
                *cell -= factor * pv;
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = [0.0f64; 3];
    for i in (0..3).rev() {
        let mut sum = b[i];
        for j in (i + 1)..3 {
            sum -= a[i][j] * x[j];
        }
        x[i] = sum / a[i][i];
    }
    Some(x)
}

/// 3-plane RGB DNG 1.4 `WarpRectilinear` (Opcode ID `1`) parameter block (`SPEC.md` §6.4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WarpRectilinearParams {
    /// Per-plane `[kr0, kr1, kr2, kr3]` radial coefficients for R, G, B (tangential = 0).
    pub planes: [[f64; 4]; 3],
    /// Normalized optical center in `[0.0, 1.0]`.
    pub center_x: f64,
    pub center_y: f64,
}

impl WarpRectilinearParams {
    /// Factory FUJINON 10.8mm f/2.8 3-plane `LDC0 + CA0` rectilinear distortion + lateral
    /// chromatic aberration polynomial fit (matches in-camera `v2.0.0-x.5.1` `184`-B `OpcodeList3`,
    /// `0xC74E` / `51022`, strictly monotonic on `[0, 1]`).
    pub const XHF1_FACTORY_LDC0_CA0: Self = Self {
        planes: [
            [
                1.001_564_961_487_724_4,
                -0.099_237_225_046_331_73,
                -0.071_032_793_461_067_82,
                0.050_589_066_353_470_054,
            ],
            [
                1.001_825_691_322_624_7,
                -0.099_230_239_728_913_87,
                -0.072_486_345_666_265_47,
                0.051_561_809_464_277_9,
            ],
            [
                1.002_846_938_350_833_6,
                -0.099_475_939_082_205_92,
                -0.074_215_824_607_771_83,
                0.052_634_381_808_372_66,
            ],
        ],
        center_x: 0.5,
        center_y: 0.5,
    };
}

/// Parsed `A:\RO_RES\IQ\LENIQ.BIN` `FIF1` archive (`CA1..3`, `CFC1`, `LDC1..3`, `LDCW1..3`, `LSCIQ2..3`).
#[derive(Debug, Clone)]
pub struct LeniqArchive {
    pub ca_count: usize,
    pub ldc_tables: Vec<LdcTable>,
    pub lsc_tables: Vec<LscTable>,
}

impl LeniqArchive {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let fif = Fif1Archive::parse(bytes)?;
        let mut ca_count = 0usize;
        let mut ldc_tables = Vec::new();
        let mut lsc_tables = Vec::new();

        for meta in fif.entries() {
            let entry = fif
                .entry(&meta.name)
                .ok_or_else(|| X5Error::LeniqInvalid("missing FIF1 entry".to_string()))?;
            let hdr = parse_block6500_header(entry.data)
                .map_err(|e| X5Error::LeniqInvalid(format!("{}: {e}", meta.name)))?;
            let _ = (hdr.flags, hdr.body_len);
            match hdr.block_id {
                BLOCK6500_ID_CA => ca_count += 1,
                BLOCK6500_ID_CFC => {}
                BLOCK6500_ID_LDC => ldc_tables.push(LdcTable::parse(&meta.name, entry.data)?),
                BLOCK6500_ID_LSC => lsc_tables.push(LscTable::parse(&meta.name, entry.data)?),
                other => {
                    return Err(X5Error::LeniqInvalid(format!(
                        "{}: unexpected 6500 block_id 0x{other:04x}",
                        meta.name
                    )));
                }
            }
        }

        if ldc_tables.is_empty() && lsc_tables.is_empty() {
            return Err(X5Error::LeniqInvalid(
                "LENIQ.BIN contains neither LDC nor LSC tables".to_string(),
            ));
        }

        Ok(Self {
            ca_count,
            ldc_tables,
            lsc_tables,
        })
    }

    /// Select a fallback `LSCIQ2..3.BIN` shading table from `LENIQ.BIN` when `LSCIQ.BIN` is absent.
    pub fn select_lsc_table(&self, f_number: Option<f64>) -> Option<&LscTable> {
        let want = match aperture_band(f_number) {
            0 | 1 => "LSCIQ2.BIN",
            _ => "LSCIQ3.BIN",
        };
        self.lsc_tables
            .iter()
            .find(|t| t.name == want && !t.is_template_placeholder())
            .or_else(|| {
                self.lsc_tables
                    .iter()
                    .find(|t| !t.is_template_placeholder())
            })
    }

    /// Fit a non-destructive 3-plane `WarpRectilinear` opcode parameter set from `LDC1..3.BIN`.
    pub fn fit_warp_rectilinear(&self, f_number: Option<f64>) -> Result<WarpRectilinearParams> {
        let want = match aperture_band(f_number) {
            0 => "LDC1.BIN",
            1 => "LDC2.BIN",
            _ => "LDC3.BIN",
        };
        let table = self
            .ldc_tables
            .iter()
            .find(|t| t.name == want)
            .or_else(|| self.ldc_tables.first())
            .ok_or_else(|| {
                X5Error::LeniqInvalid("LENIQ.BIN has no LDC table for WarpRectilinear".to_string())
            })?;
        let poly = table.fit_radial_polynomial();
        Ok(WarpRectilinearParams {
            planes: [poly, poly, poly],
            center_x: 0.5,
            center_y: 0.5,
        })
    }
}
