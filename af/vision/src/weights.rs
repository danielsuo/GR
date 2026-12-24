//! Deterministic `#![no_std]` `GRPHQ7` v1 weight schema loader, serializer,
//! seeded synthetic weight generator (for zero-download CI & parity tests),
//! and compile-time `const fn` decoder lookup tables for `PersonHead-Nano`.
//!
//! No trained weight arrays or binary blobs are embedded in this crate. Our
//! self-trained `108,456`-byte `person_head_nano_v1.q7` weights live at
//! `af/vision/weights/person_head_nano_v1.q7` (pinned by `weights_meta.json`,
//! produced by `train/export_int8.py`) and are loaded from any (even
//! unaligned) `&[u8]` slice with zero heap allocation and zero `unsafe`.
//!
//! ## `GRPHQ7` v1 wire format (little-endian, `108,456` bytes)
//! - `[0..8]`     : magic `b"GRPHQ7\x00\x01"`
//! - `[8..12]`    : `format_version: u32 = 1`
//! - `[12..16]`   : `arch_id: u32 = 0x0080_0060` (`128x96` PersonHead-Nano v1)
//! - `[16..20]`   : `num_layers: u32 = 35`
//! - `[20..24]`   : `weight_q7_bytes: u32 = 91_360`
//! - `[24..28]`   : `total_channels: u32 = 1_892`
//! - `[28..32]`   : `payload_crc32: u32` (IEEE 802.3 CRC-32 over `[32..108456]`)
//! - `[32..91392]`     : packed `q7` weights (`91,360` `i8`, canonical 35-layer order)
//! - `[91392..98960]`  : fused biases (`1,892` LE `i32`)
//! - `[98960..106528]` : per-channel Q31 multipliers (`1,892` LE `i32`)
//! - `[106528..108420]`: per-channel shifts (`1,892` `i8`)
//! - `[108420..108455]`: per-layer `zp_out` (`35` `i8`)
//! - `[108455]`        : reserved padding byte (must be `0`)

use crate::kernels::{Q7_MAX, Q7_MIN, SHIFT_MAX, SHIFT_MIN};
use crate::person_head::{
    ModelError, PersonHeadWeights, QConvParams, QDsParams, MAX_WEIGHT_BUDGET_BYTES,
};
use thiserror::Error;

pub const Q7_MAGIC: [u8; 8] = *b"GRPHQ7\x00\x01";
pub const Q7_FORMAT_VERSION: u32 = 1;
pub const Q7_ARCH_ID: u32 = 0x0080_0060;
pub const Q7_NUM_LAYERS: usize = 35;
pub const Q7_HEADER_BYTES: usize = 32;

pub const WEIGHT_Q7_BYTES: usize = 91_360;
pub const TOTAL_CHANNELS: usize = 1_892;
pub const BIAS_I32_BYTES: usize = TOTAL_CHANNELS * 4;
pub const MULT_I32_BYTES: usize = TOTAL_CHANNELS * 4;
pub const SHIFT_I8_BYTES: usize = TOTAL_CHANNELS;
pub const ZP_SECTION_BYTES: usize = Q7_NUM_LAYERS + 1; // 35 zp_out + 1 zero pad
pub const LUT_BYTES: usize = (256 + 256) * 2;
pub const TOTAL_PARAM_BYTES: usize =
    WEIGHT_Q7_BYTES + BIAS_I32_BYTES + MULT_I32_BYTES + SHIFT_I8_BYTES;
pub const TOTAL_PARAM_AND_LUT_BYTES: usize = TOTAL_PARAM_BYTES + LUT_BYTES;
pub const Q7_FILE_BYTES: usize = Q7_HEADER_BYTES + TOTAL_PARAM_BYTES + ZP_SECTION_BYTES;

/// Default deterministic seed used for zero-download synthetic parity checks.
pub const DEFAULT_SYNTHETIC_SEED: u64 = 0x6772_5048_0001;

const _: () = {
    assert!(TOTAL_PARAM_BYTES == 108_388);
    assert!(TOTAL_PARAM_AND_LUT_BYTES == 109_412);
    assert!(Q7_FILE_BYTES == 108_456);
    assert!(Q7_FILE_BYTES + LUT_BYTES <= MAX_WEIGHT_BUDGET_BYTES);
    assert!(WEIGHT_Q7_BYTES.is_multiple_of(16));
};

#[derive(Clone, Copy)]
struct LayerSpec {
    name: &'static str,
    w_len: usize,
    c_out: usize,
    fan_in: usize,
    zp_out: i8,
}

const fn spec(
    name: &'static str,
    w_len: usize,
    c_out: usize,
    fan_in: usize,
    zp_out: i8,
) -> LayerSpec {
    LayerSpec {
        name,
        w_len,
        c_out,
        fan_in,
        zp_out,
    }
}

/// Canonical 35-layer serialization order (must match `train/export_int8.py`).
const LAYER_SPECS: [LayerSpec; Q7_NUM_LAYERS] = [
    spec("stem", 16 * 32, 16, 27, -128),
    spec("s2_0_dw", 16 * 9, 16, 9, -128),
    spec("s2_0_pw", 16 * 32, 32, 16, -128),
    spec("s2_1_dw", 32 * 9, 32, 9, -128),
    spec("s2_1_pw", 32 * 32, 32, 32, 0),
    spec("lat_p2", 32 * 16, 16, 32, 0),
    spec("s3_0_dw", 32 * 9, 32, 9, -128),
    spec("s3_0_pw", 32 * 64, 64, 32, -128),
    spec("s3_1_dw", 64 * 9, 64, 9, -128),
    spec("s3_1_pw", 64 * 64, 64, 64, 0),
    spec("lat_p3", 64 * 32, 32, 64, 0),
    spec("s4_0_dw", 64 * 9, 64, 9, -128),
    spec("s4_0_pw", 64 * 96, 96, 64, -128),
    spec("s4_1_dw", 96 * 9, 96, 9, -128),
    spec("s4_1_pw", 96 * 96, 96, 96, 0),
    spec("s4_2_dw", 96 * 9, 96, 9, -128),
    spec("s4_2_pw", 96 * 96, 96, 96, 0),
    spec("s4_3_dw", 96 * 9, 96, 9, -128),
    spec("s4_3_pw", 96 * 96, 96, 96, 0),
    spec("lat_p4", 96 * 32, 32, 96, 0),
    spec("s5_0_dw", 96 * 9, 96, 9, -128),
    spec("s5_0_pw", 96 * 128, 128, 96, -128),
    spec("s5_1_dw", 128 * 9, 128, 9, -128),
    spec("s5_1_pw", 128 * 128, 128, 128, 0),
    spec("lat_p5", 128 * 32, 32, 128, -128),
    spec("fpn4_dw", 32 * 9, 32, 9, -128),
    spec("fpn4_pw", 32 * 32, 32, 32, -128),
    spec("fpn3_dw", 32 * 9, 32, 9, -128),
    spec("fpn3_pw", 32 * 32, 32, 32, -128),
    spec("up_p2", 32 * 16, 16, 32, -128),
    spec("fpn2_dw", 16 * 9, 16, 9, -128),
    spec("fpn2_pw", 16 * 16, 16, 16, -128),
    spec("head_p2", 16 * 12, 12, 16, 0),
    spec("head_p3", 32 * 12, 12, 32, 0),
    spec("head_p4", 32 * 12, 12, 32, 0),
];

const fn compute_offsets() -> ([usize; Q7_NUM_LAYERS], [usize; Q7_NUM_LAYERS]) {
    let mut wo = [0_usize; Q7_NUM_LAYERS];
    let mut co = [0_usize; Q7_NUM_LAYERS];
    let mut w = 0_usize;
    let mut c = 0_usize;
    let mut i = 0_usize;
    while i < Q7_NUM_LAYERS {
        wo[i] = w;
        co[i] = c;
        w += LAYER_SPECS[i].w_len;
        c += LAYER_SPECS[i].c_out;
        i += 1;
    }
    assert!(w == WEIGHT_Q7_BYTES);
    assert!(c == TOTAL_CHANNELS);
    (wo, co)
}

const LAYER_OFFSETS: ([usize; Q7_NUM_LAYERS], [usize; Q7_NUM_LAYERS]) = compute_offsets();

/// Compile-time `exp(x)` for `x in [-16, 16]` via `x = k * ln(2) + r`
/// (`|r| <= 0.35`) and a 16-term Taylor series (error `< 1e-15`).
const fn const_exp(x: f64) -> f64 {
    const LN2: f64 = core::f64::consts::LN_2;
    let kf = x / LN2;
    let k = if kf >= 0.0 {
        (kf + 0.5) as i32
    } else {
        (kf - 0.5) as i32
    };
    let r = x - (k as f64) * LN2;
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let mut n = 1_u32;
    while n <= 16 {
        term *= r / (n as f64);
        sum += term;
        n += 1;
    }
    if k >= 0 {
        sum * ((1_u64 << (k as u32)) as f64)
    } else {
        sum / ((1_u64 << ((-k) as u32)) as f64)
    }
}

const fn build_sigmoid_lut() -> [u16; 256] {
    let mut out = [0_u16; 256];
    let mut i = 0_usize;
    while i < 256 {
        let q = (i as i32) - 128;
        let z = (q as f64) / 16.0; // S_LOGIT = 1/16
        let s = 1.0 / (1.0 + const_exp(-z));
        let v = (s * 65_535.0 + 0.5) as u32;
        out[i] = if v > 65_535 { 65_535 } else { v as u16 };
        i += 1;
    }
    out
}

const fn build_exp_lut() -> [u16; 256] {
    let mut out = [0_u16; 256];
    let mut i = 0_usize;
    while i < 256 {
        let q = (i as i32) - 128;
        let e = const_exp((q as f64) / 32.0); // S_REG = 1/32
        let v = (e * 1024.0 + 0.5) as u32;
        assert!(v <= 65_535);
        out[i] = v as u16;
        i += 1;
    }
    out
}

/// `round(sigmoid(q / 16.0) * 65535)` indexed by `(q as i16 + 128) as usize`.
pub static SIGMOID_LUT_Q16: [u16; 256] = build_sigmoid_lut();

/// `round(exp(q / 32.0) * 1024)` (`Q6.10`) indexed by `(q as i16 + 128) as usize`.
pub static EXP_LUT_Q10: [u16; 256] = build_exp_lut();

/// IEEE 802.3 CRC-32 (polynomial `0xEDB8_8320`, matches `zlib.crc32`).
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = !0_u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

/// Error returned when decoding a `GRPHQ7` v1 weight buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum Q7LoadError {
    #[error("invalid .q7 length {actual} (expected {expected})")]
    BadLength { expected: usize, actual: usize },
    #[error("invalid .q7 magic header")]
    BadMagic,
    #[error("unsupported .q7 format version {actual} (expected {expected})")]
    BadVersion { expected: u32, actual: u32 },
    #[error("mismatched .q7 arch_id 0x{actual:08x} (expected 0x{expected:08x})")]
    BadArchId { expected: u32, actual: u32 },
    #[error(
        "mismatched .q7 header counts (layers={layers}, weights={weights}, channels={channels})"
    )]
    BadHeaderCounts {
        layers: u32,
        weights: u32,
        channels: u32,
    },
    #[error("non-zero .q7 reserved padding byte 0x{0:02x}")]
    NonZeroReserved(u8),
    #[error(".q7 payload CRC-32 mismatch (expected 0x{expected:08x}, actual 0x{actual:08x})")]
    CrcMismatch { expected: u32, actual: u32 },
    #[error("invalid quantized model parameters: {0}")]
    Model(#[from] ModelError),
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_i32_le(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Fixed-size, 16-byte-aligned, zero-heap `#![no_std]` backing store for one
/// `PersonHead-Nano` v1 quantized model (`108,388` parameter bytes + `35` `zp_out`).
#[repr(C, align(16))]
#[derive(Clone, PartialEq, Eq)]
pub struct OwnedPersonHeadWeights {
    weights: [i8; WEIGHT_Q7_BYTES],
    bias: [i32; TOTAL_CHANNELS],
    mult: [i32; TOTAL_CHANNELS],
    shift: [i8; TOTAL_CHANNELS],
    zp_out: [i8; Q7_NUM_LAYERS],
}

impl Default for OwnedPersonHeadWeights {
    fn default() -> Self {
        Self::new()
    }
}

impl OwnedPersonHeadWeights {
    /// Construct an all-zero store initialized with canonical `zp_out` values.
    pub const fn new() -> Self {
        let mut zp_out = [0_i8; Q7_NUM_LAYERS];
        let mut i = 0;
        while i < Q7_NUM_LAYERS {
            zp_out[i] = LAYER_SPECS[i].zp_out;
            i += 1;
        }
        Self {
            weights: [0; WEIGHT_Q7_BYTES],
            bias: [0; TOTAL_CHANNELS],
            mult: [0; TOTAL_CHANNELS],
            shift: [0; TOTAL_CHANNELS],
            zp_out,
        }
    }

    /// Parse and fully validate a `GRPHQ7` v1 byte slice (any alignment) into
    /// `self`. Leaves `self` untouched if any header, CRC-32, or parameter
    /// invariant check fails.
    pub fn load_from_q7_bytes(&mut self, bytes: &[u8]) -> Result<(), Q7LoadError> {
        if bytes.len() != Q7_FILE_BYTES {
            return Err(Q7LoadError::BadLength {
                expected: Q7_FILE_BYTES,
                actual: bytes.len(),
            });
        }
        if bytes[0..8] != Q7_MAGIC {
            return Err(Q7LoadError::BadMagic);
        }
        let version = read_u32_le(bytes, 8);
        if version != Q7_FORMAT_VERSION {
            return Err(Q7LoadError::BadVersion {
                expected: Q7_FORMAT_VERSION,
                actual: version,
            });
        }
        let arch_id = read_u32_le(bytes, 12);
        if arch_id != Q7_ARCH_ID {
            return Err(Q7LoadError::BadArchId {
                expected: Q7_ARCH_ID,
                actual: arch_id,
            });
        }
        let layers = read_u32_le(bytes, 16);
        let w_bytes = read_u32_le(bytes, 20);
        let channels = read_u32_le(bytes, 24);
        if layers != Q7_NUM_LAYERS as u32
            || w_bytes != WEIGHT_Q7_BYTES as u32
            || channels != TOTAL_CHANNELS as u32
        {
            return Err(Q7LoadError::BadHeaderCounts {
                layers,
                weights: w_bytes,
                channels,
            });
        }
        let expected_crc = read_u32_le(bytes, 28);
        let actual_crc = crc32_ieee(&bytes[Q7_HEADER_BYTES..]);
        if actual_crc != expected_crc {
            return Err(Q7LoadError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        let reserved = bytes[Q7_FILE_BYTES - 1];
        if reserved != 0 {
            return Err(Q7LoadError::NonZeroReserved(reserved));
        }

        let w_base = Q7_HEADER_BYTES;
        let b_base = w_base + WEIGHT_Q7_BYTES;
        let m_base = b_base + BIAS_I32_BYTES;
        let s_base = m_base + MULT_I32_BYTES;
        let z_base = s_base + SHIFT_I8_BYTES;

        // Validate every layer invariant before mutating `self`.
        let (wo, co) = LAYER_OFFSETS;
        for (li, sp) in LAYER_SPECS.iter().enumerate() {
            let zp = bytes[z_base + li] as i8;
            if zp != sp.zp_out {
                return Err(ModelError::ZeroPointMismatch {
                    layer: sp.name,
                    expected: sp.zp_out,
                    actual: zp,
                }
                .into());
            }
            let ws = w_base + wo[li];
            for index in 0..sp.w_len {
                let value = bytes[ws + index] as i8;
                if !(Q7_MIN..=Q7_MAX).contains(&value) {
                    return Err(ModelError::WeightOutOfQ7 {
                        layer: sp.name,
                        index,
                        value,
                    }
                    .into());
                }
            }
            let worst_mac = 128_i64 * i64::from(Q7_MAX) * (sp.fan_in as i64);
            let cs = co[li];
            for channel in 0..sp.c_out {
                let sh = bytes[s_base + cs + channel] as i8;
                if !(SHIFT_MIN..=SHIFT_MAX).contains(&sh) {
                    return Err(ModelError::ShiftOutOfRange {
                        layer: sp.name,
                        channel,
                        value: sh,
                    }
                    .into());
                }
                let bias = read_i32_le(bytes, b_base + (cs + channel) * 4);
                let bound = i64::from(bias).abs() + worst_mac;
                if bound > i64::from(i32::MAX) {
                    return Err(ModelError::AccumulatorOverflow {
                        layer: sp.name,
                        channel,
                        bound,
                    }
                    .into());
                }
            }
        }

        for (i, dst) in self.weights.iter_mut().enumerate() {
            *dst = bytes[w_base + i] as i8;
        }
        for i in 0..TOTAL_CHANNELS {
            self.bias[i] = read_i32_le(bytes, b_base + i * 4);
            self.mult[i] = read_i32_le(bytes, m_base + i * 4);
            self.shift[i] = bytes[s_base + i] as i8;
        }
        for (i, dst) in self.zp_out.iter_mut().enumerate() {
            *dst = bytes[z_base + i] as i8;
        }
        Ok(())
    }

    /// Serialize `self` into the canonical `GRPHQ7` v1 wire format.
    pub fn write_q7_bytes(&self, out: &mut [u8; Q7_FILE_BYTES]) {
        out[0..8].copy_from_slice(&Q7_MAGIC);
        out[8..12].copy_from_slice(&Q7_FORMAT_VERSION.to_le_bytes());
        out[12..16].copy_from_slice(&Q7_ARCH_ID.to_le_bytes());
        out[16..20].copy_from_slice(&(Q7_NUM_LAYERS as u32).to_le_bytes());
        out[20..24].copy_from_slice(&(WEIGHT_Q7_BYTES as u32).to_le_bytes());
        out[24..28].copy_from_slice(&(TOTAL_CHANNELS as u32).to_le_bytes());

        let w_base = Q7_HEADER_BYTES;
        let b_base = w_base + WEIGHT_Q7_BYTES;
        let m_base = b_base + BIAS_I32_BYTES;
        let s_base = m_base + MULT_I32_BYTES;
        let z_base = s_base + SHIFT_I8_BYTES;

        for (i, &v) in self.weights.iter().enumerate() {
            out[w_base + i] = v as u8;
        }
        for i in 0..TOTAL_CHANNELS {
            let bo = b_base + i * 4;
            let mo = m_base + i * 4;
            out[bo..bo + 4].copy_from_slice(&self.bias[i].to_le_bytes());
            out[mo..mo + 4].copy_from_slice(&self.mult[i].to_le_bytes());
            out[s_base + i] = self.shift[i] as u8;
        }
        for (i, &v) in self.zp_out.iter().enumerate() {
            out[z_base + i] = v as u8;
        }
        out[Q7_FILE_BYTES - 1] = 0;

        let crc = crc32_ieee(&out[Q7_HEADER_BYTES..]);
        out[28..32].copy_from_slice(&crc.to_le_bytes());
    }

    /// Fill `self` with deterministic, non-trivial, strictly valid `q7x8`
    /// synthetic weights (via `splitmix64`) that exercise every layer, shift
    /// range, saturation path, and head/decoder output without downloading any
    /// trained model artifact.
    pub fn fill_synthetic_seeded(&mut self, seed: u64) {
        let mut st = seed;
        let (wo, co) = LAYER_OFFSETS;
        for (li, sp) in LAYER_SPECS.iter().enumerate() {
            self.zp_out[li] = sp.zp_out;
            let ws = wo[li];
            for k in 0..sp.w_len {
                self.weights[ws + k] = ((splitmix64(&mut st) % 127) as i16 - 63) as i8;
            }
            let cs = co[li];
            let base_shift: i8 = match sp.fan_in {
                9 => -6,
                16 | 27 => -7,
                32 => -8,
                64 => -9,
                _ => -10,
            };
            for ch in 0..sp.c_out {
                let r = splitmix64(&mut st);
                self.mult[cs + ch] = (1_i32 << 30) + ((r & 0x3fff_ffff) as i32);
                self.shift[cs + ch] = base_shift + (((r >> 32) % 3) as i8 - 1);
                let b_raw = ((splitmix64(&mut st) % 16_385) as i32) - 8_192;
                // Keep stem/backbone active and heads yielding varied sparse logits.
                self.bias[cs + ch] = if sp.name.starts_with("head_") && ch < 2 {
                    b_raw - 4_096
                } else {
                    b_raw
                };
            }
        }
    }

    /// Fill `self` with uniform `w_val` weights and `shift` (for extremal
    /// `[-63, +63]` overflow-freedom tests).
    pub fn fill_uniform(&mut self, w_val: i8, shift: i8) {
        self.weights.fill(w_val);
        self.bias.fill(0);
        self.mult.fill(1 << 30);
        self.shift.fill(shift);
        for (li, sp) in LAYER_SPECS.iter().enumerate() {
            self.zp_out[li] = sp.zp_out;
        }
    }

    #[inline]
    fn layer(&self, idx: usize) -> QConvParams<'_> {
        let sp = LAYER_SPECS[idx];
        let w0 = LAYER_OFFSETS.0[idx];
        let c0 = LAYER_OFFSETS.1[idx];
        QConvParams {
            weights: &self.weights[w0..w0 + sp.w_len],
            bias: &self.bias[c0..c0 + sp.c_out],
            mult: &self.mult[c0..c0 + sp.c_out],
            shift: &self.shift[c0..c0 + sp.c_out],
            zp_out: self.zp_out[idx],
        }
    }

    #[inline]
    fn ds(&self, dw_idx: usize) -> QDsParams<'_> {
        QDsParams {
            dw: self.layer(dw_idx),
            pw: self.layer(dw_idx + 1),
        }
    }

    /// Borrow a zero-copy `PersonHeadWeights` view over `self`.
    pub fn as_weights(&self) -> PersonHeadWeights<'_> {
        PersonHeadWeights {
            stem: self.layer(0),
            s2_0: self.ds(1),
            s2_1: self.ds(3),
            lat_p2: self.layer(5),
            s3_0: self.ds(6),
            s3_1: self.ds(8),
            lat_p3: self.layer(10),
            s4_0: self.ds(11),
            s4_1: self.ds(13),
            s4_2: self.ds(15),
            s4_3: self.ds(17),
            lat_p4: self.layer(19),
            s5_0: self.ds(20),
            s5_1: self.ds(22),
            lat_p5: self.layer(24),
            fpn4: self.ds(25),
            fpn3: self.ds(27),
            up_p2: self.layer(29),
            fpn2: self.ds(30),
            head_p2: self.layer(32),
            head_p3: self.layer(33),
            head_p4: self.layer(34),
        }
    }
}
