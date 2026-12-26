//! Fail-closed, zero-heap `GR4W v1` multi-expert weight-bank parser and exact
//! `vqrdmulh_s32` + `vqrshl_s32` layer executor (`K <= 16`, `zp = 0`).

use super::{
    align8, check_s8_shift_max, check_zero_pad, decode_i4_hi, decode_i4_lo, decode_tern_code,
    rd_f32, rd_i32_fast, rd_u16, rd_u16_fast, rd_u32, rd_u32_fast, requant_sym_s8,
    validate_i4_bytes, validate_i8_bytes, validate_rq_block, validate_tern_bytes,
    verify_common_header, Gr4wError, GR4W_FLAG_HAS_DELTA, GR4W_FLAG_HAS_MOE, GR4W_HEADER_BYTES,
    GR4W_MAX_EXPERTS,
};
use crate::afnn::AFNN_ALIGN;
#[cfg(all(target_arch = "arm", feature = "neon"))]
use crate::afnn::{
    kernels::{k1a_pw_q7x8, k4c_w4a8_unpack, GemmShape, K1Shape},
    Requant32,
};
use crate::afqw::json::{mark_seen, JsonCursor};
use crate::afqw::AfqwError;

/// Maximum layer descriptors in a `GR4W v1` expert (`T5-UL K=4` uses `121`).
pub const GR4W_V1_MAX_LAYERS: usize = 192;

/// Model slot tag declared in `GR4W v1` metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gr4wV1Slot {
    SceneNet,
    SplitPupil,
    Defocus,
    Policy,
}

impl Gr4wV1Slot {
    fn parse(s: &str) -> Result<Self, AfqwError> {
        match s {
            "scenenet" => Ok(Self::SceneNet),
            "split_pupil" => Ok(Self::SplitPupil),
            "defocus" => Ok(Self::Defocus),
            "policy" => Ok(Self::Policy),
            _ => Err(AfqwError::InvalidJson("unknown GR4W v1 slot")),
        }
    }
}

/// Per-layer precision tag in `GR4W v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gr4wV1Prec {
    K1aW8A8,
    K7aW8A8Sp50,
    U4dW5A8Dw,
    K4cW4A8,
    U3bW4A8Sp75,
    U0bW1p58Tl2,
    K7cW1p58Sp50,
    U3cW1p58Sp75,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum V1Width {
    W8,
    W5,
    W4,
    Tern,
}

impl Gr4wV1Prec {
    fn parse(s: &str) -> Result<Self, AfqwError> {
        match s {
            "K1a_w8a8" => Ok(Self::K1aW8A8),
            "K7a_w8a8_sp50" => Ok(Self::K7aW8A8Sp50),
            "U4d_w5a8_dw" => Ok(Self::U4dW5A8Dw),
            "K4c_w4a8" => Ok(Self::K4cW4A8),
            "U3b_w4a8_sp75" => Ok(Self::U3bW4A8Sp75),
            "U0b_w1p58_tl2" => Ok(Self::U0bW1p58Tl2),
            "K7c_w1p58_sp50" => Ok(Self::K7cW1p58Sp50),
            "U3c_w1p58_sp75" => Ok(Self::U3cW1p58Sp75),
            _ => Err(AfqwError::InvalidJson("unknown GR4W v1 prec_tag")),
        }
    }

    const fn width(self) -> V1Width {
        match self {
            Self::K1aW8A8 | Self::K7aW8A8Sp50 => V1Width::W8,
            Self::U4dW5A8Dw => V1Width::W5,
            Self::K4cW4A8 | Self::U3bW4A8Sp75 => V1Width::W4,
            Self::U0bW1p58Tl2 | Self::K7cW1p58Sp50 | Self::U3cW1p58Sp75 => V1Width::Tern,
        }
    }

    fn packed_len(self, count: usize) -> usize {
        match self.width() {
            V1Width::W8 | V1Width::W5 => count,
            V1Width::W4 => count.div_ceil(2),
            V1Width::Tern => count.div_ceil(4),
        }
    }
}

/// Validated descriptor for one `GR4W v1` layer (expert 0 layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gr4wV1Layer<'a> {
    pub name: &'a str,
    pub prec: Gr4wV1Prec,
    pub shape: [u16; 4],
    pub ndim: u8,
    pub oc: u16,
    pub k: u32,
    pub use_bcsr_1x4: bool,
    pub is_router: bool,
    pub e0_offset: u32,
    pub e0_packed_bytes: u32,
    pub max_requant_lsb_err: u8,
}

impl Gr4wV1Layer<'_> {
    const EMPTY: Self = Self {
        name: "",
        prec: Gr4wV1Prec::K1aW8A8,
        shape: [0; 4],
        ndim: 0,
        oc: 0,
        k: 0,
        use_bcsr_1x4: false,
        is_router: false,
        e0_offset: 0,
        e0_packed_bytes: 0,
        max_requant_lsb_err: 0,
    };
}

/// Zero-copy, fully validated `GR4W v1` multi-expert weight-bank pack.
#[derive(Debug, Clone)]
pub struct Gr4wV1Pack<'a> {
    raw: &'a [u8],
    crc32: u32,
    flags: u16,
    slot: Gr4wV1Slot,
    model_id: &'a str,
    rung: &'a str,
    num_experts: usize,
    num_layers: usize,
    num_router_layers: usize,
    blobs_off: usize,
    expert_starts: [u32; GR4W_MAX_EXPERTS],
    layers: [Gr4wV1Layer<'a>; GR4W_V1_MAX_LAYERS],
}

fn validate_v1_vals(prec: Gr4wV1Prec, bytes: &[u8], count: usize) -> Result<(), Gr4wError> {
    match prec.width() {
        V1Width::W8 => validate_i8_bytes(bytes, -127, 127),
        V1Width::W5 => validate_i8_bytes(bytes, -15, 15),
        V1Width::W4 => validate_i4_bytes(bytes, count, false),
        V1Width::Tern => validate_tern_bytes(bytes, count),
    }
}

fn v1_blob_len_checked(
    blobs: &[u8],
    off: usize,
    ly: &Gr4wV1Layer<'_>,
    deep_validate: bool,
) -> Result<usize, Gr4wError> {
    let oc = usize::from(ly.oc);
    let k = ly.k as usize;
    let pay_off = if deep_validate {
        validate_rq_block(blobs, off, oc, false, check_s8_shift_max())?
    } else {
        let rq_len = oc
            .checked_mul(9)
            .ok_or(Gr4wError::InvalidLayer("rq overflow"))?;
        off.checked_add(rq_len)
            .ok_or(Gr4wError::InvalidLayer("rq overflow"))?
    };
    let raw_end = if ly.use_bcsr_1x4 {
        let rp_len = rd_u32(blobs, pay_off)? as usize;
        let nnz = rd_u32(blobs, pay_off + 4)? as usize;
        let nb = oc.div_ceil(4);
        if rp_len != nb + 1 {
            return Err(Gr4wError::InvalidBcsr("row_ptr length mismatch"));
        }
        let max_nnz = nb
            .checked_mul(k)
            .ok_or(Gr4wError::InvalidBcsr("nnz overflow"))?;
        if nnz > max_nnz {
            return Err(Gr4wError::InvalidBcsr("nnz exceeds dense block count"));
        }
        let rp_off = pay_off + 8;
        let rp_bytes = rp_len
            .checked_mul(4)
            .ok_or(Gr4wError::InvalidBcsr("rp overflow"))?;
        let ci_off = rp_off
            .checked_add(rp_bytes)
            .ok_or(Gr4wError::InvalidBcsr("rp overflow"))?;
        let ci_bytes = nnz
            .checked_mul(2)
            .ok_or(Gr4wError::InvalidBcsr("ci overflow"))?;
        let va_off = ci_off
            .checked_add(ci_bytes)
            .ok_or(Gr4wError::InvalidBcsr("ci overflow"))?;
        let v_cnt = nnz
            .checked_mul(4)
            .ok_or(Gr4wError::InvalidBcsr("val count overflow"))?;
        let v_len = ly.prec.packed_len(v_cnt);
        let end = va_off
            .checked_add(v_len)
            .ok_or(Gr4wError::InvalidBcsr("val end overflow"))?;
        if end > blobs.len() {
            return Err(Gr4wError::Truncated {
                needed: end,
                actual: blobs.len(),
            });
        }
        if deep_validate {
            let mut prev = rd_u32_fast(blobs, rp_off) as usize;
            if prev != 0 {
                return Err(Gr4wError::InvalidBcsr("row_ptr[0] != 0"));
            }
            for b in 0..nb {
                let cur = rd_u32_fast(blobs, rp_off + (b + 1) * 4) as usize;
                if cur < prev || cur > nnz {
                    return Err(Gr4wError::InvalidBcsr("non-monotonic row_ptr"));
                }
                let mut last_c: Option<usize> = None;
                for idx in prev..cur {
                    let c = usize::from(rd_u16_fast(blobs, ci_off + idx * 2));
                    if c >= k {
                        return Err(Gr4wError::InvalidBcsr("col_idx >= k"));
                    }
                    if last_c.is_some_and(|lc| c <= lc) {
                        return Err(Gr4wError::InvalidBcsr("col_idx not strictly increasing"));
                    }
                    last_c = Some(c);
                }
                prev = cur;
            }
            if prev != nnz {
                return Err(Gr4wError::InvalidBcsr("row_ptr[last] != nnz"));
            }
            validate_v1_vals(ly.prec, &blobs[va_off..end], v_cnt)?;
        }
        end
    } else {
        let v_cnt = oc
            .checked_mul(k)
            .ok_or(Gr4wError::InvalidLayer("dense count overflow"))?;
        let v_len = ly.prec.packed_len(v_cnt);
        let end = pay_off
            .checked_add(v_len)
            .ok_or(Gr4wError::InvalidLayer("dense end overflow"))?;
        if end > blobs.len() {
            return Err(Gr4wError::Truncated {
                needed: end,
                actual: blobs.len(),
            });
        }
        if deep_validate {
            validate_v1_vals(ly.prec, &blobs[pay_off..end], v_cnt)?;
        }
        end
    };
    let padded_end = align8(raw_end)?;
    if padded_end > blobs.len() {
        return Err(Gr4wError::Truncated {
            needed: padded_end,
            actual: blobs.len(),
        });
    }
    if deep_validate {
        check_zero_pad(&blobs[raw_end..padded_end], "non-zero v1 blob padding")?;
    }
    Ok(padded_end - off)
}

fn validate_router_section(rb: &[u8]) -> Result<(), Gr4wError> {
    let mut pos = 0usize;
    while pos + 8 <= rb.len() {
        let sc = rd_f32(rb, pos)?;
        let sz = rd_u32(rb, pos + 4)? as usize;
        if sc <= 0.0 || sz == 0 {
            return Err(Gr4wError::InvalidLayer("invalid v1 router tensor"));
        }
        let end = (pos + 8)
            .checked_add(sz)
            .ok_or(Gr4wError::InvalidLayer("router overflow"))?;
        if end > rb.len() {
            return Err(Gr4wError::Truncated {
                needed: end,
                actual: rb.len(),
            });
        }
        validate_i8_bytes(&rb[pos + 8..end], -127, 127)?;
        pos = end;
    }
    check_zero_pad(&rb[pos..], "non-zero v1 router padding")
}

fn parse_v1_layer<'a>(cur: &mut JsonCursor<'a>) -> Result<Gr4wV1Layer<'a>, AfqwError> {
    let mut seen = 0u32;
    let mut ly = Gr4wV1Layer::EMPTY;
    cur.parse_object(|c, key| match key {
        "name" => {
            mark_seen(&mut seen, 0)?;
            ly.name = c.parse_str()?;
            ly.is_router = ly.name.starts_with("router.");
            Ok(())
        }
        "prec_tag" => {
            mark_seen(&mut seen, 1)?;
            ly.prec = Gr4wV1Prec::parse(c.parse_str()?)?;
            Ok(())
        }
        "shape" => {
            mark_seen(&mut seen, 2)?;
            let mut nd = 0usize;
            c.parse_array(|ac| {
                if nd >= 4 {
                    return Err(AfqwError::InvalidJson("layer shape rank > 4"));
                }
                let d = ac.parse_u64()?;
                if d == 0 || d > u64::from(u16::MAX) {
                    return Err(AfqwError::InvalidJson("layer shape dim out of range"));
                }
                ly.shape[nd] = d as u16;
                nd += 1;
                Ok(())
            })?;
            if nd < 2 {
                return Err(AfqwError::InvalidJson("layer shape rank < 2"));
            }
            ly.ndim = nd as u8;
            ly.oc = ly.shape[0];
            let mut k = 1u32;
            for &d in &ly.shape[1..nd] {
                k = k
                    .checked_mul(u32::from(d))
                    .ok_or(AfqwError::InvalidJson("layer k overflow"))?;
            }
            ly.k = k;
            Ok(())
        }
        "zp_in" => {
            mark_seen(&mut seen, 3)?;
            if c.parse_u64()? != 0 {
                return Err(AfqwError::InvalidJson("zp_in != 0"));
            }
            Ok(())
        }
        "zp_w" => {
            mark_seen(&mut seen, 4)?;
            if c.parse_u64()? != 0 {
                return Err(AfqwError::InvalidJson("zp_w != 0"));
            }
            Ok(())
        }
        "zp_out" => {
            mark_seen(&mut seen, 5)?;
            if c.parse_u64()? != 0 {
                return Err(AfqwError::InvalidJson("zp_out != 0"));
            }
            Ok(())
        }
        "use_bcsr_1x4" => {
            mark_seen(&mut seen, 6)?;
            ly.use_bcsr_1x4 = c.parse_bool()?;
            Ok(())
        }
        "actual_sparsity" => {
            mark_seen(&mut seen, 7)?;
            let sp = c.parse_f64()?;
            if !(0.0..=1.0).contains(&sp) {
                return Err(AfqwError::InvalidJson("actual_sparsity out of [0,1]"));
            }
            Ok(())
        }
        "packed_bytes" => {
            mark_seen(&mut seen, 8)?;
            ly.e0_packed_bytes = u32::try_from(c.parse_u64()?)
                .map_err(|_| AfqwError::InvalidJson("packed_bytes overflow"))?;
            Ok(())
        }
        "offset" => {
            mark_seen(&mut seen, 9)?;
            ly.e0_offset = u32::try_from(c.parse_u64()?)
                .map_err(|_| AfqwError::InvalidJson("offset overflow"))?;
            Ok(())
        }
        "max_requant_lsb_err" => {
            mark_seen(&mut seen, 10)?;
            ly.max_requant_lsb_err = u8::try_from(c.parse_u64()?)
                .map_err(|_| AfqwError::InvalidJson("max_requant_lsb_err overflow"))?;
            Ok(())
        }
        _ => Err(AfqwError::InvalidJson("unknown GR4W v1 layer key")),
    })?;
    if seen != (1u32 << 11) - 1 {
        return Err(AfqwError::InvalidJson("missing required GR4W v1 layer key"));
    }
    Ok(ly)
}

#[inline]
fn read_v1_val(width: V1Width, vals: &[u8], idx: usize) -> i8 {
    match width {
        V1Width::W8 | V1Width::W5 => vals[idx] as i8,
        V1Width::W4 => {
            let b = vals[idx >> 1];
            if (idx & 1) == 0 {
                decode_i4_lo(b)
            } else {
                decode_i4_hi(b)
            }
        }
        V1Width::Tern => decode_tern_code(vals[idx >> 2] >> ((idx & 3) * 2)),
    }
}

impl<'a> Gr4wV1Pack<'a> {
    /// Parses and exhaustively validates a `GR4W v1` container (all `K <= 16`
    /// experts, CRC-32, `zp = 0`, BCSR monotonicity, weight/shift ranges, and
    /// zero padding).
    pub fn parse(raw: &'a [u8]) -> Result<Self, Gr4wError> {
        let crc32 = verify_common_header(raw, 1)?;
        let flags = rd_u16(raw, 6)?;
        if (flags & !(GR4W_FLAG_HAS_MOE | GR4W_FLAG_HAS_DELTA)) != 0 {
            return Err(Gr4wError::InvalidHeader("reserved v1 flag bit set"));
        }
        let k_exp = usize::from(rd_u16(raw, 8)?);
        if k_exp == 0 || k_exp > GR4W_MAX_EXPERTS {
            return Err(Gr4wError::InvalidHeader("num_experts outside 1..=16"));
        }
        if ((flags & GR4W_FLAG_HAS_MOE) != 0) != (k_exp > 1) {
            return Err(Gr4wError::InvalidHeader(
                "HAS_MOE flag mismatches num_experts",
            ));
        }
        let n_layers = usize::from(rd_u16(raw, 10)?);
        if n_layers == 0 || n_layers > GR4W_V1_MAX_LAYERS {
            return Err(Gr4wError::InvalidHeader("num_layers out of range"));
        }
        let payload_off = rd_u32(raw, 20)? as usize;
        let meta_len = rd_u32(raw, 24)? as usize;
        let router_len = rd_u32(raw, 28)? as usize;
        if meta_len == 0
            || !meta_len.is_multiple_of(AFNN_ALIGN)
            || !router_len.is_multiple_of(AFNN_ALIGN)
            || !payload_off.is_multiple_of(AFNN_ALIGN)
        {
            return Err(Gr4wError::Unaligned(payload_off));
        }
        if GR4W_HEADER_BYTES.checked_add(meta_len) != Some(payload_off) {
            return Err(Gr4wError::InvalidHeader("payload_off != 64 + meta_len"));
        }
        let blobs_off = payload_off
            .checked_add(router_len)
            .ok_or(Gr4wError::InvalidHeader("blobs_off overflow"))?;
        if blobs_off > raw.len() {
            return Err(Gr4wError::Truncated {
                needed: blobs_off,
                actual: raw.len(),
            });
        }
        check_zero_pad(&raw[32..64], "non-zero v1 header reserved bytes")?;

        let mut seen = 0u32;
        let mut slot = Gr4wV1Slot::Policy;
        let mut model_id = "";
        let mut rung = "";
        let mut layers = [Gr4wV1Layer::EMPTY; GR4W_V1_MAX_LAYERS];
        let mut parsed_n = 0usize;
        let mut cur = JsonCursor::new(&raw[GR4W_HEADER_BYTES..payload_off])?;
        cur.parse_object(|c, key| match key {
            "gr4n_compat_version" => {
                mark_seen(&mut seen, 0)?;
                if c.parse_u64()? != 1 {
                    return Err(AfqwError::InvalidJson("gr4n_compat_version != 1"));
                }
                Ok(())
            }
            "slot" => {
                mark_seen(&mut seen, 1)?;
                slot = Gr4wV1Slot::parse(c.parse_str()?)?;
                Ok(())
            }
            "model_id" => {
                mark_seen(&mut seen, 2)?;
                model_id = c.parse_str()?;
                Ok(())
            }
            "rung" => {
                mark_seen(&mut seen, 3)?;
                rung = c.parse_str()?;
                Ok(())
            }
            "num_experts" => {
                mark_seen(&mut seen, 4)?;
                if c.parse_usize()? != k_exp {
                    return Err(AfqwError::InvalidJson("num_experts mismatch"));
                }
                Ok(())
            }
            "signed_s8_zp_free" => {
                mark_seen(&mut seen, 5)?;
                if !c.parse_bool()? {
                    return Err(AfqwError::InvalidJson("signed_s8_zp_free != true"));
                }
                Ok(())
            }
            "all_zp_zero" => {
                mark_seen(&mut seen, 6)?;
                if !c.parse_bool()? {
                    return Err(AfqwError::InvalidJson("all_zp_zero != true"));
                }
                Ok(())
            }
            "num_layers_per_expert" => {
                mark_seen(&mut seen, 7)?;
                if c.parse_usize()? != n_layers {
                    return Err(AfqwError::InvalidJson("num_layers_per_expert mismatch"));
                }
                Ok(())
            }
            "router_bytes" => {
                mark_seen(&mut seen, 8)?;
                if c.parse_usize()? != router_len {
                    return Err(AfqwError::InvalidJson("router_bytes mismatch"));
                }
                Ok(())
            }
            "layers" => {
                mark_seen(&mut seen, 9)?;
                c.parse_array(|ac| {
                    if parsed_n >= n_layers {
                        return Err(AfqwError::InvalidJson("too many layers"));
                    }
                    layers[parsed_n] = parse_v1_layer(ac)?;
                    parsed_n += 1;
                    Ok(())
                })
            }
            _ => Err(AfqwError::InvalidJson("unknown GR4W v1 root key")),
        })?;
        cur.expect_eof()?;
        if seen != (1u32 << 10) - 1 || parsed_n != n_layers {
            return Err(Gr4wError::InvalidJson(
                "missing required GR4W v1 root field",
            ));
        }

        // Router layers (if any) must be a contiguous prefix of expert 0.
        let mut n_router = 0usize;
        while n_router < n_layers && layers[n_router].is_router {
            n_router += 1;
        }
        if layers[n_router..n_layers].iter().any(|l| l.is_router) || n_router == n_layers {
            return Err(Gr4wError::InvalidLayer("non-prefix or all-router layers"));
        }

        validate_router_section(&raw[payload_off..blobs_off])?;
        let blobs = &raw[blobs_off..];
        let mut expert_starts = [0u32; GR4W_MAX_EXPERTS];
        let mut pos = 0usize;
        for (ei, start_slot) in expert_starts.iter_mut().enumerate().take(k_exp) {
            *start_slot = pos as u32;
            let first = if ei == 0 { 0 } else { n_router };
            for ly in &layers[first..n_layers] {
                let blen = v1_blob_len_checked(blobs, pos, ly, true)?;
                if ei == 0 && (ly.e0_offset as usize != pos || ly.e0_packed_bytes as usize != blen)
                {
                    return Err(Gr4wError::InvalidLayer("v1 layer offset/size mismatch"));
                }
                pos += blen;
            }
        }
        if pos != blobs.len() {
            return Err(Gr4wError::InvalidLayer(
                "trailing bytes after v1 expert blobs",
            ));
        }

        Ok(Self {
            raw,
            crc32,
            flags,
            slot,
            model_id,
            rung,
            num_experts: k_exp,
            num_layers: n_layers,
            num_router_layers: n_router,
            blobs_off,
            expert_starts,
            layers,
        })
    }

    pub const fn crc32(&self) -> u32 {
        self.crc32
    }
    pub const fn flags(&self) -> u16 {
        self.flags
    }
    pub const fn slot(&self) -> Gr4wV1Slot {
        self.slot
    }
    pub const fn model_id(&self) -> &'a str {
        self.model_id
    }
    pub const fn rung(&self) -> &'a str {
        self.rung
    }
    pub const fn num_experts(&self) -> usize {
        self.num_experts
    }
    pub const fn num_router_layers(&self) -> usize {
        self.num_router_layers
    }
    pub fn layers(&self) -> &[Gr4wV1Layer<'a>] {
        &self.layers[..self.num_layers]
    }
    pub const fn raw_len(&self) -> usize {
        self.raw.len()
    }

    fn locate_blob(
        &self,
        expert: usize,
        layer_idx: usize,
    ) -> Result<(&Gr4wV1Layer<'a>, &'a [u8]), Gr4wError> {
        if expert >= self.num_experts {
            return Err(Gr4wError::IndexOutOfBounds("expert"));
        }
        if layer_idx >= self.num_layers {
            return Err(Gr4wError::IndexOutOfBounds("layer"));
        }
        let ly = &self.layers[layer_idx];
        let blobs = &self.raw[self.blobs_off..];
        if expert == 0 || layer_idx < self.num_router_layers {
            let s = ly.e0_offset as usize;
            let e = s + ly.e0_packed_bytes as usize;
            return Ok((ly, &blobs[s..e]));
        }
        let mut pos = self.expert_starts[expert] as usize;
        for prev in &self.layers[self.num_router_layers..layer_idx] {
            pos += v1_blob_len_checked(blobs, pos, prev, false)?;
        }
        let blen = v1_blob_len_checked(blobs, pos, ly, false)?;
        Ok((ly, &blobs[pos..pos + blen]))
    }

    /// Executes one validated `GR4W v1` layer `[M, K] x [OC, K]^T -> [M, OC]`
    /// using the exact portable scalar `vqrdmulh_s32` + `vqrshl_s32` reference.
    pub fn exec_layer_s8_scalar(
        &self,
        expert: usize,
        layer_idx: usize,
        x_s8: &[i8],
        m: usize,
        out_s8: &mut [i8],
    ) -> Result<(), Gr4wError> {
        let (ly, blob) = self.locate_blob(expert, layer_idx)?;
        exec_v1_blob_scalar(ly, blob, x_s8, m, out_s8)
    }

    /// Executes one validated `GR4W v1` layer `[M, K] x [OC, K]^T -> [M, OC]`,
    /// dispatching through `afnn::kernels` (`k1a_pw_q7x8` / `k4c_w4a8_unpack`)
    /// on ARMv7 NEON when shape-aligned and using the bit-exact scalar fallback
    /// otherwise.
    pub fn exec_layer_s8(
        &self,
        expert: usize,
        layer_idx: usize,
        x_s8: &[i8],
        m: usize,
        out_s8: &mut [i8],
    ) -> Result<(), Gr4wError> {
        let (ly, blob) = self.locate_blob(expert, layer_idx)?;
        #[cfg(all(target_arch = "arm", feature = "neon"))]
        {
            if try_exec_v1_blob_neon(ly, blob, x_s8, m, out_s8)? {
                return Ok(());
            }
        }
        exec_v1_blob_scalar(ly, blob, x_s8, m, out_s8)
    }
}

fn check_io(x_len: usize, out_len: usize, m: usize, k: usize, oc: usize) -> Result<(), Gr4wError> {
    let xn = m
        .checked_mul(k)
        .ok_or(Gr4wError::InvalidLayer("x size overflow"))?;
    let on = m
        .checked_mul(oc)
        .ok_or(Gr4wError::InvalidLayer("out size overflow"))?;
    if x_len < xn {
        return Err(Gr4wError::BufferTooSmall {
            name: "x_s8",
            needed: xn,
            actual: x_len,
        });
    }
    if out_len < on {
        return Err(Gr4wError::BufferTooSmall {
            name: "out_s8",
            needed: on,
            actual: out_len,
        });
    }
    Ok(())
}

fn exec_v1_blob_scalar(
    ly: &Gr4wV1Layer<'_>,
    blob: &[u8],
    x_s8: &[i8],
    m: usize,
    out_s8: &mut [i8],
) -> Result<(), Gr4wError> {
    let oc = usize::from(ly.oc);
    let k = ly.k as usize;
    check_io(x_s8.len(), out_s8.len(), m, k, oc)?;
    let b_off = 0usize;
    let m_off = oc * 4;
    let s_off = oc * 8;
    let pay = &blob[oc * 9..];
    let width = ly.prec.width();
    if ly.use_bcsr_1x4 {
        let rp_len = rd_u32_fast(pay, 0) as usize;
        let nnz = rd_u32_fast(pay, 4) as usize;
        let rp_off = 8usize;
        let ci_off = rp_off + rp_len * 4;
        let vals = &pay[ci_off + nnz * 2..];
        let nb = oc.div_ceil(4);
        for blk in 0..nb {
            let p0 = rd_u32_fast(pay, rp_off + blk * 4) as usize;
            let p1 = rd_u32_fast(pay, rp_off + (blk + 1) * 4) as usize;
            let lanes = (oc - blk * 4).min(4);
            for r in 0..m {
                let xr = &x_s8[r * k..(r + 1) * k];
                let mut acc = [0_i32; 4];
                for idx in p0..p1 {
                    let c = usize::from(rd_u16_fast(pay, ci_off + idx * 2));
                    let xv = i32::from(xr[c]);
                    let vb = idx * 4;
                    for (l, ac) in acc.iter_mut().enumerate().take(lanes) {
                        *ac = ac.wrapping_add(xv * i32::from(read_v1_val(width, vals, vb + l)));
                    }
                }
                for (l, &ac) in acc.iter().enumerate().take(lanes) {
                    let ch = blk * 4 + l;
                    out_s8[r * oc + ch] = requant_sym_s8(
                        ac,
                        rd_i32_fast(blob, b_off + ch * 4),
                        rd_i32_fast(blob, m_off + ch * 4),
                        blob[s_off + ch] as i8,
                    );
                }
            }
        }
    } else {
        for ch in 0..oc {
            let bias = rd_i32_fast(blob, b_off + ch * 4);
            let mult = rd_i32_fast(blob, m_off + ch * 4);
            let sh = blob[s_off + ch] as i8;
            let wb = ch * k;
            for r in 0..m {
                let xr = &x_s8[r * k..(r + 1) * k];
                let mut acc = 0_i32;
                for (j, &xv) in xr.iter().enumerate() {
                    acc = acc
                        .wrapping_add(i32::from(xv) * i32::from(read_v1_val(width, pay, wb + j)));
                }
                out_s8[r * oc + ch] = requant_sym_s8(acc, bias, mult, sh);
            }
        }
    }
    Ok(())
}

#[cfg(all(target_arch = "arm", feature = "neon"))]
fn try_exec_v1_blob_neon(
    ly: &Gr4wV1Layer<'_>,
    blob: &[u8],
    x_s8: &[i8],
    m: usize,
    out_s8: &mut [i8],
) -> Result<bool, Gr4wError> {
    const MAX_K: usize = 1024;
    const M_TILE: usize = 16;
    let oc = usize::from(ly.oc);
    let k = ly.k as usize;
    check_io(x_s8.len(), out_s8.len(), m, k, oc)?;
    let m_off = oc * 4;
    let s_off = oc * 8;
    let pay = &blob[oc * 9..];
    let width = ly.prec.width();

    // Dense W4 -> afnn `K4c` NEON kernel (2-row interleaved nibbles).
    if !ly.use_bcsr_1x4
        && width == V1Width::W4
        && m >= 4
        && oc.is_multiple_of(2)
        && k >= 8
        && k.is_multiple_of(8)
        && k <= MAX_K
    {
        let mut w_pack = [0_u8; MAX_K];
        let mut out_tile = [0_i8; M_TILE * 2];
        for p in 0..(oc / 2) {
            let c0 = p * 2;
            let c1 = c0 + 1;
            for (j, slot) in w_pack.iter_mut().enumerate().take(k) {
                let w0 = read_v1_val(width, pay, c0 * k + j) as u8 & 0x0F;
                let w1 = read_v1_val(width, pay, c1 * k + j) as u8 & 0x0F;
                *slot = w0 | (w1 << 4);
            }
            let bias = [rd_i32_fast(blob, c0 * 4), rd_i32_fast(blob, c1 * 4)];
            let mult = [
                rd_i32_fast(blob, m_off + c0 * 4),
                rd_i32_fast(blob, m_off + c1 * 4),
            ];
            let shift = [
                i32::from(blob[s_off + c0] as i8),
                i32::from(blob[s_off + c1] as i8),
            ];
            let rq = Requant32 {
                bias: &bias,
                mult: &mult,
                shift: &shift,
                zp_out: 0,
            };
            let mut r0 = 0usize;
            while r0 < m {
                let mt = (m - r0).min(M_TILE);
                k4c_w4a8_unpack(
                    &x_s8[r0 * k..(r0 + mt) * k],
                    &w_pack[..k],
                    &mut out_tile[..mt * 2],
                    GemmShape { m: mt, n: 2, k },
                    rq,
                )?;
                for dr in 0..mt {
                    out_s8[(r0 + dr) * oc + c0] = out_tile[dr * 2].max(-127);
                    out_s8[(r0 + dr) * oc + c1] = out_tile[dr * 2 + 1].max(-127);
                }
                r0 += mt;
            }
        }
        return Ok(true);
    }

    // Any 4-row-aligned, 16-col-aligned layer -> afnn `K1a` NEON kernel.
    if m >= 2 && oc.is_multiple_of(4) && k >= 16 && k.is_multiple_of(16) && k <= MAX_K {
        let mut w_pack = [0_i8; MAX_K * 4];
        let mut out_tile = [0_i8; M_TILE * 4];
        let (rp_off, ci_off, vals) = if ly.use_bcsr_1x4 {
            let rp_len = rd_u32_fast(pay, 0) as usize;
            let nnz = rd_u32_fast(pay, 4) as usize;
            let ro = 8usize;
            let co = ro + rp_len * 4;
            (ro, co, &pay[co + nnz * 2..])
        } else {
            (0, 0, pay)
        };
        for p in 0..(oc / 4) {
            let wp = &mut w_pack[..k * 4];
            if ly.use_bcsr_1x4 {
                wp.fill(0);
                let p0 = rd_u32_fast(pay, rp_off + p * 4) as usize;
                let p1 = rd_u32_fast(pay, rp_off + (p + 1) * 4) as usize;
                for idx in p0..p1 {
                    let c = usize::from(rd_u16_fast(pay, ci_off + idx * 2));
                    let kb = c >> 4;
                    let ki = c & 15;
                    for l in 0..4 {
                        wp[kb * 64 + l * 16 + ki] = read_v1_val(width, vals, idx * 4 + l);
                    }
                }
            } else {
                for l in 0..4 {
                    let wb = (p * 4 + l) * k;
                    for c in 0..k {
                        wp[(c >> 4) * 64 + l * 16 + (c & 15)] = read_v1_val(width, vals, wb + c);
                    }
                }
            }
            let mut bias = [0_i32; 4];
            let mut mult = [0_i32; 4];
            let mut shift = [0_i32; 4];
            for l in 0..4 {
                let ch = p * 4 + l;
                bias[l] = rd_i32_fast(blob, ch * 4);
                mult[l] = rd_i32_fast(blob, m_off + ch * 4);
                shift[l] = i32::from(blob[s_off + ch] as i8);
            }
            let rq = Requant32 {
                bias: &bias,
                mult: &mult,
                shift: &shift,
                zp_out: 0,
            };
            let mut r0 = 0usize;
            while r0 < m {
                let mt = (m - r0).min(M_TILE);
                k1a_pw_q7x8(
                    &x_s8[r0 * k..(r0 + mt) * k],
                    wp,
                    &mut out_tile[..mt * 4],
                    K1Shape {
                        m: mt,
                        n: 4,
                        k,
                        a_stride: k,
                    },
                    rq,
                )?;
                for dr in 0..mt {
                    for l in 0..4 {
                        out_s8[(r0 + dr) * oc + p * 4 + l] = out_tile[dr * 4 + l].max(-127);
                    }
                }
                r0 += mt;
            }
        }
        return Ok(true);
    }
    Ok(false)
}
