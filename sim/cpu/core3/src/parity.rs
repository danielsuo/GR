use crate::q7x8::{
    active_backend, pack_pw_weights, requantize, requantize_scalar, run_dsconv_block,
    run_dsconv_block_scalar, ConvError, DsConvBlock, DsConvOutput, Q7Weights, RequantParams,
};
use crate::range::frame_range_response;
use http::header::{ACCEPT_RANGES, CONTENT_LENGTH, CONTENT_RANGE, CONTENT_TYPE};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorDigest {
    pub name: String,
    pub sha256: String,
    pub matched_local_scalar: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RangeCaseDigest {
    pub header: Option<String>,
    pub total_len: usize,
    pub status: u16,
    pub content_range: Option<String>,
    pub content_length: String,
    pub offset: usize,
    pub body_sha256: String,
}

/// Architecture-independent payload whose JSON & SHA-256 must be bit-identical between native
/// `x86_64` scalar reference and `qemu-arm -cpu cortex-a7` ARMv7-A NEON execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParityPayload {
    pub conv_vectors: Vec<VectorDigest>,
    pub range_cases: Vec<RangeCaseDigest>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParityReport {
    pub arch: String,
    pub backend: String,
    pub payload_sha256: String,
    pub payload: ParityPayload,
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn hash_dsconv(out: &DsConvOutput) -> String {
    let mut h = Sha256::new();
    for &v in &out.dw_acc_i32 {
        h.update(v.to_le_bytes());
    }
    for &v in &out.dw_act_i8 {
        h.update([v as u8]);
    }
    for &v in &out.pw_acc_i32 {
        h.update(v.to_le_bytes());
    }
    for &v in &out.pw_act_i8 {
        h.update([v as u8]);
    }
    hex::encode(h.finalize())
}

fn eval_case(
    name: &str,
    dims: (usize, usize, usize, usize),
    act_fn: impl Fn(usize) -> i8,
    w_fn: impl Fn(usize) -> i8,
    bias_fn: impl Fn(usize) -> i32,
    req: (RequantParams, RequantParams),
) -> Result<VectorDigest, ConvError> {
    let (h, w, ci, co) = dims;
    let input: Vec<i8> = (0..h * w * ci).map(act_fn).collect();
    let dw_raw: Vec<i8> = (0..(ci / 8) * 72).map(&w_fn).collect();
    let pw_raw: Vec<i8> = (0..co * ci).map(|i| w_fn(i + 10_000)).collect();
    let dw_weights = Q7Weights::try_from_slice(&dw_raw)?;
    let pw_weights = Q7Weights::try_from_slice(&pw_raw)?;
    let pw_packed = pack_pw_weights(&pw_weights, co, ci)?;
    let dw_bias: Vec<i32> = (0..ci).map(&bias_fn).collect();
    let pw_bias: Vec<i32> = (0..co).map(|i| bias_fn(i + 500)).collect();

    let block = DsConvBlock {
        height: h,
        width: w,
        c_in: ci,
        c_out: co,
        dw_weights: &dw_weights,
        dw_bias: &dw_bias,
        dw_requant: req.0,
        pw_weights_packed: &pw_packed,
        pw_bias: &pw_bias,
        pw_requant: req.1,
    };
    let ref_out = run_dsconv_block_scalar(&block, &input)?;
    let got_out = run_dsconv_block(&block, &input)?;
    Ok(VectorDigest {
        name: name.to_owned(),
        sha256: hash_dsconv(&got_out),
        matched_local_scalar: got_out == ref_out,
    })
}

/// Runs the full adversarial `q7x8` NEON + HTTP `Range`/`206` parity suite.
pub fn run_parity_suite() -> Result<ParityReport, ConvError> {
    let rq_sym = RequantParams::new(1_610_612_736, 9, 0, -128, 127)?;
    let rq_relu = RequantParams::new(1_342_177_280, 11, -3, 0, 127)?;
    let rq_sat = RequantParams::new(i32::MAX, 0, 0, -128, 127)?;
    let rq_neg_zp = RequantParams::new(1 << 30, 8, -128, -128, 127)?;

    let mut conv_vectors = vec![
        eval_case(
            "extremal_neg128_x_neg63",
            (4, 4, 64, 16),
            |_| -128,
            |_| -63,
            |i| (i as i32) * 17 - 100,
            (rq_sym, rq_sym),
        )?,
        eval_case(
            "extremal_neg128_x_pos63",
            (4, 4, 64, 16),
            |_| -128,
            |_| 63,
            |i| -((i as i32) * 13),
            (rq_sym, rq_relu),
        )?,
        eval_case(
            "extremal_pos127_x_pos63",
            (4, 4, 64, 16),
            |_| 127,
            |_| 63,
            |_| 0,
            (rq_sat, rq_sat),
        )?,
        eval_case(
            "extremal_pos127_x_neg63",
            (4, 4, 64, 16),
            |_| 127,
            |_| -63,
            |_| 32_767,
            (rq_neg_zp, rq_sym),
        )?,
        eval_case(
            "all_zero",
            (3, 5, 32, 8),
            |_| 0,
            |_| 0,
            |_| 0,
            (rq_sym, rq_relu),
        )?,
        eval_case(
            "alternating_sign_lane",
            (5, 5, 64, 12),
            |i| if i % 2 == 0 { -128 } else { 127 },
            |i| if i % 2 == 0 { -63 } else { 63 },
            |i| if i % 2 == 0 { 1234 } else { -1234 },
            (rq_sym, rq_sym),
        )?,
        eval_case(
            "alternating_sign_chunk8_inverted",
            (4, 6, 128, 8),
            |i| if (i / 8) % 2 == 0 { -128 } else { 127 },
            |i| if (i / 8) % 2 == 0 { 63 } else { -63 },
            |i| (i as i32) - 256,
            (rq_sym, rq_relu),
        )?,
    ];

    // PersonHead-Nano-shaped deterministic pseudo-random block (8x8, C_in=64, C_out=32).
    let (h, w, ci, co) = (8, 8, 64, 32);
    let mut seed = 0x5048_4e41_4e4f_0001_u64;
    let rand_act: Vec<i8> = (0..h * w * ci)
        .map(|_| splitmix64(&mut seed) as i8)
        .collect();
    let rand_dw: Vec<i8> = (0..(ci / 8) * 72)
        .map(|_| ((splitmix64(&mut seed) % 127) as i16 - 63) as i8)
        .collect();
    let rand_pw: Vec<i8> = (0..co * ci)
        .map(|_| ((splitmix64(&mut seed) % 127) as i16 - 63) as i8)
        .collect();
    let rand_b_dw: Vec<i32> = (0..ci)
        .map(|_| (splitmix64(&mut seed) as i16) as i32)
        .collect();
    let rand_b_pw: Vec<i32> = (0..co)
        .map(|_| (splitmix64(&mut seed) as i16) as i32)
        .collect();
    let dw_w = Q7Weights::try_from_slice(&rand_dw)?;
    let pw_w = pack_pw_weights(&Q7Weights::try_from_slice(&rand_pw)?, co, ci)?;
    let ph_block = DsConvBlock {
        height: h,
        width: w,
        c_in: ci,
        c_out: co,
        dw_weights: &dw_w,
        dw_bias: &rand_b_dw,
        dw_requant: rq_sym,
        pw_weights_packed: &pw_w,
        pw_bias: &rand_b_pw,
        pw_requant: rq_relu,
    };
    let ph_ref = run_dsconv_block_scalar(&ph_block, &rand_act)?;
    let ph_got = run_dsconv_block(&ph_block, &rand_act)?;
    conv_vectors.push(VectorDigest {
        name: "personhead_nano_prng_8x8_64x32".to_owned(),
        sha256: hash_dsconv(&ph_got),
        matched_local_scalar: ph_got == ph_ref,
    });

    // Direct requantize extremal sweep (including i32::MIN * i32::MIN saturation & rounding ties).
    let rq_in = [
        i32::MIN,
        i32::MIN + 1,
        -(1 << 30),
        -32_768,
        -129,
        -128,
        -1,
        0,
        1,
        127,
        128,
        32_767,
        1 << 30,
        i32::MAX - 1,
        i32::MAX,
        -(1 << 14),
        1 << 14,
        -64,
        64,
    ];
    let mut rq_hasher = Sha256::new();
    let mut rq_ok = true;
    for mult in [i32::MIN, -1, 0, 1, 1 << 30, 1_500_000_001, i32::MAX] {
        for shift in [0, 1, 7, 15, 31] {
            for (zp, amin, amax) in [(-128, -128, 127), (0, -128, 127), (127, 0, 127)] {
                let p = RequantParams::new(mult, shift, zp, amin, amax)?;
                let mut r_out = [0_i8; 19];
                let mut g_out = [0_i8; 19];
                requantize_scalar(&rq_in, p, &mut r_out)?;
                requantize(&rq_in, p, &mut g_out)?;
                rq_ok &= g_out == r_out;
                for v in g_out {
                    rq_hasher.update([v as u8]);
                }
            }
        }
    }
    conv_vectors.push(VectorDigest {
        name: "requantize_extremal_matrix".to_owned(),
        sha256: hex::encode(rq_hasher.finalize()),
        matched_local_scalar: rq_ok,
    });

    // HTTP Range/206/416 smoke check over a deterministic 65,539-byte synthetic DNG buffer.
    let mut dng_seed = 0x444e_475f_3230_3600_u64;
    let fake_dng: Vec<u8> = (0..65_539)
        .map(|_| (splitmix64(&mut dng_seed) & 0xff) as u8)
        .collect();
    let headers: [Option<&str>; 11] = [
        None,
        Some("bytes=0-0"),
        Some("bytes=0-16383"),
        Some("bytes=16384-65535"),
        Some("bytes=65536-999999"),
        Some("bytes=65000-"),
        Some("bytes=-512"),
        Some("bytes=0-15, 64-127"),
        Some("bytes=65539-"),
        Some("bytes=100-50"),
        Some("bytes=-0"),
    ];
    let mut range_cases = Vec::with_capacity(headers.len() + 1);
    for (buf, hdr) in headers
        .into_iter()
        .map(|h| (fake_dng.as_slice(), h))
        .chain(std::iter::once((&[][..], Some("bytes=0-0"))))
    {
        let resp = frame_range_response(buf, hdr, "image/x-adobe-dng");
        let mut bh = Sha256::new();
        bh.update(resp.body().bytes);
        if let Some(ar) = resp.headers().get(ACCEPT_RANGES) {
            bh.update(ar.as_bytes());
        }
        if let Some(ct) = resp.headers().get(CONTENT_TYPE) {
            bh.update(ct.as_bytes());
        }
        range_cases.push(RangeCaseDigest {
            header: hdr.map(str::to_owned),
            total_len: buf.len(),
            status: resp.status().as_u16(),
            content_range: resp
                .headers()
                .get(CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned),
            content_length: resp
                .headers()
                .get(CONTENT_LENGTH)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_owned(),
            offset: resp.body().offset,
            body_sha256: hex::encode(bh.finalize()),
        });
    }

    let payload = ParityPayload {
        conv_vectors,
        range_cases,
    };
    let canonical = serde_json::to_vec(&payload).expect("ParityPayload serializes cleanly");
    let payload_sha256 = hex::encode(Sha256::digest(&canonical));

    Ok(ParityReport {
        arch: std::env::consts::ARCH.to_owned(),
        backend: active_backend().to_owned(),
        payload_sha256,
        payload,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_parity_suite_matches_local_scalar() {
        let report = run_parity_suite().unwrap();
        for v in &report.payload.conv_vectors {
            assert!(v.matched_local_scalar, "vector {} diverged", v.name);
        }
        assert_eq!(report.payload.range_cases.len(), 12);
        #[cfg(all(target_arch = "arm", feature = "neon"))]
        assert_eq!(report.backend, "armv7-neon");
    }
}
