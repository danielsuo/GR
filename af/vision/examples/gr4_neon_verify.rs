//! Deterministic `x86_64` vs `qemu-arm -cpu cortex-a7` bit-exact parity,
//! raw-asm AAPCS-VFP clobber audit, adversarial overflow, malformed-`GR4N`,
//! end-to-end Wave-3 graph (`SceneNet`, `SplitPupilNet`, `DefocusNet`,
//! `K`-expert delta-MoE), and single-kernel `trace` harness for `gr4_neon`.
//!
//! Usage:
//!   gr4_neon_verify parity [--aapcs] [--dump <path>]
//!   gr4_neon_verify trace <case_id>

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::hint::black_box;
use std::process;

use gr_af_vision::gr4_neon::container::{
    compute_gr4n_crc32, ParamBlob, GR4N_HEADER_BYTES, GR4N_LAYER_BYTES, GR4N_TENSOR_BYTES,
};
use gr_af_vision::gr4_neon::kernels::{
    self, DwPadShape, GemmShape, GyroWarpCfg, K1Shape, K7aShape, K7cWeights, LutGemmShape,
    MoeRouterCfg, Tl2DenseWeights, U3bWeights, U3cWeights, WinoScratch, WinoShape,
};
use gr_af_vision::gr4_neon::ops::{
    self, decode_reg_uncertainty_q16, linear_head_i32, requant_s32_to_s8, PoolSpec, UpsampleSpec,
};
use gr_af_vision::gr4_neon::{
    aapcs_stats, backend, reset_aapcs_stats, set_aapcs_guard, Activation, AlignedVec,
    DeltaCacheState, DeltaFrameReq, DeltaRunCtx, Gr4NeonError, Gr4nBuilder, Gr4nBuilderConfig,
    Gr4nModel, KeyframeReason, LayerDesc, ModelSlot, OpKind, PoolKind, PrecisionTag, Requant16,
    Requant32, TensorDtype, UpsampleKind, GR4N_MAGIC, GR4N_MAX_RAM_BYTES,
    LAYER_FLAG_DELTA_TILE_LOCAL, NEON_LEAF_KERNEL_COUNT, TENSOR_FLAG_INPUT, TENSOR_FLAG_OUTPUT,
};

// ---- Minimal deterministic SplitMix64 PRNG ----

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn i8_range(&mut self, n: usize, lo: i8, hi: i8) -> Vec<i8> {
        let span = (i32::from(hi) - i32::from(lo) + 1) as u64;
        (0..n)
            .map(|_| (i32::from(lo) + (self.next_u64() % span) as i32) as i8)
            .collect()
    }

    fn u8_vec(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next_u64() as u8).collect()
    }

    fn u16_vec(&mut self, n: usize) -> Vec<u16> {
        (0..n).map(|_| self.next_u64() as u16).collect()
    }

    fn rq32(&mut self, n: usize, sh_lo: i32, sh_hi: i32, zp_out: i8) -> Rq32Owned {
        let span = (sh_hi - sh_lo + 1) as u64;
        Rq32Owned {
            bias: (0..n).map(|_| (self.next_u64() as i32) >> 12).collect(),
            mult: (0..n)
                .map(|_| 0x2000_0000 + ((self.next_u64() as u32) % 0x5fff_ffff) as i32)
                .collect(),
            shift: (0..n)
                .map(|_| sh_lo + (self.next_u64() % span) as i32)
                .collect(),
            zp_out,
        }
    }

    fn rq16(&mut self, c: usize, sh_lo: i16, sh_hi: i16, zp_out: i8) -> Rq16Owned {
        let span = (i32::from(sh_hi) - i32::from(sh_lo) + 1) as u64;
        Rq16Owned {
            bias: (0..c).map(|_| (self.next_u64() as i16) >> 2).collect(),
            mult: (0..c)
                .map(|_| 0x2000 + ((self.next_u64() as u16) % 0x5fff) as i16)
                .collect(),
            shift: (0..c)
                .map(|_| (i32::from(sh_lo) + (self.next_u64() % span) as i32) as i16)
                .collect(),
            zp_out,
        }
    }
}

struct Rq32Owned {
    bias: Vec<i32>,
    mult: Vec<i32>,
    shift: Vec<i32>,
    zp_out: i8,
}

impl Rq32Owned {
    fn view(&self) -> Requant32<'_> {
        Requant32 {
            bias: &self.bias,
            mult: &self.mult,
            shift: &self.shift,
            zp_out: self.zp_out,
        }
    }
}

struct Rq16Owned {
    bias: Vec<i16>,
    mult: Vec<i16>,
    shift: Vec<i16>,
    zp_out: i8,
}

impl Rq16Owned {
    fn view(&self) -> Requant16<'_> {
        Requant16 {
            bias: &self.bias,
            mult: &self.mult,
            shift: &self.shift,
            zp_out: self.zp_out,
        }
    }
}

// ---- Minimal FIPS 180-4 SHA-256 (keeps af/vision/Cargo.toml & Cargo.lock untouched) ----

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            h: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0_u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, v) in self.h.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *dst = dst.wrapping_add(v);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        while !data.is_empty() {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
    }

    fn finish_hex(mut self) -> String {
        let bits = self.total_len * 8;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..].fill(0);
            let blk = self.buf;
            self.compress(&blk);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
        let blk = self.buf;
        self.compress(&blk);
        let mut s = String::with_capacity(64);
        for word in self.h {
            use std::fmt::Write;
            let _ = write!(s, "{word:08x}");
        }
        s
    }
}

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finish_hex()
}

struct Recorder {
    total: Sha256,
    dump: Option<Vec<u8>>,
    cases: usize,
    total_bytes: usize,
}

impl Recorder {
    fn new(want_dump: bool) -> Self {
        Self {
            total: Sha256::new(),
            dump: if want_dump { Some(Vec::new()) } else { None },
            cases: 0,
            total_bytes: 0,
        }
    }

    fn record_u8(&mut self, name: &str, data: &[u8]) {
        let tag = format!("{name}:{}\n", data.len());
        self.total.update(tag.as_bytes());
        self.total.update(data);
        if let Some(d) = &mut self.dump {
            d.extend_from_slice(tag.as_bytes());
            d.extend_from_slice(data);
        }
        self.cases += 1;
        self.total_bytes += data.len();
        println!("CASE {name} len={} sha256={}", data.len(), sha256_hex(data));
    }

    fn record_i8(&mut self, name: &str, data: &[i8]) {
        let b: Vec<u8> = data.iter().map(|&v| v as u8).collect();
        self.record_u8(name, &b);
    }

    fn record_i32(&mut self, name: &str, data: &[i32]) {
        let mut b = Vec::with_capacity(data.len() * 4);
        for &v in data {
            b.extend_from_slice(&v.to_le_bytes());
        }
        self.record_u8(name, &b);
    }
}

type Tl2SparseGen = (Vec<u8>, Vec<u8>, Vec<u16>, Vec<u16>, Vec<u32>);

fn gen_tl2_sparse_blocks(
    rng: &mut Rng,
    panels: usize,
    counts: &[usize],
    g: usize,
    mode: u8, // 0=rand, 1=all +1, 2=all -1
) -> Tl2SparseGen {
    let mut row_ptr = vec![0_u32];
    let mut w_idx = Vec::new();
    let mut w_sgn = Vec::new();
    let mut blk_off = Vec::new();
    let mut sgn_cnt = vec![0_u16; panels * 16];
    let max_b = g / 4;
    for (p, &cnt) in counts.iter().enumerate() {
        let mut tri = vec![0_i8; 16 * cnt * 12];
        for v in &mut tri {
            *v = match mode {
                1 => 1,
                2 => -1,
                _ => (rng.next_u64() % 3) as i8 - 1,
            };
        }
        let mut wi = vec![0_u8; cnt * 32];
        let mut ws = vec![0_u8; cnt * 8];
        let mut sc = vec![0_u16; 16];
        kernels::pack_tl2_weights(&tri, &mut wi, &mut ws, &mut sc, 16, cnt * 4).expect("pack_tl2");
        w_idx.extend_from_slice(&wi);
        w_sgn.extend_from_slice(&ws);
        sgn_cnt[p * 16..(p + 1) * 16].copy_from_slice(&sc);
        for b in 0..cnt {
            let bi = if max_b == 0 {
                0
            } else if mode == 0 {
                (rng.next_u64() as usize) % max_b
            } else {
                b % max_b
            };
            blk_off.push((bi * 64) as u16);
        }
        row_ptr.push(row_ptr.last().copied().unwrap_or(0) + cnt as u32);
    }
    (w_idx, w_sgn, sgn_cnt, blk_off, row_ptr)
}

fn run_kernel_parity(rec: &mut Recorder) {
    let mut rng = Rng(0x6906_0003_2026_1225);

    // K1a: normal, odd M, adversarial -128 * -127, i32::MIN*i32::MIN vqrdmulh, pos/neg shifts, Conv1d stride < K, raw i32.
    for (tag, m, n, k, stride, adv) in [
        ("k1a_rand", 16, 32, 64, 64, 0),
        ("k1a_odd_m", 7, 12, 48, 48, 0),
        ("k1a_m1", 1, 4, 16, 16, 0),
        ("k1a_conv1d_s", 15, 16, 48, 16, 0),
        ("k1a_adv_m128_pos", 6, 8, 256, 256, 1),
        ("k1a_adv_m128_neg", 6, 8, 256, 256, 2),
        ("k1a_adv_shifts", 5, 8, 32, 32, 3),
    ] {
        let a_len = (m - 1) * stride + k;
        let a = if adv == 1 || adv == 2 {
            vec![-128_i8; a_len]
        } else {
            rng.i8_range(a_len, -128, 127)
        };
        let w = match adv {
            1 => vec![-127_i8; n * k],
            2 => vec![127_i8; n * k],
            _ => rng.i8_range(n * k, -127, 127),
        };
        let rq = if adv == 3 {
            Rq32Owned {
                bias: vec![i32::MIN, i32::MAX, 0, -1, 1, i32::MIN, i32::MAX, 42],
                mult: vec![
                    i32::MIN,
                    i32::MIN,
                    i32::MAX,
                    0x4000_0000,
                    -0x4000_0000,
                    1,
                    -1,
                    0x7fff_ffff,
                ],
                shift: vec![-31, -30, 15, 4, -1, 0, 15, -10],
                zp_out: -17,
            }
        } else {
            rng.rq32(n, -16, -8, if adv == 1 { 5 } else { -7 })
        };
        let mut out = vec![0_i8; m * n];
        let s = K1Shape {
            m,
            n,
            k,
            a_stride: stride,
        };
        kernels::k1a_pw_q7x8(&a, &w, &mut out, s, rq.view()).expect(tag);
        let mut ref_out = vec![0_i8; m * n];
        kernels::k1a_pw_q7x8_scalar(&a, &w, &mut ref_out, s, rq.view()).expect(tag);
        assert_eq!(out, ref_out, "{tag} local scalar mismatch");
        rec.record_i8(tag, &out);
    }
    // K1a raw i32 exact -128 * -127 check (proves no 2-tap s16 overflow: 2*16256 = 32512).
    {
        let a = vec![-128_i8; 5 * 64];
        let w = vec![-127_i8; 8 * 64];
        let mut out = vec![0_i32; 5 * 8];
        kernels::k1a_pw_q7x8_i32(
            &a,
            &w,
            &mut out,
            K1Shape {
                m: 5,
                n: 8,
                k: 64,
                a_stride: 64,
            },
        )
        .expect("k1a_i32");
        assert!(out.iter().all(|&v| v == 64 * 128 * 127));
        rec.record_i32("k1a_i32_adv", &out);
        // Reject w = -128
        let bad_w = vec![-128_i8; 8 * 64];
        assert!(matches!(
            kernels::k1a_pw_q7x8_i32(
                &a,
                &bad_w,
                &mut out,
                K1Shape {
                    m: 5,
                    n: 8,
                    k: 64,
                    a_stride: 64
                }
            ),
            Err(Gr4NeonError::WeightOutOfRange { value: -128, .. })
        ));
    }

    // K7a: rand, odd M, n_blk=0, adversarial -128*-127.
    for (tag, m, n, k, n_blk, adv) in [
        ("k7a_rand", 11, 16, 128, 4, false),
        ("k7a_zero_blk", 4, 8, 64, 0, false),
        ("k7a_adv_m128", 6, 8, 64, 4, true),
    ] {
        let a = if adv {
            vec![-128; m * k]
        } else {
            rng.i8_range(m * k, -128, 127)
        };
        let tb = (n / 4) * n_blk;
        let w = if adv {
            vec![-127; tb * 64]
        } else {
            rng.i8_range(tb * 64, -127, 127)
        };
        let bo: Vec<u16> = (0..tb)
            .map(|i| (((i * 16) % k) as u16).min((k - 16) as u16))
            .collect();
        let rq = rng.rq32(n, -15, -6, 3);
        let mut out = vec![0_i8; m * n];
        kernels::k7a_pw_s8_blk50(
            &a,
            &w,
            &bo,
            &mut out,
            K7aShape { m, n, k, n_blk },
            rq.view(),
        )
        .expect(tag);
        rec.record_i8(tag, &out);
    }

    // K4b & K4c: K=240, 248 (crosses 240 flush!), 512, odd K=13, odd M=7, adversarial -128 * -8.
    let lut16: [i8; 16] = [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7];
    for (tag, m, n, k, adv) in [
        ("k4_k240", 8, 6, 240, false),
        ("k4_k248_odd_m", 7, 10, 248, false),
        ("k4_k512_adv", 8, 4, 512, true),
        ("k4_k13_odd_k", 5, 4, 13, false),
    ] {
        let a = if adv {
            vec![-128; m * k]
        } else {
            rng.i8_range(m * k, -128, 127)
        };
        let wb = if adv {
            vec![0x00; (n / 2) * k]
        } else {
            rng.u8_vec((n / 2) * k)
        };
        let wc = if adv {
            vec![0x88; (n / 2) * k]
        } else {
            rng.u8_vec((n / 2) * k)
        };
        let rq = if adv {
            Rq32Owned {
                bias: vec![0; n],
                mult: vec![0x4000_0000; n],
                shift: vec![-12; n], // 512*1024=524288 -> *0.5=262144 -> >>12 = 64 (exact, unsaturated!)
                zp_out: 0,
            }
        } else {
            rng.rq32(n, -12, -4, -2)
        };
        let mut ob = vec![0_i8; m * n];
        let mut oc = vec![0_i8; m * n];
        kernels::k4b_w4a8_vtbl(&a, &wb, &lut16, &mut ob, GemmShape { m, n, k }, rq.view())
            .expect(tag);
        kernels::k4c_w4a8_unpack(&a, &wc, &mut oc, GemmShape { m, n, k }, rq.view()).expect(tag);
        if adv {
            assert!(ob.iter().all(|&v| v == 64), "k4b flush mismatch: {ob:?}");
            assert!(oc.iter().all(|&v| v == 64), "k4c flush mismatch: {oc:?}");
        }
        rec.record_i8(&format!("{tag}_b"), &ob);
        rec.record_i8(&format!("{tag}_c"), &oc);
    }

    // U3b: empty panel, 15, 16, 35 blocks (crosses 15-blk s16 flush), adversarial -128 * -8, odd M.
    for (tag, m, k, counts, adv) in [
        ("u3b_skew", 7, 512, vec![0, 1, 15, 16, 20], false),
        ("u3b_adv_flush35", 8, 640, vec![0, 15, 16, 35], true),
    ] {
        let n = counts.len() * 2;
        let a = if adv {
            vec![-128; m * k]
        } else {
            rng.i8_range(m * k, -128, 127)
        };
        let mut rp = vec![0_u32];
        let mut bo = Vec::new();
        for &c in &counts {
            for b in 0..c {
                bo.push(((b * 16) % (k - 15)) as u16);
            }
            rp.push(bo.len() as u32);
        }
        let nnz = bo.len();
        let w_nz = if adv {
            vec![0x00; nnz * 16]
        } else {
            rng.u8_vec(nnz * 16)
        };
        let rq = if adv {
            Rq32Owned {
                bias: vec![0; n],
                mult: vec![0x4000_0000; n],
                shift: vec![-12; n], // c*16*1024 >> 13 = 2*c (0, 30, 32, 70)
                zp_out: 0,
            }
        } else {
            rng.rq32(n, -12, -3, 4)
        };
        let mut out = vec![0_i8; m * n];
        kernels::u3b_pw_w4a8_bcsr(
            &a,
            U3bWeights {
                w_nz: &w_nz,
                blk_off: &bo,
                row_ptr: &rp,
            },
            &mut out,
            GemmShape { m, n, k },
            rq.view(),
        )
        .expect(tag);
        if adv {
            assert_eq!(&out[..8], &[0, 0, 30, 30, 32, 32, 70, 70]);
        }
        rec.record_i8(tag, &out);
    }

    // K5b + U0b: G=1, 240, 241, 256, 683 (K=2049 > 720!), all 3 shift regimes (42, 84, 128), adv +/-.
    for (tag, m, n, g, mode) in [
        ("u0b_g1_odd_m", 5, 16, 1, 0),
        ("u0b_g240_sh0", 8, 32, 240, 0),
        ("u0b_g241_adv_pos", 8, 16, 241, 1),
        ("u0b_g683_adv_pos", 4, 16, 683, 1),
        ("u0b_g683_adv_neg", 7, 32, 683, 2),
        ("u0b_g256_m128", 8, 16, 256, 3),
    ] {
        let a = match mode {
            1 => vec![42_i8; m * g * 3], // sh=0, lut[13]=+126; 683*126=86058 >> 32767!
            2 => vec![84_i8; m * g * 3], // sh=1, lut[13]=+126, w=-1 -> -127*683=-86741 << -32768!
            3 => vec![-128_i8; m * g * 3], // sh=2, lut[13]=-96
            _ => rng.i8_range(m * g * 3, -128, 127),
        };
        let mut lut = vec![0_i8; m * g * 16];
        let mut shifts = vec![0_u8; m];
        kernels::k5b_tl2_lut_build(&a, &mut lut, &mut shifts, m, g).expect(tag);
        rec.record_i8(&format!("{tag}_lut"), &lut[..lut.len().min(512)]);
        rec.record_u8(&format!("{tag}_sh"), &shifts);
        let tw = match mode {
            1 => vec![1_i8; n * g * 3],
            2 | 3 => vec![-1_i8; n * g * 3],
            _ => rng.i8_range(n * g * 3, -1, 1),
        };
        let mut wi = vec![0_u8; (n / 16) * g * 8];
        let mut ws = vec![0_u8; (n / 16) * g * 2];
        let mut sc = vec![0_u16; n];
        kernels::pack_tl2_weights(&tw, &mut wi, &mut ws, &mut sc, n, g).expect(tag);
        let rq = if mode == 1 || mode == 2 {
            Rq32Owned {
                bias: vec![0; n],
                mult: vec![0x4000_0000; n],
                shift: vec![-10; n], // unsaturated even at 172k!
                zp_out: 0,
            }
        } else {
            rng.rq32(n, -10, -2, -3)
        };
        let mut out = vec![0_i8; m * n];
        kernels::u0b_tern_tl2_gemm(
            &lut,
            &shifts,
            Tl2DenseWeights {
                w_idx: &wi,
                w_sgn: &ws,
                sgn_cnt: &sc,
            },
            &mut out,
            LutGemmShape { m, n, g },
            rq.view(),
        )
        .expect(tag);
        if tag == "u0b_g683_adv_pos" {
            // 683*126 = 86058; *0.5 = 43029; (43029+512)>>10 = 42
            assert!(out.iter().all(|&v| v == 42), "u0b G=683 overflow: {out:?}");
        }
        rec.record_i8(tag, &out);
    }

    // K7c: n_blk=0, 16, 60 (fast path), 61, 128 (chunked G_act=512 > 240, K=1536 > 720!).
    for (tag, m, n, g, n_blk, mode) in [
        ("k7c_b0", 4, 16, 16, 0, 0),
        ("k7c_b16_odd_m", 7, 32, 128, 16, 0),
        ("k7c_b60_adv", 4, 16, 256, 60, 1),
        ("k7c_b61_adv_pos", 4, 16, 256, 61, 1),
        ("k7c_b128_adv_neg", 5, 32, 512, 128, 2),
    ] {
        let a = match mode {
            1 | 2 => vec![42_i8; m * g * 3],
            _ => rng.i8_range(m * g * 3, -128, 127),
        };
        let mut lut = vec![0_i8; m * g * 16];
        let mut shifts = vec![0_u8; m];
        kernels::k5b_tl2_lut_build(&a, &mut lut, &mut shifts, m, g).expect(tag);
        let counts = vec![n_blk; n / 16];
        let (wi, ws, sc, bo, _) = gen_tl2_sparse_blocks(&mut rng, n / 16, &counts, g, mode);
        let rq = if mode != 0 {
            Rq32Owned {
                bias: vec![0; n],
                mult: vec![0x4000_0000; n],
                shift: vec![-9; n], // 512*126=64512 -> -63 (unsaturated!)
                zp_out: 0,
            }
        } else {
            rng.rq32(n, -9, -2, 1)
        };
        let mut out = vec![0_i8; m * n];
        kernels::k7c_tern_tl2_blk50_gemm(
            &lut,
            &shifts,
            K7cWeights {
                w_idx: &wi,
                w_sgn: &ws,
                sgn_cnt: &sc,
                blk_off: &bo,
                n_blk,
            },
            &mut out,
            LutGemmShape { m, n, g },
            rq.view(),
        )
        .expect(tag);
        if tag == "k7c_b128_adv_neg" {
            assert!(out.iter().all(|&v| v == -63), "k7c chunk overflow: {out:?}");
        }
        rec.record_i8(tag, &out);
    }

    // U3c: empty panel, 1, 60, 61, 130 skewed (K=1560 > 720, hoisted ldrhne!).
    for (tag, m, g, counts, mode) in [
        ("u3c_skew_rand", 7, 256, vec![0, 1, 16, 61], 0),
        ("u3c_adv_pos_130", 8, 520, vec![0, 60, 61, 130], 1),
        ("u3c_adv_neg_130", 4, 520, vec![1, 61, 130], 2),
    ] {
        let n = counts.len() * 16;
        let a = if mode == 0 {
            rng.i8_range(m * g * 3, -128, 127)
        } else {
            vec![42_i8; m * g * 3]
        };
        let mut lut = vec![0_i8; m * g * 16];
        let mut shifts = vec![0_u8; m];
        kernels::k5b_tl2_lut_build(&a, &mut lut, &mut shifts, m, g).expect(tag);
        let (wi, ws, sc, bo, rp) = gen_tl2_sparse_blocks(&mut rng, counts.len(), &counts, g, mode);
        let rq = if mode != 0 {
            Rq32Owned {
                bias: vec![0; n],
                mult: vec![0x4000_0000; n],
                shift: vec![-9; n],
                zp_out: 0,
            }
        } else {
            rng.rq32(n, -9, -2, -5)
        };
        let mut out = vec![0_i8; m * n];
        kernels::u3c_tern_tl2_bcsr_gemm(
            &lut,
            &shifts,
            U3cWeights {
                w_idx: &wi,
                w_sgn: &ws,
                sgn_cnt: &sc,
                blk_off: &bo,
                row_ptr: &rp,
            },
            &mut out,
            LutGemmShape { m, n, g },
            rq.view(),
        )
        .expect(tag);
        if tag == "u3c_adv_pos_130" {
            // 130*4*126 = 65520 -> *0.5=32760 -> (32760+256)>>9 = 64
            assert!(
                out[48..64].iter().all(|&v| v == 64),
                "u3c flush: {:?}",
                &out[48..64]
            );
            assert!(out[0..16].iter().all(|&v| v == 0));
        }
        rec.record_i8(tag, &out);
    }

    // U1d + U1e: G=1 (odd), 240, 241, 512 (K=2048), -128 symmetry (lut=-128, ~(-128)=127).
    for (tag, m, n, g, mode) in [
        ("u1e_g1_odd", 5, 16, 1, 0),
        ("u1e_g241_rand", 7, 32, 241, 0),
        ("u1e_g512_m128_pos", 4, 16, 512, 1),
        ("u1e_g512_m128_neg", 4, 16, 512, 2),
    ] {
        let a = if mode == 0 {
            rng.i8_range(m * g * 4, -128, 127)
        } else {
            vec![-128_i8; m * g * 4]
        };
        let mut lut = vec![0_i8; m * g * 8];
        let mut shifts = vec![0_u8; m];
        kernels::u1d_w1a8_lut4_build(&a, &mut lut, &mut shifts, m, g).expect(tag);
        rec.record_i8(&format!("{tag}_lut"), &lut[..lut.len().min(256)]);
        let bw: Vec<i8> = (0..n * g * 4)
            .map(|_| match mode {
                1 => 1,
                2 => -1,
                _ => {
                    if (rng.next_u64() & 1) == 0 {
                        -1
                    } else {
                        1
                    }
                }
            })
            .collect();
        let mut wn = vec![0_u8; (n / 16) * g * 8];
        let mut sc = vec![0_u16; n];
        kernels::pack_w1a8_lut4_weights(&bw, &mut wn, &mut sc, n, g).expect(tag);
        let rq = if mode != 0 {
            Rq32Owned {
                bias: vec![0; n],
                mult: vec![0x4000_0000; n],
                shift: vec![-11; n], // +-2048*128 = +-262144 -> >>12 = +-64
                zp_out: 0,
            }
        } else {
            rng.rq32(n, -10, -2, 2)
        };
        let mut out = vec![0_i8; m * n];
        kernels::u1e_w1a8_lut4_gemm(
            &lut,
            &shifts,
            &wn,
            &sc,
            &mut out,
            LutGemmShape { m, n, g },
            rq.view(),
        )
        .expect(tag);
        if mode == 1 {
            assert!(out.iter().all(|&v| v == -64), "u1e -128 pos: {out:?}");
        } else if mode == 2 {
            assert!(out.iter().all(|&v| v == 64), "u1e -128 neg: {out:?}");
        }
        rec.record_i8(tag, &out);
    }

    // K2a (s1/s2), K2b (5x5), U4d (w5 s16): even, odd W, odd C, adversarial -128.
    for (tag, h, w, c, stride, adv) in [
        ("k2a_s1_even", 6, 8, 16, 1, false),
        ("k2a_s1_odd_w", 5, 7, 16, 1, false),
        ("k2a_s1_odd_c", 3, 5, 13, 1, false),
        ("k2a_s1_adv", 2, 4, 8, 1, true),
        ("k2a_s2_even", 4, 6, 16, 2, false),
        ("k2a_s2_odd", 3, 5, 8, 2, true),
    ] {
        let iw = (w - 1) * stride + 3;
        let ih = (h - 1) * stride + 3;
        let inp = if adv {
            vec![-128; ih * iw * c]
        } else {
            rng.i8_range(ih * iw * c, -128, 127)
        };
        let wp = if adv {
            vec![-127; c.div_ceil(8) * 72]
        } else {
            rng.i8_range(c.div_ceil(8) * 72, -127, 127)
        };
        let rq = rng.rq32(c, -12, -5, -1);
        let mut out = vec![0_i8; h * w * c];
        kernels::k2a_dw3x3_s8(
            &inp,
            &wp,
            &mut out,
            DwPadShape {
                h,
                w,
                c,
                stride,
                in_w: iw,
            },
            rq.view(),
        )
        .expect(tag);
        rec.record_i8(tag, &out);
    }
    for (tag, h, w, c, adv) in [
        ("k2b_even", 4, 8, 16, false),
        ("k2b_odd_w", 3, 5, 8, false),
        ("k2b_adv", 2, 4, 8, true),
    ] {
        let (ih, iw) = (h + 4, w + 4);
        let inp = if adv {
            vec![-128; ih * iw * c]
        } else {
            rng.i8_range(ih * iw * c, -128, 127)
        };
        let wp = if adv {
            vec![-127; c.div_ceil(8) * 200]
        } else {
            rng.i8_range(c.div_ceil(8) * 200, -127, 127)
        };
        let rq = rng.rq32(c, -13, -6, 6);
        let mut out = vec![0_i8; h * w * c];
        kernels::k2b_dw5x5_s8(
            &inp,
            &wp,
            &mut out,
            DwPadShape {
                h,
                w,
                c,
                stride: 1,
                in_w: iw,
            },
            rq.view(),
        )
        .expect(tag);
        rec.record_i8(tag, &out);
    }
    for (tag, h, w, c, adv) in [
        ("u4d_even", 6, 8, 16, 0),
        ("u4d_odd_w", 5, 7, 16, 0),
        ("u4d_odd_c", 3, 4, 11, 0),
        ("u4d_adv_m128_pos", 2, 4, 8, 1),
        ("u4d_adv_m128_neg", 2, 4, 8, 2),
        ("u4d_adv_shifts", 2, 4, 8, 3),
    ] {
        let (ih, iw) = (h + 2, w + 2);
        let inp = if adv == 1 || adv == 2 {
            vec![-128; ih * iw * c]
        } else {
            rng.i8_range(ih * iw * c, -128, 127)
        };
        let wp = match adv {
            1 => vec![-28; c.div_ceil(8) * 72], // 9*(-128)*(-28) = +32256
            2 => vec![28; c.div_ceil(8) * 72],  // -32256
            _ => rng.i8_range(c.div_ceil(8) * 72, -28, 28),
        };
        let rq = match adv {
            1 | 2 => Rq16Owned {
                bias: vec![0; c],
                mult: vec![0x4000; c], // *0.5 -> +-16128
                shift: vec![-8; c],    // (16128+128)>>8 = +63, (-16128+128)>>8 = -63
                zp_out: 0,
            },
            3 => Rq16Owned {
                bias: vec![i16::MIN, i16::MAX, 0, -1, 1, i16::MIN, i16::MAX, 7],
                mult: vec![i16::MIN, i16::MIN, i16::MAX, 0x4000, -0x4000, 1, -1, 0x7fff],
                shift: vec![-15, -1, 15, 3, 0, -8, 15, -15],
                zp_out: 9,
            },
            _ => rng.rq16(c, -10, -3, -4),
        };
        let mut out = vec![0_i8; h * w * c];
        kernels::u4d_dw3x3_w5_s16(
            &inp,
            &wp,
            &mut out,
            DwPadShape {
                h,
                w,
                c,
                stride: 1,
                in_w: iw,
            },
            rq.view(),
        )
        .expect(tag);
        if adv == 1 {
            assert!(out.iter().all(|&v| v == 63), "u4d +32256: {out:?}");
        } else if adv == 2 {
            assert!(out.iter().all(|&v| v == -63), "u4d -32256: {out:?}");
        }
        rec.record_i8(tag, &out);
    }

    // U4a: s1/s2, W<=32 (4-row), W<=48 (3-row), W<=64 (2-row), W>64 (1-row), odd W/H/C.
    for (tag, h, w, c, stride) in [
        ("u4a_s1_w7", 5, 7, 24, 1),
        ("u4a_s1_w48", 6, 48, 32, 1),
        ("u4a_s1_w48_rem", 5, 48, 16, 1),
        ("u4a_s1_w60", 5, 60, 16, 1),
        ("u4a_s1_w80", 3, 80, 16, 1),
        ("u4a_s2_w24", 6, 24, 32, 2),
        ("u4a_s1_odd_c", 4, 5, 11, 1),
    ] {
        let iw = (w - 1) * stride + 3;
        let ih = (h - 1) * stride + 3;
        let inp = rng.i8_range(ih * iw * c, -128, 127);
        let dirs = [
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 0),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        ];
        let deltas: Vec<(i8, i8)> = (0..c.div_ceil(8)).map(|g| dirs[g % 9]).collect();
        let mut so = vec![0_i32; deltas.len()];
        kernels::compute_shift_offsets(&deltas, iw, c, &mut so).expect(tag);
        let mut out = vec![0_i8; h * w * c];
        kernels::u4a_shiftconv_s8(
            &inp,
            (iw + 1) * c,
            &so,
            &mut out,
            DwPadShape {
                h,
                w,
                c,
                stride,
                in_w: iw,
            },
        )
        .expect(tag);
        rec.record_i8(tag, &out);
    }

    // K3c Winograd: 8x8, odd-tile 2x2 (T=1), 6x6 (T=9), adversarial -128.
    for (tag, h, w, cin, cout, adv) in [
        ("k3c_8x8", 8, 8, 32, 16, false),
        ("k3c_2x2_t1", 2, 2, 16, 4, false),
        ("k3c_6x6_t9", 6, 6, 16, 8, false),
        ("k3c_adv_m128", 4, 4, 16, 4, true),
    ] {
        let inp = if adv {
            vec![-128; (h + 2) * (w + 2) * cin]
        } else {
            rng.i8_range((h + 2) * (w + 2) * cin, -128, 127)
        };
        let up = if adv {
            vec![-127; 16 * cout * cin]
        } else {
            rng.i8_range(16 * cout * cin, -127, 127)
        };
        let t = (h / 2) * (w / 2);
        let mut v = vec![0_i8; 16 * t * cin];
        let mut mb = vec![0_i32; 16 * t * cout];
        let rq = rng.rq32(cout, -16, -8, 2);
        let mut out = vec![0_i8; h * w * cout];
        kernels::k3c_conv3x3_wino_s8(
            &inp,
            &up,
            &mut out,
            WinoScratch {
                v: &mut v,
                m: &mut mb,
            },
            WinoShape { h, w, cin, cout },
            rq.view(),
        )
        .expect(tag);
        rec.record_i8(tag, &out);
    }

    // U0a: exact u64 SSD at u16=65535 (overflows u32 after 2 samples!), d4+d1+tail.
    for (tag, len, nd, adv) in [
        ("u0a_max_256x33", 256, 33, true),
        ("u0a_rand_128x33", 128, 33, false),
        ("u0a_tail_7x5", 7, 5, false),
        ("u0a_tail_1x1", 1, 1, true),
        ("u0a_tail_15x2", 15, 2, true),
    ] {
        let l = if adv {
            vec![u16::MAX; len]
        } else {
            rng.u16_vec(len)
        };
        let r = if adv {
            vec![0_u16; len + nd - 1]
        } else {
            rng.u16_vec(len + nd - 1)
        };
        let mut sad = vec![0_u32; nd];
        let mut ssd = vec![0_u64; nd];
        kernels::u0a_costvol_1d_u16_u64(&l, &r, &mut sad, &mut ssd, len, nd).expect(tag);
        if adv {
            let exp_ssd = (len as u64) * 65535 * 65535;
            let exp_sad = (len as u32) * 65535;
            assert!(ssd.iter().all(|&v| v == exp_ssd), "{tag} ssd mismatch");
            assert!(sad.iter().all(|&v| v == exp_sad), "{tag} sad mismatch");
        }
        let mut buf = Vec::with_capacity(nd * 12);
        for &v in &sad {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &ssd {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        rec.record_u8(tag, &buf);
    }

    // U5a: MoE router, K=1,3,4,6,8,16, tie-break, hysteresis, saturation, -128*-127.
    for (tag, d, k_exp, prev, hyst, mode) in [
        ("u5a_16x8", 16, 8, 3, 5000, 0),
        ("u5a_64x16_tie", 64, 16, -1, 0, 1),
        ("u5a_64x16_hyst", 64, 16, 7, 1, 1),
        ("u5a_32x4_sat", 32, 4, 2, i32::MAX, 2),
        ("u5a_odd_19x6", 19, 6, 4, 100, 0),
        ("u5a_k1", 16, 1, 0, 10, 0),
    ] {
        let feat = if mode == 2 {
            vec![-128; d]
        } else if mode == 1 {
            vec![0; d]
        } else {
            rng.i8_range(d, -128, 127)
        };
        let w = if mode == 2 {
            vec![-127; k_exp * d]
        } else if mode == 1 {
            vec![0; k_exp * d]
        } else {
            rng.i8_range(k_exp * d, -127, 127)
        };
        let bias = if mode == 1 {
            vec![100; k_exp]
        } else if mode == 2 {
            vec![i32::MAX, i32::MIN, 0, 123]
        } else {
            (0..k_exp).map(|_| (rng.next_u64() as i32) >> 16).collect()
        };
        let mut logits = vec![0_i32; k_exp];
        let top2 = kernels::u5a_moe_router_s8(
            &feat,
            &w,
            &bias,
            &mut logits,
            MoeRouterCfg {
                d,
                k_exp,
                prev_expert: prev,
                hyst_margin: hyst,
            },
        )
        .expect(tag);
        if tag == "u5a_64x16_tie" {
            assert_eq!(top2, [0, 1]);
        } else if tag == "u5a_64x16_hyst" {
            assert_eq!(top2, [7, 0]);
        }
        logits.push(top2[0] as i32);
        logits.push(top2[1] as i32);
        rec.record_i32(tag, &logits);
    }

    // U5b: int-shift, fractional/rot, OOB, odd 13x19.
    for (tag, h, w, mode) in [
        ("u5b_int_32x48", 32, 48, 0),
        ("u5b_rot_32x48", 32, 48, 1),
        ("u5b_odd_13x19", 13, 19, 1),
    ] {
        let prev = rng.u8_vec(h * w);
        let curr = rng.u8_vec(h * w);
        let (th, tw) = (h.div_ceil(8), w.div_ceil(8));
        let mut aff = Vec::with_capacity(th * tw * 6);
        for ty in 0..th {
            for tx in 0..tw {
                if mode == 0 {
                    aff.extend_from_slice(&[
                        ((tx as i32) * 8 - 1) << 16,
                        ((ty as i32) * 8) << 16,
                        1 << 16,
                        0,
                        0,
                        1 << 16,
                    ]);
                } else {
                    aff.extend_from_slice(&[
                        (((tx as i32) * 8) << 16) + 0x4000,
                        (((ty as i32) * 8) << 16) - 0x2000,
                        65500,
                        1100,
                        -1100,
                        65500,
                    ]);
                }
            }
        }
        let mut sad = vec![0_u32; th * tw];
        let mut dirty = vec![0_u8; th * tw];
        let cnt = kernels::u5b_gyro_warp_tile_sad(
            &prev,
            &curr,
            &aff,
            &mut sad,
            &mut dirty,
            GyroWarpCfg {
                h,
                w,
                sad_thresh: 5200,
            },
        )
        .expect(tag);
        let mut buf = Vec::new();
        buf.extend_from_slice(&(cnt as u32).to_le_bytes());
        for &v in &sad {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&dirty);
        rec.record_u8(tag, &buf);
    }

    // U5c: even & odd out_w.
    for (tag, oh, ow) in [("u5c_8x24", 8, 24), ("u5c_5x13", 5, 13)] {
        let rs = ow * 8 + 16;
        let src = rng.u8_vec((oh - 1) * 4 * rs + ow * 8);
        let mut out = vec![0_i8; oh * ow];
        kernels::u5c_ycc422_down4_s8(&src, &mut out, oh, ow, rs).expect(tag);
        rec.record_i8(tag, &out);
    }

    // Non-GEMM ops: activations, requant_s32_to_s8, pool, upsample, linear_head_i32.
    {
        let all: Vec<i8> = (-128..=127).map(|v| v as i8).collect();
        for (tag, act) in [
            ("act_relu", Activation::RELU),
            ("act_relu6", Activation::relu6(-10, 64)),
            ("act_hswish", Activation::hard_swish(0, 48)),
            ("act_hsig", Activation::hard_sigmoid(0, 48)),
        ] {
            let mut v = all.clone();
            ops::activate_s8_in_place(&mut v, act).expect(tag);
            rec.record_i8(tag, &v);
        }
        let inp32: Vec<i32> = (0..32).map(|i| (i - 16) * 2000).collect();
        let rq = rng.rq32(4, -10, -4, -100);
        let mut o8 = vec![0_i8; 32];
        requant_s32_to_s8(&inp32, &mut o8, 8, 4, rq.view(), Activation::NONE).expect("rq");
        rec.record_i8("ops_requant_s32", &o8);

        let p_in = rng.u8_vec(5 * 7 * 3);
        let mut p_out = vec![0_u8; 3 * 3 * 3];
        ops::pool2d_s8_bytes(
            &p_in,
            &mut p_out,
            PoolSpec {
                kind: PoolKind::AdaptiveAvg,
                in_h: 5,
                in_w: 7,
                out_h: 3,
                out_w: 3,
                c: 3,
                kh: 1,
                kw: 1,
                sh: 1,
                sw: 1,
                ph: 0,
                pw: 0,
            },
        )
        .expect("pool");
        rec.record_u8("ops_adaptive_avg", &p_out);

        let mut u_out = vec![0_u8; 7 * 9 * 3];
        ops::upsample2d_s8_bytes(
            &p_out,
            &mut u_out,
            UpsampleSpec {
                kind: UpsampleKind::BilinearQ8,
                in_h: 3,
                in_w: 3,
                out_h: 7,
                out_w: 9,
                c: 3,
            },
        )
        .expect("up");
        rec.record_u8("ops_upsample_bilin", &u_out);

        let hi = rng.i8_range(3 * 11, -128, 127);
        let hw = rng.i8_range(3 * 11, -128, 127);
        let hrq = rng.rq32(3, -2, 6, 0);
        let mut ho = vec![0_i32; 9];
        linear_head_i32(&hi, &hw, &mut ho, (3, 11, 3), hrq.view()).expect("head");
        let dec = decode_reg_uncertainty_q16(&ho[..3], -100_000, 100_000).expect("dec");
        ho.push(dec.mean_q16);
        ho.push(dec.log_sigma_q16);
        rec.record_i32("ops_linear_head", &ho);
    }
}

fn identity_aff(th: usize, tw: usize) -> Vec<i32> {
    let mut aff = Vec::with_capacity(th * tw * 6);
    for ty in 0..th {
        for tx in 0..tw {
            aff.extend_from_slice(&[
                (tx as i32 * 8) << 16,
                (ty as i32 * 8) << 16,
                1 << 16,
                0,
                0,
                1 << 16,
            ]);
        }
    }
    aff
}

fn run_e2e_graphs(rec: &mut Recorder) {
    let mut rng = Rng(0x6906_e2e0_0000_0001);

    // 1. SceneNet asymmetric QAT DAG (exercises every precision tag + FPN + SE + odd K3c).
    {
        let mut b = Gr4nBuilder::new(Gr4nBuilderConfig::simple(ModelSlot::SceneNet));
        let t_in = b
            .add_tensor((16, 24, 3), TensorDtype::I8, TENSOR_FLAG_INPUT)
            .unwrap();
        let t_s1 = b.add_tensor((8, 12, 16), TensorDtype::I8, 0).unwrap();
        let t_dw1 = b.add_tensor((8, 12, 16), TensorDtype::I8, 0).unwrap();
        let t_pw1 = b.add_tensor((8, 12, 16), TensorDtype::I8, 0).unwrap();
        let t_res = b.add_tensor((8, 12, 16), TensorDtype::I8, 0).unwrap();
        let t_u4d = b.add_tensor((8, 12, 16), TensorDtype::I8, 0).unwrap();
        let t_k7a = b.add_tensor((8, 12, 32), TensorDtype::I8, 0).unwrap();
        let t_u4a = b.add_tensor((8, 12, 32), TensorDtype::I8, 0).unwrap();
        let t_k4c = b.add_tensor((8, 12, 32), TensorDtype::I8, 0).unwrap();
        let t_dws2 = b.add_tensor((4, 6, 32), TensorDtype::I8, 0).unwrap();
        let t_dw5 = b.add_tensor((4, 6, 32), TensorDtype::I8, 0).unwrap();
        let t_k4b = b.add_tensor((4, 6, 32), TensorDtype::I8, 0).unwrap();
        let t_u3b = b.add_tensor((4, 6, 32), TensorDtype::I8, 0).unwrap();
        let t_u0b = b.add_tensor((4, 6, 32), TensorDtype::I8, 0).unwrap();
        let t_k7c = b.add_tensor((4, 6, 32), TensorDtype::I8, 0).unwrap();
        let t_u3c = b.add_tensor((4, 6, 32), TensorDtype::I8, 0).unwrap();
        let t_u1e = b.add_tensor((4, 6, 16), TensorDtype::I8, 0).unwrap();
        let t_k3c = b.add_tensor((4, 6, 16), TensorDtype::I8, 0).unwrap();
        let t_se_p = b.add_tensor((1, 1, 16), TensorDtype::I8, 0).unwrap();
        let t_se_g = b.add_tensor((1, 1, 16), TensorDtype::I8, 0).unwrap();
        let t_se_m = b.add_tensor((4, 6, 16), TensorDtype::I8, 0).unwrap();
        let t_up = b.add_tensor((8, 12, 16), TensorDtype::I8, 0).unwrap();
        let t_fpn = b.add_tensor((8, 12, 16), TensorDtype::I8, 0).unwrap();
        let t_head = b
            .add_tensor((8, 12, 8), TensorDtype::I32, TENSOR_FLAG_OUTPUT)
            .unwrap();
        let t_mask = b
            .add_tensor((8, 12, 8), TensorDtype::I8, TENSOR_FLAG_OUTPUT)
            .unwrap();

        // Stem 3x3 s2 p1
        let mut l = LayerDesc::new(OpKind::Conv, PrecisionTag::W8A8General, t_in, t_s1);
        (l.kh, l.kw, l.sh, l.sw, l.ph, l.pw) = (3, 3, 2, 2, 1, 1);
        l.activation = Activation::RELU;
        let mut pb = ParamBlob::new();
        pb.push_i8(&rng.i8_range(16 * 9 * 3, -127, 127))
            .push_rq32(rng.rq32(16, -12, -8, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        // K2a DW3 s1
        let mut l = LayerDesc::new(OpKind::Depthwise, PrecisionTag::K2aDw3W8A8, t_s1, t_dw1);
        (l.kh, l.kw, l.ph, l.pw) = (3, 3, 1, 1);
        l.activation = Activation::relu6(0, 96);
        let mut pb = ParamBlob::new();
        pb.push_i8(&rng.i8_range(16 * 9, -127, 127))
            .push_rq32(rng.rq32(16, -11, -7, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        // K1a PW
        let l = LayerDesc::new(OpKind::Pointwise, PrecisionTag::K1aW8A8, t_dw1, t_pw1);
        let mut pb = ParamBlob::new();
        pb.push_i8(&rng.i8_range(16 * 16, -127, 127))
            .push_rq32(rng.rq32(16, -11, -7, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        // Residual Add
        let mut l = LayerDesc::new(OpKind::Add, PrecisionTag::None, t_s1, t_res);
        l.in1 = t_pw1;
        l.aux0 = 0x4000_0000;
        l.aux1 = 0x4000_0000;
        l.activation = Activation::RELU;
        b.add_layer(l, &[]).unwrap();

        // U4d w5 DW3
        let mut l = LayerDesc::new(OpKind::Depthwise, PrecisionTag::U4dDw3W5S16, t_res, t_u4d);
        (l.kh, l.kw, l.ph, l.pw) = (3, 3, 1, 1);
        let mut pb = ParamBlob::new();
        pb.push_i8(&rng.i8_range(16 * 9, -28, 28))
            .push_rq16(rng.rq16(16, -9, -5, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        // K7a PW (16 -> 32, n_blk=1)
        let mut l = LayerDesc::new(OpKind::Pointwise, PrecisionTag::K7aW8A8Blk50, t_u4d, t_k7a);
        l.aux0 = 1;
        l.activation = Activation::hard_swish(0, 48);
        let mut pb = ParamBlob::new();
        pb.push_i8(&rng.i8_range(8 * 64, -127, 127))
            .push_u16(&[0_u16; 8])
            .push_rq32(rng.rq32(32, -11, -7, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        // U4a ShiftConv s1
        let mut l = LayerDesc::new(OpKind::ShiftConv, PrecisionTag::U4aShift, t_k7a, t_u4a);
        (l.ph, l.pw) = (1, 1);
        let mut so = [0_i32; 4];
        kernels::compute_shift_offsets(&[(-1, 0), (1, 0), (0, -1), (0, 1)], 14, 32, &mut so)
            .unwrap();
        let mut pb = ParamBlob::new();
        pb.push_i32(&so);
        b.add_layer(l, pb.as_bytes()).unwrap();

        // K4c PW
        let l = LayerDesc::new(OpKind::Pointwise, PrecisionTag::K4cW4A8Linear, t_u4a, t_k4c);
        let mut pb = ParamBlob::new();
        pb.push_u8(&rng.u8_vec(16 * 32))
            .push_rq32(rng.rq32(32, -9, -5, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        // K2a DW3 s2
        let mut l = LayerDesc::new(OpKind::Depthwise, PrecisionTag::K2aDw3W8A8, t_k4c, t_dws2);
        (l.kh, l.kw, l.sh, l.sw, l.ph, l.pw) = (3, 3, 2, 2, 1, 1);
        let mut pb = ParamBlob::new();
        pb.push_i8(&rng.i8_range(32 * 9, -127, 127))
            .push_rq32(rng.rq32(32, -11, -7, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        // K2b DW5 s1
        let mut l = LayerDesc::new(OpKind::Depthwise, PrecisionTag::K2bDw5W8A8, t_dws2, t_dw5);
        (l.kh, l.kw, l.ph, l.pw) = (5, 5, 2, 2);
        let mut pb = ParamBlob::new();
        pb.push_i8(&rng.i8_range(32 * 25, -127, 127))
            .push_rq32(rng.rq32(32, -12, -8, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        // K4b PW
        let l = LayerDesc::new(OpKind::Pointwise, PrecisionTag::K4bW4A8Vtbl, t_dw5, t_k4b);
        let mut pb = ParamBlob::new();
        pb.push_u8(&rng.u8_vec(16 * 32))
            .push_i8(&[-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7])
            .push_rq32(rng.rq32(32, -9, -5, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        // U3b BCSR PW (16 panels, variable nnz 0/1/2)
        let mut rp = vec![0_u32];
        let mut bo = Vec::new();
        for p in 0..16 {
            for j in 0..(p % 3) {
                bo.push((j * 16) as u16);
            }
            rp.push(bo.len() as u32);
        }
        let mut l = LayerDesc::new(OpKind::Pointwise, PrecisionTag::U3bW4A8Bcsr, t_k4b, t_u3b);
        l.aux0 = bo.len() as u32;
        let mut pb = ParamBlob::new();
        pb.push_u8(&rng.u8_vec(bo.len() * 16))
            .push_u16(&bo)
            .push_u32(&rp)
            .push_rq32(rng.rq32(32, -8, -4, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        // U0b TL2 PW (cin=32 -> g=11, tests non-mult-of-3 zero-padding!)
        let g = 11;
        let tw = rng.i8_range(32 * g * 3, -1, 1);
        let (mut wi, mut ws, mut sc) = (
            vec![0_u8; 2 * g * 8],
            vec![0_u8; 2 * g * 2],
            vec![0_u16; 32],
        );
        kernels::pack_tl2_weights(&tw, &mut wi, &mut ws, &mut sc, 32, g).unwrap();
        let l = LayerDesc::new(OpKind::Pointwise, PrecisionTag::U0bW158A8Tl2, t_u3b, t_u0b);
        let mut pb = ParamBlob::new();
        pb.push_u8(&wi)
            .push_u8(&ws)
            .push_u16(&sc)
            .push_rq32(rng.rq32(32, -6, -2, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        // K7c TL2 sparse PW (cin=32 -> g=11, max_b=2, n_blk=1)
        let (wi, ws, sc, bo, _) = gen_tl2_sparse_blocks(&mut rng, 2, &[1, 1], g, 0);
        let mut l = LayerDesc::new(
            OpKind::Pointwise,
            PrecisionTag::K7cW158A8Blk50,
            t_u0b,
            t_k7c,
        );
        l.aux0 = 1;
        let mut pb = ParamBlob::new();
        pb.push_u8(&wi)
            .push_u8(&ws)
            .push_u16(&sc)
            .push_u16(&bo)
            .push_rq32(rng.rq32(32, -5, -2, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        // U3c TL2 BCSR PW (counts=[0, 2])
        let (wi, ws, sc, bo, rp) = gen_tl2_sparse_blocks(&mut rng, 2, &[0, 2], g, 0);
        let mut l = LayerDesc::new(OpKind::Pointwise, PrecisionTag::U3cW158A8Bcsr, t_k7c, t_u3c);
        l.aux0 = bo.len() as u32;
        let mut pb = ParamBlob::new();
        pb.push_u8(&wi)
            .push_u8(&ws)
            .push_u16(&sc)
            .push_u16(&bo)
            .push_u32(&rp)
            .push_rq32(rng.rq32(32, -5, -2, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        // U1e w1a8 PW (32 -> 16, g=8)
        let bw: Vec<i8> = (0..16 * 32)
            .map(|_| if (rng.next_u64() & 1) == 0 { -1 } else { 1 })
            .collect();
        let (mut wn, mut sc) = (vec![0_u8; 8 * 8], vec![0_u16; 16]);
        kernels::pack_w1a8_lut4_weights(&bw, &mut wn, &mut sc, 16, 8).unwrap();
        let l = LayerDesc::new(OpKind::Pointwise, PrecisionTag::U1eW1A8Lut4, t_u3c, t_u1e);
        let mut pb = ParamBlob::new();
        pb.push_u8(&wn)
            .push_u16(&sc)
            .push_rq32(rng.rq32(16, -6, -2, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        // K3c Winograd 3x3
        let mut l = LayerDesc::new(OpKind::Conv, PrecisionTag::K3cWino3W8A8, t_u1e, t_k3c);
        (l.kh, l.kw, l.ph, l.pw) = (3, 3, 1, 1);
        let mut pb = ParamBlob::new();
        pb.push_i8(&rng.i8_range(16 * 16 * 16, -127, 127))
            .push_rq32(rng.rq32(16, -15, -10, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        // SE: AdaptiveAvgPool 1x1 -> Activate HardSigmoid -> broadcast Mul
        let mut l = LayerDesc::new(OpKind::Pool, PrecisionTag::None, t_k3c, t_se_p);
        l.aux0 = PoolKind::AdaptiveAvg as u32;
        b.add_layer(l, &[]).unwrap();
        let mut l = LayerDesc::new(OpKind::Activate, PrecisionTag::None, t_se_p, t_se_g);
        l.activation = Activation::hard_sigmoid(0, 48);
        b.add_layer(l, &[]).unwrap();
        let mut l = LayerDesc::new(OpKind::Mul, PrecisionTag::None, t_k3c, t_se_m);
        l.in1 = t_se_g;
        l.aux0 = 0x4000_0000;
        l.shift_a = -6;
        b.add_layer(l, &[]).unwrap();

        // FPN BilinearQ8 upsample + Add
        let mut l = LayerDesc::new(OpKind::Upsample, PrecisionTag::None, t_se_m, t_up);
        l.aux0 = UpsampleKind::BilinearQ8 as u32;
        b.add_layer(l, &[]).unwrap();
        let mut l = LayerDesc::new(OpKind::Add, PrecisionTag::None, t_res, t_fpn);
        l.in1 = t_up;
        l.aux0 = 0x4000_0000;
        l.aux1 = 0x4000_0000;
        b.add_layer(l, &[]).unwrap();

        // K1a LinearHead (i32) + Requant (s8)
        let l = LayerDesc::new(OpKind::LinearHead, PrecisionTag::K1aW8A8, t_fpn, t_head);
        let mut pb = ParamBlob::new();
        pb.push_i8(&rng.i8_range(8 * 16, -127, 127))
            .push_rq32(rng.rq32(8, -2, 4, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();
        let mut l = LayerDesc::new(OpKind::Requant, PrecisionTag::None, t_head, t_mask);
        l.zp_out = -12;
        let mut pb = ParamBlob::new();
        pb.push_rq32(rng.rq32(8, -14, -8, -12).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        let blob = b.build().expect("scenenet build");
        let model = Gr4nModel::parse(blob.as_slice()).expect("scenenet parse");
        let mut arena = AlignedVec::zeroed(model.header().arena_bytes as usize);
        let inp = rng.u8_vec(16 * 24 * 3);
        model
            .tensor_slice_mut(arena.as_mut_slice(), t_in)
            .unwrap()
            .copy_from_slice(&inp);
        let rep = model
            .run_expert(arena.as_mut_slice(), 0)
            .expect("scenenet run");
        assert_eq!(rep.layers_executed, 24);
        rec.record_u8(
            "e2e_scenenet_head",
            model.tensor_slice(arena.as_slice(), t_head).unwrap(),
        );
        rec.record_u8(
            "e2e_scenenet_mask",
            model.tensor_slice(arena.as_slice(), t_mask).unwrap(),
        );
    }

    // 2. SplitPupilNet (U0a 1D costvol + dilated Conv1d + K1a + 1D pool + meta ConcatC + LinearHead).
    {
        let mut b = Gr4nBuilder::new(Gr4nBuilderConfig::simple(ModelSlot::SplitPupilNet));
        let tl = b
            .add_tensor((1, 128, 1), TensorDtype::U16, TENSOR_FLAG_INPUT)
            .unwrap();
        let tr = b
            .add_tensor((1, 160, 1), TensorDtype::U16, TENSOR_FLAG_INPUT)
            .unwrap();
        let tsad = b
            .add_tensor((1, 33, 1), TensorDtype::U32, TENSOR_FLAG_OUTPUT)
            .unwrap();
        let tssd = b
            .add_tensor((1, 33, 1), TensorDtype::U64, TENSOR_FLAG_OUTPUT)
            .unwrap();
        let tseq = b
            .add_tensor((1, 33, 4), TensorDtype::I8, TENSOR_FLAG_INPUT)
            .unwrap();
        let tc1 = b.add_tensor((1, 33, 16), TensorDtype::I8, 0).unwrap();
        let tc2 = b.add_tensor((1, 33, 16), TensorDtype::I8, 0).unwrap();
        let tp1 = b.add_tensor((1, 16, 16), TensorDtype::I8, 0).unwrap();
        let tp2 = b.add_tensor((1, 8, 16), TensorDtype::I8, 0).unwrap();
        let tgp = b.add_tensor((1, 1, 16), TensorDtype::I8, 0).unwrap();
        let tmeta = b
            .add_tensor((1, 1, 11), TensorDtype::I8, TENSOR_FLAG_INPUT)
            .unwrap();
        let tcat = b.add_tensor((1, 1, 27), TensorDtype::I8, 0).unwrap();
        let thead = b
            .add_tensor((1, 1, 3), TensorDtype::I32, TENSOR_FLAG_OUTPUT)
            .unwrap();

        let mut l = LayerDesc::new(OpKind::CostVol1d, PrecisionTag::U0aCostVolU16, tl, tsad);
        l.in1 = tr;
        l.out1 = tssd;
        b.add_layer(l, &[]).unwrap();

        let mut l = LayerDesc::new(OpKind::Conv, PrecisionTag::W8A8General, tseq, tc1);
        (l.kh, l.kw, l.pw, l.dw) = (1, 5, 4, 2);
        l.activation = Activation::RELU;
        let mut pb = ParamBlob::new();
        pb.push_i8(&rng.i8_range(16 * 5 * 4, -127, 127))
            .push_rq32(rng.rq32(16, -11, -7, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        let l = LayerDesc::new(OpKind::Pointwise, PrecisionTag::K1aW8A8, tc1, tc2);
        let mut pb = ParamBlob::new();
        pb.push_i8(&rng.i8_range(16 * 16, -127, 127))
            .push_rq32(rng.rq32(16, -11, -7, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        let mut l = LayerDesc::new(OpKind::Pool, PrecisionTag::None, tc2, tp1);
        (l.kw, l.sw, l.aux0) = (2, 2, PoolKind::Avg as u32);
        b.add_layer(l, &[]).unwrap();
        let mut l = LayerDesc::new(OpKind::Pool, PrecisionTag::None, tp1, tp2);
        (l.kw, l.sw, l.aux0) = (2, 2, PoolKind::Max as u32);
        b.add_layer(l, &[]).unwrap();
        let mut l = LayerDesc::new(OpKind::Pool, PrecisionTag::None, tp2, tgp);
        l.aux0 = PoolKind::AdaptiveAvg as u32;
        b.add_layer(l, &[]).unwrap();

        let mut l = LayerDesc::new(OpKind::ConcatC, PrecisionTag::None, tgp, tcat);
        l.in1 = tmeta;
        b.add_layer(l, &[]).unwrap();

        let l = LayerDesc::new(OpKind::LinearHead, PrecisionTag::W8A8General, tcat, thead);
        let mut pb = ParamBlob::new();
        pb.push_i8(&rng.i8_range(3 * 27, -128, 127))
            .push_rq32(rng.rq32(3, -1, 5, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        let blob = b.build().expect("sp build");
        let model = Gr4nModel::parse(blob.as_slice()).expect("sp parse");
        let mut arena = AlignedVec::zeroed(model.header().arena_bytes as usize);
        for (ti, len) in [(tl, 256), (tr, 320), (tseq, 33 * 4), (tmeta, 11)] {
            let v = rng.u8_vec(len);
            model
                .tensor_slice_mut(arena.as_mut_slice(), ti)
                .unwrap()
                .copy_from_slice(&v);
        }
        model.run_expert(arena.as_mut_slice(), 0).expect("sp run");
        rec.record_u8(
            "e2e_splitpupil_sad",
            model.tensor_slice(arena.as_slice(), tsad).unwrap(),
        );
        rec.record_u8(
            "e2e_splitpupil_ssd",
            model.tensor_slice(arena.as_slice(), tssd).unwrap(),
        );
        rec.record_u8(
            "e2e_splitpupil_head",
            model.tensor_slice(arena.as_slice(), thead).unwrap(),
        );
    }

    // 3. DefocusNet 2-frame (odd 10x14 -> 5x7 K3c Winograd padding + U4a s2 + Nearest upsample).
    {
        let mut b = Gr4nBuilder::new(Gr4nBuilderConfig::simple(ModelSlot::DefocusNet));
        let tin = b
            .add_tensor((10, 14, 4), TensorDtype::I8, TENSOR_FLAG_INPUT)
            .unwrap();
        let ts1 = b.add_tensor((5, 7, 16), TensorDtype::I8, 0).unwrap();
        let tw1 = b.add_tensor((5, 7, 16), TensorDtype::I8, 0).unwrap();
        let tu4d = b.add_tensor((5, 7, 16), TensorDtype::I8, 0).unwrap();
        let tsh = b.add_tensor((3, 4, 16), TensorDtype::I8, 0).unwrap();
        let tup = b.add_tensor((6, 8, 16), TensorDtype::I8, 0).unwrap();
        let tgp = b.add_tensor((1, 1, 16), TensorDtype::I8, 0).unwrap();
        let thead = b
            .add_tensor((1, 1, 4), TensorDtype::I32, TENSOR_FLAG_OUTPUT)
            .unwrap();

        let mut l = LayerDesc::new(OpKind::Conv, PrecisionTag::W8A8General, tin, ts1);
        (l.kh, l.kw, l.sh, l.sw, l.ph, l.pw) = (3, 3, 2, 2, 1, 1);
        let mut pb = ParamBlob::new();
        pb.push_i8(&rng.i8_range(16 * 9 * 4, -127, 127))
            .push_rq32(rng.rq32(16, -12, -8, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        let mut l = LayerDesc::new(OpKind::Conv, PrecisionTag::K3cWino3W8A8, ts1, tw1);
        (l.kh, l.kw, l.ph, l.pw) = (3, 3, 1, 1);
        let mut pb = ParamBlob::new();
        pb.push_i8(&rng.i8_range(16 * 16 * 16, -127, 127))
            .push_rq32(rng.rq32(16, -15, -10, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        let mut l = LayerDesc::new(OpKind::Depthwise, PrecisionTag::U4dDw3W5S16, tw1, tu4d);
        (l.kh, l.kw, l.ph, l.pw) = (3, 3, 1, 1);
        l.activation = Activation::hard_swish(0, 40);
        let mut pb = ParamBlob::new();
        pb.push_i8(&rng.i8_range(16 * 9, -28, 28))
            .push_rq16(rng.rq16(16, -9, -5, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        let mut l = LayerDesc::new(OpKind::ShiftConv, PrecisionTag::U4aShift, tu4d, tsh);
        (l.sh, l.sw, l.ph, l.pw) = (2, 2, 1, 1);
        let mut so = [0_i32; 2];
        kernels::compute_shift_offsets(&[(0, 0), (1, -1)], 9, 16, &mut so).unwrap();
        let mut pb = ParamBlob::new();
        pb.push_i32(&so);
        b.add_layer(l, pb.as_bytes()).unwrap();

        let mut l = LayerDesc::new(OpKind::Upsample, PrecisionTag::None, tsh, tup);
        l.aux0 = UpsampleKind::Nearest as u32;
        b.add_layer(l, &[]).unwrap();

        let mut l = LayerDesc::new(OpKind::Pool, PrecisionTag::None, tup, tgp);
        l.aux0 = PoolKind::AdaptiveAvg as u32;
        b.add_layer(l, &[]).unwrap();

        let l = LayerDesc::new(OpKind::LinearHead, PrecisionTag::K1aW8A8, tgp, thead);
        let mut pb = ParamBlob::new();
        pb.push_i8(&rng.i8_range(4 * 16, -127, 127))
            .push_rq32(rng.rq32(4, -2, 4, 0).view());
        b.add_layer(l, pb.as_bytes()).unwrap();

        let blob = b.build().expect("df build");
        let model = Gr4nModel::parse(blob.as_slice()).expect("df parse");
        let mut arena = AlignedVec::zeroed(model.header().arena_bytes as usize);
        let inp = rng.u8_vec(10 * 14 * 4);
        model
            .tensor_slice_mut(arena.as_mut_slice(), tin)
            .unwrap()
            .copy_from_slice(&inp);
        model.run_expert(arena.as_mut_slice(), 0).expect("df run");
        rec.record_u8(
            "e2e_defocus_head",
            model.tensor_slice(arena.as_slice(), thead).unwrap(),
        );
    }

    // 4. K=8 Sparse-MoE + U5a router + U5b temporal tile-delta (16x40 = 2x5 = 10 tiles!).
    {
        let k_exp = 8_u16;
        let (h, w) = (16_usize, 40_usize); // 10 tiles => 5/10 = 50%, 6/10 = 60% exact!
        let mut b = Gr4nBuilder::new(Gr4nBuilderConfig {
            model_slot: ModelSlot::SceneNet,
            num_experts: k_exp,
            delta_tensor: None,
            delta_keyframe_period: 4,
            delta_dirty_pct: 60,
        });
        let tin = b
            .add_tensor((h as u16, w as u16, 16), TensorDtype::I8, TENSOR_FLAG_INPUT)
            .unwrap();
        let tdelta = b
            .add_tensor(
                (h as u16, w as u16, 16),
                TensorDtype::I8,
                TENSOR_FLAG_OUTPUT,
            )
            .unwrap();
        b.set_delta_cache(tdelta, 4, 60);

        // Router: diagonal-like weights so feat[e]=100 cleanly selects expert e.
        let mut rw = vec![0_i8; 8 * 16];
        for e in 0..8 {
            rw[e * 16 + e] = 100;
        }
        b.set_router(16, &rw, &[0_i32; 8], 500).unwrap();

        // 8 distinct K1a experts (with distinct biases/weights so outputs differ strongly).
        let mut blobs = Vec::new();
        for e in 0..8 {
            let mut pb = ParamBlob::new();
            let mut rq = rng.rq32(16, -10, -7, 0);
            for bv in &mut rq.bias {
                *bv = (e - 4) * 8000;
            }
            pb.push_i8(&rng.i8_range(16 * 16, -127, 127))
                .push_rq32(rq.view());
            blobs.push(pb);
        }
        let refs: Vec<(&[u8], u32)> = blobs.iter().map(|p| (p.as_bytes(), 0)).collect();
        let mut l = LayerDesc::new(OpKind::Pointwise, PrecisionTag::K1aW8A8, tin, tdelta);
        l.flags |= LAYER_FLAG_DELTA_TILE_LOCAL;
        b.add_moe_layer(l, &refs).unwrap();

        let blob = b.build().expect("moe build");
        let model = Gr4nModel::parse(blob.as_slice()).expect("moe parse");
        let mut arena = AlignedVec::zeroed(model.header().arena_bytes as usize);
        let mut cache = vec![0x5A_u8; model.header().delta_cache_bytes as usize];
        let mut state = model.new_delta_state().unwrap();
        let mut inp = rng.u8_vec(h * w * 16);
        let prev_y = vec![100_u8; h * w];
        let mut curr_y = prev_y.clone();
        let aff = identity_aff(2, 5);
        let mut sad = [0_u32; 10];
        let mut dirty = [0_u8; 10];
        let warp_cfg = GyroWarpCfg {
            h,
            w,
            sad_thresh: 10,
        };

        let feat_for = |e: usize| {
            let mut f = [0_i8; 16];
            f[e] = 100;
            f
        };

        // Frame 0: cold start, expert 1.
        model
            .tensor_slice_mut(arena.as_mut_slice(), tin)
            .unwrap()
            .copy_from_slice(&inp);
        let f1 = feat_for(1);
        let r0 = model
            .run_delta(
                arena.as_mut_slice(),
                DeltaRunCtx {
                    feat_cache: &mut cache,
                    state: &mut state,
                    prev_y: &prev_y,
                    curr_y: &curr_y,
                    tile_aff: &aff,
                    tile_sad: &mut sad,
                    dirty: &mut dirty,
                    warp_cfg,
                    router_feat: Some(&f1),
                    expert_override: None,
                    force_keyframe: false,
                },
            )
            .unwrap();
        assert_eq!(r0.active_expert, 1);
        assert_eq!(r0.delta.unwrap().reason, KeyframeReason::ColdStart);
        let out_e1 = model
            .tensor_slice(arena.as_slice(), tdelta)
            .unwrap()
            .to_vec();

        // Frame 1: same expert 1, 0/10 dirty -> skips all 10 tiles, exact reuse.
        let r1 = model
            .run_delta(
                arena.as_mut_slice(),
                DeltaRunCtx {
                    feat_cache: &mut cache,
                    state: &mut state,
                    prev_y: &prev_y,
                    curr_y: &curr_y,
                    tile_aff: &aff,
                    tile_sad: &mut sad,
                    dirty: &mut dirty,
                    warp_cfg,
                    router_feat: Some(&f1),
                    expert_override: None,
                    force_keyframe: false,
                },
            )
            .unwrap();
        assert!(!r1.delta.unwrap().is_keyframe);
        assert_eq!(r1.skipped_tiles, 10);
        assert_eq!(
            model.tensor_slice(arena.as_slice(), tdelta).unwrap(),
            out_e1.as_slice()
        );

        // Frame 2: same expert 1, 5/10 dirty (50% < 60%) -> delta step matches full keyframe 0 LSB!
        for tx in 0..5 {
            curr_y[tx * 8] = 200;
            for y in 0..8 {
                for x in tx * 8..(tx + 1) * 8 {
                    inp[(y * w + x) * 16] ^= 0x3F;
                }
            }
        }
        model
            .tensor_slice_mut(arena.as_mut_slice(), tin)
            .unwrap()
            .copy_from_slice(&inp);
        let r2 = model
            .run_delta(
                arena.as_mut_slice(),
                DeltaRunCtx {
                    feat_cache: &mut cache,
                    state: &mut state,
                    prev_y: &prev_y,
                    curr_y: &curr_y,
                    tile_aff: &aff,
                    tile_sad: &mut sad,
                    dirty: &mut dirty,
                    warp_cfg,
                    router_feat: Some(&f1),
                    expert_override: None,
                    force_keyframe: false,
                },
            )
            .unwrap();
        assert!(!r2.delta.unwrap().is_keyframe);
        assert_eq!(r2.skipped_tiles, 5);
        let out_e1_delta = model
            .tensor_slice(arena.as_slice(), tdelta)
            .unwrap()
            .to_vec();
        let mut ref_arena = AlignedVec::zeroed(model.header().arena_bytes as usize);
        model
            .tensor_slice_mut(ref_arena.as_mut_slice(), tin)
            .unwrap()
            .copy_from_slice(&inp);
        model.run_expert(ref_arena.as_mut_slice(), 1).unwrap();
        assert_eq!(
            out_e1_delta.as_slice(),
            model.tensor_slice(ref_arena.as_slice(), tdelta).unwrap()
        );

        // Frame 3: same expert 1, 6/10 dirty (60% == 60%) -> mandatory DirtyThreshold keyframe!
        curr_y[8 * w] = 200;
        let r3 = model
            .run_delta(
                arena.as_mut_slice(),
                DeltaRunCtx {
                    feat_cache: &mut cache,
                    state: &mut state,
                    prev_y: &prev_y,
                    curr_y: &curr_y,
                    tile_aff: &aff,
                    tile_sad: &mut sad,
                    dirty: &mut dirty,
                    warp_cfg,
                    router_feat: Some(&f1),
                    expert_override: None,
                    force_keyframe: false,
                },
            )
            .unwrap();
        assert_eq!(r3.delta.unwrap().reason, KeyframeReason::DirtyThreshold);
        assert_eq!(r3.skipped_tiles, 0);

        // Frame 4: EXPERT SWITCH 1 -> 6 with 0/10 dirty AND poisoned cache -> atomic invalidation!
        curr_y.copy_from_slice(&prev_y);
        cache.fill(0x7F);
        let f6 = feat_for(6);
        let r4 = model
            .run_delta(
                arena.as_mut_slice(),
                DeltaRunCtx {
                    feat_cache: &mut cache,
                    state: &mut state,
                    prev_y: &prev_y,
                    curr_y: &curr_y,
                    tile_aff: &aff,
                    tile_sad: &mut sad,
                    dirty: &mut dirty,
                    warp_cfg,
                    router_feat: Some(&f6),
                    expert_override: None,
                    force_keyframe: false,
                },
            )
            .unwrap();
        let d4 = r4.delta.unwrap();
        assert_eq!(r4.active_expert, 6);
        assert!(d4.is_keyframe && d4.cache_invalidated);
        assert_eq!(d4.reason, KeyframeReason::ExpertSwitch);
        assert_eq!(d4.dirty_tiles, 0);
        assert_eq!(r4.skipped_tiles, 0);
        let out_e6 = model
            .tensor_slice(arena.as_slice(), tdelta)
            .unwrap()
            .to_vec();
        model.run_expert(ref_arena.as_mut_slice(), 6).unwrap();
        assert_eq!(
            out_e6.as_slice(),
            model.tensor_slice(ref_arena.as_slice(), tdelta).unwrap()
        );
        assert_ne!(out_e6, out_e1_delta);

        // Frames 5..8: 3 delta frames then mandatory KeyframePeriod on frame 8 (period=4).
        for step in 1..=4 {
            let rs = model
                .run_delta(
                    arena.as_mut_slice(),
                    DeltaRunCtx {
                        feat_cache: &mut cache,
                        state: &mut state,
                        prev_y: &prev_y,
                        curr_y: &curr_y,
                        tile_aff: &aff,
                        tile_sad: &mut sad,
                        dirty: &mut dirty,
                        warp_cfg,
                        router_feat: Some(&f6),
                        expert_override: None,
                        force_keyframe: false,
                    },
                )
                .unwrap();
            if step < 4 {
                assert_eq!(rs.delta.unwrap().reason, KeyframeReason::None);
            } else {
                assert_eq!(rs.delta.unwrap().reason, KeyframeReason::KeyframePeriod);
            }
        }
        rec.record_u8("e2e_moe_e1", &out_e1);
        rec.record_u8("e2e_moe_e1_delta50", &out_e1_delta);
        rec.record_u8("e2e_moe_e6_switch", &out_e6);
    }
}

fn recrc(buf: &mut [u8]) {
    let c = compute_gr4n_crc32(buf);
    buf[12..16].copy_from_slice(&c.to_le_bytes());
}

fn run_malformed_tests() -> usize {
    let mut checks = 0_usize;
    let mut ok = |cond: bool, msg: &str| {
        assert!(cond, "malformed check failed: {msg}");
        checks += 1;
    };

    // Build a valid baseline U3b + K1a + U4a container.
    let mut rng = Rng(0xbad0_6906);
    let mut b = Gr4nBuilder::new(Gr4nBuilderConfig::simple(ModelSlot::SceneNet));
    let t0 = b
        .add_tensor((2, 4, 16), TensorDtype::I8, TENSOR_FLAG_INPUT)
        .unwrap();
    let t1 = b
        .add_tensor((2, 4, 4), TensorDtype::I8, TENSOR_FLAG_OUTPUT)
        .unwrap();
    let mut l = LayerDesc::new(OpKind::Pointwise, PrecisionTag::U3bW4A8Bcsr, t0, t1);
    l.aux0 = 2;
    let mut pb = ParamBlob::new();
    pb.push_u8(&[0x88; 32])
        .push_u16(&[0, 0])
        .push_u32(&[0, 1, 2])
        .push_rq32(rng.rq32(4, -4, -1, 0).view());
    b.add_layer(l, pb.as_bytes()).unwrap();
    let base = b.build().unwrap();
    let po = u32::from_le_bytes(base.as_slice()[56..60].try_into().unwrap()) as usize;
    let l0 = GR4N_HEADER_BYTES + 2 * GR4N_TENSOR_BYTES;

    ok(
        matches!(Gr4nModel::parse(b"GR"), Err(Gr4NeonError::Truncated { .. })),
        "short <4",
    );
    ok(
        matches!(Gr4nModel::parse(b"NOPE1234"), Err(Gr4NeonError::BadMagic)),
        "bad magic",
    );
    ok(
        matches!(
            Gr4nModel::parse(&GR4N_MAGIC),
            Err(Gr4NeonError::Truncated { .. })
        ),
        "short <64",
    );

    let mut m = base.clone();
    m.as_mut_slice()[4..6].copy_from_slice(&2_u16.to_le_bytes());
    ok(
        matches!(
            Gr4nModel::parse(m.as_slice()),
            Err(Gr4NeonError::UnsupportedVersion { .. })
        ),
        "bad ver",
    );

    let mut m = base.clone();
    m.as_mut_slice()[po] ^= 1;
    ok(
        matches!(
            Gr4nModel::parse(m.as_slice()),
            Err(Gr4NeonError::CrcMismatch { .. })
        ),
        "bad crc",
    );

    ok(
        matches!(
            Gr4nModel::parse(&base.as_slice()[..base.len() - 1]),
            Err(Gr4NeonError::Truncated { .. })
        ),
        "truncated payload",
    );

    let mut trail = AlignedVec::zeroed(base.len() + 8);
    trail.as_mut_slice()[..base.len()].copy_from_slice(base.as_slice());
    ok(
        matches!(
            Gr4nModel::parse(trail.as_slice()),
            Err(Gr4NeonError::LengthMismatch { .. })
        ),
        "trailing",
    );

    // > 80 MiB total_bytes, arena_bytes, and u32::MAX overflow.
    for (off, val, name) in [
        (8, (GR4N_MAX_RAM_BYTES as u32) + 8, "total > 80MiB"),
        (16, (GR4N_MAX_RAM_BYTES as u32) + 8, "arena > 80MiB"),
        (28, GR4N_MAX_RAM_BYTES as u32, "sum > 80MiB"),
        (16, u32::MAX, "arena u32::MAX"),
    ] {
        let mut m = base.clone();
        m.as_mut_slice()[off..off + 4].copy_from_slice(&val.to_le_bytes());
        ok(
            matches!(
                Gr4nModel::parse(m.as_slice()),
                Err(Gr4NeonError::RamCapExceeded { .. })
            ),
            name,
        );
    }

    // Unaligned container buffer & arena buffer.
    let mut unal = AlignedVec::zeroed(base.len() + 1);
    unal.as_mut_slice()[1..].copy_from_slice(base.as_slice());
    ok(
        matches!(
            Gr4nModel::parse(&unal.as_slice()[1..]),
            Err(Gr4NeonError::UnalignedBuffer { .. })
        ),
        "unaligned buf",
    );
    let valid = Gr4nModel::parse(base.as_slice()).unwrap();
    let mut uarena = AlignedVec::zeroed(valid.header().arena_bytes as usize + 1);
    ok(
        matches!(
            valid.run_expert(&mut uarena.as_mut_slice()[1..], 0),
            Err(Gr4NeonError::UnalignedBuffer { .. })
        ),
        "unaligned arena",
    );
    ok(
        matches!(
            valid.run_expert(&mut uarena.as_mut_slice()[..8], 0),
            Err(Gr4NeonError::ArenaTooSmall { .. })
        ),
        "small arena",
    );
    ok(
        matches!(
            valid.run_expert(uarena.as_mut_slice(), 1),
            Err(Gr4NeonError::InvalidExpert { .. })
        ),
        "oob expert",
    );

    // Unaligned offsets, arena overflow, overlap, OOB tensor, bad enums, BCSR corruption.
    let mut m = base.clone();
    m.as_mut_slice()[GR4N_HEADER_BYTES..GR4N_HEADER_BYTES + 4]
        .copy_from_slice(&4_u32.to_le_bytes());
    recrc(m.as_mut_slice());
    ok(
        matches!(
            Gr4nModel::parse(m.as_slice()),
            Err(Gr4NeonError::UnalignedOffset { .. })
        ),
        "unaligned tensor off",
    );

    let mut m = base.clone();
    m.as_mut_slice()[GR4N_HEADER_BYTES..GR4N_HEADER_BYTES + 4]
        .copy_from_slice(&0xFFFF_FFF8_u32.to_le_bytes());
    recrc(m.as_mut_slice());
    ok(
        matches!(
            Gr4nModel::parse(m.as_slice()),
            Err(Gr4NeonError::ArenaOverflow)
        ),
        "tensor arena overflow",
    );

    let mut m = base.clone();
    m.as_mut_slice()[l0 + 12..l0 + 16].copy_from_slice(&((po + 4) as u32).to_le_bytes());
    recrc(m.as_mut_slice());
    ok(
        matches!(
            Gr4nModel::parse(m.as_slice()),
            Err(Gr4NeonError::UnalignedOffset { .. })
        ),
        "unaligned param off",
    );

    let mut m = base.clone();
    m.as_mut_slice()[l0 + 4..l0 + 6].copy_from_slice(&99_u16.to_le_bytes());
    recrc(m.as_mut_slice());
    ok(
        matches!(
            Gr4nModel::parse(m.as_slice()),
            Err(Gr4NeonError::InvalidTensorIndex { .. })
        ),
        "oob tensor idx",
    );

    let mut m = base.clone();
    m.as_mut_slice()[l0 + 8..l0 + 10].copy_from_slice(&0_u16.to_le_bytes());
    recrc(m.as_mut_slice());
    ok(
        matches!(
            Gr4nModel::parse(m.as_slice()),
            Err(Gr4NeonError::TensorOverlap { .. })
        ),
        "in/out overlap",
    );

    // BCSR: OOB blk_off (at po+32), non-monotonic row_ptr (at po+40), row_ptr[0]!=0, row_ptr[last]!=nnz.
    let mut m = base.clone();
    m.as_mut_slice()[po + 32..po + 34].copy_from_slice(&1_u16.to_le_bytes()); // 1+16 > 16
    recrc(m.as_mut_slice());
    ok(
        matches!(
            Gr4nModel::parse(m.as_slice()),
            Err(Gr4NeonError::InvalidBcsr(_))
        ),
        "oob bcsr blk_off",
    );

    let mut m = base.clone();
    m.as_mut_slice()[po + 44..po + 48].copy_from_slice(&3_u32.to_le_bytes());
    recrc(m.as_mut_slice());
    ok(
        matches!(
            Gr4nModel::parse(m.as_slice()),
            Err(Gr4NeonError::InvalidBcsr(_))
        ),
        "non-mono row_ptr",
    );

    let mut m = base.clone();
    m.as_mut_slice()[po + 40..po + 44].copy_from_slice(&1_u32.to_le_bytes());
    recrc(m.as_mut_slice());
    ok(
        matches!(
            Gr4nModel::parse(m.as_slice()),
            Err(Gr4NeonError::InvalidBcsr(_))
        ),
        "row_ptr[0]!=0",
    );

    let mut m = base.clone();
    m.as_mut_slice()[po + 48..po + 52].copy_from_slice(&1_u32.to_le_bytes());
    recrc(m.as_mut_slice());
    ok(
        matches!(
            Gr4nModel::parse(m.as_slice()),
            Err(Gr4NeonError::InvalidBcsr(_))
        ),
        "row_ptr[last]!=nnz",
    );

    // Bad delta threshold > 60% & keyframe_period == 0.
    ok(
        matches!(
            DeltaCacheState::new(4, 61),
            Err(Gr4NeonError::InvalidDeltaConfig(_))
        ),
        "delta >60%",
    );
    ok(
        matches!(
            DeltaCacheState::new(0, 60),
            Err(Gr4NeonError::InvalidDeltaConfig(_))
        ),
        "delta period 0",
    );

    // Failed/uncommitted expert switch leaves cache zeroed & invalid.
    let mut ds = DeltaCacheState::new(8, 60).unwrap();
    let mut fc = [0xAA_u8; 16];
    let req = |e| DeltaFrameReq {
        expert_id: e,
        dirty_tiles: 0,
        total_tiles: 100,
        shape: (2, 2, 4),
        cache_bytes: 16,
        force_keyframe: false,
    };
    ds.begin_frame(req(0), &mut fc).unwrap();
    fc.fill(0x42);
    ds.commit_keyframe();
    let dec = ds.begin_frame(req(1), &mut fc).unwrap();
    ok(
        dec.reason == KeyframeReason::ExpertSwitch && !ds.is_valid() && fc == [0_u8; 16],
        "atomic zero",
    );

    // 200 deterministic mutated + re-CRC'd hostile containers: zero panic!
    assert_eq!(l0 + GR4N_LAYER_BYTES, po);
    for _ in 0..200 {
        let mut m = base.clone();
        let s = m.as_mut_slice();
        let n_mut = 1 + (rng.next_u64() % 4) as usize;
        for _ in 0..n_mut {
            let idx = 6 + (rng.next_u64() as usize) % (s.len() - 6);
            s[idx] = rng.next_u64() as u8;
        }
        recrc(s);
        let _ = Gr4nModel::parse(s);
        checks += 1;
    }
    checks
}

fn run_trace(case: &str) {
    let mut rng = Rng(0x1234_5678_9abc_def0);
    set_aapcs_guard(false);
    match case {
        "k1a_m1s1_s3" => {
            let (m, n, k) = (48, 512, 512);
            let (a, w, rq) = (
                rng.i8_range(m * k, -128, 127),
                rng.i8_range(n * k, -127, 127),
                rng.rq32(n, -12, -8, 0),
            );
            let mut out = vec![0_i8; m * n];
            kernels::k1a_pw_q7x8(
                &a,
                &w,
                &mut out,
                K1Shape {
                    m,
                    n,
                    k,
                    a_stride: k,
                },
                rq.view(),
            )
            .unwrap();
            black_box(out);
        }
        "k1a_pw_2048" => {
            let (m, n, k) = (4, 256, 2048);
            let (a, w, rq) = (
                rng.i8_range(m * k, -128, 127),
                rng.i8_range(n * k, -127, 127),
                rng.rq32(n, -12, -8, 0),
            );
            let mut out = vec![0_i8; m * n];
            kernels::k1a_pw_q7x8(
                &a,
                &w,
                &mut out,
                K1Shape {
                    m,
                    n,
                    k,
                    a_stride: k,
                },
                rq.view(),
            )
            .unwrap();
            black_box(out);
        }
        "k7a_m1s1_s3" => {
            let (m, n, k, nb) = (48, 512, 512, 16);
            let tb = (n / 4) * nb;
            let (a, w, rq) = (
                rng.i8_range(m * k, -128, 127),
                rng.i8_range(tb * 64, -127, 127),
                rng.rq32(n, -12, -8, 0),
            );
            let bo: Vec<u16> = (0..tb).map(|i| ((i % nb) * 32) as u16).collect();
            let mut out = vec![0_i8; m * n];
            kernels::k7a_pw_s8_blk50(
                &a,
                &w,
                &bo,
                &mut out,
                K7aShape { m, n, k, n_blk: nb },
                rq.view(),
            )
            .unwrap();
            black_box(out);
        }
        "k4b_m1s1_s3" | "k4c_m1s1_s3" => {
            let (m, n, k) = (48, 512, 512);
            let (a, w, rq) = (
                rng.i8_range(m * k, -128, 127),
                rng.u8_vec((n / 2) * k),
                rng.rq32(n, -10, -6, 0),
            );
            let mut out = vec![0_i8; m * n];
            if case == "k4b_m1s1_s3" {
                let lut = [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7];
                kernels::k4b_w4a8_vtbl(&a, &w, &lut, &mut out, GemmShape { m, n, k }, rq.view())
                    .unwrap();
            } else {
                kernels::k4c_w4a8_unpack(&a, &w, &mut out, GemmShape { m, n, k }, rq.view())
                    .unwrap();
            }
            black_box(out);
        }
        "u3b_pw_2048_sp75" => {
            let (m, n, k, nb) = (4, 256, 2048, 32);
            let panels = n / 2;
            let a = rng.i8_range(m * k, -128, 127);
            let w = rng.u8_vec(panels * nb * 16);
            let bo: Vec<u16> = (0..panels * nb).map(|i| ((i % nb) * 64) as u16).collect();
            let rp: Vec<u32> = (0..=panels).map(|p| (p * nb) as u32).collect();
            let rq = rng.rq32(n, -10, -6, 0);
            let mut out = vec![0_i8; m * n];
            kernels::u3b_pw_w4a8_bcsr(
                &a,
                U3bWeights {
                    w_nz: &w,
                    blk_off: &bo,
                    row_ptr: &rp,
                },
                &mut out,
                GemmShape { m, n, k },
                rq.view(),
            )
            .unwrap();
            black_box(out);
        }
        "u0b_pw_768_e2e" => {
            let (m, n, g) = (16, 768, 256);
            let a = rng.i8_range(m * g * 3, -128, 127);
            let (mut lut, mut sh) = (vec![0_i8; m * g * 16], vec![0_u8; m]);
            let (wi, ws, sc) = (
                vec![0x35_u8; (n / 16) * g * 8],
                vec![0x55_u8; (n / 16) * g * 2],
                vec![0_u16; n],
            );
            let rq = rng.rq32(n, -8, -4, 0);
            let mut out = vec![0_i8; m * n];
            kernels::k5b_tl2_lut_build(&a, &mut lut, &mut sh, m, g).unwrap();
            kernels::u0b_tern_tl2_gemm(
                &lut,
                &sh,
                Tl2DenseWeights {
                    w_idx: &wi,
                    w_sgn: &ws,
                    sgn_cnt: &sc,
                },
                &mut out,
                LutGemmShape { m, n, g },
                rq.view(),
            )
            .unwrap();
            black_box(out);
        }
        "k7c_rv09_s4_e2e" => {
            let (m, n, g, nb) = (24, 384, 128, 16);
            let a = rng.i8_range(m * g * 3, -128, 127);
            let (mut lut, mut sh) = (vec![0_i8; m * g * 16], vec![0_u8; m]);
            let tb = (n / 16) * nb;
            let (wi, ws, sc) = (
                vec![0x35_u8; tb * 32],
                vec![0x55_u8; tb * 8],
                vec![0_u16; n],
            );
            let bo: Vec<u16> = (0..tb).map(|i| ((i % nb) * 128) as u16).collect();
            let rq = rng.rq32(n, -8, -4, 0);
            let mut out = vec![0_i8; m * n];
            kernels::k5b_tl2_lut_build(&a, &mut lut, &mut sh, m, g).unwrap();
            kernels::k7c_tern_tl2_blk50_gemm(
                &lut,
                &sh,
                K7cWeights {
                    w_idx: &wi,
                    w_sgn: &ws,
                    sgn_cnt: &sc,
                    blk_off: &bo,
                    n_blk: nb,
                },
                &mut out,
                LutGemmShape { m, n, g },
                rq.view(),
            )
            .unwrap();
            black_box(out);
        }
        "u3c_pw_768_sp75_e2e" => {
            let (m, n, g, nb) = (16, 768, 256, 16);
            let panels = n / 16;
            let a = rng.i8_range(m * g * 3, -128, 127);
            let (mut lut, mut sh) = (vec![0_i8; m * g * 16], vec![0_u8; m]);
            let (wi, ws, sc) = (
                vec![0x35_u8; panels * nb * 32],
                vec![0x55_u8; panels * nb * 8],
                vec![0_u16; n],
            );
            let bo: Vec<u16> = (0..panels * nb).map(|i| ((i % nb) * 256) as u16).collect();
            let rp: Vec<u32> = (0..=panels).map(|p| (p * nb) as u32).collect();
            let rq = rng.rq32(n, -8, -4, 0);
            let mut out = vec![0_i8; m * n];
            kernels::k5b_tl2_lut_build(&a, &mut lut, &mut sh, m, g).unwrap();
            kernels::u3c_tern_tl2_bcsr_gemm(
                &lut,
                &sh,
                U3cWeights {
                    w_idx: &wi,
                    w_sgn: &ws,
                    sgn_cnt: &sc,
                    blk_off: &bo,
                    row_ptr: &rp,
                },
                &mut out,
                LutGemmShape { m, n, g },
                rq.view(),
            )
            .unwrap();
            black_box(out);
        }
        "u1e_pw_768_e2e" => {
            let (m, n, g) = (16, 768, 192);
            let a = rng.i8_range(m * g * 4, -128, 127);
            let (mut lut, mut sh) = (vec![0_i8; m * g * 8], vec![0_u8; m]);
            let (wn, sc) = (vec![0x35_u8; (n / 16) * g * 8], vec![0_u16; n]);
            let rq = rng.rq32(n, -8, -4, 0);
            let mut out = vec![0_i8; m * n];
            kernels::u1d_w1a8_lut4_build(&a, &mut lut, &mut sh, m, g).unwrap();
            kernels::u1e_w1a8_lut4_gemm(
                &lut,
                &sh,
                &wn,
                &sc,
                &mut out,
                LutGemmShape { m, n, g },
                rq.view(),
            )
            .unwrap();
            black_box(out);
        }
        "k2a_32x48x64" => {
            let (h, w, c) = (32, 48, 64);
            let (inp, wp, rq) = (
                vec![1_i8; (h + 2) * (w + 2) * c],
                vec![1_i8; c * 9],
                rng.rq32(c, -8, -4, 0),
            );
            let mut out = vec![0_i8; h * w * c];
            kernels::k2a_dw3x3_s8(
                &inp,
                &wp,
                &mut out,
                DwPadShape {
                    h,
                    w,
                    c,
                    stride: 1,
                    in_w: w + 2,
                },
                rq.view(),
            )
            .unwrap();
            black_box(out);
        }
        "k2a_s2_16x24x192" => {
            let (h, w, c) = (16, 24, 192);
            let (ih, iw) = (h * 2 + 2, w * 2 + 2);
            let (inp, wp, rq) = (
                vec![1_i8; ih * iw * c],
                vec![1_i8; c * 9],
                rng.rq32(c, -8, -4, 0),
            );
            let mut out = vec![0_i8; h * w * c];
            kernels::k2a_dw3x3_s8(
                &inp,
                &wp,
                &mut out,
                DwPadShape {
                    h,
                    w,
                    c,
                    stride: 2,
                    in_w: iw,
                },
                rq.view(),
            )
            .unwrap();
            black_box(out);
        }
        "k2b_16x24x64" => {
            let (h, w, c) = (16, 24, 64);
            let (inp, wp, rq) = (
                vec![1_i8; (h + 4) * (w + 4) * c],
                vec![1_i8; c * 25],
                rng.rq32(c, -8, -4, 0),
            );
            let mut out = vec![0_i8; h * w * c];
            kernels::k2b_dw5x5_s8(
                &inp,
                &wp,
                &mut out,
                DwPadShape {
                    h,
                    w,
                    c,
                    stride: 1,
                    in_w: w + 4,
                },
                rq.view(),
            )
            .unwrap();
            black_box(out);
        }
        "u4d_32x48x64" => {
            let (h, w, c) = (32, 48, 64);
            let (inp, wp, rq) = (
                vec![1_i8; (h + 2) * (w + 2) * c],
                vec![1_i8; c * 9],
                rng.rq16(c, -8, -4, 0),
            );
            let mut out = vec![0_i8; h * w * c];
            kernels::u4d_dw3x3_w5_s16(
                &inp,
                &wp,
                &mut out,
                DwPadShape {
                    h,
                    w,
                    c,
                    stride: 1,
                    in_w: w + 2,
                },
                rq.view(),
            )
            .unwrap();
            black_box(out);
        }
        "u4a_s1_32x48x64" => {
            let (h, w, c) = (32, 48, 64);
            let iw = w + 2;
            let inp = vec![1_i8; (h + 2) * iw * c];
            let so: Vec<i32> = (0..c / 8).map(|g| (g * 8) as i32).collect();
            let mut out = vec![0_i8; h * w * c];
            kernels::u4a_shiftconv_s8(
                &inp,
                (iw + 1) * c,
                &so,
                &mut out,
                DwPadShape {
                    h,
                    w,
                    c,
                    stride: 1,
                    in_w: iw,
                },
            )
            .unwrap();
            black_box(out);
        }
        "u4a_s2_16x24x192" => {
            let (h, w, c) = (16, 24, 192);
            let (ih, iw) = (h * 2 + 2, w * 2 + 2);
            let inp = vec![1_i8; ih * iw * c];
            let so: Vec<i32> = (0..c / 8).map(|g| (g * 8) as i32).collect();
            let mut out = vec![0_i8; h * w * c];
            kernels::u4a_shiftconv_s8(
                &inp,
                (iw + 1) * c,
                &so,
                &mut out,
                DwPadShape {
                    h,
                    w,
                    c,
                    stride: 2,
                    in_w: iw,
                },
            )
            .unwrap();
            black_box(out);
        }
        "k3c_8x8x128" => {
            let (h, w, cin, cout) = (8, 8, 128, 128);
            let (inp, up, rq) = (
                vec![1_i8; (h + 2) * (w + 2) * cin],
                vec![1_i8; 16 * cout * cin],
                rng.rq32(cout, -12, -8, 0),
            );
            let t = (h / 2) * (w / 2);
            let (mut v, mut mb, mut out) = (
                vec![0_i8; 16 * t * cin],
                vec![0_i32; 16 * t * cout],
                vec![0_i8; h * w * cout],
            );
            kernels::k3c_conv3x3_wino_s8(
                &inp,
                &up,
                &mut out,
                WinoScratch {
                    v: &mut v,
                    m: &mut mb,
                },
                WinoShape { h, w, cin, cout },
                rq.view(),
            )
            .unwrap();
            black_box(out);
        }
        "u0a_256x33" => {
            let (len, nd) = (256, 33);
            let (l, r) = (vec![100_u16; len], vec![50_u16; len + nd - 1]);
            let (mut sad, mut ssd) = (vec![0_u32; nd], vec![0_u64; nd]);
            kernels::u0a_costvol_1d_u16_u64(&l, &r, &mut sad, &mut ssd, len, nd).unwrap();
            black_box((sad, ssd));
        }
        "u5a_256x64" => {
            let (d, k) = (256, 64);
            let (f, w, b) = (vec![1_i8; d], vec![1_i8; k * d], vec![0_i32; k]);
            let mut logits = vec![0_i32; k];
            let top2 = kernels::u5a_moe_router_s8(
                &f,
                &w,
                &b,
                &mut logits,
                MoeRouterCfg {
                    d,
                    k_exp: k,
                    prev_expert: 0,
                    hyst_margin: 10,
                },
            )
            .unwrap();
            black_box((logits, top2));
        }
        "u5b_int_128x192" => {
            let (h, w) = (128, 192);
            let (py, cy) = (vec![10_u8; h * w], vec![12_u8; h * w]);
            let aff = identity_aff(h / 8, w / 8);
            let (mut sad, mut dirty) = (
                vec![0_u32; (h / 8) * (w / 8)],
                vec![0_u8; (h / 8) * (w / 8)],
            );
            let c = kernels::u5b_gyro_warp_tile_sad(
                &py,
                &cy,
                &aff,
                &mut sad,
                &mut dirty,
                GyroWarpCfg {
                    h,
                    w,
                    sad_thresh: 100,
                },
            )
            .unwrap();
            black_box((c, sad, dirty));
        }
        "u5c_128x184" => {
            let (oh, ow, rs) = (128, 184, 1472);
            let src = vec![128_u8; oh * 4 * rs];
            let mut out = vec![0_i8; oh * ow];
            kernels::u5c_ycc422_down4_s8(&src, &mut out, oh, ow, rs).unwrap();
            black_box(out);
        }
        other => {
            eprintln!("unknown trace case: {other}");
            process::exit(2);
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("parity") => {
            let mut aapcs = false;
            let mut dump_path: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--aapcs" => aapcs = true,
                    "--dump" => {
                        i += 1;
                        dump_path = args.get(i).cloned();
                    }
                    other => {
                        eprintln!("unknown arg: {other}");
                        process::exit(2);
                    }
                }
                i += 1;
            }
            reset_aapcs_stats();
            set_aapcs_guard(aapcs);
            let mut rec = Recorder::new(dump_path.is_some());
            run_kernel_parity(&mut rec);
            run_e2e_graphs(&mut rec);
            let malformed = run_malformed_tests();
            let stats = aapcs_stats();
            set_aapcs_guard(false);
            if aapcs && backend() == "armv7-neon" {
                let expected_mask = (1_u32 << NEON_LEAF_KERNEL_COUNT) - 1;
                assert_eq!(
                    stats.kernel_mask, expected_mask,
                    "not all {NEON_LEAF_KERNEL_COUNT} NEON leaf kernels exercised: got 0x{:06x}, want 0x{expected_mask:06x}",
                    stats.kernel_mask
                );
                assert!(stats.calls_checked > 0);
            }
            if let (Some(path), Some(bytes)) = (dump_path, &rec.dump) {
                fs::write(&path, bytes).expect("write dump");
            }
            let digest = rec.total.finish_hex();
            println!(
                "SUMMARY arch={} backend={} cases={} bytes={} malformed_ok={} aapcs_calls={} aapcs_mask=0x{:06x} PARITY_SHA256={digest}",
                env::consts::ARCH,
                backend(),
                rec.cases,
                rec.total_bytes,
                malformed,
                stats.calls_checked,
                stats.kernel_mask,
            );
        }
        Some("trace") if args.len() == 2 => run_trace(&args[1]),
        _ => {
            eprintln!("usage: gr4_neon_verify parity [--aapcs] [--dump <path>] | trace <case>");
            process::exit(2);
        }
    }
}
