//! Pillow-compatible 64-bit `dHash`, DCT-II `pHash`, and `aHash` with
//! `orig + hflip + multi-crop` evaluation.
//!
//! Matches `PIL.Image.convert("L")` (`(19595*R + 38470*G + 7471*B + 0x8000) >> 16`)
//! and `PIL.Image.resize(..., Resampling.BILINEAR)` (separable antialiased
//! triangle/tent filter with `support = max(1.0, in_size / out_size)`) so
//! hashes align directly with `af/data/bench_leakage_fence.json`.

use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PerceptualHash {
    pub dhash64: u64,
    pub phash64: u64,
    pub ahash64: u64,
}

/// Number of views checked per candidate image:
/// `orig`, `hflip`, `center_80`, `center_80_hflip`, `center_60`,
/// `tl_75`, `tr_75`, `bl_75`, `br_75`.
pub const MULTI_CROP_VIEWS: usize = 9;

/// Converts interleaved sRGB `u8` (`w * h * 3`) to BT.601 luma `u8` matching
/// `PIL.Image.convert("L")`.
pub fn rgb8_to_luma8(rgb: &[u8], w: usize, h: usize) -> Vec<u8> {
    let n = w * h;
    let mut out = vec![0u8; n];
    for i in 0..n {
        let r = u32::from(rgb[i * 3]);
        let g = u32::from(rgb[i * 3 + 1]);
        let b = u32::from(rgb[i * 3 + 2]);
        out[i] = ((r * 19_595 + g * 38_470 + b * 7_471 + 0x8000) >> 16) as u8;
    }
    out
}

/// Precomputes normalized 1D separable triangle-filter coefficients matching
/// Pillow's `precompute_coeffs` for `BILINEAR` (fixed-point precision 22 bits).
fn precompute_bilinear_coeffs(
    in_size: usize,
    out_size: usize,
) -> (usize, Vec<(usize, usize)>, Vec<i32>) {
    const PREC: f64 = (1u64 << 22) as f64;
    let scale = (in_size as f64) / (out_size as f64);
    let filterscale = scale.max(1.0);
    let support = filterscale;
    let ksize = (support.ceil() as usize) * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut kk = vec![0i32; out_size * ksize];
    let mut tmp = vec![0.0f64; ksize];

    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let xmin_i = (center - support + 0.5).floor() as isize;
        let xmin = xmin_i.max(0) as usize;
        let xmax_i = (center + support + 0.5).floor() as isize;
        let xmax = (xmax_i.max(0) as usize).min(in_size);
        let len = xmax.saturating_sub(xmin).min(ksize);
        let mut ww = 0.0f64;
        for (x, slot) in tmp.iter_mut().enumerate().take(len) {
            let d = ((x + xmin) as f64 - center + 0.5) / filterscale;
            let w = (1.0 - d.abs()).max(0.0);
            *slot = w;
            ww += w;
        }
        let base = xx * ksize;
        if ww != 0.0 {
            let inv = 1.0 / ww;
            for x in 0..len {
                let v = tmp[x] * inv * PREC;
                kk[base + x] = if v < 0.0 {
                    (v - 0.5) as i32
                } else {
                    (v + 0.5) as i32
                };
            }
        }
        bounds.push((xmin, len));
    }
    (ksize, bounds, kk)
}

/// Resizes a grayscale sub-rectangle `(x0, y0, cw, ch)` of a `(w, h)` buffer
/// (optionally horizontally flipped) using Pillow's separable antialiased
/// bilinear filter.
pub fn resize_luma_bilinear(
    src: &[u8],
    stride: usize,
    rect: (usize, usize, usize, usize),
    hflip: bool,
    out_w: usize,
    out_h: usize,
) -> Vec<u8> {
    const HALF: i64 = 1i64 << 21;
    let (x0, y0, cw, ch) = rect;
    let (kx, bx, wx) = precompute_bilinear_coeffs(cw, out_w);
    let mut horiz = vec![0u8; out_w * ch];
    for y in 0..ch {
        let row = &src[(y0 + y) * stride + x0..(y0 + y) * stride + x0 + cw];
        let dst = &mut horiz[y * out_w..(y + 1) * out_w];
        for (xx, &(xmin, len)) in bx.iter().enumerate() {
            let mut ss = HALF;
            let kbase = xx * kx;
            if hflip {
                for k in 0..len {
                    ss += i64::from(row[cw - 1 - (xmin + k)]) * i64::from(wx[kbase + k]);
                }
            } else {
                for k in 0..len {
                    ss += i64::from(row[xmin + k]) * i64::from(wx[kbase + k]);
                }
            }
            dst[xx] = (ss >> 22).clamp(0, 255) as u8;
        }
    }

    let (ky, by, wy) = precompute_bilinear_coeffs(ch, out_h);
    let mut out = vec![0u8; out_w * out_h];
    for (yy, &(ymin, len)) in by.iter().enumerate() {
        let kbase = yy * ky;
        for xx in 0..out_w {
            let mut ss = HALF;
            for k in 0..len {
                ss += i64::from(horiz[(ymin + k) * out_w + xx]) * i64::from(wy[kbase + k]);
            }
            out[yy * out_w + xx] = (ss >> 22).clamp(0, 255) as u8;
        }
    }
    out
}

fn dct_cos_8x32() -> [[f64; 32]; 8] {
    let mut m = [[0.0f64; 32]; 8];
    for (u, row) in m.iter_mut().enumerate() {
        for (x, slot) in row.iter_mut().enumerate() {
            *slot = (PI * (u as f64) * (2.0 * (x as f64) + 1.0) / 64.0).cos();
        }
    }
    m
}

fn hash_rect(
    luma: &[u8],
    stride: usize,
    rect: (usize, usize, usize, usize),
    hflip: bool,
    cos: &[[f64; 32]; 8],
) -> PerceptualHash {
    let d9 = resize_luma_bilinear(luma, stride, rect, hflip, 9, 8);
    let mut dh = 0u64;
    for y in 0..8 {
        for x in 0..8 {
            dh = (dh << 1) | u64::from(d9[y * 9 + x] > d9[y * 9 + x + 1]);
        }
    }

    let p32 = resize_luma_bilinear(luma, stride, rect, hflip, 32, 32);
    let mut tmp = [[0.0f64; 32]; 8];
    for u in 0..8 {
        for x in 0..32 {
            let mut s = 0.0f64;
            for y in 0..32 {
                s += cos[u][y] * f64::from(p32[y * 32 + x]);
            }
            tmp[u][x] = s;
        }
    }
    let mut dct = [0.0f64; 64];
    for u in 0..8 {
        for v in 0..8 {
            let mut s = 0.0f64;
            for x in 0..32 {
                s += tmp[u][x] * cos[v][x];
            }
            dct[u * 8 + v] = s;
        }
    }
    let mut ac = [0.0f64; 63];
    ac.copy_from_slice(&dct[1..]);
    ac.sort_by(f64::total_cmp);
    let med = ac[31];
    let mut ph = 0u64;
    for &v in &dct {
        ph = (ph << 1) | u64::from(v > med);
    }

    let a8 = resize_luma_bilinear(luma, stride, rect, hflip, 8, 8);
    let mean = a8.iter().map(|&v| f64::from(v)).sum::<f64>() / 64.0;
    let mut ah = 0u64;
    for &v in &a8 {
        ah = (ah << 1) | u64::from(f64::from(v) > mean);
    }

    PerceptualHash {
        dhash64: dh,
        phash64: ph,
        ahash64: ah,
    }
}

/// Computes `(dhash64, phash64, ahash64)` for a single sRGB `u8` image.
pub fn compute_hashes_rgb8(rgb: &[u8], w: usize, h: usize) -> PerceptualHash {
    let luma = rgb8_to_luma8(rgb, w, h);
    let cos = dct_cos_8x32();
    hash_rect(&luma, w, (0, 0, w, h), false, &cos)
}

/// Computes 9 perceptual-hash views (`orig`, `hflip`, `center_80`,
/// `center_80_hflip`, `center_60`, and 4 `75%` corner crops).
///
/// For `orig` and `hflip` we hash the exact input dimensions so they match
/// `bench_leakage_fence.json` directly; for the 7 sub-crops, large images
/// (`> 256` px) are pre-downsampled once to `<= 256` px with the same
/// antialiased triangle filter to keep multi-crop throughput high.
pub fn compute_multicrop_hashes_rgb8(
    rgb: &[u8],
    w: usize,
    h: usize,
) -> [PerceptualHash; MULTI_CROP_VIEWS] {
    let luma = rgb8_to_luma8(rgb, w, h);
    let cos = dct_cos_8x32();
    let orig = hash_rect(&luma, w, (0, 0, w, h), false, &cos);
    let hflip = hash_rect(&luma, w, (0, 0, w, h), true, &cos);

    let (sub_buf, sw, sh) = if w > 256 || h > 256 {
        let scale = 256.0 / (w.max(h) as f64);
        let nw = ((w as f64 * scale).round() as usize).max(32);
        let nh = ((h as f64 * scale).round() as usize).max(32);
        (
            Some(resize_luma_bilinear(&luma, w, (0, 0, w, h), false, nw, nh)),
            nw,
            nh,
        )
    } else {
        (None, w, h)
    };
    let s = sub_buf.as_deref().unwrap_or(&luma);

    let crop = |fx0: f64, fy0: f64, fw: f64, fh: f64| -> (usize, usize, usize, usize) {
        let cw = ((sw as f64 * fw).round() as usize).clamp(1, sw);
        let ch = ((sh as f64 * fh).round() as usize).clamp(1, sh);
        let x0 = ((sw as f64 * fx0).round() as usize).min(sw - cw);
        let y0 = ((sh as f64 * fy0).round() as usize).min(sh - ch);
        (x0, y0, cw, ch)
    };

    let c80 = crop(0.10, 0.10, 0.80, 0.80);
    let c60 = crop(0.20, 0.20, 0.60, 0.60);
    let tl = crop(0.0, 0.0, 0.75, 0.75);
    let tr = crop(0.25, 0.0, 0.75, 0.75);
    let bl = crop(0.0, 0.25, 0.75, 0.75);
    let br = crop(0.25, 0.25, 0.75, 0.75);

    [
        orig,
        hflip,
        hash_rect(s, sw, c80, false, &cos),
        hash_rect(s, sw, c80, true, &cos),
        hash_rect(s, sw, c60, false, &cos),
        hash_rect(s, sw, tl, false, &cos),
        hash_rect(s, sw, tr, false, &cos),
        hash_rect(s, sw, bl, false, &cos),
        hash_rect(s, sw, br, false, &cos),
    ]
}

#[inline]
pub const fn hamming64(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}
