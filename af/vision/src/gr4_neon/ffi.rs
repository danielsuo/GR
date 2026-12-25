//! Sole `unsafe` boundary for `gr4_neon`: bounded FFI wrappers over the 22
//! ARMv7-A Cortex-A7 NEON leaf kernels in `af/vision/asm/gr4_neon_a7.S` and the
//! raw-asm AAPCS-VFP verifier `gr4_aapcs_check_call16`.
//!
//! Compiled strictly under `#[cfg(all(target_arch = "arm", feature = "neon"))]`.
//! Every wrapper validates exact byte lengths, pointer alignment, tile
//! multiples, and `u32` range before invoking assembly.

#[cfg(not(target_endian = "little"))]
compile_error!("gr4_neon ARMv7-A NEON backend requires little-endian target");

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use super::{
    check_add, check_len, check_mul, read_i32_le, read_u16_le, read_u32_le, AapcsStats,
    Gr4NeonError,
};

static AAPCS_GUARD: AtomicBool = AtomicBool::new(false);
static AAPCS_CALLS: AtomicU32 = AtomicU32::new(0);
static AAPCS_MASK: AtomicU32 = AtomicU32::new(0);

pub(super) fn set_aapcs_guard(enabled: bool) {
    AAPCS_GUARD.store(enabled, Ordering::Relaxed);
}

pub(super) fn reset_aapcs_stats() {
    AAPCS_CALLS.store(0, Ordering::Relaxed);
    AAPCS_MASK.store(0, Ordering::Relaxed);
}

pub(super) fn aapcs_stats() -> AapcsStats {
    AapcsStats {
        calls_checked: AAPCS_CALLS.load(Ordering::Relaxed),
        kernel_mask: AAPCS_MASK.load(Ordering::Relaxed),
    }
}

#[inline]
fn check_align(ptr: *const u8, align: usize) -> Result<(), Gr4NeonError> {
    if ptr.align_offset(align) != 0 {
        Err(Gr4NeonError::UnalignedBuffer { align })
    } else {
        Ok(())
    }
}

#[inline]
fn to_u32(v: usize, msg: &'static str) -> Result<u32, Gr4NeonError> {
    u32::try_from(v).map_err(|_| Gr4NeonError::InvalidShape(msg))
}

#[inline]
fn require(cond: bool, msg: &'static str) -> Result<(), Gr4NeonError> {
    if cond {
        Ok(())
    } else {
        Err(Gr4NeonError::InvalidShape(msg))
    }
}

#[inline]
pub(super) fn i8_as_u8(s: &[i8]) -> &[u8] {
    // SAFETY: `i8` and `u8` share identical size (1), alignment (1), and all bit patterns are valid.
    unsafe { core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), s.len()) }
}

#[inline]
pub(super) fn i8_as_u8_mut(s: &mut [i8]) -> &mut [u8] {
    // SAFETY: `i8` and `u8` share identical size (1), alignment (1), and all bit patterns are valid.
    unsafe { core::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<u8>(), s.len()) }
}

#[inline]
pub(super) fn u16_as_u8(s: &[u16]) -> &[u8] {
    // SAFETY: `u16` is plain initialized integer data with no padding bytes; `u8` has alignment 1.
    unsafe { core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), core::mem::size_of_val(s)) }
}

#[inline]
pub(super) fn i16_as_u8(s: &[i16]) -> &[u8] {
    // SAFETY: `i16` is plain initialized integer data with no padding bytes; `u8` has alignment 1.
    unsafe { core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), core::mem::size_of_val(s)) }
}

#[inline]
pub(super) fn i32_as_u8(s: &[i32]) -> &[u8] {
    // SAFETY: `i32` is plain initialized integer data with no padding bytes; `u8` has alignment 1.
    unsafe { core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), core::mem::size_of_val(s)) }
}

#[inline]
pub(super) fn i32_as_u8_mut(s: &mut [i32]) -> &mut [u8] {
    // SAFETY: `i32` is plain integer data with no padding; every bit pattern written is valid.
    unsafe {
        core::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<u8>(), core::mem::size_of_val(s))
    }
}

#[inline]
pub(super) fn u32_as_u8(s: &[u32]) -> &[u8] {
    // SAFETY: `u32` is plain initialized integer data with no padding bytes; `u8` has alignment 1.
    unsafe { core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), core::mem::size_of_val(s)) }
}

#[inline]
pub(super) fn u32_as_u8_mut(s: &mut [u32]) -> &mut [u8] {
    // SAFETY: `u32` is plain integer data with no padding; every bit pattern written is valid.
    unsafe {
        core::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<u8>(), core::mem::size_of_val(s))
    }
}

#[inline]
pub(super) fn u64_as_u8_mut(s: &mut [u64]) -> &mut [u8] {
    // SAFETY: `u64` is plain integer data with no padding; every bit pattern written is valid.
    unsafe {
        core::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<u8>(), core::mem::size_of_val(s))
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawRq32 {
    bias: *const i32,
    mult: *const i32,
    neg_shift: *const i32,
    zp_out: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawRq16 {
    bias: *const i16,
    mult: *const i16,
    neg_shift: *const i16,
    zp_out: i32,
}

#[derive(Clone, Copy)]
pub(super) struct Rq32Bytes<'a> {
    pub bias: &'a [u8],
    pub mult: &'a [u8],
    pub shift: &'a [u8],
    pub zp_out: i8,
}

impl Rq32Bytes<'_> {
    fn to_raw(self, n: usize) -> Result<RawRq32, Gr4NeonError> {
        let need = check_mul(n, 4, "rq32 bytes")?;
        check_len("rq.bias", self.bias.len(), need)?;
        check_len("rq.mult", self.mult.len(), need)?;
        check_len("rq.shift", self.shift.len(), need)?;
        check_align(self.bias.as_ptr(), 4)?;
        check_align(self.mult.as_ptr(), 4)?;
        check_align(self.shift.as_ptr(), 4)?;
        Ok(RawRq32 {
            bias: self.bias.as_ptr().cast::<i32>(),
            mult: self.mult.as_ptr().cast::<i32>(),
            neg_shift: self.shift.as_ptr().cast::<i32>(),
            zp_out: i32::from(self.zp_out),
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Rq16Bytes<'a> {
    pub bias: &'a [u8],
    pub mult: &'a [u8],
    pub shift: &'a [u8],
    pub zp_out: i8,
}

impl Rq16Bytes<'_> {
    fn to_raw(self, c: usize) -> Result<RawRq16, Gr4NeonError> {
        let need = check_mul(c, 2, "rq16 bytes")?;
        check_len("rq16.bias", self.bias.len(), need)?;
        check_len("rq16.mult", self.mult.len(), need)?;
        check_len("rq16.shift", self.shift.len(), need)?;
        check_align(self.bias.as_ptr(), 2)?;
        check_align(self.mult.as_ptr(), 2)?;
        check_align(self.shift.as_ptr(), 2)?;
        Ok(RawRq16 {
            bias: self.bias.as_ptr().cast::<i16>(),
            mult: self.mult.as_ptr().cast::<i16>(),
            neg_shift: self.shift.as_ptr().cast::<i16>(),
            zp_out: i32::from(self.zp_out),
        })
    }
}

#[repr(C)]
struct K1Args {
    a: *const i8,
    w_pack: *const i8,
    out: *mut u8,
    m: u32,
    n: u32,
    k: u32,
    a_stride: u32,
    rq: *const RawRq32,
}

#[repr(C)]
struct K2Args {
    in_pad: *const i8,
    w_pack: *const i8,
    out: *mut i8,
    h: u32,
    w: u32,
    c: u32,
    in_w: u32,
    rq: *const RawRq32,
}

#[repr(C)]
struct WinoInArgs {
    in_pad: *const i8,
    v_out: *mut u8,
    h: u32,
    w: u32,
    cin: u32,
    plane_stride: u32,
    quant_s8: u32,
}

#[repr(C)]
struct WinoOutArgs {
    m_in: *const i32,
    out: *mut i8,
    h: u32,
    w: u32,
    cout: u32,
    plane_stride: u32,
    shift: i32,
    rq: *const RawRq32,
}

#[repr(C)]
struct K4Args {
    a: *const i8,
    w_pack: *const u8,
    lut16: *const i8,
    out: *mut i8,
    m: u32,
    n: u32,
    k: u32,
    rq: *const RawRq32,
}

#[repr(C)]
struct K5bLutArgs {
    a_pad: *const i8,
    lut_out: *mut i8,
    shifts: *mut u8,
    m: u32,
    g: u32,
}

#[repr(C)]
struct K5bGemmArgs {
    lut: *const i8,
    shifts: *const u8,
    w_idx: *const u8,
    w_sgn: *const u8,
    sgn_cnt: *const u16,
    out: *mut i8,
    m: u32,
    n: u32,
    g: u32,
    rq: *const RawRq32,
    blk_off: *const u16,
    n_blk: u32,
}

#[repr(C)]
struct K7aArgs {
    a: *const i8,
    w_nz: *const i8,
    meta: *const u8,
    out: *mut i8,
    m: u32,
    n: u32,
    k: u32,
    n_blk: u32,
    rq: *const RawRq32,
}

unsafe extern "C" {
    fn gr4_aapcs_check_call16(f: *const u8, args: *const u32) -> u32;

    fn k1a_pw_q7x8_2x4_neon(arg: *const u8);
    fn k2a_dw3x3_s8_s1_neon(arg: *const u8);
    fn k2a_dw3x3_s8_s2_neon(arg: *const u8);
    fn k2b_dw5x5_s8_s1_neon(arg: *const u8);
    fn k3_wino_in_neon(arg: *const u8);
    fn k3_wino_out_neon(arg: *const u8);
    fn k4b_w4a8_vtbl_dequant_4x2_neon(arg: *const u8);
    fn k4c_w4a8_unpack_4x2_neon(arg: *const u8);
    fn k5b_tl2_lut_build_neon(arg: *const u8);
    fn k7c_tern_tl2_blk50_4x16_neon(arg: *const u8);
    fn k7a_pw_s8_blk50_2x4_neon(arg: *const u8);

    fn u0a_costvol_1d_u16_u64_neon(
        left: *const u16,
        right: *const u16,
        out_sad: *mut u32,
        out_ssd: *mut u64,
        len: u32,
        num_disp: u32,
    );
    fn u0b_tern_tl2_chunk_4x16_neon(
        lut: *const i8,
        row_shift: *const u8,
        w_idx: *const u8,
        w_sgn: *const u8,
        sgn_cnt: *const u16,
        out: *mut i8,
        m: u32,
        n: u32,
        g: u32,
        rq: *const RawRq32,
    );
    fn u1d_w1a8_lut4_build_neon(a: *const i8, lut: *mut i8, row_shift: *mut u8, m: u32, g: u32);
    fn u1e_w1a8_lut4_4x16_neon(
        lut: *const i8,
        row_shift: *const u8,
        w_nib: *const u8,
        sgn_cnt: *const u16,
        out: *mut i8,
        m: u32,
        n: u32,
        g: u32,
        rq: *const RawRq32,
    );
    fn u3b_pw_w4a8_bcsr_4x2_neon(
        a: *const i8,
        w_nz: *const u8,
        blk_off: *const u16,
        row_ptr: *const u32,
        out: *mut i8,
        m: u32,
        n: u32,
        k: u32,
        rq: *const RawRq32,
    );
    fn u3c_tern_tl2_bcsr_4x16_neon(
        lut: *const i8,
        row_shift: *const u8,
        w_idx: *const u8,
        w_sgn: *const u8,
        sgn_cnt: *const u16,
        blk_off: *const u16,
        row_ptr: *const u32,
        out: *mut i8,
        m: u32,
        n: u32,
        g: u32,
        rq: *const RawRq32,
    );
    fn u4a_shiftconv_s8_neon(
        in_center: *const i8,
        shift_off: *const i32,
        out: *mut i8,
        h: u32,
        w: u32,
        c: u32,
        stride: u32,
        in_w: u32,
    );
    fn u4d_dw3x3_w5_s16_neon(
        in_pad: *const i8,
        w_pack: *const i8,
        out: *mut i8,
        h: u32,
        w: u32,
        c: u32,
        in_w: u32,
        rq16: *const RawRq16,
    );
    fn u5a_moe_router_s8_neon(
        feat: *const i8,
        w: *const i8,
        bias: *const i32,
        logits: *mut i32,
        out_top2: *mut u32,
        d: u32,
        k_exp: u32,
        prev_expert: i32,
        hyst_margin: i32,
    );
    fn u5b_gyro_warp_tile_sad_neon(
        prev_y: *const u8,
        curr_y: *const u8,
        tile_aff: *const i32,
        tile_sad: *mut u32,
        dirty: *mut u8,
        h: u32,
        w: u32,
        sad_thresh: u32,
    );
    fn u5c_ycc422_down4_s8_neon(
        src_ycc: *const u8,
        out_s8: *mut i8,
        out_h: u32,
        out_w: u32,
        src_row_stride: u32,
    );
}

#[inline]
unsafe fn invoke_aapcs(
    bit: u32,
    kernel: &'static str,
    f: *const u8,
    xs: &[u32],
) -> Result<(), Gr4NeonError> {
    let mut buf = [0_u32; 16];
    buf[..xs.len()].copy_from_slice(xs);
    // SAFETY: Caller verified `f` is a valid AAPCS-VFP leaf function expecting `xs`
    // (all integer/pointer 32-bit arguments, <= 16 words) and all pointed buffers are valid.
    let mask = unsafe { gr4_aapcs_check_call16(f, buf.as_ptr()) };
    AAPCS_CALLS.fetch_add(1, Ordering::Relaxed);
    AAPCS_MASK.fetch_or(1_u32 << bit, Ordering::Relaxed);
    if mask != 0 {
        Err(Gr4NeonError::AapcsClobber { kernel, mask })
    } else {
        Ok(())
    }
}

#[inline]
unsafe fn invoke_arg1<T>(
    bit: u32,
    kernel: &'static str,
    f: unsafe extern "C" fn(*const u8),
    arg: &T,
) -> Result<(), Gr4NeonError> {
    let p = (arg as *const T).cast::<u8>();
    if AAPCS_GUARD.load(Ordering::Relaxed) {
        // SAFETY: Caller validated `arg` and all referenced buffers for `f`.
        unsafe { invoke_aapcs(bit, kernel, f as *const u8, &[p as u32]) }
    } else {
        // SAFETY: Caller validated `arg` and all referenced buffers for `f`.
        unsafe { f(p) };
        Ok(())
    }
}

pub(super) struct K1Call<'a> {
    pub a: &'a [u8],
    pub w_pack: &'a [u8],
    pub out: &'a mut [u8],
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub a_stride: usize,
    pub rq: Option<Rq32Bytes<'a>>,
}

pub(super) fn call_k1a(c: K1Call<'_>) -> Result<(), Gr4NeonError> {
    require(c.m >= 2 && c.m.is_multiple_of(2), "k1a m")?;
    require(c.n >= 4 && c.n.is_multiple_of(4), "k1a n")?;
    require(c.k >= 16 && c.k.is_multiple_of(16), "k1a k")?;
    let a_need = check_add(check_mul(c.m - 1, c.a_stride, "k1a a")?, c.k, "k1a a")?;
    check_len("a", c.a.len(), a_need)?;
    check_len("w_pack", c.w_pack.len(), check_mul(c.n, c.k, "k1a w")?)?;
    let out_elem = if c.rq.is_some() { 1 } else { 4 };
    check_len(
        "out",
        c.out.len(),
        check_mul(check_mul(c.m, c.n, "k1a out")?, out_elem, "k1a out")?,
    )?;
    if c.rq.is_none() {
        check_align(c.out.as_ptr(), 4)?;
    }
    let raw_rq = match c.rq {
        Some(rq) => Some(rq.to_raw(c.n)?),
        None => None,
    };
    let rq_ptr = raw_rq
        .as_ref()
        .map_or(core::ptr::null(), |r| r as *const RawRq32);
    let args = K1Args {
        a: c.a.as_ptr().cast::<i8>(),
        w_pack: c.w_pack.as_ptr().cast::<i8>(),
        out: c.out.as_mut_ptr(),
        m: to_u32(c.m, "k1a m")?,
        n: to_u32(c.n, "k1a n")?,
        k: to_u32(c.k, "k1a k")?,
        a_stride: to_u32(c.a_stride, "k1a stride")?,
        rq: rq_ptr,
    };
    // SAFETY: Lengths, alignments, and tile multiples validated above; `out` is uniquely borrowed.
    unsafe { invoke_arg1(0, "k1a_pw_q7x8_2x4_neon", k1a_pw_q7x8_2x4_neon, &args) }
}

pub(super) struct K2Call<'a> {
    pub in_pad: &'a [u8],
    pub w_pack: &'a [u8],
    pub out: &'a mut [u8],
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub in_w: usize,
    pub rq: Rq32Bytes<'a>,
}

pub(super) fn call_k2(
    kind: u8, // 0 = k2a_s1, 1 = k2a_s2, 2 = k2b_5x5
    c: K2Call<'_>,
) -> Result<(), Gr4NeonError> {
    require(c.h >= 1 && c.w >= 1, "k2 hw")?;
    require(c.c >= 8 && c.c.is_multiple_of(8), "k2 c")?;
    let (ksize, stride, need_even_w, bit, name, func): (
        usize,
        usize,
        bool,
        u32,
        &'static str,
        unsafe extern "C" fn(*const u8),
    ) = match kind {
        0 => (3, 1, true, 1, "k2a_dw3x3_s8_s1_neon", k2a_dw3x3_s8_s1_neon),
        1 => (3, 2, false, 2, "k2a_dw3x3_s8_s2_neon", k2a_dw3x3_s8_s2_neon),
        _ => (5, 1, true, 3, "k2b_dw5x5_s8_s1_neon", k2b_dw5x5_s8_s1_neon),
    };
    if need_even_w {
        require(c.w >= 2 && c.w.is_multiple_of(2), "k2 w even")?;
    }
    let min_iw = check_add(check_mul(c.w - 1, stride, "k2 iw")?, ksize, "k2 iw")?;
    let min_ih = check_add(check_mul(c.h - 1, stride, "k2 ih")?, ksize, "k2 ih")?;
    require(c.in_w >= min_iw, "k2 in_w")?;
    check_len(
        "in_pad",
        c.in_pad.len(),
        check_mul(check_mul(min_ih, c.in_w, "k2 in")?, c.c, "k2 in")?,
    )?;
    check_len(
        "w_pack",
        c.w_pack.len(),
        check_mul(c.c, ksize * ksize, "k2 w")?,
    )?;
    check_len(
        "out",
        c.out.len(),
        check_mul(check_mul(c.h, c.w, "k2 out")?, c.c, "k2 out")?,
    )?;
    let raw_rq = c.rq.to_raw(c.c)?;
    let args = K2Args {
        in_pad: c.in_pad.as_ptr().cast::<i8>(),
        w_pack: c.w_pack.as_ptr().cast::<i8>(),
        out: c.out.as_mut_ptr().cast::<i8>(),
        h: to_u32(c.h, "k2 h")?,
        w: to_u32(c.w, "k2 w")?,
        c: to_u32(c.c, "k2 c")?,
        in_w: to_u32(c.in_w, "k2 in_w")?,
        rq: &raw_rq,
    };
    // SAFETY: Padded bounds, alignments, and tile multiples validated above.
    unsafe { invoke_arg1(bit, name, func, &args) }
}

pub(super) struct WinoInCall<'a> {
    pub in_pad: &'a [u8],
    pub v_out: &'a mut [u8],
    pub h: usize,
    pub w: usize,
    pub cin: usize,
}

pub(super) fn call_k3_wino_in(c: WinoInCall<'_>) -> Result<(), Gr4NeonError> {
    require(c.h >= 2 && c.h.is_multiple_of(2), "wino_in h")?;
    require(c.w >= 2 && c.w.is_multiple_of(2), "wino_in w")?;
    require(c.cin >= 8 && c.cin.is_multiple_of(8), "wino_in cin")?;
    let in_need = check_mul(
        check_mul(
            check_add(c.h, 2, "wino h")?,
            check_add(c.w, 2, "wino w")?,
            "wino in",
        )?,
        c.cin,
        "wino in",
    )?;
    check_len("in_pad", c.in_pad.len(), in_need)?;
    let tiles = check_mul(c.h / 2, c.w / 2, "wino t")?;
    let ps = check_mul(tiles, c.cin, "wino ps")?;
    check_len("v_out", c.v_out.len(), check_mul(ps, 16, "wino v")?)?;
    let args = WinoInArgs {
        in_pad: c.in_pad.as_ptr().cast::<i8>(),
        v_out: c.v_out.as_mut_ptr(),
        h: to_u32(c.h, "wino h")?,
        w: to_u32(c.w, "wino w")?,
        cin: to_u32(c.cin, "wino cin")?,
        plane_stride: to_u32(ps, "wino ps")?,
        quant_s8: 1,
    };
    // SAFETY: Padded input, output plane stride, and tile multiples validated above.
    unsafe { invoke_arg1(4, "k3_wino_in_neon", k3_wino_in_neon, &args) }
}

pub(super) struct WinoOutCall<'a> {
    pub m_in: &'a [u8],
    pub out: &'a mut [u8],
    pub h: usize,
    pub w: usize,
    pub cout: usize,
    pub shift: i32,
    pub rq: Rq32Bytes<'a>,
}

pub(super) fn call_k3_wino_out(c: WinoOutCall<'_>) -> Result<(), Gr4NeonError> {
    require(c.h >= 2 && c.h.is_multiple_of(2), "wino_out h")?;
    require(c.w >= 2 && c.w.is_multiple_of(2), "wino_out w")?;
    require(c.cout >= 4 && c.cout.is_multiple_of(4), "wino_out cout")?;
    check_align(c.m_in.as_ptr(), 4)?;
    let tiles = check_mul(c.h / 2, c.w / 2, "wino t")?;
    let ps = check_mul(check_mul(tiles, c.cout, "wino ps")?, 4, "wino ps")?;
    check_len("m_in", c.m_in.len(), check_mul(ps, 16, "wino m")?)?;
    check_len(
        "out",
        c.out.len(),
        check_mul(check_mul(c.h, c.w, "wino out")?, c.cout, "wino out")?,
    )?;
    let raw_rq = c.rq.to_raw(c.cout)?;
    let args = WinoOutArgs {
        m_in: c.m_in.as_ptr().cast::<i32>(),
        out: c.out.as_mut_ptr().cast::<i8>(),
        h: to_u32(c.h, "wino h")?,
        w: to_u32(c.w, "wino w")?,
        cout: to_u32(c.cout, "wino cout")?,
        plane_stride: to_u32(ps, "wino ps")?,
        shift: c.shift,
        rq: &raw_rq,
    };
    // SAFETY: Buffer lengths, alignments, and tile multiples validated above.
    unsafe { invoke_arg1(5, "k3_wino_out_neon", k3_wino_out_neon, &args) }
}

pub(super) struct K4Call<'a> {
    pub a: &'a [u8],
    pub w_pack: &'a [u8],
    pub lut16: Option<&'a [u8]>,
    pub out: &'a mut [u8],
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub rq: Rq32Bytes<'a>,
}

pub(super) fn call_k4(c: K4Call<'_>) -> Result<(), Gr4NeonError> {
    require(c.m >= 4 && c.m.is_multiple_of(4), "k4 m")?;
    require(c.n >= 2 && c.n.is_multiple_of(2), "k4 n")?;
    require(c.k >= 8 && c.k.is_multiple_of(8), "k4 k")?;
    check_len("a", c.a.len(), check_mul(c.m, c.k, "k4 a")?)?;
    check_len("w_pack", c.w_pack.len(), check_mul(c.n / 2, c.k, "k4 w")?)?;
    check_len("out", c.out.len(), check_mul(c.m, c.n, "k4 out")?)?;
    let lut_ptr = match c.lut16 {
        Some(l) => {
            check_len("lut16", l.len(), 16)?;
            l.as_ptr().cast::<i8>()
        }
        None => core::ptr::null(),
    };
    let raw_rq = c.rq.to_raw(c.n)?;
    let args = K4Args {
        a: c.a.as_ptr().cast::<i8>(),
        w_pack: c.w_pack.as_ptr(),
        lut16: lut_ptr,
        out: c.out.as_mut_ptr().cast::<i8>(),
        m: to_u32(c.m, "k4 m")?,
        n: to_u32(c.n, "k4 n")?,
        k: to_u32(c.k, "k4 k")?,
        rq: &raw_rq,
    };
    if c.lut16.is_some() {
        // SAFETY: Lengths, alignments, and tile multiples validated above.
        unsafe {
            invoke_arg1(
                6,
                "k4b_w4a8_vtbl_dequant_4x2_neon",
                k4b_w4a8_vtbl_dequant_4x2_neon,
                &args,
            )
        }
    } else {
        // SAFETY: Lengths, alignments, and tile multiples validated above.
        unsafe {
            invoke_arg1(
                7,
                "k4c_w4a8_unpack_4x2_neon",
                k4c_w4a8_unpack_4x2_neon,
                &args,
            )
        }
    }
}

pub(super) fn call_k5b_lut(
    a_pad: &[u8],
    lut_out: &mut [u8],
    shifts: &mut [u8],
    m: usize,
    g: usize,
) -> Result<(), Gr4NeonError> {
    require(m >= 1 && g >= 1, "k5b_lut mg")?;
    let mg = check_mul(m, g, "k5b mg")?;
    check_len("a_pad", a_pad.len(), check_mul(mg, 3, "k5b a")?)?;
    check_len("lut_out", lut_out.len(), check_mul(mg, 16, "k5b lut")?)?;
    check_len("shifts", shifts.len(), m)?;
    let args = K5bLutArgs {
        a_pad: a_pad.as_ptr().cast::<i8>(),
        lut_out: lut_out.as_mut_ptr().cast::<i8>(),
        shifts: shifts.as_mut_ptr(),
        m: to_u32(m, "k5b m")?,
        g: to_u32(g, "k5b g")?,
    };
    // SAFETY: Buffer lengths and non-zero dimensions validated above.
    unsafe { invoke_arg1(8, "k5b_tl2_lut_build_neon", k5b_tl2_lut_build_neon, &args) }
}

pub(super) struct K7cCall<'a> {
    pub lut: &'a [u8],
    pub shifts: &'a [u8],
    pub w_idx: &'a [u8],
    pub w_sgn: &'a [u8],
    pub sgn_cnt: &'a [u8],
    pub blk_off: &'a [u8],
    pub out: &'a mut [u8],
    pub m: usize,
    pub n: usize,
    pub g: usize,
    pub n_blk: usize,
    pub rq: Rq32Bytes<'a>,
}

pub(super) fn call_k7c(c: K7cCall<'_>) -> Result<(), Gr4NeonError> {
    require(c.m >= 4 && c.m.is_multiple_of(4), "k7c m")?;
    require(c.n >= 16 && c.n.is_multiple_of(16), "k7c n")?;
    require(c.g >= 1, "k7c g")?;
    let row_bytes = check_mul(c.g, 16, "k7c row")?;
    check_len("lut", c.lut.len(), check_mul(c.m, row_bytes, "k7c lut")?)?;
    check_len("shifts", c.shifts.len(), c.m)?;
    let panels = c.n / 16;
    let total_blk = check_mul(panels, c.n_blk, "k7c blk")?;
    check_len("w_idx", c.w_idx.len(), check_mul(total_blk, 32, "k7c wi")?)?;
    check_len("w_sgn", c.w_sgn.len(), check_mul(total_blk, 8, "k7c ws")?)?;
    check_len("sgn_cnt", c.sgn_cnt.len(), check_mul(c.n, 2, "k7c sc")?)?;
    check_len(
        "blk_off",
        c.blk_off.len(),
        check_mul(total_blk, 2, "k7c bo")?,
    )?;
    check_align(c.sgn_cnt.as_ptr(), 2)?;
    check_align(c.blk_off.as_ptr(), 2)?;
    for i in 0..total_blk {
        let off = usize::from(read_u16_le(c.blk_off, i * 2));
        if !off.is_multiple_of(16) || off.saturating_add(64) > row_bytes {
            return Err(Gr4NeonError::InvalidBcsr("k7c blk_off out of bounds"));
        }
    }
    check_len("out", c.out.len(), check_mul(c.m, c.n, "k7c out")?)?;
    let raw_rq = c.rq.to_raw(c.n)?;
    let args = K5bGemmArgs {
        lut: c.lut.as_ptr().cast::<i8>(),
        shifts: c.shifts.as_ptr(),
        w_idx: c.w_idx.as_ptr(),
        w_sgn: c.w_sgn.as_ptr(),
        sgn_cnt: c.sgn_cnt.as_ptr().cast::<u16>(),
        out: c.out.as_mut_ptr().cast::<i8>(),
        m: to_u32(c.m, "k7c m")?,
        n: to_u32(c.n, "k7c n")?,
        g: to_u32(c.g, "k7c g")?,
        rq: &raw_rq,
        blk_off: c.blk_off.as_ptr().cast::<u16>(),
        n_blk: to_u32(c.n_blk, "k7c n_blk")?,
    };
    // SAFETY: All lengths, alignments, tile multiples, and `blk_off` entries validated above.
    unsafe {
        invoke_arg1(
            9,
            "k7c_tern_tl2_blk50_4x16_neon",
            k7c_tern_tl2_blk50_4x16_neon,
            &args,
        )
    }
}

pub(super) struct K7aCall<'a> {
    pub a: &'a [u8],
    pub w_nz: &'a [u8],
    pub blk_off: &'a [u8],
    pub out: &'a mut [u8],
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub n_blk: usize,
    pub rq: Rq32Bytes<'a>,
}

pub(super) fn call_k7a(c: K7aCall<'_>) -> Result<(), Gr4NeonError> {
    require(c.m >= 2 && c.m.is_multiple_of(2), "k7a m")?;
    require(c.n >= 4 && c.n.is_multiple_of(4), "k7a n")?;
    require(c.k >= 16 && c.n_blk >= 1, "k7a k/n_blk")?;
    check_len("a", c.a.len(), check_mul(c.m, c.k, "k7a a")?)?;
    let total_blk = check_mul(c.n / 4, c.n_blk, "k7a blk")?;
    check_len("w_nz", c.w_nz.len(), check_mul(total_blk, 64, "k7a w")?)?;
    check_len(
        "blk_off",
        c.blk_off.len(),
        check_mul(total_blk, 2, "k7a bo")?,
    )?;
    check_align(c.blk_off.as_ptr(), 2)?;
    for i in 0..total_blk {
        let off = usize::from(read_u16_le(c.blk_off, i * 2));
        if off.saturating_add(16) > c.k {
            return Err(Gr4NeonError::InvalidBcsr("k7a blk_off out of bounds"));
        }
    }
    check_len("out", c.out.len(), check_mul(c.m, c.n, "k7a out")?)?;
    let raw_rq = c.rq.to_raw(c.n)?;
    let args = K7aArgs {
        a: c.a.as_ptr().cast::<i8>(),
        w_nz: c.w_nz.as_ptr().cast::<i8>(),
        meta: c.blk_off.as_ptr(),
        out: c.out.as_mut_ptr().cast::<i8>(),
        m: to_u32(c.m, "k7a m")?,
        n: to_u32(c.n, "k7a n")?,
        k: to_u32(c.k, "k7a k")?,
        n_blk: to_u32(c.n_blk, "k7a n_blk")?,
        rq: &raw_rq,
    };
    // SAFETY: All lengths, alignments, tile multiples, and `blk_off` entries validated above.
    unsafe {
        invoke_arg1(
            10,
            "k7a_pw_s8_blk50_2x4_neon",
            k7a_pw_s8_blk50_2x4_neon,
            &args,
        )
    }
}

pub(super) struct U0aCall<'a> {
    pub left: &'a [u8],
    pub right: &'a [u8],
    pub out_sad: &'a mut [u8],
    pub out_ssd: &'a mut [u8],
    pub len: usize,
    pub num_disp: usize,
}

pub(super) fn call_u0a(c: U0aCall<'_>) -> Result<(), Gr4NeonError> {
    require(c.len >= 1 && c.num_disp >= 1, "u0a dims")?;
    let r_elems = check_add(c.len, c.num_disp - 1, "u0a right")?;
    check_len("left", c.left.len(), check_mul(c.len, 2, "u0a l")?)?;
    check_len("right", c.right.len(), check_mul(r_elems, 2, "u0a r")?)?;
    check_len(
        "out_sad",
        c.out_sad.len(),
        check_mul(c.num_disp, 4, "u0a sad")?,
    )?;
    check_len(
        "out_ssd",
        c.out_ssd.len(),
        check_mul(c.num_disp, 8, "u0a ssd")?,
    )?;
    check_align(c.left.as_ptr(), 2)?;
    check_align(c.right.as_ptr(), 2)?;
    check_align(c.out_sad.as_ptr(), 4)?;
    check_align(c.out_ssd.as_ptr(), 8)?;
    let (l, r, sad, ssd) = (
        c.left.as_ptr().cast::<u16>(),
        c.right.as_ptr().cast::<u16>(),
        c.out_sad.as_mut_ptr().cast::<u32>(),
        c.out_ssd.as_mut_ptr().cast::<u64>(),
    );
    let (ln, nd) = (to_u32(c.len, "u0a len")?, to_u32(c.num_disp, "u0a nd")?);
    if AAPCS_GUARD.load(Ordering::Relaxed) {
        // SAFETY: Lengths and alignments validated above; outputs are disjoint.
        unsafe {
            invoke_aapcs(
                11,
                "u0a_costvol_1d_u16_u64_neon",
                u0a_costvol_1d_u16_u64_neon as *const u8,
                &[l as u32, r as u32, sad as u32, ssd as u32, ln, nd],
            )
        }
    } else {
        // SAFETY: Lengths and alignments validated above; outputs are disjoint.
        unsafe { u0a_costvol_1d_u16_u64_neon(l, r, sad, ssd, ln, nd) };
        Ok(())
    }
}

pub(super) struct U0bCall<'a> {
    pub lut: &'a [u8],
    pub shifts: &'a [u8],
    pub w_idx: &'a [u8],
    pub w_sgn: &'a [u8],
    pub sgn_cnt: &'a [u8],
    pub out: &'a mut [u8],
    pub m: usize,
    pub n: usize,
    pub g: usize,
    pub rq: Rq32Bytes<'a>,
}

pub(super) fn call_u0b(c: U0bCall<'_>) -> Result<(), Gr4NeonError> {
    require(c.m >= 4 && c.m.is_multiple_of(4), "u0b m")?;
    require(c.n >= 16 && c.n.is_multiple_of(16), "u0b n")?;
    require(c.g >= 1, "u0b g")?;
    check_len(
        "lut",
        c.lut.len(),
        check_mul(check_mul(c.m, c.g, "u0b")?, 16, "u0b")?,
    )?;
    check_len("shifts", c.shifts.len(), c.m)?;
    let pg = check_mul(c.n / 16, c.g, "u0b pg")?;
    check_len("w_idx", c.w_idx.len(), check_mul(pg, 8, "u0b wi")?)?;
    check_len("w_sgn", c.w_sgn.len(), check_mul(pg, 2, "u0b ws")?)?;
    check_len("sgn_cnt", c.sgn_cnt.len(), check_mul(c.n, 2, "u0b sc")?)?;
    check_align(c.sgn_cnt.as_ptr(), 2)?;
    check_len("out", c.out.len(), check_mul(c.m, c.n, "u0b out")?)?;
    let raw_rq = c.rq.to_raw(c.n)?;
    let (lut, sh, wi, ws, sc, out, rqp) = (
        c.lut.as_ptr().cast::<i8>(),
        c.shifts.as_ptr(),
        c.w_idx.as_ptr(),
        c.w_sgn.as_ptr(),
        c.sgn_cnt.as_ptr().cast::<u16>(),
        c.out.as_mut_ptr().cast::<i8>(),
        &raw_rq as *const RawRq32,
    );
    let (m, n, g) = (to_u32(c.m, "m")?, to_u32(c.n, "n")?, to_u32(c.g, "g")?);
    if AAPCS_GUARD.load(Ordering::Relaxed) {
        // SAFETY: Lengths, alignments, and tile multiples validated above.
        unsafe {
            invoke_aapcs(
                12,
                "u0b_tern_tl2_chunk_4x16_neon",
                u0b_tern_tl2_chunk_4x16_neon as *const u8,
                &[
                    lut as u32, sh as u32, wi as u32, ws as u32, sc as u32, out as u32, m, n, g,
                    rqp as u32,
                ],
            )
        }
    } else {
        // SAFETY: Lengths, alignments, and tile multiples validated above.
        unsafe { u0b_tern_tl2_chunk_4x16_neon(lut, sh, wi, ws, sc, out, m, n, g, rqp) };
        Ok(())
    }
}

pub(super) fn call_u1d(
    a: &[u8],
    lut: &mut [u8],
    shifts: &mut [u8],
    m: usize,
    g: usize,
) -> Result<(), Gr4NeonError> {
    require(m >= 1 && g >= 1, "u1d mg")?;
    let mg = check_mul(m, g, "u1d mg")?;
    check_len("a", a.len(), check_mul(mg, 4, "u1d a")?)?;
    check_len("lut", lut.len(), check_mul(mg, 8, "u1d lut")?)?;
    check_len("shifts", shifts.len(), m)?;
    let (ap, lp, sp) = (
        a.as_ptr().cast::<i8>(),
        lut.as_mut_ptr().cast::<i8>(),
        shifts.as_mut_ptr(),
    );
    let (mu, gu) = (to_u32(m, "m")?, to_u32(g, "g")?);
    if AAPCS_GUARD.load(Ordering::Relaxed) {
        // SAFETY: Lengths and non-zero dimensions validated above.
        unsafe {
            invoke_aapcs(
                13,
                "u1d_w1a8_lut4_build_neon",
                u1d_w1a8_lut4_build_neon as *const u8,
                &[ap as u32, lp as u32, sp as u32, mu, gu],
            )
        }
    } else {
        // SAFETY: Lengths and non-zero dimensions validated above.
        unsafe { u1d_w1a8_lut4_build_neon(ap, lp, sp, mu, gu) };
        Ok(())
    }
}

pub(super) struct U1eCall<'a> {
    pub lut: &'a [u8],
    pub shifts: &'a [u8],
    pub w_nib: &'a [u8],
    pub sgn_cnt: &'a [u8],
    pub out: &'a mut [u8],
    pub m: usize,
    pub n: usize,
    pub g: usize,
    pub rq: Rq32Bytes<'a>,
}

pub(super) fn call_u1e(c: U1eCall<'_>) -> Result<(), Gr4NeonError> {
    require(c.m >= 4 && c.m.is_multiple_of(4), "u1e m")?;
    require(c.n >= 16 && c.n.is_multiple_of(16), "u1e n")?;
    require(c.g >= 1, "u1e g")?;
    check_len(
        "lut",
        c.lut.len(),
        check_mul(check_mul(c.m, c.g, "u1e")?, 8, "u1e")?,
    )?;
    check_len("shifts", c.shifts.len(), c.m)?;
    check_len(
        "w_nib",
        c.w_nib.len(),
        check_mul(check_mul(c.n / 16, c.g, "u1e")?, 8, "u1e")?,
    )?;
    check_len("sgn_cnt", c.sgn_cnt.len(), check_mul(c.n, 2, "u1e sc")?)?;
    check_align(c.sgn_cnt.as_ptr(), 2)?;
    check_len("out", c.out.len(), check_mul(c.m, c.n, "u1e out")?)?;
    let raw_rq = c.rq.to_raw(c.n)?;
    let (lut, sh, wn, sc, out, rqp) = (
        c.lut.as_ptr().cast::<i8>(),
        c.shifts.as_ptr(),
        c.w_nib.as_ptr(),
        c.sgn_cnt.as_ptr().cast::<u16>(),
        c.out.as_mut_ptr().cast::<i8>(),
        &raw_rq as *const RawRq32,
    );
    let (m, n, g) = (to_u32(c.m, "m")?, to_u32(c.n, "n")?, to_u32(c.g, "g")?);
    if AAPCS_GUARD.load(Ordering::Relaxed) {
        // SAFETY: Lengths, alignments, and tile multiples validated above.
        unsafe {
            invoke_aapcs(
                14,
                "u1e_w1a8_lut4_4x16_neon",
                u1e_w1a8_lut4_4x16_neon as *const u8,
                &[
                    lut as u32, sh as u32, wn as u32, sc as u32, out as u32, m, n, g, rqp as u32,
                ],
            )
        }
    } else {
        // SAFETY: Lengths, alignments, and tile multiples validated above.
        unsafe { u1e_w1a8_lut4_4x16_neon(lut, sh, wn, sc, out, m, n, g, rqp) };
        Ok(())
    }
}

fn validate_bcsr_row_ptr(row_ptr: &[u8], panels: usize) -> Result<usize, Gr4NeonError> {
    check_len(
        "row_ptr",
        row_ptr.len(),
        check_mul(panels + 1, 4, "row_ptr")?,
    )?;
    check_align(row_ptr.as_ptr(), 4)?;
    let mut prev = read_u32_le(row_ptr, 0);
    if prev != 0 {
        return Err(Gr4NeonError::InvalidBcsr("row_ptr[0] must be 0"));
    }
    for p in 1..=panels {
        let cur = read_u32_le(row_ptr, p * 4);
        if cur < prev {
            return Err(Gr4NeonError::InvalidBcsr("row_ptr not monotonic"));
        }
        prev = cur;
    }
    Ok(prev as usize)
}

pub(super) struct U3bCall<'a> {
    pub a: &'a [u8],
    pub w_nz: &'a [u8],
    pub blk_off: &'a [u8],
    pub row_ptr: &'a [u8],
    pub out: &'a mut [u8],
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub rq: Rq32Bytes<'a>,
}

pub(super) fn call_u3b(c: U3bCall<'_>) -> Result<(), Gr4NeonError> {
    require(c.m >= 4 && c.m.is_multiple_of(4), "u3b m")?;
    require(c.n >= 2 && c.n.is_multiple_of(2), "u3b n")?;
    check_len("a", c.a.len(), check_mul(c.m, c.k, "u3b a")?)?;
    let nnz = validate_bcsr_row_ptr(c.row_ptr, c.n / 2)?;
    check_len("w_nz", c.w_nz.len(), check_mul(nnz, 16, "u3b w")?)?;
    check_len("blk_off", c.blk_off.len(), check_mul(nnz, 2, "u3b bo")?)?;
    check_align(c.blk_off.as_ptr(), 2)?;
    for i in 0..nnz {
        let off = usize::from(read_u16_le(c.blk_off, i * 2));
        if off.saturating_add(16) > c.k {
            return Err(Gr4NeonError::InvalidBcsr("u3b blk_off out of bounds"));
        }
    }
    check_len("out", c.out.len(), check_mul(c.m, c.n, "u3b out")?)?;
    let raw_rq = c.rq.to_raw(c.n)?;
    let (ap, wp, bo, rp, out, rqp) = (
        c.a.as_ptr().cast::<i8>(),
        c.w_nz.as_ptr(),
        c.blk_off.as_ptr().cast::<u16>(),
        c.row_ptr.as_ptr().cast::<u32>(),
        c.out.as_mut_ptr().cast::<i8>(),
        &raw_rq as *const RawRq32,
    );
    let (m, n, k) = (to_u32(c.m, "m")?, to_u32(c.n, "n")?, to_u32(c.k, "k")?);
    if AAPCS_GUARD.load(Ordering::Relaxed) {
        // SAFETY: Lengths, alignments, `row_ptr`, and `blk_off` validated above.
        unsafe {
            invoke_aapcs(
                15,
                "u3b_pw_w4a8_bcsr_4x2_neon",
                u3b_pw_w4a8_bcsr_4x2_neon as *const u8,
                &[
                    ap as u32, wp as u32, bo as u32, rp as u32, out as u32, m, n, k, rqp as u32,
                ],
            )
        }
    } else {
        // SAFETY: Lengths, alignments, `row_ptr`, and `blk_off` validated above.
        unsafe { u3b_pw_w4a8_bcsr_4x2_neon(ap, wp, bo, rp, out, m, n, k, rqp) };
        Ok(())
    }
}

pub(super) struct U3cCall<'a> {
    pub lut: &'a [u8],
    pub shifts: &'a [u8],
    pub w_idx: &'a [u8],
    pub w_sgn: &'a [u8],
    pub sgn_cnt: &'a [u8],
    pub blk_off: &'a [u8],
    pub row_ptr: &'a [u8],
    pub out: &'a mut [u8],
    pub m: usize,
    pub n: usize,
    pub g: usize,
    pub rq: Rq32Bytes<'a>,
}

pub(super) fn call_u3c(c: U3cCall<'_>) -> Result<(), Gr4NeonError> {
    require(c.m >= 4 && c.m.is_multiple_of(4), "u3c m")?;
    require(c.n >= 16 && c.n.is_multiple_of(16), "u3c n")?;
    let row_bytes = check_mul(c.g, 16, "u3c row")?;
    check_len("lut", c.lut.len(), check_mul(c.m, row_bytes, "u3c lut")?)?;
    check_len("shifts", c.shifts.len(), c.m)?;
    let nnz = validate_bcsr_row_ptr(c.row_ptr, c.n / 16)?;
    check_len("w_idx", c.w_idx.len(), check_mul(nnz, 32, "u3c wi")?)?;
    check_len("w_sgn", c.w_sgn.len(), check_mul(nnz, 8, "u3c ws")?)?;
    check_len("sgn_cnt", c.sgn_cnt.len(), check_mul(c.n, 2, "u3c sc")?)?;
    check_len("blk_off", c.blk_off.len(), check_mul(nnz, 2, "u3c bo")?)?;
    check_align(c.sgn_cnt.as_ptr(), 2)?;
    check_align(c.blk_off.as_ptr(), 2)?;
    for i in 0..nnz {
        let off = usize::from(read_u16_le(c.blk_off, i * 2));
        if !off.is_multiple_of(16) || off.saturating_add(64) > row_bytes {
            return Err(Gr4NeonError::InvalidBcsr("u3c blk_off out of bounds"));
        }
    }
    check_len("out", c.out.len(), check_mul(c.m, c.n, "u3c out")?)?;
    let raw_rq = c.rq.to_raw(c.n)?;
    let (lut, sh, wi, ws, sc, bo, rp, out, rqp) = (
        c.lut.as_ptr().cast::<i8>(),
        c.shifts.as_ptr(),
        c.w_idx.as_ptr(),
        c.w_sgn.as_ptr(),
        c.sgn_cnt.as_ptr().cast::<u16>(),
        c.blk_off.as_ptr().cast::<u16>(),
        c.row_ptr.as_ptr().cast::<u32>(),
        c.out.as_mut_ptr().cast::<i8>(),
        &raw_rq as *const RawRq32,
    );
    let (m, n, g) = (to_u32(c.m, "m")?, to_u32(c.n, "n")?, to_u32(c.g, "g")?);
    if AAPCS_GUARD.load(Ordering::Relaxed) {
        // SAFETY: Lengths, alignments, `row_ptr`, and `blk_off` validated above.
        unsafe {
            invoke_aapcs(
                16,
                "u3c_tern_tl2_bcsr_4x16_neon",
                u3c_tern_tl2_bcsr_4x16_neon as *const u8,
                &[
                    lut as u32, sh as u32, wi as u32, ws as u32, sc as u32, bo as u32, rp as u32,
                    out as u32, m, n, g, rqp as u32,
                ],
            )
        }
    } else {
        // SAFETY: Lengths, alignments, `row_ptr`, and `blk_off` validated above.
        unsafe { u3c_tern_tl2_bcsr_4x16_neon(lut, sh, wi, ws, sc, bo, rp, out, m, n, g, rqp) };
        Ok(())
    }
}

pub(super) struct U4aCall<'a> {
    pub in_pad: &'a [u8],
    pub center_offset: usize,
    pub shift_off: &'a [u8],
    pub out: &'a mut [u8],
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub stride: usize,
    pub in_w: usize,
}

pub(super) fn call_u4a(c: U4aCall<'_>) -> Result<(), Gr4NeonError> {
    require(c.h >= 1 && c.w >= 1, "u4a hw")?;
    require(c.c >= 8 && c.c.is_multiple_of(8), "u4a c")?;
    require(c.stride == 1 || c.stride == 2, "u4a stride")?;
    require(c.center_offset <= c.in_pad.len(), "u4a center")?;
    let groups = c.c / 8;
    check_len(
        "shift_off",
        c.shift_off.len(),
        check_mul(groups, 4, "u4a so")?,
    )?;
    check_align(c.shift_off.as_ptr(), 4)?;
    let in_rs = check_mul(c.in_w, c.c, "u4a rs")?;
    let max_y = check_mul(check_mul(c.h - 1, c.stride, "u4a y")?, in_rs, "u4a y")?;
    let max_x = check_mul(check_mul(c.w - 1, c.stride, "u4a x")?, c.c, "u4a x")?;
    let max_base = check_add(c.center_offset, check_add(max_y, max_x, "u4a b")?, "u4a b")?;
    let len_i64 = c.in_pad.len() as i64;
    let min_i64 = c.center_offset as i64;
    let max_i64 = max_base as i64;
    for g in 0..groups {
        let off = read_i32_le(c.shift_off, g * 4);
        if min_i64 + i64::from(off) < 0 || max_i64 + i64::from(off) + 8 > len_i64 {
            return Err(Gr4NeonError::InvalidShiftOffset { offset: off });
        }
    }
    check_len(
        "out",
        c.out.len(),
        check_mul(check_mul(c.h, c.w, "u4a out")?, c.c, "u4a out")?,
    )?;
    // SAFETY: `center_offset <= in_pad.len()` checked above; preserves provenance of `in_pad`.
    let ic = unsafe { c.in_pad.as_ptr().add(c.center_offset).cast::<i8>() };
    let so = c.shift_off.as_ptr().cast::<i32>();
    let out = c.out.as_mut_ptr().cast::<i8>();
    let (h, w, ch, st, iw) = (
        to_u32(c.h, "h")?,
        to_u32(c.w, "w")?,
        to_u32(c.c, "c")?,
        to_u32(c.stride, "s")?,
        to_u32(c.in_w, "iw")?,
    );
    if AAPCS_GUARD.load(Ordering::Relaxed) {
        // SAFETY: Every `[base + shift_off[g] .. +8]` lies strictly inside `in_pad`.
        unsafe {
            invoke_aapcs(
                17,
                "u4a_shiftconv_s8_neon",
                u4a_shiftconv_s8_neon as *const u8,
                &[ic as u32, so as u32, out as u32, h, w, ch, st, iw],
            )
        }
    } else {
        // SAFETY: Every `[base + shift_off[g] .. +8]` lies strictly inside `in_pad`.
        unsafe { u4a_shiftconv_s8_neon(ic, so, out, h, w, ch, st, iw) };
        Ok(())
    }
}

pub(super) struct U4dCall<'a> {
    pub in_pad: &'a [u8],
    pub w_pack: &'a [u8],
    pub out: &'a mut [u8],
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub in_w: usize,
    pub rq16: Rq16Bytes<'a>,
}

pub(super) fn call_u4d(c: U4dCall<'_>) -> Result<(), Gr4NeonError> {
    require(c.h >= 1 && c.w >= 2 && c.w.is_multiple_of(2), "u4d hw")?;
    require(c.c >= 8 && c.c.is_multiple_of(8), "u4d c")?;
    require(c.in_w >= check_add(c.w, 2, "u4d iw")?, "u4d in_w")?;
    check_len(
        "in_pad",
        c.in_pad.len(),
        check_mul(
            check_mul(check_add(c.h, 2, "u4d ih")?, c.in_w, "u4d")?,
            c.c,
            "u4d",
        )?,
    )?;
    check_len("w_pack", c.w_pack.len(), check_mul(c.c, 9, "u4d w")?)?;
    check_len(
        "out",
        c.out.len(),
        check_mul(check_mul(c.h, c.w, "u4d out")?, c.c, "u4d out")?,
    )?;
    let raw_rq = c.rq16.to_raw(c.c)?;
    let (ip, wp, out, rqp) = (
        c.in_pad.as_ptr().cast::<i8>(),
        c.w_pack.as_ptr().cast::<i8>(),
        c.out.as_mut_ptr().cast::<i8>(),
        &raw_rq as *const RawRq16,
    );
    let (h, w, ch, iw) = (
        to_u32(c.h, "h")?,
        to_u32(c.w, "w")?,
        to_u32(c.c, "c")?,
        to_u32(c.in_w, "iw")?,
    );
    if AAPCS_GUARD.load(Ordering::Relaxed) {
        // SAFETY: Lengths, alignments, and tile multiples validated above.
        unsafe {
            invoke_aapcs(
                18,
                "u4d_dw3x3_w5_s16_neon",
                u4d_dw3x3_w5_s16_neon as *const u8,
                &[ip as u32, wp as u32, out as u32, h, w, ch, iw, rqp as u32],
            )
        }
    } else {
        // SAFETY: Lengths, alignments, and tile multiples validated above.
        unsafe { u4d_dw3x3_w5_s16_neon(ip, wp, out, h, w, ch, iw, rqp) };
        Ok(())
    }
}

pub(super) struct U5aCall<'a> {
    pub feat: &'a [u8],
    pub w: &'a [u8],
    pub bias: &'a [u8],
    pub logits: &'a mut [u8],
    pub out_top2: &'a mut [u32; 2],
    pub d: usize,
    pub k_exp: usize,
    pub prev_expert: i32,
    pub hyst_margin: i32,
}

pub(super) fn call_u5a(c: U5aCall<'_>) -> Result<(), Gr4NeonError> {
    require(c.d >= 16 && c.d.is_multiple_of(16), "u5a d")?;
    require(c.k_exp >= 4 && c.k_exp.is_multiple_of(4), "u5a k_exp")?;
    check_len("feat", c.feat.len(), c.d)?;
    check_len("w", c.w.len(), check_mul(c.k_exp, c.d, "u5a w")?)?;
    check_len("bias", c.bias.len(), check_mul(c.k_exp, 4, "u5a b")?)?;
    check_len("logits", c.logits.len(), check_mul(c.k_exp, 4, "u5a l")?)?;
    check_align(c.bias.as_ptr(), 4)?;
    check_align(c.logits.as_ptr(), 4)?;
    let (fp, wp, bp, lp, tp) = (
        c.feat.as_ptr().cast::<i8>(),
        c.w.as_ptr().cast::<i8>(),
        c.bias.as_ptr().cast::<i32>(),
        c.logits.as_mut_ptr().cast::<i32>(),
        c.out_top2.as_mut_ptr(),
    );
    let (d, ke) = (to_u32(c.d, "d")?, to_u32(c.k_exp, "k_exp")?);
    if AAPCS_GUARD.load(Ordering::Relaxed) {
        // SAFETY: Lengths, alignments, and tile multiples validated above.
        unsafe {
            invoke_aapcs(
                19,
                "u5a_moe_router_s8_neon",
                u5a_moe_router_s8_neon as *const u8,
                &[
                    fp as u32,
                    wp as u32,
                    bp as u32,
                    lp as u32,
                    tp as u32,
                    d,
                    ke,
                    c.prev_expert as u32,
                    c.hyst_margin as u32,
                ],
            )
        }
    } else {
        // SAFETY: Lengths, alignments, and tile multiples validated above.
        unsafe { u5a_moe_router_s8_neon(fp, wp, bp, lp, tp, d, ke, c.prev_expert, c.hyst_margin) };
        Ok(())
    }
}

pub(super) struct U5bCall<'a> {
    pub prev_y: &'a [u8],
    pub curr_y: &'a [u8],
    pub tile_aff: &'a [i32],
    pub tile_sad: &'a mut [u32],
    pub dirty: &'a mut [u8],
    pub h: usize,
    pub w: usize,
    pub sad_thresh: u32,
}

pub(super) fn call_u5b(c: U5bCall<'_>) -> Result<(), Gr4NeonError> {
    require(
        c.h >= 8 && c.h.is_multiple_of(8) && c.h <= super::U5B_MAX_DIM,
        "u5b h",
    )?;
    require(
        c.w >= 8 && c.w.is_multiple_of(8) && c.w <= super::U5B_MAX_DIM,
        "u5b w",
    )?;
    let px = check_mul(c.h, c.w, "u5b px")?;
    let tiles = check_mul(c.h / 8, c.w / 8, "u5b tiles")?;
    check_len("prev_y", c.prev_y.len(), px)?;
    check_len("curr_y", c.curr_y.len(), px)?;
    check_len(
        "tile_aff",
        c.tile_aff.len(),
        check_mul(tiles, 6, "u5b aff")?,
    )?;
    check_len("tile_sad", c.tile_sad.len(), tiles)?;
    check_len("dirty", c.dirty.len(), tiles)?;
    let (py, cy, af, ts, dt) = (
        c.prev_y.as_ptr(),
        c.curr_y.as_ptr(),
        c.tile_aff.as_ptr(),
        c.tile_sad.as_mut_ptr(),
        c.dirty.as_mut_ptr(),
    );
    let (h, w) = (to_u32(c.h, "h")?, to_u32(c.w, "w")?);
    if AAPCS_GUARD.load(Ordering::Relaxed) {
        // SAFETY: Lengths, alignments, and `H, W <= 32760` validated above.
        unsafe {
            invoke_aapcs(
                20,
                "u5b_gyro_warp_tile_sad_neon",
                u5b_gyro_warp_tile_sad_neon as *const u8,
                &[
                    py as u32,
                    cy as u32,
                    af as u32,
                    ts as u32,
                    dt as u32,
                    h,
                    w,
                    c.sad_thresh,
                ],
            )
        }
    } else {
        // SAFETY: Lengths, alignments, and `H, W <= 32760` validated above.
        unsafe { u5b_gyro_warp_tile_sad_neon(py, cy, af, ts, dt, h, w, c.sad_thresh) };
        Ok(())
    }
}

pub(super) fn call_u5c(
    src_ycc: &[u8],
    out_s8: &mut [u8],
    out_h: usize,
    out_w: usize,
    src_row_stride: usize,
) -> Result<(), Gr4NeonError> {
    require(
        out_h >= 1 && out_w >= 8 && out_w.is_multiple_of(8),
        "u5c hw",
    )?;
    let row_need = check_mul(out_w, 8, "u5c row")?;
    require(src_row_stride >= row_need, "u5c stride")?;
    let src_need = check_add(
        check_mul(check_mul(out_h - 1, 4, "u5c y")?, src_row_stride, "u5c y")?,
        row_need,
        "u5c src",
    )?;
    check_len("src_ycc", src_ycc.len(), src_need)?;
    check_len("out_s8", out_s8.len(), check_mul(out_h, out_w, "u5c out")?)?;
    let (sp, op) = (src_ycc.as_ptr(), out_s8.as_mut_ptr().cast::<i8>());
    let (oh, ow, rs) = (
        to_u32(out_h, "oh")?,
        to_u32(out_w, "ow")?,
        to_u32(src_row_stride, "rs")?,
    );
    if AAPCS_GUARD.load(Ordering::Relaxed) {
        // SAFETY: Lengths, stride, and `out_w % 8 == 0` validated above.
        unsafe {
            invoke_aapcs(
                21,
                "u5c_ycc422_down4_s8_neon",
                u5c_ycc422_down4_s8_neon as *const u8,
                &[sp as u32, op as u32, oh, ow, rs],
            )
        }
    } else {
        // SAFETY: Lengths, stride, and `out_w % 8 == 0` validated above.
        unsafe { u5c_ycc422_down4_s8_neon(sp, op, oh, ow, rs) };
        Ok(())
    }
}
