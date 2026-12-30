//! Freestanding `#![no_std]` `armv7a-none-eabi` C-ABI shim for `TRACKER_RO_EXT`
//! (`0x5441_A000..0x5443_E000`, `147,456 B`).
//!
//! Compiled with `--no-default-features` on `gr-af-vision` (zero `std`, zero
//! `alloc`, zero `neon`, zero VFP/NEON instructions). Panics never spin in
//! `loop {}`: they jump directly to `gr4_cfw_tracker_panic_longjmp`, which
//! latches `b13`, restores `r0=self, r1=req, r4-r11, sp_svc, lr` from
//! `TrackJmpBuf`, and tail-calls unmodified stock `0x538E_8B7C`.

#![no_std]

use core::mem::{align_of, size_of, MaybeUninit};
use core::panic::PanicInfo;

use gr_af_vision::tracker::{
    AppearanceTemplate, BackendWork, ClassicalMaskBackend, FrameView, GyroSample, MaskEmbedOutput,
    MaskTrackBackend, PixelFormat, PointQ16, RectQ16, SubjectCandidate, SubjectTracker, TapRequest,
    TargetKind, TrackState, TrackerConfig, TrackerError, TrackerOptics, TrackerOutput,
    MAX_CANDIDATES,
};

/// Zero-blob `ClassicalMaskBackend` adapter: constructs a fresh stateless
/// `ClassicalMaskBackend::new()` (`person_head = None`, `mask_head = None`,
/// `roi_crop = None`) at each single-callsite trait method so fat LTO proves
/// both neural `Option`s are `None` and drops unreachable scalar `PersonHead` /
/// `MaskEmbedHead` code from `A7RTOS` (`PersonHead-Nano` runs on Core 3 NEON).
struct ZeroBlobBackend;

impl MaskTrackBackend for ZeroBlobBackend {
    #[inline(never)]
    fn detect_candidates(
        &mut self,
        frame: &FrameView<'_>,
        search_hint: Option<RectQ16>,
        out: &mut [SubjectCandidate; MAX_CANDIDATES],
    ) -> Result<(usize, BackendWork), TrackerError> {
        ClassicalMaskBackend::new().detect_candidates(frame, search_hint, out)
    }

    #[inline(never)]
    fn detect_candidates_for_tap(
        &mut self,
        frame: &FrameView<'_>,
        search_hint: Option<RectQ16>,
        out: &mut [SubjectCandidate; MAX_CANDIDATES],
    ) -> Result<(usize, BackendWork), TrackerError> {
        ClassicalMaskBackend::new().detect_candidates_for_tap(frame, search_hint, out)
    }

    #[inline(never)]
    fn extract_mask_and_embed(
        &mut self,
        frame: &FrameView<'_>,
        roi: RectQ16,
        kind: TargetKind,
        prior: Option<&AppearanceTemplate>,
        out: &mut MaskEmbedOutput,
    ) -> Result<BackendWork, TrackerError> {
        ClassicalMaskBackend::new().extract_mask_and_embed(frame, roi, kind, prior, out)
    }

    #[inline(never)]
    fn refine_roi(
        &mut self,
        frame: &FrameView<'_>,
        predicted_roi: RectQ16,
        template: &AppearanceTemplate,
    ) -> Result<(Option<(RectQ16, i16)>, BackendWork), TrackerError> {
        ClassicalMaskBackend::new().refine_roi(frame, predicted_roi, template)
    }

    fn sram_bytes(&self) -> u32 {
        ClassicalMaskBackend::new().sram_bytes()
    }
}

// Pin `AF_STATE_4K` slot budgets at compile time on 32-bit ARMv7.
const _: () = assert!(size_of::<SubjectTracker>() <= 1520);
const _: () = assert!(align_of::<SubjectTracker>() <= 16);
const _: () = assert!(size_of::<ClassicalMaskBackend<'static>>() <= 652);
const _: () = assert!(align_of::<ClassicalMaskBackend<'static>>() <= 16);
const _: () = assert!(size_of::<TrackerOutput>() <= 736);
const _: () = assert!(align_of::<TrackerOutput>() <= 16);

extern "C" {
    fn gr4_cfw_tracker_panic_longjmp() -> !;
}

#[panic_handler]
fn panic(_info: &PanicInfo<'_>) -> ! {
    // SAFETY: `TRACKER_RO_EXT` is invoked exclusively inside `gr4_cfw_p19_entry`
    // with an active `TrackJmpBuf` at `0x58FE_0EC0` (and traps via `udf #0` if not).
    unsafe { gr4_cfw_tracker_panic_longjmp() }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TrkCandC {
    pub x0_q16: u16,
    pub y0_q16: u16,
    pub x1_q16: u16,
    pub y1_q16: u16,
    pub score_q16: u16,
    pub kind: u8, // 0=Face, 1=Head, 2=Person
    pub reserved: u8,
}

#[repr(C)]
pub struct TrkReqC {
    pub luma: *const u8,
    pub luma_len: u32,
    pub width: u16,
    pub height: u16,
    pub stride: u16,
    pub tap_x_q16: u16,
    pub tap_y_q16: u16,
    pub n_cands: u16,
    pub dt_us: u32,
    pub cands: [TrkCandC; 8],
    pub out_x_q16: u16,
    pub out_y_q16: u16,
    pub out_state: u8,
    pub out_regime: u8,
    pub out_reserved: u16,
}

const _: () = assert!(size_of::<TrkCandC>() == 12);
const _: () = assert!(size_of::<TrkReqC>() == 128);

// Ricoh GR IV optics: 18.3 mm f/2.8, APS-C 23.5 x 15.7 mm, central 3x3 PDAF grid.
const GR4_OPTICS: TrackerOptics = TrackerOptics {
    focal_length_um: 18_300,
    sensor_w_um: 23_500,
    sensor_h_um: 15_700,
    aperture_x100: 280,
    pdaf_coverage_rect: Some(RectQ16 {
        x0_q16: 6_554,
        y0_q16: 6_554,
        x1_q16: 58_982,
        y1_q16: 58_982,
    }),
    pdaf_grid_rows: 3,
    pdaf_grid_cols: 3,
};

fn build_cands(req: &TrkReqC, out: &mut [SubjectCandidate; 8]) -> usize {
    let limit = usize::from(req.n_cands).min(8);
    let mut n = 0usize;
    let mut i = 0usize;
    while i < limit {
        let c = req.cands[i];
        if c.x0_q16 < c.x1_q16 && c.y0_q16 < c.y1_q16 {
            let kind = match c.kind {
                0 => TargetKind::Face,
                1 => TargetKind::Head,
                _ => TargetKind::Person,
            };
            let rect = RectQ16 {
                x0_q16: c.x0_q16,
                y0_q16: c.y0_q16,
                x1_q16: c.x1_q16,
                y1_q16: c.y1_q16,
            };
            out[n] = SubjectCandidate::new(kind, rect, c.score_q16);
            n += 1;
        }
        i += 1;
    }
    n
}

fn write_out(req: &mut TrkReqC, out_slot: &mut MaybeUninit<TrackerOutput>, res: TrackerOutput) {
    req.out_x_q16 = res.anchor.x_q16;
    req.out_y_q16 = res.anchor.y_q16;
    req.out_state = res.state as u8;
    req.out_regime = res.tap_regime as u8;
    out_slot.write(res);
}

#[no_mangle]
pub extern "C" fn gr4_trk_init(
    trk: &mut MaybeUninit<SubjectTracker>,
    backend: &mut MaybeUninit<ClassicalMaskBackend<'static>>,
) -> u32 {
    let Ok(t) = SubjectTracker::new(TrackerConfig::DEFAULT) else {
        return 1;
    };
    trk.write(t);
    backend.write(ClassicalMaskBackend::new());
    0
}

#[no_mangle]
pub extern "C" fn gr4_trk_select_tap(
    trk: &mut SubjectTracker,
    backend: &mut ClassicalMaskBackend<'static>,
    out_slot: &mut MaybeUninit<TrackerOutput>,
    req: &mut TrkReqC,
) -> u32 {
    if req.luma.is_null() || req.luma_len == 0 {
        return 1;
    }
    // SAFETY: Caller (`gr4_cfw_p19_on_pivot`) validates `luma` is non-null and
    // `[luma, luma + luma_len)` lies inside mapped cached DRAM/IMAGE1.
    let bytes = unsafe { core::slice::from_raw_parts(req.luma, req.luma_len as usize) };
    let Ok(frame) = FrameView::from_strided(
        bytes,
        usize::from(req.width),
        usize::from(req.height),
        usize::from(req.stride),
        PixelFormat::LumaU8,
    ) else {
        return 1;
    };
    let tap = TapRequest::point(PointQ16 {
        x_q16: req.tap_x_q16,
        y_q16: req.tap_y_q16,
    });
    let mut cands = [SubjectCandidate::EMPTY; 8];
    let n = build_cands(req, &mut cands);
    // ClassicalMaskBackend without attached neural blobs is stateless; binding
    // a fresh zero-blob instance lets fat LTO discard unreachable PersonHead /
    // MaskEmbedHead scalar paths (PersonHead-Nano runs on Core 3 Linux NEON).
    let _ = backend;
    let mut local_backend = ZeroBlobBackend;
    let res = if n > 0 {
        let slice = cands.get(..n).unwrap_or(&[]);
        trk.select_tap_with_candidates(&frame, tap, slice, &GR4_OPTICS, &mut local_backend)
    } else {
        trk.select_tap(&frame, tap, &GR4_OPTICS, &mut local_backend)
    };
    match res {
        Ok(o) => {
            write_out(req, out_slot, o);
            0
        }
        Err(_) => 1,
    }
}

#[no_mangle]
pub extern "C" fn gr4_trk_step(
    trk: &mut SubjectTracker,
    backend: &mut ClassicalMaskBackend<'static>,
    out_slot: &mut MaybeUninit<TrackerOutput>,
    req: &mut TrkReqC,
) -> u32 {
    if req.luma.is_null() || req.luma_len == 0 {
        return 1;
    }
    // SAFETY: Caller (`gr4_cfw_p19_on_pivot`) validates `[luma, luma + luma_len)`.
    let bytes = unsafe { core::slice::from_raw_parts(req.luma, req.luma_len as usize) };
    let Ok(frame) = FrameView::from_strided(
        bytes,
        usize::from(req.width),
        usize::from(req.height),
        usize::from(req.stride),
        PixelFormat::LumaU8,
    ) else {
        return 1;
    };
    let mut cands = [SubjectCandidate::EMPTY; 8];
    let n = build_cands(req, &mut cands);
    let slice = cands.get(..n).unwrap_or(&[]);
    let gyro = GyroSample::stationary(req.dt_us);
    let _ = backend;
    let mut local_backend = ZeroBlobBackend;
    match trk.step_with_candidates(&frame, slice, &GR4_OPTICS, gyro, &mut local_backend) {
        Ok(o) => {
            let ok = !matches!(o.state, TrackState::Lost);
            write_out(req, out_slot, o);
            if ok {
                0
            } else {
                2
            }
        }
        Err(_) => 1,
    }
}

#[no_mangle]
pub extern "C" fn gr4_trk_step_gyro(
    trk: &mut SubjectTracker,
    out_slot: &mut MaybeUninit<TrackerOutput>,
    req: &mut TrkReqC,
) -> u32 {
    let gyro = GyroSample::stationary(req.dt_us);
    match trk.step_gyro_only(&GR4_OPTICS, gyro) {
        Ok(o) => {
            write_out(req, out_slot, o);
            0
        }
        Err(_) => 1,
    }
}
