//! Zero-allocation, integer-only `#![no_std]` anchor-free decoder, NMS, and
//! head-over-upper-torso AF target priority selector for `PersonHead-Nano`.
//!
//! All coordinates and scores use deterministic fixed-point integers (`Q8` in
//! `128x96` letterbox pixels, `Q16` in `[0, 65535]` for normalized `[0, 1]`
//! coordinates and probabilities) so `x86_64` and `armv7` outputs are 100%
//! bit-identical including NMS tie-breaking.

use crate::person_head::{
    HeadOutputs, HEAD_CH, INPUT_H, INPUT_W, P2_H, P2_W, P3_H, P3_W, P4_H, P4_W,
};
use crate::preprocess::Letterbox;
use crate::weights::{EXP_LUT_Q10, SIGMOID_LUT_Q16};

pub const MAX_PRE_NMS: usize = 128;
pub const MAX_DETECTIONS_PER_CLASS: usize = 32;
pub const MAX_DETECTIONS: usize = MAX_DETECTIONS_PER_CLASS * 2;

/// Detected subject class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SubjectClass {
    Person = 0,
    Head = 1,
}

/// Reason/anchor plane for the selected AF target point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AfAnchorKind {
    /// Anchored on a detected head at `(cx, y0 + 0.45 * h)` (eye/brow plane).
    HeadEyePlane = 0,
    /// Fallback anchored on a detected person at `(cx, y0 + 0.25 * h)`
    /// (upper-torso/shoulder plane, avoiding arm-torso background gaps).
    PersonUpperTorso = 1,
}

/// Decoder & NMS thresholds in `Q16` (`0..=65535`, where `65535 == 1.0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeConfig {
    pub person_score_thr_q16: u16,
    pub head_score_thr_q16: u16,
    pub nms_iou_thr_q16: u16,
    pub max_per_class: usize,
}

impl DecodeConfig {
    /// Default operating thresholds calibrated on `gr_bench` `train+val` only
    /// (`train/thresholds.json`, 0 holdout scenes touched).
    pub const DEFAULT: Self = Self {
        person_score_thr_q16: 37_683, // 0.575
        head_score_thr_q16: 32_768,   // 0.500
        nms_iou_thr_q16: 32_768,      // 0.500
        max_per_class: MAX_DETECTIONS_PER_CLASS,
    };

    /// Convert a probability in `[0.0, 1.0]` to `Q16` (outside the hot loop).
    pub fn prob_to_q16(p: f32) -> u16 {
        let c = p.clamp(0.0, 1.0);
        (c * 65_535.0 + 0.5) as u16
    }
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// One decoded detection in normalized original-image `Q16` coordinates
/// (`[0, 65535]`) with deterministic `Q16` confidence `isqrt(p_cls * p_iou)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Detection {
    pub class: SubjectClass,
    pub score_q16: u16,
    pub cls_q16: u16,
    pub iou_q16: u16,
    pub x0_q16: u16,
    pub y0_q16: u16,
    pub x1_q16: u16,
    pub y1_q16: u16,
    pub stride: u8,
}

impl Detection {
    const EMPTY: Self = Self {
        class: SubjectClass::Person,
        score_q16: 0,
        cls_q16: 0,
        iou_q16: 0,
        x0_q16: 0,
        y0_q16: 0,
        x1_q16: 0,
        y1_q16: 0,
        stride: 4,
    };
}

/// Selected AF target priority point in normalized original-image `Q16`.
/// `None` from [`DecodeResult::af_target`] signals clean fallback to
/// geometric/near-subject AF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AfTarget {
    pub anchor: AfAnchorKind,
    pub x_q16: u16,
    pub y_q16: u16,
    pub score_q16: u16,
    pub priority_u32: u32,
    pub box_x0_q16: u16,
    pub box_y0_q16: u16,
    pub box_x1_q16: u16,
    pub box_y1_q16: u16,
}

/// Fixed-capacity detection output (zero heap allocation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeResult {
    items: [Detection; MAX_DETECTIONS],
    len: usize,
    pub af_target: Option<AfTarget>,
}

impl DecodeResult {
    pub fn detections(&self) -> &[Detection] {
        &self.items[..self.len]
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[derive(Clone, Copy)]
struct Cand {
    det: Detection,
    cell_id: u16,
}

impl Cand {
    const EMPTY: Self = Self {
        det: Detection::EMPTY,
        cell_id: 0,
    };
}

#[inline]
fn cand_better(a: &Cand, b: &Cand) -> bool {
    (a.det.score_q16, core::cmp::Reverse(a.cell_id))
        > (b.det.score_q16, core::cmp::Reverse(b.cell_id))
}

#[inline]
fn insert_topk(buf: &mut [Cand; MAX_PRE_NMS], len: &mut usize, cand: Cand) {
    if *len == MAX_PRE_NMS && !cand_better(&cand, &buf[MAX_PRE_NMS - 1]) {
        return;
    }
    let mut pos = if *len < MAX_PRE_NMS {
        let p = *len;
        *len += 1;
        p
    } else {
        MAX_PRE_NMS - 1
    };
    while pos > 0 && cand_better(&cand, &buf[pos - 1]) {
        buf[pos] = buf[pos - 1];
        pos -= 1;
    }
    buf[pos] = cand;
}

/// Exact integer check for `IoU(a, b) > thr_q16 / 65535` (zero overflow).
#[inline]
pub fn iou_exceeds_q16(a: &Detection, b: &Detection, thr_q16: u16) -> bool {
    let ix0 = a.x0_q16.max(b.x0_q16);
    let iy0 = a.y0_q16.max(b.y0_q16);
    let ix1 = a.x1_q16.min(b.x1_q16);
    let iy1 = a.y1_q16.min(b.y1_q16);
    if ix1 <= ix0 || iy1 <= iy0 {
        return false;
    }
    let inter = u64::from(ix1 - ix0) * u64::from(iy1 - iy0);
    let aa = u64::from(a.x1_q16 - a.x0_q16) * u64::from(a.y1_q16 - a.y0_q16);
    let ab = u64::from(b.x1_q16 - b.x0_q16) * u64::from(b.y1_q16 - b.y0_q16);
    let union = aa + ab - inter;
    if union == 0 {
        return false;
    }
    // Max `union` is `2 * 65535^2 < 2^33`, so `union * 65535 < 2^49 << u64::MAX`.
    inter * 65_535 > u64::from(thr_q16) * union
}

fn decode_class(
    heads: &HeadOutputs,
    lb: Letterbox,
    class: SubjectClass,
    score_thr_q16: u16,
    nms_iou_thr_q16: u16,
    max_keep: usize,
    out: &mut [Detection],
) -> usize {
    let (c_idx, i_idx, r_off) = match class {
        SubjectClass::Person => (0, 2, 4),
        SubjectClass::Head => (1, 3, 8),
    };
    let mut cands = [Cand::EMPTY; MAX_PRE_NMS];
    let mut n_cand = 0_usize;
    let mut cell_id = 0_u16;
    let max_x_q8 = (INPUT_W as i32) << 8;
    let max_y_q8 = (INPUT_H as i32) << 8;
    // Exact pre-filter: `floor(sqrt(p)) >= t` iff `p >= t * t` for all `p, t >= 0`.
    let thr_sq = u32::from(score_thr_q16) * u32::from(score_thr_q16);

    let scales: [(&[i8], usize, usize, u8); 3] = [
        (&heads.p2, P2_H, P2_W, 4),
        (&heads.p3, P3_H, P3_W, 8),
        (&heads.p4, P4_H, P4_W, 16),
    ];

    for (map, gh, gw, stride) in scales {
        let s_i32 = i32::from(stride);
        // EXP_LUT_Q10 is Q6.10; multiplying by (stride / 4) yields exact Q8 pixels.
        let s_div4 = u32::from(stride / 4);
        for gy in 0..gh {
            let cy_q8 = ((gy as i32) * s_i32 + s_i32 / 2) << 8;
            for gx in 0..gw {
                let base = (gy * gw + gx) * HEAD_CH;
                let cls_q16 = SIGMOID_LUT_Q16[(i16::from(map[base + c_idx]) + 128) as usize];
                let iou_q16 = SIGMOID_LUT_Q16[(i16::from(map[base + i_idx]) + 128) as usize];
                let prod = u32::from(cls_q16) * u32::from(iou_q16);
                if prod >= thr_sq {
                    let score_q16 = prod.isqrt() as u16;
                    let cx_q8 = ((gx as i32) * s_i32 + s_i32 / 2) << 8;
                    let dl = (u32::from(EXP_LUT_Q10[(i16::from(map[base + r_off]) + 128) as usize])
                        * s_div4) as i32;
                    let dt =
                        (u32::from(EXP_LUT_Q10[(i16::from(map[base + r_off + 1]) + 128) as usize])
                            * s_div4) as i32;
                    let dr =
                        (u32::from(EXP_LUT_Q10[(i16::from(map[base + r_off + 2]) + 128) as usize])
                            * s_div4) as i32;
                    let db =
                        (u32::from(EXP_LUT_Q10[(i16::from(map[base + r_off + 3]) + 128) as usize])
                            * s_div4) as i32;

                    let x0_q16 = lb.unmap_x_q16((cx_q8 - dl).clamp(0, max_x_q8) as u16);
                    let y0_q16 = lb.unmap_y_q16((cy_q8 - dt).clamp(0, max_y_q8) as u16);
                    let x1_q16 = lb.unmap_x_q16((cx_q8 + dr).clamp(0, max_x_q8) as u16);
                    let y1_q16 = lb.unmap_y_q16((cy_q8 + db).clamp(0, max_y_q8) as u16);

                    if x1_q16 > x0_q16 && y1_q16 > y0_q16 {
                        insert_topk(
                            &mut cands,
                            &mut n_cand,
                            Cand {
                                det: Detection {
                                    class,
                                    score_q16,
                                    cls_q16,
                                    iou_q16,
                                    x0_q16,
                                    y0_q16,
                                    x1_q16,
                                    y1_q16,
                                    stride,
                                },
                                cell_id,
                            },
                        );
                    }
                }
                cell_id += 1;
            }
        }
    }

    let limit = max_keep.min(out.len());
    let mut kept = 0_usize;
    for cand in &cands[..n_cand] {
        if kept >= limit {
            break;
        }
        if out[..kept]
            .iter()
            .all(|prev| !iou_exceeds_q16(prev, &cand.det, nms_iou_thr_q16))
        {
            out[kept] = cand.det;
            kept += 1;
        }
    }
    kept
}

/// Compute deterministic integer priority for ranking candidates of the same
/// class: `score_q16 * (768 + center_bonus_0_256 + size_bonus_0_128) >> 10`.
/// Confidence dominates, with a mild preference for centered, larger subjects.
#[inline]
fn af_priority(d: &Detection) -> u32 {
    let cx = (u32::from(d.x0_q16) + u32::from(d.x1_q16)) / 2;
    let cy = (u32::from(d.y0_q16) + u32::from(d.y1_q16)) / 2;
    let dx = cx.abs_diff(32_768);
    let dy = cy.abs_diff(32_768);
    // Manhattan distance in [0, 65536] -> center_bonus in [0, 256].
    let dist = (dx + dy).min(65_536);
    let center_bonus = 256 - (dist >> 8);
    let w = u32::from(d.x1_q16 - d.x0_q16);
    let h = u32::from(d.y1_q16 - d.y0_q16);
    // sqrt(area) in [0, 65535] -> size_bonus in [0, 128] (saturates at 0.5 frame).
    let side = (u64::from(w) * u64::from(h)).isqrt() as u32;
    let size_bonus = (side >> 8).min(128);
    let weight = 768 + center_bonus + size_bonus;
    (u32::from(d.score_q16) * weight) >> 10
}

/// Select the single highest-priority AF target point, strictly preferring any
/// detected `Head` (anchored at `(cx, y0 + 0.45 * h)`) over `Person` (anchored
/// at `(cx, y0 + 0.25 * h)` upper torso). Returns `None` when no detection is
/// present so the caller falls back cleanly to geometric/near-subject AF.
pub fn select_af_target(detections: &[Detection]) -> Option<AfTarget> {
    let pick = |cls: SubjectClass| -> Option<(Detection, u32)> {
        let mut best: Option<(Detection, u32)> = None;
        for &d in detections {
            if d.class != cls || d.x1_q16 <= d.x0_q16 || d.y1_q16 <= d.y0_q16 {
                continue;
            }
            let pr = af_priority(&d);
            let replace = match best {
                None => true,
                Some((bd, bp)) => (pr, d.score_q16) > (bp, bd.score_q16),
            };
            if replace {
                best = Some((d, pr));
            }
        }
        best
    };

    if let Some((d, pr)) = pick(SubjectClass::Head) {
        let x = ((u32::from(d.x0_q16) + u32::from(d.x1_q16)) / 2) as u16;
        let h = u32::from(d.y1_q16 - d.y0_q16);
        let y = (u32::from(d.y0_q16) + (h * 45 + 50) / 100).min(65_535) as u16;
        return Some(AfTarget {
            anchor: AfAnchorKind::HeadEyePlane,
            x_q16: x,
            y_q16: y,
            score_q16: d.score_q16,
            priority_u32: pr,
            box_x0_q16: d.x0_q16,
            box_y0_q16: d.y0_q16,
            box_x1_q16: d.x1_q16,
            box_y1_q16: d.y1_q16,
        });
    }

    if let Some((d, pr)) = pick(SubjectClass::Person) {
        let x = ((u32::from(d.x0_q16) + u32::from(d.x1_q16)) / 2) as u16;
        let h = u32::from(d.y1_q16 - d.y0_q16);
        let y = (u32::from(d.y0_q16) + (h + 2) / 4).min(65_535) as u16;
        return Some(AfTarget {
            anchor: AfAnchorKind::PersonUpperTorso,
            x_q16: x,
            y_q16: y,
            score_q16: d.score_q16,
            priority_u32: pr,
            box_x0_q16: d.x0_q16,
            box_y0_q16: d.y0_q16,
            box_x1_q16: d.x1_q16,
            box_y1_q16: d.y1_q16,
        });
    }

    None
}

/// Decode `HeadOutputs` into NMS-filtered `Person` and `Head` detections plus
/// the prioritized AF target point.
#[inline(never)]
pub fn decode(heads: &HeadOutputs, lb: Letterbox, cfg: DecodeConfig) -> DecodeResult {
    let mut items = [Detection::EMPTY; MAX_DETECTIONS];
    let cap = cfg.max_per_class.min(MAX_DETECTIONS_PER_CLASS);
    let np = decode_class(
        heads,
        lb,
        SubjectClass::Person,
        cfg.person_score_thr_q16,
        cfg.nms_iou_thr_q16,
        cap,
        &mut items[..MAX_DETECTIONS_PER_CLASS],
    );
    let nh = decode_class(
        heads,
        lb,
        SubjectClass::Head,
        cfg.head_score_thr_q16,
        cfg.nms_iou_thr_q16,
        cap,
        &mut items[np..np + MAX_DETECTIONS_PER_CLASS],
    );
    let len = np + nh;
    let af_target = select_af_target(&items[..len]);
    DecodeResult {
        items,
        len,
        af_target,
    }
}
