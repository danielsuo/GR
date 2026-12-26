//! JSONL stdin/stdout harness for cross-checking `gr_sim_eval::afqw_features`
//! against `af/scripts/af_common.py::extract_afds_physics_batch`.

use std::io::{self, BufRead, Write};

use gr_af_core::PHASE_CORR_TAPS;
use gr_sim_eval::afqw_features::{
    extract_defocus_physics, extract_scene_physics, extract_split_pupil_physics, CameraFeatureGeom,
    DefocusFrameCausal, SceneCausalInput, SplitPupilFrameCausal, SplitPupilPrev, CDAF_DIM,
    NON_PHASE_SCALAR_DIM, PREV_SCALAR_DIM, ROI_LUMA_H, ROI_LUMA_W, SCALAR_DIM, SCENE_SCALAR_DIM,
    STRIP_ROWS, STRIP_W, ZONE_DIM,
};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct GeomIn {
    um_per_step: f64,
    backlash_steps: f64,
    pixel_pitch_um: f64,
    fallback_k_pd_um_per_px: f64,
    focal_length_mm: f64,
}

#[derive(Deserialize)]
struct PrevIn {
    scalar: Vec<f32>,
    taps49: Vec<f32>,
}

#[derive(Deserialize)]
struct DfdIn {
    cdaf: Vec<f32>,
    scalar_non_phase: Vec<f32>,
    roi_luma: Vec<u8>,
}

#[derive(Deserialize)]
struct SplitPupilIn {
    geom: GeomIn,
    defocus_scale_um: f64,
    left_sum: Vec<u32>,
    right_sum: Vec<u32>,
    left_clip: Vec<u32>,
    right_clip: Vec<u32>,
    strip_meta: Vec<u16>,
    taps49: Vec<f32>,
    zaf_valid_mask: u64,
    zones: Vec<f32>,
    cdaf: Vec<f32>,
    scalar26: Vec<f32>,
    prev1: Option<PrevIn>,
    prev2: Option<PrevIn>,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Req {
    SplitPupil(Box<SplitPupilIn>),
    Defocus {
        geom: GeomIn,
        defocus_scale_um: f64,
        frames: Vec<DfdIn>,
    },
    Scenenet {
        geom: GeomIn,
        defocus_scale_um: f64,
        ycc_128x96: Vec<u8>,
        scalar12: Vec<f32>,
    },
}

fn to_arr<T: Copy, const N: usize>(v: Vec<T>, name: &str) -> Result<[T; N], String> {
    let len = v.len();
    v.try_into()
        .map_err(|_| format!("{name}: expected {N}, got {len}"))
}

fn to_geom(g: GeomIn) -> CameraFeatureGeom {
    CameraFeatureGeom {
        um_per_step: g.um_per_step,
        backlash_steps: g.backlash_steps,
        pixel_pitch_um: g.pixel_pitch_um,
        fallback_k_pd_um_per_px: g.fallback_k_pd_um_per_px,
        infinity_pos_steps: 0,
        focal_length_mm: g.focal_length_mm,
    }
}

fn to_prev(p: PrevIn) -> Result<SplitPupilPrev, String> {
    Ok(SplitPupilPrev {
        scalar: to_arr::<f32, PREV_SCALAR_DIM>(p.scalar, "prev.scalar")?,
        taps49: to_arr::<f32, PHASE_CORR_TAPS>(p.taps49, "prev.taps49")?,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stdin = io::stdin();
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let req: Req = serde_json::from_str(&line)?;
        let val = match req {
            Req::SplitPupil(sp) => {
                let SplitPupilIn {
                    geom,
                    defocus_scale_um,
                    left_sum,
                    right_sum,
                    left_clip,
                    right_clip,
                    strip_meta,
                    taps49,
                    zaf_valid_mask,
                    zones,
                    cdaf,
                    scalar26,
                    prev1,
                    prev2,
                } = *sp;
                let cur = SplitPupilFrameCausal {
                    left_sum: to_arr::<u32, { STRIP_ROWS * STRIP_W }>(left_sum, "left_sum")?,
                    right_sum: to_arr::<u32, { STRIP_ROWS * STRIP_W }>(right_sum, "right_sum")?,
                    left_clip: to_arr::<u32, { STRIP_ROWS * 4 }>(left_clip, "left_clip")?,
                    right_clip: to_arr::<u32, { STRIP_ROWS * 4 }>(right_clip, "right_clip")?,
                    strip_meta: to_arr::<u16, 12>(strip_meta, "strip_meta")?,
                    taps49: to_arr::<f32, PHASE_CORR_TAPS>(taps49, "taps49")?,
                    zaf_valid_mask,
                    zones: to_arr::<f32, { 9 * ZONE_DIM }>(zones, "zones")?,
                    cdaf: to_arr::<f32, CDAF_DIM>(cdaf, "cdaf")?,
                    scalar26: to_arr::<f32, SCALAR_DIM>(scalar26, "scalar26")?,
                    has_phase: true,
                    best_defocus_um: 0.0,
                    best_conf: 0.0,
                    cmd_rel_pulse: 0.0,
                    motor_dir_f: 1.0,
                    timestamp_ms: 0.0,
                    mode_id: 9.0,
                    stack_n: 1,
                };
                let p1 = prev1.map(to_prev).transpose()?;
                let p2 = prev2.map(to_prev).transpose()?;
                let f = extract_split_pupil_physics(
                    &cur,
                    p1.as_ref(),
                    p2.as_ref(),
                    &to_geom(geom),
                    defocus_scale_um,
                )?;
                json!({
                    "x": f.x,
                    "img": f.img,
                    "cond": f.cond,
                    "anchor_mu_um": f.anchor_mu_um,
                    "anchor_sig_um": f.anchor_sig_um,
                    "nom_opt_um": f.nom_opt_um,
                })
            }
            Req::Defocus {
                geom,
                defocus_scale_um,
                frames,
            } => {
                let fs: Vec<DefocusFrameCausal> = frames
                    .into_iter()
                    .map(|d| {
                        Ok::<_, String>(DefocusFrameCausal {
                            cdaf: to_arr::<f32, CDAF_DIM>(d.cdaf, "cdaf")?,
                            scalar_non_phase: to_arr::<f32, NON_PHASE_SCALAR_DIM>(
                                d.scalar_non_phase,
                                "scalar_non_phase",
                            )?,
                            roi_luma: to_arr::<u8, { ROI_LUMA_W * ROI_LUMA_H }>(
                                d.roi_luma, "roi_luma",
                            )?,
                        })
                    })
                    .collect::<Result<_, _>>()?;
                let f = extract_defocus_physics(&fs, &to_geom(geom), defocus_scale_um)?;
                json!({
                    "x": f.x,
                    "img": f.img,
                    "cond": f.cond,
                    "anchor_mu_um": f.anchor_mu_um,
                    "anchor_sig_um": f.anchor_sig_um,
                    "nom_opt_um": f.nom_opt_um,
                })
            }
            Req::Scenenet {
                geom,
                defocus_scale_um,
                ycc_128x96,
                scalar12,
            } => {
                let inp = SceneCausalInput {
                    ycc_128x96: &ycc_128x96,
                    scalar12: to_arr::<f32, SCENE_SCALAR_DIM>(scalar12, "scalar12")?,
                };
                let f = extract_scene_physics(&inp, &to_geom(geom), defocus_scale_um)?;
                json!({
                    "x": f.x,
                    "img": f.img,
                    "cond": f.cond,
                    "anchor_mu_um": f.anchor_mu_um,
                    "anchor_sig_um": f.anchor_sig_um,
                    "nom_opt_um": f.nom_opt_um,
                })
            }
        };
        serde_json::to_writer(&mut out, &val)?;
        out.write_all(b"\n")?;
    }
    out.flush()?;
    Ok(())
}
