//! Fail-closed `train`/`val` RGB-D manifest scene loader (zero `holdout` reads)
//! and deterministic 8-scenario-family multi-frame trajectory builder.

use super::{ScenarioFamily, ScenarioSubcase, SceneSource, ShootingMode, WholeSystemError};
use gr_af_core::{CameraProfile, MotorDir};
use gr_sim_camera::whole_system::{
    clamp_roi_xyxy, CarryMotionSpec, ObstacleSpec, PowerMode, RaiseMotionSpec, ReframeSpec,
    SubjectExtensionSpec, TextureOverride, TexturePatch16, TransientOccluder, VideoSceneSpec,
    ROI_MASK_CELLS, ROI_MASK_SIDE, THUMB_H, THUMB_W,
};
use gr_sim_camera::SimRng;
use gr_sim_world::{
    fnv1a_64, load_png_rgb8, srgb_u8_to_linear, DataManifest, DatasetSplit, RgbdError,
    RgbdSceneEntry, DEPTH_FORMAT_F32_LE,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

/// One loaded `train` or `val` scene template derived from `data/manifest.json`.
#[derive(Debug, Clone)]
pub struct SceneTemplate {
    pub id: String,
    pub dataset: String,
    pub physical_scene_id: String,
    pub split: DatasetSplit,
    pub subject_depth_m: f64,
    pub bg_depth_m: Option<f64>,
    pub bg_grad_rms: f64,
    pub regime_tags: Vec<String>,
    pub subject_patch: TexturePatch16,
    pub bg_patch: TexturePatch16,
    pub canvas_rgb_linear: Vec<[f32; 3]>,
}

impl SceneTemplate {
    #[inline]
    pub fn has_tag(&self, tag: &str) -> bool {
        self.regime_tags.iter().any(|t| t == tag)
    }
}

/// Validated, split-locked collection of non-holdout scene templates.
#[derive(Debug, Clone)]
pub struct LoadedSceneBank {
    pub split: DatasetSplit,
    pub split_lock_sha256: String,
    pub scene_source: String,
    pub scenes: Vec<SceneTemplate>,
    pub n_unique_physical_scenes: usize,
    pub loaded_file_count: usize,
    /// Always `0` — sealed holdout files are never opened or stat'd.
    pub holdout_files_touched: usize,
    pub scene_ids_sha256: String,
}

/// Loads and validates `train` or `val` scenes from `source`.
///
/// Fails closed with [`WholeSystemError::HoldoutForbidden`] on
/// [`DatasetSplit::LockedHoldout`] **before** performing any filesystem read.
pub fn load_whole_system_scenes(
    source: &SceneSource,
    split: DatasetSplit,
) -> Result<LoadedSceneBank, WholeSystemError> {
    if split == DatasetSplit::LockedHoldout {
        return Err(WholeSystemError::HoldoutForbidden);
    }
    let manifest_path = match source {
        SceneSource::RealRgbdCache { data_dir } => data_dir.join("manifest.json"),
        SceneSource::ManifestMetadata { manifest_path } => manifest_path.clone(),
    };
    let manifest = DataManifest::load(&manifest_path)?;
    let mut loaded_file_count = 1usize; // manifest.json

    let mut scenes = Vec::new();
    let mut phys_ids = BTreeSet::new();
    let mut id_hasher = Sha256::new();

    for entry in manifest.rgbd_in_split(split) {
        if entry.split == DatasetSplit::LockedHoldout || entry.split != split {
            return Err(WholeSystemError::HoldoutForbidden);
        }
        let tpl = match source {
            SceneSource::RealRgbdCache { data_dir } => {
                let t = load_real_rgbd_template(data_dir, entry)?;
                loaded_file_count += 2; // PNG + depth.f32
                t
            }
            SceneSource::ManifestMetadata { .. } => build_metadata_template(entry),
        };
        phys_ids.insert(tpl.physical_scene_id.clone());
        id_hasher.update(tpl.id.as_bytes());
        id_hasher.update(b"\n");
        scenes.push(tpl);
    }

    if scenes.is_empty() {
        return Err(WholeSystemError::EmptySplit(split.manifest_token()));
    }

    Ok(LoadedSceneBank {
        split,
        split_lock_sha256: manifest.split_policy.split_lock_sha256,
        scene_source: source.tag().to_owned(),
        n_unique_physical_scenes: phys_ids.len(),
        loaded_file_count,
        holdout_files_touched: 0,
        scene_ids_sha256: hex::encode(id_hasher.finalize()),
        scenes,
    })
}

/// SHA-256-verifies and loads a cached RGB-8 PNG + little-endian `f32` depth blob
/// for `entry` without touching any other manifest asset.
pub(crate) fn read_verified_rgbd_cache_entry(
    data_dir: &Path,
    entry: &RgbdSceneEntry,
) -> Result<(Vec<u8>, Vec<u8>), WholeSystemError> {
    if entry.depth_format != DEPTH_FORMAT_F32_LE {
        return Err(WholeSystemError::UnsupportedDepthFormat {
            id: entry.id.clone(),
            format: entry.depth_format.clone(),
        });
    }

    let img_path = data_dir.join(&entry.image_path);
    if !img_path.is_file() {
        return Err(WholeSystemError::Rgbd(RgbdError::MissingCacheFile {
            path: img_path.display().to_string(),
        }));
    }
    let raw_img = fs::read(&img_path).map_err(|source| WholeSystemError::Io {
        path: img_path.display().to_string(),
        source,
    })?;
    let img_sha = hex::encode(Sha256::digest(&raw_img));
    if img_sha != entry.image_sha256 {
        return Err(WholeSystemError::ChecksumMismatch {
            id: entry.id.clone(),
            kind: "image",
            expected: entry.image_sha256.clone(),
            actual: img_sha,
        });
    }
    drop(raw_img);
    let rgb = load_png_rgb8(&entry.id, &img_path, entry.width, entry.height)?;

    let depth_path = data_dir.join(&entry.depth_path);
    if !depth_path.is_file() {
        return Err(WholeSystemError::Rgbd(RgbdError::MissingCacheFile {
            path: depth_path.display().to_string(),
        }));
    }
    let raw_depth = fs::read(&depth_path).map_err(|source| WholeSystemError::Io {
        path: depth_path.display().to_string(),
        source,
    })?;
    let ow = entry.width as usize;
    let oh = entry.height as usize;
    let expected_bytes = ow
        .checked_mul(oh)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| {
            WholeSystemError::Rgbd(RgbdError::DepthSizeMismatch {
                id: entry.id.clone(),
                expected: usize::MAX,
                actual: raw_depth.len(),
            })
        })?;
    if raw_depth.len() != expected_bytes {
        return Err(WholeSystemError::Rgbd(RgbdError::DepthSizeMismatch {
            id: entry.id.clone(),
            expected: expected_bytes,
            actual: raw_depth.len(),
        }));
    }
    let depth_sha = hex::encode(Sha256::digest(&raw_depth));
    if depth_sha != entry.depth_sha256 {
        return Err(WholeSystemError::ChecksumMismatch {
            id: entry.id.clone(),
            kind: "depth",
            expected: entry.depth_sha256.clone(),
            actual: depth_sha,
        });
    }
    Ok((rgb, raw_depth))
}

fn load_real_rgbd_template(
    data_dir: &Path,
    entry: &RgbdSceneEntry,
) -> Result<SceneTemplate, WholeSystemError> {
    if entry.split == DatasetSplit::LockedHoldout {
        return Err(WholeSystemError::HoldoutForbidden);
    }
    let (rgb, raw_depth) = read_verified_rgbd_cache_entry(data_dir, entry)?;
    let ow = entry.width as usize;
    let oh = entry.height as usize;

    let mut lut = [0.0_f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = srgb_u8_to_linear(i as u8);
    }

    let spec_thr = entry.radiance_metadata.specular_threshold_linear as f32;
    let tbox = entry.target_roi.bbox_xyxy_px;
    let measured_subj_depth =
        median_valid_depth(&raw_depth, ow, oh, tbox).unwrap_or(entry.subject_depth_m);
    let subject_patch = extract_patch_16(&rgb, &lut, ow, oh, tbox, spec_thr);

    let (bg_box, bg_depth_m, bg_grad_rms) = match &entry.background_roi {
        Some(bg) => {
            let md =
                median_valid_depth(&raw_depth, ow, oh, bg.bbox_xyxy_px).unwrap_or(bg.bg_depth_m);
            (bg.bbox_xyxy_px, Some(md), bg.grad_rms)
        }
        None => {
            // Pick a corner box opposite the target ROI.
            let bw = (entry.width / 4).max(16);
            let bh = (entry.height / 4).max(16);
            let bx0 = if entry.target_roi.center_norm[0] < 0.5 {
                entry.width.saturating_sub(bw)
            } else {
                0
            };
            let by0 = if entry.target_roi.center_norm[1] < 0.5 {
                entry.height.saturating_sub(bh)
            } else {
                0
            };
            let b = [
                bx0,
                by0,
                (bx0 + bw).min(entry.width),
                (by0 + bh).min(entry.height),
            ];
            (b, median_valid_depth(&raw_depth, ow, oh, b), 0.12)
        }
    };
    let bg_patch = extract_patch_16(&rgb, &lut, ow, oh, bg_box, spec_thr);
    let canvas_rgb_linear = downsample_canvas(&rgb, &lut, ow, oh);

    Ok(SceneTemplate {
        id: entry.id.clone(),
        dataset: entry.dataset.clone(),
        physical_scene_id: entry.physical_scene_id.clone(),
        split: entry.split,
        subject_depth_m: measured_subj_depth,
        bg_depth_m,
        bg_grad_rms,
        regime_tags: entry.regime_tags.clone(),
        subject_patch,
        bg_patch,
        canvas_rgb_linear,
    })
}

fn median_valid_depth(raw_depth: &[u8], ow: usize, oh: usize, bbox: [u32; 4]) -> Option<f64> {
    let x0 = (bbox[0] as usize).min(ow.saturating_sub(1));
    let y0 = (bbox[1] as usize).min(oh.saturating_sub(1));
    let x1 = (bbox[2] as usize).clamp(x0 + 1, ow);
    let y1 = (bbox[3] as usize).clamp(y0 + 1, oh);
    let step_x = ((x1 - x0) / 24).max(1);
    let step_y = ((y1 - y0) / 24).max(1);
    let mut vals = Vec::with_capacity(576);
    for y in (y0..y1).step_by(step_y) {
        for x in (x0..x1).step_by(step_x) {
            let off = (y * ow + x) * 4;
            let d = f32::from_le_bytes([
                raw_depth[off],
                raw_depth[off + 1],
                raw_depth[off + 2],
                raw_depth[off + 3],
            ]);
            if d.is_finite() && d > 0.08 && d < 120.0 {
                vals.push(f64::from(d));
            }
        }
    }
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f64::total_cmp);
    Some(vals[vals.len() / 2])
}

fn extract_patch_16(
    rgb: &[u8],
    lut: &[f32; 256],
    ow: usize,
    oh: usize,
    bbox: [u32; 4],
    spec_thr: f32,
) -> TexturePatch16 {
    let x0 = (bbox[0] as usize).min(ow.saturating_sub(1));
    let y0 = (bbox[1] as usize).min(oh.saturating_sub(1));
    let x1 = (bbox[2] as usize).clamp(x0 + 1, ow);
    let y1 = (bbox[3] as usize).clamp(y0 + 1, oh);
    let bw = x1 - x0;
    let bh = y1 - y0;

    let luma_at = |x: usize, y: usize| -> f32 {
        let i = (y * ow + x) * 3;
        0.2126 * lut[usize::from(rgb[i])]
            + 0.7152 * lut[usize::from(rgb[i + 1])]
            + 0.0722 * lut[usize::from(rgb[i + 2])]
    };

    let mut rgb_linear = [[0.18_f32; 3]; ROI_MASK_CELLS];
    let mut contrast = [0.45_f32; ROI_MASK_CELLS];
    let mut hv_ratio = [0.65_f32; ROI_MASK_CELLS];
    let mut clipped_frac = [0.0_f32; ROI_MASK_CELLS];

    for r in 0..ROI_MASK_SIDE {
        let cy0 = y0 + (r * bh) / ROI_MASK_SIDE;
        let cy1 = (y0 + ((r + 1) * bh) / ROI_MASK_SIDE).clamp(cy0 + 1, oh);
        let sy_step = ((cy1 - cy0) / 8).max(1);
        for c in 0..ROI_MASK_SIDE {
            let cx0 = x0 + (c * bw) / ROI_MASK_SIDE;
            let cx1 = (x0 + ((c + 1) * bw) / ROI_MASK_SIDE).clamp(cx0 + 1, ow);
            let sx_step = ((cx1 - cx0) / 8).max(1);

            let mut acc_rgb = [0.0_f64; 3];
            let mut sum_gx2 = 0.0_f64;
            let mut sum_gy2 = 0.0_f64;
            let mut sum_y = 0.0_f64;
            let mut n_clip = 0u32;
            let mut n = 0u32;
            for py in (cy0..cy1).step_by(sy_step) {
                let py_n = (py + 1).min(oh - 1);
                for px in (cx0..cx1).step_by(sx_step) {
                    let px_n = (px + 1).min(ow - 1);
                    let i = (py * ow + px) * 3;
                    let lr = lut[usize::from(rgb[i])];
                    let lg = lut[usize::from(rgb[i + 1])];
                    let lb = lut[usize::from(rgb[i + 2])];
                    let yv = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
                    let gx = f64::from(luma_at(px_n, py) - yv);
                    let gy = f64::from(luma_at(px, py_n) - yv);
                    acc_rgb[0] += f64::from(lr);
                    acc_rgb[1] += f64::from(lg);
                    acc_rgb[2] += f64::from(lb);
                    sum_gx2 += gx * gx;
                    sum_gy2 += gy * gy;
                    sum_y += f64::from(yv);
                    if yv >= spec_thr.max(0.85) {
                        n_clip += 1;
                    }
                    n += 1;
                }
            }
            let inv = 1.0 / f64::from(n.max(1));
            let mean_y = (sum_y * inv).max(0.05);
            let g_tot = sum_gx2 + sum_gy2;
            let g_rms = (g_tot * inv).sqrt();
            // Weber-normalized local gradient contrast mapped onto `[0.18, 1.10]`.
            let norm_c = (0.20 + 2.4 * (g_rms / (mean_y + 0.12))).clamp(0.18, 1.10);
            let hv = if g_tot > 1e-8 {
                (sum_gx2 / g_tot).clamp(0.08, 0.98)
            } else {
                0.50
            };
            let idx = r * ROI_MASK_SIDE + c;
            rgb_linear[idx] = [
                (acc_rgb[0] * inv) as f32,
                (acc_rgb[1] * inv) as f32,
                (acc_rgb[2] * inv) as f32,
            ];
            contrast[idx] = norm_c as f32;
            hv_ratio[idx] = hv as f32;
            clipped_frac[idx] = (f64::from(n_clip) * inv) as f32;
        }
    }

    TexturePatch16 {
        rgb_linear,
        contrast,
        hv_ratio,
        clipped_frac,
    }
}

fn downsample_canvas(rgb: &[u8], lut: &[f32; 256], ow: usize, oh: usize) -> Vec<[f32; 3]> {
    let mut out = vec![[0.18_f32; 3]; THUMB_W * THUMB_H];
    for ty in 0..THUMB_H {
        let y0 = (ty * oh) / THUMB_H;
        let y1 = (((ty + 1) * oh) / THUMB_H).clamp(y0 + 1, oh);
        let sy = ((y1 - y0) / 4).max(1);
        for tx in 0..THUMB_W {
            let x0 = (tx * ow) / THUMB_W;
            let x1 = (((tx + 1) * ow) / THUMB_W).clamp(x0 + 1, ow);
            let sx = ((x1 - x0) / 4).max(1);
            let mut acc = [0.0_f32; 3];
            let mut n = 0u32;
            for py in (y0..y1).step_by(sy) {
                for px in (x0..x1).step_by(sx) {
                    let i = (py * ow + px) * 3;
                    acc[0] += lut[usize::from(rgb[i])];
                    acc[1] += lut[usize::from(rgb[i + 1])];
                    acc[2] += lut[usize::from(rgb[i + 2])];
                    n += 1;
                }
            }
            let inv = 1.0 / (n.max(1) as f32);
            out[ty * THUMB_W + tx] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
        }
    }
    out
}

fn build_metadata_template(entry: &RgbdSceneEntry) -> SceneTemplate {
    let mut rng = SimRng::from_seed(fnv1a_64(&entry.id) ^ 0xA076_1D64_78BD_642F);
    let med = entry.radiance_metadata.linear_luma_median.clamp(0.08, 0.70);
    let clip_base = entry
        .radiance_metadata
        .specular_pixel_fraction
        .clamp(0.0, 0.35);
    let base_c = if entry.has_regime("low_contrast") {
        0.30
    } else if entry.has_regime("fg_busy_bg") {
        0.58
    } else {
        0.54
    };
    let base_hv = if entry.has_regime("horizontal_dominant") {
        0.28
    } else {
        0.72
    };
    let subj_tint = [
        (med * rng.uniform(0.8, 1.6)).clamp(0.06, 0.85),
        (med * rng.uniform(0.6, 1.3)).clamp(0.06, 0.85),
        (med * rng.uniform(0.5, 1.4)).clamp(0.06, 0.85),
    ];
    let bg_tint = [
        (med * rng.uniform(0.4, 1.2)).clamp(0.04, 0.80),
        (med * rng.uniform(0.5, 1.5)).clamp(0.04, 0.80),
        (med * rng.uniform(0.7, 1.6)).clamp(0.04, 0.80),
    ];
    let make_patch = |rng: &mut SimRng, tint: [f64; 3], c0: f64, hv0: f64| -> TexturePatch16 {
        let mut p = TexturePatch16::uniform([0.2; 3], c0 as f32, hv0 as f32, clip_base as f32);
        for i in 0..ROI_MASK_CELLS {
            p.rgb_linear[i] = [
                (tint[0] + rng.uniform(-0.04, 0.04)).clamp(0.01, 0.98) as f32,
                (tint[1] + rng.uniform(-0.04, 0.04)).clamp(0.01, 0.98) as f32,
                (tint[2] + rng.uniform(-0.04, 0.04)).clamp(0.01, 0.98) as f32,
            ];
            p.contrast[i] = (c0 * rng.uniform(0.75, 1.25)).clamp(0.15, 1.05) as f32;
            p.hv_ratio[i] = (hv0 + rng.uniform(-0.12, 0.12)).clamp(0.10, 0.96) as f32;
        }
        p
    };
    let bg_grad = entry.background_roi.as_ref().map_or(0.12, |b| b.grad_rms);
    let bg_c = (0.45 + bg_grad * 1.5).clamp(0.35, 0.95);
    let subject_patch = make_patch(&mut rng, subj_tint, base_c, base_hv);
    let bg_patch = make_patch(&mut rng, bg_tint, bg_c, 0.78);
    let mut canvas_rgb_linear = vec![[0.18_f32; 3]; THUMB_W * THUMB_H];
    for px in &mut canvas_rgb_linear {
        *px = [
            (bg_tint[0] + rng.uniform(-0.05, 0.05)).clamp(0.01, 0.95) as f32,
            (bg_tint[1] + rng.uniform(-0.05, 0.05)).clamp(0.01, 0.95) as f32,
            (bg_tint[2] + rng.uniform(-0.05, 0.05)).clamp(0.01, 0.95) as f32,
        ];
    }
    SceneTemplate {
        id: entry.id.clone(),
        dataset: entry.dataset.clone(),
        physical_scene_id: entry.physical_scene_id.clone(),
        split: entry.split,
        subject_depth_m: entry.subject_depth_m,
        bg_depth_m: entry.background_roi.as_ref().map(|b| b.bg_depth_m),
        bg_grad_rms: bg_grad,
        regime_tags: entry.regime_tags.clone(),
        subject_patch,
        bg_patch,
        canvas_rgb_linear,
    }
}

/// Pre-S1 preview timing segments (all executed prior to `t_s1 = 0.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreviewTimeline {
    /// Quiet post-close-up release dwell (`PreviewEvent`, `2,400 ms` after a macro shot, else `0`).
    pub post_macro_dwell_ms: f64,
    /// Representative carry/idle window (`PreviewCarry`, `1,000 ms` default, `5,000 ms` on walk trace).
    pub carry_ms: f64,
    /// Pre-shot lift-and-level / settle window (`PreviewEvent`, right before `t_s1 = 0.0`).
    pub raise_event_ms: f64,
    /// Whether the camera just completed a close-up/macro shot before `post_macro_dwell_ms`.
    pub just_finished_closeup_shot: bool,
}

impl PreviewTimeline {
    #[inline]
    pub fn total_ms(self) -> f64 {
        self.post_macro_dwell_ms + self.carry_ms + self.raise_event_ms
    }

    #[inline]
    pub fn start_ms(self) -> f64 {
        -self.total_ms()
    }

    #[inline]
    pub fn carry_start_ms(self) -> f64 {
        -(self.carry_ms + self.raise_event_ms)
    }

    #[inline]
    pub fn raise_start_ms(self) -> f64 {
        -self.raise_event_ms
    }
}

/// One fully specified deterministic multi-frame benchmark trial.
#[derive(Debug, Clone)]
pub struct TrialSpec {
    pub camera_id: String,
    pub scene_id: String,
    pub physical_scene_id: String,
    pub split: DatasetSplit,
    pub scenario: ScenarioFamily,
    pub subcase: ScenarioSubcase,
    pub shooting_mode: ShootingMode,
    pub power_mode: PowerMode,
    pub trial_index: usize,
    pub seed: u64,
    pub initial_optical_pulse: i32,
    pub initial_dir: MotorDir,
    pub preview: PreviewTimeline,
    /// Scheduled shutter-press time for `AfContinuous` (`ms` after S1).
    pub afc_s2_ms: f64,
    /// Maximum allowed search time for `AfSingle` (`ms` after S1).
    pub max_afs_ms: f64,
    /// Whether this trial has a 5 s walk/whip-pan idle power trace.
    pub is_walk_whip_pan_5s: bool,
    pub scene: VideoSceneSpec,
}

/// Inputs to [`build_trial_spec`].
#[derive(Debug, Clone, Copy)]
pub struct TrialSpecInput<'a> {
    pub profile: &'a CameraProfile,
    pub bank: &'a LoadedSceneBank,
    pub scenario: ScenarioFamily,
    pub shooting_mode: ShootingMode,
    pub power_mode: PowerMode,
    pub trial_index: usize,
    pub base_seed: u64,
}

/// Builds the full deterministic trial list for one camera and power mode
/// (8 scenarios × `trials_per_scenario` × 3 shooting modes).
pub fn build_whole_system_suite(
    profile: &CameraProfile,
    bank: &LoadedSceneBank,
    power_mode: PowerMode,
    trials_per_scenario: usize,
    base_seed: u64,
) -> Result<Vec<TrialSpec>, WholeSystemError> {
    if bank.split == DatasetSplit::LockedHoldout {
        return Err(WholeSystemError::HoldoutForbidden);
    }
    if bank.scenes.is_empty() {
        return Err(WholeSystemError::EmptySplit(bank.split.manifest_token()));
    }
    let mut out = Vec::with_capacity(
        ScenarioFamily::ALL.len() * ShootingMode::ALL.len() * trials_per_scenario,
    );
    for scenario in ScenarioFamily::ALL {
        for shooting_mode in ShootingMode::ALL {
            for trial_index in 0..trials_per_scenario {
                out.push(build_trial_spec(TrialSpecInput {
                    profile,
                    bank,
                    scenario,
                    shooting_mode,
                    power_mode,
                    trial_index,
                    base_seed,
                })?);
            }
        }
    }
    Ok(out)
}

fn pick_scene<'a>(
    bank: &'a LoadedSceneBank,
    preferred_tags: &[&str],
    scenario: ScenarioFamily,
    idx: usize,
) -> &'a SceneTemplate {
    let matches: Vec<&SceneTemplate> = bank
        .scenes
        .iter()
        .filter(|s| preferred_tags.iter().any(|t| s.has_tag(t)))
        .collect();
    if !matches.is_empty() && idx < matches.len() * 2 {
        matches[(idx + (scenario as usize) * 3) % matches.len()]
    } else {
        &bank.scenes[(idx + (scenario as usize) * 7) % bank.scenes.len()]
    }
}

/// Computes an outer-zone ROI placed strictly outside `profile`'s phase-detect
/// rectangle whenever the camera has a `>= 5%` outer margin (honestly preserving
/// Dual-Pixel coverage on `ref_ff_dualpixel`'s 96% `[0.01, 0.99]` frame).
fn outer_zone_roi(profile: &CameraProfile, top_side: bool, cx: f64) -> ([f64; 4], [f64; 4]) {
    let Some(arr) = profile.phase_detect().array() else {
        // Contrast-only camera: entire frame is phase-blind.
        let roi = if top_side {
            [cx - 0.08, 0.04, cx + 0.08, 0.14]
        } else {
            [cx - 0.08, 0.86, cx + 0.08, 0.96]
        };
        let ext = [cx - 0.10, 0.14, cx + 0.10, 0.34];
        return (clamp_roi_xyxy(roi, 0.03), clamp_roi_xyxy(ext, 0.03));
    };
    let margin_top = arr.coverage_y0_norm;
    let margin_bot = 1.0 - arr.coverage_y1_norm;
    let margin = if top_side { margin_top } else { margin_bot };
    let (roi, ext) = if margin >= 0.048 {
        let h = (margin - 0.012).clamp(0.032, 0.095);
        if top_side {
            let y1 = (arr.coverage_y0_norm - 0.006).max(h);
            let y0 = (y1 - h).max(0.002);
            let ext_y1 = (arr.coverage_y0_norm + 0.16).min(arr.coverage_y1_norm);
            (
                [cx - 0.08, y0, cx + 0.08, y1],
                [cx - 0.10, y1, cx + 0.10, ext_y1],
            )
        } else {
            let y0 = (arr.coverage_y1_norm + 0.006).min(1.0 - h);
            let y1 = (y0 + h).min(0.998);
            let ext_y0 = (arr.coverage_y1_norm - 0.16).max(arr.coverage_y0_norm);
            (
                [cx - 0.08, y0, cx + 0.08, y1],
                [cx - 0.10, ext_y0, cx + 0.10, y0],
            )
        }
    } else {
        // Near-full-frame Dual-Pixel (e.g. 96% coverage): real outer-edge framing.
        let roi = if top_side {
            [cx - 0.08, 0.03, cx + 0.08, 0.11]
        } else {
            [cx - 0.08, 0.89, cx + 0.08, 0.97]
        };
        let ext = if top_side {
            [cx - 0.10, 0.11, cx + 0.10, 0.25]
        } else {
            [cx - 0.10, 0.75, cx + 0.10, 0.89]
        };
        (roi, ext)
    };
    (clamp_roi_xyxy(roi, 0.025), clamp_roi_xyxy(ext, 0.025))
}

/// Ensures `d_near` is physically closer than `d_subj` and separated by at least
/// `min_sep_um` in image-plane extension (clamped above `1.04 * mfd`).
fn closer_dist_for_sep(
    profile: &CameraProfile,
    ap: f64,
    d_subj: f64,
    nominal_offset_m: f64,
    min_sep_um: f64,
) -> f64 {
    let mfd = profile.lens.min_focus_distance_m();
    let f_m = profile.lens.focal_length_mm * 1e-3;
    let z_s = VideoSceneSpec::dist_to_ext_um(profile, ap, d_subj);
    let d_nom = (d_subj - nominal_offset_m).max(mfd * 1.04);
    let z_nom = VideoSceneSpec::dist_to_ext_um(profile, ap, d_nom);
    if z_nom - z_s >= min_sep_um {
        return d_nom;
    }
    let z_need_m = ((z_s + min_sep_um) * 1e-6).max(1e-6);
    let d_need = f_m + (f_m * f_m) / z_need_m;
    d_need.clamp(mfd * 1.04, (d_subj - 0.01).max(mfd * 1.04))
}

/// Builds a single deterministic [`TrialSpec`] (note: `seed` is shared across
/// `power_mode` and arms so comparisons are strictly paired!).
pub fn build_trial_spec(inp: TrialSpecInput<'_>) -> Result<TrialSpec, WholeSystemError> {
    let TrialSpecInput {
        profile,
        bank,
        scenario,
        shooting_mode,
        power_mode,
        trial_index,
        base_seed,
    } = inp;
    if bank.split == DatasetSplit::LockedHoldout {
        return Err(WholeSystemError::HoldoutForbidden);
    }
    if bank.scenes.is_empty() {
        return Err(WholeSystemError::EmptySplit(bank.split.manifest_token()));
    }

    let split_salt = match bank.split {
        DatasetSplit::Train => 0x1111_2222_3333_4444u64,
        DatasetSplit::Val => 0x5555_6666_7777_8888u64,
        DatasetSplit::LockedHoldout => return Err(WholeSystemError::HoldoutForbidden),
    };
    let seed = base_seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ split_salt
        ^ (u64::from(profile.camera_id_u32()) << 19)
        ^ (scenario as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (shooting_mode as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ (trial_index as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
    let mut rng = SimRng::from_seed(seed);

    let ap = profile.lens.min_f_number;
    let mfd = profile.lens.min_focus_distance_m();
    let u_p = profile.nominal_um_per_step().max(0.1);
    let max_pos = profile.actuator().pos_max_steps.max(1);
    let hdof_std = profile.lens.half_dof_um(ap, profile.lens.coc_standard_um);
    let dist_to_pulse = |d_m: f64| -> i32 {
        let z = VideoSceneSpec::dist_to_ext_um(profile, ap, d_m);
        ((z / u_p).round() as i32).clamp(0, max_pos)
    };

    let init_dir = if trial_index.is_multiple_of(2) {
        MotorDir::Far
    } else {
        MotorDir::Near
    };
    let motion_phase = rng.uniform(0.0, std::f64::consts::TAU);
    let center_roi = [0.42, 0.42, 0.58, 0.58];

    // Defaults overridden per scenario family.
    let mut preview = PreviewTimeline {
        post_macro_dwell_ms: 0.0,
        carry_ms: 1_000.0,
        raise_event_ms: 700.0,
        just_finished_closeup_shot: false,
    };
    let mut afc_s2_ms = 1_100.0;
    let mut max_afs_ms = 1_500.0;
    let mut is_walk_whip_pan_5s = false;
    let mut carry_pan_duty = 0.50;
    let mut carry_peak_omega = 1.35;

    let clamp_dist = |v: f64, lo: f64, hi: f64| v.clamp(lo, hi.max(lo + 0.05));
    let mut ev: f64;
    let mut subject_vz_mps = 0.0;
    let mut subject_vxy = [0.0, 0.0];
    let mut subject_roi_0 = center_roi;
    let mut initial_af_roi = center_roi;
    let mut bg_contrast_mult = 1.0;
    let mut subject_contrast_mult = 1.15;
    let mut obstacle = ObstacleSpec::None;
    let mut texture_override = TextureOverride::Natural;
    let mut subject_extension = None;
    let mut occluder = None;
    let mut reframe = None;
    let mut tremor_rad_s = 0.025;
    let mut is_unfocusable = false;
    let mut is_stationary_wobble_check = false;

    let (tpl, subcase, subject_dist_0_m, bg_dist_m, init_pulse) = match scenario {
        ScenarioFamily::DaylightCenter => {
            let tpl = pick_scene(
                bank,
                &["pdaf_center_imx293", "dist_street", "dist_near_portrait"],
                scenario,
                trial_index,
            );
            ev = rng.uniform(10.0, 13.5);
            let d = clamp_dist(tpl.subject_depth_m, (1.8 * mfd).max(0.75), 9.0);
            let bg = tpl.bg_depth_m.unwrap_or(d + 5.0).max(d + 2.5);
            let p0 =
                ((f64::from(max_pos) * rng.uniform(0.03, 0.30)).round() as i32).clamp(0, max_pos);
            (tpl, ScenarioSubcase::DaylightCenter, d, bg, p0)
        }
        ScenarioFamily::ExtremeDefocusMacroToStreet => {
            let tpl = pick_scene(
                bank,
                &["dist_street", "dist_far_infinity"],
                scenario,
                trial_index,
            );
            ev = rng.uniform(8.5, 12.5);
            let with_prev = trial_index.is_multiple_of(2);
            let sub = if with_prev {
                preview.post_macro_dwell_ms = 2_400.0;
                preview.just_finished_closeup_shot = true;
                ScenarioSubcase::MacroToStreetWithPrecedingCloseup
            } else {
                ScenarioSubcase::MacroToStreetColdStranded
            };
            // Stranded near ~12 cm (or 1.05 × MFD on longer-MFD lenses) -> 2–8 m street subject.
            let d_macro = 0.12_f64.max(mfd * 1.05);
            let d_subj = tpl.subject_depth_m.clamp(2.0, 8.0);
            let bg = (d_subj + 8.0).min(40.0);
            max_afs_ms = 1_800.0;
            (tpl, sub, d_subj, bg, dist_to_pulse(d_macro))
        }
        ScenarioFamily::OuterZoneAndCdaf => {
            let tpl = pick_scene(
                bank,
                &["pdaf_outer_cdaf_only", "pdaf_mid_imx571_only"],
                scenario,
                trial_index,
            );
            ev = rng.uniform(7.5, 12.0);
            let top_side = (trial_index / 2).is_multiple_of(2);
            let cx = rng.uniform(0.36, 0.64);
            let (oroi, ext_box) = outer_zone_roi(profile, top_side, cx);
            subject_roi_0 = oroi;
            initial_af_roi = oroi;
            let d_subj = clamp_dist(tpl.subject_depth_m, (2.2 * mfd).max(0.95), 2.4);
            let (sub, bg) = if trial_index.is_multiple_of(2) {
                subject_extension = Some(SubjectExtensionSpec {
                    bbox_xyxy_norm: ext_box,
                    depth_offset_m: rng.uniform(-0.025, 0.025),
                });
                (ScenarioSubcase::OuterExtendedTouchingInner, 12.0)
            } else {
                // Isolated outer subject: inner zone holds either distant or much nearer background.
                let bg = if (trial_index / 2).is_multiple_of(2) {
                    12.0
                } else {
                    closer_dist_for_sep(profile, ap, d_subj, 0.55, 3.0 * hdof_std)
                };
                (ScenarioSubcase::OuterIsolatedSubject, bg)
            };
            let p0 =
                ((f64::from(max_pos) * rng.uniform(0.08, 0.35)).round() as i32).clamp(0, max_pos);
            (tpl, sub, d_subj, bg, p0)
        }
        ScenarioFamily::ClutterAndObstacles => {
            let tpl = pick_scene(
                bank,
                &["fg_busy_bg", "strong_backlight", "hdr_specular"],
                scenario,
                trial_index,
            );
            ev = rng.uniform(8.0, 12.0);
            let k_pd = profile
                .phase_detect()
                .phase_slope_um_per_px(ap)
                .unwrap_or(24.0);
            // Keep obstacle/subject separated by >= max(2.2 * hdof_std, 4.5 * k_pd) so both
            // peaks are distinct and wrong-target grabs are unambiguous across all 8 lenses.
            let min_sep_um = (2.2 * hdof_std).max(4.5 * k_pd);
            let (sub, d_subj, bg) = match trial_index % 4 {
                0 => {
                    // Close portrait eye behind high-contrast glasses rim.
                    let d = (2.0 * mfd).clamp(0.42, 1.15);
                    let d_rim = closer_dist_for_sep(profile, ap, d, 0.045, min_sep_um);
                    obstacle = ObstacleSpec::GlassesRim {
                        depth_m: d_rim,
                        contrast_mult: 3.2,
                        rgb_linear: [0.04, 0.04, 0.05],
                    };
                    (ScenarioSubcase::ClutterGlassesRim, d, 8.0)
                }
                1 => {
                    // Subject behind periodic vertical fence slats (cols 0..3 and 8..11;
                    // leaves 4×4 tile columns 1 and 3 clean, while 16×16 gets 10/16 cols).
                    let d = clamp_dist(tpl.subject_depth_m, (2.8 * mfd).max(1.2), 2.8);
                    let d_fence = closer_dist_for_sep(profile, ap, d, 0.55, min_sep_um * 1.15);
                    let slat_cols_mask: u16 = 0b0000_0111_0000_0111;
                    obstacle = ObstacleSpec::PeriodicFence {
                        depth_m: d_fence,
                        slat_cols_mask,
                        contrast_mult: 3.4,
                        rgb_linear: [0.10, 0.08, 0.06],
                    };
                    (ScenarioSubcase::ClutterPeriodicFence, d, 12.0)
                }
                2 => {
                    // Alternate fine twigs/branches (separates 16×16 & 8×8 from 4×4!)
                    // and bright specular window reflection.
                    let d = clamp_dist(tpl.subject_depth_m, (2.8 * mfd).max(1.2), 2.8);
                    let d_obs = closer_dist_for_sep(profile, ap, d, 0.50, min_sep_um * 1.15);
                    if (trial_index / 4).is_multiple_of(2) {
                        obstacle = ObstacleSpec::FineBranches {
                            depth_m: d_obs,
                            contrast_mult: 3.6,
                            rgb_linear: [0.09, 0.14, 0.06],
                        };
                        (ScenarioSubcase::ClutterFineBranches, d, 12.0)
                    } else {
                        obstacle = ObstacleSpec::WindowReflection {
                            depth_m: d_obs,
                            contrast_mult: 3.3,
                            clipped_frac: 0.45,
                            rgb_linear: [0.92, 0.94, 0.98],
                        };
                        (ScenarioSubcase::ClutterWindowReflection, d, 12.0)
                    }
                }
                _ => {
                    // Subject at ROI edge covering 40% (60% high-contrast background!).
                    let d = clamp_dist(tpl.subject_depth_m, (2.0 * mfd).max(0.85), 1.65);
                    initial_af_roi = [0.40, 0.42, 0.60, 0.58];
                    // Left 40% of initial_af_roi (`0.40..0.48` out of `0.40..0.60`).
                    subject_roi_0 = [0.40, 0.42, 0.48, 0.58];
                    bg_contrast_mult = 3.6;
                    subject_contrast_mult = 0.85;
                    (ScenarioSubcase::ClutterEdgeBusyBg60, d, 15.0)
                }
            };
            // Start modestly defocused near the subject/obstacle pair so both lie in phase range.
            let p_s = dist_to_pulse(d_subj);
            let off = ((rng.uniform(-0.04, 0.08) * f64::from(max_pos)).round() as i32).max(-p_s);
            let p0 = (p_s + off).clamp(0, max_pos);
            (tpl, sub, d_subj, bg, p0)
        }
        ScenarioFamily::DimBarAndNight => {
            let tpl = pick_scene(
                bank,
                &["dim_low_light", "dark_point_specular", "dist_near_portrait"],
                scenario,
                trial_index,
            );
            let d = clamp_dist(tpl.subject_depth_m, (2.2 * mfd).max(1.0), 3.8);
            let bg = (d + 6.0).min(30.0);
            tremor_rad_s = 0.03;
            max_afs_ms = 1_800.0;
            let sub = match trial_index % 4 {
                0 => {
                    ev = -1.0;
                    ScenarioSubcase::DimEvMinus1
                }
                1 => {
                    ev = -2.0;
                    ScenarioSubcase::DimEvMinus2
                }
                2 => {
                    ev = rng.uniform(-4.0, -3.2);
                    ScenarioSubcase::NightEvMinus4
                }
                _ => {
                    ev = -6.0;
                    is_unfocusable = true;
                    texture_override = TextureOverride::FlatLowContrast { contrast: 0.015 };
                    bg_contrast_mult = 0.02;
                    ScenarioSubcase::UnfocusableEvMinus6
                }
            };
            let p_s = dist_to_pulse(d);
            let p0 = (p_s + ((0.06 * f64::from(max_pos)).round() as i32)).clamp(0, max_pos);
            (tpl, sub, d, bg, p0)
        }
        ScenarioFamily::FlatHorizontalAndStripes => {
            let tpl = pick_scene(
                bank,
                &["low_contrast", "horizontal_dominant", "periodic_aliasing"],
                scenario,
                trial_index,
            );
            ev = rng.uniform(8.5, 11.5);
            let d = clamp_dist(tpl.subject_depth_m, (2.2 * mfd).max(1.0), 2.8);
            let bg = 12.0;
            let max_disp = profile
                .phase_detect()
                .array()
                .map_or(24.0, |a| f64::from(a.max_disparity_px));
            let sub = match trial_index % 3 {
                0 => {
                    texture_override = TextureOverride::FlatLowContrast {
                        contrast: rng.uniform(0.06, 0.10),
                    };
                    ScenarioSubcase::FlatSurface
                }
                1 => {
                    texture_override = TextureOverride::HorizontalOnly { contrast: 0.65 };
                    ScenarioSubcase::HorizontalOnlyLines
                }
                _ => {
                    // Two well-separated correlation peaks; alias slightly stronger on half
                    // the trials to expose raw-argmax false jumps.
                    let alias_period_px = (0.42 * max_disp).clamp(7.5, 13.0);
                    let alias_sign = if (trial_index / 3).is_multiple_of(2) {
                        1.0
                    } else {
                        -1.0
                    };
                    let secondary_amp_ratio = if (trial_index / 3).is_multiple_of(2) {
                        1.08
                    } else {
                        0.92
                    };
                    texture_override = TextureOverride::RepeatingStripes {
                        contrast: 0.68,
                        alias_period_px,
                        alias_sign,
                        secondary_amp_ratio,
                    };
                    ScenarioSubcase::RepeatingStripes
                }
            };
            let p_s = dist_to_pulse(d);
            let p0 = (p_s + ((0.03 * f64::from(max_pos)).round() as i32).max(6)).clamp(0, max_pos);
            (tpl, sub, d, bg, p0)
        }
        ScenarioFamily::WalkingAndBriefObstacle => {
            let tpl = pick_scene(
                bank,
                &["dist_street", "dist_near_portrait", "pdaf_center_imx293"],
                scenario,
                trial_index,
            );
            ev = rng.uniform(8.5, 12.0);
            afc_s2_ms = 1_200.0;
            let (sub, d, bg) = match trial_index % 4 {
                0 => {
                    // Approaching walker (0.6–1.8 m/s), ending close enough for real lag shift.
                    let speed = rng.uniform(0.6, 1.8);
                    subject_vz_mps = -speed;
                    let d_end_min = (mfd * 1.45).max(0.65);
                    let d0 = (d_end_min + speed * 1.30 + rng.uniform(0.05, 0.35)).clamp(1.5, 4.2);
                    subject_vxy = [rng.uniform(-0.08, 0.08), 0.0];
                    (ScenarioSubcase::ApproachingWalker, d0, 14.0)
                }
                1 => {
                    // Receding walker (0.6–1.8 m/s).
                    let speed = rng.uniform(0.6, 1.8);
                    subject_vz_mps = speed;
                    let d0 = (mfd * 2.2).max(0.85) + rng.uniform(0.0, 0.45);
                    subject_vxy = [rng.uniform(-0.08, 0.08), 0.0];
                    (ScenarioSubcase::RecedingWalker, d0, 14.0)
                }
                2 => {
                    // Noisy stationary subject AF-C anti-wobble sequence.
                    ev = rng.uniform(1.5, 4.5);
                    is_stationary_wobble_check = true;
                    tremor_rad_s = 0.035;
                    let d0 = clamp_dist(tpl.subject_depth_m, (2.2 * mfd).max(1.0), 2.8);
                    (ScenarioSubcase::NoisyStationaryAntiWobble, d0, 10.0)
                }
                _ => {
                    // 250–450 ms foreground pole/passerby cutting across at closer distance.
                    let d0 = clamp_dist(tpl.subject_depth_m, (3.0 * mfd).max(1.6), 3.0);
                    subject_vz_mps = -0.35;
                    let occ_dur = rng.uniform(250.0, 450.0);
                    let occ_start = if shooting_mode == ShootingMode::AfContinuous {
                        480.0
                    } else {
                        20.0
                    };
                    let d_occ = closer_dist_for_sep(profile, ap, d0, 0.85, 3.5 * hdof_std);
                    occluder = Some(TransientOccluder {
                        start_ms: occ_start,
                        end_ms: occ_start + occ_dur,
                        depth_m: d_occ,
                        contrast: 2.2,
                        rgb_linear: [0.78, 0.16, 0.08],
                    });
                    // In AF-C, fire shutter 120 ms after the occluder clears (tests no-snap +
                    // clean re-lock; a drifting tracker stays pulled off-target!).
                    afc_s2_ms = occ_start + occ_dur + 120.0;
                    (ScenarioSubcase::BriefForegroundOccluder, d0, 14.0)
                }
            };
            let p_s = dist_to_pulse(d);
            let p0 = (p_s + ((rng.uniform(-0.04, 0.06) * f64::from(max_pos)).round() as i32))
                .clamp(0, max_pos);
            (tpl, sub, d, bg, p0)
        }
        ScenarioFamily::ReframeWhipPanAndSnap => {
            let tpl = pick_scene(
                bank,
                &["dist_street", "pdaf_outer_cdaf_only", "dist_near_portrait"],
                scenario,
                trial_index,
            );
            ev = rng.uniform(8.5, 12.5);
            let (sub, d, bg, p0) = match trial_index % 3 {
                0 => {
                    // Center lock -> smooth gyro reframe into outer 37% with cosine geometry.
                    let top_side = (trial_index / 3).is_multiple_of(2);
                    let (oroi, _) = outer_zone_roi(profile, top_side, 0.24);
                    let ow = oroi[2] - oroi[0];
                    let oh = oroi[3] - oroi[1];
                    subject_roi_0 = [
                        0.5 - 0.5 * ow,
                        0.5 - 0.5 * oh,
                        0.5 + 0.5 * ow,
                        0.5 + 0.5 * oh,
                    ];
                    initial_af_roi = subject_roi_0;
                    let dx = 0.5 * (oroi[0] + oroi[2]) - 0.5;
                    let dy = 0.5 * (oroi[1] + oroi[3]) - 0.5;
                    let (rs, re) = if shooting_mode == ShootingMode::AfContinuous {
                        (300.0, 620.0)
                    } else {
                        (-260.0, -20.0)
                    };
                    reframe = Some(ReframeSpec {
                        start_ms: rs,
                        end_ms: re,
                        delta_norm: [dx, dy],
                    });
                    // Close-ish subject so cosine focus-plane shift is physically meaningful.
                    let d0 = clamp_dist(tpl.subject_depth_m, (2.0 * mfd).max(0.70), 1.45);
                    let p0 = dist_to_pulse(d0 + 0.4);
                    (ScenarioSubcase::CenterLockReframeOuter, d0, 12.0, p0)
                }
                1 => {
                    // Full 5,000 ms walk/whip-pan idle power trace, then settle + shot.
                    preview.carry_ms = 5_000.0;
                    is_walk_whip_pan_5s = true;
                    carry_pan_duty = 1.0; // Continuous walk/whip-pan above pan_veto_rad_s on all 8 profiles.
                    carry_peak_omega = 2.8;
                    let d0 = clamp_dist(tpl.subject_depth_m, (2.2 * mfd).max(1.2), 4.5);
                    let p0 = ((0.18 * f64::from(max_pos)).round() as i32).clamp(0, max_pos);
                    (ScenarioSubcase::WalkWhipPanCarry5s, d0, 12.0, p0)
                }
                _ => {
                    // Instant street snap across off-preset and near-preset distances (0.9–4.5 m).
                    let d0 = rng.uniform((1.8 * mfd).max(0.85), 4.5);
                    let p0 = dist_to_pulse(profile.body.default_snap_distance_m());
                    (ScenarioSubcase::InstantStreetSnap, d0, 14.0, p0)
                }
            };
            (tpl, sub, d, bg, p0)
        }
    };

    // Attach deterministic carry & raise-to-shoot IMU profiles aligned to `preview`.
    let carry_motion = (preview.carry_ms > 0.0).then_some(CarryMotionSpec {
        start_ms: preview.carry_start_ms(),
        end_ms: preview.raise_start_ms(),
        peak_omega_rad_s: carry_peak_omega,
        pan_duty_frac: carry_pan_duty,
        sweep_depth_near_m: (mfd * 1.8).max(0.55),
        sweep_depth_far_m: 8.0,
    });
    let raise_motion = (preview.raise_event_ms >= 400.0).then_some(RaiseMotionSpec {
        lift_start_ms: preview.raise_start_ms(),
        lift_end_ms: preview.raise_start_ms() + 240.0,
        carry_pitch_rad: -0.65,
    });

    let scene = VideoSceneSpec {
        scene_id: tpl.id.clone(),
        ev,
        subject_dist_0_m,
        subject_vz_mps,
        subject_roi_0_norm: subject_roi_0,
        initial_af_roi_norm: initial_af_roi,
        subject_vxy_norm_s: subject_vxy,
        bg_dist_m,
        bg_contrast_mult,
        subject_contrast_mult,
        obstacle,
        texture_override,
        subject_extension,
        occluder,
        reframe,
        raise_motion,
        carry_motion,
        tremor_rad_s,
        motion_phase,
        is_unfocusable,
        is_stationary_wobble_check,
        subject_patch: tpl.subject_patch.clone(),
        bg_patch: tpl.bg_patch.clone(),
        canvas_rgb_linear: tpl.canvas_rgb_linear.clone(),
    };

    Ok(TrialSpec {
        camera_id: profile.id.as_str().to_owned(),
        scene_id: tpl.id.clone(),
        physical_scene_id: tpl.physical_scene_id.clone(),
        split: bank.split,
        scenario,
        subcase,
        shooting_mode,
        power_mode,
        trial_index,
        seed,
        initial_optical_pulse: init_pulse,
        initial_dir: init_dir,
        preview,
        afc_s2_ms,
        max_afs_ms,
        is_walk_whip_pan_5s,
        scene,
    })
}
