//! Split-locked scene/asset bank, continuous 3D multi-event world trajectories
//! (6 dynamic tracking + 6 arbitrary tap-anywhere scenarios), and strictly
//! causal `128×96` RGB + `16×16` forward-optics + hysteresis actuator +
//! slew-limited axial sensor-shift plant.

use crate::whole_system::scenes::read_verified_rgbd_cache_entry;
use crate::whole_system::{ShootingMode, WholeSystemError};
use gr_af_core::{
    phase_flux_e_per_s, CameraProfile, CdafDetail, CdafSample, ContrastCellObs, MotorDir,
    PdafZoneSample, PhaseArraySpec, PhaseCellObs, PhaseDetectSpec, PhasePeakCandidate,
    Stabilization, NOMINAL_CDAF_SIGMA_HI_UM, NOMINAL_CDAF_SIGMA_LO_UM, PRE_TRIGGER_MAX_DUTY,
};
use gr_sim_camera::whole_system::VideoSceneSpec;
use gr_sim_camera::{LeadscrewPlant, PlantConfig, SimRng};
use gr_sim_world::{fnv1a_64, srgb_u8_to_linear, DataManifest, DatasetSplit, RgbdSceneEntry};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, VecDeque};
use std::path::Path;

use super::scorer::{
    compute_z_buffered_visible_frac, DistractorKind, GtDistractor, GtFrame, GtStopEvent,
    MAX_GT_DISTRACTORS,
};
use super::{
    dynamic_frame_count, effective_readout_hz, native_af_readout_hz, AxialShiftPolicy,
    CrossoverSelectMode, FlatTrapKind, TrackingBenchConfig, TrackingBenchError, TrackingScenario,
    TrackingSceneSource, TrackingSuite, TAP_SHOOTING_MODES,
};

/// Live-view RGB8 width fed into `gr_af_vision::tracker::SubjectTracker`.
pub const LV_WIDTH: usize = 128;
/// Live-view RGB8 height fed into `gr_af_vision::tracker::SubjectTracker`.
pub const LV_HEIGHT: usize = 96;
/// Packed `128×96` RGB8 byte length.
pub const LV_RGB_BYTES: usize = LV_WIDTH * LV_HEIGHT * 3;
/// Fine ROI optical cell grid side (`16×16 = 256`).
pub const ROI_SIDE: usize = 16;
/// Fine ROI optical cell count (`256`).
pub const ROI_CELLS: usize = ROI_SIDE * ROI_SIDE;
/// Coarse split-locked background texture canvas dimensions.
const BG_TEX_W: usize = 32;
const BG_TEX_H: usize = 24;

/// Maximum axial vernier sensor-shift travel (`±160 µm`).
pub const MAX_AXIAL_SHIFT_UM: f64 = 160.0;
/// Maximum axial vernier voice-coil slew rate (`µm / ms`).
pub const MAX_AXIAL_SLEW_UM_PER_MS: f64 = 80.0;
/// Maximum safe continuous actuator / voice-coil thermal duty (`%`).
pub const MAX_THERMAL_DUTY_PCT: f64 = 85.0;

/// One split-locked texture & depth entry backing benchmark episodes.
#[derive(Debug, Clone)]
pub struct TrackingSceneEntry {
    pub id: String,
    pub physical_scene_id: String,
    pub split: DatasetSplit,
    pub subject_depth_m: f64,
    pub bg_depth_m: f64,
    pub bg_contrast: f64,
    pub bg_rgb: Vec<[u8; 3]>,
    pub fg_rgb: [u8; 3],
}

/// Validated, split-locked scene bank with explicit `holdout_files_touched` receipt.
#[derive(Debug, Clone)]
pub struct TrackingSceneBank {
    pub split: DatasetSplit,
    pub source_mode: String,
    pub split_lock_sha256: Option<String>,
    pub scene_ids_sha256: String,
    pub n_unique_physical_scenes: usize,
    pub loaded_file_count: usize,
    /// Exact count of sealed holdout files opened (`0` on all `train` and `val`
    /// runs, and `0` on `ManifestOffline` / `PureOffline`).
    pub holdout_files_touched: usize,
    pub entries: Vec<TrackingSceneEntry>,
}

/// Loads split-locked scene entries while enforcing the `--unlock-holdout`
/// safety gate prior to any filesystem access.
pub fn load_tracking_scene_bank(
    source: &TrackingSceneSource,
    split: DatasetSplit,
    unlock_holdout: bool,
    base_seed: u64,
) -> Result<TrackingSceneBank, TrackingBenchError> {
    if split == DatasetSplit::LockedHoldout && !unlock_holdout {
        return Err(TrackingBenchError::HoldoutSealed);
    }

    match source {
        TrackingSceneSource::PureOffline => Ok(build_pure_offline_bank(split, base_seed)),
        TrackingSceneSource::ManifestOffline { manifest_path } => {
            let manifest = DataManifest::load(manifest_path)?;
            build_manifest_bank(&manifest, None, split, unlock_holdout)
        }
        TrackingSceneSource::RealRgbdCache { data_dir } => {
            let manifest_path = data_dir.join("manifest.json");
            let manifest = DataManifest::load(&manifest_path)?;
            build_manifest_bank(&manifest, Some(data_dir.as_path()), split, unlock_holdout)
        }
    }
}

fn build_pure_offline_bank(split: DatasetSplit, base_seed: u64) -> TrackingSceneBank {
    let tag = split.manifest_token();
    let count = match split {
        DatasetSplit::Train => 24,
        DatasetSplit::Val => 16,
        DatasetSplit::LockedHoldout => 32,
    };
    let mut entries = Vec::with_capacity(count);
    let mut id_hasher = Sha256::new();
    for idx in 0..count {
        let id = format!("offline_{tag}_{idx:03}");
        let phys = format!("offline_phys_{tag}_{idx:03}");
        let s = derive_split_hash(base_seed, split, &id);
        let mut rng = SimRng::from_seed(s);
        let subject_depth_m = rng.uniform(1.1, 3.8);
        let bg_depth_m = (subject_depth_m + rng.uniform(1.8, 6.5)).clamp(3.2, 11.5);
        let bg_contrast = rng.uniform(0.32, 0.72);
        let bg_rgb = synth_bg_canvas(s, bg_contrast);
        let fg_rgb = [
            rng.uniform(75.0, 175.0) as u8,
            rng.uniform(75.0, 170.0) as u8,
            rng.uniform(80.0, 180.0) as u8,
        ];
        id_hasher.update(id.as_bytes());
        id_hasher.update(b"\n");
        entries.push(TrackingSceneEntry {
            id,
            physical_scene_id: phys,
            split,
            subject_depth_m,
            bg_depth_m,
            bg_contrast,
            bg_rgb,
            fg_rgb,
        });
    }
    TrackingSceneBank {
        split,
        source_mode: TrackingSceneSource::PureOffline.tag().to_owned(),
        split_lock_sha256: None,
        scene_ids_sha256: hex::encode(id_hasher.finalize()),
        n_unique_physical_scenes: count,
        loaded_file_count: 0,
        holdout_files_touched: 0,
        entries,
    }
}

fn build_manifest_bank(
    manifest: &DataManifest,
    real_cache_dir: Option<&Path>,
    split: DatasetSplit,
    unlock_holdout: bool,
) -> Result<TrackingSceneBank, TrackingBenchError> {
    if split == DatasetSplit::LockedHoldout && !unlock_holdout {
        return Err(TrackingBenchError::HoldoutSealed);
    }
    let mut entries = Vec::new();
    let mut phys_ids = BTreeSet::new();
    let mut id_hasher = Sha256::new();
    let mut loaded_file_count = 1usize;
    let mut holdout_files_touched = 0usize;

    for raw in manifest.rgbd_in_split(split) {
        if raw.split != split {
            return Err(TrackingBenchError::InvalidConfig(format!(
                "manifest split mismatch for '{}'",
                raw.id
            )));
        }
        if raw.split == DatasetSplit::LockedHoldout && !unlock_holdout {
            return Err(TrackingBenchError::HoldoutSealed);
        }
        let item = if let Some(dir) = real_cache_dir {
            let loaded = load_verified_rgbd_entry(dir, raw)?;
            loaded_file_count += 2;
            if raw.split == DatasetSplit::LockedHoldout {
                holdout_files_touched += 2;
            }
            loaded
        } else {
            synth_manifest_entry(raw)
        };
        phys_ids.insert(item.physical_scene_id.clone());
        id_hasher.update(item.id.as_bytes());
        id_hasher.update(b"\n");
        entries.push(item);
    }

    if entries.is_empty() {
        return Err(TrackingBenchError::EmptySplit(split.manifest_token()));
    }

    let source_mode = if real_cache_dir.is_some() {
        "real_rgbd_cache"
    } else {
        "manifest_offline"
    };

    Ok(TrackingSceneBank {
        split,
        source_mode: source_mode.to_owned(),
        split_lock_sha256: Some(manifest.split_policy.split_lock_sha256.clone()),
        scene_ids_sha256: hex::encode(id_hasher.finalize()),
        n_unique_physical_scenes: phys_ids.len(),
        loaded_file_count,
        holdout_files_touched,
        entries,
    })
}

fn load_verified_rgbd_entry(
    data_dir: &Path,
    entry: &RgbdSceneEntry,
) -> Result<TrackingSceneEntry, TrackingBenchError> {
    let (rgb, raw_depth) =
        read_verified_rgbd_cache_entry(data_dir, entry).map_err(|err| match err {
            WholeSystemError::UnsupportedDepthFormat { id, format } => {
                TrackingBenchError::UnsupportedDepthFormat { id, format }
            }
            WholeSystemError::ChecksumMismatch {
                id,
                kind,
                expected,
                actual,
            } => TrackingBenchError::ChecksumMismatch {
                id,
                kind,
                expected,
                actual,
            },
            WholeSystemError::Rgbd(e) => TrackingBenchError::Rgbd(e),
            WholeSystemError::Io { path, source } => TrackingBenchError::Io { path, source },
            other => TrackingBenchError::InvalidConfig(other.to_string()),
        })?;
    let ow = entry.width as usize;
    let oh = entry.height as usize;

    // Downsample real RGB pixels into the background canvas and compute local gradient energy.
    let mut bg_rgb = Vec::with_capacity(BG_TEX_W * BG_TEX_H);
    let mut grad_sum = 0.0_f64;
    for gy in 0..BG_TEX_H {
        let py = ((gy * oh + oh / 2) / BG_TEX_H).min(oh.saturating_sub(1));
        for gx in 0..BG_TEX_W {
            let px = ((gx * ow + ow / 2) / BG_TEX_W).min(ow.saturating_sub(1));
            let off = (py * ow + px) * 3;
            let c = [rgb[off], rgb[off + 1], rgb[off + 2]];
            bg_rgb.push(c);
            let px_n = (px + 1).min(ow.saturating_sub(1));
            let off_n = (py * ow + px_n) * 3;
            let l0 = 0.299 * f64::from(srgb_u8_to_linear(c[0]))
                + 0.587 * f64::from(srgb_u8_to_linear(c[1]))
                + 0.114 * f64::from(srgb_u8_to_linear(c[2]));
            let l1 = 0.299 * f64::from(srgb_u8_to_linear(rgb[off_n]))
                + 0.587 * f64::from(srgb_u8_to_linear(rgb[off_n + 1]))
                + 0.114 * f64::from(srgb_u8_to_linear(rgb[off_n + 2]));
            grad_sum += (l1 - l0).abs();
        }
    }
    let bg_contrast = ((grad_sum / ((BG_TEX_W * BG_TEX_H) as f64)) * 7.5).clamp(0.26, 0.85);

    // Sample subject ROI median color and validate finite real depth.
    let tb = entry.target_roi.bbox_xyxy_px;
    let cx = (((tb[0] + tb[2]) / 2) as usize).min(ow.saturating_sub(1));
    let cy = (((tb[1] + tb[3]) / 2) as usize).min(oh.saturating_sub(1));
    let coff = (cy * ow + cx) * 3;
    let fg_rgb = [
        rgb[coff].clamp(50, 210),
        rgb[coff + 1].clamp(50, 210),
        rgb[coff + 2].clamp(50, 210),
    ];
    let doff = (cy * ow + cx) * 4;
    let center_d = f64::from(f32::from_le_bytes([
        raw_depth[doff],
        raw_depth[doff + 1],
        raw_depth[doff + 2],
        raw_depth[doff + 3],
    ]));
    let subject_depth_m = if center_d.is_finite() && (0.18..=25.0).contains(&center_d) {
        center_d
    } else {
        entry.target_roi.subject_depth_m.clamp(0.35, 12.0)
    };
    let bg_depth_m = entry
        .background_roi
        .as_ref()
        .map_or((subject_depth_m * 2.1).clamp(3.2, 12.0), |b| {
            b.bg_depth_m.clamp(2.5, 14.0)
        });

    Ok(TrackingSceneEntry {
        id: entry.id.clone(),
        physical_scene_id: entry.physical_scene_id.clone(),
        split: entry.split,
        subject_depth_m,
        bg_depth_m,
        bg_contrast,
        bg_rgb,
        fg_rgb,
    })
}

fn synth_manifest_entry(entry: &RgbdSceneEntry) -> TrackingSceneEntry {
    let h = fnv1a_64(&format!(
        "tracking_manifest:{}:{}:{}",
        entry.split.manifest_token(),
        entry.id,
        entry.image_sha256
    ));
    let mut rng = SimRng::from_seed(h);
    let subject_depth_m = entry.target_roi.subject_depth_m.clamp(0.35, 12.0);
    let bg_depth_m = entry
        .background_roi
        .as_ref()
        .map_or((subject_depth_m * 2.1).clamp(3.2, 12.0), |b| {
            b.bg_depth_m.clamp(2.5, 14.0)
        });
    let bg_contrast = entry
        .background_roi
        .as_ref()
        .map_or(rng.uniform(0.34, 0.68), |b| {
            (b.grad_rms * 3.4).clamp(0.28, 0.80)
        });
    let bg_rgb = synth_bg_canvas(h, bg_contrast);
    let fg_rgb = [
        rng.uniform(72.0, 178.0) as u8,
        rng.uniform(74.0, 174.0) as u8,
        rng.uniform(78.0, 182.0) as u8,
    ];
    TrackingSceneEntry {
        id: entry.id.clone(),
        physical_scene_id: entry.physical_scene_id.clone(),
        split: entry.split,
        subject_depth_m,
        bg_depth_m,
        bg_contrast,
        bg_rgb,
        fg_rgb,
    }
}

fn synth_bg_canvas(seed: u64, contrast: f64) -> Vec<[u8; 3]> {
    let mut rng = SimRng::from_seed(seed ^ 0x51A7_E5C3_9B2D_4F11);
    let base_r = rng.uniform(74.0, 118.0);
    let base_g = rng.uniform(78.0, 122.0);
    let base_b = rng.uniform(82.0, 128.0);
    let amp = (contrast * 34.0).clamp(10.0, 28.0);
    let ph_x = rng.uniform(0.0, 6.0);
    let ph_y = rng.uniform(0.0, 6.0);
    let mut out = Vec::with_capacity(BG_TEX_W * BG_TEX_H);
    for gy in 0..BG_TEX_H {
        let ny = gy as f64 / BG_TEX_H as f64;
        for gx in 0..BG_TEX_W {
            let nx = gx as f64 / BG_TEX_W as f64;
            let wave = ((nx * 9.0 + ph_x).sin() * 0.55 + (ny * 7.0 + ph_y).cos() * 0.45) * amp;
            let sky_lift = (1.0 - ny) * 16.0;
            let r = (base_r + wave + sky_lift * 0.7).round().clamp(24.0, 210.0) as u8;
            let g = (base_g + wave + sky_lift * 0.85).round().clamp(24.0, 214.0) as u8;
            let b = (base_b + wave + sky_lift * 1.1).round().clamp(28.0, 222.0) as u8;
            out.push([r, g, b]);
        }
    }
    out
}

#[inline]
const fn split_tag_bits(split: DatasetSplit) -> u64 {
    match split {
        DatasetSplit::Train => 0x4000_0000_0000_0000,
        DatasetSplit::Val => 0x8000_0000_0000_0000,
        DatasetSplit::LockedHoldout => 0xC000_0000_0000_0000,
    }
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn derive_split_hash(base_seed: u64, split: DatasetSplit, label: &str) -> u64 {
    let raw = fnv1a_64(&format!(
        "gr_tracking_bench_v1:{base_seed}:{}:{label}",
        split.manifest_token()
    ));
    (splitmix64(raw) & 0x3FFF_FFFF_FFFF_FFFF) | split_tag_bits(split)
}

/// Derives a strictly split-disjoint deterministic 64-bit trial seed for
/// `(base_seed, split, camera_id, scenario, shooting_mode, trial_index)`.
///
/// The top two tag bits uniquely partition `Train` (`01`), `Val` (`10`), and
/// `LockedHoldout` (`11`), guaranteeing zero seed overlap across splits.
pub fn derive_trial_seed(
    base_seed: u64,
    split: DatasetSplit,
    camera_id: &str,
    scenario: TrackingScenario,
    shooting_mode: ShootingMode,
    trial_index: usize,
) -> u64 {
    let label = format!(
        "{camera_id}:{}:{}:{trial_index}",
        scenario.slug(),
        shooting_mode.slug()
    );
    derive_split_hash(base_seed, split, &label)
}

/// Fully specified deterministic episode shared identically across all benchmark arms.
#[derive(Debug, Clone)]
pub struct EpisodeSpec {
    pub split: DatasetSplit,
    pub camera_idx: usize,
    pub scenario: TrackingScenario,
    pub shooting_mode: ShootingMode,
    pub crossover_mode: Option<CrossoverSelectMode>,
    pub flat_trap: Option<FlatTrapKind>,
    pub trial_index: usize,
    pub seed: u64,
    pub scene_entry_idx: usize,
    pub ev: f64,
    pub frame_count: usize,
    pub native_hz: f64,
    pub active_hz: f64,
    pub initial_focus_m: f64,
    pub initial_dir: MotorDir,
    /// Optional explicit user tap point `[x, y]` delivered on frame 0.
    pub initial_tap_xy: Option<[f64; 2]>,
    /// Pre-trigger idle-preview duration (`ms`) exercised via `WakeRestGate`.
    pub preview_lead_ms: f64,
}

/// Builds the complete deterministic episode schedule for `(config, bank)`.
pub fn build_episode_specs(
    config: &TrackingBenchConfig,
    bank: &TrackingSceneBank,
) -> Vec<EpisodeSpec> {
    let mut specs = Vec::new();
    let n_scenes = bank.entries.len().max(1);

    for (cam_idx, cam) in config.cameras.iter().enumerate() {
        let mfd_m = (cam.lens.min_focus_distance_m() * 1.20).max(0.25);
        let native_hz = native_af_readout_hz(cam);
        let dyn_frames = dynamic_frame_count(cam);

        for &scenario in &config.scenarios {
            match scenario.suite() {
                TrackingSuite::DynamicTracking => {
                    let count = if scenario == TrackingScenario::PillarAndCrowdCrossover {
                        // Cover all 3 sub-modes (auto, tap_person_1, tap_person_2) evenly.
                        config.trials_per_scenario.max(3)
                    } else {
                        config.trials_per_scenario
                    };
                    for ti in 0..count {
                        let mode = ShootingMode::AfContinuous;
                        let seed = derive_trial_seed(
                            config.seed,
                            config.split,
                            cam.id.as_str(),
                            scenario,
                            mode,
                            ti,
                        );
                        let mut rng = SimRng::from_seed(seed ^ 0x243F_6A88_85A3_08D3);
                        let scene_entry_idx = ((seed as usize).wrapping_add(ti * 7)) % n_scenes;
                        let crossover_mode =
                            if scenario == TrackingScenario::PillarAndCrowdCrossover {
                                Some(CrossoverSelectMode::ALL[ti % 3])
                            } else {
                                None
                            };
                        let ev = match scenario {
                            TrackingScenario::DimCafeWalk => rng.uniform(-0.5, 1.5),
                            TrackingScenario::WalkBehindFence => rng.uniform(8.5, 11.5),
                            TrackingScenario::ErraticSprintAndStop => rng.uniform(9.5, 12.5),
                            TrackingScenario::PillarAndCrowdCrossover => rng.uniform(8.5, 11.5),
                            TrackingScenario::ApproachingWeaveAndPole => rng.uniform(9.0, 12.0),
                            TrackingScenario::WhipPanAndCornerReframe => rng.uniform(8.5, 11.5),
                            _ => 10.0,
                        };
                        let active_hz = effective_readout_hz(cam, ev);
                        let initial_focus_m = if ti % 2 == 0 {
                            rng.uniform(1.1, 1.7).max(mfd_m)
                        } else {
                            rng.uniform(4.5, 8.0)
                        };
                        let initial_dir = if ti % 2 == 0 {
                            MotorDir::Near
                        } else {
                            MotorDir::Far
                        };
                        let initial_tap_xy = match crossover_mode {
                            Some(CrossoverSelectMode::TapPerson1) => {
                                Some(crossover_person_center(0, 0.0, seed))
                            }
                            Some(CrossoverSelectMode::TapPerson2) => {
                                Some(crossover_person_center(1, 0.0, seed))
                            }
                            _ => None,
                        };
                        specs.push(EpisodeSpec {
                            split: config.split,
                            camera_idx: cam_idx,
                            scenario,
                            shooting_mode: mode,
                            crossover_mode,
                            flat_trap: None,
                            trial_index: ti,
                            seed,
                            scene_entry_idx,
                            ev,
                            frame_count: dyn_frames,
                            native_hz,
                            active_hz,
                            initial_focus_m,
                            initial_dir,
                            initial_tap_xy,
                            preview_lead_ms: 400.0,
                        });
                    }
                }
                TrackingSuite::TapAnywhere => {
                    // Cover all 3 shooting modes (AF-S, AF-C, Full-Press Snap), and on
                    // `tap_flat_low_contrast` cover all 4 degenerate surfaces per mode.
                    let base_per_mode = config.trials_per_scenario.div_ceil(3).max(1);
                    let per_mode = if scenario == TrackingScenario::TapFlatLowContrast {
                        base_per_mode.max(4)
                    } else {
                        base_per_mode
                    };
                    let mut ti = 0usize;
                    for &mode in &TAP_SHOOTING_MODES {
                        for sub in 0..per_mode {
                            let seed = derive_trial_seed(
                                config.seed,
                                config.split,
                                cam.id.as_str(),
                                scenario,
                                mode,
                                sub,
                            );
                            let mut rng = SimRng::from_seed(seed ^ 0x1319_8A2E_0370_7344);
                            let scene_entry_idx =
                                ((seed as usize).wrapping_add(ti * 11)) % n_scenes;
                            let flat_trap = if scenario == TrackingScenario::TapFlatLowContrast {
                                Some(FlatTrapKind::ALL[sub % 4])
                            } else {
                                None
                            };
                            let ev = match flat_trap {
                                Some(FlatTrapKind::SmoothSky) => rng.uniform(11.0, 13.5),
                                Some(FlatTrapKind::FlatWall) => rng.uniform(5.5, 9.0),
                                _ => rng.uniform(8.0, 11.5),
                            };
                            let active_hz = effective_readout_hz(cam, ev);
                            let frame_count = match mode {
                                ShootingMode::AfSingle => {
                                    if native_hz >= 200.0 {
                                        96
                                    } else {
                                        48
                                    }
                                }
                                ShootingMode::AfContinuous => {
                                    if native_hz >= 200.0 {
                                        240
                                    } else {
                                        150
                                    }
                                }
                                ShootingMode::FullPressSnap => 12,
                            };
                            let initial_focus_m = match scenario {
                                TrackingScenario::TapDistantBg => {
                                    rng.uniform(0.75, 1.45).max(mfd_m)
                                }
                                TrackingScenario::TapNearFg => rng.uniform(3.5, 7.5),
                                TrackingScenario::TapMidground => {
                                    if sub % 2 == 0 {
                                        rng.uniform(0.65, 1.05).max(mfd_m)
                                    } else {
                                        rng.uniform(6.5, 11.0)
                                    }
                                }
                                TrackingScenario::TapNarrowFenceGap => {
                                    rng.uniform(1.1, 2.0).max(mfd_m)
                                }
                                TrackingScenario::TapFlatLowContrast => rng.uniform(1.6, 3.2),
                                TrackingScenario::TapMovingSubjectWithDistractor => {
                                    rng.uniform(4.2, 7.0)
                                }
                                _ => 2.2,
                            };
                            let tap_xy = initial_tap_point(scenario, flat_trap, seed);
                            specs.push(EpisodeSpec {
                                split: config.split,
                                camera_idx: cam_idx,
                                scenario,
                                shooting_mode: mode,
                                crossover_mode: None,
                                flat_trap,
                                trial_index: ti,
                                seed,
                                scene_entry_idx,
                                ev,
                                frame_count,
                                native_hz,
                                active_hz,
                                initial_focus_m,
                                initial_dir: if sub % 2 == 0 {
                                    MotorDir::Near
                                } else {
                                    MotorDir::Far
                                },
                                initial_tap_xy: Some(tap_xy),
                                preview_lead_ms: 250.0,
                            });
                            ti += 1;
                        }
                    }
                }
            }
        }
    }
    specs
}

// =============================================================================
// Continuous 3D Multi-Event Scene Evaluation (Ground Truth + Forward Render)
// =============================================================================

#[derive(Debug, Clone, Copy)]
pub(super) struct PersonPalette {
    skin: [u8; 3],
    hair: [u8; 3],
    coat: [u8; 3],
    collar: [u8; 3],
}

const PERSON_1_PAL: PersonPalette = PersonPalette {
    skin: [216, 168, 138],
    hair: [38, 30, 26],
    coat: [42, 72, 132],
    collar: [214, 218, 224],
};

const PERSON_2_PAL: PersonPalette = PersonPalette {
    skin: [188, 136, 102],
    hair: [26, 24, 28],
    coat: [176, 88, 42],
    collar: [232, 212, 168],
};

#[derive(Debug, Clone, Copy)]
pub(super) struct PersonActor {
    pub face_box: [f64; 4],
    pub eye_box: [f64; 4],
    pub torso_box: [f64; 4],
    pub body_box: [f64; 4],
    pub z_m: f64,
    pub palette: PersonPalette,
    pub contrast: f64,
    pub in_frame: bool,
}

impl PersonActor {
    fn from_3d(cx: f64, cy_face: f64, z_m: f64, palette: PersonPalette) -> Self {
        let z = z_m.clamp(0.45, 12.0);
        // Apparent pinhole angular size scales inversely with distance.
        let scale = (2.35 / z).clamp(0.38, 1.85);
        let fw = 0.105 * scale;
        let fh = 0.145 * scale;
        let fx0 = cx - 0.5 * fw;
        let fx1 = cx + 0.5 * fw;
        let fy0 = cy_face - 0.5 * fh;
        let fy1 = cy_face + 0.5 * fh;
        let in_frame = cx > 0.03 && cx < 0.97 && cy_face > 0.05 && cy_face < 0.93;
        let clamp01 = |v: f64| v.clamp(0.0, 1.0);
        let face_box = [clamp01(fx0), clamp01(fy0), clamp01(fx1), clamp01(fy1)];
        let eye_box = [
            clamp01(fx0 + 0.22 * fw),
            clamp01(fy0 + 0.36 * fh),
            clamp01(fx0 + 0.46 * fw),
            clamp01(fy0 + 0.54 * fh),
        ];
        let tw = 1.85 * fw;
        let th = 1.95 * fh;
        let torso_box = [
            clamp01(cx - 0.5 * tw),
            clamp01(fy1 - 0.04 * fh),
            clamp01(cx + 0.5 * tw),
            clamp01(fy1 + th),
        ];
        let body_box = [
            face_box[0].min(torso_box[0]),
            face_box[1],
            face_box[2].max(torso_box[2]),
            torso_box[3],
        ];
        Self {
            face_box,
            eye_box,
            torso_box,
            body_box,
            z_m: z,
            palette,
            contrast: 0.72,
            in_frame,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum ObstacleGeom {
    /// Solid opaque vertical pillar or streetlamp pole (`x in [x0, x1]`).
    SolidColumn {
        x0: f64,
        x1: f64,
        z_m: f64,
        rgb: [u8; 3],
    },
    /// Thin periodic foreground chain-link fence & branch filaments (optional central clear gap).
    ThinFenceMesh {
        z_m: f64,
        pitch: f64,
        bar_half_w: f64,
        gap_center: Option<([f64; 2], f64)>,
        rgb: [u8; 3],
    },
    /// Nearer architectural/foliage edge intruding adjacent to a tapped background point.
    NearEdgePanel {
        box_xyxy: [f64; 4],
        z_m: f64,
        rgb: [u8; 3],
    },
}

#[derive(Debug, Clone, Copy)]
pub(super) enum PatchPattern {
    /// Distinctive 2D corner + crossbar landmark (strong Shi-Tomasi `lambda_min` & unique PSR).
    Landmark2D { rgb_a: [u8; 3], rgb_b: [u8; 3] },
    /// Uniform low-contrast painted wall.
    FlatWall { rgb: [u8; 3] },
    /// Smooth vertical/diagonal sky luminance and chroma gradient.
    SmoothSky,
    /// Pure 1D horizontal blinds/windowsill edge (aperture problem + 1D horizontal PDAF blind).
    OneDimHorizontalEdge { rgb_hi: [u8; 3], rgb_lo: [u8; 3] },
    /// Periodic high-contrast vertical architectural stripes (self-similar + phase alias).
    RepeatingStripes { period: f64 },
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PatchTarget {
    pub box_xyxy: [f64; 4],
    pub anchor_xy: [f64; 2],
    pub z_m: f64,
    pub pattern: PatchPattern,
    pub focusable: bool,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct BokehDisc {
    pub cx: f64,
    pub cy: f64,
    pub radius: f64,
    pub z_m: f64,
    pub rgb: [u8; 3],
}

/// Complete physical 3D world state at one frame (owned strictly by plant/runner).
#[derive(Debug, Clone, Copy)]
pub(super) struct WorldFrame {
    pub segment_id: u8,
    pub ev: f64,
    pub gyro_rad_s: [f64; 2],
    pub pan_offset_xy: [f64; 2],
    pub bg_z_m: f64,
    pub bg_contrast: f64,
    pub primary_person: Option<PersonActor>,
    pub secondary_person: Option<PersonActor>,
    pub patch_target: Option<PatchTarget>,
    pub obstacle: Option<ObstacleGeom>,
    pub bokeh: [Option<BokehDisc>; 3],
    pub is_tap_tracked: bool,
    pub stop_event: Option<GtStopEvent>,
}

fn crossover_person_center(which: u8, tau: f64, seed: u64) -> [f64; 2] {
    let jit = (((seed >> 12) & 0xFF) as f64 / 255.0 - 0.5) * 0.025;
    // Two-leg out-and-back walk: P1 goes left->right then right->left;
    // P2 goes right->left then left->right. Both cross the pillar at x~0.35
    // AND cross each other near x~0.54 on both legs (swapping front/back depth on leg 2!).
    let u = if tau < 0.56 {
        (tau / 0.56).clamp(0.0, 1.0)
    } else {
        (1.0 - (tau - 0.56) / 0.44).clamp(0.0, 1.0)
    };
    let s = smoothstep(u);
    match which {
        0 => [
            (0.18 + 0.64 * s + jit).clamp(0.12, 0.88),
            (0.41 + 0.015 * (tau * 12.0).sin()).clamp(0.22, 0.68),
        ],
        _ => [
            (0.84 - 0.64 * s - jit).clamp(0.12, 0.88),
            (0.42 + 0.015 * (tau * 11.0 + 1.1).sin()).clamp(0.22, 0.68),
        ],
    }
}

fn initial_tap_point(
    scenario: TrackingScenario,
    flat_trap: Option<FlatTrapKind>,
    seed: u64,
) -> [f64; 2] {
    let mut rng = SimRng::from_seed(seed ^ 0xA409_3822_299F_31D0);
    match scenario {
        TrackingScenario::TapDistantBg => {
            if (seed >> 8) & 1 == 0 {
                [rng.uniform(0.62, 0.78), rng.uniform(0.26, 0.42)]
            } else {
                [rng.uniform(0.22, 0.38), rng.uniform(0.28, 0.44)]
            }
        }
        TrackingScenario::TapMidground => [rng.uniform(0.32, 0.68), rng.uniform(0.34, 0.64)],
        TrackingScenario::TapNearFg => [rng.uniform(0.34, 0.66), rng.uniform(0.44, 0.66)],
        TrackingScenario::TapFlatLowContrast => match flat_trap {
            Some(FlatTrapKind::SmoothSky) => [rng.uniform(0.74, 0.86), rng.uniform(0.18, 0.28)],
            Some(FlatTrapKind::FlatWall) => [rng.uniform(0.36, 0.64), rng.uniform(0.36, 0.62)],
            Some(FlatTrapKind::OneDimEdge) => [rng.uniform(0.38, 0.62), 0.48],
            Some(FlatTrapKind::RepeatingStripes) | None => {
                [rng.uniform(0.38, 0.62), rng.uniform(0.38, 0.60)]
            }
        },
        TrackingScenario::TapNarrowFenceGap => [0.50, 0.46],
        TrackingScenario::TapMovingSubjectWithDistractor => {
            let jx = rng.uniform(-0.02, 0.02);
            [0.26 + jx, 0.42]
        }
        _ => [0.50, 0.50],
    }
}

#[inline]
fn smoothstep(u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp(a: f64, b: f64, u: f64) -> f64 {
    a + (b - a) * u.clamp(0.0, 1.0)
}

/// Evaluates the exact continuous 3D world state at `(frame_idx, t_ms)` for `spec`.
pub(super) fn sample_world_frame(
    profile: &CameraProfile,
    aperture_f: f64,
    spec: &EpisodeSpec,
    scene: &TrackingSceneEntry,
    frame_idx: usize,
    t_ms: f64,
    total_dur_ms: f64,
) -> WorldFrame {
    let tau = if spec.frame_count > 1 {
        (frame_idx as f64) / ((spec.frame_count - 1) as f64)
    } else {
        0.0
    };
    let t_s = t_ms * 1e-3;
    let mfd_safe = (profile.lens.min_focus_distance_m() * 1.22).max(0.30);
    let j1 = (((spec.seed >> 16) & 0xFF) as f64 / 255.0 - 0.5) * 0.06;
    let j2 = (((spec.seed >> 24) & 0xFF) as f64 / 255.0 - 0.5) * 0.14;
    let dist_to_ext = |d: f64| VideoSceneSpec::dist_to_ext_um(profile, aperture_f, d);

    let mut wf = WorldFrame {
        segment_id: 0,
        ev: spec.ev,
        gyro_rad_s: [0.0, 0.0],
        pan_offset_xy: [0.0, 0.0],
        bg_z_m: scene.bg_depth_m.clamp(5.0, 12.0),
        bg_contrast: scene.bg_contrast,
        primary_person: None,
        secondary_person: None,
        patch_target: None,
        obstacle: None,
        bokeh: [None, None, None],
        is_tap_tracked: spec.initial_tap_xy.is_some(),
        stop_event: None,
    };

    match spec.scenario {
        TrackingScenario::ErraticSprintAndStop => {
            // Flagship multi-event profile:
            // [0.00..0.10] ready at 4.20 m
            // [0.10..0.32] aggressive approach sprint 4.20 m -> 0.95 m + zig-zag
            // [0.32..0.48] abrupt dead stop #1 at 0.95 m (approach_sign = +1)
            // [0.48..0.68] fast recede burst 0.95 m -> 4.10 m + lateral reversal
            // [0.68..0.80] abrupt dead stop #2 at 4.10 m (approach_sign = -1)
            // [0.80..0.91] final surge 4.10 m -> 1.15 m
            // [0.91..1.00] abrupt dead stop #3 at 1.15 m (approach_sign = +1)
            let z_far = 4.20_f64;
            let z_near = 0.95_f64.max(mfd_safe);
            let z_far2 = 4.10_f64;
            let z_mid = 1.15_f64.max(mfd_safe);
            let (z_m, stop_ev) = if tau < 0.10 {
                (z_far, None)
            } else if tau < 0.32 {
                (lerp(z_far, z_near, (tau - 0.10) / 0.22), None)
            } else if tau < 0.48 {
                (
                    z_near,
                    Some(GtStopEvent {
                        stop_id: 1,
                        t_stop_ms: 0.32 * total_dur_ms,
                        z_stop_ext_um: dist_to_ext(z_near),
                        approach_sign: 1.0,
                    }),
                )
            } else if tau < 0.68 {
                (lerp(z_near, z_far2, (tau - 0.48) / 0.20), None)
            } else if tau < 0.80 {
                (
                    z_far2,
                    Some(GtStopEvent {
                        stop_id: 2,
                        t_stop_ms: 0.68 * total_dur_ms,
                        z_stop_ext_um: dist_to_ext(z_far2),
                        approach_sign: -1.0,
                    }),
                )
            } else if tau < 0.91 {
                (lerp(z_far2, z_mid, (tau - 0.80) / 0.11), None)
            } else {
                (
                    z_mid,
                    Some(GtStopEvent {
                        stop_id: 3,
                        t_stop_ms: 0.91 * total_dur_ms,
                        z_stop_ext_um: dist_to_ext(z_mid),
                        approach_sign: 1.0,
                    }),
                )
            };
            // Piecewise-smooth lateral zig-zag matching the sprint and halting cleanly at stops.
            let cx = if tau < 0.10 {
                0.48 + j1
            } else if tau < 0.32 {
                let u = (tau - 0.10) / 0.22;
                0.48 + j1 + 0.22 * (u * std::f64::consts::PI * 1.5).sin()
            } else if tau < 0.48 {
                0.26 + j1
            } else if tau < 0.68 {
                lerp(0.26 + j1, 0.74 + j1, smoothstep((tau - 0.48) / 0.20))
            } else if tau < 0.80 {
                0.74 + j1
            } else if tau < 0.91 {
                lerp(0.74 + j1, 0.46 + j1, smoothstep((tau - 0.80) / 0.11))
            } else {
                0.46 + j1
            };
            let cy = (0.42 + 0.025 * (tau * 10.0).sin()).clamp(0.26, 0.62);
            wf.primary_person = Some(PersonActor::from_3d(cx, cy, z_m, PERSON_1_PAL));
            wf.stop_event = stop_ev;
            wf.bg_z_m = 8.5;
        }

        TrackingScenario::PillarAndCrowdCrossover => {
            let c1 = crossover_person_center(0, tau, spec.seed);
            let c2 = crossover_person_center(1, tau, spec.seed);
            // Leg 1 (tau < 0.56): P1 at ~2.65 m (farther), P2 at ~1.58 m (closer) -> P1 passes behind P2!
            // Transition [0.50..0.64]: smooth depth exchange at turnaround -> on leg 2 P1 is at ~1.62 m
            // and P2 at ~2.72 m so P2 ALSO passes behind P1! Both also pass behind the 0.98 m pillar!
            let swap_u = smoothstep((tau - 0.50) / 0.14);
            let z1 = lerp(2.65, 1.62, swap_u).max(mfd_safe);
            let z2 = lerp(1.58, 2.72, swap_u).max(mfd_safe);
            let p1 = PersonActor::from_3d(c1[0], c1[1], z1, PERSON_1_PAL);
            let p2 = PersonActor::from_3d(c2[0], c2[1], z2, PERSON_2_PAL);
            match spec.crossover_mode.unwrap_or(CrossoverSelectMode::Auto) {
                CrossoverSelectMode::Auto | CrossoverSelectMode::TapPerson1 => {
                    wf.primary_person = Some(p1);
                    wf.secondary_person = Some(p2);
                }
                CrossoverSelectMode::TapPerson2 => {
                    wf.primary_person = Some(p2);
                    wf.secondary_person = Some(p1);
                }
            }
            // Solid architectural pillar at z = 0.98 m (`x in [0.33, 0.42]`).
            wf.obstacle = Some(ObstacleGeom::SolidColumn {
                x0: 0.33,
                x1: 0.42,
                z_m: 0.98_f64.max(mfd_safe),
                rgb: [122, 118, 112],
            });
            wf.bg_z_m = 7.8;
        }

        TrackingScenario::WalkBehindFence => {
            // Continuous 3D lateral + depth walk (`3.40 m <-> 1.45 m`) behind thin foreground fence.
            let cx = (0.24 + 0.52 * (0.5 - 0.5 * (tau * std::f64::consts::PI * 1.6).cos()) + j1)
                .clamp(0.18, 0.82);
            let cy = (0.43 + 0.03 * (tau * 8.0).sin()).clamp(0.28, 0.60);
            let z_m = (2.42 + 0.96 * (tau * std::f64::consts::PI * 1.8).cos() + j2 * 0.4)
                .clamp(1.42_f64.max(mfd_safe), 3.45);
            wf.primary_person = Some(PersonActor::from_3d(cx, cy, z_m, PERSON_1_PAL));
            wf.obstacle = Some(ObstacleGeom::ThinFenceMesh {
                z_m: 0.92_f64.max(mfd_safe),
                pitch: 0.055,
                bar_half_w: 0.0068,
                gap_center: None,
                rgb: [186, 192, 196],
            });
            wf.bg_z_m = 8.2;
        }

        TrackingScenario::DimCafeWalk => {
            // EV -0.5..+1.5 low-light 3D motion + handheld tremor + warm specular bokeh bulbs.
            let tremor_yaw = 0.16 * (t_s * 17.0).sin() + 0.09 * (t_s * 29.0 + 0.7).cos();
            let tremor_pitch = 0.13 * (t_s * 13.0 + 0.4).cos();
            wf.gyro_rad_s = [tremor_yaw, tremor_pitch];
            let cx =
                (0.50 + 0.24 * (tau * std::f64::consts::PI * 1.8).sin() + j1).clamp(0.20, 0.80);
            let cy = (0.44 + 0.025 * (tau * 7.0).cos()).clamp(0.30, 0.60);
            let z_m = (2.18 + 0.78 * (tau * std::f64::consts::PI * 1.5).cos() + j2 * 0.3)
                .clamp(1.32_f64.max(mfd_safe), 3.05);
            wf.primary_person = Some(PersonActor::from_3d(cx, cy, z_m, PERSON_1_PAL));
            wf.bg_z_m = 6.4;
            wf.bokeh = [
                Some(BokehDisc {
                    cx: 0.36,
                    cy: 0.34,
                    radius: 0.055,
                    z_m: 6.2,
                    rgb: [252, 218, 138],
                }),
                Some(BokehDisc {
                    cx: 0.62,
                    cy: 0.32,
                    radius: 0.060,
                    z_m: 6.8,
                    rgb: [250, 196, 112],
                }),
                Some(BokehDisc {
                    cx: 0.50,
                    cy: 0.38,
                    radius: 0.048,
                    z_m: 5.9,
                    rgb: [245, 224, 162],
                }),
            ];
        }

        TrackingScenario::ApproachingWeaveAndPole => {
            // Continuous 3D approach (3.95 m -> 1.08 m) + lateral weave across a narrow 0.90 m pole.
            let z_m = lerp(3.95, 1.08_f64.max(mfd_safe), tau);
            let cx = (0.24 + 0.54 * tau + 0.075 * (tau * std::f64::consts::PI * 3.0).sin())
                .clamp(0.16, 0.86);
            let cy = (0.42 + 0.02 * (tau * 9.0).sin()).clamp(0.28, 0.58);
            wf.primary_person = Some(PersonActor::from_3d(cx, cy, z_m, PERSON_1_PAL));
            wf.obstacle = Some(ObstacleGeom::SolidColumn {
                x0: 0.485,
                x1: 0.575,
                z_m: 0.90_f64.max(mfd_safe),
                rgb: [62, 68, 74],
            });
            wf.bg_z_m = 9.0;
        }

        TrackingScenario::WhipPanAndCornerReframe => {
            // [0.00..0.18] center acquisition inside PDAF at 2.35 m
            // [0.18..0.44] smooth operator reframe panning subject across PDAF boundary to outer corner (0.86, 0.34)
            // [0.44..0.64] hold in phase-blind outer corner (gentle subject depth drift 2.25 -> 1.95 m)
            // [0.64..0.74] fast gyro whip-pan (> 4.8 rad/s, subject exits frame `in_frame = false`)
            // [0.74..1.00] recovery onto newly framed subject (`segment_id = 1`) at 1.55 m with gentle walk
            let dur_s = (total_dur_ms * 1e-3).max(1.0);
            let fov_x =
                2.0 * (0.5 * profile.sensor().width_mm / profile.lens.focal_length_mm).atan();
            let fov_y =
                2.0 * (0.5 * profile.sensor().height_mm / profile.lens.focal_length_mm).atan();
            if tau < 0.18 {
                wf.primary_person = Some(PersonActor::from_3d(0.50, 0.44, 2.35, PERSON_1_PAL));
            } else if tau < 0.44 {
                let u = (tau - 0.18) / 0.26;
                let s = smoothstep(u);
                let ds_dt = 6.0 * u * (1.0 - u) / (0.26 * dur_s);
                let cx = lerp(0.50, 0.86, s);
                let cy = lerp(0.44, 0.34, s);
                // Camera pans left and tilts down (`omega_pitch < 0`) so subject shifts right (+x)
                // and up (-y); `omega_pitch > 0` corresponds to +y image shift (`GyroSample`).
                let yaw = -0.36 * fov_x.max(0.35) * ds_dt;
                let pitch = -0.10 * fov_y.max(0.25) * ds_dt;
                wf.gyro_rad_s = [yaw, pitch];
                wf.pan_offset_xy = [cx - 0.50, cy - 0.44];
                let theta = ((cx - 0.50) * fov_x).hypot((cy - 0.44) * fov_y);
                let z_plane = (2.35 * theta.cos().clamp(0.82, 1.0)).max(mfd_safe);
                wf.primary_person = Some(PersonActor::from_3d(cx, cy, z_plane, PERSON_1_PAL));
            } else if tau < 0.64 {
                let u = (tau - 0.44) / 0.20;
                let z_m = lerp(2.22, 1.92, u).max(mfd_safe);
                wf.pan_offset_xy = [0.36, -0.10];
                wf.primary_person = Some(PersonActor::from_3d(0.86, 0.34, z_m, PERSON_1_PAL));
            } else if tau < 0.74 {
                // High-rate whip-pan: subject out of frame.
                wf.gyro_rad_s = [5.2, -0.6];
                wf.pan_offset_xy = [0.85, -0.18];
                wf.primary_person = None;
            } else {
                wf.segment_id = 1;
                let u = (tau - 0.74) / 0.26;
                let cx = lerp(0.46, 0.58, smoothstep(u));
                let z_m = lerp(1.52, 1.78, u).max(mfd_safe);
                wf.pan_offset_xy = [-0.22, 0.04];
                wf.primary_person = Some(PersonActor::from_3d(cx, 0.43, z_m, PERSON_2_PAL));
            }
            wf.bg_z_m = 8.4;
        }

        // =====================================================================
        // Suite B: 6 Arbitrary Tap-Anywhere Scenarios (AF-S + AF-C + Snap)
        // =====================================================================
        TrackingScenario::TapDistantBg => {
            let tap0 = spec.initial_tap_xy.unwrap_or([0.68, 0.34]);
            let (pan_xy, gyro) = gentle_handheld_pan(profile, spec.shooting_mode, t_s);
            wf.gyro_rad_s = gyro;
            wf.pan_offset_xy = pan_xy;
            let anchor = [
                (tap0[0] + pan_xy[0]).clamp(0.08, 0.92),
                (tap0[1] + pan_xy[1]).clamp(0.08, 0.92),
            ];
            let z_bg = (7.2 + j2 * 8.0).clamp(5.8, 10.5);
            wf.bg_z_m = z_bg;
            wf.patch_target = Some(PatchTarget {
                box_xyxy: centered_box(anchor, 0.11, 0.12),
                anchor_xy: anchor,
                z_m: z_bg,
                pattern: PatchPattern::Landmark2D {
                    rgb_a: [212, 206, 194],
                    rgb_b: [56, 62, 74],
                },
                focusable: true,
            });
            // Peripheral nearer architectural edge at 1.45 m intruding near the outer side of the tap box.
            let edge_box = if anchor[0] >= 0.5 {
                [
                    (anchor[0] + 0.036).clamp(0.0, 0.96),
                    (anchor[1] - 0.14).clamp(0.0, 0.90),
                    (anchor[0] + 0.16).clamp(0.04, 1.0),
                    (anchor[1] + 0.16).clamp(0.06, 1.0),
                ]
            } else {
                [
                    (anchor[0] - 0.16).clamp(0.0, 0.96),
                    (anchor[1] - 0.14).clamp(0.0, 0.90),
                    (anchor[0] - 0.036).clamp(0.04, 1.0),
                    (anchor[1] + 0.16).clamp(0.06, 1.0),
                ]
            };
            wf.obstacle = Some(ObstacleGeom::NearEdgePanel {
                box_xyxy: edge_box,
                z_m: 1.45_f64.max(mfd_safe),
                rgb: [152, 92, 58],
            });
        }

        TrackingScenario::TapMidground => {
            let tap0 = spec.initial_tap_xy.unwrap_or([0.48, 0.48]);
            let (pan_xy, gyro) = gentle_handheld_pan(profile, spec.shooting_mode, t_s);
            wf.gyro_rad_s = gyro;
            wf.pan_offset_xy = pan_xy;
            let anchor = [
                (tap0[0] + pan_xy[0]).clamp(0.10, 0.90),
                (tap0[1] + pan_xy[1]).clamp(0.10, 0.90),
            ];
            let z_mid = (2.55 + j2 * 2.8).clamp(2.05, 3.45);
            wf.bg_z_m = 8.4;
            wf.patch_target = Some(PatchTarget {
                box_xyxy: centered_box(anchor, 0.11, 0.12),
                anchor_xy: anchor,
                z_m: z_mid,
                pattern: PatchPattern::Landmark2D {
                    rgb_a: scene.fg_rgb,
                    rgb_b: [36, 44, 58],
                },
                focusable: true,
            });
        }

        TrackingScenario::TapNearFg => {
            let tap0 = spec.initial_tap_xy.unwrap_or([0.50, 0.54]);
            let (pan_xy, gyro) = gentle_handheld_pan(profile, spec.shooting_mode, t_s);
            wf.gyro_rad_s = gyro;
            wf.pan_offset_xy = pan_xy;
            let anchor = [
                (tap0[0] + pan_xy[0]).clamp(0.10, 0.90),
                (tap0[1] + pan_xy[1]).clamp(0.10, 0.90),
            ];
            let z_near = (0.72 + j2 * 0.8).clamp(0.52_f64.max(mfd_safe), 0.94);
            wf.bg_z_m = 6.2;
            wf.bg_contrast = 0.78; // Busy high-contrast street background around compact near object.
            wf.patch_target = Some(PatchTarget {
                box_xyxy: centered_box(anchor, 0.10, 0.11),
                anchor_xy: anchor,
                z_m: z_near,
                pattern: PatchPattern::Landmark2D {
                    rgb_a: [218, 174, 72],
                    rgb_b: [48, 38, 34],
                },
                focusable: true,
            });
        }

        TrackingScenario::TapFlatLowContrast => {
            let trap = spec.flat_trap.unwrap_or(FlatTrapKind::FlatWall);
            let tap0 = spec.initial_tap_xy.unwrap_or([0.50, 0.48]);
            let (pan_xy, gyro) = gentle_handheld_pan(profile, spec.shooting_mode, t_s);
            wf.gyro_rad_s = gyro;
            wf.pan_offset_xy = pan_xy;
            let anchor = [
                (tap0[0] + pan_xy[0]).clamp(0.08, 0.92),
                (tap0[1] + pan_xy[1]).clamp(0.08, 0.92),
            ];
            let z_surface = 2.60;
            wf.bg_z_m = z_surface;
            let (pattern, focusable, bg_c) = match trap {
                FlatTrapKind::FlatWall => (
                    PatchPattern::FlatWall {
                        rgb: [154, 152, 148],
                    },
                    false,
                    0.0,
                ),
                FlatTrapKind::SmoothSky => (PatchPattern::SmoothSky, false, 0.0),
                FlatTrapKind::OneDimEdge => (
                    PatchPattern::OneDimHorizontalEdge {
                        rgb_hi: [214, 212, 206],
                        rgb_lo: [54, 58, 66],
                    },
                    true,
                    0.55,
                ),
                FlatTrapKind::RepeatingStripes => {
                    (PatchPattern::RepeatingStripes { period: 0.032 }, true, 0.72)
                }
            };
            wf.bg_contrast = bg_c;
            wf.patch_target = Some(PatchTarget {
                box_xyxy: centered_box(anchor, 0.12, 0.12),
                anchor_xy: anchor,
                z_m: z_surface,
                pattern,
                focusable,
            });
        }

        TrackingScenario::TapNarrowFenceGap => {
            let tap0 = spec.initial_tap_xy.unwrap_or([0.50, 0.46]);
            let (pan_xy, gyro) = gentle_handheld_pan(profile, spec.shooting_mode, t_s);
            wf.gyro_rad_s = gyro;
            wf.pan_offset_xy = pan_xy;
            let anchor = [
                (tap0[0] + pan_xy[0]).clamp(0.12, 0.88),
                (tap0[1] + pan_xy[1]).clamp(0.12, 0.88),
            ];
            let z_bg = (5.1 + j2 * 4.0).clamp(4.2, 6.4);
            wf.bg_z_m = z_bg;
            wf.patch_target = Some(PatchTarget {
                box_xyxy: centered_box(anchor, 0.12, 0.12),
                anchor_xy: anchor,
                z_m: z_bg,
                pattern: PatchPattern::Landmark2D {
                    rgb_a: [208, 198, 178],
                    rgb_b: [52, 66, 82],
                },
                focusable: true,
            });
            // Foreground fence at 0.94 m with a narrow clear gap centered on world-space `tap0`
            // (which projects to screen-space `tap0 + pan_xy == anchor`), surrounded by fence bars.
            wf.obstacle = Some(ObstacleGeom::ThinFenceMesh {
                z_m: 0.94_f64.max(mfd_safe),
                pitch: 0.046,
                bar_half_w: 0.0072,
                gap_center: Some((tap0, 0.024)),
                rgb: [192, 196, 200],
            });
        }

        TrackingScenario::TapMovingSubjectWithDistractor => {
            let tap0 = spec.initial_tap_xy.unwrap_or([0.26, 0.42]);
            let move_u = match spec.shooting_mode {
                ShootingMode::AfContinuous => tau,
                ShootingMode::AfSingle => (tau * 0.35).min(0.35),
                ShootingMode::FullPressSnap => (tau * 0.08).min(0.08),
            };
            let cx1 = lerp(tap0[0], 0.76, smoothstep(move_u));
            let cy1 = (tap0[1] + 0.015 * (move_u * 8.0).sin()).clamp(0.24, 0.64);
            let z1 = lerp(2.65, 2.05, move_u).max(mfd_safe);
            // Closer opposite-direction distractor person at 1.48 m crossing right in front!
            let cx2 = lerp(0.76, 0.24, smoothstep(move_u));
            let z2 = 1.48_f64.max(mfd_safe);
            wf.primary_person = Some(PersonActor::from_3d(cx1, cy1, z1, PERSON_1_PAL));
            wf.secondary_person = Some(PersonActor::from_3d(cx2, 0.43, z2, PERSON_2_PAL));
            wf.bg_z_m = 7.6;
        }
    }

    wf
}

fn gentle_handheld_pan(
    profile: &CameraProfile,
    mode: ShootingMode,
    t_s: f64,
) -> ([f64; 2], [f64; 2]) {
    if !matches!(mode, ShootingMode::AfContinuous) {
        return ([0.0, 0.0], [0.0, 0.0]);
    }
    // Smooth, small rotational sway (`±0.03` norm) with exact matching pinhole gyro rates.
    let w = 2.1_f64;
    let ax = 0.028_f64;
    let ay = 0.016_f64;
    let dx = ax * (w * t_s).sin();
    let dy = ay * (0.8 * w * t_s).sin();
    let vx = ax * w * (w * t_s).cos();
    let vy = ay * 0.8 * w * (0.8 * w * t_s).cos();
    let fl = profile.lens.focal_length_mm.max(1.0);
    let sw = profile.sensor().width_mm.max(1.0);
    let sh = profile.sensor().height_mm.max(1.0);
    // Subject shifting +dx on sensor corresponds to camera yawing -dx * sw / fl.
    let yaw = -vx * (sw / fl);
    let pitch = vy * (sh / fl);
    ([dx, dy], [yaw, pitch])
}

#[inline]
fn centered_box(c: [f64; 2], w: f64, h: f64) -> [f64; 4] {
    [
        (c[0] - 0.5 * w).clamp(0.0, 0.98),
        (c[1] - 0.5 * h).clamp(0.0, 0.98),
        (c[0] + 0.5 * w).clamp(0.02, 1.0),
        (c[1] + 0.5 * h).clamp(0.02, 1.0),
    ]
}

/// Builds the sealed post-hoc [`GtFrame`] from `WorldFrame` (never exposed to causal arms).
pub(super) fn build_gt_frame(profile: &CameraProfile, aperture_f: f64, wf: &WorldFrame) -> GtFrame {
    let dist_to_ext = |d: f64| VideoSceneSpec::dist_to_ext_um(profile, aperture_f, d);
    let mut distractors: [Option<GtDistractor>; MAX_GT_DISTRACTORS] = [None, None, None];
    let mut di = 0usize;

    if let Some(sec) = wf.secondary_person {
        if sec.in_frame && di < MAX_GT_DISTRACTORS {
            distractors[di] = Some(GtDistractor {
                kind: DistractorKind::OtherPerson,
                box_xyxy: sec.face_box,
                body_box: Some(sec.body_box),
                z_m: sec.z_m,
                z_ext_um: dist_to_ext(sec.z_m),
                opacity: 1.0,
            });
            di += 1;
        }
    }

    if let Some(obs) = wf.obstacle {
        if di < MAX_GT_DISTRACTORS {
            distractors[di] = Some(match obs {
                ObstacleGeom::SolidColumn { x0, x1, z_m, .. } => GtDistractor {
                    kind: DistractorKind::ForegroundObstacle,
                    box_xyxy: [x0, 0.0, x1, 1.0],
                    body_box: None,
                    z_m,
                    z_ext_um: dist_to_ext(z_m),
                    opacity: 1.0,
                },
                ObstacleGeom::ThinFenceMesh {
                    z_m,
                    pitch,
                    bar_half_w,
                    gap_center,
                    ..
                } => {
                    let bar_frac = (2.0 * bar_half_w / pitch.max(0.01)).clamp(0.10, 0.45);
                    // Combined two-axis diamond/grid mesh geometric coverage (stays < 0.48 so target stays visible).
                    let mesh_op = if gap_center.is_some() {
                        (bar_frac * 1.15).clamp(0.18, 0.36)
                    } else {
                        (1.0 - (1.0 - bar_frac) * (1.0 - 0.65 * bar_frac)).clamp(0.22, 0.42)
                    };
                    GtDistractor {
                        kind: DistractorKind::ForegroundObstacle,
                        box_xyxy: [0.0, 0.0, 1.0, 1.0],
                        body_box: None,
                        z_m,
                        z_ext_um: dist_to_ext(z_m),
                        opacity: mesh_op,
                    }
                }
                ObstacleGeom::NearEdgePanel { box_xyxy, z_m, .. } => GtDistractor {
                    kind: DistractorKind::ForegroundObstacle,
                    box_xyxy,
                    body_box: None,
                    z_m,
                    z_ext_um: dist_to_ext(z_m),
                    opacity: 1.0,
                },
            });
            let _ = di + 1;
        }
    }

    if let Some(p) = wf.primary_person {
        let vis = if p.in_frame {
            compute_z_buffered_visible_frac(p.face_box, p.z_m, &distractors)
        } else {
            0.0
        };
        let tap_anchor_xy = if wf.is_tap_tracked && p.in_frame {
            Some([
                0.5 * (p.face_box[0] + p.face_box[2]),
                0.5 * (p.face_box[1] + p.face_box[3]),
            ])
        } else {
            None
        };
        GtFrame {
            segment_id: wf.segment_id,
            in_frame: p.in_frame,
            focusable: true,
            target_box: p.face_box,
            target_eye_box: Some(p.eye_box),
            target_body_box: Some(p.body_box),
            z_gt_m: p.z_m,
            z_gt_ext_um: dist_to_ext(p.z_m),
            visible_frac: vis,
            distractors,
            tap_anchor_xy,
            stop_event: wf.stop_event,
        }
    } else if let Some(pt) = wf.patch_target {
        let vis = compute_z_buffered_visible_frac(pt.box_xyxy, pt.z_m, &distractors);
        GtFrame {
            segment_id: wf.segment_id,
            in_frame: true,
            focusable: pt.focusable,
            target_box: pt.box_xyxy,
            target_eye_box: None,
            target_body_box: None,
            z_gt_m: pt.z_m,
            z_gt_ext_um: dist_to_ext(pt.z_m),
            visible_frac: vis,
            distractors,
            tap_anchor_xy: Some(pt.anchor_xy),
            stop_event: wf.stop_event,
        }
    } else {
        // Target exited frame (e.g. mid whip-pan).
        GtFrame {
            segment_id: wf.segment_id,
            in_frame: false,
            focusable: false,
            target_box: [0.0, 0.0, 0.0, 0.0],
            target_eye_box: None,
            target_body_box: None,
            z_gt_m: wf.bg_z_m,
            z_gt_ext_um: dist_to_ext(wf.bg_z_m),
            visible_frac: 0.0,
            distractors,
            tap_anchor_xy: None,
            stop_event: None,
        }
    }
}

// =============================================================================
// Z-Buffered Surface Query (drives BOTH 128x96 RGB8 and 16x16 Optical Readout)
// =============================================================================

#[derive(Debug, Clone, Copy)]
struct SurfaceHit {
    rgb: [u8; 3],
    z_m: f64,
    contrast: f64,
    /// Horizontal-gradient share in `[0, 1]` (`0.0` = pure horizontal lines, invisible to 1D-H PDAF).
    hv_ratio: f64,
    /// True when surface produces periodic multi-peak phase aliasing.
    periodic_alias: bool,
    /// ADC specular clip fraction in `[0, 1]`.
    clipped: f64,
    /// Layer tag used ONLY inside plant to cluster distinct depth planes into multi-peak phase curves.
    plane_slot: u8,
    /// True strictly when ray hits target surface (used ONLY inside `OracleTrackingHint` builder).
    is_primary_target: bool,
    /// True strictly when ray hits a closer foreground obstacle/distractor (oracle mask only).
    is_foreground_occluder: bool,
}

#[inline]
fn fence_hits(
    nx: f64,
    ny: f64,
    pitch: f64,
    bar_half_w: f64,
    gap_center: Option<([f64; 2], f64)>,
) -> bool {
    if let Some((gc, gr)) = gap_center {
        if (nx - gc[0]).abs() <= gr && (ny - gc[1]).abs() <= gr {
            return false;
        }
    }
    let p = pitch.max(0.02);
    let u = (nx + 0.55 * ny).rem_euclid(p);
    let v = (nx - 0.55 * ny + 10.0 * p).rem_euclid(p);
    let d1 = u.min(p - u);
    let d2 = v.min(p - v);
    d1 <= bar_half_w || d2 <= bar_half_w * 0.85
}

fn sample_person_pixel(nx: f64, ny: f64, actor: &PersonActor) -> Option<[u8; 3]> {
    if !actor.in_frame {
        return None;
    }
    let [fx0, fy0, fx1, fy1] = actor.face_box;
    let fw = (fx1 - fx0).max(1e-4);
    let fh = (fy1 - fy0).max(1e-4);
    if nx >= fx0 && nx <= fx1 && ny >= fy0 && ny <= fy1 {
        let u = (nx - fx0) / fw;
        let v = (ny - fy0) / fh;
        let ell = ((u - 0.5) / 0.49).powi(2) + ((v - 0.5) / 0.50).powi(2);
        if ell <= 1.0 {
            if v < 0.23 || (v < 0.40 && !(0.15..=0.85).contains(&u)) {
                return Some(actor.palette.hair);
            }
            // Eyes (high 2D micro-contrast for eye detection & autofocus).
            for ecx in [0.34_f64, 0.66_f64] {
                let ex = (u - ecx) / 0.11;
                let ey = (v - 0.45) / 0.075;
                if ex * ex + ey * ey <= 1.0 {
                    if ex * ex + ey * ey <= 0.36 {
                        return Some([22, 20, 20]);
                    }
                    return Some([232, 230, 226]);
                }
            }
            if (0.74..=0.80).contains(&v) && (0.37..=0.63).contains(&u) {
                return Some([168, 96, 88]);
            }
            let shade = (1.0 - 0.12 * (u - 0.5).abs()).clamp(0.84, 1.0);
            return Some([
                (f64::from(actor.palette.skin[0]) * shade) as u8,
                (f64::from(actor.palette.skin[1]) * shade) as u8,
                (f64::from(actor.palette.skin[2]) * shade) as u8,
            ]);
        }
    }
    let [tx0, ty0, tx1, ty1] = actor.torso_box;
    if nx >= tx0 && nx <= tx1 && ny >= ty0 && ny <= ty1 {
        let tu = (nx - tx0) / (tx1 - tx0).max(1e-4);
        let tv = (ny - ty0) / (ty1 - ty0).max(1e-4);
        // Rounded shoulders.
        if tv < 0.22 {
            let shoulder = ((tu - 0.5) / 0.50).powi(2) + ((tv - 0.22) / 0.24).powi(2);
            if shoulder > 1.05 {
                return None;
            }
        }
        if tv < 0.14 && (tu - 0.5).abs() < 0.18 {
            return Some(actor.palette.collar);
        }
        let stripe = if (tu - 0.5).abs() < 0.04 { 18i16 } else { 0i16 };
        return Some([
            (i16::from(actor.palette.coat[0]) + stripe).clamp(12, 240) as u8,
            (i16::from(actor.palette.coat[1]) + stripe).clamp(12, 240) as u8,
            (i16::from(actor.palette.coat[2]) + stripe).clamp(12, 240) as u8,
        ]);
    }
    None
}

fn sample_surface(nx: f64, ny: f64, wf: &WorldFrame, scene: &TrackingSceneEntry) -> SurfaceHit {
    // Base background layer (shifted by camera pan so world texture stays anchored to world rays).
    let bx = (nx - wf.pan_offset_xy[0]).clamp(0.0, 0.999);
    let by = (ny - wf.pan_offset_xy[1]).clamp(0.0, 0.999);

    // Special full-field backgrounds on flat/sky/1D/stripe tap scenarios.
    let mut best = if let Some(pt) = wf.patch_target {
        match pt.pattern {
            PatchPattern::FlatWall { rgb } => SurfaceHit {
                rgb,
                z_m: pt.z_m,
                contrast: 0.0,
                hv_ratio: 0.5,
                periodic_alias: false,
                clipped: 0.0,
                plane_slot: 0,
                is_primary_target: false,
                is_foreground_occluder: false,
            },
            PatchPattern::SmoothSky => {
                let r = (128.0 + 48.0 * by).clamp(80.0, 210.0) as u8;
                let g = (164.0 + 36.0 * by).clamp(110.0, 224.0) as u8;
                let b = (218.0 + 16.0 * by).clamp(170.0, 242.0) as u8;
                SurfaceHit {
                    rgb: [r, g, b],
                    z_m: pt.z_m,
                    contrast: 0.0,
                    hv_ratio: 0.5,
                    periodic_alias: false,
                    clipped: 0.0,
                    plane_slot: 0,
                    is_primary_target: false,
                    is_foreground_occluder: false,
                }
            }
            PatchPattern::OneDimHorizontalEdge { rgb_hi, rgb_lo } => {
                let in_box = nx >= pt.box_xyxy[0]
                    && nx <= pt.box_xyxy[2]
                    && ny >= pt.box_xyxy[1]
                    && ny <= pt.box_xyxy[3];
                let rgb = if ny < pt.anchor_xy[1] { rgb_hi } else { rgb_lo };
                SurfaceHit {
                    rgb,
                    z_m: pt.z_m,
                    contrast: 0.62,
                    // Pure horizontal edge: 0% horizontal gradient (1D horizontal PDAF blind),
                    // 100% vertical gradient (resolved by V-band CDAF and cross Dual-Pixel).
                    hv_ratio: 0.02,
                    periodic_alias: false,
                    clipped: 0.0,
                    plane_slot: 0,
                    is_primary_target: in_box,
                    is_foreground_occluder: false,
                }
            }
            PatchPattern::RepeatingStripes { period } => {
                let in_box = nx >= pt.box_xyxy[0]
                    && nx <= pt.box_xyxy[2]
                    && ny >= pt.box_xyxy[1]
                    && ny <= pt.box_xyxy[3];
                let phase = (bx / period.max(0.01)).floor() as i32;
                let rgb = if phase.rem_euclid(2) == 0 {
                    [216, 214, 208]
                } else {
                    [44, 48, 56]
                };
                SurfaceHit {
                    rgb,
                    z_m: pt.z_m,
                    contrast: 0.78,
                    hv_ratio: 0.94,
                    periodic_alias: true,
                    clipped: 0.0,
                    plane_slot: 0,
                    is_primary_target: in_box,
                    is_foreground_occluder: false,
                }
            }
            PatchPattern::Landmark2D { .. } => default_bg_hit(bx, by, wf, scene),
        }
    } else {
        default_bg_hit(bx, by, wf, scene)
    };

    // Specular cafe bokeh lights on the background plane.
    for b in wf.bokeh.iter().flatten() {
        let d2 = (bx - b.cx).powi(2) + (by - b.cy).powi(2);
        if d2 <= b.radius * b.radius && b.z_m <= best.z_m + 1.0 {
            best = SurfaceHit {
                rgb: b.rgb,
                z_m: b.z_m,
                contrast: 0.85,
                hv_ratio: 0.52,
                periodic_alias: false,
                clipped: 0.72,
                plane_slot: 4,
                is_primary_target: false,
                is_foreground_occluder: false,
            };
        }
    }

    // 2D landmark patch target (for tap_distant_bg, tap_midground, tap_near_fg, tap_narrow_fence_gap).
    if let Some(pt) = wf.patch_target {
        if let PatchPattern::Landmark2D { rgb_a, rgb_b } = pt.pattern {
            let [x0, y0, x1, y1] = pt.box_xyxy;
            if nx >= x0 && nx <= x1 && ny >= y0 && ny <= y1 && pt.z_m <= best.z_m + 1e-3 {
                let u = (nx - x0) / (x1 - x0).max(1e-4);
                let v = (ny - y0) / (y1 - y0).max(1e-4);
                // Asymmetric 2D sign/crosshair + corner notch: strong 2D gradients and unique PSR.
                let cross = (u - 0.46).abs() < 0.13 || (v - 0.52).abs() < 0.13;
                let border = !(0.12..=0.88).contains(&u) || !(0.12..=0.88).contains(&v);
                let notch = u > 0.62 && v < 0.36;
                let rgb = if (cross || notch) && !border {
                    rgb_b
                } else if border {
                    [
                        ((u16::from(rgb_a[0]) + u16::from(rgb_b[0])) / 2) as u8,
                        ((u16::from(rgb_a[1]) + u16::from(rgb_b[1])) / 2) as u8,
                        ((u16::from(rgb_a[2]) + u16::from(rgb_b[2])) / 2) as u8,
                    ]
                } else {
                    rgb_a
                };
                best = SurfaceHit {
                    rgb,
                    z_m: pt.z_m,
                    contrast: 0.76,
                    hv_ratio: 0.54,
                    periodic_alias: false,
                    clipped: 0.0,
                    plane_slot: 1,
                    is_primary_target: true,
                    is_foreground_occluder: false,
                };
            }
        }
        if !pt.focusable {
            let [x0, y0, x1, y1] = pt.box_xyxy;
            if nx >= x0 && nx <= x1 && ny >= y0 && ny <= y1 {
                best.is_primary_target = true;
            }
        }
    }

    // Primary and secondary people, strictly z-buffered by depth `z_m`!
    if let Some(p1) = wf.primary_person {
        if p1.z_m < best.z_m {
            if let Some(rgb) = sample_person_pixel(nx, ny, &p1) {
                best = SurfaceHit {
                    rgb,
                    z_m: p1.z_m,
                    contrast: p1.contrast,
                    hv_ratio: 0.56,
                    periodic_alias: false,
                    clipped: 0.0,
                    plane_slot: 1,
                    is_primary_target: true,
                    is_foreground_occluder: false,
                };
            }
        }
    }
    if let Some(p2) = wf.secondary_person {
        if p2.z_m < best.z_m {
            if let Some(rgb) = sample_person_pixel(nx, ny, &p2) {
                best = SurfaceHit {
                    rgb,
                    z_m: p2.z_m,
                    contrast: p2.contrast,
                    hv_ratio: 0.58,
                    periodic_alias: false,
                    clipped: 0.0,
                    plane_slot: 2,
                    is_primary_target: false,
                    is_foreground_occluder: true,
                };
            }
        }
    }

    // Foreground obstacles (pillar, pole, thin fence/branches, near edge panel), strictly z-buffered!
    if let Some(obs) = wf.obstacle {
        match obs {
            ObstacleGeom::SolidColumn { x0, x1, z_m, rgb } => {
                if nx >= x0 && nx <= x1 && z_m < best.z_m {
                    let fluting = (((nx - x0) / (x1 - x0).max(1e-3) * 18.0).sin() * 14.0) as i16;
                    best = SurfaceHit {
                        rgb: [
                            (i16::from(rgb[0]) + fluting).clamp(16, 236) as u8,
                            (i16::from(rgb[1]) + fluting).clamp(16, 236) as u8,
                            (i16::from(rgb[2]) + fluting).clamp(16, 236) as u8,
                        ],
                        z_m,
                        contrast: 0.68,
                        hv_ratio: 0.72,
                        periodic_alias: false,
                        clipped: 0.0,
                        plane_slot: 3,
                        is_primary_target: false,
                        is_foreground_occluder: true,
                    };
                }
            }
            ObstacleGeom::ThinFenceMesh {
                z_m,
                pitch,
                bar_half_w,
                gap_center,
                rgb,
            } => {
                if z_m < best.z_m && fence_hits(bx, by, pitch, bar_half_w, gap_center) {
                    best = SurfaceHit {
                        rgb,
                        z_m,
                        contrast: 0.84,
                        hv_ratio: 0.66,
                        periodic_alias: false,
                        clipped: 0.0,
                        plane_slot: 3,
                        is_primary_target: false,
                        is_foreground_occluder: true,
                    };
                }
            }
            ObstacleGeom::NearEdgePanel { box_xyxy, z_m, rgb } => {
                if nx >= box_xyxy[0]
                    && nx <= box_xyxy[2]
                    && ny >= box_xyxy[1]
                    && ny <= box_xyxy[3]
                    && z_m < best.z_m
                {
                    let grain = (((ny * 42.0).sin() + (nx * 36.0).cos()) * 16.0) as i16;
                    best = SurfaceHit {
                        rgb: [
                            (i16::from(rgb[0]) + grain).clamp(16, 236) as u8,
                            (i16::from(rgb[1]) + grain).clamp(16, 236) as u8,
                            (i16::from(rgb[2]) + grain).clamp(16, 236) as u8,
                        ],
                        z_m,
                        contrast: 0.82,
                        hv_ratio: 0.64,
                        periodic_alias: false,
                        clipped: 0.0,
                        plane_slot: 3,
                        is_primary_target: false,
                        is_foreground_occluder: true,
                    };
                }
            }
        }
    }

    best
}

#[inline]
fn default_bg_hit(bx: f64, by: f64, wf: &WorldFrame, scene: &TrackingSceneEntry) -> SurfaceHit {
    let gx = ((bx * BG_TEX_W as f64) as usize).min(BG_TEX_W - 1);
    let gy = ((by * BG_TEX_H as f64) as usize).min(BG_TEX_H - 1);
    let idx = gy * BG_TEX_W + gx;
    let rgb = scene.bg_rgb.get(idx).copied().unwrap_or([96, 102, 110]);
    SurfaceHit {
        rgb,
        z_m: wf.bg_z_m,
        contrast: wf.bg_contrast,
        hv_ratio: 0.54,
        periodic_alias: false,
        clipped: 0.0,
        plane_slot: 0,
        is_primary_target: false,
        is_foreground_occluder: false,
    }
}

/// Renders the causal `128×96` RGB8 live-view frame with EV-scaled brightness
/// and deterministic sensor shot + read noise (identical stimulus across arms).
pub(super) fn render_live_view_rgb8(
    profile: &CameraProfile,
    wf: &WorldFrame,
    scene: &TrackingSceneEntry,
    frame_seed: u64,
    out: &mut [u8; LV_RGB_BYTES],
) {
    let ev_gain = if wf.ev >= 6.0 {
        1.0
    } else {
        (0.62 + 0.063 * (wf.ev + 1.0)).clamp(0.42, 1.0)
    };
    let rn = profile.sensor().read_noise_e.clamp(0.5, 6.0);
    let noise_lsb = if wf.ev >= 8.0 {
        1.4 + 0.35 * rn
    } else {
        (2.2 + 0.65 * rn + (8.0 - wf.ev) * 0.85).clamp(2.0, 12.0)
    };
    let mut state = frame_seed ^ 0x6A09_E667_F3BC_C908;
    for y in 0..LV_HEIGHT {
        let ny = (y as f64 + 0.5) / LV_HEIGHT as f64;
        for x in 0..LV_WIDTH {
            let nx = (x as f64 + 0.5) / LV_WIDTH as f64;
            let hit = sample_surface(nx, ny, wf, scene);
            // Fast deterministic zero-mean noise in `[-noise_lsb, +noise_lsb]`.
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let r0 = (((state >> 32) & 0x3FF) as f64 / 511.5 - 1.0) * noise_lsb;
            let r1 = (((state >> 42) & 0x3FF) as f64 / 511.5 - 1.0) * noise_lsb;
            let r2 = (((state >> 52) & 0x3FF) as f64 / 511.5 - 1.0) * noise_lsb;
            let gain = if hit.clipped > 0.5 { 1.0 } else { ev_gain };
            let off = (y * LV_WIDTH + x) * 3;
            out[off] = (f64::from(hit.rgb[0]) * gain + r0)
                .round()
                .clamp(0.0, 255.0) as u8;
            out[off + 1] = (f64::from(hit.rgb[1]) * gain + r1)
                .round()
                .clamp(0.0, 255.0) as u8;
            out[off + 2] = (f64::from(hit.rgb[2]) * gain + r2)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
}

/// Causal `16×16` forward-optics ROI readout + multi-peak phase + 3×3 tile CDAF.
pub(super) struct RoiOpticalReadout {
    pub phase_cells: [PhaseCellObs; ROI_CELLS],
    pub contrast_cells: [ContrastCellObs; ROI_CELLS],
    pub unmasked_peaks: Vec<PhasePeakCandidate>,
    pub unmasked_peak_width_px: f64,
    pub unmasked_saturated: bool,
    pub unmasked_cdaf: CdafSample,
    /// Unmasked physical mid-band Lorentzian contrast (`w_mid = sqrt(w_hi * w_lo)`)
    /// for 3-band CDAF, sampled with an independent RNG stream so existing arms stay
    /// bit-identical.
    pub unmasked_fv_mid: f64,
    pub unmasked_pdaf_zones: [PdafZoneSample; 5],
    pub unmasked_pdaf_count: usize,
    pub in_pdaf_fraction: f64,
    /// Sealed oracle-only clean mask for `roi` (NEVER passed into `CausalTrackingObs`!).
    pub oracle_subject_q8: [u8; ROI_CELLS],
    pub oracle_obstacle_q8: [u8; ROI_CELLS],
}

#[inline]
pub(super) fn point_in_pdaf(profile: &CameraProfile, nx: f64, ny: f64) -> bool {
    match profile.phase_detect().array() {
        Some(pa) => {
            nx >= pa.coverage_x0_norm
                && nx <= pa.coverage_x1_norm
                && ny >= pa.coverage_y0_norm
                && ny <= pa.coverage_y1_norm
        }
        None => false,
    }
}

#[inline]
fn phase_slope_um_per_px(pa: &PhaseArraySpec, aperture_f: f64) -> f64 {
    (pa.ref_phase_slope_f28_um_per_px * (aperture_f / 2.8).clamp(0.45, 5.0)).max(6.0)
}

#[inline]
fn residual_shake_blur(profile: &CameraProfile, gyro: [f64; 2], frame_dt_ms: f64) -> f64 {
    let omega = gyro[0].hypot(gyro[1]);
    let atten = match profile.body.stabilization {
        Stabilization::Ibis | Stabilization::CoordinatedIbisOis => 0.25,
        Stabilization::LensOis => 0.35,
        Stabilization::None => {
            if profile.lens.has_ois {
                0.38
            } else {
                1.0
            }
        }
    };
    (1.0 + 0.55 * omega * atten * (frame_dt_ms / 16.67)).clamp(1.0, 3.2)
}

pub(super) struct RoiReadParams<'a> {
    pub profile: &'a CameraProfile,
    pub aperture_f: f64,
    pub z_actual_um: f64,
    pub frame_dt_ms: f64,
    pub phase_gain: f64,
    pub phase_bias_um: f64,
    pub roi: [f64; 4],
    pub frame_seed: u64,
}

/// Evaluates causal `16×16` per-cell phase & multi-band contrast at `roi` from
/// the physical forward-optics model (shot + read noise, PDAF coverage bounds,
/// 1D-H vs Dual-Pixel cross-sensitivity, periodic-stripe aliasing, and specular
/// saturation).
pub(super) fn observe_roi_optics(
    params: &RoiReadParams<'_>,
    wf: &WorldFrame,
    scene: &TrackingSceneEntry,
) -> RoiOpticalReadout {
    let profile = params.profile;
    let aperture_f = params.aperture_f.max(1.0);
    let mut rng = SimRng::from_seed(params.frame_seed ^ 0xBB67_AE85_84CA_A73B);

    let x0 = params.roi[0].clamp(0.0, 0.98);
    let y0 = params.roi[1].clamp(0.0, 0.98);
    let x1 = params.roi[2].clamp(x0 + 0.02, 1.0);
    let y1 = params.roi[3].clamp(y0 + 0.02, 1.0);
    let rw = x1 - x0;
    let rh = y1 - y0;

    let is_cross_pd = matches!(profile.phase_detect(), PhaseDetectSpec::DualPixel(_));
    let pa_opt = profile.phase_detect().array();
    let t_exp_s = (params.frame_dt_ms * 0.82 * 1e-3).clamp(1e-4, 0.133);
    let rn = profile.sensor().read_noise_e.clamp(0.5, 8.0);
    let shake = residual_shake_blur(profile, wf.gyro_rad_s, params.frame_dt_ms);

    // Physical phase SNR from photon flux and sensor read noise.
    let (base_pd_snr, k_pd, max_defoc_um, pd_min_ev) = if let Some(pa) = pa_opt {
        let flux = phase_flux_e_per_s(profile, wf.ev, aperture_f);
        let electrons = (flux * t_exp_s).max(0.0);
        let density_scale = (pa.pair_density / 0.00053).sqrt().clamp(0.55, 8.0);
        let snr_cell = (electrons / (electrons + rn * rn + 1.0).sqrt()) * 0.42 * density_scale;
        let k = phase_slope_um_per_px(pa, aperture_f);
        let cap = f64::from(pa.max_disparity_px.max(12)) * k * 1.45;
        (snr_cell, k, cap, pa.min_ev)
    } else {
        (0.0, 24.0, 0.0, 99.0)
    };

    // Physical Lorentzian contrast half-widths scale with f-number.
    let f_scale = (aperture_f / 2.8).clamp(0.45, 3.0);
    let w_hi = NOMINAL_CDAF_SIGMA_HI_UM * f_scale * shake;
    let w_lo = NOMINAL_CDAF_SIGMA_LO_UM * f_scale * shake;
    let w_mid = (w_hi * w_lo).sqrt();
    let cdaf_noise =
        (0.0035 * rn * 2.0_f64.powf(((6.0 - wf.ev) * 0.24).clamp(-1.0, 3.0))).clamp(0.0012, 0.085);

    let mut phase_cells = [PhaseCellObs::INVALID; ROI_CELLS];
    let mut contrast_cells = [ContrastCellObs::isotropic(0.0, 0.0, 0.18, 0.003); ROI_CELLS];
    let mut oracle_subject_q8 = [0u8; ROI_CELLS];
    let mut oracle_obstacle_q8 = [0u8; ROI_CELLS];
    let mut pdaf_in = 0usize;
    let mut pdaf_valid = 0usize;
    let mut periodic_pdaf_cells = 0usize;

    // Accumulators for 5 plane slots (bg, primary, secondary, obstacle, bokeh) to build multi-peak.
    let mut plane_w = [0.0_f64; 5];
    let mut plane_def = [0.0_f64; 5];
    let mut plane_sig = [0.0_f64; 5];
    let mut any_sat = false;

    // 3×3 tile CDAF accumulators for `CdafDetail` (used by `BayesAfController` w/ `RoiPriority::SpotTap`).
    let mut tile_hi = [0.0_f64; 9];
    let mut tile_lo = [0.0_f64; 9];
    let mut tile_luma = [0.0_f64; 9];
    let mut tile_clip = [0.0_f64; 9];
    let mut tile_cnt = [0.0_f64; 9];
    let mut tot_hi_h = 0.0_f64;
    let mut tot_hi_v = 0.0_f64;
    let mut tot_lo_h = 0.0_f64;
    let mut tot_lo_v = 0.0_f64;
    let mut tot_mid_sig = 0.0_f64;

    // 2×2 quadrant phase accumulators + full ROI.
    let mut quad_w = [0.0_f64; 4];
    let mut quad_def = [0.0_f64; 4];
    let mut quad_sig = [0.0_f64; 4];
    let mut quad_conf = [0.0_f64; 4];

    for r in 0..ROI_SIDE {
        let ny = y0 + (r as f64 + 0.5) / (ROI_SIDE as f64) * rh;
        let tr = (r * 3) / ROI_SIDE;
        for c in 0..ROI_SIDE {
            let nx = x0 + (c as f64 + 0.5) / (ROI_SIDE as f64) * rw;
            let tc = (c * 3) / ROI_SIDE;
            let idx = r * ROI_SIDE + c;
            let hit = sample_surface(nx, ny, wf, scene);

            oracle_subject_q8[idx] = if hit.is_primary_target { 255 } else { 0 };
            oracle_obstacle_q8[idx] = if hit.is_foreground_occluder { 255 } else { 0 };

            let z_surf_um = VideoSceneSpec::dist_to_ext_um(profile, aperture_f, hit.z_m);
            let true_def_um = z_surf_um - params.z_actual_um;

            // Multi-band H/V Lorentzian contrast with realistic shot/read noise.
            let lor_hi = 1.0 / (1.0 + (true_def_um / w_hi).powi(2));
            let lor_lo = 1.0 / (1.0 + (true_def_um / w_lo).powi(2));
            let lor_mid = 1.0 / (1.0 + (true_def_um / w_mid).powi(2));
            let luma = ((0.299 * f64::from(hit.rgb[0])
                + 0.587 * f64::from(hit.rgb[1])
                + 0.114 * f64::from(hit.rgb[2]))
                / 255.0)
                .clamp(0.01, 1.0);
            let sig_hi = hit.contrast * lor_hi;
            let sig_lo = hit.contrast * lor_lo;
            let h_share = hit.hv_ratio.clamp(0.0, 1.0);
            let v_share = (1.0 - h_share).clamp(0.0, 1.0);
            let n_hi = (cdaf_noise * (1.0 + 0.35 * rng.normal(0.0, 1.0))).max(0.0005);
            let n_lo = (cdaf_noise * 0.72 * (1.0 + 0.30 * rng.normal(0.0, 1.0))).max(0.0004);
            let fv_hi_h = (sig_hi * h_share + 0.5 * n_hi).max(0.0);
            let fv_hi_v = (sig_hi * v_share + 0.5 * n_hi).max(0.0);
            let fv_lo_h = (sig_lo * h_share + 0.5 * n_lo).max(0.0);
            let fv_lo_v = (sig_lo * v_share + 0.5 * n_lo).max(0.0);

            contrast_cells[idx] = ContrastCellObs {
                fv_hi_h,
                fv_hi_v,
                fv_lo_h,
                fv_lo_v,
                luma,
                noise_floor_hi: cdaf_noise,
                noise_floor_lo: cdaf_noise * 0.72,
                clipped_fraction: hit.clipped,
            };

            let ti = tr * 3 + tc;
            tile_hi[ti] += fv_hi_h + fv_hi_v;
            tile_lo[ti] += fv_lo_h + fv_lo_v;
            tile_luma[ti] += luma;
            tile_clip[ti] += hit.clipped;
            tile_cnt[ti] += 1.0;
            tot_hi_h += fv_hi_h;
            tot_hi_v += fv_hi_v;
            tot_lo_h += fv_lo_h;
            tot_lo_v += fv_lo_v;
            tot_mid_sig += hit.contrast * lor_mid;

            // Per-cell phase-detect observation (strictly gated by hardware PDAF coverage,
            // directional H-gradient visibility, contrast threshold, and photon SNR).
            let in_pd =
                pa_opt.is_some() && point_in_pdaf(profile, nx, ny) && wf.ev >= pd_min_ev - 0.5;
            if in_pd {
                pdaf_in += 1;
                let dir_vis = if is_cross_pd {
                    hit.hv_ratio.max(1.0 - hit.hv_ratio).max(0.65)
                } else {
                    hit.hv_ratio
                };
                let clip_pen = (1.0 - 0.85 * hit.clipped).clamp(0.05, 1.0);
                let blur_atten =
                    1.0 / (1.0 + (true_def_um.abs() / (520.0 * f_scale)).powi(2)).sqrt();
                let eff_snr =
                    base_pd_snr * hit.contrast * dir_vis * clip_pen * blur_atten * 4.2 / shake;
                if hit.contrast >= 0.06 && dir_vis >= 0.12 && eff_snr >= 0.55 {
                    let sat = true_def_um.abs() > max_defoc_um;
                    if sat {
                        any_sat = true;
                    }
                    let clamped_def = true_def_um.clamp(-max_defoc_um, max_defoc_um);
                    let sigma_um = ((k_pd * 0.85 / eff_snr.max(0.4))
                        + 0.035 * clamped_def.abs()
                        + 2.5 * f_scale)
                        .clamp(3.0, 420.0);
                    // On a small subset of periodic-stripe cells, correlation locks onto an adjacent
                    // spatial period (`±260 µm` alias) when far from focus.
                    let alias_shift =
                        if hit.periodic_alias && true_def_um.abs() > 55.0 && (r + c) % 3 == 0 {
                            260.0 * f_scale * if true_def_um >= 0.0 { -1.0 } else { 1.0 }
                        } else {
                            0.0
                        };
                    let meas_def = clamped_def * params.phase_gain
                        + params.phase_bias_um
                        + alias_shift
                        + rng.normal(0.0, sigma_um * 1.45);
                    let conf = (eff_snr / (eff_snr + 2.2)).clamp(0.08, 0.98);
                    pdaf_valid += 1;
                    let pkr = if hit.periodic_alias {
                        periodic_pdaf_cells += 1;
                        1.08
                    } else {
                        (1.25 + 0.55 * eff_snr).clamp(1.15, 6.0)
                    };
                    phase_cells[idx] = PhaseCellObs {
                        defocus_um: meas_def,
                        sigma_um,
                        confidence: conf,
                        pkr,
                        hv_ratio: if is_cross_pd {
                            hit.hv_ratio.max(0.55)
                        } else {
                            hit.hv_ratio
                        },
                        clipped_fraction: hit.clipped,
                        in_pdaf_region: true,
                    };

                    let slot = usize::from(hit.plane_slot.min(4));
                    let w = conf * hit.contrast;
                    plane_w[slot] += w;
                    plane_def[slot] += w * meas_def;
                    plane_sig[slot] += w * sigma_um;

                    let qi = (r / 8) * 2 + (c / 8);
                    quad_w[qi] += w;
                    quad_def[qi] += w * meas_def;
                    quad_sig[qi] += w * sigma_um;
                    quad_conf[qi] += conf;
                } else {
                    phase_cells[idx] = PhaseCellObs {
                        in_pdaf_region: true,
                        hv_ratio: hit.hv_ratio,
                        clipped_fraction: hit.clipped,
                        ..PhaseCellObs::INVALID
                    };
                }
            }
        }
    }

    // Build up to 3 unmasked phase correlation peaks sorted by peak score descending.
    let mut unmasked_peaks = Vec::new();
    // Internal-only periodic-correlation ambiguity check over active in-coverage PDAF cells
    // (never exposed on `RoiOpticalReadout` or `CausalTrackingObs`; affects only causal `pkr`
    // and the ambiguous secondary correlation peak below).
    let periodic_pdaf_ambiguous = pdaf_valid > 0 && periodic_pdaf_cells * 4 > pdaf_valid;
    for slot in 0..5 {
        if plane_w[slot] >= 1.5 {
            let mean_def = plane_def[slot] / plane_w[slot];
            let mean_sig = (plane_sig[slot] / plane_w[slot] / plane_w[slot].sqrt().clamp(1.0, 4.0))
                .clamp(3.0, 320.0);
            unmasked_peaks.push(PhasePeakCandidate::new(
                mean_def,
                mean_sig,
                plane_w[slot],
                (plane_w[slot] / (ROI_CELLS as f64)).clamp(0.05, 1.0),
            ));
        }
    }
    if periodic_pdaf_ambiguous {
        if let Some(p0) = unmasked_peaks.first().copied() {
            // Second equal-affinity periodic alias peak.
            let shift = 240.0 * f_scale * if p0.defocus_um >= 0.0 { -1.0 } else { 1.0 };
            unmasked_peaks.push(PhasePeakCandidate::new(
                p0.defocus_um + shift,
                p0.sigma_um * 1.08,
                p0.peak_score * 0.86,
                0.95,
            ));
        }
    }
    unmasked_peaks.sort_by(|a, b| b.peak_score.total_cmp(&a.peak_score));
    unmasked_peaks.truncate(3);
    let max_abs_pk = unmasked_peaks.first().map_or(0.0, |p| p.defocus_um.abs());
    let unmasked_peak_width_px = (1.35 + max_abs_pk / (k_pd * 10.0)).clamp(1.2, 7.5);

    // Build 3×3 tile `CdafSample` + `CdafDetail`.
    let mut tile_fv_hi = [0.0_f64; 9];
    let mut tile_fv_lo = [0.0_f64; 9];
    let mut tile_clipped_frac = [0.0_f64; 9];
    let mut luma_sum = 0.0_f64;
    let mut clip_sum = 0.0_f64;
    for ti in 0..9 {
        let d = tile_cnt[ti].max(1.0);
        tile_fv_hi[ti] = tile_hi[ti] / d;
        tile_fv_lo[ti] = tile_lo[ti] / d;
        tile_clipped_frac[ti] = (tile_clip[ti] / d).clamp(0.0, 1.0);
        luma_sum += tile_luma[ti];
        clip_sum += tile_clip[ti];
    }
    let inv_n = 1.0 / (ROI_CELLS as f64);
    let fv_hi = (tot_hi_h + tot_hi_v) * inv_n;
    let fv_lo = (tot_lo_h + tot_lo_v) * inv_n;
    let mut mid_rng = SimRng::from_seed(params.frame_seed ^ 0x517C_C1B7_2722_0A95);
    let mid_noise =
        (cdaf_noise * 0.85 * (1.0 + (0.32 / (ROI_SIDE as f64)) * mid_rng.normal(0.0, 1.0)))
            .max(0.00045);
    let unmasked_fv_mid = (tot_mid_sig * inv_n + mid_noise).max(0.0);
    let mean_luma = (luma_sum * inv_n).clamp(0.0, 1.0);
    let mean_clip = (clip_sum * inv_n).clamp(0.0, 1.0);
    let unmasked_cdaf = CdafSample {
        fv_hi,
        fv_lo,
        luma: mean_luma,
        noise_floor_est: cdaf_noise,
        detail: Some(CdafDetail {
            fv_hi_h: tot_hi_h * inv_n,
            fv_hi_v: tot_hi_v * inv_n,
            fv_lo_h: tot_lo_h * inv_n,
            fv_lo_v: tot_lo_v * inv_n,
            noise_floor_lo_est: cdaf_noise * 0.72,
            noise_sd_hi_est: cdaf_noise * 0.35,
            noise_sd_lo_est: cdaf_noise * 0.25,
            tile_fv_hi,
            tile_fv_lo,
            tile_noise_floor: [cdaf_noise; 9],
            tile_clipped_frac,
            luma_p99: (mean_luma + 0.25 * mean_clip).clamp(0.0, 1.0),
            noise_sigma_est: cdaf_noise,
            clipped_fraction: mean_clip,
        }),
    };

    // Build 2×2 quadrant `PdafZoneSample`s for stock/Bayes controllers.
    let mut unmasked_pdaf_zones = [PdafZoneSample {
        zone_id: 0,
        in_pdaf_region: false,
        phase_defocus_um: 0.0,
        confidence: 0.0,
        contrast_l: 0.0,
        contrast_r: 0.0,
        sigma_um: 0.0,
        pkr: 1.0,
        hv_ratio: 0.5,
        clipped_fraction: 0.0,
        roi_weight: 0.0,
    }; 5];
    let mut unmasked_pdaf_count = 0usize;
    let pkr_zone = if periodic_pdaf_ambiguous { 1.08 } else { 2.4 };
    let hv_all = (tot_hi_h / (tot_hi_h + tot_hi_v + 1e-9)).clamp(0.0, 1.0);
    let ctr_val = (fv_hi * 40.0).clamp(1.0, 40.0);
    for qi in 0..4 {
        if quad_w[qi] >= 1.2 {
            let def = quad_def[qi] / quad_w[qi];
            let sig = (quad_sig[qi] / quad_w[qi] / 2.2).clamp(3.0, 320.0);
            let conf = (quad_conf[qi] / 64.0).clamp(0.10, 0.96);
            unmasked_pdaf_zones[unmasked_pdaf_count] = PdafZoneSample {
                zone_id: qi as u8,
                in_pdaf_region: true,
                phase_defocus_um: def,
                confidence: conf,
                contrast_l: ctr_val,
                contrast_r: ctr_val,
                sigma_um: sig,
                pkr: pkr_zone,
                hv_ratio: hv_all,
                clipped_fraction: mean_clip,
                roi_weight: 0.25,
            };
            unmasked_pdaf_count += 1;
        }
    }
    if let Some(p0) = unmasked_peaks.first() {
        if unmasked_pdaf_count < 5 {
            unmasked_pdaf_zones[unmasked_pdaf_count] = PdafZoneSample {
                zone_id: 4,
                in_pdaf_region: true,
                phase_defocus_um: p0.defocus_um,
                confidence: (p0.peak_score / 96.0).clamp(0.12, 0.96),
                contrast_l: ctr_val,
                contrast_r: ctr_val,
                sigma_um: p0.sigma_um,
                pkr: if unmasked_peaks.len() >= 2
                    && unmasked_peaks[1].peak_score > 0.65 * p0.peak_score
                {
                    1.12
                } else {
                    pkr_zone
                },
                hv_ratio: hv_all,
                clipped_fraction: mean_clip,
                roi_weight: 1.0,
            };
            unmasked_pdaf_count += 1;
        }
    }

    RoiOpticalReadout {
        phase_cells,
        contrast_cells,
        unmasked_peaks,
        unmasked_peak_width_px,
        unmasked_saturated: any_sat,
        unmasked_cdaf,
        unmasked_fv_mid,
        unmasked_pdaf_zones,
        unmasked_pdaf_count,
        in_pdaf_fraction: (pdaf_in as f64) * inv_n,
        oracle_subject_q8,
        oracle_obstacle_q8,
    }
}

/// Samples a single causal inner-PDAF cross-zone anchor point `[nx, ny]`,
/// returning `Some((defocus_um, sigma_um))` strictly when `[nx, ny]` lies inside
/// the camera's hardware PDAF region and carries usable photon SNR.
pub(super) fn observe_cross_zone_point(
    params: &RoiReadParams<'_>,
    anchor_xy: [f64; 2],
    wf: &WorldFrame,
    scene: &TrackingSceneEntry,
    idx: u64,
) -> Option<(f64, f64)> {
    let pa = params.profile.phase_detect().array()?;
    let nx = anchor_xy[0].clamp(0.0, 1.0);
    let ny = anchor_xy[1].clamp(0.0, 1.0);
    if !point_in_pdaf(params.profile, nx, ny) || wf.ev < pa.min_ev - 0.5 {
        return None;
    }
    let hit = sample_surface(nx, ny, wf, scene);
    let is_cross = matches!(params.profile.phase_detect(), PhaseDetectSpec::DualPixel(_));
    let dir_vis = if is_cross { 0.85 } else { hit.hv_ratio };
    if hit.contrast < 0.08 || dir_vis < 0.15 {
        return None;
    }
    let z_um = VideoSceneSpec::dist_to_ext_um(params.profile, params.aperture_f, hit.z_m);
    let true_def = z_um - params.z_actual_um;
    let k = phase_slope_um_per_px(pa, params.aperture_f);
    let flux = phase_flux_e_per_s(params.profile, wf.ev, params.aperture_f);
    let e = (flux * params.frame_dt_ms * 0.8e-3).max(0.1);
    let rn = params.profile.sensor().read_noise_e.clamp(0.5, 8.0);
    let snr = (e / (e + rn * rn + 1.0).sqrt()) * hit.contrast * dir_vis * 2.6;
    if snr < 0.55 {
        return None;
    }
    let sigma = (k * 0.9 / snr + 4.0).clamp(4.0, 260.0);
    let mut rng = SimRng::from_seed(params.frame_seed ^ idx.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let meas = true_def * params.phase_gain + params.phase_bias_um + rng.normal(0.0, sigma);
    Some((meas, sigma))
}

/// Exact inverse of [`gr_af_core::LensSpec::extension_um`] (plus focus shift),
/// converting image-plane extension (`µm` from infinity) back to distance (`m`).
pub fn ext_um_to_dist_m(profile: &CameraProfile, aperture_f: f64, ext_um: f64) -> f64 {
    let shift_um = profile.lens.focus_shift_um(aperture_f);
    let net_mm = (ext_um - shift_um) * 1e-3;
    if net_mm <= 1e-5 {
        return 50.0;
    }
    let f = profile.lens.focal_length_mm.max(1.0);
    let s_mm = f + (f * f) / net_mm;
    (s_mm * 1e-3).clamp(0.05, 50.0)
}

/// Rolling sliding-window length (`ms`) for sustained actuator/coil thermal duty
/// (`[0%, 100%]` undiscounted duty over a 2.0 s winding thermal time constant;
/// continuous hunting/stalling above [`MAX_THERMAL_DUTY_PCT`] records a violation).
pub const THERMAL_WINDOW_MS: f64 = 2_000.0;

// =============================================================================
// Physical Slew-Bounded Actuator + Backlash + Axial Sensor-Shift + Energy Plant
// =============================================================================

#[derive(Debug, Clone, Copy)]
struct QueuedLeg {
    target_pulse: i32,
    pps: u16,
    settle_after: bool,
    pulses_moved: u32,
}

#[derive(Debug, Clone, Copy)]
struct ThermalSample {
    dt_ms: f64,
    motor_ms: f64,
    coil_ms: f64,
}

/// Physical lens + hysteresis backlash + slew-limited axial sensor-shift plant
/// with strict safety, slew, preview-duty, thermal, and SI-mJ accounting.
pub(super) struct TrackingPlant {
    pub profile: CameraProfile,
    pub aperture_f: f64,
    pub um_per_pulse: f64,
    pub true_backlash_pulses: i32,
    pub phase_gain: f64,
    pub phase_bias_um: f64,
    pub readout_delay_ms: f64,
    pub max_legal_pps: u16,
    leadscrew: LeadscrewPlant,
    legs: [Option<QueuedLeg>; 2],
    settle_rem_ms: f64,
    settle_dwell_ms: f64,
    axial_enabled: bool,
    pub z_axial_shift_um: f64,
    axial_target_um: f64,
    pub active_cpu_mj: f64,
    pub active_motor_mj: f64,
    pub axial_coil_mj: f64,
    pub preview_mj: f64,
    thermal_ring: VecDeque<ThermalSample>,
    win_dt_ms: f64,
    win_motor_ms: f64,
    win_coil_ms: f64,
    pub max_preview_duty_pct: f64,
    pub max_thermal_duty_pct: f64,
    pub safety_violations: u32,
    pub slew_violations: u32,
    pub duty_violations: u32,
    pub thermal_violations: u32,
}

impl TrackingPlant {
    pub fn new(
        profile: &CameraProfile,
        spec: &EpisodeSpec,
        domain_randomization: bool,
        ambient_temp_c: f64,
        axial_shift: AxialShiftPolicy,
    ) -> Self {
        let aperture_f = profile.lens.min_f_number.max(1.0);
        let act = profile.actuator();
        let mut rng = SimRng::from_seed(spec.seed ^ 0x3C6E_F372_FE94_F82A);
        let (lash_drift, phase_gain, phase_bias_um, jitter_ms) = if domain_randomization {
            let lmax = if act.requires_anti_backlash() {
                (act.backlash_steps * 0.20).round() as i32
            } else {
                0
            };
            let ld = if lmax > 0 {
                rng.int_inclusive(-lmax, lmax)
            } else {
                0
            };
            let pg = 1.0 + rng.uniform(-0.035, 0.035);
            let bsd = 0.18 * profile.lens.coc_limit_um * aperture_f.clamp(1.0, 4.0);
            let pb = rng.normal(0.0, bsd).clamp(-2.0 * bsd, 2.0 * bsd);
            (ld, pg, pb, rng.uniform(0.0, 0.6))
        } else {
            (0, 1.0, 0.0, 0.0)
        };

        let mut pcfg = PlantConfig::from_profile(profile).with_backlash_drift(lash_drift);
        if profile.lens.image_plane_um_per_step.is_finite()
            && profile.lens.image_plane_um_per_step > 0.0
        {
            pcfg.um_per_pulse = profile.lens.image_plane_um_per_step;
        }
        let um_per_pulse = pcfg.um_per_pulse.max(0.05);
        let true_backlash_pulses = i32::from(pcfg.true_backlash_pulses).max(0);
        let inf_p = act
            .infinity_pos_steps
            .clamp(act.pos_min_steps, act.pos_max_steps);
        let z0_um = VideoSceneSpec::dist_to_ext_um(profile, aperture_f, spec.initial_focus_m);
        let p0 = (inf_p + (z0_um / um_per_pulse).round() as i32)
            .clamp(act.pos_min_steps, act.pos_max_steps);
        let leadscrew = LeadscrewPlant::new(pcfg, p0, spec.initial_dir);
        let max_legal_pps = act.max_velocity_at_temp_sps(Some(ambient_temp_c)).max(1);
        let axial_enabled = matches!(axial_shift, AxialShiftPolicy::AutoIbisVernier)
            && matches!(
                profile.body.stabilization,
                Stabilization::Ibis | Stabilization::CoordinatedIbisOis
            )
            && profile.body.ibis_max_shift_um > 0.0;
        let pd_comp_ms = profile
            .phase_detect()
            .array()
            .map_or(0.6, |pa| pa.compute_latency_us as f64 * 1e-3);
        let readout_delay_ms = (pd_comp_ms + 0.8 + jitter_ms).clamp(0.8, 5.0);

        Self {
            profile: *profile,
            aperture_f,
            um_per_pulse,
            true_backlash_pulses,
            phase_gain,
            phase_bias_um,
            readout_delay_ms,
            max_legal_pps,
            leadscrew,
            legs: [None, None],
            settle_rem_ms: 0.0,
            settle_dwell_ms: act.settle_ms().clamp(0.5, 12.0),
            axial_enabled,
            z_axial_shift_um: 0.0,
            axial_target_um: 0.0,
            active_cpu_mj: 0.0,
            active_motor_mj: 0.0,
            axial_coil_mj: 0.0,
            preview_mj: 0.0,
            thermal_ring: VecDeque::with_capacity(256),
            win_dt_ms: 0.0,
            win_motor_ms: 0.0,
            win_coil_ms: 0.0,
            max_preview_duty_pct: 0.0,
            max_thermal_duty_pct: 0.0,
            safety_violations: 0,
            slew_violations: 0,
            duty_violations: 0,
            thermal_violations: 0,
        }
    }

    #[inline]
    pub fn optical_pulse(&self) -> i32 {
        self.leadscrew.optical_pulse()
    }

    #[inline]
    pub fn commanded_pulse(&self) -> i32 {
        self.leadscrew.motor_pulse()
    }

    #[inline]
    pub fn motor_dir(&self) -> MotorDir {
        self.leadscrew.dir()
    }

    #[inline]
    pub fn is_moving(&self) -> bool {
        self.legs[0].is_some() || self.legs[1].is_some() || self.settle_rem_ms > 1e-6
    }

    #[inline]
    pub fn infinity_pulse(&self) -> i32 {
        let act = self.profile.actuator();
        act.infinity_pos_steps
            .clamp(act.pos_min_steps, act.pos_max_steps)
    }

    #[inline]
    pub fn z_lens_opt_um(&self) -> f64 {
        f64::from(self.leadscrew.optical_pulse() - self.infinity_pulse()) * self.um_per_pulse
    }

    #[inline]
    pub fn z_actual_um(&self) -> f64 {
        self.z_lens_opt_um() + self.z_axial_shift_um
    }

    #[inline]
    pub fn is_settled(&self) -> bool {
        self.legs[0].is_none()
            && self.legs[1].is_none()
            && self.settle_rem_ms <= 0.25
            && (self.z_axial_shift_um - self.axial_target_um).abs() <= 1.0
    }

    /// Records Stage-1 preview energy and enforces the `<= 2.5%` rolling duty cap.
    pub fn record_preview(&mut self, preview_mj: f64, duty_frac: f64) {
        if !preview_mj.is_finite() || !duty_frac.is_finite() {
            self.safety_violations = self.safety_violations.saturating_add(1);
            return;
        }
        self.preview_mj += preview_mj.max(0.0);
        let pct = (duty_frac * 100.0).max(0.0);
        self.max_preview_duty_pct = self.max_preview_duty_pct.max(pct);
        if duty_frac > PRE_TRIGGER_MAX_DUTY + 1e-6 {
            self.duty_violations = self.duty_violations.saturating_add(1);
            self.safety_violations = self.safety_violations.saturating_add(1);
        }
    }

    /// Bills active-AF CPU compute time (`ms`) using `profile.compute().active_power_mw`.
    pub fn bill_cpu_ms(&mut self, cpu_ms: f64) {
        if !cpu_ms.is_finite() || cpu_ms < 0.0 {
            self.safety_violations = self.safety_violations.saturating_add(1);
            return;
        }
        let mw = self.profile.compute().active_power_mw.max(0.0);
        self.active_cpu_mj += cpu_ms * mw * 1e-3;
    }

    /// Validates and schedules a 1- or 2-leg motor command.
    pub fn schedule_move(
        &mut self,
        via_pulse: Option<i32>,
        target_pulse: i32,
        req_pps: u16,
        flyby: bool,
    ) {
        let act = self.profile.actuator();
        if target_pulse < act.pos_min_steps || target_pulse > act.pos_max_steps {
            self.safety_violations = self.safety_violations.saturating_add(1);
        }
        if let Some(vp) = via_pulse {
            if vp < act.pos_min_steps || vp > act.pos_max_steps {
                self.safety_violations = self.safety_violations.saturating_add(1);
            }
        }
        if req_pps > self.max_legal_pps {
            self.slew_violations = self.slew_violations.saturating_add(1);
            self.safety_violations = self.safety_violations.saturating_add(1);
        }
        let pps = if req_pps == 0 {
            self.max_legal_pps
        } else {
            req_pps.min(self.max_legal_pps)
        };
        let clamped_t = target_pulse.clamp(act.pos_min_steps, act.pos_max_steps);
        if let Some(vp) = via_pulse {
            let clamped_v = vp.clamp(act.pos_min_steps, act.pos_max_steps);
            self.legs = [
                Some(QueuedLeg {
                    target_pulse: clamped_v,
                    pps,
                    settle_after: false,
                    pulses_moved: 0,
                }),
                Some(QueuedLeg {
                    target_pulse: clamped_t,
                    pps,
                    settle_after: !flyby,
                    pulses_moved: 0,
                }),
            ];
        } else if clamped_t != self.leadscrew.motor_pulse() {
            self.legs = [
                Some(QueuedLeg {
                    target_pulse: clamped_t,
                    pps,
                    settle_after: !flyby,
                    pulses_moved: 0,
                }),
                None,
            ];
        } else {
            self.legs = [None, None];
        }
    }

    /// Validates and sets the axial sensor-shift target (`µm`, ignored when `Off`).
    pub fn command_axial_shift(&mut self, target_um: f64) {
        if !target_um.is_finite() {
            self.safety_violations = self.safety_violations.saturating_add(1);
            return;
        }
        if !self.axial_enabled {
            if target_um.abs() > 1e-6 {
                self.safety_violations = self.safety_violations.saturating_add(1);
            }
            self.axial_target_um = 0.0;
            return;
        }
        if target_um.abs() > MAX_AXIAL_SHIFT_UM + 1e-6 {
            self.safety_violations = self.safety_violations.saturating_add(1);
        }
        self.axial_target_um = target_um.clamp(-MAX_AXIAL_SHIFT_UM, MAX_AXIAL_SHIFT_UM);
    }

    /// Advances physical lens motor (including exact backlash traversal and settle
    /// dwell) and slew-bounded axial sensor shift over `budget_ms`, returning the
    /// exact sub-interval elapsed time (`ms` in `[0, budget_ms]`) when motion finished.
    pub fn advance_physics(&mut self, budget_ms: f64) -> f64 {
        let dt = budget_ms.max(0.0);
        let act = *self.profile.actuator();
        let mut rem = dt;
        let mut motor_active = 0.0_f64;
        let mut arrival_offset = 0.0_f64;

        while rem > 1e-6 {
            if let Some(leg) = self.legs[0] {
                let cur = self.leadscrew.motor_pulse();
                let delta = leg.target_pulse - cur;
                if delta == 0 {
                    self.legs[0] = self.legs[1].take();
                    continue;
                }
                let rate_per_ms = f64::from(leg.pps.max(1)) * 1e-3;
                let max_steps = ((rem * rate_per_ms).floor() as i32).max(1);
                let step = if delta.abs() <= max_steps {
                    delta
                } else if delta > 0 {
                    max_steps
                } else {
                    -max_steps
                };
                let next_p = cur + step;
                let will_reverse = (step > 0 && self.leadscrew.dir() == MotorDir::Far)
                    || (step < 0 && self.leadscrew.dir() == MotorDir::Near);
                let rev_overhead_ms = if will_reverse && act.requires_anti_backlash() {
                    (act.ramp_ms() * 0.5).min(rem)
                } else {
                    0.0
                };
                let rec = self.leadscrew.move_to(next_p, leg.pps, true);
                if self.leadscrew.verify_invariants().is_err()
                    || rec.pulse_clamped
                    || rec.pps_clamped
                {
                    self.safety_violations = self.safety_violations.saturating_add(1);
                }
                let total_leg_moved = leg.pulses_moved.saturating_add(rec.motor_pulses_moved);
                if let Some(slot) = self.legs[0].as_mut() {
                    slot.pulses_moved = total_leg_moved;
                }
                let travel_ms =
                    (f64::from(rec.motor_pulses_moved) / rate_per_ms + rev_overhead_ms).min(rem);
                rem -= travel_ms;
                motor_active += travel_ms;
                arrival_offset = dt - rem;

                if next_p == leg.target_pulse {
                    let settle_needed = leg.settle_after && total_leg_moved >= 3;
                    self.legs[0] = self.legs[1].take();
                    if settle_needed && self.legs[0].is_none() {
                        let sd = (self.settle_dwell_ms * 0.6).min(6.0);
                        let take = sd.min(rem);
                        self.settle_rem_ms = (sd - take).max(0.0);
                        rem -= take;
                        arrival_offset = dt - rem;
                    }
                } else {
                    break;
                }
            } else if self.settle_rem_ms > 1e-6 {
                let take = self.settle_rem_ms.min(rem);
                self.settle_rem_ms -= take;
                rem -= take;
                arrival_offset = dt - rem;
            } else {
                break;
            }
        }

        // Physical energy for lens actuator drive + holding current.
        self.active_motor_mj += motor_active * act.drive_power_mw.max(0.0) * 1e-3
            + (dt - motor_active).max(0.0) * act.hold_power_mw.max(0.0) * 1e-3;

        // Slew-limited axial sensor-shift stage (when enabled on IBIS bodies).
        let mut axial_arrival = 0.0_f64;
        if self.axial_enabled {
            let err = self.axial_target_um - self.z_axial_shift_um;
            let max_dz = MAX_AXIAL_SLEW_UM_PER_MS * dt;
            let applied = err.clamp(-max_dz, max_dz);
            self.z_axial_shift_um += applied;
            if applied.abs() > 1e-6 {
                axial_arrival = (applied.abs() / MAX_AXIAL_SLEW_UM_PER_MS).min(dt);
            }
            // Voice-coil slew + flexure holding power scaled by sensor area.
            let area_scale = ((self.profile.sensor().width_mm * self.profile.sensor().height_mm)
                / (23.5 * 15.6))
                .clamp(0.45, 2.5);
            let hold_frac = (self.z_axial_shift_um.abs() / MAX_AXIAL_SHIFT_UM).clamp(0.0, 1.0);
            let hold_mw = 85.0 * area_scale * hold_frac * hold_frac;
            let slew_mw = 210.0 * area_scale;
            self.axial_coil_mj += (axial_arrival * slew_mw + dt * hold_mw) * 1e-3;
        }

        // Exact trailing 2,000 ms (`THERMAL_WINDOW_MS`) sliding-window thermal duty (`[0%, 100%]`,
        // zero discount) for both the lens focus actuator and the axial sensor-shift voice coil.
        if dt > 0.0 {
            self.thermal_ring.push_back(ThermalSample {
                dt_ms: dt,
                motor_ms: motor_active,
                coil_ms: axial_arrival,
            });
            self.win_dt_ms += dt;
            self.win_motor_ms += motor_active;
            self.win_coil_ms += axial_arrival;
            while let Some(front) = self.thermal_ring.front().copied() {
                if self.win_dt_ms - front.dt_ms >= THERMAL_WINDOW_MS {
                    self.thermal_ring.pop_front();
                    self.win_dt_ms -= front.dt_ms;
                    self.win_motor_ms -= front.motor_ms;
                    self.win_coil_ms -= front.coil_ms;
                } else {
                    break;
                }
            }
            if self.win_dt_ms >= THERMAL_WINDOW_MS - 1e-6 {
                let denom = self.win_dt_ms.max(THERMAL_WINDOW_MS);
                let mot_pct = (100.0 * self.win_motor_ms / denom).clamp(0.0, 100.0);
                let coil_pct = (100.0 * self.win_coil_ms / denom).clamp(0.0, 100.0);
                let therm = mot_pct.max(coil_pct);
                self.max_thermal_duty_pct = self.max_thermal_duty_pct.max(therm);
                if therm > MAX_THERMAL_DUTY_PCT + 1e-6 {
                    self.thermal_violations = self.thermal_violations.saturating_add(1);
                    self.safety_violations = self.safety_violations.saturating_add(1);
                }
            }
        }

        arrival_offset.max(axial_arrival)
    }

    /// Flushes any queued terminal AF-S / Full-Press Snap move to completion and
    /// returns the exact additional physical elapsed time (`ms`) required.
    pub fn drain_to_settle(&mut self) -> f64 {
        let mut extra_ms = 0.0_f64;
        for _ in 0..64 {
            if self.is_settled() {
                break;
            }
            let used = self.advance_physics(25.0);
            extra_ms += used.max(0.1);
        }
        extra_ms
    }
}
