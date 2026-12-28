//! `#![forbid(unsafe_code)]`, zero-bindgen Rust/WebAssembly dual-instance interactive Autofocus Lab
//! built directly on the camera-agnostic `#![no_std]` [`gr_af_core`] and [`gr_af_vision`] crates.
//!
//! Runs side-by-side **System A** (default: `Center Zone (Phase + Contrast)` baseline, plus fair
//! `Face Track (Unmasked)`) vs. **System B** (default: `Cooperative + Sensor Shift` 4-stage
//! pipeline, auto-adapting honestly on 0%-phase and fixed-sensor bodies) at 60–240 Hz on
//! bit-identical rectilinear pinhole optical-FoV scene, gyro, and photon-noise stimuli across all
//! 11 camera profiles, all 12 real-world scenarios, all 4 sensor-shift modes, all 4 shooting modes,
//! all 4 battery modes, optical Depth-of-Field + EV simulation, full 4-stage X-Ray telemetry, and
//! an in-browser seeded 100-shot paired benchmark.

#![cfg_attr(not(target_arch = "wasm32"), forbid(unsafe_code))]
#![cfg_attr(target_arch = "wasm32", deny(unsafe_code))]

pub mod batch;
mod fmt_num;
pub mod plant;
pub mod scene;
pub mod sensor_shift;
pub mod stock_adapter;
pub mod system;

#[cfg(test)]
mod tests;

use batch::{run_paired_batch, BatchReport, BatchRequest, BatchRunner};
use fmt_num::JsonBuf;
use gr_af_core::stock_repro::{FujiAfcCustomSet, FUJI_AFC_PRESETS};
use gr_af_core::PhaseDetectSpec;
use plant::{
    body_has_evf, body_has_native_ibis, coc_um_to_sensor_and_vf_px, compute_dof_band,
    distance_m_to_extension_um, equiv35_focal_mm, false_lock_coc_um, horizontal_fov_deg,
    lab_physical_spec, pdaf_rect_norm, pinhole_fov_scale, resolve_camera_profile, standard_coc_um,
    BatteryModel, HardwareOverrides, LAB_CAMERA_PROFILES, ROI_GRID_CELLS,
};
use scene::{SceneFrame, SceneKind, SceneWorld, LV_RGB_BYTES};
#[cfg(target_arch = "wasm32")]
use sensor_shift::SensorShiftCapability;
use sensor_shift::SensorShiftMode;
#[cfg(target_arch = "wasm32")]
use stock_adapter::fuji_afc_set_from_u8;
use stock_adapter::{
    fuji_afc_set_name, fuji_zone_switch_label, is_fuji_stock_profile, stock_descriptor_for,
    stock_pill_labels, stock_provenance_key, stock_provenance_label, stock_provenance_note,
};
use system::{
    AfPreset, AfSystemConfig, AfSystemInstance, BatteryMode, MaskGridSize, ShootingMode, StepInput,
    VisionWeightsBank,
};

/// Maximum input upload size (`192 KiB`, fits `person_head_nano_v1.q7` [108 KB] and `128×96` RGB [36 KB]).
#[cfg(target_arch = "wasm32")]
const MAX_UPLOAD_BYTES: usize = 196_608;
/// Shared global telemetry `f32` header length.
pub const TELEM_GLOBAL_F32S: usize = 64;
/// Per-system telemetry `f32` block length (System A at `64..192`, System B at `192..320`).
pub const TELEM_SYS_F32S: usize = 128;
/// Active resolved optics & pinhole FoV telemetry block length (`320..328`).
pub const TELEM_OPTICS_F32S: usize = 8;
/// Starting index of the resolved optics & pinhole FoV telemetry block (`320`).
pub const TELEM_OPTICS_OFFSET: usize = TELEM_GLOBAL_F32S + 2 * TELEM_SYS_F32S;
/// Total packed `f32` telemetry count (`64 + 2 * 128 + 8 = 328` floats = `1,312 B`, zero GC/frame).
pub const TELEM_TOTAL_F32S: usize = TELEM_OPTICS_OFFSET + TELEM_OPTICS_F32S;
/// Packed `16×16` mask byte buffer (`[subj_a(256), obs_a(256), subj_b(256), obs_b(256)] = 1,024 B`).
pub const MASK_BUF_BYTES: usize = ROI_GRID_CELLS * 4;

/// Default deterministic lab session seed.
pub const DEFAULT_LAB_SEED: u64 = 20_261_227;

#[inline]
fn profile_fov(profile: &gr_af_core::CameraProfile) -> [f64; 2] {
    let f = profile.lens.focal_length_mm.max(4.0);
    [
        profile.body.sensor.width_mm / f,
        profile.body.sensor.height_mm / f,
    ]
}

fn vendor_from_profile_id(id: &str) -> &'static str {
    let prefix = id.split('_').next().unwrap_or("");
    match prefix {
        "ricoh" | "pentax" | "gr" => "Ricoh",
        "fuji" | "fujifilm" => "Fujifilm",
        "panasonic" | "lumix" => "Panasonic",
        "sony" => "Sony",
        "canon" => "Canon",
        "nikon" => "Nikon",
        "om" | "olympus" => "OM System",
        "leica" => "Leica",
        "sigma" => "Sigma",
        "hasselblad" => "Hasselblad",
        "ref" | "reference" => "Reference",
        _ => "Other",
    }
}

fn sensor_format_label(diag_mm: f64) -> &'static str {
    if diag_mm >= 50.0 {
        "Medium Format"
    } else if diag_mm >= 38.0 {
        "Full-Frame"
    } else if diag_mm >= 24.5 {
        "APS-C"
    } else if diag_mm >= 19.0 {
        "Micro Four Thirds"
    } else if diag_mm >= 14.0 {
        "1-inch"
    } else {
        "Compact"
    }
}

/// Complete dual-instance interactive Autofocus Lab session.
pub struct DualAfLab {
    pub camera_idx: usize,
    pub hw: HardwareOverrides,
    pub world: SceneWorld,
    pub cfg_a: AfSystemConfig,
    pub cfg_b: AfSystemConfig,
    pub fuji_afc_set: FujiAfcCustomSet,
    pub shooting_mode: ShootingMode,
    pub battery_mode: BatteryMode,
    pub sys_a: AfSystemInstance,
    pub sys_b: AfSystemInstance,
    pub weights: VisionWeightsBank,
    pub seed: u64,
    pub frame_idx: u64,
    pub timestamp_ms: f64,
    pub s1_held: bool,
    pub af_locked: bool,
    pending_s2: bool,
    pub last_scene: SceneFrame,
    lv_rgb: Box<[u8; LV_RGB_BYTES]>,
    telem: [f32; TELEM_TOTAL_F32S],
    masks: [u8; MASK_BUF_BYTES],
    active_batch: Option<BatchRunner>,
    #[cfg(target_arch = "wasm32")]
    upload_buf: Vec<u8>,
    json_buf: String,
}

impl Default for DualAfLab {
    fn default() -> Self {
        Self::new()
    }
}

impl DualAfLab {
    pub fn new() -> Self {
        let camera_idx = 0; // Ricoh GR IV
        let hw = HardwareOverrides::default();
        let (profile, aperture_f) = resolve_camera_profile(camera_idx, &hw);
        // Boot synchronized into Scene 1 (`DaylightStreetPortrait`, matching UI selector 1:1).
        let mut world = SceneWorld::new(SceneKind::DaylightStreetPortrait);
        let cfg_a = AfSystemConfig::for_preset(AfPreset::CameraStock);
        let cfg_b = AfSystemConfig::for_preset(AfPreset::FullWholeSystem);
        let fuji_afc_set = FujiAfcCustomSet::Set1;
        let shooting_mode = ShootingMode::SingleShot;
        let battery_mode = BatteryMode::ZeroIdleReturnHome;
        let seed = DEFAULT_LAB_SEED;
        let start_z = distance_m_to_extension_um(&profile, aperture_f, world.start_distance_m);
        let sys_a = AfSystemInstance::new(
            &profile,
            aperture_f,
            hw.sensor_shift_capability,
            cfg_a,
            battery_mode,
            start_z,
            seed,
        );
        let sys_b = AfSystemInstance::new(
            &profile,
            aperture_f,
            hw.sensor_shift_capability,
            cfg_b,
            battery_mode,
            start_z,
            seed,
        );
        let last_scene = world.evaluate_with_fov(0.0, 1000.0 / 60.0, seed, profile_fov(&profile));
        let mut lv_rgb = Box::new([0u8; LV_RGB_BYTES]);
        last_scene.render_live_view_rgb(None, &mut lv_rgb);
        let mut lab = Self {
            camera_idx,
            hw,
            world,
            cfg_a,
            cfg_b,
            fuji_afc_set,
            shooting_mode,
            battery_mode,
            sys_a,
            sys_b,
            weights: VisionWeightsBank::new(),
            seed,
            frame_idx: 0,
            timestamp_ms: 0.0,
            s1_held: true,
            af_locked: false,
            pending_s2: false,
            last_scene,
            lv_rgb,
            telem: [0.0; TELEM_TOTAL_F32S],
            masks: [0u8; MASK_BUF_BYTES],
            active_batch: None,
            #[cfg(target_arch = "wasm32")]
            upload_buf: vec![0u8; MAX_UPLOAD_BYTES],
            json_buf: String::new(),
        };
        lab.pack_telemetry();
        lab
    }

    /// Rebuilds both System A and System B cleanly from identical initial state & stimulus seed.
    pub fn rebuild_systems(&mut self, reset_clock: bool) {
        let (profile, aperture_f) = resolve_camera_profile(self.camera_idx, &self.hw);
        self.world.tracking_motion = matches!(self.shooting_mode, ShootingMode::Tracking);
        if reset_clock {
            self.frame_idx = 0;
            self.timestamp_ms = 0.0;
            self.af_locked = false;
            self.world.reset_motion();
        }
        let start_z = distance_m_to_extension_um(&profile, aperture_f, self.world.start_distance_m);
        self.sys_a = AfSystemInstance::new(
            &profile,
            aperture_f,
            self.hw.sensor_shift_capability,
            self.cfg_a,
            self.battery_mode,
            start_z,
            self.seed,
        );
        self.sys_b = AfSystemInstance::new(
            &profile,
            aperture_f,
            self.hw.sensor_shift_capability,
            self.cfg_b,
            self.battery_mode,
            start_z,
            self.seed,
        );
        self.last_scene = self.world.evaluate_with_fov(
            self.timestamp_ms,
            1000.0 / 60.0,
            self.seed,
            profile_fov(&profile),
        );
        self.last_scene
            .render_live_view_rgb(self.world.custom_rgb_slice(), &mut self.lv_rgb);
        self.pack_telemetry();
    }

    pub fn set_camera(&mut self, idx: usize) {
        self.camera_idx = idx.min(LAB_CAMERA_PROFILES.len() - 1);
        // Reset custom optics, aperture & phase coverage to the selected camera's authentic defaults.
        self.hw = HardwareOverrides::default();
        self.rebuild_systems(true);
    }

    /// Updates custom lens focal length (`10..=135 mm`, or `None` for camera default) and/or custom
    /// sensor active width (`8..=44 mm`, or `None` for camera default), re-projecting the scene's
    /// rectilinear pinhole FoV and rebuilding both AF plants consistently.
    pub fn set_custom_optics(&mut self, focal_mm: Option<f64>, sensor_w_mm: Option<f64>) {
        self.hw.focal_length_mm = focal_mm.filter(|v| v.is_finite() && *v > 0.0);
        self.hw.sensor_width_mm = sensor_w_mm.filter(|v| v.is_finite() && *v > 0.0);
        self.rebuild_systems(false);
    }

    pub fn set_scene(&mut self, kind: SceneKind) {
        self.world.set_scene(kind);
        // Automatically engage Continuous shooting on Walking+Pole, Single-Shot otherwise (still user-overridable).
        self.s1_held = true;
        self.rebuild_systems(true);
    }

    pub fn set_preset(&mut self, side: u8, preset: AfPreset) {
        let mut cfg = AfSystemConfig::for_preset(preset);
        cfg.fuji_afc_set = self.fuji_afc_set;
        if side == 0 {
            self.cfg_a = cfg;
        } else {
            self.cfg_b = cfg;
        }
        self.rebuild_systems(true);
    }

    /// Selects the Fujifilm continuous-focus Custom Set (`Set1..=Set5`) for any active Fujifilm
    /// `CameraStock` instance (and preserves it across preset/camera changes and paired batches).
    pub fn set_fuji_afc_set(&mut self, set: FujiAfcCustomSet) {
        self.fuji_afc_set = set;
        self.cfg_a.fuji_afc_set = set;
        self.cfg_b.fuji_afc_set = set;
        self.rebuild_systems(true);
    }

    /// Flips an individual modular stage switch on System A (`side == 0`) or System B (`side != 0`),
    /// promoting that side to [`AfPreset::Custom`].
    pub fn set_toggle(&mut self, side: u8, toggle_id: u8, value: u8) {
        let cfg = if side == 0 {
            &mut self.cfg_a
        } else {
            &mut self.cfg_b
        };
        cfg.mark_custom_toggle();
        match toggle_id {
            0 => cfg.tracking_enabled = value != 0,
            1 => {
                if value == 0 {
                    cfg.obstacle_mask_enabled = false;
                } else {
                    cfg.obstacle_mask_enabled = true;
                    cfg.mask_grid = MaskGridSize::from_u8(value);
                }
            }
            2 => cfg.phase_enabled = value != 0,
            3 => cfg.cross_zone_enabled = value != 0,
            4 => cfg.contrast_dfd_enabled = value != 0,
            5 => cfg.dark_stack_enabled = value != 0,
            6 => cfg.anti_stripe_enabled = value != 0,
            7 => cfg.sensor_shift = SensorShiftMode::from_u8(value),
            _ => {}
        }
        self.rebuild_systems(true);
    }

    pub fn set_b_toggle(&mut self, toggle_id: u8, value: u8) {
        self.set_toggle(1, toggle_id, value);
    }

    /// Updates optical shooting aperture within the mounted lens's physical `[min_f, max_f]` range
    /// (or `None` for lens wide-open default) smoothly in place WITHOUT wiping lens focus, lock
    /// status, active subject track, user tap, or cumulative energy (`AC 1b`).
    pub fn set_aperture_live(&mut self, aperture_f: Option<f64>) {
        let mut probe_hw = self.hw;
        probe_hw.aperture_f = None;
        let (resolved, _) = resolve_camera_profile(self.camera_idx, &probe_hw);
        let min_f = resolved.lens.min_f_number.max(0.7);
        let max_f = resolved.lens.max_f_number.max(min_f);
        self.hw.aperture_f =
            aperture_f.and_then(|f| (f.is_finite() && f > 0.0).then_some(f.clamp(min_f, max_f)));
        self.pack_telemetry();
    }

    /// Engages or releases real-camera Focus Lock (`AF-L`, e.g. long-press >= 450 ms on canvas).
    pub fn set_af_lock(&mut self, locked: bool) {
        self.af_locked = locked;
        self.pack_telemetry();
    }

    pub fn half_press(&mut self, pressed: bool) {
        self.s1_held = pressed;
        if pressed && !self.af_locked {
            let (profile, aperture_f) = resolve_camera_profile(self.camera_idx, &self.hw);
            self.sys_a
                .restart_focus(&profile, aperture_f, self.timestamp_ms);
            self.sys_b
                .restart_focus(&profile, aperture_f, self.timestamp_ms);
        }
        self.pack_telemetry();
    }

    pub fn full_press_shutter(&mut self) {
        if matches!(self.shooting_mode, ShootingMode::FullPressSnap) {
            self.pending_s2 = true;
            self.s1_held = true;
            self.tick(1000.0 / 60.0);
        } else if !self.s1_held {
            self.half_press(true);
            for _ in 0..24 {
                self.tick(1000.0 / 60.0);
                if self.sys_a.terminal_status.is_some()
                    && self.sys_b.terminal_status.is_some()
                    && self.sys_a.is_optically_arrived()
                    && self.sys_b.is_optically_arrived()
                {
                    break;
                }
            }
        } else {
            self.pack_telemetry();
        }
    }

    pub fn set_shooting_mode(&mut self, mode: ShootingMode) {
        self.shooting_mode = mode;
        self.world.tracking_motion = matches!(mode, ShootingMode::Tracking);
        self.s1_held = true;
        self.rebuild_systems(true);
    }

    pub fn tap_focus(&mut self, nx: f64, ny: f64) {
        if nx.is_finite() && ny.is_finite() {
            self.af_locked = false;
            if nx < 0.0 || ny < 0.0 {
                self.world.set_tap(None);
            } else {
                let prev = self.last_scene;
                self.world.set_tap_on_frame([nx, ny], &prev);
            }
            self.sys_a.reset_tracking_audit();
            self.sys_b.reset_tracking_audit();
            let (profile, _) = resolve_camera_profile(self.camera_idx, &self.hw);
            self.last_scene = self.world.evaluate_with_fov(
                self.timestamp_ms,
                1000.0 / 60.0,
                self.seed,
                profile_fov(&profile),
            );
            self.last_scene
                .render_live_view_rgb(self.world.custom_rgb_slice(), &mut self.lv_rgb);
            self.half_press(true);
        }
    }

    /// Advances both System A and System B by one synchronized tick (`dt_ms`, e.g. `16.67 ms` @ 60 Hz
    /// or `8.33 ms` @ 120 Hz) with bit-identical world state, gyro, RGB frame, and photon-noise seed.
    pub fn tick(&mut self, dt_ms: f64) {
        let dt = if dt_ms.is_finite() {
            dt_ms.clamp(4.0, 50.0)
        } else {
            1000.0 / 60.0
        };
        let (profile, aperture_f) = resolve_camera_profile(self.camera_idx, &self.hw);
        self.world.tracking_motion = matches!(self.shooting_mode, ShootingMode::Tracking);
        let sf =
            self.world
                .evaluate_with_fov(self.timestamp_ms, dt, self.seed, profile_fov(&profile));
        // Re-render `128×96` RGB frame every tick during Tracking / dynamic scenes (60 Hz) and
        // every other tick on static scenes — bit-identical bytes passed to System A and System B!
        let tap_dirty = sf.tap_seq != self.last_scene.tap_seq;
        let ev_dirty = (sf.ev - self.last_scene.ev).abs() > 1e-4;
        let full_rate_rgb =
            matches!(self.shooting_mode, ShootingMode::Tracking) || sf.kind.is_dynamic();
        if self.frame_idx == 0
            || tap_dirty
            || ev_dirty
            || full_rate_rgb
            || self.frame_idx.is_multiple_of(2)
        {
            sf.render_live_view_rgb(self.world.custom_rgb_slice(), &mut self.lv_rgb);
        }
        let s2 = self.pending_s2;
        self.pending_s2 = false;
        let af_locked = self.af_locked;
        let fi = self.frame_idx;
        let seed = self.seed;
        // Run PersonHead-Nano INT8 primarily on custom real photos/webcam (and optional on synthetic).
        let use_nn = self.world.custom_source && self.weights.has_person_head()
            || self.weights.has_mask_head();

        self.sys_a.step(StepInput {
            profile: &profile,
            aperture_f,
            capability: self.hw.sensor_shift_capability,
            shooting_mode: self.shooting_mode,
            battery_mode: self.battery_mode,
            scene: &sf,
            lv_rgb: &self.lv_rgb,
            s1_active: self.s1_held,
            s2_trigger: s2,
            af_locked,
            seed,
            frame_idx: fi,
            use_neural_weights: use_nn,
            weights: &mut self.weights,
        });
        self.sys_b.step(StepInput {
            profile: &profile,
            aperture_f,
            capability: self.hw.sensor_shift_capability,
            shooting_mode: self.shooting_mode,
            battery_mode: self.battery_mode,
            scene: &sf,
            lv_rgb: &self.lv_rgb,
            s1_active: self.s1_held,
            s2_trigger: s2,
            af_locked,
            seed,
            frame_idx: fi,
            use_neural_weights: use_nn,
            weights: &mut self.weights,
        });

        self.last_scene = sf;
        self.timestamp_ms += dt;
        self.frame_idx = self.frame_idx.wrapping_add(1);
        self.pack_telemetry();
    }

    fn make_batch_request(&self, trials: u32, scope: u8, seed: u64) -> BatchRequest {
        BatchRequest {
            camera_idx: self.camera_idx,
            hw: self.hw,
            base_scene: self.world.kind,
            base_pattern: self.world.pattern,
            base_obstacles: self.world.obstacles,
            ev_override: self.world.ev_override,
            all_scenes: scope == 1,
            tracking_stress: scope == 2,
            cfg_a: self.cfg_a,
            cfg_b: self.cfg_b,
            shooting_mode: self.shooting_mode,
            battery_mode: self.battery_mode,
            trials,
            seed,
        }
    }

    /// Runs the seeded paired 100-shot benchmark for the current camera, settings, and systems.
    pub fn run_batch(&mut self, trials: u32, all_scenes: bool, seed: u64) -> BatchReport {
        self.run_batch_scoped(trials, u8::from(all_scenes), seed)
    }

    /// Runs the seeded paired 100-shot benchmark with `scope` (`0=scene, 1=all 12, 2=tracking stress`).
    pub fn run_batch_scoped(&mut self, trials: u32, scope: u8, seed: u64) -> BatchReport {
        let req = self.make_batch_request(trials, scope, seed);
        let report = run_paired_batch(&req, self.world.custom_rgb_slice());
        self.json_buf = report.to_json();
        report
    }

    /// Begins an incremental non-blocking paired 100-shot run and returns total trial count.
    pub fn batch_begin(&mut self, trials: u32, scope: u8, seed: u64) -> u32 {
        let req = self.make_batch_request(trials.clamp(1, 200), scope, seed);
        let runner = BatchRunner::new(req);
        let total = runner.total();
        self.active_batch = Some(runner);
        total
    }

    /// Executes up to `chunk` trials of the active incremental run and returns completed count.
    pub fn batch_step(&mut self, chunk: u32) -> u32 {
        let custom = self.world.custom_rgb_slice();
        match self.active_batch.as_mut() {
            Some(r) => r.step(chunk.clamp(1, 200), custom),
            None => 0,
        }
    }

    /// Finalizes the active incremental run into `json_buf` and returns UTF-8 byte length.
    pub fn batch_finish(&mut self) -> usize {
        if let Some(runner) = self.active_batch.take() {
            let report = runner.finish();
            self.json_buf = report.to_json();
            self.json_buf.len()
        } else {
            0
        }
    }

    pub fn live_view_rgb(&self) -> &[u8; LV_RGB_BYTES] {
        &self.lv_rgb
    }

    pub fn telemetry(&self) -> &[f32; TELEM_TOTAL_F32S] {
        &self.telem
    }

    pub fn mask_buffer(&self) -> &[u8; MASK_BUF_BYTES] {
        &self.masks
    }

    /// Builds static + live multi-vendor camera body + lens catalog JSON from [`LAB_CAMERA_PROFILES`].
    pub fn write_catalog_json(&mut self) -> &str {
        let mut jb = JsonBuf::with_capacity(20_480);
        jb.raw("{\"cameras\":[");
        for (i, p) in LAB_CAMERA_PROFILES.iter().enumerate() {
            if i > 0 {
                jb.raw(",");
            }
            let bat = BatteryModel::for_profile(p);
            let pd_pct = p.body.phase_detect.coverage_area_fraction() * 100.0;
            let pd_kind = match p.body.phase_detect {
                PhaseDetectSpec::None => "contrast_only",
                PhaseDetectSpec::MaskedPixel1D(_) => "masked_1d",
                PhaseDetectSpec::DualPixel(_) => "dual_pixel",
                PhaseDetectSpec::QuadPd(_) => "quad_pd",
            };
            let vendor = vendor_from_profile_id(p.id.as_str());
            let mount_kind = match p.body.mount {
                gr_af_core::MountKind::Fixed => "fixed",
                _ => "interchangeable",
            };
            let diag = p
                .body
                .sensor
                .width_mm
                .hypot(p.body.sensor.height_mm)
                .max(4.0);
            let sensor_format = sensor_format_label(diag);
            let equiv35 = equiv35_focal_mm(p);
            let hfov_deg = horizontal_fov_deg(p);
            let fov_scale = pinhole_fov_scale(p);
            jb.raw("{");
            jb.kv_u64("index", i as u64, true);
            jb.kv_str("id", p.id.as_str());
            jb.kv_str("vendor", vendor);
            jb.kv_str("name", p.display_name.as_str());
            jb.kv_str("lensName", p.lens.name.as_str());
            jb.kv_str("mount", mount_kind);
            jb.kv_str("sensorFormat", sensor_format);
            for (k, v, dec) in [
                ("focalMm", p.lens.focal_length_mm, 3u8),
                ("equiv35Mm", equiv35, 0),
                ("hfovDeg", hfov_deg, 2),
                ("fovScale", fov_scale, 3),
                ("minF", p.lens.min_f_number, 3),
                ("maxF", p.lens.max_f_number, 1),
                ("sensorW", p.body.sensor.width_mm, 1),
                ("sensorH", p.body.sensor.height_mm, 1),
                ("pixelPitchUm", p.body.sensor.pixel_pitch_um, 2),
                ("cocStdUm", p.lens.coc_standard_um, 1),
                ("cocCritUm", p.lens.coc_limit_um, 1),
                ("phaseAreaPct", pd_pct, 1),
                ("ibisMaxUm", p.body.ibis_max_shift_um, 0),
                ("normalStrokeUm", p.lens.normal_stroke_um(), 0),
                ("macroStrokeUm", p.lens.macro_stroke_um(), 0),
                ("ratedShots", bat.cipa_baseline_shots, 0),
                ("snapDistM", p.body.default_snap_distance_m(), 1),
                ("maxContrastHz", p.body.sensor.max_contrast_rate_hz, 0),
                ("umPerStep", p.lens.image_plane_um_per_step, 3),
                ("backlashSteps", p.lens.actuator.backlash_steps, 1),
                ("mfdMm", p.lens.min_focus_distance_mm, 0),
            ] {
                jb.kv_fixed(k, v, dec);
            }
            if let Some(evf_shots) = bat.cipa_evf_shots {
                jb.kv_fixed("ratedEvfShots", evf_shots, 0);
            }
            if let Some(spec) = lab_physical_spec(p) {
                jb.kv_fixed("maxVelMmS", spec.max_velocity_mm_s, 2);
                jb.kv_fixed("accelMS2", spec.accel_m_s2, 2);
                jb.kv_fixed("pdafPairDensity", spec.pdaf_pair_density, 4);
                jb.kv_u64("scanSps", u64::from(spec.scan_velocity_sps), false);
                if let Some([m_lo, m_hi]) = spec.macro_range_mm {
                    jb.kv_fixed("macroMinMm", m_lo, 0);
                    jb.kv_fixed("macroMaxMm", m_hi, 0);
                }
            }
            jb.kv_str("phaseKind", pd_kind);
            if let (Some([fw, ft]), Some([nw, nt])) =
                (p.lens.focal_range_mm, p.lens.zoom_min_f_range)
            {
                jb.kv_fixed("zoomFocalW", fw, 3);
                jb.kv_fixed("zoomFocalT", ft, 3);
                jb.kv_fixed("zoomMinFW", nw, 3);
                jb.kv_fixed("zoomMinFT", nt, 3);
            }
            jb.kv_bool("hasIbis", body_has_native_ibis(p));
            jb.kv_bool("hasOis", p.lens.has_ois);
            jb.kv_bool("hasEvf", body_has_evf(p));
            jb.kv_u64("maxSps", u64::from(p.lens.actuator.max_velocity_sps), false);
            jb.kv_str("batteryName", bat.pack_name);

            // Single-source-of-truth `StockAfDescriptor` + `StockProvenance` straight from
            // `gr_af_core::stock_repro` (zero duplicated per-camera tables in JS).
            let desc = stock_descriptor_for(p);
            let (pill_label, compact_label) = stock_pill_labels(desc.profile_id);
            jb.raw(",\"stockAf\":{");
            jb.kv_str_at("profileId", desc.profile_id, true);
            jb.kv_str("label", desc.label);
            jb.kv_str("shortLabel", desc.short_label);
            jb.kv_str("pillLabel", pill_label);
            jb.kv_str("compactLabel", compact_label);
            jb.kv_str("provenance", stock_provenance_key(desc.provenance));
            jb.kv_str("provenanceLabel", stock_provenance_label(desc.provenance));
            jb.kv_str(
                "provenanceNote",
                stock_provenance_note(desc.profile_id, desc.provenance),
            );
            jb.kv_str("mechanismSummary", desc.mechanism_summary);
            jb.kv_str("detection", desc.detection);
            jb.kv_str("tracking", desc.tracking);
            jb.kv_str("fusion", desc.fusion);
            jb.kv_str("drive", desc.drive);
            jb.kv_bool("hasEyeAf", desc.has_eye_af);
            jb.kv_bool("hasSubjectDnn", desc.has_subject_dnn);
            jb.kv_bool("usesObstacleMask", desc.uses_obstacle_mask);
            jb.kv_bool("usesAxialIbis", desc.uses_axial_ibis);
            jb.kv_bool("isFuji", is_fuji_stock_profile(p));
            jb.raw("}}");
        }
        jb.raw("],\"fujiAfcSets\":[");
        for (idx, fp) in FUJI_AFC_PRESETS.iter().enumerate() {
            if idx > 0 {
                jb.raw(",");
            }
            jb.raw("{");
            jb.kv_u64("set", (idx + 1) as u64, true);
            jb.kv_str("name", fuji_afc_set_name(idx));
            jb.kv_u64(
                "trackingSensitivity",
                u64::from(fp.tracking_sensitivity),
                false,
            );
            jb.kv_u64(
                "speedTrackingSensitivity",
                u64::from(fp.speed_tracking_sensitivity),
                false,
            );
            jb.kv_str("zoneSwitch", fuji_zone_switch_label(fp.zone_area_switching));
            jb.kv_fixed("holdMs", fp.hold_ms, 0);
            jb.kv_fixed("alpha", fp.alpha, 2);
            jb.kv_fixed("beta", fp.beta, 2);
            jb.kv_fixed("gamma", fp.gamma, 2);
            jb.raw("}");
        }
        jb.raw("],\"personHeadLoaded\":");
        jb.boolean(self.weights.has_person_head());
        jb.raw(",\"maskHeadLoaded\":");
        jb.boolean(self.weights.has_mask_head());
        jb.raw("}");
        self.json_buf = jb.finish();
        &self.json_buf
    }

    fn pack_telemetry(&mut self) {
        let (profile, aperture_f) = resolve_camera_profile(self.camera_idx, &self.hw);
        let bat = BatteryModel::for_profile(&profile);
        let sf = &self.last_scene;
        let pdr = pdaf_rect_norm(&profile).unwrap_or([0.0; 4]);
        let pd_pct = profile.body.phase_detect.coverage_area_fraction() * 100.0;
        let (eval_xy, eval_sp, eval_unfocusable) = sf.eval_target();
        let eval_z = distance_m_to_extension_um(&profile, aperture_f, eval_sp.distance_m);
        let crit_half = profile.lens.critical_half_dof_um(aperture_f);
        let std_half = profile
            .lens
            .half_dof_um(aperture_f, standard_coc_um(&profile));

        let g = &mut self.telem[..TELEM_GLOBAL_F32S];
        g.fill(0.0);
        g[0] = self.timestamp_ms as f32;
        g[1] = aperture_f as f32;
        g[2] = sf.ev as f32;
        g[3] = pd_pct as f32;
        g[4] = pdr[0] as f32;
        g[5] = pdr[1] as f32;
        g[6] = (pdr[2] - pdr[0]).max(0.0) as f32;
        g[7] = (pdr[3] - pdr[1]).max(0.0) as f32;
        g[8] = sf.subject_distance_m as f32;
        g[9] = eval_z as f32;
        g[10] = sf.shoulder_distance_m as f32;
        g[11] = sf.midground_distance_m as f32;
        g[12] = sf.bg_distance_m as f32;
        g[13] = sf.fence_distance_m as f32;
        g[14] = sf.branch_distance_m as f32;
        g[15] = sf.glasses_distance_m as f32;
        g[16] = sf.glare_distance_m as f32;
        g[17] = sf.pole_distance_m as f32;
        g[18] = sf.subject_xy[0] as f32;
        g[19] = sf.subject_xy[1] as f32;
        g[20] = sf.face_box[0] as f32;
        g[21] = sf.face_box[1] as f32;
        g[22] = (sf.face_box[2] - sf.face_box[0]).max(0.01) as f32;
        g[23] = (sf.face_box[3] - sf.face_box[1]).max(0.01) as f32;
        g[24] = sf.torso_box[0] as f32;
        g[25] = sf.torso_box[1] as f32;
        g[26] = (sf.torso_box[2] - sf.torso_box[0]).max(0.01) as f32;
        g[27] = (sf.torso_box[3] - sf.torso_box[1]).max(0.01) as f32;
        g[28] = sf.pole_x as f32;
        g[29] = sf.pole_half_w as f32;
        g[30] = f32::from(sf.obstacles.to_bits());
        g[31] = sf.gyro_rad_s[0] as f32;
        g[32] = sf.gyro_rad_s[1] as f32;
        g[33] = sf.pan_xy[0] as f32;
        g[34] = sf.pan_xy[1] as f32;
        g[35] = crit_half as f32;
        g[36] = std_half as f32;
        g[37] = bat.cipa_baseline_shots as f32;
        g[38] = profile.lens.macro_stroke_um() as f32;
        g[39] = f32::from(u8::from(body_has_native_ibis(&profile)))
            + 2.0 * f32::from(u8::from(self.weights.has_person_head()))
            + 4.0 * f32::from(u8::from(self.weights.has_mask_head()))
            + 8.0 * f32::from(u8::from(sf.whip_pan_active))
            + 16.0 * f32::from(u8::from(eval_unfocusable))
            + 32.0 * f32::from(u8::from(self.af_locked))
            + 64.0 * f32::from(u8::from(sf.custom_source));
        // [40..48]: Canonical world/tap/plane synchronization (single source of truth w/ lab.js).
        g[40] = f32::from(sf.kind as u8);
        g[41] = f32::from(sf.pattern as u8);
        g[42] = f32::from(u8::from(sf.user_tap.is_some()));
        g[43] = eval_xy[0] as f32;
        g[44] = eval_xy[1] as f32;
        g[45] = eval_sp.distance_m as f32;
        g[46] = f32::from(eval_sp.layer as u8);
        g[47] = sf.foreground_distance_m as f32;
        // [48..64]: Crossing second-person geometry (single source of truth w/ lab.js) & Tracking mode.
        let at = sf.audit_target();
        g[39] += 128.0 * f32::from(u8::from(at.in_frame));
        g[48] = f32::from(u8::from(sf.distractor_present));
        g[49] = sf.distractor_distance_m as f32;
        if sf.distractor_present {
            g[50] = sf.distractor_face_box[0] as f32;
            g[51] = sf.distractor_face_box[1] as f32;
            g[52] = (sf.distractor_face_box[2] - sf.distractor_face_box[0]).max(0.01) as f32;
            g[53] = (sf.distractor_face_box[3] - sf.distractor_face_box[1]).max(0.01) as f32;
            g[54] = sf.distractor_torso_box[0] as f32;
            g[55] = sf.distractor_torso_box[1] as f32;
            g[56] = (sf.distractor_torso_box[2] - sf.distractor_torso_box[0]).max(0.01) as f32;
            g[57] = (sf.distractor_torso_box[3] - sf.distractor_torso_box[1]).max(0.01) as f32;
            g[62] = (sf.distractor_distance_m + 0.09) as f32;
        }
        g[58] = f32::from(at.binding_code);
        g[59] = f32::from(u8::from(at.occluded));
        g[60] = f32::from(self.shooting_mode as u8);
        g[61] = f32::from(u8::from(sf.kind.is_dynamic()));
        g[63] = at.visible_frac as f32;

        pack_one_system(
            &mut self.telem[TELEM_GLOBAL_F32S..TELEM_GLOBAL_F32S + TELEM_SYS_F32S],
            &self.sys_a,
            &profile,
            aperture_f,
            self.battery_mode,
            sf,
        );
        pack_one_system(
            &mut self.telem[TELEM_GLOBAL_F32S + TELEM_SYS_F32S..TELEM_OPTICS_OFFSET],
            &self.sys_b,
            &profile,
            aperture_f,
            self.battery_mode,
            sf,
        );

        // [320..328]: Single-source-of-truth resolved optics & rectilinear pinhole FoV projection
        // shared identically by `sim/wasm/src/scene.rs` and `web/af-lab/lab.js`.
        let opt = &mut self.telem[TELEM_OPTICS_OFFSET..TELEM_TOTAL_F32S];
        opt[0] = sf.fov_scale as f32;
        opt[1] = profile.lens.focal_length_mm as f32;
        opt[2] = profile.body.sensor.width_mm as f32;
        opt[3] = profile.body.sensor.height_mm as f32;
        opt[4] = equiv35_focal_mm(&profile) as f32;
        opt[5] = horizontal_fov_deg(&profile) as f32;
        opt[6] = sf.world_pan_xy[0] as f32;
        opt[7] = sf.world_pan_xy[1] as f32;

        self.masks[0..256].copy_from_slice(&self.sys_a.last_mask.subject_weight);
        self.masks[256..512].copy_from_slice(&self.sys_a.last_mask.obstacle_ignore);
        self.masks[512..768].copy_from_slice(&self.sys_b.last_mask.subject_weight);
        self.masks[768..1024].copy_from_slice(&self.sys_b.last_mask.obstacle_ignore);
    }
}

fn pack_one_system(
    out: &mut [f32],
    sys: &AfSystemInstance,
    profile: &gr_af_core::CameraProfile,
    aperture_f: f64,
    battery_mode: BatteryMode,
    sf: &SceneFrame,
) {
    out.fill(0.0);
    let focus_m = sys.focused_distance_m(profile, aperture_f);
    let dof = compute_dof_band(profile, aperture_f, focus_m);
    // Grade sharpness %, blur circle, and Sharp vs. Missed badge against the ACTIVE target plane
    // (tapped surface depth when a user tap is set, primary subject depth otherwise).
    let (_, eval_sp, eval_unfocusable) = sf.eval_target();
    let (target_coc_um, target_sharp) =
        sys.plane_blur_and_sharpness(profile, aperture_f, eval_sp.distance_m);
    let (target_px, _) = coc_um_to_sensor_and_vf_px(profile, target_coc_um, 640.0);
    // Perceptual viewfinder defocus radius (`0..28 px` on 640-px reference frame), directly
    // proportional to physical `coc_um / sensor_width_um` with zero bias when `coc <= 0.35 * std`.
    let vf_blur = |d_m: f64| -> f32 {
        let (c_um, _) = sys.plane_blur_and_sharpness(profile, aperture_f, d_m);
        let (_, vp) = coc_um_to_sensor_and_vf_px(profile, c_um, 640.0);
        (vp * 1.45).clamp(0.0, 28.0) as f32
    };
    let (total_mj, idle_mj, est_shots) = sys.energy_and_battery(profile, battery_mode);
    let xr = &sys.xray;

    // [0..20]: Core focus, optical DoF, per-plane blur radii, lock & hunt status.
    out[0] = focus_m as f32;
    out[1] = sys.effective_z_um() as f32;
    out[2] = sys.lens.true_lens_z_um() as f32;
    out[3] = (target_sharp * 100.0) as f32;
    out[4] = target_coc_um as f32;
    out[5] = target_px as f32;
    out[6] = vf_blur(sf.subject_distance_m); // portrait eye/face blur px
    out[7] = vf_blur(sf.shoulder_distance_m);
    out[8] = vf_blur(sf.midground_distance_m);
    out[9] = vf_blur(sf.bg_distance_m);
    out[10] = vf_blur(sf.fence_distance_m);
    out[11] = vf_blur(sf.branch_distance_m);
    out[12] = vf_blur(sf.glasses_distance_m);
    out[13] = vf_blur(sf.glare_distance_m);
    out[14] = vf_blur(sf.pole_distance_m);
    out[15] = dof.near_m as f32;
    out[16] = dof.far_m as f32;
    out[17] = dof.hyperfocal_m as f32;
    // UI display badge (`0=Idle, 1=Focusing, 2=SharpLock, 3=FalseGreen, 4=HonestNoLock, 5=Snap, 6=Coasting`).
    // Uses the single canonical `false_lock_coc_um(profile)` derived from `coc_standard_um`;
    // strictly post-hoc display telemetry and never feeds back into any controller.
    let fl_coc = false_lock_coc_um(profile);
    let ui_badge: u8 = match sys.badge {
        system::LockBadge::Standby => 0,
        system::LockBadge::Focusing => 1,
        system::LockBadge::Locked => {
            if eval_unfocusable || target_coc_um > fl_coc {
                3
            } else {
                2
            }
        }
        system::LockBadge::Failed => 4,
        system::LockBadge::SnapFallback => 5,
        system::LockBadge::Coasting => 6,
    };
    let opt_ms = |v: Option<f64>| -> f32 {
        match v {
            Some(x) if x.is_finite() && x > 0.0 => x as f32,
            _ => f32::NAN,
        }
    };
    let opt_nonneg = |v: Option<f64>| -> f32 {
        match v {
            Some(x) if x.is_finite() && x >= 0.0 => x as f32,
            _ => f32::NAN,
        }
    };
    out[18] = f32::from(ui_badge);
    out[19] = opt_ms(sys.settle_ms);

    // [20..36]: Sensor-shift mechanics, energy breakdown, battery, safety & stage codes.
    out[20] = sys.shift.z_um as f32;
    out[21] = sys.shift.axial_limit_um() as f32;
    out[22] = sys.shift.xy_um[0] as f32;
    out[23] = sys.shift.xy_um[1] as f32;
    out[24] = sys.shift.lateral_limit_um() as f32;
    out[25] = sys.shift.last_power_mw as f32;
    out[26] = f32::from(sys.shift.active_mode as u8);
    out[27] = f32::from(sys.shift_provenance() as u8);
    out[28] = sys.shift.coarse_handoffs as f32;
    out[29] = sys.lens.motor_energy_mj as f32;
    out[30] = sys.active_cpu_mj as f32;
    out[31] = sys.shift.coil_energy_mj as f32;
    out[32] = idle_mj as f32;
    out[33] = total_mj as f32;
    out[34] = est_shots as f32;
    out[35] = sys.lens.reversals as f32;

    // [36..62]: Stage-2 Tracker & Mask X-Ray (`[x, y, w, h]`) + Cross-Zone anchors + codes.
    out[36] = sys.active_roi[0] as f32;
    out[37] = sys.active_roi[1] as f32;
    out[38] = (sys.active_roi[2] - sys.active_roi[0]).max(0.0) as f32;
    out[39] = (sys.active_roi[3] - sys.active_roi[1]).max(0.0) as f32;
    out[40] = sys.track_box[0] as f32;
    out[41] = sys.track_box[1] as f32;
    out[42] = (sys.track_box[2] - sys.track_box[0]).max(0.0) as f32;
    out[43] = (sys.track_box[3] - sys.track_box[1]).max(0.0) as f32;
    if let Some(pb) = sys.person_box {
        out[44] = pb[0] as f32;
        out[45] = pb[1] as f32;
        out[46] = (pb[2] - pb[0]).max(0.0) as f32;
        out[47] = (pb[3] - pb[1]).max(0.0) as f32;
    }
    out[48] = sys.track_id as f32;
    out[49] = f32::from(sys.track_state as u8);
    out[50] = f32::from(sys.target_kind_code);
    out[51] = xr.det_confidence;
    out[52] = xr.appearance_sim;
    out[53] = xr.velocity_xy[0];
    out[54] = xr.velocity_xy[1];
    out[55] = xr.occluded_ms;
    out[56] = xr.size_est_m;
    out[57] = xr.size_sigma_m;
    out[58] = xr.mask_subject_frac;
    out[59] = xr.mask_obstacle_frac;
    out[60] = if sys.cfg.tracking_enabled && sys.cfg.obstacle_mask_enabled {
        f32::from(sys.cfg.mask_grid.side())
    } else {
        0.0
    };
    out[61] = f32::from(sys.anchor_count);

    // [62..68]: Up to 2 cross-zone borrowed inner-phase anchors `(x, y, conf)`.
    for i in 0..2usize {
        if i < sys.anchor_count as usize {
            out[62 + i * 3] = sys.anchors[i].x;
            out[63 + i * 3] = sys.anchors[i].y;
            out[64 + i * 3] = sys.anchors[i].conf;
        }
    }

    // [68..86]: 4-Stage decision codes, exposure/EV/dark-stack, belief & multi-peak X-Ray.
    out[68] = f32::from(sys.wake_decision as u8);
    out[69] = f32::from(sys.fusion_source as u8);
    out[70] = f32::from(xr.afc_state_code);
    out[71] = f32::from(xr.reason_code);
    out[72] = (sys.last_confidence * 100.0) as f32;
    out[73] = xr.frame_cpu_ms;
    out[74] = f32::from(xr.stack_k);
    out[75] = f32::from(xr.stack_n);
    out[76] = xr.iso as f32;
    out[77] = xr.exposure_ms;
    out[78] = xr.readout_fps;
    out[79] = xr.snr_db;
    out[80] = xr.belief_z_um;
    out[81] = xr.belief_sigma_um;
    out[82] = xr.secondary_peak_mass;
    out[83] = (sys.roi_pdaf_fraction * 100.0) as f32;
    out[84] = f32::from(u8::from(sys.cfg.oracle_mask))
        + 2.0 * f32::from(u8::from(sys.lens.visible_hunt()))
        + 4.0 * f32::from(u8::from(sys.wrong_way_first_step))
        + 8.0 * f32::from(u8::from(sys.shift.has_lateral_stabilization()));
    out[85] = sys.total_safety_violations() as f32;

    // [86..95]: Up to 3 phase correlation peaks `(z_um, score, role)`.
    for i in 0..3usize {
        out[86 + i * 3] = xr.peaks[i].z_um;
        out[87 + i * 3] = xr.peaks[i].score;
        out[88 + i * 3] = f32::from(xr.peaks[i].role);
    }

    // [95..104]: 3×3 ROI per-zone signed phase defocus (`µm`; `NaN` when blind/inactive).
    for zi in 0..9usize {
        out[95 + zi] = if xr.zone_phase_conf[zi] > 0.08 {
            xr.zone_phase_defocus_um[zi]
        } else {
            f32::NAN
        };
    }
    // [104..106]: Near-foreground plane blur px & canonical format standard CoC (`µm`).
    out[104] = vf_blur(sf.foreground_distance_m);
    out[105] = standard_coc_um(profile) as f32;
    // [106..128]: Split causal `id_ms` / physical `settle_ms` + post-hoc 3D ground-truth Tracking
    // audit (absent/unresolved values are encoded strictly as `NaN`, never `-1`; `0.0 ms` is a
    // valid completed re-lock when a behind-cover loss already recovers before full emergence).
    let au = &sys.audit;
    out[106] = opt_ms(sys.id_ms);
    out[107] = opt_ms(sys.settle_ms);
    out[108] = opt_nonneg(au.last_re_id_ms);
    out[109] = opt_nonneg(au.last_re_settle_ms);
    out[110] = opt_nonneg(au.mean_relock_ms());
    out[111] = opt_nonneg(au.held_pct());
    out[112] = opt_nonneg(au.sharp_pct());
    out[113] = au.drops as f32;
    out[114] = au.swaps as f32;
    out[115] = opt_nonneg(au.live_err_cm);
    out[116] = opt_nonneg(au.rms_err_cm());
    out[117] = au.scored_frames() as f32;
    out[118] = au.relock_count as f32;
    out[119] = if sf.distractor_present {
        vf_blur(sf.distractor_distance_m)
    } else {
        0.0
    };
    out[120] = if sf.distractor_present {
        vf_blur(sf.distractor_distance_m + 0.09)
    } else {
        0.0
    };
    out[121] = f32::from(au.live_frame_state);
    out[122] = opt_nonneg(au.visible_held_pct());
    out[123] = opt_nonneg(au.occluded_held_pct());
    out[124] = au.occluded_frames as f32;
    out[125] = opt_nonneg(au.pending_relock_ms());
    out[126] = opt_nonneg(au.pending_re_id_ms());
    out[127] = f32::from(u8::from(au.is_in_loss()));
}

// =============================================================================
// Minimal isolated zero-bindgen `extern "C"` WASM FFI module (0 `unsafe` blocks;
// `#[allow(unsafe_code)]` authorizes only `#[no_mangle]` export attributes on wasm32)
// =============================================================================

#[cfg(target_arch = "wasm32")]
#[allow(unsafe_code)]
mod wasm_ffi {
    use super::*;
    use crate::scene::{ObstacleFlags, PatternVariant};
    use std::cell::RefCell;

    thread_local! {
        static LAB: RefCell<DualAfLab> = RefCell::new(DualAfLab::new());
    }

    #[inline(never)]
    fn with_lab<R>(fallback: R, f: impl FnOnce(&mut DualAfLab) -> R) -> R {
        LAB.with(|cell| match cell.try_borrow_mut() {
            Ok(mut lab) => f(&mut lab),
            Err(_) => fallback,
        })
    }

    #[no_mangle]
    pub extern "C" fn lab_init(seed_lo: u32, seed_hi: u32) {
        with_lab((), |lab| {
            let seed = (u64::from(seed_hi) << 32) | u64::from(seed_lo);
            lab.seed = if seed == 0 { DEFAULT_LAB_SEED } else { seed };
            lab.rebuild_systems(true);
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_upload_ptr() -> usize {
        with_lab(0, |lab| lab.upload_buf.as_mut_ptr() as usize)
    }

    #[no_mangle]
    pub extern "C" fn lab_upload_cap() -> usize {
        MAX_UPLOAD_BYTES
    }

    #[no_mangle]
    pub extern "C" fn lab_load_person_head(byte_len: usize) -> u32 {
        with_lab(0, |lab| {
            if byte_len == 0 || byte_len > lab.upload_buf.len() {
                return 0;
            }
            let slice = lab.upload_buf[..byte_len].to_vec();
            let ok = lab.weights.load_person_head_q7(&slice);
            lab.pack_telemetry();
            u32::from(ok)
        })
    }

    #[no_mangle]
    pub extern "C" fn lab_load_mask_head(byte_len: usize) -> u32 {
        with_lab(0, |lab| {
            if byte_len == 0 || byte_len > lab.upload_buf.len() {
                return 0;
            }
            let slice = lab.upload_buf[..byte_len].to_vec();
            let ok = lab.weights.load_mask_embed_grmk(&slice);
            lab.pack_telemetry();
            u32::from(ok)
        })
    }

    #[no_mangle]
    pub extern "C" fn lab_set_custom_rgb(byte_len: usize) -> u32 {
        with_lab(0, |lab| {
            if byte_len != LV_RGB_BYTES || byte_len > lab.upload_buf.len() {
                return 0;
            }
            let frame = lab.upload_buf[..LV_RGB_BYTES].to_vec();
            let ok = lab.world.set_custom_rgb(&frame);
            if ok {
                let (profile, _) = resolve_camera_profile(lab.camera_idx, &lab.hw);
                let ts = lab.timestamp_ms;
                let seed = lab.seed;
                let sf =
                    lab.world
                        .evaluate_with_fov(ts, 1000.0 / 60.0, seed, profile_fov(&profile));
                sf.render_live_view_rgb(Some(&frame), &mut lab.lv_rgb);
                lab.last_scene = sf;
                lab.pack_telemetry();
            }
            u32::from(ok)
        })
    }

    #[no_mangle]
    pub extern "C" fn lab_clear_custom_rgb() {
        with_lab((), |lab| {
            lab.world.clear_custom_rgb();
            lab.rebuild_systems(true);
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_set_camera(camera_idx: u32) {
        with_lab((), |lab| lab.set_camera(camera_idx as usize));
    }

    #[no_mangle]
    pub extern "C" fn lab_set_hardware(
        aperture_f: f32,
        phase_area_pct: f32,
        motor_speed_scale: f32,
        shift_cap: u32,
    ) {
        with_lab((), |lab| {
            lab.hw.aperture_f =
                (aperture_f.is_finite() && aperture_f > 0.0).then_some(f64::from(aperture_f));
            lab.hw.phase_area_pct = (phase_area_pct.is_finite() && phase_area_pct >= 0.0)
                .then_some(f64::from(phase_area_pct));
            if motor_speed_scale.is_finite() && motor_speed_scale > 0.0 {
                lab.hw.motor_speed_scale = f64::from(motor_speed_scale).clamp(0.25, 2.50);
            }
            lab.hw.sensor_shift_capability =
                SensorShiftCapability::from_u8(shift_cap.min(255) as u8);
            lab.rebuild_systems(false);
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_set_optics(focal_mm: f32, sensor_w_mm: f32) {
        with_lab((), |lab| {
            let f = (focal_mm.is_finite() && focal_mm > 0.0).then_some(f64::from(focal_mm));
            let sw =
                (sensor_w_mm.is_finite() && sensor_w_mm > 0.0).then_some(f64::from(sensor_w_mm));
            lab.set_custom_optics(f, sw);
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_set_aperture_live(aperture_f: f32) {
        with_lab((), |lab| {
            let next =
                (aperture_f.is_finite() && aperture_f > 0.0).then_some(f64::from(aperture_f));
            lab.set_aperture_live(next);
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_set_af_lock(locked: u32) {
        with_lab((), |lab| lab.set_af_lock(locked != 0));
    }

    #[no_mangle]
    pub extern "C" fn lab_set_ev(ev: f32, use_override: u32) {
        with_lab((), |lab| {
            lab.world.ev_override = if use_override != 0 && ev.is_finite() {
                Some(f64::from(ev).clamp(-4.0, 15.0))
            } else {
                None
            };
            let (profile, _) = resolve_camera_profile(lab.camera_idx, &lab.hw);
            let ts = lab.timestamp_ms;
            let seed = lab.seed;
            lab.last_scene =
                lab.world
                    .evaluate_with_fov(ts, 1000.0 / 60.0, seed, profile_fov(&profile));
            lab.last_scene
                .render_live_view_rgb(lab.world.custom_rgb_slice(), &mut lab.lv_rgb);
            if !lab.af_locked
                && matches!(lab.shooting_mode, ShootingMode::SingleShot)
                && (lab.sys_a.terminal_status.is_some() || lab.sys_b.terminal_status.is_some())
            {
                lab.half_press(true);
            } else {
                lab.pack_telemetry();
            }
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_set_scene(scene_idx: u32) {
        with_lab((), |lab| {
            lab.set_scene(SceneKind::from_u8(scene_idx.min(255) as u8));
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_set_pattern(pattern_idx: u32) {
        with_lab((), |lab| {
            lab.world.pattern = PatternVariant::from_u8(pattern_idx.min(255) as u8);
            lab.rebuild_systems(true);
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_set_obstacles(bits: u32) {
        with_lab((), |lab| {
            lab.world.obstacles = ObstacleFlags::from_bits((bits & 0x1F) as u8);
            lab.rebuild_systems(true);
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_set_preset(side: u32, preset_idx: u32) {
        with_lab((), |lab| {
            lab.set_preset(
                side.min(1) as u8,
                AfPreset::from_u8(preset_idx.min(255) as u8),
            );
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_set_fuji_afc_set(set_num: u32) {
        with_lab((), |lab| {
            lab.set_fuji_afc_set(fuji_afc_set_from_u8(set_num.min(255) as u8));
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_set_toggle(side: u32, toggle_id: u32, value: u32) {
        with_lab((), |lab| {
            lab.set_toggle(
                side.min(1) as u8,
                toggle_id.min(255) as u8,
                value.min(255) as u8,
            );
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_set_b_toggle(toggle_id: u32, value: u32) {
        with_lab((), |lab| {
            lab.set_b_toggle(toggle_id.min(255) as u8, value.min(255) as u8);
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_set_shooting_mode(mode: u32) {
        with_lab((), |lab| {
            lab.set_shooting_mode(ShootingMode::from_u8(mode.min(255) as u8));
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_set_battery_mode(mode: u32) {
        with_lab((), |lab| {
            lab.battery_mode = BatteryMode::from_u8(mode.min(255) as u8);
            lab.rebuild_systems(false);
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_half_press(pressed: u32) {
        with_lab((), |lab| lab.half_press(pressed != 0));
    }

    #[no_mangle]
    pub extern "C" fn lab_full_press() {
        with_lab((), |lab| lab.full_press_shutter());
    }

    #[no_mangle]
    pub extern "C" fn lab_reset() {
        with_lab((), |lab| {
            lab.s1_held = true;
            lab.af_locked = false;
            lab.world.ev_override = None;
            lab.rebuild_systems(true);
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_refocus() {
        with_lab((), |lab| {
            // Re-run a fair shared-start focus race while preserving any active tap & pan.
            let saved_tap = lab.world.save_tap_binding();
            let saved_pan = lab.world.pan_xy;
            lab.af_locked = false;
            lab.s1_held = true;
            lab.rebuild_systems(false);
            lab.world.pan_xy = saved_pan;
            lab.world.restore_tap_binding(saved_tap);
            if saved_tap.0.is_some() {
                let (profile, _) = resolve_camera_profile(lab.camera_idx, &lab.hw);
                lab.last_scene = lab.world.evaluate_with_fov(
                    lab.timestamp_ms,
                    1000.0 / 60.0,
                    lab.seed,
                    profile_fov(&profile),
                );
                lab.last_scene
                    .render_live_view_rgb(lab.world.custom_rgb_slice(), &mut lab.lv_rgb);
                lab.pack_telemetry();
            }
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_tap_focus(nx: f32, ny: f32) {
        with_lab((), |lab| lab.tap_focus(f64::from(nx), f64::from(ny)));
    }

    #[no_mangle]
    pub extern "C" fn lab_drag_subject(nx: f32, ny: f32, dist_m: f32) {
        with_lab((), |lab| {
            let (profile, _) = resolve_camera_profile(lab.camera_idx, &lab.hw);
            if nx >= 0.0 && ny >= 0.0 {
                let m = if lab.world.custom_rgb_slice().is_some() {
                    1.0
                } else {
                    pinhole_fov_scale(&profile)
                };
                lab.world
                    .set_subject_xy_with_fov_scale(f64::from(nx), f64::from(ny), m);
            }
            if dist_m > 0.0 {
                lab.world.set_subject_distance_m(f64::from(dist_m));
            }
            let ts = lab.timestamp_ms;
            let seed = lab.seed;
            lab.last_scene =
                lab.world
                    .evaluate_with_fov(ts, 1000.0 / 60.0, seed, profile_fov(&profile));
            lab.last_scene
                .render_live_view_rgb(lab.world.custom_rgb_slice(), &mut lab.lv_rgb);
            if !lab.af_locked
                && matches!(lab.shooting_mode, ShootingMode::SingleShot)
                && (lab.sys_a.terminal_status.is_some() || lab.sys_b.terminal_status.is_some())
            {
                lab.half_press(true);
            } else {
                lab.pack_telemetry();
            }
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_set_pan(pan_x: f32, pan_y: f32) {
        with_lab((), |lab| {
            lab.world.set_pan(f64::from(pan_x), f64::from(pan_y));
            // Update scene geometry immediately so pan/reframe feels live even while paused.
            let (profile, _) = resolve_camera_profile(lab.camera_idx, &lab.hw);
            let ts = lab.timestamp_ms;
            let seed = lab.seed;
            lab.last_scene =
                lab.world
                    .evaluate_preview(ts, 1000.0 / 60.0, seed, profile_fov(&profile));
            lab.last_scene
                .render_live_view_rgb(lab.world.custom_rgb_slice(), &mut lab.lv_rgb);
            lab.pack_telemetry();
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_trigger_whip_pan() {
        with_lab((), |lab| {
            let now = lab.timestamp_ms;
            lab.world.trigger_whip_pan(now);
            if matches!(lab.shooting_mode, ShootingMode::SingleShot) {
                lab.half_press(true);
            }
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_step(dt_ms: f32) {
        with_lab((), |lab| lab.tick(f64::from(dt_ms)));
    }

    #[no_mangle]
    pub extern "C" fn lab_telem_ptr() -> usize {
        with_lab(0, |lab| lab.telem.as_ptr() as usize)
    }

    #[no_mangle]
    pub extern "C" fn lab_telem_len() -> usize {
        TELEM_TOTAL_F32S
    }

    #[no_mangle]
    pub extern "C" fn lab_mask_ptr() -> usize {
        with_lab(0, |lab| lab.masks.as_ptr() as usize)
    }

    #[no_mangle]
    pub extern "C" fn lab_mask_len() -> usize {
        MASK_BUF_BYTES
    }

    #[no_mangle]
    pub extern "C" fn lab_lv_rgb_ptr() -> usize {
        with_lab(0, |lab| lab.lv_rgb.as_ptr() as usize)
    }

    #[no_mangle]
    pub extern "C" fn lab_lv_rgb_len() -> usize {
        LV_RGB_BYTES
    }

    #[no_mangle]
    pub extern "C" fn lab_curve_copy(side: u32) -> usize {
        with_lab(0, |lab| {
            let xr = if side == 0 {
                lab.sys_a.xray
            } else {
                lab.sys_b.xray
            };
            let mut jb = JsonBuf::with_capacity(256);
            jb.raw("[");
            let n = usize::from(xr.curve_len.min(12));
            for i in 0..n {
                if i > 0 {
                    jb.raw(",");
                }
                jb.raw("[");
                jb.fixed(f64::from(xr.curve_z_um[i]), 1);
                jb.raw(",");
                jb.fixed(f64::from(xr.curve_fv[i]), 3);
                jb.raw("]");
            }
            jb.raw("]");
            lab.json_buf = jb.finish();
            lab.json_buf.len()
        })
    }

    #[no_mangle]
    pub extern "C" fn lab_build_catalog() -> usize {
        with_lab(0, |lab| lab.write_catalog_json().len())
    }

    #[no_mangle]
    pub extern "C" fn lab_run_batch(trials: u32, scope: u32, seed: u32) -> usize {
        with_lab(0, |lab| {
            let s = if seed == 0 {
                DEFAULT_LAB_SEED
            } else {
                u64::from(seed)
            };
            let _ = lab.run_batch_scoped(trials.clamp(1, 200), scope.min(2) as u8, s);
            lab.json_buf.len()
        })
    }

    #[no_mangle]
    pub extern "C" fn lab_batch_begin(trials: u32, scope: u32, seed: u32) -> u32 {
        with_lab(0, |lab| {
            let s = if seed == 0 {
                DEFAULT_LAB_SEED
            } else {
                u64::from(seed)
            };
            lab.batch_begin(trials.clamp(1, 200), scope.min(2) as u8, s)
        })
    }

    #[no_mangle]
    pub extern "C" fn lab_batch_step(chunk: u32) -> u32 {
        with_lab(0, |lab| lab.batch_step(chunk))
    }

    #[no_mangle]
    pub extern "C" fn lab_batch_finish() -> usize {
        with_lab(0, |lab| lab.batch_finish())
    }

    #[no_mangle]
    pub extern "C" fn lab_json_ptr() -> usize {
        with_lab(0, |lab| lab.json_buf.as_ptr() as usize)
    }

    #[no_mangle]
    pub extern "C" fn lab_json_len() -> usize {
        with_lab(0, |lab| lab.json_buf.len())
    }
}
