//! `#![forbid(unsafe_code)]`, zero-bindgen Rust/WebAssembly dual-instance interactive Autofocus Lab
//! built directly on the camera-agnostic `#![no_std]` [`gr_af_core`] and [`gr_af_vision`] crates.
//!
//! Runs Side-by-Side **System A** (default: Stock Camera) vs. **System B** (default: Full 4-Stage
//! Whole-System) at 60–120 Hz on bit-identical scene, gyro, and photon-noise stimuli across all 8
//! built-in camera profiles, all 8 interactive real-world scenarios (plus 100%-local dropped photos
//! and live webcam frames), all 4 physical Sensor-Shift AF modes, all 3 shooting modes, all 4
//! battery modes, optical Depth-of-Field + EV simulation, full 4-stage Model/AF X-Ray telemetry,
//! and an in-browser seeded 100-shot paired benchmark.

#![cfg_attr(not(target_arch = "wasm32"), forbid(unsafe_code))]
#![cfg_attr(target_arch = "wasm32", deny(unsafe_code))]

pub mod batch;
mod fmt_num;
pub mod plant;
pub mod scene;
pub mod sensor_shift;
pub mod system;

#[cfg(test)]
mod tests;

use batch::{run_paired_batch, BatchReport, BatchRequest};
use fmt_num::JsonBuf;
use gr_af_core::{profiles, PhaseDetectSpec};
use plant::{
    body_has_native_ibis, coc_um_to_sensor_and_vf_px, compute_dof_band, distance_m_to_extension_um,
    pdaf_rect_norm, resolve_camera_profile, BatteryModel, HardwareOverrides, ROI_GRID_CELLS,
};
use scene::{SceneFrame, SceneKind, SceneWorld, LV_RGB_BYTES};
use sensor_shift::{SensorShiftCapability, SensorShiftMode};
use system::{
    AfPreset, AfSystemConfig, AfSystemInstance, BatteryMode, MaskGridSize, ShootingMode, StepInput,
    VisionWeightsBank,
};

/// Maximum input upload size (`192 KiB`, fits `person_head_nano_v1.q7` [108 KB] and `128×96` RGB [36 KB]).
#[cfg(target_arch = "wasm32")]
const MAX_UPLOAD_BYTES: usize = 196_608;
/// Shared global telemetry `f32` header length.
pub const TELEM_GLOBAL_F32S: usize = 40;
/// Per-system telemetry `f32` block length (System A at `40..144`, System B at `144..248`).
pub const TELEM_SYS_F32S: usize = 104;
/// Total packed `f32` telemetry count (`40 + 2 * 104 = 248` floats = `992 B`, zero GC per frame).
pub const TELEM_TOTAL_F32S: usize = TELEM_GLOBAL_F32S + 2 * TELEM_SYS_F32S;
/// Packed `16×16` mask byte buffer (`[subj_a(256), obs_a(256), subj_b(256), obs_b(256)] = 1,024 B`).
pub const MASK_BUF_BYTES: usize = ROI_GRID_CELLS * 4;

/// Default deterministic lab session seed.
pub const DEFAULT_LAB_SEED: u64 = 20_261_227;

/// Complete dual-instance interactive Autofocus Lab session.
pub struct DualAfLab {
    pub camera_idx: usize,
    pub hw: HardwareOverrides,
    pub world: SceneWorld,
    pub cfg_a: AfSystemConfig,
    pub cfg_b: AfSystemConfig,
    pub shooting_mode: ShootingMode,
    pub battery_mode: BatteryMode,
    pub sys_a: AfSystemInstance,
    pub sys_b: AfSystemInstance,
    pub weights: VisionWeightsBank,
    pub seed: u64,
    pub frame_idx: u64,
    pub timestamp_ms: f64,
    pub s1_held: bool,
    pending_s2: bool,
    pub last_scene: SceneFrame,
    lv_rgb: Box<[u8; LV_RGB_BYTES]>,
    telem: [f32; TELEM_TOTAL_F32S],
    masks: [u8; MASK_BUF_BYTES],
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
        let mut world = SceneWorld::new(SceneKind::ClutterAndObstacles);
        let cfg_a = AfSystemConfig::for_preset(AfPreset::StockCamera);
        let cfg_b = AfSystemConfig::for_preset(AfPreset::FullWholeSystem);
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
        let last_scene = world.evaluate(0.0, 1000.0 / 60.0, seed);
        let mut lv_rgb = Box::new([0u8; LV_RGB_BYTES]);
        last_scene.render_live_view_rgb(None, &mut lv_rgb);
        let mut lab = Self {
            camera_idx,
            hw,
            world,
            cfg_a,
            cfg_b,
            shooting_mode,
            battery_mode,
            sys_a,
            sys_b,
            weights: VisionWeightsBank::new(),
            seed,
            frame_idx: 0,
            timestamp_ms: 0.0,
            s1_held: true,
            pending_s2: false,
            last_scene,
            lv_rgb,
            telem: [0.0; TELEM_TOTAL_F32S],
            masks: [0u8; MASK_BUF_BYTES],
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
        if reset_clock {
            self.frame_idx = 0;
            self.timestamp_ms = 0.0;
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
        self.last_scene = self
            .world
            .evaluate(self.timestamp_ms, 1000.0 / 60.0, self.seed);
        self.last_scene
            .render_live_view_rgb(self.world.custom_rgb_slice(), &mut self.lv_rgb);
        self.pack_telemetry();
    }

    pub fn set_camera(&mut self, idx: usize) {
        self.camera_idx = idx.min(profiles::ALL.len() - 1);
        // Reset custom aperture & phase coverage to the selected camera's authentic defaults.
        self.hw.aperture_f = None;
        self.hw.phase_area_pct = None;
        self.hw.motor_speed_scale = 1.0;
        self.hw.sensor_shift_capability = SensorShiftCapability::AutoFromBody;
        self.rebuild_systems(true);
    }

    pub fn set_scene(&mut self, kind: SceneKind) {
        self.world.set_scene(kind);
        // Automatically engage Continuous shooting on Walking+Pole, Single-Shot otherwise (still user-overridable).
        self.s1_held = true;
        self.rebuild_systems(true);
    }

    pub fn set_preset(&mut self, side: u8, preset: AfPreset) {
        let cfg = AfSystemConfig::for_preset(preset);
        if side == 0 {
            self.cfg_a = cfg;
        } else {
            self.cfg_b = cfg;
        }
        self.rebuild_systems(true);
    }

    pub fn set_b_toggle(&mut self, toggle_id: u8, value: u8) {
        self.cfg_b.mark_custom_toggle();
        match toggle_id {
            0 => self.cfg_b.tracking_enabled = value != 0,
            1 => self.cfg_b.mask_grid = MaskGridSize::from_u8(value),
            2 => self.cfg_b.phase_enabled = value != 0,
            3 => self.cfg_b.cross_zone_enabled = value != 0,
            4 => self.cfg_b.contrast_dfd_enabled = value != 0,
            5 => self.cfg_b.dark_stack_enabled = value != 0,
            6 => self.cfg_b.anti_stripe_enabled = value != 0,
            7 => self.cfg_b.sensor_shift = SensorShiftMode::from_u8(value),
            _ => {}
        }
        self.rebuild_systems(true);
    }

    pub fn half_press(&mut self, pressed: bool) {
        self.s1_held = pressed;
        if pressed {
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
            for _ in 0..18 {
                self.tick(1000.0 / 60.0);
                if self.sys_a.terminal_status.is_some() && self.sys_b.terminal_status.is_some() {
                    break;
                }
            }
        } else {
            self.pack_telemetry();
        }
    }

    pub fn tap_focus(&mut self, nx: f64, ny: f64) {
        if nx.is_finite() && ny.is_finite() {
            if nx < 0.0 || ny < 0.0 {
                self.world.user_tap = None;
            } else {
                self.world.user_tap = Some([nx.clamp(0.03, 0.97), ny.clamp(0.03, 0.97)]);
            }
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
        let sf = self.world.evaluate(self.timestamp_ms, dt, self.seed);
        // Re-render `128×96` RGB frame every other tick (30 Hz, faster than 10–15 Hz tracker rate)
        // and immediately on frame 0 or custom/tap changes — identical bytes passed to A and B!
        if self.frame_idx == 0 || self.frame_idx.is_multiple_of(2) {
            sf.render_live_view_rgb(self.world.custom_rgb_slice(), &mut self.lv_rgb);
        }
        let s2 = self.pending_s2;
        self.pending_s2 = false;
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

    /// Runs the seeded paired 100-shot benchmark for the current camera, settings, and systems.
    pub fn run_batch(&mut self, trials: u32, all_scenes: bool, seed: u64) -> BatchReport {
        let req = BatchRequest {
            camera_idx: self.camera_idx,
            hw: self.hw,
            base_scene: self.world.kind,
            base_pattern: self.world.pattern,
            base_obstacles: self.world.obstacles,
            ev_override: self.world.ev_override,
            all_scenes,
            cfg_a: self.cfg_a,
            cfg_b: self.cfg_b,
            shooting_mode: self.shooting_mode,
            battery_mode: self.battery_mode,
            trials,
            seed,
        };
        let report = run_paired_batch(&req, self.world.custom_rgb_slice());
        self.json_buf = report.to_json();
        report
    }

    pub fn telemetry(&self) -> &[f32; TELEM_TOTAL_F32S] {
        &self.telem
    }

    pub fn mask_buffer(&self) -> &[u8; MASK_BUF_BYTES] {
        &self.masks
    }

    /// Builds static + live camera catalog JSON for all 8 built-in `gr_af_core::profiles::ALL`.
    pub fn write_catalog_json(&mut self) -> &str {
        let mut jb = JsonBuf::with_capacity(2_600);
        jb.raw("{\"cameras\":[");
        for (i, p) in profiles::ALL.iter().enumerate() {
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
            jb.raw("{");
            jb.kv_u64("index", i as u64, true);
            jb.kv_str("id", p.id.as_str());
            jb.kv_str("name", p.display_name.as_str());
            for (k, v, dec) in [
                ("focalMm", p.lens.focal_length_mm, 1u8),
                ("minF", p.lens.min_f_number, 1),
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
            ] {
                jb.kv_fixed(k, v, dec);
            }
            jb.kv_str("phaseKind", pd_kind);
            jb.raw(",\"hasIbis\":");
            jb.boolean(body_has_native_ibis(p));
            jb.kv_u64("maxSps", u64::from(p.lens.actuator.max_velocity_sps), false);
            jb.kv_str("batteryName", bat.pack_name);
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
        let subj_z = distance_m_to_extension_um(&profile, aperture_f, sf.subject_distance_m);
        let crit_half = profile.lens.critical_half_dof_um(aperture_f);
        let std_half = profile
            .lens
            .half_dof_um(aperture_f, profile.lens.coc_standard_um.max(12.0));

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
        g[9] = subj_z as f32;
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
            + 16.0 * f32::from(u8::from(sf.unfocusable));

        pack_one_system(
            &mut self.telem[TELEM_GLOBAL_F32S..TELEM_GLOBAL_F32S + TELEM_SYS_F32S],
            &self.sys_a,
            &profile,
            aperture_f,
            self.battery_mode,
            sf,
        );
        pack_one_system(
            &mut self.telem[TELEM_GLOBAL_F32S + TELEM_SYS_F32S..TELEM_TOTAL_F32S],
            &self.sys_b,
            &profile,
            aperture_f,
            self.battery_mode,
            sf,
        );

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
    let (subj_coc_um, subj_sharp) =
        sys.plane_blur_and_sharpness(profile, aperture_f, sf.subject_distance_m);
    let (subj_px, subj_vf_px) = coc_um_to_sensor_and_vf_px(profile, subj_coc_um, 640.0);
    let vf_blur = |d_m: f64| -> f32 {
        let (c_um, _) = sys.plane_blur_and_sharpness(profile, aperture_f, d_m);
        let (_, vp) = coc_um_to_sensor_and_vf_px(profile, c_um, 640.0);
        // Scale perceptually to realistic viewfinder circle radius (`0..26 px`).
        (vp * 0.85).clamp(0.0, 26.0) as f32
    };
    let (total_mj, idle_mj, est_shots) = sys.energy_and_battery(profile, battery_mode);
    let xr = &sys.xray;

    // [0..20]: Core focus, optical DoF, per-plane blur radii, lock & hunt status.
    out[0] = focus_m as f32;
    out[1] = sys.effective_z_um() as f32;
    out[2] = sys.lens.true_lens_z_um() as f32;
    out[3] = (subj_sharp * 100.0) as f32;
    out[4] = subj_coc_um as f32;
    out[5] = subj_px as f32;
    out[6] = (subj_vf_px * 0.85).clamp(0.0, 26.0) as f32; // subject eye blur px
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
    // False-green detection is strictly post-hoc display telemetry and never feeds back into any controller.
    let fl_coc = (profile.lens.coc_standard_um * 1.65).max(30.0);
    let ui_badge: u8 = match sys.badge {
        system::LockBadge::Standby => 0,
        system::LockBadge::Focusing => 1,
        system::LockBadge::Locked => {
            if sf.unfocusable || subj_coc_um > fl_coc {
                3
            } else {
                2
            }
        }
        system::LockBadge::Failed => 4,
        system::LockBadge::SnapFallback => 5,
        system::LockBadge::Coasting => 6,
    };
    out[18] = f32::from(ui_badge);
    out[19] = sys.lock_time_ms.unwrap_or(-1.0) as f32;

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
    out[60] = f32::from(sys.cfg.mask_grid.side());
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
                let ts = lab.timestamp_ms;
                let seed = lab.seed;
                let sf = lab.world.evaluate(ts, 1000.0 / 60.0, seed);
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
    pub extern "C" fn lab_set_ev(ev: f32, use_override: u32) {
        with_lab((), |lab| {
            lab.world.ev_override = if use_override != 0 && ev.is_finite() {
                Some(f64::from(ev).clamp(-4.0, 15.0))
            } else {
                None
            };
            let ts = lab.timestamp_ms;
            let seed = lab.seed;
            lab.last_scene = lab.world.evaluate(ts, 1000.0 / 60.0, seed);
            if matches!(lab.shooting_mode, ShootingMode::SingleShot)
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
    pub extern "C" fn lab_set_b_toggle(toggle_id: u32, value: u32) {
        with_lab((), |lab| {
            lab.set_b_toggle(toggle_id.min(255) as u8, value.min(255) as u8);
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_set_shooting_mode(mode: u32) {
        with_lab((), |lab| {
            lab.shooting_mode = ShootingMode::from_u8(mode.min(255) as u8);
            lab.s1_held = true;
            lab.rebuild_systems(true);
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
            lab.rebuild_systems(true);
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_tap_focus(nx: f32, ny: f32) {
        with_lab((), |lab| lab.tap_focus(f64::from(nx), f64::from(ny)));
    }

    #[no_mangle]
    pub extern "C" fn lab_drag_subject(nx: f32, ny: f32, dist_m: f32) {
        with_lab((), |lab| {
            if nx >= 0.0 && ny >= 0.0 {
                lab.world.set_subject_xy(f64::from(nx), f64::from(ny));
            }
            if dist_m > 0.0 {
                lab.world.set_subject_distance_m(f64::from(dist_m));
            }
            if matches!(lab.shooting_mode, ShootingMode::SingleShot)
                && (lab.sys_a.terminal_status.is_some() || lab.sys_b.terminal_status.is_some())
            {
                lab.half_press(true);
            }
        });
    }

    #[no_mangle]
    pub extern "C" fn lab_set_pan(pan_x: f32, pan_y: f32) {
        with_lab((), |lab| {
            lab.world.set_pan(f64::from(pan_x), f64::from(pan_y));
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
    pub extern "C" fn lab_run_batch(trials: u32, all_scenes: u32, seed: u32) -> usize {
        with_lab(0, |lab| {
            let s = if seed == 0 {
                DEFAULT_LAB_SEED
            } else {
                u64::from(seed)
            };
            let _ = lab.run_batch(trials.clamp(1, 200), all_scenes != 0, s);
            lab.json_buf.len()
        })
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
