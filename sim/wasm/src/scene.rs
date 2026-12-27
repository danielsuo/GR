//! Interactive 12-scenario real-world video world (6 still & obstacle + 6 dynamic tracking) plus
//! optional 100%-local custom photo/webcam source.
//!
//! Produces identical per-frame stimulus for System A and System B:
//! - Deterministic `128×96` RGB live-view pixel buffer fed directly into `gr-af-vision`'s
//!   `SubjectTracker` + `ClassicalMaskBackend` (and optional `PersonHead-Nano` / `MaskEmbedHead`).
//! - Physical multi-plane scene layers (primary subject eye/face/torso, optional crossing second
//!   person at an independent depth, street/cafe/bar/blind background, individually toggleable
//!   foreground glasses/chain-link fence/branches/window glare, foreground pillar / passing pole,
//!   and ego-motion gyro rotation + whip-pan) used strictly inside the forward optics plant and
//!   post-hoc audit and never exposed to causal controllers.

use crate::plant::{
    pinhole_fov_scale_from_fov_x, REF_PINHOLE_FOV_X, REF_PINHOLE_SENSOR_H_MM,
    REF_PINHOLE_SENSOR_W_MM,
};

/// Live-view width matching `gr-af-vision` (`128 px`).
pub const LV_WIDTH: usize = 128;
/// Live-view height matching `gr-af-vision` (`96 px`).
pub const LV_HEIGHT: usize = 96;
/// Packed RGB24 byte length (`128 * 96 * 3 = 36,864 B`).
pub const LV_RGB_BYTES: usize = LV_WIDTH * LV_HEIGHT * 3;

/// Shared rectilinear pinhole optical axis in normalized `[0, 1]^2` viewfinder coordinates
/// (mirrored identically in `web/af-lab/lab.js` for 1:1 pixel-exact multi-focal-length framing).
pub const PINHOLE_AXIS_X: f64 = 0.50;
pub const PINHOLE_AXIS_Y: f64 = 0.40;

/// Projects a reference `28 mm`-eq. horizontal coordinate into camera sensor space.
#[inline]
pub fn pinhole_proj_x(wx: f64, fov_scale: f64) -> f64 {
    PINHOLE_AXIS_X + fov_scale * (wx - PINHOLE_AXIS_X)
}

/// Projects a reference `28 mm`-eq. vertical coordinate into camera sensor space.
#[inline]
pub fn pinhole_proj_y(wy: f64, fov_scale: f64) -> f64 {
    PINHOLE_AXIS_Y + fov_scale * (wy - PINHOLE_AXIS_Y)
}

/// Inverse-projects a camera sensor horizontal coordinate back to reference `28 mm`-eq. world space.
#[inline]
pub fn pinhole_unproj_x(sx: f64, fov_scale: f64) -> f64 {
    let m = fov_scale.max(1e-6);
    PINHOLE_AXIS_X + (sx - PINHOLE_AXIS_X) / m
}

/// Inverse-projects a camera sensor vertical coordinate back to reference `28 mm`-eq. world space.
#[inline]
pub fn pinhole_unproj_y(sy: f64, fov_scale: f64) -> f64 {
    let m = fov_scale.max(1e-6);
    PINHOLE_AXIS_Y + (sy - PINHOLE_AXIS_Y) / m
}

/// Projects a reference `28 mm`-eq. axis-aligned rectangle `[x0, y0, x1, y1]` into camera sensor space.
#[inline]
pub fn pinhole_proj_rect(r: [f64; 4], fov_scale: f64) -> [f64; 4] {
    [
        pinhole_proj_x(r[0], fov_scale),
        pinhole_proj_y(r[1], fov_scale),
        pinhole_proj_x(r[2], fov_scale),
        pinhole_proj_y(r[3], fov_scale),
    ]
}

/// Clips an unclamped sensor-space bounding box to the visible `[0.0, 1.0]^2` sensor frame.
#[inline]
fn clip_sensor_box(b: [f64; 4]) -> [f64; 4] {
    let x0 = b[0].clamp(0.0, 1.0);
    let y0 = b[1].clamp(0.0, 1.0);
    let x1 = b[2].clamp(x0, 1.0);
    let y1 = b[3].clamp(y0, 1.0);
    [x0, y0, x1, y1]
}

/// The 12 built-in real-world autofocus scenarios (preserving wire IDs `0..=7` and adding four
/// purpose-built dynamic tracking scenarios `8..=11`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum SceneKind {
    /// 1. Daylight street portrait (Eye -> Face -> Head -> Person hierarchy).
    #[default]
    DaylightStreetPortrait = 0,
    /// 2. Macro-to-street jump (lens parked at close macro, subject at street distance).
    MacroToStreetJump = 1,
    /// 3. Outer-corner phase-blind subject with connected torso reaching the inner phase zone.
    OuterCornerPhaseBlind = 2,
    /// 4. Foreground clutter: individually toggleable glasses, chain-link fence, branches, glare.
    ClutterAndObstacles = 3,
    /// 5. Approaching walker passing behind a close streetlamp pole (continuous weave in Tracking).
    WalkingAndPoleOcclusion = 4,
    /// 6. Handheld reframe pan into outer phase-blind zone plus high-rate gyro whip-pan recovery.
    ReframeAndWhipPan = 5,
    /// 7. Dim bar & night street with handheld micro-tremor and bright background neon.
    DimBarAndNight = 6,
    /// 8. Horizontal window blinds, repeating architectural stripes, and low-texture flat wall.
    FlatBlindsAndStripes = 7,
    /// 9. Flagship Tracking scene: continuous lateral walk behind a solid foreground pillar while
    ///    crossing paths with a second distinct person walking the opposite way at a closer depth.
    PillarAndCrowdCrossover = 8,
    /// 10. Fast lateral zig-zag + sudden depth sprints (`4.2 m <-> 0.95 m`) + abrupt dead stops.
    ErraticSprintAndStop = 9,
    /// 11. Continuous lateral + depth walk (`3.4 m <-> 1.5 m`) behind foreground chain-link fence
    ///     (optional overhanging branches toggleable in `Scene`).
    WalkBehindFence = 10,
    /// 12. Dim cafe walk (`EV +0.5`) with lateral + depth motion and warm background bokeh lights.
    DimCafeWalk = 11,
}

impl SceneKind {
    pub const ALL: [Self; 12] = [
        Self::DaylightStreetPortrait,
        Self::MacroToStreetJump,
        Self::OuterCornerPhaseBlind,
        Self::ClutterAndObstacles,
        Self::WalkingAndPoleOcclusion,
        Self::ReframeAndWhipPan,
        Self::DimBarAndNight,
        Self::FlatBlindsAndStripes,
        Self::PillarAndCrowdCrossover,
        Self::ErraticSprintAndStop,
        Self::WalkBehindFence,
        Self::DimCafeWalk,
    ];

    /// The 6 still & obstacle scenarios.
    pub const STILL: [Self; 6] = [
        Self::DaylightStreetPortrait,
        Self::MacroToStreetJump,
        Self::OuterCornerPhaseBlind,
        Self::ClutterAndObstacles,
        Self::DimBarAndNight,
        Self::FlatBlindsAndStripes,
    ];

    /// The 6 dynamic multi-event tracking scenarios (flagship first).
    pub const DYNAMIC: [Self; 6] = [
        Self::PillarAndCrowdCrossover,
        Self::ErraticSprintAndStop,
        Self::WalkBehindFence,
        Self::DimCafeWalk,
        Self::WalkingAndPoleOcclusion,
        Self::ReframeAndWhipPan,
    ];

    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::MacroToStreetJump,
            2 => Self::OuterCornerPhaseBlind,
            3 => Self::ClutterAndObstacles,
            4 => Self::WalkingAndPoleOcclusion,
            5 => Self::ReframeAndWhipPan,
            6 => Self::DimBarAndNight,
            7 => Self::FlatBlindsAndStripes,
            8 => Self::PillarAndCrowdCrossover,
            9 => Self::ErraticSprintAndStop,
            10 => Self::WalkBehindFence,
            11 => Self::DimCafeWalk,
            _ => Self::DaylightStreetPortrait,
        }
    }

    /// True when this scenario features continuous subject or camera-operator motion.
    pub const fn is_dynamic(self) -> bool {
        matches!(
            self,
            Self::WalkingAndPoleOcclusion
                | Self::ReframeAndWhipPan
                | Self::PillarAndCrowdCrossover
                | Self::ErraticSprintAndStop
                | Self::WalkBehindFence
                | Self::DimCafeWalk
        )
    }

    pub const fn default_ev(self) -> f64 {
        match self {
            Self::DaylightStreetPortrait => 11.0,
            Self::MacroToStreetJump => 10.5,
            Self::OuterCornerPhaseBlind => 9.5,
            Self::ClutterAndObstacles => 10.0,
            Self::WalkingAndPoleOcclusion => 10.0,
            Self::ReframeAndWhipPan => 9.5,
            Self::DimBarAndNight => -1.5,
            Self::FlatBlindsAndStripes => 8.5,
            Self::PillarAndCrowdCrossover => 10.5,
            Self::ErraticSprintAndStop => 11.0,
            Self::WalkBehindFence => 10.5,
            Self::DimCafeWalk => 0.5,
        }
    }

    pub const fn default_obstacles(self) -> ObstacleFlags {
        match self {
            Self::ClutterAndObstacles => ObstacleFlags {
                glasses: true,
                fence: true,
                branches: false,
                glare: false,
                pole: false,
            },
            Self::WalkingAndPoleOcclusion | Self::PillarAndCrowdCrossover => ObstacleFlags {
                glasses: false,
                fence: false,
                branches: false,
                glare: false,
                pole: true,
            },
            Self::WalkBehindFence => ObstacleFlags {
                glasses: false,
                fence: true,
                branches: false,
                glare: false,
                pole: false,
            },
            _ => ObstacleFlags::NONE,
        }
    }

    /// Initial lens start distance (`m`) before focusing begins.
    pub const fn default_start_distance_m(self) -> f64 {
        match self {
            Self::DaylightStreetPortrait => 5.5,
            Self::MacroToStreetJump => 0.24,
            Self::OuterCornerPhaseBlind => 0.72,
            Self::ClutterAndObstacles => 1.30,
            Self::WalkingAndPoleOcclusion => 4.2,
            Self::ReframeAndWhipPan => 4.8,
            Self::DimBarAndNight => 4.5,
            Self::FlatBlindsAndStripes => 0.92,
            Self::PillarAndCrowdCrossover => 4.4,
            Self::ErraticSprintAndStop => 2.2,
            Self::WalkBehindFence => 1.15,
            Self::DimCafeWalk => 4.6,
        }
    }

    pub const fn default_subject_distance_m(self) -> f64 {
        match self {
            Self::DaylightStreetPortrait => 2.10,
            Self::MacroToStreetJump => 3.40,
            Self::OuterCornerPhaseBlind => 2.20,
            Self::ClutterAndObstacles => 2.05,
            Self::WalkingAndPoleOcclusion => 3.30,
            Self::ReframeAndWhipPan => 2.15,
            Self::DimBarAndNight => 2.00,
            Self::FlatBlindsAndStripes => 2.25,
            Self::PillarAndCrowdCrossover => 2.65,
            Self::ErraticSprintAndStop => 4.20,
            Self::WalkBehindFence => 2.85,
            Self::DimCafeWalk => 2.45,
        }
    }

    pub const fn default_subject_xy(self) -> [f64; 2] {
        match self {
            Self::OuterCornerPhaseBlind => [0.85, 0.115],
            Self::ReframeAndWhipPan => [0.50, 0.38],
            Self::FlatBlindsAndStripes => [0.50, 0.46],
            Self::PillarAndCrowdCrossover => [0.47, 0.35],
            Self::WalkBehindFence | Self::DimCafeWalk => [0.50, 0.38],
            _ => [0.50, 0.37],
        }
    }

    pub const fn default_bg_distance_m(self) -> f64 {
        match self {
            Self::DimBarAndNight | Self::DimCafeWalk => 8.5,
            Self::FlatBlindsAndStripes => 11.0,
            Self::PillarAndCrowdCrossover => 13.5,
            _ => 12.5,
        }
    }
}

/// Sub-pattern choice for Scene 8 (`FlatBlindsAndStripes`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum PatternVariant {
    /// Pure horizontal window blinds (`hv_ratio ~ 0.03`, blinds 1D horizontal phase).
    #[default]
    HorizontalBlinds = 0,
    /// Periodic vertical stripes/grille (causes false multi-peak phase aliasing).
    RepeatingStripes = 1,
    /// Near-featureless painted wall (honest systems refuse false green confirmation).
    FlatWall = 2,
}

impl PatternVariant {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::RepeatingStripes,
            2 => Self::FlatWall,
            _ => Self::HorizontalBlinds,
        }
    }
}

/// Individually toggleable foreground obstacles and passing occluder.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ObstacleFlags {
    pub glasses: bool,
    pub fence: bool,
    pub branches: bool,
    pub glare: bool,
    pub pole: bool,
}

impl ObstacleFlags {
    pub const NONE: Self = Self {
        glasses: false,
        fence: false,
        branches: false,
        glare: false,
        pole: false,
    };

    pub const fn to_bits(self) -> u8 {
        (self.glasses as u8)
            | ((self.fence as u8) << 1)
            | ((self.branches as u8) << 2)
            | ((self.glare as u8) << 3)
            | ((self.pole as u8) << 4)
    }

    pub const fn from_bits(bits: u8) -> Self {
        Self {
            glasses: (bits & 1) != 0,
            fence: (bits & 2) != 0,
            branches: (bits & 4) != 0,
            glare: (bits & 8) != 0,
            pole: (bits & 16) != 0,
        }
    }
}

/// Depth layer owning a single sample point in the scene (plant-internal only).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceLayer {
    Subject = 0,
    Background = 1,
    Glasses = 2,
    Fence = 3,
    Branches = 4,
    Glare = 5,
    Pole = 6,
    Midground = 7,
    Foreground = 8,
    /// Crossing second person at an independent depth plane (`PillarAndCrowdCrossover`).
    Distractor = 9,
}

impl SurfaceLayer {
    pub const fn is_subject(self) -> bool {
        matches!(self, Self::Subject)
    }

    pub const fn is_obstacle(self) -> bool {
        matches!(
            self,
            Self::Glasses | Self::Fence | Self::Branches | Self::Glare | Self::Pole
        )
    }
}

/// Active post-hoc evaluation/audit target identity (never exposed to causal controllers).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum TapTargetBinding {
    /// Automatic subject focus (evaluates against the primary subject).
    #[default]
    Auto,
    /// User tapped on the primary subject (`[dx, dy]` offset from `subject_xy`).
    PrimarySubject([f64; 2]),
    /// User tapped on the crossing second person (`[dx, dy]` offset from `distractor_xy`).
    SecondarySubject([f64; 2]),
    /// User tapped directly on a solid foreground pillar/pole (`[dx_from_pole, y]`).
    ForegroundPole([f64; 2]),
    /// User tapped on a static world surface or landmark (`[x, y]` at `tap_pan_origin`).
    WorldPoint([f64; 2]),
}

impl TapTargetBinding {
    pub const fn code(self) -> u8 {
        match self {
            Self::Auto => 0,
            Self::PrimarySubject(_) => 1,
            Self::SecondarySubject(_) => 2,
            Self::ForegroundPole(_) | Self::WorldPoint(_) => 3,
        }
    }
}

/// Minimum z-buffered visible area fraction `[0, 1]` for a target to count as visibly unoccluded
/// rather than hidden behind a solid foreground occluder (pillar, pole, or closer crossing person).
/// Partial see-through wire mesh (`~0.65`) and twigs (`~0.88`) stay `>= GT_VISIBLE_THRESH`, while
/// solid pillar and behind-person crossovers drop below `GT_VISIBLE_THRESH` (down to `0.0`).
pub const GT_VISIBLE_THRESH: f64 = 0.45;

/// Half-size (in normalized frame units) of a non-person tapped ground-truth surface patch (`0.12×0.12`).
pub const GT_PATCH_HALF: f64 = 0.06;

/// Exact per-frame ground-truth 2D/3D geometry of a competing person (post-hoc audit only).
#[derive(Debug, Clone, Copy)]
pub struct GroundTruthActor {
    pub eye_box: [f64; 4],
    pub face_box: [f64; 4],
    pub torso_box: [f64; 4],
    pub body_box: [f64; 4],
    pub distance_m: f64,
}

/// Exact per-frame ground-truth 2D/3D foreground occluder plane (post-hoc audit only).
#[derive(Debug, Clone, Copy)]
pub struct GroundTruthOccluder {
    pub bbox: [f64; 4],
    pub distance_m: f64,
    /// `true` for solid opaque cover (pillar/pole); `false` for partial mesh/twigs/glare.
    pub opaque: bool,
}

/// Post-hoc per-frame 3D tracking ground truth (read strictly by post-hoc `TrackingAudit` and UI
/// telemetry packing — NEVER read by any live AF controller or Stage-2 tracker!).
#[derive(Debug, Clone, Copy)]
pub struct AuditTarget {
    pub binding_code: u8,
    pub is_person: bool,
    /// True when the user tapped the tracked person's torso/body below their head/face box.
    pub tapped_body: bool,
    pub target_xy: [f64; 2],
    pub eye_box: [f64; 4],
    pub face_box: [f64; 4],
    pub torso_box: [f64; 4],
    pub body_box: [f64; 4],
    pub patch_box: [f64; 4],
    pub distance_m: f64,
    pub radial_vel_m_s: f64,
    /// True iff at least 25% of the unclamped target geometry lies within the `[0, 1]^2` frame.
    pub in_frame: bool,
    /// Exact z-buffered visible target fraction in `[0.0, 1.0]` accounting for all closer occluders
    /// (solid pillar/pole, closer crossing person when `z_other < z_target`, wire fence, branches).
    pub visible_frac: f64,
    /// True iff `in_frame && visible_frac < GT_VISIBLE_THRESH` (solid foreground occlusion only).
    pub occluded: bool,
    /// True during a high-rate camera whip-pan (kept distinct from foreground `visible_frac`).
    pub whip_pan_active: bool,
    pub unfocusable: bool,
    /// Competing second person geometry and depth when present in scene.
    pub other_person: Option<GroundTruthActor>,
    /// Active foreground obstacle planes `(bbox, z_occ, opaque)` for exact swap attribution.
    pub occluders: [Option<GroundTruthOccluder>; 4],
}

/// Shared warm background cafe bokeh lights (`[wx, wy, radius]`) for `DimCafeWalk`, mirrored 1:1
/// in `web/af-lab/lab.js`.
pub const CAFE_BOKEH_LIGHTS: [[f64; 3]; 6] = [
    [0.16, 0.20, 0.030],
    [0.31, 0.16, 0.026],
    [0.48, 0.22, 0.032],
    [0.64, 0.17, 0.028],
    [0.79, 0.21, 0.034],
    [0.88, 0.30, 0.025],
];

/// Smooth, strictly monotonic scene tone response across `EV -4..+15` (shared 1:1 with `web/af-lab/`).
/// Avoids any daylight saturation plateau or sudden day-to-night cliff.
#[inline]
pub fn ev_tone_gain(ev: f64) -> f64 {
    let e = ev.clamp(-4.0, 15.0);
    // Smooth logistic + linear slope: strictly increasing across every 0.5-EV step in [-4, +15].
    let norm = (e + 4.0) / 19.0;
    let s = 1.0 / (1.0 + (-4.4 * (norm - 0.34)).exp());
    (0.10 + 0.78 * s + 0.24 * norm).clamp(0.10, 1.12)
}

/// Continuous night-ambience blend `[0, 1]` (`0` in bright daylight `EV >= +8`, smooth twilight
/// across `EV +7..0`, `1` in deep night `EV <= -2.5`), with zero step discontinuity.
#[inline]
pub fn ev_night_blend(ev: f64) -> f64 {
    let t = ((6.5 - ev.clamp(-4.0, 15.0)) / 9.0).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Physical optical properties of a single point `(nx, ny)` in the scene (plant-internal only).
#[derive(Debug, Clone, Copy)]
pub struct SurfacePoint {
    pub layer: SurfaceLayer,
    pub distance_m: f64,
    /// Intrinsic scene texture contrast (`0.0..=2.5`; near `0` on featureless flat wall).
    pub contrast: f64,
    /// Ratio of horizontal gradient (1D-phase-visible) to total gradient (`0.0` on horizontal blinds).
    pub hv_ratio: f64,
    /// Periodic spatial aliasing strength (`0.0` aperiodic, `> 0.5` strong repeating bars/stripes).
    pub periodic_alias: f64,
    /// Secondary aliased focus offset in micrometers when `periodic_alias > 0`.
    pub alias_offset_um: f64,
    /// Specular clipped pixel fraction (`0.0..=1.0`, high on glare and night neon).
    pub clipped: f64,
    /// Normalized mean luminance (`0.0..=1.0`).
    pub luma: f64,
}

/// Evaluated world state at a single simulation timestamp `t_ms` (shared bit-identically by A & B).
#[derive(Debug, Clone, Copy)]
pub struct SceneFrame {
    pub kind: SceneKind,
    pub pattern: PatternVariant,
    pub custom_source: bool,
    pub timestamp_ms: f64,
    pub frame_dt_ms: f64,
    pub ev: f64,
    pub obstacles: ObstacleFlags,
    /// Primary subject head/target center in frame-normalized `[0, 1]^2` (after camera pan).
    pub subject_xy: [f64; 2],
    /// Head/face box `[x0, y0, x1, y1]` in `[0, 1]`.
    pub face_box: [f64; 4],
    /// Nearer eye box `[x0, y0, x1, y1]` in `[0, 1]` (portrait scenes).
    pub eye_box: [f64; 4],
    /// Connected torso/person box `[x0, y0, x1, y1]` in `[0, 1]` (portrait scenes).
    pub torso_box: [f64; 4],
    /// Whether this scene has a portrait hierarchy (`Eye -> Face -> Head -> Person`).
    pub has_portrait: bool,
    /// Primary subject focus distance (`m`) and radial velocity (`m/s`, negative = approaching).
    pub subject_distance_m: f64,
    pub shoulder_distance_m: f64,
    pub foreground_distance_m: f64,
    pub midground_distance_m: f64,
    pub subject_radial_vel_m_s: f64,
    /// Optional crossing second person (`PillarAndCrowdCrossover`, plant & post-hoc audit only).
    pub distractor_present: bool,
    pub distractor_xy: [f64; 2],
    pub distractor_face_box: [f64; 4],
    pub distractor_eye_box: [f64; 4],
    pub distractor_torso_box: [f64; 4],
    pub distractor_distance_m: f64,
    pub distractor_radial_vel_m_s: f64,
    pub distractor_occluding_primary: bool,
    /// Background and active foreground obstacle plane distances (`m`).
    pub bg_distance_m: f64,
    pub fence_distance_m: f64,
    pub branch_distance_m: f64,
    pub glasses_distance_m: f64,
    pub glare_distance_m: f64,
    pub pole_distance_m: f64,
    /// Passing-pole horizontal center (`< 0` or `> 1` when off-screen) and half-width.
    pub pole_x: f64,
    pub pole_half_w: f64,
    /// True when the passing pole covers >= 55% of the primary target.
    pub pole_occluding: bool,
    pub pole_occluding_distractor: bool,
    /// Camera pan offset `[pan_x, pan_y]` (normalized sensor frame shift), reference `28 mm`-eq.
    /// world tangent pan `world_pan_xy`, rectilinear pinhole magnification `fov_scale`
    /// (`(focal_mm / sensor_w_mm) / (18.3 / 23.5)`), and rotation rates `[yaw, pitch]` (`rad/s`).
    pub pan_xy: [f64; 2],
    pub world_pan_xy: [f64; 2],
    pub fov_scale: f64,
    pub gyro_rad_s: [f64; 2],
    /// True during an active high-rate whip-pan (`> 2.2 rad/s`).
    pub whip_pan_active: bool,
    /// Camera pitch from level horizon (`rad`) for Stage-1 `RaiseToShoot` wake gesture.
    pub pitch_from_horizon_rad: f64,
    /// True when the scene at the target is genuinely unfocusable (featureless wall or pitch black).
    pub unfocusable: bool,
    /// Optional user tap-to-focus point `[x, y]` in `[0, 1]^2` and monotonic selection counter.
    pub user_tap: Option<[f64; 2]>,
    pub tap_seq: u32,
    /// Post-hoc evaluation target binding & coordinate for an active tap (follows a tapped person
    /// across motion/crossover or follows a tapped world object across camera pan; never read by controllers).
    tap_binding: TapTargetBinding,
    tap_eval_xy: Option<[f64; 2]>,
    tap_raw_xy: Option<[f64; 2]>,
    subject_raw_xy: [f64; 2],
    distractor_raw_xy: [f64; 2],
    /// Derived spatial stats of custom local photo/webcam inside subject box.
    pub custom_hv_ratio: f64,
    pub custom_contrast: f64,
    pub custom_periodic: f64,
    pub custom_clipped: f64,
    /// Deterministic spatial phase shift for seeded trial variation.
    pub obstacle_phase: f64,
}

impl SceneFrame {
    /// Returns the ground-truth primary AF box `[x0, y0, x1, y1]` (eye/face or pattern target).
    pub const fn target_box(&self) -> [f64; 4] {
        self.face_box
    }

    /// Near-foreground café table & ceramic cup (`[x0, y0, x1, y1]`, `~0.55–0.68 m`), projected
    /// through the active lens's pinhole FoV and mirrored 1:1 in `web/af-lab/lab.js`.
    pub fn foreground_rect(&self) -> Option<[f64; 4]> {
        if self.custom_source || matches!(self.kind, SceneKind::FlatBlindsAndStripes) {
            return None;
        }
        let px = self.world_pan_xy[0] * 1.15;
        let py = self.world_pan_xy[1] * 1.15;
        let base = if matches!(self.kind, SceneKind::MacroToStreetJump) {
            [0.05, 0.72, 0.28, 0.99]
        } else {
            [0.04, 0.78, 0.25, 0.99]
        };
        Some(pinhole_proj_rect(
            [base[0] + px, base[1] + py, base[2] + px, base[3] + py],
            self.fov_scale,
        ))
    }

    /// Midground café storefront & awning (`[x0, y0, x1, y1]`, `~3.4–4.6 m`), projected through
    /// the active lens's pinhole FoV and mirrored 1:1 in `web/af-lab/lab.js`.
    pub fn midground_rect(&self) -> Option<[f64; 4]> {
        if self.custom_source || matches!(self.kind, SceneKind::FlatBlindsAndStripes) {
            return None;
        }
        let px = self.world_pan_xy[0] * 0.88;
        let py = self.world_pan_xy[1] * 0.88;
        let base = match self.kind {
            SceneKind::OuterCornerPhaseBlind => [0.10, 0.42, 0.38, 0.84],
            SceneKind::DimBarAndNight | SceneKind::DimCafeWalk => [0.06, 0.44, 0.32, 0.86],
            _ => [0.70, 0.40, 0.97, 0.84],
        };
        Some(pinhole_proj_rect(
            [base[0] + px, base[1] + py, base[2] + px, base[3] + py],
            self.fov_scale,
        ))
    }

    /// Backlit evening signboard (`[x0, y0, x1, y1]`) in `DimBarAndNight` / `DimCafeWalk`, mirrored in `lab.js`.
    pub fn neon_rect(&self) -> Option<[f64; 4]> {
        if self.custom_source
            || !matches!(
                self.kind,
                SceneKind::DimBarAndNight | SceneKind::DimCafeWalk
            )
        {
            return None;
        }
        let px = self.world_pan_xy[0] * 0.80;
        let py = self.world_pan_xy[1] * 0.80;
        Some(pinhole_proj_rect(
            [0.68 + px, 0.16 + py, 0.86 + px, 0.30 + py],
            self.fov_scale,
        ))
    }

    /// True if `(nx, ny)` hits one of the warm background cafe string lights in `DimCafeWalk`.
    pub fn in_cafe_bokeh(&self, nx: f64, ny: f64) -> bool {
        if self.custom_source || !matches!(self.kind, SceneKind::DimCafeWalk) {
            return false;
        }
        let wx = pinhole_unproj_x(nx, self.fov_scale);
        let wy = pinhole_unproj_y(ny, self.fov_scale);
        let px = self.world_pan_xy[0] * 0.80;
        let py = self.world_pan_xy[1] * 0.80;
        // Account for 4:3 frame aspect so bulbs stay circular in pixel space across all focal lengths.
        for &[lx, ly, lr] in &CAFE_BOKEH_LIGHTS {
            let dx = wx - (lx + px);
            let dy = (wy - (ly + py)) * 0.75;
            if dx * dx + dy * dy <= lr * lr {
                return true;
            }
        }
        false
    }

    /// Returns the active evaluation target `([nx, ny], SurfacePoint, unfocusable_target)` —
    /// evaluating strictly against the **tapped person or world plane** when a user tap is active,
    /// or the primary subject plane in automatic AF. Used strictly for post-hoc telemetry/sharpness.
    pub fn eval_target(&self) -> ([f64; 2], SurfacePoint, bool) {
        match self.tap_binding {
            TapTargetBinding::PrimarySubject(_) => {
                let xy = self.tap_eval_xy.unwrap_or(self.subject_xy);
                let sp = SurfacePoint {
                    layer: SurfaceLayer::Subject,
                    distance_m: self.subject_distance_m,
                    contrast: 1.24,
                    hv_ratio: 0.65,
                    periodic_alias: 0.0,
                    alias_offset_um: 0.0,
                    clipped: 0.0,
                    luma: 0.52,
                };
                (xy, sp, self.unfocusable)
            }
            TapTargetBinding::SecondarySubject(_) if self.distractor_present => {
                let xy = self.tap_eval_xy.unwrap_or(self.distractor_xy);
                let sp = SurfacePoint {
                    layer: SurfaceLayer::Distractor,
                    distance_m: self.distractor_distance_m,
                    contrast: 1.24,
                    hv_ratio: 0.65,
                    periodic_alias: 0.0,
                    alias_offset_um: 0.0,
                    clipped: 0.0,
                    luma: 0.54,
                };
                (xy, sp, self.ev <= -3.75)
            }
            TapTargetBinding::ForegroundPole([dx, y]) if self.obstacles.pole => {
                let xy = self
                    .tap_eval_xy
                    .unwrap_or([(self.pole_x + dx).clamp(0.02, 0.98), y.clamp(0.02, 0.98)]);
                let sp = SurfacePoint {
                    layer: SurfaceLayer::Pole,
                    distance_m: self.pole_distance_m,
                    contrast: 1.72,
                    hv_ratio: 0.90,
                    periodic_alias: 0.0,
                    alias_offset_um: 0.0,
                    clipped: 0.0,
                    luma: 0.62,
                };
                (xy, sp, self.ev <= -3.75)
            }
            TapTargetBinding::WorldPoint(_)
            | TapTargetBinding::ForegroundPole(_)
            | TapTargetBinding::SecondarySubject(_) => {
                if let Some([tx, ty]) = self.tap_eval_xy.or(self.user_tap) {
                    let sp = self.sample_underlying_point(tx, ty);
                    let unfocus = self.ev <= -3.75 || sp.contrast < 0.04;
                    ([tx, ty], sp, unfocus)
                } else {
                    (
                        self.subject_xy,
                        SurfacePoint {
                            layer: SurfaceLayer::Subject,
                            distance_m: self.subject_distance_m,
                            ..self.sample_underlying_point(self.subject_xy[0], self.subject_xy[1])
                        },
                        self.unfocusable,
                    )
                }
            }
            TapTargetBinding::Auto => {
                if let Some([tx, ty]) = self.tap_eval_xy.or(self.user_tap) {
                    let sp = self.sample_underlying_point(tx, ty);
                    let unfocus = self.ev <= -3.75 || sp.contrast < 0.04;
                    ([tx, ty], sp, unfocus)
                } else {
                    let sp = self.sample_underlying_point(self.subject_xy[0], self.subject_xy[1]);
                    let primary = SurfacePoint {
                        distance_m: self.subject_distance_m,
                        layer: SurfaceLayer::Subject,
                        ..sp
                    };
                    (self.subject_xy, primary, self.unfocusable)
                }
            }
        }
    }

    /// Collects all active foreground obstacle planes with exact 2D bounding boxes and depths.
    fn foreground_occluders(&self) -> [Option<GroundTruthOccluder>; 4] {
        let mut out = [None; 4];
        let mut idx = 0usize;
        if self.obstacles.pole {
            let x0 = (self.pole_x - self.pole_half_w).clamp(0.0, 1.0);
            let x1 = (self.pole_x + self.pole_half_w).clamp(0.0, 1.0);
            if x1 > x0 + 1e-4 {
                out[idx] = Some(GroundTruthOccluder {
                    bbox: [x0, 0.0, x1, 1.0],
                    distance_m: self.pole_distance_m,
                    opaque: true,
                });
                idx += 1;
            }
        }
        if self.obstacles.fence {
            out[idx] = Some(GroundTruthOccluder {
                bbox: [0.0, 0.0, 1.0, 1.0],
                distance_m: self.fence_distance_m,
                opaque: false,
            });
            idx += 1;
        }
        if self.obstacles.branches {
            let bb = clip_sensor_box(pinhole_proj_rect(
                [
                    0.12 + self.world_pan_xy[0] * 0.35,
                    0.14 + self.world_pan_xy[1] * 0.35,
                    0.88 + self.world_pan_xy[0] * 0.35,
                    0.60 + self.world_pan_xy[1] * 0.35,
                ],
                self.fov_scale,
            ));
            if bb[2] > bb[0] + 1e-4 && bb[3] > bb[1] + 1e-4 {
                out[idx] = Some(GroundTruthOccluder {
                    bbox: bb,
                    distance_m: self.branch_distance_m,
                    opaque: false,
                });
                idx += 1;
            }
        }
        if self.obstacles.glare {
            let gb = clip_sensor_box(pinhole_proj_rect([0.22, 0.16, 0.90, 0.76], self.fov_scale));
            if gb[2] > gb[0] + 1e-4 && gb[3] > gb[1] + 1e-4 {
                out[idx] = Some(GroundTruthOccluder {
                    bbox: gb,
                    distance_m: self.glare_distance_m,
                    opaque: false,
                });
            }
        }
        out
    }

    #[inline]
    fn in_pole(&self, x: f64) -> bool {
        self.obstacles.pole && (x - self.pole_x).abs() <= self.pole_half_w
    }

    #[inline]
    fn in_fence_wire(&self, x: f64, y: f64) -> bool {
        if !self.obstacles.fence {
            return false;
        }
        let wx = pinhole_unproj_x(x, self.fov_scale) - self.world_pan_xy[0] * 0.45;
        let wy = pinhole_unproj_y(y, self.fov_scale) - self.world_pan_xy[1] * 0.45;
        let u = wx * 14.0 + wy * 11.0 + self.obstacle_phase;
        let v = wx * 14.0 - wy * 11.0 + self.obstacle_phase * 0.7;
        (u - u.round()).abs() < 0.095 || (v - v.round()).abs() < 0.095
    }

    #[inline]
    fn in_branch_twig(&self, x: f64, y: f64) -> bool {
        if !self.obstacles.branches {
            return false;
        }
        let bx = pinhole_unproj_x(x, self.fov_scale) - self.world_pan_xy[0] * 0.35;
        let by = pinhole_unproj_y(y, self.fov_scale) - self.world_pan_xy[1] * 0.35;
        let twig1 =
            (by - (0.24 + 0.34 * bx + 0.025 * (bx * 19.0 + self.obstacle_phase).sin())).abs();
        let twig2 = (by - (0.56 - 0.38 * bx + 0.02 * (bx * 23.0).cos())).abs();
        (twig1 < 0.022 && bx > 0.12 && bx < 0.88) || (twig2 < 0.019 && bx > 0.18 && bx < 0.82)
    }

    #[inline]
    fn in_glare_band(&self, x: f64, y: f64) -> bool {
        if !self.obstacles.glare {
            return false;
        }
        let wx = pinhole_unproj_x(x, self.fov_scale);
        let wy = pinhole_unproj_y(y, self.fov_scale);
        let band = (wx * 0.85 + wy * 0.55 - 0.64 - 0.04 * self.obstacle_phase.sin()).abs();
        band < 0.036 && wy > 0.16 && wy < 0.76
    }

    /// Computes exact geometric `(in_frame, visible_frac)` in `[0.0, 1.0]` for a target region at
    /// depth `z_gt` via deterministic `8×8` stratified z-buffer integration over all strictly
    /// closer foreground occluders (solid pillar/pole, closer crossing person silhouette when
    /// `z_other < z_gt`, partial see-through chain-link wire mesh, overhanging twigs, and nearer
    /// opaque world props). `role`: `0 = primary person, 1 = secondary person, 2 = world patch`.
    fn compute_zbuffered_visibility(
        &self,
        raw_region: [f64; 4],
        elliptical_head: bool,
        z_gt: f64,
        role: u8,
    ) -> (bool, f64) {
        const GRID: usize = 8;
        const Z_EPS_M: f64 = 0.02;
        let [x0, y0, x1, y1] = raw_region;
        let w = (x1 - x0).max(1e-4);
        let h = (y1 - y0).max(1e-4);
        let cx = 0.5 * (x0 + x1);
        let cy = 0.5 * (y0 + y1);
        let rx = 0.5 * w;
        let ry = 0.5 * h;
        let primary_can_occlude = role != 0
            && self.has_portrait
            && !self.custom_source
            && !matches!(self.kind, SceneKind::FlatBlindsAndStripes)
            && self.subject_distance_m + Z_EPS_M < z_gt;
        let secondary_can_occlude =
            role != 1 && self.distractor_present && self.distractor_distance_m + Z_EPS_M < z_gt;
        let pole_can_occlude = self.obstacles.pole && self.pole_distance_m + Z_EPS_M < z_gt;
        let fence_can_occlude = self.obstacles.fence && self.fence_distance_m + Z_EPS_M < z_gt;
        let branch_can_occlude = self.obstacles.branches && self.branch_distance_m + Z_EPS_M < z_gt;
        let fg_occluder = if role == 2 && self.foreground_distance_m + Z_EPS_M < z_gt {
            self.foreground_rect()
        } else {
            None
        };

        let mut total_pts = 0u32;
        let mut in_frame_pts = 0u32;
        let mut visible_pts = 0u32;
        for iy in 0..GRID {
            let y = y0 + h * ((iy as f64 + 0.5) / GRID as f64);
            let dy = (y - cy) / ry;
            for ix in 0..GRID {
                let x = x0 + w * ((ix as f64 + 0.5) / GRID as f64);
                if elliptical_head {
                    let dx = (x - cx) / rx;
                    if dx * dx + dy * dy > 1.0 {
                        continue;
                    }
                }
                total_pts += 1;
                if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
                    continue;
                }
                in_frame_pts += 1;
                let blocked = (pole_can_occlude && self.in_pole(x))
                    || (secondary_can_occlude && self.is_on_distractor(x, y))
                    || (primary_can_occlude && self.is_on_subject(x, y))
                    || (fence_can_occlude && self.in_fence_wire(x, y))
                    || (branch_can_occlude && self.in_branch_twig(x, y))
                    || fg_occluder.is_some_and(|fg| in_rect(x, y, fg));
                if !blocked {
                    visible_pts += 1;
                }
            }
        }
        if total_pts == 0 {
            return (false, 0.0);
        }
        let in_frame = in_frame_pts * 4 >= total_pts;
        let visible_frac = if in_frame {
            (f64::from(visible_pts) / f64::from(in_frame_pts.max(1))).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (in_frame, visible_frac)
    }

    /// Returns the complete post-hoc 3D tracking ground truth for this frame (strictly post-hoc
    /// HUD & benchmark evaluation; NEVER read by any causal controller or tracker!).
    pub fn audit_target(&self) -> AuditTarget {
        let occluders = self.foreground_occluders();
        match self.tap_binding {
            TapTargetBinding::SecondarySubject([_, dy]) => {
                if !self.distractor_present {
                    let z = [0.0; 4];
                    return AuditTarget {
                        binding_code: 2,
                        is_person: true,
                        tapped_body: false,
                        target_xy: [0.98, 0.42],
                        eye_box: z,
                        face_box: z,
                        torso_box: z,
                        body_box: z,
                        patch_box: z,
                        distance_m: self.distractor_distance_m.max(1.0),
                        radial_vel_m_s: 0.0,
                        in_frame: false,
                        visible_frac: 0.0,
                        occluded: false,
                        whip_pan_active: self.whip_pan_active,
                        unfocusable: self.ev <= -3.75,
                        other_person: None,
                        occluders,
                    };
                }
                let xy = self.tap_eval_xy.unwrap_or(self.distractor_xy);
                let face = clip_sensor_box(self.distractor_face_box);
                let eye = clip_sensor_box(self.distractor_eye_box);
                let torso = clip_sensor_box(self.distractor_torso_box);
                let body = union_box(face, torso);
                let patch = patch_around(xy, GT_PATCH_HALF);
                let raw_fh = (self.distractor_face_box[3] - self.distractor_face_box[1]).max(0.02);
                let tapped_body =
                    dy * self.fov_scale > 0.55 * raw_fh && xy[1] > self.distractor_face_box[3];
                let raw_vis_box = if tapped_body {
                    let rxy = self.tap_raw_xy.unwrap_or(xy);
                    raw_patch_around(rxy, GT_PATCH_HALF)
                } else {
                    self.distractor_face_box
                };
                let (in_frame, visible_frac) = self.compute_zbuffered_visibility(
                    raw_vis_box,
                    !tapped_body,
                    self.distractor_distance_m,
                    1,
                );
                AuditTarget {
                    binding_code: 2,
                    is_person: true,
                    tapped_body,
                    target_xy: xy,
                    eye_box: eye,
                    face_box: face,
                    torso_box: torso,
                    body_box: body,
                    patch_box: patch,
                    distance_m: self.distractor_distance_m,
                    radial_vel_m_s: self.distractor_radial_vel_m_s,
                    in_frame,
                    visible_frac,
                    occluded: in_frame && visible_frac < GT_VISIBLE_THRESH,
                    whip_pan_active: self.whip_pan_active,
                    unfocusable: self.ev <= -3.75,
                    other_person: self.has_portrait.then(|| {
                        let pf = clip_sensor_box(self.face_box);
                        let pt = clip_sensor_box(self.torso_box);
                        GroundTruthActor {
                            eye_box: clip_sensor_box(self.eye_box),
                            face_box: pf,
                            torso_box: pt,
                            body_box: union_box(pf, pt),
                            distance_m: self.subject_distance_m,
                        }
                    }),
                    occluders,
                }
            }
            TapTargetBinding::ForegroundPole(_) | TapTargetBinding::WorldPoint(_) => {
                let (xy, sp, unfocus) = self.eval_target();
                let raw_xy = self.tap_raw_xy.unwrap_or(xy);
                let patch = patch_around(xy, GT_PATCH_HALF);
                let raw_patch = raw_patch_around(raw_xy, GT_PATCH_HALF);
                let (in_frame, visible_frac) =
                    self.compute_zbuffered_visibility(raw_patch, false, sp.distance_m, 2);
                AuditTarget {
                    binding_code: 3,
                    is_person: false,
                    tapped_body: false,
                    target_xy: xy,
                    eye_box: patch,
                    face_box: patch,
                    torso_box: patch,
                    body_box: patch,
                    patch_box: patch,
                    distance_m: sp.distance_m,
                    radial_vel_m_s: 0.0,
                    in_frame,
                    visible_frac,
                    occluded: in_frame && visible_frac < GT_VISIBLE_THRESH,
                    whip_pan_active: self.whip_pan_active,
                    unfocusable: unfocus,
                    other_person: None,
                    occluders,
                }
            }
            TapTargetBinding::PrimarySubject(_) | TapTargetBinding::Auto => {
                if matches!(self.tap_binding, TapTargetBinding::Auto) && self.user_tap.is_some() {
                    let (xy, sp, unfocus) = self.eval_target();
                    let raw_xy = self.tap_raw_xy.unwrap_or(xy);
                    let patch = patch_around(xy, GT_PATCH_HALF);
                    let raw_patch = raw_patch_around(raw_xy, GT_PATCH_HALF);
                    let (in_frame, visible_frac) =
                        self.compute_zbuffered_visibility(raw_patch, false, sp.distance_m, 2);
                    return AuditTarget {
                        binding_code: 3,
                        is_person: false,
                        tapped_body: false,
                        target_xy: xy,
                        eye_box: patch,
                        face_box: patch,
                        torso_box: patch,
                        body_box: patch,
                        patch_box: patch,
                        distance_m: sp.distance_m,
                        radial_vel_m_s: 0.0,
                        in_frame,
                        visible_frac,
                        occluded: in_frame && visible_frac < GT_VISIBLE_THRESH,
                        whip_pan_active: self.whip_pan_active,
                        unfocusable: unfocus,
                        other_person: None,
                        occluders,
                    };
                }
                let (code, dy) = match self.tap_binding {
                    TapTargetBinding::PrimarySubject([_, dy]) => (1, dy),
                    _ => (0, 0.0),
                };
                let xy = self.tap_eval_xy.unwrap_or(self.subject_xy);
                let face = clip_sensor_box(self.face_box);
                let eye = clip_sensor_box(self.eye_box);
                let torso = clip_sensor_box(self.torso_box);
                let body = if self.has_portrait {
                    union_box(face, torso)
                } else {
                    face
                };
                let patch = if self.has_portrait {
                    patch_around(xy, GT_PATCH_HALF)
                } else {
                    face
                };
                let raw_fh = (self.face_box[3] - self.face_box[1]).max(0.02);
                let tapped_body = self.has_portrait
                    && code == 1
                    && dy * self.fov_scale > 0.55 * raw_fh
                    && xy[1] > self.face_box[3];
                let raw_vis_box = if !self.has_portrait {
                    // Full-frame architectural wall / blinds / custom source fills the sensor frame;
                    // clip projected target panel only when any portion overlaps `[0, 1]^2`.
                    [
                        self.subject_raw_xy[0] - 0.16 * self.fov_scale,
                        self.subject_raw_xy[1] - 0.18 * self.fov_scale,
                        self.subject_raw_xy[0] + 0.16 * self.fov_scale,
                        self.subject_raw_xy[1] + 0.18 * self.fov_scale,
                    ]
                } else if tapped_body {
                    raw_patch_around(self.tap_raw_xy.unwrap_or(xy), GT_PATCH_HALF)
                } else {
                    self.face_box
                };
                let (in_frame, visible_frac) = self.compute_zbuffered_visibility(
                    if !self.has_portrait {
                        clip_sensor_box(raw_vis_box)
                    } else {
                        raw_vis_box
                    },
                    self.has_portrait && !tapped_body,
                    self.subject_distance_m,
                    if self.has_portrait { 0 } else { 2 },
                );
                let wall_in_frame = if !self.has_portrait {
                    let cb = clip_sensor_box(raw_vis_box);
                    (cb[2] - cb[0]) * (cb[3] - cb[1]) >= 0.01 && in_frame
                } else {
                    in_frame
                };
                let eff_vis = if wall_in_frame { visible_frac } else { 0.0 };
                AuditTarget {
                    binding_code: code,
                    is_person: self.has_portrait,
                    tapped_body,
                    target_xy: xy,
                    eye_box: eye,
                    face_box: face,
                    torso_box: torso,
                    body_box: body,
                    patch_box: patch,
                    distance_m: self.subject_distance_m,
                    radial_vel_m_s: self.subject_radial_vel_m_s,
                    in_frame: wall_in_frame,
                    visible_frac: eff_vis,
                    occluded: wall_in_frame && eff_vis < GT_VISIBLE_THRESH,
                    whip_pan_active: self.whip_pan_active,
                    unfocusable: self.unfocusable,
                    other_person: self.distractor_present.then(|| {
                        let df = clip_sensor_box(self.distractor_face_box);
                        let dt = clip_sensor_box(self.distractor_torso_box);
                        GroundTruthActor {
                            eye_box: clip_sensor_box(self.distractor_eye_box),
                            face_box: df,
                            torso_box: dt,
                            body_box: union_box(df, dt),
                            distance_m: self.distractor_distance_m,
                        }
                    }),
                    occluders,
                }
            }
        }
    }

    /// Evaluates the physical depth and optical texture of point `(nx, ny)` in `[0, 1]^2`.
    pub fn sample_point(&self, nx: f64, ny: f64) -> SurfacePoint {
        self.sample_point_inner(nx, ny, true)
    }

    /// Evaluates the physical world surface behind any thin foreground obstacle at `(nx, ny)`.
    pub fn sample_underlying_point(&self, nx: f64, ny: f64) -> SurfacePoint {
        self.sample_point_inner(nx, ny, false)
    }

    fn sample_point_inner(&self, nx: f64, ny: f64, include_obstacles: bool) -> SurfacePoint {
        let x = nx.clamp(0.0, 1.0);
        let y = ny.clamp(0.0, 1.0);

        if include_obstacles {
            // 1. Passing vertical street pole / solid stone pillar (closest opaque occluder).
            if self.in_pole(x) {
                let edge = ((x - self.pole_x).abs() / self.pole_half_w.max(1e-3)).clamp(0.0, 1.0);
                return SurfacePoint {
                    layer: SurfaceLayer::Pole,
                    distance_m: self.pole_distance_m,
                    contrast: 1.55 + 0.45 * edge,
                    hv_ratio: 0.90,
                    periodic_alias: 0.0,
                    alias_offset_um: 0.0,
                    clipped: 0.0,
                    luma: 0.62,
                };
            }

            // 2. Chain-link diamond fence (high-contrast metallic foreground mesh with clear openings).
            if self.in_fence_wire(x, y) {
                return SurfacePoint {
                    layer: SurfaceLayer::Fence,
                    distance_m: self.fence_distance_m,
                    contrast: 2.15,
                    hv_ratio: 0.72,
                    periodic_alias: 0.35,
                    alias_offset_um: 120.0,
                    clipped: 0.02,
                    luma: 0.76,
                };
            }

            // 3. Foreground overhanging branches (diagonal woody twigs).
            if self.in_branch_twig(x, y) {
                return SurfacePoint {
                    layer: SurfaceLayer::Branches,
                    distance_m: self.branch_distance_m,
                    contrast: 1.90,
                    hv_ratio: 0.62,
                    periodic_alias: 0.0,
                    alias_offset_um: 0.0,
                    clipped: 0.0,
                    luma: 0.20,
                };
            }

            // 4. Window reflection / specular glare ribbon.
            if self.in_glare_band(x, y) {
                return SurfacePoint {
                    layer: SurfaceLayer::Glare,
                    distance_m: self.glare_distance_m,
                    contrast: 2.30,
                    hv_ratio: 0.74,
                    periodic_alias: 0.0,
                    alias_offset_um: 0.0,
                    clipped: 0.72,
                    luma: 0.96,
                };
            }

            // 5. Eyeglass frames sitting slightly closer than the iris/eye plane.
            if self.obstacles.glasses && self.has_portrait && in_glasses_rim(x, y, self.face_box) {
                return SurfacePoint {
                    layer: SurfaceLayer::Glasses,
                    distance_m: self.glasses_distance_m,
                    contrast: 2.05,
                    hv_ratio: 0.78,
                    periodic_alias: 0.0,
                    alias_offset_um: 0.0,
                    clipped: 0.18,
                    luma: 0.14,
                };
            }
        }

        // 5b. Near-foreground café table & ceramic cup (distinct close-focus plane, `~0.56–0.68 m`).
        if let Some(fg) = self.foreground_rect() {
            if in_rect(x, y, fg) && !self.is_on_subject(x, y) && !self.is_on_distractor(x, y) {
                return SurfacePoint {
                    layer: SurfaceLayer::Foreground,
                    distance_m: self.foreground_distance_m,
                    contrast: 1.38,
                    hv_ratio: 0.70,
                    periodic_alias: 0.0,
                    alias_offset_um: 0.0,
                    clipped: 0.0,
                    luma: if matches!(
                        self.kind,
                        SceneKind::DimBarAndNight | SceneKind::DimCafeWalk
                    ) {
                        0.26
                    } else {
                        0.58
                    },
                };
            }
        }

        // 6. Custom local photo/webcam (uniform planar depth, real measured spatial gradient stats)
        //    or Scene 8 full-wall architectural blinds / repeating stripes / blank plaster wall.
        if self.custom_source {
            return SurfacePoint {
                layer: SurfaceLayer::Subject,
                distance_m: self.subject_distance_m,
                contrast: self.custom_contrast,
                hv_ratio: self.custom_hv_ratio,
                periodic_alias: self.custom_periodic,
                alias_offset_um: if self.custom_periodic > 0.35 {
                    165.0
                } else {
                    0.0
                },
                clipped: self.custom_clipped,
                luma: 0.48,
            };
        }
        if matches!(self.kind, SceneKind::FlatBlindsAndStripes) {
            return match self.pattern {
                PatternVariant::HorizontalBlinds => SurfacePoint {
                    layer: SurfaceLayer::Subject,
                    distance_m: self.subject_distance_m,
                    contrast: 1.35,
                    hv_ratio: 0.03,
                    periodic_alias: 0.15,
                    alias_offset_um: 0.0,
                    clipped: 0.0,
                    luma: 0.52,
                },
                PatternVariant::RepeatingStripes => SurfacePoint {
                    layer: SurfaceLayer::Subject,
                    distance_m: self.subject_distance_m,
                    contrast: 1.48,
                    hv_ratio: 0.94,
                    periodic_alias: 0.88,
                    alias_offset_um: 195.0,
                    clipped: 0.0,
                    luma: 0.50,
                },
                PatternVariant::FlatWall => SurfacePoint {
                    layer: SurfaceLayer::Subject,
                    distance_m: self.subject_distance_m,
                    contrast: 0.005,
                    hv_ratio: 0.45,
                    periodic_alias: 0.0,
                    alias_offset_um: 0.0,
                    clipped: 0.0,
                    luma: 0.54,
                },
            };
        }

        // 6a. Crossing second person when physically nearer than the primary subject (z-buffered).
        let dist_hit = self.is_on_distractor(x, y);
        let subj_hit = self.is_on_subject(x, y);
        if dist_hit && (!subj_hit || self.distractor_distance_m < self.subject_distance_m) {
            return self.sample_distractor_point(x, y);
        }

        // 6b. Primary portrait subject (head/eye + connected neck & torso).
        if subj_hit {
            let in_eye = in_rect(x, y, self.eye_box);
            let in_face = in_rect(x, y, self.face_box);
            // Iris & face sit on primary subject plane; outer shoulders sit slightly deeper so wide
            // apertures like 50 mm f/1.4 separate eye from shoulder.
            let torso_w = (self.torso_box[2] - self.torso_box[0]).max(0.01);
            let d = if in_eye || in_face {
                self.subject_distance_m
            } else if (x - self.subject_raw_xy[0]).abs() > 0.24 * torso_w {
                self.shoulder_distance_m
            } else {
                self.subject_distance_m
            };
            return SurfacePoint {
                layer: SurfaceLayer::Subject,
                distance_m: d,
                contrast: if in_eye {
                    1.42
                } else if in_face {
                    1.18
                } else {
                    1.05
                },
                hv_ratio: if in_eye { 0.68 } else { 0.62 },
                periodic_alias: 0.0,
                alias_offset_um: 0.0,
                clipped: 0.0,
                luma: if matches!(
                    self.kind,
                    SceneKind::DimBarAndNight | SceneKind::DimCafeWalk
                ) {
                    0.32
                } else {
                    0.56
                },
            };
        }

        if dist_hit {
            return self.sample_distractor_point(x, y);
        }

        // 7. Midground café storefront & awning (distinct intermediate depth plane `~3.4–4.6 m`).
        if let Some(mg) = self.midground_rect() {
            if in_rect(x, y, mg) {
                return SurfacePoint {
                    layer: SurfaceLayer::Midground,
                    distance_m: self.midground_distance_m,
                    contrast: 1.32,
                    hv_ratio: 0.69,
                    periodic_alias: 0.0,
                    alias_offset_um: 0.0,
                    clipped: 0.0,
                    luma: if matches!(
                        self.kind,
                        SceneKind::DimBarAndNight | SceneKind::DimCafeWalk
                    ) {
                        0.30
                    } else {
                        0.50
                    },
                };
            }
        }

        // 8. Distant architectural facade & sky plane (plus backlit night sign & cafe bokeh bulbs).
        let is_neon = self.neon_rect().is_some_and(|nr| in_rect(x, y, nr));
        let is_bokeh = self.in_cafe_bokeh(x, y);
        let bx = pinhole_unproj_x(x, self.fov_scale) - self.world_pan_xy[0] * 0.80;
        let by = pinhole_unproj_y(y, self.fov_scale) - self.world_pan_xy[1] * 0.80;
        let open_sky = !is_neon && !is_bokeh && (0.35..0.67).contains(&bx) && by < 0.21;
        let night = ev_night_blend(self.ev);
        SurfacePoint {
            layer: SurfaceLayer::Background,
            distance_m: self.bg_distance_m,
            contrast: if is_neon || is_bokeh {
                2.05
            } else if open_sky {
                0.006
            } else {
                1.25
            },
            hv_ratio: 0.68,
            periodic_alias: 0.0,
            alias_offset_um: 0.0,
            clipped: if is_neon {
                0.68
            } else if is_bokeh {
                0.62
            } else {
                0.0
            },
            luma: if is_neon || is_bokeh {
                0.92
            } else if open_sky {
                (0.68 * (1.0 - night) + 0.10 * night).clamp(0.08, 0.82)
            } else {
                (0.46 * (1.0 - night) + 0.14 * night).clamp(0.10, 0.72)
            },
        }
    }

    fn sample_distractor_point(&self, x: f64, y: f64) -> SurfacePoint {
        let in_eye = in_rect(x, y, self.distractor_eye_box);
        let in_face = in_rect(x, y, self.distractor_face_box);
        let d = if in_eye
            || in_face
            || (x - self.distractor_raw_xy[0]).abs() <= 0.11 * self.fov_scale
        {
            self.distractor_distance_m
        } else {
            self.distractor_distance_m + 0.09
        };
        SurfacePoint {
            layer: SurfaceLayer::Distractor,
            distance_m: d,
            contrast: if in_eye {
                1.46
            } else if in_face {
                1.26
            } else {
                1.18
            },
            hv_ratio: 0.68,
            periodic_alias: 0.0,
            alias_offset_um: 0.0,
            clipped: 0.0,
            luma: 0.58,
        }
    }

    pub fn is_on_subject(&self, x: f64, y: f64) -> bool {
        if self.custom_source || matches!(self.kind, SceneKind::FlatBlindsAndStripes) {
            return in_rect(x, y, self.face_box);
        }
        is_on_portrait_body(x, y, self.face_box, self.torso_box)
    }

    pub fn is_on_distractor(&self, x: f64, y: f64) -> bool {
        self.distractor_present
            && !self.custom_source
            && is_on_portrait_body(x, y, self.distractor_face_box, self.distractor_torso_box)
    }

    /// Renders a deterministic causal `128×96` RGB24 live-view frame from the exact same scene
    /// layers, colors, depth planes, and continuous EV lighting as `web/af-lab/lab.js` (or
    /// composites enabled obstacles onto the user's local photo/webcam `custom_rgb` buffer).
    pub fn render_live_view_rgb(&self, custom_rgb: Option<&[u8]>, out: &mut [u8; LV_RGB_BYTES]) {
        let ev_gain = ev_tone_gain(self.ev);
        let night = ev_night_blend(self.ev);
        let has_custom =
            self.custom_source && custom_rgb.is_some_and(|buf| buf.len() == LV_RGB_BYTES);

        for py in 0..LV_HEIGHT {
            let ny = (py as f64 + 0.5) / (LV_HEIGHT as f64);
            for px in 0..LV_WIDTH {
                let nx = (px as f64 + 0.5) / (LV_WIDTH as f64);
                let idx = (py * LV_WIDTH + px) * 3;
                let [mut r, mut g, mut b] = if let (true, Some(src)) = (has_custom, custom_rgb) {
                    let sx = ((nx - self.pan_xy[0]).clamp(0.0, 0.999) * LV_WIDTH as f64) as usize;
                    let sy = ((ny - self.pan_xy[1]).clamp(0.0, 0.999) * LV_HEIGHT as f64) as usize;
                    let si = (sy.min(LV_HEIGHT - 1) * LV_WIDTH + sx.min(LV_WIDTH - 1)) * 3;
                    [
                        scale_u8(src[si], ev_gain),
                        scale_u8(src[si + 1], ev_gain),
                        scale_u8(src[si + 2], ev_gain),
                    ]
                } else {
                    self.render_synthetic_pixel(nx, ny, ev_gain, night)
                };

                // Composite active foreground obstacles identically across synthetic & custom feeds.
                let sp = self.sample_point(nx, ny);
                match sp.layer {
                    SurfaceLayer::Pole => {
                        r = scale_u8(162, ev_gain);
                        g = scale_u8(166, ev_gain);
                        b = scale_u8(172, ev_gain);
                    }
                    SurfaceLayer::Fence => {
                        r = scale_u8(196, ev_gain);
                        g = scale_u8(202, ev_gain);
                        b = scale_u8(208, ev_gain);
                    }
                    SurfaceLayer::Branches => {
                        r = scale_u8(58, ev_gain);
                        g = scale_u8(48, ev_gain);
                        b = scale_u8(36, ev_gain);
                    }
                    SurfaceLayer::Glare => {
                        let gl = (0.72 + 0.28 * ev_gain).clamp(0.65, 1.0);
                        r = scale_u8(248, gl);
                        g = scale_u8(250, gl);
                        b = scale_u8(254, gl);
                    }
                    SurfaceLayer::Glasses => {
                        r = scale_u8(34, ev_gain);
                        g = scale_u8(31, ev_gain);
                        b = scale_u8(33, ev_gain);
                    }
                    SurfaceLayer::Subject
                    | SurfaceLayer::Distractor
                    | SurfaceLayer::Background
                    | SurfaceLayer::Midground
                    | SurfaceLayer::Foreground => {}
                }
                out[idx] = r;
                out[idx + 1] = g;
                out[idx + 2] = b;
            }
        }
    }

    fn render_synthetic_pixel(&self, nx: f64, ny: f64, ev_gain: f64, night: f64) -> [u8; 3] {
        // Scene 8: full-frame architectural horizontal blinds, vertical louver stripes, or flat wall
        // projected through the active lens's rectilinear pinhole FoV.
        if matches!(self.kind, SceneKind::FlatBlindsAndStripes) {
            let wx = pinhole_unproj_x(nx, self.fov_scale) - self.world_pan_xy[0];
            let wy = pinhole_unproj_y(ny, self.fov_scale) - self.world_pan_xy[1];
            return match self.pattern {
                PatternVariant::HorizontalBlinds => {
                    let s = (wy * 150.0).sin();
                    let v = if s >= 0.0 { 214 } else { 64 };
                    tone_rgb([v, v - 5, v - 12], ev_gain, night)
                }
                PatternVariant::RepeatingStripes => {
                    let s = (wx * 175.0).sin();
                    let v = if s >= 0.0 { 218 } else { 52 };
                    tone_rgb([v - 4, v, v + 4], ev_gain, night)
                }
                PatternVariant::FlatWall => tone_rgb([178, 174, 166], ev_gain, night),
            };
        }

        // Near-foreground bistro table & ceramic espresso cup (distinct close landmark, cool palette).
        if let Some(fg) = self.foreground_rect() {
            if in_rect(nx, ny, fg) && !self.is_on_subject(nx, ny) && !self.is_on_distractor(nx, ny)
            {
                let u = ((nx - fg[0]) / (fg[2] - fg[0]).max(0.01)).clamp(0.0, 1.0);
                let v = ((ny - fg[1]) / (fg[3] - fg[1]).max(0.01)).clamp(0.0, 1.0);
                if (0.28..=0.68).contains(&u) && (0.08..=0.52).contains(&v) {
                    let band = v < 0.16 || !(0.34..=0.62).contains(&u);
                    let base = if band { [52, 76, 98] } else { [226, 228, 226] };
                    return tone_rgb(base, ev_gain, night);
                }
                if v > 0.44 {
                    let grain = if ((u * 9.0) as i32) % 2 == 0 { 6 } else { -5 };
                    return tone_rgb(
                        [(96 + grain) as u8, (104 + grain) as u8, (112 + grain) as u8],
                        ev_gain,
                        night,
                    );
                }
            }
        }

        // Depth-ordered portraits (primary navy-coat walker + optional crossing burgundy walker).
        let ptone = PortraitTone {
            subj_gain: (ev_gain + 0.12 * night).clamp(0.24, 1.12),
            ev_gain,
            night,
        };
        let dist_closer =
            self.distractor_present && self.distractor_distance_m < self.subject_distance_m;
        if dist_closer {
            if let Some(px) = render_portrait_pixel(
                [nx, ny],
                self.distractor_face_box,
                self.distractor_torso_box,
                &SECONDARY_PORTRAIT_PALETTE,
                ptone,
            ) {
                return px;
            }
        }
        if self.has_portrait {
            if let Some(px) = render_portrait_pixel(
                [nx, ny],
                self.face_box,
                self.torso_box,
                &PRIMARY_PORTRAIT_PALETTE,
                ptone,
            ) {
                return px;
            }
        }
        if self.distractor_present && !dist_closer {
            if let Some(px) = render_portrait_pixel(
                [nx, ny],
                self.distractor_face_box,
                self.distractor_torso_box,
                &SECONDARY_PORTRAIT_PALETTE,
                ptone,
            ) {
                return px;
            }
        }

        // Midground café storefront (deep spruce-green/cream awning + mullioned shop window).
        if let Some(mg) = self.midground_rect() {
            if in_rect(nx, ny, mg) {
                let u = ((nx - mg[0]) / (mg[2] - mg[0]).max(0.01)).clamp(0.0, 1.0);
                let v = ((ny - mg[1]) / (mg[3] - mg[1]).max(0.01)).clamp(0.0, 1.0);
                if v < 0.22 {
                    let stripe = ((u * 7.0).floor() as i32) % 2 == 0;
                    let c = if stripe {
                        [48, 88, 78]
                    } else {
                        [216, 222, 220]
                    };
                    return tone_rgb(c, ev_gain, night);
                }
                if (0.10..=0.90).contains(&u) && (0.30..=0.82).contains(&v) {
                    // Mullioned café glass with cool slate-teal evening interior glow (distinct
                    // from warm portrait skin chromaticity so face detector stays unambiguous).
                    let mullion = (u - 0.50).abs() < 0.03 || (v - 0.56).abs() < 0.03;
                    if mullion {
                        return tone_rgb([74, 68, 62], ev_gain, night);
                    }
                    let day_win = tone_rgb([112, 128, 140], ev_gain, night * 0.5);
                    return [
                        lerp_u8(day_win[0], 62, night * 0.72),
                        lerp_u8(day_win[1], 96, night * 0.72),
                        lerp_u8(day_win[2], 122, night * 0.72),
                    ];
                }
                return tone_rgb([92, 86, 78], ev_gain, night);
            }
        }

        // Backlit evening signboard & warm cafe string-light bokeh (shared 1:1 with lab.js).
        if let Some(nr) = self.neon_rect() {
            if in_rect(nx, ny, nr) {
                let u = ((nx - nr[0]) / (nr[2] - nr[0]).max(0.01)).clamp(0.0, 1.0);
                let v = ((ny - nr[1]) / (nr[3] - nr[1]).max(0.01)).clamp(0.0, 1.0);
                let border = !(0.08..=0.92).contains(&u) || !(0.12..=0.88).contains(&v);
                return if matches!(self.kind, SceneKind::DimCafeWalk) {
                    if border {
                        [252, 246, 192]
                    } else {
                        [78, 126, 118]
                    }
                } else if border {
                    [168, 232, 252]
                } else {
                    [68, 164, 232]
                };
            }
        }
        if self.in_cafe_bokeh(nx, ny) {
            return [252, 246, 188];
        }

        // Distant architectural street facade, sky gradient, and stone pavement (shared 1:1 w/ lab.js,
        // projected through the active lens's pinhole FoV with seamless wide-angle full bleed).
        let bx = pinhole_unproj_x(nx, self.fov_scale) - self.world_pan_xy[0] * 0.80;
        let by = pinhole_unproj_y(ny, self.fov_scale) - self.world_pan_xy[1] * 0.80;
        // Left limestone building rises to y=0.06; central roofline sits at y=0.24; right wing y=0.16.
        let roof_y = if bx < 0.34 {
            0.06
        } else if bx < 0.68 {
            0.24
        } else {
            0.16
        };
        if by < roof_y {
            let sky_t = (by / 0.28).clamp(0.0, 1.0);
            let day_sky = [
                lerp_u8(138, 178, sky_t),
                lerp_u8(166, 196, sky_t),
                lerp_u8(198, 214, sky_t),
            ];
            let night_sky = [
                lerp_u8(18, 28, sky_t),
                lerp_u8(22, 34, sky_t),
                lerp_u8(36, 52, sky_t),
            ];
            let day_toned = tone_rgb(day_sky, ev_gain, 0.0);
            return [
                lerp_u8(day_toned[0], night_sky[0], night),
                lerp_u8(day_toned[1], night_sky[1], night),
                lerp_u8(day_toned[2], night_sky[2], night),
            ];
        }
        if by >= 0.84 {
            let joint =
                ((bx * 12.0).rem_euclid(1.0) < 0.06) || ((by * 18.0).rem_euclid(1.0) < 0.08);
            let base = if joint { [84, 90, 96] } else { [102, 108, 114] };
            return tone_rgb(base, ev_gain, night);
        }
        // Cool architectural slate-stone facades with recessed windows (shared 1:1 with lab.js).
        let base_wall = if bx < 0.34 {
            [122, 132, 142]
        } else if bx < 0.68 {
            [112, 122, 134]
        } else {
            [118, 128, 138]
        };
        let cornice = (by - roof_y) < 0.022 || (by - 0.48).abs() < 0.010;
        if cornice {
            return tone_rgb([92, 100, 110], ev_gain, night);
        }
        // Distinct 2D architectural facade signs / clock dials (shared 1:1 with lab.js).
        for [cx, cy, rx, ry] in [
            [0.22, 0.54, 0.048, 0.052],
            [0.20, 0.14, 0.038, 0.044],
            [0.08, 0.11, 0.032, 0.036],
        ] {
            let dx = (bx - cx) / rx;
            let dy = (by - cy) / ry;
            let r2 = dx * dx + dy * dy;
            if r2 <= 1.0 {
                let c = if r2 > 0.72
                    || (dx.abs() < 0.16 && dy < 0.15)
                    || (dy.abs() < 0.15 && dx > -0.1)
                {
                    [58, 62, 68]
                } else {
                    [228, 223, 210]
                };
                return tone_rgb(c, ev_gain, night);
            }
        }
        let col = (bx * 11.0).rem_euclid(1.0);
        let row = ((by - roof_y - 0.04) * 9.5).rem_euclid(1.0);
        let col_idx = (bx * 11.0).floor() as i32;
        let row_idx = ((by - roof_y - 0.04) * 9.5).floor() as i32;
        if by > roof_y + 0.04
            && by < 0.78
            && (0.22..=0.74).contains(&col)
            && (0.18..=0.74).contains(&row)
        {
            let lit = night > 0.28
                && !(0.34..0.68).contains(&bx)
                && ((col_idx * 7 + row_idx * 13).rem_euclid(5) == 0);
            if lit {
                let day_pane = tone_rgb([84, 96, 108], ev_gain, 0.0);
                let glow = ((night - 0.25) / 0.75).clamp(0.0, 1.0) * 0.78;
                return [
                    lerp_u8(day_pane[0], 118, glow),
                    lerp_u8(day_pane[1], 144, glow),
                    lerp_u8(day_pane[2], 168, glow),
                ];
            }
            return tone_rgb([84, 96, 108], ev_gain, night);
        }
        tone_rgb(base_wall, ev_gain, night)
    }
}

#[inline]
fn lerp_u8(a: u8, b: u8, t: f64) -> u8 {
    let tc = t.clamp(0.0, 1.0);
    (f64::from(a) + (f64::from(b) - f64::from(a)) * tc)
        .round()
        .clamp(0.0, 255.0) as u8
}

#[inline]
fn tone_rgb(rgb: [u8; 3], ev_gain: f64, night: f64) -> [u8; 3] {
    // Cool dusk/night blue shift and ambient falloff blended smoothly with continuous EV gain.
    let amb = (1.0 - 0.32 * night).clamp(0.62, 1.0);
    let rn = (1.0 - 0.22 * night).clamp(0.70, 1.0) * amb;
    let gn = (1.0 - 0.10 * night).clamp(0.82, 1.0) * amb;
    let bn = (1.0 + 0.18 * night).clamp(1.0, 1.22) * amb;
    [
        scale_u8(rgb[0], ev_gain * rn),
        scale_u8(rgb[1], ev_gain * gn),
        scale_u8(rgb[2], ev_gain * bn),
    ]
}

#[inline]
fn scale_u8(v: u8, gain: f64) -> u8 {
    ((f64::from(v) * gain).round()).clamp(0.0, 255.0) as u8
}

#[inline]
pub fn in_rect(x: f64, y: f64, r: [f64; 4]) -> bool {
    x >= r[0] && x <= r[2] && y >= r[1] && y <= r[3]
}

fn in_glasses_rim(x: f64, y: f64, face: [f64; 4]) -> bool {
    let fw = (face[2] - face[0]).max(0.01);
    let fh = (face[3] - face[1]).max(0.01);
    let u = (x - face[0]) / fw;
    let v = (y - face[1]) / fh;
    if !(0.34..=0.56).contains(&v) || !(0.12..=0.88).contains(&u) {
        return false;
    }
    // Left and right rectangular lens rims + nose bridge.
    for (u0, u1) in [(0.16, 0.45), (0.55, 0.84)] {
        let on_h = (u >= u0 && u <= u1) && ((v - 0.36).abs() < 0.032 || (v - 0.54).abs() < 0.032);
        let on_v = (0.36..=0.54).contains(&v) && ((u - u0).abs() < 0.035 || (u - u1).abs() < 0.035);
        if on_h || on_v {
            return true;
        }
    }
    (0.45..=0.55).contains(&u) && (v - 0.43).abs() < 0.026
}

/// Single-source-of-truth portrait appearance palette shared 1:1 with `web/af-lab/lab.js`.
struct PortraitPalette {
    hair: [u8; 3],
    brow: [u8; 3],
    skin: [u8; 3],
    neck: [u8; 3],
    lip: [u8; 3],
    collar: [u8; 3],
    coat: [u8; 3],
    coat_night: [u8; 3],
}

/// Primary subject: dark espresso hair, warm fair skin, tan wool collar, deep navy coat.
const PRIMARY_PORTRAIT_PALETTE: PortraitPalette = PortraitPalette {
    hair: [44, 34, 28],
    brow: [52, 38, 30],
    skin: [216, 166, 132],
    neck: [178, 136, 108],
    lip: [172, 102, 94],
    collar: [148, 108, 82],
    coat: [48, 60, 78],
    coat_night: [44, 56, 74],
};

/// Secondary crossing walker: light silver-sand hair, deeper bronze skin, cool ice scarf, rich
/// burgundy-crimson coat (maximally distinct YCbCr appearance from primary navy-coat walker;
/// `Cb > -4` on coat gives zero skin-chroma bleed onto torso; shared 1:1 with `web/af-lab/lab.js`).
const SECONDARY_PORTRAIT_PALETTE: PortraitPalette = PortraitPalette {
    hair: [222, 216, 202],
    brow: [76, 62, 50],
    skin: [176, 126, 94],
    neck: [148, 106, 78],
    lip: [146, 84, 78],
    collar: [204, 224, 232],
    coat: [152, 34, 74],
    coat_night: [118, 28, 60],
};

#[inline]
fn is_on_portrait_body(x: f64, y: f64, face_box: [f64; 4], torso_box: [f64; 4]) -> bool {
    // Elliptical head + grounded neck bridge + rounded-shoulder torso (never detached).
    let [fx0, fy0, fx1, fy1] = face_box;
    let fcx = 0.5 * (fx0 + fx1);
    let fcy = 0.5 * (fy0 + fy1);
    let frx = (0.5 * (fx1 - fx0)).max(0.01);
    let fry = (0.5 * (fy1 - fy0)).max(0.01);
    let head_d2 = ((x - fcx) / frx).powi(2) + ((y - fcy) / fry).powi(2);
    if head_d2 <= 1.0 {
        return true;
    }
    let [tx0, ty0, tx1, ty1] = torso_box;
    let tcx = 0.5 * (tx0 + tx1);
    let neck_y0 = fy1 - 0.22 * fry;
    let neck_y1 = ty0 + 0.26 * fry;
    if y >= neck_y0 && y <= neck_y1 {
        let nt = ((y - neck_y0) / (neck_y1 - neck_y0).max(1e-3)).clamp(0.0, 1.0);
        let ncx = fcx + 0.35 * nt * (tcx - fcx);
        if (x - ncx).abs() <= frx * 0.42 {
            return true;
        }
    }
    if x >= tx0 && x <= tx1 && y >= ty0 && y <= ty1 {
        let trx = (0.5 * (tx1 - tx0)).max(0.01);
        let shoulder_t = ((y - ty0) / (ty1 - ty0).max(0.01)).clamp(0.0, 1.0);
        let max_nx = (0.74 + 0.34 * shoulder_t).min(1.0);
        return ((x - tcx) / trx).abs() <= max_nx;
    }
    false
}

#[derive(Debug, Clone, Copy)]
struct PortraitTone {
    subj_gain: f64,
    ev_gain: f64,
    night: f64,
}

fn render_portrait_pixel(
    [nx, ny]: [f64; 2],
    face_box: [f64; 4],
    torso_box: [f64; 4],
    pal: &PortraitPalette,
    ptone: PortraitTone,
) -> Option<[u8; 3]> {
    let PortraitTone {
        subj_gain,
        ev_gain,
        night,
    } = ptone;
    let [fx0, fy0, fx1, fy1] = face_box;
    let fw = (fx1 - fx0).max(0.01);
    let fh = (fy1 - fy0).max(0.01);
    let u = (nx - fx0) / fw;
    let v = (ny - fy0) / fh;
    let head_d2 = ((u - 0.5) / 0.5).powi(2) + ((v - 0.5) / 0.5).powi(2);
    if head_d2 <= 1.0 {
        if v < 0.24 || (v < 0.42 && !(0.14..=0.86).contains(&u)) {
            return Some([
                scale_u8(pal.hair[0], subj_gain),
                scale_u8(pal.hair[1], subj_gain),
                scale_u8(pal.hair[2], subj_gain),
            ]);
        }
        if (0.33..0.38).contains(&v) && ((0.22..0.42).contains(&u) || (0.58..0.78).contains(&u)) {
            return Some([
                scale_u8(pal.brow[0], subj_gain),
                scale_u8(pal.brow[1], subj_gain),
                scale_u8(pal.brow[2], subj_gain),
            ]);
        }
        for ecx in [0.33_f64, 0.67_f64] {
            let edx = (u - ecx) / 0.105;
            let edy = (v - 0.45) / 0.068;
            if edx * edx + edy * edy <= 1.0 {
                let ir = ((u - ecx) / 0.055).powi(2) + ((v - 0.45) / 0.055).powi(2);
                if ir <= 1.0 {
                    if u > ecx + 0.01 && v < 0.445 {
                        return Some([242, 242, 245]);
                    }
                    return Some([
                        scale_u8(24, subj_gain),
                        scale_u8(22, subj_gain),
                        scale_u8(20, subj_gain),
                    ]);
                }
                return Some([
                    scale_u8(232, subj_gain),
                    scale_u8(230, subj_gain),
                    scale_u8(226, subj_gain),
                ]);
            }
        }
        if (0.74..0.80).contains(&v) && (0.38..0.62).contains(&u) {
            return Some([
                scale_u8(pal.lip[0], subj_gain),
                scale_u8(pal.lip[1], subj_gain),
                scale_u8(pal.lip[2], subj_gain),
            ]);
        }
        let shade = (1.0 - 0.14 * (u - 0.5).abs() - 0.08 * (v - 0.5).abs()).clamp(0.8, 1.0);
        return Some([
            scale_u8((f64::from(pal.skin[0]) * shade) as u8, subj_gain),
            scale_u8((f64::from(pal.skin[1]) * shade) as u8, subj_gain),
            scale_u8((f64::from(pal.skin[2]) * shade) as u8, subj_gain),
        ]);
    }
    if is_on_portrait_body(nx, ny, face_box, torso_box) {
        let [_, ty0, _, _] = torso_box;
        if ny < ty0 + 0.014 && (nx - 0.5 * (fx0 + fx1)).abs() <= fw * 0.17 {
            return Some([
                scale_u8(pal.neck[0], ev_gain),
                scale_u8(pal.neck[1], ev_gain),
                scale_u8(pal.neck[2], ev_gain),
            ]);
        }
        let coat_gain = (ev_gain * (1.0 - 0.30 * night)).clamp(0.11, 1.08);
        let weave = ((nx * 90.0).sin() * 6.0 + (ny * 70.0).cos() * 5.0) as i32;
        let base = if ny < ty0 + 0.036 && (nx - 0.5 * (fx0 + fx1)).abs() <= fw * 0.42 {
            pal.collar
        } else {
            pal.coat
        };
        let r_c = lerp_u8(
            (i32::from(base[0]) + weave).clamp(14, 232) as u8,
            pal.coat_night[0],
            night * 0.50,
        );
        let g_c = lerp_u8(
            (i32::from(base[1]) + weave).clamp(14, 232) as u8,
            pal.coat_night[1],
            night * 0.50,
        );
        let b_c = lerp_u8(
            (i32::from(base[2]) + weave).clamp(16, 232) as u8,
            pal.coat_night[2],
            night * 0.50,
        );
        return Some([
            scale_u8(r_c, coat_gain),
            scale_u8(g_c, coat_gain),
            scale_u8(b_c, coat_gain),
        ]);
    }
    None
}

#[inline]
fn union_box(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ]
}

#[inline]
fn raw_patch_around(xy: [f64; 2], half: f64) -> [f64; 4] {
    [xy[0] - half, xy[1] - half, xy[0] + half, xy[1] + half]
}

#[inline]
fn patch_around(xy: [f64; 2], half: f64) -> [f64; 4] {
    clamp_box(raw_patch_around(xy, half))
}

/// Returns the fraction `[0, 1]` of an elliptical portrait head `target_face` occluded by a
/// strictly closer foreground portrait `(occ_face, occ_torso)` (head + neck + rounded shoulders).
#[inline]
fn head_occluded_frac_by_portrait(
    target_face: [f64; 4],
    occ_face: [f64; 4],
    occ_torso: [f64; 4],
) -> f64 {
    const N: usize = 8;
    let [x0, y0, x1, y1] = target_face;
    let w = (x1 - x0).max(1e-4);
    let h = (y1 - y0).max(1e-4);
    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);
    let rx = 0.5 * w;
    let ry = 0.5 * h;
    let mut tot = 0u32;
    let mut hit = 0u32;
    for iy in 0..N {
        let y = y0 + h * ((iy as f64 + 0.5) / N as f64);
        let dy = (y - cy) / ry;
        for ix in 0..N {
            let x = x0 + w * ((ix as f64 + 0.5) / N as f64);
            let dx = (x - cx) / rx;
            if dx * dx + dy * dy > 1.0 {
                continue;
            }
            tot += 1;
            if is_on_portrait_body(x, y, occ_face, occ_torso) {
                hit += 1;
            }
        }
    }
    if tot == 0 {
        0.0
    } else {
        f64::from(hit) / f64::from(tot)
    }
}

/// Returns the fraction `[0, 1]` of an elliptical portrait head `target_face` occluded by a
/// vertical opaque pillar/pole `[pole_x - pole_half_w, pole_x + pole_half_w]`.
#[inline]
fn head_occluded_frac_by_pole(target_face: [f64; 4], pole_x: f64, pole_half_w: f64) -> f64 {
    const N: usize = 8;
    let [x0, y0, x1, y1] = target_face;
    let w = (x1 - x0).max(1e-4);
    let h = (y1 - y0).max(1e-4);
    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);
    let rx = 0.5 * w;
    let ry = 0.5 * h;
    let mut tot = 0u32;
    let mut hit = 0u32;
    for iy in 0..N {
        let y = y0 + h * ((iy as f64 + 0.5) / N as f64);
        let dy = (y - cy) / ry;
        for ix in 0..N {
            let x = x0 + w * ((ix as f64 + 0.5) / N as f64);
            let dx = (x - cx) / rx;
            if dx * dx + dy * dy > 1.0 {
                continue;
            }
            tot += 1;
            if (x - pole_x).abs() <= pole_half_w {
                hit += 1;
            }
        }
    }
    if tot == 0 {
        0.0
    } else {
        f64::from(hit) / f64::from(tot)
    }
}

#[inline]
fn build_portrait_boxes(
    world_center_xy: [f64; 2],
    dist_m: f64,
    world_inward_shift: f64,
    fov_scale: f64,
) -> ([f64; 4], [f64; 4], [f64; 4]) {
    // World-space portrait hierarchy in reference `28 mm`-eq. tangent space (`1/d` perspective),
    // projected through the active lens's exact rectilinear pinhole magnification `fov_scale`
    // without artificial border squashing so wide-angle (`23–24 mm`) and telephoto (`40–135 mm`)
    // frames preserve isotropic proportions and smooth frame exit/re-entry.
    let scale = (2.10 / dist_m.clamp(0.65, 8.0)).clamp(0.45, 1.65);
    let hw = 0.075 * scale;
    let hh = 0.112 * scale;
    let wfb = [
        world_center_xy[0] - hw,
        world_center_xy[1] - hh,
        world_center_xy[0] + hw,
        world_center_xy[1] + hh,
    ];
    let wex = wfb[0] + 0.33 * (wfb[2] - wfb[0]);
    let wey = wfb[1] + 0.45 * (wfb[3] - wfb[1]);
    let web = [
        wex - 0.024 * scale,
        wey - 0.020 * scale,
        wex + 0.024 * scale,
        wey + 0.020 * scale,
    ];
    let wtcx = world_center_xy[0] + world_inward_shift;
    let wtb = [
        wtcx - 0.155 * scale,
        wfb[3] - 0.01,
        wtcx + 0.155 * scale,
        wfb[3] + 0.34 * scale,
    ];
    (
        pinhole_proj_rect(wfb, fov_scale),
        pinhole_proj_rect(web, fov_scale),
        pinhole_proj_rect(wtb, fov_scale),
    )
}

/// Evaluates a smooth cosine ease segment `a -> b` on `t in [t0, t1]` returning `(value, dval/dt)`.
#[inline]
fn smooth_seg(t: f64, t0: f64, t1: f64, a: f64, b: f64) -> (f64, f64) {
    let dur = (t1 - t0).max(1e-4);
    let u = ((t - t0) / dur).clamp(0.0, 1.0);
    let s = 0.5 - 0.5 * (core::f64::consts::PI * u).cos();
    let ds = if t > t0 && t < t1 {
        0.5 * core::f64::consts::PI * (core::f64::consts::PI * u).sin() / dur
    } else {
        0.0
    };
    (a + (b - a) * s, (b - a) * ds)
}

/// Erratic Sprint & Stop trajectory (`5.2 s` seamless loop): lateral zig-zag + sudden depth sprints
/// `4.20 m <-> 0.95 m` + crisp dead-still stops (`v_z == 0`) returning `(x, y, dist_m, vel_m_s)`.
fn eval_sprint_and_stop(t_s: f64) -> (f64, f64, f64, f64) {
    let p = t_s.rem_euclid(5.20);
    let (x, d, v) = if p < 0.36 {
        // Initial poised stance at 4.20 m (clean t=0 ID + focus settle).
        (0.50, 4.20, 0.0)
    } else if p < 0.96 {
        // Zig left while accelerating fast toward camera (4.20 m -> 2.15 m).
        let (x, _) = smooth_seg(p, 0.36, 0.96, 0.50, 0.25);
        let (d, v) = smooth_seg(p, 0.36, 0.96, 4.20, 2.15);
        (x, d, v)
    } else if p < 1.56 {
        // Sharp zag right + close-up burst (2.15 m -> 0.95 m).
        let (x, _) = smooth_seg(p, 0.96, 1.56, 0.25, 0.70);
        let (d, v) = smooth_seg(p, 0.96, 1.56, 2.15, 0.95);
        (x, d, v)
    } else if p < 2.26 {
        // Abrupt close-range dead stop at 0.95 m (zero stop-overshoot test!).
        (0.70, 0.95, 0.0)
    } else if p < 3.05 {
        // Fast diagonal cut back to mid-street (0.95 m -> 2.95 m).
        let (x, _) = smooth_seg(p, 2.26, 3.05, 0.70, 0.26);
        let (d, v) = smooth_seg(p, 2.26, 3.05, 0.95, 2.95);
        (x, d, v)
    } else if p < 3.45 {
        // Brief mid-street hesitation stop.
        (0.26, 2.95, 0.0)
    } else if p < 4.05 {
        // Sudden close fake-out burst (2.95 m -> 1.30 m) across center-right.
        let (x, _) = smooth_seg(p, 3.45, 4.05, 0.26, 0.74);
        let (d, v) = smooth_seg(p, 3.45, 4.05, 2.95, 1.30);
        (x, d, v)
    } else if p < 4.80 {
        // Rapid retreat sprint back to 4.20 m.
        let (x, _) = smooth_seg(p, 4.05, 4.80, 0.74, 0.50);
        let (d, v) = smooth_seg(p, 4.05, 4.80, 1.30, 4.20);
        (x, d, v)
    } else {
        // Abrupt far dead stop at 4.20 m.
        (0.50, 4.20, 0.0)
    };
    let y = 0.37 + 0.015 * (p * 3.6).sin();
    (x, y, d, v)
}

/// Mutable interactive scene controller holding user manipulations and custom local pixels.
#[derive(Debug, Clone)]
pub struct SceneWorld {
    pub kind: SceneKind,
    pub pattern: PatternVariant,
    pub obstacles: ObstacleFlags,
    pub ev_override: Option<f64>,
    pub subject_xy: [f64; 2],
    pub subject_distance_m: f64,
    pub manual_distance: bool,
    pub manual_position: bool,
    pub pan_xy: [f64; 2],
    prev_pan_xy: [f64; 2],
    pub user_tap: Option<[f64; 2]>,
    pub tap_seq: u32,
    tap_binding: TapTargetBinding,
    tap_pan_origin: [f64; 2],
    whip_pan_until_ms: f64,
    whip_pan_completed: bool,
    pub custom_source: bool,
    custom_rgb: Vec<u8>,
    custom_stats: (f64, f64, f64, f64),
    /// Per-trial variation parameters (0 in interactive default, seeded in 100-shot batch).
    pub distance_scale: f64,
    pub start_distance_m: f64,
    pub obstacle_phase: f64,
    pub walk_speed_m_s: f64,
    pub pole_start_ms: f64,
    pub batch_mode: bool,
    /// Enables continuous multi-event Tracking trajectories on `WalkingAndPoleOcclusion` and
    /// `ReframeAndWhipPan` while preserving their classic single-shot/AF-C benchmark behavior.
    pub tracking_motion: bool,
}

impl Default for SceneWorld {
    fn default() -> Self {
        Self::new(SceneKind::DaylightStreetPortrait)
    }
}

impl SceneWorld {
    pub fn new(kind: SceneKind) -> Self {
        let mut s = Self {
            kind,
            pattern: PatternVariant::HorizontalBlinds,
            obstacles: kind.default_obstacles(),
            ev_override: None,
            subject_xy: kind.default_subject_xy(),
            subject_distance_m: kind.default_subject_distance_m(),
            manual_distance: false,
            manual_position: false,
            pan_xy: [0.0, 0.0],
            prev_pan_xy: [0.0, 0.0],
            user_tap: None,
            tap_seq: 0,
            tap_binding: TapTargetBinding::Auto,
            tap_pan_origin: [0.0, 0.0],
            whip_pan_until_ms: -1.0,
            whip_pan_completed: false,
            custom_source: false,
            custom_rgb: Vec::new(),
            custom_stats: (0.65, 1.25, 0.0, 0.0),
            distance_scale: 1.0,
            start_distance_m: kind.default_start_distance_m(),
            obstacle_phase: 0.0,
            walk_speed_m_s: 1.05,
            pole_start_ms: 420.0,
            batch_mode: false,
            tracking_motion: false,
        };
        s.reset_motion();
        s
    }

    pub fn set_scene(&mut self, kind: SceneKind) {
        let keep_custom = self.custom_source;
        self.kind = kind;
        self.obstacles = kind.default_obstacles();
        self.ev_override = None;
        self.subject_xy = kind.default_subject_xy();
        self.subject_distance_m = kind.default_subject_distance_m();
        self.start_distance_m = kind.default_start_distance_m();
        self.manual_distance = false;
        self.manual_position = false;
        self.user_tap = None;
        self.tap_binding = TapTargetBinding::Auto;
        self.tap_pan_origin = [0.0, 0.0];
        self.tap_seq = self.tap_seq.wrapping_add(1);
        self.distance_scale = 1.0;
        self.obstacle_phase = 0.0;
        self.custom_source = keep_custom && !self.custom_rgb.is_empty();
        self.reset_motion();
    }

    pub fn reset_motion(&mut self) {
        self.pan_xy = [0.0, 0.0];
        self.prev_pan_xy = [0.0, 0.0];
        self.whip_pan_until_ms = -1.0;
        self.whip_pan_completed = false;
        if self.user_tap.is_some() {
            self.user_tap = None;
            self.tap_binding = TapTargetBinding::Auto;
            self.tap_pan_origin = [0.0, 0.0];
            self.tap_seq = self.tap_seq.wrapping_add(1);
            if self.custom_source {
                self.recompute_custom_stats();
            }
        }
    }

    /// Sets or clears manual touch-AF target, advancing `tap_seq` monotonically (even on an
    /// identical coordinate re-tap) and refreshing custom local photo/webcam gradient stats.
    pub fn set_tap(&mut self, tap: Option<[f64; 2]>) {
        self.user_tap = tap.map(|[x, y]| [x.clamp(0.03, 0.97), y.clamp(0.03, 0.97)]);
        self.tap_binding = match self.user_tap {
            Some(xy) => TapTargetBinding::WorldPoint(xy),
            None => TapTargetBinding::Auto,
        };
        self.tap_pan_origin = self.pan_xy;
        self.tap_seq = self.tap_seq.wrapping_add(1);
        if self.custom_source {
            self.recompute_custom_stats();
        }
    }

    /// Sets a manual touch-AF target against `frame`, recording whether the tapped visible surface
    /// lies on Person 1 (primary subject), Person 2 (crossing walker), or a static world landmark
    /// (used strictly for post-hoc `eval_target()` & Tracking HUD scoring — never read by controllers!).
    pub fn set_tap_on_frame(&mut self, xy: [f64; 2], frame: &SceneFrame) {
        let clamped = [xy[0].clamp(0.03, 0.97), xy[1].clamp(0.03, 0.97)];
        let m = frame.fov_scale.max(1e-6);
        self.user_tap = Some(clamped);
        self.tap_pan_origin = frame.world_pan_xy;
        let on_pole = frame.in_pole(clamped[0]);
        let on_primary = !frame.custom_source
            && frame.has_portrait
            && frame.is_on_subject(clamped[0], clamped[1]);
        let on_secondary = !frame.custom_source
            && frame.distractor_present
            && frame.is_on_distractor(clamped[0], clamped[1]);
        // Respect physical z-buffer depth ordering (solid foreground pillar > closer person > farther
        // person > static world landmark; see-through wire fence / twigs pass taps through to target).
        self.tap_binding = if on_pole
            && (!on_secondary || frame.pole_distance_m < frame.distractor_distance_m)
            && (!on_primary || frame.pole_distance_m < frame.subject_distance_m)
        {
            TapTargetBinding::ForegroundPole([
                (clamped[0] - frame.pole_x) / m,
                pinhole_unproj_y(clamped[1], m),
            ])
        } else if on_secondary
            && (!on_primary || frame.distractor_distance_m < frame.subject_distance_m)
        {
            TapTargetBinding::SecondarySubject([
                (clamped[0] - frame.distractor_raw_xy[0]) / m,
                (clamped[1] - frame.distractor_raw_xy[1]) / m,
            ])
        } else if on_primary {
            TapTargetBinding::PrimarySubject([
                (clamped[0] - frame.subject_raw_xy[0]) / m,
                (clamped[1] - frame.subject_raw_xy[1]) / m,
            ])
        } else {
            TapTargetBinding::WorldPoint([
                pinhole_unproj_x(clamped[0], m),
                pinhole_unproj_y(clamped[1], m),
            ])
        };
        self.tap_seq = self.tap_seq.wrapping_add(1);
        if self.custom_source {
            self.recompute_custom_stats();
        }
    }

    /// Snapshots and restores active tap binding across `lab_refocus` shared-start replays.
    pub fn save_tap_binding(&self) -> (Option<[f64; 2]>, TapTargetBinding, [f64; 2]) {
        (self.user_tap, self.tap_binding, self.tap_pan_origin)
    }

    pub fn restore_tap_binding(&mut self, saved: (Option<[f64; 2]>, TapTargetBinding, [f64; 2])) {
        self.user_tap = saved.0;
        self.tap_binding = saved.1;
        self.tap_pan_origin = saved.2;
        if self.user_tap.is_some() {
            self.tap_seq = self.tap_seq.wrapping_add(1);
            if self.custom_source {
                self.recompute_custom_stats();
            }
        }
    }

    pub fn effective_ev(&self) -> f64 {
        self.ev_override
            .unwrap_or_else(|| self.kind.default_ev())
            .clamp(-4.0, 15.0)
    }

    pub fn set_subject_xy_with_fov_scale(&mut self, nx: f64, ny: f64, fov_scale: f64) {
        if nx.is_finite() && ny.is_finite() {
            let m = if fov_scale.is_finite() && fov_scale > 0.0 {
                fov_scale
            } else {
                1.0
            };
            let sx = nx.clamp(0.06, 0.94);
            let sy = ny.clamp(0.07, 0.90);
            self.subject_xy = [
                pinhole_unproj_x(sx, m).clamp(-0.80, 1.80),
                pinhole_unproj_y(sy, m).clamp(-0.80, 1.80),
            ];
            self.manual_position = true;
        }
    }

    pub fn set_subject_xy(&mut self, nx: f64, ny: f64) {
        self.set_subject_xy_with_fov_scale(nx, ny, 1.0);
    }

    pub fn set_subject_distance_m(&mut self, dist_m: f64) {
        if dist_m.is_finite() {
            self.subject_distance_m = dist_m.clamp(0.12, 30.0);
            self.manual_distance = true;
        }
    }

    pub fn set_pan(&mut self, pan_x: f64, pan_y: f64) {
        if pan_x.is_finite() && pan_y.is_finite() {
            self.pan_xy = [pan_x.clamp(-0.42, 0.42), pan_y.clamp(-0.34, 0.34)];
        }
    }

    /// Evaluates current scene geometry for immediate paused preview without consuming `prev_pan_xy`.
    pub fn evaluate_preview(
        &mut self,
        t_ms: f64,
        frame_dt_ms: f64,
        seed: u64,
        fov_sw_sh_over_f: [f64; 2],
    ) -> SceneFrame {
        let saved_prev = self.prev_pan_xy;
        let sf = self.evaluate_with_fov(t_ms, frame_dt_ms, seed, fov_sw_sh_over_f);
        self.prev_pan_xy = saved_prev;
        sf
    }

    pub fn trigger_whip_pan(&mut self, now_ms: f64) {
        if now_ms.is_finite() {
            self.whip_pan_until_ms = now_ms + 170.0;
        }
    }

    /// Loads a 100%-local `128×96` RGB24 frame from a dropped photo or live webcam and computes
    /// real causal-plant spatial gradient orientation, texture contrast, periodicity, and clipping.
    pub fn set_custom_rgb(&mut self, rgb: &[u8]) -> bool {
        if rgb.len() != LV_RGB_BYTES {
            return false;
        }
        if self.custom_rgb.len() != LV_RGB_BYTES {
            self.custom_rgb.resize(LV_RGB_BYTES, 0);
        }
        self.custom_rgb.copy_from_slice(rgb);
        self.custom_source = true;
        self.recompute_custom_stats();
        true
    }

    pub fn clear_custom_rgb(&mut self) {
        self.custom_source = false;
    }

    pub fn custom_rgb_slice(&self) -> Option<&[u8]> {
        if self.custom_source && self.custom_rgb.len() == LV_RGB_BYTES {
            Some(&self.custom_rgb)
        } else {
            None
        }
    }

    fn recompute_custom_stats(&mut self) {
        if self.custom_rgb.len() != LV_RGB_BYTES {
            return;
        }
        let cx = self.user_tap.map_or(self.subject_xy[0], |p| p[0]);
        let cy = self.user_tap.map_or(self.subject_xy[1], |p| p[1]);
        let x0 = (((cx - 0.16).clamp(0.02, 0.92) * LV_WIDTH as f64) as usize).max(1);
        let x1 = (((cx + 0.16).clamp(0.08, 0.98) * LV_WIDTH as f64) as usize).min(LV_WIDTH - 2);
        let y0 = (((cy - 0.16).clamp(0.02, 0.92) * LV_HEIGHT as f64) as usize).max(1);
        let y1 = (((cy + 0.16).clamp(0.08, 0.98) * LV_HEIGHT as f64) as usize).min(LV_HEIGHT - 2);
        if x1 <= x0 + 2 || y1 <= y0 + 2 {
            return;
        }
        let luma_at = |x: usize, y: usize| -> f64 {
            let i = (y * LV_WIDTH + x) * 3;
            (0.299 * f64::from(self.custom_rgb[i])
                + 0.587 * f64::from(self.custom_rgb[i + 1])
                + 0.114 * f64::from(self.custom_rgb[i + 2]))
                / 255.0
        };
        let mut gx_sum = 0.0;
        let mut gy_sum = 0.0;
        let mut clip_n = 0usize;
        let mut count = 0usize;
        let mut ac0 = 0.0;
        let mut ac_lag = 0.0;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let gx = (luma_at(x + 1, y) - luma_at(x - 1, y)).abs();
                let gy = (luma_at(x, y + 1) - luma_at(x, y - 1)).abs();
                gx_sum += gx;
                gy_sum += gy;
                let l = luma_at(x, y);
                if l > 0.95 {
                    clip_n += 1;
                }
                if x + 6 < LV_WIDTH {
                    let g2 = (luma_at(x + 6, y) - luma_at(x + 4, y)).abs();
                    ac0 += gx * gx;
                    ac_lag += gx * g2;
                }
                count += 1;
            }
        }
        let n = (count.max(1)) as f64;
        let g_tot = gx_sum + gy_sum;
        let hv = if g_tot > 1e-5 {
            (gx_sum / g_tot).clamp(0.02, 0.98)
        } else {
            0.5
        };
        let contrast = ((g_tot / n) * 11.5).clamp(0.005, 2.2);
        let periodic = if ac0 > 1e-4 && contrast > 0.35 {
            ((ac_lag / ac0 - 0.58) * 2.2).clamp(0.0, 0.85)
        } else {
            0.0
        };
        let clipped = (clip_n as f64 / n).clamp(0.0, 0.9);
        self.custom_stats = (hv, contrast, periodic, clipped);
    }

    /// Evaluates the exact world state at `t_ms` using the canonical 28 mm-equivalent pinhole FoV.
    pub fn evaluate(&mut self, t_ms: f64, frame_dt_ms: f64, seed: u64) -> SceneFrame {
        self.evaluate_with_fov(
            t_ms,
            frame_dt_ms,
            seed,
            [
                REF_PINHOLE_FOV_X,
                REF_PINHOLE_SENSOR_H_MM / (REF_PINHOLE_SENSOR_W_MM / REF_PINHOLE_FOV_X),
            ],
        )
    }

    /// Evaluates the exact world state at `t_ms` with physical rectilinear pinhole `[sw / f, sh / f]`
    /// field-of-view projection and gyro coupling (deterministic, zero side effects on photon RNG).
    pub fn evaluate_with_fov(
        &mut self,
        t_ms: f64,
        frame_dt_ms: f64,
        seed: u64,
        fov_sw_sh_over_f: [f64; 2],
    ) -> SceneFrame {
        let dt_s = (frame_dt_ms.clamp(1.0, 200.0)) * 1e-3;
        let fov_x = if fov_sw_sh_over_f[0].is_finite() && fov_sw_sh_over_f[0] > 0.0 {
            fov_sw_sh_over_f[0].clamp(0.05, 6.0)
        } else {
            REF_PINHOLE_FOV_X
        };
        let fov_y = if fov_sw_sh_over_f[1].is_finite() && fov_sw_sh_over_f[1] > 0.0 {
            fov_sw_sh_over_f[1].clamp(0.05, 6.0)
        } else {
            0.85
        };
        let fov_scale = if self.custom_source {
            1.0
        } else {
            pinhole_fov_scale_from_fov_x(fov_x)
        };
        let ref_fov_y = REF_PINHOLE_FOV_X * (fov_y / fov_x);
        let ev = self.effective_ev();
        let mut base_dist = self.subject_distance_m * self.distance_scale;
        let mut base_xy = self.subject_xy;
        let mut radial_vel = 0.0;
        let mut auto_pan = [0.0, 0.0];
        let mut gyro = [0.0, 0.0];
        let mut world_pole_half_w = 0.068;
        let mut fixed_pole_d: Option<f64> = None;
        let mut fixed_fence_d: Option<f64> = None;
        let mut fixed_branch_d: Option<f64> = None;
        let mut whip_pan = false;
        let mut distractor_kin: Option<([f64; 2], f64, f64)> = None;
        let t_s = t_ms * 1e-3;
        let tau = core::f64::consts::TAU;

        // Dynamic scene kinematics (all 6 dynamic scenarios with analytical rates & depth).
        match self.kind {
            SceneKind::WalkingAndPoleOcclusion if !self.manual_distance => {
                if self.tracking_motion {
                    // Continuous approaching/returning walk with smooth lateral weave (4.4 s loop).
                    let period = 4.4;
                    let omega = tau / period;
                    let phi = omega * t_s;
                    let spd = (self.walk_speed_m_s / 1.05).clamp(0.65, 1.55);
                    if !self.manual_position {
                        base_xy[0] = 0.50 + 0.22 * (phi * spd).sin();
                        base_xy[1] = 0.37 + 0.014 * (2.0 * phi * spd).sin();
                    }
                    let mid_d = (2.28 * self.distance_scale).clamp(1.5, 4.4);
                    let amp_d = (1.10 * self.distance_scale).clamp(0.55, 1.65);
                    base_dist = (mid_d + amp_d * (phi * spd).cos()).clamp(1.08, 5.8);
                    radial_vel = -amp_d * omega * spd * (phi * spd).sin();
                } else {
                    // Classic steady walking approach from ~3.4 m down to ~1.15 m.
                    let cycle_s = if self.batch_mode {
                        t_s.clamp(0.0, 2.1)
                    } else {
                        let period = 2.6;
                        let phase = t_s.rem_euclid(period);
                        phase.min(2.15)
                    };
                    let start_d = (3.40 * self.distance_scale).clamp(1.8, 5.5);
                    base_dist = (start_d - self.walk_speed_m_s * cycle_s).clamp(1.05, 6.0);
                    radial_vel = if cycle_s < 2.12 {
                        -self.walk_speed_m_s
                    } else {
                        0.0
                    };
                }
            }
            SceneKind::ReframeAndWhipPan => {
                if self.tracking_motion {
                    // Periodic handheld operator loop (5.6 s): center lock -> smooth reframe into
                    // outer upper-right phase-blind zone -> hold -> whip-pan recovery to new depth
                    // -> smooth reframe into outer left zone -> whip-pan back to center.
                    let p = t_s.rem_euclid(5.60);
                    let (px, dpx, py, dpy, d_mul) = if p < 0.45 {
                        (0.0, 0.0, 0.0, 0.0, 1.0)
                    } else if p < 1.15 {
                        let (x, vx) = smooth_seg(p, 0.45, 1.15, 0.0, 0.34);
                        let (y, vy) = smooth_seg(p, 0.45, 1.15, 0.0, -0.18);
                        (x, vx, y, vy, 1.0)
                    } else if p < 2.10 {
                        (0.34, 0.0, -0.18, 0.0, 1.0)
                    } else if p < 2.28 {
                        whip_pan = true;
                        let (x, _) = smooth_seg(p, 2.10, 2.28, 0.34, -0.06);
                        let (y, _) = smooth_seg(p, 2.10, 2.28, -0.18, 0.0);
                        (x, 0.0, y, 0.0, 1.62)
                    } else if p < 3.40 {
                        (-0.06, 0.0, 0.0, 0.0, 1.62)
                    } else if p < 4.15 {
                        let (x, vx) = smooth_seg(p, 3.40, 4.15, -0.06, -0.34);
                        let (y, vy) = smooth_seg(p, 3.40, 4.15, 0.0, -0.16);
                        (x, vx, y, vy, 1.62)
                    } else if p < 4.95 {
                        (-0.34, 0.0, -0.16, 0.0, 1.62)
                    } else if p < 5.13 {
                        whip_pan = true;
                        let (x, _) = smooth_seg(p, 4.95, 5.13, -0.34, 0.0);
                        let (y, _) = smooth_seg(p, 4.95, 5.13, -0.16, 0.0);
                        (x, 0.0, y, 0.0, 1.0)
                    } else {
                        (0.0, 0.0, 0.0, 0.0, 1.0)
                    };
                    auto_pan = [px, py];
                    if whip_pan {
                        gyro[0] += 3.35;
                        gyro[1] += 0.45;
                    } else {
                        // `auto_pan` is in reference `28 mm`-eq. tangent units, so camera rotation
                        // is `omega = (-dpx * REF_FOV_X, +dpy * ref_fov_y)` and projected sensor
                        // shift `m * auto_pan` equals exact `(-(f/sw)*yaw, +(f/sh)*pitch)`.
                        gyro[0] -= dpx * REF_PINHOLE_FOV_X;
                        gyro[1] += dpy * ref_fov_y;
                    }
                    if !self.manual_distance {
                        let theta = auto_pan[0] * 0.62;
                        base_dist = (self.subject_distance_m * self.distance_scale * d_mul)
                            / theta.cos().max(0.75);
                    }
                } else {
                    // Controlled focus-and-reframe pan between 260 ms and 780 ms moving the locked
                    // subject smoothly from center into the outer-right third (cosine geometry shift).
                    let reframe_t = ((t_ms - 260.0) / 520.0).clamp(0.0, 1.0);
                    let smooth = reframe_t * reframe_t * (3.0 - 2.0 * reframe_t);
                    auto_pan[0] = 0.30 * smooth;
                    if (260.0..=780.0).contains(&t_ms) {
                        let d_smooth = 6.0 * reframe_t * (1.0 - reframe_t) / 0.52;
                        gyro[0] -= 0.30 * d_smooth * REF_PINHOLE_FOV_X;
                    }
                    let theta = auto_pan[0] * 0.62;
                    base_dist /= theta.cos().max(0.75);
                }
            }
            SceneKind::PillarAndCrowdCrossover => {
                // Flagship multi-event tracking scene (5.2 s loop):
                // - Primary walker (navy coat, ~2.28..2.76 m) starts near center (x=0.44) walking
                //   right for unambiguous initial lock on every camera, then crosses directly
                //   behind a closer passerby (burgundy coat, ~1.50..1.74 m) walking opposite,
                //   crosses a second time heading left, and passes behind a solid foreground stone
                //   pillar at x=0.30 (0.98 m) before re-emerging cleanly.
                let period = 5.2;
                let omega = tau / period;
                let phi = omega * t_s - 0.16;
                if !self.manual_position {
                    base_xy = [0.49 + 0.30 * phi.sin(), 0.35];
                }
                if !self.manual_distance {
                    let d1 = (2.52 + 0.24 * (phi + 0.35).cos()) * self.distance_scale;
                    base_dist = d1.clamp(1.80, 5.2);
                    radial_vel = -0.24 * omega * (phi + 0.35).sin() * self.distance_scale;
                }
                // Pure anti-phase opposite walker (burgundy coat, ~1.50..1.74 m): walks smoothly
                // in from past the right edge over the first 0.42 s (no mid-frame pop-in, and t=0
                // auto-AF always binds unambiguously to the central navy walker), then sweeps
                // `0.32..0.86` continuously — crossing briskly in opposite directions at x~0.56
                // twice per loop (well separated from the x=0.30 pillar) and grazing the pillar on
                // the left turnaround so tapping EITHER walker exercises crossover + occlusion!
                let entry_ease = if t_s < 0.42 {
                    let u = 1.0 - t_s / 0.42;
                    0.44 * u * u
                } else {
                    0.0
                };
                let x2 = 0.59 - 0.27 * phi.sin() + entry_ease;
                let y2 = 0.42;
                let d2 = ((1.62 - 0.12 * phi.cos()) * self.distance_scale).clamp(1.15, 3.6);
                let v2 = 0.12 * omega * phi.sin() * self.distance_scale;
                let x2_spawn_edge = (0.94_f64).max(PINHOLE_AXIS_X + 0.44 / fov_scale.max(0.65));
                if x2 <= x2_spawn_edge {
                    distractor_kin = Some(([x2, y2], d2, v2));
                }
                world_pole_half_w = 0.048;
                fixed_pole_d = Some(0.98);
            }
            SceneKind::ErraticSprintAndStop => {
                // Fast lateral zig-zag + abrupt depth sprints 4.20 m <-> 0.95 m + dead stops.
                let (sx, sy, sd, sv) = eval_sprint_and_stop(t_s);
                if !self.manual_position {
                    base_xy = [sx, sy];
                }
                if !self.manual_distance {
                    let scale = if self.batch_mode {
                        self.distance_scale.clamp(0.92, 1.12)
                    } else {
                        1.0
                    };
                    base_dist = (sd * scale).clamp(0.88, 6.0);
                    radial_vel = sv * scale;
                }
            }
            SceneKind::WalkBehindFence => {
                // Continuous lateral + depth walk (3.40 m <-> 1.50 m) behind fixed foreground
                // chain-link fence (0.96 m; branches at 1.16 m when optionally enabled).
                let period = 5.0;
                let omega = tau / period;
                let phi = omega * t_s;
                if !self.manual_position {
                    base_xy = [0.50 + 0.25 * phi.sin(), 0.41 + 0.015 * (2.0 * phi).sin()];
                }
                if !self.manual_distance {
                    let scale = if self.batch_mode {
                        self.distance_scale.clamp(0.90, 1.14)
                    } else {
                        1.0
                    };
                    base_dist = ((2.45 - 0.95 * phi.sin()) * scale).clamp(1.35, 4.6);
                    radial_vel = -0.95 * omega * phi.cos() * scale;
                }
                fixed_fence_d = Some(0.96);
                fixed_branch_d = Some(1.16);
            }
            SceneKind::DimCafeWalk => {
                // Low-light EV +0.5 lateral + depth walk (3.10 m <-> 1.45 m) with warm cafe bokeh.
                let period = 5.4;
                let omega = tau / period;
                let phi = omega * t_s;
                if !self.manual_position {
                    base_xy = [0.50 + 0.23 * phi.sin(), 0.38 + 0.016 * (2.0 * phi).sin()];
                }
                if !self.manual_distance {
                    let scale = if self.batch_mode {
                        self.distance_scale.clamp(0.88, 1.16)
                    } else {
                        1.0
                    };
                    base_dist = ((2.28 + 0.82 * phi.cos()) * scale).clamp(1.30, 4.5);
                    radial_vel = -0.82 * omega * phi.sin() * scale;
                }
            }
            _ => {}
        }

        // User-triggered whip-pan impulse (> 3.0 rad/s, steps to a new subject distance on completion).
        if self.whip_pan_until_ms > 0.0 {
            if t_ms <= self.whip_pan_until_ms {
                whip_pan = true;
                gyro[0] += 3.35;
                gyro[1] += 0.45;
            } else if !self.whip_pan_completed {
                self.whip_pan_completed = true;
                if !self.manual_distance {
                    self.subject_distance_m = if self.subject_distance_m < 2.9 {
                        3.85
                    } else {
                        1.85
                    };
                    base_dist = self.subject_distance_m * self.distance_scale;
                }
            }
        }

        // Exact pinhole-coupled user pan angular rate and handheld physiological micro-tremor:
        // `dx_norm = -(f / sw) * d_yaw`, `dy_norm = +(f / sh) * d_pitch` (matches `gr_af_vision`).
        let user_dpan_x = (self.pan_xy[0] - self.prev_pan_xy[0]) / dt_s;
        let user_dpan_y = (self.pan_xy[1] - self.prev_pan_xy[1]) / dt_s;
        self.prev_pan_xy = self.pan_xy;
        gyro[0] += (-user_dpan_x * fov_x).clamp(-4.5, 4.5);
        gyro[1] += (user_dpan_y * fov_y).clamp(-4.5, 4.5);
        if gyro[0].hypot(gyro[1]) > 2.35 {
            whip_pan = true;
        }

        let ph = (seed & 0xFFFF) as f64 * 0.001;
        let ts = t_ms * 1e-3;
        let tremor_amp = if ev <= 2.0 { 0.165 } else { 0.018 };
        // Analytical tremor angle `theta(t)` and exact angular rate `d(theta)/dt` so live-view image
        // displacement and IMU gyro remain physically coupled with zero uncoupled synthetic wobble.
        let omega_yaw = tremor_amp * (0.65 * (ts * 39.0 + ph).sin() + 0.35 * (ts * 67.0).cos());
        let omega_pitch = tremor_amp * (0.65 * (ts * 43.0 + ph).cos() + 0.35 * (ts * 71.0).sin());
        let theta_yaw = tremor_amp
            * (-0.65 / 39.0 * ((ts * 39.0 + ph).cos() - ph.cos())
                + 0.35 / 67.0 * (ts * 67.0).sin());
        let theta_pitch = tremor_amp
            * (0.65 / 43.0 * ((ts * 43.0 + ph).sin() - ph.sin())
                - 0.35 / 71.0 * ((ts * 71.0).cos() - 1.0));
        gyro[0] += omega_yaw;
        gyro[1] += omega_pitch;

        // Unified pinhole world-tangent pan `world_pan_xy`:
        // - `auto_pan` (camera angular reframe in `28 mm`-eq. tangent units) shifts sensor by `m * auto_pan = -(f/sw)*angle`;
        // - `self.pan_xy` (screen-normalized user drag) tracks pointer 1:1 with `gyro = -d(pan)*sw/f`;
        // - `theta_yaw/pitch` (angular hand tremor, rad) shifts sensor by `(-(f/sw)*theta_yaw, +(f/sh)*theta_pitch)`.
        let tremor_screen_x = -theta_yaw / fov_x;
        let tremor_screen_y = theta_pitch / fov_y;
        let world_pan_xy = [
            (auto_pan[0] + (self.pan_xy[0] + tremor_screen_x) / fov_scale).clamp(-1.20, 1.20),
            (auto_pan[1] + (self.pan_xy[1] + tremor_screen_y) / fov_scale).clamp(-1.00, 1.00),
        ];
        let total_pan = [
            (world_pan_xy[0] * fov_scale).clamp(-2.40, 2.40),
            (world_pan_xy[1] * fov_scale).clamp(-2.00, 2.00),
        ];

        // Foreground architectural pillar (`PillarAndCrowdCrossover`) or sweeping street pole,
        // projected through the active lens's exact pinhole magnification `fov_scale`.
        let mut pole_x = -4.0;
        let pole_half_w = world_pole_half_w * fov_scale;
        if self.obstacles.pole {
            let world_pole_x = if matches!(self.kind, SceneKind::PillarAndCrowdCrossover) {
                Some(0.30 + (self.pan_xy[0] / fov_scale + auto_pan[0]) * 1.06)
            } else {
                let local_ms = if self.batch_mode && !self.tracking_motion {
                    t_ms
                } else {
                    t_ms.rem_euclid(2_600.0)
                };
                let sweep_dur_ms = 420.0;
                let rel = (local_ms - self.pole_start_ms) / sweep_dur_ms;
                if (-0.35..=1.35).contains(&rel) {
                    let target_wx =
                        (base_xy[0] + self.pan_xy[0] / fov_scale + auto_pan[0]).clamp(0.1, 0.9);
                    Some((target_wx - 0.24) + rel * 0.48)
                } else {
                    None
                }
            };
            if let Some(wpx) = world_pole_x {
                pole_x = pinhole_proj_x(wpx, fov_scale);
            }
        }

        // Camera raise-to-eye gesture in first 120 ms (from 0.85 rad down to 0.0 rad level).
        let pitch_from_horizon_rad = if t_ms < 120.0 {
            0.85 * (1.0 - (t_ms / 120.0).clamp(0.0, 1.0))
        } else {
            0.02
        };

        let world_subj_xy = [base_xy[0] + world_pan_xy[0], base_xy[1] + world_pan_xy[1]];
        let subject_raw_xy = [
            pinhole_proj_x(world_subj_xy[0], fov_scale),
            pinhole_proj_y(world_subj_xy[1], fov_scale),
        ];
        let subj_xy = [
            subject_raw_xy[0].clamp(0.06, 0.94),
            subject_raw_xy[1].clamp(0.07, 0.90),
        ];

        // Apparent head scale scales physically with both subject distance `1/d` and lens pinhole
        // magnification `fov_scale = (focal_mm / sensor_w_mm) / (18.3 / 23.5)`.
        let has_portrait =
            !self.custom_source && !matches!(self.kind, SceneKind::FlatBlindsAndStripes);

        let (face_box, eye_box, torso_box) = if has_portrait {
            // For OuterCornerPhaseBlind (and deep outer-corner reframe), angle shoulders gently
            // inward so connected upper torso bridges into the inner phase-detect rectangle.
            let inward_shift = if (matches!(self.kind, SceneKind::OuterCornerPhaseBlind)
                || (matches!(self.kind, SceneKind::ReframeAndWhipPan)
                    && self.tracking_motion
                    && !(0.20..=0.80).contains(&world_subj_xy[0])))
                && !self.manual_position
            {
                if world_subj_xy[0] > 0.5 {
                    -0.095
                } else {
                    0.095
                }
            } else {
                0.0
            };
            build_portrait_boxes(world_subj_xy, base_dist, inward_shift, fov_scale)
        } else {
            // Keep target panel stationary in world coordinates; taps sample the tapped spot directly.
            let fb = clamp_box([
                subject_raw_xy[0] - 0.16 * fov_scale,
                subject_raw_xy[1] - 0.18 * fov_scale,
                subject_raw_xy[0] + 0.16 * fov_scale,
                subject_raw_xy[1] + 0.18 * fov_scale,
            ]);
            (fb, fb, fb)
        };

        let (
            distractor_present,
            distractor_raw_xy,
            distractor_xy,
            distractor_face_box,
            distractor_eye_box,
            distractor_torso_box,
            distractor_distance_m,
            distractor_radial_vel_m_s,
        ) = if let (true, Some((dxy_raw, dd, dv))) = (has_portrait, distractor_kin) {
            let world_dxy = [dxy_raw[0] + world_pan_xy[0], dxy_raw[1] + world_pan_xy[1]];
            let raw = [
                pinhole_proj_x(world_dxy[0], fov_scale),
                pinhole_proj_y(world_dxy[1], fov_scale),
            ];
            let dxy = [raw[0].clamp(0.06, 0.94), raw[1].clamp(0.08, 0.90)];
            let (dfb, deb, dtb) = build_portrait_boxes(world_dxy, dd, 0.0, fov_scale);
            (true, raw, dxy, dfb, deb, dtb, dd, dv)
        } else {
            (
                false, [0.0; 2], [0.0; 2], [0.0; 4], [0.0; 4], [0.0; 4], 0.0, 0.0,
            )
        };

        let subj_d = base_dist.clamp(0.14, 30.0);
        let eff_pole_d = fixed_pole_d.unwrap_or_else(|| (subj_d * 0.46).clamp(0.65, 1.20));
        let min_occ_frac = 1.0 - GT_VISIBLE_THRESH;
        let pole_occluding = self.obstacles.pole
            && eff_pole_d + 0.02 < subj_d
            && head_occluded_frac_by_pole(face_box, pole_x, pole_half_w) > min_occ_frac;
        let pole_occluding_distractor = self.obstacles.pole
            && distractor_present
            && eff_pole_d + 0.02 < distractor_distance_m
            && head_occluded_frac_by_pole(distractor_face_box, pole_x, pole_half_w) > min_occ_frac;
        let distractor_occluding_primary = distractor_present
            && distractor_distance_m + 0.02 < subj_d
            && head_occluded_frac_by_portrait(face_box, distractor_face_box, distractor_torso_box)
                > min_occ_frac;

        let unfocusable = ev <= -3.75
            || (!self.custom_source
                && matches!(self.kind, SceneKind::FlatBlindsAndStripes)
                && matches!(self.pattern, PatternVariant::FlatWall))
            || (self.custom_source && self.custom_stats.1 < 0.04);

        let fg_d = if matches!(self.kind, SceneKind::MacroToStreetJump) {
            0.54
        } else {
            (subj_d * 0.32).clamp(0.48, 0.78)
        };
        let tap_raw_xy = match self.tap_binding {
            TapTargetBinding::Auto => self.user_tap,
            TapTargetBinding::PrimarySubject([dx, dy]) => Some([
                subject_raw_xy[0] + dx * fov_scale,
                subject_raw_xy[1] + dy * fov_scale,
            ]),
            TapTargetBinding::SecondarySubject([dx, dy]) => {
                if distractor_present {
                    Some([
                        distractor_raw_xy[0] + dx * fov_scale,
                        distractor_raw_xy[1] + dy * fov_scale,
                    ])
                } else {
                    None
                }
            }
            TapTargetBinding::ForegroundPole([dx, wy]) => {
                let dpy = world_pan_xy[1] - self.tap_pan_origin[1];
                Some([pole_x + dx * fov_scale, pinhole_proj_y(wy + dpy, fov_scale)])
            }
            TapTargetBinding::WorldPoint([wx, wy]) => {
                let dpx = world_pan_xy[0] - self.tap_pan_origin[0];
                let dpy = world_pan_xy[1] - self.tap_pan_origin[1];
                Some([
                    pinhole_proj_x(wx + dpx, fov_scale),
                    pinhole_proj_y(wy + dpy, fov_scale),
                ])
            }
        };
        let tap_eval_xy = tap_raw_xy
            .map(|[rx, ry]| [rx.clamp(0.02, 0.98), ry.clamp(0.02, 0.98)])
            .or(self.user_tap);
        SceneFrame {
            kind: self.kind,
            pattern: self.pattern,
            custom_source: self.custom_source,
            timestamp_ms: t_ms,
            frame_dt_ms,
            ev,
            obstacles: self.obstacles,
            subject_xy: subj_xy,
            face_box,
            eye_box,
            torso_box,
            has_portrait,
            subject_distance_m: subj_d,
            shoulder_distance_m: subj_d + 0.09,
            foreground_distance_m: fg_d,
            midground_distance_m: (subj_d * 1.95).clamp(3.4, 6.2),
            subject_radial_vel_m_s: radial_vel,
            distractor_present,
            distractor_xy,
            distractor_face_box,
            distractor_eye_box,
            distractor_torso_box,
            distractor_distance_m,
            distractor_radial_vel_m_s,
            distractor_occluding_primary,
            bg_distance_m: self.kind.default_bg_distance_m().max(subj_d + 2.5),
            fence_distance_m: fixed_fence_d.unwrap_or_else(|| (subj_d * 0.52).clamp(0.55, 1.45)),
            branch_distance_m: fixed_branch_d.unwrap_or_else(|| (subj_d * 0.60).clamp(0.65, 1.65)),
            // Glasses frame sits ~7–14 cm forward in effective optical plane (rim + temple edge).
            glasses_distance_m: (subj_d - 0.18).max(0.14),
            glare_distance_m: (subj_d * 0.48).clamp(0.50, 1.35),
            pole_distance_m: eff_pole_d,
            pole_x,
            pole_half_w,
            pole_occluding,
            pole_occluding_distractor,
            pan_xy: total_pan,
            world_pan_xy,
            fov_scale,
            gyro_rad_s: gyro,
            whip_pan_active: whip_pan,
            pitch_from_horizon_rad,
            unfocusable,
            user_tap: self.user_tap,
            tap_seq: self.tap_seq,
            tap_binding: self.tap_binding,
            tap_eval_xy,
            tap_raw_xy,
            subject_raw_xy,
            distractor_raw_xy,
            custom_hv_ratio: self.custom_stats.0,
            custom_contrast: self.custom_stats.1,
            custom_periodic: self.custom_stats.2,
            custom_clipped: self.custom_stats.3,
            obstacle_phase: self.obstacle_phase,
        }
    }
}

fn clamp_box(b: [f64; 4]) -> [f64; 4] {
    let x0 = b[0].clamp(0.01, 0.96);
    let y0 = b[1].clamp(0.01, 0.96);
    let x1 = b[2].clamp(x0 + 0.025, 0.99);
    let y1 = b[3].clamp(y0 + 0.025, 0.99);
    [x0, y0, x1, y1]
}
