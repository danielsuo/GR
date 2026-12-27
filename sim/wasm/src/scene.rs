//! Interactive 8-scenario real-world video world + optional 100%-local custom photo/webcam source.
//!
//! Produces identical per-frame stimulus for System A and System B:
//! - Deterministic `128×96` RGB live-view pixel buffer fed directly into `gr-af-vision`'s
//!   `SubjectTracker` + `ClassicalMaskBackend` (and optional `PersonHead-Nano` / `MaskEmbedHead`).
//! - Physical multi-plane scene layers (subject eye/face/torso, street/bar/blind background,
//!   individually toggleable foreground glasses/chain-link fence/branches/window glare, sweeping
//!   passing pole, and ego-motion gyro rotation + whip-pan) used strictly inside the forward
//!   optics plant and never exposed to causal controllers.

/// Live-view width matching `gr-af-vision` (`128 px`).
pub const LV_WIDTH: usize = 128;
/// Live-view height matching `gr-af-vision` (`96 px`).
pub const LV_HEIGHT: usize = 96;
/// Packed RGB24 byte length (`128 * 96 * 3 = 36,864 B`).
pub const LV_RGB_BYTES: usize = LV_WIDTH * LV_HEIGHT * 3;

/// The 8 built-in real-world autofocus scenarios.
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
    /// 5. Walking subject approaching camera with a passing street-pole occlusion.
    WalkingAndPoleOcclusion = 4,
    /// 6. Focus-and-reframe pan followed by an optional high-rate gyro whip-pan to a new subject.
    ReframeAndWhipPan = 5,
    /// 7. Dim bar & night street with handheld micro-tremor and bright background neon.
    DimBarAndNight = 6,
    /// 8. Horizontal window blinds, repeating architectural stripes, and low-texture flat wall.
    FlatBlindsAndStripes = 7,
}

impl SceneKind {
    pub const ALL: [Self; 8] = [
        Self::DaylightStreetPortrait,
        Self::MacroToStreetJump,
        Self::OuterCornerPhaseBlind,
        Self::ClutterAndObstacles,
        Self::WalkingAndPoleOcclusion,
        Self::ReframeAndWhipPan,
        Self::DimBarAndNight,
        Self::FlatBlindsAndStripes,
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
            _ => Self::DaylightStreetPortrait,
        }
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
            Self::WalkingAndPoleOcclusion => ObstacleFlags {
                glasses: false,
                fence: false,
                branches: false,
                glare: false,
                pole: true,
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
        }
    }

    pub const fn default_subject_xy(self) -> [f64; 2] {
        match self {
            Self::OuterCornerPhaseBlind => [0.85, 0.115],
            Self::ReframeAndWhipPan => [0.50, 0.38],
            Self::FlatBlindsAndStripes => [0.50, 0.46],
            _ => [0.50, 0.37],
        }
    }

    pub const fn default_bg_distance_m(self) -> f64 {
        match self {
            Self::DimBarAndNight => 8.5,
            Self::FlatBlindsAndStripes => 11.0,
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
    /// Camera pan offset `[pan_x, pan_y]` (normalized frame shift) and rotation rates `[yaw, pitch]` (`rad/s`).
    pub pan_xy: [f64; 2],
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
    /// Post-hoc evaluation coordinate for an active tap (follows a tapped subject across motion /
    /// reframe or follows a tapped world object across camera pan; never read by controllers).
    tap_eval_xy: Option<[f64; 2]>,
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

    /// Near-foreground café table & ceramic cup (`[x0, y0, x1, y1]`, `~0.55–0.68 m`), mirrored
    /// identically by the high-resolution viewfinder renderer in `web/af-lab/lab.js`.
    pub fn foreground_rect(&self) -> Option<[f64; 4]> {
        if self.custom_source || matches!(self.kind, SceneKind::FlatBlindsAndStripes) {
            return None;
        }
        let px = self.pan_xy[0] * 1.15;
        let py = self.pan_xy[1] * 1.15;
        let base = if matches!(self.kind, SceneKind::MacroToStreetJump) {
            [0.05, 0.72, 0.28, 0.99]
        } else {
            [0.04, 0.78, 0.25, 0.99]
        };
        Some([base[0] + px, base[1] + py, base[2] + px, base[3] + py])
    }

    /// Midground café storefront & awning (`[x0, y0, x1, y1]`, `~3.4–4.6 m`), mirrored
    /// identically by the high-resolution viewfinder renderer in `web/af-lab/lab.js`.
    pub fn midground_rect(&self) -> Option<[f64; 4]> {
        if self.custom_source || matches!(self.kind, SceneKind::FlatBlindsAndStripes) {
            return None;
        }
        let px = self.pan_xy[0] * 0.88;
        let py = self.pan_xy[1] * 0.88;
        let base = match self.kind {
            SceneKind::OuterCornerPhaseBlind => [0.10, 0.42, 0.38, 0.84],
            SceneKind::DimBarAndNight => [0.06, 0.44, 0.32, 0.86],
            _ => [0.70, 0.40, 0.97, 0.84],
        };
        Some([base[0] + px, base[1] + py, base[2] + px, base[3] + py])
    }

    /// Backlit evening signboard (`[x0, y0, x1, y1]`) in `DimBarAndNight`, mirrored in `lab.js`.
    pub fn neon_rect(&self) -> Option<[f64; 4]> {
        if self.custom_source || !matches!(self.kind, SceneKind::DimBarAndNight) {
            return None;
        }
        let px = self.pan_xy[0] * 0.80;
        let py = self.pan_xy[1] * 0.80;
        Some([0.68 + px, 0.16 + py, 0.86 + px, 0.30 + py])
    }

    /// Returns the active evaluation target `([nx, ny], SurfacePoint, unfocusable_target)` —
    /// evaluating strictly against the **tapped world plane** when a user tap is active, or the
    /// primary subject plane in automatic AF. Used strictly for post-hoc telemetry/sharpness.
    pub fn eval_target(&self) -> ([f64; 2], SurfacePoint, bool) {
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
            // 1. Passing vertical street pole (closest opaque occluder).
            if self.obstacles.pole && (x - self.pole_x).abs() <= self.pole_half_w {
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
            if self.obstacles.fence {
                let u = (x - self.pan_xy[0] * 0.45) * 14.0
                    + (y - self.pan_xy[1] * 0.45) * 11.0
                    + self.obstacle_phase;
                let v = (x - self.pan_xy[0] * 0.45) * 14.0 - (y - self.pan_xy[1] * 0.45) * 11.0
                    + self.obstacle_phase * 0.7;
                let du = (u - u.round()).abs();
                let dv = (v - v.round()).abs();
                if du < 0.095 || dv < 0.095 {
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
            }

            // 3. Foreground overhanging branches (diagonal woody twigs).
            if self.obstacles.branches {
                let bx = x - self.pan_xy[0] * 0.35;
                let by = y - self.pan_xy[1] * 0.35;
                let twig1 = (by
                    - (0.24 + 0.34 * bx + 0.025 * (bx * 19.0 + self.obstacle_phase).sin()))
                .abs();
                let twig2 = (by - (0.56 - 0.38 * bx + 0.02 * (bx * 23.0).cos())).abs();
                if (twig1 < 0.022 && bx > 0.12 && bx < 0.88)
                    || (twig2 < 0.019 && bx > 0.18 && bx < 0.82)
                {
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
            }

            // 4. Window reflection / specular glare ribbon.
            if self.obstacles.glare {
                let band = (x * 0.85 + y * 0.55 - 0.64 - 0.04 * self.obstacle_phase.sin()).abs();
                if band < 0.036 && y > 0.16 && y < 0.76 {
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
            if in_rect(x, y, fg) && !self.is_on_subject(x, y) {
                return SurfacePoint {
                    layer: SurfaceLayer::Foreground,
                    distance_m: self.foreground_distance_m,
                    contrast: 1.38,
                    hv_ratio: 0.70,
                    periodic_alias: 0.0,
                    alias_offset_um: 0.0,
                    clipped: 0.0,
                    luma: if matches!(self.kind, SceneKind::DimBarAndNight) {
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

        // 6b. Primary portrait subject (head/eye + connected neck & torso).
        if self.is_on_subject(x, y) {
            let in_eye = in_rect(x, y, self.eye_box);
            let in_face = in_rect(x, y, self.face_box);
            // Iris & face sit on primary subject plane; outer shoulders sit slightly deeper so wide
            // apertures like 50 mm f/1.4 separate eye from shoulder.
            let d = if in_eye || in_face {
                self.subject_distance_m
            } else if (x - self.subject_xy[0]).abs() > 0.11 {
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
                luma: if matches!(self.kind, SceneKind::DimBarAndNight) {
                    0.30
                } else {
                    0.56
                },
            };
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
                    luma: if matches!(self.kind, SceneKind::DimBarAndNight) {
                        0.28
                    } else {
                        0.50
                    },
                };
            }
        }

        // 8. Distant architectural facade & sky plane (plus backlit night signboard in Scene 7).
        let is_neon = self.neon_rect().is_some_and(|nr| in_rect(x, y, nr));
        let bx = x - self.pan_xy[0] * 0.80;
        let by = y - self.pan_xy[1] * 0.80;
        let open_sky = !is_neon && (0.35..0.67).contains(&bx) && by < 0.21;
        let night = ev_night_blend(self.ev);
        SurfacePoint {
            layer: SurfaceLayer::Background,
            distance_m: self.bg_distance_m,
            contrast: if is_neon {
                2.05
            } else if open_sky {
                0.006
            } else {
                1.25
            },
            hv_ratio: 0.68,
            periodic_alias: 0.0,
            alias_offset_um: 0.0,
            clipped: if is_neon { 0.68 } else { 0.0 },
            luma: if is_neon {
                0.92
            } else if open_sky {
                (0.68 * (1.0 - night) + 0.10 * night).clamp(0.08, 0.82)
            } else {
                (0.46 * (1.0 - night) + 0.14 * night).clamp(0.10, 0.72)
            },
        }
    }

    pub fn is_on_subject(&self, x: f64, y: f64) -> bool {
        if self.custom_source || matches!(self.kind, SceneKind::FlatBlindsAndStripes) {
            return in_rect(x, y, self.face_box);
        }
        // Elliptical head + grounded neck bridge + rounded-shoulder torso (never detached).
        let [fx0, fy0, fx1, fy1] = self.face_box;
        let fcx = 0.5 * (fx0 + fx1);
        let fcy = 0.5 * (fy0 + fy1);
        let frx = (0.5 * (fx1 - fx0)).max(0.01);
        let fry = (0.5 * (fy1 - fy0)).max(0.01);
        let head_d2 = ((x - fcx) / frx).powi(2) + ((y - fcy) / fry).powi(2);
        if head_d2 <= 1.0 {
            return true;
        }
        let [tx0, ty0, tx1, ty1] = self.torso_box;
        let tcx = 0.5 * (tx0 + tx1);
        // Neck seamlessly joins chin to collar center even when shoulders angle inward (Scene 3).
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
        // Scene 8: full-frame architectural horizontal blinds, vertical louver stripes, or flat wall.
        if matches!(self.kind, SceneKind::FlatBlindsAndStripes) {
            let wx = nx - self.pan_xy[0];
            let wy = ny - self.pan_xy[1];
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
            if in_rect(nx, ny, fg) && !self.is_on_subject(nx, ny) {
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

        // Primary portrait subject (hair, brows, eyes with catchlight, skin, neck, terracotta coat).
        // Evening street/bar scenes keep gentle practical key-light on the portrait while still
        // scaling monotonically across every 0.5-EV step.
        let subj_gain = (ev_gain + 0.12 * night).clamp(0.24, 1.12);
        if self.has_portrait {
            let [fx0, fy0, fx1, fy1] = self.face_box;
            let fw = (fx1 - fx0).max(0.01);
            let fh = (fy1 - fy0).max(0.01);
            let u = (nx - fx0) / fw;
            let v = (ny - fy0) / fh;
            let head_d2 = ((u - 0.5) / 0.5).powi(2) + ((v - 0.5) / 0.5).powi(2);
            if head_d2 <= 1.0 {
                if v < 0.24 || (v < 0.42 && !(0.14..=0.86).contains(&u)) {
                    return [
                        scale_u8(44, subj_gain),
                        scale_u8(34, subj_gain),
                        scale_u8(28, subj_gain),
                    ];
                }
                if (0.33..0.38).contains(&v)
                    && ((0.22..0.42).contains(&u) || (0.58..0.78).contains(&u))
                {
                    return [
                        scale_u8(52, subj_gain),
                        scale_u8(38, subj_gain),
                        scale_u8(30, subj_gain),
                    ];
                }
                for ecx in [0.33_f64, 0.67_f64] {
                    let edx = (u - ecx) / 0.105;
                    let edy = (v - 0.45) / 0.068;
                    if edx * edx + edy * edy <= 1.0 {
                        let ir = ((u - ecx) / 0.055).powi(2) + ((v - 0.45) / 0.055).powi(2);
                        if ir <= 1.0 {
                            if u > ecx + 0.01 && v < 0.445 {
                                return [242, 242, 245];
                            }
                            return [
                                scale_u8(24, subj_gain),
                                scale_u8(22, subj_gain),
                                scale_u8(20, subj_gain),
                            ];
                        }
                        return [
                            scale_u8(232, subj_gain),
                            scale_u8(230, subj_gain),
                            scale_u8(226, subj_gain),
                        ];
                    }
                }
                if (0.74..0.80).contains(&v) && (0.38..0.62).contains(&u) {
                    return [
                        scale_u8(172, subj_gain),
                        scale_u8(102, subj_gain),
                        scale_u8(94, subj_gain),
                    ];
                }
                let shade = (1.0 - 0.14 * (u - 0.5).abs() - 0.08 * (v - 0.5).abs()).clamp(0.8, 1.0);
                return [
                    scale_u8((216.0 * shade) as u8, subj_gain),
                    scale_u8((166.0 * shade) as u8, subj_gain),
                    scale_u8((132.0 * shade) as u8, subj_gain),
                ];
            }
            if self.is_on_subject(nx, ny) {
                let [_, ty0, _, _] = self.torso_box;
                // Grounded neck directly under chin (shaded softly below jawline).
                if ny < ty0 + 0.014 && (nx - 0.5 * (fx0 + fx1)).abs() <= fw * 0.17 {
                    return [
                        scale_u8(178, ev_gain),
                        scale_u8(136, ev_gain),
                        scale_u8(108, ev_gain),
                    ];
                }
                // Warm tan wool collar right under the chin (`rel_y < 0.29`, keeps small distant
                // 3.4 m street heads solidly above classical detection threshold) over a deep
                // navy-charcoal wool coat (`R < G < B`, zero skin-chroma spillover onto the torso
                // so face boxes frame only the head/face cleanly; matched 1:1 in lab.js).
                let coat_gain = (ev_gain * (1.0 - 0.30 * night)).clamp(0.11, 1.08);
                let weave = ((nx * 90.0).sin() * 6.0 + (ny * 70.0).cos() * 5.0) as i32;
                let (rc, gc, bc) =
                    if ny < ty0 + 0.036 && (nx - 0.5 * (fx0 + fx1)).abs() <= fw * 0.42 {
                        (148, 108, 82)
                    } else {
                        (48, 60, 78)
                    };
                let r_coat = lerp_u8((rc + weave).clamp(16, 228) as u8, 44, night * 0.50);
                let g_coat = lerp_u8((gc + weave).clamp(16, 228) as u8, 56, night * 0.50);
                let b_coat = lerp_u8((bc + weave).clamp(18, 228) as u8, 74, night * 0.50);
                return [
                    scale_u8(r_coat, coat_gain),
                    scale_u8(g_coat, coat_gain),
                    scale_u8(b_coat, coat_gain),
                ];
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

        // Backlit evening signboard in Scene 7 (exact neon_rect shared with sample_point & lab.js).
        if let Some(nr) = self.neon_rect() {
            if in_rect(nx, ny, nr) {
                let u = ((nx - nr[0]) / (nr[2] - nr[0]).max(0.01)).clamp(0.0, 1.0);
                let v = ((ny - nr[1]) / (nr[3] - nr[1]).max(0.01)).clamp(0.0, 1.0);
                let border = !(0.08..=0.92).contains(&u) || !(0.12..=0.88).contains(&v);
                return if border {
                    [168, 232, 252]
                } else {
                    [68, 164, 232]
                };
            }
        }

        // Distant architectural street facade, sky gradient, and stone pavement (shared w/ lab.js).
        let bx = nx - self.pan_xy[0] * 0.80;
        let by = ny - self.pan_xy[1] * 0.80;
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
            let joint = ((bx * 12.0).fract() < 0.06) || ((by * 18.0).fract() < 0.08);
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
    tap_subject_delta: Option<[f64; 2]>,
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
            tap_subject_delta: None,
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
        self.tap_subject_delta = None;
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
            self.tap_subject_delta = None;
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
        self.tap_subject_delta = None;
        self.tap_pan_origin = self.pan_xy;
        self.tap_seq = self.tap_seq.wrapping_add(1);
        if self.custom_source {
            self.recompute_custom_stats();
        }
    }

    /// Sets a manual touch-AF target against `frame`, recording whether the tapped surface lies on
    /// the portrait subject (for post-hoc `eval_target()` scoring across walk/reframe motion).
    pub fn set_tap_on_frame(&mut self, xy: [f64; 2], frame: &SceneFrame) {
        let clamped = [xy[0].clamp(0.03, 0.97), xy[1].clamp(0.03, 0.97)];
        self.user_tap = Some(clamped);
        self.tap_pan_origin = frame.pan_xy;
        self.tap_subject_delta = if !frame.custom_source
            && frame.has_portrait
            && frame.is_on_subject(clamped[0], clamped[1])
        {
            Some([
                clamped[0] - frame.subject_xy[0],
                clamped[1] - frame.subject_xy[1],
            ])
        } else {
            None
        };
        self.tap_seq = self.tap_seq.wrapping_add(1);
        if self.custom_source {
            self.recompute_custom_stats();
        }
    }

    /// Snapshots and restores active tap binding across `lab_refocus` shared-start replays.
    pub fn save_tap_binding(&self) -> (Option<[f64; 2]>, Option<[f64; 2]>, [f64; 2]) {
        (self.user_tap, self.tap_subject_delta, self.tap_pan_origin)
    }

    pub fn restore_tap_binding(&mut self, saved: (Option<[f64; 2]>, Option<[f64; 2]>, [f64; 2])) {
        self.user_tap = saved.0;
        self.tap_subject_delta = saved.1;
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

    pub fn set_subject_xy(&mut self, nx: f64, ny: f64) {
        if nx.is_finite() && ny.is_finite() {
            self.subject_xy = [nx.clamp(0.06, 0.94), ny.clamp(0.07, 0.90)];
            self.manual_position = true;
        }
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

    /// Evaluates the exact world state at `t_ms` using default 28 mm-eq. APS-C FOV scaling.
    pub fn evaluate(&mut self, t_ms: f64, frame_dt_ms: f64, seed: u64) -> SceneFrame {
        self.evaluate_with_fov(t_ms, frame_dt_ms, seed, [23.5 / 18.3, 15.6 / 18.3])
    }

    /// Evaluates the exact world state at `t_ms` with physical pinhole `[sw / f, sh / f]` gyro
    /// coupling (deterministic, zero side effects on photon-noise RNG).
    pub fn evaluate_with_fov(
        &mut self,
        t_ms: f64,
        frame_dt_ms: f64,
        seed: u64,
        fov_sw_sh_over_f: [f64; 2],
    ) -> SceneFrame {
        let dt_s = (frame_dt_ms.clamp(1.0, 200.0)) * 1e-3;
        let fov_x = if fov_sw_sh_over_f[0].is_finite() {
            fov_sw_sh_over_f[0].clamp(0.15, 4.0)
        } else {
            1.28
        };
        let fov_y = if fov_sw_sh_over_f[1].is_finite() {
            fov_sw_sh_over_f[1].clamp(0.15, 4.0)
        } else {
            0.85
        };
        let ev = self.effective_ev();
        let mut base_dist = self.subject_distance_m * self.distance_scale;
        let mut radial_vel = 0.0;
        let mut auto_pan = [0.0, 0.0];
        let mut gyro = [0.0, 0.0];
        let mut pole_x = -1.0;
        let pole_half_w = 0.068;
        let mut whip_pan = false;

        // Dynamic scene kinematics.
        match self.kind {
            SceneKind::WalkingAndPoleOcclusion if !self.manual_distance => {
                // Steady walking approach from ~3.4 m down to ~1.15 m (loops smoothly in live mode).
                let cycle_s = if self.batch_mode {
                    (t_ms * 1e-3).clamp(0.0, 2.1)
                } else {
                    let period = 2.6;
                    let phase = (t_ms * 1e-3).rem_euclid(period);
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
            SceneKind::ReframeAndWhipPan => {
                // Controlled focus-and-reframe pan between 260 ms and 780 ms moving the locked
                // subject smoothly from center into the outer-right third (cosine geometry shift).
                let reframe_t = ((t_ms - 260.0) / 520.0).clamp(0.0, 1.0);
                let smooth = reframe_t * reframe_t * (3.0 - 2.0 * reframe_t);
                auto_pan[0] = 0.30 * smooth;
                if (260.0..=780.0).contains(&t_ms) {
                    let d_smooth = 6.0 * reframe_t * (1.0 - reframe_t) / 0.52;
                    gyro[0] -= 0.30 * d_smooth * fov_x;
                }
                // Apply real perspective cosine distance factor on reframe.
                let theta = auto_pan[0] * 0.62;
                base_dist /= theta.cos().max(0.75);
            }
            _ => {}
        }

        // Passing pole sweep (active whenever `obstacles.pole` is enabled).
        if self.obstacles.pole {
            let local_ms = if self.batch_mode {
                t_ms
            } else {
                t_ms.rem_euclid(2_600.0)
            };
            let sweep_dur_ms = 420.0;
            let rel = (local_ms - self.pole_start_ms) / sweep_dur_ms;
            if (-0.35..=1.35).contains(&rel) {
                let target_x = (self.subject_xy[0] + self.pan_xy[0] + auto_pan[0]).clamp(0.1, 0.9);
                pole_x = (target_x - 0.24) + rel * 0.48;
            }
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

        let total_pan = [
            (self.pan_xy[0] + auto_pan[0] - theta_yaw / fov_x).clamp(-0.44, 0.44),
            (self.pan_xy[1] + auto_pan[1] + theta_pitch / fov_y).clamp(-0.36, 0.36),
        ];

        // Camera raise-to-eye gesture in first 120 ms (from 0.85 rad down to 0.0 rad level).
        let pitch_from_horizon_rad = if t_ms < 120.0 {
            0.85 * (1.0 - (t_ms / 120.0).clamp(0.0, 1.0))
        } else {
            0.02
        };

        let subj_xy = [
            (self.subject_xy[0] + total_pan[0]).clamp(0.06, 0.94),
            (self.subject_xy[1] + total_pan[1]).clamp(0.07, 0.90),
        ];

        // Apparent head scale scales physically with subject distance (pinhole perspective).
        let scale = (2.10 / base_dist.clamp(0.65, 8.0)).clamp(0.45, 1.65);
        let has_portrait =
            !self.custom_source && !matches!(self.kind, SceneKind::FlatBlindsAndStripes);

        let (face_box, eye_box, torso_box) = if has_portrait {
            let hw = 0.075 * scale;
            let hh = 0.112 * scale;
            let fb = clamp_box([
                subj_xy[0] - hw,
                subj_xy[1] - hh,
                subj_xy[0] + hw,
                subj_xy[1] + hh,
            ]);
            let ex = fb[0] + 0.33 * (fb[2] - fb[0]);
            let ey = fb[1] + 0.45 * (fb[3] - fb[1]);
            let eb = clamp_box([
                ex - 0.024 * scale,
                ey - 0.020 * scale,
                ex + 0.024 * scale,
                ey + 0.020 * scale,
            ]);
            // For OuterCornerPhaseBlind, angle shoulders gently inward so connected upper torso
            // bridges into the inner phase-detect rectangle (real cross-zone inner-phase link!).
            let inward_shift =
                if matches!(self.kind, SceneKind::OuterCornerPhaseBlind) && !self.manual_position {
                    if subj_xy[0] > 0.5 {
                        -0.095
                    } else {
                        0.095
                    }
                } else {
                    0.0
                };
            let tcx = (subj_xy[0] + inward_shift).clamp(0.10, 0.90);
            let tb = clamp_box([
                tcx - 0.155 * scale,
                (fb[3] - 0.01).clamp(0.05, 0.92),
                tcx + 0.155 * scale,
                (fb[3] + 0.34 * scale).clamp(0.12, 0.98),
            ]);
            (fb, eb, tb)
        } else {
            // Keep target panel stationary in world coordinates; taps sample the tapped spot directly.
            let fb = clamp_box([
                subj_xy[0] - 0.16,
                subj_xy[1] - 0.18,
                subj_xy[0] + 0.16,
                subj_xy[1] + 0.18,
            ]);
            (fb, fb, fb)
        };

        let pole_occluding = self.obstacles.pole && {
            let overlap_x0 = face_box[0].max(pole_x - pole_half_w);
            let overlap_x1 = face_box[2].min(pole_x + pole_half_w);
            let overlap = (overlap_x1 - overlap_x0).max(0.0);
            overlap >= 0.52 * (face_box[2] - face_box[0]).max(0.01)
        };

        let unfocusable = ev <= -3.75
            || (!self.custom_source
                && matches!(self.kind, SceneKind::FlatBlindsAndStripes)
                && matches!(self.pattern, PatternVariant::FlatWall))
            || (self.custom_source && self.custom_stats.1 < 0.04);

        let subj_d = base_dist.clamp(0.14, 30.0);
        let fg_d = if matches!(self.kind, SceneKind::MacroToStreetJump) {
            0.54
        } else {
            (subj_d * 0.32).clamp(0.48, 0.78)
        };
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
            bg_distance_m: self.kind.default_bg_distance_m().max(subj_d + 2.5),
            fence_distance_m: (subj_d * 0.52).clamp(0.55, 1.45),
            branch_distance_m: (subj_d * 0.60).clamp(0.65, 1.65),
            // Glasses frame sits ~7–14 cm forward in effective optical plane (rim + temple edge).
            glasses_distance_m: (subj_d - 0.18).max(0.14),
            glare_distance_m: (subj_d * 0.48).clamp(0.50, 1.35),
            pole_distance_m: (subj_d * 0.46).clamp(0.65, 1.20),
            pole_x,
            pole_half_w,
            pole_occluding,
            pan_xy: total_pan,
            gyro_rad_s: gyro,
            whip_pan_active: whip_pan,
            pitch_from_horizon_rad,
            unfocusable,
            user_tap: self.user_tap,
            tap_seq: self.tap_seq,
            tap_eval_xy: self.user_tap.map(|[tx, ty]| {
                if let Some([dx, dy]) = self.tap_subject_delta {
                    [
                        (subj_xy[0] + dx).clamp(0.02, 0.98),
                        (subj_xy[1] + dy).clamp(0.02, 0.98),
                    ]
                } else {
                    let dpx = total_pan[0] - self.tap_pan_origin[0];
                    let dpy = total_pan[1] - self.tap_pan_origin[1];
                    [(tx + dpx).clamp(0.02, 0.98), (ty + dpy).clamp(0.02, 0.98)]
                }
            }),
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
