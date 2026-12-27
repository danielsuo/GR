//! Camera-agnostic, `#![no_std]`, zero-heap Stage-2 **Subject / Eye / Obstacle
//! Mask & Sticky ID Tracker** (`af/vision::tracker`).
//!
//! Owns Stage 2 of the cooperative end-to-end autofocus pipeline — deciding
//! *what* to focus on and *which exact pixels/sub-tiles* carry clean target
//! signal vs. foreground/background clutter:
//!
//! 1. **Hierarchical target cascade & generic tap tracking:** nearest
//!    `Eye -> Face -> Head -> Person` (with sticky left/right eye hysteresis,
//!    fusing existing `PersonHead-Nano` `q7x8` detections and pluggable
//!    [`MaskTrackBackend`] heads) plus [`TapRequest`] touch/half-press-box
//!    tracking on arbitrary generic objects.
//! 2. **Dual fine soft masks & cross-zone inner-phase bridge:** `16×16` ROI
//!    [`SubjectMaskGrid`] (`subject_weight` + `obstacle_ignore` rejecting
//!    glasses rims, periodic fence bars/branches, background border bleed, and
//!    intruding occluders), exact area-weighted `R×C <= 16×16` hardware ISP
//!    [`TileMaskProjection`], and up to `K = 4` verified same-subject inner-PDAF
//!    anchors ([`CrossZoneLink`]) when the primary target sits in a phase-blind
//!    outer zone (returning `0` links across strong foreground/background edges).
//! 3. **Sticky gyro-compensated 2D ID tracker & explicit occlusion coasting:**
//!    [`TrackState`] (`Searching`, `Locked`, `CoastingOccluded`, `Reframed`,
//!    `Lost`), fixed-point 2D box+scale Kalman filter + exact perspective
//!    pinhole [`GyroSample`] ego-motion prediction (separating controlled
//!    focus-and-reframe from fast whip-pan resets), L2-normalized `32`-D `Q7`
//!    cosine re-ID, and frozen-template `CoastingOccluded` across configurable
//!    `max_coast_ms` (~`500 ms`) with exact same-`track_id` re-acquisition.
//! 4. **Calibrated pinhole apparent-size coarse distance backup:**
//!    [`SizeDistancePrior`] (`z_est_um`, heavy-tailed `sigma_um` &
//!    `log_sigma_q12`, `confidence_q16`) across any `(focal_length_mm, sensor_mm)`
//!    with widened uncertainty on turned/partial crops and automatic suppression
//!    on unknown-scale unanchored generic tap targets.
//! 5. **Pluggable signed-`s8` (`zp = 0`) NEON [`MaskEmbedHead`] & zero-blob
//!    `< 1.5 ms` [`ClassicalMaskBackend`]:** fail-closed CRC-32 `GRMK v1` INT8
//!    execution contract (`<= 5 MiB` SRAM) backed by `afnn::kernels` ARMv7 NEON,
//!    out-of-the-box classical+`PersonHead` reference backend, exact
//!    [`TrackerCost`] telemetry, and `10–15 Hz` event-gated scheduling with
//!    `< 0.05 ms` gyro-propagated `60–120 Hz` intermediate frames.

#![forbid(unsafe_code)]

mod distance;
mod engine;
mod kalman;
mod mask_head;
mod types;

pub use distance::{
    estimate_size_distance_prior, PhaseScaleAnchor, SizePriorInput, MAX_SIZE_PRIOR_Z_UM,
    MIN_SIZE_PRIOR_Z_UM,
};
pub use engine::SubjectTracker;
pub use kalman::{
    compute_ray_pair, point_to_ray_tan_q16, predict_gyro_shift_q16, KalmanBox2D, KalmanPrediction,
    RayPairMetrics, WhipPanDetector,
};
#[cfg(feature = "alloc")]
pub use mask_head::OwnedMaskEmbedHead;
pub use mask_head::{
    refine_roi_classical, write_grmk_header_and_crc, BackendWork, ClassicalMaskBackend,
    MaskEmbedHead, MaskEmbedOutput, MaskEmbedSpec, MaskTrackBackend, MASK_HEAD_FLAG_MOE,
    MASK_HEAD_FLAG_RESIDUAL, MASK_HEAD_HEADER_BYTES, MASK_HEAD_MAGIC, MASK_HEAD_MAX_BLOCKS,
    MASK_HEAD_MAX_CHANNELS, MASK_HEAD_MAX_EXPERTS, MASK_HEAD_OUT_CH, MASK_HEAD_ROI_SIDE,
    MASK_HEAD_STEM_CIN, MASK_HEAD_VERSION,
};
pub use types::{
    candidates_from_decode, combine_subject_obstacle_q8, cosine_similarity_q7_q15,
    l2_normalize_to_q7, link_candidate_hierarchy, norm_f64_to_q16, q16_to_f32, q16_to_norm_f64,
    AppearanceTemplate, CrossZoneAnchor, CrossZoneKind, CrossZoneLink, EyeKeypoint, EyeSide,
    FrameView, GyroSample, MaskSample, PixelFormat, PointQ16, RectQ16, SizeAnchorSource,
    SizeDistancePrior, SubjectCandidate, SubjectMaskGrid, TapRegime, TapRequest, TargetKind,
    TileMaskProjection, TrackState, TrackerConfig, TrackerCost, TrackerError, TrackerOptics,
    TrackerOutput, EMBED_DIM, MASK_CELLS, MASK_HEAD_COMPACT_SRAM_BYTES, MASK_HEAD_MAX_SRAM_BYTES,
    MASK_SIDE, MAX_CANDIDATES, MAX_CROSS_ZONE_ANCHORS, MAX_TILE_CELLS, MAX_TILE_SIDE, Q15_MAX,
    Q15_UNIT, Q16_HALF, Q16_ONE,
};
