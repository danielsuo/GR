//! Sticky multi-frame Stage-2 subject/eye/obstacle tracker state machine
//! ([`SubjectTracker`]): hierarchical `Eye -> Face -> Head -> Person` cascade
//! with sticky left/right eye hysteresis, generic tap/box tracking, fixed-point
//! Kalman + pinhole gyro ego-motion compensation, explicit `CoastingOccluded`
//! template freezing & same-ID re-acquisition, whip-pan flushing, geodesic/torso
//! [`CrossZoneLink`] inner-phase bridging, pinhole [`SizeDistancePrior`], and
//! `10–15 Hz` event-gated scheduling with `< 0.05 ms` gyro inter-frames.

use super::distance::{estimate_size_distance_prior, PhaseScaleAnchor, SizePriorInput};
use super::kalman::{compute_ray_pair, predict_gyro_shift_q16, KalmanBox2D, WhipPanDetector};
use super::mask_head::{
    assess_tap_landmark, refine_landmark_anchored, ycbcr_dist, BackendWork, LandmarkPatch8,
    MaskEmbedOutput, MaskTrackBackend,
};
use super::types::{
    combine_subject_obstacle_q8, cosine_similarity_q7_q15, ema_blend_embed_q7,
    link_candidate_hierarchy, AppearanceTemplate, CrossZoneAnchor, CrossZoneKind, CrossZoneLink,
    EyeKeypoint, EyeSide, FrameView, GyroSample, PointQ16, RectQ16, SizeDistancePrior,
    SubjectCandidate, SubjectMaskGrid, TapRegime, TapRequest, TargetKind, TrackState,
    TrackerConfig, TrackerCost, TrackerError, TrackerOptics, TrackerOutput, EMBED_DIM,
    MAX_CANDIDATES, MAX_CROSS_ZONE_ANCHORS, Q15_MAX, Q15_UNIT, Q16_HALF, Q16_ONE,
};

/// Maximum expanded hierarchy targets per detection tick (`candidates + L/R eyes`).
const MAX_EXPANDED: usize = MAX_CANDIDATES * 2;
/// Minimum candidate score (`~0.25` in `Q16`) required to initiate a new lock.
const MIN_ACQUIRE_SCORE_Q16: u16 = 16_384;
/// Minimum candidate score (`~0.20` in `Q16`) required to maintain an active lock.
const MIN_MAINTAIN_SCORE_Q16: u16 = 13_107;

// Conservative Cortex-A7 (`800 MHz`) cycle bounds empirically calibrated via exact
// `qemu-arm -cpu cortex-a7 -d in_asm,exec,nochain` translation-block diffing (`tracker_verify`):
// - `trace-gyro`: measured `17,083` dyn insns (`0` VFP) -> billed `17,200` (`0.0215 ms < 0.05 ms`).
// - `trace-classical` (full 48x36 scan + eye refine + eye mask + parent face mask + assoc):
//   measured `1,064,186` dyn insns (`0` VFP, `1.330 ms`) -> billed `1,068,000` (`1.335 ms < 1.50 ms`).
const CYC_GYRO_PROPAGATE: u64 = 17_200;
const CYC_WHIP_PAN_FLUSH: u64 = 2_000;
const CYC_ASSOC_AND_FILTER: u64 = 18_000;
const CYC_CROSS_ZONE_BUILD: u64 = 24_000;
const CYC_MASK_REALIGN_16X16: u64 = 16_000;
const CYC_CROSS_ZONE_CHECK: u64 = 1_600;

struct TapInitCtx<'a> {
    tap: TapRequest,
    init_box: RectQ16,
    candidates: &'a [SubjectCandidate],
    work: BackendWork,
}

#[derive(Clone, Copy)]
struct MatchPredCtx {
    pred_box: RectQ16,
    pred_head: Option<RectQ16>,
    pred_person: Option<RectQ16>,
    was_coasting: bool,
}

struct SpotStepCtx {
    pred_box: RectQ16,
    shift: (i32, i32),
    dt_us: u64,
    work: BackendWork,
}

struct CoastStep<'a> {
    pred_box: RectQ16,
    shift: (i32, i32),
    dt_us: u64,
    obs_mask: &'a SubjectMaskGrid,
    obs_sim_q15: i16,
}

struct MatchedCandidate {
    target: ExpandedTarget,
    mask_out: MaskEmbedOutput,
    sim_q15: i16,
    parent_tpl: Option<AppearanceTemplate>,
}

#[derive(Clone, Copy)]
struct ExpandedTarget {
    kind: TargetKind,
    bbox: RectQ16,
    anchor: PointQ16,
    score_q16: u16,
    head_or_face_box: Option<RectQ16>,
    person_box: Option<RectQ16>,
    left_eye: Option<EyeKeypoint>,
    right_eye: Option<EyeKeypoint>,
    embed_q7: Option<[i8; EMBED_DIM]>,
}

impl ExpandedTarget {
    const EMPTY: Self = Self {
        kind: TargetKind::Person,
        bbox: RectQ16::EMPTY,
        anchor: PointQ16::CENTER,
        score_q16: 0,
        head_or_face_box: None,
        person_box: None,
        left_eye: None,
        right_eye: None,
        embed_q7: None,
    };

    /// Reference bounding box used for cross-tier same-subject continuity checks.
    #[inline]
    fn identity_box(&self) -> RectQ16 {
        self.head_or_face_box.unwrap_or(self.bbox)
    }

    /// Mask extraction ROI (adds small ocular margin around `Eye` to capture glasses rims).
    #[inline]
    fn mask_roi(&self) -> RectQ16 {
        match self.kind {
            TargetKind::Eye(_) => self.bbox.expanded_q8(40),
            _ => self.bbox,
        }
    }
}

/// Camera-agnostic, `#![no_std]`, zero-heap Stage-2 subject/eye/obstacle tracker.
#[derive(Debug, Clone)]
pub struct SubjectTracker {
    cfg: TrackerConfig,
    state: TrackState,
    track_id: u32,
    next_track_id: u32,
    target_kind: Option<TargetKind>,
    /// Three-regime user touch-AF ownership (`None` in auto mode; never cleared by whip-pan or
    /// temporary occlusion — only explicit `clear_tap()`, `reset()`, or a new `select_tap*()`).
    tap_regime: TapRegime,
    /// Immutable `[width_q16, height_q16]` locked at tap selection for `LandmarkTap` & `SpotTap`.
    tap_fixed_size_q16: [u16; 2],
    /// Immutable reference template captured at tap selection (`A3` drift clamp; never EMA-mutated).
    tap_anchor_template: AppearanceTemplate,
    /// Immutable aligned `8×8` luma + `4×4` chroma landmark anchor for `LandmarkTap`.
    tap_anchor_patch: LandmarkPatch8,
    /// Immutable caller-basis `Q7` re-ID anchor for `SemanticTap` (when provided).
    tap_anchor_ext_embed_q7: Option<[i8; EMBED_DIM]>,
    /// Immutable upper-torso YCbCr cue distinguishing same-skin-tone people in `SemanticTap`.
    tap_anchor_torso_ycbcr: Option<[i8; 3]>,
    /// Latest correlation peak uniqueness (`Q8 0..=255`) modulating non-semantic Kalman damping.
    last_uniqueness_q8: u8,
    kalman: KalmanBox2D,
    whip_pan: WhipPanDetector,
    target_box: RectQ16,
    anchor: PointQ16,
    /// Relative anchor offset `(dx_q15, dy_q15)` from `target_box.center()` normalized by box size.
    anchor_rel_q15: [i32; 2],
    head_or_face_box: Option<RectQ16>,
    person_box: Option<RectQ16>,
    left_eye: Option<EyeKeypoint>,
    right_eye: Option<EyeKeypoint>,
    /// Pre-occlusion geometric box scale `isqrt(w * h)` guarding against larger-occluder snaps.
    locked_scale_q16: u16,
    /// Sticky opposite-eye hysteresis counter.
    eye_switch_streak: u8,
    confidence_q16: u16,
    appearance_sim_q15: i16,
    /// Strictly frozen throughout `TrackState::CoastingOccluded`.
    template: AppearanceTemplate,
    /// Separate face/head-level re-ID template when locked onto an `Eye` sub-box (backend basis).
    parent_template: AppearanceTemplate,
    /// Separate caller-supplied L2-normalized `Q7` re-ID embedding (kept strictly isolated from
    /// `template`/`parent_template` so cross-basis dot products never drop `Eye <-> Face/Head`
    /// tracks or corrupt backend visual fallback; frozen throughout `CoastingOccluded`).
    external_embed_q7: Option<[i8; EMBED_DIM]>,
    /// Optional optical-phase calibrated distance/scale anchor for the current `track_id`.
    phase_anchor: Option<PhaseScaleAnchor>,
    /// Initial lock anchor ray for exact focus-and-reframe `reframe_cosine` computation.
    lock_anchor: PointQ16,
    ever_in_pdaf: bool,
    frames_since_inner_pdaf: u32,
    /// Accumulated occlusion duration in microseconds (`0` when unoccluded).
    occluded_us: u64,
    /// Microseconds elapsed since the last full detection + mask extraction tick.
    since_detect_us: u64,
    /// Microseconds elapsed since the last verified Kalman measurement update.
    since_meas_us: u64,
    /// Cached latest dual mask, cross-zone bridge, and size-distance backup.
    last_mask: SubjectMaskGrid,
    last_cross_zone: CrossZoneLink,
    last_size_prior: SizeDistancePrior,
}

impl SubjectTracker {
    /// Creates a new [`SubjectTracker`] after fail-closed validation of `config`.
    pub fn new(config: TrackerConfig) -> Result<Self, TrackerError> {
        config.validate()?;
        Ok(Self {
            cfg: config,
            state: TrackState::Searching,
            track_id: 0,
            next_track_id: 1,
            target_kind: None,
            tap_regime: TapRegime::None,
            tap_fixed_size_q16: [0, 0],
            tap_anchor_template: AppearanceTemplate::EMPTY,
            tap_anchor_patch: LandmarkPatch8::EMPTY,
            tap_anchor_ext_embed_q7: None,
            tap_anchor_torso_ycbcr: None,
            last_uniqueness_q8: 0,
            kalman: KalmanBox2D::new(),
            whip_pan: WhipPanDetector::new(),
            target_box: RectQ16::EMPTY,
            anchor: PointQ16::CENTER,
            anchor_rel_q15: [0, 0],
            head_or_face_box: None,
            person_box: None,
            left_eye: None,
            right_eye: None,
            locked_scale_q16: 0,
            eye_switch_streak: 0,
            confidence_q16: 0,
            appearance_sim_q15: 0,
            template: AppearanceTemplate::EMPTY,
            parent_template: AppearanceTemplate::EMPTY,
            external_embed_q7: None,
            phase_anchor: None,
            lock_anchor: PointQ16::CENTER,
            ever_in_pdaf: false,
            frames_since_inner_pdaf: 0,
            occluded_us: 0,
            // Force immediate detection on the first frame.
            since_detect_us: u64::from(u32::MAX),
            since_meas_us: 0,
            last_mask: SubjectMaskGrid::EMPTY,
            last_cross_zone: CrossZoneLink::EMPTY,
            last_size_prior: SizeDistancePrior::NONE,
        })
    }

    #[inline]
    pub const fn config(&self) -> &TrackerConfig {
        &self.cfg
    }

    #[inline]
    pub const fn state(&self) -> TrackState {
        self.state
    }

    #[inline]
    pub const fn track_id(&self) -> u32 {
        self.track_id
    }

    #[inline]
    pub const fn target_kind(&self) -> Option<TargetKind> {
        self.target_kind
    }

    /// Active touch/box-AF tracking regime ([`TapRegime::None`] in automatic acquisition mode).
    #[inline]
    pub const fn tap_regime(&self) -> TapRegime {
        self.tap_regime
    }

    /// `true` while user tap ownership holds (preserved across occlusion & whip-pan until [`Self::clear_tap`]).
    #[inline]
    pub const fn is_tap_active(&self) -> bool {
        self.tap_regime.is_active()
    }

    /// Immutable reference appearance template captured at [`Self::select_tap`] (never mutated by
    /// online EMA; `None` when not holding an active tap track).
    #[inline]
    pub const fn tap_anchor_template(&self) -> Option<&AppearanceTemplate> {
        if self.tap_regime.is_active() && self.tap_anchor_template.valid {
            Some(&self.tap_anchor_template)
        } else {
            None
        }
    }

    /// Read-only view of the active subject appearance template (invariant during occlusion).
    #[inline]
    pub const fn appearance_template(&self) -> &AppearanceTemplate {
        &self.template
    }

    /// Resident SRAM of the `SubjectTracker` state struct itself (`1,520` B, zero heap,
    /// architecture-invariant across `x86_64`, `armv7`, `thumbv7em`, and `wasm32`; excludes backend).
    #[inline]
    pub const fn state_sram_bytes() -> u32 {
        core::mem::size_of::<Self>() as u32
    }

    /// Resets active track state back to [`TrackState::Searching`] while preserving the
    /// monotonic `track_id` counter so new tracks never reuse a retired ID.
    pub fn reset(&mut self) {
        self.tap_regime = TapRegime::None;
        self.drop_active_track(TrackState::Searching);
        self.whip_pan.reset();
    }

    /// Cancels active user touch/box-AF ownership (`SemanticTap`, `LandmarkTap`, or `SpotTap`) and
    /// returns cleanly to automatic `Eye -> Face -> Head -> Person` acquisition.
    pub fn clear_tap(&mut self) {
        if self.tap_regime.is_active() {
            self.tap_regime = TapRegime::None;
            self.drop_active_track(TrackState::Searching);
        }
    }

    /// Anchors the currently locked target with a verified optical phase distance (`z_phase_um`),
    /// enabling relative-scale [`SizeDistancePrior`] (`PhaseAnchoredTap`) if a generic tapped
    /// object later moves into a phase-blind outer zone or heavy defocus.
    ///
    /// Ignored (returns `false`) when no target is actively visible (including during
    /// `CoastingOccluded`, preventing an occluder's phase reading from corrupting the anchor!).
    pub fn anchor_target_distance_um(
        &mut self,
        z_phase_um: u64,
        confidence_q16: u16,
        optics: &TrackerOptics,
    ) -> bool {
        if !matches!(self.state, TrackState::Locked | TrackState::Reframed)
            || !self.target_box.is_valid()
            || z_phase_um == 0
            || confidence_q16 == 0
            || optics.validate().is_err()
        {
            return false;
        }
        let scale = self
            .target_box
            .area_u64()
            .isqrt()
            .max(1)
            .min(u64::from(Q16_ONE)) as u16;
        self.phase_anchor = Some(PhaseScaleAnchor {
            z_anchor_um: z_phase_um,
            ref_scale_q16: scale,
            ref_focal_um: optics.focal_length_um,
            confidence_q16,
            age_frames: 0,
        });
        self.last_size_prior = self.compute_size_prior(optics);
        true
    }

    /// Initializes three-regime touch/box-AF tracking on a user tap point or half-press AF box:
    /// - [`TapRegime::SemanticTap`] when `tap` hits or tightly overlaps a verified
    ///   `Eye`/`Face`/`Head`/`Person` detection (retaining full semantic class, re-ID, and
    ///   [`SizeDistancePrior`] under strict user-tap ownership);
    /// - [`TapRegime::LandmarkTap`] when the tapped patch passes both the 2D Shi-Tomasi `λ_min`
    ///   corner gate and the spatial self-autocorrelation `PSR` uniqueness gate (tracking with
    ///   fixed box size and immutable `tap_anchor_template` drift clamp);
    /// - [`TapRegime::SpotTap`] when the tapped patch is flat, smooth sky, a 1D edge, a narrow
    ///   fence gap, or a periodic repeating pattern (pinning at the tapped world ray with pure
    ///   [`GyroSample`] rotational compensation and zero drift/scale breathing).
    pub fn select_tap<B: MaskTrackBackend>(
        &mut self,
        frame: &FrameView<'_>,
        tap: TapRequest,
        optics: &TrackerOptics,
        backend: &mut B,
    ) -> Result<TrackerOutput, TrackerError> {
        optics.validate()?;
        let init_box = resolve_tap_init_box(tap)?;
        let mut cands = [SubjectCandidate::EMPTY; MAX_CANDIDATES];
        let (n_raw, det_work) =
            backend.detect_candidates_for_tap(frame, Some(init_box), &mut cands)?;
        let n = n_raw.min(MAX_CANDIDATES);
        let active = cands.get_mut(..n).unwrap_or(&mut []);
        link_candidate_hierarchy(active);
        self.init_tap_track(
            frame,
            TapInitCtx {
                tap,
                init_box,
                candidates: active,
                work: det_work,
            },
            optics,
            backend,
        )
    }

    /// Initializes three-regime touch/box-AF tracking using caller-supplied detections (e.g.
    /// async `PersonHead-Nano` or external multi-class detector outputs) without re-invoking
    /// [`MaskTrackBackend::detect_candidates_for_tap`].
    pub fn select_tap_with_candidates<B: MaskTrackBackend>(
        &mut self,
        frame: &FrameView<'_>,
        tap: TapRequest,
        candidates: &[SubjectCandidate],
        optics: &TrackerOptics,
        backend: &mut B,
    ) -> Result<TrackerOutput, TrackerError> {
        optics.validate()?;
        let init_box = resolve_tap_init_box(tap)?;
        let mut buf = [SubjectCandidate::EMPTY; MAX_CANDIDATES];
        let mut n = 0usize;
        for &c in candidates {
            if n >= MAX_CANDIDATES {
                break;
            }
            if c.bbox.is_valid() && c.score_q16 > 0 {
                buf[n] = c;
                n += 1;
            }
        }
        let active = buf.get_mut(..n).unwrap_or(&mut []);
        link_candidate_hierarchy(active);
        self.init_tap_track(
            frame,
            TapInitCtx {
                tap,
                init_box,
                candidates: active,
                work: BackendWork::default(),
            },
            optics,
            backend,
        )
    }

    fn init_tap_track<B: MaskTrackBackend>(
        &mut self,
        frame: &FrameView<'_>,
        ctx: TapInitCtx<'_>,
        optics: &TrackerOptics,
        backend: &mut B,
    ) -> Result<TrackerOutput, TrackerError> {
        let TapInitCtx {
            tap,
            init_box,
            candidates,
            mut work,
        } = ctx;
        self.whip_pan.reset();

        // Regime 1 (`SemanticTap`): tap hits or tightly overlaps a verified human subject part.
        let mut expanded = [ExpandedTarget::EMPTY; MAX_EXPANDED];
        let n_exp = expand_candidates_for_tap(candidates, &mut expanded);
        let exp_slice = expanded.get(..n_exp).unwrap_or(&[]);
        if let Some(sem_hit) = select_semantic_tap_target(frame, tap, exp_slice) {
            let mut mask_out = MaskEmbedOutput::EMPTY;
            let mw = backend.extract_mask_and_embed(
                frame,
                sem_hit.mask_roi(),
                sem_hit.kind,
                None,
                &mut mask_out,
            )?;
            work = work.add(mw);

            let tap_pt = match tap {
                TapRequest::Point { point, .. } => Some(point),
                TapRequest::Box(_) => None,
            };
            let promoted = maybe_promote_tap_to_eye(sem_hit, &mask_out, tap_pt);
            let parent_tpl = if matches!(promoted.kind, TargetKind::Eye(_)) {
                if let Some(hb) = promoted.head_or_face_box {
                    if promoted.kind != sem_hit.kind {
                        let parent = mask_out.template;
                        let ew = backend.extract_mask_and_embed(
                            frame,
                            promoted.mask_roi(),
                            promoted.kind,
                            None,
                            &mut mask_out,
                        )?;
                        work = work.add(ew);
                        Some(parent)
                    } else {
                        let mut p_out = MaskEmbedOutput::EMPTY;
                        let pw = backend.extract_mask_and_embed(
                            frame,
                            hb,
                            TargetKind::Face,
                            None,
                            &mut p_out,
                        )?;
                        work = work.add(pw);
                        Some(p_out.template)
                    }
                } else {
                    None
                }
            } else {
                None
            };

            self.tap_regime = TapRegime::SemanticTap;
            self.start_new_track(&promoted, &mask_out, parent_tpl, optics);
            self.tap_fixed_size_q16 = [0, 0];
            self.tap_anchor_template = parent_tpl.filter(|t| t.valid).unwrap_or(mask_out.template);
            self.tap_anchor_patch = LandmarkPatch8::EMPTY;
            self.tap_anchor_ext_embed_q7 = self.external_embed_q7;
            self.tap_anchor_torso_ycbcr = promoted
                .person_box
                .and_then(|pb| sample_torso_signature(frame, promoted.identity_box(), pb));
            self.last_uniqueness_q8 = 255;

            let cz_cyc = self.refresh_cross_zone(frame, optics);
            work.cycles_est = work
                .cycles_est
                .saturating_add(CYC_ASSOC_AND_FILTER + cz_cyc);
            return Ok(self.build_output(optics, false, true, work, backend.sram_bytes()));
        }

        // Non-semantic tap: extract initial mask/template and classify `LandmarkTap` vs `SpotTap`.
        let mut mask_out = MaskEmbedOutput::EMPTY;
        let mw = backend.extract_mask_and_embed(
            frame,
            init_box,
            TargetKind::GenericTap,
            None,
            &mut mask_out,
        )?;
        work = work.add(mw);

        let is_point_tap = matches!(tap, TapRequest::Point { .. });
        let (mut landmark_opt, mut uniq_q8, gate_cyc) =
            assess_tap_landmark(frame, init_box, &mask_out.mask, is_point_tap);
        work.cycles_est = work.cycles_est.saturating_add(gate_cyc);

        // Only tighten point taps in `LandmarkTap` when a cleanly bounded interior object stands
        // out strongly from background and remains uniquely 2D-trackable (`SpotTap` preserves the
        // exact requested tap box with zero frame-0 shrinkage).
        let mut locked_box = init_box;
        if let (TapRequest::Point { point, .. }, true) = (tap, landmark_opt.is_some()) {
            if mask_out.template.depth_continuity_q8 >= 164 {
                if let Some(tb) = mask_out.tight_box {
                    let tb_area = tb.area_u64();
                    let init_area = init_box.area_u64();
                    if tb.contains_point(point)
                        && tb.width_q16() >= 512
                        && tb.height_q16() >= 512
                        && tb_area * 4 >= init_area
                        && tb_area * 20 < init_area * 17
                    {
                        let mut tight_mask = MaskEmbedOutput::EMPTY;
                        let w2 = backend.extract_mask_and_embed(
                            frame,
                            tb,
                            TargetKind::GenericTap,
                            None,
                            &mut tight_mask,
                        )?;
                        work = work.add(w2);
                        let (tight_lm, tight_u, gc2) =
                            assess_tap_landmark(frame, tb, &tight_mask.mask, false);
                        work.cycles_est = work.cycles_est.saturating_add(gc2);
                        if tight_lm.is_some() {
                            locked_box = tb;
                            mask_out = tight_mask;
                            landmark_opt = tight_lm;
                            uniq_q8 = tight_u;
                        }
                    }
                }
            }
        }

        let anchor = match tap {
            TapRequest::Point { point, .. } if locked_box.contains_point(point) => point,
            _ => locked_box.center(),
        };
        let conf =
            (42_000u32 + u32::from(mask_out.template.depth_continuity_q8) * 80).min(62_000) as u16;
        let target = ExpandedTarget {
            kind: TargetKind::GenericTap,
            bbox: locked_box,
            anchor,
            score_q16: conf,
            head_or_face_box: None,
            person_box: None,
            left_eye: None,
            right_eye: None,
            embed_q7: None,
        };

        let fixed = [
            locked_box.width_q16().max(2),
            locked_box.height_q16().max(2),
        ];
        if let Some(anchor_patch) = landmark_opt {
            self.tap_regime = TapRegime::LandmarkTap;
            self.start_new_track(&target, &mask_out, None, optics);
            self.tap_fixed_size_q16 = fixed;
            self.tap_anchor_template = mask_out.template;
            self.tap_anchor_patch = anchor_patch;
            self.tap_anchor_ext_embed_q7 = None;
            self.tap_anchor_torso_ycbcr = None;
            self.last_uniqueness_q8 = uniq_q8;
        } else {
            self.tap_regime = TapRegime::SpotTap;
            self.start_new_track(&target, &mask_out, None, optics);
            self.tap_fixed_size_q16 = fixed;
            self.tap_anchor_template = mask_out.template;
            self.tap_anchor_patch = LandmarkPatch8::EMPTY;
            self.tap_anchor_ext_embed_q7 = None;
            self.tap_anchor_torso_ycbcr = None;
            self.last_uniqueness_q8 = 0;
        }

        let cz_cyc = self.refresh_cross_zone(frame, optics);
        work.cycles_est = work
            .cycles_est
            .saturating_add(CYC_ASSOC_AND_FILTER + cz_cyc);
        Ok(self.build_output(optics, false, true, work, backend.sram_bytes()))
    }

    /// Advances the tracker by one live-view frame, automatically running full `10–15 Hz`
    /// detection + mask extraction or `< 0.05 ms` gyro+Kalman propagation on intermediate
    /// `60–120 Hz` frames when `event_gated_skip` is enabled.
    pub fn step<B: MaskTrackBackend>(
        &mut self,
        frame: &FrameView<'_>,
        optics: &TrackerOptics,
        gyro: GyroSample,
        backend: &mut B,
    ) -> Result<TrackerOutput, TrackerError> {
        optics.validate()?;
        gyro.validate()?;

        if self.whip_pan.observe(gyro, &self.cfg) {
            return Ok(self.handle_whip_pan(optics, backend.sram_bytes()));
        }

        if !self.should_run_detection(gyro) {
            let out = self.propagate_gyro_step(optics, gyro, backend.sram_bytes());
            let extra_cyc = self.realign_moving_obstacle_mask(frame);
            if extra_cyc == 0 {
                return Ok(out);
            }
            return Ok(self.build_output(
                optics,
                false,
                false,
                BackendWork {
                    active_macs: 0,
                    cycles_est: CYC_GYRO_PROPAGATE.saturating_add(extra_cyc),
                },
                backend.sram_bytes(),
            ));
        }

        let mut work = BackendWork::default();
        let mut cands = [SubjectCandidate::EMPTY; MAX_CANDIDATES];
        let run_detector = match self.tap_regime {
            TapRegime::None => true,
            // Active `SemanticTap` runs detector purely to re-ID the user-selected subject; once
            // `Lost` (e.g. post-whip-pan), never runs detector until `clear_tap()`/`select_tap()`.
            TapRegime::SemanticTap => self.state.has_active_track(),
            TapRegime::LandmarkTap | TapRegime::SpotTap => false,
        };
        let n_cands = if run_detector {
            let hint = if self.state.has_active_track() {
                Some(self.target_box)
            } else {
                None
            };
            let (n, w) = backend.detect_candidates(frame, hint, &mut cands)?;
            work = work.add(w);
            n.min(MAX_CANDIDATES)
        } else {
            0
        };

        let active = cands.get(..n_cands).unwrap_or(&[]);
        self.run_full_update(frame, active, optics, gyro, backend, work)
    }

    /// Advances the tracker using caller-supplied detections (e.g. async `PersonHead-Nano` or
    /// multi-class detector outputs) fused with `backend`'s dual-mask & re-ID extractor.
    pub fn step_with_candidates<B: MaskTrackBackend>(
        &mut self,
        frame: &FrameView<'_>,
        candidates: &[SubjectCandidate],
        optics: &TrackerOptics,
        gyro: GyroSample,
        backend: &mut B,
    ) -> Result<TrackerOutput, TrackerError> {
        optics.validate()?;
        gyro.validate()?;

        if self.whip_pan.observe(gyro, &self.cfg) {
            return Ok(self.handle_whip_pan(optics, backend.sram_bytes()));
        }

        if !self.should_run_detection(gyro) {
            let out = self.propagate_gyro_step(optics, gyro, backend.sram_bytes());
            let extra_cyc = self.realign_moving_obstacle_mask(frame);
            if extra_cyc == 0 {
                return Ok(out);
            }
            return Ok(self.build_output(
                optics,
                false,
                false,
                BackendWork {
                    active_macs: 0,
                    cycles_est: CYC_GYRO_PROPAGATE.saturating_add(extra_cyc),
                },
                backend.sram_bytes(),
            ));
        }

        let mut buf = [SubjectCandidate::EMPTY; MAX_CANDIDATES];
        let mut n = 0usize;
        for &c in candidates {
            if n >= MAX_CANDIDATES {
                break;
            }
            if c.bbox.is_valid() && c.score_q16 > 0 {
                buf[n] = c;
                n += 1;
            }
        }
        let active = buf.get_mut(..n).unwrap_or(&mut []);
        link_candidate_hierarchy(active);
        self.run_full_update(frame, active, optics, gyro, backend, BackendWork::default())
    }

    /// Pure `< 0.05 ms` (`~2.4k` cycle) IMU/VD inter-frame propagation without touching pixels.
    pub fn step_gyro_only(
        &mut self,
        optics: &TrackerOptics,
        gyro: GyroSample,
    ) -> Result<TrackerOutput, TrackerError> {
        optics.validate()?;
        gyro.validate()?;
        if self.whip_pan.observe(gyro, &self.cfg) {
            return Ok(self.handle_whip_pan(optics, 0));
        }
        Ok(self.propagate_gyro_step(optics, gyro, 0))
    }

    fn alloc_track_id(&mut self) -> u32 {
        let id = self.next_track_id.max(1);
        self.next_track_id = id.wrapping_add(1).max(1);
        id
    }

    fn drop_active_track(&mut self, new_state: TrackState) {
        // NOTE: Intentionally preserves `self.tap_regime` so whip-pans and coast timeouts NEVER
        // release user tap ownership or permit auto-detect to hijack onto an un-tapped face/person.
        self.state = new_state;
        self.track_id = 0;
        self.target_kind = None;
        self.tap_fixed_size_q16 = [0, 0];
        self.tap_anchor_template = AppearanceTemplate::EMPTY;
        self.tap_anchor_patch = LandmarkPatch8::EMPTY;
        self.tap_anchor_ext_embed_q7 = None;
        self.tap_anchor_torso_ycbcr = None;
        self.last_uniqueness_q8 = 0;
        self.kalman.reset();
        self.target_box = RectQ16::EMPTY;
        self.anchor = PointQ16::CENTER;
        self.anchor_rel_q15 = [0, 0];
        self.head_or_face_box = None;
        self.person_box = None;
        self.left_eye = None;
        self.right_eye = None;
        self.locked_scale_q16 = 0;
        self.eye_switch_streak = 0;
        self.confidence_q16 = 0;
        self.appearance_sim_q15 = 0;
        self.template = AppearanceTemplate::EMPTY;
        self.parent_template = AppearanceTemplate::EMPTY;
        self.external_embed_q7 = None;
        self.phase_anchor = None;
        self.lock_anchor = PointQ16::CENTER;
        self.ever_in_pdaf = false;
        self.frames_since_inner_pdaf = 0;
        self.occluded_us = 0;
        self.since_detect_us = u64::from(u32::MAX);
        self.since_meas_us = 0;
        self.last_mask = SubjectMaskGrid::EMPTY;
        self.last_cross_zone = CrossZoneLink::EMPTY;
        self.last_size_prior = SizeDistancePrior::NONE;
    }

    fn handle_whip_pan(&mut self, optics: &TrackerOptics, backend_sram: u32) -> TrackerOutput {
        let next = if self.state.has_active_track()
            || self.state == TrackState::Lost
            || self.tap_regime.is_active()
        {
            TrackState::Lost
        } else {
            TrackState::Searching
        };
        // Strict user-tap ownership (`A4`): keep `self.tap_regime` active across whip-pans so
        // only an explicit `clear_tap()`, `reset()`, or new `select_tap*()` returns to auto-AF.
        self.drop_active_track(next);
        self.build_output(
            optics,
            true,
            false,
            BackendWork {
                active_macs: 0,
                cycles_est: CYC_WHIP_PAN_FLUSH,
            },
            backend_sram,
        )
    }

    #[inline]
    fn predict_track_step(
        &mut self,
        optics: &TrackerOptics,
        gyro: GyroSample,
        coasting: bool,
    ) -> super::kalman::KalmanPrediction {
        match self.tap_regime {
            TapRegime::SpotTap => {
                self.kalman
                    .predict_spot_pinned(optics, gyro, self.tap_fixed_size_q16)
            }
            TapRegime::LandmarkTap => {
                self.kalman
                    .predict_landmark(optics, gyro, coasting, self.tap_fixed_size_q16)
            }
            TapRegime::None | TapRegime::SemanticTap => self.kalman.predict(optics, gyro, coasting),
        }
    }

    fn should_run_detection(&self, gyro: GyroSample) -> bool {
        if !self.cfg.event_gated_skip || self.cfg.detect_interval_us == 0 {
            return true;
        }
        // `LandmarkTap` bypasses the full-frame detector and runs only a tiny local `8x8` anchored
        // patch correlation: skip alternating interframes at rest / pure-gyro pan, and wake to
        // frame-rate updates during active uncompensated visual motion for sub-3-px tracking lag.
        let interval_us = if self.tap_regime == TapRegime::LandmarkTap {
            let [vx, vy] = self.kalman.velocity_q16_per_s();
            if self.kalman.has_pending_motion()
                || vx.unsigned_abs().saturating_add(vy.unsigned_abs()) >= 1_024
            {
                0
            } else {
                self.cfg.detect_interval_us.min(33_000)
            }
        } else {
            self.cfg.detect_interval_us
        };
        self.since_detect_us.saturating_add(u64::from(gyro.dt_us)) >= u64::from(interval_us)
    }

    fn propagate_gyro_step(
        &mut self,
        optics: &TrackerOptics,
        gyro: GyroSample,
        backend_sram: u32,
    ) -> TrackerOutput {
        let dt = u64::from(gyro.dt_us);
        self.since_detect_us = self.since_detect_us.saturating_add(dt);
        self.since_meas_us = self.since_meas_us.saturating_add(dt);

        if !self.state.has_active_track() {
            return self.build_output(
                optics,
                false,
                false,
                BackendWork {
                    active_macs: 0,
                    cycles_est: CYC_GYRO_PROPAGATE / 2,
                },
                backend_sram,
            );
        }

        let coasting = self.state == TrackState::CoastingOccluded;
        let prev_center = self.target_box.center();
        let pred = self.predict_track_step(optics, gyro, coasting);

        if coasting {
            self.occluded_us = self.occluded_us.saturating_add(dt);
            let max_coast_us = u64::from(self.cfg.max_coast_ms) * 1_000;
            if self.occluded_us > max_coast_us || pred.exited_frame {
                self.drop_active_track(TrackState::Lost);
                return self.build_output(
                    optics,
                    false,
                    false,
                    BackendWork {
                        active_macs: 0,
                        cycles_est: CYC_GYRO_PROPAGATE,
                    },
                    backend_sram,
                );
            }
        } else if pred.exited_frame {
            // Target swept completely off-sensor: enter occlusion coast (or Lost if max_coast_ms==0).
            self.state = TrackState::CoastingOccluded;
            self.occluded_us = dt;
            self.last_cross_zone = CrossZoneLink::EMPTY;
            self.last_mask.subject_weight = [0; 256];
            self.last_mask.obstacle_ignore = [255; 256];
            if self.occluded_us > u64::from(self.cfg.max_coast_ms) * 1_000 {
                self.drop_active_track(TrackState::Lost);
                return self.build_output(
                    optics,
                    false,
                    false,
                    BackendWork {
                        active_macs: 0,
                        cycles_est: CYC_GYRO_PROPAGATE,
                    },
                    backend_sram,
                );
            }
        }

        let new_box = pred.bbox;
        let new_center = new_box.center();
        let dx = i32::from(new_center.x_q16) - i32::from(prev_center.x_q16);
        let dy = i32::from(new_center.y_q16) - i32::from(prev_center.y_q16);
        // Unclamped world-velocity increment (immune to sensor-edge clamping of `new_box`).
        let [vx_s, vy_s] = self.kalman.velocity_q16_per_s();
        let dt_clamped = i64::from(gyro.dt_us.min(1_000_000));
        let vel_dx = ((i64::from(vx_s) * dt_clamped) / 1_000_000) as i32;
        let vel_dy = ((i64::from(vy_s) * dt_clamped) / 1_000_000) as i32;
        let unclamped_dx = pred.gyro_shift_q16.0.saturating_add(vel_dx);
        let unclamped_dy = pred.gyro_shift_q16.1.saturating_add(vel_dy);

        self.target_box = new_box;
        self.anchor = anchor_from_rel(new_box, self.anchor_rel_q15);
        self.head_or_face_box = self
            .head_or_face_box
            .and_then(|b| translate_rect_clipped(b, unclamped_dx, unclamped_dy));
        self.person_box = self
            .person_box
            .and_then(|b| translate_rect_clipped(b, unclamped_dx, unclamped_dy));
        self.left_eye = self.left_eye.map(|e| translate_eye(e, dx, dy));
        self.right_eye = self.right_eye.map(|e| translate_eye(e, dx, dy));
        if self.last_mask.roi.is_valid() {
            self.last_mask.roi = translate_rect(self.last_mask.roi, unclamped_dx, unclamped_dy);
        }
        if !coasting {
            if let Some(pa) = self.phase_anchor.as_mut() {
                pa.age_frames = pa.age_frames.saturating_add(1);
            }
        }

        let in_pdaf = self.update_pdaf_and_reframe_state(optics);
        if in_pdaf || self.state == TrackState::CoastingOccluded {
            self.last_cross_zone = CrossZoneLink::EMPTY;
        } else if !self.last_cross_zone.is_empty() {
            // Propagate cached same-object anchors by their own local perspective gyro flow plus
            // unclamped Kalman world velocity, dropping/compacting any anchor that exits
            // `pdaf_coverage_rect`, re-indexing onto `pdaf_grid_{rows,cols}` with same-tile
            // deduplication, and updating 3D ray offsets (0 pixel reads).
            self.last_cross_zone = propagate_cross_zone_link(
                &self.last_cross_zone,
                self.anchor,
                self.person_box,
                self.last_mask.roi,
                optics,
                gyro,
                (vel_dx, vel_dy),
            );
        }
        self.last_size_prior = self.compute_size_prior(optics);

        self.build_output(
            optics,
            false,
            false,
            BackendWork {
                active_macs: 0,
                cycles_est: CYC_GYRO_PROPAGATE,
            },
            backend_sram,
        )
    }

    fn run_full_update<B: MaskTrackBackend>(
        &mut self,
        frame: &FrameView<'_>,
        candidates: &[SubjectCandidate],
        optics: &TrackerOptics,
        gyro: GyroSample,
        backend: &mut B,
        mut work: BackendWork,
    ) -> Result<TrackerOutput, TrackerError> {
        let dt_us = u64::from(gyro.dt_us);
        let meas_dt_us = self.since_meas_us.saturating_add(dt_us).min(1_000_000) as u32;
        self.since_detect_us = 0;
        work.cycles_est = work.cycles_est.saturating_add(CYC_ASSOC_AND_FILTER);

        let mut expanded = [ExpandedTarget::EMPTY; MAX_EXPANDED];
        let n_exp = if self.tap_regime.is_non_semantic()
            || (self.tap_regime == TapRegime::SemanticTap && !self.state.has_active_track())
        {
            0
        } else {
            expand_candidates(candidates, &mut expanded)
        };

        // Branch 1: No currently held track -> attempt hierarchical acquisition (auto mode ONLY).
        if !self.state.has_active_track() {
            if self.tap_regime.is_active() {
                // Lost/whip-panned user tap NEVER snaps to another target; waits strictly for
                // explicit `clear_tap()`, `reset()`, or a new `select_tap*()`.
                return Ok(self.build_output(optics, false, true, work, backend.sram_bytes()));
            }
            let exp_slice = expanded.get(..n_exp).unwrap_or(&[]);
            if let Some(best) = select_initial_target(exp_slice) {
                let mut mask_out = MaskEmbedOutput::EMPTY;
                let mw = backend.extract_mask_and_embed(
                    frame,
                    best.mask_roi(),
                    best.kind,
                    None,
                    &mut mask_out,
                )?;
                work = work.add(mw);

                // If `Face`/`Head` extraction revealed eyes not yet on `best`, promote straight to `Eye`!
                let promoted = maybe_promote_to_eye(best, &mask_out);
                let parent_tpl = if matches!(promoted.kind, TargetKind::Eye(_)) {
                    if let Some(hb) = promoted.head_or_face_box {
                        if promoted.kind != best.kind {
                            let parent = mask_out.template;
                            let ew = backend.extract_mask_and_embed(
                                frame,
                                promoted.mask_roi(),
                                promoted.kind,
                                None,
                                &mut mask_out,
                            )?;
                            work = work.add(ew);
                            Some(parent)
                        } else {
                            let mut p_out = MaskEmbedOutput::EMPTY;
                            let pw = backend.extract_mask_and_embed(
                                frame,
                                hb,
                                TargetKind::Face,
                                None,
                                &mut p_out,
                            )?;
                            work = work.add(pw);
                            Some(p_out.template)
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                self.start_new_track(&promoted, &mask_out, parent_tpl, optics);
                let cz_cyc = self.refresh_cross_zone(frame, optics);
                work.cycles_est = work.cycles_est.saturating_add(cz_cyc);
            }
            return Ok(self.build_output(optics, false, true, work, backend.sram_bytes()));
        }

        // Branch 2: Active track (`Locked`, `Reframed`, or `CoastingOccluded`).
        let was_coasting = self.state == TrackState::CoastingOccluded;
        let prev_center = self.target_box.center();
        let pred = self.predict_track_step(optics, gyro, was_coasting);
        let pred_box = pred.bbox;
        let pdx = i32::from(pred_box.center().x_q16) - i32::from(prev_center.x_q16);
        let pdy = i32::from(pred_box.center().y_q16) - i32::from(prev_center.y_q16);
        let pred_head = self.head_or_face_box.map(|b| translate_rect(b, pdx, pdy));
        let pred_person = self.person_box.map(|b| translate_rect(b, pdx, pdy));

        // 2a. Match against detector candidates in auto mode AND `SemanticTap` (re-ID restricted
        //     strictly to the user-tapped person — distractors never hijack!).
        if !self.tap_regime.is_non_semantic() && n_exp > 0 {
            let mctx = MatchPredCtx {
                pred_box,
                pred_head,
                pred_person,
                was_coasting,
            };
            let exp_slice = expanded.get(..n_exp).unwrap_or(&[]);
            let match_res =
                self.match_active_candidate(frame, exp_slice, &mctx, backend, &mut work)?;

            if let Some(m) = match_res {
                self.last_uniqueness_q8 = 255;
                self.apply_verified_match(
                    &m.target,
                    &m.mask_out,
                    m.sim_q15,
                    m.parent_tpl,
                    meas_dt_us,
                    optics,
                );
                let ra_cyc = self.realign_moving_obstacle_mask(frame);
                let cz_cyc = self.refresh_cross_zone(frame, optics);
                work.cycles_est = work
                    .cycles_est
                    .saturating_add(ra_cyc)
                    .saturating_add(cz_cyc);
                return Ok(self.build_output(optics, false, true, work, backend.sram_bytes()));
            }

            // All candidates failed re-ID / occlusion checks (e.g. a closer passerby cut across,
            // or the tracked subject stepped behind a pole while distractors stand elsewhere):
            // enter or continue `CoastingOccluded` with frozen template & preserved `track_id`!
            let mut occ_mask = MaskEmbedOutput::EMPTY;
            let mw = backend.extract_mask_and_embed(
                frame,
                self.mask_roi_for_box(pred_box),
                self.target_kind.unwrap_or(TargetKind::Person),
                Some(&self.template),
                &mut occ_mask,
            )?;
            work = work.add(mw);
            let obs_sim = self.template.cosine_sim_q15(&occ_mask.template.embed_q7);
            self.enter_or_continue_coast(
                &CoastStep {
                    pred_box,
                    shift: (pdx, pdy),
                    dt_us,
                    obs_mask: &occ_mask.mask,
                    obs_sim_q15: obs_sim,
                },
                optics,
            );
            return Ok(self.build_output(optics, false, true, work, backend.sram_bytes()));
        }

        // 2b. Exit-frame handling for `SpotTap`, `LandmarkTap`, and zero-candidate fallback.
        if pred.exited_frame {
            self.enter_or_continue_coast(
                &CoastStep {
                    pred_box,
                    shift: (pdx, pdy),
                    dt_us,
                    obs_mask: &SubjectMaskGrid::EMPTY,
                    obs_sim_q15: 0,
                },
                optics,
            );
            return Ok(self.build_output(optics, false, true, work, backend.sram_bytes()));
        }

        // 2c. Regime 3 (`SpotTap`): pinned dead-still on the tapped world ray with pure
        //     `GyroSample` rotational compensation, zero visual translation/velocity, fixed box
        //     size, immutable `tap_anchor_template`, and refreshed dual subject/obstacle mask.
        if self.tap_regime == TapRegime::SpotTap {
            return self.update_spot_tap(
                frame,
                SpotStepCtx {
                    pred_box,
                    shift: (pdx, pdy),
                    dt_us,
                    work,
                },
                optics,
                backend,
            );
        }

        // 2d. Regime 2 (`LandmarkTap`) or brief detector dropout with visible pixels.
        let active_kind = self.target_kind.unwrap_or(TargetKind::GenericTap);
        let is_landmark_tap = self.tap_regime == TapRegime::LandmarkTap;
        let is_semantic_tap = self.tap_regime == TapRegime::SemanticTap;
        let (probe_box, refine_uniq_q8, anchor_patch_ok) =
            if is_landmark_tap && self.tap_anchor_patch.valid {
                let (lr, rw) = refine_landmark_anchored(
                    frame,
                    pred_box,
                    self.tap_fixed_size_q16,
                    &self.tap_anchor_patch,
                    &self.template,
                );
                work = work.add(rw);
                // Enforce full ZNCC + SAD anchor floor on every translation (`lr.moved`), and
                // SAD anchor floor (plus template cosine/color/occlusion gates below) when
                // stationary so lens defocus-to-sharp transitions and dim high-ISO shot noise
                // never trigger spurious `CoastingOccluded`.
                let ok = lr.anchor_sad_q4 <= 672 && (!lr.moved || lr.anchor_zncc_q15 >= 11_500);
                (lr.bbox, lr.uniqueness_q8, ok)
            } else if is_semantic_tap {
                // During a 1-frame detector miss on `SemanticTap`, check unshifted `pred_box`
                // directly without free-running classical patch walk (never slides off person).
                (pred_box, 0, true)
            } else {
                let (refined, rw) = backend.refine_roi(frame, pred_box, &self.template)?;
                work = work.add(rw);
                let rb = refined.map_or(pred_box, |(r, _)| r);
                (rb, 96, true)
            };

        let mut mask_out = MaskEmbedOutput::EMPTY;
        let mw = backend.extract_mask_and_embed(
            frame,
            self.mask_roi_for_box(probe_box),
            active_kind,
            Some(&self.template),
            &mut mask_out,
        )?;
        work = work.add(mw);

        let mut sim_q15 = self.template.cosine_sim_q15(&mask_out.template.embed_q7);
        let mut chosen_box = probe_box;
        let sim_thr = if was_coasting {
            self.cfg.reacquire_sim_thr_q15
        } else {
            self.cfg.occlusion_sim_thr_q15
        };
        let occ_limit = if was_coasting {
            self.cfg.occlusion_cell_frac_q8.saturating_sub(16).max(32)
        } else {
            self.cfg.occlusion_cell_frac_q8
        };

        // Check both working `self.template` AND immutable `self.tap_anchor_template` (`A3`) so
        // online EMA can never let a tapped landmark migrate across surfaces or depth edges.
        let valid_match = anchor_patch_ok
            && mask_out.template.valid
            && sim_q15 >= sim_thr
            && mask_out.occluded_frac_q8 < occ_limit
            && self.patch_color_consistent(&mask_out.template, was_coasting)
            && (!is_landmark_tap
                || self.matches_tap_anchor(&mask_out.template, sim_thr, was_coasting));

        if !valid_match && probe_box != pred_box {
            let mut pred_mask = MaskEmbedOutput::EMPTY;
            let mw2 = backend.extract_mask_and_embed(
                frame,
                self.mask_roi_for_box(pred_box),
                active_kind,
                Some(&self.template),
                &mut pred_mask,
            )?;
            work = work.add(mw2);
            let psim = self.template.cosine_sim_q15(&pred_mask.template.embed_q7);
            if pred_mask.template.valid
                && psim >= sim_thr
                && pred_mask.occluded_frac_q8 < occ_limit
                && self.patch_color_consistent(&pred_mask.template, was_coasting)
                && (!is_landmark_tap
                    || self.matches_tap_anchor(&pred_mask.template, sim_thr, was_coasting))
            {
                chosen_box = pred_box;
                mask_out = pred_mask;
                sim_q15 = psim;
            } else {
                self.enter_or_continue_coast(
                    &CoastStep {
                        pred_box,
                        shift: (pdx, pdy),
                        dt_us,
                        obs_mask: &pred_mask.mask,
                        obs_sim_q15: psim,
                    },
                    optics,
                );
                return Ok(self.build_output(optics, false, true, work, backend.sram_bytes()));
            }
        } else if !valid_match {
            self.enter_or_continue_coast(
                &CoastStep {
                    pred_box,
                    shift: (pdx, pdy),
                    dt_us,
                    obs_mask: &mask_out.mask,
                    obs_sim_q15: sim_q15,
                },
                optics,
            );
            return Ok(self.build_output(optics, false, true, work, backend.sram_bytes()));
        }

        // Verified unoccluded template/landmark match!
        self.last_uniqueness_q8 = if chosen_box == pred_box && !was_coasting {
            refine_uniq_q8.min(192)
        } else {
            refine_uniq_q8
        };
        let rdx = i32::from(chosen_box.center().x_q16) - i32::from(prev_center.x_q16);
        let rdy = i32::from(chosen_box.center().y_q16) - i32::from(prev_center.y_q16);
        let conf_q16 = (((i32::from(sim_q15).max(0) as u32) * 2).min(Q16_ONE) as u16).max(24_576);
        let target = ExpandedTarget {
            kind: active_kind,
            bbox: chosen_box,
            anchor: anchor_from_rel(chosen_box, self.anchor_rel_q15),
            score_q16: conf_q16,
            head_or_face_box: self.head_or_face_box.map(|b| translate_rect(b, rdx, rdy)),
            person_box: self.person_box.map(|b| translate_rect(b, rdx, rdy)),
            left_eye: mask_out
                .left_eye
                .or_else(|| self.left_eye.map(|e| translate_eye(e, rdx, rdy))),
            right_eye: mask_out
                .right_eye
                .or_else(|| self.right_eye.map(|e| translate_eye(e, rdx, rdy))),
            embed_q7: if self.external_embed_q7.is_some() {
                None
            } else {
                Some(mask_out.template.embed_q7)
            },
        };
        self.apply_verified_match(&target, &mask_out, sim_q15, None, meas_dt_us, optics);
        let cz_cyc = self.refresh_cross_zone(frame, optics);
        work.cycles_est = work.cycles_est.saturating_add(cz_cyc);
        Ok(self.build_output(optics, false, true, work, backend.sram_bytes()))
    }

    /// Updates a pinned [`TapRegime::SpotTap`] track: zero visual translation search, zero world
    /// velocity, exact locked box dimensions, immutable `tap_anchor_template`, live dual
    /// subject/obstacle mask refresh, and genuine foreground-occluder coasting.
    fn update_spot_tap<B: MaskTrackBackend>(
        &mut self,
        frame: &FrameView<'_>,
        ctx: SpotStepCtx,
        optics: &TrackerOptics,
        backend: &mut B,
    ) -> Result<TrackerOutput, TrackerError> {
        let SpotStepCtx {
            pred_box,
            shift,
            dt_us,
            mut work,
        } = ctx;
        let was_coasting = self.state == TrackState::CoastingOccluded;
        let ref_tpl = if self.tap_anchor_template.valid {
            self.tap_anchor_template
        } else {
            self.template
        };
        let mut mask_out = MaskEmbedOutput::EMPTY;
        let mw = backend.extract_mask_and_embed(
            frame,
            pred_box,
            TargetKind::GenericTap,
            if ref_tpl.valid { Some(&ref_tpl) } else { None },
            &mut mask_out,
        )?;
        work = work.add(mw);

        let sim_q15 = if ref_tpl.valid {
            ref_tpl.cosine_sim_q15(&mask_out.template.embed_q7)
        } else {
            Q15_MAX
        };
        let occ_limit = if was_coasting {
            self.cfg.occlusion_cell_frac_q8.saturating_sub(12).max(48)
        } else {
            self.cfg.occlusion_cell_frac_q8.max(128)
        };
        // Trigger coasting only on a strong, genuine contrasting occluder (e.g. passing pole),
        // never on photon shot noise, dim read noise, fence gaps, or periodic-window micro-gyro.
        let severely_occluded = ref_tpl.valid
            && mask_out.occluded_frac_q8 >= occ_limit
            && !template_color_compatible(&ref_tpl, &mask_out.template, false);
        if severely_occluded {
            self.enter_or_continue_coast(
                &CoastStep {
                    pred_box,
                    shift,
                    dt_us,
                    obs_mask: &mask_out.mask,
                    obs_sim_q15: sim_q15,
                },
                optics,
            );
            return Ok(self.build_output(optics, false, true, work, backend.sram_bytes()));
        }

        self.kalman.set_velocity_q16_per_s([0, 0]);
        self.target_box = pred_box;
        self.anchor = anchor_from_rel(pred_box, self.anchor_rel_q15);
        self.locked_scale_q16 = pred_box.area_u64().isqrt().max(1) as u16;
        self.appearance_sim_q15 = sim_q15.max(0);
        self.confidence_q16 =
            (42_000u32 + u32::from(ref_tpl.depth_continuity_q8) * 80).min(62_000) as u16;
        self.occluded_us = 0;
        self.since_meas_us = 0;
        self.last_uniqueness_q8 = 0;
        // Keep `self.template` pinned to immutable `self.tap_anchor_template` (0 noise walk).
        if self.tap_anchor_template.valid {
            self.template = self.tap_anchor_template;
        }
        if let Some(pa) = self.phase_anchor.as_mut() {
            pa.age_frames = pa.age_frames.saturating_add(1);
        }
        self.last_mask = mask_out.mask;
        self.state = TrackState::Locked;
        self.update_pdaf_and_reframe_state(optics);
        self.last_size_prior = self.compute_size_prior(optics);

        let cz_cyc = self.refresh_cross_zone(frame, optics);
        work.cycles_est = work.cycles_est.saturating_add(cz_cyc);
        Ok(self.build_output(optics, false, true, work, backend.sram_bytes()))
    }

    /// Checks immutable `tap_anchor_template` agreement (`A3` drift clamp).
    fn matches_tap_anchor(
        &self,
        obs: &AppearanceTemplate,
        sim_thr: i16,
        strict_color: bool,
    ) -> bool {
        if !self.tap_anchor_template.valid {
            return true;
        }
        if !obs.valid {
            return false;
        }
        let anchor_thr = sim_thr.saturating_sub(2_000).max(sim_thr.min(10_500));
        self.tap_anchor_template.cosine_sim_q15(&obs.embed_q7) >= anchor_thr
            && template_color_compatible(&self.tap_anchor_template, obs, strict_color)
    }

    fn match_active_candidate<B: MaskTrackBackend>(
        &mut self,
        frame: &FrameView<'_>,
        expanded: &[ExpandedTarget],
        ctx: &MatchPredCtx,
        backend: &mut B,
        work: &mut BackendWork,
    ) -> Result<Option<MatchedCandidate>, TrackerError> {
        let MatchPredCtx {
            pred_box,
            pred_head,
            pred_person,
            was_coasting,
        } = *ctx;
        let locked_kind = self.target_kind.unwrap_or(TargetKind::Person);
        let is_semantic_tap = self.tap_regime == TapRegime::SemanticTap;
        let pred_id_box = pred_head.unwrap_or(pred_box);
        let pred_id_c = pred_id_box.center();
        let ref_span = u32::from(pred_id_box.width_q16().max(pred_id_box.height_q16())).max(2_048);
        // Expand spatial gate slightly during occlusion coast to accommodate motion uncertainty;
        // keep `SemanticTap` tightly gated around the tapped person's predicted trajectory so a
        // nearby higher-confidence distractor face can never steal the lock during brief occlusion.
        let max_dist = if is_semantic_tap {
            let coast_bonus = if was_coasting {
                ((self.occluded_us / 1_000) as u32 * 8).min(3_200)
            } else {
                0
            };
            (ref_span * 19 / 20 + self.kalman.pos_uncertainty_q16() + coast_bonus)
                .clamp(4_096, 22_000)
        } else {
            let coast_bonus = if was_coasting {
                ((self.occluded_us / 1_000) as u32 * 18).min(12_000)
            } else {
                0
            };
            (ref_span * 7 / 4 + self.kalman.pos_uncertainty_q16() * 2 + coast_bonus)
                .clamp(6_553, Q16_ONE)
        };
        let max_dist_sq = u64::from(max_dist) * u64::from(max_dist);
        let eye_dist_sq = if is_semantic_tap {
            let ed = (ref_span * 3 / 4).max(3_072);
            u64::from(ed) * u64::from(ed)
        } else {
            max_dist_sq
        };

        // Apply sticky left/right eye hysteresis before scoring candidates.
        let mut preferred_eye: Option<EyeSide> = match locked_kind {
            TargetKind::Eye(s) => Some(s),
            _ => None,
        };
        if let Some(cur_side) = preferred_eye {
            let other_side = cur_side.other();
            let cur_e = find_same_face_eye(expanded, cur_side, pred_id_box, eye_dist_sq);
            let oth_e = find_same_face_eye(expanded, other_side, pred_id_box, eye_dist_sq);
            match (cur_e, oth_e) {
                (Some(ce), Some(oe)) => {
                    let cr = eye_prominence_q16(&ce);
                    let or = eye_prominence_q16(&oe);
                    if or > cr.saturating_add(self.cfg.eye_switch_hyst_q16) {
                        self.eye_switch_streak = self.eye_switch_streak.saturating_add(1);
                        if self.eye_switch_streak >= self.cfg.eye_switch_hold_ticks {
                            preferred_eye = Some(other_side);
                            self.eye_switch_streak = 0;
                        }
                    } else {
                        self.eye_switch_streak = 0;
                    }
                }
                (None, Some(_)) => {
                    // Locked eye rotated out of view on the SAME head -> switch smoothly.
                    preferred_eye = Some(other_side);
                    self.eye_switch_streak = 0;
                }
                _ => {
                    self.eye_switch_streak = 0;
                }
            }
        }

        // Pre-rank top-3 spatially & scale-compatible candidates to bound mask extraction calls.
        let mut top_idx = [usize::MAX; 3];
        let mut top_pre = [i64::MIN; 3];
        for (i, cand) in expanded.iter().enumerate() {
            if cand.score_q16 < MIN_MAINTAIN_SCORE_Q16 || !cand.bbox.is_valid() {
                continue;
            }
            // Enforce sticky eye side when both eyes of the same face are present.
            if let (Some(pref), TargetKind::Eye(s)) = (preferred_eye, cand.kind) {
                if s != pref {
                    continue;
                }
            }
            let cid = cand.identity_box();
            let d2 = cid.center().dist_sq(pred_id_c);
            let iou_id = cid.iou_q16(pred_id_box);
            let iou_body = match (cand.person_box, pred_person) {
                (Some(a), Some(b)) => a.iou_q16(b),
                _ => 0,
            };
            if d2 > max_dist_sq && iou_id < 4_096 && iou_body < 16_384 {
                continue;
            }
            // Reject abrupt large-scale jumps when comparing same-tier boxes (e.g. a much closer
            // passerby sweeping directly across the locked subject's line of sight!).
            if cand.kind.cascade_tier() == locked_kind.cascade_tier() && self.locked_scale_q16 >= 64
            {
                let c_scale = cand.bbox.area_u64().isqrt().max(1) as u32;
                let l_scale = u32::from(self.locked_scale_q16);
                // Reject > 1.65x or < 0.52x single-step scale discontinuity.
                if c_scale * 100 > l_scale * 165 || c_scale * 100 < l_scale * 52 {
                    continue;
                }
            } else if let (Some(ch), Some(ph)) = (cand.head_or_face_box, pred_head) {
                let cs = ch.area_u64().isqrt().max(1) as u32;
                let ps = ph.area_u64().isqrt().max(1) as u32;
                if cs * 100 > ps * 170 || cs * 100 < ps * 50 {
                    continue;
                }
            }

            let tier_bonus = i64::from(cand.kind.cascade_tier()) * 24_000;
            let same_kind_bonus = if cand.kind == locked_kind { 6_000 } else { 0 };
            let dist_pen = ((d2.isqrt() as i64) * 20_000) / i64::from(max_dist.max(1));
            // Only score candidate external embeddings against the track's same-basis external
            // embedding (works identically across `Eye`, `Face`, `Head`, and `Person`).
            let emb_bonus = match (&self.external_embed_q7, &cand.embed_q7) {
                (Some(ref_ext), Some(e)) => i64::from(cosine_similarity_q7_q15(ref_ext, e)) / 2,
                _ => 0,
            };
            let pre = if is_semantic_tap {
                // Prioritize trajectory continuity & re-ID over raw detector confidence so a
                // higher-scoring neighboring distractor never steals an active user `SemanticTap`.
                let d_pen = ((d2.isqrt() as i64) * 32_000) / i64::from(max_dist.max(1));
                tier_bonus
                    + same_kind_bonus
                    + i64::from(iou_id)
                    + i64::from(iou_body) / 2
                    + i64::from(cand.score_q16) / 16
                    + emb_bonus
                    - d_pen
            } else {
                tier_bonus
                    + same_kind_bonus
                    + i64::from(iou_id) / 2
                    + i64::from(iou_body) / 4
                    + i64::from(cand.score_q16) / 4
                    + emb_bonus
                    - dist_pen
            };

            for slot in 0..3 {
                if pre > top_pre[slot] {
                    for k in (slot + 1..3).rev() {
                        top_pre[k] = top_pre[k - 1];
                        top_idx[k] = top_idx[k - 1];
                    }
                    top_pre[slot] = pre;
                    top_idx[slot] = i;
                    break;
                }
            }
        }

        let sim_thr = if was_coasting {
            self.cfg.reacquire_sim_thr_q15
        } else {
            self.cfg.occlusion_sim_thr_q15
        };
        let occ_limit = if was_coasting {
            self.cfg.occlusion_cell_frac_q8.saturating_sub(12).max(32)
        } else {
            self.cfg.occlusion_cell_frac_q8
        };

        for &idx in &top_idx {
            if idx == usize::MAX {
                continue;
            }
            let cand = expanded[idx];
            let cross_tier = cand.kind.cascade_tier() != locked_kind.cascade_tier();
            let same_tier_prior = if !cross_tier && self.template.valid {
                Some(&self.template)
            } else {
                None
            };

            let mut mask_out = MaskEmbedOutput::EMPTY;
            let mw = backend.extract_mask_and_embed(
                frame,
                cand.mask_roi(),
                cand.kind,
                same_tier_prior,
                &mut mask_out,
            )?;
            *work = work.add(mw);

            // Evaluate appearance re-ID similarity strictly within matching embedding spaces:
            // caller-supplied `embed_q7` against `self.external_embed_q7` (consistent across
            // `Eye <-> Face <-> Head <-> Person`), and backend embeddings against `self.template`
            // / `self.parent_template` (also preserving backend fallback when `embed_q7` is absent).
            let mut parent_tpl_out: Option<AppearanceTemplate> = None;
            let cand_ext = cand.embed_q7.filter(|e| e.iter().any(|&v| v != 0));
            let (sim_q15, occ_q8, color_ok) = if let (Some(ref_ext), Some(ext_emb)) =
                (&self.external_embed_q7, &cand_ext)
            {
                let s = cosine_similarity_q7_q15(ref_ext, ext_emb);
                if matches!(cand.kind, TargetKind::Eye(_))
                    && matches!(locked_kind, TargetKind::Face | TargetKind::Head)
                    && self.template.valid
                {
                    parent_tpl_out = Some(self.template);
                }
                (s, mask_out.occluded_frac_q8, s >= sim_thr)
            } else if matches!(cand.kind, TargetKind::Eye(_))
                && self.parent_template.valid
                && cand.head_or_face_box.is_some()
            {
                let hb = cand.head_or_face_box.unwrap_or(cand.bbox);
                let mut p_out = MaskEmbedOutput::EMPTY;
                let pw = backend.extract_mask_and_embed(
                    frame,
                    hb,
                    TargetKind::Face,
                    Some(&self.parent_template),
                    &mut p_out,
                )?;
                *work = work.add(pw);
                let ps = self
                    .parent_template
                    .cosine_sim_q15(&p_out.template.embed_q7);
                let cok =
                    template_color_compatible(&self.parent_template, &p_out.template, was_coasting);
                parent_tpl_out = Some(p_out.template);
                (ps, p_out.occluded_frac_q8, cok)
            } else if cross_tier {
                // Smooth hierarchy transition (e.g. Eye -> Head -> Person on head turn, or
                // Head -> Eye when face turns toward camera) on the SAME verified spatial track.
                let ref_tpl = if self.parent_template.valid
                    && matches!(cand.kind, TargetKind::Face | TargetKind::Head)
                {
                    Some(&self.parent_template)
                } else if matches!(
                    (locked_kind, cand.kind),
                    (TargetKind::Face, TargetKind::Head) | (TargetKind::Head, TargetKind::Face)
                ) {
                    Some(&self.template)
                } else {
                    None
                };
                if let Some(rt) = ref_tpl {
                    let s = rt.cosine_sim_q15(&mask_out.template.embed_q7);
                    let cok = template_color_compatible(rt, &mask_out.template, was_coasting);
                    (s, mask_out.occluded_frac_q8, cok)
                } else if !was_coasting {
                    // Eye/Head <-> Person transition while unoccluded: verify strong containment
                    // with tracked person/head box (and initialize parent_template when promoting to Eye).
                    let linked = match (cand.person_box, pred_person) {
                        (Some(a), Some(b)) => a.iou_q16(b) >= 24_576,
                        _ => {
                            cand.bbox.overlap_fraction_q16(pred_id_box) >= 32_768
                                || pred_id_box.overlap_fraction_q16(cand.bbox) >= 32_768
                        }
                    };
                    if !linked {
                        continue;
                    }
                    if matches!(cand.kind, TargetKind::Eye(_))
                        && matches!(locked_kind, TargetKind::Face | TargetKind::Head)
                    {
                        parent_tpl_out = Some(self.template);
                    }
                    let s = self
                        .template
                        .cosine_sim_q15(&mask_out.template.embed_q7)
                        .max(sim_thr);
                    (s, 0, true)
                } else {
                    // Never allow unverified cross-tier switch during `CoastingOccluded`!
                    continue;
                }
            } else {
                let s = self.template.cosine_sim_q15(&mask_out.template.embed_q7);
                let cok = self.patch_color_consistent(&mask_out.template, was_coasting);
                (s, mask_out.occluded_frac_q8, cok)
            };

            // For `SemanticTap`, also enforce immutable initial-tap identity (`tap_anchor_*` and
            // torso signature) so a crossing higher-confidence distractor never steals ownership.
            let semantic_anchor_ok = if is_semantic_tap {
                let ext_ok = match (&self.tap_anchor_ext_embed_q7, &cand_ext) {
                    (Some(anc_ext), Some(ext_emb)) => {
                        let a_thr = sim_thr.saturating_sub(2_500).max(sim_thr.min(10_500));
                        cosine_similarity_q7_q15(anc_ext, ext_emb) >= a_thr
                    }
                    _ => true,
                };
                let tpl_ok = if self.tap_anchor_ext_embed_q7.is_some() && cand_ext.is_some() {
                    true
                } else if let Some(ref pt) = parent_tpl_out {
                    self.matches_tap_anchor(pt, sim_thr, was_coasting)
                } else if !cross_tier
                    || matches!(
                        (locked_kind, cand.kind),
                        (TargetKind::Face, TargetKind::Head) | (TargetKind::Head, TargetKind::Face)
                    )
                {
                    self.matches_tap_anchor(&mask_out.template, sim_thr, was_coasting)
                } else {
                    true
                };
                let torso_ok = match (self.tap_anchor_torso_ycbcr, cand.person_box) {
                    (Some(ref_t), Some(pb)) => {
                        sample_torso_signature(frame, cand.identity_box(), pb)
                            .is_none_or(|ct| ycbcr_dist(ref_t, ct) <= 52)
                    }
                    _ => true,
                };
                ext_ok && tpl_ok && torso_ok
            } else {
                true
            };

            if sim_q15 >= sim_thr && occ_q8 < occ_limit && color_ok && semantic_anchor_ok {
                let mut final_cand = cand;
                if mask_out.left_eye.is_some() && final_cand.left_eye.is_none() {
                    final_cand.left_eye = mask_out.left_eye;
                }
                if mask_out.right_eye.is_some() && final_cand.right_eye.is_none() {
                    final_cand.right_eye = mask_out.right_eye;
                }
                return Ok(Some(MatchedCandidate {
                    target: final_cand,
                    mask_out,
                    sim_q15,
                    parent_tpl: parent_tpl_out,
                }));
            }
        }
        Ok(None)
    }

    fn patch_color_consistent(&self, obs: &AppearanceTemplate, strict: bool) -> bool {
        template_color_compatible(&self.template, obs, strict)
    }

    fn mask_roi_for_box(&self, bbox: RectQ16) -> RectQ16 {
        match self.target_kind {
            Some(TargetKind::Eye(_)) => bbox.expanded_q8(40),
            _ => bbox,
        }
    }

    fn start_new_track(
        &mut self,
        target: &ExpandedTarget,
        mask_out: &MaskEmbedOutput,
        parent_tpl: Option<AppearanceTemplate>,
        optics: &TrackerOptics,
    ) {
        self.track_id = self.alloc_track_id();
        self.state = TrackState::Locked;
        self.target_kind = Some(target.kind);
        self.kalman.init(target.bbox);
        self.target_box = target.bbox;
        self.anchor = target.anchor;
        self.anchor_rel_q15 = compute_anchor_rel(target.bbox, target.anchor);
        self.head_or_face_box = target.head_or_face_box;
        self.person_box = target.person_box;
        self.left_eye = target.left_eye.or(mask_out.left_eye);
        self.right_eye = target.right_eye.or(mask_out.right_eye);
        self.locked_scale_q16 = target.bbox.area_u64().isqrt().max(1) as u16;
        self.eye_switch_streak = 0;
        self.confidence_q16 = target.score_q16;
        self.appearance_sim_q15 = Q15_MAX;
        self.template = mask_out.template;
        self.parent_template = parent_tpl.unwrap_or(AppearanceTemplate::EMPTY);
        self.external_embed_q7 = target.embed_q7.filter(|e| e.iter().any(|&v| v != 0));
        self.phase_anchor = None;
        self.lock_anchor = target.anchor;
        self.occluded_us = 0;
        self.since_detect_us = 0;
        self.since_meas_us = 0;
        self.last_mask = mask_out.mask;

        let in_pdaf = optics
            .pdaf_coverage_rect
            .is_some_and(|r| r.contains_point(self.anchor));
        self.ever_in_pdaf = in_pdaf;
        self.frames_since_inner_pdaf = if in_pdaf { 0 } else { 1 };
        self.last_size_prior = self.compute_size_prior(optics);
    }

    fn apply_verified_match(
        &mut self,
        target: &ExpandedTarget,
        mask_out: &MaskEmbedOutput,
        sim_q15: i16,
        parent_tpl: Option<AppearanceTemplate>,
        meas_dt_us: u32,
        optics: &TrackerOptics,
    ) {
        let prev_center = self.target_box.center();
        let prev_kind = self.target_kind;
        let was_coasting = self.state == TrackState::CoastingOccluded;
        let kind_tier_changed =
            prev_kind.is_some_and(|pk| pk.cascade_tier() != target.kind.cascade_tier());

        if kind_tier_changed {
            // Re-center box size on hierarchy promotion/fallback while keeping world velocity!
            let vel = self.kalman.velocity_q16_per_s();
            let gyro_acc = self.kalman.accum_gyro_shift_q16;
            self.kalman.init(target.bbox);
            self.kalman.set_velocity_q16_per_s(vel);
            self.kalman.accum_gyro_shift_q16 = gyro_acc;
        } else if self.tap_regime == TapRegime::LandmarkTap {
            self.kalman.update_non_semantic(
                target.bbox,
                target.score_q16,
                meas_dt_us,
                self.last_uniqueness_q8,
                Some(self.tap_fixed_size_q16),
            );
        } else if !target.kind.is_human_part() || self.last_uniqueness_q8 < 200 {
            self.kalman.update_non_semantic(
                target.bbox,
                target.score_q16,
                meas_dt_us,
                self.last_uniqueness_q8,
                None,
            );
        } else {
            self.kalman
                .update(target.bbox, target.score_q16, meas_dt_us);
            if was_coasting {
                // On re-emergence from occlusion, snap the box onto the verified observation
                // (where `mask_out` was extracted) while keeping the updated velocity; blending
                // with a stale coasted box would place the AF ROI directly onto the occluder.
                let vel = self.kalman.velocity_q16_per_s();
                let gyro_acc = self.kalman.accum_gyro_shift_q16;
                self.kalman.init(target.bbox);
                self.kalman.set_velocity_q16_per_s(vel);
                self.kalman.accum_gyro_shift_q16 = gyro_acc;
            }
        }

        self.target_kind = Some(target.kind);
        self.target_box = self.kalman.current_box();
        if self.tap_regime != TapRegime::LandmarkTap {
            self.anchor_rel_q15 = compute_anchor_rel(target.bbox, target.anchor);
        }
        self.anchor = anchor_from_rel(self.target_box, self.anchor_rel_q15);
        self.head_or_face_box = target.head_or_face_box;
        self.person_box = target.person_box;
        self.left_eye = target.left_eye;
        self.right_eye = target.right_eye;
        self.locked_scale_q16 = self.target_box.area_u64().isqrt().max(1) as u16;
        self.confidence_q16 = target.score_q16;
        self.appearance_sim_q15 = sim_q15;
        self.occluded_us = 0;
        self.since_meas_us = 0;

        // Update working appearance template ONLY when cleanly visible; for `LandmarkTap`, also
        // require high fidelity to the immutable `tap_anchor_template` (`A3`) and non-trivial
        // motion so neither stationary noise nor gradual appearance drift can walk the template.
        let mean_obs = mask_out.mask.mean_obstacle_q8();
        if kind_tier_changed {
            if mask_out.template.valid {
                self.template = mask_out.template;
            }
        } else if self.tap_regime == TapRegime::LandmarkTap {
            let new_c = self.target_box.center();
            let moved_above_db = new_c.x_q16.abs_diff(prev_center.x_q16) > 128
                || new_c.y_q16.abs_diff(prev_center.y_q16) > 128;
            let anchor_tight = !self.tap_anchor_template.valid
                || (self
                    .tap_anchor_template
                    .cosine_sim_q15(&mask_out.template.embed_q7)
                    >= 24_576
                    && ycbcr_dist(
                        self.tap_anchor_template.mean_ycbcr,
                        mask_out.template.mean_ycbcr,
                    ) <= 20);
            if moved_above_db
                && anchor_tight
                && mean_obs < 64
                && mask_out.occluded_frac_q8 < self.cfg.occlusion_cell_frac_q8 / 3
            {
                self.template
                    .update_ema(&mask_out.template, self.cfg.template_ema_q8 / 2);
            }
        } else if mean_obs < 96 && mask_out.occluded_frac_q8 < self.cfg.occlusion_cell_frac_q8 / 2 {
            let allow_sem_ema = self.tap_regime != TapRegime::SemanticTap
                || !self.tap_anchor_template.valid
                || matches!(target.kind, TargetKind::Eye(_))
                || self
                    .tap_anchor_template
                    .cosine_sim_q15(&mask_out.template.embed_q7)
                    >= 18_000;
            if allow_sem_ema {
                self.template
                    .update_ema(&mask_out.template, self.cfg.template_ema_q8);
            }
        }
        if let Some(pt) = parent_tpl {
            if !self.parent_template.valid {
                self.parent_template = pt;
            } else if mean_obs < 96 {
                self.parent_template
                    .update_ema(&pt, self.cfg.template_ema_q8);
            }
        } else if !matches!(target.kind, TargetKind::Eye(_)) {
            self.parent_template = AppearanceTemplate::EMPTY;
        }
        if let Some(obs_ext) = target.embed_q7 {
            if obs_ext.iter().any(|&v| v != 0) {
                self.external_embed_q7 = Some(match self.external_embed_q7 {
                    Some(cur_ext)
                        if mean_obs < 96
                            && mask_out.occluded_frac_q8 < self.cfg.occlusion_cell_frac_q8 / 2 =>
                    {
                        ema_blend_embed_q7(&cur_ext, &obs_ext, self.cfg.template_ema_q8)
                    }
                    Some(cur_ext) => cur_ext,
                    None => obs_ext,
                });
            }
        }

        if let Some(pa) = self.phase_anchor.as_mut() {
            pa.age_frames = pa.age_frames.saturating_add(1);
        }

        // Keep mask aligned to the filtered target box.
        self.last_mask = mask_out.mask;
        self.state = TrackState::Locked;
        self.update_pdaf_and_reframe_state(optics);
        self.last_size_prior = self.compute_size_prior(optics);
    }

    fn enter_or_continue_coast(&mut self, step: &CoastStep<'_>, optics: &TrackerOptics) {
        let (dx, dy) = step.shift;
        self.occluded_us = self.occluded_us.saturating_add(step.dt_us);
        self.since_meas_us = self.since_meas_us.saturating_add(step.dt_us);
        let max_coast_us = u64::from(self.cfg.max_coast_ms) * 1_000;
        if self.occluded_us > max_coast_us {
            self.drop_active_track(TrackState::Lost);
            return;
        }

        // CRITICAL INVARIANT: `self.track_id`, `self.template`, `self.parent_template`,
        // `self.locked_scale_q16`, and `self.phase_anchor` remain 100% FROZEN while occluded!
        self.state = TrackState::CoastingOccluded;
        self.target_box = step.pred_box;
        self.anchor = anchor_from_rel(step.pred_box, self.anchor_rel_q15);
        self.head_or_face_box = self.head_or_face_box.map(|b| translate_rect(b, dx, dy));
        self.person_box = self.person_box.map(|b| translate_rect(b, dx, dy));
        self.left_eye = self.left_eye.map(|e| translate_eye(e, dx, dy));
        self.right_eye = self.right_eye.map(|e| translate_eye(e, dx, dy));
        self.appearance_sim_q15 = step.obs_sim_q15;

        // Smooth confidence decay across `max_coast_ms` (never zero while still coasting).
        let decay_q8 = (self.occluded_us * 160)
            .checked_div(max_coast_us)
            .map_or(128, |q| 256u64.saturating_sub(q).max(64));
        self.confidence_q16 = ((u64::from(self.confidence_q16) * decay_q8) >> 8)
            .max(4_096)
            .min(u64::from(Q16_ONE)) as u16;

        // Expose high `obstacle_ignore` and suppressed `subject_weight` over the blocked ROI
        // so downstream `af/core` never grabs phase/contrast off the passing pole/passerby.
        if step.obs_mask.roi.is_valid() {
            let mut m = *step.obs_mask;
            for i in 0..m.obstacle_ignore.len() {
                m.obstacle_ignore[i] = m.obstacle_ignore[i].max(200);
                m.subject_weight[i] =
                    combine_subject_obstacle_q8(m.subject_weight[i], m.obstacle_ignore[i]);
            }
            self.last_mask = m;
        } else {
            self.last_mask = SubjectMaskGrid {
                roi: step.pred_box,
                subject_weight: [0; 256],
                obstacle_ignore: [255; 256],
            };
        }
        // Never borrow cross-zone phase while blocked.
        self.last_cross_zone = CrossZoneLink::EMPTY;
        self.update_pdaf_and_reframe_state(optics);
        self.last_size_prior = self.compute_size_prior(optics);
    }

    /// Updates `frames_since_inner_pdaf` and transitions `Locked <-> Reframed` when unoccluded.
    fn update_pdaf_and_reframe_state(&mut self, optics: &TrackerOptics) -> bool {
        let in_pdaf = optics
            .pdaf_coverage_rect
            .is_some_and(|r| r.contains_point(self.anchor));
        if in_pdaf {
            self.ever_in_pdaf = true;
            self.frames_since_inner_pdaf = 0;
        } else {
            self.frames_since_inner_pdaf = self.frames_since_inner_pdaf.saturating_add(1);
        }

        if self.state != TrackState::CoastingOccluded && self.state.has_active_track() {
            let gx = i64::from(self.kalman.accum_gyro_shift_q16[0]);
            let gy = i64::from(self.kalman.accum_gyro_shift_q16[1]);
            let gyro_mag = ((gx * gx + gy * gy) as u128).isqrt() as u64;
            let obs_dx = i64::from(self.anchor.x_q16) - i64::from(self.lock_anchor.x_q16);
            let obs_dy = i64::from(self.anchor.y_q16) - i64::from(self.lock_anchor.y_q16);
            let obs_mag = ((obs_dx * obs_dx + obs_dy * obs_dy) as u128).isqrt() as u64;
            let thr = u64::from(self.cfg.reframe_shift_thr_q16);
            // Gyro-consistent camera reframe: `dot(gyro_shift, obs_shift) > 0` and both >= thr.
            // Non-semantic taps additionally require positive gyro motion to enter `Reframed` when
            // leaving `pdaf_coverage_rect` so stationary motion never fabricates a camera reframe.
            let dot = gx * obs_dx + gy * obs_dy;
            let gyro_aligned = dot > 0 && gyro_mag >= thr && obs_mag >= thr * 3 / 4;
            let left_inner_pdaf = self.ever_in_pdaf
                && !in_pdaf
                && obs_mag >= thr / 2
                && (!self.tap_regime.is_non_semantic() || (dot > 0 && gyro_mag >= thr / 2));
            self.state = if gyro_aligned || left_inner_pdaf {
                TrackState::Reframed
            } else {
                TrackState::Locked
            };
        }
        in_pdaf
    }

    fn compute_size_prior(&self, optics: &TrackerOptics) -> SizeDistancePrior {
        let Some(kind) = self.target_kind else {
            return SizeDistancePrior::NONE;
        };
        if !self.state.has_active_track() || !self.target_box.is_valid() {
            return SizeDistancePrior::NONE;
        }
        estimate_size_distance_prior(
            &SizePriorInput {
                kind,
                target_box: self.target_box,
                head_or_face_box: self.head_or_face_box,
                person_box: self.person_box,
                left_eye: self.left_eye,
                right_eye: self.right_eye,
                track_conf_q16: self.confidence_q16,
                phase_anchor: self.phase_anchor,
            },
            optics,
        )
    }

    /// When a tracked `Face`/`Head` moves past an active foreground obstacle (fence wires, slats,
    /// pillar edge), translating the cached `16×16` mask with the subject slides its obstacle
    /// holes off the stationary bars between detections (and Kalman smoothing offsets `target_box`
    /// from the measured crop). Re-align the `16×16` mask cells directly against `frame` over
    /// `self.target_box` and drop any propagated cross-zone anchor that slid onto a sharp edge.
    fn realign_moving_obstacle_mask(&mut self, frame: &FrameView<'_>) -> u64 {
        if !matches!(self.state, TrackState::Locked | TrackState::Reframed)
            || !matches!(
                self.target_kind,
                Some(TargetKind::Face) | Some(TargetKind::Head)
            )
            || !self.template.valid
            || !self.target_box.is_valid()
            || self.last_mask.mean_obstacle_q8() < 48
        {
            return 0;
        }
        let [vx, vy] = self.kalman.velocity_q16_per_s();
        if vx.abs() < 1_638 && vy.abs() < 1_638 && self.last_mask.roi == self.target_box {
            return 0;
        }

        let roi = self.target_box;
        let x0 = u32::from(roi.x0_q16);
        let y0 = u32::from(roi.y0_q16);
        let w = u32::from(roi.width_q16());
        let h = u32::from(roi.height_q16());
        let ref_yuv = self.template.mean_ycbcr;
        let mut dists = [0u16; 256];
        let mut clean_n = 0usize;
        for r in 0..16usize {
            let py = (y0 + (h * (2 * r as u32 + 1)) / 32).min(65_535) as u16;
            for c in 0..16usize {
                let px = (x0 + (w * (2 * c as u32 + 1)) / 32).min(65_535) as u16;
                let d = ycbcr_dist(frame.sample_ycbcr_q16(px, py), ref_yuv).min(u32::from(u16::MAX))
                    as u16;
                dists[r * 16 + c] = d;
                if d <= 36 {
                    clean_n += 1;
                }
            }
        }
        // Only overwrite when enough clean face cells remain so downstream Kish-effective support
        // never collapses into an unmasked full-box fallback. When `>= 16` strictly interior
        // (1-cell-eroded) clean cells exist, also zero `subject_weight` on cells immediately
        // touching an obstacle cell to eliminate sub-pixel wire/slat bleed into phase & contrast
        // reads (without inflating `obstacle_ignore` occupancy).
        if clean_n >= 8 {
            let mut core_clean_n = 0usize;
            for r in 0..16usize {
                for c in 0..16usize {
                    let i = r * 16 + c;
                    if dists[i] <= 28
                        && (r == 0 || dists[i - 16] <= 44)
                        && (r == 15 || dists[i + 16] <= 44)
                        && (c == 0 || dists[i - 1] <= 44)
                        && (c == 15 || dists[i + 1] <= 44)
                    {
                        core_clean_n += 1;
                    }
                }
            }
            let erode = core_clean_n >= 16;
            for r in 0..16usize {
                for c in 0..16usize {
                    let i = r * 16 + c;
                    let d = dists[i];
                    if d > 44 {
                        self.last_mask.subject_weight[i] = 0;
                        self.last_mask.obstacle_ignore[i] =
                            self.last_mask.obstacle_ignore[i].max(220);
                    } else if erode
                        && ((r > 0 && dists[i - 16] > 44)
                            || (r < 15 && dists[i + 16] > 44)
                            || (c > 0 && dists[i - 1] > 44)
                            || (c < 15 && dists[i + 1] > 44))
                    {
                        self.last_mask.subject_weight[i] = 0;
                    } else if d <= 28
                        && (self.last_mask.obstacle_ignore[i] >= 120
                            || self.last_mask.subject_weight[i] == 0)
                    {
                        self.last_mask.obstacle_ignore[i] = 0;
                        self.last_mask.subject_weight[i] =
                            self.last_mask.subject_weight[i].max(220);
                    }
                }
            }
            self.last_mask.roi = roi;
        }

        let mut cyc = CYC_MASK_REALIGN_16X16;
        if !self.last_cross_zone.is_empty() {
            let mut kept = CrossZoneLink::EMPTY;
            for a in self.last_cross_zone.as_slice() {
                let c = frame.sample_ycbcr_q16(a.center.x_q16, a.center.y_q16);
                if point_neighbors_match(frame, a.center, c, 32) {
                    kept.anchors[kept.count as usize] = *a;
                    kept.count += 1;
                }
            }
            self.last_cross_zone = kept;
            cyc = cyc.saturating_add(CYC_CROSS_ZONE_CHECK);
        }
        cyc
    }

    /// Populates up to `K = 4` verified same-subject inner-phase sub-tile anchors inside
    /// `optics.pdaf_coverage_rect` when the primary focus anchor lies in the phase-blind outer zone.
    fn refresh_cross_zone(&mut self, frame: &FrameView<'_>, optics: &TrackerOptics) -> u64 {
        self.last_cross_zone = CrossZoneLink::EMPTY;
        if !matches!(self.state, TrackState::Locked | TrackState::Reframed)
            || !self.target_box.is_valid()
        {
            return 0;
        }
        let Some(pdaf_rect) = optics.pdaf_coverage_rect else {
            return 0;
        };
        if pdaf_rect.contains_point(self.anchor) {
            return 0;
        }

        self.last_cross_zone = build_cross_zone_link(
            frame,
            optics,
            pdaf_rect,
            &CrossZoneQuery {
                anchor: self.anchor,
                target_box: self.target_box,
                person_box: self.person_box,
                tap_regime: self.tap_regime,
                mask: &self.last_mask,
                template: &self.template,
                track_conf_q16: self.confidence_q16,
                min_conf_q16: self.cfg.min_cross_zone_conf_q16,
            },
        );
        CYC_CROSS_ZONE_BUILD
    }

    fn build_output(
        &self,
        optics: &TrackerOptics,
        whip_pan_reset: bool,
        ran_detection: bool,
        work: BackendWork,
        backend_sram: u32,
    ) -> TrackerOutput {
        let active = self.state.has_active_track();
        let (reframe_cosine_q15, reframe_depth_ratio_q15, in_pdaf_zone) = if active {
            let in_p = optics
                .pdaf_coverage_rect
                .is_some_and(|r| r.contains_point(self.anchor));
            // Bound `reframe_cosine` / `reframe_depth_ratio` by actual integrated gyro rotation
            // (`A2`): on a stationary camera (`accum_gyro_shift == 0`), visual displacement or
            // lateral subject motion never fabricates a spurious 3D reframe cosine shift, while
            // genuine gyro-driven focus-and-reframe uses exact pinhole ray trigonometry.
            let reframe_pt = gyro_bounded_reframe_anchor(
                self.lock_anchor,
                self.anchor,
                self.kalman.accum_gyro_shift_q16,
            );
            let (rcos, rratio) = if reframe_pt == self.lock_anchor {
                (Q15_UNIT, Q15_UNIT)
            } else {
                let ray = compute_ray_pair(self.lock_anchor, reframe_pt, optics);
                (ray.cos_delta_q15, ray.depth_ratio_q15)
            };
            (rcos, rratio, in_p)
        } else {
            (Q15_UNIT, Q15_UNIT, false)
        };
        let scaled_cycles = ((u128::from(work.cycles_est)
            * u128::from(self.cfg.isa_cycle_permille))
        .div_ceil(1_000))
        .min(u128::from(u64::MAX)) as u64;
        let total_sram = Self::state_sram_bytes().saturating_add(backend_sram);
        let cost = TrackerCost::from_cycles(
            scaled_cycles,
            work.active_macs,
            total_sram,
            self.cfg.core_mhz,
            self.cfg.active_power_mw,
        );
        let occluded_ms = if self.state == TrackState::CoastingOccluded {
            ((self.occluded_us + 500) / 1_000).min(u64::from(u32::MAX)) as u32
        } else {
            0
        };

        TrackerOutput {
            state: self.state,
            track_id: if active { self.track_id } else { 0 },
            target_kind: if active { self.target_kind } else { None },
            tap_regime: self.tap_regime,
            target_box: if active {
                self.target_box
            } else {
                RectQ16::EMPTY
            },
            anchor: if active {
                self.anchor
            } else {
                PointQ16::CENTER
            },
            person_box: if active { self.person_box } else { None },
            velocity_q16_per_s: if active {
                self.kalman.velocity_q16_per_s()
            } else {
                [0, 0]
            },
            confidence_q16: if active { self.confidence_q16 } else { 0 },
            appearance_sim_q15: if active { self.appearance_sim_q15 } else { 0 },
            mask: if active {
                self.last_mask
            } else {
                SubjectMaskGrid::EMPTY
            },
            cross_zone: if active {
                self.last_cross_zone
            } else {
                CrossZoneLink::EMPTY
            },
            size_prior: if active {
                self.last_size_prior
            } else {
                SizeDistancePrior::NONE
            },
            reframe_cosine_q15,
            reframe_depth_ratio_q15,
            in_pdaf_zone,
            frames_since_inner_pdaf: if active {
                self.frames_since_inner_pdaf
            } else {
                0
            },
            occluded_ms,
            whip_pan_reset,
            ran_detection,
            cost,
        }
    }
}

// ============================================================================
// Pure helper functions: hierarchy expansion, priority, eye hysteresis,
// appearance gating, and geodesic/torso CrossZoneLink generation
// ============================================================================

fn resolve_tap_init_box(tap: TapRequest) -> Result<RectQ16, TrackerError> {
    match tap {
        TapRequest::Point {
            point,
            initial_side_q16,
        } => {
            let side = i32::from(initial_side_q16.max(512));
            Ok(RectQ16::from_center_size_clamped(
                i32::from(point.x_q16),
                i32::from(point.y_q16),
                side,
                side,
                4,
            ))
        }
        TapRequest::Box(rect) => {
            if !rect.is_valid() {
                return Err(TrackerError::InvalidRect(
                    "tap box requires x0 < x1, y0 < y1",
                ));
            }
            Ok(rect)
        }
    }
}

/// Expands candidates for semantic tap hit-testing, also exposing an implicit `Person` target when
/// a `Face`/`Head` candidate carries a linked `person_box` without a separate `Person` entry (so
/// tapping a subject's torso/jacket binds cleanly to `SemanticTap(Person)`).
fn expand_candidates_for_tap(
    cands: &[SubjectCandidate],
    out: &mut [ExpandedTarget; MAX_EXPANDED],
) -> usize {
    let mut n = expand_candidates(cands, out);
    for c in cands {
        if n >= MAX_EXPANDED {
            break;
        }
        if matches!(c.kind, TargetKind::Face | TargetKind::Head) {
            if let Some(pb) = c.person_box.filter(|r| r.is_valid()) {
                let already = out
                    .get(..n)
                    .unwrap_or(&[])
                    .iter()
                    .any(|e| e.kind == TargetKind::Person && e.bbox.iou_q16(pb) >= 39_321);
                if !already {
                    out[n] = ExpandedTarget {
                        kind: TargetKind::Person,
                        bbox: pb,
                        anchor: TargetKind::Person.default_anchor(pb),
                        score_q16: c.score_q16,
                        head_or_face_box: Some(c.bbox),
                        person_box: Some(pb),
                        left_eye: c.left_eye,
                        right_eye: c.right_eye,
                        embed_q7: c.embed_q7,
                    };
                    n += 1;
                }
            }
        }
    }
    n
}

/// Binds a user [`TapRequest`] to the most specific containing / tightly overlapping verified
/// semantic `Eye`/`Face`/`Head`/`Person` candidate, ignoring higher-confidence distractors
/// elsewhere in the frame and rejecting background taps just outside a subject's boundary.
fn select_semantic_tap_target(
    frame: &FrameView<'_>,
    tap: TapRequest,
    targets: &[ExpandedTarget],
) -> Option<ExpandedTarget> {
    let mut best: Option<(u8, u64, ExpandedTarget)> = None;
    for &t in targets {
        if !t.kind.is_human_part() || t.score_q16 < MIN_ACQUIRE_SCORE_Q16 || !t.bbox.is_valid() {
            continue;
        }
        let tier = t.kind.cascade_tier();
        let rank_opt: Option<u64> = match tap {
            TapRequest::Point { point, .. } => {
                let hit = match t.kind {
                    TargetKind::Eye(_) => {
                        let padded_eye = t.bbox.expanded_q8(48).contains_point(point);
                        let inside_parent =
                            t.head_or_face_box.is_none_or(|hb| hb.contains_point(point));
                        padded_eye && inside_parent
                    }
                    TargetKind::Face | TargetKind::Head => t.bbox.contains_point(point),
                    TargetKind::Person => {
                        // Exclude empty background corners beside the head above the shoulder line,
                        // and verify a below-head tap actually lands on the person's garment color
                        // (not a distinct object/background inside a loose `person_box` rectangle).
                        let in_silhouette = t.head_or_face_box.is_none_or(|hb| {
                            if hb.contains_point(point) {
                                return true;
                            }
                            if point.y_q16 < hb.y1_q16 {
                                return false;
                            }
                            sample_torso_signature(frame, hb, t.bbox).is_none_or(|chest| {
                                let tap_yuv = frame.sample_ycbcr_q16(point.x_q16, point.y_q16);
                                ycbcr_dist(tap_yuv, chest) <= 48
                            })
                        });
                        t.bbox.contains_point(point) && in_silhouette
                    }
                    TargetKind::GenericTap => false,
                };
                if !hit {
                    None
                } else {
                    // Within the same tier, prefer the tightest enclosing box centered near `point`
                    // (never let a larger/higher-score background overlap beat the tapped person!).
                    let c = t.bbox.center();
                    let hw = u64::from(t.bbox.width_q16().max(2)) / 2;
                    let hh = u64::from(t.bbox.height_q16().max(2)) / 2;
                    let nx =
                        ((u64::from(point.x_q16.abs_diff(c.x_q16)) << 14) / hw.max(1)).min(32_768);
                    let ny =
                        ((u64::from(point.y_q16.abs_diff(c.y_q16)) << 14) / hh.max(1)).min(32_768);
                    let centered = 65_536u64.saturating_sub(nx + ny);
                    let scale = t.bbox.area_u64().isqrt().min(65_535);
                    let tightness = 65_535u64.saturating_sub(scale);
                    Some(centered * 4 + tightness * 3 + u64::from(t.score_q16) / 4)
                }
            }
            TapRequest::Box(rect) => {
                // An explicit drawn box already fixes the user's exact framing; promote to
                // `SemanticTap` only when the box tightly frames a semantic subject (`IoU >= 0.72`)
                // so a warm tungsten tabletop or wooden wall never triggers a bogus `Face` prior.
                let iou = t.bbox.iou_q16(rect);
                let parent_iou = t.head_or_face_box.map_or(0, |hb| hb.iou_q16(rect));
                let tight_hit = match t.kind {
                    TargetKind::Eye(_) => iou >= 47_186 || parent_iou >= 47_186,
                    TargetKind::Face | TargetKind::Head | TargetKind::Person => iou >= 47_186,
                    TargetKind::GenericTap => false,
                };
                if !tight_hit {
                    None
                } else {
                    let align = u64::from(iou.max(parent_iou));
                    Some(align * 4 + u64::from(t.score_q16) / 2)
                }
            }
        };

        if let Some(rank) = rank_opt {
            if best.is_none_or(|(bt, br, _)| (tier, rank) > (bt, br)) {
                best = Some((tier, rank, t));
            }
        }
    }
    best.map(|(_, _, t)| t)
}

/// Promotes a tapped `Face`/`Head` to an `Eye` on the SAME face when valid ocular landmarks are
/// detected, preferring the eye closer to the user's tap point when both eyes are present.
fn maybe_promote_tap_to_eye(
    base: ExpandedTarget,
    mask_out: &MaskEmbedOutput,
    tap_point: Option<PointQ16>,
) -> ExpandedTarget {
    if !matches!(base.kind, TargetKind::Face | TargetKind::Head) {
        return base;
    }
    let Some(pt) = tap_point else {
        return maybe_promote_to_eye(base, mask_out);
    };
    let pick = match (mask_out.left_eye, mask_out.right_eye) {
        (Some(l), Some(r)) => {
            let dl = l.center.dist_sq(pt);
            let dr = r.center.dist_sq(pt);
            if dl <= dr {
                Some(l)
            } else {
                Some(r)
            }
        }
        (Some(l), None) => Some(l),
        (None, Some(r)) => Some(r),
        (None, None) => None,
    };
    let Some(eye) = pick else {
        return base;
    };
    if eye.score_q16 < MIN_ACQUIRE_SCORE_Q16 || !eye.bbox.is_valid() {
        return base;
    }
    ExpandedTarget {
        kind: TargetKind::Eye(eye.side),
        bbox: eye.bbox,
        anchor: eye.center,
        score_q16: eye.score_q16,
        head_or_face_box: Some(base.bbox),
        person_box: base.person_box,
        left_eye: mask_out.left_eye,
        right_eye: mask_out.right_eye,
        embed_q7: base.embed_q7,
    }
}

/// Samples a compact upper-torso YCbCr color cue below `head_box` within `person_box` (returns
/// `None` when `person_box` has no distinct torso area below `head_box`).
fn sample_torso_signature(
    frame: &FrameView<'_>,
    head_box: RectQ16,
    person_box: RectQ16,
) -> Option<[i8; 3]> {
    if !person_box.is_valid() {
        return None;
    }
    let top = if head_box.is_valid() && head_box.area_u64() * 5 < person_box.area_u64() * 4 {
        head_box.y1_q16.max(person_box.y0_q16)
    } else {
        person_box
            .y0_q16
            .saturating_add(person_box.height_q16() / 4)
    };
    if person_box.y1_q16 <= top.saturating_add(512) {
        return None;
    }
    let span_y = u32::from(person_box.y1_q16 - top);
    let pw = u32::from(person_box.width_q16());
    let head_ref = if head_box.is_valid() && head_box.area_u64() * 5 < person_box.area_u64() * 4 {
        let hc = head_box.center();
        frame.sample_ycbcr_q16(hc.x_q16, hc.y_q16)
    } else {
        let hx = person_box.center().x_q16;
        let hy = (u32::from(person_box.y0_q16) + u32::from(person_box.height_q16()) / 5)
            .min(Q16_ONE) as u16;
        frame.sample_ycbcr_q16(hx, hy)
    };
    // On small distant faces (`span_y <= 1/6` frame height), `span_y / 3` is only a few pixels
    // below `head_box.y1` and can land on the shaded chin/neck; on larger boxes `span_y / 3` is
    // already deep on the chest (where skin chroma belongs to a crossing person's face, not neck).
    let small_torso = span_y <= Q16_ONE / 6;
    let is_outlier = |px: [i8; 3]| {
        let dc = (i16::from(head_ref[1]) - i16::from(px[1])).abs()
            + (i16::from(head_ref[2]) - i16::from(px[2])).abs();
        let dy = (i16::from(head_ref[0]) - i16::from(px[0])).abs();
        let is_skin = (-36..=-3).contains(&px[1]) && (8..=56).contains(&px[2]);
        let is_neck = small_torso && is_skin && dc <= 12 && dy <= 52;
        let is_glare = px[0] > 62 && px[1].unsigned_abs() < 6 && px[2].unsigned_abs() < 6;
        is_neck || is_glare
    };
    // Keep the canonical two-point upper-chest average whenever both points are clean garment
    // pixels (preserving tight crossover/distractor separation). Only when either point hits
    // chin/neck skin (tight wide-angle face box) or a bright achromatic wire/glare outlier do we
    // fall back to a filtered 3x3 upper-mid-torso median (still returning the original average
    // if fewer than 2 non-outlier pixels exist, preserving solid white or skin-toned garments).
    let sy = (u32::from(top) + span_y / 3).min(Q16_ONE) as u16;
    let sx0 = (u32::from(person_box.x0_q16) + (pw * 3) / 8).min(Q16_ONE) as u16;
    let sx1 = (u32::from(person_box.x0_q16) + (pw * 5) / 8).min(Q16_ONE) as u16;
    let a = frame.sample_ycbcr_q16(sx0, sy);
    let b = frame.sample_ycbcr_q16(sx1, sy);
    let avg = [
        ((i16::from(a[0]) + i16::from(b[0])) / 2) as i8,
        ((i16::from(a[1]) + i16::from(b[1])) / 2) as i8,
        ((i16::from(a[2]) + i16::from(b[2])) / 2) as i8,
    ];
    if !is_outlier(a) && !is_outlier(b) {
        return Some(avg);
    }
    let mut filt = [[0i8; 3]; 9];
    let mut n_filt = 0usize;
    for ry in [3u32, 4, 5] {
        let gy = (u32::from(top) + (span_y * ry) / 8).min(Q16_ONE) as u16;
        for rx in [3u32, 4, 5] {
            let gx = (u32::from(person_box.x0_q16) + (pw * rx) / 8).min(Q16_ONE) as u16;
            let px = frame.sample_ycbcr_q16(gx, gy);
            if !is_outlier(px) {
                filt[n_filt] = px;
                n_filt += 1;
            }
        }
    }
    if n_filt < 2 {
        return Some(avg);
    }
    let src = filt.get(..n_filt).unwrap_or(&filt);
    let median_ch = |ch: usize| -> i8 {
        let mut buf = [0i8; 9];
        let n = src.len();
        for (i, px) in src.iter().enumerate() {
            let v = px[ch];
            let mut j = i;
            while j > 0 && buf[j - 1] > v {
                buf[j] = buf[j - 1];
                j -= 1;
            }
            buf[j] = v;
        }
        buf[n / 2]
    };
    Some([median_ch(0), median_ch(1), median_ch(2)])
}

/// Bounds effective reframe anchor displacement by actual integrated camera gyro shift (`A2`) so
/// stationary camera noise or lateral subject motion never fabricates a spurious `reframe_cosine`
/// or `reframe_depth_ratio`, while true gyro-driven focus-and-reframe returns exact `cur_anchor`.
#[inline]
fn gyro_bounded_reframe_anchor(
    lock_anchor: PointQ16,
    cur_anchor: PointQ16,
    accum_gyro_q16: [i32; 2],
) -> PointQ16 {
    let gx = i64::from(accum_gyro_q16[0]);
    let gy = i64::from(accum_gyro_q16[1]);
    let g2 = (gx * gx + gy * gy) as u128;
    // Ignore sub-pixel gyro noise (`< 64 Q16 ≈ 0.6 px` on 640-wide frame).
    if g2 < 64 * 64 {
        return lock_anchor;
    }
    let odx = i64::from(cur_anchor.x_q16) - i64::from(lock_anchor.x_q16);
    let ody = i64::from(cur_anchor.y_q16) - i64::from(lock_anchor.y_q16);
    if gx * odx + gy * ody <= 0 {
        return lock_anchor;
    }
    let o2 = (odx * odx + ody * ody) as u128;
    let gyro_mag = g2.isqrt() as i64;
    // Allow 25% rectilinear sec²(θ) perspective expansion beyond linear integrated shift; clamp
    // any excess non-gyro visual excursion cleanly.
    let max_obs = (gyro_mag * 5) / 4 + 256;
    if o2 <= (max_obs as u128) * (max_obs as u128) {
        return cur_anchor;
    }
    let obs_mag = (o2.isqrt() as i64).max(1);
    let bx = (i64::from(lock_anchor.x_q16) + (odx * max_obs) / obs_mag).clamp(0, i64::from(Q16_ONE))
        as u16;
    let by = (i64::from(lock_anchor.y_q16) + (ody * max_obs) / obs_mag).clamp(0, i64::from(Q16_ONE))
        as u16;
    PointQ16::new(bx, by)
}

fn expand_candidates(
    cands: &[SubjectCandidate],
    out: &mut [ExpandedTarget; MAX_EXPANDED],
) -> usize {
    let mut n = 0usize;
    for c in cands {
        if !c.bbox.is_valid() || c.score_q16 == 0 {
            continue;
        }
        // Emit embedded Eye keypoints on Face/Head candidates as top-tier Eye targets.
        if matches!(c.kind, TargetKind::Face | TargetKind::Head) {
            let parent_hf = Some(c.bbox);
            for eye in [c.left_eye, c.right_eye].into_iter().flatten() {
                if n < MAX_EXPANDED && eye.bbox.is_valid() && eye.score_q16 > 0 {
                    out[n] = ExpandedTarget {
                        kind: TargetKind::Eye(eye.side),
                        bbox: eye.bbox,
                        anchor: eye.center,
                        score_q16: eye.score_q16,
                        head_or_face_box: parent_hf,
                        person_box: c.person_box,
                        left_eye: c.left_eye,
                        right_eye: c.right_eye,
                        embed_q7: c.embed_q7,
                    };
                    n += 1;
                }
            }
        }
        if n >= MAX_EXPANDED {
            break;
        }
        // For standalone Eye candidates, pair left/right keypoints belonging to the same face/head.
        let (mut le, mut re) = (c.left_eye, c.right_eye);
        if let TargetKind::Eye(side) = c.kind {
            let self_kp = EyeKeypoint {
                side,
                center: c.bbox.center(),
                bbox: c.bbox,
                score_q16: c.score_q16,
            };
            match side {
                EyeSide::Left => le = Some(le.unwrap_or(self_kp)),
                EyeSide::Right => re = Some(re.unwrap_or(self_kp)),
            }
            if let Some(hb) = c.head_or_face_box {
                for sib in cands {
                    if sib.kind == TargetKind::Eye(side.other())
                        && sib.bbox.is_valid()
                        && sib.bbox.overlap_fraction_q16(hb) >= 32_768
                    {
                        let sib_kp = EyeKeypoint {
                            side: side.other(),
                            center: sib.bbox.center(),
                            bbox: sib.bbox,
                            score_q16: sib.score_q16,
                        };
                        match side.other() {
                            EyeSide::Left => le = Some(le.unwrap_or(sib_kp)),
                            EyeSide::Right => re = Some(re.unwrap_or(sib_kp)),
                        }
                        break;
                    }
                }
            }
        }

        out[n] = ExpandedTarget {
            kind: c.kind,
            bbox: c.bbox,
            anchor: c.kind.default_anchor(c.bbox),
            score_q16: c.score_q16,
            head_or_face_box: c.head_or_face_box.or(match c.kind {
                TargetKind::Face | TargetKind::Head => Some(c.bbox),
                _ => None,
            }),
            person_box: c.person_box.or(match c.kind {
                TargetKind::Person => Some(c.bbox),
                _ => None,
            }),
            left_eye: le,
            right_eye: re,
            embed_q7: c.embed_q7,
        };
        n += 1;
    }
    n
}

/// Apparent eye prominence score (`Q16`) combining detection score and apparent eye size
/// (larger apparent eye box = nearer eye on a 3/4 portrait).
#[inline]
fn eye_prominence_q16(e: &ExpandedTarget) -> u16 {
    let eye_scale = e.bbox.area_u64().isqrt().min(u64::from(Q16_ONE)) as u32;
    // Scale relative to parent face/head width when available so nearer eye wins cleanly.
    let rel_size_q16 = if let Some(hb) = e.head_or_face_box {
        let hs = hb.width_q16().max(1) as u32;
        ((eye_scale * 65_535) / hs).min(65_535)
    } else {
        (eye_scale * 4).min(65_535)
    };
    ((u32::from(e.score_q16) * 3 + rel_size_q16 * 2) / 5).min(Q16_ONE) as u16
}

/// Selects the initial target using strict `Eye -> Face -> Head -> Person` cascade priority;
/// within the highest present tier, prefers the nearest subject (largest apparent angular size),
/// breaking same-face eye ties by nearer eye prominence + center proximity.
fn select_initial_target(targets: &[ExpandedTarget]) -> Option<ExpandedTarget> {
    let mut top_tier = 0u8;
    for t in targets {
        if t.score_q16 >= MIN_ACQUIRE_SCORE_Q16 && t.bbox.is_valid() {
            let tier = t.kind.cascade_tier();
            if tier > top_tier {
                top_tier = tier;
            }
        }
    }
    if top_tier == 0 {
        return None;
    }

    let mut best: Option<(u64, ExpandedTarget)> = None;
    for &t in targets {
        if t.score_q16 < MIN_ACQUIRE_SCORE_Q16 || t.kind.cascade_tier() != top_tier {
            continue;
        }
        // Apparent subject proximity from parent head/face (or own box) geometric scale.
        let subj_scale = t.identity_box().area_u64().isqrt().min(65_535);
        let own_scale = t.bbox.area_u64().isqrt().min(65_535);
        let dx = u64::from(t.anchor.x_q16.abs_diff(Q16_HALF));
        let dy = u64::from(t.anchor.y_q16.abs_diff(Q16_HALF));
        let center_q16 = 65_535u64.saturating_sub((dx + dy).min(65_535));

        // Proximity (size) dominates to lock the nearest subject & nearest eye; confidence and
        // mild center preference resolve equidistant subjects and frontal L/R eye pairs.
        let rank = if matches!(t.kind, TargetKind::Eye(_)) {
            subj_scale * 4 + own_scale * 3 + u64::from(t.score_q16) * 2 + center_q16 / 4
        } else {
            subj_scale * 4 + u64::from(t.score_q16) * 2 + center_q16 / 2
        };
        if best.is_none_or(|(br, _)| rank > br) {
            best = Some((rank, t));
        }
    }
    best.map(|(_, t)| t)
}

fn maybe_promote_to_eye(base: ExpandedTarget, mask_out: &MaskEmbedOutput) -> ExpandedTarget {
    if !matches!(base.kind, TargetKind::Face | TargetKind::Head) {
        return base;
    }
    let pick = match (mask_out.left_eye, mask_out.right_eye) {
        (Some(l), Some(r)) => {
            let lr = u64::from(l.score_q16) * 2
                + l.bbox.area_u64().isqrt() * 3
                + (65_535 - u64::from(l.center.x_q16.abs_diff(Q16_HALF))) / 8;
            let rr = u64::from(r.score_q16) * 2
                + r.bbox.area_u64().isqrt() * 3
                + (65_535 - u64::from(r.center.x_q16.abs_diff(Q16_HALF))) / 8;
            if lr >= rr {
                Some(l)
            } else {
                Some(r)
            }
        }
        (Some(l), None) => Some(l),
        (None, Some(r)) => Some(r),
        (None, None) => None,
    };
    let Some(eye) = pick else {
        return base;
    };
    if eye.score_q16 < MIN_ACQUIRE_SCORE_Q16 || !eye.bbox.is_valid() {
        return base;
    }
    ExpandedTarget {
        kind: TargetKind::Eye(eye.side),
        bbox: eye.bbox,
        anchor: eye.center,
        score_q16: eye.score_q16,
        head_or_face_box: Some(base.bbox),
        person_box: base.person_box,
        left_eye: mask_out.left_eye,
        right_eye: mask_out.right_eye,
        embed_q7: base.embed_q7,
    }
}

fn find_same_face_eye(
    expanded: &[ExpandedTarget],
    side: EyeSide,
    pred_id_box: RectQ16,
    max_dist_sq: u64,
) -> Option<ExpandedTarget> {
    let pred_c = pred_id_box.center();
    let mut best: Option<(u16, ExpandedTarget)> = None;
    for &t in expanded {
        if t.kind != TargetKind::Eye(side) || t.score_q16 < MIN_MAINTAIN_SCORE_Q16 {
            continue;
        }
        let idb = t.identity_box();
        if idb.center().dist_sq(pred_c) <= max_dist_sq || idb.iou_q16(pred_id_box) >= 8_192 {
            let pr = eye_prominence_q16(&t);
            if best.is_none_or(|(bp, _)| pr > bp) {
                best = Some((pr, t));
            }
        }
    }
    best.map(|(_, t)| t)
}

fn template_color_compatible(
    reference: &AppearanceTemplate,
    obs: &AppearanceTemplate,
    strict: bool,
) -> bool {
    if !reference.valid || !obs.valid {
        return false;
    }
    let mad_sum = u32::from(reference.mad_ycbcr[0])
        + u32::from(reference.mad_ycbcr[1])
        + u32::from(reference.mad_ycbcr[2]);
    let max_mean_dist = if strict {
        mad_sum * 3 / 2 + 38
    } else {
        mad_sum * 2 + 52
    };
    ycbcr_dist(reference.mean_ycbcr, obs.mean_ycbcr) <= max_mean_dist
}

#[inline]
fn compute_anchor_rel(bbox: RectQ16, anchor: PointQ16) -> [i32; 2] {
    let c = bbox.center();
    let w = i64::from(bbox.width_q16().max(1));
    let h = i64::from(bbox.height_q16().max(1));
    let rx =
        (((i64::from(anchor.x_q16) - i64::from(c.x_q16)) << 15) / w).clamp(-16_384, 16_384) as i32;
    let ry =
        (((i64::from(anchor.y_q16) - i64::from(c.y_q16)) << 15) / h).clamp(-16_384, 16_384) as i32;
    [rx, ry]
}

#[inline]
fn anchor_from_rel(bbox: RectQ16, rel_q15: [i32; 2]) -> PointQ16 {
    let c = bbox.center();
    let dx = ((i64::from(rel_q15[0]) * i64::from(bbox.width_q16())) >> 15) as i32;
    let dy = ((i64::from(rel_q15[1]) * i64::from(bbox.height_q16())) >> 15) as i32;
    let x = (i32::from(c.x_q16) + dx)
        .max(i32::from(bbox.x0_q16))
        .min(i32::from(bbox.x1_q16)) as u16;
    let y = (i32::from(c.y_q16) + dy)
        .max(i32::from(bbox.y0_q16))
        .min(i32::from(bbox.y1_q16)) as u16;
    PointQ16::new(x, y)
}

#[inline]
fn translate_rect(r: RectQ16, dx: i32, dy: i32) -> RectQ16 {
    if !r.is_valid() {
        return r;
    }
    let c = r.center();
    RectQ16::from_center_size_clamped(
        i32::from(c.x_q16).saturating_add(dx),
        i32::from(c.y_q16).saturating_add(dy),
        i32::from(r.width_q16()),
        i32::from(r.height_q16()),
        2,
    )
}

/// Translates `r` by `(dx, dy)` and clips against the physical `[0, Q16_ONE]` sensor border
/// without pushing the trailing edge back into the frame when the leading edge exits.
#[inline]
fn translate_rect_clipped(r: RectQ16, dx: i32, dy: i32) -> Option<RectQ16> {
    if !r.is_valid() {
        return None;
    }
    let hi = Q16_ONE as i32;
    let x0 = i32::from(r.x0_q16).saturating_add(dx).clamp(0, hi) as u16;
    let y0 = i32::from(r.y0_q16).saturating_add(dy).clamp(0, hi) as u16;
    let x1 = i32::from(r.x1_q16).saturating_add(dx).clamp(0, hi) as u16;
    let y1 = i32::from(r.y1_q16).saturating_add(dy).clamp(0, hi) as u16;
    RectQ16::new(x0, y0, x1, y1).ok()
}

#[inline]
fn translate_eye(e: EyeKeypoint, dx: i32, dy: i32) -> EyeKeypoint {
    let cx = i32::from(e.center.x_q16)
        .saturating_add(dx)
        .clamp(0, Q16_ONE as i32) as u16;
    let cy = i32::from(e.center.y_q16)
        .saturating_add(dy)
        .clamp(0, Q16_ONE as i32) as u16;
    EyeKeypoint {
        side: e.side,
        center: PointQ16::new(cx, cy),
        bbox: translate_rect(e.bbox, dx, dy),
        score_q16: e.score_q16,
    }
}

struct CrossZoneQuery<'a> {
    anchor: PointQ16,
    target_box: RectQ16,
    person_box: Option<RectQ16>,
    tap_regime: TapRegime,
    mask: &'a SubjectMaskGrid,
    template: &'a AppearanceTemplate,
    track_conf_q16: u16,
    min_conf_q16: u16,
}

/// Translates cached [`CrossZoneLink`] anchors across a zero-pixel gyro+Kalman propagation step,
/// dropping any anchor that exits `pdaf_coverage_rect` (or whose backing torso/mask left the zone),
/// re-indexing surviving anchors onto `optics.pdaf_grid_{rows,cols}` with same-tile deduplication,
/// and recomputing 3D ray angle/tilt/depth-ratio metrics relative to `new_anchor`.
fn propagate_cross_zone_link(
    prev: &CrossZoneLink,
    new_anchor: PointQ16,
    new_person_box: Option<RectQ16>,
    new_mask_roi: RectQ16,
    optics: &TrackerOptics,
    gyro: GyroSample,
    vel_shift_q16: (i32, i32),
) -> CrossZoneLink {
    let Some(pdaf_rect) = optics.pdaf_coverage_rect else {
        return CrossZoneLink::EMPTY;
    };
    if !pdaf_rect.is_valid() {
        return CrossZoneLink::EMPTY;
    }
    let rows = u32::from(optics.pdaf_grid_rows.clamp(1, 16));
    let cols = u32::from(optics.pdaf_grid_cols.clamp(1, 16));
    let pw = u32::from(pdaf_rect.width_q16().max(1));
    let ph = u32::from(pdaf_rect.height_q16().max(1));
    let px0 = i32::from(pdaf_rect.x0_q16);
    let px1 = i32::from(pdaf_rect.x1_q16);
    let py0 = i32::from(pdaf_rect.y0_q16);
    let py1 = i32::from(pdaf_rect.y1_q16);

    let mut out = CrossZoneLink::EMPTY;
    for a in prev.as_slice() {
        // Compute exact local perspective gyro shift at this anchor + shared world velocity.
        let (gx, gy) = predict_gyro_shift_q16(a.center, optics, gyro);
        let adx = gx.saturating_add(vel_shift_q16.0);
        let ady = gy.saturating_add(vel_shift_q16.1);
        let scx = i32::from(a.center.x_q16).saturating_add(adx);
        let scy = i32::from(a.center.y_q16).saturating_add(ady);

        // Strictly drop anchors that panned outside `pdaf_coverage_rect` (exclusive upper edge
        // when `scx >= px1` prevents pinning onto the boundary edge over background).
        if scx < px0 || scx >= px1 || scy < py0 || scy >= py1 {
            continue;
        }
        let new_center = PointQ16::new(scx as u16, scy as u16);

        // Enforce consistency with the translated backing region (`SameBodyTorso` / `SameMaskOverlap`).
        match a.kind {
            CrossZoneKind::SameBodyTorso => {
                if let Some(pb) = new_person_box {
                    if !pb.contains_point(new_center) || pb.intersect(pdaf_rect).is_none() {
                        continue;
                    }
                }
            }
            CrossZoneKind::SameMaskOverlap => {
                if new_mask_roi.is_valid()
                    && (!new_mask_roi.contains_point(new_center)
                        || new_mask_roi.intersect(pdaf_rect).is_none())
                {
                    continue;
                }
            }
            CrossZoneKind::ContiguousSurface => {}
        }

        let tc = (((scx - px0) as u32 * cols) / pw).min(cols - 1);
        let tr = (((scy - py0) as u32 * rows) / ph).min(rows - 1);
        let tx0 = (u32::from(pdaf_rect.x0_q16) + (pw * tc) / cols) as u16;
        let tx1 = (u32::from(pdaf_rect.x0_q16) + (pw * (tc + 1)) / cols) as u16;
        let ty0 = (u32::from(pdaf_rect.y0_q16) + (ph * tr) / rows) as u16;
        let ty1 = (u32::from(pdaf_rect.y0_q16) + (ph * (tr + 1)) / rows) as u16;
        if tx1 <= tx0 || ty1 <= ty0 {
            continue;
        }
        let tile_row = tr as u8;
        let tile_col = tc as u8;

        // Deduplicate anchors landing in the same PDAF tile (`prev` is already confidence-sorted;
        // replace only if strictly higher confidence).
        if let Some(existing_idx) = out
            .as_slice()
            .iter()
            .position(|e| e.tile_row == tile_row && e.tile_col == tile_col)
        {
            if a.same_object_conf_q16 <= out.anchors[existing_idx].same_object_conf_q16 {
                continue;
            }
            // Remove lower-confidence entry before sorted re-insertion.
            let cur_len = out.len();
            for k in existing_idx..(cur_len - 1) {
                out.anchors[k] = out.anchors[k + 1];
            }
            out.anchors[cur_len - 1] = CrossZoneLink::EMPTY.anchors[0];
            out.count -= 1;
        }

        let ray = compute_ray_pair(new_center, new_anchor, optics);
        insert_cross_zone_anchor(
            &mut out,
            CrossZoneAnchor {
                rect: RectQ16 {
                    x0_q16: tx0,
                    y0_q16: ty0,
                    x1_q16: tx1,
                    y1_q16: ty1,
                },
                center: new_center,
                tile_row,
                tile_col,
                kind: a.kind,
                same_object_conf_q16: a.same_object_conf_q16,
                angular_offset_mrad: ray.angle_mrad,
                expected_tilt_cos_q15: ray.cos_delta_q15,
                expected_depth_ratio_q15: ray.depth_ratio_q15,
            },
        );
    }
    out
}

fn insert_cross_zone_anchor(link: &mut CrossZoneLink, cand: CrossZoneAnchor) {
    let better = |a: &CrossZoneAnchor, b: &CrossZoneAnchor| -> bool {
        (
            a.same_object_conf_q16,
            core::cmp::Reverse(a.angular_offset_mrad),
            core::cmp::Reverse(a.tile_row),
            core::cmp::Reverse(a.tile_col),
        ) > (
            b.same_object_conf_q16,
            core::cmp::Reverse(b.angular_offset_mrad),
            core::cmp::Reverse(b.tile_row),
            core::cmp::Reverse(b.tile_col),
        )
    };
    let mut len = link.len();
    if len == MAX_CROSS_ZONE_ANCHORS && !better(&cand, &link.anchors[MAX_CROSS_ZONE_ANCHORS - 1]) {
        return;
    }
    let mut pos = if len < MAX_CROSS_ZONE_ANCHORS {
        let p = len;
        len += 1;
        link.count = len as u8;
        p
    } else {
        MAX_CROSS_ZONE_ANCHORS - 1
    };
    while pos > 0 && better(&cand, &link.anchors[pos - 1]) {
        link.anchors[pos] = link.anchors[pos - 1];
        pos -= 1;
    }
    link.anchors[pos] = cand;
}

/// Evaluates dense 24-step geodesic path continuity along the segment from `start` to `end` in
/// `frame`. Returns `Some(penalty_0_255)` iff NO boundary edge, thin shadow/silhouette gap, or
/// distinct background separates `start` from `end`; returns `None` on any discontinuity.
fn geodesic_surface_continuity(
    frame: &FrameView<'_>,
    start: PointQ16,
    end: PointQ16,
    ref_color: [i8; 3],
    step_limit: u32,
    dev_limit: u32,
) -> Option<u32> {
    const STEPS: i32 = 24;
    let mut prev = frame.sample_ycbcr_q16(start.x_q16, start.y_q16);
    let mut max_step = 0u32;
    let mut max_dev = ycbcr_dist(prev, ref_color);
    if max_dev > dev_limit {
        return None;
    }
    for s in 1..=STEPS {
        let x =
            (i32::from(start.x_q16) * (STEPS - s) + i32::from(end.x_q16) * s + STEPS / 2) / STEPS;
        let y =
            (i32::from(start.y_q16) * (STEPS - s) + i32::from(end.y_q16) * s + STEPS / 2) / STEPS;
        let cur = frame.sample_ycbcr_q16(
            x.max(0).min(Q16_ONE as i32) as u16,
            y.max(0).min(Q16_ONE as i32) as u16,
        );
        let step = ycbcr_dist(cur, prev);
        let dev = ycbcr_dist(cur, ref_color);
        if step > max_step {
            max_step = step;
        }
        if dev > max_dev {
            max_dev = dev;
        }
        if max_step > step_limit || max_dev > dev_limit {
            return None;
        }
        prev = cur;
    }
    let pen = ((max_step * 128) / step_limit.max(1) + (max_dev * 127) / dev_limit.max(1)).min(255);
    Some(pen)
}

/// Verifies a genuine finite-width contiguous same-object ribbon connecting `start` to `end` for
/// non-semantic taps (`A5`): requires three parallel 24-step geodesic rays to remain unbroken AND
/// both perpendicular outer flanks (`±28%` of frame) around the bridge midpoint to show distinct
/// ambient background (rejecting unbounded sky/wall backdrops where a detached same-color
/// foreground object sits inside the inner PDAF zone).
fn non_semantic_ribbon_bridge(
    frame: &FrameView<'_>,
    start: PointQ16,
    end: PointQ16,
    ref_color: [i8; 3],
    step_limit: u32,
    dev_limit: u32,
) -> Option<u32> {
    let center_pen =
        geodesic_surface_continuity(frame, start, end, ref_color, step_limit, dev_limit)?;

    let dx = i64::from(end.x_q16) - i64::from(start.x_q16);
    let dy = i64::from(end.y_q16) - i64::from(start.y_q16);
    let len = ((dx * dx + dy * dy) as u128).isqrt() as i64;
    if len < 64 {
        return Some(center_pen);
    }
    // Unit perpendicular scaled to ribbon half-width (`1_536 Q16 ≈ 2.3%` of frame).
    let rib_px = ((-dy * 1_536) / len) as i32;
    let rib_py = ((dx * 1_536) / len) as i32;
    let mut worst_pen = center_pen;
    for sign in [-1i32, 1] {
        let ox = sign * rib_px;
        let oy = sign * rib_py;
        let s_off = PointQ16::new(
            (i32::from(start.x_q16) + ox).clamp(0, Q16_ONE as i32) as u16,
            (i32::from(start.y_q16) + oy).clamp(0, Q16_ONE as i32) as u16,
        );
        let e_off = PointQ16::new(
            (i32::from(end.x_q16) + ox).clamp(0, Q16_ONE as i32) as u16,
            (i32::from(end.y_q16) + oy).clamp(0, Q16_ONE as i32) as u16,
        );
        let p = geodesic_surface_continuity(frame, s_off, e_off, ref_color, step_limit, dev_limit)?;
        worst_pen = worst_pen.max(p);
    }

    // Perpendicular bounded-body check around the bridge midpoint: a real contiguous subject/body
    // (tabletop, sign, arm, branch) has contrasting background on both lateral sides within ±30%
    // of frame span, whereas an unbounded ambient wall or sky fills both flanks continuously.
    let mid_x = (i32::from(start.x_q16) + i32::from(end.x_q16)) / 2;
    let mid_y = (i32::from(start.y_q16) + i32::from(end.y_q16)) / 2;
    let mut bounded_sides = 0u8;
    for sign in [-1i64, 1] {
        let mut side_distinct = false;
        for reach_q16 in [11_796i64, 19_660i64] {
            let fx = mid_x + ((sign * (-dy) * reach_q16) / len) as i32;
            let fy = mid_y + ((sign * dx * reach_q16) / len) as i32;
            if (0..=Q16_ONE as i32).contains(&fx) && (0..=Q16_ONE as i32).contains(&fy) {
                let fc = frame.sample_ycbcr_q16(fx as u16, fy as u16);
                if ycbcr_dist(fc, ref_color) >= 24 {
                    side_distinct = true;
                    break;
                }
            }
        }
        if side_distinct {
            bounded_sides += 1;
        }
    }
    if bounded_sides < 2 {
        return None;
    }
    Some(worst_pen)
}

/// Returns `true` when `subj_col` is an unbounded ambient background tone matching two or more
/// far-field frame periphery probes (`>= 35%` of frame span away from `anchor`).
fn is_ambient_background_surface(
    frame: &FrameView<'_>,
    anchor: PointQ16,
    subj_col: [i8; 3],
) -> bool {
    const MIN_FAR_DIST_SQ: u64 = 22_938u64 * 22_938u64;
    let probes = [
        PointQ16::new(1_024, 1_024),
        PointQ16::new(64_511, 1_024),
        PointQ16::new(1_024, 64_511),
        PointQ16::new(64_511, 64_511),
        PointQ16::new(Q16_HALF, 1_024),
        PointQ16::new(Q16_HALF, 64_511),
        PointQ16::new(1_024, Q16_HALF),
        PointQ16::new(64_511, Q16_HALF),
    ];
    let mut matching_far = 0u32;
    let mut distinct_far = 0u32;
    for p in probes {
        if p.dist_sq(anchor) < MIN_FAR_DIST_SQ {
            continue;
        }
        let d = ycbcr_dist(frame.sample_ycbcr_q16(p.x_q16, p.y_q16), subj_col);
        if d <= 28 {
            matching_far += 1;
        } else {
            distinct_far += 1;
        }
    }
    matching_far >= 2 || distinct_far < 3
}

/// Computes tile mean YCbCr and checks uniform consistency (rejects tiles split across an edge).
fn sample_tile_coherence(frame: &FrameView<'_>, rect: RectQ16) -> ([i8; 3], u32) {
    let x0 = u32::from(rect.x0_q16);
    let y0 = u32::from(rect.y0_q16);
    let w = u32::from(rect.width_q16());
    let h = u32::from(rect.height_q16());
    let mut samples = [[0i8; 3]; 5];
    let mut acc = [0i32; 3];
    let coords = [(1u32, 1u32), (3, 1), (2, 2), (1, 3), (3, 3)];
    for (k, (rx, ry)) in coords.into_iter().enumerate() {
        let px = (x0 + (w * rx) / 4).min(Q16_ONE) as u16;
        let py = (y0 + (h * ry) / 4).min(Q16_ONE) as u16;
        let s = frame.sample_ycbcr_q16(px, py);
        samples[k] = s;
        acc[0] += i32::from(s[0]);
        acc[1] += i32::from(s[1]);
        acc[2] += i32::from(s[2]);
    }
    let mean = [(acc[0] / 5) as i8, (acc[1] / 5) as i8, (acc[2] / 5) as i8];
    let mut spread = 0u32;
    for s in samples {
        spread = spread.max(ycbcr_dist(s, mean));
    }
    (mean, spread)
}

/// Returns `true` when all 4 cardinal `±1 px` (`~512/683` Q16 on `128×96`) neighbors of `pt`
/// stay within `max_dist` of `ref_col`, guarding cross-zone PDAF anchors against sub-pixel
/// foreground wires/slats crossing right beside the sampled pixel.
#[inline]
fn point_neighbors_match(
    frame: &FrameView<'_>,
    pt: PointQ16,
    ref_col: [i8; 3],
    max_dist: u32,
) -> bool {
    let dx = (65_536u32 / (frame.width().max(1) as u32)).clamp(128, 2_048) as u16;
    let dy = (65_536u32 / (frame.height().max(1) as u32)).clamp(128, 2_048) as u16;
    ycbcr_dist(
        frame.sample_ycbcr_q16(pt.x_q16.saturating_sub(dx), pt.y_q16),
        ref_col,
    ) <= max_dist
        && ycbcr_dist(
            frame.sample_ycbcr_q16(pt.x_q16.saturating_add(dx), pt.y_q16),
            ref_col,
        ) <= max_dist
        && ycbcr_dist(
            frame.sample_ycbcr_q16(pt.x_q16, pt.y_q16.saturating_sub(dy)),
            ref_col,
        ) <= max_dist
        && ycbcr_dist(
            frame.sample_ycbcr_q16(pt.x_q16, pt.y_q16.saturating_add(dy)),
            ref_col,
        ) <= max_dist
}

fn build_cross_zone_link(
    frame: &FrameView<'_>,
    optics: &TrackerOptics,
    pdaf_rect: RectQ16,
    q: &CrossZoneQuery<'_>,
) -> CrossZoneLink {
    let mut link = CrossZoneLink::EMPTY;
    let rows = (optics.pdaf_grid_rows as usize).clamp(1, 16);
    let cols = (optics.pdaf_grid_cols as usize).clamp(1, 16);

    // Project target mask directly onto the inner PDAF grid to score `SameMaskOverlap`.
    let mut pdaf_proj = super::types::TileMaskProjection::default();
    let has_mask_ov = q.mask.roi.is_valid()
        && q.mask.roi.intersect(pdaf_rect).is_some()
        && q.mask
            .project_to_tiles(pdaf_rect, rows, cols, &mut pdaf_proj)
            .is_ok();

    // Sample reference torso color from the torso region attached to the outer head/eye (when
    // `person_box` overlaps `pdaf_rect`), plus far-corner ambient background to reject background
    // corners inside a loose rectangular `person_box`.
    let torso_ref: Option<(PointQ16, [i8; 3], Option<[i8; 3]>)> = q.person_box.and_then(|pb| {
        let _ = pb.intersect(pdaf_rect)?;
        // Seed torso point horizontally beneath target anchor, clamped inside `pb`.
        let sx = q
            .anchor
            .x_q16
            .max(pb.x0_q16.saturating_add(pb.width_q16() / 6))
            .min(pb.x1_q16.saturating_sub(pb.width_q16() / 6));
        let sy_raw = u32::from(q.target_box.y1_q16) + u32::from(pb.height_q16()) / 5;
        let sy = (sy_raw.min(u32::from(pb.y1_q16.saturating_sub(pb.height_q16() / 8))) as u16)
            .max(pb.y0_q16);
        // Prefer a locally coherent chest seed (avoiding a 1-2 px foreground fence wire/slat).
        let mut seed_pt = PointQ16::new(sx, sy);
        let mut seed_col = frame.sample_ycbcr_q16(sx, sy);
        let mut best_spread = u32::MAX;
        for (ox, oy) in [(0i32, 0i32), (-768, 0), (768, 0), (0, -768), (0, 768)] {
            let cx = (i32::from(sx) + ox).clamp(i32::from(pb.x0_q16), i32::from(pb.x1_q16)) as u16;
            let cy = (i32::from(sy) + oy).clamp(i32::from(pb.y0_q16), i32::from(pb.y1_q16)) as u16;
            let c = frame.sample_ycbcr_q16(cx, cy);
            let cl = frame.sample_ycbcr_q16(cx.saturating_sub(512), cy);
            let cr = frame.sample_ycbcr_q16(cx.saturating_add(512), cy);
            let cu = frame.sample_ycbcr_q16(cx, cy.saturating_sub(512));
            let cd = frame.sample_ycbcr_q16(cx, cy.saturating_add(512));
            let sp = ycbcr_dist(c, cl)
                .max(ycbcr_dist(c, cr))
                .max(ycbcr_dist(c, cu))
                .max(ycbcr_dist(c, cd));
            if sp < best_spread {
                best_spread = sp;
                seed_pt = PointQ16::new(cx, cy);
                seed_col = c;
                if sp <= 16 {
                    break;
                }
            }
        }

        // Sample ambient background well outside `pb` (if any corner is outside `pb`).
        let corners = [
            PointQ16::new(1_024, 1_024),
            PointQ16::new(64_511, 1_024),
            PointQ16::new(1_024, 64_511),
            PointQ16::new(64_511, 64_511),
        ];
        let mut bg_acc = [0i32; 3];
        let mut bg_n = 0i32;
        for cp in corners {
            if !pb.contains_point(cp) && !q.target_box.contains_point(cp) {
                let c = frame.sample_ycbcr_q16(cp.x_q16, cp.y_q16);
                bg_acc[0] += i32::from(c[0]);
                bg_acc[1] += i32::from(c[1]);
                bg_acc[2] += i32::from(c[2]);
                bg_n += 1;
            }
        }
        let bg_col = if bg_n > 0 {
            let b = [
                (bg_acc[0] / bg_n) as i8,
                (bg_acc[1] / bg_n) as i8,
                (bg_acc[2] / bg_n) as i8,
            ];
            if ycbcr_dist(seed_col, b) >= 24 {
                Some(b)
            } else {
                None
            }
        } else {
            None
        };
        Some((seed_pt, seed_col, bg_col))
    });

    // Check whether the target surface is distinct from at least one outer scene region (so an
    // entirely flat blank frame does not hallucinate contiguous-surface links).
    let subj_col = if q.template.valid {
        q.template.mean_ycbcr
    } else {
        frame.sample_ycbcr_q16(q.anchor.x_q16, q.anchor.y_q16)
    };
    let non_semantic_unbridged = q.tap_regime.is_non_semantic() && q.person_box.is_none();
    let ambient_bg_tap =
        non_semantic_unbridged && is_ambient_background_surface(frame, q.anchor, subj_col);
    let scene_has_structure = [
        PointQ16::new(1_024, 1_024),
        PointQ16::new(64_511, 1_024),
        PointQ16::new(1_024, 64_511),
        PointQ16::new(64_511, 64_511),
        PointQ16::CENTER,
    ]
    .iter()
    .any(|&p| ycbcr_dist(frame.sample_ycbcr_q16(p.x_q16, p.y_q16), subj_col) >= 22);

    let pw = u32::from(pdaf_rect.width_q16());
    let ph = u32::from(pdaf_rect.height_q16());
    // Tighten contiguous-surface reach on non-semantic taps (`~26%` vs `~34%` of frame span) and
    // disable it completely when tapping unbounded ambient background wall/sky (`A5`).
    let max_surf_dist_sq: u64 = if non_semantic_unbridged {
        17_039u64 * 17_039u64
    } else {
        22_282u64 * 22_282u64
    };
    // Cap non-semantic surface confidence below semantic `SameBodyTorso` so downstream Stage-3
    // fusion treats it as a bounded surface cue rather than a high-confidence foreground lock.
    const NON_SEM_OVERLAP_CAP_Q16: u16 = 38_010; // ~0.58
    const NON_SEM_SURFACE_CAP_Q16: u16 = 36_044; // ~0.55
    let cluttered_roi = q.mask.mean_obstacle_q8() >= 48;

    for tr in 0..rows {
        let ty0 = u32::from(pdaf_rect.y0_q16) + (ph * (tr as u32)) / (rows as u32);
        let ty1 = u32::from(pdaf_rect.y0_q16) + (ph * ((tr + 1) as u32)) / (rows as u32);
        if ty1 <= ty0 {
            continue;
        }
        for tc in 0..cols {
            let tx0 = u32::from(pdaf_rect.x0_q16) + (pw * (tc as u32)) / (cols as u32);
            let tx1 = u32::from(pdaf_rect.x0_q16) + (pw * ((tc + 1) as u32)) / (cols as u32);
            if tx1 <= tx0 {
                continue;
            }
            let tile_rect = RectQ16 {
                x0_q16: tx0 as u16,
                y0_q16: ty0 as u16,
                x1_q16: tx1 as u16,
                y1_q16: ty1 as u16,
            };
            // Quick spatial reject before computing 3D ray metrics or sampling frame pixels.
            let mask_hit = has_mask_ov && !ambient_bg_tap && {
                let idx = tr * cols + tc;
                pdaf_proj.effective_weight[idx] >= 48
                    && pdaf_proj.coverage_q8[idx] >= 48
                    && pdaf_proj.obstacle_ignore[idx] < 150
            };
            let torso_ov = match (q.person_box, torso_ref) {
                (Some(pb), Some(_)) if pb.intersect(tile_rect).is_some() => {
                    tile_rect.overlap_fraction_q16(pb)
                }
                _ => 0,
            };
            let tc_pt = tile_rect.center();
            let surf_reach = scene_has_structure
                && !ambient_bg_tap
                && q.template.valid
                && tc_pt.dist_sq(q.anchor) <= max_surf_dist_sq;
            if !mask_hit && torso_ov < 26_214 && !surf_reach {
                continue;
            }

            let mut ray_cached: Option<super::kalman::RayPairMetrics> = None;
            let mut get_ray = || -> (super::kalman::RayPairMetrics, u64) {
                let r =
                    *ray_cached.get_or_insert_with(|| compute_ray_pair(tc_pt, q.anchor, optics));
                let a = (1_024u64 * 700) / (700 + u64::from(r.angle_mrad));
                (r, a)
            };

            let mut best_cand: Option<(CrossZoneKind, u16)> = None;

            // Source 1: Direct obstacle-rejected target mask overlap inside `pdaf_rect`.
            if mask_hit {
                let idx = tr * cols + tc;
                let eff = pdaf_proj.effective_weight[idx];
                let cov = pdaf_proj.coverage_q8[idx];
                let (tmean, tspread) = sample_tile_coherence(frame, tile_rect);
                let color_ok = if non_semantic_unbridged {
                    ycbcr_dist(tmean, subj_col) <= 20
                        && tspread <= 20
                        && non_semantic_ribbon_bridge(frame, q.anchor, tc_pt, subj_col, 16, 20)
                            .is_some()
                } else {
                    let tc_col = frame.sample_ycbcr_q16(tc_pt.x_q16, tc_pt.y_q16);
                    ycbcr_dist(tmean, subj_col) <= 44
                        && ycbcr_dist(tc_col, subj_col) <= 44
                        && (!cluttered_roi || point_neighbors_match(frame, tc_pt, subj_col, 44))
                };
                if color_ok {
                    let purity_q8 = ((u32::from(eff) * 255) / u32::from(cov.max(1))).min(255);
                    if purity_q8 >= 120 {
                        let (_, ang_q10) = get_ray();
                        let base = (u64::from(q.track_conf_q16).max(36_000)
                            * u64::from(purity_q8)
                            * ang_q10)
                            / (255 * 1_024);
                        let cap = if non_semantic_unbridged {
                            u64::from(NON_SEM_OVERLAP_CAP_Q16)
                        } else {
                            60_293
                        };
                        let conf = base.min(cap) as u16;
                        best_cand = Some((CrossZoneKind::SameMaskOverlap, conf));
                    }
                }
            }

            // Source 2: Same tracked person's verified torso/shoulder overlapping `pdaf_rect`.
            if torso_ov >= 26_214 {
                if let Some((seed_pt, seed_col, bg_opt)) = torso_ref {
                    let (tmean, tspread) = sample_tile_coherence(frame, tile_rect);
                    let not_bg = bg_opt.is_none_or(|bg| ycbcr_dist(tmean, bg) >= 20);
                    let tc_col = frame.sample_ycbcr_q16(tc_pt.x_q16, tc_pt.y_q16);
                    let matches_torso = ycbcr_dist(tmean, seed_col) <= 52
                        && ycbcr_dist(tc_col, seed_col) <= 40
                        && tspread <= 64
                        && (!cluttered_roi || point_neighbors_match(frame, tc_pt, seed_col, 44));
                    if not_bg && matches_torso {
                        if let Some(pen) =
                            geodesic_surface_continuity(frame, seed_pt, tc_pt, seed_col, 48, 56)
                        {
                            let (_, ang_q10) = get_ray();
                            let qual_q8 = 255u64.saturating_sub(u64::from(pen) / 3);
                            let ov_boost = (32_768 + u64::from(torso_ov) / 2).min(65_535);
                            let conf = ((u64::from(q.track_conf_q16).max(38_000)
                                * qual_q8
                                * ov_boost
                                * ang_q10)
                                / (255 * 65_535 * 1_024))
                                .min(57_671) as u16;
                            if best_cand.is_none_or(|(_, bc)| conf > bc) {
                                best_cand = Some((CrossZoneKind::SameBodyTorso, conf));
                            }
                        }
                    }
                }
            }

            // Source 3: Boundary-free contiguous body/surface bridging target into `pdaf_rect`.
            if best_cand.is_none() && surf_reach {
                let mad_tol = (u32::from(q.template.mad_ycbcr[0])
                    + u32::from(q.template.mad_ycbcr[1])
                    + u32::from(q.template.mad_ycbcr[2]))
                .min(24);
                if non_semantic_unbridged {
                    // Tight ribbon + bounded-flank verification rejects detached same-color
                    // foreground objects, thin shadow edges, and slight shading steps (`A5`),
                    // while preserving genuine contiguous-body cross-zone bridges.
                    let step_lim = 14 + mad_tol / 4;
                    let dev_lim = 16 + mad_tol / 3;
                    let (tmean, tspread) = sample_tile_coherence(frame, tile_rect);
                    if ycbcr_dist(tmean, subj_col) <= dev_lim && tspread <= step_lim + 4 {
                        if let Some(pen) = non_semantic_ribbon_bridge(
                            frame, q.anchor, tc_pt, subj_col, step_lim, dev_lim,
                        ) {
                            let (_, ang_q10) = get_ray();
                            let qual_q8 = 255u64.saturating_sub(u64::from(pen) * 3 / 4);
                            let conf =
                                ((u64::from(q.track_conf_q16).max(34_000) * qual_q8 * ang_q10 * 5)
                                    / (255 * 1_024 * 8))
                                    .min(u64::from(NON_SEM_SURFACE_CAP_Q16))
                                    as u16;
                            best_cand = Some((CrossZoneKind::ContiguousSurface, conf));
                        }
                    }
                } else {
                    let step_lim = 26 + mad_tol / 2;
                    let dev_lim = 30 + mad_tol;
                    let (tmean, tspread) = sample_tile_coherence(frame, tile_rect);
                    if ycbcr_dist(tmean, subj_col) <= dev_lim
                        && tspread <= step_lim + 10
                        && (!cluttered_roi || point_neighbors_match(frame, tc_pt, subj_col, 44))
                    {
                        if let Some(pen) = geodesic_surface_continuity(
                            frame, q.anchor, tc_pt, subj_col, step_lim, dev_lim,
                        ) {
                            let (_, ang_q10) = get_ray();
                            let qual_q8 = 255u64.saturating_sub(u64::from(pen) * 2 / 3);
                            let conf =
                                ((u64::from(q.track_conf_q16).max(36_000) * qual_q8 * ang_q10 * 7)
                                    / (255 * 1_024 * 8))
                                    .min(53_739) as u16;
                            best_cand = Some((CrossZoneKind::ContiguousSurface, conf));
                        }
                    }
                }
            }

            if let Some((kind, conf_q16)) = best_cand {
                if conf_q16 >= q.min_conf_q16 {
                    let (ray, _) = get_ray();
                    insert_cross_zone_anchor(
                        &mut link,
                        CrossZoneAnchor {
                            rect: tile_rect,
                            center: tc_pt,
                            tile_row: tr as u8,
                            tile_col: tc as u8,
                            kind,
                            same_object_conf_q16: conf_q16,
                            angular_offset_mrad: ray.angle_mrad,
                            expected_tilt_cos_q15: ray.cos_delta_q15,
                            expected_depth_ratio_q15: ray.depth_ratio_q15,
                        },
                    );
                }
            }
        }
    }
    link
}
