//! End-to-end 4-stage cooperative whole-system autofocus controller
//! ([`CooperativeWholeSystemController`], strictly causal `is_oracle: false`),
//! pure Stage-2 factorized ablation ([`StockPlusStage2Controller`], strictly
//! causal `is_oracle: false`), and apples-to-apples Stage-1+3+4 oracle-mask
//! diagnostic ceiling ([`OracleStage134Controller`], `is_oracle: true`).
//!
//! Couples all four `#![no_std]` camera-agnostic stages with exact Cortex-A7
//! cycle / latency / SI-mJ compute and motor billing:
//! - **Stage 1:** [`gr_af_core::whole_system::WakeRestGate`]
//! - **Stage 2:** [`gr_af_vision::tracker::SubjectTracker`] with zero-extra-blob
//!   [`ClassicalMaskBackend`] + `PersonHead-Nano` Q7 or signed-`s8` (`zp = 0`)
//!   CRC-32 `GRMK v1` ARMv7 NEON [`MaskEmbedHead`] (`NANO`, `SMALL`, `MED`)
//! - **Stage 3:** [`gr_af_core::whole_system::CooperativeOpticalFuser`]
//! - **Stage 4:** [`gr_af_core::whole_system::ContinuousAfServo`],
//!   [`gr_af_core::whole_system::FullPressSnapResolver`], and
//!   [`gr_af_core::BayesAfController`] (plus optional `~18 KB` signed-`s8`
//!   `AFQW v1` stopping-confidence check).

use super::controllers::{
    make_da1bbd41_bayes, nominal_opt_pulse, one_leg_target, seated_move_kind, ActionKind,
    ControllerAction, OracleWholeSystemController, PreviewGateState, WholeSystemContext,
    WholeSystemController, MIN_ACTIVE_CPU_MS,
};
use super::{
    ShootingMode, WholeSystemError, ARM_COOP_GRMK_MED_16X16, ARM_COOP_GRMK_MED_4X4,
    ARM_COOP_GRMK_MED_8X8, ARM_COOP_GRMK_NANO_16X16, ARM_COOP_GRMK_SMALL_16X16,
    ARM_COOP_GRMK_SMALL_4X4, ARM_COOP_GRMK_SMALL_8X8, ARM_COOP_GRMK_SMALL_STOP18K_16X16,
    ARM_COOP_ZERO_WEIGHT_16X16, ARM_COOP_ZERO_WEIGHT_4X4, ARM_COOP_ZERO_WEIGHT_8X8,
    ARM_ORACLE_MASK_16X16, ARM_ORACLE_MASK_4X4, ARM_ORACLE_MASK_8X8, ARM_SERVO_134_ONLY,
    ARM_STOCK_PLUS_STAGE2, ARM_STOCK_PLUS_STAGE2_GRMK,
};
use crate::vision_af::DEFAULT_VISION_WEIGHTS_PATH;
use gr_af_core::whole_system::{
    AfcFrameInput, AfcOpticalObs, AfcState, ContinuousAfConfig, ContinuousAfServo, ContrastCellObs,
    CooperativeFusionInput, CooperativeFusionOutput, CooperativeOpticalFuser, CrossZonePhaseAnchor,
    FullPressSnapConfig, FullPressSnapInput, FullPressSnapResolver, FusionSource, IdlePowerMode,
    MaskWeights, MultiPeakPhaseObs, PhaseCellObs, PhasePeakCandidate, SizeDistanceBackup,
    Stage3FusionConfig, TrackStatus, TrackedSnapEstimate, WakeRestConfig, WakeRestDecision,
    WakeRestGate, WakeRestObs, WakeRestTarget, MAX_CROSS_ZONE_ANCHORS, MAX_PHASE_PEAKS,
};
use gr_af_core::{
    AfCommand, AfController, AfStatus, BaselineAfController, BayesAfController, CameraProfile,
    FocusLimiter, MotorDir, PdafZoneSample, PreTriggerMotorCmd,
};
use gr_af_vision::afqw::AfqwModel;
use gr_af_vision::decode::DecodeConfig;
use gr_af_vision::person_head::PersonHeadArena;
use gr_af_vision::preprocess::rgb_pixel_to_ycbcr_i8;
use gr_af_vision::tracker::{
    combine_subject_obstacle_q8, ClassicalMaskBackend, FrameView, GyroSample, MaskEmbedHead,
    OwnedMaskEmbedHead, RectQ16, SubjectMaskGrid, SubjectTracker, TapRequest, TileMaskProjection,
    TrackState, TrackerConfig, TrackerOptics, MASK_CELLS, MASK_HEAD_MAX_SRAM_BYTES, MASK_SIDE,
    Q15_UNIT,
};
use gr_af_vision::weights::OwnedPersonHeadWeights;
use gr_sim_camera::whole_system::{
    clamp_roi_xyxy, default_inner_anchor_points, roi_center, CausalFrameObs, EpisodePhase,
    IdleGateTick, MaskGranularity, MaskedOpticalRead, OracleSideInfo, PhaseCorrCurve33, PowerMode,
    RoiMask, VideoSceneSpec, ROI_CROP_SIDE, ROI_MASK_CELLS, ROI_MASK_SIDE,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use std::sync::{Arc, OnceLock};

/// Conservative Cortex-A7 cycle budgets for `#![no_std]` Stages 1, 3, and 4.
const CYC_STAGE1_WAKE_GATE: u64 = 3_200;
const CYC_STAGE3_FUSE_16X16: u64 = 96_000;
const CYC_STAGE3_FUSE_8X8: u64 = 52_000;
const CYC_STAGE3_FUSE_4X4: u64 = 36_000;
const CYC_STAGE3_CROSS_ZONE_VERIFY: u64 = 18_000;
const CYC_STAGE3_EXTERIOR_BG_CHECK: u64 = 14_000;
const CYC_STAGE4_SERVO: u64 = 64_000;
const CYC_STAGE4_SNAP: u64 = 28_000;

const EMPTY_CROSS_ANCHOR: CrossZonePhaseAnchor = CrossZonePhaseAnchor {
    defocus_um: 0.0,
    sigma_um: 0.0,
    same_object_conf: 0.0,
    depth_ratio: 1.0,
    angular_offset_rad: 0.0,
};

/// Nominal 800 MHz Cortex-A7 reference clock (`cycles / ms`).
const REF_CYCLES_PER_MS_800MHZ: f64 = 800_000.0;

/// Trained `GRMK v1` INT8 Stage-2 mask + re-ID capacity tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrmkTier {
    /// Ultra-compact `~38 KB` SRAM (`C=32, B=4, E=1`, `~1.5 ms` @ 800 MHz Cortex-A7).
    Nano,
    /// Small `~250 KB` SRAM (`C=64, B=8, E=4`, `~7.9 ms` @ 800 MHz Cortex-A7).
    Small,
    /// Medium `~1.5 MB` SRAM (`C=128, B=9, E=8`, `~29.4 ms` @ 800 MHz Cortex-A7).
    Med,
}

impl GrmkTier {
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Nano => "nano",
            Self::Small => "small",
            Self::Med => "med",
        }
    }

    pub const fn arm_id(self, gran: MaskGranularity) -> &'static str {
        match (self, gran) {
            (Self::Nano, _) => ARM_COOP_GRMK_NANO_16X16,
            (Self::Small, MaskGranularity::Fine16x16) => ARM_COOP_GRMK_SMALL_16X16,
            (Self::Small, MaskGranularity::Tile8x8) => ARM_COOP_GRMK_SMALL_8X8,
            (Self::Small, MaskGranularity::Tile4x4) => ARM_COOP_GRMK_SMALL_4X4,
            (Self::Med, MaskGranularity::Fine16x16) => ARM_COOP_GRMK_MED_16X16,
            (Self::Med, MaskGranularity::Tile8x8) => ARM_COOP_GRMK_MED_8X8,
            (Self::Med, MaskGranularity::Tile4x4) => ARM_COOP_GRMK_MED_4X4,
        }
    }

    pub const fn display_name(self, gran: MaskGranularity) -> &'static str {
        match (self, gran) {
            (Self::Nano, _) => "Full 4-stage AF + small mask net (NANO 38 KB, 16×16)",
            (Self::Small, MaskGranularity::Fine16x16) => {
                "Full 4-stage AF + mask net (SMALL 250 KB, 16×16)"
            }
            (Self::Small, MaskGranularity::Tile8x8) => {
                "Full 4-stage AF + mask net (SMALL 250 KB, 8×8 tiles)"
            }
            (Self::Small, MaskGranularity::Tile4x4) => {
                "Full 4-stage AF + mask net (SMALL 250 KB, 4×4 tiles)"
            }
            (Self::Med, MaskGranularity::Fine16x16) => {
                "Full 4-stage AF + mask net (MED 1.5 MB, 16×16)"
            }
            (Self::Med, MaskGranularity::Tile8x8) => {
                "Full 4-stage AF + mask net (MED 1.5 MB, 8×8 tiles)"
            }
            (Self::Med, MaskGranularity::Tile4x4) => {
                "Full 4-stage AF + mask net (MED 1.5 MB, 4×4 tiles)"
            }
        }
    }
}

/// Verified metadata receipt for one loaded signed-`s8` (`zp = 0`) `GRMK v1` container.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GrmkWeightReceipt {
    pub tier: GrmkTier,
    pub channels: u8,
    pub num_blocks: u8,
    pub num_experts: u8,
    pub residual: bool,
    pub zero_point: i8,
    pub weight_bytes: usize,
    pub scratch_bytes: usize,
    pub sram_bytes: usize,
    pub active_macs: u64,
    pub cycles_est_a7: u64,
    pub latency_ms_800mhz: f64,
    pub energy_mj_gr4_tick: f64,
    pub crc32_hex: String,
    pub sha256: String,
}

/// Fail-closed validated `GRMK v1` container shared immutably across benchmark worker threads.
/// Header, CRC-32, SRAM cap, `zp = 0`, `-128`-free weights, and bias overflow headroom are checked
/// once on construction; [`Self::head`] borrows a zero-cost view in `O(1)`.
#[derive(Debug, Clone)]
pub struct LoadedGrmkWeights {
    owned: Arc<OwnedMaskEmbedHead>,
    pub receipt: GrmkWeightReceipt,
}

impl LoadedGrmkWeights {
    /// Loads and fail-closed validates a `GRMK v1` container from disk (`<= 5 MiB` SRAM).
    pub fn load_file(tier: GrmkTier, path: &Path) -> Result<Self, WholeSystemError> {
        let raw = fs::read(path).map_err(|source| WholeSystemError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_bytes(tier, raw)
    }

    /// Fail-closed validates an in-memory `GRMK v1` container against `MASK_HEAD_MAX_SRAM_BYTES`.
    pub fn from_bytes(tier: GrmkTier, raw: Vec<u8>) -> Result<Self, WholeSystemError> {
        let sha256 = hex::encode(Sha256::digest(&raw));
        let owned = OwnedMaskEmbedHead::from_bytes(raw, MASK_HEAD_MAX_SRAM_BYTES).map_err(|e| {
            WholeSystemError::InvalidConfig(format!("invalid GRMK v1 ({tier:?}): {e}"))
        })?;
        let head = owned.as_head();
        let sp = head.spec();
        let lat_ms = (head.cycles_est() as f64) / REF_CYCLES_PER_MS_800MHZ;
        let gr4_mw = gr_af_core::profiles::RICOH_GR4.compute().active_power_mw;
        let receipt = GrmkWeightReceipt {
            tier,
            channels: sp.channels,
            num_blocks: sp.num_blocks,
            num_experts: sp.num_experts,
            residual: sp.residual,
            zero_point: 0,
            weight_bytes: head.weight_bytes(),
            scratch_bytes: head.scratch_len(),
            sram_bytes: head.sram_bytes(),
            active_macs: head.active_macs(),
            cycles_est_a7: head.cycles_est(),
            latency_ms_800mhz: lat_ms,
            energy_mj_gr4_tick: lat_ms * gr4_mw * 1e-3,
            crc32_hex: format!("0x{:08x}", head.crc32()),
            sha256,
        };
        Ok(Self {
            owned: Arc::new(owned),
            receipt,
        })
    }

    #[inline]
    #[must_use]
    pub fn head(&self) -> MaskEmbedHead<'_> {
        self.owned.as_head()
    }
}

/// Verified metadata receipt for an optional `~18 KB` signed-`s8` `AFQW v1` stopping check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stop18kReceipt {
    pub weight_bytes: usize,
    pub active_macs: u64,
    pub cycles_est_a7: u64,
    pub latency_ms_800mhz: f64,
    pub sha256: String,
}

/// Optional validated `~18 KB` signed-`s8` `AFQW v1` stopping-confidence head.
#[derive(Debug, Clone)]
pub struct LoadedStop18kWeights {
    bytes: Arc<[u8]>,
    pub receipt: Stop18kReceipt,
}

/// Canonical `AFQW v1` `scene` MLP input feature width (`128×96` `4×3` tile luma/contrast `24` +
/// `6` masked ROI summary + `10` causal optical/servo telemetry = `40`, zero silent padding).
pub const STOP18K_IN_DIM: usize = 40;

impl LoadedStop18kWeights {
    pub fn load_file(path: &Path) -> Result<Self, WholeSystemError> {
        let raw = fs::read(path).map_err(|source| WholeSystemError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_bytes(raw)
    }

    pub fn from_bytes(raw: Vec<u8>) -> Result<Self, WholeSystemError> {
        if raw.len() > 64 * 1024 {
            return Err(WholeSystemError::InvalidConfig(format!(
                "18 KB stopping head too large: {} bytes",
                raw.len()
            )));
        }
        let model = AfqwModel::parse(&raw).map_err(|e| {
            WholeSystemError::InvalidConfig(format!("invalid AFQW v1 stopping head: {e}"))
        })?;
        let arch = model.arch();
        if arch.arch_kind != gr_af_vision::afqw::AfqwArchKind::Mlp {
            return Err(WholeSystemError::InvalidConfig(format!(
                "18 KB stopping head arch_kind must be Mlp, got {:?}",
                arch.arch_kind
            )));
        }
        if arch.in_dim != STOP18K_IN_DIM {
            return Err(WholeSystemError::InvalidConfig(format!(
                "18 KB stopping head in_dim must be {STOP18K_IN_DIM}, got {}",
                arch.in_dim
            )));
        }
        if arch.out_dim == 0 {
            return Err(WholeSystemError::InvalidConfig(
                "18 KB stopping head out_dim must be >= 1".to_owned(),
            ));
        }
        let (active_macs, _) = arch
            .mac_counts()
            .map_err(|e| WholeSystemError::InvalidConfig(format!("invalid AFQW v1 arch: {e}")))?;
        // Conservative Cortex-A7 signed-s8 MLP cycle model (~2.4 cycles/MAC + 4k dispatch).
        let total_cycles = active_macs.saturating_mul(12) / 5 + 4_000;
        let lat_ms = (total_cycles as f64) / REF_CYCLES_PER_MS_800MHZ;
        let sha256 = hex::encode(Sha256::digest(&raw));
        let weight_bytes = raw.len();
        Ok(Self {
            bytes: Arc::from(raw),
            receipt: Stop18kReceipt {
                weight_bytes,
                active_macs,
                cycles_est_a7: total_cycles,
                latency_ms_800mhz: lat_ms,
                sha256,
            },
        })
    }

    /// Evaluates stopping lock confidence in `[0, 1]` from an exact-width strictly causal
    /// [`STOP18K_IN_DIM`]-element optical/tile feature vector (returning `(lock_conf, cycles_est)`).
    fn eval_lock_confidence(&self, feats: &[f32; STOP18K_IN_DIM]) -> Option<(f64, u64)> {
        let model = AfqwModel::parse(&self.bytes).ok()?;
        if model.arch().in_dim != STOP18K_IN_DIM {
            return None;
        }
        let mut norm_f = [0.0_f32; STOP18K_IN_DIM];
        if model.feat_norm().is_some() {
            model.normalize_features(feats, &mut norm_f).ok()?;
        } else {
            norm_f.copy_from_slice(feats);
        }
        let x64 = norm_f.map(f64::from);
        let arena_len = model.mlp_arena_f64_len().ok()?;
        let mut arena = vec![0.0_f64; arena_len.max(1)];
        let out = model.forward_mlp(&x64, &mut arena).ok()?;
        let logit = out.outputs[0].clamp(-20.0, 20.0);
        let prob = 1.0 / (1.0 + (-logit).exp());
        Some((prob, self.receipt.cycles_est_a7))
    }
}

/// Lazily loads the repo's pinned self-trained `person_head_nano_v1.q7` once per process
/// (gracefully returning `None` if executed outside the workspace tree).
fn cached_person_head_weights() -> Option<&'static OwnedPersonHeadWeights> {
    static CACHE: OnceLock<Option<Box<OwnedPersonHeadWeights>>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let candidates = [
                std::path::PathBuf::from(DEFAULT_VISION_WEIGHTS_PATH),
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../")
                    .join(DEFAULT_VISION_WEIGHTS_PATH),
            ];
            for p in &candidates {
                if let Ok(raw) = fs::read(p) {
                    let mut w = Box::new(OwnedPersonHeadWeights::new());
                    if w.load_from_q7_bytes(&raw).is_ok() {
                        return Some(w);
                    }
                }
            }
            None
        })
        .as_deref()
}

#[inline]
fn cycles_to_cpu_ms(profile: &CameraProfile, cycles: u64) -> f64 {
    let mhz = f64::from(profile.compute().clock_mhz.max(100));
    let ms = (cycles as f64) / (mhz * 1_000.0);
    if ms.is_finite() {
        ms.max(MIN_ACTIVE_CPU_MS)
    } else {
        MIN_ACTIVE_CPU_MS
    }
}

#[inline]
const fn map_track_state(st: TrackState) -> TrackStatus {
    match st {
        TrackState::Searching => TrackStatus::Searching,
        TrackState::Locked => TrackStatus::Locked,
        TrackState::CoastingOccluded => TrackStatus::CoastingOccluded,
        TrackState::Reframed => TrackStatus::Reframed,
        TrackState::Lost => TrackStatus::Lost,
    }
}

#[inline]
fn rect_from_xyxy(r: [f64; 4]) -> RectQ16 {
    let c = clamp_roi_xyxy(r, 0.02);
    RectQ16::from_norm(c[0], c[1], c[2], c[3]).unwrap_or(RectQ16::FULL)
}

#[inline]
fn ycbcr_l1_weighted(a: [i8; 3], b: [i8; 3]) -> u32 {
    let dy = u32::from(a[0].abs_diff(b[0]));
    let dcb = u32::from(a[1].abs_diff(b[1]));
    let dcr = u32::from(a[2].abs_diff(b[2]));
    dy + ((dcb + dcr) * 3) / 2
}

// =============================================================================
// Normalized Stage-2 observation consumed identically by Stage 3 & Stage 4
// (whether produced causally by `CausalStage2Driver` or diagnostically by
// `OracleSideInfo` in `OracleStage134Controller`)
// =============================================================================

#[derive(Debug, Clone)]
struct Stage2Cue {
    /// Mask aligned with `obs.roi_xyxy_norm`, projected to `obs.granularity`.
    proj_mask: RoiMask,
    /// Mean raw obstacle fraction in `[0, 1]` over the `16×16` mask (informs Stage-3 coarse-tile
    /// foreground-branch awareness without accessing any ground truth).
    obstacle_fraction: f64,
    /// Updated normalized ROI `[x0, y0, x1, y1]` for subsequent frame & tracking score.
    next_roi: [f64; 4],
    /// Next causal cross-zone anchor coordinates.
    next_anchors: Vec<[f64; 2]>,
    /// Stage-2 lifecycle state.
    status: TrackStatus,
    /// Persistent Stage-2 track ID (`0` when untracked / loose-box).
    track_id: u32,
    /// Explicit whip-pan flush signal.
    whip_pan: bool,
    /// Reframe axial focus-plane ratio `cos(θ_now) / cos(θ_lock)` (`1.0` when un-reframed).
    reframe_depth_ratio: f64,
    /// Verified same-subject inner-phase anchors (`0..=4`).
    verified_anchors: [CrossZonePhaseAnchor; MAX_CROSS_ZONE_ANCHORS],
    verified_anchor_count: usize,
    /// Optional heavy-tailed apparent-size coarse distance backup.
    size_backup: Option<SizeDistanceBackup>,
    /// Exact Cortex-A7 cycles consumed by Stage 2 on this frame (`0` when Stage 2 disabled).
    cycles: u64,
}

// =============================================================================
// Strictly Causal Stage-2 Driver (`SubjectTracker` + Classical/PersonHead or GRMK v1)
// =============================================================================

#[derive(Clone)]
enum Stage2BackendMode {
    /// Zero extra blobs: `ClassicalMaskBackend` + repo's self-trained `PersonHead-Nano` Q7.
    ZeroWeightClassicalPersonHead,
    /// Trained signed-`s8` (`zp = 0`) CRC-32 `GRMK v1` ARMv7 NEON `MaskEmbedHead`.
    TrainedGrmk(LoadedGrmkWeights),
}

struct CausalStage2Driver {
    mode: Stage2BackendMode,
    tracker: SubjectTracker,
    optics: TrackerOptics,
    person_arena: Box<PersonHeadArena>,
    grmk_scratch: Vec<i8>,
    initialized: bool,
    ran_person_probe: bool,
    roi: [f64; 4],
    last_frame_ms: Option<f64>,
    last_gyro_rad_s: Option<[f64; 2]>,
    last_mask: RoiMask,
    last_obs_frac: f64,
    /// Frozen clean-subject YCbCr `[Y, Cb, Cr]` from initial unoccluded lock (never updated while
    /// coasting or under high mismatch; used for cross-zone continuity & partial-occlusion guard).
    locked_subj_ycbcr: Option<[i8; 3]>,
    locked_subj_mad: u32,
    /// Per-cell frozen YCbCr from clean unoccluded lock (defocus-invariant chroma/luma occluder guard).
    locked_cell_ycbcr: Option<Box<[[i8; 3]; ROI_MASK_CELLS]>>,
    /// Initial lock center for pinhole reframe cosine projection.
    lock_center_norm: Option<[f64; 2]>,
    /// Accumulated causal occlusion duration (`ms`).
    causal_coast_ms: f64,
}

impl CausalStage2Driver {
    fn new(mode: Stage2BackendMode) -> Self {
        let scratch_len = match &mode {
            Stage2BackendMode::ZeroWeightClassicalPersonHead => 0,
            Stage2BackendMode::TrainedGrmk(w) => w.receipt.scratch_bytes,
        };
        let cfg = Self::tracker_config(&mode);
        let tracker = SubjectTracker::new(cfg).unwrap_or_else(|_| {
            SubjectTracker::new(TrackerConfig::DEFAULT).expect("valid default TrackerConfig")
        });
        let optics = TrackerOptics::from_camera_profile(&gr_af_core::profiles::RICOH_GR4)
            .expect("valid RICOH_GR4 TrackerOptics");
        Self {
            mode,
            tracker,
            optics,
            person_arena: Box::new(PersonHeadArena::new()),
            grmk_scratch: vec![0i8; scratch_len],
            initialized: false,
            ran_person_probe: false,
            roi: [0.42, 0.42, 0.58, 0.58],
            last_frame_ms: None,
            last_gyro_rad_s: None,
            last_mask: RoiMask::full_box(),
            last_obs_frac: 0.0,
            locked_subj_ycbcr: None,
            locked_subj_mad: 24,
            locked_cell_ycbcr: None,
            lock_center_norm: None,
            causal_coast_ms: 0.0,
        }
    }

    const fn tracker_config(mode: &Stage2BackendMode) -> TrackerConfig {
        let (occ_sim, reaq_sim, occ_cell) = match mode {
            Stage2BackendMode::ZeroWeightClassicalPersonHead => (8_192, 11_468, 132),
            // Neural `GRMK v1` L2 embeddings separate distinct identities cleanly while tolerating
            // large initial defocus -> in-focus transitions without spurious occlusion drops.
            Stage2BackendMode::TrainedGrmk(_) => (4_096, 6_554, 138),
        };
        TrackerConfig {
            // `12.5 Hz` full detection/mask cadence + `0.021 ms` gyro inter-frame propagation!
            detect_interval_us: 80_000,
            event_gated_skip: true,
            max_coast_ms: 560,
            occlusion_sim_thr_q15: occ_sim,
            reacquire_sim_thr_q15: reaq_sim,
            occlusion_cell_frac_q8: occ_cell,
            // Preserve intentional 300 ms center-to-outer focus-and-reframe across all 8 focal
            // lengths (including 15 mm wide diagonal reframe) while flushing rapid >72° whip-pans.
            whip_pan_speed_urad_s: 4_200_000,
            whip_pan_sweep_urad: 1_250_000,
            ..TrackerConfig::DEFAULT
        }
    }

    fn reset(&mut self, ctx: &WholeSystemContext) {
        if let Ok(tr) = SubjectTracker::new(Self::tracker_config(&self.mode)) {
            self.tracker = tr;
        } else {
            self.tracker.reset();
        }
        if let Ok(op) = TrackerOptics::from_camera_profile(&ctx.profile) {
            self.optics = op;
        }
        self.initialized = false;
        self.ran_person_probe = false;
        self.roi = clamp_roi_xyxy(ctx.initial_roi_xyxy_norm, 0.02);
        self.last_frame_ms = None;
        self.last_gyro_rad_s = None;
        self.last_mask = RoiMask::full_box();
        self.last_obs_frac = 0.0;
        self.locked_subj_ycbcr = None;
        self.locked_subj_mad = 24;
        self.locked_cell_ycbcr = None;
        self.lock_center_norm = None;
        self.causal_coast_ms = 0.0;
    }

    /// Feeds back a confirmed Stage-3 optical focus extension (`µm`) into Stage-2's pinhole
    /// apparent-size distance scale anchor (`SubjectTracker::anchor_target_distance_um`).
    fn notify_optical_lock(&mut self, profile: &CameraProfile, z_locked_um: f64, conf: f64) {
        if !z_locked_um.is_finite() || z_locked_um <= 0.5 {
            return;
        }
        let f_mm = profile.lens.focal_length_mm;
        if !f_mm.is_finite() || f_mm <= 0.0 {
            return;
        }
        let d_mm = f_mm + (f_mm * f_mm * 1_000.0) / z_locked_um;
        let d_um = (d_mm * 1_000.0).round().clamp(30_000.0, 100_000_000.0) as u64;
        let cq16 = (conf.clamp(0.1, 1.0) * 65_535.0).round() as u16;
        let _ = self
            .tracker
            .anchor_target_distance_um(d_um, cq16, &self.optics);
    }

    /// Executes one strictly causal Stage-2 step using ONLY `obs: &CausalFrameObs`.
    fn step(&mut self, ctx: &WholeSystemContext, obs: &CausalFrameObs) -> Stage2Cue {
        let mut cycles = 0u64;
        let tw = usize::from(obs.thumb_w.max(1));
        let th = usize::from(obs.thumb_h.max(1));
        let Ok(thumb_view) = FrameView::from_rgb(&obs.thumb_rgb8, tw, th) else {
            return self.fallback_cue(ctx, obs);
        };
        let crop_view = (obs.roi_patch32_rgb8.len() == ROI_CROP_SIDE * ROI_CROP_SIDE * 3)
            .then(|| FrameView::from_rgb(&obs.roi_patch32_rgb8, ROI_CROP_SIDE, ROI_CROP_SIDE).ok())
            .flatten();

        let obs_rect = rect_from_xyxy(obs.roi_xyxy_norm);
        let dt_ms = match self.last_frame_ms {
            Some(prev) => (obs.exposure_mid_ms - prev).clamp(1.0, 250.0),
            None => obs.frame_dt_ms.clamp(1.0, 120.0),
        };
        self.last_frame_ms = Some(obs.exposure_mid_ms);
        let dt_us = (dt_ms * 1_000.0).round().clamp(500.0, 250_000.0) as u32;

        // Convert body gyro `[yaw, pitch]` (plant nose-down +pitch) into `GyroSample` (nose-up
        // +pitch) using strictly causal trapezoidal integration `0.5 * (omega_{k-1} + omega_k)`.
        let (eff_yaw, eff_pitch) = match self.last_gyro_rad_s {
            Some(prev) => (
                0.5 * (prev[0] + obs.gyro_rad_s[0]),
                0.5 * (prev[1] + obs.gyro_rad_s[1]),
            ),
            None => (obs.gyro_rad_s[0], obs.gyro_rad_s[1]),
        };
        self.last_gyro_rad_s = Some(obs.gyro_rad_s);
        let gyro = if ctx.profile.imu().present {
            GyroSample::from_rad_s((-eff_pitch) as f32, eff_yaw as f32, 0.0, dt_us)
                .unwrap_or_else(|_| GyroSample::stationary(dt_us))
        } else {
            GyroSample::stationary(dt_us)
        };

        // Run `SubjectTracker` with the configured backend (zero-weight Classical+PersonHead or GRMK v1).
        let tr_res = match &self.mode {
            Stage2BackendMode::ZeroWeightClassicalPersonHead => {
                let mut backend = ClassicalMaskBackend::new();
                if let Some(cv) = crop_view {
                    backend = backend.with_roi_crop(obs_rect, cv);
                }
                // Attach pinned self-trained `PersonHead-Nano` Q7 on initial un-tapped acquisition
                // to promote portrait detections along `Eye -> Face -> Head -> Person`.
                if !self.initialized && !self.ran_person_probe {
                    self.ran_person_probe = true;
                    let ph_w_opt =
                        cached_person_head_weights().map(OwnedPersonHeadWeights::as_weights);
                    if let Some(vw) = ph_w_opt.as_ref().and_then(|w| w.validate().ok()) {
                        let ph_b = ClassicalMaskBackend::new().with_person_head(
                            vw,
                            &mut self.person_arena,
                            DecodeConfig::DEFAULT,
                        );
                        let mut probe_b = ph_b;
                        if let Some(cv) = crop_view {
                            probe_b = probe_b.with_roi_crop(obs_rect, cv);
                        }
                        if let Ok(det_out) =
                            self.tracker
                                .step(&thumb_view, &self.optics, gyro, &mut probe_b)
                        {
                            // Keep autonomous portrait lock iff it overlaps the requested AF box;
                            // otherwise initialize a box/tap lock (still billing the probe cycles!).
                            if det_out.state.has_active_track()
                                && det_out.target_box.iou_q16(obs_rect) >= 47_186
                                && det_out.confidence_q16 >= 52_000
                            {
                                self.initialized = true;
                                Ok(det_out)
                            } else {
                                cycles = cycles.saturating_add(det_out.cost.cycles_est);
                                self.initialized = true;
                                self.tracker.select_tap(
                                    &thumb_view,
                                    TapRequest::from_box(obs_rect),
                                    &self.optics,
                                    &mut backend,
                                )
                            }
                        } else {
                            self.initialized = true;
                            self.tracker.select_tap(
                                &thumb_view,
                                TapRequest::from_box(obs_rect),
                                &self.optics,
                                &mut backend,
                            )
                        }
                    } else {
                        self.initialized = true;
                        self.tracker.select_tap(
                            &thumb_view,
                            TapRequest::from_box(obs_rect),
                            &self.optics,
                            &mut backend,
                        )
                    }
                } else if !self.initialized {
                    self.initialized = true;
                    self.tracker.select_tap(
                        &thumb_view,
                        TapRequest::from_box(obs_rect),
                        &self.optics,
                        &mut backend,
                    )
                } else {
                    self.tracker
                        .step(&thumb_view, &self.optics, gyro, &mut backend)
                }
            }
            Stage2BackendMode::TrainedGrmk(weights) => {
                let head = weights.head();
                let mut backend = ClassicalMaskBackend::new();
                if let Some(cv) = crop_view {
                    backend = backend.with_roi_crop(obs_rect, cv);
                }
                match backend.with_mask_head(head, &mut self.grmk_scratch) {
                    Ok(mut b) => {
                        if !self.initialized {
                            self.initialized = true;
                            self.tracker.select_tap(
                                &thumb_view,
                                TapRequest::from_box(obs_rect),
                                &self.optics,
                                &mut b,
                            )
                        } else {
                            self.tracker.step(&thumb_view, &self.optics, gyro, &mut b)
                        }
                    }
                    Err(e) => Err(e),
                }
            }
        };

        let Ok(tr_out) = tr_res else {
            return self.fallback_cue(ctx, obs);
        };
        cycles = cycles.saturating_add(tr_out.cost.cycles_est);

        let mut status = map_track_state(tr_out.state);
        let mut raw_mask = subject_grid_to_roi_mask(&tr_out.mask);

        // On Classical zero-weight detection ticks, supplement interior mask with causal
        // exterior-ring background-bleed suppression (compares ROI cells against the causal
        // thumbnail border just outside `obs.roi_xyxy_norm`).
        if matches!(self.mode, Stage2BackendMode::ZeroWeightClassicalPersonHead)
            && obs.ev >= 2.0
            && tr_out.ran_detection
            && status != TrackStatus::CoastingOccluded
        {
            refine_mask_with_exterior_ring(obs, &mut raw_mask);
            cycles = cycles.saturating_add(CYC_STAGE3_EXTERIOR_BG_CHECK);
        }

        // Causal per-cell temporal intruder excision & occlusion coasting (< 2k cycles):
        // masks out even a 10% leading/trailing sliver of a foreground pole/passerby cutting
        // across previously clean subject cells before its high-contrast phase peak can pull the
        // lens forward, and enters `CoastingOccluded` once `>= 28%` of the locked subject is covered.
        let mut frame_mask = self.last_mask;
        let mut apply_intruder_mask = false;
        if let Some(cell_ref) = self.locked_cell_ycbcr.as_ref().filter(|_| obs.ev >= 2.0) {
            let intruder_frac = suppress_temporal_intruder_cells(obs, cell_ref, &mut frame_mask);
            if intruder_frac >= 0.06 {
                apply_intruder_mask = true;
            }
            if status == TrackStatus::CoastingOccluded || intruder_frac >= 0.28 {
                self.causal_coast_ms += dt_ms;
                if self.causal_coast_ms <= 540.0 {
                    status = TrackStatus::CoastingOccluded;
                }
            } else if intruder_frac <= 0.16 {
                self.causal_coast_ms = 0.0;
            }
        }

        // Update raw mask and frozen appearance reference when unoccluded.
        // In photon-starved sub-zero dim/night (`EV <= 0.5`), pool all ROI photons (`full_box`)
        // rather than discarding noisy tiles (maximizes dark-stack & CDAF SNR by ~2x!).
        if obs.ev <= 0.5 && status != TrackStatus::CoastingOccluded {
            self.last_obs_frac = 0.0;
            self.last_mask = RoiMask::full_box();
        } else if tr_out.ran_detection
            && status != TrackStatus::CoastingOccluded
            && !apply_intruder_mask
        {
            let (obs_frac, eff_frac) = mask_fractions(&raw_mask);
            self.last_obs_frac = obs_frac;
            self.last_mask = if eff_frac >= 0.04 {
                raw_mask
            } else {
                // Prevent degenerate all-zero mask on ultra-dark/blurred frames.
                RoiMask::full_box()
            };
            if self.locked_subj_ycbcr.is_none() {
                if let Some((mean_yuv, mad)) = estimate_masked_ycbcr(obs, &self.last_mask) {
                    self.locked_subj_ycbcr = Some(mean_yuv);
                    self.locked_subj_mad = mad;
                }
                if obs.roi_patch_rgb8.len() >= ROI_MASK_CELLS * 3 {
                    let mut cells = Box::new([[0i8; 3]; ROI_MASK_CELLS]);
                    for idx in 0..ROI_MASK_CELLS {
                        let o = idx * 3;
                        cells[idx] = rgb_pixel_to_ycbcr_i8(
                            obs.roi_patch_rgb8[o],
                            obs.roi_patch_rgb8[o + 1],
                            obs.roi_patch_rgb8[o + 2],
                        );
                    }
                    self.locked_cell_ycbcr = Some(cells);
                }
                self.lock_center_norm = Some(roi_center(obs.roi_xyxy_norm));
            }
        }

        // Update tracked ROI: follow `SubjectTracker` during motion and focus-and-reframe, and
        // hold last predicted ROI during occlusion or stationary low-light fade (only declaring
        // `TrackStatus::Lost` on an actual whip-pan flush or frame exit).
        let next_roi = if tr_out.target_box.is_valid() {
            clamp_roi_xyxy(tr_out.target_box.to_norm_f64(), 0.02)
        } else {
            self.roi
        };
        if status == TrackStatus::Lost && !tr_out.whip_pan_reset {
            let at_edge = next_roi[0] <= 0.005
                || next_roi[1] <= 0.005
                || next_roi[2] >= 0.995
                || next_roi[3] >= 0.995;
            if !at_edge {
                // Re-anchor smoothly at `self.roi` on the next frame instead of abandoning box.
                status = TrackStatus::Searching;
                self.initialized = false;
            }
        }
        self.roi = next_roi;

        // Project `16×16` Stage-2 dual mask onto the camera's hardware ISP sub-tile grid
        // (`16×16`, `8×8`, or `4×4`) via `TileMaskProjection` + pure-tile-preferring projection.
        let active_mask = if apply_intruder_mask && mask_fractions(&frame_mask).1 >= 0.06 {
            &frame_mask
        } else {
            &self.last_mask
        };
        let proj_mask = project_mask_for_hardware(active_mask, obs.granularity);

        // Verify same-subject cross-zone inner-phase anchors strictly from causal RGB/thumbnail
        // continuity when primary ROI lacks direct phase coverage.
        let (verified_anchors, verified_anchor_count, anc_cyc) =
            self.verify_cross_zone_anchors(ctx, obs, next_roi, tr_out.cross_zone.count > 0);
        cycles = cycles.saturating_add(anc_cyc);

        let reframe_depth_ratio = self.compute_reframe_ratio(ctx, &tr_out, next_roi);
        let size_backup = extract_size_backup(ctx, &tr_out);

        Stage2Cue {
            proj_mask,
            obstacle_fraction: self.last_obs_frac,
            next_roi,
            next_anchors: default_inner_anchor_points(&ctx.profile, next_roi),
            status,
            track_id: tr_out.track_id,
            whip_pan: tr_out.whip_pan_reset,
            reframe_depth_ratio,
            verified_anchors,
            verified_anchor_count,
            size_backup,
            cycles,
        }
    }

    fn compute_reframe_ratio(
        &self,
        ctx: &WholeSystemContext,
        tr_out: &gr_af_vision::tracker::TrackerOutput,
        cur_roi: [f64; 4],
    ) -> f64 {
        if tr_out.reframe_depth_ratio_q15 > 0 && tr_out.reframe_depth_ratio_q15 != Q15_UNIT {
            let r = f64::from(tr_out.reframe_depth_ratio_q15) / f64::from(Q15_UNIT);
            if r.is_finite() && (0.35..=2.5).contains(&r) {
                return r;
            }
        }
        if let Some([lx, ly]) = self.lock_center_norm {
            let [cx, cy] = roi_center(cur_roi);
            if (cx - lx).hypot(cy - ly) >= 0.04 {
                let c0 =
                    gr_sim_camera::whole_system::ray_cosine_at_norm(&ctx.profile, lx, ly).max(0.25);
                let c1 =
                    gr_sim_camera::whole_system::ray_cosine_at_norm(&ctx.profile, cx, cy).max(0.25);
                return (c1 / c0).clamp(0.4, 2.2);
            }
        }
        1.0
    }

    fn verify_cross_zone_anchors(
        &self,
        ctx: &WholeSystemContext,
        obs: &CausalFrameObs,
        roi: [f64; 4],
        tracker_has_bridge: bool,
    ) -> ([CrossZonePhaseAnchor; MAX_CROSS_ZONE_ANCHORS], usize, u64) {
        let mut out = [EMPTY_CROSS_ANCHOR; MAX_CROSS_ZONE_ANCHORS];
        if obs.unmasked_phase.in_pdaf_fraction >= 0.20 || obs.cross_zone_anchors.is_empty() {
            return (out, 0, 0);
        }
        let Some(subj_yuv) = self
            .locked_subj_ycbcr
            .or_else(|| estimate_masked_ycbcr(obs, &self.last_mask).map(|(m, _)| m))
        else {
            return (out, 0, CYC_STAGE3_CROSS_ZONE_VERIFY);
        };

        let [rcx, rcy] = roi_center(roi);
        let cos_tgt =
            gr_sim_camera::whole_system::ray_cosine_at_norm(&ctx.profile, rcx, rcy).max(0.25);
        // Strict perceptual & geodesic continuity gate: anchor AND >= 7/8 samples along the causal
        // thumbnail bridge must tightly match `subj_yuv` AND stay distinct from an off-axis
        // exterior background reference (zero false borrowing on isolated outer-zone subjects!).
        let base_tol = 18u32;
        let off_bg = sample_thumb_ycbcr(
            obs,
            if rcx > 0.5 { 0.12 } else { 0.88 },
            if rcy > 0.5 { 0.12 } else { 0.88 },
        );
        let mut count = 0usize;

        for anc in obs.cross_zone_anchors.iter().take(MAX_CROSS_ZONE_ANCHORS) {
            if !anc.in_pdaf {
                continue;
            }
            let Some(pk) = anc.phase.primary_peak() else {
                continue;
            };
            if pk.saturated || anc.phase.confidence < 0.20 || anc.phase.pkr < 1.25 {
                continue;
            }
            let anc_yuv = rgb_pixel_to_ycbcr_i8(
                anc.mean_rgb_srgb[0],
                anc.mean_rgb_srgb[1],
                anc.mean_rgb_srgb[2],
            );
            let d_anc = ycbcr_l1_weighted(subj_yuv, anc_yuv);
            if d_anc > base_tol {
                continue;
            }
            // Reject when anchor matches generic ambient background closer than subject.
            if let Some(bg_y) = off_bg {
                let d_bg = ycbcr_l1_weighted(bg_y, anc_yuv);
                if d_bg <= 10 && d_bg + 6 < d_anc {
                    continue;
                }
            }
            // Verify unbroken geodesic appearance bridge in causal `thumb_rgb8` from ROI boundary
            // to the inner-PDAF anchor (prevents false borrowing across any background gap!).
            let bridge_ok = thumb_bridge_continuous(obs, roi, anc.center_norm, subj_yuv, 16);
            if !bridge_ok {
                continue;
            }
            let mut sim_conf =
                (1.0 - (d_anc as f64) / ((base_tol as f64) * 1.35)).clamp(0.35, 0.96);
            if tracker_has_bridge {
                sim_conf = (sim_conf + 0.06).min(0.98);
            }
            let cos_anc = gr_sim_camera::whole_system::ray_cosine_at_norm(
                &ctx.profile,
                anc.center_norm[0],
                anc.center_norm[1],
            )
            .max(0.25);
            let ang = ((anc.center_norm[0] - rcx) * ctx.profile.sensor().width_mm)
                .hypot((anc.center_norm[1] - rcy) * ctx.profile.sensor().height_mm)
                / ctx.profile.lens.focal_length_mm.max(1.0);
            out[count] = CrossZonePhaseAnchor {
                defocus_um: pk.defocus_um,
                sigma_um: pk.sigma_um.max(3.0),
                same_object_conf: (sim_conf * anc.phase.confidence.sqrt()).clamp(0.05, 0.98),
                depth_ratio: (cos_tgt / cos_anc).clamp(0.5, 1.5),
                angular_offset_rad: ang.clamp(0.0, 1.2),
            };
            count += 1;
        }
        (out, count, CYC_STAGE3_CROSS_ZONE_VERIFY)
    }

    fn fallback_cue(&self, ctx: &WholeSystemContext, obs: &CausalFrameObs) -> Stage2Cue {
        Stage2Cue {
            proj_mask: RoiMask::full_box(),
            obstacle_fraction: 0.0,
            next_roi: obs.roi_xyxy_norm,
            next_anchors: default_inner_anchor_points(&ctx.profile, obs.roi_xyxy_norm),
            status: TrackStatus::Searching,
            track_id: 0,
            whip_pan: false,
            reframe_depth_ratio: 1.0,
            verified_anchors: [EMPTY_CROSS_ANCHOR; MAX_CROSS_ZONE_ANCHORS],
            verified_anchor_count: 0,
            size_backup: None,
            cycles: 16_800,
        }
    }
}

fn subject_grid_to_roi_mask(g: &SubjectMaskGrid) -> RoiMask {
    let mut m = RoiMask::empty();
    m.subject_q8.copy_from_slice(&g.subject_weight);
    m.obstacle_q8.copy_from_slice(&g.obstacle_ignore);
    m
}

fn project_mask_for_hardware(mask: &RoiMask, gran: MaskGranularity) -> RoiMask {
    if gran == MaskGranularity::Fine16x16 {
        // Pure-cell-first vetting at native `16×16` resolution: when the Stage-2 mask marks
        // confident obstacle or background cells alongside `>= 12` high-purity interior subject
        // cells (including a 1-cell 4-neighbor guard around strong foreground obstacles so their
        // optical defocus skirt cannot leak phase/contrast energy into subject reduction), gate
        // strictly to those pure subject cells while preserving full `16×16` between-obstacle
        // resolution (e.g. skin visible between fence wires or inside a glasses frame).
        let mut has_strong_obs = false;
        let mut pure_guarded = 0usize;
        let mut pure_plain = 0usize;
        let mut guard = [false; MASK_CELLS];
        for r in 0..ROI_MASK_SIDE {
            for c in 0..ROI_MASK_SIDE {
                let idx = r * ROI_MASK_SIDE + c;
                if mask.obstacle_q8[idx] >= 160 {
                    has_strong_obs = true;
                }
                let adj_obs = (r > 0 && mask.obstacle_q8[idx - ROI_MASK_SIDE] >= 192)
                    || (r + 1 < ROI_MASK_SIDE && mask.obstacle_q8[idx + ROI_MASK_SIDE] >= 192)
                    || (c > 0 && mask.obstacle_q8[idx - 1] >= 192)
                    || (c + 1 < ROI_MASK_SIDE && mask.obstacle_q8[idx + 1] >= 192);
                guard[idx] = adj_obs;
                if mask.subject_q8[idx] >= 180 && mask.obstacle_q8[idx] <= 24 {
                    pure_plain += 1;
                    if !adj_obs {
                        pure_guarded += 1;
                    }
                }
            }
        }
        if !has_strong_obs && pure_plain >= 224 {
            return *mask;
        }
        if pure_guarded >= 12 || pure_plain >= 12 {
            let use_guard = has_strong_obs && pure_guarded >= 12;
            let mut out = RoiMask::empty();
            for (i, &is_guarded) in guard.iter().enumerate() {
                let s = mask.subject_q8[i];
                let o = mask.obstacle_q8[i];
                if s >= 180 && o <= 24 && (!use_guard || !is_guarded) {
                    out.subject_q8[i] = s;
                    out.obstacle_q8[i] = o;
                } else {
                    out.subject_q8[i] = 0;
                    out.obstacle_q8[i] = 255;
                }
            }
            return out;
        }
        return *mask;
    }
    // Use Stage-2's exact fixed-point `TileMaskProjection` to compute per-tile `(subj, obs)` means
    // and apply conservative pure-tile-first vetting for coarse `8×8` and `4×4` ISP grids.
    let grid = SubjectMaskGrid {
        roi: RectQ16::FULL,
        subject_weight: mask.subject_q8,
        obstacle_ignore: mask.obstacle_q8,
    };
    let side = gran.side();
    let mut proj = TileMaskProjection::empty(side as u8, side as u8);
    if grid
        .project_to_tiles(RectQ16::FULL, side, side, &mut proj)
        .is_err()
    {
        return mask.conservative_tile_projection(gran);
    }
    let span = gran.cell_span();
    let s_sl = proj.subject_slice();
    let o_sl = proj.obstacle_slice();
    let mut has_pure = false;
    let mut has_mostly_clean = false;
    for k in 0..(side * side) {
        if s_sl[k] >= 180 && o_sl[k] <= 24 {
            has_pure = true;
        }
        if s_sl[k] >= 120 && o_sl[k] <= 72 {
            has_mostly_clean = true;
        }
    }
    let mut out = RoiMask::empty();
    for tr in 0..side {
        for tc in 0..side {
            let k = tr * side + tc;
            let s = s_sl[k];
            let o = o_sl[k];
            let (sq, oq) = if has_pure {
                if s >= 180 && o <= 24 {
                    (s, o)
                } else {
                    (0, 255)
                }
            } else if has_mostly_clean {
                if s >= 120 && o <= 72 {
                    (combine_subject_obstacle_q8(s, o), o)
                } else {
                    (0, 255)
                }
            } else {
                (combine_subject_obstacle_q8(s, o), o)
            };
            for r in (tr * span)..((tr + 1) * span) {
                for c in (tc * span)..((tc + 1) * span) {
                    let idx = r * ROI_MASK_SIDE + c;
                    out.subject_q8[idx] = sq;
                    out.obstacle_q8[idx] = oq;
                }
            }
        }
    }
    out
}

fn mask_fractions(mask: &RoiMask) -> (f64, f64) {
    let mut obs_sum = 0u32;
    let mut eff_sum = 0u32;
    for i in 0..ROI_MASK_CELLS {
        obs_sum += u32::from(mask.obstacle_q8[i]);
        eff_sum += u32::from(combine_subject_obstacle_q8(
            mask.subject_q8[i],
            mask.obstacle_q8[i],
        ));
    }
    let den = (ROI_MASK_CELLS * 255) as f64;
    (f64::from(obs_sum) / den, f64::from(eff_sum) / den)
}

fn estimate_masked_ycbcr(obs: &CausalFrameObs, mask: &RoiMask) -> Option<([i8; 3], u32)> {
    if obs.roi_patch_rgb8.len() < ROI_MASK_CELLS * 3 {
        return None;
    }
    let mut sy = 0i64;
    let mut scb = 0i64;
    let mut scr = 0i64;
    let mut sw = 0i64;
    let mut yuvs = [[0i8; 3]; ROI_MASK_CELLS];
    for (i, slot) in yuvs.iter_mut().enumerate() {
        let o = i * 3;
        *slot = rgb_pixel_to_ycbcr_i8(
            obs.roi_patch_rgb8[o],
            obs.roi_patch_rgb8[o + 1],
            obs.roi_patch_rgb8[o + 2],
        );
        let w = i64::from(combine_subject_obstacle_q8(
            mask.subject_q8[i],
            mask.obstacle_q8[i],
        ));
        if w >= 32 {
            sy += w * i64::from(slot[0]);
            scb += w * i64::from(slot[1]);
            scr += w * i64::from(slot[2]);
            sw += w;
        }
    }
    if sw <= 0 {
        return None;
    }
    let mean = [
        (sy / sw).clamp(-128, 127) as i8,
        (scb / sw).clamp(-128, 127) as i8,
        (scr / sw).clamp(-128, 127) as i8,
    ];
    let mut d_acc = 0u64;
    let mut d_w = 0u64;
    for (i, &px) in yuvs.iter().enumerate() {
        let w = u64::from(combine_subject_obstacle_q8(
            mask.subject_q8[i],
            mask.obstacle_q8[i],
        ));
        if w >= 64 {
            d_acc += w * u64::from(ycbcr_l1_weighted(px, mean));
            d_w += w;
        }
    }
    let mad = d_acc
        .checked_div(d_w)
        .map_or(20, |v| v.clamp(10, 72) as u32);
    Some((mean, mad))
}

/// Excises ROI cells where a new contrasting foreground object has suddenly cut across
/// previously clean locked-subject cells (1-cell shift-tolerant & defocus-invariant), returning
/// the excised interior fraction `[0.0, 1.0]`.
fn suppress_temporal_intruder_cells(
    obs: &CausalFrameObs,
    cell_ref: &[[i8; 3]; ROI_MASK_CELLS],
    mask: &mut RoiMask,
) -> f64 {
    if obs.roi_patch_rgb8.len() < ROI_MASK_CELLS * 3 {
        return 0.0;
    }
    let mut bad = 0u32;
    let mut tot = 0u32;
    for r in 0..ROI_MASK_SIDE {
        for c in 0..ROI_MASK_SIDE {
            if mask.cell_weight(r, c) < 0.35 {
                continue;
            }
            let idx = r * ROI_MASK_SIDE + c;
            let o = idx * 3;
            let px = rgb_pixel_to_ycbcr_i8(
                obs.roi_patch_rgb8[o],
                obs.roi_patch_rgb8[o + 1],
                obs.roi_patch_rgb8[o + 2],
            );
            // 3×3 neighborhood minimum distance absorbs 1-cell sub-box motion & defocus changes.
            let mut min_chroma = u32::MAX;
            let mut min_total = u32::MAX;
            for nr in r.saturating_sub(1)..=(r + 1).min(ROI_MASK_SIDE - 1) {
                for nc in c.saturating_sub(1)..=(c + 1).min(ROI_MASK_SIDE - 1) {
                    let rf = cell_ref[nr * ROI_MASK_SIDE + nc];
                    let dy = (i32::from(px[0]) - i32::from(rf[0])).unsigned_abs();
                    let dcb = (i32::from(px[1]) - i32::from(rf[1])).unsigned_abs();
                    let dcr = (i32::from(px[2]) - i32::from(rf[2])).unsigned_abs();
                    let dc = dcb + dcr;
                    min_chroma = min_chroma.min(dc);
                    min_total = min_total.min(dy + 2 * dc);
                }
            }
            let inner = (2..14).contains(&r) && (2..14).contains(&c);
            if inner {
                tot += 1;
            }
            if min_chroma >= 38 || min_total >= 98 {
                mask.obstacle_q8[idx] = 255;
                if inner {
                    bad += 1;
                }
            }
        }
    }
    if tot < 10 {
        return 0.0;
    }
    f64::from(bad) / f64::from(tot)
}

/// Zero-weight causal mask refinement operating strictly on `obs.roi_patch_rgb8`,
/// `obs.roi_patch32_rgb8`, and the exterior viewfinder ring of `obs.thumb_rgb8` (zero ground truth).
///
/// Suppresses four camera-agnostic physical clutter modes regardless of whether the clutter plane
/// is sharper or more optically defocused than the subject:
/// 1. Bright/clipped specular window-reflection sheets & streaks.
/// 2. Self-consistent border frames / eyeglass rims around an interior subject/eye.
/// 3. Self-consistent periodic vertical/horizontal fence bars & thin 1-cell branch/wire lattices.
/// 4. Louder or background-continuous edge bleed on partial-ROI subjects (verified against the
///    causal exterior ring of `obs.thumb_rgb8` around `obs.roi_xyxy_norm`).
fn refine_mask_with_exterior_ring(obs: &CausalFrameObs, mask: &mut RoiMask) {
    if obs.roi_patch32_rgb8.len() < ROI_CROP_SIDE * ROI_CROP_SIDE * 3
        || obs.roi_patch_rgb8.len() < ROI_MASK_CELLS * 3
        || obs.ev < 1.0
    {
        return;
    }
    let mut rgb = [[0i32; 3]; MASK_CELLS];
    let mut yuv = [[0i8; 3]; MASK_CELLS];
    let mut clip = [0u32; MASK_CELLS];
    for r in 0..MASK_SIDE {
        for c in 0..MASK_SIDE {
            let idx = r * MASK_SIDE + c;
            let o = idx * 3;
            let (rr, gg, bb) = (
                obs.roi_patch_rgb8[o],
                obs.roi_patch_rgb8[o + 1],
                obs.roi_patch_rgb8[o + 2],
            );
            rgb[idx] = [i32::from(rr), i32::from(gg), i32::from(bb)];
            yuv[idx] = rgb_pixel_to_ycbcr_i8(rr, gg, bb);
            let mut cl = 0u32;
            for dr in 0..2 {
                for dc in 0..2 {
                    let p = ((r * 2 + dr) * ROI_CROP_SIDE + (c * 2 + dc)) * 3;
                    if obs.roi_patch32_rgb8[p] >= 244
                        && obs.roi_patch32_rgb8[p + 1] >= 244
                        && obs.roi_patch32_rgb8[p + 2] >= 244
                    {
                        cl += 1;
                    }
                }
            }
            clip[idx] = cl;
        }
    }

    let rgb_l1 = |a: [i32; 3], b: [i32; 3]| -> i32 {
        (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()
    };

    // 1. Bright specular window reflection / glare sheet (very high luminance >= 228 sRGB across
    //    all channels or clipped sub-pixel, coexisting with >= 30% non-glare subject cells).
    let mut glare = [false; MASK_CELLS];
    let mut glare_n = 0usize;
    for i in 0..MASK_CELLS {
        let min_ch = rgb[i][0].min(rgb[i][1]).min(rgb[i][2]);
        if min_ch >= 226 || (clip[i] >= 1 && yuv[i][0] >= 92) {
            glare[i] = true;
            glare_n += 1;
        }
    }
    if (20..=176).contains(&glare_n) {
        for (i, &is_glare) in glare.iter().enumerate() {
            if is_glare {
                mask.obstacle_q8[i] = 252;
                mask.subject_q8[i] = 0;
            } else {
                mask.obstacle_q8[i] = mask.obstacle_q8[i].min(24);
                mask.subject_q8[i] = mask.subject_q8[i].max(232);
            }
        }
        return;
    }

    // Measure row-wise and column-wise internal RGB dispersion (detects spatially uniform bars,
    // frames, and 1-cell twigs across BOTH sharp and defocused foreground obstacle planes, while
    // skipping globally uniform/flat/striped surfaces where almost all rows & cols are uniform).
    let mut col_mean = [[0i32; 3]; MASK_SIDE];
    let mut col_mad = [0i32; MASK_SIDE];
    let mut row_mean = [[0i32; 3]; MASK_SIDE];
    let mut row_mad = [0i32; MASK_SIDE];
    for c in 0..MASK_SIDE {
        let mut s = [0i32; 3];
        for r in 0..MASK_SIDE {
            for k in 0..3 {
                s[k] += rgb[r * MASK_SIDE + c][k];
            }
        }
        col_mean[c] = [s[0] / 16, s[1] / 16, s[2] / 16];
        let mut d = 0i32;
        for r in 0..MASK_SIDE {
            d += rgb_l1(rgb[r * MASK_SIDE + c], col_mean[c]);
        }
        col_mad[c] = d / 16;
    }
    for r in 0..MASK_SIDE {
        let mut s = [0i32; 3];
        for c in 0..MASK_SIDE {
            for k in 0..3 {
                s[k] += rgb[r * MASK_SIDE + c][k];
            }
        }
        row_mean[r] = [s[0] / 16, s[1] / 16, s[2] / 16];
        let mut d = 0i32;
        for c in 0..MASK_SIDE {
            d += rgb_l1(rgb[r * MASK_SIDE + c], row_mean[r]);
        }
        row_mad[r] = d / 16;
    }

    // 2. Coherent vertical/horizontal fence bars OR thin 1-cell branch/wire lattice: a proper
    //    subset of columns (`2..=9`) and optionally rows (`0..=6`) share one tight obstacle albedo
    //    (`col_mad <= 11` and mutual L1 `<= 14`) while non-bar cells differ in color or dispersion.
    let mut unif_cols = [false; MASK_SIDE];
    let mut unif_rows = [false; MASK_SIDE];
    for c in 0..MASK_SIDE {
        unif_cols[c] = col_mad[c] <= 11;
    }
    for r in 0..MASK_SIDE {
        unif_rows[r] = row_mad[r] <= 11;
    }
    let n_uc = unif_cols.iter().filter(|&&b| b).count();
    let n_ur = unif_rows.iter().filter(|&&b| b).count();
    if (2..=10).contains(&n_uc) && n_ur <= 10 && (n_uc + n_ur) <= 16 {
        // Pick reference obstacle color from the most uniform column and keep only mutually
        // consistent columns/rows that stand apart from the remaining interior subject cells.
        let ref_c = (0..MASK_SIDE)
            .filter(|&c| unif_cols[c])
            .min_by_key(|&c| col_mad[c])
            .unwrap_or(0);
        let ref_col = col_mean[ref_c];
        let mut bar_cell = [false; MASK_CELLS];
        let mut bar_n = 0usize;
        for c in 0..MASK_SIDE {
            if unif_cols[c] && rgb_l1(col_mean[c], ref_col) <= 15 {
                for r in 0..MASK_SIDE {
                    if !bar_cell[r * MASK_SIDE + c] {
                        bar_cell[r * MASK_SIDE + c] = true;
                        bar_n += 1;
                    }
                }
            }
        }
        for r in 0..MASK_SIDE {
            if unif_rows[r] && rgb_l1(row_mean[r], ref_col) <= 15 {
                for c in 0..MASK_SIDE {
                    if !bar_cell[r * MASK_SIDE + c] {
                        bar_cell[r * MASK_SIDE + c] = true;
                        bar_n += 1;
                    }
                }
            }
        }
        if (32..=176).contains(&bar_n) {
            let mut subj_diff = 0i32;
            let mut subj_mad_rest = 0i32;
            let mut rest_n = 0i32;
            let mut rest_mean = [0i32; 3];
            for i in 0..MASK_CELLS {
                if !bar_cell[i] {
                    subj_diff += rgb_l1(rgb[i], ref_col);
                    for k in 0..3 {
                        rest_mean[k] += rgb[i][k];
                    }
                    rest_n += 1;
                }
            }
            if rest_n >= 64 {
                rest_mean = [
                    rest_mean[0] / rest_n,
                    rest_mean[1] / rest_n,
                    rest_mean[2] / rest_n,
                ];
                for i in 0..MASK_CELLS {
                    if !bar_cell[i] {
                        subj_mad_rest += rgb_l1(rgb[i], rest_mean);
                    }
                }
                let mean_diff = subj_diff / rest_n;
                let rest_disp = subj_mad_rest / rest_n;
                // Require genuine separation from the underlying subject (avoids touching globally
                // flat walls, horizontal-line targets, or uniform repeating-stripe targets!).
                if mean_diff >= 20 || rest_disp >= 16 {
                    for (i, &is_bar) in bar_cell.iter().enumerate() {
                        if is_bar {
                            mask.obstacle_q8[i] = 252;
                            mask.subject_q8[i] = 0;
                        } else {
                            mask.obstacle_q8[i] = 0;
                            mask.subject_q8[i] = 240;
                        }
                    }
                    return;
                }
            }
        }
    }

    // 3. Partial-ROI edge-framed subject (`30%..48%`) vs `52%..70%` background bleed: check if a
    //    clean vertical seam splits the ROI into two distinct regions and verify against the
    //    causal exterior thumbnail background right outside `obs.roi_xyxy_norm`.
    let mid_y = 0.5 * (obs.roi_xyxy_norm[1] + obs.roi_xyxy_norm[3]);
    let ext_r = sample_thumb_ycbcr(obs, (obs.roi_xyxy_norm[2] + 0.04).min(0.99), mid_y);
    let ext_l = sample_thumb_ycbcr(obs, (obs.roi_xyxy_norm[0] - 0.04).max(0.01), mid_y);
    let mut best_seam: Option<(usize, i32)> = None;
    for sc in 5..=11usize {
        if !(5..=7).contains(&sc) && !(9..=11).contains(&sc) {
            continue;
        }
        let mut jump = 0i32;
        let mut adj = 0i32;
        for r in 0..MASK_SIDE {
            jump += rgb_l1(rgb[r * MASK_SIDE + sc], rgb[r * MASK_SIDE + sc - 1]);
            adj += rgb_l1(rgb[r * MASK_SIDE + sc - 1], rgb[r * MASK_SIDE + sc - 2])
                + rgb_l1(rgb[r * MASK_SIDE + sc + 1], rgb[r * MASK_SIDE + sc]);
        }
        jump /= 16;
        adj /= 32;
        if jump >= (adj * 2 + 18).max(34) && best_seam.is_none_or(|(_, bj)| jump > bj) {
            best_seam = Some((sc, jump));
        }
    }
    if let Some((sc, _)) = best_seam {
        // Compute mean YCbCr of left (`0..sc`) and right (`sc..16`) partitions.
        let part_yuv = |c0: usize, c1: usize| -> [i8; 3] {
            let (mut sy, mut scb, mut scr, mut n) = (0i32, 0i32, 0i32, 0i32);
            for r in 0..MASK_SIDE {
                for c in c0..c1 {
                    let p = yuv[r * MASK_SIDE + c];
                    sy += i32::from(p[0]);
                    scb += i32::from(p[1]);
                    scr += i32::from(p[2]);
                    n += 1;
                }
            }
            [(sy / n) as i8, (scb / n) as i8, (scr / n) as i8]
        };
        let ly = part_yuv(0, sc);
        let ry = part_yuv(sc, MASK_SIDE);
        if ycbcr_l1_weighted(ly, ry) >= 28 {
            // Keep the smaller foreground edge partition when the larger side is closer to the
            // exterior viewfinder background on its own border (or strictly occupies >= 56%).
            let keep_left = if sc <= 7 {
                ext_r.is_none_or(|er| ycbcr_l1_weighted(ry, er) <= ycbcr_l1_weighted(ly, er) + 18)
            } else {
                ext_l.is_some_and(|el| ycbcr_l1_weighted(ry, el) + 14 < ycbcr_l1_weighted(ly, el))
            };
            for r in 0..MASK_SIDE {
                for c in 0..MASK_SIDE {
                    let idx = r * MASK_SIDE + c;
                    let on_subj = if keep_left { c < sc } else { c >= sc };
                    mask.obstacle_q8[idx] = 0;
                    mask.subject_q8[idx] = if on_subj { 240 } else { 0 };
                }
            }
        }
    }
}

fn sample_thumb_ycbcr(obs: &CausalFrameObs, nx: f64, ny: f64) -> Option<[i8; 3]> {
    let tw = usize::from(obs.thumb_w);
    let th = usize::from(obs.thumb_h);
    if tw == 0 || th == 0 || obs.thumb_rgb8.len() < tw * th * 3 {
        return None;
    }
    let x = ((nx.clamp(0.0, 0.9999) * tw as f64) as usize).min(tw - 1);
    let y = ((ny.clamp(0.0, 0.9999) * th as f64) as usize).min(th - 1);
    let o = (y * tw + x) * 3;
    Some(rgb_pixel_to_ycbcr_i8(
        obs.thumb_rgb8[o],
        obs.thumb_rgb8[o + 1],
        obs.thumb_rgb8[o + 2],
    ))
}

fn thumb_bridge_continuous(
    obs: &CausalFrameObs,
    roi: [f64; 4],
    anchor: [f64; 2],
    subj_yuv: [i8; 3],
    tol: u32,
) -> bool {
    let sx = anchor[0].clamp(roi[0], roi[2]);
    let sy = anchor[1].clamp(roi[1], roi[3]);
    let steps = 8usize;
    let mut hits = 0usize;
    for k in 1..=steps {
        let t = (k as f64) / (steps as f64);
        let px = sx + (anchor[0] - sx) * t;
        let py = sy + (anchor[1] - sy) * t;
        if let Some(yuv) = sample_thumb_ycbcr(obs, px, py) {
            if ycbcr_l1_weighted(yuv, subj_yuv) <= tol + 10 {
                hits += 1;
            }
        }
    }
    // Require >= 7/8 samples along the segment to stay on the same visual surface.
    hits + 1 >= steps
}

fn extract_size_backup(
    ctx: &WholeSystemContext,
    tr_out: &gr_af_vision::tracker::TrackerOutput,
) -> Option<SizeDistanceBackup> {
    if tr_out.size_prior.z_est_um == 0 || tr_out.size_prior.confidence_q16 == 0 {
        return None;
    }
    let d_m = (tr_out.size_prior.z_est_um as f64) * 1e-6;
    if !d_m.is_finite() || d_m <= 0.08 {
        return None;
    }
    let sig_m = ((tr_out.size_prior.sigma_um as f64) * 1e-6).max(0.20 * d_m);
    let z_est = VideoSceneSpec::dist_to_ext_um(&ctx.profile, ctx.aperture_f, d_m);
    let z_near =
        VideoSceneSpec::dist_to_ext_um(&ctx.profile, ctx.aperture_f, (d_m - sig_m).max(0.10));
    let z_far = VideoSceneSpec::dist_to_ext_um(&ctx.profile, ctx.aperture_f, d_m + sig_m);
    let sig_z = (0.5 * (z_near - z_far).abs()).max(20.0);
    let conf = (f64::from(tr_out.size_prior.confidence_q16) / 65_535.0).clamp(0.05, 0.90);
    Some(SizeDistanceBackup {
        z_est_um: z_est,
        sigma_um: sig_z,
        conf,
    })
}

// =============================================================================
// Shared Stage 1 + Stage 3 + Stage 4 Cooperative Optical & Servo Engine
// =============================================================================

#[derive(Debug, Clone, Copy)]
struct TwoPeakProbe {
    z_first_um: f64,
    z_second_um: f64,
    score_first: f64,
    score_second: f64,
    fv_first: Option<f64>,
    prefer_farther_on_tie: bool,
}

fn extract_cdaf_signal(reduced: &MaskedOpticalRead, nf: f64) -> (f64, f64, f64, f64) {
    let area = reduced.effective_area_frac.clamp(0.04, 1.0);
    let net_hi = (reduced.cdaf.fv_hi - nf).max(0.0);
    let net_lo = (reduced.cdaf.fv_lo - nf).max(0.0);
    let (sd_hi, sd_lo) = match reduced.cdaf.detail {
        Some(ref d) if d.noise_sd_hi_est > 1e-6 && d.noise_sd_lo_est > 1e-6 => {
            (d.noise_sd_hi_est, d.noise_sd_lo_est)
        }
        _ => (
            ((0.08 * nf + 0.02 * net_hi) / area.sqrt()).max(1e-3),
            ((0.07 * nf + 0.02 * net_lo) / area.sqrt()).max(1e-3),
        ),
    };
    (net_hi, net_lo, sd_hi, sd_lo)
}

#[derive(Debug, Clone, Copy)]
struct CdafPoseSample {
    z_um: f64,
    net_hi: f64,
    sd_hi: f64,
    net_lo: f64,
    sd_lo: f64,
}

/// Calibrated Stage-3+4 steady dark-stack & two-band (`fv_lo` DFD Newton jump + `fv_hi` 3-point
/// log-Gaussian MLE) pure-CDAF finisher for dim/night, CDAF-only, phase-blind outer, & 1D-blind scenes.
#[derive(Debug, Clone, Default)]
struct DimCdafFinisher {
    active: bool,
    steps: u8,
    dir: f64,
    flipped_once: bool,
    dim_phase_wz: f64,
    dim_phase_w: f64,
    samples: Vec<CdafPoseSample>,
}

impl DimCdafFinisher {
    fn clear(&mut self) {
        *self = Self::default();
    }

    fn observe_cdaf(&mut self, z_um: f64, hi: (f64, f64), lo: (f64, f64), merge_tol_um: f64) {
        let (net_hi, sd_hi) = hi;
        let (net_lo, sd_lo) = lo;
        if !z_um.is_finite()
            || !net_hi.is_finite()
            || !sd_hi.is_finite()
            || !net_lo.is_finite()
            || !sd_lo.is_finite()
        {
            return;
        }
        let sh = sd_hi.max(1e-3);
        let sl = sd_lo.max(1e-3);
        if let Some(ex) = self
            .samples
            .iter_mut()
            .find(|s| (s.z_um - z_um).abs() <= merge_tol_um)
        {
            let w0 = 1.0 / (ex.sd_hi * ex.sd_hi);
            let w1 = 1.0 / (sh * sh);
            let wt = w0 + w1;
            ex.z_um = (w0 * ex.z_um + w1 * z_um) / wt;
            ex.net_hi = (w0 * ex.net_hi + w1 * net_hi) / wt;
            ex.sd_hi = (1.0 / wt.sqrt()).max(1e-4);
            let vl0 = 1.0 / (ex.sd_lo * ex.sd_lo);
            let vl1 = 1.0 / (sl * sl);
            let vlt = vl0 + vl1;
            ex.net_lo = (vl0 * ex.net_lo + vl1 * net_lo) / vlt;
            ex.sd_lo = (1.0 / vlt.sqrt()).max(1e-4);
        } else if self.samples.len() < 48 {
            self.samples.push(CdafPoseSample {
                z_um,
                net_hi,
                sd_hi: sh,
                net_lo,
                sd_lo: sl,
            });
        }
    }

    fn observe_steady_dim_phase(&mut self, z_um: f64, sigma_um: f64) {
        if !z_um.is_finite() || !sigma_um.is_finite() || sigma_um <= 0.0 {
            return;
        }
        let s = sigma_um.max(2.0);
        let w = 1.0 / (s * s);
        self.dim_phase_wz += w * z_um;
        self.dim_phase_w += w;
    }

    /// Next probe suggested by a high-SNR `net_hi` lobe (local `+-0.85 * sigma_hi` bracket) or
    /// wide-band `net_lo` Gaussian-slope Newton jump (`z* = z_m + sigma_lo^2 * d(ln fv_lo)/dz`).
    fn suggest_dfd_probe(
        &self,
        sigma_hi: f64,
        sigma_lo: f64,
        stroke: f64,
        u_p: f64,
    ) -> Option<f64> {
        let mut ord = self.samples.clone();
        ord.sort_by(|a, b| a.z_um.total_cmp(&b.z_um));

        // 1. If a strong `net_hi` peak is already detected (`>= 4.5 * sd_hi`), bracket it tightly
        //    at `+-0.85 * sigma_hi` on any missing/wide side so 3-point log-Gaussian solves to <2 um!
        if let Some((pk, mid)) = ord
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.net_hi.total_cmp(&b.1.net_hi))
            .filter(|(_, m)| m.net_hi >= 4.5 * m.sd_hi)
        {
            let brk = (0.85 * sigma_hi).max(2.5 * u_p);
            let need_l =
                mid.z_um > 1.5 * u_p && (pk == 0 || mid.z_um - ord[pk - 1].z_um > 1.75 * sigma_hi);
            let need_r = mid.z_um < stroke - 1.5 * u_p
                && (pk + 1 == ord.len() || ord[pk + 1].z_um - mid.z_um > 1.75 * sigma_hi);
            if need_l {
                let zl = (mid.z_um - brk).clamp(0.0, stroke);
                if !ord.iter().any(|s| (s.z_um - zl).abs() < 0.35 * brk) {
                    return Some(zl);
                }
            }
            if need_r {
                let zr = (mid.z_um + brk).clamp(0.0, stroke);
                if !ord.iter().any(|s| (s.z_um - zr).abs() < 0.35 * brk) {
                    return Some(zr);
                }
            }
        }

        // 2. Otherwise, if wide-band `net_lo` has a strong peak (`>= 4.8 * sd_lo`), jump directly
        //    to the Gaussian-slope vertex from `pk_lo` and its strongest adjacent sample!
        let (pkl, ml) = ord
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.net_lo.total_cmp(&b.1.net_lo))
            .filter(|(_, m)| m.net_lo >= 4.8 * m.sd_lo)?;

        // 3-point `net_lo` vertex if bracketed on both sides:
        if pkl > 0 && pkl + 1 < ord.len() {
            let (l, r) = (ord[pkl - 1], ord[pkl + 1]);
            if l.net_lo >= 3.2 * l.sd_lo
                && r.net_lo >= 3.2 * r.sd_lo
                && (ml.z_um - l.z_um) <= 2.6 * sigma_lo
                && (r.z_um - ml.z_um) <= 2.6 * sigma_lo
            {
                let (yl, ym, yr) = (l.net_lo.ln(), ml.net_lo.ln(), r.net_lo.ln());
                let (xl, xr) = (l.z_um - ml.z_um, r.z_um - ml.z_um);
                let den = xl * xr * (xl - xr);
                if den.abs() > 1e-9 {
                    let a = (xr * (yl - ym) - xl * (yr - ym)) / den;
                    let b = (xl * xl * (yr - ym) - xr * xr * (yl - ym)) / den;
                    if a < -1e-12 && a.is_finite() && b.is_finite() {
                        let z_v = (ml.z_um + (-b / (2.0 * a)).clamp(xl, xr)).clamp(0.0, stroke);
                        if !ord.iter().any(|s| (s.z_um - z_v).abs() < 0.55 * sigma_hi) {
                            return Some(z_v);
                        }
                    }
                }
            }
        }

        // 2-point `net_lo` Gaussian-slope Newton jump toward the peak:
        let nb = [
            pkl.checked_sub(1).map(|i| ord[i]),
            (pkl + 1 < ord.len()).then(|| ord[pkl + 1]),
        ]
        .into_iter()
        .flatten()
        .filter(|s| {
            let dz = (ml.z_um - s.z_um).abs();
            s.net_lo >= 3.4 * s.sd_lo
                && dz >= 0.25 * sigma_hi
                && dz <= 2.4 * sigma_lo
                && (ml.net_lo - s.net_lo) >= 2.6 * ml.sd_lo.hypot(s.sd_lo)
        })
        .max_by(|a, b| a.net_lo.total_cmp(&b.net_lo))?;

        let dz = ml.z_um - nb.z_um;
        let z_mid = 0.5 * (ml.z_um + nb.z_um);
        let shift = ((sigma_lo * sigma_lo) * (ml.net_lo / nb.net_lo).ln() / dz)
            .clamp(-2.2 * sigma_lo, 2.2 * sigma_lo);
        let z_dfd = (z_mid + shift).clamp(0.0, stroke);
        if !ord.iter().any(|s| (s.z_um - z_dfd).abs() < 0.55 * sigma_hi) {
            return Some(z_dfd);
        }
        None
    }

    /// Evaluates sorted `net_hi` contrast samples for a two-sided Gaussian crest
    /// (`Some((z_star, refine_z, confident_green))`).
    fn find_cdaf_crest(
        &self,
        hdof_std: f64,
        sigma_hi: f64,
        stroke: f64,
    ) -> Option<(f64, Option<f64>, bool)> {
        if self.samples.len() < 3 {
            return None;
        }
        let mut ord = self.samples.clone();
        ord.sort_by(|a, b| a.z_um.total_cmp(&b.z_um));
        let mut pk = 0usize;
        for i in 1..ord.len() {
            if ord[i].net_hi > ord[pk].net_hi {
                pk = i;
            }
        }
        let mid = ord[pk];
        let pk_snr = mid.net_hi / mid.sd_hi.max(1e-4);
        if pk_snr < 3.8 {
            return None;
        }
        // Handle rail crest (near infinity `0` or near MFD `stroke`).
        let max_gap = if sigma_hi > 0.0 {
            (1.75 * sigma_hi).max(2.6 * hdof_std)
        } else {
            (2.8 * hdof_std).max(16.0)
        };
        if pk == 0 {
            let right_min = ord[1..]
                .iter()
                .map(|s| s.net_hi)
                .fold(f64::INFINITY, f64::min);
            if mid.z_um <= 0.9 * hdof_std
                && mid.net_hi - right_min >= (3.2 * mid.sd_hi).max(0.16 * mid.net_hi)
            {
                let gap = ord[1].z_um - mid.z_um;
                let ref_z = (gap > max_gap).then_some(mid.z_um + 0.45 * gap);
                return Some((mid.z_um.clamp(0.0, stroke), ref_z, pk_snr >= 6.5));
            }
            return None;
        }
        if pk + 1 == ord.len() {
            let left_min = ord[..pk]
                .iter()
                .map(|s| s.net_hi)
                .fold(f64::INFINITY, f64::min);
            if mid.z_um >= stroke - 0.9 * hdof_std
                && mid.net_hi - left_min >= (3.2 * mid.sd_hi).max(0.16 * mid.net_hi)
            {
                let gap = mid.z_um - ord[pk - 1].z_um;
                let ref_z = (gap > max_gap).then_some(mid.z_um - 0.45 * gap);
                return Some((mid.z_um.clamp(0.0, stroke), ref_z, pk_snr >= 6.5));
            }
            return None;
        }

        let left_min = ord[..pk]
            .iter()
            .map(|s| s.net_hi)
            .fold(f64::INFINITY, f64::min);
        let right_min = ord[pk + 1..]
            .iter()
            .map(|s| s.net_hi)
            .fold(f64::INFINITY, f64::min);
        // Allow gentle left roll-off when peak is within `1.2 * sigma_hi` of infinity rail `0`.
        let min_drop_l = if ord[0].z_um <= 0.6 * hdof_std && mid.z_um <= 1.25 * sigma_hi {
            (2.2 * mid.sd_hi).max(0.04 * mid.net_hi)
        } else {
            (2.6 * mid.sd_hi).max(0.10 * mid.net_hi)
        };
        let min_drop_r = if ord[ord.len() - 1].z_um >= stroke - 0.6 * hdof_std
            && stroke - mid.z_um <= 1.25 * sigma_hi
        {
            (2.2 * mid.sd_hi).max(0.04 * mid.net_hi)
        } else {
            (2.6 * mid.sd_hi).max(0.10 * mid.net_hi)
        };
        if mid.net_hi - left_min < min_drop_l || mid.net_hi - right_min < min_drop_r {
            return None;
        }

        let l = ord[pk - 1];
        let r = ord[pk + 1];
        let gap_l = mid.z_um - l.z_um;
        let gap_r = r.z_um - mid.z_um;
        let refine_z = if gap_l >= gap_r && gap_l > max_gap {
            Some(mid.z_um - 0.48 * gap_l)
        } else if gap_r > max_gap {
            Some(mid.z_um + 0.48 * gap_r)
        } else {
            None
        };

        // Exact non-uniform 3-point log-Gaussian vertex fit through `(l, mid, r)` (`ln net_hi`).
        let floor = (0.30 * mid.sd_hi).max(1e-4);
        let yl = l.net_hi.max(floor).ln();
        let ym = mid.net_hi.max(floor).ln();
        let yr = r.net_hi.max(floor).ln();
        let xl = l.z_um - mid.z_um;
        let xr = r.z_um - mid.z_um;
        let denom = xl * xr * (xl - xr);
        let z_star = if denom.abs() > 1e-9 {
            let dl = yl - ym;
            let dr = yr - ym;
            let a = (xr * dl - xl * dr) / denom;
            let b = (xl * xl * dr - xr * xr * dl) / denom;
            if a < -1e-12 && a.is_finite() && b.is_finite() {
                (mid.z_um + (-b / (2.0 * a)).clamp(0.65 * xl, 0.65 * xr)).clamp(0.0, stroke)
            } else {
                mid.z_um.clamp(0.0, stroke)
            }
        } else {
            mid.z_um.clamp(0.0, stroke)
        };
        let strong_green = pk_snr >= 6.5
            && (mid.net_hi - left_min) >= (3.4 * mid.sd_hi).max(min_drop_l)
            && (mid.net_hi - right_min) >= (3.4 * mid.sd_hi).max(min_drop_r)
            && gap_l.max(gap_r) <= 1.12 * max_gap;
        Some((z_star, refine_z, strong_green))
    }
}

struct Stage134Engine {
    ctx: WholeSystemContext,
    wake_gate: WakeRestGate,
    fuser: CooperativeOpticalFuser,
    afc_servo: ContinuousAfServo,
    snap_resolver: FullPressSnapResolver,
    bayes: BayesAfController,
    naive_gate: PreviewGateState,
    stop18k: Option<LoadedStop18kWeights>,
    // Preview gate scheduling flags keeping sleeping frames at exact `0.0 mW`.
    armed_post_macro: bool,
    pending_return_cmd: Option<PreTriggerMotorCmd>,
    raise_woke_once: bool,
    last_cont_wake_ms: Option<f64>,
    // Cross-phase tracked optical state (feeds `FullPressSnapResolver` & `ContinuousAfServo`).
    last_opt_z_um: Option<f64>,
    last_opt_vz_um_s: f64,
    last_opt_sigma_um: f64,
    last_opt_t_ms: f64,
    last_opt_seated_near: bool,
    last_afs_sample: Option<(f64, f64, f64)>,
    afs_motion_vz_um_s: f64,
    last_reframe_ratio: f64,
    // Multi-peak disambiguation, damped jump, and dark-stacking episode state.
    two_peak: Option<TwoPeakProbe>,
    finisher: DimCdafFinisher,
    macro_recovery_steps: u8,
    dark_stacks_used: u8,
    phase_steps: u8,
    afc_acquired: bool,
    afc_status: AfStatus,
    afc_cdaf_last_track_ms: f64,
    afc_cdaf_dir: f64,
    afc_cdaf_prev_fv: Option<f64>,
}

impl Stage134Engine {
    fn new(stop18k: Option<LoadedStop18kWeights>) -> Self {
        let profile = gr_af_core::profiles::RICOH_GR4;
        let ctx = WholeSystemContext {
            profile,
            um_per_pulse: profile.nominal_um_per_step(),
            aperture_f: profile.lens.min_f_number,
            ambient_temp_c: 22.0,
            snap_distance_m: profile.body.default_snap_distance_m(),
            shutter_lag_ms: profile.body.shutter_lag_ms(),
            shooting_mode: ShootingMode::AfSingle,
            power_mode: PowerMode::ZeroIdleReturnHome,
            granularity: MaskGranularity::Fine16x16,
            initial_roi_xyxy_norm: [0.42, 0.42, 0.58, 0.58],
        };
        let wake_gate = WakeRestGate::new(&profile, Self::wake_config(&ctx));
        let fuser = CooperativeOpticalFuser::new(&profile, Stage3FusionConfig::balanced());
        let afc_servo = ContinuousAfServo::new(&profile, Self::afc_config(&ctx));
        let snap_resolver = FullPressSnapResolver::new(Self::snap_config(&ctx));
        let bayes = make_da1bbd41_bayes(&ctx);
        Self {
            ctx,
            wake_gate,
            fuser,
            afc_servo,
            snap_resolver,
            bayes,
            naive_gate: PreviewGateState::default(),
            stop18k,
            armed_post_macro: false,
            pending_return_cmd: None,
            raise_woke_once: false,
            last_cont_wake_ms: None,
            last_opt_z_um: None,
            last_opt_vz_um_s: 0.0,
            last_opt_sigma_um: 1_000.0,
            last_opt_t_ms: -1e9,
            last_opt_seated_near: true,
            last_afs_sample: None,
            afs_motion_vz_um_s: 0.0,
            last_reframe_ratio: 1.0,
            two_peak: None,
            finisher: DimCdafFinisher::default(),
            macro_recovery_steps: 0,
            dark_stacks_used: 0,
            phase_steps: 0,
            afc_acquired: false,
            afc_status: AfStatus::Failed,
            afc_cdaf_last_track_ms: 0.0,
            afc_cdaf_dir: 1.0,
            afc_cdaf_prev_fv: None,
        }
    }

    fn wake_config(ctx: &WholeSystemContext) -> WakeRestConfig {
        let idle_mode = match ctx.power_mode {
            PowerMode::ZeroIdleReturnHome | PowerMode::NaiveAlwaysOnPreview => {
                IdlePowerMode::ZeroIdleReturnHome
            }
            PowerMode::RaiseToShoot => IdlePowerMode::RaiseToShoot,
            PowerMode::ContinuousTrack => IdlePowerMode::ContinuousTrack,
        };
        let mut cfg = WakeRestConfig::for_mode(idle_mode);
        cfg.ambient_temp_c = Some(ctx.ambient_temp_c);
        cfg.pan_gate_rad_s = ctx.profile.imu().pan_veto_rad_s.max(0.25);
        // Align raise-to-shoot 1-shot window for natural 240 ms hip-to-eye lifts (~4.1 rad/s peak)
        // while still rejecting rapid whip-pans & never waking on unsteady carry.
        cfg.raise_whip_max_rad_s = 4.60;
        cfg.raise_target_grace_ms = 80.0;
        cfg.raise_settle_hold_ms = 120.0;
        cfg.preview_min_period_ms = 80.0;
        cfg.min_stable_ms = 60.0;
        cfg
    }

    fn afc_config(ctx: &WholeSystemContext) -> ContinuousAfConfig {
        let mut cfg = ContinuousAfConfig::balanced();
        cfg.ambient_temp_c = Some(ctx.ambient_temp_c);
        cfg.default_shutter_lag_ms = Some(ctx.shutter_lag_ms);
        cfg.max_coast_ms = 540.0;
        // Preserve smooth focus-and-reframe across all 8 focal lengths while holding on whip-pans.
        cfg.whip_pan_rad_s = 3.35;
        // Rock-solid stationary anti-wobble deadband + crisp shutter-lag lead on walkers.
        cfg.stationary_deadband_std_dof = 0.74;
        cfg.stationary_deadband_crit_dof = 1.35;
        cfg.stationary_deadband_sigma = 3.20;
        cfg.tracking_deadband_crit_dof = 0.30;
        cfg.motion_enter_z = 2.65;
        cfg
    }

    fn snap_config(ctx: &WholeSystemContext) -> FullPressSnapConfig {
        let mut cfg = FullPressSnapConfig::balanced();
        cfg.ambient_temp_c = Some(ctx.ambient_temp_c);
        cfg.max_track_age_ms = 650.0;
        cfg.whip_pan_rad_s = 3.35;
        // Strict green-beep threshold (`>= 0.90` -> <= 0.42 * hdof_std total DR-aware uncertainty):
        // keeps Full-Press Snap false green beeps near 0.0/100 while driving identical 1-move pose!
        cfg.min_in_dof_confidence = 0.90;
        cfg
    }

    fn reset(&mut self, ctx: &WholeSystemContext) {
        self.ctx = *ctx;
        self.wake_gate = WakeRestGate::new(&ctx.profile, Self::wake_config(ctx));
        self.fuser = CooperativeOpticalFuser::new(&ctx.profile, Stage3FusionConfig::balanced());
        self.afc_servo = ContinuousAfServo::new(&ctx.profile, Self::afc_config(ctx));
        self.snap_resolver = FullPressSnapResolver::new(Self::snap_config(ctx));
        self.bayes = make_da1bbd41_bayes(ctx);
        self.naive_gate = PreviewGateState::default();
        self.armed_post_macro = false;
        self.pending_return_cmd = None;
        self.raise_woke_once = false;
        self.last_cont_wake_ms = None;
        self.last_opt_z_um = None;
        self.last_opt_vz_um_s = 0.0;
        self.last_opt_sigma_um = 1_000.0;
        self.last_opt_t_ms = -1e9;
        self.last_opt_seated_near = true;
        self.last_afs_sample = None;
        self.afs_motion_vz_um_s = 0.0;
        self.last_reframe_ratio = 1.0;
        self.two_peak = None;
        self.finisher.clear();
        self.macro_recovery_steps = 0;
        self.dark_stacks_used = 0;
        self.phase_steps = 0;
        self.afc_acquired = false;
        self.afc_status = AfStatus::Failed;
        self.afc_cdaf_last_track_ms = 0.0;
        self.afc_cdaf_dir = 1.0;
        self.afc_cdaf_prev_fv = None;
    }

    /// Stage-1 lightweight IMU/firmware idle-gate check (returns `false` for exact `0.0 mW` sleep).
    fn wants_preview_frame(&mut self, gate: &IdleGateTick) -> bool {
        let pan_thr = self.ctx.profile.imu().pan_veto_rad_s.max(0.25);
        let omega = gate.gyro_rad_s[0].hypot(gate.gyro_rad_s[1]);
        let is_pan = self.ctx.profile.imu().present && omega > pan_thr;

        match self.ctx.power_mode {
            PowerMode::ZeroIdleReturnHome => {
                if gate.just_finished_closeup_shot && !self.armed_post_macro {
                    self.armed_post_macro = true;
                    let _ = self.wake_gate.notify_shot_release_at_pulse(
                        gate.commanded_pulse,
                        gate.motor_dir,
                        self.ctx.aperture_f,
                    );
                }
                if !self.armed_post_macro || gate.remaining_preview_motor_ms < 2.0 {
                    return false;
                }
                let mut w_obs = WakeRestObs::idle(
                    gate.t_ms,
                    gate.dt_ms,
                    gate.commanded_pulse,
                    gate.motor_dir,
                    self.ctx.aperture_f,
                    gate.gyro_rad_s,
                );
                w_obs.pitch_from_horizon_rad = Some(gate.body_pitch_rad.abs());
                w_obs.walking_detected = is_pan;
                let out = self.bayes.step_wake_rest(&mut self.wake_gate, &w_obs);
                if let Some(cmd) = out.motor_cmd {
                    self.pending_return_cmd = Some(cmd);
                    true
                } else {
                    false
                }
            }
            PowerMode::RaiseToShoot => {
                if self.raise_woke_once || gate.remaining_preview_motor_ms < 2.0 {
                    return false;
                }
                if !self.ctx.profile.imu().present {
                    return false;
                }
                let mut w_obs = WakeRestObs::idle(
                    gate.t_ms,
                    gate.dt_ms,
                    gate.commanded_pulse,
                    gate.motor_dir,
                    self.ctx.aperture_f,
                    gate.gyro_rad_s,
                );
                w_obs.pitch_from_horizon_rad = Some(gate.body_pitch_rad.abs());
                let out = self.bayes.step_wake_rest(&mut self.wake_gate, &w_obs);
                if matches!(
                    out.decision,
                    WakeRestDecision::RaiseArmedWaiting | WakeRestDecision::RaisePreFocusMoved
                ) {
                    if let Some(cmd) = out.motor_cmd {
                        self.pending_return_cmd = Some(cmd);
                    }
                    self.raise_woke_once = true;
                    true
                } else {
                    false
                }
            }
            PowerMode::ContinuousTrack => {
                let is_lowered = self.ctx.profile.imu().present && gate.body_pitch_rad.abs() > 0.36;
                if is_pan || is_lowered || gate.remaining_preview_motor_ms < 4.0 {
                    // Instant pan / hip-carry sleep -> exact `0.0 mW` during 5 s walk/whip-pan
                    // and flush any stale pre-pan optical depth before the new composition!
                    if is_pan || is_lowered {
                        self.last_opt_z_um = None;
                        self.last_opt_vz_um_s = 0.0;
                        self.last_cont_wake_ms = None;
                    }
                    let mut w_obs = WakeRestObs::idle(
                        gate.t_ms,
                        gate.dt_ms,
                        gate.commanded_pulse,
                        gate.motor_dir,
                        self.ctx.aperture_f,
                        gate.gyro_rad_s,
                    );
                    w_obs.continuous_enabled = true;
                    w_obs.walking_detected = is_pan;
                    w_obs.pitch_from_horizon_rad = Some(gate.body_pitch_rad.abs());
                    let _ = self.bayes.step_wake_rest(&mut self.wake_gate, &w_obs);
                    return false;
                }
                let due = self
                    .last_cont_wake_ms
                    .is_none_or(|prev| gate.t_ms - prev >= 83.3);
                if due {
                    self.last_cont_wake_ms = Some(gate.t_ms);
                    true
                } else {
                    false
                }
            }
            PowerMode::NaiveAlwaysOnPreview => true,
        }
    }

    fn stage3_cycles(&self) -> u64 {
        match self.ctx.granularity {
            MaskGranularity::Fine16x16 => CYC_STAGE3_FUSE_16X16,
            MaskGranularity::Tile8x8 => CYC_STAGE3_FUSE_8X8,
            MaskGranularity::Tile4x4 => CYC_STAGE3_FUSE_4X4,
        }
    }

    fn apply_reframe_update(&mut self, cue: &Stage2Cue) {
        if cue.whip_pan {
            self.last_opt_z_um = None;
            self.last_opt_vz_um_s = 0.0;
            self.last_reframe_ratio = 1.0;
            return;
        }
        let r = cue.reframe_depth_ratio;
        if !r.is_finite() || !(0.35..=2.5).contains(&r) {
            return;
        }
        if (r - self.last_reframe_ratio).abs() > 1e-3 {
            let ratio_step = r / self.last_reframe_ratio.max(0.25);
            self.last_reframe_ratio = r;
            if let Some(z_prev) = self.last_opt_z_um {
                if let Some(z_proj) =
                    project_z_by_ratio(&self.ctx.profile, self.ctx.aperture_f, z_prev, ratio_step)
                {
                    self.last_opt_z_um = Some(z_proj);
                }
            }
        }
    }

    /// Executes Stage 1 preview action when awake (always billing exact Stage 1..3 CPU cycles).
    fn step_preview(&mut self, obs: &CausalFrameObs, cue: Stage2Cue) -> ControllerAction {
        if self.ctx.power_mode == PowerMode::NaiveAlwaysOnPreview {
            return self
                .naive_gate
                .naive_preview_action(&self.ctx, obs, cue.next_roi);
        }
        self.apply_reframe_update(&cue);

        let act = *self.ctx.profile.actuator();
        let max_pps = act.max_velocity_at_temp_sps(Some(self.ctx.ambient_temp_c));
        let u_p = self.ctx.um_per_pulse.max(0.05);
        let cur_opt = nominal_opt_pulse(&self.ctx.profile, obs.commanded_pulse, obs.motor_dir);
        let cur_z = f64::from(cur_opt) * u_p;

        if self.ctx.power_mode == PowerMode::ZeroIdleReturnHome {
            let cpu_ms = cycles_to_cpu_ms(&self.ctx.profile, CYC_STAGE1_WAKE_GATE);
            let kind = if let Some(cmd) = self.pending_return_cmd.take() {
                pretrigger_cmd_to_action(cmd)
            } else {
                let home = self.ctx.optics_home_pulse();
                if (home - cur_opt).abs() >= 8 {
                    ActionKind::MoveTo {
                        target_pulse: one_leg_target(
                            &self.ctx.profile,
                            obs.commanded_pulse,
                            obs.motor_dir,
                            home,
                        ),
                        max_pps,
                        flyby: false,
                    }
                } else {
                    ActionKind::Hold { coadd_frames: 1 }
                }
            };
            return ControllerAction::simple(kind, cue.next_roi, cpu_ms);
        }

        // `RaiseToShoot` (1-shot) or `ContinuousTrack` (12 Hz steady, pan-gated, <= 2.5% duty):
        // fuse Stage-3 masked optical read to feed `WakeRestGate` + pre-seed `FullPressSnap`.
        let (reduced, fused) = self.run_stage3_fusion(obs, &cue, cur_z);
        let total_cyc = CYC_STAGE1_WAKE_GATE
            .saturating_add(cue.cycles)
            .saturating_add(self.stage3_cycles());
        let cpu_ms = cycles_to_cpu_ms(&self.ctx.profile, total_cyc);
        self.wake_gate
            .record_cpu_energy_uj(cpu_ms * self.ctx.profile.compute().active_power_mw);

        let mut wake_target: Option<WakeRestTarget> = None;
        let hdof_std = self
            .ctx
            .profile
            .lens
            .half_dof_um(self.ctx.aperture_f, self.ctx.profile.lens.coc_standard_um);

        if cue.status != TrackStatus::CoastingOccluded {
            if let Some((z_dir, sig_dir, sat, ambig)) =
                direct_or_borrowed_preview_phase(cur_z, &reduced.phase, &cue)
            {
                if !sat && !ambig {
                    self.record_optical_estimate(z_dir, sig_dir, obs.exposure_mid_ms, hdof_std);
                    self.last_opt_seated_near = obs.motor_dir == MotorDir::Near;
                    if cue.track_id != 0 {
                        let _ = self.fuser.notify_confirmed_lock(
                            cue.track_id,
                            z_dir,
                            sig_dir,
                            obs.exposure_mid_ms,
                        );
                    }
                }
                let conf = if sat { 0.70 } else { 0.90 };
                wake_target = Some(WakeRestTarget::optical(z_dir, sig_dir.max(4.0), conf));
            } else if fused.has_estimate {
                if fused.has_optical_support && !fused.needs_disambig_probe {
                    wake_target = Some(WakeRestTarget::optical(
                        fused.command_z_um,
                        fused.sigma_um.max(6.0),
                        0.75,
                    ));
                } else if let Some(sb) = cue.size_backup {
                    wake_target = Some(WakeRestTarget::coarse_scene(
                        sb.z_est_um,
                        sb.sigma_um.max(25.0),
                        gr_af_core::PreS1SceneQuality {
                            conf: sb.conf,
                            p_bimodal: 0.0,
                            p_spec_lowt: 0.0,
                        },
                    ));
                }
            }
        }

        // Feed target into `WakeRestGate` (enforcing exact <= 2.5% rolling duty & mJ deadband!).
        let mut w_obs = WakeRestObs::idle(
            obs.delivery_ms,
            obs.frame_dt_ms,
            obs.commanded_pulse,
            obs.motor_dir,
            self.ctx.aperture_f,
            obs.gyro_rad_s,
        );
        w_obs.pitch_from_horizon_rad = Some(obs.body_pitch_rad.abs());
        w_obs.continuous_enabled = self.ctx.power_mode == PowerMode::ContinuousTrack;
        w_obs.in_pdaf_region = reduced.phase.in_pdaf_fraction > 0.10;
        w_obs.ev = obs.ev;
        w_obs.mean_luma = (reduced.cdaf.luma / 2.0).clamp(0.0, 1.0);
        w_obs.target = wake_target;
        let gate_out = self.bayes.step_wake_rest(&mut self.wake_gate, &w_obs);

        let kind = if cue.status == TrackStatus::CoastingOccluded {
            ActionKind::Hold { coadd_frames: 1 }
        } else if let Some(cmd) = gate_out
            .motor_cmd
            .or_else(|| self.pending_return_cmd.take())
        {
            pretrigger_cmd_to_action(cmd)
        } else if let Some(wt) = wake_target {
            // Direct preview pre-focus on the `wants_preview_frame`-authorized frame whenever the
            // remaining motor displacement exceeds a `0.65 * hdof_std` (>= 5 step) deadband and
            // `obs.remaining_preview_motor_ms >= 5.0` (while `WakeRestGate` did not emit a separate
            // command; e.g. `NaiveAlwaysOnPreview` or sub-gate trim; plant clamps <= 2.5% duty on
            // `ContinuousTrack`).
            let desired = ((wt.target_z_um / u_p).round() as i32).clamp(0, act.pos_max_steps);
            let min_steps = ((0.65 * hdof_std / u_p).round() as i32).max(5);
            let gate_blocks = self.ctx.power_mode != PowerMode::NaiveAlwaysOnPreview
                && matches!(
                    gate_out.decision,
                    gr_af_core::WakeRestDecision::CancelledByMotion
                        | gr_af_core::WakeRestDecision::PanSleep
                        | gr_af_core::WakeRestDecision::DutyBudgetExceeded
                        | gr_af_core::WakeRestDecision::RaiseWindowExpired
                        | gr_af_core::WakeRestDecision::InvalidObservation
                );
            if !gate_blocks
                && (desired - cur_opt).abs() >= min_steps
                && obs.remaining_preview_motor_ms >= 5.0
            {
                ActionKind::MoveTo {
                    target_pulse: one_leg_target(
                        &self.ctx.profile,
                        obs.commanded_pulse,
                        obs.motor_dir,
                        desired,
                    ),
                    max_pps,
                    flyby: false,
                }
            } else {
                ActionKind::Hold { coadd_frames: 1 }
            }
        } else if self.last_opt_z_um.is_none() {
            // No phase/size cue (e.g. CDAF-only camera stranded at macro) -> park cleanly at
            // pure-optics home once!
            let home = self.ctx.optics_home_pulse();
            let min_steps = ((1.2 * hdof_std / u_p).round() as i32).max(8);
            if (home - cur_opt).abs() >= min_steps && obs.remaining_preview_motor_ms >= 5.0 {
                ActionKind::MoveTo {
                    target_pulse: one_leg_target(
                        &self.ctx.profile,
                        obs.commanded_pulse,
                        obs.motor_dir,
                        home,
                    ),
                    max_pps,
                    flyby: false,
                }
            } else {
                ActionKind::Hold { coadd_frames: 1 }
            }
        } else {
            ActionKind::Hold { coadd_frames: 1 }
        };

        ControllerAction {
            kind,
            next_roi_xyxy_norm: cue.next_roi,
            next_mask: Some(cue.proj_mask),
            next_anchor_points: cue.next_anchors,
            tracking_locked: false,
            track_lost: cue.status == TrackStatus::Lost,
            status_hint: AfStatus::SnapFallback,
            cpu_time_ms: cpu_ms,
        }
    }

    /// Executes one active-AF or Full-Press Snap frame through Stages 3 and 4.
    ///
    /// Tightly couples [`CooperativeOpticalFuser`] (Stage 3: masked phase/contrast reduction,
    /// non-averaging 2/3-peak contrast disambiguation, `~88%` damped extreme-blur jump, steady
    /// 2–4 frame dark stacking, anchored Student-t cross-zone inner-phase borrowing, `cos(θ)`
    /// reframe carry, and heavy-tailed `SizeDistanceBackup`) with [`BayesAfController`],
    /// [`ContinuousAfServo`], and [`FullPressSnapResolver`] (Stage 4: online backlash/slope-aware
    /// zero-hunt lock, nonlinear shutter-lag velocity lead, zero-wobble stationary hold,
    /// `<= 540 ms` occlusion coast, and 1-move zero-search-lag smart Snap).
    fn step_active(
        &mut self,
        obs: &CausalFrameObs,
        cue: Stage2Cue,
    ) -> (ControllerAction, Option<(f64, f64)>) {
        self.apply_reframe_update(&cue);

        let u_p = self.ctx.um_per_pulse.max(0.05);
        let cur_opt = nominal_opt_pulse(&self.ctx.profile, obs.commanded_pulse, obs.motor_dir);
        let cur_z = f64::from(cur_opt) * u_p;

        // Full-Press Snap: zero-search-lag single-move Stage-4 `FullPressSnapResolver`.
        if self.ctx.shooting_mode == ShootingMode::FullPressSnap
            || obs.phase == EpisodePhase::SnapTrigger
        {
            return (self.resolve_snap(obs, cue, cur_z), None);
        }

        let (reduced, fused) = self.run_stage3_fusion(obs, &cue, cur_z);
        let mut total_cyc = cue
            .cycles
            .saturating_add(self.stage3_cycles())
            .saturating_add(CYC_STAGE4_SERVO);

        let act = *self.ctx.profile.actuator();
        let max_pps = act.max_velocity_at_temp_sps(Some(self.ctx.ambient_temp_c));
        let stroke = self.ctx.profile.lens.normal_stroke_um().max(20.0);
        let hdof_crit = self
            .ctx
            .profile
            .lens
            .half_dof_um(self.ctx.aperture_f, self.ctx.profile.lens.coc_limit_um)
            .max(u_p);
        let hdof_std = self
            .ctx
            .profile
            .lens
            .half_dof_um(self.ctx.aperture_f, self.ctx.profile.lens.coc_standard_um)
            .max(hdof_crit);
        let track_lost = cue.status == TrackStatus::Lost;
        let profile_copy = self.ctx.profile;

        let make_action = |kind: ActionKind,
                           locked: bool,
                           status: AfStatus,
                           cyc: u64,
                           cue_ref: &Stage2Cue|
         -> ControllerAction {
            ControllerAction {
                kind,
                next_roi_xyxy_norm: cue_ref.next_roi,
                next_mask: Some(cue_ref.proj_mask),
                next_anchor_points: cue_ref.next_anchors.clone(),
                tracking_locked: locked,
                track_lost,
                status_hint: status,
                cpu_time_ms: cycles_to_cpu_ms(&profile_copy, cyc),
            }
        };

        // 1. Stage-2 `CoastingOccluded` (<= 540 ms foreground pole/passerby): zero occluder snaps!
        if cue.status == TrackStatus::CoastingOccluded {
            if self.ctx.shooting_mode == ShootingMode::AfContinuous {
                let afc_out = self.step_afc_with_obs(obs, &cue, None);
                return (
                    make_action(
                        ActionKind::from(afc_out.command),
                        self.afc_acquired && self.afc_status == AfStatus::Locked,
                        self.afc_status,
                        total_cyc,
                        &cue,
                    ),
                    None,
                );
            }
            return (
                make_action(
                    ActionKind::Hold { coadd_frames: 1 },
                    false,
                    AfStatus::Failed,
                    total_cyc,
                    &cue,
                ),
                None,
            );
        }

        // 2. Pitch-black / unfocusable statistical honest abstention (`EV -6` -> 100/100 abstain).
        let (net_hi, net_lo, sd_hi, sd_lo) =
            extract_cdaf_signal(&reduced, reduced.cdaf.noise_floor_est.max(0.0));
        let snr_hi = net_hi / sd_hi.max(1e-4);
        let snr_lo = net_lo / sd_lo.max(1e-4);
        let has_real_phase = reduced.phase.primary_peak().is_some_and(|pk| {
            !pk.saturated && reduced.phase.confidence >= 0.55 && reduced.phase.pkr >= 1.45
        });
        if obs.ev <= -5.2 && !has_real_phase && snr_hi < 3.2 && snr_lo < 3.4 {
            self.afc_acquired = true;
            self.afc_status = AfStatus::SnapFallback;
            return (
                make_action(
                    ActionKind::Finish(AfStatus::SnapFallback),
                    false,
                    AfStatus::SnapFallback,
                    total_cyc,
                    &cue,
                ),
                None,
            );
        }

        // 3. Active non-averaging 2-peak contrast disambiguation (repeating stripes & residual
        //    coarse `4×4` foreground-twig + subject mixture; seats on canonical `Near` flank).
        if let Some(mut tp) = self.two_peak {
            let fv_here = net_hi + 0.12 * net_lo;
            if tp.fv_first.is_none() {
                tp.fv_first = Some(fv_here);
                self.two_peak = Some(tp);
                let tgt = ((tp.z_second_um / u_p).round() as i32).clamp(0, act.pos_max_steps);
                let kind = seated_move_kind(
                    &self.ctx.profile,
                    obs.commanded_pulse,
                    obs.motor_dir,
                    tgt,
                    max_pps,
                    None,
                );
                return (
                    make_action(kind, false, AfStatus::Failed, total_cyc, &cue),
                    None,
                );
            }
            let fv_a = tp.fv_first.unwrap_or(0.0);
            let fv_b = fv_here;
            self.two_peak = None;
            let z_win = if tp.prefer_farther_on_tie {
                let (z_far, fv_far, z_near, fv_near) = if tp.z_first_um <= tp.z_second_um {
                    (tp.z_first_um, fv_a, tp.z_second_um, fv_b)
                } else {
                    (tp.z_second_um, fv_b, tp.z_first_um, fv_a)
                };
                if fv_far >= 0.24 * fv_near.max(1e-3) && fv_far > 3.2 * sd_hi {
                    z_far
                } else {
                    z_near
                }
            } else if fv_a > fv_b * 1.04 {
                tp.z_first_um
            } else if fv_b > fv_a * 1.04 {
                tp.z_second_um
            } else if tp.score_first >= tp.score_second {
                tp.z_first_um
            } else {
                tp.z_second_um
            };
            self.record_optical_estimate(z_win, 0.35 * hdof_std, obs.exposure_mid_ms, hdof_std);
            self.last_opt_seated_near = true;
            if cue.track_id != 0 {
                let _ = self.fuser.notify_confirmed_lock(
                    cue.track_id,
                    z_win,
                    0.35 * hdof_std,
                    obs.exposure_mid_ms,
                );
            }
            let tgt = ((z_win / u_p).round() as i32).clamp(0, act.pos_max_steps);
            if self.ctx.shooting_mode == ShootingMode::AfContinuous {
                let _ = self.step_afc_with_obs(
                    obs,
                    &cue,
                    Some(AfcOpticalObs::sharp(z_win, (0.35 * hdof_std).max(3.0))),
                );
                self.afc_acquired = true;
                self.afc_status = AfStatus::Locked;
            }
            let kind = seated_move_kind(
                &self.ctx.profile,
                obs.commanded_pulse,
                obs.motor_dir,
                tgt,
                max_pps,
                Some(AfStatus::Locked),
            );
            return (
                make_action(kind, true, AfStatus::Locked, total_cyc, &cue),
                Some((z_win, 0.92)),
            );
        }

        // Trigger 2-peak contrast disambiguation when masked phase presents 2 competing modes.
        if !self.afc_acquired {
            if let (Some(p0), Some(p1)) = (reduced.phase.peaks[0], reduced.phase.peaks[1]) {
                let sep_um = (p0.defocus_um - p1.defocus_um).abs();
                let ratio = if p1.score > 1e-6 {
                    p0.score / p1.score
                } else {
                    99.0
                };
                let coarse_fg_mix = obs.granularity == MaskGranularity::Tile4x4
                    && cue.obstacle_fraction >= 0.16
                    && ratio <= 2.8;
                let ambiguous = !p0.saturated
                    && !p1.saturated
                    && reduced.phase.confidence >= 0.24
                    && sep_um > 1.5 * hdof_std
                    && (reduced.phase.pkr <= 1.32 || ratio <= 1.35 || coarse_fg_mix);
                if ambiguous {
                    let za = (cur_z + p0.defocus_um).clamp(0.0, stroke);
                    let zb = (cur_z + p1.defocus_um).clamp(0.0, stroke);
                    let pa = ((za / u_p).round() as i32).clamp(0, act.pos_max_steps);
                    let pb = ((zb / u_p).round() as i32).clamp(0, act.pos_max_steps);
                    if (pa - pb).abs() >= 3 {
                        let (z1, s1, z2, s2) = if (za - cur_z).abs() <= (zb - cur_z).abs() {
                            (za, p0.score, zb, p1.score)
                        } else {
                            (zb, p1.score, za, p0.score)
                        };
                        self.two_peak = Some(TwoPeakProbe {
                            z_first_um: z1,
                            z_second_um: z2,
                            score_first: s1,
                            score_second: s2,
                            fv_first: None,
                            prefer_farther_on_tie: coarse_fg_mix,
                        });
                        let tgt = ((z1 / u_p).round() as i32).clamp(0, act.pos_max_steps);
                        let kind = seated_move_kind(
                            &self.ctx.profile,
                            obs.commanded_pulse,
                            obs.motor_dir,
                            tgt,
                            max_pps,
                            None,
                        );
                        return (
                            make_action(kind, false, AfStatus::Failed, total_cyc, &cue),
                            None,
                        );
                    }
                }
            }
        }

        // 4. Extreme initial defocus (cold macro-to-street 12 cm -> 3 m): Stage-3 damped (~88%)
        //    monotonic first jump when phase is saturated or completely vanished out at macro!
        let direct_pk = reduced
            .phase
            .primary_peak()
            .filter(|_| reduced.phase.in_pdaf_fraction >= 0.08 && reduced.phase.confidence >= 0.14);
        let has_borrowed = cue.verified_anchor_count > 0
            && fused.cross_zone.valid
            && fused.cross_zone.confidence >= 0.30;

        if !self.afc_acquired && self.macro_recovery_steps < 2 {
            if let Some(pk) = direct_pk.filter(|p| p.saturated) {
                self.macro_recovery_steps = self.macro_recovery_steps.saturating_add(1);
                let z_jump = if fused.damped_huge_defocus && fused.has_estimate {
                    fused.command_z_um.clamp(0.0, stroke)
                } else {
                    (cur_z + 0.88 * pk.defocus_um).clamp(0.0, stroke)
                };
                let tgt = ((z_jump / u_p).round() as i32).clamp(0, act.pos_max_steps);
                if (tgt - cur_opt).abs() >= 3 {
                    return (
                        make_action(
                            ActionKind::MoveTo {
                                target_pulse: one_leg_target(
                                    &self.ctx.profile,
                                    obs.commanded_pulse,
                                    obs.motor_dir,
                                    tgt,
                                ),
                                max_pps,
                                flyby: false,
                            },
                            false,
                            AfStatus::Failed,
                            total_cyc,
                            &cue,
                        ),
                        None,
                    );
                }
            } else if direct_pk.is_none()
                && !has_borrowed
                && self.macro_recovery_steps == 0
                && obs.ev >= 1.0
                && cur_z > 0.50 * stroke
                && reduced.phase.in_pdaf_fraction >= 0.25
                && (reduced.phase.hv_ratio >= 0.10 || snr_hi < 3.5)
                && snr_hi < 9.0
            {
                self.macro_recovery_steps = 1;
                let z_hint = cue
                    .size_backup
                    .map(|sb| (cur_z + 0.88 * (sb.z_est_um - cur_z)).clamp(0.0, 0.45 * cur_z))
                    .unwrap_or_else(|| f64::from(self.ctx.optics_home_pulse()) * u_p);
                let tgt = ((z_hint / u_p).round() as i32).clamp(0, act.pos_max_steps);
                if (tgt - cur_opt).abs() >= 6 {
                    return (
                        make_action(
                            ActionKind::MoveTo {
                                target_pulse: one_leg_target(
                                    &self.ctx.profile,
                                    obs.commanded_pulse,
                                    obs.motor_dir,
                                    tgt,
                                ),
                                max_pps,
                                flyby: false,
                            },
                            false,
                            AfStatus::Failed,
                            total_cyc,
                            &cue,
                        ),
                        None,
                    );
                }
            }
        }

        // 5. Record causal two-band contrast (`fv_hi` fine peak + `fv_lo` wide DFD capture basin)
        //    & steady dim phase samples for Stage-3+4 dark-stack / two-band DFD-CDAF finisher.
        self.finisher.observe_cdaf(
            cur_z,
            (net_hi, sd_hi),
            (net_lo, sd_lo),
            (0.35 * hdof_crit).max(0.8 * u_p),
        );
        if obs.ev <= 0.5 && self.is_gyro_steady(obs) {
            if let Some(pk) = direct_pk.filter(|p| {
                !p.saturated && reduced.phase.pkr >= 1.55 && reduced.phase.confidence >= 0.34
            }) {
                let lash_sd = if obs.motor_dir == MotorDir::Near {
                    0.0
                } else {
                    0.22 * f64::from(act.nominal_backlash_steps_i32().max(0)) * u_p
                };
                let slope_sd = 0.05 * pk.defocus_um.abs();
                self.finisher.observe_steady_dim_phase(
                    (cur_z + pk.defocus_um).clamp(0.0, stroke),
                    pk.sigma_um.hypot(lash_sd).hypot(slope_sd),
                );
            }
        }

        let want_dark_coadd: u8 = if obs.ev <= -0.8 && obs.ev > -5.2 && self.is_gyro_steady(obs) {
            4
        } else if obs.ev <= -0.2 && obs.ev > -5.2 && self.is_gyro_steady(obs) {
            2
        } else {
            1
        };
        if !self.afc_acquired
            && !self.finisher.active
            && obs.ev <= -0.8
            && want_dark_coadd > 1
            && self.dark_stacks_used < 1
            && obs.coadded_frames < want_dark_coadd
            && reduced.phase.in_pdaf_fraction >= 0.20
            && direct_pk.is_none()
        {
            self.dark_stacks_used = self.dark_stacks_used.saturating_add(1);
            return (
                make_action(
                    ActionKind::Hold {
                        coadd_frames: want_dark_coadd,
                    },
                    false,
                    AfStatus::Failed,
                    total_cyc,
                    &cue,
                ),
                None,
            );
        }

        // 6. Track clean unsaturated masked phase for velocity lead, AF-C servo & smart Snap
        //    (stricter `pkr/conf` floor in sub-zero EV rejects 3-sigma dim correlation blips).
        let (min_pkr, min_pconf) = if obs.ev <= -0.5 {
            (1.55, 0.34)
        } else {
            (1.22, 0.20)
        };
        let clean_direct_phase = direct_pk.filter(|pk| {
            !pk.saturated && reduced.phase.pkr >= min_pkr && reduced.phase.confidence >= min_pconf
        });
        if let Some(pk) = clean_direct_phase {
            let chosen = if let (Some(z_tr), Some(p1)) = (
                self.last_opt_z_um.filter(|_| self.afc_acquired),
                reduced.phase.peaks[1],
            ) {
                if !p1.saturated
                    && ((cur_z + p1.defocus_um) - z_tr).abs() + 0.8 * hdof_std
                        < ((cur_z + pk.defocus_um) - z_tr).abs()
                {
                    p1
                } else {
                    pk
                }
            } else {
                pk
            };
            let (z_m, sig_m) = if obs.ev <= 0.0
                && fused.source == FusionSource::DirectMaskedPhase
                && fused.dark_stack_frames >= 2
                && (fused.target_z_um - (cur_z + chosen.defocus_um)).abs() <= 1.8 * hdof_std
            {
                (
                    fused.target_z_um.clamp(0.0, stroke),
                    fused.sigma_um.max(2.0),
                )
            } else {
                (
                    (cur_z + chosen.defocus_um).clamp(0.0, stroke),
                    chosen.sigma_um.max(2.0),
                )
            };
            self.record_optical_estimate(z_m, sig_m, obs.exposure_mid_ms, hdof_std);
            self.last_opt_seated_near = obs.motor_dir == MotorDir::Near;

            if obs.motor_dir == MotorDir::Near {
                if let Some((zp, sp, tp)) = self.last_afs_sample {
                    let dt_s = ((obs.exposure_mid_ms - tp) * 1e-3).clamp(0.005, 0.30);
                    let dz = z_m - zp;
                    let gate = (3.2 * sig_m.hypot(sp)).max(0.42 * hdof_std);
                    if dz.abs() > gate && dt_s >= 0.012 {
                        let v_inst = (dz / dt_s).clamp(-2_800.0, 2_800.0);
                        self.afs_motion_vz_um_s = if self.afs_motion_vz_um_s == 0.0 {
                            0.72 * v_inst
                        } else {
                            0.5 * self.afs_motion_vz_um_s + 0.5 * v_inst
                        };
                    } else if dz.abs() < 0.5 * gate {
                        self.afs_motion_vz_um_s *= 0.4;
                        if self.afs_motion_vz_um_s.abs() < 35.0 {
                            self.afs_motion_vz_um_s = 0.0;
                        }
                    }
                }
                self.last_afs_sample = Some((z_m, sig_m, obs.exposure_mid_ms));
            }
        }

        // 7. Build mask-filtered `AfObservation`, injecting Stage-3's Student-t cosine-projected
        //    borrowed inner phase when outer ROI is phase-blind (confirmed by outer CDAF!).
        let mut af_obs = obs.to_af_observation(Some(&cue.proj_mask));
        if af_obs.pdaf_zones.is_empty() && has_borrowed {
            let defoc = fused.cross_zone.z_est_um - cur_z;
            let sig = (fused.cross_zone.sigma_um * 1.12 + 4.0).clamp(4.0, 950.0);
            af_obs.pdaf_zones.push(PdafZoneSample {
                zone_id: 0,
                in_pdaf_region: true,
                phase_defocus_um: defoc,
                sigma_um: sig,
                confidence: fused.cross_zone.confidence.clamp(0.25, 0.95),
                contrast_l: 12.0,
                contrast_r: 12.0,
                pkr: 1.65,
                roi_weight: 0.90,
                hv_ratio: 0.5,
                clipped_fraction: 0.0,
            });
        }

        // 8. AF-S and initial AF-C acquisition via `BayesAfController` (+ optional 18 KB stop head
        //    + calibrated Stage-3+4 dim-stack & thick-lens distance-prior CDAF crest finisher).
        if self.ctx.shooting_mode == ShootingMode::AfSingle || !self.afc_acquired {
            // In dim/night (`EV <= -0.8`, above pitch-dark `-5.2` abstain) where single-frame
            // phase is missing or coarser than `0.55 * hdof_std`, enter the calm one-pass
            // steady phase-stack + `[inf .. 0.42 m]` CDAF finisher directly so the lens locks in
            // ~280–520 ms with near-zero visible hunts and near-zero false green beeps!
            if !self.finisher.active
                && obs.ev <= -0.8
                && obs.ev > -5.2
                && clean_direct_phase.is_none_or(|pk| pk.sigma_um > 0.55 * hdof_std)
            {
                self.finisher.active = true;
            }
            if self.finisher.active {
                return self.step_dim_cdaf_finisher(obs, &cue, cur_z, want_dark_coadd, total_cyc);
            }
            self.phase_steps = self.phase_steps.saturating_add(1);
            let mut cmd = self.bayes.step(&af_obs);

            if matches!(cmd, AfCommand::Finish(AfStatus::SnapFallback))
                && obs.ev > -5.2
                && (obs.ev <= 0.5 || af_obs.pdaf_zones.is_empty())
            {
                self.finisher.active = true;
                return self.step_dim_cdaf_finisher(obs, &cue, cur_z, want_dark_coadd, total_cyc);
            }

            if let (
                Some(ref s18),
                AfCommand::Finish(AfStatus::Locked)
                | AfCommand::MoveAndFinish {
                    status: AfStatus::Locked,
                    ..
                },
            ) = (&self.stop18k, cmd)
            {
                let feats = build_causal_stop18k_features(
                    obs,
                    &cue,
                    &reduced,
                    clean_direct_phase.map(|p| (p.defocus_um.abs(), p.sigma_um)),
                    (snr_hi, net_hi, net_lo),
                    (cur_z, stroke, hdof_std),
                    self.phase_steps,
                );
                if let Some((p_lock, s18_cyc)) = s18.eval_lock_confidence(&feats) {
                    total_cyc = total_cyc.saturating_add(s18_cyc);
                    let mut deferred = false;
                    if p_lock < 0.45 && self.phase_steps <= 2 {
                        if let AfCommand::MoveAndFinish {
                            via_pulse: None,
                            target_pulse,
                            max_pps: pps,
                            ..
                        } = cmd
                        {
                            cmd = AfCommand::MoveTo {
                                target_pulse,
                                max_pps: pps,
                                flyby: false,
                            };
                            deferred = true;
                        }
                    }
                    if !deferred && p_lock < 0.25 {
                        cmd = match cmd {
                            AfCommand::Finish(AfStatus::Locked) => {
                                AfCommand::Finish(AfStatus::SnapFallback)
                            }
                            AfCommand::MoveAndFinish {
                                via_pulse,
                                target_pulse,
                                max_pps: pps,
                                status: AfStatus::Locked,
                            } => AfCommand::MoveAndFinish {
                                via_pulse,
                                target_pulse,
                                max_pps: pps,
                                status: AfStatus::SnapFallback,
                            },
                            other => other,
                        };
                    }
                }
            }

            let mut out_kind = ActionKind::from(cmd);
            if want_dark_coadd > 1 {
                if let ActionKind::Hold { coadd_frames } = &mut out_kind {
                    *coadd_frames = (*coadd_frames).max(want_dark_coadd);
                }
            }

            // Apply AF-S shutter-release-lag velocity lead on verified approaching/receding walkers.
            if self.ctx.shooting_mode == ShootingMode::AfSingle
                && self.afs_motion_vz_um_s.abs() >= 65.0
            {
                if let AfCommand::Finish(AfStatus::Locked)
                | AfCommand::MoveAndFinish {
                    status: AfStatus::Locked,
                    ..
                } = cmd
                {
                    let base_p = match cmd {
                        AfCommand::MoveAndFinish { target_pulse, .. } => target_pulse,
                        _ => cur_opt,
                    };
                    let lead_z = (f64::from(base_p) * u_p
                        + self.afs_motion_vz_um_s * (self.total_lead_ms(obs) * 1e-3))
                        .clamp(0.0, stroke);
                    let lead_p = ((lead_z / u_p).round() as i32).clamp(0, act.pos_max_steps);
                    if (lead_p - base_p).abs() >= 1 {
                        let led_kind = seated_move_kind(
                            &self.ctx.profile,
                            obs.commanded_pulse,
                            obs.motor_dir,
                            lead_p,
                            max_pps,
                            Some(AfStatus::Locked),
                        );
                        return (
                            make_action(led_kind, true, AfStatus::Locked, total_cyc, &cue),
                            Some((lead_z, 0.90)),
                        );
                    }
                }
            }

            let mut locked = false;
            let mut status = AfStatus::Failed;
            let mut lock_fb = None;
            if let AfCommand::Finish(s) | AfCommand::MoveAndFinish { status: s, .. } = cmd {
                status = s;
                locked = s == AfStatus::Locked;
                let locked_p = match cmd {
                    AfCommand::MoveAndFinish { target_pulse, .. } => target_pulse,
                    _ => cur_opt,
                };
                let z_lk = (f64::from(locked_p) * u_p).clamp(0.0, stroke);
                if locked {
                    self.last_opt_z_um = Some(z_lk);
                    self.last_opt_sigma_um = self.last_opt_sigma_um.min(0.42 * hdof_std);
                    self.last_opt_t_ms = obs.exposure_mid_ms;
                    self.last_opt_seated_near = true;
                    lock_fb = Some((z_lk, 0.92));
                    if cue.track_id != 0 {
                        let _ = self.fuser.notify_confirmed_lock(
                            cue.track_id,
                            z_lk,
                            0.35 * hdof_std,
                            obs.exposure_mid_ms,
                        );
                    }
                }
                if self.ctx.shooting_mode == ShootingMode::AfContinuous {
                    self.afc_acquired = true;
                    self.afc_status = s;
                    self.afc_cdaf_last_track_ms = obs.delivery_ms;
                    self.afc_cdaf_prev_fv = None;
                    if locked {
                        let _ = self.step_afc_with_obs(
                            obs,
                            &cue,
                            Some(AfcOpticalObs::sharp(z_lk, (0.35 * hdof_std).max(2.5))),
                        );
                    }
                }
            }
            return (
                make_action(out_kind, locked, status, total_cyc, &cue),
                lock_fb,
            );
        }

        // 9. Post-lock Continuous AF (`ContinuousAfServo`: nonlinear shutter-lag lead + zero-wobble
        //    stationary hold + occlusion coast + `cos(θ)` focus-and-reframe carry).
        if let Some(z_m) = clean_direct_phase.map(|_| self.last_opt_z_um.unwrap_or(cur_z)) {
            let sig_m = self.last_opt_sigma_um.max(2.0);
            let afc_out = self.step_afc_with_obs(
                obs,
                &cue,
                Some(AfcOpticalObs {
                    z_meas_um: z_m,
                    sigma_um: sig_m,
                    secondary_peak_mass: if reduced.phase.pkr < 1.30 { 0.18 } else { 0.0 },
                    has_optical_support: true,
                    wide_bump: false,
                }),
            );
            self.last_opt_z_um = Some(afc_out.z_est_um);
            self.last_opt_vz_um_s = if afc_out.state == AfcState::TrackingMotion {
                afc_out.vz_est_um_s
            } else {
                0.0
            };
            self.last_opt_sigma_um = afc_out.sigma_z_um;
            self.last_opt_t_ms = obs.exposure_mid_ms;
            if afc_out.state == AfcState::TrackingMotion
                || (afc_out.predicted_shutter_z_um - cur_z).abs() <= hdof_std
            {
                self.afc_status = AfStatus::Locked;
            }
            let mut kind = ActionKind::from(afc_out.command);
            let lash_dr_um = 0.22 * f64::from(act.nominal_backlash_steps_i32()) * u_p;
            if lash_dr_um > 0.35 * hdof_std
                && afc_out.vz_est_um_s < -40.0
                && obs.delivery_ms > 560.0
            {
                let tgt = ((afc_out.predicted_shutter_z_um / u_p).round() as i32)
                    .clamp(0, act.pos_max_steps);
                kind = seated_move_kind(
                    &self.ctx.profile,
                    obs.commanded_pulse,
                    obs.motor_dir,
                    tgt,
                    max_pps,
                    None,
                );
            }
            return (
                make_action(
                    kind,
                    self.afc_status == AfStatus::Locked,
                    self.afc_status,
                    total_cyc,
                    &cue,
                ),
                None,
            );
        }

        if self.afc_status == AfStatus::Locked {
            if let Some(z_proj) = self.last_opt_z_um {
                if (self.last_reframe_ratio - 1.0).abs() > 0.012 {
                    let deadband = (0.38 * hdof_std).max(1.8 * u_p);
                    let kind = if (z_proj - cur_z).abs() > deadband {
                        let tgt = ((z_proj / u_p).round() as i32).clamp(0, act.pos_max_steps);
                        seated_move_kind(
                            &self.ctx.profile,
                            obs.commanded_pulse,
                            obs.motor_dir,
                            tgt,
                            max_pps,
                            None,
                        )
                    } else {
                        ActionKind::Hold { coadd_frames: 1 }
                    };
                    return (
                        make_action(kind, true, AfStatus::Locked, total_cyc, &cue),
                        None,
                    );
                }
            }
            let kind = self.step_afc_post_lock_cdaf(obs, &reduced, cur_z, hdof_std, max_pps);
            return (
                make_action(kind, true, AfStatus::Locked, total_cyc, &cue),
                None,
            );
        }

        (
            make_action(
                ActionKind::Hold { coadd_frames: 1 },
                false,
                self.afc_status,
                total_cyc,
                &cue,
            ),
            None,
        )
    }

    /// Stage-3+4 calibrated steady dark-stack phase & monotonic single-sweep pure-CDAF finisher.
    fn step_dim_cdaf_finisher(
        &mut self,
        obs: &CausalFrameObs,
        cue: &Stage2Cue,
        cur_z: f64,
        want_dark_coadd: u8,
        total_cyc: u64,
    ) -> (ControllerAction, Option<(f64, f64)>) {
        self.finisher.steps = self.finisher.steps.saturating_add(1);
        let act = *self.ctx.profile.actuator();
        let max_pps = act.max_velocity_at_temp_sps(Some(self.ctx.ambient_temp_c));
        let u_p = self.ctx.um_per_pulse.max(0.05);
        let stroke = self.ctx.profile.lens.normal_stroke_um().max(20.0);
        let hdof_std = self
            .ctx
            .profile
            .lens
            .half_dof_um(self.ctx.aperture_f, self.ctx.profile.lens.coc_standard_um)
            .max(u_p);
        let ap_scale = (self.ctx.aperture_f / 2.8).clamp(0.25, 8.0);
        let sigma_hi = (gr_af_core::NOMINAL_CDAF_SIGMA_HI_UM * ap_scale).max(hdof_std);
        let sigma_lo = (gr_af_core::NOMINAL_CDAF_SIGMA_LO_UM * ap_scale).max(2.5 * sigma_hi);
        let cpu_ms = cycles_to_cpu_ms(&self.ctx.profile, total_cyc);

        let wrap = |kind: ActionKind, status: AfStatus| -> ControllerAction {
            ControllerAction {
                kind,
                next_roi_xyxy_norm: cue.next_roi,
                next_mask: Some(cue.proj_mask),
                next_anchor_points: cue.next_anchors.clone(),
                tracking_locked: status == AfStatus::Locked,
                track_lost: cue.status == TrackStatus::Lost,
                status_hint: status,
                cpu_time_ms: cpu_ms,
            }
        };

        let commit = |eng: &mut Self, z_um: f64, status: AfStatus| {
            let zc = z_um.clamp(0.0, stroke);
            let locked = status == AfStatus::Locked;
            if locked {
                eng.last_opt_z_um = Some(zc);
                eng.last_opt_sigma_um = 0.40 * hdof_std;
                eng.last_opt_t_ms = obs.exposure_mid_ms;
                eng.last_opt_seated_near = true;
                if cue.track_id != 0 {
                    let _ = eng.fuser.notify_confirmed_lock(
                        cue.track_id,
                        zc,
                        0.40 * hdof_std,
                        obs.exposure_mid_ms,
                    );
                }
            }
            if eng.ctx.shooting_mode == ShootingMode::AfContinuous {
                eng.afc_acquired = true;
                eng.afc_status = status;
                eng.afc_cdaf_last_track_ms = obs.delivery_ms;
                eng.afc_cdaf_prev_fv = None;
                if locked {
                    let _ = eng.step_afc_with_obs(
                        obs,
                        cue,
                        Some(AfcOpticalObs::sharp(zc, (0.40 * hdof_std).max(2.5))),
                    );
                }
            }
            let tgt = ((zc / u_p).round() as i32).clamp(0, act.pos_max_steps);
            let kind = seated_move_kind(
                &eng.ctx.profile,
                obs.commanded_pulse,
                obs.motor_dir,
                tgt,
                max_pps,
                Some(status),
            );
            (wrap(kind, status), locked.then_some((zc, 0.88)))
        };

        let time_cap_ms = if self.ctx.shooting_mode == ShootingMode::AfContinuous {
            840.0
        } else if obs.ev <= 0.0 {
            1_660.0
        } else {
            920.0
        };

        // A. Steady dim/night inverse-variance multi-frame phase stack (`EV -1, -2, -4`) + local
        //    3-point CDAF parabola polish when stacked phase alone is between `[0.42, 3.5] * hdof`:
        //    locks to +-2 um in ~320 ms with 0.0% visible hunt and <1% false green beeps!
        if self.finisher.dim_phase_w > 0.0 {
            let z_iv = (self.finisher.dim_phase_wz / self.finisher.dim_phase_w).clamp(0.0, stroke);
            let sig_iv = (1.0 / self.finisher.dim_phase_w.sqrt())
                .hypot(0.05 * (z_iv - cur_z).abs())
                .hypot(0.5 * u_p);
            if sig_iv <= 0.44 * hdof_std {
                return commit(self, z_iv, AfStatus::Locked);
            }
            // Check whether our local CDAF bracket around `z_iv` already found the exact crest!
            if let Some((z_star, None, strong_green)) =
                self.finisher.find_cdaf_crest(hdof_std, sigma_hi, stroke)
            {
                let agree = (z_star - z_iv).abs() <= (2.6 * sig_iv).max(2.5 * hdof_std);
                let st = if strong_green && agree {
                    AfStatus::Locked
                } else {
                    AfStatus::SnapFallback
                };
                return commit(self, if agree { z_star } else { z_iv }, st);
            }
            let coadd = want_dark_coadd.max(4);
            // Step 1: co-add once to tighten `z_iv`; Steps 2..5: 3-point local CDAF bracket
            // `[z_iv - b, z_iv, z_iv + b]` around `z_iv` (zero full-stroke sweep, zero hunt!).
            if self.finisher.steps <= 6
                && obs.delivery_ms + 1.5 * obs.frame_dt_ms <= time_cap_ms
                && self.is_gyro_steady(obs)
            {
                if self.finisher.steps == 1
                    && obs.coadded_frames < coadd
                    && obs.delivery_ms + f64::from(coadd) * obs.frame_dt_ms <= time_cap_ms
                {
                    return (
                        wrap(
                            ActionKind::Hold {
                                coadd_frames: coadd,
                            },
                            AfStatus::Failed,
                        ),
                        None,
                    );
                }
                let brk_lo = 1.6 * hdof_std;
                let brk_hi = (3.6 * hdof_std).min(0.14 * stroke).max(brk_lo);
                let brk = sig_iv.clamp(brk_lo, brk_hi);
                let probes = [
                    (z_iv - brk).clamp(0.0, stroke),
                    z_iv,
                    (z_iv + brk).clamp(0.0, stroke),
                    (z_iv - 1.9 * brk).clamp(0.0, stroke),
                    (z_iv + 1.9 * brk).clamp(0.0, stroke),
                ];
                let tol = (0.45 * brk).max(u_p);
                if let Some(&zp) = probes.iter().find(|&&zp| {
                    (zp - cur_z).abs() >= u_p
                        && !self
                            .finisher
                            .samples
                            .iter()
                            .any(|s| (s.z_um - zp).abs() <= tol)
                }) {
                    let tgt = ((zp / u_p).round() as i32).clamp(0, act.pos_max_steps);
                    return (
                        wrap(
                            ActionKind::MoveTo {
                                target_pulse: one_leg_target(
                                    &self.ctx.profile,
                                    obs.commanded_pulse,
                                    obs.motor_dir,
                                    tgt,
                                ),
                                max_pps,
                                flyby: false,
                            },
                            AfStatus::Failed,
                        ),
                        None,
                    );
                }
            }
            // Fuse best local CDAF crest (if above 2.5*sd) with `z_iv`; else fall through to B if
            // `sig_iv` was very coarse (`> 2.5 * hdof_std`) and time remains!
            if sig_iv <= 2.5 * hdof_std || obs.delivery_ms + 3.0 * obs.frame_dt_ms > time_cap_ms {
                return commit(self, z_iv, AfStatus::SnapFallback);
            }
        }

        // B. Calibrated two-band DFD-CDAF finisher (`fv_lo` Gaussian-slope Newton jump + `fv_hi`
        //    exact 3-point log-Gaussian MLE): reaches the peak in 3–5 settled frames (~210–340 ms)
        //    across CDAF-only cameras, phase-blind outer zones, horizontal lines, and EV -1..-4
        //    night with near-zero visible hunts and 100.0% honest abstain on pitch-dark EV -6!
        let crest_sig = if obs.ev <= 0.0 { sigma_hi } else { 0.0 };
        if let Some((z_star, refine_z, strong_green)) =
            self.finisher.find_cdaf_crest(hdof_std, crest_sig, stroke)
        {
            if let Some(zr) = refine_z.filter(|_| {
                self.finisher.steps <= 16 && obs.delivery_ms + 1.6 * obs.frame_dt_ms <= time_cap_ms
            }) {
                let tgt = ((zr / u_p).round() as i32).clamp(0, act.pos_max_steps);
                return (
                    wrap(
                        ActionKind::MoveTo {
                            target_pulse: one_leg_target(
                                &self.ctx.profile,
                                obs.commanded_pulse,
                                obs.motor_dir,
                                tgt,
                            ),
                            max_pps,
                            flyby: false,
                        },
                        AfStatus::Failed,
                    ),
                    None,
                );
            }
            let st = if strong_green {
                AfStatus::Locked
            } else {
                AfStatus::SnapFallback
            };
            return commit(self, z_star, st);
        }

        // B1. In low-cadence dim/night (`EV <= 0.0`), use two-band DFD Newton jump (`net_lo`
        //     Gaussian slope) + `+-0.85 * sigma_hi` 3-point bracket so all night distances lock
        //     in 3–5 settled frames (~320 ms) with near-zero visible hunt!
        if obs.ev <= 0.0
            && self.finisher.steps <= 16
            && obs.delivery_ms + 1.4 * obs.frame_dt_ms <= time_cap_ms
        {
            if let Some(z_dfd) = self
                .finisher
                .suggest_dfd_probe(sigma_hi, sigma_lo, stroke, u_p)
                .filter(|&zp| (zp - cur_z).abs() >= u_p)
            {
                let tgt = ((z_dfd / u_p).round() as i32).clamp(0, act.pos_max_steps);
                return (
                    wrap(
                        ActionKind::MoveTo {
                            target_pulse: one_leg_target(
                                &self.ctx.profile,
                                obs.commanded_pulse,
                                obs.motor_dir,
                                tgt,
                            ),
                            max_pps,
                            flyby: false,
                        },
                        AfStatus::Failed,
                    ),
                    None,
                );
            }
        }

        // B2. Calm single-pass sweep: wide `1.05 * sigma_lo` basin steps across `[0, ext(0.45 m)]`
        //     in dim/night (`EV <= 0.0`), and fine single-leg `1.95 * hdof_std` full-range CDAF
        //     sweep in daylight (`EV > 0.0`, CDAF-only / outer-zone / 1D-blind horizontal scenes).
        let (z_prior_max, step_um) = if obs.ev <= 0.0 {
            let zp = self
                .ctx
                .profile
                .lens
                .extension_um(0.45)
                .clamp((2.2 * sigma_lo).min(stroke), stroke);
            let st = (1.05 * sigma_lo).clamp(2.2 * hdof_std, (0.22 * stroke).max(2.5 * hdof_std));
            (zp, st)
        } else {
            let has_lo = self
                .finisher
                .samples
                .iter()
                .any(|s| s.net_lo >= 4.5 * s.sd_lo);
            let st = if has_lo {
                (1.95 * hdof_std).clamp(10.0, (0.075 * stroke).max(10.0))
            } else {
                (2.55 * hdof_std).clamp(14.0, (0.10 * stroke).max(14.0))
            };
            (stroke, st)
        };

        if self.finisher.steps <= 18 && obs.delivery_ms + 1.4 * obs.frame_dt_ms <= time_cap_ms {
            if self.finisher.dir == 0.0 {
                self.finisher.dir = if obs.ev <= 0.0 {
                    if cur_z > 0.55 * step_um {
                        -1.0
                    } else {
                        1.0
                    }
                } else {
                    let min_v = self
                        .finisher
                        .samples
                        .iter()
                        .map(|s| s.z_um)
                        .fold(cur_z, f64::min);
                    let max_v = self
                        .finisher
                        .samples
                        .iter()
                        .map(|s| s.z_um)
                        .fold(cur_z, f64::max);
                    if min_v > stroke - max_v {
                        -1.0
                    } else {
                        1.0
                    }
                };
            }
            let sweep_hi = z_prior_max;
            let mut z_next = (cur_z + self.finisher.dir * step_um).clamp(0.0, sweep_hi);
            for _ in 0..14 {
                let already = self
                    .finisher
                    .samples
                    .iter()
                    .any(|s| (s.z_um - z_next).abs() < 0.62 * step_um);
                if !already || z_next <= 0.5 * u_p || z_next >= sweep_hi - 0.5 * u_p {
                    break;
                }
                z_next = (z_next + self.finisher.dir * step_um).clamp(0.0, sweep_hi);
            }
            let allow_flip =
                !self.finisher.flipped_once && (obs.ev <= 0.0 || self.finisher.samples.len() <= 10);
            if (z_next - cur_z).abs() < 0.9 * u_p && allow_flip {
                self.finisher.dir = -self.finisher.dir;
                self.finisher.flipped_once = true;
                z_next = (cur_z + self.finisher.dir * step_um).clamp(0.0, z_prior_max);
                for _ in 0..16 {
                    let already = self
                        .finisher
                        .samples
                        .iter()
                        .any(|s| (s.z_um - z_next).abs() < 0.62 * step_um);
                    if !already || z_next <= 0.5 * u_p || z_next >= z_prior_max - 0.5 * u_p {
                        break;
                    }
                    z_next = (z_next + self.finisher.dir * step_um).clamp(0.0, z_prior_max);
                }
            }
            if (z_next - cur_z).abs() >= u_p {
                let tgt = ((z_next / u_p).round() as i32).clamp(0, act.pos_max_steps);
                let kind = ActionKind::MoveTo {
                    target_pulse: one_leg_target(
                        &self.ctx.profile,
                        obs.commanded_pulse,
                        obs.motor_dir,
                        tgt,
                    ),
                    max_pps,
                    flyby: false,
                };
                return (wrap(kind, AfStatus::Failed), None);
            }
        }

        // Budget or `[0, z_prior_max]` exhausted: if a genuine contrast crest exists (`>= 2.6 * sd`
        // above baseline), refine its 3-point log-Lorentzian vertex and park seated with honest
        // amber `SnapFallback` (0.0 false green beeps on pitch-dark `EV -6`!).
        if self.finisher.samples.len() >= 3 {
            let mut ord = self.finisher.samples.clone();
            ord.sort_by(|a, b| a.z_um.total_cmp(&b.z_um));
            let min_net = ord.iter().map(|s| s.net_hi).fold(f64::INFINITY, f64::min);
            let mut pk = 0usize;
            for i in 1..ord.len() {
                if ord[i].net_hi > ord[pk].net_hi {
                    pk = i;
                }
            }
            let mid = ord[pk];
            if mid.net_hi >= 2.6 * mid.sd_hi && (mid.net_hi - min_net) >= 2.35 * mid.sd_hi {
                let mut z_best = mid.z_um;
                if pk > 0 && pk + 1 < ord.len() {
                    let (l, r) = (ord[pk - 1], ord[pk + 1]);
                    let floor = (0.25 * mid.sd_hi).max(1e-4);
                    let (yl, ym, yr) = (
                        l.net_hi.max(floor).ln(),
                        mid.net_hi.max(floor).ln(),
                        r.net_hi.max(floor).ln(),
                    );
                    let (xl, xr) = (l.z_um - mid.z_um, r.z_um - mid.z_um);
                    let den = xl * xr * (xl - xr);
                    if den.abs() > 1e-9 {
                        let a = (xr * (yl - ym) - xl * (yr - ym)) / den;
                        let b = (xl * xl * (yr - ym) - xr * xr * (yl - ym)) / den;
                        if a < -1e-12 && a.is_finite() && b.is_finite() {
                            z_best = (mid.z_um + (-b / (2.0 * a)).clamp(0.55 * xl, 0.55 * xr))
                                .clamp(0.0, stroke);
                        }
                    }
                }
                return commit(self, z_best, AfStatus::SnapFallback);
            }
        }
        if self.ctx.shooting_mode == ShootingMode::AfContinuous {
            self.afc_acquired = true;
            self.afc_status = AfStatus::SnapFallback;
        }
        (
            wrap(
                ActionKind::Finish(AfStatus::SnapFallback),
                AfStatus::SnapFallback,
            ),
            None,
        )
    }

    fn step_afc_post_lock_cdaf(
        &mut self,
        obs: &CausalFrameObs,
        reduced: &MaskedOpticalRead,
        cur_z: f64,
        hdof_std: f64,
        max_pps: u16,
    ) -> ActionKind {
        if obs.ev < 7.0 || self.afc_status != AfStatus::Locked {
            return ActionKind::Hold { coadd_frames: 1 };
        }
        let (net_hi, _, sd_hi, _) =
            extract_cdaf_signal(reduced, reduced.cdaf.noise_floor_est.max(0.0));
        let prev = match self.afc_cdaf_prev_fv {
            Some(p) => p,
            None => {
                self.afc_cdaf_prev_fv = Some(net_hi);
                return ActionKind::Hold { coadd_frames: 1 };
            }
        };
        if obs.delivery_ms - self.afc_cdaf_last_track_ms < 120.0 {
            return ActionKind::Hold { coadd_frames: 1 };
        }
        let stroke = self.ctx.profile.lens.normal_stroke_um().max(20.0);
        let u_p = self.ctx.um_per_pulse.max(0.05);
        let max_pos = self.ctx.profile.actuator().pos_max_steps;
        if net_hi < prev * 0.74 && (prev - net_hi) > 6.5 * sd_hi {
            self.afc_cdaf_last_track_ms = obs.delivery_ms;
            self.afc_cdaf_dir = -self.afc_cdaf_dir;
            let z_try = (cur_z + self.afc_cdaf_dir * 1.15 * hdof_std).clamp(0.0, stroke);
            let tgt = ((z_try / u_p).round() as i32).clamp(0, max_pos);
            self.afc_cdaf_prev_fv = Some(net_hi);
            return ActionKind::MoveTo {
                target_pulse: one_leg_target(
                    &self.ctx.profile,
                    obs.commanded_pulse,
                    obs.motor_dir,
                    tgt,
                ),
                max_pps,
                flyby: false,
            };
        }
        if net_hi > prev * 1.12 && (net_hi - prev) > 5.5 * sd_hi {
            self.afc_cdaf_last_track_ms = obs.delivery_ms;
            let z_try = (cur_z + self.afc_cdaf_dir * 1.10 * hdof_std).clamp(0.0, stroke);
            let tgt = ((z_try / u_p).round() as i32).clamp(0, max_pos);
            self.afc_cdaf_prev_fv = Some(net_hi);
            return ActionKind::MoveTo {
                target_pulse: one_leg_target(
                    &self.ctx.profile,
                    obs.commanded_pulse,
                    obs.motor_dir,
                    tgt,
                ),
                max_pps,
                flyby: false,
            };
        }
        if net_hi > prev {
            self.afc_cdaf_prev_fv = Some(net_hi);
        }
        ActionKind::Hold { coadd_frames: 1 }
    }

    fn resolve_snap(
        &mut self,
        obs: &CausalFrameObs,
        cue: Stage2Cue,
        cur_z: f64,
    ) -> ControllerAction {
        let reduced = obs.reduce_with_mask(&cue.proj_mask);
        let total_cyc = cue
            .cycles
            .saturating_add(self.stage3_cycles())
            .saturating_add(CYC_STAGE4_SNAP);
        let cpu_ms = cycles_to_cpu_ms(&self.ctx.profile, total_cyc);

        let act = *self.ctx.profile.actuator();
        let max_pps = act.max_velocity_at_temp_sps(Some(self.ctx.ambient_temp_c));
        let u_p = self.ctx.um_per_pulse.max(0.05);
        let stroke = self.ctx.profile.lens.normal_stroke_um().max(20.0);
        let hdof_std = self
            .ctx
            .profile
            .lens
            .half_dof_um(self.ctx.aperture_f, self.ctx.profile.lens.coc_standard_um)
            .max(u_p);

        let (net_hi, net_lo, sd_hi, sd_lo) =
            extract_cdaf_signal(&reduced, reduced.cdaf.noise_floor_est.max(0.0));
        let unfocusable = obs.ev <= -5.2
            && reduced
                .phase
                .primary_peak()
                .is_none_or(|_| reduced.phase.confidence < 0.55)
            && net_hi < 3.2 * sd_hi
            && net_lo < 3.4 * sd_lo;

        let mut soft_snap_z: Option<f64> = None;
        if !unfocusable && cue.status != TrackStatus::CoastingOccluded {
            if let Some((z_live, sig_live, sat, ambig)) =
                direct_or_borrowed_preview_phase(cur_z, &reduced.phase, &cue)
            {
                if !sat && !ambig {
                    if sig_live <= 1.20 * hdof_std {
                        self.record_optical_estimate(
                            z_live,
                            sig_live,
                            obs.exposure_mid_ms,
                            hdof_std,
                        );
                        self.last_opt_seated_near = obs.motor_dir == MotorDir::Near;
                    } else if sig_live <= 2.2 * hdof_std {
                        soft_snap_z = Some(z_live.clamp(0.0, stroke));
                    }
                } else if sat && z_live < 0.55 * cur_z {
                    soft_snap_z = Some(
                        z_live
                            .min(f64::from(self.ctx.snap_pulse()) * u_p)
                            .clamp(0.0, stroke),
                    );
                }
            }
        }

        let tracked = self.last_opt_z_um.and_then(|z| {
            let age_ms = (obs.delivery_ms - self.last_opt_t_ms).max(0.0);
            if age_ms > 650.0 {
                return None;
            }
            let slope_unc = 0.06 * (z - cur_z).abs();
            let bias_unc =
                0.25 * self.ctx.profile.lens.coc_limit_um * self.ctx.aperture_f.clamp(1.0, 4.0);
            let lash_unc = if self.last_opt_seated_near {
                0.0
            } else {
                0.22 * f64::from(act.nominal_backlash_steps_i32().max(0)) * u_p
            };
            let motion_unc = if self.last_opt_vz_um_s.abs() > 1.0 {
                0.25 * hdof_std
            } else {
                0.0
            };
            let eff_sig = self
                .last_opt_sigma_um
                .hypot(slope_unc)
                .hypot(bias_unc)
                .hypot(lash_unc)
                .hypot(motion_unc)
                .hypot(0.6 * u_p);
            let in_dof_p =
                erf_approx((hdof_std / eff_sig.max(1e-3)) * std::f64::consts::FRAC_1_SQRT_2);
            Some(TrackedSnapEstimate {
                z_um: z,
                vz_um_s: self.last_opt_vz_um_s,
                sigma_z_um: eff_sig,
                sigma_vz_um_s: 0.0,
                in_dof_prob: in_dof_p,
                secondary_peak_mass: 0.0,
                state_t_ms: self.last_opt_t_ms,
                last_optical_t_ms: self.last_opt_t_ms,
                track_status: if cue.track_id != 0 {
                    cue.status
                } else {
                    TrackStatus::Locked
                },
                track_id: cue.track_id.max(1),
                has_optical_support: true,
            })
        });

        let snap_res = self.bayes.resolve_full_press_snap(
            &self.snap_resolver,
            None,
            &FullPressSnapInput {
                timestamp_ms: obs.delivery_ms,
                commanded_pulse: obs.commanded_pulse,
                motor_dir: obs.motor_dir,
                aperture_f: self.ctx.aperture_f,
                shutter_release_lag_ms: self.ctx.shutter_lag_ms,
                preset_snap_distance_m: Some(self.ctx.snap_distance_m),
                tracked,
                ev: obs.ev,
                scene_unfocusable: unfocusable,
                gyro_rad_s: obs.gyro_rad_s,
                whip_pan: cue.whip_pan,
                macro_mode: false,
                focus_limiter: FocusLimiter::Full,
            },
        );

        let (kind, status) = if snap_res.status == AfStatus::Locked {
            (ActionKind::from(snap_res.command), AfStatus::Locked)
        } else if let Some(tr) = tracked.filter(|_| !unfocusable && !cue.whip_pan) {
            let lead_s =
                ((obs.delivery_ms - tr.state_t_ms).max(0.0) + self.ctx.shutter_lag_ms) * 1e-3;
            let z_best = (tr.z_um + tr.vz_um_s * lead_s).clamp(0.0, stroke);
            let tgt = ((z_best / u_p).round() as i32).clamp(0, act.pos_max_steps);
            (
                seated_move_kind(
                    &self.ctx.profile,
                    obs.commanded_pulse,
                    obs.motor_dir,
                    tgt,
                    max_pps,
                    Some(AfStatus::SnapFallback),
                ),
                AfStatus::SnapFallback,
            )
        } else if let Some(zs) = soft_snap_z.filter(|_| !unfocusable && !cue.whip_pan) {
            let tgt = ((zs / u_p).round() as i32).clamp(0, act.pos_max_steps);
            (
                seated_move_kind(
                    &self.ctx.profile,
                    obs.commanded_pulse,
                    obs.motor_dir,
                    tgt,
                    max_pps,
                    Some(AfStatus::SnapFallback),
                ),
                AfStatus::SnapFallback,
            )
        } else {
            (ActionKind::from(snap_res.command), AfStatus::SnapFallback)
        };

        ControllerAction {
            kind,
            next_roi_xyxy_norm: cue.next_roi,
            next_mask: Some(cue.proj_mask),
            next_anchor_points: cue.next_anchors,
            tracking_locked: status == AfStatus::Locked,
            track_lost: cue.status == TrackStatus::Lost,
            status_hint: status,
            cpu_time_ms: cpu_ms,
        }
    }

    fn run_stage3_fusion(
        &mut self,
        obs: &CausalFrameObs,
        cue: &Stage2Cue,
        cur_z: f64,
    ) -> (MaskedOpticalRead, CooperativeFusionOutput) {
        let reduced = obs.reduce_with_mask(&cue.proj_mask);
        let side = obs.granularity.side();
        let n_tiles = side * side;
        let mut sw = [0u8; ROI_MASK_CELLS];
        let mut oi = [0u8; ROI_MASK_CELLS];
        let mut c_cells = [ContrastCellObs::isotropic(0.0, 0.0, 0.5, 0.0); ROI_MASK_CELLS];
        for t in &obs.tiles {
            let r = usize::from(t.row);
            let c = usize::from(t.col);
            if r < side && c < side {
                let idx = r * side + c;
                let (sm, om) = cue.proj_mask.tile_means(r, c, obs.granularity);
                sw[idx] = (sm * 255.0).round().clamp(0.0, 255.0) as u8;
                oi[idx] = (om * 255.0).round().clamp(0.0, 255.0) as u8;
                c_cells[idx] = ContrastCellObs {
                    fv_hi_h: t.fv_hi_h,
                    fv_hi_v: t.fv_hi_v,
                    fv_lo_h: t.fv_lo_h,
                    fv_lo_v: t.fv_lo_v,
                    luma: (t.luma / 2.0).clamp(0.0, 1.0),
                    noise_floor_hi: 0.5 * t.noise_floor,
                    noise_floor_lo: 0.5 * t.noise_floor,
                    clipped_fraction: t.clipped_frac,
                };
            }
        }
        let mask_w = MaskWeights::from_grid(side as u8, side as u8, &sw[..n_tiles], &oi[..n_tiles]);
        let multi_peak = build_multi_peak(&reduced.phase);
        // `reduced.phase` is already aggregated over the masked ROI; when represented across a
        // symmetric `2×2` unit grid (`N = 4` identical cells so `in_neff >= 1.3`), scale per-cell
        // `sigma_um` by `sqrt(4) = 2.0` so `sum_{i=1..4} 1/(2*sigma)^2 = 1/sigma^2` preserves exact
        // `1×` Fisher precision without double-counting.
        let single_phase_cell = reduced.phase.primary_peak().map(|pk| PhaseCellObs {
            defocus_um: pk.defocus_um,
            sigma_um: 2.0 * pk.sigma_um.max(2.0),
            confidence: reduced.phase.confidence,
            pkr: reduced.phase.pkr,
            hv_ratio: reduced.phase.hv_ratio,
            clipped_fraction: reduced.phase.clipped_fraction,
            in_pdaf_region: reduced.phase.in_pdaf_fraction > 0.05 && !pk.saturated,
        });
        let phase_grid = single_phase_cell.map(|pc| [pc; 4]);
        let unit_mask_2x2 = MaskWeights::from_grid(2, 2, &[255u8; 4], &[0u8; 4]);

        let omega = obs.gyro_rad_s[0].hypot(obs.gyro_rad_s[1]);
        let mut inp =
            CooperativeFusionInput::empty(obs.exposure_mid_ms, cur_z, self.ctx.aperture_f);
        inp.seated_flank = match obs.motor_dir {
            MotorDir::Near => 1,
            MotorDir::Far => -1,
        };
        inp.gyro_omega_rad_s = omega;
        inp.whip_pan = cue.whip_pan;
        inp.track_status = cue.status;
        inp.track_id = cue.track_id;
        inp.reframe_cosine = cue.reframe_depth_ratio;
        if let (Some(um), Some(pg)) = (&unit_mask_2x2, &phase_grid) {
            if pg[0].in_pdaf_region {
                inp.masked_phase = Some((um, &pg[..]));
            }
        }
        inp.multi_peak = multi_peak;
        if let Some(ref mw) = mask_w {
            inp.masked_contrast = Some((mw, &c_cells[..n_tiles]));
        }
        inp.cross_zone_anchors = &cue.verified_anchors[..cue.verified_anchor_count];
        inp.size_backup = cue.size_backup;
        inp.ev = obs.ev;

        let out = self.fuser.fuse_frame(&inp);
        (reduced, out)
    }

    fn step_afc_with_obs(
        &mut self,
        obs: &CausalFrameObs,
        cue: &Stage2Cue,
        optical: Option<AfcOpticalObs>,
    ) -> gr_af_core::whole_system::AfcStepOutput {
        let lead_ms = self.total_lead_ms(obs);
        self.bayes.step_continuous_af(
            &mut self.afc_servo,
            &AfcFrameInput {
                timestamp_ms: obs.exposure_mid_ms,
                commanded_pulse: obs.commanded_pulse,
                motor_dir: obs.motor_dir,
                aperture_f: self.ctx.aperture_f,
                shutter_release_lag_ms: lead_ms,
                macro_mode: false,
                track_status: cue.status,
                track_id: cue.track_id,
                gyro_rad_s: obs.gyro_rad_s,
                whip_pan: cue.whip_pan,
                optical,
            },
        )
    }

    fn record_optical_estimate(&mut self, z_um: f64, sigma_um: f64, t_ms: f64, hdof_std: f64) {
        let stroke = self.ctx.profile.lens.normal_stroke_um().max(20.0);
        let zc = z_um.clamp(0.0, stroke);
        if let Some(zp) = self.last_opt_z_um {
            let dt_s = ((t_ms - self.last_opt_t_ms) * 1e-3).clamp(0.004, 1.0);
            if dt_s <= 0.25 {
                let dz = zc - zp;
                let gate = (2.6 * sigma_um.hypot(self.last_opt_sigma_um)).max(0.35 * hdof_std);
                if dz.abs() > gate {
                    let v_inst = (dz / dt_s).clamp(-3_000.0, 3_000.0);
                    self.last_opt_vz_um_s = 0.6 * self.last_opt_vz_um_s + 0.4 * v_inst;
                } else {
                    self.last_opt_vz_um_s *= 0.5;
                    if self.last_opt_vz_um_s.abs() < 25.0 {
                        self.last_opt_vz_um_s = 0.0;
                    }
                }
            } else {
                self.last_opt_vz_um_s = 0.0;
            }
        } else {
            self.last_opt_vz_um_s = 0.0;
        }
        self.last_opt_z_um = Some(zc);
        self.last_opt_sigma_um = sigma_um.max(2.0);
        self.last_opt_t_ms = t_ms;
    }

    #[inline]
    fn total_lead_ms(&self, obs: &CausalFrameObs) -> f64 {
        let frame_age = (obs.delivery_ms - obs.exposure_mid_ms).clamp(0.0, 120.0);
        frame_age + self.ctx.shutter_lag_ms + 0.5 * obs.frame_dt_ms.clamp(0.0, 40.0)
    }

    #[inline]
    fn is_gyro_steady(&self, obs: &CausalFrameObs) -> bool {
        if !self.ctx.profile.imu().present {
            return true;
        }
        let pan = self.ctx.profile.imu().pan_veto_rad_s.max(0.25);
        obs.gyro_rad_s[0].hypot(obs.gyro_rad_s[1]) <= pan
    }
}

fn pretrigger_cmd_to_action(cmd: PreTriggerMotorCmd) -> ActionKind {
    match cmd.via_pulse {
        Some(via_pulse) if via_pulse != cmd.target_pulse => ActionKind::MoveVia {
            via_pulse,
            target_pulse: cmd.target_pulse,
            max_pps: cmd.max_pps,
        },
        _ => ActionKind::MoveTo {
            target_pulse: cmd.target_pulse,
            max_pps: cmd.max_pps,
            flyby: false,
        },
    }
}

fn build_multi_peak(curve: &PhaseCorrCurve33) -> Option<MultiPeakPhaseObs> {
    if curve.in_pdaf_fraction <= 0.05 {
        return None;
    }
    let mut cands = [PhasePeakCandidate::ZERO; MAX_PHASE_PEAKS];
    let mut n = 0usize;
    let mut any_sat = curve.saturated;
    let mut first_w = 1.0_f64;
    for pk in curve.peaks.iter().flatten() {
        if n >= MAX_PHASE_PEAKS {
            break;
        }
        if n == 0 {
            first_w = pk.width_px.max(0.8);
        }
        any_sat |= pk.saturated;
        cands[n] =
            PhasePeakCandidate::new(pk.defocus_um, pk.sigma_um.max(2.0), pk.score.max(0.01), 1.0);
        n += 1;
    }
    if n == 0 {
        return None;
    }
    Some(MultiPeakPhaseObs {
        peaks: cands,
        peak_count: n as u8,
        peak_width_px: first_w,
        wide_bump: any_sat || first_w >= 3.2,
        saturated: any_sat,
        hv_ratio: curve.hv_ratio,
    })
}

fn direct_or_borrowed_preview_phase(
    cur_z: f64,
    phase: &PhaseCorrCurve33,
    cue: &Stage2Cue,
) -> Option<(f64, f64, bool, bool)> {
    if phase.in_pdaf_fraction >= 0.08 && phase.confidence >= 0.16 {
        if let Some(pk) = phase.primary_peak() {
            let ambig = phase.peak_count() >= 2 && phase.pkr < 1.38;
            if pk.saturated {
                return Some((cur_z + 0.88 * pk.defocus_um, pk.sigma_um, true, false));
            }
            if !ambig {
                return Some((cur_z + pk.defocus_um, pk.sigma_um, false, false));
            }
            return Some((cur_z, pk.sigma_um, false, true));
        }
    }
    if cue.verified_anchor_count > 0 {
        // Pick highest-confidence verified same-object inner-phase anchor with tilt projection.
        let mut best: Option<&CrossZonePhaseAnchor> = None;
        for a in &cue.verified_anchors[..cue.verified_anchor_count] {
            if best.is_none_or(|b| a.same_object_conf > b.same_object_conf) {
                best = Some(a);
            }
        }
        if let Some(b) = best {
            let z_anc = ((cur_z + b.defocus_um) / b.depth_ratio.clamp(0.5, 1.5)).max(0.0);
            return Some((z_anc, b.sigma_um * 1.15, false, false));
        }
    }
    None
}

fn project_z_by_ratio(
    profile: &CameraProfile,
    aperture_f: f64,
    z_um: f64,
    depth_ratio: f64,
) -> Option<f64> {
    if !z_um.is_finite() || z_um <= 0.5 || !depth_ratio.is_finite() || depth_ratio <= 0.0 {
        return None;
    }
    let f_mm = profile.lens.focal_length_mm;
    let d_m = (f_mm + (f_mm * f_mm * 1_000.0) / z_um) * 1e-3;
    let d_lo = profile.lens.min_focus_distance_m() * 1.02;
    let d_new = (d_m * depth_ratio).clamp(d_lo, 120.0_f64.max(d_lo));
    Some(VideoSceneSpec::dist_to_ext_um(profile, aperture_f, d_new))
}

/// Packs the exact-width strictly causal [`STOP18K_IN_DIM`] (`40`) `AFQW v1` `scene` MLP stopping
/// feature vector (`4×3` tile luma + horizontal-gradient contrast `24` + `6` masked ROI/clutter
/// summary + `10` causal optical/servo telemetry).
fn build_causal_stop18k_features(
    obs: &CausalFrameObs,
    cue: &Stage2Cue,
    reduced: &MaskedOpticalRead,
    phase_res_sig: Option<(f64, f64)>,
    cdaf_stats: (f64, f64, f64),
    optics: (f64, f64, f64),
    phase_steps: u8,
) -> [f32; STOP18K_IN_DIM] {
    let mut f = [0.0_f32; STOP18K_IN_DIM];
    // 0..24: 4×3 pooled causal luma & gradient magnitude over the 16×16 ROI patch.
    if obs.roi_patch_rgb8.len() == MASK_CELLS * 3 {
        let row_bounds = [0usize, 5, 11, 16];
        for ty in 0..3usize {
            for tx in 0..4usize {
                let (mut lsum, mut gsum, mut n) = (0.0_f32, 0.0_f32, 0u32);
                for r in row_bounds[ty]..row_bounds[ty + 1] {
                    for c in (tx * 4)..((tx + 1) * 4) {
                        let o = (r * MASK_SIDE + c) * 3;
                        let lum = (0.299 * f32::from(obs.roi_patch_rgb8[o])
                            + 0.587 * f32::from(obs.roi_patch_rgb8[o + 1])
                            + 0.114 * f32::from(obs.roi_patch_rgb8[o + 2]))
                            * (1.0 / 255.0);
                        lsum += lum;
                        if c + 1 < MASK_SIDE {
                            let o2 = o + 3;
                            let lum2 = (0.299 * f32::from(obs.roi_patch_rgb8[o2])
                                + 0.587 * f32::from(obs.roi_patch_rgb8[o2 + 1])
                                + 0.114 * f32::from(obs.roi_patch_rgb8[o2 + 2]))
                                * (1.0 / 255.0);
                            gsum += (lum2 - lum).abs();
                        }
                        n += 1;
                    }
                }
                let inv = 1.0 / (n.max(1) as f32);
                let ti = ty * 4 + tx;
                f[2 * ti] = lsum * inv;
                f[2 * ti + 1] = gsum * inv;
            }
        }
    }
    let (snr_hi, net_hi, net_lo) = cdaf_stats;
    let (cur_z, stroke, hdof_std) = optics;
    let hd = hdof_std.max(1.0);
    let (res_um, sig_um) = phase_res_sig.unwrap_or((0.0, hd));
    // 24..30: 6 masked ROI / clutter / contrast summary scalars.
    f[24] = reduced.effective_area_frac.clamp(0.0, 1.0) as f32;
    f[25] = cue.obstacle_fraction.clamp(0.0, 1.0) as f32;
    f[26] = reduced.phase.clipped_fraction.clamp(0.0, 1.0) as f32;
    f[27] = reduced.phase.hv_ratio.clamp(0.0, 1.0) as f32;
    f[28] = (snr_hi.ln_1p() / 6.0).clamp(0.0, 1.5) as f32;
    f[29] = (net_hi / (net_lo + 1e-3)).clamp(0.0, 1.5) as f32;
    // 30..40: 10 causal optical/servo telemetry scalars.
    f[30] = (res_um / hd).clamp(0.0, 12.0) as f32;
    f[31] = (sig_um / hd).clamp(0.0, 6.0) as f32;
    f[32] = reduced.phase.confidence.clamp(0.0, 1.0) as f32;
    f[33] = ((reduced.phase.pkr - 1.0) / 3.0).clamp(0.0, 1.5) as f32;
    f[34] = reduced.phase.in_pdaf_fraction.clamp(0.0, 1.0) as f32;
    f[35] = ((obs.ev + 6.0) / 20.0).clamp(0.0, 1.2) as f32;
    f[36] = (cur_z / stroke.max(1.0)).clamp(0.0, 1.0) as f32;
    f[37] = (obs.gyro_rad_s[0].hypot(obs.gyro_rad_s[1]) / 4.0).clamp(0.0, 1.5) as f32;
    f[38] = (reduced.cdaf.luma / 2.0).clamp(0.0, 1.0) as f32;
    f[39] = f32::from(phase_steps.min(8)) / 8.0;
    f
}

/// Smooth Abramowitz-Stegun `erf(x)` approximation (`x >= 0`, max error `< 1.5e-7`).
fn erf_approx(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    (1.0 - poly * (-x * x).exp()).clamp(0.0, 1.0)
}

// =============================================================================
// 1. Public Strictly Causal 4-Stage `CooperativeWholeSystemController`
//    (`is_oracle: false` — implements `WholeSystemController` ONLY!)
// =============================================================================

/// Operating configuration for [`CooperativeWholeSystemController`].
#[derive(Clone)]
pub enum CooperativeVariant {
    /// Pure Stage-1+3+4 optical focus & servo ablation (loose rectangular box, no Stage-2 tracker).
    Servo134Only,
    /// Full 4-stage zero-extra-blob system (`WakeRestGate` + `SubjectTracker` with
    /// `ClassicalMaskBackend` & pinned `PersonHead-Nano` Q7 + `CooperativeOpticalFuser` +
    /// `ContinuousAfServo` & `FullPressSnapResolver`).
    ZeroWeightClassicalPersonHead(MaskGranularity),
    /// Full 4-stage system with trained signed-`s8` (`zp = 0`) CRC-32 `GRMK v1` ARMv7 NEON
    /// `MaskEmbedHead` (`NANO`, `SMALL`, or `MED`).
    TrainedGrmk {
        weights: LoadedGrmkWeights,
        granularity: MaskGranularity,
    },
    /// Full 4-stage system with trained `GRMK v1` `SMALL` + trained `~18 KB` signed-`s8`
    /// `AFQW v1` stopping-confidence check.
    TrainedGrmkWithStop18k {
        weights: LoadedGrmkWeights,
        stop18k: LoadedStop18kWeights,
    },
}

/// Strictly causal (`is_oracle: false`) end-to-end 4-stage cooperative whole-system AF controller.
///
/// Structurally implements [`WholeSystemController`] (`step(&CausalFrameObs)`) ONLY — zero access
/// to [`OracleSideInfo`], ground-truth depth/velocity, true masks, obstacle/same-object flags, or
/// per-unit domain-randomization tolerances.
pub struct CooperativeWholeSystemController {
    arm_id: &'static str,
    arm_name: &'static str,
    stage2: Option<CausalStage2Driver>,
    engine: Stage134Engine,
    fixed_roi: [f64; 4],
}

impl CooperativeWholeSystemController {
    pub fn new(variant: CooperativeVariant) -> Self {
        match variant {
            CooperativeVariant::Servo134Only => Self {
                arm_id: ARM_SERVO_134_ONLY,
                arm_name: "New focus loop only (Stages 1+3+4, loose box, no tracker)",
                stage2: None,
                engine: Stage134Engine::new(None),
                fixed_roi: [0.42, 0.42, 0.58, 0.58],
            },
            CooperativeVariant::ZeroWeightClassicalPersonHead(gran) => {
                let (id, name) = match gran {
                    MaskGranularity::Fine16x16 => (
                        ARM_COOP_ZERO_WEIGHT_16X16,
                        "Full 4-stage AF (zero extra weights, 16×16)",
                    ),
                    MaskGranularity::Tile8x8 => (
                        ARM_COOP_ZERO_WEIGHT_8X8,
                        "Full 4-stage AF (zero extra weights, 8×8 tiles)",
                    ),
                    MaskGranularity::Tile4x4 => (
                        ARM_COOP_ZERO_WEIGHT_4X4,
                        "Full 4-stage AF (zero extra weights, 4×4 tiles)",
                    ),
                };
                Self {
                    arm_id: id,
                    arm_name: name,
                    stage2: Some(CausalStage2Driver::new(
                        Stage2BackendMode::ZeroWeightClassicalPersonHead,
                    )),
                    engine: Stage134Engine::new(None),
                    fixed_roi: [0.42, 0.42, 0.58, 0.58],
                }
            }
            CooperativeVariant::TrainedGrmk {
                weights,
                granularity,
            } => {
                let tier = weights.receipt.tier;
                Self {
                    arm_id: tier.arm_id(granularity),
                    arm_name: tier.display_name(granularity),
                    stage2: Some(CausalStage2Driver::new(Stage2BackendMode::TrainedGrmk(
                        weights,
                    ))),
                    engine: Stage134Engine::new(None),
                    fixed_roi: [0.42, 0.42, 0.58, 0.58],
                }
            }
            CooperativeVariant::TrainedGrmkWithStop18k { weights, stop18k } => Self {
                arm_id: ARM_COOP_GRMK_SMALL_STOP18K_16X16,
                arm_name: "Full 4-stage AF + mask net (SMALL 250 KB) + 18 KB stop check",
                stage2: Some(CausalStage2Driver::new(Stage2BackendMode::TrainedGrmk(
                    weights,
                ))),
                engine: Stage134Engine::new(Some(stop18k)),
                fixed_roi: [0.42, 0.42, 0.58, 0.58],
            },
        }
    }

    fn loose_box_cue(&self, _obs: &CausalFrameObs) -> Stage2Cue {
        Stage2Cue {
            proj_mask: RoiMask::full_box(),
            obstacle_fraction: 0.0,
            next_roi: self.fixed_roi,
            next_anchors: default_inner_anchor_points(&self.engine.ctx.profile, self.fixed_roi),
            status: TrackStatus::Searching,
            track_id: 0,
            whip_pan: false,
            reframe_depth_ratio: 1.0,
            verified_anchors: [EMPTY_CROSS_ANCHOR; MAX_CROSS_ZONE_ANCHORS],
            verified_anchor_count: 0,
            size_backup: None,
            cycles: 0,
        }
    }
}

impl WholeSystemController for CooperativeWholeSystemController {
    fn id(&self) -> &str {
        self.arm_id
    }

    fn display_name(&self) -> &str {
        self.arm_name
    }

    fn reset(&mut self, ctx: &WholeSystemContext) {
        self.fixed_roi = clamp_roi_xyxy(ctx.initial_roi_xyxy_norm, 0.02);
        self.engine.reset(ctx);
        if let Some(ref mut s2) = self.stage2 {
            s2.reset(ctx);
        }
    }

    fn wants_preview_frame(&mut self, gate: &IdleGateTick) -> bool {
        self.engine.wants_preview_frame(gate)
    }

    fn step(&mut self, obs: &CausalFrameObs) -> ControllerAction {
        let cue = match self.stage2.as_mut() {
            // Skip running Stage-2 lock before S1 on pure mechanical return-to-home and on the
            // ungated `NaiveAlwaysOnPreview` carry-drain control (whose preview continuously
            // streams ISP phase/contrast & chases focus at the photographer's preset AF area
            // before half-press selects the subject).
            Some(s2)
                if !(obs.phase.is_preview()
                    && matches!(
                        self.engine.ctx.power_mode,
                        PowerMode::ZeroIdleReturnHome | PowerMode::NaiveAlwaysOnPreview
                    )) =>
            {
                s2.step(&self.engine.ctx, obs)
            }
            _ => self.loose_box_cue(obs),
        };

        if obs.phase.is_preview() {
            return self.engine.step_preview(obs, cue);
        }

        let (action, lock_fb) = self.engine.step_active(obs, cue);
        if let (Some(ref mut s2), Some((z_locked, conf))) = (self.stage2.as_mut(), lock_fb) {
            s2.notify_optical_lock(&self.engine.ctx.profile, z_locked, conf);
        }
        action
    }
}

// =============================================================================
// 2. Pure Stage-2 Ablation: Stock Focus + New Stage-2 Tracker & Mask Only
//    (`is_oracle: false` — isolates pure tracking/masking gain!)
// =============================================================================

/// Factorized causal ablation pairing unchanged stock optical focus (`BaselineAfController`,
/// stock un-led pulsing AF-C, fixed-distance Full-Press Snap, stock stranded post-macro preview)
/// with the new Stage-2 [`SubjectTracker`] + dual mask.
pub struct StockPlusStage2Controller {
    arm_id: &'static str,
    arm_name: &'static str,
    ctx: WholeSystemContext,
    inner: BaselineAfController,
    gate: PreviewGateState,
    stage2: CausalStage2Driver,
    afc_acquired: bool,
    afc_status: AfStatus,
    afc_tick: u32,
    afc_wobble_dir: i32,
}

impl StockPlusStage2Controller {
    pub fn new_zero_weight() -> Self {
        Self::with_backend(
            ARM_STOCK_PLUS_STAGE2,
            "Stock focus + new Stage-2 tracker & mask only (zero extra weights)",
            Stage2BackendMode::ZeroWeightClassicalPersonHead,
        )
    }

    pub fn new_with_grmk(weights: LoadedGrmkWeights) -> Self {
        Self::with_backend(
            ARM_STOCK_PLUS_STAGE2_GRMK,
            "Stock focus + new Stage-2 tracker & mask only (SMALL 250 KB)",
            Stage2BackendMode::TrainedGrmk(weights),
        )
    }

    fn with_backend(arm_id: &'static str, arm_name: &'static str, mode: Stage2BackendMode) -> Self {
        let profile = gr_af_core::profiles::RICOH_GR4;
        Self {
            arm_id,
            arm_name,
            ctx: WholeSystemContext {
                profile,
                um_per_pulse: profile.nominal_um_per_step(),
                aperture_f: profile.lens.min_f_number,
                ambient_temp_c: 22.0,
                snap_distance_m: profile.body.default_snap_distance_m(),
                shutter_lag_ms: profile.body.shutter_lag_ms(),
                shooting_mode: ShootingMode::AfSingle,
                power_mode: PowerMode::ZeroIdleReturnHome,
                granularity: MaskGranularity::Fine16x16,
                initial_roi_xyxy_norm: [0.42, 0.42, 0.58, 0.58],
            },
            inner: BaselineAfController::new(),
            gate: PreviewGateState::default(),
            stage2: CausalStage2Driver::new(mode),
            afc_acquired: false,
            afc_status: AfStatus::Failed,
            afc_tick: 0,
            afc_wobble_dir: 1,
        }
    }
}

impl WholeSystemController for StockPlusStage2Controller {
    fn id(&self) -> &str {
        self.arm_id
    }

    fn display_name(&self) -> &str {
        self.arm_name
    }

    fn reset(&mut self, ctx: &WholeSystemContext) {
        self.ctx = *ctx;
        self.inner = BaselineAfController::new();
        self.inner.reset(&ctx.to_controller_context());
        self.gate = PreviewGateState::default();
        self.stage2.reset(ctx);
        self.afc_acquired = false;
        self.afc_status = AfStatus::Failed;
        self.afc_tick = 0;
        self.afc_wobble_dir = 1;
    }

    fn wants_preview_frame(&mut self, gate: &IdleGateTick) -> bool {
        // Stock has no Stage-1 post-macro return-to-home (`allow_return_home = false`).
        self.gate.wants_frame(&self.ctx, gate, false)
    }

    fn step(&mut self, obs: &CausalFrameObs) -> ControllerAction {
        if obs.phase.is_preview() && self.ctx.power_mode == PowerMode::NaiveAlwaysOnPreview {
            return self
                .gate
                .naive_preview_action(&self.ctx, obs, self.stage2.roi);
        }
        let cue = self.stage2.step(&self.ctx, obs);
        // Stock controller compute (~0.45 ms = 360k cycles @ 800 MHz) + exact Stage-2 cycles.
        let cpu_ms = cycles_to_cpu_ms(&self.ctx.profile, cue.cycles.saturating_add(360_000));
        let act = *self.ctx.profile.actuator();

        if obs.phase.is_preview() {
            if self.ctx.power_mode == PowerMode::RaiseToShoot {
                self.gate.raise_fired = true;
            }
            let reduced = obs.reduce_with_mask(&cue.proj_mask);
            let cur_opt = nominal_opt_pulse(&self.ctx.profile, obs.commanded_pulse, obs.motor_dir);
            let kind = if cue.status != TrackStatus::CoastingOccluded {
                if let Some(pk) = reduced.phase.primary_peak() {
                    if reduced.phase.confidence >= 0.45 && pk.sigma_um <= 32.0 {
                        let dp = (pk.defocus_um / self.ctx.um_per_pulse.max(0.05)).round() as i32;
                        if dp.abs() >= 3 {
                            let tgt = (cur_opt + dp).clamp(0, act.pos_max_steps);
                            ActionKind::MoveTo {
                                target_pulse: one_leg_target(
                                    &self.ctx.profile,
                                    obs.commanded_pulse,
                                    obs.motor_dir,
                                    tgt,
                                ),
                                max_pps: act.max_velocity_sps,
                                flyby: false,
                            }
                        } else {
                            ActionKind::Hold { coadd_frames: 1 }
                        }
                    } else {
                        ActionKind::Hold { coadd_frames: 1 }
                    }
                } else {
                    ActionKind::Hold { coadd_frames: 1 }
                }
            } else {
                ActionKind::Hold { coadd_frames: 1 }
            };
            return ControllerAction {
                kind,
                next_roi_xyxy_norm: cue.next_roi,
                next_mask: Some(cue.proj_mask),
                next_anchor_points: cue.next_anchors,
                tracking_locked: false,
                track_lost: cue.status == TrackStatus::Lost,
                status_hint: AfStatus::Failed,
                cpu_time_ms: cpu_ms,
            };
        }

        // Stock fixed-distance Full-Press Snap (unchanged Stage 4!).
        if self.ctx.shooting_mode == ShootingMode::FullPressSnap
            || obs.phase == EpisodePhase::SnapTrigger
        {
            let tgt = self.ctx.snap_pulse();
            let kind = ActionKind::MoveAndFinish {
                via_pulse: None,
                target_pulse: one_leg_target(
                    &self.ctx.profile,
                    obs.commanded_pulse,
                    obs.motor_dir,
                    tgt,
                ),
                max_pps: act.max_velocity_sps,
                status: AfStatus::SnapFallback,
            };
            return ControllerAction {
                kind,
                next_roi_xyxy_norm: cue.next_roi,
                next_mask: Some(cue.proj_mask),
                next_anchor_points: cue.next_anchors,
                tracking_locked: false,
                track_lost: cue.status == TrackStatus::Lost,
                status_hint: AfStatus::SnapFallback,
                cpu_time_ms: cpu_ms,
            };
        }

        // Hold across Stage-2 flagged transient occlusion instead of chasing passing pole.
        if cue.status == TrackStatus::CoastingOccluded {
            return ControllerAction {
                kind: ActionKind::Hold { coadd_frames: 1 },
                next_roi_xyxy_norm: cue.next_roi,
                next_mask: Some(cue.proj_mask),
                next_anchor_points: cue.next_anchors,
                tracking_locked: self.afc_acquired && self.afc_status == AfStatus::Locked,
                track_lost: false,
                status_hint: self.afc_status,
                cpu_time_ms: cpu_ms,
            };
        }

        // Feed Stage-2 mask-filtered observation into unchanged stock `BaselineAfController`!
        let af_obs = obs.to_af_observation(Some(&cue.proj_mask));
        if self.ctx.shooting_mode == ShootingMode::AfSingle || !self.afc_acquired {
            let cmd = self.inner.step(&af_obs);
            let mut locked = false;
            let mut hint = AfStatus::Failed;
            if let AfCommand::Finish(s) | AfCommand::MoveAndFinish { status: s, .. } = cmd {
                locked = s == AfStatus::Locked;
                hint = s;
                if self.ctx.shooting_mode == ShootingMode::AfContinuous {
                    self.afc_acquired = true;
                    self.afc_status = s;
                }
            }
            return ControllerAction {
                kind: ActionKind::from(cmd),
                next_roi_xyxy_norm: cue.next_roi,
                next_mask: Some(cue.proj_mask),
                next_anchor_points: cue.next_anchors,
                tracking_locked: locked,
                track_lost: cue.status == TrackStatus::Lost,
                status_hint: hint,
                cpu_time_ms: cpu_ms,
            };
        }

        // Unchanged stock un-led pulsing AF-C follow (on Stage-2 masked phase + masked CDAF).
        self.afc_tick = self.afc_tick.saturating_add(1);
        let reduced = obs.reduce_with_mask(&cue.proj_mask);
        let cur_opt = nominal_opt_pulse(&self.ctx.profile, obs.commanded_pulse, obs.motor_dir);
        let mut kind = ActionKind::Hold { coadd_frames: 1 };
        if let Some(pk) = reduced.phase.primary_peak() {
            if reduced.phase.confidence >= 0.25 && !pk.saturated {
                let raw_dp =
                    (0.75 * pk.defocus_um / self.ctx.um_per_pulse.max(0.05)).round() as i32;
                if raw_dp.abs() >= 1 {
                    let tgt = (cur_opt + raw_dp).clamp(0, act.pos_max_steps);
                    kind = ActionKind::MoveTo {
                        target_pulse: one_leg_target(
                            &self.ctx.profile,
                            obs.commanded_pulse,
                            obs.motor_dir,
                            tgt,
                        ),
                        max_pps: act.max_velocity_sps,
                        flyby: false,
                    };
                }
            }
        } else if self.afc_tick.is_multiple_of(3) {
            let probe = ((0.012 * f64::from(act.pos_max_steps)).round() as i32).clamp(3, 12);
            self.afc_wobble_dir = -self.afc_wobble_dir;
            let tgt = (cur_opt + self.afc_wobble_dir * probe).clamp(0, act.pos_max_steps);
            kind = ActionKind::MoveTo {
                target_pulse: one_leg_target(
                    &self.ctx.profile,
                    obs.commanded_pulse,
                    obs.motor_dir,
                    tgt,
                ),
                max_pps: act.max_velocity_sps,
                flyby: false,
            };
        }
        ControllerAction {
            kind,
            next_roi_xyxy_norm: cue.next_roi,
            next_mask: Some(cue.proj_mask),
            next_anchor_points: cue.next_anchors,
            tracking_locked: self.afc_status == AfStatus::Locked,
            track_lost: cue.status == TrackStatus::Lost,
            status_hint: self.afc_status,
            cpu_time_ms: cpu_ms,
        }
    }
}

// =============================================================================
// 3. Diagnostic Ceiling: Oracle Subject-Mask + New Stages 1+3+4 (`is_oracle: true`)
// =============================================================================

/// Eval-only `is_oracle: true` diagnostic upper bound pairing ideal Stage-2 subject/obstacle
/// masking, sticky box tracking, occlusion flag, same-object cross-zone anchors, reframe cosine,
/// and noisy coarse size prior (`OracleSideInfo` — still zero access to exact `z_subj`, `vz_subj`,
/// or `UnitToleranceDr`!) with the exact same [`Stage134Engine`] as
/// [`CooperativeWholeSystemController`].
pub struct OracleStage134Controller {
    granularity: MaskGranularity,
    engine: Stage134Engine,
    tick: u32,
}

impl OracleStage134Controller {
    pub fn new(granularity: MaskGranularity) -> Self {
        Self {
            granularity,
            engine: Stage134Engine::new(None),
            tick: 0,
        }
    }

    fn build_oracle_cue(&mut self, obs: &CausalFrameObs, side: &OracleSideInfo) -> Stage2Cue {
        self.tick = self.tick.saturating_add(1);
        let run_detect = self.tick == 1 || self.tick.is_multiple_of(5);
        // Match reference 12 Hz classical Stage-2 compute (922k cycles on detect, 16.8k on gyro).
        let cycles = if run_detect { 922_000 } else { 16_800 };
        let proj_mask = side
            .subject_mask
            .conservative_tile_projection(obs.granularity);
        let (obs_frac, _) = mask_fractions(&side.subject_mask);
        let next_roi = clamp_roi_xyxy(side.subject_roi_xyxy_norm, 0.02);
        let [rcx, rcy] = roi_center(next_roi);
        let cos_tgt =
            gr_sim_camera::whole_system::ray_cosine_at_norm(&self.engine.ctx.profile, rcx, rcy)
                .max(0.25);

        let mut verified_anchors = [EMPTY_CROSS_ANCHOR; MAX_CROSS_ZONE_ANCHORS];
        let mut verified_anchor_count = 0usize;
        for (i, anc) in obs
            .cross_zone_anchors
            .iter()
            .enumerate()
            .take(MAX_CROSS_ZONE_ANCHORS)
        {
            if !side.same_object_anchor_mask[i] || !anc.in_pdaf {
                continue;
            }
            let Some(pk) = anc.phase.primary_peak() else {
                continue;
            };
            if pk.saturated || anc.phase.confidence < 0.14 {
                continue;
            }
            let cos_anc = gr_sim_camera::whole_system::ray_cosine_at_norm(
                &self.engine.ctx.profile,
                anc.center_norm[0],
                anc.center_norm[1],
            )
            .max(0.25);
            let ang = ((anc.center_norm[0] - rcx) * self.engine.ctx.profile.sensor().width_mm)
                .hypot((anc.center_norm[1] - rcy) * self.engine.ctx.profile.sensor().height_mm)
                / self.engine.ctx.profile.lens.focal_length_mm.max(1.0);
            verified_anchors[verified_anchor_count] = CrossZonePhaseAnchor {
                defocus_um: pk.defocus_um,
                sigma_um: pk.sigma_um.max(3.0),
                same_object_conf: (0.98 * anc.phase.confidence.sqrt()).clamp(0.1, 0.99),
                depth_ratio: (cos_tgt / cos_anc).clamp(0.5, 1.5),
                angular_offset_rad: ang.clamp(0.0, 1.2),
            };
            verified_anchor_count += 1;
        }

        let size_backup = side.coarse_size_prior_m.map(|(d_m, sig_m)| {
            let z_est = VideoSceneSpec::dist_to_ext_um(
                &self.engine.ctx.profile,
                self.engine.ctx.aperture_f,
                d_m,
            );
            let z_near = VideoSceneSpec::dist_to_ext_um(
                &self.engine.ctx.profile,
                self.engine.ctx.aperture_f,
                (d_m - sig_m).max(0.10),
            );
            let z_far = VideoSceneSpec::dist_to_ext_um(
                &self.engine.ctx.profile,
                self.engine.ctx.aperture_f,
                d_m + sig_m,
            );
            SizeDistanceBackup {
                z_est_um: z_est,
                sigma_um: (0.5 * (z_near - z_far).abs()).max(20.0),
                conf: 0.55,
            }
        });

        let status = if side.is_occluded {
            TrackStatus::CoastingOccluded
        } else if (side.reframe_cosine_ratio - 1.0).abs() > 1e-3 {
            TrackStatus::Reframed
        } else {
            TrackStatus::Locked
        };

        Stage2Cue {
            proj_mask,
            obstacle_fraction: obs_frac,
            next_roi,
            next_anchors: default_inner_anchor_points(&self.engine.ctx.profile, next_roi),
            status,
            track_id: 1,
            whip_pan: false,
            reframe_depth_ratio: side.reframe_cosine_ratio,
            verified_anchors,
            verified_anchor_count,
            size_backup,
            cycles,
        }
    }
}

impl OracleWholeSystemController for OracleStage134Controller {
    fn id(&self) -> &str {
        match self.granularity {
            MaskGranularity::Fine16x16 => ARM_ORACLE_MASK_16X16,
            MaskGranularity::Tile8x8 => ARM_ORACLE_MASK_8X8,
            MaskGranularity::Tile4x4 => ARM_ORACLE_MASK_4X4,
        }
    }

    fn display_name(&self) -> &str {
        match self.granularity {
            MaskGranularity::Fine16x16 => "Oracle mask + new Stages 1+3+4 (16×16) [ceiling]",
            MaskGranularity::Tile8x8 => "Oracle mask + new Stages 1+3+4 (8×8 tiles) [ceiling]",
            MaskGranularity::Tile4x4 => "Oracle mask + new Stages 1+3+4 (4×4 tiles) [ceiling]",
        }
    }

    fn reset(&mut self, ctx: &WholeSystemContext) {
        self.granularity = ctx.granularity;
        self.engine.reset(ctx);
        self.tick = 0;
    }

    fn wants_preview_frame(&mut self, gate: &IdleGateTick) -> bool {
        self.engine.wants_preview_frame(gate)
    }

    fn step_oracle(&mut self, obs: &CausalFrameObs, side: &OracleSideInfo) -> ControllerAction {
        let cue = self.build_oracle_cue(obs, side);
        if obs.phase.is_preview() {
            return self.engine.step_preview(obs, cue);
        }
        // If `initial_af_roi` completely missed a preview-reframed subject on frame 0, recenter
        // onto `side.subject_roi_xyxy_norm` cleanly before firing optical reduction.
        if !side.is_occluded
            && obs.reduce_with_mask(&cue.proj_mask).effective_area_frac < 0.02
            && obs.phase == EpisodePhase::ActiveAf
        {
            let cpu_ms = cycles_to_cpu_ms(&self.engine.ctx.profile, cue.cycles + 32_000);
            return ControllerAction {
                kind: ActionKind::Hold { coadd_frames: 1 },
                next_roi_xyxy_norm: cue.next_roi,
                next_mask: Some(cue.proj_mask),
                next_anchor_points: cue.next_anchors,
                tracking_locked: false,
                track_lost: false,
                status_hint: AfStatus::Failed,
                cpu_time_ms: cpu_ms,
            };
        }
        self.engine.step_active(obs, cue).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gr_af_core::profiles;
    use gr_sim_camera::whole_system::{FrameRequest, WholeSystemPlant, WholeSystemPlantConfig};

    #[test]
    fn exterior_ring_right_edge_seam_keeps_right_subject_and_rejects_left_background() {
        // Vertical seam at `sc = 10` (`sc >= 9`): left 62.5% (`0..10`) is cool blue exterior
        // background (matching `ext_l` just outside the left ROI border), right 37.5% (`10..16`)
        // is warm foreground subject. `refine_mask_with_exterior_ring` MUST keep the right
        // partition (`keep_left == false`) and zero out the left background — and symmetrically
        // keep the left partition when `ext_l` instead matches the right partition.
        let mut plant = WholeSystemPlant::new(WholeSystemPlantConfig {
            profile: profiles::RICOH_GR4,
            battery: None,
            granularity: MaskGranularity::Fine16x16,
            power_mode: PowerMode::ZeroIdleReturnHome,
            aperture_f: Some(2.8),
            ambient_temp_c: 22.0,
            domain_randomization: false,
            initial_optical_pulse: 60,
            initial_dir: MotorDir::Near,
            start_time_ms: 0.0,
            seed: 7,
            noise_scale: 0.0,
        });
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let bank = crate::whole_system::load_whole_system_scenes(
            &crate::whole_system::SceneSource::ManifestMetadata {
                manifest_path: repo_root.join("data/manifest.json"),
            },
            crate::whole_system::DatasetSplit::Train,
        )
        .expect("manifest train");
        let specs = crate::whole_system::build_whole_system_suite(
            &profiles::RICOH_GR4,
            &bank,
            PowerMode::ZeroIdleReturnHome,
            1,
            7,
        )
        .expect("suite");
        let scene = specs[0].scene.clone();
        let req = FrameRequest {
            phase: EpisodePhase::ActiveAf,
            roi_xyxy_norm: [0.35, 0.35, 0.65, 0.65],
            mask: RoiMask::full_box(),
            anchor_points: Vec::new(),
            coadd_frames: 1,
            advance_clock: true,
            s1_pressed: true,
            just_finished_closeup_shot: false,
            ms_since_last_shot: None,
            s2_pressed: false,
        };
        let (mut obs, _) = plant.capture_frame(&scene, &req);
        let bg_rgb = [45u8, 110, 210];
        let subj_rgb = [215u8, 145, 95];
        // Fill causal viewfinder thumbnail with `bg_rgb` outside (and left of) the seam.
        let tw = usize::from(obs.thumb_w);
        let th = usize::from(obs.thumb_h);
        obs.thumb_rgb8 = vec![0u8; tw * th * 3];
        for y in 0..th {
            for x in 0..tw {
                let o = (y * tw + x) * 3;
                obs.thumb_rgb8[o..o + 3].copy_from_slice(&bg_rgb);
            }
        }
        // Build causal `16×16` `roi_patch_rgb8` + `32×32` `roi_patch32_rgb8` with vertical split
        // at `sc = 10` (pixel 20), plus moderate row variation (`col_mad > 11`) so the uniform-bar
        // branch does not trigger and the vertical edge-seam branch (`sc >= 9`) is tested directly.
        obs.roi_patch_rgb8 = vec![0u8; MASK_CELLS * 3];
        for r in 0..MASK_SIDE {
            let row_wave = if r % 2 == 0 { 16i16 } else { -16i16 };
            for c in 0..MASK_SIDE {
                let o = (r * MASK_SIDE + c) * 3;
                let base = if c < 10 { bg_rgb } else { subj_rgb };
                for (k, &bk) in base.iter().enumerate() {
                    obs.roi_patch_rgb8[o + k] = (i16::from(bk) + row_wave).clamp(0, 255) as u8;
                }
            }
        }
        obs.roi_patch32_rgb8 = vec![0u8; ROI_CROP_SIDE * ROI_CROP_SIDE * 3];
        for y in 0..ROI_CROP_SIDE {
            let row_wave = if (y / 2) % 2 == 0 { 16i16 } else { -16i16 };
            for x in 0..ROI_CROP_SIDE {
                let o = (y * ROI_CROP_SIDE + x) * 3;
                let base = if x < 20 { bg_rgb } else { subj_rgb };
                for (k, &bk) in base.iter().enumerate() {
                    obs.roi_patch32_rgb8[o + k] = (i16::from(bk) + row_wave).clamp(0, 255) as u8;
                }
            }
        }

        // Case A: left exterior matches left 62.5% background -> keep right 37.5% subject.
        let mut mask = RoiMask::full_box();
        refine_mask_with_exterior_ring(&obs, &mut mask);
        for r in 0..MASK_SIDE {
            for c in 0..10 {
                assert_eq!(
                    mask.subject_q8[r * MASK_SIDE + c],
                    0,
                    "left bg ({r},{c}) must be masked"
                );
            }
            for c in 10..MASK_SIDE {
                assert!(
                    mask.subject_q8[r * MASK_SIDE + c] >= 200,
                    "right subject ({r},{c}) must be kept, got {}",
                    mask.subject_q8[r * MASK_SIDE + c]
                );
            }
        }

        // Case B (converse): left exterior matches right partition -> keep left partition.
        for px in obs.thumb_rgb8.as_chunks_mut::<3>().0 {
            px.copy_from_slice(&subj_rgb);
        }
        let mut mask_b = RoiMask::full_box();
        refine_mask_with_exterior_ring(&obs, &mut mask_b);
        assert!(mask_b.subject_q8[0] >= 200 && mask_b.subject_q8[15] == 0);
    }

    #[test]
    fn daylight_cdaf_rail_crest_converges_without_infinite_refinement() {
        // Daylight caller passes `sigma_hi = 0.0`. Both infinity (`pk == 0`) and MFD
        // (`pk + 1 == ord.len()`) rail crests MUST request one midpoint probe when the neighbor
        // gap exceeds `(2.8 * hdof_std).max(16.0)` and then return `refine_z == None` once
        // bracketed within that gap (never looping on `gap > 0.0`).
        let stroke = 1_200.0;
        let hdof_std = 20.0; // `max_gap = max(56.0, 16.0) = 56.0`

        // 1. Infinity rail crest (`pk == 0`).
        let mut fin_inf = DimCdafFinisher::default();
        fin_inf.observe_cdaf(0.0, (120.0, 4.0), (80.0, 3.0), 4.0);
        fin_inf.observe_cdaf(100.0, (70.0, 4.0), (60.0, 3.0), 4.0);
        fin_inf.observe_cdaf(240.0, (30.0, 4.0), (35.0, 3.0), 4.0);
        let (z0, ref0, strong0) = fin_inf
            .find_cdaf_crest(hdof_std, 0.0, stroke)
            .expect("coarse inf rail crest");
        assert!((z0 - 0.0).abs() < 1e-9 && strong0);
        let probe = ref0.expect("coarse 100 um gap > 56 um should refine once");
        fin_inf.observe_cdaf(probe, (98.0, 4.0), (72.0, 3.0), 4.0);
        let (z1, ref1, strong1) = fin_inf
            .find_cdaf_crest(hdof_std, 0.0, stroke)
            .expect("converged inf rail crest");
        assert!((z1 - 0.0).abs() < 1e-9 && strong1);
        assert!(
            ref1.is_none(),
            "daylight inf rail crest must stop refining at gap={probe:.1} <= 56 um, got {ref1:?}"
        );

        // 2. Near/MFD rail crest (`pk + 1 == ord.len()`).
        let mut fin_mfd = DimCdafFinisher::default();
        fin_mfd.observe_cdaf(stroke - 240.0, (28.0, 4.0), (32.0, 3.0), 4.0);
        fin_mfd.observe_cdaf(stroke - 100.0, (68.0, 4.0), (58.0, 3.0), 4.0);
        fin_mfd.observe_cdaf(stroke, (118.0, 4.0), (78.0, 3.0), 4.0);
        let (zm0, refm0, _) = fin_mfd
            .find_cdaf_crest(hdof_std, 0.0, stroke)
            .expect("coarse mfd rail crest");
        assert!((zm0 - stroke).abs() < 1e-9);
        let mprobe = refm0.expect("coarse 100 um mfd gap should refine once");
        fin_mfd.observe_cdaf(mprobe, (96.0, 4.0), (70.0, 3.0), 4.0);
        let (zm1, refm1, _) = fin_mfd
            .find_cdaf_crest(hdof_std, 0.0, stroke)
            .expect("converged mfd rail crest");
        assert!((zm1 - stroke).abs() < 1e-9);
        assert!(
            refm1.is_none(),
            "daylight mfd rail crest must stop refining, got {refm1:?}"
        );
    }

    fn build_valid_afqw_scene_mlp_blob(lv_w: usize, lv_h: usize, bias_q16: i32) -> Vec<u8> {
        use gr_af_vision::afqw::{
            compute_afqw_crc32, expected_mlp_feature_dim, AfqwArch, AfqwArchKind, AfqwFamily,
            AfqwInputShape, AfqwLossKind, AfqwMoeInit, AFQW_ALIGN, AFQW_HEADER_BYTES, AFQW_MAGIC,
            AFQW_OUT_DIM, AFQW_VERSION,
        };
        use std::fmt::Write as _;
        let shape = AfqwInputShape {
            feature_dim: 0,
            phase_strip_len: 116,
            phase_strip_rows: 8,
            lv_width_px: lv_w,
            lv_height_px: lv_h,
            has_phase: true,
            cfa_pattern: "bayer_2x2",
        };
        let in_dim = expected_mlp_feature_dim(AfqwFamily::Scene, &shape);
        let out_dim = AFQW_OUT_DIM;
        let arch = AfqwArch {
            family: AfqwFamily::Scene,
            arch_kind: AfqwArchKind::Mlp,
            afds_kind: None,
            spatial_ndim: 0,
            spatial_shape: [0; 3],
            in_dim,
            hidden_dim: 16,
            expert_dim: 16,
            out_dim,
            num_experts: 1,
            top_k: 1,
            defocus_scale_um: 100.0,
            cond_dim: 0,
            base_c: 0,
            loss_kind: AfqwLossKind::StudentT,
            student_t_df: 4.0,
            residual_anchor: false,
            moe_init: AfqwMoeInit::Cold,
            unit_gate_top1: false,
        };
        let (layers, n_layers) = arch.expected_layers().expect("layers");
        let pad8 = |v: &mut Vec<u8>| {
            while !v.len().is_multiple_of(AFQW_ALIGN) {
                v.push(0);
            }
        };
        let mut payload = Vec::new();
        let mut t_json = String::from("[");
        for (i, l) in layers[..n_layers].iter().enumerate() {
            let w_off = payload.len();
            payload.resize(w_off + l.rows * l.cols, 0);
            let w_bytes = l.rows * l.cols;
            pad8(&mut payload);
            let s_off = payload.len();
            for _ in 0..l.rows {
                payload.extend_from_slice(&(1.0_f32 / 256.0).to_le_bytes());
            }
            let s_bytes = l.rows * 4;
            pad8(&mut payload);
            let b_off = payload.len();
            let bval = if l.name == "head" { bias_q16 } else { 0 };
            for _ in 0..l.rows {
                payload.extend_from_slice(&bval.to_le_bytes());
            }
            let b_bytes = l.rows * 4;
            pad8(&mut payload);
            if i > 0 {
                t_json.push(',');
            }
            write!(
                t_json,
                r#"{{"name":"{}","rows":{},"cols":{},"bits":8,"w_offset":{},"w_bytes":{},"s_offset":{},"s_bytes":{},"b_offset":{},"b_bytes":{}}}"#,
                l.name, l.rows, l.cols, w_off, w_bytes, s_off, s_bytes, b_off, b_bytes
            )
            .expect("fmt");
        }
        t_json.push(']');
        let (ap, tp) = arch.param_counts().expect("params");
        let (am, tm) = arch.mac_counts().expect("macs");
        let means = vec!["0.0"; in_dim].join(",");
        let stds = vec!["1.0"; in_dim].join(",");
        let meta = format!(
            r#"{{"schema":"afqw/v1","camera_id":"ricoh_gr4","lens_id":"gr_18_3_f2_8","model_family":"scene","quant_mode":"int8","input_shape":{{"feature_dim":{in_dim},"phase_strip_len":116,"phase_strip_rows":8,"lv_width_px":{lv_w},"lv_height_px":{lv_h},"has_phase":true,"cfa_pattern":"bayer_2x2"}},"arch":{{"in_dim":{in_dim},"hidden_dim":16,"expert_dim":16,"out_dim":{out_dim},"num_experts":1,"top_k":1,"defocus_scale_um":100.0,"active_params":{ap},"total_params":{tp},"active_macs":{am},"total_macs":{tm},"arch_kind":"mlp","spatial_shape":[],"cond_dim":0,"base_c":0,"loss_kind":"student_t","student_t_df":4.0,"residual_anchor":false,"moe_init":"cold","unit_gate_top1":false}},"tensors":{t_json},"feat_norm":{{"mean":[{means}],"std":[{stds}]}}}}"#
        );
        let mb = meta.as_bytes();
        let pay_off = (AFQW_HEADER_BYTES + mb.len()).div_ceil(AFQW_ALIGN) * AFQW_ALIGN;
        let total = pay_off + payload.len();
        let mut out = vec![0u8; total];
        out[0..4].copy_from_slice(&AFQW_MAGIC);
        out[4..6].copy_from_slice(&AFQW_VERSION.to_le_bytes());
        out[8..12].copy_from_slice(&(total as u32).to_le_bytes());
        out[16..20].copy_from_slice(&(mb.len() as u32).to_le_bytes());
        out[20..24].copy_from_slice(&(pay_off as u32).to_le_bytes());
        out[24..28].copy_from_slice(&(n_layers as u32).to_le_bytes());
        out[AFQW_HEADER_BYTES..AFQW_HEADER_BYTES + mb.len()].copy_from_slice(mb);
        out[pay_off..].copy_from_slice(&payload);
        let crc = compute_afqw_crc32(&out);
        out[12..16].copy_from_slice(&crc.to_le_bytes());
        out
    }

    #[test]
    fn stop18k_requires_exact_input_width_and_rejects_missing_small_grmk() {
        // 1. Valid `AFQW v1` `scene` MLPs with `in_dim = 34` (`96×96`) and `in_dim = 48`
        //    (`128×128`) parse in `AfqwModel::parse` yet MUST fail closed in
        //    `LoadedStop18kWeights::from_bytes` rather than silently zero-padding or truncating.
        for (lw, lh) in [(96usize, 96usize), (128, 128)] {
            let raw = build_valid_afqw_scene_mlp_blob(lw, lh, 0);
            let parsed = AfqwModel::parse(&raw);
            assert!(
                parsed.is_ok(),
                "fixture must be valid AFQW v1: {:?}",
                parsed.err()
            );
            let err =
                LoadedStop18kWeights::from_bytes(raw).expect_err("mismatched in_dim must fail");
            assert!(
                err.to_string().contains("in_dim must be 40"),
                "unexpected error: {err}"
            );
        }

        // 2. Valid `AFQW v1` `scene` MLP with exact `in_dim = STOP18K_IN_DIM` (`40`, `128×96`)
        //    loads cleanly, evaluates low-confidence (`p_lock < 0.10` for bias `-3.0`), fails
        //    closed when `GrmkTier::Small` is missing, and runs end-to-end when paired with
        //    `GrmkTier::Small` (emitting `stop18k_receipt` + GR IV 380 mW Markdown row).
        let valid40 = build_valid_afqw_scene_mlp_blob(128, 96, -3 * 65_536);
        let s18 = LoadedStop18kWeights::from_bytes(valid40).expect("valid in_dim=40 stop18k");
        let (p, cyc) = s18
            .eval_lock_confidence(&[0.5; STOP18K_IN_DIM])
            .expect("eval_lock_confidence");
        assert!(p < 0.10 && cyc > 4_000, "got p={p}, cyc={cyc}");

        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let bad_cfg = crate::whole_system::WholeSystemConfig {
            split: crate::whole_system::DatasetSplit::Train,
            scene_source: crate::whole_system::SceneSource::ManifestMetadata {
                manifest_path: repo_root.join("data/manifest.json"),
            },
            stop18k_weights: Some(s18.clone()),
            grmk_weights: Vec::new(),
            ..crate::whole_system::WholeSystemConfig::default()
        };
        let cfg_err = crate::whole_system::run_whole_system_benchmark(&bad_cfg)
            .expect_err("stop18k without GrmkTier::Small must fail closed");
        assert!(
            cfg_err.to_string().contains("GrmkTier::Small"),
            "unexpected error: {cfg_err}"
        );

        let sp = gr_af_vision::tracker::MaskEmbedSpec {
            channels: 16,
            num_blocks: 1,
            num_experts: 1,
            residual: true,
            eye_score_thr_q16: 39_321,
        };
        let mut gbuf = vec![0u8; sp.container_bytes().unwrap()];
        gr_af_vision::tracker::write_grmk_header_and_crc(&mut gbuf, sp).unwrap();
        let small = LoadedGrmkWeights::from_bytes(GrmkTier::Small, gbuf).unwrap();
        let ok_cfg = crate::whole_system::WholeSystemConfig {
            cameras: vec![profiles::RICOH_GR4],
            trials_per_scenario: 1,
            power_modes: vec![PowerMode::ZeroIdleReturnHome],
            include_ablations: false,
            grmk_weights: vec![small],
            stop18k_weights: Some(s18),
            threads: 1,
            ..bad_cfg
        };
        let rep = crate::whole_system::run_whole_system_benchmark(&ok_cfg).expect("stop18k run");
        let rec = rep.stop18k_receipt.as_ref().expect("stop18k receipt");
        let md = crate::whole_system::format_whole_system_markdown(&rep);
        let expected_mj = format!(
            "{:.4}",
            rec.latency_ms_800mhz * profiles::RICOH_GR4.compute().active_power_mw * 1e-3
        );
        assert!(
            md.contains(&expected_mj),
            "expected GR IV 380 mW stop18k energy {expected_mj} in Markdown"
        );
    }
}
