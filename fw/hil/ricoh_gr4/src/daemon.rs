#![forbid(unsafe_code)]

//! `af-camd` — Ricoh GR IV Core 3 Linux zero-flash RAM daemon service.
//!
//! Supports both:
//! - **Stage A (`Tier 1`)**: Zero-flash RAM-resident service over USB-C CDC-ACM
//!   (`/dev/ttyGS0`) or 5 GHz 11ax stream, implementing lock-free double-buffered
//!   `< 50 ms` `GR4N v1` quantized NEON model + `TuneVector` hot-swap (full IEEE
//!   CRC-32 + `Gr4nModel::parse` validation before atomic active-slot flip; corrupt
//!   or malformed blobs are rejected with zero disruption to the live slot) and
//!   real Cortex-A7 NEON `GR4N v1` inference benchmarking with bit-exact
//!   `output_crc32` parity across `x86_64` and `armv7-unknown-linux-musleabihf` / `gnueabihf`.
//! - **Stage B (`Tier 2`)**: Adds `af_hil_mbox_v1` (`0x50AC_0200..0x50AC_1000`, `3,584 B`)
//!   `A7RTOS` shared-RAM mailbox bridge for hardware-guarded `[-160, +400]` pulse stepping
//!   (`60..=2,500 pps` warm / `60..=1,500 pps` at `T <= 5.0 C`), zero-copy 8-slot `ZafWaveData`
//!   raw `u16` strip + `736x512` `Small YCC` descriptor + `288 B` CRC32-framed `gr4_af_trace_v1`
//!   (`"GR4T"`) capture, per-trial `Stock`/`Candidate` A/B switching, and `500 ms` device-side
//!   heartbeat watchdog auto-revert to Stock.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use gr_af_hil::{
    BenchReceipt, BenchRequest, BodyTolerance, CameraHilProfile, CapabilityFlags, ControllerSlot,
    DeviceCaps, DeviceHealth, HotSwapPayload, HotSwapReceipt, HotSwapSlot, LiveSnapshot,
    LiveViewObs, PhaseStripObs, RawStillAnchor, SafetyViolationKind, SimTransport, StepReceipt,
    TetherError, TetherTier, TetherTransport, TrialOutcome, TrialRequest, TuneVector,
};
use gr_af_vision::gr4_neon::container::{
    Gr4nBuilder, Gr4nBuilderConfig, Gr4nModel, LayerDesc, ModelSlot, OpKind, ParamBlob,
    PrecisionTag, TensorDtype, TENSOR_FLAG_INPUT, TENSOR_FLAG_OUTPUT,
};
use gr_af_vision::gr4_neon::ops::Activation;
use gr_af_vision::gr4_neon::{AlignedVec, Requant32};

use crate::mailbox::{
    CaveStatus, Gr4Mailbox, MailboxHeader, GR4_DEFAULT_HB_TIMEOUT_MS, GR4_MAX_HB_TIMEOUT_MS,
    PDAF_SLOT_PAIRS,
};
use crate::manifest::GR4_ARCH_TIMER_HZ;
use crate::tier0::{gr4_tier0_capability_flags, Tier0StockBridge};

/// Pluggable shared-RAM `af_hil_mbox_v1` (`0x50AC_0200`) driver bridging Core 3 `af-camd`
/// to `A7RTOS` `CAVE_B` (`0x5300_0D50`) — backed either by `/dev/mem` shared-page mmap on
/// hardware or by a live Unicorn ARM32 Cortex-A7 `A7RTOS` harness in verification.
pub trait StageBMailboxDriver {
    /// Flushes `mb` to `0x50AC_0200`, triggers one `A7RTOS` `CAVE_B` tick, and reads back `mb`.
    fn tick_mailbox(&mut self, mb: &mut Gr4Mailbox) -> Result<u32, TetherError>;

    /// Refreshes `mb` from live shared `0x50AC_0200` SRAM without issuing a new command
    /// (so `health()` observes the latest `A7RTOS` `now_ms`, temperature, battery, and slot).
    fn sync_mailbox(&mut self, _mb: &mut Gr4Mailbox) -> Result<(), TetherError> {
        Ok(())
    }

    /// Optionally reads the center `16x16` (`256 B`) luma patch from the `Small YCC` UYVY
    /// frame advertised in `ycc_desc` (`magic="GR4F"`, `pa`, `w|h<<16`, `byte_len`).
    fn read_ycc_luma_patch(&mut self, _ycc_desc: &[u8; 32]) -> Result<Vec<u8>, TetherError> {
        Ok(Vec::new())
    }
}

/// Extracts a center `16x16` (`256 B`, row-major `Y` in `0..=255`) luma patch from a packed
/// `UYVY 4:2:2` (`2 B/pixel`, luma at odd byte offsets `2*i + 1`) `Small YCC` frame.
pub fn extract_uyvy_center_luma_patch(
    uyvy: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<u8>, TetherError> {
    if width < 16 || height < 16 {
        return Err(TetherError::InvalidArgument(format!(
            "Small YCC UYVY frame {width}x{height} smaller than 16x16 center patch"
        )));
    }
    let need = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(2))
        .ok_or_else(|| TetherError::InvalidArgument("Small YCC UYVY size overflow".into()))?;
    if uyvy.len() < need {
        return Err(TetherError::InvalidArgument(format!(
            "Small YCC UYVY truncated: {} B < {need} B for {width}x{height}",
            uyvy.len()
        )));
    }
    let x0 = ((width - 16) / 2) as usize;
    let y0 = ((height - 16) / 2) as usize;
    let w = width as usize;
    let mut patch = Vec::with_capacity(256);
    for dy in 0..16usize {
        let row = (y0 + dy) * w;
        for dx in 0..16usize {
            patch.push(uyvy[2 * (row + x0 + dx) + 1]);
        }
    }
    Ok(patch)
}

/// One slot of the lock-free double-buffered in-RAM `GR4N v1` model store.
struct ModelSlotBuf {
    bytes: AlignedVec,
    arena: AlignedVec,
    crc32: u32,
    generation: u32,
}

impl ModelSlotBuf {
    fn empty() -> Self {
        Self {
            bytes: AlignedVec::zeroed(0),
            arena: AlignedVec::zeroed(0),
            crc32: 0,
            generation: 0,
        }
    }
}

/// Double-buffered RAM-only `GR4N v1` store (stage into `1 - active`, validate
/// CRC-32 + full `Gr4nModel::parse`, then publish via `Release` atomic store).
pub struct DoubleBufferedGr4nStore {
    slots: [ModelSlotBuf; 2],
    active: AtomicUsize,
    next_gen: u32,
}

impl Default for DoubleBufferedGr4nStore {
    fn default() -> Self {
        Self::new()
    }
}

impl DoubleBufferedGr4nStore {
    pub fn new() -> Self {
        Self {
            slots: [ModelSlotBuf::empty(), ModelSlotBuf::empty()],
            active: AtomicUsize::new(0),
            next_gen: 0,
        }
    }

    pub fn active_generation(&self) -> u32 {
        let idx = self.active.load(Ordering::Acquire) & 1;
        self.slots[idx].generation
    }

    pub fn active_crc32(&self) -> u32 {
        let idx = self.active.load(Ordering::Acquire) & 1;
        self.slots[idx].crc32
    }

    pub fn active_len(&self) -> usize {
        let idx = self.active.load(Ordering::Acquire) & 1;
        self.slots[idx].bytes.len()
    }

    /// Validates and atomically hot-swaps a `GR4N v1` model into the standby RAM slot.
    /// On any CRC-32 or container schema failure, the previously active slot stays
    /// completely untouched and `Err` is returned (`0` flash writes).
    pub fn stage_and_flip(
        &mut self,
        payload: &[u8],
        expected_crc32: u32,
    ) -> Result<(u32, u32, u32), TetherError> {
        let t0 = Instant::now();
        let actual_crc = crc32fast::hash(payload);
        if actual_crc != expected_crc32 {
            return Err(TetherError::CrcMismatch {
                expected: expected_crc32,
                actual: actual_crc,
            });
        }
        // Copy into 8-byte-aligned standby RAM buffer and run strict `GR4N v1` verifier
        // BEFORE flipping the active slot pointer. Drop any prior standby buffer first
        // (active slot remains completely untouched!) so peak RAM stays 2x, never 3x.
        let cur = self.active.load(Ordering::Acquire) & 1;
        let standby = 1 - cur;
        self.slots[standby] = ModelSlotBuf::empty();

        let mut aligned = AlignedVec::zeroed(payload.len());
        aligned.as_mut_slice().copy_from_slice(payload);
        let parsed =
            Gr4nModel::parse(aligned.as_slice()).map_err(|e| TetherError::DeviceRejected {
                code: 4100,
                message: format!("GR4N v1 verification failed (active model preserved): {e:?}"),
            })?;
        let arena_bytes = parsed.header().arena_bytes as usize;
        let arena = AlignedVec::zeroed(arena_bytes);

        let generation = self.next_gen.saturating_add(1);
        self.slots[standby] = ModelSlotBuf {
            bytes: aligned,
            arena,
            crc32: actual_crc,
            generation,
        };
        // Atomic pointer-flip publish (< 50 ms budget; typically < 500 µs!).
        self.active.store(standby, Ordering::Release);
        self.next_gen = generation;

        let elapsed_us = t0.elapsed().as_micros().min(u128::from(u32::MAX)) as u32;
        Ok((generation, actual_crc, elapsed_us.max(1)))
    }

    /// Executes the active `GR4N v1` model (running real Cortex-A7 NEON assembly on
    /// `target_arch = "arm"`) with deterministic input tensor seeding and measures
    /// median & p99 latency converted to GR IV 40 MHz `CNTPCT` ticks + microseconds.
    pub fn bench(&mut self, req: &BenchRequest) -> Result<BenchReceipt, TetherError> {
        let idx = self.active.load(Ordering::Acquire) & 1;
        let slot = &mut self.slots[idx];
        if slot.generation == 0 || slot.bytes.is_empty() {
            return Err(TetherError::DeviceRejected {
                code: 4101,
                message: "no GR4N v1 model hot-swapped into af-camd RAM slot".to_string(),
            });
        }
        let model =
            Gr4nModel::parse(slot.bytes.as_slice()).map_err(|e| TetherError::DeviceRejected {
                code: 4102,
                message: format!("active GR4N slot re-parse error: {e:?}"),
            })?;

        let iters = req.measure_iters.max(1);
        // Warmup runs (populate I-cache / D-cache on Core 3 Cortex-A7).
        for _ in 0..req.warmup_iters {
            seed_gr4n_inputs(&model, slot.arena.as_mut_slice(), req.input_seed)?;
            let _ = model
                .run_expert(slot.arena.as_mut_slice(), 0)
                .map_err(|e| TetherError::DeviceRejected {
                    code: 4103,
                    message: format!("GR4N warmup run failed: {e:?}"),
                })?;
        }

        let mut samples_ns = Vec::with_capacity(iters as usize);
        let mut out_crc = 0u32;
        for iter in 0..iters {
            seed_gr4n_inputs(&model, slot.arena.as_mut_slice(), req.input_seed)?;
            let t0 = Instant::now();
            let _ = model
                .run_expert(slot.arena.as_mut_slice(), 0)
                .map_err(|e| TetherError::DeviceRejected {
                    code: 4104,
                    message: format!("GR4N bench run failed: {e:?}"),
                })?;
            let ns = t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
            samples_ns.push(ns.max(1));
            if iter == 0 {
                out_crc = hash_gr4n_outputs(&model, slot.arena.as_slice())?;
            }
        }
        samples_ns.sort_unstable();
        let med_ns = samples_ns[samples_ns.len() / 2];
        let p99_idx = ((samples_ns.len() * 99) / 100).min(samples_ns.len() - 1);
        let p99_ns = samples_ns[p99_idx];

        // Convert elapsed nanoseconds to GR IV 40 MHz ARMv7 generic timer ticks
        // (`arm,armv7-timer` @ `gr4.dts:482`: `0x2625A00 = 40,000,000 Hz`, `25 ns/tick`).
        let ns_to_ticks = |ns: u64| -> u64 {
            ((u128::from(ns) * u128::from(GR4_ARCH_TIMER_HZ) + 500_000_000) / 1_000_000_000).max(1)
                as u64
        };
        let backend = if cfg!(target_arch = "arm") {
            "gr4n-armv7-cortex-a7-neon"
        } else {
            "gr4n-host-bitexact-ref"
        };

        Ok(BenchReceipt {
            backend: backend.to_string(),
            model_generation: slot.generation,
            timer_hz: GR4_ARCH_TIMER_HZ,
            iterations: iters,
            median_ticks: ns_to_ticks(med_ns),
            p99_ticks: ns_to_ticks(p99_ns),
            median_us: (med_ns as f64) * 1e-3,
            p99_us: (p99_ns as f64) * 1e-3,
            output_crc32: out_crc,
        })
    }

    /// Unloads both RAM slots and resets active generation to 0 (`revert` / watchdog).
    pub fn unload_all(&mut self) {
        self.slots = [ModelSlotBuf::empty(), ModelSlotBuf::empty()];
        self.active.store(0, Ordering::Release);
    }
}

fn seed_gr4n_inputs(model: &Gr4nModel<'_>, arena: &mut [u8], seed: u64) -> Result<(), TetherError> {
    arena.fill(0);
    let mut state = seed ^ 0x4752_344E_AF01_6899;
    for ti in 0..model.header().num_tensors {
        let td = model.tensor(ti).map_err(|e| TetherError::DeviceRejected {
            code: 4105,
            message: format!("tensor desc {ti}: {e:?}"),
        })?;
        if (td.flags & TENSOR_FLAG_INPUT) == 0 {
            continue;
        }
        let dst = model
            .tensor_slice_mut(arena, ti)
            .map_err(|e| TetherError::DeviceRejected {
                code: 4106,
                message: format!("tensor slice {ti}: {e:?}"),
            })?;
        match td.dtype {
            TensorDtype::U16 => {
                // Keep 14-bit PDAF samples inside [0, 16383] so U0a NEON SSD never saturates.
                for chunk in dst.as_chunks_mut::<2>().0 {
                    state = next_sm64(state);
                    let v = ((state >> 16) as u16) & 0x3FFF;
                    chunk.copy_from_slice(&v.to_le_bytes());
                }
            }
            _ => {
                for b in dst.iter_mut() {
                    state = next_sm64(state);
                    let v = ((state >> 24) as i8).clamp(-120, 120);
                    *b = v as u8;
                }
            }
        }
    }
    Ok(())
}

fn hash_gr4n_outputs(model: &Gr4nModel<'_>, arena: &[u8]) -> Result<u32, TetherError> {
    let mut h = crc32fast::Hasher::new();
    for ti in 0..model.header().num_tensors {
        let td = model.tensor(ti).map_err(|e| TetherError::DeviceRejected {
            code: 4107,
            message: format!("out tensor {ti}: {e:?}"),
        })?;
        if (td.flags & TENSOR_FLAG_OUTPUT) != 0 {
            let src = model
                .tensor_slice(arena, ti)
                .map_err(|e| TetherError::DeviceRejected {
                    code: 4108,
                    message: format!("out slice {ti}: {e:?}"),
                })?;
            h.update(&ti.to_le_bytes());
            h.update(src);
        }
    }
    Ok(h.finalize())
}

fn next_sm64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Builds a canonical valid 3-layer `GR4N v1` Ricoh GR IV `SplitPupilNet` quantized
/// model exercising real Cortex-A7 NEON `U0aCostVolU16` (14-bit `u16` PDAF SAD/SSD cost
/// volume) + `K1aW8A8` 1x1 INT8 pointwise GEMM + INT8->INT32 `LinearHead`.
pub fn build_reference_split_pupil_gr4n(seed: u64) -> Result<AlignedVec, TetherError> {
    let mut b = Gr4nBuilder::new(Gr4nBuilderConfig::simple(ModelSlot::SplitPupilNet));
    let tl = map_gr4n(b.add_tensor((1, 64, 1), TensorDtype::U16, TENSOR_FLAG_INPUT))?;
    let tr = map_gr4n(b.add_tensor((1, 96, 1), TensorDtype::U16, TENSOR_FLAG_INPUT))?;
    let tsad = map_gr4n(b.add_tensor((1, 33, 1), TensorDtype::U32, TENSOR_FLAG_OUTPUT))?;
    let tssd = map_gr4n(b.add_tensor((1, 33, 1), TensorDtype::U64, TENSOR_FLAG_OUTPUT))?;
    let tfeat = map_gr4n(b.add_tensor((1, 16, 16), TensorDtype::I8, TENSOR_FLAG_INPUT))?;
    let tpw = map_gr4n(b.add_tensor((1, 16, 16), TensorDtype::I8, 0))?;
    let thead = map_gr4n(b.add_tensor((1, 16, 4), TensorDtype::I32, TENSOR_FLAG_OUTPUT))?;

    // Layer 0: Cortex-A7 NEON U0a 1D u16 split-pupil cost volume (SAD + SSD).
    let mut l0 = LayerDesc::new(OpKind::CostVol1d, PrecisionTag::U0aCostVolU16, tl, tsad);
    l0.in1 = tr;
    l0.out1 = tssd;
    map_gr4n(b.add_layer(l0, &[]))?;

    // Layer 1: Cortex-A7 NEON K1a W8A8 1x1 pointwise GEMM + ReLU.
    let mut st = seed ^ 0x51A7_1E25_C0DE_6899;
    let mut weights_pw = vec![0i8; 16 * 16];
    for w in &mut weights_pw {
        st = next_sm64(st);
        *w = (((st >> 16) % 63) as i8) - 31;
    }
    let bias16 = [12i32; 16];
    let mult16 = [1_200_000_000i32; 16];
    let shift16 = [-7i32; 16];
    let mut pb1 = ParamBlob::new();
    pb1.push_i8(&weights_pw).push_rq32(Requant32 {
        bias: &bias16,
        mult: &mult16,
        shift: &shift16,
        zp_out: 0,
    });
    let mut l1 = LayerDesc::new(OpKind::Pointwise, PrecisionTag::K1aW8A8, tfeat, tpw);
    l1.activation = Activation::RELU;
    map_gr4n(b.add_layer(l1, pb1.as_bytes()))?;

    // Layer 2: INT8 -> INT32 LinearHead (defocus_steps, log_sigma, confidence, focus_shift).
    let mut weights_hd = vec![0i8; 4 * 16];
    for w in &mut weights_hd {
        st = next_sm64(st);
        *w = (((st >> 16) % 51) as i8) - 25;
    }
    let bias4 = [0i32, -8, 16, 4];
    let head_mult4 = [1_100_000_000i32; 4];
    let head_shift4 = [-4i32; 4];
    let mut pb2 = ParamBlob::new();
    pb2.push_i8(&weights_hd).push_rq32(Requant32 {
        bias: &bias4,
        mult: &head_mult4,
        shift: &head_shift4,
        zp_out: 0,
    });
    let l2 = LayerDesc::new(OpKind::LinearHead, PrecisionTag::W8A8General, tpw, thead);
    map_gr4n(b.add_layer(l2, pb2.as_bytes()))?;

    map_gr4n(b.build())
}

fn map_gr4n<T>(r: Result<T, gr_af_vision::gr4_neon::Gr4NeonError>) -> Result<T, TetherError> {
    r.map_err(|e| TetherError::Protocol(format!("GR4N build error: {e:?}")))
}

/// Live `af-camd` RPC backend serving `af-hil-rpc` v1 on Core 3 Linux (or QEMU ARMv7).
///
/// Production mode (`new_live`) NEVER attaches `SimTransport`: sensor/actuator RPCs
/// fail closed unless a live [`Tier0StockBridge`] (Stage A `webapid`/`camctld`) or
/// [`StageBMailboxDriver`] (Stage B `af_hil_mbox_v1` @ `0x50AC_0200`) is attached.
/// Synthetic simulation requires explicit opt-in via [`AfCamdService::new_sim`] (or
/// `af-camd --sim-backend`).
pub struct AfCamdService {
    tier: TetherTier,
    caps: DeviceCaps,
    models: DoubleBufferedGr4nStore,
    active_tune: Option<TuneVector>,
    tune_generation: u32,
    sim_bridge: Option<SimTransport>,
    tier0_bridge: Option<Box<dyn Tier0StockBridge>>,
    hw_mbox: Option<(Gr4Mailbox, Box<dyn StageBMailboxDriver>)>,
    /// Stage A/B Core 3 wall-clock dead-man heartbeat watchdog (auto-reverts stalled hosts
    /// that stop sending frames without closing their serial/UNIX descriptor).
    started_at: Instant,
    wall_hb_deadline: Option<Instant>,
    wall_hb_ttl_ms: u32,
    wall_watchdog_reverts: u32,
    f_number_live: f64,
}

fn configure_caps_for_tier(caps: &mut DeviceCaps, tier: TetherTier) {
    caps.tier = tier;
    match tier {
        TetherTier::Tier0Stock => {
            caps.firmware_version = "1.21-af-camd-tier0-stock".to_string();
            caps.flags = gr4_tier0_capability_flags();
        }
        TetherTier::Tier1RamAgent => {
            caps.firmware_version = "1.21-af-camd-stage-a-ram".to_string();
            caps.flags = CapabilityFlags {
                af_trigger: true,
                live_view_stream: true,
                raw_still_capture: true,
                ram_hot_swap: true,
                on_silicon_bench: true,
                hardware_watchdog: true,
                exact_step_control: false,
                raw_phase_stream: false,
                af_trace_stream: true,
                ab_controller_switch: false,
                has_imu: true,
                has_ibis: true,
                interchangeable_lens: false,
            };
        }
        TetherTier::Tier2LiveLoop => {
            caps.firmware_version = "1.21-af-camd-stage-b-ram".to_string();
        }
    }
}

fn map_cave_status(
    status_raw: u32,
    target_steps: i32,
    max_velocity_sps: u32,
    hdr: &MailboxHeader,
) -> TetherError {
    let detail = format!(
        "A7RTOS CAVE_B rejected step_to({target_steps}, {max_velocity_sps} pps): status=0x{status_raw:04X} ({:?})",
        CaveStatus::from_u32(status_raw)
    );
    match CaveStatus::from_u32(status_raw) {
        Some(CaveStatus::Ok) => TetherError::Protocol(format!(
            "A7RTOS CAVE_B unacknowledged cmd_seq={} (ack={})",
            hdr.cmd_seq, hdr.cmd_ack_seq
        )),
        Some(CaveStatus::SoftStopRange) => TetherError::SafetyViolation {
            kind: SafetyViolationKind::SoftStopOutOfRange,
            detail,
        },
        Some(CaveStatus::SlewLimit) => TetherError::SafetyViolation {
            kind: SafetyViolationKind::StepDeltaExceeded,
            detail,
        },
        Some(CaveStatus::VelocityLimit) => TetherError::SafetyViolation {
            kind: SafetyViolationKind::VelocityOutOfRange,
            detail,
        },
        Some(CaveStatus::ReversalSettle) => TetherError::SafetyViolation {
            kind: SafetyViolationKind::CooldownNotElapsed,
            detail,
        },
        Some(CaveStatus::ThermalCutout) => TetherError::SafetyViolation {
            kind: SafetyViolationKind::ThermalAbort,
            detail,
        },
        Some(CaveStatus::BatteryCutout) => TetherError::SafetyViolation {
            kind: SafetyViolationKind::BatteryTooLow,
            detail,
        },
        Some(CaveStatus::CooldownLimit) => TetherError::SafetyViolation {
            kind: SafetyViolationKind::CooldownNotElapsed,
            detail,
        },
        Some(CaveStatus::DutyCycleLimit) => TetherError::SafetyViolation {
            kind: SafetyViolationKind::CoilDutyExceeded,
            detail,
        },
        Some(CaveStatus::FlashWriteAbort) => TetherError::SafetyViolation {
            kind: SafetyViolationKind::FlashWriteForbidden,
            detail,
        },
        Some(CaveStatus::BadMagic) => TetherError::Protocol(detail),
        Some(CaveStatus::BadCmdCrc) => TetherError::CrcMismatch {
            expected: 0,
            actual: status_raw,
        },
        Some(CaveStatus::LeaseExpired) => TetherError::HeartbeatExpired {
            elapsed_ms: u64::from(hdr.now_ms.wrapping_sub(hdr.last_heartbeat_ms)),
            limit_ms: effective_rtos_hb_limit_ms(hdr.heartbeat_timeout_ms),
        },
        Some(CaveStatus::LensBusy) => TetherError::DeviceRejected {
            code: status_raw as u16,
            message: detail,
        },
        None => TetherError::DeviceRejected {
            code: (status_raw & 0xFFFF) as u16,
            message: detail,
        },
    }
}

/// Mirrors `CAVE_B`'s in-RTOS `hb_timeout_ms` clamp (`0` or `> GR4_MAX_HB_TIMEOUT_MS` => `GR4_DEFAULT_HB_TIMEOUT_MS`).
fn effective_rtos_hb_limit_ms(raw_timeout_ms: u32) -> u64 {
    if raw_timeout_ms == 0 || raw_timeout_ms > GR4_MAX_HB_TIMEOUT_MS {
        u64::from(GR4_DEFAULT_HB_TIMEOUT_MS)
    } else {
        u64::from(raw_timeout_ms)
    }
}

fn unattached_err(op: &'static str) -> TetherError {
    TetherError::DeviceRejected {
        code: 5030,
        message: format!(
            "af-camd live backend unattached for `{op}` (attach Tier-0 webapid/camctld bridge or Stage B /dev/mem af_hil_mbox_v1, or pass --sim-backend explicitly for synthetic testbed)"
        ),
    }
}

impl AfCamdService {
    /// Creates a fail-closed live `af-camd` service with NO `SimTransport`.
    ///
    /// Stage A RAM `GR4N v1` model/tune hot-swap and on-silicon Cortex-A7 NEON
    /// benchmarking run directly in Core 3 RAM; camera sensor/actuator operations fail
    /// closed until [`Self::attach_tier0_bridge`] or [`Self::attach_mailbox_driver`]
    /// is connected.
    pub fn new_live(tier: TetherTier) -> Result<Self, TetherError> {
        let profile = CameraHilProfile::builtin("ricoh_gr4")?;
        let mut caps = profile.caps;
        configure_caps_for_tier(&mut caps, tier);
        let f_number_live = caps.lens.min_f_number;
        Ok(Self {
            tier,
            caps,
            models: DoubleBufferedGr4nStore::new(),
            active_tune: None,
            tune_generation: 0,
            sim_bridge: None,
            tier0_bridge: None,
            hw_mbox: None,
            started_at: Instant::now(),
            wall_hb_deadline: None,
            wall_hb_ttl_ms: GR4_DEFAULT_HB_TIMEOUT_MS,
            wall_watchdog_reverts: 0,
            f_number_live,
        })
    }

    /// Creates an explicit synthetic-testbed `af-camd` instance (`--sim-backend`) for
    /// deterministic CI and `qemu-arm` end-to-end bracket/sys-ID/hill-climb verification.
    pub fn new_sim(tier: TetherTier, dr: bool, seed: u64) -> Result<Self, TetherError> {
        let profile = CameraHilProfile::builtin("ricoh_gr4")?;
        let mut caps = profile.caps.clone();
        configure_caps_for_tier(&mut caps, tier);
        let f_number_live = caps.lens.min_f_number;
        let tol = if dr {
            BodyTolerance::sample_dr(&profile, seed)
        } else {
            BodyTolerance::nominal_for(&profile)
        };
        let sim_bridge = SimTransport::new(profile, tol, seed);
        Ok(Self {
            tier,
            caps,
            models: DoubleBufferedGr4nStore::new(),
            active_tune: None,
            tune_generation: 0,
            sim_bridge: Some(sim_bridge),
            tier0_bridge: None,
            hw_mbox: None,
            started_at: Instant::now(),
            wall_hb_deadline: None,
            wall_hb_ttl_ms: GR4_DEFAULT_HB_TIMEOUT_MS,
            wall_watchdog_reverts: 0,
            f_number_live,
        })
    }

    /// Attaches a stock Core 3 `webapid`/`camctld` [`Tier0StockBridge`] for Tier-0 / Stage A
    /// S1 focus, zero-wear MJPEG live-view, `/v1/props` telemetry, and S2 DNG+`0xC634` capture.
    pub fn attach_tier0_bridge(&mut self, bridge: Box<dyn Tier0StockBridge>) {
        self.tier0_bridge = Some(bridge);
    }

    /// Attaches a live `af_hil_mbox_v1` (`0x50AC_0200`) <-> `A7RTOS` `CAVE_B` mailbox driver
    /// so every Stage B step, A/B slot switch, heartbeat, revert, health, and raw phase/trace
    /// read executes directly through the `A7RTOS` hook with tear-free seqlock + CRC32 validation.
    pub fn attach_mailbox_driver(
        &mut self,
        initial_mbox: Gr4Mailbox,
        driver: Box<dyn StageBMailboxDriver>,
    ) {
        self.hw_mbox = Some((initial_mbox, driver));
    }

    /// Inspects the attached `af_hil_mbox_v1` header (if connected).
    pub fn mailbox_header(&self) -> Option<MailboxHeader> {
        self.hw_mbox.as_ref().map(|(mb, _)| mb.header())
    }

    pub fn active_model_generation(&self) -> u32 {
        self.models.active_generation()
    }

    pub fn active_model_crc32(&self) -> u32 {
        self.models.active_crc32()
    }

    pub const fn wall_watchdog_reverts(&self) -> u32 {
        self.wall_watchdog_reverts
    }

    pub fn rtos_tolerance(&self) -> Option<BodyTolerance> {
        self.sim_bridge.as_ref().map(SimTransport::tolerance)
    }

    fn has_non_stock_state(&self) -> bool {
        if self.models.active_generation() > 0 || self.tune_generation > 0 {
            return true;
        }
        if self
            .hw_mbox
            .as_ref()
            .is_some_and(|(mb, _)| mb.header().active_slot != ControllerSlot::Stock)
        {
            return true;
        }
        self.sim_bridge
            .as_ref()
            .is_some_and(|sim| sim.active_slot() != ControllerSlot::Stock)
    }

    /// Arms the wall-clock dead-man deadline on entering non-Stock state if not already armed.
    fn arm_wall_watchdog_if_needed(&mut self) {
        if self.tier >= TetherTier::Tier1RamAgent && self.wall_hb_deadline.is_none() {
            let ttl = u64::from(self.wall_hb_ttl_ms.clamp(50, GR4_MAX_HB_TIMEOUT_MS));
            self.wall_hb_deadline = Some(Instant::now() + Duration::from_millis(ttl));
        }
    }

    /// Checks whether the Core 3 wall-clock lease expired; if so, reverts to `Stock` and
    /// returns `Err(TetherError::HeartbeatExpired)`.
    fn enforce_wall_watchdog(&mut self) -> Result<(), TetherError> {
        if let Some(deadline) = self.wall_hb_deadline {
            let now = Instant::now();
            if now > deadline && self.has_non_stock_state() {
                let over_ms = now
                    .saturating_duration_since(deadline)
                    .as_millis()
                    .min(u128::from(u64::MAX)) as u64;
                let timeout_ms = self.wall_hb_ttl_ms;
                self.trip_wall_watchdog();
                return Err(TetherError::HeartbeatExpired {
                    elapsed_ms: u64::from(timeout_ms).saturating_add(over_ms),
                    limit_ms: u64::from(timeout_ms),
                });
            }
        }
        Ok(())
    }

    fn trip_wall_watchdog(&mut self) {
        self.wall_hb_deadline = None;
        self.wall_watchdog_reverts = self.wall_watchdog_reverts.saturating_add(1);
        self.models.unload_all();
        self.active_tune = None;
        self.tune_generation = 0;
        if let Some((mb, drv)) = self.hw_mbox.as_mut() {
            mb.set_slot(ControllerSlot::Stock);
            let _ = drv.tick_mailbox(mb);
        }
        if let Some(sim) = self.sim_bridge.as_mut() {
            let _ = sim.revert_to_stock();
        }
        if let Some(t0) = self.tier0_bridge.as_mut() {
            let _ = t0.revert_to_stock();
        }
    }

    /// Overlays RAM generations AND live `af_hil_mbox_v1` RTOS counters onto `h` without
    /// EVER masking `flash_write_count`, thermal/battery cutouts, or RTOS watchdog reverts!
    fn merge_health(&self, mut h: DeviceHealth) -> DeviceHealth {
        h.model_generation = self.models.active_generation();
        h.tune_generation = self.tune_generation;
        h.watchdog_reverts = h
            .watchdog_reverts
            .saturating_add(self.wall_watchdog_reverts);
        if let Some((mb, _)) = self.hw_mbox.as_ref() {
            let mh = mb.header();
            h.device_ts_ms = u64::from(mh.now_ms);
            h.temp_deci_c = mh
                .temp_deci_c
                .clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            h.battery_soc_pct = mh.battery_soc_pct.min(100) as u8;
            h.position_steps = mh.position_steps;
            h.cumulative_coil_ms = u64::from(mh.cumulative_coil_ms);
            h.shutter_actuations = h.shutter_actuations.max(mh.shutter_actuations);
            h.flash_write_count = h.flash_write_count.saturating_add(mh.flash_write_count);
            h.active_slot = mh.active_slot;
            h.watchdog_reverts = h.watchdog_reverts.saturating_add(mh.watchdog_reverts);
        }
        h
    }

    fn base_health(&mut self) -> Result<DeviceHealth, TetherError> {
        if let Some(sim) = self.sim_bridge.as_mut() {
            let h = sim.health()?;
            return Ok(self.merge_health(h));
        }
        if let Some(t0) = self.tier0_bridge.as_mut() {
            let h = t0.health()?;
            return Ok(self.merge_health(h));
        }
        if self.hw_mbox.is_some() {
            let blank = DeviceHealth {
                device_ts_ms: 0,
                temp_deci_c: 0,
                battery_soc_pct: 0,
                position_steps: 0,
                cumulative_coil_ms: 0,
                shutter_actuations: 0,
                flash_write_count: 0,
                active_slot: ControllerSlot::Stock,
                model_generation: 0,
                tune_generation: 0,
                watchdog_reverts: 0,
                attached_lens_id: self.caps.lens.lens_id.clone(),
                ibis_active: self.caps.flags.has_ibis,
            };
            return Ok(self.merge_health(blank));
        }
        // Fail closed when no live backend is attached (never fabricate 24 C / 85% battery!).
        Err(unattached_err("health"))
    }

    fn require_stage_a(&self, op: &'static str) -> Result<(), TetherError> {
        if self.tier < TetherTier::Tier1RamAgent {
            return Err(TetherError::UnsupportedCapability {
                op,
                required: TetherTier::Tier1RamAgent,
                actual: self.tier,
            });
        }
        Ok(())
    }

    fn require_stage_b(&self, op: &'static str) -> Result<(), TetherError> {
        if self.tier < TetherTier::Tier2LiveLoop {
            return Err(TetherError::UnsupportedCapability {
                op,
                required: TetherTier::Tier2LiveLoop,
                actual: self.tier,
            });
        }
        Ok(())
    }
}

fn snapshot_from_mailbox(
    mb: &Gr4Mailbox,
    f_number: f64,
    caps: &DeviceCaps,
) -> Result<LiveSnapshot, TetherError> {
    let seq_a = mb.snap_seqlock();
    if (seq_a & 1) != 0 || !mb.verify_trace_crc() {
        return Err(TetherError::Protocol(
            "af_hil_mbox_v1 torn seqlock or invalid 288 B gr4_af_trace_v1 CRC32".to_string(),
        ));
    }
    let hdr = mb.header();
    let rec = mb.read_trace_record().to_vec();
    let seq_b = mb.snap_seqlock();
    if seq_a != seq_b {
        return Err(TetherError::Protocol(
            "af_hil_mbox_v1 concurrent seqlock update during read".to_string(),
        ));
    }
    let trace = gr_af_hil::AfTraceBlob {
        schema: "gr4_af_trace_v1".to_string(),
        seq: hdr.trace_seq,
        crc32: crc32fast::hash(&rec),
        payload: rec,
    };
    let (phase, mtf50_cpp, tenengrad, contrast, mean_luma) = if hdr.pdaf_valid_slots > 0 {
        let latest = (hdr.pdaf_ring_wr.wrapping_sub(1) as usize) & 7;
        let (l, r) = mb.read_pdaf_slot(latest);
        let clip = caps.phase_adc_clip.max(1);
        let sat_cnt = l.iter().chain(r.iter()).filter(|&&v| v >= clip).count();
        let saturated_frac = (sat_cnt as f64) / ((2 * PDAF_SLOT_PAIRS) as f64);
        let (disp, conf, mtf, ten, ctr, ml) = analyze_split_pupil_strip(&l, &r, clip);
        (
            Some(PhaseStripObs {
                ring_slot: latest as u8,
                valid_ring_slots: hdr.pdaf_valid_slots.min(8) as u8,
                row_index: 0,
                pairs_per_row: PDAF_SLOT_PAIRS as u16,
                adc_clip: clip,
                left_u16: l.to_vec(),
                right_u16: r.to_vec(),
                saturated_frac,
                disparity_px: disp,
                confidence: conf,
            }),
            mtf,
            ten,
            ctr,
            ml,
        )
    } else {
        (None, 0.0, 0.0, 0.0, 0.0)
    };
    let ycc = mb.read_ycc_descriptor();
    let ycc_w = u16::from_le_bytes([ycc[8], ycc[9]]) as u32;
    let ycc_h = u16::from_le_bytes([ycc[10], ycc[11]]) as u32;
    let width_px = if ycc_w > 0 { ycc_w } else { caps.lv_width_px };
    let height_px = if ycc_h > 0 { ycc_h } else { caps.lv_height_px };
    Ok(LiveSnapshot {
        commanded_pos_steps: hdr.position_steps,
        live_view: LiveViewObs {
            frame_id: u64::from(hdr.ycc_frame_seq.max(hdr.trace_seq)),
            device_ts_ms: u64::from(hdr.now_ms),
            width_px,
            height_px,
            mtf50_cpp,
            tenengrad,
            contrast,
            mean_luma,
            // `[BENCH-VERIFY]`: nominal AE/read-noise defaults until AE metadata export is wired.
            noise_sigma_adu: 1.2,
            saturated_frac: phase.as_ref().map_or(0.0, |p| p.saturated_frac),
            exposure_us: 16_667,
            gain_iso: 100,
            f_number,
            ev: 10.0,
            // Stage B `af_hil_mbox_v1` does not export an IMU sample (`gyro_ready = 0`);
            // return `None` so `VALID_IMU_GYRO` is never stamped from fabricated data.
            imu_gyro_rad_s: None,
            luma_patch: Vec::new(),
        },
        phase,
        trace: Some(trace),
    })
}

fn analyze_split_pupil_strip(
    left: &[u16; PDAF_SLOT_PAIRS],
    right: &[u16; PDAF_SLOT_PAIRS],
    clip: u16,
) -> (f64, f64, f64, f64, f64, f64) {
    let scale = f64::from(clip.max(1));
    let n = PDAF_SLOT_PAIRS;
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut grad_sq = 0.0_f64;
    for i in 0..n {
        let m = 0.5 * (f64::from(left[i]) + f64::from(right[i])) / scale;
        sum += m;
        sum_sq += m * m;
        if i > 0 {
            let prev = 0.5 * (f64::from(left[i - 1]) + f64::from(right[i - 1])) / scale;
            let d = m - prev;
            grad_sq += d * d;
        }
    }
    let mean = (sum / (n as f64)).clamp(0.0, 1.0);
    let var = (sum_sq / (n as f64) - mean * mean).max(0.0);
    let contrast = (2.0 * var.sqrt()).clamp(0.0, 1.0);
    let tenengrad = grad_sq / ((n - 1) as f64);
    let mtf50 = (0.04 + (tenengrad.sqrt() * 2.2)).clamp(0.02, 0.48);

    // Sub-pixel 1D SAD disparity over shifts `-8..=8`.
    let max_d: isize = 8;
    let mut best_d: isize = 0;
    let mut best_sad = f64::INFINITY;
    let mut sads = [0.0_f64; 17];
    for d in -max_d..=max_d {
        let mut sad = 0.0_f64;
        let mut cnt = 0usize;
        for (i, &lv) in left.iter().enumerate() {
            let j = (i as isize) + d;
            if j >= 0 && (j as usize) < n {
                sad += (f64::from(lv) - f64::from(right[j as usize])).abs();
                cnt += 1;
            }
        }
        let norm = if cnt > 0 {
            sad / (cnt as f64)
        } else {
            f64::INFINITY
        };
        sads[(d + max_d) as usize] = norm;
        if norm < best_sad {
            best_sad = norm;
            best_d = d;
        }
    }
    let idx = (best_d + max_d) as usize;
    let sub = if idx > 0 && idx + 1 < sads.len() {
        let denom = sads[idx - 1] - 2.0 * sads[idx] + sads[idx + 1];
        if denom > 1e-6 {
            (0.5 * (sads[idx - 1] - sads[idx + 1]) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let worst = sads.iter().copied().fold(0.0_f64, f64::max);
    let conf = if worst > 1e-6 {
        (1.0 - best_sad / worst).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (
        (best_d as f64) + sub,
        conf,
        mtf50,
        tenengrad,
        contrast,
        mean,
    )
}

impl TetherTransport for AfCamdService {
    fn probe(&mut self) -> Result<DeviceCaps, TetherError> {
        if let Some(t0) = self.tier0_bridge.as_mut() {
            let t0_caps = t0.probe()?;
            self.caps.body_serial = t0_caps.body_serial;
        }
        Ok(self.caps.clone())
    }

    fn health(&mut self) -> Result<DeviceHealth, TetherError> {
        if let Some((mb, drv)) = self.hw_mbox.as_mut() {
            drv.sync_mailbox(mb)?;
        }
        let _ = self.poll_watchdog();
        self.base_health()
    }

    fn heartbeat(&mut self, ttl_ms: u32) -> Result<DeviceHealth, TetherError> {
        let _ = self.poll_watchdog();
        let clamped_ttl = ttl_ms.clamp(50, GR4_MAX_HB_TIMEOUT_MS);
        self.wall_hb_ttl_ms = clamped_ttl;
        self.wall_hb_deadline =
            Some(Instant::now() + Duration::from_millis(u64::from(clamped_ttl)));

        if let Some((mb, drv)) = self.hw_mbox.as_mut() {
            // Sync live shared SRAM first, then refresh lease at the RTOS's own monotonic `now_ms`.
            drv.sync_mailbox(mb)?;
            let rtos_now = mb.header().now_ms;
            mb.refresh_heartbeat(rtos_now, clamped_ttl);
            let _ = drv.tick_mailbox(mb)?;
        }
        if let Some(sim) = self.sim_bridge.as_mut() {
            let h = sim.heartbeat(clamped_ttl)?;
            return Ok(self.merge_health(h));
        }
        self.base_health()
    }

    fn poll_watchdog(&mut self) -> bool {
        if let Some(deadline) = self.wall_hb_deadline {
            if Instant::now() > deadline && self.has_non_stock_state() {
                self.trip_wall_watchdog();
                return true;
            }
        }
        false
    }

    fn step_to(
        &mut self,
        target_steps: i32,
        max_velocity_sps: u32,
    ) -> Result<StepReceipt, TetherError> {
        self.require_stage_b("stage_b_rtos_step_to")?;
        self.enforce_wall_watchdog()?;

        if let Some((mb, drv)) = self.hw_mbox.as_mut() {
            let h_pre = mb.header();
            // Never bump `OFF_NOW_MS`, never auto-refresh heartbeat, and never silently
            // mutate `Stock -> Candidate`: explicit `set_controller_slot(Candidate)` and
            // a live `heartbeat()` lease are mandatory for every RTOS pulse command!
            if h_pre.active_slot != ControllerSlot::Candidate {
                return Err(TetherError::DeviceRejected {
                    code: 4105,
                    message: "A7RTOS af_hil_mbox_v1 is in Stock slot; call set_controller_slot(Candidate) with a live heartbeat before step_to".to_string(),
                });
            }
            let seq = mb.submit_step_cmd(target_steps, max_velocity_sps);
            let _ = drv.tick_mailbox(mb)?;
            let h_post = mb.header();
            if h_post.cmd_ack_seq != seq {
                if h_post.active_slot != ControllerSlot::Candidate {
                    return Err(TetherError::HeartbeatExpired {
                        elapsed_ms: u64::from(h_post.now_ms.wrapping_sub(h_post.last_heartbeat_ms)),
                        limit_ms: effective_rtos_hb_limit_ms(h_post.heartbeat_timeout_ms),
                    });
                }
                return Err(TetherError::Protocol(format!(
                    "A7RTOS af_hil_mbox_v1 did not acknowledge step_to cmd_seq={seq} (cmd_ack_seq={})",
                    h_post.cmd_ack_seq
                )));
            }
            if h_post.cmd_status != CaveStatus::Ok as u32 {
                return Err(map_cave_status(
                    h_post.cmd_status,
                    target_steps,
                    max_velocity_sps,
                    &h_post,
                ));
            }
            if let Some(sim) = self.sim_bridge.as_mut() {
                let mut rcpt = sim.step_to(target_steps, max_velocity_sps)?;
                rcpt.start_pos_steps = h_pre.position_steps;
                rcpt.final_pos_steps = h_post.position_steps;
                rcpt.drive_ms = rcpt.drive_ms.max(f64::from(h_post.cmd_last_drive_ms));
                rcpt.device_ts_ms = u64::from(h_post.now_ms);
                return Ok(rcpt);
            }
            let delta = h_post.position_steps - h_pre.position_steps;
            let direction: i8 = match delta.cmp(&0) {
                std::cmp::Ordering::Greater => 1,
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
            };
            let reversed =
                direction != 0 && h_pre.last_dir != 0 && i32::from(direction) != h_pre.last_dir;
            let drive_ms = f64::from(h_post.cmd_last_drive_ms);
            return Ok(StepReceipt {
                start_pos_steps: h_pre.position_steps,
                final_pos_steps: h_post.position_steps,
                applied_velocity_sps: max_velocity_sps,
                direction,
                drive_ms,
                // 1,000 mW active stepper drive => 1.0 mJ/ms.
                energy_mj: drive_ms,
                reversed,
                device_ts_ms: u64::from(h_post.now_ms),
            });
        }

        if let Some(sim) = self.sim_bridge.as_mut() {
            return sim.step_to(target_steps, max_velocity_sps);
        }
        Err(unattached_err("step_to"))
    }

    fn set_aperture(&mut self, f_number: f64) -> Result<f64, TetherError> {
        self.enforce_wall_watchdog()?;
        if let Some(sim) = self.sim_bridge.as_mut() {
            let applied = sim.set_aperture(f_number)?;
            self.f_number_live = applied;
            return Ok(applied);
        }
        if let Some(t0) = self.tier0_bridge.as_mut() {
            let applied = t0.set_aperture(f_number)?;
            self.f_number_live = applied;
            return Ok(applied);
        }
        if self.hw_mbox.is_some() {
            if !f_number.is_finite()
                || f_number < self.caps.lens.min_f_number
                || f_number > self.caps.lens.max_f_number
            {
                return Err(TetherError::InvalidArgument(format!(
                    "aperture f/{f_number:.2} outside [{:.1}, {:.1}]",
                    self.caps.lens.min_f_number, self.caps.lens.max_f_number
                )));
            }
            if (f_number - self.f_number_live).abs() <= 1e-6 {
                return Ok(self.f_number_live);
            }
            return Err(TetherError::UnsupportedCapability {
                op: "stage_b_set_aperture_without_ptp_iris",
                required: self.tier,
                actual: self.tier,
            });
        }
        Err(unattached_err("set_aperture"))
    }

    fn capture_snapshot(&mut self) -> Result<LiveSnapshot, TetherError> {
        self.enforce_wall_watchdog()?;
        if self.tier < TetherTier::Tier2LiveLoop {
            // Stage A / Tier 0: electronic live-view only (no raw RTOS PDAF DMA).
            if let Some(sim) = self.sim_bridge.as_mut() {
                let mut snap = sim.capture_snapshot()?;
                snap.phase = None;
                return Ok(snap);
            }
            if let Some(t0) = self.tier0_bridge.as_mut() {
                return t0.capture_snapshot();
            }
            return Err(unattached_err("capture_snapshot"));
        }

        // Stage B (`Tier2LiveLoop`): tick attached `af_hil_mbox_v1` (without fabricating
        // `OFF_NOW_MS`), verify even seqlock + 288 B `gr4_af_trace_v1` CRC32, and export
        // the live 8-slot `ZafWaveData` raw `u16` strip + `"GR4T"` trace record!
        if let Some((mb, drv)) = self.hw_mbox.as_mut() {
            let _ = drv.tick_mailbox(mb)?;
            let ycc_desc = mb.read_ycc_descriptor();
            let luma_patch = drv.read_ycc_luma_patch(&ycc_desc)?;
            let mut mb_snap = snapshot_from_mailbox(mb, self.f_number_live, &self.caps)?;
            if !luma_patch.is_empty() {
                mb_snap.live_view.luma_patch = luma_patch;
            }
            if let Some(sim) = self.sim_bridge.as_mut() {
                let mut snap = sim.capture_snapshot()?;
                snap.commanded_pos_steps = mb_snap.commanded_pos_steps;
                snap.trace = mb_snap.trace;
                if !mb_snap.live_view.luma_patch.is_empty() {
                    snap.live_view.luma_patch = mb_snap.live_view.luma_patch;
                }
                if let (Some(dst), Some(src)) = (snap.phase.as_mut(), mb_snap.phase) {
                    dst.ring_slot = src.ring_slot;
                    dst.valid_ring_slots = src.valid_ring_slots;
                    dst.left_u16 = src.left_u16;
                    dst.right_u16 = src.right_u16;
                }
                return Ok(snap);
            }
            return Ok(mb_snap);
        }

        if let Some(sim) = self.sim_bridge.as_mut() {
            return sim.capture_snapshot();
        }
        Err(unattached_err("capture_snapshot"))
    }

    fn capture_raw_still(&mut self) -> Result<RawStillAnchor, TetherError> {
        self.enforce_wall_watchdog()?;
        if let Some(sim) = self.sim_bridge.as_mut() {
            return sim.capture_raw_still();
        }
        if let Some(t0) = self.tier0_bridge.as_mut() {
            return t0.capture_raw_still();
        }
        Err(unattached_err("capture_raw_still"))
    }

    fn hot_swap(&mut self, payload: &HotSwapPayload) -> Result<HotSwapReceipt, TetherError> {
        self.require_stage_a("stage_a_ram_hot_swap")?;
        self.enforce_wall_watchdog()?;
        // Verify IEEE CRC-32 unconditionally at the `AfCamdService` boundary (even when
        // called directly without `RpcServer`).
        let actual_crc = crc32fast::hash(&payload.data);
        if actual_crc != payload.crc32 {
            return Err(TetherError::CrcMismatch {
                expected: payload.crc32,
                actual: actual_crc,
            });
        }
        match payload.slot {
            HotSwapSlot::Model => {
                let (generation, verified_crc32, swap_latency_us) =
                    self.models.stage_and_flip(&payload.data, payload.crc32)?;
                self.arm_wall_watchdog_if_needed();
                let mbox_flash = self
                    .hw_mbox
                    .as_ref()
                    .map_or(0, |(mb, _)| mb.header().flash_write_count);
                Ok(HotSwapReceipt {
                    slot: HotSwapSlot::Model,
                    generation,
                    verified_crc32,
                    byte_len: payload.data.len() as u32,
                    swap_latency_us,
                    flash_writes: mbox_flash,
                })
            }
            HotSwapSlot::Tune => {
                let t0 = Instant::now();
                let tune = TuneVector::from_json_bytes(&payload.data)?;
                let mbox_flash = self
                    .hw_mbox
                    .as_ref()
                    .map_or(0, |(mb, _)| mb.header().flash_write_count);
                if let Some(sim) = self.sim_bridge.as_mut() {
                    let mut rcpt = sim.hot_swap(payload)?;
                    self.active_tune = Some(tune);
                    self.tune_generation = rcpt.generation;
                    self.arm_wall_watchdog_if_needed();
                    rcpt.swap_latency_us =
                        (t0.elapsed().as_micros().min(u128::from(u32::MAX)) as u32).max(1);
                    // Never mask non-zero `flash_writes` from backend or RTOS mailbox!
                    rcpt.flash_writes = rcpt.flash_writes.saturating_add(mbox_flash);
                    return Ok(rcpt);
                }
                self.active_tune = Some(tune);
                self.tune_generation = self.tune_generation.saturating_add(1);
                self.arm_wall_watchdog_if_needed();
                let swap_latency_us =
                    (t0.elapsed().as_micros().min(u128::from(u32::MAX)) as u32).max(1);
                Ok(HotSwapReceipt {
                    slot: HotSwapSlot::Tune,
                    generation: self.tune_generation,
                    verified_crc32: actual_crc,
                    byte_len: payload.data.len() as u32,
                    swap_latency_us,
                    flash_writes: mbox_flash,
                })
            }
        }
    }

    fn bench_model(&mut self, req: &BenchRequest) -> Result<BenchReceipt, TetherError> {
        self.require_stage_a("stage_a_on_silicon_bench")?;
        self.enforce_wall_watchdog()?;
        self.models.bench(req)
    }

    fn set_controller_slot(&mut self, slot: ControllerSlot) -> Result<ControllerSlot, TetherError> {
        self.require_stage_b("stage_b_live_ab_switch")?;
        if slot == ControllerSlot::Candidate {
            self.enforce_wall_watchdog()?;
        }
        if let Some((mb, drv)) = self.hw_mbox.as_mut() {
            // Never fabricate `OFF_NOW_MS` or auto-refresh heartbeat: if the host lease
            // expired, `CAVE_B` immediately reverts `Candidate -> Stock` and bumps
            // `watchdog_reverts`.
            let wd_pre = mb.header().watchdog_reverts;
            mb.set_slot(slot);
            let _ = drv.tick_mailbox(mb)?;
            let h_post = mb.header();
            if slot == ControllerSlot::Candidate && h_post.active_slot != ControllerSlot::Candidate
            {
                if h_post.watchdog_reverts > wd_pre {
                    return Err(TetherError::HeartbeatExpired {
                        elapsed_ms: u64::from(h_post.now_ms.wrapping_sub(h_post.last_heartbeat_ms)),
                        limit_ms: effective_rtos_hb_limit_ms(h_post.heartbeat_timeout_ms),
                    });
                }
                return Err(map_cave_status(
                    h_post.cmd_status,
                    h_post.position_steps,
                    0,
                    &h_post,
                ));
            }
            if let Some(sim) = self.sim_bridge.as_mut() {
                let _ = sim.set_controller_slot(h_post.active_slot)?;
            }
            if h_post.active_slot == ControllerSlot::Candidate {
                self.arm_wall_watchdog_if_needed();
            }
            return Ok(h_post.active_slot);
        }
        if let Some(sim) = self.sim_bridge.as_mut() {
            let applied = sim.set_controller_slot(slot)?;
            if applied == ControllerSlot::Candidate {
                self.arm_wall_watchdog_if_needed();
            }
            return Ok(applied);
        }
        Err(unattached_err("set_controller_slot"))
    }

    fn run_af_trial(&mut self, req: &TrialRequest) -> Result<TrialOutcome, TetherError> {
        self.enforce_wall_watchdog()?;
        if self.tier < TetherTier::Tier2LiveLoop {
            // Tier 0 / Stage A supports read-only stock S1 half-press AF trials via `webapid`.
            if let Some(t0) = self.tier0_bridge.as_mut() {
                return t0.run_af_trial(req);
            }
            return Err(TetherError::UnsupportedCapability {
                op: "stage_b_run_af_trial",
                required: TetherTier::Tier2LiveLoop,
                actual: self.tier,
            });
        }
        if let Some(sim) = self.sim_bridge.as_mut() {
            return sim.run_af_trial(req);
        }
        if self
            .hw_mbox
            .as_ref()
            .is_none_or(|(mb, _)| mb.header().active_slot == ControllerSlot::Stock)
        {
            if let Some(t0) = self.tier0_bridge.as_mut() {
                return t0.run_af_trial(req);
            }
        }
        Err(unattached_err("run_af_trial"))
    }

    fn revert_to_stock(&mut self) -> Result<DeviceHealth, TetherError> {
        self.models.unload_all();
        self.active_tune = None;
        self.tune_generation = 0;
        self.wall_hb_deadline = None;
        if let Some((mb, drv)) = self.hw_mbox.as_mut() {
            mb.set_slot(ControllerSlot::Stock);
            let _ = drv.tick_mailbox(mb)?;
        }
        if let Some(sim) = self.sim_bridge.as_mut() {
            let h = sim.revert_to_stock()?;
            return Ok(self.merge_health(h));
        }
        if let Some(t0) = self.tier0_bridge.as_mut() {
            let h = t0.revert_to_stock()?;
            return Ok(self.merge_health(h));
        }
        if self.hw_mbox.is_some() {
            return self.base_health();
        }
        // In unattached Stage A RAM-bench mode (`--self-check` / RAM hot-swap), report
        // clean RAM slot unload with elapsed uptime and 0 flash writes.
        Ok(DeviceHealth {
            device_ts_ms: self
                .started_at
                .elapsed()
                .as_millis()
                .min(u128::from(u64::MAX)) as u64,
            temp_deci_c: 0,
            battery_soc_pct: 100,
            position_steps: 0,
            cumulative_coil_ms: 0,
            shutter_actuations: 0,
            flash_write_count: 0,
            active_slot: ControllerSlot::Stock,
            model_generation: 0,
            tune_generation: 0,
            watchdog_reverts: self.wall_watchdog_reverts,
            attached_lens_id: self.caps.lens.lens_id.clone(),
            ibis_active: self.caps.flags.has_ibis,
        })
    }
}
