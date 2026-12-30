// Clean-room freestanding C++17 ABI for Ricoh GR IV (KB636, v1.21) A7RTOS
// H1-H11 hook trampolines, `gr-af-core` `embedded-abi` bridge, and Stage A
// `gr4_af_trace_v1` binary telemetry codec.
//
// Strictly GR IV v1.21, 32-bit ARMv7-A little-endian, soft-float (0 VFP/NEON),
// 0 B mutable state inside AP=6 RO caves, zero proprietary firmware bytes or
// debug tokens.
//
// Hook-ID mapping note (M2C/M2E labels vs M2B audit table):
//   H1  : ZafWaveData 8-slot ring reader & stack cap (0x536402fc) [M2B H1]
//   H2  : SM=21/23/26 selector + 2-site ZAF gate + defect shim    [M2B H3/H5]
//   H3  : Ephemeral 49-tap u32 SAD curve export (0x5363e730)      [M2B H2]
//   H6  : SetFocusCtrlMode(4) S1-only vs mode=0 pre-S1 + 2.5% cap [M2B H7/H12]
//   H7  : cmd 0x590a(1/0) + 0x5360e9b8(alc, pps) backlash parity  [M2B H6]
//   H8  : Same-dir mid-slew retarget, stop-before-reverse, fly-by [M2B H8]
//   H9  : Direct SM->still S2 handoff + 0x53653910(lvc,1,0) ACK   [M2B H9]
//   H11 : 0x50ac0000 Core 3 lock-free dual-seqlock IPC            [M2B H11]
#pragma once

#include <stddef.h>
#include <stdint.h>

#define GR4_HOOK_EXPORT \
  extern "C" __attribute__((section(".text.entry"), used, noinline))

namespace gr::gr4 {

// =============================================================================
// Hardware-verified GR IV v1.21 constants & safety-fence limits
// =============================================================================

inline constexpr int32_t kSoftMinPulse = -160;
inline constexpr int32_t kSoftMaxPulse = 400;
// Structural sanity bounds covering per-unit SettingFocusBasePls (0x53955e8c)
// shifts and GR IV rev>1 / Mono / HDF overrides (soft_min=-159, hard_min=-175).
inline constexpr int32_t kStructHardMinPulse = -276;
inline constexpr int32_t kStructHardMaxPulse = 416;
inline constexpr int32_t kStructBaseMinPulse = -256;
inline constexpr int32_t kStructBaseMaxPulse = 400;
inline constexpr uint16_t kMaxSegmentSteps = 692;
inline constexpr uint16_t kMinDrivePps = 60;
inline constexpr uint16_t kMaxWarmPps = 2500;
inline constexpr uint16_t kMaxColdPps = 1500;
inline constexpr int16_t kColdTempThreshDc = 50;      // 5.0 C in 0.1 C units
inline constexpr int16_t kThermalCutoutThreshDc = 420; // 42.0 C in 0.1 C units
inline constexpr uint16_t kMaxBacklashCompPls = 32;
inline constexpr uint32_t kReversalSettleMs = 5;
inline constexpr uint32_t kDefaultFocusOwnerId = 2;

// Pre-S1 SetFocusCtrlMode(0) hard duty-cycle & rate fence (<= 2.5% rolling).
inline constexpr uint32_t kPreS1WindowMs = 10000;
inline constexpr uint32_t kPreS1MaxDutyMs = 250;
inline constexpr uint32_t kPreS1MinPeriodMs = 1000;
inline constexpr uint32_t kPreS1MinCooldownMs = 250;
inline constexpr uint32_t kPreS1DutySlots = 12;

// ZafWaveData (0x115e10 B) verified offsets.
inline constexpr uint32_t kZwdRingSlots = 8;
inline constexpr uint32_t kZwdForcedAccumOff = 0x12;
inline constexpr uint32_t kZwdSlotsBaseOff = 0x18;
inline constexpr uint32_t kZwdSlotStride = 0x14114;
inline constexpr uint32_t kZwdSlotPdSatOff = 0x00;
inline constexpr uint32_t kZwdSlotAvIdxOff = 0x16;
inline constexpr uint32_t kZwdSlotExpKeyOff = 0x18;
inline constexpr uint32_t kZwdSlotGrSatOff = 0x20;
inline constexpr uint32_t kZwdSlotGainScaleOff = 0x24;
inline constexpr uint32_t kZwdHeadOff = 0xa08b8;
inline constexpr uint32_t kZwdValidCountOff = 0xa08ba;
inline constexpr uint32_t kZwdStockStack2ExpKey = 32768;

// ZafCorrelation (0x15c B) & ZafContrast (0x2c B) verified offsets.
inline constexpr uint32_t kZafCorrTaps = 49;
inline constexpr uint32_t kZafCorrCenterTap = 24;
inline constexpr uint32_t kZafCorrMaxShiftOff = 0x46;
inline constexpr uint32_t kZafCorrResQ6Off = 0x4a;
inline constexpr uint32_t kZafCorrSlopeQ6Off = 0x4c;
inline constexpr uint32_t kZafCorrSadOff = 0x58;
inline constexpr uint32_t kZafCorrBottomCountOff = 0x158;
inline constexpr uint32_t kZafCorrRepetitionOff = 0x159;
inline constexpr uint32_t kZafCorrFakeBottomOff = 0x15a;
inline constexpr uint32_t kZafContrastLeftOff = 0x0c;
inline constexpr uint32_t kZafContrastRightOff = 0x10;

// CaptureViewControlService sensor-mode field offset.
inline constexpr uint32_t kCvcsSensorModeOff = 0x974;

// LensFocusControl verified field offsets.
inline constexpr uint32_t kLfcTempObjOff = 0x5c;       // TempService*
inline constexpr uint32_t kLfcLensCalcOff = 0x6c;      // LensCalc*
inline constexpr uint32_t kLfcModelIdxOff = 0x78;      // u32 (0..3)
inline constexpr uint32_t kLfcHardMinOff = 0x80;       // i32
inline constexpr uint32_t kLfcBaseMinOff = 0x88;       // i32
inline constexpr uint32_t kLfcSoftMinOff = 0x8c;       // i32
inline constexpr uint32_t kLfcBaseMaxOff = 0x90;       // i32
inline constexpr uint32_t kLfcSoftMaxOff = 0x94;       // i32
inline constexpr uint32_t kLfcHardMaxOff = 0x98;       // i32
inline constexpr uint32_t kLfcCurPulseOff = 0xb8;      // i32
inline constexpr uint32_t kLfcDriveModeOff = 0xc5;     // u8 (3 = normal)
inline constexpr uint32_t kLfcBusyOff = 0xcc;          // u8
inline constexpr uint32_t kLfcStopReqOff = 0xe8;       // u8
inline constexpr uint32_t kLfcReplanReqOff = 0xe9;     // u8
inline constexpr uint32_t kLfcReplanPpsOff = 0xea;     // u16
inline constexpr uint32_t kLfcReplanRemOff = 0xec;     // u16
inline constexpr uint32_t kLfcReplanSnapOff = 0xf0;    // u32
inline constexpr uint32_t kLfcReplanStateOff = 0xf4;   // u32 (0..5)
inline constexpr uint32_t kLfcOvershootPlsOff = 0x188; // u16
inline constexpr uint32_t kLfcGate1d3Off = 0x1d3;      // u8
inline constexpr uint32_t kLfcSkipClampOff = 0x1d6;    // u8
inline constexpr uint32_t kLfcCurDirOff = 0x1dc;       // u32 (0=near, 1=far)
inline constexpr uint32_t kLfcOvershootActOff = 0x1ec; // u8
inline constexpr uint32_t kLfcRemPlsOff = 0x248;       // u32
inline constexpr uint32_t kLfcExcitedOff = 0x268;      // u8
inline constexpr uint32_t kLfcNoOvershootOff = 0x269;  // u8
inline constexpr uint32_t kLfcQuietFlagOff = 0x371;    // u8 (bit 0 => 120 pps)

// Core 3 non-cached shareable dual-seqlock IPC page (0x50ac0000, 4 KiB).
inline constexpr uint32_t kCore3IpcPageVa = 0x50ac0000u;
inline constexpr uint32_t kCore3RxOffsetWords = 64u;     // +0x100 (0x50ac0100)
inline constexpr uint32_t kCore3RxHbSeqWord = 32u;       // RX slot[32] (+0x80)
inline constexpr uint32_t kCore3HbSeqOffsetWords = 96u;  // +0x180 (0x50ac0180)
inline constexpr uint32_t kCore3HbSeqVa = 0x50ac0180u;
inline constexpr uint32_t kCore3FrameMagic = 0x47523446u;  // "GR4F" (LE word)
inline constexpr uint32_t kCore3SeqlockMagic = 0x47523456u;
inline constexpr uint32_t kCore3SeqlockVersion = 1u;
inline constexpr uint32_t kCore3MaxBoxes = 4u;
inline constexpr uint32_t kCore3MaxRetries = 2u;
inline constexpr uint32_t kCore3FlagHasCrc32 = 1u << 0;      // mandatory on RX
inline constexpr uint32_t kCore3TxFlagWakeDemand = 1u << 0;  // TX slot[8] (+0x20)
inline constexpr uint32_t kCore3TxCntpctLoWord = 11u;        // TX +0x2c (PL1)
inline constexpr uint32_t kCore3TxCntpctHiWord = 12u;        // TX +0x30 (PL1)
inline constexpr uint16_t kAllTilesMask = 0x01ffu;
inline constexpr uint32_t kImage1BasePa = 0x5d8a0000u;
inline constexpr uint32_t kImage1EndPa = 0x80000000u;
inline constexpr uint32_t kSmallYccSlotBytes = 736u * 512u * 2u;  // 0xb8000
inline constexpr uint32_t kFrameYccPtrOff = 0x2e0u;
inline constexpr uint32_t kFrameSlotIdxOff = 0x314u;

// Default H9 S2-abort revert deadline (ms) & fly-by PDAF sharp exposure cap.
inline constexpr uint32_t kDefaultH9AbortTimeoutMs = 150u;
inline constexpr uint32_t kFlybySharpMaxExpUs = 2000u;
inline constexpr uint32_t kMaxCaveStateBytes = 512u;

// =============================================================================
// Exact C-ABI mirror of `gr-af-core` (`#[repr(C)]` / `#[repr(u8)]`)
// =============================================================================

// `Gr4CaveCmd` in Rust is `#[repr(transparent)] struct Gr4CaveCmd(pub u64)`.
// Under ARMv7 AAPCS §5.4 a scalar `uint64_t` returns in `r0:r1`, whereas a
// C++ `struct { uint64_t v; }` (> 4 B composite) would use hidden `sret`.
using Gr4CaveCmd = uint64_t;
static_assert(sizeof(Gr4CaveCmd) == 8, "Gr4CaveCmd size drift");

enum class Gr4SensorMode : uint8_t {
  Sm9Lv60 = 0,
  Sm20Caf50 = 1,
  Sm21Caf100 = 2,
  Sm23Caf200 = 3,
  Sm26Caf400 = 4,
};

enum class Gr4FrontierRung : uint8_t {
  F1BayesSprt = 1,
  F2InfoStack = 2,
  F3FlybyCdaf = 3,
  F4KalmanFlyby = 4,
  F5VisionPrior = 5,
  F6PreS1Mode0 = 6,
};

struct Gr4FrontierTuneQ {
  uint16_t pooled_c_q6;
  uint16_t tile_c_q6;
  uint16_t cdaf_prom_q6;
  uint16_t slew_damp_q8;
  uint16_t stack_scale_q8;
  uint8_t sprt_lock_q8;
  uint8_t periodic_sec_q8;
  uint8_t fg_ratio_q8;
  uint8_t flyby_step_p;
  int8_t sm23_ev_q4;
  uint8_t kalman_gate_q6;
  uint8_t kalman_lead_q7;
};
static_assert(sizeof(Gr4FrontierTuneQ) == 18, "Gr4FrontierTuneQ ABI drift");
static_assert(alignof(Gr4FrontierTuneQ) == 2, "Gr4FrontierTuneQ align drift");

struct Gr4FrontierCaveConfig {
  Gr4FrontierTuneQ tune;
  uint8_t alpha_q8;
  Gr4FrontierRung rung;
  bool cold_temp;
};
static_assert(sizeof(Gr4FrontierCaveConfig) == 22, "Gr4FrontierCaveConfig ABI drift");
static_assert(offsetof(Gr4FrontierCaveConfig, cold_temp) == 20, "cold_temp offset drift");

struct Gr4FrontierCtx {
  int16_t inf_pulse;
  int16_t max_scan_opt;
  uint16_t s2_lag_q2;
  bool macro_mode;
  bool l1_unlocked;
};
static_assert(sizeof(Gr4FrontierCtx) == 8, "Gr4FrontierCtx ABI drift");
static_assert(offsetof(Gr4FrontierCtx, l1_unlocked) == 7, "l1_unlocked offset drift");

struct Gr4FrontierTile {
  int16_t defocus_q2;
  uint16_t sigma_q2;
  uint16_t contrast_q6;
  uint8_t pkr_q8;
  uint8_t conf_q8;
  uint8_t hv_q8;
  uint8_t roi_w_q6;
  uint8_t zone_id;
  uint8_t flags;
};
static_assert(sizeof(Gr4FrontierTile) == 12, "Gr4FrontierTile ABI drift");

struct Gr4FrontierZaf49 {
  int16_t taps_q10[kZafCorrTaps];
  uint32_t valid_lo;
  uint32_t valid_hi;
  uint16_t tap_sd_q10;
  uint16_t lag_step_q2;
  int16_t pooled_dz_q2;
  uint16_t pooled_sig_q2;
  uint16_t pooled_c_q6;
  uint8_t sec_q8;
  uint8_t sat_q8;
  uint8_t asym_q8;
  uint8_t stacked_slots;
  int16_t tile_dz_q2[9];
  uint16_t tile_c_q6[9];
  uint8_t tile_pkr_q8[9];
};
static_assert(sizeof(Gr4FrontierZaf49) == 168, "Gr4FrontierZaf49 ABI drift");
static_assert(offsetof(Gr4FrontierZaf49, valid_lo) == 100, "valid_lo offset drift");
static_assert(offsetof(Gr4FrontierZaf49, tile_dz_q2) == 122, "tile_dz_q2 offset drift");
static_assert(offsetof(Gr4FrontierZaf49, tile_pkr_q8) == 158, "tile_pkr_q8 offset drift");

struct Gr4FrontierFrame {
  int32_t timestamp_q2;
  uint32_t cdaf_hi;
  uint32_t cdaf_lo;
  uint32_t cdaf_sd;
  uint32_t cdaf_subj_hi;
  uint32_t cdaf_subj_sd;
  uint16_t frame_age_q2;
  uint16_t cdaf_luma_q14;
  int16_t commanded_pulse;
  int16_t ev_q4;
  uint16_t gyro_q8;
  uint16_t blur_q2;
  uint16_t subj_tile_mask;
  uint8_t shooting_ap_q4;
  uint8_t n_tiles;
  bool motor_near;
  Gr4SensorMode sensor_mode;
  uint8_t svr;
  bool pdaf_enabled;
  bool is_pre_s1_cached;
  uint8_t subj_conf_q8;
  uint8_t subj_height_q8;
  bool subj_is_head;
  Gr4FrontierTile tiles[9];
  const Gr4FrontierZaf49* zaf;
};
static_assert(sizeof(void*) == 4, "GR IV A7RTOS hooks target 32-bit ARMv7");
static_assert(offsetof(Gr4FrontierFrame, tiles) == 48, "tiles offset drift");
static_assert(offsetof(Gr4FrontierFrame, zaf) == 156, "zaf offset drift");
static_assert(sizeof(Gr4FrontierFrame) == 160, "Gr4FrontierFrame ARMv7 ABI drift");

struct Core3SeqlockBox {
  uint16_t x0_q16;
  uint16_t y0_q16;
  uint16_t x1_q16;
  uint16_t y1_q16;
  uint16_t score_q15;
  uint8_t cls;
  uint8_t track_id;
  int16_t vx_q15;
  int16_t vy_q15;
};
static_assert(sizeof(Core3SeqlockBox) == 16, "Core3SeqlockBox ABI drift");

struct Core3SeqlockRead {
  uint32_t seq_before;
  uint32_t seq_after;
  uint32_t magic;
  uint32_t version;
  uint32_t src_frame_id;
  uint32_t n_boxes;
  uint32_t flags;
  Core3SeqlockBox boxes[kCore3MaxBoxes];
};
static_assert(sizeof(Core3SeqlockRead) == 92, "Core3SeqlockRead ABI drift");
static_assert(offsetof(Core3SeqlockRead, magic) == 8, "Core3SeqlockRead.magic drift");
static_assert(offsetof(Core3SeqlockRead, boxes) == 28, "Core3SeqlockRead.boxes drift");

struct Core3PriorQ16 {
  Core3SeqlockBox bbox;
  uint16_t tile_mask;
  uint8_t age_frames;
  uint8_t pad;
};
static_assert(sizeof(Core3PriorQ16) == 20, "Core3PriorQ16 ABI drift");

// =============================================================================
// Hook status codes, request/response structs, and caller-owned RW DRAM state
// =============================================================================

enum InitStatus : uint32_t {
  kInitOk = 0,
  kInitErrNullOrMisaligned = 1,
  kInitErrCapacity = 2,
  kInitErrNotZeroed = 3,
};

enum H1Flags : uint8_t {
  kH1FlagStationary = 1u << 0,
  kH1FlagAllowWait = 1u << 1,
  kH1FlagStockPassthrough = 1u << 2,
};

struct Gr4H1RingSummary {
  uint8_t head;
  uint8_t valid_count;
  uint8_t compat_count;
  uint8_t selected_n;
  uint8_t head_av_idx;
  uint8_t reserved;
  uint16_t forced_accum;
  uint16_t head_pd_sat;
  uint16_t head_gr_sat;
  uint32_t head_exp_key;
  uint32_t head_gain_scale;
};
static_assert(sizeof(Gr4H1RingSummary) == 20, "Gr4H1RingSummary ABI drift");

struct Gr4H3SadExport {
  uint32_t sad_taps[kZafCorrTaps];  // 196 B
  uint32_t valid_lo;
  uint32_t valid_hi;
  uint32_t min_sad;
  uint32_t max_sad;
  uint16_t res_q6;
  uint16_t slope_q6;
  uint8_t min_idx;
  uint8_t bottom_count;
  uint8_t repetition;
  uint8_t fake_bottom;
  uint8_t asym_q8;
  uint8_t max_shift;
  uint16_t reserved;
};
static_assert(sizeof(Gr4H3SadExport) == 224, "Gr4H3SadExport ABI drift");

enum H6Status : uint32_t {
  kH6Ok = 0,
  kH6ForcedMode0 = 1,
  kH6DeniedDutyCap = 2,
  kH6DeniedRateLimit = 3,
  kH6ErrInvalid = 4,
};

struct Gr4H6Req {
  uint32_t now_ms;
  uint16_t est_move_ms;
  uint8_t req_mode;
  uint8_t s1_active;
};
static_assert(sizeof(Gr4H6Req) == 8, "Gr4H6Req ABI drift");

struct Gr4H7MoveReq {
  int32_t cur_pulse;
  int32_t target_pulse;
  uint16_t req_pps;
  int16_t temp_dc;
  uint8_t moving_readout;
  uint8_t reserved[3];
};
static_assert(sizeof(Gr4H7MoveReq) == 16, "Gr4H7MoveReq ABI drift");

struct Gr4H7MovePlan {
  int32_t comp_target;
  uint16_t steps;
  uint16_t pps;
  int16_t dir_diff;
  uint8_t dir;          // 0 = near (increasing), 1 = far (decreasing)
  uint8_t is_reversal;
};
static_assert(sizeof(Gr4H7MovePlan) == 12, "Gr4H7MovePlan ABI drift");

enum H8Status : uint32_t {
  kH8Noop = 0,
  kH8ReplannedSameDir = 1,
  kH8BusyGateRejected = 2,
  kH8ReversalStopIssued = 3,
  kH8ReversalSettling = 4,
  kH8ReversalDispatched = 5,
  kH8DriveStarted = 6,
  kH8StoppedAtTarget = 7,
  kH8ErrInvalid = 8,
};

struct Gr4H8Req {
  int32_t target_pulse;
  uint32_t now_ms;
  uint16_t req_pps;
  int16_t temp_dc;
  uint8_t flyby_replan_enabled;
  uint8_t reserved[3];
};
static_assert(sizeof(Gr4H8Req) == 16, "Gr4H8Req ABI drift");

struct Gr4H8FlybyReq {
  uint32_t exp_us;
  uint32_t ts_us;
  uint16_t cur_pps;
  uint16_t reserved;
};
static_assert(sizeof(Gr4H8FlybyReq) == 12, "Gr4H8FlybyReq ABI drift");

struct Gr4H8FlybyStamp {
  uint32_t ts_us;
  int32_t mid_pulse;
  uint16_t cur_pps;
  uint16_t smear_q2_pls;
  uint8_t busy;
  uint8_t dir;
  uint8_t lag_pls;
  uint8_t pdaf_sharp;
};
static_assert(sizeof(Gr4H8FlybyStamp) == 16, "Gr4H8FlybyStamp ABI drift");

enum H9State : uint8_t {
  kH9Idle = 0,
  kH9AckedArmed = 1,
  kH9RevertedStock = 2,
  kH9Captured = 3,
  kH9AbortedReverted = 4,
};

enum H9Result : uint32_t {
  kH9FallbackStockRevert = 0,
  kH9BypassedAcked = 1,
  kH9AlreadyAcked = 2,
  kH9ErrInvalid = 3,
};

enum H9PollFlags : uint32_t {
  kH9PollS2Held = 1u << 0,
  kH9PollRlsCancelled = 1u << 1,
  kH9PollStopLvArrived = 1u << 2,
};

enum H9PollResult : uint32_t {
  kH9PollUnchanged = 0,
  kH9PollDisarmedForCapture = 1,
  kH9PollAbortRevertFired = 2,
};

struct Gr4H9Req {
  uint32_t now_ms;
  uint32_t now_us;
  uint8_t s2_held;
  uint8_t svr;
  uint8_t require_preview_revert;
  uint8_t active_sm;
};
static_assert(sizeof(Gr4H9Req) == 12, "Gr4H9Req ABI drift");

enum SeqlockStatus : uint8_t {
  kSeqlockOk = 0,
  kSeqlockTornSequence = 1,
  kSeqlockBadMagicOrVersion = 2,  // also covers missing/failed mandatory CRC32
  kSeqlockStaleFrameAge = 3,
  kSeqlockInvalidOrLowConfidence = 4,
  kSeqlockFastPanInvalidated = 5,
  kSeqlockUnread = 0xff,
};

struct Gr4H11Req {
  uint32_t cur_frame_id;
  uint16_t min_score_q15;
  uint8_t fast_pan;
  uint8_t reserved;
  uint16_t roi_q16[4];
};
static_assert(sizeof(Gr4H11Req) == 16, "Gr4H11Req ABI drift");

struct Gr4H11FrameMeta {
  uint32_t frame_id;
  uint16_t w;
  uint16_t h;
  uint16_t stride;
  uint16_t sm;
  uint32_t flags;
  int16_t gyro_xyz[3];
  uint8_t sleep_or_stop;
  uint8_t reserved;
};
static_assert(sizeof(Gr4H11FrameMeta) == 24, "Gr4H11FrameMeta ABI drift");

enum TraceFlags : uint8_t {
  kTraceHasS1 = 1u << 0,
  kTraceHasLock = 1u << 1,
  kTraceHasS2 = 1u << 2,
  kTraceInMotion = 1u << 3,
  kTraceH9Bypassed = 1u << 4,
  kTracePreS1 = 1u << 5,
};

struct Gr4DutySlot {
  uint32_t ts_ms;
  uint16_t dur_ms;
  uint16_t reserved;
};
static_assert(sizeof(Gr4DutySlot) == 8, "Gr4DutySlot ABI drift");

// Caller-owned mutable hook runtime state in unallocated AP=3 cached RW DRAM
// (default `g_gr4_hook_state` at AF_STATE_4K+0x080 = 0x58fe0080; NEVER placed
// inside an AP=6 RO cave or named DRAM pools 0x59000000..0x80000000).
struct Gr4HookState {
  // 0..16: mode & control flags
  uint8_t enabled;
  uint8_t l1_unlocked;
  uint8_t s1_active;
  uint8_t cold_temp;
  uint8_t active_sm;
  uint8_t active_svr;
  uint8_t pdaf_active;
  uint8_t focus_ctrl_mode;
  uint8_t last_approach_dir;
  uint8_t overshoot_disabled;
  uint8_t rev_pending;  // 0=none, 1=stop issued (busy), 2=idle-settling since rev_stop_ms
  uint8_t rev_dir;
  uint8_t h9_state;
  uint8_t h9_s2_held;
  uint8_t h9_require_preview_revert;
  uint8_t ts_flags;

  // 16..32: Core 3 & pre-S1 scalars
  uint8_t core3_status;
  uint8_t core3_age_frames;
  uint8_t core3_last_attempts;
  uint8_t pre_s1_has_moved;
  uint16_t core3_tile_mask;
  int16_t last_dir_diff;
  uint16_t rev_pps;
  uint16_t pre_s1_used_ms;
  uint8_t pre_s1_head;
  uint8_t h8_smp_lock;  // LDREXB/STREXB non-blocking 3-core SMP guard (0=free, 1=held)
  uint8_t reserved0[2];

  // 32..64: limits, IDs, timestamps
  int32_t soft_min;
  int32_t soft_max;
  int32_t rev_target;
  uint32_t owner_id;
  uint32_t ctrl_state_bytes;
  uint32_t rev_stop_ms;
  uint32_t h9_armed_ms;
  uint32_t h9_abort_timeout_ms;

  // 64..96: clock, S1/lock/S2 timestamps, pre-S1 timing, last cmd
  uint32_t now_ms;
  uint32_t now_us;
  uint32_t s1_ts_us;
  uint32_t lock_ts_us;
  uint32_t s2_ts_us;
  uint32_t pre_s1_last_ms;
  uint32_t pre_s1_last_end_ms;
  uint32_t last_cmd_lo;

  // 96..136: last cmd hi & audit counters
  uint32_t last_cmd_hi;
  uint32_t pre_s1_lockouts;
  uint32_t pre_s1_mode_clamps;
  uint32_t h8_same_dir_replans;
  uint32_t h8_reversal_stops;
  uint32_t h8_flyby_stamps;
  uint32_t h9_ack_count;
  uint32_t h9_revert_count;
  uint32_t h9_abort_count;
  uint32_t h9_dup_suppressed;

  // 136..232: exact rolling 10 s pre-S1 duty log (12 * 8 = 96 B)
  Gr4DutySlot pre_s1_slots[kPreS1DutySlots];
};
static_assert(alignof(Gr4HookState) == 4, "Gr4HookState align drift");
static_assert(offsetof(Gr4HookState, soft_min) == 32, "soft_min offset drift");
static_assert(offsetof(Gr4HookState, now_ms) == 64, "now_ms offset drift");
static_assert(offsetof(Gr4HookState, last_cmd_hi) == 96, "last_cmd_hi offset drift");
static_assert(offsetof(Gr4HookState, pre_s1_slots) == 136, "pre_s1_slots offset drift");
static_assert(sizeof(Gr4HookState) == 232, "Gr4HookState ABI drift");

// =============================================================================
// Stage A compact binary per-frame AF telemetry record (`gr4_af_trace_v1`)
// =============================================================================

inline constexpr uint32_t kTraceV1Magic = 0x54345247u;      // ASCII "GR4T"
inline constexpr uint32_t kTraceV1RingMagic = 0x52345247u;  // ASCII "GR4R"
inline constexpr uint8_t kTraceV1Version = 1u;
inline constexpr uint16_t kTraceV1RecordLen = 288u;

struct Gr4AfTraceRingHeader {
  uint32_t magic;
  uint16_t capacity_slots;
  uint16_t record_len;
  uint32_t write_seq;
  uint32_t overwritten;
};
static_assert(sizeof(Gr4AfTraceRingHeader) == 16, "Gr4AfTraceRingHeader ABI drift");

// Fixed 288-byte, 4-byte-aligned, zero-padding, little-endian, IEEE-CRC32-framed
// record carrying the exact lossless 49 x u32 ZafCorrelation SAD profile.
struct Gr4AfTraceV1 {
  // 0..16
  uint32_t magic;
  uint8_t version;
  uint8_t flags;
  uint16_t record_len;
  uint32_t seq;
  uint32_t frame_id;
  // 16..32
  uint32_t frame_ts_us;
  uint32_t s1_ts_us;
  uint32_t lock_ts_us;
  uint32_t s2_ts_us;
  // 32..48
  uint32_t cdaf_h;
  uint32_t cdaf_v;
  uint32_t cdaf_y;
  uint8_t sensor_mode_sm;
  uint8_t svr;
  uint8_t stacked_slots;
  uint8_t valid_ring_slots;
  // 48..64
  int16_t lens_pulse;
  int16_t target_pulse;
  uint16_t lens_pps;
  int8_t lens_dir;  // -1 = far (LFC dir=1), 0 = idle, +1 = near (LFC dir=0)
  uint8_t focus_ctrl_mode;
  int16_t gyro_x;
  int16_t gyro_y;
  int16_t gyro_z;
  uint8_t gyro_ready;
  uint8_t core3_status;
  // 64..80
  uint16_t core3_tile_mask;
  uint8_t core3_age_frames;
  uint8_t h9_state;
  int16_t temp_dc;
  int16_t dir_diff_pls;
  uint32_t sad_valid_lo;
  uint32_t sad_valid_hi;
  // 80..276
  uint32_t sad_taps[kZafCorrTaps];
  // 276..288
  uint32_t cave_cmd_lo;
  uint32_t cave_cmd_hi;
  uint32_t crc32;  // IEEE 802.3 CRC-32 over bytes [0..284)
};
static_assert(alignof(Gr4AfTraceV1) == 4, "Gr4AfTraceV1 align drift");
static_assert(offsetof(Gr4AfTraceV1, sad_taps) == 80, "sad_taps offset drift");
static_assert(offsetof(Gr4AfTraceV1, cave_cmd_lo) == 276, "cave_cmd_lo offset drift");
static_assert(offsetof(Gr4AfTraceV1, crc32) == 284, "crc32 offset drift");
static_assert(sizeof(Gr4AfTraceV1) == kTraceV1RecordLen, "Gr4AfTraceV1 ABI drift");

}  // namespace gr::gr4

// =============================================================================
// External `gr-af-core` `embedded-abi` exports (Thumb-2, bit 0 == 1 STT_FUNC)
// =============================================================================
extern "C" {
void af_frontier_init(void* st,
                   const gr::gr4::Gr4FrontierCaveConfig* cfg,
                   const gr::gr4::Gr4FrontierCtx* ctx);
gr::gr4::Gr4CaveCmd af_frontier_pre_trigger(void* st,
                                    const gr::gr4::Gr4FrontierFrame* fr);
gr::gr4::Gr4CaveCmd af_frontier_on_trigger(void* st,
                                   const gr::gr4::Gr4FrontierFrame* cached_lv);
gr::gr4::Gr4CaveCmd af_frontier_step(void* st,
                                  const gr::gr4::Gr4FrontierFrame* fr);
uint8_t af_frontier_seqlock(const gr::gr4::Core3SeqlockRead* attempts,
                         uint8_t n_attempts,
                         uint32_t cur_frame_id,
                         uint16_t min_score_q15,
                         bool fast_pan,
                         const uint16_t* roi_q16,
                         gr::gr4::Core3PriorQ16* out);
uint32_t af_frontier_state_bytes(void);

// External stock GR IV v1.21 A7RTOS routines (ARM32, bit 0 == 0 STT_FUNC).
uint32_t AfLensControl_MoveFocus(void* alc,
                                 uint32_t owner_id,
                                 uint16_t steps,
                                 uint16_t pps,
                                 uint32_t dir);
uint32_t AfLensControl_StopFocus(void* alc, uint32_t owner_id);
uint32_t AfLensControl_SetNoOvershoot(void* alc, uint32_t disable);
uint32_t AfLensControl_SetFocusCtrlMode(void* alc, uint16_t mode);
uint16_t AfLensControl_GetMaxFocusPps(void* alc);
int16_t AfLensControl_GetDirDiff(void* alc, uint16_t pps);
uint32_t LiveViewControl_CompletionAck(void* lvc, uint32_t ok, uint32_t arg2);
uint32_t LiveViewControl_RequestModeSwitch(void* lvc,
                                           uint32_t r1,
                                           uint32_t r2,
                                           uint32_t r3);
uint32_t Cvcs_IsContrastAfSensorMode(const void* cvcs);
uint32_t Cvcs_ConvertDefectReadoutMode(void* cvcs, uint32_t sm);

// Caller-owned RW DRAM runtime state used by stock-signature BLX trampolines.
extern gr::gr4::Gr4HookState g_gr4_hook_state;
}
