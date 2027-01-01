// Clean-room freestanding C++17 ABI for the Ricoh GR IV v1.21 (KB636)
// production on-camera AF patch pack (`v1.21-gr4.1`, `P01`..`P23`).
// Zero proprietary firmware bytes, zero VFP/NEON, zero heap, zero writable globals.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "../../cpp/gr4_v121_hooks_abi.hpp"
#include "../../cpp/gr_cave_abi.hpp"

namespace gr::cfw::af {

// =============================================================================
// Shared auto-zeroed kill-switch (`0x5505_84F4..0x5505_8500`, 12 B)
// =============================================================================
inline constexpr uint32_t kKillswMagicVa = 0x550584f4u;
inline constexpr uint32_t kKillswFlagsVa = 0x550584f8u;
inline constexpr uint32_t kKillswFaultVa = 0x550584fcu;
inline constexpr uint32_t kCfwBootMagic = 0x47523431u;  // "GR41"

inline constexpr uint32_t kBitP01ZafStack = 0u;
inline constexpr uint32_t kBitP02ZafConf = 1u;
inline constexpr uint32_t kBitP03ZafCorr = 2u;
inline constexpr uint32_t kBitP04ZafPreSlew = 3u;
inline constexpr uint32_t kBitP05CafInit = 4u;
inline constexpr uint32_t kBitP06CafScan = 5u;
inline constexpr uint32_t kBitP07CafPeakRet = 6u;
inline constexpr uint32_t kBitP08CafWobbleTick = 7u;
inline constexpr uint32_t kBitP09CafWobbleStep = 8u;
inline constexpr uint32_t kBitP10AfcRetrig = 9u;
inline constexpr uint32_t kBitP11Snap = 10u;
inline constexpr uint32_t kBitFence = 11u;  // P12..P17 mandatory actuator fence
inline constexpr uint32_t kBitP18SmallYcc = 12u;
inline constexpr uint32_t kBitP19Tracker = 13u;
inline constexpr uint32_t kBitP20Face = 14u;
inline constexpr uint32_t kBitH2ZafGate = 15u;   // P21..P22 (default OFF)
inline constexpr uint32_t kBitH9LvcRevert = 16u; // P23 (default OFF)
inline constexpr uint32_t kBitF6PreS1 = 17u;     // default OFF
inline constexpr uint32_t kBitF7Pyramid = 18u;   // +F7 raw pyramid on ZafOperation
inline constexpr uint32_t kBitH8Replan = 19u;    // default OFF
inline constexpr uint32_t kBitMasterArmed = 31u;

inline constexpr uint32_t kCfwFlagMaster = 1u << kBitMasterArmed;
inline constexpr uint32_t kCfwFlagFence = 1u << kBitFence;
inline constexpr uint32_t kCfwAfDefaultMask = 0x00007fffu;  // b00..b14
inline constexpr uint32_t kCfwAfAllMask = 0x000fffffu;      // b00..b19

// =============================================================================
// Cached RW SRAM layout (AP=3, 0x14C26, strictly outside 0x5900_0000..0x8000_0000)
// =============================================================================
inline constexpr uint32_t kAfStateBaseVa = 0x58fe0000u;
inline constexpr uint32_t kAfHeaderVa = 0x58fe0000u;       // 128 B
inline constexpr uint32_t kAfHookStateVa = 0x58fe0080u;    // 232 B (g_gr4_hook_state)
inline constexpr uint32_t kAfFrontierVa = 0x58fe0170u;     // 380 B
inline constexpr uint32_t kAfFrontierCap = 380u;
inline constexpr uint32_t kAfTrackerVa = 0x58fe0300u;      // 1,520 B
inline constexpr uint32_t kAfBackendVa = 0x58fe0900u;      // 652 B
inline constexpr uint32_t kAfTrackOutVa = 0x58fe0ba0u;     // 736 B
inline constexpr uint32_t kAfCdafStateVa = 0x58fe0e80u;    // 64 B
inline constexpr uint32_t kAfTrackJmpBufVa = 0x58fe0ec0u;  // 64 B
inline constexpr uint32_t kAfExtStateVa = 0x58fe0f00u;     // 16 B (from 240 B spare)
inline constexpr uint32_t kAfTailCanaryVa = 0x58fe0ff0u;   // 16 B

inline constexpr uint32_t kAfHeaderMagic = 0x47524146u;    // "GRAF"
inline constexpr uint32_t kAfHeaderVersion = 1u;
inline constexpr uint32_t kTrackJmpMagic = 0x544a4d50u;    // "TJMP"
inline constexpr uint32_t kTailCanary0 = 0xc4f15a01u;
inline constexpr uint32_t kTailCanary1 = 0xa7e29b02u;
inline constexpr uint32_t kTailCanary2 = 0x3d846c03u;
inline constexpr uint32_t kTailCanary3 = 0x5e19f004u;

// AF_STAGE_4K (0x58FE_1000..0x58FE_2000): 64-B cache-line-aligned slots w/ 16-B hdr.
inline constexpr uint32_t kAfStageBaseVa = 0x58fe1000u;
inline constexpr uint32_t kStageSad49Va = 0x58fe1000u;     // 256 B (hdr + 224 B)
inline constexpr uint32_t kStageFrameVa = 0x58fe1100u;     // 192 B (hdr + 160 B)
inline constexpr uint32_t kStageZaf49Va = 0x58fe11c0u;     // 192 B (hdr + 168 B + 8 B cntpct)
inline constexpr uint32_t kStageFaceRingVa = 0x58fe1280u;  // 448 B (hdr + 4*96 B)
inline constexpr uint32_t kStageCore3Va = 0x58fe1440u;     // 128 B (hdr + 92 B)
inline constexpr uint32_t kStageTraceVa = 0x58fe14c0u;     // 320 B (hdr + 288 B)
inline constexpr uint32_t kStageMlpTelVa = 0x58fe1600u;    // 128 B (hdr + 64 B)
inline constexpr uint32_t kStageH1RingVa = 0x58fe1680u;    // 64 B  (hdr + 20 B)
inline constexpr uint32_t kStageSnapCacheVa = 0x58fe16c0u; // 64 B  (hdr + 16 B)
inline constexpr uint32_t kStageDiagVa = 0x58fe1700u;      // 64 B  (spare telemetry)
inline constexpr uint32_t kStageCafSnapVa = 0x58fe1740u;   // 192 B (CafProcess-local Zaf49 snapshot)
inline constexpr uint32_t kStageSadSnapVa = 0x58fe1800u;   // 256 B (CafProcess-local Sad49 snapshot)

// Dedicated transient pivot stacks (bottom 4 KiB = canary redzone).
inline constexpr uint32_t kTrkPivotBaseVa = 0x58f58000u;
inline constexpr uint32_t kTrkPivotGuardBytes = 0x1000u;
inline constexpr uint32_t kTrkPivotTopVa = 0x58f6fff0u;
inline constexpr uint32_t kTrkPivotCanary = 0xa5c34f17u;

inline constexpr uint32_t kPyrPivotBaseVa = 0x58ed0000u;
inline constexpr uint32_t kPyrPivotGuardBytes = 0x1000u;
inline constexpr uint32_t kPyrPivotTopVa = 0x58ee7ff0u;
inline constexpr uint32_t kPyrPivotCanary = 0xa5c34f19u;

// =============================================================================
// 40 MHz ARMv7 PL1 CNTPCT timing constants (zero 64-bit division!)
// =============================================================================
inline constexpr uint32_t kCntpctHz = 40000000u;
inline constexpr uint32_t kCntpctPerMs = 40000u;
inline constexpr uint32_t kCntpctPerUs = 40u;
inline constexpr uint32_t kTempRefreshTicks = 4000000u;    // 100 ms (<= 10 Hz)
inline constexpr uint32_t kTempTtlTicks = 40000000u;       // 1.0 s
inline constexpr uint32_t kSnapCacheTtlTicks = 4000000u;   // 100 ms (also cleared on P11 exit)
inline constexpr uint32_t kHbTimeout400HzTicks = 200000u;  // 5.0 ms (2 ticks @ 400 Hz)
inline constexpr uint32_t kHbTimeout200HzTicks = 400000u;  // 10.0 ms (2 ticks @ 200 Hz)
inline constexpr uint32_t kRxTimeout60HzTicks = 1333334u;  // 33.3 ms (2 ticks @ 60 Hz)
inline constexpr uint32_t kRxTimeout30HzTicks = 2666667u;  // 66.7 ms (2 ticks @ 30 Hz)
inline constexpr uint32_t kDutyWindowMs = 10000u;
inline constexpr uint32_t kDutyWindowTicks = 400000000u;   // 10.0 s (fits in u32!)
inline constexpr uint32_t kActiveDutyBudgetMs = 2000u;     // 20%
inline constexpr uint32_t kPreS1DutyBudgetMs = 250u;       // 2.5%
inline constexpr uint32_t kPreS1MinIntervalTicks = 40000000u;  // <= 1 Hz
inline constexpr int32_t kPreS1DeadbandPls = 4;

// =============================================================================
// Stock GR IV v1.21 globals, opcodes & actuator fence bounds
// =============================================================================
inline constexpr uint32_t kStockMtxMapPtrVa = 0x553a1cc8u;
inline constexpr uint32_t kCmdMoveRel = 0x8900u;
inline constexpr uint32_t kCmdMoveAbs = 0x5908u;
inline constexpr uint32_t kCmdMoveInvDist = 0x5906u;
inline constexpr uint32_t kCmdStopFocus = 0x8010u;
inline constexpr uint32_t kCmdSetNoOvershoot = 0x590au;
inline constexpr uint32_t kCmdSetCtrlMode = 0x5928u;
inline constexpr uint32_t kCmdChangeSpeed = 0x8916u;
inline constexpr int32_t kPostZafScanMarginPls = 96;
inline constexpr uint32_t kP02BatchWindowTicks = 2u * kCntpctPerMs;  // 2.0 ms multi-area loop window
inline constexpr uint32_t kAfcDeadbandPctNormal = 18u;
inline constexpr uint32_t kAfcDeadbandPctLowFv = 24u;
inline constexpr uint32_t kAfcBreakImmediatePct = 30u;
inline constexpr uint32_t kAfcBreakYChangePct = 25u;
inline constexpr uint8_t kAfcOobFramesRequired = 5u;
inline constexpr uint32_t kAfcLowFvThreshold = 4096u;
inline constexpr uint32_t kEarlyRevMinTravelPls = 25u;
inline constexpr uint8_t kEarlyRevDropStreak = 3u;
inline constexpr uint32_t kCafMaxAreas = 30u;
inline constexpr uint32_t kCafMaxScanSamples = 512u;

inline constexpr uint32_t kInvDistMax = 0x000f4240u;       // 1,000,000
inline constexpr uint32_t kInvDistSentLo = 0x1ffffe00u;
inline constexpr uint32_t kInvDistSentHi = 0x1ffffffeu;

inline constexpr int32_t kFenceHardMinFloor = -276;
inline constexpr int32_t kFenceHardMaxCeil = 416;
inline constexpr int32_t kFenceBaseMinFloor = -256;
inline constexpr int32_t kFenceBaseMaxCeil = 400;
inline constexpr uint32_t kFenceMaxStepPls = 692u;
inline constexpr int16_t kColdTempDc = 50;                 // <= 5.0 C
inline constexpr int16_t kThermalReleaseDc = 400;          // <= 40.0 C (2.0 C hysteresis)
inline constexpr int16_t kThermalCutoutDc = 420;           // >= 42.0 C
inline constexpr uint16_t kQuietCapPps = 120u;

// PhaseConf-MLP operating_gr4 thresholds; noise_floor_per_px = 1 matches stock
// ZafContrast low-light scaling (0.55..0.96/px at 0x53ee3100/0x53ee3150).
inline constexpr uint8_t kMlpDefaultMinConfQ8 = 126u;
inline constexpr uint8_t kMlpDefaultMaxFlipQ7 = 32u;
inline constexpr uint16_t kMlpDefaultNoiseFloorPerPx = 1u;

// CfwAfHeader.flags bits.
enum HdrFlags : uint32_t {
  kHdrTrkInited = 1u << 0,
  kHdrTrkCanaryPainted = 1u << 1,
  kHdrPyrCanaryPainted = 1u << 2,
  kHdrThermalLatched = 1u << 3,
  kHdrTierBFresh = 1u << 4,
  kHdrTrackingActive = 1u << 5,
  kHdrLastWakeDemand = 1u << 6,
  kHdrTempValid = 1u << 7,
  kHdrHasLastDir = 1u << 8,
  kHdrRevIdleAnchored = 1u << 9,
  // Read by fence_submit_move/P16; no production writer while b17 (+F6 pre-S1)
  // stays shadow-only (set by the future active pre-S1 driver and U05 tests).
  kHdrPreS1InFlight = 1u << 10,
  kHdrLastRxSeen = 1u << 11,
  kHdrLastHbSeen = 1u << 12,
  kHdrLastWasBusy = 1u << 13,
  // Set by P07/P11 while arming same-flank SetNoOvershoot(1) for the imminent
  // single move; prevents fence_submit_move from clearing no_ov pre-submit.
  kHdrNoOvArmed = 1u << 14,
  // Deferred SetNoOvershoot(0) restore: cleared once [lfc+0xCC] == 0 so the
  // async LFC worker (0x539578c4) never sees [lfc+0x269] flipped mid-move.
  kHdrNoOvPendingClear = 1u << 15,
  // Previous committed far-dir move ran with overshoot enabled (primary leg 1,
  // near-return leg 0), so either next direction waits for reversal settle.
  kHdrLastHadOv = 1u << 16,
};

struct CfwAfHeader {
  uint32_t magic;                  // +0x00
  uint32_t version;                // +0x04
  volatile uint32_t init_state;    // +0x08 (0=uninit, 1=initing, 2=ready)
  volatile uint32_t flags;         // +0x0C (HdrFlags)
  uint32_t last_rx_seq;            // +0x10
  uint32_t last_hb_seq;            // +0x14
  uint64_t last_rx_cntpct;         // +0x18
  uint64_t last_hb_cntpct;         // +0x20
  uint64_t cached_temp_cntpct;     // +0x28
  uint64_t last_temp_try_cntpct;   // +0x30
  uint64_t duty_last_cntpct;       // +0x38
  uint64_t rev_idle_cntpct;        // +0x40
  uint64_t pre_s1_last_cntpct;     // +0x48
  uint64_t last_frontier_cmd;      // +0x50
  int16_t cached_temp_dc;          // +0x58
  uint16_t duty_used_ms;           // +0x5A
  uint16_t pre_s1_duty_ms;         // +0x5C
  uint8_t last_drive_dir;          // +0x5E
  volatile uint8_t temp_busy;      // +0x5F
  volatile uint8_t fence_lock;     // +0x60
  volatile uint8_t pyr_active;     // +0x61
  uint16_t vision_hz;              // +0x62 (0/60 -> 60 Hz, 30 -> 30 Hz)
  uint16_t af_tick_hz;             // +0x64 (0/400 -> 400 Hz, 200 -> 200 Hz)
  uint16_t temp_seq;               // +0x66 (even/odd seqlock for temp read)
  uint32_t h11_frame_id;           // +0x68
  uint32_t fence_rejects;          // +0x6C
  uint32_t fence_clamps;           // +0x70
  uint32_t tier_b_drops;           // +0x74
  uint32_t fault_count;            // +0x78
  uint32_t doorbell_va;            // +0x7C (0 = disabled; optional snrtos MMIO)
};
static_assert(sizeof(CfwAfHeader) == 128, "CfwAfHeader must be 128 B");
static_assert(offsetof(CfwAfHeader, pyr_active) == 0x61, "pyr_active offset drift");
static_assert(offsetof(CfwAfHeader, cached_temp_dc) == 0x58, "cached_temp_dc offset drift");
static_assert(offsetof(CfwAfHeader, duty_used_ms) == 0x5a, "duty_used_ms offset drift");

struct TrackJmpBuf {
  uint32_t r0_self;    // +0x00
  uint32_t r1_req;     // +0x04
  uint32_t r4_r11[8];  // +0x08..+0x28
  uint32_t sp_svc;     // +0x28
  uint32_t lr;         // +0x2C
  uint32_t magic;      // +0x30
  uint32_t active;     // +0x34
  uint32_t reserved[2];// +0x38..+0x40
};
static_assert(sizeof(TrackJmpBuf) == 64, "TrackJmpBuf must be 64 B");

struct StageHdr {
  volatile uint32_t seq;
  uint32_t count;
  uint32_t cntpct_lo;
  uint32_t flags;
};
static_assert(sizeof(StageHdr) == 16, "StageHdr must be 16 B");

struct SnapTgtCache {
  uint32_t inv_dist;
  int32_t tgt_pls;
  uint32_t cntpct_lo;
  volatile uint32_t valid;
};
static_assert(sizeof(SnapTgtCache) == 16, "SnapTgtCache must be 16 B");

struct FaceCandEntry {
  int32_t x;
  int32_t y;
  int32_t w;
  int32_t h;
  uint16_t x0_q16;
  uint16_t y0_q16;
  uint16_t x1_q16;
  uint16_t y1_q16;
  uint16_t score_q16;
  uint8_t kind;   // 0=Face, 1=Head, 2=Person
  uint8_t valid;
  uint8_t reserved[68];
};
static_assert(sizeof(FaceCandEntry) == 96, "FaceCandEntry must be 96 B");

// Auxiliary locks/counters in AF_STATE_4K spare (0x58FE_0F00..0x58FE_0F40),
// auto-zeroed by boot_gate; preserves CfwAfHeader's 128 B ABI and leaves 176 B
// spare before kAfTailCanaryVa (0x58FE_0FF0).
struct CfwAfExtState {
  volatile uint8_t h11_poll_lock;  // +0x00 (serializes P08/P19 poll_h11_tier_b)
  uint8_t zaf_bound_active;        // +0x01 (1 = bounded post-ZAF scan window armed)
  uint8_t scan_drop_streak;        // +0x02 (consecutive strictly falling FV samples)
  uint8_t scan_rev_fired;          // +0x03 (1 = early reversal fired this pass)
  int32_t zaf_target_pls;          // +0x04 (ZAF estimated target pulse from P04)
  int32_t scan_start_pos;          // +0x08 (focus pulse at scan pass start)
  uint32_t scan_peak_fv;           // +0x0C (max real FV observed in current pass)
  uint32_t scan_prev_fv;           // +0x10 (previous tick real FV in current pass)
  uint32_t p02_frame_cntpct_lo;    // +0x14 (2 ms multi-area batch anchor for P02)
  uint8_t p02_any_pass;            // +0x18 (1 = any area passed MLP in batch)
  uint8_t afc_hold_latched;        // +0x19 (0=unlatched, 1=holding, 2=released until P07 lock)
  uint8_t afc_oob_streak;          // +0x1A (consecutive out-of-band AF-C frames)
  uint8_t scan_has_start;          // +0x1B (1 = scan_start_pos initialized)
  uint32_t afc_locked_fv;          // +0x1C (latched CDAF FV on AF-C lock)
  uint32_t afc_locked_y;           // +0x20 (latched CDAF brightness Y on AF-C lock)
  int32_t afc_locked_pos;          // +0x24 (latched lens pulse on AF-C lock)
  uint32_t scan_last_idx;          // +0x28 (last [caf+0x85a0] to detect pass reset)
  uint32_t p06_last_fv;            // +0x2C (latest real CDAF FV from P06)
  uint32_t p06_last_y;             // +0x30 (latest real CDAF Y from P06)
  uint32_t scan_start_fv;          // +0x34 (first non-zero FV at pass start; guards climbed peaks)
  uint8_t afc_settle_frames;       // +0x38 (post-latch frames seen; ratchets upward FV for 2 frames)
  uint8_t reserved[7];             // +0x39..+0x40
};
static_assert(sizeof(CfwAfExtState) == 64, "CfwAfExtState must be 64 B");

struct StageDiag {
  uint32_t last_cdaf_flags;     // +0x00
  uint32_t cdaf_fv_hi_hint;     // +0x04 (test/HIL-only; 0 in prod => real m_ardwContrastDataH/V)
  uint32_t cdaf_fv_lo_hint;     // +0x08 (test/HIL-only; 0 in prod)
  uint32_t cdaf_sd_hint;        // +0x0C (test/HIL-only; 0 in prod => adaptive max(10, fv>>5))
  int32_t afc_err_q16_hint;     // +0x10 (test/HIL-only; 0 in prod => live CDAF FV hold)
  uint32_t early_reversals;     // +0x14
  uint32_t snap_skips;          // +0x18
  uint32_t snap_cache_hits;     // +0x1C
  uint32_t pyr_runs;            // +0x20
  uint32_t trk_runs;            // +0x24
  uint32_t p18_publishes;       // +0x28
  uint32_t p18_rejects;         // +0x2C
  uint32_t p10_suppressed;      // +0x30
  uint32_t p09_suppressed;      // +0x34
  uint16_t last_trk_x;          // +0x38
  uint16_t last_trk_y;          // +0x3A
  uint8_t last_trk_state;       // +0x3C
  uint8_t last_trk_regime;      // +0x3D
  uint8_t last_p04_rejected;    // +0x3E
  uint8_t last_p07_skipped;     // +0x3F (1 = inside deadband; H7 skipped, stock finalized)
};
static_assert(sizeof(StageDiag) == 64, "StageDiag must be 64 B");

// Exact mirror of `af/core/src/whole_system/cdaf_q16.rs`.
struct CdafQ16Sample {
  uint32_t fv_hi;
  uint32_t fv_lo;
  uint32_t noise_sd;
  int16_t pos_steps;
  uint16_t max_shoulder_steps;
};
static_assert(sizeof(CdafQ16Sample) == 16, "CdafQ16Sample ABI drift");

struct DeadbandQ16Params {
  uint32_t r_std_q16;
  uint32_t r_crit_q16;
  uint32_t sigma_q16;
  uint32_t step_unit_q16;
  uint32_t backlash_q16;
  uint8_t tracking_motion;
  uint8_t reserved[3];
};
static_assert(sizeof(DeadbandQ16Params) == 24, "DeadbandQ16Params ABI drift");

// Compact C-ABI candidate & request passed to `TRACKER_RO_EXT` (`tracker_shim.rs`).
struct TrkCandC {
  uint16_t x0_q16;
  uint16_t y0_q16;
  uint16_t x1_q16;
  uint16_t y1_q16;
  uint16_t score_q16;
  uint8_t kind;  // 0=Face, 1=Head, 2=Person
  uint8_t reserved;
};
static_assert(sizeof(TrkCandC) == 12, "TrkCandC ABI drift");

struct TrkReqC {
  const uint8_t* luma;
  uint32_t luma_len;
  uint16_t width;
  uint16_t height;
  uint16_t stride;
  uint16_t tap_x_q16;
  uint16_t tap_y_q16;
  uint16_t n_cands;
  uint32_t dt_us;
  TrkCandC cands[8];
  uint16_t out_x_q16;
  uint16_t out_y_q16;
  uint8_t out_state;
  uint8_t out_regime;
  uint16_t out_reserved;
};
static_assert(sizeof(TrkReqC) == 128, "TrkReqC ABI drift");

}  // namespace gr::cfw::af
