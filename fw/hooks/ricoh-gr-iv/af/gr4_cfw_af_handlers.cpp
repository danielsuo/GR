// Clean-room freestanding C++17 (Thumb-2, soft-float, 0 VFP/NEON, 0 heap,
// 0 writable globals, 0 64-bit division) production AF handlers (`P01`..`P23`)
// for Ricoh GR IV v1.21 (`v1.21-gr4.1`).

#include <stddef.h>
#include <stdint.h>

#include "gr4_cfw_af_abi.hpp"

using namespace gr::cfw::af;
using namespace gr::gr4;

#define AF_EXPORT __attribute__((used, visibility("default")))

extern "C" {

// Stock ARM32 routines (declared %function in gr4_cfw_af_tramp.S).
uint32_t stock_ZafWaveData_SelectStackCount(uint8_t* zwd, uint32_t allow_stall);
uint32_t stock_ZafContrast_EvaluateContrastGate(uint8_t* self,
                                                const uint16_t* wave_l,
                                                const uint16_t* wave_r,
                                                uint32_t count);
void stock_ZafCorrelation_Run(uint8_t* zaf_corr, const uint16_t* wave_l,
                              const uint16_t* wave_r, uint32_t len);
uint32_t stock_CafProcess_ZafPreSlew(uint8_t* caf);
void stock_CafProcess_SearchContrastAfInit(uint8_t* caf);
void stock_CafProcess_Scanning(uint8_t* caf, uint32_t r1, uint16_t* next_state);
void stock_CafProcess_StopScan(uint8_t* caf);
void stock_CafProcess_PeakReturn(uint8_t* caf, uint32_t r1,
                                 uint16_t* next_state);
uint32_t stock_CafProcess_WobbleGate(uint8_t* caf);
uint32_t stock_CafProcess_WobbleStep(uint8_t* caf, uint32_t r1);
void stock_CafProcess_AfcRetrigger(uint8_t* caf, uint32_t r1, uint32_t r2,
                                   uint32_t r3, uint32_t a4, uint32_t a5);
uint32_t stock_OtherafProcess_Snap(uint8_t* oaf);
uint32_t stock_OtherafProcess_AcquireOwner(uint8_t* oaf);
void stock_OtherafProcess_FinishNotify(uint8_t* oaf);
int32_t stock_OtherafProcess_GetSnapDist(uint8_t* oaf);
void stock_AfNotify_Send(void* notify_obj, uint32_t ev, uint32_t owner,
                         uint32_t arg);
uint32_t stock_LensFocusControl_SubmitCmd(uint8_t* lfc, uint32_t r1,
                                          uint32_t cmd, uint32_t r3,
                                          uint32_t a4, uint32_t a5);
uint32_t stock_LensFocusControl_CtrlCmd(uint8_t* lfc, uint32_t cmd, uint32_t r2,
                                        uint32_t r3, uint32_t a4);
uint32_t stock_LensCalc_GetModeFlag(void* calc);
uint32_t stock_LensCalc_DistToInvDist(void* calc, int32_t dist);
int32_t stock_LensCalc_InvDistToPulse(void* calc, uint32_t inv_dist,
                                      uint32_t r2, uint32_t mode);
void stock_LiveViewProcess_SmallYccDispatch(uint8_t* lvp, uint8_t* frame_desc);
uint32_t stock_FaceDetect_GetSerchMainFace(uint8_t* self, uint32_t r1,
                                           uint32_t r2, uint32_t r3,
                                           uint32_t a4, uint32_t a5,
                                           uint32_t a6);
uint32_t stock_Cvcs_IsContrastAfSensorMode(const uint8_t* cvcs);
uint32_t stock_LiveViewControl_RequestModeSwitch(void* lvc, uint32_t r1,
                                                 uint32_t r2, uint32_t r3);
uint32_t stock_Mutex_IsOwnedByCurrentTask(void* mtx);
uint32_t stock_Mutex_Lock(void* mtx, uint32_t tmout);
void stock_Mutex_Unlock(void* mtx);
int32_t stock_TempData_ReadDc(void* temp_holder);

// HOOKS_RO_EXT (`gr4_v121_hooks.cpp` + `gr4_cfw_af_mlp.cpp`).
uint32_t gr4_hook_init(Gr4HookState* hs, void* ctrl_state, uint32_t ctrl_cap,
                       const Gr4FrontierCaveConfig* cfg,
                       const Gr4FrontierCtx* ctx);
Gr4CaveCmd gr4_hook_pre_s1(Gr4HookState* hs, void* ctrl_state,
                           const Gr4FrontierFrame* fr);
Gr4CaveCmd gr4_hook_on_s1(Gr4HookState* hs, void* ctrl_state,
                          const Gr4FrontierFrame* cached_lv, uint32_t now_us);
Gr4CaveCmd gr4_hook_step(Gr4HookState* hs, void* ctrl_state,
                         const Gr4FrontierFrame* fr, uint32_t now_us);
uint32_t gr4_h1_read_zaf_ring(const uint8_t* zwd, uint8_t target_n,
                              uint8_t flags, Gr4H1RingSummary* out);
uint32_t gr4_h2_is_caf_zaf_gate(const uint8_t* cvcs);
uint32_t gr4_h3_export_sad49(const uint8_t* zaf_corr,
                             const uint8_t* zaf_contrast, Gr4H3SadExport* out);
uint32_t gr4_h7_prepare_move(Gr4HookState* hs, void* alc,
                             const Gr4H7MoveReq* req, Gr4H7MovePlan* out);
uint32_t gr4_h9_lvc_revert_blx(void* lvc, uint32_t r1, uint32_t r2,
                               uint32_t r3);
uint32_t gr4_h11_read_seqlock(Gr4HookState* hs,
                              const volatile uint32_t* ipc_page,
                              const Gr4H11Req* req, Core3PriorQ16* out);
uint32_t gr4_h11_publish_small_ycc(volatile uint32_t* ipc_page,
                                   const uint8_t* frame_obj,
                                   const Gr4H11FrameMeta* meta);
uint32_t gr4_cfw_phase_conf_eval(const uint16_t* wave_l, const uint16_t* wave_r,
                                 uint32_t count, uint32_t left_diff,
                                 uint32_t right_diff,
                                 const gr::hooks::ZafConfConfig* cfg,
                                 gr::hooks::ZafConfTelemetry* tel);

// AF_CDAF_RO_EXT (`af/core/src/whole_system/cdaf_q16.rs` + pivot asm).
void af_cdaf_q16_reset(void* st, uint8_t seated_dir,
                       uint16_t max_shoulder_steps);
uint32_t af_cdaf_q16_observe(void* st, const CdafQ16Sample* sample);
uint32_t af_cdaf_q16_should_retrigger(void* st, int32_t error_q16,
                                      const DeadbandQ16Params* params);
uint32_t af_cdaf_q16_deadband(const DeadbandQ16Params* params);
uint32_t af_cdaf_q16_thermal_check(void* st, uint32_t now_ms, uint32_t drive_ms,
                                   uint32_t commit);
uint32_t gr4_cfw_pyr_pivot_call(const uint16_t* wave_l, const uint16_t* wave_r,
                                uint32_t len, const uint8_t* zaf_corr);

// PYRAMID_RO_EXT (`0x5441_2000`, Thumb-2).
void af_frontier_raw_pyramid(const void* raw, const Gr4FrontierZaf49* base,
                             uint16_t subj_mask, uint8_t mode_flags,
                             Gr4FrontierZaf49* out);

// TRACKER_RO_EXT (`0x5441_A000`, Thumb-2).
uint32_t gr4_trk_init(void* trk, void* backend);
uint32_t gr4_trk_select_tap(void* trk, void* backend, void* out_slot,
                            TrkReqC* req);
uint32_t gr4_trk_step(void* trk, void* backend, void* out_slot, TrkReqC* req);

void* memset(void* dst, int c, size_t n);
void* memcpy(void* dst, const void* src, size_t n);

// Non-inlined PL1 40 MHz CNTPCT reader (also gives Unicorn a single clean
// deterministic clock hook while exercising real `mrrc p15, 0, r0, r1, c14`).
AF_EXPORT __attribute__((noinline)) uint64_t gr4_cfw_read_cntpct() {
  uint32_t lo = 0u;
  uint32_t hi = 0u;
  asm volatile("isb\n\tmrrc p15, 0, %0, %1, c14" : "=r"(lo), "=r"(hi) :: "memory");
  return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

}  // extern "C"

namespace {

// 4-col stock GR IV v1.21 LensFocusControl limits [GR3, GR3x, GR4, GR4_mono/hdf].
constexpr uint16_t kMaxSlewPps[4] = {1500u, 2000u, 2500u, 2500u};
constexpr uint16_t kMinPps[4] = {100u, 60u, 60u, 60u};
constexpr uint16_t kColdCapPps[4] = {1000u, 1000u, 1500u, 1500u};
constexpr uint16_t kThermalHotCapPps[4] = {1000u, 1000u, 1200u, 1200u};
constexpr uint32_t kRevSettleTicks[4] = {
    10u * kCntpctPerMs, 10u * kCntpctPerMs,
    5u * kCntpctPerMs,  5u * kCntpctPerMs,
};

// Default quantized `FrontierTune::DEFAULT` + `FrontierCtx::DEFAULT` (GR IV).
constexpr Gr4FrontierCaveConfig kDefaultFrontierCfg = {
    {
        159u,  // pooled_c_q6: round(2.48 * 64)
        245u,  // tile_c_q6: round(3.833 * 64)
        502u,  // cdaf_prom_q6: round(7.839 * 64)
        252u,  // slew_damp_q8: round(0.985 * 256)
        188u,  // stack_scale_q8: round(0.735 * 256)
        103u,  // sprt_lock_q8: round(0.4038 * 256)
        194u,  // periodic_sec_q8: round(0.7586 * 256)
        115u,  // fg_ratio_q8: round(0.4491 * 256)
        10u,   // flyby_step_p
        41,    // sm23_ev_q4: round(2.563 * 16)
        102u,  // kalman_gate_q6: round(1.60 * 64)
        115u,  // kalman_lead_q7: round(0.90 * 128)
    },
    128u,  // alpha_q8 = 0.5
    Gr4FrontierRung::F5VisionPrior,
    true,  // fail-safe cold until first fresh T_dC > 50
};

constexpr Gr4FrontierCtx kDefaultFrontierCtx = {
    -80,    // inf_pulse
    80,     // max_scan_opt
    72u,    // s2_lag_q2
    false,  // macro_mode
    false,  // l1_unlocked (default OFF; enabled only with b15)
};

// Exact `#[repr(C)]` mirror of `af/core/src/readout.rs::PhaseRawStrips` (9,524 B).
struct PhaseRawStripsC {
  uint32_t left_sum[9 * 128];
  uint32_t right_sum[9 * 128];
  uint32_t left_clip[9][4];
  uint32_t right_clip[9][4];
  uint16_t k_pd_q6;
  uint16_t clip_u16;
  uint16_t effective_age_q2;
  uint16_t in_box_mask;
  uint8_t strip_w;
  uint8_t roi_w;
  uint8_t half_lag_pad;
  uint8_t max_lag;
  uint8_t rpt_full;
  uint8_t rpt_active;
  uint8_t stack_n;
  uint8_t stacked_slots;
  uint8_t valid_ring_slots;
  uint8_t pad[3];
};
static_assert(sizeof(PhaseRawStripsC) == 9524, "PhaseRawStripsC size drift");

inline void dmb_ish() { asm volatile("dmb ish" ::: "memory"); }
inline void dmb_sy() { asm volatile("dmb sy" ::: "memory"); }
inline void dsb_sy() { asm volatile("dsb sy" ::: "memory"); }

inline bool is_aligned4(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
}
inline bool is_aligned2(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 1u) == 0u;
}

inline bool is_mapped_dram(const void* p, uint32_t len) {
  const uint32_t va = reinterpret_cast<uintptr_t>(p);
  return va >= 0x55000000u && va < 0x80000000u && len <= (0x80000000u - va);
}

inline uint8_t rd_u8(const uint8_t* p, uint32_t off) {
  return *reinterpret_cast<const volatile uint8_t*>(p + off);
}
inline uint16_t rd_u16(const uint8_t* p, uint32_t off) {
  return *reinterpret_cast<const volatile uint16_t*>(p + off);
}
inline uint32_t rd_u32(const uint8_t* p, uint32_t off) {
  return *reinterpret_cast<const volatile uint32_t*>(p + off);
}
inline int32_t rd_i32(const uint8_t* p, uint32_t off) {
  return static_cast<int32_t>(rd_u32(p, off));
}
inline void wr_u8(uint8_t* p, uint32_t off, uint8_t v) {
  *reinterpret_cast<volatile uint8_t*>(p + off) = v;
}
inline void wr_u16(uint8_t* p, uint32_t off, uint16_t v) {
  *reinterpret_cast<volatile uint16_t*>(p + off) = v;
}

inline volatile uint32_t* ks_magic() {
  return reinterpret_cast<volatile uint32_t*>(kKillswMagicVa);
}
inline volatile uint32_t* ks_flags() {
  return reinterpret_cast<volatile uint32_t*>(kKillswFlagsVa);
}
inline volatile uint32_t* ks_fault() {
  return reinterpret_cast<volatile uint32_t*>(kKillswFaultVa);
}
inline CfwAfHeader* af_hdr() {
  return reinterpret_cast<CfwAfHeader*>(kAfHeaderVa);
}
inline CfwAfExtState* af_ext() {
  return reinterpret_cast<CfwAfExtState*>(kAfExtStateVa);
}
// 176 B payload inside the 192 B kStageZaf49Va slot (16 B StageHdr + 168 B
// Gr4FrontierZaf49 + 8 B full 64-bit PL1 CNTPCT timestamp, tear-free).
struct Zaf49Stamped {
  Gr4FrontierZaf49 zaf;
  uint64_t cntpct;
};
static_assert(sizeof(Zaf49Stamped) == 176, "Zaf49Stamped must fit 192 B slot");
inline Gr4HookState* af_hs() {
  return reinterpret_cast<Gr4HookState*>(kAfHookStateVa);
}
inline void* af_ctrl() { return reinterpret_cast<void*>(kAfFrontierVa); }
inline void* af_cdaf() { return reinterpret_cast<void*>(kAfCdafStateVa); }
inline StageDiag* af_diag() {
  return reinterpret_cast<StageDiag*>(kStageDiagVa);
}
inline volatile uint32_t* tail_canary() {
  return reinterpret_cast<volatile uint32_t*>(kAfTailCanaryVa);
}

inline void atomic_or_u32(volatile uint32_t* addr, uint32_t mask) {
  uint32_t old_v, st;
  asm volatile(
      "1: ldrex %0, [%2]\n\t"
      "   orr   %0, %0, %3\n\t"
      "   strex %1, %0, [%2]\n\t"
      "   cmp   %1, #0\n\t"
      "   bne   1b\n\t"
      "   dmb   ish"
      : "=&r"(old_v), "=&r"(st)
      : "r"(addr), "r"(mask)
      : "cc", "memory");
}

inline void atomic_bic_u32(volatile uint32_t* addr, uint32_t mask) {
  uint32_t old_v, st;
  asm volatile(
      "1: ldrex %0, [%2]\n\t"
      "   bic   %0, %0, %3\n\t"
      "   strex %1, %0, [%2]\n\t"
      "   cmp   %1, #0\n\t"
      "   bne   1b\n\t"
      "   dmb   ish"
      : "=&r"(old_v), "=&r"(st)
      : "r"(addr), "r"(mask)
      : "cc", "memory");
}

inline bool atomic_cas_u32(volatile uint32_t* addr, uint32_t expected,
                           uint32_t desired) {
  uint32_t old_v, st;
  asm volatile(
      "1: ldrex %0, [%2]\n\t"
      "   cmp   %0, %3\n\t"
      "   bne   2f\n\t"
      "   strex %1, %4, [%2]\n\t"
      "   cmp   %1, #0\n\t"
      "   bne   1b\n\t"
      "   dmb   ish\n\t"
      "   b     3f\n\t"
      "2: clrex\n\t"
      "   movs  %1, #1\n\t"
      "3:"
      : "=&r"(old_v), "=&r"(st)
      : "r"(addr), "r"(expected), "r"(desired)
      : "cc", "memory");
  return st == 0u;
}

inline bool try_lock_u8(volatile uint8_t* addr) {
  uint32_t old_v, st;
  asm volatile(
      "1: ldrexb %0, [%2]\n\t"
      "   cmp    %0, #0\n\t"
      "   bne    2f\n\t"
      "   movs   %0, #1\n\t"
      "   strexb %1, %0, [%2]\n\t"
      "   cmp    %1, #0\n\t"
      "   bne    1b\n\t"
      "   dmb    ish\n\t"
      "   b      3f\n\t"
      "2: clrex\n\t"
      "   movs   %1, #1\n\t"
      "3:"
      : "=&r"(old_v), "=&r"(st)
      : "r"(addr)
      : "cc", "memory");
  return st == 0u;
}

inline void unlock_u8(volatile uint8_t* addr) {
  dmb_ish();
  *addr = 0u;
  dmb_ish();
}

void latch_fault(uint32_t fault_mask, uint32_t clear_mask) {
  atomic_bic_u32(ks_flags(), clear_mask);
  atomic_or_u32(ks_fault(), fault_mask);
  CfwAfHeader* h = af_hdr();
  if (h->init_state == 2u && h->magic == kAfHeaderMagic) {
    h->fault_count += 1u;
  }
}

inline bool canary_ok() {
  const volatile uint32_t* c = tail_canary();
  return c[0] == kTailCanary0 && c[1] == kTailCanary1 &&
         c[2] == kTailCanary2 && c[3] == kTailCanary3;
}

inline bool canary_zero() {
  const volatile uint32_t* c = tail_canary();
  return c[0] == 0u && c[1] == 0u && c[2] == 0u && c[3] == 0u;
}

void paint_guard(uint32_t base_va, uint32_t bytes, uint32_t pattern) {
  volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(base_va);
  const uint32_t n = bytes >> 2;
  for (uint32_t i = 0u; i < n; ++i) p[i] = pattern;
  dmb_ish();
}

bool check_guard(uint32_t base_va, uint32_t bytes, uint32_t pattern) {
  const volatile uint32_t* p =
      reinterpret_cast<const volatile uint32_t*>(base_va);
  const uint32_t n = bytes >> 2;
  for (uint32_t i = 0u; i < n; ++i) {
    if (p[i] != pattern) return false;
  }
  return true;
}

inline uint32_t seq_begin(StageHdr* sh) {
  const uint32_t even = sh->seq & ~1u;
  sh->seq = even + 1u;
  dmb_ish();
  return even + 2u;
}

inline void seq_end(StageHdr* sh, uint32_t next_even, uint32_t cntpct_lo) {
  sh->cntpct_lo = cntpct_lo;
  sh->count += 1u;
  dmb_ish();
  sh->seq = next_even;
  dmb_ish();
}

// Bounded (<= 2 tries) tear-free SMP seqlock reader for AF_STAGE_4K slots.
__attribute__((noinline))
bool seq_read_slot(uint32_t slot_va, void* dst, uint32_t len,
                   uint32_t* flags_out, uint32_t* cntpct_lo_out = nullptr) {
  const auto* sh = reinterpret_cast<const volatile StageHdr*>(slot_va);
  for (uint32_t attempt = 0u; attempt < 2u; ++attempt) {
    const uint32_t s0 = sh->seq;
    if ((s0 & 1u) != 0u) continue;
    dmb_ish();
    const uint32_t cnt = sh->count;
    const uint32_t fl = sh->flags;
    const uint32_t ts_lo = sh->cntpct_lo;
    if (cnt > 0u && dst != nullptr && len > 0u) {
      memcpy(dst, reinterpret_cast<const void*>(slot_va + sizeof(StageHdr)),
             len);
    }
    dmb_ish();
    if (sh->seq == s0) {
      if (cnt == 0u) return false;
      if (flags_out != nullptr) *flags_out = fl;
      if (cntpct_lo_out != nullptr) *cntpct_lo_out = ts_lo;
      return true;
    }
  }
  return false;
}

inline uint64_t sat_sub_u64(uint64_t a, uint64_t b) {
  return (a >= b) ? (a - b) : 0u;
}

inline uint32_t ticks_to_ms_capped(uint64_t dt, uint32_t cap_ms,
                                   uint32_t cap_ticks) {
  if (dt >= static_cast<uint64_t>(cap_ticks)) return cap_ms;
  return static_cast<uint32_t>(dt) / kCntpctPerMs;
}

// Exact `(v / d) mod 2^32` using only 32-bit arithmetic (zero __aeabi_uldivmod),
// given `2^32 = q32 * d + r32` with `(d - 1) * r32 + (d - 1) <= UINT32_MAX`.
// Avoids non-power-of-2 jumps every 2^32 CNTPCT ticks (~107.4 s @ 40 MHz).
__attribute__((noinline))
uint32_t div_u64_u32_lo(uint64_t v, uint32_t d, uint32_t q32, uint32_t r32) {
  const uint32_t hi = static_cast<uint32_t>(v >> 32);
  const uint32_t lo = static_cast<uint32_t>(v);
  const uint32_t hi_q = hi / d;
  const uint32_t hi_r = hi - hi_q * d;
  const uint32_t lo_q = lo / d;
  const uint32_t lo_r = lo - lo_q * d;
  return hi * q32 + hi_q * r32 + lo_q + ((hi_r * r32 + lo_r) / d);
}

inline uint32_t now_lo_us(uint64_t now) {
  // 2^32 = 107_374_182 * 40 + 16.
  return div_u64_u32_lo(now, kCntpctPerUs, 107374182u, 16u);
}

inline uint32_t now_lo_ms(uint64_t now) {
  // 2^32 = 107_374 * 40_000 + 7_296.
  return div_u64_u32_lo(now, kCntpctPerMs, 107374u, 7296u);
}

inline uint8_t* alc_from_owner(const uint8_t* obj) {
  if (obj == nullptr || !is_aligned4(obj)) return nullptr;
  uint8_t* alc = reinterpret_cast<uint8_t*>(rd_u32(obj, 0x4cu));
  return (alc != nullptr && is_aligned4(alc)) ? alc : nullptr;
}

inline uint8_t* lfc_from_alc(const uint8_t* alc) {
  if (alc == nullptr || !is_aligned4(alc)) return nullptr;
  uint8_t* lfc = reinterpret_cast<uint8_t*>(rd_u32(alc, 0x0cu));
  return (lfc != nullptr && is_aligned4(lfc)) ? lfc : nullptr;
}

struct LfcBounds {
  uint8_t idx;
  int32_t hmin;
  int32_t bmin;
  int32_t smin;
  int32_t smax;
  int32_t bmax;
  int32_t hmax;
  int32_t cur;
  uint16_t ov;
  uint8_t busy;
  uint8_t no_ov;
  uint8_t quiet;
};

bool read_valid_lfc(const uint8_t* lfc, LfcBounds* b) {
  if (lfc == nullptr || !is_aligned4(lfc) || !is_mapped_dram(lfc, 0x374u)) {
    return false;
  }
  const uint8_t idx = rd_u8(lfc, 0x78u);
  if (idx > 3u) return false;
  const int32_t hmin = rd_i32(lfc, 0x80u);
  const int32_t bmin = rd_i32(lfc, 0x88u);
  const int32_t smin = rd_i32(lfc, 0x8cu);
  const int32_t bmax = rd_i32(lfc, 0x90u);
  const int32_t smax = rd_i32(lfc, 0x94u);
  const int32_t hmax = rd_i32(lfc, 0x98u);
  const int32_t cur = rd_i32(lfc, 0xb8u);
  if (hmin < kFenceHardMinFloor || hmax > kFenceHardMaxCeil) return false;
  if (bmin < kFenceBaseMinFloor || bmax > kFenceBaseMaxCeil) return false;
  if (!(hmin <= bmin && bmin <= smin && smin < smax && smax <= bmax &&
        bmax <= hmax)) {
    return false;
  }
  if (static_cast<uint32_t>(bmax - bmin) > kFenceMaxStepPls) return false;
  if (cur < hmin || cur > hmax) return false;
  b->idx = idx;
  b->hmin = hmin;
  b->bmin = bmin;
  b->smin = smin;
  b->smax = smax;
  b->bmax = bmax;
  b->hmax = hmax;
  b->cur = cur;
  b->ov = rd_u16(lfc, 0x188u);
  b->busy = rd_u8(lfc, 0xccu);
  b->no_ov = rd_u8(lfc, 0x269u);
  b->quiet = static_cast<uint8_t>(rd_u8(lfc, 0x371u) & 1u);
  return true;
}

// 0-syscall hot-path read of cached_temp_dc (1.0 s TTL, fail-safe cold).
bool read_cached_temp(const CfwAfHeader* h, uint64_t now, int16_t* out_dc) {
  for (uint32_t tries = 0u; tries < 2u; ++tries) {
    const uint16_t s1 = *reinterpret_cast<const volatile uint16_t*>(&h->temp_seq);
    if ((s1 & 1u) != 0u) continue;
    dmb_ish();
    const uint32_t fl = h->flags;
    const int16_t dc = h->cached_temp_dc;
    const uint64_t ts = h->cached_temp_cntpct;
    dmb_ish();
    const uint16_t s2 = *reinterpret_cast<const volatile uint16_t*>(&h->temp_seq);
    if (s1 != s2) continue;
    if ((fl & kHdrTempValid) == 0u) return false;
    if (sat_sub_u64(now, ts) > static_cast<uint64_t>(kTempTtlTicks)) return false;
    *out_dc = dc;
    return true;
  }
  return false;
}

inline bool is_thermal_hot(const CfwAfHeader* h, uint64_t now) {
  if ((h->flags & kHdrThermalLatched) != 0u) return true;
  int16_t temp_dc = 0;
  return read_cached_temp(h, now, &temp_dc) && temp_dc >= kThermalCutoutDc;
}

uint16_t clamp_pps_for_lfc(const CfwAfHeader* h, const LfcBounds& b,
                           uint32_t req_pps, uint64_t now, bool is_pre_s1,
                           bool* clamped) {
  int16_t temp_dc = 0;
  const bool fresh = read_cached_temp(h, now, &temp_dc);
  const bool hot =
      ((h->flags & kHdrThermalLatched) != 0u) ||
      (fresh && temp_dc >= kThermalCutoutDc);
  // Cold-verified at 0x53953610 -> 0x539533a4 (0x5421374c=50 dC, 0x54213660=1500 pps):
  // stock LFC natively enforces the real cold cap before storing [caf+0x6574].
  // Clamping active moves 2500 -> 1500 on !fresh creates a 2-pulse mismatch with
  // PeakReturn's Alc_GetDirDiff table (0x543396e4: 2500->+2, <2200->0). Apply
  // kColdCapPps when temp is confirmed cold (<= 5.0 C) or on speculative pre-S1.
  const bool cold =
      (fresh && temp_dc <= kColdTempDc) || (!fresh && is_pre_s1);
  uint16_t pps_max = hot
                         ? kThermalHotCapPps[b.idx]
                         : (cold ? kColdCapPps[b.idx] : kMaxSlewPps[b.idx]);
  if (b.quiet != 0u && pps_max > kQuietCapPps) pps_max = kQuietCapPps;
  const uint16_t pps_min = kMinPps[b.idx];
  uint32_t out = req_pps;
  if (out < pps_min) out = pps_min;
  if (out > pps_max) out = pps_max;
  if (clamped != nullptr) *clamped = (out != req_pps);
  return static_cast<uint16_t>(out);
}

// <= 10 Hz non-blocking, non-reentrant TMO_POL=0 temperature refresh.
// Static proof: CafProcess (0x53610000..0x53630000) only locks caf+0x15CC and
// caf+0x298 (never [lfc+0x5C]+0x2C), and 0x53770000..0x53790000 never calls
// into CafProcess. Runtime defense-in-depth: LDREXB temp_busy + when
// [mtx+13] == 0 (non-recursive), skip if stock_Mutex_IsOwnedByCurrentTask != 0
// so E_ILUSE can never trip src/Mutex.cpp:252.
void refresh_temp_dc_if_due(const uint8_t* lfc, uint64_t now) {
  if (lfc == nullptr || !is_aligned4(lfc) || !is_mapped_dram(lfc, 0x60u)) return;
  CfwAfHeader* h = af_hdr();
  if (h->last_temp_try_cntpct != 0u &&
      sat_sub_u64(now, h->last_temp_try_cntpct) <
          static_cast<uint64_t>(kTempRefreshTicks)) {
    return;
  }
  const uint32_t mtx_map =
      *reinterpret_cast<const volatile uint32_t*>(kStockMtxMapPtrVa);
  if (mtx_map == 0u) return;
  uint8_t* obj = reinterpret_cast<uint8_t*>(rd_u32(lfc, 0x5cu));
  if (obj == nullptr || !is_aligned4(obj) || !is_mapped_dram(obj, 0x520u)) return;
  uint8_t* mtx = obj + 0x2cu;
  if (rd_i32(mtx, 4u) <= 0) return;  // uninitialized T-Kernel mtxid

  if (!try_lock_u8(&h->temp_busy)) return;
  h->last_temp_try_cntpct = (now == 0u) ? 1u : now;

  // Non-recursive E_ILUSE guard.
  if (rd_u8(mtx, 13u) == 0u && stock_Mutex_IsOwnedByCurrentTask(mtx) != 0u) {
    unlock_u8(&h->temp_busy);
    return;
  }

  if (stock_Mutex_Lock(mtx, 0u /* TMO_POL */) != 0u) {
    uint8_t* holder = reinterpret_cast<uint8_t*>(rd_u32(obj, 0x518u));
    bool got = false;
    int32_t raw_dc = 0;
    if (holder != nullptr && is_aligned4(holder) && is_mapped_dram(holder, 4u)) {
      uint8_t* inner = reinterpret_cast<uint8_t*>(rd_u32(holder, 0u));
      if (inner != nullptr && is_aligned4(inner) && is_mapped_dram(inner, 0x7cu)) {
        raw_dc = stock_TempData_ReadDc(holder);
        got = true;
      }
    }
    stock_Mutex_Unlock(mtx);
    if (got) {
      if (raw_dc < -32768) raw_dc = -32768;
      if (raw_dc > 32767) raw_dc = 32767;
      const int16_t dc = static_cast<int16_t>(raw_dc);
      volatile uint16_t* seq = &h->temp_seq;
      const uint16_t even = static_cast<uint16_t>(*seq & ~1u);
      *seq = static_cast<uint16_t>(even + 1u);
      dmb_ish();
      h->cached_temp_dc = dc;
      h->cached_temp_cntpct = now;
      atomic_or_u32(&h->flags, kHdrTempValid);
      if (dc >= kThermalCutoutDc) {
        atomic_or_u32(&h->flags, kHdrThermalLatched);
        // Clear any staged snap cache immediately on hot transition with full
        // release/acquire ordering (matches clear_snap_cache()).
        SnapTgtCache* sc =
            reinterpret_cast<SnapTgtCache*>(kStageSnapCacheVa + sizeof(StageHdr));
        dmb_ish();
        sc->valid = 0u;
        dmb_ish();
      } else if (dc <= kThermalReleaseDc) {
        atomic_bic_u32(&h->flags, kHdrThermalLatched);
      }
      af_hs()->cold_temp = (dc <= kColdTempDc) ? 1u : 0u;
      dmb_ish();
      *seq = static_cast<uint16_t>(even + 2u);
      dmb_ish();
    }
  }
  unlock_u8(&h->temp_busy);
}

// Caller MUST hold `h->fence_lock`. Anchors reversal-settle on the first
// observed `[lfc+0xCC] == 0`, preserving an already-expired estimated move-done
// timestamp so a reversal arriving seconds later proceeds with 0 ms wait.
// Drains any deferred `SetNoOvershoot(0)` once the async LFC worker is idle
// (preserving true `hs->last_approach_dir`), and returns the single sampled
// `[lfc+0xCC]` byte (1 on invalid `lfc`).
__attribute__((noinline))
uint8_t observe_lfc_busy_locked(uint8_t* lfc, uint64_t now) {
  if (lfc == nullptr || !is_aligned4(lfc) || !is_mapped_dram(lfc, 0xd0u)) {
    return 1u;
  }
  CfwAfHeader* h = af_hdr();
  const uint8_t busy = rd_u8(lfc, 0xccu);
  if (busy != 0u) {
    h->rev_idle_cntpct = now;
    dmb_ish();
    atomic_or_u32(&h->flags, kHdrLastWasBusy);
    atomic_bic_u32(&h->flags, kHdrRevIdleAnchored);
  } else {
    const uint32_t fl = h->flags;
    if ((fl & kHdrLastWasBusy) != 0u && (fl & kHdrRevIdleAnchored) == 0u) {
      const uint8_t idx = rd_u8(lfc, 0x78u);
      const uint32_t settle = kRevSettleTicks[(idx <= 3u) ? idx : 2u];
      // Only re-anchor to `now` when the prior move could still have finished
      // within `< settle` ticks; if `now` is already `>= est_done + settle`,
      // keep the prior `rev_idle_cntpct` so idle moves incur 0 wait.
      if (h->rev_idle_cntpct == 0u || now < h->rev_idle_cntpct ||
          sat_sub_u64(now, h->rev_idle_cntpct) < static_cast<uint64_t>(settle)) {
        h->rev_idle_cntpct = now;
      }
      dmb_ish();
      atomic_or_u32(&h->flags, kHdrRevIdleAnchored);
      atomic_bic_u32(&h->flags, kHdrLastWasBusy);
    }
    if ((fl & kHdrNoOvPendingClear) != 0u && (fl & kHdrNoOvArmed) == 0u) {
      (void)stock_LensFocusControl_CtrlCmd(lfc, kCmdSetNoOvershoot, 0u, 0u, 0u);
      af_hs()->overshoot_disabled = 0u;
      atomic_bic_u32(&h->flags, kHdrNoOvPendingClear);
    }
  }
  return busy;
}

__attribute__((noinline))
void try_observe_lfc_busy(uint8_t* lfc) {
  CfwAfHeader* h = af_hdr();
  if (!try_lock_u8(&h->fence_lock)) return;
  (void)observe_lfc_busy_locked(lfc, gr4_cfw_read_cntpct());
  unlock_u8(&h->fence_lock);
}

// Closes a P07/P11 same-flank SetNoOvershoot(1) scope: restores 0 immediately
// if `[lfc+0xCC] == 0` (preserving `last_approach_dir`), or leaves
// `kHdrNoOvPendingClear` set until `observe_lfc_busy_locked` sees idle.
__attribute__((noinline))
void finish_no_ov_scope(uint8_t* alc, uint8_t* lfc) {
  CfwAfHeader* h = af_hdr();
  atomic_or_u32(&h->flags, kHdrNoOvPendingClear);
  atomic_bic_u32(&h->flags, kHdrNoOvArmed);
  if (!try_lock_u8(&h->fence_lock)) return;
  if (rd_u8(lfc, 0xccu) == 0u && (h->flags & kHdrNoOvArmed) == 0u) {
    (void)AfLensControl_SetNoOvershoot(alc, 0u);
    af_hs()->overshoot_disabled = 0u;
    atomic_bic_u32(&h->flags, kHdrNoOvPendingClear);
  }
  unlock_u8(&h->fence_lock);
}

inline bool is_inv_dist_sentinel(uint32_t v) {
  return v >= kInvDistSentLo && v <= kInvDistSentHi;
}

inline SnapTgtCache* snap_cache() {
  return reinterpret_cast<SnapTgtCache*>(kStageSnapCacheVa + sizeof(StageHdr));
}

inline void clear_snap_cache() {
  SnapTgtCache* sc = snap_cache();
  dmb_ish();
  sc->valid = 0u;
  dmb_ish();
}

// Lock-free Core 3 Tier-B prior freshness check at consumption time (exact `<`
// deadline; returns false when elapsed >= hb_lim or elapsed >= rx_lim, even if
// `poll_h11_tier_b` was skipped due to `h11_poll_lock` contention).
inline bool is_tier_b_fresh(const CfwAfHeader* h, uint64_t now) {
  const uint32_t fl = h->flags;
  if ((fl & (kHdrTierBFresh | kHdrLastHbSeen | kHdrLastRxSeen)) !=
      (kHdrTierBFresh | kHdrLastHbSeen | kHdrLastRxSeen)) {
    return false;
  }
  const uint32_t hb_lim =
      (h->af_tick_hz == 200u) ? kHbTimeout200HzTicks : kHbTimeout400HzTicks;
  const uint32_t rx_lim =
      (h->vision_hz == 30u) ? kRxTimeout30HzTicks : kRxTimeout60HzTicks;
  if (sat_sub_u64(now, h->last_hb_cntpct) >= static_cast<uint64_t>(hb_lim)) {
    return false;
  }
  if (sat_sub_u64(now, h->last_rx_cntpct) >= static_cast<uint64_t>(rx_lim)) {
    return false;
  }
  return true;
}

// Dead-man Core 3 Tier-B H11 seqlock + PL1 CNTPCT liveness poll (< 2 ticks).
// Single-writer serialized across P08 (CafProcess) and P19 (TrackObjPipeSvc)
// via non-blocking `h11_poll_lock`; on contention callers enforce freshness
// directly via `is_tier_b_fresh` and `StageHdr.cntpct_lo`.
__attribute__((noinline, section(".tracker_text.poll_h11")))
void poll_h11_tier_b() {
  CfwAfExtState* ext = af_ext();
  if (!try_lock_u8(&ext->h11_poll_lock)) return;
  const uint64_t now = gr4_cfw_read_cntpct();
  CfwAfHeader* h = af_hdr();
  const volatile uint32_t* ipc =
      reinterpret_cast<const volatile uint32_t*>(kCore3IpcPageVa);
  const volatile uint32_t* rx = ipc + kCore3RxOffsetWords;
  const uint32_t hb = ipc[kCore3HbSeqOffsetWords];
  dmb_sy();
  if ((h->flags & kHdrLastHbSeen) == 0u) {
    if (hb != 0u) {
      h->last_hb_seq = hb;
      h->last_hb_cntpct = now;
      atomic_or_u32(&h->flags, kHdrLastHbSeen);
    }
  } else if (hb != h->last_hb_seq) {
    h->last_hb_seq = hb;
    h->last_hb_cntpct = now;
  }

  const uint32_t hb_lim =
      (h->af_tick_hz == 200u) ? kHbTimeout200HzTicks : kHbTimeout400HzTicks;
  const bool hb_ok =
      ((h->flags & kHdrLastHbSeen) != 0u) &&
      (sat_sub_u64(now, h->last_hb_cntpct) < static_cast<uint64_t>(hb_lim));

  const uint32_t rx_seq_before = rx[0];
  Gr4H11Req req{};
  req.cur_frame_id = h->h11_frame_id;
  req.min_score_q15 = 16000u;
  req.fast_pan = 0u;
  req.roi_q16[0] = 6554u;
  req.roi_q16[1] = 6554u;
  req.roi_q16[2] = 58982u;
  req.roi_q16[3] = 58982u;

  Core3PriorQ16 prior{};
  const uint32_t st = gr4_h11_read_seqlock(af_hs(), ipc, &req, &prior);
  const uint32_t rx_seq_after = rx[0];
  if (st == 0u && rx_seq_before == rx_seq_after && (rx_seq_after & 1u) == 0u &&
      rx_seq_after != 0u) {
    if ((h->flags & kHdrLastRxSeen) == 0u || rx_seq_after != h->last_rx_seq) {
      h->last_rx_seq = rx_seq_after;
      h->last_rx_cntpct = now;
      atomic_or_u32(&h->flags, kHdrLastRxSeen);
    }
  }

  const uint32_t rx_lim =
      (h->vision_hz == 30u) ? kRxTimeout30HzTicks : kRxTimeout60HzTicks;
  const bool age_ok = (st == 0u) && (af_hs()->core3_age_frames <= 2u);
  const bool rx_ok =
      ((h->flags & kHdrLastRxSeen) != 0u) &&
      (sat_sub_u64(now, h->last_rx_cntpct) < static_cast<uint64_t>(rx_lim));

  StageHdr* sh = reinterpret_cast<StageHdr*>(kStageCore3Va);
  if (hb_ok && age_ok && rx_ok) {
    const uint32_t ne = seq_begin(sh);
    memcpy(reinterpret_cast<void*>(kStageCore3Va + sizeof(StageHdr)), &prior,
           sizeof(prior));
    sh->flags = 1u;
    seq_end(sh, ne, static_cast<uint32_t>(now));
    atomic_or_u32(&h->flags, kHdrTierBFresh);
  } else {
    if ((h->flags & kHdrTierBFresh) != 0u) {
      h->tier_b_drops += 1u;
      const uint32_t ne = seq_begin(sh);
      sh->flags = 0u;
      seq_end(sh, ne, static_cast<uint32_t>(now));
    }
    atomic_bic_u32(&h->flags, kHdrTierBFresh);
    af_hs()->core3_tile_mask = kAllTilesMask;
  }
  unlock_u8(&ext->h11_poll_lock);
}

DeadbandQ16Params make_deadband_params(const uint8_t* lfc, bool tracking) {
  uint32_t lash_steps = 5u;
  if (lfc != nullptr && is_aligned4(lfc) && is_mapped_dram(lfc, 0xb8u)) {
    const int32_t bl = rd_i32(lfc, 0xb4u);
    if (bl >= 0 && bl <= 32) lash_steps = static_cast<uint32_t>(bl);
  }
  // GR IV nominal ~9.09 um/step: r_std ~ 4 steps, r_crit ~ 2 steps, sigma ~ 1 step.
  DeadbandQ16Params p{};
  p.r_std_q16 = 4u << 16;
  p.r_crit_q16 = 2u << 16;
  p.sigma_q16 = 1u << 16;
  p.step_unit_q16 = 1u << 16;
  p.backlash_q16 = lash_steps << 16;
  p.tracking_motion = tracking ? 1u : 0u;
  return p;
}

// Cold-verified stock GR IV v1.21 CafProcess CDAF stats reader
// (`0x53616938..0x53616ac0`, `0x53620650`, `0x53622928`):
//   - [caf + 0x15e0] (u16): active area count (1..30)
//   - [caf + 0x1620] (i32): peak decision status (-2 scanning, -1 invalid, >=0 winning area)
//   - [caf + 0x42e0 + 4*a]: pointer to u32[] H-contrast FV (`m_ardwContrastDataH[a]`)
//   - [caf + 0x4358 + 4*a]: pointer to u32[] V-contrast FV (`m_ardwContrastDataV[a]`)
//   - [caf + 0x43d0 + 4*a]: pointer to u32[] brightness Y  (`m_ardwContrastY[a]`)
// Every pointer is NULL-, alignment-, and DRAM-range-checked to guarantee zero
// data aborts on real silicon.
__attribute__((noinline, section(".tracker_text.caf_cdaf")))
bool read_real_caf_cdaf_sample(const uint8_t* caf, uint32_t sample_idx,
                               uint32_t* out_fv, uint32_t* out_y) {
  if (out_fv != nullptr) *out_fv = 0u;
  if (out_y != nullptr) *out_y = 0u;
  if (caf == nullptr || !is_aligned4(caf) || !is_mapped_dram(caf, 0x4450u) ||
      sample_idx >= kCafMaxScanSamples) {
    return false;
  }
  const uint32_t byte_off = sample_idx * 4u;
  auto read_area = [&](uint32_t a, uint32_t* fv, uint32_t* y) -> bool {
    const uint8_t* ph =
        reinterpret_cast<const uint8_t*>(rd_u32(caf, 0x42e0u + 4u * a));
    const uint8_t* pv =
        reinterpret_cast<const uint8_t*>(rd_u32(caf, 0x4358u + 4u * a));
    const uint8_t* py =
        reinterpret_cast<const uint8_t*>(rd_u32(caf, 0x43d0u + 4u * a));
    uint32_t fv_h = 0u;
    uint32_t fv_v = 0u;
    uint32_t luma = 0u;
    bool ok = false;
    if (ph != nullptr && is_aligned4(ph) && is_mapped_dram(ph, byte_off + 4u)) {
      fv_h = rd_u32(ph, byte_off);
      ok = true;
    }
    if (pv != nullptr && is_aligned4(pv) && is_mapped_dram(pv, byte_off + 4u)) {
      fv_v = rd_u32(pv, byte_off);
      ok = true;
    }
    if (py != nullptr && is_aligned4(py) && is_mapped_dram(py, byte_off + 4u)) {
      luma = rd_u32(py, byte_off);
    }
    *fv = (fv_h >= fv_v) ? fv_h : fv_v;
    *y = luma;
    return ok;
  };

  const int32_t win = rd_i32(caf, 0x1620u);
  if (win >= 0 && static_cast<uint32_t>(win) < kCafMaxAreas) {
    uint32_t fv = 0u;
    uint32_t y = 0u;
    if (read_area(static_cast<uint32_t>(win), &fv, &y)) {
      if (out_fv != nullptr) *out_fv = fv;
      if (out_y != nullptr) *out_y = y;
      return true;
    }
  }

  uint32_t n_areas = rd_u16(caf, 0x15e0u);
  if (n_areas == 0u) n_areas = 1u;
  if (n_areas > kCafMaxAreas) n_areas = kCafMaxAreas;
  bool any = false;
  uint32_t best_fv = 0u;
  uint32_t best_y = 0u;
  for (uint32_t a = 0u; a < n_areas; ++a) {
    uint32_t fv = 0u;
    uint32_t y = 0u;
    if (read_area(a, &fv, &y)) {
      if (!any || fv > best_fv) {
        best_fv = fv;
        best_y = y;
      }
      any = true;
    }
  }
  if (any) {
    if (out_fv != nullptr) *out_fv = best_fv;
    if (out_y != nullptr) *out_y = best_y;
  }
  return any;
}

// Shared live AF-C stationary-hold hysteresis gate for P09 (`WobbleStep`) and
// P10 (`AfcRetrigger`). Directly reads real live CDAF FV & brightness Y at
// index 0 (`0x53622928..0x53622930`) — zero dependency on `kStageZaf49Va`!
//   - Relative FV delta < 18% (or < 24% in low light / low FV < 4096): hold.
//   - Moderate out-of-band (18%/24%..30%): require >= 5 consecutive frames.
//   - Large scene/subject change (>= 30% FV or >= 25% Y): immediate break.
//   - Missing/uninitialized CDAF pointers: fail-open (pass through to stock).
__attribute__((noinline, section(".tracker_text.afc_hold")))
bool should_suppress_afc_move(const uint8_t* caf, const uint8_t* lfc) {
  CfwAfHeader* h = af_hdr();
  StageDiag* d = af_diag();
  if (d->afc_err_q16_hint != 0) {
    const DeadbandQ16Params dp =
        make_deadband_params(lfc, (h->flags & kHdrTrackingActive) != 0u);
    return af_cdaf_q16_should_retrigger(af_cdaf(), d->afc_err_q16_hint, &dp) == 0u;
  }

  CfwAfExtState* ext = af_ext();
  // 3-state hold machine: 0=unlatched, 1=holding, 2=released until next P07 lock.
  // Once released (on large_change, 5-frame OOB, or P05 scan init), NEVER re-latch
  // a blurry/out-of-focus FV mid-refocus — pass through until P07 locks (*next_state=128).
  constexpr uint8_t kAfcHoldUnlatched = 0u;
  constexpr uint8_t kAfcHoldActive = 1u;
  constexpr uint8_t kAfcHoldReleased = 2u;
  if (ext->afc_hold_latched == kAfcHoldReleased) {
    return false;
  }

  uint32_t cur_fv = d->cdaf_fv_hi_hint;
  uint32_t cur_y = 0u;
  if (cur_fv == 0u) {
    if (!read_real_caf_cdaf_sample(caf, 0u, &cur_fv, &cur_y) || cur_fv == 0u) {
      return false;  // fail-open when live CDAF sample unavailable
    }
  }

  if (ext->afc_hold_latched == kAfcHoldUnlatched || ext->afc_locked_fv == 0u) {
    ext->afc_locked_fv = cur_fv;
    ext->afc_locked_y = cur_y;
    ext->afc_locked_pos = (lfc != nullptr && is_aligned4(lfc) &&
                           is_mapped_dram(lfc, 0xbcu))
                              ? rd_i32(lfc, 0xb8u)
                              : 0;
    ext->afc_oob_streak = 0u;
    ext->afc_settle_frames = 0u;
    ext->afc_hold_latched = kAfcHoldActive;
    return true;
  }

  const uint32_t base_fv = ext->afc_locked_fv;
  bool y_large_change = false;
  if (ext->afc_locked_y > 0u && cur_y > 0u) {
    const uint32_t base_y = ext->afc_locked_y;
    const uint32_t y_diff =
        (cur_y >= base_y) ? (cur_y - base_y) : (base_y - cur_y);
    if (static_cast<uint64_t>(y_diff) * 100ull >=
        static_cast<uint64_t>(base_y) * kAfcBreakYChangePct) {
      y_large_change = true;
    }
  }

  // 2-frame post-lock upward-FV settle ratchet: the first VD frame after
  // [lfc+0xcc] flips 1->0 may have integrated during the tail of PeakReturn's
  // overshoot-return leg; if sharpness RISES on the next 1..2 settled frames
  // at the same lens pulse without a >= 25% brightness shift, ratchet the
  // baseline up instead of tripping +30% large_change and micro-hunting!
  if (ext->afc_settle_frames < 2u) {
    ext->afc_settle_frames += 1u;
    bool same_pos = true;
    if (lfc != nullptr && is_aligned4(lfc) && is_mapped_dram(lfc, 0xbcu)) {
      const int32_t cur_pos = rd_i32(lfc, 0xb8u);
      const int32_t dp = cur_pos - ext->afc_locked_pos;
      same_pos = (dp >= -1 && dp <= 1);
    }
    if (!y_large_change && same_pos && cur_fv > base_fv) {
      ext->afc_locked_fv = cur_fv;
      ext->afc_locked_y = cur_y;
      ext->afc_oob_streak = 0u;
      return true;
    }
  }

  const uint32_t fv_diff =
      (cur_fv >= base_fv) ? (cur_fv - base_fv) : (base_fv - cur_fv);
  const uint64_t fv_diff_100 = static_cast<uint64_t>(fv_diff) * 100ull;

  // Immediate break on large scene / subject change (>= 30% FV or >= 25% Y).
  const bool large_change =
      y_large_change ||
      (fv_diff_100 >= static_cast<uint64_t>(base_fv) * kAfcBreakImmediatePct);
  if (large_change) {
    ext->afc_hold_latched = kAfcHoldReleased;
    ext->afc_oob_streak = 0u;
    return false;
  }

  const uint32_t band_pct = (base_fv < kAfcLowFvThreshold)
                                ? kAfcDeadbandPctLowFv
                                : kAfcDeadbandPctNormal;
  if (fv_diff_100 < static_cast<uint64_t>(base_fv) * band_pct) {
    ext->afc_oob_streak = 0u;
    return true;
  }

  if (ext->afc_oob_streak < 255u) {
    ext->afc_oob_streak += 1u;
  }
  if (ext->afc_oob_streak < kAfcOobFramesRequired) {
    return true;
  }
  ext->afc_hold_latched = kAfcHoldReleased;
  ext->afc_oob_streak = 0u;
  return false;
}

// Common opcode-split actuator fence for P12 (0x8900), P13 (0x5908), P14 (0x5906).
// Returns exact `1` on rejection so AlcMoveFocus{,2,3} all return `0` (FAIL)
// (note AlcMoveFocus2/3 execute `eor r0, r0, #1; uxtb r0, r0`).
uint32_t fence_submit_move(uint8_t* lfc, uint32_t r1, uint32_t cmd, uint32_t r3,
                           uint32_t a4, uint32_t a5, uint32_t expected_cmd) {
  CfwAfHeader* h = af_hdr();
  if (cmd != expected_cmd) {
    h->fence_rejects += 1u;
    return 1u;
  }

  // Active S-AF/C-AF P12/P13/P14 moves MUST NEVER return 1:
  //   - CafProcess::MoveFocusRel (0x5361a108), MoveFocusAbs (0x5361a1c4),
  //     WobbleObj_Move (0x53630fd8), and CafProcess::FailReturn (state 64 @
  //     0x536268c4 -> 0x5361a2fc -> 0x5361a25c -> 0x5360e3fc P14) all clear
  //     [caf+0x85d1]=0 and ignore r0! Returning 1 wedges state=128 AND blocks
  //     Power-Off lens-barrel retraction (0x53626f14/0x53626f8c).
  // Only speculative pre-S1 (kHdrPreS1InFlight) may reject with return 1.
  const bool active_caf_move = ((h->flags & kHdrPreS1InFlight) == 0u);
  auto forward_safe_unlocked = [&]() -> uint32_t {
    h->fence_clamps += 1u;
    const uint32_t safe_pps =
        (a5 > kThermalHotCapPps[2]) ? kThermalHotCapPps[2] : a5;
    return stock_LensFocusControl_SubmitCmd(lfc, r1, cmd, r3, a4, safe_pps);
  };

  LfcBounds b{};
  int32_t resolved_tgt = 0;

  // For P14 (0x5906), resolve `inv_dist -> tgt` BEFORE acquiring `fence_lock`
  // because `stock_LensCalc_InvDistToPulse` (0x5396_B6EC) uses VFP + TMO_FEVR.
  if (expected_cmd == kCmdMoveInvDist) {
    if (!read_valid_lfc(lfc, &b)) {
      latch_fault(kCfwFlagFence, kCfwAfAllMask);
      if (active_caf_move) return forward_safe_unlocked();
      h->fence_rejects += 1u;
      return 1u;
    }
    const uint32_t inv_dist = a4;
    const bool is_sent = is_inv_dist_sentinel(inv_dist);
    if (inv_dist > kInvDistMax && !is_sent) {
      if (active_caf_move) return forward_safe_unlocked();
      h->fence_rejects += 1u;
      return 1u;
    }
    bool have_tgt = false;
    if (!is_sent) {
      SnapTgtCache* sc = snap_cache();
      if (sc->valid == 1u) {
        dmb_ish();
        const uint32_t c_inv = sc->inv_dist;
        const int32_t c_tgt = sc->tgt_pls;
        const uint32_t c_ts = sc->cntpct_lo;
        const uint32_t pre_lo = static_cast<uint32_t>(gr4_cfw_read_cntpct());
        if (c_inv == inv_dist && (pre_lo - c_ts) <= kSnapCacheTtlTicks &&
            atomic_cas_u32(&sc->valid, 1u, 0u)) {
          resolved_tgt = c_tgt;
          have_tgt = true;
          af_diag()->snap_cache_hits += 1u;
        }
      }
    }
    if (!have_tgt) {
      void* calc = reinterpret_cast<void*>(rd_u32(lfc, 0x6cu));
      void* temp_obj = reinterpret_cast<void*>(rd_u32(lfc, 0x5cu));
      if (calc == nullptr || temp_obj == nullptr || !is_aligned4(calc) ||
          !is_aligned4(temp_obj)) {
        if (active_caf_move) return forward_safe_unlocked();
        h->fence_rejects += 1u;
        return 1u;
      }
      const uint32_t mode = stock_LensCalc_GetModeFlag(calc);
      if (is_sent && mode != 0u) {
        if (active_caf_move) return forward_safe_unlocked();
        h->fence_rejects += 1u;
        return 1u;
      }
      // Strictly outside fence_lock and irq_save().
      resolved_tgt = stock_LensCalc_InvDistToPulse(calc, inv_dist, 0u, mode);
    }
  }

  // Serialize LFC snapshot, reversal-settle, and duty accounting across Cores 0-2.
  if (!try_lock_u8(&h->fence_lock)) {
    if (!active_caf_move) {
      h->fence_rejects += 1u;
      return 1u;
    }
    bool got_lock = false;
    for (uint32_t spin = 0u; spin < 65536u; ++spin) {
      asm volatile("nop" ::: "memory");
      if (try_lock_u8(&h->fence_lock)) {
        got_lock = true;
        break;
      }
    }
    if (!got_lock) {
      latch_fault(kCfwFlagFence, kCfwAfAllMask);
      h->fence_clamps += 1u;
      const uint32_t safe_pps =
          (a5 > kThermalHotCapPps[2]) ? kThermalHotCapPps[2] : a5;
      return stock_LensFocusControl_SubmitCmd(lfc, r1, cmd, r3, a4, safe_pps);
    }
  }

  auto reject_locked = [&]() -> uint32_t {
    h->fence_rejects += 1u;
    unlock_u8(&h->fence_lock);
    return 1u;
  };

  // Sample `now` and (re-)read `lfc` strictly AFTER acquiring `fence_lock` so
  // a peer core's commit while P14 blocked in InvDistToPulse cannot leave `now`
  // or `b.{cur,busy,no_ov,ov}` stale.
  const uint64_t now = gr4_cfw_read_cntpct();
  if (!read_valid_lfc(lfc, &b)) {
    latch_fault(kCfwFlagFence, kCfwAfAllMask);
    if (active_caf_move) {
      h->fence_clamps += 1u;
      unlock_u8(&h->fence_lock);
      const uint32_t safe_pps =
          (a5 > kThermalHotCapPps[2]) ? kThermalHotCapPps[2] : a5;
      return stock_LensFocusControl_SubmitCmd(lfc, r1, cmd, r3, a4, safe_pps);
    }
    return reject_locked();
  }

  // Anchor idle & drain any deferred `SetNoOvershoot(0)` from a prior move
  // before inspecting `b.no_ov` (unless P07/P11 armed no_ov for THIS move).
  // Reuse the single sampled busy byte so a 1->0 flip cannot leave
  // `b.busy == 0` with `kHdrRevIdleAnchored == 0`.
  b.busy = observe_lfc_busy_locked(lfc, now);
  b.no_ov = rd_u8(lfc, 0x269u);

  int32_t tgt = b.cur;
  uint32_t dir = 0u;
  uint32_t steps = 0u;
  uint32_t eff_a4 = a4;
  if (expected_cmd == kCmdMoveRel) {
    // P12 (0x8900): relative steps, r3 in {0, 1}.
    // Cold-verified ABI invariant (v1.21 RTOS):
    //   - AlcMoveFocus (0x5360e2e8..0x5360e340) saves the caller's UNCLAMPED r2
    //     (e.g. 0x3fff on all 5 scan sites) into r5 and writes [alc+0x18] = r5
    //     AFTER SubmitCmd returns (0x5360e33c).
    //   - LFC_Move_Top (0x539575d0..0x539575dc) copies a4 into [lfc+0x1e8]
    //     BEFORE stock LFC clamps physical travel to [smin, smax]
    //     (0x53957858..0x53957884).
    //   - Alc_GetMovedSteps (0x5360e80c) computes [alc+0x18] - [lfc+0x1e8] and
    //     CafProcess_PeakReturn (0x53626660..0x536266cc) computes return steps
    //     from [lfc+0x1e8].
    // Mutating a4 on active P12 moves corrupts both by (a4 - eff_a4) (~16,000
    // pulses on 0x3fff scans!). Always forward `eff_a4 = a4` verbatim for
    // active CafProcess moves while computing physical clamped `steps` solely
    // for duty/thermal/reversal-settle accounting.
    if (r3 > 1u) {
      if (active_caf_move) {
        h->fence_clamps += 1u;
        unlock_u8(&h->fence_lock);
        const uint32_t safe_pps =
            (a5 > kThermalHotCapPps[2]) ? kThermalHotCapPps[2] : a5;
        return stock_LensFocusControl_SubmitCmd(lfc, r1, cmd, r3, a4, safe_pps);
      }
      return reject_locked();
    }
    dir = r3;
    uint32_t max_steps =
        (dir == 0u)
            ? ((b.smax > b.cur) ? static_cast<uint32_t>(b.smax - b.cur) : 0u)
            : ((b.cur > b.smin) ? static_cast<uint32_t>(b.cur - b.smin) : 0u);
    if (max_steps > kFenceMaxStepPls) max_steps = kFenceMaxStepPls;
    if (active_caf_move) {
      steps = (a4 > max_steps) ? max_steps : a4;
      eff_a4 = a4;  // preserve [alc+0x18] == [lfc+0x1e8] ABI!
    } else {
      if (a4 > max_steps) return reject_locked();
      steps = a4;
      eff_a4 = a4;
    }
    tgt = (dir == 0u) ? (b.cur + static_cast<int32_t>(steps))
                      : (b.cur - static_cast<int32_t>(steps));
  } else if (expected_cmd == kCmdMoveAbs) {
    // P13 (0x5908): signed i32 abs pulse; CafProcess::MoveFocusAbs (0x5361a1c4)
    // clears [caf+0x85d1]=0 and ignores r0, so clamp cleanly into [smin, smax],
    // [hmin+ov, smax] (when overshoot is enabled, b.no_ov == 0), and
    // steps + ov <= kFenceMaxStepPls instead of rejecting!
    tgt = static_cast<int32_t>(a4);
    int32_t clamped_tgt = tgt;
    if (clamped_tgt < b.smin) clamped_tgt = b.smin;
    if (clamped_tgt > b.smax) clamped_tgt = b.smax;
    if (clamped_tgt > b.cur) {
      if (static_cast<uint32_t>(clamped_tgt - b.cur) > kFenceMaxStepPls) {
        clamped_tgt = b.cur + static_cast<int32_t>(kFenceMaxStepPls);
      }
    } else if (clamped_tgt < b.cur) {
      uint32_t max_far = kFenceMaxStepPls;
      if (b.ov != 0u && b.no_ov == 0u) {
        if (static_cast<uint32_t>(b.ov) > kFenceMaxStepPls) {
          max_far = 0u;
        } else {
          const int32_t min_safe_tgt = b.hmin + static_cast<int32_t>(b.ov);
          if (clamped_tgt < min_safe_tgt) {
            clamped_tgt = (b.cur < min_safe_tgt) ? b.cur : min_safe_tgt;
          }
          const uint32_t cap_minus_ov =
              kFenceMaxStepPls - static_cast<uint32_t>(b.ov);
          if (max_far > cap_minus_ov) max_far = cap_minus_ov;
        }
      }
      if (clamped_tgt < b.cur &&
          static_cast<uint32_t>(b.cur - clamped_tgt) > max_far) {
        clamped_tgt = b.cur - static_cast<int32_t>(max_far);
      }
    }
    if (clamped_tgt != tgt) {
      tgt = clamped_tgt;
      eff_a4 = static_cast<uint32_t>(tgt);
      h->fence_clamps += 1u;
    }
    dir = (tgt < b.cur) ? 1u : 0u;
    steps = static_cast<uint32_t>((tgt < b.cur) ? (b.cur - tgt) : (tgt - b.cur));
  } else {
    // P14 (0x5906): inv_dist -> signed i32 abs pulse; NEVER read r3 (0).
    // Stock LFC_0x5906_worker (0x539531a4 -> 0x539575e0 -> 0x53957858..84)
    // natively clamps physical travel to [smin, smax], skips overshoot when
    // b.no_ov != 0, and always fires completion callback 0x53956a80.
    // Active moves (including CafProcess::FailReturn state 64 @ 0x536268c4)
    // clamp `tgt` for duty accounting and forward `a4` verbatim; speculative
    // pre-S1 enforces strict out-of-range rejection.
    tgt = resolved_tgt;
    if (tgt < b.smin || tgt > b.smax) {
      if (!active_caf_move) return reject_locked();
      if (tgt < b.smin) tgt = b.smin;
      if (tgt > b.smax) tgt = b.smax;
    }
    dir = (tgt < b.cur) ? 1u : 0u;
    steps = static_cast<uint32_t>((tgt < b.cur) ? (b.cur - tgt) : (tgt - b.cur));
    if (active_caf_move && steps > kFenceMaxStepPls) {
      steps = kFenceMaxStepPls;
    }
  }

  // Common bounds & conservative far-direction overshoot check against hmin.
  // Active CafProcess P12/P13/P14 moves NEVER reject (WobbleObj_Move 0x53630fd8,
  // MoveFocusRel/Abs, and CafProcess::FailReturn 0x536268c4 clear [caf+0x85d1]=0
  // and ignore r0; stock LFC clamps physical travel to [smin, smax] and skips
  // overshoot when b.no_ov != 0). Speculative pre-S1 enforces strict rejection.
  const bool fence_ov = (dir == 1u && steps > 0u && b.ov != 0u);
  bool actual_ov = fence_ov && (b.no_ov == 0u);
  if (!active_caf_move) {
    if (steps > kFenceMaxStepPls) return reject_locked();
    if (fence_ov) {
      if (static_cast<uint32_t>(b.ov) > kFenceMaxStepPls ||
          (steps + static_cast<uint32_t>(b.ov)) > kFenceMaxStepPls ||
          (tgt - static_cast<int32_t>(b.ov)) < b.hmin) {
        return reject_locked();
      }
    }
  }

  // Rule 2: 0-syscall thermal-hot, cold-temp & quiet velocity clamp (R3: hot
  // cap applies unconditionally whenever latched or fresh >= 42.0 C, independent
  // of kHdrPreS1InFlight; inhibits custom overshoot-suppression overrides).
  const bool hot = is_thermal_hot(h, now);
  uint32_t fl = h->flags;
  const bool is_pre_s1 = (fl & kHdrPreS1InFlight) != 0u;
  bool clamped = false;
  uint16_t pps = clamp_pps_for_lfc(h, b, a5, now, is_pre_s1, &clamped);
  if (clamped) h->fence_clamps += 1u;

  if (hot && (fl & kHdrNoOvArmed) != 0u) {
    atomic_bic_u32(&h->flags, kHdrNoOvArmed);
    fl &= ~kHdrNoOvArmed;
    if (b.busy == 0u && b.no_ov != 0u) {
      (void)stock_LensFocusControl_CtrlCmd(lfc, kCmdSetNoOvershoot, 0u, 0u, 0u);
      af_hs()->overshoot_disabled = 0u;
      b.no_ov = 0u;
      actual_ov = fence_ov;
    } else if (b.no_ov != 0u) {
      atomic_or_u32(&h->flags, kHdrNoOvPendingClear);
    }
  }
  if (is_pre_s1 &&
      (hot ||
       (steps > 0u && static_cast<int32_t>(steps) < kPreS1DeadbandPls))) {
    return reject_locked();
  }

  // Rule 3: reversal settle. NEVER reject active S-AF/C-AF moves (returning 1
  // to CafProcess::MoveFocusRel 0x5361a108 or MoveFocusAbs 0x5361a1c4 freezes
  // AF with [caf+0x85d1] == 0!). Speculative pre-S1 may still reject while busy
  // or unsettled; real moves settle-wait <= 5 ms via CNTPCT if idle < 5 ms and
  // ALWAYS submit to stock 0x539526d4.
  uint64_t submit_now = now;
  if (steps > 0u && (fl & kHdrHasLastDir) != 0u &&
      (dir != h->last_drive_dir || (fl & kHdrLastHadOv) != 0u)) {
    const uint64_t settle_ticks = static_cast<uint64_t>(kRevSettleTicks[b.idx]);
    if (is_pre_s1) {
      if (b.busy != 0u || (fl & kHdrRevIdleAnchored) == 0u ||
          sat_sub_u64(now, h->rev_idle_cntpct) < settle_ticks) {
        return reject_locked();
      }
    } else if (b.busy == 0u &&
               sat_sub_u64(now, h->rev_idle_cntpct) < settle_ticks) {
      const uint64_t deadline = h->rev_idle_cntpct + settle_ticks;
      uint64_t prev_t = now;
      uint32_t same_cnt = 0u;
      for (uint32_t spin = 0u; spin < 4000000u; ++spin) {
        const uint64_t t = gr4_cfw_read_cntpct();
        submit_now = t;
        if (t >= deadline || t < now) break;
        // Deterministic frozen-clock escape for synthetic emulators where
        // CNTPCT does not advance during a single call (real 40 MHz CNTPCT
        // advances every ~20 Cortex-A7 cycles, well below 64 reads).
        if (t == prev_t) {
          if (++same_cnt >= 64u) break;
        } else {
          prev_t = t;
          same_cnt = 0u;
        }
        asm volatile("nop" ::: "memory");
      }
    }
  }

  // Rule 4: rolling 10 s leaky-bucket duty cap (20% active, 2.5% pre-S1)
  // + 2.0 s sustained thermal pacing; committed ONLY when SubmitCmd returns 0.
  const uint32_t eff_steps =
      steps + (fence_ov ? (2u * static_cast<uint32_t>(b.ov)) : 0u);
  const uint32_t drive_ms =
      (eff_steps == 0u)
          ? 0u
          : ((eff_steps * 1000u + pps - 1u) / static_cast<uint32_t>(pps));

  const uint64_t dt = sat_sub_u64(submit_now, h->duty_last_cntpct);
  const uint32_t elapsed_ms =
      ticks_to_ms_capped(dt, kDutyWindowMs, kDutyWindowTicks);
  const uint32_t act_credit =
      (elapsed_ms >= kDutyWindowMs) ? kActiveDutyBudgetMs : (elapsed_ms / 5u);
  const uint32_t pre_credit =
      (elapsed_ms >= kDutyWindowMs) ? kPreS1DutyBudgetMs : (elapsed_ms / 40u);
  const uint32_t cur_act =
      (h->duty_used_ms > act_credit) ? (h->duty_used_ms - act_credit) : 0u;
  const uint32_t cur_pre =
      (h->pre_s1_duty_ms > pre_credit) ? (h->pre_s1_duty_ms - pre_credit) : 0u;

  const uint32_t now_ms = now_lo_ms(submit_now);
  const bool duty_over =
      (cur_act + drive_ms > kActiveDutyBudgetMs) ||
      (is_pre_s1 && (cur_pre + drive_ms > kPreS1DutyBudgetMs)) ||
      (drive_ms > 0u &&
       af_cdaf_q16_thermal_check(af_cdaf(), now_ms, drive_ms, 0u) == 0u);
  if (duty_over) {
    if (is_pre_s1) {
      return reject_locked();
    }
    // Active S-AF/C-AF P12/P13/P14 (including CafProcess::FailReturn state 64
    // @ 0x536268c4): pace pps instead of returning 1 so completion callback
    // [caf+0x85d1]=1 always fires and Power-Off barrel retract never wedges!
    const uint16_t pace_cap =
        (b.quiet != 0u) ? kQuietCapPps : kThermalHotCapPps[b.idx];
    if (pps > pace_cap) {
      pps = pace_cap;
    }
    h->fence_clamps += 1u;
  }

  const uint32_t eff_drive_ms =
      (eff_steps == 0u)
          ? 0u
          : ((eff_steps * 1000u + pps - 1u) / static_cast<uint32_t>(pps));
  const uint32_t rc =
      stock_LensFocusControl_SubmitCmd(lfc, r1, cmd, r3, eff_a4, pps);
  if (rc == 0u) {
    const uint32_t next_act = cur_act + eff_drive_ms;
    h->duty_used_ms = static_cast<uint16_t>(
        (next_act > kDutyWindowMs) ? kDutyWindowMs : next_act);
    h->pre_s1_duty_ms =
        static_cast<uint16_t>(is_pre_s1 ? (cur_pre + eff_drive_ms) : cur_pre);
    if (elapsed_ms >= kDutyWindowMs) {
      h->duty_last_cntpct = submit_now;
    } else if (elapsed_ms >= 5u) {
      h->duty_last_cntpct +=
          static_cast<uint64_t>(elapsed_ms - (elapsed_ms % 5u)) * kCntpctPerMs;
    }
    if (eff_drive_ms > 0u) {
      (void)af_cdaf_q16_thermal_check(af_cdaf(), now_ms, eff_drive_ms, 1u);
    }
    if (steps > 0u) {
      h->last_drive_dir = static_cast<uint8_t>(dir);
      // Far-dir move with overshoot finishes seated from the near-return leg (0).
      af_hs()->last_approach_dir = actual_ov ? 0u : static_cast<uint8_t>(dir);
      // Record estimated earliest completion time so a reversal arriving >= 5 ms
      // after this move finishes incurs 0 settle wait in observe_lfc_busy_locked.
      h->rev_idle_cntpct =
          submit_now + static_cast<uint64_t>(eff_drive_ms) * kCntpctPerMs;
      dmb_ish();
      uint32_t set_fl = kHdrHasLastDir | kHdrLastWasBusy;
      uint32_t clr_fl = kHdrRevIdleAnchored;
      if (actual_ov) {
        set_fl |= kHdrLastHadOv;
      } else {
        clr_fl |= kHdrLastHadOv;
      }
      atomic_or_u32(&h->flags, set_fl);
      atomic_bic_u32(&h->flags, clr_fl);
    }
    if ((fl & kHdrNoOvArmed) != 0u) {
      atomic_or_u32(&h->flags, kHdrNoOvPendingClear);
      atomic_bic_u32(&h->flags, kHdrNoOvArmed);
    }
    if (is_pre_s1 && steps > 0u) {
      h->pre_s1_last_cntpct = submit_now;
    }
  }
  unlock_u8(&h->fence_lock);
  return rc;
}

inline uint16_t coord_to_q16(uint32_t v, uint32_t span) {
  if (span <= 1u) return 0u;
  if (v >= span - 1u) return 65535u;
  return static_cast<uint16_t>((v * 65535u) / (span - 1u));
}

inline uint16_t q16_to_coord(uint16_t q, uint32_t span) {
  if (span <= 1u) return 0u;
  return static_cast<uint16_t>(
      (static_cast<uint32_t>(q) * (span - 1u) + 32767u) / 65535u);
}

}  // namespace

extern "C" {

// Full kill-switch + SMP-safe lazy self-init from boot_gate-zeroed AF_STATE_4K.
// Returns 1 if armed & ready, 0 to immediately bypass to unmodified stock_fn.
AF_EXPORT uint32_t gr4_cfw_gate_enter(uint32_t bit) {
  const uint32_t flags = *ks_flags();
  const uint32_t need = kCfwFlagMaster | kCfwFlagFence | (1u << bit);
  if ((flags & need) != need) return 0u;
  dmb_ish();
  const uint32_t magic = *ks_magic();
  if (magic != kCfwBootMagic) {
    atomic_bic_u32(ks_flags(), kCfwAfAllMask);
    atomic_or_u32(ks_fault(), 1u << bit);
    return 0u;
  }
  const uint32_t fault = *ks_fault();
  if (fault != 0u) return 0u;

  CfwAfHeader* h = af_hdr();
  const uint32_t st = h->init_state;
  if (st == 2u) {
    dmb_ish();
    if (h->magic != kAfHeaderMagic || h->version != kAfHeaderVersion ||
        !canary_ok()) {
      atomic_bic_u32(ks_flags(), kCfwAfAllMask);
      atomic_or_u32(ks_fault(), kCfwFlagFence | (1u << bit));
      return 0u;
    }
    return 1u;
  }
  if (st == 1u) return 0u;  // peer core initializing; bypass without spinning
  if (st != 0u) {
    // Stale un-zeroed RAM.
    atomic_bic_u32(ks_flags(), kCfwAfAllMask);
    atomic_or_u32(ks_fault(), kCfwFlagFence | (1u << bit));
    return 0u;
  }

  if (!atomic_cas_u32(&h->init_state, 0u, 1u)) return 0u;
  // Reject stale un-zeroed RAM (boot_gate must zero 0x58FE_0000..0x58FE_2000).
  if (h->magic != 0u || (!canary_zero() && !canary_ok())) {
    h->init_state = 3u;
    dmb_ish();
    atomic_bic_u32(ks_flags(), kCfwAfAllMask);
    atomic_or_u32(ks_fault(), kCfwFlagFence | (1u << bit));
    return 0u;
  }

  volatile uint32_t* c = tail_canary();
  c[0] = kTailCanary0;
  c[1] = kTailCanary1;
  c[2] = kTailCanary2;
  c[3] = kTailCanary3;

  const uint64_t now = gr4_cfw_read_cntpct();
  h->magic = kAfHeaderMagic;
  h->version = kAfHeaderVersion;
  h->flags = 0u;
  h->duty_last_cntpct = now;
  h->vision_hz = 60u;
  h->af_tick_hz = 400u;

  if (gr4_hook_init(af_hs(), af_ctrl(), kAfFrontierCap, &kDefaultFrontierCfg,
                    &kDefaultFrontierCtx) != kInitOk) {
    h->init_state = 3u;
    dmb_ish();
    atomic_bic_u32(ks_flags(), kCfwAfAllMask);
    atomic_or_u32(ks_fault(), kCfwFlagFence | (1u << bit));
    return 0u;
  }
  af_hs()->enabled = 1u;
  af_hs()->owner_id = 2u;
  af_cdaf_q16_reset(af_cdaf(), 0u, 40u);

  // Seed default operating_gr4 PhaseConf-MLP config if zeroed.
  auto* mlp_cfg = reinterpret_cast<gr::hooks::ZafConfConfig*>(
      kStageMlpTelVa + sizeof(StageHdr));
  if (mlp_cfg->min_confidence_q8 == 0u) {
    mlp_cfg->enabled = 1u;
    mlp_cfg->min_confidence_q8 = kMlpDefaultMinConfQ8;
    mlp_cfg->max_flip_pct_q7 = kMlpDefaultMaxFlipQ7;
    mlp_cfg->noise_floor_per_px = kMlpDefaultNoiseFloorPerPx;
  }

  dmb_ish();
  h->init_state = 2u;
  dmb_ish();
  return 1u;
}

// --- P01: ZafWaveData::SelectStackCount (b00) ---
// Cold-verified at 0x536402c4..0x53640434: stock returns boolean 0/1 and writes
// the selected stack count (1 or 2) into u16 [zwd + 0xa08bc]. Preserve 2-frame
// stacking in low light (exp_key >= 32768) for indoor PDAF SNR; only cap to 1
// in bright light (exp_key < 32768) during active S1.
AF_EXPORT uint32_t gr4_cfw_p01_zaf_stack(uint8_t* zwd, uint32_t allow_stall) {
  if (!gr4_cfw_gate_enter(kBitP01ZafStack) ||
      is_thermal_hot(af_hdr(), gr4_cfw_read_cntpct())) {
    return stock_ZafWaveData_SelectStackCount(zwd, allow_stall);
  }
  uint8_t valid_cnt = 0u;
  if (zwd != nullptr && is_aligned4(zwd) && is_mapped_dram(zwd, 0xa08c0u)) {
    StageHdr* sh = reinterpret_cast<StageHdr*>(kStageH1RingVa);
    auto* out = reinterpret_cast<Gr4H1RingSummary*>(kStageH1RingVa + sizeof(StageHdr));
    const uint32_t ne = seq_begin(sh);
    (void)gr4_h1_read_zaf_ring(zwd, 2u, 0u, out);
    valid_cnt = out->valid_count;
    seq_end(sh, ne, static_cast<uint32_t>(gr4_cfw_read_cntpct()));
  }
  const uint32_t ret = stock_ZafWaveData_SelectStackCount(zwd, allow_stall);
  if (ret != 0u && af_hs()->s1_active != 0u && valid_cnt >= 1u &&
      zwd != nullptr && is_aligned4(zwd) && is_mapped_dram(zwd, 0xa08c0u)) {
    const uint32_t head = static_cast<uint32_t>(rd_u8(zwd, 0xa08b8u) & 7u);
    const uint32_t exp_key = rd_u32(zwd, head * 0x14114u + 0x30u);
    if (exp_key < 32768u && rd_u16(zwd, 0xa08bcu) > 1u) {
      wr_u16(zwd, 0xa08bcu, 1u);
    }
  }
  return ret;
}

// --- P02: ZafContrast::EvaluateContrastGate (b01) ---
// Stock calls P02 inside a multi-area loop (0x5363de90..0x5363e1f8). Aggregate
// per-batch pass across a 2 ms window so a dark trailing edge area never
// clobbers a good center/subject area to mflags = 0.
AF_EXPORT uint32_t gr4_cfw_p02_zaf_conf(uint8_t* self, const uint16_t* wave_l,
                                        const uint16_t* wave_r, uint32_t count) {
  if (!gr4_cfw_gate_enter(kBitP02ZafConf) ||
      is_thermal_hot(af_hdr(), gr4_cfw_read_cntpct())) {
    return stock_ZafContrast_EvaluateContrastGate(self, wave_l, wave_r, count);
  }
  const uint32_t stock_ok =
      stock_ZafContrast_EvaluateContrastGate(self, wave_l, wave_r, count);
  const uint32_t n = count & 0xffffu;
  if (self == nullptr || !is_aligned4(self) || wave_r == nullptr ||
      !is_aligned2(wave_r) || (wave_l != nullptr && !is_aligned2(wave_l)) ||
      n < 2u || n > 1024u) {
    return stock_ok;
  }
  const uint32_t left_diff = rd_u32(self, 0x0cu);
  const uint32_t right_diff = rd_u32(self, 0x10u);
  StageHdr* sh = reinterpret_cast<StageHdr*>(kStageMlpTelVa);
  auto* cfg = reinterpret_cast<const gr::hooks::ZafConfConfig*>(
      kStageMlpTelVa + sizeof(StageHdr));
  auto* tel = reinterpret_cast<gr::hooks::ZafConfTelemetry*>(
      kStageMlpTelVa + sizeof(StageHdr) + 16u);
  const uint32_t now_lo = static_cast<uint32_t>(gr4_cfw_read_cntpct());
  CfwAfExtState* ext = af_ext();
  const uint32_t ne = seq_begin(sh);
  const uint32_t mlp_ok =
      gr4_cfw_phase_conf_eval(wave_l, wave_r, n, left_diff, right_diff, cfg, tel);
  if ((now_lo - ext->p02_frame_cntpct_lo) > kP02BatchWindowTicks) {
    ext->p02_frame_cntpct_lo = now_lo;
    ext->p02_any_pass = 0u;
  }
  if (mlp_ok != 0u) {
    ext->p02_any_pass = 1u;
  }
  sh->flags = static_cast<uint32_t>(ext->p02_any_pass);
  seq_end(sh, ne, now_lo);
  return (stock_ok != 0u && mlp_ok == 0u) ? 0u : stock_ok;
}

// Runs on 96 KiB PYR_PIVOT_STK (0x58ED_0000..0x58EE_8000) when b18 (+F7) is set.
AF_EXPORT __attribute__((section(".tracker_text.p03_pyr")))
uint32_t gr4_cfw_p03_pyr_on_pivot(const uint16_t* wave_l,
                                            const uint16_t* wave_r,
                                            uint32_t len,
                                            const uint8_t* zaf_corr) {
  (void)zaf_corr;
  CfwAfHeader* h = af_hdr();
  if ((h->flags & kHdrPyrCanaryPainted) == 0u) {
    paint_guard(kPyrPivotBaseVa, kPyrPivotGuardBytes, kPyrPivotCanary);
    atomic_or_u32(&h->flags, kHdrPyrCanaryPainted);
  } else if (!check_guard(kPyrPivotBaseVa, kPyrPivotGuardBytes, kPyrPivotCanary)) {
    latch_fault(1u << kBitF7Pyramid, 1u << kBitF7Pyramid);
    return 0u;
  }

  PhaseRawStripsC raw;
  memset(&raw, 0, sizeof(raw));
  const uint32_t w = (len > 128u) ? 128u : len;
  for (uint32_t row = 0u; row < 3u; ++row) {
    const uint32_t base = row * w;
    for (uint32_t x = 0u; x < w; ++x) {
      const uint16_t lv = wave_l[x];
      const uint16_t rv = wave_r[x];
      raw.left_sum[base + x] = lv;
      raw.right_sum[base + x] = rv;
      if (lv >= 48497u) raw.left_clip[row][x >> 5] |= (1u << (x & 31u));
      if (rv >= 48497u) raw.right_clip[row][x >> 5] |= (1u << (x & 31u));
    }
  }
  raw.k_pd_q6 = 1588u;
  raw.clip_u16 = 48497u;
  raw.effective_age_q2 = 16u;
  raw.in_box_mask = kAllTilesMask;
  raw.strip_w = static_cast<uint8_t>(w);
  raw.half_lag_pad = (w >= 80u) ? 24u : static_cast<uint8_t>(w >> 2);
  raw.roi_w = static_cast<uint8_t>(w - 2u * raw.half_lag_pad);
  raw.max_lag = raw.half_lag_pad;
  raw.rpt_full = 1u;
  raw.rpt_active = 1u;
  raw.stack_n = 1u;
  raw.stacked_slots = 1u;
  raw.valid_ring_slots = 1u;

  StageHdr* zh = reinterpret_cast<StageHdr*>(kStageZaf49Va);
  auto* zout = reinterpret_cast<Gr4FrontierZaf49*>(kStageZaf49Va + sizeof(StageHdr));
  Gr4FrontierZaf49 tmp_out;
  memset(&tmp_out, 0, sizeof(tmp_out));
  const uint16_t subj_mask =
      is_tier_b_fresh(h, gr4_cfw_read_cntpct()) ? af_hs()->core3_tile_mask
                                                : kAllTilesMask;
  af_frontier_raw_pyramid(&raw, zout, subj_mask, 0u, &tmp_out);

  if (!check_guard(kPyrPivotBaseVa, kPyrPivotGuardBytes, kPyrPivotCanary)) {
    latch_fault(1u << kBitF7Pyramid, 1u << kBitF7Pyramid);
    return 0u;
  }
  const uint64_t ts = gr4_cfw_read_cntpct();
  const uint32_t ne = seq_begin(zh);
  memcpy(zout, &tmp_out, sizeof(tmp_out));
  reinterpret_cast<Zaf49Stamped*>(zout)->cntpct = (ts == 0u) ? 1u : ts;
  zh->flags = 2u;  // +F7 upgraded
  seq_end(zh, ne, static_cast<uint32_t>(ts));
  af_diag()->pyr_runs += 1u;
  return 1u;
}

// --- P03: ZafCorrelation::Run (b02, optional +F7 b18 on ZafOperation) ---
AF_EXPORT void gr4_cfw_p03_zaf_corr(uint8_t* zaf_corr, const uint16_t* wave_l,
                                    const uint16_t* wave_r, uint32_t len) {
  if (!gr4_cfw_gate_enter(kBitP03ZafCorr) ||
      is_thermal_hot(af_hdr(), gr4_cfw_read_cntpct())) {
    stock_ZafCorrelation_Run(zaf_corr, wave_l, wave_r, len);
    return;
  }
  stock_ZafCorrelation_Run(zaf_corr, wave_l, wave_r, len);
  if (zaf_corr != nullptr && is_aligned4(zaf_corr)) {
    StageHdr* sh = reinterpret_cast<StageHdr*>(kStageSad49Va);
    auto* sad = reinterpret_cast<Gr4H3SadExport*>(kStageSad49Va + sizeof(StageHdr));
    const uint32_t ne = seq_begin(sh);
    const uint32_t min_idx = gr4_h3_export_sad49(zaf_corr, nullptr, sad);
    sh->flags = (min_idx < kZafCorrTaps) ? 1u : 0u;
    seq_end(sh, ne, static_cast<uint32_t>(gr4_cfw_read_cntpct()));
  }
  const uint32_t flags = *ks_flags();
  const uint32_t fault = *ks_fault();
  if ((flags & (1u << kBitF7Pyramid)) != 0u &&
      (fault & (1u << kBitF7Pyramid)) == 0u && wave_l != nullptr &&
      wave_r != nullptr && is_aligned2(wave_l) && is_aligned2(wave_r) &&
      len >= 32u) {
    (void)gr4_cfw_pyr_pivot_call(wave_l, wave_r, len, zaf_corr);
  }
}

// --- P04: CafProcess::ZafPreSlew (b03) ---
// Preserve indoor PDAF pre-slew: NEVER reject on mflags == 0; ONLY reject on
// confirmed multi-bottom periodic/fake-bottom ambiguity. Never mutates
// subsequent P12 0x3fff scan lengths (preserving [alc+0x18] == [lfc+0x1e8]).
AF_EXPORT uint32_t gr4_cfw_p04_zaf_preslew(uint8_t* caf) {
  if (!gr4_cfw_gate_enter(kBitP04ZafPreSlew)) {
    return stock_CafProcess_ZafPreSlew(caf);
  }
  const uint64_t now = gr4_cfw_read_cntpct();
  if (is_thermal_hot(af_hdr(), now)) {
    return stock_CafProcess_ZafPreSlew(caf);
  }
  StageDiag* d = af_diag();
  d->last_p04_rejected = 0u;

  uint32_t sflags = 0u;
  auto* sad = reinterpret_cast<Gr4H3SadExport*>(kStageSadSnapVa);
  if (seq_read_slot(kStageSad49Va, sad, sizeof(*sad), &sflags) && sflags != 0u) {
    if (sad->bottom_count >= 2u &&
        (sad->repetition != 0u || sad->fake_bottom != 0u)) {
      d->last_p04_rejected = 1u;
      return 0u;
    }
  }
  return stock_CafProcess_ZafPreSlew(caf);
}

// --- P05: CafProcess::SearchContrastAfInit (b04) ---
AF_EXPORT void gr4_cfw_p05_caf_init(uint8_t* caf) {
  if (!gr4_cfw_gate_enter(kBitP05CafInit)) {
    stock_CafProcess_SearchContrastAfInit(caf);
    return;
  }
  const uint64_t now = gr4_cfw_read_cntpct();
  uint8_t* lfc = lfc_from_alc(alc_from_owner(caf));
  try_observe_lfc_busy(lfc);
  refresh_temp_dc_if_due(lfc, now);
  // Always reset per-scan & AF-C hold state even when thermal-hot so a
  // hot->cool transition never inherits stale scan/hold state.
  CfwAfExtState* ext = af_ext();
  ext->zaf_bound_active = 0u;
  ext->scan_drop_streak = 0u;
  ext->scan_rev_fired = 0u;
  ext->scan_has_start = 0u;
  ext->scan_peak_fv = 0u;
  ext->scan_prev_fv = 0u;
  ext->scan_start_fv = 0u;
  ext->scan_last_idx = 0u;
  ext->p06_last_fv = 0u;
  ext->p06_last_y = 0u;
  ext->afc_hold_latched = 2u;  // released until P07 (*next_state==128) or P09 (ret==1) locks
  ext->afc_oob_streak = 0u;
  ext->afc_settle_frames = 0u;
  if (!is_thermal_hot(af_hdr(), now)) {
    Gr4HookState* hs = af_hs();
    hs->s1_active = 1u;
    af_cdaf_q16_reset(af_cdaf(), hs->last_approach_dir, 40u);
    af_hdr()->last_frontier_cmd =
        gr4_hook_on_s1(hs, af_ctrl(), nullptr, now_lo_us(now));
  }
  stock_CafProcess_SearchContrastAfInit(caf);
}

// --- P06: CafProcess::SCANNING (b05) ---
// Calls stock Scanning FIRST so 0x53620650 populates the live hardware sample
// at `idx - 1` (`m_ardwContrastDataH/V/Y`), then reads real NULL/bounds-checked
// CDAF FV, updates `af_cdaf()` peak tracking for P07 (0 forced overshoot ticks:
// buggy `*next_state = 4` flank-hold loop deleted!), and triggers stock's own
// clean stop-and-reverse (`0x5361a368`) on 3-sample monotonic wrong-direction
// FV drop (`>= 25` pulses travel).
AF_EXPORT void gr4_cfw_p06_caf_scan(uint8_t* caf, uint32_t r1,
                                    uint16_t* next_state) {
  if (!gr4_cfw_gate_enter(kBitP06CafScan)) {
    stock_CafProcess_Scanning(caf, r1, next_state);
    return;
  }
  const uint64_t now = gr4_cfw_read_cntpct();
  if (is_thermal_hot(af_hdr(), now)) {
    stock_CafProcess_Scanning(caf, r1, next_state);
    return;
  }

  stock_CafProcess_Scanning(caf, r1, next_state);

  uint8_t* alc = alc_from_owner(caf);
  uint8_t* lfc = lfc_from_alc(alc);
  StageDiag* d = af_diag();
  CfwAfExtState* ext = af_ext();

  int32_t pos = 0;
  uint32_t idx = 0u;
  const bool caf_valid =
      (caf != nullptr && is_aligned4(caf) && is_mapped_dram(caf, 0x8640u));
  if (caf_valid) {
    pos = rd_i32(caf, 0x85a4u);
    idx = rd_u32(caf, 0x85a0u);
  }
  if (lfc != nullptr && is_aligned4(lfc) && is_mapped_dram(lfc, 0xbcu)) {
    pos = rd_i32(lfc, 0xb8u);
  }

  uint32_t fv_hi = d->cdaf_fv_hi_hint;
  uint32_t luma_y = 0u;
  if (fv_hi == 0u && caf_valid && idx > 0u) {
    (void)read_real_caf_cdaf_sample(caf, idx - 1u, &fv_hi, &luma_y);
  }
  const uint32_t adapt_sd = ((fv_hi >> 5) > 10u) ? (fv_hi >> 5) : 10u;
  const uint32_t fv_sd = (d->cdaf_sd_hint > 0u) ? d->cdaf_sd_hint : adapt_sd;

  // Detect fresh scan pass (first sample or post-reversal buffer reset at 0x5361c550).
  if (ext->scan_has_start == 0u ||
      (idx > 0u && idx <= 1u && ext->scan_last_idx > 1u)) {
    ext->scan_start_pos = pos;
    ext->scan_has_start = 1u;
    ext->scan_start_fv = fv_hi;
    ext->scan_peak_fv = fv_hi;
    ext->scan_prev_fv = fv_hi;
    ext->scan_drop_streak = 0u;
    ext->scan_rev_fired = 0u;
  } else if (fv_hi > 0u) {
    if (ext->scan_start_fv == 0u) {
      ext->scan_start_fv = fv_hi;
    }
    if (fv_hi > ext->scan_peak_fv) {
      ext->scan_peak_fv = fv_hi;
      ext->scan_drop_streak = 0u;
    } else if (fv_hi < ext->scan_prev_fv) {
      if (ext->scan_drop_streak < 255u) ext->scan_drop_streak += 1u;
    } else {
      ext->scan_drop_streak = 0u;
    }
    ext->scan_prev_fv = fv_hi;
  }
  ext->scan_last_idx = idx;
  if (fv_hi > 0u) {
    ext->p06_last_fv = fv_hi;
    ext->p06_last_y = luma_y;
  }

  // Stage Gr4FrontierFrame in AF_STAGE_4K (off the 4 KiB CafProcess stack).
  StageHdr* fh = reinterpret_cast<StageHdr*>(kStageFrameVa);
  auto* fr = reinterpret_cast<Gr4FrontierFrame*>(kStageFrameVa + sizeof(StageHdr));
  const uint32_t ne = seq_begin(fh);
  memset(fr, 0, sizeof(*fr));
  fr->timestamp_q2 = static_cast<int32_t>(now_lo_ms(now) * 4u);
  fr->cdaf_hi = fv_hi;
  fr->cdaf_lo = d->cdaf_fv_lo_hint;
  fr->cdaf_sd = fv_sd;
  fr->cdaf_subj_hi = fv_hi;
  fr->cdaf_subj_sd = fv_sd;
  fr->commanded_pulse = static_cast<int16_t>(pos);
  fr->subj_tile_mask =
      is_tier_b_fresh(af_hdr(), now) ? af_hs()->core3_tile_mask : kAllTilesMask;
  fr->shooting_ap_q4 = 45u;  // f/2.8
  fr->sensor_mode = Gr4SensorMode::Sm26Caf400;
  auto* zsnap = reinterpret_cast<Gr4FrontierZaf49*>(kStageCafSnapVa);
  if (seq_read_slot(kStageZaf49Va, zsnap, sizeof(*zsnap), nullptr)) {
    fr->zaf = zsnap;
    fr->pdaf_enabled = true;
  }
  seq_end(fh, ne, static_cast<uint32_t>(now));

  af_hdr()->last_frontier_cmd =
      gr4_hook_step(af_hs(), af_ctrl(), fr, now_lo_us(now));

  CdafQ16Sample s{};
  s.fv_hi = fv_hi;
  s.fv_lo = d->cdaf_fv_lo_hint;
  s.noise_sd = fv_sd;
  s.pos_steps = static_cast<int16_t>(pos);
  s.max_shoulder_steps = 40u;
  const uint32_t cflags = af_cdaf_q16_observe(af_cdaf(), &s);
  d->last_cdaf_flags = cflags;

  // Real S-AF anti-hunting #1 (wrong-direction early reversal):
  // If real FV drops strictly across 3 consecutive samples with cumulative drop
  // exceeding adaptive noise floor max(16, peak_fv >> 4) and travel >= 25 pls
  // (or cdaf_q16 signals kEarlyRev after >= 25 pls travel), invoke stock's own
  // CafStopScan (0x5361a368: sets [caf+0x85d2]=1, SetNoOvershoot(0), StopFocus)
  // so stock CafScanning (0x536219d8..0x53621a94) cleanly reverses on next tick.
  constexpr uint32_t kEarlyRev = 1u << 2;
  const bool still_scanning =
      (next_state == nullptr || !is_aligned2(next_state) || *next_state == 4u);
  const bool stop_req = caf_valid && (rd_u8(caf, 0x85d2u) != 0u);
  const bool already_reversed = caf_valid && (rd_u8(caf, 0x8629u) != 0u);
  const uint32_t travel = static_cast<uint32_t>(
      (pos >= ext->scan_start_pos) ? (pos - ext->scan_start_pos)
                                   : (ext->scan_start_pos - pos));
  const uint32_t drop_floor =
      ((ext->scan_peak_fv >> 4) > 16u) ? (ext->scan_peak_fv >> 4) : 16u;
  const bool mono_drop_rev =
      (ext->scan_drop_streak >= kEarlyRevDropStreak) &&
      (ext->scan_peak_fv > fv_hi) &&
      ((ext->scan_peak_fv - fv_hi) > drop_floor) &&
      (travel >= kEarlyRevMinTravelPls);
  const bool cdaf_early_rev =
      ((cflags & kEarlyRev) != 0u) && (travel >= kEarlyRevMinTravelPls);
  // Gate early reversal on zero meaningful prior climb (allowing ~6% shot noise
  // above scan_start_fv) so we NEVER abort the back flank of a genuine climbed peak!
  const uint32_t climb_tol =
      ((ext->scan_start_fv >> 4) > 16u) ? (ext->scan_start_fv >> 4) : 16u;
  const bool no_prior_climb =
      (ext->scan_start_fv > 0u) &&
      (ext->scan_peak_fv <= ext->scan_start_fv + climb_tol);

  // Cold-verified CafScanning stop path (0x536219d8..0x53621a94, 0x53622194)
  // & LFC::CtrlCmd(0x8010) (0x539553f4..0x5395540c):
  //   - [caf+0x11290] != 0 jumps to state 64 (fail, no reversal).
  //   - [caf+0x11275] == 3 jumps to 0x53622194 (fake blurry lock -> re-hunt).
  //   - LFC drops 0x8010 silently unless [lfc+0xc5]==3 && [lfc+0x1d3]==0.
  const bool caf_rev_ok =
      caf_valid && is_mapped_dram(caf, 0x11294u) &&
      rd_u8(caf, 0x85bcu) == 0u && rd_u8(caf, 0x85d1u) == 0u &&
      rd_u8(caf, 0x85cdu) == 0u && rd_u8(caf, 0x85ccu) == 0u &&
      rd_u8(caf, 0x11290u) == 0u && rd_u8(caf, 0x11275u) != 3u;
  const bool lfc_rev_ok =
      (lfc != nullptr && is_aligned4(lfc) && is_mapped_dram(lfc, 0x1d4u) &&
       rd_u8(lfc, 0xccu) != 0u && rd_u8(lfc, 0xc5u) == 3u &&
       rd_u8(lfc, 0x1d3u) == 0u);

  if (caf_rev_ok && still_scanning && lfc_rev_ok && !stop_req &&
      !already_reversed && ext->scan_rev_fired == 0u && no_prior_climb &&
      (mono_drop_rev || cdaf_early_rev)) {
    stock_CafProcess_StopScan(caf);
    ext->scan_rev_fired = 1u;
    d->early_reversals += 1u;
  }
}

// --- P07: CafProcess::PEAK_RETURN (b06) ---
// Cold-verified at 0x536266dc (`eor r7, r3, #1`): stock PeakReturn ALWAYS
// reverses scan direction back to the detected peak, so stock backlash
// compensation (overshoot) MUST remain enabled — never inject SetNoOvershoot(1)
// here (subtracted to eliminate post-lock backlash undershoot / micro-hunting).
// On lock (*next_state == 128), PeakReturn has just submitted the async return
// move (0x53626704) and m_ardwContrastDataH/V[a][0] still holds out-of-focus
// scan-start sample 0; reset afc_hold_latched = 0 (unlatched) so P10 latches
// the true sharp settled FV on the first idle post-lock AF-C monitor frame.
AF_EXPORT void gr4_cfw_p07_caf_peak_ret(uint8_t* caf, uint32_t r1,
                                        uint16_t* next_state) {
  if (!gr4_cfw_gate_enter(kBitP07CafPeakRet)) {
    stock_CafProcess_PeakReturn(caf, r1, next_state);
    return;
  }
  StageDiag* d = af_diag();
  d->last_p07_skipped = 0u;
  uint8_t* alc = alc_from_owner(caf);
  uint8_t* lfc = lfc_from_alc(alc);
  try_observe_lfc_busy(lfc);

  stock_CafProcess_PeakReturn(caf, r1, next_state);

  if (next_state != nullptr && is_aligned2(next_state) && *next_state == 128u) {
    CfwAfExtState* ext = af_ext();
    ext->afc_locked_fv = 0u;
    ext->afc_locked_y = 0u;
    ext->afc_locked_pos = 0;
    ext->afc_oob_streak = 0u;
    ext->afc_settle_frames = 0u;
    ext->afc_hold_latched = 0u;  // unlatched: latch true settled FV in P10
  }
}

// --- P08: CafProcess::WobbleGate (b07, watchdog + H11 + <=10 Hz temp + F6) ---
AF_EXPORT uint32_t gr4_cfw_p08_caf_wobble_tick(uint8_t* caf) {
  if (!gr4_cfw_gate_enter(kBitP08CafWobbleTick)) {
    return stock_CafProcess_WobbleGate(caf);
  }
  CfwAfHeader* h = af_hdr();
  uint8_t* lfc = lfc_from_alc(alc_from_owner(caf));
  try_observe_lfc_busy(lfc);
  const uint64_t now = gr4_cfw_read_cntpct();
  refresh_temp_dc_if_due(lfc, now);
  poll_h11_tier_b();

  if ((*ks_flags() & (1u << kBitF6PreS1)) != 0u &&
      !is_thermal_hot(h, now)) {
    int16_t temp_dc = 0;
    if (read_cached_temp(h, now, &temp_dc) &&
        (h->pre_s1_last_cntpct == 0u ||
         sat_sub_u64(now, h->pre_s1_last_cntpct) >=
             static_cast<uint64_t>(kPreS1MinIntervalTicks))) {
      const auto* fr = reinterpret_cast<const Gr4FrontierFrame*>(
          kStageFrameVa + sizeof(StageHdr));
      h->last_frontier_cmd = gr4_hook_pre_s1(af_hs(), af_ctrl(), fr);
    }
  }
  return stock_CafProcess_WobbleGate(caf);
}

// --- P09: CafProcess::WobbleStep (b08) ---
// Cold-verified at 0x53626a44..0x53626a78, 0x5361f7dc, 0x53626ee4..0x53626ef4,
// 0x53614984, and 0x53614014 (CafProcess_StopReq):
//   - WobbleGate ONLY invokes WobbleStep during an already-active AF-C refocus
//     cycle ([caf+0x85c8]=1, [caf+0x85c9]=1, [alc+0x14]=2, [caf+0x85ce]=1).
//   - Returning 0 early leaves [caf+0x85bd]=1 (set at 0x5361f7dc) and
//     [caf+0x85c8]=1, deadlocking CafProcess_EventLoop in
//     EventFlag::Wait(caf+0x38, mask=0x02, TMO_FEVR) — which Power-Off
//     StopReq (0x53614014, signals mask=0x10 only!) CANNOT wake, wedging
//     HTShutdownControl and lens-barrel retraction until battery pull!
// Always pass through to stock WobbleStep (thermal velocity clamping is
// enforced by P12/P17), and sync P10's stationary-hold state on lock (ret==1).
AF_EXPORT uint32_t gr4_cfw_p09_caf_wobble_step(uint8_t* caf, uint32_t r1) {
  if (!gr4_cfw_gate_enter(kBitP09CafWobbleStep)) {
    return stock_CafProcess_WobbleStep(caf, r1);
  }
  const uint32_t ret = stock_CafProcess_WobbleStep(caf, r1);
  CfwAfExtState* ext = af_ext();
  if (ret == 1u) {
    // Cold-verified at 0x53626a48 (`cmp r0, #1; beq 0x53626a68`): ONLY ret==1
    // locks focus ([caf+0x85cf]=1, [caf+0x85bd]=0); ret==2/3 are non-lock exits.
    ext->afc_locked_fv = 0u;
    ext->afc_locked_y = 0u;
    ext->afc_locked_pos = 0;
    ext->afc_oob_streak = 0u;
    ext->afc_settle_frames = 0u;
    ext->afc_hold_latched = 0u;
  } else {
    // Wobble in progress or non-lock exit (0/2/3): stay released until lock.
    ext->afc_hold_latched = 2u;
    ext->afc_oob_streak = 0u;
    ext->afc_settle_frames = 0u;
  }
  return ret;
}

// --- P10: CafProcess::AfcRetrigger (b09, 6 args) ---
// Cold-verified at 0x536228ac..0x53622a10 & 0x53614ec4..0x53614f68:
//   - Only invoked in the idle AF-C monitor ([caf+0x85c8]==0) right after
//     0x53622928 refreshes live CDAF stats at sample index 0.
//   - Stock's non-retrigger exit (0x53614f50..0x53614f68) writes `*(u8*)r3 = 0`
//     and `*(u8*)a4 = 0` before returning.
AF_EXPORT void gr4_cfw_p10_afc_retrig(uint8_t* caf, uint32_t r1, uint32_t r2,
                                      uint32_t r3, uint32_t a4, uint32_t a5) {
  if (!gr4_cfw_gate_enter(kBitP10AfcRetrig) ||
      is_thermal_hot(af_hdr(), gr4_cfw_read_cntpct())) {
    stock_CafProcess_AfcRetrigger(caf, r1, r2, r3, a4, a5);
    return;
  }
  uint8_t* lfc = lfc_from_alc(alc_from_owner(caf));
  // Never suppress if cancel/stop is pending or any scan/wobble/LFC move is
  // still in flight (lens has not yet settled on peak!).
  if (caf != nullptr && is_aligned4(caf) && is_mapped_dram(caf, 0x85d8u) &&
      (rd_u8(caf, 0x85cdu) != 0u || rd_u8(caf, 0x85ccu) != 0u ||
       rd_u8(caf, 0x85c8u) != 0u || rd_u8(caf, 0x85d1u) == 0u)) {
    stock_CafProcess_AfcRetrigger(caf, r1, r2, r3, a4, a5);
    return;
  }
  if (lfc != nullptr && is_aligned4(lfc) && is_mapped_dram(lfc, 0xd0u) &&
      rd_u8(lfc, 0xccu) != 0u) {
    stock_CafProcess_AfcRetrigger(caf, r1, r2, r3, a4, a5);
    return;
  }
  if (should_suppress_afc_move(caf, lfc)) {
    if (r3 != 0u && is_mapped_dram(reinterpret_cast<const void*>(r3), 1u)) {
      *reinterpret_cast<volatile uint8_t*>(r3) = 0u;
    }
    if (a4 != 0u && is_mapped_dram(reinterpret_cast<const void*>(a4), 1u)) {
      *reinterpret_cast<volatile uint8_t*>(a4) = 0u;
    }
    af_diag()->p10_suppressed += 1u;
    return;
  }
  stock_CafProcess_AfcRetrigger(caf, r1, r2, r3, a4, a5);
}

// --- P11: OtherafProcess::Snap (b10; clears SnapTgtCache.valid on ALL exits) ---
AF_EXPORT __attribute__((section(".tracker_text.p11")))
uint32_t gr4_cfw_p11_snap(uint8_t* oaf) {
  if (!gr4_cfw_gate_enter(kBitP11Snap)) {
    if (af_hdr()->init_state == 2u) {
      clear_snap_cache();
    }
    return stock_OtherafProcess_Snap(oaf);
  }
  clear_snap_cache();
  if (is_thermal_hot(af_hdr(), gr4_cfw_read_cntpct())) {
    return stock_OtherafProcess_Snap(oaf);
  }
  uint8_t* alc = alc_from_owner(oaf);
  uint8_t* lfc = lfc_from_alc(alc);
  LfcBounds b{};
  if (alc == nullptr || !read_valid_lfc(lfc, &b)) {
    const uint32_t ret = stock_OtherafProcess_Snap(oaf);
    clear_snap_cache();
    return ret;
  }
  void* calc = reinterpret_cast<void*>(rd_u32(lfc, 0x6cu));
  void* temp_obj = reinterpret_cast<void*>(rd_u32(lfc, 0x5cu));
  void* alc_calc = reinterpret_cast<void*>(rd_u32(alc, 0x10u));
  if (calc == nullptr || temp_obj == nullptr || !is_aligned4(calc) ||
      !is_aligned4(temp_obj)) {
    const uint32_t ret = stock_OtherafProcess_Snap(oaf);
    clear_snap_cache();
    return ret;
  }

  const int32_t dist = stock_OtherafProcess_GetSnapDist(oaf);
  const uint32_t inv_dist = stock_LensCalc_DistToInvDist(alc_calc, dist);
  bool set_no_ov = false;

  // Sentinels [0x1FFFFE00, 0x1FFFFFFE] bypass skip & SetNoOvershoot(1).
  if (!is_inv_dist_sentinel(inv_dist) && inv_dist <= kInvDistMax) {
    const uint32_t mode = stock_LensCalc_GetModeFlag(calc);
    const int32_t tgt = stock_LensCalc_InvDistToPulse(calc, inv_dist, 0u, mode);
    if (!read_valid_lfc(lfc, &b)) {
      const uint32_t ret = stock_OtherafProcess_Snap(oaf);
      clear_snap_cache();
      return ret;
    }
    // Acquire owner 4 BEFORE touching SetNoOvershoot/SetFocusCtrlMode (neither
    // 0x5360e4e4 nor 0x5360e6c4 checks [alc+0x14]). 0x5360e2c0(alc, 4) is
    // idempotent when [alc+0x14] == 4, and 0x5363390c returns 0 if unowned or
    // [oaf+0x44] != 0 (matching stock 0x536339a8..0x536339c0).
    if (stock_OtherafProcess_AcquireOwner(oaf) == 0u) {
      stock_OtherafProcess_FinishNotify(oaf);
      clear_snap_cache();
      return 0u;
    }
    if (b.busy == 0u && tgt >= b.smin && tgt <= b.smax &&
        (tgt - b.cur) >= -1 && (tgt - b.cur) <= 1) {
      // Already within 1 pulse: signal start+complete, 0 move. Return 0u (NOT
      // 1u!) because OtherafProcess (0x53633ffc..0x53634014) blocks on
      // EventFlag::Wait(oaf+0x38, 0x10, 0, TMO_FEVR) whenever r0 != 0, and
      // 0x53633970 only fires for a queued async move. Returning 0u jumps to
      // 0x53633f84, setting [oaf+0x45] = 1 with no stray 0x10 bit.
      wr_u8(oaf, 0xa4u, 2u);
      void* notify = reinterpret_cast<void*>(rd_u32(oaf, 0x48u));
      stock_AfNotify_Send(notify, 0u, 4u, 0u);
      (void)AfLensControl_SetFocusCtrlMode(alc, 0u);
      stock_OtherafProcess_FinishNotify(oaf);
      af_diag()->snap_skips += 1u;
      clear_snap_cache();
      return 0u;
    }

    // Publish SnapTgtCache for P14 (always cleared on P11 exit below).
    SnapTgtCache* sc = snap_cache();
    sc->inv_dist = inv_dist;
    sc->tgt_pls = tgt;
    sc->cntpct_lo = static_cast<uint32_t>(gr4_cfw_read_cntpct());
    dmb_ish();
    sc->valid = 1u;
    dmb_ish();

    const uint8_t dir = (tgt < b.cur) ? 1u : 0u;
    if (b.busy == 0u && dir == af_hs()->last_approach_dir) {
      atomic_or_u32(&af_hdr()->flags, kHdrNoOvArmed);
      (void)AfLensControl_SetNoOvershoot(alc, 1u);
      af_hs()->overshoot_disabled = 1u;
      set_no_ov = true;
    }
  }

  const uint32_t ret = stock_OtherafProcess_Snap(oaf);
  if (set_no_ov) {
    finish_no_ov_scope(alc, lfc);
  }
  if (ret == 1u) {
    (void)AfLensControl_SetFocusCtrlMode(alc, 0u);
  }
  clear_snap_cache();
  return ret;
}

// --- P12..P14: Opcode-split actuator submit fence (b11, 6 args) ---
AF_EXPORT uint32_t gr4_cfw_p12_move_rel(uint8_t* lfc, uint32_t r1, uint32_t cmd,
                                        uint32_t r3, uint32_t a4, uint32_t a5) {
  if (!gr4_cfw_gate_enter(kBitFence)) {
    return stock_LensFocusControl_SubmitCmd(lfc, r1, cmd, r3, a4, a5);
  }
  return fence_submit_move(lfc, r1, cmd, r3, a4, a5, kCmdMoveRel);
}

AF_EXPORT uint32_t gr4_cfw_p13_move_abs(uint8_t* lfc, uint32_t r1, uint32_t cmd,
                                        uint32_t r3, uint32_t a4, uint32_t a5) {
  if (!gr4_cfw_gate_enter(kBitFence)) {
    return stock_LensFocusControl_SubmitCmd(lfc, r1, cmd, r3, a4, a5);
  }
  return fence_submit_move(lfc, r1, cmd, r3, a4, a5, kCmdMoveAbs);
}

AF_EXPORT uint32_t gr4_cfw_p14_move_invdist(uint8_t* lfc, uint32_t r1,
                                            uint32_t cmd, uint32_t r3,
                                            uint32_t a4, uint32_t a5) {
  if (!gr4_cfw_gate_enter(kBitFence)) {
    return stock_LensFocusControl_SubmitCmd(lfc, r1, cmd, r3, a4, a5);
  }
  return fence_submit_move(lfc, r1, cmd, r3, a4, a5, kCmdMoveInvDist);
}

// --- P15: AlcStopFocus observer (b11, 5 args — NEVER blocks a stop!) ---
AF_EXPORT uint32_t gr4_cfw_p15_stop_focus(uint8_t* lfc, uint32_t cmd,
                                          uint32_t r2, uint32_t r3,
                                          uint32_t a4) {
  const uint32_t armed = gr4_cfw_gate_enter(kBitFence);
  bool aborted_before_ov_ret = false;
  if (armed != 0u && lfc != nullptr && is_aligned4(lfc) &&
      is_mapped_dram(lfc, 0x1d4u)) {
    const CfwAfHeader* h = af_hdr();
    if (rd_u8(lfc, 0xccu) != 0u && (h->flags & kHdrLastHadOv) != 0u &&
        rd_u8(lfc, 0x1d3u) == 0u) {
      aborted_before_ov_ret = true;
    }
  }
  const uint32_t rc = stock_LensFocusControl_CtrlCmd(lfc, cmd, r2, r3, a4);
  if (armed != 0u) {
    if (aborted_before_ov_ret && rc == 0u) {
      af_hs()->last_approach_dir = af_hdr()->last_drive_dir;
    }
    try_observe_lfc_busy(lfc);
  }
  return rc;
}

// --- P16: AlcSetCtrlMode (b11, 5 args — never blocks mode=0 coil release) ---
// Cold-verified at 0x53630e3c/0x53630eac & 0x53955188..0x539552b8:
// WobbleObj_Move uses mode=3/4 to hold stepper coil phase across consecutive
// 2-pulse AF-C micro-steps, and stock already releases coil (mode=0) on wobble
// done (0x53626a74), scan lock (0x5362693c), and cancel (0x5361fb98). Only
// force mode=0 on invalid mode (>4) or speculative pre-S1 (never drop active
// wobble coil phase on thermal-hot!).
AF_EXPORT uint32_t gr4_cfw_p16_set_ctrl_mode(uint8_t* lfc, uint32_t cmd,
                                             uint32_t mode, uint32_t r3,
                                             uint32_t a4) {
  if (!gr4_cfw_gate_enter(kBitFence)) {
    return stock_LensFocusControl_CtrlCmd(lfc, cmd, mode, r3, a4);
  }
  uint32_t eff_mode = mode;
  const uint32_t fl = af_hdr()->flags;
  if (eff_mode > 4u || (fl & kHdrPreS1InFlight) != 0u) {
    eff_mode = 0u;  // force unheld coil (0 mW)
  }
  af_hs()->focus_ctrl_mode = static_cast<uint8_t>(eff_mode);
  if (eff_mode == 0u) {
    af_hs()->s1_active = 0u;
    try_observe_lfc_busy(lfc);
  }
  return stock_LensFocusControl_CtrlCmd(lfc, cmd, eff_mode, r3, a4);
}

// --- P17: AlcChangeSpeed (b11, 5 args — clamps [sp] pps to cold/hot/quiet cap) ---
AF_EXPORT uint32_t gr4_cfw_p17_change_speed(uint8_t* lfc, uint32_t cmd,
                                            uint32_t r2, uint32_t r3,
                                            uint32_t pps) {
  if (!gr4_cfw_gate_enter(kBitFence)) {
    return stock_LensFocusControl_CtrlCmd(lfc, cmd, r2, r3, pps);
  }
  CfwAfHeader* h = af_hdr();
  LfcBounds b{};
  if (!read_valid_lfc(lfc, &b)) {
    latch_fault(kCfwFlagFence, kCfwAfAllMask);
    h->fence_clamps += 1u;
    const uint32_t safe_pps =
        (pps > kThermalHotCapPps[2]) ? kThermalHotCapPps[2] : pps;
    return stock_LensFocusControl_CtrlCmd(lfc, cmd, r2, r3, safe_pps);
  }
  const bool is_pre_s1 = (h->flags & kHdrPreS1InFlight) != 0u;
  bool clamped = false;
  const uint16_t eff_pps =
      clamp_pps_for_lfc(h, b, pps, gr4_cfw_read_cntpct(), is_pre_s1, &clamped);
  if (clamped) h->fence_clamps += 1u;
  return stock_LensFocusControl_CtrlCmd(lfc, cmd, r2, r3, eff_pps);
}

// --- P18: LiveViewProcess::SmallYccDispatch (b12, D9 wake_demand + dsb sy) ---
AF_EXPORT __attribute__((section(".tracker_text.p18")))
void gr4_cfw_p18_small_ycc(uint8_t* lvp, uint8_t* frame_desc) {
  if (!gr4_cfw_gate_enter(kBitP18SmallYcc)) {
    stock_LiveViewProcess_SmallYccDispatch(lvp, frame_desc);
    return;
  }
  CfwAfHeader* h = af_hdr();
  StageDiag* d = af_diag();
  if (frame_desc != nullptr && is_aligned4(frame_desc) &&
      is_mapped_dram(frame_desc, 0xbd8u) && rd_u8(frame_desc, 0xbd4u) == 0u) {
    const uint32_t pa = rd_u32(frame_desc, kFrameYccPtrOff);
    const bool pa_ok = (pa >= kImage1BasePa) &&
                       (pa <= kImage1EndPa - kSmallYccSlotBytes);
    const bool want_wake =
        (af_hs()->s1_active != 0u) || ((h->flags & kHdrTrackingActive) != 0u);
    const bool prev_wake = (h->flags & kHdrLastWakeDemand) != 0u;

    if (!pa_ok) {
      d->p18_rejects += 1u;
    } else if (want_wake || prev_wake) {
      // Publish while active, plus ONE final wake_demand=0 on the 1 -> 0 edge.
      h->h11_frame_id += 1u;
      Gr4H11FrameMeta meta{};
      meta.frame_id = h->h11_frame_id;
      meta.w = 736u;
      meta.h = 512u;
      meta.stride = 736u;
      meta.sm = af_hs()->active_sm;
      meta.flags = want_wake ? kCore3TxFlagWakeDemand : 0u;
      meta.sleep_or_stop = want_wake ? 0u : 1u;
      volatile uint32_t* ipc =
          reinterpret_cast<volatile uint32_t*>(kCore3IpcPageVa);
      if (gr4_h11_publish_small_ycc(ipc, frame_desc, &meta) != 0u) {
        // Explicit full-system DSB before ringing any snrtos IPCU doorbell.
        dsb_sy();
        const uint32_t db_va = h->doorbell_va;
        if (want_wake && db_va >= 0x1c251000u && db_va < 0x1c253000u &&
            (db_va & 3u) == 0u) {
          *reinterpret_cast<volatile uint32_t*>(db_va) = 1u;
          dsb_sy();
        }
        if (want_wake) {
          atomic_or_u32(&h->flags, kHdrLastWakeDemand);
        } else {
          atomic_bic_u32(&h->flags, kHdrLastWakeDemand);
        }
        d->p18_publishes += 1u;
      } else {
        d->p18_rejects += 1u;
      }
    }
  }
  stock_LiveViewProcess_SmallYccDispatch(lvp, frame_desc);
}

// --- P19 body (runs on 96 KiB TRK_PIVOT_STK via gr4_cfw_p19_entry) ---
// Returns 0 if handled, 1 to restore context & tail-call stock 0x538E_8B7C.
AF_EXPORT __attribute__((section(".tracker_text.p19")))
uint32_t gr4_cfw_p19_on_pivot(uint8_t* self, uint8_t* req) {
  CfwAfHeader* h = af_hdr();
  if ((h->flags & kHdrTrkCanaryPainted) == 0u) {
    paint_guard(kTrkPivotBaseVa, kTrkPivotGuardBytes, kTrkPivotCanary);
    atomic_or_u32(&h->flags, kHdrTrkCanaryPainted);
  } else if (!check_guard(kTrkPivotBaseVa, kTrkPivotGuardBytes, kTrkPivotCanary)) {
    latch_fault(1u << kBitP19Tracker, 1u << kBitP19Tracker);
    return 1u;
  }

  if (self == nullptr || req == nullptr || !is_aligned4(self) ||
      !is_aligned4(req) || !is_mapped_dram(self, 0x54u) ||
      !is_mapped_dram(req, 0x2cu)) {
    return 1u;
  }
  if (rd_u8(self, 0x30u) == 0u) {
    atomic_bic_u32(&h->flags, kHdrTrackingActive);
    return 1u;
  }

  const uint8_t* luma = reinterpret_cast<const uint8_t*>(rd_u32(req, 0x00u));
  const uint16_t w = rd_u16(req, 0x04u);
  const uint16_t ht = rd_u16(req, 0x06u);
  const uint16_t stride = rd_u16(req, 0x08u);
  if (w < 4u || ht < 4u || w > 1024u || ht > 1024u || stride < w ||
      stride > 2048u) {
    return 1u;
  }
  const uint32_t luma_len = static_cast<uint32_t>(stride) * ht;
  if (!is_mapped_dram(luma, luma_len)) return 1u;

  void* trk = reinterpret_cast<void*>(kAfTrackerVa);
  void* backend = reinterpret_cast<void*>(kAfBackendVa);
  void* out_slot = reinterpret_cast<void*>(kAfTrackOutVa);
  if ((h->flags & kHdrTrkInited) == 0u) {
    if (gr4_trk_init(trk, backend) != 0u) {
      latch_fault(1u << kBitP19Tracker, 1u << kBitP19Tracker);
      return 1u;
    }
    atomic_or_u32(&h->flags, kHdrTrkInited);
  }

  poll_h11_tier_b();

  TrkReqC treq;
  memset(&treq, 0, sizeof(treq));
  treq.luma = luma;
  treq.luma_len = luma_len;
  treq.width = w;
  treq.height = ht;
  treq.stride = stride;
  treq.tap_x_q16 = coord_to_q16(rd_u16(req, 0x18u), w);
  treq.tap_y_q16 = coord_to_q16(rd_u16(req, 0x1au), ht);
  treq.dt_us = (h->vision_hz == 30u) ? 33333u : 16667u;

  // Fuse up to 4 stock FaceCandRing entries + fresh Tier-B PersonHead-Nano box
  // via tear-free seqlock snapshots (on the 96 KiB TRK_PIVOT_STK).
  uint16_t nc = 0u;
  FaceCandEntry entries[4];
  if (seq_read_slot(kStageFaceRingVa, entries, sizeof(entries), nullptr)) {
    for (uint32_t i = 0u; i < 4u && nc < 8u; ++i) {
      if (entries[i].valid != 0u && entries[i].x0_q16 < entries[i].x1_q16 &&
          entries[i].y0_q16 < entries[i].y1_q16) {
        treq.cands[nc].x0_q16 = entries[i].x0_q16;
        treq.cands[nc].y0_q16 = entries[i].y0_q16;
        treq.cands[nc].x1_q16 = entries[i].x1_q16;
        treq.cands[nc].y1_q16 = entries[i].y1_q16;
        treq.cands[nc].score_q16 = entries[i].score_q16;
        treq.cands[nc].kind = entries[i].kind;
        ++nc;
      }
    }
  }
  const uint64_t prior_now = gr4_cfw_read_cntpct();
  if (is_tier_b_fresh(h, prior_now) && nc < 8u) {
    Core3PriorQ16 prior;
    uint32_t cflags = 0u;
    uint32_t c_ts_lo = 0u;
    const uint32_t hb_lim =
        (h->af_tick_hz == 200u) ? kHbTimeout200HzTicks : kHbTimeout400HzTicks;
    if (seq_read_slot(kStageCore3Va, &prior, sizeof(prior), &cflags, &c_ts_lo) &&
        cflags == 1u &&
        (static_cast<uint32_t>(prior_now) - c_ts_lo) < hb_lim) {
      if (prior.bbox.x0_q16 < prior.bbox.x1_q16 &&
          prior.bbox.y0_q16 < prior.bbox.y1_q16) {
        treq.cands[nc].x0_q16 = prior.bbox.x0_q16;
        treq.cands[nc].y0_q16 = prior.bbox.y0_q16;
        treq.cands[nc].x1_q16 = prior.bbox.x1_q16;
        treq.cands[nc].y1_q16 = prior.bbox.y1_q16;
        treq.cands[nc].score_q16 = static_cast<uint16_t>(prior.bbox.score_q15 << 1);
        treq.cands[nc].kind = (prior.bbox.cls == 0u) ? 1u : 2u;
        ++nc;
      }
    }
  }
  treq.n_cands = nc;

  const bool is_frame0 = (rd_u32(self, 0x34u) == 5u);
  const uint32_t rc = is_frame0
                          ? gr4_trk_select_tap(trk, backend, out_slot, &treq)
                          : gr4_trk_step(trk, backend, out_slot, &treq);

  if (!check_guard(kTrkPivotBaseVa, kTrkPivotGuardBytes, kTrkPivotCanary)) {
    latch_fault(1u << kBitP19Tracker, 1u << kBitP19Tracker);
    return 1u;
  }
  if (rc == 1u) return 1u;

  if (is_frame0) {
    // Set u32 [self+0x34] = 1 (NOT 0!) so any panic fallback or mid-track Fn
    // kill-switch hits stock's 1 -> 0 template init (writing [self+0x4C/+0x50]).
    *reinterpret_cast<volatile uint32_t*>(self + 0x34u) = 1u;
  }
  if (rc == 0u) {
    atomic_or_u32(&h->flags, kHdrTrackingActive);
  } else {
    atomic_bic_u32(&h->flags, kHdrTrackingActive);
  }

  const uint16_t ox = q16_to_coord(treq.out_x_q16, w);
  const uint16_t oy = q16_to_coord(treq.out_y_q16, ht);
  wr_u16(req, 0x1cu, ox);
  wr_u16(req, 0x1eu, oy);
  // Cold-verified at 0x538e9004..0x538e9114 & 0x536730b0..0x536730d0:
  // [req + 0x20] == 0 means TRACKING OK; 1 means LOST (cancel tracking).
  wr_u8(req, 0x20u, (rc == 0u) ? 0u : 1u);

  StageDiag* d = af_diag();
  d->trk_runs += 1u;
  d->last_trk_x = ox;
  d->last_trk_y = oy;
  d->last_trk_state = treq.out_state;
  d->last_trk_regime = treq.out_regime;
  return 0u;
}

// --- P20: FaceDetectionService::GetSerchMainFace (b14, 7 args preserved) ---
AF_EXPORT __attribute__((section(".tracker_text.p20")))
uint32_t gr4_cfw_p20_face(uint8_t* self, uint32_t r1, uint32_t r2,
                                    uint32_t r3, uint32_t a4, uint32_t a5,
                                    uint32_t a6) {
  if (!gr4_cfw_gate_enter(kBitP20Face)) {
    return stock_FaceDetect_GetSerchMainFace(self, r1, r2, r3, a4, a5, a6);
  }
  const uint32_t ret =
      stock_FaceDetect_GetSerchMainFace(self, r1, r2, r3, a4, a5, a6);
  if (self != nullptr && is_aligned4(self) && is_mapped_dram(self, 0x124u)) {
    const uint8_t* res = reinterpret_cast<const uint8_t*>(rd_u32(self, 0x78u));
    const int32_t raw_n = static_cast<int32_t>(r2);
    const uint32_t n = (raw_n <= 0) ? 0u : ((raw_n > 4) ? 4u : static_cast<uint32_t>(raw_n));
    StageHdr* sh = reinterpret_cast<StageHdr*>(kStageFaceRingVa);
    auto* entries =
        reinterpret_cast<FaceCandEntry*>(kStageFaceRingVa + sizeof(StageHdr));
    const uint32_t ne = seq_begin(sh);
    uint32_t valid_n = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
      entries[i].valid = 0u;
    }
    if (res != nullptr && is_aligned4(res) && n > 0u &&
        is_mapped_dram(res, n * 100u)) {
      constexpr uint32_t kFaceSpan = 7680u;
      for (uint32_t i = 0u; i < n; ++i) {
        const uint8_t* e = res + i * 100u;
        const int32_t x = rd_i32(e, 0u);
        const int32_t y = rd_i32(e, 4u);
        const int32_t fw = rd_i32(e, 8u);
        const int32_t fh = rd_i32(e, 12u);
        if (x >= 0 && y >= 0 && fw > 0 && fh > 0 &&
            x < static_cast<int32_t>(kFaceSpan) &&
            y < static_cast<int32_t>(kFaceSpan)) {
          const uint32_t x1 = static_cast<uint32_t>(x) + static_cast<uint32_t>(fw);
          const uint32_t y1 = static_cast<uint32_t>(y) + static_cast<uint32_t>(fh);
          entries[valid_n].x = x;
          entries[valid_n].y = y;
          entries[valid_n].w = fw;
          entries[valid_n].h = fh;
          entries[valid_n].x0_q16 = coord_to_q16(static_cast<uint32_t>(x), kFaceSpan);
          entries[valid_n].y0_q16 = coord_to_q16(static_cast<uint32_t>(y), kFaceSpan);
          entries[valid_n].x1_q16 = coord_to_q16(x1, kFaceSpan);
          entries[valid_n].y1_q16 = coord_to_q16(y1, kFaceSpan);
          entries[valid_n].score_q16 = 49152u;  // 0.75
          entries[valid_n].kind = 0u;           // Face
          entries[valid_n].valid = 1u;
          ++valid_n;
        }
      }
    }
    sh->flags = valid_n;
    seq_end(sh, ne, static_cast<uint32_t>(gr4_cfw_read_cntpct()));
  }
  return ret;
}

// --- P21 / P22: Optional H2 ZAF gate (b15, default OFF) ---
AF_EXPORT uint32_t gr4_cfw_p21_h2_gate(const uint8_t* cvcs) {
  if (!gr4_cfw_gate_enter(kBitH2ZafGate)) {
    return stock_Cvcs_IsContrastAfSensorMode(cvcs);
  }
  return gr4_h2_is_caf_zaf_gate(cvcs);
}

AF_EXPORT uint32_t gr4_cfw_p22_h2_gate(const uint8_t* cvcs) {
  return gr4_cfw_p21_h2_gate(cvcs);
}

// --- P23: Optional H9 LVC revert bypass (b16, default OFF) ---
AF_EXPORT uint32_t gr4_cfw_p23_h9_revert(void* lvc, uint32_t r1, uint32_t r2,
                                         uint32_t r3) {
  if (!gr4_cfw_gate_enter(kBitH9LvcRevert)) {
    return stock_LiveViewControl_RequestModeSwitch(lvc, r1, r2, r3);
  }
  return gr4_h9_lvc_revert_blx(lvc, r1, r2, r3);
}

}  // extern "C"
