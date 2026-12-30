// Clean-room freestanding C++17 GR IV (KB636, v1.21) A7RTOS H1-H11 hook
// trampolines, `gr-af-core` `embedded-abi` bridge, and Stage A `gr4_af_trace_v1`
// CRC32-framed binary telemetry encoder.
//
// Compiled with:
//   clang++ --target=armv7-none-eabi -mcpu=cortex-a7 -mthumb -mfloat-abi=soft
//           -mfpu=none -Oz -fno-exceptions -fno-rtti -ffreestanding -fno-builtin
//
// Zero mutable globals (0 B .data/.bss/.got/.plt/.init_array), zero VFP/NEON,
// zero `__aeabi_*` runtime libcalls, zero proprietary firmware bytes/tokens.

#include "gr4_v121_hooks_abi.hpp"

using namespace gr::gr4;

namespace {

inline void dmb_sy() { asm volatile("dmb sy" : : : "memory"); }
inline void dmb_ish() { asm volatile("dmb ish" : : : "memory"); }
inline void dsb_sy() { asm volatile("dsb sy" : : : "memory"); }

// Reads the 40 MHz ARMv7 physical counter (CNTPCT) from A7RTOS PL1 (SVC/SYS).
// Never executed on Core 3 Linux PL0 (where CNTKCTL.PL0PCTEN == 0).
inline void read_cntpct_pl1(uint32_t& lo, uint32_t& hi) {
  asm volatile("isb\n\tmrrc p15, 0, %0, %1, c14"
               : "=r"(lo), "=r"(hi)
               :
               : "memory");
}

// 3-core SMP-safe primitives for cached Inner-WBWA Shareable DRAM (0x14C26,
// e.g. AF_STATE_4K/AF_STAGE_4K). NEVER call on 0x50AC0000 NC Shareable IPC.
inline bool atomic_try_lock_u8(volatile uint8_t* lock) {
  for (uint32_t tries = 0u; tries < 4u; ++tries) {
    uint32_t old = 0u;
    uint32_t failed = 1u;
    asm volatile(
        "ldrexb %0, [%2]\n\t"
        "cmp %0, #0\n\t"
        "bne 1f\n\t"
        "strexb %1, %3, [%2]\n\t"
        "b 2f\n\t"
        "1: clrex\n\t"
        "movs %1, #1\n\t"
        "2:"
        : "=&r"(old), "=&r"(failed)
        : "r"(lock), "r"(1u)
        : "cc", "memory");
    if (failed == 0u) {
      dmb_ish();
      return true;
    }
    if (old != 0u) {
      return false;
    }
  }
  return false;
}

inline void atomic_unlock_u8(volatile uint8_t* lock) {
  dmb_ish();
  *lock = 0u;
}

inline void atomic_inc_u32(volatile uint32_t* p) {
  uint32_t val = 0u;
  uint32_t failed = 1u;
  do {
    asm volatile(
        "ldrex %0, [%2]\n\t"
        "adds %0, %0, #1\n\t"
        "strex %1, %0, [%2]"
        : "=&r"(val), "=&r"(failed)
        : "r"(p)
        : "cc", "memory");
  } while (failed != 0u);
  dmb_ish();
}

struct SmpByteGuard {
  volatile uint8_t* lock;
  bool held;
  explicit SmpByteGuard(volatile uint8_t* p)
      : lock(p), held(atomic_try_lock_u8(p)) {}
  ~SmpByteGuard() {
    if (held) atomic_unlock_u8(lock);
  }
};

// Local-core IRQ mask (paired with SmpByteGuard + dmb ish because A7RTOS AF
// and LensFocusControl tasks run with affinity b8 = 0b111 across Cores 0-2).
// Never held across stock AfLensControl_* calls or T-Kernel syscalls.
inline uint32_t irq_save() {
  uint32_t cpsr = 0;
  asm volatile("mrs %0, cpsr\n\tcpsid i" : "=r"(cpsr) : : "memory");
  return cpsr;
}

inline void irq_restore(uint32_t cpsr) {
  asm volatile("msr cpsr_c, %0" : : "r"(cpsr) : "memory");
}

inline bool is_aligned4(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
}

inline uint8_t rd_u8(const uint8_t* base, uint32_t off) {
  return *reinterpret_cast<const volatile uint8_t*>(base + off);
}

inline uint16_t rd_u16(const uint8_t* base, uint32_t off) {
  return *reinterpret_cast<const volatile uint16_t*>(base + off);
}

inline int16_t rd_i16(const uint8_t* base, uint32_t off) {
  return static_cast<int16_t>(rd_u16(base, off));
}

inline uint32_t rd_u32(const uint8_t* base, uint32_t off) {
  return *reinterpret_cast<const volatile uint32_t*>(base + off);
}

inline int32_t rd_i32(const uint8_t* base, uint32_t off) {
  return static_cast<int32_t>(rd_u32(base, off));
}

inline void wr_u8(uint8_t* base, uint32_t off, uint8_t v) {
  *reinterpret_cast<volatile uint8_t*>(base + off) = v;
}

inline void wr_u16(uint8_t* base, uint32_t off, uint16_t v) {
  *reinterpret_cast<volatile uint16_t*>(base + off) = v;
}

inline void wr_u32(uint8_t* base, uint32_t off, uint32_t v) {
  *reinterpret_cast<volatile uint32_t*>(base + off) = v;
}

// Volatile word loops prevent LLVM from synthesizing `__aeabi_memclr4` or
// `__aeabi_memcpy4` under `-Oz` and guarantee strictly 4-byte-aligned accesses.
__attribute__((noinline)) void zero_u32(void* dst, uint32_t words) {
  auto* p = reinterpret_cast<volatile uint32_t*>(dst);
  for (uint32_t i = 0; i < words; ++i) {
    p[i] = 0u;
  }
}

__attribute__((noinline)) void copy_u32(void* dst,
                                        const volatile void* src,
                                        uint32_t words) {
  auto* d = reinterpret_cast<volatile uint32_t*>(dst);
  const auto* s = reinterpret_cast<const volatile uint32_t*>(src);
  for (uint32_t i = 0; i < words; ++i) {
    d[i] = s[i];
  }
}

// Compact bitwise IEEE 802.3 CRC-32 (poly 0xedb88320, 0 B lookup table).
__attribute__((noinline)) uint32_t crc32_ieee(const void* data, uint32_t len) {
  const auto* p = reinterpret_cast<const uint8_t*>(data);
  uint32_t crc = 0xffffffffu;
  for (uint32_t i = 0; i < len; ++i) {
    crc ^= static_cast<uint32_t>(p[i]);
    for (uint32_t b = 0; b < 8u; ++b) {
      const uint32_t mask = 0u - (crc & 1u);
      crc = (crc >> 1u) ^ (0xedb88320u & mask);
    }
  }
  return ~crc;
}

inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

inline uint16_t clamp_steps(int32_t a, int32_t b, uint16_t cap) {
  const uint32_t ua = static_cast<uint32_t>(a);
  const uint32_t ub = static_cast<uint32_t>(b);
  const uint32_t diff = (a >= b) ? (ua - ub) : (ub - ua);
  return (diff > cap) ? cap : static_cast<uint16_t>(diff);
}

inline bool is_caf_sm(uint8_t sm) { return sm >= 19u && sm <= 28u; }

inline void record_cave_cmd(Gr4HookState* hs,
                            Gr4CaveCmd cmd,
                            uint32_t now_us,
                            bool latch_lock) {
  if (hs == nullptr) return;
  hs->last_cmd_lo = static_cast<uint32_t>(cmd);
  hs->last_cmd_hi = static_cast<uint32_t>(cmd >> 32u);
  if (latch_lock) {
    const uint8_t kind = static_cast<uint8_t>((cmd >> 48u) & 7u);
    if (kind == 2u || kind == 3u) {
      hs->lock_ts_us = now_us;
      hs->ts_flags = static_cast<uint8_t>(hs->ts_flags | kTraceHasLock);
    }
  }
}

inline void reset_prior_fallback(Core3PriorQ16* out) {
  auto* p = reinterpret_cast<volatile uint16_t*>(out);
  for (uint32_t i = 0; i < sizeof(Core3PriorQ16) / 2u; ++i) {
    p[i] = 0u;
  }
  out->tile_mask = kAllTilesMask;
}

inline void fenced_soft_limits(const Gr4HookState* hs,
                               int32_t& lo,
                               int32_t& hi) {
  lo = clamp_i32(hs->soft_min, kStructBaseMinPulse, kStructBaseMaxPulse);
  hi = clamp_i32(hs->soft_max, kStructBaseMinPulse, kStructBaseMaxPulse);
  if (lo >= hi) {
    lo = kSoftMinPulse;
    hi = kSoftMaxPulse;
  }
}

}  // namespace

// =============================================================================
// `gr-af-core` `embedded-abi` bridge (caller-owned RW DRAM state)
// =============================================================================

GR4_HOOK_EXPORT uint32_t gr4_hook_init(Gr4HookState* hs,
                                       void* ctrl_state,
                                       uint32_t ctrl_cap,
                                       const Gr4FrontierCaveConfig* cfg,
                                       const Gr4FrontierCtx* ctx) {
  if (hs == nullptr || ctrl_state == nullptr || cfg == nullptr ||
      ctx == nullptr || !is_aligned4(hs) || !is_aligned4(ctrl_state)) {
    return kInitErrNullOrMisaligned;
  }
  const uint32_t need = af_frontier_state_bytes();
  if (need == 0u || need > kMaxCaveStateBytes || ctrl_cap < need) {
    return kInitErrCapacity;
  }
  // Enforce strictly zero-initialized caller-owned RW DRAM before invoking
  // `af_frontier_init` (no uninitialized `bool`/enum bytes behind `&mut`).
  const auto* raw = reinterpret_cast<const volatile uint8_t*>(ctrl_state);
  for (uint32_t i = 0; i < need; ++i) {
    if (raw[i] != 0u) {
      return kInitErrNotZeroed;
    }
  }

  zero_u32(hs, sizeof(Gr4HookState) / 4u);
  hs->enabled = 1u;
  hs->l1_unlocked = ctx->l1_unlocked ? 1u : 0u;
  hs->cold_temp = cfg->cold_temp ? 1u : 0u;
  hs->active_sm = 9u;
  hs->pdaf_active = 1u;
  hs->core3_status = kSeqlockUnread;
  hs->core3_tile_mask = kAllTilesMask;
  hs->soft_min = kSoftMinPulse;
  hs->soft_max = kSoftMaxPulse;
  hs->owner_id = kDefaultFocusOwnerId;
  hs->ctrl_state_bytes = need;
  hs->h9_abort_timeout_ms = kDefaultH9AbortTimeoutMs;

  af_frontier_init(ctrl_state, cfg, ctx);
  return kInitOk;
}

GR4_HOOK_EXPORT Gr4CaveCmd gr4_hook_pre_s1(Gr4HookState* hs,
                                           void* ctrl_state,
                                           const Gr4FrontierFrame* fr) {
  if (hs != nullptr) {
    // Keep `rev_pending` intact so any leftover reversal still settles >= 5 ms,
    // but force pre-S1 `mode=0` (never `mode=3` 1,000 ms 4.5 V coil hold).
    hs->s1_active = 0u;
  }
  const Gr4CaveCmd cmd = af_frontier_pre_trigger(ctrl_state, fr);
  record_cave_cmd(hs, cmd, 0u, false);
  return cmd;
}

GR4_HOOK_EXPORT Gr4CaveCmd gr4_hook_on_s1(Gr4HookState* hs,
                                          void* ctrl_state,
                                          const Gr4FrontierFrame* cached_lv,
                                          uint32_t now_us) {
  if (hs != nullptr) {
    hs->s1_active = 1u;
    hs->s1_ts_us = now_us;
    hs->lock_ts_us = 0u;
    hs->s2_ts_us = 0u;
    hs->h9_state = kH9Idle;
    hs->ts_flags = kTraceHasS1;
  }
  const Gr4CaveCmd cmd = af_frontier_on_trigger(ctrl_state, cached_lv);
  record_cave_cmd(hs, cmd, now_us, true);
  return cmd;
}

GR4_HOOK_EXPORT Gr4CaveCmd gr4_hook_step(Gr4HookState* hs,
                                         void* ctrl_state,
                                         const Gr4FrontierFrame* fr,
                                         uint32_t now_us) {
  const Gr4CaveCmd cmd = af_frontier_step(ctrl_state, fr);
  record_cave_cmd(hs, cmd, now_us, true);
  return cmd;
}

// =============================================================================
// H1: `ZafWaveData` 8-slot ring reader & stack-cap policy (0x536402fc)
// =============================================================================

GR4_HOOK_EXPORT uint32_t gr4_h1_read_zaf_ring(const uint8_t* zwd,
                                              uint8_t target_n,
                                              uint8_t flags,
                                              Gr4H1RingSummary* out) {
  if (out != nullptr && !is_aligned4(out)) {
    out = nullptr;
  }
  if (out != nullptr) {
    zero_u32(out, sizeof(Gr4H1RingSummary) / 4u);
  }
  if (zwd == nullptr || !is_aligned4(zwd)) {
    return 0u;
  }
  const uint16_t forced_accum = rd_u16(zwd, kZwdForcedAccumOff);
  const uint8_t head = static_cast<uint8_t>(rd_u8(zwd, kZwdHeadOff) & 7u);
  uint16_t valid_raw = rd_u16(zwd, kZwdValidCountOff);
  const uint8_t valid =
      (valid_raw > kZwdRingSlots) ? static_cast<uint8_t>(kZwdRingSlots)
                                  : static_cast<uint8_t>(valid_raw);
  if (valid == 0u) {
    if (out != nullptr) {
      out->head = head;
      out->forced_accum = forced_accum;
    }
    return 0u;
  }

  const uint8_t* head_slot =
      zwd + kZwdSlotsBaseOff + static_cast<uint32_t>(head) * kZwdSlotStride;
  const uint8_t ref_av = rd_u8(head_slot, kZwdSlotAvIdxOff);
  const uint32_t ref_exp = rd_u32(head_slot, kZwdSlotExpKeyOff);
  const uint32_t tol = ref_exp / 20u;  // stock +-5% exposure-key match

  uint8_t compat = 1u;
  for (uint32_t k = 1u; k < valid; ++k) {
    const uint32_t idx = (static_cast<uint32_t>(head) + kZwdRingSlots - k) & 7u;
    const uint8_t* slot = zwd + kZwdSlotsBaseOff + idx * kZwdSlotStride;
    if (rd_u8(slot, kZwdSlotAvIdxOff) != ref_av) break;
    const uint32_t exp_k = rd_u32(slot, kZwdSlotExpKeyOff);
    const uint32_t diff = (exp_k >= ref_exp) ? (exp_k - ref_exp) : (ref_exp - exp_k);
    if (diff > tol) break;
    ++compat;
  }

  uint8_t eff = target_n;
  if ((flags & kH1FlagStockPassthrough) != 0u) {
    eff = (ref_exp >= kZwdStockStack2ExpKey) ? 2u : 1u;
  } else if ((flags & kH1FlagStationary) == 0u) {
    // Never coherently stack raw PDAF strips across pan or active lens slew.
    eff = 1u;
  } else {
    if (eff < 1u) eff = 1u;
    if (eff > kZwdRingSlots) eff = static_cast<uint8_t>(kZwdRingSlots);
  }

  // Clamp to compatible populated slots unless the caller explicitly wants to
  // wait, avoiding the 0x5364041c (r1 == 0) up-to-7-frame stall.
  uint8_t selected = eff;
  if ((flags & kH1FlagAllowWait) == 0u && selected > compat) {
    selected = compat;
  }

  if (out != nullptr) {
    out->head = head;
    out->valid_count = valid;
    out->compat_count = compat;
    out->selected_n = selected;
    out->head_av_idx = ref_av;
    out->forced_accum = forced_accum;
    out->head_pd_sat = rd_u16(head_slot, kZwdSlotPdSatOff);
    out->head_gr_sat = rd_u16(head_slot, kZwdSlotGrSatOff);
    out->head_exp_key = ref_exp;
    out->head_gain_scale = rd_u32(head_slot, kZwdSlotGainScaleOff);
  }
  return selected;
}

// =============================================================================
// H2: SM=21/23/26 selector + 2-site ZAF PDAF gate + defect-mode shim
// =============================================================================

GR4_HOOK_EXPORT uint32_t gr4_h2_select_mode(Gr4HookState* hs,
                                            uint8_t packed_mode_arg,
                                            uint8_t l1_unlocked,
                                            uint8_t in_pdaf_roi) {
  const uint8_t mode_idx = static_cast<uint8_t>(packed_mode_arg >> 4u);
  const uint8_t raw_svr = static_cast<uint8_t>(packed_mode_arg & 0x0fu);

  uint8_t sm = 9u;
  uint8_t svr = 0u;
  uint8_t af_rate = 0xffu;
  uint8_t pdaf = 0u;

  switch (mode_idx) {
    case 1u:  // SM=20 (50.02 Hz, SuperLow, SVR in {0, 1})
      sm = 20u;
      svr = (raw_svr >= 1u) ? 1u : 0u;
      af_rate = 3u;
      break;
    case 2u:  // SM=21 (100.03 Hz, Low, PDAF+CDAF iff L1 unlocked)
      sm = 21u;
      af_rate = 2u;
      pdaf = (l1_unlocked != 0u && in_pdaf_roi != 0u) ? 1u : 0u;
      break;
    case 3u:  // SM=23 (199.96 Hz, Mid, PDAF+CDAF iff L1 unlocked)
      sm = 23u;
      af_rate = 1u;
      pdaf = (l1_unlocked != 0u && in_pdaf_roi != 0u) ? 1u : 0u;
      break;
    case 4u:  // SM=26 (400.00 Hz, High, hardware CDAF-only)
      sm = 26u;
      af_rate = 0u;
      break;
    default:  // SM=9 (59.97 Hz, LV/ZAF, SVR in {0, 1, 3, 7})
      sm = 9u;
      if (raw_svr >= 7u) {
        svr = 7u;
      } else if (raw_svr >= 3u) {
        svr = 3u;
      } else if (raw_svr >= 1u) {
        svr = 1u;
      }
      pdaf = (in_pdaf_roi != 0u) ? 1u : 0u;
      break;
  }

  if (hs != nullptr) {
    hs->active_sm = sm;
    hs->active_svr = svr;
    hs->l1_unlocked = (l1_unlocked != 0u) ? 1u : 0u;
    hs->pdaf_active = pdaf;
  }
  return static_cast<uint32_t>(sm) | (static_cast<uint32_t>(svr) << 8u) |
         (static_cast<uint32_t>(pdaf) << 16u) |
         (static_cast<uint32_t>(af_rate) << 24u);
}

// Drop-in BLX target for the 2 ZAF-only call sites 0x53674ff8 and 0x5365bf48
// (leaves the other 12 callers of 0x53882d00 untouched).
GR4_HOOK_EXPORT uint32_t gr4_h2_is_caf_zaf_gate(const uint8_t* cvcs) {
  if (cvcs != nullptr && g_gr4_hook_state.enabled != 0u &&
      g_gr4_hook_state.l1_unlocked != 0u) {
    const uint32_t sm = rd_u32(cvcs, kCvcsSensorModeOff);
    if (sm == 21u || sm == 23u) {
      return 0u;
    }
  }
  return Cvcs_IsContrastAfSensorMode(cvcs);
}

// Companion shim for 0x538852c4: avoids the stock SM=21/23 formatted assert and
// returns safe empty defect-mode 0 [BENCH-VERIFY]; forwards all other modes.
GR4_HOOK_EXPORT uint32_t gr4_h2_convert_defect_mode(void* cvcs, uint32_t sm) {
  if (g_gr4_hook_state.enabled != 0u && g_gr4_hook_state.l1_unlocked != 0u &&
      (sm == 21u || sm == 23u)) {
    return 0u;
  }
  return Cvcs_ConvertDefectReadoutMode(cvcs, sm);
}

// =============================================================================
// H3: Ephemeral 49-tap `u32` SAD curve export (0x5363e730)
// =============================================================================

GR4_HOOK_EXPORT uint32_t gr4_h3_export_sad49(const uint8_t* zaf_corr,
                                             const uint8_t* zaf_contrast,
                                             Gr4H3SadExport* out) {
  if (zaf_corr == nullptr || out == nullptr || !is_aligned4(zaf_corr) ||
      !is_aligned4(out)) {
    return 0xffu;
  }
  int32_t ms = rd_i16(zaf_corr, kZafCorrMaxShiftOff);
  ms = clamp_i32(ms, 0, static_cast<int32_t>(kZafCorrCenterTap));
  const uint32_t lo = kZafCorrCenterTap - static_cast<uint32_t>(ms);
  const uint32_t hi = kZafCorrCenterTap + static_cast<uint32_t>(ms);

  uint32_t valid_lo = 0u;
  uint32_t valid_hi = 0u;
  uint32_t min_sad = 0xffffffffu;
  uint32_t max_sad = 0u;
  uint8_t min_idx = static_cast<uint8_t>(lo);

  for (uint32_t i = 0; i < kZafCorrTaps; ++i) {
    const uint32_t v = rd_u32(zaf_corr, kZafCorrSadOff + i * 4u);
    out->sad_taps[i] = v;
    if (i >= lo && i <= hi) {
      if (i < 32u) {
        valid_lo |= (1u << i);
      } else {
        valid_hi |= (1u << (i - 32u));
      }
      if (v < min_sad) {
        min_sad = v;
        min_idx = static_cast<uint8_t>(i);
      }
      if (v > max_sad) {
        max_sad = v;
      }
    }
  }

  uint8_t asym_q8 = 0u;
  if (zaf_contrast != nullptr && is_aligned4(zaf_contrast)) {
    uint32_t lc = rd_u32(zaf_contrast, kZafContrastLeftOff);
    uint32_t rc = rd_u32(zaf_contrast, kZafContrastRightOff);
    while ((lc | rc) >= (1u << 23u)) {
      lc >>= 1u;
      rc >>= 1u;
    }
    const uint32_t sum = lc + rc;
    if (sum != 0u) {
      const uint32_t diff = (lc >= rc) ? (lc - rc) : (rc - lc);
      const uint32_t q = (diff * 255u) / sum;
      asym_q8 = (q > 255u) ? 255u : static_cast<uint8_t>(q);
    }
  }

  out->valid_lo = valid_lo;
  out->valid_hi = valid_hi;
  out->min_sad = min_sad;
  out->max_sad = max_sad;
  out->res_q6 = rd_u16(zaf_corr, kZafCorrResQ6Off);
  out->slope_q6 = rd_u16(zaf_corr, kZafCorrSlopeQ6Off);
  out->min_idx = min_idx;
  out->bottom_count = rd_u8(zaf_corr, kZafCorrBottomCountOff);
  out->repetition = rd_u8(zaf_corr, kZafCorrRepetitionOff);
  out->fake_bottom = rd_u8(zaf_corr, kZafCorrFakeBottomOff);
  out->asym_q8 = asym_q8;
  out->max_shift = static_cast<uint8_t>(ms);
  out->reserved = 0u;
  return min_idx;
}

// =============================================================================
// H6: Cold-safe `pps` clamp & `SetFocusCtrlMode(4)` S1-only vs `mode=0` pre-S1
// =============================================================================

GR4_HOOK_EXPORT uint16_t gr4_h6_clamp_pps(void* alc,
                                          uint16_t req_pps,
                                          int16_t temp_dc) {
  if (req_pps == 0u) return 0u;
  uint16_t cap = (temp_dc <= kColdTempThreshDc) ? kMaxColdPps : kMaxWarmPps;
  if (alc != nullptr) {
    const uint16_t stock_cap = AfLensControl_GetMaxFocusPps(alc);
    if (stock_cap < cap) {
      cap = stock_cap;
    }
  }
  if (cap == 0u) return 0u;
  uint16_t pps = (req_pps > cap) ? cap : req_pps;
  if (pps < kMinDrivePps) {
    pps = (cap < kMinDrivePps) ? cap : kMinDrivePps;
  }
  return pps;
}

GR4_HOOK_EXPORT uint32_t gr4_h6_set_focus_ctrl_mode(Gr4HookState* hs,
                                                    void* alc,
                                                    const Gr4H6Req* req) {
  if (hs == nullptr || alc == nullptr || req == nullptr) {
    return kH6ErrInvalid;
  }
  hs->s1_active = (req->s1_active != 0u) ? 1u : 0u;
  if (req->s1_active != 0u) {
    const uint8_t mode = (req->req_mode <= 4u) ? req->req_mode : 0u;
    (void)AfLensControl_SetFocusCtrlMode(alc, mode);
    hs->focus_ctrl_mode = mode;
    return kH6Ok;
  }

  // Pre-S1: STRICTLY forbid modes 1/2/3/4 (1,000 ms 4.5 V coil hold).
  const bool forced = (req->req_mode != 0u);
  if (forced) {
    ++hs->pre_s1_mode_clamps;
  }

  if (req->est_move_ms == 0u) {
    (void)AfLensControl_SetFocusCtrlMode(alc, 0u);
    hs->focus_ctrl_mode = 0u;
    return forced ? kH6ForcedMode0 : kH6Ok;
  }

  // Sum active pre-S1 actuation time inside the rolling 10,000 ms window.
  uint32_t used = 0u;
  for (uint32_t i = 0; i < kPreS1DutySlots; ++i) {
    const uint16_t dur = hs->pre_s1_slots[i].dur_ms;
    if (dur == 0u) continue;
    const uint32_t age = req->now_ms - hs->pre_s1_slots[i].ts_ms;
    if (age < kPreS1WindowMs) {
      used += dur;
    } else {
      hs->pre_s1_slots[i].dur_ms = 0u;
    }
  }
  hs->pre_s1_used_ms = (used > 0xffffu) ? 0xffffu : static_cast<uint16_t>(used);

  if (hs->pre_s1_has_moved != 0u) {
    const uint32_t since_start = req->now_ms - hs->pre_s1_last_ms;
    const uint32_t since_end = req->now_ms - hs->pre_s1_last_end_ms;
    if (since_start < kPreS1MinPeriodMs || since_end < kPreS1MinCooldownMs) {
      if (hs->focus_ctrl_mode != 0u) {
        (void)AfLensControl_SetFocusCtrlMode(alc, 0u);
        hs->focus_ctrl_mode = 0u;
      }
      ++hs->pre_s1_lockouts;
      return kH6DeniedRateLimit;
    }
  }

  if (used + static_cast<uint32_t>(req->est_move_ms) > kPreS1MaxDutyMs) {
    if (hs->focus_ctrl_mode != 0u) {
      (void)AfLensControl_SetFocusCtrlMode(alc, 0u);
      hs->focus_ctrl_mode = 0u;
    }
    ++hs->pre_s1_lockouts;
    return kH6DeniedDutyCap;
  }

  const uint8_t slot = hs->pre_s1_head;
  hs->pre_s1_slots[slot].ts_ms = req->now_ms;
  hs->pre_s1_slots[slot].dur_ms = req->est_move_ms;
  hs->pre_s1_head = static_cast<uint8_t>((slot + 1u) % kPreS1DutySlots);
  hs->pre_s1_used_ms = static_cast<uint16_t>(used + req->est_move_ms);
  hs->pre_s1_last_ms = req->now_ms;
  hs->pre_s1_last_end_ms = req->now_ms + req->est_move_ms;
  hs->pre_s1_has_moved = 1u;

  (void)AfLensControl_SetFocusCtrlMode(alc, 0u);
  hs->focus_ctrl_mode = 0u;
  return forced ? kH6ForcedMode0 : kH6Ok;
}

// =============================================================================
// H7: `cmd 0x590a(1)` + `0x5360e9b8(alc, pps)` backlash parity & exit restore
// =============================================================================

GR4_HOOK_EXPORT uint32_t gr4_h7_prepare_move(Gr4HookState* hs,
                                             void* alc,
                                             const Gr4H7MoveReq* req,
                                             Gr4H7MovePlan* out) {
  if (hs == nullptr || alc == nullptr || req == nullptr || out == nullptr) {
    return 1u;
  }
  int32_t lo = kSoftMinPulse;
  int32_t hi = kSoftMaxPulse;
  fenced_soft_limits(hs, lo, hi);

  const uint16_t pps = gr4_h6_clamp_pps(alc, req->req_pps, req->temp_dc);
  const int32_t tgt = clamp_i32(req->target_pulse, lo, hi);
  if (tgt == req->cur_pulse) {
    out->comp_target = tgt;
    out->steps = 0u;
    out->pps = pps;
    out->dir_diff = 0;
    out->dir = hs->last_approach_dir;
    out->is_reversal = 0u;
    return 0u;
  }

  if (pps == 0u) {
    return 1u;
  }

  const uint8_t dir = (tgt > req->cur_pulse) ? 0u : 1u;
  (void)AfLensControl_SetNoOvershoot(alc, 1u);
  hs->overshoot_disabled = 1u;

  // Query calibrated LFC(0x520f) (+ {0, 1, 2} lag when reading out in motion).
  const uint16_t query_pps = (req->moving_readout != 0u) ? pps : 0u;
  const int16_t dir_diff = AfLensControl_GetDirDiff(alc, query_pps);
  hs->last_dir_diff = dir_diff;

  const uint8_t is_rev = (dir != hs->last_approach_dir) ? 1u : 0u;
  int32_t comp_tgt = tgt;
  if (is_rev != 0u && dir_diff > 0) {
    const int32_t comp =
        (dir_diff > static_cast<int16_t>(kMaxBacklashCompPls))
            ? static_cast<int32_t>(kMaxBacklashCompPls)
            : static_cast<int32_t>(dir_diff);
    comp_tgt = (dir == 1u) ? (tgt - comp) : (tgt + comp);
    comp_tgt = clamp_i32(comp_tgt, lo, hi);
  }

  out->comp_target = comp_tgt;
  out->steps = clamp_steps(comp_tgt, req->cur_pulse, kMaxSegmentSteps);
  out->pps = pps;
  out->dir_diff = dir_diff;
  out->dir = dir;
  out->is_reversal = is_rev;
  // Defer committing `hs->last_approach_dir` until `gr4_h8_retarget_or_drive`
  // actually dispatches `MoveFocus`, so retrying after `kH8BusyGateRejected` or
  // `kH8ReversalStopIssued` preserves `is_reversal` and `dir_diff` compensation.
  return 0u;
}

GR4_HOOK_EXPORT uint32_t gr4_h7_restore_stock(Gr4HookState* hs, void* alc) {
  if (hs == nullptr || alc == nullptr) return 1u;
  (void)AfLensControl_SetNoOvershoot(alc, 0u);
  hs->overshoot_disabled = 0u;
  hs->last_approach_dir = 0u;
  hs->s1_active = 0u;
  return 0u;
}

// =============================================================================
// H8: Same-dir mid-slew retarget, stop-before-reverse, and unmasked fly-by DMA
// =============================================================================

GR4_HOOK_EXPORT uint32_t gr4_h8_retarget_or_drive(Gr4HookState* hs,
                                                  void* alc,
                                                  uint8_t* lfc,
                                                  const Gr4H8Req* req) {
  if (hs == nullptr || alc == nullptr || lfc == nullptr || req == nullptr ||
      !is_aligned4(lfc) || !is_aligned4(hs)) {
    return kH8ErrInvalid;
  }
  SmpByteGuard smp_guard(&hs->h8_smp_lock);
  if (!smp_guard.held) {
    return kH8BusyGateRejected;
  }
  const uint16_t pps = gr4_h6_clamp_pps(alc, req->req_pps, req->temp_dc);

  int32_t caller_lo = kSoftMinPulse;
  int32_t caller_hi = kSoftMaxPulse;
  fenced_soft_limits(hs, caller_lo, caller_hi);

  const uint32_t saved_cpsr = irq_save();
  dmb_ish();
  const int32_t lfc_hmin = rd_i32(lfc, kLfcHardMinOff);
  const int32_t lfc_bmin = rd_i32(lfc, kLfcBaseMinOff);
  const int32_t lfc_smin = rd_i32(lfc, kLfcSoftMinOff);
  const int32_t lfc_bmax = rd_i32(lfc, kLfcBaseMaxOff);
  const int32_t lfc_smax = rd_i32(lfc, kLfcSoftMaxOff);
  const int32_t lfc_hmax = rd_i32(lfc, kLfcHardMaxOff);
  // Fail closed on corrupt/inverted LFC stops or out-of-envelope calibration.
  // Honors per-unit shifted soft_min (e.g. -168) and rev>1/Mono/HDF (-159/-175).
  if (lfc_hmin < kStructHardMinPulse || lfc_hmax > kStructHardMaxPulse ||
      lfc_bmin < kStructBaseMinPulse || lfc_bmax > kStructBaseMaxPulse ||
      lfc_hmin > lfc_bmin || lfc_bmax > lfc_hmax || lfc_bmin >= lfc_bmax ||
      (lfc_bmax - lfc_bmin) > static_cast<int32_t>(kMaxSegmentSteps) ||
      lfc_smin >= lfc_smax || lfc_smin < lfc_bmin || lfc_smax > lfc_bmax) {
    irq_restore(saved_cpsr);
    return kH8ErrInvalid;
  }
  int32_t lo = (lfc_bmin > lfc_smin) ? lfc_bmin : lfc_smin;
  int32_t hi = (lfc_bmax < lfc_smax) ? lfc_bmax : lfc_smax;
  // Apply an explicit caller-tightened software limiter without letting the
  // default -160 nominal floor clip a per-unit calibrated soft_min < -160.
  if (hs->soft_min != kSoftMinPulse && caller_lo > lo) {
    lo = caller_lo;
  }
  if (hs->soft_max != kSoftMaxPulse && caller_hi < hi) {
    hi = caller_hi;
  }
  if (lo >= hi) {
    irq_restore(saved_cpsr);
    return kH8ErrInvalid;
  }
  const int32_t tgt = clamp_i32(req->target_pulse, lo, hi);
  const int32_t cur_pulse = rd_i32(lfc, kLfcCurPulseOff);
  if (cur_pulse < lfc_hmin || cur_pulse > lfc_hmax) {
    irq_restore(saved_cpsr);
    return kH8ErrInvalid;
  }
  const uint32_t rem_pls = rd_u32(lfc, kLfcRemPlsOff);
  const uint8_t busy = rd_u8(lfc, kLfcBusyOff);
  const uint8_t cur_dir = (rd_u32(lfc, kLfcCurDirOff) != 0u) ? 1u : 0u;
  dmb_ish();

  if (busy != 0u) {
    if (tgt == cur_pulse) {
      irq_restore(saved_cpsr);
      (void)AfLensControl_StopFocus(alc, hs->owner_id);
      return kH8StoppedAtTarget;
    }
    const uint8_t want_dir = (tgt > cur_pulse) ? 0u : 1u;
    if (want_dir == cur_dir) {
      // [BENCH-VERIFY] Direct same-dir replan stays caller-gated (CFW b19,
      // default OFF) and follows stock 0x8916 (0x53951fb8) write ordering.
      const bool gate_ok =
          (req->flyby_replan_enabled != 0u) && (hs->rev_pending == 0u) &&
          (rd_u8(lfc, kLfcDriveModeOff) == 3u) &&
          (rd_u8(lfc, kLfcGate1d3Off) == 0u) &&
          (rd_u8(lfc, kLfcSkipClampOff) == 0u) &&
          (rd_u8(lfc, kLfcStopReqOff) == 0u) &&
          (rd_u32(lfc, kLfcReplanStateOff) == 0u) && (rem_pls > 1u);
      if (gate_ok && pps > 0u) {
        // Write net remaining distance excluding [+0x188] overshoot; when
        // [+0x1ec] is active, stock 0x53954ffc re-adds [+0x188] itself.
        uint16_t cap = kMaxSegmentSteps;
        if (rd_u8(lfc, kLfcOvershootActOff) != 0u) {
          const uint16_t ov = rd_u16(lfc, kLfcOvershootPlsOff);
          cap = (ov < kMaxSegmentSteps)
                    ? static_cast<uint16_t>(kMaxSegmentSteps - ov)
                    : 0u;
        }
        const uint16_t new_rem = clamp_steps(tgt, cur_pulse, cap);
        if (new_rem > 0u) {
          wr_u16(lfc, kLfcReplanPpsOff, pps);
          wr_u16(lfc, kLfcReplanRemOff, new_rem);
          wr_u32(lfc, kLfcReplanSnapOff, rem_pls);
          dmb_ish();
          wr_u8(lfc, kLfcReplanReqOff, 1u);
          dmb_ish();
          irq_restore(saved_cpsr);
          atomic_inc_u32(&hs->h8_same_dir_replans);
          return kH8ReplannedSameDir;
        }
      }
      irq_restore(saved_cpsr);
      return kH8BusyGateRejected;
    }

    // Opposite direction while busy: NEVER touch [+0xe9] or [+0x1dc] and NEVER
    // call MoveFocus directly. Enforce StopFocus (cmd 0x8010) + >= 5 ms settle
    // anchored on the first observed `busy == 0` poll (`rev_pending`: 1 -> 2).
    irq_restore(saved_cpsr);
    hs->rev_target = tgt;
    hs->rev_pps = pps;
    hs->rev_dir = want_dir;
    hs->rev_stop_ms = req->now_ms;
    dmb_ish();
    if (hs->rev_pending == 1u) {
      return kH8ReversalSettling;
    }
    hs->rev_pending = 1u;
    atomic_inc_u32(&hs->h8_reversal_stops);
    (void)AfLensControl_StopFocus(alc, hs->owner_id);
    return kH8ReversalStopIssued;
  }

  irq_restore(saved_cpsr);

  if (tgt == cur_pulse) {
    hs->rev_pending = 0u;
    return kH8Noop;
  }
  if (pps == 0u) {
    return kH8ErrInvalid;
  }
  const uint8_t want_dir = (tgt > cur_pulse) ? 0u : 1u;
  const uint16_t steps = clamp_steps(tgt, cur_pulse, kMaxSegmentSteps);

  if (hs->rev_pending != 0u) {
    if (hs->rev_pending == 1u) {
      // Latch first-seen-idle timestamp so the full >= 5 ms settle runs after
      // the motor is actually observed idle (not from the last busy poll).
      hs->rev_pending = 2u;
      hs->rev_stop_ms = req->now_ms;
      return kH8ReversalSettling;
    }
    if ((req->now_ms - hs->rev_stop_ms) < kReversalSettleMs) {
      return kH8ReversalSettling;
    }
    const uint8_t rev_mode = (hs->s1_active != 0u) ? 3u : 0u;
    (void)AfLensControl_SetFocusCtrlMode(alc, rev_mode);
    hs->focus_ctrl_mode = rev_mode;
    // Literal 0x5360e2e8 returns 1 on OK, 0 on FAIL/BUSY/OWNER-MISMATCH.
    if (AfLensControl_MoveFocus(alc, hs->owner_id, steps, pps, want_dir) != 1u) {
      return kH8BusyGateRejected;
    }
    hs->rev_pending = 0u;
    hs->last_approach_dir = want_dir;
    dmb_ish();
    return kH8ReversalDispatched;
  }

  if (AfLensControl_MoveFocus(alc, hs->owner_id, steps, pps, want_dir) != 1u) {
    return kH8BusyGateRejected;
  }
  hs->last_approach_dir = want_dir;
  dmb_ish();
  return kH8DriveStarted;
}

GR4_HOOK_EXPORT uint32_t gr4_h8_stamp_flyby_dma(Gr4HookState* hs,
                                                const uint8_t* lfc,
                                                const Gr4H8FlybyReq* req,
                                                Gr4H8FlybyStamp* out) {
  if (lfc == nullptr || req == nullptr || out == nullptr || !is_aligned4(lfc)) {
    return 0u;
  }
  // Unmasked during active slew: bounded dmb-ish-ordered double-read snapshot
  // guards against cross-core LFC updates on 3-core SMP (Cores 0-2).
  int32_t mid_pulse = 0;
  uint8_t busy = 0u;
  uint8_t dir = 0u;
  for (uint32_t attempt = 0u; attempt < 3u; ++attempt) {
    const uint32_t saved_cpsr = irq_save();
    dmb_ish();
    const uint8_t b1 = rd_u8(lfc, kLfcBusyOff);
    const int32_t p1 = rd_i32(lfc, kLfcCurPulseOff);
    const uint8_t d1 = (rd_u32(lfc, kLfcCurDirOff) != 0u) ? 1u : 0u;
    dmb_ish();
    const int32_t p2 = rd_i32(lfc, kLfcCurPulseOff);
    const uint8_t b2 = rd_u8(lfc, kLfcBusyOff);
    irq_restore(saved_cpsr);
    mid_pulse = p1;
    busy = b1;
    dir = d1;
    if (p1 == p2 && b1 == b2) {
      break;
    }
  }

  const uint16_t pps = (busy != 0u) ? req->cur_pps : 0u;
  uint8_t lag = 0u;
  uint16_t smear_q2 = 0u;
  if (busy != 0u) {
    if (pps >= 2500u) {
      lag = 2u;
    } else if (pps >= 2200u) {
      lag = 1u;
    }
    // smear_q2 = pps * exp_us / 250_000 (overflow-safe 32-bit arithmetic).
    const uint32_t exp_clamped =
        (req->exp_us > 1000000u) ? 1000000u : req->exp_us;
    const uint32_t pps_clamped = (pps > kMaxWarmPps) ? kMaxWarmPps : pps;
    const uint32_t q = (pps_clamped * exp_clamped) / 250000u;
    smear_q2 = (q > 0xffffu) ? 0xffffu : static_cast<uint16_t>(q);
  }

  out->ts_us = req->ts_us;
  out->mid_pulse = mid_pulse;
  out->cur_pps = pps;
  out->smear_q2_pls = smear_q2;
  out->busy = busy;
  out->dir = dir;
  out->lag_pls = lag;
  out->pdaf_sharp = (busy == 0u || req->exp_us <= kFlybySharpMaxExpUs) ? 1u : 0u;
  if (hs != nullptr) {
    atomic_inc_u32(&hs->h8_flyby_stamps);
  }
  return 1u;
}

// =============================================================================
// H9: Direct `SM->still` S2 handoff (0x53653e9c / 0x53653ea8)
// =============================================================================

GR4_HOOK_EXPORT uint32_t gr4_h9_on_revert_msg(Gr4HookState* hs,
                                              void* lvc,
                                              const Gr4H9Req* req) {
  if (hs == nullptr || lvc == nullptr || req == nullptr) {
    return kH9ErrInvalid;
  }
  if (hs->h9_state == kH9AckedArmed || hs->h9_state == kH9Captured) {
    // Never double-fire the 0x53653910(lvc, 1, 0) completion ACK (including a
    // late duplicate between StopLV and the next `gr4_hook_on_s1` reset).
    ++hs->h9_dup_suppressed;
    return kH9AlreadyAcked;
  }
  const bool can_bypass = (hs->enabled != 0u) && (req->s2_held != 0u) &&
                          (req->svr == 0u) &&
                          (req->require_preview_revert == 0u) &&
                          is_caf_sm(req->active_sm);
  if (can_bypass) {
    // Transition state before invoking the ACK so synchronous re-entry cannot
    // double-fire `0x53653910(lvc, 1, 0)`.
    hs->h9_state = kH9AckedArmed;
    hs->h9_armed_ms = req->now_ms;
    hs->s2_ts_us = req->now_us;
    hs->ts_flags =
        static_cast<uint8_t>(hs->ts_flags | kTraceHasS2 | kTraceH9Bypassed);
    ++hs->h9_ack_count;
    (void)LiveViewControl_CompletionAck(lvc, 1u, 0u);
    return kH9BypassedAcked;
  }

  // Exact stock 0x53653e9c..0x53653ea8 revert call (never NACK (0, 1, 0)).
  (void)LiveViewControl_RequestModeSwitch(lvc, 0u, 1u, 1u);
  hs->h9_state = kH9RevertedStock;
  hs->active_sm = 9u;
  ++hs->h9_revert_count;
  return kH9FallbackStockRevert;
}

// Drop-in 4-byte BLX target for 0x53653ea8 (`BL 0x536539d0`).
GR4_HOOK_EXPORT uint32_t gr4_h9_lvc_revert_blx(void* lvc,
                                               uint32_t r1,
                                               uint32_t r2,
                                               uint32_t r3) {
  if (r1 == 0u && r2 == 1u && r3 == 1u) {
    Gr4H9Req req{};
    req.now_ms = g_gr4_hook_state.now_ms;
    req.now_us = g_gr4_hook_state.now_us;
    req.s2_held = g_gr4_hook_state.h9_s2_held;
    req.svr = g_gr4_hook_state.active_svr;
    req.require_preview_revert = g_gr4_hook_state.h9_require_preview_revert;
    req.active_sm = g_gr4_hook_state.active_sm;
    return gr4_h9_on_revert_msg(&g_gr4_hook_state, lvc, &req);
  }
  return LiveViewControl_RequestModeSwitch(lvc, r1, r2, r3);
}

GR4_HOOK_EXPORT uint32_t gr4_h9_poll_abort(Gr4HookState* hs,
                                           void* lvc,
                                           uint32_t flags,
                                           uint32_t now_ms) {
  if (hs == nullptr || lvc == nullptr || hs->h9_state != kH9AckedArmed) {
    return kH9PollUnchanged;
  }
  if ((flags & kH9PollStopLvArrived) != 0u) {
    hs->h9_state = kH9Captured;
    return kH9PollDisarmedForCapture;
  }
  const bool s2_released = (flags & kH9PollS2Held) == 0u;
  const bool cancelled = (flags & kH9PollRlsCancelled) != 0u;
  const bool timed_out = (now_ms - hs->h9_armed_ms) >= hs->h9_abort_timeout_ms;
  if (s2_released || cancelled || timed_out) {
    (void)LiveViewControl_RequestModeSwitch(lvc, 1u, 0u, 1u);
    hs->h9_state = kH9AbortedReverted;
    hs->active_sm = 9u;
    ++hs->h9_abort_count;
    return kH9PollAbortRevertFired;
  }
  return kH9PollUnchanged;
}

// =============================================================================
// H11: `0x50ac0000` Core 3 lock-free dual-seqlock IPC consumer & publisher
// =============================================================================

GR4_HOOK_EXPORT uint32_t gr4_h11_read_seqlock(Gr4HookState* hs,
                                              const volatile uint32_t* ipc_page,
                                              const Gr4H11Req* req,
                                              Core3PriorQ16* out) {
  if (out == nullptr || req == nullptr) {
    return kSeqlockBadMagicOrVersion;
  }
  reset_prior_fallback(out);

  const volatile uint32_t* base =
      (ipc_page != nullptr)
          ? ipc_page
          : reinterpret_cast<const volatile uint32_t*>(kCore3IpcPageVa);
  if ((reinterpret_cast<uintptr_t>(base) & 3u) != 0u) {
    return kSeqlockBadMagicOrVersion;
  }
  const volatile uint32_t* slot = base + kCore3RxOffsetWords;

  Core3SeqlockRead attempts[kCore3MaxRetries];
  zero_u32(attempts, sizeof(attempts) / 4u);

  uint8_t n_attempts = 0u;
  bool crc_failed = false;
  for (uint32_t t = 0; t < kCore3MaxRetries; ++t) {
    const uint32_t seq1 = slot[0];
    n_attempts = static_cast<uint8_t>(t + 1u);
    if ((seq1 & 1u) != 0u) {
      // Writer in flight: skip the 22 uncached payload/CRC reads.
      attempts[t].seq_before = seq1;
      attempts[t].seq_after = seq1;
      continue;
    }
    dmb_sy();
    // 21 aligned u32 words (84 B): magic, version, src_frame_id, n_boxes,
    // flags, and boxes[0..3] (4 x 16 B).
    copy_u32(&attempts[t].magic, slot + 1u, 21u);
    const uint32_t wire_crc = slot[22u];
    dmb_sy();
    const uint32_t seq2 = slot[0];

    attempts[t].seq_before = seq1;
    attempts[t].seq_after = seq2;

    if (seq1 == seq2) {
      // Mandatory IEEE CRC-32 over slot[1..21] (84 B): reject unconditionally
      // if kCore3FlagHasCrc32 is cleared or the digest mismatches slot[22].
      if ((attempts[t].flags & kCore3FlagHasCrc32) == 0u ||
          crc32_ieee(&attempts[t].magic, 84u) != wire_crc) {
        crc_failed = true;
      }
      break;
    }
  }

  uint8_t status = kSeqlockBadMagicOrVersion;
  if (!crc_failed) {
    status = af_frontier_seqlock(attempts, n_attempts, req->cur_frame_id,
                              req->min_score_q15, req->fast_pan != 0u,
                              req->roi_q16, out);
  }
  if (status != kSeqlockOk) {
    reset_prior_fallback(out);
  }
  if (hs != nullptr) {
    hs->core3_status = status;
    hs->core3_tile_mask = out->tile_mask;
    hs->core3_age_frames = out->age_frames;
    hs->core3_last_attempts = n_attempts;
  }
  return status;
}

GR4_HOOK_EXPORT uint32_t gr4_h11_publish_small_ycc(
    volatile uint32_t* ipc_page,
    const uint8_t* frame_obj,
    const Gr4H11FrameMeta* meta) {
  if (frame_obj == nullptr || meta == nullptr || !is_aligned4(frame_obj)) {
    return 0u;
  }
  const uint32_t ycc_pa = rd_u32(frame_obj, kFrameYccPtrOff);
  const uint32_t slot_idx = rd_u32(frame_obj, kFrameSlotIdxOff);
  if (ycc_pa < kImage1BasePa ||
      ycc_pa > (kImage1EndPa - kSmallYccSlotBytes) || slot_idx > 4u) {
    return 0u;
  }

  volatile uint32_t* slot =
      (ipc_page != nullptr)
          ? ipc_page
          : reinterpret_cast<volatile uint32_t*>(kCore3IpcPageVa);
  if ((reinterpret_cast<uintptr_t>(slot) & 3u) != 0u) {
    return 0u;
  }

  const uint32_t flags =
      (meta->sleep_or_stop != 0u ||
       (meta->sm <= 255u && is_caf_sm(static_cast<uint8_t>(meta->sm))))
          ? 0u
          : meta->flags;

  const uint32_t old_even = slot[0] & ~1u;
  slot[0] = old_even + 1u;
  dmb_sy();
  slot[1] = kCore3FrameMagic;
  slot[2] = kCore3SeqlockVersion;
  slot[3] = meta->frame_id;
  slot[4] = ycc_pa;
  slot[5] = slot_idx;
  slot[6] = static_cast<uint32_t>(meta->w) |
            (static_cast<uint32_t>(meta->h) << 16u);
  slot[7] = static_cast<uint32_t>(meta->stride) |
            (static_cast<uint32_t>(meta->sm) << 16u);
  slot[8] = flags;
  slot[9] = static_cast<uint32_t>(static_cast<uint16_t>(meta->gyro_xyz[0])) |
            (static_cast<uint32_t>(static_cast<uint16_t>(meta->gyro_xyz[1]))
             << 16u);
  slot[10] = static_cast<uint32_t>(static_cast<uint16_t>(meta->gyro_xyz[2]));
  uint32_t cnt_lo = 0u;
  uint32_t cnt_hi = 0u;
  read_cntpct_pl1(cnt_lo, cnt_hi);
  slot[kCore3TxCntpctLoWord] = cnt_lo;
  slot[kCore3TxCntpctHiWord] = cnt_hi;
  for (uint32_t i = 13u; i < 16u; ++i) {
    slot[i] = 0u;
  }
  dmb_sy();
  slot[0] = old_even + 2u;
  dsb_sy();
  return 1u;
}

// =============================================================================
// Stage A telemetry: `gr4_af_trace_v1` CRC32-framed binary encoder & ring
// =============================================================================

GR4_HOOK_EXPORT uint32_t gr4_trace_v1_ring_init(uint8_t* ring_buf,
                                                uint32_t ring_bytes) {
  if (ring_buf == nullptr || !is_aligned4(ring_buf) ||
      ring_bytes < (sizeof(Gr4AfTraceRingHeader) + kTraceV1RecordLen)) {
    return 0u;
  }
  uint32_t cap = (ring_bytes - sizeof(Gr4AfTraceRingHeader)) / kTraceV1RecordLen;
  if (cap > 0xffffu) cap = 0xffffu;
  auto* hdr = reinterpret_cast<Gr4AfTraceRingHeader*>(ring_buf);
  hdr->magic = kTraceV1RingMagic;
  hdr->capacity_slots = static_cast<uint16_t>(cap);
  hdr->record_len = kTraceV1RecordLen;
  hdr->write_seq = 0u;
  hdr->overwritten = 0u;
  return cap;
}

GR4_HOOK_EXPORT uint32_t gr4_trace_v1_encode(Gr4AfTraceV1* rec, uint32_t seq) {
  if (rec == nullptr || !is_aligned4(rec)) return 0u;
  rec->magic = kTraceV1Magic;
  rec->version = kTraceV1Version;
  rec->record_len = kTraceV1RecordLen;
  rec->seq = seq;
  const uint32_t crc = crc32_ieee(rec, kTraceV1RecordLen - 4u);
  rec->crc32 = crc;
  return crc;
}

GR4_HOOK_EXPORT uint32_t gr4_trace_v1_ring_push(uint8_t* ring_buf,
                                                const Gr4AfTraceV1* in_rec) {
  if (ring_buf == nullptr || in_rec == nullptr || !is_aligned4(ring_buf) ||
      !is_aligned4(in_rec)) {
    return 0u;
  }
  auto* hdr = reinterpret_cast<Gr4AfTraceRingHeader*>(ring_buf);
  if (hdr->magic != kTraceV1RingMagic || hdr->record_len != kTraceV1RecordLen ||
      hdr->capacity_slots == 0u) {
    return 0u;
  }
  const uint32_t seq = hdr->write_seq;
  const uint32_t cap = hdr->capacity_slots;
  const uint32_t slot = seq % cap;
  auto* dst = reinterpret_cast<Gr4AfTraceV1*>(
      ring_buf + sizeof(Gr4AfTraceRingHeader) + slot * kTraceV1RecordLen);
  copy_u32(dst, in_rec, (kTraceV1RecordLen - 4u) / 4u);
  (void)gr4_trace_v1_encode(dst, seq);
  dmb_sy();
  hdr->write_seq = seq + 1u;
  if (seq >= cap) {
    ++hdr->overwritten;
  }
  return seq + 1u;
}
