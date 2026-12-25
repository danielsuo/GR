// Freestanding C++17 code-cave hook activating Ricoh GR III/IIIx's latent
// SwFocusLimiter path in CafProcess::UpdateFocusLimitState (0x533f4a50, BL hook
// at 0x533f4a6c) with hard-endstop-bounded pulse clamping and reversal backlash
// compensation. Zero exceptions, RTTI, heap, or static constructors.

#include <stdint.h>

#include "gr_cave_abi.hpp"

extern "C" {
// Resolved from `ld/gr3_v221_syms.ld`.
uint32_t AfOtherAccess_GetFocusLimitMode(void* af_other_access, uint32_t use_cached);
extern const gr::hooks::SwFocusLimiterConfig g_sw_focus_limiter_cfg;
extern gr::hooks::SwFocusLimiterTelemetry g_sw_focus_limiter_tel;
}

namespace {

// Hard mechanical safety cap on directional backlash compensation (never exceeds
// stock backlash envelope).
constexpr uint8_t kMaxBacklashPulses = 24;

inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

}  // namespace

extern "C" __attribute__((section(".text.entry"), used)) uint32_t
gr_cave_sw_focus_limiter(void* af_other_access, uint32_t use_cached) {
  const uint32_t stock_mode =
      AfOtherAccess_GetFocusLimitMode(af_other_access, use_cached);

  const gr::hooks::SwFocusLimiterConfig& cfg = g_sw_focus_limiter_cfg;
  if (cfg.enabled == 0u) {
    return stock_mode;
  }

  // Enforce immutable factory hardware bounds first, then intersect user window.
  const int32_t hw_lo = cfg.hw_min_pulse;
  const int32_t hw_hi = (cfg.hw_max_pulse >= hw_lo) ? cfg.hw_max_pulse : hw_lo;
  int32_t win_lo = clamp_i32(cfg.min_pulse, hw_lo, hw_hi);
  int32_t win_hi = clamp_i32(cfg.max_pulse, hw_lo, hw_hi);
  if (win_lo > win_hi) {
    win_hi = win_lo;
  }

  const int32_t clamped = clamp_i32(cfg.candidate_pulse, win_lo, win_hi);
  const uint8_t clamp_applied = (clamped != cfg.candidate_pulse) ? 1u : 0u;

  // Apply bounded directional backlash compensation when approaching from the
  // opposite direction, still strictly clamped within [hw_lo, hw_hi]. Compare
  // directly and accumulate in 64 bits to eliminate signed int32_t overflow UB
  // on extreme candidate/window bounds.
  const int8_t implied_dir =
      (clamped > cfg.candidate_pulse)
          ? 1
          : ((clamped < cfg.candidate_pulse) ? -1 : 0);
  const uint8_t lash = (cfg.backlash_pulses <= kMaxBacklashPulses)
                           ? cfg.backlash_pulses
                           : kMaxBacklashPulses;
  int32_t compensated = clamped;
  uint8_t backlash_applied = 0u;
  if (lash > 0u && implied_dir != 0 && cfg.last_move_dir != 0 &&
      implied_dir != cfg.last_move_dir) {
    const int64_t precomp =
        static_cast<int64_t>(clamped) +
        static_cast<int64_t>(implied_dir) * static_cast<int64_t>(lash);
    const int64_t lo64 = static_cast<int64_t>(hw_lo);
    const int64_t hi64 = static_cast<int64_t>(hw_hi);
    compensated = static_cast<int32_t>(
        (precomp < lo64) ? lo64 : ((precomp > hi64) ? hi64 : precomp));
    backlash_applied = (compensated != clamped) ? 1u : 0u;
  }

  uint32_t effective_mode = stock_mode;
  if (cfg.override_mode >= 1u && cfg.override_mode <= 3u) {
    effective_mode = static_cast<uint32_t>(cfg.override_mode);
  }

  gr::hooks::SwFocusLimiterTelemetry& tel = g_sw_focus_limiter_tel;
  tel.invocations += 1u;
  tel.stock_mode = stock_mode;
  tel.effective_mode = effective_mode;
  tel.clamped_pulse = clamped;
  tel.compensated_pulse = compensated;
  tel.clamp_applied = clamp_applied;
  tel.backlash_applied = backlash_applied;
  tel.reserved = 0u;

  return effective_mode;
}
