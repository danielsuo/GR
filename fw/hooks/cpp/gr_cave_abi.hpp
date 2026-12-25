// Clean-room freestanding C++17 ABI shared between Ricoh GR A7RTOS code caves
// and the Rust test/simulation harness (`gr-fw-hooks` / `gr-sim-cpu-rtos`).
// Layout is fixed-width, little-endian, 4-byte aligned, and carries zero
// proprietary firmware bytes.
#pragma once

#include <stdint.h>

#define GR_CAVE_ENTRY \
  extern "C" __attribute__((section(".text.entry"), used, noinline))

namespace gr::hooks {

enum class FocusLimitMode : uint8_t {
  Off = 0,
  MacroWindow = 1,
  NearPriority = 2,
  FarInfinity = 3,
};

// Runtime control block at `g_sw_focus_limiter_cfg` (0x5f13f000, 24 bytes).
struct SwFocusLimiterConfig {
  uint8_t enabled;             // 0 = exact stock pass-through, 1 = active
  uint8_t override_mode;       // FocusLimitMode value (1..=3 when active)
  int8_t last_move_dir;        // -1 = toward infinity, 0 = idle, +1 = toward macro
  uint8_t backlash_pulses;     // directional reversal pre-comp (capped to kMaxBacklash)
  int32_t min_pulse;           // requested near/far window lower bound
  int32_t max_pulse;           // requested near/far window upper bound
  int32_t hw_min_pulse;        // immutable optical/mechanical floor (never crossed)
  int32_t hw_max_pulse;        // immutable optical/mechanical ceiling (never crossed)
  int32_t candidate_pulse;     // proposed focus target pulse to clamp
};
static_assert(sizeof(SwFocusLimiterConfig) == 24, "SwFocusLimiterConfig ABI drift");

// Telemetry written by `gr_cave_sw_focus_limiter` at `g_sw_focus_limiter_tel`
// (0x5f13f020, 24 bytes) only when `enabled != 0`.
struct SwFocusLimiterTelemetry {
  uint32_t invocations;
  uint32_t stock_mode;
  uint32_t effective_mode;
  int32_t clamped_pulse;
  int32_t compensated_pulse;
  uint8_t clamp_applied;
  uint8_t backlash_applied;
  uint16_t reserved;
};
static_assert(sizeof(SwFocusLimiterTelemetry) == 24, "SwFocusLimiterTelemetry ABI drift");

// Runtime control block at `g_zaf_conf_cfg` (0x5f13f040, 16 bytes).
struct ZafConfConfig {
  uint8_t enabled;               // 0 = exact stock pass-through, 1 = NEON MLP gate
  uint8_t min_confidence_q8;     // Q0.8 threshold (e.g. 128 = 0.50)
  uint8_t second_best_ratio_q7;  // Q0.7 SAD_best / SAD_second in [0, 127] (high = ambiguous)
  uint8_t max_flip_pct_q7;       // Q0.7 advisory flip ceiling for alias tag
  uint16_t noise_floor_per_px;   // estimated per-sample shot-noise floor (ADU)
  uint16_t reserved;
  uint32_t left_contrast_hint;   // optional L-channel contrast (0 = ignore asymmetry)
  uint32_t flags;                // bit 0: soft attenuate instead of hard zero
};
static_assert(sizeof(ZafConfConfig) == 16, "ZafConfConfig ABI drift");

// Telemetry written by `gr_cave_zaf_conf_neon` at `g_zaf_conf_tel`
// (0x5f13f060, 24 bytes) only when `enabled != 0`.
struct ZafConfTelemetry {
  uint32_t invocations;
  uint32_t raw_contrast;
  uint32_t effective_contrast;
  uint16_t max_adj_diff;
  uint16_t sign_flips;
  uint8_t confidence_q8;
  uint8_t gate_passed;
  uint8_t noise_rejected;
  uint8_t alias_rejected;
  int16_t mlp_logit_q7;
  uint16_t reserved;
};
static_assert(sizeof(ZafConfTelemetry) == 24, "ZafConfTelemetry ABI drift");

}  // namespace gr::hooks
