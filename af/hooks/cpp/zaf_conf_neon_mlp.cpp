// Freestanding C++17 + ARMv7 NEON INT8 PhaseConf-MLP (8 -> 16 -> 1) code-cave
// hook for Ricoh GR III/IIIx v2.21/v1.71 and GR IV v1.21 A7RTOS ZAF contrast
// gating. Rejects low-light shot-noise spikes and periodic-pattern false-lock
// aliases while preserving genuine single-edge and portrait-ramp PDAF locks.
// Zero exceptions, RTTI, heap, libgcc division calls, or writable globals.

#include <arm_neon.h>
#include <stdint.h>

#include "gr_cave_abi.hpp"
#include "phase_conf_mlp_weights.hpp"

extern "C" {
#if defined(GR_TARGET_GR4)
uint32_t ZafContrastBase_CalcFirstDiff(void* self, const uint16_t* samples,
                                       uint32_t count);
#else
uint32_t ZafContrastBase_CalcFirstDiff(void* self, const uint16_t* samples,
                                       uint32_t pairs, uint32_t lag);
#endif
extern const gr::hooks::ZafConfConfig g_zaf_conf_cfg;
extern gr::hooks::ZafConfTelemetry g_zaf_conf_tel;
}

namespace {

inline int8_t sat_s8(int32_t v) {
  if (v > 127) return 127;
  if (v < -127) return -127;
  return static_cast<int8_t>(v);
}

inline uint8_t sat_u8(int32_t v) {
  if (v > 255) return 255;
  if (v < 0) return 0;
  return static_cast<uint8_t>(v);
}

struct WaveformStats {
  uint16_t max_adj_diff;
  uint16_t sign_flips;
  uint16_t strong_edges;
};

inline uint16_t sat_u16(uint64_t v) {
  return (v > 0xffffull) ? 0xffffu : static_cast<uint16_t>(v);
}

inline uint32_t add_sat_u32(uint32_t a, uint32_t b) {
  return (a > (0xffffffffu - b)) ? 0xffffffffu : (a + b);
}

inline uint32_t mul_sat_u32(uint32_t a, uint32_t b) {
  const uint64_t p = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
  return (p > 0xffffffffull) ? 0xffffffffu : static_cast<uint32_t>(p);
}

// Extracts max lagged |w[i + lag] - w[i]| (via ARMv7 NEON 8-lane vabdq_u16 /
// vmaxq_u16) plus noise-deadbanded derivative sign reversals and separated
// stripe transitions across i in [0, pairs), strictly within w[0 .. pairs + lag).
WaveformStats analyze_waveform_neon(const uint16_t* samples, uint32_t pairs,
                                    uint32_t lag, uint16_t deadband) {
  WaveformStats st{0u, 0u, 0u};
  if (samples == nullptr || pairs == 0u || lag == 0u ||
      lag > 0x7fffffffu || pairs > (0x7fffffffu - lag)) {
    return st;
  }

  uint16x8_t vmax8 = vdupq_n_u16(0);
  uint32_t i = 0u;
  for (; (pairs - i) >= 8u; i += 8u) {
    const uint16x8_t a = vld1q_u16(samples + i);
    const uint16x8_t b = vld1q_u16(samples + i + lag);
    const uint16x8_t d = vabdq_u16(a, b);
    vmax8 = vmaxq_u16(vmax8, d);
  }
  if (i > 0u) {
    const uint16x4_t m4 = vmax_u16(vget_low_u16(vmax8), vget_high_u16(vmax8));
    const uint16x4_t m2 = vpmax_u16(m4, m4);
    const uint16x4_t m1 = vpmax_u16(m2, m2);
    st.max_adj_diff = vget_lane_u16(m1, 0);
  }
  for (; i < pairs; ++i) {
    const uint16_t a = samples[i];
    const uint16_t b = samples[i + lag];
    const uint16_t d = (a >= b) ? static_cast<uint16_t>(a - b)
                                : static_cast<uint16_t>(b - a);
    if (d > st.max_adj_diff) {
      st.max_adj_diff = d;
    }
  }

  const uint16_t db =
      static_cast<uint16_t>((deadband > 2u) ? (deadband >> 1) : 2u);
  const uint16_t stripe_thr = static_cast<uint16_t>(
      (st.max_adj_diff > 16u) ? (st.max_adj_diff >> 2) : 8u);

  uint64_t strong_acc = 0u;
  uint64_t flips_acc = 0u;
  uint32_t k = 0u;
  if (pairs >= 9u) {
    // 8-wide ARMv7 NEON extraction of strong-edge count and consecutive lagged-
    // difference sign reversals; max index read is `k + 8 + lag < pairs + lag`.
    const uint16x8_t v_stripe = vdupq_n_u16(stripe_thr);
    const uint16x8_t v_db = vdupq_n_u16(db);
    uint32x4_t v_strong = vdupq_n_u32(0);
    uint32x4_t v_flips = vdupq_n_u32(0);
    for (; (pairs - k) >= 9u; k += 8u) {
      const uint16x8_t a0 = vld1q_u16(samples + k);
      const uint16x8_t b0 = vld1q_u16(samples + k + lag);
      const uint16x8_t a1 = vld1q_u16(samples + k + 1u);
      const uint16x8_t b1 = vld1q_u16(samples + k + 1u + lag);
      const uint16x8_t d0 = vabdq_u16(b0, a0);
      const uint16x8_t d1 = vabdq_u16(b1, a1);
      v_strong = vpadalq_u16(v_strong, vshrq_n_u16(vcgtq_u16(d0, v_stripe), 15));
      const uint16x8_t active =
          vandq_u16(vcgtq_u16(d0, v_db), vcgtq_u16(d1, v_db));
      const uint16x8_t pos_to_neg =
          vandq_u16(vcgtq_u16(b0, a0), vcltq_u16(b1, a1));
      const uint16x8_t neg_to_pos =
          vandq_u16(vcltq_u16(b0, a0), vcgtq_u16(b1, a1));
      const uint16x8_t rev =
          vandq_u16(active, vorrq_u16(pos_to_neg, neg_to_pos));
      v_flips = vpadalq_u16(v_flips, vshrq_n_u16(rev, 15));
    }
    const uint64x2_t s2 = vpaddlq_u32(v_strong);
    const uint64x2_t f2 = vpaddlq_u32(v_flips);
    strong_acc = vgetq_lane_u64(s2, 0) + vgetq_lane_u64(s2, 1);
    flips_acc = vgetq_lane_u64(f2, 0) + vgetq_lane_u64(f2, 1);
  }

  int32_t prev_sign = 0;
  if (k > 0u) {
    const int32_t p = static_cast<int32_t>(samples[k - 1u + lag]) -
                      static_cast<int32_t>(samples[k - 1u]);
    if (p > static_cast<int32_t>(db)) prev_sign = 1;
    if (-p > static_cast<int32_t>(db)) prev_sign = -1;
  }
  for (; k < pairs; ++k) {
    const int32_t diff = static_cast<int32_t>(samples[k + lag]) -
                         static_cast<int32_t>(samples[k]);
    const int32_t adiff = (diff >= 0) ? diff : -diff;
    if (adiff > static_cast<int32_t>(stripe_thr)) {
      strong_acc += 1u;
    }
    if (adiff > static_cast<int32_t>(db)) {
      const int32_t s = (diff > 0) ? 1 : -1;
      if (prev_sign != 0 && s != prev_sign) {
        flips_acc += 1u;
      }
      prev_sign = s;
    }
  }
  st.strong_edges = sat_u16(strong_acc);
  st.sign_flips = sat_u16(flips_acc);
  // Plateau-separated square stripes (e.g. Venetian blinds with flat tops):
  // N >= 6 strong transitions imply at least N - 1 alternating slope reversals.
  if (st.strong_edges >= 6u && st.sign_flips < (st.strong_edges - 1u)) {
    st.sign_flips = static_cast<uint16_t>(st.strong_edges - 1u);
  }
  return st;
}

// ARMv7 NEON INT8 8 -> 16 -> 1 ReLU MLP returning logit in Q7.
int16_t run_phase_conf_mlp_neon(const int8_t feat[8]) {
  const int8x8_t vx = vld1_s8(feat);
  int16_t hidden[16];

  for (int u = 0; u < 16; ++u) {
    const int8x8_t vw = vld1_s8(gr::hooks::weights::kPhaseConfW1[u]);
    const int16x8_t prod = vmull_s8(vx, vw);
    const int32x4_t sum4 = vpaddlq_s16(prod);
    const int64x2_t sum2 = vpaddlq_s32(sum4);
    int32_t acc = static_cast<int32_t>(vgetq_lane_s64(sum2, 0) +
                                       vgetq_lane_s64(sum2, 1));
    // ReLU + Q13 -> Q7 activation clamp to [0, 127].
    acc >>= 6;
    if (acc < 0) acc = 0;
    if (acc > 127) acc = 127;
    hidden[u] = static_cast<int16_t>(acc);
  }

  // Vectorized output dot product across all 16 hidden units via NEON.
  const int8x8_t h_lo = vmovn_s16(vld1q_s16(hidden));
  const int8x8_t h_hi = vmovn_s16(vld1q_s16(hidden + 8));
  const int8x8_t w_lo = vld1_s8(gr::hooks::weights::kPhaseConfW2);
  const int8x8_t w_hi = vld1_s8(gr::hooks::weights::kPhaseConfW2 + 8);
  int16x8_t acc16 = vmull_s8(h_lo, w_lo);
  acc16 = vmlal_s8(acc16, h_hi, w_hi);
  const int32x4_t out4 = vpaddlq_s16(acc16);
  const int64x2_t out2 = vpaddlq_s32(out4);
  int32_t logit = (static_cast<int32_t>(vgetq_lane_s64(out2, 0) +
                                        vgetq_lane_s64(out2, 1)) >>
                   6) +
                  static_cast<int32_t>(gr::hooks::weights::kPhaseConfB2);
  if (logit > 32767) logit = 32767;
  if (logit < -32768) logit = -32768;
  return static_cast<int16_t>(logit);
}

// Shift-only normalization `min(127, (num * 128) / max(1, den))` via 7-bit
// long division so zero libgcc division symbols are ever emitted; overflow-safe
// across the full `uint32_t` range (including `den >= 1u << 31`).
uint8_t ratio_q7(uint32_t num, uint32_t den) {
  if (den == 0u) return (num > 0u) ? 127u : 0u;
  if (num >= den) return 127u;
  uint32_t q = 0u;
  uint32_t rem = num;
  for (int b = 6; b >= 0; --b) {
    const uint32_t gap = den - rem;
    if (rem >= gap) {
      rem -= gap;
      q |= (1u << b);
    } else {
      rem <<= 1;
    }
  }
  return (q > 127u) ? 127u : static_cast<uint8_t>(q);
}

uint32_t evaluate_and_gate(uint32_t raw_contrast, const uint16_t* samples,
                           uint32_t pairs, uint32_t lag,
                           const gr::hooks::ZafConfConfig& cfg) {
  const WaveformStats st =
      analyze_waveform_neon(samples, pairs, lag, cfg.noise_floor_per_px);

  const uint32_t span = add_sat_u32(pairs, 1u);
  const uint32_t span_den = add_sat_u32(span, 1u);
  const uint32_t total_noise = mul_sat_u32(cfg.noise_floor_per_px, span);
  const int32_t snr_q7 =
      (raw_contrast > total_noise)
          ? static_cast<int32_t>(
                ratio_q7(raw_contrast - total_noise, raw_contrast))
          : -static_cast<int32_t>(ratio_q7(total_noise - raw_contrast,
                                           add_sat_u32(total_noise, 1u)));

  // Crest: genuine edge concentrates total variation in a compact transition;
  // shot noise spreads it across all `pairs` lagged differences.
  const uint32_t crest_q7 = ratio_q7(static_cast<uint32_t>(st.max_adj_diff) * 4u,
                                     add_sat_u32(raw_contrast, 1u));

  // Local peak-to-noise coherence: max_adj_diff vs 4 * per-pixel noise floor.
  const uint32_t peak_ref =
      static_cast<uint32_t>(cfg.noise_floor_per_px) * 4u + 16u;
  const uint32_t peak_snr_q7 =
      (st.max_adj_diff > peak_ref)
          ? static_cast<uint32_t>(
                ratio_q7(st.max_adj_diff, st.max_adj_diff + peak_ref))
          : 0u;

  // Sign-flip rate (scaled x2 so >=50% flips saturates at 127).
  const uint32_t flip_q7 =
      ratio_q7(static_cast<uint32_t>(st.sign_flips) * 2u, span_den);

  // L/R channel contrast asymmetry if caller supplied L contrast hint.
  uint32_t asym_q7 = 0u;
  if (cfg.left_contrast_hint > 0u) {
    const uint32_t hi = (cfg.left_contrast_hint > raw_contrast)
                            ? cfg.left_contrast_hint
                            : raw_contrast;
    const uint32_t lo = (cfg.left_contrast_hint > raw_contrast)
                            ? raw_contrast
                            : cfg.left_contrast_hint;
    asym_q7 = ratio_q7(hi - lo, hi);
  }

  // Multi-stripe periodicity: many strong edges + repeated sign reversals.
  const uint32_t stripe_q7 =
      (st.sign_flips >= 4u && st.strong_edges >= 6u)
          ? ratio_q7(static_cast<uint32_t>(st.strong_edges) * 3u, span_den)
          : 0u;

  alignas(8) const int8_t feat[8] = {
      sat_s8(snr_q7),
      sat_s8(static_cast<int32_t>(crest_q7)),
      sat_s8(static_cast<int32_t>(peak_snr_q7)),
      sat_s8(static_cast<int32_t>(flip_q7)),
      sat_s8(static_cast<int32_t>(cfg.second_best_ratio_q7 & 0x7fu)),
      sat_s8(static_cast<int32_t>(asym_q7)),
      sat_s8(static_cast<int32_t>(stripe_q7)),
      64,
  };

  const int16_t logit_q7 = run_phase_conf_mlp_neon(feat);
  // Piecewise-linear calibrated sigmoid mapping logit_q7 in [-128, +128] -> Q0.8.
  const uint8_t conf_q8 = sat_u8(128 + static_cast<int32_t>(logit_q7));
  const uint8_t passed = (conf_q8 >= cfg.min_confidence_q8) ? 1u : 0u;

  const uint8_t flip_thr =
      (cfg.max_flip_pct_q7 > 0u) ? cfg.max_flip_pct_q7 : 32u;
  const uint8_t noise_rej =
      (passed == 0u && (snr_q7 <= 16 || peak_snr_q7 == 0u)) ? 1u : 0u;
  const uint8_t alias_rej =
      (passed == 0u && noise_rej == 0u &&
       (flip_q7 >= flip_thr || cfg.second_best_ratio_q7 >= 96u ||
        stripe_q7 >= 32u))
          ? 1u
          : 0u;

  uint32_t effective = raw_contrast;
  if (passed == 0u) {
    if ((cfg.flags & 1u) != 0u) {
      effective = static_cast<uint32_t>(
          (static_cast<uint64_t>(raw_contrast) *
           static_cast<uint64_t>(conf_q8)) >>
          8);
    } else {
      effective = 0u;
    }
  }

  gr::hooks::ZafConfTelemetry& tel = g_zaf_conf_tel;
  tel.invocations += 1u;
  tel.raw_contrast = raw_contrast;
  tel.effective_contrast = effective;
  tel.max_adj_diff = st.max_adj_diff;
  tel.sign_flips = st.sign_flips;
  tel.confidence_q8 = conf_q8;
  tel.gate_passed = passed;
  tel.noise_rejected = noise_rej;
  tel.alias_rejected = alias_rej;
  tel.mlp_logit_q7 = logit_q7;
  tel.reserved = 0u;

  return effective;
}

}  // namespace

#if defined(GR_TARGET_GR4)
extern "C" __attribute__((section(".text.entry"), used)) uint32_t
gr_cave_zaf_conf_neon(void* self, const uint16_t* samples, uint32_t count) {
  // Stock GR4 ZafContrastBase::CalcFirstDiff takes sample count `count` in r2
  // and computes `count - 1` adjacent differences (lag = 1).
  const uint32_t raw =
      (count >= 2u) ? ZafContrastBase_CalcFirstDiff(self, samples, count) : 0u;
  const gr::hooks::ZafConfConfig& cfg = g_zaf_conf_cfg;
  if (cfg.enabled == 0u) {
    return raw;
  }
  const uint32_t pairs = (count > 0u) ? (count - 1u) : 0u;
  return evaluate_and_gate(raw, samples, pairs, /*lag=*/1u, cfg);
}
#else
extern "C" __attribute__((section(".text.entry"), used)) uint32_t
gr_cave_zaf_conf_neon(void* self, const uint16_t* samples, uint32_t pairs,
                      uint32_t lag) {
  // Stock GR3/IIIx ZafContrastBase::CalcFirstDiff takes pair count `pairs` in
  // r2 and pair lag `lag` in r3, summing |samples[i] - samples[i + lag]| for
  // i in [0, pairs) within `samples[0 .. pairs + lag)`.
  const uint32_t raw =
      (pairs > 0u && lag > 0u && lag <= 0x7fffffffu &&
       pairs <= (0x7fffffffu - lag))
          ? ZafContrastBase_CalcFirstDiff(self, samples, pairs, lag)
          : 0u;
  const gr::hooks::ZafConfConfig& cfg = g_zaf_conf_cfg;
  if (cfg.enabled == 0u) {
    return raw;
  }
  return evaluate_and_gate(raw, samples, pairs, lag, cfg);
}
#endif
