// Freestanding scalar INT8 PhaseConf-MLP (8 -> 16 -> 1 ReLU, 145 B weights)
// for Ricoh GR IV v1.21 A7RTOS P02 (`ZafContrast::EvaluateContrastGate`).
// Bit-exact with `fw/hooks/cpp/zaf_conf_neon_mlp.cpp` and
// `fw/hooks/weights/phase_conf_mlp_v1.json`, with strictly ZERO VFP/NEON
// instructions, zero libgcc division, zero heap, and zero writable globals.

#include <stdint.h>

#include "../../cpp/gr_cave_abi.hpp"
#include "../../cpp/phase_conf_mlp_weights.hpp"
#include "gr4_cfw_af_abi.hpp"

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

inline uint16_t sat_u16(uint32_t v) {
  return (v > 0xffffu) ? 0xffffu : static_cast<uint16_t>(v);
}

inline uint32_t add_sat_u32(uint32_t a, uint32_t b) {
  return (a > (0xffffffffu - b)) ? 0xffffffffu : (a + b);
}

inline uint32_t mul_sat_u32(uint32_t a, uint32_t b) {
  const uint64_t p = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
  return (p > 0xffffffffull) ? 0xffffffffu : static_cast<uint32_t>(p);
}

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

struct WaveStats {
  uint16_t max_adj_diff;
  uint16_t sign_flips;
  uint16_t strong_edges;
};

// Mirrors `analyze_waveform_neon` (lag = 1) using pure scalar integer ops.
WaveStats analyze_waveform_scalar(const uint16_t* samples, uint32_t pairs,
                                  uint16_t deadband) {
  WaveStats st{0u, 0u, 0u};
  if (samples == nullptr || pairs == 0u) return st;

  for (uint32_t i = 0u; i < pairs; ++i) {
    const uint16_t a = samples[i];
    const uint16_t b = samples[i + 1u];
    const uint16_t d = (a >= b) ? static_cast<uint16_t>(a - b)
                                : static_cast<uint16_t>(b - a);
    if (d > st.max_adj_diff) st.max_adj_diff = d;
  }

  const int32_t db = (deadband > 2u) ? static_cast<int32_t>(deadband >> 1) : 2;
  const int32_t stripe_thr =
      (st.max_adj_diff > 16u) ? static_cast<int32_t>(st.max_adj_diff >> 2) : 8;

  uint32_t strong_acc = 0u;
  uint32_t flips_acc = 0u;
  int32_t prev_sign = 0;
  for (uint32_t k = 0u; k < pairs; ++k) {
    const int32_t diff =
        static_cast<int32_t>(samples[k + 1u]) - static_cast<int32_t>(samples[k]);
    const int32_t adiff = (diff >= 0) ? diff : -diff;
    if (adiff > stripe_thr) strong_acc = add_sat_u32(strong_acc, 1u);
    if (adiff > db) {
      const int32_t s = (diff > 0) ? 1 : -1;
      if (prev_sign != 0 && s != prev_sign) {
        flips_acc = add_sat_u32(flips_acc, 1u);
      }
      prev_sign = s;
    }
  }
  st.strong_edges = sat_u16(strong_acc);
  st.sign_flips = sat_u16(flips_acc);
  if (st.strong_edges >= 6u && st.sign_flips < (st.strong_edges - 1u)) {
    st.sign_flips = static_cast<uint16_t>(st.strong_edges - 1u);
  }
  return st;
}

}  // namespace

extern "C" {

// Bit-exact scalar INT8 8 -> 16 -> 1 ReLU MLP returning logit in Q7.
__attribute__((used, visibility("default")))
int16_t gr4_cfw_phase_conf_mlp_scalar(const int8_t feat[8]) {
  int32_t out_acc = 0;
  for (int u = 0; u < 16; ++u) {
    int32_t acc = 0;
    for (int j = 0; j < 8; ++j) {
      acc += static_cast<int32_t>(feat[j]) *
             static_cast<int32_t>(gr::hooks::weights::kPhaseConfW1[u][j]);
    }
    acc >>= 6;
    if (acc < 0) acc = 0;
    if (acc > 127) acc = 127;
    out_acc += acc * static_cast<int32_t>(gr::hooks::weights::kPhaseConfW2[u]);
  }
  int32_t logit = (out_acc >> 6) +
                  static_cast<int32_t>(gr::hooks::weights::kPhaseConfB2);
  if (logit > 32767) logit = 32767;
  if (logit < -32768) logit = -32768;
  return static_cast<int16_t>(logit);
}

// Extracts 8 INT8 features from L/R PDAF waveforms, runs the scalar MLP,
// writes `ZafConfTelemetry` into `tel`, and returns `1` (pass) or `0` (reject).
__attribute__((used, visibility("default")))
uint32_t gr4_cfw_phase_conf_eval(const uint16_t* wave_l,
                                 const uint16_t* wave_r,
                                 uint32_t count,
                                 uint32_t left_diff,
                                 uint32_t right_diff,
                                 const gr::hooks::ZafConfConfig* cfg,
                                 gr::hooks::ZafConfTelemetry* tel) {
  if (wave_r == nullptr || count < 2u || cfg == nullptr || tel == nullptr) {
    return 0u;
  }
  const uint32_t pairs = count - 1u;
  const uint16_t noise_px = (cfg->noise_floor_per_px > 0u)
                                ? cfg->noise_floor_per_px
                                : gr::cfw::af::kMlpDefaultNoiseFloorPerPx;
  const uint8_t min_conf = (cfg->min_confidence_q8 > 0u)
                               ? cfg->min_confidence_q8
                               : gr::cfw::af::kMlpDefaultMinConfQ8;
  const uint8_t flip_thr = (cfg->max_flip_pct_q7 > 0u)
                               ? cfg->max_flip_pct_q7
                               : gr::cfw::af::kMlpDefaultMaxFlipQ7;

  const WaveStats sr = analyze_waveform_scalar(wave_r, pairs, noise_px);
  WaveStats st = sr;
  if (wave_l != nullptr) {
    const WaveStats sl = analyze_waveform_scalar(wave_l, pairs, noise_px);
    if (sl.sign_flips > st.sign_flips) st.sign_flips = sl.sign_flips;
    if (sl.strong_edges > st.strong_edges) st.strong_edges = sl.strong_edges;
    if (sl.max_adj_diff < st.max_adj_diff && sl.max_adj_diff > 0u) {
      st.max_adj_diff = sl.max_adj_diff;
    }
  }

  const uint32_t raw_contrast = right_diff;
  const uint32_t span = add_sat_u32(pairs, 1u);
  const uint32_t span_den = add_sat_u32(span, 1u);
  const uint32_t total_noise = mul_sat_u32(noise_px, span);
  const int32_t snr_q7 =
      (raw_contrast > total_noise)
          ? static_cast<int32_t>(
                ratio_q7(raw_contrast - total_noise, raw_contrast))
          : -static_cast<int32_t>(
                ratio_q7(total_noise - raw_contrast, add_sat_u32(total_noise, 1u)));
  const uint32_t crest_q7 = ratio_q7(static_cast<uint32_t>(st.max_adj_diff) * 4u,
                                     add_sat_u32(raw_contrast, 1u));
  const uint32_t peak_ref = static_cast<uint32_t>(noise_px) * 4u + 16u;
  const uint32_t peak_snr_q7 =
      (st.max_adj_diff > peak_ref)
          ? static_cast<uint32_t>(
                ratio_q7(st.max_adj_diff, st.max_adj_diff + peak_ref))
          : 0u;
  const uint32_t flip_q7 =
      ratio_q7(static_cast<uint32_t>(st.sign_flips) * 2u, span_den);

  const uint32_t l_hint =
      (left_diff > 0u) ? left_diff : static_cast<uint32_t>(cfg->left_contrast_hint);
  uint32_t asym_q7 = 0u;
  if (l_hint > 0u) {
    const uint32_t hi = (l_hint > raw_contrast) ? l_hint : raw_contrast;
    const uint32_t lo = (l_hint > raw_contrast) ? raw_contrast : l_hint;
    asym_q7 = ratio_q7(hi - lo, hi);
  }
  const uint32_t stripe_q7 =
      (st.sign_flips >= 4u && st.strong_edges >= 6u)
          ? ratio_q7(static_cast<uint32_t>(st.strong_edges) * 3u, span_den)
          : 0u;

  const int8_t feat[8] = {
      sat_s8(snr_q7),
      sat_s8(static_cast<int32_t>(crest_q7)),
      sat_s8(static_cast<int32_t>(peak_snr_q7)),
      sat_s8(static_cast<int32_t>(flip_q7)),
      sat_s8(static_cast<int32_t>(cfg->second_best_ratio_q7 & 0x7fu)),
      sat_s8(static_cast<int32_t>(asym_q7)),
      sat_s8(static_cast<int32_t>(stripe_q7)),
      64,
  };

  const int16_t logit_q7 = gr4_cfw_phase_conf_mlp_scalar(feat);
  const uint8_t conf_q8 = sat_u8(128 + static_cast<int32_t>(logit_q7));
  const uint8_t passed = (conf_q8 >= min_conf) ? 1u : 0u;
  const uint8_t noise_rej =
      (passed == 0u && (snr_q7 <= 16 || peak_snr_q7 == 0u)) ? 1u : 0u;
  const uint8_t alias_rej =
      (passed == 0u && noise_rej == 0u &&
       (flip_q7 >= flip_thr || cfg->second_best_ratio_q7 >= 96u ||
        stripe_q7 >= 32u))
          ? 1u
          : 0u;

  tel->invocations += 1u;
  tel->raw_contrast = raw_contrast;
  tel->effective_contrast = (passed != 0u) ? raw_contrast : 0u;
  tel->max_adj_diff = st.max_adj_diff;
  tel->sign_flips = st.sign_flips;
  tel->confidence_q8 = conf_q8;
  tel->gate_passed = passed;
  tel->noise_rejected = noise_rej;
  tel->alias_rejected = alias_rej;
  tel->mlp_logit_q7 = logit_q7;
  tel->reserved = 0u;
  return passed;
}

}  // extern "C"
