//! Exact layer-by-layer Cortex-A7 (`a7_strict_64b`) conservative integer cycle,
//! latency, `.ceil()` VD-slip, and compute-energy estimator for `AFQW v1`.
//!
//! Per-operator milli-cycles-per-MAC constants are rounded *up* from the pinned
//! W3A / W3A+ `a7_strict_64b` anchors in `scripts/verify_afnn_neon_arm.sh`:
//! - Pointwise INT8 (`k1a_m1s1_s3`): `6_360_478 / 12_582_912 = 0.5055` -> `506`
//! - Pointwise INT4 (`k4b_m1s1_s3`): `6_279_200 / 12_582_912 = 0.4990` -> `500`
//! - Depthwise 3x3 s=1 (`k2a_32x48x64`): `961_895 / 884_736 = 1.0872` -> `1088`
//! - Depthwise strided s=2 (`k2a_s2_16x24x192`): `842_486 / 663_552 = 1.2697` -> `1270`
//! - Depthwise 5x5 s=1 (`k2b_16x24x64`): `556_727 / 614_400 = 0.9061` -> `907`
//! - FC / GEMV / MoE router (`u5a_256x64`): `9_961 / 16_384 = 0.6080` -> `608`

use super::{
    bits_for_layer, physics_res_encoder_spec, AfdsKind, AfqwArch, AfqwArchKind, AfqwError,
    AfqwFamily, AfqwQuantMode,
};
use gr_af_core::{ComputeEnvelope, ComputeIsa};

const MCYC_PW_I8: u64 = 506;
const MCYC_PW_I4: u64 = 500;
const MCYC_DW3_S1: u64 = 1_088;
const MCYC_DW_S2: u64 = 1_270;
const MCYC_DW5_S1: u64 = 907;
const MCYC_GEMV: u64 = 608;

// Conservative per-element non-MAC scalar/VFP/NEON cycles on Cortex-A7.
const CYC_LAYERNORM_ELEM: u64 = 12;
const CYC_GELU_ELEM: u64 = 16;
const CYC_FILM_ELEM: u64 = 4;
const CYC_RELU_ELEM: u64 = 1;
const CYC_POOL_ELEM: u64 = 3;
const CYC_ROI_WEIGHT_PX: u64 = 24;
const CYC_SCENE_STEM_PREP_PX: u64 = 24;
const CYC_DEFOCUS_PREP_PX_T: u64 = 18;
const CYC_FEAT_NORM_ELEM: u64 = 4;
const CYC_SOFTMAX_EXPERT: u64 = 24;
const CYC_HEAD_EPILOGUE: u64 = 128;

// Reference feature-extraction overhead cycles at 800 MHz matching
// `af/scripts/motivate_training.py::FEATURE_OVERHEAD_MS_800MHZ`.
const FEAT_CYC_SP_PHYS: u64 = 360_000; // 0.45 ms @ 800 MHz
const FEAT_CYC_D2_PHYS: u64 = 280_000; // 0.35 ms @ 800 MHz
const FEAT_CYC_D3_PHYS: u64 = 360_000; // 0.45 ms @ 800 MHz
const FEAT_CYC_SC_PHYS: u64 = 560_000; // 0.70 ms @ 800 MHz
const FEAT_CYC_SP_MLP: u64 = 40_000; // 0.05 ms @ 800 MHz
const FEAT_CYC_DF_MLP: u64 = 48_000; // 0.06 ms @ 800 MHz
const FEAT_CYC_SC_MLP: u64 = 64_000; // 0.08 ms @ 800 MHz
const FEAT_CYC_MOE_MLP: u64 = 80_000; // 0.10 ms @ 800 MHz

/// Flat reference `cycles_per_mac_int8` used by `af_common.py` / `AF-GATE-2`.
const FLAT_REF_CYC_PER_MAC_A7: f64 = 0.485;
/// Conversion factor from `mW * ms` to `mWh` (`1 / 3_600_000`).
pub const MW_MS_TO_MWH: f64 = 1.0 / 3_600_000.0;

/// One operator-group entry in the layer-by-layer Cortex-A7 cycle breakdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AfqwLayerCost {
    pub active_macs: u64,
    pub cycles: u64,
}

/// Complete single-sample hardware latency & energy estimate for an `AFQW v1`
/// model on a target [`ComputeEnvelope`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AfqwCostEstimate {
    pub active_params: u64,
    pub total_params: u64,
    pub active_macs: u64,
    pub total_macs: u64,
    pub feature_cycles: u64,
    pub encoder_mac: AfqwLayerCost,
    pub encoder_nonmac_cycles: u64,
    pub trunk_mac: AfqwLayerCost,
    pub trunk_nonmac_cycles: u64,
    /// Unscaled Cortex-A7 `a7_strict_64b` conservative integer cycle total.
    pub a7_strict_cycles: u64,
    /// ISA-adjusted conservative integer cycle total on the target camera.
    pub target_cycles: u64,
    /// Conservative billed latency in milliseconds on the target camera.
    pub latency_ms: f64,
    /// Cortex-A7 800 MHz `a7_strict_64b` latency in milliseconds.
    pub a7_800mhz_latency_ms: f64,
    /// Flat `0.485 cyc/MAC + feature_overhead` reference latency at 800 MHz
    /// (for direct comparison against `AF-GATE-2` tables).
    pub flat_ref_800mhz_latency_ms: f64,
    /// Active compute energy per inference in `mWh` (`active_power_mw * latency_ms / 3.6e6`).
    pub energy_mwh: f64,
    /// Active compute energy per inference in `mJ` (`active_power_mw * latency_ms * 1e-3`).
    pub energy_mj: f64,
}

/// Result of billing one synchronous on-S1 inference against a `t_vd_ms` frame period.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AfqwStepBill {
    /// Additional compute latency beyond `already_billed_ms`.
    pub extra_compute_ms: f64,
    /// `.ceil()` VD alignment slip (`(lat / t_vd).ceil() * t_vd - lat` when
    /// `!is_finish && lat > t_vd > 0`).
    pub vd_slip_ms: f64,
    /// Compute energy in `mWh` (`power_mw * lat_ms / 3.6e6`).
    pub energy_mwh: f64,
}

#[inline]
fn ceil_mcyc(macs: u64, mcyc: u64) -> u64 {
    let prod = u128::from(macs) * u128::from(mcyc);
    let q = prod.div_ceil(1_000);
    if q > u128::from(u64::MAX) {
        u64::MAX
    } else {
        q as u64
    }
}

#[inline]
fn pw_mcyc(name: &str, qm: AfqwQuantMode) -> u64 {
    if bits_for_layer(name, qm) == 4 {
        MCYC_PW_I4
    } else {
        MCYC_PW_I8
    }
}

/// Conservative MAC-cycle multiplier (in permille of Cortex-A7 `a7_strict_64b`)
/// for each [`ComputeIsa`]. Never assumes faster than `Armv7Neon` without
/// wider/dotprod SIMD, and penalizes `Scalar32` by 4x.
const fn isa_mac_scale_permille(isa: ComputeIsa) -> u64 {
    match isa {
        ComputeIsa::Scalar32 => 4_000,
        ComputeIsa::Armv7Neon => 1_000,
        ComputeIsa::Arm64Neon => 750,
        ComputeIsa::Arm64DotProd => 500,
        ComputeIsa::RiscvVector => 1_000,
        ComputeIsa::X86Simd => 500,
    }
}

/// Computes the exact layer-by-layer `a7_strict_64b` conservative integer cost
/// bound for `(arch, quant_mode)` on `compute`.
pub fn estimate_afqw_cost(
    arch: &AfqwArch,
    quant_mode: AfqwQuantMode,
    compute: &ComputeEnvelope,
) -> Result<AfqwCostEstimate, AfqwError> {
    let (active_params, total_params) = arch.param_counts()?;
    let (active_macs, total_macs) = arch.mac_counts()?;
    let mut enc_macs = 0u64;
    let mut enc_mac_cyc = 0u64;
    let mut enc_nonmac = 0u64;

    let (feature_cycles, trunk_in, head_rows) = match arch.arch_kind {
        AfqwArchKind::PhysicsRes => {
            let kind = arch
                .afds_kind
                .ok_or(AfqwError::InvalidArch("missing afds_kind"))?;
            let sp = arch.spatial_shape();
            let spec = physics_res_encoder_spec(kind, sp, arch.base_c, arch.cond_dim)?;
            let c0 = arch.base_c as u64;
            let chs = [c0, 2 * c0, 2 * c0];
            let feat_cyc = match kind {
                AfdsKind::SplitPupil => {
                    let mut w_cur = sp[0] as u64;
                    let mut ci = sp[1] as u64;
                    for &co in &chs {
                        let w_out = w_cur.div_ceil(2);
                        let dw_m = w_out.saturating_mul(ci).saturating_mul(5);
                        let pw_m = w_out.saturating_mul(co).saturating_mul(ci);
                        enc_macs = enc_macs.saturating_add(dw_m).saturating_add(pw_m);
                        enc_mac_cyc = enc_mac_cyc
                            .saturating_add(ceil_mcyc(dw_m, MCYC_DW_S2))
                            .saturating_add(ceil_mcyc(pw_m, pw_mcyc("enc_pw0", quant_mode)));
                        enc_nonmac = enc_nonmac
                            .saturating_add(w_out.saturating_mul(ci + co) * CYC_RELU_ELEM);
                        w_cur = w_out;
                        ci = co;
                    }
                    enc_nonmac =
                        enc_nonmac.saturating_add(w_cur.saturating_mul(ci) * CYC_POOL_ELEM);
                    FEAT_CYC_SP_PHYS
                }
                AfdsKind::Defocus2 | AfdsKind::Defocus3 => {
                    let hi = sp[0] as u64;
                    let wi = sp[1] as u64;
                    let t_len = sp[2] as u64;
                    enc_nonmac = enc_nonmac.saturating_add(
                        hi.saturating_mul(wi)
                            .saturating_mul(t_len)
                            .saturating_mul(CYC_DEFOCUS_PREP_PX_T),
                    );
                    let mut h_cur = hi / 2;
                    let mut w_cur = wi / 2;
                    let mut ci = 1 + t_len + 2 * (t_len - 1) + 3;
                    for (&co, &st) in chs.iter().zip([2u64, 2, 1].iter()) {
                        let h_out = h_cur.div_ceil(st);
                        let w_out = w_cur.div_ceil(st);
                        let hw = h_out.saturating_mul(w_out);
                        let dw_m = hw.saturating_mul(ci).saturating_mul(9);
                        let pw_m = hw.saturating_mul(co).saturating_mul(ci);
                        let dw_rate = if st == 1 { MCYC_DW3_S1 } else { MCYC_DW_S2 };
                        enc_macs = enc_macs.saturating_add(dw_m).saturating_add(pw_m);
                        enc_mac_cyc = enc_mac_cyc
                            .saturating_add(ceil_mcyc(dw_m, dw_rate))
                            .saturating_add(ceil_mcyc(pw_m, pw_mcyc("enc_pw0", quant_mode)));
                        enc_nonmac =
                            enc_nonmac.saturating_add(hw.saturating_mul(ci + co) * CYC_RELU_ELEM);
                        h_cur = h_out;
                        w_cur = w_out;
                        ci = co;
                    }
                    enc_nonmac = enc_nonmac.saturating_add(
                        h_cur.saturating_mul(w_cur).saturating_mul(ci) * CYC_POOL_ELEM,
                    );
                    if kind == AfdsKind::Defocus2 {
                        FEAT_CYC_D2_PHYS
                    } else {
                        FEAT_CYC_D3_PHYS
                    }
                }
                AfdsKind::SceneNet => {
                    let hi = sp[0] as u64;
                    let wi = sp[1] as u64;
                    let ci = (sp[2] as u64) + 7;
                    enc_nonmac = enc_nonmac.saturating_add(
                        hi.saturating_mul(wi).saturating_mul(CYC_SCENE_STEM_PREP_PX),
                    );
                    let mut h_cur = hi.div_ceil(4);
                    let mut w_cur = wi.div_ceil(4);
                    let stem_m = h_cur
                        .saturating_mul(w_cur)
                        .saturating_mul(chs[0])
                        .saturating_mul(16 * ci);
                    let pw_rate = pw_mcyc("enc_stem", quant_mode);
                    enc_macs = enc_macs.saturating_add(stem_m);
                    enc_mac_cyc = enc_mac_cyc.saturating_add(ceil_mcyc(stem_m, pw_rate));
                    for (si, &co) in chs.iter().enumerate() {
                        if si > 0 {
                            let prev_c = chs[si - 1];
                            h_cur = h_cur.div_ceil(2);
                            w_cur = w_cur.div_ceil(2);
                            let hw = h_cur.saturating_mul(w_cur);
                            let ddw_m = hw.saturating_mul(prev_c).saturating_mul(4);
                            let dpw_m = hw.saturating_mul(co).saturating_mul(prev_c);
                            enc_macs = enc_macs.saturating_add(ddw_m).saturating_add(dpw_m);
                            enc_mac_cyc = enc_mac_cyc
                                .saturating_add(ceil_mcyc(ddw_m, MCYC_DW_S2))
                                .saturating_add(ceil_mcyc(dpw_m, pw_rate));
                        }
                        let hw = h_cur.saturating_mul(w_cur);
                        let mid = 2 * co;
                        let dw_m = hw.saturating_mul(co).saturating_mul(25);
                        let pw_m = hw.saturating_mul(2 * co).saturating_mul(mid);
                        let ln_film_m = hw.saturating_mul(2 * co);
                        let film_fc_m = mid.saturating_mul(arch.cond_dim as u64);
                        enc_macs = enc_macs
                            .saturating_add(dw_m)
                            .saturating_add(pw_m)
                            .saturating_add(ln_film_m)
                            .saturating_add(film_fc_m);
                        enc_mac_cyc = enc_mac_cyc
                            .saturating_add(ceil_mcyc(dw_m, MCYC_DW5_S1))
                            .saturating_add(ceil_mcyc(pw_m, pw_rate))
                            .saturating_add(ceil_mcyc(film_fc_m, MCYC_GEMV));
                        let elems = hw.saturating_mul(co);
                        enc_nonmac = enc_nonmac
                            .saturating_add(elems.saturating_mul(CYC_LAYERNORM_ELEM))
                            .saturating_add(hw.saturating_mul(mid).saturating_mul(CYC_GELU_ELEM))
                            .saturating_add(elems.saturating_mul(CYC_FILM_ELEM));
                        if si >= 1 {
                            enc_nonmac = enc_nonmac
                                .saturating_add(hw.saturating_mul(CYC_ROI_WEIGHT_PX))
                                .saturating_add(elems.saturating_mul(2 * CYC_POOL_ELEM));
                        }
                    }
                    FEAT_CYC_SC_PHYS
                }
            };
            (
                feat_cyc,
                (arch.in_dim as u64).saturating_add(spec.enc_out as u64),
                (arch.out_dim as u64) + 1,
            )
        }
        AfqwArchKind::Mlp => {
            let feat_cyc = match arch.family {
                AfqwFamily::SplitPupil => FEAT_CYC_SP_MLP,
                AfqwFamily::Defocus => FEAT_CYC_DF_MLP,
                AfqwFamily::Scene => FEAT_CYC_SC_MLP,
                AfqwFamily::Moe => FEAT_CYC_MOE_MLP,
            };
            (feat_cyc, arch.in_dim as u64, arch.out_dim as u64)
        }
    };

    let h = arch.hidden_dim as u64;
    let e = arch.expert_dim as u64;
    let k = arch.num_experts as u64;
    let tk = arch.top_k as u64;
    let stem_m = trunk_in.saturating_mul(h);
    let head_m = h.saturating_mul(head_rows);
    let (mid_m, router_m, mid_nonmac) = if arch.arch_kind == AfqwArchKind::Mlp && !arch.is_moe() {
        (h.saturating_mul(h), 0u64, h * CYC_RELU_ELEM)
    } else {
        let rm = if arch.is_moe() {
            h.saturating_mul(k)
        } else {
            0
        };
        let em = tk.saturating_mul(2).saturating_mul(h).saturating_mul(e);
        let nm = tk
            .saturating_mul(e + h)
            .saturating_mul(CYC_RELU_ELEM)
            .saturating_add(if arch.is_moe() {
                k * CYC_SOFTMAX_EXPERT
            } else {
                0
            });
        (em, rm, nm)
    };
    let trunk_macs = stem_m
        .saturating_add(router_m)
        .saturating_add(mid_m)
        .saturating_add(head_m);
    let trunk_mac_cyc = ceil_mcyc(stem_m, MCYC_GEMV)
        .saturating_add(ceil_mcyc(router_m, MCYC_GEMV))
        .saturating_add(ceil_mcyc(mid_m, MCYC_GEMV))
        .saturating_add(ceil_mcyc(head_m, MCYC_GEMV));
    let trunk_nonmac = (arch.in_dim as u64)
        .saturating_mul(CYC_FEAT_NORM_ELEM)
        .saturating_add(h * CYC_RELU_ELEM)
        .saturating_add(mid_nonmac)
        .saturating_add(CYC_HEAD_EPILOGUE);

    let a7_mac_cyc = enc_mac_cyc.saturating_add(trunk_mac_cyc);
    let a7_nonmac_cyc = feature_cycles
        .saturating_add(enc_nonmac)
        .saturating_add(trunk_nonmac);
    let a7_strict_cycles = a7_mac_cyc.saturating_add(a7_nonmac_cyc);

    let scale_pm = isa_mac_scale_permille(compute.isa);
    let target_mac_cyc = ceil_mcyc(a7_mac_cyc, scale_pm);
    let target_cycles = target_mac_cyc.saturating_add(a7_nonmac_cyc);

    let clk_mhz = f64::from(compute.clock_mhz.max(1));
    let latency_ms = (target_cycles as f64) / (clk_mhz * 1_000.0);
    let a7_800mhz_latency_ms = (a7_strict_cycles as f64) / 800_000.0;
    let flat_ref_800mhz_latency_ms =
        ((active_macs as f64) * FLAT_REF_CYC_PER_MAC_A7 + (feature_cycles as f64)) / 800_000.0;
    let pwr_mw = if compute.active_power_mw.is_finite() {
        compute.active_power_mw.max(0.0)
    } else {
        0.0
    };
    let energy_mwh = pwr_mw * latency_ms * MW_MS_TO_MWH;
    let energy_mj = pwr_mw * latency_ms * 1e-3;

    Ok(AfqwCostEstimate {
        active_params,
        total_params,
        active_macs,
        total_macs,
        feature_cycles,
        encoder_mac: AfqwLayerCost {
            active_macs: enc_macs,
            cycles: enc_mac_cyc,
        },
        encoder_nonmac_cycles: enc_nonmac,
        trunk_mac: AfqwLayerCost {
            active_macs: trunk_macs,
            cycles: trunk_mac_cyc,
        },
        trunk_nonmac_cycles: trunk_nonmac,
        a7_strict_cycles,
        target_cycles,
        latency_ms,
        a7_800mhz_latency_ms,
        flat_ref_800mhz_latency_ms,
        energy_mwh,
        energy_mj,
    })
}

/// Bills one synchronous on-S1 inference step with exact `.ceil()` VD slip and
/// `mWh` compute energy (matching `AF-GATE-2` billing).
pub fn bill_inference_step(
    lat_ms: f64,
    already_billed_ms: f64,
    t_vd_ms: f64,
    is_finish: bool,
    power_mw: f64,
) -> AfqwStepBill {
    if !lat_ms.is_finite() || lat_ms <= 0.0 {
        return AfqwStepBill {
            extra_compute_ms: 0.0,
            vd_slip_ms: 0.0,
            energy_mwh: 0.0,
        };
    }
    let already = if already_billed_ms.is_finite() {
        already_billed_ms.max(0.0)
    } else {
        0.0
    };
    let extra_compute_ms = (lat_ms - already).max(0.0);
    let vd_slip_ms = if !is_finish && t_vd_ms.is_finite() && t_vd_ms > 0.0 && lat_ms > t_vd_ms {
        let ratio = lat_ms / t_vd_ms;
        // Exact `no_std` ceil for positive finite `ratio` (all f64 >= 2^52 are exact integers).
        let n_vds = if ratio >= 4_503_599_627_370_496.0 {
            ratio
        } else {
            let fl = ratio as u64;
            if (fl as f64) < ratio {
                (fl + 1) as f64
            } else {
                fl as f64
            }
        };
        (n_vds * t_vd_ms - lat_ms).max(0.0)
    } else {
        0.0
    };
    let pwr = if power_mw.is_finite() {
        power_mw.max(0.0)
    } else {
        0.0
    };
    AfqwStepBill {
        extra_compute_ms,
        vd_slip_ms,
        energy_mwh: pwr * lat_ms * MW_MS_TO_MWH,
    }
}
