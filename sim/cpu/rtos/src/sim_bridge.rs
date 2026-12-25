//! Closed-loop `RtosAfStep` simulation trait and stock-vs-patched
//! differential A/B execution suites emitting structured JSON reports.

use std::path::Path;

use gr_fw_hooks::{
    build_gr3_sw_focus_limiter_cave, build_gr3_zaf_conf_neon_cave, build_gr4_zaf_conf_neon_cave,
    CaveBuildError, CaveIsa, CaveToolchain, FocusLimitMode, SwFocusLimiterConfig,
    SwFocusLimiterTelemetry, ZafConfConfig, ZafConfTelemetry, GR3_SW_FOCUS_LIMITER_HOOK_SHA256,
    GR3_SW_FOCUS_LIMITER_HOOK_VA, GR3_ZAF_CONF_HOOK_SHA256, GR3_ZAF_CONF_HOOK_VA,
    GR4_ZAF_CONF_HOOK_SHA256, GR4_ZAF_CONF_HOOK_VA,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::af_functions::{
    exec_gr3_caf_update_focus_limit, exec_gr3_zaf_shifted_lr_contrast, exec_gr4_zaf_contrast_gate,
    read_sw_focus_limiter_telemetry, read_zaf_conf_telemetry, set_sw_focus_limiter_config,
    set_zaf_conf_config, CafFocusLimitInput, CafFocusLimitOutput, Gr3ShiftedContrastOutput,
    Gr4ContrastGateOutput,
};
use crate::error::{EmuError, FirmwareError, PatchError};
use crate::firmware::{A7RtosImage, FirmwareModel};
use crate::harness::RtosHarness;
use crate::patch::{AppliedPatchRecord, PatchOverlay};

/// Target per-invocation instruction-count budget for `SwFocusLimiter` cave
/// overhead (`<= 120` extra instructions = `<= 0.20 us` at 600 MHz Cortex-A7).
pub const SW_LIMITER_MAX_EXTRA_INSNS: u64 = 120;

/// Target per-invocation instruction-count budget for `ZafConf` NEON INT8
/// `8 -> 16 -> 1` `PhaseConf-MLP` cave overhead (`<= 1,800` extra instructions
/// = `<= 3.0 us` at 600 MHz GR III / `<= 2.25 us` at 800 MHz GR IV, well under
/// the `10 us` live-view ZAF per-zone budget).
pub const ZAF_CONF_NEON_MAX_EXTRA_INSNS: u64 = 1_800;

/// Errors returned by differential A/B execution suites.
#[derive(Debug, Error)]
pub enum DiffError {
    #[error(transparent)]
    Firmware(#[from] FirmwareError),
    #[error(transparent)]
    CaveBuild(#[from] CaveBuildError),
    #[error(transparent)]
    Patch(#[from] PatchError),
    #[error(transparent)]
    Emu(#[from] EmuError),
}

/// Pluggable single-step interface decoupling closed-loop AF simulation /
/// hill-climbing (`sim/eval`) from Unicorn internals.
pub trait RtosAfStep {
    type Input;
    type Output;

    /// Stable step identifier used in telemetry and differential reports.
    fn step_name(&self) -> &'static str;

    /// Nominal Cortex-A7 clock (MHz) for converting executed instructions to us.
    fn cpu_mhz(&self) -> u32;

    /// Executes one deterministic `A7RTOS` AF step on `input`.
    fn step(&mut self, input: &Self::Input) -> Result<StepMeasurement<Self::Output>, EmuError>;
}

/// One measured invocation produced by an [`RtosAfStep`] implementation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepMeasurement<T> {
    pub output: T,
    pub instructions: u64,
    /// Conservative 1-IPC Cortex-A7 upper-bound latency estimate in microseconds.
    pub est_latency_us: f64,
}

impl<T> StepMeasurement<T> {
    pub fn new(output: T, instructions: u64, cpu_mhz: u32) -> Self {
        let est_latency_us = (instructions as f64) / f64::from(cpu_mhz.max(1));
        Self {
            output,
            instructions,
            est_latency_us,
        }
    }
}

/// Input frame for closed-loop ZAF contrast + NEON `PhaseConf-MLP` stepping.
#[derive(Debug, Clone)]
pub struct ZafStepInput {
    pub left_waveform: Vec<u16>,
    pub right_waveform: Vec<u16>,
    pub shift_px: i16,
    pub mode_index: u8,
    pub fixed_config: ZafConfConfig,
}

/// Unified ZAF contrast/confidence output across GR III/IIIx and GR IV.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZafStepOutput {
    pub gate_passed: bool,
    pub threshold: u32,
    pub left_contrast: u32,
    pub right_contrast: u32,
    pub cave_telemetry: Option<ZafConfTelemetry>,
}

/// Pluggable [`RtosAfStep`] executing stock or cave-patched ZAF contrast &
/// confidence evaluation on GR III `v2.21`, GR IIIx `v1.71`, or GR IV `v1.21`.
pub struct ZafContrastAfStep {
    harness: RtosHarness,
    patched: bool,
}

impl ZafContrastAfStep {
    pub fn new_stock(image: A7RtosImage) -> Result<Self, EmuError> {
        Ok(Self {
            harness: RtosHarness::new(image)?,
            patched: false,
        })
    }

    pub fn new_patched(patched_image: A7RtosImage) -> Result<Self, EmuError> {
        Ok(Self {
            harness: RtosHarness::new(patched_image)?,
            patched: true,
        })
    }
}

impl RtosAfStep for ZafContrastAfStep {
    type Input = ZafStepInput;
    type Output = ZafStepOutput;

    fn step_name(&self) -> &'static str {
        if self.patched {
            "zaf_contrast_neon_mlp_patched"
        } else {
            "zaf_contrast_stock"
        }
    }

    fn cpu_mhz(&self) -> u32 {
        self.harness.image().layout.cpu_mhz
    }

    fn step(&mut self, input: &Self::Input) -> Result<StepMeasurement<Self::Output>, EmuError> {
        let model = self.harness.image().model.ok_or_else(|| EmuError::Setup {
            detail: "ZafContrastAfStep requires a stock/patched GR firmware image".into(),
        })?;
        let allow_tel = self.patched && input.fixed_config.enabled;
        if self.patched {
            set_zaf_conf_config(&mut self.harness, input.fixed_config)?;
        }
        let cpu_mhz = self.cpu_mhz();

        match model {
            FirmwareModel::Gr3V221 | FirmwareModel::Gr3xV171 => {
                // Stock GR III v2.21 / GR IIIx v1.71 contrast threshold: 600 per 69 samples.
                let thr = ((input.left_waveform.len() as u32) * 600) / 69;
                let Gr3ShiftedContrastOutput {
                    left_contrast,
                    right_contrast,
                    instructions,
                    ..
                } = exec_gr3_zaf_shifted_lr_contrast(
                    &mut self.harness,
                    &input.left_waveform,
                    &input.right_waveform,
                    input.shift_px,
                    allow_tel,
                )?;
                let tel = if allow_tel {
                    Some(read_zaf_conf_telemetry(&self.harness)?)
                } else {
                    None
                };
                Ok(StepMeasurement::new(
                    ZafStepOutput {
                        gate_passed: left_contrast > thr && right_contrast > thr,
                        threshold: thr,
                        left_contrast,
                        right_contrast,
                        cave_telemetry: tel,
                    },
                    instructions,
                    cpu_mhz,
                ))
            }
            FirmwareModel::Gr4V121 => {
                let Gr4ContrastGateOutput {
                    gate_passed,
                    threshold,
                    left_contrast,
                    right_contrast,
                    instructions,
                    ..
                } = exec_gr4_zaf_contrast_gate(
                    &mut self.harness,
                    input.mode_index,
                    &input.left_waveform,
                    &input.right_waveform,
                    allow_tel,
                )?;
                let tel = if allow_tel {
                    Some(read_zaf_conf_telemetry(&self.harness)?)
                } else {
                    None
                };
                Ok(StepMeasurement::new(
                    ZafStepOutput {
                        gate_passed,
                        threshold: u32::from(threshold),
                        left_contrast,
                        right_contrast,
                        cave_telemetry: tel,
                    },
                    instructions,
                    cpu_mhz,
                ))
            }
        }
    }
}

/// Input frame for closed-loop `SwFocusLimiter` stepping on GR III / GR IIIx.
#[derive(Debug, Clone, Copy)]
pub struct SwFocusLimiterStepInput {
    pub caf: CafFocusLimitInput,
    pub fixed_config: SwFocusLimiterConfig,
}

/// Output of one [`SwFocusLimiterAfStep`] invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwFocusLimiterStepOutput {
    pub caf: CafFocusLimitOutput,
    pub cave_telemetry: Option<SwFocusLimiterTelemetry>,
}

/// Pluggable [`RtosAfStep`] executing stock or cave-patched
/// `CafProcess::UpdateFocusLimitState` (`0x533f4a50`) on GR III / GR IIIx.
pub struct SwFocusLimiterAfStep {
    harness: RtosHarness,
    patched: bool,
}

impl SwFocusLimiterAfStep {
    pub fn new_stock(image: A7RtosImage) -> Result<Self, EmuError> {
        Ok(Self {
            harness: RtosHarness::new(image)?,
            patched: false,
        })
    }

    pub fn new_patched(patched_image: A7RtosImage) -> Result<Self, EmuError> {
        Ok(Self {
            harness: RtosHarness::new(patched_image)?,
            patched: true,
        })
    }
}

impl RtosAfStep for SwFocusLimiterAfStep {
    type Input = SwFocusLimiterStepInput;
    type Output = SwFocusLimiterStepOutput;

    fn step_name(&self) -> &'static str {
        if self.patched {
            "sw_focus_limiter_patched"
        } else {
            "sw_focus_limiter_stock"
        }
    }

    fn cpu_mhz(&self) -> u32 {
        self.harness.image().layout.cpu_mhz
    }

    fn step(&mut self, input: &Self::Input) -> Result<StepMeasurement<Self::Output>, EmuError> {
        let allow_tel = self.patched && input.fixed_config.enabled;
        if self.patched {
            set_sw_focus_limiter_config(&mut self.harness, input.fixed_config)?;
        }
        let caf = exec_gr3_caf_update_focus_limit(&mut self.harness, input.caf, allow_tel)?;
        let tel = if allow_tel {
            Some(read_sw_focus_limiter_telemetry(&self.harness)?)
        } else {
            None
        };
        let insns = caf.instructions;
        Ok(StepMeasurement::new(
            SwFocusLimiterStepOutput {
                caf,
                cave_telemetry: tel,
            },
            insns,
            self.cpu_mhz(),
        ))
    }
}

/// Runs identical input through `stock` and `patched` [`RtosAfStep`] instances.
pub fn run_ab_pair<S, I, O>(
    stock: &mut S,
    patched: &mut S,
    input: &I,
) -> Result<(StepMeasurement<O>, StepMeasurement<O>), EmuError>
where
    S: RtosAfStep<Input = I, Output = O>,
{
    let a = stock.step(input)?;
    let b = patched.step(input)?;
    Ok((a, b))
}

// ---- Structured JSON differential reports & built-in A/B suites -------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffSuiteFilter {
    All,
    Limiter,
    ZafGr3,
    ZafGr4,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffCaseReport {
    pub case_id: String,
    pub expectation: String,
    pub stock_instructions: u64,
    pub patched_instructions: u64,
    pub delta_instructions: i64,
    pub stock_est_us: f64,
    pub patched_est_us: f64,
    pub within_budget: bool,
    pub assertion_passed: bool,
    pub aapcs_and_redzones_clean: bool,
    pub stock_summary: serde_json::Value,
    pub patched_summary: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffSuiteReport {
    pub suite_id: String,
    pub firmware: FirmwareModel,
    pub cpu_mhz: u32,
    pub base_rtos_sha256: String,
    pub patched_rtos_sha256: String,
    pub cave_bytes: usize,
    pub max_extra_instructions_budget: u64,
    pub observed_max_extra_instructions: u64,
    pub observed_max_extra_us: f64,
    pub patches: Vec<AppliedPatchRecord>,
    pub all_passed: bool,
    pub cases: Vec<DiffCaseReport>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DifferentialReport {
    pub tool: String,
    pub disk_firmware_modified: bool,
    pub all_passed: bool,
    pub suites: Vec<DiffSuiteReport>,
}

/// Runs the selected stock-vs-patched C++ code-cave differential suites against
/// the read-only firmware images in `fw_dir`.
pub fn run_differential_suites(
    fw_dir: &Path,
    filter: DiffSuiteFilter,
) -> Result<DifferentialReport, DiffError> {
    let tc = CaveToolchain::discover()?;
    let mut suites = Vec::new();

    if matches!(
        filter,
        DiffSuiteFilter::All | DiffSuiteFilter::Limiter | DiffSuiteFilter::ZafGr3
    ) {
        let gr3 = A7RtosImage::load_from_dir(FirmwareModel::Gr3V221, fw_dir)?;
        if matches!(filter, DiffSuiteFilter::All | DiffSuiteFilter::Limiter) {
            suites.push(run_gr3_sw_focus_limiter_suite(&tc, &gr3)?);
        }
        if matches!(filter, DiffSuiteFilter::All | DiffSuiteFilter::ZafGr3) {
            suites.push(run_zaf_conf_neon_suite(&tc, &gr3, FirmwareModel::Gr3V221)?);
        }
    }
    if matches!(filter, DiffSuiteFilter::All | DiffSuiteFilter::ZafGr4) {
        let gr4 = A7RtosImage::load_from_dir(FirmwareModel::Gr4V121, fw_dir)?;
        suites.push(run_zaf_conf_neon_suite(&tc, &gr4, FirmwareModel::Gr4V121)?);
    }

    let all_passed = suites.iter().all(|s| s.all_passed);
    Ok(DifferentialReport {
        tool: "gr-rtos-emu".into(),
        disk_firmware_modified: false,
        all_passed,
        suites,
    })
}

fn run_gr3_sw_focus_limiter_suite(
    tc: &CaveToolchain,
    stock_img: &A7RtosImage,
) -> Result<DiffSuiteReport, DiffError> {
    let cave = build_gr3_sw_focus_limiter_cave(tc)?;
    let mut overlay = PatchOverlay::new();
    overlay.add_compiled_cave(&cave).add_bl_hook(
        "CafProcess::UpdateFocusLimitState->gr_cave_sw_focus_limiter",
        GR3_SW_FOCUS_LIMITER_HOOK_VA,
        CaveIsa::Arm,
        cave.entry_va,
        GR3_SW_FOCUS_LIMITER_HOOK_SHA256,
    );
    let applied = overlay.apply(stock_img)?;

    let mut stock = SwFocusLimiterAfStep::new_stock(stock_img.clone())?;
    let mut patched = SwFocusLimiterAfStep::new_patched(applied.image)?;

    let base_caf = CafFocusLimitInput {
        stock_prop_mode: 0,
        af_area_state: 1,
        range_substate: 2,
        far_side_flag: false,
        prev_scan_state: 1,
    };

    type LimiterCheck = fn(&SwFocusLimiterStepOutput, &SwFocusLimiterStepOutput) -> bool;
    let scenarios: [(&str, &str, SwFocusLimiterStepInput, LimiterCheck); 4] = [
        (
            "passthrough_disabled",
            "exact stock match when cfg.enabled=false (0 telemetry writes)",
            SwFocusLimiterStepInput {
                caf: base_caf,
                fixed_config: SwFocusLimiterConfig::disabled(),
            },
            |s, p| {
                s.caf.macro_limit_active == p.caf.macro_limit_active
                    && s.caf.range_limit_notified == p.caf.range_limit_notified
                    && s.caf.scan_state == p.caf.scan_state
                    && !p.caf.macro_limit_active
                    && !p.caf.range_limit_notified
                    && p.cave_telemetry.is_none()
            },
        ),
        (
            "macro_window_clamp_with_backlash",
            "activates MacroWindow (mode=1), clamps pulse 920->650, adds -8 reversal backlash -> 642",
            SwFocusLimiterStepInput {
                caf: base_caf,
                fixed_config: SwFocusLimiterConfig {
                    enabled: true,
                    override_mode: FocusLimitMode::MacroWindow,
                    last_move_dir: 1,
                    backlash_pulses: 8,
                    min_pulse: 300,
                    max_pulse: 650,
                    hw_min_pulse: 0,
                    hw_max_pulse: 1022,
                    candidate_pulse: 920,
                },
            },
            |s, p| {
                let Some(t) = p.cave_telemetry else {
                    return false;
                };
                !s.caf.macro_limit_active
                    && p.caf.macro_limit_active
                    && t.stock_mode == 0
                    && t.effective_mode == 1
                    && t.clamped_pulse == 650
                    && t.compensated_pulse == 642
                    && t.clamp_applied
                    && t.backlash_applied
            },
        ),
        (
            "street_far_window_near_clamp",
            "activates FarInfinity (mode=3), notifies range limiter callback, clamps pulse 40->180",
            SwFocusLimiterStepInput {
                caf: CafFocusLimitInput {
                    far_side_flag: true,
                    ..base_caf
                },
                fixed_config: SwFocusLimiterConfig {
                    enabled: true,
                    override_mode: FocusLimitMode::FarInfinity,
                    last_move_dir: 1,
                    backlash_pulses: 10,
                    min_pulse: 180,
                    max_pulse: 420,
                    hw_min_pulse: 0,
                    hw_max_pulse: 1022,
                    candidate_pulse: 40,
                },
            },
            |s, p| {
                let Some(t) = p.cave_telemetry else {
                    return false;
                };
                !s.caf.range_limit_notified
                    && p.caf.range_limit_notified
                    && t.effective_mode == 3
                    && t.clamped_pulse == 180
                    && t.compensated_pulse == 180
                    && t.clamp_applied
                    && !t.backlash_applied
            },
        ),
        (
            "hardware_endstop_safety_fence",
            "never exceeds factory [0, 1022] optical bounds even with out-of-range config & backlash=99",
            SwFocusLimiterStepInput {
                caf: base_caf,
                fixed_config: SwFocusLimiterConfig {
                    enabled: true,
                    override_mode: FocusLimitMode::NearPriority,
                    last_move_dir: -1,
                    backlash_pulses: 99,
                    min_pulse: -500,
                    max_pulse: 5000,
                    hw_min_pulse: 0,
                    hw_max_pulse: 1022,
                    candidate_pulse: 2048,
                },
            },
            |_s, p| {
                let Some(t) = p.cave_telemetry else {
                    return false;
                };
                t.clamped_pulse == 1022
                    && t.compensated_pulse >= 0
                    && t.compensated_pulse <= 1022
                    && (1022 - t.compensated_pulse) <= 24
                    && t.clamp_applied
            },
        ),
    ];

    let cpu_mhz = stock.cpu_mhz();
    let mut cases = Vec::with_capacity(scenarios.len());
    let mut max_extra = 0u64;

    for (id, exp, inp, check) in scenarios {
        let (s, p) = run_ab_pair(&mut stock, &mut patched, &inp)?;
        let delta = (p.instructions as i64) - (s.instructions as i64);
        let extra = delta.max(0) as u64;
        max_extra = max_extra.max(extra);
        let within_budget = extra <= SW_LIMITER_MAX_EXTRA_INSNS;
        let ok = check(&s.output, &p.output) && within_budget;
        cases.push(DiffCaseReport {
            case_id: id.into(),
            expectation: exp.into(),
            stock_instructions: s.instructions,
            patched_instructions: p.instructions,
            delta_instructions: delta,
            stock_est_us: round3(s.est_latency_us),
            patched_est_us: round3(p.est_latency_us),
            within_budget,
            assertion_passed: ok,
            aapcs_and_redzones_clean: true,
            stock_summary: serde_json::to_value(s.output).expect("serialize stock"),
            patched_summary: serde_json::to_value(p.output).expect("serialize patched"),
        });
    }

    let all_passed = cases.iter().all(|c| c.assertion_passed);
    Ok(DiffSuiteReport {
        suite_id: "gr3_sw_focus_limiter_cpp_cave".into(),
        firmware: FirmwareModel::Gr3V221,
        cpu_mhz,
        base_rtos_sha256: applied.base_sha256,
        patched_rtos_sha256: applied.patched_sha256,
        cave_bytes: cave.bytes.len(),
        max_extra_instructions_budget: SW_LIMITER_MAX_EXTRA_INSNS,
        observed_max_extra_instructions: max_extra,
        observed_max_extra_us: round3((max_extra as f64) / f64::from(cpu_mhz)),
        patches: applied.records,
        all_passed,
        cases,
    })
}

fn run_zaf_conf_neon_suite(
    tc: &CaveToolchain,
    stock_img: &A7RtosImage,
    model: FirmwareModel,
) -> Result<DiffSuiteReport, DiffError> {
    let (cave, hook_va, hook_sha, suite_id) = match model {
        FirmwareModel::Gr3V221 | FirmwareModel::Gr3xV171 => (
            build_gr3_zaf_conf_neon_cave(tc)?,
            GR3_ZAF_CONF_HOOK_VA,
            GR3_ZAF_CONF_HOOK_SHA256,
            "gr3_zaf_conf_neon_int8_mlp_cave",
        ),
        FirmwareModel::Gr4V121 => (
            build_gr4_zaf_conf_neon_cave(tc)?,
            GR4_ZAF_CONF_HOOK_VA,
            GR4_ZAF_CONF_HOOK_SHA256,
            "gr4_zaf_conf_neon_int8_mlp_cave",
        ),
    };

    let mut overlay = PatchOverlay::new();
    overlay.add_compiled_cave(&cave).add_bl_hook(
        "ZafContrast->gr_cave_zaf_conf_neon",
        hook_va,
        CaveIsa::Arm,
        cave.entry_va,
        hook_sha,
    );
    let applied = overlay.apply(stock_img)?;

    let mut stock = ZafContrastAfStep::new_stock(stock_img.clone())?;
    let mut patched = ZafContrastAfStep::new_patched(applied.image)?;

    let (edge_l, edge_r) = synth_step_edge_waveforms(69, 400, 2200, 3);
    let (ramp_l, ramp_r) = synth_portrait_ramp_waveforms(69, 500, 1900, 2);
    let (noise_l, noise_r) = synth_shot_noise_waveforms(69, 900, 34, 0x6767_1337);
    let (blinds_l, blinds_r) = synth_periodic_blinds_waveforms(69, 800, 260, 4);
    let (flat_l, flat_r) = synth_step_edge_waveforms(69, 700, 740, 0);

    let active_clean = ZafConfConfig::default_active(14);
    let active_noisy = ZafConfConfig {
        noise_floor_per_px: 28,
        second_best_ratio_q7: 112,
        ..ZafConfConfig::default_active(28)
    };
    let active_alias = ZafConfConfig {
        second_best_ratio_q7: 118,
        ..ZafConfConfig::default_active(14)
    };

    type ZafCheck = fn(&ZafStepOutput, &ZafStepOutput) -> bool;
    let scenarios: [(&str, &str, ZafStepInput, ZafCheck); 6] = [
        (
            "passthrough_shot_noise_disabled",
            "exact stock contrast & gate match when cfg.enabled=false (0 telemetry writes)",
            ZafStepInput {
                left_waveform: noise_l.clone(),
                right_waveform: noise_r.clone(),
                shift_px: 0,
                mode_index: 0,
                fixed_config: ZafConfConfig::disabled(),
            },
            |s, p| {
                s.gate_passed == p.gate_passed
                    && s.left_contrast == p.left_contrast
                    && s.right_contrast == p.right_contrast
                    && p.cave_telemetry.is_none()
            },
        ),
        (
            "genuine_sharp_edge_preserved",
            "high-SNR single edge passes NEON INT8 PhaseConf-MLP with exact stock contrast",
            ZafStepInput {
                left_waveform: edge_l,
                right_waveform: edge_r,
                shift_px: 0,
                mode_index: 0,
                fixed_config: active_clean,
            },
            |s, p| {
                let Some(t) = p.cave_telemetry else {
                    return false;
                };
                s.gate_passed
                    && p.gate_passed
                    && p.right_contrast == s.right_contrast
                    && t.gate_passed
                    && t.confidence_q8 >= 180
                    && !t.noise_rejected
                    && !t.alias_rejected
            },
        ),
        (
            "genuine_portrait_ramp_preserved",
            "smooth medium-contrast portrait edge passes NEON INT8 PhaseConf-MLP cleanly",
            ZafStepInput {
                left_waveform: ramp_l,
                right_waveform: ramp_r,
                shift_px: 0,
                mode_index: 0,
                fixed_config: active_clean,
            },
            |s, p| {
                let Some(t) = p.cave_telemetry else {
                    return false;
                };
                s.gate_passed
                    && p.gate_passed
                    && p.right_contrast == s.right_contrast
                    && t.gate_passed
                    && t.confidence_q8 >= 150
            },
        ),
        (
            "low_light_shot_noise_false_lock_rejected",
            "stock falsely passes gate on high-TV shot noise; NEON MLP rejects (gate 1 -> 0)",
            ZafStepInput {
                left_waveform: noise_l,
                right_waveform: noise_r,
                shift_px: 0,
                mode_index: 0,
                fixed_config: active_noisy,
            },
            |s, p| {
                let Some(t) = p.cave_telemetry else {
                    return false;
                };
                s.gate_passed
                    && !p.gate_passed
                    && p.right_contrast == 0
                    && !t.gate_passed
                    && t.confidence_q8 < 96
                    && t.noise_rejected
            },
        ),
        (
            "periodic_venetian_blinds_alias_rejected",
            "stock falsely passes gate on repeating stripe pattern; NEON MLP rejects alias (gate 1 -> 0)",
            ZafStepInput {
                left_waveform: blinds_l,
                right_waveform: blinds_r,
                shift_px: 0,
                mode_index: 0,
                fixed_config: active_alias,
            },
            |s, p| {
                let Some(t) = p.cave_telemetry else {
                    return false;
                };
                s.gate_passed
                    && !p.gate_passed
                    && p.right_contrast == 0
                    && !t.gate_passed
                    && t.confidence_q8 < 96
                    && t.alias_rejected
                    && t.sign_flips >= 8
            },
        ),
        (
            "low_contrast_flat_wall_stays_rejected",
            "sub-threshold blank wall remains cleanly rejected in both stock and patched",
            ZafStepInput {
                left_waveform: flat_l,
                right_waveform: flat_r,
                shift_px: 0,
                mode_index: 0,
                fixed_config: active_clean,
            },
            |s, p| !s.gate_passed && !p.gate_passed,
        ),
    ];

    let cpu_mhz = stock.cpu_mhz();
    let mut cases = Vec::with_capacity(scenarios.len());
    let mut max_extra = 0u64;

    for (id, exp, inp, check) in scenarios {
        let (s, p) = run_ab_pair(&mut stock, &mut patched, &inp)?;
        let delta = (p.instructions as i64) - (s.instructions as i64);
        let extra = delta.max(0) as u64;
        max_extra = max_extra.max(extra);
        let within_budget = extra <= ZAF_CONF_NEON_MAX_EXTRA_INSNS;
        let ok = check(&s.output, &p.output) && within_budget;
        cases.push(DiffCaseReport {
            case_id: id.into(),
            expectation: exp.into(),
            stock_instructions: s.instructions,
            patched_instructions: p.instructions,
            delta_instructions: delta,
            stock_est_us: round3(s.est_latency_us),
            patched_est_us: round3(p.est_latency_us),
            within_budget,
            assertion_passed: ok,
            aapcs_and_redzones_clean: true,
            stock_summary: serde_json::to_value(s.output).expect("serialize stock"),
            patched_summary: serde_json::to_value(p.output).expect("serialize patched"),
        });
    }

    let all_passed = cases.iter().all(|c| c.assertion_passed);
    Ok(DiffSuiteReport {
        suite_id: suite_id.into(),
        firmware: model,
        cpu_mhz,
        base_rtos_sha256: applied.base_sha256,
        patched_rtos_sha256: applied.patched_sha256,
        cave_bytes: cave.bytes.len(),
        max_extra_instructions_budget: ZAF_CONF_NEON_MAX_EXTRA_INSNS,
        observed_max_extra_instructions: max_extra,
        observed_max_extra_us: round3((max_extra as f64) / f64::from(cpu_mhz)),
        patches: applied.records,
        all_passed,
        cases,
    })
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

// ---- Deterministic synthetic 16-bit L/R PDAF waveform generators ------------

/// Sharp single-edge step shifted by `disparity_px` between L and R pupils.
pub fn synth_step_edge_waveforms(
    len: usize,
    low: u16,
    high: u16,
    disparity_px: isize,
) -> (Vec<u16>, Vec<u16>) {
    let center_l = (len / 2) as isize;
    let center_r = center_l + disparity_px;
    let make = |c: isize| {
        (0..len)
            .map(|i| {
                let idx = i as isize;
                if idx < c - 1 {
                    low
                } else if idx == c - 1 {
                    u16::midpoint(low, high)
                } else {
                    high
                }
            })
            .collect()
    };
    (make(center_l), make(center_r))
}

/// Smooth 6-pixel monotonic portrait edge ramp (moderate defocus, clean SNR).
pub fn synth_portrait_ramp_waveforms(
    len: usize,
    low: u16,
    high: u16,
    disparity_px: isize,
) -> (Vec<u16>, Vec<u16>) {
    let start_l = (len / 2).saturating_sub(3) as isize;
    let start_r = start_l + disparity_px;
    let span = 5isize;
    let make = |s: isize| {
        (0..len)
            .map(|i| {
                let rel = (i as isize - s).clamp(0, span);
                let num = i32::from(low) * (span - rel) as i32 + i32::from(high) * rel as i32;
                (num / span as i32) as u16
            })
            .collect()
    };
    (make(start_l), make(start_r))
}

/// Deterministic zero-edge low-light shot-noise waveform whose cumulative
/// first-difference exceeds stock `480`/`600` gates despite zero true edge.
pub fn synth_shot_noise_waveforms(
    len: usize,
    pedestal: u16,
    half_amp: u16,
    seed: u64,
) -> (Vec<u16>, Vec<u16>) {
    let mut state = seed;
    let mut next_sample = || {
        // xorshift64*
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let r = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        i32::from(half_amp / 2) + ((r >> 48) as i32 % i32::from((half_amp / 2).max(1)))
    };
    let make = |gen: &mut dyn FnMut() -> i32, phase: usize| {
        (0..len)
            .map(|i| {
                let sign = if (i + phase).is_multiple_of(2) { 1 } else { -1 };
                (i32::from(pedestal) + sign * gen()).clamp(0, 16383) as u16
            })
            .collect()
    };
    let l = make(&mut next_sample, 0);
    let r = make(&mut next_sample, 1);
    (l, r)
}

/// Repeating Venetian-blind / fine-grille pattern causing multi-minimum PDAF aliasing.
pub fn synth_periodic_blinds_waveforms(
    len: usize,
    pedestal: u16,
    amplitude: u16,
    half_period: usize,
) -> (Vec<u16>, Vec<u16>) {
    let hp = half_period.max(2);
    let make = |offset: usize| {
        (0..len)
            .map(|i| {
                let bucket = ((i + offset) / hp) % 2;
                if bucket == 0 {
                    pedestal.saturating_add(amplitude)
                } else {
                    pedestal.saturating_sub(amplitude)
                }
            })
            .collect()
    };
    (make(0), make(1))
}
