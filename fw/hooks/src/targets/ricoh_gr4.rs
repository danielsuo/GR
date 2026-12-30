//! Isolated Ricoh GR IV (`ricoh-gr-iv`, `KB636`, `v1.21`; re-exported as
//! `gr_fw_hooks::gr4_v121`) `#![no_std]` hook, cave, actuator-fence, and
//! volatile shared-RAM mailbox/telemetry specification, plus `std`-gated host
//! freestanding soft-float Thumb-2 `AP=6` RO and NEON cave builders and ELF/ISA
//! auditor.
//!
//! Zero proprietary firmware bytes, zero debug tokens, zero Unicorn/GPL deps.

use crate::contract::{
    CaveIsa, CaveRegionDescriptor, HookActuatorFence, HookMailboxSpec, HookSiteSpec,
    TargetHookContract, FRONTIER_CONTROLLER_ABI_EXPORTS, TELEMETRY_RING_HEADER_BYTES,
};

#[cfg(feature = "std")]
use std::collections::BTreeMap;
#[cfg(feature = "std")]
use std::fs;
#[cfg(feature = "std")]
use std::path::{Path, PathBuf};
#[cfg(feature = "std")]
use std::process::Command;

#[cfg(feature = "std")]
use serde::{Deserialize, Serialize};

#[cfg(feature = "std")]
use crate::{
    discover_rust_lld, find_tool, hex_sha256, hooks_root_dir, parse_cave_nm_symbols, run_checked,
    CaveBuildError, CaveBuildSpec, CaveProfile, CaveToolchain, CompiledCave,
};

/// Verified stock `BL 0x5360b584` site in GR IV `v1.21` `ZafContrast::EvaluateContrastGate`.
pub const GR4_ZAF_CONF_HOOK_VA: u32 = 0x5363_4290;
/// Expected SHA-256 of the 4 stock bytes at [`GR4_ZAF_CONF_HOOK_VA`].
pub const GR4_ZAF_CONF_HOOK_SHA256: &str =
    "55c6486b989ce9a055735ce0188ef5cad4f8f5fed1415ab7543ec84b0519e9be";

/// Secondary verified `AP=6` RO executable zero cave in GR IV `v1.21` `A7RTOS`.
pub const GR4_CAVE_B_VA: u32 = 0x5300_0d50;
/// Capacity of `CAVE_B` (`0x53000d50..0x53002000`, `4,784 B`).
pub const GR4_CAVE_B_MAX: u32 = 0x0000_12b0;

/// Primary verified `AP=6` RO executable zero cave in GR IV `v1.21` `A7RTOS`.
pub const GR4_CAVE_A_VA: u32 = 0x5300_2200;
/// Capacity of `CAVE_A` (`0x53002200..0x53004000`, `7,680 B`).
pub const GR4_CAVE_A_MAX: u32 = 0x0000_1e00;

/// Post-image `AP=6` RO (`XN=0`) L1 MMU tail window used when co-hosting the
/// C++17 `H1–H11` + `gr4_af_trace_v1` pack alongside `gr4_v121_frontier_cave.elf`
/// (which leaves only `272 B` combined across `CAVE_A` + `CAVE_B`).
///
/// Lies strictly past the `0x0140ce00` stock `A7RTOS` payload end (`0x5440ce00`)
/// and strictly before `.data` VMA (`0x55000000`), inside the `0x53000000..0x55000000`
/// `AP=6, XN=0` L1 MMU region (descriptor `attrs = 0x1c826`). On-camera loader
/// packaging of this tail extension remains `[BENCH-VERIFY]`.
pub const GR4_HOOKS_RO_EXT_VA: u32 = 0x5441_0000;
/// Reserved byte capacity for `HOOKS_RO_EXT` (`8,192 B`).
pub const GR4_HOOKS_RO_EXT_MAX: u32 = 0x0000_2000;

/// Combined primary + secondary `AP=6` RO cave capacity (`CAVE_A + CAVE_B` = `12,464 B`).
pub const GR4_TOTAL_RO_CAVE_MAX: u32 = GR4_CAVE_A_MAX + GR4_CAVE_B_MAX;
/// Post-image `AP=6` RO (`XN=0`) L1 MMU tail window reserved for the standalone
/// `af_frontier_raw_pyramid` multi-scale integer correlator ELF (`0x54412000..0x54415200`,
/// strictly disjoint from `GR4_HOOKS_RO_EXT_VA`).
pub const GR4_PYRAMID_RO_EXT_VA: u32 = 0x5441_2000;
/// Reserved byte capacity for `PYRAMID_RO_EXT` (`12,800 B`).
pub const GR4_PYRAMID_RO_EXT_MAX: u32 = 0x0000_3200;

/// Persistent `AF_STATE_4K` page (`0x58fe0000..0x58fe1000`, `4,096 B`) inside the
/// unallocated `AP=3` cached RW DRAM gap (`0x58839080..0x59000000`).
pub const GR4_AF_STATE_VA: u32 = 0x58fe_0000;
/// Transient cross-task seqlock staging page `AF_STAGE_4K` (`0x58fe1000..0x58fe2000`, `4,096 B`).
pub const GR4_AF_STAGE_VA: u32 = 0x58fe_1000;
/// Start of named RTOS/ISP DRAM pools (`MAILBOX`..`IMAGE1`); zero GR IV hook RW
/// symbols may be placed in `[GR4_NAMED_POOLS_START_VA, GR4_NAMED_POOLS_END_VA)`.
pub const GR4_NAMED_POOLS_START_VA: u32 = 0x5900_0000;
/// Exclusive end of named RTOS/ISP DRAM pools (`IMAGE1` end).
pub const GR4_NAMED_POOLS_END_VA: u32 = 0x8000_0000;
/// Caller-owned RW DRAM VA of `g_gr4_hook_state` (`AF_STATE_4K + 0x080`, matched to
/// `ld/gr4_v121_syms.ld`; strictly outside live `IMAGE1` `0x5d8a0000..0x80000000`).
pub const GR4_HOOK_STATE_VA: u32 = 0x58fe_0080;
/// Exact byte size of C++ `gr::gr4::Gr4HookState`.
pub const GR4_HOOK_STATE_BYTES: usize = 232;
/// Reference-only `zaf_conf_neon_mlp` config VA inside `AF_STAGE_4K.PhaseConfTel` (`16 B`).
pub const GR4_ZAF_CONF_CFG_VA: u32 = 0x58fe_1610;
/// Reference-only `zaf_conf_neon_mlp` telemetry VA inside `AF_STAGE_4K.PhaseConfTel` (`24 B`).
pub const GR4_ZAF_CONF_TEL_VA: u32 = 0x58fe_1620;

/// Non-cached shareable Core 3 <-> `A7RTOS` dual-seqlock IPC page (`4 KiB`).
pub const GR4_CORE3_IPC_PAGE_VA: u32 = 0x50ac_0000;
/// Core 3 -> `A7RTOS` subject-detection seqlock slot (`+0x100`, `128 B`).
pub const GR4_CORE3_RX_SLOT_VA: u32 = 0x50ac_0100;
/// Core 3 -> `A7RTOS` monotonic liveness counter `hb_seq` (`RX slot[32]`, own 64-B line).
pub const GR4_CORE3_HB_SEQ_VA: u32 = 0x50ac_0180;
/// Mandatory IEEE CRC-32 flag in `Core3SeqlockWire.flags` (checks `[+4..+88)` vs `[+88]`).
pub const GR4_CORE3_FLAG_HAS_CRC32: u32 = 1 << 0;
/// `A7RTOS` -> Core 3 `IPC_H11_TX` `slot[8]` (`+0x20`) wake-demand flag.
pub const GR4_CORE3_TX_FLAG_WAKE_DEMAND: u32 = 1 << 0;
/// `A7RTOS` -> Core 3 `Small YCC` frame-descriptor magic word.
pub const GR4_CORE3_FRAME_MAGIC: u32 = 0x4752_3446;
/// Full `3x3` ROI fallback tile mask (`0x01ff`).
pub const GR4_ALL_TILES_MASK: u16 = 0x01ff;

/// Hard GR IV `v1.21` focus-motor safety-fence constants.
pub const GR4_SOFT_MIN_PULSE: i32 = -160;
pub const GR4_SOFT_MAX_PULSE: i32 = 400;
pub const GR4_MAX_WARM_PPS: u16 = 2500;
pub const GR4_MAX_COLD_PPS: u16 = 1500;
pub const GR4_MIN_DRIVE_PPS: u16 = 60;
pub const GR4_COLD_TEMP_THRESH_DC: i16 = 50;
pub const GR4_REVERSAL_SETTLE_MS: u32 = 5;
pub const GR4_PRE_S1_WINDOW_MS: u32 = 10_000;
pub const GR4_PRE_S1_MAX_DUTY_MS: u32 = 250;

/// Stage A `gr4_af_trace_v1` framing constants (matched to `gr4_v121_hooks_abi.hpp`).
pub const GR4_TRACE_V1_MAGIC: u32 = 0x5434_5247;
pub const GR4_TRACE_V1_RING_MAGIC: u32 = 0x5234_5247;
pub const GR4_TRACE_V1_VERSION: u8 = 1;
pub const GR4_TRACE_V1_RECORD_LEN: usize = 288;
pub const GR4_TRACE_V1_RING_HEADER_LEN: usize = TELEMETRY_RING_HEADER_BYTES;
pub const GR4_TRACE_V1_SAD_TAPS: usize = 49;

/// Stock GR IV `v1.21` ARM32 `A7RTOS` routine VAs referenced by `H1–H11`.
pub const GR4_VA_ALC_MOVE_FOCUS: u32 = 0x5360_e2e8;
pub const GR4_VA_ALC_STOP_FOCUS: u32 = 0x5360_e468;
pub const GR4_VA_ALC_SET_NO_OVERSHOOT: u32 = 0x5360_e4e4;
pub const GR4_VA_ALC_SET_CTRL_MODE: u32 = 0x5360_e6c4;
pub const GR4_VA_ALC_GET_MAX_PPS: u32 = 0x5360_e8a8;
pub const GR4_VA_ALC_GET_DIR_DIFF: u32 = 0x5360_e9b8;
pub const GR4_VA_CAF_MODE_CHANGE_DONE: u32 = 0x5361_7168;
pub const GR4_VA_ZAF_CORR_RUN: u32 = 0x5363_4e04;
pub const GR4_VA_LVC_SWITCH_LV: u32 = 0x5365_2dc8;
pub const GR4_VA_LVC_COMPLETION_ACK: u32 = 0x5365_3910;
pub const GR4_VA_LVC_REQ_MODE_SWITCH: u32 = 0x5365_39d0;
pub const GR4_VA_LVC_REVERT_BL: u32 = 0x5365_3ea8;
pub const GR4_VA_ZAF_GATE_CALL_2: u32 = 0x5365_bf48;
pub const GR4_VA_LVP_SMALL_YCC: u32 = 0x5365_ee94;
pub const GR4_VA_ZAF_GATE_CALL_1: u32 = 0x5367_4ff8;
pub const GR4_VA_CVCS_IS_CAF_SM: u32 = 0x5388_2d00;
pub const GR4_VA_CVCS_DEFECT_MODE: u32 = 0x5388_52c4;
/// Mutating `AfLensControl_MoveFocus` callee: returns `1` if `[r0+0xcc] != 0`,
/// else writes `[r0+0xd0..0xd8]` to enqueue a command (not a read-only getter).
pub const GR4_VA_LFC_SUBMIT_CMD: u32 = 0x5395_26d4;
pub const GR4_VA_LFC_REPLAN: u32 = 0x5395_4ffc;

/// All 6 `KEEP`-retained `gr-af-core` `embedded-abi` C-ABI exports (bound from
/// [`FRONTIER_CONTROLLER_ABI_EXPORTS`]).
pub const GR4_CAVE_EXPORTS: [&str; 6] = FRONTIER_CONTROLLER_ABI_EXPORTS;

/// All 23 exported freestanding C++17 `H1–H11` hook & `gr4_af_trace_v1` symbols.
pub const GR4_HOOK_EXPORTS: [&str; 23] = [
    "gr4_hook_init",
    "gr4_hook_pre_s1",
    "gr4_hook_on_s1",
    "gr4_hook_step",
    "gr4_h1_read_zaf_ring",
    "gr4_h2_select_mode",
    "gr4_h2_is_caf_zaf_gate",
    "gr4_h2_convert_defect_mode",
    "gr4_h3_export_sad49",
    "gr4_h6_clamp_pps",
    "gr4_h6_set_focus_ctrl_mode",
    "gr4_h7_prepare_move",
    "gr4_h7_restore_stock",
    "gr4_h8_retarget_or_drive",
    "gr4_h8_stamp_flyby_dma",
    "gr4_h9_on_revert_msg",
    "gr4_h9_lvc_revert_blx",
    "gr4_h9_poll_abort",
    "gr4_h11_read_seqlock",
    "gr4_h11_publish_small_ycc",
    "gr4_trace_v1_ring_init",
    "gr4_trace_v1_encode",
    "gr4_trace_v1_ring_push",
];

/// Backwards-compatible alias for [`HookSiteSpec`] on Ricoh GR IV `v1.21`.
pub type Gr4HookSite = HookSiteSpec;

/// 24 verified GR IV `v1.21` `H1–H11` hook entry/call-site SHA-256 digests.
pub const GR4_V121_HOOK_SITES: &[Gr4HookSite] = &[
    Gr4HookSite {
        name: "H1_ZAF_WAVE_SELECT_ENTRY",
        va: 0x5364_02c4,
        word_sha256: "a675f25f9433b10f58802a92d8a07021e7a6ec33476c193032d0f63a92fc1d3d",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H1_ZAF_WAVE_STACK_CAP",
        va: 0x5364_02fc,
        word_sha256: "31e838df8ec6828503b139f3c6c45440303105678340f6750beee7695a6b3ab7",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H1_ZAF_WAVE_STALL_GATE",
        va: 0x5364_041c,
        word_sha256: "8dc7afd3236c9e90c1ba9b43ee2c59e5be9ec42798ad3287c1c1780ff4066de2",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H2_ZAF_GATE_CALL_1",
        va: GR4_VA_ZAF_GATE_CALL_1,
        word_sha256: "e2365c16a025dc484e8e691de571d5077031f1f5aa96448712f10ec4e88f2b9a",
        expected_bl_target: Some(GR4_VA_CVCS_IS_CAF_SM),
    },
    Gr4HookSite {
        name: "H2_ZAF_GATE_CALL_2",
        va: GR4_VA_ZAF_GATE_CALL_2,
        word_sha256: "227ddb7d83feb12f84d46f2accae05693eb90c89d5d1d08e8ff7baec6a8d36b1",
        expected_bl_target: Some(GR4_VA_CVCS_IS_CAF_SM),
    },
    Gr4HookSite {
        name: "H2_CVCS_IS_CAF_SM",
        va: GR4_VA_CVCS_IS_CAF_SM,
        word_sha256: "3c51a31e2ddaa85cd90cf0e4f85b018e7851d6d1b833e363f342d120db4bbc55",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H2_CVCS_DEFECT_MODE",
        va: GR4_VA_CVCS_DEFECT_MODE,
        word_sha256: "1113e21301d2283cbb294a220e5b95bd1c1d20963cfd186715ae2df01645bda6",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H3_ZAF_CORR_CALL",
        va: 0x5363_e730,
        word_sha256: "66adc6104c277899658f26519a2f3e092753d2ebc34d803e6d89070a9a88ef18",
        expected_bl_target: Some(GR4_VA_ZAF_CORR_RUN),
    },
    Gr4HookSite {
        name: "H3_ZAF_CORR_RUN",
        va: GR4_VA_ZAF_CORR_RUN,
        word_sha256: "1113e21301d2283cbb294a220e5b95bd1c1d20963cfd186715ae2df01645bda6",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H6_ALC_SET_CTRL_MODE",
        va: GR4_VA_ALC_SET_CTRL_MODE,
        word_sha256: "1113e21301d2283cbb294a220e5b95bd1c1d20963cfd186715ae2df01645bda6",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H6_ALC_GET_MAX_PPS",
        va: GR4_VA_ALC_GET_MAX_PPS,
        word_sha256: "fb1c9117bce509927587d2c5b27d057ad590dc102e69212740bbf44e6d6213c6",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H7_ALC_SET_NO_OVERSHOOT",
        va: GR4_VA_ALC_SET_NO_OVERSHOOT,
        word_sha256: "1113e21301d2283cbb294a220e5b95bd1c1d20963cfd186715ae2df01645bda6",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H7_ALC_GET_DIR_DIFF",
        va: GR4_VA_ALC_GET_DIR_DIFF,
        word_sha256: "1113e21301d2283cbb294a220e5b95bd1c1d20963cfd186715ae2df01645bda6",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H8_ALC_MOVE_FOCUS",
        va: GR4_VA_ALC_MOVE_FOCUS,
        word_sha256: "1113e21301d2283cbb294a220e5b95bd1c1d20963cfd186715ae2df01645bda6",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H8_ALC_STOP_FOCUS",
        va: GR4_VA_ALC_STOP_FOCUS,
        word_sha256: "1113e21301d2283cbb294a220e5b95bd1c1d20963cfd186715ae2df01645bda6",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H8_LFC_SUBMIT_CMD",
        va: GR4_VA_LFC_SUBMIT_CMD,
        word_sha256: "1113e21301d2283cbb294a220e5b95bd1c1d20963cfd186715ae2df01645bda6",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H8_LFC_REPLAN",
        va: GR4_VA_LFC_REPLAN,
        word_sha256: "1113e21301d2283cbb294a220e5b95bd1c1d20963cfd186715ae2df01645bda6",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H9_LVC_SWITCH_LV",
        va: GR4_VA_LVC_SWITCH_LV,
        word_sha256: "1113e21301d2283cbb294a220e5b95bd1c1d20963cfd186715ae2df01645bda6",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H9_LVC_COMPLETION_ACK",
        va: GR4_VA_LVC_COMPLETION_ACK,
        word_sha256: "1113e21301d2283cbb294a220e5b95bd1c1d20963cfd186715ae2df01645bda6",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H9_LVC_REQ_MODE_SWITCH",
        va: GR4_VA_LVC_REQ_MODE_SWITCH,
        word_sha256: "1113e21301d2283cbb294a220e5b95bd1c1d20963cfd186715ae2df01645bda6",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H9_LVC_REVERT_SITE",
        va: 0x5365_3e9c,
        word_sha256: "105235624ed1175b1c32cf9ce11bbb7aabfa29998b49c3c99b7caa9456f26a2d",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H9_LVC_REVERT_BL",
        va: GR4_VA_LVC_REVERT_BL,
        word_sha256: "ff68111567adeb82f21e05549af124c0af4d8834f4e85c3b15263725b92cfb2a",
        expected_bl_target: Some(GR4_VA_LVC_REQ_MODE_SWITCH),
    },
    Gr4HookSite {
        name: "H9_CAF_MODE_CHANGE_DONE",
        va: GR4_VA_CAF_MODE_CHANGE_DONE,
        word_sha256: "8dc7afd3236c9e90c1ba9b43ee2c59e5be9ec42798ad3287c1c1780ff4066de2",
        expected_bl_target: None,
    },
    Gr4HookSite {
        name: "H11_LVP_SMALL_YCC",
        va: GR4_VA_LVP_SMALL_YCC,
        word_sha256: "1113e21301d2283cbb294a220e5b95bd1c1d20963cfd186715ae2df01645bda6",
        expected_bl_target: None,
    },
];

/// Verified `AP=6` RO executable cave regions on Ricoh GR IV `v1.21`.
pub const RICOH_GR4_CAVE_REGIONS: [CaveRegionDescriptor; 4] = [
    CaveRegionDescriptor {
        name: "CAVE_B",
        base_va: GR4_CAVE_B_VA,
        max_bytes: GR4_CAVE_B_MAX,
        isa: CaveIsa::Thumb2,
        read_only_exec: true,
    },
    CaveRegionDescriptor {
        name: "CAVE_A",
        base_va: GR4_CAVE_A_VA,
        max_bytes: GR4_CAVE_A_MAX,
        isa: CaveIsa::Thumb2,
        read_only_exec: true,
    },
    CaveRegionDescriptor {
        name: "HOOKS_RO_EXT",
        base_va: GR4_HOOKS_RO_EXT_VA,
        max_bytes: GR4_HOOKS_RO_EXT_MAX,
        isa: CaveIsa::Thumb2,
        read_only_exec: true,
    },
    CaveRegionDescriptor {
        name: "PYRAMID_RO_EXT",
        base_va: GR4_PYRAMID_RO_EXT_VA,
        max_bytes: GR4_PYRAMID_RO_EXT_MAX,
        isa: CaveIsa::Thumb2,
        read_only_exec: true,
    },
];

/// Binary-verified GR IV `v1.21` focus-motor safety envelope bound to the
/// camera-agnostic [`HookActuatorFence`] contract.
pub const RICOH_GR4_ACTUATOR_FENCE: HookActuatorFence = HookActuatorFence {
    soft_min_steps: GR4_SOFT_MIN_PULSE,
    soft_max_steps: GR4_SOFT_MAX_PULSE,
    min_rate_sps: GR4_MIN_DRIVE_PPS,
    max_warm_rate_sps: GR4_MAX_WARM_PPS,
    max_cold_rate_sps: GR4_MAX_COLD_PPS,
    cold_temp_thresh_deci_c: GR4_COLD_TEMP_THRESH_DC,
    reversal_settle_ms: GR4_REVERSAL_SETTLE_MS,
    pre_trigger_window_ms: GR4_PRE_S1_WINDOW_MS,
    pre_trigger_max_duty_ms: GR4_PRE_S1_MAX_DUTY_MS,
};

/// Binary-verified GR IV `v1.21` Core 3 <-> `A7RTOS` shared-RAM mailbox &
/// `gr4_af_trace_v1` telemetry ring contract.
pub const RICOH_GR4_MAILBOX_SPEC: HookMailboxSpec = HookMailboxSpec {
    ipc_page_va: GR4_CORE3_IPC_PAGE_VA,
    rx_slot_va: GR4_CORE3_RX_SLOT_VA,
    hook_state_va: GR4_HOOK_STATE_VA,
    hook_state_bytes: GR4_HOOK_STATE_BYTES,
    crc32_flag_mask: GR4_CORE3_FLAG_HAS_CRC32,
    frame_desc_magic: GR4_CORE3_FRAME_MAGIC,
    trace_record_magic: GR4_TRACE_V1_MAGIC,
    trace_ring_magic: GR4_TRACE_V1_RING_MAGIC,
    trace_format_version: GR4_TRACE_V1_VERSION,
    trace_record_bytes: GR4_TRACE_V1_RECORD_LEN,
    trace_ring_header_bytes: GR4_TRACE_V1_RING_HEADER_LEN,
    fallback_tile_mask: GR4_ALL_TILES_MASK,
};

/// Registered `#![no_std]` hook contract for Ricoh GR IV (`ricoh-gr-iv`, `v1.21`).
pub const RICOH_GR4_V121_HOOK_CONTRACT: TargetHookContract = TargetHookContract {
    target_slug: "ricoh-gr-iv",
    aliases: &[
        "ricoh-gr4",
        "gr4",
        "gr-iv",
        "gr_iv",
        "ricoh_gr4",
        "kb636",
        "gr4_v121",
    ],
    vendor_slug: "ricoh",
    firmware_version: "1.21",
    controller_exports: &GR4_CAVE_EXPORTS,
    hook_exports: &GR4_HOOK_EXPORTS,
    cave_regions: &RICOH_GR4_CAVE_REGIONS,
    hook_sites: GR4_V121_HOOK_SITES,
    actuator_fence: Some(RICOH_GR4_ACTUATOR_FENCE),
    mailbox: Some(RICOH_GR4_MAILBOX_SPEC),
};

const _: () = assert!(RICOH_GR4_V121_HOOK_CONTRACT.invariants_hold());

/// Exact Rust target & flags matching `scripts/verify_gr4_cave_arm.sh`.
pub const GR4_CAVE_ARM_TARGET: &str = "armv7-unknown-linux-musleabihf";
pub const GR4_CAVE_RUSTFLAGS: &str = "-C opt-level=z -C panic=abort -C force-unwind-tables=no -C codegen-units=1 -C debuginfo=0 -C strip=none -C target-cpu=cortex-a7 -C target-feature=+thumb-mode,-neon,-vfp2,-vfp3,-vfp4 -C relocation-model=static";

#[cfg(feature = "std")]
mod host_build {
    use super::*;

    /// Path to `ld/gr4_v121_syms.ld`.
    pub fn gr4_v121_syms_path() -> PathBuf {
        hooks_root_dir().join("ld/gr4_v121_syms.ld")
    }

    /// Compiles `cpp/zaf_conf_neon_mlp.cpp` (ARMv7 NEON INT8 `8 -> 16 -> 1` MLP,
    /// reference-only) for GR IV `v1.21` against `ld/gr4_v121_syms.ld`, placing
    /// `g_zaf_conf_{cfg,tel}` inside `AF_STAGE_4K.PhaseConfTel` (outside `IMAGE1`).
    pub fn build_gr4_zaf_conf_neon_cave(
        toolchain: &CaveToolchain,
    ) -> Result<CompiledCave, CaveBuildError> {
        let root = hooks_root_dir();
        let mut extra_symbols = BTreeMap::new();
        extra_symbols.insert("g_zaf_conf_cfg".into(), GR4_ZAF_CONF_CFG_VA);
        extra_symbols.insert("g_zaf_conf_tel".into(), GR4_ZAF_CONF_TEL_VA);
        CompiledCave::build(
            toolchain,
            &CaveBuildSpec {
                sources: vec![root.join("cpp/zaf_conf_neon_mlp.cpp")],
                include_dirs: vec![root.join("cpp")],
                symbol_scripts: vec![gr4_v121_syms_path()],
                extra_symbols,
                defines: vec![("GR_TARGET_GR4".into(), "1".into())],
                entry_symbol: "gr_cave_zaf_conf_neon".into(),
                cave_va: super::super::ricoh_gr3::ZAF_CONF_NEON_CAVE_VA,
                max_size: super::super::ricoh_gr3::ZAF_CONF_NEON_CAVE_MAX,
                isa: CaveIsa::Arm,
            },
        )
    }

    const RT_MEM_ASM: &str = r#"  .syntax unified
  .cpu cortex-a7
  .thumb
  .section .text.memset,"ax",%progbits
  .global memset
  .type memset,%function
  .thumb_func
memset:
  mov r3, r0
1:
  cbz r2, 2f
  strb r1, [r3], #1
  subs r2, r2, #1
  b 1b
2:
  bx lr
  .size memset, .-memset

  .section .text.memcpy,"ax",%progbits
  .global memcpy
  .type memcpy,%function
  .thumb_func
memcpy:
  mov r3, r0
1:
  cbz r2, 2f
  ldrb r12, [r1], #1
  strb r12, [r3], #1
  subs r2, r2, #1
  b 1b
2:
  bx lr
  .size memcpy, .-memcpy
"#;

    /// Static ELF32 & disassembly audit receipt for an `AP=6` RO soft-float cave.
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    pub struct SoftFloatElfAudit {
        pub elf_sha256: String,
        pub rw_bytes: u64,
        pub reloc_sections: usize,
        pub undef_symbols: usize,
        pub vfp_neon_insns: usize,
        pub aeabi_refs: usize,
        pub trap_insns: usize,
        pub sdiv_insns: usize,
        pub udiv_insns: usize,
        pub dmb_insns: usize,
        pub long_thunks: usize,
    }

    /// Real compiled & linked `gr4_v121_frontier_cave.elf` split into `CAVE_A` and `CAVE_B`.
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct CompiledGr4FrontierCave {
        pub cave_a_va: u32,
        pub cave_a_bytes: Vec<u8>,
        pub cave_a_sha256: String,
        pub cave_b_va: u32,
        pub cave_b_bytes: Vec<u8>,
        pub cave_b_sha256: String,
        /// All 6 `GR4_CAVE_EXPORTS` with architectural Thumb bit 0 set (`addr | 1`).
        pub exports: BTreeMap<String, u32>,
        pub audit: SoftFloatElfAudit,
    }

    /// Compiled freestanding C++17 `H1–H11` hook & `gr4_af_trace_v1` telemetry pack.
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct CompiledGr4HooksCave {
        pub cave: CompiledCave,
        /// All 23 `GR4_HOOK_EXPORTS` with architectural Thumb bit 0 set (`addr | 1`).
        pub exports: BTreeMap<String, u32>,
        pub audit: SoftFloatElfAudit,
    }

    impl CompiledGr4HooksCave {
        /// Looks up an exported Thumb-2 entry VA (bit 0 == 1).
        pub fn export_va(&self, name: &str) -> Result<u32, CaveBuildError> {
            self.exports
                .get(name)
                .copied()
                .ok_or_else(|| CaveBuildError::MissingEntrySymbol {
                    entry: name.to_owned(),
                })
        }
    }

    /// Path to `ld/gr4_v121_ro_caves.ld`.
    pub fn gr4_v121_ro_caves_ld_path() -> PathBuf {
        hooks_root_dir().join("ld/gr4_v121_ro_caves.ld")
    }

    /// Path to `cpp/gr4_v121_hooks.cpp`.
    pub fn gr4_v121_hooks_cpp_path() -> PathBuf {
        hooks_root_dir().join("cpp/gr4_v121_hooks.cpp")
    }

    /// Verifies a compiled object file has zero undefined `__aeabi_*` references
    /// before linking against `gr4_v121_syms.ld` (which provides stock `__aeabi_uidiv`).
    pub(crate) fn check_object_no_aeabi(
        toolchain: &CaveToolchain,
        obj_path: &Path,
        artifact: &str,
    ) -> Result<(), CaveBuildError> {
        let mut nm = Command::new(&toolchain.nm);
        nm.arg("-u").arg(obj_path);
        let out = run_checked(&mut nm, "llvm-nm")?;
        let hits: Vec<&str> = out
            .lines()
            .filter_map(|l| l.split_whitespace().last())
            .filter(|sym| sym.starts_with("__aeabi_"))
            .collect();
        if !hits.is_empty() {
            return Err(CaveBuildError::AuditFailed {
                artifact: artifact.to_owned(),
                reason: format!("forbidden __aeabi_* object references: {hits:?}"),
            });
        }
        Ok(())
    }

    fn read_u16_le(b: &[u8], off: usize, artifact: &str) -> Result<u16, CaveBuildError> {
        let slice = b
            .get(off..off + 2)
            .ok_or_else(|| CaveBuildError::AuditFailed {
                artifact: artifact.to_owned(),
                reason: format!("truncated ELF32 at offset {off}"),
            })?;
        Ok(u16::from_le_bytes([slice[0], slice[1]]))
    }

    fn read_u32_le(b: &[u8], off: usize, artifact: &str) -> Result<u32, CaveBuildError> {
        let slice = b
            .get(off..off + 4)
            .ok_or_else(|| CaveBuildError::AuditFailed {
                artifact: artifact.to_owned(),
                reason: format!("truncated ELF32 at offset {off}"),
            })?;
        Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    /// Parses ELF32 section headers and returns `(rw_bytes, reloc_sections)`.
    pub(crate) fn inspect_elf32_sections(
        elf: &[u8],
        artifact: &str,
    ) -> Result<(u64, usize), CaveBuildError> {
        const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
        const SHT_RELA: u32 = 4;
        const SHT_REL: u32 = 9;
        const SHF_WRITE: u32 = 0x1;
        const EM_ARM: u16 = 40;

        if elf.len() < 52 || &elf[0..4] != ELF_MAGIC || elf[4] != 1 || elf[5] != 1 {
            return Err(CaveBuildError::AuditFailed {
                artifact: artifact.to_owned(),
                reason: "not a little-endian ELF32 image".into(),
            });
        }
        let e_machine = read_u16_le(elf, 18, artifact)?;
        if e_machine != EM_ARM {
            return Err(CaveBuildError::AuditFailed {
                artifact: artifact.to_owned(),
                reason: format!("unexpected ELF e_machine={e_machine} (expected EM_ARM=40)"),
            });
        }
        let e_shoff = read_u32_le(elf, 32, artifact)? as usize;
        let e_shentsize = read_u16_le(elf, 46, artifact)? as usize;
        let e_shnum = read_u16_le(elf, 48, artifact)? as usize;
        if e_shentsize < 40 {
            return Err(CaveBuildError::AuditFailed {
                artifact: artifact.to_owned(),
                reason: format!("invalid ELF32 e_shentsize={e_shentsize}"),
            });
        }

        let mut rw_bytes = 0u64;
        let mut reloc_sections = 0usize;
        for i in 0..e_shnum {
            let off = i
                .checked_mul(e_shentsize)
                .and_then(|d| e_shoff.checked_add(d))
                .filter(|&o| o.checked_add(e_shentsize).is_some_and(|e| e <= elf.len()))
                .ok_or_else(|| CaveBuildError::AuditFailed {
                    artifact: artifact.to_owned(),
                    reason: format!("ELF32 section header {i} out of bounds"),
                })?;
            let sh_type = read_u32_le(elf, off + 4, artifact)?;
            let sh_flags = read_u32_le(elf, off + 8, artifact)?;
            let sh_size = read_u32_le(elf, off + 20, artifact)?;
            if (sh_flags & SHF_WRITE) != 0 {
                rw_bytes += u64::from(sh_size);
            }
            if (sh_type == SHT_REL || sh_type == SHT_RELA) && sh_size > 0 {
                reloc_sections += 1;
            }
        }
        Ok((rw_bytes, reloc_sections))
    }

    /// Audits a linked Thumb-2 ELF32 for strict `AP=6` RO and soft-float invariants:
    /// `0 B` writable sections, `0` relocations, `0` undefined symbols, `0`
    /// VFP/NEON instructions, `0` `__aeabi_*` calls, and `0` `udf`/`bkpt` traps.
    pub fn audit_soft_float_elf(
        toolchain: &CaveToolchain,
        elf_path: &Path,
        artifact: &str,
    ) -> Result<SoftFloatElfAudit, CaveBuildError> {
        let elf_bytes = fs::read(elf_path).map_err(|source| CaveBuildError::Io {
            program: format!("read {}", elf_path.display()),
            source,
        })?;
        let elf_sha256 = hex_sha256(&elf_bytes);
        let (rw_bytes, reloc_sections) = inspect_elf32_sections(&elf_bytes, artifact)?;

        let mut nm_u = Command::new(&toolchain.nm);
        nm_u.arg("-u").arg(elf_path);
        let undef_out = run_checked(&mut nm_u, "llvm-nm")?;

        let mut nm_def = Command::new(&toolchain.nm);
        nm_def.args(["--defined-only", "-n"]).arg(elf_path);
        let def_out = run_checked(&mut nm_def, "llvm-nm")?;
        let mut forbidden_pool_syms = Vec::new();
        for (name, addr) in parse_cave_nm_symbols(&def_out) {
            if (GR4_NAMED_POOLS_START_VA..GR4_NAMED_POOLS_END_VA).contains(&addr) {
                forbidden_pool_syms.push(format!("{name}={addr:#010x}"));
            }
        }
        if !forbidden_pool_syms.is_empty() {
            return Err(CaveBuildError::AuditFailed {
                artifact: artifact.to_owned(),
                reason: format!(
                    "symbols inside forbidden named DRAM pools 0x59000000..0x80000000: \
                     {forbidden_pool_syms:?}"
                ),
            });
        }

        let objdump = find_tool(
            "llvm-objdump",
            "GR_LLVM_OBJDUMP",
            &["llvm-objdump-19", "llvm-objdump-18", "llvm-objdump"],
        )?;
        let mut dis_cmd = Command::new(&objdump);
        dis_cmd
            .args([
                "-d",
                "--triple=thumbv7a-none-eabi",
                "--mcpu=cortex-a7",
                "--mattr=+vfp4,+neon,+hwdiv-arm",
            ])
            .arg(elf_path);
        let dis = run_checked(&mut dis_cmd, "llvm-objdump")?;

        let mut vfp_neon_insns = 0usize;
        let mut aeabi_refs = 0usize;
        let mut trap_insns = 0usize;
        let mut sdiv_insns = 0usize;
        let mut udiv_insns = 0usize;
        let mut dmb_insns = 0usize;
        let mut long_thunks = 0usize;
        let mut sample_bad: Vec<String> = Vec::new();

        // Match `scripts/verify_gr4_cave_arm.sh`: `rustc` leaves a dead personality
        // entry from discarded `.ARM.exidx`; `--no-undefined` + 0 relocs + absence
        // from the disassembly prove zero live references.
        let mut undef_symbols = 0usize;
        for line in undef_out.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if t == "U __aeabi_unwind_cpp_pr0" && !dis.contains("__aeabi_unwind_cpp_pr0") {
                continue;
            }
            undef_symbols += 1;
            if sample_bad.len() < 4 {
                sample_bad.push(t.to_owned());
            }
        }

        for line in dis.lines() {
            let trimmed = line.trim();
            if trimmed.ends_with(">:") {
                if trimmed.contains("Thunk_") {
                    long_thunks += 1;
                }
                continue;
            }
            // `llvm-objdump` instruction line format: `<hexaddr>: <bytes>\t<mnemonic>...`
            let Some((addr_part, rest)) = trimmed.split_once(':') else {
                continue;
            };
            if addr_part.is_empty() || !addr_part.bytes().all(|b| b.is_ascii_hexdigit()) {
                continue;
            }
            let Some((_, insn_part)) = rest.split_once('\t') else {
                continue;
            };
            let insn = insn_part.trim();
            let Some(mnem) = insn.split_whitespace().next() else {
                continue;
            };
            if mnem.starts_with('.') {
                continue;
            }
            let mnem_base = mnem.split('.').next().unwrap_or(mnem);
            if mnem_base.starts_with('v')
                && mnem_base.len() >= 2
                && mnem_base.as_bytes()[1].is_ascii_lowercase()
            {
                vfp_neon_insns += 1;
                if sample_bad.len() < 4 {
                    sample_bad.push(trimmed.to_owned());
                }
            }
            if insn.contains("__aeabi_") {
                aeabi_refs += 1;
                if sample_bad.len() < 4 {
                    sample_bad.push(trimmed.to_owned());
                }
            }
            if matches!(mnem_base, "udf" | "bkpt") {
                trap_insns += 1;
                if sample_bad.len() < 4 {
                    sample_bad.push(trimmed.to_owned());
                }
            }
            match mnem_base {
                "sdiv" => sdiv_insns += 1,
                "udiv" => udiv_insns += 1,
                "dmb" => dmb_insns += 1,
                _ => {}
            }
        }

        let audit = SoftFloatElfAudit {
            elf_sha256,
            rw_bytes,
            reloc_sections,
            undef_symbols,
            vfp_neon_insns,
            aeabi_refs,
            trap_insns,
            sdiv_insns,
            udiv_insns,
            dmb_insns,
            long_thunks,
        };

        if rw_bytes != 0
            || reloc_sections != 0
            || undef_symbols != 0
            || vfp_neon_insns != 0
            || aeabi_refs != 0
            || trap_insns != 0
        {
            return Err(CaveBuildError::AuditFailed {
                artifact: artifact.to_owned(),
                reason: format!(
                    "rw={rw_bytes}B relocs={reloc_sections} undef={undef_symbols} \
                 vfp={vfp_neon_insns} aeabi={aeabi_refs} traps={trap_insns} samples={sample_bad:?}"
                ),
            });
        }
        Ok(audit)
    }

    /// Compiles and links the real `gr-af-core` (`--no-default-features --features embedded-abi`)
    /// into `gr4_v121_frontier_cave.elf` across `CAVE_A` (`0x53002200`, `<= 7,680 B`)
    /// and `CAVE_B` (`0x53000d50`, `<= 4,784 B`) using the exact flags of
    /// `scripts/verify_gr4_cave_arm.sh`.
    pub fn build_gr4_frontier_cave_elf(
        toolchain: &CaveToolchain,
        workspace_root: &Path,
    ) -> Result<CompiledGr4FrontierCave, CaveBuildError> {
        let work = tempfile::tempdir().map_err(|source| CaveBuildError::Io {
            program: "tempdir".into(),
            source,
        })?;
        let cave_target_dir = work.path().join("cave_target");
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());

        let obj_file = work.path().join("gr_af_core.o");
        let mut emit_arg = std::ffi::OsString::from("--emit=obj=");
        emit_arg.push(&obj_file);
        let mut rustc_cmd = Command::new(cargo);
        rustc_cmd
            .current_dir(workspace_root)
            .env("CARGO_TARGET_DIR", &cave_target_dir)
            .env("RUSTFLAGS", GR4_CAVE_RUSTFLAGS)
            .env_remove("CARGO_ENCODED_RUSTFLAGS")
            .args([
                "rustc",
                "--release",
                "-p",
                "gr-af-core",
                "--lib",
                "--no-default-features",
                "--features",
                "embedded-abi",
                "--target",
                GR4_CAVE_ARM_TARGET,
                "--quiet",
                "--",
            ])
            .arg(&emit_arg);
        run_checked(&mut rustc_cmd, "cargo rustc (gr-af-core embedded-abi)")?;
        if !obj_file.is_file() {
            return Err(CaveBuildError::InvalidLayout {
                reason: format!("missing emitted {}", obj_file.display()),
            });
        }

        let rt_asm = work.path().join("rt_mem.s");
        let rt_obj = work.path().join("rt_mem.o");
        fs::write(&rt_asm, RT_MEM_ASM).map_err(|source| CaveBuildError::Io {
            program: "write rt_mem.s".into(),
            source,
        })?;
        let llvm_mc = find_tool(
            "llvm-mc",
            "GR_LLVM_MC",
            &["llvm-mc-19", "llvm-mc-18", "llvm-mc"],
        )?;
        let mut mc_cmd = Command::new(llvm_mc);
        mc_cmd
            .args([
                "--triple=thumbv7a-none-eabi",
                "--mcpu=cortex-a7",
                "--filetype=obj",
            ])
            .arg(&rt_asm)
            .arg("-o")
            .arg(&rt_obj);
        run_checked(&mut mc_cmd, "llvm-mc")?;

        let elf_path = work.path().join("gr4_v121_frontier_cave.elf");
        let (lld_path, flavor_gnu) = match discover_rust_lld() {
            Some(p) => (p, true),
            None => (toolchain.lld.clone(), toolchain.lld_flavor_gnu),
        };
        let mut link = Command::new(lld_path);
        if flavor_gnu {
            link.args(["-flavor", "gnu"]);
        }
        link.args([
            "--gc-sections",
            "--icf=all",
            "--orphan-handling=error",
            "--no-undefined",
            "-T",
        ])
        .arg(gr4_v121_ro_caves_ld_path())
        .arg(&obj_file)
        .arg(&rt_obj)
        .arg("-o")
        .arg(&elf_path);
        run_checked(&mut link, "rust-lld (gr4_v121_frontier_cave.elf)")?;

        let audit = audit_soft_float_elf(toolchain, &elf_path, "gr4_v121_frontier_cave.elf")?;

        let mut nm_cmd = Command::new(&toolchain.nm);
        nm_cmd.args(["--defined-only", "-n"]).arg(&elf_path);
        let nm_out = run_checked(&mut nm_cmd, "llvm-nm")?;
        let syms = parse_cave_nm_symbols(&nm_out);

        let cave_a_end = GR4_CAVE_A_VA + GR4_CAVE_A_MAX;
        let cave_b_end = GR4_CAVE_B_VA + GR4_CAVE_B_MAX;
        let mut exports = BTreeMap::new();
        for &name in &GR4_CAVE_EXPORTS {
            let raw =
                syms.get(name)
                    .copied()
                    .ok_or_else(|| CaveBuildError::MissingEntrySymbol {
                        entry: name.to_owned(),
                    })?;
            let addr = raw & !1;
            let in_a = (GR4_CAVE_A_VA..cave_a_end).contains(&addr);
            let in_b = (GR4_CAVE_B_VA..cave_b_end).contains(&addr);
            if !in_a && !in_b {
                return Err(CaveBuildError::InvalidLayout {
                    reason: format!("export `{name}` at {addr:#010x} outside CAVE_A/CAVE_B"),
                });
            }
            exports.insert(name.to_owned(), addr | 1);
        }

        let cave_a_bytes = extract_section(toolchain, &elf_path, ".cave_a", work.path())?;
        let cave_b_bytes = extract_section(toolchain, &elf_path, ".cave_b", work.path())?;
        if cave_a_bytes.is_empty() || cave_a_bytes.len() > GR4_CAVE_A_MAX as usize {
            return Err(CaveBuildError::SizeOutOfBounds {
                entry: ".cave_a".into(),
                size: cave_a_bytes.len(),
                max_size: GR4_CAVE_A_MAX,
            });
        }
        if cave_b_bytes.is_empty() || cave_b_bytes.len() > GR4_CAVE_B_MAX as usize {
            return Err(CaveBuildError::SizeOutOfBounds {
                entry: ".cave_b".into(),
                size: cave_b_bytes.len(),
                max_size: GR4_CAVE_B_MAX,
            });
        }

        Ok(CompiledGr4FrontierCave {
            cave_a_va: GR4_CAVE_A_VA,
            cave_a_sha256: hex_sha256(&cave_a_bytes),
            cave_a_bytes,
            cave_b_va: GR4_CAVE_B_VA,
            cave_b_sha256: hex_sha256(&cave_b_bytes),
            cave_b_bytes,
            exports,
            audit,
        })
    }

    fn extract_section(
        toolchain: &CaveToolchain,
        elf_path: &Path,
        section: &str,
        work_dir: &Path,
    ) -> Result<Vec<u8>, CaveBuildError> {
        let out_path = work_dir.join(format!("{}.bin", section.trim_start_matches('.')));
        let mut copy = Command::new(&toolchain.objcopy);
        copy.arg("-O")
            .arg("binary")
            .arg(format!("--only-section={section}"))
            .arg(elf_path)
            .arg(&out_path);
        run_checked(&mut copy, "llvm-objcopy")?;
        fs::read(&out_path).map_err(|source| CaveBuildError::Io {
            program: format!("read {}", out_path.display()),
            source,
        })
    }

    /// Compiles and links `cpp/gr4_v121_hooks.cpp` (freestanding C++17, soft-float
    /// Thumb-2 `-Oz`, `0` VFP/NEON, `0 B` RW, `0` `__aeabi_*`) against
    /// `ld/gr4_v121_syms.ld` and the 6 Thumb-2 `gr4_cave_*` export addresses.
    pub fn build_gr4_v121_hooks_cave(
        toolchain: &CaveToolchain,
        cave_exports: &BTreeMap<String, u32>,
        cave_va: u32,
        max_size: u32,
    ) -> Result<CompiledGr4HooksCave, CaveBuildError> {
        let mut extra_symbols = BTreeMap::new();
        for &name in &GR4_CAVE_EXPORTS {
            let addr = cave_exports.get(name).copied().ok_or_else(|| {
                CaveBuildError::MissingEntrySymbol {
                    entry: name.to_owned(),
                }
            })?;
            extra_symbols.insert(name.to_owned(), addr | 1);
        }

        let root = hooks_root_dir();
        let spec = CaveBuildSpec {
            sources: vec![gr4_v121_hooks_cpp_path()],
            include_dirs: vec![root.join("cpp")],
            symbol_scripts: vec![gr4_v121_syms_path()],
            extra_symbols,
            defines: vec![("GR_TARGET_GR4".into(), "1".into())],
            entry_symbol: "gr4_hook_init".into(),
            cave_va,
            max_size,
            isa: CaveIsa::Thumb2,
        };

        let (cave, audit_opt) =
            CompiledCave::build_inner(toolchain, &spec, CaveProfile::SoftFloatNoFpuOz, true)?;
        let audit = audit_opt.ok_or_else(|| CaveBuildError::AuditFailed {
            artifact: "gr4_v121_hooks".into(),
            reason: "missing soft-float audit receipt".into(),
        })?;

        let end_va = cave_va + max_size;
        let mut exports = BTreeMap::new();
        for &name in &GR4_HOOK_EXPORTS {
            let raw = cave.symbols.get(name).copied().ok_or_else(|| {
                CaveBuildError::MissingEntrySymbol {
                    entry: name.to_owned(),
                }
            })?;
            let addr = raw & !1;
            if !(cave_va..end_va).contains(&addr) {
                return Err(CaveBuildError::InvalidLayout {
                    reason: format!(
                    "hook export `{name}` at {addr:#010x} outside [{cave_va:#010x}, {end_va:#010x})"
                ),
                });
            }
            exports.insert(name.to_owned(), addr | 1);
        }

        Ok(CompiledGr4HooksCave {
            cave,
            exports,
            audit,
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn synthetic_cave_exports() -> BTreeMap<String, u32> {
            let mut m = BTreeMap::new();
            for (i, &name) in GR4_CAVE_EXPORTS.iter().enumerate() {
                m.insert(name.to_owned(), (GR4_CAVE_A_VA + (i as u32) * 0x10) | 1);
            }
            m
        }

        #[test]
        fn gr4_v121_hooks_compile_soft_float_and_fit_ro_ext_and_standalone_caves() {
            let tc = CaveToolchain::discover().expect("LLVM toolchain");
            let exports = synthetic_cave_exports();

            let ext =
                build_gr4_v121_hooks_cave(&tc, &exports, GR4_HOOKS_RO_EXT_VA, GR4_HOOKS_RO_EXT_MAX)
                    .expect("build GR4 hooks into HOOKS_RO_EXT");
            assert_eq!(ext.exports.len(), GR4_HOOK_EXPORTS.len());
            assert_eq!(ext.audit.rw_bytes, 0);
            assert_eq!(ext.audit.reloc_sections, 0);
            assert_eq!(ext.audit.undef_symbols, 0);
            assert_eq!(ext.audit.vfp_neon_insns, 0);
            assert_eq!(ext.audit.aeabi_refs, 0);
            assert_eq!(ext.audit.trap_insns, 0);
            assert!(ext.audit.dmb_insns >= 5);
            for (&name, &va) in GR4_HOOK_EXPORTS
                .iter()
                .map(|n| (n, ext.exports.get(*n).expect("export")))
            {
                assert_eq!(va & 1, 1, "{name} must carry Thumb bit 0");
            }

            // Also prove standalone linkability into CAVE_B (4,784 B) and CAVE_A (7,680 B)
            // for Stage A telemetry-only / non-co-resident deployment (3 thunks are
            // Thumb-2 -> ARM32 tail-call interworking veneers for `b.w`, since ARMv7
            // has `BLX imm` but no `BX imm`).
            let in_b = build_gr4_v121_hooks_cave(&tc, &exports, GR4_CAVE_B_VA, GR4_CAVE_B_MAX)
                .expect("standalone fit in CAVE_B (4,784 B)");
            assert!(in_b.cave.bytes.len() <= GR4_CAVE_B_MAX as usize);
            assert!(in_b.audit.long_thunks <= 3);

            let mut ext_exports = BTreeMap::new();
            for (i, &name) in GR4_CAVE_EXPORTS.iter().enumerate() {
                ext_exports.insert(name.to_owned(), (GR4_CAVE_B_VA + (i as u32) * 0x10) | 1);
            }
            let in_a = build_gr4_v121_hooks_cave(&tc, &ext_exports, GR4_CAVE_A_VA, GR4_CAVE_A_MAX)
                .expect("standalone fit in CAVE_A (7,680 B)");
            assert!(in_a.cave.bytes.len() <= GR4_CAVE_A_MAX as usize);
            assert!(in_a.audit.long_thunks <= 3);
            eprintln!(
            "gr4_v121_hooks: ext={}B (thunks={}, udiv={}, sdiv={}, dmb={}) in_b={}B (thunks={}) in_a={}B (thunks={})",
            ext.cave.bytes.len(),
            ext.audit.long_thunks,
            ext.audit.udiv_insns,
            ext.audit.sdiv_insns,
            ext.audit.dmb_insns,
            in_b.cave.bytes.len(),
            in_b.audit.long_thunks,
            in_a.cave.bytes.len(),
            in_a.audit.long_thunks,
        );

            // Deterministic byte-identical rebuild.
            let ext2 =
                build_gr4_v121_hooks_cave(&tc, &exports, GR4_HOOKS_RO_EXT_VA, GR4_HOOKS_RO_EXT_MAX)
                    .expect("rebuild GR4 hooks");
            assert_eq!(ext.cave.sha256, ext2.cave.sha256);
        }

        #[test]
        fn gr4_v121_hook_sites_are_aligned_unique_and_valid_sha256() {
            let mut seen = std::collections::BTreeSet::new();
            assert_eq!(GR4_V121_HOOK_SITES.len(), 24);
            for site in GR4_V121_HOOK_SITES {
                assert!(site.va.is_multiple_of(4), "{} unaligned", site.name);
                assert!(
                    (0x5300_8000..0x5440_ce00).contains(&site.va),
                    "{} outside A7RTOS",
                    site.name
                );
                assert!(seen.insert(site.va), "duplicate VA for {}", site.name);
                assert_eq!(site.word_sha256.len(), 64, "{} sha len", site.name);
                assert!(
                    site.word_sha256
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                    "{} sha hex",
                    site.name
                );
            }
        }
    }
}

#[cfg(feature = "std")]
pub use host_build::{
    audit_soft_float_elf, build_gr4_frontier_cave_elf, build_gr4_v121_hooks_cave,
    build_gr4_zaf_conf_neon_cave, gr4_v121_hooks_cpp_path, gr4_v121_ro_caves_ld_path,
    gr4_v121_syms_path, CompiledGr4FrontierCave, CompiledGr4HooksCave, SoftFloatElfAudit,
};
#[cfg(feature = "std")]
pub(crate) use host_build::{check_object_no_aeabi, inspect_elf32_sections};
