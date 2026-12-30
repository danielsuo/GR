//! Deterministic Unicorn 2.1.5 ARMv7-A Cortex-A7 integration suite for the
//! Ricoh GR IV (`KB636`, `v1.21`) real compiled `gr4_v121_frontier_cave.elf`
//! (`CAVE_A` + `CAVE_B`), freestanding C++17 soft-float `H1–H11` hook
//! trampolines, and Stage A `gr4_af_trace_v1` binary telemetry codec.
//!
//! Strictly GR IV `v1.21`, `AP=6` RO (`UC_PROT_READ | UC_PROT_EXEC`), FPU-off
//! (`CPACR.cp10/cp11 = 0`, `FPEXC.EN = 0`), zero `unsafe`, zero proprietary
//! firmware bytes or debug tokens.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::fs;
use std::mem::{offset_of, size_of};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::OnceLock;

use gr_af_core::frontier::{
    FrontierFixedConfig, FrontierPhase49, FrontierTile, FrontierTuneQ, PackedAfCommand,
};
use gr_af_core::readout::VisionPriorQ16;
use gr_af_core::{
    decode_vision_seqlock_q16, frontier_state_bytes, AfStatus, FrameAfCommand, FrontierController,
    FrontierCtx, FrontierFrame, FrontierRung, SensorReadoutMode, VisionSeqlockBox,
    VisionSeqlockRead, PHASE_CORR_TAPS, VISION_SEQLOCK_MAGIC, VISION_SEQLOCK_VERSION,
};
use gr_fw::{
    parse_partitions, run_fence_self_test, verify_unpacked_checksum, PartitionKind,
    PartitionSafetyPolicy, PatchSpec, SafetyViolation,
};
use gr_fw_hooks::gr4_v121::{
    build_gr4_frontier_cave_elf, build_gr4_v121_hooks_cave, CompiledGr4FrontierCave,
    CompiledGr4HooksCave, GR4_ALL_TILES_MASK, GR4_CAVE_A_MAX, GR4_CAVE_A_VA, GR4_CAVE_B_MAX,
    GR4_CAVE_B_VA, GR4_CAVE_EXPORTS, GR4_CORE3_FLAG_HAS_CRC32, GR4_CORE3_FRAME_MAGIC,
    GR4_CORE3_IPC_PAGE_VA, GR4_CORE3_RX_SLOT_VA, GR4_HOOKS_RO_EXT_MAX, GR4_HOOKS_RO_EXT_VA,
    GR4_HOOK_EXPORTS, GR4_HOOK_STATE_BYTES, GR4_HOOK_STATE_VA, GR4_MAX_COLD_PPS, GR4_MAX_WARM_PPS,
    GR4_PRE_S1_MAX_DUTY_MS, GR4_PRE_S1_WINDOW_MS, GR4_TRACE_V1_MAGIC, GR4_TRACE_V1_RECORD_LEN,
    GR4_TRACE_V1_RING_HEADER_LEN, GR4_TRACE_V1_RING_MAGIC, GR4_TRACE_V1_SAD_TAPS,
    GR4_TRACE_V1_VERSION, GR4_V121_HOOK_SITES, GR4_VA_ALC_GET_DIR_DIFF, GR4_VA_ALC_GET_MAX_PPS,
    GR4_VA_ALC_MOVE_FOCUS, GR4_VA_ALC_SET_CTRL_MODE, GR4_VA_ALC_SET_NO_OVERSHOOT,
    GR4_VA_ALC_STOP_FOCUS, GR4_VA_CVCS_DEFECT_MODE, GR4_VA_CVCS_IS_CAF_SM,
    GR4_VA_LVC_COMPLETION_ACK, GR4_VA_LVC_REQ_MODE_SWITCH, GR4_VA_LVC_REVERT_BL,
    GR4_VA_LVC_SWITCH_LV, GR4_VA_ZAF_GATE_CALL_1, GR4_VA_ZAF_GATE_CALL_2,
};
use gr_fw_hooks::{CaveIsa, CaveToolchain};
use gr_sim_cpu_rtos::gr4_trace::{
    TRACE_FLAG_H9_BYPASSED, TRACE_FLAG_HAS_LOCK, TRACE_FLAG_HAS_S1, TRACE_FLAG_HAS_S2,
    TRACE_FLAG_IN_MOTION, TRACE_FLAG_PRE_S1,
};
use gr_sim_cpu_rtos::{
    crc32_ieee, decode_trace_ring, decode_trace_stream, encode_branch_link, firmware_dir_from_env,
    sha256_hex, A7RtosImage, A7RtosLayout, AddrRange, CallSpec, EmuError, FirmwareModel,
    Gr4AfTraceV1, MemoryFaultKind, MmioStub, PatchError, PatchOverlay, RtosHarness, StubAction,
    TraceDecodeError, GR_FW_DIR_ENV, PAGE_SIZE,
};
use unicorn_engine::unicorn_const::uc_error;

const ARM_BX_LR: u32 = 0xe12f_ff1e;
const PROBE_PAGE_VA: u32 = 0x5442_0000;
const ZWD_POOL_VA: u32 = 0x5cd2_0000;
const ZWD_POOL_SIZE: u32 = 0x0012_0000;

const FAKE_ALC_VA: u32 = 0x5f13_e000;
const FAKE_LVC_VA: u32 = 0x5f13_e100;

// C++ `Gr4HookState` field offsets (matched to `gr4_v121_hooks_abi.hpp`).
const HS_ENABLED: u32 = 0;
const HS_L1_UNLOCKED: u32 = 1;
const HS_S1_ACTIVE: u32 = 2;
const HS_ACTIVE_SM: u32 = 4;
const HS_ACTIVE_SVR: u32 = 5;
const HS_PDAF_ACTIVE: u32 = 6;
const HS_FOCUS_CTRL_MODE: u32 = 7;
const HS_LAST_APPROACH_DIR: u32 = 8;
const HS_OVERSHOOT_DISABLED: u32 = 9;
const HS_H9_STATE: u32 = 12;
const HS_H9_S2_HELD: u32 = 13;
const HS_H9_REQ_PREVIEW_REVERT: u32 = 14;
const HS_TS_FLAGS: u32 = 15;
const HS_CORE3_STATUS: u32 = 16;
const HS_CORE3_LAST_ATTEMPTS: u32 = 18;
const HS_CORE3_TILE_MASK: u32 = 20;
const HS_PRE_S1_USED_MS: u32 = 26;
const HS_SOFT_MIN: u32 = 32;
const HS_SOFT_MAX: u32 = 36;
const HS_NOW_MS: u32 = 64;
const HS_NOW_US: u32 = 68;
const HS_S1_TS_US: u32 = 72;
const HS_LOCK_TS_US: u32 = 76;
const HS_S2_TS_US: u32 = 80;
const HS_PRE_S1_LOCKOUTS: u32 = 100;
const HS_PRE_S1_MODE_CLAMPS: u32 = 104;
const HS_H9_ACK_COUNT: u32 = 120;
const HS_H9_REVERT_COUNT: u32 = 124;
const HS_H9_ABORT_COUNT: u32 = 128;
const HS_H9_DUP_SUPPRESSED: u32 = 132;

// `LensFocusControl` offsets (matched to `gr4_v121_hooks_abi.hpp`).
const LFC_HARD_MIN: u32 = 0x80;
const LFC_BASE_MIN: u32 = 0x88;
const LFC_SOFT_MIN: u32 = 0x8c;
const LFC_BASE_MAX: u32 = 0x90;
const LFC_SOFT_MAX: u32 = 0x94;
const LFC_HARD_MAX: u32 = 0x98;
const LFC_CUR_PULSE: u32 = 0xb8;
const LFC_DRIVE_MODE: u32 = 0xc5;
const LFC_BUSY: u32 = 0xcc;
const LFC_STOP_REQ: u32 = 0xe8;
const LFC_REPLAN_REQ: u32 = 0xe9;
const LFC_REPLAN_PPS: u32 = 0xea;
const LFC_REPLAN_REM: u32 = 0xec;
const LFC_REPLAN_SNAP: u32 = 0xf0;
const LFC_REPLAN_STATE: u32 = 0xf4;
const LFC_OVERSHOOT_PLS: u32 = 0x188;
const LFC_GATE_1D3: u32 = 0x1d3;
const LFC_SKIP_CLAMP: u32 = 0x1d6;
const LFC_CUR_DIR: u32 = 0x1dc;
const LFC_OVERSHOOT_ACT: u32 = 0x1ec;
const LFC_REM_PLS: u32 = 0x248;

struct BuiltArtifacts {
    frontier: CompiledGr4FrontierCave,
    hooks_ext: CompiledGr4HooksCave,
    hooks_in_cave_b: CompiledGr4HooksCave,
}

static ARTIFACTS: OnceLock<Result<BuiltArtifacts, String>> = OnceLock::new();

fn artifacts() -> &'static BuiltArtifacts {
    ARTIFACTS
        .get_or_init(|| {
            let tc = CaveToolchain::discover().map_err(|e| format!("toolchain: {e}"))?;
            let ws_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../..")
                .canonicalize()
                .map_err(|e| format!("workspace root: {e}"))?;
            let frontier = build_gr4_frontier_cave_elf(&tc, &ws_root)
                .map_err(|e| format!("gr4_v121_frontier_cave.elf: {e}"))?;
            let hooks_ext = build_gr4_v121_hooks_cave(
                &tc,
                &frontier.exports,
                GR4_HOOKS_RO_EXT_VA,
                GR4_HOOKS_RO_EXT_MAX,
            )
            .map_err(|e| format!("hooks_ext: {e}"))?;
            let hooks_in_cave_b =
                build_gr4_v121_hooks_cave(&tc, &frontier.exports, GR4_CAVE_B_VA, GR4_CAVE_B_MAX)
                    .map_err(|e| format!("hooks_in_cave_b: {e}"))?;
            Ok(BuiltArtifacts {
                frontier,
                hooks_ext,
                hooks_in_cave_b,
            })
        })
        .as_ref()
        .unwrap_or_else(|e| panic!("failed to build GR4 M2E artifacts: {e}"))
}

fn hook_state_range() -> AddrRange {
    AddrRange::new(
        GR4_HOOK_STATE_VA,
        GR4_HOOK_STATE_VA + GR4_HOOK_STATE_BYTES as u32,
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum StockEvent {
    MoveFocus {
        alc: u32,
        owner: u32,
        steps: u16,
        pps: u16,
        dir: u32,
    },
    StopFocus {
        alc: u32,
        owner: u32,
    },
    SetNoOvershoot {
        alc: u32,
        disable: u32,
    },
    SetCtrlMode {
        alc: u32,
        mode: u16,
    },
    GetMaxPps {
        alc: u32,
    },
    GetDirDiff {
        alc: u32,
        pps: u16,
    },
    CompletionAck {
        lvc: u32,
        ok: u32,
        arg2: u32,
    },
    RequestModeSwitch {
        lvc: u32,
        r1: u32,
        r2: u32,
        r3: u32,
    },
    SwitchLiveView,
    IsCafSm {
        cvcs: u32,
    },
    ConvertDefectMode {
        cvcs: u32,
        sm: u32,
    },
}

struct StubLog {
    events: Vec<StockEvent>,
    stock_max_pps: u16,
    base_dir_diff: i16,
    stock_is_caf_ret: u32,
    move_focus_ret: u32,
}

impl Default for StubLog {
    fn default() -> Self {
        Self {
            events: Vec::new(),
            stock_max_pps: GR4_MAX_WARM_PPS,
            base_dir_diff: 5,
            stock_is_caf_ret: 1,
            // Literal GR IV v1.21 `AfLensControl_MoveFocus` (0x5360e2e8): 1 = OK, 0 = FAIL.
            move_focus_ret: 1,
        }
    }
}

fn write_lfc_stops(h: &mut RtosHarness, lfc_va: u32, stops: [i32; 6]) {
    let [hmin, bmin, smin, smax, bmax, hmax] = stops;
    h.write_u32(lfc_va + LFC_HARD_MIN, hmin as u32).unwrap();
    h.write_u32(lfc_va + LFC_BASE_MIN, bmin as u32).unwrap();
    h.write_u32(lfc_va + LFC_SOFT_MIN, smin as u32).unwrap();
    h.write_u32(lfc_va + LFC_BASE_MAX, bmax as u32).unwrap();
    h.write_u32(lfc_va + LFC_SOFT_MAX, smax as u32).unwrap();
    h.write_u32(lfc_va + LFC_HARD_MAX, hmax as u32).unwrap();
}

fn synthetic_gr4_cave_layout() -> A7RtosLayout {
    A7RtosLayout {
        name: "gr4_v121_synth_stub",
        base_va: 0x5300_0000,
        image_size: 0x0000_8000,
        text_end_va: 0x5300_8000,
        data_lma_va: 0x5300_8000,
        data_vma_va: 0x5500_0000,
        data_size: 0,
        bss_range: None,
        allowed_text_patch: AddrRange::new(0x5300_0d50, 0x5300_8000),
        forbidden_zones: vec![
            (
                "boot_vectors_and_header",
                AddrRange::new(0x5300_0000, 0x5300_0d50),
            ),
            (
                "firmware_id_header",
                AddrRange::new(0x5300_2000, 0x5300_2200),
            ),
            (
                "l1_mmu_translation_table",
                AddrRange::new(0x5300_4000, 0x5300_8000),
            ),
        ],
        cave_windows: vec![
            AddrRange::new(GR4_CAVE_B_VA, GR4_CAVE_B_VA + GR4_CAVE_B_MAX),
            AddrRange::new(GR4_CAVE_A_VA, GR4_CAVE_A_VA + GR4_CAVE_A_MAX),
        ],
        cpu_mhz: 800,
    }
}

fn install_stock_stubs(h: &mut RtosHarness, log: &Rc<RefCell<StubLog>>, stub_is_caf: bool) {
    let l = Rc::clone(log);
    h.register_stub(
        GR4_VA_ALC_MOVE_FOCUS,
        "AfLensControl_MoveFocus",
        StubAction::CallbackWithStack(Rc::new(move |r, sp0| {
            let mut st = l.borrow_mut();
            st.events.push(StockEvent::MoveFocus {
                alc: r[0],
                owner: r[1],
                steps: r[2] as u16,
                pps: r[3] as u16,
                dir: sp0,
            });
            st.move_focus_ret
        })),
    );
    let l = Rc::clone(log);
    h.register_stub(
        GR4_VA_ALC_STOP_FOCUS,
        "AfLensControl_StopFocus",
        StubAction::Callback(Rc::new(move |r| {
            l.borrow_mut().events.push(StockEvent::StopFocus {
                alc: r[0],
                owner: r[1],
            });
            0
        })),
    );
    let l = Rc::clone(log);
    h.register_stub(
        GR4_VA_ALC_SET_NO_OVERSHOOT,
        "AfLensControl_SetNoOvershoot",
        StubAction::Callback(Rc::new(move |r| {
            l.borrow_mut().events.push(StockEvent::SetNoOvershoot {
                alc: r[0],
                disable: r[1],
            });
            0
        })),
    );
    let l = Rc::clone(log);
    h.register_stub(
        GR4_VA_ALC_SET_CTRL_MODE,
        "AfLensControl_SetFocusCtrlMode",
        StubAction::Callback(Rc::new(move |r| {
            l.borrow_mut().events.push(StockEvent::SetCtrlMode {
                alc: r[0],
                mode: r[1] as u16,
            });
            0
        })),
    );
    let l = Rc::clone(log);
    h.register_stub(
        GR4_VA_ALC_GET_MAX_PPS,
        "AfLensControl_GetMaxFocusPps",
        StubAction::Callback(Rc::new(move |r| {
            let mut st = l.borrow_mut();
            st.events.push(StockEvent::GetMaxPps { alc: r[0] });
            u32::from(st.stock_max_pps)
        })),
    );
    let l = Rc::clone(log);
    h.register_stub(
        GR4_VA_ALC_GET_DIR_DIFF,
        "AfLensControl_GetDirDiff",
        StubAction::Callback(Rc::new(move |r| {
            let pps = r[1] as u16;
            let mut st = l.borrow_mut();
            st.events.push(StockEvent::GetDirDiff { alc: r[0], pps });
            let lag = if pps >= 2500 {
                2
            } else if pps >= 2200 {
                1
            } else {
                0
            };
            (st.base_dir_diff + lag) as u16 as u32
        })),
    );
    let l = Rc::clone(log);
    h.register_stub(
        GR4_VA_LVC_COMPLETION_ACK,
        "LiveViewControl_CompletionAck",
        StubAction::Callback(Rc::new(move |r| {
            l.borrow_mut().events.push(StockEvent::CompletionAck {
                lvc: r[0],
                ok: r[1],
                arg2: r[2],
            });
            0
        })),
    );
    let l = Rc::clone(log);
    h.register_stub(
        GR4_VA_LVC_REQ_MODE_SWITCH,
        "LiveViewControl_RequestModeSwitch",
        StubAction::Callback(Rc::new(move |r| {
            l.borrow_mut().events.push(StockEvent::RequestModeSwitch {
                lvc: r[0],
                r1: r[1],
                r2: r[2],
                r3: r[3],
            });
            0
        })),
    );
    let l = Rc::clone(log);
    h.register_stub(
        GR4_VA_LVC_SWITCH_LV,
        "LiveViewControl_SwitchLiveView",
        StubAction::Callback(Rc::new(move |_| {
            l.borrow_mut().events.push(StockEvent::SwitchLiveView);
            0
        })),
    );
    if stub_is_caf {
        let l = Rc::clone(log);
        h.register_stub(
            GR4_VA_CVCS_IS_CAF_SM,
            "Cvcs_IsContrastAfSensorMode",
            StubAction::Callback(Rc::new(move |r| {
                let mut st = l.borrow_mut();
                st.events.push(StockEvent::IsCafSm { cvcs: r[0] });
                st.stock_is_caf_ret
            })),
        );
    }
    let l = Rc::clone(log);
    h.register_stub(
        GR4_VA_CVCS_DEFECT_MODE,
        "Cvcs_ConvertDefectReadoutMode",
        StubAction::Callback(Rc::new(move |r| {
            l.borrow_mut().events.push(StockEvent::ConvertDefectMode {
                cvcs: r[0],
                sm: r[1],
            });
            if r[1] == 9 {
                1
            } else {
                0
            }
        })),
    );
}

fn new_synth_harness(map_ipc_rw: bool) -> (RtosHarness, Rc<RefCell<StubLog>>) {
    let art = artifacts();
    let stock = A7RtosImage::from_synthetic(synthetic_gr4_cave_layout(), vec![0u8; 0x8000]);
    let mut ov = PatchOverlay::new();
    ov.add_cave_bytes(
        "gr4_frontier_cave_b",
        GR4_CAVE_B_VA,
        art.frontier.cave_b_bytes.clone(),
    );
    ov.add_cave_bytes(
        "gr4_frontier_cave_a",
        GR4_CAVE_A_VA,
        art.frontier.cave_a_bytes.clone(),
    );
    let applied = ov.apply(&stock).expect("splice CAVE_A + CAVE_B");

    let mut h = RtosHarness::new_fpu_disabled(applied.image).expect("FPU-off Unicorn harness");
    h.map_rx_region(
        GR4_HOOKS_RO_EXT_VA,
        GR4_HOOKS_RO_EXT_MAX,
        &art.hooks_ext.cave.bytes,
    )
    .expect("map HOOKS_RO_EXT RX");

    // Map minimal 4 KiB RX stub pages for the stock GR IV v1.21 ARM32 targets.
    let mut bx_page = vec![0u8; PAGE_SIZE as usize];
    for chunk in bx_page.as_chunks_mut::<4>().0 {
        *chunk = ARM_BX_LR.to_le_bytes();
    }
    let pages: BTreeSet<u32> = [
        GR4_VA_ALC_MOVE_FOCUS,
        GR4_VA_LVC_SWITCH_LV,
        GR4_VA_LVC_COMPLETION_ACK,
        GR4_VA_LVC_REVERT_BL,
        GR4_VA_ZAF_GATE_CALL_1,
        GR4_VA_ZAF_GATE_CALL_2,
        GR4_VA_CVCS_IS_CAF_SM,
        GR4_VA_CVCS_DEFECT_MODE,
    ]
    .into_iter()
    .map(|va| va & !(PAGE_SIZE - 1))
    .collect();
    for page in pages {
        h.map_rx_region(page, PAGE_SIZE, &bx_page)
            .expect("map stock stub RX page");
    }

    if map_ipc_rw {
        h.map_rw_region(GR4_CORE3_IPC_PAGE_VA, PAGE_SIZE)
            .expect("map 0x50ac0000 IPC RW");
    }

    let log = Rc::new(RefCell::new(StubLog::default()));
    install_stock_stubs(&mut h, &log, true);
    (h, log)
}

// =============================================================================
// Zero-`unsafe` 32-bit ARMv7 little-endian C-ABI encoders
// =============================================================================

fn put_u16(b: &mut [u8], off: usize, v: u16) {
    b[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn put_u32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn encode_cfg(cfg: &FrontierFixedConfig) -> [u8; 22] {
    let mut b = [0u8; 22];
    let t = &cfg.tune;
    put_u16(&mut b, 0, t.pooled_c_q6);
    put_u16(&mut b, 2, t.tile_c_q6);
    put_u16(&mut b, 4, t.cdaf_prom_q6);
    put_u16(&mut b, 6, t.slew_damp_q8);
    put_u16(&mut b, 8, t.stack_scale_q8);
    b[10] = t.sprt_lock_q8;
    b[11] = t.periodic_sec_q8;
    b[12] = t.fg_ratio_q8;
    b[13] = t.flyby_step_p;
    b[14] = t.sm23_ev_q4 as u8;
    b[15] = t.kalman_gate_q6;
    b[16] = t.kalman_lead_q7;
    b[18] = cfg.alpha_q8;
    b[19] = cfg.rung as u8;
    b[20] = u8::from(cfg.cold_temp);
    b
}

fn encode_ctx(ctx: &FrontierCtx) -> [u8; 8] {
    let mut b = [0u8; 8];
    put_u16(&mut b, 0, ctx.inf_pulse as u16);
    put_u16(&mut b, 2, ctx.max_scan_opt as u16);
    put_u16(&mut b, 4, ctx.s2_lag_q2);
    b[6] = u8::from(ctx.macro_mode);
    b[7] = u8::from(ctx.l1_unlocked);
    b
}

fn encode_zaf(z: &FrontierPhase49) -> [u8; 168] {
    let mut b = [0u8; 168];
    for (i, &tap) in z.taps_q10.iter().enumerate() {
        put_u16(&mut b, i * 2, tap as u16);
    }
    put_u32(&mut b, 100, z.valid_lo);
    put_u32(&mut b, 104, z.valid_hi);
    put_u16(&mut b, 108, z.tap_sd_q10);
    put_u16(&mut b, 110, z.lag_step_q2);
    put_u16(&mut b, 112, z.pooled_dz_q2 as u16);
    put_u16(&mut b, 114, z.pooled_sig_q2);
    put_u16(&mut b, 116, z.pooled_c_q6);
    b[118] = z.sec_q8;
    b[119] = z.sat_q8;
    b[120] = z.asym_q8;
    b[121] = z.stacked_slots;
    for i in 0..9 {
        put_u16(&mut b, 122 + i * 2, z.tile_dz_q2[i] as u16);
        put_u16(&mut b, 140 + i * 2, z.tile_c_q6[i]);
        b[158 + i] = z.tile_pkr_q8[i];
    }
    b
}

fn encode_frame_arm32(fr: &FrontierFrame<'_>, zaf_va: u32) -> [u8; 160] {
    let mut b = [0u8; 160];
    put_u32(&mut b, 0, fr.timestamp_q2 as u32);
    put_u32(&mut b, 4, fr.cdaf_hi);
    put_u32(&mut b, 8, fr.cdaf_lo);
    put_u32(&mut b, 12, fr.cdaf_sd);
    put_u32(&mut b, 16, fr.cdaf_subj_hi);
    put_u32(&mut b, 20, fr.cdaf_subj_sd);
    put_u16(&mut b, 24, fr.frame_age_q2);
    put_u16(&mut b, 26, fr.cdaf_luma_q14);
    put_u16(&mut b, 28, fr.commanded_pulse as u16);
    put_u16(&mut b, 30, fr.ev_q4 as u16);
    put_u16(&mut b, 32, fr.gyro_q8);
    put_u16(&mut b, 34, fr.blur_q2);
    put_u16(&mut b, 36, fr.subj_tile_mask);
    b[38] = fr.shooting_ap_q4;
    b[39] = fr.n_tiles;
    b[40] = u8::from(fr.motor_near);
    b[41] = fr.sensor_mode as u8;
    b[42] = fr.svr;
    b[43] = u8::from(fr.pdaf_enabled);
    b[44] = u8::from(fr.is_pre_s1_cached);
    b[45] = fr.subj_conf_q8;
    b[46] = fr.subj_height_q8;
    b[47] = u8::from(fr.subj_is_head);
    for (i, t) in fr.tiles.iter().enumerate() {
        let off = 48 + i * 12;
        put_u16(&mut b, off, t.defocus_q2 as u16);
        put_u16(&mut b, off + 2, t.sigma_q2);
        put_u16(&mut b, off + 4, t.contrast_q6);
        b[off + 6] = t.pkr_q8;
        b[off + 7] = t.conf_q8;
        b[off + 8] = t.hv_q8;
        b[off + 9] = t.roi_w_q6;
        b[off + 10] = t.zone_id;
        b[off + 11] = t.flags;
    }
    put_u32(&mut b, 156, if fr.zaf.is_some() { zaf_va } else { 0 });
    b
}

fn encode_seqlock_wire(pkt: &VisionSeqlockRead, with_crc: bool) -> [u8; 128] {
    let mut b = [0u8; 128];
    put_u32(&mut b, 0, pkt.seq_before);
    put_u32(&mut b, 4, pkt.magic);
    put_u32(&mut b, 8, pkt.version);
    put_u32(&mut b, 12, pkt.src_frame_id);
    put_u32(&mut b, 16, pkt.n_boxes);
    let flags = if with_crc {
        pkt.flags | GR4_CORE3_FLAG_HAS_CRC32
    } else {
        pkt.flags
    };
    put_u32(&mut b, 20, flags);
    for (i, bx) in pkt.boxes.iter().enumerate() {
        let off = 24 + i * 16;
        put_u16(&mut b, off, bx.x0_q16);
        put_u16(&mut b, off + 2, bx.y0_q16);
        put_u16(&mut b, off + 4, bx.x1_q16);
        put_u16(&mut b, off + 6, bx.y1_q16);
        put_u16(&mut b, off + 8, bx.score_q15);
        b[off + 10] = bx.cls;
        b[off + 11] = bx.track_id;
        put_u16(&mut b, off + 12, bx.vx_q15 as u16);
        put_u16(&mut b, off + 14, bx.vy_q15 as u16);
    }
    if with_crc {
        let crc = crc32_ieee(&b[4..88]);
        put_u32(&mut b, 88, crc);
    }
    b
}

fn encode_h11_req(
    cur_frame_id: u32,
    min_score_q15: u16,
    fast_pan: bool,
    roi: [u16; 4],
) -> [u8; 16] {
    let mut b = [0u8; 16];
    put_u32(&mut b, 0, cur_frame_id);
    put_u16(&mut b, 4, min_score_q15);
    b[6] = u8::from(fast_pan);
    for (i, &v) in roi.iter().enumerate() {
        put_u16(&mut b, 8 + i * 2, v);
    }
    b
}

fn init_hook_and_ctrl(
    h: &mut RtosHarness,
    cfg: &FrontierFixedConfig,
    ctx: &FrontierCtx,
) -> AddrRange {
    let art = artifacts();
    let need = frontier_state_bytes() as u32;
    let ctrl = h.alloc_scratch(need, 8).expect("alloc zeroed ctrl DRAM");
    let cfg_r = h
        .alloc_scratch_init(&encode_cfg(cfg), 4)
        .expect("alloc cfg");
    let ctx_r = h
        .alloc_scratch_init(&encode_ctx(ctx), 4)
        .expect("alloc ctx");
    let out = h
        .call(
            &CallSpec::new(
                art.hooks_ext.export_va("gr4_hook_init").unwrap(),
                [GR4_HOOK_STATE_VA, ctrl.start, need, cfg_r.start],
            )
            .with_stack_args(vec![ctx_r.start])
            .with_allowed_writes(vec![hook_state_range(), ctrl]),
        )
        .expect("gr4_hook_init");
    assert_eq!(out.r0, 0, "gr4_hook_init status");
    ctrl
}

fn default_cfg(rung: FrontierRung, cold_temp: bool) -> FrontierFixedConfig {
    FrontierFixedConfig {
        tune: FrontierTuneQ::DEFAULT,
        alpha_q8: 140,
        rung,
        cold_temp,
    }
}

fn empty_phase49() -> FrontierPhase49 {
    FrontierPhase49 {
        taps_q10: [0; PHASE_CORR_TAPS],
        valid_lo: 0,
        valid_hi: 0,
        tap_sd_q10: 64,
        lag_step_q2: 112,
        pooled_dz_q2: 0,
        pooled_sig_q2: 400,
        pooled_c_q6: 0,
        sec_q8: 0,
        sat_q8: 0,
        asym_q8: 0,
        stacked_slots: 1,
        tile_dz_q2: [0; 9],
        tile_c_q6: [0; 9],
        tile_pkr_q8: [0; 9],
    }
}

#[derive(Clone, Copy)]
struct FrameSpec {
    ts_q2: i32,
    pulse: i16,
    true_p: i16,
    near: bool,
    ev_q4: i16,
    pdaf_on: bool,
    cached: bool,
    mode: SensorReadoutMode,
    svr: u8,
    stacked: u8,
    subj_mask: u16,
    gyro_q8: u16,
}

fn make_frame<'a>(zaf_buf: &'a mut FrontierPhase49, sp: FrameSpec) -> FrontierFrame<'a> {
    let err_q2 = (i32::from(sp.true_p) - i32::from(sp.pulse)) * 29;
    let bright = sp.ev_q4 >= 32;
    let sig_q2 = if bright {
        20
    } else {
        72 / u16::from(sp.stacked.clamp(1, 4)).min(2)
    };
    let c_q6 = if !sp.pdaf_on {
        0
    } else if bright {
        980
    } else {
        260 + u16::from(sp.stacked) * 40
    };
    let mut tiles = [FrontierTile::ZERO; 9];
    for (i, t) in tiles.iter_mut().enumerate() {
        *t = FrontierTile {
            defocus_q2: err_q2.clamp(-8_000, 8_000) as i16,
            sigma_q2: sig_q2,
            contrast_q6: c_q6,
            pkr_q8: if sp.pdaf_on { 215 } else { 0 },
            conf_q8: if sp.pdaf_on { 220 } else { 0 },
            hv_q8: if sp.pdaf_on { 176 } else { 12 },
            roi_w_q6: if i == 4 { 96 } else { 64 },
            zone_id: i as u8,
            flags: if sp.pdaf_on { 0x03 } else { 0x00 },
        };
    }
    let step_q2 = 112i32;
    for (ti, slot) in zaf_buf.taps_q10.iter_mut().enumerate() {
        let d = ((ti as i32 - 24) * step_q2 - err_q2).abs();
        *slot = (860 - ((d * 5) >> 1)).max(0) as i16;
    }
    zaf_buf.valid_lo = u32::MAX;
    zaf_buf.valid_hi = (1u32 << (PHASE_CORR_TAPS - 32)) - 1;
    zaf_buf.tap_sd_q10 = if bright { 36 } else { 88 };
    zaf_buf.lag_step_q2 = step_q2 as u16;
    zaf_buf.pooled_dz_q2 = err_q2.clamp(-8_000, 8_000) as i16;
    zaf_buf.pooled_sig_q2 = sig_q2;
    zaf_buf.pooled_c_q6 = c_q6;
    zaf_buf.sec_q8 = 90;
    zaf_buf.sat_q8 = 8;
    zaf_buf.asym_q8 = 12;
    zaf_buf.stacked_slots = sp.stacked;
    for (i, tile) in tiles.iter().enumerate() {
        zaf_buf.tile_dz_q2[i] = tile.defocus_q2;
        zaf_buf.tile_c_q6[i] = tile.contrast_q6;
        zaf_buf.tile_pkr_q8[i] = tile.pkr_q8;
    }
    let adz = (err_q2.abs() >> 2) as u32;
    let fv_hi = 180_000_000u32 / (1 + (adz * adz) / 2_500) + 1_000;
    let fv_lo = 120_000_000u32 / (1 + (adz * adz) / 16_000) + 400;
    FrontierFrame {
        timestamp_q2: sp.ts_q2,
        cdaf_hi: fv_hi,
        cdaf_lo: fv_lo,
        cdaf_sd: 320_000,
        cdaf_subj_hi: fv_hi,
        cdaf_subj_sd: 420_000,
        frame_age_q2: if sp.cached { 36 } else { 10 },
        cdaf_luma_q14: if bright { 8_192 } else { 1_024 },
        commanded_pulse: if sp.near { sp.pulse } else { sp.pulse - 10 },
        ev_q4: sp.ev_q4,
        gyro_q8: sp.gyro_q8,
        blur_q2: 0,
        subj_tile_mask: sp.subj_mask,
        shooting_ap_q4: 45,
        n_tiles: if sp.pdaf_on { 9 } else { 0 },
        motor_near: sp.near,
        sensor_mode: sp.mode,
        svr: sp.svr,
        pdaf_enabled: sp.pdaf_on,
        is_pre_s1_cached: sp.cached,
        subj_conf_q8: if sp.subj_mask != GR4_ALL_TILES_MASK {
            210
        } else {
            0
        },
        subj_height_q8: if sp.subj_mask != GR4_ALL_TILES_MASK {
            52
        } else {
            0
        },
        subj_is_head: sp.subj_mask != GR4_ALL_TILES_MASK,
        tiles,
        zaf: sp.pdaf_on.then_some(&*zaf_buf),
    }
}

fn sample_seqlock_pkt() -> VisionSeqlockRead {
    let zero_box = VisionSeqlockBox {
        x0_q16: 0,
        y0_q16: 0,
        x1_q16: 0,
        y1_q16: 0,
        score_q15: 0,
        cls: 0,
        track_id: 0,
        vx_q15: 0,
        vy_q15: 0,
    };
    VisionSeqlockRead {
        seq_before: 12,
        seq_after: 12,
        magic: VISION_SEQLOCK_MAGIC,
        version: VISION_SEQLOCK_VERSION,
        src_frame_id: 200,
        n_boxes: 1,
        flags: 0,
        boxes: [
            VisionSeqlockBox {
                x0_q16: 32_112,
                y0_q16: 32_112,
                x1_q16: 33_423,
                y1_q16: 33_423,
                score_q15: 25_200,
                cls: 0,
                track_id: 7,
                vx_q15: 0,
                vy_q15: 0,
            },
            zero_box,
            zero_box,
            zero_box,
        ],
    }
}

fn verify_caves_intact(h: &RtosHarness) {
    let art = artifacts();
    let a = h
        .read_bytes(GR4_CAVE_A_VA, art.frontier.cave_a_bytes.len())
        .unwrap();
    let b = h
        .read_bytes(GR4_CAVE_B_VA, art.frontier.cave_b_bytes.len())
        .unwrap();
    let ext = h
        .read_bytes(GR4_HOOKS_RO_EXT_VA, art.hooks_ext.cave.bytes.len())
        .unwrap();
    assert_eq!(sha256_hex(&a), art.frontier.cave_a_sha256);
    assert_eq!(sha256_hex(&b), art.frontier.cave_b_sha256);
    assert_eq!(sha256_hex(&ext), art.hooks_ext.cave.sha256);
}

// =============================================================================
// 1. ELF/ISA audit & C-ABI layout proof
// =============================================================================

#[test]
fn abi_layout_and_cave_elf_audit() {
    let art = artifacts();
    assert!(art.frontier.cave_a_bytes.len() <= GR4_CAVE_A_MAX as usize);
    assert!(art.frontier.cave_b_bytes.len() <= GR4_CAVE_B_MAX as usize);
    assert!(art.hooks_ext.cave.bytes.len() <= GR4_HOOKS_RO_EXT_MAX as usize);
    assert!(art.hooks_in_cave_b.cave.bytes.len() <= GR4_CAVE_B_MAX as usize);
    assert_eq!(art.frontier.exports.len(), GR4_CAVE_EXPORTS.len());
    assert_eq!(art.hooks_ext.exports.len(), GR4_HOOK_EXPORTS.len());

    for audit in [
        &art.frontier.audit,
        &art.hooks_ext.audit,
        &art.hooks_in_cave_b.audit,
    ] {
        assert_eq!(audit.rw_bytes, 0);
        assert_eq!(audit.reloc_sections, 0);
        assert_eq!(audit.undef_symbols, 0);
        assert_eq!(audit.vfp_neon_insns, 0);
        assert_eq!(audit.aeabi_refs, 0);
        assert_eq!(audit.trap_insns, 0);
    }

    // Verify pointer-free Rust #[repr(C)] sizes/offsets match C++ static_asserts.
    assert_eq!(size_of::<PackedAfCommand>(), 8);
    assert_eq!(size_of::<FrontierTuneQ>(), 18);
    assert_eq!(size_of::<FrontierFixedConfig>(), 22);
    assert_eq!(offset_of!(FrontierFixedConfig, cold_temp), 20);
    assert_eq!(size_of::<FrontierCtx>(), 8);
    assert_eq!(offset_of!(FrontierCtx, l1_unlocked), 7);
    assert_eq!(size_of::<FrontierTile>(), 12);
    assert_eq!(size_of::<FrontierPhase49>(), 168);
    assert_eq!(offset_of!(FrontierPhase49, valid_lo), 100);
    assert_eq!(offset_of!(FrontierPhase49, tile_dz_q2), 122);
    assert_eq!(offset_of!(FrontierPhase49, tile_pkr_q8), 158);
    assert_eq!(offset_of!(FrontierFrame<'static>, tiles), 48);
    assert_eq!(offset_of!(FrontierFrame<'static>, tiles) + 9 * 12, 156);
    assert_eq!(size_of::<VisionSeqlockBox>(), 16);
    assert_eq!(size_of::<VisionSeqlockRead>(), 92);
    assert_eq!(offset_of!(VisionSeqlockRead, magic), 8);
    assert_eq!(offset_of!(VisionSeqlockRead, boxes), 28);
    assert_eq!(size_of::<VisionPriorQ16>(), 20);

    let (mut h, _) = new_synth_harness(false);
    let sb_va = *art.frontier.exports.get("af_frontier_state_bytes").unwrap();
    let out = h
        .call(&CallSpec::new(sb_va, [0; 4]))
        .expect("af_frontier_state_bytes");
    assert_eq!(out.r0 as usize, frontier_state_bytes());
    assert!(out.r0 <= 512);

    eprintln!(
        "GR4_M2E_AUDIT: CAVE_A={}/{}B ({}) CAVE_B={}/{}B ({}) elf={} \
         HOOKS_EXT={}/{}B ({}, thunks={}, udiv={}, sdiv={}, dmb={}) \
         HOOKS_STANDALONE_B={}/{}B state={}B",
        art.frontier.cave_a_bytes.len(),
        GR4_CAVE_A_MAX,
        &art.frontier.cave_a_sha256[..16],
        art.frontier.cave_b_bytes.len(),
        GR4_CAVE_B_MAX,
        &art.frontier.cave_b_sha256[..16],
        &art.frontier.audit.elf_sha256[..16],
        art.hooks_ext.cave.bytes.len(),
        GR4_HOOKS_RO_EXT_MAX,
        &art.hooks_ext.cave.sha256[..16],
        art.hooks_ext.audit.long_thunks,
        art.hooks_ext.audit.udiv_insns,
        art.hooks_ext.audit.sdiv_insns,
        art.hooks_ext.audit.dmb_insns,
        art.hooks_in_cave_b.cave.bytes.len(),
        GR4_CAVE_B_MAX,
        out.r0,
    );
}

// =============================================================================
// 2. Strict AP=6 RO (UC_ERR_WRITE_PROT), FPU-off (CPACR=0), zero-init 380 B DRAM
// =============================================================================

#[test]
fn ap6_ro_write_prot_fpu_off_and_zero_init_state() {
    let art = artifacts();
    let (mut h, _) = new_synth_harness(true);

    // Confirm CP10/CP11 and FPEXC.EN are strictly disabled.
    let (cpacr, fpexc) = h.vfp_neon_control_regs();
    assert_eq!(cpacr & 0x00f0_0000, 0, "CPACR CP10/CP11 must be 0");
    assert_eq!(fpexc & (1 << 30), 0, "FPEXC.EN must be 0");

    // Confirm exact UC_PROT_READ | UC_PROT_EXEC (no WRITE) on all RO caves.
    for va in [
        GR4_CAVE_B_VA,
        GR4_CAVE_B_VA + GR4_CAVE_B_MAX - 4,
        GR4_CAVE_A_VA,
        GR4_CAVE_A_VA + GR4_CAVE_A_MAX - 4,
        GR4_HOOKS_RO_EXT_VA,
        GR4_HOOKS_RO_EXT_VA + GR4_HOOKS_RO_EXT_MAX - 4,
    ] {
        assert_eq!(
            h.region_prot(va).unwrap(),
            Some((true, false, true)),
            "VA {va:#010x} must be PROT_READ | PROT_EXEC only"
        );
    }
    assert_eq!(
        h.region_prot(GR4_HOOK_STATE_VA).unwrap(),
        Some((true, true, false))
    );
    assert_eq!(
        h.region_prot(GR4_CORE3_IPC_PAGE_VA).unwrap(),
        Some((true, true, false))
    );

    // Tiny RX probe page:
    //   +0x00 (Thumb): str r1, [r0] (0x6001); bx lr (0x4770)
    //   +0x10 (ARM)  : vmov s0, r0 (0xee000a10); bx lr
    //   +0x20 (ARM)  : vorr q0, q0, q0 (0xf2200150); bx lr
    //   +0x30 (Thumb): vmov s0, r0 (0xee00, 0x0a10); bx lr (0x4770)
    let mut probes = [0u8; 0x40];
    put_u16(&mut probes, 0x00, 0x6001);
    put_u16(&mut probes, 0x02, 0x4770);
    put_u32(&mut probes, 0x10, 0xee00_0a10);
    put_u32(&mut probes, 0x14, ARM_BX_LR);
    put_u32(&mut probes, 0x20, 0xf220_0150);
    put_u32(&mut probes, 0x24, ARM_BX_LR);
    put_u16(&mut probes, 0x30, 0xee00);
    put_u16(&mut probes, 0x32, 0x0a10);
    put_u16(&mut probes, 0x34, 0x4770);
    h.map_rx_region(PROBE_PAGE_VA, PAGE_SIZE, &probes).unwrap();

    let expected_uc_write_prot = format!("{:?}", uc_error::WRITE_PROT);
    for target in [
        GR4_CAVE_B_VA,
        GR4_CAVE_B_VA + GR4_CAVE_B_MAX - 4,
        GR4_CAVE_A_VA,
        GR4_CAVE_A_VA + GR4_CAVE_A_MAX - 4,
        GR4_HOOKS_RO_EXT_VA,
        GR4_HOOKS_RO_EXT_VA + GR4_HOOKS_RO_EXT_MAX - 4,
    ] {
        let before = h.read_u32(target).unwrap();
        let err = h
            .call(&CallSpec::new(
                PROBE_PAGE_VA | 1,
                [target, 0xdead_beef, 0, 0],
            ))
            .expect_err("store into AP=6 RO cave must fault");
        assert!(
            matches!(
                err,
                EmuError::IllegalMemoryAccess {
                    addr,
                    size: 4,
                    kind: MemoryFaultKind::WriteProtected,
                    ..
                } if addr == target
            ),
            "target {target:#010x}: unexpected {err:?}"
        );
        assert_eq!(
            h.last_raw_uc_error(),
            Some(expected_uc_write_prot.as_str()),
            "expected raw UC_ERR_WRITE_PROT at {target:#010x}"
        );
        assert_eq!(h.read_u32(target).unwrap(), before);
    }

    // Any stray VFP or NEON instruction (ARM or Thumb-2) must fault with FPU off.
    for (label, entry) in [
        ("arm_vfp_vmov", PROBE_PAGE_VA + 0x10),
        ("arm_neon_vorr", PROBE_PAGE_VA + 0x20),
        ("thumb_vfp_vmov", (PROBE_PAGE_VA + 0x30) | 1),
    ] {
        let err = h
            .call(&CallSpec::new(entry, [0x3f80_0000, 0, 0, 0]))
            .expect_err("VFP/NEON must trap when CPACR CP10/CP11=0");
        assert!(
            matches!(err, EmuError::InvalidInstruction { .. }),
            "{label}: unexpected {err:?}"
        );
    }

    // Zero-initialized 380 B caller DRAM gate on `gr4_hook_init` -> `af_frontier_init`.
    let need = frontier_state_bytes() as u32;
    let ctrl = h.alloc_scratch(need, 8).unwrap();
    let cfg_r = h
        .alloc_scratch_init(
            &encode_cfg(&default_cfg(FrontierRung::F5VisionPrior, false)),
            4,
        )
        .unwrap();
    let ctx_r = h
        .alloc_scratch_init(&encode_ctx(&FrontierCtx::DEFAULT), 4)
        .unwrap();
    let init_hook = art.hooks_ext.export_va("gr4_hook_init").unwrap();
    let cave_init_va = *art.frontier.exports.get("af_frontier_init").unwrap();
    let init_calls = Rc::new(RefCell::new(Vec::<u32>::new()));
    let ic = Rc::clone(&init_calls);
    h.register_stub(
        cave_init_va,
        "af_frontier_init_spy",
        StubAction::Callback(Rc::new(move |r| {
            ic.borrow_mut().push(r[0]);
            0
        })),
    );

    let call_init = |h: &mut RtosHarness, ptr: u32, cap: u32| -> u32 {
        h.call(
            &CallSpec::new(init_hook, [GR4_HOOK_STATE_VA, ptr, cap, cfg_r.start])
                .with_stack_args(vec![ctx_r.start])
                .with_allowed_writes(vec![hook_state_range(), ctrl]),
        )
        .unwrap()
        .r0
    };

    assert_eq!(call_init(&mut h, 0, need), 1); // null
    assert_eq!(call_init(&mut h, ctrl.start + 2, need), 1); // misaligned
    assert_eq!(call_init(&mut h, ctrl.start, need - 1), 2); // undersized

    h.write_u8(ctrl.start, 0xaa).unwrap();
    assert_eq!(call_init(&mut h, ctrl.start, need), 3); // dirty byte 0
    h.write_u8(ctrl.start, 0).unwrap();
    h.write_u8(ctrl.start + need - 1, 0x01).unwrap();
    assert_eq!(call_init(&mut h, ctrl.start, need), 3); // dirty last byte
    assert!(
        init_calls.borrow().is_empty(),
        "af_frontier_init must not run on invalid/dirty DRAM"
    );

    h.write_u8(ctrl.start + need - 1, 0).unwrap();
    assert_eq!(call_init(&mut h, ctrl.start, need), 0);
    assert_eq!(*init_calls.borrow(), vec![ctrl.start]);
    let snap = h.read_bytes(ctrl.start, need as usize).unwrap();
    assert!(
        snap.iter().all(|&b| b == 0),
        "af_frontier_init must receive all-zero DRAM"
    );

    // Now invoke the real `af_frontier_init`.
    h.remove_stub(cave_init_va);
    assert_eq!(call_init(&mut h, ctrl.start, need), 0);
    verify_caves_intact(&h);
}

// =============================================================================
// 3. H1, H2, H3, H6 (incl. <= 2.5% pre-S1 duty lockout), and H7
// =============================================================================

#[test]
fn h1_h2_h3_h6_h7_trampolines_and_pre_s1_duty_lockout() {
    let art = artifacts();
    let (mut h, log) = new_synth_harness(false);
    let _ctrl = init_hook_and_ctrl(
        &mut h,
        &default_cfg(FrontierRung::F5VisionPrior, false),
        &FrontierCtx::DEFAULT,
    );

    // --- H1: ZafWaveData 8-slot ring reader (0x536402fc) ---
    h.map_rw_region(ZWD_POOL_VA, ZWD_POOL_SIZE).unwrap();
    let h1_out = h.alloc_scratch(20, 4).unwrap();
    let h1_va = art.hooks_ext.export_va("gr4_h1_read_zaf_ring").unwrap();
    let call_h1 = |h: &mut RtosHarness, target: u8, flags: u8| -> u32 {
        h.call(
            &CallSpec::new(
                h1_va,
                [
                    ZWD_POOL_VA,
                    u32::from(target),
                    u32::from(flags),
                    h1_out.start,
                ],
            )
            .with_allowed_writes(vec![h1_out]),
        )
        .unwrap()
        .r0
    };
    assert_eq!(call_h1(&mut h, 8, 1), 0); // empty ring

    let write_slot = |h: &mut RtosHarness, idx: u32, av: u8, exp: u32| {
        let base = ZWD_POOL_VA + 0x18 + idx * 0x14114;
        h.write_u16(base, 0x03f0).unwrap();
        h.write_u8(base + 0x16, av).unwrap();
        h.write_u32(base + 0x18, exp).unwrap();
        h.write_u16(base + 0x20, 0x03e0).unwrap();
        h.write_u32(base + 0x24, 0x1020).unwrap();
    };
    // Wrap around head=2, valid=6: slots 2,1,0,7 match (within +-5% of 40_000 = +-2_000);
    // slot 6 drifts by +2_001 (> 5%); slot 5 matches but is behind the break.
    h.write_u16(ZWD_POOL_VA + 0x12, 3).unwrap();
    h.write_u8(ZWD_POOL_VA + 0xa08b8, 2).unwrap();
    h.write_u16(ZWD_POOL_VA + 0xa08ba, 6).unwrap();
    write_slot(&mut h, 2, 4, 40_000);
    write_slot(&mut h, 1, 4, 42_000);
    write_slot(&mut h, 0, 4, 38_000);
    write_slot(&mut h, 7, 4, 40_500);
    write_slot(&mut h, 6, 4, 42_001);
    write_slot(&mut h, 5, 4, 40_000);

    assert_eq!(call_h1(&mut h, 8, 1), 4); // clamped to compat=4 (no 7-frame stall)
    assert_eq!(h.read_u8(h1_out.start).unwrap(), 2);
    assert_eq!(h.read_u8(h1_out.start + 1).unwrap(), 6);
    assert_eq!(h.read_u8(h1_out.start + 2).unwrap(), 4);
    assert_eq!(h.read_u8(h1_out.start + 3).unwrap(), 4);
    assert_eq!(h.read_u8(h1_out.start + 4).unwrap(), 4);
    assert_eq!(h.read_u16(h1_out.start + 6).unwrap(), 3);
    assert_eq!(h.read_u32(h1_out.start + 12).unwrap(), 40_000);
    assert_eq!(h.read_u32(h1_out.start + 16).unwrap(), 0x1020);
    assert_eq!(call_h1(&mut h, 99, 1 | 2), 8); // AllowWait clamps target 99 -> 8
    assert_eq!(call_h1(&mut h, 8, 0), 1); // non-stationary -> 1
    assert_eq!(call_h1(&mut h, 8, 4), 2); // stock passthrough (exp >= 32768)
    write_slot(&mut h, 0, 5, 40_000); // av_idx mismatch at slot 0 -> only 2,1
    assert_eq!(call_h1(&mut h, 8, 1), 2);
    write_slot(&mut h, 2, 4, 16_000);
    assert_eq!(call_h1(&mut h, 8, 4), 1); // stock passthrough (exp < 32768)

    // --- H2: SM=21/23/26 selector + 2-site ZAF gate + defect-mode shim ---
    let h2_sel = art.hooks_ext.export_va("gr4_h2_select_mode").unwrap();
    let sel = |h: &mut RtosHarness, mode_idx: u8, svr: u8, l1: u8, roi: u8| -> (u8, u8, u8, u8) {
        let r = h
            .call(
                &CallSpec::new(
                    h2_sel,
                    [
                        GR4_HOOK_STATE_VA,
                        u32::from((mode_idx << 4) | svr),
                        u32::from(l1),
                        u32::from(roi),
                    ],
                )
                .with_allowed_writes(vec![hook_state_range()]),
            )
            .unwrap()
            .r0;
        (r as u8, (r >> 8) as u8, (r >> 16) as u8, (r >> 24) as u8)
    };
    assert_eq!(sel(&mut h, 0, 0, 0, 1), (9, 0, 1, 0xff));
    assert_eq!(sel(&mut h, 0, 2, 0, 1), (9, 1, 1, 0xff));
    assert_eq!(sel(&mut h, 0, 5, 0, 1), (9, 3, 1, 0xff));
    assert_eq!(sel(&mut h, 0, 9, 0, 0), (9, 7, 0, 0xff));
    assert_eq!(sel(&mut h, 1, 3, 1, 1), (20, 1, 0, 3));
    assert_eq!(sel(&mut h, 2, 3, 0, 1), (21, 0, 0, 2));
    assert_eq!(sel(&mut h, 2, 3, 1, 1), (21, 0, 1, 2));
    assert_eq!(sel(&mut h, 3, 0, 1, 1), (23, 0, 1, 1));
    assert_eq!(sel(&mut h, 3, 0, 1, 0), (23, 0, 0, 1));
    assert_eq!(sel(&mut h, 4, 0, 1, 1), (26, 0, 0, 0)); // SM=26 always CDAF-only
    assert_eq!(h.read_u8(GR4_HOOK_STATE_VA + HS_ACTIVE_SM).unwrap(), 26);
    assert_eq!(h.read_u8(GR4_HOOK_STATE_VA + HS_PDAF_ACTIVE).unwrap(), 0);

    let cvcs = h.alloc_scratch(0x980, 4).unwrap();
    let h2_gate = art.hooks_ext.export_va("gr4_h2_is_caf_zaf_gate").unwrap();
    let h2_def = art
        .hooks_ext
        .export_va("gr4_h2_convert_defect_mode")
        .unwrap();
    h.write_u8(GR4_HOOK_STATE_VA + HS_L1_UNLOCKED, 1).unwrap();
    log.borrow_mut().events.clear();
    for sm in [21u32, 23u32] {
        h.write_u32(cvcs.start + 0x974, sm).unwrap();
        assert_eq!(
            h.call(&CallSpec::new(h2_gate, [cvcs.start, 0, 0, 0]))
                .unwrap()
                .r0,
            0
        );
        assert_eq!(
            h.call(&CallSpec::new(h2_def, [cvcs.start, sm, 0, 0]))
                .unwrap()
                .r0,
            0
        );
    }
    assert!(
        log.borrow().events.is_empty(),
        "SM=21/23 must bypass stock gate & asserting defect fn"
    );

    h.write_u32(cvcs.start + 0x974, 26).unwrap();
    assert_eq!(
        h.call(&CallSpec::new(h2_gate, [cvcs.start, 0, 0, 0]))
            .unwrap()
            .r0,
        1
    );
    assert_eq!(
        h.call(&CallSpec::new(h2_def, [cvcs.start, 9, 0, 0]))
            .unwrap()
            .r0,
        1
    );
    h.write_u8(GR4_HOOK_STATE_VA + HS_L1_UNLOCKED, 0).unwrap();
    h.write_u32(cvcs.start + 0x974, 23).unwrap();
    assert_eq!(
        h.call(&CallSpec::new(h2_gate, [cvcs.start, 0, 0, 0]))
            .unwrap()
            .r0,
        1
    );
    assert_eq!(log.borrow().events.len(), 3);

    // --- H3: 49-tap u32 SAD curve export (0x5363e730) ---
    let zcorr = h.alloc_scratch(0x160, 4).unwrap();
    let zcont = h.alloc_scratch(0x30, 4).unwrap();
    let h3_out = h.alloc_scratch(224, 4).unwrap();
    let mut expected_sad = [0u32; 49];
    for (i, slot) in expected_sad.iter_mut().enumerate() {
        let v = if i == 0 {
            5 // outside max_shift=10 window
        } else if i == 27 {
            123
        } else {
            10_000 + (i as u32) * 1_000
        };
        *slot = v;
        h.write_u32(zcorr.start + 0x58 + (i as u32) * 4, v).unwrap();
    }
    h.write_u16(zcorr.start + 0x46, 10).unwrap();
    h.write_u16(zcorr.start + 0x4a, 0x0240).unwrap();
    h.write_u16(zcorr.start + 0x4c, 0x0180).unwrap();
    h.write_u8(zcorr.start + 0x158, 2).unwrap();
    h.write_u8(zcorr.start + 0x159, 1).unwrap();
    h.write_u8(zcorr.start + 0x15a, 0).unwrap();
    // Large L/R contrast (3:1 ratio -> |3-1|*255/4 = 127) testing overflow-safe shift.
    h.write_u32(zcont.start + 0x0c, 3u32 << 28).unwrap();
    h.write_u32(zcont.start + 0x10, 1u32 << 28).unwrap();

    let h3_va = art.hooks_ext.export_va("gr4_h3_export_sad49").unwrap();
    let min_idx = h
        .call(
            &CallSpec::new(h3_va, [zcorr.start, zcont.start, h3_out.start, 0])
                .with_allowed_writes(vec![h3_out]),
        )
        .unwrap()
        .r0;
    assert_eq!(min_idx, 27);
    for (i, &want) in expected_sad.iter().enumerate() {
        assert_eq!(h.read_u32(h3_out.start + (i as u32) * 4).unwrap(), want);
    }
    assert_eq!(h.read_u32(h3_out.start + 196).unwrap(), 0xffff_c000); // bits 14..=31
    assert_eq!(h.read_u32(h3_out.start + 200).unwrap(), 0x0000_0007); // bits 32..=34
    assert_eq!(h.read_u32(h3_out.start + 204).unwrap(), 123);
    assert_eq!(h.read_u32(h3_out.start + 208).unwrap(), 44_000);
    assert_eq!(h.read_u16(h3_out.start + 212).unwrap(), 0x0240);
    assert_eq!(h.read_u16(h3_out.start + 214).unwrap(), 0x0180);
    assert_eq!(h.read_u8(h3_out.start + 216).unwrap(), 27);
    assert_eq!(h.read_u8(h3_out.start + 217).unwrap(), 2);
    assert_eq!(h.read_u8(h3_out.start + 218).unwrap(), 1);
    assert_eq!(h.read_u8(h3_out.start + 220).unwrap(), 127);

    // --- H6: cold-safe pps clamp + SetFocusCtrlMode(4) S1-only + <= 2.5% duty ---
    let h6_pps = art.hooks_ext.export_va("gr4_h6_clamp_pps").unwrap();
    let clamp = |h: &mut RtosHarness, req: u16, temp_dc: i16| -> u16 {
        h.call(&CallSpec::new(
            h6_pps,
            [FAKE_ALC_VA, u32::from(req), temp_dc as i32 as u32, 0],
        ))
        .unwrap()
        .r0 as u16
    };
    log.borrow_mut().stock_max_pps = 4_000; // even an unclamped stock stub is hard-capped
    assert_eq!(clamp(&mut h, 3_500, 250), GR4_MAX_WARM_PPS);
    assert_eq!(clamp(&mut h, 3_500, 51), GR4_MAX_WARM_PPS); // 5.1 C
    assert_eq!(clamp(&mut h, 3_500, 50), GR4_MAX_COLD_PPS); // 5.0 C exact boundary
    assert_eq!(clamp(&mut h, 2_500, -100), GR4_MAX_COLD_PPS);
    assert_eq!(clamp(&mut h, 10, 250), 60);
    assert_eq!(clamp(&mut h, 0, 250), 0);
    log.borrow_mut().stock_max_pps = 1_200;
    assert_eq!(clamp(&mut h, 2_500, 250), 1_200);
    log.borrow_mut().stock_max_pps = GR4_MAX_WARM_PPS;

    let h6_mode = art
        .hooks_ext
        .export_va("gr4_h6_set_focus_ctrl_mode")
        .unwrap();
    let h6_req = h.alloc_scratch(8, 4).unwrap();
    let call_h6 = |h: &mut RtosHarness, now_ms: u32, dur_ms: u16, mode: u8, s1: u8| -> u32 {
        h.write_u32(h6_req.start, now_ms).unwrap();
        h.write_u16(h6_req.start + 4, dur_ms).unwrap();
        h.write_u8(h6_req.start + 6, mode).unwrap();
        h.write_u8(h6_req.start + 7, s1).unwrap();
        h.call(
            &CallSpec::new(h6_mode, [GR4_HOOK_STATE_VA, FAKE_ALC_VA, h6_req.start, 0])
                .with_allowed_writes(vec![hook_state_range()]),
        )
        .unwrap()
        .r0
    };
    log.borrow_mut().events.clear();
    assert_eq!(call_h6(&mut h, 0, 0, 4, 1), 0); // S1 active allows mode=4
    assert_eq!(
        h.read_u8(GR4_HOOK_STATE_VA + HS_FOCUS_CTRL_MODE).unwrap(),
        4
    );
    assert_eq!(
        log.borrow().events,
        vec![StockEvent::SetCtrlMode {
            alc: FAKE_ALC_VA,
            mode: 4
        }]
    );

    // Pre-S1: 5 x 50 ms = 250 ms (exact 2.5% of 10,000 ms); requesting mode=4 is forced to 0.
    log.borrow_mut().events.clear();
    assert_eq!(call_h6(&mut h, 0, 50, 4, 0), 1); // kH6ForcedMode0
    assert_eq!(call_h6(&mut h, 500, 10, 0, 0), 3); // kH6DeniedRateLimit (< 1000 ms)
    for k in 1..5u32 {
        assert_eq!(call_h6(&mut h, k * 1_000, 50, 0, 0), 0);
    }
    assert_eq!(
        u32::from(h.read_u16(GR4_HOOK_STATE_VA + HS_PRE_S1_USED_MS).unwrap()),
        GR4_PRE_S1_MAX_DUTY_MS
    );
    // 250 + 1 = 251 ms > 2.5% -> LOCKOUT!
    assert_eq!(call_h6(&mut h, 5_000, 1, 4, 0), 2); // kH6DeniedDutyCap
    assert_eq!(call_h6(&mut h, 9_999, 1, 0, 0), 2); // still inside 10 s window
                                                    // At t = 10_000 ms, slot 0 (t=0, 50 ms) expires -> 200 + 50 = 250 ms succeeds.
    assert_eq!(call_h6(&mut h, GR4_PRE_S1_WINDOW_MS, 50, 0, 0), 0);
    assert_eq!(
        h.read_u32(GR4_HOOK_STATE_VA + HS_PRE_S1_LOCKOUTS).unwrap(),
        3
    );
    assert_eq!(
        h.read_u32(GR4_HOOK_STATE_VA + HS_PRE_S1_MODE_CLAMPS)
            .unwrap(),
        2
    );
    for ev in &log.borrow().events {
        assert_eq!(
            *ev,
            StockEvent::SetCtrlMode {
                alc: FAKE_ALC_VA,
                mode: 0
            },
            "pre-S1 must NEVER pass mode != 0 to SetFocusCtrlMode"
        );
    }

    // --- H7: cmd 0x590a(1) + 0x5360e9b8(alc, pps) + exit restore ---
    let h7_prep = art.hooks_ext.export_va("gr4_h7_prepare_move").unwrap();
    let h7_rest = art.hooks_ext.export_va("gr4_h7_restore_stock").unwrap();
    let h7_req = h.alloc_scratch(16, 4).unwrap();
    let h7_out = h.alloc_scratch(12, 4).unwrap();
    let prep = |h: &mut RtosHarness, cur: i32, tgt: i32, pps: u16, temp: i16, moving: u8| {
        h.write_u32(h7_req.start, cur as u32).unwrap();
        h.write_u32(h7_req.start + 4, tgt as u32).unwrap();
        h.write_u16(h7_req.start + 8, pps).unwrap();
        h.write_u16(h7_req.start + 10, temp as u16).unwrap();
        h.write_u8(h7_req.start + 12, moving).unwrap();
        let rc = h
            .call(
                &CallSpec::new(
                    h7_prep,
                    [GR4_HOOK_STATE_VA, FAKE_ALC_VA, h7_req.start, h7_out.start],
                )
                .with_allowed_writes(vec![hook_state_range(), h7_out]),
            )
            .unwrap()
            .r0;
        assert_eq!(rc, 0);
        (
            h.read_u32(h7_out.start).unwrap() as i32,
            h.read_u16(h7_out.start + 4).unwrap(),
            h.read_u16(h7_out.start + 6).unwrap(),
            h.read_u16(h7_out.start + 8).unwrap() as i16,
            h.read_u8(h7_out.start + 10).unwrap(),
            h.read_u8(h7_out.start + 11).unwrap(),
        )
    };
    let h7_lfc = h.alloc_scratch(0x280, 4).unwrap();
    let h7_h8_req = h.alloc_scratch(16, 4).unwrap();
    let h8_va = art.hooks_ext.export_va("gr4_h8_retarget_or_drive").unwrap();
    let dispatch_idle = |h: &mut RtosHarness, cur: i32, tgt: i32, pps: u16, temp: i16| {
        write_lfc_stops(
            h,
            h7_lfc.start,
            [
                -176,
                gr_af_core::profiles::ricoh_gr4::POS_MIN_STEPS,
                gr_af_core::profiles::ricoh_gr4::POS_MIN_STEPS,
                gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS,
                gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS,
                416,
            ],
        );
        h.write_u32(h7_lfc.start + LFC_CUR_PULSE, cur as u32)
            .unwrap();
        h.write_u8(h7_lfc.start + LFC_BUSY, 0).unwrap();
        h.write_u32(h7_h8_req.start, tgt as u32).unwrap();
        h.write_u32(h7_h8_req.start + 4, 100).unwrap();
        h.write_u16(h7_h8_req.start + 8, pps).unwrap();
        h.write_u16(h7_h8_req.start + 10, temp as u16).unwrap();
        h.write_u8(h7_h8_req.start + 12, 0).unwrap();
        assert_eq!(
            h.call(
                &CallSpec::new(
                    h8_va,
                    [
                        GR4_HOOK_STATE_VA,
                        FAKE_ALC_VA,
                        h7_lfc.start,
                        h7_h8_req.start
                    ],
                )
                .with_allowed_writes(vec![hook_state_range(), h7_lfc]),
            )
            .unwrap()
            .r0,
            6
        );
    };
    log.borrow_mut().events.clear();
    // pps == 0 fails closed without enabling no-overshoot or flipping last_approach_dir.
    h.write_u32(h7_req.start, 100).unwrap();
    h.write_u32(h7_req.start + 4, 40).unwrap();
    h.write_u16(h7_req.start + 8, 0).unwrap();
    h.write_u16(h7_req.start + 10, 250).unwrap();
    h.write_u8(h7_req.start + 12, 0).unwrap();
    assert_eq!(
        h.call(
            &CallSpec::new(
                h7_prep,
                [GR4_HOOK_STATE_VA, FAKE_ALC_VA, h7_req.start, h7_out.start],
            )
            .with_allowed_writes(vec![hook_state_range(), h7_out]),
        )
        .unwrap()
        .r0,
        1
    );
    assert_eq!(
        h.read_u8(GR4_HOOK_STATE_VA + HS_OVERSHOOT_DISABLED)
            .unwrap(),
        0
    );
    assert_eq!(
        h.read_u8(GR4_HOOK_STATE_VA + HS_LAST_APPROACH_DIR).unwrap(),
        0
    );
    // Initial last_approach_dir = 0 (near): moving near 0 -> 100 is not a reversal.
    assert_eq!(
        prep(&mut h, 0, 100, 2_500, 250, 0),
        (100, 100, 2_500, 5, 0, 0)
    );
    // Reversing far 100 -> 40 with moving_readout=1 at 2500 pps: dir_diff = 5 + 2 = 7 -> 33.
    // Retrying before H8 dispatches must preserve is_reversal=1 and dir_diff compensation.
    assert_eq!(
        prep(&mut h, 100, 40, 2_500, 250, 1),
        (33, 67, 2_500, 7, 1, 1)
    );
    assert_eq!(
        h.read_u8(GR4_HOOK_STATE_VA + HS_LAST_APPROACH_DIR).unwrap(),
        0
    );
    assert_eq!(
        prep(&mut h, 100, 40, 2_500, 250, 1),
        (33, 67, 2_500, 7, 1, 1)
    );
    dispatch_idle(&mut h, 100, 33, 2_500, 250);
    assert_eq!(
        h.read_u8(GR4_HOOK_STATE_VA + HS_LAST_APPROACH_DIR).unwrap(),
        1
    );
    // Reversing near 33 -> 999 at cold 0.0 C: clamped to soft_max=400 and 1500 pps.
    assert_eq!(
        prep(&mut h, 33, 999, 2_500, 0, 0),
        (
            gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS,
            367,
            GR4_MAX_COLD_PPS,
            5,
            0,
            1
        )
    );
    dispatch_idle(
        &mut h,
        33,
        gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS,
        2_500,
        0,
    );
    // Reversing far 0 -> -999: clamped to soft_min=-160.
    assert_eq!(
        prep(&mut h, 0, -999, 2_500, 250, 0),
        (
            gr_af_core::profiles::ricoh_gr4::POS_MIN_STEPS,
            160,
            GR4_MAX_WARM_PPS,
            5,
            1,
            1
        )
    );
    dispatch_idle(
        &mut h,
        0,
        gr_af_core::profiles::ricoh_gr4::POS_MIN_STEPS,
        2_500,
        250,
    );
    assert_eq!(
        h.read_u8(GR4_HOOK_STATE_VA + HS_OVERSHOOT_DISABLED)
            .unwrap(),
        1
    );
    assert_eq!(
        h.call(
            &CallSpec::new(h7_rest, [GR4_HOOK_STATE_VA, FAKE_ALC_VA, 0, 0])
                .with_allowed_writes(vec![hook_state_range()]),
        )
        .unwrap()
        .r0,
        0
    );
    assert_eq!(
        h.read_u8(GR4_HOOK_STATE_VA + HS_OVERSHOOT_DISABLED)
            .unwrap(),
        0
    );
    assert_eq!(
        h.read_u8(GR4_HOOK_STATE_VA + HS_LAST_APPROACH_DIR).unwrap(),
        0
    );
    assert_eq!(
        log.borrow().events.last(),
        Some(&StockEvent::SetNoOvershoot {
            alc: FAKE_ALC_VA,
            disable: 0
        })
    );
}

// =============================================================================
// 4. H8: same-dir mid-slew retarget, stop-before-reverse, unmasked fly-by DMA
// =============================================================================

#[test]
fn h8_same_dir_retarget_reversal_stop_settle_and_flyby_dma() {
    let art = artifacts();
    let (mut h, log) = new_synth_harness(false);
    let ctrl = init_hook_and_ctrl(
        &mut h,
        &default_cfg(FrontierRung::F4KalmanFlyby, false),
        &FrontierCtx::DEFAULT,
    );
    let on_s1_va = art.hooks_ext.export_va("gr4_hook_on_s1").unwrap();
    let pre_s1_va = art.hooks_ext.export_va("gr4_hook_pre_s1").unwrap();
    let h6_va = art
        .hooks_ext
        .export_va("gr4_h6_set_focus_ctrl_mode")
        .unwrap();
    let h7_rest_va = art.hooks_ext.export_va("gr4_h7_restore_stock").unwrap();
    let enter_s1 = |h: &mut RtosHarness, now_us: u32| {
        let _ = h
            .call(
                &CallSpec::new(on_s1_va, [GR4_HOOK_STATE_VA, ctrl.start, 0, now_us])
                    .with_allowed_writes(vec![hook_state_range(), ctrl]),
            )
            .unwrap();
        assert_eq!(h.read_u8(GR4_HOOK_STATE_VA + HS_S1_ACTIVE).unwrap(), 1);
    };
    enter_s1(&mut h, 1_000);

    let lfc = h.alloc_scratch(0x280, 4).unwrap();
    let req = h.alloc_scratch(16, 4).unwrap();
    let h8_va = art.hooks_ext.export_va("gr4_h8_retarget_or_drive").unwrap();

    let setup_busy_near = |h: &mut RtosHarness, cur: i32, rem: u32| {
        h.write_bytes(lfc.start, &[0u8; 0x280]).unwrap();
        write_lfc_stops(
            h,
            lfc.start,
            [
                -176,
                gr_af_core::profiles::ricoh_gr4::POS_MIN_STEPS,
                gr_af_core::profiles::ricoh_gr4::POS_MIN_STEPS,
                gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS,
                gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS,
                416,
            ],
        );
        h.write_u32(lfc.start + LFC_CUR_PULSE, cur as u32).unwrap();
        h.write_u8(lfc.start + LFC_DRIVE_MODE, 3).unwrap();
        h.write_u8(lfc.start + LFC_BUSY, 1).unwrap();
        h.write_u32(lfc.start + LFC_CUR_DIR, 0).unwrap();
        h.write_u32(lfc.start + LFC_REM_PLS, rem).unwrap();
        h.write_u16(lfc.start + LFC_OVERSHOOT_PLS, 5).unwrap();
        h.write_u8(lfc.start + LFC_OVERSHOOT_ACT, 1).unwrap();
    };
    let call_h8 =
        |h: &mut RtosHarness, tgt: i32, now_ms: u32, pps: u16, temp: i16, en: u8| -> u32 {
            h.write_u32(req.start, tgt as u32).unwrap();
            h.write_u32(req.start + 4, now_ms).unwrap();
            h.write_u16(req.start + 8, pps).unwrap();
            h.write_u16(req.start + 10, temp as u16).unwrap();
            h.write_u8(req.start + 12, en).unwrap();
            h.call(
                &CallSpec::new(
                    h8_va,
                    [GR4_HOOK_STATE_VA, FAKE_ALC_VA, lfc.start, req.start],
                )
                .with_allowed_writes(vec![hook_state_range(), lfc]),
            )
            .unwrap()
            .r0
        };

    // Same-dir replan at cold 5.0 C: net 70 pls (excludes 5 pls overshoot), 1500 pps.
    setup_busy_near(&mut h, 20, 40);
    log.borrow_mut().events.clear();
    assert_eq!(call_h8(&mut h, 90, 5, 2_500, 50, 1), 1); // kH8ReplannedSameDir
    assert_eq!(h.read_u8(lfc.start + LFC_REPLAN_REQ).unwrap(), 1);
    assert_eq!(
        h.read_u16(lfc.start + LFC_REPLAN_PPS).unwrap(),
        GR4_MAX_COLD_PPS
    );
    assert_eq!(h.read_u16(lfc.start + LFC_REPLAN_REM).unwrap(), 70);
    assert_eq!(h.read_u32(lfc.start + LFC_REPLAN_SNAP).unwrap(), 40);
    assert_eq!(
        log.borrow().events,
        vec![StockEvent::GetMaxPps { alc: FAKE_ALC_VA }]
    );

    // Every single safety gate must reject same-dir replan without setting [+0xe9].
    for gate in 0..7 {
        setup_busy_near(&mut h, 20, 40);
        let mut en = 1u8;
        match gate {
            0 => en = 0,
            1 => h.write_u8(lfc.start + LFC_DRIVE_MODE, 2).unwrap(),
            2 => h.write_u8(lfc.start + LFC_GATE_1D3, 1).unwrap(),
            3 => h.write_u8(lfc.start + LFC_SKIP_CLAMP, 1).unwrap(),
            4 => h.write_u8(lfc.start + LFC_STOP_REQ, 1).unwrap(),
            5 => h.write_u32(lfc.start + LFC_REPLAN_STATE, 2).unwrap(),
            _ => h.write_u32(lfc.start + LFC_REM_PLS, 1).unwrap(),
        }
        assert_eq!(call_h8(&mut h, 90, 6, 2_500, 250, en), 2, "gate {gate}");
        assert_eq!(
            h.read_u8(lfc.start + LFC_REPLAN_REQ).unwrap(),
            0,
            "gate {gate}"
        );
    }

    // Opposite-dir reversal while busy: MUST stop, wait >= 5 ms idle settle, then mode=3 + MoveFocus.
    setup_busy_near(&mut h, 80, 30);
    log.borrow_mut().events.clear();
    assert_eq!(call_h8(&mut h, 30, 10, 2_500, 250, 1), 3); // kH8ReversalStopIssued
    assert_eq!(h.read_u8(lfc.start + LFC_REPLAN_REQ).unwrap(), 0);
    assert_eq!(h.read_u32(lfc.start + LFC_CUR_DIR).unwrap(), 0);
    // Same-dir replan must be rejected while rev_pending != 0 even before [lfc+0xe8] is set.
    assert_eq!(call_h8(&mut h, 95, 11, 2_500, 250, 1), 2);
    assert_eq!(h.read_u8(lfc.start + LFC_REPLAN_REQ).unwrap(), 0);
    // Still busy at t=13 -> stays waiting for idle, no duplicate StopFocus, no MoveFocus.
    assert_eq!(call_h8(&mut h, 30, 13, 2_500, 250, 1), 4);
    // First idle poll at t=18 (even 5 ms after t=13) latches first-seen-idle anchor -> settling.
    h.write_u8(lfc.start + LFC_BUSY, 0).unwrap();
    assert_eq!(call_h8(&mut h, 30, 18, 2_500, 250, 1), 4);
    // Idle at t=22 (4 ms idle < 5 ms) -> still settling, NO MoveFocus.
    assert_eq!(call_h8(&mut h, 30, 22, 2_500, 250, 1), 4);
    assert!(
        !log.borrow()
            .events
            .iter()
            .any(|e| matches!(e, StockEvent::MoveFocus { .. })),
        "no direct-reverse MoveFocus before stop + 5 ms settle"
    );
    // Idle at t=23 (5 ms idle >= 5 ms) -> SetFocusCtrlMode(3) then MoveFocus(dir=1, steps=50).
    assert_eq!(call_h8(&mut h, 30, 23, 2_500, 250, 1), 5); // kH8ReversalDispatched
    let motor_events: Vec<StockEvent> = log
        .borrow()
        .events
        .iter()
        .filter(|e| !matches!(e, StockEvent::GetMaxPps { .. }))
        .cloned()
        .collect();
    assert_eq!(
        motor_events,
        vec![
            StockEvent::StopFocus {
                alc: FAKE_ALC_VA,
                owner: 2
            },
            StockEvent::SetCtrlMode {
                alc: FAKE_ALC_VA,
                mode: 3
            },
            StockEvent::MoveFocus {
                alc: FAKE_ALC_VA,
                owner: 2,
                steps: 50,
                pps: 2_500,
                dir: 1,
            },
        ]
    );

    // Regression: S1 -> exit -> pre-S1 with leftover rev_pending=1 through every
    // public exit hook (no manual HS_S1_ACTIVE poke) must clear s1_active, keep
    // the 5 ms first-seen-idle settle and 10 s duty ring intact, and emit mode=0
    // (never forbidden mode=3).
    let h6_req = h.alloc_scratch(8, 4).unwrap();
    let mut pre_zaf = empty_phase49();
    let pre_fr = make_frame(
        &mut pre_zaf,
        FrameSpec {
            ts_q2: 400,
            pulse: 60,
            true_p: 40,
            near: true,
            ev_q4: 96,
            pdaf_on: false,
            cached: false,
            mode: SensorReadoutMode::Sm9Lv60,
            svr: 0,
            stacked: 1,
            subj_mask: GR4_ALL_TILES_MASK,
            gyro_q8: 2,
        },
    );
    let pre_fr_r = h
        .alloc_scratch_init(&encode_frame_arm32(&pre_fr, 0), 4)
        .unwrap();
    // Seed 50 ms of pre-S1 duty at t=50 ms to verify it survives S1 -> exit.
    h.write_u32(h6_req.start, 50).unwrap();
    h.write_u16(h6_req.start + 4, 50).unwrap();
    h.write_u8(h6_req.start + 6, 0).unwrap();
    h.write_u8(h6_req.start + 7, 0).unwrap();
    assert_eq!(
        h.call(
            &CallSpec::new(h6_va, [GR4_HOOK_STATE_VA, FAKE_ALC_VA, h6_req.start, 0])
                .with_allowed_writes(vec![hook_state_range()]),
        )
        .unwrap()
        .r0,
        0
    );
    assert_eq!(
        h.read_u16(GR4_HOOK_STATE_VA + HS_PRE_S1_USED_MS).unwrap(),
        50
    );

    for (idx, exit_kind) in ["h7_restore", "hook_pre_s1", "h6_pre_s1"]
        .into_iter()
        .enumerate()
    {
        let t0 = 1_200 + (idx as u32) * 1_200;
        enter_s1(&mut h, t0 * 1_000);
        setup_busy_near(&mut h, 60, 20);
        // Trigger reversal while still in S1 (leaves rev_pending = 1).
        assert_eq!(call_h8(&mut h, 40, t0, 2_500, 250, 1), 3, "{exit_kind}");
        match exit_kind {
            "h7_restore" => {
                assert_eq!(
                    h.call(
                        &CallSpec::new(h7_rest_va, [GR4_HOOK_STATE_VA, FAKE_ALC_VA, 0, 0])
                            .with_allowed_writes(vec![hook_state_range()]),
                    )
                    .unwrap()
                    .r0,
                    0
                );
            }
            "hook_pre_s1" => {
                let _ = h
                    .call(
                        &CallSpec::new(
                            pre_s1_va,
                            [GR4_HOOK_STATE_VA, ctrl.start, pre_fr_r.start, 0],
                        )
                        .with_allowed_writes(vec![hook_state_range(), ctrl]),
                    )
                    .unwrap();
            }
            _ => {
                h.write_u32(h6_req.start, t0 + 1).unwrap();
                h.write_u16(h6_req.start + 4, 20).unwrap();
                h.write_u8(h6_req.start + 6, 0).unwrap();
                h.write_u8(h6_req.start + 7, 0).unwrap();
                assert_eq!(
                    h.call(
                        &CallSpec::new(h6_va, [GR4_HOOK_STATE_VA, FAKE_ALC_VA, h6_req.start, 0])
                            .with_allowed_writes(vec![hook_state_range()]),
                    )
                    .unwrap()
                    .r0,
                    0
                );
                // Prior 50 ms pre-S1 duty entry is still accounted for (50 + 20 = 70 ms).
                assert_eq!(
                    h.read_u16(GR4_HOOK_STATE_VA + HS_PRE_S1_USED_MS).unwrap(),
                    70
                );
            }
        }
        assert_eq!(
            h.read_u8(GR4_HOOK_STATE_VA + HS_S1_ACTIVE).unwrap(),
            0,
            "{exit_kind} must clear s1_active"
        );
        log.borrow_mut().events.clear();
        h.write_u8(lfc.start + LFC_BUSY, 0).unwrap();
        assert_eq!(call_h8(&mut h, 40, t0 + 2, 2_500, 250, 1), 4, "{exit_kind}");
        assert_eq!(call_h8(&mut h, 40, t0 + 6, 2_500, 250, 1), 4, "{exit_kind}");
        assert_eq!(call_h8(&mut h, 40, t0 + 7, 2_500, 250, 1), 5, "{exit_kind}");
        let evs = log.borrow();
        assert!(
            evs.events.contains(&StockEvent::SetCtrlMode {
                alc: FAKE_ALC_VA,
                mode: 0
            }),
            "{exit_kind} must emit mode=0"
        );
        assert!(
            !evs.events.contains(&StockEvent::SetCtrlMode {
                alc: FAKE_ALC_VA,
                mode: 3
            }),
            "{exit_kind} must never emit mode=3 in pre-S1"
        );
    }
    // H6 with s1_active=1 syncs hs->s1_active back to 1.
    h.write_u32(h6_req.start, 5_000).unwrap();
    h.write_u16(h6_req.start + 4, 0).unwrap();
    h.write_u8(h6_req.start + 6, 4).unwrap();
    h.write_u8(h6_req.start + 7, 1).unwrap();
    assert_eq!(
        h.call(
            &CallSpec::new(h6_va, [GR4_HOOK_STATE_VA, FAKE_ALC_VA, h6_req.start, 0])
                .with_allowed_writes(vec![hook_state_range()]),
        )
        .unwrap()
        .r0,
        0
    );
    assert_eq!(h.read_u8(GR4_HOOK_STATE_VA + HS_S1_ACTIVE).unwrap(), 1);

    // Soft-limit intersection: tighter caller [10, 90] wins over LFC [-160, 400];
    // disjoint LFC [200, 300] fails closed with kH8ErrInvalid (8).
    h.write_u32(GR4_HOOK_STATE_VA + HS_SOFT_MIN, 10).unwrap();
    h.write_u32(GR4_HOOK_STATE_VA + HS_SOFT_MAX, 90).unwrap();
    setup_busy_near(&mut h, 40, 0);
    h.write_u8(lfc.start + LFC_BUSY, 0).unwrap();
    log.borrow_mut().events.clear();
    assert_eq!(call_h8(&mut h, 200, 5_010, 2_500, 250, 0), 6);
    assert!(log.borrow().events.contains(&StockEvent::MoveFocus {
        alc: FAKE_ALC_VA,
        owner: 2,
        steps: 50,
        pps: 2_500,
        dir: 0,
    }));
    h.write_u32(lfc.start + LFC_SOFT_MIN, 200).unwrap();
    h.write_u32(lfc.start + LFC_SOFT_MAX, 300).unwrap();
    log.borrow_mut().events.clear();
    assert_eq!(call_h8(&mut h, 80, 5_020, 2_500, 250, 0), 8);
    assert!(!log
        .borrow()
        .events
        .iter()
        .any(|e| matches!(e, StockEvent::MoveFocus { .. })));
    h.write_u32(
        GR4_HOOK_STATE_VA + HS_SOFT_MIN,
        gr_af_core::profiles::ricoh_gr4::POS_MIN_STEPS as u32,
    )
    .unwrap();
    h.write_u32(
        GR4_HOOK_STATE_VA + HS_SOFT_MAX,
        gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS as u32,
    )
    .unwrap();

    // D7c: corrupt/inverted LFC stops fail closed (kH8ErrInvalid = 8);
    // per-unit shifted [-168, 400] and rev>1/Mono/HDF [-159, 400] are honored.
    write_lfc_stops(&mut h, lfc.start, [-176, -160, 100, 100, 400, 416]);
    assert_eq!(call_h8(&mut h, 80, 5_025, 2_500, 250, 0), 8);
    write_lfc_stops(&mut h, lfc.start, [-176, -160, 120, 50, 400, 416]);
    assert_eq!(call_h8(&mut h, 80, 5_026, 2_500, 250, 0), 8);
    write_lfc_stops(&mut h, lfc.start, [-184, -168, -168, 400, 400, 416]);
    h.write_u32(lfc.start + LFC_CUR_PULSE, (-100i32) as u32)
        .unwrap();
    log.borrow_mut().events.clear();
    assert_eq!(call_h8(&mut h, -200, 5_030, 2_500, 250, 0), 6);
    assert!(log.borrow().events.contains(&StockEvent::MoveFocus {
        alc: FAKE_ALC_VA,
        owner: 2,
        steps: 68,
        pps: 2_500,
        dir: 1,
    }));
    write_lfc_stops(&mut h, lfc.start, [-175, -159, -159, 400, 400, 416]);
    log.borrow_mut().events.clear();
    assert_eq!(call_h8(&mut h, -200, 5_035, 2_500, 250, 0), 6);
    assert!(log.borrow().events.contains(&StockEvent::MoveFocus {
        alc: FAKE_ALC_VA,
        owner: 2,
        steps: 59,
        pps: 2_500,
        dir: 1,
    }));

    // D4: MoveFocus returning 0 (busy/owner mismatch) returns kH8BusyGateRejected (2)
    // and preserves both `last_approach_dir` and `rev_pending`.
    assert_eq!(
        h.read_u8(GR4_HOOK_STATE_VA + HS_LAST_APPROACH_DIR).unwrap(),
        1
    );
    log.borrow_mut().move_focus_ret = 0;
    assert_eq!(call_h8(&mut h, -50, 5_040, 2_500, 250, 0), 2);
    assert_eq!(
        h.read_u8(GR4_HOOK_STATE_VA + HS_LAST_APPROACH_DIR).unwrap(),
        1
    );
    // D6: contended h8_smp_lock (+29) returns kH8BusyGateRejected without spinning.
    log.borrow_mut().move_focus_ret = 1;
    h.write_u8(GR4_HOOK_STATE_VA + 29, 1).unwrap();
    assert_eq!(call_h8(&mut h, -50, 5_045, 2_500, 250, 0), 2);
    h.write_u8(GR4_HOOK_STATE_VA + 29, 0).unwrap();

    // Unmasked fly-by DMA stamping while busy=1.
    setup_busy_near(&mut h, 112, 25);
    let fb_req = h.alloc_scratch(12, 4).unwrap();
    let fb_out = h.alloc_scratch(16, 4).unwrap();
    let fb_va = art.hooks_ext.export_va("gr4_h8_stamp_flyby_dma").unwrap();
    for (pps, exp_us, want_lag, want_smear_q2, want_sharp) in [
        (1_500u16, 1_000u32, 0u8, 6u16, 1u8),
        (2_200u16, 2_000u32, 1u8, 17u16, 1u8),
        (2_500u16, 5_000u32, 2u8, 50u16, 0u8),
    ] {
        h.write_u32(fb_req.start, exp_us).unwrap();
        h.write_u32(fb_req.start + 4, 77_000).unwrap();
        h.write_u16(fb_req.start + 8, pps).unwrap();
        let rc = h
            .call(
                &CallSpec::new(
                    fb_va,
                    [GR4_HOOK_STATE_VA, lfc.start, fb_req.start, fb_out.start],
                )
                .with_allowed_writes(vec![hook_state_range(), fb_out]),
            )
            .unwrap()
            .r0;
        assert_eq!(rc, 1);
        assert_eq!(h.read_u32(fb_out.start).unwrap(), 77_000);
        assert_eq!(h.read_u32(fb_out.start + 4).unwrap() as i32, 112);
        assert_eq!(h.read_u16(fb_out.start + 10).unwrap(), want_smear_q2);
        assert_eq!(h.read_u8(fb_out.start + 12).unwrap(), 1);
        assert_eq!(h.read_u8(fb_out.start + 14).unwrap(), want_lag);
        assert_eq!(h.read_u8(fb_out.start + 15).unwrap(), want_sharp);
    }
}

// =============================================================================
// 5. H9: direct SM->still S2 handoff, once-only ACK, fallbacks & abort watchdog
// =============================================================================

#[test]
fn h9_direct_s2_handoff_ack_once_fallbacks_and_abort() {
    let art = artifacts();
    let (mut h, log) = new_synth_harness(false);
    let ctrl = init_hook_and_ctrl(
        &mut h,
        &default_cfg(FrontierRung::F5VisionPrior, false),
        &FrontierCtx::DEFAULT,
    );
    let on_s1_va = art.hooks_ext.export_va("gr4_hook_on_s1").unwrap();
    let h9_va = art.hooks_ext.export_va("gr4_h9_on_revert_msg").unwrap();
    let h9_poll = art.hooks_ext.export_va("gr4_h9_poll_abort").unwrap();
    let h9_blx = art.hooks_ext.export_va("gr4_h9_lvc_revert_blx").unwrap();
    let req = h.alloc_scratch(12, 4).unwrap();

    let call_h9 =
        |h: &mut RtosHarness, now_ms: u32, s2: u8, svr: u8, prev_rev: u8, sm: u8| -> u32 {
            h.write_u32(req.start, now_ms).unwrap();
            h.write_u32(req.start + 4, now_ms * 1_000).unwrap();
            h.write_u8(req.start + 8, s2).unwrap();
            h.write_u8(req.start + 9, svr).unwrap();
            h.write_u8(req.start + 10, prev_rev).unwrap();
            h.write_u8(req.start + 11, sm).unwrap();
            h.call(
                &CallSpec::new(h9_va, [GR4_HOOK_STATE_VA, FAKE_LVC_VA, req.start, 0])
                    .with_allowed_writes(vec![hook_state_range()]),
            )
            .unwrap()
            .r0
        };
    let poll = |h: &mut RtosHarness, flags: u32, now_ms: u32| -> u32 {
        h.call(
            &CallSpec::new(h9_poll, [GR4_HOOK_STATE_VA, FAKE_LVC_VA, flags, now_ms])
                .with_allowed_writes(vec![hook_state_range()]),
        )
        .unwrap()
        .r0
    };

    // Bypass: S2 held, SVR=0, no preview revert, SM=23 -> ACK(lvc, 1, 0) EXACTLY once.
    log.borrow_mut().events.clear();
    assert_eq!(call_h9(&mut h, 50, 1, 0, 0, 23), 1); // kH9BypassedAcked
    assert_eq!(call_h9(&mut h, 51, 1, 0, 0, 23), 2); // duplicate suppressed
    assert_eq!(poll(&mut h, 1 | 4, 60), 1); // StopLV arrived -> disarmed for capture
    assert_eq!(h.read_u8(GR4_HOOK_STATE_VA + HS_H9_STATE).unwrap(), 3);
    // Late duplicate between StopLV (kH9Captured) and next gr4_hook_on_s1 is also suppressed.
    assert_eq!(call_h9(&mut h, 61, 1, 0, 0, 23), 2);
    assert_eq!(h.read_u32(GR4_HOOK_STATE_VA + HS_H9_ACK_COUNT).unwrap(), 1);
    assert_eq!(
        h.read_u32(GR4_HOOK_STATE_VA + HS_H9_DUP_SUPPRESSED)
            .unwrap(),
        2
    );
    assert_eq!(
        log.borrow().events,
        vec![StockEvent::CompletionAck {
            lvc: FAKE_LVC_VA,
            ok: 1,
            arg2: 0
        }]
    );

    // Next shot's gr4_hook_on_s1 resets h9_state back to kH9Idle (0).
    let _ = h
        .call(
            &CallSpec::new(on_s1_va, [GR4_HOOK_STATE_VA, ctrl.start, 0, 65_000])
                .with_allowed_writes(vec![hook_state_range(), ctrl]),
        )
        .unwrap();
    assert_eq!(h.read_u8(GR4_HOOK_STATE_VA + HS_H9_STATE).unwrap(), 0);

    // All 6 fallback predicates must call stock 0x536539d0(lvc, 0, 1, 1) (never NACK (0,1,0)).
    for (s2, svr, prev_rev, sm, enabled) in [
        (0, 0, 0, 23, 1), // S1-only release (S2 not held)
        (1, 1, 0, 20, 1), // SVR = 1
        (1, 3, 0, 23, 1), // SVR = 3
        (1, 0, 1, 26, 1), // stopped-down preview requires revert
        (1, 0, 0, 9, 1),  // non-CAF SM=9
        (1, 0, 0, 23, 0), // hook disabled
    ] {
        h.write_u8(GR4_HOOK_STATE_VA + HS_ENABLED, enabled).unwrap();
        log.borrow_mut().events.clear();
        assert_eq!(call_h9(&mut h, 70, s2, svr, prev_rev, sm), 0);
        assert_eq!(
            log.borrow().events,
            vec![StockEvent::RequestModeSwitch {
                lvc: FAKE_LVC_VA,
                r1: 0,
                r2: 1,
                r3: 1
            }]
        );
    }
    h.write_u8(GR4_HOOK_STATE_VA + HS_ENABLED, 1).unwrap();
    assert_eq!(
        h.read_u32(GR4_HOOK_STATE_VA + HS_H9_REVERT_COUNT).unwrap(),
        6
    );

    // S2-abort watchdog: release, cancel, and 150 ms timeout -> 0x536539d0(lvc, 1, 0, 1).
    for (flags, t_poll) in [(0u32, 120u32), (1 | 2, 120), (1, 250)] {
        assert_eq!(call_h9(&mut h, 100, 1, 0, 0, 26), 1);
        log.borrow_mut().events.clear();
        if t_poll == 250 {
            assert_eq!(poll(&mut h, 1, 249), 0); // 149 ms < 150 ms: still armed
            assert!(log.borrow().events.is_empty());
        }
        assert_eq!(poll(&mut h, flags, t_poll), 2);
        assert_eq!(poll(&mut h, flags, t_poll + 10), 0); // fires once only
        assert_eq!(
            log.borrow().events,
            vec![StockEvent::RequestModeSwitch {
                lvc: FAKE_LVC_VA,
                r1: 1,
                r2: 0,
                r3: 1
            }]
        );
    }
    assert_eq!(
        h.read_u32(GR4_HOOK_STATE_VA + HS_H9_ABORT_COUNT).unwrap(),
        3
    );

    // Real ARM32 `BLX` splice at 0x53653ea8 -> `gr4_h9_lvc_revert_blx` (Thumb-2).
    //   0x53653ea4: push {r4, lr}  (0xe92d4010)
    //   0x53653ea8: blx  gr4_h9_lvc_revert_blx
    //   0x53653eac: pop  {r4, pc}  (0xe8bd8010)
    let blx_bytes = encode_branch_link(GR4_VA_LVC_REVERT_BL, CaveIsa::Arm, h9_blx).unwrap();
    h.write_u32(GR4_VA_LVC_REVERT_BL - 4, 0xe92d_4010).unwrap();
    h.write_bytes(GR4_VA_LVC_REVERT_BL, &blx_bytes).unwrap();
    h.write_u32(GR4_VA_LVC_REVERT_BL + 4, 0xe8bd_8010).unwrap();

    h.write_u8(GR4_HOOK_STATE_VA + HS_H9_S2_HELD, 1).unwrap();
    h.write_u8(GR4_HOOK_STATE_VA + HS_ACTIVE_SVR, 0).unwrap();
    h.write_u8(GR4_HOOK_STATE_VA + HS_H9_REQ_PREVIEW_REVERT, 0)
        .unwrap();
    h.write_u8(GR4_HOOK_STATE_VA + HS_ACTIVE_SM, 21).unwrap();
    h.write_u32(GR4_HOOK_STATE_VA + HS_NOW_MS, 300).unwrap();
    h.write_u32(GR4_HOOK_STATE_VA + HS_NOW_US, 300_000).unwrap();
    log.borrow_mut().events.clear();
    let rc = h
        .call(
            &CallSpec::new(GR4_VA_LVC_REVERT_BL - 4, [FAKE_LVC_VA, 0, 1, 1])
                .with_allowed_writes(vec![hook_state_range()]),
        )
        .unwrap()
        .r0;
    assert_eq!(rc, 1);
    // Non-(0,1,1) args pass straight through to stock 0x536539d0.
    let _ = h
        .call(&CallSpec::new(
            GR4_VA_LVC_REVERT_BL - 4,
            [FAKE_LVC_VA, 1, 0, 1],
        ))
        .unwrap();
    assert_eq!(
        log.borrow().events,
        vec![
            StockEvent::CompletionAck {
                lvc: FAKE_LVC_VA,
                ok: 1,
                arg2: 0
            },
            StockEvent::RequestModeSwitch {
                lvc: FAKE_LVC_VA,
                r1: 1,
                r2: 0,
                r3: 1
            },
        ]
    );
}

// =============================================================================
// 6. H11: 0x50ac0000 Core 3 seqlock (valid + all fallbacks + mid-read tear)
// =============================================================================

#[test]
fn h11_core3_seqlock_valid_all_fallbacks_and_mid_read_tear() {
    let art = artifacts();
    let roi = [30_801u16, 30_801, 34_734, 34_734];
    let h11_read = art.hooks_ext.export_va("gr4_h11_read_seqlock").unwrap();
    let h11_pub = art
        .hooks_ext
        .export_va("gr4_h11_publish_small_ycc")
        .unwrap();

    let (mut h, _) = new_synth_harness(true);
    let _ctrl = init_hook_and_ctrl(
        &mut h,
        &default_cfg(FrontierRung::F5VisionPrior, false),
        &FrontierCtx::DEFAULT,
    );
    let req_r = h.alloc_scratch(16, 4).unwrap();
    let out_r = h.alloc_scratch(20, 4).unwrap();

    let read_ipc = |h: &mut RtosHarness,
                    wire: &[u8; 128],
                    cur_frame: u32,
                    min_score: u16,
                    fast_pan: bool|
     -> (u32, u16, u8, u8, u64) {
        h.write_bytes(GR4_CORE3_RX_SLOT_VA, wire).unwrap();
        h.write_bytes(
            req_r.start,
            &encode_h11_req(cur_frame, min_score, fast_pan, roi),
        )
        .unwrap();
        h.write_bytes(out_r.start, &[0x55u8; 20]).unwrap();
        let res = h
            .call(
                &CallSpec::new(
                    h11_read,
                    [GR4_HOOK_STATE_VA, 0, req_r.start, out_r.start], // 0 -> default 0x50ac0000
                )
                .with_allowed_writes(vec![hook_state_range(), out_r])
                .with_max_instructions(25_000),
            )
            .unwrap();
        (
            res.r0,
            h.read_u16(out_r.start + 16).unwrap(),
            h.read_u8(out_r.start + 18).unwrap(),
            h.read_u8(GR4_HOOK_STATE_VA + HS_CORE3_LAST_ATTEMPTS)
                .unwrap(),
            res.instructions_executed,
        )
    };

    // Valid box requires mandatory IEEE CRC-32 (`kCore3FlagHasCrc32`, D9).
    let base = sample_seqlock_pkt();
    let host_ok = decode_vision_seqlock_q16(&[base], 202, 16_000, false, roi).unwrap();
    assert_ne!(host_ok.tile_mask, GR4_ALL_TILES_MASK);
    let wire_no_crc = encode_seqlock_wire(&base, false);
    let (st, mask, _, tries, _) = read_ipc(&mut h, &wire_no_crc, 202, 16_000, false);
    assert_eq!((st, mask, tries), (2, GR4_ALL_TILES_MASK, 1));
    let wire_ok = encode_seqlock_wire(&base, true);
    let (st, mask, age, tries, _) = read_ipc(&mut h, &wire_ok, 202, 16_000, false);
    assert_eq!((st, mask, age, tries), (0, host_ok.tile_mask, 2, 1));
    // Clearing `flags` bit 0 even with a matching CRC still fails closed.
    let mut wire_flag_cleared = wire_no_crc;
    let raw_crc = crc32fast::hash(&wire_flag_cleared[4..88]);
    wire_flag_cleared[88..92].copy_from_slice(&raw_crc.to_le_bytes());
    let (st, mask, _, _, _) = read_ipc(&mut h, &wire_flag_cleared, 202, 16_000, false);
    assert_eq!((st, mask), (2, GR4_ALL_TILES_MASK));
    // Age boundary: 6 is valid, 7 is stale.
    assert_eq!(read_ipc(&mut h, &wire_ok, 206, 16_000, false).0, 0);

    // Fallback 1: odd-seq torn write (2 non-blocking attempts, never spins).
    let mut odd = base;
    odd.seq_before = 13;
    let (st, mask, _, tries, insns) = read_ipc(
        &mut h,
        &encode_seqlock_wire(&odd, false),
        202,
        16_000,
        false,
    );
    assert_eq!((st, mask, tries), (1, GR4_ALL_TILES_MASK, 2));
    assert!(insns < 2_000);

    // Fallback 2: bad magic, bad version, and flipped-bit CRC-32.
    let mut bad_magic = base;
    bad_magic.magic = 0xdead_beef;
    assert_eq!(
        read_ipc(
            &mut h,
            &encode_seqlock_wire(&bad_magic, false),
            202,
            16_000,
            false
        )
        .0,
        2
    );
    let mut bad_ver = base;
    bad_ver.version = 2;
    assert_eq!(
        read_ipc(
            &mut h,
            &encode_seqlock_wire(&bad_ver, false),
            202,
            16_000,
            false
        )
        .0,
        2
    );
    let mut bad_crc = wire_ok;
    bad_crc[88] ^= 0x01;
    let (st, mask, _, _, _) = read_ipc(&mut h, &bad_crc, 202, 16_000, false);
    assert_eq!((st, mask), (2, GR4_ALL_TILES_MASK));

    // Fallback 3: stale age (7 > 6).
    let (st, mask, _, _, _) = read_ipc(&mut h, &wire_ok, 207, 16_000, false);
    assert_eq!((st, mask), (3, GR4_ALL_TILES_MASK));

    // Fallback 4: low confidence, empty (n_boxes=0), n_boxes=5, invalid class (cls=2 > 1), inverted bbox.
    let (st, mask, _, _, _) = read_ipc(&mut h, &wire_ok, 202, 30_000, false);
    assert_eq!((st, mask), (4, GR4_ALL_TILES_MASK));
    for mutate in 0..4 {
        let mut p = base;
        match mutate {
            0 => p.n_boxes = 0,
            1 => p.n_boxes = 5,
            2 => p.boxes[0].cls = 2,
            _ => p.boxes[0].x1_q16 = p.boxes[0].x0_q16,
        }
        let (st, mask, _, _, _) =
            read_ipc(&mut h, &encode_seqlock_wire(&p, true), 202, 16_000, false);
        assert_eq!((st, mask), (4, GR4_ALL_TILES_MASK), "mutate={mutate}");
    }

    // Fallback 5: fast pan invalidated.
    let (st, mask, _, _, _) = read_ipc(&mut h, &wire_ok, 202, 16_000, true);
    assert_eq!((st, mask), (5, GR4_ALL_TILES_MASK));
    assert_eq!(h.read_u8(GR4_HOOK_STATE_VA + HS_CORE3_STATUS).unwrap(), 5);
    assert_eq!(
        h.read_u16(GR4_HOOK_STATE_VA + HS_CORE3_TILE_MASK).unwrap(),
        GR4_ALL_TILES_MASK
    );

    // Small YCC publisher (0x50ac0000..0x50ac003f).
    let frame_obj = h.alloc_scratch(0x320, 4).unwrap();
    let meta = h.alloc_scratch(24, 4).unwrap();
    let ipc_tx = AddrRange::new(GR4_CORE3_IPC_PAGE_VA, GR4_CORE3_IPC_PAGE_VA + 64);
    let publish = |h: &mut RtosHarness, pa: u32, slot: u32, sm: u16, sleep: u8| -> u32 {
        h.write_u32(frame_obj.start + 0x2e0, pa).unwrap();
        h.write_u32(frame_obj.start + 0x314, slot).unwrap();
        h.write_u32(meta.start, 55).unwrap();
        h.write_u16(meta.start + 4, 720).unwrap();
        h.write_u16(meta.start + 6, 480).unwrap();
        h.write_u16(meta.start + 8, 736).unwrap();
        h.write_u16(meta.start + 10, sm).unwrap();
        h.write_u32(meta.start + 12, 1).unwrap();
        h.write_u8(meta.start + 22, sleep).unwrap();
        h.call(
            &CallSpec::new(
                h11_pub,
                [GR4_CORE3_IPC_PAGE_VA, frame_obj.start, meta.start, 0],
            )
            .with_allowed_writes(vec![ipc_tx]),
        )
        .unwrap()
        .r0
    };
    assert_eq!(publish(&mut h, 0, 0, 9, 0), 0);
    assert_eq!(publish(&mut h, 0x5000_0000, 0, 9, 0), 0);
    assert_eq!(publish(&mut h, 0x7ff5_0000, 0, 9, 0), 0);
    assert_eq!(publish(&mut h, 0x5d8a_0000, 5, 9, 0), 0);
    assert_eq!(publish(&mut h, 0x5d8a_0000, 2, 9, 0), 1);
    assert_eq!(h.read_u32(GR4_CORE3_IPC_PAGE_VA).unwrap(), 2);
    assert_eq!(
        h.read_u32(GR4_CORE3_IPC_PAGE_VA + 4).unwrap(),
        GR4_CORE3_FRAME_MAGIC
    );
    assert_eq!(h.read_u32(GR4_CORE3_IPC_PAGE_VA + 32).unwrap(), 1);
    assert_eq!(publish(&mut h, 0x5d8a_0000, 3, 23, 0), 1); // CAF SM clears flags
    assert_eq!(h.read_u32(GR4_CORE3_IPC_PAGE_VA).unwrap(), 4);
    assert_eq!(h.read_u32(GR4_CORE3_IPC_PAGE_VA + 32).unwrap(), 0);

    // Live concurrent mid-read `seq1 != seq2` tear & odd-seq1 payload skip via MMIO 0x50ac0000.
    for (seq_script, want_status, want_mask, want_seq_reads, want_payload_reads) in [
        (
            vec![4u32, 6, 6, 6],
            0u32,
            host_ok.tile_mask,
            4usize,
            44usize,
        ), // tear #1, recover #2
        (vec![4u32, 6, 6, 8], 1u32, GR4_ALL_TILES_MASK, 4, 44), // tear #1 & #2 -> fallback
        (vec![5u32, 6, 6], 0u32, host_ok.tile_mask, 3, 22),     // odd #1 skipped, ok #2
        (vec![5u32, 7], 1u32, GR4_ALL_TILES_MASK, 2, 0),        // both odd -> 0 payload
    ] {
        let (mut hm, _) = new_synth_harness(false);
        let _c = init_hook_and_ctrl(
            &mut hm,
            &default_cfg(FrontierRung::F5VisionPrior, false),
            &FrontierCtx::DEFAULT,
        );
        let seq_reads = Rc::new(RefCell::new(0usize));
        let payload_reads = Rc::new(RefCell::new(0usize));
        let sr = Rc::clone(&seq_reads);
        let pr = Rc::clone(&payload_reads);
        let payload = encode_seqlock_wire(&base, true);
        hm.register_mmio_stub(MmioStub {
            base_va: GR4_CORE3_IPC_PAGE_VA,
            size: PAGE_SIZE,
            on_read: Box::new(move |addr, sz| {
                assert_eq!(
                    sz, 4,
                    "0x50ac0000 IPC reads must be strictly 4-byte aligned"
                );
                assert!(addr.is_multiple_of(4), "unaligned IPC read at {addr:#010x}");
                if addr == GR4_CORE3_RX_SLOT_VA {
                    let mut idx = sr.borrow_mut();
                    let v = seq_script[*idx];
                    *idx += 1;
                    u64::from(v)
                } else if (GR4_CORE3_RX_SLOT_VA..GR4_CORE3_RX_SLOT_VA + 128).contains(&addr) {
                    *pr.borrow_mut() += 1;
                    let off = (addr - GR4_CORE3_RX_SLOT_VA) as usize;
                    u64::from(u32::from_le_bytes([
                        payload[off],
                        payload[off + 1],
                        payload[off + 2],
                        payload[off + 3],
                    ]))
                } else {
                    0
                }
            }),
            on_write: Box::new(|_, _, _| {}),
        })
        .unwrap();
        let rq = hm
            .alloc_scratch_init(&encode_h11_req(202, 16_000, false, roi), 4)
            .unwrap();
        let ou = hm.alloc_scratch(20, 4).unwrap();
        let res = hm
            .call(
                &CallSpec::new(
                    h11_read,
                    [GR4_HOOK_STATE_VA, GR4_CORE3_IPC_PAGE_VA, rq.start, ou.start],
                )
                .with_allowed_writes(vec![hook_state_range(), ou]),
            )
            .unwrap();
        assert_eq!(res.r0, want_status);
        assert_eq!(hm.read_u16(ou.start + 16).unwrap(), want_mask);
        assert_eq!(*seq_reads.borrow(), want_seq_reads);
        assert_eq!(*payload_reads.borrow(), want_payload_reads);
        assert_eq!(
            hm.read_u8(GR4_HOOK_STATE_VA + HS_CORE3_LAST_ATTEMPTS)
                .unwrap(),
            2
        );
    }
}

// =============================================================================
// 7. Closed-loop emulated S1->lock->S2 scenarios (bit-exact with host Rust)
// =============================================================================

struct EpisodeConfig {
    name: &'static str,
    rung: FrontierRung,
    cold_temp: bool,
    temp_dc: i16,
    l1_unlocked: bool,
    start_p: i16,
    true_p: i16,
    ev_q4: i16,
    pdaf_on: bool,
    stacked: u8,
    use_core3: bool,
    run_pre_s1: bool,
    s2_held: bool,
    force_h9_svr: Option<u8>,
    inject_mid_slew_reversal: bool,
}

struct EpisodeResult {
    status: AfStatus,
    final_pulse: i16,
    ticks: usize,
    moves: usize,
    flyby_stamps: usize,
    max_step_insns: u64,
    saw_sm26: bool,
    saw_wait: bool,
    h9_rc: u32,
    h9_acks: usize,
    h9_reverts: usize,
    max_pps_seen: u16,
    reversal_stopped_and_dispatched: bool,
}

fn run_closed_loop_episode(ec: &EpisodeConfig) -> EpisodeResult {
    let art = artifacts();
    let (mut h, log) = new_synth_harness(true);
    let cfg = default_cfg(ec.rung, ec.cold_temp);
    let ctx = FrontierCtx {
        l1_unlocked: ec.l1_unlocked,
        ..FrontierCtx::DEFAULT
    };
    let ctrl = init_hook_and_ctrl(&mut h, &cfg, &ctx);
    let mut host = FrontierController::new_fixed(cfg);
    host.reset_with_ctx(ctx);

    let zaf_r = h.alloc_scratch(168, 4).unwrap();
    let fr_r = h.alloc_scratch(160, 4).unwrap();
    let lfc_r = h.alloc_scratch(0x280, 4).unwrap();
    let h6_r = h.alloc_scratch(8, 4).unwrap();
    let h7_req = h.alloc_scratch(16, 4).unwrap();
    let h7_out = h.alloc_scratch(12, 4).unwrap();
    let h8_r = h.alloc_scratch(16, 4).unwrap();
    let fb_req = h.alloc_scratch(12, 4).unwrap();
    let fb_out = h.alloc_scratch(16, 4).unwrap();
    let h9_r = h.alloc_scratch(12, 4).unwrap();
    let h11_req = h.alloc_scratch(16, 4).unwrap();
    let h11_out = h.alloc_scratch(20, 4).unwrap();
    let ring_r = h
        .alloc_scratch(
            (GR4_TRACE_V1_RING_HEADER_LEN + 8 * GR4_TRACE_V1_RECORD_LEN) as u32,
            4,
        )
        .unwrap();
    let rec_r = h.alloc_scratch(GR4_TRACE_V1_RECORD_LEN as u32, 4).unwrap();

    write_lfc_stops(
        &mut h,
        lfc_r.start,
        [
            -176,
            gr_af_core::profiles::ricoh_gr4::POS_MIN_STEPS,
            gr_af_core::profiles::ricoh_gr4::POS_MIN_STEPS,
            gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS,
            gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS,
            416,
        ],
    );
    h.write_u32(lfc_r.start + LFC_CUR_PULSE, i32::from(ec.start_p) as u32)
        .unwrap();
    h.write_u8(lfc_r.start + LFC_DRIVE_MODE, 3).unwrap();

    let ring_cap = h
        .call(
            &CallSpec::new(
                art.hooks_ext.export_va("gr4_trace_v1_ring_init").unwrap(),
                [ring_r.start, ring_r.len(), 0, 0],
            )
            .with_allowed_writes(vec![ring_r]),
        )
        .unwrap()
        .r0;
    assert_eq!(ring_cap, 8);

    // When stacking > 1 slot, populate the emulated ZafWaveData 8-slot ring and
    // select the compatible stack depth through `gr4_h1_read_zaf_ring`.
    let eff_stacked = if ec.stacked > 1 {
        h.map_rw_region(ZWD_POOL_VA, ZWD_POOL_SIZE).unwrap();
        let h1_out = h.alloc_scratch(20, 4).unwrap();
        let head = 1u32;
        h.write_u8(ZWD_POOL_VA + 0xa08b8, head as u8).unwrap();
        h.write_u16(ZWD_POOL_VA + 0xa08ba, u16::from(ec.stacked))
            .unwrap();
        for k in 0..u32::from(ec.stacked) {
            let idx = (head + 8 - k) & 7;
            let base = ZWD_POOL_VA + 0x18 + idx * 0x14114;
            h.write_u16(base, 0x03f0).unwrap();
            h.write_u8(base + 0x16, 4).unwrap();
            h.write_u32(base + 0x18, 40_000 + k * 250).unwrap();
        }
        let sel = h
            .call(
                &CallSpec::new(
                    art.hooks_ext.export_va("gr4_h1_read_zaf_ring").unwrap(),
                    [ZWD_POOL_VA, u32::from(ec.stacked), 1, h1_out.start],
                )
                .with_allowed_writes(vec![h1_out]),
            )
            .unwrap()
            .r0;
        assert_eq!(sel, u32::from(ec.stacked));
        sel as u8
    } else {
        ec.stacked
    };

    // Optional H11 Core 3 prior read.
    let mut subj_mask = GR4_ALL_TILES_MASK;
    if ec.use_core3 {
        let wire = encode_seqlock_wire(&sample_seqlock_pkt(), true);
        h.write_bytes(GR4_CORE3_RX_SLOT_VA, &wire).unwrap();
        h.write_bytes(
            h11_req.start,
            &encode_h11_req(201, 16_000, false, [30_801, 30_801, 34_734, 34_734]),
        )
        .unwrap();
        let st = h
            .call(
                &CallSpec::new(
                    art.hooks_ext.export_va("gr4_h11_read_seqlock").unwrap(),
                    [
                        GR4_HOOK_STATE_VA,
                        GR4_CORE3_IPC_PAGE_VA,
                        h11_req.start,
                        h11_out.start,
                    ],
                )
                .with_allowed_writes(vec![hook_state_range(), h11_out]),
            )
            .unwrap()
            .r0;
        assert_eq!(st, 0);
        subj_mask = h.read_u16(h11_out.start + 16).unwrap();
    }

    let mut pulse = ec.start_p;
    let mut near = true;
    let mut mode = SensorReadoutMode::Sm9Lv60;
    let mut active_sm = 9u8;
    let mut svr = 0u8;
    let mut now_ms = 0u32;
    let mut max_step_insns = 0u64;
    let mut zaf = empty_phase49();

    // Optional F6 pre-S1 ticks (strictly mode=0).
    if ec.run_pre_s1 {
        let pre_va = art.hooks_ext.export_va("gr4_hook_pre_s1").unwrap();
        let h6_va = art
            .hooks_ext
            .export_va("gr4_h6_set_focus_ctrl_mode")
            .unwrap();
        for k in 0..8i32 {
            let fr = make_frame(
                &mut zaf,
                FrameSpec {
                    ts_q2: k * 67,
                    pulse,
                    true_p: ec.true_p,
                    near,
                    ev_q4: ec.ev_q4,
                    pdaf_on: ec.pdaf_on,
                    cached: false,
                    mode,
                    svr: 0,
                    stacked: 1,
                    subj_mask,
                    gyro_q8: 2,
                },
            );
            let host_cmd = host.observe_pre_s1_fixed(&fr);
            if let Some(z) = fr.zaf {
                h.write_bytes(zaf_r.start, &encode_zaf(z)).unwrap();
            }
            h.write_bytes(fr_r.start, &encode_frame_arm32(&fr, zaf_r.start))
                .unwrap();
            let out = h
                .call(
                    &CallSpec::new(pre_va, [GR4_HOOK_STATE_VA, ctrl.start, fr_r.start, 0])
                        .with_allowed_writes(vec![hook_state_range(), ctrl]),
                )
                .unwrap();
            assert_eq!(
                out.r0_r1_u64(),
                host_cmd.0,
                "{}: pre-S1 parity k={k}",
                ec.name
            );
            max_step_insns = max_step_insns.max(out.instructions_executed);
            if (host_cmd.op() & 7) == 1 {
                h.write_u32(h6_r.start, (k as u32) * 17).unwrap();
                h.write_u16(h6_r.start + 4, 20).unwrap();
                h.write_u8(h6_r.start + 6, 4).unwrap(); // even asking for 4 must clamp to 0
                h.write_u8(h6_r.start + 7, 0).unwrap();
                let rc = h
                    .call(
                        &CallSpec::new(h6_va, [GR4_HOOK_STATE_VA, FAKE_ALC_VA, h6_r.start, 0])
                            .with_allowed_writes(vec![hook_state_range()]),
                    )
                    .unwrap()
                    .r0;
                assert!(matches!(rc, 1..=3));
            }
        }
        now_ms = 200;
    }

    // S1 half-press + closed-loop VD steps.
    let on_s1_va = art.hooks_ext.export_va("gr4_hook_on_s1").unwrap();
    let step_va = art.hooks_ext.export_va("gr4_hook_step").unwrap();
    let h2_va = art.hooks_ext.export_va("gr4_h2_select_mode").unwrap();
    let h6_va = art
        .hooks_ext
        .export_va("gr4_h6_set_focus_ctrl_mode")
        .unwrap();
    let h7_va = art.hooks_ext.export_va("gr4_h7_prepare_move").unwrap();
    let h7_rest_va = art.hooks_ext.export_va("gr4_h7_restore_stock").unwrap();
    let h8_va = art.hooks_ext.export_va("gr4_h8_retarget_or_drive").unwrap();
    let fb_va = art.hooks_ext.export_va("gr4_h8_stamp_flyby_dma").unwrap();
    let push_va = art.hooks_ext.export_va("gr4_trace_v1_ring_push").unwrap();

    let mut ticks = 0usize;
    let mut moves = 0usize;
    let mut flyby_stamps = 0usize;
    let mut saw_sm26 = false;
    let mut saw_wait = false;
    let mut reversal_done = false;
    let mut final_status = None;
    let pps_limit = if ec.temp_dc <= 50 {
        GR4_MAX_COLD_PPS
    } else {
        GR4_MAX_WARM_PPS
    };

    for step_idx in 0..80usize {
        ticks += 1;
        let fr = make_frame(
            &mut zaf,
            FrameSpec {
                ts_q2: (now_ms as i32) * 4,
                pulse,
                true_p: ec.true_p,
                near,
                ev_q4: ec.ev_q4,
                pdaf_on: ec.pdaf_on && mode != SensorReadoutMode::Sm26Caf400,
                cached: step_idx == 0,
                mode,
                svr,
                stacked: eff_stacked,
                subj_mask,
                gyro_q8: 3,
            },
        );
        let (host_cmd, entry_va) = if step_idx == 0 {
            (host.on_s1_fixed(Some(&fr)), on_s1_va)
        } else {
            (host.step_fixed(&fr), step_va)
        };
        if let Some(z) = fr.zaf {
            h.write_bytes(zaf_r.start, &encode_zaf(z)).unwrap();
        }
        h.write_bytes(fr_r.start, &encode_frame_arm32(&fr, zaf_r.start))
            .unwrap();
        let out = h
            .call(
                &CallSpec::new(
                    entry_va,
                    [GR4_HOOK_STATE_VA, ctrl.start, fr_r.start, now_ms * 1_000],
                )
                .with_allowed_writes(vec![hook_state_range(), ctrl]),
            )
            .unwrap_or_else(|e| panic!("{}: step {step_idx} faulted: {e}", ec.name));
        let emu_cmd = PackedAfCommand(out.r0_r1_u64());
        assert_eq!(
            emu_cmd, host_cmd,
            "{}: bit-exact parity mismatch at step {step_idx}",
            ec.name
        );
        max_step_insns = max_step_insns.max(out.instructions_executed);

        // Apply H2 mode request if present.
        if (emu_cmd.op() & 32) != 0 {
            let packed = h
                .call(
                    &CallSpec::new(
                        h2_va,
                        [
                            GR4_HOOK_STATE_VA,
                            u32::from(emu_cmd.arg()),
                            u32::from(ec.l1_unlocked),
                            u32::from(ec.pdaf_on),
                        ],
                    )
                    .with_allowed_writes(vec![hook_state_range()]),
                )
                .unwrap()
                .r0;
            active_sm = packed as u8;
            svr = (packed >> 8) as u8;
            if active_sm == 26 {
                saw_sm26 = true;
                assert_eq!((packed >> 16) as u8, 0, "SM=26 must disable PDAF");
            }
            mode = match active_sm {
                20 => SensorReadoutMode::Sm20Caf50,
                21 => SensorReadoutMode::Sm21Caf100,
                23 => SensorReadoutMode::Sm23Caf200,
                26 => SensorReadoutMode::Sm26Caf400,
                _ => SensorReadoutMode::Sm9Lv60,
            };
        }

        // Emit one Stage A trace record per VD tick inside Unicorn.
        let draft = Gr4AfTraceV1 {
            flags: h.read_u8(GR4_HOOK_STATE_VA + HS_TS_FLAGS).unwrap(),
            frame_id: step_idx as u32,
            frame_ts_us: now_ms * 1_000,
            s1_ts_us: h.read_u32(GR4_HOOK_STATE_VA + HS_S1_TS_US).unwrap(),
            lock_ts_us: h.read_u32(GR4_HOOK_STATE_VA + HS_LOCK_TS_US).unwrap(),
            cdaf_h: fr.cdaf_hi,
            cdaf_v: fr.cdaf_lo,
            sensor_mode_sm: active_sm,
            svr,
            stacked_slots: ec.stacked,
            lens_pulse: pulse,
            target_pulse: emu_cmd.target_pulse(),
            lens_pps: emu_cmd.max_pps().min(pps_limit),
            lens_dir: if near { 1 } else { -1 },
            core3_status: h.read_u8(GR4_HOOK_STATE_VA + HS_CORE3_STATUS).unwrap(),
            core3_tile_mask: subj_mask,
            temp_dc: ec.temp_dc,
            cave_cmd_lo: emu_cmd.0 as u32,
            cave_cmd_hi: (emu_cmd.0 >> 32) as u32,
            ..Gr4AfTraceV1::default()
        };
        h.write_bytes(rec_r.start, &draft.to_raw_bytes()).unwrap();
        let pushed = h
            .call(
                &CallSpec::new(push_va, [ring_r.start, rec_r.start, 0, 0])
                    .with_allowed_writes(vec![ring_r]),
            )
            .unwrap()
            .r0;
        assert_eq!(pushed, (step_idx + 1) as u32);

        let drive_to = |h: &mut RtosHarness,
                        cur_p: &mut i16,
                        cur_near: &mut bool,
                        t_ms: &mut u32,
                        target: i32,
                        max_pps: u16,
                        flyby: bool,
                        rev_done: &mut bool,
                        fb_cnt: &mut usize| {
            // H6 warm mode=4 during S1.
            h.write_u32(h6_r.start, *t_ms).unwrap();
            h.write_u16(h6_r.start + 4, 0).unwrap();
            h.write_u8(h6_r.start + 6, 4).unwrap();
            h.write_u8(h6_r.start + 7, 1).unwrap();
            assert_eq!(
                h.call(
                    &CallSpec::new(h6_va, [GR4_HOOK_STATE_VA, FAKE_ALC_VA, h6_r.start, 0])
                        .with_allowed_writes(vec![hook_state_range()]),
                )
                .unwrap()
                .r0,
                0
            );
            // H7 prepare (cmd 0x590a(1) + 0x5360e9b8).
            h.write_u32(h7_req.start, i32::from(*cur_p) as u32).unwrap();
            h.write_u32(h7_req.start + 4, target as u32).unwrap();
            h.write_u16(h7_req.start + 8, max_pps).unwrap();
            h.write_u16(h7_req.start + 10, ec.temp_dc as u16).unwrap();
            h.write_u8(h7_req.start + 12, u8::from(flyby)).unwrap();
            assert_eq!(
                h.call(
                    &CallSpec::new(
                        h7_va,
                        [GR4_HOOK_STATE_VA, FAKE_ALC_VA, h7_req.start, h7_out.start],
                    )
                    .with_allowed_writes(vec![hook_state_range(), h7_out]),
                )
                .unwrap()
                .r0,
                0
            );
            let clamped_pps = h.read_u16(h7_out.start + 6).unwrap();
            assert!(clamped_pps <= pps_limit);

            // Pass raw `target` (not `h7_out.comp_target`) because `make_frame`
            // has no physical backlash deadband model and stays aligned with host.
            let want_dir = if target > i32::from(*cur_p) {
                0u32
            } else {
                1u32
            };
            h.write_u32(lfc_r.start + LFC_CUR_PULSE, i32::from(*cur_p) as u32)
                .unwrap();
            if ec.inject_mid_slew_reversal && !*rev_done && target != i32::from(*cur_p) {
                h.write_u8(lfc_r.start + LFC_BUSY, 1).unwrap();
                h.write_u32(lfc_r.start + LFC_CUR_DIR, want_dir ^ 1)
                    .unwrap();
                h.write_u32(lfc_r.start + LFC_REM_PLS, 20).unwrap();
                h.write_u32(h8_r.start, target as u32).unwrap();
                h.write_u32(h8_r.start + 4, *t_ms).unwrap();
                h.write_u16(h8_r.start + 8, max_pps).unwrap();
                h.write_u16(h8_r.start + 10, ec.temp_dc as u16).unwrap();
                h.write_u8(h8_r.start + 12, 1).unwrap();
                assert_eq!(
                    h.call(
                        &CallSpec::new(
                            h8_va,
                            [GR4_HOOK_STATE_VA, FAKE_ALC_VA, lfc_r.start, h8_r.start],
                        )
                        .with_allowed_writes(vec![hook_state_range(), lfc_r]),
                    )
                    .unwrap()
                    .r0,
                    3
                );
                h.write_u8(lfc_r.start + LFC_BUSY, 0).unwrap();
                // First busy==0 poll latches the idle-settle anchor (kH8ReversalSettling = 4).
                *t_ms += 1;
                h.write_u32(h8_r.start + 4, *t_ms).unwrap();
                assert_eq!(
                    h.call(
                        &CallSpec::new(
                            h8_va,
                            [GR4_HOOK_STATE_VA, FAKE_ALC_VA, lfc_r.start, h8_r.start],
                        )
                        .with_allowed_writes(vec![hook_state_range(), lfc_r]),
                    )
                    .unwrap()
                    .r0,
                    4
                );
                *t_ms += 5;
                h.write_u32(h8_r.start + 4, *t_ms).unwrap();
                assert_eq!(
                    h.call(
                        &CallSpec::new(
                            h8_va,
                            [GR4_HOOK_STATE_VA, FAKE_ALC_VA, lfc_r.start, h8_r.start],
                        )
                        .with_allowed_writes(vec![hook_state_range(), lfc_r]),
                    )
                    .unwrap()
                    .r0,
                    5
                );
                *rev_done = true;
            } else {
                h.write_u8(lfc_r.start + LFC_BUSY, 0).unwrap();
                h.write_u32(h8_r.start, target as u32).unwrap();
                h.write_u32(h8_r.start + 4, *t_ms).unwrap();
                h.write_u16(h8_r.start + 8, max_pps).unwrap();
                h.write_u16(h8_r.start + 10, ec.temp_dc as u16).unwrap();
                h.write_u8(h8_r.start + 12, u8::from(flyby)).unwrap();
                let rc = h
                    .call(
                        &CallSpec::new(
                            h8_va,
                            [GR4_HOOK_STATE_VA, FAKE_ALC_VA, lfc_r.start, h8_r.start],
                        )
                        .with_allowed_writes(vec![hook_state_range(), lfc_r]),
                    )
                    .unwrap()
                    .r0;
                assert!(matches!(rc, 0 | 6));
            }
            if flyby {
                h.write_u8(lfc_r.start + LFC_BUSY, 1).unwrap();
                h.write_u32(lfc_r.start + LFC_CUR_DIR, want_dir).unwrap();
                h.write_u32(fb_req.start, 1_500).unwrap();
                h.write_u32(fb_req.start + 4, *t_ms * 1_000).unwrap();
                h.write_u16(fb_req.start + 8, clamped_pps).unwrap();
                assert_eq!(
                    h.call(
                        &CallSpec::new(
                            fb_va,
                            [GR4_HOOK_STATE_VA, lfc_r.start, fb_req.start, fb_out.start],
                        )
                        .with_allowed_writes(vec![hook_state_range(), fb_out]),
                    )
                    .unwrap()
                    .r0,
                    1
                );
                h.write_u8(lfc_r.start + LFC_BUSY, 0).unwrap();
                *fb_cnt += 1;
            }
            let tgt_i16 = target.clamp(
                gr_af_core::profiles::ricoh_gr4::POS_MIN_STEPS,
                gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS,
            ) as i16;
            if tgt_i16 != *cur_p {
                *cur_near = tgt_i16 > *cur_p;
                *cur_p = tgt_i16;
            }
            *t_ms += if active_sm == 26 { 3 } else { 8 };
        };

        match emu_cmd.to_af_command() {
            FrameAfCommand::WaitFrames { coadd_frames, .. } => {
                saw_wait = true;
                now_ms += u32::from(coadd_frames.max(1)) * 17;
            }
            FrameAfCommand::MoveTo {
                target_pulse,
                max_pps,
                flyby,
                ..
            } => {
                moves += 1;
                drive_to(
                    &mut h,
                    &mut pulse,
                    &mut near,
                    &mut now_ms,
                    target_pulse,
                    max_pps,
                    flyby,
                    &mut reversal_done,
                    &mut flyby_stamps,
                );
            }
            FrameAfCommand::MoveVia {
                via_pulse,
                target_pulse,
                max_pps,
                ..
            } => {
                moves += 1;
                drive_to(
                    &mut h,
                    &mut pulse,
                    &mut near,
                    &mut now_ms,
                    via_pulse,
                    max_pps,
                    false,
                    &mut reversal_done,
                    &mut flyby_stamps,
                );
                drive_to(
                    &mut h,
                    &mut pulse,
                    &mut near,
                    &mut now_ms,
                    target_pulse,
                    max_pps,
                    false,
                    &mut reversal_done,
                    &mut flyby_stamps,
                );
            }
            FrameAfCommand::MoveAndFinish {
                via_pulse,
                target_pulse,
                max_pps,
                status,
                ..
            } => {
                moves += 1;
                if let Some(vp) = via_pulse {
                    drive_to(
                        &mut h,
                        &mut pulse,
                        &mut near,
                        &mut now_ms,
                        vp,
                        max_pps,
                        false,
                        &mut reversal_done,
                        &mut flyby_stamps,
                    );
                }
                drive_to(
                    &mut h,
                    &mut pulse,
                    &mut near,
                    &mut now_ms,
                    target_pulse,
                    max_pps,
                    false,
                    &mut reversal_done,
                    &mut flyby_stamps,
                );
                final_status = Some(status);
                break;
            }
            FrameAfCommand::Finish(status) => {
                final_status = Some(status);
                break;
            }
            FrameAfCommand::SwitchThenMove { .. } => {
                unreachable!("PackedAfCommand::to_af_command never emits SwitchThenMove")
            }
        }
    }

    // H9 S2 handoff (simulate CAF SM=23 if still in SM=9 only when testing bypass).
    let h9_sm = if (19..=28).contains(&active_sm) {
        active_sm
    } else {
        23
    };
    let h9_svr = ec.force_h9_svr.unwrap_or(svr);
    h.write_u32(h9_r.start, now_ms).unwrap();
    h.write_u32(h9_r.start + 4, now_ms * 1_000).unwrap();
    h.write_u8(h9_r.start + 8, u8::from(ec.s2_held)).unwrap();
    h.write_u8(h9_r.start + 9, h9_svr).unwrap();
    h.write_u8(h9_r.start + 10, 0).unwrap();
    h.write_u8(h9_r.start + 11, h9_sm).unwrap();
    let h9_rc = h
        .call(
            &CallSpec::new(
                art.hooks_ext.export_va("gr4_h9_on_revert_msg").unwrap(),
                [GR4_HOOK_STATE_VA, FAKE_LVC_VA, h9_r.start, 0],
            )
            .with_allowed_writes(vec![hook_state_range()]),
        )
        .unwrap()
        .r0;
    if h9_rc == 1 {
        assert_eq!(
            h.read_u32(GR4_HOOK_STATE_VA + HS_S2_TS_US).unwrap(),
            now_ms * 1_000
        );
        // Verify 0x53653910(lvc, 1, 0) ACK fired BEFORE StopLV disarms for capture.
        assert_eq!(
            log.borrow().events.last(),
            Some(&StockEvent::CompletionAck {
                lvc: FAKE_LVC_VA,
                ok: 1,
                arg2: 0,
            })
        );
        assert_eq!(
            h.call(
                &CallSpec::new(
                    art.hooks_ext.export_va("gr4_h9_poll_abort").unwrap(),
                    [GR4_HOOK_STATE_VA, FAKE_LVC_VA, 1 | 4, now_ms + 5],
                )
                .with_allowed_writes(vec![hook_state_range()]),
            )
            .unwrap()
            .r0,
            1
        );
    }

    // H7 exit restore (cmd 0x590a(0)).
    assert_eq!(
        h.call(
            &CallSpec::new(h7_rest_va, [GR4_HOOK_STATE_VA, FAKE_ALC_VA, 0, 0])
                .with_allowed_writes(vec![hook_state_range()]),
        )
        .unwrap()
        .r0,
        0
    );

    // Every emitted trace record in the ring must decode cleanly with 0 CRC errors.
    let ring_bytes = h.read_bytes(ring_r.start, ring_r.len() as usize).unwrap();
    let rep = decode_trace_ring(&ring_bytes).expect("decode episode trace ring");
    assert!(rep.rejected.is_empty());
    assert_eq!(rep.records.len(), ticks.min(8));
    assert_eq!(rep.header.write_seq, ticks as u32);

    let events = log.borrow();
    let mut max_pps_seen = 0u16;
    let mut h9_acks = 0usize;
    let mut h9_reverts = 0usize;
    for ev in &events.events {
        match ev {
            StockEvent::MoveFocus { pps, .. } => {
                assert!(*pps <= pps_limit, "{}: pps {pps} > {pps_limit}", ec.name);
                max_pps_seen = max_pps_seen.max(*pps);
            }
            StockEvent::CompletionAck { ok, arg2, .. } => {
                assert_eq!((*ok, *arg2), (1, 0));
                h9_acks += 1;
            }
            StockEvent::RequestModeSwitch { .. } => h9_reverts += 1,
            _ => {}
        }
    }
    verify_caves_intact(&h);

    EpisodeResult {
        status: final_status.unwrap_or(AfStatus::Failed),
        final_pulse: pulse,
        ticks,
        moves,
        flyby_stamps,
        max_step_insns,
        saw_sm26,
        saw_wait,
        h9_rc,
        h9_acks,
        h9_reverts,
        max_pps_seen,
        reversal_stopped_and_dispatched: reversal_done,
    }
}

#[test]
fn closed_loop_s1_lock_s2_scenarios_bit_exact_with_host() {
    // (a) Daylight fast lock (initial slew + optional confirm/finish move, 1..=3)
    //     with H11 Core 3 head box + H9 direct S2 ACK.
    let day = run_closed_loop_episode(&EpisodeConfig {
        name: "daylight_single_move",
        rung: FrontierRung::F5VisionPrior,
        cold_temp: false,
        temp_dc: 250,
        l1_unlocked: true,
        start_p: 10,
        true_p: 45,
        ev_q4: 128, // EV +8
        pdaf_on: true,
        stacked: 1,
        use_core3: true,
        run_pre_s1: false,
        s2_held: true,
        force_h9_svr: Some(0),
        inject_mid_slew_reversal: false,
    });
    assert_eq!(day.status, AfStatus::Locked);
    assert!(
        (day.final_pulse - 45).abs() <= 4,
        "day final={}",
        day.final_pulse
    );
    assert!(day.moves >= 1 && day.moves <= 3, "day moves={}", day.moves);
    assert_eq!((day.h9_rc, day.h9_acks, day.h9_reverts), (1, 1, 0));
    assert!(day.max_pps_seen <= GR4_MAX_WARM_PPS);

    // (b) Dim multi-frame stack (EV -2, 4-slot H1 stack, SVR=1 -> H9 falls back to SM->9).
    let dim = run_closed_loop_episode(&EpisodeConfig {
        name: "dim_multiframe_stack",
        rung: FrontierRung::F2InfoStack,
        cold_temp: false,
        temp_dc: 200,
        l1_unlocked: true,
        start_p: 0,
        true_p: 35,
        ev_q4: -32, // EV -2
        pdaf_on: true,
        stacked: 4,
        use_core3: false,
        run_pre_s1: false,
        s2_held: true,
        force_h9_svr: Some(1),
        inject_mid_slew_reversal: false,
    });
    assert_eq!(dim.status, AfStatus::Locked);
    assert!(
        (dim.final_pulse - 35).abs() <= 8,
        "dim final={}",
        dim.final_pulse
    );
    assert_eq!((dim.h9_rc, dim.h9_acks, dim.h9_reverts), (0, 0, 1));

    // (c) Outer-37% 400 Hz fly-by CDAF sweep (no PDAF, zaf=NULL, SM=26, H9 ACK).
    let cdaf = run_closed_loop_episode(&EpisodeConfig {
        name: "outer37_400hz_cdaf",
        rung: FrontierRung::F3FlybyCdaf,
        cold_temp: false,
        temp_dc: 250,
        l1_unlocked: true,
        start_p: 0,
        true_p: 40,
        ev_q4: 96, // EV +6
        pdaf_on: false,
        stacked: 1,
        use_core3: false,
        run_pre_s1: false,
        s2_held: true,
        force_h9_svr: Some(0),
        inject_mid_slew_reversal: false,
    });
    assert!(
        cdaf.saw_sm26,
        "outer-37% bright CDAF must request SM=26 (400 Hz)"
    );
    assert!(
        cdaf.flyby_stamps >= 1,
        "expected >= 1 unmasked fly-by DMA stamp"
    );
    assert_eq!(cdaf.status, AfStatus::Locked);
    assert!(
        (cdaf.final_pulse - 40).abs() <= 12,
        "cdaf final={}",
        cdaf.final_pulse
    );
    assert_eq!((cdaf.h9_rc, cdaf.h9_acks, cdaf.h9_reverts), (1, 1, 0));

    // (d) Cold (0.0 C) F6 pre-S1 + mid-slew direction-reversal stop-before-retarget.
    let cold = run_closed_loop_episode(&EpisodeConfig {
        name: "cold_f6_reversal",
        rung: FrontierRung::F6PreS1Mode0,
        cold_temp: true,
        temp_dc: 0,
        l1_unlocked: true,
        start_p: 70,
        true_p: 20,
        ev_q4: 96,
        pdaf_on: true,
        stacked: 1,
        use_core3: true,
        run_pre_s1: true,
        s2_held: true,
        force_h9_svr: Some(0),
        inject_mid_slew_reversal: true,
    });
    assert!(cold.reversal_stopped_and_dispatched);
    assert!(cold.max_pps_seen <= GR4_MAX_COLD_PPS);
    assert_eq!(cold.status, AfStatus::Locked);
    assert_eq!((cold.h9_rc, cold.h9_acks, cold.h9_reverts), (1, 1, 0));

    eprintln!(
        "GR4_M2E_EPISODES: day(ticks={},moves={},p={},max_insns={}) \
         dim(ticks={},moves={},wait={},p={},max_insns={}) \
         cdaf(ticks={},moves={},flyby={},sm26={},p={},max_insns={}) \
         cold(ticks={},moves={},p={},max_pps={},max_insns={})",
        day.ticks,
        day.moves,
        day.final_pulse,
        day.max_step_insns,
        dim.ticks,
        dim.moves,
        dim.saw_wait,
        dim.final_pulse,
        dim.max_step_insns,
        cdaf.ticks,
        cdaf.moves,
        cdaf.flyby_stamps,
        cdaf.saw_sm26,
        cdaf.final_pulse,
        cdaf.max_step_insns,
        cold.ticks,
        cold.moves,
        cold.final_pulse,
        cold.max_pps_seen,
        cold.max_step_insns,
    );
}

// =============================================================================
// 8. Stage A `gr4_af_trace_v1` Unicorn encode -> CRC32 -> decode round-trip
// =============================================================================

#[test]
fn gr4_af_trace_v1_unicorn_roundtrip_wrap_crc_and_truncation() {
    let art = artifacts();
    let (mut h, _) = new_synth_harness(false);
    let init_va = art.hooks_ext.export_va("gr4_trace_v1_ring_init").unwrap();
    let enc_va = art.hooks_ext.export_va("gr4_trace_v1_encode").unwrap();
    let push_va = art.hooks_ext.export_va("gr4_trace_v1_ring_push").unwrap();

    let cap = 4usize;
    let ring_len = GR4_TRACE_V1_RING_HEADER_LEN + cap * GR4_TRACE_V1_RECORD_LEN;
    let ring = h.alloc_scratch(ring_len as u32, 4).unwrap();
    let draft_r = h.alloc_scratch(GR4_TRACE_V1_RECORD_LEN as u32, 4).unwrap();

    // Undersized ring rejected; valid 4-slot ring accepted.
    assert_eq!(
        h.call(&CallSpec::new(init_va, [ring.start, 100, 0, 0]))
            .unwrap()
            .r0,
        0
    );
    assert_eq!(
        h.call(
            &CallSpec::new(init_va, [ring.start, ring_len as u32, 0, 0])
                .with_allowed_writes(vec![ring]),
        )
        .unwrap()
        .r0,
        cap as u32
    );

    let make_rec = |k: u32| -> Gr4AfTraceV1 {
        let mut sad_taps = [0u32; GR4_TRACE_V1_SAD_TAPS];
        for (i, slot) in sad_taps.iter_mut().enumerate() {
            *slot = match i {
                0 => 0,
                1 => 1,
                24 => 0x7fff_ffff,
                48 => 0xffff_ffff,
                _ => (k + 1).wrapping_mul(0x0101_0001) ^ ((i as u32) * 97_531),
            };
        }
        Gr4AfTraceV1 {
            // Deliberately zero framing fields so emulated A7RTOS must stamp them.
            magic: 0,
            version: 0,
            record_len: 0,
            seq: 0xdead,
            crc32: 0xbeef,
            flags: TRACE_FLAG_HAS_S1
                | TRACE_FLAG_HAS_LOCK
                | TRACE_FLAG_HAS_S2
                | TRACE_FLAG_IN_MOTION
                | TRACE_FLAG_H9_BYPASSED
                | if k == 0 { TRACE_FLAG_PRE_S1 } else { 0 },
            frame_id: 1_000 + k,
            frame_ts_us: 10_000 + k * 2_500,
            s1_ts_us: 9_500,
            lock_ts_us: 22_000 + k,
            s2_ts_us: 25_000 + k,
            cdaf_h: 0x1000_0000 + k * 17,
            cdaf_v: 0x2000_0000 + k * 31,
            cdaf_y: 0x00ff_0000 + k * 7,
            sensor_mode_sm: [9, 20, 21, 23, 26][(k as usize) % 5],
            svr: [0, 1, 3, 7][(k as usize) % 4],
            stacked_slots: ((k % 8) + 1) as u8,
            valid_ring_slots: 8,
            lens_pulse: -160 + (k as i16) * 80,
            target_pulse: 400 - (k as i16) * 60,
            lens_pps: 1_500 + (k as u16) * 100,
            lens_dir: [-1, 0, 1][(k as usize) % 3],
            focus_ctrl_mode: (k % 5) as u8,
            gyro_x: -12_345 + (k as i16) * 11,
            gyro_y: 23_456 - (k as i16) * 13,
            gyro_z: -77 + (k as i16),
            gyro_ready: 1,
            core3_status: (k % 6) as u8,
            core3_tile_mask: 0x0010 | ((k as u16) & 7),
            core3_age_frames: (k % 7) as u8,
            h9_state: (k % 5) as u8,
            temp_dc: -50 + (k as i16) * 50,
            dir_diff_pls: 5 + (k as i16),
            sad_valid_lo: u32::MAX,
            sad_valid_hi: 0x0001_ffff,
            sad_taps,
            cave_cmd_lo: 0x8000_002d ^ k,
            cave_cmd_hi: 0x3021_09c4 ^ (k << 8),
        }
    };

    // Push 7 records into the 4-slot ring -> wraps 3 times, retaining seq 3,4,5,6.
    for k in 0..7u32 {
        h.write_bytes(draft_r.start, &make_rec(k).to_raw_bytes())
            .unwrap();
        let next_seq = h
            .call(
                &CallSpec::new(push_va, [ring.start, draft_r.start, 0, 0])
                    .with_allowed_writes(vec![ring]),
            )
            .unwrap()
            .r0;
        assert_eq!(next_seq, k + 1);
    }

    let raw_ring = h.read_bytes(ring.start, ring_len).unwrap();
    let rep = decode_trace_ring(&raw_ring).expect("decode wrapped ring");
    assert_eq!(rep.header.magic, GR4_TRACE_V1_RING_MAGIC);
    assert_eq!(rep.header.capacity_slots, 4);
    assert_eq!(rep.header.write_seq, 7);
    assert_eq!(rep.header.overwritten, 3);
    assert_eq!(rep.truncated_tail_bytes, 0);
    assert!(rep.rejected.is_empty());
    assert_eq!(rep.records.len(), 4);
    for (idx, k) in (3..7u32).enumerate() {
        let want_bytes = make_rec(k).encode(k);
        let want = Gr4AfTraceV1::decode(&want_bytes).unwrap();
        assert_eq!(rep.records[idx], want, "lossless mismatch at seq={k}");
        assert_eq!(rep.records[idx].to_raw_bytes(), want_bytes);
        assert_eq!(rep.records[idx].magic, GR4_TRACE_V1_MAGIC);
        assert_eq!(rep.records[idx].version, GR4_TRACE_V1_VERSION);
    }

    // Standalone `gr4_trace_v1_encode` + sequential stream with bit-flip + truncated tail.
    let mut stream = Vec::new();
    for k in 0..3u32 {
        h.write_bytes(draft_r.start, &make_rec(k).to_raw_bytes())
            .unwrap();
        let crc = h
            .call(
                &CallSpec::new(enc_va, [draft_r.start, k, 0, 0]).with_allowed_writes(vec![draft_r]),
            )
            .unwrap()
            .r0;
        let bytes = h
            .read_bytes(draft_r.start, GR4_TRACE_V1_RECORD_LEN)
            .unwrap();
        assert_eq!(crc, crc32_ieee(&bytes[..GR4_TRACE_V1_RECORD_LEN - 4]));
        stream.extend_from_slice(&bytes);
    }
    // Flip 1 bit inside record 1's 49-tap SAD payload and append a 137-byte truncated tail.
    stream[GR4_TRACE_V1_RECORD_LEN + 120] ^= 0x40;
    stream.extend_from_slice(&make_rec(9).encode(9)[..137]);

    let srep = decode_trace_stream(&stream);
    assert_eq!(srep.truncated_tail_bytes, 137);
    assert_eq!(srep.records.len(), 2);
    assert_eq!([srep.records[0].seq, srep.records[1].seq], [0, 2]);
    assert_eq!(srep.rejected.len(), 1);
    assert_eq!(srep.rejected[0].0, GR4_TRACE_V1_RECORD_LEN);
    assert!(matches!(
        srep.rejected[0].1,
        TraceDecodeError::CrcMismatch { .. }
    ));

    // Truncated ring dump (header + 2 full slots + 91 partial bytes).
    let trunc_ring = &raw_ring[..GR4_TRACE_V1_RING_HEADER_LEN + 2 * GR4_TRACE_V1_RECORD_LEN + 91];
    let trep = decode_trace_ring(trunc_ring).expect("decode truncated ring");
    assert_eq!(trep.truncated_tail_bytes, 91);
    assert_eq!(trep.records.len(), 2); // slots 0 (seq=4) and 1 (seq=5)
    assert_eq!(trep.rejected.len(), 2); // slot 3 (missing) and slot 2 (91 B partial)
    assert!(trep
        .rejected
        .iter()
        .all(|(_, e)| matches!(e, TraceDecodeError::Truncated { .. })));

    // Flipped bit in slot 1 of the full ring rejects only slot 1.
    let mut bad_ring = raw_ring;
    bad_ring[GR4_TRACE_V1_RING_HEADER_LEN + GR4_TRACE_V1_RECORD_LEN + 200] ^= 0x08;
    let brep = decode_trace_ring(&bad_ring).unwrap();
    assert_eq!(brep.records.len(), 3);
    assert_eq!(brep.rejected.len(), 1);
    assert_eq!(brep.rejected[0].0, 1);
    assert!(matches!(
        brep.rejected[0].1,
        TraceDecodeError::CrcMismatch { .. }
    ));
}

// =============================================================================
// 9. `gr-fw` hard safety fence & read-only `gr4_full.bin` verification
// =============================================================================

fn decode_arm_bl(word: u32, pc_va: u32) -> Option<u32> {
    if (word & 0xff00_0000) != 0xeb00_0000 {
        return None;
    }
    let imm24 = (word & 0x00ff_ffff) as i32;
    let signed = (imm24 << 8) >> 6; // sign-extend 24-bit and shift left 2
    Some((pc_va as i64 + 8 + i64::from(signed)) as u32)
}

fn verify_synthetic_safety_fence() {
    let expected_tags = [
        "BOOTPARA", "DRAMPARA", "PARTPARA", "M0", "BOOT", "CPU", "SRIC", "FDRVPARA",
    ];
    let actual_tags: Vec<&str> = PartitionKind::FORBIDDEN.iter().map(|k| k.tag()).collect();
    assert_eq!(actual_tags, expected_tags);
    for kind in PartitionKind::FORBIDDEN {
        assert_eq!(kind.safety_policy(), PartitionSafetyPolicy::Forbidden);
        assert_eq!(
            PatchSpec::new(kind, 0, vec![0x00]),
            Err(SafetyViolation::ForbiddenPartition(kind))
        );
    }
    let probes = run_fence_self_test(&[]);
    assert_eq!(probes.len(), 8);
    assert!(probes.iter().all(|p| p.rejected));

    // Verify GR IV v1.21 PatchOverlay blocks boot vectors, ID header, and L1 MMU table.
    let stock = A7RtosImage::from_synthetic(synthetic_gr4_cave_layout(), vec![0u8; 0x8000]);
    for bad_va in [
        0x5300_0000u32,
        0x5300_0d4c,
        0x5300_2000,
        0x5300_21fc,
        0x5300_4000,
    ] {
        let mut ov = PatchOverlay::new();
        ov.add_cave_bytes("forbidden_probe", bad_va, vec![0u8; 4]);
        let err = ov
            .apply(&stock)
            .expect_err("forbidden zone must be rejected");
        assert!(
            matches!(
                err,
                PatchError::ForbiddenZone { .. }
                    | PatchError::OutsideAllowedRegion { .. }
                    | PatchError::OutsideCaveWindow { .. }
            ),
            "va={bad_va:#010x}: {err:?}"
        );
    }
}

fn verify_real_gr4_firmware(fw_path: &Path) {
    let art = artifacts();
    let meta_before = fs::metadata(fw_path).expect("stat gr4_full.bin");
    let raw = fs::read(fw_path).expect("read gr4_full.bin (read-only)");
    let full_sha_before = sha256_hex(&raw);

    let _cksum = verify_unpacked_checksum(&raw).expect("gr4_full.bin checksum");
    let table = parse_partitions(&raw).expect("parse gr4_full.bin partitions");
    let rtos_entry = table
        .get(PartitionKind::Rtos)
        .expect("RTOS partition in gr4_full.bin");
    let spec = FirmwareModel::Gr4V121.spec();
    assert_eq!(rtos_entry.payload_offset, spec.rtos_file_offset);
    assert_eq!(rtos_entry.payload_len, spec.layout.image_size as usize);

    // Record SHA-256 & prove write-blocking for all 8 forbidden partitions.
    let mut forbidden_digests = Vec::new();
    for kind in PartitionKind::FORBIDDEN {
        assert_eq!(
            PatchSpec::for_partition(&table, kind, 0, vec![0xaa]),
            Err(SafetyViolation::ForbiddenPartition(kind))
        );
        if let Some(entry) = table.get(kind) {
            assert_eq!(entry.policy, PartitionSafetyPolicy::Forbidden);
            assert!(
                entry.end_offset() <= rtos_entry.payload_offset
                    || entry.header_offset >= rtos_entry.end_offset(),
                "{} overlaps RTOS",
                kind.tag()
            );
            for probe_off in [
                entry.header_offset,
                entry.payload_offset,
                entry.end_offset().saturating_sub(1),
            ] {
                assert_eq!(
                    PatchSpec::for_file_offset(&table, probe_off, vec![0x55]),
                    Err(SafetyViolation::ForbiddenPartition(kind)),
                    "{} @ {probe_off:#x} must be write-blocked",
                    kind.tag()
                );
            }
            let slice = &raw[entry.header_offset..entry.end_offset()];
            forbidden_digests.push((
                kind,
                entry.header_offset,
                entry.end_offset(),
                sha256_hex(slice),
            ));
        }
    }

    let rtos_slice = &raw[rtos_entry.payload_offset..rtos_entry.end_offset()];
    let stock = A7RtosImage::from_rtos_bytes(FirmwareModel::Gr4V121, rtos_slice)
        .expect("verify GR4 v1.21 A7RTOS SHA-256");

    // Verify all 24 hook entry/call-site 4-byte SHA-256s + 4 ARM32 BL targets.
    for site in GR4_V121_HOOK_SITES {
        let word_bytes = stock.slice_va(site.va, 4).expect(site.name);
        assert_eq!(
            sha256_hex(word_bytes),
            site.word_sha256,
            "hook site {} @ {:#010x} digest mismatch",
            site.name,
            site.va
        );
        if let Some(want_target) = site.expected_bl_target {
            let word =
                u32::from_le_bytes([word_bytes[0], word_bytes[1], word_bytes[2], word_bytes[3]]);
            assert_eq!(
                decode_arm_bl(word, site.va),
                Some(want_target),
                "hook site {} BL target mismatch",
                site.name
            );
        }
    }

    // Verify CAVE_B (4,784 B) and CAVE_A (7,680 B) are 100% uniform 0x00.
    let cave_b_raw = stock
        .slice_va(GR4_CAVE_B_VA, GR4_CAVE_B_MAX as usize)
        .unwrap();
    let cave_a_raw = stock
        .slice_va(GR4_CAVE_A_VA, GR4_CAVE_A_MAX as usize)
        .unwrap();
    assert!(cave_b_raw.iter().all(|&b| b == 0), "CAVE_B not empty");
    assert!(cave_a_raw.iter().all(|&b| b == 0), "CAVE_A not empty");

    // Verify L1 MMU descriptors: 0x530..=0x54f are AP=6 RO, XN=0 (0x1c826);
    // 0x50a (Core 3 IPC) is AP=3 non-cached shareable RW (0x14c22).
    let read_l1 = |mb: u32| -> u32 {
        let b = stock.slice_va(0x5300_4000 + mb * 4, 4).unwrap();
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    };
    for mb in 0x530..=0x54fu32 {
        assert_eq!(
            read_l1(mb),
            (mb << 20) | 0x1c826,
            "L1[{mb:#x}] AP=6 RO drift"
        );
    }
    assert_eq!(read_l1(0x50a), 0x50a1_4c22, "L1[0x50a] IPC drift");

    // Verify standalone CAVE_B hooks + 3 BLX hooks pass PatchOverlay::apply in RAM.
    let site_sha = |va: u32| -> &'static str {
        GR4_V121_HOOK_SITES
            .iter()
            .find(|s| s.va == va)
            .unwrap()
            .word_sha256
    };
    let mut standalone_ov = PatchOverlay::new();
    standalone_ov.add_compiled_cave(&art.hooks_in_cave_b.cave);
    standalone_ov.add_bl_hook(
        "h2_gate_1",
        GR4_VA_ZAF_GATE_CALL_1,
        CaveIsa::Arm,
        art.hooks_in_cave_b
            .export_va("gr4_h2_is_caf_zaf_gate")
            .unwrap(),
        site_sha(GR4_VA_ZAF_GATE_CALL_1),
    );
    standalone_ov.add_bl_hook(
        "h2_gate_2",
        GR4_VA_ZAF_GATE_CALL_2,
        CaveIsa::Arm,
        art.hooks_in_cave_b
            .export_va("gr4_h2_is_caf_zaf_gate")
            .unwrap(),
        site_sha(GR4_VA_ZAF_GATE_CALL_2),
    );
    standalone_ov.add_bl_hook(
        "h9_revert",
        GR4_VA_LVC_REVERT_BL,
        CaveIsa::Arm,
        art.hooks_in_cave_b
            .export_va("gr4_h9_lvc_revert_blx")
            .unwrap(),
        site_sha(GR4_VA_LVC_REVERT_BL),
    );
    let _standalone = standalone_ov
        .apply(&stock)
        .expect("standalone CAVE_B overlay");

    // Verify co-resident ARM32 BLX reach to HOOKS_RO_EXT for all 3 direct call sites.
    for (va, sym) in [
        (GR4_VA_ZAF_GATE_CALL_1, "gr4_h2_is_caf_zaf_gate"),
        (GR4_VA_ZAF_GATE_CALL_2, "gr4_h2_is_caf_zaf_gate"),
        (GR4_VA_LVC_REVERT_BL, "gr4_h9_lvc_revert_blx"),
    ] {
        let _ = encode_branch_link(va, CaveIsa::Arm, art.hooks_ext.export_va(sym).unwrap())
            .expect("BLX in range of HOOKS_RO_EXT");
    }

    // Splice real CAVE_A + CAVE_B into an in-RAM copy of real GR IV v1.21 A7RTOS
    // and execute under FPU-off + AP=6 RO, calling REAL stock 0x53882d00!
    let mut ov = PatchOverlay::new();
    ov.add_cave_bytes(
        "gr4_frontier_cave_b",
        GR4_CAVE_B_VA,
        art.frontier.cave_b_bytes.clone(),
    );
    ov.add_cave_bytes(
        "gr4_frontier_cave_a",
        GR4_CAVE_A_VA,
        art.frontier.cave_a_bytes.clone(),
    );
    let applied = ov
        .apply(&stock)
        .expect("splice CAVE_A + CAVE_B onto real GR4");
    let mut h = RtosHarness::new_fpu_disabled(applied.image).expect("real GR4 FPU-off harness");
    h.map_rx_region(
        GR4_HOOKS_RO_EXT_VA,
        GR4_HOOKS_RO_EXT_MAX,
        &art.hooks_ext.cave.bytes,
    )
    .unwrap();
    let log = Rc::new(RefCell::new(StubLog::default()));
    install_stock_stubs(&mut h, &log, false); // keep REAL stock 0x53882d00 unstubbed!

    let cfg = default_cfg(FrontierRung::F5VisionPrior, false);
    let ctx = FrontierCtx {
        l1_unlocked: true,
        ..FrontierCtx::DEFAULT
    };
    let ctrl = init_hook_and_ctrl(&mut h, &cfg, &ctx);

    // Stock `0x53882d00` returns 1 for `SM in 19..=28`; for `SM` outside `19..=28`
    // it calls `0x538aeb10` (a Meyers singleton getter guarded by `__cxa_guard` at
    // `0x55399250`, object `0x5539923c`, whose return value `0x53882d28` discards
    // via `mov r0, #0`). Mark the guard initialized (post-boot state) so both real
    // `0x53882d00` and real `0x538aeb10` execute with zero `.bss` writes.
    h.write_u32(0x5539_9250, 1).unwrap();
    let cvcs = h.alloc_scratch(0x980, 4).unwrap();
    let h2_gate = art.hooks_ext.export_va("gr4_h2_is_caf_zaf_gate").unwrap();
    for (sm, want) in [
        (9u32, 0u32),
        (20, 1),
        (21, 0),
        (23, 0),
        (26, 1),
        (28, 1),
        (29, 0),
    ] {
        h.write_u32(cvcs.start + 0x974, sm).unwrap();
        let got = h
            .call(&CallSpec::new(h2_gate, [cvcs.start, 0, 0, 0]))
            .expect("real stock 0x53882d00 via H2 gate")
            .r0;
        assert_eq!(got, want, "real H2 gate mismatch for SM={sm}");
    }

    // Also run one real `gr4_hook_on_s1` tick on the full real-firmware map.
    let mut host = FrontierController::new_fixed(cfg);
    host.reset_with_ctx(ctx);
    let mut zaf = empty_phase49();
    let fr = make_frame(
        &mut zaf,
        FrameSpec {
            ts_q2: 0,
            pulse: 10,
            true_p: 50,
            near: true,
            ev_q4: 128,
            pdaf_on: true,
            cached: true,
            mode: SensorReadoutMode::Sm9Lv60,
            svr: 0,
            stacked: 1,
            subj_mask: GR4_ALL_TILES_MASK,
            gyro_q8: 2,
        },
    );
    let zaf_r = h
        .alloc_scratch_init(&encode_zaf(fr.zaf.expect("zaf present")), 4)
        .unwrap();
    let fr_r = h
        .alloc_scratch_init(&encode_frame_arm32(&fr, zaf_r.start), 4)
        .unwrap();
    let out = h
        .call(
            &CallSpec::new(
                art.hooks_ext.export_va("gr4_hook_on_s1").unwrap(),
                [GR4_HOOK_STATE_VA, ctrl.start, fr_r.start, 1_000],
            )
            .with_allowed_writes(vec![hook_state_range(), ctrl]),
        )
        .expect("gr4_hook_on_s1 on real GR4 image");
    assert_eq!(out.r0_r1_u64(), host.on_s1_fixed(Some(&fr)).0);
    verify_caves_intact(&h);

    // Re-verify every byte of every forbidden partition & on-disk file untouched.
    let raw_after = fs::read(fw_path).expect("re-read gr4_full.bin");
    let meta_after = fs::metadata(fw_path).expect("re-stat gr4_full.bin");
    assert_eq!(meta_before.len(), meta_after.len());
    assert_eq!(meta_before.modified().ok(), meta_after.modified().ok());
    assert_eq!(sha256_hex(&raw_after), full_sha_before);
    for (kind, start, end, digest) in &forbidden_digests {
        assert_eq!(
            &sha256_hex(&raw_after[*start..*end]),
            digest,
            "forbidden partition {} mutated",
            kind.tag()
        );
    }

    eprintln!(
        "VERIFIED: GR4 v1.21 M2E (24/24 hook sites, CAVE_B={}B/CAVE_A={}B zero, \
         32/32 L1 AP=6, {}/8 forbidden partitions present & 8/8 blocked, \
         real 0x53882d00 interwork OK, disk SHA {} untouched)",
        GR4_CAVE_B_MAX,
        GR4_CAVE_A_MAX,
        forbidden_digests.len(),
        &full_sha_before[..16],
    );
}

#[test]
fn gr_fw_safety_fence_and_real_gr4_v121_or_synthetic_stub() {
    verify_synthetic_safety_fence();
    match firmware_dir_from_env() {
        Some(dir) => {
            let fw_path = dir.join(FirmwareModel::Gr4V121.spec().unpacked_filename);
            if fw_path.is_file() {
                verify_real_gr4_firmware(&fw_path);
            } else {
                eprintln!(
                    "skipping real GR4 v1.21 verification ({} absent; synthetic stub verified)",
                    fw_path.display()
                );
            }
        }
        None => {
            eprintln!(
                "skipping real GR4 v1.21 verification ({GR_FW_DIR_ENV} unset; synthetic stub verified)"
            );
        }
    }
}
