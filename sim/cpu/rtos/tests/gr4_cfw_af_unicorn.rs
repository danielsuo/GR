#![forbid(unsafe_code)]

//! Unicorn ARM32 (Cortex-A7) cold-emulation verification suite (`U01`–`U08`)
//! for the Ricoh GR IV `v1.21-gr4.1` production on-camera AF patch pack
//! (`fw/hooks/ricoh-gr-iv/af/` + `gr_fw_hooks::targets::ricoh_gr4_cfw_af`).
//!
//! - `u01`..`u08` run 100% offline/hermetically in CI (zero firmware binaries)
//!   against the freshly compiled & audited `armv7a-none-eabi` `CAVE_B`,
//!   `CAVE_A`, and `AF_RO_EXT` (`0x5441_0000..0x5444_0000`) with `FPEXC.EN = 0`
//!   and `AP=6` (`READ | EXEC`) protection.
//! - `real_v121_u01_to_u07_cold_emulation` runs against literal `gr4_full.bin`
//!   and `GR4_boot.bin` when `GR_FW_DIR` is set (gracefully skipping when unset).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::OnceLock;

use gr_fw_hooks::targets::ricoh_gr4_cfw_af::{
    build_gr4_cfw_af_pack, load_and_audit_gr4_cfw_af_pack, transform_rc_local_for_af_camd,
    CompiledGr4CfwAfPack, AF_CAVE_A_CAP, AF_CAVE_A_VA, AF_CAVE_B_CAP, AF_CAVE_B_VA,
    AF_CDAF_STATE_VA, AF_HEADER_MAGIC, AF_HIL_RO_VA, AF_HOOK_STATE_VA, AF_PYR_PIVOT_CANARY,
    AF_PYR_PIVOT_STK_SIZE, AF_PYR_PIVOT_STK_TOP, AF_PYR_PIVOT_STK_VA, AF_RO_EXT_SIZE, AF_RO_EXT_VA,
    AF_STAGE_4K_VA, AF_STATE_4K_VA, AF_TAIL_CANARY, AF_TAIL_CANARY_VA, AF_TRACK_JMPBUF_VA,
    AF_TRK_PIVOT_CANARY, AF_TRK_PIVOT_STK_SIZE, AF_TRK_PIVOT_STK_TOP, AF_TRK_PIVOT_STK_VA,
    CFW_BOOT_MAGIC, CFW_FLAG_AF_ALL, CFW_FLAG_AF_DEFAULT, CFW_FLAG_AF_F6_PRE_S1,
    CFW_FLAG_AF_F7_PYRAMID, CFW_FLAG_AF_FENCE, CFW_FLAG_AF_H2, CFW_FLAG_AF_H9,
    CFW_FLAG_MASTER_ARMED, CFW_KILLSW_FAULT_VA, CFW_KILLSW_FLAGS_VA, CFW_KILLSW_MAGIC_VA,
    GR4_CFW_AF_HUNKS, GR4_RTOS_CONTAINER_OFFSET, GR4_RTOS_LOAD_BASE, GR4_RTOS_STOCK_SIZE,
};
use sha2::{Digest, Sha256};
use unicorn_engine::unicorn_const::{Arch, Mode, Prot};
use unicorn_engine::{ArmCpuModel, RegisterARM, Unicorn};

const HALT_VA: u32 = 0x5000_0000;
const IPC_VA: u32 = 0x50ac_0000;
const DOORBELL_VA: u32 = 0x1c25_1000;
const RTOS_MAP_SIZE: u64 = 0x0144_0000; // 0x5300_0000..0x5444_0000
const DATA_BSS_VA: u32 = 0x5500_0000;
const DATA_BSS_SIZE: u64 = 0x0090_0000; // covers .data, .bss, s_mtxMap 0x553A_1CC8
const SCRATCH_VA: u32 = 0x5600_0000;
const SCRATCH_SIZE: u64 = 0x0020_0000;
const STACK_PAGE_VA: u32 = 0x5700_0000; // [0..4K] lo guard, [4K..8K] 4 KiB task stack, [8K..12K] hi guard
const STACK_TOP_VA: u32 = 0x5700_1fc0;
const STACK_GUARD_PAT: u32 = 0x57ac_9a4d;
const LEGACY_BAD_RW_VA: u32 = 0x5f13_f000; // mapped READ-only to trap any D8 write!
const STOCK_MTX_MAP_VA: u32 = 0x553a_1cc8;
const CNTPCT_PER_MS: u64 = 40_000;

// AF_STAGE_4K slot bases.
const STAGE_SAD49_VA: u32 = 0x58fe_1000;
const STAGE_ZAF49_VA: u32 = 0x58fe_11c0;
const STAGE_FACE_VA: u32 = 0x58fe_1280;
const STAGE_CORE3_VA: u32 = 0x58fe_1440;
const STAGE_MLP_VA: u32 = 0x58fe_1600;
const STAGE_H1_VA: u32 = 0x58fe_1680;
const STAGE_SNAP_VA: u32 = 0x58fe_16c0;
const STAGE_DIAG_VA: u32 = 0x58fe_1700;
const AF_EXT_STATE_VA: u32 = 0x58fe_0f00; // +0x00 h11_poll_lock, +0x01 p06_flank_holds

// CfwAfHeader offsets.
const HDR_FLAGS: u32 = 0x0c;
const HDR_LAST_HB_CNTPCT: u32 = 0x20;
const HDR_DUTY_LAST_CNTPCT: u32 = 0x38;
const HDR_REV_IDLE_CNTPCT: u32 = 0x40;
const HDR_CACHED_TEMP_DC: u32 = 0x58;
const HDR_DUTY_USED_MS: u32 = 0x5a;
const HDR_PRE_S1_DUTY_MS: u32 = 0x5c;
const HDR_LAST_DRIVE_DIR: u32 = 0x5e;
const HDR_FENCE_LOCK: u32 = 0x60;
const HDR_H11_FRAME_ID: u32 = 0x68;
const HDR_FENCE_REJECTS: u32 = 0x6c;
const HDR_FENCE_CLAMPS: u32 = 0x70;
const HDR_TIER_B_DROPS: u32 = 0x74;
const HDR_DOORBELL_VA: u32 = 0x7c;

const HS_LAST_APPROACH_DIR: u32 = 8;
const HS_OVERSHOOT_DISABLED: u32 = 9;

const HDR_FL_THERMAL_LATCHED: u32 = 1 << 3;
const HDR_FL_TIER_B_FRESH: u32 = 1 << 4;
const HDR_FL_TRACKING_ACTIVE: u32 = 1 << 5;
const HDR_FL_PRE_S1_IN_FLIGHT: u32 = 1 << 10;
const HDR_FL_NO_OV_PENDING_CLEAR: u32 = 1 << 15;

// Stock helper VAs.
const VA_SNAP_ACQ: u32 = 0x5363_390c;
const VA_SNAP_FIN: u32 = 0x5363_3938;
const VA_SNAP_DIST: u32 = 0x5363_3800;
const VA_AF_NOTIFY: u32 = 0x5360_a4f0;
const VA_LFC_SUBMIT: u32 = 0x5395_26d4;
const VA_LFC_CTRL: u32 = 0x5395_5304;
const VA_CALC_MODE: u32 = 0x5396_b4dc;
const VA_CALC_DIST_TO_INV: u32 = 0x5396_b648;
const VA_CALC_INV_TO_PLS: u32 = 0x5396_b6ec;
const VA_MTX_IS_OWNER: u32 = 0x5390_8550;
const VA_MTX_LOCK: u32 = 0x5390_85c8;
const VA_MTX_UNLOCK: u32 = 0x5390_871c;
const VA_TEMP_READ: u32 = 0x5378_2520;
const VA_ALC_STOP: u32 = 0x5360_e468;
const VA_ALC_NO_OV: u32 = 0x5360_e4e4;
const VA_ALC_CTRL_MODE: u32 = 0x5360_e6c4;
const VA_ALC_MAX_PPS: u32 = 0x5360_e8a8;
const VA_ALC_DIR_DIFF: u32 = 0x5360_e9b8;
const VA_LVC_ACK: u32 = 0x5365_3910;
const VA_LVC_REQ: u32 = 0x5365_39d0;
const VA_TRACK_STOCK: u32 = 0x538e_8b7c;
const VA_SCAN_STOCK: u32 = 0x5362_175c;
const VA_CAF_STOP_SCAN: u32 = 0x5361_a368;
const VA_PEAK_STOCK: u32 = 0x5362_646c;

const ARM_BX_LR: [u8; 4] = 0xe12f_ff1eu32.to_le_bytes();
const ARM_NOP: [u8; 4] = 0xe320_f000u32.to_le_bytes();

fn pack() -> &'static CompiledGr4CfwAfPack {
    static PACK: OnceLock<CompiledGr4CfwAfPack> = OnceLock::new();
    PACK.get_or_init(|| {
        if let Ok(dir) = std::env::var("GR4_CFW_AF_PREBUILT_DIR") {
            let p = PathBuf::from(dir);
            if p.join("af_ro_ext.bin").is_file() {
                return load_and_audit_gr4_cfw_af_pack(&p).expect("audit prebuilt GR4 CFW AF pack");
            }
        }
        build_gr4_cfw_af_pack().expect("build & audit GR4 CFW AF pack")
    })
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .unwrap()
        .to_path_buf()
}

#[derive(Debug, Clone)]
struct CallRec {
    va: u32,
    args: [u32; 7],
    regs_r4_r11: [u32; 8],
    sp: u32,
    lr: u32,
}

#[derive(Default)]
struct EmuState {
    cntpct: u64,
    cntpct_step_per_read: u64,
    cntpct_reads: u64,
    calls: Vec<CallRec>,
    rets: BTreeMap<u32, u32>,
    scan_next_state: Option<u16>,
    peak_next_state: Option<u16>,
    peak_sets_busy: Option<u32>, // lfc VA to mark busy=1 inside PeakReturn
    submit_sets_busy: bool,      // mimic async LFC_SubmitCmd setting [lfc+0xCC]=1
    inv_peer_race: Option<(u32, u64, u16)>, // (lfc, advance_ticks, peer_duty_ms)
    snap_calls_p14: Option<(u32, u32, u32)>, // (lfc, inv_dist, pps)
    inject_panic_at: Option<(u32, u32)>, // (trigger_va, longjmp_va)
    min_sp_task: u32,
    min_sp_trk: u32,
    min_sp_pyr: u32,
    insns: u64,
    track_sp: bool,
    hook_cntpct: bool,
}

fn wr_u64(uc: &mut Unicorn<'_, ()>, va: u32, v: u64) {
    uc.mem_write(u64::from(va), &v.to_le_bytes()).unwrap();
}
fn rd_u64(uc: &Unicorn<'_, ()>, va: u32) -> u64 {
    let mut b = [0u8; 8];
    uc.mem_read(u64::from(va), &mut b).unwrap();
    u64::from_le_bytes(b)
}
fn wr_u32(uc: &mut Unicorn<'_, ()>, va: u32, v: u32) {
    uc.mem_write(u64::from(va), &v.to_le_bytes()).unwrap();
}
fn wr_u16(uc: &mut Unicorn<'_, ()>, va: u32, v: u16) {
    uc.mem_write(u64::from(va), &v.to_le_bytes()).unwrap();
}
fn wr_u8(uc: &mut Unicorn<'_, ()>, va: u32, v: u8) {
    uc.mem_write(u64::from(va), &[v]).unwrap();
}
fn rd_u32(uc: &Unicorn<'_, ()>, va: u32) -> u32 {
    let mut b = [0u8; 4];
    uc.mem_read(u64::from(va), &mut b).unwrap();
    u32::from_le_bytes(b)
}
fn rd_u16(uc: &Unicorn<'_, ()>, va: u32) -> u16 {
    let mut b = [0u8; 2];
    uc.mem_read(u64::from(va), &mut b).unwrap();
    u16::from_le_bytes(b)
}
fn rd_u8(uc: &Unicorn<'_, ()>, va: u32) -> u8 {
    let mut b = [0u8; 1];
    uc.mem_read(u64::from(va), &mut b).unwrap();
    b[0]
}

fn all_stub_vas() -> Vec<u32> {
    let mut v: Vec<u32> = GR4_CFW_AF_HUNKS.iter().map(|h| h.stock_target_va).collect();
    v.extend_from_slice(&[
        VA_SNAP_ACQ,
        VA_SNAP_FIN,
        VA_SNAP_DIST,
        VA_AF_NOTIFY,
        VA_LFC_SUBMIT,
        VA_LFC_CTRL,
        VA_CALC_MODE,
        VA_CALC_DIST_TO_INV,
        VA_CALC_INV_TO_PLS,
        VA_MTX_IS_OWNER,
        VA_MTX_LOCK,
        VA_MTX_UNLOCK,
        VA_TEMP_READ,
        0x5360_e2e8,
        VA_ALC_STOP,
        VA_ALC_NO_OV,
        VA_ALC_CTRL_MODE,
        VA_ALC_MAX_PPS,
        VA_ALC_DIR_DIFF,
        VA_LVC_ACK,
        VA_LVC_REQ,
        VA_CAF_STOP_SCAN,
        0x5388_2d00,
        0x5388_52c4,
        0x5395_4ffc,
    ]);
    v.sort_unstable();
    v.dedup();
    v
}

fn new_synth_emu(p: &CompiledGr4CfwAfPack) -> (Unicorn<'static, ()>, Rc<RefCell<EmuState>>) {
    let mut uc = Unicorn::new(Arch::ARM, Mode::ARM).unwrap();
    uc.ctl_set_cpu_model(ArmCpuModel::CORTEX_A7 as i32).unwrap();

    uc.mem_map(u64::from(HALT_VA), 0x1000, Prot::READ | Prot::EXEC)
        .unwrap();
    uc.mem_write(u64::from(HALT_VA), &ARM_NOP).unwrap();
    uc.mem_map(u64::from(DOORBELL_VA), 0x2000, Prot::READ | Prot::WRITE)
        .unwrap();
    uc.mem_map(u64::from(IPC_VA), 0x1000, Prot::READ | Prot::WRITE)
        .unwrap();
    uc.mem_map(
        u64::from(GR4_RTOS_LOAD_BASE),
        RTOS_MAP_SIZE,
        Prot::READ | Prot::EXEC,
    )
    .unwrap();
    uc.mem_map(
        u64::from(DATA_BSS_VA),
        DATA_BSS_SIZE,
        Prot::READ | Prot::WRITE,
    )
    .unwrap();
    uc.mem_map(
        u64::from(SCRATCH_VA),
        SCRATCH_SIZE,
        Prot::READ | Prot::WRITE,
    )
    .unwrap();
    uc.mem_map(u64::from(STACK_PAGE_VA), 0x3000, Prot::READ | Prot::WRITE)
        .unwrap();
    uc.mem_map(
        u64::from(AF_PYR_PIVOT_STK_VA),
        u64::from(AF_PYR_PIVOT_STK_SIZE),
        Prot::READ | Prot::WRITE,
    )
    .unwrap();
    uc.mem_map(
        u64::from(AF_TRK_PIVOT_STK_VA),
        u64::from(AF_TRK_PIVOT_STK_SIZE),
        Prot::READ | Prot::WRITE,
    )
    .unwrap();
    uc.mem_map(u64::from(AF_STATE_4K_VA), 0x2000, Prot::READ | Prot::WRITE)
        .unwrap();
    // Legacy D8 address mapped strictly READ-only so any write traps immediately.
    uc.mem_map(u64::from(LEGACY_BAD_RW_VA), 0x1000, Prot::READ)
        .unwrap();

    // Load CAVE_B, CAVE_A, AF_RO_EXT, all 23 patched BLs, and `bx lr` at stock stubs.
    uc.mem_write(u64::from(AF_CAVE_B_VA), &p.cave_b).unwrap();
    uc.mem_write(u64::from(AF_CAVE_A_VA), &p.cave_a).unwrap();
    uc.mem_write(u64::from(AF_RO_EXT_VA), &p.af_ro_ext).unwrap();
    for h in &GR4_CFW_AF_HUNKS {
        uc.mem_write(u64::from(h.va), &h.new_bl_bytes()).unwrap();
    }
    let stubs = all_stub_vas();
    for &va in &stubs {
        uc.mem_write(u64::from(va), &ARM_BX_LR).unwrap();
    }

    paint_task_stack_guards(&mut uc);

    // SVC mode (0x1d3), FPEXC.EN = 0 (strict soft-float enforcement!).
    uc.reg_write(RegisterARM::CPSR, 0x1d3).unwrap();
    uc.reg_write(RegisterARM::FPEXC, 0).unwrap();

    let st = Rc::new(RefCell::new(EmuState {
        cntpct: 100 * CNTPCT_PER_MS,
        min_sp_task: STACK_TOP_VA,
        min_sp_trk: AF_TRK_PIVOT_STK_TOP,
        min_sp_pyr: AF_PYR_PIVOT_STK_TOP,
        hook_cntpct: true,
        ..EmuState::default()
    }));

    // Hook each stock stub individually (fast — no global hook overhead unless enabled).
    for &va in &stubs {
        let s = Rc::clone(&st);
        uc.add_code_hook(u64::from(va), u64::from(va), move |u, addr, _sz| {
            let sp = u.reg_read(RegisterARM::SP).unwrap() as u32;
            let lr = u.reg_read(RegisterARM::LR).unwrap() as u32;
            let args = [
                u.reg_read(RegisterARM::R0).unwrap() as u32,
                u.reg_read(RegisterARM::R1).unwrap() as u32,
                u.reg_read(RegisterARM::R2).unwrap() as u32,
                u.reg_read(RegisterARM::R3).unwrap() as u32,
                rd_u32(u, sp),
                rd_u32(u, sp + 4),
                rd_u32(u, sp + 8),
            ];
            let regs_r4_r11 = [
                u.reg_read(RegisterARM::R4).unwrap() as u32,
                u.reg_read(RegisterARM::R5).unwrap() as u32,
                u.reg_read(RegisterARM::R6).unwrap() as u32,
                u.reg_read(RegisterARM::R7).unwrap() as u32,
                u.reg_read(RegisterARM::R8).unwrap() as u32,
                u.reg_read(RegisterARM::R9).unwrap() as u32,
                u.reg_read(RegisterARM::R10).unwrap() as u32,
                u.reg_read(RegisterARM::R11).unwrap() as u32,
            ];
            let a = addr as u32;
            let mut b = s.borrow_mut();
            b.calls.push(CallRec {
                va: a,
                args,
                regs_r4_r11,
                sp,
                lr,
            });
            if a == VA_SCAN_STOCK {
                if let Some(ns) = b.scan_next_state {
                    wr_u16(u, args[2], ns);
                }
            } else if a == VA_CAF_STOP_SCAN {
                // Mirror stock 0x5361a368 setting [caf + 0x85d2] = 1 (stop_req).
                if args[0] != 0 {
                    wr_u8(u, args[0] + 0x85d2, 1);
                }
            } else if a == VA_PEAK_STOCK {
                if let Some(ns) = b.peak_next_state {
                    wr_u16(u, args[2], ns);
                }
                if let Some(lfc_va) = b.peak_sets_busy.take() {
                    wr_u8(u, lfc_va + 0xcc, 1);
                }
            } else if a == VA_LFC_SUBMIT {
                if b.submit_sets_busy && b.rets.get(&a).copied().unwrap_or(0) == 0 {
                    wr_u8(u, args[0] + 0xcc, 1);
                }
            } else if a == VA_CALC_INV_TO_PLS {
                if let Some((lfc_va, adv, peer_duty)) = b.inv_peer_race.take() {
                    // Simulate Core B advancing CNTPCT, committing duty, and
                    // marking LFC busy while P14 is blocked in InvDistToPulse.
                    b.cntpct += adv;
                    let t1 = b.cntpct;
                    wr_u64(u, AF_STATE_4K_VA + HDR_DUTY_LAST_CNTPCT, t1);
                    wr_u16(u, AF_STATE_4K_VA + HDR_DUTY_USED_MS, peer_duty);
                    if lfc_va != 0 {
                        wr_u8(u, lfc_va + 0xcc, 1);
                    }
                }
            } else if a == 0x5363_3998 {
                if let Some((lfc, inv_dist, pps)) = b.snap_calls_p14.take() {
                    // Tail-jump into P14 trampoline (0x5441_01A0) using a small
                    // 8-B stack frame pushed at a scratch wrapper? Instead write
                    // [sp-8] and return through lr via a tiny stub at HALT_VA+0x100.
                    let stub = HALT_VA + 0x100;
                    // push {r4, lr}; sub sp, sp, #8; str r2,[sp]; str r3,[sp,#4]
                    // Use direct redirect: write stack args & restore via HALT_VA+0x100.
                    let new_sp = sp - 16;
                    wr_u32(u, new_sp, inv_dist);
                    wr_u32(u, new_sp + 4, pps);
                    wr_u32(u, new_sp + 8, lr);
                    u.reg_write(RegisterARM::SP, u64::from(new_sp)).unwrap();
                    u.reg_write(RegisterARM::R0, u64::from(lfc)).unwrap();
                    u.reg_write(RegisterARM::R1, 0).unwrap();
                    u.reg_write(RegisterARM::R2, 0x5906).unwrap();
                    u.reg_write(RegisterARM::R3, 0).unwrap();
                    u.reg_write(RegisterARM::LR, u64::from(stub)).unwrap();
                    u.reg_write(RegisterARM::PC, 0x5441_01a0).unwrap();
                    return;
                }
            }
            if let Some(&ret) = b.rets.get(&a) {
                u.reg_write(RegisterARM::R0, u64::from(ret)).unwrap();
            }
        })
        .unwrap();
    }

    // Return stub for synthetic Snap -> P14:
    //   eor r0, r0, #1; ldr lr, [sp, #8]; add sp, sp, #16; bx lr
    let snap_ret_stub: [u32; 4] = [0xe220_0001, 0xe59d_e008, 0xe28d_d010, 0xe12f_ff1e];
    for (i, w) in snap_ret_stub.iter().enumerate() {
        wr_u32(&mut uc, HALT_VA + 0x100 + (i as u32) * 4, *w);
    }

    // Deterministic PL1 CNTPCT hook on `gr4_cfw_read_cntpct`.
    let cnt_va = p.symbol_va("gr4_cfw_read_cntpct").unwrap() & !1;
    let sc = Rc::clone(&st);
    uc.add_code_hook(u64::from(cnt_va), u64::from(cnt_va), move |u, _a, _sz| {
        let mut b = sc.borrow_mut();
        if !b.hook_cntpct {
            return;
        }
        let v = b.cntpct;
        b.cntpct_reads += 1;
        if b.cntpct_step_per_read > 0 {
            b.cntpct = b.cntpct.wrapping_add(b.cntpct_step_per_read);
        }
        let lr = u.reg_read(RegisterARM::LR).unwrap();
        u.reg_write(RegisterARM::R0, v & 0xffff_ffff).unwrap();
        u.reg_write(RegisterARM::R1, v >> 32).unwrap();
        u.reg_write(RegisterARM::PC, lr).unwrap();
    })
    .unwrap();

    (uc, st)
}

fn attach_sp_and_insn_tracker(uc: &mut Unicorn<'static, ()>, st: &Rc<RefCell<EmuState>>) {
    let s = Rc::clone(st);
    uc.add_code_hook(
        u64::from(GR4_RTOS_LOAD_BASE),
        u64::from(AF_RO_EXT_VA + AF_RO_EXT_SIZE),
        move |u, addr, _sz| {
            let mut b = s.borrow_mut();
            if let Some((trig, target)) = b.inject_panic_at {
                if (addr as u32) == trig {
                    b.inject_panic_at = None;
                    // Switch to ARM32 longjmp target cleanly (clear T bit).
                    let cpsr = u.reg_read(RegisterARM::CPSR).unwrap() & !(1 << 5);
                    u.reg_write(RegisterARM::CPSR, cpsr).unwrap();
                    u.reg_write(RegisterARM::PC, u64::from(target)).unwrap();
                    return;
                }
            }
            if !b.track_sp {
                return;
            }
            b.insns += 1;
            let sp = u.reg_read(RegisterARM::SP).unwrap() as u32;
            if (STACK_PAGE_VA..STACK_PAGE_VA + 0x3000).contains(&sp) && sp < b.min_sp_task {
                b.min_sp_task = sp;
            } else if (AF_TRK_PIVOT_STK_VA..AF_TRK_PIVOT_STK_VA + AF_TRK_PIVOT_STK_SIZE)
                .contains(&sp)
                && sp < b.min_sp_trk
            {
                b.min_sp_trk = sp;
            } else if (AF_PYR_PIVOT_STK_VA..AF_PYR_PIVOT_STK_VA + AF_PYR_PIVOT_STK_SIZE)
                .contains(&sp)
                && sp < b.min_sp_pyr
            {
                b.min_sp_pyr = sp;
            }
        },
    )
    .unwrap();
}

fn paint_task_stack_guards(uc: &mut Unicorn<'_, ()>) {
    for off in (0..0x1000u32).step_by(4) {
        wr_u32(uc, STACK_PAGE_VA + off, STACK_GUARD_PAT);
        wr_u32(uc, STACK_PAGE_VA + 0x2000 + off, STACK_GUARD_PAT);
    }
}

fn assert_task_stack_guards(uc: &Unicorn<'_, ()>) {
    for off in (0..0x1000u32).step_by(4) {
        assert_eq!(rd_u32(uc, STACK_PAGE_VA + off), STACK_GUARD_PAT, "lo guard");
        assert_eq!(
            rd_u32(uc, STACK_PAGE_VA + 0x2000 + off),
            STACK_GUARD_PAT,
            "hi guard"
        );
    }
}

fn arm_cfw(uc: &mut Unicorn<'_, ()>, flags: u32) {
    uc.mem_write(u64::from(AF_STATE_4K_VA), &[0u8; 0x2000])
        .unwrap();
    uc.mem_write(u64::from(IPC_VA), &[0u8; 0x1000]).unwrap();
    wr_u32(uc, CFW_KILLSW_FAULT_VA, 0);
    wr_u32(uc, CFW_KILLSW_MAGIC_VA, CFW_BOOT_MAGIC);
    wr_u32(uc, CFW_KILLSW_FLAGS_VA, flags);
}

fn call_fn(uc: &mut Unicorn<'_, ()>, entry: u32, args: &[u32]) -> u32 {
    let sp = STACK_TOP_VA;
    uc.reg_write(RegisterARM::SP, u64::from(sp)).unwrap();
    uc.reg_write(RegisterARM::LR, u64::from(HALT_VA)).unwrap();
    let regs = [
        RegisterARM::R0,
        RegisterARM::R1,
        RegisterARM::R2,
        RegisterARM::R3,
    ];
    for (i, r) in regs.iter().enumerate() {
        uc.reg_write(*r, u64::from(args.get(i).copied().unwrap_or(0)))
            .unwrap();
    }
    for (i, &v) in args.iter().skip(4).enumerate() {
        wr_u32(uc, sp + (i as u32) * 4, v);
    }
    let mut cpsr = 0x1d3u64;
    if (entry & 1) != 0 {
        cpsr |= 1 << 5;
    }
    uc.reg_write(RegisterARM::CPSR, cpsr).unwrap();
    // Use timeout = 0 (instruction-count bound only): Unicorn 2.1.5's
    // init_get_clock() resets process-global `use_rt_clock = 0` on concurrent
    // Unicorn::new(), racing with _timeout_fn() and triggering false stops.
    uc.emu_start(u64::from(entry), u64::from(HALT_VA), 0, 20_000_000)
        .unwrap_or_else(|e| {
            let pc = uc.reg_read(RegisterARM::PC).unwrap();
            let lr = uc.reg_read(RegisterARM::LR).unwrap();
            let cur_sp = uc.reg_read(RegisterARM::SP).unwrap();
            panic!(
            "emu_start({entry:#010x}) failed: {e:?} pc={pc:#010x} lr={lr:#010x} sp={cur_sp:#010x}"
        );
        });
    assert_eq!(
        uc.reg_read(RegisterARM::PC).unwrap() as u32,
        HALT_VA,
        "did not return cleanly to HALT_VA from {entry:#010x}"
    );
    uc.reg_read(RegisterARM::R0).unwrap() as u32
}

fn init_lfc(uc: &mut Unicorn<'_, ()>, lfc: u32, idx: u8, stops: [i32; 6], cur: i32) {
    uc.mem_write(u64::from(lfc), &[0u8; 0x380]).unwrap();
    wr_u8(uc, lfc + 0x78, idx);
    wr_u32(uc, lfc + 0x80, stops[0] as u32); // hmin
    wr_u32(uc, lfc + 0x88, stops[1] as u32); // bmin
    wr_u32(uc, lfc + 0x8c, stops[2] as u32); // smin
    wr_u32(uc, lfc + 0x94, stops[3] as u32); // smax
    wr_u32(uc, lfc + 0x90, stops[4] as u32); // bmax
    wr_u32(uc, lfc + 0x98, stops[5] as u32); // hmax
    wr_u32(uc, lfc + 0xb4, 5); // backlash
    wr_u32(uc, lfc + 0xb8, cur as u32);
    wr_u16(uc, lfc + 0x188, 5); // overshoot_pls
}

fn write_h11_rx(uc: &mut Unicorn<'_, ()>, seq: u32, src_frame_id: u32, flags: u32, flip_crc: bool) {
    let rx = IPC_VA + 0x100;
    let mut payload = [0u32; 21];
    payload[0] = 0x4752_3456; // "GR4V"
    payload[1] = 1;
    payload[2] = src_frame_id;
    payload[3] = 1;
    payload[4] = flags;
    payload[5] = 20_000 | (20_000 << 16);
    payload[6] = 36_000 | (36_000 << 16);
    payload[7] = 24_000 | (1 << 24); // score_q15=24000, cls=0 (head), track_id=1
    let mut raw = [0u8; 84];
    for (i, w) in payload.iter().enumerate() {
        raw[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let mut crc = crc32fast::hash(&raw);
    if flip_crc {
        crc ^= 1;
    }
    wr_u32(uc, rx, seq);
    for (i, &w) in payload.iter().enumerate() {
        wr_u32(uc, rx + ((i + 1) as u32) * 4, w);
    }
    wr_u32(uc, rx + 22 * 4, crc);
}

#[test]
fn u01_killswitch_off_and_fault_bypass_all_23_hooks() {
    let p = pack();
    assert_eq!(p.audits.len(), 3);
    for a in &p.audits {
        assert_eq!(
            (
                a.rw_bytes,
                a.reloc_sections,
                a.undef_symbols,
                a.vfp_neon_insns,
                a.unknown_insns,
                a.slice_index_fail_syms,
                a.stock_neon_memcpy_refs,
                a.forbidden_rw_syms,
            ),
            (0, 0, 0, 0, 0, 0, 0, 0),
            "{a:?}"
        );
    }

    let (mut uc, st) = new_synth_emu(p);
    attach_sp_and_insn_tracker(&mut uc, &st);

    // Also verify real `mrrc p15, 0, r0, r1, c14` executes cleanly with FPEXC.EN = 0.
    st.borrow_mut().hook_cntpct = false;
    let cnt_va = p.symbol_va("gr4_cfw_read_cntpct").unwrap() | 1;
    let _ = call_fn(&mut uc, cnt_va, &[]);
    st.borrow_mut().hook_cntpct = true;

    // Warm-boot stale DRAM in AF_STATE_4K, AF_STAGE_4K, and IPC_H11.
    for off in (0..0x2000u32).step_by(4) {
        wr_u32(&mut uc, AF_STATE_4K_VA + off, 0xdead_beef);
    }
    wr_u32(&mut uc, AF_STATE_4K_VA, CFW_BOOT_MAGIC);
    wr_u32(&mut uc, IPC_VA, 0x4752_3448);
    wr_u32(&mut uc, CFW_KILLSW_MAGIC_VA, 0);
    wr_u32(&mut uc, CFW_KILLSW_FLAGS_VA, 0);
    wr_u32(&mut uc, CFW_KILLSW_FAULT_VA, 0);

    let callee_regs = [
        RegisterARM::R4,
        RegisterARM::R5,
        RegisterARM::R6,
        RegisterARM::R7,
        RegisterARM::R8,
        RegisterARM::R9,
        RegisterARM::R10,
        RegisterARM::R11,
    ];
    let want_r4_r11 = [
        0x1111_0004,
        0x1111_0005,
        0x1111_0006,
        0x1111_0007,
        0x1111_0008,
        0x1111_0009,
        0x1111_000a,
        0x1111_000b,
    ];
    let want_args = [
        0xa000_0000,
        0xa000_0001,
        0xa000_0002,
        0xa000_0003,
        0xa000_0004,
        0xa000_0005,
        0xa000_0006,
    ];

    for h in &GR4_CFW_AF_HUNKS {
        for (r, v) in callee_regs.iter().zip(want_r4_r11) {
            uc.reg_write(*r, u64::from(v)).unwrap();
        }
        uc.reg_write(RegisterARM::D0, 0x0123_4567_89ab_cdef)
            .unwrap();
        uc.reg_write(RegisterARM::D15, 0xfedc_ba98_7654_3210)
            .unwrap();
        let fpscr_before = uc.reg_read(RegisterARM::FPSCR).unwrap();
        {
            let mut b = st.borrow_mut();
            b.calls.clear();
            b.insns = 0;
            b.track_sp = true;
        }
        // Execute patched BL at `h.va` stopping right after return to `h.va + 4`.
        uc.reg_write(RegisterARM::SP, u64::from(STACK_TOP_VA))
            .unwrap();
        for (i, r) in [
            RegisterARM::R0,
            RegisterARM::R1,
            RegisterARM::R2,
            RegisterARM::R3,
        ]
        .iter()
        .enumerate()
        {
            uc.reg_write(*r, u64::from(want_args[i])).unwrap();
        }
        for i in 0..3 {
            wr_u32(&mut uc, STACK_TOP_VA + (i as u32) * 4, want_args[4 + i]);
        }
        uc.reg_write(RegisterARM::CPSR, 0x1d3).unwrap();
        uc.emu_start(u64::from(h.va), u64::from(h.va + 4), 0, 100)
            .unwrap();
        let b = st.borrow();
        // 1 (BL) + 5 (trampoline bypass) + 1 (stock `bx lr`) = 7 insns exact!
        assert_eq!(b.insns, 7, "{} bypass insn count", h.id);
        assert_eq!(b.calls.len(), 1, "{}", h.id);
        let c = &b.calls[0];
        assert_eq!(c.va, h.stock_target_va, "{}", h.id);
        assert_eq!(c.args, want_args, "{}", h.id);
        assert_eq!(c.regs_r4_r11, want_r4_r11, "{}", h.id);
        assert_eq!(c.sp, STACK_TOP_VA, "{}", h.id);
        assert_eq!(c.lr, h.va + 4, "{}", h.id);
        assert_eq!(uc.reg_read(RegisterARM::D0).unwrap(), 0x0123_4567_89ab_cdef);
        assert_eq!(
            uc.reg_read(RegisterARM::D15).unwrap(),
            0xfedc_ba98_7654_3210
        );
        assert_eq!(uc.reg_read(RegisterARM::FPSCR).unwrap(), fpscr_before);
    }

    // F8: master=0, fault!=0 (per-hook AND sibling-pillar 1<<20), and magic!=0x47523431
    // MUST bypass directly inside the ARM32 trampoline across ALL 23 sites touching ONLY
    // r12 (ip) and APSR.NZCV — zero stack usage, zero RAM writes, exact r0-r11/sp/lr/args/FPSCR!
    for h in &GR4_CFW_AF_HUNKS {
        let all = CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_ALL;
        for (label, magic, flags, fault) in [
            (
                "master_clear",
                CFW_BOOT_MAGIC,
                all & !CFW_FLAG_MASTER_ARMED,
                0u32,
            ),
            ("hook_fault", CFW_BOOT_MAGIC, all, 1u32 << h.enable_bit),
            ("sibling_ui_fault", CFW_BOOT_MAGIC, all, 1u32 << 20),
            ("wrong_magic_swap", 0x3134_5247, all, 0),
            ("wrong_magic_zero", 0, all, 0),
            ("wrong_magic_lo_byte", 0x4752_3430, all, 0),
        ] {
            wr_u32(&mut uc, CFW_KILLSW_MAGIC_VA, magic);
            wr_u32(&mut uc, CFW_KILLSW_FLAGS_VA, flags);
            wr_u32(&mut uc, CFW_KILLSW_FAULT_VA, fault);
            let fpscr_before = uc.reg_read(RegisterARM::FPSCR).unwrap();
            {
                let mut b = st.borrow_mut();
                b.calls.clear();
                b.insns = 0;
                b.min_sp_task = u32::MAX;
                b.track_sp = true;
            }
            for (r, &val) in [
                RegisterARM::R4,
                RegisterARM::R5,
                RegisterARM::R6,
                RegisterARM::R7,
                RegisterARM::R8,
                RegisterARM::R9,
                RegisterARM::R10,
                RegisterARM::R11,
            ]
            .iter()
            .zip(want_r4_r11.iter())
            {
                uc.reg_write(*r, u64::from(val)).unwrap();
            }
            uc.reg_write(RegisterARM::SP, u64::from(STACK_TOP_VA))
                .unwrap();
            for (i, r) in [
                RegisterARM::R0,
                RegisterARM::R1,
                RegisterARM::R2,
                RegisterARM::R3,
            ]
            .iter()
            .enumerate()
            {
                uc.reg_write(*r, u64::from(want_args[i])).unwrap();
            }
            for i in 0..3 {
                wr_u32(&mut uc, STACK_TOP_VA + (i as u32) * 4, want_args[4 + i]);
            }
            uc.reg_write(RegisterARM::CPSR, 0x1d3).unwrap();
            uc.emu_start(u64::from(h.va), u64::from(h.va + 4), 0, 100)
                .unwrap();
            let b = st.borrow();
            assert_eq!(b.calls.len(), 1, "{} ({label})", h.id);
            let c = &b.calls[0];
            assert_eq!(c.va, h.stock_target_va, "{} ({label})", h.id);
            assert_eq!(c.args, want_args, "{} ({label})", h.id);
            assert_eq!(c.regs_r4_r11, want_r4_r11, "{} ({label})", h.id);
            assert_eq!(c.sp, STACK_TOP_VA, "{} ({label})", h.id);
            assert_eq!(c.lr, h.va + 4, "{} ({label})", h.id);
            assert_eq!(
                b.min_sp_task, STACK_TOP_VA,
                "{} ({label}) must not touch stack",
                h.id
            );
            assert_eq!(
                rd_u32(&uc, CFW_KILLSW_FLAGS_VA),
                flags,
                "{} ({label})",
                h.id
            );
            assert_eq!(
                rd_u32(&uc, CFW_KILLSW_FAULT_VA),
                fault,
                "{} ({label})",
                h.id
            );
            assert_eq!(uc.reg_read(RegisterARM::FPSCR).unwrap(), fpscr_before);
        }
    }

    // Also verify b11=0 (fence bit clear) bypasses cleanly across all 23 hooks.
    st.borrow_mut().track_sp = false;
    for h in &GR4_CFW_AF_HUNKS {
        let all = CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_ALL;
        wr_u32(&mut uc, CFW_KILLSW_MAGIC_VA, CFW_BOOT_MAGIC);
        wr_u32(&mut uc, CFW_KILLSW_FLAGS_VA, all & !CFW_FLAG_AF_FENCE);
        wr_u32(&mut uc, CFW_KILLSW_FAULT_VA, 0);
        st.borrow_mut().calls.clear();
        let _ = call_fn(&mut uc, h.trampoline_va, &want_args);
        assert_eq!(st.borrow().calls.len(), 1, "{}", h.id);
        assert_eq!(st.borrow().calls[0].va, h.stock_target_va, "{}", h.id);
    }

    // Defense-in-depth: direct call to C++ `gr4_cfw_gate_enter(0)` with wrong magic
    // clears b00..b19, preserves sibling UI (b20) & BATT (b24) bits, and latches fault.
    let gate_enter_va = p.symbol_va("gr4_cfw_gate_enter").unwrap() | 1;
    wr_u32(&mut uc, CFW_KILLSW_MAGIC_VA, 0x3134_5247);
    wr_u32(&mut uc, CFW_KILLSW_FAULT_VA, 0);
    wr_u32(
        &mut uc,
        CFW_KILLSW_FLAGS_VA,
        CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_DEFAULT | (1 << 20) | (1 << 24),
    );
    assert_eq!(call_fn(&mut uc, gate_enter_va, &[0]), 0);
    let fl = rd_u32(&uc, CFW_KILLSW_FLAGS_VA);
    assert_eq!(fl & CFW_FLAG_AF_ALL, 0);
    assert_eq!(fl & ((1 << 20) | (1 << 24)), (1 << 20) | (1 << 24));
    assert_ne!(rd_u32(&uc, CFW_KILLSW_FAULT_VA) & 1, 0);
    wr_u32(&mut uc, CFW_KILLSW_MAGIC_VA, CFW_BOOT_MAGIC);

    // Stale un-zeroed AF_STATE_4K (init_state=0, magic!=0) fails closed & latches fault.
    wr_u32(&mut uc, AF_STATE_4K_VA + 8, 0);
    wr_u32(&mut uc, AF_STATE_4K_VA, 0xdead_beef);
    wr_u32(&mut uc, CFW_KILLSW_FAULT_VA, 0);
    wr_u32(
        &mut uc,
        CFW_KILLSW_FLAGS_VA,
        CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_DEFAULT,
    );
    let _ = call_fn(&mut uc, GR4_CFW_AF_HUNKS[0].trampoline_va, &[0, 0]);
    assert_eq!(rd_u32(&uc, CFW_KILLSW_FLAGS_VA) & CFW_FLAG_AF_ALL, 0);
    assert_ne!(rd_u32(&uc, CFW_KILLSW_FAULT_VA) & CFW_FLAG_AF_FENCE, 0);

    // Clean self-init paints magic + tail canary; corrupting canary clears b00..b19.
    arm_cfw(&mut uc, CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_DEFAULT);
    let _ = call_fn(&mut uc, GR4_CFW_AF_HUNKS[0].trampoline_va, &[0, 0]);
    assert_eq!(rd_u32(&uc, AF_STATE_4K_VA), AF_HEADER_MAGIC);
    assert_eq!(rd_u8(&uc, AF_HOOK_STATE_VA), 1);
    for (i, &w) in AF_TAIL_CANARY.iter().enumerate() {
        assert_eq!(rd_u32(&uc, AF_TAIL_CANARY_VA + (i as u32) * 4), w);
    }
    wr_u32(&mut uc, AF_TAIL_CANARY_VA + 12, 0xbad0_0bad);
    let _ = call_fn(&mut uc, GR4_CFW_AF_HUNKS[0].trampoline_va, &[0, 0]);
    assert_eq!(rd_u32(&uc, CFW_KILLSW_FLAGS_VA) & CFW_FLAG_AF_ALL, 0);
    assert_ne!(rd_u32(&uc, CFW_KILLSW_FAULT_VA) & CFW_FLAG_AF_FENCE, 0);
    assert_task_stack_guards(&uc);
}

#[test]
fn u02_pdaf_p01_p02_p03_mlp_and_f7_pyramid_pivot() {
    let p = pack();
    let (mut uc, st) = new_synth_emu(p);
    attach_sp_and_insn_tracker(&mut uc, &st);
    arm_cfw(
        &mut uc,
        CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_DEFAULT | CFW_FLAG_AF_F7_PYRAMID,
    );

    // P01: ZafWaveData 8-slot ring wrap + cold-verified [zwd+0xa08bc] stack-count ABI:
    // stock returns bool 0/1 and writes stack count (1/2) to u16 [zwd + 0xa08bc].
    // Preserve 2-frame stacking in low light (exp_key >= 32768) for indoor PDAF SNR;
    // cap [zwd + 0xa08bc] to 1 only in bright light (exp_key < 32768) during active S1!
    let zwd = SCRATCH_VA + 0x1000;
    wr_u8(&mut uc, zwd + 0xa08b8, 0); // head = 0 (wraps back to slot 7)
    wr_u16(&mut uc, zwd + 0xa08ba, 3); // valid = 3
    wr_u16(&mut uc, zwd + 0xa08bc, 2); // stock selected 2-frame stack
    wr_u32(&mut uc, zwd + 0x30, 65_536); // head=0 low-light exp_key >= 32768
    st.borrow_mut().rets.insert(0x5364_02c4, 1); // stock returns bool 1 (ready)
    assert_eq!(call_fn(&mut uc, 0x5441_0000, &[zwd, 1]), 1); // s1_active == 0
    assert_eq!(rd_u8(&uc, STAGE_H1_VA + 16 + 1), 3); // valid_count
    assert_eq!(rd_u16(&uc, zwd + 0xa08bc), 2);
    wr_u8(&mut uc, AF_HOOK_STATE_VA + 2, 1); // s1_active = 1
                                             // Low light (exp_key >= 32768): MUST preserve 2-frame stacking for indoor SNR!
    assert_eq!(call_fn(&mut uc, 0x5441_0000, &[zwd, 1]), 1);
    assert_eq!(rd_u16(&uc, zwd + 0xa08bc), 2);
    // Bright light (exp_key < 32768): caps [zwd + 0xa08bc] to 1 while returning bool 1!
    wr_u32(&mut uc, zwd + 0x30, 16_384);
    assert_eq!(call_fn(&mut uc, 0x5441_0000, &[zwd, 1]), 1);
    assert_eq!(rd_u16(&uc, zwd + 0xa08bc), 1);

    // P02: scalar PhaseConf-MLP bit-exact vs phase_conf_mlp_v1.json (64 vectors).
    let jraw =
        fs::read_to_string(repo_root().join("fw/hooks/weights/phase_conf_mlp_v1.json")).unwrap();
    let jv: serde_json::Value = serde_json::from_str(&jraw).unwrap();
    let w1: Vec<Vec<i32>> = jv["w1"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect()
        })
        .collect();
    let w2: Vec<i32> = jv["w2"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap() as i32)
        .collect();
    let b2 = jv["b2"].as_i64().unwrap() as i32;
    let mlp_va = p.symbol_va("gr4_cfw_phase_conf_mlp_scalar").unwrap() | 1;
    let feat_va = SCRATCH_VA + 0x10_0000;
    let mut seed = 0x1234_5678u32;
    for _ in 0..64 {
        let mut feat = [0i8; 8];
        for f in &mut feat {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *f = ((seed >> 24) as i8).clamp(-127, 127);
        }
        let fb: [u8; 8] = feat.map(|x| x as u8);
        uc.mem_write(u64::from(feat_va), &fb).unwrap();
        let got = call_fn(&mut uc, mlp_va, &[feat_va]) as i16;
        let mut out = 0i32;
        for u in 0..16 {
            let acc: i32 = (0..8).map(|j| i32::from(feat[j]) * w1[u][j]).sum();
            let h = (acc >> 6).clamp(0, 127);
            out += h * w2[u];
        }
        let want = ((out >> 6) + b2).clamp(-32768, 32767) as i16;
        assert_eq!(got, want, "MLP mismatch for {feat:?}");
    }

    // P02 single-edge pass vs shot-noise reject vs periodic/alias reject.
    let zc = SCRATCH_VA + 0x10_0100;
    let wl = SCRATCH_VA + 0x10_0200;
    let wr = SCRATCH_VA + 0x10_0400;
    st.borrow_mut().rets.insert(0x5363_4228, 1);
    for i in 0..64u32 {
        let v: u16 = if i < 32 { 100 } else { 900 };
        wr_u16(&mut uc, wl + i * 2, v);
        wr_u16(&mut uc, wr + i * 2, v);
    }
    wr_u32(&mut uc, zc + 0x0c, 800);
    wr_u32(&mut uc, zc + 0x10, 800);
    assert_eq!(call_fn(&mut uc, 0x5441_0020, &[zc, wl, wr, 64]), 1);
    // Low-light shot noise (alternating +-8 below noise floor).
    for i in 0..64u32 {
        let v: u16 = if i % 2 == 0 { 100 } else { 112 };
        wr_u16(&mut uc, wl + i * 2, v);
        wr_u16(&mut uc, wr + i * 2, v);
    }
    wr_u32(&mut uc, zc + 0x0c, 200);
    wr_u32(&mut uc, zc + 0x10, 200);
    wr_u16(&mut uc, STAGE_MLP_VA + 16 + 4, 16); // noise_floor_per_px = 16
    assert_eq!(call_fn(&mut uc, 0x5441_0020, &[zc, wl, wr, 64]), 0);
    // Periodic alias (high second_best_ratio_q7 = 120 at cfg+2 + many flips).
    wr_u8(&mut uc, STAGE_MLP_VA + 16 + 2, 120);
    for i in 0..64u32 {
        let v: u16 = if (i / 2) % 2 == 0 { 100 } else { 300 };
        wr_u16(&mut uc, wl + i * 2, v);
        wr_u16(&mut uc, wr + i * 2, v);
    }
    wr_u32(&mut uc, zc + 0x0c, 3_000);
    wr_u32(&mut uc, zc + 0x10, 3_000);
    assert_eq!(call_fn(&mut uc, 0x5441_0020, &[zc, wl, wr, 64]), 0);

    // P03: 49-tap SAD export + `+F7` raw pyramid on 96 KiB PYR_PIVOT_STK.
    let zcorr = SCRATCH_VA + 0x10_1000;
    wr_u16(&mut uc, zcorr + 0x46, 24); // max_shift = 24
    for t in 0..49u32 {
        let d = (t as i32 - 20).unsigned_abs();
        wr_u32(&mut uc, zcorr + 0x58 + t * 4, 500 + d * 100);
    }
    wr_u8(&mut uc, zcorr + 0x158, 1);
    for i in 0..96u32 {
        let lv: u16 = if i < 46 { 18_000 } else { 28_000 };
        let rv: u16 = if i < 50 { 18_000 } else { 28_000 };
        wr_u16(&mut uc, wl + i * 2, lv);
        wr_u16(&mut uc, wr + i * 2, rv);
    }
    {
        let mut b = st.borrow_mut();
        b.min_sp_task = STACK_TOP_VA;
        b.min_sp_pyr = AF_PYR_PIVOT_STK_TOP;
        b.insns = 0;
        b.track_sp = true;
    }
    let _ = call_fn(&mut uc, 0x5441_0040, &[zcorr, wl, wr, 96]);
    let (task_used, pyr_used, pyr_insns) = {
        let b = st.borrow();
        (
            STACK_TOP_VA - b.min_sp_task,
            AF_PYR_PIVOT_STK_TOP - b.min_sp_pyr,
            b.insns,
        )
    };
    eprintln!(
        "U02 P03 +F7: ZafOperation stack={task_used} B, PYR_PIVOT_STK HWM={pyr_used} B, insns={pyr_insns}"
    );
    assert!(
        task_used < 8 * 1024,
        "ZafOperation stack {task_used} >= 8 KiB"
    );
    assert!(
        task_used < 512,
        "expected tiny pivot frame, got {task_used} B"
    );
    assert!(pyr_used + 76 < AF_PYR_PIVOT_STK_TOP - (AF_PYR_PIVOT_STK_VA + 0x1000));
    // <= 3.0 ms @ 600 MHz CPI 1.5 = 1,200,000 insns (1,600,000 @ 800 MHz).
    assert!(pyr_insns <= 1_200_000, "P03 +F7 too slow: {pyr_insns}");
    for t in 0..49u32 {
        let d = (t as i32 - 20).unsigned_abs();
        assert_eq!(rd_u32(&uc, STAGE_SAD49_VA + 16 + t * 4), 500 + d * 100);
    }
    assert_eq!(rd_u32(&uc, STAGE_ZAF49_VA + 12), 2); // +F7 upgraded
    assert_eq!(rd_u32(&uc, STAGE_DIAG_VA + 0x20), 1); // pyr_runs
    for off in (0..0x1000u32).step_by(4) {
        assert_eq!(rd_u32(&uc, AF_PYR_PIVOT_STK_VA + off), AF_PYR_PIVOT_CANARY);
    }
    assert_task_stack_guards(&uc);
}

#[test]
fn u03_cdaf_wobble_afc_p04_to_p10_and_h11_deadman() {
    let p = pack();
    let (mut uc, st) = new_synth_emu(p);
    attach_sp_and_insn_tracker(&mut uc, &st);
    arm_cfw(
        &mut uc,
        CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_DEFAULT | CFW_FLAG_AF_F6_PRE_S1,
    );

    let caf = SCRATCH_VA + 0x1000;
    let alc = SCRATCH_VA + 0x20000;
    let lfc = SCRATCH_VA + 0x21000;
    let ns_va = SCRATCH_VA + 0x22000;
    wr_u32(&mut uc, caf + 0x4c, alc);
    wr_u32(&mut uc, alc + 0x0c, lfc);
    init_lfc(&mut uc, lfc, 2, [-176, -160, -160, 400, 400, 416], 0);
    st.borrow_mut().rets.insert(0x5362_2bc0, 1);
    st.borrow_mut().rets.insert(VA_ALC_MAX_PPS, 2500);
    st.borrow_mut().rets.insert(VA_ALC_DIR_DIFF, 2);

    // P05 init.
    let _ = call_fn(&mut uc, 0x5441_0080, &[caf]);
    assert_eq!(rd_u8(&uc, AF_HOOK_STATE_VA + 2), 1); // s1_active

    // P04 passes when clean; rejects background-grab bimodal far-jump peak.
    assert_eq!(call_fn(&mut uc, 0x5441_0060, &[caf]), 1);
    wr_u32(&mut uc, STAGE_SAD49_VA, 2); // even seq
    wr_u32(&mut uc, STAGE_SAD49_VA + 4, 1); // count
    wr_u32(&mut uc, STAGE_SAD49_VA + 12, 1); // valid
    wr_u8(&mut uc, STAGE_SAD49_VA + 16 + 216, 4); // min_idx = 4 (far jump)
    wr_u8(&mut uc, STAGE_SAD49_VA + 16 + 217, 2); // bottom_count = 2
    wr_u8(&mut uc, STAGE_SAD49_VA + 16 + 218, 1); // repetition = 1
    assert_eq!(call_fn(&mut uc, 0x5441_0060, &[caf]), 0);
    assert_eq!(rd_u8(&uc, STAGE_DIAG_VA + 0x3e), 1);

    // P06: spike reject, symmetric flank hold, monotonic-fall early reversal.
    let mut max_scan_insns = 0u64;
    let mut run_scan = |pos: i32, fv: u32, want_ns: u16| -> (u32, u16, u32) {
        wr_u32(&mut uc, lfc + 0xb8, pos as u32);
        wr_u32(&mut uc, STAGE_DIAG_VA + 4, fv);
        wr_u32(&mut uc, STAGE_DIAG_VA + 0x0c, 10);
        {
            let mut b = st.borrow_mut();
            b.scan_next_state = Some(want_ns);
            b.insns = 0;
            b.track_sp = true;
            b.cntpct += 3 * CNTPCT_PER_MS;
        }
        let _ = call_fn(&mut uc, 0x5441_00a0, &[caf, 0x550b_695d, ns_va]);
        let ins = st.borrow().insns;
        if ins > max_scan_insns {
            max_scan_insns = ins;
        }
        (
            rd_u32(&uc, STAGE_DIAG_VA),
            rd_u16(&uc, ns_va),
            rd_u32(&uc, AF_CDAF_STATE_VA + 12),
        )
    };
    let _ = run_scan(0, 100, 4);
    let _ = run_scan(5, 105, 4);
    let _ = run_scan(10, 900, 4); // lone spike
    let (fl_sp, _, peak_after_spike) = run_scan(15, 110, 4);
    assert_ne!(fl_sp & 1, 0, "spike not rejected");
    assert!(peak_after_spike <= 110);
    let _ = run_scan(20, 220, 4);
    let _ = run_scan(25, 300, 4);
    // At crest, stock PEAK_RETURN (8) passes straight through with 0 forced overshoot ticks!
    let (fl_cr, ns_cr, _) = run_scan(30, 300, 8);
    assert_eq!(fl_cr & 8, 0);
    assert_eq!(ns_cr, 8);
    let _ = run_scan(35, 250, 4);
    let (fl_d1, ns_d1, _) = run_scan(40, 200, 8);
    assert_ne!(fl_d1 & 8, 0, "flanks should be confirmed");
    assert_eq!(ns_d1, 8);
    // Back flank of a climbed peak (100 -> 300 -> 250 -> 200 -> 150) MUST NOT fire
    // stock CafStopScan (0x5361a368), letting stock confirm the peak cleanly!
    st.borrow_mut().calls.clear();
    let _ = run_scan(45, 150, 4);
    assert!(!st
        .borrow()
        .calls
        .iter()
        .any(|c| c.va == VA_CAF_STOP_SCAN && c.args[0] == caf));
    let (fl_d3, _, _) = run_scan(50, 100, 4);
    assert_eq!(
        rd_u8(&uc, caf + 0x85d2),
        0,
        "climbed peak must not abort scan"
    );
    assert_ne!(
        fl_d3 & 4,
        0,
        "cdaf_q16 early reversal flag still observes back flank"
    );
    // 2.5 ms @ 600 MHz CPI 1.5 = 1,000,000 insns; 150 us @ 800 MHz CPI 1.5 = 80,000 insns.
    eprintln!("U03 P06 max dyn_insns={max_scan_insns}");
    assert!(max_scan_insns < 80_000, "P06 too slow: {max_scan_insns}");

    // P07 (P1.6):
    // (a) Inside deadband (cur=31, peak=30, db=2): skips H7 override, still lets
    // P07 (Bug B fix): stock PeakReturn (0x536266dc `eor r7, r3, #1`) ALWAYS
    // reverses scan direction back to peak, so P07 NEVER injects SetNoOvershoot(1)
    // (preserving stock backlash compensation on every exit) and resets
    // afc_hold_latched = 0 (unlatched) on *next_state == 128 so P10 latches the
    // true settled focused FV once LFC finishes the async return move.
    st.borrow_mut().track_sp = false;
    wr_u32(&mut uc, alc + 0x14, 2); // CafProcess owns alc
    wr_u8(&mut uc, AF_HOOK_STATE_VA + HS_LAST_APPROACH_DIR, 0);
    wr_u32(&mut uc, lfc + 0xb8, 31);
    wr_u16(&mut uc, ns_va, 8);
    st.borrow_mut().calls.clear();
    st.borrow_mut().peak_next_state = Some(128);
    let _ = call_fn(&mut uc, 0x5441_00c0, &[caf, 0x550b_695d, ns_va]);
    assert_eq!(rd_u16(&uc, ns_va), 128);
    assert!(st.borrow().calls.iter().any(|c| c.va == VA_PEAK_STOCK));
    assert!(!st.borrow().calls.iter().any(|c| c.va == VA_ALC_NO_OV));

    // Reversal & same-flank alike keep stock backlash compensation intact.
    wr_u32(&mut uc, lfc + 0xb8, 50);
    wr_u8(&mut uc, AF_HOOK_STATE_VA + HS_LAST_APPROACH_DIR, 1);
    st.borrow_mut().calls.clear();
    st.borrow_mut().peak_next_state = Some(64);
    let _ = call_fn(&mut uc, 0x5441_00c0, &[caf, 0x550b_695d, ns_va]);
    assert!(st.borrow().calls.iter().any(|c| c.va == VA_PEAK_STOCK));
    assert!(!st.borrow().calls.iter().any(|c| c.va == VA_ALC_NO_OV));
    assert_eq!(rd_u8(&uc, AF_HOOK_STATE_VA + HS_LAST_APPROACH_DIR), 1);
    assert_eq!(rd_u8(&uc, AF_HOOK_STATE_VA + HS_OVERSHOOT_DISABLED), 0);

    // Deferred SetNoOvershoot(0) drain via P16 (mode=0) when b06 is cleared
    // still works cleanly for P11 Snap AF's deferred clear flag.
    let fl_pend = rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS);
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        fl_pend | HDR_FL_NO_OV_PENDING_CLEAR,
    );
    wr_u8(&mut uc, lfc + 0x269, 1);
    let saved_flags = rd_u32(&uc, CFW_KILLSW_FLAGS_VA);
    wr_u32(&mut uc, CFW_KILLSW_FLAGS_VA, saved_flags & !(1 << 6)); // clear b06
    wr_u8(&mut uc, lfc + 0xcc, 0);
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_01e0, &[lfc, 0x5928, 0, 0, 0]);
    assert!(st
        .borrow()
        .calls
        .iter()
        .any(|c| c.va == VA_LFC_CTRL && c.args[1] == 0x590a && c.args[2] == 0));
    assert_eq!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_NO_OV_PENDING_CLEAR,
        0
    );
    assert_eq!(rd_u8(&uc, AF_HOOK_STATE_VA + HS_LAST_APPROACH_DIR), 1);
    wr_u8(&mut uc, lfc + 0x269, 0);
    wr_u32(&mut uc, CFW_KILLSW_FLAGS_VA, saved_flags);
    wr_u8(&mut uc, AF_HOOK_STATE_VA + HS_LAST_APPROACH_DIR, 0);

    // P08: H11 Core 3 seqlock mandatory CRC-32 + <= 2-tick dead-man fallback.
    wr_u32(&mut uc, AF_STATE_4K_VA + HDR_H11_FRAME_ID, 10);
    wr_u32(&mut uc, IPC_VA + 0x180, 1); // hb_seq = 1
    write_h11_rx(&mut uc, 2, 9, 1, false);
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_ne!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0
    );
    // Missing kCore3FlagHasCrc32 -> immediate drop.
    write_h11_rx(&mut uc, 4, 10, 0, false);
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_eq!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0
    );
    // Restore, then CRC flip -> immediate drop.
    write_h11_rx(&mut uc, 6, 10, 1, false);
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_ne!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0
    );
    write_h11_rx(&mut uc, 8, 10, 1, true);
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_eq!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0
    );
    // Restore, then odd-seq tear -> immediate drop.
    write_h11_rx(&mut uc, 10, 10, 1, false);
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_ne!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0
    );
    wr_u32(&mut uc, IPC_VA + 0x100, 11);
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_eq!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0
    );
    // Restore, then hb_seq stall > 200,000 ticks (5.0 ms @ 400 Hz) -> drop.
    wr_u32(&mut uc, IPC_VA + 0x180, 2);
    write_h11_rx(&mut uc, 12, 10, 1, false);
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_ne!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0
    );
    st.borrow_mut().cntpct += 200_001;
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_eq!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0
    );
    // Restore, then frame age > 2 (10 - 7 = 3) -> drop.
    wr_u32(&mut uc, IPC_VA + 0x180, 3);
    write_h11_rx(&mut uc, 14, 7, 1, false);
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_eq!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0
    );
    assert!(rd_u32(&uc, AF_STATE_4K_VA + HDR_TIER_B_DROPS) >= 4);

    // P1.5: h11_poll_lock prevents concurrent dual-writer updates to kStageCore3Va,
    // and future last_hb_cntpct saturates instead of underflowing.
    let c3_seq_before = rd_u32(&uc, STAGE_CORE3_VA);
    wr_u8(&mut uc, AF_EXT_STATE_VA, 1); // simulate peer core holding h11_poll_lock
    wr_u32(&mut uc, IPC_VA + 0x180, 4);
    write_h11_rx(&mut uc, 16, 10, 1, false);
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_eq!(rd_u32(&uc, STAGE_CORE3_VA), c3_seq_before);
    wr_u8(&mut uc, AF_EXT_STATE_VA, 0);
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_eq!(rd_u32(&uc, STAGE_CORE3_VA), c3_seq_before + 2);
    assert_eq!(rd_u8(&uc, AF_EXT_STATE_VA), 0);
    let future_hb = st.borrow().cntpct + 1_000_000;
    wr_u64(&mut uc, AF_STATE_4K_VA + HDR_LAST_HB_CNTPCT, future_hb);
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_ne!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0
    );

    // P09 ALWAYS passes through to stock WobbleStep (returning 0 early deadlocks
    // CafProcess_EventLoop in EventFlag::Wait(0x02, TMO_FEVR)!); P10 holds on
    // idle settled post-lock FV and writes *r3=0, *a4=0 (stock 0x53614f50).
    let p10_r3_va = SCRATCH_VA + 0x23c00;
    let p10_a4_va = SCRATCH_VA + 0x23c04;
    let p10_args = [caf, 0x11, 0x22, p10_r3_va, p10_a4_va, 0x7f];
    wr_u32(&mut uc, lfc + 0xb8, 30);
    wr_u32(&mut uc, STAGE_DIAG_VA + 4, 0); // clear cdaf_fv_hi_hint
    wr_u32(&mut uc, STAGE_DIAG_VA + 0x10, 0); // clear afc_err_q16_hint
    st.borrow_mut().rets.insert(0x5361_f6c8, 1);
    st.borrow_mut().calls.clear();
    assert_eq!(call_fn(&mut uc, 0x5441_0100, &[caf, 1]), 1);
    let _ = call_fn(&mut uc, 0x5441_0120, &p10_args);
    assert_eq!(st.borrow().calls.len(), 2);
    assert_eq!(st.borrow().calls[0].va, 0x5361_f6c8);
    assert_eq!(st.borrow().calls[1].va, 0x5361_4ec4);

    // Wire real m_ardwContrastDataH/V/Y[0] buffers for area 0 (as populated by 0x53622930).
    let fv_h_buf = SCRATCH_VA + 0x23000;
    let fv_v_buf = SCRATCH_VA + 0x23400;
    let fv_y_buf = SCRATCH_VA + 0x23800;
    wr_u8(&mut uc, caf + 0x85c8, 0); // idle AF-C monitor
    wr_u8(&mut uc, caf + 0x85cc, 0); // no cancel
    wr_u8(&mut uc, caf + 0x85cd, 0); // no stop pending
    wr_u8(&mut uc, caf + 0x85d1, 1); // LFC move idle (not in-flight)
    wr_u8(&mut uc, lfc + 0xcc, 0); // LFC idle
    wr_u16(&mut uc, caf + 0x15e0, 1);
    wr_u32(&mut uc, caf + 0x1620, (-2i32) as u32);
    wr_u32(&mut uc, caf + 0x42e0, fv_h_buf);
    wr_u32(&mut uc, caf + 0x4358, fv_v_buf);
    wr_u32(&mut uc, caf + 0x43d0, fv_y_buf);
    // Lock via P07 (*next_state = 128) resets afc_hold_latched = 0 (unlatched),
    // so first settled idle P10 frame latches sharp FV = 10_000, Y = 5_000 & clears *r3/*a4!
    let _ = call_fn(&mut uc, 0x5441_0080, &[caf]);
    wr_u32(&mut uc, fv_h_buf, 1_200); // blurry scan-start sample 0 at P07 time
    st.borrow_mut().peak_next_state = Some(128);
    let _ = call_fn(&mut uc, 0x5441_00c0, &[caf, 0x550b_695d, ns_va]);
    // Lens finishes async return move -> 0x53622928 writes sharp settled FV=10_000.
    wr_u32(&mut uc, fv_h_buf, 10_000);
    wr_u32(&mut uc, fv_v_buf, 9_000);
    wr_u32(&mut uc, fv_y_buf, 5_000);
    wr_u8(&mut uc, p10_r3_va, 0xaa);
    wr_u8(&mut uc, p10_a4_va, 0xbb);
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_0120, &p10_args); // latches 10_000 & suppresses!
    assert!(st.borrow().calls.is_empty());
    assert_eq!(rd_u8(&uc, p10_r3_va), 0);
    assert_eq!(rd_u8(&uc, p10_a4_va), 0);
    // Stationary indoor noise (+/- 15% < 18% deadband) stays suppressed in P10.
    wr_u32(&mut uc, fv_h_buf, 8_500);
    wr_u8(&mut uc, p10_r3_va, 0x55);
    wr_u8(&mut uc, p10_a4_va, 0x66);
    let _ = call_fn(&mut uc, 0x5441_0120, &p10_args);
    assert!(st.borrow().calls.is_empty());
    assert_eq!(rd_u8(&uc, p10_r3_va), 0);
    assert_eq!(rd_u8(&uc, p10_a4_va), 0);
    // Moderate out-of-band (22% drop: 10_000 -> 7_800): suppressed for 4 frames,
    // forwards all 6 args to stock AfcRetrigger on 5th frame AND stays released
    // on frame 6+ until a fresh P07 or P09(ret=1) lock re-arms hold!
    wr_u32(&mut uc, fv_h_buf, 7_800);
    wr_u32(&mut uc, fv_v_buf, 7_000);
    for _ in 0..4 {
        let _ = call_fn(&mut uc, 0x5441_0120, &p10_args);
    }
    assert!(st.borrow().calls.is_empty());
    let _ = call_fn(&mut uc, 0x5441_0120, &p10_args);
    assert_eq!(st.borrow().calls.len(), 1);
    assert_eq!(&st.borrow().calls[0].args[..6], &p10_args);
    let _ = call_fn(&mut uc, 0x5441_0120, &p10_args);
    assert_eq!(st.borrow().calls.len(), 2, "must stay released post-break");

    // Re-lock via P09 (WobbleStep returning 1) re-arms P10 hold; then large
    // subject motion (>= 30% FV drop: 6_800) breaks P10 IMMEDIATELY!
    wr_u32(&mut uc, fv_h_buf, 10_000);
    st.borrow_mut().calls.clear();
    assert_eq!(call_fn(&mut uc, 0x5441_0100, &[caf, 1]), 1); // P09 always calls stock!
    assert_eq!(st.borrow().calls.len(), 1);
    assert_eq!(st.borrow().calls[0].va, 0x5361_f6c8);
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_0120, &p10_args); // latches 10_000 & holds
    assert!(st.borrow().calls.is_empty());
    wr_u32(&mut uc, fv_h_buf, 6_800);
    wr_u32(&mut uc, fv_v_buf, 6_500);
    let _ = call_fn(&mut uc, 0x5441_0120, &p10_args);
    let _ = call_fn(&mut uc, 0x5441_0120, &p10_args);
    assert_eq!(st.borrow().calls.len(), 2);
    assert_eq!(st.borrow().calls[0].va, 0x5361_4ec4);

    // P06 zero-overshoot check: stock PEAK_RETURN (8) is NEVER held back to 4!
    let _ = call_fn(&mut uc, 0x5441_0080, &[caf]);
    wr_u32(&mut uc, STAGE_DIAG_VA + 4, 100);
    st.borrow_mut().scan_next_state = Some(8);
    for i in 0..5 {
        wr_u32(&mut uc, lfc + 0xb8, i * 5);
        let _ = call_fn(&mut uc, 0x5441_00a0, &[caf, 0x550b_695d, ns_va]);
        assert_eq!(rd_u16(&uc, ns_va), 8, "zero forced overshoot ticks #{i}");
    }
    assert_task_stack_guards(&uc);
}

#[test]
fn u04_snap_p11_and_p14_cache_and_sentinels() {
    let p = pack();
    let (mut uc, st) = new_synth_emu(p);
    arm_cfw(&mut uc, CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_DEFAULT);

    let oaf = SCRATCH_VA + 0x1000;
    let alc = SCRATCH_VA + 0x2000;
    let lfc = SCRATCH_VA + 0x3000;
    let calc = SCRATCH_VA + 0x4000;
    let temp = SCRATCH_VA + 0x5000;
    let notify = SCRATCH_VA + 0x6000;
    wr_u32(&mut uc, oaf + 0x48, notify);
    wr_u32(&mut uc, oaf + 0x4c, alc);
    wr_u32(&mut uc, alc + 0x0c, lfc);
    wr_u32(&mut uc, alc + 0x10, calc);
    init_lfc(&mut uc, lfc, 2, [-176, -160, -160, 400, 400, 416], 0);
    wr_u32(&mut uc, lfc + 0x5c, temp);
    wr_u32(&mut uc, lfc + 0x6c, calc);

    // 1. Same-flank snap (cur=0 -> tgt=50, dir=0 == last_approach_dir=0):
    //    AcquireOwner(1) -> SetNoOvershoot(1) -> stock Snap -> P14 reuses
    //    SnapTgtCache -> async busy defers restore until [lfc+0xCC]==0 (P1.2).
    {
        let mut b = st.borrow_mut();
        b.rets.insert(VA_SNAP_ACQ, 1);
        b.rets.insert(VA_SNAP_DIST, 200);
        b.rets.insert(VA_CALC_DIST_TO_INV, 5_000);
        b.rets.insert(VA_CALC_MODE, 0);
        b.rets.insert(VA_CALC_INV_TO_PLS, 50);
        b.rets.insert(VA_LFC_SUBMIT, 0);
        b.submit_sets_busy = true;
        b.snap_calls_p14 = Some((lfc, 5_000, 2_500));
        b.calls.clear();
    }
    assert_eq!(call_fn(&mut uc, 0x5441_0140, &[oaf]), 1);
    assert_eq!(rd_u32(&uc, STAGE_DIAG_VA + 0x1c), 1); // snap_cache_hits
    assert_eq!(rd_u32(&uc, STAGE_SNAP_VA + 16 + 12), 0); // valid cleared
    assert_ne!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_NO_OV_PENDING_CLEAR,
        0
    );
    {
        let b = st.borrow();
        let inv_calls = b
            .calls
            .iter()
            .filter(|c| c.va == VA_CALC_INV_TO_PLS)
            .count();
        assert_eq!(inv_calls, 1, "P14 must reuse SnapTgtCache");
        let no_ov: Vec<u32> = b
            .calls
            .iter()
            .filter(|c| c.va == VA_ALC_NO_OV)
            .map(|c| c.args[1])
            .collect();
        assert_eq!(no_ov, vec![1], "must NOT clear no_ov while LFC busy");
        assert!(b
            .calls
            .iter()
            .any(|c| c.va == VA_ALC_CTRL_MODE && c.args[1] == 0));
    }
    // While still busy, P15 must NOT clear no_ov; once idle, P15 drains 0x590a(0).
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_01c0, &[lfc, 0x8010, 0, 0, 0]);
    assert!(!st
        .borrow()
        .calls
        .iter()
        .any(|c| c.va == VA_LFC_CTRL && c.args[1] == 0x590a));
    wr_u8(&mut uc, lfc + 0xcc, 0);
    st.borrow_mut().submit_sets_busy = false;
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_01c0, &[lfc, 0x8010, 0, 0, 0]);
    assert!(st
        .borrow()
        .calls
        .iter()
        .any(|c| c.va == VA_LFC_CTRL && c.args[1] == 0x590a && c.args[2] == 0));
    assert_eq!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_NO_OV_PENDING_CLEAR,
        0
    );

    // 1b. Unowned lens (AcquireOwner == 0, e.g. CafProcess active): MUST NOT
    //     touch SetNoOvershoot, SetFocusCtrlMode, or s1_active (P1.2).
    wr_u8(&mut uc, AF_HOOK_STATE_VA + 2, 1); // s1_active = 1
    {
        let mut b = st.borrow_mut();
        b.rets.insert(VA_SNAP_ACQ, 0);
        b.calls.clear();
    }
    assert_eq!(call_fn(&mut uc, 0x5441_0140, &[oaf]), 0);
    assert_eq!(rd_u8(&uc, AF_HOOK_STATE_VA + 2), 1);
    {
        let b = st.borrow();
        assert!(!b.calls.iter().any(|c| c.va == VA_ALC_NO_OV));
        assert!(!b.calls.iter().any(|c| c.va == VA_ALC_CTRL_MODE));
        assert!(b.calls.iter().any(|c| c.va == VA_SNAP_FIN));
    }

    // 1c. Conservative P14 hmin overshoot fence on speculative pre-S1 even when
    // [lfc+0x269] == 1 (active CafProcess::FailReturn P14 never rejects!).
    wr_u8(&mut uc, lfc + 0x269, 1);
    wr_u16(&mut uc, lfc + 0x188, 20); // -160 - 20 = -180 < -176
    st.borrow_mut()
        .rets
        .insert(VA_CALC_INV_TO_PLS, (-160i32) as u32);
    st.borrow_mut().cntpct += 6 * CNTPCT_PER_MS;
    let fl_u04 = rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS);
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        fl_u04 | HDR_FL_PRE_S1_IN_FLIGHT,
    );
    assert_eq!(
        call_fn(&mut uc, 0x5441_01a0, &[lfc, 0, 0x5906, 0, 5_000, 1_000]),
        1
    );
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        fl_u04 & !HDR_FL_PRE_S1_IN_FLIGHT,
    );
    wr_u8(&mut uc, lfc + 0x269, 0);
    wr_u16(&mut uc, lfc + 0x188, 5);
    st.borrow_mut().rets.insert(VA_CALC_INV_TO_PLS, 50);

    // 2. P11 early-exit (stock Snap returns 0 without reaching P14) MUST restore
    //    no_ov=[1,0], skip SetFocusCtrlMode, and clear SnapTgtCache.valid = 0
    //    so a 2^32 cntpct_lo wrap (~107.4 s) cannot reuse it.
    {
        let mut b = st.borrow_mut();
        b.rets.insert(VA_SNAP_ACQ, 1);
        b.rets.insert(0x5363_3998, 0);
        b.snap_calls_p14 = None;
        b.calls.clear();
    }
    assert_eq!(call_fn(&mut uc, 0x5441_0140, &[oaf]), 0);
    assert_eq!(rd_u32(&uc, STAGE_SNAP_VA + 16 + 12), 0);
    {
        let b = st.borrow();
        let no_ov: Vec<u32> = b
            .calls
            .iter()
            .filter(|c| c.va == VA_ALC_NO_OV)
            .map(|c| c.args[1])
            .collect();
        assert_eq!(no_ov, vec![1, 0]);
        assert!(!b.calls.iter().any(|c| c.va == VA_ALC_CTRL_MODE));
    }
    st.borrow_mut().cntpct += 1u64 << 32; // exact 32-bit wrap
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(&mut uc, 0x5441_01a0, &[lfc, 0, 0x5906, 0, 5_000, 1_000]),
        0
    );
    assert_eq!(rd_u32(&uc, STAGE_DIAG_VA + 0x1c), 1, "stale cache reused!");
    assert!(st.borrow().calls.iter().any(|c| c.va == VA_CALC_INV_TO_PLS));

    // 3. |tgt - cur| <= 1 -> 0 move, [oaf+0xA4]=2, AfNotify(0,4,0) + FinishNotify,
    //    returns 0 (NOT 1!) so OtherafProcess skips EventFlag::Wait(0x10, TMO_FEVR) (P1.1).
    wr_u32(&mut uc, lfc + 0xb8, 49);
    {
        let mut b = st.borrow_mut();
        b.rets.insert(VA_SNAP_ACQ, 1);
        b.calls.clear();
    }
    assert_eq!(call_fn(&mut uc, 0x5441_0140, &[oaf]), 0);
    assert_eq!(rd_u8(&uc, oaf + 0xa4), 2);
    assert_eq!(rd_u32(&uc, STAGE_DIAG_VA + 0x18), 1);
    assert_eq!(rd_u32(&uc, STAGE_SNAP_VA + 16 + 12), 0);
    {
        let b = st.borrow();
        assert!(!b.calls.iter().any(|c| c.va == 0x5363_3998));
        assert!(b
            .calls
            .iter()
            .any(|c| c.va == VA_AF_NOTIFY && c.args[1] == 0 && c.args[2] == 4));
        assert!(b.calls.iter().any(|c| c.va == VA_SNAP_FIN));
    }

    // 4. Sentinels 0x1FFFFE00 / 0x1FFFFFFE bypass skip & SetNoOvershoot(1);
    //    P14 rejects sentinel when mode != 0 and accepts when mode == 0 & in-range.
    for sent in [0x1fff_fe00u32, 0x1fff_fffeu32] {
        {
            let mut b = st.borrow_mut();
            b.rets.insert(VA_SNAP_DIST, sent);
            b.rets.insert(VA_CALC_DIST_TO_INV, sent);
            b.rets.insert(0x5363_3998, 1);
            b.calls.clear();
        }
        assert_eq!(call_fn(&mut uc, 0x5441_0140, &[oaf]), 1);
        assert!(!st.borrow().calls.iter().any(|c| c.va == VA_ALC_NO_OV));
        assert!(st.borrow().calls.iter().any(|c| c.va == 0x5363_3998));

        // Speculative pre-S1 rejects sentinel when mode != 0; active P14 always
        // forwards safely (never wedges CafProcess::FailReturn state 64 -> 128).
        st.borrow_mut().rets.insert(VA_CALC_MODE, 1);
        let fl_s = rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS);
        wr_u32(
            &mut uc,
            AF_STATE_4K_VA + HDR_FLAGS,
            fl_s | HDR_FL_PRE_S1_IN_FLIGHT,
        );
        assert_eq!(
            call_fn(&mut uc, 0x5441_01a0, &[lfc, 0, 0x5906, 0, sent, 1_000]),
            1
        );
        wr_u32(
            &mut uc,
            AF_STATE_4K_VA + HDR_FLAGS,
            fl_s & !HDR_FL_PRE_S1_IN_FLIGHT,
        );
        st.borrow_mut().rets.insert(VA_CALC_MODE, 0);
        st.borrow_mut()
            .rets
            .insert(VA_CALC_INV_TO_PLS, (-81i32) as u32);
        // Anchor idle + wait 5 ms for reversal settle (last_dir=0, tgt=-81 < 49 -> dir=1).
        let _ = call_fn(&mut uc, 0x5441_01c0, &[lfc, 0x8010, 0, 0, 0]);
        st.borrow_mut().cntpct += 6 * CNTPCT_PER_MS;
        assert_eq!(
            call_fn(&mut uc, 0x5441_01a0, &[lfc, 0, 0x5906, 0, sent, 1_000]),
            0
        );
    }
}

#[test]
fn u05_actuator_fence_p12_to_p17_and_temp_mutex() {
    let p = pack();
    let (mut uc, st) = new_synth_emu(p);
    arm_cfw(&mut uc, CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_DEFAULT);

    let caf = SCRATCH_VA + 0x1000;
    let alc = SCRATCH_VA + 0x2000;
    let lfc = SCRATCH_VA + 0x3000;
    let temp_obj = SCRATCH_VA + 0x4000;
    let holder = SCRATCH_VA + 0x5000;
    let inner = SCRATCH_VA + 0x6000;
    let calc = SCRATCH_VA + 0x7000;
    wr_u32(&mut uc, caf + 0x4c, alc);
    wr_u32(&mut uc, alc + 0x0c, lfc);
    init_lfc(&mut uc, lfc, 2, [-176, -160, -160, 400, 400, 416], 200);
    wr_u32(&mut uc, lfc + 0x5c, temp_obj);
    wr_u32(&mut uc, lfc + 0x6c, calc);
    wr_u32(&mut uc, temp_obj + 0x2c + 4, 7); // mtxid = 7
    wr_u8(&mut uc, temp_obj + 0x2c + 13, 0); // non-recursive
    wr_u32(&mut uc, temp_obj + 0x518, holder);
    wr_u32(&mut uc, holder, inner);
    wr_u32(&mut uc, STOCK_MTX_MAP_VA, 0x5540_0000);
    st.borrow_mut().rets.insert(VA_LFC_SUBMIT, 0);

    // Uninit temp: active P13 preserves stock 2500 pps (stock 0x53953610 enforces
    // cold cap before [caf+0x6574], avoiding GetDirDiff 2-pulse mismatch), while
    // speculative pre-S1 enforces fail-safe cold cap 1500 pps, 0 Mutex::Lock calls!
    // P13 (0x5908): +250 from cur=200 -> steps=50, dir=0, r3=0.
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(&mut uc, 0x5441_0180, &[lfc, 0, 0x5908, 0, 250, 2_500]),
        0
    );
    assert_eq!(st.borrow().calls[0].args[5], 2_500);
    assert!(!st.borrow().calls.iter().any(|c| c.va == VA_MTX_LOCK));
    assert_eq!(rd_u8(&uc, AF_STATE_4K_VA + HDR_LAST_DRIVE_DIR), 0);
    assert_eq!(rd_u16(&uc, AF_STATE_4K_VA + HDR_DUTY_USED_MS), 20); // ceil(50*1000/2500)

    // SubmitCmd returning 1 (FAIL) MUST NOT commit duty!
    st.borrow_mut().rets.insert(VA_LFC_SUBMIT, 1);
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 0, 100, 1_500]),
        1
    );
    assert_eq!(rd_u16(&uc, AF_STATE_4K_VA + HDR_DUTY_USED_MS), 20);
    st.borrow_mut().rets.insert(VA_LFC_SUBMIT, 0);

    // P13 signed negative target -80 -> derived dir=1 despite r3=0!
    // Speculative pre-S1 still rejects while busy or < 5 ms after first busy==0,
    // whereas active CafProcess moves NEVER reject on Rule 3 (avoiding [caf+0x85d1]=0 freeze!).
    let fl_pre = rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS);
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        fl_pre | HDR_FL_PRE_S1_IN_FLIGHT,
    );
    wr_u8(&mut uc, lfc + 0xcc, 1);
    assert_eq!(
        call_fn(
            &mut uc,
            0x5441_0180,
            &[lfc, 0, 0x5908, 0, (-80i32) as u32, 2_500]
        ),
        1
    );
    wr_u8(&mut uc, lfc + 0xcc, 0);
    assert_eq!(
        call_fn(
            &mut uc,
            0x5441_0180,
            &[lfc, 0, 0x5908, 0, (-80i32) as u32, 2_500]
        ),
        1
    ); // anchors idle at t
    st.borrow_mut().cntpct += 4 * CNTPCT_PER_MS;
    assert_eq!(
        call_fn(
            &mut uc,
            0x5441_0180,
            &[lfc, 0, 0x5908, 0, (-80i32) as u32, 2_500]
        ),
        1
    );
    let fl_clr = rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS);
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        fl_clr & !HDR_FL_PRE_S1_IN_FLIGHT,
    );
    st.borrow_mut().cntpct += CNTPCT_PER_MS; // exact 5 ms
    assert_eq!(
        call_fn(
            &mut uc,
            0x5441_0180,
            &[lfc, 0, 0x5908, 0, (-80i32) as u32, 2_500]
        ),
        0
    );
    assert_eq!(rd_u8(&uc, AF_STATE_4K_VA + HDR_LAST_DRIVE_DIR), 1);

    // Non-recursive E_ILUSE guard: if IsOwnedByCurrentTask == 1, skip Mutex::Lock!
    {
        let mut b = st.borrow_mut();
        b.rets.insert(VA_MTX_IS_OWNER, 1);
        b.calls.clear();
    }
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert!(!st.borrow().calls.iter().any(|c| c.va == VA_MTX_LOCK));

    // T = -50, 50, 51, 420 dC across P08 <= 10 Hz TMO_POL=0 refresh + P17 clamp.
    let refresh_and_check = |uc: &mut Unicorn<'_, ()>, temp_dc: i32, want_pps: u32| {
        {
            let mut b = st.borrow_mut();
            b.cntpct += 101 * CNTPCT_PER_MS;
            b.rets.insert(VA_MTX_IS_OWNER, 0);
            b.rets.insert(VA_MTX_LOCK, 1);
            b.rets.insert(VA_TEMP_READ, temp_dc as u32);
            b.calls.clear();
        }
        let _ = call_fn(uc, 0x5441_00e0, &[caf]);
        assert_eq!(
            rd_u16(uc, AF_STATE_4K_VA + HDR_CACHED_TEMP_DC) as i16,
            temp_dc as i16
        );
        let lock_call = st
            .borrow()
            .calls
            .iter()
            .find(|c| c.va == VA_MTX_LOCK)
            .cloned()
            .unwrap();
        assert_eq!(lock_call.args[1], 0, "must pass TMO_POL=0");
        st.borrow_mut().calls.clear();
        let _ = call_fn(uc, 0x5441_0200, &[lfc, 0x8916, 0, 0, 2_500]);
        assert_eq!(st.borrow().calls[0].args[4], want_pps, "T={temp_dc}");
        assert!(!st.borrow().calls.iter().any(|c| c.va == VA_MTX_LOCK));
    };
    refresh_and_check(&mut uc, -50, 1_500);
    refresh_and_check(&mut uc, 50, 1_500);
    refresh_and_check(&mut uc, 51, 2_500);
    // <= 10 Hz rate limit: 50 ms later must NOT call Mutex::Lock.
    st.borrow_mut().cntpct += 50 * CNTPCT_PER_MS;
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert!(!st.borrow().calls.iter().any(|c| c.va == VA_MTX_LOCK));
    // Stale > 1.0 s: active P17 preserves stock 2500 pps (GetDirDiff parity),
    // while pre-S1 enforces fail-safe 1500 pps!
    st.borrow_mut().cntpct += 1_000 * CNTPCT_PER_MS;
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_0200, &[lfc, 0x8916, 0, 0, 2_500]);
    assert_eq!(st.borrow().calls[0].args[4], 2_500);
    let fl_st = rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS);
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        fl_st | HDR_FL_PRE_S1_IN_FLIGHT,
    );
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_0200, &[lfc, 0x8916, 0, 0, 2_500]);
    assert_eq!(st.borrow().calls[0].args[4], 1_500);
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        fl_st & !HDR_FL_PRE_S1_IN_FLIGHT,
    );
    // Quiet flag -> 120 pps.
    wr_u8(&mut uc, lfc + 0x371, 1);
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_0200, &[lfc, 0x8916, 0, 0, 2_500]);
    assert_eq!(st.borrow().calls[0].args[4], 120);
    wr_u8(&mut uc, lfc + 0x371, 0);
    // T = 420 dC latches thermal cutout, clamps speed to <= 1,200 pps (R3),
    // stays latched on E_TMOUT and cooling > 400 dC, cleared by <= 400 dC.
    refresh_and_check(&mut uc, 420, 1_200);
    assert_ne!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_THERMAL_LATCHED,
        0
    );
    // P16 preserves WobbleObj mode=4 coil phase when hot (forces mode=0 only on
    // invalid mode > 4 or pre-S1); P15 NEVER blocks stop.
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_01e0, &[lfc, 0x5928, 4, 0, 0]);
    assert_eq!(st.borrow().calls[0].args[2], 4);
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_01e0, &[lfc, 0x5928, 5, 0, 0]);
    assert_eq!(st.borrow().calls[0].args[2], 0);
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_01c0, &[lfc, 0x8010, 0, 0, 0]);
    assert_eq!(st.borrow().calls[0].va, VA_LFC_CTRL);
    // E_TMOUT (Mutex::Lock returns 0) keeps thermal latched.
    st.borrow_mut().cntpct += 101 * CNTPCT_PER_MS;
    st.borrow_mut().rets.insert(VA_MTX_LOCK, 0);
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_ne!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_THERMAL_LATCHED,
        0
    );
    refresh_and_check(&mut uc, 250, 2_500);
    assert_eq!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_THERMAL_LATCHED,
        0
    );

    // Active P12 (0x8900) ALWAYS preserves `a4` verbatim so [alc+0x18] ==
    // [lfc+0x1e8] (stock LFC 0x53957858..0x53957884 clamps physical travel
    // AFTER writing [lfc+0x1e8]), while speculative pre-S1 strictly rejects
    // out-of-range moves (`tgt - ov < hmin`).
    wr_u32(&mut uc, lfc + 0xb8, (-150i32) as u32);
    wr_u16(&mut uc, lfc + 0x188, 5);
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 1, 10, 1_500]),
        0
    );
    assert_eq!(st.borrow().calls.last().unwrap().args[4], 10);
    assert_eq!(rd_u8(&uc, AF_HOOK_STATE_VA + HS_LAST_APPROACH_DIR), 0);
    // Immediate dir=1 active move after overshoot return leg NEVER rejects (settle-waits & submits!).
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 1, 1, 1_500]),
        0
    );
    assert_eq!(st.borrow().calls.last().unwrap().args[4], 1);
    st.borrow_mut().cntpct += 6 * CNTPCT_PER_MS;
    wr_u16(&mut uc, lfc + 0x188, 20); // tgt(-160) - ov(20) = -180 < hmin(-176)
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 1, 10, 1_500]),
        0
    );
    assert_eq!(
        st.borrow().calls.last().unwrap().args[4],
        10,
        "active P12 must forward a4 verbatim to preserve [alc+0x18]==[lfc+0x1e8]!"
    );
    // Speculative pre-S1 DOES reject `tgt - ov < hmin`!
    let fl_ov_pre = rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS);
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        fl_ov_pre | HDR_FL_PRE_S1_IN_FLIGHT,
    );
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 1, 10, 1_500]),
        1
    );
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        fl_ov_pre & !HDR_FL_PRE_S1_IN_FLIGHT,
    );
    // rev>1/Mono/HDF [-159, 400] active P12 preserves a4 verbatim; shifted [-168, 400] accepts 18.
    init_lfc(&mut uc, lfc, 3, [-175, -159, -159, 400, 400, 416], -150);
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 1, 10, 1_500]),
        0
    );
    assert_eq!(st.borrow().calls.last().unwrap().args[4], 10);
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 1, 9, 1_500]),
        0
    );
    let _ = call_fn(&mut uc, 0x5441_01c0, &[lfc, 0x8010, 0, 0, 0]);
    st.borrow_mut().cntpct += 6 * CNTPCT_PER_MS;
    init_lfc(&mut uc, lfc, 2, [-184, -168, -168, 400, 400, 416], -150);
    wr_u32(&mut uc, lfc + 0x5c, temp_obj);
    wr_u32(&mut uc, lfc + 0x6c, calc);
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 1, 18, 1_500]),
        0
    );

    // 20% active (2,000 ms / 10 s) & 2.5% pre-S1 (250 ms / 10 s) duty lockout.
    let _ = call_fn(&mut uc, 0x5441_01c0, &[lfc, 0x8010, 0, 0, 0]);
    st.borrow_mut().cntpct += 11_000 * CNTPCT_PER_MS;
    wr_u32(&mut uc, lfc + 0xb8, 300);
    wr_u16(&mut uc, lfc + 0x188, 0);
    let fl = rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS);
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        fl | HDR_FL_PRE_S1_IN_FLIGHT,
    );
    // 200 steps @ 1000 pps = 200 ms (OK); +100 ms = 300 > 250 ms (rejected).
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 1, 200, 1_000]),
        0
    );
    assert_eq!(rd_u16(&uc, AF_STATE_4K_VA + HDR_PRE_S1_DUTY_MS), 200);
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 1, 100, 1_000]),
        1
    );
    let fl_now = rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS);
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        fl_now & !HDR_FL_PRE_S1_IN_FLIGHT,
    );
    // Active duty: 200 + 1000 = 1200 (OK); wait 2000 ms (active credit 400 -> 800,
    // 2s thermal resets) + 1000 = 1800 (OK); active P12 over budget PACES & submits
    // (returns 0, never freezing CafProcess!), while P14 (0x5906) & pre-S1 still reject!
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 1, 400, 400]),
        0
    );
    st.borrow_mut().cntpct += 2_000 * CNTPCT_PER_MS;
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 1, 400, 400]),
        0
    );
    let clamps_before_duty = rd_u32(&uc, AF_STATE_4K_VA + HDR_FENCE_CLAMPS);
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 1, 120, 400]),
        0
    );
    assert!(rd_u32(&uc, AF_STATE_4K_VA + HDR_FENCE_CLAMPS) > clamps_before_duty);
    assert!(rd_u32(&uc, AF_STATE_4K_VA + HDR_FENCE_REJECTS) > 0);
    // With ov == 0, far-dir move seats on dir = 1 (P2.2).
    assert_eq!(rd_u8(&uc, AF_HOOK_STATE_VA + HS_LAST_APPROACH_DIR), 1);

    // P1.4: (a) future duty_last_cntpct / rev_idle_cntpct saturate (no u64 underflow):
    // Speculative pre-S1 P14 (0x5906) rejects without crediting negative elapsed time.
    let future_ts = st.borrow().cntpct + 1_000 * CNTPCT_PER_MS;
    wr_u64(&mut uc, AF_STATE_4K_VA + HDR_DUTY_LAST_CNTPCT, future_ts);
    wr_u16(&mut uc, AF_STATE_4K_VA + HDR_DUTY_USED_MS, 1_900);
    st.borrow_mut().rets.insert(VA_CALC_MODE, 0);
    st.borrow_mut().rets.insert(VA_CALC_INV_TO_PLS, 100);
    let fl_pre2 = rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS);
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        fl_pre2 | HDR_FL_PRE_S1_IN_FLIGHT,
    );
    assert_eq!(
        call_fn(&mut uc, 0x5441_01a0, &[lfc, 0, 0x5906, 0, 5_000, 1_000]),
        1
    );
    assert_eq!(rd_u16(&uc, AF_STATE_4K_VA + HDR_DUTY_USED_MS), 1_900);
    wr_u64(&mut uc, AF_STATE_4K_VA + HDR_REV_IDLE_CNTPCT, future_ts);
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 0, 10, 1_000]),
        1
    );
    // (b) P14 re-samples `now` & `lfc` AFTER InvDistToPulse blocks and peer commits.
    st.borrow_mut().cntpct += 15_000 * CNTPCT_PER_MS;
    {
        let mut b = st.borrow_mut();
        b.rets.insert(VA_CALC_MODE, 0);
        b.rets.insert(VA_CALC_INV_TO_PLS, 100); // cur=300 -> 100 (200 steps @ 1000 = 200 ms)
        b.inv_peer_race = Some((0, 50 * CNTPCT_PER_MS, 1_900));
    }
    assert_eq!(
        call_fn(&mut uc, 0x5441_01a0, &[lfc, 0, 0x5906, 0, 5_000, 1_000]),
        1
    );
    assert_eq!(rd_u16(&uc, AF_STATE_4K_VA + HDR_DUTY_USED_MS), 1_900);
    // Peer flips lfc.busy = 1 during InvDistToPulse on a pre-S1 reversal (cur=300 -> 350).
    {
        let mut b = st.borrow_mut();
        b.rets.insert(VA_CALC_INV_TO_PLS, 350);
        b.inv_peer_race = Some((lfc, 10 * CNTPCT_PER_MS, 0));
    }
    assert_eq!(
        call_fn(&mut uc, 0x5441_01a0, &[lfc, 0, 0x5906, 0, 5_000, 1_000]),
        1
    );
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        fl_pre2 & !HDR_FL_PRE_S1_IN_FLIGHT,
    );
    // (c) Held fence_lock: P08 & P15 skip updating rev_idle_cntpct; P15 still stops!
    wr_u8(&mut uc, lfc + 0xcc, 0);
    wr_u64(&mut uc, AF_STATE_4K_VA + HDR_REV_IDLE_CNTPCT, 0x1234_5678);
    wr_u8(&mut uc, AF_STATE_4K_VA + HDR_FENCE_LOCK, 1);
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    let _ = call_fn(&mut uc, 0x5441_01c0, &[lfc, 0x8010, 0, 0, 0]);
    assert_eq!(
        rd_u64(&uc, AF_STATE_4K_VA + HDR_REV_IDLE_CNTPCT),
        0x1234_5678
    );
    assert!(st
        .borrow()
        .calls
        .iter()
        .any(|c| c.va == VA_LFC_CTRL && c.args[1] == 0x8010));
    wr_u8(&mut uc, AF_STATE_4K_VA + HDR_FENCE_LOCK, 0);

    // P2.1: 2.0 s thermal bucket (1,500 ms) stays monotonic across 2^32 CNTPCT wrap!
    // (P12 submits 1,000 ms; pre-S1 P14 rejects 600 ms across wrap because 970 + 600 > 1500 ms.)
    st.borrow_mut().cntpct = (1u64 << 32) - 20 * CNTPCT_PER_MS;
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 1, 400, 400]),
        0
    ); // 1,000 ms
    st.borrow_mut().cntpct = (1u64 << 32) + 20 * CNTPCT_PER_MS; // +40 ms across wrap (30 ms credit)
    st.borrow_mut().rets.insert(VA_CALC_MODE, 0);
    st.borrow_mut().rets.insert(VA_CALC_INV_TO_PLS, 60); // cur=300 -> 60 (240 steps @ 400 = 600 ms)
    let fl_wrap = rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS);
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        fl_wrap | HDR_FL_PRE_S1_IN_FLIGHT,
    );
    assert_eq!(
        call_fn(&mut uc, 0x5441_01a0, &[lfc, 0, 0x5906, 0, 5_000, 400]),
        1,
        "970 + 600 = 1570 > 1500 ms must reject pre-S1 P14 across 2^32 CNTPCT wrap"
    );
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        fl_wrap & !HDR_FL_PRE_S1_IN_FLIGHT,
    );

    // Corrupt lfc bounds (smin >= smax) -> active P12 latches b11, clears b00..b19,
    // and forwards safely to stock (returns 0, never wedging CafProcess!).
    init_lfc(&mut uc, lfc, 2, [-176, -160, 100, 100, 400, 416], 100);
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 0, 1, 1_000]),
        0
    );
    assert_eq!(rd_u32(&uc, CFW_KILLSW_FLAGS_VA) & CFW_FLAG_AF_ALL, 0);
    assert_ne!(rd_u32(&uc, CFW_KILLSW_FAULT_VA) & CFW_FLAG_AF_FENCE, 0);
}

#[test]
fn u06_p18_p19_p20_tracker_pivot_and_panic_recovery() {
    let p = pack();
    let (mut uc, st) = new_synth_emu(p);
    attach_sp_and_insn_tracker(&mut uc, &st);
    arm_cfw(&mut uc, CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_DEFAULT);

    // P18: reject PA outside IMAGE1, publish wake_demand=1 + doorbell, final 0 on 1->0 edge.
    let fdesc = SCRATCH_VA + 0x1000;
    wr_u32(&mut uc, fdesc + 0x2e0, 0x5500_0000); // outside IMAGE1
    wr_u32(&mut uc, fdesc + 0x314, 0);
    let _ = call_fn(&mut uc, 0x5441_0220, &[0, fdesc]);
    assert_eq!(rd_u32(&uc, STAGE_DIAG_VA + 0x2c), 1);
    assert_eq!(rd_u32(&uc, IPC_VA), 0);

    wr_u32(&mut uc, AF_STATE_4K_VA + HDR_DOORBELL_VA, DOORBELL_VA);
    wr_u32(&mut uc, fdesc + 0x2e0, 0x5d8a_0000); // valid IMAGE1
    wr_u8(&mut uc, AF_HOOK_STATE_VA + 2, 1); // s1_active = 1
    let _ = call_fn(&mut uc, 0x5441_0220, &[0, fdesc]);
    assert_eq!(rd_u32(&uc, IPC_VA), 2);
    assert_eq!(rd_u32(&uc, IPC_VA + 8 * 4), 1); // kCore3TxFlagWakeDemand
    assert_eq!(rd_u32(&uc, DOORBELL_VA), 1);
    // 1 -> 0 edge publishes ONE final wake_demand=0, then stops updating.
    wr_u32(&mut uc, DOORBELL_VA, 0);
    wr_u8(&mut uc, AF_HOOK_STATE_VA + 2, 0);
    let _ = call_fn(&mut uc, 0x5441_0220, &[0, fdesc]);
    assert_eq!(rd_u32(&uc, IPC_VA), 4);
    assert_eq!(rd_u32(&uc, IPC_VA + 8 * 4), 0);
    assert_eq!(rd_u32(&uc, DOORBELL_VA), 0);
    let _ = call_fn(&mut uc, 0x5441_0220, &[0, fdesc]);
    assert_eq!(rd_u32(&uc, IPC_VA), 4, "must stop publishing when idle");

    // P20: preserves all 7 args verbatim and exports FaceCandRing.
    let fsvc = SCRATCH_VA + 0x3000;
    let fres = SCRATCH_VA + 0x4000;
    wr_u32(&mut uc, fsvc + 0x78, fres);
    wr_u32(&mut uc, fres, 2_000);
    wr_u32(&mut uc, fres + 4, 2_000);
    wr_u32(&mut uc, fres + 8, 1_500);
    wr_u32(&mut uc, fres + 12, 1_500);
    st.borrow_mut().calls.clear();
    st.borrow_mut().rets.insert(0x5389_6398, 0x42);
    let p20_args = [fsvc, 0x101, 1, 0x303, 0x404, 0x505, 0x606];
    assert_eq!(call_fn(&mut uc, 0x5441_0260, &p20_args), 0x42);
    assert_eq!(st.borrow().calls[0].args, p20_args);
    assert_eq!(rd_u32(&uc, STAGE_FACE_VA + 12), 1);

    // P19: frame-0 select_tap ([self+0x34] == 5 -> 1, NOT 0!) + step_with_candidates
    // on 96 KiB TRK_PIVOT_STK with 4 KiB TrackObjPipeSvc stack redzones.
    let tself = SCRATCH_VA + 0x5000;
    let treq = SCRATCH_VA + 0x5100;
    let luma = SCRATCH_VA + 0x10000;
    let (w, h) = (64u32, 48u32);
    for y in 0..h {
        for x in 0..w {
            let inside = (20..40).contains(&x) && (14..32).contains(&y);
            let px: u8 = if inside { 210 } else { 40 };
            wr_u8(&mut uc, luma + y * w + x, px);
        }
    }
    wr_u8(&mut uc, tself + 0x30, 1); // active
    wr_u32(&mut uc, tself + 0x34, 5); // START lag counter
    wr_u32(&mut uc, treq, luma);
    wr_u16(&mut uc, treq + 4, w as u16);
    wr_u16(&mut uc, treq + 6, h as u16);
    wr_u16(&mut uc, treq + 8, w as u16);
    wr_u16(&mut uc, treq + 0x18, 28);
    wr_u16(&mut uc, treq + 0x1a, 22);
    {
        let mut b = st.borrow_mut();
        b.min_sp_task = STACK_TOP_VA;
        b.min_sp_trk = AF_TRK_PIVOT_STK_TOP;
        b.insns = 0;
        b.track_sp = true;
        b.calls.clear();
    }
    let _ = call_fn(&mut uc, 0x5441_0240, &[tself, treq]);
    let (tap_insns, tap_trk_hwm, tap_task_hwm) = {
        let b = st.borrow();
        (
            b.insns,
            AF_TRK_PIVOT_STK_TOP - b.min_sp_trk,
            STACK_TOP_VA - b.min_sp_task,
        )
    };
    assert_eq!(
        rd_u32(&uc, tself + 0x34),
        1,
        "must set [self+0x34]=1, not 0"
    );
    // Cold-verified at 0x536730b0..0x536730d0: [req+0x20] == 0 means TRACKING OK!
    assert_eq!(rd_u8(&uc, treq + 0x20), 0);
    assert_ne!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TRACKING_ACTIVE,
        0
    );
    assert!(st.borrow().calls.is_empty());

    // Subsequent frame: step_with_candidates.
    st.borrow_mut().insns = 0;
    let _ = call_fn(&mut uc, 0x5441_0240, &[tself, treq]);
    let (step_insns, step_trk_hwm) = {
        let b = st.borrow();
        (b.insns, AF_TRK_PIVOT_STK_TOP - b.min_sp_trk)
    };
    eprintln!(
        "U06 P19: task_stack={tap_task_hwm} B, TRK_PIVOT_STK HWM tap={tap_trk_hwm} B step={step_trk_hwm} B, tap_insns={tap_insns}, step_insns={step_insns}"
    );
    assert!(tap_task_hwm < 256);
    assert!(step_trk_hwm + 76 < AF_TRK_PIVOT_STK_TOP - (AF_TRK_PIVOT_STK_VA + 0x1000));
    for off in (0..0x1000u32).step_by(4) {
        assert_eq!(rd_u32(&uc, AF_TRK_PIVOT_STK_VA + off), AF_TRK_PIVOT_CANARY);
    }
    assert_task_stack_guards(&uc);

    // P1.5: P19 skips writing kStageCore3Va while P08 holds h11_poll_lock.
    st.borrow_mut().track_sp = false;
    let c3_seq = rd_u32(&uc, STAGE_CORE3_VA);
    wr_u8(&mut uc, AF_EXT_STATE_VA, 1);
    wr_u32(&mut uc, AF_STATE_4K_VA + HDR_H11_FRAME_ID, 20);
    wr_u32(&mut uc, IPC_VA + 0x180, 9);
    write_h11_rx(&mut uc, 2, 20, 1, false);
    let _ = call_fn(&mut uc, 0x5441_0240, &[tself, treq]);
    assert_eq!(rd_u32(&uc, STAGE_CORE3_VA), c3_seq);
    wr_u8(&mut uc, AF_EXT_STATE_VA, 0);

    // Re-entrancy: TrackJmpBuf.active == 1 -> latches b13, clears b13, enters stock.
    st.borrow_mut().track_sp = false;
    st.borrow_mut().calls.clear();
    wr_u32(&mut uc, AF_TRACK_JMPBUF_VA + 0x34, 1);
    let _ = call_fn(&mut uc, 0x5441_0240, &[tself, treq]);
    assert_eq!(st.borrow().calls[0].va, VA_TRACK_STOCK);
    assert_eq!(st.borrow().calls[0].args[0], tself);
    assert_eq!(st.borrow().calls[0].args[1], treq);
    assert_ne!(rd_u32(&uc, CFW_KILLSW_FAULT_VA) & (1 << 13), 0);
    assert_eq!(rd_u32(&uc, CFW_KILLSW_FLAGS_VA) & (1 << 13), 0);

    // Injected panic inside gr4_trk_step -> longjmp restores r0, r1, r4-r11, sp, lr,
    // latches b13, clears active, and tail-calls stock 0x538E_8B7C!
    wr_u32(&mut uc, AF_TRACK_JMPBUF_VA + 0x34, 0);
    wr_u32(&mut uc, CFW_KILLSW_FAULT_VA, 0);
    wr_u32(
        &mut uc,
        CFW_KILLSW_FLAGS_VA,
        CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_DEFAULT,
    );
    let step_va = p.symbol_va("gr4_trk_step").unwrap() & !1;
    let lj_va = p.symbol_va("gr4_cfw_tracker_panic_longjmp").unwrap() & !1;
    let want_r4_r11 = [0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb];
    for (r, v) in [
        RegisterARM::R4,
        RegisterARM::R5,
        RegisterARM::R6,
        RegisterARM::R7,
        RegisterARM::R8,
        RegisterARM::R9,
        RegisterARM::R10,
        RegisterARM::R11,
    ]
    .iter()
    .zip(want_r4_r11)
    {
        uc.reg_write(*r, u64::from(v)).unwrap();
    }
    st.borrow_mut().calls.clear();
    st.borrow_mut().inject_panic_at = Some((step_va, lj_va));
    let _ = call_fn(&mut uc, 0x5441_0240, &[tself, treq]);
    let c = st.borrow().calls[0].clone();
    assert_eq!(c.va, VA_TRACK_STOCK);
    assert_eq!((c.args[0], c.args[1]), (tself, treq));
    assert_eq!(c.regs_r4_r11, want_r4_r11);
    assert_eq!((c.sp, c.lr), (STACK_TOP_VA, HALT_VA));
    assert_eq!(rd_u32(&uc, AF_TRACK_JMPBUF_VA + 0x34), 0);
    assert_ne!(rd_u32(&uc, CFW_KILLSW_FAULT_VA) & (1 << 13), 0);
    assert_eq!(rd_u32(&uc, CFW_KILLSW_FLAGS_VA) & (1 << 13), 0);
}

#[test]
fn u07_ro_write_fault_and_u08_optional_h2_h9() {
    let p = pack();
    let (mut uc, st) = new_synth_emu(p);

    // U07: AP=6 write-fault trap on CAVE_B, CAVE_A, AF_RO_EXT, and legacy 0x5F13_F000.
    // `str r1, [r0]; bx lr` at HALT_VA + 0x200.
    wr_u32(&mut uc, HALT_VA + 0x200, 0xe580_1000);
    wr_u32(&mut uc, HALT_VA + 0x204, 0xe12f_ff1e);
    for target in [
        AF_CAVE_B_VA,
        AF_CAVE_A_VA,
        AF_RO_EXT_VA,
        AF_RO_EXT_VA + 0x1_0000,
        LEGACY_BAD_RW_VA,
    ] {
        uc.reg_write(RegisterARM::R0, u64::from(target)).unwrap();
        uc.reg_write(RegisterARM::R1, 0x1234).unwrap();
        uc.reg_write(RegisterARM::LR, u64::from(HALT_VA)).unwrap();
        uc.reg_write(RegisterARM::CPSR, 0x1d3).unwrap();
        let res = uc.emu_start(u64::from(HALT_VA + 0x200), u64::from(HALT_VA), 0, 10);
        assert!(res.is_err(), "expected write-fault on {target:#010x}");
    }

    // U08: P21-P23 default-OFF bypass, then b15/b16 ON.
    arm_cfw(&mut uc, CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_DEFAULT);
    let cvcs = SCRATCH_VA + 0x1000;
    let lvc = SCRATCH_VA + 0x2000;
    st.borrow_mut().rets.insert(0x5388_2d00, 1);
    for tramp in [0x5441_0280u32, 0x5441_02a0u32] {
        st.borrow_mut().calls.clear();
        assert_eq!(call_fn(&mut uc, tramp, &[cvcs]), 1);
        assert_eq!(st.borrow().calls[0].va, 0x5388_2d00);
    }
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_02c0, &[lvc, 0, 1, 1]);
    assert_eq!(st.borrow().calls[0].va, VA_LVC_REQ);

    // Enable b15 + b16; init state first, then test H9 single-ACK + abort rollback.
    wr_u32(
        &mut uc,
        CFW_KILLSW_FLAGS_VA,
        CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_DEFAULT | CFW_FLAG_AF_H2 | CFW_FLAG_AF_H9,
    );
    let _ = call_fn(&mut uc, 0x5441_0000, &[0, 0]);
    wr_u8(&mut uc, AF_HOOK_STATE_VA + 1, 1); // l1_unlocked = 1
    wr_u8(&mut uc, AF_HOOK_STATE_VA + 4, 26); // active_sm = 26 (CAF)
    wr_u8(&mut uc, AF_HOOK_STATE_VA + 13, 1); // h9_s2_held = 1
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_02c0, &[lvc, 0, 1, 1]);
    assert_eq!(st.borrow().calls.len(), 1);
    assert_eq!(st.borrow().calls[0].va, VA_LVC_ACK);
    assert_eq!(&st.borrow().calls[0].args[..3], &[lvc, 1, 0]);
    // Abort rollback via gr4_h9_poll_abort (flags = 0 -> kH9PollS2Held cleared).
    let poll_va = p.symbol_va("gr4_h9_poll_abort").unwrap() | 1;
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, poll_va, &[AF_HOOK_STATE_VA, lvc, 0, 200]);
    assert!(st
        .borrow()
        .calls
        .iter()
        .any(|c| c.va == VA_LVC_REQ && c.args[..4] == [lvc, 1, 0, 1]));
}

#[test]
fn cross_pillar_abi_and_fence_disjointness() {
    use gr_fw::targets::ricoh_gr4_cfw::FORBIDDEN_RTOS_VA_RANGES;
    use gr_fw_hooks::targets::{
        ricoh_gr4_cfw_af::{GR4_CFW_AF_REGIONS, GR4_LINUX_IPC_MAGIC, GR4_LINUX_IPC_MAGIC_VA},
        ricoh_gr4_cfw_batt as batt, ricoh_gr4_cfw_gate as gate, ricoh_gr4_cfw_ui as ui,
        ricoh_gr4_cfw_wifi as wifi,
    };

    assert_eq!(CFW_BOOT_MAGIC, gate::CFW_BOOT_MAGIC);
    assert_eq!(CFW_KILLSW_MAGIC_VA, gate::CFW_KILLSW_MAGIC_VA);
    assert_eq!(CFW_FLAG_AF_DEFAULT, gate::CFW_FLAG_AF_DEFAULT);
    assert_eq!(GR4_LINUX_IPC_MAGIC, gate::GR4_LINUX_IPC_MAGIC);
    assert_eq!(GR4_LINUX_IPC_MAGIC_VA, gate::GR4_LINUX_IPC_VA);

    let mut ours: Vec<(&str, u32, u32)> = GR4_CFW_AF_HUNKS
        .iter()
        .map(|h| (h.id, h.va, h.va + 4))
        .collect();
    for r in &GR4_CFW_AF_REGIONS {
        ours.push((r.name, r.start, r.end));
    }
    for (name, s, e) in &ours {
        for f in FORBIDDEN_RTOS_VA_RANGES {
            assert!(
                !(*s < f.end_va && f.start_va < *e),
                "{name} ({s:#x}..{e:#x}) overlaps forbidden {} ({:#x}..{:#x})",
                f.name,
                f.start_va,
                f.end_va
            );
        }
        assert!(
            !(*s < wifi::GR4_WIFI_RO_EXT_END_VA && wifi::GR4_WIFI_RO_EXT_VA < *e),
            "{name} overlaps WIFI_RO_EXT"
        );
        assert!(
            !(*s < gate::GR4_WIFI_STATE_END_VA && gate::GR4_WIFI_STATE_VA < *e),
            "{name} overlaps GR4_WIFI_STATE"
        );
    }
    let mut sib_vas = vec![gate::GR4_BOOT_GATE_HUNK.va];
    sib_vas.extend(ui::GR4_UI_HUNKS.iter().map(|h| h.va));
    sib_vas.extend(batt::GR4_BATT_HUNKS.iter().map(|h| h.va));
    sib_vas.extend(wifi::GR4_WIFI_HUNKS.iter().map(|h| h.va));
    for (name, s, e) in &ours {
        for &v in &sib_vas {
            assert!(
                !(*s < v + 4 && v < *e),
                "{name} ({s:#x}..{e:#x}) overlaps sibling hunk {v:#x}"
            );
        }
    }
}

fn find_real_fw_dir() -> Option<PathBuf> {
    let raw = std::env::var("GR_FW_DIR").ok()?;
    let p = PathBuf::from(raw);
    if p.join("unpacked/gr4_full.bin").is_file() {
        Some(p)
    } else if p.join("gr4_full.bin").is_file() {
        Some(p.parent().unwrap_or(&p).to_path_buf())
    } else {
        None
    }
}

#[test]
fn real_v121_u01_to_u07_cold_emulation() {
    let Some(fw_dir) = find_real_fw_dir() else {
        eprintln!("SKIP: GR_FW_DIR unset (real v1.21 gr4_full.bin)");
        return;
    };
    let p = pack();
    let full = fs::read(fw_dir.join("unpacked/gr4_full.bin")).unwrap();
    let rtos_off = GR4_RTOS_CONTAINER_OFFSET as usize;
    let rtos = &full[rtos_off..rtos_off + GR4_RTOS_STOCK_SIZE as usize];

    // 1. Verify all 23 SHA-256 guards, all-zero CAVE_A/B, all-zero killsw LMA, L1 MMU.
    for h in &GR4_CFW_AF_HUNKS {
        let o = h.rtos_offset() as usize;
        let got = hex::encode(Sha256::digest(&rtos[o..o + 4]));
        assert_eq!(got, h.orig_sha256, "{}", h.id);
    }
    assert!(rtos[0x0d50..0x0d50 + AF_CAVE_B_CAP as usize]
        .iter()
        .all(|&b| b == 0));
    assert!(rtos[0x2200..0x2200 + AF_CAVE_A_CAP as usize]
        .iter()
        .all(|&b| b == 0));
    assert!(rtos[0x0140_cdf4..0x0140_ce00].iter().all(|&b| b == 0));
    let mmu = |idx: usize| {
        let o = 0x4000 + idx * 4;
        u32::from_le_bytes([rtos[o], rtos[o + 1], rtos[o + 2], rtos[o + 3]])
    };
    assert_eq!(mmu(0x50a), 0x50a1_4c22);
    assert_eq!(mmu(0x544), 0x5441_c826);
    assert_eq!(mmu(0x58e), 0x58e1_4c26);
    assert_eq!(mmu(0x58f), 0x58f1_4c26);

    // 2. Verify real etc/rc.local transform (standalone & full UI -> BATT -> AF -> WIFI).
    let rc_path = fw_dir.join("gr4_rootfs/etc/rc.local");
    if rc_path.is_file() {
        use gr_fw_hooks::targets::{
            ricoh_gr4_cfw_batt as batt, ricoh_gr4_cfw_ui as ui, ricoh_gr4_cfw_wifi as wifi,
        };
        let rc = fs::read_to_string(&rc_path).unwrap();
        let patched = transform_rc_local_for_af_camd(&rc).unwrap();
        assert_eq!(transform_rc_local_for_af_camd(&patched).unwrap(), patched);

        let ui_rc = ui::transform_rc_local(&rc).unwrap();
        let bt_rc = batt::transform_rc_local(
            ui_rc.as_bytes(),
            batt::BattInitfsOptions::TIER1_AND_TIER2,
            false,
        )
        .unwrap();
        let af_rc = transform_rc_local_for_af_camd(&bt_rc.rc_local).unwrap();
        assert!(
            af_rc.contains("fi\n# gr4-cfw-af:"),
            "AF hook must land after UI's GR4_UI_T2 closing fi"
        );
        let wf_rc = wifi::transform_rc_local(
            af_rc.as_bytes(),
            wifi::WifiInitfsOptions::TIER1_AND_TIER2,
            false,
        )
        .unwrap();
        assert_eq!(transform_rc_local_for_af_camd(&wf_rc).unwrap(), wf_rc);
    }

    // 3. Map literal patched v1.21 A7RTOS (AP=6 R+X) + run literal CRT 0x5300_038C..0x5300_03A8.
    let mut uc = Unicorn::new(Arch::ARM, Mode::ARM).unwrap();
    uc.ctl_set_cpu_model(ArmCpuModel::CORTEX_A7 as i32).unwrap();
    uc.mem_map(u64::from(HALT_VA), 0x1000, Prot::READ | Prot::EXEC)
        .unwrap();
    uc.mem_write(u64::from(HALT_VA), &ARM_NOP).unwrap();
    uc.mem_map(u64::from(IPC_VA), 0x1000, Prot::READ | Prot::WRITE)
        .unwrap();
    uc.mem_map(
        u64::from(GR4_RTOS_LOAD_BASE),
        RTOS_MAP_SIZE,
        Prot::READ | Prot::EXEC,
    )
    .unwrap();
    uc.mem_write(u64::from(GR4_RTOS_LOAD_BASE), rtos).unwrap();
    uc.mem_write(u64::from(AF_CAVE_B_VA), &p.cave_b).unwrap();
    uc.mem_write(u64::from(AF_CAVE_A_VA), &p.cave_a).unwrap();
    uc.mem_write(u64::from(AF_RO_EXT_VA), &p.af_ro_ext).unwrap();
    for h in &GR4_CFW_AF_HUNKS {
        uc.mem_write(u64::from(h.va), &h.new_bl_bytes()).unwrap();
    }
    uc.mem_map(
        u64::from(DATA_BSS_VA),
        DATA_BSS_SIZE,
        Prot::READ | Prot::WRITE,
    )
    .unwrap();
    uc.mem_map(
        u64::from(SCRATCH_VA),
        SCRATCH_SIZE,
        Prot::READ | Prot::WRITE,
    )
    .unwrap();
    uc.mem_map(u64::from(STACK_PAGE_VA), 0x3000, Prot::READ | Prot::WRITE)
        .unwrap();
    uc.mem_map(u64::from(AF_STATE_4K_VA), 0x2000, Prot::READ | Prot::WRITE)
        .unwrap();
    uc.mem_map(
        u64::from(AF_TRK_PIVOT_STK_VA),
        u64::from(AF_TRK_PIVOT_STK_SIZE),
        Prot::READ | Prot::WRITE,
    )
    .unwrap();
    uc.mem_map(u64::from(LEGACY_BAD_RW_VA), 0x1000, Prot::READ)
        .unwrap();

    // Poison kill-switch with stale warm-boot values, run literal CRT .data copy.
    wr_u32(&mut uc, CFW_KILLSW_MAGIC_VA, CFW_BOOT_MAGIC);
    wr_u32(&mut uc, CFW_KILLSW_FLAGS_VA, 0xffff_ffff);
    wr_u32(&mut uc, CFW_KILLSW_FAULT_VA, 0xdead_beef);
    uc.reg_write(RegisterARM::CPSR, 0x1d3).unwrap();
    uc.reg_write(RegisterARM::FPEXC, 0).unwrap();
    uc.emu_start(0x5300_038c, 0x5300_03a8, 0, 1_000_000)
        .unwrap();
    assert_eq!(rd_u32(&uc, CFW_KILLSW_MAGIC_VA), 0);
    assert_eq!(rd_u32(&uc, CFW_KILLSW_FLAGS_VA), 0);
    assert_eq!(rd_u32(&uc, CFW_KILLSW_FAULT_VA), 0);

    // 4. Literal 0x5396_B648 (DistToInvDist) across all 8 stock 0x53DE_6A50 distances
    //    + 0 + 300 + sentinels 0x1FFFFE00 / 0x1FFFFFFE.
    for (dist, want) in [
        (30i32, 33_333u32),
        (100, 10_000),
        (150, 6_667),
        (200, 5_000),
        (250, 4_000),
        (300, 3_333),
        (350, 2_857),
        (500, 2_000),
        (-1, 0),
        (0, 1_000_000),
        (0x1fff_fe00, 0x1fff_fe00),
        (0x1fff_fffe, 0x1fff_fffe),
    ] {
        assert_eq!(
            call_fn(&mut uc, VA_CALC_DIST_TO_INV, &[0, dist as u32]),
            want,
            "dist={dist}"
        );
    }

    // 5. Literal AlcMoveFocus (0x5360_E2E8) / AlcMoveFocus2 (0x5360_E34C) /
    //    AlcMoveFocus3 (0x5360_E3A4) + literal Mutex::Lock (0x5390_85C8) with svc #6!
    type SubmitEntry = (u32, u32, u32, u32);
    let submit_log: Rc<RefCell<Vec<SubmitEntry>>> = Rc::new(RefCell::new(Vec::new()));
    let submit_ret = Rc::new(RefCell::new(0u32));
    {
        let sl = Rc::clone(&submit_log);
        let sr = Rc::clone(&submit_ret);
        uc.add_code_hook(
            u64::from(VA_LFC_SUBMIT),
            u64::from(VA_LFC_SUBMIT),
            move |u, _, _| {
                let sp = u.reg_read(RegisterARM::SP).unwrap() as u32;
                let cmd = u.reg_read(RegisterARM::R2).unwrap() as u32;
                let r3 = u.reg_read(RegisterARM::R3).unwrap() as u32;
                sl.borrow_mut()
                    .push((cmd, r3, rd_u32(u, sp), rd_u32(u, sp + 4)));
                u.reg_write(RegisterARM::R0, u64::from(*sr.borrow()))
                    .unwrap();
                let lr = u.reg_read(RegisterARM::LR).unwrap();
                u.reg_write(RegisterARM::PC, lr).unwrap();
            },
        )
        .unwrap();
    }
    let svc_loc_ret = Rc::new(RefCell::new(0u32));
    let svc_count = Rc::new(RefCell::new(0u32));
    {
        let lr_rc = Rc::clone(&svc_loc_ret);
        let sc = Rc::clone(&svc_count);
        uc.add_intr_hook(move |u, intno| {
            assert_eq!(intno, 2, "unexpected ARM exception {intno}");
            *sc.borrow_mut() += 1;
            let fncd = u.reg_read(RegisterARM::R12).unwrap() as u32;
            match fncd {
                0x8029_0200 => u
                    .reg_write(RegisterARM::R0, u64::from(*lr_rc.borrow()))
                    .unwrap(), // tk_loc_mtx
                0x802b_0200 => {
                    // tk_ref_mtx: write htsk = 0 (unowned) at [r1+4]
                    let r1 = u.reg_read(RegisterARM::R1).unwrap() as u32;
                    wr_u32(u, r1 + 4, 0);
                    u.reg_write(RegisterARM::R0, 0).unwrap();
                }
                0x800d_0000 => u.reg_write(RegisterARM::R0, 25).unwrap(), // tk_get_tid = CafProcess
                _ => u.reg_write(RegisterARM::R0, 0).unwrap(),            // tk_unl_mtx etc.
            }
        })
        .unwrap();
    }
    // Stub WobbleGate (0x5362_69F0) and InvDistToPulse (0x5396_B6EC) return.
    uc.add_code_hook(0x5362_69f0, 0x5362_69f0, |u, _, _| {
        let lr = u.reg_read(RegisterARM::LR).unwrap();
        u.reg_write(RegisterARM::R0, 1).unwrap();
        u.reg_write(RegisterARM::PC, lr).unwrap();
    })
    .unwrap();
    uc.add_code_hook(
        u64::from(VA_CALC_INV_TO_PLS),
        u64::from(VA_CALC_INV_TO_PLS),
        |u, _, _| {
            let lr = u.reg_read(RegisterARM::LR).unwrap();
            u.reg_write(RegisterARM::R0, (-80i32) as u32 as u64)
                .unwrap();
            u.reg_write(RegisterARM::PC, lr).unwrap();
        },
    )
    .unwrap();
    let clock = Rc::new(RefCell::new(500 * CNTPCT_PER_MS));
    let cnt_va = p.symbol_va("gr4_cfw_read_cntpct").unwrap() & !1;
    {
        let ck = Rc::clone(&clock);
        uc.add_code_hook(u64::from(cnt_va), u64::from(cnt_va), move |u, _, _| {
            let v = *ck.borrow();
            let lr = u.reg_read(RegisterARM::LR).unwrap();
            u.reg_write(RegisterARM::R0, v & 0xffff_ffff).unwrap();
            u.reg_write(RegisterARM::R1, v >> 32).unwrap();
            u.reg_write(RegisterARM::PC, lr).unwrap();
        })
        .unwrap();
    }

    arm_cfw(&mut uc, CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_DEFAULT);
    let caf = SCRATCH_VA + 0x1000;
    let alc = SCRATCH_VA + 0x2000;
    let lfc = SCRATCH_VA + 0x3000;
    let temp_obj = SCRATCH_VA + 0x4000;
    let holder = SCRATCH_VA + 0x5000;
    let inner = SCRATCH_VA + 0x6000;
    let calc = SCRATCH_VA + 0x7000;
    wr_u32(&mut uc, caf + 0x4c, alc);
    wr_u32(&mut uc, alc + 0x0c, lfc);
    wr_u32(&mut uc, alc + 0x10, calc);
    wr_u32(&mut uc, alc + 0x14, 2); // owner_id = 2
    wr_u16(&mut uc, alc + 0x18, 0x1234); // sentinel last_steps
    init_lfc(&mut uc, lfc, 2, [-176, -160, -160, 400, 400, 416], 100);
    wr_u32(&mut uc, lfc + 0x5c, temp_obj);
    wr_u32(&mut uc, lfc + 0x6c, calc);
    wr_u32(&mut uc, temp_obj + 0x2c + 4, 9);
    wr_u32(&mut uc, temp_obj + 0x518, holder);
    wr_u32(&mut uc, holder, inner);
    wr_u32(&mut uc, inner + 0x78, 250); // 25.0 C
    wr_u32(&mut uc, STOCK_MTX_MAP_VA, 0x5540_0000);

    // Literal Mutex::Lock E_TMOUT (0xFFCE_0000) -> no assert; active AlcMoveFocus
    // preserves stock pps (2500) so Alc_GetDirDiff stays consistent (stock LFC
    // 0x53953610 natively applies cold cap before [caf+0x6574]), and forwards a4
    // verbatim so [lfc+0x1e8] == [alc+0x18] (zero Alc_GetMovedSteps/PeakReturn drift!).
    *svc_loc_ret.borrow_mut() = 0xffce_0000;
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert!(*svc_count.borrow() > 0);
    *svc_count.borrow_mut() = 0;
    assert_eq!(call_fn(&mut uc, 0x5360_e2e8, &[alc, 2, 400, 2_500, 0]), 1);
    assert_eq!(rd_u16(&uc, alc + 0x18), 400);
    assert_eq!(
        *submit_log.borrow().last().unwrap(),
        (0x8900, 0, 400, 2_500)
    );
    assert_eq!(
        call_fn(&mut uc, 0x5360_e2e8, &[alc, 2, 0x3fff, 2_500, 0]),
        1
    );
    assert_eq!(rd_u16(&uc, alc + 0x18), 0x3fff);
    assert_eq!(
        *submit_log.borrow().last().unwrap(),
        (0x8900, 0, 0x3fff, 2_500)
    );
    // In-bounds AlcMoveFocus -> returns 1, updates [alc+0x18]=20, 0 svc #6!
    assert_eq!(call_fn(&mut uc, 0x5360_e2e8, &[alc, 2, 20, 2_500, 0]), 1);
    assert_eq!(rd_u16(&uc, alc + 0x18), 20);
    assert_eq!(*submit_log.borrow().last().unwrap(), (0x8900, 0, 20, 2_500));
    assert_eq!(*svc_count.borrow(), 0, "hot path must execute 0 svc #6");

    // Literal Mutex::Lock E_OK -> reads 250 dC via literal 0x5378_2520 -> 2500 pps!
    *clock.borrow_mut() += 101 * CNTPCT_PER_MS;
    *svc_loc_ret.borrow_mut() = 0;
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_eq!(rd_u16(&uc, AF_STATE_4K_VA + HDR_CACHED_TEMP_DC), 250);
    *svc_count.borrow_mut() = 0;
    assert_eq!(call_fn(&mut uc, 0x5360_e34c, &[alc, 2, 150, 2_500]), 1);
    assert_eq!(
        *submit_log.borrow().last().unwrap(),
        (0x5908, 0, 150, 2_500)
    );
    assert_eq!(*svc_count.borrow(), 0);
    // Literal AlcMoveFocus2 oversized target (999 > smax=400) CLAMPS to 400 & returns 1!
    assert_eq!(call_fn(&mut uc, 0x5360_e34c, &[alc, 2, 999, 2_500]), 1);
    assert_eq!(
        *submit_log.borrow().last().unwrap(),
        (0x5908, 0, 400, 2_500)
    );
    // Literal AlcMoveFocus3 (dist=-1 -> inv_dist=0 -> tgt=-80) after 5 ms settle.
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]); // anchor idle
    *clock.borrow_mut() += 6 * CNTPCT_PER_MS;
    assert_eq!(
        call_fn(&mut uc, 0x5360_e3a4, &[alc, 2, (-1i32) as u32, 2_500]),
        1
    );
    assert_eq!(*submit_log.borrow().last().unwrap(), (0x5906, 0, 0, 2_500));

    // 6. Literal TrackObjPipeSvc::Dispatch (0x538E_911C): 0x0070_8001 -> 0x0070_8003
    //    sets [self+0x34] = 1, and literal stock 0x538E_8CFC 1->0 enters 0x538E_8D18!
    let tself = SCRATCH_VA + 0x8000;
    let treq = SCRATCH_VA + 0x8100;
    let tmsg = SCRATCH_VA + 0x8200;
    let luma = SCRATCH_VA + 0x10000;
    for i in 0..(64 * 48u32) {
        wr_u8(
            &mut uc,
            luma + i,
            if (i % 64) > 20 && (i % 64) < 40 {
                200
            } else {
                50
            },
        );
    }
    wr_u32(&mut uc, treq, luma);
    wr_u16(&mut uc, treq + 4, 64);
    wr_u16(&mut uc, treq + 6, 48);
    wr_u16(&mut uc, treq + 8, 64);
    wr_u16(&mut uc, treq + 0x18, 30);
    wr_u16(&mut uc, treq + 0x1a, 24);
    let tcb = SCRATCH_VA + 0x8280;
    let tvtbl = SCRATCH_VA + 0x82a0;
    uc.mem_write(u64::from(HALT_VA + 0x10), &ARM_BX_LR).unwrap();
    wr_u32(&mut uc, tcb, tvtbl);
    wr_u32(&mut uc, tvtbl + 8, HALT_VA + 0x10);
    wr_u32(&mut uc, tmsg + 4, tcb);
    wr_u32(&mut uc, tmsg + 8, treq);
    wr_u32(&mut uc, tmsg + 12, 0x0070_8001); // START
    let _ = call_fn(&mut uc, 0x538e_911c, &[tself, tmsg]);
    assert_eq!(rd_u32(&uc, tself + 0x34), 5);
    assert_eq!(uc.reg_read(RegisterARM::R1).unwrap(), 0x0400_0001);
    wr_u32(&mut uc, tmsg + 12, 0x0070_8003); // TRACK (frame 0 via P19!)
    let _ = call_fn(&mut uc, 0x538e_911c, &[tself, tmsg]);
    assert_eq!(rd_u32(&uc, tself + 0x34), 1);
    assert_eq!(uc.reg_read(RegisterARM::R1).unwrap(), 0x0400_0003);
    // Step literal 0x538E_8CFC..0x538E_8D18 (7 insns): 1 -> 0 falls into template init!
    uc.reg_write(RegisterARM::R6, u64::from(tself)).unwrap();
    uc.reg_write(RegisterARM::CPSR, 0x1d3).unwrap();
    uc.emu_start(0x538e_8cfc, 0x538e_8d18, 0, 7).unwrap();
    assert_eq!(uc.reg_read(RegisterARM::PC).unwrap(), 0x538e_8d18);
    assert_eq!(rd_u32(&uc, tself + 0x34), 0);

    // 6b. P1.1: Literal OtherafProcess loop (0x5363_3FC0..0x5363_3F8C) on P11
    //     |tgt - cur| <= 1 skip returns 0, skips EventFlag::Wait(0x10, TMO_FEVR)
    //     at 0x5363_4014, and sets [oaf+0x45] = 1!
    uc.add_code_hook(
        u64::from(VA_SNAP_DIST),
        u64::from(VA_SNAP_DIST),
        |u, _, _| {
            let lr = u.reg_read(RegisterARM::LR).unwrap();
            u.reg_write(RegisterARM::R0, 200).unwrap();
            u.reg_write(RegisterARM::PC, lr).unwrap();
        },
    )
    .unwrap();
    uc.add_code_hook(
        u64::from(VA_AF_NOTIFY),
        u64::from(VA_AF_NOTIFY),
        |u, _, _| {
            let lr = u.reg_read(RegisterARM::LR).unwrap();
            u.reg_write(RegisterARM::PC, lr).unwrap();
        },
    )
    .unwrap();
    uc.add_code_hook(u64::from(VA_LFC_CTRL), u64::from(VA_LFC_CTRL), |u, _, _| {
        let lr = u.reg_read(RegisterARM::LR).unwrap();
        u.reg_write(RegisterARM::R0, 0).unwrap();
        u.reg_write(RegisterARM::PC, lr).unwrap();
    })
    .unwrap();
    uc.add_code_hook(0x5363_4004, 0x5363_4014, |_, addr, _| {
        panic!("P11 snap-skip entered EventFlag::Wait(0x10, TMO_FEVR) at {addr:#010x}");
    })
    .unwrap();
    let oaf = SCRATCH_VA + 0x9000;
    let oaf_fp = STACK_TOP_VA - 0x10;
    wr_u32(&mut uc, oaf + 0x48, SCRATCH_VA + 0x9200);
    wr_u32(&mut uc, oaf + 0x4c, alc);
    wr_u8(&mut uc, oaf + 0x44, 0);
    wr_u8(&mut uc, oaf + 0x45, 0);
    wr_u32(&mut uc, alc + 0x14, 0); // unowned so literal 0x5360_E2C0 acquires 4
    wr_u32(&mut uc, lfc + 0xb8, (-79i32) as u32); // InvDistToPulse stub returns -80 (|delta|=1)
    wr_u8(&mut uc, lfc + 0xcc, 0);
    wr_u32(&mut uc, oaf_fp - 44, 1); // only snap event bit 0x1 set
    uc.reg_write(RegisterARM::R4, u64::from(oaf)).unwrap();
    uc.reg_write(RegisterARM::R11, u64::from(oaf_fp)).unwrap();
    uc.reg_write(RegisterARM::SP, u64::from(oaf_fp - 0x40))
        .unwrap();
    uc.reg_write(RegisterARM::CPSR, 0x1d3).unwrap();
    uc.emu_start(0x5363_3fc0, 0x5363_3f8c, 0, 100_000).unwrap();
    assert_eq!(uc.reg_read(RegisterARM::PC).unwrap(), 0x5363_3f8c);
    assert_eq!(rd_u8(&uc, oaf + 0x45), 1);
    assert_eq!(rd_u8(&uc, oaf + 0xa4), 2);
    assert_eq!(
        rd_u32(&uc, alc + 0x14),
        0,
        "owner 4 released by FinishNotify"
    );

    // 7. Literal stage_b_cave @ HIL_RO_EXT (0x5441_6000) is disjoint & zeroed in AF_RO_EXT.
    let hil_off = (AF_HIL_RO_VA - AF_RO_EXT_VA) as usize;
    assert!(p.af_ro_ext[hil_off..hil_off + 0x1000]
        .iter()
        .all(|&b| b == 0));
    assert_eq!(
        gr_fw_hil_ricoh_gr4::manifest::GR4_V121_HIL_RO_EXT_VA,
        AF_HIL_RO_VA
    );
    assert_eq!(AF_STAGE_4K_VA, 0x58fe_1000);

    // 8. U07: Literal GR4_boot.bin 0x50B0_0CDC..0x50B0_0D10 computes 41,472 sectors
    //    for grown RTOS size 0x0144_0000 (and contains no hardcoded 0x0140_CE00).
    let boot_path = fw_dir.join("unpacked/GR4_boot.bin");
    if Path::new(&boot_path).is_file() {
        let boot = fs::read(&boot_path).unwrap();
        assert!(!boot
            .windows(4)
            .any(|w| w == GR4_RTOS_STOCK_SIZE.to_le_bytes()));
        uc.mem_map(0x50b0_0000, 0x10_000, Prot::READ | Prot::EXEC)
            .unwrap();
        uc.mem_write(0x50b0_0000, &boot).unwrap();
        let ptab = SCRATCH_VA + 0x20000;
        wr_u32(&mut uc, ptab + 0x878, 0x5300_0000); // dst
        wr_u32(&mut uc, ptab + 0x880, 0x1000); // lba
        wr_u32(&mut uc, ptab + 0x884, 0x0144_0000); // grown RTOS bytes
        wr_u32(&mut uc, ptab + 0x888, 0); // nsec = 0 -> compute ceil(size/512)
        uc.reg_write(RegisterARM::R3, 0).unwrap();
        uc.reg_write(RegisterARM::R6, u64::from(ptab)).unwrap();
        uc.reg_write(RegisterARM::SP, u64::from(STACK_TOP_VA - 0x40))
            .unwrap();
        uc.reg_write(RegisterARM::CPSR, 0x1d3).unwrap();
        uc.emu_start(0x50b0_0cdc, 0x50b0_0d10, 0, 32).unwrap();
        assert_eq!(uc.reg_read(RegisterARM::R0).unwrap(), 0x1000);
        assert_eq!(uc.reg_read(RegisterARM::R1).unwrap(), 41_472);
        assert_eq!(uc.reg_read(RegisterARM::R2).unwrap(), 0x5300_0000);
    }
}

/// R4: Exact Core 3 IPC watchdog boundary (`199,999` fresh, `200,000` expired,
/// `200,001` expired), `u32::MAX` wraparound, and consumption-time freshness
/// enforcement under `h11_poll_lock` contention across P04, P06, and P19.
#[test]
fn u09_r4_watchdog_exact_boundary_wrap_and_contention() {
    let p = pack();
    let (mut uc, st) = new_synth_emu(p);
    arm_cfw(&mut uc, CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_DEFAULT);

    let caf = SCRATCH_VA + 0x1000;
    let alc = SCRATCH_VA + 0xa000;
    let lfc = SCRATCH_VA + 0xa100;
    init_lfc(&mut uc, lfc, 2, [-176, -160, -160, 400, 400, 416], 100);
    wr_u32(&mut uc, alc + 0x0c, lfc);
    wr_u32(&mut uc, caf + 0x4c, alc);

    // Trigger lazy init via P08 at base timestamp 10_000_000.
    st.borrow_mut().cntpct = 10_000_000;
    wr_u32(&mut uc, AF_STATE_4K_VA + HDR_H11_FRAME_ID, 20);
    wr_u32(&mut uc, IPC_VA + 0x180, 1);
    write_h11_rx(&mut uc, 2, 20, 1, false);
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_ne!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0
    );
    let drops0 = rd_u32(&uc, AF_STATE_4K_VA + HDR_TIER_B_DROPS);

    // Exact delta == 199,999 -> STILL FRESH!
    st.borrow_mut().cntpct = 10_000_000 + 199_999;
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_ne!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0,
        "delta=199,999 must stay fresh"
    );
    assert_eq!(rd_u32(&uc, AF_STATE_4K_VA + HDR_TIER_B_DROPS), drops0);

    // Exact delta == 200,000 -> EXPIRED (bit cleared, drop_count += 1, stage flags=0)!
    st.borrow_mut().cntpct = 10_000_000 + 200_000;
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_eq!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0,
        "delta=200,000 must expire"
    );
    assert_eq!(rd_u32(&uc, AF_STATE_4K_VA + HDR_TIER_B_DROPS), drops0 + 1);
    assert_eq!(rd_u32(&uc, STAGE_CORE3_VA + 12), 0); // StageHdr.flags cleared

    // Re-arm and test delta == 200,001 -> EXPIRED.
    st.borrow_mut().cntpct = 20_000_000;
    wr_u32(&mut uc, IPC_VA + 0x180, 2);
    write_h11_rx(&mut uc, 4, 20, 1, false);
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_ne!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0
    );
    st.borrow_mut().cntpct = 20_000_000 + 200_001;
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_eq!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0
    );
    assert_eq!(rd_u32(&uc, AF_STATE_4K_VA + HDR_TIER_B_DROPS), drops0 + 2);

    // Wraparound across u32::MAX (0x0000_0000_FFFF_FFF0 -> 0x0000_0001_0003_0D2F / 0x0000_0001_0003_0D30).
    let wrap_base: u64 = 0x0000_0000_ffff_fff0;
    st.borrow_mut().cntpct = wrap_base;
    wr_u32(&mut uc, IPC_VA + 0x180, 3);
    write_h11_rx(&mut uc, 6, 20, 1, false);
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_ne!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0
    );
    st.borrow_mut().cntpct = wrap_base + 199_999;
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_ne!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0,
        "wraparound delta=199,999 must stay fresh"
    );
    st.borrow_mut().cntpct = wrap_base + 200_000;
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_eq!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0,
        "wraparound delta=200,000 must expire"
    );
    assert_eq!(rd_u32(&uc, AF_STATE_4K_VA + HDR_TIER_B_DROPS), drops0 + 3);

    // Lock-contention consumption test: re-arm at wrap_base + 500_000, then hold
    // h11_poll_lock (AF_EXT_STATE_VA = 1) and advance by exact 200,000 ticks!
    // Even though poll_h11_tier_b returns early (leaving HDR_FL_TIER_B_FRESH=1),
    // P04 and P06 MUST treat the prior as stale at consumption time!
    let cont_base = wrap_base + 500_000;
    st.borrow_mut().cntpct = cont_base;
    wr_u32(&mut uc, IPC_VA + 0x180, 4);
    write_h11_rx(&mut uc, 8, 20, 1, false);
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_ne!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0
    );
    // Stage a bimodal far-jump SAD49 (bottom_count=2, min_idx=5) which P04 rejects
    // ONLY when `has_prior` is true (kHdrTrackingActive == 0).
    let stage_sad49_va = AF_STAGE_4K_VA;
    let stage_frame_va = AF_STAGE_4K_VA + 0x100;
    wr_u32(&mut uc, stage_sad49_va, 2); // seq=2
    wr_u32(&mut uc, stage_sad49_va + 4, 1); // count=1
    wr_u32(&mut uc, stage_sad49_va + 12, 1); // flags=1
    wr_u8(&mut uc, stage_sad49_va + 16 + 216, 5); // min_idx < 10
    wr_u8(&mut uc, stage_sad49_va + 16 + 217, 2); // bottom_count >= 2
    wr_u8(&mut uc, stage_sad49_va + 16 + 218, 0); // repetition = 0
    wr_u8(&mut uc, stage_sad49_va + 16 + 219, 0); // fake_bottom = 0
    wr_u16(&mut uc, AF_HOOK_STATE_VA + 20, 0x0010); // Gr4HookState.core3_tile_mask

    let next_st = SCRATCH_VA + 0x100;
    wr_u16(&mut uc, next_st, 4);
    wr_u8(&mut uc, AF_EXT_STATE_VA, 1); // hold h11_poll_lock!

    // At delta == 199,999 under lock contention: prior is STILL FRESH ->
    // P06 uses core3_tile_mask 0x0010, and P04 passes when repetition==0 && fake_bottom==0
    // (preserving indoor PDAF pre-slew!).
    st.borrow_mut().cntpct = cont_base + 199_999;
    st.borrow_mut().rets.insert(0x5362_2bc0, 1); // stock_CafProcess_ZafPreSlew returns 1 if called
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(&mut uc, 0x5441_0060, &[caf]),
        1,
        "P04 must preserve non-ambiguous indoor PDAF (repetition=0, fake_bottom=0)"
    );
    let _ = call_fn(&mut uc, 0x5441_00a0, &[caf, 0, next_st]); // P06
    assert_eq!(
        rd_u16(&uc, stage_frame_va + 16 + 36),
        0x0010,
        "P06 must keep core3_tile_mask while fresh"
    );

    // At delta == 200,000 under lock contention: P08 cannot clear HDR_FL_TIER_B_FRESH,
    // yet P06 MUST reject the stale prior at consumption time (fallback to kAllTilesMask = 0x01ff)!
    st.borrow_mut().cntpct = cont_base + 200_000;
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]); // P08 sees lock contended
    assert_ne!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0,
        "confirm lock contention prevented poll from clearing bit"
    );
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_00a0, &[caf, 0, next_st]); // P06
    assert_eq!(
        rd_u16(&uc, stage_frame_va + 16 + 36),
        0x01ff,
        "P06 must fall back to kAllTilesMask at 200,000 even under lock contention"
    );
    // Release lock and verify P08 now clears HDR_FL_TIER_B_FRESH cleanly.
    wr_u8(&mut uc, AF_EXT_STATE_VA, 0);
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    assert_eq!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_TIER_B_FRESH,
        0
    );
}

/// R3: Thermal hot (`>= 420 dC`) unconditionally clamps P12/P13/P14/P17 speed to
/// `<= 1,200 pps` (NEVER `2,500 pps`, completely decoupled from `kHdrPreS1InFlight`),
/// inhibits P09 wobble, clears `SnapTgtCache` in P11 on hot/unarmed transitions,
/// preserves immediate P15 `AlcStopFocus` & P16 mode-0 coil release, enforces
/// cooling hysteresis (`410 dC` stays hot, `400 dC` releases), and falls back to
/// `1,500 pps` cold/derated cap on stale temperature.
#[test]
fn u10_r3_thermal_hot_hysteresis_and_stale_across_opcodes() {
    let p = pack();
    let (mut uc, st) = new_synth_emu(p);
    arm_cfw(&mut uc, CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_DEFAULT);

    let caf = SCRATCH_VA + 0x1000;
    let oaf = SCRATCH_VA + 0x9800;
    let alc = SCRATCH_VA + 0xa000;
    let lfc = SCRATCH_VA + 0xa100;
    let temp_obj = SCRATCH_VA + 0xb000;
    let holder = SCRATCH_VA + 0xb600;
    let inner = SCRATCH_VA + 0xb700;
    let calc = SCRATCH_VA + 0xb800;
    let mtx_map = SCRATCH_VA + 0xb900;

    // Exact Astra R3 repro LFC geometry: idx=2, stops [-176,-160,-160,400,400,416], cur=200.
    init_lfc(&mut uc, lfc, 2, [-176, -160, -160, 400, 400, 416], 200);
    wr_u32(&mut uc, lfc + 0x5c, temp_obj);
    wr_u32(&mut uc, lfc + 0x6c, calc);
    wr_u32(&mut uc, temp_obj + 0x2c + 4, 7); // valid T-Kernel mtxid
    wr_u32(&mut uc, temp_obj + 0x518, holder);
    wr_u32(&mut uc, holder, inner);
    wr_u32(&mut uc, 0x553a_1cc8, mtx_map);
    wr_u32(&mut uc, alc + 0x0c, lfc);
    wr_u32(&mut uc, alc + 0x10, calc);
    wr_u32(&mut uc, caf + 0x4c, alc);
    wr_u32(&mut uc, oaf + 0x4c, alc);

    let refresh_temp = |uc: &mut Unicorn<'_, ()>, temp_dc: i32| {
        let mut b = st.borrow_mut();
        b.cntpct += 101 * CNTPCT_PER_MS;
        b.rets.insert(VA_MTX_IS_OWNER, 0);
        b.rets.insert(VA_MTX_LOCK, 1);
        b.rets.insert(VA_TEMP_READ, temp_dc as u32);
        b.calls.clear();
        drop(b);
        let _ = call_fn(uc, 0x5441_00e0, &[caf]); // P08
    };

    // 1. Latch hot at 420 dC (kHdrPreS1InFlight == 0!).
    refresh_temp(&mut uc, 420);
    assert_ne!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_THERMAL_LATCHED,
        0
    );
    assert_eq!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & (1 << 10),
        0,
        "pre-S1 bit 10 must be 0"
    );

    // 2. P13 (0x5908) exact Astra repro: cur=200, target=250, req=2,500 pps -> clamped to 1,200 pps!
    st.borrow_mut().calls.clear();
    st.borrow_mut().rets.insert(VA_LFC_SUBMIT, 0);
    assert_eq!(
        call_fn(&mut uc, 0x5441_0180, &[lfc, 0, 0x5908, 0, 250, 2_500]),
        0
    );
    assert_eq!(st.borrow().calls[0].va, VA_LFC_SUBMIT);
    assert_eq!(
        st.borrow().calls[0].args[5],
        1_200,
        "P13 must NEVER submit 2,500 pps while hot"
    );

    // 3. P12 (0x8900) relative move at 2,500 pps -> clamped to 1,200 pps; safe 600 pps passes through.
    st.borrow_mut().cntpct += 10 * CNTPCT_PER_MS;
    wr_u8(&mut uc, lfc + 0xcc, 0); // idle
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 0, 10, 2_500]),
        0
    );
    assert_eq!(st.borrow().calls[0].args[5], 1_200);
    st.borrow_mut().cntpct += 10 * CNTPCT_PER_MS;
    wr_u8(&mut uc, lfc + 0xcc, 0);
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 0, 10, 600]),
        0
    );
    assert_eq!(
        st.borrow().calls[0].args[5],
        600,
        "safe low-speed stock move/retract must pass through"
    );

    // 4. P14 (0x5906) inv_dist move at 2,500 pps -> clamped to 1,200 pps!
    st.borrow_mut().cntpct += 10 * CNTPCT_PER_MS;
    wr_u8(&mut uc, lfc + 0xcc, 0);
    st.borrow_mut().rets.insert(0x5396_afdc, 0); // GetModeFlag
    st.borrow_mut().rets.insert(0x5396_b6ec, 220); // InvDistToPulse -> 220 (same dir=0)
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(&mut uc, 0x5441_01a0, &[lfc, 0, 0x5906, 0, 500, 2_500]),
        0
    );
    let submit_call = st
        .borrow()
        .calls
        .iter()
        .find(|c| c.va == VA_LFC_SUBMIT)
        .cloned()
        .unwrap();
    assert_eq!(submit_call.args[5], 1_200);

    // 5. P17 (0x8916) speed change at 2,500 pps -> clamped to 1,200 pps!
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_0200, &[lfc, 0x8916, 0, 0, 2_500]);
    assert_eq!(st.borrow().calls[0].args[4], 1_200);

    // 6. P09 ALWAYS passes through to stock WobbleStep while hot (never returns
    //    0 early -> zero EventFlag::Wait(0x02, TMO_FEVR) deadlock or power-off
    //    barrel retract wedge!); thermal safety is enforced via P12/P17 <= 1,200 pps.
    st.borrow_mut().rets.insert(0x5361_f6c8, 1);
    st.borrow_mut().calls.clear();
    assert_eq!(call_fn(&mut uc, 0x5441_0100, &[caf, 1]), 1);
    assert!(st.borrow().calls.iter().any(|c| c.va == 0x5361_f6c8));

    // 7. P15 AlcStopFocus and P16 mode-0 execute immediately while hot; P16
    //    preserves valid WobbleObj mode=4 (coil hold phase) and only forces
    //    mode=0 on invalid mode > 4 or speculative pre-S1.
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_01c0, &[lfc, 0x8010, 0, 0, 0]);
    assert_eq!(st.borrow().calls[0].va, VA_LFC_CTRL);
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_01e0, &[lfc, 0x5928, 0, 0, 0]);
    assert_eq!(st.borrow().calls[0].va, VA_LFC_CTRL);
    assert_eq!(st.borrow().calls[0].args[2], 0);
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_01e0, &[lfc, 0x5928, 4, 0, 0]);
    assert_eq!(st.borrow().calls[0].args[2], 4);
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_01e0, &[lfc, 0x5928, 5, 0, 0]);
    assert_eq!(st.borrow().calls[0].args[2], 0);

    // 8. P11 clears stale SnapTgtCache on hot transition AND on unarmed transition!
    let snap_valid_va = AF_STAGE_4K_VA + 0x6c0 + 16 + 12; // kStageSnapCacheVa + StageHdr + valid
    wr_u32(&mut uc, snap_valid_va, 1);
    let _ = call_fn(&mut uc, 0x5441_0140, &[oaf]); // P11 while hot
    assert_eq!(
        rd_u32(&uc, snap_valid_va),
        0,
        "P11 must clear snap cache when hot"
    );
    let p11_va = p.symbol_va("gr4_cfw_p11_snap").unwrap() | 1;
    let saved_ks = rd_u32(&uc, CFW_KILLSW_FLAGS_VA);
    wr_u32(&mut uc, snap_valid_va, 1);
    wr_u32(&mut uc, CFW_KILLSW_FLAGS_VA, saved_ks & !(1 << 10)); // disarm P11
    let _ = call_fn(&mut uc, p11_va, &[oaf]);
    assert_eq!(
        rd_u32(&uc, snap_valid_va),
        0,
        "P11 must clear snap cache when unarmed"
    );
    wr_u32(&mut uc, CFW_KILLSW_FLAGS_VA, saved_ks);

    // 8b. Fresh cached_temp_dc == 420 dC WITHOUT kHdrThermalLatched bit STILL clamps to 1,200 pps!
    let saved_hdr_fl = rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS);
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        saved_hdr_fl & !HDR_FL_THERMAL_LATCHED,
    );
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_0200, &[lfc, 0x8916, 0, 0, 2_500]);
    assert_eq!(
        st.borrow().calls[0].args[4],
        1_200,
        "fresh >= 420 dC must clamp even unlatched"
    );
    wr_u32(&mut uc, AF_STATE_4K_VA + HDR_FLAGS, saved_hdr_fl);

    // 9. Cooling hysteresis: 410 dC stays latched (1,200 pps); 400 dC releases (2,500 pps)!
    refresh_temp(&mut uc, 410);
    assert_ne!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_THERMAL_LATCHED,
        0,
        "410 dC must stay latched under 2.0 C hysteresis"
    );
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_0200, &[lfc, 0x8916, 0, 0, 2_500]);
    assert_eq!(st.borrow().calls[0].args[4], 1_200);

    refresh_temp(&mut uc, 400);
    assert_eq!(
        rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS) & HDR_FL_THERMAL_LATCHED,
        0,
        "400 dC must release thermal latch"
    );
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_0200, &[lfc, 0x8916, 0, 0, 2_500]);
    assert_eq!(st.borrow().calls[0].args[4], 2_500);

    // 10. Stale temperature (> 1.0 s) after cooling: active P17 preserves stock
    //     2,500 pps (GetDirDiff parity), while speculative pre-S1 clamps to 1,500 pps.
    st.borrow_mut().cntpct += 1_001 * CNTPCT_PER_MS;
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_0200, &[lfc, 0x8916, 0, 0, 2_500]);
    assert_eq!(st.borrow().calls[0].args[4], 2_500);
    let fl_u10 = rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS);
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        fl_u10 | HDR_FL_PRE_S1_IN_FLIGHT,
    );
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_0200, &[lfc, 0x8916, 0, 0, 2_500]);
    assert_eq!(st.borrow().calls[0].args[4], 1_500);
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        fl_u10 & !HDR_FL_PRE_S1_IN_FLIGHT,
    );
}

#[test]
fn u11_v43_eight_real_silicon_af_fixes() {
    let p = pack();
    let (mut uc, st) = new_synth_emu(p);
    arm_cfw(&mut uc, CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_DEFAULT);

    let caf = SCRATCH_VA + 0x1000;
    let alc = SCRATCH_VA + 0x20000;
    let lfc = SCRATCH_VA + 0x21000;
    let ns_va = SCRATCH_VA + 0x22000;
    let fv_h0 = SCRATCH_VA + 0x23000;
    let fv_v0 = SCRATCH_VA + 0x23400;
    let fv_y0 = SCRATCH_VA + 0x23800;
    let fv_h1 = SCRATCH_VA + 0x23c00;
    let fv_v1 = SCRATCH_VA + 0x24000;
    let fv_y1 = SCRATCH_VA + 0x24400;
    wr_u32(&mut uc, caf + 0x4c, alc);
    wr_u32(&mut uc, alc + 0x0c, lfc);
    wr_u32(&mut uc, alc + 0x14, 2);
    init_lfc(&mut uc, lfc, 2, [-176, -160, -160, 400, 400, 416], 80);
    st.borrow_mut().rets.insert(VA_LFC_SUBMIT, 0);
    st.borrow_mut().rets.insert(0x5362_2bc0, 1); // ZafPreSlew returns 1 (success)
    st.borrow_mut().rets.insert(0x5363_4228, 1); // stock ZafContrast passes
    st.borrow_mut().rets.insert(0x5361_f6c8, 1); // stock WobbleStep returns 1

    // -------------------------------------------------------------------------
    // Fix #1a (P0 ABI fix): P12 (0x8900) NEVER rejects stock 0x3fff scan sweeps
    // AND forwards `a4 = 0x3fff` verbatim (preserving [alc+0x18] == [lfc+0x1e8]
    // for Alc_GetMovedSteps & PeakReturn; stock LFC 0x53957858 clamps travel).
    // -------------------------------------------------------------------------
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 0, 0x3fff, 2_500]),
        0
    );
    assert_eq!(
        st.borrow().calls.last().unwrap().args[4],
        0x3fff,
        "active P12 must forward 0x3fff verbatim so [alc+0x18]==[lfc+0x1e8]"
    );
    // Already at soft stop (cur == smin == -160, dir == 1): still submits 0x3fff!
    wr_u32(&mut uc, lfc + 0xb8, (-160i32) as u32);
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 1, 0x3fff, 2_500]),
        0
    );
    assert_eq!(st.borrow().calls.last().unwrap().args[4], 0x3fff);
    assert_eq!(st.borrow().calls.last().unwrap().va, VA_LFC_SUBMIT);

    // R2 Fix #1c: active P12/P13 NEVER returns 1 on slow/quiet 0x3fff sweep,
    // high duty, far-dir P13 steps+ov > 692, or out-of-tolerance LFC bounds!
    wr_u32(&mut uc, lfc + 0xb8, 100);
    wr_u16(&mut uc, AF_STATE_4K_VA + HDR_DUTY_USED_MS, 1_950);
    st.borrow_mut().calls.clear();
    // Slow 500 pps 0x3fff sweep (drive_ms > MAX_SINGLE_SLEW_MS) & quiet 120 pps sweep:
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 0, 0x3fff, 500]),
        0
    );
    assert_eq!(st.borrow().calls.last().unwrap().va, VA_LFC_SUBMIT);
    wr_u8(&mut uc, lfc + 0x371, 1); // quiet mode (120 pps)
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 0, 0x3fff, 2_500]),
        0
    );
    assert_eq!(st.borrow().calls.last().unwrap().args[5], 120);
    wr_u8(&mut uc, lfc + 0x371, 0);
    // P13 far-dir target -256 with ov=40 (steps+ov=696 > 692, tgt-ov=-296 < hmin=-276)
    // clamps cleanly to tgt=-236 (steps=636, steps+ov=676 <= 692, tgt-ov=-276 == hmin)
    // and submits (returns 0, never rejects MoveFocusAbs)!
    init_lfc(&mut uc, lfc, 2, [-276, -256, -256, 400, 400, 416], 400);
    wr_u16(&mut uc, lfc + 0x188, 40);
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(
            &mut uc,
            0x5441_0180,
            &[lfc, 0, 0x5908, 0, (-256i32) as u32, 2_500]
        ),
        0
    );
    assert_eq!(
        st.borrow().calls.last().unwrap().args[4] as i32,
        -236,
        "P13 far-dir must clamp to hmin+ov (-236) so steps+ov <= 692 instead of rejecting"
    );
    // Restore standard LFC bounds for remaining tests.
    init_lfc(&mut uc, lfc, 2, [-176, -160, -160, 400, 400, 416], 80);

    // -------------------------------------------------------------------------
    // Fix #1b: Rule 3 reversal-settle NEVER returns 1 to active P12/P13 moves:
    // - Reversal arriving >= 5 ms after prior move's estimated completion incurs 0 wait.
    // - Reversal arriving 1 ms after idle waits remaining 4 ms via CNTPCT and submits!
    // -------------------------------------------------------------------------
    wr_u32(&mut uc, lfc + 0xb8, 100);
    st.borrow_mut().cntpct += 5_000 * CNTPCT_PER_MS; // clear duty
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 0, 15, 1_500]),
        0
    ); // ~10 ms drive
       // Wait 200 ms (well past 10 ms + 5 ms settle), then reverse with live clock ticking!
    {
        let mut b = st.borrow_mut();
        b.cntpct += 200 * CNTPCT_PER_MS;
        b.cntpct_step_per_read = CNTPCT_PER_MS / 2; // 0.5 ms per read
        b.cntpct_reads = 0;
        b.calls.clear();
    }
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 1, 15, 1_500]),
        0
    );
    assert!(
        st.borrow().cntpct_reads <= 2,
        "reversal long after prior move finished must incur 0 settle spin (reads={})",
        st.borrow().cntpct_reads
    );
    // Now simulate prior move JUST became idle 1 ms ago -> Rule 3 MUST settle-wait to >= 5 ms and submit!
    let t_idle = st.borrow().cntpct;
    wr_u64(&mut uc, AF_STATE_4K_VA + HDR_REV_IDLE_CNTPCT, t_idle);
    let fl_rev = rd_u32(&uc, AF_STATE_4K_VA + HDR_FLAGS);
    wr_u32(
        &mut uc,
        AF_STATE_4K_VA + HDR_FLAGS,
        (fl_rev | (1 << 9)) & !(1 << 13), // anchored, not busy
    );
    {
        let mut b = st.borrow_mut();
        b.cntpct = t_idle + CNTPCT_PER_MS; // 1 ms elapsed (< 5 ms)
        b.cntpct_step_per_read = CNTPCT_PER_MS; // 1 ms per CNTPCT read
        b.cntpct_reads = 0;
        b.calls.clear();
    }
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 0, 15, 1_500]),
        0
    );
    assert!(
        st.borrow().cntpct >= t_idle + 5 * CNTPCT_PER_MS,
        "Rule 3 must settle-wait to >= 5 ms before submitting"
    );
    assert_eq!(st.borrow().calls.last().unwrap().va, VA_LFC_SUBMIT);
    st.borrow_mut().cntpct_step_per_read = 0;

    // -------------------------------------------------------------------------
    // Fix #2a: P06 reads REAL m_ardwContrastDataH/V/Y pointer tables (NOT [caf+0x1620]!),
    // handles NULL pointers safely, applies 0 forced overshoot ticks, and fires
    // stock CafStopScan (0x5361a368) on 3-sample monotonic wrong-direction FV drop >= 25 pls!
    // -------------------------------------------------------------------------
    wr_u32(&mut uc, STAGE_DIAG_VA + 4, 0); // cdaf_fv_hi_hint = 0 (REAL production path!)
    wr_u32(&mut uc, STAGE_DIAG_VA + 0x0c, 0); // cdaf_sd_hint = 0 (adaptive)
    let _ = call_fn(&mut uc, 0x5441_0080, &[caf]); // P05 reset
                                                   // First verify NULL CDAF pointer table causes zero data abort.
    wr_u32(&mut uc, caf + 0x85a0, 1);
    wr_u32(&mut uc, caf + 0x1620, (-2i32) as u32);
    st.borrow_mut().scan_next_state = Some(4);
    let _ = call_fn(&mut uc, 0x5441_00a0, &[caf, 0x550b_695d, ns_va]);
    assert_eq!(rd_u16(&uc, ns_va), 4);

    // Wire 2 active areas: area 0 weak (V=200), area 1 strong indoor edge (H=2000 -> drops).
    wr_u16(&mut uc, caf + 0x15e0, 2);
    wr_u32(&mut uc, caf + 0x1620, (-2i32) as u32); // scanning (-2), NOT contrast!
    wr_u32(&mut uc, caf + 0x42e0, fv_h0);
    wr_u32(&mut uc, caf + 0x4358, fv_v0);
    wr_u32(&mut uc, caf + 0x43d0, fv_y0);
    wr_u32(&mut uc, caf + 0x42e4, fv_h1);
    wr_u32(&mut uc, caf + 0x435c, fv_v1);
    wr_u32(&mut uc, caf + 0x43d4, fv_y1);
    let _ = call_fn(&mut uc, 0x5441_0080, &[caf]); // P05 reset
    wr_u8(&mut uc, caf + 0x85bc, 0); // no caf stop state
    wr_u8(&mut uc, caf + 0x85d1, 0); // scan move in flight
    wr_u8(&mut uc, caf + 0x85cc, 0); // no cancel
    wr_u8(&mut uc, caf + 0x85cd, 0); // no stop pending
    wr_u8(&mut uc, caf + 0x11290, 0); // reversal allowed (not state-64 fail)
    wr_u8(&mut uc, caf + 0x11275, 0); // not mode 3 (no fake blurry lock)
    wr_u8(&mut uc, lfc + 0xcc, 1); // LFC busy during scan
    wr_u8(&mut uc, lfc + 0xc5, 3); // LFC active move state (accepts 0x8010)
    wr_u8(&mut uc, lfc + 0x1d3, 0); // not in overshoot return leg
    let drops: [(i32, u32); 4] = [(100, 2_000), (110, 1_750), (120, 1_500), (130, 1_200)];
    st.borrow_mut().calls.clear();
    for (i, &(pos, fv)) in drops.iter().enumerate() {
        let idx = i as u32;
        wr_u32(&mut uc, fv_h0 + idx * 4, 100);
        wr_u32(&mut uc, fv_v0 + idx * 4, 200);
        wr_u32(&mut uc, fv_y0 + idx * 4, 4_000);
        wr_u32(&mut uc, fv_h1 + idx * 4, fv);
        wr_u32(&mut uc, fv_v1 + idx * 4, fv / 2);
        wr_u32(&mut uc, fv_y1 + idx * 4, 4_000);
        wr_u32(&mut uc, caf + 0x85a0, idx + 1); // stock 0x53620650 increments idx
        wr_u32(&mut uc, caf + 0x85a4, pos as u32);
        wr_u32(&mut uc, lfc + 0xb8, pos as u32);
        st.borrow_mut().scan_next_state = Some(4);
        let _ = call_fn(&mut uc, 0x5441_00a0, &[caf, 0x550b_695d, ns_va]);
    }
    assert!(
        st.borrow()
            .calls
            .iter()
            .any(|c| c.va == VA_CAF_STOP_SCAN && c.args[0] == caf),
        "3-sample monotonic FV drop over 30 pls MUST trigger stock CafStopScan (0x5361a368)"
    );
    assert_eq!(rd_u8(&uc, caf + 0x85d2), 1);

    // R2 Fix #2c: Climbing to a genuine peak then falling on the back flank MUST
    // NOT fire early reversal (stock 0x5361fdac must confirm peak cleanly!).
    wr_u8(&mut uc, caf + 0x85d2, 0);
    let _ = call_fn(&mut uc, 0x5441_0080, &[caf]); // P05 reset
    let climb_then_fall: [(i32, u32); 6] = [
        (200, 1_000),
        (215, 3_000),
        (230, 8_000),
        (245, 7_000),
        (260, 5_500),
        (275, 4_000),
    ];
    st.borrow_mut().calls.clear();
    let rev_before = rd_u32(&uc, STAGE_DIAG_VA + 0x14);
    for (i, &(pos, fv)) in climb_then_fall.iter().enumerate() {
        let idx = i as u32;
        wr_u32(&mut uc, fv_h0 + idx * 4, 100);
        wr_u32(&mut uc, fv_v0 + idx * 4, 100);
        wr_u32(&mut uc, fv_y0 + idx * 4, 4_000);
        wr_u32(&mut uc, fv_h1 + idx * 4, fv);
        wr_u32(&mut uc, fv_v1 + idx * 4, fv / 2);
        wr_u32(&mut uc, fv_y1 + idx * 4, 4_000);
        wr_u32(&mut uc, caf + 0x85a0, idx + 1);
        wr_u32(&mut uc, caf + 0x85a4, pos as u32);
        wr_u32(&mut uc, lfc + 0xb8, pos as u32);
        st.borrow_mut().scan_next_state = Some(4);
        let _ = call_fn(&mut uc, 0x5441_00a0, &[caf, 0x550b_695d, ns_va]);
    }
    assert!(
        !st.borrow().calls.iter().any(|c| c.va == VA_CAF_STOP_SCAN),
        "back flank of a climbed peak must NEVER fire early reversal!"
    );
    assert_eq!(rd_u32(&uc, STAGE_DIAG_VA + 0x14), rev_before);
    assert_eq!(rd_u8(&uc, caf + 0x85d2), 0);

    // -------------------------------------------------------------------------
    // Fix #2b (P0 ABI subtraction): P04 preserves indoor PDAF pre-slew and
    // NEVER arms a P12 a4 clamp — subsequent 0x3fff scan sweeps MUST pass
    // 0x3fff verbatim so [alc+0x18] == [lfc+0x1e8] for Alc_GetMovedSteps &
    // CafProcess_PeakReturn!
    // -------------------------------------------------------------------------
    wr_u8(&mut uc, lfc + 0xcc, 0);
    let _ = call_fn(&mut uc, 0x5441_0080, &[caf]);
    wr_u32(&mut uc, lfc + 0xb8, 200);
    wr_u32(&mut uc, STAGE_SAD49_VA, 0); // clear old SAD
    assert_eq!(call_fn(&mut uc, 0x5441_0060, &[caf]), 1); // P04 succeeds
    st.borrow_mut().cntpct += 5_000 * CNTPCT_PER_MS;
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 0, 0x3fff, 2_500]),
        0
    );
    assert_eq!(
        st.borrow().calls.last().unwrap().args[4],
        0x3fff,
        "post-ZAF 0x3fff scan MUST pass a4=0x3fff verbatim (zero [alc+0x18]-[lfc+0x1e8] drift)"
    );
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 1, 0x3fff, 2_500]),
        0
    );
    assert_eq!(st.borrow().calls.last().unwrap().args[4], 0x3fff);

    // -------------------------------------------------------------------------
    // Fix #3: P02 default noise_floor_per_px == 1 passes indoor low-light PDAF
    // strip AND aggregates multi-area loop; P04 NEVER rejects on mflags == 0!
    // -------------------------------------------------------------------------
    assert_eq!(rd_u16(&uc, STAGE_MLP_VA + 16 + 4), 1);
    let zc = SCRATCH_VA + 0x25000;
    let wl = SCRATCH_VA + 0x25100;
    let wr = SCRATCH_VA + 0x25300;
    // Soft indoor low-light edge (count=64, raw contrast=120, gentle step +12):
    for i in 0..64u32 {
        let v: u16 = if i < 32 { 100 } else { 112 + (i - 32) as u16 };
        wr_u16(&mut uc, wl + i * 2, v);
        wr_u16(&mut uc, wr + i * 2, v);
    }
    wr_u32(&mut uc, zc + 0x0c, 120);
    wr_u32(&mut uc, zc + 0x10, 120);
    assert_eq!(
        call_fn(&mut uc, 0x5441_0020, &[zc, wl, wr, 64]),
        1,
        "indoor low-light PDAF strip must pass P02 with noise_floor_per_px=1"
    );
    assert_eq!(rd_u32(&uc, STAGE_MLP_VA + 12), 1);
    // Trailing dark edge area in same 2 ms multi-area loop (0.2 ms later) must NOT clobber flags=1!
    st.borrow_mut().cntpct += CNTPCT_PER_MS / 5;
    for i in 0..64u32 {
        let v: u16 = if i % 2 == 0 { 100 } else { 103 };
        wr_u16(&mut uc, wl + i * 2, v);
        wr_u16(&mut uc, wr + i * 2, v);
    }
    wr_u32(&mut uc, zc + 0x0c, 20);
    wr_u32(&mut uc, zc + 0x10, 20);
    assert_eq!(call_fn(&mut uc, 0x5441_0020, &[zc, wl, wr, 64]), 0);
    assert_eq!(
        rd_u32(&uc, STAGE_MLP_VA + 12),
        1,
        "dark trailing area in multi-area loop must NOT clobber batch pass flag"
    );
    // Even if mflags == 0 (all areas dark in next batch), P04 MUST NOT reject on mflags == 0!
    st.borrow_mut().cntpct += 10 * CNTPCT_PER_MS;
    assert_eq!(call_fn(&mut uc, 0x5441_0020, &[zc, wl, wr, 64]), 0);
    assert_eq!(rd_u32(&uc, STAGE_MLP_VA + 12), 0);
    assert_eq!(
        call_fn(&mut uc, 0x5441_0060, &[caf]),
        1,
        "P04 must NEVER reject on mflags == 0"
    );
    // Confirmed multi-bottom fake_bottom ambiguity DOES reject P04!
    wr_u32(&mut uc, STAGE_SAD49_VA, 2);
    wr_u32(&mut uc, STAGE_SAD49_VA + 4, 1);
    wr_u32(&mut uc, STAGE_SAD49_VA + 12, 1);
    wr_u8(&mut uc, STAGE_SAD49_VA + 16 + 217, 2); // bottom_count = 2
    wr_u8(&mut uc, STAGE_SAD49_VA + 16 + 218, 0); // repetition = 0
    wr_u8(&mut uc, STAGE_SAD49_VA + 16 + 219, 1); // fake_bottom = 1
    assert_eq!(call_fn(&mut uc, 0x5441_0060, &[caf]), 0);

    // -------------------------------------------------------------------------
    // Fix #4 (P0 zero-deadlock P09 + settled post-lock P10 stationary hold):
    // - P09 ALWAYS calls stock WobbleStep (never returns 0 early -> zero
    //   EventFlag::Wait(0x02, TMO_FEVR) deadlock!).
    // - P07 (*next_state=128) & P09 (ret=1) reset afc_hold_latched=0 so the
    //   first settled idle P10 frame latches true sharp FV (low-FV < 4096 uses
    //   24% deadband) and clears *r3=0, *a4=0.
    // - Break on >= 30% FV drop or >= 25% Y shift transitions to state 2 (released),
    //   passing ALL subsequent P10 frames through until P07/P09 re-locks!
    // -------------------------------------------------------------------------
    let p10_r3 = SCRATCH_VA + 0x25c00;
    let p10_a4 = SCRATCH_VA + 0x25c04;
    let p10_args = [caf, 1, 2, p10_r3, p10_a4, 5];
    let _ = call_fn(&mut uc, 0x5441_0080, &[caf]);
    wr_u8(&mut uc, caf + 0x85c8, 0); // idle AF-C monitor
    wr_u8(&mut uc, caf + 0x85cc, 0); // no cancel
    wr_u8(&mut uc, caf + 0x85cd, 0); // no stop pending
    wr_u8(&mut uc, caf + 0x85d1, 1); // LFC idle
    wr_u8(&mut uc, lfc + 0xcc, 0); // LFC idle
    wr_u16(&mut uc, caf + 0x15e0, 1);
    wr_u32(&mut uc, caf + 0x1620, 0);
    wr_u32(&mut uc, fv_h0, 2_000); // low FV (< 4096 -> 24% band)
    wr_u32(&mut uc, fv_v0, 1_500);
    wr_u32(&mut uc, fv_y0, 1_000);
    st.borrow_mut().peak_next_state = Some(128);
    let _ = call_fn(&mut uc, 0x5441_00c0, &[caf, 0x550b_695d, ns_va]); // P07 resets unlatched
    st.borrow_mut().calls.clear();
    wr_u8(&mut uc, p10_r3, 1);
    wr_u8(&mut uc, p10_a4, 1);
    let _ = call_fn(&mut uc, 0x5441_0120, &p10_args); // latches 2_000 & holds!
    assert!(st.borrow().calls.is_empty());
    assert_eq!(rd_u8(&uc, p10_r3), 0);
    assert_eq!(rd_u8(&uc, p10_a4), 0);
    // 20% FV fluctuation (< 24% low-FV band) stays suppressed in P10!
    wr_u32(&mut uc, fv_h0, 1_600);
    let _ = call_fn(&mut uc, 0x5441_0120, &p10_args);
    assert!(st.borrow().calls.is_empty());
    // P09 ALWAYS passes through to stock WobbleStep (0x5361_f6c8)!
    assert_eq!(call_fn(&mut uc, 0x5441_0100, &[caf, 1]), 1);
    assert_eq!(st.borrow().calls.last().unwrap().va, 0x5361_f6c8);
    // Re-latch settled 2_000, then 28% brightness shift (>= 25%) breaks AF-C
    // hold immediately AND stays released across 3 consecutive P10 calls!
    wr_u32(&mut uc, fv_h0, 2_000);
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_0120, &p10_args); // latches 2_000, Y=1_000
    assert!(st.borrow().calls.is_empty());
    wr_u32(&mut uc, fv_y0, 1_280);
    st.borrow_mut().calls.clear();
    for _ in 0..3 {
        let _ = call_fn(&mut uc, 0x5441_0120, &p10_args);
    }
    assert_eq!(
        st.borrow().calls.len(),
        3,
        "post-break P10 must pass ALL subsequent ticks through until P07/P09 re-locks!"
    );
    // Re-lock via P07 re-arms P10 stationary hold!
    wr_u32(&mut uc, fv_h0, 5_000);
    wr_u32(&mut uc, fv_y0, 1_280);
    st.borrow_mut().peak_next_state = Some(128);
    let _ = call_fn(&mut uc, 0x5441_00c0, &[caf, 0x550b_695d, ns_va]);
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_0120, &p10_args);
    assert!(st.borrow().calls.is_empty());

    // -------------------------------------------------------------------------
    // Fix #5c: SnapTgtCache.valid cleared on thermal-hot (>= 42.0 C) refresh.
    // -------------------------------------------------------------------------
    let temp_obj = SCRATCH_VA + 0x26000;
    let holder = SCRATCH_VA + 0x26800;
    let inner = SCRATCH_VA + 0x26900;
    wr_u32(&mut uc, lfc + 0x5c, temp_obj);
    wr_u32(&mut uc, temp_obj + 0x2c + 4, 5);
    wr_u8(&mut uc, temp_obj + 0x2c + 13, 0);
    wr_u32(&mut uc, temp_obj + 0x518, holder);
    wr_u32(&mut uc, holder, inner);
    wr_u32(&mut uc, STOCK_MTX_MAP_VA, 0x5540_0000);
    wr_u32(&mut uc, STAGE_SNAP_VA + 16 + 12, 1); // SnapTgtCache.valid = 1
    {
        let mut b = st.borrow_mut();
        b.cntpct += 200 * CNTPCT_PER_MS;
        b.rets.insert(VA_MTX_IS_OWNER, 0);
        b.rets.insert(VA_MTX_LOCK, 1);
        b.rets.insert(VA_TEMP_READ, 430); // 43.0 C -> hot!
    }
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]); // P08 refreshes temp
    assert_eq!(
        rd_u32(&uc, STAGE_SNAP_VA + 16 + 12),
        0,
        "SnapTgtCache.valid must clear on thermal-hot transition"
    );
    // R2 Fix #1d: active P12 with out-of-tolerance LFC bounds latches fault and
    // forwards safely to stock (returns 0, pps <= 1200) instead of freezing AF!
    wr_u32(&mut uc, lfc + 0x8c, 500); // smin > smax (invalid LFC bounds)
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 0, 10, 2_500]),
        0
    );
    assert_eq!(st.borrow().calls.last().unwrap().va, VA_LFC_SUBMIT);
    assert_eq!(st.borrow().calls.last().unwrap().args[5], 1_200);
    assert_ne!(rd_u32(&uc, CFW_KILLSW_FAULT_VA) & CFW_FLAG_AF_FENCE, 0);
    assert_task_stack_guards(&uc);
}

#[test]
fn u12_p0_afc_hand_cycle_lockup_and_post_lock_microhunt_regression() {
    let p = pack();
    let (mut uc, st) = new_synth_emu(p);
    arm_cfw(&mut uc, CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_DEFAULT);

    let caf = SCRATCH_VA + 0x1000;
    let alc = SCRATCH_VA + 0x18000;
    let lfc = SCRATCH_VA + 0x19000;
    let temp_obj = SCRATCH_VA + 0x1a000;
    let holder = SCRATCH_VA + 0x1a800;
    let inner = SCRATCH_VA + 0x1a900;
    let ns_va = SCRATCH_VA + 0x1aa00;
    let p10_r3_va = SCRATCH_VA + 0x1aa10;
    let p10_a4_va = SCRATCH_VA + 0x1aa14;
    let fv_h0 = SCRATCH_VA + 0x1b000;
    let fv_v0 = SCRATCH_VA + 0x1b400;
    let fv_y0 = SCRATCH_VA + 0x1b800;

    wr_u32(&mut uc, caf + 0x4c, alc);
    wr_u32(&mut uc, alc + 0x0c, lfc);
    wr_u32(&mut uc, alc + 0x14, 2); // CafProcess owns alc
    init_lfc(&mut uc, lfc, 2, [-176, -160, -160, 400, 400, 416], 100);
    wr_u32(&mut uc, lfc + 0x5c, temp_obj);
    wr_u32(&mut uc, temp_obj + 0x2c + 4, 5);
    wr_u32(&mut uc, temp_obj + 0x518, holder);
    wr_u32(&mut uc, holder, inner);
    wr_u32(&mut uc, STOCK_MTX_MAP_VA, 0x5540_0000);
    wr_u16(&mut uc, caf + 0x15e0, 1);
    wr_u32(&mut uc, caf + 0x1620, 0);
    wr_u32(&mut uc, caf + 0x42e0, fv_h0);
    wr_u32(&mut uc, caf + 0x4358, fv_v0);
    wr_u32(&mut uc, caf + 0x43d0, fv_y0);
    st.borrow_mut().rets.insert(VA_LFC_SUBMIT, 0);
    st.borrow_mut().rets.insert(VA_LFC_CTRL, 0);
    let p10_args = [caf, 0x10, 0x20, p10_r3_va, p10_a4_va, 0x7f];

    // -------------------------------------------------------------------------
    // BUG A1 + A2 + A3: Rapid 20-cycle AF-C hand-in / hand-out stress including
    // thermal-hot (>= 42.0 C), b.no_ov=1 far moves, and Power-Off stop/retract!
    // -------------------------------------------------------------------------
    for cycle in 0..20u32 {
        st.borrow_mut().cntpct += 150 * CNTPCT_PER_MS;
        let temp_dc = if cycle >= 10 { 430u32 } else { 280u32 };
        {
            let mut b = st.borrow_mut();
            b.rets.insert(VA_MTX_IS_OWNER, 0);
            b.rets.insert(VA_MTX_LOCK, 1);
            b.rets.insert(VA_TEMP_READ, temp_dc);
        }
        let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]); // P08 temp refresh

        // P05 scan init -> P12 0x3fff scan sweep (alternating NEAR/FAR) MUST
        // forward a4=0x3fff verbatim and NEVER return 1 (even with b.no_ov=1)!
        let _ = call_fn(&mut uc, 0x5441_0080, &[caf]);
        let dir = cycle & 1;
        wr_u8(&mut uc, lfc + 0x269, if cycle % 3 == 0 { 1 } else { 0 });
        wr_u16(&mut uc, lfc + 0x188, 40); // ov=40 (larger than smin-hmin=16)
        wr_u32(
            &mut uc,
            lfc + 0xb8,
            if dir == 0 { 80 } else { (-150i32) as u32 },
        );
        st.borrow_mut().calls.clear();
        assert_eq!(
            call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, dir, 0x3fff, 2_500]),
            0,
            "cycle {cycle}: active P12 0x3fff scan must NEVER reject"
        );
        let sub = st.borrow().calls.last().unwrap().clone();
        assert_eq!(sub.va, VA_LFC_SUBMIT);
        assert_eq!(
            sub.args[4], 0x3fff,
            "cycle {cycle}: active P12 must preserve a4=0x3fff ([alc+0x18]==[lfc+0x1e8])"
        );
        if cycle >= 10 {
            assert_eq!(
                sub.args[5], 1_200,
                "cycle {cycle}: thermal-hot P12 must clamp pps <= 1200"
            );
        }
        wr_u8(&mut uc, lfc + 0x269, 0);
        wr_u16(&mut uc, lfc + 0x188, 16);

        // P09 WobbleStep during active refocus ([caf+0x85c8]=1, [caf+0x85d4]=0
        // after tick 0!): MUST ALWAYS call stock 0x5361_f6c8 even when hot so
        // CafProcess clears [caf+0x85bd]=0 and NEVER deadlocks EventFlag::Wait!
        wr_u8(&mut uc, caf + 0x85c8, 1);
        wr_u8(&mut uc, caf + 0x85d4, 0); // cleared after tick 0 by 0x5361f960!
        wr_u8(&mut uc, caf + 0x85d1, 1);
        st.borrow_mut().rets.insert(0x5361_f6c8, 0); // mid-wobble tick
        st.borrow_mut().calls.clear();
        assert_eq!(call_fn(&mut uc, 0x5441_0100, &[caf, 1]), 0);
        assert_eq!(
            st.borrow().calls.last().unwrap().va,
            0x5361_f6c8,
            "cycle {cycle}: P09 MUST call stock WobbleStep on mid-wobble tick"
        );
        st.borrow_mut().rets.insert(0x5361_f6c8, 1); // wobble locks!
        st.borrow_mut().calls.clear();
        assert_eq!(call_fn(&mut uc, 0x5441_0100, &[caf, 1]), 1);
        assert_eq!(
            st.borrow().calls.last().unwrap().va,
            0x5361_f6c8,
            "cycle {cycle}: P09 MUST call stock WobbleStep on lock tick (even hot!)"
        );
    }

    // Power-Off / StopReq path: P15 StopFocus + P16 mode=0 ALWAYS execute, and
    // P10 NEVER suppresses when stop/cancel ([caf+0x85cd]=1 or [caf+0x85cc]=1),
    // active scan ([caf+0x85c8]=1), move-in-flight ([caf+0x85d1]=0), or busy LFC!
    {
        let mut b = st.borrow_mut();
        b.cntpct += 200 * CNTPCT_PER_MS;
        b.rets.insert(VA_TEMP_READ, 250); // cool back to 25.0 C
    }
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);
    wr_u8(&mut uc, caf + 0x85c8, 0);
    wr_u8(&mut uc, caf + 0x85cc, 0);
    wr_u8(&mut uc, caf + 0x85cd, 0);
    wr_u8(&mut uc, caf + 0x85d1, 1);
    wr_u8(&mut uc, lfc + 0xcc, 0);
    wr_u32(&mut uc, fv_h0, 12_000);
    wr_u32(&mut uc, fv_v0, 10_000);
    wr_u32(&mut uc, fv_y0, 4_000);
    // Arm hold via P10 settled frame, then assert cancel/busy/in-flight all pass through!
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_0120, &p10_args);
    assert!(st.borrow().calls.is_empty());
    for &(off, val, is_lfc, label) in &[
        (0x85cd, 1u8, false, "stop_req [caf+0x85cd]=1"),
        (0x85cc, 1u8, false, "cancel [caf+0x85cc]=1"),
        (0x85c8, 1u8, false, "active_refocus [caf+0x85c8]=1"),
        (0x85d1, 0u8, false, "move_in_flight [caf+0x85d1]=0"),
        (0x00cc, 1u8, true, "lfc_busy [lfc+0xcc]=1"),
    ] {
        if is_lfc {
            wr_u8(&mut uc, lfc + off, val);
        } else {
            wr_u8(&mut uc, caf + off, val);
        }
        st.borrow_mut().calls.clear();
        let _ = call_fn(&mut uc, 0x5441_0120, &p10_args);
        assert_eq!(
            st.borrow().calls.len(),
            1,
            "P10 MUST pass through to stock on {label}"
        );
        assert_eq!(st.borrow().calls[0].va, 0x5361_4ec4);
        if is_lfc {
            wr_u8(&mut uc, lfc + off, 0);
        } else {
            wr_u8(&mut uc, caf + off, if off == 0x85d1 { 1 } else { 0 });
        }
    }

    // Power-off P15 StopFocus + P16 mode=0 + P15 mid-sweep abort approach-dir fix:
    // Submit a FAR move with ov=16 (sets last_approach_dir=0 optimistically),
    // then abort via P15 while [lfc+0xcc]=1 and [lfc+0x1d3]=0 (no overshoot return
    // leg yet) -> P15 restores last_approach_dir=1!
    wr_u32(&mut uc, lfc + 0xb8, 100);
    wr_u16(&mut uc, lfc + 0x188, 16);
    wr_u8(&mut uc, lfc + 0x269, 0);
    assert_eq!(
        call_fn(&mut uc, 0x5441_0160, &[lfc, 0, 0x8900, 1, 50, 1_500]),
        0
    );
    assert_eq!(rd_u8(&uc, AF_HOOK_STATE_VA + HS_LAST_APPROACH_DIR), 0);
    wr_u8(&mut uc, lfc + 0xcc, 1); // move still in flight
    wr_u8(&mut uc, lfc + 0x1d3, 0); // overshoot return leg has NOT run!
    st.borrow_mut().calls.clear();
    assert_eq!(call_fn(&mut uc, 0x5441_01c0, &[lfc, 0x8010, 0, 0, 0]), 0);
    assert_eq!(st.borrow().calls[0].va, VA_LFC_CTRL);
    assert_eq!(
        rd_u8(&uc, AF_HOOK_STATE_VA + HS_LAST_APPROACH_DIR),
        1,
        "P15 aborting dir=1 move before overshoot return leg must restore last_approach_dir=1"
    );
    wr_u8(&mut uc, lfc + 0xcc, 0);

    // P06 StopScan race/cancel guard: monotonic drop MUST NOT invoke StopScan
    // when move already finished ([caf+0x85d1]=1), LFC idle ([lfc+0xcc]=0), or
    // power-off/cancel pending ([caf+0x85cd]=1)!
    for &(d1, lfc_busy, stop_pending, label) in &[
        (1u8, 1u8, 0u8, "move already done [caf+0x85d1]=1"),
        (0u8, 0u8, 0u8, "LFC already idle [lfc+0xcc]=0"),
        (0u8, 1u8, 1u8, "power-off stop pending [caf+0x85cd]=1"),
    ] {
        let _ = call_fn(&mut uc, 0x5441_0080, &[caf]);
        wr_u8(&mut uc, caf + 0x85d1, d1);
        wr_u8(&mut uc, caf + 0x85d2, 0);
        wr_u8(&mut uc, caf + 0x85cc, 0);
        wr_u8(&mut uc, caf + 0x85cd, stop_pending);
        wr_u8(&mut uc, caf + 0x8629, 0);
        wr_u8(&mut uc, lfc + 0xcc, lfc_busy);
        st.borrow_mut().calls.clear();
        for (i, &(pos, fv)) in [(100i32, 3_000u32), (110, 2_500), (120, 2_000), (130, 1_500)]
            .iter()
            .enumerate()
        {
            let idx = i as u32;
            wr_u32(&mut uc, fv_h0 + idx * 4, fv);
            wr_u32(&mut uc, fv_v0 + idx * 4, fv / 2);
            wr_u32(&mut uc, fv_y0 + idx * 4, 4_000);
            wr_u32(&mut uc, caf + 0x85a0, idx + 1);
            wr_u32(&mut uc, lfc + 0xb8, pos as u32);
            st.borrow_mut().scan_next_state = Some(4);
            let _ = call_fn(&mut uc, 0x5441_00a0, &[caf, 0x550b_695d, ns_va]);
        }
        assert!(
            !st.borrow().calls.iter().any(|c| c.va == VA_CAF_STOP_SCAN),
            "P06 MUST NOT invoke StopScan when {label}"
        );
    }

    // -------------------------------------------------------------------------
    // BUG B (Post-lock micro-hunt fix):
    // 1. P07 (*next_state=128) runs while sample 0 is STILL blurry scan-start
    //    FV=800; P07 NEVER calls SetNoOvershoot(1) and does NOT latch 800!
    // 2. Once async return move finishes and 0x53622928 writes sharp peak
    //    FV=12_000, first idle P10 latches 12_000 (clearing *r3=0, *a4=0) and
    //    holds rock-steady across 10 noisy stationary frames (0 micro-hunts!).
    // 3. Real hand motion (12_000 -> 7_500, -37.5%) breaks immediately on frame 1;
    //    P09 WobbleStep completes lock (ret=1) -> next settled P10 latches new
    //    sharp FV=15_000 and holds rock-steady again!
    // -------------------------------------------------------------------------
    wr_u8(&mut uc, caf + 0x85c8, 0);
    wr_u8(&mut uc, caf + 0x85cc, 0);
    wr_u8(&mut uc, caf + 0x85cd, 0);
    wr_u8(&mut uc, caf + 0x85d1, 1);
    wr_u8(&mut uc, lfc + 0xcc, 0);
    let _ = call_fn(&mut uc, 0x5441_0080, &[caf]); // P05 scan init
    wr_u32(&mut uc, fv_h0, 800); // blurry scan-start sample 0 during P07!
    wr_u32(&mut uc, fv_v0, 600);
    wr_u32(&mut uc, fv_y0, 4_000);
    st.borrow_mut().peak_next_state = Some(128);
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_00c0, &[caf, 0x550b_695d, ns_va]);
    assert!(
        !st.borrow().calls.iter().any(|c| c.va == VA_ALC_NO_OV),
        "P07 must NEVER inject SetNoOvershoot(1) on PeakReturn"
    );
    // Lens finishes async return move -> sharp peak FV=12_000 arrives at index 0!
    wr_u32(&mut uc, fv_h0, 12_000);
    wr_u32(&mut uc, fv_v0, 11_000);
    wr_u32(&mut uc, fv_y0, 4_000);
    st.borrow_mut().calls.clear();
    for &noisy_fv in &[
        12_000u32, 10_200, 13_500, 10_800, 12_900, 11_100, 13_200, 10_500, 12_400, 11_800,
    ] {
        wr_u32(&mut uc, fv_h0, noisy_fv);
        wr_u8(&mut uc, p10_r3_va, 0xff);
        wr_u8(&mut uc, p10_a4_va, 0xff);
        let _ = call_fn(&mut uc, 0x5441_0120, &p10_args);
        assert_eq!(rd_u8(&uc, p10_r3_va), 0);
        assert_eq!(rd_u8(&uc, p10_a4_va), 0);
    }
    assert!(
        st.borrow().calls.is_empty(),
        "must hold rock-steady across 10 stationary frames without micro-hunting!"
    );
    // Hand moves into frame: FV drops 37.5% (12_000 -> 7_500) -> breaks immediately!
    wr_u32(&mut uc, fv_h0, 7_500);
    wr_u32(&mut uc, fv_v0, 7_000);
    let _ = call_fn(&mut uc, 0x5441_0120, &p10_args);
    assert_eq!(st.borrow().calls.len(), 1);
    assert_eq!(st.borrow().calls[0].va, 0x5361_4ec4);
    // Stock WobbleStep tracks hand (ret=0) then locks (ret=1), re-arming P10!
    st.borrow_mut().rets.insert(0x5361_f6c8, 0);
    assert_eq!(call_fn(&mut uc, 0x5441_0100, &[caf, 1]), 0);
    st.borrow_mut().rets.insert(0x5361_f6c8, 1);
    assert_eq!(call_fn(&mut uc, 0x5441_0100, &[caf, 1]), 1);
    // Settled on hand at FV=15_000 -> P10 latches 15_000 and holds rock-steady!
    wr_u32(&mut uc, fv_h0, 15_000);
    wr_u32(&mut uc, fv_v0, 14_000);
    st.borrow_mut().calls.clear();
    for &fv in &[15_000u32, 13_800, 16_200, 14_400] {
        wr_u32(&mut uc, fv_h0, fv);
        let _ = call_fn(&mut uc, 0x5441_0120, &p10_args);
    }
    assert!(
        st.borrow().calls.is_empty(),
        "post-wobble lock must re-latch 15_000 and hold rock-steady!"
    );

    // -------------------------------------------------------------------------
    // R1 [P0-1]: CafProcess::FailReturn (state 64 @ 0x536268c4 -> P14 0x5906)
    // after >= 1.5-2.0 s of rapid AF-C cycling (duty exhausted, out-of-range
    // target, sentinel mode!=0, and invalid LFC bounds) MUST NEVER return 1
    // (which would permanently wedge state=128 & block Power-Off barrel retract)!
    // -------------------------------------------------------------------------
    let calc = SCRATCH_VA + 0x1ac00;
    wr_u32(&mut uc, lfc + 0x6c, calc);
    wr_u32(&mut uc, lfc + 0xb8, 200);
    wr_u16(&mut uc, AF_STATE_4K_VA + HDR_DUTY_USED_MS, 1_950);
    wr_u64(
        &mut uc,
        AF_STATE_4K_VA + HDR_DUTY_LAST_CNTPCT,
        st.borrow().cntpct,
    );
    st.borrow_mut().rets.insert(VA_CALC_MODE, 0);
    st.borrow_mut().rets.insert(VA_CALC_INV_TO_PLS, 50);
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(&mut uc, 0x5441_01a0, &[lfc, 0, 0x5906, 0, 5_000, 2_500]),
        0,
        "active P14 (CafProcess::FailReturn) under duty exhaustion MUST pace & submit (rc==0)"
    );
    let p14_sub = st.borrow().calls.last().unwrap().clone();
    assert_eq!(p14_sub.va, VA_LFC_SUBMIT);
    assert_eq!(p14_sub.args[4], 5_000);
    assert!(
        p14_sub.args[5] <= 1_200,
        "duty-over P14 must pace pps <= 1200"
    );

    // Active P14 with out-of-bounds resolved target (-300 < smin=-160) & sentinel
    // with mode!=0 ALSO forwards safely to stock LFC (never returns 1!).
    st.borrow_mut()
        .rets
        .insert(VA_CALC_INV_TO_PLS, (-300i32) as u32);
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(&mut uc, 0x5441_01a0, &[lfc, 0, 0x5906, 0, 5_000, 2_500]),
        0
    );
    assert_eq!(st.borrow().calls.last().unwrap().va, VA_LFC_SUBMIT);
    st.borrow_mut().rets.insert(VA_CALC_MODE, 1);
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(
            &mut uc,
            0x5441_01a0,
            &[lfc, 0, 0x5906, 0, 0x1fff_fe00, 2_500]
        ),
        0
    );
    assert_eq!(st.borrow().calls.last().unwrap().va, VA_LFC_SUBMIT);
    assert_eq!(st.borrow().calls.last().unwrap().args[5], 1_200);

    // -------------------------------------------------------------------------
    // R1 [P1-2]: P06 StopScan extra cold-verified guards ([caf+0x11290]!=0,
    // [caf+0x11275]==3, [caf+0x85bc]!=0, [lfc+0xc5]!=3, [lfc+0x1d3]!=0) AND
    // unconditional P05 scan_*/afc_hold_latched reset while thermal-hot!
    // -------------------------------------------------------------------------
    for &(is_lfc, off, val, label) in &[
        (false, 0x11290u32, 1u8, "[caf+0x11290]!=0 (state-64 fail)"),
        (
            false,
            0x11275u32,
            3u8,
            "[caf+0x11275]==3 (fake blurry lock)",
        ),
        (false, 0x85bcu32, 1u8, "[caf+0x85bc]!=0"),
        (true, 0x00c5u32, 2u8, "[lfc+0xc5]!=3 (0x8010 dropped)"),
        (
            true,
            0x01d3u32,
            1u8,
            "[lfc+0x1d3]!=0 (overshoot leg active)",
        ),
    ] {
        let _ = call_fn(&mut uc, 0x5441_0080, &[caf]);
        wr_u8(&mut uc, caf + 0x85bc, 0);
        wr_u8(&mut uc, caf + 0x85d1, 0);
        wr_u8(&mut uc, caf + 0x85d2, 0);
        wr_u8(&mut uc, caf + 0x85cc, 0);
        wr_u8(&mut uc, caf + 0x85cd, 0);
        wr_u8(&mut uc, caf + 0x8629, 0);
        wr_u8(&mut uc, caf + 0x11290, 0);
        wr_u8(&mut uc, caf + 0x11275, 0);
        wr_u8(&mut uc, lfc + 0xcc, 1);
        wr_u8(&mut uc, lfc + 0xc5, 3);
        wr_u8(&mut uc, lfc + 0x1d3, 0);
        if is_lfc {
            wr_u8(&mut uc, lfc + off, val);
        } else {
            wr_u8(&mut uc, caf + off, val);
        }
        st.borrow_mut().calls.clear();
        for (i, &(pos, fv)) in [(100i32, 3_000u32), (110, 2_500), (120, 2_000), (130, 1_500)]
            .iter()
            .enumerate()
        {
            let idx = i as u32;
            wr_u32(&mut uc, fv_h0 + idx * 4, fv);
            wr_u32(&mut uc, fv_v0 + idx * 4, fv / 2);
            wr_u32(&mut uc, fv_y0 + idx * 4, 4_000);
            wr_u32(&mut uc, caf + 0x85a0, idx + 1);
            wr_u32(&mut uc, lfc + 0xb8, pos as u32);
            st.borrow_mut().scan_next_state = Some(4);
            let _ = call_fn(&mut uc, 0x5441_00a0, &[caf, 0x550b_695d, ns_va]);
        }
        assert!(
            !st.borrow().calls.iter().any(|c| c.va == VA_CAF_STOP_SCAN),
            "P06 MUST NOT invoke StopScan when {label}"
        );
    }
    // P05 resets afc_hold_latched = 2 EVEN while thermal-hot (>= 42.0 C)!
    wr_u8(&mut uc, caf + 0x85c8, 0);
    wr_u8(&mut uc, caf + 0x85d1, 1);
    wr_u8(&mut uc, lfc + 0xcc, 0);
    {
        let mut b = st.borrow_mut();
        b.cntpct += 200 * CNTPCT_PER_MS;
        b.rets.insert(VA_TEMP_READ, 430); // hot!
    }
    let _ = call_fn(&mut uc, 0x5441_0080, &[caf]); // P05 while hot!
    assert_eq!(
        rd_u8(&uc, AF_EXT_STATE_VA + 0x19),
        2,
        "P05 must reset afc_hold_latched=2 even while thermal-hot"
    );
    // Cool back to 25.0 C for P09/P10 checks.
    {
        let mut b = st.borrow_mut();
        b.cntpct += 200 * CNTPCT_PER_MS;
        b.rets.insert(VA_TEMP_READ, 250);
    }
    let _ = call_fn(&mut uc, 0x5441_00e0, &[caf]);

    // -------------------------------------------------------------------------
    // R1 [P1-3]:
    // (a) P09 ret==2 and ret==3 are non-lock exits -> keep afc_hold_latched=2!
    // (b) P10 2-frame post-lock upward-FV settle ratchet: frame 1 latches
    //     partially-settled 8_500 -> frame 2 sharp settled peak 12_000 (+41% at
    //     same lens pulse, no Y jump) RATCHETS baseline to 12_000 & holds (0
    //     micro-hunts!), then drop to 7_500 (-37.5%) breaks immediately!
    // (c) P17 on !read_valid_lfc latches fault & forwards safely (rc==0, <=1200).
    // -------------------------------------------------------------------------
    for non_lock_ret in [2u32, 3u32] {
        st.borrow_mut().rets.insert(0x5361_f6c8, non_lock_ret);
        assert_eq!(call_fn(&mut uc, 0x5441_0100, &[caf, 1]), non_lock_ret);
        assert_eq!(
            rd_u8(&uc, AF_EXT_STATE_VA + 0x19),
            2,
            "P09 ret=={non_lock_ret} is non-lock and must keep afc_hold_latched=2"
        );
    }
    // Now P09 locks (ret==1) -> arms P10 unlatched (0).
    st.borrow_mut().rets.insert(0x5361_f6c8, 1);
    assert_eq!(call_fn(&mut uc, 0x5441_0100, &[caf, 1]), 1);
    assert_eq!(rd_u8(&uc, AF_EXT_STATE_VA + 0x19), 0);
    // Frame 1: partially settled tail-of-move VD frame at FV=8_500, pos=130.
    wr_u32(&mut uc, lfc + 0xb8, 130);
    wr_u32(&mut uc, fv_h0, 8_500);
    wr_u32(&mut uc, fv_v0, 8_000);
    wr_u32(&mut uc, fv_y0, 4_000);
    st.borrow_mut().calls.clear();
    let _ = call_fn(&mut uc, 0x5441_0120, &p10_args);
    assert!(st.borrow().calls.is_empty());
    // Frame 2: fully settled sharp peak at FV=12_000 (+41%!) at same pos=130:
    // MUST ratchet baseline up to 12_000 and KEEP HOLDING (zero micro-hunt!).
    wr_u32(&mut uc, fv_h0, 12_000);
    wr_u32(&mut uc, fv_v0, 11_000);
    let _ = call_fn(&mut uc, 0x5441_0120, &p10_args);
    assert!(
        st.borrow().calls.is_empty(),
        "upward-FV settle on frame 2 (+41%) must ratchet baseline instead of micro-hunting!"
    );
    assert_eq!(rd_u32(&uc, AF_EXT_STATE_VA + 0x1c), 12_000);
    // Subsequent genuine drop to 7_500 (-37.5% vs ratcheted 12_000) breaks immediately!
    wr_u32(&mut uc, fv_h0, 7_500);
    wr_u32(&mut uc, fv_v0, 7_000);
    let _ = call_fn(&mut uc, 0x5441_0120, &p10_args);
    assert_eq!(st.borrow().calls.len(), 1);
    assert_eq!(st.borrow().calls[0].va, 0x5361_4ec4);

    // P17 with invalid LFC bounds latches fault and forwards safely (rc==0, <=1200).
    wr_u32(&mut uc, lfc + 0x8c, 500); // smin > smax
    st.borrow_mut().calls.clear();
    assert_eq!(
        call_fn(&mut uc, 0x5441_0200, &[lfc, 0x8916, 0, 0, 2_500]),
        0
    );
    assert_eq!(st.borrow().calls.last().unwrap().va, VA_LFC_CTRL);
    assert_eq!(st.borrow().calls.last().unwrap().args[4], 1_200);
    assert_ne!(rd_u32(&uc, CFW_KILLSW_FAULT_VA) & CFW_FLAG_AF_FENCE, 0);
    assert_task_stack_guards(&uc);
}
