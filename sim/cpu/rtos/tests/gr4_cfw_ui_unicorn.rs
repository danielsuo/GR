#![forbid(unsafe_code)]

//! Deterministic Unicorn 2.1.5 ARMv7-A Cortex-A7 cold-emulation suite for the
//! Ricoh GR IV (`KB636`, `v1.21`) Instant UI On (`v1.21-gr4.1`) `AP=6` RO code
//! cave (`0x5444_0000`) and all 22 `A7RTOS` patch hunks (`15` T1 + `7` T2).
//!
//! - Synthetic tests (`synthetic_*`) always run offline in CI with zero
//!   firmware binaries.
//! - Real-binary tests (`uc_ui_00`, `uc_ui_00b`, `uc_ui_01..=12`) are gated on
//!   `GR_FW_DIR` (pointing to the directory containing `gr4_full.bin`, or to a
//!   parent directory containing `unpacked/gr4_full.bin`). Set
//!   `GR4_REQUIRE_FW=1` to fail instead of skipping when `GR_FW_DIR` is unset.
//! - Memory discipline: `RTOS` and `GR4_UI_RO_EXT` are mapped strictly
//!   `Prot::READ | Prot::EXEC` (enforcing `AP=6` RO), stack/scratch/sentinels
//!   live at `0x2000_0000` / `0x0004_0000` so the entire `IMAGE1` pool
//!   (`0x5d8a_0000..0x8000_0000`, including `0x5f13_f400`) stays unmapped and
//!   faulting, and `CPACR.cp10/cp11 = 0` disables VFP/NEON everywhere except
//!   the single stock `ScrollListView::OnTimer` `vdiv.f64` oracle in `UC-UI-05`.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::OnceLock;

use gr_fw::{parse_partitions, PartitionKind};
use gr_fw_hooks::targets::ricoh_gr4_cfw_gate::{
    GR4_RECOVERY_VENEERS_BYTES, GR4_RECOVERY_VENEERS_VA,
};
use gr_fw_hooks::targets::ricoh_gr4_cfw_ui::{
    apply_ui_hunks, hunk_by_id, hunks_boot_mode6_unreachable, is_recovery_boot_mode, Gr4UiState,
    UiHunkKind, UiRtosHunk, UiTier, CFW_BOOT_MAGIC, CFW_FAULT_INSTANT_UI, CFW_FAULT_INSTANT_UI_T2,
    CFW_FLAG_INSTANT_UI, CFW_FLAG_INSTANT_UI_T2, CFW_FLAG_MASTER_ARMED, CFW_KILLSW_FAULT_VA,
    CFW_KILLSW_FLAGS_VA, CFW_KILLSW_LEN, CFW_KILLSW_LMA_VA, CFW_KILLSW_MAGIC_VA,
    CFW_UI_T1_REQUIRED_MASK, CFW_UI_T2_REQUIRED_MASK, GR4_UI_CAVE_BYTES, GR4_UI_CAVE_VA,
    GR4_UI_HUNKS, GR4_UI_STATE_FLAGS_VA, GR4_UI_STATE_LEN, GR4_UI_STATE_LPM_BL_ONLY_VA,
    GR4_UI_STATE_MAGIC, GR4_UI_STATE_SLV_DIRTY_VA, GR4_UI_STATE_UL_QUEUED_VA, GR4_UI_STATE_VA,
    GR4_V121_FULL_SHA256, GR4_V121_FWDC248B_SHA256, GR4_V121_RTOS_BASE_VA, GR4_V121_RTOS_SIZE,
    UI_F_ALL_MASK, UI_F_EARLY_HUD, UI_F_FAST_LPM_WAKE, UI_F_STATE_ARMED, UI_F_TIER1_MASK,
    UI_F_ZERO_ANIM,
};
use gr_sim_cpu_rtos::harness::CALLEE_SAVED_GPR_SENTINELS;
use gr_sim_cpu_rtos::{
    firmware_dir_from_env, sha256_hex, A7RtosImage, FirmwareModel, GR_FW_DIR_ENV, PAGE_SIZE,
};
use unicorn_engine::unicorn_const::{uc_error, Arch, HookType, MemType, Mode, Prot};
use unicorn_engine::{ArmCpuModel, RegisterARM, RegisterARMCP, Unicorn};

const RTOS_MAP_SIZE: u64 = 0x0140_d000; // page-aligned cover of 0x0140_ce00
const DATA_VMA_BASE: u32 = 0x5500_0000;
const DATA_MAP_SIZE: u64 = 0x0005_9000; // covers .data 0x5500_0000..0x5505_8500 (incl. CFW_KILLSW)
const DATA_LMA_VA: u32 = 0x543b_4900;
const DATA_SIZE: usize = 0x0005_8500;

const SENTINEL_PAGE_VA: u32 = 0x0004_0000;
const RETURN_VA: u32 = 0x0004_0000;
const FAKE_VFN_BASE: u32 = 0x0004_0400;
const PROBE_VA: u32 = 0x0004_0800;

const WORK_BASE_VA: u32 = 0x2000_0000;
const WORK_SIZE: u64 = 0x0004_0000;
const STACK_BASE_VA: u32 = 0x2000_0000;
const STACK_TOP_VA: u32 = 0x2000_f000;
const STACK_END_VA: u32 = 0x2001_0000;
const OBJ_BASE_VA: u32 = 0x2001_0000;

const ARM_NOP: u32 = 0xe320_f000;
const ARM_BX_LR: u32 = 0xe12f_ff1e;

const CALLEE_REGS: [RegisterARM; 8] = [
    RegisterARM::R4,
    RegisterARM::R5,
    RegisterARM::R6,
    RegisterARM::R7,
    RegisterARM::R8,
    RegisterARM::R9,
    RegisterARM::R10,
    RegisterARM::R11,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CallRecord {
    va: u32,
    r0: u32,
    r1: u32,
    r2: u32,
    r3: u32,
    sp: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MemWrite {
    addr: u32,
    size: usize,
    value: u64,
}

#[derive(Default)]
struct TraceData {
    breakpoints: BTreeSet<u32>,
    hit_bp: Option<u32>,
    writes: Vec<MemWrite>,
    ui_state_reads: usize,
    skip_once: Option<u32>,
}

enum BpAction {
    Return(u32),
    Stop,
    Continue,
}

type BpHandler = Box<dyn FnMut(&mut Unicorn<'_, Rc<RefCell<TraceData>>>, CallRecord) -> BpAction>;

struct UiEmu {
    uc: Unicorn<'static, Rc<RefCell<TraceData>>>,
    trace: Rc<RefCell<TraceData>>,
    handlers: BTreeMap<u32, BpHandler>,
    calls: Vec<CallRecord>,
    hooked_bps: BTreeSet<u32>,
}

struct EmuOpts {
    map_cave: bool,
    map_ui_state: bool,
    enable_vfp: bool,
}

impl Default for EmuOpts {
    fn default() -> Self {
        Self {
            map_cave: true,
            map_ui_state: true,
            enable_vfp: false,
        }
    }
}

impl UiEmu {
    fn new(rtos: &[u8], opts: EmuOpts) -> Self {
        let trace = Rc::new(RefCell::new(TraceData::default()));
        let mut uc = Unicorn::new_with_data(
            Arch::ARM,
            Mode::ARM | Mode::LITTLE_ENDIAN,
            Rc::clone(&trace),
        )
        .expect("init Unicorn ARM32");
        uc.ctl_set_cpu_model(ArmCpuModel::CORTEX_A7 as i32)
            .expect("set Cortex-A7");

        uc.mem_map(
            u64::from(GR4_V121_RTOS_BASE_VA),
            RTOS_MAP_SIZE,
            Prot::READ | Prot::EXEC,
        )
        .expect("map RTOS RX");
        uc.mem_write(u64::from(GR4_V121_RTOS_BASE_VA), rtos)
            .expect("write RTOS");

        if opts.map_cave {
            uc.mem_map(
                u64::from(GR4_UI_CAVE_VA),
                u64::from(PAGE_SIZE),
                Prot::READ | Prot::EXEC,
            )
            .expect("map cave RX");
            uc.mem_write(u64::from(GR4_UI_CAVE_VA), &GR4_UI_CAVE_BYTES)
                .expect("write cave");
        }

        uc.mem_map(
            u64::from(DATA_VMA_BASE),
            DATA_MAP_SIZE,
            Prot::READ | Prot::WRITE,
        )
        .expect("map .data RW");
        let lma_off = (DATA_LMA_VA - GR4_V121_RTOS_BASE_VA) as usize;
        if rtos.len() >= lma_off + DATA_SIZE {
            uc.mem_write(
                u64::from(DATA_VMA_BASE),
                &rtos[lma_off..lma_off + DATA_SIZE],
            )
            .expect("copy .data");
        }

        if opts.map_ui_state {
            uc.mem_map(
                u64::from(GR4_UI_STATE_VA),
                u64::from(PAGE_SIZE),
                Prot::READ | Prot::WRITE,
            )
            .expect("map GR4_UI_STATE RW");
        }

        uc.mem_map(
            u64::from(SENTINEL_PAGE_VA),
            u64::from(PAGE_SIZE),
            Prot::READ | Prot::EXEC,
        )
        .expect("map sentinel RX");
        uc.mem_write(u64::from(RETURN_VA), &ARM_NOP.to_le_bytes())
            .expect("write return nop");
        for i in 0..32u32 {
            uc.mem_write(u64::from(FAKE_VFN_BASE + i * 4), &ARM_BX_LR.to_le_bytes())
                .expect("write fake vfn");
        }

        uc.mem_map(u64::from(WORK_BASE_VA), WORK_SIZE, Prot::READ | Prot::WRITE)
            .expect("map work RW");

        configure_vfp(&mut uc, opts.enable_vfp);

        // Record every non-stack write and every read of GR4_UI_STATE.
        uc.add_mem_hook(
            HookType::MEM_WRITE,
            0,
            0xffff_ffff,
            |uc, _mt: MemType, addr, size, value| {
                let a = addr as u32;
                if !(STACK_BASE_VA..STACK_END_VA).contains(&a) {
                    uc.get_data().borrow_mut().writes.push(MemWrite {
                        addr: a,
                        size,
                        value: value as u64,
                    });
                }
                true
            },
        )
        .expect("mem write hook");

        if opts.map_ui_state {
            uc.add_mem_hook(
                HookType::MEM_READ,
                u64::from(GR4_UI_STATE_VA),
                u64::from(GR4_UI_STATE_VA + GR4_UI_STATE_LEN as u32 - 1),
                |uc, _mt: MemType, _addr, _size, _value| {
                    uc.get_data().borrow_mut().ui_state_reads += 1;
                    true
                },
            )
            .expect("ui_state read hook");
        }

        Self {
            uc,
            trace,
            handlers: BTreeMap::new(),
            calls: Vec::new(),
            hooked_bps: BTreeSet::new(),
        }
    }

    fn ensure_bp_hook(&mut self, va: u32) {
        self.trace.borrow_mut().breakpoints.insert(va);
        if self.hooked_bps.insert(va) {
            self.uc
                .add_code_hook(u64::from(va), u64::from(va), |uc, addr, _size| {
                    let pc = addr as u32;
                    let should_stop = {
                        let mut st = uc.get_data().borrow_mut();
                        if st.skip_once == Some(pc) {
                            st.skip_once = None;
                            false
                        } else if st.breakpoints.contains(&pc) {
                            st.hit_bp = Some(pc);
                            true
                        } else {
                            false
                        }
                    };
                    if should_stop {
                        let _ = uc.emu_stop();
                    }
                })
                .expect("add bp hook");
        }
    }

    fn stub_ret(&mut self, va: u32, ret: u32) {
        self.stub_fn(va, move |_, _| BpAction::Return(ret));
    }

    fn stop_at(&mut self, va: u32) {
        self.stub_fn(va, |_, _| BpAction::Stop);
    }

    fn stub_fn<F>(&mut self, va: u32, f: F)
    where
        F: FnMut(&mut Unicorn<'_, Rc<RefCell<TraceData>>>, CallRecord) -> BpAction + 'static,
    {
        self.ensure_bp_hook(va);
        self.handlers.insert(va, Box::new(f));
    }

    fn clear_trace(&mut self) {
        self.calls.clear();
        let mut st = self.trace.borrow_mut();
        st.writes.clear();
        st.ui_state_reads = 0;
        st.hit_bp = None;
        st.skip_once = None;
    }

    fn set_killsw(&mut self, magic: u32, flags: u32, fault: u32) {
        self.write_u32(CFW_KILLSW_MAGIC_VA, magic);
        self.write_u32(CFW_KILLSW_FLAGS_VA, flags);
        self.write_u32(CFW_KILLSW_FAULT_VA, fault);
    }

    fn set_ui_state(&mut self, st: Gr4UiState) {
        self.uc
            .mem_write(u64::from(GR4_UI_STATE_VA), &st.to_le_bytes())
            .expect("write ui state");
    }

    fn get_ui_state(&self) -> Gr4UiState {
        let mut buf = [0u8; GR4_UI_STATE_LEN];
        self.uc
            .mem_read(u64::from(GR4_UI_STATE_VA), &mut buf)
            .expect("read ui state");
        Gr4UiState::from_le_bytes(buf)
    }

    fn write_u32(&mut self, va: u32, v: u32) {
        self.uc
            .mem_write(u64::from(va), &v.to_le_bytes())
            .expect("write u32");
    }

    fn write_u16(&mut self, va: u32, v: u16) {
        self.uc
            .mem_write(u64::from(va), &v.to_le_bytes())
            .expect("write u16");
    }

    fn write_u8(&mut self, va: u32, v: u8) {
        self.uc.mem_write(u64::from(va), &[v]).expect("write u8");
    }

    fn read_u32(&self, va: u32) -> u32 {
        let mut b = [0u8; 4];
        self.uc.mem_read(u64::from(va), &mut b).expect("read u32");
        u32::from_le_bytes(b)
    }

    fn read_u8(&self, va: u32) -> u8 {
        let mut b = [0u8; 1];
        self.uc.mem_read(u64::from(va), &mut b).expect("read u8");
        b[0]
    }

    fn zero(&mut self, va: u32, len: usize) {
        self.uc
            .mem_write(u64::from(va), &vec![0u8; len])
            .expect("zero mem");
    }

    fn reg(&self, r: RegisterARM) -> u32 {
        self.uc.reg_read(r).expect("reg_read") as u32
    }

    fn set_reg(&mut self, r: RegisterARM, v: u32) {
        self.uc.reg_write(r, u64::from(v)).expect("reg_write");
    }

    fn seed_aapcs(&mut self, args: [u32; 4]) {
        self.set_reg(RegisterARM::R0, args[0]);
        self.set_reg(RegisterARM::R1, args[1]);
        self.set_reg(RegisterARM::R2, args[2]);
        self.set_reg(RegisterARM::R3, args[3]);
        for (r, s) in CALLEE_REGS.iter().zip(CALLEE_SAVED_GPR_SENTINELS) {
            self.set_reg(*r, s);
        }
        self.set_reg(RegisterARM::SP, STACK_TOP_VA);
        self.set_reg(RegisterARM::LR, RETURN_VA);
        // SVC mode (0x13), ARM state, IRQ/FIQ masked, flags cleared.
        self.set_reg(RegisterARM::CPSR, 0x0000_01d3);
    }

    fn assert_callee_saved(&self, ctx: &str) {
        for (r, s) in CALLEE_REGS.iter().zip(CALLEE_SAVED_GPR_SENTINELS) {
            assert_eq!(self.reg(*r), s, "{ctx}: callee-saved {r:?} clobbered");
        }
        assert_eq!(self.reg(RegisterARM::SP), STACK_TOP_VA, "{ctx}: sp drift");
    }

    fn run_until(&mut self, entry: u32, until: u32, max_steps: usize) -> Result<u32, uc_error> {
        let mut pc = entry;
        for _ in 0..max_steps {
            self.trace.borrow_mut().hit_bp = None;
            if pc == until {
                return Ok(pc);
            }
            self.uc
                .emu_start(u64::from(pc), u64::from(until), 0, 200_000)?;
            let hit = self.trace.borrow_mut().hit_bp.take();
            let Some(bp) = hit else {
                let stop = self.reg(RegisterARM::PC);
                assert_eq!(
                    stop, until,
                    "unexpected stop at {stop:#010x} (expected {until:#010x}, entry={entry:#010x})"
                );
                return Ok(stop);
            };
            let rec = CallRecord {
                va: bp,
                r0: self.reg(RegisterARM::R0),
                r1: self.reg(RegisterARM::R1),
                r2: self.reg(RegisterARM::R2),
                r3: self.reg(RegisterARM::R3),
                sp: self.reg(RegisterARM::SP),
            };
            assert!(
                rec.sp.is_multiple_of(8),
                "unaligned sp={:#010x} at bp={bp:#010x}",
                rec.sp
            );
            self.calls.push(rec);
            let mut handler = self.handlers.remove(&bp).expect("registered bp handler");
            let action = handler(&mut self.uc, rec);
            self.handlers.insert(bp, handler);
            match action {
                BpAction::Return(ret) => {
                    self.set_reg(RegisterARM::R0, ret);
                    pc = self.reg(RegisterARM::LR);
                }
                BpAction::Stop => return Ok(bp),
                BpAction::Continue => {
                    self.trace.borrow_mut().skip_once = Some(bp);
                    pc = bp;
                }
            }
        }
        panic!("exceeded max_steps={max_steps} starting from {entry:#010x}");
    }

    fn writes(&self) -> Vec<MemWrite> {
        self.trace.borrow().writes.clone()
    }

    fn ui_state_reads(&self) -> usize {
        self.trace.borrow().ui_state_reads
    }

    fn call_vas(&self) -> Vec<u32> {
        self.calls.iter().map(|c| c.va).collect()
    }
}

fn configure_vfp<D>(uc: &mut Unicorn<'_, D>, enable: bool) {
    let nsacr_val = if enable { 0x0000_0c00 } else { 0 };
    for sec in [0u32, 1u32] {
        let _ = uc.reg_write_arm_coproc(&RegisterARMCP {
            cp: 15,
            is64: 0,
            sec,
            crn: 1,
            crm: 1,
            opc1: 0,
            opc2: 2,
            val: nsacr_val,
        });
    }
    let boot_va = u64::from(SENTINEL_PAGE_VA + 0x100);
    let insns: &[u32] = if enable {
        &[
            0xee11_0f50, // mrc p15, 0, r0, c1, c0, 2
            0xe380_060f, // orr r0, r0, #0x00f00000
            0xe3c0_0103, // bic r0, r0, #0xc0000000
            0xee01_0f50, // mcr p15, 0, r0, c1, c0, 2
            0xf57f_f06f, // isb sy
            0xe3a0_1101, // mov r1, #0x40000000
            0xeee8_1a10, // vmsr fpexc, r1
        ]
    } else {
        &[
            0xee11_0f50, // mrc p15, 0, r0, c1, c0, 2
            0xe3c0_060f, // bic r0, r0, #0x00f00000
            0xee01_0f50, // mcr p15, 0, r0, c1, c0, 2
            0xf57f_f06f, // isb sy
        ]
    };
    let mut bytes = Vec::with_capacity(insns.len() * 4);
    for w in insns {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    uc.mem_write(boot_va, &bytes).expect("write vfp stub");
    uc.reg_write(RegisterARM::CPSR, 0x0000_01d3).expect("cpsr");
    uc.emu_start(boot_va, boot_va + bytes.len() as u64, 0, 64)
        .expect("configure vfp");
}

fn resolve_fw_dir() -> Option<PathBuf> {
    let dir = firmware_dir_from_env();
    match dir {
        Some(d) => {
            if d.join("gr4_full.bin").is_file() {
                Some(d)
            } else if d.join("unpacked").join("gr4_full.bin").is_file() {
                Some(d.join("unpacked"))
            } else {
                panic!(
                    "{GR_FW_DIR_ENV}={} does not contain gr4_full.bin",
                    d.display()
                );
            }
        }
        None => {
            assert_ne!(
                std::env::var("GR4_REQUIRE_FW").as_deref(),
                Ok("1"),
                "GR4_REQUIRE_FW=1 but {GR_FW_DIR_ENV} is unset"
            );
            None
        }
    }
}

fn load_real_rtos() -> Option<&'static A7RtosImage> {
    static IMG: OnceLock<A7RtosImage> = OnceLock::new();
    let dir = resolve_fw_dir()?;
    Some(IMG.get_or_init(|| {
        A7RtosImage::load_from_dir(FirmwareModel::Gr4V121, &dir).expect("load GR4 v1.21 RTOS")
    }))
}

fn patched_rtos(stock: &[u8], hunks: &[UiRtosHunk]) -> Vec<u8> {
    let mut buf = stock.to_vec();
    apply_ui_hunks(&mut buf, hunks).expect("apply UI hunks");
    let rv_off = (GR4_RECOVERY_VENEERS_VA - GR4_V121_RTOS_BASE_VA) as usize;
    buf[rv_off..rv_off + GR4_RECOVERY_VENEERS_BYTES.len()]
        .copy_from_slice(&GR4_RECOVERY_VENEERS_BYTES);
    buf
}

fn make_synthetic_stock_rtos() -> Vec<u8> {
    let mut buf = vec![0u8; GR4_V121_RTOS_SIZE as usize];
    for h in GR4_UI_HUNKS {
        let o = h.rtos_offset();
        buf[o..o + 4].copy_from_slice(&h.expected_stock);
    }
    // Second instruction of UI-T2-02 stock sequence (`mov r0, #100` at 0x5327_3e0c)
    // so stock-vs-patched comparison stops at 0x5327_3e10 identically.
    let o = (0x5327_3e0c - GR4_V121_RTOS_BASE_VA) as usize;
    buf[o..o + 4].copy_from_slice(&0xe3a0_0064u32.to_le_bytes());
    buf
}

struct HookProbe {
    id: &'static str,
    stock_target: u32,
    args: [u32; 4],
}

const ALL_22_PROBES: [HookProbe; 22] = [
    HookProbe {
        id: "UI-T1-01a",
        stock_target: 0x5319_04e4,
        args: [OBJ_BASE_VA, 0x11, 0x22, 0x33],
    },
    HookProbe {
        id: "UI-T1-01b",
        stock_target: 0x5319_05b8,
        args: [OBJ_BASE_VA, OBJ_BASE_VA + 0x400, 0x22, 0x33],
    },
    HookProbe {
        id: "UI-T1-02a",
        stock_target: 0x5326_b7d4,
        args: [OBJ_BASE_VA, 0x11, 0x22, 0x33],
    },
    HookProbe {
        id: "UI-T1-02b",
        stock_target: 0x5326_b7ac,
        args: [OBJ_BASE_VA, 0x11, 0x22, 0x33],
    },
    HookProbe {
        id: "UI-T1-03",
        stock_target: 0x531b_b22c,
        args: [0x10, 0x11, 0x22, 0x99],
    },
    HookProbe {
        id: "UI-T1-04",
        stock_target: 0x5326_1a4c,
        args: [OBJ_BASE_VA, 2000, OBJ_BASE_VA + 0x200, 0x33],
    },
    HookProbe {
        id: "UI-T1-05",
        stock_target: 0x5329_f668,
        args: [OBJ_BASE_VA, 0x11, 0x22, 0x33],
    },
    HookProbe {
        id: "UI-T1-06",
        stock_target: 0x535a_cd90,
        args: [OBJ_BASE_VA, OBJ_BASE_VA + 0x200, 0x77, 0x33],
    },
    HookProbe {
        id: "UI-T1-07",
        stock_target: 0x5326_1a4c,
        args: [OBJ_BASE_VA + 0x300, 8, OBJ_BASE_VA, 0x33],
    },
    HookProbe {
        id: "UI-T1-08a",
        stock_target: 0x5390_a920,
        args: [100, 0x11, 0x22, 0x33],
    },
    HookProbe {
        id: "UI-T1-08b",
        stock_target: 0x5390_a920,
        args: [100, 0x11, 0x22, 0x33],
    },
    HookProbe {
        id: "UI-T1-09",
        stock_target: 0x5390_a920,
        args: [100, 0x11, 0x22, 0x33],
    },
    HookProbe {
        id: "UI-T1-10",
        stock_target: 0x5390_a920,
        args: [100, 0x11, 0x22, 0x33],
    },
    HookProbe {
        id: "UI-T1-11a",
        stock_target: 0x5390_a920,
        args: [100, 0x11, 0x22, 0x33],
    },
    HookProbe {
        id: "UI-T1-11b",
        stock_target: 0x5390_a920,
        args: [100, 0x11, 0x22, 0x33],
    },
    HookProbe {
        id: "UI-T2-01",
        stock_target: 0x5326_1a4c,
        args: [OBJ_BASE_VA, 50, OBJ_BASE_VA + 0x200, 0x33],
    },
    HookProbe {
        id: "UI-T2-02",
        stock_target: 0x5327_3e10,
        args: [0x99, 0, 2, OBJ_BASE_VA],
    },
    HookProbe {
        id: "UI-T2-03a",
        stock_target: 0x5327_70ac,
        args: [0x99, 0, 0x22, 0x33],
    },
    HookProbe {
        id: "UI-T2-03b",
        stock_target: 0x5326_1a4c,
        args: [OBJ_BASE_VA, 300, OBJ_BASE_VA + 4, 0x33],
    },
    HookProbe {
        id: "UI-T2-04",
        stock_target: 0x5390_a920,
        args: [16, 0x11, 0x22, 0x33],
    },
    HookProbe {
        id: "UI-T2-05",
        stock_target: 0x5390_a920,
        args: [1000, 0x11, 0x22, 0x33],
    },
    HookProbe {
        id: "UI-T2-06",
        stock_target: 0x5326_1a4c,
        args: [OBJ_BASE_VA, 2000, OBJ_BASE_VA + 0x158, 0x33],
    },
];

fn verify_all_22_killswitch_off(stock: &[u8]) {
    let patched = patched_rtos(stock, &GR4_UI_HUNKS);
    let mut stock_emu = UiEmu::new(stock, EmuOpts::default());
    let mut patch_emu = UiEmu::new(&patched, EmuOpts::default());

    for emu in [&mut stock_emu, &mut patch_emu] {
        for p in &ALL_22_PROBES {
            let h = hunk_by_id(p.id).expect("hunk");
            match h.kind {
                UiHunkKind::Branch => emu.stop_at(p.stock_target),
                UiHunkKind::BranchLink | UiHunkKind::VtableWord => {
                    emu.stub_ret(p.stock_target, 0x1234_5678);
                }
            }
        }
        // Guard alternate ON-path targets so an unexpected branch stops immediately.
        for alt in [
            0x5318_408c,
            0x5326_b82c,
            0x5326_b7fc,
            0x531b_b1a8,
            0x5375_2db8,
            0x5392_28fc,
            0x5374_bea0,
        ] {
            emu.stop_at(alt);
        }
    }

    let mut stale = Gr4UiState::armed(UI_F_ALL_MASK);
    stale.lpm_bl_only = 1;
    stale.ul_queued = 1;
    stale.slv_dirty = 1;

    // (label, killsw_magic, killsw_flags, killsw_fault, ui_state, expect_zero_state_reads)
    let modes = [
        ("killsw_zero_stale", 0, 0, 0, stale, true),
        (
            "killsw_wrong_endian_le",
            0x3134_5247,
            CFW_UI_T2_REQUIRED_MASK,
            0,
            stale,
            true,
        ),
        (
            "missing_master_b31",
            CFW_BOOT_MAGIC,
            CFW_FLAG_INSTANT_UI | CFW_FLAG_INSTANT_UI_T2,
            0,
            stale,
            true,
        ),
        (
            "missing_ui_b20",
            CFW_BOOT_MAGIC,
            CFW_FLAG_MASTER_ARMED | CFW_FLAG_INSTANT_UI_T2,
            0,
            stale,
            true,
        ),
        (
            "fault_ui_b20",
            CFW_BOOT_MAGIC,
            CFW_UI_T2_REQUIRED_MASK,
            CFW_FAULT_INSTANT_UI,
            stale,
            true,
        ),
        (
            "fault_master_b31",
            CFW_BOOT_MAGIC,
            CFW_UI_T2_REQUIRED_MASK,
            CFW_FLAG_MASTER_ARMED,
            stale,
            true,
        ),
        (
            "ui_magic_zero",
            CFW_BOOT_MAGIC,
            CFW_UI_T2_REQUIRED_MASK,
            0,
            Gr4UiState { magic: 0, ..stale },
            false,
        ),
        (
            "ui_flags_zero_clean",
            CFW_BOOT_MAGIC,
            CFW_UI_T2_REQUIRED_MASK,
            0,
            Gr4UiState::armed(0),
            false,
        ),
    ];

    for (label, km, kf, kflt, ui_st, zero_reads) in modes {
        for p in &ALL_22_PROBES {
            let h = hunk_by_id(p.id).expect("hunk");
            let mut results = Vec::with_capacity(2);
            for (is_patched, emu) in [(false, &mut stock_emu), (true, &mut patch_emu)] {
                emu.zero(OBJ_BASE_VA, 0x800);
                // Custom non-default ScrollListView/View durations to prove zero unwanted restore.
                emu.write_u32(OBJ_BASE_VA + 0xac, 77);
                emu.write_u32(OBJ_BASE_VA + 0x14c, 33);
                emu.set_killsw(km, kf, kflt);
                emu.set_ui_state(ui_st);
                emu.seed_aapcs(p.args);
                emu.clear_trace();

                let (entry, until) = match h.kind {
                    UiHunkKind::VtableWord => (emu.read_u32(h.va), RETURN_VA),
                    UiHunkKind::BranchLink => (h.va, h.va + 4),
                    UiHunkKind::Branch => (h.va, p.stock_target),
                };
                let stop = emu
                    .run_until(entry, until, 16)
                    .unwrap_or_else(|e| panic!("{label}/{}/patched={is_patched}: {e:?}", p.id));
                assert_eq!(stop, until, "{label}/{}/patched={is_patched}", p.id);
                emu.assert_callee_saved(&format!("{label}/{}", p.id));
                assert!(
                    emu.writes().is_empty(),
                    "{label}/{}: unexpected writes {:?}",
                    p.id,
                    emu.writes()
                );
                assert_eq!(
                    emu.get_ui_state(),
                    ui_st,
                    "{label}/{}: ui_state mutated",
                    p.id
                );
                if is_patched && zero_reads {
                    assert_eq!(
                        emu.ui_state_reads(),
                        0,
                        "{label}/{}: read GR4_UI_STATE while CFW_KILLSW off",
                        p.id
                    );
                }
                let r0_3 = [
                    emu.reg(RegisterARM::R0),
                    emu.reg(RegisterARM::R1),
                    emu.reg(RegisterARM::R2),
                    emu.reg(RegisterARM::R3),
                ];
                let lr = emu.reg(RegisterARM::LR);
                let r12 = emu.reg(RegisterARM::R12);
                results.push((emu.calls.clone(), r0_3, lr, r12));
            }
            let (sc, sr, slr, sr12) = &results[0];
            let (pc, pr, plr, pr12) = &results[1];
            if h.id == "UI-T1-01a" {
                // ui_ul_onstart wraps `bl stock_ul_onstart` in `push {r4, lr}` (8B-aligned)
                // and restores `r4`/`sp` on return (verified by assert_callee_saved above).
                assert_eq!(pc.len(), 1);
                assert_eq!(sc.len(), 1);
                assert_eq!(
                    (pc[0].va, pc[0].r0, pc[0].r1, pc[0].r2, pc[0].r3, pc[0].sp),
                    (
                        sc[0].va,
                        sc[0].r0,
                        sc[0].r1,
                        sc[0].r2,
                        sc[0].r3,
                        sc[0].sp - 8
                    ),
                    "{label}/UI-T1-01a: call trace differs from stock"
                );
            } else {
                assert_eq!(pc, sc, "{label}/{}: call trace differs from stock", p.id);
            }
            assert_eq!(pr[0], sr[0], "{label}/{}: r0 differs", p.id);
            if h.kind == UiHunkKind::Branch {
                assert_eq!(pr, sr, "{label}/{}: r0..r3 differ on B hook", p.id);
                assert_eq!(plr, slr, "{label}/{}: lr differs on B hook", p.id);
                if p.id == "UI-T2-02" {
                    assert_eq!(pr12, sr12, "{label}/UI-T2-02: r12 differs");
                    assert_eq!(*pr12, 280);
                    assert_eq!(pr[0], 100);
                }
            } else if h.id != "UI-T1-01a" {
                assert_eq!(pr, sr, "{label}/{}: r0..r3 differ", p.id);
                assert_eq!(plr, slr, "{label}/{}: lr differs", p.id);
            }
        }
    }
}

fn verify_fault_gates(rtos: &[u8]) {
    let mut emu = UiEmu::new(rtos, EmuOpts::default());
    let run_probe = |emu: &mut UiEmu, insn: u32, r0: u32| -> Result<(), uc_error> {
        emu.uc
            .mem_write(u64::from(PROBE_VA), &insn.to_le_bytes())
            .expect("write probe");
        emu.set_reg(RegisterARM::R0, r0);
        emu.set_reg(RegisterARM::R1, 0xdead_beef);
        emu.set_reg(RegisterARM::CPSR, 0x0000_01d3);
        emu.uc
            .emu_start(u64::from(PROBE_VA), u64::from(PROBE_VA + 4), 0, 4)
    };

    // AP=6 RO: `str r1, [r0]` into cave and RTOS must fault WRITE_PROT.
    assert_eq!(
        run_probe(&mut emu, 0xe580_1000, GR4_UI_CAVE_VA),
        Err(uc_error::WRITE_PROT)
    );
    assert_eq!(
        run_probe(&mut emu, 0xe580_1000, 0x531b_b228),
        Err(uc_error::WRITE_PROT)
    );

    // IMAGE1 (0x5d8a_0000..0x8000_0000) completely unmapped (incl. legacy 0x5f13_f400).
    for va in [0x5d8a_0000, 0x5f13_f400, 0x7fff_fffc] {
        assert_eq!(
            run_probe(&mut emu, 0xe590_1000, va), // ldr r1, [r0]
            Err(uc_error::READ_UNMAPPED),
            "IMAGE1 read at {va:#x}"
        );
        assert_eq!(
            run_probe(&mut emu, 0xe580_1000, va), // str r1, [r0]
            Err(uc_error::WRITE_UNMAPPED),
            "IMAGE1 write at {va:#x}"
        );
    }

    // CPACR = 0: `vmov.f64 d0, #1.0` (0xeeb7_0b00) must trap (UNDEF exception).
    let vfp_res = run_probe(&mut emu, 0xeeb7_0b00, 0);
    assert!(vfp_res.is_err(), "expected VFP trap with CPACR=0, got Ok");

    // With GR4_UI_STATE completely unmapped, CFW_KILLSW == 0 returns 0 without faulting.
    let mut no_state = UiEmu::new(
        rtos,
        EmuOpts {
            map_cave: true,
            map_ui_state: false,
            enable_vfp: false,
        },
    );
    no_state.set_killsw(0, 0, 0);
    no_state.seed_aapcs([1, 2, 3, 4]);
    no_state
        .run_until(GR4_UI_CAVE_VA, RETURN_VA, 4)
        .expect("ui_read_flags with unmapped state");
    assert_eq!(no_state.reg(RegisterARM::R12), 0);
    no_state.assert_callee_saved("no_state");
}

#[test]
fn synthetic_uc_ui_00_all_22_hunks_killswitch_off_and_on() {
    let stock = make_synthetic_stock_rtos();
    verify_all_22_killswitch_off(&stock);

    let patched = patched_rtos(&stock, &GR4_UI_HUNKS);
    let mut emu = UiEmu::new(&patched, EmuOpts::default());
    emu.stub_ret(0x5319_04e4, 0);
    emu.stub_ret(0x5319_05b8, 9);
    emu.stub_ret(0x5318_408c, 0);
    emu.stub_ret(0x5326_b82c, 0);
    emu.stub_ret(0x5326_b7fc, 0);
    emu.stub_ret(0x5326_b7d4, 0);
    emu.stub_ret(0x5326_b7ac, 0);
    emu.stub_ret(0x5326_1a4c, 42);
    emu.stub_ret(0x5329_f668, 0);
    emu.stub_ret(0x5390_a920, 0);
    emu.stop_at(0x531b_b1a8);
    emu.stop_at(0x531b_b22c);
    emu.stop_at(0x535a_cd90);
    emu.stop_at(0x5327_3e10);
    emu.stop_at(0x5327_70ac);

    // T1-only (b20 set, b21 clear) and fault.b21 both mask out T2 while keeping T1 active.
    for (flags, fault) in [
        (CFW_UI_T1_REQUIRED_MASK, 0),
        (CFW_UI_T2_REQUIRED_MASK, CFW_FAULT_INSTANT_UI_T2),
    ] {
        emu.set_killsw(CFW_BOOT_MAGIC, flags, fault);
        emu.set_ui_state(Gr4UiState::armed(UI_F_ALL_MASK));
        emu.seed_aapcs([OBJ_BASE_VA, 2000, OBJ_BASE_VA + 0x100, 0]);
        emu.clear_trace();
        let h_t1 = hunk_by_id("UI-T1-04").unwrap();
        emu.run_until(h_t1.va, h_t1.va + 4, 8).unwrap();
        assert_eq!(emu.calls[0].r1, 1, "T1 active");

        emu.seed_aapcs([OBJ_BASE_VA, 50, OBJ_BASE_VA + 0x100, 0]);
        emu.clear_trace();
        let h_t2 = hunk_by_id("UI-T2-01").unwrap();
        emu.run_until(h_t2.va, h_t2.va + 4, 8).unwrap();
        assert_eq!(emu.calls[0].r1, 50, "T2 masked off without active b21");
    }

    // Full T1 + T2 armed smoke across representative shims (incl. latches & B hooks).
    emu.set_killsw(CFW_BOOT_MAGIC, CFW_UI_T2_REQUIRED_MASK, 0);
    emu.set_ui_state(Gr4UiState::armed(UI_F_ALL_MASK));

    // UL onstart -> latches ul_queued=1, onevent suppresses stock_ul_onevent.
    let ul_on = emu.read_u32(hunk_by_id("UI-T1-01a").unwrap().va);
    let ul_ev = emu.read_u32(hunk_by_id("UI-T1-01b").unwrap().va);
    emu.seed_aapcs([OBJ_BASE_VA, 0, 0, 0]);
    emu.clear_trace();
    emu.run_until(ul_on, RETURN_VA, 8).unwrap();
    assert_eq!(emu.call_vas(), vec![0x5319_04e4, 0x5318_408c]);
    assert_eq!(emu.calls[1].r1, 0x0800_0000);
    assert_eq!(emu.calls[1].r2, 0x1000_0000);
    assert_eq!(emu.read_u8(GR4_UI_STATE_UL_QUEUED_VA), 1);
    emu.seed_aapcs([OBJ_BASE_VA, OBJ_BASE_VA + 0x100, 0, 0]);
    emu.clear_trace();
    emu.run_until(ul_ev, RETURN_VA, 8).unwrap();
    assert!(emu.calls.is_empty());
    assert_eq!(emu.reg(RegisterARM::R0), 0);

    // LPM enter (DISPOFF, latch=1) -> clear flags mid-sleep -> wake (DISPON, latch=0).
    let lpm_in = hunk_by_id("UI-T1-02a").unwrap().va;
    let lpm_out = hunk_by_id("UI-T1-02b").unwrap().va;
    emu.seed_aapcs([OBJ_BASE_VA, 0, 0, 0]);
    emu.clear_trace();
    emu.run_until(lpm_in, lpm_in + 4, 8).unwrap();
    assert_eq!(emu.call_vas(), vec![0x5326_b82c]);
    assert_eq!(emu.read_u8(GR4_UI_STATE_LPM_BL_ONLY_VA), 1);
    emu.write_u32(GR4_UI_STATE_FLAGS_VA, 0);
    emu.seed_aapcs([OBJ_BASE_VA, 0, 0, 0]);
    emu.clear_trace();
    emu.run_until(lpm_out, lpm_out + 4, 8).unwrap();
    assert_eq!(emu.call_vas(), vec![0x5326_b7fc]);
    assert_eq!(emu.read_u8(GR4_UI_STATE_LPM_BL_ONLY_VA), 0);

    // GoodBye, View, PlaybackSingle, Repeat, Touch, QV, LVP, HT.
    emu.write_u32(GR4_UI_STATE_FLAGS_VA, UI_F_ALL_MASK);
    emu.seed_aapcs([0, 0, 0, 0]);
    emu.clear_trace();
    assert_eq!(
        emu.run_until(0x531b_b228, 0x531b_b1a8, 4).unwrap(),
        0x531b_b1a8
    );
    assert_eq!(emu.reg(RegisterARM::LR), RETURN_VA);

    emu.write_u32(OBJ_BASE_VA + 0xac, 48);
    emu.seed_aapcs([OBJ_BASE_VA, 0x55, 0, 0]);
    emu.run_until(0x535a_cd8c, 0x535a_cd90, 4).unwrap();
    assert_eq!(emu.reg(RegisterARM::R2), 0);

    emu.seed_aapcs([OBJ_BASE_VA, 0, 0, 0]);
    emu.clear_trace();
    emu.run_until(0x5319_5aa0, 0x5319_5aa4, 4).unwrap();
    assert_eq!(emu.reg(RegisterARM::R0), 1);
    assert!(emu.calls.is_empty());

    emu.seed_aapcs([0, 0, 2, OBJ_BASE_VA]);
    emu.run_until(0x5327_3e08, 0x5327_3e10, 4).unwrap();
    assert_eq!(
        (emu.reg(RegisterARM::R12), emu.reg(RegisterARM::R0)),
        (180, 50)
    );

    emu.seed_aapcs([0, 0, 0, 0]);
    emu.run_until(0x5327_70a8, 0x5327_70ac, 4).unwrap();
    assert_eq!(emu.reg(RegisterARM::R0), 179);

    for (va, in_ms, exp_ms) in [
        (0x5327_3254, 50, 20),
        (0x5327_70e8, 300, 180),
        (0x531e_b7c8, 100, 100),
        (0x531e_b7c8, 250, 250),
        (0x531e_b7c8, 500, 250),
        (0x531e_b7c8, 2000, 250),
    ] {
        emu.seed_aapcs([OBJ_BASE_VA, in_ms, OBJ_BASE_VA, 0]);
        emu.clear_trace();
        emu.run_until(va, va + 4, 4).unwrap();
        assert_eq!(emu.calls[0].r1, exp_ms, "va={va:#x} in={in_ms}");
    }
    for (va, exp_ms) in [(0x5366_48b8, 5), (0x535b_2718, 10), (0x535b_2a80, 10)] {
        emu.seed_aapcs([100, 0, 0, 0]);
        emu.clear_trace();
        emu.run_until(va, va + 4, 4).unwrap();
        assert_eq!(emu.calls[0].r0, exp_ms, "va={va:#x}");
    }

    // ScrollListView slv_dirty: enable -> 1/1/1, disable -> 24/48 on 2 instances.
    let s1 = OBJ_BASE_VA + 0x1000;
    let s2 = OBJ_BASE_VA + 0x2000;
    for s in [s1, s2] {
        emu.seed_aapcs([OBJ_BASE_VA, 8, s, 0]);
        emu.clear_trace();
        emu.run_until(0x5359_5160, 0x5359_5164, 4).unwrap();
        assert_eq!(emu.calls[0].r1, 1);
        assert_eq!((emu.read_u32(s + 0x14c), emu.read_u32(s + 0xac)), (1, 1));
    }
    assert_eq!(emu.read_u8(GR4_UI_STATE_SLV_DIRTY_VA), 1);
    emu.write_u32(GR4_UI_STATE_FLAGS_VA, 0);
    for s in [s1, s2] {
        emu.seed_aapcs([OBJ_BASE_VA, 8, s, 0]);
        emu.clear_trace();
        emu.run_until(0x5359_5160, 0x5359_5164, 4).unwrap();
        assert_eq!(emu.calls[0].r1, 8);
        assert_eq!((emu.read_u32(s + 0x14c), emu.read_u32(s + 0xac)), (24, 48));
    }

    // Tier counts sanity.
    assert_eq!(
        GR4_UI_HUNKS
            .iter()
            .filter(|h| h.tier == UiTier::Tier1)
            .count(),
        15
    );
}

#[test]
fn synthetic_uc_ui_12_ap6_ro_cpacr0_and_image1_fault_gates() {
    let stock = make_synthetic_stock_rtos();
    let patched = patched_rtos(&stock, &GR4_UI_HUNKS);
    verify_fault_gates(&patched);
}

#[test]
fn uc_ui_00_real_v121_all_22_hooks_killswitch_off_parity() {
    let Some(img) = load_real_rtos() else { return };
    verify_all_22_killswitch_off(img.bytes());
}

#[test]
fn uc_ui_00b_real_v121_boot_mode6_recovery_and_updater_lpm() {
    let Some(img) = load_real_rtos() else { return };
    let patched = patched_rtos(img.bytes(), &GR4_UI_HUNKS);
    let mut emu = UiEmu::new(&patched, EmuOpts::default());

    // (a) Warm-reboot: poison CFW_KILLSW and GR4_UI_STATE, run literal stock
    // .data copy 0x5300_038c..0x5300_03a8, then verify Controller::0x531845c8
    // (0x53184614 -> 0x53273dec) + all 7 shared-APP hooks stay 100% stock.
    let mut stale = Gr4UiState::armed(UI_F_ALL_MASK);
    stale.lpm_bl_only = 1;
    stale.ul_queued = 1;
    stale.slv_dirty = 1;
    emu.set_killsw(CFW_BOOT_MAGIC, CFW_UI_T2_REQUIRED_MASK, 0);
    emu.set_ui_state(stale);
    emu.seed_aapcs([0, 0, 0, 0]);
    emu.run_until(0x5300_038c, 0x5300_03a8, 4)
        .expect("stock .data copy");
    assert_eq!(emu.read_u32(CFW_KILLSW_MAGIC_VA), 0);
    assert_eq!(emu.read_u32(CFW_KILLSW_FLAGS_VA), 0);
    assert_eq!(emu.read_u32(CFW_KILLSW_FAULT_VA), 0);

    let ctrl = OBJ_BASE_VA;
    let vt = OBJ_BASE_VA + 0x1000;
    let app_model = OBJ_BASE_VA + 0x2000;
    let sub_model = OBJ_BASE_VA + 0x3000;
    let sw_model = OBJ_BASE_VA + 0x4000;
    emu.stub_ret(0x5324_0cac, app_model);
    emu.stub_ret(0x5324_0d00, sub_model);
    emu.stub_ret(0x5324_3ca8, 0);
    emu.stub_ret(0x5324_1120, sw_model);
    emu.stub_ret(0x5318_458c, 0);
    emu.stub_ret(0x5324_0f40, sub_model);
    emu.stub_ret(0x5326_1a4c, 7);
    emu.stop_at(0x531b_b22c);
    emu.stop_at(0x535a_cd90);
    emu.stop_at(0x5327_70ac);

    for boot_mode in [5u32, 6, 7, 10] {
        assert!(is_recovery_boot_mode(boot_mode));
        // Test both stale (before boot-gate wipe) and zeroed (after boot-gate wipe).
        for st in [stale, Gr4UiState::ZEROED] {
            emu.set_ui_state(st);
            emu.zero(ctrl, 0x400);
            emu.zero(sw_model, 0x800);
            emu.write_u32(ctrl, vt);
            emu.write_u32(vt + 0x20, 0x5318_3dfc);
            for off in [0x724, 0x734, 0x744] {
                emu.write_u16(sw_model + off, 0x189);
            }
            emu.seed_aapcs([ctrl, 0, 0, 0]);
            emu.clear_trace();
            emu.run_until(0x5318_45c8, RETURN_VA, 32).unwrap();
            assert_eq!(emu.read_u32(sw_model + 0x500), 280);
            assert_eq!(emu.read_u32(sw_model + 0x504), 100);
            assert_eq!(emu.ui_state_reads(), 0);

            // Remaining 6 shared-APP hooks: T1-03, T1-06, T1-07, T2-01, T2-03a, T2-03b.
            emu.seed_aapcs([0, 0, 0, 0]);
            emu.run_until(0x531b_b228, 0x531b_b22c, 4).unwrap();
            assert_eq!(emu.reg(RegisterARM::R3), 1);

            emu.write_u32(ctrl + 0xac, 64);
            emu.write_u32(ctrl + 0x14c, 32);
            emu.seed_aapcs([ctrl, 0, 0, 0]);
            emu.run_until(0x535a_cd8c, 0x535a_cd90, 4).unwrap();
            assert_eq!(emu.reg(RegisterARM::R2), 64);

            emu.seed_aapcs([sub_model, 8, ctrl, 0]);
            emu.clear_trace();
            emu.run_until(0x5359_5160, 0x5359_5164, 4).unwrap();
            assert_eq!(emu.calls[0].r1, 8);
            assert_eq!(
                (emu.read_u32(ctrl + 0x14c), emu.read_u32(ctrl + 0xac)),
                (32, 64)
            );

            emu.seed_aapcs([sub_model, 50, ctrl, 0]);
            emu.clear_trace();
            emu.run_until(0x5327_3254, 0x5327_3258, 4).unwrap();
            assert_eq!(emu.calls[0].r1, 50);

            emu.seed_aapcs([0, 0, 0, 0]);
            emu.run_until(0x5327_70a8, 0x5327_70ac, 4).unwrap();
            assert_eq!(emu.reg(RegisterARM::R0), 299);

            emu.seed_aapcs([sub_model, 300, ctrl, 0]);
            emu.clear_trace();
            emu.run_until(0x5327_70e8, 0x5327_70ec, 4).unwrap();
            assert_eq!(emu.calls[0].r1, 300);
        }
    }

    // (b) 0x5444_0000 UNMAPPED with ALL 22 UI hooks patched: the 9 mode-6-reachable
    // hooks now route through in-stock-span recovery veneers (F1/R1) and the 13
    // unreachable hooks are never executed during mode-6 recovery/updater boot.
    let safe_hunks: Vec<UiRtosHunk> = hunks_boot_mode6_unreachable().copied().collect();
    assert_eq!(safe_hunks.len(), 13);
    let all_patched_rtos = patched_rtos(img.bytes(), &GR4_UI_HUNKS);
    let mut unmapped = UiEmu::new(
        &all_patched_rtos,
        EmuOpts {
            map_cave: false,
            map_ui_state: true,
            enable_vfp: false,
        },
    );
    let boot_util = OBJ_BASE_VA + 0x5000;
    let shutdown_m = OBJ_BASE_VA + 0x6000;
    for fn_va in [
        0x53aa_38b8,
        0x53aa_3d54,
        0x53aa_45e0,
        0x5318_3a70,
        0x53aa_3f0c,
        0x53aa_2a68,
        0x53aa_30cc,
        0x53aa_3198,
        0x53aa_3ffc,
        0x5392_597c,
        0x5318_4428,
        0x5359_1bac,
        0x5359_1afc,
        0x5359_aa2c,
        0x5326_c6f4,
        0x5324_3ca8,
        0x5318_458c,
    ] {
        unmapped.stub_ret(fn_va, 0);
    }
    unmapped.stub_ret(0x5324_0cac, app_model);
    unmapped.stub_ret(0x5324_0d00, sub_model);
    unmapped.stub_ret(0x5324_1120, sw_model);
    unmapped.stub_ret(0x5324_0ee0, shutdown_m);
    unmapped.stub_ret(0x5324_10c0, sub_model);
    unmapped.stub_ret(0x5324_0e20, sub_model);
    unmapped.stub_ret(0x5325_ed04, 1);
    unmapped.stub_ret(0x5326_067c, 1);

    // C_Entry boot_mode == 6 spawns only APP (0x5318_3a70), never faults into 0x5444_0000.
    unmapped.seed_aapcs([0, 0, 6, 0]);
    unmapped.set_reg(RegisterARM::R4, boot_util);
    unmapped.clear_trace();
    unmapped
        .run_until(0x53aa_20c8, 0x53aa_2078, 32)
        .expect("C_Entry boot_mode 6");
    assert!(unmapped.call_vas().contains(&0x5318_3a70));

    // Controller::0x531845c8 (shared APP) runs cleanly with cave unmapped.
    unmapped.write_u32(ctrl, vt);
    unmapped.write_u32(vt + 0x20, 0x5318_3dfc);
    for off in [0x724, 0x734, 0x744] {
        unmapped.write_u16(sw_model + off, 0x189);
    }
    unmapped.seed_aapcs([ctrl, 0, 0, 0]);
    unmapped.run_until(0x5318_45c8, RETURN_VA, 32).unwrap();
    assert_eq!(unmapped.read_u32(sw_model + 0x500), 280);

    // Prove FactoryFwUpdateController & UserFwUpdateController both disable LPM:
    // ctor sets [this+0x129]=0, GetConfig sets cfg[+5]=0, 0x5318_50dc writes
    // AppShutDownModel[+0xa]=0, and CanEnterSleep (0x5326_06e0) returns 0.
    for (ctor, get_cfg) in [
        (0x531b_5e58, 0x5318_3df0), // FactoryFwUpdate base/variant 1
        (0x5318_3f80, 0x531b_5f1c), // FactoryFwUpdateController (vt 0x53dc_96b0)
        (0x531b_6b74, 0x531b_6944), // UserFwUpdateController (vt 0x53dc_9b88)
    ] {
        unmapped.zero(ctrl, 0x400);
        unmapped.seed_aapcs([ctrl, 0, 0, 0]);
        unmapped.run_until(ctor, RETURN_VA, 32).unwrap();
        assert_eq!(unmapped.read_u8(ctrl + 0x129), 0, "ctor {ctor:#x}");
        if get_cfg != 0x5318_3df0 {
            unmapped.write_u8(ctrl + 0x129, 1); // prove GetConfig actively clears it
        }
        unmapped.seed_aapcs([ctrl, ctrl + 0x124, 0, 0]);
        unmapped.run_until(get_cfg, RETURN_VA, 16).unwrap();
        assert_eq!(unmapped.read_u8(ctrl + 0x129), 0, "get_cfg {get_cfg:#x}");

        unmapped.zero(shutdown_m, 0x80);
        unmapped.write_u8(shutdown_m + 0xa, 1);
        unmapped.seed_aapcs([ctrl, 0, 0, 0]);
        unmapped.run_until(0x5318_50dc, RETURN_VA, 16).unwrap();
        assert_eq!(unmapped.read_u8(shutdown_m + 0xa), 0);

        unmapped.seed_aapcs([shutdown_m, 0, 0, 0]);
        unmapped.run_until(0x5326_06e0, RETURN_VA, 16).unwrap();
        assert_eq!(unmapped.reg(RegisterARM::R0), 0, "CanEnterSleep must be 0");
    }
}

#[test]
fn uc_ui_01_real_v121_ul_early_hud_and_race_suppression() {
    let Some(img) = load_real_rtos() else { return };
    let patched = patched_rtos(img.bytes(), &GR4_UI_HUNKS);
    let mut emu = UiEmu::new(&patched, EmuOpts::default());

    let ul = OBJ_BASE_VA;
    let ev = OBJ_BASE_VA + 0x800;
    let app_m = OBJ_BASE_VA + 0x1000;
    let cap_m = OBJ_BASE_VA + 0x2000;
    let scr_m = OBJ_BASE_VA + 0x4000;
    emu.stub_ret(0x5392_597c, 0);
    emu.stub_ret(0x5318_4428, 0);
    emu.stub_ret(0x5324_0cac, app_m);
    emu.stub_ret(0x5324_1540, cap_m);
    emu.stub_ret(0x5324_1060, scr_m);
    emu.stub_ret(0x5326_acd8, 0);
    emu.stub_ret(0x533a_14e4, 0);
    emu.stub_ret(0x5318_408c, 0);
    emu.stub_ret(0x5319_0574, 0);
    emu.stub_ret(0x5318_480c, 0);

    // Construct real UltraLeggeraLiveViewController (0x5319_0504).
    emu.seed_aapcs([ul, 0, 0, 0]);
    emu.run_until(0x5319_0504, RETURN_VA, 32).unwrap();
    let vt = emu.read_u32(ul);
    assert_eq!(vt, 0x53dc_1fb0);

    // Verify 0x5318_4530(this, 0) == 0 on UL entry.
    emu.seed_aapcs([ul, 0, 0, 0]);
    emu.run_until(0x5318_4530, RETURN_VA, 8).unwrap();
    assert_eq!(emu.reg(RegisterARM::R0), 0);

    // ON: vt[+0x1c] -> vt[+0x28](0x12b) -> vt[+0x30].
    emu.set_killsw(CFW_BOOT_MAGIC, CFW_UI_T1_REQUIRED_MASK, 0);
    emu.set_ui_state(Gr4UiState::armed(UI_F_EARLY_HUD));
    emu.write_u16(ev, 0x012b);
    emu.clear_trace();

    emu.seed_aapcs([ul, 0, 0, 0]);
    emu.run_until(emu.read_u32(vt + 0x1c), RETURN_VA, 16)
        .unwrap();
    emu.assert_callee_saved("UL OnStart");
    assert_eq!(emu.read_u8(GR4_UI_STATE_UL_QUEUED_VA), 1);

    emu.seed_aapcs([ul, ev, 0, 0]);
    emu.run_until(emu.read_u32(vt + 0x28), RETURN_VA, 16)
        .unwrap();
    assert_eq!(emu.reg(RegisterARM::R0), 0);

    emu.seed_aapcs([ul, 0, 0, 0]);
    emu.run_until(emu.read_u32(vt + 0x30), RETURN_VA, 16)
        .unwrap();

    assert_eq!(emu.calls.iter().filter(|c| c.va == 0x533a_14e4).count(), 1);
    let cc: Vec<&CallRecord> = emu.calls.iter().filter(|c| c.va == 0x5318_408c).collect();
    assert_eq!(cc.len(), 1, "strictly one ChangeController");
    assert_eq!(
        (cc[0].r0, cc[0].r1, cc[0].r2),
        (ul, 0x0800_0000, 0x1000_0000)
    );
    assert_eq!(emu.calls.iter().filter(|c| c.va == 0x5319_0574).count(), 0);

    // Toggle flag off -> OnStart clears ul_queued, 0x12b invokes stock 0x5319_0574.
    emu.write_u32(GR4_UI_STATE_FLAGS_VA, 0);
    emu.clear_trace();
    emu.seed_aapcs([ul, 0, 0, 0]);
    emu.run_until(emu.read_u32(vt + 0x1c), RETURN_VA, 16)
        .unwrap();
    assert_eq!(emu.read_u8(GR4_UI_STATE_UL_QUEUED_VA), 0);
    emu.seed_aapcs([ul, ev, 0, 0]);
    emu.run_until(emu.read_u32(vt + 0x28), RETURN_VA, 16)
        .unwrap();
    assert_eq!(emu.calls.iter().filter(|c| c.va == 0x5318_408c).count(), 0);
    assert_eq!(emu.calls.iter().filter(|c| c.va == 0x5319_0574).count(), 1);
}

#[test]
fn uc_ui_02_real_v121_lpm_warm_panel_and_screenlcd_vsync() {
    let Some(img) = load_real_rtos() else { return };
    let patched = patched_rtos(img.bytes(), &GR4_UI_HUNKS);
    let mut emu = UiEmu::new(&patched, EmuOpts::default());

    let lpm = OBJ_BASE_VA;
    let ev = OBJ_BASE_VA + 0x400;
    let app_m = OBJ_BASE_VA + 0x1000;
    let scr_m = OBJ_BASE_VA + 0x2000;
    let msg_m = OBJ_BASE_VA + 0x3000;
    emu.stub_ret(0x5324_0cac, app_m);
    emu.stub_ret(0x5324_1060, scr_m);
    emu.stub_ret(0x5324_0e20, msg_m);
    emu.stub_ret(0x5325_e950, 0);
    emu.stub_ret(0x5318_40dc, 0);
    emu.stub_ret(0x5326_b7d4, 0); // PowerOff
    emu.stub_ret(0x5326_b7ac, 0); // PowerOn
    emu.stub_ret(0x5326_b82c, 0); // BacklightOff
    emu.stub_ret(0x5326_b7fc, 0); // BacklightOn

    emu.write_u16(ev, 0x017f);
    emu.write_u32(ev + 4, 0);
    emu.set_killsw(CFW_BOOT_MAGIC, CFW_UI_T1_REQUIRED_MASK, 0);

    // (enter_on, wake_on, demote, exp_enter, exp_wake)
    let matrix = [
        (true, true, false, 0x5326_b82c, 0x5326_b7fc),
        (true, false, false, 0x5326_b82c, 0x5326_b7fc),
        (false, true, false, 0x5326_b7d4, 0x5326_b7ac),
        (true, true, true, 0x5326_b82c, 0x5326_b7ac),
    ];
    for (enter_on, wake_on, demote, exp_enter, exp_wake) in matrix {
        emu.set_ui_state(Gr4UiState::armed(if enter_on {
            UI_F_FAST_LPM_WAKE
        } else {
            0
        }));
        emu.clear_trace();
        emu.seed_aapcs([lpm, 0, 0, 0]);
        emu.run_until(0x531b_b6dc, RETURN_VA, 16).unwrap();
        emu.assert_callee_saved("LPM OnStart");
        assert!(emu.call_vas().contains(&exp_enter));
        assert_eq!(emu.read_u8(GR4_UI_STATE_LPM_BL_ONLY_VA), u8::from(enter_on));

        emu.write_u32(
            GR4_UI_STATE_FLAGS_VA,
            if wake_on { UI_F_FAST_LPM_WAKE } else { 0 },
        );
        if demote {
            emu.write_u8(GR4_UI_STATE_LPM_BL_ONLY_VA, 0);
        }
        emu.clear_trace();
        emu.seed_aapcs([lpm, ev, 0, 0]);
        emu.run_until(0x531b_b574, RETURN_VA, 16).unwrap();
        emu.assert_callee_saved("LPM OnEvent");
        assert!(emu.call_vas().contains(&exp_wake));
        assert_eq!(emu.read_u8(GR4_UI_STATE_LPM_BL_ONLY_VA), 0);
    }

    // Literal ScreenLcd::OnBacklightOn (0x5393_0e00): 0 WaitVsync when [+0x6ec]==0 vs 7 when 7.
    let lcd = OBJ_BASE_VA + 0x5000;
    let lcd_vt = OBJ_BASE_VA + 0x6000;
    let panel = OBJ_BASE_VA + 0x6400;
    let panel_vt = OBJ_BASE_VA + 0x6800;
    let vfn_pwr_on = FAKE_VFN_BASE;
    let vfn_is_bl_on = FAKE_VFN_BASE + 4;
    let vfn_dispon = FAKE_VFN_BASE + 8;
    emu.write_u32(lcd, lcd_vt);
    emu.write_u32(lcd + 0x6c4, panel);
    emu.write_u32(lcd + 0x6c8, OBJ_BASE_VA + 0x7000);
    emu.write_u32(lcd_vt + 0xa8, vfn_pwr_on);
    emu.write_u32(lcd_vt + 0xb8, 0x5393_05cc);
    emu.write_u32(lcd_vt + 0x24, vfn_is_bl_on);
    emu.write_u32(panel, panel_vt);
    emu.write_u32(panel_vt + 0x54, vfn_dispon);
    emu.stub_ret(0x5392_903c, 1);
    emu.stub_ret(0x5392_9008, 1);
    emu.stub_ret(0x539c_a0f4, 0);
    emu.stub_ret(0x5391_5138, 0);
    emu.stub_ret(vfn_pwr_on, 0);
    emu.stub_ret(vfn_is_bl_on, 0);
    emu.stub_ret(vfn_dispon, 0);
    emu.stub_fn(0x5392_b544, move |uc, _| {
        let mut b = [0u8; 1];
        uc.mem_read(u64::from(lcd + 0x6ec), &mut b).unwrap();
        b[0] = b[0].saturating_sub(1);
        uc.mem_write(u64::from(lcd + 0x6ec), &b).unwrap();
        BpAction::Return(1)
    });

    for init_vsync in [0u8, 7u8] {
        emu.write_u8(lcd + 0x6ec, init_vsync);
        emu.clear_trace();
        emu.seed_aapcs([lcd, 0, 0, 0]);
        emu.run_until(0x5393_0e00, RETURN_VA, 32).unwrap();
        let waits = emu.calls.iter().filter(|c| c.va == 0x5392_b544).count();
        assert_eq!(waits, usize::from(init_vsync));
        assert_eq!(emu.calls.iter().filter(|c| c.va == vfn_dispon).count(), 1);
    }
}

#[test]
fn uc_ui_03_real_v121_goodbye_splash_errors_and_5way_gate() {
    let Some(img) = load_real_rtos() else { return };
    let patched = patched_rtos(img.bytes(), &GR4_UI_HUNKS);
    let mut emu = UiEmu::new(&patched, EmuOpts::default());

    let gb = OBJ_BASE_VA;
    let app_m = OBJ_BASE_VA + 0x1000;
    let sd_m = OBJ_BASE_VA + 0x2000;
    let scr_m = OBJ_BASE_VA + 0x3000;
    let tmr_m = OBJ_BASE_VA + 0x4000;
    emu.stub_ret(0x5324_0cac, app_m);
    emu.stub_ret(0x5324_0ee0, sd_m);
    emu.stub_ret(0x5324_1060, scr_m);
    emu.stub_ret(0x5324_0f40, tmr_m);
    emu.stub_ret(0x5325_fbf0, 0);
    emu.stub_ret(0x5326_b82c, 0);
    emu.stub_ret(0x5326_0404, 0);
    emu.stub_ret(0x5318_4a70, 0);
    emu.stub_ret(0x531b_af54, 0);
    emu.stub_ret(0x5326_1a4c, 99);
    emu.stub_ret(0x531b_ab28, 0);
    emu.stub_ret(0x5391_6230, 0);

    emu.set_killsw(CFW_BOOT_MAGIC, CFW_UI_T1_REQUIRED_MASK, 0);
    emu.set_ui_state(Gr4UiState::armed(UI_F_ALL_MASK));

    // Normal cases 0, 1, 10 x all 16 combinations of [+0xc..+0xf] (1 vs 2).
    for case_id in [0u8, 1, 10] {
        for mask in 0u8..16 {
            emu.zero(gb, 0x200);
            emu.zero(sd_m, 0x40);
            emu.write_u8(sd_m + 5, case_id);
            for bit in 0..4u8 {
                emu.write_u8(
                    sd_m + 0xc + u32::from(bit),
                    if (mask >> bit) & 1 != 0 { 2 } else { 1 },
                );
            }
            emu.clear_trace();
            emu.seed_aapcs([gb, 0, 0, 0]);
            emu.run_until(0x531b_b100, RETURN_VA, 32).unwrap();
            emu.assert_callee_saved("GoodBye normal");
            assert_eq!(emu.read_u8(gb + 0x178), 0);
            assert_eq!(emu.read_u8(sd_m + 0x10), 1);
            let bl_off: Vec<&CallRecord> =
                emu.calls.iter().filter(|c| c.va == 0x5326_b82c).collect();
            assert_eq!(bl_off.len(), 1);
            assert_eq!(bl_off[0].r1, 0);
            assert_eq!(emu.calls.iter().filter(|c| c.va == 0x5326_1a4c).count(), 0);
            let final_off = emu.calls.iter().filter(|c| c.va == 0x5326_0404).count();
            assert_eq!(
                final_off,
                usize::from(mask == 0x0f),
                "case={case_id} mask={mask:#x}"
            );
        }
    }

    // Error cases 2, 3, 4, 7, 11 (incl. 0x531b_b218) must still show ViewError + 2000 ms timer.
    for (case_id, exp_err) in [(2u8, 0u32), (3, 1), (4, 2), (7, 3), (11, 4)] {
        emu.zero(gb, 0x200);
        emu.zero(sd_m, 0x40);
        emu.write_u8(sd_m + 5, case_id);
        emu.clear_trace();
        emu.seed_aapcs([gb, 0, 0, 0]);
        emu.run_until(0x531b_b100, RETURN_VA, 32).unwrap();
        assert_eq!(emu.read_u8(gb + 0x178), 2);
        let ve: Vec<&CallRecord> = emu.calls.iter().filter(|c| c.va == 0x531b_af54).collect();
        assert_eq!(ve.len(), 1, "case={case_id}");
        assert_eq!(ve[0].r1, exp_err, "case={case_id}");
        let tm: Vec<&CallRecord> = emu.calls.iter().filter(|c| c.va == 0x5326_1a4c).collect();
        assert_eq!(tm.len(), 1);
        assert_eq!(tm[0].r1, 2000);
        assert_eq!(emu.calls.iter().filter(|c| c.va == 0x5326_0404).count(), 0);
    }

    // Kill-switch OFF on normal case 0 -> stock 0x531b_ab28 + 100 ms retry timer.
    emu.set_killsw(0, 0, 0);
    emu.zero(gb, 0x200);
    emu.zero(sd_m, 0x40);
    emu.clear_trace();
    emu.seed_aapcs([gb, 0, 0, 0]);
    emu.run_until(0x531b_b100, RETURN_VA, 32).unwrap();
    assert_eq!(emu.read_u8(gb + 0x178), 1);
    assert!(emu.call_vas().contains(&0x531b_ab28));
    let tm = emu.calls.iter().find(|c| c.va == 0x5326_1a4c).unwrap();
    assert_eq!(tm.r1, 100);
}

#[test]
fn uc_ui_04_real_v121_welcome_all_5_stages() {
    let Some(img) = load_real_rtos() else { return };
    let patched = patched_rtos(img.bytes(), &GR4_UI_HUNKS);
    let mut emu = UiEmu::new(&patched, EmuOpts::default());

    let wc = OBJ_BASE_VA;
    emu.stub_ret(0x5324_0cac, OBJ_BASE_VA + 0x1000);
    emu.stub_ret(0x5324_0f40, OBJ_BASE_VA + 0x2000);
    emu.stub_ret(0x5326_1a4c, 1);
    emu.stub_ret(0x5323_6f1c, 0);
    emu.stub_ret(0x5391_6230, 0);

    for (enabled, expected) in [
        (false, vec![500, 2000, 1000, 2000, 500]),
        (true, vec![1, 1, 1, 1, 1]),
    ] {
        emu.set_killsw(
            if enabled { CFW_BOOT_MAGIC } else { 0 },
            CFW_UI_T1_REQUIRED_MASK,
            0,
        );
        emu.set_ui_state(Gr4UiState::armed(UI_F_ALL_MASK));
        let mut got = Vec::new();
        for stage in 0u32..5 {
            emu.zero(wc, 0x200);
            emu.clear_trace();
            emu.seed_aapcs([wc, stage, 0, 0]);
            emu.run_until(0x5323_6fa8, RETURN_VA, 16).unwrap();
            emu.assert_callee_saved("Welcome");
            assert_eq!(emu.calls.iter().filter(|c| c.va == 0x5391_6230).count(), 0);
            got.push(emu.calls.iter().find(|c| c.va == 0x5326_1a4c).unwrap().r1);
        }
        assert_eq!(got, expected);
    }
}

#[test]
fn uc_ui_05_real_v121_playback_view_and_scroll_list_view() {
    let Some(img) = load_real_rtos() else { return };
    let patched = patched_rtos(img.bytes(), &GR4_UI_HUNKS);
    let mut emu = UiEmu::new(&patched, EmuOpts::default());

    let app_m = OBJ_BASE_VA + 0x1000;
    let ud_m = OBJ_BASE_VA + 0x2000;
    let tmr_m = OBJ_BASE_VA + 0x3000;
    let view = OBJ_BASE_VA + 0x4000;
    let view_vt = OBJ_BASE_VA + 0x4800;
    let set_frame = FAKE_VFN_BASE;
    emu.stub_ret(0x5324_0cac, app_m);
    emu.stub_ret(0x5324_1240, ud_m);
    emu.stub_ret(0x5324_0f40, tmr_m);
    emu.stub_ret(0x5329_f668, 0); // user has animation ON (0)
    emu.stub_ret(0x5319_3a6c, 0);
    emu.stub_ret(0x5391_2558, 0);
    emu.stub_ret(0x5359_4fac, 0);
    emu.stub_ret(0x5390_9b08, 0);
    emu.stub_ret(0x5326_1a4c, 55);
    emu.stub_ret(set_frame, 0);

    // PlaybackSingle (0x5319_5a98..0x5319_5ab8): r2=0 (no anim) when ON, r2=1 when OFF.
    for (on, exp_r2) in [(false, 1u32), (true, 0u32)] {
        emu.set_killsw(CFW_BOOT_MAGIC, CFW_UI_T1_REQUIRED_MASK, 0);
        emu.set_ui_state(Gr4UiState::armed(if on { UI_F_ZERO_ANIM } else { 0 }));
        emu.seed_aapcs([0, 0, 0, 0]);
        emu.set_reg(RegisterARM::R4, OBJ_BASE_VA);
        emu.set_reg(RegisterARM::R6, 1);
        emu.clear_trace();
        emu.run_until(0x5319_5a98, 0x5319_5ab8, 16).unwrap();
        let step = emu.calls.iter().find(|c| c.va == 0x5319_3a6c).unwrap();
        assert_eq!(step.r2, exp_r2);
        assert!(emu.writes().is_empty(), "NVRAM/UserData untouched");
    }

    // View::MoveWithAnimation (0x535a_cd74): ON -> instant SetFrame, OFF -> 0x5391_2558.
    emu.write_u32(view, view_vt);
    emu.write_u32(view_vt + 0x18, set_frame);
    emu.write_u32(view + 0xac, 48);
    for on in [false, true] {
        emu.set_ui_state(Gr4UiState::armed(if on { UI_F_ZERO_ANIM } else { 0 }));
        emu.seed_aapcs([view, OBJ_BASE_VA + 0x5000, 0, 0]);
        emu.clear_trace();
        emu.run_until(0x535a_cd74, RETURN_VA, 16).unwrap();
        emu.assert_callee_saved("View::MoveWithAnimation");
        assert_eq!(
            emu.call_vas(),
            vec![if on { set_frame } else { 0x5391_2558 }]
        );
    }

    // ScrollListView::ScrollTo (0x5359_5104) on 2 instances + touch-fling (0x5359_5080).
    let slv1 = OBJ_BASE_VA + 0x6000;
    let slv2 = OBJ_BASE_VA + 0x7000;
    for s in [slv1, slv2] {
        emu.write_u32(s + 0x14c, 33);
        emu.write_u32(s + 0xac, 77);
    }
    // Never enabled (slv_dirty == 0) -> leaves custom 33/77 untouched.
    emu.set_ui_state(Gr4UiState::armed(0));
    emu.seed_aapcs([slv1, 0, 100, 0]);
    emu.clear_trace();
    emu.run_until(0x5359_5104, RETURN_VA, 16).unwrap();
    assert_eq!(
        (emu.read_u32(slv1 + 0x14c), emu.read_u32(slv1 + 0xac)),
        (33, 77)
    );
    assert_eq!(
        emu.calls.iter().find(|c| c.va == 0x5326_1a4c).unwrap().r1,
        8
    );

    // Enabled -> sets 1/1 and slv_dirty = 1; fling stays 8 ms and [+0x128] = 1.
    emu.write_u32(GR4_UI_STATE_FLAGS_VA, UI_F_ZERO_ANIM);
    for s in [slv1, slv2] {
        emu.seed_aapcs([s, 0, 100, 0]);
        emu.clear_trace();
        emu.run_until(0x5359_5104, RETURN_VA, 16).unwrap();
        assert_eq!((emu.read_u32(s + 0x14c), emu.read_u32(s + 0xac)), (1, 1));
        assert_eq!(
            emu.calls.iter().find(|c| c.va == 0x5326_1a4c).unwrap().r1,
            1
        );
    }
    assert_eq!(emu.read_u8(GR4_UI_STATE_SLV_DIRTY_VA), 1);

    emu.seed_aapcs([slv1, 500, 0, 0]);
    emu.clear_trace();
    emu.run_until(0x5359_5080, RETURN_VA, 16).unwrap();
    assert_eq!(emu.read_u8(slv1 + 0x128), 1);
    assert_eq!(
        emu.calls.iter().find(|c| c.va == 0x5326_1a4c).unwrap().r1,
        8
    );

    // Toggle off -> restores 24/48 on BOTH instances.
    emu.write_u32(GR4_UI_STATE_FLAGS_VA, 0);
    for s in [slv1, slv2] {
        emu.seed_aapcs([s, 0, 100, 0]);
        emu.clear_trace();
        emu.run_until(0x5359_5104, RETURN_VA, 16).unwrap();
        assert_eq!((emu.read_u32(s + 0x14c), emu.read_u32(s + 0xac)), (24, 48));
        assert_eq!(
            emu.calls.iter().find(|c| c.va == 0x5326_1a4c).unwrap().r1,
            8
        );
    }

    // Literal ScrollListView::OnTimer (0x5359_48f0, stock vdiv.f64 @ 0x5359_4954)
    // with VFP enabled strictly for this stock routine: verify no NaN at dt=0 and dt=1.
    let mut vfp_emu = UiEmu::new(
        &patched,
        EmuOpts {
            map_cave: true,
            map_ui_state: true,
            enable_vfp: true,
        },
    );
    let now_ms = Rc::new(RefCell::new(1000u32));
    let now_c = Rc::clone(&now_ms);
    vfp_emu.stub_fn(0x5390_9b08, move |uc, rec| {
        let v = *now_c.borrow();
        uc.mem_write(u64::from(rec.r0), &v.to_le_bytes()).unwrap();
        BpAction::Return(0)
    });
    vfp_emu.stub_fn(0x5316_ad24, |uc, _| {
        let bits = uc.reg_read(RegisterARM::D0).unwrap();
        let x = f64::from_bits(bits);
        assert!(
            x.is_finite() && x > 0.0,
            "vdiv produced non-finite/bad arg {x}"
        );
        uc.reg_write(RegisterARM::D0, x.ln().to_bits()).unwrap();
        BpAction::Return(0)
    });
    vfp_emu.stub_fn(0x5315_71ac, |_, rec| {
        BpAction::Return((rec.r0 as i32).unsigned_abs())
    });
    vfp_emu.stub_ret(0x5359_4884, 0);
    vfp_emu.stub_ret(0x535a_d5f4, 0);
    vfp_emu.stub_ret(0x5324_0cac, app_m);
    vfp_emu.stub_ret(0x5324_0f40, tmr_m);
    vfp_emu.stub_ret(0x5326_1a4c, 77);

    for (dt, exp_y, exp_state) in [(0u32, 0u32, 2u8), (1u32, 100u32, 0u8)] {
        vfp_emu.zero(slv1, 0x200);
        vfp_emu.write_u8(slv1 + 0x128, 2);
        vfp_emu.write_u32(slv1 + 0x138, 1000);
        vfp_emu.write_u32(slv1 + 0x14c, 1);
        vfp_emu.write_u32(slv1 + 0xac, 1);
        vfp_emu.write_u32(slv1 + 0x158, 0);
        vfp_emu.write_u32(slv1 + 0x15c, 100);
        *now_ms.borrow_mut() = 1000 + dt;
        vfp_emu.seed_aapcs([slv1, 0, 0, 0]);
        vfp_emu.clear_trace();
        vfp_emu.run_until(0x5359_48f0, RETURN_VA, 32).unwrap();
        assert_eq!(vfp_emu.read_u32(slv1 + 0x11c), exp_y, "dt={dt}");
        assert_eq!(vfp_emu.read_u8(slv1 + 0x128), exp_state, "dt={dt}");
    }
}

#[test]
fn uc_ui_06_real_v121_tier1_polling_loops() {
    let Some(img) = load_real_rtos() else { return };
    let patched = patched_rtos(img.bytes(), &GR4_UI_HUNKS);
    let mut emu = UiEmu::new(&patched, EmuOpts::default());
    emu.set_killsw(CFW_BOOT_MAGIC, CFW_UI_T1_REQUIRED_MASK, 0);
    emu.set_ui_state(Gr4UiState::armed(UI_F_ALL_MASK));

    let lvc = OBJ_BASE_VA;
    let ready_at = Rc::new(RefCell::new(usize::MAX));
    let delay_cnt = Rc::new(RefCell::new(0usize));
    let delay_sum = Rc::new(RefCell::new(0u32));
    let (ra, dc, ds) = (
        Rc::clone(&ready_at),
        Rc::clone(&delay_cnt),
        Rc::clone(&delay_sum),
    );
    emu.stub_fn(0x5390_a920, move |uc, rec| {
        *dc.borrow_mut() += 1;
        *ds.borrow_mut() += rec.r0;
        if *dc.borrow() == *ra.borrow() {
            uc.mem_write(u64::from(lvc + 0x5e), &[0]).unwrap();
        }
        BpAction::Return(0)
    });
    emu.stub_ret(0x5391_5138, 0);

    // UI-T1-08a (0x5365_32cc -> 0x5365_330c) and UI-T1-08b (0x5365_3f30 -> 0x5365_3f74 ready,
    // 0x5365_3f88 timeout after logging at 0x5365_3f6c).
    emu.stop_at(0x5365_3f88);
    for (entry, ready_pc, timeout_pc) in [
        (0x5365_32cc, 0x5365_330c, 0x5365_330c),
        (0x5365_3f30, 0x5365_3f74, 0x5365_3f88),
    ] {
        for (target_step, exp_ms) in [(1usize, 5u32), (7, 35), (usize::MAX, 2100)] {
            emu.write_u8(lvc + 0x5e, 1);
            *ready_at.borrow_mut() = target_step;
            *delay_cnt.borrow_mut() = 0;
            *delay_sum.borrow_mut() = 0;
            emu.seed_aapcs([0, 0, 0, 0]);
            emu.set_reg(RegisterARM::R5, lvc);
            emu.set_reg(RegisterARM::R6, 0);
            emu.clear_trace();
            let stop = emu.run_until(entry, ready_pc, 1000).unwrap();
            let is_timeout = target_step == usize::MAX;
            assert_eq!(stop, if is_timeout { timeout_pc } else { ready_pc });
            assert_eq!(
                *delay_sum.borrow(),
                exp_ms,
                "entry={entry:#x} step={target_step}"
            );
            assert_eq!(
                emu.calls.iter().filter(|c| c.va == 0x5391_5138).count(),
                usize::from(is_timeout),
                "entry={entry:#x} step={target_step}: timeout log count"
            );
        }
    }

    // UI-T1-09: LiveViewProcess (0x5366_48bc..0x5366_48e0) -> 5 ms retry.
    let lvp_try = Rc::new(RefCell::new(0usize));
    let lt = Rc::clone(&lvp_try);
    emu.stub_fn(0x5365_0878, move |_, _| {
        *lt.borrow_mut() += 1;
        BpAction::Return(u32::from(*lt.borrow() >= 3))
    });
    *delay_sum.borrow_mut() = 0;
    emu.seed_aapcs([0, 0, 0, 0]);
    emu.set_reg(RegisterARM::R4, OBJ_BASE_VA + 0x1000);
    emu.set_reg(RegisterARM::R5, OBJ_BASE_VA + 0x2000);
    emu.run_until(0x5366_48bc, 0x5366_48e0, 16).unwrap();
    assert_eq!(*delay_sum.borrow(), 10); // 2 retries x 5 ms

    // UI-T1-10: DPC (0x538f_227c..0x538f_228c) -> 5 ms, 35 ms, and 100 ms/log (40 -> 200 ms, 2 logs).
    let (ra2, dc2) = (Rc::clone(&ready_at), Rc::clone(&delay_cnt));
    emu.stub_fn(0x5375_2db8, move |_, _| {
        BpAction::Return(u32::from(*dc2.borrow() >= *ra2.borrow()))
    });
    for (step, exp_ms, exp_logs) in [(1usize, 5u32, 1usize), (7, 35, 1), (40, 200, 2)] {
        *ready_at.borrow_mut() = step;
        *delay_cnt.borrow_mut() = 0;
        *delay_sum.borrow_mut() = 0;
        emu.seed_aapcs([0, 0, 0, 0]);
        emu.set_reg(RegisterARM::R6, OBJ_BASE_VA + 0x3000);
        emu.set_reg(RegisterARM::R7, OBJ_BASE_VA + 0x3100);
        emu.clear_trace();
        emu.run_until(0x538f_227c, 0x538f_228c, 200).unwrap();
        assert_eq!(*delay_sum.borrow(), exp_ms, "DPC step={step}");
        assert_eq!(
            emu.calls.iter().filter(|c| c.va == 0x5391_5138).count(),
            exp_logs
        );
    }

    // UI-T1-11a: HTShutdownControl A (0x535b_26c8) -> 10 ms.
    let ht = OBJ_BASE_VA + 0x4000;
    emu.stub_ret(0x535f_9650, ht);
    emu.stub_ret(0x535f_a398, 1);
    emu.stub_ret(0x535f_b440, ht);
    let dc3 = Rc::clone(&delay_cnt);
    emu.stub_fn(0x535f_b4a0, move |_, _| {
        BpAction::Return(u32::from(*dc3.borrow() >= 2))
    });
    *delay_cnt.borrow_mut() = 0;
    *delay_sum.borrow_mut() = 0;
    emu.seed_aapcs([ht, 0, 0, 0]);
    emu.run_until(0x535b_26c8, RETURN_VA, 32).unwrap();
    assert_eq!(*delay_sum.borrow(), 20);

    // UI-T1-11b: HTShutdownControl B (0x535b_2a5c..0x535b_2a04) -> 10 ms.
    let dc4 = Rc::clone(&delay_cnt);
    emu.stub_fn(0x535b_2890, move |_, _| {
        BpAction::Return(u32::from(*dc4.borrow() < 2))
    });
    emu.stub_ret(0x535b_2998, 1);
    *delay_cnt.borrow_mut() = 0;
    *delay_sum.borrow_mut() = 0;
    emu.seed_aapcs([ht, 0, 0, 0]);
    emu.set_reg(RegisterARM::R4, ht);
    emu.run_until(0x535b_2a5c, 0x535b_2a04, 32).unwrap();
    assert_eq!(*delay_sum.borrow(), 20);
}

#[test]
fn uc_ui_07_real_v121_tier2_input_polls_and_quickview() {
    let Some(img) = load_real_rtos() else { return };
    let patched = patched_rtos(img.bytes(), &GR4_UI_HUNKS);
    let mut emu = UiEmu::new(&patched, EmuOpts::default());
    emu.set_killsw(CFW_BOOT_MAGIC, CFW_UI_T2_REQUIRED_MASK, 0);
    emu.set_ui_state(Gr4UiState::armed(UI_F_ALL_MASK));

    let obj = OBJ_BASE_VA;
    emu.stub_ret(0x5324_0cac, OBJ_BASE_VA + 0x1000);
    emu.stub_ret(0x5324_0f40, OBJ_BASE_VA + 0x2000);
    emu.stub_ret(0x5324_1240, OBJ_BASE_VA + 0x3000);
    emu.stub_ret(0x5326_1a4c, 11);

    // UI-T2-01: SwitchModel D-pad chord (0x5327_3230).
    for (on, exp) in [(false, 50u32), (true, 20u32)] {
        emu.write_u32(GR4_UI_STATE_FLAGS_VA, if on { UI_F_ALL_MASK } else { 0 });
        emu.zero(obj, 0x800);
        emu.clear_trace();
        emu.seed_aapcs([obj, 7, 0, 0]);
        emu.run_until(0x5327_3230, RETURN_VA, 16).unwrap();
        assert_eq!(
            emu.calls.iter().find(|c| c.va == 0x5326_1a4c).unwrap().r1,
            exp
        );
    }

    // UI-T2-02: SwitchModel repeat init (0x5327_3dec).
    for (on, exp_init, exp_step) in [(false, 280u32, 100u32), (true, 180, 50)] {
        emu.write_u32(GR4_UI_STATE_FLAGS_VA, if on { UI_F_ALL_MASK } else { 0 });
        emu.zero(obj, 0x800);
        for off in [0x724, 0x734, 0x744] {
            emu.write_u16(obj + off, 0x189);
        }
        emu.seed_aapcs([obj, 0, 0, 0]);
        emu.run_until(0x5327_3dec, RETURN_VA, 16).unwrap();
        for k in 2u32..=46 {
            let base = obj + (k - 2) * 12;
            if k == 25 {
                assert_eq!(emu.read_u32(base + 0x500), 0);
            } else {
                assert_eq!(emu.read_u32(base + 0x500), exp_init);
                assert_eq!(emu.read_u32(base + 0x504), exp_step);
            }
        }
    }

    // UI-T2-03a/b: TouchModel double-tap (0x5327_7094).
    emu.stop_at(0x5327_7100); // double-tap branch
    emu.stop_at(0x5327_7074); // single-tap timer armed exit
    for (on, dt, exp_double, exp_timer) in [
        (true, 179u32, true, 0u32),
        (true, 180, false, 180),
        (false, 299, true, 0),
        (false, 300, false, 300),
    ] {
        emu.write_u32(GR4_UI_STATE_FLAGS_VA, if on { UI_F_ALL_MASK } else { 0 });
        emu.zero(obj, 0x200);
        emu.write_u32(obj + 0x6c, 1);
        emu.write_u32(obj + 80, 1000);
        emu.seed_aapcs([0, 0, 0, 0]);
        emu.set_reg(RegisterARM::R4, obj);
        emu.set_reg(RegisterARM::R6, OBJ_BASE_VA + 0x400);
        emu.set_reg(RegisterARM::R8, 1000 + dt);
        emu.set_reg(RegisterARM::R9, 0);
        emu.clear_trace();
        let stop = emu.run_until(0x5327_7094, 0x5327_7100, 16).unwrap();
        if exp_double {
            assert_eq!(stop, 0x5327_7100, "on={on} dt={dt}");
        } else {
            assert_eq!(stop, 0x5327_7074, "on={on} dt={dt}");
            assert_eq!(
                emu.calls.iter().find(|c| c.va == 0x5326_1a4c).unwrap().r1,
                exp_timer
            );
        }
    }

    // UI-T2-04: PlaybackScreenManager (0x536c_3234, 4x4 ms, 512 ms cap, no double call).
    emu.write_u32(GR4_UI_STATE_FLAGS_VA, UI_F_ALL_MASK);
    let dsum = Rc::new(RefCell::new(0u32));
    let dcnt = Rc::new(RefCell::new(0usize));
    let (ds, dc) = (Rc::clone(&dsum), Rc::clone(&dcnt));
    emu.stub_fn(0x5390_a920, move |_, rec| {
        *ds.borrow_mut() += rec.r0;
        *dc.borrow_mut() += 1;
        BpAction::Return(0)
    });
    let hit_at = Rc::new(RefCell::new(usize::MAX));
    let wins = Rc::new(RefCell::new(0usize));
    let (ha, dc2, wn) = (Rc::clone(&hit_at), Rc::clone(&dcnt), Rc::clone(&wins));
    emu.stub_fn(0x5392_28fc, move |_, rec| {
        assert_eq!((rec.r0, rec.r1, rec.r2, rec.r3), (0x700, 0x600, 0x900, 3));
        if *dc2.borrow() >= *ha.borrow() {
            *wn.borrow_mut() += 1;
            BpAction::Return(1)
        } else {
            BpAction::Return(0)
        }
    });
    emu.stop_at(0x536c_326c);
    emu.stop_at(0x536c_3304);
    for (k, exp_stop, exp_ms, exp_wins) in [
        (3usize, 0x536c_326c, 12u32, 1usize),
        (usize::MAX, 0x536c_3304, 512, 0),
    ] {
        *hit_at.borrow_mut() = k;
        *dsum.borrow_mut() = 0;
        *dcnt.borrow_mut() = 0;
        *wins.borrow_mut() = 0;
        emu.seed_aapcs([0, 0, 0, 0]);
        emu.set_reg(RegisterARM::R7, 0x700);
        emu.set_reg(RegisterARM::R6, 0x600);
        emu.set_reg(RegisterARM::R9, 0x900);
        let stop = emu.run_until(0x536c_3234, 0x536c_326c, 1000).unwrap();
        assert_eq!(stop, exp_stop);
        assert_eq!(*dsum.borrow(), exp_ms);
        assert_eq!(*wins.borrow(), exp_wins);
    }

    // UI-T2-05: BEStillImageProcess (0x5374_4880..0x5374_48b0, 50x20 ms, 10,000 ms cap, no double alloc).
    let (ha2, dc3, wn2) = (Rc::clone(&hit_at), Rc::clone(&dcnt), Rc::clone(&wins));
    emu.stub_fn(0x5374_bea0, move |_, rec| {
        assert_eq!((rec.r0, rec.r1, rec.r2), (0x770, 0x550, 0x160d_c080));
        if *dc3.borrow() >= *ha2.borrow() {
            *wn2.borrow_mut() += 1;
            BpAction::Return(0x2002_beef)
        } else {
            BpAction::Return(0)
        }
    });
    for (k, exp_ms, exp_wins, exp_r6) in [
        (7usize, 140u32, 1usize, 0x2002_beef),
        (usize::MAX, 10_000, 0, 0),
    ] {
        *hit_at.borrow_mut() = k;
        *dsum.borrow_mut() = 0;
        *dcnt.borrow_mut() = 0;
        *wins.borrow_mut() = 0;
        emu.seed_aapcs([0, 0, 0, 0]);
        emu.set_reg(RegisterARM::R7, 0x770);
        emu.set_reg(RegisterARM::R5, 0x550);
        emu.run_until(0x5374_4880, 0x5374_48b0, 2000).unwrap();
        assert_eq!(*dsum.borrow(), exp_ms);
        assert_eq!(*wins.borrow(), exp_wins);
        assert_eq!(emu.reg(RegisterARM::R6), exp_r6);
    }

    // UI-T2-06: QuickViewController (0x531e_b780).
    let qv_val = Rc::new(RefCell::new(0u32));
    let qvc = Rc::clone(&qv_val);
    emu.stub_fn(0x5329_f464, move |_, _| BpAction::Return(*qvc.borrow()));
    emu.stop_at(0x531e_b7dc); // 0 (Off) early exit
    for (val, exp_timer) in [
        (0u32, None),
        (u32::MAX, None),
        (100, Some(100)),
        (250, Some(250)),
        (500, Some(250)),
        (2000, Some(250)),
    ] {
        *qv_val.borrow_mut() = val;
        emu.zero(obj, 0x200);
        emu.clear_trace();
        emu.seed_aapcs([obj, 0, 0, 0]);
        emu.run_until(0x531e_b780, RETURN_VA, 16).unwrap();
        let got = emu.calls.iter().find(|c| c.va == 0x5326_1a4c).map(|c| c.r1);
        assert_eq!(got, exp_timer, "qv={val}");
    }
}

#[test]
fn uc_ui_08_real_v121_cross_track_fence_and_partitions() {
    let Some(dir) = resolve_fw_dir() else { return };
    let full = fs::read(dir.join("gr4_full.bin")).expect("read gr4_full.bin");
    assert_eq!(sha256_hex(&full), GR4_V121_FULL_SHA256);

    if let Some(parent) = dir.parent() {
        let packed = parent.join("gr4").join("fwdc248b.bin");
        if packed.is_file() {
            assert_eq!(
                sha256_hex(&fs::read(&packed).expect("read fwdc248b.bin")),
                GR4_V121_FWDC248B_SHA256
            );
        }
    }

    let table = parse_partitions(&full).expect("parse partitions");
    assert!(table.get(PartitionKind::FdrvPara).is_none());
    let expected = [
        (
            PartitionKind::BootPara,
            "e6ab13ff2147fa912214de58f9e8f60001aeeaf08865921399cc842ed88e742c",
        ),
        (
            PartitionKind::DramPara,
            "a8cb59de25e213235d1ad695d569aef3ccf459f650be00fcf019886b837d5a2c",
        ),
        (
            PartitionKind::PartPara,
            "8b313e57c4a7599978e518b09b77e57f2331092bf4637b5134c194989d8ec4a8",
        ),
        (
            PartitionKind::M0,
            "291f66e6ee0fb68dd4093af9c332139d9f67ebba9520b770deae86313dde80ad",
        ),
        (
            PartitionKind::Boot,
            "406f8efa8cfb1ab55486efb5df3bbee0d8ad1b0a0c57e4475fc4145c5b211d55",
        ),
        (
            PartitionKind::Sric,
            "788d985db7e728faf50a6b394df5b3a1ac5999a6f1a4881acbc7ffa4395bba4e",
        ),
        (
            PartitionKind::Cpu,
            "b24cf604ad0f72fad8706470ca11393d6d8fe5113ab5f0270e18a206b875d1a3",
        ),
        (
            PartitionKind::Linux,
            "748caf5c3202effdbc6f593956f8b11c6aa6975960fc0de4832455ab0e71a0f9",
        ),
        (
            PartitionKind::InitFs,
            "2abd30be2abcc62248bb5cbb5757bb7541ea2287e757619b76bbf605e536058d",
        ),
    ];

    let rtos_part = table.get(PartitionKind::Rtos).expect("RTOS");
    let mut patched_full = full.clone();
    apply_ui_hunks(
        &mut patched_full
            [rtos_part.payload_offset..rtos_part.payload_offset + rtos_part.payload_len],
        &GR4_UI_HUNKS,
    )
    .expect("apply hunks to in-memory full");

    for (kind, sha) in expected {
        let p = table
            .get(kind)
            .unwrap_or_else(|| panic!("missing {kind:?}"));
        let slice = &patched_full[p.payload_offset..p.payload_offset + p.payload_len];
        assert_eq!(sha256_hex(slice), sha, "{kind:?} modified");
        for h in GR4_UI_HUNKS {
            let fo = h.full_offset();
            assert!(fo + 4 <= p.payload_offset || fo >= p.payload_offset + p.payload_len);
        }
    }

    // L1 MMU descriptors at 0x5300_4000 and 12-byte zero CFW_KILLSW LMA.
    let rtos =
        &patched_full[rtos_part.payload_offset..rtos_part.payload_offset + rtos_part.payload_len];
    let mmu = |idx: usize| {
        u32::from_le_bytes(
            rtos[0x4000 + idx * 4..0x4000 + idx * 4 + 4]
                .try_into()
                .unwrap(),
        )
    };
    assert_eq!(mmu(0x544), 0x5441_c826);
    assert_eq!(mmu(0x58f), 0x58f1_4c26);
    assert_eq!(mmu(0x50a), 0x50a1_4c22);
    let lma_off = (CFW_KILLSW_LMA_VA - GR4_V121_RTOS_BASE_VA) as usize;
    assert_eq!(
        &rtos[lma_off..lma_off + CFW_KILLSW_LEN],
        &[0u8; CFW_KILLSW_LEN]
    );

    // Cross-validate directly against `gr_fw::targets::ricoh_gr4_cfw` (all 68
    // forbidden VA ranges, RO_EXT 512-B-aligned layout, and INITFS overlay gate).
    let stock_rtos =
        &full[rtos_part.payload_offset..rtos_part.payload_offset + rtos_part.payload_len];
    let mut ps = build_ui_patchset();
    if let Some(parent) = dir.parent() {
        let rootfs = parent.join("gr4_rootfs");
        if rootfs.is_dir() {
            let rc = gr_fw_hooks::targets::ricoh_gr4_cfw_ui::transform_stock_rc_local(
                &fs::read_to_string(rootfs.join("etc/rc.local")).expect("read rc.local"),
            )
            .expect("transform stock rc.local");
            let sh = gr_fw_hooks::targets::ricoh_gr4_cfw_ui::transform_stock_shutdown_sh(
                &fs::read_to_string(rootfs.join("usr/bin/shutdown.sh")).expect("read shutdown.sh"),
            )
            .expect("transform stock shutdown.sh");
            ps.initfs_overlays
                .push(gr_fw::targets::ricoh_gr4_cfw::InitfsOverlay::ReplaceFile {
                    path: "etc/rc.local".to_owned(),
                    content: rc.into_bytes(),
                    mode: None,
                });
            ps.initfs_overlays
                .push(gr_fw::targets::ricoh_gr4_cfw::InitfsOverlay::ReplaceFile {
                    path: "usr/bin/shutdown.sh".to_owned(),
                    content: sh.into_bytes(),
                    mode: None,
                });
        }
    }
    let (extended_rtos, layout) =
        gr_fw::targets::ricoh_gr4_cfw::apply_rtos_patches(stock_rtos, &ps)
            .expect("ricoh_gr4_cfw::apply_rtos_patches");
    assert_eq!(&extended_rtos[..stock_rtos.len()], rtos);
    let cave_off = (GR4_UI_CAVE_VA - GR4_V121_RTOS_BASE_VA) as usize;
    assert_eq!(
        &extended_rtos[cave_off..cave_off + GR4_UI_CAVE_BYTES.len()],
        &GR4_UI_CAVE_BYTES[..]
    );
    assert_eq!(layout.total_hunk_bytes, 22 * 4);
    assert_eq!(layout.total_cave_bytes, GR4_UI_CAVE_BYTES.len());
    assert!(layout.uses_ro_ext);
}

#[test]
fn uc_ui_09_real_v121_final_lcd_powerdown_trace() {
    let Some(img) = load_real_rtos() else { return };
    let patched = patched_rtos(img.bytes(), &GR4_UI_HUNKS);
    let mut emu = UiEmu::new(&patched, EmuOpts::default());

    // Part 1: Execute literal 0x5326_0404 -> 0x5326_c858 -> 0x5326_c7e8 ->
    // 0x5326_c000(0, 1, 0) -> 0x5392_5044 -> 0x5392_93f0 (sync event flag bit 2)
    // and prove it completes BEFORE msg 0x264f_0109 is sent via 0x5325_e950.
    let app_m = OBJ_BASE_VA + 0x1000;
    let scr_m = OBJ_BASE_VA + 0x2000;
    let msg_m = OBJ_BASE_VA + 0x3000;
    let scr_holder = OBJ_BASE_VA + 0x4000;
    let scr_mgr = OBJ_BASE_VA + 0x4100;
    let dev_tbl = OBJ_BASE_VA + 0x4200;
    let lcd = OBJ_BASE_VA + 0x5000;
    emu.write_u8(scr_m + 0x8, 1); // ScreenModel initialized
    emu.write_u32(scr_holder + 4, scr_mgr);
    emu.write_u32(dev_tbl + 8, lcd); // slot 1 (LCD): dev_tbl + 1*4 + 4
    emu.write_u8(lcd + 0x3b, 1); // active (0x5392_9000 returns 1)

    emu.stub_ret(0x5324_0cac, app_m);
    emu.stub_ret(0x5324_1060, scr_m);
    emu.stub_ret(0x5324_0e20, msg_m);
    emu.stub_ret(0x5326_be34, 0);
    emu.stub_ret(0x5392_23ac, scr_holder);
    emu.stub_ret(0x5392_7c58, dev_tbl);
    emu.stub_ret(0x5390_3bc8, 0); // EventFlag::Set
    emu.stub_ret(0x5390_3d38, 0); // EventFlag::Wait
    emu.stub_ret(0x5390_3c80, 0); // EventFlag::Clear
    emu.stub_ret(0x5325_e950, 0); // SendMessage
    emu.stub_fn(0x5392_93f0, |_, _| BpAction::Continue);

    emu.seed_aapcs([OBJ_BASE_VA, 0, 0, 0]);
    emu.clear_trace();
    emu.run_until(0x5326_0404, RETURN_VA, 64)
        .expect("0x5326_0404 power-down trace");
    emu.assert_callee_saved("0x5326_0404");

    let stop_idx = emu
        .calls
        .iter()
        .position(|c| c.va == 0x5392_93f0)
        .expect("0x5392_93f0 called");
    let set_idx = emu
        .calls
        .iter()
        .position(|c| c.va == 0x5390_3bc8)
        .expect("evf set");
    let wait_idx = emu
        .calls
        .iter()
        .position(|c| c.va == 0x5390_3d38)
        .expect("evf wait");
    let clr_idx = emu
        .calls
        .iter()
        .position(|c| c.va == 0x5390_3c80)
        .expect("evf clear");
    let msg_idx = emu
        .calls
        .iter()
        .position(|c| c.va == 0x5325_e950)
        .expect("send 0x264f0109");
    assert!(stop_idx < set_idx && set_idx < wait_idx && wait_idx < clr_idx && clr_idx < msg_idx);
    assert_eq!(
        (emu.calls[set_idx].r0, emu.calls[set_idx].r1),
        (lcd + 372, 2)
    );
    assert_eq!(
        (emu.calls[wait_idx].r0, emu.calls[wait_idx].r1),
        (lcd + 384, 2)
    );
    assert_eq!(emu.calls[msg_idx].r1, 0x264f_0109);

    // Part 2: Verify real ScreenLcd vtable slots & execute worker dispatch
    // 0x5392_fea0 (r1=2) -> vt[+0x88] (0x5393_24f8) -> vt[+0xac] (0x5393_08c8, r1=1)
    // when panel is STILL powered on (as after GoodBye BacklightOff-only exit).
    assert_eq!(emu.read_u32(0x5407_a2e0 + 0x88), 0x5393_24f8);
    assert_eq!(emu.read_u32(0x5407_a2e0 + 0xac), 0x5393_08c8);
    let lcd_vt = OBJ_BASE_VA + 0x6000;
    let panel = OBJ_BASE_VA + 0x6400;
    let panel_vt = OBJ_BASE_VA + 0x6800;
    let tp_holder = OBJ_BASE_VA + 0x6c00;
    let vfn_is_on = FAKE_VFN_BASE;
    let vfn_bl_off = FAKE_VFN_BASE + 4;
    let vfn_slpin = FAKE_VFN_BASE + 8;
    let vfn_slpin_waits = FAKE_VFN_BASE + 12;
    emu.write_u32(lcd, lcd_vt);
    emu.write_u32(lcd + 0x6c4, panel);
    emu.write_u8(lcd + 0x6ec, 0);
    emu.write_u32(lcd_vt + 0x20, vfn_is_on);
    emu.write_u32(lcd_vt + 0x88, 0x5393_24f8);
    emu.write_u32(lcd_vt + 0x90, vfn_bl_off);
    emu.write_u32(lcd_vt + 0xac, 0x5393_08c8);
    emu.write_u32(panel, panel_vt);
    emu.write_u32(panel_vt + 0x34, vfn_slpin);
    emu.write_u32(panel_vt + 0x48, vfn_slpin_waits);
    emu.stub_ret(vfn_is_on, 1); // still powered on (only DISPOFF ran)
    emu.stub_ret(vfn_bl_off, 0);
    emu.stub_ret(vfn_slpin, 0);
    emu.stub_ret(vfn_slpin_waits, 5);
    emu.stub_ret(0x5393_838c, tp_holder);
    emu.stub_ret(0x5393_87ec, 0);
    emu.stub_ret(0x5392_b544, 1); // WaitVsync
    emu.stub_ret(0x5392_b42c, 0);
    emu.stub_ret(0x5392_c964, 0); // stop output DMA (r1 == 1)
    emu.stub_ret(0x5392_e7a4, 0); // base OnStop

    emu.seed_aapcs([0, 2, 0, 0]);
    emu.set_reg(RegisterARM::R4, lcd);
    emu.clear_trace();
    emu.run_until(0x5392_fea0, 0x5392_feac, 32)
        .expect("ScreenLcd OnStop -> OnPowerOff(1)");
    assert_eq!(emu.calls.iter().filter(|c| c.va == vfn_bl_off).count(), 1);
    assert_eq!(emu.calls.iter().filter(|c| c.va == vfn_slpin).count(), 1);
    assert_eq!(emu.calls.iter().filter(|c| c.va == 0x5392_b544).count(), 6); // 1 + 5 Vsyncs
    assert_eq!(emu.calls.iter().filter(|c| c.va == 0x5392_c964).count(), 1);
    assert_eq!(emu.calls.iter().filter(|c| c.va == 0x5392_e7a4).count(), 1);
}

#[test]
fn uc_ui_10_real_v121_reset_autozero_and_killswitch_matrix() {
    let Some(img) = load_real_rtos() else { return };
    let patched = patched_rtos(img.bytes(), &GR4_UI_HUNKS);
    let mut emu = UiEmu::new(&patched, EmuOpts::default());

    emu.set_killsw(CFW_BOOT_MAGIC, 0xffff_ffff, 0xffff_ffff);
    emu.seed_aapcs([0, 0, 0, 0]);
    emu.run_until(0x5300_038c, 0x5300_03a8, 4).unwrap();
    for va in [
        CFW_KILLSW_MAGIC_VA,
        CFW_KILLSW_FLAGS_VA,
        CFW_KILLSW_FAULT_VA,
    ] {
        assert_eq!(emu.read_u32(va), 0);
    }

    let cases = [
        (
            0,
            CFW_UI_T2_REQUIRED_MASK,
            0,
            GR4_UI_STATE_MAGIC,
            0xffff_ffff,
            0,
        ),
        (
            0x3134_5247,
            CFW_UI_T2_REQUIRED_MASK,
            0,
            GR4_UI_STATE_MAGIC,
            0xffff_ffff,
            0,
        ),
        (
            CFW_BOOT_MAGIC,
            CFW_FLAG_INSTANT_UI,
            0,
            GR4_UI_STATE_MAGIC,
            UI_F_ALL_MASK,
            0,
        ),
        (
            CFW_BOOT_MAGIC,
            CFW_FLAG_MASTER_ARMED,
            0,
            GR4_UI_STATE_MAGIC,
            UI_F_ALL_MASK,
            0,
        ),
        (
            CFW_BOOT_MAGIC,
            CFW_UI_T2_REQUIRED_MASK,
            CFW_FAULT_INSTANT_UI,
            GR4_UI_STATE_MAGIC,
            UI_F_ALL_MASK,
            0,
        ),
        (
            CFW_BOOT_MAGIC,
            CFW_UI_T2_REQUIRED_MASK,
            CFW_FLAG_MASTER_ARMED,
            GR4_UI_STATE_MAGIC,
            UI_F_ALL_MASK,
            0,
        ),
        (
            CFW_BOOT_MAGIC,
            CFW_UI_T2_REQUIRED_MASK,
            0,
            0,
            UI_F_ALL_MASK,
            0,
        ),
        (
            CFW_BOOT_MAGIC,
            CFW_UI_T1_REQUIRED_MASK,
            0,
            GR4_UI_STATE_MAGIC,
            0xffff_ffff,
            UI_F_STATE_ARMED | UI_F_TIER1_MASK,
        ),
        (
            CFW_BOOT_MAGIC,
            CFW_UI_T2_REQUIRED_MASK,
            CFW_FAULT_INSTANT_UI_T2,
            GR4_UI_STATE_MAGIC,
            0xffff_ffff,
            UI_F_STATE_ARMED | UI_F_TIER1_MASK,
        ),
        (
            CFW_BOOT_MAGIC,
            CFW_UI_T2_REQUIRED_MASK,
            0,
            GR4_UI_STATE_MAGIC,
            0xffff_ffff,
            UI_F_STATE_ARMED | UI_F_ALL_MASK,
        ),
        (
            CFW_BOOT_MAGIC,
            CFW_UI_T2_REQUIRED_MASK,
            0,
            GR4_UI_STATE_MAGIC,
            0,
            UI_F_STATE_ARMED,
        ),
    ];
    for (km, kf, kflt, um, uf, exp) in cases {
        emu.set_killsw(km, kf, kflt);
        emu.set_ui_state(Gr4UiState {
            magic: um,
            flags: uf,
            ..Gr4UiState::ZEROED
        });
        emu.seed_aapcs([0xa0, 0xa1, 0xa2, 0xa3]);
        emu.run_until(GR4_UI_CAVE_VA, RETURN_VA, 4).unwrap();
        assert_eq!(
            emu.reg(RegisterARM::R12),
            exp,
            "({km:#x},{kf:#x},{kflt:#x},{um:#x},{uf:#x})"
        );
        assert_eq!(
            [
                emu.reg(RegisterARM::R0),
                emu.reg(RegisterARM::R1),
                emu.reg(RegisterARM::R2),
                emu.reg(RegisterARM::R3),
            ],
            [0xa0, 0xa1, 0xa2, 0xa3]
        );
        assert_eq!(emu.reg(RegisterARM::LR), RETURN_VA);
        emu.assert_callee_saved("ui_read_flags");
    }
}

#[test]
fn uc_ui_11_real_v121_playback_to_shooting_and_lvc_pre_12b() {
    let Some(img) = load_real_rtos() else { return };
    let patched = patched_rtos(img.bytes(), &GR4_UI_HUNKS);
    let mut emu = UiEmu::new(&patched, EmuOpts::default());
    emu.set_killsw(CFW_BOOT_MAGIC, CFW_UI_T2_REQUIRED_MASK, 0);
    emu.set_ui_state(Gr4UiState::armed(UI_F_ALL_MASK));

    // Playback -> shooting switch: AppStartUpModel::0x5325_f6a4 (AppEvent 0x147), 0 Task::Delay.
    let startup = OBJ_BASE_VA;
    let ev = OBJ_BASE_VA + 0x100;
    emu.write_u8(startup + 5, 1);
    emu.write_u16(ev, 0x0147);
    emu.stub_ret(0x5325_f074, 0);
    emu.stub_ret(0x5325_f050, 0);
    emu.stub_ret(0x5390_a920, 0);
    emu.seed_aapcs([startup, ev, 0, 0]);
    emu.clear_trace();
    emu.run_until(0x5325_f6a4, RETURN_VA, 16).unwrap();
    assert_eq!(emu.read_u8(startup + 5), 0);
    assert_eq!(emu.call_vas(), vec![0x5325_f074, 0x5325_f050]);

    // LiveViewController::OnStart (0x5318_f6d0) pre-0x12b smoke (zeroed/not-ready state).
    let lvc = OBJ_BASE_VA + 0x2000;
    emu.zero(lvc, 0x1000);
    emu.stub_ret(0x5324_0cac, OBJ_BASE_VA + 0x4000);
    emu.stub_ret(0x5324_0f40, OBJ_BASE_VA + 0x4100);
    emu.stub_ret(0x5324_10c0, OBJ_BASE_VA + 0x4200);
    emu.stub_ret(0x5324_1df4, OBJ_BASE_VA + 0x4300);
    emu.stub_ret(0x5326_1a4c, 0x33);
    emu.stub_ret(0x5326_fc14, 0);
    emu.stub_ret(0x5318_ae1c, 0);
    emu.stub_ret(0x533e_b8d0, 0);
    emu.stub_ret(0x5318_ac14, 0);
    emu.stub_ret(0x5318_f67c, 0);
    emu.stub_ret(0x5318_beb8, 0);
    emu.stub_ret(0x5391_6230, 0);
    emu.seed_aapcs([lvc, 0, 0, 0]);
    emu.clear_trace();
    emu.run_until(0x5318_f6d0, RETURN_VA, 32).unwrap();
    emu.assert_callee_saved("LiveViewController::OnStart");
    assert_eq!(emu.read_u32(lvc + 0x2d8), 0x33);
    assert_eq!(
        emu.calls.iter().find(|c| c.va == 0x5326_1a4c).unwrap().r1,
        15
    );
    assert_eq!(emu.calls.iter().filter(|c| c.va == 0x5391_6230).count(), 0);
    assert_eq!(emu.calls.iter().filter(|c| c.va == 0x5390_a920).count(), 0);

    // Late AppEvent 0x12b handler at 0x5319_01a8 -> 0x5318_ae60.
    for (ready, exp_flag) in [(0u32, 1u8), (1u32, 0u8)] {
        emu.write_u8(lvc + 0x4e5, 1);
        emu.stub_ret(0x5326_f090, ready);
        emu.seed_aapcs([0, 0, 0, 0]);
        emu.set_reg(RegisterARM::R6, lvc);
        emu.run_until(0x5319_01a8, 0x5319_011c, 16).unwrap();
        assert_eq!(emu.read_u8(lvc + 0x4e5), exp_flag);
    }
}

fn build_ui_patchset() -> gr_fw::targets::ricoh_gr4_cfw::PatchSet {
    use gr_fw::targets::ricoh_gr4_cfw::{PatchPillar, PatchSet, RtosCaveBlob, RtosHunk};
    PatchSet {
        label: "gr4-v1.21-instant-ui".to_owned(),
        rtos_hunks: GR4_UI_HUNKS
            .iter()
            .map(|h| RtosHunk {
                name: h.id.to_owned(),
                pillar: PatchPillar::InstantUi,
                va: h.va,
                expected_stock: h.expected_stock.to_vec(),
                replacement: h.replacement.to_vec(),
            })
            .collect(),
        rtos_caves: vec![RtosCaveBlob {
            name: "gr4_ui_cave".to_owned(),
            va: GR4_UI_CAVE_VA,
            bytes: GR4_UI_CAVE_BYTES.to_vec(),
        }],
        initfs_overlays: Vec::new(),
    }
}

#[test]
fn synthetic_cfw_core_abi_and_patchset_compatibility() {
    use gr_fw::targets::ricoh_gr4_cfw as cfw;
    use gr_fw_hooks::targets::ricoh_gr4_cfw_ui as ui;

    assert_eq!(ui::CFW_KILLSW_MAGIC_VA, cfw::CFW_KILLSW_MAGIC_VA);
    assert_eq!(ui::CFW_KILLSW_FLAGS_VA, cfw::CFW_KILLSW_FLAGS_VA);
    assert_eq!(ui::CFW_KILLSW_FAULT_VA, cfw::CFW_KILLSW_FAULT_VA);
    assert_eq!(ui::CFW_KILLSW_LMA_VA, cfw::CFW_KILLSW_LMA_START_VA);
    assert_eq!(ui::CFW_KILLSW_LEN, cfw::CFW_KILLSW_SLOT_LEN);
    assert_eq!(ui::CFW_BOOT_MAGIC, cfw::CFW_BOOT_MAGIC);
    assert_eq!(ui::CFW_FLAG_INSTANT_UI, cfw::CFW_FLAG_INSTANT_UI_T1);
    assert_eq!(ui::CFW_FLAG_INSTANT_UI_T2, cfw::CFW_FLAG_INSTANT_UI_T2);
    assert_eq!(ui::CFW_FLAG_BATTERY, cfw::CFW_FLAG_BATTERY_T1);
    assert_eq!(ui::CFW_FLAG_BATTERY_T2, cfw::CFW_FLAG_BATTERY_T2);
    assert_eq!(ui::CFW_FLAG_MASTER_ARMED, cfw::CFW_FLAG_MASTER_ARMED);
    assert_eq!(ui::GR4_LINUX_IPC_VA, cfw::LINUX_IPC_MAGIC_VA);
    assert_eq!(ui::GR4_LINUX_IPC_FLAGS_VA, cfw::LINUX_IPC_FLAGS_VA);
    assert_eq!(ui::GR4_LINUX_IPC_MAGIC, cfw::LINUX_IPC_MAGIC);
    assert_eq!(ui::GR4_V121_FWDC248B_SHA256, cfw::STOCK_V121_PACKED_SHA256);
    assert_eq!(ui::GR4_V121_FULL_SHA256, cfw::STOCK_V121_UNPACKED_SHA256);
    assert_eq!(ui::GR4_V121_RTOS_SHA256, cfw::STOCK_V121_RTOS_SHA256);

    let layout = build_ui_patchset()
        .validate()
        .expect("UI PatchSet must pass ricoh_gr4_cfw::PatchSet::validate");
    assert_eq!(layout.total_hunk_bytes, 22 * 4);
    assert_eq!(layout.total_cave_bytes, GR4_UI_CAVE_BYTES.len());
    assert!(layout.uses_ro_ext);
    assert_eq!(
        cfw::find_forbidden_va_overlap(
            GR4_UI_CAVE_VA,
            GR4_UI_CAVE_VA + ui::GR4_UI_CAVE_RESERVED_BYTES as u32,
        ),
        None
    );
}

#[test]
fn uc_ui_12_real_v121_ap6_ro_cpacr0_and_image1_faults() {
    let Some(img) = load_real_rtos() else { return };
    let patched = patched_rtos(img.bytes(), &GR4_UI_HUNKS);
    verify_fault_gates(&patched);
}

#[test]
fn synthetic_f1_mode6_recovery_veneers_execute_with_ro_ext_unmapped() {
    // F1/R1 regression: simulate Mode-6 recovery / updater boot where ONLY the
    // stock RTOS span `[0x5300_0000, 0x5440_ce00)` is mapped and the entire
    // `RO_EXT` region `[0x5440_0000, 0x5448_0000)` is UNMAPPED. Every UI hook
    // reachable in Mode 6 must execute cleanly through its in-stock-span
    // recovery veneer at `0x5300_3db0..0x5300_3ff0` with zero `RO_EXT` fetch.
    let stock = make_synthetic_stock_rtos();
    let patched = patched_rtos(&stock, &GR4_UI_HUNKS);
    let mut emu = UiEmu::new(
        &patched,
        EmuOpts {
            map_cave: false,
            map_ui_state: false,
            enable_vfp: false,
        },
    );
    emu.set_killsw(0, 0, 0);

    let veneered_ids = [
        "UI-T1-03",
        "UI-T2-01",
        "UI-T2-02",
        "UI-T2-03a",
        "UI-T2-03b",
        "UI-T1-07",
        "UI-T1-06",
        "UI-T1-11a",
        "UI-T1-11b",
    ];
    for id in veneered_ids {
        let p = ALL_22_PROBES.iter().find(|p| p.id == id).expect("probe");
        let h = hunk_by_id(id).expect("hunk");
        match h.kind {
            UiHunkKind::Branch => emu.stop_at(p.stock_target),
            UiHunkKind::BranchLink | UiHunkKind::VtableWord => {
                emu.stub_ret(p.stock_target, 0x1234_5678);
            }
        }
        emu.calls.clear();
        emu.seed_aapcs(p.args);
        let until = match h.kind {
            UiHunkKind::Branch => p.stock_target,
            UiHunkKind::BranchLink | UiHunkKind::VtableWord => h.va + 4,
        };
        let stop = emu
            .run_until(h.va, until, 8)
            .unwrap_or_else(|e| panic!("F1 Mode-6 veneer failed for {id} with RO_EXT unmapped: {e:?}"));
        assert_eq!(stop, until, "F1 Mode-6 veneer {id}");
        emu.assert_callee_saved(id);
    }
}
