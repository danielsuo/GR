#![forbid(unsafe_code)]

//! Deterministic Unicorn 2.1.5 ARMv7-A Cortex-A7 cold-emulation suite for the
//! Ricoh GR IV (`KB636`, `v1.21`) Extended Battery Life ("Eco-Instant") `AP=6`
//! RO code cave (`0x5445_0000`, 13 `A7RTOS` hunks: `10` T1 + `3` T2), the shared
//! normal-boot `C:\GR\ENABLE.CFG` opt-in loader (`boot_gate` @ `0x5440_f000`,
//! `BG-01` @ `0x53aa_3a54`), and Core 3 Linux `INITFS` transforms.
//!
//! - Synthetic tests (`synthetic_*`) always run offline in CI with zero
//!   firmware binaries.
//! - Real-binary tests (`uc_bt_00..=05`) are gated on `GR_FW_DIR` (pointing to
//!   the directory containing `gr4_full.bin`, or to a parent directory holding
//!   `unpacked/gr4_full.bin` and `gr4_rootfs/`). Set `GR4_REQUIRE_FW=1` to fail
//!   instead of skipping when `GR_FW_DIR` or `gr4_rootfs/` is absent.
//! - Memory discipline: `RTOS`, `GR4_BOOT_GATE_RO_EXT`, and `GR4_BATT_RO_EXT`
//!   are mapped strictly `Prot::READ | Prot::EXEC` (`AP=6` RO), the entire
//!   `IMAGE1` arena (`0x5d8a_0000..0x8000_0000`) stays unmapped and faulting,
//!   and `CPACR.cp10/cp11 = 0` disables VFP/NEON everywhere except the explicit
//!   stock `v1.21` `HasImuMoved` (`0x5326_0ccc`) VFP oracle comparison.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;
use std::sync::OnceLock;

use gr_fw::{parse_partitions, PartitionKind};
use gr_fw_hooks::targets::ricoh_gr4_cfw_batt::{
    build_bled_eco, build_netmgrd_eco, build_sysmgrd_eco, build_webapid_eco,
    find_batt_fence_overlap, transform_ble_enable_sh, transform_rc_local, transform_shutdown_sh,
    transform_start_wlan_sh, transform_stop_wlan_sh, BattInitfsOptions, BattRtosHunk, BattTier,
    ElfPatchSite, Gr4BattState, BLED_POLL_SITES, BT_DEFAULT_DIM_NT, BT_DEFAULT_IMU_THRESH_HALFDEG,
    BT_DEFAULT_LPM_DEMOTE_S, BT_DEFAULT_MONPS_MS, BT_DEFAULT_SLEEP_CAP_S, BT_F_DEFAULT_MASK,
    GR4_BATT_CAVE_BYTES, GR4_BATT_FENCED_PARTITIONS, GR4_BATT_FENCED_VA_RANGES, GR4_BATT_HUNKS,
    GR4_BATT_RO_EXT_VA, GR4_BATT_STATE_LEN, GR4_BATT_STATE_MAGIC, GR4_BATT_STATE_VA,
    GR4_V121_INITFS_SHA256, NETMGRD_POLL_SITES, SYSMGRD_BLE_ADV_SITES, SYSMGRD_POLL_SITES,
    WEBAPID_POLL_SITES,
};
use gr_fw_hooks::targets::ricoh_gr4_cfw_gate::{
    cfw_diag_magic, cfw_enable_flags_from_mask, encode_enable_cfg, encode_enable_cfg_with_wifi,
    parse_enable_cfg_mask, BG_DIAG_ATTR_OR_SIZE, BG_DIAG_CRC_FAIL, BG_DIAG_ENABLE_ZERO,
    BG_DIAG_MODEL_BLOCK, BG_DIAG_MOUNT_WAIT_FAIL, BG_DIAG_NON_NORMAL_MODE, BG_DIAG_NO_CARD,
    BG_DIAG_NO_PILLAR, BG_DIAG_OPEN_FAIL, BG_DIAG_READ_FAIL, BG_DIAG_STAT_FAIL,
    BG_SD_MOUNT_WAIT_MS, CFW_BOOT_MAGIC, CFW_FLAG_AF_DEFAULT, CFW_FLAG_BATTERY,
    CFW_FLAG_BATTERY_DEFAULT, CFW_FLAG_BATTERY_T2, CFW_FLAG_INSTANT_UI_DEFAULT,
    CFW_FLAG_MASTER_ARMED, CFW_FLAG_WIFI_DEFAULT, CFW_KILLSW_FAULT_VA, CFW_KILLSW_FLAGS_VA,
    CFW_KILLSW_LEN, CFW_KILLSW_LMA_VA, CFW_KILLSW_MAGIC_VA, ENABLE_CFG_CAMERA_PATH,
    ENABLE_CFG_MAX_BYTES, FS_OPEN_MODE_RDONLY, GR4_ABOUT_VER_BADGE_HUNK, GR4_BOOT_GATE_CAVE_BYTES,
    GR4_BOOT_GATE_HUNK, GR4_BOOT_GATE_RO_EXT_VA, GR4_BOOT_GATE_SCRATCH_END_VA,
    GR4_BOOT_GATE_SCRATCH_VA, GR4_IPC_WIPE_END_VA, GR4_IPC_WIPE_START_VA, GR4_LINUX_IPC_FLAGS_VA,
    GR4_LINUX_IPC_MAGIC, GR4_LINUX_IPC_VA, GR4_RECOVERY_VENEERS_BYTES, GR4_RECOVERY_VENEERS_VA,
    GR4_RW_WIPE_END_VA, GR4_RW_WIPE_START_VA, GR4_UI_FLAGS_DEFAULT, GR4_UI_LPM_BL_ONLY_VA,
    GR4_UI_STATE_MAGIC, GR4_UI_STATE_VA, GR4_V121_FULL_SHA256, GR4_V121_FWDC248B_SHA256,
    GR4_V121_RTOS_BASE_VA, GR4_V121_RTOS_FULL_OFFSET, GR4_V121_RTOS_SHA256, GR4_V121_RTOS_SIZE,
    GR4_WIFI_STATE_END_VA, GR4_WIFI_STATE_VA, STOCK_BOOT_MAILBOX_VA, STOCK_BOOT_REASON_VA,
    STOCK_MENU_POWER_FLAG_MAGIC, STOCK_MENU_POWER_FLAG_VA, STOCK_VA_BOOT_GATE_CALLER,
    STOCK_VA_BOOT_GATE_CONT, STOCK_VA_BOOT_MODE_FORK, STOCK_VA_FILESYSTEM_VTBL,
    STOCK_VA_FILE_INFO_VTBL, STOCK_VA_FS_CLOSE, STOCK_VA_FS_GET_FILE_INFO, STOCK_VA_FS_OPEN,
    STOCK_VA_FS_READ, STOCK_VA_GET_BOOT_REASON, STOCK_VA_IS_MENU_POWER, STOCK_VA_IS_SD_PRESENT,
    STOCK_VA_NORMAL_BOOT, STOCK_VA_STORAGE_WAIT_MOUNT, STOCK_VA_TEXTVIEW_SET_TEXT,
    STOCK_VA_WAIT_SD_MOUNT, SYM_BG_CRC32_IEEE, SYM_BG_PARSE_ENABLE_CFG,
};
use gr_sim_cpu_rtos::harness::CALLEE_SAVED_GPR_SENTINELS;
use gr_sim_cpu_rtos::{firmware_dir_from_env, sha256_hex, GR_FW_DIR_ENV};
use unicorn_engine::unicorn_const::{uc_error, Arch, HookType, MemType, Mode, Prot};
use unicorn_engine::{ArmCpuModel, RegisterARM, RegisterARMCP, Unicorn};

const RTOS_MAP_SIZE: u64 = 0x0140_d000;
const DATA_VMA_BASE: u32 = 0x5500_0000;
const DATA_MAP_SIZE: u64 = 0x0005_9000; // covers 0x5500_0000..0x5505_9000 (incl. guard @ 0x5505_8500)
const LOG_BSS_PAGE: u32 = 0x553a_2000; // covers printf init byte 0x553a_25e8 & logctrl 0x553a_25ec
const IPC_MAP_SIZE: u64 = 0x2000; // covers 0x50ac_0000..0x50ac_2000 (incl. guard @ 0x50ac_1060)
const RW_MAP_SIZE: u64 = 0x4000; // covers 0x58fe_0000..0x58fe_4000 (incl. guard @ 0x58fe_3000)

const SENTINEL_PAGE: u32 = 0x0004_0000;
const RETURN_VA: u32 = 0x0004_0000;
const PROBE_VA: u32 = 0x0004_0800;

const WORK_BASE: u32 = 0x2000_0000;
const WORK_SIZE: u64 = 0x0004_0000;
const STACK_BASE: u32 = 0x2000_0000;
const STACK_TOP: u32 = 0x2000_f000;
const STACK_END: u32 = 0x2001_0000;
const OBJ_BASE: u32 = 0x2001_0000;

const ARM_NOP: u32 = 0xe320_f000;
const ARM_WFE: u32 = 0xe320_f002;
const ARM_WFI: u32 = 0xe320_f003;
const ARM_BX_LR: u32 = 0xe12f_ff1e;
const ARM_DSB_SY: u32 = 0xf57f_f04f;
const ARM_DMB_ISH: u32 = 0xf57f_f05b;

// Stock v1.21 callees referenced by gr4_batt_cave.ld and real-binary slices.
const VA_GET_APP_MODELS: u32 = 0x5324_0cac;
const VA_GET_SCREEN_MODEL: u32 = 0x5324_1060;
const VA_ASM_IS_MONPS_EN: u32 = 0x5326_0a08;
const VA_ASM_CAN_MONPS: u32 = 0x5326_0a2c;
const VA_ASM_GET_MONPS_MS: u32 = 0x5326_0ae8;
const VA_ASM_ENTER_MONPS: u32 = 0x5326_0b28;
const VA_ASM_ENTER_SLEEP: u32 = 0x5326_0b74;
const VA_ASM_EXIT_MONPS: u32 = 0x5326_0bc4;
const VA_ASM_HAS_IMU_MOVED: u32 = 0x5326_0ccc;
const VA_ASM_START_TIMER: u32 = 0x5326_0d7c;
const VA_APP_TIMER_START: u32 = 0x5326_1a4c;
const VA_CALC_AUTOBRIGHT_NT: u32 = 0x5326_a7c4;
const VA_SCREEN_POWER_OFF: u32 = 0x5326_b7d4;
const VA_UD_GET_SLEEP_SEC: u32 = 0x5329_f788;
const VA_WL_INIT: u32 = 0x535f_96b0;
const VA_WL_SET_POWER: u32 = 0x535f_9800;
const VA_GET_SYS_DATA_MGR: u32 = 0x5375_0a58;
const VA_GET_LEVEL_ROLL: u32 = 0x5377_be84;
const VA_GET_LEVEL_PITCH: u32 = 0x5377_bec8;
const VA_MUTEX_LOCK: u32 = 0x5390_85c8;
const VA_MUTEX_UNLOCK: u32 = 0x5390_871c;
const VA_GET_TICK_MS: u32 = 0x5390_9b08;
const VA_PRINTF_RET0: u32 = 0x5391_4ffc;
const VA_PRINTF_CONT: u32 = 0x5391_5028;
const VA_SCREEN_SET_BRIGHTNESS: u32 = 0x5392_371c;
const VA_IDLE_LOOP: u32 = 0x53ad_3c74;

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
struct MemWrite {
    addr: u32,
    size: usize,
    value: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OrderEvent {
    Write(u32, u32),
    DsbSy,
    DmbIsh,
    Wfe,
    Wfi,
    Call(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CallRecord {
    va: u32,
    r0: u32,
    r1: u32,
    r2: u32,
    r3: u32,
    sp: u32,
    lr: u32,
    stack: [u32; 3],
}

#[derive(Default)]
struct TraceData {
    breakpoints: BTreeSet<u32>,
    skip_once: Option<u32>,
    hit_bp: Option<u32>,
    writes: Vec<MemWrite>,
    stack_writes: usize,
    batt_state_reads: usize,
    events: Vec<OrderEvent>,
    record_events: bool,
    record_writes: bool,
    cave_insns: usize,
    stop_on_wfe_wfi: bool,
}

struct Emu<'a> {
    uc: Unicorn<'a, Rc<RefCell<TraceData>>>,
    trace: Rc<RefCell<TraceData>>,
    hooked_bps: BTreeSet<u32>,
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
    let boot_va = u64::from(SENTINEL_PAGE + 0x100);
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
    let mut bytes = Vec::with_capacity(insns.len() * 4 + 4);
    for &w in insns {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes.extend_from_slice(&ARM_NOP.to_le_bytes());
    uc.mem_write(boot_va, &bytes).expect("write vfp init");
    uc.emu_start(boot_va, boot_va + (insns.len() * 4) as u64, 0, 32)
        .expect("run vfp init");
}

fn is_tracked_order_addr(a: u32) -> bool {
    matches!(
        a,
        CFW_KILLSW_MAGIC_VA
            | CFW_KILLSW_FLAGS_VA
            | CFW_KILLSW_FAULT_VA
            | GR4_UI_STATE_VA
            | GR4_UI_LPM_BL_ONLY_VA
            | GR4_BATT_STATE_VA
            | GR4_LINUX_IPC_VA
            | GR4_LINUX_IPC_FLAGS_VA
    ) || a == GR4_UI_STATE_VA + 4
        || a == GR4_BATT_STATE_VA + 4
}

impl Emu<'_> {
    fn new(rtos: Option<&[u8]>, enable_vfp: bool, trace_caves: bool) -> Self {
        let trace = Rc::new(RefCell::new(TraceData {
            record_writes: true,
            ..TraceData::default()
        }));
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
        if let Some(img) = rtos {
            uc.mem_write(u64::from(GR4_V121_RTOS_BASE_VA), img)
                .expect("write RTOS");
        }

        // Map both AP=6 RO+X caves strictly READ | EXEC (0x5440_f000, 0x5445_0000).
        uc.mem_map(
            u64::from(GR4_BOOT_GATE_RO_EXT_VA),
            0x1000,
            Prot::READ | Prot::EXEC,
        )
        .expect("map boot_gate RX");
        uc.mem_write(
            u64::from(GR4_BOOT_GATE_RO_EXT_VA),
            &GR4_BOOT_GATE_CAVE_BYTES,
        )
        .expect("write boot_gate cave");

        uc.mem_map(
            u64::from(GR4_BATT_RO_EXT_VA),
            0x1000,
            Prot::READ | Prot::EXEC,
        )
        .expect("map batt RX");
        uc.mem_write(u64::from(GR4_BATT_RO_EXT_VA), &GR4_BATT_CAVE_BYTES)
            .expect("write batt cave");

        // RW regions (IMAGE1 0x5d8a_0000..0x8000_0000 intentionally unmapped).
        for (base, len) in [
            (DATA_VMA_BASE, DATA_MAP_SIZE),
            (LOG_BSS_PAGE, 0x1000),
            (STOCK_BOOT_MAILBOX_VA, 0x1000),
            (GR4_IPC_WIPE_START_VA, IPC_MAP_SIZE),
            (GR4_RW_WIPE_START_VA, RW_MAP_SIZE),
            (WORK_BASE, WORK_SIZE),
        ] {
            uc.mem_map(u64::from(base), len, Prot::READ | Prot::WRITE)
                .expect("map RW");
        }

        uc.mem_map(u64::from(SENTINEL_PAGE), 0x1000, Prot::READ | Prot::EXEC)
            .expect("map sentinel RX");
        uc.mem_write(u64::from(RETURN_VA), &ARM_NOP.to_le_bytes())
            .expect("write return nop");

        configure_vfp(&mut uc, enable_vfp);

        uc.add_mem_hook(
            HookType::MEM_WRITE,
            0,
            0xffff_ffff,
            |uc, _mt: MemType, addr, size, value| {
                let a = addr as u32;
                let mut st = uc.get_data().borrow_mut();
                if (STACK_BASE..STACK_END).contains(&a) {
                    st.stack_writes += 1;
                } else {
                    if st.record_writes {
                        st.writes.push(MemWrite {
                            addr: a,
                            size,
                            value: value as u64,
                        });
                    }
                    if st.record_events && is_tracked_order_addr(a) {
                        st.events.push(OrderEvent::Write(a, value as u32));
                    }
                }
                true
            },
        )
        .expect("mem write hook");

        uc.add_mem_hook(
            HookType::MEM_READ,
            u64::from(GR4_BATT_STATE_VA),
            u64::from(GR4_BATT_STATE_VA + GR4_BATT_STATE_LEN as u32 - 1),
            |uc, _mt: MemType, _addr, _size, _value| {
                uc.get_data().borrow_mut().batt_state_reads += 1;
                true
            },
        )
        .expect("batt state read hook");

        if trace_caves {
            for (start, len) in [
                (
                    GR4_BOOT_GATE_RO_EXT_VA,
                    GR4_BOOT_GATE_CAVE_BYTES.len() as u32,
                ),
                (GR4_BATT_RO_EXT_VA, GR4_BATT_CAVE_BYTES.len() as u32),
                (VA_IDLE_LOOP, 8),
            ] {
                uc.add_code_hook(
                    u64::from(start),
                    u64::from(start + len - 4),
                    |uc, addr, _size| {
                        let mut raw = [0u8; 4];
                        if uc.mem_read(addr, &mut raw).is_err() {
                            return;
                        }
                        let insn = u32::from_le_bytes(raw);
                        let mut stop = false;
                        {
                            let mut st = uc.get_data().borrow_mut();
                            st.cave_insns += 1;
                            if st.record_events {
                                match insn {
                                    ARM_DSB_SY => st.events.push(OrderEvent::DsbSy),
                                    ARM_DMB_ISH => st.events.push(OrderEvent::DmbIsh),
                                    ARM_WFE => st.events.push(OrderEvent::Wfe),
                                    ARM_WFI => st.events.push(OrderEvent::Wfi),
                                    _ => {}
                                }
                            }
                            if st.stop_on_wfe_wfi && (insn == ARM_WFE || insn == ARM_WFI) {
                                st.hit_bp = Some(addr as u32);
                                stop = true;
                            }
                        }
                        if stop {
                            let _ = uc.emu_stop();
                        }
                    },
                )
                .expect("cave trace hook");
            }
        }

        Self {
            uc,
            trace,
            hooked_bps: BTreeSet::new(),
        }
    }

    fn set_bp(&mut self, va: u32) {
        self.trace.borrow_mut().breakpoints.insert(va);
        if self.hooked_bps.insert(va) {
            let _ = self
                .uc
                .ctl_remove_cache(u64::from(va & !0xfff), u64::from((va & !0xfff) + 0x1000));
            self.uc
                .add_code_hook(u64::from(va), u64::from(va), |uc, addr, _size| {
                    let pc = addr as u32;
                    let stop = {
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
                    if stop {
                        let _ = uc.emu_stop();
                    }
                })
                .expect("bp hook");
        }
    }

    fn clear_bps(&mut self) {
        self.trace.borrow_mut().breakpoints.clear();
    }

    fn reset_trace(&mut self) {
        let mut st = self.trace.borrow_mut();
        st.hit_bp = None;
        st.skip_once = None;
        st.writes.clear();
        st.stack_writes = 0;
        st.batt_state_reads = 0;
        st.events.clear();
        st.cave_insns = 0;
    }

    fn w8(&mut self, va: u32, v: u8) {
        self.uc.mem_write(u64::from(va), &[v]).expect("w8");
    }

    fn w16(&mut self, va: u32, v: u16) {
        self.uc
            .mem_write(u64::from(va), &v.to_le_bytes())
            .expect("w16");
    }

    fn w32(&mut self, va: u32, v: u32) {
        self.uc
            .mem_write(u64::from(va), &v.to_le_bytes())
            .expect("w32");
    }

    fn w64(&mut self, va: u32, v: u64) {
        self.uc
            .mem_write(u64::from(va), &v.to_le_bytes())
            .expect("w64");
    }

    fn r8(&self, va: u32) -> u8 {
        let mut b = [0u8; 1];
        self.uc.mem_read(u64::from(va), &mut b).expect("r8");
        b[0]
    }

    fn r32(&self, va: u32) -> u32 {
        let mut b = [0u8; 4];
        self.uc.mem_read(u64::from(va), &mut b).expect("r32");
        u32::from_le_bytes(b)
    }

    fn r64(&self, va: u32) -> u64 {
        let mut b = [0u8; 8];
        self.uc.mem_read(u64::from(va), &mut b).expect("r64");
        u64::from_le_bytes(b)
    }

    fn read_bytes(&self, va: u32, len: usize) -> Vec<u8> {
        self.uc.mem_read_as_vec(u64::from(va), len).expect("read")
    }

    fn write_bytes(&mut self, va: u32, data: &[u8]) {
        self.uc.mem_write(u64::from(va), data).expect("write");
    }

    fn reg(&self, r: RegisterARM) -> u32 {
        self.uc.reg_read(r).expect("reg_read") as u32
    }

    fn set_reg(&mut self, r: RegisterARM, v: u32) {
        self.uc.reg_write(r, u64::from(v)).expect("reg_write");
    }

    fn seed_callee_saved(&mut self) {
        for (&r, &v) in CALLEE_REGS.iter().zip(&CALLEE_SAVED_GPR_SENTINELS) {
            self.set_reg(r, v);
        }
    }

    fn assert_callee_saved(&self, ctx: &str) {
        for (&r, &v) in CALLEE_REGS.iter().zip(&CALLEE_SAVED_GPR_SENTINELS) {
            assert_eq!(self.reg(r), v, "{ctx}: clobbered {r:?}");
        }
    }

    fn set_killsw(&mut self, magic: u32, flags: u32, fault: u32) {
        self.w32(CFW_KILLSW_MAGIC_VA, magic);
        self.w32(CFW_KILLSW_FLAGS_VA, flags);
        self.w32(CFW_KILLSW_FAULT_VA, fault);
    }

    fn set_batt_state(&mut self, st: Gr4BattState) {
        self.write_bytes(GR4_BATT_STATE_VA, &st.to_le_bytes());
    }

    fn get_batt_state(&self) -> Gr4BattState {
        let mut b = [0u8; GR4_BATT_STATE_LEN];
        self.uc
            .mem_read(u64::from(GR4_BATT_STATE_VA), &mut b)
            .expect("read batt state");
        Gr4BattState::from_le_bytes(b)
    }

    fn snapshot_call(&self, va: u32) -> CallRecord {
        let sp = self.reg(RegisterARM::SP);
        CallRecord {
            va,
            r0: self.reg(RegisterARM::R0),
            r1: self.reg(RegisterARM::R1),
            r2: self.reg(RegisterARM::R2),
            r3: self.reg(RegisterARM::R3),
            sp,
            lr: self.reg(RegisterARM::LR),
            stack: [self.r32(sp), self.r32(sp + 4), self.r32(sp + 8)],
        }
    }

    fn run_until<F>(&mut self, start: u32, until: u32, max_insns: usize, mut on_bp: F) -> u32
    where
        F: FnMut(&mut Self, u32) -> Option<u32>,
    {
        // Register `until` as a code-hook breakpoint so Unicorn 2.1.5 cannot
        // skip past a previously translated TB at `until`.
        let added_until = !self.trace.borrow().breakpoints.contains(&until);
        if added_until {
            self.set_bp(until);
        }
        let mut pc = start;
        let result = 'outer: {
            for _ in 0..256 {
                {
                    let mut st = self.trace.borrow_mut();
                    st.hit_bp = None;
                    st.skip_once = if st.breakpoints.contains(&pc) {
                        Some(pc)
                    } else {
                        None
                    };
                }
                self.uc
                    .emu_start(u64::from(pc), u64::from(until), 0, max_insns)
                    .unwrap_or_else(|e| {
                        panic!(
                            "emu_start({pc:#010x} -> {until:#010x}) failed at {:#010x}: {e:?}",
                            self.reg(RegisterARM::PC)
                        )
                    });
                let hit = self.trace.borrow().hit_bp;
                match hit {
                    Some(bp) if bp == until && added_until => break 'outer bp,
                    Some(bp) => {
                        if let Some(next_pc) = on_bp(self, bp) {
                            pc = next_pc;
                            if pc == until {
                                break 'outer pc;
                            }
                        } else {
                            break 'outer bp;
                        }
                    }
                    None => {
                        let cur = self.reg(RegisterARM::PC);
                        assert_eq!(
                            cur, until,
                            "stopped at {cur:#010x} before {until:#010x} (max_insns={max_insns})"
                        );
                        break 'outer cur;
                    }
                }
            }
            panic!("exceeded 256 breakpoint dispatches from {start:#010x}");
        };
        if added_until {
            self.trace.borrow_mut().breakpoints.remove(&until);
        }
        result
    }

    fn read_cstr(&self, va: u32, max: usize) -> String {
        let raw = self.read_bytes(va, max);
        let end = raw.iter().position(|&b| b == 0).expect("NUL-terminated");
        String::from_utf8(raw[..end].to_vec()).expect("UTF-8 cstr")
    }
}

fn hunk(id: &str) -> &'static BattRtosHunk {
    GR4_BATT_HUNKS
        .iter()
        .find(|h| h.id == id)
        .unwrap_or_else(|| panic!("unknown hunk {id}"))
}

fn install_synthetic_hunks(emu: &mut Emu<'_>) {
    emu.write_bytes(GR4_RECOVERY_VENEERS_VA, &GR4_RECOVERY_VENEERS_BYTES);
    for h in &GR4_BATT_HUNKS {
        emu.write_bytes(h.va, &h.replacement);
        emu.w32(h.va + 4, ARM_NOP);
    }
    emu.write_bytes(GR4_BOOT_GATE_HUNK.va, &GR4_BOOT_GATE_HUNK.replacement);
    emu.write_bytes(
        GR4_ABOUT_VER_BADGE_HUNK.va,
        &GR4_ABOUT_VER_BADGE_HUNK.replacement,
    );
    emu.w32(GR4_ABOUT_VER_BADGE_HUNK.va + 4, ARM_NOP);
    emu.w32(STOCK_VA_BOOT_GATE_CONT, ARM_NOP);
    for va in [
        VA_GET_APP_MODELS,
        VA_GET_SCREEN_MODEL,
        VA_ASM_GET_MONPS_MS,
        VA_ASM_EXIT_MONPS,
        VA_ASM_HAS_IMU_MOVED,
        VA_ASM_START_TIMER,
        VA_APP_TIMER_START,
        VA_CALC_AUTOBRIGHT_NT,
        VA_SCREEN_POWER_OFF,
        VA_UD_GET_SLEEP_SEC,
        VA_WL_INIT,
        VA_WL_SET_POWER,
        VA_GET_SYS_DATA_MGR,
        VA_GET_LEVEL_ROLL,
        VA_GET_LEVEL_PITCH,
        VA_PRINTF_RET0,
        VA_PRINTF_CONT,
        VA_SCREEN_SET_BRIGHTNESS,
        STOCK_VA_IS_MENU_POWER,
        STOCK_VA_GET_BOOT_REASON,
        STOCK_VA_IS_SD_PRESENT,
        STOCK_VA_WAIT_SD_MOUNT,
        STOCK_VA_FS_GET_FILE_INFO,
        STOCK_VA_FS_OPEN,
        STOCK_VA_FS_READ,
        STOCK_VA_FS_CLOSE,
    ] {
        emu.w32(va, ARM_BX_LR);
    }
}

fn apply_all_hunks(rtos: &mut [u8]) {
    assert_eq!(rtos.len(), GR4_V121_RTOS_SIZE as usize);
    let rv_off = (GR4_RECOVERY_VENEERS_VA - GR4_V121_RTOS_BASE_VA) as usize;
    rtos[rv_off..rv_off + GR4_RECOVERY_VENEERS_BYTES.len()]
        .copy_from_slice(&GR4_RECOVERY_VENEERS_BYTES);
    for h in &GR4_BATT_HUNKS {
        let off = h.rtos_offset();
        assert_eq!(&rtos[off..off + 4], &h.expected_stock, "{}", h.id);
        rtos[off..off + 4].copy_from_slice(&h.replacement);
    }
    let goff = GR4_BOOT_GATE_HUNK.rtos_offset();
    assert_eq!(
        &rtos[goff..goff + 4],
        &GR4_BOOT_GATE_HUNK.expected_stock,
        "BG-01"
    );
    rtos[goff..goff + 4].copy_from_slice(&GR4_BOOT_GATE_HUNK.replacement);
    let voff = GR4_ABOUT_VER_BADGE_HUNK.rtos_offset();
    assert_eq!(
        &rtos[voff..voff + 4],
        &GR4_ABOUT_VER_BADGE_HUNK.expected_stock,
        "BG-02"
    );
    rtos[voff..voff + 4].copy_from_slice(&GR4_ABOUT_VER_BADGE_HUNK.replacement);
}

fn verify_all_13_hooks_off_and_on(emu: &mut Emu<'_>) {
    let asm_obj = OBJ_BASE + 0x100;
    let scr_obj = OBJ_BASE + 0x300;
    let log_obj = OBJ_BASE + 0x500;
    let mgr_obj = OBJ_BASE + 0x700;
    let lvl_obj = OBJ_BASE + 0x900;
    let wl_obj = OBJ_BASE + 0xb00;
    emu.w32(mgr_obj + 4, lvl_obj);

    // (label, magic, flags, fault, batt_magic, expects_zero_nc_read, t2_only_off)
    let off_cases = [
        ("zeroed", 0, 0, 0, GR4_BATT_STATE_MAGIC, true, false),
        (
            "wrong_magic_le",
            0x3134_5247,
            CFW_FLAG_MASTER_ARMED | CFW_FLAG_BATTERY_DEFAULT,
            0,
            GR4_BATT_STATE_MAGIC,
            true,
            false,
        ),
        (
            "no_master",
            CFW_BOOT_MAGIC,
            CFW_FLAG_BATTERY_DEFAULT,
            0,
            GR4_BATT_STATE_MAGIC,
            true,
            false,
        ),
        (
            "no_b24",
            CFW_BOOT_MAGIC,
            CFW_FLAG_MASTER_ARMED | CFW_FLAG_BATTERY_T2,
            0,
            GR4_BATT_STATE_MAGIC,
            true,
            false,
        ),
        (
            "fault_b24",
            CFW_BOOT_MAGIC,
            CFW_FLAG_MASTER_ARMED | CFW_FLAG_BATTERY_DEFAULT,
            CFW_FLAG_BATTERY,
            GR4_BATT_STATE_MAGIC,
            true,
            false,
        ),
        (
            "fault_b31",
            CFW_BOOT_MAGIC,
            CFW_FLAG_MASTER_ARMED | CFW_FLAG_BATTERY_DEFAULT,
            CFW_FLAG_MASTER_ARMED,
            GR4_BATT_STATE_MAGIC,
            true,
            false,
        ),
        (
            "bad_g4bt",
            CFW_BOOT_MAGIC,
            CFW_FLAG_MASTER_ARMED | CFW_FLAG_BATTERY_DEFAULT,
            0,
            0xdead_0000,
            false,
            false,
        ),
        (
            "no_b25_t2",
            CFW_BOOT_MAGIC,
            CFW_FLAG_MASTER_ARMED | CFW_FLAG_BATTERY,
            0,
            GR4_BATT_STATE_MAGIC,
            true,
            true,
        ),
        (
            "fault_b25_t2",
            CFW_BOOT_MAGIC,
            CFW_FLAG_MASTER_ARMED | CFW_FLAG_BATTERY_DEFAULT,
            CFW_FLAG_BATTERY_T2,
            GR4_BATT_STATE_MAGIC,
            true,
            true,
        ),
    ];

    for (label, magic, flags, fault, bmagic, zero_nc, t2_only) in off_cases {
        for h in &GR4_BATT_HUNKS {
            if t2_only && h.tier != BattTier::Tier2 {
                continue;
            }
            emu.set_killsw(magic, flags, fault);
            let mut st = Gr4BattState::armed_default(BT_F_DEFAULT_MASK);
            st.magic = bmagic;
            emu.set_batt_state(st);
            emu.w32(GR4_UI_STATE_VA, GR4_UI_STATE_MAGIC);
            emu.w8(GR4_UI_LPM_BL_ONLY_VA, 1);
            emu.w8(asm_obj + 0x40, 1); // in_sleep = 1
            emu.w8(scr_obj + 0x0b, 1); // mon_ps = 1
            emu.w8(scr_obj + 0x25, 1);
            emu.w8(log_obj + 0x3b, 0); // uart_en = 0
            emu.w8(log_obj + 0x3f, 0x5a);

            emu.clear_bps();
            emu.reset_trace();
            emu.trace.borrow_mut().stop_on_wfe_wfi = false;
            emu.trace.borrow_mut().record_events = false;
            emu.seed_callee_saved();
            emu.set_reg(RegisterARM::SP, STACK_TOP - 16);
            emu.set_reg(RegisterARM::LR, RETURN_VA);
            emu.w32(STACK_TOP - 16, 0x1111);
            emu.w32(STACK_TOP - 12, 41);
            emu.w32(STACK_TOP - 8, 0x3333);

            let ctx = format!("{label}/{}", h.id);
            match h.id {
                "BT-T1-01" => {
                    emu.set_reg(RegisterARM::R0, asm_obj);
                    emu.set_bp(VA_ASM_EXIT_MONPS);
                    let pc = emu.run_until(h.va, h.va + 4, 200, |_, _| None);
                    assert_eq!(pc, VA_ASM_EXIT_MONPS, "{ctx}");
                    assert_eq!(emu.reg(RegisterARM::R0), asm_obj, "{ctx}");
                    assert_eq!(emu.reg(RegisterARM::LR), h.va + 4, "{ctx}");
                    assert_eq!(emu.trace.borrow().stack_writes, 0, "{ctx}");
                    emu.assert_callee_saved(&ctx);
                }
                "BT-T1-02a" | "BT-T1-02b" => {
                    emu.set_reg(RegisterARM::R0, asm_obj);
                    emu.set_bp(VA_ASM_HAS_IMU_MOVED);
                    let pc = emu.run_until(h.va, h.va + 4, 200, |_, _| None);
                    assert_eq!(pc, VA_ASM_HAS_IMU_MOVED, "{ctx}");
                    assert_eq!(emu.reg(RegisterARM::R0), asm_obj, "{ctx}");
                    assert_eq!(emu.reg(RegisterARM::LR), h.va + 4, "{ctx}");
                    emu.assert_callee_saved(&ctx);
                }
                "BT-T1-03" => {
                    emu.set_reg(RegisterARM::R0, asm_obj);
                    emu.set_bp(VA_ASM_GET_MONPS_MS);
                    let pc = emu.run_until(h.va, h.va + 4, 200, |e, _| {
                        e.set_reg(RegisterARM::R0, 0x1234_5678);
                        e.set_reg(RegisterARM::R1, 0x0000_0002);
                        Some(e.reg(RegisterARM::LR))
                    });
                    assert_eq!(pc, h.va + 4, "{ctx}");
                    assert_eq!(emu.reg(RegisterARM::R0), 0x1234_5678, "{ctx}");
                    assert_eq!(emu.reg(RegisterARM::R1), 0x0000_0002, "{ctx}");
                    emu.assert_callee_saved(&ctx);
                }
                "BT-T1-04" => {
                    emu.set_reg(RegisterARM::R0, asm_obj);
                    emu.set_bp(VA_UD_GET_SLEEP_SEC);
                    let pc = emu.run_until(h.va, h.va + 4, 200, |e, _| {
                        e.set_reg(RegisterARM::R0, 60);
                        Some(e.reg(RegisterARM::LR))
                    });
                    assert_eq!(pc, h.va + 4, "{ctx}");
                    assert_eq!(emu.reg(RegisterARM::R0), 60, "{ctx}");
                    emu.assert_callee_saved(&ctx);
                }
                "BT-T1-05a" | "BT-T1-05b" => {
                    emu.set_reg(RegisterARM::R0, scr_obj);
                    emu.set_reg(RegisterARM::R1, 1);
                    emu.set_reg(RegisterARM::R2, 3);
                    emu.set_reg(RegisterARM::R3, 1);
                    emu.set_bp(VA_SCREEN_SET_BRIGHTNESS);
                    let pc = emu.run_until(h.va, h.va + 4, 200, |_, _| None);
                    assert_eq!(pc, VA_SCREEN_SET_BRIGHTNESS, "{ctx}");
                    let c = emu.snapshot_call(pc);
                    assert_eq!((c.r0, c.r1, c.r2, c.r3), (scr_obj, 1, 3, 1), "{ctx}");
                    assert_eq!(c.stack, [0x1111, 41, 0x3333], "{ctx}");
                    assert_eq!(c.lr, h.va + 4, "{ctx}");
                    emu.assert_callee_saved(&ctx);
                }
                "BT-T1-06" => {
                    emu.set_reg(RegisterARM::R0, scr_obj);
                    emu.set_bp(VA_CALC_AUTOBRIGHT_NT);
                    let pc = emu.run_until(h.va, h.va + 4, 200, |e, _| {
                        e.set_reg(RegisterARM::R0, 1050);
                        Some(e.reg(RegisterARM::LR))
                    });
                    assert_eq!(pc, h.va + 4, "{ctx}");
                    assert_eq!(emu.reg(RegisterARM::R0), 1050, "{ctx}");
                    emu.assert_callee_saved(&ctx);
                }
                "BT-T1-07" => {
                    emu.set_reg(RegisterARM::R0, 0x2001_2000);
                    emu.set_reg(RegisterARM::R1, 40);
                    emu.set_reg(RegisterARM::R2, scr_obj + 4);
                    emu.set_bp(VA_APP_TIMER_START);
                    let pc = emu.run_until(h.va, h.va + 4, 200, |_, _| None);
                    assert_eq!(pc, VA_APP_TIMER_START, "{ctx}");
                    assert_eq!(emu.reg(RegisterARM::R0), 0x2001_2000, "{ctx}");
                    assert_eq!(emu.reg(RegisterARM::R1), 40, "{ctx}");
                    assert_eq!(emu.reg(RegisterARM::R2), scr_obj + 4, "{ctx}");
                    assert_eq!(emu.reg(RegisterARM::LR), h.va + 4, "{ctx}");
                    assert_eq!(emu.r8(scr_obj + 0x25), 1, "{ctx}");
                    emu.assert_callee_saved(&ctx);
                }
                "BT-T1-08" => {
                    emu.set_reg(RegisterARM::R0, asm_obj);
                    emu.set_reg(RegisterARM::R1, 1000);
                    emu.set_bp(VA_ASM_START_TIMER);
                    emu.set_bp(VA_SCREEN_POWER_OFF);
                    let pc = emu.run_until(h.va, h.va + 4, 200, |_, _| None);
                    assert_eq!(pc, VA_ASM_START_TIMER, "{ctx}");
                    assert_eq!(
                        (emu.reg(RegisterARM::R0), emu.reg(RegisterARM::R1)),
                        (asm_obj, 1000)
                    );
                    assert_eq!(emu.reg(RegisterARM::LR), h.va + 4, "{ctx}");
                    assert_eq!(emu.r8(GR4_UI_LPM_BL_ONLY_VA), 1, "{ctx}");
                    emu.assert_callee_saved(&ctx);
                }
                "BT-T2-03" => {
                    emu.set_reg(RegisterARM::R0, wl_obj);
                    emu.set_reg(RegisterARM::R1, 1);
                    emu.set_bp(VA_WL_INIT);
                    emu.set_bp(VA_WL_SET_POWER);
                    let pc = emu.run_until(h.va, h.va + 4, 200, |_, _| None);
                    assert_eq!(pc, VA_WL_INIT, "{ctx}");
                    assert_eq!(
                        (emu.reg(RegisterARM::R0), emu.reg(RegisterARM::R1)),
                        (wl_obj, 1)
                    );
                    assert_eq!(emu.reg(RegisterARM::LR), h.va + 4, "{ctx}");
                    emu.assert_callee_saved(&ctx);
                }
                other => panic!("unhandled {other}"),
            }
            assert_eq!(emu.reg(RegisterARM::SP), STACK_TOP - 16, "{ctx}: sp");
            assert!(
                emu.trace.borrow().writes.is_empty(),
                "{ctx}: non-stack writes"
            );
            if zero_nc {
                assert_eq!(emu.trace.borrow().batt_state_reads, 0, "{ctx}: NC read");
            }
        }
    }

    // --- Kill-switch ON ---
    emu.set_killsw(
        CFW_BOOT_MAGIC,
        CFW_FLAG_MASTER_ARMED | CFW_FLAG_BATTERY_DEFAULT,
        0,
    );

    // BT-T1-01: Defect B2
    let h1 = hunk("BT-T1-01");
    for (in_sleep, expect_call) in [(1u8, false), (0u8, true)] {
        emu.set_batt_state(Gr4BattState::armed_default(BT_F_DEFAULT_MASK));
        emu.w8(asm_obj + 0x40, in_sleep);
        emu.clear_bps();
        emu.reset_trace();
        emu.seed_callee_saved();
        emu.set_reg(RegisterARM::SP, STACK_TOP);
        emu.set_reg(RegisterARM::R0, asm_obj);
        emu.set_bp(VA_ASM_EXIT_MONPS);
        let pc = emu.run_until(h1.va, h1.va + 4, 200, |_, _| None);
        assert_eq!(
            pc,
            if expect_call {
                VA_ASM_EXIT_MONPS
            } else {
                h1.va + 4
            }
        );
        assert_eq!(emu.trace.borrow().stack_writes, 0);
        emu.assert_callee_saved("BT-T1-01 ON");
    }

    // BT-T1-02a / BT-T1-02b: Defect B1 signed IMU deadband + anchor + button-only
    let run_imu = |emu: &mut Emu<'_>, id: &str, roll: i16, pitch: i16| -> u32 {
        let h = hunk(id);
        emu.clear_bps();
        emu.reset_trace();
        emu.seed_callee_saved();
        emu.set_reg(RegisterARM::SP, STACK_TOP);
        emu.set_reg(RegisterARM::R0, asm_obj);
        emu.set_bp(VA_GET_SYS_DATA_MGR);
        emu.set_bp(VA_GET_LEVEL_ROLL);
        emu.set_bp(VA_GET_LEVEL_PITCH);
        emu.run_until(h.va, h.va + 4, 400, |e, bp| {
            let ret = match bp {
                VA_GET_SYS_DATA_MGR => mgr_obj,
                VA_GET_LEVEL_ROLL => {
                    assert_eq!(e.reg(RegisterARM::R0), lvl_obj);
                    i32::from(roll) as u32
                }
                VA_GET_LEVEL_PITCH => {
                    assert_eq!(e.reg(RegisterARM::R0), lvl_obj);
                    i32::from(pitch) as u32
                }
                _ => unreachable!(),
            };
            e.set_reg(RegisterARM::R0, ret);
            Some(e.reg(RegisterARM::LR))
        });
        emu.assert_callee_saved(id);
        assert_eq!(emu.reg(RegisterARM::SP), STACK_TOP);
        emu.reg(RegisterARM::R0)
    };
    let mut st = Gr4BattState::armed_default(BT_F_DEFAULT_MASK);
    st.imu_thresh_halfdeg = 0; // defaults to 30 (15.0 deg)
    emu.set_batt_state(st);
    assert_eq!(run_imu(emu, "BT-T1-02a", -15, 10), 0); // first read anchors
    assert_eq!(run_imu(emu, "BT-T1-02a", 15, 40), 0); // |delta| == 30 exact boundary
    assert_eq!(run_imu(emu, "BT-T1-02a", -45, -20), 0); // |delta| == 30 negative
    assert_eq!(run_imu(emu, "BT-T1-02a", 16, 10), 1); // roll delta 31 -> moved & re-anchored
    assert_eq!(emu.get_batt_state().last_roll, 16);
    assert_eq!(run_imu(emu, "BT-T1-02a", 16, -21), 1); // pitch delta 31 -> moved
    assert_eq!(emu.get_batt_state().last_pitch, -21);
    assert_eq!(run_imu(emu, "BT-T1-02b", 100, -100), 0); // user input re-anchor
    assert_eq!(run_imu(emu, "BT-T1-02a", 120, -80), 0); // within 30 of new anchor
    st.imu_thresh_halfdeg = 0xffff; // button-only across entire s16 span
    emu.set_batt_state(st);
    assert_eq!(run_imu(emu, "BT-T1-02a", i16::MIN, i16::MAX), 0);
    assert_eq!(run_imu(emu, "BT-T1-02a", i16::MAX, i16::MIN), 0);

    // BT-T1-03: MonPS timeout & u64 r0:r1
    let h3 = hunk("BT-T1-03");
    for (cfg_ms, in_lo, in_hi, exp_lo, exp_hi) in [
        (0u16, 0u32, 0u32, 0u32, 0u32),
        (0, 5000, 0, 3000, 0),
        (3000, 5000, 0, 3000, 0),
        (500, 5000, 0, 1000, 0),
        (40_000, 5000, 0, 30_000, 0),
        (2500, 0, 1, 2500, 0),
    ] {
        let mut s = Gr4BattState::armed_default(BT_F_DEFAULT_MASK);
        s.monps_ms = cfg_ms;
        emu.set_batt_state(s);
        emu.clear_bps();
        emu.seed_callee_saved();
        emu.set_reg(RegisterARM::SP, STACK_TOP);
        emu.set_bp(VA_ASM_GET_MONPS_MS);
        emu.run_until(h3.va, h3.va + 4, 200, |e, _| {
            e.set_reg(RegisterARM::R0, in_lo);
            e.set_reg(RegisterARM::R1, in_hi);
            Some(e.reg(RegisterARM::LR))
        });
        assert_eq!(
            (emu.reg(RegisterARM::R0), emu.reg(RegisterARM::R1)),
            (exp_lo, exp_hi)
        );
        emu.assert_callee_saved("BT-T1-03 ON");
    }

    // BT-T1-04: Sleep cap preserving -1/0 Off & <= cap
    let h4 = hunk("BT-T1-04");
    for (cap, stock_s, exp_s) in [
        (10u16, -1i32, -1i32),
        (10, 0, 0),
        (10, 5, 5),
        (10, 10, 10),
        (0, 60, 10),
        (1, 60, 3),
        (5000, 3600, 1800),
    ] {
        let mut s = Gr4BattState::armed_default(BT_F_DEFAULT_MASK);
        s.sleep_cap_s = cap;
        emu.set_batt_state(s);
        emu.clear_bps();
        emu.seed_callee_saved();
        emu.set_reg(RegisterARM::SP, STACK_TOP);
        emu.set_bp(VA_UD_GET_SLEEP_SEC);
        emu.run_until(h4.va, h4.va + 4, 200, |e, _| {
            e.set_reg(RegisterARM::R0, stock_s as u32);
            Some(e.reg(RegisterARM::LR))
        });
        assert_eq!(emu.reg(RegisterARM::R0) as i32, exp_s);
        emu.assert_callee_saved("BT-T1-04 ON");
    }

    // BT-T1-05a / BT-T1-05b: MonPS dim 41 -> 13 nt (mode=2 Outdoor -2 preserved)
    for id in ["BT-T1-05a", "BT-T1-05b"] {
        let h = hunk(id);
        for (dim_nt, mode, mon_ps, exp_mode, exp_nt) in [
            (13u8, 1u32, 0u32, 1u32, 300u32),
            (25, 2, 1, 2, 300),
            (0, 1, 1, 0, 13),
            (5, 3, 1, 0, 13),
            (25, 4, 1, 0, 25),
            (99, 0, 1, 0, 41),
        ] {
            let mut s = Gr4BattState::armed_default(BT_F_DEFAULT_MASK);
            s.dim_nt = dim_nt;
            emu.set_batt_state(s);
            emu.clear_bps();
            emu.seed_callee_saved();
            let sp = STACK_TOP - 16;
            emu.set_reg(RegisterARM::SP, sp);
            emu.w32(sp, 7);
            emu.w32(sp + 4, 300);
            emu.w32(sp + 8, 9);
            emu.set_reg(RegisterARM::R0, scr_obj);
            emu.set_reg(RegisterARM::R1, 1);
            emu.set_reg(RegisterARM::R2, mode);
            emu.set_reg(RegisterARM::R3, mon_ps);
            emu.set_bp(VA_SCREEN_SET_BRIGHTNESS);
            let pc = emu.run_until(h.va, h.va + 4, 200, |_, _| None);
            assert_eq!(pc, VA_SCREEN_SET_BRIGHTNESS);
            let c = emu.snapshot_call(pc);
            assert_eq!((c.r0, c.r1, c.r2, c.r3), (scr_obj, 1, exp_mode, mon_ps));
            assert_eq!(c.stack, [7, exp_nt, 9]);
            assert_eq!(c.sp, sp);
            assert_eq!(c.lr, h.va + 4);
            emu.assert_callee_saved(id);
        }
    }

    // BT-T1-06: Auto-brightness 0.80x floor 53 nt
    let h6 = hunk("BT-T1-06");
    emu.set_batt_state(Gr4BattState::armed_default(BT_F_DEFAULT_MASK));
    for (inp, exp) in [
        (1050u32, 840u32),
        (500, 400),
        (100, 80),
        (68, 54),
        (67, 53),
        (66, 53),
        (50, 53),
        (0, 53),
    ] {
        emu.clear_bps();
        emu.seed_callee_saved();
        emu.set_reg(RegisterARM::SP, STACK_TOP);
        emu.set_bp(VA_CALC_AUTOBRIGHT_NT);
        emu.run_until(h6.va, h6.va + 4, 200, |e, _| {
            e.set_reg(RegisterARM::R0, inp);
            Some(e.reg(RegisterARM::LR))
        });
        assert_eq!(emu.reg(RegisterARM::R0), exp, "inp={inp}");
        emu.assert_callee_saved("BT-T1-06 ON");
    }

    // BT-T1-07: pause 25 Hz AB timer while mon_ps != 0
    let h7 = hunk("BT-T1-07");
    for mon_ps in [0u8, 1u8] {
        emu.w8(scr_obj + 0x0b, mon_ps);
        emu.w8(scr_obj + 0x25, 1);
        emu.clear_bps();
        emu.seed_callee_saved();
        emu.set_reg(RegisterARM::SP, STACK_TOP);
        emu.set_reg(RegisterARM::R0, 0x2001_2000);
        emu.set_reg(RegisterARM::R1, 40);
        emu.set_reg(RegisterARM::R2, scr_obj + 4);
        emu.set_bp(VA_APP_TIMER_START);
        let pc = emu.run_until(h7.va, h7.va + 4, 200, |_, _| None);
        if mon_ps == 0 {
            assert_eq!(pc, VA_APP_TIMER_START);
            assert_eq!(emu.r8(scr_obj + 0x25), 1);
        } else {
            assert_eq!(pc, h7.va + 4);
            assert_eq!(emu.reg(RegisterARM::R0), 0);
            assert_eq!(emu.r8(scr_obj + 0x25), 0);
        }
        emu.assert_callee_saved("BT-T1-07 ON");
    }

    // BT-T1-08: one-shot DISPOFF -> SLPIN demote clearing 0x58fe_2008 + dmb ish
    let h8 = hunk("BT-T1-08");
    let run_demote_tick = |emu: &mut Emu<'_>| -> (usize, Vec<OrderEvent>) {
        emu.clear_bps();
        emu.reset_trace();
        emu.trace.borrow_mut().record_events = true;
        emu.seed_callee_saved();
        emu.set_reg(RegisterARM::SP, STACK_TOP);
        emu.set_reg(RegisterARM::R0, asm_obj);
        emu.set_reg(RegisterARM::R1, 1000);
        for va in [
            VA_GET_APP_MODELS,
            VA_GET_SCREEN_MODEL,
            VA_SCREEN_POWER_OFF,
            VA_ASM_START_TIMER,
        ] {
            emu.set_bp(va);
        }
        let mut pwr_offs = 0usize;
        let pc = emu.run_until(h8.va, h8.va + 4, 400, |e, bp| {
            e.trace.borrow_mut().events.push(OrderEvent::Call(bp));
            match bp {
                VA_GET_APP_MODELS => {
                    e.set_reg(RegisterARM::R0, 0x2001_3000);
                    Some(e.reg(RegisterARM::LR))
                }
                VA_GET_SCREEN_MODEL => {
                    assert_eq!(e.reg(RegisterARM::R0), 0x2001_3000);
                    e.set_reg(RegisterARM::R0, scr_obj);
                    Some(e.reg(RegisterARM::LR))
                }
                VA_SCREEN_POWER_OFF => {
                    assert_eq!(e.reg(RegisterARM::R0), scr_obj);
                    assert_eq!(e.r8(GR4_UI_LPM_BL_ONLY_VA), 0);
                    pwr_offs += 1;
                    Some(e.reg(RegisterARM::LR))
                }
                VA_ASM_START_TIMER => None,
                _ => unreachable!(),
            }
        });
        assert_eq!(pc, VA_ASM_START_TIMER);
        assert_eq!(
            (emu.reg(RegisterARM::R0), emu.reg(RegisterARM::R1)),
            (asm_obj, 1000)
        );
        assert_eq!(emu.reg(RegisterARM::LR), h8.va + 4);
        emu.assert_callee_saved("BT-T1-08 ON");
        (pwr_offs, emu.trace.borrow().events.clone())
    };
    let mut s = Gr4BattState::armed_default(BT_F_DEFAULT_MASK);
    s.lpm_demote_s = 0; // default 20 s
    s.sleep_ticks = 9;
    emu.set_batt_state(s);
    emu.w32(GR4_UI_STATE_VA, GR4_UI_STATE_MAGIC);
    emu.w8(GR4_UI_LPM_BL_ONLY_VA, 1);
    emu.w8(asm_obj + 0x40, 0); // awake resets sleep_ticks
    assert_eq!(run_demote_tick(emu).0, 0);
    assert_eq!(emu.get_batt_state().sleep_ticks, 0);
    emu.w8(asm_obj + 0x40, 1);
    // Bad G4IU magic -> no-op
    emu.w32(GR4_UI_STATE_VA, 0);
    assert_eq!(run_demote_tick(emu).0, 0);
    assert_eq!(emu.get_batt_state().sleep_ticks, 0);
    emu.w32(GR4_UI_STATE_VA, GR4_UI_STATE_MAGIC);
    for tick in 1..=19 {
        assert_eq!(run_demote_tick(emu).0, 0, "tick={tick}");
        assert_eq!(emu.r8(GR4_UI_LPM_BL_ONLY_VA), 1);
    }
    let (offs, evs) = run_demote_tick(emu);
    assert_eq!(offs, 1);
    assert_eq!(emu.r8(GR4_UI_LPM_BL_ONLY_VA), 0);
    let w_idx = evs
        .iter()
        .position(|e| *e == OrderEvent::Write(GR4_UI_LPM_BL_ONLY_VA, 0))
        .expect("lpm_bl_only=0 write");
    let call_idx = evs
        .iter()
        .position(|e| *e == OrderEvent::Call(VA_GET_APP_MODELS))
        .expect("GetAppModels call");
    assert!(
        evs[w_idx + 1..call_idx].contains(&OrderEvent::DmbIsh),
        "missing dmb ish between lpm_bl_only=0 and PowerOff: {evs:?}"
    );
    // Tick 21: strictly one-shot
    assert_eq!(run_demote_tick(emu).0, 0);
    // Clamp checks: 1 -> 5, 999 -> 600
    for (cfg, seed) in [(1u16, 3u16), (999u16, 598u16)] {
        let mut cs = Gr4BattState::armed_default(BT_F_DEFAULT_MASK);
        cs.lpm_demote_s = cfg;
        cs.sleep_ticks = seed;
        emu.set_batt_state(cs);
        emu.w8(GR4_UI_LPM_BL_ONLY_VA, 1);
        assert_eq!(run_demote_tick(emu).0, 0);
        assert_eq!(run_demote_tick(emu).0, 1);
    }

    // F3: BT-T2-01 (idle WFI @ 0x53ad_3c74) and BT-T2-02 (printf gate @ 0x5391_5020)
    // are intentionally removed in v1.21-gr4.2 so stock WFE and stock RTOS logging
    // remain 100% untouched.
    assert_eq!(GR4_BATT_HUNKS.len(), 11);
    assert!(GR4_BATT_HUNKS
        .iter()
        .all(|h| h.id != "BT-T2-01" && h.id != "BT-T2-02"));
    assert!(GR4_BATT_HUNKS
        .iter()
        .all(|h| h.va != VA_IDLE_LOOP && h.va != 0x5391_5020));

    // BT-T2-03: SetBlePower(0) then Init(this, 0)
    let ht3 = hunk("BT-T2-03");
    emu.clear_bps();
    emu.reset_trace();
    emu.seed_callee_saved();
    emu.set_reg(RegisterARM::SP, STACK_TOP);
    emu.set_reg(RegisterARM::R0, wl_obj);
    emu.set_reg(RegisterARM::R1, 1);
    emu.set_bp(VA_WL_SET_POWER);
    emu.set_bp(VA_WL_INIT);
    let mut seq = Vec::new();
    let pc = emu.run_until(ht3.va, ht3.va + 4, 200, |e, bp| {
        seq.push((bp, e.reg(RegisterARM::R0), e.reg(RegisterARM::R1)));
        if bp == VA_WL_SET_POWER {
            Some(e.reg(RegisterARM::LR))
        } else {
            None
        }
    });
    assert_eq!(pc, VA_WL_INIT);
    assert_eq!(
        seq,
        vec![(VA_WL_SET_POWER, wl_obj, 0), (VA_WL_INIT, wl_obj, 0)]
    );
    assert_eq!(emu.reg(RegisterARM::LR), ht3.va + 4);
    emu.assert_callee_saved("BT-T2-03 ON");
}

#[derive(Clone)]
struct GateCase {
    null_boot_util: bool,
    boot_mode: u8,
    menu_power: bool,
    boot_reason: u8,
    model_id: Option<u32>,
    sd_present: bool,
    async_mount: bool,
    async_mount_ok: bool,
    null_field: Option<&'static str>,
    file: Option<Vec<u8>>,
    attr: u8,
    size_hi: u32,
    open_ok: bool,
    open_null_handle: bool,
    read_ok: bool,
    short_read: bool,
}

impl Default for GateCase {
    fn default() -> Self {
        Self {
            null_boot_util: false,
            boot_mode: 0,
            menu_power: false,
            boot_reason: 0,
            model_id: Some(0x027c), // KB636 Ricoh GR IV
            sd_present: true,
            async_mount: false,
            async_mount_ok: true,
            null_field: None,
            file: None,
            attr: 0x20, // ATTR_ARCHIVE
            size_hi: 0,
            open_ok: true,
            open_null_handle: false,
            read_ok: true,
            short_read: false,
        }
    }
}

#[derive(Default, Debug)]
struct FsCounts {
    stats: usize,
    opens: usize,
    reads: usize,
    closes: usize,
    mounts: usize,
}

fn run_gate_case(
    emu: &mut Emu<'_>,
    case: &GateCase,
    real_rtos: bool,
) -> (FsCounts, Vec<OrderEvent>) {
    let boot_util = OBJ_BASE + 0x1000;
    let sysctrl = OBJ_BASE + 0x1200;
    let sd_status = OBJ_BASE + 0x1400;
    let storage_mgr = OBJ_BASE + 0x1600;
    let resource = OBJ_BASE + 0x1800;
    let fs_obj = OBJ_BASE + 0x1a00;
    let fake_vtbl = OBJ_BASE + 0x1c00;
    let fake_handle = OBJ_BASE + 0x1e00;
    let sysconfig_obj = OBJ_BASE + 0x1f00;

    // Seed stock SystemConfig* pointer @ 0x553a_2558 (F4 Monochrome hardware model-ID gate).
    if let Some(mid) = case.model_id {
        emu.w32(0x553a_2558, sysconfig_obj);
        emu.w32(sysconfig_obj, 0);
        emu.w32(sysconfig_obj + 4, mid);
    } else {
        emu.w32(0x553a_2558, 0);
    }

    // Seed stale warm-reboot poison across all 3 wipe ranges + adjacent guards.
    emu.w32(CFW_KILLSW_MAGIC_VA - 4, 0xcafe_0001);
    emu.w32(CFW_KILLSW_MAGIC_VA, CFW_BOOT_MAGIC);
    emu.w32(CFW_KILLSW_FLAGS_VA, 0xffff_ffff);
    emu.w32(CFW_KILLSW_FAULT_VA, 0xaaaa_5555);
    emu.w32(CFW_KILLSW_MAGIC_VA + CFW_KILLSW_LEN as u32, 0xcafe_0002);

    let rw_len = (GR4_RW_WIPE_END_VA - GR4_RW_WIPE_START_VA) as usize;
    emu.write_bytes(GR4_RW_WIPE_START_VA, &vec![0xa5; rw_len]);
    emu.w32(GR4_RW_WIPE_END_VA, 0xcafe_0003);

    let ipc_len = (GR4_IPC_WIPE_END_VA - GR4_IPC_WIPE_START_VA) as usize;
    emu.write_bytes(GR4_IPC_WIPE_START_VA, &vec![0x5a; ipc_len]);
    emu.w32(GR4_IPC_WIPE_END_VA, 0xcafe_0004);

    // Boot mailbox (read by real stock 0x5391_1450 / 0x5391_1478).
    emu.w32(STOCK_BOOT_REASON_VA, u32::from(case.boot_reason));
    emu.w32(
        STOCK_MENU_POWER_FLAG_VA,
        if case.menu_power {
            STOCK_MENU_POWER_FLAG_MAGIC
        } else {
            0
        },
    );

    // BootUtility object graph.
    emu.write_bytes(boot_util, &[0u8; 0x100]);
    emu.w8(boot_util + 0x78, case.boot_mode);
    emu.w8(boot_util + 0x7a, u8::from(case.async_mount));
    emu.w32(
        boot_util + 0x18,
        if case.null_field == Some("sysctrl") {
            0
        } else {
            sysctrl
        },
    );
    emu.w32(
        sysctrl + 0xbc,
        if case.null_field == Some("sd_status") {
            0
        } else {
            sd_status
        },
    );
    emu.w8(sd_status + 0x14, u8::from(case.sd_present));
    emu.w32(
        boot_util + 0x1c,
        if case.null_field == Some("storage_mgr") {
            0
        } else {
            storage_mgr
        },
    );
    emu.w32(
        boot_util + 0x3c,
        if case.null_field == Some("resource") {
            0
        } else {
            resource
        },
    );
    emu.w32(
        resource + 0x38,
        if case.null_field == Some("fs") {
            0
        } else {
            fs_obj
        },
    );

    let use_fake_vtbl = !real_rtos || matches!(case.null_field, Some("vtbl_close" | "vtbl_stat"));
    if use_fake_vtbl {
        emu.write_bytes(fake_vtbl, &[0u8; 0x80]);
        emu.w32(fake_vtbl + 0x20, STOCK_VA_FS_OPEN);
        emu.w32(
            fake_vtbl + 0x24,
            if case.null_field == Some("vtbl_close") {
                0
            } else {
                STOCK_VA_FS_CLOSE
            },
        );
        emu.w32(fake_vtbl + 0x28, STOCK_VA_FS_READ);
        emu.w32(
            fake_vtbl + 0x54,
            if case.null_field == Some("vtbl_stat") {
                0
            } else {
                STOCK_VA_FS_GET_FILE_INFO
            },
        );
    }
    let vtbl_ptr = if case.null_field == Some("vtbl") {
        0
    } else if use_fake_vtbl {
        fake_vtbl
    } else {
        STOCK_VA_FILESYSTEM_VTBL
    };
    emu.w32(fs_obj, vtbl_ptr);

    emu.clear_bps();
    emu.reset_trace();
    {
        let mut st = emu.trace.borrow_mut();
        st.record_writes = false;
        st.record_events = true;
        st.stop_on_wfe_wfi = false;
    }
    if !real_rtos {
        emu.set_bp(STOCK_VA_IS_MENU_POWER);
        emu.set_bp(STOCK_VA_GET_BOOT_REASON);
        emu.set_bp(STOCK_VA_IS_SD_PRESENT);
        emu.set_bp(STOCK_VA_STORAGE_WAIT_MOUNT);
    } else {
        // Real 0x5391_1478, 0x5391_1450, 0x53ab_6088 execute; intercept storage_wait_mount.
        emu.set_bp(STOCK_VA_STORAGE_WAIT_MOUNT);
    }
    for va in [
        STOCK_VA_FS_GET_FILE_INFO,
        STOCK_VA_FS_OPEN,
        STOCK_VA_FS_READ,
        STOCK_VA_FS_CLOSE,
    ] {
        emu.set_bp(va);
    }

    emu.seed_callee_saved();
    let entry_r0 = if case.null_boot_util { 0 } else { boot_util };
    emu.set_reg(RegisterARM::R0, entry_r0);
    emu.set_reg(RegisterARM::SP, STACK_TOP);
    emu.set_reg(RegisterARM::LR, RETURN_VA);

    let (start_va, expected_lr) = if real_rtos {
        emu.set_reg(RegisterARM::R4, entry_r0);
        (STOCK_VA_BOOT_GATE_CALLER - 4, STOCK_VA_BOOT_GATE_CALLER + 4)
    } else {
        (GR4_BOOT_GATE_HUNK.va, RETURN_VA)
    };

    let mut counts = FsCounts::default();
    let stop = emu.run_until(start_va, STOCK_VA_BOOT_GATE_CONT, 120_000, |e, bp| {
        match bp {
            STOCK_VA_IS_MENU_POWER => e.set_reg(RegisterARM::R0, u32::from(case.menu_power)),
            STOCK_VA_GET_BOOT_REASON => e.set_reg(RegisterARM::R0, u32::from(case.boot_reason)),
            STOCK_VA_IS_SD_PRESENT => {
                assert_eq!(e.reg(RegisterARM::R0), sysctrl);
                e.set_reg(RegisterARM::R0, u32::from(case.sd_present));
            }
            STOCK_VA_WAIT_SD_MOUNT => {
                assert_eq!(e.reg(RegisterARM::R0), boot_util);
                counts.mounts += 1;
                e.set_reg(RegisterARM::R0, u32::from(case.async_mount_ok));
            }
            STOCK_VA_STORAGE_WAIT_MOUNT => {
                assert_eq!(e.reg(RegisterARM::R0), storage_mgr);
                assert_eq!(e.reg(RegisterARM::R1), 1);
                // Bounded 1,000 ms wait ONLY when SD card is physically present & [bu+0x7a]!=0
                // (avoids both 5 s no-card stall and TMO_POL=0 async-mount race).
                assert_eq!(e.reg(RegisterARM::R2), BG_SD_MOUNT_WAIT_MS);
                counts.mounts += 1;
                e.set_reg(RegisterARM::R0, u32::from(case.async_mount_ok));
            }
            STOCK_VA_FS_GET_FILE_INFO => {
                counts.stats += 1;
                assert_eq!(e.reg(RegisterARM::R0), fs_obj);
                assert_eq!(
                    e.read_cstr(e.reg(RegisterARM::R1), 32),
                    ENABLE_CFG_CAMERA_PATH
                );
                let info = e.reg(RegisterARM::R2);
                assert_eq!(info & 7, 0);
                assert!(
                    (STACK_BASE..STACK_TOP).contains(&info),
                    "R1: FileInfo must live on bounded stack frame, got {info:#010x}"
                );
                assert_eq!(e.r32(info), STOCK_VA_FILE_INFO_VTBL);
                let err_p = e.reg(RegisterARM::R3);
                assert!(
                    (STACK_BASE..STACK_TOP).contains(&err_p),
                    "R1: err ptr must live on bounded stack frame, got {err_p:#010x}"
                );
                if let Some(ref data) = case.file {
                    e.w8(info + 0x11, case.attr);
                    e.w32(info + 0x18, data.len() as u32);
                    e.w32(info + 0x1c, case.size_hi);
                    e.set_reg(RegisterARM::R0, 1);
                } else {
                    e.set_reg(RegisterARM::R0, 0);
                }
            }
            STOCK_VA_FS_OPEN => {
                counts.opens += 1;
                assert_eq!(e.reg(RegisterARM::R0), fs_obj);
                assert_eq!(
                    e.read_cstr(e.reg(RegisterARM::R1), 32),
                    ENABLE_CFG_CAMERA_PATH
                );
                assert_eq!(e.reg(RegisterARM::R2), FS_OPEN_MODE_RDONLY);
                let hptr = e.reg(RegisterARM::R3);
                assert!((STACK_BASE..STACK_TOP).contains(&hptr));
                let err_p = e.r32(e.reg(RegisterARM::SP));
                assert!((STACK_BASE..STACK_TOP).contains(&err_p));
                assert_eq!(e.reg(RegisterARM::SP) & 7, 0);
                if case.open_ok {
                    e.w32(
                        hptr,
                        if case.open_null_handle {
                            0
                        } else {
                            fake_handle
                        },
                    );
                    e.set_reg(RegisterARM::R0, 1);
                } else {
                    e.set_reg(RegisterARM::R0, 0);
                }
            }
            STOCK_VA_FS_READ => {
                counts.reads += 1;
                let data = case.file.as_ref().expect("file");
                assert_eq!(e.reg(RegisterARM::R0), fs_obj);
                assert_eq!(e.reg(RegisterARM::R1), fake_handle);
                let buf = e.reg(RegisterARM::R2);
                let len = e.reg(RegisterARM::R3) as usize;
                assert!(
                    (STACK_BASE..STACK_TOP).contains(&buf),
                    "R1: read buffer must live on bounded stack frame (never 0x58fe2800), got {buf:#010x}"
                );
                assert_eq!(buf & 7, 0);
                assert_eq!(len, data.len());
                assert!(len <= ENABLE_CFG_MAX_BYTES);
                let err_p = e.r32(e.reg(RegisterARM::SP));
                assert!((STACK_BASE..STACK_TOP).contains(&err_p));
                if case.read_ok {
                    let n = if case.short_read {
                        len.saturating_sub(1)
                    } else {
                        len
                    };
                    e.write_bytes(buf, &data[..n]);
                    e.set_reg(RegisterARM::R0, 1);
                } else {
                    e.write_bytes(buf, b"partial-secret");
                    e.set_reg(RegisterARM::R0, 0);
                }
            }
            STOCK_VA_FS_CLOSE => {
                counts.closes += 1;
                assert_eq!(e.reg(RegisterARM::R0), fs_obj);
                assert_eq!(e.reg(RegisterARM::R1), fake_handle);
                let err_p = e.r32(e.reg(RegisterARM::R2));
                let _ = err_p;
                assert!((STACK_BASE..STACK_TOP).contains(&e.reg(RegisterARM::R2)));
                e.set_reg(RegisterARM::R0, 1);
            }
            _ => unreachable!(),
        }
        Some(e.reg(RegisterARM::LR))
    });
    assert_eq!(stop, STOCK_VA_BOOT_GATE_CONT);

    // ABI & stolen-instruction replay checks.
    assert_eq!(emu.reg(RegisterARM::R0), entry_r0);
    assert_eq!(emu.reg(RegisterARM::SP), STACK_TOP);
    assert_eq!(emu.reg(RegisterARM::R12), STACK_TOP);
    assert_eq!(emu.reg(RegisterARM::LR), expected_lr);
    for (&r, &v) in CALLEE_REGS.iter().zip(&CALLEE_SAVED_GPR_SENTINELS) {
        let exp = if real_rtos && r == RegisterARM::R4 {
            entry_r0
        } else {
            v
        };
        assert_eq!(emu.reg(r), exp, "boot_gate clobbered {r:?}");
    }

    // Boundary guards untouched on ALL paths.
    assert_eq!(emu.r32(CFW_KILLSW_MAGIC_VA - 4), 0xcafe_0001);
    assert_eq!(
        emu.r32(CFW_KILLSW_MAGIC_VA + CFW_KILLSW_LEN as u32),
        0xcafe_0002
    );
    assert_eq!(emu.r32(GR4_RW_WIPE_END_VA), 0xcafe_0003);
    assert_eq!(emu.r32(GR4_IPC_WIPE_END_VA), 0xcafe_0004);
    // When ARMED, AF RW/IPC/scratch/WIFI_STATE are zeroed before publishing;
    // when DISARMED, R1/GR4-05 guarantees ZERO writes to 0x58fe_0000..0x58fe_3000
    // or 0x50ac_0000..0x50ac_1000 (verified in `assert_gate_disarmed`).
    if emu.r32(CFW_KILLSW_FLAGS_VA) != 0 {
        assert!(emu
            .read_bytes(GR4_RW_WIPE_START_VA, 0x2000)
            .iter()
            .all(|&b| b == 0));
        assert!(emu
            .read_bytes(
                GR4_BOOT_GATE_SCRATCH_VA,
                (GR4_BOOT_GATE_SCRATCH_END_VA - GR4_BOOT_GATE_SCRATCH_VA) as usize,
            )
            .iter()
            .all(|&b| b == 0));
        assert!(emu
            .read_bytes(GR4_IPC_WIPE_START_VA, 0x1000)
            .iter()
            .all(|&b| b == 0));
        assert!(emu
            .read_bytes(
                GR4_WIFI_STATE_VA,
                (GR4_WIFI_STATE_END_VA - GR4_WIFI_STATE_VA) as usize,
            )
            .iter()
            .all(|&b| b == 0));
    }

    (counts, emu.trace.borrow().events.clone())
}

fn run_about_ver_badge(emu: &mut Emu<'_>, label: &str) -> String {
    let widget = OBJ_BASE + 0x2400;
    let stock_str = OBJ_BASE + 0x2440;
    emu.write_bytes(stock_str, b"Ver.1.21\0");
    // Poison stack frame below STACK_TOP to prove bg_about_ver_set_text zeroes and wipes cleanly.
    emu.write_bytes(STACK_TOP - 64, &[0xee; 64]);
    emu.clear_bps();
    emu.set_bp(STOCK_VA_TEXTVIEW_SET_TEXT);
    emu.seed_callee_saved();
    emu.set_reg(RegisterARM::R0, widget);
    emu.set_reg(RegisterARM::R1, stock_str);
    emu.set_reg(RegisterARM::SP, STACK_TOP);
    emu.set_reg(RegisterARM::LR, RETURN_VA);

    let mut captured: Option<String> = None;
    let stop = emu.run_until(
        GR4_ABOUT_VER_BADGE_HUNK.va,
        GR4_ABOUT_VER_BADGE_HUNK.va + 4,
        5_000,
        |e, bp| {
            assert_eq!(bp, STOCK_VA_TEXTVIEW_SET_TEXT, "{label}");
            assert_eq!(e.reg(RegisterARM::R0), widget, "{label}: widget ptr");
            let str_ptr = e.reg(RegisterARM::R1);
            assert!(
                (STACK_TOP - 64..STACK_TOP).contains(&str_ptr),
                "{label}: badge string must live on bounded 32-B stack buffer, got {str_ptr:#010x}"
            );
            let raw = e.read_bytes(str_ptr, 32);
            let nul = raw
                .iter()
                .position(|&b| b == 0)
                .expect("badge string must be NUL-terminated within 32 B");
            assert!(nul <= 15, "{label}: badge len {nul} > 15");
            assert!(
                raw[nul..].iter().all(|&b| b == 0),
                "{label}: trailing bytes after NUL must be zero"
            );
            let s = String::from_utf8(raw[..nul].to_vec()).expect("ASCII badge");
            assert!(
                s.bytes().all(|b| (0x20..=0x7e).contains(&b)),
                "{label}: non-printable badge {s:?}"
            );
            captured = Some(s);
            e.set_reg(RegisterARM::R0, 0x0000_0042);
            Some(e.reg(RegisterARM::LR))
        },
    );
    assert_eq!(stop, GR4_ABOUT_VER_BADGE_HUNK.va + 4, "{label}");
    assert_eq!(emu.reg(RegisterARM::R0), 0x0000_0042, "{label}: ret val");
    assert_eq!(emu.reg(RegisterARM::SP), STACK_TOP, "{label}: SP");
    emu.assert_callee_saved(&format!("BG-02 {label}"));
    // Stack buffer must be wiped back to 0 before returning.
    assert!(
        emu.read_bytes(STACK_TOP - 48, 32).iter().all(|&b| b == 0),
        "{label}: BG-02 stack buffer not wiped"
    );
    captured.expect("TextView::SetText must be called once")
}

fn assert_gate_disarmed(emu: &mut Emu<'_>, expected_diag: u32, expected_badge: &str, label: &str) {
    let want_magic = if expected_diag == 0 {
        0
    } else {
        cfw_diag_magic(expected_diag)
    };
    assert_eq!(
        emu.r32(CFW_KILLSW_MAGIC_VA),
        want_magic,
        "{label}: diag magic"
    );
    assert_ne!(
        emu.r32(CFW_KILLSW_MAGIC_VA),
        CFW_BOOT_MAGIC,
        "{label}: must never equal GR41"
    );
    assert_eq!(emu.r32(CFW_KILLSW_FLAGS_VA), 0, "{label}");
    assert_eq!(emu.r32(CFW_KILLSW_FAULT_VA), 0, "{label}");
    // Stale warm-reboot G4LX header (0x50ac_1000..0x50ac_1010) cleared to 0.
    assert!(
        emu.read_bytes(GR4_LINUX_IPC_VA, 16).iter().all(|&b| b == 0),
        "{label}: G4LX header not cleared"
    );
    // R1/GR4-05: ZERO Stage-0 RAM writes to stock DRAM 0x58fe_0000..0x58fe_3000,
    // 0x50ac_0000..0x50ac_1000, or 0x50ac_1010..0x50ac_1060!
    assert!(
        emu.read_bytes(GR4_RW_WIPE_START_VA, 0x3000)
            .iter()
            .all(|&b| b == 0xa5),
        "{label}: R1/GR4-05 violation — disarmed boot modified 0x58fe_0000..0x58fe_3000!"
    );
    assert!(
        emu.read_bytes(GR4_IPC_WIPE_START_VA, 0x1000)
            .iter()
            .all(|&b| b == 0x5a),
        "{label}: R1/GR4-05 violation — disarmed boot modified 0x50ac_0000..0x50ac_1000!"
    );
    assert!(
        emu.read_bytes(GR4_LINUX_IPC_VA + 16, 0x50)
            .iter()
            .all(|&b| b == 0x5a),
        "{label}: R1/GR4-05 violation — disarmed boot modified 0x50ac_1010..0x50ac_1060!"
    );
    // On-camera About This Device version badge must render exact disarmed status.
    let badge = run_about_ver_badge(emu, label);
    assert_eq!(badge, expected_badge, "{label}: About badge");
}

fn with_crc(body: &str) -> Vec<u8> {
    let crc = crc32fast::hash(body.as_bytes());
    format!("{body}crc32={crc:08x}\n").into_bytes()
}

fn verify_boot_gate_matrix(emu: &mut Emu<'_>, real_rtos: bool) {
    let valid_all = encode_enable_cfg_with_wifi(true, true, true, true, Some(true)).into_bytes();

    // Pre-FS refusal gates (0 FS calls, full stale RAM wipe).
    let (c, _) = run_gate_case(
        emu,
        &GateCase {
            null_boot_util: true,
            file: Some(valid_all.clone()),
            ..Default::default()
        },
        real_rtos,
    );
    assert_eq!(c.stats, 0);
    assert_gate_disarmed(emu, 0, "1.21 gr4 OFF", "null_boot_util");

    // Unrecognized/garbage magic also degrades cleanly to "1.21 gr4 OFF".
    emu.set_killsw(0xdead_beef, 0, 0);
    assert_eq!(run_about_ver_badge(emu, "garbage_magic"), "1.21 gr4 OFF");
    emu.set_killsw(cfw_diag_magic(99), 0, 0);
    assert_eq!(run_about_ver_badge(emu, "oob_diag"), "1.21 gr4 OFF");

    for mode in 1u8..=10 {
        let (c, _) = run_gate_case(
            emu,
            &GateCase {
                boot_mode: mode,
                file: Some(valid_all.clone()),
                ..Default::default()
            },
            real_rtos,
        );
        assert_eq!(c.stats, 0, "boot_mode={mode}");
        assert_gate_disarmed(
            emu,
            BG_DIAG_NON_NORMAL_MODE,
            "1.21 gr4 OFF:PL",
            &format!("boot_mode={mode}"),
        );
    }

    let (c, _) = run_gate_case(
        emu,
        &GateCase {
            menu_power: true,
            file: Some(valid_all.clone()),
            ..Default::default()
        },
        real_rtos,
    );
    assert_eq!(c.stats, 0);
    assert_gate_disarmed(
        emu,
        BG_DIAG_NON_NORMAL_MODE,
        "1.21 gr4 OFF:PL",
        "menu_power",
    );

    for reason in [8u8, 9u8] {
        let (c, _) = run_gate_case(
            emu,
            &GateCase {
                boot_reason: reason,
                file: Some(valid_all.clone()),
                ..Default::default()
            },
            real_rtos,
        );
        assert_eq!(c.stats, 0);
        assert_gate_disarmed(
            emu,
            BG_DIAG_NON_NORMAL_MODE,
            "1.21 gr4 OFF:PL",
            &format!("boot_reason={reason}"),
        );
    }

    // F4: Hardware body model-ID gate — GR IV (0x027c) and GR IV HDF (0x028a) arm;
    // GR IV Monochrome (0x0289), unknown (0x0000), and NULL SystemConfig* refuse with 0 FS calls.
    for (label, mid) in [
        ("mono_0x0289", Some(0x0289)),
        ("unknown_0x0000", Some(0x0000)),
        ("null_sysconfig", None),
    ] {
        let (c, _) = run_gate_case(
            emu,
            &GateCase {
                model_id: mid,
                file: Some(valid_all.clone()),
                ..Default::default()
            },
            real_rtos,
        );
        assert_eq!(c.stats, 0, "F4 model_id={label}");
        assert_gate_disarmed(emu, BG_DIAG_MODEL_BLOCK, "1.21 gr4 OFF:MD", label);
    }
    let (c_hdf, _) = run_gate_case(
        emu,
        &GateCase {
            model_id: Some(0x028a),
            file: Some(valid_all.clone()),
            ..Default::default()
        },
        real_rtos,
    );
    assert_eq!(
        (c_hdf.stats, c_hdf.opens, c_hdf.reads, c_hdf.closes),
        (1, 1, 1, 1)
    );
    assert_eq!(emu.r32(CFW_KILLSW_MAGIC_VA), CFW_BOOT_MAGIC, "F4 HDF arms");
    assert_ne!(emu.r32(CFW_KILLSW_FLAGS_VA), 0, "F4 HDF arms");
    assert_eq!(run_about_ver_badge(emu, "hdf_armed"), "1.21 gr4 AUBW");

    let (c, _) = run_gate_case(
        emu,
        &GateCase {
            sd_present: false,
            file: Some(valid_all.clone()),
            ..Default::default()
        },
        real_rtos,
    );
    assert_eq!(c.stats, 0);
    assert_gate_disarmed(emu, BG_DIAG_NO_CARD, "1.21 gr4 OFF:SD", "no_sd");

    for (field, exp_diag, exp_badge) in [
        ("sysctrl", BG_DIAG_NO_CARD, "1.21 gr4 OFF:SD"),
        ("sd_status", BG_DIAG_NO_CARD, "1.21 gr4 OFF:SD"),
        ("storage_mgr", BG_DIAG_MOUNT_WAIT_FAIL, "1.21 gr4 OFF:MT"),
        ("resource", BG_DIAG_STAT_FAIL, "1.21 gr4 OFF:CF"),
        ("fs", BG_DIAG_STAT_FAIL, "1.21 gr4 OFF:CF"),
        ("vtbl", BG_DIAG_STAT_FAIL, "1.21 gr4 OFF:CF"),
        ("vtbl_stat", BG_DIAG_STAT_FAIL, "1.21 gr4 OFF:CF"),
        ("vtbl_close", BG_DIAG_OPEN_FAIL, "1.21 gr4 OFF:OP"),
    ] {
        let (c, _) = run_gate_case(
            emu,
            &GateCase {
                async_mount: field == "storage_mgr",
                null_field: Some(field),
                file: Some(valid_all.clone()),
                ..Default::default()
            },
            real_rtos,
        );
        assert_eq!(c.opens, 0, "null {field}");
        assert_gate_disarmed(emu, exp_diag, exp_badge, field);
    }

    // Async mount fail vs succeed.
    let (c, _) = run_gate_case(
        emu,
        &GateCase {
            async_mount: true,
            async_mount_ok: false,
            file: Some(valid_all.clone()),
            ..Default::default()
        },
        real_rtos,
    );
    assert_eq!((c.mounts, c.stats), (1, 0));
    assert_gate_disarmed(
        emu,
        BG_DIAG_MOUNT_WAIT_FAIL,
        "1.21 gr4 OFF:MT",
        "async_mount_fail",
    );

    let (c, _) = run_gate_case(
        emu,
        &GateCase {
            async_mount: true,
            async_mount_ok: true,
            file: Some(valid_all.clone()),
            ..Default::default()
        },
        real_rtos,
    );
    assert_eq!(
        (c.mounts, c.stats, c.opens, c.reads, c.closes),
        (1, 1, 1, 1, 1)
    );
    assert_eq!(emu.r32(CFW_KILLSW_MAGIC_VA), CFW_BOOT_MAGIC);
    assert_eq!(run_about_ver_badge(emu, "async_mount_ok"), "1.21 gr4 AUBW");

    // Missing file fast path (single stat, 0 open, bounded instruction count).
    let (c, _) = run_gate_case(emu, &GateCase::default(), real_rtos);
    assert_eq!((c.stats, c.opens, c.reads, c.closes), (1, 0, 0, 0));
    assert!(emu.trace.borrow().cave_insns < 20_000);
    assert_gate_disarmed(emu, BG_DIAG_STAT_FAIL, "1.21 gr4 OFF:CF", "missing_cfg");

    // Stat rejection: dir, volume, >= 4 GiB, empty, 1025 B.
    for (label, case) in [
        (
            "dir",
            GateCase {
                attr: 0x10,
                file: Some(valid_all.clone()),
                ..Default::default()
            },
        ),
        (
            "vol",
            GateCase {
                attr: 0x08,
                file: Some(valid_all.clone()),
                ..Default::default()
            },
        ),
        (
            "size_hi",
            GateCase {
                size_hi: 1,
                file: Some(valid_all.clone()),
                ..Default::default()
            },
        ),
        (
            "empty",
            GateCase {
                file: Some(Vec::new()),
                ..Default::default()
            },
        ),
        (
            "over_1024",
            GateCase {
                file: Some(vec![b'#'; 1025]),
                ..Default::default()
            },
        ),
    ] {
        let (c, _) = run_gate_case(emu, &case, real_rtos);
        assert_eq!((c.stats, c.opens, c.closes), (1, 0, 0), "{label}");
        assert_gate_disarmed(emu, BG_DIAG_ATTR_OR_SIZE, "1.21 gr4 OFF:SZ", label);
    }

    // Open/Read error paths & unconditional Close guarantee.
    let (c, _) = run_gate_case(
        emu,
        &GateCase {
            open_ok: false,
            file: Some(valid_all.clone()),
            ..Default::default()
        },
        real_rtos,
    );
    assert_eq!((c.opens, c.reads, c.closes), (1, 0, 0));
    assert_gate_disarmed(emu, BG_DIAG_OPEN_FAIL, "1.21 gr4 OFF:OP", "open_fail");

    let (c, _) = run_gate_case(
        emu,
        &GateCase {
            open_null_handle: true,
            file: Some(valid_all.clone()),
            ..Default::default()
        },
        real_rtos,
    );
    assert_eq!((c.opens, c.reads, c.closes), (1, 0, 0));
    assert_gate_disarmed(emu, BG_DIAG_OPEN_FAIL, "1.21 gr4 OFF:OP", "open_null");

    for (label, read_ok, short_read, exp_diag, exp_badge) in [
        (
            "read_fail",
            false,
            false,
            BG_DIAG_READ_FAIL,
            "1.21 gr4 OFF:RD",
        ),
        (
            "short_read",
            true,
            true,
            BG_DIAG_CRC_FAIL,
            "1.21 gr4 OFF:CR",
        ),
    ] {
        let (c, _) = run_gate_case(
            emu,
            &GateCase {
                read_ok,
                short_read,
                file: Some(valid_all.clone()),
                ..Default::default()
            },
            real_rtos,
        );
        assert_eq!((c.opens, c.reads, c.closes), (1, 1, 1), "{label}");
        assert_gate_disarmed(emu, exp_diag, exp_badge, label);
    }

    // All 48 (enable, af, instant_ui, battery, wifi in {None, false, true}) subsets.
    for wifi in [None, Some(false), Some(true)] {
        for bits in 0u32..16 {
            let en = (bits & 1) != 0;
            let af = (bits & 2) != 0;
            let ui = (bits & 4) != 0;
            let bt = (bits & 8) != 0;
            let cfg = encode_enable_cfg_with_wifi(en, af, ui, bt, wifi).into_bytes();
            let (c, evs) = run_gate_case(
                emu,
                &GateCase {
                    file: Some(cfg.clone()),
                    ..Default::default()
                },
                real_rtos,
            );
            assert_eq!((c.stats, c.opens, c.reads, c.closes), (1, 1, 1, 1));
            let mask = parse_enable_cfg_mask(&cfg);
            let exp_flags = cfw_enable_flags_from_mask(mask);
            let any_pillar = af || ui || bt || wifi == Some(true);
            if !en || !any_pillar {
                let diag = if !en {
                    BG_DIAG_ENABLE_ZERO
                } else {
                    BG_DIAG_NO_PILLAR
                };
                assert_gate_disarmed(
                    emu,
                    diag,
                    "1.21 gr4 OFF:0",
                    &format!("disarmed/{bits}/{wifi:?}"),
                );
                continue;
            }
            assert_eq!(emu.r32(CFW_KILLSW_MAGIC_VA), CFW_BOOT_MAGIC);
            assert_eq!(emu.r32(CFW_KILLSW_FLAGS_VA), exp_flags);
            assert_eq!(emu.r32(CFW_KILLSW_FAULT_VA), 0);
            let mut want_badge = String::from("1.21 gr4 ");
            if af {
                want_badge.push('A');
            }
            if ui {
                want_badge.push('U');
            }
            if bt {
                want_badge.push('B');
            }
            if wifi == Some(true) {
                want_badge.push('W');
            }
            assert_eq!(
                run_about_ver_badge(emu, &format!("armed/{bits}/{wifi:?}")),
                want_badge
            );
            assert_eq!(emu.r32(GR4_LINUX_IPC_VA), GR4_LINUX_IPC_MAGIC);
            assert_eq!(emu.r32(GR4_LINUX_IPC_FLAGS_VA), exp_flags);
            assert_eq!(emu.r32(GR4_LINUX_IPC_VA + 8), !exp_flags);
            assert_eq!(emu.r32(GR4_LINUX_IPC_VA + 12), CFW_BOOT_MAGIC);
            assert_eq!(
                exp_flags & CFW_FLAG_AF_DEFAULT,
                if af { CFW_FLAG_AF_DEFAULT } else { 0 }
            );
            assert_eq!(
                exp_flags & CFW_FLAG_INSTANT_UI_DEFAULT,
                if ui { CFW_FLAG_INSTANT_UI_DEFAULT } else { 0 }
            );
            assert_eq!(
                exp_flags & CFW_FLAG_BATTERY_DEFAULT,
                if bt { CFW_FLAG_BATTERY_DEFAULT } else { 0 }
            );
            assert_eq!(
                exp_flags & CFW_FLAG_WIFI_DEFAULT,
                if wifi == Some(true) {
                    CFW_FLAG_WIFI_DEFAULT
                } else {
                    0
                }
            );
            if ui {
                assert_eq!(emu.r32(GR4_UI_STATE_VA), GR4_UI_STATE_MAGIC);
                assert_eq!(emu.r32(GR4_UI_STATE_VA + 4), GR4_UI_FLAGS_DEFAULT);
                assert_eq!(emu.r8(GR4_UI_LPM_BL_ONLY_VA), 0);
            } else {
                assert_eq!(emu.r32(GR4_UI_STATE_VA), 0);
            }
            if bt {
                let st = emu.get_batt_state();
                assert_eq!(st.magic, GR4_BATT_STATE_MAGIC);
                assert_eq!(st.flags, BT_F_DEFAULT_MASK);
                assert_eq!(st.imu_thresh_halfdeg, BT_DEFAULT_IMU_THRESH_HALFDEG);
                assert_eq!(st.monps_ms, BT_DEFAULT_MONPS_MS);
                assert_eq!(st.sleep_cap_s, BT_DEFAULT_SLEEP_CAP_S);
                assert_eq!(st.lpm_demote_s, BT_DEFAULT_LPM_DEMOTE_S);
                assert_eq!(st.dim_nt, BT_DEFAULT_DIM_NT);
            } else {
                assert_eq!(emu.r32(GR4_BATT_STATE_VA), 0);
            }
            // Check SMP publish ordering on full-armed run.
            if bits == 15 && wifi == Some(true) {
                let z_flags = evs
                    .iter()
                    .position(|e| *e == OrderEvent::Write(CFW_KILLSW_FLAGS_VA, 0))
                    .expect("zero flags");
                let z_magic = evs
                    .iter()
                    .position(|e| *e == OrderEvent::Write(CFW_KILLSW_MAGIC_VA, 0))
                    .expect("zero magic");
                assert!(z_flags < z_magic, "flags must zero before magic");
                let tail = [
                    OrderEvent::Write(GR4_LINUX_IPC_FLAGS_VA, exp_flags),
                    OrderEvent::DsbSy,
                    OrderEvent::Write(GR4_LINUX_IPC_VA, GR4_LINUX_IPC_MAGIC),
                    OrderEvent::DsbSy,
                    OrderEvent::Write(CFW_KILLSW_FAULT_VA, 0),
                    OrderEvent::Write(CFW_KILLSW_MAGIC_VA, CFW_BOOT_MAGIC),
                    OrderEvent::DsbSy,
                    OrderEvent::Write(CFW_KILLSW_FLAGS_VA, exp_flags),
                    OrderEvent::DsbSy,
                ];
                assert!(evs.ends_with(&tail), "bad publish order: {evs:?}");
            }
        }
    }

    // Valid edge formats: CRLF + comment + blank lines, no trailing LF, exact 1024 B.
    let crlf = {
        let body = "# header\r\n\r\nschema=gr4-cfw-enable/v1\r\ntarget=gr4-v1.21\r\nenable=1\r\naf=0\r\ninstant_ui=1\r\nbattery=1\r\nwifi=1\r\n";
        let crc = crc32fast::hash(body.as_bytes());
        format!("{body}crc32={crc:08x}\r\n\r\n").into_bytes()
    };
    let mut no_lf = encode_enable_cfg(true, false, false, true).into_bytes();
    assert_eq!(no_lf.pop(), Some(b'\n'));
    let exact_1024 = {
        let base =
            "schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=1\ninstant_ui=1\nbattery=1\n";
        let pad_len = ENABLE_CFG_MAX_BYTES - base.len() - 15 - 2; // '#' + '\n' + "crc32=xxxxxxxx\n"
        let body = format!("#{}\n{base}", "x".repeat(pad_len));
        let out = with_crc(&body);
        assert_eq!(out.len(), ENABLE_CFG_MAX_BYTES);
        out
    };
    for (label, cfg) in [("crlf", crlf), ("no_lf", no_lf), ("exact_1024", exact_1024)] {
        let exp = cfw_enable_flags_from_mask(parse_enable_cfg_mask(&cfg));
        assert_ne!(exp, 0, "{label}");
        run_gate_case(
            emu,
            &GateCase {
                file: Some(cfg),
                ..Default::default()
            },
            real_rtos,
        );
        assert_eq!(emu.r32(CFW_KILLSW_FLAGS_VA), exp, "{label}");
    }

    // Malformed configs (all fail-closed and still close handle).
    let mut bad_crc = valid_all.clone();
    let idx = bad_crc.len() - 2;
    bad_crc[idx] = if bad_crc[idx] == b'0' { b'1' } else { b'0' };
    let upper_crc = {
        let body =
            "schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=1\ninstant_ui=1\nbattery=1\n";
        let crc = crc32fast::hash(body.as_bytes());
        let s = format!("{crc:08X}");
        assert!(s.bytes().any(|b| b.is_ascii_uppercase()));
        format!("{body}crc32={s}\n").into_bytes()
    };
    let mut after_crc = encode_enable_cfg(true, true, true, true).into_bytes();
    after_crc.extend_from_slice(b"# trailing\n");
    let mut wifi_after_crc = encode_enable_cfg(true, true, true, true).into_bytes();
    wifi_after_crc.extend_from_slice(b"wifi=1\n");
    let mut non_ascii = b"# \x80\nschema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=0\ninstant_ui=0\nbattery=1\n".to_vec();
    let na_crc = crc32fast::hash(&non_ascii);
    non_ascii.extend_from_slice(format!("crc32={na_crc:08x}\n").as_bytes());

    let bad_cases: Vec<(&str, Vec<u8>)> = vec![
        ("bad_crc", bad_crc),
        ("upper_crc", upper_crc),
        ("truncated", valid_all[..valid_all.len() - 5].to_vec()),
        ("wrong_schema", with_crc("schema=gr4-cfw-enable/v2\ntarget=gr4-v1.21\nenable=1\naf=0\ninstant_ui=0\nbattery=1\n")),
        ("wrong_target", with_crc("schema=gr4-cfw-enable/v1\ntarget=gr4-v1.20\nenable=1\naf=0\ninstant_ui=0\nbattery=1\n")),
        ("unknown_key", with_crc("schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=0\ninstant_ui=0\nbattery=1\nfoo=1\n")),
        ("dup_batt", with_crc("schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=0\ninstant_ui=0\nbattery=1\nbattery=1\n")),
        ("dup_wifi", with_crc("schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=0\ninstant_ui=0\nbattery=1\nwifi=1\nwifi=0\n")),
        ("wifi_2", with_crc("schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=0\ninstant_ui=0\nbattery=1\nwifi=2\n")),
        ("enable_2", with_crc("schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=2\naf=0\ninstant_ui=0\nbattery=1\n")),
        ("missing_af", with_crc("schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\ninstant_ui=0\nbattery=1\n")),
        ("trailing_space", with_crc("schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1 \naf=0\ninstant_ui=0\nbattery=1\n")),
        ("bare_cr", with_crc("# a\rb\nschema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=0\ninstant_ui=0\nbattery=1\n")),
        ("tab", with_crc("#\ta\nschema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=0\ninstant_ui=0\nbattery=1\n")),
        ("comment_after_crc", after_crc),
        ("wifi_after_crc", wifi_after_crc),
        ("non_ascii", non_ascii),
    ];
    for (label, cfg) in bad_cases {
        assert_eq!(parse_enable_cfg_mask(&cfg), 0, "ref {label}");
        let (c, _) = run_gate_case(
            emu,
            &GateCase {
                file: Some(cfg),
                ..Default::default()
            },
            real_rtos,
        );
        assert_eq!((c.opens, c.reads, c.closes), (1, 1, 1), "{label}");
        assert_gate_disarmed(emu, BG_DIAG_CRC_FAIL, "1.21 gr4 OFF:CR", label);
    }

    // Sticky fault latch != 0 surfaces exact full 32-bit uppercase hex ("1.21 FXXXXXXXX")
    // so any tripped AF/UI/BATT/WIFI/master fault is immediately visible on real silicon.
    let all_flags = CFW_FLAG_MASTER_ARMED
        | CFW_FLAG_AF_DEFAULT
        | CFW_FLAG_INSTANT_UI_DEFAULT
        | CFW_FLAG_BATTERY_DEFAULT
        | CFW_FLAG_WIFI_DEFAULT;
    emu.set_killsw(CFW_BOOT_MAGIC, all_flags, 0x0000_0001);
    assert_eq!(run_about_ver_badge(emu, "af_fault_bit0"), "1.21 F00000001");
    emu.set_killsw(CFW_BOOT_MAGIC, all_flags, CFW_FLAG_INSTANT_UI_DEFAULT);
    assert_eq!(run_about_ver_badge(emu, "ui_faulted"), "1.21 F00300000");
    emu.set_killsw(CFW_BOOT_MAGIC, all_flags, 0x8000_0000);
    assert_eq!(run_about_ver_badge(emu, "master_fault"), "1.21 F80000000");
    emu.set_killsw(CFW_BOOT_MAGIC, all_flags, 0xdead_beef);
    assert_eq!(run_about_ver_badge(emu, "hex_af_digits"), "1.21 FDEADBEEF");
    emu.set_killsw(CFW_BOOT_MAGIC, CFW_FLAG_MASTER_ARMED, 0);
    assert_eq!(run_about_ver_badge(emu, "no_pillar_bits"), "1.21 gr4 OFF");
    emu.set_killsw(CFW_BOOT_MAGIC, all_flags & !CFW_FLAG_MASTER_ARMED, 0);
    assert_eq!(run_about_ver_badge(emu, "master_clear"), "1.21 gr4 OFF");
    emu.set_killsw(0, 0, 0);
    assert_eq!(run_about_ver_badge(emu, "uninit_zero"), "1.21 gr4 OFF");
}

#[test]
fn synthetic_batt_cave_all_13_hooks_off_and_on() {
    let mut emu = Emu::new(None, false, true);
    install_synthetic_hunks(&mut emu);
    verify_all_13_hooks_off_and_on(&mut emu);

    // AP=6 RO enforcement: `str r1, [r0]` into either cave must fault WRITE_PROT.
    emu.w32(PROBE_VA, 0xe580_1000);
    emu.w32(PROBE_VA + 4, ARM_NOP);
    for cave_va in [GR4_BATT_RO_EXT_VA, GR4_BOOT_GATE_RO_EXT_VA] {
        emu.set_reg(RegisterARM::R0, cave_va);
        emu.set_reg(RegisterARM::R1, 0);
        let err = emu
            .uc
            .emu_start(u64::from(PROBE_VA), u64::from(PROBE_VA + 4), 0, 4)
            .expect_err("AP=6 RO write must fault");
        assert_eq!(err, uc_error::WRITE_PROT);
    }
}

#[test]
fn synthetic_boot_gate_full_matrix() {
    let mut emu = Emu::new(None, false, true);
    install_synthetic_hunks(&mut emu);
    verify_boot_gate_matrix(&mut emu, false);

    // Direct bg_crc32_ieee differential vs crc32fast + bg_parse_enable_cfg NULL/1025 guards.
    let buf = OBJ_BASE + 0x3000;
    for sample in [b"".as_slice(), b"123456789", b"gr4-cfw-enable/v1\x00\xff"] {
        emu.write_bytes(buf, sample);
        emu.clear_bps();
        emu.set_reg(RegisterARM::SP, STACK_TOP);
        emu.set_reg(RegisterARM::LR, RETURN_VA);
        emu.set_reg(RegisterARM::R0, buf);
        emu.set_reg(RegisterARM::R1, sample.len() as u32);
        emu.run_until(SYM_BG_CRC32_IEEE, RETURN_VA, 20_000, |_, _| None);
        assert_eq!(emu.reg(RegisterARM::R0), crc32fast::hash(sample));
    }
    for (ptr, len) in [(0u32, 10u32), (buf, 0), (buf, 1025)] {
        emu.set_reg(RegisterARM::SP, STACK_TOP);
        emu.set_reg(RegisterARM::LR, RETURN_VA);
        emu.set_reg(RegisterARM::R0, ptr);
        emu.set_reg(RegisterARM::R1, len);
        emu.run_until(SYM_BG_PARSE_ENABLE_CFG, RETURN_VA, 200, |_, _| None);
        assert_eq!(emu.reg(RegisterARM::R0), 0);
    }
}

#[test]
fn synthetic_thumb2_elf_patch_sites_execute_exact_immediates() {
    let mut uc = Unicorn::new(Arch::ARM, Mode::THUMB | Mode::LITTLE_ENDIAN).expect("thumb uc");
    uc.ctl_set_cpu_model(ArmCpuModel::CORTEX_A7 as i32)
        .expect("cortex-a7");
    uc.mem_map(0x1_0000, 0x1000, Prot::READ | Prot::EXEC)
        .expect("map");
    let mut exec_site = |site: &ElfPatchSite, reg: RegisterARM, exp_old: u32, exp_new: u32| {
        for (bytes, exp) in [(site.expected_stock, exp_old), (site.replacement, exp_new)] {
            uc.mem_write(0x1_0000, bytes).expect("write");
            uc.mem_write(0x1_0000 + bytes.len() as u64, &[0x00, 0xbf])
                .expect("nop");
            uc.reg_write(reg, 0xdead_beef).expect("seed");
            uc.emu_start(0x1_0001, 0x1_0000 + bytes.len() as u64, 0, 8)
                .expect("exec thumb2");
            assert_eq!(
                uc.reg_read(reg).expect("read") as u32,
                exp,
                "{}",
                site.summary
            );
        }
    };
    exec_site(
        &SYSMGRD_POLL_SITES[0],
        RegisterARM::R5,
        100_000_000,
        500_000_000,
    );
    exec_site(
        &NETMGRD_POLL_SITES[0],
        RegisterARM::R6,
        100_000_000,
        500_000_000,
    );
    exec_site(
        &BLED_POLL_SITES[0],
        RegisterARM::R7,
        100_000_000,
        500_000_000,
    );
    exec_site(
        &BLED_POLL_SITES[1],
        RegisterARM::R10,
        100_000_000,
        500_000_000,
    );
    exec_site(
        &BLED_POLL_SITES[2],
        RegisterARM::R3,
        100_000_000,
        500_000_000,
    );
    exec_site(
        &WEBAPID_POLL_SITES[0],
        RegisterARM::R11,
        100_000_000,
        500_000_000,
    );
    exec_site(&SYSMGRD_BLE_ADV_SITES[0], RegisterARM::R3, 0x01fe, 0x0664);
    exec_site(
        &SYSMGRD_BLE_ADV_SITES[1],
        RegisterARM::R1,
        0x0152_0000,
        0x04c0_0000,
    );
    exec_site(
        &SYSMGRD_BLE_ADV_SITES[2],
        RegisterARM::R3,
        0x01fe_0152,
        0x0664_04c0,
    );
    exec_site(
        &SYSMGRD_BLE_ADV_SITES[3],
        RegisterARM::R2,
        0x0152_0000,
        0x04c0_0000,
    );
    exec_site(&SYSMGRD_BLE_ADV_SITES[4], RegisterARM::R2, 0x01fe, 0x0664);
    exec_site(
        &SYSMGRD_BLE_ADV_SITES[5],
        RegisterARM::R3,
        0x01fe_0152,
        0x0664_04c0,
    );
}

// --- Sandboxed /bin/sh -n + dash execution helpers ---

fn write_exec(path: &Path, body: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir");
    }
    fs::write(path, body).expect("write script");
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod");
}

fn check_sh_syntax(dir: &Path, name: &str, body: &str) {
    let p = dir.join(name);
    fs::write(&p, body).expect("write");
    for sh in ["/bin/sh", "dash"] {
        let out = Command::new(sh).arg("-n").arg(&p).output().expect("sh -n");
        assert!(
            out.status.success(),
            "{sh} -n failed on {name}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn sandbox_rewrite(script: &str, sb: &Path) -> String {
    let s = sb.display().to_string();
    let stripped = script
        .strip_prefix("#!/bin/sh -e\n")
        .map(|r| format!("#!/bin/sh -e\nkill() {{ echo \"kill $*\" >> \"$MOCK_LOG\"; }}\n{r}"))
        .or_else(|| {
            script
                .strip_prefix("#!/bin/sh\n")
                .map(|r| format!("#!/bin/sh\nkill() {{ echo \"kill $*\" >> \"$MOCK_LOG\"; }}\n{r}"))
        })
        .unwrap_or_else(|| script.to_owned());
    stripped
        .replace("/tmp/", &format!("{s}/tmp/"))
        .replace("/usr/bin/", &format!("{s}/usr/bin/"))
        .replace("/usr/lib/", &format!("{s}/usr/lib/"))
        .replace("/sys/", &format!("{s}/sys/"))
        .replace("/etc/revisions", &format!("{s}/etc/revisions"))
        .replace("/lib/firmware/", &format!("{s}/lib/firmware/"))
}

fn verify_scripts_in_dash(
    rc_local_t2: &str,
    load_iw612: &str,
    start_wlan: &str,
    stop_wlan: &str,
    shutdown: &str,
    ble_enable: &str,
) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sb = tmp.path();
    let syn = sb.join("syntax");
    fs::create_dir_all(&syn).expect("mkdir syn");
    check_sh_syntax(&syn, "rc.local", rc_local_t2);
    check_sh_syntax(&syn, "gr4_load_iw612.sh", load_iw612);
    check_sh_syntax(&syn, "start_wlan.sh", start_wlan);
    check_sh_syntax(&syn, "stop_wlan.sh", stop_wlan);
    check_sh_syntax(&syn, "shutdown.sh", shutdown);
    check_sh_syntax(&syn, "ble_enable.sh", ble_enable);

    let bin = sb.join("mockbin");
    fs::create_dir_all(sb.join("tmp")).expect("tmp");
    fs::create_dir_all(sb.join("etc/revisions")).expect("rev");
    fs::create_dir_all(sb.join("sys/bus/platform/drivers/sdhci-milbeaut")).expect("sys");
    fs::create_dir_all(sb.join("usr/lib/gr4-eco")).expect("eco");
    write_exec(&sb.join("usr/lib/gr4-eco/webapid"), "#!/bin/sh\nexit 0\n");
    write_exec(
        &sb.join("lib/firmware/nxp/bt_power_config_ALL.sh"),
        "#!/bin/sh\necho bt_pwr >> \"$MOCK_LOG\"\n",
    );
    write_exec(
        &sb.join("usr/bin/run_app"),
        "#!/bin/sh\necho \"run_app log=${WEBAPID_LOG_LEVEL:-} $*\" >> \"$MOCK_LOG\"\n",
    );
    write_exec(
        &sb.join("usr/bin/gr4_load_iw612.sh"),
        &sandbox_rewrite(load_iw612, sb),
    );

    // R2/GR4-01: install mock at exact stock path `/usr/bin/devmem2` (rewritten by
    // sandbox_rewrite) emitting real stock `devmem2` format (including 0x50ac1008 ~flags guard).
    let devmem2_mock = sb.join("usr/bin/devmem2");
    write_exec(
        &devmem2_mock,
        "#!/bin/sh\n\
         case \"$1\" in\n\
           0x50ac1000) [ -n \"$DM_LM\" ] && echo \"Value at address 0x50AC1000 (0xb6f00000): $DM_LM\" || exit 1 ;;\n\
           0x50ac1004) [ -n \"$DM_LF\" ] && echo \"Value at address 0x50AC1004 (0xb6f00004): $DM_LF\" || exit 1 ;;\n\
           0x50ac1008)\n\
             if [ -n \"${DM_LG:-}\" ]; then\n\
               echo \"Value at address 0x50AC1008 (0xb6f00008): $DM_LG\"\n\
             elif [ -n \"$DM_LF\" ]; then\n\
               _fh=\"0x${DM_LF#0x}\"; _fh=\"${_fh%????}\"; _fl=\"0x${DM_LF#0x????}\"\n\
               printf 'Value at address 0x50AC1008 (0xb6f00008): 0x%04X%04X\\n' $((_fh ^ 65535)) $((_fl ^ 65535))\n\
             else\n\
               exit 1\n\
             fi ;;\n\
           0x50ac1020) [ -n \"$DM_BM\" ] && echo \"Value at address 0x50AC1020 (0xb6f00020): $DM_BM\" || exit 1 ;;\n\
           0x50ac1024) [ -n \"$DM_BF\" ] && echo \"Value at address 0x50AC1024 (0xb6f00024): $DM_BF\" || exit 1 ;;\n\
           0x4fe90100) echo \"Value at address 0x4FE90100 (0xb6f00100): ${DM_REG:-0x00000001}\" ;;\n\
           0x4fe90110) echo \"Value at address 0x4FE90110 (0xb6f00110): ${DM_FAB:-0x00000001}\" ;;\n\
         esac\n",
    );
    write_exec(
        &bin.join("pidof"),
        "#!/bin/sh\n\
         case \"$1\" in\n\
           webapid) [ -n \"${PID_WEBAPID:-}\" ] && echo \"$PID_WEBAPID\" ;;\n\
           *) echo \"999\" ;;\n\
         esac\n",
    );
    write_exec(
        &bin.join("hostapd_cli"),
        "#!/bin/sh\n\
         if [ \"$1\" = \"status\" ]; then exit \"${HOSTAPD_STATUS_RC:-1}\"; fi\n\
         echo \"${HOSTAPD_PING:-FAIL}\"\n",
    );
    write_exec(
        &bin.join("lsmod"),
        "#!/bin/sh\n\
         [ -n \"${LSMOD_OUT:-}\" ] && printf '%s\\n' \"$LSMOD_OUT\" || true\n",
    );
    for cmd in [
        "start-stop-daemon",
        "ifconfig",
        "usleep",
        "insmod",
        "iw",
        "umount",
        "logger",
        "hciattach",
        "hciconfig",
        "hcitool",
        "stty",
        "killall",
    ] {
        write_exec(
            &bin.join(cmd),
            &format!("#!/bin/sh\necho \"{cmd} $*\" >> \"$MOCK_LOG\"\n"),
        );
    }

    let path_env = format!("{}:/usr/bin:/bin", bin.display());
    let log = sb.join("mock.log");

    // 1. Extract and execute gr4_bt_flags() under `dash -e`.
    let start = rc_local_t2
        .find("# gr4-cfw-batt: kill-switch")
        .expect("marker");
    let end = rc_local_t2[start..]
        .find("KERNEL_VERSION=$(uname -r)")
        .expect("kv")
        + start;
    let snippet = sandbox_rewrite(
        &format!(
            "#!/bin/sh -e\n{}\necho \"$BT_FLAGS $BT_LOG\"\n",
            &rc_local_t2[start..end]
        ),
        sb,
    );
    let snip_path = sb.join("bt_flags.sh");
    write_exec(&snip_path, &snippet);
    for (mode, lm, lf, bm, bf, exp) in [
        ("normal", "", "", "", "", "0x0 info"),
        (
            "normal",
            "0x584C3447",
            "0x03000000",
            "0x54423447",
            "0x0000FFFF",
            "0x0 info",
        ),
        (
            "normal",
            "0x584C3447",
            "0x8C000000",
            "0x54423447",
            "0x0000FFFF",
            "0x0 info",
        ),
        (
            "normal",
            "0x584c3447",
            "0x81000000",
            "0x54423447",
            "0x0000FFFF",
            "0x3ff warn",
        ),
        (
            "normal",
            "0x584C3447",
            "0x83000000",
            "0x54423447",
            "0x0000FFFF",
            "0x73ff warn",
        ),
        (
            "normal",
            "0x584C3447",
            "0x8F307FFF",
            "0x54423447",
            "0x00007DFF",
            "0x71ff info",
        ),
        (
            "restrict",
            "0x584C3447",
            "0x8F307FFF",
            "0x54423447",
            "0x00007FFF",
            "0x0 info",
        ),
        (
            "normal",
            "0x584C3447",
            "0x83000000",
            "0x00000000",
            "0x00007FFF",
            "0x0 info",
        ),
    ] {
        fs::write(sb.join("tmp/startup_mode"), format!("{mode}\n")).expect("mode");
        let out = Command::new("dash")
            .arg("-e")
            .arg(&snip_path)
            .env("PATH", &path_env)
            .env("MOCK_LOG", &log)
            .env("DM_LM", lm)
            .env("DM_LF", lf)
            .env("DM_BM", bm)
            .env("DM_BF", bf)
            .output()
            .expect("dash bt_flags");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim(),
            exp,
            "{mode}/{lf}/{bf}"
        );
    }

    // 2. start_wlan.sh: timeout (no spawn), PONG (spawn once), duplicate pidof (no spawn).
    let sw_path = sb.join("start_wlan.sh");
    write_exec(
        &sw_path,
        &format!("{}\nwait\n", sandbox_rewrite(start_wlan, sb)),
    );
    fs::write(sb.join("tmp/mounted"), "").expect("mounted");
    fs::write(sb.join("tmp/gr4_webapid_lazy"), "warn\n").expect("lazy");
    fs::write(
        sb.join("tmp/gr4_webapid_bin"),
        format!("{}/usr/lib/gr4-eco/webapid\n", sb.display()),
    )
    .expect("bin");

    fs::write(&log, "").expect("clear");
    let out = Command::new("dash")
        .args([sw_path.to_str().unwrap(), "ap"])
        .env("PATH", &path_env)
        .env("MOCK_LOG", &log)
        .env("HOSTAPD_PING", "FAIL")
        .output()
        .expect("start_wlan timeout");
    assert_eq!(out.status.code(), Some(1));
    assert!(!fs::read_to_string(&log).unwrap().contains("run_app"));

    fs::write(&log, "").expect("clear");
    let out = Command::new("dash")
        .args([sw_path.to_str().unwrap(), "ap"])
        .env("PATH", &path_env)
        .env("MOCK_LOG", &log)
        .env("HOSTAPD_PING", "PONG")
        .output()
        .expect("start_wlan ok");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let txt = fs::read_to_string(&log).unwrap();
    assert_eq!(txt.matches("run_app log=warn ").count(), 1, "{txt}");
    assert!(txt.contains("usr/lib/gr4-eco/webapid"), "{txt}");

    fs::write(&log, "").expect("clear");
    let out = Command::new("dash")
        .args([sw_path.to_str().unwrap(), "ap"])
        .env("PATH", &path_env)
        .env("MOCK_LOG", &log)
        .env("HOSTAPD_PING", "PONG")
        .env("PID_WEBAPID", "4242")
        .output()
        .expect("start_wlan dup");
    assert!(out.status.success());
    assert!(!fs::read_to_string(&log).unwrap().contains("run_app"));

    // 3. stop_wlan.sh & shutdown.sh.
    let stp_path = sb.join("stop_wlan.sh");
    write_exec(&stp_path, &sandbox_rewrite(stop_wlan, sb));
    for (pid, expect_kill) in [("4242", true), ("", false)] {
        fs::write(&log, "").expect("clear");
        let out = Command::new("dash")
            .args([stp_path.to_str().unwrap(), "ap"])
            .env("PATH", &path_env)
            .env("MOCK_LOG", &log)
            .env("PID_WEBAPID", pid)
            .output()
            .expect("stop_wlan");
        assert!(out.status.success());
        assert_eq!(
            fs::read_to_string(&log)
                .unwrap()
                .contains("kill -USR1 4242"),
            expect_kill
        );
    }

    let shd_path = sb.join("shutdown.sh");
    write_exec(&shd_path, &sandbox_rewrite(shutdown, sb));
    fs::write(sb.join("tmp/startup_mode"), "normal\n").expect("mode");
    fs::write(sb.join("tmp/bled_shutdown"), "").expect("bled");
    for (pid, expect_kill) in [("", false), ("4242", true)] {
        fs::write(&log, "").expect("clear");
        let out = Command::new("dash")
            .arg(&shd_path)
            .env("PATH", &path_env)
            .env("MOCK_LOG", &log)
            .env("PID_WEBAPID", pid)
            .output()
            .expect("shutdown");
        assert!(out.status.success());
        let txt = fs::read_to_string(&log).unwrap();
        assert_eq!(txt.contains("kill -USR1"), expect_kill, "{txt}");
        assert!(txt.contains("umount /media/storage*"), "{txt}");
    }

    // 4. gr4_load_iw612.sh idempotency + ble_enable.sh rebind gating.
    let loader = sb.join("usr/bin/gr4_load_iw612.sh");
    fs::write(&log, "").expect("clear");
    let out = Command::new("dash")
        .args([loader.to_str().unwrap(), "--markers-only"])
        .env("PATH", &path_env)
        .env("MOCK_LOG", &log)
        .output()
        .expect("markers-only");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!fs::read_to_string(&log).unwrap().contains("insmod"));

    fs::write(&log, "").expect("clear");
    let out = Command::new("dash")
        .arg(&loader)
        .env("PATH", &path_env)
        .env("MOCK_LOG", &log)
        .env("LSMOD_OUT", "moal 12345 0")
        .output()
        .expect("idempotent");
    assert!(out.status.success());
    assert!(!fs::read_to_string(&log).unwrap().contains("insmod"));

    fs::write(sb.join("tmp/gr4_iw612_lazy"), "").expect("iw lazy");
    let ble_path = sb.join("ble_enable.sh");
    write_exec(&ble_path, &sandbox_rewrite(ble_enable, sb));
    fs::write(&log, "").expect("clear");
    let out = Command::new("dash")
        .args([ble_path.to_str().unwrap(), "0"])
        .env("PATH", &path_env)
        .env("MOCK_LOG", &log)
        .env("FAB_CODE", "0x00000001")
        .env("REGION_CODE", "0x00000001")
        .output()
        .expect("ble_enable");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let txt = fs::read_to_string(&log).unwrap();
    assert!(
        txt.contains("insmod ") && txt.contains("hciattach "),
        "{txt}"
    );
    assert_eq!(
        fs::read_to_string(sb.join("sys/bus/platform/drivers/sdhci-milbeaut/bind")).unwrap(),
        "1b000000.mmc"
    );
}

#[test]
fn synthetic_initfs_dash_execution() {
    let mut fab =
        String::from("if [ \"$FAB_CODE\" = \"0x00000001\" ]; then\n    touch /tmp/tsmc\n");
    for i in 0..12 {
        if i == 6 {
            fab.push_str("elif [ \"$FAB_CODE\" = \"0x00000010\" ]; then\n    touch /tmp/umc\n");
        }
        fab.push_str(&format!(
            "    if [ \"$REGION_CODE\" = \"0x{i:08x}\" ]; then\n\
             \x20       insmod /lib/modules/$KERNEL_VERSION/extra/mlan.ko\n\
             \x20       insmod /lib/modules/$KERNEL_VERSION/extra/moal.ko mod_para=x &\n\
             \x20   fi\n"
        ));
    }
    fab.push_str("fi\n");
    let rc = format!(
        "#!/bin/sh -e\n\
         ENABLE_GET_BT_MODULE_SLEEPING=1\n\
         echo 425 > /sys/class/gpio/export\n\
         KERNEL_VERSION=$(uname -r)\n\
         {fab}\
         CAMCTLD_LOG=info /usr/bin/run_app /usr/bin/camctld -w &\n\
         SYSMGRD_LOG=info sysmgrd &\n\
         NETMGRD_LOG=info netmgrd &\n\
         wait %1\n\
         BLESRVD_LOG=info /usr/bin/run_app /usr/bin/bled &\n\
         WEBAPID_LOG_LEVEL=info /usr/bin/run_app /usr/bin/webapid &\n\
         MTPD_LOG_LEVEL=info /usr/bin/run_app /usr/bin/mtpd &\n\
         exit 0\n"
    );
    let sw = "\
#!/bin/sh
MODE=$1
HOSTAPD_CONF=/tmp/hostapd.conf
if [ \"$MODE\" = \"sta\" ]; then
    exit 1
else
    if ! start-stop-daemon -x /usr/sbin/hostapd -p /var/run/hostapd.pid -b -m -o -S -- $HOSTAPD_CONF; then
        exit 1
    fi
    ap_started=0
    if [ \"$(hostapd_cli -i uap0 ping)\" = \"PONG\" ]; then ap_started=1; fi
    if [ \"$ap_started\" != 1 ]; then
        echo \"wlan ap mode start timeout\"
        exit 1
    fi
fi
";
    let stp = "\
#!/bin/sh
MODE=$1
if [ \"$MODE\" = \"sta\" ]; then
    exit 1
else
    hostapd_stopped=0
    if ! hostapd_cli status >/dev/null 2>&1; then hostapd_stopped=1; fi
    if [ \"$hostapd_stopped\" != 1 ]; then
        echo \"cannot stop hostapd\"
        exit 1
    fi
fi
";
    let shd = "#!/bin/sh\nkill -USR1 `pidof webapid`\numount /media/storage*\nexit 0\n";
    let ble = "#!/bin/sh\nIS_RELOAD_REQUIRED=\"$1\"\nhciattach /dev/ttyUSI1 any 115200 flow\n";

    let trc = transform_rc_local(rc.as_bytes(), BattInitfsOptions::TIER1_AND_TIER2, false).unwrap();
    verify_scripts_in_dash(
        &trc.rc_local,
        trc.load_iw612_sh.as_deref().unwrap(),
        &transform_start_wlan_sh(sw.as_bytes(), true, false).unwrap(),
        &transform_stop_wlan_sh(stp.as_bytes(), false).unwrap(),
        &transform_shutdown_sh(shd.as_bytes(), false).unwrap(),
        &transform_ble_enable_sh(ble.as_bytes(), false).unwrap(),
    );
}

// --- Real-v1.21 firmware tests (gated on GR_FW_DIR) ---

fn require_fw() -> bool {
    std::env::var("GR4_REQUIRE_FW").as_deref() == Ok("1")
}

fn resolve_fw_paths() -> Option<(PathBuf, PathBuf)> {
    let Some(dir) = firmware_dir_from_env() else {
        assert!(
            !require_fw(),
            "GR4_REQUIRE_FW=1 but {GR_FW_DIR_ENV} is unset"
        );
        return None;
    };
    let direct = dir.join("gr4_full.bin");
    if direct.is_file() {
        let root = dir.parent().unwrap_or(&dir).to_path_buf();
        return Some((root, direct));
    }
    let nested = dir.join("unpacked").join("gr4_full.bin");
    if nested.is_file() {
        return Some((dir, nested));
    }
    assert!(
        !require_fw(),
        "GR4_REQUIRE_FW=1 but gr4_full.bin not found under {}",
        dir.display()
    );
    None
}

fn load_real_full() -> Option<&'static Vec<u8>> {
    static FULL: OnceLock<Vec<u8>> = OnceLock::new();
    let (_, path) = resolve_fw_paths()?;
    Some(FULL.get_or_init(|| {
        let data = fs::read(&path).expect("read gr4_full.bin");
        assert_eq!(sha256_hex(&data), GR4_V121_FULL_SHA256);
        data
    }))
}

fn stock_rtos_slice(full: &[u8]) -> &[u8] {
    let off = GR4_V121_RTOS_FULL_OFFSET as usize;
    &full[off..off + GR4_V121_RTOS_SIZE as usize]
}

#[test]
fn uc_bt_00_real_v121_image_fences_crt_and_mmu() {
    let Some((root, _)) = resolve_fw_paths() else {
        return;
    };
    let full = load_real_full().unwrap();

    let packed = root.join("gr4").join("fwdc248b.bin");
    if packed.is_file() {
        assert_eq!(
            sha256_hex(&fs::read(&packed).expect("read fwdc248b.bin")),
            GR4_V121_FWDC248B_SHA256
        );
    }

    let table = parse_partitions(full).expect("parse partitions");
    assert!(table.get(PartitionKind::FdrvPara).is_none());
    let rtos_part = table.get(PartitionKind::Rtos).expect("RTOS");
    assert_eq!(rtos_part.payload_offset, GR4_V121_RTOS_FULL_OFFSET as usize);
    assert_eq!(rtos_part.payload_len, GR4_V121_RTOS_SIZE as usize);
    let initfs_part = table.get(PartitionKind::InitFs).expect("INITFS");
    assert_eq!(
        sha256_hex(
            &full[initfs_part.payload_offset..initfs_part.payload_offset + initfs_part.payload_len]
        ),
        GR4_V121_INITFS_SHA256
    );

    let stock_rtos = stock_rtos_slice(full);
    assert_eq!(sha256_hex(stock_rtos), GR4_V121_RTOS_SHA256);

    let mut patched_full = full.clone();
    apply_all_hunks(
        &mut patched_full
            [rtos_part.payload_offset..rtos_part.payload_offset + rtos_part.payload_len],
    );

    // All 11 fenced partitions present and byte-identical.
    let fenced_kinds = [
        PartitionKind::BootPara,
        PartitionKind::DramPara,
        PartitionKind::PartPara,
        PartitionKind::M0,
        PartitionKind::Boot,
        PartitionKind::Linux,
        PartitionKind::Sric,
        PartitionKind::Cpu,
        PartitionKind::ShellCmd,
        PartitionKind::IconBin,
        PartitionKind::Res,
    ];
    assert_eq!(fenced_kinds.len(), GR4_BATT_FENCED_PARTITIONS.len());
    for kind in fenced_kinds {
        let p = table
            .get(kind)
            .unwrap_or_else(|| panic!("missing {kind:?}"));
        let r = p.payload_offset..p.payload_offset + p.payload_len;
        assert_eq!(
            &patched_full[r.clone()],
            &full[r],
            "fenced {kind:?} changed"
        );
    }

    // Exact 12 modified 4-byte hook words (11 batt + 1 boot_gate) plus the
    // in-stock-span recovery veneer cave (`0x5300_3db0..0x5300_3ff0`, verified
    // all-zero in stock, strictly below L1 MMU `0x5300_4000` and above vectors
    // `0x5300_0000..0x5300_2000`); 0 bytes inside any fenced VA range.
    let patched_rtos = stock_rtos_slice(&patched_full);
    let rv_end = GR4_RECOVERY_VENEERS_VA + GR4_RECOVERY_VENEERS_BYTES.len() as u32;
    let mut changed_hook_words = 0usize;
    let mut changed_rv_words = 0usize;
    for (i, (a, b)) in stock_rtos
        .as_chunks::<4>()
        .0
        .iter()
        .zip(patched_rtos.as_chunks::<4>().0.iter())
        .enumerate()
    {
        if a != b {
            let va = GR4_V121_RTOS_BASE_VA + (i as u32) * 4;
            if (GR4_RECOVERY_VENEERS_VA..rv_end).contains(&va) {
                assert_eq!(*a, [0, 0, 0, 0], "stock must be zero at veneer va={va:#x}");
                changed_rv_words += 1;
            } else {
                assert_eq!(find_batt_fence_overlap(va, va + 4), None, "va={va:#x}");
                changed_hook_words += 1;
            }
        }
    }
    assert_eq!(changed_hook_words, GR4_BATT_HUNKS.len() + 2);
    assert!(changed_rv_words > 0);
    // Explicitly verify Vectors/Reset (`0x5300_0000..0x5300_2000`) and L1 MMU
    // (`0x5300_4000..0x5300_8000`) remain 100% byte-identical to stock.
    assert_eq!(&patched_rtos[0x0000..0x2000], &stock_rtos[0x0000..0x2000]);
    assert_eq!(&patched_rtos[0x4000..0x8000], &stock_rtos[0x4000..0x8000]);
    for &(name, s, e) in &GR4_BATT_FENCED_VA_RANGES {
        if name == "Vectors_Reset_L1MMU" {
            continue;
        }
        if s >= GR4_V121_RTOS_BASE_VA && e <= GR4_V121_RTOS_BASE_VA + GR4_V121_RTOS_SIZE {
            let lo = (s - GR4_V121_RTOS_BASE_VA) as usize;
            let hi = (e - GR4_V121_RTOS_BASE_VA) as usize;
            assert_eq!(&patched_rtos[lo..hi], &stock_rtos[lo..hi], "{name}");
        }
    }

    // Verify 0x53aa_2390 is the sole ARM32 B/BL caller of 0x53aa_3a54 (post-spawn).
    let mut callers = Vec::new();
    for (i, chunk) in stock_rtos.as_chunks::<4>().0.iter().enumerate() {
        let w = u32::from_le_bytes(*chunk);
        if (w & 0x0e00_0000) == 0x0a00_0000 && (w >> 28) != 0xf {
            let va = GR4_V121_RTOS_BASE_VA + (i as u32) * 4;
            let imm = ((w & 0x00ff_ffff) as i32) << 8 >> 6;
            let dst = (va as i64 + 8 + i64::from(imm)) as u32;
            if dst == GR4_BOOT_GATE_HUNK.va {
                callers.push(va);
            }
        }
    }
    assert_eq!(callers, vec![STOCK_VA_BOOT_GATE_CALLER]);

    // L1 MMU descriptors, FileSystem vtable, and 12-byte zero CFW_KILLSW LMA.
    let u32_at = |va: u32| -> u32 {
        let o = (va - GR4_V121_RTOS_BASE_VA) as usize;
        u32::from_le_bytes(stock_rtos[o..o + 4].try_into().unwrap())
    };
    assert_eq!(u32_at(0x5300_4000 + 0x50a * 4), 0x50a1_4c22);
    assert_eq!(u32_at(0x5300_4000 + 0x544 * 4), 0x5441_c826);
    assert_eq!(u32_at(0x5300_4000 + 0x58f * 4), 0x58f1_4c26);
    assert_eq!(u32_at(STOCK_VA_FILESYSTEM_VTBL + 0x20), STOCK_VA_FS_OPEN);
    assert_eq!(u32_at(STOCK_VA_FILESYSTEM_VTBL + 0x24), STOCK_VA_FS_CLOSE);
    assert_eq!(u32_at(STOCK_VA_FILESYSTEM_VTBL + 0x28), STOCK_VA_FS_READ);
    assert_eq!(
        u32_at(STOCK_VA_FILESYSTEM_VTBL + 0x54),
        STOCK_VA_FS_GET_FILE_INFO
    );
    let lma_off = (CFW_KILLSW_LMA_VA - GR4_V121_RTOS_BASE_VA) as usize;
    assert_eq!(
        &stock_rtos[lma_off..lma_off + CFW_KILLSW_LEN],
        &[0u8; CFW_KILLSW_LEN]
    );

    // Execute literal stock CRT .data copy loop 0x5300_038c..0x5300_03a8.
    let mut emu = Emu::new(Some(patched_rtos), false, false);
    emu.trace.borrow_mut().record_writes = false;
    emu.set_killsw(CFW_BOOT_MAGIC, 0x8f30_7fff, 0x1234_5678);
    emu.run_until(0x5300_038c, 0x5300_03a8, 100_000, |_, _| None);
    assert_eq!(emu.r32(CFW_KILLSW_MAGIC_VA), 0);
    assert_eq!(emu.r32(CFW_KILLSW_FLAGS_VA), 0);
    assert_eq!(emu.r32(CFW_KILLSW_FAULT_VA), 0);
}

#[test]
fn uc_bt_01_real_v121_all_13_hooks_killsw_off_and_on() {
    let Some(full) = load_real_full() else { return };
    let mut patched = stock_rtos_slice(full).to_vec();
    apply_all_hunks(&mut patched);
    let mut emu = Emu::new(Some(&patched), false, true);
    verify_all_13_hooks_off_and_on(&mut emu);

    // Side-by-side stock vs patched-OFF parity on literal v1.21 HasImuMoved (VFP).
    let stock = stock_rtos_slice(full);
    let run_has_imu = |img: &[u8], roll: i16, pitch: i16| -> (u32, u32, u32, usize) {
        let mut e = Emu::new(Some(img), true, false);
        let asm_obj = OBJ_BASE + 0x100;
        let mgr = OBJ_BASE + 0x200;
        let lvl = OBJ_BASE + 0x300;
        e.w32(mgr + 4, lvl);
        e.set_killsw(0, 0, 0);
        e.set_batt_state(Gr4BattState::armed_default(BT_F_DEFAULT_MASK));
        e.set_reg(RegisterARM::SP, STACK_TOP);
        e.set_reg(RegisterARM::R0, asm_obj);
        e.set_bp(VA_GET_SYS_DATA_MGR);
        e.set_bp(VA_GET_LEVEL_ROLL);
        e.set_bp(VA_GET_LEVEL_PITCH);
        e.run_until(0x5326_1218, 0x5326_121c, 500, |u, bp| {
            let v = match bp {
                VA_GET_SYS_DATA_MGR => mgr,
                VA_GET_LEVEL_ROLL => i32::from(roll) as u32,
                VA_GET_LEVEL_PITCH => i32::from(pitch) as u32,
                _ => unreachable!(),
            };
            u.set_reg(RegisterARM::R0, v);
            Some(u.reg(RegisterARM::LR))
        });
        let nc_reads = e.trace.borrow().batt_state_reads;
        (
            e.reg(RegisterARM::R0),
            e.r32(asm_obj + 68),
            e.r32(asm_obj + 72),
            nc_reads,
        )
    };
    for (r, p) in [(1i16, 0i16), (2, 0), (-3, 4)] {
        let s = run_has_imu(stock, r, p);
        let q = run_has_imu(&patched, r, p);
        assert_eq!(s, q, "roll={r} pitch={p}");
        assert_eq!(q.3, 0);
    }
}

#[test]
fn uc_bt_02_real_v121_monps_tick_b1_b2_and_t1_03_04_08() {
    let Some(full) = load_real_full() else { return };
    let stock = stock_rtos_slice(full);
    let mut patched = stock.to_vec();
    apply_all_hunks(&mut patched);

    let asm_obj = OBJ_BASE + 0x100;
    let mgr = OBJ_BASE + 0x200;
    let sys_data = OBJ_BASE + 0x400; // [sys_data+0x518] -> lvl_wrap
    let lvl_wrap = OBJ_BASE + 0xc00; // [lvl_wrap+0] -> lvl_raw
    let lvl_raw = OBJ_BASE + 0xd00; // s16 roll @ +218, s16 pitch @ +220
    let frame_fp = STACK_TOP - 0x40; // [r11 - 52] holds u64 now_ms (8-B aligned)
    let frame_sp = STACK_TOP - 0x100;

    let setup = |e: &mut Emu<'_>| {
        e.w32(mgr + 4, sys_data);
        e.w32(sys_data + 0x518, lvl_wrap);
        e.w32(lvl_wrap, lvl_raw);
        for va in [
            VA_GET_SYS_DATA_MGR,
            VA_MUTEX_LOCK,
            VA_MUTEX_UNLOCK,
            VA_ASM_IS_MONPS_EN,
            VA_ASM_CAN_MONPS,
            VA_ASM_GET_MONPS_MS,
            VA_ASM_ENTER_MONPS,
            VA_ASM_EXIT_MONPS,
            VA_ASM_START_TIMER,
            VA_GET_TICK_MS,
        ] {
            e.set_bp(va);
        }
    };

    let tick = |e: &mut Emu<'_>, now_ms: u64, roll: i16, pitch: i16| -> BTreeMap<u32, usize> {
        e.w16(lvl_raw + 218, roll as u16);
        e.w16(lvl_raw + 220, pitch as u16);
        e.w64(frame_fp - 52, now_ms);
        e.set_reg(RegisterARM::R4, asm_obj);
        e.set_reg(RegisterARM::R11, frame_fp);
        e.set_reg(RegisterARM::SP, frame_sp);
        let mut hits = BTreeMap::new();
        e.run_until(0x5326_1214, 0x5326_1258, 2000, |u, bp| {
            *hits.entry(bp).or_insert(0) += 1;
            match bp {
                VA_GET_SYS_DATA_MGR => u.set_reg(RegisterARM::R0, mgr),
                VA_MUTEX_LOCK | VA_MUTEX_UNLOCK | VA_ASM_START_TIMER => {
                    u.set_reg(RegisterARM::R0, 0);
                }
                VA_ASM_IS_MONPS_EN | VA_ASM_CAN_MONPS => u.set_reg(RegisterARM::R0, 1),
                VA_ASM_GET_MONPS_MS => {
                    u.set_reg(RegisterARM::R0, 5000);
                    u.set_reg(RegisterARM::R1, 0);
                }
                VA_GET_TICK_MS => {
                    let dst = u.reg(RegisterARM::R0);
                    u.w64(dst, now_ms);
                }
                VA_ASM_ENTER_MONPS => u.w8(asm_obj + 0x41, 1),
                VA_ASM_EXIT_MONPS => u.w8(asm_obj + 0x41, 0),
                _ => unreachable!(),
            }
            Some(u.reg(RegisterARM::LR))
        });
        hits
    };

    // Bug B1 on literal stock v1.21 (VFP): 1.0 deg (2 half-deg) tremor resets timer forever.
    let mut se = Emu::new(Some(stock), true, false);
    setup(&mut se);
    for (t, r) in [
        (1000u64, 2i16),
        (2000, 0),
        (3000, 2),
        (4000, 0),
        (5000, 2),
        (6000, 0),
    ] {
        let h = tick(&mut se, t, r, 0);
        assert!(!h.contains_key(&VA_ASM_ENTER_MONPS), "stock t={t}");
        assert_eq!(se.r64(asm_obj + 40), t);
    }
    // Bug B2 on literal stock v1.21: while in_sleep=1 & in_monps=1, tilt exits MonPS.
    se.w8(asm_obj + 0x40, 1);
    se.w8(asm_obj + 0x41, 1);
    assert_eq!(tick(&mut se, 7000, 40, 0).get(&VA_ASM_EXIT_MONPS), Some(&1));

    // Patched ON (CPACR=0, executing literal GetLevelRoll/GetLevelPitch -> ldrsh!).
    let mut pe = Emu::new(Some(&patched), false, true);
    setup(&mut pe);
    pe.set_killsw(
        CFW_BOOT_MAGIC,
        CFW_FLAG_MASTER_ARMED | CFW_FLAG_BATTERY_DEFAULT,
        0,
    );
    pe.set_batt_state(Gr4BattState::armed_default(BT_F_DEFAULT_MASK));
    for (t, r, p) in [(1000u64, 0i16, 0i16), (2000, 20, -10), (3000, -20, 10)] {
        let h = tick(&mut pe, t, r, p);
        assert!(!h.contains_key(&VA_ASM_ENTER_MONPS), "t={t}");
        assert_eq!(pe.r64(asm_obj + 40), 0, "tremor must not reset MonPS timer");
    }
    assert_eq!(
        tick(&mut pe, 3001, 10, -5).get(&VA_ASM_ENTER_MONPS),
        Some(&1)
    );
    // Deliberate 20 deg tilt (40 half-deg) while awake exits MonPS.
    assert_eq!(tick(&mut pe, 4000, 40, 0).get(&VA_ASM_EXIT_MONPS), Some(&1));
    // Bug B2 fixed: while in_sleep=1 & in_monps=1, deliberate tilt keeps MonPS active!
    pe.w8(asm_obj + 0x40, 1);
    pe.w8(asm_obj + 0x41, 1);
    assert!(!tick(&mut pe, 5000, -40, 0).contains_key(&VA_ASM_EXIT_MONPS));
    assert_eq!(pe.r8(asm_obj + 0x41), 1);

    // BT-T1-04 through literal 0x5326_1354..0x5326_1214 (umull * 1000 + 64-bit cmp).
    pe.clear_bps();
    pe.set_bp(VA_UD_GET_SLEEP_SEC);
    pe.set_bp(VA_ASM_ENTER_SLEEP);
    for (stock_s, now_ms, expect_sleep) in [
        (60i32, 9_999u64, false),
        (60, 10_001, true),
        (-1, 60_000, false),
    ] {
        pe.w64(asm_obj + 32, 0);
        pe.w64(frame_fp - 52, now_ms);
        pe.set_reg(RegisterARM::R4, asm_obj);
        pe.set_reg(RegisterARM::R11, frame_fp);
        pe.set_reg(RegisterARM::SP, frame_sp);
        let mut slept = false;
        pe.run_until(0x5326_1354, 0x5326_1214, 400, |u, bp| {
            if bp == VA_UD_GET_SLEEP_SEC {
                u.set_reg(RegisterARM::R0, stock_s as u32);
            } else {
                slept = true;
            }
            Some(u.reg(RegisterARM::LR))
        });
        assert_eq!(slept, expect_sleep, "stock_s={stock_s} now_ms={now_ms}");
    }

    // BT-T1-08 through literal 0x5326_124c..0x5326_1258 (20 ticks -> 1 PowerOff).
    pe.clear_bps();
    for va in [
        VA_GET_APP_MODELS,
        VA_GET_SCREEN_MODEL,
        VA_SCREEN_POWER_OFF,
        VA_ASM_START_TIMER,
    ] {
        pe.set_bp(va);
    }
    pe.set_batt_state(Gr4BattState::armed_default(BT_F_DEFAULT_MASK));
    pe.w32(GR4_UI_STATE_VA, GR4_UI_STATE_MAGIC);
    pe.w8(GR4_UI_LPM_BL_ONLY_VA, 1);
    pe.w8(asm_obj + 0x40, 1);
    let mut total_off = 0usize;
    for t in 1..=22 {
        pe.set_reg(RegisterARM::R4, asm_obj);
        pe.set_reg(RegisterARM::SP, frame_sp);
        pe.run_until(0x5326_124c, 0x5326_1258, 400, |u, bp| {
            if bp == VA_SCREEN_POWER_OFF {
                assert_eq!(t, 20);
                total_off += 1;
            }
            Some(u.reg(RegisterARM::LR))
        });
    }
    assert_eq!(total_off, 1);
    assert_eq!(pe.r8(GR4_UI_LPM_BL_ONLY_VA), 0);
}

#[test]
fn uc_bt_03_real_v121_screen_and_t2_printf_canary() {
    let Some(full) = load_real_full() else { return };
    let mut patched = stock_rtos_slice(full).to_vec();
    apply_all_hunks(&mut patched);
    let mut emu = Emu::new(Some(&patched), false, true);
    emu.set_killsw(
        CFW_BOOT_MAGIC,
        CFW_FLAG_MASTER_ARMED | CFW_FLAG_BATTERY_DEFAULT,
        0,
    );
    emu.set_batt_state(Gr4BattState::armed_default(BT_F_DEFAULT_MASK));

    let scr = OBJ_BASE + 0x100;
    emu.w8(scr + 0x0b, 1); // mon_ps = 1

    // Literal BT-T1-05a (0x5326_b600) and BT-T1-05b (0x5326_b660) callers.
    for (start, end, mode) in [
        (0x5326_b600u32, 0x5326_b618u32, 1u32),
        (0x5326_b660, 0x5326_b678, 0),
    ] {
        emu.clear_bps();
        emu.set_bp(VA_SCREEN_SET_BRIGHTNESS);
        emu.set_reg(RegisterARM::SP, STACK_TOP - 16);
        emu.set_reg(RegisterARM::R0, 0x2001_5000);
        emu.set_reg(RegisterARM::R4, scr);
        emu.set_reg(RegisterARM::R5, 41);
        emu.set_reg(RegisterARM::R6, mode);
        emu.set_reg(RegisterARM::R7, 1);
        emu.set_reg(RegisterARM::R9, 41);
        let pc = emu.run_until(start, end, 200, |_, _| None);
        assert_eq!(pc, VA_SCREEN_SET_BRIGHTNESS);
        let c = emu.snapshot_call(pc);
        assert_eq!((c.r0, c.r1, c.r2, c.r3), (0x2001_5000, 1, 0, 1));
        assert_eq!(c.stack[1], 13);
        assert_eq!(c.stack[2], 1);
    }

    // Literal BT-T1-06 caller (0x5326_b460..0x5326_b46c).
    emu.clear_bps();
    emu.set_bp(VA_CALC_AUTOBRIGHT_NT);
    emu.set_reg(RegisterARM::SP, STACK_TOP);
    emu.set_reg(RegisterARM::R0, scr);
    emu.run_until(0x5326_b460, 0x5326_b46c, 200, |u, _| {
        u.set_reg(RegisterARM::R0, 1050);
        Some(u.reg(RegisterARM::LR))
    });
    assert_eq!(emu.reg(RegisterARM::R4), 840);
    assert_eq!(emu.reg(RegisterARM::R5), scr);

    // Literal BT-T1-07 caller (0x5326_b698..0x5326_b6a8): stores timer_id=0 @ [r4+0x20].
    emu.clear_bps();
    emu.set_bp(VA_APP_TIMER_START);
    emu.w32(scr + 0x20, 0x99);
    emu.w8(scr + 0x25, 1);
    emu.set_reg(RegisterARM::SP, STACK_TOP);
    emu.set_reg(RegisterARM::R0, 0x2001_6000);
    emu.set_reg(RegisterARM::R4, scr);
    let pc = emu.run_until(0x5326_b698, 0x5326_b6a8, 200, |_, _| None);
    assert_eq!(pc, 0x5326_b6a8);
    assert_eq!(emu.r32(scr + 0x20), 0);
    assert_eq!(emu.r8(scr + 0x25), 0);

    // F3: BT-T2-02 (printf gate) was intentionally removed in v1.21-gr4.2; verify
    // the stock printf entry at 0x5391_5020 is completely untouched.
    assert!(GR4_BATT_HUNKS.iter().all(|h| h.va != 0x5391_5020));

    // Literal BT-T2-03 caller (0x535b_0d14..0x535b_0d1c).
    emu.clear_bps();
    emu.set_bp(VA_WL_SET_POWER);
    emu.set_bp(VA_WL_INIT);
    emu.set_reg(RegisterARM::SP, STACK_TOP);
    emu.set_reg(RegisterARM::R0, 0x2001_7000);
    let mut calls = Vec::new();
    emu.run_until(0x535b_0d14, 0x535b_0d1c, 200, |u, bp| {
        calls.push((bp, u.reg(RegisterARM::R0), u.reg(RegisterARM::R1)));
        Some(u.reg(RegisterARM::LR))
    });
    assert_eq!(
        calls,
        vec![
            (VA_WL_SET_POWER, 0x2001_7000, 0),
            (VA_WL_INIT, 0x2001_7000, 0)
        ]
    );
}

#[test]
fn uc_bt_04_real_v121_boot_gate_matrix() {
    let Some(full) = load_real_full() else { return };
    let mut patched = stock_rtos_slice(full).to_vec();
    apply_all_hunks(&mut patched);
    let mut emu = Emu::new(Some(&patched), false, true);

    // Literal MainTask boot_mode dispatch @ 0x53aa_1ffc: {5,6,7,8,10} never hit 0x53aa_2254.
    let bu = OBJ_BASE + 0x100;
    for target in [
        0x53aa_2028u32,
        0x53aa_209c,
        0x53aa_20c8,
        0x53aa_2168,
        STOCK_VA_NORMAL_BOOT,
    ] {
        emu.set_bp(target);
    }
    for mode in 0u8..=10 {
        emu.w8(bu + 0x78, mode);
        emu.set_reg(RegisterARM::R4, bu);
        let dst = emu.run_until(STOCK_VA_BOOT_MODE_FORK, RETURN_VA, 16, |_, _| None);
        if matches!(mode, 5 | 6 | 7 | 8 | 10) {
            assert_ne!(dst, STOCK_VA_NORMAL_BOOT, "mode={mode}");
        } else {
            assert_eq!(dst, STOCK_VA_NORMAL_BOOT, "mode={mode}");
        }
    }

    verify_boot_gate_matrix(&mut emu, true);
}

#[test]
fn uc_bt_05_real_v121_initfs_transforms_and_dash() {
    let Some((root, _)) = resolve_fw_paths() else {
        return;
    };
    let rfs = root.join("gr4_rootfs");
    if !rfs.is_dir() {
        assert!(
            !require_fw(),
            "GR4_REQUIRE_FW=1 but {} missing",
            rfs.display()
        );
        return;
    }

    let rc_raw = fs::read(rfs.join("etc/rc.local")).expect("rc.local");
    let sw_raw = fs::read(rfs.join("usr/bin/start_wlan.sh")).expect("start_wlan.sh");
    let stp_raw = fs::read(rfs.join("usr/bin/stop_wlan.sh")).expect("stop_wlan.sh");
    let shd_raw = fs::read(rfs.join("usr/bin/shutdown.sh")).expect("shutdown.sh");
    let ble_raw = fs::read(rfs.join("usr/bin/ble_enable.sh")).expect("ble_enable.sh");

    let rc_t1 = transform_rc_local(&rc_raw, BattInitfsOptions::TIER1, true).expect("rc t1");
    let sw_t1 = transform_start_wlan_sh(&sw_raw, false, true).expect("sw t1");
    let tmp = tempfile::tempdir().expect("tmp");
    check_sh_syntax(tmp.path(), "rc_t1.local", &rc_t1.rc_local);
    check_sh_syntax(tmp.path(), "start_wlan_t1.sh", &sw_t1);

    let rc_t2 =
        transform_rc_local(&rc_raw, BattInitfsOptions::TIER1_AND_TIER2, true).expect("rc t2");
    let sw_t2 = transform_start_wlan_sh(&sw_raw, true, true).expect("sw t2");
    let stp = transform_stop_wlan_sh(&stp_raw, true).expect("stop_wlan");
    let shd = transform_shutdown_sh(&shd_raw, true).expect("shutdown");
    let ble = transform_ble_enable_sh(&ble_raw, true).expect("ble_enable");

    verify_scripts_in_dash(
        &rc_t2.rc_local,
        rc_t2.load_iw612_sh.as_deref().expect("helper"),
        &sw_t2,
        &stp,
        &shd,
        &ble,
    );

    // Side-by-side eco ELFs (stock SHA-256 enforced, exact site-only diffs).
    let assert_only_sites = |orig: &[u8], eco: &[u8], sites: &[ElfPatchSite]| {
        assert_eq!(orig.len(), eco.len());
        let mut allowed = BTreeSet::new();
        for s in sites {
            for off in s.offset..s.offset + s.replacement.len() {
                allowed.insert(off);
            }
            assert_eq!(
                &eco[s.offset..s.offset + s.replacement.len()],
                s.replacement
            );
        }
        for (i, (a, b)) in orig.iter().zip(eco.iter()).enumerate() {
            if a != b {
                assert!(allowed.contains(&i), "unexpected diff at {i:#x}");
            }
        }
    };
    let sys = fs::read(rfs.join("usr/bin/sysmgrd")).expect("sysmgrd");
    assert_only_sites(
        &sys,
        &build_sysmgrd_eco(&sys, true, false, true).unwrap(),
        &SYSMGRD_POLL_SITES,
    );
    assert_only_sites(
        &sys,
        &build_sysmgrd_eco(&sys, false, true, true).unwrap(),
        &SYSMGRD_BLE_ADV_SITES,
    );
    let mut both = SYSMGRD_POLL_SITES.to_vec();
    both.extend_from_slice(&SYSMGRD_BLE_ADV_SITES);
    assert_only_sites(
        &sys,
        &build_sysmgrd_eco(&sys, true, true, true).unwrap(),
        &both,
    );

    let net = fs::read(rfs.join("usr/bin/netmgrd")).expect("netmgrd");
    assert_only_sites(
        &net,
        &build_netmgrd_eco(&net, true).unwrap(),
        &NETMGRD_POLL_SITES,
    );
    let bled = fs::read(rfs.join("usr/bin/bled")).expect("bled");
    assert_only_sites(
        &bled,
        &build_bled_eco(&bled, true).unwrap(),
        &BLED_POLL_SITES,
    );
    let web = fs::read(rfs.join("usr/bin/webapid")).expect("webapid");
    assert_only_sites(
        &web,
        &build_webapid_eco(&web, true).unwrap(),
        &WEBAPID_POLL_SITES,
    );
}
