#![forbid(unsafe_code)]

//! Deterministic Unicorn 2.1.5 ARMv7-A Cortex-A7 cold-emulation and sandboxed
//! POSIX `dash` / `busybox ash` verification suite for the Ricoh GR IV
//! (`KB636`, `v1.21`) Pillar-4 Wi-Fi & GR World connectivity pack
//! (`0x5446_0000`, 4 `A7RTOS` `BL` hunks, `libgr4_wifi_sock.so`, and Core 3
//! Linux `INITFS` transforms `WF-LX-T1-01..07` + `WF-LX-T2-01`).
//!
//! - Offline synthetic tests (`synthetic_*`) always run in CI with zero
//!   firmware binaries.
//! - Real-binary tests (`uc_wf_00..=05`) are gated on `GR_FW_DIR` (pointing to
//!   the directory holding `gr4_full.bin`, or to a parent directory holding
//!   `unpacked/gr4_full.bin` and `gr4_rootfs/`). Set `GR4_REQUIRE_FW=1` to fail
//!   instead of skipping when `GR_FW_DIR` or `gr4_rootfs/` is absent.
//! - Memory discipline: `RTOS` and all 4 `AP=6` RO+X caves (`boot_gate`, `UI`,
//!   `BATT`, `WIFI`) are mapped strictly `Prot::READ | Prot::EXEC`, `IMAGE1`
//!   (`0x5d8a_0000..0x8000_0000`) stays unmapped and faulting, and
//!   `CPACR.cp10/cp11 = 0` disables VFP/NEON across every test.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::rc::Rc;
use std::sync::OnceLock;
use std::thread;
use std::time::Duration;

use gr_fw::targets::ricoh_gr4_cfw::{
    self as cfw, apply_rtos_patches, validate_initfs_overlay, EnableConfig, InitfsOverlay,
    LinuxIpcSlot, PatchPillar, PatchSet, RtosCaveBlob, RtosHunk, RtosKillSwitchSlot,
    FORBIDDEN_RTOS_VA_RANGES, RTOS_RO_EXT_BUDGET_END_VA, STOCK_V121_PARTITIONS,
};
use gr_fw::{parse_partitions, PartitionKind};
use gr_fw_hooks::targets::ricoh_gr4_cfw_batt::{
    self as batt, build_bled_eco, find_batt_fence_overlap, BattInitfsOptions, Gr4BattState,
    BT_F_DEFAULT_MASK, GR4_BATT_CAVE_BYTES, GR4_BATT_HUNKS, GR4_BATT_RO_EXT_VA, GR4_BATT_STATE_VA,
    WEBAPID_POLL_SITES,
};
use gr_fw_hooks::targets::ricoh_gr4_cfw_gate::{
    cfw_diag_magic, cfw_enable_flags_from_mask, encode_enable_cfg_with_wifi, parse_enable_cfg_mask,
    BG_DIAG_CRC_FAIL, BG_DIAG_ENABLE_ZERO, BG_DIAG_NON_NORMAL_MODE, BG_DIAG_NO_PILLAR,
    CFW_BOOT_MAGIC, CFW_FLAG_BATTERY_DEFAULT, CFW_FLAG_INSTANT_UI_DEFAULT, CFW_FLAG_MASTER_ARMED,
    CFW_FLAG_WIFI_DEFAULT, CFW_KILLSW_FAULT_VA, CFW_KILLSW_FLAGS_VA, CFW_KILLSW_LEN,
    CFW_KILLSW_LMA_VA, CFW_KILLSW_MAGIC_VA, ENABLE_CFG_CAMERA_PATH, ENABLE_CFG_MAX_BYTES,
    FS_OPEN_MODE_RDONLY, GR4_BOOT_GATE_CAVE_BYTES, GR4_BOOT_GATE_HUNK, GR4_BOOT_GATE_RO_EXT_VA,
    GR4_IPC_WIPE_END_VA, GR4_IPC_WIPE_START_VA, GR4_LINUX_IPC_FLAGS_VA, GR4_LINUX_IPC_MAGIC,
    GR4_LINUX_IPC_VA, GR4_RECOVERY_VENEERS_BYTES, GR4_RECOVERY_VENEERS_VA, GR4_RW_WIPE_END_VA,
    GR4_RW_WIPE_START_VA, GR4_UI_FLAGS_DEFAULT, GR4_UI_STATE_MAGIC, GR4_UI_STATE_VA,
    GR4_V121_FULL_SHA256, GR4_V121_FWDC248B_SHA256, GR4_V121_RTOS_BASE_VA,
    GR4_V121_RTOS_FULL_OFFSET, GR4_V121_RTOS_SHA256, GR4_V121_RTOS_SIZE, GR4_WIFI_STATE_END_VA,
    GR4_WIFI_STATE_VA, STOCK_BOOT_MAILBOX_VA, STOCK_BOOT_REASON_VA, STOCK_MENU_POWER_FLAG_MAGIC,
    STOCK_MENU_POWER_FLAG_VA, STOCK_VA_BOOT_GATE_CALLER, STOCK_VA_BOOT_GATE_CONT,
    STOCK_VA_FILESYSTEM_VTBL, STOCK_VA_FILE_INFO_VTBL, STOCK_VA_FS_CLOSE,
    STOCK_VA_FS_GET_FILE_INFO, STOCK_VA_FS_OPEN, STOCK_VA_FS_READ, STOCK_VA_GET_BOOT_REASON,
    STOCK_VA_IS_MENU_POWER, STOCK_VA_IS_SD_PRESENT, STOCK_VA_STORAGE_WAIT_MOUNT,
    STOCK_VA_WAIT_SD_MOUNT,
};
use gr_fw_hooks::targets::ricoh_gr4_cfw_ui::{
    self as ui, apply_ui_hunks, GR4_UI_CAVE_BYTES, GR4_UI_CAVE_VA, GR4_UI_HUNKS,
};
use gr_fw_hooks::targets::ricoh_gr4_cfw_wifi::{
    apply_wifi_hunks, build_webapid_wifi, decode_g4lx_wifi_tier, hunk_by_id,
    is_fenced_firmware_path, transform_ble_enable_sh, transform_gr4_load_iw612_sh,
    transform_rc_local, transform_start_wlan_sh, transform_stop_wlan_sh,
    verify_fenced_firmware_dir, Gr4WifiState, WifiInitfsOptions, CFW_FLAG_WIFI_MASK,
    CFW_FLAG_WIFI_T1, CFW_FLAG_WIFI_T2, CFW_WF_T1_ARM_MASK, CFW_WF_T2_ARM_MASK,
    GR4_V121_INITFS_FULL_OFFSET, GR4_V121_INITFS_SHA256, GR4_V121_INITFS_SIZE, GR4_WIFI_CAVE_BYTES,
    GR4_WIFI_FENCED_FIRMWARE_FILES, GR4_WIFI_FENCED_PARTITIONS, GR4_WIFI_FENCED_POWER_RAIL_VA,
    GR4_WIFI_HUNKS, GR4_WIFI_LIB_SH, GR4_WIFI_RO_EXT_END_VA, GR4_WIFI_RO_EXT_VA,
    GR4_WIFI_STATE_LEN, GR4_WIFI_STATE_MAGIC, GR4_WIFI_SYSCTLS, GR4_WIFI_TOUCHED_INITFS_PATHS,
    GR4_WIFI_UDHCPD_CONF, LIBGR4_WIFI_SOCK_BYTES, STOCK_HOSTAPD_24GHZ_CONF_SHA256,
    STOCK_HOSTAPD_5GHZ_CONF_SHA256, STOCK_HTCOMM_GUARD_VA, STOCK_HTCOMM_OBJ_VA,
    STOCK_HTCOMM_RAW_WLAN_VA, STOCK_RC_LOCAL_MOAL_BRANCHES, STOCK_UDHCPD_CONF_SHA256,
    STOCK_VA_ASM_CAN_ENTER_APO, STOCK_VA_ASM_CAN_ENTER_SLEEP, STOCK_VA_ASM_IS_APO_ALLOWED,
    STOCK_VA_EVFLAG_WAIT, STOCK_VA_GET_SYS_DATA_MGR, STOCK_VA_GET_TICK, STOCK_VA_GET_WLAN_STATE,
    WEBAPID_KEEPALIVE_SITES, WF_F_HANDOFF_GRACE, WF_F_IPC_TIMEOUT_15S, WF_F_T1_MASK,
    WF_F_T1_T2_MASK, WF_F_UNIQUE_APO_GUARD, WF_IPC_TIMEOUT_EXT_MS, WF_IPC_TIMEOUT_STOCK_MS,
    WF_LX_AP_STARTING, WIFI_HELPER_PATH, WIFI_SOCK_SHIM_PATH, WIFI_WEBAPID_PATH,
};
use gr_sim_cpu_rtos::harness::CALLEE_SAVED_GPR_SENTINELS;
use gr_sim_cpu_rtos::{firmware_dir_from_env, sha256_hex, GR_FW_DIR_ENV};
use unicorn_engine::unicorn_const::{Arch, HookType, MemType, Mode, Prot};
use unicorn_engine::{ArmCpuModel, RegisterARM, RegisterARMCP, Unicorn};

const RTOS_MAP_SIZE: u64 = 0x0140_d000;
const DATA_VMA_BASE: u32 = 0x5500_0000;
const DATA_MAP_SIZE: u64 = 0x0005_9000;
const HTCOMM_BSS_PAGE: u32 = 0x550a_2000;
const IPC_MAP_SIZE: u64 = 0x2000;
const RW_MAP_SIZE: u64 = 0x4000;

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

// Stock A7RTOS helpers used by real-v1.21 OnTick / IsApoAllowed / SetWlan / WaitResponse.
const VA_GET_APP_MODELS: u32 = 0x5324_0cac;
const VA_GET_EVENT_MODEL: u32 = 0x5324_0e20;
const VA_GET_USER_DATA: u32 = 0x5324_1240;
const VA_GET_USB_MODEL: u32 = 0x5324_1300;
const VA_POST_APP_EVENT: u32 = 0x5325_eb24;
const VA_ASM_GET_APO_MS: u32 = 0x5326_08cc;
const VA_ASM_IS_MONPS_EN: u32 = 0x5326_0a08;
const VA_ASM_ENTER_SLEEP: u32 = 0x5326_0b74;
const VA_ASM_HAS_IMU_MOVED: u32 = 0x5326_0ccc;
const VA_ASM_START_TIMER: u32 = 0x5326_0d7c;
const VA_UD_GET_APO_SEC: u32 = 0x5329_f77c;
const VA_UD_GET_SLEEP_SEC: u32 = 0x5329_f788;
const VA_USB_IS_BUSY: u32 = 0x5338_785c;
const VA_HTCOMM_SET_WLAN: u32 = 0x535f_cc94;
const VA_SYS_SET_WLAN_PROP: u32 = 0x5377_848c;
const VA_GET_LEVEL_ROLL: u32 = 0x5377_be84;
const VA_GET_LEVEL_PITCH: u32 = 0x5377_bec8;
const VA_IPC_MSG_GET_CMD: u32 = 0x537b_cfc4;
const VA_IPC_MASK_TABLE: u32 = 0x53ed_af94;

// All 23 Pillar-1 AF (P01..P23) sibling hook VAs (paired with 22 UI + 13 BATT + 1 boot_gate = 59).
const SIBLING_AF_HOOK_VAS: [u32; 23] = [
    0x5363_f6ec,
    0x5363_e1f0,
    0x5363_e730,
    0x5362_3338,
    0x5362_68f4,
    0x5362_6974,
    0x5362_68e8,
    0x5362_6cd8,
    0x5362_6a44,
    0x5362_2a0c,
    0x5363_3fc4,
    0x5360_e330,
    0x5360_e390,
    0x5360_e3fc,
    0x5360_e4a4,
    0x5360_e6e8,
    0x5360_e4d8,
    0x5366_57c4,
    0x538e_91f8,
    0x5389_6f94,
    0x5367_4ff8,
    0x5365_bf48,
    0x5365_3ea8,
];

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
struct CallRecord {
    va: u32,
    args: [u32; 4],
    sp: u32,
    lr: u32,
}

#[derive(Default)]
struct TraceState {
    breakpoints: BTreeSet<u32>,
    hit_bp: Option<u32>,
    skip_once: Option<u32>,
    record_writes: bool,
    writes: Vec<MemWrite>,
    wifi_state_reads: usize,
    htcomm_raw_reads: usize,
}

struct Emu<'a> {
    uc: Unicorn<'a, Rc<RefCell<TraceState>>>,
    trace: Rc<RefCell<TraceState>>,
    hooked_bps: BTreeSet<u32>,
}

fn disable_vfp<D>(uc: &mut Unicorn<'_, D>) {
    for sec in [0u32, 1u32] {
        let _ = uc.reg_write_arm_coproc(&RegisterARMCP {
            cp: 15,
            is64: 0,
            sec,
            crn: 1,
            crm: 1,
            opc1: 0,
            opc2: 2,
            val: 0,
        });
    }
    let boot_va = u64::from(SENTINEL_PAGE + 0x100);
    let insns: [u32; 4] = [
        0xee11_0f50, // mrc p15, 0, r0, c1, c0, 2
        0xe3c0_060f, // bic r0, r0, #0x00f00000
        0xee01_0f50, // mcr p15, 0, r0, c1, c0, 2
        0xf57f_f06f, // isb sy
    ];
    let mut bytes = Vec::with_capacity(20);
    for w in insns {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes.extend_from_slice(&ARM_NOP.to_le_bytes());
    uc.mem_write(boot_va, &bytes).expect("write vfp disable");
    uc.emu_start(boot_va, boot_va + 16, 0, 32)
        .expect("disable vfp");
}

impl<'a> Emu<'a> {
    fn new(rtos: Option<&[u8]>) -> Self {
        let trace = Rc::new(RefCell::new(TraceState {
            record_writes: true,
            ..TraceState::default()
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

        // Map all 4 AP=6 RO+X caves strictly READ | EXEC.
        for (va, map_len, bytes) in [
            (
                GR4_BOOT_GATE_RO_EXT_VA,
                0x1000u64,
                &GR4_BOOT_GATE_CAVE_BYTES[..],
            ),
            (GR4_UI_CAVE_VA, 0x1000u64, &GR4_UI_CAVE_BYTES[..]),
            (GR4_BATT_RO_EXT_VA, 0x1000u64, &GR4_BATT_CAVE_BYTES[..]),
            (GR4_WIFI_RO_EXT_VA, 0x2000u64, &GR4_WIFI_CAVE_BYTES[..]),
        ] {
            uc.mem_map(u64::from(va), map_len, Prot::READ | Prot::EXEC)
                .expect("map cave RX");
            uc.mem_write(u64::from(va), bytes).expect("write cave");
        }

        // RW regions (IMAGE1 0x5d8a_0000..0x8000_0000 intentionally unmapped).
        for (base, len) in [
            (DATA_VMA_BASE, DATA_MAP_SIZE),
            (HTCOMM_BSS_PAGE, 0x1000),
            (0x553a_2000, 0x1000), // SystemConfig* @ 0x553a_2558 (F4 Monochrome gate)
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

        disable_vfp(&mut uc);

        uc.add_mem_hook(
            HookType::MEM_WRITE,
            0,
            0xffff_ffff,
            |uc, _mt: MemType, addr, size, value| {
                let a = addr as u32;
                if !(STACK_BASE..STACK_END).contains(&a) {
                    let mut st = uc.get_data().borrow_mut();
                    if st.record_writes {
                        st.writes.push(MemWrite {
                            addr: a,
                            size,
                            value: value as u64,
                        });
                    }
                }
                true
            },
        )
        .expect("mem write hook");

        uc.add_mem_hook(
            HookType::MEM_READ,
            u64::from(GR4_WIFI_STATE_VA),
            u64::from(GR4_WIFI_STATE_END_VA - 1),
            |uc, _mt: MemType, _addr, _size, _value| {
                uc.get_data().borrow_mut().wifi_state_reads += 1;
                true
            },
        )
        .expect("wifi state read hook");

        uc.add_mem_hook(
            HookType::MEM_READ,
            u64::from(STOCK_HTCOMM_RAW_WLAN_VA),
            u64::from(STOCK_HTCOMM_RAW_WLAN_VA),
            |uc, _mt: MemType, _addr, _size, _value| {
                uc.get_data().borrow_mut().htcomm_raw_reads += 1;
                true
            },
        )
        .expect("htcomm raw read hook");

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
        st.writes.clear();
        st.wifi_state_reads = 0;
        st.htcomm_raw_reads = 0;
        st.hit_bp = None;
        st.skip_once = None;
        st.record_writes = true;
    }

    fn w8(&mut self, va: u32, v: u8) {
        self.uc.mem_write(u64::from(va), &[v]).expect("w8");
    }

    fn r8(&self, va: u32) -> u8 {
        let mut b = [0u8; 1];
        self.uc.mem_read(u64::from(va), &mut b).expect("r8");
        b[0]
    }

    fn w32(&mut self, va: u32, v: u32) {
        self.uc
            .mem_write(u64::from(va), &v.to_le_bytes())
            .expect("w32");
    }

    fn r32(&self, va: u32) -> u32 {
        let mut b = [0u8; 4];
        self.uc.mem_read(u64::from(va), &mut b).expect("r32");
        u32::from_le_bytes(b)
    }

    fn w64(&mut self, va: u32, v: u64) {
        self.uc
            .mem_write(u64::from(va), &v.to_le_bytes())
            .expect("w64");
    }

    fn r64(&self, va: u32) -> u64 {
        let mut b = [0u8; 8];
        self.uc.mem_read(u64::from(va), &mut b).expect("r64");
        u64::from_le_bytes(b)
    }

    fn write_bytes(&mut self, va: u32, data: &[u8]) {
        self.uc.mem_write(u64::from(va), data).expect("write_bytes");
    }

    fn read_bytes(&self, va: u32, len: usize) -> Vec<u8> {
        self.uc
            .mem_read_as_vec(u64::from(va), len)
            .expect("read_bytes")
    }

    fn read_cstr(&self, va: u32, max_len: usize) -> String {
        let raw = self.read_bytes(va, max_len);
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        String::from_utf8(raw[..end].to_vec()).expect("utf8 cstr")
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

    fn set_wifi_state(&mut self, st: Gr4WifiState) {
        self.write_bytes(GR4_WIFI_STATE_VA, &st.to_le_bytes());
    }

    fn get_wifi_state(&self) -> Gr4WifiState {
        let mut b = [0u8; GR4_WIFI_STATE_LEN];
        self.uc
            .mem_read(u64::from(GR4_WIFI_STATE_VA), &mut b)
            .expect("read wifi state");
        Gr4WifiState::from_le_bytes(b)
    }

    fn snapshot_call(&self, va: u32) -> CallRecord {
        CallRecord {
            va,
            args: [
                self.reg(RegisterARM::R0),
                self.reg(RegisterARM::R1),
                self.reg(RegisterARM::R2),
                self.reg(RegisterARM::R3),
            ],
            sp: self.reg(RegisterARM::SP),
            lr: self.reg(RegisterARM::LR),
        }
    }

    fn run_until<F>(&mut self, start: u32, until: u32, max_insns: usize, mut on_bp: F) -> u32
    where
        F: FnMut(&mut Self, u32) -> Option<u32>,
    {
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
                        assert_eq!(cur, until, "stopped at {cur:#010x} before {until:#010x}");
                        break 'outer cur;
                    }
                }
            }
            panic!("exceeded 256 breakpoint steps from {start:#010x}");
        };
        if added_until {
            self.trace.borrow_mut().breakpoints.remove(&until);
        }
        result
    }
}

#[derive(Clone, Copy)]
struct StubEnv {
    can_sleep: u32,
    is_apo: u32,
    can_apo: u32,
    wlan_state: u32,
    evflag_ret: u32,
    now_ms: u64,
}

impl Default for StubEnv {
    fn default() -> Self {
        Self {
            can_sleep: 1,
            is_apo: 0,
            can_apo: 1,
            wlan_state: 0,
            evflag_ret: 0x42,
            now_ms: 123_456,
        }
    }
}

fn call_wifi_hook(
    emu: &mut Emu<'_>,
    id: &str,
    args: [u32; 4],
    env: StubEnv,
) -> (u32, Vec<CallRecord>) {
    let h = hunk_by_id(id).expect("known hunk");
    let mgr = OBJ_BASE + 0x200;
    let sys_data = OBJ_BASE + 0x300;
    emu.w32(mgr + 4, sys_data);

    emu.clear_bps();
    for va in [
        STOCK_VA_ASM_CAN_ENTER_SLEEP,
        STOCK_VA_ASM_IS_APO_ALLOWED,
        STOCK_VA_ASM_CAN_ENTER_APO,
        STOCK_VA_GET_SYS_DATA_MGR,
        STOCK_VA_GET_WLAN_STATE,
        STOCK_VA_EVFLAG_WAIT,
        STOCK_VA_GET_TICK,
    ] {
        emu.set_bp(va);
    }
    emu.reset_trace();
    emu.seed_callee_saved();
    emu.set_reg(RegisterARM::R0, args[0]);
    emu.set_reg(RegisterARM::R1, args[1]);
    emu.set_reg(RegisterARM::R2, args[2]);
    emu.set_reg(RegisterARM::R3, args[3]);
    emu.set_reg(RegisterARM::SP, STACK_TOP);
    emu.set_reg(RegisterARM::LR, RETURN_VA);

    let mut calls = Vec::new();
    let stop = emu.run_until(h.va, h.va + 4, 500, |e, bp| {
        let rec = e.snapshot_call(bp);
        assert_eq!(rec.sp & 7, 0, "{id}: SP misaligned calling {bp:#010x}");
        calls.push(rec);
        match bp {
            STOCK_VA_ASM_CAN_ENTER_SLEEP => e.set_reg(RegisterARM::R0, env.can_sleep),
            STOCK_VA_ASM_IS_APO_ALLOWED => e.set_reg(RegisterARM::R0, env.is_apo),
            STOCK_VA_ASM_CAN_ENTER_APO => e.set_reg(RegisterARM::R0, env.can_apo),
            STOCK_VA_GET_SYS_DATA_MGR => e.set_reg(RegisterARM::R0, mgr),
            STOCK_VA_GET_WLAN_STATE => {
                assert_eq!(rec.args[0], sys_data);
                e.set_reg(RegisterARM::R0, env.wlan_state);
            }
            STOCK_VA_EVFLAG_WAIT => e.set_reg(RegisterARM::R0, env.evflag_ret),
            STOCK_VA_GET_TICK => {
                e.w64(rec.args[0], env.now_ms);
                e.set_reg(RegisterARM::R0, 0);
            }
            _ => unreachable!(),
        }
        // Clobber caller-saved scratch registers to enforce strict AAPCS.
        e.set_reg(RegisterARM::R1, 0xa1a1_a1a1);
        e.set_reg(RegisterARM::R2, 0xa2a2_a2a2);
        e.set_reg(RegisterARM::R3, 0xa3a3_a3a3);
        e.set_reg(RegisterARM::R12, 0xacac_acac);
        Some(rec.lr)
    });
    assert_eq!(stop, h.va + 4);
    assert_eq!(emu.reg(RegisterARM::SP), STACK_TOP, "{id}: SP leaked");
    emu.assert_callee_saved(id);
    (emu.reg(RegisterARM::R0), calls)
}

fn verify_all_4_hooks_matrix(emu: &mut Emu<'_>) {
    let asm_obj = OBJ_BASE + 0x100;
    let env_on = StubEnv {
        can_sleep: 1,
        is_apo: 1,
        can_apo: 1,
        wlan_state: 2,
        evflag_ret: 0x42,
        now_ms: 999_000,
    };

    // 1. Kill-switch OFF / partial / faulted: 0 reads of GR4_WIFI_STATE, 0 non-stack writes,
    //    exact stock tail-call (SP == STACK_TOP, LR == h.va + 4).
    emu.set_wifi_state(Gr4WifiState::armed_default(WF_F_T1_T2_MASK));
    emu.w32(STOCK_HTCOMM_GUARD_VA, 1);
    emu.w8(STOCK_HTCOMM_RAW_WLAN_VA, 1);
    for (magic, flags, fault) in [
        (0, 0, 0),
        (0, CFW_WF_T2_ARM_MASK, 0),
        (CFW_BOOT_MAGIC ^ 1, CFW_WF_T2_ARM_MASK, 0),
        (CFW_BOOT_MAGIC, 0, 0),
        (CFW_BOOT_MAGIC, CFW_FLAG_WIFI_DEFAULT, 0), // b31=0
        (
            CFW_BOOT_MAGIC,
            CFW_FLAG_MASTER_ARMED | CFW_FLAG_BATTERY_DEFAULT,
            0,
        ), // b26=0
        (CFW_BOOT_MAGIC, CFW_FLAG_MASTER_ARMED | CFW_FLAG_WIFI_T2, 0), // b27 alone
        (CFW_BOOT_MAGIC, CFW_WF_T2_ARM_MASK, CFW_FLAG_MASTER_ARMED), // fault.b31
        (CFW_BOOT_MAGIC, CFW_WF_T2_ARM_MASK, CFW_FLAG_WIFI_T1), // fault.b26
    ] {
        emu.set_killsw(magic, flags, fault);
        for (id, args, exp_tgt, exp_rv) in [
            (
                "WF-RT-T1-01",
                [asm_obj, 0, 0, 0],
                STOCK_VA_ASM_CAN_ENTER_SLEEP,
                1,
            ),
            (
                "WF-RT-T1-02",
                [asm_obj, 0, 0, 0],
                STOCK_VA_ASM_IS_APO_ALLOWED,
                1,
            ),
            (
                "WF-RT-T1-03",
                [asm_obj, 0, 0, 0],
                STOCK_VA_ASM_CAN_ENTER_APO,
                1,
            ),
            (
                "WF-RT-T2-01",
                [0x111, 0x222, 0x333, WF_IPC_TIMEOUT_STOCK_MS],
                STOCK_VA_EVFLAG_WAIT,
                0x42,
            ),
        ] {
            let h = hunk_by_id(id).unwrap();
            let (rv, calls) = call_wifi_hook(emu, id, args, env_on);
            assert_eq!(rv, exp_rv, "{id} off ({magic:#x},{flags:#x},{fault:#x})");
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].va, exp_tgt);
            assert_eq!(calls[0].args[0], args[0]);
            if id == "WF-RT-T2-01" {
                assert_eq!(calls[0].args, args);
            }
            assert_eq!(calls[0].sp, STACK_TOP);
            assert_eq!(calls[0].lr, h.va + 4);
            let st = emu.trace.borrow();
            assert_eq!(st.wifi_state_reads, 0, "{id} read GR4_WIFI_STATE while OFF");
            assert!(
                st.writes.is_empty(),
                "{id} wrote memory while OFF: {:?}",
                st.writes
            );
        }
    }

    // 2. G4WF bad magic or flags == 0: still 0 non-stack writes, exact stock tail-call.
    emu.set_killsw(CFW_BOOT_MAGIC, CFW_WF_T2_ARM_MASK, 0);
    for (wf_magic, wf_flags) in [
        (0, WF_F_T1_T2_MASK),
        (0xdead_beef, WF_F_T1_T2_MASK),
        (GR4_WIFI_STATE_MAGIC, 0),
    ] {
        let mut ws = Gr4WifiState::armed_default(wf_flags);
        ws.magic = wf_magic;
        emu.set_wifi_state(ws);
        for (id, args, exp_rv) in [
            ("WF-RT-T1-01", [asm_obj, 0, 0, 0], 1),
            ("WF-RT-T1-02", [asm_obj, 0, 0, 0], 1),
            ("WF-RT-T1-03", [asm_obj, 0, 0, 0], 1),
            ("WF-RT-T2-01", [1, 2, 3, 10_000], 0x42),
        ] {
            let (rv, calls) = call_wifi_hook(emu, id, args, env_on);
            assert_eq!(rv, exp_rv);
            assert_eq!(calls.len(), 1);
            if id == "WF-RT-T2-01" {
                assert_eq!(calls[0].args, args);
            }
            assert!(emu.trace.borrow().writes.is_empty());
        }
    }

    // 3. T1-only (0x8400_0000) and fault.b27=1: T2 bypassed with 0 G4WF reads, T1 still active.
    for (flags, fault) in [
        (CFW_WF_T1_ARM_MASK, 0),
        (CFW_WF_T2_ARM_MASK, CFW_FLAG_WIFI_T2),
    ] {
        emu.set_killsw(CFW_BOOT_MAGIC, flags, fault);
        emu.set_wifi_state(Gr4WifiState::armed_default(WF_F_T1_T2_MASK));
        let (rv, calls) = call_wifi_hook(emu, "WF-RT-T2-01", [1, 2, 3, 10_000], env_on);
        assert_eq!(rv, 0x42);
        assert_eq!(calls[0].args, [1, 2, 3, 10_000]);
        assert_eq!(emu.trace.borrow().wifi_state_reads, 0);
        let (rv_t1, calls_t1) = call_wifi_hook(emu, "WF-RT-T1-01", [asm_obj, 0, 0, 0], env_on);
        assert_eq!(rv_t1, 0);
        assert!(calls_t1.is_empty());
    }

    // 4. WF-RT-T1-01 & WF-RT-T1-03: 0->1 handoff grace defaults & clamps [10, 180].
    emu.set_killsw(CFW_BOOT_MAGIC, CFW_WF_T2_ARM_MASK, 0);
    for id in ["WF-RT-T1-01", "WF-RT-T1-03"] {
        for (cfg_s, exp_s) in [
            (0u32, 60u32),
            (1, 10),
            (9, 10),
            (10, 10),
            (180, 180),
            (999, 180),
            (u32::MAX, 180),
        ] {
            let mut ws = Gr4WifiState::armed_default(WF_F_T1_MASK);
            ws.handoff_grace_s = cfg_s;
            emu.set_wifi_state(ws);
            emu.w32(STOCK_HTCOMM_GUARD_VA, 1);
            emu.w8(STOCK_HTCOMM_RAW_WLAN_VA, 1);
            for tick in 1..=exp_s {
                let (rv, calls) = call_wifi_hook(emu, id, [asm_obj, 0, 0, 0], StubEnv::default());
                assert_eq!(rv, 0, "{id} cfg={cfg_s} tick={tick}");
                assert!(calls.is_empty());
                // Strictly single-writer: A7RTOS writes only +0x14 and +0x18.
                for w in &emu.trace.borrow().writes {
                    assert!(
                        w.addr == GR4_WIFI_STATE_VA + 0x14 || w.addr == GR4_WIFI_STATE_VA + 0x18,
                        "unexpected write {w:?}"
                    );
                }
            }
            for extra in 0..4 {
                let (rv, calls) = call_wifi_hook(emu, id, [asm_obj, 0, 0, 0], StubEnv::default());
                assert_eq!(rv, 1, "{id} cfg={cfg_s} expired+{extra}");
                assert_eq!(calls.len(), 1);
            }
            let after = emu.get_wifi_state();
            assert_eq!(after.rtos_inhibit_cnt, exp_s);
            assert_eq!(after.prev_raw(), 1);
            assert_eq!(after.grace_rem_s(), 0);
        }
    }

    // 5. 2->1 reconnect grace defaults & clamps [5, 120].
    for (cfg_s, exp_s) in [(0u32, 30u32), (1, 5), (5, 5), (120, 120), (500, 120)] {
        let mut ws = Gr4WifiState::armed_default(WF_F_T1_MASK);
        ws.reconnect_grace_s = cfg_s;
        ws.rtos_grace = 2 << 16;
        emu.set_wifi_state(ws);
        emu.w32(STOCK_HTCOMM_GUARD_VA, 1);
        emu.w8(STOCK_HTCOMM_RAW_WLAN_VA, 1);
        for tick in 1..=exp_s {
            let (rv, _) =
                call_wifi_hook(emu, "WF-RT-T1-03", [asm_obj, 0, 0, 0], StubEnv::default());
            assert_eq!(rv, 0, "reconn cfg={cfg_s} tick={tick}");
        }
        for _ in 0..3 {
            let (rv, _) =
                call_wifi_hook(emu, "WF-RT-T1-03", [asm_obj, 0, 0, 0], StubEnv::default());
            assert_eq!(rv, 1);
        }
    }

    // 6. Uninitialized HTCommState guard (bit 0 == 0) + stuck lx_state.b0 = 1 + wrap + re-arm.
    emu.set_wifi_state(Gr4WifiState::armed_default(WF_F_T1_MASK));
    emu.w32(STOCK_HTCOMM_GUARD_VA, 0x0000_0002); // bit 0 clear
    emu.w8(STOCK_HTCOMM_RAW_WLAN_VA, 1); // garbage ignored
    let (rv, calls) = call_wifi_hook(emu, "WF-RT-T1-01", [asm_obj, 0, 0, 0], StubEnv::default());
    assert_eq!(rv, 1);
    assert_eq!(calls.len(), 1);
    assert_eq!(emu.trace.borrow().htcomm_raw_reads, 0);
    assert!(emu.trace.borrow().writes.is_empty());

    let mut stuck = Gr4WifiState::armed_default(WF_F_T1_MASK);
    stuck.lx_state = WF_LX_AP_STARTING;
    stuck.rtos_inhibit_cnt = u32::MAX;
    emu.set_wifi_state(stuck);
    for _ in 0..60 {
        let (rv, _) = call_wifi_hook(emu, "WF-RT-T1-01", [asm_obj, 0, 0, 0], StubEnv::default());
        assert_eq!(rv, 0);
    }
    assert_eq!(emu.get_wifi_state().rtos_inhibit_cnt, 59); // wrapped past u32::MAX -> 0..59
    for _ in 0..5 {
        let (rv, _) = call_wifi_hook(emu, "WF-RT-T1-01", [asm_obj, 0, 0, 0], StubEnv::default());
        assert_eq!(rv, 1);
    }
    // Clear lx_state -> 0 resets rtos_grace, then 1 re-arms fresh 60 ticks.
    emu.w32(GR4_WIFI_STATE_VA + 0x10, 0);
    let (rv, _) = call_wifi_hook(emu, "WF-RT-T1-01", [asm_obj, 0, 0, 0], StubEnv::default());
    assert_eq!(rv, 1);
    assert_eq!(emu.get_wifi_state().rtos_grace, 0);
    emu.w32(GR4_WIFI_STATE_VA + 0x10, WF_LX_AP_STARTING);
    let (rv, _) = call_wifi_hook(emu, "WF-RT-T1-01", [asm_obj, 0, 0, 0], StubEnv::default());
    assert_eq!(rv, 0);
    assert_eq!(emu.get_wifi_state().grace_rem_s(), 60);

    // raw == 2 latches prev_raw=2 and delegates to stock.
    emu.w32(STOCK_HTCOMM_GUARD_VA, 1);
    emu.w8(STOCK_HTCOMM_RAW_WLAN_VA, 2);
    let (rv, calls) = call_wifi_hook(emu, "WF-RT-T1-01", [asm_obj, 0, 0, 0], StubEnv::default());
    assert_eq!(rv, 1);
    assert_eq!(calls.len(), 1);
    assert_eq!(emu.get_wifi_state().rtos_grace, 2 << 16);

    // 7. WF-RT-T1-02 (wf_is_apo_allowed).
    for wlan in [0u32, 1, 4] {
        for stock_ret in [0u32, 1] {
            emu.set_wifi_state(Gr4WifiState::armed_default(WF_F_T1_MASK));
            emu.w64(asm_obj + 0x20, 55);
            let env = StubEnv {
                is_apo: stock_ret,
                wlan_state: wlan,
                now_ms: 777,
                ..StubEnv::default()
            };
            let (rv, _) = call_wifi_hook(emu, "WF-RT-T1-02", [asm_obj, 0, 0, 0], env);
            assert_eq!(rv, stock_ret);
            assert_eq!(emu.r64(asm_obj + 0x20), 55);
            assert_eq!(emu.get_wifi_state().rtos_grace, 0);
        }
    }
    for wlan in [2u32, 3] {
        // stock_ret == 0 + HANDOFF_GRACE: latches prev_raw=2 and refreshes idle_ts.
        emu.set_wifi_state(Gr4WifiState::armed_default(WF_F_T1_MASK));
        emu.w64(asm_obj + 0x20, 55);
        let (rv, _) = call_wifi_hook(
            emu,
            "WF-RT-T1-02",
            [asm_obj, 0, 0, 0],
            StubEnv {
                is_apo: 0,
                wlan_state: wlan,
                now_ms: 888,
                ..StubEnv::default()
            },
        );
        assert_eq!(rv, 0);
        assert_eq!(emu.r64(asm_obj + 0x20), 888);
        assert_eq!(emu.get_wifi_state().prev_raw(), 2);
        assert_eq!(emu.get_wifi_state().rtos_inhibit_cnt, 0);

        // stock_ret == 1 (unique_apo) + both flags: overrides to 0, refreshes idle_ts, bumps cnt.
        emu.set_wifi_state(Gr4WifiState::armed_default(WF_F_T1_MASK));
        emu.w64(asm_obj + 0x20, 55);
        let (rv, _) = call_wifi_hook(
            emu,
            "WF-RT-T1-02",
            [asm_obj, 0, 0, 0],
            StubEnv {
                is_apo: 1,
                wlan_state: wlan,
                now_ms: 999,
                ..StubEnv::default()
            },
        );
        assert_eq!(rv, 0);
        assert_eq!(emu.r64(asm_obj + 0x20), 999);
        assert_eq!(emu.get_wifi_state().prev_raw(), 2);
        assert_eq!(emu.get_wifi_state().rtos_inhibit_cnt, 1);

        // stock_ret == 1 + HANDOFF_GRACE only: latches prev_raw=2, keeps stock 1 & old idle_ts.
        emu.set_wifi_state(Gr4WifiState::armed_default(WF_F_HANDOFF_GRACE));
        emu.w64(asm_obj + 0x20, 55);
        let (rv, _) = call_wifi_hook(
            emu,
            "WF-RT-T1-02",
            [asm_obj, 0, 0, 0],
            StubEnv {
                is_apo: 1,
                wlan_state: wlan,
                now_ms: 999,
                ..StubEnv::default()
            },
        );
        assert_eq!(rv, 1);
        assert_eq!(emu.r64(asm_obj + 0x20), 55);
        assert_eq!(emu.get_wifi_state().prev_raw(), 2);

        // stock_ret == 1 + UNIQUE_APO_GUARD only: overrides to 0 without latching prev_raw.
        emu.set_wifi_state(Gr4WifiState::armed_default(WF_F_UNIQUE_APO_GUARD));
        emu.w64(asm_obj + 0x20, 55);
        let (rv, _) = call_wifi_hook(
            emu,
            "WF-RT-T1-02",
            [asm_obj, 0, 0, 0],
            StubEnv {
                is_apo: 1,
                wlan_state: wlan,
                now_ms: 1111,
                ..StubEnv::default()
            },
        );
        assert_eq!(rv, 0);
        assert_eq!(emu.r64(asm_obj + 0x20), 1111);
        assert_eq!(emu.get_wifi_state().prev_raw(), 0);
        assert_eq!(emu.get_wifi_state().rtos_inhibit_cnt, 1);
    }

    // 8. WF-RT-T2-01 (wf_ipc_wait_resp).
    emu.set_wifi_state(Gr4WifiState::armed_default(WF_F_T1_T2_MASK));
    for (t_in, t_exp) in [
        (0u32, 0u32),
        (1_000, 1_000),
        (9_999, 9_999),
        (WF_IPC_TIMEOUT_STOCK_MS, WF_IPC_TIMEOUT_EXT_MS),
        (10_001, 10_001),
        (15_000, 15_000),
        (u32::MAX, u32::MAX),
    ] {
        let (rv, calls) = call_wifi_hook(
            emu,
            "WF-RT-T2-01",
            [0x111, 0x222, 0x333, t_in],
            StubEnv::default(),
        );
        assert_eq!(rv, 0x42);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].va, STOCK_VA_EVFLAG_WAIT);
        assert_eq!(calls[0].args, [0x111, 0x222, 0x333, t_exp]);
    }
    emu.set_wifi_state(Gr4WifiState::armed_default(
        WF_F_T1_T2_MASK & !WF_F_IPC_TIMEOUT_15S,
    ));
    let (_, calls) = call_wifi_hook(
        emu,
        "WF-RT-T2-01",
        [0x111, 0x222, 0x333, 10_000],
        StubEnv::default(),
    );
    assert_eq!(calls[0].args[3], 10_000);
}

fn run_boot_gate(
    emu: &mut Emu<'_>,
    file: Option<&[u8]>,
    boot_mode: u8,
    menu_power: bool,
    real_rtos: bool,
) {
    let boot_util = OBJ_BASE + 0x1000;
    let sysctrl = OBJ_BASE + 0x1200;
    let sd_status = OBJ_BASE + 0x1400;
    let storage_mgr = OBJ_BASE + 0x1600;
    let resource = OBJ_BASE + 0x1800;
    let fs_obj = OBJ_BASE + 0x1a00;
    let fake_vtbl = OBJ_BASE + 0x1c00;
    let fake_handle = OBJ_BASE + 0x1e00;

    // Poison kill-switch, RW, and IPC (including GR4_WIFI_STATE 0x50ac_1040..0x50ac_1060).
    emu.w32(CFW_KILLSW_MAGIC_VA, CFW_BOOT_MAGIC);
    emu.w32(CFW_KILLSW_FLAGS_VA, 0xffff_ffff);
    emu.w32(CFW_KILLSW_FAULT_VA, 0xaaaa_5555);
    emu.write_bytes(
        GR4_RW_WIPE_START_VA,
        &vec![0xa5; (GR4_RW_WIPE_END_VA - GR4_RW_WIPE_START_VA) as usize],
    );
    emu.write_bytes(
        GR4_IPC_WIPE_START_VA,
        &vec![0x5a; (GR4_IPC_WIPE_END_VA - GR4_IPC_WIPE_START_VA) as usize],
    );
    emu.w32(GR4_IPC_WIPE_END_VA, 0xcafe_0004);

    // Seed stock SystemConfig* pointer @ 0x553a_2558 with GR IV model ID 0x027c (F4).
    let sysconfig_obj = OBJ_BASE + 0x1f00;
    emu.w32(0x553a_2558, sysconfig_obj);
    emu.w32(sysconfig_obj, 0);
    emu.w32(sysconfig_obj + 4, 0x027c);

    emu.w32(STOCK_BOOT_REASON_VA, 0);
    emu.w32(
        STOCK_MENU_POWER_FLAG_VA,
        if menu_power {
            STOCK_MENU_POWER_FLAG_MAGIC
        } else {
            0
        },
    );

    emu.write_bytes(boot_util, &[0u8; 0x100]);
    emu.w8(boot_util + 0x78, boot_mode);
    emu.w8(boot_util + 0x7a, 0);
    emu.w32(boot_util + 0x18, sysctrl);
    emu.w32(sysctrl + 0xbc, sd_status);
    emu.w8(sd_status + 0x14, 1);
    emu.w32(boot_util + 0x1c, storage_mgr);
    emu.w32(boot_util + 0x3c, resource);
    emu.w32(resource + 0x38, fs_obj);
    if !real_rtos {
        emu.write_bytes(fake_vtbl, &[0u8; 0x80]);
        emu.w32(fake_vtbl + 0x20, STOCK_VA_FS_OPEN);
        emu.w32(fake_vtbl + 0x24, STOCK_VA_FS_CLOSE);
        emu.w32(fake_vtbl + 0x28, STOCK_VA_FS_READ);
        emu.w32(fake_vtbl + 0x54, STOCK_VA_FS_GET_FILE_INFO);
        emu.w32(fs_obj, fake_vtbl);
    } else {
        emu.w32(fs_obj, STOCK_VA_FILESYSTEM_VTBL);
    }

    emu.clear_bps();
    emu.reset_trace();
    emu.trace.borrow_mut().record_writes = false;
    if !real_rtos {
        for va in [
            STOCK_VA_IS_MENU_POWER,
            STOCK_VA_GET_BOOT_REASON,
            STOCK_VA_IS_SD_PRESENT,
            STOCK_VA_WAIT_SD_MOUNT,
        ] {
            emu.set_bp(va);
        }
    } else {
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
    emu.set_reg(RegisterARM::R0, boot_util);
    emu.set_reg(RegisterARM::SP, STACK_TOP);
    emu.set_reg(RegisterARM::LR, RETURN_VA);
    let start_va = if real_rtos {
        emu.set_reg(RegisterARM::R4, boot_util);
        STOCK_VA_BOOT_GATE_CALLER - 4
    } else {
        GR4_BOOT_GATE_HUNK.va
    };

    emu.run_until(start_va, STOCK_VA_BOOT_GATE_CONT, 120_000, |e, bp| {
        match bp {
            STOCK_VA_IS_MENU_POWER => e.set_reg(RegisterARM::R0, u32::from(menu_power)),
            STOCK_VA_GET_BOOT_REASON => e.set_reg(RegisterARM::R0, 0),
            STOCK_VA_IS_SD_PRESENT | STOCK_VA_WAIT_SD_MOUNT | STOCK_VA_STORAGE_WAIT_MOUNT => {
                e.set_reg(RegisterARM::R0, 1);
            }
            STOCK_VA_FS_GET_FILE_INFO => {
                assert_eq!(
                    e.read_cstr(e.reg(RegisterARM::R1), 32),
                    ENABLE_CFG_CAMERA_PATH
                );
                let info = e.reg(RegisterARM::R2);
                assert_eq!(e.r32(info), STOCK_VA_FILE_INFO_VTBL);
                if let Some(data) = file {
                    e.w8(info + 0x11, 0);
                    e.w32(info + 0x18, data.len() as u32);
                    e.w32(info + 0x1c, 0);
                    e.set_reg(RegisterARM::R0, 1);
                } else {
                    e.set_reg(RegisterARM::R0, 0);
                }
            }
            STOCK_VA_FS_OPEN => {
                assert_eq!(e.reg(RegisterARM::R2), FS_OPEN_MODE_RDONLY);
                let hptr = e.reg(RegisterARM::R3);
                e.w32(hptr, fake_handle);
                e.set_reg(RegisterARM::R0, 1);
            }
            STOCK_VA_FS_READ => {
                let data = file.expect("file");
                let buf = e.reg(RegisterARM::R2);
                assert!(
                    (STACK_BASE..STACK_TOP).contains(&buf),
                    "R1: read buffer must live on bounded stack frame, got {buf:#010x}"
                );
                assert!(data.len() <= ENABLE_CFG_MAX_BYTES);
                e.write_bytes(buf, data);
                e.set_reg(RegisterARM::R0, 1);
            }
            STOCK_VA_FS_CLOSE => e.set_reg(RegisterARM::R0, 1),
            _ => unreachable!(),
        }
        Some(e.reg(RegisterARM::LR))
    });

    // When armed, GR4_WIFI_STATE is wiped to zero; when disarmed, R1/GR4-05 leaves
    // stock DRAM untouched (0x5a sentinel preserved). Adjacent guard always preserved.
    if emu.r32(CFW_KILLSW_FLAGS_VA) != 0 {
        assert_eq!(
            emu.read_bytes(GR4_WIFI_STATE_VA, GR4_WIFI_STATE_LEN),
            vec![0u8; GR4_WIFI_STATE_LEN]
        );
    } else {
        assert_eq!(
            emu.read_bytes(GR4_WIFI_STATE_VA, GR4_WIFI_STATE_LEN),
            vec![0x5au8; GR4_WIFI_STATE_LEN]
        );
    }
    assert_eq!(emu.r32(GR4_IPC_WIPE_END_VA), 0xcafe_0004);
}

fn verify_boot_gate_wifi_cases(emu: &mut Emu<'_>, real_rtos: bool) {
    for (en, bt, wifi_opt) in [
        (true, false, None),
        (true, false, Some(false)),
        (true, false, Some(true)),
        (true, true, Some(false)),
        (true, true, Some(true)),
        (false, true, Some(true)),
    ] {
        let cfg = EnableConfig {
            enable: en,
            af: false,
            instant_ui: false,
            battery: bt,
            wifi: wifi_opt.unwrap_or(false),
        };
        let raw = encode_enable_cfg_with_wifi(en, false, false, bt, wifi_opt);
        if wifi_opt.is_some() {
            assert_eq!(raw, cfw::encode_enable_cfg(&cfg));
        }
        run_boot_gate(emu, Some(raw.as_bytes()), 0, false, real_rtos);
        let got_rtos = RtosKillSwitchSlot {
            boot_magic: emu.r32(CFW_KILLSW_MAGIC_VA),
            enable_flags: emu.r32(CFW_KILLSW_FLAGS_VA),
            fault_latch: emu.r32(CFW_KILLSW_FAULT_VA),
        };
        let got_ipc = LinuxIpcSlot {
            magic: emu.r32(GR4_LINUX_IPC_VA),
            enable_flags: emu.r32(GR4_LINUX_IPC_FLAGS_VA),
        };
        if cfg.to_rtos_slot().boot_magic == CFW_BOOT_MAGIC {
            assert_eq!(got_rtos, cfg.to_rtos_slot());
        } else {
            let want_diag = if !en {
                BG_DIAG_ENABLE_ZERO
            } else {
                BG_DIAG_NO_PILLAR
            };
            assert_eq!(got_rtos.boot_magic, cfw_diag_magic(want_diag));
            assert_eq!(got_rtos.enable_flags, 0);
            assert_eq!(got_rtos.fault_latch, 0);
        }
        assert_eq!(got_ipc, cfg.to_linux_ipc_slot());
        assert_eq!(got_rtos.decode_effective(), cfg.effective());
        assert_eq!(got_ipc.decode_effective(false), cfg.effective());
    }

    // Recovery boot_mode=6, MENU+Power, duplicate wifi=, and wifi=2 all fail closed.
    let valid_wifi = encode_enable_cfg_with_wifi(true, true, true, true, Some(true));
    for (mode, menu) in [(6u8, false), (10, false), (0, true)] {
        run_boot_gate(emu, Some(valid_wifi.as_bytes()), mode, menu, real_rtos);
        assert_eq!(
            emu.r32(CFW_KILLSW_MAGIC_VA),
            cfw_diag_magic(BG_DIAG_NON_NORMAL_MODE)
        );
        assert_eq!(emu.r32(CFW_KILLSW_FLAGS_VA), 0);
        assert_eq!(emu.r32(GR4_LINUX_IPC_VA), 0);
    }
    for bad in [
        "schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=0\ninstant_ui=0\nbattery=0\nwifi=1\nwifi=1\n",
        "schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=0\ninstant_ui=0\nbattery=0\nwifi=2\n",
    ] {
        let signed = format!("{bad}crc32={:08x}\n", crc32fast::hash(bad.as_bytes()));
        run_boot_gate(emu, Some(signed.as_bytes()), 0, false, real_rtos);
        assert_eq!(
            emu.r32(CFW_KILLSW_MAGIC_VA),
            cfw_diag_magic(BG_DIAG_CRC_FAIL)
        );
        assert_eq!(emu.r32(GR4_LINUX_IPC_VA), 0);
    }
}

fn overlaps(a0: u32, a1: u32, b0: u32, b1: u32) -> bool {
    a0 < b1 && b0 < a1
}

fn build_combined_rtos_patchset() -> PatchSet {
    let mut rtos_hunks = Vec::with_capacity(40);
    rtos_hunks.push(RtosHunk {
        name: GR4_BOOT_GATE_HUNK.id.to_owned(),
        pillar: PatchPillar::Core,
        va: GR4_BOOT_GATE_HUNK.va,
        expected_stock: GR4_BOOT_GATE_HUNK.expected_stock.to_vec(),
        replacement: GR4_BOOT_GATE_HUNK.replacement.to_vec(),
    });
    for h in &GR4_UI_HUNKS {
        rtos_hunks.push(RtosHunk {
            name: h.id.to_owned(),
            pillar: PatchPillar::InstantUi,
            va: h.va,
            expected_stock: h.expected_stock.to_vec(),
            replacement: h.replacement.to_vec(),
        });
    }
    for h in &GR4_BATT_HUNKS {
        rtos_hunks.push(RtosHunk {
            name: h.id.to_owned(),
            pillar: PatchPillar::Battery,
            va: h.va,
            expected_stock: h.expected_stock.to_vec(),
            replacement: h.replacement.to_vec(),
        });
    }
    for h in &GR4_WIFI_HUNKS {
        rtos_hunks.push(RtosHunk {
            name: h.id.to_owned(),
            pillar: PatchPillar::Core,
            va: h.va,
            expected_stock: h.expected_stock.to_vec(),
            replacement: h.replacement.to_vec(),
        });
    }
    rtos_hunks.sort_by_key(|h| h.va);
    PatchSet {
        rtos_hunks,
        rtos_caves: vec![
            RtosCaveBlob {
                name: "boot_gate".to_owned(),
                va: GR4_BOOT_GATE_RO_EXT_VA,
                bytes: GR4_BOOT_GATE_CAVE_BYTES.to_vec(),
            },
            RtosCaveBlob {
                name: "instant_ui".to_owned(),
                va: GR4_UI_CAVE_VA,
                bytes: GR4_UI_CAVE_BYTES.to_vec(),
            },
            RtosCaveBlob {
                name: "battery".to_owned(),
                va: GR4_BATT_RO_EXT_VA,
                bytes: GR4_BATT_CAVE_BYTES.to_vec(),
            },
            RtosCaveBlob {
                name: "wifi".to_owned(),
                va: GR4_WIFI_RO_EXT_VA,
                bytes: GR4_WIFI_CAVE_BYTES.to_vec(),
            },
        ],
        initfs_overlays: vec![
            InitfsOverlay::AddFile {
                path: WIFI_HELPER_PATH.to_owned(),
                content: GR4_WIFI_LIB_SH.as_bytes().to_vec(),
                mode: 0o755,
                create_parent_dirs: false,
            },
            InitfsOverlay::AddFile {
                path: WIFI_SOCK_SHIM_PATH.to_owned(),
                content: LIBGR4_WIFI_SOCK_BYTES.to_vec(),
                mode: 0o755,
                create_parent_dirs: true,
            },
        ],
        ..PatchSet::default()
    }
}

#[test]
fn synthetic_wifi_abi_fences_and_zero_overlap() {
    assert_eq!(cfw::CFW_BOOT_MAGIC, CFW_BOOT_MAGIC);
    assert_eq!(cfw::CFW_FLAG_BATT_MASK, 0x0300_0000);
    assert_eq!(cfw::CFW_FLAG_WIFI_T1, CFW_FLAG_WIFI_T1);
    assert_eq!(cfw::CFW_FLAG_WIFI_T2, CFW_FLAG_WIFI_T2);
    assert_eq!(cfw::CFW_FLAG_WIFI_DEFAULT, CFW_FLAG_WIFI_DEFAULT);
    assert_eq!(cfw::CFW_FLAG_WIFI_MASK, CFW_FLAG_WIFI_MASK);
    assert_eq!(RTOS_RO_EXT_BUDGET_END_VA, GR4_WIFI_RO_EXT_END_VA);
    assert_eq!(cfw::LINUX_IPC_MAGIC, GR4_LINUX_IPC_MAGIC);
    assert_eq!(cfw::LINUX_IPC_MAGIC_VA, GR4_LINUX_IPC_VA);
    assert_eq!(cfw::LINUX_IPC_FLAGS_VA, GR4_LINUX_IPC_FLAGS_VA);

    assert_eq!(FORBIDDEN_RTOS_VA_RANGES.len(), 68);
    let mut siblings = Vec::with_capacity(57);
    siblings.extend_from_slice(&SIBLING_AF_HOOK_VAS);
    siblings.extend(GR4_UI_HUNKS.iter().map(|h| h.va));
    siblings.extend(GR4_BATT_HUNKS.iter().map(|h| h.va));
    siblings.push(GR4_BOOT_GATE_HUNK.va);
    assert_eq!(siblings.len(), 57);
    assert_eq!(siblings.iter().copied().collect::<BTreeSet<_>>().len(), 57);

    let mut wifi_ranges: Vec<(&str, u32, u32)> = GR4_WIFI_HUNKS
        .iter()
        .map(|h| (h.id, h.va, h.va + 4))
        .collect();
    wifi_ranges.push(("WIFI_RO_EXT", GR4_WIFI_RO_EXT_VA, GR4_WIFI_RO_EXT_END_VA));
    wifi_ranges.push(("GR4_WIFI_STATE", GR4_WIFI_STATE_VA, GR4_WIFI_STATE_END_VA));

    let sibling_regions = [
        ("BOOT_GATE_RO_EXT", 0x5440_f000, 0x5441_0000),
        ("AF_RO_EXT", 0x5441_0000, 0x5444_0000),
        ("UI_RO_EXT", 0x5444_0000, 0x5445_0000),
        ("BATT_RO_EXT", 0x5445_0000, 0x5446_0000),
        ("AF_IPC", 0x50ac_0000, 0x50ac_1000),
        ("G4LX_IPC", 0x50ac_1000, 0x50ac_1010),
        ("GR4_BATT_STATE", 0x50ac_1020, 0x50ac_1040),
        ("AF_UI_RW", 0x58fe_0000, 0x58fe_3000),
        ("CFW_KILLSW", 0x5505_84f4, 0x5505_8500),
        ("LINUX_RAM_0", 0x4000_0000, 0x4300_0000),
        ("LINUX_SLRAM0", 0x4300_0000, 0x44f0_0000),
        ("LINUX_RAM_1", 0x44f0_0000, 0x4bf0_0000),
        (
            "SetSd33_Wifi_BlePower",
            GR4_WIFI_FENCED_POWER_RAIL_VA.0,
            GR4_WIFI_FENCED_POWER_RAIL_VA.1,
        ),
    ];

    for &(wn, w0, w1) in &wifi_ranges {
        for f in FORBIDDEN_RTOS_VA_RANGES {
            assert!(
                !overlaps(w0, w1, f.start_va, f.end_va),
                "{wn} overlaps FORBIDDEN {}",
                f.name
            );
        }
        assert_eq!(find_batt_fence_overlap(w0, w1), None, "{wn} vs batt fence");
        for &sv in &siblings {
            assert!(
                !overlaps(w0, w1, sv, sv + 4),
                "{wn} overlaps sibling {sv:#x}"
            );
        }
        for &(sn, s0, s1) in &sibling_regions {
            assert!(!overlaps(w0, w1, s0, s1), "{wn} overlaps {sn}");
        }
    }

    assert_eq!(GR4_WIFI_FENCED_FIRMWARE_FILES.len(), 25);
    for p in GR4_WIFI_TOUCHED_INITFS_PATHS {
        assert!(!is_fenced_firmware_path(p));
    }

    let layout = build_combined_rtos_patchset()
        .validate()
        .expect("combined patchset validates");
    assert_eq!(layout.target_rtos_len, 0x0146_0400); // 0x5446_02a4 rounded up to 512 B
    assert!(layout.target_rtos_len <= (RTOS_RO_EXT_BUDGET_END_VA - GR4_V121_RTOS_BASE_VA) as usize);

    // 1:1 parity across all 48 ENABLE.CFG subsets between gr-fw and gr4_boot_gate.
    for bits in 0u8..16 {
        let (en, af, ui_b, bt) = (
            (bits & 1) != 0,
            (bits & 2) != 0,
            (bits & 4) != 0,
            (bits & 8) != 0,
        );
        for wifi_opt in [None, Some(false), Some(true)] {
            let text = encode_enable_cfg_with_wifi(en, af, ui_b, bt, wifi_opt);
            let parsed = cfw::parse_enable_cfg_strict(text.as_bytes()).expect("strict parse");
            assert_eq!(
                parsed,
                EnableConfig {
                    enable: en,
                    af,
                    instant_ui: ui_b,
                    battery: bt,
                    wifi: wifi_opt.unwrap_or(false),
                }
            );
            let gate_flags = cfw_enable_flags_from_mask(parse_enable_cfg_mask(text.as_bytes()));
            assert_eq!(parsed.to_rtos_slot().enable_flags, gate_flags);
            assert_eq!(parsed.to_linux_ipc_slot().enable_flags, gate_flags);
        }
    }
}

#[test]
fn synthetic_wifi_cave_all_4_hooks_off_and_on() {
    let mut emu = Emu::new(None);
    emu.write_bytes(GR4_RECOVERY_VENEERS_VA, &GR4_RECOVERY_VENEERS_BYTES);
    for h in &GR4_WIFI_HUNKS {
        emu.write_bytes(h.va, &h.replacement);
        emu.w32(h.va + 4, ARM_NOP);
        emu.w32(h.stock_target_va, ARM_NOP);
    }
    for va in [
        STOCK_VA_GET_SYS_DATA_MGR,
        STOCK_VA_GET_WLAN_STATE,
        STOCK_VA_GET_TICK,
    ] {
        emu.w32(va, ARM_NOP);
    }
    verify_all_4_hooks_matrix(&mut emu);

    // AP=6 RO enforcement: str r1, [r0] into WIFI_RO_EXT must fault.
    emu.w32(PROBE_VA, 0xe580_1000);
    emu.set_reg(RegisterARM::R0, GR4_WIFI_RO_EXT_VA);
    emu.set_reg(RegisterARM::R1, 0);
    assert!(emu
        .uc
        .emu_start(u64::from(PROBE_VA), u64::from(PROBE_VA + 4), 0, 4)
        .is_err());

    // IMAGE1 unmapped enforcement: ldr r1, [r0] from 0x5d8a_0000 must fault.
    emu.w32(PROBE_VA + 8, 0xe590_1000);
    emu.set_reg(RegisterARM::R0, 0x5d8a_0000);
    assert!(emu
        .uc
        .emu_start(u64::from(PROBE_VA + 8), u64::from(PROBE_VA + 12), 0, 4)
        .is_err());
}

#[test]
fn synthetic_boot_gate_wifi_arming_and_thumb2_webapid() {
    let mut emu = Emu::new(None);
    emu.write_bytes(GR4_BOOT_GATE_HUNK.va, &GR4_BOOT_GATE_HUNK.replacement);
    for va in [
        STOCK_VA_BOOT_GATE_CONT,
        STOCK_VA_IS_MENU_POWER,
        STOCK_VA_GET_BOOT_REASON,
        STOCK_VA_IS_SD_PRESENT,
        STOCK_VA_WAIT_SD_MOUNT,
        STOCK_VA_FS_GET_FILE_INFO,
        STOCK_VA_FS_OPEN,
        STOCK_VA_FS_READ,
        STOCK_VA_FS_CLOSE,
    ] {
        emu.w32(va, ARM_NOP);
    }
    verify_boot_gate_wifi_cases(&mut emu, false);

    // Thumb-2 execution of WF-LX-T2-01 (movs r3, #5/#15; str r3, [sp, #0x48]).
    let site = &WEBAPID_KEEPALIVE_SITES[0];
    for (insn, exp) in [(site.expected_stock, 5u32), (site.replacement, 15u32)] {
        let mut uc = Unicorn::new(Arch::ARM, Mode::THUMB | Mode::LITTLE_ENDIAN).expect("thumb");
        uc.ctl_set_cpu_model(ArmCpuModel::CORTEX_A7 as i32)
            .expect("a7");
        uc.mem_map(0x10000, 0x1000, Prot::READ | Prot::EXEC)
            .expect("rx");
        uc.mem_map(0x20000, 0x1000, Prot::READ | Prot::WRITE)
            .expect("rw");
        let code = [insn[0], insn[1], 0x12, 0x93, 0x00, 0xbf]; // movs; str r3,[sp,#0x48]; nop
        uc.mem_write(0x10000, &code).expect("write");
        uc.reg_write(RegisterARM::SP, 0x20800).expect("sp");
        uc.emu_start(0x10001, 0x10004, 0, 8).expect("run thumb");
        assert_eq!(uc.reg_read(RegisterARM::R3).unwrap() as u32, exp);
        let mut out = [0u8; 4];
        uc.mem_read(0x20848, &mut out).expect("read sp+0x48");
        assert_eq!(u32::from_le_bytes(out), exp);
    }
}

// --- Sandboxed POSIX shell (dash + busybox ash) harness ---

#[derive(Clone, Copy)]
struct ShellSpec {
    name: &'static str,
    prog: &'static str,
    args: &'static [&'static str],
}

fn require_fw() -> bool {
    std::env::var("GR4_REQUIRE_FW").as_deref() == Ok("1")
}

fn has_cmd(prog: &str, args: &[&str]) -> bool {
    Command::new(prog)
        .args(args)
        .output()
        .is_ok_and(|o| o.status.success())
}

fn available_shells() -> Vec<ShellSpec> {
    let mut out = vec![ShellSpec {
        name: "dash",
        prog: "dash",
        args: &[],
    }];
    if has_cmd("busybox", &["ash", "-c", "true"]) {
        out.push(ShellSpec {
            name: "busybox-ash",
            prog: "busybox",
            args: &["ash"],
        });
    } else {
        assert!(!require_fw(), "GR4_REQUIRE_FW=1 requires busybox ash");
    }
    out
}

fn write_exec(path: &Path, body: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir");
    }
    fs::write(path, body).expect("write script");
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod");
}

fn check_sh_syntax(dir: &Path, name: &str, body: &str, shells: &[ShellSpec]) {
    let p = dir.join(name);
    fs::write(&p, body).expect("write syntax file");
    let out = Command::new("/bin/sh")
        .arg("-n")
        .arg(&p)
        .output()
        .expect("/bin/sh -n");
    assert!(
        out.status.success(),
        "/bin/sh -n failed on {name}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    for sh in shells {
        let out = Command::new(sh.prog)
            .args(sh.args)
            .arg("-n")
            .arg(&p)
            .output()
            .expect("shell -n");
        assert!(
            out.status.success(),
            "{} -n failed on {name}: {}",
            sh.name,
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// Rewrites absolute camera paths into `sb` and shadows every mocked command as
/// a POSIX shell function (so `busybox ash` built with
/// `CONFIG_FEATURE_SH_STANDALONE=y` cannot bypass `PATH` and run host applets).
/// `mockbin` is intentionally omitted from `PATH` when executing.
fn sandbox_rewrite(script: &str, sb: &Path) -> String {
    const MOCK_CMDS: &[&str] = &[
        "devmem2",
        "stty",
        "syslogd",
        "klogd",
        "mount",
        "iw",
        "sysmgrd",
        "netmgrd",
        "logger",
        "insmod",
        "lsmod",
        "usleep",
        "pidof",
        "killall",
        "kill",
        "ip",
        "ifconfig",
        "hostapd_cli",
        "hciattach",
        "hciconfig",
        "hcitool",
        "mock_start_stop_daemon",
        "awk",
    ];
    let s = sb.display().to_string();
    let b = sb.join("mockbin").display().to_string();
    // Rewrite /tmp/ first (since `sb` itself lives under /tmp), and /proc/sys/
    // before /sys/ so /proc/sys/ is never double-rewritten.
    let mut out = script
        .replace("/tmp/", &format!("{s}/tmp/"))
        .replace("/var/run/", &format!("{s}/var/run/"))
        .replace("/proc/sys/", &format!("{s}/proc/sys/"))
        .replace("/proc/uptime", &format!("{s}/proc/uptime"))
        .replace("/proc/net/tcp", &format!("{s}/proc/net/tcp"))
        .replace("/sys/", &format!("{s}/sys/"))
        .replace("/usr/bin/", &format!("{s}/usr/bin/"))
        .replace("/usr/sbin/", &format!("{s}/usr/sbin/"))
        .replace("/usr/lib/", &format!("{s}/usr/lib/"))
        .replace("/etc/revisions", &format!("{s}/etc/revisions"))
        .replace("/lib/firmware/", &format!("{s}/lib/firmware/"))
        .replace("/dev/mtp_usb", &format!("{s}/dev/mtp_usb"))
        .replace("start-stop-daemon", "mock_start_stop_daemon")
        .replace("LD_PRELOAD=", "MOCK_LD_PRELOAD=");
    // Undo the `/sys/` rewrite inside `{s}/proc/sys/`.
    out = out.replace(&format!("{s}/proc{s}/sys/"), &format!("{s}/proc/sys/"));

    let mut shims = String::new();
    for cmd in MOCK_CMDS {
        shims.push_str(&format!("{cmd}() {{ /bin/sh '{b}/{cmd}' \"$@\"; }}\n"));
    }
    let nl = out.find('\n').expect("shebang newline");
    out.insert_str(nl + 1, &shims);
    out
}

fn setup_sandbox(sb: &Path, load_iw612: Option<&str>) {
    let bin = sb.join("mockbin");
    for d in [
        "tmp",
        "var/run/hostapd",
        "proc/sys/net/core",
        "proc/sys/net/ipv4",
        "proc/net",
        "sys/class/net/uap0",
        "sys/class/gpio",
        "sys/bus/platform/drivers/sdhci-milbeaut",
        "etc/revisions",
        "dev",
        "pids",
        "usr/lib/gr4-eco/poll",
        "usr/lib/gr4-eco/ble",
        "usr/lib/gr4-wifi",
    ] {
        fs::create_dir_all(sb.join(d)).expect("mkdir sb");
    }
    for &(p, _) in &GR4_WIFI_SYSCTLS {
        let rel = p.strip_prefix('/').unwrap();
        fs::write(sb.join(rel), "stock\n").expect("seed sysctl");
    }
    fs::write(sb.join("proc/uptime"), "10.00 10.00\n").expect("uptime");
    fs::write(
        sb.join("proc/net/tcp"),
        "  sl  local_address rem_address   st\n",
    )
    .expect("tcp");
    fs::write(sb.join("tmp/camctld_ready"), "").expect("camctld_ready");
    fs::write(sb.join("tmp/startup_mode"), "normal\n").expect("startup_mode");
    fs::write(sb.join("tmp/mounted"), "").expect("mounted");
    fs::write(sb.join("dev/mtp_usb"), "").expect("mtp_usb");
    fs::write(sb.join("usr/lib/gr4-wifi/libgr4_wifi_sock.so"), b"shim").expect("shim");
    fs::set_permissions(
        sb.join("usr/lib/gr4-wifi/libgr4_wifi_sock.so"),
        fs::Permissions::from_mode(0o755),
    )
    .expect("chmod shim");

    for (rel, tag) in [
        ("usr/lib/gr4-eco/sysmgrd", "eco_both_sysmgrd"),
        ("usr/lib/gr4-eco/poll/sysmgrd", "eco_poll_sysmgrd"),
        ("usr/lib/gr4-eco/ble/sysmgrd", "eco_ble_sysmgrd"),
        ("usr/lib/gr4-eco/netmgrd", "eco_netmgrd"),
        ("usr/lib/gr4-eco/bled", "eco_bled"),
        ("usr/lib/gr4-eco/webapid", "eco_webapid"),
        ("usr/lib/gr4-wifi/webapid", "wifi_webapid"),
    ] {
        write_exec(
            &sb.join(rel),
            &format!("#!/bin/sh\necho \"{tag}\" >> \"$MOCK_LOG\"\n"),
        );
    }
    write_exec(
        &sb.join("lib/firmware/nxp/bt_power_config_ALL.sh"),
        "#!/bin/sh\necho bt_pwr_tsmc >> \"$MOCK_LOG\"\n",
    );
    write_exec(
        &sb.join("lib/firmware/nxp/umc_bt_power_config_ALL.sh"),
        "#!/bin/sh\necho bt_pwr_umc >> \"$MOCK_LOG\"\n",
    );
    write_exec(
        &sb.join("usr/bin/run_app"),
        "#!/bin/sh\n\
         _ra_preload=\"${MOCK_LD_PRELOAD:-}\"\n\
         _ra_cmd=\"$1\"\n\
         case \"$1\" in\n\
           */busybox)\n\
             if [ \"${2:-}\" = \"env\" ]; then\n\
               shift 2\n\
               while [ $# -gt 0 ]; do\n\
                 case \"$1\" in\n\
                   MOCK_LD_PRELOAD=*) _ra_preload=\"${1#MOCK_LD_PRELOAD=}\"; shift ;;\n\
                   *=*) shift ;;\n\
                   *) break ;;\n\
                 esac\n\
               done\n\
               _ra_cmd=\"$1\"\n\
             fi\n\
             ;;\n\
           */env)\n\
             shift\n\
             while [ $# -gt 0 ]; do\n\
               case \"$1\" in\n\
                 MOCK_LD_PRELOAD=*) _ra_preload=\"${1#MOCK_LD_PRELOAD=}\"; shift ;;\n\
                 *=*) shift ;;\n\
                 *) break ;;\n\
               esac\n\
             done\n\
             _ra_cmd=\"$1\"\n\
             ;;\n\
         esac\n\
         echo \"run_app preload=${_ra_preload} log=${WEBAPID_LOG_LEVEL:-} $*\" >> \"$MOCK_LOG\"\n\
         case \"$_ra_cmd\" in\n\
           */camctld)\n\
             if [ -n \"${CAMCTLD_RESTRICT:-}\" ]; then\n\
               echo restrict > \"$SB/tmp/startup_mode\"\n\
               : > \"$SB/tmp/camctld_ready\"\n\
             fi\n\
             ;;\n\
           */webapid)\n\
             : > \"$SB/pids/700\"\n\
             echo 700 > \"$SB/pids/webapid.list\"\n\
             if [ -n \"${WEBAPID_LISTEN_ON_START:-}\" ]; then\n\
               printf '   0: 00000000:0050 00000000:0000 0A 00000000:00000000\\n' >> \"$SB/proc/net/tcp\"\n\
             fi\n\
             ;;\n\
         esac\n",
    );
    write_exec(
        &sb.join("usr/bin/gr4_wifi_lib.sh"),
        &sandbox_rewrite(GR4_WIFI_LIB_SH, sb),
    );
    if let Some(loader) = load_iw612 {
        write_exec(
            &sb.join("usr/bin/gr4_load_iw612.sh"),
            &sandbox_rewrite(loader, sb),
        );
    }

    for noop in [
        "stty",
        "syslogd",
        "klogd",
        "mount",
        "iw",
        "logger",
        "hciattach",
        "hciconfig",
        "hcitool",
    ] {
        write_exec(&bin.join(noop), "#!/bin/sh\nexit 0\n");
    }
    write_exec(
        &bin.join("sysmgrd"),
        "#!/bin/sh\necho stock_sysmgrd >> \"$MOCK_LOG\"\n",
    );
    write_exec(
        &bin.join("netmgrd"),
        "#!/bin/sh\necho stock_netmgrd >> \"$MOCK_LOG\"\n",
    );
    write_exec(
        &bin.join("insmod"),
        "#!/bin/sh\n\
         case \"$1\" in\n\
           *moal.ko)\n\
             if [ -n \"${MOAL_DELAY:-}\" ]; then sleep \"$MOAL_DELAY\"; fi\n\
             echo \"insmod_moal locked=${GR4_WLAN_LOCKED:-0}\" >> \"$MOCK_LOG\"\n\
             : > \"$SB/moal_loaded\"\n\
             ;;\n\
           *) echo \"insmod_other\" >> \"$MOCK_LOG\" ;;\n\
         esac\n",
    );
    write_exec(
        &bin.join("lsmod"),
        "#!/bin/sh\n\
         if [ -f \"$SB/moal_loaded\" ]; then echo 'moal 12345 0'; fi\n",
    );
    let devmem2_body = "#!/bin/sh\n\
         if [ $# -ge 3 ]; then\n\
           if [ \"${DM_FAIL_W:-}\" = \"$1\" ]; then exit 1; fi\n\
           echo \"dm_w $1 $3\" >> \"$MOCK_LOG\"\n\
           exit 0\n\
         fi\n\
         case \"$1\" in\n\
           0x50ac1000) [ -n \"${DM_LM:-}\" ] && echo \"Read at address  0x50AC1000 (0xb6f): $DM_LM\" || exit 1 ;;\n\
           0x50ac1004) [ -n \"${DM_LF:-}\" ] && echo \"Read at address  0x50AC1004 (0xb6f): $DM_LF\" || exit 1 ;;\n\
           0x50ac1008)\n\
             if [ -n \"${DM_LG:-}\" ]; then\n\
               echo \"Read at address  0x50AC1008 (0xb6f): $DM_LG\"\n\
             elif [ -n \"${DM_LF:-}\" ]; then\n\
               _fh=\"0x${DM_LF#0x}\"; _fh=\"${_fh%????}\"; _fl=\"0x${DM_LF#0x????}\"\n\
               printf 'Read at address  0x50AC1008 (0xb6f): 0x%04X%04X\\n' $((_fh ^ 65535)) $((_fl ^ 65535))\n\
             else\n\
               exit 1\n\
             fi ;;\n\
           0x50ac1020) [ -n \"${DM_BM:-}\" ] && echo \"Read at address  0x50AC1020 (0xb6f): $DM_BM\" || exit 1 ;;\n\
           0x50ac1024) [ -n \"${DM_BF:-}\" ] && echo \"Read at address  0x50AC1024 (0xb6f): $DM_BF\" || exit 1 ;;\n\
           0x4fe90100) echo \"Read at address  0x4FE90100 (0xb6f): ${DM_REG:-0x00000000}\" ;;\n\
           0x4fe90110) echo \"Read at address  0x4FE90110 (0xb6f): ${DM_FAB:-0x00000001}\" ;;\n\
         esac\n";
    write_exec(&bin.join("devmem2"), devmem2_body);
    write_exec(&sb.join("usr/bin/devmem2"), devmem2_body);
    write_exec(
        &bin.join("usleep"),
        "#!/bin/sh\n\
         echo \"usleep $1\" >> \"$MOCK_LOG\"\n\
         if [ -n \"${UPTIME_STEP_CS:-}\" ]; then\n\
           cur=$(/usr/bin/awk '{print int($1*100)}' \"$SB/proc/uptime\")\n\
           nxt=$((cur + UPTIME_STEP_CS))\n\
           printf '%d.%02d 0.00\\n' $((nxt / 100)) $((nxt % 100)) > \"$SB/proc/uptime\"\n\
         fi\n\
         if [ -n \"${REAL_USLEEP_S:-}\" ]; then sleep \"$REAL_USLEEP_S\"; fi\n\
         if [ -f \"$SB/uap0_after\" ]; then\n\
           n=$(cat \"$SB/uap0_after\")\n\
           n=$((n - 1))\n\
           if [ \"$n\" -le 0 ]; then mkdir -p \"$SB/sys/class/net/uap0\"; rm -f \"$SB/uap0_after\"; else echo \"$n\" > \"$SB/uap0_after\"; fi\n\
         fi\n\
         if [ -f \"$SB/hci_after\" ]; then\n\
           n=$(cat \"$SB/hci_after\")\n\
           n=$((n - 1))\n\
           if [ \"$n\" -le 0 ]; then rm -f \"$SB/pids/hciattach.list\" \"$SB/hci_after\"; else echo \"$n\" > \"$SB/hci_after\"; fi\n\
         fi\n\
         if [ -f \"$SB/lock_fill_after\" ]; then\n\
           n=$(cat \"$SB/lock_fill_after\")\n\
           n=$((n - 1))\n\
           if [ \"$n\" -le 0 ]; then echo 901 > \"$SB/tmp/gr4_wlan.lock/pid\"; : > \"$SB/pids/901\"; rm -f \"$SB/lock_fill_after\"; else echo \"$n\" > \"$SB/lock_fill_after\"; fi\n\
         fi\n",
    );
    write_exec(
        &bin.join("pidof"),
        "#!/bin/sh\n\
         f=\"$SB/pids/$1.list\"\n\
         [ -f \"$f\" ] || exit 1\n\
         out=\"\"\n\
         for p in $(cat \"$f\"); do\n\
           if [ -f \"$SB/pids/$p\" ]; then out=\"${out:+$out }$p\"; fi\n\
         done\n\
         [ -n \"$out\" ] && echo \"$out\" || exit 1\n",
    );
    write_exec(
        &bin.join("killall"),
        "#!/bin/sh\necho \"killall $*\" >> \"$MOCK_LOG\"\n",
    );
    write_exec(
        &bin.join("kill"),
        "#!/bin/sh\n\
         sig=\"$1\"; shift\n\
         if [ \"$sig\" = \"-0\" ]; then\n\
           p=\"$1\"\n\
           if [ -n \"${KILL_PROBE_DELAY_S:-}\" ]; then\n\
             if [ -z \"${KILL_PROBE_DELAY_PID:-}\" ] || [ \"$p\" = \"$KILL_PROBE_DELAY_PID\" ]; then\n\
               if [ -n \"${KILL_PROBE_MARKER:-}\" ]; then : > \"$KILL_PROBE_MARKER\"; fi\n\
               sleep \"$KILL_PROBE_DELAY_S\"\n\
             fi\n\
           fi\n\
           if [ -f \"$SB/pids/$p\" ]; then exit 0; fi\n\
           if [ -n \"${REAL_KILL_LOCK:-}\" ]; then\n\
             case \"$p\" in\n\
               444|500|600|700|800|901) exit 1 ;;\n\
               *) /bin/kill -0 \"$p\" 2>/dev/null; exit $? ;;\n\
             esac\n\
           fi\n\
           exit 1\n\
         fi\n\
         echo \"kill $sig $*\" >> \"$MOCK_LOG\"\n\
         for p in \"$@\"; do\n\
           if [ \"$sig\" = \"-TERM\" ] && [ -f \"$SB/pids/$p.stubborn\" ]; then\n\
             continue\n\
           fi\n\
           rm -f \"$SB/pids/$p\" \"$SB/pids/$p.stubborn\"\n\
         done\n\
         exit 0\n",
    );
    write_exec(
        &bin.join("ip"),
        "#!/bin/sh\necho \"ip $*\" >> \"$MOCK_LOG\"\n",
    );
    write_exec(
        &bin.join("ifconfig"),
        "#!/bin/sh\n\
         echo \"ifconfig $*\" >> \"$MOCK_LOG\"\n\
         if [ -n \"${CS_CHECK:-}\" ]; then\n\
           if ! mkdir \"$SB/cs_active\" 2>/dev/null; then echo OVERLAP >> \"$SB/cs_overlap\"; fi\n\
           sleep \"${CS_IFCONFIG_SLEEP_S:-0.01}\"\n\
           rmdir \"$SB/cs_active\" 2>/dev/null || true\n\
         fi\n",
    );
    write_exec(
        &bin.join("mock_start_stop_daemon"),
        "#!/bin/sh\n\
         echo \"ssd $*\" >> \"$MOCK_LOG\"\n\
         if [ -n \"${CS_CHECK:-}\" ]; then\n\
           if ! mkdir \"$SB/cs_active\" 2>/dev/null; then echo OVERLAP >> \"$SB/cs_overlap\"; fi\n\
           sleep \"${CS_SLEEP_S:-0.04}\"\n\
           rmdir \"$SB/cs_active\" 2>/dev/null || true\n\
         fi\n\
         case \"$*\" in\n\
           *\" -K\"*) exit 0 ;;\n\
           *hostapd*)\n\
             [ -n \"${FAIL_HOSTAPD_SSD:-}\" ] && exit 1\n\
             echo 500 > \"$SB/var/run/hostapd.pid\"\n\
             if [ -z \"${HOSTAPD_DEAD:-}\" ]; then\n\
               : > \"$SB/pids/500\"\n\
               echo 500 > \"$SB/pids/hostapd.list\"\n\
               : > \"$SB/var/run/hostapd/uap0\"\n\
             fi\n\
             ;;\n\
           *udhcpd*)\n\
             [ -n \"${FAIL_UDHCPD_SSD:-}\" ] && exit 1\n\
             echo 600 > \"$SB/var/run/udhcpd.pid\"\n\
             : > \"$SB/pids/600\"\n\
             echo 600 > \"$SB/pids/udhcpd.list\"\n\
             ;;\n\
         esac\n\
         exit 0\n",
    );
    write_exec(
        &bin.join("hostapd_cli"),
        "#!/bin/sh\n\
         case \"$*\" in\n\
           *ping*) echo PONG; exit 0 ;;\n\
         esac\n\
         [ -f \"$SB/pids/500\" ] || exit 1\n\
         if [ -n \"${HOSTAPD_NEVER_ENABLE:-}\" ]; then\n\
           echo 'state=DISABLED'\n\
           exit 0\n\
         fi\n\
         c=0\n\
         [ -f \"$SB/hap_cnt\" ] && c=$(cat \"$SB/hap_cnt\")\n\
         c=$((c + 1))\n\
         echo \"$c\" > \"$SB/hap_cnt\"\n\
         need=\"${HOSTAPD_ENABLE_AT:-1}\"\n\
         if [ \"$c\" -ge \"$need\" ]; then\n\
           echo 'hap_enabled' >> \"$MOCK_LOG\"\n\
           echo 'state=ENABLED'\n\
         else\n\
           echo 'state=ACS'\n\
         fi\n",
    );
    write_exec(
        &bin.join("awk"),
        "#!/bin/sh\n\
         if [ -n \"${FAIL_AWK_SANITIZE:-}\" ]; then\n\
           for a in \"$@\"; do\n\
             case \"$a\" in *hostapd.conf) echo partial; exit 1 ;; esac\n\
           done\n\
         fi\n\
         if [ -n \"${AWK_BIN:-}\" ]; then\n\
           if [ \"$AWK_BIN\" = \"busybox\" ]; then exec busybox awk \"$@\"; fi\n\
           exec \"$AWK_BIN\" \"$@\";\n\
         fi\n\
         exec /usr/bin/awk \"$@\"\n",
    );
}

fn run_sb(
    sh: ShellSpec,
    sb: &Path,
    script_path: &Path,
    dash_e: bool,
    args: &[&str],
    envs: &[(&str, &str)],
) -> Output {
    let mut cmd = Command::new(sh.prog);
    cmd.args(sh.args);
    if dash_e {
        cmd.arg("-e");
    }
    cmd.arg(script_path).args(args);
    cmd.env("SB", sb);
    cmd.env("MOCK_LOG", sb.join("trace.log"));
    // Intentionally omit `mockbin` from PATH (matches e98cbe2).
    cmd.env(
        "PATH",
        std::env::var("PATH").unwrap_or_else(|_| "/usr/bin:/bin".to_owned()),
    );
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    cmd.output().expect("run sandboxed shell")
}

fn parse_kv(text: &str) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    for line in text.lines() {
        let (k, v) = line.split_once('=').expect("k=v line");
        assert!(m.insert(k.to_owned(), v.to_owned()).is_none(), "dup {k}");
    }
    m
}

fn wait_log_contains(log_path: &Path, needles: &[&str]) -> String {
    for _ in 0..100 {
        let t = fs::read_to_string(log_path).unwrap_or_else(|_| String::new());
        if needles.iter().all(|n| t.contains(n)) {
            return t;
        }
        thread::sleep(Duration::from_millis(10));
    }
    fs::read_to_string(log_path).unwrap_or_else(|_| String::new())
}

struct ScriptBundle {
    rc_solo: String,
    rc_batt_t1: String,
    rc_ui_batt_t2_af: String,
    load_iw612: String,
    start_wlan: String,
    stop_wlan: String,
    ble_enable: String,
}

fn build_bundle(
    stock_rc: &[u8],
    stock_start: &[u8],
    stock_stop: &[u8],
    stock_ble: &[u8],
    require_sha: bool,
) -> ScriptBundle {
    let rc_solo = transform_rc_local(stock_rc, WifiInitfsOptions::TIER1_AND_TIER2, require_sha)
        .expect("rc solo");
    let bt_t1 =
        batt::transform_rc_local(stock_rc, BattInitfsOptions::TIER1, require_sha).expect("bt t1");
    let rc_batt_t1 = transform_rc_local(
        bt_t1.rc_local.as_bytes(),
        WifiInitfsOptions::TIER1_AND_TIER2,
        false,
    )
    .expect("rc batt t1 + wifi");

    let rc_str = std::str::from_utf8(stock_rc).expect("utf8 rc");
    let ui_rc = if require_sha {
        ui::transform_stock_rc_local(rc_str).expect("ui stock rc")
    } else {
        ui::transform_rc_local(rc_str).expect("ui rc")
    };
    let bt_t2 =
        batt::transform_rc_local(ui_rc.as_bytes(), BattInitfsOptions::TIER1_AND_TIER2, false)
            .expect("ui -> bt t2");
    let af_rc = bt_t2.rc_local.replacen(
        "until [ -f \"/tmp/mounted\" ]; do usleep 100000; done\n",
        "until [ -f \"/tmp/mounted\" ]; do usleep 100000; done\n# gr4-cfw-af: af-camd\n",
        1,
    );
    let rc_ui_batt_t2_af =
        transform_rc_local(af_rc.as_bytes(), WifiInitfsOptions::TIER1_AND_TIER2, false)
            .expect("ui -> bt t2 -> af -> wifi");
    let load_iw612 = transform_gr4_load_iw612_sh(bt_t2.load_iw612_sh.unwrap().as_bytes())
        .expect("wrap load_iw612");

    let bt_start = batt::transform_start_wlan_sh(stock_start, true, require_sha).expect("bt start");
    let start_wlan = transform_start_wlan_sh(bt_start.as_bytes(), false).expect("wf start");
    let bt_stop = batt::transform_stop_wlan_sh(stock_stop, require_sha).expect("bt stop");
    let stop_wlan = transform_stop_wlan_sh(bt_stop.as_bytes(), false).expect("wf stop");
    let bt_ble = batt::transform_ble_enable_sh(stock_ble, require_sha).expect("bt ble");
    let ble_enable = transform_ble_enable_sh(bt_ble.as_bytes(), false).expect("wf ble");

    // Also verify standalone start/stop/ble transforms succeed and contain LD_PRELOAD in rc.
    let _ = transform_start_wlan_sh(stock_start, require_sha).expect("solo start");
    let _ = transform_stop_wlan_sh(stock_stop, require_sha).expect("solo stop");
    let _ = transform_ble_enable_sh(stock_ble, require_sha).expect("solo ble");
    assert!(rc_solo.contains("LD_PRELOAD=\"$WF_PRELOAD\""));
    assert!(rc_ui_batt_t2_af.contains("LD_PRELOAD=\"$WF_PRELOAD\""));
    assert!(GR4_WIFI_LIB_SH.contains("LD_PRELOAD=\"$WF_PRELOAD\""));

    ScriptBundle {
        rc_solo,
        rc_batt_t1,
        rc_ui_batt_t2_af,
        load_iw612,
        start_wlan,
        stop_wlan,
        ble_enable,
    }
}

fn verify_bundle_in_shells(bundle: &ScriptBundle, full_matrix: bool) {
    let shells = available_shells();
    let syn_dir = tempfile::tempdir().expect("syn");
    for (name, body) in [
        ("gr4_wifi_lib.sh", GR4_WIFI_LIB_SH),
        ("rc_solo", &bundle.rc_solo),
        ("rc_batt_t1", &bundle.rc_batt_t1),
        ("rc_ui_batt_t2_af", &bundle.rc_ui_batt_t2_af),
        ("gr4_load_iw612.sh", &bundle.load_iw612),
        ("start_wlan.sh", &bundle.start_wlan),
        ("stop_wlan.sh", &bundle.stop_wlan),
        ("ble_enable.sh", &bundle.ble_enable),
    ] {
        check_sh_syntax(syn_dir.path(), name, body, &shells);
    }

    for sh in shells {
        // A. Exhaustive 256x2 (upper + lower hex) G4LX nibble pattern test in real shell.
        if full_matrix {
            let nibble_script = "\
i=0
while [ \"$i\" -lt 256 ]; do
    for fmt in '0x%02X000000' '0x%02x000000'; do
        v=$(printf \"$fmt\" \"$i\")
        case \"$v\" in
            0x[89AaBbCcDdEeFf][CcDdEeFf]??????) g=2 ;;
            0x[89AaBbCcDdEeFf][4567]??????) g=1 ;;
            *) g=0 ;;
        esac
        printf '%d ' \"$g\"
    done
    i=$((i + 1))
done
";
            let out = Command::new(sh.prog)
                .args(sh.args)
                .args(["-c", nibble_script])
                .output()
                .expect("nibble");
            assert!(out.status.success());
            let got: Vec<u8> = String::from_utf8(out.stdout)
                .unwrap()
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            assert_eq!(got.len(), 512);
            for b in 0u32..256 {
                let exp = decode_g4lx_wifi_tier(GR4_LINUX_IPC_MAGIC, b << 24, false);
                assert_eq!(got[(b * 2) as usize], exp);
                assert_eq!(got[(b * 2 + 1) as usize], exp);
            }
        }

        // B. init (off, restrict, T1, T2): sysctls, udhcpd.conf, GR4_WIFI_STATE magic-last.
        {
            let td = tempfile::tempdir().expect("td");
            let sb = td.path();
            setup_sandbox(sb, Some(&bundle.load_iw612));
            let lib = sb.join("usr/bin/gr4_wifi_lib.sh");
            let log = sb.join("trace.log");

            let o = run_sb(
                sh,
                sb,
                &lib,
                false,
                &["init"],
                &[("DM_LM", "0x584C3447"), ("DM_LF", "0x83000000")],
            );
            assert!(o.status.success());
            assert_eq!(String::from_utf8_lossy(&o.stdout).trim(), "0");
            assert!(!sb.join("tmp/gr4_wifi_tier").exists());
            assert!(!sb.join("tmp/udhcpd.wifi.conf").exists());
            assert_eq!(
                fs::read_to_string(sb.join("proc/sys/net/ipv4/tcp_fin_timeout")).unwrap(),
                "stock\n"
            );

            fs::write(sb.join("tmp/startup_mode"), "restrict\n").unwrap();
            let o = run_sb(
                sh,
                sb,
                &lib,
                false,
                &["init"],
                &[("DM_LM", "0x584C3447"), ("DM_LF", "0x8C000000")],
            );
            assert_eq!(String::from_utf8_lossy(&o.stdout).trim(), "0");
            fs::write(sb.join("tmp/startup_mode"), "normal\n").unwrap();

            for (lf, exp_tier, exp_flags) in
                [("0x84000000", "1", "0x3"), ("0x8c000000", "2", "0x7")]
            {
                let _ = fs::remove_file(&log);
                let o = run_sb(
                    sh,
                    sb,
                    &lib,
                    false,
                    &["init"],
                    &[("DM_LM", "0x584c3447"), ("DM_LF", lf)],
                );
                assert!(o.status.success());
                assert_eq!(String::from_utf8_lossy(&o.stdout).trim(), exp_tier);
                assert_eq!(
                    fs::read_to_string(sb.join("tmp/gr4_wifi_tier"))
                        .unwrap()
                        .trim(),
                    exp_tier
                );
                for &(p, val) in &GR4_WIFI_SYSCTLS {
                    let got = fs::read_to_string(sb.join(p.strip_prefix('/').unwrap())).unwrap();
                    assert_eq!(got.trim(), val, "{} sysctl {p}", sh.name);
                }
                let udh = fs::read_to_string(sb.join("tmp/udhcpd.wifi.conf")).unwrap();
                assert_eq!(
                    udh,
                    GR4_WIFI_UDHCPD_CONF
                        .replace("/tmp/", &format!("{}/tmp/", sb.display()))
                        .replace("/var/run/", &format!("{}/var/run/", sb.display()))
                );
                assert!(udh.contains("start         192.168.0.2\n"));
                assert!(udh.contains("end           192.168.0.100\n"));
                assert!(udh.contains("max_leases    99\n"));
                assert!(udh.contains("decline_time  60\n"));
                assert!(udh.contains("conflict_time 60\n"));
                assert!(udh.contains("offer_time    30\n"));
                assert!(!udh.contains("router") && !udh.contains("dns"));
                assert!(sb.join("tmp/udhcpd.leases").is_file());
                let writes: Vec<String> = fs::read_to_string(&log)
                    .unwrap()
                    .lines()
                    .filter(|l| l.starts_with("dm_w "))
                    .map(str::to_owned)
                    .collect();
                assert_eq!(
                    writes,
                    vec![
                        format!("dm_w 0x50ac1044 {exp_flags}"),
                        "dm_w 0x50ac1048 60".to_owned(),
                        "dm_w 0x50ac104c 30".to_owned(),
                        "dm_w 0x50ac1050 0".to_owned(),
                        "dm_w 0x50ac1040 0x46573447".to_owned(),
                    ]
                );
            }
        }

        // C. hostapd.conf sanitizer across available awk implementations + awk-fail cleanup.
        if full_matrix {
            let mut awks = vec!["/usr/bin/awk"];
            if has_cmd("gawk", &["--version"]) {
                awks.push("gawk");
            }
            if has_cmd("mawk", &["-W", "version"]) {
                awks.push("mawk");
            }
            if has_cmd("busybox", &["awk", "BEGIN{}"]) {
                awks.push("busybox");
            }
            let td = tempfile::tempdir().expect("td");
            let sb = td.path();
            setup_sandbox(sb, None);
            let lib = sb.join("usr/bin/gr4_wifi_lib.sh");
            let inp = sb.join("tmp/hostapd.conf");
            let outp = sb.join("tmp/hostapd.wifi.conf");
            let tmpp = sb.join("tmp/hostapd.wifi.conf.tmp");

            let base24 = "# comment\ninterface=uap0\nhw_mode=g\nchannel=0\nssid=TEST_AP\nwpa=2\n\
                          wpa_key_mgmt=SAE WPA-PSK\nieee80211w=1\nsae_require_mfp=0\n\
                          wpa_passphrase=passphrase123\nsae_password=passphrase123\nmax_num_sta=255\n";
            let base5 = "interface=uap0\nhw_mode=a\nchannel=0\nssid=TEST_AP5\nwpa=2\n\
                         wpa_key_mgmt=SAE WPA-PSK\nieee80211w=1\nsae_require_mfp=0\n\
                         vht_oper_chwidth=1\nhe_oper_chwidth=1\n\
                         vht_capab=[SHORT-GI-20][SHORT-GI-40][SHORT-GI-80]\n\
                         wpa_passphrase=passphrase123\nsae_password=passphrase123\n";
            let hex64 = "a1b2c3d4".repeat(8);
            let nonhex64 = "g1b2c3d4".repeat(8);

            for awk_bin in awks {
                let run_san = |body: &str| -> BTreeMap<String, String> {
                    fs::write(&inp, body).unwrap();
                    let o = run_sb(
                        sh,
                        sb,
                        &lib,
                        false,
                        &[
                            "sanitize_hostapd",
                            inp.to_str().unwrap(),
                            outp.to_str().unwrap(),
                        ],
                        &[("AWK_BIN", awk_bin)],
                    );
                    assert!(
                        o.status.success(),
                        "{}/{awk_bin}: {}",
                        sh.name,
                        String::from_utf8_lossy(&o.stderr)
                    );
                    assert!(!tmpp.exists());
                    let mode = fs::metadata(&outp).unwrap().permissions().mode() & 0o777;
                    assert_eq!(mode, 0o600, "mode must be 0600");
                    parse_kv(&fs::read_to_string(&outp).unwrap())
                };

                let d24 = run_san(base24);
                assert_eq!(d24["sae_require_mfp"], "1");
                assert_eq!(d24["sae_pwe"], "2");
                assert_eq!(d24["rsn_pairwise"], "CCMP");
                assert_eq!(d24["wpa_group_rekey"], "3600");
                assert_eq!(d24["acs_num_scans"], "1");
                assert!(!d24.contains_key("acs_exclude_dfs"));
                assert_eq!(d24["disassoc_low_ack"], "0");
                assert_eq!(d24["ap_max_inactivity"], "600");
                assert_eq!(d24["max_num_sta"], "16");

                let d5 = run_san(base5);
                assert_eq!(d5["acs_exclude_dfs"], "1");
                assert_eq!(d5["vht_capab"], "[SHORT-GI-80]");
                assert_eq!(d5["vht_oper_chwidth"], "1");

                let d165 = run_san(&base5.replace("channel=0", "channel=165"));
                assert_eq!(d165["ht_capab"], "[SHORT-GI-20]");
                assert_eq!(d165["vht_oper_chwidth"], "0");
                assert_eq!(d165["he_oper_chwidth"], "0");
                assert_eq!(d165["vht_oper_centr_freq_seg0_idx"], "0");
                assert_eq!(d165["he_oper_centr_freq_seg0_idx"], "0");
                assert!(!d165.contains_key("acs_num_scans"));

                let dw2 = run_san(
                    &base24
                        .replace("SAE WPA-PSK", "WPA-PSK")
                        .replace("ieee80211w=1", "ieee80211w=0"),
                );
                assert_eq!(dw2["sae_require_mfp"], "0");
                assert_eq!(dw2["ieee80211w"], "0");
                assert!(!dw2.contains_key("sae_pwe"));

                // GR4-04: 64-hex wpa_passphrase -> wpa_psk conversion MUST happen ONLY
                // when `!has_sae` (WPA2-PSK only), preserving WPA-PSK+SAE transition
                // and SAE-only association.
                let d64_trans = run_san(&base24.replace("passphrase123", &hex64));
                assert_eq!(d64_trans["wpa_passphrase"], hex64);
                assert!(!d64_trans.contains_key("wpa_psk"));
                assert_eq!(d64_trans["sae_password"], hex64);

                let d64_sae = run_san(
                    &base24
                        .replace("SAE WPA-PSK", "SAE")
                        .replace("passphrase123", &hex64),
                );
                assert_eq!(d64_sae["wpa_passphrase"], hex64);
                assert!(!d64_sae.contains_key("wpa_psk"));
                assert_eq!(d64_sae["sae_password"], hex64);

                let d64_wpa2 = run_san(
                    &base24
                        .replace("SAE WPA-PSK", "WPA-PSK")
                        .replace("passphrase123", &hex64),
                );
                assert!(!d64_wpa2.contains_key("wpa_passphrase"));
                assert_eq!(d64_wpa2["wpa_psk"], hex64);

                let dnh = run_san(&base24.replace("passphrase123", &nonhex64));
                assert_eq!(dnh["wpa_passphrase"], nonhex64);
                assert!(!dnh.contains_key("wpa_psk"));

                let deq = run_san(
                    &base24
                        .replace("TEST_AP", "AP=1=2")
                        .replace("passphrase123", "ab=cd=ef12"),
                );
                assert_eq!(deq["ssid"], "AP=1=2");
                assert_eq!(deq["wpa_passphrase"], "ab=cd=ef12");
                assert_eq!(deq["sae_password"], "ab=cd=ef12");

                let dopen = run_san("interface=uap0\nhw_mode=g\nchannel=6\nssid=TEST_OPEN\n");
                for k in [
                    "rsn_pairwise",
                    "wpa_group_rekey",
                    "sae_pwe",
                    "sae_require_mfp",
                ] {
                    assert!(!dopen.contains_key(k));
                }
            }

            // awk failure removes $TMP cleanly without leaving a partial file.
            let _ = fs::remove_file(&outp);
            fs::write(&inp, base24).unwrap();
            let o = run_sb(
                sh,
                sb,
                &lib,
                false,
                &[
                    "sanitize_hostapd",
                    inp.to_str().unwrap(),
                    outp.to_str().unwrap(),
                ],
                &[("FAIL_AWK_SANITIZE", "1")],
            );
            assert!(!o.status.success());
            assert!(!tmpp.exists(), "awk failure must rm -f $TMP");
            assert!(!outp.exists());
        }

        // D. start_wlan / stop_wlan / ble_enable / lockdir / deadline / :0050 / awk fallback.
        {
            let td = tempfile::tempdir().expect("td");
            let sb = td.path();
            setup_sandbox(sb, Some(&bundle.load_iw612));
            let start_p = sb.join("usr/bin/start_wlan.sh");
            let stop_p = sb.join("usr/bin/stop_wlan.sh");
            let ble_p = sb.join("usr/bin/ble_enable.sh");
            write_exec(&start_p, &sandbox_rewrite(&bundle.start_wlan, sb));
            write_exec(&stop_p, &sandbox_rewrite(&bundle.stop_wlan, sb));
            write_exec(&ble_p, &sandbox_rewrite(&bundle.ble_enable, sb));
            let log = sb.join("trace.log");
            fs::write(
                sb.join("tmp/hostapd.conf"),
                "interface=uap0\nhw_mode=g\nchannel=0\nssid=TEST_AP\n",
            )
            .unwrap();

            // wifi=0 (no /tmp/gr4_wifi_tier): falls through to stock/BATT body (uses -o, no dm_w).
            let o = run_sb(sh, sb, &start_p, false, &["ap"], &[]);
            assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
            let t = fs::read_to_string(&log).unwrap();
            assert!(t.contains("-b -m -o -S"));
            assert!(!t.contains("dm_w 0x50ac1050"));

            // Arm T2 + stale hostapd(500)/udhcpd(600) + lazy webapid + decoy col-3 :0050 / st 01.
            fs::write(sb.join("tmp/gr4_wifi_tier"), "2\n").unwrap();
            fs::write(sb.join("tmp/gr4_webapid_lazy"), "warn\n").unwrap();
            fs::write(
                sb.join("proc/net/tcp"),
                "  sl  local_address rem_address   st\n\
                 0: 0100007F:C000 0100A8C0:0050 0A\n\
                 1: 00000000:0050 0200A8C0:C001 01\n",
            )
            .unwrap();
            let _ = fs::remove_file(&log);
            // sta rejected on both start & stop.
            assert!(!run_sb(sh, sb, &start_p, false, &["sta"], &[])
                .status
                .success());
            assert!(!run_sb(sh, sb, &stop_p, false, &["sta"], &[])
                .status
                .success());

            let o = run_sb(
                sh,
                sb,
                &start_p,
                false,
                &["ap"],
                &[
                    ("HOSTAPD_ENABLE_AT", "3"),
                    ("WEBAPID_LISTEN_ON_START", "1"),
                    ("REAL_USLEEP_S", "0.005"),
                ],
            );
            assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
            let t = wait_log_contains(&log, &["run_app ", "dm_w 0x50ac1050 0"]);
            let p_kill_u = t.find("kill -TERM 600").expect("stale udhcpd stopped");
            let p_kill_h = t.find("kill -TERM 500").expect("stale hostapd stopped");
            let p_ssd_h = t.find("-b -m -S --").expect("hostapd without -o");
            let p_en = t.find("hap_enabled").expect("state=ENABLED");
            let p_ifc = t
                .find("ifconfig uap0 192.168.0.1 netmask 255.255.255.0 up")
                .expect("ifconfig");
            let p_ssd_u = t.find("-S -- -S -a 0").expect("udhcpd without -m/-o");
            assert!(p_kill_u < p_kill_h && p_kill_h < p_ssd_h && p_ssd_h < p_en);
            assert!(p_en < p_ifc && p_ifc < p_ssd_u);
            assert!(t.contains("hostapd.wifi.conf"));
            assert!(t.contains("udhcpd.wifi.conf"));
            assert!(t.contains("dm_w 0x50ac1050 0x1"));
            assert!(t.contains("dm_w 0x50ac1050 0"));
            assert!(t.contains("libgr4_wifi_sock.so"));
            assert!(t.contains("usr/lib/gr4-wifi/webapid"));
            assert!(!sb.join("tmp/gr4_wlan.lock").exists());

            // stop_wlan with empty MODE + stubborn hostapd (SIGKILL) + stubborn webapid (SIGUSR1).
            fs::write(sb.join("pids/500.stubborn"), "").unwrap();
            fs::write(sb.join("pids/700.stubborn"), "").unwrap();
            fs::write(sb.join("tmp/webapid_camev.sock"), "").unwrap();
            let _ = fs::remove_file(&log);
            let o = run_sb(sh, sb, &stop_p, false, &[], &[]);
            assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
            let t = fs::read_to_string(&log).unwrap();
            let pu = t.find("kill -TERM 600").unwrap();
            let ph = t.find("kill -TERM 500").unwrap();
            let phk = t.find("kill -KILL 500").unwrap();
            let pfl = t.find("ip -4 addr flush dev uap0").unwrap();
            let pdn = t.find("ifconfig uap0 down").unwrap();
            let pwt = t.find("kill -TERM 700").unwrap();
            let pwu = t.find("kill -USR1 700").unwrap();
            assert!(pu < ph && ph < phk && phk < pfl && pfl < pdn && pdn < pwt && pwt < pwu);
            assert!(!sb.join("var/run/hostapd.pid").exists());
            assert!(!sb.join("var/run/udhcpd.pid").exists());
            assert!(!sb.join("var/run/hostapd/uap0").exists());
            assert!(!sb.join("tmp/webapid_camev.sock").exists());
            assert!(t.contains("dm_w 0x50ac1050 0"));

            // :0050 timeout warns (does NOT match decoy col-3/st-01) and does NOT tear down SoftAP.
            fs::write(
                sb.join("proc/net/tcp"),
                "  sl  local_address rem_address   st\n\
                 0: 0100007F:C000 0100A8C0:0050 0A\n\
                 1: 00000000:0050 0200A8C0:C001 01\n",
            )
            .unwrap();
            let _ = fs::remove_file(sb.join("hap_cnt"));
            let _ = fs::remove_file(&log);
            let o = run_sb(
                sh,
                sb,
                &start_p,
                false,
                &["ap"],
                &[("FAIL_AWK_SANITIZE", "1")],
            );
            assert!(o.status.success());
            assert!(String::from_utf8_lossy(&o.stderr).contains("not listening yet"));
            assert!(sb.join("var/run/hostapd.pid").exists());
            assert!(!sb.join("tmp/hostapd.wifi.conf.tmp").exists());
            let t = fs::read_to_string(&log).unwrap();
            assert!(t.contains(&format!("-- {}/tmp/hostapd.conf", sb.display())));

            // udhcpd failure & dead hostapd fail-fast leave 0 orphans and 0 PID files.
            let _ = fs::remove_file(sb.join("hap_cnt"));
            let o = run_sb(
                sh,
                sb,
                &start_p,
                false,
                &["ap"],
                &[("FAIL_UDHCPD_SSD", "1")],
            );
            assert!(!o.status.success());
            assert!(!sb.join("pids/500").exists());
            assert!(!sb.join("var/run/hostapd.pid").exists());
            assert!(!sb.join("var/run/udhcpd.pid").exists());

            let _ = fs::remove_file(&log);
            let o = run_sb(sh, sb, &start_p, false, &["ap"], &[("HOSTAPD_DEAD", "1")]);
            assert!(!o.status.success());
            assert_eq!(
                fs::read_to_string(&log)
                    .unwrap()
                    .matches("usleep 100000")
                    .count(),
                0
            );

            // Monotonic DEADLINE_CS: T1=900 cs (3 steps of 300 cs) vs T2=1400 cs (5 steps).
            for (tier, exp_steps) in [("1", 3usize), ("2", 5usize)] {
                fs::write(sb.join("tmp/gr4_wifi_tier"), format!("{tier}\n")).unwrap();
                fs::write(sb.join("proc/uptime"), "10.00 10.00\n").unwrap();
                let _ = fs::remove_file(&log);
                let o = run_sb(
                    sh,
                    sb,
                    &start_p,
                    false,
                    &["ap"],
                    &[("HOSTAPD_NEVER_ENABLE", "1"), ("UPTIME_STEP_CS", "300")],
                );
                assert!(!o.status.success());
                let sleeps = fs::read_to_string(&log)
                    .unwrap()
                    .matches("usleep 100000")
                    .count();
                assert_eq!(sleeps, exp_steps, "{} T{tier} deadline", sh.name);
                assert!(!sb.join("pids/500").exists());
            }

            // Lockdir: stale dead PID reclaimed immediately; empty PID waits exact 10 x 50 ms.
            fs::create_dir_all(sb.join("tmp/gr4_wlan.lock")).unwrap();
            fs::write(sb.join("tmp/gr4_wlan.lock/pid"), "444\n").unwrap();
            let _ = fs::remove_file(&log);
            assert!(run_sb(sh, sb, &stop_p, false, &["ap"], &[])
                .status
                .success());
            assert_eq!(
                fs::read_to_string(&log)
                    .unwrap()
                    .matches("usleep 50000")
                    .count(),
                0
            );

            fs::create_dir_all(sb.join("tmp/gr4_wlan.lock")).unwrap();
            let _ = fs::remove_file(&log);
            assert!(run_sb(sh, sb, &stop_p, false, &["ap"], &[])
                .status
                .success());
            assert_eq!(
                fs::read_to_string(&log)
                    .unwrap()
                    .matches("usleep 50000")
                    .count(),
                10
            );

            // Empty PID filled by live holder after 3 retries is NOT reclaimed.
            fs::create_dir_all(sb.join("tmp/gr4_wlan.lock")).unwrap();
            fs::write(sb.join("lock_fill_after"), "3\n").unwrap();
            let o = run_sb(
                sh,
                sb,
                &start_p,
                false,
                &["ap"],
                &[("UPTIME_STEP_CS", "200")],
            );
            assert!(!o.status.success());
            assert_eq!(
                fs::read_to_string(sb.join("tmp/gr4_wlan.lock/pid"))
                    .unwrap()
                    .trim(),
                "901"
            );
            fs::remove_dir_all(sb.join("tmp/gr4_wlan.lock")).unwrap();
            fs::remove_file(sb.join("pids/901")).unwrap();

            // ble_enable: moal loaded -> polls uap0 (no 2s sleep), waits hciattach, 0 writes to 0x50ac1050.
            fs::write(sb.join("moal_loaded"), "").unwrap();
            let _ = fs::remove_dir_all(sb.join("sys/class/net/uap0"));
            fs::write(sb.join("uap0_after"), "2\n").unwrap();
            fs::write(sb.join("pids/800"), "").unwrap();
            fs::write(sb.join("pids/hciattach.list"), "800\n").unwrap();
            fs::write(sb.join("hci_after"), "2\n").unwrap();
            let _ = fs::remove_file(&log);
            let o = run_sb(sh, sb, &ble_p, false, &["1"], &[("FAB_CODE", "0x00000001")]);
            assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
            let t = fs::read_to_string(&log).unwrap();
            assert!(!t.contains("usleep 2000000"));
            assert!(t.contains("usleep 100000"));
            assert!(t.contains("bt_pwr_tsmc"));
            assert!(t.contains("killall hciattach"));
            assert!(!t.contains("dm_w 0x50ac1050"));

            // ble_enable: moal NOT loaded + lazy -> usleep 2000000 + GR4_WLAN_LOCKED=1 loader.
            fs::remove_file(sb.join("moal_loaded")).unwrap();
            fs::write(sb.join("tmp/gr4_iw612_lazy"), "").unwrap();
            fs::write(sb.join("pids/hciattach.list"), "800\n").unwrap();
            fs::write(sb.join("hci_after"), "3\n").unwrap();
            let _ = fs::remove_file(&log);
            let o = run_sb(sh, sb, &ble_p, false, &["1"], &[("FAB_CODE", "0x00000001")]);
            assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
            let t = fs::read_to_string(&log).unwrap();
            assert!(t.contains("usleep 2000000"));
            assert!(t.contains("insmod_moal locked=1"));
            assert!(t.contains("usleep 25000"));
            assert!(!t.contains("dm_w 0x50ac1050"));

            // Direct gr4_load_iw612.sh also wraps under lock (X2) without touching 0x50ac1050.
            fs::remove_file(sb.join("moal_loaded")).unwrap();
            let _ = fs::remove_file(&log);
            let o = run_sb(
                sh,
                sb,
                &sb.join("usr/bin/gr4_load_iw612.sh"),
                true,
                &[],
                &[],
            );
            assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
            let t = fs::read_to_string(&log).unwrap();
            assert!(t.contains("insmod_moal locked=1"));
            assert!(!t.contains("dm_w 0x50ac1050"));

            // Also execute gr4_wifi_lib.sh subcommands directly under `sh` (not via #!/bin/sh
            // shebang) so busybox ash itself runs start_wlan, stop_wlan, and ble_prep.
            let lib_p = sb.join("usr/bin/gr4_wifi_lib.sh");
            let _ = fs::remove_file(sb.join("hap_cnt"));
            assert!(run_sb(
                sh,
                sb,
                &lib_p,
                false,
                &["start_wlan", "ap"],
                &[("WEBAPID_LISTEN_ON_START", "1"), ("REAL_USLEEP_S", "0.005")],
            )
            .status
            .success());
            assert!(run_sb(sh, sb, &lib_p, false, &["stop_wlan", "ap"], &[])
                .status
                .success());
            assert!(run_sb(sh, sb, &lib_p, false, &["ble_prep", "1"], &[])
                .status
                .success());
            assert!(!sb.join("tmp/gr4_wlan.lock").exists());
        }

        // E. rc.local: standalone WIFI (MOAL_PID wait before netmgrd, /tmp/wlan_mode 0644)
        //    + UI -> BATT(T2) -> AF -> WIFI (X1, X3, X4, pre-/tmp/mounted ensure_lazy_webapid).
        {
            let td = tempfile::tempdir().expect("td");
            let sb = td.path();
            setup_sandbox(sb, None);
            let rc_p = sb.join("rc.local");
            write_exec(&rc_p, &sandbox_rewrite(&bundle.rc_solo, sb));
            let o = run_sb(
                sh,
                sb,
                &rc_p,
                true,
                &[],
                &[
                    ("DM_LM", "0x584C3447"),
                    ("DM_LF", "0x8C000000"),
                    ("MOAL_DELAY", "0.05"),
                ],
            );
            assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
            let t = wait_log_contains(
                &sb.join("trace.log"),
                &["insmod_moal", "stock_netmgrd", "usr/lib/gr4-wifi/webapid"],
            );
            assert!(t.find("insmod_moal").unwrap() < t.find("stock_netmgrd").unwrap());
            assert!(t.contains("libgr4_wifi_sock.so"));
            assert_eq!(
                fs::read_to_string(sb.join("tmp/wlan_mode")).unwrap(),
                "off\n"
            );
            assert_eq!(
                fs::metadata(sb.join("tmp/wlan_mode"))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o644
            );

            // Failed payload write must not publish GR4_WIFI_STATE magic.
            let _ = fs::remove_file(sb.join("trace.log"));
            let o = run_sb(
                sh,
                sb,
                &sb.join("usr/bin/gr4_wifi_lib.sh"),
                false,
                &["init"],
                &[
                    ("DM_LM", "0x584C3447"),
                    ("DM_LF", "0x8C000000"),
                    ("DM_FAIL_W", "0x50ac1048"),
                ],
            );
            assert!(o.status.success());
            let tf = fs::read_to_string(sb.join("trace.log")).unwrap();
            assert!(tf.contains("dm_w 0x50ac1044 0x7"));
            assert!(!tf.contains("dm_w 0x50ac1040"));

            // Late `restrict` written by camctld after early init disarms G4WF & removes tier file.
            let _ = fs::remove_file(sb.join("trace.log"));
            let _ = fs::remove_file(sb.join("tmp/camctld_ready"));
            fs::write(sb.join("tmp/startup_mode"), "normal\n").unwrap();
            let o = run_sb(
                sh,
                sb,
                &rc_p,
                true,
                &[],
                &[
                    ("DM_LM", "0x584C3447"),
                    ("DM_LF", "0x8C000000"),
                    ("CAMCTLD_RESTRICT", "1"),
                    ("REAL_USLEEP_S", "0.005"),
                ],
            );
            assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
            let tr = fs::read_to_string(sb.join("trace.log")).unwrap();
            assert!(tr.contains("dm_w 0x50ac1040 0x46573447"));
            assert!(tr.contains("dm_w 0x50ac1040 0\n"));
            assert!(!tr.contains("stock_netmgrd"));
            assert!(!sb.join("tmp/gr4_wifi_tier").exists());
        }

        for (label, lf, bf, pre_hostapd, exp_sys, exp_net, exp_bled, exp_web, exp_preload) in [
            // WF_TIER=0, BATT T2 eager (0x7eff, no 0x100): eco binaries, no LD_PRELOAD.
            (
                "wf0_batt_eager",
                "0x83300000",
                "0x00007EFF",
                false,
                "eco_both_sysmgrd",
                "eco_netmgrd",
                "usr/lib/gr4-eco/bled",
                Some("usr/lib/gr4-eco/webapid"),
                false,
            ),
            // WF_TIER=1, BATT T2 eager (0x6000): poll/sysmgrd, eco_netmgrd, stock bled, stock webapid + preload.
            (
                "wf1_batt_6000",
                "0x87300000",
                "0x00006000",
                false,
                "eco_poll_sysmgrd",
                "eco_netmgrd",
                "usr/bin/bled",
                Some("usr/bin/webapid"),
                true,
            ),
            // WF_TIER=2, BATT T2 eager (0x4000 only, no 0x2000): stock sysmgrd (X4), wifi webapid + preload.
            (
                "wf2_batt_4000",
                "0x8F300000",
                "0x00004000",
                false,
                "stock_sysmgrd",
                "stock_netmgrd",
                "usr/bin/bled",
                Some("usr/lib/gr4-wifi/webapid"),
                true,
            ),
            // WF_TIER=2, BATT T2 lazy (0x7fff), hostapd already alive pre-/tmp/mounted -> ensure_lazy_webapid spawns!
            (
                "wf2_lazy_race_alive",
                "0x8F300000",
                "0x00007FFF",
                true,
                "eco_poll_sysmgrd",
                "eco_netmgrd",
                "usr/bin/bled",
                Some("usr/lib/gr4-wifi/webapid"),
                true,
            ),
            // WF_TIER=2, BATT T2 lazy (0x7fff), no hostapd -> 0 webapid spawn.
            (
                "wf2_lazy_idle",
                "0x8F300000",
                "0x00007FFF",
                false,
                "eco_poll_sysmgrd",
                "eco_netmgrd",
                "usr/bin/bled",
                None,
                false,
            ),
        ] {
            let td = tempfile::tempdir().expect("td");
            let sb = td.path();
            setup_sandbox(sb, Some(&bundle.load_iw612));
            if pre_hostapd {
                fs::write(sb.join("var/run/hostapd.pid"), "500\n").unwrap();
                fs::write(sb.join("pids/500"), "").unwrap();
            }
            let rc_p = sb.join("rc.local");
            write_exec(&rc_p, &sandbox_rewrite(&bundle.rc_ui_batt_t2_af, sb));
            let o = run_sb(
                sh,
                sb,
                &rc_p,
                true,
                &[],
                &[
                    ("DM_LM", "0x584C3447"),
                    ("DM_LF", lf),
                    ("DM_BM", "0x54423447"),
                    ("DM_BF", bf),
                ],
            );
            assert!(
                o.status.success(),
                "{}/{label}: {}",
                sh.name,
                String::from_utf8_lossy(&o.stderr)
            );
            let mut needles = vec![exp_sys, exp_net, exp_bled];
            if let Some(w) = exp_web {
                needles.push(w);
            }
            let t = wait_log_contains(&sb.join("trace.log"), &needles);
            for n in &needles {
                assert!(t.contains(n), "{}/{label} missing {n} in:\n{t}", sh.name);
            }
            if let Some(w) = exp_web {
                let wline = t
                    .lines()
                    .find(|l| l.starts_with("run_app ") && l.contains(w))
                    .unwrap();
                assert_eq!(
                    wline.contains("libgr4_wifi_sock.so"),
                    exp_preload,
                    "{}/{label}: {wline}",
                    sh.name
                );
            } else {
                thread::sleep(Duration::from_millis(30));
                let t2 = fs::read_to_string(sb.join("trace.log")).unwrap();
                assert!(
                    !t2.contains("webapid"),
                    "{}/{label} unexpected spawn:\n{t2}",
                    sh.name
                );
            }
            if label == "wf2_lazy_race_alive" {
                // Only init wrote 0x50ac1050 once; ensure_lazy_webapid never touches it.
                assert_eq!(t.matches("dm_w 0x50ac1050").count(), 1);
                // Re-running ensure_lazy_webapid while webapid is alive does not duplicate.
                let o2 = run_sb(
                    sh,
                    sb,
                    &sb.join("usr/bin/gr4_wifi_lib.sh"),
                    false,
                    &["ensure_lazy_webapid"],
                    &[],
                );
                assert!(o2.status.success());
                thread::sleep(Duration::from_millis(30));
                let t2 = fs::read_to_string(sb.join("trace.log")).unwrap();
                assert_eq!(t2.matches("usr/lib/gr4-wifi/webapid").count(), 1);
                assert_eq!(t2.matches("dm_w 0x50ac1050").count(), 1);
            }
            if label == "wf0_batt_eager" {
                assert!(!sb.join("tmp/wlan_mode").exists());
                assert!(!sb.join("tmp/gr4_wifi_tier").exists());
            }
        }

        // F. BATT(T1, poll_coalesce=false) + WIFI: writes /tmp/gr4_webapid_bin when WF_TIER>=1,
        //    omits it when WF_TIER==0.
        if full_matrix {
            for (lf, expect_bin) in [("0x81000000", false), ("0x8D000000", true)] {
                let td = tempfile::tempdir().expect("td");
                let sb = td.path();
                setup_sandbox(sb, None);
                let rc_p = sb.join("rc.local");
                write_exec(&rc_p, &sandbox_rewrite(&bundle.rc_batt_t1, sb));
                let o = run_sb(
                    sh,
                    sb,
                    &rc_p,
                    true,
                    &[],
                    &[
                        ("DM_LM", "0x584C3447"),
                        ("DM_LF", lf),
                        ("DM_BM", "0x54423447"),
                        ("DM_BF", "0x000003FF"),
                    ],
                );
                assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
                assert_eq!(sb.join("tmp/gr4_webapid_bin").exists(), expect_bin);
            }

            // G. stop_wlan before /tmp/mounted prevents delayed webapid spawn.
            {
                let td = tempfile::tempdir().expect("td");
                let sb = td.path();
                setup_sandbox(sb, None);
                let start_p = sb.join("usr/bin/start_wlan.sh");
                let stop_p = sb.join("usr/bin/stop_wlan.sh");
                write_exec(&start_p, &sandbox_rewrite(&bundle.start_wlan, sb));
                write_exec(&stop_p, &sandbox_rewrite(&bundle.stop_wlan, sb));
                fs::write(sb.join("tmp/gr4_wifi_tier"), "2\n").unwrap();
                fs::write(sb.join("tmp/gr4_webapid_lazy"), "info\n").unwrap();
                fs::write(sb.join("tmp/hostapd.conf"), "interface=uap0\n").unwrap();
                fs::remove_file(sb.join("tmp/mounted")).unwrap();
                assert!(run_sb(
                    sh,
                    sb,
                    &start_p,
                    false,
                    &["ap"],
                    &[("REAL_USLEEP_S", "0.02")]
                )
                .status
                .success());
                assert!(run_sb(sh, sb, &stop_p, false, &["ap"], &[])
                    .status
                    .success());
                fs::write(sb.join("tmp/mounted"), "").unwrap();
                thread::sleep(Duration::from_millis(80));
                let t = fs::read_to_string(sb.join("trace.log")).unwrap();
                assert!(!t.contains("run_app "), "orphaned webapid:\n{t}");
            }

            // H. Real concurrent start_wlan / stop_wlan / ble_enable mutual exclusion.
            {
                let td = tempfile::tempdir().expect("td");
                let sb = td.path();
                setup_sandbox(sb, Some(&bundle.load_iw612));
                let start_p = sb.join("usr/bin/start_wlan.sh");
                let stop_p = sb.join("usr/bin/stop_wlan.sh");
                let ble_p = sb.join("usr/bin/ble_enable.sh");
                write_exec(&start_p, &sandbox_rewrite(&bundle.start_wlan, sb));
                write_exec(&stop_p, &sandbox_rewrite(&bundle.stop_wlan, sb));
                write_exec(&ble_p, &sandbox_rewrite(&bundle.ble_enable, sb));
                fs::write(sb.join("tmp/gr4_wifi_tier"), "2\n").unwrap();
                fs::write(sb.join("tmp/hostapd.conf"), "interface=uap0\n").unwrap();
                fs::write(sb.join("moal_loaded"), "").unwrap();
                // Instrument `ip` too so stop_wlan shares the same critical-section check.
                write_exec(
                    &sb.join("mockbin/ip"),
                    "#!/bin/sh\n\
                     if ! mkdir \"$SB/cs_active\" 2>/dev/null; then echo OVERLAP >> \"$SB/cs_overlap\"; fi\n\
                     sleep 0.03\n\
                     rmdir \"$SB/cs_active\" 2>/dev/null || true\n",
                );
                let spawn_one = |p: &Path, arg: &str| {
                    let mut c = Command::new(sh.prog);
                    c.args(sh.args)
                        .arg(p)
                        .arg(arg)
                        .env("SB", sb)
                        .env("MOCK_LOG", sb.join("trace.log"))
                        .env("CS_CHECK", "1")
                        .env("REAL_KILL_LOCK", "1")
                        .env("REAL_USLEEP_S", "0.01")
                        .env("FAB_CODE", "0x00000001");
                    c.spawn().expect("spawn")
                };
                let mut kids = vec![
                    spawn_one(&start_p, "ap"),
                    spawn_one(&start_p, "ap"),
                    spawn_one(&stop_p, "ap"),
                    spawn_one(&ble_p, "1"),
                ];
                for k in &mut kids {
                    assert!(k.wait().expect("wait").success());
                }
                assert!(
                    !sb.join("cs_overlap").exists(),
                    "{}: concurrent lock overlap detected!",
                    sh.name
                );
                assert!(!sb.join("tmp/gr4_wlan.lock").exists());
                assert!(sb
                    .join("tmp/gr4_wlan.lock.gate")
                    .symlink_metadata()
                    .is_err());
                assert!(!sb.join("tmp/gr4_wlan.lock.gate.reap").exists());
            }
        }
    }
}

#[test]
fn synthetic_initfs_dash_and_ash_execution() {
    let mut fab = String::from("if [ \"$FAB_CODE\" = \"0x00000001\" ]; then\n");
    for i in 0..STOCK_RC_LOCAL_MOAL_BRANCHES {
        fab.push_str(&format!(
            "    if [ \"$REGION_CODE\" = \"0x{i:08x}\" ]; then\n\
             \x20       touch /tmp/support_5g\n\
             \x20       iw reg set US\n\
             \x20       iw reg reload\n\
             \x20       iw reg get\n\
             \x20       insmod /lib/modules/$KERNEL_VERSION/extra/mlan.ko\n\
             \x20       insmod /lib/modules/$KERNEL_VERSION/extra/moal.ko mod_para=nxp/wifi_mod_para.conf &\n\
             \x20   fi\n"
        ));
    }
    fab.push_str("fi\n");
    let rc = format!(
        "#!/bin/sh -e\n\
         ENABLE_GET_BT_MODULE_SLEEPING=1\n\
         stty -F /dev/ttyUSI1 115200\n\
         MOD_REVISIONS=/etc/revisions\n\
         for f in `ls $MOD_REVISIONS`; do\n\
         \x20   logger -t version `cat $MOD_REVISIONS/$f`\n\
         done\n\
         echo 425 > /sys/class/gpio/export\n\
         REGION_CODE=0x00000000\n\
         export FAB_CODE=0x00000001\n\
         KERNEL_VERSION=$(uname -r)\n\
         {fab}\
         CAMCTLD_LOG=info /usr/bin/run_app /usr/bin/camctld -w &\n\
         until [ -f \"/tmp/camctld_ready\" ]; do usleep 100000; done\n\
         /usr/bin/run_app /usr/bin/usbd &\n\
         SYSMGRD_LOG=info sysmgrd &\n\
         MODE=`cat /tmp/startup_mode`\n\
         if [ \"$MODE\" = \"restrict\" ]; then\n\
         \x20   exit 0\n\
         fi\n\
         NETMGRD_LOG=info netmgrd &\n\
         wait %1\n\
         BLESRVD_LOG=info /usr/bin/run_app /usr/bin/bled &\n\
         until [ -f \"/tmp/mounted\" ]; do usleep 100000; done\n\
         WEBAPID_LOG_LEVEL=info /usr/bin/run_app /usr/bin/webapid &\n\
         until [ -e \"/dev/mtp_usb\" ]; do usleep 100000; done\n\
         MTPD_LOG_LEVEL=info /usr/bin/run_app /usr/bin/mtpd &\n\
         exit 0\n"
    );
    let start = "\
#!/bin/sh
MODE=$1
HOSTAPD_CONF=/tmp/hostapd.conf
if [ \"$MODE\" = \"sta\" ]; then
    exit 1
else
    if ! start-stop-daemon -x /usr/sbin/hostapd -p /var/run/hostapd.pid -b -m -o -S -- $HOSTAPD_CONF; then
        exit 1
    fi
    ifconfig uap0 192.168.0.1 netmask 255.255.255.0
    if ! start-stop-daemon -x /usr/sbin/udhcpd -p /var/run/udhcpd.pid -m -o -S -- -S -a 0; then
        exit 1
    fi
    ap_started=1
    if [ \"$ap_started\" != 1 ]; then
        echo \"wlan ap mode start timeout\"
        exit 1
    fi
fi
";
    let stop = "\
#!/bin/sh
MODE=$1
if [ $MODE = \"sta\" ]; then
    exit 1
else
    start-stop-daemon -x /usr/sbin/udhcpd -p /var/run/udhcpd.pid -o -K
    start-stop-daemon -x /usr/sbin/hostapd -p /var/run/hostapd.pid -o -K
    ifconfig uap0 down
    hostapd_stopped=1
    if [ \"$hostapd_stopped\" != 1 ]; then
        echo \"cannot stop hostapd\"
        exit 1
    fi
fi
";
    let ble = "\
#!/bin/sh
IS_RELOAD_REQUIRED=\"$1\"
if [ \"$IS_RELOAD_REQUIRED\" != \"0\" ]; then
    echo -n 1b000000.mmc > /sys/bus/platform/drivers/sdhci-milbeaut/unbind
    echo -n 1b000000.mmc > /sys/bus/platform/drivers/sdhci-milbeaut/bind

    usleep 2000000
fi

hciattach /dev/ttyUSI1 any 115200 flow
if [ \"$FAB_CODE\" = \"0x00000001\" ]; then
    /lib/firmware/nxp/bt_power_config_ALL.sh
elif [ \"$FAB_CODE\" = \"0x00000010\" ]; then
    /lib/firmware/nxp/umc_bt_power_config_ALL.sh
else
    exit 1
fi
killall hciattach
";
    let bundle = build_bundle(
        rc.as_bytes(),
        start.as_bytes(),
        stop.as_bytes(),
        ble.as_bytes(),
        false,
    );
    verify_bundle_in_shells(&bundle, true);
}

// --- Real-v1.21 firmware tests (gated on GR_FW_DIR) ---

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

fn patch_all_4_pillars(stock: &[u8]) -> Vec<u8> {
    let mut out = stock.to_vec();
    let rv_off = (GR4_RECOVERY_VENEERS_VA - GR4_V121_RTOS_BASE_VA) as usize;
    out[rv_off..rv_off + GR4_RECOVERY_VENEERS_BYTES.len()]
        .copy_from_slice(&GR4_RECOVERY_VENEERS_BYTES);
    let goff = GR4_BOOT_GATE_HUNK.rtos_offset();
    assert_eq!(&out[goff..goff + 4], &GR4_BOOT_GATE_HUNK.expected_stock);
    out[goff..goff + 4].copy_from_slice(&GR4_BOOT_GATE_HUNK.replacement);
    apply_ui_hunks(&mut out, &GR4_UI_HUNKS).expect("apply UI");
    for h in &GR4_BATT_HUNKS {
        let off = h.rtos_offset();
        assert_eq!(&out[off..off + 4], &h.expected_stock);
        out[off..off + 4].copy_from_slice(&h.replacement);
    }
    apply_wifi_hunks(&mut out, &GR4_WIFI_HUNKS).expect("apply WIFI");
    out
}

fn decode_arm_b_target(va: u32, word: u32) -> Option<u32> {
    if (word & 0x0e00_0000) != 0x0a00_0000 {
        return None;
    }
    let mut imm = (word & 0x00ff_ffff) as i32;
    if (imm & 0x0080_0000) != 0 {
        imm -= 0x0100_0000;
    }
    Some(va.wrapping_add(8).wrapping_add((imm << 2) as u32))
}

#[test]
fn uc_wf_00_real_v121_image_fences_mmu_and_25_fw_files() {
    let Some((root, _)) = resolve_fw_paths() else {
        return;
    };
    let full = load_real_full().unwrap();
    let packed = root.join("gr4").join("fwdc248b.bin");
    if packed.is_file() {
        assert_eq!(
            sha256_hex(&fs::read(&packed).unwrap()),
            GR4_V121_FWDC248B_SHA256
        );
    }

    let rtos = stock_rtos_slice(full);
    assert_eq!(sha256_hex(rtos), GR4_V121_RTOS_SHA256);
    let ioff = GR4_V121_INITFS_FULL_OFFSET as usize;
    assert_eq!(
        sha256_hex(&full[ioff..ioff + GR4_V121_INITFS_SIZE as usize]),
        GR4_V121_INITFS_SHA256
    );

    // All 11 non-RTOS/non-INITFS partitions match pinned SHA-256s.
    let parsed = parse_partitions(full).expect("parse partitions");
    let mut fenced_checked = 0usize;
    for (entry, pin) in parsed.entries.iter().zip(STOCK_V121_PARTITIONS.iter()) {
        if !matches!(entry.kind, PartitionKind::Rtos | PartitionKind::InitFs) {
            assert!(pin.fenced);
            let slice = &full[entry.payload_offset..entry.payload_offset + entry.payload_len];
            assert_eq!(sha256_hex(slice), pin.sha256);
            fenced_checked += 1;
        }
    }
    assert_eq!(fenced_checked, GR4_WIFI_FENCED_PARTITIONS.len());

    // L1 MMU descriptors & CRT zero-tail.
    let r_u32 = |va: u32| {
        let o = (va - GR4_V121_RTOS_BASE_VA) as usize;
        u32::from_le_bytes([rtos[o], rtos[o + 1], rtos[o + 2], rtos[o + 3]])
    };
    assert_eq!(r_u32(0x5300_5428), 0x50a1_4c22); // 0x50a AP=3 RW, Shareable, NC
    assert_eq!(r_u32(0x5300_5510), 0x5441_c826); // 0x544 AP=6 RO, XN=0
    let lma_off = (CFW_KILLSW_LMA_VA - GR4_V121_RTOS_BASE_VA) as usize;
    assert_eq!(
        &rtos[lma_off..lma_off + CFW_KILLSW_LEN],
        &[0u8; CFW_KILLSW_LEN]
    );

    // All 4 stock hook words & full offsets.
    for h in &GR4_WIFI_HUNKS {
        assert_eq!(
            &full[h.full_offset()..h.full_offset() + 4],
            &h.expected_stock
        );
        assert_eq!(sha256_hex(&h.expected_stock), h.expected_stock_sha256);
    }

    // Mutual-exclusion proof: WF-RT-T1-01 and WF-RT-T1-03 never both run on one OnTick.
    for (s, e) in [(0x5326_11dc, 0x5326_1258), (0x5326_134c, 0x5326_1360)] {
        let mut va = s;
        while va <= e {
            if let Some(tgt) = decode_arm_b_target(va, r_u32(va)) {
                assert!(
                    !(0x5326_125c..=0x5326_1288).contains(&tgt),
                    "branch {va:#x} -> {tgt:#x} breaks OnTick mutual exclusion"
                );
            }
            va += 4;
        }
    }
    assert_eq!(
        decode_arm_b_target(0x5326_1360, r_u32(0x5326_1360)),
        Some(0x5326_11f0)
    );
    assert_eq!(
        decode_arm_b_target(0x5326_1258, r_u32(0x5326_1258)),
        Some(0x5326_1148)
    );

    // gr-fw apply_rtos_patches co-installs boot_gate + UI + BATT + WIFI cleanly.
    let ps = build_combined_rtos_patchset();
    let (patched, layout) = apply_rtos_patches(rtos, &ps).expect("apply_rtos_patches");
    assert_eq!(patched.len(), layout.target_rtos_len);
    let woff = (GR4_WIFI_RO_EXT_VA - GR4_V121_RTOS_BASE_VA) as usize;
    assert_eq!(
        &patched[woff..woff + GR4_WIFI_CAVE_BYTES.len()],
        &GR4_WIFI_CAVE_BYTES[..]
    );

    // All 25 fenced lib/firmware/* files intact, 0 extra files.
    let rootfs = root.join("gr4_rootfs");
    verify_fenced_firmware_dir(&rootfs).expect("25 fenced lib/firmware files");
}

#[test]
fn uc_wf_01_real_v121_all_4_hooks_off_and_on() {
    let Some(full) = load_real_full() else { return };
    let patched = patch_all_4_pillars(stock_rtos_slice(full));
    let mut emu = Emu::new(Some(&patched));
    verify_all_4_hooks_matrix(&mut emu);
}

#[test]
fn uc_wf_02_real_v121_ontick_setwlan_isapo_and_batt_ui_interaction() {
    let Some(full) = load_real_full() else { return };
    let patched = patch_all_4_pillars(stock_rtos_slice(full));
    let mut emu = Emu::new(Some(&patched));

    let asm_obj = OBJ_BASE + 0x100;
    let mgr = OBJ_BASE + 0x200;
    let sys_data = OBJ_BASE + 0x300;
    let frame_fp = STACK_TOP - 0x40;
    let frame_sp = STACK_TOP - 0x100;
    emu.w32(mgr + 4, sys_data);

    // 1. Real HTCommState::SetWlan(1) stores raw 1 @ 0x550a_22e9 but collapses prop arg to 0.
    emu.w32(STOCK_HTCOMM_GUARD_VA, 1);
    emu.clear_bps();
    emu.set_bp(STOCK_VA_GET_SYS_DATA_MGR);
    emu.set_bp(VA_SYS_SET_WLAN_PROP);
    emu.set_reg(RegisterARM::R0, STOCK_HTCOMM_OBJ_VA);
    emu.set_reg(RegisterARM::R1, 1);
    emu.set_reg(RegisterARM::SP, STACK_TOP);
    emu.set_reg(RegisterARM::LR, RETURN_VA);
    let mut published = None;
    emu.run_until(VA_HTCOMM_SET_WLAN, RETURN_VA, 200, |e, bp| {
        match bp {
            STOCK_VA_GET_SYS_DATA_MGR => e.set_reg(RegisterARM::R0, mgr),
            VA_SYS_SET_WLAN_PROP => published = Some(e.reg(RegisterARM::R1)),
            _ => unreachable!(),
        }
        Some(e.reg(RegisterARM::LR))
    });
    assert_eq!(emu.r8(STOCK_HTCOMM_RAW_WLAN_VA), 1);
    assert_eq!(published, Some(0));

    // 2. Real OnTick Sleep path (0x5326_11c0..0x5326_1258) with BATT (BT-T1-04 10 s cap
    //    + BT-T1-08 1000 ms timer) + UI + WIFI co-installed.
    let run_sleep_until_fire = |e: &mut Emu<'_>, wifi_on: bool| -> u32 {
        let mut flags =
            CFW_FLAG_MASTER_ARMED | CFW_FLAG_INSTANT_UI_DEFAULT | CFW_FLAG_BATTERY_DEFAULT;
        if wifi_on {
            flags |= CFW_FLAG_WIFI_DEFAULT;
        }
        e.set_killsw(CFW_BOOT_MAGIC, flags, 0);
        e.write_bytes(
            GR4_BATT_STATE_VA,
            &Gr4BattState::armed_default(BT_F_DEFAULT_MASK).to_le_bytes(),
        );
        e.w32(GR4_UI_STATE_VA, GR4_UI_STATE_MAGIC);
        e.w32(GR4_UI_STATE_VA + 4, GR4_UI_FLAGS_DEFAULT);
        e.set_wifi_state(Gr4WifiState::armed_default(WF_F_T1_T2_MASK));
        e.write_bytes(asm_obj, &[0u8; 0x80]); // in_sleep=0, idle_ts=0, [0x42]=0
        e.w32(STOCK_HTCOMM_GUARD_VA, 1);
        e.w8(STOCK_HTCOMM_RAW_WLAN_VA, 1);

        e.clear_bps();
        for va in [
            STOCK_VA_ASM_CAN_ENTER_SLEEP,
            VA_GET_APP_MODELS,
            VA_GET_USER_DATA,
            VA_UD_GET_SLEEP_SEC,
            VA_ASM_ENTER_SLEEP,
            VA_ASM_HAS_IMU_MOVED,
            VA_ASM_IS_MONPS_EN,
            VA_ASM_START_TIMER,
            STOCK_VA_GET_SYS_DATA_MGR,
            VA_GET_LEVEL_ROLL,
            VA_GET_LEVEL_PITCH,
            STOCK_VA_GET_TICK,
        ] {
            e.set_bp(va);
        }

        for sec in 1u32..=100 {
            let now_ms = u64::from(sec) * 1000;
            e.w64(frame_fp - 52, now_ms);
            e.set_reg(RegisterARM::R4, asm_obj);
            e.set_reg(RegisterARM::R11, frame_fp);
            e.set_reg(RegisterARM::SP, frame_sp);
            let mut slept = false;
            let mut timer_ms = None;
            e.run_until(0x5326_11c0, 0x5326_1258, 2000, |u, bp| {
                match bp {
                    STOCK_VA_ASM_CAN_ENTER_SLEEP => u.set_reg(RegisterARM::R0, 1),
                    VA_GET_APP_MODELS | VA_GET_USER_DATA => u.set_reg(RegisterARM::R0, OBJ_BASE),
                    VA_UD_GET_SLEEP_SEC => u.set_reg(RegisterARM::R0, 30), // BATT caps -> 10 s
                    VA_ASM_ENTER_SLEEP => slept = true,
                    VA_ASM_HAS_IMU_MOVED | VA_ASM_IS_MONPS_EN | VA_GET_LEVEL_ROLL
                    | VA_GET_LEVEL_PITCH => u.set_reg(RegisterARM::R0, 0),
                    VA_ASM_START_TIMER => timer_ms = Some(u.reg(RegisterARM::R1)),
                    STOCK_VA_GET_SYS_DATA_MGR => u.set_reg(RegisterARM::R0, mgr),
                    STOCK_VA_GET_TICK => {
                        let dst = u.reg(RegisterARM::R0);
                        u.w64(dst, now_ms);
                    }
                    _ => unreachable!(),
                }
                Some(u.reg(RegisterARM::LR))
            });
            assert_eq!(timer_ms, Some(1000), "BT-T1-08 must preserve 1000 ms tick");
            if slept {
                return sec;
            }
        }
        panic!("sleep never fired");
    };
    // BATT ON + WIFI OFF: fires at t=11 s (BT-T1-04 10 s cap, strict >).
    assert_eq!(run_sleep_until_fire(&mut emu, false), 11);
    // BATT ON + WIFI ON: 60 s grace refreshes idle_ts to 60_000, then 10 s cap -> t=71 s!
    assert_eq!(run_sleep_until_fire(&mut emu, true), 71);

    // 3. Real OnTick APO branch (0x5326_1268..0x5326_1214) through real IsApoAllowed (0x5326_07a0).
    let run_apo_tick = |e: &mut Emu<'_>, now_ms: u64, wlan_state: u32| -> bool {
        e.clear_bps();
        for va in [
            VA_GET_APP_MODELS,
            VA_GET_EVENT_MODEL,
            VA_GET_USER_DATA,
            VA_GET_USB_MODEL,
            VA_UD_GET_APO_SEC,
            VA_USB_IS_BUSY,
            STOCK_VA_GET_SYS_DATA_MGR,
            STOCK_VA_GET_WLAN_STATE,
            STOCK_VA_ASM_CAN_ENTER_APO,
            VA_ASM_GET_APO_MS,
            VA_POST_APP_EVENT,
            STOCK_VA_GET_TICK,
        ] {
            e.set_bp(va);
        }
        e.w64(frame_fp - 52, now_ms);
        e.set_reg(RegisterARM::R4, asm_obj);
        e.set_reg(RegisterARM::R11, frame_fp);
        e.set_reg(RegisterARM::SP, frame_sp);
        let mut apo_posted = false;
        e.run_until(0x5326_1268, 0x5326_1214, 2000, |u, bp| {
            match bp {
                VA_GET_APP_MODELS | VA_GET_EVENT_MODEL | VA_GET_USER_DATA | VA_GET_USB_MODEL => {
                    u.set_reg(RegisterARM::R0, OBJ_BASE);
                }
                VA_UD_GET_APO_SEC => u.set_reg(RegisterARM::R0, 180),
                VA_USB_IS_BUSY => u.set_reg(RegisterARM::R0, 0),
                STOCK_VA_GET_SYS_DATA_MGR => u.set_reg(RegisterARM::R0, mgr),
                STOCK_VA_GET_WLAN_STATE => u.set_reg(RegisterARM::R0, wlan_state),
                STOCK_VA_ASM_CAN_ENTER_APO => u.set_reg(RegisterARM::R0, 1),
                VA_ASM_GET_APO_MS => {
                    u.set_reg(RegisterARM::R0, 180_000);
                    u.set_reg(RegisterARM::R1, 0);
                }
                VA_POST_APP_EVENT => {
                    assert_eq!(u.reg(RegisterARM::R1), 0x179);
                    apo_posted = true;
                }
                STOCK_VA_GET_TICK => {
                    let dst = u.reg(RegisterARM::R0);
                    u.w64(dst, now_ms);
                }
                _ => unreachable!(),
            }
            Some(u.reg(RegisterARM::LR))
        });
        apo_posted
    };

    // 3a. MobileAppGuideController unique_apo=1 bypass: OFF fires APO, ON suppresses + refreshes.
    emu.write_bytes(asm_obj, &[0u8; 0x80]);
    emu.w8(asm_obj + 0x38, 1);
    emu.set_killsw(0, 0, 0);
    assert!(run_apo_tick(&mut emu, 200_000, 2));

    emu.write_bytes(asm_obj, &[0u8; 0x80]);
    emu.w8(asm_obj + 0x38, 1);
    emu.set_killsw(CFW_BOOT_MAGIC, CFW_WF_T2_ARM_MASK, 0);
    emu.set_wifi_state(Gr4WifiState::armed_default(WF_F_T1_T2_MASK));
    assert!(!run_apo_tick(&mut emu, 200_000, 2));
    assert_eq!(emu.r64(asm_obj + 0x20), 200_000);
    assert_eq!(emu.get_wifi_state().prev_raw(), 2);

    // 3b. Stale idle_ts race (unique_apo=0, 2 -> 0 before AppEvent 0x13e).
    emu.write_bytes(asm_obj, &[0u8; 0x80]);
    emu.w8(STOCK_HTCOMM_RAW_WLAN_VA, 0);
    emu.set_killsw(0, 0, 0);
    assert!(!run_apo_tick(&mut emu, 199_000, 2));
    assert_eq!(emu.r64(asm_obj + 0x20), 0); // stale!
    assert!(run_apo_tick(&mut emu, 200_000, 0)); // immediate APO!

    emu.write_bytes(asm_obj, &[0u8; 0x80]);
    emu.set_killsw(CFW_BOOT_MAGIC, CFW_WF_T2_ARM_MASK, 0);
    emu.set_wifi_state(Gr4WifiState::armed_default(WF_F_T1_T2_MASK));
    assert!(!run_apo_tick(&mut emu, 199_000, 2));
    assert_eq!(emu.r64(asm_obj + 0x20), 199_000);
    assert!(!run_apo_tick(&mut emu, 200_000, 0));

    // 3c. 2 -> 1 reconnect after IsApoAllowed latched prev_raw=2 grants exact 30 ticks.
    emu.set_wifi_state(Gr4WifiState::armed_default(WF_F_T1_T2_MASK));
    assert!(!run_apo_tick(&mut emu, 1_000, 2));
    emu.w8(STOCK_HTCOMM_RAW_WLAN_VA, 1);
    for s in 1u64..=30 {
        assert!(!run_apo_tick(&mut emu, 1_000 + s * 1_000, 0));
        assert_eq!(emu.r64(asm_obj + 0x20), 1_000 + s * 1_000);
    }
    assert!(!run_apo_tick(&mut emu, 32_000, 0));
    assert_eq!(emu.r64(asm_obj + 0x20), 31_000); // tick 31 stopped refreshing idle_ts
}

#[test]
fn uc_wf_03_real_v121_wait_response_and_boot_gate() {
    let Some(full) = load_real_full() else { return };
    let patched = patch_all_4_pillars(stock_rtos_slice(full));
    let mut emu = Emu::new(Some(&patched));

    let ipc_obj = OBJ_BASE + 0x500;
    let msg_obj = OBJ_BASE + 0x600;
    let fp = STACK_TOP - 0x40;
    let sp = STACK_TOP - 0x100;
    emu.set_wifi_state(Gr4WifiState::armed_default(WF_F_T1_T2_MASK));

    for (flags, fault, cmd, exp_tmo) in [
        (0, 0, 1u32, 10_000u32),
        (0, 0, 14, 15_000),
        (CFW_WF_T1_ARM_MASK, 0, 1, 10_000),
        (CFW_WF_T2_ARM_MASK, CFW_FLAG_WIFI_T2, 1, 10_000),
        (CFW_WF_T2_ARM_MASK, 0, 1, 15_000),
        (CFW_WF_T2_ARM_MASK, 0, 14, 15_000),
    ] {
        emu.set_killsw(if flags == 0 { 0 } else { CFW_BOOT_MAGIC }, flags, fault);
        emu.clear_bps();
        emu.set_bp(VA_IPC_MSG_GET_CMD);
        emu.set_bp(STOCK_VA_EVFLAG_WAIT);
        emu.set_reg(RegisterARM::R1, msg_obj);
        emu.set_reg(RegisterARM::R6, 0);
        emu.set_reg(RegisterARM::R7, ipc_obj);
        emu.set_reg(RegisterARM::R11, fp);
        emu.set_reg(RegisterARM::SP, sp);
        let mut seen = None;
        emu.run_until(0x535f_38f4, 0x535f_3940, 200, |e, bp| {
            match bp {
                VA_IPC_MSG_GET_CMD => e.set_reg(RegisterARM::R0, cmd),
                STOCK_VA_EVFLAG_WAIT => {
                    seen = Some(e.snapshot_call(bp).args);
                    e.set_reg(RegisterARM::R0, 1);
                }
                _ => unreachable!(),
            }
            Some(e.reg(RegisterARM::LR))
        });
        let exp_mask = emu.r32(VA_IPC_MASK_TABLE + cmd * 4);
        assert_eq!(seen, Some([ipc_obj + 52, exp_mask, fp - 44, exp_tmo]));
    }

    verify_boot_gate_wifi_cases(&mut emu, true);
}

#[test]
fn uc_wf_04_real_v121_webapid_and_bled_thumb2() {
    let Some((root, _)) = resolve_fw_paths() else {
        return;
    };
    let rootfs = root.join("gr4_rootfs");

    // 1. Side-by-side webapid (WF-LX-T2-01): 0x4e5cc 5 -> 15 s, 0x4f028 stays 100 ms.
    let stock_web = fs::read(rootfs.join("usr/bin/webapid")).expect("read webapid");
    let wifi_web = build_webapid_wifi(&stock_web, true).expect("build_webapid_wifi");
    let diffs: Vec<usize> = (0..stock_web.len())
        .filter(|&i| stock_web[i] != wifi_web[i])
        .collect();
    assert_eq!(diffs, vec![0x4e5cc]);
    let poll = &WEBAPID_POLL_SITES[0];
    assert_eq!(
        &wifi_web[poll.offset..poll.offset + poll.expected_stock.len()],
        poll.expected_stock
    );
    for (img, exp_step) in [(&stock_web, 5u32), (&wifi_web, 15u32)] {
        let mut uc = Unicorn::new(Arch::ARM, Mode::THUMB | Mode::LITTLE_ENDIAN).expect("thumb");
        uc.ctl_set_cpu_model(ArmCpuModel::CORTEX_A7 as i32)
            .expect("a7");
        let base = 0x0010_0000u64;
        uc.mem_map(base, 0x000d_0000, Prot::READ | Prot::EXEC)
            .expect("map web");
        uc.mem_write(base, &img[..0xc8220]).expect("write web");
        uc.mem_map(0x2000_0000, 0x1000, Prot::READ | Prot::WRITE)
            .expect("map sp");
        uc.reg_write(RegisterARM::SP, 0x2000_0800).expect("sp");
        uc.emu_start(base + 0x4e5cc + 1, base + 0x4e5d0, 0, 8)
            .expect("run 0x4e5cc");
        let mut b = [0u8; 4];
        uc.mem_read(0x2000_0848, &mut b).expect("read step_");
        assert_eq!(u32::from_le_bytes(b), exp_step);

        uc.emu_start(base + 0x4f028 + 1, base + 0x4f030, 0, 8)
            .expect("run 0x4f028");
        assert_eq!(uc.reg_read(RegisterARM::R11).unwrap() as u32, 0x05f5_e100);
    }

    // 2. Real bled (100% stock selected when WF_TIER >= 1) vs eco bled side-by-side:
    //    inotify_add_watch("/tmp/wlan_mode", IN_MODIFY=2) at 0x2fe3c..0x2fe62.
    let stock_bled = fs::read(rootfs.join("usr/bin/bled")).expect("read bled");
    let eco_bled = build_bled_eco(&stock_bled, true).expect("build_bled_eco");
    for (img, exp_poll_ns) in [(&stock_bled, 0x05f5_e100u32), (&eco_bled, 0x1dcd_6500u32)] {
        let mut uc = Unicorn::new(Arch::ARM, Mode::THUMB | Mode::LITTLE_ENDIAN).expect("thumb");
        uc.ctl_set_cpu_model(ArmCpuModel::CORTEX_A7 as i32)
            .expect("a7");
        let base = 0x0010_0000u64;
        uc.mem_map(base, 0x000b_0000, Prot::READ | Prot::EXEC)
            .expect("map bled");
        uc.mem_write(base, &img[..0xa1894]).expect("write bled");
        uc.mem_map(0x2000_0000, 0x1000, Prot::READ | Prot::WRITE)
            .expect("map sp");
        uc.reg_write(RegisterARM::SP, 0x2000_0800).expect("sp");
        uc.reg_write(RegisterARM::R11, 12).expect("inotify fd");

        // Run up to blx inotify_add_watch@PLT (0x2fe46).
        uc.emu_start(base + 0x2fe3c + 1, base + 0x2fe46, 0, 16)
            .expect("run to blx");
        assert_eq!(uc.reg_read(RegisterARM::R0).unwrap(), 12);
        assert_eq!(uc.reg_read(RegisterARM::R2).unwrap(), 2); // IN_MODIFY
        let path_va = uc.reg_read(RegisterARM::R1).unwrap();
        let raw = uc.mem_read_as_vec(path_va, 16).expect("read path");
        assert!(raw.starts_with(b"/tmp/wlan_mode\0"));

        // ENOENT (-1) -> branches to 0x30240 fail path with wd = -1.
        uc.reg_write(RegisterARM::R0, 0xffff_ffff).expect("r0=-1");
        uc.emu_start(base + 0x2fe4a + 1, base + 0x30240, 0, 8)
            .expect("run enoent");
        assert_eq!(uc.reg_read(RegisterARM::PC).unwrap(), base + 0x30240);
        let mut wd = [0u8; 4];
        uc.mem_read(0x2000_0818, &mut wd).expect("read wd");
        assert_eq!(i32::from_le_bytes(wd), -1);

        // Pre-seeded /tmp/wlan_mode (wd = 7) -> skips 0x30240, enters poll with 100 ms (stock) vs 500 ms (eco).
        uc.reg_write(RegisterARM::R0, 7).expect("r0=7");
        uc.emu_start(base + 0x2fe4a + 1, base + 0x2fe62, 0, 16)
            .expect("run ok");
        uc.mem_read(0x2000_0818, &mut wd).expect("read wd");
        assert_eq!(i32::from_le_bytes(wd), 7);
        let mut ns = [0u8; 4];
        uc.mem_read(0x2000_080c, &mut ns).expect("read poll ns");
        assert_eq!(u32::from_le_bytes(ns), exp_poll_ns);
    }
}

#[test]
fn uc_wf_05_real_v121_initfs_transforms_dash_ash_and_overlays() {
    let Some((root, _)) = resolve_fw_paths() else {
        return;
    };
    let rootfs = root.join("gr4_rootfs");
    let stock_rc = fs::read(rootfs.join("etc/rc.local")).expect("rc.local");
    let stock_start = fs::read(rootfs.join("usr/bin/start_wlan.sh")).expect("start_wlan");
    let stock_stop = fs::read(rootfs.join("usr/bin/stop_wlan.sh")).expect("stop_wlan");
    let stock_ble = fs::read(rootfs.join("usr/bin/ble_enable.sh")).expect("ble_enable");
    let stock_web = fs::read(rootfs.join("usr/bin/webapid")).expect("webapid");
    let wifi_web = build_webapid_wifi(&stock_web, true).expect("wifi webapid");

    assert_eq!(
        sha256_hex(&fs::read(rootfs.join("etc/udhcpd.conf")).unwrap()),
        STOCK_UDHCPD_CONF_SHA256
    );
    let h24 = fs::read(rootfs.join("etc/hostapd_24GHz.conf")).unwrap();
    let h5 = fs::read(rootfs.join("etc/hostapd_5GHz.conf")).unwrap();
    assert_eq!(sha256_hex(&h24), STOCK_HOSTAPD_24GHZ_CONF_SHA256);
    assert_eq!(sha256_hex(&h5), STOCK_HOSTAPD_5GHZ_CONF_SHA256);

    let bundle = build_bundle(&stock_rc, &stock_start, &stock_stop, &stock_ble, true);

    // Every regulatory iw reg set/reload and txpwrlimit_cfg/init_hostcmd_cfg line is preserved.
    let stock_rc_str = std::str::from_utf8(&stock_rc).unwrap();
    let mut reg_lines = 0usize;
    for line in stock_rc_str.lines() {
        let t = line.trim();
        if t.starts_with("iw reg set ")
            || t == "iw reg reload"
            || t.contains("txpwrlimit_cfg=")
            || t.contains("init_hostcmd_cfg=")
        {
            assert!(bundle.rc_solo.contains(t), "missing in rc_solo: {t}");
            let no_amp = t.strip_suffix(" &").unwrap_or(t);
            assert!(
                bundle.load_iw612.contains(no_amp),
                "missing in loader: {no_amp}"
            );
            reg_lines += 1;
        }
    }
    assert_eq!(reg_lines, 36); // 12 * (iw reg set + iw reg reload + moal.ko insmod)

    // Validate all INITFS overlays through gr-fw's validate_initfs_overlay.
    for ov in [
        InitfsOverlay::ReplaceFile {
            path: "etc/rc.local".to_owned(),
            content: bundle.rc_ui_batt_t2_af.as_bytes().to_vec(),
            mode: None,
        },
        InitfsOverlay::ReplaceFile {
            path: "usr/bin/start_wlan.sh".to_owned(),
            content: bundle.start_wlan.as_bytes().to_vec(),
            mode: None,
        },
        InitfsOverlay::ReplaceFile {
            path: "usr/bin/stop_wlan.sh".to_owned(),
            content: bundle.stop_wlan.as_bytes().to_vec(),
            mode: None,
        },
        InitfsOverlay::ReplaceFile {
            path: "usr/bin/ble_enable.sh".to_owned(),
            content: bundle.ble_enable.as_bytes().to_vec(),
            mode: None,
        },
        InitfsOverlay::AddFile {
            path: "usr/bin/gr4_load_iw612.sh".to_owned(),
            content: bundle.load_iw612.as_bytes().to_vec(),
            mode: 0o755,
            create_parent_dirs: false,
        },
        InitfsOverlay::AddFile {
            path: WIFI_HELPER_PATH.to_owned(),
            content: GR4_WIFI_LIB_SH.as_bytes().to_vec(),
            mode: 0o755,
            create_parent_dirs: false,
        },
        InitfsOverlay::AddFile {
            path: WIFI_SOCK_SHIM_PATH.to_owned(),
            content: LIBGR4_WIFI_SOCK_BYTES.to_vec(),
            mode: 0o755,
            create_parent_dirs: true,
        },
        InitfsOverlay::AddFile {
            path: WIFI_WEBAPID_PATH.to_owned(),
            content: wifi_web,
            mode: 0o755,
            create_parent_dirs: true,
        },
    ] {
        assert!(!is_fenced_firmware_path(ov.path()));
        validate_initfs_overlay(&ov)
            .unwrap_or_else(|e| panic!("overlay {} rejected: {e}", ov.path()));
    }

    // Sanitize real stock hostapd_{24,5}GHz.conf (without embedding any stock SSID/PSK).
    let td = tempfile::tempdir().expect("td");
    let lib = td.path().join("gr4_wifi_lib.sh");
    write_exec(&lib, GR4_WIFI_LIB_SH);
    for (name, bytes, is_5g) in [("24", &h24, false), ("5", &h5, true)] {
        let inp = td.path().join(format!("in_{name}.conf"));
        let outp = td.path().join(format!("out_{name}.conf"));
        fs::write(&inp, bytes).unwrap();
        let o = Command::new("/bin/sh")
            .args([
                lib.to_str().unwrap(),
                "sanitize_hostapd",
                inp.to_str().unwrap(),
                outp.to_str().unwrap(),
            ])
            .output()
            .expect("sanitize");
        assert!(o.status.success());
        assert_eq!(
            fs::metadata(&outp).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let d = parse_kv(&fs::read_to_string(&outp).unwrap());
        assert_eq!(d["sae_require_mfp"], "1");
        assert_eq!(d["sae_pwe"], "2");
        assert_eq!(d["rsn_pairwise"], "CCMP");
        assert_eq!(d["acs_num_scans"], "1");
        assert_eq!(d["max_num_sta"], "16");
        assert_eq!(d.contains_key("acs_exclude_dfs"), is_5g);
        if is_5g {
            assert_eq!(d["vht_capab"], "[SHORT-GI-80]");
            assert_eq!(d["vht_oper_chwidth"], "1");
        }
    }

    verify_bundle_in_shells(&bundle, false);
}

#[test]
fn synthetic_wlan_lock_stale_reclaim_toctou_and_gate_recovery() {
    let rounds: usize = std::env::var("GR4_LOCK_STRESS_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let shells = available_shells();
    for sh in shells {
        // 1. Deterministic stale-PID reclaim TOCTOU: pause caller #1 inside `kill -0 444`,
        //    then launch caller #2 with no delay. Without the atomic metadata gate, #2
        //    reclaims and enters the critical section, and #1 then wipes #2's live lockdir.
        {
            let td = tempfile::tempdir().expect("td");
            let sb = td.path();
            setup_sandbox(sb, None);
            let lib = sb.join("usr/bin/gr4_wifi_lib.sh");
            fs::write(sb.join("tmp/gr4_wifi_tier"), "2\n").unwrap();
            fs::write(sb.join("tmp/hostapd.conf"), "interface=uap0\n").unwrap();
            fs::create_dir_all(sb.join("tmp/gr4_wlan.lock")).unwrap();
            fs::write(sb.join("tmp/gr4_wlan.lock/pid"), "444\n").unwrap();
            let marker = sb.join("kill_444_entered");

            let mut k1 = Command::new(sh.prog)
                .args(sh.args)
                .args([lib.to_str().unwrap(), "start_wlan", "ap"])
                .env("SB", sb)
                .env("MOCK_LOG", sb.join("trace.log"))
                .env("CS_CHECK", "1")
                .env("CS_SLEEP_S", "0.08")
                .env("REAL_KILL_LOCK", "1")
                .env("REAL_USLEEP_S", "0.005")
                .env("KILL_PROBE_DELAY_PID", "444")
                .env("KILL_PROBE_DELAY_S", "0.10")
                .env("KILL_PROBE_MARKER", &marker)
                .spawn()
                .expect("spawn k1");

            for _ in 0..400 {
                if marker.exists() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            assert!(marker.exists(), "{}: k1 never entered kill -0 444", sh.name);

            let mut k2 = Command::new(sh.prog)
                .args(sh.args)
                .args([lib.to_str().unwrap(), "start_wlan", "ap"])
                .env("SB", sb)
                .env("MOCK_LOG", sb.join("trace.log"))
                .env("CS_CHECK", "1")
                .env("CS_SLEEP_S", "0.18")
                .env("REAL_KILL_LOCK", "1")
                .env("REAL_USLEEP_S", "0.005")
                .spawn()
                .expect("spawn k2");

            assert!(k1.wait().expect("wait k1").success());
            assert!(k2.wait().expect("wait k2").success());
            assert!(
                !sb.join("cs_overlap").exists(),
                "{}: stale-PID reclaim TOCTOU overlap detected!",
                sh.name
            );
            assert!(!sb.join("tmp/gr4_wlan.lock").exists());
            assert!(sb
                .join("tmp/gr4_wlan.lock.gate")
                .symlink_metadata()
                .is_err());
            assert!(!sb.join("tmp/gr4_wlan.lock.gate.reap").exists());
        }

        // 2. Concurrent stale-gate + stale-lock recovery (simulated SIGKILL of a gate
        //    holder leaving dangling `gr4_wlan.lock.gate -> 444` and `pid = 444`).
        {
            let td = tempfile::tempdir().expect("td");
            let sb = td.path();
            setup_sandbox(sb, None);
            let lib = sb.join("usr/bin/gr4_wifi_lib.sh");
            fs::write(sb.join("tmp/gr4_wifi_tier"), "2\n").unwrap();
            fs::write(sb.join("tmp/hostapd.conf"), "interface=uap0\n").unwrap();
            fs::create_dir_all(sb.join("tmp/gr4_wlan.lock")).unwrap();
            fs::write(sb.join("tmp/gr4_wlan.lock/pid"), "444\n").unwrap();
            std::os::unix::fs::symlink("444", sb.join("tmp/gr4_wlan.lock.gate")).unwrap();

            let mut kids: Vec<_> = (0..3)
                .map(|_| {
                    Command::new(sh.prog)
                        .args(sh.args)
                        .args([lib.to_str().unwrap(), "start_wlan", "ap"])
                        .env("SB", sb)
                        .env("MOCK_LOG", sb.join("trace.log"))
                        .env("CS_CHECK", "1")
                        .env("CS_SLEEP_S", "0.03")
                        .env("REAL_KILL_LOCK", "1")
                        .env("REAL_USLEEP_S", "0.005")
                        .spawn()
                        .expect("spawn stale-gate caller")
                })
                .collect();
            for k in &mut kids {
                assert!(k.wait().expect("wait").success());
            }
            assert!(
                !sb.join("cs_overlap").exists(),
                "{}: stale-gate recovery overlap detected!",
                sh.name
            );
            assert!(!sb.join("tmp/gr4_wlan.lock").exists());
            assert!(sb
                .join("tmp/gr4_wlan.lock.gate")
                .symlink_metadata()
                .is_err());
            assert!(!sb.join("tmp/gr4_wlan.lock.gate.reap").exists());
        }

        // 3. Tight concurrent stress: short-lived `ble_prep` children (immediately reaped
        //    by a wrapper shell, matching `ble_enable.sh`) racing with `start_wlan` (one
        //    with delayed `kill -0` probes) and `stop_wlan` (instrumented via `ifconfig`).
        for r in 0..rounds {
            let td = tempfile::tempdir().expect("td");
            let sb = td.path();
            setup_sandbox(sb, None);
            let lib = sb.join("usr/bin/gr4_wifi_lib.sh");
            let ble_wrap = sb.join("usr/bin/ble_wrap.sh");
            write_exec(
                &ble_wrap,
                &format!(
                    "#!/bin/sh\n'{}' ble_prep 1 || exit 1\n'{}' ble_prep 1 || exit 1\n",
                    lib.display(),
                    lib.display()
                ),
            );
            fs::write(sb.join("tmp/gr4_wifi_tier"), "2\n").unwrap();
            fs::write(sb.join("tmp/hostapd.conf"), "interface=uap0\n").unwrap();
            fs::write(sb.join("moal_loaded"), "").unwrap();

            let spawn_cmd = |script: &Path, args: &[&str], delay: Option<&str>| {
                let mut c = Command::new(sh.prog);
                c.args(sh.args)
                    .arg(script)
                    .args(args)
                    .env("SB", sb)
                    .env("MOCK_LOG", sb.join("trace.log"))
                    .env("CS_CHECK", "1")
                    .env("CS_SLEEP_S", "0.02")
                    .env("CS_IFCONFIG_SLEEP_S", "0.01")
                    .env("REAL_KILL_LOCK", "1")
                    .env("REAL_USLEEP_S", "0.005");
                if let Some(d) = delay {
                    c.env("KILL_PROBE_DELAY_S", d);
                }
                c.spawn().expect("spawn stress")
            };
            let mut kids = vec![
                spawn_cmd(&ble_wrap, &[], None),
                spawn_cmd(&ble_wrap, &[], None),
                spawn_cmd(&lib, &["start_wlan", "ap"], Some("0.02")),
                spawn_cmd(&lib, &["start_wlan", "ap"], None),
                spawn_cmd(&lib, &["stop_wlan", "ap"], None),
            ];
            for k in &mut kids {
                assert!(
                    k.wait().expect("wait").success(),
                    "{}: round {r} child failed",
                    sh.name
                );
            }
            assert!(
                !sb.join("cs_overlap").exists(),
                "{}: round {r} concurrent lock overlap detected!",
                sh.name
            );
            assert!(!sb.join("tmp/gr4_wlan.lock").exists());
            assert!(sb
                .join("tmp/gr4_wlan.lock.gate")
                .symlink_metadata()
                .is_err());
            assert!(!sb.join("tmp/gr4_wlan.lock.gate.reap").exists());
        }
    }
}
