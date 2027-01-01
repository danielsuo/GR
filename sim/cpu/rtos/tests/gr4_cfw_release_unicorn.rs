//! Unified 4-pillar Unicorn ARM32 integration test for Ricoh GR IV
//! `v1.21-gr4.1` on the literal repacked `fwdc248b.bin` (`RTOS` + `INITFS`).
//!
//! Covers:
//! 1. Offline cross-pillar ABI & 63-hunk / 7-cave parity across `gate`, `af`,
//!    `ui`, `batt`, `wifi`, and `gr_fw::targets::ricoh_gr4_cfw`.
//! 2. Literal stock `v1.21` `FwDecoder::Check` (`0x5385_f040`) -> `0x5385_ec44`
//!    -> `0x5385_ebcc` (outer `sum32_le`) -> `FwDecoder::DecodeFwData`
//!    (`0x5385_ee4c`, `comp_len < uncomp_len`) -> `FileDecoder::Decode`
//!    (`0x5391_2904`) -> `Relc::Decode` (`0x53a7_43a4`) -> `Dd_Relc`
//!    (`0x1b03_0000` MMIO programming + independent strict silicon-envelope
//!    Type-2 LZSS `RELC` hardware-engine model) -> `0x5385_ef38` ->
//!    `0x5385_edac` (inner `sum32_le`), asserting `0` diff bytes across the
//!    entire unpacked `70,791,396`-byte image.
//! 3. Literal CRT `.data` copy (`0x5300_038c..0x5300_03a8`) auto-zeroing
//!    `CFW_KILLSW` on the decoded repacked `RTOS`.
//! 4. Literal `MainTask` `boot_mode` dispatch (`0x53aa_1ffc`) and
//!    `BootUtility::DecideBootMode` (`0x53aa_46ac`, CPU mode `1` -> playback
//!    `boot_mode = 1`).
//! 5. Literal `boot_gate` (`BG-01` @ `0x53aa_3a54`, post-spawn) fail-closed matrix
//!    (`boot_mode == 6` `MENU`+Power, `boot_mode == 1` `PLAY`+Power,
//!    `boot_mode in 2..=10`, `menu_power` flag, `boot_reason in {8, 9}`,
//!    missing / `enable=0` / bad-CRC `ENABLE.CFG`), followed by 100% stock
//!    execution across all `61/61` hooks (`1` gate + `23` AF + `22` UI +
//!    `11` BATT + `4` WIFI).
//! 6. All `16/16` `(af, instant_ui, battery, wifi)` toggle subsets via
//!    `boot_gate` with live per-pillar hook activation/bypass checks (all 23
//!    AF trampolines, `UI-T1-03`, `UI-T1-11a`, `BT-T2-01`, `WF-RT-T2-01`).
//! 7. Composed `INITFS` verification (18 overlays, `25/25` `lib/firmware/*`,
//!    `UI -> BATT -> AF -> WIFI` `etc/rc.local` ordering) and optional dump
//!    via `GR4_CFW_DUMP_INITFS` for `unsquashfs` + `qemu-arm` auditing.

use gr_fw::targets::ricoh_gr::{parse_partitions, sha256_hex, unpack_container, PartitionKind};
use gr_fw::targets::ricoh_gr4_cfw::release_v1::{
    build_release_v1, collect_release_v1_hunks, pinned_patch_bundle, AfReleaseBundle,
    AFPACK_REPO_REL_PATH, AF_WEIGHTS_REPO_REL_PATH, EXPECTED_RELEASE_V1_CAVE_COUNT,
    EXPECTED_RELEASE_V1_HUNK_COUNT, PINNED_RELEASE_V1_PATCHED_LEN,
    PINNED_RELEASE_V1_PATCHED_SHA256, PINNED_RELEASE_V1_UNPACKED_LEN,
    PINNED_RELEASE_V1_UNPACKED_SHA256,
};
use gr_fw::targets::ricoh_gr4_cfw::{
    encode_enable_cfg, parse_squashfs_lz4, verify_fenced_firmware_tree, EnableConfig,
    SquashfsNodeKind, CFW_BOOT_MAGIC, CFW_FLAG_AF_DEFAULT, CFW_FLAG_BATTERY_DEFAULT,
    CFW_FLAG_INSTANT_UI_DEFAULT, CFW_FLAG_MASTER_ARMED, CFW_FLAG_WIFI_DEFAULT, LINUX_IPC_MAGIC,
    RELC_BLOCK_OUT_LEN, RELC_MAX_COMP_IN_LEN, RELC_STOCK_MAX_BLOCK_OUT_LEN, RTOS_STOCK_LEN,
};
use gr_fw_hooks::targets::ricoh_gr4_cfw_af::{self as af_hook, GR4_CFW_AF_HUNKS};
use gr_fw_hooks::targets::ricoh_gr4_cfw_batt::{
    self as batt_hook, GR4_BATT_HUNKS, GR4_BATT_STATE_MAGIC, GR4_BATT_STATE_VA,
};
use gr_fw_hooks::targets::ricoh_gr4_cfw_gate::{
    self as gate_hook, cfw_diag_magic, cfw_enable_flags_from_mask, parse_enable_cfg_mask,
    BG_DIAG_ATTR_OR_SIZE, BG_DIAG_CRC_FAIL, BG_DIAG_ENABLE_ZERO, BG_DIAG_MAX, BG_DIAG_MODEL_BLOCK,
    BG_DIAG_MOUNT_WAIT_FAIL, BG_DIAG_NON_NORMAL_MODE, BG_DIAG_NO_CARD, BG_DIAG_NO_PILLAR,
    BG_DIAG_OPEN_FAIL, BG_DIAG_READ_FAIL, BG_DIAG_STAT_FAIL, CFW_KILLSW_FAULT_VA,
    CFW_KILLSW_FLAGS_VA, CFW_KILLSW_MAGIC_VA, ENABLE_CFG_CAMERA_PATH, FS_OPEN_MODE_RDONLY,
    GR4_ABOUT_VER_BADGE_HUNK, GR4_BOOT_GATE_HUNK, GR4_IPC_WIPE_END_VA, GR4_IPC_WIPE_START_VA,
    GR4_LINUX_IPC_FLAGS_VA, GR4_LINUX_IPC_MAGIC, GR4_LINUX_IPC_VA, GR4_RW_WIPE_END_VA,
    GR4_RW_WIPE_START_VA, GR4_UI_STATE_MAGIC, GR4_UI_STATE_VA, GR4_V121_RTOS_BASE_VA,
    GR4_WIFI_STATE_VA, STOCK_BOOT_MAILBOX_VA, STOCK_BOOT_REASON_VA, STOCK_MENU_POWER_FLAG_MAGIC,
    STOCK_MENU_POWER_FLAG_VA, STOCK_VA_BOOT_GATE_CALLER, STOCK_VA_BOOT_GATE_CONT,
    STOCK_VA_BOOT_MODE_FORK, STOCK_VA_FILESYSTEM_VTBL, STOCK_VA_FILE_INFO_VTBL, STOCK_VA_FS_CLOSE,
    STOCK_VA_FS_GET_FILE_INFO, STOCK_VA_FS_OPEN, STOCK_VA_FS_READ, STOCK_VA_NORMAL_BOOT,
    STOCK_VA_STORAGE_WAIT_MOUNT, STOCK_VA_TEXTVIEW_SET_TEXT,
};
use gr_fw_hooks::targets::ricoh_gr4_cfw_ui::{self as ui_hook, UiHunkKind, GR4_UI_HUNKS};
use gr_fw_hooks::targets::ricoh_gr4_cfw_wifi::{
    self as wifi_hook, GR4_WIFI_HUNKS, GR4_WIFI_STATE_MAGIC,
};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::rc::Rc;
use unicorn_engine::unicorn_const::{Arch, Mode, Prot};
use unicorn_engine::{RegisterARM, Unicorn};

const OBJ_BASE: u32 = 0x5600_0000;
const STACK_TOP: u32 = 0x5610_f000;
const RETURN_VA: u32 = 0x5620_0000;
const RELC_MMIO_BASE: u32 = 0x1b03_0000;
const IMAGE1_BASE: u32 = 0x5d8a_0000;
const ARM_WFE: u32 = 0xe320_f002;
const ARM_WFI: u32 = 0xe320_f003;
const WF_STATE_MAGIC: u32 = 0x4657_3447; // "G4WF" LE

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

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repo root")
        .to_path_buf()
}

fn find_stock_fw() -> Option<PathBuf> {
    let req = std::env::var("GR_REQUIRE_REAL_FW").as_deref() == Ok("1");
    for key in ["GR_FW_DIR", "GR_FW_ROOT"] {
        if let Ok(d) = std::env::var(key) {
            let p = PathBuf::from(&d);
            let mut cands = vec![p.join("gr4/fwdc248b.bin"), p.join("fwdc248b.bin")];
            if let Some(pp) = p.parent() {
                cands.push(pp.join("gr4/fwdc248b.bin"));
            }
            for cand in cands {
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    assert!(!req, "GR_REQUIRE_REAL_FW=1 but fwdc248b.bin not found");
    None
}

fn decode_arm_bl_target(va: u32, insn: [u8; 4]) -> u32 {
    let w = u32::from_le_bytes(insn);
    assert_eq!(w >> 24, 0xeb, "expected ARM BL at {va:#x}, got {w:#010x}");
    let imm24 = ((w & 0x00ff_ffff) as i32) << 8 >> 8;
    (va as i64 + 8 + (imm24 as i64) * 4) as u32
}

/// Independent strict Socionext `RELC` (`0x1b03_0000`) Type-2 LZSS hardware
/// engine model enforcing every observed silicon constraint (`ext != 0x00`,
/// no `0x8000` raw header, explicit EOB, zero trailing flag bits, exact
/// `0x0000` terminator at `src_end - 2`, `comp_in <= 0x5ff8`, `out <= 0x6000`).
fn emulate_relc_hw_lzss(src: &[u8]) -> Result<Vec<u8>, String> {
    let mut pos = 0usize;
    let mut out = Vec::with_capacity(src.len() * 2);
    let mut block_idx = 0usize;
    loop {
        if pos + 2 > src.len() {
            return Err(format!("truncated block header at {pos}"));
        }
        let bhdr = u16::from_be_bytes([src[pos], src[pos + 1]]);
        pos += 2;
        if bhdr == 0 {
            if pos != src.len() {
                return Err(format!("early 0x0000 terminator at {pos} != {}", src.len()));
            }
            return Ok(out);
        }
        if (bhdr & 0x8000) != 0 {
            let raw_len = (bhdr & 0x7fff) as usize;
            if raw_len == 0 || raw_len > RELC_BLOCK_OUT_LEN {
                return Err(format!("forbidden raw block header {bhdr:#06x}"));
            }
            if pos + raw_len > src.len() {
                return Err(format!("truncated raw block at {pos}"));
            }
            out.extend_from_slice(&src[pos..pos + raw_len]);
            pos += raw_len;
            block_idx += 1;
            continue;
        }
        let comp_in = bhdr as usize;
        if comp_in > RELC_MAX_COMP_IN_LEN || pos + comp_in > src.len() {
            return Err(format!("invalid comp_in={comp_in} at {pos}"));
        }
        let bend = pos + comp_in;
        let out_start = out.len();
        let mut saw_eob = false;
        'blk: while pos < bend {
            if pos + 2 > bend {
                return Err(format!("truncated flags at {pos}"));
            }
            let flags = u16::from_be_bytes([src[pos], src[pos + 1]]);
            pos += 2;
            for bit in (0..16).rev() {
                if (flags & (1u16 << bit)) == 0 {
                    if pos >= bend {
                        return Err(format!("truncated literal at {pos}"));
                    }
                    out.push(src[pos]);
                    pos += 1;
                } else {
                    if pos + 2 > bend {
                        return Err(format!("truncated match at {pos}"));
                    }
                    let b0 = src[pos];
                    let b1 = src[pos + 1];
                    pos += 2;
                    let dist = (((b0 & 0xf8) as usize) << 5) | (b1 as usize);
                    let lc = (b0 & 7) as usize;
                    if dist == 0 {
                        if lc != 0 {
                            return Err(format!("dist=0 with lc={lc}"));
                        }
                        let rem_mask = (1u16 << bit).wrapping_sub(1);
                        if (flags & rem_mask) != 0 {
                            return Err(format!("nonzero trailing flag bits {flags:#06x}"));
                        }
                        saw_eob = true;
                        break 'blk;
                    }
                    if dist > out.len() {
                        return Err(format!("dist {dist} > out.len() {}", out.len()));
                    }
                    let mut mlen = lc + 3;
                    if lc == 7 {
                        loop {
                            if pos >= bend {
                                return Err(format!("truncated ext at {pos}"));
                            }
                            let ext = src[pos];
                            pos += 1;
                            if ext == 0 {
                                return Err(format!("forbidden ext==0x00 at {pos}"));
                            }
                            mlen += ext as usize;
                            if ext != 0xff {
                                break;
                            }
                        }
                    }
                    for _ in 0..mlen {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                }
            }
        }
        if !saw_eob || pos != bend {
            return Err(format!(
                "missing EOB or trailing bytes (pos={pos}, bend={bend})"
            ));
        }
        let blk_out = out.len() - out_start;
        // F7: block 0 matches stock 32,768-B framing; subsequent blocks <= 24,576 B.
        let max_blk_out = if block_idx == 0 {
            RELC_STOCK_MAX_BLOCK_OUT_LEN
        } else {
            RELC_BLOCK_OUT_LEN
        };
        if blk_out > max_blk_out {
            return Err(format!(
                "block {block_idx} output {blk_out} > {max_blk_out}"
            ));
        }
        if block_idx == 0
            && src.len() >= RELC_STOCK_MAX_BLOCK_OUT_LEN
            && blk_out != RELC_STOCK_MAX_BLOCK_OUT_LEN
        {
            return Err(format!(
                "F7: block 0 output {blk_out} != {RELC_STOCK_MAX_BLOCK_OUT_LEN}"
            ));
        }
        block_idx += 1;
    }
}

#[test]
fn offline_cross_pillar_abi_and_release_bundle_parity() {
    assert_eq!(gate_hook::CFW_BOOT_MAGIC, CFW_BOOT_MAGIC);
    assert_eq!(af_hook::CFW_BOOT_MAGIC, CFW_BOOT_MAGIC);
    assert_eq!(ui_hook::CFW_BOOT_MAGIC, CFW_BOOT_MAGIC);
    assert_eq!(batt_hook::CFW_BOOT_MAGIC, CFW_BOOT_MAGIC);
    assert_eq!(wifi_hook::CFW_BOOT_MAGIC, CFW_BOOT_MAGIC);
    assert_eq!(af_hook::GR4_LINUX_IPC_MAGIC, LINUX_IPC_MAGIC);
    assert_eq!(gate_hook::GR4_LINUX_IPC_MAGIC, LINUX_IPC_MAGIC);
    assert_eq!(af_hook::CFW_FLAG_AF_DEFAULT, CFW_FLAG_AF_DEFAULT);
    assert_eq!(gate_hook::CFW_FLAG_AF_DEFAULT, CFW_FLAG_AF_DEFAULT);
    assert_eq!(
        gate_hook::CFW_FLAG_INSTANT_UI_DEFAULT,
        CFW_FLAG_INSTANT_UI_DEFAULT
    );
    assert_eq!(
        gate_hook::CFW_FLAG_BATTERY_DEFAULT,
        CFW_FLAG_BATTERY_DEFAULT
    );
    assert_eq!(gate_hook::CFW_FLAG_WIFI_DEFAULT, CFW_FLAG_WIFI_DEFAULT);

    // Pairwise-disjoint pillar flag masks.
    let masks = [
        CFW_FLAG_MASTER_ARMED,
        CFW_FLAG_AF_DEFAULT,
        CFW_FLAG_INSTANT_UI_DEFAULT,
        CFW_FLAG_BATTERY_DEFAULT,
        CFW_FLAG_WIFI_DEFAULT,
    ];
    for i in 0..masks.len() {
        for j in (i + 1)..masks.len() {
            assert_eq!(masks[i] & masks[j], 0, "flag overlap {i} vs {j}");
        }
    }

    let (hunks, _) = collect_release_v1_hunks();
    assert_eq!(hunks.len(), EXPECTED_RELEASE_V1_HUNK_COUNT);
    let pb = pinned_patch_bundle().expect("pinned patch bundle");
    assert_eq!(pb.rtos_caves.len(), EXPECTED_RELEASE_V1_CAVE_COUNT);
    for w in pb.rtos_caves.windows(2) {
        assert!(
            w[0].va + (w[0].len as u32) <= w[1].va,
            "cave overlap {} vs {}",
            w[0].name,
            w[1].name
        );
    }
}

fn rd32(uc: &Unicorn<'_, ()>, va: u32) -> u32 {
    let mut b = [0u8; 4];
    uc.mem_read(u64::from(va), &mut b).expect("mem_read u32");
    u32::from_le_bytes(b)
}

fn wr32(uc: &mut Unicorn<'_, ()>, va: u32, v: u32) {
    uc.mem_write(u64::from(va), &v.to_le_bytes())
        .expect("mem_write u32");
}

fn wr8(uc: &mut Unicorn<'_, ()>, va: u32, v: u8) {
    uc.mem_write(u64::from(va), &[v]).expect("mem_write u8");
}

fn reg(uc: &Unicorn<'_, ()>, r: RegisterARM) -> u32 {
    uc.reg_read(r).expect("reg_read") as u32
}

fn set_reg(uc: &mut Unicorn<'_, ()>, r: RegisterARM, v: u32) {
    uc.reg_write(r, u64::from(v)).expect("reg_write");
}

/// Runs literal stock `v1.21` `FwDecoder::Check` (`0x5385_f040`) through
/// `Dd_Relc` (`0x1b03_0000`) and `0x5385_edac` on `packed`, returning the
/// unpacked image read back from Unicorn `IMAGE1` DRAM.
fn run_stock_fwdecoder_relc_unicorn(stock_rtos: &[u8], packed: &[u8]) -> Vec<u8> {
    let mut uc = Unicorn::new(Arch::ARM, Mode::ARM).expect("unicorn");
    // Stock RTOS (0x5300_0000..0x5500_0000), .data/.bss (0x5500_0000..0x5600_0000),
    // scratch/stack (0x5600_0000..0x5630_0000), RELC MMIO (0x1b03_0000),
    // IMAGE1 staging (0x5d8a_0000, 128 MiB: packed @ +0, decoded @ +0x0300_0000).
    uc.mem_map(0x5300_0000, 0x0200_0000, Prot::READ | Prot::EXEC)
        .expect("map rtos");
    uc.mem_write(0x5300_0000, stock_rtos).expect("write rtos");
    uc.mem_map(0x5500_0000, 0x0100_0000, Prot::READ | Prot::WRITE)
        .expect("map data/bss");
    uc.mem_map(0x5600_0000, 0x0030_0000, Prot::ALL)
        .expect("map scratch");
    uc.mem_map(u64::from(RELC_MMIO_BASE), 0x1000, Prot::READ | Prot::WRITE)
        .expect("map relc mmio");
    uc.mem_map(
        u64::from(IMAGE1_BASE),
        0x0800_0000,
        Prot::READ | Prot::WRITE,
    )
    .expect("map image1");

    let packed_va = IMAGE1_BASE;
    let dst_va = IMAGE1_BASE + 0x0300_0000;
    uc.mem_write(u64::from(packed_va), packed)
        .expect("write packed");

    // FwDecoder object graph matching disassembled 0x5385ec44 / 0x5385ee4c.
    let fw_dec = OBJ_BASE + 0x100;
    let alloc_obj = OBJ_BASE + 0x200;
    let alloc_vtbl = OBJ_BASE + 0x240;
    let alloc_fn = OBJ_BASE + 0x300;
    let free_fn = OBJ_BASE + 0x304;
    let svc_mgr = OBJ_BASE + 0x400;
    let file_dec = OBJ_BASE + 0x480;
    let relc_obj = OBJ_BASE + 0x500;
    let cache_obj = OBJ_BASE + 0x580;

    wr32(&mut uc, alloc_vtbl + 8, alloc_fn);
    wr32(&mut uc, alloc_vtbl + 12, free_fn);
    wr32(&mut uc, alloc_obj, alloc_vtbl);
    wr32(&mut uc, svc_mgr + 32, file_dec);
    wr32(&mut uc, file_dec, relc_obj);

    wr32(&mut uc, fw_dec + 4, alloc_obj);
    wr32(&mut uc, fw_dec + 8, packed_va);
    wr32(&mut uc, fw_dec + 12, packed.len() as u32);
    wr32(&mut uc, fw_dec + 24, 0x027c); // GR IV model_id
    wr32(&mut uc, fw_dec + 28, 2); // fw_type = 2

    // Install single-address code hooks ONLY on stub/sentinel VAs so Unicorn
    // TCG JITs the 41 MB outer & 70.8 MB inner sum32_le loops at full speed!
    let hit: Rc<RefCell<Option<u32>>> = Rc::new(RefCell::new(None));
    let stub_vas = [
        alloc_fn,
        free_fn,
        0x5385_ec3c, // outer checksum skip sentinel (MUST NOT HIT)
        0x5385_ee44, // inner checksum skip sentinel (MUST NOT HIT)
        0x5391_6230, // assert(cond, ...)
        0x5391_8d48, // Cache::GetInstance
        0x5391_8d54, // DataCacheFlushAddr
        0x5391_8dc4, // DataCacheInvalidateAddr
        0x5391_aaa0, // ServiceMgr::GetInstance
        0x5391_5138, // Log::Error (MUST NOT HIT)
        0x5315_79a8, // memset (avoids NEON/VFP in bare ARM mode)
        0x53ad_a860, // Dd_Relc_Open (sem lock)
        0x53ad_a784, // Dd_Relc_Set_Axi
        0x53ad_a834, // Dd_Relc_Init/Reset
        0x53ad_a890, // Dd_Relc_Close (sem unlock)
        0x53ad_4f14, // clr_flg
        0x53ad_4f18, // twai_flg (triggers RELC HW MMIO engine model)
    ];
    for va in stub_vas {
        let h = Rc::clone(&hit);
        uc.add_code_hook(u64::from(va), u64::from(va), move |u, addr, _| {
            *h.borrow_mut() = Some(addr as u32);
            let _ = u.emu_stop();
        })
        .expect("add_code_hook");
    }

    set_reg(&mut uc, RegisterARM::R0, fw_dec);
    set_reg(&mut uc, RegisterARM::SP, STACK_TOP);
    set_reg(&mut uc, RegisterARM::LR, RETURN_VA);

    let mut pc = 0x5385_f040u32;
    let mut flushes = 0usize;
    let mut invalidates = 0usize;
    let mut relc_runs = 0usize;
    let mut decoded_len = 0usize;
    let mut alloc_len = 0u32;

    loop {
        *hit.borrow_mut() = None;
        uc.emu_start(u64::from(pc), u64::from(RETURN_VA), 0, 0)
            .unwrap_or_else(|e| {
                panic!(
                    "FwDecoder Unicorn error at pc={:#x}: {e:?}",
                    reg(&uc, RegisterARM::PC)
                )
            });
        let Some(bp) = *hit.borrow() else {
            assert_eq!(reg(&uc, RegisterARM::PC), RETURN_VA);
            break;
        };
        match bp {
            0x5385_ec3c => panic!("outer checksum hit 0xffffffff skip sentinel!"),
            0x5385_ee44 => panic!("inner checksum hit 0/0xffffffff skip sentinel!"),
            0x5391_5138 => panic!("FwDecoder logged an error!"),
            x if x == free_fn => panic!("FwDecoder freed output buffer on failure!"),
            x if x == alloc_fn => {
                alloc_len = reg(&uc, RegisterARM::R1);
                assert_eq!(alloc_len as usize, PINNED_RELEASE_V1_UNPACKED_LEN);
                set_reg(&mut uc, RegisterARM::R0, dst_va);
            }
            0x5391_6230 => assert_eq!(reg(&uc, RegisterARM::R0), 1, "FwDecoder assert failed"),
            0x5391_8d48 => set_reg(&mut uc, RegisterARM::R0, cache_obj),
            0x5391_8d54 => flushes += 1,
            0x5391_8dc4 => {
                assert_eq!(reg(&uc, RegisterARM::R1), dst_va);
                assert_eq!(reg(&uc, RegisterARM::R2) as usize, decoded_len);
                invalidates += 1;
            }
            0x5391_aaa0 => set_reg(&mut uc, RegisterARM::R0, svc_mgr),
            0x5315_79a8 => {
                let p = reg(&uc, RegisterARM::R0);
                let val = reg(&uc, RegisterARM::R1) as u8;
                let n = reg(&uc, RegisterARM::R2) as usize;
                uc.mem_write(u64::from(p), &vec![val; n]).expect("memset");
            }
            0x53ad_a860 | 0x53ad_a784 | 0x53ad_a834 | 0x53ad_a890 | 0x53ad_4f14 => {
                set_reg(&mut uc, RegisterARM::R0, 0);
            }
            0x53ad_4f18 => {
                // Verify Dd_Relc programmed 0x1b03_0000 and started the engine.
                let tmo = rd32(&uc, reg(&uc, RegisterARM::SP));
                assert_eq!(tmo, 3000, "RELC twai_flg timeout");
                let ctrl = rd32(&uc, RELC_MMIO_BASE + 0x04);
                assert_eq!(ctrl & 1, 1, "RELC start bit must be set");
                let src = rd32(&uc, RELC_MMIO_BASE + 0x18);
                let src_end = rd32(&uc, RELC_MMIO_BASE + 0x1c);
                let dst = rd32(&uc, RELC_MMIO_BASE + 0x20);
                let dst_end = rd32(&uc, RELC_MMIO_BASE + 0x24);
                assert_eq!(src, packed_va + 128);
                assert_eq!(dst, dst_va);
                assert_eq!(dst_end, 0, "stock RELC leaves dst_end=0");
                let comp_len = (src_end - src) as usize;
                assert!(comp_len < alloc_len as usize, "comp_len < uncomp_len");

                let mut comp = vec![0u8; comp_len];
                uc.mem_read(u64::from(src), &mut comp).expect("read comp");
                let decoded = emulate_relc_hw_lzss(&comp).expect("strict RELC HW decode");
                decoded_len = decoded.len();
                uc.mem_write(u64::from(dst), &decoded)
                    .expect("write decoded");

                wr32(&mut uc, RELC_MMIO_BASE + 0x38, 0); // error = 0
                wr32(&mut uc, RELC_MMIO_BASE + 0x48, comp_len as u32);
                wr32(&mut uc, RELC_MMIO_BASE + 0x4c, decoded_len as u32);
                relc_runs += 1;
                set_reg(&mut uc, RegisterARM::R0, 0);
            }
            other => unreachable!("unexpected bp {other:#x}"),
        }
        pc = reg(&uc, RegisterARM::LR);
    }

    assert_eq!(
        reg(&uc, RegisterARM::R0),
        1,
        "FwDecoder::Check must return 1"
    );
    assert_eq!(flushes, 2, "must flush src & dst (no DCIMVAC bypass)");
    assert_eq!(invalidates, 1);
    assert_eq!(relc_runs, 1);
    assert_eq!(
        rd32(&uc, RELC_MMIO_BASE + 0x04) & 1,
        0,
        "Dd_Relc_Stop cleared start"
    );
    assert_eq!(rd32(&uc, fw_dec + 16), dst_va);
    assert_eq!(rd32(&uc, fw_dec + 20) as usize, decoded_len);

    let mut out = vec![0u8; decoded_len];
    uc.mem_read(u64::from(dst_va), &mut out)
        .expect("read decoded");
    out
}

#[derive(Default)]
struct HookState {
    bps: BTreeSet<u32>,
    stop_on_wfe_wfi: bool,
    hit_bp: Option<u32>,
    hit_wfx: Option<u32>,
}

struct RtosEmu<'a> {
    uc: Unicorn<'a, ()>,
    st: Rc<RefCell<HookState>>,
}

impl<'a> RtosEmu<'a> {
    fn new(rtos: &[u8]) -> Self {
        Self::new_with_rtos_map(rtos, 0x0200_0000, rtos.len())
    }

    /// Maps ONLY the original stock `A7RTOS` span `[0x5300_0000, 0x5440_d000)`
    /// (zero-filling `0x5440_ce00..0x5440_d000`) and leaves the entire appended
    /// tail `[0x5440_d000, 0x5500_0000)` UNMAPPED (`R1` Mode-6 recovery proof).
    fn new_stock_span_only(rtos: &[u8]) -> Self {
        assert!(rtos.len() >= RTOS_STOCK_LEN);
        Self::new_with_rtos_map(rtos, 0x0140_d000, RTOS_STOCK_LEN)
    }

    fn new_with_rtos_map(rtos: &[u8], map_len: u64, copy_len: usize) -> Self {
        let mut uc = Unicorn::new(Arch::ARM, Mode::ARM).expect("unicorn");
        uc.mem_map(
            u64::from(GR4_V121_RTOS_BASE_VA),
            map_len,
            Prot::READ | Prot::EXEC,
        )
        .expect("map rtos");
        uc.mem_write(u64::from(GR4_V121_RTOS_BASE_VA), &rtos[..copy_len])
            .expect("write rtos");
        uc.mem_map(0x5500_0000, 0x0040_0000, Prot::READ | Prot::WRITE)
            .expect("map data");
        uc.mem_map(0x5600_0000, 0x0030_0000, Prot::ALL)
            .expect("map obj/stack");
        uc.mem_map(
            u64::from(STOCK_BOOT_MAILBOX_VA),
            0x1000,
            Prot::READ | Prot::WRITE,
        )
        .expect("map mbox");
        uc.mem_map(0x50ac_0000, 0x2000, Prot::READ | Prot::WRITE)
            .expect("map ipc");
        uc.mem_map(0x58ec_0000, 0x0014_0000, Prot::READ | Prot::WRITE)
            .expect("map rw/pivot");

        let st = Rc::new(RefCell::new(HookState::default()));
        let st_c = Rc::clone(&st);
        uc.add_code_hook(0x5300_0000, 0x5630_0000, move |u, addr, _| {
            let a = addr as u32;
            let mut s = st_c.borrow_mut();
            if s.bps.contains(&a) {
                s.hit_bp = Some(a);
                let _ = u.emu_stop();
                return;
            }
            if s.stop_on_wfe_wfi {
                let mut b = [0u8; 4];
                if u.mem_read(addr, &mut b).is_ok() {
                    let w = u32::from_le_bytes(b);
                    if w == ARM_WFE || w == ARM_WFI {
                        s.hit_wfx = Some(w);
                        let _ = u.emu_stop();
                    }
                }
            }
        })
        .expect("hook");
        Self { uc, st }
    }

    fn set_bps(&self, vas: &[u32], stop_wfx: bool) {
        let mut s = self.st.borrow_mut();
        s.bps.clear();
        s.bps.extend(vas.iter().copied());
        s.stop_on_wfe_wfi = stop_wfx;
        s.hit_bp = None;
        s.hit_wfx = None;
    }

    fn run_until<F>(&mut self, mut pc: u32, until: u32, max_insns: usize, mut on_bp: F) -> u32
    where
        F: FnMut(&mut Unicorn<'a, ()>, u32) -> Option<u32>,
    {
        loop {
            {
                let mut s = self.st.borrow_mut();
                s.hit_bp = None;
                s.hit_wfx = None;
            }
            self.uc
                .emu_start(u64::from(pc), u64::from(until), 0, max_insns)
                .unwrap_or_else(|e| {
                    panic!(
                        "Unicorn fault at pc={:#x} (start={pc:#x}, until={until:#x}): {e:?}",
                        reg(&self.uc, RegisterARM::PC)
                    )
                });
            let (bp, wfx) = {
                let s = self.st.borrow();
                (s.hit_bp, s.hit_wfx)
            };
            if wfx.is_some() {
                return reg(&self.uc, RegisterARM::PC);
            }
            if let Some(addr) = bp {
                if let Some(next) = on_bp(&mut self.uc, addr) {
                    pc = next;
                    continue;
                }
                return addr;
            }
            return reg(&self.uc, RegisterARM::PC);
        }
    }

    fn seed_callee(&mut self) -> [u32; 8] {
        let mut vals = [0u32; 8];
        for (i, r) in CALLEE_REGS.iter().enumerate() {
            let v = OBJ_BASE + 0x4000 + (i as u32) * 0x100;
            set_reg(&mut self.uc, *r, v);
            vals[i] = v;
        }
        vals
    }

    fn run_boot_gate(
        &mut self,
        boot_mode: u8,
        menu_power: bool,
        boot_reason: u8,
        file: Option<&[u8]>,
    ) {
        self.run_boot_gate_with_model(boot_mode, menu_power, boot_reason, Some(0x027c), file);
    }

    fn run_boot_gate_with_model(
        &mut self,
        boot_mode: u8,
        menu_power: bool,
        boot_reason: u8,
        model_id: Option<u32>,
        file: Option<&[u8]>,
    ) {
        let boot_util = OBJ_BASE + 0x1000;
        let sysctrl = OBJ_BASE + 0x1200;
        let sd_status = OBJ_BASE + 0x1400;
        let storage_mgr = OBJ_BASE + 0x1600;
        let resource = OBJ_BASE + 0x1800;
        let fs_obj = OBJ_BASE + 0x1a00;
        let fake_handle = OBJ_BASE + 0x1e00;
        let sysconfig_obj = OBJ_BASE + 0x1f00;

        // Seed stock SystemConfig* pointer @ 0x553a_2558 (GR4-02/F5 Monochrome gate).
        if let Some(mid) = model_id {
            wr32(&mut self.uc, 0x553a_2558, sysconfig_obj);
            wr32(&mut self.uc, sysconfig_obj, 0);
            wr32(&mut self.uc, sysconfig_obj + 4, mid);
        } else {
            wr32(&mut self.uc, 0x553a_2558, 0);
        }

        // Poison kill-switch, RW, and IPC before every boot_gate run.
        wr32(&mut self.uc, CFW_KILLSW_MAGIC_VA, CFW_BOOT_MAGIC);
        wr32(&mut self.uc, CFW_KILLSW_FLAGS_VA, 0xffff_ffff);
        wr32(&mut self.uc, CFW_KILLSW_FAULT_VA, 0xaaaa_5555);
        self.uc
            .mem_write(
                u64::from(GR4_RW_WIPE_START_VA),
                &vec![0xa5; (GR4_RW_WIPE_END_VA - GR4_RW_WIPE_START_VA) as usize],
            )
            .expect("poison rw");
        self.uc
            .mem_write(
                u64::from(GR4_IPC_WIPE_START_VA),
                &vec![0x5a; (GR4_IPC_WIPE_END_VA - GR4_IPC_WIPE_START_VA) as usize],
            )
            .expect("poison ipc");

        wr32(&mut self.uc, STOCK_BOOT_REASON_VA, u32::from(boot_reason));
        wr32(
            &mut self.uc,
            STOCK_MENU_POWER_FLAG_VA,
            if menu_power {
                STOCK_MENU_POWER_FLAG_MAGIC
            } else {
                0
            },
        );

        self.uc
            .mem_write(u64::from(boot_util), &[0u8; 0x100])
            .expect("zero bu");
        wr8(&mut self.uc, boot_util + 0x78, boot_mode);
        wr32(&mut self.uc, boot_util + 0x18, sysctrl);
        wr32(&mut self.uc, sysctrl + 0xbc, sd_status);
        wr8(&mut self.uc, sd_status + 0x14, 1);
        wr32(&mut self.uc, boot_util + 0x1c, storage_mgr);
        wr32(&mut self.uc, boot_util + 0x3c, resource);
        wr32(&mut self.uc, resource + 0x38, fs_obj);
        wr32(&mut self.uc, fs_obj, STOCK_VA_FILESYSTEM_VTBL);

        self.set_bps(
            &[
                STOCK_VA_STORAGE_WAIT_MOUNT,
                STOCK_VA_FS_GET_FILE_INFO,
                STOCK_VA_FS_OPEN,
                STOCK_VA_FS_READ,
                STOCK_VA_FS_CLOSE,
            ],
            false,
        );
        let saved = self.seed_callee();
        set_reg(&mut self.uc, RegisterARM::R0, boot_util);
        set_reg(&mut self.uc, RegisterARM::R4, boot_util);
        set_reg(&mut self.uc, RegisterARM::SP, STACK_TOP);
        set_reg(&mut self.uc, RegisterARM::LR, RETURN_VA);

        let stop = self.run_until(
            STOCK_VA_BOOT_GATE_CALLER - 4,
            STOCK_VA_BOOT_GATE_CONT,
            120_000,
            |u, bp| {
                match bp {
                    STOCK_VA_STORAGE_WAIT_MOUNT => set_reg(u, RegisterARM::R0, 1),
                    STOCK_VA_FS_GET_FILE_INFO => {
                        let mut pbuf = [0u8; 32];
                        u.mem_read(u64::from(reg(u, RegisterARM::R1)), &mut pbuf)
                            .expect("path");
                        let end = pbuf.iter().position(|&b| b == 0).unwrap_or(32);
                        assert_eq!(&pbuf[..end], ENABLE_CFG_CAMERA_PATH.as_bytes());
                        let info = reg(u, RegisterARM::R2);
                        assert_eq!(rd32(u, info), STOCK_VA_FILE_INFO_VTBL);
                        if let Some(data) = file {
                            wr8(u, info + 0x11, 0x20);
                            wr32(u, info + 0x18, data.len() as u32);
                            wr32(u, info + 0x1c, 0);
                            set_reg(u, RegisterARM::R0, 1);
                        } else {
                            set_reg(u, RegisterARM::R0, 0);
                        }
                    }
                    STOCK_VA_FS_OPEN => {
                        assert_eq!(reg(u, RegisterARM::R2), FS_OPEN_MODE_RDONLY);
                        wr32(u, reg(u, RegisterARM::R3), fake_handle);
                        set_reg(u, RegisterARM::R0, 1);
                    }
                    STOCK_VA_FS_READ => {
                        let data = file.expect("file");
                        let buf = reg(u, RegisterARM::R2);
                        assert!(
                            ((STACK_TOP - 0x2000)..STACK_TOP).contains(&buf),
                            "F1: read buffer must live on bounded stack frame, got {buf:#010x}"
                        );
                        assert_eq!(reg(u, RegisterARM::R3) as usize, data.len());
                        u.mem_write(u64::from(buf), data).expect("write cfg");
                        set_reg(u, RegisterARM::R0, 1);
                    }
                    STOCK_VA_FS_CLOSE => set_reg(u, RegisterARM::R0, 1),
                    _ => unreachable!(),
                }
                Some(reg(u, RegisterARM::LR))
            },
        );
        assert_eq!(stop, STOCK_VA_BOOT_GATE_CONT);
        assert_eq!(reg(&self.uc, RegisterARM::R0), boot_util);
        assert_eq!(reg(&self.uc, RegisterARM::R4), boot_util);
        for (i, r) in CALLEE_REGS.iter().enumerate().skip(1) {
            assert_eq!(reg(&self.uc, *r), saved[i], "BG-01 clobbered {r:?}");
        }
        assert_eq!(reg(&self.uc, RegisterARM::SP), STACK_TOP);
        assert_eq!(reg(&self.uc, RegisterARM::R12), STACK_TOP);
        assert_eq!(
            reg(&self.uc, RegisterARM::LR),
            STOCK_VA_BOOT_GATE_CALLER + 4
        );
    }

    fn run_about_ver_badge(&mut self, label: &str) -> String {
        let widget = OBJ_BASE + 0x5800;
        let stock_str = OBJ_BASE + 0x5840;
        self.uc
            .mem_write(u64::from(stock_str), b"Ver.1.21\0")
            .expect("write stock ver");
        self.uc
            .mem_write(u64::from(STACK_TOP - 64), &[0xee; 64])
            .expect("poison stack");
        let saved = self.seed_callee();
        set_reg(&mut self.uc, RegisterARM::R0, widget);
        set_reg(&mut self.uc, RegisterARM::R1, stock_str);
        set_reg(&mut self.uc, RegisterARM::SP, STACK_TOP);
        set_reg(&mut self.uc, RegisterARM::LR, RETURN_VA);
        self.set_bps(&[STOCK_VA_TEXTVIEW_SET_TEXT], false);

        let mut captured: Option<String> = None;
        let stop = self.run_until(
            GR4_ABOUT_VER_BADGE_HUNK.va,
            GR4_ABOUT_VER_BADGE_HUNK.va + 4,
            2_000,
            |u, bp| {
                assert_eq!(bp, STOCK_VA_TEXTVIEW_SET_TEXT, "{label}: BG-02 target");
                assert_eq!(reg(u, RegisterARM::R0), widget, "{label}: BG-02 widget");
                let sp_buf = reg(u, RegisterARM::R1);
                assert!(
                    (STACK_TOP - 64..STACK_TOP).contains(&sp_buf),
                    "{label}: BG-02 stack buf {sp_buf:#x}"
                );
                let mut raw = [0u8; 32];
                u.mem_read(u64::from(sp_buf), &mut raw).expect("read badge");
                let nul = raw.iter().position(|&b| b == 0).expect("NUL-terminated");
                assert!(nul <= 15, "{label}: badge len {nul}");
                captured = Some(String::from_utf8(raw[..nul].to_vec()).expect("utf8"));
                set_reg(u, RegisterARM::R0, 0x0000_0055);
                Some(reg(u, RegisterARM::LR))
            },
        );
        assert_eq!(stop, GR4_ABOUT_VER_BADGE_HUNK.va + 4, "{label}: BG-02 ret");
        assert_eq!(
            reg(&self.uc, RegisterARM::R0),
            0x0000_0055,
            "{label}: BG-02 r0"
        );
        assert_eq!(
            reg(&self.uc, RegisterARM::SP),
            STACK_TOP,
            "{label}: BG-02 sp"
        );
        for (i, r) in CALLEE_REGS.iter().enumerate() {
            assert_eq!(reg(&self.uc, *r), saved[i], "{label}: BG-02 callee {r:?}");
        }
        let mut wiped = [0u8; 32];
        self.uc
            .mem_read(u64::from(STACK_TOP - 48), &mut wiped)
            .expect("read wiped");
        assert!(wiped.iter().all(|&b| b == 0), "{label}: BG-02 stack wipe");
        captured.expect("TextView::SetText called")
    }

    fn assert_disarmed(&mut self, expected_diag: u32, expected_badge: &str, label: &str) {
        let want_magic = if expected_diag == 0 {
            0
        } else {
            cfw_diag_magic(expected_diag)
        };
        assert_eq!(
            rd32(&self.uc, CFW_KILLSW_MAGIC_VA),
            want_magic,
            "{label}: diag magic"
        );
        assert_ne!(
            rd32(&self.uc, CFW_KILLSW_MAGIC_VA),
            CFW_BOOT_MAGIC,
            "{label}: must not arm"
        );
        assert_eq!(rd32(&self.uc, CFW_KILLSW_FLAGS_VA), 0, "{label}: flags");
        assert_eq!(rd32(&self.uc, CFW_KILLSW_FAULT_VA), 0, "{label}: fault");
        assert_eq!(rd32(&self.uc, GR4_LINUX_IPC_VA), 0, "{label}: G4LX magic");
        assert_eq!(
            rd32(&self.uc, GR4_LINUX_IPC_FLAGS_VA),
            0,
            "{label}: G4LX flags"
        );
        // F1/GR4-05: ZERO Stage-0 RAM wipes to stock DRAM 0x58fe_0000..0x58fe_3000
        // or 0x50ac_1010..0x50ac_1060 on any disarmed boot.
        assert_eq!(
            rd32(&self.uc, GR4_UI_STATE_VA),
            0xa5a5_a5a5,
            "{label}: F1 Stage-0 must not wipe 0x58fe_2000"
        );
        assert_eq!(
            rd32(&self.uc, GR4_BATT_STATE_VA),
            0x5a5a_5a5a,
            "{label}: F1 Stage-0 must not wipe 0x50ac_1020"
        );
        assert_eq!(
            rd32(&self.uc, GR4_WIFI_STATE_VA),
            0x5a5a_5a5a,
            "{label}: F1 Stage-0 must not wipe 0x50ac_1040"
        );
        assert_eq!(
            self.run_about_ver_badge(label),
            expected_badge,
            "{label}: Camera Information version badge"
        );
    }

    fn check_bl_hook_off(&mut self, id: &str, va: u32, stock_target: u32, n_args: usize) {
        let saved = self.seed_callee();
        let screen_obj = OBJ_BASE + 0x5200;
        wr8(&mut self.uc, screen_obj + 0x07, 1); // exercises BT-T1-07 bt_read_flags path
        let r1_val = if id == "BT-T2-03" { 1 } else { 0x0000_03e8 };
        let args = [OBJ_BASE + 0x5000, r1_val, screen_obj, 10_000];
        let arg_regs = [
            RegisterARM::R0,
            RegisterARM::R1,
            RegisterARM::R2,
            RegisterARM::R3,
        ];
        for i in 0..4 {
            set_reg(&mut self.uc, arg_regs[i], args[i]);
        }
        set_reg(&mut self.uc, RegisterARM::SP, STACK_TOP);
        set_reg(&mut self.uc, RegisterARM::LR, RETURN_VA);

        self.set_bps(&[stock_target], false);
        let mut called = 0usize;
        let stop = self.run_until(va, va + 4, 256, |u, bp| {
            assert_eq!(bp, stock_target, "{id}: wrong target");
            called += 1;
            for i in 0..n_args {
                assert_eq!(reg(u, arg_regs[i]), args[i], "{id}: r{i}");
            }
            set_reg(u, RegisterARM::R0, 0x1234_5678);
            set_reg(u, RegisterARM::R1, 0x0000_0000);
            Some(reg(u, RegisterARM::LR))
        });
        assert_eq!(called, 1, "{id}: stock target call count");
        assert_eq!(stop, va + 4, "{id}: return PC");
        assert_eq!(reg(&self.uc, RegisterARM::R0), 0x1234_5678, "{id}: ret r0");
        assert_eq!(reg(&self.uc, RegisterARM::R1), 0, "{id}: ret r1");
        assert_eq!(reg(&self.uc, RegisterARM::SP), STACK_TOP, "{id}: sp");
        for (i, r) in CALLEE_REGS.iter().enumerate() {
            assert_eq!(reg(&self.uc, *r), saved[i], "{id}: callee {r:?}");
        }
    }

    fn verify_60_pillar_hooks_stock_off(&mut self, label: &str) -> usize {
        let mut verified = 0usize;

        // 2. AF: 23 BL hunks (P01..P23).
        for h in &GR4_CFW_AF_HUNKS {
            self.check_bl_hook_off(h.id, h.va, h.stock_target_va, 4);
            verified += 1;
        }

        // 3. UI: 22 hunks (16 BL, 4 B, 2 VtableWord).
        for h in &GR4_UI_HUNKS {
            match h.kind {
                UiHunkKind::BranchLink => {
                    let target = decode_arm_bl_target(h.va, h.expected_stock);
                    self.check_bl_hook_off(h.id, h.va, target, 4);
                }
                UiHunkKind::VtableWord => {
                    let stock_fn = u32::from_le_bytes(h.expected_stock);
                    let patched_fn = rd32(&self.uc, h.va);
                    assert_eq!(patched_fn, h.shim_va, "{}: vtable word", h.id);
                    let saved = self.seed_callee();
                    set_reg(&mut self.uc, RegisterARM::R0, OBJ_BASE + 0x5000);
                    set_reg(&mut self.uc, RegisterARM::R1, 0x22);
                    set_reg(&mut self.uc, RegisterARM::R2, 0x33);
                    set_reg(&mut self.uc, RegisterARM::R3, 0x44);
                    set_reg(&mut self.uc, RegisterARM::SP, STACK_TOP);
                    set_reg(&mut self.uc, RegisterARM::LR, RETURN_VA);
                    self.set_bps(&[stock_fn], false);
                    let mut called = 0usize;
                    let stop = self.run_until(patched_fn, RETURN_VA, 256, |u, bp| {
                        assert_eq!(bp, stock_fn, "{label}: {}", h.id);
                        called += 1;
                        assert_eq!(reg(u, RegisterARM::R0), OBJ_BASE + 0x5000);
                        assert_eq!(reg(u, RegisterARM::R1), 0x22);
                        set_reg(u, RegisterARM::R0, 0x1234_5678);
                        Some(reg(u, RegisterARM::LR))
                    });
                    assert_eq!(called, 1, "{label}: {} call count", h.id);
                    assert_eq!(stop, RETURN_VA, "{label}: {}", h.id);
                    assert_eq!(reg(&self.uc, RegisterARM::R0), 0x1234_5678);
                    assert_eq!(reg(&self.uc, RegisterARM::SP), STACK_TOP);
                    for (i, r) in CALLEE_REGS.iter().enumerate() {
                        assert_eq!(reg(&self.uc, *r), saved[i]);
                    }
                }
                UiHunkKind::Branch => {
                    let saved = self.seed_callee();
                    let obj = OBJ_BASE + 0x5000;
                    wr32(&mut self.uc, obj + 0xac, 0x0000_01f4);
                    set_reg(&mut self.uc, RegisterARM::R0, obj);
                    set_reg(&mut self.uc, RegisterARM::R1, 0x111);
                    set_reg(&mut self.uc, RegisterARM::R2, 0x222);
                    set_reg(&mut self.uc, RegisterARM::R3, 0x333);
                    set_reg(&mut self.uc, RegisterARM::SP, STACK_TOP);
                    set_reg(&mut self.uc, RegisterARM::LR, RETURN_VA);
                    let cont = if h.id == "UI-T2-02" {
                        h.va + 8
                    } else {
                        h.va + 4
                    };
                    self.set_bps(&[cont], false);
                    let stop = self.run_until(h.va, cont, 256, |_, _| None);
                    assert_eq!(stop, cont, "{label}: {}", h.id);
                    match h.id {
                        "UI-T1-03" => assert_eq!(reg(&self.uc, RegisterARM::R3), 1),
                        "UI-T2-02" => {
                            assert_eq!(reg(&self.uc, RegisterARM::R12), 280);
                            assert_eq!(reg(&self.uc, RegisterARM::R0), 100);
                        }
                        "UI-T2-03a" => assert_eq!(reg(&self.uc, RegisterARM::R0), 0x12b),
                        "UI-T1-06" => assert_eq!(reg(&self.uc, RegisterARM::R2), 0x1f4),
                        other => panic!("unexpected UI branch hunk {other}"),
                    }
                    assert_eq!(reg(&self.uc, RegisterARM::SP), STACK_TOP);
                    assert_eq!(reg(&self.uc, RegisterARM::LR), RETURN_VA);
                    for (i, r) in CALLEE_REGS.iter().enumerate() {
                        assert_eq!(reg(&self.uc, *r), saved[i]);
                    }
                }
            }
            verified += 1;
        }

        // 4. BATT: 11 BL hunks (BT-T2-01 & BT-T2-02 removed in v1.21-gr4.2).
        for h in &GR4_BATT_HUNKS {
            assert!(h.is_branch_link, "unexpected BATT branch hunk {}", h.id);
            let target = decode_arm_bl_target(h.va, h.expected_stock);
            let n_args = match h.id {
                "BT-T1-01" | "BT-T1-02a" | "BT-T1-02b" => 1,
                "BT-T1-08" | "BT-T2-03" => 2,
                "BT-T1-07" => 3,
                _ => 4,
            };
            self.check_bl_hook_off(h.id, h.va, target, n_args);
            verified += 1;
        }

        // 5. WIFI: 4 BL hunks.
        for h in &GR4_WIFI_HUNKS {
            let n_args = if h.id == "WF-RT-T2-01" { 4 } else { 1 };
            self.check_bl_hook_off(h.id, h.va, h.stock_target_va, n_args);
            verified += 1;
        }

        verified
    }

    fn verify_all_63_hooks_stock_off(&mut self, label: &str) {
        let mut verified = 0usize;

        // 1. BG-01 already executed & verified via run_boot_gate; verify direct
        //    null-BootUtility bypass preserves r0, r4..r11, sp, lr, r12=sp.
        {
            let saved = self.seed_callee();
            set_reg(&mut self.uc, RegisterARM::R0, 0);
            set_reg(&mut self.uc, RegisterARM::SP, STACK_TOP);
            set_reg(&mut self.uc, RegisterARM::LR, RETURN_VA);
            self.set_bps(&[], false);
            let stop = self.run_until(
                GR4_BOOT_GATE_HUNK.va,
                STOCK_VA_BOOT_GATE_CONT,
                50_000,
                |_, _| None,
            );
            assert_eq!(stop, STOCK_VA_BOOT_GATE_CONT, "{label}: BG-01");
            assert_eq!(reg(&self.uc, RegisterARM::R0), 0);
            assert_eq!(reg(&self.uc, RegisterARM::SP), STACK_TOP);
            assert_eq!(reg(&self.uc, RegisterARM::R12), STACK_TOP);
            assert_eq!(reg(&self.uc, RegisterARM::LR), RETURN_VA);
            for (i, r) in CALLEE_REGS.iter().enumerate() {
                assert_eq!(reg(&self.uc, *r), saved[i]);
            }
            verified += 1;
        }

        // 1b. BG-02: Camera Information version badge (`0x531f_eaf4`).
        {
            let badge = self.run_about_ver_badge(&format!("{label}: BG-02"));
            assert_eq!(badge, "gr4.5 OFF", "{label}: BG-02 after null-BU bypass");
            verified += 1;
        }

        verified += self.verify_60_pillar_hooks_stock_off(label);
        assert_eq!(verified, EXPECTED_RELEASE_V1_HUNK_COUNT, "{label}");
    }

    /// R1 proof: runs EVERY mode-6-reachable hook (9 UI + 10 BATT + 3 WIFI = 22
    /// hooks; all 23 AF hooks live strictly in shooting-only AF/LiveView paths)
    /// on `new_stock_span_only` where `[0x5440_d000, 0x5500_0000)` is COMPLETELY
    /// UNMAPPED and `[0x5440_ce00, 0x5440_d000)` is watched for zero code fetches,
    /// proving 0 memory faults during Mode-6 recovery / updater boot.
    fn verify_mode6_unmapped_tail_recovery(&mut self) {
        let slack_fetches = Rc::new(RefCell::new(0usize));
        let slack_fetches_hook = Rc::clone(&slack_fetches);
        let slack_hook = self
            .uc
            .add_code_hook(0x5440_ce00, 0x5440_cfff, move |_uc, _addr, _size| {
                *slack_fetches_hook.borrow_mut() += 1;
            })
            .expect("slack code hook");

        wr32(&mut self.uc, CFW_KILLSW_MAGIC_VA, 0);
        wr32(&mut self.uc, CFW_KILLSW_FLAGS_VA, 0);
        wr32(&mut self.uc, CFW_KILLSW_FAULT_VA, 0);
        let mut count = 0usize;

        for h in GR4_UI_HUNKS.iter().filter(|h| h.boot_mode6_reachable) {
            match h.kind {
                UiHunkKind::BranchLink => {
                    let target = decode_arm_bl_target(h.va, h.expected_stock);
                    self.check_bl_hook_off(h.id, h.va, target, 4);
                }
                UiHunkKind::Branch => {
                    let saved = self.seed_callee();
                    let obj = OBJ_BASE + 0x5000;
                    wr32(&mut self.uc, obj + 0xac, 0x0000_01f4);
                    set_reg(&mut self.uc, RegisterARM::R0, obj);
                    set_reg(&mut self.uc, RegisterARM::R1, 0x111);
                    set_reg(&mut self.uc, RegisterARM::R2, 0x222);
                    set_reg(&mut self.uc, RegisterARM::R3, 0x333);
                    set_reg(&mut self.uc, RegisterARM::SP, STACK_TOP);
                    set_reg(&mut self.uc, RegisterARM::LR, RETURN_VA);
                    let cont = if h.id == "UI-T2-02" {
                        h.va + 8
                    } else {
                        h.va + 4
                    };
                    self.set_bps(&[cont], false);
                    let stop = self.run_until(h.va, cont, 256, |_, _| None);
                    assert_eq!(stop, cont, "R1 unmapped-tail {}", h.id);
                    assert_eq!(reg(&self.uc, RegisterARM::SP), STACK_TOP, "SP {}", h.id);
                    assert_eq!(reg(&self.uc, RegisterARM::LR), RETURN_VA, "LR {}", h.id);
                    match h.id {
                        "UI-T1-03" => assert_eq!(reg(&self.uc, RegisterARM::R3), 1, "UI-T1-03 r3"),
                        "UI-T2-02" => {
                            assert_eq!(reg(&self.uc, RegisterARM::R12), 280, "UI-T2-02 r12");
                            assert_eq!(reg(&self.uc, RegisterARM::R0), 100, "UI-T2-02 r0");
                        }
                        "UI-T2-03a" => {
                            assert_eq!(reg(&self.uc, RegisterARM::R0), 0x12b, "UI-T2-03a r0");
                        }
                        "UI-T1-06" => {
                            assert_eq!(reg(&self.uc, RegisterARM::R2), 0x1f4, "UI-T1-06 r2");
                        }
                        other => panic!("unexpected mode-6 B hunk {other}"),
                    }
                    for (i, r) in CALLEE_REGS.iter().enumerate() {
                        assert_eq!(reg(&self.uc, *r), saved[i]);
                    }
                }
                UiHunkKind::VtableWord => panic!("unexpected mode-6 vtable hunk {}", h.id),
            }
            count += 1;
        }
        for h in GR4_BATT_HUNKS.iter().filter(|h| h.boot_mode6_reachable) {
            let target = decode_arm_bl_target(h.va, h.expected_stock);
            let n_args = match h.id {
                "BT-T1-01" | "BT-T1-02a" | "BT-T1-02b" => 1,
                "BT-T1-08" => 2,
                "BT-T1-07" => 3,
                _ => 4,
            };
            self.check_bl_hook_off(h.id, h.va, target, n_args);
            count += 1;
        }
        for h in GR4_WIFI_HUNKS.iter().filter(|h| h.boot_mode6_reachable) {
            self.check_bl_hook_off(h.id, h.va, h.stock_target_va, 1);
            count += 1;
        }
        assert_eq!(count, 9 + 10 + 3, "R1 mode-6 unmapped-tail hook count");
        assert_eq!(
            *slack_fetches.borrow(),
            0,
            "R1: zero instruction fetches allowed in [0x5440_ce00, 0x5440_d000) page slack"
        );
        self.uc.remove_hook(slack_hook).expect("remove slack hook");
    }
}

#[test]
fn uc_rel_01_stock_fwdecoder_relc_and_unified_61_hooks() {
    let Some(fw_path) = find_stock_fw() else {
        return;
    };
    let root = repo_root();
    let stock_packed = fs::read(&fw_path).expect("read stock fwdc248b.bin");
    let (_, _, stock_unpacked, _) = unpack_container(&stock_packed).expect("unpack stock");
    let stock_pt = parse_partitions(&stock_unpacked).expect("stock partitions");
    let stock_rtos_part = stock_pt.get(PartitionKind::Rtos).expect("stock RTOS");
    let stock_rtos = &stock_unpacked[stock_rtos_part.payload_offset
        ..stock_rtos_part.payload_offset + stock_rtos_part.payload_len];

    let packed = if let Ok(p) = std::env::var("GR4_CFW_PATCHED_BIN") {
        fs::read(&p).expect("read GR4_CFW_PATCHED_BIN")
    } else {
        let af = AfReleaseBundle::load_from_paths(
            &root.join(AFPACK_REPO_REL_PATH),
            &root.join(AF_WEIGHTS_REPO_REL_PATH),
        )
        .expect("load AF bundle");
        let out = build_release_v1(
            &stock_packed,
            &af,
            &EnableConfig {
                enable: true,
                af: true,
                instant_ui: true,
                battery: true,
                wifi: true,
            },
        )
        .expect("build v1.21-gr4.1");
        out.packed
    };
    assert_eq!(packed.len(), PINNED_RELEASE_V1_PATCHED_LEN);
    assert_eq!(sha256_hex(&packed), PINNED_RELEASE_V1_PATCHED_SHA256);

    // (a) Literal stock v1.21 FwDecoder::Check + Dd_Relc + strict RELC HW model.
    let (_, _, expected_unpacked, _) = unpack_container(&packed).expect("unpack patched");
    let uc_decoded = run_stock_fwdecoder_relc_unicorn(stock_rtos, &packed);
    assert_eq!(uc_decoded.len(), PINNED_RELEASE_V1_UNPACKED_LEN);
    let diff_bytes = uc_decoded
        .iter()
        .zip(&expected_unpacked)
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(diff_bytes, 0, "RELC decoded image differs from expected");
    assert_eq!(sha256_hex(&uc_decoded), PINNED_RELEASE_V1_UNPACKED_SHA256);

    let patched_pt = parse_partitions(&uc_decoded).expect("patched partitions");
    let rtos_part = patched_pt.get(PartitionKind::Rtos).expect("patched RTOS");
    let initfs_part = patched_pt
        .get(PartitionKind::InitFs)
        .expect("patched INITFS");
    let patched_rtos =
        &uc_decoded[rtos_part.payload_offset..rtos_part.payload_offset + rtos_part.payload_len];
    let patched_initfs = &uc_decoded
        [initfs_part.payload_offset..initfs_part.payload_offset + initfs_part.payload_len];

    if let Ok(dump_path) = std::env::var("GR4_CFW_DUMP_INITFS") {
        fs::write(&dump_path, patched_initfs).expect("dump INITFS");
    }

    // (b) Literal CRT .data copy 0x5300_038c..0x5300_03a8 auto-zeroes CFW_KILLSW.
    let mut emu = RtosEmu::new(patched_rtos);
    wr32(&mut emu.uc, CFW_KILLSW_MAGIC_VA, CFW_BOOT_MAGIC);
    wr32(&mut emu.uc, CFW_KILLSW_FLAGS_VA, 0x8f30_7fff);
    wr32(&mut emu.uc, CFW_KILLSW_FAULT_VA, 0xdead_beef);
    emu.set_bps(&[], false);
    let crt_end = emu.run_until(0x5300_038c, 0x5300_03a8, 100_000, |_, _| None);
    assert_eq!(crt_end, 0x5300_03a8);
    assert_eq!(rd32(&emu.uc, CFW_KILLSW_MAGIC_VA), 0);
    assert_eq!(rd32(&emu.uc, CFW_KILLSW_FLAGS_VA), 0);
    assert_eq!(rd32(&emu.uc, CFW_KILLSW_FAULT_VA), 0);

    // (c) Literal MainTask boot_mode dispatch @ 0x53aa_1ffc + DecideBootMode @ 0x53aa_46ac.
    let bu = OBJ_BASE + 0x100;
    emu.set_bps(
        &[
            0x53aa_2028,
            0x53aa_209c,
            0x53aa_20c8,
            0x53aa_2168,
            STOCK_VA_NORMAL_BOOT,
        ],
        false,
    );
    for mode in 0u8..=10 {
        wr8(&mut emu.uc, bu + 0x78, mode);
        set_reg(&mut emu.uc, RegisterARM::R4, bu);
        let dst = emu.run_until(STOCK_VA_BOOT_MODE_FORK, RETURN_VA, 16, |_, _| None);
        if mode == 6 || mode == 10 {
            assert_eq!(dst, 0x53aa_20c8, "boot_mode={mode} -> FW update");
        } else if matches!(mode, 5 | 7 | 8) {
            assert_ne!(dst, STOCK_VA_NORMAL_BOOT, "boot_mode={mode}");
        } else {
            assert_eq!(dst, STOCK_VA_NORMAL_BOOT, "boot_mode={mode}");
        }
    }
    // DecideBootMode with CPU boot mode 1 (PLAY+Power) -> boot_mode == 1 (or 4 if 0x53ab6070 != 0).
    for (cpu_mode, flag, want_mode) in [(1u32, 0u32, 1u8), (1, 1, 4), (3, 0, 1)] {
        wr8(&mut emu.uc, bu + 0x78, 0xff);
        set_reg(&mut emu.uc, RegisterARM::R0, bu);
        set_reg(&mut emu.uc, RegisterARM::SP, STACK_TOP);
        set_reg(&mut emu.uc, RegisterARM::LR, RETURN_VA);
        emu.set_bps(&[0x5377_bb90, 0x53ab_6070, 0x53aa_40b0], false);
        let end = emu.run_until(0x53aa_46ac, RETURN_VA, 64, |u, bp| {
            match bp {
                0x5377_bb90 => set_reg(u, RegisterARM::R0, cpu_mode),
                0x53ab_6070 => set_reg(u, RegisterARM::R0, flag),
                _ => {}
            }
            Some(reg(u, RegisterARM::LR))
        });
        assert_eq!(end, RETURN_VA, "DecideBootMode({cpu_mode}, {flag})");
        let mut play_mode = [0u8; 1];
        emu.uc
            .mem_read(u64::from(bu + 0x78), &mut play_mode)
            .expect("read mode");
        assert_eq!(
            play_mode[0], want_mode,
            "CPU boot mode {cpu_mode} (flag={flag}) -> boot_mode={want_mode}"
        );
    }

    // (d) & (e) Fail-closed boot_gate matrix + all 62/62 hooks 100% stock.
    let cfg_all_on = encode_enable_cfg(&EnableConfig {
        enable: true,
        af: true,
        instant_ui: true,
        battery: true,
        wifi: true,
    });
    let cfg_dry = encode_enable_cfg(&EnableConfig {
        enable: false,
        af: true,
        instant_ui: true,
        battery: true,
        wifi: true,
    });
    let cfg_bad_crc = cfg_all_on.replace("wifi=1", "wifi=0");

    for mode in 1u8..=10 {
        emu.run_boot_gate(mode, false, 0, Some(cfg_all_on.as_bytes()));
        emu.assert_disarmed(
            BG_DIAG_NON_NORMAL_MODE,
            "gr4.5 OFF:PL",
            &format!("boot_mode={mode}"),
        );
    }
    emu.run_boot_gate(0, true, 0, Some(cfg_all_on.as_bytes()));
    emu.assert_disarmed(BG_DIAG_NON_NORMAL_MODE, "gr4.5 OFF:PL", "MENU+Power flag");
    for reason in [8u8, 9u8] {
        emu.run_boot_gate(0, false, reason, Some(cfg_all_on.as_bytes()));
        emu.assert_disarmed(
            BG_DIAG_NON_NORMAL_MODE,
            "gr4.5 OFF:PL",
            &format!("boot_reason={reason}"),
        );
    }
    // GR4-02/F5: Monochrome (0x0289), unknown (0x0000), and NULL SystemConfig* fail closed.
    for (lbl, mid) in [
        ("model=Monochrome(0x0289)", Some(0x0289)),
        ("model=0x0000", Some(0x0000)),
        ("model=NULL", None),
    ] {
        emu.run_boot_gate_with_model(0, false, 0, mid, Some(cfg_all_on.as_bytes()));
        emu.assert_disarmed(BG_DIAG_MODEL_BLOCK, "gr4.5 OFF:MD", lbl);
    }
    // GR IV HDF (0x028a) is explicitly allowed.
    emu.run_boot_gate_with_model(0, false, 0, Some(0x028a), Some(cfg_all_on.as_bytes()));
    assert_eq!(rd32(&emu.uc, CFW_KILLSW_MAGIC_VA), CFW_BOOT_MAGIC);
    assert_ne!(rd32(&emu.uc, CFW_KILLSW_FLAGS_VA), 0);
    assert_eq!(emu.run_about_ver_badge("HDF armed"), "Ver.1.21-gr4.5");

    for (label, file, exp_diag, exp_badge) in [
        (
            "missing ENABLE.CFG",
            None,
            BG_DIAG_STAT_FAIL,
            "gr4.5 OFF:CF",
        ),
        (
            "enable=0 dry-run",
            Some(cfg_dry.as_bytes()),
            BG_DIAG_ENABLE_ZERO,
            "gr4.5 OFF:0",
        ),
        (
            "bad-CRC ENABLE.CFG",
            Some(cfg_bad_crc.as_bytes()),
            BG_DIAG_CRC_FAIL,
            "gr4.5 OFF:CR",
        ),
    ] {
        emu.run_boot_gate(0, false, 0, file);
        emu.assert_disarmed(exp_diag, exp_badge, label);
        emu.verify_all_63_hooks_stock_off(label);
    }

    // R1: Full 62-hunk Mode-6 recovery proof with ENTIRE appended tail
    // `[0x5440_d000, 0x5500_0000)` UNMAPPED + literal stock `BOOT`
    // `0x50b0_0cdc..0x50b0_0d10` dynamic sector-load emulation for final RTOS length.
    assert!(
        patched_rtos.len() <= 0x0148_0000 && patched_rtos.len().is_multiple_of(512),
        "RTOS length {:#x} must be 512-B sector-aligned and within 20.5 MiB BOOT envelope",
        patched_rtos.len()
    );
    {
        let boot_part = patched_pt.get(PartitionKind::Boot).expect("patched BOOT");
        let boot_bytes =
            &uc_decoded[boot_part.payload_offset..boot_part.payload_offset + boot_part.payload_len];
        assert!(
            !boot_bytes
                .windows(4)
                .any(|w| w == (RTOS_STOCK_LEN as u32).to_le_bytes()),
            "stock BOOT must not hardcode stock RTOS length"
        );
        let mut boot_uc = Unicorn::new(Arch::ARM, Mode::ARM).expect("boot unicorn");
        boot_uc
            .mem_map(0x50b0_0000, 0x10_000, Prot::READ | Prot::EXEC)
            .expect("map BOOT");
        boot_uc
            .mem_write(0x50b0_0000, boot_bytes)
            .expect("write BOOT");
        boot_uc
            .mem_map(0x5800_0000, 0x10_000, Prot::READ | Prot::WRITE)
            .expect("map BOOT scratch");
        let ptab: u32 = 0x5800_1000;
        wr32(&mut boot_uc, ptab + 0x878, 0x5300_0000); // dst
        wr32(&mut boot_uc, ptab + 0x880, 0x1000); // lba
        wr32(&mut boot_uc, ptab + 0x884, patched_rtos.len() as u32); // final 21,365,760 B
        wr32(&mut boot_uc, ptab + 0x888, 0); // nsec = 0 -> ceil(size / 512)
        set_reg(&mut boot_uc, RegisterARM::R3, 0);
        set_reg(&mut boot_uc, RegisterARM::R6, ptab);
        set_reg(&mut boot_uc, RegisterARM::SP, 0x5800_ffc0);
        set_reg(&mut boot_uc, RegisterARM::CPSR, 0x1d3);
        boot_uc
            .emu_start(0x50b0_0cdc, 0x50b0_0d10, 0, 32)
            .expect("emulate BOOT sector-load");
        assert_eq!(reg(&boot_uc, RegisterARM::R0), 0x1000);
        assert_eq!(
            reg(&boot_uc, RegisterARM::R1),
            (patched_rtos.len() / 512) as u32,
            "BOOT must compute exact 41,730 sectors for final RTOS length"
        );
        assert_eq!(reg(&boot_uc, RegisterARM::R1), 41_730);
        assert_eq!(reg(&boot_uc, RegisterARM::R2), 0x5300_0000);
    }
    {
        let mut recovery_emu = RtosEmu::new_stock_span_only(patched_rtos);
        recovery_emu.verify_mode6_unmapped_tail_recovery();
    }

    // (f) All 16/16 (af, instant_ui, battery, wifi) toggle subsets!
    let ui_delay = GR4_UI_HUNKS.iter().find(|h| h.id == "UI-T1-11a").unwrap();
    let ui_delay_target = decode_arm_bl_target(ui_delay.va, ui_delay.expected_stock);
    let ui_goodbye = GR4_UI_HUNKS.iter().find(|h| h.id == "UI-T1-03").unwrap();
    let bt_sleep = GR4_BATT_HUNKS.iter().find(|h| h.id == "BT-T1-04").unwrap();
    let bt_sleep_target = decode_arm_bl_target(bt_sleep.va, bt_sleep.expected_stock);
    let wf_ipc = GR4_WIFI_HUNKS
        .iter()
        .find(|h| h.id == "WF-RT-T2-01")
        .unwrap();

    for mask in 0u8..16 {
        let cfg = EnableConfig {
            enable: true,
            af: (mask & 1) != 0,
            instant_ui: (mask & 2) != 0,
            battery: (mask & 4) != 0,
            wifi: (mask & 8) != 0,
        };
        let encoded = encode_enable_cfg(&cfg);
        emu.run_boot_gate(0, false, 0, Some(encoded.as_bytes()));

        if !cfg.is_any_active() {
            emu.assert_disarmed(
                BG_DIAG_NO_PILLAR,
                "gr4.5 OFF:0",
                "m=0 (enable=1, 0 pillars)",
            );
            continue;
        }

        let mut want_flags = CFW_FLAG_MASTER_ARMED;
        if cfg.af {
            want_flags |= CFW_FLAG_AF_DEFAULT;
        }
        if cfg.instant_ui {
            want_flags |= CFW_FLAG_INSTANT_UI_DEFAULT;
        }
        if cfg.battery {
            want_flags |= CFW_FLAG_BATTERY_DEFAULT;
        }
        if cfg.wifi {
            want_flags |= CFW_FLAG_WIFI_DEFAULT;
        }
        assert_eq!(
            emu.run_about_ver_badge(&format!("m={mask} badge")),
            "Ver.1.21-gr4.5",
            "m={mask} Camera Information badge"
        );
        assert_eq!(
            rd32(&emu.uc, CFW_KILLSW_MAGIC_VA),
            CFW_BOOT_MAGIC,
            "m={mask}"
        );
        assert_eq!(rd32(&emu.uc, CFW_KILLSW_FLAGS_VA), want_flags, "m={mask}");
        assert_eq!(rd32(&emu.uc, CFW_KILLSW_FAULT_VA), 0, "m={mask}");
        assert_eq!(
            rd32(&emu.uc, GR4_LINUX_IPC_VA),
            GR4_LINUX_IPC_MAGIC,
            "m={mask}"
        );
        assert_eq!(
            rd32(&emu.uc, GR4_LINUX_IPC_FLAGS_VA),
            want_flags,
            "m={mask}"
        );
        assert_eq!(
            rd32(&emu.uc, GR4_UI_STATE_VA),
            if cfg.instant_ui {
                GR4_UI_STATE_MAGIC
            } else {
                0
            },
            "m={mask}"
        );
        assert_eq!(
            rd32(&emu.uc, GR4_BATT_STATE_VA),
            if cfg.battery { GR4_BATT_STATE_MAGIC } else { 0 },
            "m={mask}"
        );
        assert_eq!(
            rd32(&emu.uc, GR4_WIFI_STATE_VA),
            0,
            "m={mask}: G4WF zeroed at boot"
        );

        // AF: all 23 trampolines dispatch to handler iff (cfg.af && default_enabled).
        for h in &GR4_CFW_AF_HUNKS {
            let w1c = rd32(&emu.uc, h.trampoline_va + 0x1c);
            let handler_va = if (w1c & 0xff00_0000) == 0xea00_0000 {
                // F8: +0x1c is `b <name>_chk`; `.word handler` lives at chk_va + 0x40.
                let imm24 = ((w1c & 0x00ff_ffff) as i32) << 8 >> 8;
                let chk_va = ((h.trampoline_va + 0x1c) as i64 + 8 + (imm24 as i64) * 4) as u32;
                rd32(&emu.uc, chk_va + 0x40) & !1
            } else {
                w1c & !1
            };
            emu.set_bps(&[h.stock_target_va, handler_va], false);
            set_reg(&mut emu.uc, RegisterARM::SP, STACK_TOP);
            let dst = emu.run_until(h.va, RETURN_VA, 64, |_, _| None);
            let want = if cfg.af && h.default_enabled() {
                handler_va
            } else {
                h.stock_target_va
            };
            assert_eq!(dst, want, "m={mask} AF {}", h.id);
        }

        // UI: UI-T1-11a (100 ms -> 10 ms iff ui) & UI-T1-03 (goodbye skip iff ui).
        emu.set_bps(&[ui_delay_target], false);
        set_reg(&mut emu.uc, RegisterARM::R0, 100);
        set_reg(&mut emu.uc, RegisterARM::SP, STACK_TOP);
        assert_eq!(
            emu.run_until(ui_delay.va, RETURN_VA, 64, |_, _| None),
            ui_delay_target
        );
        assert_eq!(
            reg(&emu.uc, RegisterARM::R0),
            if cfg.instant_ui { 10 } else { 100 },
            "m={mask} UI-T1-11a"
        );
        emu.set_bps(&[0x531b_b1a8, 0x531b_b22c], false);
        set_reg(&mut emu.uc, RegisterARM::SP, STACK_TOP);
        let gb = emu.run_until(ui_goodbye.va, RETURN_VA, 64, |_, _| None);
        assert_eq!(
            gb,
            if cfg.instant_ui {
                0x531b_b1a8
            } else {
                0x531b_b22c
            },
            "m={mask} UI-T1-03"
        );

        // BATT: BT-T1-04 (sleep sec 300 -> 10 iff battery, else 300).
        emu.set_bps(&[bt_sleep_target], false);
        set_reg(&mut emu.uc, RegisterARM::R0, OBJ_BASE + 0x5000);
        set_reg(&mut emu.uc, RegisterARM::SP, STACK_TOP);
        let stop = emu.run_until(bt_sleep.va, bt_sleep.va + 4, 128, |u, bp| {
            assert_eq!(bp, bt_sleep_target);
            set_reg(u, RegisterARM::R0, 300);
            Some(reg(u, RegisterARM::LR))
        });
        assert_eq!(stop, bt_sleep.va + 4, "m={mask} BT-T1-04");
        assert_eq!(
            reg(&emu.uc, RegisterARM::R0),
            if cfg.battery { 10 } else { 300 },
            "m={mask} BT-T1-04"
        );

        // WIFI: WF-RT-T2-01 (10000 -> 15000 ms iff wifi, even with G4WF seeded).
        wr32(&mut emu.uc, GR4_WIFI_STATE_VA + 4, 0x7);
        wr32(&mut emu.uc, GR4_WIFI_STATE_VA, WF_STATE_MAGIC);
        emu.set_bps(&[wf_ipc.stock_target_va], false);
        set_reg(&mut emu.uc, RegisterARM::R3, 10_000);
        set_reg(&mut emu.uc, RegisterARM::SP, STACK_TOP);
        assert_eq!(
            emu.run_until(wf_ipc.va, RETURN_VA, 128, |_, _| None),
            wf_ipc.stock_target_va
        );
        assert_eq!(
            reg(&emu.uc, RegisterARM::R3),
            if cfg.wifi { 15_000 } else { 10_000 },
            "m={mask} WF-RT-T2-01"
        );
    }

    // (g) Composed INITFS check on the Unicorn-decoded INITFS partition.
    let tree = parse_squashfs_lz4(patched_initfs).expect("parse patched INITFS");
    assert_eq!(verify_fenced_firmware_tree(&tree).expect("fw fence"), 25);
    let pb = pinned_patch_bundle().expect("pinned bundle");
    for ov in &pb.initfs_overlays {
        let node = tree
            .get(&ov.path)
            .unwrap_or_else(|| panic!("missing overlay {}", ov.path));
        let SquashfsNodeKind::RegularFile(data) = &node.kind else {
            panic!("overlay {} not regular file", ov.path);
        };
        assert_eq!(data.len(), ov.output_len, "{}", ov.path);
        assert_eq!(sha256_hex(data), ov.output_sha256, "{}", ov.path);
    }
    let rc_node = tree.get("etc/rc.local").expect("rc.local");
    let SquashfsNodeKind::RegularFile(rc_bytes) = &rc_node.kind else {
        panic!("rc.local not regular");
    };
    let rc = std::str::from_utf8(rc_bytes).expect("rc.local utf8");
    let mounted_pos = rc.find("/tmp/mounted").expect("/tmp/mounted");
    let af_pos = rc
        .find("/usr/bin/gr4-af-camd-start.sh")
        .expect("af-camd hook");
    assert!(
        af_pos > mounted_pos,
        "af-camd hook must run after /tmp/mounted"
    );
    assert!(rc.contains("GR4_UI_T2"), "UI marker in rc.local");
    assert!(rc.contains("gr4_load_iw612.sh"), "BATT marker in rc.local");
    assert!(rc.contains("gr4_wifi_lib.sh"), "WIFI marker in rc.local");

    // (h) Stock numeric DSP version & 1-step stock v1.21 restore compatibility:
    //     BG-02 leaves `GetDspVersion` (`0x53aa_1c74`) untouched at `0x0115_0a0c`
    //     (`1.21.10.12`), so `FwUpdate::CheckVersion` (`0x5385_9240`) STILL accepts
    //     stock `v1.21` `fwdc248b.bin` (and rejects downgrades like `v1.20`).
    {
        emu.set_bps(&[], false);
        set_reg(&mut emu.uc, RegisterARM::SP, STACK_TOP);
        set_reg(&mut emu.uc, RegisterARM::LR, RETURN_VA);
        assert_eq!(
            emu.run_until(0x53aa_1c74, RETURN_VA, 32, |_, _| None),
            RETURN_VA
        );
        let dsp_ver = reg(&emu.uc, RegisterARM::R0);
        assert_eq!(
            dsp_ver, 0x0115_0a0c,
            "GetDspVersion must stay 1.21.10.12 so stock v1.21 restore works"
        );

        let fwu = OBJ_BASE + 0x7000;
        let sys_obj = OBJ_BASE + 0x7200;
        wr32(&mut emu.uc, fwu + 0x08, sys_obj);
        wr32(&mut emu.uc, fwu + 0x2c, OBJ_BASE + 0x7300);
        wr32(&mut emu.uc, fwu + 0x40, 2); // fw_type = 2 (standard fwdc248b.bin)
        wr32(&mut emu.uc, fwu + 0x4c, 1); // non-null
        wr8(&mut emu.uc, fwu + 0x52, 0);
        // Stack canary pointer at 0x5438_dc74 (in RO data) -> ensure mapped & readable.
        for (cand_dsp_hi, cand_dsp_lo, expect_accept, tag) in [
            (0x0115u16, 0x0a0cu16, 1u32, "stock v1.21 restore accepted"),
            (0x0114u16, 0x0a0cu16, 0u32, "downgrade v1.20 rejected"),
        ] {
            emu.set_bps(&[0x5385_cae4, 0x5377_b9b4, 0x5377_b9f8], false);
            set_reg(&mut emu.uc, RegisterARM::R0, fwu);
            set_reg(&mut emu.uc, RegisterARM::SP, STACK_TOP);
            set_reg(&mut emu.uc, RegisterARM::LR, RETURN_VA);
            let stop = emu.run_until(0x5385_9240, RETURN_VA, 2_000, |u, bp| {
                match bp {
                    0x5385_cae4 => {
                        let p_dsp_hi = reg(u, RegisterARM::R2);
                        let p_dsp_lo = reg(u, RegisterARM::R3);
                        let sp = reg(u, RegisterARM::SP);
                        let p_cpu_hi = rd32(u, sp);
                        let p_cpu_lo = rd32(u, sp + 4);
                        u.mem_write(u64::from(p_dsp_hi), &cand_dsp_hi.to_le_bytes())
                            .unwrap();
                        u.mem_write(u64::from(p_dsp_lo), &cand_dsp_lo.to_le_bytes())
                            .unwrap();
                        u.mem_write(u64::from(p_cpu_hi), &0x0115u16.to_le_bytes())
                            .unwrap();
                        u.mem_write(u64::from(p_cpu_lo), &0x0000u16.to_le_bytes())
                            .unwrap();
                        set_reg(u, RegisterARM::R0, 1);
                    }
                    0x5377_b9b4 => set_reg(u, RegisterARM::R0, dsp_ver),
                    0x5377_b9f8 => set_reg(u, RegisterARM::R0, 0x0115_0000),
                    _ => unreachable!(),
                }
                Some(reg(u, RegisterARM::LR))
            });
            assert_eq!(stop, RETURN_VA, "{tag}");
            assert_eq!(reg(&emu.uc, RegisterARM::R0), expect_accept, "{tag}");
        }
    }

    // (i) Non-blocking post-spawn `BG-01` ordering & concurrent `CFW_KILLSW`
    //     publication atomicity (`v1.21-gr4.4`):
    //     1. Cold-binary proof on real `MainTask` (`0x53aa_2254..0x53aa_2398`):
    //        SYS/lens (`0x535a_f270` @ `0x53aa_2258`), `APP` (`0x5318_3a70` @
    //        `0x53aa_2298`), `FE` (`0x5360_84f4` @ `0x53aa_22b8`), `BE`
    //        (`0x536b_73a8` @ `0x53aa_22d8`), sound preload (`0x53aa_31a0` @
    //        `0x53aa_2310`), and boot-complete `EventFlag::Set` (`0x53aa_3a4c`
    //        @ `0x53aa_2388`) ALL precede `BG-01`'s sole caller `0x53aa_2390`
    //        (`bl 0x53aa_3a54`), which executes unconditionally before
    //        `0x53aa_2394`'s retail-boot exit (`beq 0x53aa_2078`). Legacy
    //        pre-spawn site `0x53aa_3cac` remains 100% stock (`mov r12, sp`).
    //        Recovery/updater modes `{5, 6, 7, 8, 10}` never enter `0x53aa_2254`.
    //     2. Concurrent `CFW_KILLSW` reader audit across all 60 pillar hooks +
    //        `BG-02` during pre-arm (`0, 0, 0`), both mid-publish windows
    //        (`magic="GR41", flags=0` and `magic=0, flags=full_armed` with
    //        `G4IU`/`G4BT`/`G4WF` populated), and post-arm publication.
    {
        let bl_dst = |va: u32| -> u32 {
            let w = rd32(&emu.uc, va);
            assert_eq!(w >> 24, 0xeb, "expected unconditional BL at {va:#010x}");
            decode_arm_bl_target(va, w.to_le_bytes())
        };
        assert_eq!(bl_dst(0x53aa_2258), 0x535a_f270, "SYS/lens spawn");
        assert_eq!(bl_dst(0x53aa_2290), 0x53aa_3cac, "stock pre-spawn check");
        assert_eq!(
            rd32(&emu.uc, 0x53aa_3cac),
            0xe1a0_c00d,
            "legacy pre-spawn 0x53aa3cac must remain untouched stock mov r12, sp"
        );
        assert_eq!(bl_dst(0x53aa_2298), 0x5318_3a70, "APP (UI) spawn");
        assert_eq!(bl_dst(0x53aa_22b8), 0x5360_84f4, "FE (LiveView/AF) spawn");
        assert_eq!(bl_dst(0x53aa_22d8), 0x536b_73a8, "BE spawn");
        assert_eq!(bl_dst(0x53aa_2310), 0x53aa_31a0, "sound preload");
        assert_eq!(
            bl_dst(0x53aa_2388),
            0x53aa_3a4c,
            "boot-complete EventFlag::Set"
        );
        assert_eq!(
            bl_dst(STOCK_VA_BOOT_GATE_CALLER),
            GR4_BOOT_GATE_HUNK.va,
            "BG-01 must be called at post-spawn 0x53aa2390"
        );
        const {
            assert!(STOCK_VA_BOOT_GATE_CALLER > 0x53aa_22d8);
        }
        assert_eq!(rd32(&emu.uc, 0x53aa_2394), 0xe350_0000, "cmp r0, #0");
        assert_eq!(rd32(&emu.uc, 0x53aa_2398), 0x0aff_ff36, "beq 0x53aa2078");
        // Verify Mode-5/6/7/8/10 jump table entries do not target normal boot 0x53aa2254.
        for (mode, jt_va) in [
            (5u8, 0x53aa_2010u32),
            (6, 0x53aa_2014),
            (7, 0x53aa_2018),
            (8, 0x53aa_201c),
            (10, 0x53aa_2024),
        ] {
            let arm = rd32(&emu.uc, jt_va);
            assert!(
                arm < 0x53aa_2254,
                "recovery mode {mode} arm {arm:#010x} must stay outside normal boot"
            );
        }

        // Verify 0x53aa_228c..0x53aa_2390 is strictly straight-line (no non-BL branches)
        // and no branch in recovery arms 0x53aa_2028..0x53aa_2254 enters 0x53aa_2254..0x53aa_239c.
        for va in (0x53aa_228cu32..0x53aa_2390).step_by(4) {
            let w = rd32(&emu.uc, va);
            if (w >> 28) != 0xf && (w & 0x0f00_0000) == 0x0a00_0000 {
                panic!("unexpected non-BL branch at {va:#010x} ({w:#010x}) before BG-01");
            }
        }
        for va in (0x53aa_2028u32..0x53aa_2254).step_by(4) {
            let w = rd32(&emu.uc, va);
            if (w >> 28) != 0xf && (w & 0x0e00_0000) == 0x0a00_0000 {
                let imm = ((w & 0x00ff_ffff) as i32) << 8 >> 6;
                let dst = (i64::from(va) + 8 + i64::from(imm)) as u32;
                assert!(
                    !(0x53aa_2254..0x53aa_239c).contains(&dst),
                    "recovery arm branch {va:#010x} -> {dst:#010x} must not enter normal boot"
                );
            }
        }

        // Concurrent reader states while APP/FE/BE run in parallel with SD mount:
        let full_armed_flags =
            cfw_enable_flags_from_mask(parse_enable_cfg_mask(cfg_all_on.as_bytes()));
        assert_ne!(full_armed_flags, 0);
        // Pre-populate RTOS pillar states (G4IU/G4BT/G4WF) to prove NO reader
        // touches or activates on them before BOTH magic=="GR41" AND flags!=0.
        wr32(&mut emu.uc, GR4_UI_STATE_VA, GR4_UI_STATE_MAGIC);
        wr32(&mut emu.uc, GR4_UI_STATE_VA + 4, 0x07ff);
        wr32(&mut emu.uc, GR4_BATT_STATE_VA, GR4_BATT_STATE_MAGIC);
        wr32(&mut emu.uc, GR4_BATT_STATE_VA + 4, 0x73ff);
        wr32(&mut emu.uc, GR4_WIFI_STATE_VA, GR4_WIFI_STATE_MAGIC);
        wr32(&mut emu.uc, GR4_WIFI_STATE_VA + 4, 0x0003);
        for (tag, magic, flags, fault) in [
            ("pre-arm-zero", 0u32, 0u32, 0u32),
            ("mid-publish-magic-only", CFW_BOOT_MAGIC, 0, 0),
            ("mid-publish-flags-only", 0, full_armed_flags, 0),
        ] {
            wr32(&mut emu.uc, CFW_KILLSW_MAGIC_VA, magic);
            wr32(&mut emu.uc, CFW_KILLSW_FLAGS_VA, flags);
            wr32(&mut emu.uc, CFW_KILLSW_FAULT_VA, fault);
            assert_eq!(
                emu.verify_60_pillar_hooks_stock_off(tag),
                EXPECTED_RELEASE_V1_HUNK_COUNT - 2,
                "{tag}: all 60 pillar hooks must stay 100% stock-off"
            );
            assert_eq!(
                emu.run_about_ver_badge(tag),
                "gr4.5 OFF",
                "{tag}: BG-02 must report clean OFF with zero torn state"
            );
        }

        // Now complete post-spawn BG-01 publication and verify atomic activation
        // across all 4 pillars + G4LX (~flags complement) + BG-02 badge.
        emu.run_boot_gate(0, false, 0, Some(cfg_all_on.as_bytes()));
        assert_eq!(rd32(&emu.uc, CFW_KILLSW_MAGIC_VA), CFW_BOOT_MAGIC);
        assert_eq!(rd32(&emu.uc, CFW_KILLSW_FLAGS_VA), full_armed_flags);
        assert_eq!(rd32(&emu.uc, CFW_KILLSW_FAULT_VA), 0);
        assert_eq!(rd32(&emu.uc, GR4_LINUX_IPC_VA), GR4_LINUX_IPC_MAGIC);
        assert_eq!(rd32(&emu.uc, GR4_LINUX_IPC_FLAGS_VA), full_armed_flags);
        assert_eq!(rd32(&emu.uc, GR4_LINUX_IPC_VA + 8), !full_armed_flags);
        assert_eq!(rd32(&emu.uc, GR4_LINUX_IPC_VA + 0x0c), CFW_BOOT_MAGIC);
        assert_eq!(emu.run_about_ver_badge("post-arm-all"), "Ver.1.21-gr4.5");

        // BG-02 fault-mask matrix ("gr4.5 FXXXXXXXX") & exhaustive disarm codes ("gr4.5 OFF:<code>").
        for (tag, fault, want) in [
            ("fault-af-b0", 0x0000_0001u32, "gr4.5 F00000001"),
            ("fault-ui", CFW_FLAG_INSTANT_UI_DEFAULT, "gr4.5 F00300000"),
            ("fault-master", 0x8000_0000u32, "gr4.5 F80000000"),
            ("fault-hex-af", 0xdead_beefu32, "gr4.5 FDEADBEEF"),
        ] {
            wr32(&mut emu.uc, CFW_KILLSW_MAGIC_VA, CFW_BOOT_MAGIC);
            wr32(&mut emu.uc, CFW_KILLSW_FLAGS_VA, full_armed_flags);
            wr32(&mut emu.uc, CFW_KILLSW_FAULT_VA, fault);
            assert_eq!(emu.run_about_ver_badge(tag), want, "{tag}");
        }
        for (diag, want) in [
            (BG_DIAG_NO_CARD, "gr4.5 OFF:SD"),
            (BG_DIAG_MOUNT_WAIT_FAIL, "gr4.5 OFF:MT"),
            (BG_DIAG_STAT_FAIL, "gr4.5 OFF:CF"),
            (BG_DIAG_ATTR_OR_SIZE, "gr4.5 OFF:SZ"),
            (BG_DIAG_OPEN_FAIL, "gr4.5 OFF:OP"),
            (BG_DIAG_READ_FAIL, "gr4.5 OFF:RD"),
            (BG_DIAG_CRC_FAIL, "gr4.5 OFF:CR"),
            (BG_DIAG_ENABLE_ZERO, "gr4.5 OFF:0"),
            (BG_DIAG_NO_PILLAR, "gr4.5 OFF:0"),
            (BG_DIAG_MODEL_BLOCK, "gr4.5 OFF:MD"),
            (BG_DIAG_NON_NORMAL_MODE, "gr4.5 OFF:PL"),
        ] {
            wr32(&mut emu.uc, CFW_KILLSW_MAGIC_VA, cfw_diag_magic(diag));
            wr32(&mut emu.uc, CFW_KILLSW_FLAGS_VA, 0);
            wr32(&mut emu.uc, CFW_KILLSW_FAULT_VA, 0);
            assert_eq!(
                emu.run_about_ver_badge(&format!("diag={diag}")),
                want,
                "diag={diag}"
            );
        }
        for (tag, magic, flags) in [
            ("oob-diag", cfw_diag_magic(BG_DIAG_MAX + 1), 0u32),
            ("garbage-magic", 0xdead_beefu32, 0u32),
            ("no-pillar-bits", CFW_BOOT_MAGIC, CFW_FLAG_MASTER_ARMED),
            (
                "master-clear",
                CFW_BOOT_MAGIC,
                full_armed_flags & !CFW_FLAG_MASTER_ARMED,
            ),
        ] {
            wr32(&mut emu.uc, CFW_KILLSW_MAGIC_VA, magic);
            wr32(&mut emu.uc, CFW_KILLSW_FLAGS_VA, flags);
            wr32(&mut emu.uc, CFW_KILLSW_FAULT_VA, 0);
            assert_eq!(emu.run_about_ver_badge(tag), "gr4.5 OFF", "{tag}");
        }
    }

    println!(
        "UC-REL-01 PASS: stock FwDecoder+RELC decoded {} B (0 diff, sha256={}), \
         CRT auto-zero OK, post-spawn BG-01 @ 0x53aa3a54 + concurrent KILLSW OK, \
         boot_mode 0..10 + PLAY(1) + MENU+Power(6) OK, \
         Mode-6 unmapped-tail OK, 62/62 hooks stock-OFF x3 (missing/enable=0/bad-CRC), \
         16/16 toggle subsets (368 AF + 32 UI + 16 BATT + 16 WIFI + 16 BG-02 badges) OK, \
         GetDspVersion 0x01150a0c + FwUpdate::CheckVersion stock-restore OK, \
         INITFS {} overlays + 25/25 lib/firmware/* OK",
        uc_decoded.len(),
        &PINNED_RELEASE_V1_UNPACKED_SHA256[..12],
        pb.initfs_overlays.len()
    );
}
