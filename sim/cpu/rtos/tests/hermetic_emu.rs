//! Hermetic Unicorn 2.1.5 ARM32 Cortex-A7 + VFPv4/NEON, AAPCS/redzone/watchdog
//! fault-injection, in-RAM `PatchOverlay` safety-fence, and freestanding C++17
//! code-cave tests. Runs cleanly with `GR_FW_DIR` unset (zero firmware blobs).

use std::cell::Cell;
use std::collections::BTreeMap;
use std::rc::Rc;

use gr_af_hooks::{
    build_gr3_sw_focus_limiter_cave, build_gr3_zaf_conf_neon_cave, build_gr4_zaf_conf_neon_cave,
    compile_inline_cpp_cave, CaveBuildError, CaveIsa, CaveToolchain, InlineCaveSpec,
    GR3_SW_FOCUS_LIMITER_CAVE_MAX, ZAF_CONF_NEON_CAVE_MAX,
};
use gr_sim_cpu_rtos::{
    encode_branch_link, sha256_hex, A7RtosImage, A7RtosLayout, AddrRange, CallSpec, EmuError,
    MemoryFaultKind, MmioStub, PatchError, PatchOverlay, RedzoneZone, RtosHarness, StubAction,
    CALLER_SP_VA, PAGE_SIZE, STACK_BASE_VA,
};

const BASE_VA: u32 = 0x5300_0000;
const TEXT_END_VA: u32 = 0x5300_2000;
const RODATA_END_VA: u32 = 0x5300_3000;
const DATA_VMA_VA: u32 = 0x5500_0000;

fn synthetic_layout() -> A7RtosLayout {
    A7RtosLayout {
        name: "synthetic_a7rtos",
        base_va: BASE_VA,
        image_size: RODATA_END_VA - BASE_VA,
        text_end_va: TEXT_END_VA,
        data_lma_va: TEXT_END_VA + 0x100,
        data_vma_va: DATA_VMA_VA,
        data_size: 0x100,
        bss_range: Some(AddrRange::new(DATA_VMA_VA + 0x100, DATA_VMA_VA + 0x1000)),
        allowed_text_patch: AddrRange::new(BASE_VA + 0x100, TEXT_END_VA),
        forbidden_zones: vec![
            (
                "A7RTOS exception vectors",
                AddrRange::new(BASE_VA, BASE_VA + 0x100),
            ),
            (
                "SRIC/FDRVPARA peripheral MMIO",
                AddrRange::new(0x4000_0000, 0x5000_0000),
            ),
        ],
        cave_windows: vec![
            AddrRange::new(BASE_VA + 0x0800, BASE_VA + 0x1400),
            AddrRange::new(BASE_VA + 0x1800, BASE_VA + 0x1c00),
        ],
        cpu_mhz: 600,
    }
}

fn image_with_arm_fn(offset: usize, insns: &[u32]) -> A7RtosImage {
    let layout = synthetic_layout();
    let mut bytes = vec![0u8; layout.image_size as usize];
    for (i, &w) in insns.iter().enumerate() {
        let p = offset + i * 4;
        bytes[p..p + 4].copy_from_slice(&w.to_le_bytes());
    }
    // Seed a known `.rodata` constant and an initialized `.data` LMA word.
    bytes[0x2000..0x2004].copy_from_slice(&0xcafe_babe_u32.to_le_bytes());
    bytes[0x2100..0x2104].copy_from_slice(&0x1234_5678_u32.to_le_bytes());
    // Fill second cave window with uniform 0xFF padding to test 0xFF cave support.
    bytes[0x1800..0x1c00].fill(0xFF);
    A7RtosImage::from_synthetic(layout, bytes)
}

#[test]
fn vfpv4_and_neon_enabled_and_execute_cleanly() {
    // Compiled C++17 exercising both 128-bit NEON (vabdq_u16 + vpaddlq_u16) and
    // VFPv4 fused float math + callee-saved d8..d15 register pressure.
    let tc = CaveToolchain::discover().expect("LLVM toolchain");
    let cave = compile_inline_cpp_cave(
        &tc,
        &InlineCaveSpec {
            cpp_source: r#"
                #include <arm_neon.h>
                #include <stdint.h>
                extern "C" __attribute__((section(".text.entry"), used))
                uint32_t neon_vfp_kernel(const uint16_t* a, const uint16_t* b, float scale) {
                    const uint16x8_t va = vld1q_u16(a);
                    const uint16x8_t vb = vld1q_u16(b);
                    const uint16x8_t diff = vabdq_u16(va, vb);
                    const uint64x2_t acc = vpaddlq_u32(vpaddlq_u16(diff));
                    const uint32_t sad = static_cast<uint32_t>(
                        vgetq_lane_u64(acc, 0) + vgetq_lane_u64(acc, 1));
                    // Force VFPv4 arithmetic across live locals.
                    const float scaled = static_cast<float>(sad) * scale + 0.5f;
                    return static_cast<uint32_t>(scaled);
                }
            "#,
            entry_symbol: "neon_vfp_kernel",
            cave_va: BASE_VA + 0x0800,
            max_size: 0x400,
            isa: CaveIsa::Arm,
            extra_symbols: BTreeMap::new(),
        },
    )
    .expect("compile NEON+VFP kernel");

    let stock = image_with_arm_fn(0x100, &[0xe12f_ff1e]);
    let mut overlay = PatchOverlay::new();
    overlay.add_compiled_cave(&cave);
    let patched = overlay.apply(&stock).expect("apply cave").image;

    let mut h = RtosHarness::new(patched).expect("harness");
    let (cpacr, fpexc) = h.vfp_neon_control_regs();
    assert_eq!(cpacr & 0x00f0_0000, 0x00f0_0000, "CPACR cp10/cp11 full");
    assert_eq!(cpacr & 0xc000_0000, 0, "CPACR ASEDIS & D32DIS clear");
    assert_ne!(fpexc & (1 << 30), 0, "FPEXC.EN set");

    let a = [100u16, 250, 400, 550, 700, 850, 1000, 1150];
    let b = [110u16, 230, 430, 510, 750, 790, 1070, 1070]; // diffs: 10+20+30+40+50+60+70+80 = 360
    let a_buf = h.alloc_u16_waveform(&a).unwrap();
    let b_buf = h.alloc_u16_waveform(&b).unwrap();

    let mut spec = CallSpec::new(cave.entry_va, [a_buf.start, b_buf.start, 0, 0]);
    spec.s_args = [1.5, 0.0, 0.0, 0.0];
    let out = h.call(&spec).expect("execute NEON+VFP kernel");
    assert_eq!(out.r0, 540);
    assert!(out.non_stack_writes.is_empty());
}

#[test]
fn negative_detects_callee_saved_gpr_vfp_sp_and_redzone_clobbers() {
    // 1. Deliberate `r4` clobber: `eor r4, r4, #1; bx lr`
    let mut h = RtosHarness::new(image_with_arm_fn(0x100, &[0xe224_4001, 0xe12f_ff1e])).unwrap();
    let err = h.call(&CallSpec::new(BASE_VA + 0x100, [0; 4])).unwrap_err();
    assert!(
        matches!(err, EmuError::CalleeSavedClobbered { reg: "r4", .. }),
        "expected r4 clobber, got {err:?}"
    );

    // 2. Deliberate `r11` clobber: `add r11, r11, #4; bx lr`
    let mut h = RtosHarness::new(image_with_arm_fn(0x100, &[0xe28b_b004, 0xe12f_ff1e])).unwrap();
    let err = h.call(&CallSpec::new(BASE_VA + 0x100, [0; 4])).unwrap_err();
    assert!(
        matches!(err, EmuError::CalleeSavedClobbered { reg: "r11", .. }),
        "expected r11 clobber, got {err:?}"
    );

    // 3. Deliberate `d8` (VFP/NEON callee-saved) clobber: `veor d8, d8, d8; bx lr`
    let mut h = RtosHarness::new(image_with_arm_fn(0x100, &[0xf308_8118, 0xe12f_ff1e])).unwrap();
    let err = h.call(&CallSpec::new(BASE_VA + 0x100, [0; 4])).unwrap_err();
    assert!(
        matches!(err, EmuError::CalleeSavedClobbered { reg: "d8", .. }),
        "expected d8 clobber, got {err:?}"
    );

    // 4. Deliberate `d15` clobber: `veor d15, d15, d15; bx lr`
    let mut h = RtosHarness::new(image_with_arm_fn(0x100, &[0xf30f_f11f, 0xe12f_ff1e])).unwrap();
    let err = h.call(&CallSpec::new(BASE_VA + 0x100, [0; 4])).unwrap_err();
    assert!(
        matches!(err, EmuError::CalleeSavedClobbered { reg: "d15", .. }),
        "expected d15 clobber, got {err:?}"
    );

    // 5. Deliberate `sp` leak: `sub sp, sp, #8; bx lr`
    let mut h = RtosHarness::new(image_with_arm_fn(0x100, &[0xe24d_d008, 0xe12f_ff1e])).unwrap();
    let err = h.call(&CallSpec::new(BASE_VA + 0x100, [0; 4])).unwrap_err();
    assert!(
        matches!(
            err,
            EmuError::StackPointerMismatch {
                expected: CALLER_SP_VA,
                actual,
            } if actual == CALLER_SP_VA - 8
        ),
        "expected sp mismatch, got {err:?}"
    );

    // 6. Deliberate upper caller-frame redzone overwrite: `str r0, [sp, #16]; bx lr`
    let mut h = RtosHarness::new(image_with_arm_fn(0x100, &[0xe58d_0010, 0xe12f_ff1e])).unwrap();
    let err = h
        .call(&CallSpec::new(BASE_VA + 0x100, [0xdead_beef, 0, 0, 0]))
        .unwrap_err();
    assert!(
        matches!(
            err,
            EmuError::StackRedzoneClobbered {
                zone: RedzoneZone::AboveCallerSp,
                addr,
                ..
            } if addr == CALLER_SP_VA + 16
        ),
        "expected upper redzone corruption, got {err:?}"
    );

    // 7. Deliberate lower stack-guard redzone overwrite: `str r1, [r0]; bx lr` @ STACK_BASE_VA+8
    let mut h = RtosHarness::new(image_with_arm_fn(0x100, &[0xe580_1000, 0xe12f_ff1e])).unwrap();
    let err = h
        .call(&CallSpec::new(
            BASE_VA + 0x100,
            [STACK_BASE_VA + 8, 0x1122_3344, 0, 0],
        ))
        .unwrap_err();
    assert!(
        matches!(
            err,
            EmuError::StackRedzoneClobbered {
                zone: RedzoneZone::BelowStackFloor,
                addr,
                ..
            } if addr == STACK_BASE_VA + 8
        ),
        "expected lower redzone corruption, got {err:?}"
    );

    // 8. Unexpected write to valid mapped scratch RAM outside allowed_write_ranges.
    let mut h = RtosHarness::new(image_with_arm_fn(0x100, &[0xe580_1000, 0xe12f_ff1e])).unwrap();
    let rogue = h.alloc_scratch(16, 8).unwrap();
    let err = h
        .call(&CallSpec::new(BASE_VA + 0x100, [rogue.start, 7, 0, 0]))
        .unwrap_err();
    assert!(
        matches!(
            err,
            EmuError::UnexpectedMemoryWrite {
                pc,
                addr,
                size: 4,
            } if pc == BASE_VA + 0x100 && addr == rogue.start
        ),
        "expected unexpected write error, got {err:?}"
    );
}

#[test]
fn fail_closed_on_text_rodata_writes_nx_fetch_unmapped_mmio_and_infinite_loop() {
    // `str r1, [r0]; bx lr`
    let mut h = RtosHarness::new(image_with_arm_fn(
        0x100,
        &[
            0xe580_1000, // 0x100: str r1, [r0]
            0xe12f_ff1e, // 0x104: bx lr
            0xe590_0000, // 0x108: ldr r0, [r0]
            0xe12f_ff1e, // 0x10c: bx lr
            0xeaff_fffe, // 0x110: b .  (infinite loop)
        ],
    ))
    .unwrap();

    // 1. Write to `.text` traps fail-closed and leaves `.text` intact.
    let err = h
        .call(&CallSpec::new(BASE_VA + 0x100, [BASE_VA + 0x200, 99, 0, 0]))
        .unwrap_err();
    assert!(
        matches!(
            err,
            EmuError::IllegalMemoryAccess {
                kind: MemoryFaultKind::WriteProtected,
                pc,
                addr,
                size: 4,
            } if pc == BASE_VA + 0x100 && addr == BASE_VA + 0x200
        ),
        "expected .text WriteProtected, got {err:?}"
    );

    // 2. Reading `.rodata` succeeds, but writing `.rodata` traps fail-closed.
    let ro = h
        .call(&CallSpec::new(BASE_VA + 0x108, [TEXT_END_VA, 0, 0, 0]))
        .unwrap();
    assert_eq!(ro.r0, 0xcafe_babe);
    let err = h
        .call(&CallSpec::new(BASE_VA + 0x100, [TEXT_END_VA, 1, 0, 0]))
        .unwrap_err();
    assert!(matches!(
        err,
        EmuError::IllegalMemoryAccess {
            kind: MemoryFaultKind::WriteProtected,
            addr: TEXT_END_VA,
            size: 4,
            ..
        }
    ));

    // 3. Executing from `.rodata` or `.data` (non-executable) traps fail-closed.
    let err = h.call(&CallSpec::new(TEXT_END_VA, [0; 4])).unwrap_err();
    assert!(matches!(
        err,
        EmuError::IllegalMemoryAccess {
            kind: MemoryFaultKind::FetchProtected,
            addr: TEXT_END_VA,
            ..
        }
    ));
    assert_eq!(h.read_u32(DATA_VMA_VA).unwrap(), 0x1234_5678);
    let err = h.call(&CallSpec::new(DATA_VMA_VA, [0; 4])).unwrap_err();
    assert!(matches!(
        err,
        EmuError::IllegalMemoryAccess {
            kind: MemoryFaultKind::FetchProtected,
            addr: DATA_VMA_VA,
            ..
        }
    ));

    // 4. Unmapped peripheral MMIO fails closed; registered stub page works; next page still traps.
    let err = h
        .call(&CallSpec::new(BASE_VA + 0x108, [0x4000_0010, 0, 0, 0]))
        .unwrap_err();
    assert!(matches!(
        err,
        EmuError::IllegalMemoryAccess {
            kind: MemoryFaultKind::ReadUnmapped,
            addr: 0x4000_0010,
            ..
        }
    ));

    let last_mmio_write = Rc::new(Cell::new(0u64));
    let w_sink = Rc::clone(&last_mmio_write);
    h.register_mmio_stub(MmioStub {
        base_va: 0x4000_0000,
        size: PAGE_SIZE,
        on_read: Box::new(|addr, _sz| u64::from(0x55aa_0000 | (addr & 0xff))),
        on_write: Box::new(move |_addr, _sz, val| w_sink.set(val)),
    })
    .unwrap();
    let mmio_r = h
        .call(&CallSpec::new(BASE_VA + 0x108, [0x4000_0014, 0, 0, 0]))
        .unwrap();
    assert_eq!(mmio_r.r0, 0x55aa_0014);
    h.call(
        &CallSpec::new(BASE_VA + 0x100, [0x4000_0018, 0x7777, 0, 0])
            .with_allowed_writes(vec![AddrRange::new(0x4000_0018, 0x4000_001c)]),
    )
    .unwrap();
    assert_eq!(last_mmio_write.get(), 0x7777);
    let err = h
        .call(&CallSpec::new(BASE_VA + 0x108, [0x4000_1000, 0, 0, 0]))
        .unwrap_err();
    assert!(matches!(
        err,
        EmuError::IllegalMemoryAccess {
            kind: MemoryFaultKind::ReadUnmapped,
            addr: 0x4000_1000,
            ..
        }
    ));

    // 5. Runaway infinite loop trips hard instruction watchdog cleanly.
    let err = h
        .call(&CallSpec::new(BASE_VA + 0x110, [0; 4]).with_max_instructions(37))
        .unwrap_err();
    assert_eq!(
        err,
        EmuError::InstructionBudgetExceeded {
            last_pc: BASE_VA + 0x110,
            max_instructions: 37,
        }
    );

    // 6. RTOS function boundary stubs (`BumpAlloc` + `ReturnConst`) work cleanly.
    h.register_stub(BASE_VA + 0x300, "rtos_malloc", StubAction::BumpAlloc);
    let alloc = h
        .call(&CallSpec::new(BASE_VA + 0x300, [64, 0, 0, 0]))
        .unwrap();
    assert_eq!(alloc.stub_hits.len(), 1);
    assert_eq!(alloc.stub_hits[0].name, "rtos_malloc");
    h.call(
        &CallSpec::new(BASE_VA + 0x100, [alloc.r0, 0x4242, 0, 0])
            .with_allowed_writes(vec![AddrRange::new(alloc.r0, alloc.r0 + 4)]),
    )
    .unwrap();
    assert_eq!(h.read_u32(alloc.r0).unwrap(), 0x4242);
}

#[test]
fn arm_and_thumb2_interworking_cpp_cave_trampolines_and_ff_cave() {
    let tc = CaveToolchain::discover().expect("LLVM toolchain");

    // ARM caller @ 0x53000100: `push {r4, lr}; bl 0x53000120; pop {r4, pc}`
    // Stock helper @ 0x53000120: `add r0, r0, r1; bx lr`
    let stock = image_with_arm_fn(
        0x100,
        &[
            0xe92d_4010,
            0xeb00_0005,
            0xe8bd_8010,
            0,
            0,
            0,
            0,
            0,
            0xe080_0001,
            0xe12f_ff1e,
        ],
    );
    let hook_sha = sha256_hex(stock.slice_va(BASE_VA + 0x104, 4).unwrap());

    // Compile a Thumb-2 freestanding C++17 cave placed into the 0xFF-filled window
    // @ 0x53001800; overlay emits ARM `BLX` at 0x53000104 (ARM -> Thumb-2 -> ARM -> Thumb-2 -> ARM).
    let mut syms = BTreeMap::new();
    syms.insert("stock_add".into(), BASE_VA + 0x120);
    let thumb_cave = compile_inline_cpp_cave(
        &tc,
        &InlineCaveSpec {
            cpp_source: r#"
                #include <stdint.h>
                #include "gr_cave_abi.hpp"
                extern "C" uint32_t stock_add(uint32_t a, uint32_t b);
                GR_CAVE_ENTRY uint32_t thumb_clamp_hook(uint32_t a, uint32_t b) {
                    const uint32_t raw = stock_add(a, b);
                    return (raw > 1000u) ? 1000u : (raw + 5u);
                }
            "#,
            entry_symbol: "thumb_clamp_hook",
            cave_va: BASE_VA + 0x1800,
            max_size: 0x400,
            isa: CaveIsa::Thumb2,
            extra_symbols: syms,
        },
    )
    .expect("compile Thumb-2 cave");
    assert_eq!(thumb_cave.entry_va & 1, 1, "Thumb entry has bit 0 set");

    let mut overlay = PatchOverlay::new();
    overlay.add_compiled_cave(&thumb_cave).add_bl_hook(
        "arm_to_thumb_blx",
        BASE_VA + 0x104,
        CaveIsa::Arm,
        thumb_cave.entry_va,
        hook_sha,
    );
    let applied = overlay.apply(&stock).expect("apply ARM->Thumb BLX overlay");

    let mut hs = RtosHarness::new(stock).unwrap();
    let mut hp = RtosHarness::new(applied.image).unwrap();

    // Direct Thumb-2 entry (`entry_va | 1`) preserves AAPCS & CPSR.
    let direct = hp
        .call(&CallSpec::new(thumb_cave.entry_va, [10, 20, 0, 0]))
        .unwrap();
    assert_eq!(direct.r0, 35);

    // Full ARM -> BLX Thumb-2 cave -> BLX ARM stock_add -> return to ARM caller.
    assert_eq!(
        hs.call(&CallSpec::new(BASE_VA + 0x100, [600, 700, 0, 0]))
            .unwrap()
            .r0,
        1300
    );
    assert_eq!(
        hp.call(&CallSpec::new(BASE_VA + 0x100, [600, 700, 0, 0]))
            .unwrap()
            .r0,
        1000
    );

    // Also exercise Thumb-2 caller hooks: (a) Thumb-2 -> Thumb-2 `BL (T1)` and
    // (b) Thumb-2 -> ARM `BLX (T2)` at both 4B-aligned and 4B+2 hook addresses.
    // Thumb-2 caller @ 0x53000200: `push {r4, lr} (b510); bl.w 0x53000210; pop {r4, pc} (bd10)`
    // Thumb-2 callee @ 0x53000210: `adds r0, r0, r1 (1840); bx lr (4770)`
    // ARM cave       @ 0x53000800: `add r0, r0, r1; lsl r0, r0, #1; bx lr`
    let mut t_bytes = vec![0u8; synthetic_layout().image_size as usize];
    t_bytes[0x200..0x202].copy_from_slice(&0xb510_u16.to_le_bytes());
    let orig_t_bl = encode_branch_link(BASE_VA + 0x202, CaveIsa::Thumb2, (BASE_VA + 0x210) | 1)
        .expect("encode Thumb2 BL");
    t_bytes[0x202..0x206].copy_from_slice(&orig_t_bl);
    t_bytes[0x206..0x208].copy_from_slice(&0xbd10_u16.to_le_bytes());
    t_bytes[0x210..0x212].copy_from_slice(&0x1840_u16.to_le_bytes());
    t_bytes[0x212..0x214].copy_from_slice(&0x4770_u16.to_le_bytes());
    let t_stock = A7RtosImage::from_synthetic(synthetic_layout(), t_bytes);
    let t_hook_sha = sha256_hex(&orig_t_bl);

    // Unpatched Thumb-2 -> Thumb-2 `BL (T1)` returns 11 + 31 = 42.
    let mut ht = RtosHarness::new(t_stock.clone()).unwrap();
    assert_eq!(
        ht.call(&CallSpec::new((BASE_VA + 0x200) | 1, [11, 31, 0, 0]))
            .unwrap()
            .r0,
        42
    );

    // Patched Thumb-2 (at 4B+2 VA 0x53000202) -> ARM cave `BLX (T2)` returns (11 + 31) * 2 = 84.
    let mut arm_cave_bytes = Vec::new();
    for w in [0xe080_0001_u32, 0xe1a0_0080, 0xe12f_ff1e] {
        arm_cave_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let mut tov = PatchOverlay::new();
    tov.add_cave_bytes("arm_double", BASE_VA + 0x800, arm_cave_bytes)
        .add_bl_hook(
            "thumb2_to_arm_blx",
            BASE_VA + 0x202,
            CaveIsa::Thumb2,
            BASE_VA + 0x800,
            t_hook_sha,
        );
    let mut htp = RtosHarness::new(tov.apply(&t_stock).unwrap().image).unwrap();
    assert_eq!(
        htp.call(&CallSpec::new((BASE_VA + 0x200) | 1, [11, 31, 0, 0]))
            .unwrap()
            .r0,
        84
    );
}

#[test]
fn patch_overlay_and_linker_enforce_all_safety_invariants() {
    let stock = image_with_arm_fn(0x100, &[0xeb00_0005, 0xe12f_ff1e]);
    let valid_sha = sha256_hex(stock.slice_va(BASE_VA + 0x100, 4).unwrap());

    // 1. Forbidden A7RTOS exception-vector zone rejected.
    let mut ov = PatchOverlay::new();
    ov.add_bl_hook(
        "vec",
        BASE_VA + 4,
        CaveIsa::Arm,
        BASE_VA + 0x800,
        &valid_sha,
    );
    assert!(matches!(
        ov.apply(&stock),
        Err(PatchError::ForbiddenZone { .. } | PatchError::OutsideAllowedRegion { .. })
    ));

    // 2. `.rodata` and `.data` addresses rejected.
    let mut ov = PatchOverlay::new();
    ov.add_bl_hook("ro", TEXT_END_VA, CaveIsa::Arm, BASE_VA + 0x800, &valid_sha);
    assert!(matches!(
        ov.apply(&stock),
        Err(PatchError::OutsideAllowedRegion { .. })
    ));
    let mut ov = PatchOverlay::new();
    ov.add_cave_bytes("data", DATA_VMA_VA, vec![0; 8]);
    assert!(matches!(
        ov.apply(&stock),
        Err(PatchError::OutsideAllowedRegion { .. })
    ));

    // 3. Misaligned hook rejected.
    let mut ov = PatchOverlay::new();
    ov.add_bl_hook(
        "misaligned",
        BASE_VA + 0x102,
        CaveIsa::Arm,
        BASE_VA + 0x800,
        &valid_sha,
    );
    assert!(matches!(
        ov.apply(&stock),
        Err(PatchError::MisalignedAddress { .. })
    ));

    // 4. Stock 4-byte SHA-256 mismatch fails closed.
    let wrong_sha = "0".repeat(64);
    let mut ov = PatchOverlay::new();
    ov.add_bl_hook(
        "bad_sha",
        BASE_VA + 0x100,
        CaveIsa::Arm,
        BASE_VA + 0x800,
        wrong_sha,
    );
    assert!(matches!(
        ov.apply(&stock),
        Err(PatchError::StockDigestMismatch { .. })
    ));

    // 5. Non-empty cave byte fails closed.
    let mut dirty_bytes = stock.bytes().to_vec();
    dirty_bytes[0x814] = 0x42;
    let dirty = A7RtosImage::from_synthetic(synthetic_layout(), dirty_bytes);
    let mut ov = PatchOverlay::new();
    ov.add_cave_bytes("dirty", BASE_VA + 0x800, vec![0x00; 32]);
    assert!(matches!(
        ov.apply(&dirty),
        Err(PatchError::CaveNotEmpty {
            bad_addr,
            found: 0x42,
            ..
        }) if bad_addr == BASE_VA + 0x814
    ));

    // 6. Overlapping cave payloads fail closed.
    let mut ov = PatchOverlay::new();
    ov.add_cave_bytes("c1", BASE_VA + 0x800, vec![1; 32])
        .add_cave_bytes("c2", BASE_VA + 0x810, vec![2; 32]);
    assert!(matches!(
        ov.apply(&stock),
        Err(PatchError::OverlappingPatch { .. })
    ));

    // 7. ARM +-32 MiB and Thumb-2 +-16 MiB BL reach ceilings enforced.
    assert!(matches!(
        encode_branch_link(0x5300_0000, CaveIsa::Arm, 0x5500_0008),
        Err(PatchError::BranchOutOfRange { .. })
    ));
    assert!(matches!(
        encode_branch_link(0x5300_0000, CaveIsa::Thumb2, 0x5400_0005),
        Err(PatchError::BranchOutOfRange { .. })
    ));
    assert!(encode_branch_link(0x5300_0000, CaveIsa::Thumb2, 0x53ff_fff1).is_ok());

    // 8. Freestanding C++ linker rejects writable mutable static `.data`/`.bss`.
    let tc = CaveToolchain::discover().expect("LLVM toolchain");
    let bad_cpp = compile_inline_cpp_cave(
        &tc,
        &InlineCaveSpec {
            cpp_source: r#"
                #include <stdint.h>
                static uint32_t g_illegal_mutable = 7;
                extern "C" __attribute__((section(".text.entry"), used))
                uint32_t bad_cave(uint32_t x) {
                    g_illegal_mutable += x;
                    return g_illegal_mutable;
                }
            "#,
            entry_symbol: "bad_cave",
            cave_va: BASE_VA + 0x800,
            max_size: 0x400,
            isa: CaveIsa::Arm,
            extra_symbols: BTreeMap::new(),
        },
    );
    assert!(
        matches!(
            bad_cpp,
            Err(CaveBuildError::ToolFailed {
                stage: "ld.lld",
                ..
            })
        ),
        "expected linker rejection of writable .data, got {bad_cpp:?}"
    );
}

#[test]
fn production_gr3_and_gr4_cpp17_neon_caves_compile_hermetically_within_budget() {
    let tc = CaveToolchain::discover().expect("LLVM toolchain");
    let lim = build_gr3_sw_focus_limiter_cave(&tc).expect("build gr3 sw_focus_limiter");
    let zaf3 = build_gr3_zaf_conf_neon_cave(&tc).expect("build gr3 zaf_conf_neon");
    let zaf4 = build_gr4_zaf_conf_neon_cave(&tc).expect("build gr4 zaf_conf_neon");

    assert!(lim.bytes.len() <= GR3_SW_FOCUS_LIMITER_CAVE_MAX as usize);
    assert!(zaf3.bytes.len() <= ZAF_CONF_NEON_CAVE_MAX as usize);
    assert!(zaf4.bytes.len() <= ZAF_CONF_NEON_CAVE_MAX as usize);
    assert_eq!(lim.entry_va, lim.cave_va);
    assert_eq!(zaf3.entry_va, zaf3.cave_va);
    assert_eq!(zaf4.entry_va, zaf4.cave_va);
}

#[test]
fn zaf_conf_and_limiter_caves_handle_lagged_tight_buffers_and_extreme_overflows() {
    use gr_af_hooks::{
        hooks_root_dir, CaveBuildSpec, CompiledCave, FocusLimitMode, SwFocusLimiterConfig,
        SwFocusLimiterTelemetry, ZafConfConfig, ZafConfTelemetry, SW_FOCUS_LIMITER_CFG_VA,
        SW_FOCUS_LIMITER_TEL_VA, ZAF_CONF_CFG_VA, ZAF_CONF_TEL_VA,
    };
    use gr_sim_cpu_rtos::af_functions::{
        read_sw_focus_limiter_telemetry, read_zaf_conf_telemetry, set_sw_focus_limiter_config,
        set_zaf_conf_config, sw_focus_limiter_tel_range, zaf_conf_tel_range,
    };
    use gr_sim_cpu_rtos::harness::{HOOK_RAM_BASE_VA, HOOK_RAM_SIZE};

    let tc = CaveToolchain::discover().expect("LLVM toolchain");

    // 1. Link real `cpp/zaf_conf_neon_mlp.cpp` (GR3 4-arg entry) against a stub
    // `ZafContrastBase_CalcFirstDiff` at `BASE_VA + 0x100` (installed via `register_stub`)
    // and place waveforms FLUSH at the unmapped ceiling `0x5f14_0000` so reading even
    // 1 `uint16_t` past `samples[0 .. pairs + lag)` traps with `IllegalMemoryAccess`.
    let stock_fn_va = BASE_VA + 0x100;
    let mut zaf_extra = BTreeMap::new();
    zaf_extra.insert("ZafContrastBase_CalcFirstDiff".into(), stock_fn_va);
    zaf_extra.insert("g_zaf_conf_cfg".into(), ZAF_CONF_CFG_VA);
    zaf_extra.insert("g_zaf_conf_tel".into(), ZAF_CONF_TEL_VA);
    let mut layout = synthetic_layout();
    layout.cave_windows = vec![AddrRange::new(BASE_VA + 0x400, BASE_VA + 0x2000)];
    let zaf_cave = CompiledCave::build(
        &tc,
        &CaveBuildSpec {
            sources: vec![hooks_root_dir().join("cpp/zaf_conf_neon_mlp.cpp")],
            include_dirs: vec![hooks_root_dir().join("cpp")],
            symbol_scripts: Vec::new(),
            entry_symbol: "gr_cave_zaf_conf_neon".into(),
            cave_va: BASE_VA + 0x800,
            max_size: 0x1000,
            isa: CaveIsa::Arm,
            defines: Vec::new(),
            extra_symbols: zaf_extra,
        },
    )
    .expect("build zaf_conf_neon_mlp for hermetic tight-buffer test");

    let mut bytes = vec![0u8; layout.image_size as usize];
    // `bx lr` placeholder at `stock_fn_va` (intercepted by dynamic stub).
    bytes[0x100..0x104].copy_from_slice(&0xe12f_ff1e_u32.to_le_bytes());
    let base_img = A7RtosImage::from_synthetic(layout, bytes);
    let mut ov = PatchOverlay::new();
    ov.add_compiled_cave(&zaf_cave);
    let patched = ov.apply(&base_img).expect("apply zaf_conf cave").image;
    let mut h = RtosHarness::new(patched).expect("boot harness");

    let unmapped_ceiling = HOOK_RAM_BASE_VA + HOOK_RAM_SIZE; // 0x5f14_0000

    // Test lag = 2 (NEON + tail), lag = 3 (NEON + tail), and lag = 5 (scalar tail)
    // with exact `pairs + lag` samples placed flush against unmapped `0x5f14_0000`.
    for (pairs, lag, pass_expected) in [
        (20u32, 2u32, true),
        (20, 2, false),
        (17, 3, true),
        (3, 5, true),
    ] {
        let len = (pairs + lag) as usize;
        let samples: Vec<u16> = if pass_expected {
            // Clean step edge of +700 at midpoint.
            (0..len)
                .map(|idx| if idx < len / 2 { 200 } else { 900 })
                .collect()
        } else {
            // Low-amplitude high-frequency noise flipping every `lag` samples.
            (0..len)
                .map(|idx| {
                    if (idx / lag as usize).is_multiple_of(2) {
                        500
                    } else {
                        526
                    }
                })
                .collect()
        };
        let expected_raw: u32 = (0..pairs as usize)
            .map(|i| u32::from(samples[i].abs_diff(samples[i + lag as usize])))
            .sum();
        let expected_max: u16 = (0..pairs as usize)
            .map(|i| samples[i].abs_diff(samples[i + lag as usize]))
            .max()
            .unwrap_or(0);

        let buf_va = unmapped_ceiling - (len as u32) * 2;
        for (idx, &v) in samples.iter().enumerate() {
            h.write_u16(buf_va + (idx as u32) * 2, v).unwrap();
        }
        // Sanity: `unmapped_ceiling` is indeed unmapped.
        assert!(h.read_u16(unmapped_ceiling).is_err());

        h.register_stub(
            stock_fn_va,
            "CalcFirstDiff",
            StubAction::ReturnConst(expected_raw),
        );
        let mut zcfg = ZafConfConfig::default_active(14);
        // Step edge has a unique SAD minimum; alternating [500, 526] repeats every 2*lag.
        zcfg.second_best_ratio_q7 = if pass_expected { 24 } else { 116 };
        set_zaf_conf_config(&mut h, zcfg).unwrap();
        h.write_bytes(ZAF_CONF_TEL_VA, &[0u8; ZafConfTelemetry::BYTE_LEN])
            .unwrap();

        let out = h
            .call(
                &CallSpec::new(zaf_cave.entry_va, [0, buf_va, pairs, lag])
                    .with_allowed_writes(vec![zaf_conf_tel_range()]),
            )
            .expect("lagged waveform flush against unmapped page must not read OOB");
        let tel = read_zaf_conf_telemetry(&h).unwrap();
        assert_eq!(tel.max_adj_diff, expected_max, "pairs={pairs} lag={lag}");
        assert_eq!(tel.gate_passed, pass_expected, "pairs={pairs} lag={lag}");
        assert_eq!(
            out.r0,
            if pass_expected { expected_raw } else { 0 },
            "pairs={pairs} lag={lag}"
        );
    }

    // Degenerate bounds: pairs == 0, lag == 0, pairs == u32::MAX, pairs == 0x8000_0000.
    for (pairs, lag) in [(0u32, 2u32), (8, 0), (u32::MAX, 1), (0x8000_0000, 1)] {
        let out = h
            .call(
                &CallSpec::new(zaf_cave.entry_va, [0, unmapped_ceiling, pairs, lag])
                    .with_allowed_writes(vec![zaf_conf_tel_range()]),
            )
            .expect("degenerate pairs/lag must not dereference or wrap");
        assert_eq!(out.r0, 0, "pairs={pairs:#x} lag={lag:#x}");
    }

    // 2. Soft-attenuate with `raw_contrast >= 1 << 24` AND `ratio_q7` with `den >= 1 << 31`:
    // exercises `0x8000_0000` and `0xffff_ffff` without 32-bit multiplication/shift wrap.
    let buf_va = unmapped_ceiling - 36;
    for idx in 0..18u32 {
        h.write_u16(buf_va + idx * 2, if idx < 9 { 200 } else { 290 })
            .unwrap();
    }
    for raw_hi in [0x0200_0000_u32, 0x8000_0000, 0xffff_ffff] {
        h.register_stub(
            stock_fn_va,
            "CalcFirstDiffHi",
            StubAction::ReturnConst(raw_hi),
        );
        set_zaf_conf_config(
            &mut h,
            ZafConfConfig {
                enabled: true,
                min_confidence_q8: 255, // force soft-attenuate path (`0 < conf_q8 < 255`)
                noise_floor_per_px: 12,
                second_best_ratio_q7: 20,
                max_flip_pct_q7: 40,
                left_contrast_hint: raw_hi / 4, // exercises ratio_q7(num, den >= 1<<31)
                soft_attenuate: true,
            },
        )
        .unwrap();
        let out = h
            .call(
                &CallSpec::new(zaf_cave.entry_va, [0, buf_va, 16, 1])
                    .with_allowed_writes(vec![zaf_conf_tel_range()]),
            )
            .unwrap();
        let tel = read_zaf_conf_telemetry(&h).unwrap();
        assert!(
            !tel.gate_passed && tel.confidence_q8 >= 16,
            "raw_hi={raw_hi:#x} must exercise soft_attenuate with 16 <= conf_q8 < 255 (got {})",
            tel.confidence_q8
        );
        let exact_u64 = ((u64::from(raw_hi) * u64::from(tel.confidence_q8)) >> 8) as u32;
        assert_eq!(
            out.r0, exact_u64,
            "raw_hi={raw_hi:#x} soft_attenuate 64-bit exact"
        );
        // Confirm 32-bit `raw_hi.wrapping_mul(conf_q8) >> 8` would have given the WRONG value.
        let buggy_u32 = raw_hi.wrapping_mul(u32::from(tel.confidence_q8)) >> 8;
        assert_ne!(
            out.r0, buggy_u32,
            "must prove 64-bit product prevents 32-bit wrap"
        );
        assert_eq!(tel.effective_contrast, exact_u64);
    }

    // 3. `sw_focus_limiter.cpp` handles `i32::MIN` / `i32::MAX` candidate and window
    // bounds with zero signed 32-bit overflow.
    let mut lim_extra = BTreeMap::new();
    lim_extra.insert("AfOtherAccess_GetFocusLimitMode".into(), stock_fn_va);
    lim_extra.insert("g_sw_focus_limiter_cfg".into(), SW_FOCUS_LIMITER_CFG_VA);
    lim_extra.insert("g_sw_focus_limiter_tel".into(), SW_FOCUS_LIMITER_TEL_VA);
    let lim_cave = CompiledCave::build(
        &tc,
        &CaveBuildSpec {
            sources: vec![hooks_root_dir().join("cpp/sw_focus_limiter.cpp")],
            include_dirs: vec![hooks_root_dir().join("cpp")],
            symbol_scripts: Vec::new(),
            entry_symbol: "gr_cave_sw_focus_limiter".into(),
            cave_va: BASE_VA + 0x800,
            max_size: 0x400,
            isa: CaveIsa::Thumb2,
            defines: Vec::new(),
            extra_symbols: lim_extra,
        },
    )
    .unwrap();
    let mut lov = PatchOverlay::new();
    lov.add_compiled_cave(&lim_cave);
    let mut hl = RtosHarness::new(lov.apply(&base_img).unwrap().image).unwrap();
    hl.register_stub(stock_fn_va, "GetFocusLimitMode", StubAction::ReturnConst(0));

    set_sw_focus_limiter_config(
        &mut hl,
        SwFocusLimiterConfig {
            enabled: true,
            override_mode: FocusLimitMode::MacroWindow,
            backlash_pulses: 12,
            last_move_dir: -1,
            min_pulse: 120,
            max_pulse: 500,
            hw_min_pulse: 0,
            hw_max_pulse: 1022,
            candidate_pulse: i32::MIN,
        },
    )
    .unwrap();
    hl.write_bytes(
        SW_FOCUS_LIMITER_TEL_VA,
        &[0u8; SwFocusLimiterTelemetry::BYTE_LEN],
    )
    .unwrap();
    let r = hl
        .call(
            &CallSpec::new(lim_cave.entry_va, [0, 0, 0, 0])
                .with_allowed_writes(vec![sw_focus_limiter_tel_range()]),
        )
        .unwrap();
    let ltel = read_sw_focus_limiter_telemetry(&hl).unwrap();
    assert_eq!(r.r0, 1);
    assert_eq!(ltel.clamped_pulse, 120);
    assert_eq!(ltel.compensated_pulse, 132);
    assert!(ltel.backlash_applied);

    // Precomp `i32::MAX - 2 + 24` must saturate to `hw_max_pulse = i32::MAX` without wrap.
    set_sw_focus_limiter_config(
        &mut hl,
        SwFocusLimiterConfig {
            enabled: true,
            override_mode: FocusLimitMode::NearPriority,
            backlash_pulses: 24,
            last_move_dir: -1,
            min_pulse: i32::MAX - 2,
            max_pulse: i32::MAX,
            hw_min_pulse: 0,
            hw_max_pulse: i32::MAX,
            candidate_pulse: i32::MIN,
        },
    )
    .unwrap();
    hl.call(
        &CallSpec::new(lim_cave.entry_va, [0, 0, 0, 0])
            .with_allowed_writes(vec![sw_focus_limiter_tel_range()]),
    )
    .unwrap();
    let ltel2 = read_sw_focus_limiter_telemetry(&hl).unwrap();
    assert_eq!(ltel2.clamped_pulse, i32::MAX - 2);
    assert_eq!(ltel2.compensated_pulse, i32::MAX);
    assert!(ltel2.backlash_applied);
}

#[test]
fn cpsr_it_recovery_and_invariant_plus_bump_alloc_and_layout_bounds() {
    use gr_sim_cpu_rtos::harness::HEAP_BASE_VA;

    // 1. Thumb-2 call faulting mid-`IT` block must NOT leak `CPSR.IT` predication
    // into subsequent Thumb-2 calls on the same `RtosHarness`, AND a Thumb-2 call
    // returning with live `CPSR.IT` bits must fail `CpsrInvariantViolated`.
    //   @ +0x100: cmp r0,#0 (2800); ite eq (bf0c); ldreq r0,[r1] (6808); movne r0,#99 (2063); bx lr (4770)
    //   @ +0x120: movs r0,#77 (204d); bx lr (4770)
    //   @ +0x140: cmp r0,#0 (2800); itt eq (bf04); bxeq lr (4770); nop (bf00)
    //   @ +0x200 (ARM): bx lr (stubbed as BumpAlloc)
    let mut bytes = vec![0u8; synthetic_layout().image_size as usize];
    for (off, hws) in [
        (0x100usize, &[0x2800u16, 0xbf0c, 0x6808, 0x2063, 0x4770][..]),
        (0x120usize, &[0x204du16, 0x4770][..]),
        (0x140usize, &[0x2800u16, 0xbf04, 0x4770, 0xbf00][..]),
    ] {
        for (i, hw) in hws.iter().enumerate() {
            bytes[off + i * 2..off + i * 2 + 2].copy_from_slice(&hw.to_le_bytes());
        }
    }
    bytes[0x200..0x204].copy_from_slice(&0xe12f_ff1e_u32.to_le_bytes());

    let img = A7RtosImage::from_synthetic(synthetic_layout(), bytes);
    let mut h = RtosHarness::new(img).unwrap();

    // Fault on first slot of `ite eq`, leaving the `ne` (Z==0) slot active in Unicorn.
    let fault = h
        .call(&CallSpec::new(
            (BASE_VA + 0x100) | 1,
            [0, 0x7000_0000, 0, 0],
        ))
        .expect_err("ldreq from unmapped 0x70000000 must trap");
    assert!(matches!(
        fault,
        EmuError::IllegalMemoryAccess {
            kind: MemoryFaultKind::ReadUnmapped,
            ..
        }
    ));

    // Reuse `h`: with cleared CPSR (Z==0), a leaked `ne` slot or leaked `eq` slot
    // would skip `movs r0, #77` and leave `r0 == 0x1234`.
    let recovered = h
        .call(&CallSpec::new((BASE_VA + 0x120) | 1, [0x1234, 0, 0, 0]))
        .expect("reused harness after mid-IT fault must succeed");
    assert_eq!(recovered.r0, 77);

    // Returning via `bxeq lr` from slot 1 of `itt eq` leaves slot 2 active in `CPSR.IT`.
    let it_ret = h
        .call(&CallSpec::new((BASE_VA + 0x140) | 1, [0, 0, 0, 0]))
        .expect_err("returning with active CPSR.IT bits must fail closed");
    assert!(
        matches!(it_ret, EmuError::CpsrInvariantViolated { .. }),
        "expected CpsrInvariantViolated, got {it_ret:?}"
    );
    // And harness still recovers cleanly for the next Thumb-2 call!
    assert_eq!(
        h.call(&CallSpec::new((BASE_VA + 0x120) | 1, [0x5678, 0, 0, 0]))
            .unwrap()
            .r0,
        77
    );

    // 2. `StubAction::BumpAlloc` rejects `r0 >= 0xffff_fff8` without overflow/wrap.
    h.register_stub(BASE_VA + 0x200, "malloc", StubAction::BumpAlloc);
    for huge in [0xffff_fff8_u32, 0xffff_fff9, u32::MAX] {
        let err = h
            .call(&CallSpec::new(BASE_VA + 0x200, [huge, 0, 0, 0]))
            .expect_err("BumpAlloc near u32::MAX must fail closed with OOM");
        assert!(
            matches!(err, EmuError::InvalidInstruction { ref reason, .. } if reason.contains("BumpAlloc OOM")),
            "huge={huge:#x}: got {err:?}"
        );
    }
    let ok_alloc = h
        .call(&CallSpec::new(BASE_VA + 0x200, [32, 0, 0, 0]))
        .expect("normal BumpAlloc after OOM must succeed");
    assert_eq!(ok_alloc.r0, HEAP_BASE_VA);

    // 3. Oversized `stack_args` and malformed `FirmwareLayout` return typed errors (no panic).
    let mut huge_stack = CallSpec::new((BASE_VA + 0x120) | 1, [0; 4]);
    huge_stack.stack_args = vec![0u32; 16_384];
    assert!(matches!(
        h.call(&huge_stack),
        Err(EmuError::InvalidCallSpec { .. })
    ));

    let img_len = synthetic_layout().image_size as usize;
    let mut bad_order = synthetic_layout();
    bad_order.text_end_va = BASE_VA;
    assert!(matches!(
        RtosHarness::new(A7RtosImage::from_synthetic(bad_order, vec![0u8; img_len])),
        Err(EmuError::Setup { .. })
    ));

    let mut bad_text_gt_img = synthetic_layout();
    bad_text_gt_img.text_end_va = BASE_VA + 0x1_0000;
    assert!(matches!(
        RtosHarness::new(A7RtosImage::from_synthetic(
            bad_text_gt_img,
            vec![0u8; img_len]
        )),
        Err(EmuError::Setup { .. })
    ));
}

#[test]
fn self_trained_phase_conf_mlp_provenance_and_hermetic_neon_parity() {
    use gr_af_hooks::{
        build_gr3_sw_focus_limiter_cave, build_gr3_zaf_conf_neon_cave,
        build_gr4_zaf_conf_neon_cave, extract_phase_conf_features_q7, PhaseConfMlpWeights,
        ZafConfConfig, ZAF_CONF_NEON_CAVE_MAX,
    };
    use gr_sim_cpu_rtos::af_functions::{
        read_zaf_conf_telemetry, set_zaf_conf_config, zaf_conf_tel_range,
    };
    use gr_sim_cpu_rtos::StubAction;

    // 1. Verify pinned SHA-256, zero holdout leakage, and byte-identical C++17 header.
    let weights = PhaseConfMlpWeights::load_verified_default().expect("load verified weights");
    assert_eq!(
        weights.raw_param_bytes().len(),
        PhaseConfMlpWeights::PARAM_BYTES
    );
    assert_eq!(weights.train_scenes, 45);
    assert_eq!(weights.val_scenes, 30);
    assert_eq!(weights.holdout_scenes_used, 0);
    assert_eq!(weights.compute_weights_sha256(), weights.weights_sha256);
    let committed_hdr =
        std::fs::read_to_string(PhaseConfMlpWeights::default_header_path()).expect("read header");
    assert_eq!(
        committed_hdr,
        weights.render_cpp_header(),
        "af/hooks/cpp/phase_conf_mlp_weights.hpp must match phase_conf_mlp_v1.json byte-for-byte"
    );

    // 2. Compile all 3 production C++17+NEON caves hermetically (no stock firmware needed).
    let tc = CaveToolchain::discover().expect("LLVM toolchain");
    let lim = build_gr3_sw_focus_limiter_cave(&tc).expect("compile sw_focus_limiter");
    let zaf3 = build_gr3_zaf_conf_neon_cave(&tc).expect("compile gr3 zaf_conf_neon_mlp");
    let zaf4 = build_gr4_zaf_conf_neon_cave(&tc).expect("compile gr4 zaf_conf_neon_mlp");
    assert!(lim.bytes.len() <= 1024);
    assert!(zaf3.bytes.len() <= ZAF_CONF_NEON_CAVE_MAX as usize);
    assert!(zaf4.bytes.len() <= ZAF_CONF_NEON_CAVE_MAX as usize);

    // 3. Execute compiled `gr_cave_zaf_conf_neon` inside a synthetic Cortex-A7 layout
    //    (stubbing stock `ZafContrastBase::CalcFirstDiff` at `0x533eaa54`) and prove
    //    bit-exact `(mlp_logit_q7, confidence_q8, gate_passed)` parity against host
    //    `extract_phase_conf_features_q7` + `weights.eval_q7` across clean step edge,
    //    high-ISO shot noise, periodic vertical-blinds comb, all-zero, and u16::MAX
    //    rail-to-rail Nyquist saturation.
    let zaf3_layout = A7RtosLayout {
        name: "synthetic_zaf_parity",
        base_va: BASE_VA,
        image_size: 0x0040_0000,
        text_end_va: BASE_VA + 0x003f_0000,
        data_lma_va: 0,
        data_vma_va: 0,
        data_size: 0,
        bss_range: None,
        allowed_text_patch: AddrRange::new(BASE_VA + 0x2200, BASE_VA + 0x003f_0000),
        forbidden_zones: vec![("vectors", AddrRange::new(BASE_VA, BASE_VA + 0x2200))],
        cave_windows: vec![AddrRange::new(BASE_VA + 0x2200, BASE_VA + 0x4000)],
        cpu_mhz: 600,
    };
    let stock = A7RtosImage::from_synthetic(zaf3_layout, vec![0u8; 0x0040_0000]);
    let mut ov = PatchOverlay::new();
    ov.add_compiled_cave(&zaf3);
    let mut h = RtosHarness::new(ov.apply(&stock).unwrap().image).unwrap();

    let step: Vec<u16> = (0..70).map(|i| if i < 34 { 280 } else { 2480 }).collect();
    let noise: Vec<u16> = (0..70)
        .map(|i| 320u16.wrapping_add(((i * 73 + 19) % 41) as u16))
        .collect();
    let comb: Vec<u16> = (0..70)
        .map(|i| if (i / 3) % 2 == 0 { 300 } else { 2200 })
        .collect();
    let zeros = vec![0u16; 70];
    let rail_nyquist: Vec<u16> = (0..70)
        .map(|i| if i % 2 == 0 { 0 } else { u16::MAX })
        .collect();

    let cases = [
        (
            "clean_step_edge",
            &step[..],
            6u16,
            20u8,
            2200u32,
            Some(true),
        ),
        ("high_iso_shot_noise", &noise, 28, 118, 1450, Some(false)),
        ("periodic_blinds_comb", &comb, 6, 120, 21000, Some(false)),
        ("all_zero_dark", &zeros, 0, 127, 0, Some(false)),
        (
            "u16_max_nyquist_rail",
            &rail_nyquist,
            u16::MAX,
            127,
            u32::MAX,
            None,
        ),
    ];

    for (name, wf, nf, ratio, left_hint, expect_pass) in cases {
        let pairs = (wf.len() - 1) as u32;
        let raw: u32 = wf.windows(2).map(|w| u32::from(w[0].abs_diff(w[1]))).sum();
        h.reset_scratch().unwrap();
        let buf = h.alloc_scratch((wf.len() * 2) as u32, 4).unwrap();
        for (i, &v) in wf.iter().enumerate() {
            h.write_u16(buf.start + (i as u32) * 2, v).unwrap();
        }
        let cfg = ZafConfConfig {
            enabled: true,
            soft_attenuate: false,
            min_confidence_q8: weights.operating_gr3.min_confidence_q8,
            max_flip_pct_q7: weights.operating_gr3.max_flip_pct_q7,
            noise_floor_per_px: nf,
            second_best_ratio_q7: ratio,
            left_contrast_hint: left_hint,
        };
        set_zaf_conf_config(&mut h, cfg).unwrap();
        h.register_stub(0x533e_aa54, "CalcFirstDiff", StubAction::ReturnConst(raw));
        let out = h
            .call(
                &CallSpec::new(zaf3.entry_va, [0, buf.start, pairs, 1])
                    .with_allowed_writes(vec![zaf_conf_tel_range()]),
            )
            .unwrap();
        h.remove_stub(0x533e_aa54);
        let tel = read_zaf_conf_telemetry(&h).unwrap();

        let feat = extract_phase_conf_features_q7(raw, wf, pairs, 1, nf, ratio, left_hint);
        let (exp_logit, exp_conf) = weights.eval_q7(feat.features_q7);
        assert_eq!(tel.mlp_logit_q7, exp_logit, "{name}: logit mismatch");
        assert_eq!(tel.confidence_q8, exp_conf, "{name}: conf mismatch");
        assert_eq!(
            tel.gate_passed,
            exp_conf >= cfg.min_confidence_q8,
            "{name}: gate mismatch"
        );
        assert_eq!(
            out.r0,
            if tel.gate_passed { raw } else { 0 },
            "{name}: effective contrast mismatch"
        );
        if let Some(ep) = expect_pass {
            assert_eq!(
                tel.gate_passed, ep,
                "{name}: physical decision (conf={exp_conf})"
            );
        }
    }
}
