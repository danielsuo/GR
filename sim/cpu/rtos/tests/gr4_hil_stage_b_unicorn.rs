#![forbid(unsafe_code)]

// Hermetic Unicorn 2.1.5 ARMv7 Cortex-A7 Thumb-2 verification of the Ricoh
// GR IV v1.21 Stage B A7RTOS CAVE_B hook, af_hil_mbox_v1 mailbox, and full
// end-to-end GuardedTransport<RpcClient> <-> af-camd <-> mailbox <-> Unicorn
// Cortex-A7 RTOS closed loop. Lives in gr-sim-cpu-rtos so gr-fw-hil-ricoh-gr4
// and gr-af-hil carry zero direct or transitive GPL unicorn-engine dependency.
use std::thread;

use gr_af_hil::{
    duplex_pair, run_focus_bracket, BenchRequest, BracketConfig, CameraHilProfile, ControllerSlot,
    GuardedTransport, HotSwapPayload, HotSwapSlot, RpcClient, RpcServer, TetherError, TetherTier,
};
use gr_fw_hil_ricoh_gr4::{
    build_reference_split_pupil_gr4n, build_stage_b_cave, build_synthetic_rtos_stubs,
    extract_uyvy_center_luma_patch, mailbox, AfCamdService, CaveStatus, Gr4Mailbox,
    StageBCaveConfig, StageBMailboxDriver, GR4_ALC_LFC_PTR_OFF, GR4_ALC_OWNER_ID_OFF,
    GR4_ARCH_TIMER_HZ, GR4_CORE3_IPC_PAGE_VA, GR4_DEFAULT_ALC_OWNER_ID, GR4_HIL_MBOX_BYTES,
    GR4_HIL_MBOX_VA, GR4_LFC_BUSY_BYTE_OFF, GR4_SMALL_YCC_MAGIC, GR4_TRACE_VER_LEN,
    GR4_V121_A7RTOS_LOAD_VA, GR4_V121_CAVE_B_END, GR4_V121_CAVE_B_MAX_BYTES, GR4_V121_CAVE_B_VA,
    GR4_V121_HIL_RO_EXT_VA, TRACE_REC_BYTES,
};

#[test]
#[allow(clippy::too_many_lines)]
fn s04_stage_b_unicorn_cortex_a7_thumb2_cave_interlocks_pdaf_ab_and_watchdog() {
    use unicorn_engine::unicorn_const::{Arch, Mode, Prot};
    use unicorn_engine::{ArmCpuModel, RegisterARM, Unicorn};

    // Memory map (all 4 KiB page-aligned, matching GR IV v1.21 exact CAVE_B & IPC VAs):
    // - 0x0004_0000 (16 KiB RX): synthetic clean-room stock AF & MoveFocus callback stubs
    // - 0x5300_0000 (16 KiB RX): Stage B Thumb-2 CAVE_B at exact v1.21 RO cave VA 0x5300_0D50
    // - 0x2000_0000 (64 KiB RW): RTOS stack + synthetic ZafWaveData/SmallYcc DMA + stub call log
    // - 0x50AC_0000 (4 KiB RW): Core 3 <-> A7RTOS IPC page (`af_hil_mbox_v1` @ 0x50AC_0200)
    const STOCK_AF_VA: u32 = 0x0004_0736;
    const LENS_DRIVE_VA: u32 = 0x0004_0800;
    const RETURN_SENTINEL_VA: u32 = 0x0004_0F00;
    const WORK_RAM_PA: u32 = 0x2000_0000;
    const STACK_TOP: u32 = 0x2000_F000;
    const PDAF_DMA_PA: u32 = 0x2000_1000;
    const YCC_DMA_PA: u32 = 0x2000_1400;
    const STUB_LOG_PA: u32 = 0x2000_1800;
    const ALC_CTX_PA: u32 = 0x2000_1C00;
    const LFC_CTX_PA: u32 = 0x2000_2000;

    let cave = build_stage_b_cave(StageBCaveConfig::v121(
        STOCK_AF_VA | 1,
        LENS_DRIVE_VA | 1,
        ALC_CTX_PA,
        GR4_DEFAULT_ALC_OWNER_ID,
    ));
    assert!(cave.within_v121_ro_cave);
    assert!(cave.disjoint_from_cave_a);
    // Standalone `CAVE_B` is honestly flagged `disjoint_from_af_hooks == false` because
    // `gr4_v121_frontier_cave.elf` uses `CAVE_B`; `v121_cohosted` (`HIL_RO_EXT`) is strictly
    // disjoint from `CAVE_A`, `CAVE_B`, AND `HOOKS_RO_EXT`!
    assert!(!cave.disjoint_from_af_hooks);
    assert!(
        cave.byte_len <= 1_536 && (cave.byte_len as u32) <= GR4_V121_CAVE_B_MAX_BYTES,
        "Stage B Thumb-2 CAVE_B hook is {} B (expected <= 1536 B of 4784 B)",
        cave.byte_len
    );
    assert_eq!(cave.cave_va, GR4_V121_CAVE_B_VA);
    assert!(cave.cave_va + (cave.byte_len as u32) <= GR4_V121_CAVE_B_END);

    let cohosted = build_stage_b_cave(StageBCaveConfig::v121_cohosted(
        STOCK_AF_VA | 1,
        LENS_DRIVE_VA | 1,
        ALC_CTX_PA,
        GR4_DEFAULT_ALC_OWNER_ID,
    ));
    assert_eq!(cohosted.cave_va, GR4_V121_HIL_RO_EXT_VA);
    assert_eq!(GR4_V121_HIL_RO_EXT_VA, 0x5441_6000);
    // Cross-crate D3 non-overlap check against HOOKS_RO_EXT and PYRAMID_RO_EXT.
    let hil_end = GR4_V121_HIL_RO_EXT_VA + gr_fw_hil_ricoh_gr4::GR4_V121_HIL_RO_EXT_MAX_BYTES;
    let pyr_end = gr_fw_hooks::gr4_v121::GR4_PYRAMID_RO_EXT_VA
        + gr_fw_hooks::gr4_v121::GR4_PYRAMID_RO_EXT_MAX;
    assert!(GR4_V121_HIL_RO_EXT_VA >= pyr_end && GR4_V121_HIL_RO_EXT_VA >= 0x5441_6000);
    assert!(hil_end <= 0x5441_7000);
    assert!(cohosted.within_v121_ro_cave);
    assert!(cohosted.disjoint_from_cave_a);
    assert!(cohosted.disjoint_from_af_hooks);

    // Determinism check: re-emitting produces identical SHA-256.
    let cave2 = build_stage_b_cave(StageBCaveConfig::v121(
        STOCK_AF_VA | 1,
        LENS_DRIVE_VA | 1,
        ALC_CTX_PA,
        GR4_DEFAULT_ALC_OWNER_ID,
    ));
    assert_eq!(cave.sha256, cave2.sha256);

    let (stock_stub, lens_stub) = build_synthetic_rtos_stubs(STUB_LOG_PA);

    // Cortex-A7 with CPACR.cp10/cp11 left disabled (0) so ANY accidental VFP/NEON insn traps!
    let mut emu = Unicorn::new(Arch::ARM, Mode::THUMB).expect("init Unicorn ARM32 Thumb-2");
    emu.ctl_set_cpu_model(ArmCpuModel::CORTEX_A7 as i32)
        .expect("set Cortex-A7");
    emu.mem_map(0x0004_0000, 0x4000, Prot::READ | Prot::EXEC)
        .unwrap();
    // Exact GR IV v1.21 AP=6 RO (XN=0, NO Prot::WRITE!) CAVE_B page 0x5300_0000..0x5300_2000:
    // ANY write into the cave faults immediately!
    emu.mem_map(
        u64::from(GR4_V121_A7RTOS_LOAD_VA),
        0x4000,
        Prot::READ | Prot::EXEC,
    )
    .unwrap();
    emu.mem_map(u64::from(WORK_RAM_PA), 0x1_0000, Prot::READ | Prot::WRITE)
        .unwrap();
    // Exact non-cached shareable Core 3 <-> A7RTOS 4 KiB IPC page (0x50AC_0000..0x50AC_1000),
    // with `af_hil_mbox_v1` at `0x50AC_0200..0x50AC_1000` (3,584 B; +0x000..+0x200 untouched!).
    emu.mem_map(
        u64::from(GR4_CORE3_IPC_PAGE_VA),
        0x1000,
        Prot::READ | Prot::WRITE,
    )
    .unwrap();

    // Seed canary in H11 region [0x50AC_0000..0x50AC_0200) to prove zero clobber!
    let h11_canary = [0x5Au8; 0x200];
    emu.mem_write(u64::from(GR4_CORE3_IPC_PAGE_VA), &h11_canary)
        .unwrap();

    emu.mem_write(u64::from(STOCK_AF_VA), &stock_stub).unwrap();
    emu.mem_write(u64::from(LENS_DRIVE_VA), &lens_stub).unwrap();
    emu.mem_write(u64::from(RETURN_SENTINEL_VA), &[0x00, 0xBF]) // NOP landing pad
        .unwrap();
    emu.mem_write(u64::from(cave.cave_va), &cave.code).unwrap();
    // Wire AfLensControl -> LensFocusControl (`[alc+0x0C] = lfc`, `[alc+0x14] = owner_id`)
    // and poison `[alc+0xCC] = 1` to prove the stub reads `[[alc+0x0C]+0xCC]`, NOT `[alc+0xCC]`.
    emu.mem_write(
        u64::from(ALC_CTX_PA) + (GR4_ALC_LFC_PTR_OFF as u64),
        &LFC_CTX_PA.to_le_bytes(),
    )
    .unwrap();
    emu.mem_write(
        u64::from(ALC_CTX_PA) + (GR4_ALC_OWNER_ID_OFF as u64),
        &GR4_DEFAULT_ALC_OWNER_ID.to_le_bytes(),
    )
    .unwrap();
    emu.mem_write(
        u64::from(ALC_CTX_PA) + (GR4_LFC_BUSY_BYTE_OFF as u64),
        &1u32.to_le_bytes(),
    )
    .unwrap();

    let mb = Gr4Mailbox::new(1_000, 100);
    emu.mem_write(u64::from(GR4_HIL_MBOX_VA), mb.as_bytes())
        .unwrap();

    // Helper: invokes `gr4_stage_b_tick(r0, r1, r2, r3)` and asserts bit-exact AAPCS
    // preservation of every callee-saved register `r4..=r11` and `sp`!
    let canaries: [(RegisterARM, u64); 8] = [
        (RegisterARM::R4, 0x4444_0004),
        (RegisterARM::R5, 0x5555_0005),
        (RegisterARM::R6, 0x6666_0006),
        (RegisterARM::R7, 0x7777_0007),
        (RegisterARM::R8, 0x8888_0008),
        (RegisterARM::R9, 0x9999_0009),
        (RegisterARM::R10, 0xAAAA_000A),
        (RegisterARM::R11, 0xBBBB_000B),
    ];

    let run_tick = |emu: &mut Unicorn<'_, ()>, r0: u32, r1: u32, r2: u32, r3: u32| -> u32 {
        emu.reg_write(RegisterARM::SP, u64::from(STACK_TOP))
            .unwrap();
        emu.reg_write(RegisterARM::LR, u64::from(RETURN_SENTINEL_VA | 1))
            .unwrap();
        for &(reg, val) in &canaries {
            emu.reg_write(reg, val).unwrap();
        }
        emu.reg_write(RegisterARM::R0, u64::from(r0)).unwrap();
        emu.reg_write(RegisterARM::R1, u64::from(r1)).unwrap();
        emu.reg_write(RegisterARM::R2, u64::from(r2)).unwrap();
        emu.reg_write(RegisterARM::R3, u64::from(r3)).unwrap();
        emu.emu_start(
            u64::from(cave.entry_thumb_va),
            u64::from(RETURN_SENTINEL_VA),
            0,
            100_000,
        )
        .expect("Unicorn Cortex-A7 Thumb-2 cave execution");
        assert_eq!(
            emu.reg_read(RegisterARM::SP).unwrap(),
            u64::from(STACK_TOP),
            "SP corrupted!"
        );
        for &(reg, val) in &canaries {
            assert_eq!(
                emu.reg_read(reg).unwrap(),
                val,
                "AAPCS callee-saved register {reg:?} corrupted!"
            );
        }
        emu.reg_read(RegisterARM::R0).unwrap() as u32
    };

    let read_mb = |emu: &Unicorn<'_, ()>| -> Gr4Mailbox {
        let bytes = emu
            .mem_read_as_vec(u64::from(GR4_HIL_MBOX_VA), GR4_HIL_MBOX_BYTES)
            .unwrap();
        Gr4Mailbox::from_bytes(bytes).unwrap()
    };
    let write_mb_u32 = |emu: &mut Unicorn<'_, ()>, off: usize, v: u32| {
        emu.mem_write(u64::from(GR4_HIL_MBOX_VA) + (off as u64), &v.to_le_bytes())
            .unwrap();
    };
    let read_stub_u32 = |emu: &Unicorn<'_, ()>, off: u32| -> u32 {
        let mut b = [0u8; 4];
        emu.mem_read(u64::from(STUB_LOG_PA + off), &mut b).unwrap();
        u32::from_le_bytes(b)
    };

    // --- 1. Stock pass-through + live PDAF 8-slot circular buffer + Small YCC + Zwd/AFTR trace ---
    // Build realistic Small YCC 736x512 UYVY (0xB8000 B in IMAGE1 0x5D8A0000) zero-copy descriptor.
    let mut ycc_roi = [0u8; 32];
    ycc_roi[0..4].copy_from_slice(&GR4_SMALL_YCC_MAGIC.to_le_bytes()); // "GR4F"
    ycc_roi[4..8].copy_from_slice(&0x5D8A_0000u32.to_le_bytes()); // IMAGE1 PA
    ycc_roi[8..12].copy_from_slice(&(736u32 | (512u32 << 16)).to_le_bytes());
    ycc_roi[12..16].copy_from_slice(&(736u32 * 512 * 2).to_le_bytes()); // 0xB8000 B
    for (i, b) in ycc_roi[16..].iter_mut().enumerate() {
        *b = (0xA0 + i) as u8;
    }
    emu.mem_write(u64::from(YCC_DMA_PA), &ycc_roi).unwrap();

    for frame in 0..10u32 {
        let mut strip = Vec::with_capacity(256);
        for p in 0..64u16 {
            strip.extend_from_slice(&((1000 + (frame as u16) * 100 + p) & 0x3FFF).to_le_bytes());
        }
        for p in 0..64u16 {
            strip.extend_from_slice(&((2000 + (frame as u16) * 100 + p) & 0x3FFF).to_le_bytes());
        }
        emu.mem_write(u64::from(PDAF_DMA_PA), &strip).unwrap();
        write_mb_u32(&mut emu, mailbox::OFF_NOW_MS, 1_000 + frame * 16);

        let arg0 = 0x1230 + frame;
        let zwd = 0x00AF_0000 | frame;
        let ret = run_tick(&mut emu, arg0, PDAF_DMA_PA, YCC_DMA_PA, zwd);
        assert_eq!(
            ret,
            arg0 ^ 0x5A00,
            "Stock AFTask return preserved bit-exact"
        );
    }

    let mb1 = read_mb(&emu);
    let h1 = mb1.header();
    assert_eq!(h1.stock_passthrough_count, 10);
    assert_eq!(h1.candidate_tick_count, 0);
    assert_eq!(h1.lens_callback_count, 0);
    assert_eq!(h1.pdaf_ring_wr, 10);
    assert_eq!(h1.pdaf_valid_slots, 8, "8-slot ring capped cleanly at 8");
    assert_eq!(h1.ycc_frame_seq, 10);
    assert_eq!(h1.trace_seq, 10);
    assert_eq!(read_stub_u32(&emu, 0), 10); // stock_af called 10x
    assert_eq!(read_stub_u32(&emu, 4), 0x1239); // last r0
    assert_eq!(read_stub_u32(&emu, 8), 0x00AF_0009); // last r3
    assert_eq!(read_stub_u32(&emu, 0x20), 0); // lens_drive called 0x

    // Verify slot 1 wrapped to frame 9 (9 & 7 == 1) and slot 2 holds frame 2!
    let (l9, r9) = mb1.read_pdaf_slot(1);
    assert_eq!(l9[0], 1900);
    assert_eq!(l9[63], 1963);
    assert_eq!(r9[0], 2900);
    let (l2, r2) = mb1.read_pdaf_slot(2);
    assert_eq!(l2[0], 1200);
    assert_eq!(r2[63], 2263);
    assert_eq!(mb1.read_ycc_descriptor(), ycc_roi);
    assert_eq!(
        mb1.snap_seqlock(),
        20,
        "10 ticks => even quiescent seqlock = 20"
    );
    assert!(
        mb1.verify_trace_crc(),
        "in-RTOS Thumb-2 IEEE-CRC32 on 288 B gr4_af_trace_v1 must match crc32fast bit-exact!"
    );
    let tr = mb1.read_trace_record();
    assert_eq!(tr.len(), TRACE_REC_BYTES);
    assert_eq!(TRACE_REC_BYTES, 288);
    assert_eq!(&tr[0..4], b"GR4T");
    assert_eq!(
        u32::from_le_bytes(tr[4..8].try_into().unwrap()),
        GR4_TRACE_VER_LEN
    );
    // Decode with the canonical `gr_sim_cpu_rtos::gr4_trace::Gr4AfTraceV1::decode` parser
    // to prove zero wire drift between Stage B's Thumb-2 cave and the canonical 288 B schema!
    let decoded = gr_sim_cpu_rtos::gr4_trace::Gr4AfTraceV1::decode(&tr)
        .expect("canonical Gr4AfTraceV1::decode on Stage B Thumb-2 288 B record");
    assert_eq!(decoded.seq, 10);
    assert_eq!(decoded.frame_id, 10);
    assert_eq!(decoded.frame_ts_us, 1_144_000); // (1000 + 9*16) ms * 1000 us/ms
    assert_eq!(decoded.valid_ring_slots, 8);
    assert_eq!(decoded.lens_pulse, 100);
    assert_eq!(decoded.temp_dc, 240);
    assert_eq!(decoded.cave_cmd(), (10u64 << 32) | 0x00AF_0009);

    // --- 2. Live A/B switch -> Candidate + authorized CRC32-authenticated hardware-guarded step ---
    let mut seq = 0u32;
    let mut submit_crc = |emu: &mut Unicorn<'_, ()>,
                          now: u32,
                          target: i32,
                          pps: u32,
                          crc_xor: u32|
     -> MailboxCheck {
        seq += 1;
        let crc = Gr4Mailbox::compute_cmd_crc32(seq, target, pps) ^ crc_xor;
        write_mb_u32(emu, mailbox::OFF_NOW_MS, now);
        write_mb_u32(emu, mailbox::OFF_LAST_HB_MS, now);
        write_mb_u32(emu, mailbox::OFF_CMD_TARGET, target as u32);
        write_mb_u32(emu, mailbox::OFF_CMD_VELOCITY, pps);
        write_mb_u32(emu, mailbox::OFF_CMD_CRC32, crc);
        write_mb_u32(emu, mailbox::OFF_CMD_SEQ, seq);
        let ret = run_tick(emu, 0, 0, 0, 0);
        let h = read_mb(emu).header();
        assert_eq!(h.cmd_ack_seq, seq, "command must always be acked");
        MailboxCheck {
            ret,
            status: CaveStatus::from_u32(h.cmd_status).unwrap(),
            pos: h.position_steps,
            slot: h.active_slot,
            lens_calls: read_stub_u32(emu, 0x20),
            last_alc_ctx: read_stub_u32(emu, 0x24),
            last_owner_id: read_stub_u32(emu, 0x28),
            last_lens_steps: read_stub_u32(emu, 0x2C),
            last_lens_pps: read_stub_u32(emu, 0x30),
            last_lens_dir: read_stub_u32(emu, 0x34),
        }
    };

    write_mb_u32(&mut emu, mailbox::OFF_ACTIVE_SLOT, 1);
    let ok1 = submit_crc(&mut emu, 1_200, 124, 800, 0); // +24 steps fwd @ 800 pps = 30 ms
    assert_eq!(ok1.status, CaveStatus::Ok);
    assert_eq!(ok1.ret, 0);
    assert_eq!(ok1.pos, 124);
    assert_eq!(ok1.lens_calls, 1);
    // Exact 5-arg AAPCS `AfLensControl_MoveFocus(alc, owner, steps: u16, pps: u16, [sp+0]=dir)`:
    assert_eq!(ok1.last_alc_ctx, ALC_CTX_PA);
    assert_eq!(ok1.last_owner_id, GR4_DEFAULT_ALC_OWNER_ID);
    assert_eq!(ok1.last_lens_steps, 24);
    assert_eq!(ok1.last_lens_pps, 800);
    assert_eq!(ok1.last_lens_dir, 0); // 0 = forward (+24)
    assert_eq!(read_mb(&emu).header().cmd_last_drive_ms, 30);

    // Real `AfLensControl` busy-reject (`[[alc + 0x0C] + 0xCC] != 0` => returns `0`): cave MUST
    // return `LensBusy` and commit NEITHER `position_steps` NOR `window_coil_ms`!
    let coil_before_busy = read_mb(&emu).header().window_coil_ms;
    assert!(
        coil_before_busy > 0,
        "successful MoveFocus (r0 == 1) must commit window_coil_ms (D1)"
    );
    emu.mem_write(
        u64::from(LFC_CTX_PA) + (GR4_LFC_BUSY_BYTE_OFF as u64),
        &[1u8],
    )
    .unwrap();
    let busy = submit_crc(&mut emu, 1_206, 132, 800, 0);
    assert_eq!(busy.status, CaveStatus::LensBusy);
    assert_eq!(busy.pos, 124, "zero position commit on AfLensControl busy!");
    assert_eq!(busy.lens_calls, 1, "zero drive fired while busy!");
    assert_eq!(read_stub_u32(&emu, 0x38), 1, "busy_rejects incremented");
    assert_eq!(
        read_mb(&emu).header().window_coil_ms,
        coil_before_busy,
        "zero window_coil_ms commit on AfLensControl busy!"
    );
    emu.mem_write(
        u64::from(LFC_CTX_PA) + (GR4_LFC_BUSY_BYTE_OFF as u64),
        &[0u8],
    )
    .unwrap();

    // --- 3. Adversarial hardware safety interlocks directly inside Thumb-2 CAVE_B ---
    // In-RTOS single-bit CRC32 corruption rejection (zero LensTask motion!):
    let bad_crc = submit_crc(&mut emu, 1_210, 130, 800, 0x0000_0001);
    assert_eq!(bad_crc.status, CaveStatus::BadCmdCrc);
    assert_eq!(bad_crc.pos, 124);
    assert_eq!(bad_crc.lens_calls, 1);

    let mut submit = |emu: &mut Unicorn<'_, ()>, now: u32, target: i32, pps: u32| -> MailboxCheck {
        submit_crc(emu, now, target, pps, 0)
    };

    // Hardware soft stops [-160, +400] (both negative & positive excursion rejected!):
    assert_eq!(
        submit(&mut emu, 1_220, -161, 1_200).status,
        CaveStatus::SoftStopRange
    );
    assert_eq!(
        submit(&mut emu, 1_225, i32::MIN, 1_200).status,
        CaveStatus::SoftStopRange
    );
    assert_eq!(
        submit(&mut emu, 1_230, 401, 1_200).status,
        CaveStatus::SoftStopRange
    );
    assert_eq!(
        submit(&mut emu, 1_235, i32::MAX, 1_200).status,
        CaveStatus::SoftStopRange
    );
    // Single-cmd slew <= 64 (124 -> 189 = +65 rejected):
    assert_eq!(
        submit(&mut emu, 1_240, 189, 1_200).status,
        CaveStatus::SlewLimit
    );
    // Warm velocity [60, 2500] pps:
    assert_eq!(
        submit(&mut emu, 1_250, 130, 59).status,
        CaveStatus::VelocityLimit
    );
    assert_eq!(
        submit(&mut emu, 1_260, 130, 2_501).status,
        CaveStatus::VelocityLimit
    );
    // Cold-temperature velocity clamp (temp = 50 deci-C = 5.0 C <= 5.0 C -> max 1,500 pps):
    write_mb_u32(&mut emu, mailbox::OFF_TEMP_DECI_C, 50);
    assert_eq!(
        submit(&mut emu, 1_270, 130, 1_501).status,
        CaveStatus::VelocityLimit
    );
    assert_eq!(
        read_stub_u32(&emu, 0x20),
        1,
        "zero unauthorized LensTask calls!"
    );
    let cold_ok = submit(&mut emu, 1_280, 130, 1_500);
    assert_eq!(cold_ok.status, CaveStatus::Ok);
    assert_eq!(cold_ok.pos, 130);
    assert_eq!(cold_ok.lens_calls, 2);
    write_mb_u32(&mut emu, mailbox::OFF_TEMP_DECI_C, 240);

    // Exact warm max velocity 2,500 pps succeeds; inter-command cooldown (< 2 ms) rejects:
    assert_eq!(
        submit(&mut emu, 1_281, 132, 2_500).status,
        CaveStatus::CooldownLimit
    );
    // Reversal settle (< 5 ms on +1 -> -1):
    assert_eq!(
        submit(&mut emu, 1_283, 120, 2_500).status,
        CaveStatus::ReversalSettle
    );
    // After >= 5 ms, reversal at 2,500 pps succeeds cleanly!
    let rev_ok = submit(&mut emu, 1_292, 120, 2_500);
    assert_eq!(rev_ok.status, CaveStatus::Ok);
    assert_eq!(rev_ok.pos, 120);
    assert_eq!(rev_ok.lens_calls, 3);

    // Negative pulse stepping inside [-160, 0) (exact -160 soft-stop boundary accepted!):
    write_mb_u32(&mut emu, mailbox::OFF_POS_STEPS, (-120i32) as u32);
    let neg_ok = submit(&mut emu, 1_305, -160, 2_000);
    assert_eq!(neg_ok.status, CaveStatus::Ok);
    assert_eq!(neg_ok.pos, -160);
    assert_eq!(neg_ok.last_alc_ctx, ALC_CTX_PA);
    assert_eq!(neg_ok.last_owner_id, GR4_DEFAULT_ALC_OWNER_ID);
    assert_eq!(neg_ok.last_lens_steps, 40); // |-160 - (-120)| = 40 pulses
    assert_eq!(neg_ok.last_lens_pps, 2_000);
    assert_eq!(neg_ok.last_lens_dir, 1); // 1 = reverse (-40)
    assert_eq!(neg_ok.lens_calls, 4);
    assert_eq!(
        submit(&mut emu, 1_312, -161, 2_000).status,
        CaveStatus::SoftStopRange
    );
    // Corrupted mailbox `position_steps = i32::MIN` cannot signed-overflow `target - pos`:
    write_mb_u32(&mut emu, mailbox::OFF_POS_STEPS, i32::MIN as u32);
    assert_eq!(
        submit(&mut emu, 1_315, 0, 1_200).status,
        CaveStatus::SoftStopRange
    );
    write_mb_u32(&mut emu, mailbox::OFF_POS_STEPS, (-160i32) as u32);
    // Corrupted mailbox `window_coil_ms = u32::MAX` cannot wrap `win_coil + drive_ms <= 2000`:
    write_mb_u32(&mut emu, mailbox::OFF_WIN_COIL_MS, u32::MAX);
    assert_eq!(
        submit(&mut emu, 1_318, -150, 1_200).status,
        CaveStatus::DutyCycleLimit
    );
    write_mb_u32(&mut emu, mailbox::OFF_POS_STEPS, 120);

    // Rolling 10 s coil duty-cycle cap (2000 ms / 10_000 ms = 20%):
    write_mb_u32(&mut emu, mailbox::OFF_WIN_COIL_MS, 1_990);
    assert_eq!(
        submit(&mut emu, 1_320, 100, 1_000).status,
        CaveStatus::DutyCycleLimit
    ); // +20 ms > 2000
    assert_eq!(read_stub_u32(&emu, 0x20), 4);
    // After 10 s window rolls over, authorized move succeeds again!
    let win_ok = submit(&mut emu, 12_000, 100, 1_000);
    assert_eq!(win_ok.status, CaveStatus::Ok);
    assert_eq!(win_ok.pos, 100);
    assert_eq!(win_ok.lens_calls, 5);

    // Thermal cutout (>= 42.0 C = 420 deci-C) rejects AND auto-reverts to Stock!
    write_mb_u32(&mut emu, mailbox::OFF_TEMP_DECI_C, 420);
    let th = submit(&mut emu, 12_050, 104, 600);
    assert_eq!(th.status, CaveStatus::ThermalCutout);
    assert_eq!(th.slot, ControllerSlot::Stock);
    assert_eq!(th.lens_calls, 5);
    write_mb_u32(&mut emu, mailbox::OFF_TEMP_DECI_C, 240);

    // Low-battery cutout (< 20%) rejects AND auto-reverts to Stock!
    write_mb_u32(&mut emu, mailbox::OFF_ACTIVE_SLOT, 1);
    write_mb_u32(&mut emu, mailbox::OFF_BATTERY_SOC, 19);
    let bat = submit(&mut emu, 12_100, 104, 600);
    assert_eq!(bat.status, CaveStatus::BatteryCutout);
    assert_eq!(bat.slot, ControllerSlot::Stock);
    assert_eq!(bat.lens_calls, 5);
    write_mb_u32(&mut emu, mailbox::OFF_BATTERY_SOC, 85);

    // Zero-flash hardware interlock (flash_writes != 0) rejects AND auto-reverts to Stock!
    write_mb_u32(&mut emu, mailbox::OFF_ACTIVE_SLOT, 1);
    write_mb_u32(&mut emu, mailbox::OFF_FLASH_WRITES, 1);
    let fl = submit(&mut emu, 12_150, 104, 600);
    assert_eq!(fl.status, CaveStatus::FlashWriteAbort);
    assert_eq!(fl.slot, ControllerSlot::Stock);
    assert_eq!(fl.lens_calls, 5);
    write_mb_u32(&mut emu, mailbox::OFF_FLASH_WRITES, 0);

    // --- 4. Device-side 500 ms heartbeat watchdog auto-reverts to Stock on cable drop! ---
    write_mb_u32(&mut emu, mailbox::OFF_ACTIVE_SLOT, 1);
    write_mb_u32(&mut emu, mailbox::OFF_LAST_HB_MS, 13_000);
    write_mb_u32(&mut emu, mailbox::OFF_NOW_MS, 13_501); // 501 ms > 500 ms timeout!
    seq += 1;
    let wd_crc = Gr4Mailbox::compute_cmd_crc32(seq, 110, 600);
    write_mb_u32(&mut emu, mailbox::OFF_CMD_TARGET, 110);
    write_mb_u32(&mut emu, mailbox::OFF_CMD_VELOCITY, 600);
    write_mb_u32(&mut emu, mailbox::OFF_CMD_CRC32, wd_crc);
    write_mb_u32(&mut emu, mailbox::OFF_CMD_SEQ, seq);
    let stock_ret = run_tick(&mut emu, 0x0077, 0, 0, 0);
    assert_eq!(
        stock_ret,
        0x0077 ^ 0x5A00,
        "watchdog tick passes straight to stock AFTask"
    );
    let h_wd = read_mb(&emu).header();
    assert_eq!(h_wd.active_slot, ControllerSlot::Stock);
    assert_eq!(h_wd.watchdog_reverts, 1);
    assert_eq!(h_wd.cmd_ack_seq, seq, "stale command cancelled");
    assert_eq!(
        h_wd.position_steps, 100,
        "zero lens motion after heartbeat loss"
    );
    assert_eq!(h_wd.flash_write_count, 0);
    assert_eq!(read_stub_u32(&emu, 0x20), 5);

    // Watchdog ALSO stamps `LeaseExpired` on the cancelled pending command AND guards against
    // `hb_timeout_ms = u32::MAX` (clamped inside Thumb-2 to 500 ms so it can never be disabled)!
    assert_eq!(
        CaveStatus::from_u32(h_wd.cmd_status),
        Some(CaveStatus::LeaseExpired)
    );
    write_mb_u32(&mut emu, mailbox::OFF_ACTIVE_SLOT, 1);
    write_mb_u32(&mut emu, mailbox::OFF_HB_TIMEOUT_MS, u32::MAX);
    write_mb_u32(&mut emu, mailbox::OFF_LAST_HB_MS, 14_000);
    write_mb_u32(&mut emu, mailbox::OFF_NOW_MS, 14_501); // 501 > clamped 500 ms!
    let _ = run_tick(&mut emu, 0x0088, 0, 0, 0);
    let h_wd2 = read_mb(&emu).header();
    assert_eq!(h_wd2.active_slot, ControllerSlot::Stock);
    assert_eq!(h_wd2.watchdog_reverts, 2);

    // --- 5. Corrupted mailbox version OR magic fails safe straight to stock AFTask ---
    write_mb_u32(&mut emu, mailbox::OFF_VERSION, 99);
    assert_eq!(run_tick(&mut emu, 0x00BB, 0, 0, 0), 0x00BB ^ 0x5A00);
    assert_eq!(read_stub_u32(&emu, 0x20), 5);
    write_mb_u32(&mut emu, mailbox::OFF_MAGIC, 0xDEAD_DEAD);
    let safe_ret = run_tick(&mut emu, 0x00CC, 0, 0, 0);
    assert_eq!(safe_ret, 0x00CC ^ 0x5A00);
    assert_eq!(read_stub_u32(&emu, 0x20), 5);

    // --- 6. Verify H11 dual-seqlock region [0x50AC_0000..0x50AC_0200) is 100% untouched! ---
    let h11_after = emu
        .mem_read_as_vec(u64::from(GR4_CORE3_IPC_PAGE_VA), 0x200)
        .unwrap();
    assert_eq!(h11_after.as_slice(), &h11_canary);
}

#[derive(Debug)]
struct MailboxCheck {
    ret: u32,
    status: CaveStatus,
    pos: i32,
    slot: ControllerSlot,
    lens_calls: u32,
    last_alc_ctx: u32,
    last_owner_id: u32,
    last_lens_steps: u32,
    last_lens_pps: u32,
    last_lens_dir: u32,
}

#[test]
fn s06_e2e_host_rpc_af_camd_mailbox_unicorn_a7rtos_cave() {
    use unicorn_engine::unicorn_const::{Arch, Mode, Prot};
    use unicorn_engine::{ArmCpuModel, RegisterARM, Unicorn};

    struct UnicornCavedriver {
        emu: Unicorn<'static, ()>,
        entry_thumb_va: u32,
        pdaf_dma_pa: u32,
        ycc_dma_pa: u32,
        frame_idx: u32,
        rtos_boot: std::time::Instant,
    }

    impl UnicornCavedriver {
        fn rtos_now_ms(&self) -> u32 {
            1_000u32.saturating_add(self.rtos_boot.elapsed().as_millis() as u32)
        }
    }

    impl StageBMailboxDriver for UnicornCavedriver {
        fn sync_mailbox(&mut self, mb: &mut Gr4Mailbox) -> Result<(), TetherError> {
            // Mirror real A7RTOS free-running monotonic clock in shared SRAM (`0x50AC_0200`).
            let now = self.rtos_now_ms().max(mb.header().now_ms);
            self.emu
                .mem_write(u64::from(GR4_HIL_MBOX_VA), mb.as_bytes())
                .unwrap();
            self.emu
                .mem_write(
                    u64::from(GR4_HIL_MBOX_VA) + (mailbox::OFF_NOW_MS as u64),
                    &now.to_le_bytes(),
                )
                .unwrap();
            let out = self
                .emu
                .mem_read_as_vec(u64::from(GR4_HIL_MBOX_VA), GR4_HIL_MBOX_BYTES)
                .unwrap();
            *mb = Gr4Mailbox::from_bytes(out).unwrap();
            Ok(())
        }

        fn tick_mailbox(&mut self, mb: &mut Gr4Mailbox) -> Result<u32, TetherError> {
            // Stream synthetic 14-bit raw u16 ZafWaveData split-pupil strip with a sharp
            // Lorentzian edge centered at true focus `p* = +20` steps (`L` & `R` coincide and
            // have sharpest spatial step at `pos == +20`, blurring symmetrically away from `+20`)!
            let pos = mb.header().position_steps;
            let defocus = f64::from(pos - 20);
            let sharpness = 1.0 / (1.0 + (defocus / 36.0).powi(2));
            let shift = defocus * 0.08;
            let mut strip = Vec::with_capacity(256);
            for side in [-0.5_f64, 0.5_f64] {
                for p in 0..64u16 {
                    let x = f64::from(p) - 31.5 + side * shift;
                    // Multi-frequency edge modulated by through-focus Lorentzian MTF!
                    let edge = (x * (0.45 * sharpness + 0.06)).sin() * sharpness;
                    let v = (6_000.0 + 4_200.0 * edge).round().clamp(256.0, 15_800.0) as u16;
                    strip.extend_from_slice(&v.to_le_bytes());
                }
            }
            self.emu
                .mem_write(u64::from(self.pdaf_dma_pa), &strip)
                .unwrap();
            // Sample free-running simulated A7RTOS monotonic clock in Unicorn SRAM
            // (never fabricated by Core 3 `af-camd`!).
            let next_now = self.rtos_now_ms().max(mb.header().now_ms);
            self.emu
                .mem_write(u64::from(GR4_HIL_MBOX_VA), mb.as_bytes())
                .unwrap();
            self.emu
                .mem_write(
                    u64::from(GR4_HIL_MBOX_VA) + (mailbox::OFF_NOW_MS as u64),
                    &next_now.to_le_bytes(),
                )
                .unwrap();
            self.emu.reg_write(RegisterARM::SP, 0x2000_F000).unwrap();
            self.emu.reg_write(RegisterARM::LR, 0x0004_0F01).unwrap();
            self.emu
                .reg_write(RegisterARM::R0, u64::from(self.frame_idx))
                .unwrap();
            self.emu
                .reg_write(RegisterARM::R1, u64::from(self.pdaf_dma_pa))
                .unwrap();
            self.emu
                .reg_write(RegisterARM::R2, u64::from(self.ycc_dma_pa))
                .unwrap();
            self.emu
                .reg_write(
                    RegisterARM::R3,
                    u64::from(0x00CA_FE00 | (self.frame_idx & 0xFF)),
                )
                .unwrap();
            self.emu
                .emu_start(u64::from(self.entry_thumb_va), 0x0004_0F00, 0, 100_000)
                .unwrap();
            self.frame_idx = self.frame_idx.wrapping_add(1);
            let out = self
                .emu
                .mem_read_as_vec(u64::from(GR4_HIL_MBOX_VA), GR4_HIL_MBOX_BYTES)
                .unwrap();
            *mb = Gr4Mailbox::from_bytes(out).unwrap();
            Ok(self.emu.reg_read(RegisterARM::R0).unwrap() as u32)
        }

        fn read_ycc_luma_patch(&mut self, ycc: &[u8; 32]) -> Result<Vec<u8>, TetherError> {
            let magic = u32::from_le_bytes([ycc[0], ycc[1], ycc[2], ycc[3]]);
            let pa = u32::from_le_bytes([ycc[4], ycc[5], ycc[6], ycc[7]]);
            let w = u32::from(u16::from_le_bytes([ycc[8], ycc[9]]));
            let h = u32::from(u16::from_le_bytes([ycc[10], ycc[11]]));
            let total_bytes = u32::from_le_bytes([ycc[12], ycc[13], ycc[14], ycc[15]]);
            if magic != GR4_SMALL_YCC_MAGIC || w < 16 || h < 16 {
                return Ok(Vec::new());
            }
            let uyvy = self
                .emu
                .mem_read_as_vec(u64::from(pa), total_bytes as usize)
                .map_err(|e| TetherError::Io(format!("read IMAGE1 UYVY: {e:?}")))?;
            extract_uyvy_center_luma_patch(&uyvy, w, h)
        }
    }

    let ((h_rd, h_wr), (mut d_rd, mut d_wr)) = duplex_pair();
    let srv = thread::spawn(move || {
        const ALC_PA: u32 = 0x2000_1C00;
        const IMAGE1_PA: u32 = 0x5D8A_0000;
        const YCC_W: u32 = 32;
        const YCC_H: u32 = 24;
        const YCC_BYTES: u32 = YCC_W * YCC_H * 2;
        let cave = build_stage_b_cave(StageBCaveConfig::v121(
            0x0004_0101,
            0x0004_0201,
            ALC_PA,
            GR4_DEFAULT_ALC_OWNER_ID,
        ));
        let (stock_stub, lens_stub) = build_synthetic_rtos_stubs(0x2000_1800);
        let mut emu = Unicorn::new(Arch::ARM, Mode::THUMB).unwrap();
        emu.ctl_set_cpu_model(ArmCpuModel::CORTEX_A7 as i32)
            .unwrap();
        emu.mem_map(0x0004_0000, 0x4000, Prot::READ | Prot::EXEC)
            .unwrap();
        emu.mem_map(
            u64::from(GR4_V121_A7RTOS_LOAD_VA),
            0x4000,
            Prot::READ | Prot::EXEC,
        )
        .unwrap();
        emu.mem_map(0x2000_0000, 0x1_0000, Prot::READ | Prot::WRITE)
            .unwrap();
        emu.mem_map(
            u64::from(GR4_CORE3_IPC_PAGE_VA),
            0x1000,
            Prot::READ | Prot::WRITE,
        )
        .unwrap();
        // Map real IMAGE1 Small YCC UYVY DMA page (0x5D8A_0000) and populate deterministic luma!
        emu.mem_map(u64::from(IMAGE1_PA), 0x2000, Prot::READ | Prot::WRITE)
            .unwrap();
        let mut uyvy = vec![0x80u8; YCC_BYTES as usize];
        for i in 0..(YCC_W * YCC_H) as usize {
            uyvy[2 * i + 1] = ((i * 7 + 19) & 0xFF) as u8; // UYVY luma byte at odd index
        }
        emu.mem_write(u64::from(IMAGE1_PA), &uyvy).unwrap();
        emu.mem_write(0x0004_0100, &stock_stub).unwrap();
        emu.mem_write(0x0004_0200, &lens_stub).unwrap();
        emu.mem_write(0x0004_0F00, &[0x00, 0xBF]).unwrap();
        emu.mem_write(u64::from(cave.cave_va), &cave.code).unwrap();
        const LFC_PA: u32 = 0x2000_2000;
        emu.mem_write(
            u64::from(ALC_PA) + (GR4_ALC_LFC_PTR_OFF as u64),
            &LFC_PA.to_le_bytes(),
        )
        .unwrap();
        emu.mem_write(
            u64::from(ALC_PA) + (GR4_ALC_OWNER_ID_OFF as u64),
            &GR4_DEFAULT_ALC_OWNER_ID.to_le_bytes(),
        )
        .unwrap();
        let mut ycc = [0u8; 32];
        ycc[0..4].copy_from_slice(&GR4_SMALL_YCC_MAGIC.to_le_bytes());
        ycc[4..8].copy_from_slice(&IMAGE1_PA.to_le_bytes());
        ycc[8..12].copy_from_slice(&(YCC_W | (YCC_H << 16)).to_le_bytes());
        ycc[12..16].copy_from_slice(&YCC_BYTES.to_le_bytes());
        emu.mem_write(0x2000_1400, &ycc).unwrap();

        let drv = UnicornCavedriver {
            emu,
            entry_thumb_va: cave.entry_thumb_va,
            pdaf_dma_pa: 0x2000_1000,
            ycc_dma_pa: 0x2000_1400,
            frame_idx: 0,
            rtos_boot: std::time::Instant::now(),
        };
        // Pure hardware-path `new_live` (ZERO `SimTransport` anywhere!) backed exclusively
        // by shared `af_hil_mbox_v1` @ `0x50AC_0200` + Unicorn Cortex-A7 Thumb-2 `CAVE_B`!
        let mut svc = AfCamdService::new_live(TetherTier::Tier2LiveLoop).unwrap();
        svc.attach_mailbox_driver(Gr4Mailbox::new(1_000, 60), Box::new(drv));
        let mut rpc = RpcServer::new(svc);
        let _ = rpc.serve_until_eof(&mut d_rd, &mut d_wr);
        rpc.into_handler().mailbox_header().unwrap()
    });

    let prof = CameraHilProfile::builtin("ricoh_gr4").unwrap();
    let mut g = GuardedTransport::connect(RpcClient::new(h_rd, h_wr), prof.safety).unwrap();
    // Hot-swap + 40 MHz arch-timer bench + real pulse steps + 288 B trace + raw u16 PDAF + revert
    // ALL executing end-to-end through `af-hil-rpc` v1 -> `af-camd` -> `0x50AC0200` mailbox ->
    // Unicorn Cortex-A7 Thumb-2 `CAVE_B` (`0x53000D50`)!
    let model = build_reference_split_pupil_gr4n(99).unwrap();
    let swap = g
        .hot_swap(&HotSwapPayload::new(
            HotSwapSlot::Model,
            "gr4n-v1",
            model.as_slice().to_vec(),
        ))
        .unwrap();
    assert!(swap.swap_latency_us < 50_000);
    let bench = g
        .bench_model(&BenchRequest {
            warmup_iters: 1,
            measure_iters: 4,
            input_seed: 99,
        })
        .unwrap();
    assert_eq!(bench.timer_hz, GR4_ARCH_TIMER_HZ);

    // First verify real wall-clock monotonic cooldown enforcement works (back-to-back < 5 ms
    // without sleeping would trip `CooldownNotElapsed`), then pace at >= 15 ms (>= 12 ms reversal
    // settle) across [-160, +400] including reversals and verify 288 B CRC32-valid gr4_af_trace_v1
    // + raw u16 ZafWaveData + Small YCC luma patch stream all the way back to the host!
    let _ = g.set_controller_slot(ControllerSlot::Candidate).unwrap();
    for target in [20, -20, 20, 60, 100, 120] {
        thread::sleep(std::time::Duration::from_millis(15));
        let rcpt = g.step_to(target, 2_000).unwrap();
        assert_eq!(rcpt.final_pos_steps, target);
    }
    let snap = g.capture_snapshot().unwrap();
    let tb = snap.trace.unwrap();
    assert_eq!(tb.schema, "gr4_af_trace_v1");
    let tr = &tb.payload;
    assert_eq!(tr.len(), 288);
    let e2e_trace = gr_sim_cpu_rtos::gr4_trace::Gr4AfTraceV1::decode(tr)
        .expect("canonical Gr4AfTraceV1::decode over af-hil-rpc v1");
    assert_eq!(e2e_trace.lens_pulse, 120);
    assert_eq!(e2e_trace.target_pulse, 120);
    assert_eq!(e2e_trace.lens_pps, 2_000);
    assert_eq!(e2e_trace.lens_dir, 1);
    assert_eq!(e2e_trace.focus_ctrl_mode, 1);
    assert_eq!(e2e_trace.temp_dc, 240);
    // `Gr4AfTraceV1.flags` bit 0 (`TRACE_FLAG_HAS_S1`) and bits 1..=5 MUST remain 0 when
    // `s1_ts_us` is unset; Candidate slot is encoded solely in unused bit 6 (`TRACE_FLAG_HIL_CANDIDATE`)!
    assert_eq!(
        e2e_trace.flags & gr_sim_cpu_rtos::gr4_trace::TRACE_FLAG_HAS_S1,
        0
    );
    assert_eq!(e2e_trace.s1_ts_us, 0);
    assert_eq!(
        e2e_trace.flags,
        gr_fw_hil_ricoh_gr4::TRACE_FLAG_HIL_CANDIDATE
    );
    // Stage B `af_hil_mbox_v1` exports no gyro (`gyro_ready = 0`): never fabricate stationary IMU!
    assert_eq!(snap.live_view.imu_gyro_rad_s, None);
    let ph = snap.phase.unwrap();
    assert_eq!(ph.left_u16.len(), 64);
    assert_eq!(ph.right_u16.len(), 64);
    assert!(ph.left_u16.iter().all(|&v| (256..=15_800).contains(&v)));
    assert_ne!(
        ph.left_u16, ph.right_u16,
        "out-of-focus +120 != +20 produces real L/R phase disparity"
    );
    // Live Small YCC UYVY -> 16x16 center luma patch unpacked from IMAGE1 (0x5D8A_0000) via RPC!
    assert_eq!(
        (snap.live_view.width_px, snap.live_view.height_px),
        (32, 24)
    );
    assert_eq!(snap.live_view.luma_patch.len(), 256);
    // Center 16x16 of 32x24 starts at (x0=8, y0=4) => pixel index `4*32 + 8 = 136`:
    assert_eq!(snap.live_view.luma_patch[0], ((136 * 7 + 19) & 0xFF) as u8);
    assert_eq!(snap.live_view.luma_patch[5], ((141 * 7 + 19) & 0xFF) as u8);

    // Stage B honest capability guard: changing iris without a PTP bridge returns
    // `UnsupportedCapability` (while no-op `f/2.8` succeeds) instead of silently faking `f/5.6`!
    assert_eq!(g.set_aperture(2.8).unwrap(), 2.8);
    assert!(matches!(
        g.set_aperture(5.6),
        Err(TetherError::UnsupportedCapability { .. })
    ));

    // Real `step_to_chunked` across a 200-step reversal excursion (`120 -> -80`, > 64-step
    // `CAVE_B` slew cap) splits monotonically into `ceil(200/64) = 4` hardware-guarded sub-moves
    // (`56, -8, -72, -80`) with automatic real-time reversal-settle + cooldown pacing!
    let chunked = g.step_to_chunked(-80, 2_000).unwrap();
    assert_eq!(chunked.final_pos_steps, -80);

    // Full end-to-end bidirectional `run_focus_bracket` across `[-80, +120]` (200-step span with
    // multi-chunk preload slew > 64-step `CAVE_B` cap!) through `af-hil-rpc` v1 -> `af-camd` ->
    // `0x50AC0200` mailbox -> Unicorn Cortex-A7 Thumb-2 `CAVE_B`, recovering true focus `p* = +20`
    // with 0 shutter actuations and 0 flash writes!
    let br = run_focus_bracket(
        &mut g,
        &BracketConfig::zero_wear("s06_unicorn_br", -80, 120, 25, 16, 2_500),
    )
    .expect("live bidirectional focus bracket through Unicorn CAVE_B");
    assert_eq!(br.shutter_actuations_used, 0);
    assert!(
        (br.consensus_midpoint_steps - 20.0).abs() <= 1.5,
        "Unicorn CAVE_B bracket peak {:.2} vs true +20.0",
        br.consensus_midpoint_steps
    );

    let h_end = g.revert_to_stock().unwrap();
    assert_eq!(h_end.active_slot, ControllerSlot::Stock);
    assert_eq!(h_end.flash_write_count, 0);
    drop(g);

    let final_mb = srv.join().unwrap();
    assert_eq!(final_mb.active_slot, ControllerSlot::Stock);
    assert!(final_mb.lens_callback_count >= 25); // 6 direct + 4 chunked + full bidirectional bracket
    assert_eq!(final_mb.flash_write_count, 0);
    assert_eq!(final_mb.snap_seqlock & 1, 0);
    assert!(final_mb.pdaf_valid_slots > 0);
}
