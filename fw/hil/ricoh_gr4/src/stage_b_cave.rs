#![forbid(unsafe_code)]

//! Clean-room ARMv7 Cortex-A7 Thumb-2 Stage B `A7RTOS` in-RAM code-cave builder.
//!
//! Assembles the complete, self-contained, zero-relocation, zero-heap, zero-FP
//! Thumb-2 Stage B hook image mapped into the verified Ricoh GR IV `v1.21` `AP=6`
//! RO (`XN=0`) zero cave `CAVE_B` @ `0x5300_0D50..0x5300_2000` (`4,784 B`, strictly
//! disjoint from `CAVE_A` @ `0x5300_2200..0x5300_4000` and from all safety-fenced
//! partitions).
//!
//! Calling convention (Thumb-2 AAPCS):
//! ```text
//! uint32_t gr4_stage_b_tick(
//!     uint32_t        af_event_arg0, // r0 — forwarded untouched to stock_af_fn on Stock slot
//!     const uint16_t *pdaf_dma,      // r1 — optional 128 x u16 (64L + 64R) ZafWaveData strip (0 = none)
//!     const uint8_t  *ycc_dma,       // r2 — optional 32 B Small YCC 736x512 IMAGE1 descriptor (0 = none)
//!     uint32_t        zwd_word       // r3 — live Zwd AF telemetry word mirrored into gr4_af_trace_v1
//! );
//! ```
//!
//! Configured with 5 clean-room link parameters (baked via `MOVW`/`MOVT`, zero data
//! relocations):
//! - `mailbox_pa` (default `0x50AC_0200`) — `3,584 B` `af_hil_mbox_v1` [`crate::mailbox::Gr4Mailbox`]
//! - `stock_af_addr` — stock `A7RTOS` AF tick entry (ARM32 or Thumb-2 via `BLX`)
//! - `lens_drive_addr` — stock 5-arg `AfLensControl_MoveFocus` (`0x5360_E2E8`):
//!   `uint32_t(void* alc, uint32_t owner_id, uint16_t steps, uint16_t pps, uint32_t dir)`
//!   (`dir = 0` for `target > cur`, `dir = 1` for `target < cur`, passed at 8-byte-aligned
//!   `[sp]`; returns non-zero when `[alc + 0xCC] != 0` busy)
//! - `alc_ctx_va` — `AfLensControl` instance pointer (`r0`; non-null required)
//! - `alc_owner_id` — `AfLensControl` owner token (`r1`)
//!
//! Co-hosting note: standalone Stage B fits in `CAVE_B` (`0x5300_0D50..0x5300_2000`,
//! `4,784 B`, `disjoint_from_cave_a = true`); when co-hosted with
//! `gr4_v121_frontier_cave.elf` + `HOOKS_RO_EXT` (`0x5441_0000..0x5441_2000`), use
//! [`StageBCaveConfig::v121_cohosted`] at `GR4_V121_HIL_RO_EXT_VA`
//! (`0x5441_6000..0x5441_7000`, `disjoint_from_af_hooks = true`, `[BENCH-VERIFY]` loader).
//!
//! Every safety invariant runs directly in Cortex-A7 Thumb-2 machine code inside `A7RTOS`:
//! 1. Mailbox magic (`"GR4H"`) + version (`== 1`) + zero-flash (`flash_writes == 0`) gate.
//! 2. Sequence-locked (`snap_seqlock` odd/even + `DMB SY`) zero-copy telemetry export:
//!    copies `256 B` raw `u16` L/R `ZafWaveData` strip into 8-slot ring `pdaf_ring_wr & 7`,
//!    copies `32 B` `Small YCC` (`736x512` UYVY in `IMAGE1`) descriptor + bumps `ycc_frame_seq`,
//!    and emits a canonical `288 B` `"GR4T"` `gr4_af_trace_v1` record (`frame_id` @ `+12`,
//!    `frame_ts_us` @ `+16`, `valid_ring_slots` @ `+47`, `lens_pulse: i16` @ `+48`,
//!    `target_pulse: i16` @ `+50`, `lens_pps: u16` @ `+52`, `lens_dir: i8` @ `+54`,
//!    `focus_ctrl_mode` @ `+55`, `temp_dc: i16` @ `+68`, `cave_cmd_{lo,hi}` @ `+276..+284`)
//!    sealed with inline IEEE CRC-32 @ `+284`.
//! 3. Device-side heartbeat watchdog (`heartbeat_timeout_ms` clamped to `1..=5,000 ms`,
//!    default `500 ms`): if `active_slot == Candidate` and
//!    `(now_ms - last_heartbeat_ms) > clamped_timeout_ms`, atomically sets
//!    `active_slot = Stock`, marks any pending command `CaveStatus::LeaseExpired (0xE10C)`
//!    with `DMB SY` before `cmd_ack_seq`, increments `watchdog_reverts`, and falls through
//!    to stock `A7RTOS` AF.
//! 4. Per-trial A/B controller gate:
//!    - `active_slot == 0` (`Stock`): increments `stock_passthrough_count`, restores
//!      exact incoming `(r0..r3)`, calls `stock_af_addr`, preserves all callee-saved
//!      `r4..=r11`, and returns stock `r0`.
//!    - `active_slot == 1` (`Candidate`): increments `candidate_tick_count`; when
//!      `cmd_seq != cmd_ack_seq`, enforces thermal (`< 42.0 C`), battery (`>= 20%`),
//!      TOCTOU-free stack-staged inline IEEE CRC-32 over `[cmd_seq, cmd_target, cmd_velocity]`,
//!      hardware pulse bounds (`[-160, +400]`), max slew (`<= 64` steps), warm/cold rate
//!      (`[60, 2,500] pps` warm / `[60, 1,500] pps` at `T <= 5.0 C`), inter-command
//!      cooldown (`>= 2 ms`), reversal settle (`>= 5 ms`), and leaky-bucket rolling coil
//!      duty cap (`<= 2,000 ms` per `10 s`, `200 ms/s` replenishment — zero boundary burst),
//!      invoking 5-arg `AfLensControl_MoveFocus` and committing position/duty ONLY when it
//!      returns `1` (`1 = OK`, `0 = FAIL/BUSY/OWNER-MISMATCH`; `CaveStatus::LensBusy` on `r0 != 1`),
//!      and forcing immediate `Stock` revert on thermal, battery, or flash-write faults.

use crate::mailbox::{
    CaveStatus, GR4_COLD_TEMP_DECI_C, GR4_DEFAULT_HB_TIMEOUT_MS, GR4_DUTY_DECAY_DIV,
    GR4_MAX_COIL_MS_PER_WINDOW, GR4_MAX_HB_TIMEOUT_MS, GR4_MAX_PPS_COLD, GR4_MAX_PPS_WARM,
    GR4_MAX_SLEW_STEPS, GR4_MIN_BATTERY_SOC, GR4_MIN_COOLDOWN_MS, GR4_MIN_PPS, GR4_POS_MAX,
    GR4_POS_MIN, GR4_REVERSAL_SETTLE_MS, GR4_THERMAL_CUTOUT_DECI_C, GR4_TRACE_MAGIC,
    GR4_TRACE_VER_LEN, MAILBOX_MAGIC, MAILBOX_VERSION, OFF_ACTIVE_SLOT, OFF_BATTERY_SOC,
    OFF_CAND_TICKS, OFF_CMD_ACK_SEQ, OFF_CMD_CRC32, OFF_CMD_DRIVE_MS, OFF_CMD_PAYLOAD_LEN,
    OFF_CMD_SEQ, OFF_CMD_STATUS, OFF_CMD_TARGET, OFF_CMD_VELOCITY, OFF_CUM_COIL_MS,
    OFF_FLASH_WRITES, OFF_HB_TIMEOUT_MS, OFF_LAST_CMD_MS, OFF_LAST_DIR, OFF_LAST_HB_MS,
    OFF_LENS_CB_COUNT, OFF_MAGIC, OFF_NOW_MS, OFF_PDAF_RING, OFF_PDAF_RING_WR, OFF_PDAF_VALID,
    OFF_POS_STEPS, OFF_SNAP_SEQLOCK, OFF_STOCK_TICKS, OFF_TEMP_DECI_C, OFF_TRACE_REC,
    OFF_TRACE_SEQ, OFF_VERSION, OFF_WATCHDOG_REVERTS, OFF_WIN_COIL_MS, OFF_WIN_START_MS,
    OFF_YCC_DESC, OFF_YCC_SEQ, PDAF_SLOT_BYTES, TRACE_REC_CRC_OFF,
};
use crate::manifest::{
    GR4_HIL_MBOX_VA, GR4_V121_CAVE_A_MAX_BYTES, GR4_V121_CAVE_A_VA, GR4_V121_CAVE_B_END,
    GR4_V121_CAVE_B_MAX_BYTES, GR4_V121_CAVE_B_VA, GR4_V121_HIL_RO_EXT_MAX_BYTES,
    GR4_V121_HIL_RO_EXT_VA,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Target link configuration for the Stage B soft-float Thumb-2 `AP=6` RO `A7RTOS` code-cave.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageBCaveConfig {
    /// Code-cave VA (default `GR4_V121_CAVE_B_VA = 0x5300_0D50`, `4,784 B` `AP=6` RO zero cave).
    pub cave_va: u32,
    /// Shared-RAM `af_hil_mbox_v1` VA (default `GR4_HIL_MBOX_VA = 0x50AC_0200`, `3,584 B`).
    pub mailbox_pa: u32,
    /// Stock `A7RTOS` AF entry address (bit 0 = 0 for ARM32, 1 for Thumb-2 interworking `BLX`).
    pub stock_af_addr: u32,
    /// Stock 5-arg `AfLensControl_MoveFocus` (`0x5360_E2E8`, ARM32 or Thumb-2 interworking `BLX`):
    /// `uint32_t(void* alc, uint32_t owner_id, uint16_t steps, uint16_t pps, uint32_t dir)`.
    pub lens_drive_addr: u32,
    /// `AfLensControl` instance pointer (`void* alc`, passed in `r0`; `[alc + 0x0C]` is
    /// `LensFocusControl*`, `[alc + 0x14]` is `owner_id`, and `[[alc + 0x0C] + 0xCC]` is the busy byte).
    pub alc_ctx_va: u32,
    /// `AfLensControl` owner ID (`uint32_t owner_id`, passed in `r1`).
    pub alc_owner_id: u32,
}

/// Default `AfLensControl` owner token used by Stage B HIL pulse commands (`1`).
pub const GR4_DEFAULT_ALC_OWNER_ID: u32 = 1;
/// Byte offset of the `LensFocusControl*` pointer inside `AfLensControl` (`[alc + 0x0C]`).
pub const GR4_ALC_LFC_PTR_OFF: usize = 0x0C;
/// Byte offset of the `owner_id` word inside `AfLensControl` (`[alc + 0x14]`).
pub const GR4_ALC_OWNER_ID_OFF: usize = 0x14;
/// Byte offset of the busy-state flag byte inside `LensFocusControl`
/// (`[[alc + 0x0C] + 0xCC] != 0` => `LFC_SubmitCmd` returns `1`, `AfLensControl_MoveFocus` returns `0`).
pub const GR4_LFC_BUSY_BYTE_OFF: usize = 0xCC;

impl StageBCaveConfig {
    /// Standalone Ricoh GR IV `v1.21` `CAVE_B` (`0x5300_0D50`, `4,784 B`) + `af_hil_mbox_v1`
    /// (`0x50AC_0200`, `3,584 B`). Disjoint from `CAVE_A`; use [`Self::v121_cohosted`] when
    /// `gr4_v121_frontier_cave.elf` also occupies `CAVE_B`.
    pub const fn v121(
        stock_af_addr: u32,
        lens_drive_addr: u32,
        alc_ctx_va: u32,
        alc_owner_id: u32,
    ) -> Self {
        Self {
            cave_va: GR4_V121_CAVE_B_VA,
            mailbox_pa: GR4_HIL_MBOX_VA,
            stock_af_addr,
            lens_drive_addr,
            alc_ctx_va,
            alc_owner_id,
        }
    }

    /// Co-hosted Ricoh GR IV `v1.21` `HIL_RO_EXT` (`0x5441_6000..0x5441_7000`, `4,096 B`) —
    /// strictly disjoint from both `CAVE_A`/`CAVE_B` (`gr4_v121_frontier_cave.elf`) and
    /// `HOOKS_RO_EXT` (`0x5441_0000..0x5441_2000`). On-camera tail loader is `[BENCH-VERIFY]`.
    pub const fn v121_cohosted(
        stock_af_addr: u32,
        lens_drive_addr: u32,
        alc_ctx_va: u32,
        alc_owner_id: u32,
    ) -> Self {
        Self {
            cave_va: GR4_V121_HIL_RO_EXT_VA,
            mailbox_pa: GR4_HIL_MBOX_VA,
            stock_af_addr,
            lens_drive_addr,
            alc_ctx_va,
            alc_owner_id,
        }
    }
}

/// Assembled clean-room Thumb-2 code-cave artifact + budget audit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageBCaveArtifact {
    pub cave_va: u32,
    pub entry_thumb_va: u32,
    pub code: Vec<u8>,
    pub byte_len: usize,
    pub max_bytes: usize,
    pub within_v121_ro_cave: bool,
    /// `true` when outside `CAVE_A` (`0x5300_2200..0x5300_4000`), i.e. in `CAVE_B` or `HIL_RO_EXT`.
    pub disjoint_from_cave_a: bool,
    /// `true` when strictly disjoint from `CAVE_A`, `CAVE_B` (`gr4_v121_frontier_cave.elf`),
    /// `HOOKS_RO_EXT` (`0x5441_0000..0x5441_2000`), AND `PYRAMID_RO_EXT` (`0x5441_2000..0x5441_6000`),
    /// i.e. inside `HIL_RO_EXT` (`0x5441_6000..0x5441_7000`).
    pub disjoint_from_af_hooks: bool,
    pub sha256: String,
}

// Stack-frame offsets (`PUSH.W {r4-r11, lr}` = 36 B + `SUB sp, #28` = 64 B, 8-byte AAPCS aligned):
//   [sp + 0]  = 5th AAPCS arg `uint32_t dir` for `AfLensControl_MoveFocus` (0 = fwd, 1 = rev)
//   [sp + 4]  = saved `dir_i32` (+1 or -1)
//   [sp + 8]  = staged `cmd_seq`      \
//   [sp + 12] = staged `cmd_target`    | TOCTOU-free 12 B CRC-verified command copy
//   [sp + 16] = staged `cmd_velocity` /
//   [sp + 20] = staged `new_win_coil_ms` (committed ONLY after MoveFocus returns 1)
//   [sp + 24] = staged `drive_ms`        (committed ONLY after MoveFocus returns 1)
const SP_ARG_DIR: usize = 0;
const SP_DIR_I32: usize = 4;
const SP_CMD_SEQ: usize = 8;
const SP_CMD_TARGET: usize = 12;
const SP_CMD_VEL: usize = 16;
const SP_NEW_WIN_COIL: usize = 20;
const SP_DRIVE_MS: usize = 24;
const SP_FRAME_WORDS: u8 = 7; // 28 B (+ 36 B push = 64 B, mod 8 == 0)

/// Builds the complete clean-room Thumb-2 Stage B A7RTOS code-cave image.
#[allow(clippy::too_many_lines)]
pub fn build_stage_b_cave(cfg: StageBCaveConfig) -> StageBCaveArtifact {
    let mut a = Thumb2Asm::new();

    a.push_w_r4_r11_lr();
    a.sub_sp_imm4(SP_FRAME_WORDS);

    a.mov_reg(5, 0);
    a.mov_reg(6, 1);
    a.mov_reg(7, 2);
    a.mov_reg(8, 3);
    a.mov32(4, cfg.mailbox_pa);

    // 1. Validate mailbox magic == "GR4H" AND version == 1; else fail-safe straight to Stock.
    a.ldr_imm(0, 4, OFF_MAGIC);
    a.mov32(1, MAILBOX_MAGIC);
    a.cmp_reg(0, 1);
    a.b_cond(Cond::Ne, "stock_passthrough_no_mb");
    a.ldr_imm(0, 4, OFF_VERSION);
    a.cmp_imm8(0, MAILBOX_VERSION as u8);
    a.b_cond(Cond::Ne, "stock_passthrough_no_mb");

    // 2. Hard zero-flash interlock: if flash_write_count != 0 -> emergency revert + abort!
    a.ldr_imm(0, 4, OFF_FLASH_WRITES);
    a.cmp_imm8(0, 0);
    a.b_cond(Cond::Ne, "flash_abort");

    // Load now_ms into r9.
    a.ldr_imm(9, 4, OFF_NOW_MS);

    // 3. Begin sequence-locked snapshot export: bump OFF_SNAP_SEQLOCK to odd + DMB SY.
    a.ldr_imm(0, 4, OFF_SNAP_SEQLOCK);
    a.add_imm12(0, 0, 1);
    a.str_imm(0, 4, OFF_SNAP_SEQLOCK);
    a.dmb_sy();

    // 3a. Live 8-slot ZafWaveData raw u16 strip capture (if r6 != 0): copy 256 B into (wr & 7).
    const _: () = assert!(PDAF_SLOT_BYTES == 256);
    a.cmp_imm8(6, 0);
    a.b_cond(Cond::Eq, "skip_pdaf");
    a.ldr_imm(0, 4, OFF_PDAF_RING_WR);
    a.and_imm(2, 0, 7); // slot = wr & 7
    a.lsl_imm(2, 2, 8); // slot * 256
    a.add_imm12(1, 4, OFF_PDAF_RING as u16);
    a.add_reg3(1, 1, 2); // r1 = dst = mailbox + OFF_PDAF_RING + slot * 256
    a.mov_reg(2, 6); // r2 = src (pdaf_dma)
    a.mov32(3, (PDAF_SLOT_BYTES / 4) as u32); // 64 words = 256 B
    a.label("pdaf_copy_loop");
    a.ldr_post4(10, 2);
    a.str_post4(10, 1);
    a.subs_imm8(3, 1);
    a.b_cond(Cond::Ne, "pdaf_copy_loop");
    // wr += 1; valid = min(8, wr)
    a.add_imm12(0, 0, 1);
    a.str_imm(0, 4, OFF_PDAF_RING_WR);
    a.mov_reg(1, 0);
    a.cmp_imm8(1, 8);
    a.b_cond(Cond::Ls, "pdaf_valid_ok");
    a.mov32(1, 8);
    a.label("pdaf_valid_ok");
    a.str_imm(1, 4, OFF_PDAF_VALID);
    a.label("skip_pdaf");

    // 3b. Zero-copy Small YCC (736x512 UYVY, 0xB8000 B in IMAGE1) 32 B descriptor + bump seq.
    a.cmp_imm8(7, 0);
    a.b_cond(Cond::Eq, "skip_ycc");
    a.add_imm12(1, 4, OFF_YCC_DESC as u16);
    a.mov_reg(2, 7);
    a.mov32(3, 8); // 8 words = 32 B
    a.label("ycc_copy_loop");
    a.ldr_post4(10, 2);
    a.str_post4(10, 1);
    a.subs_imm8(3, 1);
    a.b_cond(Cond::Ne, "ycc_copy_loop");
    a.ldr_imm(0, 4, OFF_YCC_SEQ);
    a.add_imm12(0, 0, 1);
    a.str_imm(0, 4, OFF_YCC_SEQ);
    a.label("skip_ycc");

    // 3c. Emit canonical 288-byte `gr4_af_trace_v1` ("GR4T", version=1, record_len=288)
    //     matching `sim/cpu/rtos/src/gr4_trace.rs` field-for-field + inline IEEE CRC-32 @ +284!
    a.add_imm12(1, 4, OFF_TRACE_REC as u16);
    // Zero payload [0..284) (71 words) so no reserved/SAD bytes leak stale data.
    a.mov_reg(2, 1);
    a.mov32(10, 0);
    a.mov32(3, (TRACE_REC_CRC_OFF / 4) as u32);
    a.label("trc_zero_loop");
    a.str_post4(10, 2);
    a.subs_imm8(3, 1);
    a.b_cond(Cond::Ne, "trc_zero_loop");

    a.ldr_imm(0, 4, OFF_TRACE_SEQ);
    a.add_imm12(0, 0, 1);
    a.str_imm(0, 4, OFF_TRACE_SEQ);
    a.mov32(2, GR4_TRACE_MAGIC);
    a.str_imm(2, 1, 0); // [+0..+4]  magic = 0x5434_5247 ("GR4T")
                        // [+4..+8] version=1 (u8 @ +4) | flags=((active_slot&1)<<6) (u8 @ +5, TRACE_FLAG_HIL_CANDIDATE;
                        //          keeps bits 0..=5 HAS_S1..PRE_S1 zero!) | record_len=288 (u16 @ +6)
    a.ldr_imm(3, 4, OFF_ACTIVE_SLOT);
    a.and_imm(10, 3, 1);
    a.lsl_imm(10, 10, 14); // bit 6 of byte +5 == bit 14 of word +4
    a.mov32(2, GR4_TRACE_VER_LEN);
    a.orr_reg3(2, 2, 10);
    a.str_imm(2, 1, 4);
    a.str_imm(0, 1, 8); // [+8..+12]  seq = trace_seq
    a.ldr_imm(2, 4, OFF_YCC_SEQ);
    a.str_imm(2, 1, 12); // [+12..+16] frame_id = ycc_frame_seq
    a.mov32(2, 1_000);
    a.mul_reg3(2, 9, 2);
    a.str_imm(2, 1, 16); // [+16..+20] frame_ts_us = now_ms.wrapping_mul(1_000)
                         // [+44..+48] valid_ring_slots (u8 @ +47)
    a.ldr_imm(2, 4, OFF_PDAF_VALID);
    a.lsl_imm(2, 2, 24);
    a.str_imm(2, 1, 44);
    // [+48..+52] lens_pulse (i16 @ +48) | (target_pulse (i16 @ +50) << 16)
    a.ldr_imm(2, 4, OFF_POS_STEPS);
    a.uxth_reg(2, 2);
    a.ldr_imm(10, 4, OFF_CMD_TARGET);
    a.lsl_imm(10, 10, 16);
    a.orr_reg3(2, 2, 10);
    a.str_imm(2, 1, 48);
    // [+52..+56] lens_pps (u16 @ +52) | (lens_dir (i8 @ +54) << 16) | (focus_ctrl_mode (u8 @ +55) << 24)
    a.ldr_imm(2, 4, OFF_CMD_VELOCITY);
    a.uxth_reg(2, 2);
    a.ldr_imm(10, 4, OFF_LAST_DIR);
    a.and_imm(10, 10, 0xFF);
    a.lsl_imm(10, 10, 16);
    a.orr_reg3(2, 2, 10);
    a.and_imm(10, 3, 0xFF);
    a.lsl_imm(10, 10, 24);
    a.orr_reg3(2, 2, 10);
    a.str_imm(2, 1, 52);
    // [+68..+72] temp_dc (i16 @ +68) | (dir_diff_pls=0 << 16)
    a.ldr_imm(2, 4, OFF_TEMP_DECI_C);
    a.uxth_reg(2, 2);
    a.str_imm(2, 1, 68);
    // [+276..+284] cave_cmd_lo = zwd_word, cave_cmd_hi = pdaf_ring_wr
    a.str_imm(8, 1, 276);
    a.ldr_imm(2, 4, OFF_PDAF_RING_WR);
    a.str_imm(2, 1, 280);
    // Compute IEEE-802.3 CRC32 over trace[0..284] directly in Thumb-2 and store at trace[284]!
    emit_inline_crc32(
        &mut a,
        4,
        OFF_TRACE_REC as u16,
        TRACE_REC_CRC_OFF as u32,
        "trc",
    );
    a.str_imm(0, 4, OFF_TRACE_REC + TRACE_REC_CRC_OFF);
    // Release seqlock (even) with DMB SY before and after.
    a.dmb_sy();
    a.ldr_imm(0, 4, OFF_SNAP_SEQLOCK);
    a.add_imm12(0, 0, 1);
    a.str_imm(0, 4, OFF_SNAP_SEQLOCK);
    a.dmb_sy();

    // 4. Live A/B controller slot check: 0 => untouched Stock pass-through.
    a.ldr_imm(0, 4, OFF_ACTIVE_SLOT);
    a.cmp_imm8(0, 1);
    a.b_cond(Cond::Ne, "stock_passthrough");

    // 5. Device-side heartbeat watchdog: clamp hb_timeout_ms into 1..=GR4_MAX_HB_TIMEOUT_MS
    //    (0 or > 5,000 ms => GR4_DEFAULT_HB_TIMEOUT_MS = 500 ms so u32::MAX cannot disable it!).
    a.ldr_imm(1, 4, OFF_LAST_HB_MS);
    a.sub_reg3(1, 9, 1); // elapsed = now_ms.wrapping_sub(last_hb_ms)
    a.ldr_imm(2, 4, OFF_HB_TIMEOUT_MS);
    a.cmp_imm8(2, 0);
    a.b_cond(Cond::Eq, "hb_clamp_default");
    a.mov32(3, GR4_MAX_HB_TIMEOUT_MS);
    a.cmp_reg(2, 3);
    a.b_cond(Cond::Ls, "hb_timeout_ready");
    a.label("hb_clamp_default");
    a.mov32(2, GR4_DEFAULT_HB_TIMEOUT_MS);
    a.label("hb_timeout_ready");
    a.cmp_reg(1, 2);
    a.b_cond(Cond::Ls, "heartbeat_ok");
    // Watchdog tripped! Revert slot -> Stock, bump watchdog_reverts, and if a command is
    // pending (cmd_seq != cmd_ack_seq), stamp LeaseExpired (0xE10C) + drive_ms=0 + DMB SY
    // BEFORE publishing cmd_ack_seq so Core 3 never mistakes a cancelled move for Ok(0)!
    a.mov32(0, 0);
    a.str_imm(0, 4, OFF_ACTIVE_SLOT);
    a.ldr_imm(1, 4, OFF_WATCHDOG_REVERTS);
    a.add_imm12(1, 1, 1);
    a.str_imm(1, 4, OFF_WATCHDOG_REVERTS);
    a.ldr_imm(1, 4, OFF_CMD_SEQ);
    a.ldr_imm(2, 4, OFF_CMD_ACK_SEQ);
    a.cmp_reg(1, 2);
    a.b_cond(Cond::Eq, "wd_no_pending_cmd");
    a.str_imm(0, 4, OFF_CMD_DRIVE_MS);
    a.mov32(2, CaveStatus::LeaseExpired as u32);
    a.str_imm(2, 4, OFF_CMD_STATUS);
    a.dmb_sy();
    a.str_imm(1, 4, OFF_CMD_ACK_SEQ);
    a.label("wd_no_pending_cmd");
    a.dmb_sy();
    a.b_uncond("stock_passthrough");

    // 6. Candidate mode active & heartbeat fresh!
    a.label("heartbeat_ok");
    a.ldr_imm(0, 4, OFF_CAND_TICKS);
    a.add_imm12(0, 0, 1);
    a.str_imm(0, 4, OFF_CAND_TICKS);

    // Pre-stage cmd_seq on stack with acquire DMB SY so emergency aborts and acks always
    // acknowledge the exact observed cmd_seq (zero shared-DRAM TOCTOU).
    a.ldr_imm(0, 4, OFF_CMD_SEQ);
    a.dmb_sy();
    a.str_imm(0, 13, SP_CMD_SEQ);

    // Thermal emergency check: temp_deci_c >= 420 -> revert to Stock + reject 0xE105!
    a.ldr_imm(0, 4, OFF_TEMP_DECI_C);
    a.mov32(1, GR4_THERMAL_CUTOUT_DECI_C as u32);
    a.cmp_reg(0, 1);
    a.b_cond(Cond::Ge, "thermal_abort");

    // Battery emergency check: battery_soc_pct < 20 -> revert to Stock + reject 0xE106!
    a.ldr_imm(0, 4, OFF_BATTERY_SOC);
    a.cmp_imm8(0, GR4_MIN_BATTERY_SOC as u8);
    a.b_cond(Cond::Lo, "battery_abort");

    // Check if a new pulse-step command is pending (staged cmd_seq != cmd_ack_seq).
    a.ldr_imm(0, 13, SP_CMD_SEQ);
    a.ldr_imm(1, 4, OFF_CMD_ACK_SEQ);
    a.cmp_reg(0, 1);
    a.b_cond(Cond::Eq, "cand_done_ok");

    // 6.0 Stage [cmd_seq, cmd_target, cmd_velocity] onto private stack [sp+8..sp+20] and
    //     verify inline IEEE-802.3 CRC32 before inspecting fields (eliminates TOCTOU).
    a.ldr_imm(10, 4, OFF_CMD_TARGET);
    a.ldr_imm(11, 4, OFF_CMD_VELOCITY);
    a.str_imm(10, 13, SP_CMD_TARGET);
    a.str_imm(11, 13, SP_CMD_VEL);
    emit_inline_crc32(
        &mut a,
        13,
        SP_CMD_SEQ as u16,
        OFF_CMD_PAYLOAD_LEN as u32,
        "cmd",
    );
    a.ldr_imm(1, 4, OFF_CMD_CRC32);
    a.cmp_reg(0, 1);
    a.b_cond(Cond::Ne, "rej_bad_crc");

    // Reload CRC-verified target (r10) and velocity (r11) exclusively from private stack!
    a.ldr_imm(10, 13, SP_CMD_TARGET);
    a.ldr_imm(11, 13, SP_CMD_VEL);

    // 6a. Hardware soft-stop bounds: -160 <= target <= +400.
    //     `biased = target.wrapping_add(160); if biased > 560 => rej_soft_stop` catches
    //     BOTH target < -160 (wraps >= 0x8000_0000 > 560) AND target > +400 (> 560)!
    const _: () = assert!(GR4_POS_MIN == -160 && GR4_POS_MAX == 400);
    const SPAN_PULSES: u32 = (GR4_POS_MAX - GR4_POS_MIN) as u32; // 560
    a.add_imm12(0, 10, (-GR4_POS_MIN) as u16); // r0 = target + 160
    a.mov32(1, SPAN_PULSES);
    a.cmp_reg(0, 1);
    a.b_cond(Cond::Hi, "rej_soft_stop");

    // 6b. Velocity bounds: 60 <= vel <= max_pps (2,500 warm; 1,500 cold when temp <= 50 deci-C).
    a.cmp_imm8(11, GR4_MIN_PPS as u8);
    a.b_cond(Cond::Lo, "rej_velocity");
    a.mov32(2, GR4_MAX_PPS_WARM);
    a.ldr_imm(0, 4, OFF_TEMP_DECI_C);
    a.mov32(1, GR4_COLD_TEMP_DECI_C as u32);
    a.cmp_reg(0, 1);
    a.b_cond(Cond::Gt, "vel_cap_ready");
    a.mov32(2, GR4_MAX_PPS_COLD);
    a.label("vel_cap_ready");
    a.cmp_reg(11, 2);
    a.b_cond(Cond::Hi, "rej_velocity");

    // 6c. Delta, direction (r3: -1, 0, +1), abs_delta (r2), and slew limit (<= 64 steps).
    //     Guard current `pos` in `[-160, +400]` first so `target - pos` is strictly in
    //     `[-560, +560]` and can never signed-overflow even on corrupted mailbox state.
    a.ldr_imm(1, 4, OFF_POS_STEPS);
    a.add_imm12(0, 1, (-GR4_POS_MIN) as u16);
    a.mov32(2, SPAN_PULSES);
    a.cmp_reg(0, 2);
    a.b_cond(Cond::Hi, "rej_soft_stop");
    a.sub_reg3(2, 10, 1); // r2 = delta = target - pos in [-560, +560]
    a.cmp_imm8(2, 0);
    a.b_cond(Cond::Eq, "ack_noop");
    a.mov32(3, 1); // dir = +1
    a.b_cond(Cond::Gt, "abs_ready");
    a.mov32(3, (-1i32) as u32); // dir = -1
    a.rsb_zero(2, 2); // r2 = -delta = |delta|
    a.label("abs_ready");
    a.cmp_imm8(2, GR4_MAX_SLEW_STEPS as u8);
    a.b_cond(Cond::Hi, "rej_slew");

    // 6d. Cooldown (>= 2 ms) and reversal settle (>= 5 ms when last_dir != 0 && dir != last_dir).
    //     Gate first-move bypass on `last_dir == 0` so a first move at `now_ms == 0` is enforced.
    a.ldr_imm(1, 4, OFF_LAST_DIR);
    a.cmp_imm8(1, 0);
    a.b_cond(Cond::Eq, "timing_ok");
    a.ldr_imm(0, 4, OFF_LAST_CMD_MS);
    a.sub_reg3(0, 9, 0); // dt = now_ms.wrapping_sub(last_cmd_ms)
    a.cmp_imm8(0, GR4_MIN_COOLDOWN_MS as u8);
    a.b_cond(Cond::Lo, "rej_cooldown");
    a.cmp_reg(1, 3);
    a.b_cond(Cond::Eq, "timing_ok");
    a.cmp_imm8(0, GR4_REVERSAL_SETTLE_MS as u8);
    a.b_cond(Cond::Lo, "rej_reversal");
    a.label("timing_ok");

    // 6e. Continuous leaky-bucket rolling coil duty (<= 2,000 ms, replenished at 1 ms / 5 ms
    //     = 200 ms/s = 2,000 ms / 10,000 ms, eliminating tumbling-window boundary bursts!).
    //     r2 holds `abs_delta` (1..=64); stash `dir_i32` (r3) and 5th-arg `alc_dir`
    //     (`0` when target > cur [dir_i32 == +1], `1` when target < cur [dir_i32 == -1]).
    a.str_imm(3, 13, SP_DIR_I32);
    a.mov32(0, 0);
    a.cmp_imm8(3, 1);
    a.b_cond(Cond::Eq, "alc_dir_ready");
    a.mov32(0, 1);
    a.label("alc_dir_ready");
    a.str_imm(0, 13, SP_ARG_DIR);

    // Pre-guard corrupted `win_coil_ms > 2,000` before leaky-bucket decay or addition.
    a.ldr_imm(0, 4, OFF_WIN_COIL_MS);
    a.mov32(1, GR4_MAX_COIL_MS_PER_WINDOW);
    a.cmp_reg(0, 1);
    a.b_cond(Cond::Hi, "rej_duty");

    // Compute `drive_ms = ceil(|delta| * 1000 / vel)` in r3 (preserving `abs_delta` in r2!).
    a.mov32(3, 1_000);
    a.mul_reg3(3, 2, 3);
    a.add_reg3(3, 3, 11);
    a.subs_imm8(3, 1);
    a.udiv(3, 3, 11); // r3 = drive_ms (1..=1067)

    // Leaky-bucket decay: `credit = (now_ms - win_start_ms) / 5`.
    a.ldr_imm(12, 4, OFF_WIN_START_MS);
    a.sub_reg3(1, 9, 12);
    a.mov32(12, GR4_DUTY_DECAY_DIV); // 5
    a.udiv(1, 1, 12); // r1 = credit_ms
    a.cmp_reg(1, 0);
    a.b_cond(Cond::Lo, "decay_partial");
    a.mov32(0, 0);
    a.b_uncond("decay_done");
    a.label("decay_partial");
    a.sub_reg3(0, 0, 1);
    a.label("decay_done");
    a.add_reg3(0, 0, 3); // new_win_coil_ms (<= 2000 + 1067, cannot overflow)
    a.mov32(1, GR4_MAX_COIL_MS_PER_WINDOW);
    a.cmp_reg(0, 1);
    a.b_cond(Cond::Hi, "rej_duty");
    a.str_imm(0, 13, SP_NEW_WIN_COIL);
    a.str_imm(3, 13, SP_DRIVE_MS);

    // 6f. Invoke stock 5-arg AAPCS `AfLensControl_MoveFocus(alc, owner_id, steps, pps, dir)`
    //     with 8-byte-aligned SP and commit state ONLY when return `r0 == 1`
    //     (literal `0x5360_E2E8` returns `1 = OK`, `0 = FAIL/BUSY/OWNER-MISMATCH`;
    //     only inner `LFC_SubmitCmd` `0x5395_26D4` returns `0 = OK, 1 = BUSY`).
    a.mov32(0, cfg.alc_ctx_va);
    a.cmp_imm8(0, 0);
    a.b_cond(Cond::Eq, "rej_lens_busy");
    a.mov32(1, cfg.alc_owner_id);
    // r2 = abs_delta (1..=64 u16), r3 = velocity_pps (60..=2500 u16), [sp+0] = dir (0|1).
    a.mov_reg(3, 11);
    a.mov32(12, cfg.lens_drive_addr);
    a.blx_reg(12);
    a.cmp_imm8(0, 1);
    a.b_cond(Cond::Ne, "rej_lens_busy");

    // Commit updated leaky-bucket duty window, position, direction, and callback counter.
    a.ldr_imm(0, 13, SP_NEW_WIN_COIL);
    a.str_imm(0, 4, OFF_WIN_COIL_MS);
    a.ldr_imm(1, 4, OFF_WIN_START_MS);
    a.sub_reg3(2, 9, 1);
    a.mov32(3, GR4_DUTY_DECAY_DIV);
    a.udiv(2, 2, 3);
    a.mul_reg3(2, 2, 3);
    a.add_reg3(1, 1, 2);
    a.str_imm(1, 4, OFF_WIN_START_MS);
    a.ldr_imm(2, 13, SP_DRIVE_MS);
    a.ldr_imm(1, 4, OFF_CUM_COIL_MS);
    a.add_reg3(1, 1, 2);
    a.str_imm(1, 4, OFF_CUM_COIL_MS);
    a.str_imm(2, 4, OFF_CMD_DRIVE_MS);
    a.str_imm(10, 4, OFF_POS_STEPS);
    a.ldr_imm(3, 13, SP_DIR_I32);
    a.str_imm(3, 4, OFF_LAST_DIR);
    a.str_imm(9, 4, OFF_LAST_CMD_MS);
    a.ldr_imm(1, 4, OFF_LENS_CB_COUNT);
    a.add_imm12(1, 1, 1);
    a.str_imm(1, 4, OFF_LENS_CB_COUNT);
    a.mov32(0, CaveStatus::Ok as u32);
    a.b_uncond("write_ack_and_ret");

    a.label("ack_noop");
    a.mov32(0, 0);
    a.str_imm(0, 4, OFF_CMD_DRIVE_MS);
    a.mov32(0, CaveStatus::Ok as u32);
    a.b_uncond("write_ack_and_ret");

    a.label("cand_done_ok");
    a.mov32(0, CaveStatus::Ok as u32);
    a.b_uncond("epilogue");

    // Guard rejection handlers (each zeros drive_ms & acks staged cmd_seq, zero actuator motion!).
    a.label("rej_soft_stop");
    a.mov32(0, CaveStatus::SoftStopRange as u32);
    a.b_uncond("write_rej_and_ret");

    a.label("rej_slew");
    a.mov32(0, CaveStatus::SlewLimit as u32);
    a.b_uncond("write_rej_and_ret");

    a.label("rej_velocity");
    a.mov32(0, CaveStatus::VelocityLimit as u32);
    a.b_uncond("write_rej_and_ret");

    a.label("rej_reversal");
    a.mov32(0, CaveStatus::ReversalSettle as u32);
    a.b_uncond("write_rej_and_ret");

    a.label("rej_cooldown");
    a.mov32(0, CaveStatus::CooldownLimit as u32);
    a.b_uncond("write_rej_and_ret");

    a.label("rej_duty");
    a.mov32(0, CaveStatus::DutyCycleLimit as u32);
    a.b_uncond("write_rej_and_ret");

    a.label("rej_bad_crc");
    a.mov32(0, CaveStatus::BadCmdCrc as u32);
    a.b_uncond("write_rej_and_ret");

    a.label("rej_lens_busy");
    a.mov32(0, CaveStatus::LensBusy as u32);
    a.b_uncond("write_rej_and_ret");

    // Emergency auto-revert handlers (thermal / battery / flash-write -> force Stock + ack).
    a.label("thermal_abort");
    a.mov32(0, CaveStatus::ThermalCutout as u32);
    a.b_uncond("force_stock_and_ack");

    a.label("battery_abort");
    a.mov32(0, CaveStatus::BatteryCutout as u32);
    a.b_uncond("force_stock_and_ack");

    a.label("flash_abort");
    a.ldr_imm(1, 4, OFF_CMD_SEQ);
    a.str_imm(1, 13, SP_CMD_SEQ);
    a.mov32(0, CaveStatus::FlashWriteAbort as u32);

    a.label("force_stock_and_ack");
    a.mov32(1, 0);
    a.str_imm(1, 4, OFF_ACTIVE_SLOT);

    a.label("write_rej_and_ret");
    a.mov32(1, 0);
    a.str_imm(1, 4, OFF_CMD_DRIVE_MS);

    a.label("write_ack_and_ret");
    a.str_imm(0, 4, OFF_CMD_STATUS);
    a.ldr_imm(1, 13, SP_CMD_SEQ);
    a.dmb_sy();
    a.str_imm(1, 4, OFF_CMD_ACK_SEQ);
    a.dmb_sy();
    a.b_uncond("epilogue");

    // Clean stock AF pass-through with exact caller r0..=r3.
    a.label("stock_passthrough");
    a.ldr_imm(0, 4, OFF_STOCK_TICKS);
    a.add_imm12(0, 0, 1);
    a.str_imm(0, 4, OFF_STOCK_TICKS);

    a.label("stock_passthrough_no_mb");
    a.mov_reg(0, 5);
    a.mov_reg(1, 6);
    a.mov_reg(2, 7);
    a.mov_reg(3, 8);
    a.mov32(12, cfg.stock_af_addr);
    a.blx_reg(12);

    a.label("epilogue");
    a.add_sp_imm4(SP_FRAME_WORDS);
    a.pop_w_r4_r11_pc();

    let code = a.finish();
    let byte_len = code.len();
    let end_va = cfg.cave_va.saturating_add(byte_len as u32);
    let halfword_aligned = (cfg.cave_va & 1) == 0;
    let in_cave_b =
        halfword_aligned && cfg.cave_va >= GR4_V121_CAVE_B_VA && end_va <= GR4_V121_CAVE_B_END;
    let in_cave_a = halfword_aligned
        && cfg.cave_va >= GR4_V121_CAVE_A_VA
        && end_va <= GR4_V121_CAVE_A_VA + GR4_V121_CAVE_A_MAX_BYTES;
    let in_hil_ext = halfword_aligned
        && cfg.cave_va >= GR4_V121_HIL_RO_EXT_VA
        && end_va <= GR4_V121_HIL_RO_EXT_VA + GR4_V121_HIL_RO_EXT_MAX_BYTES;
    let max_bytes = if in_hil_ext {
        GR4_V121_HIL_RO_EXT_MAX_BYTES as usize
    } else if in_cave_a {
        GR4_V121_CAVE_A_MAX_BYTES as usize
    } else {
        GR4_V121_CAVE_B_MAX_BYTES as usize
    };
    let within_ro = (in_cave_b || in_cave_a || in_hil_ext) && byte_len <= max_bytes;
    let disjoint_from_cave_a = in_cave_b || in_hil_ext;
    let disjoint_from_af_hooks = in_hil_ext;
    let mut h = Sha256::new();
    h.update(&code);

    StageBCaveArtifact {
        cave_va: cfg.cave_va,
        entry_thumb_va: cfg.cave_va | 1,
        code,
        byte_len,
        max_bytes,
        within_v121_ro_cave: within_ro,
        disjoint_from_cave_a,
        disjoint_from_af_hooks,
        sha256: hex::encode(h.finalize()),
    }
}

/// Emits a zero-table, zero-relocation Thumb-2 IEEE-802.3 CRC32 (`poly = 0xEDB8_8320`)
/// over `[base_reg + base_off .. base_reg + base_off + byte_len)`, returning CRC32 in `r0`.
/// Clobbers only `r0, r1, r2, r3, r10, r12` (preserves `r4..=r9, r11, sp`).
fn emit_inline_crc32(
    a: &mut Thumb2Asm,
    base_reg: u8,
    base_off: u16,
    byte_len: u32,
    tag: &'static str,
) {
    let (byte_lbl, bit_lbl, skip_lbl) = match tag {
        "trc" => ("crc_trc_byte", "crc_trc_bit", "crc_trc_skip"),
        _ => ("crc_cmd_byte", "crc_cmd_bit", "crc_cmd_skip"),
    };
    a.add_imm12(1, base_reg, base_off);
    a.mov32(10, byte_len);
    a.mov32(0, 0xFFFF_FFFF);
    a.mov32(12, 0xEDB8_8320);
    a.label(byte_lbl);
    a.ldrb_post1(2, 1);
    a.eor_reg3(0, 0, 2);
    a.mov32(3, 8);
    a.label(bit_lbl);
    a.lsrs_r0_1();
    a.b_cond(Cond::Lo, skip_lbl);
    a.eor_reg3(0, 0, 12);
    a.label(skip_lbl);
    a.subs_imm8(3, 1);
    a.b_cond(Cond::Ne, bit_lbl);
    a.subs_reg_imm1(10);
    a.b_cond(Cond::Ne, byte_lbl);
    a.mvn_reg(0, 0);
}

/// Builds clean-room synthetic Thumb-2 stubs for `stock_af_fn` and 5-arg AAPCS
/// `AfLensControl_MoveFocus(void* alc, uint32_t owner_id, uint16_t steps, uint16_t pps, uint32_t dir)`
/// used in hermetic Unicorn ARM32 Cortex-A7 verification (zero firmware bytes):
///
/// - `stock_af_stub` (`log_pa + 0x00`): records `(call_count++, last_r0, last_r3)` and returns `r0 ^ 0x5A00`.
/// - `move_focus_stub` (`log_pa + 0x20`): matches literal `0x5360_E2E8` — checks `r0 != 0`,
///   `[r0 + 0x14] == r1` (`owner_id`), `lfc = [r0 + 0x0C] != 0`, and busy byte `[lfc + 0xCC] == 0`
///   (returns `0` and bumps `busy_rejects` @ `log_pa + 0x38` on failure/busy/owner mismatch),
///   verifies 8-byte AAPCS SP alignment (`sp & 7 == 0`, returns `2` on misalignment), and records
///   `(+0x20 call_count++, +0x24 alc, +0x28 owner_id, +0x2C steps_u16, +0x30 pps_u16,
///   +0x34 dir_from_sp0)` returning `1` (`1 = OK, 0 = FAIL`).
pub fn build_synthetic_rtos_stubs(log_pa: u32) -> (Vec<u8>, Vec<u8>) {
    let mut stock = Thumb2Asm::new();
    stock.mov32(12, log_pa);
    stock.str_imm(0, 12, 4);
    stock.str_imm(3, 12, 8);
    stock.ldr_imm(2, 12, 0);
    stock.add_imm12(2, 2, 1);
    stock.str_imm(2, 12, 0);
    stock.mov32(1, 0x5A00);
    stock.eor_reg3(0, 0, 1);
    stock.bx_lr();

    let mut lens = Thumb2Asm::new();
    lens.cmp_imm8(0, 0);
    lens.b_cond(Cond::Eq, "alc_busy");
    lens.ldr_imm(12, 0, GR4_ALC_OWNER_ID_OFF);
    lens.cmp_reg(12, 1);
    lens.b_cond(Cond::Ne, "alc_busy");
    lens.ldr_imm(12, 0, GR4_ALC_LFC_PTR_OFF);
    lens.cmp_imm8(12, 0);
    lens.b_cond(Cond::Eq, "alc_busy");
    lens.ldr_imm(12, 12, GR4_LFC_BUSY_BYTE_OFF);
    lens.and_imm(12, 12, 0xFF);
    lens.cmp_imm8(12, 0);
    lens.b_cond(Cond::Ne, "alc_busy");
    lens.mov_reg(12, 13);
    lens.and_imm(12, 12, 7);
    lens.cmp_imm8(12, 0);
    lens.b_cond(Cond::Ne, "sp_misaligned");
    lens.mov32(12, log_pa + 0x20);
    lens.str_imm(0, 12, 0x04); // r0 = alc
    lens.str_imm(1, 12, 0x08); // r1 = owner_id
    lens.str_imm(2, 12, 0x0C); // r2 = steps (u16)
    lens.str_imm(3, 12, 0x10); // r3 = pps (u16)
    lens.ldr_imm(1, 13, 0); // 5th arg `dir` @ [sp + 0]
    lens.str_imm(1, 12, 0x14); // dir (0 = fwd, 1 = rev)
    lens.ldr_imm(2, 12, 0x00);
    lens.add_imm12(2, 2, 1);
    lens.str_imm(2, 12, 0x00); // call_count++
    lens.mov32(0, 1);
    lens.bx_lr();
    lens.label("alc_busy");
    lens.mov32(12, log_pa + 0x20);
    lens.ldr_imm(1, 12, 0x18);
    lens.add_imm12(1, 1, 1);
    lens.str_imm(1, 12, 0x18); // busy_rejects++
    lens.mov32(0, 0);
    lens.bx_lr();
    lens.label("sp_misaligned");
    lens.mov32(0, 2);
    lens.bx_lr();

    (stock.finish(), lens.finish())
}

// ---- Minimal verified ARMv7-A Thumb-2 encoder (ARM DDI 0406C.d) ----

#[repr(u8)]
#[derive(Clone, Copy)]
enum Cond {
    Eq = 0x0,
    Ne = 0x1,
    Lo = 0x3, // CC/LO unsigned <
    Hi = 0x8, // unsigned >
    Ls = 0x9, // unsigned <=
    Ge = 0xA, // signed >=
    Gt = 0xC, // signed >
}

enum Fixup {
    CondBranch {
        off: usize,
        cond: Cond,
        label: &'static str,
    },
    UncondBranch {
        off: usize,
        label: &'static str,
    },
}

struct Thumb2Asm {
    buf: Vec<u8>,
    labels: Vec<(&'static str, usize)>,
    fixups: Vec<Fixup>,
}

impl Thumb2Asm {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(512),
            labels: Vec::new(),
            fixups: Vec::new(),
        }
    }

    fn emit16(&mut self, hw: u16) {
        self.buf.extend_from_slice(&hw.to_le_bytes());
    }

    fn emit32(&mut self, hw1: u16, hw2: u16) {
        self.emit16(hw1);
        self.emit16(hw2);
    }

    fn label(&mut self, name: &'static str) {
        self.labels.push((name, self.buf.len()));
    }

    /// `PUSH.W {r4-r11, lr}` (T2: `0xE92D`, mask `0x4FF0`).
    fn push_w_r4_r11_lr(&mut self) {
        self.emit32(0xE92D, 0x4FF0);
    }

    /// `POP.W {r4-r11, pc}` (T2: `0xE8BD`, mask `0x8FF0`).
    fn pop_w_r4_r11_pc(&mut self) {
        self.emit32(0xE8BD, 0x8FF0);
    }

    /// `SUB sp, sp, #(words * 4)` (16-bit T1: `0xB080 | imm7`).
    fn sub_sp_imm4(&mut self, words: u8) {
        self.emit16(0xB080 | u16::from(words & 0x7F));
    }

    /// `ADD sp, sp, #(words * 4)` (16-bit T2: `0xB000 | imm7`).
    fn add_sp_imm4(&mut self, words: u8) {
        self.emit16(0xB000 | u16::from(words & 0x7F));
    }

    /// `MOV Rd, Rm` (16-bit T1: `0x4600 | D<<7 | Rm<<3 | Rd[2:0]`).
    fn mov_reg(&mut self, rd: u8, rm: u8) {
        let d = u16::from((rd >> 3) & 1);
        self.emit16(0x4600 | (d << 7) | (u16::from(rm & 0xF) << 3) | u16::from(rd & 7));
    }

    /// `MOVW Rd, #imm16` (T3) + optional `MOVT Rd, #hi16` (T1).
    fn mov32(&mut self, rd: u8, val: u32) {
        let lo = (val & 0xFFFF) as u16;
        let hi = (val >> 16) as u16;
        self.movw(rd, lo);
        if hi != 0 {
            self.movt(rd, hi);
        }
    }

    fn movw(&mut self, rd: u8, imm16: u16) {
        let imm4 = (imm16 >> 12) & 0xF;
        let i = (imm16 >> 11) & 1;
        let imm3 = (imm16 >> 8) & 0x7;
        let imm8 = imm16 & 0xFF;
        let hw1 = 0xF240 | (i << 10) | imm4;
        let hw2 = (imm3 << 12) | (u16::from(rd & 0xF) << 8) | imm8;
        self.emit32(hw1, hw2);
    }

    fn movt(&mut self, rd: u8, imm16: u16) {
        let imm4 = (imm16 >> 12) & 0xF;
        let i = (imm16 >> 11) & 1;
        let imm3 = (imm16 >> 8) & 0x7;
        let imm8 = imm16 & 0xFF;
        let hw1 = 0xF2C0 | (i << 10) | imm4;
        let hw2 = (imm3 << 12) | (u16::from(rd & 0xF) << 8) | imm8;
        self.emit32(hw1, hw2);
    }

    /// `LDR.W Rt, [Rn, #imm12]` (T3: `0xF8D0 | Rn`, `Rt<<12 | imm12`).
    fn ldr_imm(&mut self, rt: u8, rn: u8, byte_off: usize) {
        debug_assert!(byte_off <= 0xFFF);
        self.emit32(
            0xF8D0 | u16::from(rn & 0xF),
            (u16::from(rt & 0xF) << 12) | (byte_off as u16),
        );
    }

    /// `STR.W Rt, [Rn, #imm12]` (T3: `0xF8C0 | Rn`, `Rt<<12 | imm12`).
    fn str_imm(&mut self, rt: u8, rn: u8, byte_off: usize) {
        debug_assert!(byte_off <= 0xFFF);
        self.emit32(
            0xF8C0 | u16::from(rn & 0xF),
            (u16::from(rt & 0xF) << 12) | (byte_off as u16),
        );
    }

    /// `LDR.W Rt, [Rn], #4` (T4 post-indexed: `0xF850 | Rn`, `Rt<<12 | 0x0B04`).
    fn ldr_post4(&mut self, rt: u8, rn: u8) {
        self.emit32(
            0xF850 | u16::from(rn & 0xF),
            (u16::from(rt & 0xF) << 12) | 0x0B04,
        );
    }

    /// `LDRB.W Rt, [Rn], #1` (T3 post-indexed: `0xF810 | Rn`, `Rt<<12 | 0x0B01`).
    fn ldrb_post1(&mut self, rt: u8, rn: u8) {
        self.emit32(
            0xF810 | u16::from(rn & 0xF),
            (u16::from(rt & 0xF) << 12) | 0x0B01,
        );
    }

    /// `LSRS r0, r0, #1` (16-bit T1: `0x0840`, shifts bit 0 into APSR.C).
    fn lsrs_r0_1(&mut self) {
        self.emit16(0x0840);
    }

    /// `SUBS.W Rd, Rd, #1` (T2: `0xF1B0 | Rd`, `Rd<<8 | 1`, valid for high regs r8..r12).
    fn subs_reg_imm1(&mut self, rd: u8) {
        self.emit32(0xF1B0 | u16::from(rd & 0xF), (u16::from(rd & 0xF) << 8) | 1);
    }

    /// `MVN.W Rd, Rm` (T2: `0xEA6F`, `Rd<<8 | Rm`).
    fn mvn_reg(&mut self, rd: u8, rm: u8) {
        self.emit32(0xEA6F, (u16::from(rd & 0xF) << 8) | u16::from(rm & 0xF));
    }

    /// `STR.W Rt, [Rn], #4` (T4 post-indexed: `0xF840 | Rn`, `Rt<<12 | 0x0B04`).
    fn str_post4(&mut self, rt: u8, rn: u8) {
        self.emit32(
            0xF840 | u16::from(rn & 0xF),
            (u16::from(rt & 0xF) << 12) | 0x0B04,
        );
    }

    /// `ADDW Rd, Rn, #imm12` (T4: `0xF200 | i<<10 | Rn`, `imm3<<12 | Rd<<8 | imm8`).
    fn add_imm12(&mut self, rd: u8, rn: u8, imm12: u16) {
        debug_assert!(imm12 <= 0xFFF);
        let i = (imm12 >> 11) & 1;
        let imm3 = (imm12 >> 8) & 0x7;
        let imm8 = imm12 & 0xFF;
        self.emit32(
            0xF200 | (i << 10) | u16::from(rn & 0xF),
            (imm3 << 12) | (u16::from(rd & 0xF) << 8) | imm8,
        );
    }

    /// `ADD.W Rd, Rn, Rm` (T3: `0xEB00 | Rn`, `Rd<<8 | Rm`).
    fn add_reg3(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit32(
            0xEB00 | u16::from(rn & 0xF),
            (u16::from(rd & 0xF) << 8) | u16::from(rm & 0xF),
        );
    }

    /// `SUB.W Rd, Rn, Rm` (T2: `0xEBA0 | Rn`, `Rd<<8 | Rm`).
    fn sub_reg3(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit32(
            0xEBA0 | u16::from(rn & 0xF),
            (u16::from(rd & 0xF) << 8) | u16::from(rm & 0xF),
        );
    }

    /// `EOR.W Rd, Rn, Rm` (T2: `0xEA80 | Rn`, `Rd<<8 | Rm`).
    fn eor_reg3(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit32(
            0xEA80 | u16::from(rn & 0xF),
            (u16::from(rd & 0xF) << 8) | u16::from(rm & 0xF),
        );
    }

    /// `ORR.W Rd, Rn, Rm` (T2, ARM DDI 0406C.d A8.8.123: `0xEA40 | Rn`, `Rd<<8 | Rm`).
    fn orr_reg3(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit32(
            0xEA40 | u16::from(rn & 0xF),
            (u16::from(rd & 0xF) << 8) | u16::from(rm & 0xF),
        );
    }

    /// `UXTH.W Rd, Rm` (T2, ARM DDI 0406C.d A8.8.274: `0xFA1F`, `0xF080 | Rd<<8 | Rm`).
    fn uxth_reg(&mut self, rd: u8, rm: u8) {
        self.emit32(
            0xFA1F,
            0xF080 | (u16::from(rd & 0xF) << 8) | u16::from(rm & 0xF),
        );
    }

    /// `SUBS.W Rd, Rd, #imm8` (T2: `0xF1B0 | Rd`, `Rd<<8 | imm8`).
    fn subs_imm8(&mut self, rd: u8, imm8: u8) {
        self.emit32(
            0xF1B0 | u16::from(rd & 0xF),
            (u16::from(rd & 0xF) << 8) | u16::from(imm8),
        );
    }

    /// `RSB.W Rd, Rn, #0` (T2: `0xF1C0 | Rn`, `Rd<<8 | 0`).
    fn rsb_zero(&mut self, rd: u8, rn: u8) {
        self.emit32(0xF1C0 | u16::from(rn & 0xF), u16::from(rd & 0xF) << 8);
    }

    /// `AND.W Rd, Rn, #imm8` (T1: `0xF000 | Rn`, `Rd<<8 | imm8`).
    fn and_imm(&mut self, rd: u8, rn: u8, imm8: u8) {
        self.emit32(
            0xF000 | u16::from(rn & 0xF),
            (u16::from(rd & 0xF) << 8) | u16::from(imm8),
        );
    }

    /// `LSL.W Rd, Rm, #imm5` (T2: `0xEA4F`, `imm3<<12 | Rd<<8 | imm2<<6 | Rm`).
    fn lsl_imm(&mut self, rd: u8, rm: u8, imm5: u8) {
        let imm3 = u16::from((imm5 >> 2) & 7);
        let imm2 = u16::from(imm5 & 3);
        self.emit32(
            0xEA4F,
            (imm3 << 12) | (u16::from(rd & 0xF) << 8) | (imm2 << 6) | u16::from(rm & 0xF),
        );
    }

    /// `MUL.W Rd, Rn, Rm` (T2: `0xFB00 | Rn`, `0xF000 | Rd<<8 | Rm`).
    fn mul_reg3(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit32(
            0xFB00 | u16::from(rn & 0xF),
            0xF000 | (u16::from(rd & 0xF) << 8) | u16::from(rm & 0xF),
        );
    }

    /// `UDIV Rd, Rn, Rm` (T1, ARMv7-A Cortex-A7 idiv: `0xFBB0 | Rn`, `0xF0F0 | Rd<<8 | Rm`).
    fn udiv(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit32(
            0xFBB0 | u16::from(rn & 0xF),
            0xF0F0 | (u16::from(rd & 0xF) << 8) | u16::from(rm & 0xF),
        );
    }

    /// `CMP Rn, Rm` (16-bit T1/T2).
    fn cmp_reg(&mut self, rn: u8, rm: u8) {
        if rn < 8 && rm < 8 {
            self.emit16(0x4280 | (u16::from(rm) << 3) | u16::from(rn));
        } else {
            let n = u16::from((rn >> 3) & 1);
            self.emit16(0x4500 | (n << 7) | (u16::from(rm & 0xF) << 3) | u16::from(rn & 7));
        }
    }

    /// `CMP.W Rn, #imm8` (T2: `0xF1B0 | Rn`, `0x0F00 | imm8`).
    fn cmp_imm8(&mut self, rn: u8, imm8: u8) {
        self.emit32(0xF1B0 | u16::from(rn & 0xF), 0x0F00 | u16::from(imm8));
    }

    /// `DMB SY` (T1: `0xF3BF, 0x8F5F`).
    fn dmb_sy(&mut self) {
        self.emit32(0xF3BF, 0x8F5F);
    }

    /// `BLX Rm` (16-bit T1: `0x4780 | Rm<<3`).
    fn blx_reg(&mut self, rm: u8) {
        self.emit16(0x4780 | (u16::from(rm & 0xF) << 3));
    }

    /// `BX lr` (16-bit T1: `0x4770`).
    fn bx_lr(&mut self) {
        self.emit16(0x4770);
    }

    /// `B<cond>.W label` (32-bit T3 conditional branch, +/- 1 MiB range).
    fn b_cond(&mut self, cond: Cond, label: &'static str) {
        let off = self.buf.len();
        self.emit32(0xF000, 0x8000);
        self.fixups.push(Fixup::CondBranch { off, cond, label });
    }

    /// `B.W label` (32-bit T4 unconditional branch, +/- 16 MiB range).
    fn b_uncond(&mut self, label: &'static str) {
        let off = self.buf.len();
        self.emit32(0xF000, 0x9000);
        self.fixups.push(Fixup::UncondBranch { off, label });
    }

    fn finish(mut self) -> Vec<u8> {
        for fx in &self.fixups {
            match *fx {
                Fixup::CondBranch { off, cond, label } => {
                    let target = self.resolve(label);
                    // Thumb PC = instr_addr + 4; T3: offset = SignExtend(S:J2:J1:imm6:imm11:'0', 32).
                    let rel = (target as isize) - ((off + 4) as isize);
                    let s = u16::from(rel < 0);
                    let u = (rel >> 1) as u32;
                    let imm11 = (u & 0x7FF) as u16;
                    let imm6 = ((u >> 11) & 0x3F) as u16;
                    let j1 = ((u >> 17) & 1) as u16;
                    let j2 = ((u >> 18) & 1) as u16;
                    let hw1 = 0xF000 | (s << 10) | (u16::from(cond as u8) << 6) | imm6;
                    let hw2 = 0x8000 | (j1 << 13) | (j2 << 11) | imm11;
                    self.buf[off..off + 2].copy_from_slice(&hw1.to_le_bytes());
                    self.buf[off + 2..off + 4].copy_from_slice(&hw2.to_le_bytes());
                }
                Fixup::UncondBranch { off, label } => {
                    let target = self.resolve(label);
                    // T4: I1 = NOT(J1 EOR S); I2 = NOT(J2 EOR S);
                    //     offset = SignExtend(S:I1:I2:imm10:imm11:'0', 32).
                    let rel = (target as isize) - ((off + 4) as isize);
                    let s = u16::from(rel < 0);
                    let u = (rel >> 1) as u32;
                    let imm11 = (u & 0x7FF) as u16;
                    let imm10 = ((u >> 11) & 0x3FF) as u16;
                    let i2 = ((u >> 21) & 1) as u16;
                    let i1 = ((u >> 22) & 1) as u16;
                    let j1 = (!i1 & 1) ^ s;
                    let j2 = (!i2 & 1) ^ s;
                    let hw1 = 0xF000 | (s << 10) | imm10;
                    let hw2 = 0x9000 | (j1 << 13) | (j2 << 11) | imm11;
                    self.buf[off..off + 2].copy_from_slice(&hw1.to_le_bytes());
                    self.buf[off + 2..off + 4].copy_from_slice(&hw2.to_le_bytes());
                }
            }
        }
        self.buf
    }

    fn resolve(&self, name: &'static str) -> usize {
        for &(n, pos) in &self.labels {
            if n == name {
                return pos;
            }
        }
        unreachable!("all internal Thumb2Asm labels are static constants")
    }
}
