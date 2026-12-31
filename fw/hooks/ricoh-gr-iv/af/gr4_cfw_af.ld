/* Deterministic Ricoh GR IV v1.21 (KB636) AP=6 RO (XN=0) linker script for the
 * unified `v1.21-gr4.1` AF post-image extension (`AF_RO_EXT`):
 *
 *   HOOKS_RO_EXT   : 0x54410000..0x54412000 (  8,192 B: 32-slot tramp + hooks + MLP + mem)
 *   PYRAMID_RO_EXT : 0x54412000..0x54416000 ( 16,384 B: linked via gr4_cfw_af_pyramid.ld)
 *   HIL_RO_EXT     : 0x54416000..0x54417000 (  4,096 B: reserved optional stage_b_cave)
 *   AF_CDAF_RO_EXT : 0x54417000..0x5441A000 ( 12,288 B: P01-P23 handlers + cdaf_q16 + pivots)
 *   TRACKER_RO_EXT : 0x5441A000..0x5443E000 (147,456 B: SubjectTracker no_std soft-float)
 *   AF_RO_GUARD    : 0x5443E000..0x54440000 (  8,192 B: zero-fill + tail CRC-32)
 *
 * Strictly disjoint from:
 *   CFW_HDR_FW1    : 0x5440F000..0x54410000
 *   UI_RO_EXT_RSV  : 0x54440000..0x54450000
 *   BATT_RO_EXT_RSV: 0x54450000..0x54460000
 *   FW1_UI_BATT_RW : 0x58FE2000..0x58FE4000
 *   LINUX_IPC_RSV  : 0x50AC1000..0x50AC2000
 *   NAMED_POOLS    : 0x59000000..0x80000000 (incl. IMAGE1 0x5D8A0000..0x80000000)
 */
ENTRY(gr4_af_tramp_p01)

EXTERN(
  gr4_af_tramp_p01 gr4_af_tramp_p23
  gr4_cfw_gate_enter gr4_cfw_read_cntpct
  gr4_cfw_phase_conf_mlp_scalar gr4_cfw_phase_conf_eval
  gr4_cfw_tracker_panic_longjmp gr4_cfw_p19_entry gr4_cfw_pyr_pivot_call
  gr4_h9_poll_abort gr4_h8_retarget_or_drive
  gr4_trk_init gr4_trk_select_tap gr4_trk_step gr4_trk_step_gyro
)

MEMORY {
  HOOKS_RO_EXT   (rx) : ORIGIN = 0x54410000, LENGTH = 0x00002000 /*   8,192 B */
  AF_CDAF_RO_EXT (rx) : ORIGIN = 0x54417000, LENGTH = 0x00003000 /*  12,288 B */
  TRACKER_RO_EXT (rx) : ORIGIN = 0x5441a000, LENGTH = 0x00024000 /* 147,456 B */
  RW_CHK         (rw) : ORIGIN = 0x58000000, LENGTH = 0x00001000 /* must be 0 B */
}

/* Shared RW state symbols (all strictly outside 0x59000000..0x80000000). */
g_gr4_cfw_killsw = 0x550584f4;
g_gr4_af_state   = 0x58fe0000;
g_gr4_hook_state = 0x58fe0080;
g_gr4_af_stage   = 0x58fe1000;
g_gr4_trk_pivot  = 0x58f58000;
g_gr4_pyr_pivot  = 0x58ed0000;
g_gr4_core3_ipc  = 0x50ac0000;

SECTIONS {
  .hooks_ro 0x54410000 : ALIGN(32) {
    KEEP(*(.af_tramp))
    ASSERT(. == 0x54410400, "32-slot trampoline table must be exactly 1,024 B");
    *gr4_cfw_af_tramp.o(.text.af_mem)
    *gr4_v121_hooks.o(.text .text.*)
    *gr4_cfw_af_mlp.o(.text .text.*)
    *gr_af_cdaf.o(.text.af_frontier_seqlock .text.*decode_vision_seqlock*)
  } > HOOKS_RO_EXT

  .hooks_rodata : ALIGN(4) {
    *gr4_v121_hooks.o(.rodata .rodata.*)
    *gr4_cfw_af_mlp.o(.rodata .rodata.*)
  } > HOOKS_RO_EXT

  .af_cdaf_ro 0x54417000 : ALIGN(4) {
    *gr4_cfw_af_tramp.o(.text.af_pivot)
    *gr4_cfw_af_handlers.o(.text .text.*)
    *gr_af_cdaf.o(.text .text.*)
  } > AF_CDAF_RO_EXT

  .af_cdaf_rodata : ALIGN(4) {
    *gr4_cfw_af_handlers.o(.rodata .rodata.*)
    *gr_af_cdaf.o(.rodata .rodata.*)
  } > AF_CDAF_RO_EXT

  .tracker_ro 0x5441a000 : ALIGN(4) {
    KEEP(*(.af_tramp_chk))
    *(.tracker_text .tracker_text.*)
    *(.text .text.*)
  } > TRACKER_RO_EXT

  .tracker_rodata : ALIGN(4) {
    *(.rodata .rodata.*)
  } > TRACKER_RO_EXT

  .rw_forbidden 0x58000000 (NOLOAD) : ALIGN(4) {
    *(.data .data.*)
    *(.bss .bss.* COMMON)
    *(.got .got.* .plt .plt.*)
    *(.init_array .init_array.* .fini_array .fini_array.*)
  } > RW_CHK

  /DISCARD/ : {
    *(.ARM.exidx .ARM.exidx.* .ARM.extab .ARM.extab.*)
    *(.ARM.attributes)
    *(.comment)
    *(.note .note.*)
    *(.debug_*)
    *(.eh_frame .eh_frame.*)
    *(.llvmbc .llvmcmd)
  }
  .symtab   0 : { *(.symtab) }
  .strtab   0 : { *(.strtab) }
  .shstrtab 0 : { *(.shstrtab) }
}

ASSERT(ADDR(.hooks_ro) == 0x54410000, "HOOKS_RO_EXT origin drift");
ASSERT(ADDR(.hooks_rodata) + SIZEOF(.hooks_rodata) <= 0x54412000,
       "HOOKS_RO_EXT exceeds 8,192 B");
ASSERT(ADDR(.af_cdaf_ro) == 0x54417000, "AF_CDAF_RO_EXT origin drift");
ASSERT(ADDR(.af_cdaf_rodata) + SIZEOF(.af_cdaf_rodata) <= 0x5441a000,
       "AF_CDAF_RO_EXT exceeds 12,288 B");
ASSERT(ADDR(.tracker_ro) == 0x5441a000, "TRACKER_RO_EXT origin drift");
ASSERT(ADDR(.tracker_rodata) + SIZEOF(.tracker_rodata) <= 0x5443e000,
       "TRACKER_RO_EXT collides with AF_RO_GUARD");
ASSERT(SIZEOF(.rw_forbidden) == 0,
       "writable RW section forbidden in AP=6 RO AF_RO_EXT");

/* D8: forbid ALL RW state symbols inside 0x59000000..0x80000000 (incl. IMAGE1). */
ASSERT(g_gr4_hook_state == 0x58fe0080,
       "g_gr4_hook_state must stay pinned at 0x58fe0080");
ASSERT(g_gr4_hook_state < 0x59000000 || g_gr4_hook_state >= 0x80000000,
       "g_gr4_hook_state inside forbidden 0x59000000..0x80000000");
ASSERT(g_gr4_af_state < 0x59000000 && g_gr4_af_stage < 0x59000000,
       "AF_STATE_4K/AF_STAGE_4K inside forbidden 0x59000000..0x80000000");
ASSERT(g_gr4_af_stage + 0x1000 <= 0x58fe2000,
       "AF_STAGE_4K overlaps FW1_UI_BATT_RW 0x58fe2000..0x58fe4000");
ASSERT(g_gr4_trk_pivot + 0x18000 <= 0x59000000,
       "TRK_PIVOT_STK inside forbidden 0x59000000..0x80000000");
ASSERT(g_gr4_pyr_pivot + 0x18000 <= g_gr4_trk_pivot,
       "PYR_PIVOT_STK overlaps TRK_PIVOT_STK");
ASSERT(g_gr4_core3_ipc + 0x1000 <= 0x50ac1000,
       "IPC_H11 overlaps reserved 0x50ac1000..0x50ac2000");
ASSERT(!DEFINED(g_zaf_conf_cfg) ||
       (g_zaf_conf_cfg < 0x59000000 || g_zaf_conf_cfg >= 0x80000000),
       "g_zaf_conf_cfg inside forbidden 0x59000000..0x80000000");
ASSERT(!DEFINED(g_zaf_conf_tel) ||
       (g_zaf_conf_tel < 0x59000000 || g_zaf_conf_tel >= 0x80000000),
       "g_zaf_conf_tel inside forbidden 0x59000000..0x80000000");
