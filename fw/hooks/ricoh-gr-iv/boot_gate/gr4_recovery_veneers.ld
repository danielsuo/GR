/*
 * Linker script for gr4_recovery_veneers.S (Ricoh GR IV v1.21 in-stock-span
 * mode-6/Stage-0 recovery veneer cave, v1.21-gr4.2).
 *
 * Placement: 0x53003db0..0x53004000 (592 B budget inside stock RTOS
 * [0x53000000, 0x5440ce00), strictly below L1 MMU table 0x53004000 and
 * strictly above AF CAVE_A 0x53002200..0x53003db0).
 */
ENTRY(rv_ui_goodbye_entry)

PROVIDE(VENEER_BASE = 0x53003db0);

/* Armed tail shims (0x54440000..0x54460400, fetched ONLY when flags armed) */
PROVIDE(shim_ui_goodbye_entry       = 0x5444019c);
PROVIDE(shim_ui_view_anim_dur       = 0x544401ec);
PROVIDE(shim_ui_slv_start           = 0x54440208);
PROVIDE(shim_ui_delay_10ms          = 0x544402fc);
PROVIDE(shim_ui_dpad_timer          = 0x54440314);
PROVIDE(shim_ui_repeat_init         = 0x5444032c);
PROVIDE(shim_ui_touch_cmp           = 0x54440350);
PROVIDE(shim_ui_touch_timer         = 0x5444036c);

PROVIDE(shim_bt_exit_monps_guard    = 0x54450078);
PROVIDE(shim_bt_imu_moved           = 0x5445009c);
PROVIDE(shim_bt_imu_anchor          = 0x544500a4);
PROVIDE(shim_bt_get_monps_ms        = 0x54450168);
PROVIDE(shim_bt_get_sleep_sec       = 0x544501ac);
PROVIDE(shim_bt_set_lcd_brightness  = 0x544501f4);
PROVIDE(shim_bt_autobright_scale    = 0x5445023c);
PROVIDE(shim_bt_autobright_timer    = 0x54450270);
PROVIDE(shim_bt_lpm_tick_and_demote = 0x5445029c);

PROVIDE(shim_wf_can_enter_sleep     = 0x54460170);
PROVIDE(shim_wf_is_apo_allowed      = 0x544601a4);
PROVIDE(shim_wf_can_enter_apo       = 0x5446024c);

/* Stock RTOS targets/continuations (all inside [0x53000000, 0x5440ce00)) */
PROVIDE(stock_ui_goodbye_cont       = 0x531bb22c);
PROVIDE(stock_asm_can_enter_sleep   = 0x532606e0);
PROVIDE(stock_asm_is_apo_allowed    = 0x532607a0);
PROVIDE(stock_asm_can_enter_apo     = 0x53260818);
PROVIDE(stock_asm_get_monps_ms      = 0x53260ae8);
PROVIDE(stock_asm_exit_monps        = 0x53260bc4);
PROVIDE(stock_asm_has_imu_moved     = 0x53260ccc);
PROVIDE(stock_asm_start_timer       = 0x53260d7c);
PROVIDE(stock_app_timer_start       = 0x53261a4c);
PROVIDE(stock_calc_autobright_nt    = 0x5326a7c4);
PROVIDE(stock_ui_repeat_cont_off    = 0x53273e0c);
PROVIDE(stock_ui_touch_cmp_cont     = 0x532770ac);
PROVIDE(stock_ud_get_sleep_sec      = 0x5329f788);
PROVIDE(stock_ui_view_anim_cont     = 0x535acd90);
PROVIDE(stock_task_delay            = 0x5390a920);
PROVIDE(stock_screen_set_brightness = 0x5392371c);

SECTIONS {
  . = VENEER_BASE;
  .text : ALIGN(4) {
    KEEP(*(.text.gr4_recovery_veneers))
    *(.text)
  }
  .rw_forbidden : {
    *(.data .data.* .bss .bss.* .rodata .rodata.* .got .got.* .plt .plt.* .init_array* .fini_array*)
  }
  ASSERT(SIZEOF(.rw_forbidden) == 0, "Forbidden RW/rodata/GOT/PLT bytes emitted!")
  ASSERT(. <= 0x53004000, "Recovery veneers overlap L1 MMU table at 0x53004000!")
  .symtab 0 : { *(.symtab) }
  .strtab 0 : { *(.strtab) }
  .shstrtab 0 : { *(.shstrtab) }
  /DISCARD/ : {
    *(.ARM.attributes .ARM.exidx* .comment .note* .eh_frame*)
  }
}
