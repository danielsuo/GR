/*
 * Linker script for gr4_batt_cave.S (Ricoh GR IV v1.21 Eco-Instant battery cave).
 *
 * Primary placement: GR4_BATT_RO_EXT @ 0x54450000..0x54450800 (2,048 B,
 * AP=6 RO, XN=0), inside the 0x54450000..0x54460000 battery RO-extension
 * window, disjoint from boot_gate (0x5440f000..0x54410000), AF
 * (0x54410000..0x54440000), and Instant UI (0x54440000..0x54450000).
 *
 * Override via --defsym=CAVE_BASE=0x53001c00 only for a standalone battery-only
 * fixed-size build (not concurrent with AF CAVE_B).
 */
ENTRY(bt_read_flags)

PROVIDE(CAVE_BASE   = 0x54450000);
PROVIDE(ui_state_va = 0x58fe2000);

PROVIDE(stock_get_app_models        = 0x53240cac);
PROVIDE(stock_get_screen_model      = 0x53241060);
PROVIDE(stock_asm_get_monps_ms      = 0x53260ae8);
PROVIDE(stock_asm_exit_monps        = 0x53260bc4);
PROVIDE(stock_asm_has_imu_moved     = 0x53260ccc);
PROVIDE(stock_asm_start_timer       = 0x53260d7c);
PROVIDE(stock_app_timer_start       = 0x53261a4c);
PROVIDE(stock_calc_autobright_nt    = 0x5326a7c4);
PROVIDE(stock_screen_power_off      = 0x5326b7d4);
PROVIDE(stock_ud_get_sleep_sec      = 0x5329f788);
PROVIDE(stock_wl_init               = 0x535f96b0);
PROVIDE(stock_wl_set_power          = 0x535f9800);
PROVIDE(stock_get_sys_data_mgr      = 0x53750a58);
PROVIDE(stock_get_level_roll        = 0x5377be84);
PROVIDE(stock_get_level_pitch       = 0x5377bec8);
PROVIDE(stock_printf_ret0           = 0x53914ffc);
PROVIDE(stock_printf_cont           = 0x53915028);
PROVIDE(stock_screen_set_brightness = 0x5392371c);
PROVIDE(stock_idle_loop             = 0x53ad3c74);

SECTIONS {
  . = CAVE_BASE;
  .text : ALIGN(4) {
    KEEP(*(.text.bt_t1))
    KEEP(*(.text.bt_t2))
    *(.text)
  }
  .rw_forbidden : {
    *(.data .data.* .bss .bss.* .rodata .rodata.* .got .got.* .plt .plt.* .init_array* .fini_array*)
  }
  ASSERT(SIZEOF(.rw_forbidden) == 0, "Forbidden RW/rodata/GOT/PLT bytes emitted!")
  ASSERT(SIZEOF(.text) <= 0x800, "Cave exceeds 2048 B GR4_BATT_RO_EXT budget!")
  .symtab 0 : { *(.symtab) }
  .strtab 0 : { *(.strtab) }
  .shstrtab 0 : { *(.shstrtab) }
  /DISCARD/ : {
    *(.ARM.attributes .ARM.exidx* .comment .note* .eh_frame*)
  }
}
