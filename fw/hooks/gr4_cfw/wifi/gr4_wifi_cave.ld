/*
 * Linker script for gr4_wifi_cave.S (Ricoh GR IV v1.21 Pillar-4 Wi-Fi cave).
 *
 * Placement: WIFI_RO_EXT @ 0x54460000..0x54462000 (8,192 B, AP=6 RO, XN=0),
 * disjoint from boot_gate (0x5440f000..0x54410000), AF (0x54410000..0x54440000),
 * Instant UI (0x54440000..0x54450000), and Battery (0x54450000..0x54460000).
 */
ENTRY(wf_read_t1_flags)

PROVIDE(CAVE_BASE = 0x54460000);

PROVIDE(stock_asm_can_enter_sleep = 0x532606e0);
PROVIDE(stock_asm_is_apo_allowed  = 0x532607a0);
PROVIDE(stock_asm_can_enter_apo   = 0x53260818);
PROVIDE(stock_get_sys_data_mgr    = 0x53750a58);
PROVIDE(stock_get_wlan_state      = 0x5377c4f4);
PROVIDE(stock_evflag_wait         = 0x53903d38);
PROVIDE(stock_get_tick            = 0x53909b08);

SECTIONS {
  . = CAVE_BASE;
  .text : ALIGN(4) {
    KEEP(*(.text.wf_t1))
    KEEP(*(.text.wf_t2))
    *(.text)
  }
  .rw_forbidden : {
    *(.data .data.* .bss .bss.* .rodata .rodata.* .got .got.* .plt .plt.* .init_array* .fini_array*)
  }
  ASSERT(SIZEOF(.rw_forbidden) == 0, "Forbidden RW/rodata/GOT/PLT bytes emitted!")
  ASSERT(SIZEOF(.text) <= 0x2000, "Cave exceeds 8192 B WIFI_RO_EXT budget!")
  .symtab 0 : { *(.symtab) }
  .strtab 0 : { *(.strtab) }
  .shstrtab 0 : { *(.shstrtab) }
  /DISCARD/ : {
    *(.ARM.attributes .ARM.exidx* .comment .note* .eh_frame*)
  }
}
