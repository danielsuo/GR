/*
 * Linker script for gr4_boot_gate.S (Ricoh GR IV v1.21 shared normal-boot
 * C:\GR\ENABLE.CFG opt-in loader).
 *
 * Placement: GR4_BOOT_GATE_RO_EXT @ 0x5440f000..0x54410000 (4,096 B,
 * AP=6 RO, XN=0), strictly after the 0x5440ce00..0x5440f000 zero-filled guard
 * and disjoint from AF (0x54410000..0x54440000), Instant UI
 * (0x54440000..0x54450000), and Battery (0x54450000..0x54460000).
 */
ENTRY(gr4_boot_gate_entry)

PROVIDE(CAVE_BASE = 0x5440f000);

PROVIDE(stock_get_boot_reason    = 0x53911450);
PROVIDE(stock_is_menu_power      = 0x53911478);
PROVIDE(stock_boot_gate_cont     = 0x53aa3cb0);
PROVIDE(stock_storage_wait_mount = 0x53ab39e4);
PROVIDE(stock_is_sd_present      = 0x53ab6088);
PROVIDE(stock_file_info_vtbl     = 0x53fd3b40);
PROVIDE(stock_textview_set_text  = 0x53590db8);

SECTIONS {
  . = CAVE_BASE;
  .text : ALIGN(4) {
    KEEP(*(.text.gr4_boot_gate))
    *(.text)
  }
  .rw_forbidden : {
    *(.data .data.* .bss .bss.* .rodata .rodata.* .got .got.* .plt .plt.* .init_array* .fini_array*)
  }
  ASSERT(SIZEOF(.rw_forbidden) == 0, "Forbidden RW/rodata/GOT/PLT bytes emitted!")
  ASSERT(SIZEOF(.text) <= 0x1000, "Cave exceeds 4096 B GR4_BOOT_GATE_RO_EXT budget!")
  .symtab 0 : { *(.symtab) }
  .strtab 0 : { *(.strtab) }
  .shstrtab 0 : { *(.shstrtab) }
  /DISCARD/ : {
    *(.ARM.attributes .ARM.exidx* .comment .note* .eh_frame*)
  }
}
