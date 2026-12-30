/* Standalone `+F7` raw-strip pyramid linker script for Ricoh GR IV v1.21
 * `PYRAMID_RO_EXT` (`0x54412000..0x54416000`, 16,384 B region cap enforced
 * below, strictly disjoint from HIL_RO_EXT 0x54416000).
 */
ENTRY(af_frontier_raw_pyramid)
EXTERN(af_frontier_raw_pyramid)

MEMORY {
  PYRAMID_RO_EXT (rx) : ORIGIN = 0x54412000, LENGTH = 0x00004000 /* 16,384 B */
  RW_CHK         (rw) : ORIGIN = 0x58000000, LENGTH = 0x00001000 /* must be 0 B */
}

SECTIONS {
  .pyr_ro 0x54412000 : ALIGN(4) {
    KEEP(*(.text.af_frontier_raw_pyramid))
    *(.text .text.*)
  } > PYRAMID_RO_EXT

  .pyr_rodata : ALIGN(4) {
    *(.rodata .rodata.*)
  } > PYRAMID_RO_EXT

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
  }
  .symtab   0 : { *(.symtab) }
  .strtab   0 : { *(.strtab) }
  .shstrtab 0 : { *(.shstrtab) }
}

ASSERT(ADDR(.pyr_ro) == 0x54412000, "PYRAMID_RO_EXT origin drift");
ASSERT(ADDR(.pyr_rodata) + SIZEOF(.pyr_rodata) <= 0x54416000,
       "PYRAMID_RO_EXT collides with HIL_RO_EXT 0x54416000");
ASSERT(SIZEOF(.rw_forbidden) == 0,
       "writable RW section forbidden in AP=6 RO PYRAMID_RO_EXT");
