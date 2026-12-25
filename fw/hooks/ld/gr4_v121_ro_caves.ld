/* Deterministic 2-cave Ricoh GR IV (KB636, v1.21) AP=6 RO linker script for
 * `gr4_v121_frontier_cave.elf` (matches `scripts/verify_gr4_cave_arm.sh`).
 *
 *   CAVE_B (secondary): 0x53000d50..0x53002000 (4,784 B, AP=6 RO, XN=0)
 *   CAVE_A (primary)  : 0x53002200..0x53004000 (7,680 B, AP=6 RO, XN=0)
 *
 * Strict `--orphan-handling=error` + `/DISCARD/` limited to metadata; any
 * writable `.data`/`.bss`/`.got`/`.plt`/`.init_array` byte lands in
 * `.rw_forbidden` and fails the 0-byte RW assertion.
 */
ENTRY(af_frontier_step)
EXTERN(af_frontier_init af_frontier_pre_trigger af_frontier_on_trigger af_frontier_step af_frontier_seqlock af_frontier_state_bytes)

MEMORY {
  CAVE_B (rx) : ORIGIN = 0x53000d50, LENGTH = 0x12b0 /* 4,784 B secondary AP=6 RO cave */
  CAVE_A (rx) : ORIGIN = 0x53002200, LENGTH = 0x1e00 /* 7,680 B primary   AP=6 RO cave */
  RW_CHK (rw) : ORIGIN = 0x58000000, LENGTH = 0x1000 /* must be 0 B */
}

SECTIONS {
  .cave_b 0x53000d50 : ALIGN(4) {
    KEEP(*(.text.af_frontier_pre_trigger))
    KEEP(*(.text.af_frontier_seqlock))
    *(.text.*decode_vision_seqlock*)
    *(.text.*observe_pre_s1_fixed*)
    *(.text.*fuse_phase*)
    *(.text.*step_sw*)
    *(.text.*push_sw*)
    *(.text.*sw_cmd*)
  } > CAVE_B

  .cave_a 0x53002200 : ALIGN(4) {
    KEEP(*(.text.af_frontier_init))
    KEEP(*(.text.af_frontier_on_trigger))
    KEEP(*(.text.af_frontier_step))
    KEEP(*(.text.af_frontier_state_bytes))
    *(.text .text.*)
    *(.rodata .rodata.*)
  } > CAVE_A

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
ASSERT(ADDR(.cave_b) == 0x53000d50, "CAVE_B origin drift");
ASSERT(ADDR(.cave_a) == 0x53002200, "CAVE_A origin drift");
ASSERT(SIZEOF(.rw_forbidden) == 0, "writable RW section forbidden in AP=6 RO caves");
