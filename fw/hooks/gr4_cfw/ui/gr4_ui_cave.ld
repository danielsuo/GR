/*
 * Freestanding linker script for the Ricoh GR IV (KB636) v1.21 Instant UI On
 * AP=6 RO (XN=0) ARM32 code cave at 0x54440000..0x54440800 (2,048 B max).
 *
 * Enforces a single executable read-only .text section with zero
 * .data/.bss/.rodata/.got/.plt/.ARM.exidx/.ARM.extab output.
 */
OUTPUT_FORMAT("elf32-littlearm")
OUTPUT_ARCH(arm)
ENTRY(ui_read_flags)

MEMORY
{
    UI_RO_EXT (rx) : ORIGIN = 0x54440000, LENGTH = 0x00000800
}

/* Verified stock Ricoh GR IV v1.21 A7RTOS (A32) entry & continuation VAs. */
PROVIDE(stock_ul_onstart           = 0x531904e4);
PROVIDE(stock_ul_onevent           = 0x531905b8);
PROVIDE(stock_change_controller    = 0x5318408c);
PROVIDE(stock_screen_pwr_on        = 0x5326b7ac);
PROVIDE(stock_screen_pwr_off       = 0x5326b7d4);
PROVIDE(stock_screen_bl_on         = 0x5326b7fc);
PROVIDE(stock_screen_bl_off        = 0x5326b82c);
PROVIDE(stock_goodbye_silent       = 0x531bb1a8);
PROVIDE(stock_goodbye_cont         = 0x531bb22c);
PROVIDE(stock_app_timer_start      = 0x53261a4c);
PROVIDE(stock_get_setup_anim       = 0x5329f668);
PROVIDE(stock_view_anim_cont       = 0x535acd90);
PROVIDE(stock_task_delay           = 0x5390a920);
PROVIDE(stock_adj_is_defect_loaded = 0x53752db8);
PROVIDE(stock_repeat_cont          = 0x53273e10);
PROVIDE(stock_touch_cmp_cont       = 0x532770ac);
PROVIDE(stock_screen_psm_check     = 0x539228fc);
PROVIDE(stock_psm_retry_dec        = 0x536c323c);
PROVIDE(stock_psm_ready            = 0x536c326c);
PROVIDE(stock_still_buf_alloc      = 0x5374bea0);
PROVIDE(stock_bestill_ready        = 0x537448b0);

SECTIONS
{
    .text 0x54440000 : ALIGN(4)
    {
        KEEP(*(.text.gr4_ui))
        *(.text)
    } > UI_RO_EXT

    .symtab   0 : { *(.symtab) }
    .strtab   0 : { *(.strtab) }
    .shstrtab 0 : { *(.shstrtab) }

    /DISCARD/ :
    {
        *(.ARM.attributes)
        *(.ARM.exidx*)
        *(.ARM.extab*)
        *(.comment)
        *(.note*)
        *(.eh_frame*)
        *(.debug*)
    }
}

ASSERT(SIZEOF(.text) <= 0x00000800, "gr4_ui_cave exceeds 2048-byte UI_RO_EXT budget");
ASSERT(ui_read_flags == 0x54440000, "ui_read_flags must start at 0x54440000");
