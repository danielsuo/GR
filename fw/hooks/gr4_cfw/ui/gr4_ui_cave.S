/*
 * Clean-room ARM32 (A32, soft-float, zero VFP/NEON, AP=6 RO, XN=0) shim pack
 * for Ricoh GR IV (KB636) v1.21 Instant UI On (v1.21-gr4.1).
 *
 * Base VA: GR4_UI_RO_EXT_VA = 0x54440000 (reserved 0x800 = 2,048 B, inside
 *          the 0x54440000..0x54450000 UI RO-extension window; L1 MMU
 *          0x544 = 0x5441c826, AP=6 RO, XN=0).
 *
 * Shared auto-zeroed kill-switch: CFW_KILLSW_VA = 0x550584f4 (12 B, .data tail
 *          LMA 0x5440cdf4..0x5440ce00 = 12 zero bytes, copied by stock reset
 *          0x5300038c..0x530003a4 on every cold and warm reboot before
 *          secondary cores are released):
 *   +0x00 u32 cfw_boot_magic   (must equal 0x47523431 "GR41")
 *   +0x04 u32 cfw_enable_flags (b31 master, b20 instant_ui T1, b21 instant_ui T2)
 *   +0x08 u32 cfw_fault_flags  (matching sticky fault bits; active = enable & ~fault)
 *
 * RW state: GR4_UI_STATE_VA = 0x58fe2000 (16 B, AP=3 RW DRAM in the unallocated
 *           0x58839080..0x59000000 gap, outside .bss and outside IMAGE1
 *           0x5d8a0000..0x80000000; fail-closed, cross-gated on CFW_KILLSW
 *           FIRST so stale warm-reboot bytes can never arm any shim):
 *   +0x00 u32 magic       (must equal 0x55493447 "G4IU" LE)
 *   +0x04 u32 flags       (0 = 100% stock sub-feature kill-switch)
 *   +0x08 u8  lpm_bl_only (latched 1 iff LPM entered via BacklightOff;
 *                          shared with battery LPM demotion via dmb ish)
 *   +0x09 u8  ul_queued   (latched 1 iff ui_ul_onstart posted AppEvent 0x178)
 *   +0x0a u8  slv_dirty   (latched 1 once ui_slv_start modifies a ScrollListView)
 *   +0x0b u8  reserved[5]
 *
 * Zero writable .data/.bss/.got/.plt inside the cave (safe under AP=6 RO MMU).
 */
    .syntax unified
    .arch armv7-a
    .arm
    .section .text.gr4_ui, "ax", %progbits
    .p2align 2

    .equ CFW_KILLSW_VA,      0x550584f4
    .equ CFW_BOOT_MAGIC,     0x47523431
    .equ CFW_F_MASTER,       (1 << 31)
    .equ CFW_F_UI_T1,        (1 << 20)
    .equ CFW_F_UI_T2,        (1 << 21)

    .equ UI_STATE_VA,        0x58fe2000
    .equ UI_STATE_MAGIC,     0x55493447

    .equ UI_F_EARLY_HUD,     (1 << 0)   /* 0x001 */
    .equ UI_F_FAST_LPM_WAKE, (1 << 1)   /* 0x002 */
    .equ UI_F_SKIP_GOODBYE,  (1 << 2)   /* 0x004 */
    .equ UI_F_SKIP_WELCOME,  (1 << 3)   /* 0x008 */
    .equ UI_F_ZERO_ANIM,     (1 << 4)   /* 0x010 */
    .equ UI_F_FAST_POLL,     (1 << 5)   /* 0x020 */
    .equ UI_F_T1_MASK,       0x003f

    .equ UI_F_FAST_DPAD,     (1 << 6)   /* 0x040 */
    .equ UI_F_FAST_REPEAT,   (1 << 7)   /* 0x080 */
    .equ UI_F_FAST_TOUCH,    (1 << 8)   /* 0x100 */
    .equ UI_F_FAST_POLL_T2,  (1 << 9)   /* 0x200 */
    .equ UI_F_FAST_QV,       (1 << 10)  /* 0x400 */
    .equ UI_F_ALL_MASK,      0x07ff

    /* Internal sentinel returned in r12[31] by ui_read_flags iff BOTH
     * CFW_KILLSW (GR41 + b31 + b20 + un-faulted) and GR4_UI_STATE (G4IU)
     * passed with dmb ish acquire barriers. Never overlaps bits 0..10. */
    .equ UI_F_STATE_ARMED,   (1 << 31)

/* Shared helper: validates CFW_KILLSW FIRST (never touches GR4_UI_STATE when
 * CFW_KILLSW is zero, mismatched, disabled, or faulted), then validates
 * GR4_UI_STATE.magic == "G4IU" with SMP dmb ish acquire (TKerPrNum = 3).
 *
 * Returns in r12:
 *   0                                       if un-armed or faulted
 *   UI_F_STATE_ARMED | (flags & 0x003f)     if armed with b20 only
 *   UI_F_STATE_ARMED | (flags & 0x07ff)     if armed with b20 and b21
 *
 * Clobbers ONLY r12 and CPSR (preserves r0-r11, lr, and 8B-aligned sp). */
    .global ui_read_flags
ui_read_flags:
    push    {r1, r2, r3, lr}
    ldr     r12, .Lkillsw_va
    ldr     r2, [r12]                   /* cfw_boot_magic */
    ldr     r3, .Lkillsw_magic
    cmp     r2, r3
    bne     1f
    dmb     ish
    ldr     r1, [r12, #4]               /* cfw_enable_flags */
    ldr     r2, [r12, #8]               /* cfw_fault_flags */
    bic     r1, r1, r2                  /* active = enable & ~fault */
    tst     r1, #CFW_F_MASTER
    beq     1f
    tst     r1, #CFW_F_UI_T1
    beq     1f
    ldr     r12, .Lstate_va
    ldr     r2, [r12]                   /* GR4_UI_STATE.magic */
    ldr     r3, .Lmagic
    cmp     r2, r3
    bne     1f
    dmb     ish
    ldr     r12, [r12, #4]              /* GR4_UI_STATE.flags */
    tst     r1, #CFW_F_UI_T2
    movwne  r2, #UI_F_ALL_MASK
    moveq   r2, #UI_F_T1_MASK
    and     r12, r12, r2
    orr     r12, r12, #UI_F_STATE_ARMED
    pop     {r1, r2, r3, pc}
1:
    mov     r12, #0
    pop     {r1, r2, r3, pc}

/* ==================== TIER 1 (v1.21-gr4.1) ==================== */

/* UI-T1-01a: UltraLeggeraLiveViewController vtable[+0x1c] (0x53dc1fcc)
 * r0 = this (UltraLeggeraLiveViewController*). */
    .global ui_ul_onstart
ui_ul_onstart:
    push    {r4, lr}
    mov     r4, r0
    bl      stock_ul_onstart            /* 0x531904e4: sets CaptureReadyModel[+0xeec]=1 */
    bl      ui_read_flags
    tst     r12, #UI_F_EARLY_HUD
    beq     1f
    ldr     r3, .Lstate_va
    mov     r1, #1
    strb    r1, [r3, #9]                /* ul_queued = 1 (suppress 0x12b double-post) */
    dmb     ish
    mov     r0, r4
    mov     r1, #0x08000000             /* LiveViewController */
    mov     r2, #0x10000000             /* ControllerId_None */
    pop     {r4, lr}
    b       stock_change_controller     /* 0x5318408c (async AppEvent 0x178 post) */
1:
    tst     r12, #UI_F_STATE_ARMED
    popeq   {r4, pc}                    /* zero DRAM stores when un-armed/faulted */
    ldr     r3, .Lstate_va
    ldrb    r12, [r3, #9]
    cmp     r12, #0
    popeq   {r4, pc}
    mov     r12, #0
    strb    r12, [r3, #9]
    dmb     ish
    pop     {r4, pc}

/* UI-T1-01b: UltraLeggeraLiveViewController vtable[+0x28] (0x53dc1fd8)
 * Prevents racing AppEvent 0x12b from queueing a second ChangeController(0x08000000)
 * (Controller::0x531841c0 does not deduplicate current == target).
 * Preserves r0-r11, lr, sp on stock fallback. */
    .global ui_ul_onevent
ui_ul_onevent:
    push    {r3, lr}
    bl      ui_read_flags
    tst     r12, #UI_F_STATE_ARMED
    beq     1f
    ldr     r3, .Lstate_va
    ldrb    r12, [r3, #9]               /* ul_queued (after dmb ish in ui_read_flags) */
    cmp     r12, #0
    beq     1f
    mov     r0, #0
    pop     {r3, pc}
1:
    pop     {r3, lr}
    b       stock_ul_onevent            /* 0x531905b8 */

/* UI-T1-02a: LowPowerModeController::OnStart (0x531bb704: bl 0x5326b7d4)
 * r0 = ScreenModel*. Preserves r0-r11, lr, sp on stock fallback. */
    .global ui_lpm_enter
ui_lpm_enter:
    push    {r3, lr}
    bl      ui_read_flags
    tst     r12, #UI_F_FAST_LPM_WAKE
    beq     1f
    ldr     r3, .Lstate_va
    mov     r1, #1
    strb    r1, [r3, #8]                /* lpm_bl_only = 1 (0x58fe2008) */
    dmb     ish                         /* release for cross-core LPM demotion */
    mov     r1, #0                      /* sync/delay arg = 0 */
    pop     {r3, lr}
    b       stock_screen_bl_off         /* 0x5326b82c (DCS 0x28 DISPOFF + BL off) */
1:
    tst     r12, #UI_F_STATE_ARMED
    beq     2f                          /* zero DRAM stores when un-armed/faulted */
    ldr     r3, .Lstate_va
    ldrb    r12, [r3, #8]
    cmp     r12, #0
    beq     2f
    mov     r12, #0
    strb    r12, [r3, #8]
    dmb     ish
2:
    pop     {r3, lr}
    b       stock_screen_pwr_off        /* 0x5326b7d4 (stock SLPIN + 6 Vsyncs) */

/* UI-T1-02b: LowPowerModeController::OnEvent 0x17f (0x531bb63c: bl 0x5326b7ac)
 * r0 = ScreenModel*. When CFW_KILLSW and G4IU are armed, honors latched
 * lpm_bl_only even if GR4_UI_STATE.flags was cleared mid-sleep. When
 * CFW_KILLSW is off/faulted, falls straight through to stock PowerOn with
 * zero DRAM stores. Preserves r0-r11, lr, sp on stock fallback. */
    .global ui_lpm_wake
ui_lpm_wake:
    push    {r3, lr}
    bl      ui_read_flags
    tst     r12, #UI_F_STATE_ARMED
    beq     1f
    ldr     r3, .Lstate_va
    ldrb    r12, [r3, #8]               /* lpm_bl_only (after dmb ish in ui_read_flags) */
    cmp     r12, #0
    beq     1f
    mov     r1, #0
    strb    r1, [r3, #8]                /* lpm_bl_only = 0 */
    dmb     ish                         /* release for cross-core LPM demotion */
    pop     {r3, lr}
    b       stock_screen_bl_on          /* 0x5326b7fc (r1=0; DCS 0x29 DISPON, 0 Vsyncs) */
1:
    pop     {r3, lr}
    b       stock_screen_pwr_on         /* 0x5326b7ac */

/* UI-T1-03: GoodByeController::OnStart normal case 0,1,10 (0x531bb228: mov r3, #1)
 * r4=this, r6=AppShutDownModel*, r8=AppModel* live; sp 8B-aligned.
 * Preserves r0-r11 (except r3=1 on stock path), lr, sp.
 * Note: 0x53260404 -> 0x5326c858 -> 0x5326c000(0,1,0) -> 0x53925044 ->
 * 0x539293f0 -> ScreenLcd vt[+0x88] (0x539324f8) -> OnPowerOff(dev, 1)
 * synchronously completes full LCD SLPIN + DMA stop before msg 0x264f0109. */
    .global ui_goodbye_entry
ui_goodbye_entry:
    push    {r3, lr}
    bl      ui_read_flags
    pop     {r3, lr}
    tst     r12, #UI_F_SKIP_GOODBYE
    bne     stock_goodbye_silent        /* 0x531bb1a8 (BL off + 5-way gated 0x53260504) */
    mov     r3, #1
    b       stock_goodbye_cont          /* 0x531bb22c */

/* UI-T1-04: WelcomeController::StartTimer (0x53237024: bl 0x53261a4c)
 * r0=AppTimerModel*, r1=timerMs, r2=listener. Clamp to 1 (never 0). */
    .global ui_welcome_timer
ui_welcome_timer:
    push    {r3, lr}
    bl      ui_read_flags
    tst     r12, #UI_F_SKIP_WELCOME
    movne   r1, #1
    pop     {r3, lr}
    b       stock_app_timer_start       /* 0x53261a4c */

/* UI-T1-05: PlaybackSingleController (0x53195aa0: bl 0x5329f668)
 * r0=UserDataModel*. Returns 1 (Off) when UI_F_ZERO_ANIM set. */
    .global ui_get_setup_anim
ui_get_setup_anim:
    push    {r3, lr}
    bl      ui_read_flags
    tst     r12, #UI_F_ZERO_ANIM
    movne   r0, #1
    popne   {r3, pc}
    pop     {r3, lr}
    b       stock_get_setup_anim        /* 0x5329f668 */

/* UI-T1-06: View::MoveWithAnimation (0x535acd8c: ldr r2, [r0, #0xac])
 * r0=this, r1=rect, r4=&__stack_chk_guard live; sp 8B-aligned.
 * Preserves r0-r11 (except r2 output), lr, sp. */
    .global ui_view_anim_dur
ui_view_anim_dur:
    push    {r3, lr}
    bl      ui_read_flags
    pop     {r3, lr}
    tst     r12, #UI_F_ZERO_ANIM
    movne   r2, #0                      /* triggers stock 0x535acdd4 instant SetFrame */
    ldreq   r2, [r0, #0xac]
    b       stock_view_anim_cont        /* 0x535acd90 */

/* UI-T1-07: ScrollListView::ScrollTo (0x53595160: bl 0x53261a4c)
 * r0=AppTimerModel*, r1=8, r2=this (ScrollListView*).
 * Uses 1 ms (never 0, avoiding vdiv 0/0 NaN at 0x53594954) and fixes 0x535949f8
 * termination check against [this+0xac] (stock 48 ms vs [this+0x14c]=24 ms).
 * Restores 24/48 only when CFW_KILLSW + G4IU are armed && slv_dirty != 0
 * (zero stores to stock objects when un-armed, faulted, or never enabled). */
    .global ui_slv_start
ui_slv_start:
    push    {r3, lr}
    bl      ui_read_flags
    tst     r12, #UI_F_ZERO_ANIM
    beq     1f
    ldr     r3, .Lstate_va
    mov     r1, #1
    strb    r1, [r3, #10]               /* slv_dirty = 1 */
    dmb     ish
    str     r1, [r2, #0x14c]
    str     r1, [r2, #0xac]
    pop     {r3, lr}
    b       stock_app_timer_start       /* 0x53261a4c */
1:
    tst     r12, #UI_F_STATE_ARMED
    beq     2f                          /* zero stores when un-armed/faulted */
    ldr     r3, .Lstate_va
    ldrb    r12, [r3, #10]              /* slv_dirty (after dmb ish in ui_read_flags) */
    cmp     r12, #0
    beq     2f                          /* zero stores when never enabled */
    mov     r3, #24
    str     r3, [r2, #0x14c]
    mov     r3, #48
    str     r3, [r2, #0xac]
2:
    pop     {r3, lr}
    b       stock_app_timer_start       /* 0x53261a4c */

/* UI-T1-08a/b: LiveViewControl (0x536532e0, 0x53653f44: bl 0x5390a920)
 * r0=100, callee-saved r5=LiveViewControl* (polls *(u8*)(r5+0x5e)).
 * 20 x 5 ms = 100 ms per outer iter -> exact 21 x 100 = 2,100 ms cap preserved. */
    .global ui_lvc_poll_delay
ui_lvc_poll_delay:
    push    {r4, lr}
    bl      ui_read_flags
    tst     r12, #UI_F_FAST_POLL
    beq     2f
    mov     r4, #20
1:
    mov     r0, #5
    bl      stock_task_delay            /* 0x5390a920 */
    ldrb    r3, [r5, #0x5e]
    cmp     r3, #0
    popeq   {r4, pc}
    subs    r4, r4, #1
    bne     1b
    pop     {r4, pc}
2:
    pop     {r4, lr}
    b       stock_task_delay            /* 0x5390a920 */

/* UI-T1-09: LiveViewProcess buffer retry (0x536648b8: bl 0x5390a920, unbounded) */
    .global ui_delay_5ms
ui_delay_5ms:
    push    {r3, lr}
    bl      ui_read_flags
    tst     r12, #UI_F_FAST_POLL
    movne   r0, #5
    pop     {r3, lr}
    b       stock_task_delay            /* 0x5390a920 */

/* UI-T1-10: DefectPixelCorrectHardwareKb636 (0x538f241c: bl 0x5390a920)
 * r0=100, callee-saved r6=AdjustManager*. 20 x 5 ms = 100 ms (no 20x log spam). */
    .global ui_dpc_poll_delay
ui_dpc_poll_delay:
    push    {r4, lr}
    bl      ui_read_flags
    tst     r12, #UI_F_FAST_POLL
    beq     2f
    mov     r4, #20
1:
    mov     r0, #5
    bl      stock_task_delay            /* 0x5390a920 */
    mov     r0, r6
    bl      stock_adj_is_defect_loaded  /* 0x53752db8 */
    cmp     r0, #0
    popne   {r4, pc}
    subs    r4, r4, #1
    bne     1b
    pop     {r4, pc}
2:
    pop     {r4, lr}
    b       stock_task_delay            /* 0x5390a920 */

/* UI-T1-11a/b: HTShutdownControl (0x535b2718, 0x535b2a80: bl 0x5390a920)
 * Bounded by flags / 180,000 ms AlarmTimer (not iteration count). */
    .global ui_delay_10ms
ui_delay_10ms:
    push    {r3, lr}
    bl      ui_read_flags
    tst     r12, #UI_F_FAST_POLL
    movne   r0, #10
    pop     {r3, lr}
    b       stock_task_delay            /* 0x5390a920 */

    .global ui_tier1_end
ui_tier1_end:

/* ==================== TIER 2 (gated on CFW_F_UI_T2 b21) ==================== */

/* UI-T2-01: SwitchModel diagonal-chord hold (0x53273254: bl 0x53261a4c) */
    .global ui_dpad_timer
ui_dpad_timer:
    push    {r3, lr}
    bl      ui_read_flags
    tst     r12, #UI_F_FAST_DPAD
    movne   r1, #20
    pop     {r3, lr}
    b       stock_app_timer_start       /* 0x53261a4c */

/* UI-T2-02: SwitchModel default repeat init (0x53273e08: mov r12, #280)
 * r1,r2,r3,r4 live; r0,r12 outputs; preserves r1-r11, lr, sp. */
    .global ui_repeat_init
ui_repeat_init:
    push    {r3, lr}
    bl      ui_read_flags
    pop     {r3, lr}
    tst     r12, #UI_F_FAST_REPEAT
    movne   r12, #180
    movne   r0, #50
    moveq   r12, #280
    moveq   r0, #100
    b       stock_repeat_cont           /* 0x53273e10 */

/* UI-T2-03a: TouchModel double-tap cmp (0x532770a8: movw r0, #0x12b)
 * r1,r2,r3,r4,r6,r8,r9 live; r0 output; preserves r1-r11, lr, sp. */
    .global ui_touch_cmp
ui_touch_cmp:
    push    {r3, lr}
    bl      ui_read_flags
    pop     {r3, lr}
    tst     r12, #UI_F_FAST_TOUCH
    movwne  r0, #179
    movweq  r0, #299
    b       stock_touch_cmp_cont        /* 0x532770ac */

/* UI-T2-03b: TouchModel double-tap timer (0x532770e8: bl 0x53261a4c) */
    .global ui_touch_timer
ui_touch_timer:
    push    {r3, lr}
    bl      ui_read_flags
    tst     r12, #UI_F_FAST_TOUCH
    movne   r1, #180
    pop     {r3, lr}
    b       stock_app_timer_start       /* 0x53261a4c */

/* UI-T2-04: PlaybackScreenManager (0x536c324c: bl 0x5390a920)
 * r7=Screen*, r6, r9 live. 4 x 4 ms = 16 ms -> exact 32 x 16 = 512 ms cap.
 * On non-zero from Screen::0x539228fc, jumps straight to 0x536c326c (no double call). */
    .global ui_psm_poll_delay
ui_psm_poll_delay:
    push    {r4, lr}
    bl      ui_read_flags
    tst     r12, #UI_F_FAST_POLL_T2
    beq     2f
    mov     r4, #4
1:
    mov     r0, #4
    bl      stock_task_delay            /* 0x5390a920 */
    mov     r0, r7
    mov     r1, r6
    mov     r2, r9
    mov     r3, #3
    bl      stock_screen_psm_check      /* 0x539228fc */
    cmp     r0, #0
    bne     3f
    subs    r4, r4, #1
    bne     1b
    pop     {r4, lr}
    b       stock_psm_retry_dec         /* 0x536c323c (already checked 4th time) */
2:
    pop     {r4, lr}
    b       stock_task_delay            /* 0x5390a920 */
3:
    pop     {r4, lr}
    b       stock_psm_ready             /* 0x536c326c */

/* UI-T2-05: BEStillImageProcess (0x537448a4: bl 0x5390a920)
 * r7, r5 live; r6 = returned buffer ptr; r4 = outer count (10).
 * 50 x 20 ms = 1,000 ms -> exact 10 x 1,000 = 10,000 ms cap preserved.
 * On non-zero, writes r6=r0 and jumps straight to 0x537448b0 (no double alloc). */
    .global ui_bestill_poll_delay
ui_bestill_poll_delay:
    push    {r4, lr}
    bl      ui_read_flags
    tst     r12, #UI_F_FAST_POLL_T2
    beq     2f
    mov     r4, #50
1:
    mov     r0, #20
    bl      stock_task_delay            /* 0x5390a920 */
    mov     r0, r7
    mov     r1, r5
    movw    r2, #0xc080
    movt    r2, #0x160d
    bl      stock_still_buf_alloc       /* 0x5374bea0 */
    subs    r6, r0, #0
    bne     3f
    subs    r4, r4, #1
    bne     1b
    pop     {r4, pc}                    /* returns to 0x537448a8 (subs r4, r4, #1) */
2:
    pop     {r4, lr}
    b       stock_task_delay            /* 0x5390a920 */
3:
    pop     {r4, lr}
    b       stock_bestill_ready         /* 0x537448b0 */

/* UI-T2-06: QuickViewController (0x531eb7c8: bl 0x53261a4c)
 * 0 (Off) and -1 (Hold) already exited before 0x531eb7c8. Clamp r1 > 250 -> 250. */
    .global ui_qv_timer
ui_qv_timer:
    push    {r3, lr}
    bl      ui_read_flags
    tst     r12, #UI_F_FAST_QV
    beq     1f
    cmp     r1, #250
    movhi   r1, #250
1:
    pop     {r3, lr}
    b       stock_app_timer_start       /* 0x53261a4c */

    .p2align 2
    .global ui_litpool_start
ui_litpool_start:
.Lkillsw_va:
    .word   CFW_KILLSW_VA
.Lkillsw_magic:
    .word   CFW_BOOT_MAGIC
.Lstate_va:
    .word   UI_STATE_VA
.Lmagic:
    .word   UI_STATE_MAGIC
    .global ui_cave_end
ui_cave_end:
