@ Clean-room ARMv7-A (Cortex-A7) 32-slot kill-switch trampoline table,
@ freestanding scalar memcpy/memset/memmove/memcmp (0 VFP/NEON), and
@ P19 (96 KiB TRK_PIVOT_STK + setjmp/longjmp panic recovery) / P03 (+F7 64 KiB
@ PYR_PIVOT_STK) stack-pivot wrappers for Ricoh GR IV v1.21 (v1.21-gr4.1).
@
@ Zero proprietary firmware bytes, zero VFP/NEON instructions, zero writable
@ sections, zero `loop {}` panic handlers.

.syntax unified
.cpu cortex-a7

@ Stock ARM32 function symbols live in gr4_cfw_af_syms.S (separate TU so
@ R_ARM_JUMP24 relocations are resolved by lld against the linked VMA).

@ =============================================================================
@ Universal 32-byte ARM32 kill-switch trampoline table (0x5441_0000..0x5441_0400)
@ + per-hook magic/fault verification continuation (.af_tramp_chk).
@
@ Disabled-path contract (F8): verifies (flags & hook_bit), (flags & b31 master),
@ cfw_fault_flags (0x550584FC) == 0, and cfw_boot_magic (0x550584F4) == 0x47523431
@ ("GR41") using ONLY r12 (ip) and APSR.NZCV — zero writes to RAM/stack and exact
@ preservation of r0-r11, sp, lr, stacked 5th/6th args [sp+0..], and d0-d31/FPSCR.
@ Stage-0 fast exit (flags == 0): 5 insns straight to stock_fn.
@ =============================================================================
.section .af_tramp, "ax", %progbits
.arm
.balign 32

.macro AF_TRAMP name, bit, stock_fn, handler
    .section .af_tramp, "ax", %progbits
    .arm
    .global \name
    .type \name, %function
    .balign 32
\name:
    movw    r12, #0x84f8            @ +0x00: &cfw_enable_flags (0x550584F8)
    movt    r12, #0x5505            @ +0x04
    ldr     r12, [r12]              @ +0x08
    tst     r12, #(1 << \bit)       @ +0x0C: Stage-0 / per-hook fast test
    beq     \stock_fn               @ +0x10: direct ARM32 branch to stock
    tst     r12, #0x80000000        @ +0x14: master enable bit 31
    beq     \stock_fn               @ +0x18: master clear -> direct branch to stock
    b       \name\()_chk            @ +0x1C: verify fault==0 & magic=="GR41"
    .size \name, . - \name

    .section .af_tramp_chk, "ax", %progbits
    .arm
    .type \name\()_chk, %function
    .balign 4
\name\()_chk:
    movw    r12, #0x84fc            @ &cfw_fault_flags (0x550584FC)
    movt    r12, #0x5505
    ldr     r12, [r12]
    cmp     r12, #0                 @ any latched fault (AF or sibling pillar) -> stock
    bne     \stock_fn
    movw    r12, #0x84f4            @ &cfw_boot_magic (0x550584F4)
    movt    r12, #0x5505
    ldr     r12, [r12]
    eor     r12, r12, #0x47000000   @ single-register check against 0x47523431 ("GR41")
    eor     r12, r12, #0x00520000
    eor     r12, r12, #0x00003400
    cmp     r12, #0x31
    bne     \stock_fn
    dmb     ish                     @ SMP acquire before handler entry
    ldr     r12, [pc, #0]           @ load handler address (bit0=1 if Thumb)
    bx      r12
    .word   \handler
    .size \name\()_chk, . - \name\()_chk
.endm

AF_TRAMP gr4_af_tramp_p01,  0, stock_ZafWaveData_SelectStackCount,      gr4_cfw_p01_zaf_stack
AF_TRAMP gr4_af_tramp_p02,  1, stock_ZafContrast_EvaluateContrastGate,  gr4_cfw_p02_zaf_conf
AF_TRAMP gr4_af_tramp_p03,  2, stock_ZafCorrelation_Run,                gr4_cfw_p03_zaf_corr
AF_TRAMP gr4_af_tramp_p04,  3, stock_CafProcess_ZafPreSlew,             gr4_cfw_p04_zaf_preslew
AF_TRAMP gr4_af_tramp_p05,  4, stock_CafProcess_SearchContrastAfInit,   gr4_cfw_p05_caf_init
AF_TRAMP gr4_af_tramp_p06,  5, stock_CafProcess_Scanning,               gr4_cfw_p06_caf_scan
AF_TRAMP gr4_af_tramp_p07,  6, stock_CafProcess_PeakReturn,             gr4_cfw_p07_caf_peak_ret
AF_TRAMP gr4_af_tramp_p08,  7, stock_CafProcess_WobbleGate,             gr4_cfw_p08_caf_wobble_tick
AF_TRAMP gr4_af_tramp_p09,  8, stock_CafProcess_WobbleStep,             gr4_cfw_p09_caf_wobble_step
AF_TRAMP gr4_af_tramp_p10,  9, stock_CafProcess_AfcRetrigger,           gr4_cfw_p10_afc_retrig
AF_TRAMP gr4_af_tramp_p11, 10, stock_OtherafProcess_Snap,               gr4_cfw_p11_snap
AF_TRAMP gr4_af_tramp_p12, 11, stock_LensFocusControl_SubmitCmd,        gr4_cfw_p12_move_rel
AF_TRAMP gr4_af_tramp_p13, 11, stock_LensFocusControl_SubmitCmd,        gr4_cfw_p13_move_abs
AF_TRAMP gr4_af_tramp_p14, 11, stock_LensFocusControl_SubmitCmd,        gr4_cfw_p14_move_invdist
AF_TRAMP gr4_af_tramp_p15, 11, stock_LensFocusControl_CtrlCmd,          gr4_cfw_p15_stop_focus
AF_TRAMP gr4_af_tramp_p16, 11, stock_LensFocusControl_CtrlCmd,          gr4_cfw_p16_set_ctrl_mode
AF_TRAMP gr4_af_tramp_p17, 11, stock_LensFocusControl_CtrlCmd,          gr4_cfw_p17_change_speed
AF_TRAMP gr4_af_tramp_p18, 12, stock_LiveViewProcess_SmallYccDispatch,  gr4_cfw_p18_small_ycc
AF_TRAMP gr4_af_tramp_p19, 13, stock_TrackObjPipeSvc_Track,             gr4_cfw_p19_entry
AF_TRAMP gr4_af_tramp_p20, 14, stock_FaceDetect_GetSerchMainFace,       gr4_cfw_p20_face
AF_TRAMP gr4_af_tramp_p21, 15, stock_Cvcs_IsContrastAfSensorMode,       gr4_cfw_p21_h2_gate
AF_TRAMP gr4_af_tramp_p22, 15, stock_Cvcs_IsContrastAfSensorMode,       gr4_cfw_p22_h2_gate
AF_TRAMP gr4_af_tramp_p23, 16, stock_LiveViewControl_RequestModeSwitch, gr4_cfw_p23_h9_revert

@ Reserved slots 23..31 (9 * 32 = 288 B -> total 1,024 B exact).
.section .af_tramp, "ax", %progbits
.arm
.balign 32
.rept 9
    bx      lr
    nop
    nop
    nop
    nop
    nop
    nop
    nop
.endr

@ =============================================================================
@ Freestanding scalar Thumb-2 memory primitives (0 VFP/NEON, no stock 0x53157380)
@ =============================================================================
.section .text.af_mem, "ax", %progbits
.thumb
.balign 2

.global memcpy
.type memcpy, %function
.thumb_func
memcpy:
    mov     r3, r0
1:  cbz     r2, 2f
    ldrb    r12, [r1], #1
    strb    r12, [r3], #1
    subs    r2, r2, #1
    b       1b
2:  bx      lr
.size memcpy, . - memcpy

.global memset
.type memset, %function
.thumb_func
memset:
    mov     r3, r0
1:  cbz     r2, 2f
    strb    r1, [r3], #1
    subs    r2, r2, #1
    b       1b
2:  bx      lr
.size memset, . - memset

.global memmove
.type memmove, %function
.thumb_func
memmove:
    cmp     r0, r1
    bls     memcpy
    add     r3, r0, r2
    add     r1, r1, r2
1:  cbz     r2, 2f
    ldrb    r12, [r1, #-1]!
    strb    r12, [r3, #-1]!
    subs    r2, r2, #1
    b       1b
2:  bx      lr
.size memmove, . - memmove

.global memcmp
.type memcmp, %function
.thumb_func
memcmp:
    push    {r4, lr}
1:  cbz     r2, 3f
    ldrb    r3, [r0], #1
    ldrb    r4, [r1], #1
    subs    r3, r3, r4
    bne     2f
    subs    r2, r2, #1
    b       1b
2:  mov     r0, r3
    pop     {r4, pc}
3:  movs    r0, #0
    pop     {r4, pc}
.size memcmp, . - memcmp

@ =============================================================================
@ P19 96 KiB TRK_PIVOT_STK (0x58F5_8000..0x58F7_0000) + setjmp/longjmp recovery
@ and P03 +F7 96 KiB PYR_PIVOT_STK (0x58ED_0000..0x58EE_8000) (ARM32, 0 VFP)
@ =============================================================================
.section .text.af_pivot, "ax", %progbits
.arm
.balign 4

@ Helper macro: atomically clear b13 in cfw_enable_flags & set b13 in cfw_fault_latch.
@ Clobbers r2, r3, r12 (preserves r0, r1, r4-r11, sp, lr).
.macro LATCH_B13_FAULT
    movw    r12, #0x84f8
    movt    r12, #0x5505
10: ldrex   r2, [r12]
    bic     r2, r2, #(1 << 13)
    strex   r3, r2, [r12]
    cmp     r3, #0
    bne     10b
    add     r12, r12, #4
11: ldrex   r2, [r12]
    orr     r2, r2, #(1 << 13)
    strex   r3, r2, [r12]
    cmp     r3, #0
    bne     11b
    dmb     ish
.endm

@ Entry from gr4_af_tramp_p19: r0 = self, r1 = req.
@ First validates kill-switch + self-init on caller stack (16 B), then
@ atomically acquires TrackJmpBuf.active, saves r0, r1, r4-r11, sp_svc, lr,
@ pivots sp_svc -> 0x58F6_FFF0, and calls gr4_cfw_p19_on_pivot(self, req).
.global gr4_cfw_p19_entry
.type gr4_cfw_p19_entry, %function
gr4_cfw_p19_entry:
    push    {r0, r1, r2, lr}
    mov     r0, #13
    blx     gr4_cfw_gate_enter
    cmp     r0, #0
    pop     {r0, r1, r2, lr}
    beq     stock_TrackObjPipeSvc_Track

    @ Atomically acquire TrackJmpBuf.active (0x58FE_0EC0 + 0x34 = 0x58FE_0EF4).
    movw    r12, #0x0ef4
    movt    r12, #0x58fe
1:  ldrex   r2, [r12]
    cmp     r2, #0
    bne     .Lp19_reentrant
    mov     r2, #1
    strex   r3, r2, [r12]
    cmp     r3, #0
    bne     1b
    dmb     ish

    @ Save r0=self, r1=req, r4-r11, sp_svc, lr, magic="TJMP" into 0x58FE_0EC0.
    sub     r12, r12, #0x34
    str     r0, [r12, #0x00]
    str     r1, [r12, #0x04]
    add     r2, r12, #0x08
    stmia   r2, {r4-r11}
    str     sp, [r12, #0x28]
    str     lr, [r12, #0x2c]
    movw    r3, #0x4d50
    movt    r3, #0x544a
    str     r3, [r12, #0x30]
    dmb     ish

    @ Pivot sp_svc atomically to 8-B-aligned top 0x58F6_FFF0 (never leave a
    @ half-written sp visible to an IRQ); set r11 >= 0x5883_9080 so stock crash
    @ backtrace walker (0x53AA_1B00) stops cleanly.
    movw    r12, #0xfff0
    movt    r12, #0x58f6
    mov     sp, r12
    mov     r11, r12

    blx     gr4_cfw_p19_on_pivot
    mov     r3, r0                  @ 0 = handled, nonzero = tail-call stock

    @ Restore caller context from TrackJmpBuf and release active lock.
    movw    r12, #0x0ec0
    movt    r12, #0x58fe
    ldr     r0, [r12, #0x00]
    ldr     r1, [r12, #0x04]
    add     r2, r12, #0x08
    ldmia   r2, {r4-r11}
    ldr     sp, [r12, #0x28]
    ldr     lr, [r12, #0x2c]
    mov     r2, #0
    str     r2, [r12, #0x30]        @ magic = 0
    dmb     ish
    str     r2, [r12, #0x34]        @ active = 0
    dmb     ish

    cmp     r3, #0
    bxeq    lr
    b       stock_TrackObjPipeSvc_Track

.Lp19_reentrant:
    clrex
    LATCH_B13_FAULT
    b       stock_TrackObjPipeSvc_Track
.size gr4_cfw_p19_entry, . - gr4_cfw_p19_entry

@ Called from TRACKER_RO_EXT #[panic_handler] (zero loop {}).
@ Latches b13 fault, clears b13 enable, restores r0=self, r1=req, r4-r11,
@ sp_svc, lr from TrackJmpBuf, and tail-calls unmodified stock 0x538E_8B7C.
.global gr4_cfw_tracker_panic_longjmp
.type gr4_cfw_tracker_panic_longjmp, %function
gr4_cfw_tracker_panic_longjmp:
    LATCH_B13_FAULT
    movw    r12, #0x0ec0
    movt    r12, #0x58fe
    ldr     r2, [r12, #0x30]
    movw    r3, #0x4d50
    movt    r3, #0x544a
    cmp     r2, r3
    bne     .Lpanic_no_jmp
    ldr     r2, [r12, #0x34]
    cmp     r2, #1
    bne     .Lpanic_no_jmp

    ldr     r0, [r12, #0x00]
    ldr     r1, [r12, #0x04]
    add     r2, r12, #0x08
    ldmia   r2, {r4-r11}
    ldr     sp, [r12, #0x28]
    ldr     lr, [r12, #0x2c]
    mov     r2, #0
    str     r2, [r12, #0x30]
    dmb     ish
    str     r2, [r12, #0x34]
    dmb     ish
    b       stock_TrackObjPipeSvc_Track

.Lpanic_no_jmp:
    udf     #0
.size gr4_cfw_tracker_panic_longjmp, . - gr4_cfw_tracker_panic_longjmp

@ P03 +F7 raw-pyramid pivot onto 96 KiB PYR_PIVOT_STK (0x58ED_0000..0x58EE_8000).
@ Uses only 24 B on ZafOperation's 10 KiB stack (af_frontier_raw_pyramid uses
@ ~39 KiB transient scratch + ~9.3 KiB PhaseRawStrips).
@ uint32_t gr4_cfw_pyr_pivot_call(const uint16_t* wave_l, const uint16_t* wave_r,
@                                 uint32_t len, const uint8_t* zaf_corr);
.global gr4_cfw_pyr_pivot_call
.type gr4_cfw_pyr_pivot_call, %function
gr4_cfw_pyr_pivot_call:
    push    {r4, r5, r6, r7, r11, lr}
    movw    r5, #0x0061             @ &CfwAfHeader.pyr_active (0x58FE_0061)
    movt    r5, #0x58fe
1:  ldrexb  r6, [r5]
    cmp     r6, #0
    bne     .Lpyr_busy
    mov     r6, #1
    strexb  r7, r6, [r5]
    cmp     r7, #0
    bne     1b
    dmb     ish

    mov     r4, sp
    movw    r12, #0x7ff0
    movt    r12, #0x58ee
    mov     sp, r12
    mov     r11, r12
    blx     gr4_cfw_p03_pyr_on_pivot
    mov     sp, r4

    dmb     ish
    mov     r6, #0
    strb    r6, [r5]
    dmb     ish
    pop     {r4, r5, r6, r7, r11, pc}

.Lpyr_busy:
    clrex
    mov     r0, #0
    pop     {r4, r5, r6, r7, r11, pc}
.size gr4_cfw_pyr_pivot_call, . - gr4_cfw_pyr_pivot_call
