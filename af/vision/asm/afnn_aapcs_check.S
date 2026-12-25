/* Raw-assembly AAPCS-VFP callee-saved verifier for up to 16 u32/ptr args.
 *   u32 afnn_aapcs_check_call16(void *fn, const u32 args[16]);
 * Loads distinct 32-bit canaries into r4-r11 and 64-bit canaries into d8-d15,
 * copies args[4..15] onto an 8-byte-aligned stack, calls fn(args[0..15]), and
 * returns a bitmask of any clobbered register:
 *   bits 0..7   = r4..r11
 *   bits 8..15  = d8..d15
 *   bit  16     = sp mismatch
 */
    .syntax unified
    .arch armv7-a
    .fpu neon-vfpv4
    .arm
    .text

    .p2align 3
.Laapcs_gpr:
    .word 0xA4015501, 0xA5025502, 0xA6035503, 0xA7045504
    .word 0xA8055505, 0xA9065506, 0xAA075507, 0xAB085508
.Laapcs_vfp:
    .quad 0xD80123456789ABC0, 0xD90123456789ABC1
    .quad 0xDA0123456789ABC2, 0xDB0123456789ABC3
    .quad 0xDC0123456789ABC4, 0xDD0123456789ABC5
    .quad 0xDE0123456789ABC6, 0xDF0123456789ABC7

    .global afnn_aapcs_check_call16
    .type   afnn_aapcs_check_call16, %function
    .p2align 4
afnn_aapcs_check_call16:
    push    {r4-r11, ip, lr}        /* 40 B */
    vpush   {d8-d15}                /* 64 B */
    sub     sp, sp, #64             /* [0..47]=args[4..15], [48]=saved_sp, [52]=pad */
    str     sp, [sp, #48]
    mov     ip, r0                  /* fn */
    /* Copy args[4..15] (12 words = 48 B) to [sp, #0..47] using r2-r5 */
    add     lr, r1, #16
    ldmia   lr!, {r2, r3, r4, r5}
    stmia   sp,  {r2, r3, r4, r5}
    add     r0, sp, #16
    ldmia   lr!, {r2, r3, r4, r5}
    stmia   r0!, {r2, r3, r4, r5}
    ldmia   lr!, {r2, r3, r4, r5}
    stmia   r0!, {r2, r3, r4, r5}
    /* Load canaries into r4-r11 and d8-d15 */
    adr     lr, .Laapcs_gpr
    ldmia   lr, {r4-r11}
    adr     lr, .Laapcs_vfp
    vldmia  lr, {d8-d15}
    /* Load r0..r3 = args[0..3] and call fn */
    ldmia   r1, {r0, r1, r2, r3}
    blx     ip

    /* Check sp, r4-r11, d8-d15 */
    mov     r0, #0                  /* mask */
    ldr     r1, [sp, #48]
    cmp     r1, sp
    orrne   r0, r0, #(1 << 16)
    adr     r1, .Laapcs_gpr
    ldr     r2, [r1, #0]
    cmp     r4, r2
    orrne   r0, r0, #1
    ldr     r2, [r1, #4]
    cmp     r5, r2
    orrne   r0, r0, #2
    ldr     r2, [r1, #8]
    cmp     r6, r2
    orrne   r0, r0, #4
    ldr     r2, [r1, #12]
    cmp     r7, r2
    orrne   r0, r0, #8
    ldr     r2, [r1, #16]
    cmp     r8, r2
    orrne   r0, r0, #16
    ldr     r2, [r1, #20]
    cmp     r9, r2
    orrne   r0, r0, #32
    ldr     r2, [r1, #24]
    cmp     r10, r2
    orrne   r0, r0, #64
    ldr     r2, [r1, #28]
    cmp     r11, r2
    orrne   r0, r0, #128

    /* Spill d8-d15 into [sp, #0..63] and compare against .Laapcs_vfp */
    vstmia  sp, {d8-d15}
    mov     r1, sp
    adr     r2, .Laapcs_vfp
    mov     r3, #256                /* bit 8 */
.Laapcs_vlp:
    ldr     r4, [r1], #4
    ldr     r5, [r1], #4
    ldr     r6, [r2], #4
    ldr     r7, [r2], #4
    cmp     r4, r6
    cmpeq   r5, r7
    orrne   r0, r0, r3
    lsl     r3, r3, #1
    cmp     r3, #(1 << 16)
    bne     .Laapcs_vlp

    add     sp, sp, #64
    vpop    {d8-d15}
    pop     {r4-r11, ip, pc}
    .size afnn_aapcs_check_call16, .-afnn_aapcs_check_call16

    .section .note.GNU-stack,"",%progbits
