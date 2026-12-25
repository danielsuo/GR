/* camera-agnostic AFNN v1 (W3C-1) — Clean-room ARMv7-A Cortex-A7 NEON leaf microkernels.
 *
 * Ported directly from verified clean-room W3A (K1-K7) and W3A+ v3 (U0-U5)
 * microkernel suites with three targeted W3C hardenings:
 *   1. k7c_tern_tl2_blk50_4x16_neon: exact G=240 (blk_chunk=60) s16->s32 flush
 *      for arbitrary K > 720 (G_act > 240) + n_blk == 0 guard (W3A P2-1).
 *   2. u3c_tern_tl2_bcsr_4x16_neon: hoist `subs r8, r8, #1` + `ldrhne ip, [lr], #2`
 *      into `vaddw.s8 q13`'s shadow ahead of the final `veor` + two `vaddw.s8`
 *      ops to hide loop-carried load latency with 0 extra issue cycles (W3A+ P3-2).
 *   3. u4a_shiftconv_s8_neon: y-strip-mined (4 rows W<=32, 3 rows W<=48, 2 rows
 *      W<=64, 1 row W>64) with c-inner loop order and strided `pld [r0, r8, lsl #2]`
 *      so each 64 B channel-group strip stays resident in 32 KiB L1D (W3A+ P2-1).
 *
 * Invariants:
 *   - Strict ARMv7-A + NEON-VFPv4 integer only: 0 FP (.f16/.f32/.f64) ops,
 *     0 ARMv8-only ops, 0 bl/blx/svc/bkpt (strictly leaf), 0 relocations,
 *     0 undefined symbols, 0 .data/.bss, non-executable .note.GNU-stack.
 *   - AAPCS-VFP: preserves r4-r11, d8-d15, sp (8-byte aligned frames).
 *   - Explicit `pld` prefetches because embedded camera v1.21 boots with ACTLR.L1PCTL = 0.
 *   - No proprietary firmware bytes or external dependencies.
 */

    .syntax unified
    .arch armv7-a
    .fpu neon-vfpv4
    .arm
    .text

@ -----------------------------------------------------------------------------
@ Helper macro: requantize two 4-lane s32 Q-regs (qa, qb) for the same 4 output
@ channels at byte offset `noff` using RequantParams* in `rq_reg`.
@ Clobbers: q0, q1, q2, q3, d6, r_tmp0, r_tmp1.
@ Result: d0[0..3] = qa_i8, d0[4..7] = qb_i8 (4+4 = 8 bytes in d0).
@ -----------------------------------------------------------------------------
.macro REQUANT_2X4 qa, qb, rq_reg, noff_reg, t0, t1
    ldr     \t0, [\rq_reg, #0]          @ bias
    ldr     \t1, [\rq_reg, #4]          @ mult
    add     \t0, \t0, \noff_reg
    add     \t1, \t1, \noff_reg
    vld1.32 {d0, d1}, [\t0]             @ q0 = bias[n..n+3]
    vld1.32 {d2, d3}, [\t1]             @ q1 = mult[n..n+3]
    ldr     \t0, [\rq_reg, #8]          @ neg_shift
    ldr     \t1, [\rq_reg, #12]         @ zp_out
    add     \t0, \t0, \noff_reg
    vld1.32 {d4, d5}, [\t0]             @ q2 = neg_shift[n..n+3]
    vdup.8  d6, \t1                     @ d6 = zp_out
    vqadd.s32    \qa, \qa, q0
    vqadd.s32    \qb, \qb, q0
    vqrdmulh.s32 \qa, \qa, q1
    vqrdmulh.s32 \qb, \qb, q1
    vqrshl.s32   \qa, \qa, q2
    vqrshl.s32   \qb, \qb, q2
    vqmovn.s32   d0, \qa
    vqmovn.s32   d1, \qb
    vqmovn.s16   d0, q0
    vqadd.s8     d0, d0, d6
.endm

@ -----------------------------------------------------------------------------
@ Helper macro: requantize one 8-lane s32 pair (qlo, qhi) using preloaded
@ q_blo, q_bhi, q_mlo, q_mhi, q_slo, q_shi, d_zp -> d_out (8 bytes).
@ -----------------------------------------------------------------------------
.macro REQUANT_8_PRE qlo, qhi, qblo, qbhi, qmlo, qmhi, qslo, qshi, dzp, dtmp_lo, dtmp_hi, qtmp, dout
    vqadd.s32    \qlo, \qlo, \qblo
    vqadd.s32    \qhi, \qhi, \qbhi
    vqrdmulh.s32 \qlo, \qlo, \qmlo
    vqrdmulh.s32 \qhi, \qhi, \qmhi
    vqrshl.s32   \qlo, \qlo, \qslo
    vqrshl.s32   \qhi, \qhi, \qshi
    vqmovn.s32   \dtmp_lo, \qlo
    vqmovn.s32   \dtmp_hi, \qhi
    vqmovn.s16   \dout, \qtmp
    vqadd.s8     \dout, \dout, \dzp
.endm

@ -----------------------------------------------------------------------------
@ K1a: k1a_pw_q7x8_2x4_neon (also used for K6c Conv1d with a_stride = Cin!)
@ struct K1Args {
@   +0  const i8 *a;        // [M, a_stride], a in [-128, 127]
@   +4  const i8 *w_pack;   // [N/4, K/16, 4, 16], w in [-127, 127] (q7)
@   +8  void     *out;      // i8[M, N] (or i32[M, N] when rq == NULL)
@   +12 u32 M;              // multiple of 2, >= 2
@   +16 u32 N;              // multiple of 4, >= 4
@   +20 u32 K;              // multiple of 16, >= 16
@   +24 u32 a_stride;       // bytes between consecutive rows of A
@   +28 const RequantParams *rq; // NULL => emit raw i32[M, N]
@ }
@ Outer loop N/4 (keeps 4*K weight panel L1D-hot across M rows!), inner loop M/2.
@ Overflow bound: 2 * (-128) * (-127) = +32,512 <= 32,767 (exact in s16!).
@ -----------------------------------------------------------------------------
    .global k1a_pw_q7x8_2x4_neon
    .type k1a_pw_q7x8_2x4_neon, %function
    .p2align 4
k1a_pw_q7x8_2x4_neon:
    push    {r4-r11, r12, lr}
    vpush   {d8-d15}
    mov     r11, r0                     @ args
    ldr     r4, [r11, #16]              @ N
    ldr     r5, [r11, #20]              @ K
    ldr     r6, [r11, #24]              @ a_stride
    ldr     r7, [r11, #4]               @ w_panel = w_pack
    mov     r8, #0                      @ nb = 0
.Lk1a_n_loop:
    ldr     r9, [r11, #0]               @ a_row = a
    ldr     r10, [r11, #12]             @ m_rem = M
    ldr     r12, [r11, #8]              @ out_base
    ldr     lr, [r11, #28]              @ rq
    cmp     lr, #0
    addne   r12, r12, r8                @ out_i8 + nb
    addeq   r12, r12, r8, lsl #2        @ out_i32 + nb*4
.Lk1a_m_loop:
    mov     r0, r9                      @ a0
    add     r1, r9, r6                  @ a1
    mov     r2, r7                      @ wp
    lsr     r3, r5, #4                  @ k_cnt = K / 16
    vmov.i32 q8, #0
    vmov.i32 q9, #0
    vmov.i32 q10, #0
    vmov.i32 q11, #0
    vmov.i32 q12, #0
    vmov.i32 q13, #0
    vmov.i32 q14, #0
    vmov.i32 q15, #0
    .p2align 3
.Lk1a_k_loop:
    pld     [r2, #256]
    vld1.8  {d0, d1}, [r0]!             @ A0[k..k+15]
    vld1.8  {d4, d5}, [r2]!             @ W0[k..k+15]
    vld1.8  {d2, d3}, [r1]!             @ A1[k..k+15]
    vld1.8  {d6, d7}, [r2]!             @ W1[k..k+15]
    vmull.s8 q4, d0, d4                 @ (0,0) lo
    vmull.s8 q5, d2, d4                 @ (1,0) lo
    vmull.s8 q6, d0, d6                 @ (0,1) lo
    vmull.s8 q7, d2, d6                 @ (1,1) lo
    vmlal.s8 q4, d1, d5                 @ (0,0) hi
    vmlal.s8 q5, d3, d5                 @ (1,0) hi
    vmlal.s8 q6, d1, d7                 @ (0,1) hi
    vmlal.s8 q7, d3, d7                 @ (1,1) hi
    vld1.8  {d4, d5}, [r2]!             @ W2[k..k+15]
    vld1.8  {d6, d7}, [r2]!             @ W3[k..k+15]
    vpadal.s16 q8, q4
    vpadal.s16 q9, q5
    vpadal.s16 q10, q6
    vpadal.s16 q11, q7
    vmull.s8 q4, d0, d4                 @ (0,2) lo
    vmull.s8 q5, d2, d4                 @ (1,2) lo
    vmull.s8 q6, d0, d6                 @ (0,3) lo
    vmull.s8 q7, d2, d6                 @ (1,3) lo
    vmlal.s8 q4, d1, d5                 @ (0,2) hi
    vmlal.s8 q5, d3, d5                 @ (1,2) hi
    vmlal.s8 q6, d1, d7                 @ (0,3) hi
    vmlal.s8 q7, d3, d7                 @ (1,3) hi
    pld     [r0, #128]
    pld     [r1, #128]
    vpadal.s16 q12, q4
    vpadal.s16 q13, q5
    vpadal.s16 q14, q6
    vpadal.s16 q15, q7
    subs    r3, r3, #1
    bne     .Lk1a_k_loop

    @ Horizontal reduce: row 0 = (q8,q10,q12,q14) -> q4; row 1 = (q9,q11,q13,q15) -> q5
    vpadd.i32 d16, d16, d17
    vpadd.i32 d20, d20, d21
    vpadd.i32 d24, d24, d25
    vpadd.i32 d28, d28, d29
    vpadd.i32 d18, d18, d19
    vpadd.i32 d22, d22, d23
    vpadd.i32 d26, d26, d27
    vpadd.i32 d30, d30, d31
    vpadd.i32 d8,  d16, d20             @ [r0c0, r0c1]
    vpadd.i32 d9,  d24, d28             @ [r0c2, r0c3]
    vpadd.i32 d10, d18, d22             @ [r1c0, r1c1]
    vpadd.i32 d11, d26, d30             @ [r1c2, r1c3]

    cmp     lr, #0
    beq     .Lk1a_store_s32
    lsl     r2, r8, #2
    REQUANT_2X4 q4, q5, lr, r2, r0, r1
    vst1.32 {d0[0]}, [r12]
    add     r0, r12, r4
    vst1.32 {d0[1]}, [r0]
    add     r12, r0, r4
    b       .Lk1a_m_next
.Lk1a_store_s32:
    vst1.32 {d8, d9}, [r12]
    add     r0, r12, r4, lsl #2
    vst1.32 {d10, d11}, [r0]
    add     r12, r0, r4, lsl #2
.Lk1a_m_next:
    add     r9, r9, r6, lsl #1
    subs    r10, r10, #2
    bne     .Lk1a_m_loop

    add     r7, r7, r5, lsl #2          @ w_panel += 4 * K
    add     r8, r8, #4
    cmp     r8, r4
    blo     .Lk1a_n_loop
    vpop    {d8-d15}
    pop     {r4-r11, r12, pc}
    .size k1a_pw_q7x8_2x4_neon, .-k1a_pw_q7x8_2x4_neon

@ -----------------------------------------------------------------------------
@ K2a: k2a_dw3x3_s8_s1_neon — NHWC 3x3 DWConv stride 1, 2-px wide, C % 8 == 0, W % 2 == 0.
@ struct K2Args {
@   +0  const i8 *in_pad;   // [H*s+pad, in_w, C]
@   +4  const i8 *w_pack;   // [C/8, 9, 8] (or [C/8, 25, 8] for 5x5), q7 in [-127, 127]
@   +8  i8       *out;      // [H, W, C]
@   +12 u32 H;
@   +16 u32 W;
@   +20 u32 C;
@   +24 u32 in_w;
@   +28 const RequantParams *rq;
@ }
@ Pins all 9 weights in d0..d8 across the entire (H, W) plane for each C=8 slice!
@ Sliding 2-col reuse: keeps (x, x+1) in d9..d14 (3 rows x 2 cols), loads only
@ 2 new cols per row = 6 vld1.8 {d} per 2 output pixels (3x fewer loads than naive 18!).
@ Registers:
@   d0..d8   = w00..w22 (pinned)
@   d9,d10   = r0[x], r0[x+1]
@   d11,d12  = r1[x], r1[x+1]
@   d13,d14  = r2[x], r2[x+1]
@   d15      = zp_out (pinned)
@   q8 (d16,d17) = new col loads (c2, c3)
@   q9 (d18,d19) = s16 temp0 / rq_lo
@   q10(d20,d21) = s16 temp1 / rq_hi
@   q11(d22,d23) = s16 temp2 / rq_scratch
@   q12,q13  = acc0 (px x) lo/hi s32
@   q14,q15  = acc1 (px x+1) lo/hi s32
@ -----------------------------------------------------------------------------
    .global k2a_dw3x3_s8_s1_neon
    .type k2a_dw3x3_s8_s1_neon, %function
    .p2align 4
k2a_dw3x3_s8_s1_neon:
    push    {r4-r11, r12, lr}
    vpush   {d8-d15}
    sub     sp, sp, #16
    mov     r11, r0
    ldr     r4, [r11, #20]              @ C
    ldr     r5, [r11, #24]              @ in_w
    mul     r5, r5, r4                  @ in_row_stride = in_w * C
    ldr     r6, [r11, #28]              @ rq
    ldr     r0, [r6, #12]
    vdup.8  d15, r0                     @ zp_out
    mov     r7, #0                      @ c = 0
.Lk2a_c_loop:
    @ Load 9 weights for c..c+7: w_pack + (c/8)*72 = w_pack + c*9
    ldr     r0, [r11, #4]
    add     r1, r7, r7, lsl #3          @ c * 9
    add     r0, r0, r1
    vld1.8  {d0, d1, d2, d3}, [r0]!
    vld1.8  {d4, d5, d6, d7}, [r0]!
    vld1.8  {d8}, [r0]
    @ Cache bias/mult/shift pointers for this c on stack
    ldr     r6, [r11, #28]
    lsl     r1, r7, #2
    ldr     r0, [r6, #0]
    add     r0, r0, r1
    str     r0, [sp, #0]                @ bias_c
    ldr     r0, [r6, #4]
    add     r0, r0, r1
    str     r0, [sp, #4]                @ mult_c
    ldr     r0, [r6, #8]
    add     r0, r0, r1
    str     r0, [sp, #8]                @ shift_c

    ldr     r8, [r11, #0]
    add     r8, r8, r7                  @ in_y = in_pad + c
    ldr     r9, [r11, #8]
    add     r9, r9, r7                  @ out_y = out + c
    ldr     r10, [r11, #12]             @ y_rem = H
.Lk2a_y_loop:
    mov     r0, r8                      @ p0
    add     r1, r0, r5                  @ p1
    add     r2, r1, r5                  @ p2
    mov     r3, r9                      @ op
    ldr     r12, [r11, #16]             @ x_rem = W
    @ Prime 2 columns (x=0, x=1)
    vld1.8  {d9},  [r0], r4
    vld1.8  {d10}, [r0], r4
    vld1.8  {d11}, [r1], r4
    vld1.8  {d12}, [r1], r4
    vld1.8  {d13}, [r2], r4
    vld1.8  {d14}, [r2], r4
    .p2align 3
.Lk2a_x_loop:
    pld     [r2, #128]
    @ Row 0: load c2, c3
    vld1.8  {d16}, [r0], r4             @ r0[x+2]
    vld1.8  {d17}, [r0], r4             @ r0[x+3]
    vmull.s8 q9,  d9,  d0               @ px0: r0c0*w00
    vmull.s8 q10, d10, d0               @ px1: r0c1*w00
    vmlal.s8 q9,  d10, d1               @ px0: +r0c1*w01
    vmlal.s8 q10, d16, d1               @ px1: +r0c2*w01
    @ Start acc with r0c2*w02 + r1c0*w10
    vmovl.s16 q12, d18
    vmovl.s16 q13, d19
    vmovl.s16 q14, d20
    vmovl.s16 q15, d21
    vmull.s8 q9,  d16, d2               @ px0: r0c2*w02
    vmull.s8 q10, d17, d2               @ px1: r0c3*w02
    vmov    d9,  d16                    @ slide r0
    vmov    d10, d17
    @ Row 1: load c2, c3
    vld1.8  {d16}, [r1], r4             @ r1[x+2]
    vld1.8  {d17}, [r1], r4             @ r1[x+3]
    vmlal.s8 q9,  d11, d3               @ px0: +r1c0*w10
    vmlal.s8 q10, d12, d3               @ px1: +r1c1*w10
    vaddw.s16 q12, q12, d18
    vaddw.s16 q13, q13, d19
    vaddw.s16 q14, q14, d20
    vaddw.s16 q15, q15, d21
    vmull.s8 q9,  d12, d4               @ px0: r1c1*w11
    vmull.s8 q10, d16, d4               @ px1: r1c2*w11
    vmlal.s8 q9,  d16, d5               @ px0: +r1c2*w12
    vmlal.s8 q10, d17, d5               @ px1: +r1c3*w12
    vmov    d11, d16                    @ slide r1
    vmov    d12, d17
    @ Row 2: load c2, c3
    vld1.8  {d16}, [r2], r4             @ r2[x+2]
    vld1.8  {d17}, [r2], r4             @ r2[x+3]
    vaddw.s16 q12, q12, d18
    vaddw.s16 q13, q13, d19
    vaddw.s16 q14, q14, d20
    vaddw.s16 q15, q15, d21
    vmull.s8 q9,  d13, d6               @ px0: r2c0*w20
    vmull.s8 q10, d14, d6               @ px1: r2c1*w20
    vmlal.s8 q9,  d14, d7               @ px0: +r2c1*w21
    vmlal.s8 q10, d16, d7               @ px1: +r2c2*w21
    vmull.s8 q11, d16, d8               @ px0: r2c2*w22
    vaddw.s16 q12, q12, d18
    vaddw.s16 q13, q13, d19
    vaddw.s16 q14, q14, d20
    vaddw.s16 q15, q15, d21
    vmull.s8 q9,  d17, d8               @ px1: r2c3*w22
    vmov    d13, d16                    @ slide r2
    vmov    d14, d17
    vaddw.s16 q12, q12, d22
    vaddw.s16 q13, q13, d23
    vaddw.s16 q14, q14, d18
    vaddw.s16 q15, q15, d19

    @ Requantize px0 (q12,q13) & px1 (q14,q15) using q8,q9,q10,q11 (keeps d0..d15 intact!)
    ldr     r6, [sp, #0]
    ldr     lr, [sp, #4]
    vld1.32 {d16, d17, d18, d19}, [r6]  @ q8,q9 = bias
    vld1.32 {d20, d21, d22, d23}, [lr]  @ q10,q11 = mult
    ldr     r6, [sp, #8]
    vqadd.s32 q12, q12, q8
    vqadd.s32 q13, q13, q9
    vqadd.s32 q14, q14, q8
    vqadd.s32 q15, q15, q9
    vld1.32 {d16, d17, d18, d19}, [r6]  @ q8,q9 = neg_shift
    vqrdmulh.s32 q12, q12, q10
    vqrdmulh.s32 q13, q13, q11
    vqrdmulh.s32 q14, q14, q10
    vqrdmulh.s32 q15, q15, q11
    vqrshl.s32 q12, q12, q8
    vqrshl.s32 q13, q13, q9
    vqrshl.s32 q14, q14, q8
    vqrshl.s32 q15, q15, q9
    vqmovn.s32 d16, q12
    vqmovn.s32 d17, q13
    vqmovn.s32 d18, q14
    vqmovn.s32 d19, q15
    vqmovn.s16 d16, q8
    vqmovn.s16 d17, q9
    vqadd.s8   d16, d16, d15
    vqadd.s8   d17, d17, d15
    vst1.8  {d16}, [r3], r4
    vst1.8  {d17}, [r3], r4
    subs    r12, r12, #2
    bne     .Lk2a_x_loop

    add     r8, r8, r5
    mov     r9, r3
    subs    r10, r10, #1
    bne     .Lk2a_y_loop

    add     r7, r7, #8
    cmp     r7, r4
    blo     .Lk2a_c_loop
    add     sp, sp, #16
    vpop    {d8-d15}
    pop     {r4-r11, r12, pc}
    .size k2a_dw3x3_s8_s1_neon, .-k2a_dw3x3_s8_s1_neon

@ -----------------------------------------------------------------------------
@ K2a-s2: k2a_dw3x3_s8_s2_neon — NHWC 3x3 DWConv stride 2, C % 8 == 0.
@ Pins all 9 weights in d0..d8 AND bias/mult/shift in q9..q14?
@ Keep d0..d8 = weights, d9 = zp, q5..q7 = bias/mult/shift (6 Q-regs? use q10..q15=6 Q-regs):
@ Actually: d0..d8 = w, d9 = zp, d10,d11,d12 = row inputs, q7 = s16 tmp, q8,q9 = acc,
@ q10,q11 = bias, q12,q13 = mult, q14,q15 = shift! Zero requant loads in inner loop!
@ -----------------------------------------------------------------------------
    .global k2a_dw3x3_s8_s2_neon
    .type k2a_dw3x3_s8_s2_neon, %function
    .p2align 4
k2a_dw3x3_s8_s2_neon:
    push    {r4-r11, r12, lr}
    vpush   {d8-d15}
    mov     r11, r0
    ldr     r4, [r11, #20]              @ C
    ldr     r5, [r11, #24]              @ in_w
    mul     r5, r5, r4                  @ in_row_stride
    ldr     r6, [r11, #28]              @ rq
    ldr     r0, [r6, #12]
    vdup.8  d9, r0
    mov     r7, #0
.Lk2s2_c_loop:
    ldr     r0, [r11, #4]
    add     r1, r7, r7, lsl #3
    add     r0, r0, r1
    vld1.8  {d0, d1, d2, d3}, [r0]!
    vld1.8  {d4, d5, d6, d7}, [r0]!
    vld1.8  {d8}, [r0]
    lsl     r1, r7, #2
    ldr     r0, [r6, #0]
    add     r0, r0, r1
    vld1.32 {d20, d21, d22, d23}, [r0]  @ q10,q11 = bias
    ldr     r0, [r6, #4]
    add     r0, r0, r1
    vld1.32 {d24, d25, d26, d27}, [r0]  @ q12,q13 = mult
    ldr     r0, [r6, #8]
    add     r0, r0, r1
    vld1.32 {d28, d29, d30, d31}, [r0]  @ q14,q15 = shift
    ldr     r8, [r11, #0]
    add     r8, r8, r7
    ldr     r9, [r11, #8]
    add     r9, r9, r7
    ldr     r10, [r11, #12]
.Lk2s2_y_loop:
    mov     r0, r8
    add     r1, r0, r5
    add     r2, r1, r5
    mov     r3, r9
    ldr     r12, [r11, #16]
    .p2align 3
.Lk2s2_x_loop:
    pld     [r2, #128]
    vld1.8  {d10}, [r0], r4
    vld1.8  {d11}, [r0], r4
    vld1.8  {d12}, [r0]
    vld1.8  {d13}, [r1], r4
    vmull.s8 q7, d10, d0
    vmlal.s8 q7, d11, d1
    vmovl.s16 q8, d14
    vmovl.s16 q9, d15
    vmull.s8 q7, d12, d2
    vld1.8  {d10}, [r1], r4
    vld1.8  {d11}, [r1]
    vmlal.s8 q7, d13, d3
    vaddw.s16 q8, q8, d14
    vaddw.s16 q9, q9, d15
    vmull.s8 q7, d10, d4
    vld1.8  {d12}, [r2], r4
    vld1.8  {d13}, [r2], r4
    vmlal.s8 q7, d11, d5
    vld1.8  {d10}, [r2]
    vaddw.s16 q8, q8, d14
    vaddw.s16 q9, q9, d15
    vmull.s8 q7, d12, d6
    vmlal.s8 q7, d13, d7
    vaddw.s16 q8, q8, d14
    vaddw.s16 q9, q9, d15
    vmull.s8 q7, d10, d8
    vaddw.s16 q8, q8, d14
    vaddw.s16 q9, q9, d15
    REQUANT_8_PRE q8, q9, q10, q11, q12, q13, q14, q15, d9, d14, d15, q7, d14
    vst1.8  {d14}, [r3], r4
    subs    r12, r12, #1
    bne     .Lk2s2_x_loop
    add     r8, r8, r5, lsl #1
    mov     r9, r3
    subs    r10, r10, #1
    bne     .Lk2s2_y_loop
    add     r7, r7, #8
    cmp     r7, r4
    blo     .Lk2s2_c_loop
    vpop    {d8-d15}
    pop     {r4-r11, r12, pc}
    .size k2a_dw3x3_s8_s2_neon, .-k2a_dw3x3_s8_s2_neon

@ -----------------------------------------------------------------------------
@ K2b: k2b_dw5x5_s8_s1_neon — NHWC 5x5 DWConv stride 1, 2-px wide, C % 8 == 0, W % 2 == 0.
@ Same K2Args, w_pack[C/8, 25, 8]. Reuses 4 overlapping cols/row (6 loads/row vs 10).
@ -----------------------------------------------------------------------------
    .global k2b_dw5x5_s8_s1_neon
    .type k2b_dw5x5_s8_s1_neon, %function
    .p2align 4
k2b_dw5x5_s8_s1_neon:
    push    {r4-r11, r12, lr}
    vpush   {d8-d15}
    sub     sp, sp, #24
    mov     r11, r0
    ldr     r4, [r11, #20]              @ C
    ldr     r5, [r11, #24]              @ in_w
    mul     r5, r5, r4                  @ in_row_stride
    ldr     r6, [r11, #28]
    ldr     r0, [r6, #12]
    vdup.8  d15, r0                     @ zp_out
    mov     r7, #0                      @ c
.Lk2b_c_loop:
    ldr     r0, [r11, #4]
    mov     r1, #25
    mla     r0, r7, r1, r0              @ w_pack + c*25
    str     r0, [sp, #12]               @ w_c
    ldr     r6, [r11, #28]
    lsl     r1, r7, #2
    ldr     r0, [r6, #0]
    add     r0, r0, r1
    str     r0, [sp, #0]
    ldr     r0, [r6, #4]
    add     r0, r0, r1
    str     r0, [sp, #4]
    ldr     r0, [r6, #8]
    add     r0, r0, r1
    str     r0, [sp, #8]

    ldr     r8, [r11, #0]
    add     r8, r8, r7
    ldr     r9, [r11, #8]
    add     r9, r9, r7
    ldr     r10, [r11, #12]             @ y_rem
.Lk2b_y_loop:
    mov     r6, r8                      @ px_base
    mov     r3, r9                      @ op
    ldr     r12, [r11, #16]             @ x_rem
.Lk2b_x_loop:
    mov     r0, r6                      @ row_ptr
    ldr     r1, [sp, #12]               @ wp
    mov     lr, #5                      @ ky = 5
    vmov.i32 q12, #0
    vmov.i32 q13, #0
    vmov.i32 q14, #0
    vmov.i32 q15, #0
    pld     [r6, #192]
.Lk2b_ky_loop:
    mov     r2, r0
    vld1.8  {d0, d1, d2, d3}, [r1]!     @ w0..w3
    vld1.8  {d4}, [r1]!                 @ w4
    vld1.8  {d6},  [r2], r4             @ x0
    vld1.8  {d7},  [r2], r4             @ x1
    vld1.8  {d8},  [r2], r4             @ x2
    vld1.8  {d9},  [r2], r4             @ x3
    vld1.8  {d10}, [r2], r4             @ x4
    vld1.8  {d11}, [r2]                 @ x5
    vmull.s8 q8, d6, d0
    vmull.s8 q9, d7, d0
    vmlal.s8 q8, d7, d1
    vmlal.s8 q9, d8, d1
    vmull.s8 q10, d8, d2
    vmull.s8 q11, d9, d2
    vmlal.s8 q10, d9, d3
    vmlal.s8 q11, d10, d3
    vaddw.s16 q12, q12, d16
    vaddw.s16 q13, q13, d17
    vaddw.s16 q14, q14, d18
    vaddw.s16 q15, q15, d19
    vmull.s8 q8, d10, d4
    vmull.s8 q9, d11, d4
    vaddw.s16 q12, q12, d20
    vaddw.s16 q13, q13, d21
    vaddw.s16 q14, q14, d22
    vaddw.s16 q15, q15, d23
    vaddw.s16 q12, q12, d16
    vaddw.s16 q13, q13, d17
    vaddw.s16 q14, q14, d18
    vaddw.s16 q15, q15, d19
    add     r0, r0, r5
    subs    lr, lr, #1
    bne     .Lk2b_ky_loop

    ldr     r0, [sp, #0]
    ldr     r1, [sp, #4]
    ldr     r2, [sp, #8]
    vld1.32 {d0, d1, d2, d3}, [r0]
    vld1.32 {d4, d5, d6, d7}, [r1]
    vld1.32 {d8, d9, d10, d11}, [r2]
    REQUANT_8_PRE q12, q13, q0, q1, q2, q3, q4, q5, d15, d16, d17, q8, d16
    vst1.8  {d16}, [r3], r4
    REQUANT_8_PRE q14, q15, q0, q1, q2, q3, q4, q5, d15, d16, d17, q8, d16
    vst1.8  {d16}, [r3], r4
    add     r6, r6, r4, lsl #1
    subs    r12, r12, #2
    bne     .Lk2b_x_loop

    add     r8, r8, r5
    mov     r9, r3
    subs    r10, r10, #1
    bne     .Lk2b_y_loop

    add     r7, r7, #8
    cmp     r7, r4
    blo     .Lk2b_c_loop
    add     sp, sp, #24
    vpop    {d8-d15}
    pop     {r4-r11, r12, pc}
    .size k2b_dw5x5_s8_s1_neon, .-k2b_dw5x5_s8_s1_neon

@ -----------------------------------------------------------------------------
@ K3b/c Winograd F(2x2, 3x3) input transform: V = B^T d B (8 channels/iter).
@ struct WinoInArgs {
@   +0  const i8 *in_pad;   // [H+2, W+2, Cin]
@   +4  void     *v_out;    // [16, T, Cin] (i16 if quant_s8==0, i8 if quant_s8==1)
@   +8  u32 H;              // even
@   +12 u32 W;              // even
@   +16 u32 Cin;            // multiple of 8
@   +20 u32 plane_stride;   // bytes between planes (T*Cin*2 or T*Cin)
@   +24 u32 quant_s8;       // 0 => exact s16, 1 => vqrshrn.s16 #2 -> s8
@ }
@ -----------------------------------------------------------------------------
.macro WINO_BT_ROW d_c0, d_c1, d_c2, d_c3, q_o0, q_o1, q_o2, q_o3
    vsubl.s8 \q_o0, \d_c0, \d_c2
    vaddl.s8 \q_o1, \d_c1, \d_c2
    vsubl.s8 \q_o2, \d_c2, \d_c1
    vsubl.s8 \q_o3, \d_c1, \d_c3
.endm

    .global k3_wino_in_neon
    .type k3_wino_in_neon, %function
    .p2align 4
k3_wino_in_neon:
    push    {r4-r11, r12, lr}
    vpush   {d8-d15}
    sub     sp, sp, #80                 @ 64B temp for row0 (4 Q-regs) + 16B locals
    mov     r11, r0
    ldr     r4, [r11, #16]              @ Cin
    ldr     r5, [r11, #12]              @ W
    add     r0, r5, #2
    mul     r6, r0, r4                  @ in_row_stride
    ldr     r7, [r11, #20]              @ plane_stride
    ldr     r8, [r11, #24]              @ quant_s8
    ldr     r9, [r11, #4]               @ v_tile_ptr
    mov     r0, #0
    str     r0, [sp, #64]               @ ty = 0
.Lwi_ty:
    mov     r0, #0
    str     r0, [sp, #68]               @ tx = 0
.Lwi_tx:
    ldr     r0, [sp, #64]
    ldr     r1, [sp, #68]
    ldr     r10, [r11, #0]
    mla     r10, r0, r6, r10
    mla     r10, r1, r4, r10            @ tile_in = in_pad + ty*row_s + tx*Cin
    mov     r12, r4                     @ c_rem = Cin
.Lwi_c:
    @ Row 0 -> d B -> store 4 Q-regs to [sp, #0..63]
    mov     r0, r10
    vld1.8  {d0}, [r0], r4
    vld1.8  {d1}, [r0], r4
    vld1.8  {d2}, [r0], r4
    vld1.8  {d3}, [r0]
    WINO_BT_ROW d0, d1, d2, d3, q4, q5, q6, q7
    mov     r1, sp
    vst1.16 {d8, d9, d10, d11}, [r1]!
    vst1.16 {d12, d13, d14, d15}, [r1]
    @ Row 1 -> q4..q7
    add     r0, r10, r6
    vld1.8  {d0}, [r0], r4
    vld1.8  {d1}, [r0], r4
    vld1.8  {d2}, [r0], r4
    vld1.8  {d3}, [r0]
    WINO_BT_ROW d0, d1, d2, d3, q4, q5, q6, q7
    @ Row 2 -> q8..q11
    add     r0, r10, r6, lsl #1
    vld1.8  {d0}, [r0], r4
    vld1.8  {d1}, [r0], r4
    vld1.8  {d2}, [r0], r4
    vld1.8  {d3}, [r0]
    WINO_BT_ROW d0, d1, d2, d3, q8, q9, q10, q11
    @ Row 3 -> q12..q15
    add     r0, r10, r6
    add     r0, r0, r6, lsl #1
    vld1.8  {d0}, [r0], r4
    vld1.8  {d1}, [r0], r4
    vld1.8  {d2}, [r0], r4
    vld1.8  {d3}, [r0]
    WINO_BT_ROW d0, d1, d2, d3, q12, q13, q14, q15

    mov     r2, r9                      @ vp = v_tile_ptr
    @ V row 0 = t0 - t2 (load t0 into q0..q3)
    mov     r1, sp
    vld1.16 {d0, d1, d2, d3}, [r1]!
    vld1.16 {d4, d5, d6, d7}, [r1]
    vsub.s16 q0, q0, q8
    vsub.s16 q1, q1, q9
    vsub.s16 q2, q2, q10
    vsub.s16 q3, q3, q11
    cmp     r8, #0
    bne     .Lwi_store_s8
    vst1.16 {d0, d1}, [r2], r7
    vst1.16 {d2, d3}, [r2], r7
    vst1.16 {d4, d5}, [r2], r7
    vst1.16 {d6, d7}, [r2], r7
    @ V row 1 = t1 + t2
    vadd.s16 q0, q4, q8
    vadd.s16 q1, q5, q9
    vadd.s16 q2, q6, q10
    vadd.s16 q3, q7, q11
    vst1.16 {d0, d1}, [r2], r7
    vst1.16 {d2, d3}, [r2], r7
    vst1.16 {d4, d5}, [r2], r7
    vst1.16 {d6, d7}, [r2], r7
    @ V row 2 = t2 - t1
    vsub.s16 q0, q8, q4
    vsub.s16 q1, q9, q5
    vsub.s16 q2, q10, q6
    vsub.s16 q3, q11, q7
    vst1.16 {d0, d1}, [r2], r7
    vst1.16 {d2, d3}, [r2], r7
    vst1.16 {d4, d5}, [r2], r7
    vst1.16 {d6, d7}, [r2], r7
    @ V row 3 = t1 - t3
    vsub.s16 q0, q4, q12
    vsub.s16 q1, q5, q13
    vsub.s16 q2, q6, q14
    vsub.s16 q3, q7, q15
    vst1.16 {d0, d1}, [r2], r7
    vst1.16 {d2, d3}, [r2], r7
    vst1.16 {d4, d5}, [r2], r7
    vst1.16 {d6, d7}, [r2]
    add     r9, r9, #16
    b       .Lwi_c_next
.Lwi_store_s8:
    vqrshrn.s16 d0, q0, #2
    vqrshrn.s16 d1, q1, #2
    vqrshrn.s16 d2, q2, #2
    vqrshrn.s16 d3, q3, #2
    vst1.8  {d0}, [r2], r7
    vst1.8  {d1}, [r2], r7
    vst1.8  {d2}, [r2], r7
    vst1.8  {d3}, [r2], r7
    vadd.s16 q0, q4, q8
    vadd.s16 q1, q5, q9
    vadd.s16 q2, q6, q10
    vadd.s16 q3, q7, q11
    vqrshrn.s16 d0, q0, #2
    vqrshrn.s16 d1, q1, #2
    vqrshrn.s16 d2, q2, #2
    vqrshrn.s16 d3, q3, #2
    vst1.8  {d0}, [r2], r7
    vst1.8  {d1}, [r2], r7
    vst1.8  {d2}, [r2], r7
    vst1.8  {d3}, [r2], r7
    vsub.s16 q0, q8, q4
    vsub.s16 q1, q9, q5
    vsub.s16 q2, q10, q6
    vsub.s16 q3, q11, q7
    vqrshrn.s16 d0, q0, #2
    vqrshrn.s16 d1, q1, #2
    vqrshrn.s16 d2, q2, #2
    vqrshrn.s16 d3, q3, #2
    vst1.8  {d0}, [r2], r7
    vst1.8  {d1}, [r2], r7
    vst1.8  {d2}, [r2], r7
    vst1.8  {d3}, [r2], r7
    vsub.s16 q0, q4, q12
    vsub.s16 q1, q5, q13
    vsub.s16 q2, q6, q14
    vsub.s16 q3, q7, q15
    vqrshrn.s16 d0, q0, #2
    vqrshrn.s16 d1, q1, #2
    vqrshrn.s16 d2, q2, #2
    vqrshrn.s16 d3, q3, #2
    vst1.8  {d0}, [r2], r7
    vst1.8  {d1}, [r2], r7
    vst1.8  {d2}, [r2], r7
    vst1.8  {d3}, [r2]
    add     r9, r9, #8
.Lwi_c_next:
    add     r10, r10, #8
    subs    r12, r12, #8
    bne     .Lwi_c

    ldr     r0, [sp, #68]
    add     r0, r0, #2
    str     r0, [sp, #68]
    cmp     r0, r5
    blo     .Lwi_tx
    ldr     r0, [sp, #64]
    add     r0, r0, #2
    str     r0, [sp, #64]
    ldr     r1, [r11, #8]
    cmp     r0, r1
    blo     .Lwi_ty

    add     sp, sp, #80
    vpop    {d8-d15}
    pop     {r4-r11, r12, pc}
    .size k3_wino_in_neon, .-k3_wino_in_neon

@ -----------------------------------------------------------------------------
@ K3b/c: k3_wino_out_neon — Y = (A^T M A) << shift + fused bias/requant -> s8.
@ struct WinoOutArgs {
@   +0  const i32 *m_in;    // [16, T, Cout]
@   +4  i8        *out;     // [H, W, Cout]
@   +8  u32 H;
@   +12 u32 W;
@   +16 u32 Cout;           // multiple of 4
@   +20 u32 plane_stride;   // T * Cout * 4 bytes
@   +24 i32 shift;          // -2 for exact K3b, +3 for quantized K3c
@   +28 const RequantParams *rq;
@ }
@ -----------------------------------------------------------------------------
    .global k3_wino_out_neon
    .type k3_wino_out_neon, %function
    .p2align 4
k3_wino_out_neon:
    push    {r4-r11, r12, lr}
    vpush   {d8-d15}
    sub     sp, sp, #16
    mov     r11, r0
    ldr     r4, [r11, #16]              @ Cout
    ldr     r5, [r11, #12]              @ W
    mul     r6, r5, r4                  @ out_row_stride = W * Cout
    ldr     r7, [r11, #20]              @ plane_stride
    ldr     r9, [r11, #0]               @ m_tile_ptr
    ldr     r0, [r11, #24]
    vdup.32 q15, r0                     @ shift (-2 or +3)
    mov     r0, #0
    str     r0, [sp, #0]                @ ty
.Lwo_ty:
    mov     r0, #0
    str     r0, [sp, #4]                @ tx
.Lwo_tx:
    ldr     r0, [sp, #0]
    ldr     r1, [sp, #4]
    ldr     r10, [r11, #4]
    mla     r10, r0, r6, r10
    mla     r10, r1, r4, r10            @ out_tile
    mov     r8, #0                      @ co = 0
.Lwo_c:
    mov     r2, r9
    @ Load m row 0 (q0..q3), row 1 (q4..q7), row 2 (q8..q11)
    vld1.32 {d0, d1},   [r2], r7
    vld1.32 {d2, d3},   [r2], r7
    vld1.32 {d4, d5},   [r2], r7
    vld1.32 {d6, d7},   [r2], r7
    vld1.32 {d8, d9},   [r2], r7
    vld1.32 {d10, d11}, [r2], r7
    vld1.32 {d12, d13}, [r2], r7
    vld1.32 {d14, d15}, [r2], r7
    vld1.32 {d16, d17}, [r2], r7
    vld1.32 {d18, d19}, [r2], r7
    vld1.32 {d20, d21}, [r2], r7
    vld1.32 {d22, d23}, [r2], r7
    @ at0 = m0 + m1 + m2 (into q0..q3); at1 = m1 - m2 (into q4..q7)
    vadd.s32 q0, q0, q4
    vadd.s32 q1, q1, q5
    vadd.s32 q2, q2, q6
    vadd.s32 q3, q3, q7
    vadd.s32 q0, q0, q8
    vadd.s32 q1, q1, q9
    vadd.s32 q2, q2, q10
    vadd.s32 q3, q3, q11
    vsub.s32 q4, q4, q8
    vsub.s32 q5, q5, q9
    vsub.s32 q6, q6, q10
    vsub.s32 q7, q7, q11
    @ Load m row 3 (q8..q11) and subtract from at1
    vld1.32 {d16, d17}, [r2], r7
    vld1.32 {d18, d19}, [r2], r7
    vld1.32 {d20, d21}, [r2], r7
    vld1.32 {d22, d23}, [r2]
    vsub.s32 q4, q4, q8
    vsub.s32 q5, q5, q9
    vsub.s32 q6, q6, q10
    vsub.s32 q7, q7, q11
    @ y00=at0[0]+at0[1]+at0[2], y01=at0[1]-at0[2]-at0[3]
    vadd.s32 q8, q0, q1
    vadd.s32 q8, q8, q2
    vsub.s32 q9, q1, q2
    vsub.s32 q9, q9, q3
    vadd.s32 q10, q4, q5
    vadd.s32 q10, q10, q6
    vsub.s32 q11, q5, q6
    vsub.s32 q11, q11, q7
    vshl.s32 q8,  q8,  q15
    vshl.s32 q9,  q9,  q15
    vshl.s32 q10, q10, q15
    vshl.s32 q11, q11, q15
    @ Requantize all 4 output pixels (y00,y01,y10,y11)
    ldr     lr, [r11, #28]
    lsl     r2, r8, #2
    REQUANT_2X4 q8, q9, lr, r2, r0, r1
    add     r12, r10, r8
    vst1.32 {d0[0]}, [r12]
    add     r3, r12, r4
    vst1.32 {d0[1]}, [r3]
    REQUANT_2X4 q10, q11, lr, r2, r0, r1
    add     r12, r12, r6
    vst1.32 {d0[0]}, [r12]
    add     r3, r12, r4
    vst1.32 {d0[1]}, [r3]

    add     r9, r9, #16
    add     r8, r8, #4
    cmp     r8, r4
    blo     .Lwo_c

    ldr     r0, [sp, #4]
    add     r0, r0, #2
    str     r0, [sp, #4]
    cmp     r0, r5
    blo     .Lwo_tx
    ldr     r0, [sp, #0]
    add     r0, r0, #2
    str     r0, [sp, #0]
    ldr     r1, [r11, #8]
    cmp     r0, r1
    blo     .Lwo_ty

    add     sp, sp, #16
    vpop    {d8-d15}
    pop     {r4-r11, r12, pc}
    .size k3_wino_out_neon, .-k3_wino_out_neon

@ =============================================================================
@ K4b / K4c: w4a8 4x2 exact s32 (30-step s16 accumulation: 30*8*128 = 30,720 <= 32,767!)
@   use_vtbl=1 (K4b): vtbl.8 16-entry INT4/NF4 codebook dequant (lut16 in [-8, 7])
@   use_vtbl=0 (K4c): linear signed INT4 shift-unpack (lo=sign_ext(b&0xf), hi=b>>4)
@ struct K4Args {
@   +0  const i8 *a;        // [M, K]
@   +4  const u8 *w_pack;   // [N/2, K] (lo=col 0, hi=col 1; 0.5 B/weight!)
@   +8  const i8 *lut16;    // [16] in [-8, 7] (used by K4b)
@   +12 i8       *out;      // [M, N]
@   +16 u32 M;              // multiple of 4
@   +20 u32 N;              // multiple of 2
@   +24 u32 K;              // multiple of 8 (arbitrary K; flushes every 240!)
@   +28 const RequantParams *rq;
@ }
@ =============================================================================
.macro DEFINE_K4_4X2 name, use_vtbl
    .global \name
    .type \name, %function
    .p2align 4
\name:
    push    {r4-r11, r12, lr}
    vpush   {d8-d15}
    sub     sp, sp, #48                 @ [0..31] s32 acc[8], [32] out_ptr, [36] w_panel, [40] k_rem
    mov     r11, r0
    ldr     r4, [r11, #20]              @ N
    ldr     r5, [r11, #24]              @ K
    ldr     r7, [r11, #4]               @ w_panel
    mov     r8, #0                      @ nb
.L\name\()_n:
    str     r7, [sp, #36]
    ldr     r9, [r11, #0]               @ a_row
    ldr     r10, [r11, #16]             @ m_rem
    ldr     r0, [r11, #12]
    add     r0, r0, r8
    str     r0, [sp, #32]               @ out_ptr
.L\name\()_m:
    mov     r0, r9
    add     r1, r0, r5
    add     r2, r1, r5
    add     r3, r2, r5
    ldr     r12, [sp, #36]              @ wp
    lsr     r6, r5, #3                  @ total steps of 8
    vmov.i32 q0, #0
    vmov.i32 q1, #0
    mov     lr, sp
    vst1.32 {d0, d1, d2, d3}, [lr]      @ zero s32[8] on stack (only needed for K>240, unified)
.if \use_vtbl
    ldr     lr, [r11, #8]
    vld1.8  {d10, d11}, [lr]            @ 16-entry INT4/NF4 codebook (pinned!)
    vmov.i8 d7, #0x0f
.endif
.L\name\()_chunk:
    cmp     r6, #30
    movhi   lr, #30
    movls   lr, r6
    sub     r6, r6, lr
    vmov.i16 q8, #0
    vmov.i16 q9, #0
    vmov.i16 q10, #0
    vmov.i16 q11, #0
    vmov.i16 q12, #0
    vmov.i16 q13, #0
    vmov.i16 q14, #0
    vmov.i16 q15, #0
    .p2align 3
.L\name\()_k:
    pld     [r12, #192]
    vld1.8  {d4}, [r12]!                @ 16 INT4 weights (8B)
    vld1.8  {d0}, [r0]!
    vld1.8  {d1}, [r1]!
    vld1.8  {d2}, [r2]!
    vld1.8  {d3}, [r3]!
.if \use_vtbl
    vand    d5, d4, d7
    vshr.u8 d6, d4, #4
    vtbl.8  d5, {d10, d11}, d5
    vtbl.8  d6, {d10, d11}, d6
.else
    vshl.i8 d5, d4, #4
    vshr.s8 d6, d4, #4
    vshr.s8 d5, d5, #4
.endif
    vmlal.s8 q8,  d0, d5                @ r0 c0
    vmlal.s8 q9,  d0, d6                @ r0 c1
    vmlal.s8 q10, d1, d5                @ r1 c0
    vmlal.s8 q11, d1, d6                @ r1 c1
    vmlal.s8 q12, d2, d5                @ r2 c0
    vmlal.s8 q13, d2, d6                @ r2 c1
    vmlal.s8 q14, d3, d5                @ r3 c0
    vmlal.s8 q15, d3, d6                @ r3 c1
    subs    lr, lr, #1
    bne     .L\name\()_k

    @ Reduce 8 s16 Q-regs -> 8 s32 scalars in q6=[r0c0,r0c1,r1c0,r1c1], q7=[r2c0,r2c1,r3c0,r3c1]
    vpaddl.s16 q8,  q8
    vpaddl.s16 q9,  q9
    vpaddl.s16 q10, q10
    vpaddl.s16 q11, q11
    vpaddl.s16 q12, q12
    vpaddl.s16 q13, q13
    vpaddl.s16 q14, q14
    vpaddl.s16 q15, q15
    vpadd.i32 d16, d16, d17
    vpadd.i32 d18, d18, d19
    vpadd.i32 d20, d20, d21
    vpadd.i32 d22, d22, d23
    vpadd.i32 d24, d24, d25
    vpadd.i32 d26, d26, d27
    vpadd.i32 d28, d28, d29
    vpadd.i32 d30, d30, d31
    vpadd.i32 d12, d16, d18             @ [r0c0, r0c1]
    vpadd.i32 d13, d20, d22             @ [r1c0, r1c1]
    vpadd.i32 d14, d24, d26             @ [r2c0, r2c1]
    vpadd.i32 d15, d28, d30             @ [r3c0, r3c1]
    mov     lr, sp
    vld1.32 {d0, d1, d2, d3}, [lr]
    vadd.s32 q6, q6, q0
    vadd.s32 q7, q7, q1
    cmp     r6, #0
    beq     .L\name\()_rq
    vst1.32 {d12, d13, d14, d15}, [lr]
    b       .L\name\()_chunk

.L\name\()_rq:
    @ Requantize q6=[r0c0,r0c1,r1c0,r1c1], q7=[r2c0,r2c1,r3c0,r3c1] with replicated [c0,c1,c0,c1]
    ldr     lr, [r11, #28]
    lsl     r3, r8, #2
    ldr     r0, [lr, #0]
    ldr     r1, [lr, #4]
    ldr     r2, [lr, #8]
    add     r0, r0, r3
    add     r1, r1, r3
    add     r2, r2, r3
    vld1.32 {d0}, [r0]
    vld1.32 {d2}, [r1]
    vld1.32 {d4}, [r2]
    vmov    d1, d0
    vmov    d3, d2
    vmov    d5, d4
    ldr     r0, [lr, #12]
    vdup.8  d6, r0
    vqadd.s32    q6, q6, q0
    vqadd.s32    q7, q7, q0
    vqrdmulh.s32 q6, q6, q1
    vqrdmulh.s32 q7, q7, q1
    vqrshl.s32   q6, q6, q2
    vqrshl.s32   q7, q7, q2
    vqmovn.s32   d0, q6
    vqmovn.s32   d1, q7
    vqmovn.s16   d0, q0
    vqadd.s8     d0, d0, d6
    ldr     r12, [sp, #32]
    vst1.16 {d0[0]}, [r12], r4
    vst1.16 {d0[1]}, [r12], r4
    vst1.16 {d0[2]}, [r12], r4
    vst1.16 {d0[3]}, [r12], r4
    str     r12, [sp, #32]

    add     r9, r9, r5, lsl #2
    subs    r10, r10, #4
    bne     .L\name\()_m

    ldr     r7, [sp, #36]
    add     r7, r7, r5                  @ w_panel += K bytes (2 cols * K / 2)
    add     r8, r8, #2
    cmp     r8, r4
    blo     .L\name\()_n
    add     sp, sp, #48
    vpop    {d8-d15}
    pop     {r4-r11, r12, pc}
    .size \name, .-\name
.endm

DEFINE_K4_4X2 k4b_w4a8_vtbl_dequant_4x2_neon, 1
DEFINE_K4_4X2 k4c_w4a8_unpack_4x2_neon, 0

@ =============================================================================
@ K5b: Ternary TL2 g=3 mirror-symmetric s8-LUT (1.667 bpw = 5 B / 24 weights!)
@ 100% multiply-free LUT build + vtbl.8 + 1's-complement veor + pre-folded sgn_cnt!
@ struct K5bLutArgs {
@   +0  const i8 *a_pad;    // [M, G*3]
@   +4  i8       *lut_out;  // [M, G, 16]
@   +8  u8       *shifts;   // [M], output shift in {0, 1, 2}
@   +12 u32 M;
@   +16 u32 G;
@ }
@ =============================================================================
    .global k5b_tl2_lut_build_neon
    .type k5b_tl2_lut_build_neon, %function
    .p2align 4
k5b_tl2_lut_build_neon:
    push    {r4-r9}
    vpush   {d8-d15}
    ldr     r4, [r0, #0]                @ a_pad
    ldr     r5, [r0, #4]                @ lut_out
    ldr     r6, [r0, #8]                @ shifts
    ldr     r7, [r0, #12]               @ M
    ldr     r8, [r0, #16]               @ G
    add     r9, r8, r8, lsl #1          @ Kp = 3 * G
    adr     r0, .Lk5b_masks
    vld1.8  {d16, d17, d18, d19}, [r0]! @ p0_lo, n0_lo, p0_hi, n0_hi
    vld1.8  {d20, d21, d22, d23}, [r0]! @ p1_lo, n1_lo, p1_hi, p2_lo
    vld1.8  {d24}, [r0]                 @ p2_hi (note n1_hi=0, n2_lo=0, n2_hi=0!)
.Lk5bl_m:
    @ Pass 1: exact max(|a|) over Kp bytes (vabs.s8(-128)=0x80=128 as u8!)
    mov     r0, r4
    mov     r1, r9
    vmov.u8 d0, #0
    cmp     r1, #8
    blo     .Lk5bl_mx_tail_init
.Lk5bl_mx8:
    vld1.8  {d1}, [r0]!
    vabs.s8 d1, d1
    vmax.u8 d0, d0, d1
    sub     r1, r1, #8
    cmp     r1, #8
    bhs     .Lk5bl_mx8
.Lk5bl_mx_tail_init:
    vpmax.u8 d0, d0, d0
    vpmax.u8 d0, d0, d0
    vpmax.u8 d0, d0, d0
    vmov.u8  r2, d0[0]
    cmp     r1, #0
    beq     .Lk5bl_mx_done
.Lk5bl_mx1:
    ldrsb   r3, [r0], #1
    cmp     r3, #0
    rsblt   r3, r3, #0
    cmp     r3, r2
    movhi   r2, r3
    subs    r1, r1, #1
    bne     .Lk5bl_mx1
.Lk5bl_mx_done:
    mov     r3, #2
    cmp     r2, #84
    movls   r3, #1
    cmp     r2, #42
    movls   r3, #0
    strb    r3, [r6], #1
    rsb     r3, r3, #0                  @ neg_shift in {-2, -1, 0}
    vdup.16 q13, r3

    @ Pass 2: build G x 16-entry canonical LUTs (multiply-free!)
    mov     r1, r8
    .p2align 3
.Lk5bl_g:
    pld     [r4, #128]
    vld1.8  {d0[]}, [r4]!               @ x0
    vld1.8  {d1[]}, [r4]!               @ x1
    vld1.8  {d2[]}, [r4]!               @ x2
    vand    d3, d0, d16                 @ +x0 lo
    vand    d4, d0, d17                 @ -x0 lo
    vand    d5, d0, d18                 @ +x0 hi
    vand    d6, d0, d19                 @ -x0 hi
    vsubl.s8 q14, d3, d4                @ lo = c0*x0
    vsubl.s8 q15, d5, d6                @ hi = c0*x0
    vand    d3, d1, d20                 @ +x1 lo
    vand    d4, d1, d21                 @ -x1 lo
    vand    d5, d1, d22                 @ +x1 hi
    vand    d6, d2, d23                 @ +x2 lo
    vand    d7, d2, d24                 @ +x2 hi
    vaddw.s8 q14, q14, d3
    vaddw.s8 q15, q15, d5
    vsubw.s8 q14, q14, d4
    vaddw.s8 q15, q15, d7
    vaddw.s8 q14, q14, d6
    vqrshl.s16 q14, q14, q13
    vqrshl.s16 q15, q15, q13
    vqmovn.s16 d8, q14
    vqmovn.s16 d9, q15
    vst1.8  {d8, d9}, [r5]!
    subs    r1, r1, #1
    bne     .Lk5bl_g

    subs    r7, r7, #1
    bne     .Lk5bl_m
    vpop    {d8-d15}
    pop     {r4-r9}
    bx      lr
    .p2align 3
.Lk5b_masks:
    @ lo idx 0..7: C0={0,1,-1,0,1,-1,0,1}, C1={0,0,1,1,1,-1,-1,-1}, C2={0,0,0,0,0,1,1,1}
    @ hi idx 8..15: C0={-1,0,1,-1,0,1,0,0}, C1={0,0,0,1,1,1,0,0}, C2={1,1,1,1,1,1,0,0}
    .byte 0x00,0xff,0x00,0x00,0xff,0x00,0x00,0xff @ p0_lo
    .byte 0x00,0x00,0xff,0x00,0x00,0xff,0x00,0x00 @ n0_lo
    .byte 0x00,0x00,0xff,0x00,0x00,0xff,0x00,0x00 @ p0_hi
    .byte 0xff,0x00,0x00,0xff,0x00,0x00,0x00,0x00 @ n0_hi
    .byte 0x00,0x00,0xff,0xff,0xff,0x00,0x00,0x00 @ p1_lo
    .byte 0x00,0x00,0x00,0x00,0x00,0xff,0xff,0xff @ n1_lo
    .byte 0x00,0x00,0x00,0xff,0xff,0xff,0x00,0x00 @ p1_hi
    .byte 0x00,0x00,0x00,0x00,0x00,0xff,0xff,0xff @ p2_lo
    .byte 0xff,0xff,0xff,0xff,0xff,0xff,0x00,0x00 @ p2_hi
    .size k5b_tl2_lut_build_neon, .-k5b_tl2_lut_build_neon

@ Helper macro: one g=3 step of K5b 4x16 (192 ternary MACs!).
@ Inputs: r0..r3 = lut0..lut3 ptrs, r12 = w_idx ptr, lr = w_sgn ptr.
@ d14 = 0x0f, d15 = {1,2,4,8,16,32,64,128}. Accs: q8..q15 (s16).
.macro K5B_STEP_4X16
    vld1.8  {d8}, [r12]!                @ 16 nibbles (8B)
    vld1.8  {d11[]}, [lr]!              @ sign byte c0..7
    vld1.8  {d12[]}, [lr]!              @ sign byte c8..15
    vld1.8  {d0, d1}, [r0]!             @ LUT r0
    vld1.8  {d2, d3}, [r1]!             @ LUT r1
    vand    d9, d8, d14                 @ idx c0..7
    vshr.u8 d10, d8, #4                 @ idx c8..15
    vtst.8  d11, d11, d15               @ 0x00/0xff mask c0..7
    vtst.8  d12, d12, d15               @ 0x00/0xff mask c8..15
    vld1.8  {d4, d5}, [r2]!             @ LUT r2
    vld1.8  {d6, d7}, [r3]!             @ LUT r3
    vtbl.8  d8,  {d0, d1}, d9
    vtbl.8  d13, {d0, d1}, d10
    veor    d8,  d8,  d11
    veor    d13, d13, d12
    vaddw.s8 q8,  q8,  d8
    vaddw.s8 q9,  q9,  d13
    vtbl.8  d8,  {d2, d3}, d9
    vtbl.8  d13, {d2, d3}, d10
    veor    d8,  d8,  d11
    veor    d13, d13, d12
    vaddw.s8 q10, q10, d8
    vaddw.s8 q11, q11, d13
    vtbl.8  d8,  {d4, d5}, d9
    vtbl.8  d13, {d4, d5}, d10
    veor    d8,  d8,  d11
    veor    d13, d13, d12
    vaddw.s8 q12, q12, d8
    vaddw.s8 q13, q13, d13
    vtbl.8  d8,  {d6, d7}, d9
    vtbl.8  d13, {d6, d7}, d10
    veor    d8,  d8,  d11
    veor    d13, d13, d12
    vaddw.s8 q14, q14, d8
    vaddw.s8 q15, q15, d13
.endm

@ Helper macro: finalize one 8-lane s16 acc (d_lo, d_hi) with sgn_cnt (ds_lo, ds_hi),
@ left-shift by q_sh, requantize with preloaded q0..q5 (bias/mult/shift) & d12 (zp) -> d13.
@ Clobbers q6, q7 (wait: d12 is in q6! Use q14,q15? Store q8..q15 to stack first!).
.macro K5B_EPILOGUE_ROW row_idx
    @ r0 = shifts_ptr, r1 = sgn_cnt_ptr, r2 = out_row_ptr, r3 = sp (saved q8..q15)
    @ q0..q5 = bias/mult/shift for current 8-col half, d12 = zp, q7 = sgn_cnt[0..7] (u16)
    ldrb    r12, [r0, #\row_idx]
    vdup.32 q10, r12
    vld1.16 {d16, d17}, [r3]            @ q8 = acc s16[0..7]
    vmovl.s16 q11, d16
    vmovl.s16 q12, d17
    vaddw.u16 q11, q11, d14             @ + sgn_cnt[0..3]
    vaddw.u16 q12, q12, d15             @ + sgn_cnt[4..7]
    vshl.s32  q11, q11, q10             @ << sh
    vshl.s32  q12, q12, q10
    vqadd.s32    q11, q11, q0
    vqadd.s32    q12, q12, q1
    vqrdmulh.s32 q11, q11, q2
    vqrdmulh.s32 q12, q12, q3
    vqrshl.s32   q11, q11, q4
    vqrshl.s32   q12, q12, q5
    vqmovn.s32   d26, q11
    vqmovn.s32   d27, q12
    vqmovn.s16   d26, q13
    vqadd.s8     d26, d26, d12
    vst1.8  {d26}, [r2], r4
    add     r3, r3, #32
.endm


@ Helper macro: finalize one 8-lane s32 acc (from [r3]) with sgn_cnt, << sh, requant.
.macro K5B_EPILOGUE_ROW_S32 row_idx
    ldrb    r12, [r0, #\row_idx]
    vdup.32 q10, r12
    vld1.32 {d22, d23, d24, d25}, [r3]  @ q11, q12 = acc s32[0..7]
    vaddw.u16 q11, q11, d14             @ + sgn_cnt[0..3]
    vaddw.u16 q12, q12, d15             @ + sgn_cnt[4..7]
    vshl.s32  q11, q11, q10             @ << sh
    vshl.s32  q12, q12, q10
    vqadd.s32    q11, q11, q0
    vqadd.s32    q12, q12, q1
    vqrdmulh.s32 q11, q11, q2
    vqrdmulh.s32 q12, q12, q3
    vqrshl.s32   q11, q11, q4
    vqrshl.s32   q12, q12, q5
    vqmovn.s32   d26, q11
    vqmovn.s32   d27, q12
    vqmovn.s16   d26, q13
    vqadd.s8     d26, d26, d12
    vst1.8  {d26}, [r2], r4
    add     r3, r3, #64
.endm

@ Flush one 16-lane s16 row (da..dd) to s32 at [r0]!, clobbering only r0, r1, q0..q3.
.macro K7C_FLUSH_PAIR da, db, dc, dd, is_acc
    .if \is_acc == 0
    vmovl.s16 q0, \da
    vmovl.s16 q1, \db
    vmovl.s16 q2, \dc
    vmovl.s16 q3, \dd
    vst1.32   {d0, d1, d2, d3}, [r0]!
    vst1.32   {d4, d5, d6, d7}, [r0]!
    .else
    mov       r1, r0
    vld1.32   {d0, d1, d2, d3}, [r1]!
    vld1.32   {d4, d5, d6, d7}, [r1]!
    vaddw.s16 q0, q0, \da
    vaddw.s16 q1, q1, \db
    vaddw.s16 q2, q2, \dc
    vaddw.s16 q3, q3, \dd
    vst1.32   {d0, d1, d2, d3}, [r0]!
    vst1.32   {d4, d5, d6, d7}, [r0]!
    .endif
.endm

@ =============================================================================
@ K7c: k7c_tern_tl2_blk50_4x16_neon — fixed-nnz block-sparse ternary TL2 (K_blk=12)
@ with exact G=240 (blk_chunk=60) s16->s32 chunk flush for arbitrary K > 720.
@ struct K5bGemmArgs {
@   +0  const i8  *lut;      // [M, G, 16]
@   +4  const u8  *shifts;   // [M]
@   +8  const u8  *w_idx;    // [N/16, G_act, 8]
@   +12 const u8  *w_sgn;    // [N/16, G_act, 2]
@   +16 const u16 *sgn_cnt;  // [N]
@   +20 i8        *out;      // [M, N]
@   +24 u32 M;               // multiple of 4, >= 4
@   +28 u32 N;               // multiple of 16, >= 16
@   +32 u32 G;               // total dense groups (arbitrary)
@   +36 const RequantParams *rq;
@   +40 const u16 *blk_off;  // [N/16, n_blk] byte offset into LUT row (4-group = 12-ch)
@   +44 u32 n_blk;           // active 4-group blocks per N=16 panel (G_act = 4 * n_blk)
@ }
@ =============================================================================
    .p2align 3
.Lk7c_bitmask:
    .byte 1, 2, 4, 8, 16, 32, 64, 128
    .global k7c_tern_tl2_blk50_4x16_neon
    .type k7c_tern_tl2_blk50_4x16_neon, %function
    .p2align 4
k7c_tern_tl2_blk50_4x16_neon:
    push    {r4-r11, r12, lr}
    vpush   {d8-d15}
    sub     sp, sp, #296                @ [0..255] s16/s32 spill, [256..295] locals
    mov     r11, r0
    ldr     r4, [r11, #28]              @ N
    ldr     r5, [r11, #32]              @ G
    lsl     r6, r5, #4                  @ lut_row_stride = G * 16
    ldr     r0, [r11, #8]
    str     r0, [sp, #256]              @ wi_panel
    ldr     r0, [r11, #12]
    str     r0, [sp, #260]              @ ws_panel
    ldr     r0, [r11, #40]
    str     r0, [sp, #272]              @ bo_panel
    mov     r8, #0                      @ nb
.Lk7c_n:
    ldr     r9, [r11, #0]               @ lut_row
    ldr     r10, [r11, #24]             @ m_rem
    ldr     r0, [r11, #20]
    add     r0, r0, r8
    str     r0, [sp, #264]              @ out_ptr
    ldr     r0, [r11, #4]
    str     r0, [sp, #268]              @ shifts_ptr
.Lk7c_m:
    ldr     r12, [sp, #256]             @ wi
    ldr     lr,  [sp, #260]             @ ws
    adr     r0, .Lk7c_bitmask
    vld1.8  {d15}, [r0]
    vmov.i8 d14, #0x0f
    vmov.i16 q8, #0
    vmov.i16 q9, #0
    vmov.i16 q10, #0
    vmov.i16 q11, #0
    vmov.i16 q12, #0
    vmov.i16 q13, #0
    vmov.i16 q14, #0
    vmov.i16 q15, #0
    ldr     r7, [r11, #44]              @ n_blk
    ldr     r0, [sp, #272]
    str     r0, [sp, #276]              @ bo_cur
    cmp     r7, #60
    bhi     .Lk7c_chunked
    cmp     r7, #0
    beq     .Lk7c_spill16
    .p2align 3
.Lk7c_blk:
    ldr     r0, [sp, #276]
    ldrh    r1, [r0], #2
    str     r0, [sp, #276]
    add     r0, r9, r1
    add     r1, r0, r6
    add     r2, r1, r6
    add     r3, r2, r6
    pld     [r12, #192]
    K5B_STEP_4X16
    K5B_STEP_4X16
    K5B_STEP_4X16
    K5B_STEP_4X16
    subs    r7, r7, #1
    bne     .Lk7c_blk
.Lk7c_spill16:
    mov     r3, sp
    vst1.16 {d16, d17, d18, d19}, [r3]!
    vst1.16 {d20, d21, d22, d23}, [r3]!
    vst1.16 {d24, d25, d26, d27}, [r3]!
    vst1.16 {d28, d29, d30, d31}, [r3]

    ldr     lr, [r11, #36]              @ rq
    ldr     r0, [lr, #12]
    vdup.8  d12, r0                     @ zp
    lsl     r7, r8, #2
    ldr     r0, [lr, #0]
    ldr     r1, [lr, #4]
    ldr     r2, [lr, #8]
    add     r0, r0, r7
    add     r1, r1, r7
    add     r2, r2, r7
    vld1.32 {d0, d1, d2, d3}, [r0]
    vld1.32 {d4, d5, d6, d7}, [r1]
    vld1.32 {d8, d9, d10, d11}, [r2]
    ldr     r1, [r11, #16]
    add     r1, r1, r8, lsl #1
    vld1.16 {d14, d15}, [r1]!
    ldr     r0, [sp, #268]
    ldr     r2, [sp, #264]
    mov     r3, sp
    K5B_EPILOGUE_ROW 0
    K5B_EPILOGUE_ROW 1
    K5B_EPILOGUE_ROW 2
    K5B_EPILOGUE_ROW 3
    add     r7, r7, #32
    ldr     r0, [lr, #0]
    ldr     r2, [lr, #4]
    ldr     r3, [lr, #8]
    add     r0, r0, r7
    add     r2, r2, r7
    add     r3, r3, r7
    vld1.32 {d0, d1, d2, d3}, [r0]
    vld1.32 {d4, d5, d6, d7}, [r2]
    vld1.32 {d8, d9, d10, d11}, [r3]
    vld1.16 {d14, d15}, [r1]
    ldr     r0, [sp, #268]
    ldr     r2, [sp, #264]
    add     r2, r2, #8
    add     r3, sp, #16
    K5B_EPILOGUE_ROW 0
    K5B_EPILOGUE_ROW 1
    K5B_EPILOGUE_ROW 2
    K5B_EPILOGUE_ROW 3
.Lk7c_m_next:
    sub     r2, r2, #8
    str     r2, [sp, #264]
    add     r0, r0, #4
    str     r0, [sp, #268]
    add     r9, r9, r6, lsl #2
    subs    r10, r10, #4
    bne     .Lk7c_m

    ldr     r7, [r11, #44]
    lsl     r1, r7, #2                  @ G_act = 4 * n_blk
    ldr     r0, [sp, #272]
    add     r0, r0, r7, lsl #1
    str     r0, [sp, #272]
    ldr     r0, [sp, #256]
    add     r0, r0, r1, lsl #3
    str     r0, [sp, #256]
    ldr     r0, [sp, #260]
    add     r0, r0, r1, lsl #1
    str     r0, [sp, #260]
    add     r8, r8, #16
    cmp     r8, r4
    blo     .Lk7c_n
    add     sp, sp, #296
    vpop    {d8-d15}
    pop     {r4-r11, r12, pc}

.Lk7c_chunked:
    mov     r0, #0
    str     r0, [sp, #284]              @ flushed = 0
.Lk7c_chk:
    cmp     r7, #60
    movls   r3, r7
    movhi   r3, #60
    sub     r7, r7, r3
    str     r7, [sp, #280]              @ blk_rem
    mov     r7, r3
    vmov.i16 q8, #0
    vmov.i16 q9, #0
    vmov.i16 q10, #0
    vmov.i16 q11, #0
    vmov.i16 q12, #0
    vmov.i16 q13, #0
    vmov.i16 q14, #0
    vmov.i16 q15, #0
    .p2align 3
.Lk7c_cblk:
    ldr     r0, [sp, #276]
    ldrh    r1, [r0], #2
    str     r0, [sp, #276]
    add     r0, r9, r1
    add     r1, r0, r6
    add     r2, r1, r6
    add     r3, r2, r6
    pld     [r12, #192]
    K5B_STEP_4X16
    K5B_STEP_4X16
    K5B_STEP_4X16
    K5B_STEP_4X16
    subs    r7, r7, #1
    bne     .Lk7c_cblk
    ldr     r2, [sp, #284]
    mov     r0, sp
    cmp     r2, #0
    bne     .Lk7c_facc
    K7C_FLUSH_PAIR d16, d17, d18, d19, 0
    K7C_FLUSH_PAIR d20, d21, d22, d23, 0
    K7C_FLUSH_PAIR d24, d25, d26, d27, 0
    K7C_FLUSH_PAIR d28, d29, d30, d31, 0
    mov     r2, #1
    str     r2, [sp, #284]
    b       .Lk7c_fdone
.Lk7c_facc:
    K7C_FLUSH_PAIR d16, d17, d18, d19, 1
    K7C_FLUSH_PAIR d20, d21, d22, d23, 1
    K7C_FLUSH_PAIR d24, d25, d26, d27, 1
    K7C_FLUSH_PAIR d28, d29, d30, d31, 1
.Lk7c_fdone:
    ldr     r7, [sp, #280]
    cmp     r7, #0
    bne     .Lk7c_chk

    ldr     lr, [r11, #36]              @ rq
    ldr     r0, [lr, #12]
    vdup.8  d12, r0                     @ zp
    lsl     r7, r8, #2
    ldr     r0, [lr, #0]
    ldr     r1, [lr, #4]
    ldr     r2, [lr, #8]
    add     r0, r0, r7
    add     r1, r1, r7
    add     r2, r2, r7
    vld1.32 {d0, d1, d2, d3}, [r0]
    vld1.32 {d4, d5, d6, d7}, [r1]
    vld1.32 {d8, d9, d10, d11}, [r2]
    ldr     r1, [r11, #16]
    add     r1, r1, r8, lsl #1
    vld1.16 {d14, d15}, [r1]!
    ldr     r0, [sp, #268]
    ldr     r2, [sp, #264]
    mov     r3, sp
    K5B_EPILOGUE_ROW_S32 0
    K5B_EPILOGUE_ROW_S32 1
    K5B_EPILOGUE_ROW_S32 2
    K5B_EPILOGUE_ROW_S32 3
    add     r7, r7, #32
    ldr     r0, [lr, #0]
    ldr     r2, [lr, #4]
    ldr     r3, [lr, #8]
    add     r0, r0, r7
    add     r2, r2, r7
    add     r3, r3, r7
    vld1.32 {d0, d1, d2, d3}, [r0]
    vld1.32 {d4, d5, d6, d7}, [r2]
    vld1.32 {d8, d9, d10, d11}, [r3]
    vld1.16 {d14, d15}, [r1]
    ldr     r0, [sp, #268]
    ldr     r2, [sp, #264]
    add     r2, r2, #8
    add     r3, sp, #32
    K5B_EPILOGUE_ROW_S32 0
    K5B_EPILOGUE_ROW_S32 1
    K5B_EPILOGUE_ROW_S32 2
    K5B_EPILOGUE_ROW_S32 3
    b       .Lk7c_m_next
    .size k7c_tern_tl2_blk50_4x16_neon, .-k7c_tern_tl2_blk50_4x16_neon

@ =============================================================================
@ K7a: k7a_pw_s8_blk50_2x4_neon — 50% block-channel-sparse 1x1 (K_blk=16)
@ struct K7aArgs {
@   +0 const i8 *a; +4 const i8 *w_nz; +8 const u16 *blk_off; +12 i8 *out;
@   +16 u32 M; +20 u32 N; +24 u32 K; +28 u32 n_blk; +32 const RequantParams *rq;
@ }
@ =============================================================================
    .global k7a_pw_s8_blk50_2x4_neon
    .type k7a_pw_s8_blk50_2x4_neon, %function
    .p2align 4
k7a_pw_s8_blk50_2x4_neon:
    push    {r4-r11, r12, lr}
    vpush   {d8-d15}
    sub     sp, sp, #8
    mov     r11, r0
    ldr     r4, [r11, #20]              @ N
    ldr     r5, [r11, #24]              @ K (a_stride)
    ldr     r6, [r11, #28]              @ n_blk
    ldr     r7, [r11, #4]               @ w_panel
    ldr     r0, [r11, #8]
    str     r0, [sp, #0]                @ bo_panel
    mov     r8, #0                      @ nb
.Lk7a_n:
    ldr     r9, [r11, #0]               @ a_row
    ldr     r10, [r11, #16]             @ m_rem
    ldr     r12, [r11, #12]
    add     r12, r12, r8
.Lk7a_m:
    mov     r2, r7                      @ wp
    ldr     lr, [sp, #0]                @ bo
    mov     r3, r6                      @ b_cnt
    vmov.i32 q8, #0
    vmov.i32 q9, #0
    vmov.i32 q10, #0
    vmov.i32 q11, #0
    vmov.i32 q12, #0
    vmov.i32 q13, #0
    vmov.i32 q14, #0
    vmov.i32 q15, #0
    .p2align 3
.Lk7a_b:
    ldrh    r0, [lr], #2                @ active 16-ch byte offset
    pld     [r2, #256]
    add     r0, r9, r0
    add     r1, r0, r5
    vld1.8  {d0, d1}, [r0]
    vld1.8  {d4, d5}, [r2]!
    vld1.8  {d2, d3}, [r1]
    vld1.8  {d6, d7}, [r2]!
    vmull.s8 q4, d0, d4
    vmull.s8 q5, d2, d4
    vmull.s8 q6, d0, d6
    vmull.s8 q7, d2, d6
    vmlal.s8 q4, d1, d5
    vmlal.s8 q5, d3, d5
    vmlal.s8 q6, d1, d7
    vmlal.s8 q7, d3, d7
    vld1.8  {d4, d5}, [r2]!
    vld1.8  {d6, d7}, [r2]!
    vpadal.s16 q8, q4
    vpadal.s16 q9, q5
    vpadal.s16 q10, q6
    vpadal.s16 q11, q7
    vmull.s8 q4, d0, d4
    vmull.s8 q5, d2, d4
    vmull.s8 q6, d0, d6
    vmull.s8 q7, d2, d6
    vmlal.s8 q4, d1, d5
    vmlal.s8 q5, d3, d5
    vmlal.s8 q6, d1, d7
    vmlal.s8 q7, d3, d7
    vpadal.s16 q12, q4
    vpadal.s16 q13, q5
    vpadal.s16 q14, q6
    vpadal.s16 q15, q7
    subs    r3, r3, #1
    bne     .Lk7a_b

    vpadd.i32 d16, d16, d17
    vpadd.i32 d20, d20, d21
    vpadd.i32 d24, d24, d25
    vpadd.i32 d28, d28, d29
    vpadd.i32 d18, d18, d19
    vpadd.i32 d22, d22, d23
    vpadd.i32 d26, d26, d27
    vpadd.i32 d30, d30, d31
    vpadd.i32 d8,  d16, d20
    vpadd.i32 d9,  d24, d28
    vpadd.i32 d10, d18, d22
    vpadd.i32 d11, d26, d30
    ldr     lr, [r11, #32]
    lsl     r2, r8, #2
    REQUANT_2X4 q4, q5, lr, r2, r0, r1
    vst1.32 {d0[0]}, [r12]
    add     r0, r12, r4
    vst1.32 {d0[1]}, [r0]
    add     r12, r0, r4
    add     r9, r9, r5, lsl #1
    subs    r10, r10, #2
    bne     .Lk7a_m

    add     r7, r7, r6, lsl #6          @ w_panel += n_blk * 64
    ldr     r0, [sp, #0]
    add     r0, r0, r6, lsl #1
    str     r0, [sp, #0]
    add     r8, r8, #4
    cmp     r8, r4
    blo     .Lk7a_n
    add     sp, sp, #8
    vpop    {d8-d15}
    pop     {r4-r11, r12, pc}
    .size k7a_pw_s8_blk50_2x4_neon, .-k7a_pw_s8_blk50_2x4_neon

.macro U_PROLOGUE frame=0
    push    {r4-r11, ip, lr}        /* 40 B (8-byte aligned) */
    vpush   {d8-d15}                /* 64 B -> total 104 B   */
    .if \frame > 0
    sub     sp, sp, #\frame
    .endif
.endm

.macro U_EPILOGUE frame=0
    .if \frame > 0
    add     sp, sp, #\frame
    .endif
    vpop    {d8-d15}
    pop     {r4-r11, ip, pc}
.endm

.macro U_ZERO_Q8_Q15
    vmov.i16 q8,  #0
    vmov.i16 q9,  #0
    vmov.i16 q10, #0
    vmov.i16 q11, #0
    vmov.i16 q12, #0
    vmov.i16 q13, #0
    vmov.i16 q14, #0
    vmov.i16 q15, #0
.endm

.macro U_HSUM_Q8_Q15_TO_Q0_Q1
    vpadd.i32 d0, d16, d17
    vpadd.i32 d1, d18, d19
    vpadd.i32 d2, d20, d21
    vpadd.i32 d3, d22, d23
    vpadd.i32 d4, d24, d25
    vpadd.i32 d5, d26, d27
    vpadd.i32 d6, d28, d29
    vpadd.i32 d7, d30, d31
    vpadd.i32 d0, d0, d1
    vpadd.i32 d1, d2, d3
    vpadd.i32 d2, d4, d5
    vpadd.i32 d3, d6, d7
.endm

.macro U_REQUANT_4X2 rq_ptr, n_off4, out0, rN, t0, t1
    ldr     \t0, [\rq_ptr, #0]
    add     \t0, \t0, \n_off4
    ldr     \t1, [\t0, #0]
    ldr     \t0, [\t0, #4]
    vdup.32 q2, \t1
    vdup.32 q3, \t0
    vqadd.s32 q0, q0, q2
    vqadd.s32 q1, q1, q3
    ldr     \t0, [\rq_ptr, #4]
    add     \t0, \t0, \n_off4
    ldr     \t1, [\t0, #0]
    ldr     \t0, [\t0, #4]
    vdup.32 q2, \t1
    vdup.32 q3, \t0
    vqrdmulh.s32 q0, q0, q2
    vqrdmulh.s32 q1, q1, q3
    ldr     \t0, [\rq_ptr, #8]
    add     \t0, \t0, \n_off4
    ldr     \t1, [\t0, #0]
    ldr     \t0, [\t0, #4]
    vdup.32 q2, \t1
    vdup.32 q3, \t0
    ldr     \t1, [\rq_ptr, #12]
    vqrshl.s32 q0, q0, q2
    vqrshl.s32 q1, q1, q3
    vdup.8  d10, \t1
    vqmovn.s32 d0, q0
    vqmovn.s32 d1, q1
    vqmovn.s16 d0, q0
    vqadd.s8   d0, d0, d10
    vext.8  d1, d0, d0, #4
    vzip.8  d0, d1
    vst1.16 {d0[0]}, [\out0], \rN
    vst1.16 {d0[1]}, [\out0], \rN
    vst1.16 {d0[2]}, [\out0], \rN
    vst1.16 {d0[3]}, [\out0]
.endm

.macro U_RQ8_STREAM r_sc, r_b, r_m, r_s, r_out, do_sh=1
    vld1.16      {d10, d11}, [\r_sc]!
    vld1.32      {d4, d5}, [\r_b]!
    vld1.32      {d6, d7}, [\r_b]!
    vaddw.u16    q0, q0, d10
    vaddw.u16    q1, q1, d11
    .if \do_sh
    vshl.s32     q0, q0, q7
    vshl.s32     q1, q1, q7
    .endif
    vqadd.s32    q0, q0, q2
    vqadd.s32    q1, q1, q3
    vld1.32      {d4, d5}, [\r_m]!
    vld1.32      {d6, d7}, [\r_m]!
    vld1.32      {d8, d9}, [\r_s]!
    vld1.32      {d10, d11}, [\r_s]!
    vqrdmulh.s32 q0, q0, q2
    vqrdmulh.s32 q1, q1, q3
    vqrshl.s32   q0, q0, q4
    vqrshl.s32   q1, q1, q5
    vqmovn.s32   d0, q0
    vqmovn.s32   d1, q1
    vqmovn.s16   d0, q0
    vqadd.s8     d0, d0, d12
    vst1.8       {d0}, [\r_out]!
.endm

.macro U_EPI_ROW16_REG da, db, dc, dd, r_sc, r_b, r_m, r_s, r_out, do_sh=1
    vmovl.s16    q0, \da
    vmovl.s16    q1, \db
    U_RQ8_STREAM \r_sc, \r_b, \r_m, \r_s, \r_out, \do_sh
    vmovl.s16    q0, \dc
    vmovl.s16    q1, \dd
    U_RQ8_STREAM \r_sc, \r_b, \r_m, \r_s, \r_out, \do_sh
    sub          \r_sc, \r_sc, #32
    sub          \r_b,  \r_b,  #64
    sub          \r_m,  \r_m,  #64
    sub          \r_s,  \r_s,  #64
.endm

.macro U_EPI_4X16 lbl, off_sc, off_out, off_N, off_rq, off_rsh, do_sh=1
    ldr     r0, [sp, #\off_sc]
    add     r0, r0, r11, lsl #1
    ldr     ip, [sp, #\off_rq]
    lsl     lr, r11, #2
    ldr     r1, [ip, #0]
    ldr     r2, [ip, #4]
    ldr     r3, [ip, #8]
    ldr     r6, [ip, #12]
    add     r1, r1, lr
    add     r2, r2, lr
    add     r3, r3, lr
    vdup.8  d12, r6
    ldr     r7, [sp, #\off_N]
    ldr     r6, [sp, #\off_out]
    mla     r6, r10, r7, r6
    add     r6, r6, r11
    sub     r7, r7, #16
    .if \do_sh
    ldr     r8, [sp, #\off_rsh]
    add     r8, r8, r10
    .endif
    cmp     r9, #0
    bne     \lbl\()_stk
    .if \do_sh
    ldrb    ip, [r8, #0]
    vdup.32 q7, ip
    .endif
    U_EPI_ROW16_REG d16, d17, d18, d19, r0, r1, r2, r3, r6, \do_sh
    add     r6, r6, r7
    .if \do_sh
    ldrb    ip, [r8, #1]
    vdup.32 q7, ip
    .endif
    U_EPI_ROW16_REG d20, d21, d22, d23, r0, r1, r2, r3, r6, \do_sh
    add     r6, r6, r7
    .if \do_sh
    ldrb    ip, [r8, #2]
    vdup.32 q7, ip
    .endif
    U_EPI_ROW16_REG d24, d25, d26, d27, r0, r1, r2, r3, r6, \do_sh
    add     r6, r6, r7
    .if \do_sh
    ldrb    ip, [r8, #3]
    vdup.32 q7, ip
    .endif
    U_EPI_ROW16_REG d28, d29, d30, d31, r0, r1, r2, r3, r6, \do_sh
    b       \lbl\()_done
\lbl\()_stk:
    mov     ip, sp
    mov     lr, #4
\lbl\()_stklp:
    .if \do_sh
    ldrb    r9, [r8], #1
    vdup.32 q7, r9
    .endif
    vld1.32 {d0, d1, d2, d3}, [ip]!
    U_RQ8_STREAM r0, r1, r2, r3, r6, \do_sh
    vld1.32 {d0, d1, d2, d3}, [ip]!
    U_RQ8_STREAM r0, r1, r2, r3, r6, \do_sh
    sub     r0, r0, #32
    sub     r1, r1, #64
    sub     r2, r2, #64
    sub     r3, r3, #64
    add     r6, r6, r7
    subs    lr, lr, #1
    bne     \lbl\()_stklp
\lbl\()_done:
.endm

.macro U_FLUSH_4X16_PAIR da, db, dc, dd, is_acc
    .if \is_acc == 0
    vmovl.s16 q0, \da
    vmovl.s16 q1, \db
    vmovl.s16 q2, \dc
    vmovl.s16 q3, \dd
    vst1.32   {d0, d1, d2, d3}, [ip]!
    vst1.32   {d4, d5, d6, d7}, [ip]!
    .else
    mov       lr, ip
    vld1.32   {d0, d1, d2, d3}, [lr]!
    vld1.32   {d4, d5, d6, d7}, [lr]!
    vaddw.s16 q0, q0, \da
    vaddw.s16 q1, q1, \db
    vaddw.s16 q2, q2, \dc
    vaddw.s16 q3, q3, \dd
    vst1.32   {d0, d1, d2, d3}, [ip]!
    vst1.32   {d4, d5, d6, d7}, [ip]!
    .endif
.endm

.macro U_FLUSH_4X16_COND lbl
    mov     ip, sp
    cmp     r9, #0
    bne     \lbl\()_facc
    U_FLUSH_4X16_PAIR d16, d17, d18, d19, 0
    U_FLUSH_4X16_PAIR d20, d21, d22, d23, 0
    U_FLUSH_4X16_PAIR d24, d25, d26, d27, 0
    U_FLUSH_4X16_PAIR d28, d29, d30, d31, 0
    mov     r9, #1
    b       \lbl\()_fdone
\lbl\()_facc:
    U_FLUSH_4X16_PAIR d16, d17, d18, d19, 1
    U_FLUSH_4X16_PAIR d20, d21, d22, d23, 1
    U_FLUSH_4X16_PAIR d24, d25, d26, d27, 1
    U_FLUSH_4X16_PAIR d28, d29, d30, d31, 1
\lbl\()_fdone:
.endm

/* 0-stall rescheduled TL2 4x16 step (192 ternary MACs, 55 issue cyc). */
.macro U_TL2_STEP_4X16 hoist_next=0
    vld1.8   {d8}, [r4]!
    vld1.8   {d11[]}, [r5]!
    vld1.8   {d12[]}, [r5]!
    vld1.8   {d0, d1}, [r0]!
    vand     d9, d8, d14
    vshr.u8  d10, d8, #4
    vtst.8   d11, d11, d15
    vtst.8   d12, d12, d15
    vtbl.8   d8,  {d0, d1}, d9
    vtbl.8   d13, {d0, d1}, d10
    vld1.8   {d2, d3}, [r1]!
    veor     d8,  d8,  d11
    veor     d13, d13, d12
    vaddw.s8 q8,  q8,  d8
    vaddw.s8 q9,  q9,  d13
    vtbl.8   d8,  {d2, d3}, d9
    vtbl.8   d13, {d2, d3}, d10
    vld1.8   {d4, d5}, [r2]!
    veor     d8,  d8,  d11
    veor     d13, d13, d12
    vaddw.s8 q10, q10, d8
    vaddw.s8 q11, q11, d13
    vtbl.8   d8,  {d4, d5}, d9
    vtbl.8   d13, {d4, d5}, d10
    vld1.8   {d6, d7}, [r3]!
    veor     d8,  d8,  d11
    veor     d13, d13, d12
    vaddw.s8 q12, q12, d8
    vtbl.8   d0,  {d6, d7}, d9
    vtbl.8   d1,  {d6, d7}, d10
    vaddw.s8 q13, q13, d13
    .if \hoist_next
    subs     r8, r8, #1
    ldrhne   ip, [lr], #2
    .endif
    veor     d0,  d0,  d11
    veor     d1,  d1,  d12
    vaddw.s8 q14, q14, d0
    vaddw.s8 q15, q15, d1
.endm

/* ---- U0a: exact u64 SSD 1D cost volume (fixes W3A P2-2) ---- */
    .global u0a_costvol_1d_u16_u64_neon
    .type   u0a_costvol_1d_u16_u64_neon, %function
    .p2align 4
u0a_costvol_1d_u16_u64_neon:
    U_PROLOGUE 0
    mov     r4, r0
    mov     r5, r1
    mov     r6, r2
    mov     r7, r3
    ldr     r8, [sp, #104]
    ldr     r9, [sp, #108]
    mov     r10, #0
.Lu0a_d4_chk:
    sub     r11, r9, r10
    cmp     r11, #5
    blt     .Lu0a_d1_chk
    U_ZERO_Q8_Q15
    mov     r0, r4
    add     r1, r5, r10, lsl #1
    lsrs    r2, r8, #3
    beq     .Lu0a_d4_red
.Lu0a_d4_i8:
    pld     [r0, #128]
    pld     [r1, #128]
    vld1.16 {d0, d1}, [r0]!
    vld1.16 {d2, d3}, [r1]!
    vld1.16 {d4}, [r1]
    vext.16 q3, q1, q2, #1
    vext.16 q4, q1, q2, #2
    vext.16 q5, q1, q2, #3
    vabd.u16 q1, q0, q1
    vabd.u16 q3, q0, q3
    vabd.u16 q4, q0, q4
    vabd.u16 q5, q0, q5
    vpadal.u16 q8,  q1
    vpadal.u16 q9,  q3
    vpadal.u16 q10, q4
    vpadal.u16 q11, q5
    vmull.u16 q0, d2, d2
    vmull.u16 q2, d3, d3
    vmull.u16 q6, d6, d6
    vmull.u16 q7, d7, d7
    vpadal.u32 q12, q0
    vpadal.u32 q12, q2
    vpadal.u32 q13, q6
    vpadal.u32 q13, q7
    vmull.u16 q0, d8, d8
    vmull.u16 q2, d9, d9
    vmull.u16 q6, d10, d10
    vmull.u16 q7, d11, d11
    vpadal.u32 q14, q0
    vpadal.u32 q14, q2
    vpadal.u32 q15, q6
    vpadal.u32 q15, q7
    subs    r2, r2, #1
    bne     .Lu0a_d4_i8
.Lu0a_d4_red:
    vpadd.u32 d0, d16, d17
    vpadd.u32 d1, d18, d19
    vpadd.u32 d2, d20, d21
    vpadd.u32 d3, d22, d23
    vpadd.u32 d0, d0, d1
    vpadd.u32 d1, d2, d3
    vadd.u64  d4, d24, d25
    vadd.u64  d5, d26, d27
    vadd.u64  d6, d28, d29
    vadd.u64  d7, d30, d31
    vst1.32 {d0, d1}, [r6]
    vst1.64 {d4, d5, d6, d7}, [r7]
    tst     r8, #7
    beq     .Lu0a_d4_next
    mov     r11, #4
.Lu0a_d4_tj:
    bic     ip, r8, #7
    add     r0, r4, ip, lsl #1
    add     lr, ip, r10
    add     r1, r5, lr, lsl #1
    ldr     r2, [r7, #0]
    ldr     r3, [r7, #4]
    and     ip, r8, #7
.Lu0a_d4_ti:
    ldrh    lr, [r0], #2
    push    {r11, ip}
    ldrh    r11, [r1], #2
    subs    lr, lr, r11
    rsbmi   lr, lr, #0
    ldr     ip, [r6]
    add     ip, ip, lr
    str     ip, [r6]
    umlal   r2, r3, lr, lr
    pop     {r11, ip}
    subs    ip, ip, #1
    bne     .Lu0a_d4_ti
    str     r2, [r7, #0]
    str     r3, [r7, #4]
    add     r6, r6, #4
    add     r7, r7, #8
    add     r10, r10, #1
    subs    r11, r11, #1
    bne     .Lu0a_d4_tj
    b       .Lu0a_d4_chk
.Lu0a_d4_next:
    add     r6, r6, #16
    add     r7, r7, #32
    add     r10, r10, #4
    b       .Lu0a_d4_chk
.Lu0a_d1_chk:
    cmp     r10, r9
    bge     .Lu0a_done
    vmov.i32 q8, #0
    vmov.i32 q12, #0
    mov     r0, r4
    add     r1, r5, r10, lsl #1
    lsrs    r2, r8, #3
    beq     .Lu0a_d1_red
.Lu0a_d1_i8:
    vld1.16 {d0, d1}, [r0]!
    vld1.16 {d2, d3}, [r1]!
    vabd.u16 q2, q0, q1
    vpadal.u16 q8, q2
    vmull.u16 q3, d4, d4
    vmull.u16 q4, d5, d5
    vpadal.u32 q12, q3
    vpadal.u32 q12, q4
    subs    r2, r2, #1
    bne     .Lu0a_d1_i8
.Lu0a_d1_red:
    vpadd.u32 d0, d16, d17
    vpadd.u32 d0, d0, d0
    vadd.u64  d1, d24, d25
    vmov.32 r11, d0[0]
    vmov    r2, r3, d1
    ands    ip, r8, #7
    beq     .Lu0a_d1_st
.Lu0a_d1_ti:
    ldrh    lr, [r0], #2
    push    {r9, ip}
    ldrh    r9, [r1], #2
    subs    lr, lr, r9
    rsbmi   lr, lr, #0
    add     r11, r11, lr
    umlal   r2, r3, lr, lr
    pop     {r9, ip}
    subs    ip, ip, #1
    bne     .Lu0a_d1_ti
.Lu0a_d1_st:
    str     r11, [r6], #4
    str     r2, [r7], #4
    str     r3, [r7], #4
    add     r10, r10, #1
    b       .Lu0a_d1_chk
.Lu0a_done:
    U_EPILOGUE 0
    .size u0a_costvol_1d_u16_u64_neon, .-u0a_costvol_1d_u16_u64_neon

/* ---- U0b: 0-stall TL2 + G=240 s16->s32 chunk flush (fixes W3A P2-1) ---- */
    .p2align 3
.Lu0b_bm:
    .byte 1, 2, 4, 8, 16, 32, 64, 128
    .global u0b_tern_tl2_chunk_4x16_neon
    .type   u0b_tern_tl2_chunk_4x16_neon, %function
    .p2align 4
u0b_tern_tl2_chunk_4x16_neon:
    U_PROLOGUE 288
    str     r0, [sp, #256]
    str     r1, [sp, #260]
    str     r2, [sp, #264]
    str     r3, [sp, #268]
    ldr     r6, [sp, #408]
    lsl     r6, r6, #4
    str     r6, [sp, #272]
    mov     r10, #0
.Lu0b_m:
    ldr     ip, [sp, #400]
    cmp     r10, ip
    bge     .Lu0b_done
    ldr     r4, [sp, #264]
    ldr     r5, [sp, #268]
    mov     r11, #0
.Lu0b_n:
    ldr     ip, [sp, #404]
    cmp     r11, ip
    bge     .Lu0b_mn
    vmov.i8 d14, #0x0f
    adr     ip, .Lu0b_bm
    vld1.8  {d15}, [ip]
    ldr     r6, [sp, #272]
    ldr     r0, [sp, #256]
    mla     r0, r10, r6, r0
    add     r1, r0, r6
    add     r2, r1, r6
    add     r3, r2, r6
    ldr     r7, [sp, #408]
    mov     r9, #0
.Lu0b_chk:
    cmp     r7, #240
    movle   r8, r7
    movgt   r8, #240
    sub     r7, r7, r8
    U_ZERO_Q8_Q15
    lsrs    r6, r8, #1
    beq     .Lu0b_g1
.Lu0b_g2:
    pld     [r4, #128]
    U_TL2_STEP_4X16
    U_TL2_STEP_4X16
    subs    r6, r6, #1
    bne     .Lu0b_g2
.Lu0b_g1:
    tst     r8, #1
    beq     .Lu0b_cend
    U_TL2_STEP_4X16
.Lu0b_cend:
    orrs    ip, r7, r9
    beq     .Lu0b_epi
    U_FLUSH_4X16_COND .Lu0b
    cmp     r7, #0
    bgt     .Lu0b_chk
.Lu0b_epi:
    U_EPI_4X16 .Lu0b_e, 392, 396, 404, 412, 260, 1
    add     r11, r11, #16
    b       .Lu0b_n
.Lu0b_mn:
    add     r10, r10, #4
    b       .Lu0b_m
.Lu0b_done:
    U_EPILOGUE 288
    .size u0b_tern_tl2_chunk_4x16_neon, .-u0b_tern_tl2_chunk_4x16_neon

/* ---- U1d: w1a8 g=4 mirror-symmetric 8-entry LUT builder ---- */
    .p2align 3
.Lu1d_coeffs:
    .byte -1,  1, -1,  1, -1,  1, -1,  1
    .byte -1, -1,  1,  1, -1, -1,  1,  1
    .byte -1, -1, -1, -1,  1,  1,  1,  1
    .global u1d_w1a8_lut4_build_neon
    .type   u1d_w1a8_lut4_build_neon, %function
    .p2align 4
u1d_w1a8_lut4_build_neon:
    push    {r4-r9, ip, lr}
    ldr     r4, [sp, #32]
    adr     r5, .Lu1d_coeffs
    vld1.8  {d24, d25, d26}, [r5]
    lsl     r5, r4, #2
    cmp     r3, #0
    beq     .Lu1d_done
.Lu1d_m:
    mov     r6, r0
    vmov.i8 q8, #0
    lsrs    r7, r5, #4
    beq     .Lu1d_s4
.Lu1d_s16:
    pld     [r6, #128]
    vld1.8  {d0, d1}, [r6]!
    vabs.s8 q0, q0
    vmax.u8 q8, q8, q0
    subs    r7, r7, #1
    bne     .Lu1d_s16
.Lu1d_s4:
    and     r7, r5, #15
    lsrs    r7, r7, #2
    beq     .Lu1d_sred
.Lu1d_s4lp:
    vmov.i8 d0, #0
    vld1.32 {d0[0]}, [r6]!
    vabs.s8 d0, d0
    vmax.u8 d16, d16, d0
    subs    r7, r7, #1
    bne     .Lu1d_s4lp
.Lu1d_sred:
    vmax.u8  d16, d16, d17
    vpmax.u8 d16, d16, d16
    vpmax.u8 d16, d16, d16
    vpmax.u8 d16, d16, d16
    vmov.u8  r8, d16[0]
    mov     r9, #0
    cmp     r8, #31
    movhi   r9, #1
    cmp     r8, #63
    movhi   r9, #2
    strb    r9, [r2], #1
    rsb     r9, r9, #0
    vdup.16 q14, r9
    lsrs    r7, r4, #1
    beq     .Lu1d_g1
.Lu1d_g2:
    vld1.8  {d0[]}, [r0]!
    vld1.8  {d1[]}, [r0]!
    vld1.8  {d2[]}, [r0]!
    vld1.8  {d3[]}, [r0]!
    vld1.8  {d4[]}, [r0]!
    vld1.8  {d5[]}, [r0]!
    vld1.8  {d6[]}, [r0]!
    vld1.8  {d7[]}, [r0]!
    vmovl.s8   q8, d3
    vmovl.s8   q9, d7
    vmlal.s8   q8, d0, d24
    vmlal.s8   q9, d4, d24
    vmlal.s8   q8, d1, d25
    vmlal.s8   q9, d5, d25
    vmlal.s8   q8, d2, d26
    vmlal.s8   q9, d6, d26
    vqrshl.s16 q8, q8, q14
    vqrshl.s16 q9, q9, q14
    vqmovn.s16 d16, q8
    vqmovn.s16 d17, q9
    vst1.8  {d16, d17}, [r1]!
    subs    r7, r7, #1
    bne     .Lu1d_g2
.Lu1d_g1:
    tst     r4, #1
    beq     .Lu1d_mn
    vld1.8  {d0[]}, [r0]!
    vld1.8  {d1[]}, [r0]!
    vld1.8  {d2[]}, [r0]!
    vld1.8  {d3[]}, [r0]!
    vmovl.s8   q8, d3
    vmlal.s8   q8, d0, d24
    vmlal.s8   q8, d1, d25
    vmlal.s8   q8, d2, d26
    vqrshl.s16 q8, q8, q14
    vqmovn.s16 d16, q8
    vst1.8  {d16}, [r1]!
.Lu1d_mn:
    subs    r3, r3, #1
    bne     .Lu1d_m
.Lu1d_done:
    pop     {r4-r9, ip, pc}
    .size u1d_w1a8_lut4_build_neon, .-u1d_w1a8_lut4_build_neon

/* ---- U1e: w1a8 g=4 1-D-reg vtbl.8 (1.0 bpw, 256 MAC/42 cyc, G=240 flush) ---- */
.macro U_W1A8_LUT4_STEP
    vld1.8   {d8}, [r4]!
    vld1.8   {d0}, [r0]!
    vld1.8   {d1}, [r1]!
    vand     d9,  d8, d14
    vshr.u8  d10, d8, #4
    vtst.8   d11, d8, d15
    vtst.8   d12, d8, d7
    vand     d10, d10, d14
    vtbl.8   d4,  {d0}, d9
    vtbl.8   d5,  {d0}, d10
    vld1.8   {d2}, [r2]!
    vld1.8   {d3}, [r3]!
    veor     d4,  d4,  d11
    veor     d5,  d5,  d12
    vtbl.8   d6,  {d1}, d9
    vtbl.8   d13, {d1}, d10
    vaddw.s8 q8,  q8,  d4
    vaddw.s8 q9,  q9,  d5
    veor     d6,  d6,  d11
    veor     d13, d13, d12
    vtbl.8   d4,  {d2}, d9
    vtbl.8   d5,  {d2}, d10
    vaddw.s8 q10, q10, d6
    vaddw.s8 q11, q11, d13
    veor     d4,  d4,  d11
    veor     d5,  d5,  d12
    vtbl.8   d6,  {d3}, d9
    vtbl.8   d13, {d3}, d10
    vaddw.s8 q12, q12, d4
    vaddw.s8 q13, q13, d5
    veor     d6,  d6,  d11
    veor     d13, d13, d12
    vaddw.s8 q14, q14, d6
    vaddw.s8 q15, q15, d13
.endm

    .global u1e_w1a8_lut4_4x16_neon
    .type   u1e_w1a8_lut4_4x16_neon, %function
    .p2align 4
u1e_w1a8_lut4_4x16_neon:
    U_PROLOGUE 288
    str     r0, [sp, #256]
    str     r1, [sp, #260]
    str     r2, [sp, #264]
    str     r3, [sp, #268]
    ldr     r6, [sp, #404]
    lsl     r6, r6, #3
    str     r6, [sp, #272]
    mov     r10, #0
.Lu1e_m:
    ldr     ip, [sp, #396]
    cmp     r10, ip
    bge     .Lu1e_done
    ldr     r4, [sp, #264]
    mov     r11, #0
.Lu1e_n:
    ldr     ip, [sp, #400]
    cmp     r11, ip
    bge     .Lu1e_mn
    vmov.i8 d14, #0x07
    vmov.i8 d15, #0x08
    ldr     r6, [sp, #272]
    ldr     r0, [sp, #256]
    mla     r0, r10, r6, r0
    add     r1, r0, r6
    add     r2, r1, r6
    add     r3, r2, r6
    ldr     r7, [sp, #404]
    mov     r9, #0
.Lu1e_chk:
    cmp     r7, #240
    movle   r8, r7
    movgt   r8, #240
    sub     r7, r7, r8
    vmov.i8 d7, #0x80
    U_ZERO_Q8_Q15
    lsrs    r6, r8, #1
    beq     .Lu1e_g1
.Lu1e_g2:
    pld     [r4, #128]
    U_W1A8_LUT4_STEP
    U_W1A8_LUT4_STEP
    subs    r6, r6, #1
    bne     .Lu1e_g2
.Lu1e_g1:
    tst     r8, #1
    beq     .Lu1e_cend
    U_W1A8_LUT4_STEP
.Lu1e_cend:
    orrs    ip, r7, r9
    beq     .Lu1e_epi
    U_FLUSH_4X16_COND .Lu1e
    cmp     r7, #0
    bgt     .Lu1e_chk
.Lu1e_epi:
    U_EPI_4X16 .Lu1e_e, 268, 392, 400, 408, 260, 1
    add     r11, r11, #16
    b       .Lu1e_n
.Lu1e_mn:
    add     r10, r10, #4
    b       .Lu1e_m
.Lu1e_done:
    U_EPILOGUE 288
    .size u1e_w1a8_lut4_4x16_neon, .-u1e_w1a8_lut4_4x16_neon

/* ---- U3b: variable-nnz BCSR exact w4a8 (K_blk=16, 15-blk s16 flush) ---- */
    .global u3b_pw_w4a8_bcsr_4x2_neon
    .type   u3b_pw_w4a8_bcsr_4x2_neon, %function
    .p2align 4
u3b_pw_w4a8_bcsr_4x2_neon:
    U_PROLOGUE 64
    str     r0, [sp, #32]
    str     r1, [sp, #36]
    str     r2, [sp, #40]
    str     r3, [sp, #44]
    mov     r11, #0
.Lu3b_n:
    ldr     ip, [sp, #176]
    cmp     r11, ip
    bge     .Lu3b_done
    ldr     r0, [sp, #44]
    add     r0, r0, r11, lsl #1
    ldr     r1, [r0, #0]
    ldr     r2, [r0, #4]
    sub     r3, r2, r1
    str     r3, [sp, #48]
    ldr     r0, [sp, #36]
    add     r0, r0, r1, lsl #4
    str     r0, [sp, #52]
    ldr     r0, [sp, #40]
    add     r0, r0, r1, lsl #1
    str     r0, [sp, #56]
    mov     r10, #0
.Lu3b_m:
    ldr     ip, [sp, #172]
    cmp     r10, ip
    bge     .Lu3b_nn
    ldr     r7, [sp, #48]
    cmp     r7, #0
    beq     .Lu3b_empty
    ldr     r6, [sp, #180]
    ldr     r0, [sp, #32]
    mla     r0, r10, r6, r0
    str     r0, [sp, #60]
    ldr     r4, [sp, #52]
    ldr     r5, [sp, #56]
    vmov.i8 d14, #0x0f
    vmov.i8 d15, #8
    mov     r9, #0
.Lu3b_chk:
    cmp     r7, #15
    movle   r8, r7
    movgt   r8, #15
    sub     r7, r7, r8
    ldr     lr, [sp, #60]
    ldrh    ip, [r5], #2
    U_ZERO_Q8_Q15
.Lu3b_blk:
    add     r0, lr, ip
    add     r1, r0, r6
    add     r2, r1, r6
    add     r3, r2, r6
    pld     [r4, #128]
    vld1.8  {d8, d9}, [r4]!
    vld1.8  {d0, d1}, [r0]
    vld1.8  {d2, d3}, [r1]
    vand    d10, d8, d14
    vshr.u8 d11, d8, #4
    vand    d12, d9, d14
    vshr.u8 d13, d9, #4
    vsub.i8 d10, d10, d15
    vsub.i8 d11, d11, d15
    vsub.i8 d12, d12, d15
    vsub.i8 d13, d13, d15
    vld1.8  {d4, d5}, [r2]
    vld1.8  {d6, d7}, [r3]
    vmlal.s8 q8,  d0, d10
    vmlal.s8 q9,  d2, d10
    vmlal.s8 q12, d0, d11
    vmlal.s8 q13, d2, d11
    vmlal.s8 q10, d4, d10
    vmlal.s8 q11, d6, d10
    vmlal.s8 q14, d4, d11
    vmlal.s8 q15, d6, d11
    vmlal.s8 q8,  d1, d12
    vmlal.s8 q9,  d3, d12
    vmlal.s8 q12, d1, d13
    vmlal.s8 q13, d3, d13
    subs    r8, r8, #1
    ldrhne  ip, [r5], #2
    vmlal.s8 q10, d5, d12
    vmlal.s8 q11, d7, d12
    vmlal.s8 q14, d5, d13
    vmlal.s8 q15, d7, d13
    bne     .Lu3b_blk
    vpaddl.s16 q8,  q8
    vpaddl.s16 q9,  q9
    vpaddl.s16 q10, q10
    vpaddl.s16 q11, q11
    vpaddl.s16 q12, q12
    vpaddl.s16 q13, q13
    vpaddl.s16 q14, q14
    vpaddl.s16 q15, q15
    U_HSUM_Q8_Q15_TO_Q0_Q1
    cmp     r9, #0
    beq     .Lu3b_np
    vld1.32 {d4, d5, d6, d7}, [sp]
    vadd.i32 q0, q0, q2
    vadd.i32 q1, q1, q3
.Lu3b_np:
    cmp     r7, #0
    beq     .Lu3b_emit
    vst1.32 {d0, d1, d2, d3}, [sp]
    mov     r9, #1
    b       .Lu3b_chk
.Lu3b_empty:
    vmov.i32 q0, #0
    vmov.i32 q1, #0
.Lu3b_emit:
    ldr     r0, [sp, #184]
    lsl     r1, r11, #2
    ldr     r3, [sp, #176]
    ldr     r2, [sp, #168]
    mla     r2, r10, r3, r2
    add     r2, r2, r11
    U_REQUANT_4X2 r0, r1, r2, r3, ip, lr
    add     r10, r10, #4
    b       .Lu3b_m
.Lu3b_nn:
    add     r11, r11, #2
    b       .Lu3b_n
.Lu3b_done:
    U_EPILOGUE 64
    .size u3b_pw_w4a8_bcsr_4x2_neon, .-u3b_pw_w4a8_bcsr_4x2_neon

/* ---- U3c / U3d: variable-nnz BCSR ternary TL2 (K_blk=12 & K_blk=3, flush) ---- */
.macro U_TL2_BCSR name, g_per_blk, blk_chunk, idx_sh, sgn_sh
    .p2align 3
.L\name\()_bm:
    .byte 1, 2, 4, 8, 16, 32, 64, 128
    .global \name
    .type   \name, %function
    .p2align 4
\name:
    U_PROLOGUE 288
    str     r0, [sp, #256]
    str     r1, [sp, #260]
    str     r2, [sp, #264]
    str     r3, [sp, #268]
    ldr     r6, [sp, #416]
    lsl     r6, r6, #4
    str     r6, [sp, #272]
    mov     r10, #0
.L\name\()_m:
    ldr     ip, [sp, #408]
    cmp     r10, ip
    bge     .L\name\()_done
    ldr     r6, [sp, #272]
    ldr     r0, [sp, #256]
    mla     r0, r10, r6, r0
    str     r0, [sp, #276]
    mov     r11, #0
.L\name\()_n:
    ldr     ip, [sp, #412]
    cmp     r11, ip
    bge     .L\name\()_mn
    ldr     r0, [sp, #400]
    add     r0, r0, r11, lsr #2
    ldr     r1, [r0, #0]
    ldr     r2, [r0, #4]
    subs    r7, r2, r1
    mov     r9, #0
    beq     .L\name\()_empty
    ldr     r4, [sp, #264]
    add     r4, r4, r1, lsl #\idx_sh
    ldr     r5, [sp, #268]
    add     r5, r5, r1, lsl #\sgn_sh
    ldr     r0, [sp, #396]
    add     r0, r0, r1, lsl #1
    str     r0, [sp, #280]
    vmov.i8 d14, #0x0f
    adr     ip, .L\name\()_bm
    vld1.8  {d15}, [ip]
.L\name\()_chk:
    cmp     r7, #\blk_chunk
    movle   r8, r7
    movgt   r8, #\blk_chunk
    sub     r7, r7, r8
    str     r7, [sp, #284]
    ldr     r6, [sp, #276]
    ldr     r7, [sp, #272]
    ldr     lr, [sp, #280]
    ldrh    ip, [lr], #2
    U_ZERO_Q8_Q15
.L\name\()_blk:
    add     r0, r6, ip
    add     r1, r0, r7
    add     r2, r1, r7
    add     r3, r2, r7
    pld     [r4, #128]
    .rept (\g_per_blk - 1)
    U_TL2_STEP_4X16 0
    .endr
    U_TL2_STEP_4X16 1
    bne     .L\name\()_blk
    str     lr, [sp, #280]
    ldr     r7, [sp, #284]
    orrs    ip, r7, r9
    beq     .L\name\()_epi
    U_FLUSH_4X16_COND .L\name
    cmp     r7, #0
    bgt     .L\name\()_chk
    b       .L\name\()_epi
.L\name\()_empty:
    U_ZERO_Q8_Q15
.L\name\()_epi:
    U_EPI_4X16 .L\name\()_e, 392, 404, 412, 420, 260, 1
    add     r11, r11, #16
    b       .L\name\()_n
.L\name\()_mn:
    add     r10, r10, #4
    b       .L\name\()_m
.L\name\()_done:
    U_EPILOGUE 288
    .size \name, .-\name
.endm

    U_TL2_BCSR u3c_tern_tl2_bcsr_4x16_neon,    4,  60, 5, 3

/* ---- U4a: zero-flop, zero-weight ShiftConv (s=1 or s=2, C%8==0) ----
 * (in_center, shift_off, out, H, W, C, stride, in_w)
 * y-strip-mined (4 rows for W<=32, 2 rows for W<=64, 1 row for W>64) with
 * c-inner loop order and strided `pld [r0, r8, lsl #2]` so consecutive
 * 8-channel passes reuse the same 64 B L1D lines before eviction (W3A+ P2-1). */
    .global u4a_shiftconv_s8_neon
    .type   u4a_shiftconv_s8_neon, %function
    .p2align 4
u4a_shiftconv_s8_neon:
    push    {r4-r11, ip, lr}        /* 40 B; uses only d0..d3 */
    sub     sp, sp, #24             /* arg4 at [sp, #64] */
    str     r0, [sp, #0]            /* in_strip */
    str     r2, [sp, #4]            /* out_strip */
    str     r3, [sp, #8]            /* h_rem */
    str     r1, [sp, #12]           /* shift_off_base */
    ldr     r4, [sp, #64]           /* W */
    ldr     r5, [sp, #68]           /* C */
    ldr     r6, [sp, #72]           /* stride */
    ldr     r7, [sp, #76]           /* in_w */
    cmp     r5, #0
    ble     .Lu4a_done
    mul     r8, r5, r6              /* in_xs = C * stride */
    mul     r9, r7, r8              /* in_rs = in_w * C * stride */
    mul     r10, r4, r5             /* out_rs = W * C */
    mov     lr, #4
    cmp     r4, #32
    movgt   lr, #3
    cmp     r4, #48
    movgt   lr, #2
    cmp     r4, #64
    movgt   lr, #1
    str     lr, [sp, #16]           /* y_strip_max */
.Lu4a_ys:
    ldr     r3, [sp, #8]
    cmp     r3, #0
    ble     .Lu4a_done
    ldr     lr, [sp, #16]
    cmp     r3, lr
    movlt   lr, r3                  /* strip_h = min(h_rem, y_strip_max) */
    sub     r3, r3, lr
    str     r3, [sp, #8]
    ldr     r1, [sp, #12]           /* shift_off_cur */
    mov     r11, #0                 /* c */
.Lu4a_c:
    ldrd    r6, r7, [sp, #0]
    ldr     ip, [r1], #4            /* shift_off[c/8] */
    mov     r3, lr                  /* y_rem = strip_h >= 1 */
    add     r7, r7, r11             /* dst_row */
    add     r6, r6, ip              /* src_row */
.Lu4a_y:
    mov     r0, r6
    mov     r2, r7
    lsrs    ip, r4, #2
    beq     .Lu4a_x1
.Lu4a_x4:
    pld     [r0, r8, lsl #2]
    vld1.8  {d0}, [r0], r8
    vld1.8  {d1}, [r0], r8
    vld1.8  {d2}, [r0], r8
    vld1.8  {d3}, [r0], r8
    vst1.8  {d0}, [r2], r5
    vst1.8  {d1}, [r2], r5
    vst1.8  {d2}, [r2], r5
    vst1.8  {d3}, [r2], r5
    subs    ip, ip, #1
    bne     .Lu4a_x4
.Lu4a_x1:
    ands    ip, r4, #3
    beq     .Lu4a_yn
.Lu4a_x1lp:
    vld1.8  {d0}, [r0], r8
    vst1.8  {d0}, [r2], r5
    subs    ip, ip, #1
    bne     .Lu4a_x1lp
.Lu4a_yn:
    add     r6, r6, r9
    add     r7, r7, r10
    subs    r3, r3, #1
    bne     .Lu4a_y
    add     r11, r11, #8
    cmp     r11, r5
    blt     .Lu4a_c
    ldrd    r6, r7, [sp, #0]
    mla     r6, lr, r9, r6
    mla     r7, lr, r10, r7
    strd    r6, r7, [sp, #0]
    b       .Lu4a_ys
.Lu4a_done:
    add     sp, sp, #24
    pop     {r4-r11, ip, pc}
    .size u4a_shiftconv_s8_neon, .-u4a_shiftconv_s8_neon

/* ---- U4d: w5/s16-acc DW3x3 (s=1, w in [-28,28], W%2==0, C%8==0, 0 spills!) ----
 * (in_pad, w_pack, out, H, W, C, in_w, rq16)
 * 9 * 28 * 128 = 32256 <= 32767. All 9 taps + 3x4 window + rq16 in 16 Q-regs. */
    .global u4d_dw3x3_w5_s16_neon
    .type   u4d_dw3x3_w5_s16_neon, %function
    .p2align 4
u4d_dw3x3_w5_s16_neon:
    U_PROLOGUE 16                  /* arg4 at [sp, #120] */
    str     r0, [sp, #0]            /* in_pad */
    mov     r4, r1                  /* w_pack */
    str     r2, [sp, #4]            /* out */
    mov     r5, r3                  /* H */
    ldr     r6, [sp, #120]          /* W */
    ldr     r7, [sp, #124]          /* C */
    ldr     r8, [sp, #128]          /* in_w */
    mul     r8, r8, r7              /* in_rs */
    ldr     r9, [sp, #132]          /* rq16 */
    ldr     ip, [r9, #12]
    vdup.8  d9, ip                  /* zp_out */
    mov     r11, #0                 /* c */
.Lu4d_c:
    cmp     r11, r7
    bge     .Lu4d_done
    vld1.8  {d0, d1, d2, d3}, [r4]!
    vld1.8  {d4, d5, d6, d7}, [r4]!
    vld1.8  {d8}, [r4]!
    lsl     ip, r11, #1
    ldr     r0, [r9, #0]
    ldr     r1, [r9, #4]
    ldr     r2, [r9, #8]
    add     r0, r0, ip
    add     r1, r1, ip
    add     r2, r2, ip
    vld1.16 {d24, d25}, [r0]        /* q12 = bias_s16 */
    vld1.16 {d26, d27}, [r1]        /* q13 = mult_s16 */
    vld1.16 {d28, d29}, [r2]        /* q14 = neg_shift_s16 */
    ldr     r10, [sp, #0]
    add     r10, r10, r11           /* in_row0 */
    ldr     r3, [sp, #4]
    add     r3, r3, r11             /* out_ptr (advances W*C per row!) */
    mov     lr, r5                  /* y_rem */
.Lu4d_y:
    mov     r0, r10
    add     r1, r0, r8
    add     r2, r1, r8
    vld1.8  {d10}, [r0], r7
    vld1.8  {d11}, [r0], r7
    vld1.8  {d14}, [r1], r7
    vld1.8  {d15}, [r1], r7
    vld1.8  {d18}, [r2], r7
    vld1.8  {d19}, [r2], r7
    lsr     ip, r6, #1              /* x_pairs = W / 2 */
.Lu4d_x2:
    pld     [r2, #128]
    vld1.8  {d12}, [r0], r7
    vld1.8  {d13}, [r0], r7
    vmull.s8 q10, d10, d0
    vmull.s8 q11, d11, d0
    vld1.8  {d16}, [r1], r7
    vld1.8  {d17}, [r1], r7
    vmlal.s8 q10, d11, d1
    vmlal.s8 q11, d12, d1
    vmlal.s8 q10, d12, d2
    vmlal.s8 q11, d13, d2
    vld1.8  {d30}, [r2], r7
    vld1.8  {d31}, [r2], r7
    vmlal.s8 q10, d14, d3
    vmlal.s8 q11, d15, d3
    vmlal.s8 q10, d15, d4
    vmlal.s8 q11, d16, d4
    vmlal.s8 q10, d16, d5
    vmlal.s8 q11, d17, d5
    vmlal.s8 q10, d18, d6
    vmlal.s8 q11, d19, d6
    vmlal.s8 q10, d19, d7
    vmlal.s8 q11, d30, d7
    vmlal.s8 q10, d30, d8
    vmlal.s8 q11, d31, d8
    vmov    q5, q6                  /* slide row0 (hides vmlal latency!) */
    vmov    q7, q8                  /* slide row1 */
    vmov    q9, q15                 /* slide row2 */
    vqadd.s16    q10, q10, q12
    vqadd.s16    q11, q11, q12
    vqrdmulh.s16 q10, q10, q13
    vqrdmulh.s16 q11, q11, q13
    vqrshl.s16   q10, q10, q14
    vqrshl.s16   q11, q11, q14
    vqmovn.s16   d20, q10
    vqmovn.s16   d22, q11
    vqadd.s8     d20, d20, d9
    vqadd.s8     d22, d22, d9
    vst1.8  {d20}, [r3], r7
    vst1.8  {d22}, [r3], r7
    subs    ip, ip, #1
    bne     .Lu4d_x2
    add     r10, r10, r8
    subs    lr, lr, #1
    bne     .Lu4d_y
    add     r11, r11, #8
    b       .Lu4d_c
.Lu4d_done:
    U_EPILOGUE 16
    .size u4d_dw3x3_w5_s16_neon, .-u4d_dw3x3_w5_s16_neon

/* ---- U5a: MoE router (top-1/top-2 s8 + hysteresis, lowest-idx tie-break) ----
 * (feat, w[K_exp,D], bias, logits, out_top2, D, K_exp, prev_expert, hyst_margin) */
    .global u5a_moe_router_s8_neon
    .type   u5a_moe_router_s8_neon, %function
    .p2align 4
u5a_moe_router_s8_neon:
    U_PROLOGUE 0                   /* arg4 at [sp, #104] */
    mov     r4, r0                  /* feat */
    mov     r5, r1                  /* w */
    mov     r6, r2                  /* bias */
    mov     r7, r3                  /* logits_base */
    mov     r10, r3                 /* logits_cur */
    ldr     r8, [sp, #108]          /* D */
    ldr     r9, [sp, #112]          /* K_exp */
    lsr     r11, r9, #2             /* K_exp / 4 */
.Lu5a_e4:
    mov     r0, r5
    add     r1, r0, r8
    add     r2, r1, r8
    add     r3, r2, r8
    add     r5, r3, r8
    mov     ip, r4
    vmov.i32 q8,  #0
    vmov.i32 q9,  #0
    vmov.i32 q10, #0
    vmov.i32 q11, #0
    lsr     lr, r8, #4
.Lu5a_d16:
    pld     [r0, #128]
    vld1.8  {d0, d1}, [ip]!
    vld1.8  {d2, d3}, [r0]!
    vld1.8  {d4, d5}, [r1]!
    vld1.8  {d6, d7}, [r2]!
    vld1.8  {d24, d25}, [r3]!
    vmull.s8 q4, d0, d2
    vmull.s8 q5, d0, d4
    vmull.s8 q6, d0, d6
    vmull.s8 q7, d0, d24
    vmlal.s8 q4, d1, d3
    vmlal.s8 q5, d1, d5
    vmlal.s8 q6, d1, d7
    vmlal.s8 q7, d1, d25
    vpadal.s16 q8,  q4
    vpadal.s16 q9,  q5
    vpadal.s16 q10, q6
    vpadal.s16 q11, q7
    subs    lr, lr, #1
    bne     .Lu5a_d16
    vpadd.i32 d0, d16, d17
    vpadd.i32 d1, d18, d19
    vpadd.i32 d2, d20, d21
    vpadd.i32 d3, d22, d23
    vpadd.i32 d0, d0, d1
    vpadd.i32 d1, d2, d3
    vld1.32 {d2, d3}, [r6]!
    vqadd.s32 q0, q0, q1
    vst1.32 {d0, d1}, [r10]!
    subs    r11, r11, #1
    bne     .Lu5a_e4

    /* Hysteresis on prev_expert if (u32)prev_expert < K_exp */
    ldr     r0, [sp, #116]          /* prev_expert */
    cmp     r0, r9
    bhs     .Lu5a_top2
    ldr     r1, [sp, #120]          /* hyst_margin */
    ldr     r2, [r7, r0, lsl #2]
    qadd    r2, r2, r1
    str     r2, [r7, r0, lsl #2]

.Lu5a_top2:
    ldr     r0, [r7, #0]            /* v1 */
    ldr     r1, [r7, #4]            /* v2 */
    mov     r2, #0                  /* i1 */
    mov     r3, #1                  /* i2 */
    cmp     r1, r0
    ble     .Lu5a_ts
    mov     ip, r0
    mov     r0, r1
    mov     r1, ip
    mov     r2, #1
    mov     r3, #0
.Lu5a_ts:
    mov     r4, #2
.Lu5a_tlp:
    cmp     r4, r9
    bge     .Lu5a_tdone
    ldr     ip, [r7, r4, lsl #2]
    cmp     ip, r0
    ble     .Lu5a_t2
    mov     r1, r0
    mov     r3, r2
    mov     r0, ip
    mov     r2, r4
    b       .Lu5a_tn
.Lu5a_t2:
    cmp     ip, r1
    movgt   r1, ip
    movgt   r3, r4
.Lu5a_tn:
    add     r4, r4, #1
    b       .Lu5a_tlp
.Lu5a_tdone:
    ldr     r5, [sp, #104]          /* out_top2 */
    str     r2, [r5, #0]
    str     r3, [r5, #4]
    U_EPILOGUE 0
    .size u5a_moe_router_s8_neon, .-u5a_moe_router_s8_neon

/* ---- U5b: per-8x8-tile Q16 affine Q8-bilinear warp + tile SAD ----
 * (prev_y, curr_y, tile_aff, tile_sad, dirty, H, W, sad_thresh)
 * Uses only caller-saved d0, d1, q8 (no vpush). frame = 64; arg4 at [sp, #104]. */
    .global u5b_gyro_warp_tile_sad_neon
    .type   u5b_gyro_warp_tile_sad_neon, %function
    .p2align 4
u5b_gyro_warp_tile_sad_neon:
    push    {r4-r11, ip, lr}        /* 40 B */
    sub     sp, sp, #64             /* [0..7]=warp row, [8..63]=locals */
    str     r0, [sp, #8]            /* prev_y */
    str     r1, [sp, #12]           /* curr_y */
    str     r2, [sp, #16]           /* tile_aff */
    str     r3, [sp, #20]           /* tile_sad */
    ldr     r0, [sp, #104]
    str     r0, [sp, #24]           /* dirty */
    mov     r0, #0
    str     r0, [sp, #28]           /* ty_px (0, 8, ..., H-8) */
.Lu5b_ty:
    ldr     r0, [sp, #28]
    ldr     r1, [sp, #108]          /* H */
    cmp     r0, r1
    bge     .Lu5b_done
    mov     r0, #0
    str     r0, [sp, #32]           /* tx_px */
.Lu5b_tx:
    ldr     r0, [sp, #32]
    ldr     r9, [sp, #112]          /* W */
    cmp     r0, r9
    bge     .Lu5b_tyn
    ldr     r8, [sp, #108]          /* H */
    ldr     ip, [sp, #16]
    ldmia   ip!, {r0, r1, r2, r3, r4, r5}   /* u0,v0,dudx,dvdx,dudy,dvdy */
    str     ip, [sp, #16]

    /* Fast path: exact integer-pixel translation (bit-exact to Q8 bilinear!) */
    cmp     r2, #0x10000
    bne     .Lu5b_gen
    cmp     r5, #0x10000
    bne     .Lu5b_gen
    orrs    ip, r3, r4
    bne     .Lu5b_gen
    orr     ip, r0, r1
    tst     ip, #0xff00
    bne     .Lu5b_gen
    asr     r6, r0, #16             /* ix */
    asr     r7, r1, #16             /* iy */
    cmp     r6, r9
    bhs     .Lu5b_oob
    cmp     r7, r8
    bhs     .Lu5b_oob
    add     ip, r6, #8
    cmp     ip, r9
    bhi     .Lu5b_oob
    add     ip, r7, #8
    cmp     ip, r8
    bhi     .Lu5b_oob
    ldr     r0, [sp, #8]
    mla     r0, r7, r9, r0
    add     r0, r0, r6              /* pp */
    ldr     r1, [sp, #12]
    ldr     r2, [sp, #28]
    ldr     r3, [sp, #32]
    mla     r1, r2, r9, r1
    add     r1, r1, r3              /* cp */
    pld     [r0, #64]
    pld     [r1, #64]
    vld1.8  {d0}, [r0], r9
    vld1.8  {d1}, [r1], r9
    vabdl.u8 q8, d0, d1
    .rept 7
    vld1.8  {d0}, [r0], r9
    vld1.8  {d1}, [r1], r9
    vabal.u8 q8, d0, d1
    .endr
    b       .Lu5b_red

.Lu5b_gen:
    /* Save affine params; [36]=dudx, [40]=dvdx, [44]=dudy, [48]=dvdy */
    str     r2, [sp, #36]
    str     r3, [sp, #40]
    str     r4, [sp, #44]
    str     r5, [sp, #48]
    str     r0, [sp, #52]           /* u_row */
    str     r1, [sp, #56]           /* v_row */
    vmov.i16 q8, #0
    mov     r10, #0                 /* r = 0..7 */
.Lu5b_gr:
    ldr     r0, [sp, #52]           /* ur */
    ldr     r1, [sp, #56]           /* vr */
    mov     r11, #0                 /* c = 0..7 */
.Lu5b_gc:
    asr     r2, r0, #16             /* ix */
    asr     r3, r1, #16             /* iy */
    ubfx    r4, r0, #8, #8          /* fx */
    ubfx    r5, r1, #8, #8          /* fy */
    cmp     r2, r9
    bhs     .Lu5b_oob
    cmp     r3, r8
    bhs     .Lu5b_oob
    cmp     r4, #0
    mov     r6, r2
    addne   r6, r2, #1              /* ix1 */
    cmp     r6, r9
    bhs     .Lu5b_oob
    cmp     r5, #0
    mov     r7, r3
    addne   r7, r3, #1              /* iy1 */
    cmp     r7, r8
    bhs     .Lu5b_oob
    ldr     ip, [sp, #8]            /* prev_y */
    mla     lr, r3, r9, ip          /* row0 */
    ldrb    r3, [lr, r2]            /* p00 */
    ldrb    lr, [lr, r6]            /* p01 */
    sub     lr, lr, r3
    lsl     r3, r3, #8
    mla     r3, lr, r4, r3          /* top = (p00<<8) + (p01-p00)*fx */
    mla     ip, r7, r9, ip          /* row1 */
    ldrb    r7, [ip, r2]            /* p10 */
    ldrb    ip, [ip, r6]            /* p11 */
    sub     ip, ip, r7
    lsl     r7, r7, #8
    mla     r7, ip, r4, r7          /* bot */
    sub     r7, r7, r3
    lsl     r3, r3, #8
    mla     r3, r7, r5, r3
    add     r3, r3, #32768
    lsr     r3, r3, #16             /* wp in [0..255] */
    strb    r3, [sp, r11]
    ldr     ip, [sp, #36]
    ldr     lr, [sp, #40]
    add     r0, r0, ip
    add     r1, r1, lr
    add     r11, r11, #1
    cmp     r11, #8
    blt     .Lu5b_gc
    ldr     r2, [sp, #28]
    add     r2, r2, r10
    ldr     r3, [sp, #12]
    mla     r3, r2, r9, r3
    ldr     r2, [sp, #32]
    add     r3, r3, r2
    vld1.8  {d0}, [sp]
    vld1.8  {d1}, [r3]
    vabal.u8 q8, d0, d1
    ldr     r0, [sp, #52]
    ldr     r1, [sp, #56]
    ldr     r2, [sp, #44]
    ldr     r3, [sp, #48]
    add     r0, r0, r2
    add     r1, r1, r3
    str     r0, [sp, #52]
    str     r1, [sp, #56]
    add     r10, r10, #1
    cmp     r10, #8
    blt     .Lu5b_gr

.Lu5b_red:
    vpaddl.u16 q8, q8
    vpadd.u32  d16, d16, d17
    vpadd.u32  d16, d16, d16
    vmov.32 r0, d16[0]              /* sad */
    ldr     r1, [sp, #116]          /* sad_thresh */
    cmp     r0, r1
    movhi   r2, #1
    movls   r2, #0
    b       .Lu5b_store

.Lu5b_oob:
    mvn     r0, #0                  /* 0xFFFFFFFF */
    mov     r2, #1

.Lu5b_store:
    ldr     r3, [sp, #20]
    str     r0, [r3], #4
    str     r3, [sp, #20]
    ldr     r3, [sp, #24]
    strb    r2, [r3], #1
    str     r3, [sp, #24]
    ldr     r0, [sp, #32]
    add     r0, r0, #8
    str     r0, [sp, #32]
    b       .Lu5b_tx
.Lu5b_tyn:
    ldr     r0, [sp, #28]
    add     r0, r0, #8
    str     r0, [sp, #28]
    b       .Lu5b_ty
.Lu5b_done:
    add     sp, sp, #64
    pop     {r4-r11, ip, pc}
    .size u5b_gyro_warp_tile_sad_neon, .-u5b_gyro_warp_tile_sad_neon

/* ---- U5c: live-view YCbCr 4:2:2 4x4 subsample -> s8 luma (Y - 128) ----
 * (src_ycc, out_s8, out_h, out_w [mult of 8], src_row_stride [>= out_w*8]) */
    .global u5c_ycc422_down4_s8_neon
    .type   u5c_ycc422_down4_s8_neon, %function
    .p2align 4
u5c_ycc422_down4_s8_neon:
    push    {r4-r7}                 /* 16 B */
    ldr     r4, [sp, #16]
    lsl     r4, r4, #2              /* 4 * src_row_stride */
    vmov.i8 d16, #0x80
    cmp     r2, #0
    beq     .Lu5c_done
.Lu5c_y:
    mov     r5, r0
    lsr     r6, r3, #3
.Lu5c_x8:
    pld     [r5, #192]
    vld4.16 {d0, d1, d2, d3}, [r5]!
    vld4.16 {d4, d5, d6, d7}, [r5]!
    vuzp.8  d0, d4
    veor    d0, d0, d16
    vst1.8  {d0}, [r1]!
    subs    r6, r6, #1
    bne     .Lu5c_x8
    add     r0, r0, r4
    subs    r2, r2, #1
    bne     .Lu5c_y
.Lu5c_done:
    pop     {r4-r7}
    bx      lr
    .size u5c_ycc422_down4_s8_neon, .-u5c_ycc422_down4_s8_neon

    .section .note.GNU-stack,"",%progbits
