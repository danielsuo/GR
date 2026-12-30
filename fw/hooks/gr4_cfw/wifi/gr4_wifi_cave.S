/*
 * Clean-room ARM32 (A32, soft-float, zero VFP/NEON, AP=6 RO, XN=0) Wi-Fi &
 * GR World connectivity shim pack (Pillar 4) for Ricoh GR IV (KB636) v1.21
 * (v1.21-gr4.1).
 *
 * Base VA: WIFI_RO_EXT = 0x54460000 (reserved 0x2000 = 8,192 B,
 *          0x54460000..0x54462000; L1 MMU 0x544 @ 0x53005510 = 0x5441c826,
 *          AP=6 RO, XN=0).
 *
 * Zero proprietary firmware bytes. Zero .data/.bss/.rodata/.got/.plt.
 * Zero VFP/NEON instructions.
 *
 * Dual fail-closed kill-switch (warm-boot-safe):
 *   1. Auto-zeroed .data-tail CFW_KILLSW @ 0x550584f4 (copied from 12 zero
 *      bytes at LMA 0x5440cdf4..0x5440ce00 by stock CRT 0x5300038c..0x530003a4
 *      on every cold and warm boot before secondary cores are released):
 *        +0x00 u32 cfw_boot_magic   (must equal 0x47523431 "GR41")
 *        +0x04 u32 cfw_enable_flags (b31 master, b26 wifi T1, b27 wifi T2)
 *        +0x08 u32 cfw_fault_flags  (any required bit set bypasses to stock)
 *      Tier 1 requires b31 | b26 (0x84000000) armed and un-faulted.
 *      Tier 2 requires b31 | b26 | b27 (0x8c000000) armed and un-faulted.
 *   2. GR4_WIFI_STATE.magic @ 0x50ac1040 == 0x46573447 ("G4WF" LE), read only
 *      after CFW_KILLSW passes with an SMP dmb ish acquire barrier.
 *      (Zeroed on every boot by gr4_boot_gate.S wiping 0x50ac0000..0x50ac1060;
 *      populated by Core 3 rc.local only after G4LX 0x50ac1000 passes.)
 *
 * When disabled, every shim executes 100% stock behavior with ZERO reads of
 * 0x50ac1040 (when CFW_KILLSW is off) and ZERO writes to GR4_WIFI_STATE or any
 * stock global/object (only balanced 8-byte-aligned caller-stack push/pop).
 *
 * GR4_WIFI_STATE (32 B @ 0x50ac1040, L1 0x50a @ 0x53005428 = 0x50a14c22:
 *                 AP=3 RW, Shareable, Non-Cacheable; single-writer words):
 *   +0x00 u32 magic              (Core 3 writes last: 0x46573447 "G4WF" LE)
 *   +0x04 u32 flags              (Core 3 writes: WF_F_* bitmask below)
 *   +0x08 u32 handoff_grace_s    (Core 3 writes: 0 -> 60, clamped [10, 180])
 *   +0x0c u32 reconnect_grace_s  (Core 3 writes: 0 -> 30, clamped [5, 120])
 *   +0x10 u32 lx_state           (Core 3 writes: b0 = ap_starting)
 *   +0x14 u32 rtos_grace         (A7RTOS APP OnTick only:
 *                                   [15:0]  grace_rem_s
 *                                   [23:16] prev_raw {0, 1, 2}
 *                                   [31:24] reserved 0)
 *   +0x18 u32 rtos_inhibit_cnt   (A7RTOS APP OnTick only: wrapping diag count)
 *   +0x1c u32 reserved           (0)
 */
    .syntax unified
    .arch armv7-a
    .arm

    .equ CFW_KILLSW_VA,          0x550584f4
    .equ CFW_BOOT_MAGIC,         0x47523431   /* "GR41" */
    .equ CFW_WF_T1_ARM_MASK,     0x84000000   /* b31 master | b26 wifi T1 */
    .equ CFW_WF_T2_ARM_MASK,     0x8c000000   /* b31 master | b26 T1 | b27 T2 */

    .equ WF_STATE_VA,            0x50ac1040
    .equ WF_MAGIC,               0x46573447   /* "G4WF" LE */

    .equ WF_F_HANDOFF_GRACE,     0x0001       /* T1: bounded Sleep/APO grace */
    .equ WF_F_UNIQUE_APO_GUARD,  0x0002       /* T1: block unique-APO w/ STA */
    .equ WF_F_IPC_TIMEOUT_15S,   0x0004       /* T2: 10s -> 15s WirelessIpc */

    .equ WF_LX_AP_STARTING,      0x0001

    .equ WF_DEF_HANDOFF_S,       60
    .equ WF_MIN_HANDOFF_S,       10
    .equ WF_MAX_HANDOFF_S,       180

    .equ WF_DEF_RECONN_S,        30
    .equ WF_MIN_RECONN_S,        5
    .equ WF_MAX_RECONN_S,        120

    /* Stock HTCommState static singleton (0x535fcc38):
     *   guard @ 0x550a22e0 (bit 0 = initialized)
     *   obj   @ 0x550a22e4, raw wlan_state u8 @ +0x05 (0x550a22e9),
     *           written by HTCommState::SetWlan @ 0x535fcca4 (0, 1, or 2).
     */
    .equ HTCOMM_GUARD_VA,        0x550a22e0
    .equ HTCOMM_RAW_WLAN_OFF,    9            /* (0x550a22e4 - 0x550a22e0) + 5 */

    .equ IPC_TMO_STOCK_MS,       10000        /* 0x2710 */
    .equ IPC_TMO_EXT_MS,         15000        /* 0x3a98 (matches stock cmd 14) */

    .section .text.wf_t1, "ax", %progbits
    .balign 4

/*
 * wf_read_t1_flags / wf_read_t2_flags
 * Returns: r12 = GR4_WIFI_STATE.flags (0 if disabled/faulted/unarmed),
 *          r3  = WF_STATE_VA when r12 != 0 (undefined when r12 == 0).
 * Clobbers: r2, r3, r12, CPSR. Preserves r0, r1, r4-r11, lr. Zero stack.
 */
    .global wf_read_t1_flags
    .type wf_read_t1_flags, %function
wf_read_t1_flags:
    mov     r2, #CFW_WF_T1_ARM_MASK
    b       .Lwf_read_mask

    .global wf_read_t2_flags
    .type wf_read_t2_flags, %function
wf_read_t2_flags:
    mov     r2, #CFW_WF_T2_ARM_MASK

.Lwf_read_mask:
    movw    r3, #:lower16:CFW_KILLSW_VA
    movt    r3, #:upper16:CFW_KILLSW_VA
    ldr     r12, [r3, #0x04]                  /* cfw_enable_flags */
    and     r12, r12, r2
    cmp     r12, r2
    bne     .Lwf_off
    ldr     r12, [r3, #0x08]                  /* cfw_fault_flags */
    tst     r12, r2
    bne     .Lwf_off
    ldr     r12, [r3, #0x00]                  /* cfw_boot_magic */
    movw    r2, #:lower16:CFW_BOOT_MAGIC
    movt    r2, #:upper16:CFW_BOOT_MAGIC
    cmp     r12, r2
    bne     .Lwf_off
    dmb     ish                               /* acquire before NC state read */
    movw    r3, #:lower16:WF_STATE_VA
    movt    r3, #:upper16:WF_STATE_VA
    ldr     r12, [r3, #0x00]                  /* GR4_WIFI_STATE.magic */
    movw    r2, #:lower16:WF_MAGIC
    movt    r2, #:upper16:WF_MAGIC
    cmp     r12, r2
    bne     .Lwf_off
    dmb     ish
    ldr     r12, [r3, #0x04]                  /* GR4_WIFI_STATE.flags */
    bx      lr
.Lwf_off:
    mov     r12, #0
    bx      lr

/*
 * wf_eval_grace (internal, called once per 1 Hz OnTick when r3 == WF_STATE_VA
 *                and WF_F_HANDOFF_GRACE is set).
 * Returns: r0 = 1 if Sleep/APO should be inhibited this tick, 0 otherwise.
 * Clobbers: r0, r1, r2, r12, CPSR. Preserves r3, r4-r11, lr. Zero stack.
 */
    .type wf_eval_grace, %function
wf_eval_grace:
    /* Read raw HTCommState.wlan_state without invoking __cxa_guard_acquire. */
    movw    r1, #:lower16:HTCOMM_GUARD_VA
    movt    r1, #:upper16:HTCOMM_GUARD_VA
    ldr     r2, [r1, #0]
    tst     r2, #1
    moveq   r0, #0
    beq     .Lwg_have_raw
    dmb     ish
    ldrb    r0, [r1, #HTCOMM_RAW_WLAN_OFF]
.Lwg_have_raw:
    cmp     r0, #2
    beq     .Lwg_connected
    cmp     r0, #1
    beq     .Lwg_handoff
    ldr     r1, [r3, #0x10]                   /* Core 3 lx_state */
    tst     r1, #WF_LX_AP_STARTING
    bne     .Lwg_handoff

    /* Idle / WLAN off: clear rtos_grace only if non-zero. */
    ldr     r1, [r3, #0x14]
    cmp     r1, #0
    movne   r1, #0
    strne   r1, [r3, #0x14]
    mov     r0, #0
    bx      lr

.Lwg_connected:
    mov     r1, #(2 << 16)                    /* prev_raw = 2, grace_rem = 0 */
    str     r1, [r3, #0x14]
    mov     r0, #0
    bx      lr

.Lwg_handoff:
    ldr     r1, [r3, #0x14]
    uxth    r2, r1                            /* grace_rem_s */
    ubfx    r12, r1, #16, #8                  /* prev_raw */
    cmp     r12, #1
    beq     .Lwg_tick_down
    cmp     r12, #2
    beq     .Lwg_load_reconn

    /* Fresh 0 -> 1 handoff: load handoff_grace_s (0 -> 60, clamp [10, 180]). */
    ldr     r2, [r3, #0x08]
    cmp     r2, #0
    moveq   r2, #WF_DEF_HANDOFF_S
    cmp     r2, #WF_MIN_HANDOFF_S
    movlo   r2, #WF_MIN_HANDOFF_S
    cmp     r2, #WF_MAX_HANDOFF_S
    movhi   r2, #WF_MAX_HANDOFF_S
    b       .Lwg_store

.Lwg_load_reconn:
    /* 2 -> 1 drop: load reconnect_grace_s (0 -> 30, clamp [5, 120]). */
    ldr     r2, [r3, #0x0c]
    cmp     r2, #0
    moveq   r2, #WF_DEF_RECONN_S
    cmp     r2, #WF_MIN_RECONN_S
    movlo   r2, #WF_MIN_RECONN_S
    cmp     r2, #WF_MAX_RECONN_S
    movhi   r2, #WF_MAX_RECONN_S
    b       .Lwg_store

.Lwg_tick_down:
    cmp     r2, #0
    moveq   r0, #0                            /* grace expired: allow stock */
    bxeq    lr
    sub     r2, r2, #1

.Lwg_store:
    orr     r1, r2, #(1 << 16)                /* prev_raw = 1 | grace_rem_s */
    str     r1, [r3, #0x14]
    cmp     r2, #0
    moveq   r0, #0
    bxeq    lr
    ldr     r1, [r3, #0x18]                   /* rtos_inhibit_cnt++ */
    add     r1, r1, #1
    str     r1, [r3, #0x18]
    mov     r0, #1
    bx      lr

/*
 * WF-RT-T1-01 @ 0x532611d0 (replaces `bl 0x532606e0` CanEnterSleep).
 * Entry: r0 = AppShutDownModel*. Returns: r0 = 0 (inhibit + stock refreshes
 *        idle_ts @ 0x532612e8) or stock CanEnterSleep(r0).
 */
    .global wf_can_enter_sleep
    .type wf_can_enter_sleep, %function
wf_can_enter_sleep:
    push    {r4, lr}
    mov     r4, r0
    bl      wf_read_t1_flags
    tst     r12, #WF_F_HANDOFF_GRACE
    beq     .Lcs_stock
    bl      wf_eval_grace
    cmp     r0, #0
    beq     .Lcs_stock
    mov     r0, #0
    pop     {r4, pc}
.Lcs_stock:
    mov     r0, r4
    pop     {r4, lr}
    b       stock_asm_can_enter_sleep         /* 0x532606e0 */

/*
 * WF-RT-T1-02 @ 0x5326126c (replaces `bl 0x532607a0` IsApoAllowed).
 * Entry: r0 = AppShutDownModel*.
 * When armed and GetWlanState() in {2, 3}:
 *   - latches prev_raw = 2 in GR4_WIFI_STATE+0x14 (if WF_F_HANDOFF_GRACE),
 *   - refreshes this->idle_ts (r4 + 0x20) via stock 0x53909b08 (closes the
 *     0x53261274 stale-timestamp race before AppEvent 0x13e is dequeued),
 *   - if WF_F_UNIQUE_APO_GUARD is set, overrides stock_ret=1 -> 0 so
 *     MobileAppGuideController unique APO (0x53238a7c) cannot power off
 *     during an active GR World session.
 */
    .global wf_is_apo_allowed
    .type wf_is_apo_allowed, %function
wf_is_apo_allowed:
    push    {r4, r5, r6, lr}
    mov     r4, r0
    bl      wf_read_t1_flags
    tst     r12, #(WF_F_HANDOFF_GRACE | WF_F_UNIQUE_APO_GUARD)
    beq     .Lia_stock
    mov     r5, r12                           /* saved flags */
    mov     r0, r4
    bl      stock_asm_is_apo_allowed          /* 0x532607a0 */
    mov     r6, r0                            /* saved stock_ret */
    bl      stock_get_sys_data_mgr            /* 0x53750a58 */
    ldr     r0, [r0, #4]
    bl      stock_get_wlan_state              /* 0x5377c4f4 */
    sub     r0, r0, #2
    cmp     r0, #1
    bhi     .Lia_ret_stock

    /* Active GR World STA connected/transferring (wlan_state in {2, 3}). */
    movw    r3, #:lower16:WF_STATE_VA
    movt    r3, #:upper16:WF_STATE_VA
    tst     r5, #WF_F_HANDOFF_GRACE
    beq     .Lia_chk_uapo
    mov     r1, #(2 << 16)
    str     r1, [r3, #0x14]
    cmp     r6, #0                            /* only refresh if APO inhibited */
    bne     .Lia_chk_uapo
    add     r0, r4, #0x20                     /* &this->idle_ts */
    bl      stock_get_tick                    /* 0x53909b08 */
    b       .Lia_ret_stock
.Lia_chk_uapo:
    tst     r5, #WF_F_UNIQUE_APO_GUARD
    beq     .Lia_ret_stock
    cmp     r6, #0
    beq     .Lia_ret_stock
    ldr     r1, [r3, #0x18]                   /* r3 still WF_STATE_VA */
    add     r1, r1, #1
    str     r1, [r3, #0x18]
    add     r0, r4, #0x20                     /* keep idle_ts fresh on override */
    bl      stock_get_tick                    /* 0x53909b08 */
    mov     r0, #0
    pop     {r4, r5, r6, pc}
.Lia_ret_stock:
    mov     r0, r6
    pop     {r4, r5, r6, pc}
.Lia_stock:
    mov     r0, r4
    pop     {r4, r5, r6, lr}
    b       stock_asm_is_apo_allowed          /* 0x532607a0 */

/*
 * WF-RT-T1-03 @ 0x5326127c (replaces `bl 0x53260818` CanEnterApo).
 * Mutually exclusive with 0x532611d0 on every AppShutDownModel::OnTick pass.
 * Entry: r0 = AppShutDownModel*. Returns: r0 = 0 (inhibit + stock refreshes
 *        idle_ts @ 0x532612e8) or stock CanEnterApo(r0).
 */
    .global wf_can_enter_apo
    .type wf_can_enter_apo, %function
wf_can_enter_apo:
    push    {r4, lr}
    mov     r4, r0
    bl      wf_read_t1_flags
    tst     r12, #WF_F_HANDOFF_GRACE
    beq     .Lca_stock
    bl      wf_eval_grace
    cmp     r0, #0
    beq     .Lca_stock
    mov     r0, #0
    pop     {r4, pc}
.Lca_stock:
    mov     r0, r4
    pop     {r4, lr}
    b       stock_asm_can_enter_apo           /* 0x53260818 */

    .global wf_t1_end
wf_t1_end:

    .section .text.wf_t2, "ax", %progbits
    .balign 4

/*
 * WF-RT-T2-01 @ 0x535f393c (replaces `bl 0x53903d38` in WirelessIpc::WaitResponse).
 * Entry: r0 = &evflag, r1 = mask, r2 = &out, r3 = timeout_ms.
 * When Tier 2 (b31|b26|b27) and WF_F_IPC_TIMEOUT_15S are armed, extends
 * stock 10,000 ms (0x2710) -> 15,000 ms (0x3a98, matching stock cmd 14).
 * Preserves r0, r1, r2, r4-r11, lr; 8-byte-aligned stack frame.
 */
    .global wf_ipc_wait_resp
    .type wf_ipc_wait_resp, %function
wf_ipc_wait_resp:
    push    {r2, r3, r4, lr}
    bl      wf_read_t2_flags
    pop     {r2, r3, r4, lr}
    tst     r12, #WF_F_IPC_TIMEOUT_15S
    beq     .Liw_go
    movw    r12, #IPC_TMO_STOCK_MS
    cmp     r3, r12
    movweq  r3, #IPC_TMO_EXT_MS
.Liw_go:
    b       stock_evflag_wait                 /* 0x53903d38 */

    .global wf_t2_end
wf_t2_end:
