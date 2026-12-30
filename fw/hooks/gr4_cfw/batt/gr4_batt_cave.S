/*
 * Clean-room ARM32 (A32, soft-float, zero VFP/NEON, AP=6 RO, XN=0) battery-life
 * shim pack ("Eco-Instant") for Ricoh GR IV (KB636) v1.21 (v1.21-gr4.1).
 *
 * Base VA: GR4_BATT_RO_EXT_VA = 0x54450000 (reserved 0x800 = 2,048 B, inside
 *          the 0x54450000..0x54460000 battery RO-extension window; L1 MMU
 *          0x544 = 0x5441c826, AP=6 RO, XN=0).
 *
 * Zero proprietary firmware bytes. Zero .data/.bss/.rodata/.got/.plt.
 * Zero VFP/NEON instructions.
 *
 * Dual fail-closed kill-switch (warm-boot-safe):
 *   1. Auto-zeroed .data-tail CFW_KILLSW @ 0x550584f4 (copied from 12 zero
 *      bytes at LMA 0x5440cdf4..0x5440ce00 by stock 0x5300038c..0x530003a4 on
 *      every cold and warm boot before secondary cores are released):
 *        +0x00 u32 cfw_boot_magic   (must equal 0x47523431 "GR41")
 *        +0x04 u32 cfw_enable_flags (b31 master, b24 battery T1, b25 battery T2)
 *        +0x08 u32 cfw_fault_flags  (matching sticky fault bits; any required
 *                                    bit set immediately bypasses to stock)
 *      Tier 1 requires b31 | b24 armed and un-faulted.
 *      Tier 2 requires b31 | b24 | b25 armed and un-faulted.
 *   2. GR4_BATT_STATE.magic @ 0x50ac1020 == 0x54423447 ("G4BT" LE), read only
 *      after CFW_KILLSW passes with an SMP dmb ish acquire barrier.
 *
 * When disabled, every shim executes 100% stock behavior with ZERO reads of
 * 0x50ac1020 (when CFW_KILLSW is off) and ZERO writes to GR4_BATT_STATE,
 * GR4_UI_STATE, or any stock global/object (only balanced caller-stack
 * push/pop on shims that save lr/regs; BT-T1-01/T2-01/T2-02 use zero stack).
 *
 * GR4_BATT_STATE (32 B @ 0x50ac1020, L1 0x50a14c22: AP=3 RW, Shareable, NC):
 *   +0x00 u32 magic              (0x54423447 "G4BT", written last w/ dsb sy)
 *   +0x04 u32 flags              (bitmask below)
 *   +0x08 u16 imu_thresh_halfdeg (0 -> 30 = 15.0 deg; 0xffff = button-only)
 *   +0x0a u16 monps_ms           (0 -> 3000; clamped [1000, 30000])
 *   +0x0c u16 sleep_cap_s        (0 -> 10;   clamped [3, 1800])
 *   +0x0e u16 lpm_demote_s       (0 -> 20;   clamped [5, 600])
 *   +0x10 s16 last_roll          (runtime, 0.5 deg/LSB)
 *   +0x12 s16 last_pitch         (runtime, 0.5 deg/LSB)
 *   +0x14 u16 sleep_ticks        (runtime, 1 s ticks in Sleep)
 *   +0x16 u8  imu_init           (runtime, 0 until first anchor)
 *   +0x17 u8  dim_nt             (0 -> 13;   clamped [13, 41])
 *   +0x18 u8  reserved[8]
 */
    .syntax unified
    .arch armv7-a
    .arm

    .equ CFW_KILLSW_VA,         0x550584f4
    .equ CFW_BOOT_MAGIC,        0x47523431   /* "GR41" */
    .equ CFW_BT_T1_ARM_MASK,    0x81000000   /* b31 master | b24 battery T1 */
    .equ CFW_BT_T2_ARM_MASK,    0x83000000   /* b31 master | b24 T1 | b25 T2 */
    .equ BT_STATE_VA,           0x50ac1020
    .equ BT_MAGIC,              0x54423447   /* "G4BT" LE */
    .equ UI_MAGIC,              0x55493447   /* "G4IU" LE */

    .equ BT_F_MONPS_SLEEP_FIX,  0x0001
    .equ BT_F_IMU_DEADBAND,     0x0002
    .equ BT_F_MONPS_FAST,       0x0004
    .equ BT_F_SLEEP_CAP,        0x0008
    .equ BT_F_MONPS_DIM13,      0x0010
    .equ BT_F_AUTOBRIGHT_ECO,   0x0020
    .equ BT_F_AUTOBRIGHT_PAUSE, 0x0040
    .equ BT_F_LPM_DEMOTE,       0x0080
    /* 0x0100 BT_F_LX_WEBAPID_LAZY, 0x0200 BT_F_LX_QUIET_LOG (Core 3) */
    .equ BT_F_IDLE_WFI,         0x0400
    .equ BT_F_QUIET_RTOS_LOG,   0x0800
    .equ BT_F_WL_LAZY_BOOT,     0x1000
    /* 0x2000 BT_F_LX_POLL_COALESCE, 0x4000 BT_F_LX_BLE_ADV_SLOW (Core 3) */
    /* 0x8000 BT_F_EXS_GATE (deferred pending silicon probe) */

    .section .text.bt_t1, "ax", %progbits
    .p2align 2

/* Helpers: bt_read_flags (Tier 1) and bt_read_t2_flags (Tier 2)
 * Out: r12 = GR4_BATT_STATE.flags (0 if kill-switch off, faulted, or magic
 *      mismatch), r3 = BT_STATE_VA (when r12 != 0).
 * Clobbers: r2, r3, r12, CPSR. Preserves r0, r1, r4-r11, lr, sp.
 * Zero stores, zero stack. Fast-path off never reads NC 0x50ac1020.
 */
    .global bt_read_flags
    .type bt_read_flags, %function
bt_read_flags:
    mov     r2, #CFW_BT_T1_ARM_MASK
    b       .Lread_flags_mask

    .global bt_read_t2_flags
    .type bt_read_t2_flags, %function
bt_read_t2_flags:
    mov     r2, #CFW_BT_T2_ARM_MASK

.Lread_flags_mask:
    movw    r3, #:lower16:CFW_KILLSW_VA
    movt    r3, #:upper16:CFW_KILLSW_VA
    ldr     r12, [r3, #0x04]            /* cfw_enable_flags */
    and     r12, r12, r2
    cmp     r12, r2
    bne     .Lflags_off
    ldr     r12, [r3, #0x08]            /* cfw_fault_flags */
    tst     r12, r2
    bne     .Lflags_off
    ldr     r12, [r3, #0x00]            /* cfw_boot_magic */
    movw    r2, #:lower16:CFW_BOOT_MAGIC
    movt    r2, #:upper16:CFW_BOOT_MAGIC
    cmp     r12, r2
    bne     .Lflags_off
    dmb     ish                         /* SMP acquire before reading NC state */
    movw    r3, #:lower16:BT_STATE_VA
    movt    r3, #:upper16:BT_STATE_VA
    ldr     r12, [r3, #0x00]            /* GR4_BATT_STATE.magic */
    movw    r2, #:lower16:BT_MAGIC
    movt    r2, #:upper16:BT_MAGIC
    cmp     r12, r2
    bne     .Lflags_off
    dmb     ish                         /* SMP acquire before reading flags/cfg */
    ldr     r12, [r3, #0x04]            /* GR4_BATT_STATE.flags */
    bx      lr
.Lflags_off:
    mov     r12, #0
    bx      lr

/* BT-T1-01 @ 0x53261248: bl 0x53260bc4 (AppShutDownModel::ExitMonPS(r0=this))
 * Fix stock v1.21 defect B2: do not exit MonPS on IMU tilt while
 * [this+0x40] (in_sleep) != 0. Direct user-wake callers stay untouched.
 */
    .global bt_exit_monps_guard
    .type bt_exit_monps_guard, %function
bt_exit_monps_guard:
    mov     r1, lr
    bl      bt_read_flags
    mov     lr, r1
    tst     r12, #BT_F_MONPS_SLEEP_FIX
    beq     stock_asm_exit_monps
    ldrb    r2, [r0, #0x40]
    cmp     r2, #0
    bxne    lr
    b       stock_asm_exit_monps

/* BT-T1-02a @ 0x53261218: bl 0x53260ccc (AppShutDownModel::HasImuMoved(r0=this))
 * Fix stock v1.21 defect B1: pure-integer A32 deadband (default 30 half-deg =
 * 15.0 deg; 0xffff = button/dial/touch/S1-only wake).
 * BT-T1-02b @ 0x53261648: bl 0x53260ccc (re-anchor baseline on user input).
 */
    .global bt_imu_moved
    .type bt_imu_moved, %function
bt_imu_moved:
    mov     r1, #0
    b       .Limu_common

    .global bt_imu_anchor
    .type bt_imu_anchor, %function
bt_imu_anchor:
    mov     r1, #1

.Limu_common:
    push    {r4, r5, r6, r7, r8, lr}
    mov     r4, r0
    mov     r8, r1
    bl      bt_read_flags
    tst     r12, #BT_F_IMU_DEADBAND
    beq     .Limu_stock
    mov     r6, r3                      /* r6 = BT_STATE_VA */
    bl      stock_get_sys_data_mgr      /* 0x53750a58 */
    ldr     r5, [r0, #0x04]
    mov     r0, r5
    bl      stock_get_level_roll        /* 0x5377be84 (s16 -> s32, 0.5 deg/LSB) */
    mov     r7, r0
    mov     r0, r5
    bl      stock_get_level_pitch       /* 0x5377bec8 (s16 -> s32, 0.5 deg/LSB) */
    mov     r5, r0                      /* r7 = roll, r5 = pitch */
    ldrb    r2, [r6, #0x16]             /* imu_init */
    cmp     r2, #0
    beq     .Limu_store_zero
    cmp     r8, #0
    bne     .Limu_store_zero            /* explicit anchor on user event */
    ldrh    r3, [r6, #0x08]             /* imu_thresh_halfdeg */
    cmp     r3, #0
    moveq   r3, #30                     /* default 15.0 deg */
    ldrsh   r0, [r6, #0x10]             /* last_roll */
    subs    r0, r0, r7
    rsbmi   r0, r0, #0
    cmp     r0, r3
    bhi     .Limu_store_one
    ldrsh   r0, [r6, #0x12]             /* last_pitch */
    subs    r0, r0, r5
    rsbmi   r0, r0, #0
    cmp     r0, r3
    bhi     .Limu_store_one
    mov     r0, #0
    pop     {r4, r5, r6, r7, r8, pc}
.Limu_store_one:
    strh    r7, [r6, #0x10]
    strh    r5, [r6, #0x12]
    mov     r0, #1
    pop     {r4, r5, r6, r7, r8, pc}
.Limu_store_zero:
    mov     r2, #1
    strh    r7, [r6, #0x10]
    strh    r5, [r6, #0x12]
    strb    r2, [r6, #0x16]
    mov     r0, #0
    pop     {r4, r5, r6, r7, r8, pc}
.Limu_stock:
    mov     r0, r4
    pop     {r4, r5, r6, r7, r8, lr}
    b       stock_asm_has_imu_moved

/* BT-T1-03 @ 0x53261308: bl 0x53260ae8 (GetMonPSTimeMs -> u64 r0:r1)
 * Default 5000 ms -> 3000 ms (clamped [1000, 30000]); preserves 0 when OFF
 * and preserves full u64 r0:r1 when disabled.
 */
    .global bt_get_monps_ms
    .type bt_get_monps_ms, %function
bt_get_monps_ms:
    push    {r4, lr}
    bl      stock_asm_get_monps_ms
    orrs    r4, r0, r1
    popeq   {r4, pc}
    bl      bt_read_flags
    tst     r12, #BT_F_MONPS_FAST
    popeq   {r4, pc}
    ldrh    r0, [r3, #0x0a]
    cmp     r0, #0
    movweq  r0, #3000
    cmp     r0, #1000
    movlo   r0, #1000
    movw    r2, #30000
    cmp     r0, r2
    movhi   r0, r2
    mov     r1, #0
    pop     {r4, pc}

/* BT-T1-04 @ 0x53261354: bl 0x5329f788 (UserData::GetSleepSec -> s32 r0)
 * Caps active Sleep timeout (default 10 s, clamped [3, 1800]); preserves
 * -1 (Off), 0, and any user setting <= cap.
 */
    .global bt_get_sleep_sec
    .type bt_get_sleep_sec, %function
bt_get_sleep_sec:
    push    {r4, lr}
    bl      stock_ud_get_sleep_sec
    cmp     r0, #0
    pople   {r4, pc}
    bl      bt_read_flags
    tst     r12, #BT_F_SLEEP_CAP
    popeq   {r4, pc}
    ldrh    r1, [r3, #0x0c]
    cmp     r1, #0
    moveq   r1, #10
    cmp     r1, #3
    movlo   r1, #3
    movw    r2, #1800
    cmp     r1, r2
    movhi   r1, r2
    cmp     r0, r1
    movgt   r0, r1
    pop     {r4, pc}

/* BT-T1-05a @ 0x5326b614 & BT-T1-05b @ 0x5326b674: bl 0x5392371c
 * Args: r0=screen, r1=1, r2=mode, r3=mon_ps, [sp]=lvl, [sp+4]=auto_nt, [sp+8]=flag.
 * When mon_ps != 0 and enabled: pass mode=0 (Auto) and auto_nt=dim_nt
 * (default 13 nt = stock Outdoor -2 floor, clamped [13, 41]).
 * Outdoor -2 (mode=2) is already 13 nt in stock, so keep it on the stock path
 * so a custom dim_nt > 13 never brightens Outdoor -2.
 * Leaves fenced ScreenLcd (0x53930500..0x53932500) 0 bytes modified.
 */
    .global bt_set_lcd_brightness
    .type bt_set_lcd_brightness, %function
bt_set_lcd_brightness:
    cmp     r3, #0
    beq     stock_screen_set_brightness
    cmp     r2, #2
    beq     stock_screen_set_brightness
    push    {r2, r3, r4, lr}            /* 16 B -> caller [sp+4] is at [sp+20] */
    bl      bt_read_flags
    tst     r12, #BT_F_MONPS_DIM13
    beq     .Lbl_done
    ldrb    r4, [r3, #0x17]
    cmp     r4, #13
    movlo   r4, #13
    cmp     r4, #41
    movhi   r4, #41
    mov     r2, #0
    str     r2, [sp, #0]                /* overwrite saved r2 (mode = 0) */
    str     r4, [sp, #20]               /* overwrite caller [sp+4] (auto_nt) */
.Lbl_done:
    pop     {r2, r3, r4, lr}
    b       stock_screen_set_brightness

/* BT-T1-06 @ 0x5326b464: bl 0x5326a7c4 (ScreenModel::CalcAutoBrightNt -> u32 r0)
 * Scales Auto-only luminance by 8/10 (0.80x, 1050 -> 840 nt), floor >= 53 nt.
 */
    .global bt_autobright_scale
    .type bt_autobright_scale, %function
bt_autobright_scale:
    push    {r4, lr}
    bl      stock_calc_autobright_nt
    bl      bt_read_flags
    tst     r12, #BT_F_AUTOBRIGHT_ECO
    popeq   {r4, pc}
    lsl     r0, r0, #3                  /* r0 * 8 (max 1050 * 8 = 8400) */
    movw    r2, #0xcccd
    movt    r2, #0xcccc
    umull   r4, r1, r0, r2
    lsr     r0, r1, #3                  /* floor(r0 * 8 / 10) */
    cmp     r0, #53
    movlo   r0, #53
    pop     {r4, pc}

/* BT-T1-07 @ 0x5326b6a0: bl 0x53261a4c (AppTimerModel::Start(r0, r1=40, r2=this+4))
 * Pauses 25 Hz Auto-Brightness timer while mon_ps ([this+0xb] == [r2+7]) != 0.
 * Clears [this+0x25] ([r2+0x21]) so ExitMonPS snaps to target immediately.
 */
    .global bt_autobright_timer
    .type bt_autobright_timer, %function
bt_autobright_timer:
    ldrb    r3, [r2, #0x07]             /* ScreenModel.mon_ps */
    cmp     r3, #0
    beq     stock_app_timer_start
    push    {r2, lr}
    bl      bt_read_flags
    pop     {r2, lr}
    tst     r12, #BT_F_AUTOBRIGHT_PAUSE
    beq     stock_app_timer_start
    mov     r0, #0
    strb    r0, [r2, #0x21]             /* ScreenModel+0x25 = 0 */
    bx      lr                          /* caller stores timer_id=0 at [r4+0x20] */

/* BT-T1-08 @ 0x53261254: bl 0x53260d7c (AppShutDownModel::StartTimer(r0=this, r1=1000))
 * Two-stage DISPOFF -> SLPIN demotion paired with Instant-UI UI-T1-02:
 * after lpm_demote_s (default 20 s, clamped [5, 600]) in Sleep with
 * GR4_UI_STATE.lpm_bl_only (@ ui_state_va + 0x08 = 0x58fe2008) == 1, clears
 * lpm_bl_only = 0 with dmb ish and calls ScreenModel::PowerOff (0x5326b7d4).
 *
 * Wake-safety & idempotence note: stock LowPowerModeController (0x53dcb000,
 * RTTI 0x53dcafd0) already invokes ScreenModel::PowerOff (0x5326b7d4) in
 * onEnter (0x531bb6dc -> 0x531bb704) and unconditionally invokes
 * ScreenModel::PowerOn (0x5326b7ac) in onExit (0x531bb574 -> 0x531bb63c) once
 * lpm_bl_only == 0. When stock onEnter already ran, this one-shot call is a
 * safe, idempotent panel-off re-assert (and a no-op while lpm_bl_only == 0);
 * incremental deep-sleep savings beyond panel-off depend on Stage-2 silicon
 * clock/LPM sub-state measurement.
 */
    .global bt_lpm_tick_and_demote
    .type bt_lpm_tick_and_demote, %function
bt_lpm_tick_and_demote:
    push    {r4, r5, r6, lr}
    mov     r4, r0
    mov     r5, r1
    bl      bt_read_flags
    tst     r12, #BT_F_LPM_DEMOTE
    beq     .Ldem_tail
    mov     r6, r3                      /* r6 = BT_STATE_VA */
    ldrb    r2, [r4, #0x40]             /* in_sleep */
    cmp     r2, #0
    beq     .Ldem_reset
    movw    r0, #:lower16:ui_state_va
    movt    r0, #:upper16:ui_state_va
    ldr     r1, [r0, #0x00]
    movw    r2, #:lower16:UI_MAGIC
    movt    r2, #:upper16:UI_MAGIC
    cmp     r1, r2
    bne     .Ldem_tail
    dmb     ish                         /* SMP acquire before reading latch */
    ldrb    r1, [r0, #0x08]             /* GR4_UI_STATE.lpm_bl_only (0x58fe2008) */
    cmp     r1, #0
    beq     .Ldem_tail
    ldrh    r1, [r6, #0x14]             /* sleep_ticks */
    add     r1, r1, #1
    strh    r1, [r6, #0x14]
    ldrh    r2, [r6, #0x0e]             /* lpm_demote_s */
    cmp     r2, #0
    moveq   r2, #20
    cmp     r2, #5
    movlo   r2, #5
    movw    r3, #600
    cmp     r2, r3
    movhi   r2, r3
    cmp     r1, r2
    blo     .Ldem_tail
    mov     r1, #0
    strb    r1, [r0, #0x08]             /* lpm_bl_only = 0 */
    dmb     ish                         /* SMP release before PowerOff (SLPIN) */
    bl      stock_get_app_models        /* 0x53240cac */
    bl      stock_get_screen_model      /* 0x53241060 */
    bl      stock_screen_power_off      /* 0x5326b7d4 (SLPIN) */
    b       .Ldem_tail
.Ldem_reset:
    mov     r2, #0
    strh    r2, [r6, #0x14]
.Ldem_tail:
    mov     r0, r4
    mov     r1, r5
    pop     {r4, r5, r6, lr}
    b       stock_asm_start_timer

    .global bt_t1_end
bt_t1_end:

/* ==================== TIER 2 (gated on b31 | b24 | b25) ==================== */
    .section .text.bt_t2, "ax", %progbits
    .p2align 2

/* BT-T2-01 @ 0x53ad3c74: wfe -> b bt_idle_wfi (IDLE0/1/2 infinite loop).
 * Zero stack, zero stores. Fail-closed to stock WFE when disabled.
 */
    .global bt_idle_wfi
    .type bt_idle_wfi, %function
bt_idle_wfi:
    bl      bt_read_t2_flags
    tst     r12, #BT_F_IDLE_WFI
    beq     .Lidle_wfe
    dsb     sy
    wfi
    b       stock_idle_loop
.Lidle_wfe:
    wfe
    b       stock_idle_loop

/* BT-T2-02 @ 0x53915024: ldrb r8, [r5, #0x3f] -> b bt_printf_gate
 * Skips mutex + vsnprintf when BT_F_QUIET_RTOS_LOG && logctrl.uart_en (+0x3b) == 0.
 * Live at 0x53915024: r4, r5, r6, r7, r11, sp (lr saved at 0x53914fc4; stack
 * canary at [r11, #-40] is untouched and checked by 0x53914ffc).
 */
    .global bt_printf_gate
    .type bt_printf_gate, %function
bt_printf_gate:
    bl      bt_read_t2_flags
    tst     r12, #BT_F_QUIET_RTOS_LOG
    beq     .Lpf_stock
    ldrb    r2, [r5, #0x3b]             /* uart_en */
    cmp     r2, #0
    beq     stock_printf_ret0           /* 0x53914ffc */
.Lpf_stock:
    ldrb    r8, [r5, #0x3f]
    b       stock_printf_cont           /* 0x53915028 */

/* BT-T2-03 @ 0x535b0d18: bl 0x535f96b0 (WirelessController::Init(r0=this, r1=1))
 * When BT_F_WL_LAZY_BOOT is set, calls SetBlePower(0) via 0x535f9800 and
 * Init(this, 0) instead of leaving IW612 powered ON at boot.
 */
    .global bt_wl_init_lazy
    .type bt_wl_init_lazy, %function
bt_wl_init_lazy:
    push    {r4, lr}
    mov     r4, r0
    bl      bt_read_t2_flags
    tst     r12, #BT_F_WL_LAZY_BOOT
    beq     .Lwl_stock
    mov     r0, r4
    mov     r1, #0
    bl      stock_wl_set_power          /* 0x535f9800 (SetBlePower(0)) */
    mov     r0, r4
    mov     r1, #0
    pop     {r4, lr}
    b       stock_wl_init               /* 0x535f96b0(this, 0) */
.Lwl_stock:
    mov     r0, r4
    pop     {r4, lr}
    b       stock_wl_init

    .global bt_t2_end
bt_t2_end:
