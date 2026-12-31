/*
 * Clean-room ARM32 (A32, soft-float, zero VFP/NEON, AP=6 RO, XN=0) in-stock-span
 * recovery veneer cave for Ricoh GR IV (KB636) v1.21 (`v1.21-gr4.2`, R1).
 *
 * Placement: GR4_RECOVERY_VENEERS_VA = 0x53003db0..0x53004000 (592 B budget,
 *            inside stock RTOS [0x53000000, 0x5440ce00), 100%-zero in stock
 *            v1.21, 0 literal/movw/movt references in stock RTOS, strictly
 *            disjoint from AF CAVE_A 0x53002200..0x53003db0 and L1 MMU table
 *            0x53004000..0x53008000).
 *
 * Purpose:
 *   Every mode-6/recovery-reachable UI, Battery, and Wi-Fi hook (plus
 *   BT-T1-04 and UI-T1-11a/b) branches here first. On Stage-0 / recovery /
 *   unarmed boots (cfw_enable_flags @ 0x550584f8 missing b31 or pillar T1 bit),
 *   each veneer replays the exact displaced stock instruction (for B sites) or
 *   tail-branches straight to the stock callee (for BL sites) WITHOUT fetching
 *   a single byte at >= 0x5440ce00.
 *
 * Register / stack contract on the disabled path:
 *   - Clobbers ONLY r12 (ip) and CPSR (verified dead at all 4 B sites and
 *     caller-saved under AAPCS at all 16 BL sites).
 *   - Preserves r0-r11, sp, lr, and all stacked arguments verbatim.
 *   - Zero stack traffic, zero DRAM stores, zero VFP/NEON.
 */
    .syntax unified
    .arch armv7-a
    .arm

    .equ CFW_KILLSW_FLAGS_VA, 0x550584f8
    .equ CFW_F_MASTER,        (1 << 31)
    .equ CFW_F_UI_T1,         (1 << 20)
    .equ CFW_F_BATT_T1,       (1 << 24)
    .equ CFW_F_WIFI_T1,       (1 << 26)

    .section .text.gr4_recovery_veneers, "ax", %progbits
    .p2align 2

/* Macro for BL-site recovery veneers (7 words = 28 B). */
    .macro RV_BL name, pillar_bit, armed_target, stock_target
    .global \name
    .type \name, %function
\name:
    movw    r12, #:lower16:CFW_KILLSW_FLAGS_VA
    movt    r12, #:upper16:CFW_KILLSW_FLAGS_VA
    ldr     r12, [r12]
    tst     r12, #CFW_F_MASTER
    tstne   r12, #\pillar_bit
    bne     \armed_target
    b       \stock_target
    .endm

/* ==================== UI Recovery Veneers (8 veneers, 240 B) ==================== */

/* UI-T1-03 @ 0x531bb228 (B): stock `mov r3, #1`, cont 0x531bb22c (8 words = 32 B) */
    .global rv_ui_goodbye_entry
    .type rv_ui_goodbye_entry, %function
rv_ui_goodbye_entry:
    movw    r12, #:lower16:CFW_KILLSW_FLAGS_VA
    movt    r12, #:upper16:CFW_KILLSW_FLAGS_VA
    ldr     r12, [r12]
    tst     r12, #CFW_F_MASTER
    tstne   r12, #CFW_F_UI_T1
    bne     shim_ui_goodbye_entry
    mov     r3, #1
    b       stock_ui_goodbye_cont

/* UI-T2-01 @ 0x53273254 (BL): stock 0x53261a4c (7 words = 28 B) */
    RV_BL rv_ui_dpad_timer, CFW_F_UI_T1, shim_ui_dpad_timer, stock_app_timer_start

/* UI-T2-02 @ 0x53273e08 (B): stock `mov r12, #280`, cont 0x53273e0c (8 words = 32 B) */
    .global rv_ui_repeat_init
    .type rv_ui_repeat_init, %function
rv_ui_repeat_init:
    movw    r12, #:lower16:CFW_KILLSW_FLAGS_VA
    movt    r12, #:upper16:CFW_KILLSW_FLAGS_VA
    ldr     r12, [r12]
    tst     r12, #CFW_F_MASTER
    tstne   r12, #CFW_F_UI_T1
    bne     shim_ui_repeat_init
    mov     r12, #280
    b       stock_ui_repeat_cont_off

/* UI-T2-03a @ 0x532770a8 (B): stock `movw r0, #0x12b`, cont 0x532770ac (8 words = 32 B) */
    .global rv_ui_touch_cmp
    .type rv_ui_touch_cmp, %function
rv_ui_touch_cmp:
    movw    r12, #:lower16:CFW_KILLSW_FLAGS_VA
    movt    r12, #:upper16:CFW_KILLSW_FLAGS_VA
    ldr     r12, [r12]
    tst     r12, #CFW_F_MASTER
    tstne   r12, #CFW_F_UI_T1
    bne     shim_ui_touch_cmp
    movw    r0, #0x12b
    b       stock_ui_touch_cmp_cont

/* UI-T2-03b @ 0x532770e8 (BL): stock 0x53261a4c (7 words = 28 B) */
    RV_BL rv_ui_touch_timer, CFW_F_UI_T1, shim_ui_touch_timer, stock_app_timer_start

/* UI-T1-07 @ 0x53595160 (BL): stock 0x53261a4c (7 words = 28 B) */
    RV_BL rv_ui_slv_start, CFW_F_UI_T1, shim_ui_slv_start, stock_app_timer_start

/* UI-T1-06 @ 0x535acd8c (B): stock `ldr r2, [r0, #0xac]`, cont 0x535acd90 (8 words = 32 B) */
    .global rv_ui_view_anim_dur
    .type rv_ui_view_anim_dur, %function
rv_ui_view_anim_dur:
    movw    r12, #:lower16:CFW_KILLSW_FLAGS_VA
    movt    r12, #:upper16:CFW_KILLSW_FLAGS_VA
    ldr     r12, [r12]
    tst     r12, #CFW_F_MASTER
    tstne   r12, #CFW_F_UI_T1
    bne     shim_ui_view_anim_dur
    ldr     r2, [r0, #0xac]
    b       stock_ui_view_anim_cont

/* UI-T1-11a/b @ 0x535b2718, 0x535b2a80 (BL): stock 0x5390a920 (7 words = 28 B) */
    RV_BL rv_ui_delay_10ms, CFW_F_UI_T1, shim_ui_delay_10ms, stock_task_delay

/* ==================== Battery Recovery Veneers (9 veneers, 252 B) ==================== */

/* BT-T1-02a @ 0x53261218 (BL): stock 0x53260ccc */
    RV_BL rv_bt_imu_moved, CFW_F_BATT_T1, shim_bt_imu_moved, stock_asm_has_imu_moved
/* BT-T1-01 @ 0x53261248 (BL): stock 0x53260bc4 */
    RV_BL rv_bt_exit_monps_guard, CFW_F_BATT_T1, shim_bt_exit_monps_guard, stock_asm_exit_monps
/* BT-T1-08 @ 0x53261254 (BL): stock 0x53260d7c */
    RV_BL rv_bt_lpm_tick_and_demote, CFW_F_BATT_T1, shim_bt_lpm_tick_and_demote, stock_asm_start_timer
/* BT-T1-03 @ 0x53261308 (BL): stock 0x53260ae8 */
    RV_BL rv_bt_get_monps_ms, CFW_F_BATT_T1, shim_bt_get_monps_ms, stock_asm_get_monps_ms
/* BT-T1-04 @ 0x53261354 (BL): stock 0x5329f788 */
    RV_BL rv_bt_get_sleep_sec, CFW_F_BATT_T1, shim_bt_get_sleep_sec, stock_ud_get_sleep_sec
/* BT-T1-02b @ 0x53261648 (BL): stock 0x53260ccc */
    RV_BL rv_bt_imu_anchor, CFW_F_BATT_T1, shim_bt_imu_anchor, stock_asm_has_imu_moved
/* BT-T1-06 @ 0x5326b464 (BL): stock 0x5326a7c4 */
    RV_BL rv_bt_autobright_scale, CFW_F_BATT_T1, shim_bt_autobright_scale, stock_calc_autobright_nt
/* BT-T1-05a/b @ 0x5326b614, 0x5326b674 (BL): stock 0x5392371c */
    RV_BL rv_bt_set_lcd_brightness, CFW_F_BATT_T1, shim_bt_set_lcd_brightness, stock_screen_set_brightness
/* BT-T1-07 @ 0x5326b6a0 (BL): stock 0x53261a4c */
    RV_BL rv_bt_autobright_timer, CFW_F_BATT_T1, shim_bt_autobright_timer, stock_app_timer_start

/* ==================== Wi-Fi Recovery Veneers (3 veneers, 84 B) ==================== */

/* WF-RT-T1-01 @ 0x532611d0 (BL): stock 0x532606e0 */
    RV_BL rv_wf_can_enter_sleep, CFW_F_WIFI_T1, shim_wf_can_enter_sleep, stock_asm_can_enter_sleep
/* WF-RT-T1-02 @ 0x5326126c (BL): stock 0x532607a0 */
    RV_BL rv_wf_is_apo_allowed, CFW_F_WIFI_T1, shim_wf_is_apo_allowed, stock_asm_is_apo_allowed
/* WF-RT-T1-03 @ 0x5326127c (BL): stock 0x53260818 */
    RV_BL rv_wf_can_enter_apo, CFW_F_WIFI_T1, shim_wf_can_enter_apo, stock_asm_can_enter_apo

    .global rv_cave_end
rv_cave_end:
