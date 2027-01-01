/*
 * Clean-room ARM32 (A32, soft-float, zero VFP/NEON, AP=6 RO, XN=0) shared
 * normal-boot C:\GR\ENABLE.CFG opt-in loader for Ricoh GR IV (KB636) v1.21
 * (v1.21-gr4.5).
 *
 * Base VA: GR4_BOOT_GATE_RO_EXT_VA = 0x5440f000 (reserved 0x1000 = 4,096 B;
 *          L1 MMU 0x544 = 0x5441c826, AP=6 RO, XN=0).
 *
 * Single hook site: 0x53aa3a54 (BootUtility::IsScriptEnabled; stock:
 * `mov r12, sp`, replaced with `b gr4_boot_gate_entry`; replays
 * `mov r12, sp; b 0x53aa3a58` on exit). Sole caller in stock v1.21 is
 * 0x53aa2390 inside MainTask normal boot (0x53aa2254..0x53aa2398), strictly
 * downstream of the boot_mode fork (0x53aa1ffc, excluding {5, 6, 7, 8, 10}),
 * strictly AFTER SYS/lens (0x535af270), APP/UI (0x53183a70), FE/LiveView/AF
 * (0x536084f4), BE (0x536b73a8), sound preload (0x53aa31a0), Phase 19/20, and
 * boot-complete EventFlag::Set (0x53aa3a4c) have all launched in parallel
 * (0 ms added to UI launch), and strictly BEFORE 0x53aa2394's retail-boot exit
 * branch to 0x53aa2078 + drive-cache clear (0x53aa3c7c).
 *
 * Execution sequence (fail-closed at every step; zero Stage-0 RAM wipes):
 *   1. If CFW_KILLSW (0x550584f4..0x55058500) or stale warm-reboot G4LX
 *      (0x50ac1000..0x50ac1010) holds any non-zero word, clear it immediately
 *      (magic/flags first + dsb sy). NEVER touches 0x58fe0000..0x58fe3000,
 *      0x50ac0000..0x50ac1000, or 0x50ac1010..0x50ac1060 on the disarmed path.
 *   2. Require boot_util != NULL, boot_mode ([boot_util+0x78]) == 0 (refuses
 *      recovery modes 5/6/7/8/10 and playback/special modes 1/2/3/4/9),
 *      MENU+Power flag 0x53911478() == 0 (*(u32*)0x5080000c != 0x5aa5a55a),
 *      boot reason 0x53911450() not in {8, 9} (Remote FW Update / BLE Recovery),
 *      hardware body model ID *(u32*)(*(u32*)0x553a2558 + 4) in {0x027c (GR IV),
 *      0x028a (GR IV HDF)} (blocks 0x0289 GR IV Monochrome, NULL, and unknown),
 *      and microSD physically inserted via 0x53ab6088([boot_util+0x18]) == 1.
 *      If cached-SD async-mount flag [boot_util+0x7a] != 0, wait up to a bounded
 *      1,000 ms via 0x53ab39e4([boot_util+0x1c], drive=1, timeout_ms=1000) ONLY
 *      after physical SD presence is confirmed (0 ms when no card is inserted —
 *      zero 5,000 ms no-card stall) and require return != 0.
 *   3. Allocate a bounded 1,120-B stack frame on MainTask's 8 KiB stack (zeroed
 *      before use and wiped back to zero before returning; zero writes to
 *      0x58fe2800!) and read ONLY "C:\\GR\\ENABLE.CFG" (never I:\, H:\, or DCIM/)
 *      via stock FileSystem ([[boot_util+0x3c]+0x38], vtable 0x53fd39f0):
 *        - GetFileInfo (vtable+0x54 = 0x537ce84c) (reject attr & 0x18 dir/vol,
 *          size_hi != 0, size_lo == 0, or size_lo > 1024).
 *        - Open (vtable+0x20 = 0x537cf70c) with mode = 1 (read-only).
 *        - Read (vtable+0x28 = 0x537cdf98) into the pre-zeroed stack buffer.
 *        - Close (vtable+0x24 = 0x537cf568) UNCONDITIONALLY before parsing.
 *   4. Strictly parse <= 1024 B printable ASCII + IEEE CRC-32, immediately wipe
 *      and pop the stack frame, and on any refusal record only the disarmed
 *      diagnostic sentinel (0x47523400 | diag != "GR41") in CFW_KILLSW_MAGIC_VA
 *      (0x550584f4) with zero writes to 0x58fe* / 0x50ac1010..0x50ac1060 unless
 *      enable == 1 AND at least one pillar bit is enabled.
 *   5. ONLY when arming (enable == 1 + valid CRC + >=1 pillar), zero
 *      0x58fe0000..0x58fe3000 & 0x50ac0000..0x50ac1060, populate pillar states
 *      (G4IU @ 0x58fe2000, G4BT @ 0x50ac1020, G4LX @ 0x50ac1000 with +0x04=flags,
 *      +0x08=~flags guard, +0x0c="GR41", +0x00="G4LX" last), then publish
 *      cfw_boot_magic = 0x47523431 -> dsb sy -> cfw_enable_flags -> dsb sy.
 *
 * Zero proprietary firmware bytes. Zero .data/.bss/.rodata/.got/.plt.
 * Zero VFP/NEON instructions.
 */
    .syntax unified
    .arch armv7-a
    .arm

    /* Single-line CFW release version string for BG-02 Camera Information badge
     * ("Ver.1.21-gr4.5" when armed, "gr4.5 FXXXXXXXX" on fault, "gr4.5 OFF[:<code>]"
     * when disarmed). Prefix "Ver.1.21-" is 9 bytes; bytes [+9..] ("gr4.5") are
     * reused verbatim for fault and disarmed badges so future gr4.6+ bumps are 1 line.
     */
#define BG_CFW_VER_STR           "Ver.1.21-gr4.5"
    .equ BG_CFW_VER_SUFFIX_OFF,  9

    .equ CFW_KILLSW_VA,          0x550584f4
    .equ CFW_BOOT_MAGIC,         0x47523431   /* "GR41" (armed only) */
    .equ CFW_DIAG_PREFIX,        0x47523400   /* "GR4\0" | diag (1..11, never 0x31) */
    .equ CFW_FLAG_MASTER,        0x80000000   /* b31 */
    .equ CFW_FLAG_AF_DEFAULT,    0x00007fff   /* b00..b14 incl. b11 fence */
    .equ CFW_FLAG_UI_DEFAULT,    0x00300000   /* b20 T1 | b21 T2 */
    .equ CFW_FLAG_BATT_DEFAULT,  0x03000000   /* b24 T1 | b25 T2 */
    .equ CFW_FLAG_WIFI_DEFAULT,  0x0c000000   /* b26 T1 | b27 T2 */

    /* Disarmed boot_gate diagnostic codes stored in CFW_KILLSW_VA[7:0] with
     * upper 24 bits CFW_DIAG_PREFIX (0x47523400) while flags=0 and fault=0.
     * Strictly disjoint from CFW_BOOT_MAGIC low byte 0x31 ('1').
     */
    .equ BG_DIAG_NO_CARD,         1           /* OFF:SD - no microSD inserted */
    .equ BG_DIAG_MOUNT_WAIT_FAIL, 2           /* OFF:MT - cached-SD mount wait failed */
    .equ BG_DIAG_STAT_FAIL,       3           /* OFF:CF - missing C:\GR\ENABLE.CFG */
    .equ BG_DIAG_ATTR_OR_SIZE,    4           /* OFF:SZ - bad attr or size */
    .equ BG_DIAG_OPEN_FAIL,       5           /* OFF:OP - FileSystem::Open failed */
    .equ BG_DIAG_READ_FAIL,       6           /* OFF:RD - FileSystem::Read failed */
    .equ BG_DIAG_CRC_FAIL,        7           /* OFF:CR - parse or IEEE CRC-32 failed */
    .equ BG_DIAG_ENABLE_ZERO,     8           /* OFF:0  - valid cfg with enable=0 */
    .equ BG_DIAG_NO_PILLAR,       9           /* OFF:0  - enable=1 with 0 pillars */
    .equ BG_DIAG_MODEL_BLOCK,    10           /* OFF:MD - Monochrome/unknown/NULL model */
    .equ BG_DIAG_NON_NORMAL_MODE,11           /* OFF:PL - PLAY+Power / non-normal mode */
    .equ BG_DIAG_MAX,            11

    /* Bounded async-mount wait (1,000 ms) ONLY when physical SD card is present
     * and [boot_util+0x7a] != 0 (0 ms when no card is inserted; <1 ms if mounted).
     */
    .equ BG_SD_MOUNT_WAIT_MS,    1000

    .equ RW_WIPE_START_VA,       0x58fe0000
    .equ RW_WIPE_END_VA,         0x58fe3000
    .equ IPC_WIPE_START_VA,      0x50ac0000
    .equ IPC_WIPE_END_VA,        0x50ac1060

    .equ UI_STATE_VA,            0x58fe2000
    .equ UI_STATE_MAGIC,         0x55493447   /* "G4IU" LE */
    .equ UI_FLAGS_DEFAULT,       0x000007ff   /* T1 0x03f | T2 0x7c0 */

    .equ LX_IPC_VA,              0x50ac1000
    .equ LX_IPC_MAGIC,           0x584c3447   /* "G4LX" LE */

    .equ BT_STATE_VA,            0x50ac1020
    .equ BT_STATE_MAGIC,         0x54423447   /* "G4BT" LE */
    .equ BT_FLAGS_DEFAULT,       0x000073ff   /* T1 0x03ff | T2 0x7000 (no WFI/printf/EXS) */
    .equ BT_DEF_IMU_MONPS,       ((3000 << 16) | 30)  /* +0x08=30, +0x0a=3000 */
    .equ BT_DEF_SLEEP_DEMOTE,    ((20 << 16) | 10)    /* +0x0c=10, +0x0e=20 */
    .equ BT_DEF_DIM_NT,          13

    /* Stock SystemConfig* pointer (verified in 0x53910958 SystemConfig_GetProjectNumber). */
    .equ STOCK_SYSCONFIG_PTR_VA, 0x553a2558
    .equ MODEL_ID_GR4,           0x027c       /* KB636 Ricoh GR IV */
    .equ MODEL_ID_GR4_HDF,       0x028a       /* KB650 Ricoh GR IV HDF (0x0289 Mono blocked) */

    /* Bounded stack frame (1,120 B, 16-B aligned, wiped on exit; zero 0x58fe2800 touch). */
    .equ BG_STACK_FRAME_SIZE,    0x460
    .equ BG_BUF_OFF,             0x10         /* [sp+0x00..0x0f] = 5th-arg slot */
    .equ BG_INFO_OFF,            0x400        /* 64 B, 8-B aligned FileInfo POD (r7+0x400) */
    .equ BG_HANDLE_OFF,          0x440        /* u32 file handle (r7+0x440) */
    .equ BG_ERR_OFF,             0x444        /* u32 fs error out (r7+0x444) */
    .equ ENABLE_CFG_MAX_BYTES,   1024

    .equ FS_OPEN_MODE_RDONLY,    1
    .equ FS_ATTR_DIR_OR_VOL,     0x18         /* ATTR_VOLUME_ID | ATTR_DIRECTORY */
    .equ FS_VTBL_OPEN,           0x20
    .equ FS_VTBL_CLOSE,          0x24
    .equ FS_VTBL_READ,           0x28
    .equ FS_VTBL_GET_FILE_INFO,  0x54

    .equ SEEN_SCHEMA,            (1 << 0)
    .equ SEEN_TARGET,            (1 << 1)
    .equ SEEN_ENABLE,            (1 << 2)
    .equ SEEN_AF,                (1 << 3)
    .equ SEEN_UI,                (1 << 4)
    .equ SEEN_BATT,              (1 << 5)
    .equ SEEN_CRC,               (1 << 6)
    .equ SEEN_WIFI,              (1 << 7)     /* optional 7th key before crc32= */
    .equ SEEN_REQ,               0x7f

    .equ VAL_ENABLE,             (1 << 0)
    .equ VAL_AF,                 (1 << 1)
    .equ VAL_UI,                 (1 << 2)
    .equ VAL_BATT,               (1 << 3)
    .equ VAL_WIFI,               (1 << 4)
    .equ VAL_ANY_PILLAR,         (VAL_AF | VAL_UI | VAL_BATT | VAL_WIFI)
    .equ VAL_PARSE_OK,           (1 << 8)     /* strict ASCII + IEEE CRC-32 passed */

    .section .text.gr4_boot_gate, "ax", %progbits
    .p2align 2

/* Hook entry @ 0x53aa3a54 (post-spawn BootUtility::IsScriptEnabled): r0 = BootUtility*.
 * Preserves r0, r4-r11, sp, lr; sets r12 = sp and branches to 0x53aa3a58.
 */
    .global gr4_boot_gate_entry
    .type gr4_boot_gate_entry, %function
gr4_boot_gate_entry:
    push    {r4, r5, r6, r7, r8, r9, r10, lr}   /* 32 B, 8-B aligned */
    mov     r4, r0                              /* r4 = BootUtility* */

    /* 1. Clear CFW_KILLSW and stale warm-reboot G4LX header ONLY if non-zero.
     *    Zero writes to 0x58fe0000..0x58fe3000, 0x50ac0000..0x50ac1000, or
     *    0x50ac1010..0x50ac1060 on any Stage-0 / disarmed boot!
     */
    movw    r0, #:lower16:CFW_KILLSW_VA
    movt    r0, #:upper16:CFW_KILLSW_VA
    ldr     r1, [r0, #0x00]
    ldr     r2, [r0, #0x04]
    ldr     r3, [r0, #0x08]
    orr     r1, r1, r2
    orrs    r1, r1, r3
    beq     .Lgate_killsw_clean
    mov     r1, #0
    str     r1, [r0, #0x04]                     /* cfw_enable_flags = 0 first */
    str     r1, [r0, #0x00]                     /* cfw_boot_magic = 0 */
    str     r1, [r0, #0x08]                     /* cfw_fault_flags = 0 */
    dsb     sy
.Lgate_killsw_clean:

    movw    r0, #:lower16:LX_IPC_VA
    movt    r0, #:upper16:LX_IPC_VA
    ldr     r1, [r0, #0x00]
    ldr     r2, [r0, #0x04]
    ldr     r3, [r0, #0x08]
    ldr     r12, [r0, #0x0c]
    orr     r1, r1, r2
    orr     r1, r1, r3
    orrs    r1, r1, r12
    beq     .Lgate_g4lx_clean
    mov     r1, #0
    str     r1, [r0, #0x00]                     /* clear G4LX magic first */
    dsb     sy
    str     r1, [r0, #0x04]
    str     r1, [r0, #0x08]
    str     r1, [r0, #0x0c]
    dsb     sy
.Lgate_g4lx_clean:

    /* 2. Recovery-cone, physical bypass-key, hardware model-ID, and SD gates. */
    cmp     r4, #0
    beq     .Lgate_exit                         /* NULL BootUtility -> magic stays 0 ("OFF") */
    ldrb    r0, [r4, #0x78]                     /* boot_mode */
    cmp     r0, #0
    movne   r1, #BG_DIAG_NON_NORMAL_MODE
    bne     .Lgate_exit_diag

    bl      stock_is_menu_power                 /* 0x53911478 (0x5080000c) */
    cmp     r0, #0
    movne   r1, #BG_DIAG_NON_NORMAL_MODE
    bne     .Lgate_exit_diag

    bl      stock_get_boot_reason               /* 0x53911450 (0x50800004) */
    cmp     r0, #8                              /* Remote FW Update */
    cmpne   r0, #9                              /* BLE Recovery */
    moveq   r1, #BG_DIAG_NON_NORMAL_MODE
    beq     .Lgate_exit_diag

    /* Hardware body model-ID gate (GR4-02 / F5): fail-closed on NULL pointer,
     * 0x0289 (GR IV Monochrome), and any unknown ID; allow ONLY 0x027c / 0x028a.
     */
    movw    r0, #:lower16:STOCK_SYSCONFIG_PTR_VA
    movt    r0, #:upper16:STOCK_SYSCONFIG_PTR_VA
    ldr     r0, [r0]
    cmp     r0, #0
    moveq   r1, #BG_DIAG_MODEL_BLOCK
    beq     .Lgate_exit_diag
    ldr     r0, [r0, #0x04]                     /* SystemConfig.project_number */
    movw    r1, #MODEL_ID_GR4                   /* 0x027c */
    cmp     r0, r1
    beq     .Lgate_model_ok
    movw    r1, #MODEL_ID_GR4_HDF               /* 0x028a */
    cmp     r0, r1
    movne   r1, #BG_DIAG_MODEL_BLOCK
    bne     .Lgate_exit_diag
.Lgate_model_ok:

    ldr     r0, [r4, #0x18]                     /* SystemControl* */
    cmp     r0, #0
    moveq   r1, #BG_DIAG_NO_CARD
    beq     .Lgate_exit_diag
    ldr     r1, [r0, #0xbc]                     /* status ptr read by 0x53ab6088 */
    cmp     r1, #0
    moveq   r1, #BG_DIAG_NO_CARD
    beq     .Lgate_exit_diag
    bl      stock_is_sd_present                 /* 0x53ab6088 */
    cmp     r0, #1
    movne   r1, #BG_DIAG_NO_CARD
    bne     .Lgate_exit_diag

    /* Cached-SD async-mount sync: reached ONLY when a physical microSD card is
     * inserted (0 ms stall on no-card boots). When [bu+0x7a] != 0, stock
     * MainTask skipped WaitToMountExternalDrive so mount runs asynchronously;
     * wait up to BG_SD_MOUNT_WAIT_MS (1,000 ms, waking in <1 ms once mounted).
     */
    ldrb    r0, [r4, #0x7a]                     /* cached-SD async mount flag */
    cmp     r0, #0
    beq     .Lgate_sd_ready
    ldr     r0, [r4, #0x1c]                     /* StorageMgr* */
    cmp     r0, #0
    moveq   r1, #BG_DIAG_MOUNT_WAIT_FAIL
    beq     .Lgate_exit_diag
    mov     r1, #1                              /* external microSD drive */
    movw    r2, #BG_SD_MOUNT_WAIT_MS            /* 1,000 ms bounded wait */
    bl      stock_storage_wait_mount            /* 0x53ab39e4 */
    cmp     r0, #0
    moveq   r1, #BG_DIAG_MOUNT_WAIT_FAIL
    beq     .Lgate_exit_diag

.Lgate_sd_ready:
    /* 3. Resolve FileSystem* = [[boot_util + 0x3c] + 0x38] and stat/read on stack. */
    ldr     r0, [r4, #0x3c]                     /* Resource* */
    cmp     r0, #0
    moveq   r1, #BG_DIAG_STAT_FAIL
    beq     .Lgate_exit_diag
    ldr     r5, [r0, #0x38]                     /* FileSystem* */
    cmp     r5, #0
    moveq   r1, #BG_DIAG_STAT_FAIL
    beq     .Lgate_exit_diag
    ldr     r6, [r5, #0x00]                     /* FileSystem vtable */
    cmp     r6, #0
    moveq   r1, #BG_DIAG_STAT_FAIL
    beq     .Lgate_exit_diag

    sub     sp, sp, #BG_STACK_FRAME_SIZE        /* 1,120 B bounded stack buffer */
    mov     r0, sp
    add     r1, sp, #BG_STACK_FRAME_SIZE
    bl      bg_zero_range
    add     r7, sp, #BG_BUF_OFF                 /* r7 = 1,024 B cfg buffer on stack */

    /* Populate FileInfo vptr (POD is already zeroed; avoids VFP ctor). */
    movw    r0, #:lower16:stock_file_info_vtbl
    movt    r0, #:upper16:stock_file_info_vtbl
    str     r0, [r7, #BG_INFO_OFF]

    ldr     r12, [r6, #FS_VTBL_GET_FILE_INFO]
    cmp     r12, #0
    moveq   r1, #BG_DIAG_STAT_FAIL
    beq     .Lgate_wipe_stack_exit_diag
    mov     r0, r5
    movw    r1, #:lower16:.Lstr_cfg_path
    movt    r1, #:upper16:.Lstr_cfg_path
    add     r2, r7, #BG_INFO_OFF
    add     r3, r2, #0x44                       /* &err */
    blx     r12
    cmp     r0, #0
    moveq   r1, #BG_DIAG_STAT_FAIL
    beq     .Lgate_wipe_stack_exit_diag

    /* Reject directory/volume label, >= 4 GiB exFAT, empty, or > 1024 B. */
    ldrb    r0, [r7, #(BG_INFO_OFF + 0x11)]     /* FileInfo.attr */
    tst     r0, #FS_ATTR_DIR_OR_VOL
    movne   r1, #BG_DIAG_ATTR_OR_SIZE
    bne     .Lgate_wipe_stack_exit_diag
    ldr     r0, [r7, #(BG_INFO_OFF + 0x1c)]     /* FileInfo.size_hi */
    cmp     r0, #0
    movne   r1, #BG_DIAG_ATTR_OR_SIZE
    bne     .Lgate_wipe_stack_exit_diag
    ldr     r8, [r7, #(BG_INFO_OFF + 0x18)]     /* FileInfo.size_lo */
    cmp     r8, #0
    moveq   r1, #BG_DIAG_ATTR_OR_SIZE
    beq     .Lgate_wipe_stack_exit_diag
    cmp     r8, #ENABLE_CFG_MAX_BYTES
    movhi   r1, #BG_DIAG_ATTR_OR_SIZE
    bhi     .Lgate_wipe_stack_exit_diag

    /* Verify Open, Close, and Read slots are all non-NULL before opening. */
    ldr     r12, [r6, #FS_VTBL_OPEN]
    cmp     r12, #0
    moveq   r1, #BG_DIAG_OPEN_FAIL
    beq     .Lgate_wipe_stack_exit_diag
    ldr     r0, [r6, #FS_VTBL_CLOSE]
    cmp     r0, #0
    moveq   r1, #BG_DIAG_OPEN_FAIL
    beq     .Lgate_wipe_stack_exit_diag
    ldr     r0, [r6, #FS_VTBL_READ]
    cmp     r0, #0
    moveq   r1, #BG_DIAG_OPEN_FAIL
    beq     .Lgate_wipe_stack_exit_diag

    /* Open(fs, "C:\\GR\\ENABLE.CFG", mode=1 (RDONLY), &handle, &err). */
    add     r3, r7, #BG_INFO_OFF
    add     r0, r3, #0x44                       /* &err */
    str     r0, [sp, #0]
    add     r3, r3, #0x40                       /* &handle */
    mov     r0, r5
    movw    r1, #:lower16:.Lstr_cfg_path
    movt    r1, #:upper16:.Lstr_cfg_path
    mov     r2, #FS_OPEN_MODE_RDONLY
    blx     r12
    cmp     r0, #0
    moveq   r1, #BG_DIAG_OPEN_FAIL
    beq     .Lgate_wipe_stack_exit_diag
    ldr     r9, [r7, #BG_HANDLE_OFF]
    cmp     r9, #0
    moveq   r1, #BG_DIAG_OPEN_FAIL
    beq     .Lgate_wipe_stack_exit_diag

    /* Read(fs, handle, buf, size_lo, &err). */
    add     r0, r7, #BG_INFO_OFF
    add     r0, r0, #0x44                       /* &err */
    str     r0, [sp, #0]
    mov     r0, r5
    mov     r1, r9
    mov     r2, r7
    mov     r3, r8
    ldr     r12, [r6, #FS_VTBL_READ]
    blx     r12
    mov     r10, r0                             /* save read_ok */

    /* Close(fs, handle, &err) unconditionally before inspecting read_ok. */
    mov     r0, r5
    mov     r1, r9
    add     r2, r7, #BG_INFO_OFF
    add     r2, r2, #0x44                       /* &err */
    ldr     r12, [r6, #FS_VTBL_CLOSE]
    blx     r12

    cmp     r10, #0
    moveq   r1, #BG_DIAG_READ_FAIL
    beq     .Lgate_wipe_stack_exit_diag

    /* 4. Strictly parse C:\GR\ENABLE.CFG and wipe stack frame immediately. */
    mov     r0, r7
    mov     r1, r8
    bl      bg_parse_enable_cfg
    mov     r5, r0                              /* r5 = VAL_PARSE_OK | VAL_* bitmask */

    mov     r0, sp
    add     r1, sp, #BG_STACK_FRAME_SIZE
    bl      bg_zero_range
    add     sp, sp, #BG_STACK_FRAME_SIZE

    /* Require valid CRC + enable == 1 + at least one pillar before any RAM wipe. */
    tst     r5, #VAL_PARSE_OK
    moveq   r1, #BG_DIAG_CRC_FAIL
    beq     .Lgate_exit_diag
    tst     r5, #VAL_ENABLE
    moveq   r1, #BG_DIAG_ENABLE_ZERO
    beq     .Lgate_exit_diag
    tst     r5, #VAL_ANY_PILLAR
    moveq   r1, #BG_DIAG_NO_PILLAR
    beq     .Lgate_exit_diag

    /* 5. ONLY when arming: wipe RW state + IPC, populate pillars + G4LX, publish KILLSW. */
    movw    r0, #:lower16:RW_WIPE_START_VA
    movt    r0, #:upper16:RW_WIPE_START_VA
    movw    r1, #:lower16:RW_WIPE_END_VA
    movt    r1, #:upper16:RW_WIPE_END_VA
    bl      bg_zero_range

    movw    r0, #:lower16:IPC_WIPE_START_VA
    movt    r0, #:upper16:IPC_WIPE_START_VA
    movw    r1, #:lower16:IPC_WIPE_END_VA
    movt    r1, #:upper16:IPC_WIPE_END_VA
    bl      bg_zero_range
    dsb     sy

    mov     r6, #CFW_FLAG_MASTER

    tst     r5, #VAL_AF
    beq     .Lgate_no_af
    movw    r0, #:lower16:CFW_FLAG_AF_DEFAULT
    orr     r6, r6, r0
.Lgate_no_af:

    tst     r5, #VAL_UI
    beq     .Lgate_no_ui
    orr     r6, r6, #CFW_FLAG_UI_DEFAULT
    movw    r0, #:lower16:UI_STATE_VA
    movt    r0, #:upper16:UI_STATE_VA
    movw    r1, #:lower16:UI_FLAGS_DEFAULT
    str     r1, [r0, #0x04]
    dmb     ish
    movw    r1, #:lower16:UI_STATE_MAGIC
    movt    r1, #:upper16:UI_STATE_MAGIC
    str     r1, [r0, #0x00]
.Lgate_no_ui:

    tst     r5, #VAL_BATT
    beq     .Lgate_no_batt
    orr     r6, r6, #CFW_FLAG_BATT_DEFAULT
    movw    r0, #:lower16:BT_STATE_VA
    movt    r0, #:upper16:BT_STATE_VA
    movw    r1, #:lower16:BT_FLAGS_DEFAULT
    str     r1, [r0, #0x04]
    movw    r1, #:lower16:BT_DEF_IMU_MONPS
    movt    r1, #:upper16:BT_DEF_IMU_MONPS
    str     r1, [r0, #0x08]
    movw    r1, #:lower16:BT_DEF_SLEEP_DEMOTE
    movt    r1, #:upper16:BT_DEF_SLEEP_DEMOTE
    str     r1, [r0, #0x0c]
    mov     r1, #BT_DEF_DIM_NT
    strb    r1, [r0, #0x17]
    dsb     sy
    movw    r1, #:lower16:BT_STATE_MAGIC
    movt    r1, #:upper16:BT_STATE_MAGIC
    str     r1, [r0, #0x00]
.Lgate_no_batt:

    tst     r5, #VAL_WIFI
    orrne   r6, r6, #CFW_FLAG_WIFI_DEFAULT

    /* Core 3 Linux non-cached IPC mirror (0x50ac1000..0x50ac1010):
     *   +0x00 magic = 0x584c3447 ("G4LX" LE, written LAST)
     *   +0x04 flags = cfw_enable_flags
     *   +0x08 guard = ~cfw_enable_flags (F4 complement check)
     *   +0x0c boot_magic = 0x47523431 ("GR41" mirror)
     */
    movw    r0, #:lower16:LX_IPC_VA
    movt    r0, #:upper16:LX_IPC_VA
    str     r6, [r0, #0x04]
    mvn     r1, r6
    str     r1, [r0, #0x08]
    movw    r1, #:lower16:CFW_BOOT_MAGIC
    movt    r1, #:upper16:CFW_BOOT_MAGIC
    str     r1, [r0, #0x0c]
    dsb     sy
    movw    r1, #:lower16:LX_IPC_MAGIC
    movt    r1, #:upper16:LX_IPC_MAGIC
    str     r1, [r0, #0x00]
    dsb     sy

    /* Publish CFW_KILLSW: magic -> dsb sy -> enable_flags -> dsb sy. */
    movw    r0, #:lower16:CFW_KILLSW_VA
    movt    r0, #:upper16:CFW_KILLSW_VA
    mov     r1, #0
    str     r1, [r0, #0x08]                     /* cfw_fault_flags = 0 */
    movw    r1, #:lower16:CFW_BOOT_MAGIC
    movt    r1, #:upper16:CFW_BOOT_MAGIC
    str     r1, [r0, #0x00]                     /* cfw_boot_magic = "GR41" */
    dsb     sy
    str     r6, [r0, #0x04]                     /* cfw_enable_flags */
    dsb     sy
    b       .Lgate_exit

.Lgate_wipe_stack_exit_diag:
    mov     r5, r1                              /* preserve diag code across bg_zero_range */
    mov     r0, sp
    add     r1, sp, #BG_STACK_FRAME_SIZE
    bl      bg_zero_range
    add     sp, sp, #BG_STACK_FRAME_SIZE
    mov     r1, r5

.Lgate_exit_diag:
    movw    r0, #:lower16:CFW_KILLSW_VA
    movt    r0, #:upper16:CFW_KILLSW_VA
    movw    r2, #:lower16:CFW_DIAG_PREFIX
    movt    r2, #:upper16:CFW_DIAG_PREFIX
    orr     r1, r2, r1
    str     r1, [r0, #0x00]                     /* cfw_boot_magic = 0x47523400 | diag */
    dsb     sy

.Lgate_exit:
    mov     r0, r4
    pop     {r4, r5, r6, r7, r8, r9, r10, lr}
    mov     r12, sp                             /* replay stolen 0x53aa3a54 */
    b       stock_boot_gate_cont                /* 0x53aa3a58 */

/* Helper: bg_zero_range(r0 = start, r1 = end), 16-byte aligned, start <= end.
 * Clobbers: r0, r2, r3, r12, CPSR. Preserves r1, r4-r11, lr.
 */
    .global bg_zero_range
    .type bg_zero_range, %function
bg_zero_range:
    mov     r2, #0
    mov     r3, #0
    mov     r12, #0
.Lzr_loop:
    cmp     r0, r1
    bxhs    lr
    stmia   r0!, {r2, r3, r12}
    str     r2, [r0], #4
    b       .Lzr_loop

/* Helper: bg_memeq(r0 = a, r1 = b, r2 = len) -> r0 = 1 if equal, 0 otherwise.
 * Clobbers: r0-r3, r12, CPSR. Preserves r4-r11, lr.
 */
bg_memeq:
    cmp     r2, #0
    moveq   r0, #1
    bxeq    lr
.Lmeq_loop:
    ldrb    r3, [r0], #1
    ldrb    r12, [r1], #1
    cmp     r3, r12
    movne   r0, #0
    bxne    lr
    subs    r2, r2, #1
    bne     .Lmeq_loop
    mov     r0, #1
    bx      lr

/* Helper: bg_crc32_ieee(r0 = buf, r1 = len) -> r0 = IEEE 802.3 CRC-32.
 * Reflected polynomial 0xedb88320, init 0xffffffff, final invert.
 * Clobbers: r0-r3, r12, CPSR. Preserves r4-r11, lr.
 */
    .global bg_crc32_ieee
    .type bg_crc32_ieee, %function
bg_crc32_ieee:
    push    {r4, lr}
    mvn     r2, #0                              /* crc = 0xffffffff */
    movw    r4, #0x8320
    movt    r4, #0xedb8                         /* poly = 0xedb88320 */
    add     r1, r0, r1                          /* end = buf + len */
.Lcrc_byte:
    cmp     r0, r1
    bhs     .Lcrc_done
    ldrb    r3, [r0], #1
    eor     r2, r2, r3
    mov     r12, #8
.Lcrc_bit:
    lsrs    r2, r2, #1
    eorcs   r2, r2, r4
    subs    r12, r12, #1
    bne     .Lcrc_bit
    b       .Lcrc_byte
.Lcrc_done:
    mvn     r0, r2
    pop     {r4, pc}

/* bg_parse_enable_cfg(r0 = buf, r1 = len) -> r0 = VAL_* mask (0 on fail/off).
 * Matches gr_fw::targets::ricoh_gr4_cfw::killswitch::parse_enable_cfg_strict:
 *   - 1 <= len <= 1024
 *   - every byte in 0x20..=0x7e, '\n', or '\r' (only as "\r\n")
 *   - blank lines ignored; '#' comments ignored before crc32=
 *   - crc32= must be the final non-empty line, 8 lowercase hex digits
 *   - required unique keys: schema, target, enable, af, instant_ui, battery, crc32
 *   - optional unique key before crc32=: wifi=0|1 (default 0 if omitted)
 *   - IEEE CRC-32 over buf[0..crc_line_start]
 *   - returns 0 if enable == 0
 *
 * Register allocation:
 *   r4  = buf
 *   r5  = len
 *   r6  = pos
 *   r7  = seen bitmask (SEEN_*)
 *   r8  = vals bitmask (VAL_*)
 *   r9  = line_start (offset)
 *   r10 = line_len (after stripping optional '\r')
 *   [sp, #0] = crc_line_start
 *   [sp, #4] = crc_expected
 */
    .global bg_parse_enable_cfg
    .type bg_parse_enable_cfg, %function
bg_parse_enable_cfg:
    push    {r4, r5, r6, r7, r8, r9, r10, lr}   /* 32 B, 8-B aligned */
    sub     sp, sp, #8                          /* crc_off, crc_exp */
    cmp     r0, #0
    beq     .Lp_fail
    cmp     r1, #0
    beq     .Lp_fail
    cmp     r1, #ENABLE_CFG_MAX_BYTES
    bhi     .Lp_fail
    mov     r4, r0
    mov     r5, r1

    /* Pass 1: strict printable ASCII + LF/CRLF (reject NUL, ctrl, bare CR). */
    mov     r6, #0
.Lp_ascii:
    cmp     r6, r5
    bhs     .Lp_ascii_ok
    ldrb    r0, [r4, r6]
    cmp     r0, #0x0a                           /* '\n' */
    beq     .Lp_ascii_next
    cmp     r0, #0x0d                           /* '\r' */
    beq     .Lp_ascii_cr
    cmp     r0, #0x20
    blo     .Lp_fail
    cmp     r0, #0x7e
    bhi     .Lp_fail
    b       .Lp_ascii_next
.Lp_ascii_cr:
    add     r1, r6, #1
    cmp     r1, r5
    bhs     .Lp_fail
    ldrb    r0, [r4, r1]
    cmp     r0, #0x0a
    bne     .Lp_fail
.Lp_ascii_next:
    add     r6, r6, #1
    b       .Lp_ascii

.Lp_ascii_ok:
    mov     r6, #0                              /* pos = 0 */
    mov     r7, #0                              /* seen = 0 */
    mov     r8, #0                              /* vals = 0 */
    str     r6, [sp, #0]
    str     r6, [sp, #4]

.Lp_line:
    cmp     r6, r5
    bhs     .Lp_lines_done
    mov     r9, r6                              /* line_start = pos */
.Lp_find_lf:
    cmp     r6, r5
    bhs     .Lp_got_eof
    ldrb    r0, [r4, r6]
    cmp     r0, #0x0a
    beq     .Lp_got_lf
    add     r6, r6, #1
    b       .Lp_find_lf
.Lp_got_lf:
    sub     r10, r6, r9                         /* line_len = line_end - start */
    add     r6, r6, #1                          /* advance past '\n' */
    b       .Lp_strip_cr
.Lp_got_eof:
    sub     r10, r6, r9
.Lp_strip_cr:
    cmp     r10, #0
    beq     .Lp_line                            /* empty line */
    add     r0, r9, r10
    sub     r0, r0, #1
    ldrb    r1, [r4, r0]
    cmp     r1, #0x0d
    subeq   r10, r10, #1
    cmp     r10, #0
    beq     .Lp_line                            /* CRLF-only empty line */

    /* No non-empty line (including comments) may follow crc32=. */
    tst     r7, #SEEN_CRC
    bne     .Lp_fail

    ldrb    r0, [r4, r9]
    cmp     r0, #0x23                           /* '#' */
    beq     .Lp_line

    /* Dispatch by exact line length (all 8 valid lines have distinct lengths). */
    cmp     r10, #24
    beq     .Lp_k_schema
    cmp     r10, #16
    beq     .Lp_k_target
    cmp     r10, #8
    beq     .Lp_k_enable
    cmp     r10, #4
    beq     .Lp_k_af
    cmp     r10, #12
    beq     .Lp_k_ui
    cmp     r10, #9
    beq     .Lp_k_batt
    cmp     r10, #6
    beq     .Lp_k_wifi
    cmp     r10, #14
    beq     .Lp_k_crc
    b       .Lp_fail

.Lp_k_schema:
    tst     r7, #SEEN_SCHEMA
    bne     .Lp_fail
    add     r0, r4, r9
    movw    r1, #:lower16:.Lstr_schema
    movt    r1, #:upper16:.Lstr_schema
    mov     r2, #24
    bl      bg_memeq
    cmp     r0, #1
    bne     .Lp_fail
    orr     r7, r7, #SEEN_SCHEMA
    b       .Lp_line

.Lp_k_target:
    tst     r7, #SEEN_TARGET
    bne     .Lp_fail
    add     r0, r4, r9
    movw    r1, #:lower16:.Lstr_target
    movt    r1, #:upper16:.Lstr_target
    mov     r2, #16
    bl      bg_memeq
    cmp     r0, #1
    bne     .Lp_fail
    orr     r7, r7, #SEEN_TARGET
    b       .Lp_line

.Lp_k_enable:
    tst     r7, #SEEN_ENABLE
    bne     .Lp_fail
    add     r0, r4, r9
    movw    r1, #:lower16:.Lstr_enable
    movt    r1, #:upper16:.Lstr_enable
    mov     r2, #7
    bl      bg_memeq
    cmp     r0, #1
    bne     .Lp_fail
    orr     r7, r7, #SEEN_ENABLE
    mov     r2, #VAL_ENABLE
    b       .Lp_bool_tail

.Lp_k_af:
    tst     r7, #SEEN_AF
    bne     .Lp_fail
    add     r0, r4, r9
    movw    r1, #:lower16:.Lstr_af
    movt    r1, #:upper16:.Lstr_af
    mov     r2, #3
    bl      bg_memeq
    cmp     r0, #1
    bne     .Lp_fail
    orr     r7, r7, #SEEN_AF
    mov     r2, #VAL_AF
    b       .Lp_bool_tail

.Lp_k_ui:
    tst     r7, #SEEN_UI
    bne     .Lp_fail
    add     r0, r4, r9
    movw    r1, #:lower16:.Lstr_ui
    movt    r1, #:upper16:.Lstr_ui
    mov     r2, #11
    bl      bg_memeq
    cmp     r0, #1
    bne     .Lp_fail
    orr     r7, r7, #SEEN_UI
    mov     r2, #VAL_UI
    b       .Lp_bool_tail

.Lp_k_batt:
    tst     r7, #SEEN_BATT
    bne     .Lp_fail
    add     r0, r4, r9
    movw    r1, #:lower16:.Lstr_batt
    movt    r1, #:upper16:.Lstr_batt
    mov     r2, #8
    bl      bg_memeq
    cmp     r0, #1
    bne     .Lp_fail
    orr     r7, r7, #SEEN_BATT
    mov     r2, #VAL_BATT
    b       .Lp_bool_tail

.Lp_k_wifi:
    tst     r7, #SEEN_WIFI
    bne     .Lp_fail
    add     r0, r4, r9
    movw    r1, #:lower16:.Lstr_wifi
    movt    r1, #:upper16:.Lstr_wifi
    mov     r2, #5
    bl      bg_memeq
    cmp     r0, #1
    bne     .Lp_fail
    orr     r7, r7, #SEEN_WIFI
    mov     r2, #VAL_WIFI

.Lp_bool_tail:
    add     r0, r9, r10
    sub     r0, r0, #1
    ldrb    r1, [r4, r0]
    cmp     r1, #0x30                           /* '0' */
    beq     .Lp_line
    cmp     r1, #0x31                           /* '1' */
    bne     .Lp_fail
    orr     r8, r8, r2
    b       .Lp_line

.Lp_k_crc:
    add     r0, r4, r9
    movw    r1, #:lower16:.Lstr_crc
    movt    r1, #:upper16:.Lstr_crc
    mov     r2, #6
    bl      bg_memeq
    cmp     r0, #1
    bne     .Lp_fail
    add     r0, r4, r9
    add     r0, r0, #6                          /* start of 8 hex digits */
    mov     r1, #0                              /* parsed crc */
    mov     r2, #8
.Lp_hex_loop:
    ldrb    r3, [r0], #1
    sub     r12, r3, #0x30                      /* '0'..'9' */
    cmp     r12, #9
    bls     .Lp_hex_ok
    sub     r12, r3, #0x61                      /* 'a'..'f' */
    cmp     r12, #5
    bhi     .Lp_fail
    add     r12, r12, #10
.Lp_hex_ok:
    orr     r1, r12, r1, lsl #4
    subs    r2, r2, #1
    bne     .Lp_hex_loop
    str     r9, [sp, #0]                        /* crc_line_start */
    str     r1, [sp, #4]                        /* crc_expected */
    orr     r7, r7, #SEEN_CRC
    b       .Lp_line

.Lp_lines_done:
    and     r0, r7, #SEEN_REQ
    cmp     r0, #SEEN_REQ
    bne     .Lp_fail
    mov     r0, r4
    ldr     r1, [sp, #0]                        /* crc_line_start */
    bl      bg_crc32_ieee
    ldr     r1, [sp, #4]                        /* crc_expected */
    cmp     r0, r1
    bne     .Lp_fail
    tst     r8, #VAL_ENABLE
    moveq   r0, #VAL_PARSE_OK                   /* valid CRC, enable=0 */
    orrne   r0, r8, #VAL_PARSE_OK               /* valid CRC, enable=1 + pillar bits */
    add     sp, sp, #8
    pop     {r4, r5, r6, r7, r8, r9, r10, pc}

.Lp_fail:
    mov     r0, #0
    add     sp, sp, #8
    pop     {r4, r5, r6, r7, r8, r9, r10, pc}

/* Hook BG-02 @ 0x531feaf4 inside InformationController::UpdateView
 * (MENU -> Setup -> Camera Information, sole caller 0x531fecec, unreachable in
 * Mode 6 / EXIF / USB / MTP). Replaces `bl 0x53590db8` (TextView::SetText).
 *
 * Builds a strictly bounded, NUL-terminated ASCII badge in a 32-byte stack
 * buffer (max 15 chars + NUL = 16 B, zero heap/DRAM writes outside stack) and
 * forwards (TextView*, badge_cstr) to stock TextView::SetText (0x53590db8):
 *   - Armed (0 faults): "Ver.1.21-gr4.5" (14 chars, zero pillar letters)
 *   - Armed (fault!=0): "gr4.5 FXXXXXXXX" (15 chars, full 32-bit sticky fault hex)
 *   - Disarmed: "gr4.5 OFF"     (boot_gate never ran / magic == 0 / unknown)
 *               "gr4.5 OFF:0"   (enable=0 or 0 pillars)
 *               "gr4.5 OFF:SD"  (no microSD card inserted)
 *               "gr4.5 OFF:MT"  (cached-SD mount wait failed)
 *               "gr4.5 OFF:CF"  (missing C:\GR\ENABLE.CFG)
 *               "gr4.5 OFF:SZ"  (invalid attr or size)
 *               "gr4.5 OFF:OP"  (FileSystem::Open failed)
 *               "gr4.5 OFF:RD"  (FileSystem::Read failed)
 *               "gr4.5 OFF:CR"  (strict parse or IEEE CRC-32 failed)
 *               "gr4.5 OFF:MD"  (blocked body model ID, e.g. Monochrome)
 *               "gr4.5 OFF:PL"  (PLAY+Power / non-normal boot mode)
 *
 * Preserves r4-r11, sp, lr; returns stock TextView::SetText's r0.
 */
    .global bg_about_ver_set_text
    .type bg_about_ver_set_text, %function
bg_about_ver_set_text:
    push    {r4, r5, r6, lr}                    /* 16 B, 8-B aligned */
    sub     sp, sp, #32                         /* 32 B bounded ASCII buffer */
    mov     r4, r0                              /* save TextView* */

    /* Pre-zero 32-byte stack buffer (strict NUL termination guarantee). */
    mov     r0, sp
    add     r1, sp, #32
    bl      bg_zero_range

    /* Inspect CFW_KILLSW (0x550584f4..0x55058500). */
    movw    r0, #:lower16:CFW_KILLSW_VA
    movt    r0, #:upper16:CFW_KILLSW_VA
    ldr     r1, [r0, #0x00]                     /* cfw_boot_magic / diag */
    movw    r2, #:lower16:CFW_BOOT_MAGIC
    movt    r2, #:upper16:CFW_BOOT_MAGIC
    cmp     r1, r2
    bne     .Lver_disarmed
    dmb     ish
    ldr     r2, [r0, #0x04]                     /* cfw_enable_flags */
    ldr     r3, [r0, #0x08]                     /* cfw_fault_flags */
    cmp     r3, #0
    bne     .Lver_fault                         /* sticky fault != 0 -> "gr4.5 F<8-hex>" */
    tst     r2, #CFW_FLAG_MASTER
    beq     .Lver_disarmed_plain

    /* Require >= 1 active pillar bit (AF b00..b19, UI b20, BATT b24, WIFI b26). */
    movw    r6, #0xffff
    movt    r6, #0x051f                         /* 0x051fffff */
    tst     r2, r6
    beq     .Lver_disarmed_plain

    /* Armed, fault == 0: copy BG_CFW_VER_STR ("Ver.1.21-gr4.5", 14 chars). */
    movw    r1, #:lower16:.Lstr_cfw_ver
    movt    r1, #:upper16:.Lstr_cfw_ver
    mov     r5, sp
.Lver_armed_loop:
    ldrb    r3, [r1], #1
    cmp     r3, #0
    beq     .Lver_call_set_text
    strb    r3, [r5], #1
    b       .Lver_armed_loop

.Lver_fault:
    /* Copy suffix ("gr4.5") + " F" + 8 uppercase hex nibbles of r3 (15 chars). */
    movw    r1, #:lower16:.Lstr_cfw_ver
    movt    r1, #:upper16:.Lstr_cfw_ver
    add     r1, r1, #BG_CFW_VER_SUFFIX_OFF
    mov     r5, sp
.Lver_fault_pfx:
    ldrb    r0, [r1], #1
    cmp     r0, #0
    beq     .Lver_fault_f
    strb    r0, [r5], #1
    b       .Lver_fault_pfx
.Lver_fault_f:
    mov     r0, #0x20                           /* ' ' */
    strb    r0, [r5], #1
    mov     r0, #0x46                           /* 'F' */
    strb    r0, [r5], #1
    mov     r6, #28
.Lver_hex_loop:
    lsr     r0, r3, r6
    and     r0, r0, #0xf
    cmp     r0, #10
    addlo   r0, r0, #0x30                       /* '0'..'9' */
    addhs   r0, r0, #(0x41 - 10)                /* 'A'..'F' */
    strb    r0, [r5], #1
    subs    r6, r6, #4
    bge     .Lver_hex_loop
    b       .Lver_call_set_text

.Lver_disarmed_plain:
    mov     r1, #0                              /* suppress :diag on magic==GR41 */

.Lver_disarmed:
    /* Copy suffix ("gr4.5") + " OFF" (9 chars), then optional ":<diag>". */
    movw    r2, #:lower16:.Lstr_cfw_ver
    movt    r2, #:upper16:.Lstr_cfw_ver
    add     r2, r2, #BG_CFW_VER_SUFFIX_OFF
    mov     r5, sp
.Lver_dis_pfx:
    ldrb    r3, [r2], #1
    cmp     r3, #0
    beq     .Lver_dis_off
    strb    r3, [r5], #1
    b       .Lver_dis_pfx
.Lver_dis_off:
    mov     r3, #0x20                           /* ' ' */
    strb    r3, [r5], #1
    mov     r3, #0x4f                           /* 'O' */
    strb    r3, [r5], #1
    mov     r3, #0x46                           /* 'F' */
    strb    r3, [r5], #1
    strb    r3, [r5], #1

    /* Append ":<code1-2>" iff (magic & ~0xff) == CFW_DIAG_PREFIX and 1 <= diag <= 11. */
    bic     r2, r1, #0xff
    movw    r3, #:lower16:CFW_DIAG_PREFIX
    movt    r3, #:upper16:CFW_DIAG_PREFIX
    cmp     r2, r3
    bne     .Lver_call_set_text
    and     r1, r1, #0xff
    cmp     r1, #1
    blo     .Lver_call_set_text
    cmp     r1, #BG_DIAG_MAX
    bhi     .Lver_call_set_text
    mov     r3, #0x3a                           /* ':' */
    strb    r3, [r5], #1
    sub     r1, r1, #1
    movw    r2, #:lower16:.Ltbl_diag_codes
    movt    r2, #:upper16:.Ltbl_diag_codes
    add     r2, r2, r1, lsl #1
    ldrb    r3, [r2, #0]
    strb    r3, [r5], #1
    ldrb    r3, [r2, #1]
    cmp     r3, #0
    strbne  r3, [r5], #1

.Lver_call_set_text:
    mov     r3, #0
    strb    r3, [r5]                            /* explicit NUL terminator */
    mov     r0, r4                              /* TextView* */
    mov     r1, sp                              /* bounded badge ASCII string */
    bl      stock_textview_set_text             /* 0x53590db8 */
    mov     r4, r0                              /* preserve return value */
    mov     r0, sp
    add     r1, sp, #32
    bl      bg_zero_range                       /* wipe stack buffer */
    mov     r0, r4
    add     sp, sp, #32
    pop     {r4, r5, r6, pc}

    .global bg_code_end
bg_code_end:

/* Read-only ASCII string literals (kept after bg_code_end inside AP=6 RO .text). */
    .p2align 2
.Lstr_cfg_path:
    .asciz  "C:\\GR\\ENABLE.CFG"
.Lstr_schema:
    .ascii  "schema=gr4-cfw-enable/v1"
.Lstr_target:
    .ascii  "target=gr4-v1.21"
.Lstr_enable:
    .ascii  "enable="
.Lstr_af:
    .ascii  "af="
.Lstr_ui:
    .ascii  "instant_ui="
.Lstr_batt:
    .ascii  "battery="
.Lstr_wifi:
    .ascii  "wifi="
.Lstr_crc:
    .ascii  "crc32="
.Lstr_cfw_ver:
    .asciz  BG_CFW_VER_STR
.Ltbl_diag_codes:
    .ascii  "SD"                                /* 1: BG_DIAG_NO_CARD */
    .ascii  "MT"                                /* 2: BG_DIAG_MOUNT_WAIT_FAIL */
    .ascii  "CF"                                /* 3: BG_DIAG_STAT_FAIL */
    .ascii  "SZ"                                /* 4: BG_DIAG_ATTR_OR_SIZE */
    .ascii  "OP"                                /* 5: BG_DIAG_OPEN_FAIL */
    .ascii  "RD"                                /* 6: BG_DIAG_READ_FAIL */
    .ascii  "CR"                                /* 7: BG_DIAG_CRC_FAIL */
    .byte   0x30, 0x00                          /* 8: BG_DIAG_ENABLE_ZERO ("0") */
    .byte   0x30, 0x00                          /* 9: BG_DIAG_NO_PILLAR ("0") */
    .ascii  "MD"                                /* 10: BG_DIAG_MODEL_BLOCK */
    .ascii  "PL"                                /* 11: BG_DIAG_NON_NORMAL_MODE */
    .p2align 2

    .global bg_cave_end
bg_cave_end:
