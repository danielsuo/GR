/* Verified stock A7RTOS symbol addresses for Ricoh GR IV v1.21
 * (load base 0x53000000, size 0x0140ce00).
 * Clean-room symbolic addresses only — zero proprietary firmware bytes.
 */

/* Verified free executable AP=6 RO code-cave windows in A7RTOS .text:
 *   CAVE_B (secondary): 0x53000d50..0x53002000 (4,784 zero bytes)
 *   CAVE_A (primary)  : 0x53002200..0x53004000 (7,680 zero bytes)
 * Post-image AP=6 RO (XN=0) L1 MMU tail extension (outside the 0x0140ce00
 * stock image payload, inside 0x53000000..0x55000000 AP=6 section):
 *   HOOKS_RO_EXT      : 0x54410000..0x54412000 (8,192 bytes)
 */
PROVIDE(GR_CAVE_ZAF_CONF_NEON_BASE = 0x53002600);
PROVIDE(GR4_CAVE_B_BASE            = 0x53000d50);
PROVIDE(GR4_CAVE_A_BASE            = 0x53002200);
PROVIDE(GR4_HOOKS_RO_EXT_BASE      = 0x54410000);

/* Stock ZAF (on-sensor PDAF) & math routines (ARM32, bit 0 == 0). */
PROVIDE(__aeabi_uidiv                        = 0x53154aa4); /* @func */
PROVIDE(ZafContrastBase_CalcFirstDiff        = 0x5360b584); /* @func */
PROVIDE(ZafCorrelationBase_CalcSadAndSsd     = 0x5360b750); /* @func */
PROVIDE(ZafContrast_EvaluateContrastGate     = 0x53634228); /* @func */
PROVIDE(ZafCorrelation_SelectBetterCandidate = 0x53634c3c); /* @func */
PROVIDE(ZafCorrelation_Run                   = 0x53634e04); /* @func */
PROVIDE(ZafDefocus_PhaseToDefocusUm          = 0x53636690); /* @func */
PROVIDE(ZafWaveData_SelectStackCount         = 0x536402c4); /* @func */

/* Stock GR IV v1.21 H2/H6/H7/H8/H9/H11 A7RTOS routines (ARM32, bit 0 == 0). */
PROVIDE(AfLensControl_MoveFocus              = 0x5360e2e8); /* @func */
PROVIDE(AfLensControl_StopFocus              = 0x5360e468); /* @func */
PROVIDE(AfLensControl_SetNoOvershoot         = 0x5360e4e4); /* @func */
PROVIDE(AfLensControl_SetFocusCtrlMode       = 0x5360e6c4); /* @func */
PROVIDE(AfLensControl_GetMaxFocusPps         = 0x5360e8a8); /* @func */
PROVIDE(AfLensControl_GetDirDiff             = 0x5360e9b8); /* @func */
PROVIDE(CafProcess_OnModeChangeDone          = 0x53617168); /* @func */
PROVIDE(LiveViewControl_SwitchLiveView       = 0x53652dc8); /* @func */
PROVIDE(LiveViewControl_CompletionAck        = 0x53653910); /* @func */
PROVIDE(LiveViewControl_RequestModeSwitch    = 0x536539d0); /* @func */
PROVIDE(LiveViewProcess_SmallYccDispatch     = 0x5365ee94); /* @func */
PROVIDE(Cvcs_IsContrastAfSensorMode          = 0x53882d00); /* @func */
PROVIDE(Cvcs_ConvertDefectReadoutMode        = 0x538852c4); /* @func */
/* Mutating: returns 1 if [r0+0xcc] != 0, else writes [r0+0xd0..0xd8] to enqueue. */
PROVIDE(LensFocusControl_SubmitCmd           = 0x539526d4); /* @func */
PROVIDE(LensFocusControl_Replan              = 0x53954ffc); /* @func */

/* Caller-owned mutable hook runtime state in the unallocated AP=3 cached RW
 * DRAM gap (0x58839080..0x59000000), at AF_STATE_4K + 0x080 (232 B).
 * Strictly outside all named RTOS/ISP DRAM pools (0x59000000..0x80000000,
 * including live IMAGE1 0x5d8a0000..0x80000000).
 *
 * Legacy reference-only `g_zaf_conf_{cfg,tel}` are intentionally omitted here;
 * reference builds pass them explicitly inside AF_STAGE_4K.PhaseConfTel
 * (0x58fe1610 / 0x58fe1620), never inside 0x59000000..0x80000000.
 */
PROVIDE(g_gr4_hook_state = 0x58fe0080);

ASSERT(!DEFINED(g_gr4_hook_state) || g_gr4_hook_state == 0x58fe0080,
       "g_gr4_hook_state must stay pinned at AF_STATE_4K+0x080 (0x58fe0080)");
ASSERT(!DEFINED(g_gr4_hook_state) ||
       (g_gr4_hook_state < 0x59000000 || g_gr4_hook_state >= 0x80000000),
       "g_gr4_hook_state must not alias named DRAM pools 0x59000000..0x80000000");
ASSERT(!DEFINED(g_zaf_conf_cfg) ||
       (g_zaf_conf_cfg < 0x59000000 || g_zaf_conf_cfg >= 0x80000000),
       "g_zaf_conf_cfg must not alias named DRAM pools 0x59000000..0x80000000");
ASSERT(!DEFINED(g_zaf_conf_tel) ||
       (g_zaf_conf_tel < 0x59000000 || g_zaf_conf_tel >= 0x80000000),
       "g_zaf_conf_tel must not alias named DRAM pools 0x59000000..0x80000000");
