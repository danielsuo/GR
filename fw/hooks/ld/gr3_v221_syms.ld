/* Verified stock A7RTOS symbol addresses for Ricoh GR III v2.21 & GR IIIx v1.71
 * (load base 0x53000000, size 0x010be940; unified KB588/KB609 AF binary).
 * Clean-room symbolic addresses only — zero proprietary firmware bytes.
 */

/* Verified free executable code-cave window (7,680 zero bytes: 0x53002200..0x53004000). */
PROVIDE(GR_CAVE_SW_FOCUS_LIMITER_BASE = 0x53002200);
PROVIDE(GR_CAVE_ZAF_CONF_NEON_BASE    = 0x53002600);

/* Stock ZAF (on-sensor PDAF) routines (ZafContrast.cpp / ZafCorrelation.cpp). */
PROVIDE(ZafContrastBase_CalcFirstDiff        = 0x533eaa54); /* @func */
PROVIDE(ZafCorrelationBase_CalcSadAndSsd     = 0x533eac00); /* @func */
PROVIDE(ZafContrast_CalcShiftedLrContrast    = 0x5341bba4); /* @func */
PROVIDE(ZafCorrelation_ScaleContrastThresh   = 0x5341ccc4); /* @func */
PROVIDE(ZafCorrelation_SelectBetterCandidate = 0x5341d7b8); /* @func */

/* Stock CAF (contrast AF) & SwFocusLimiter routines (CafProcess.cpp / CafDetection.cpp). */
PROVIDE(AfOtherAccess_GetFocusLimitMode      = 0x533f136c); /* @func */
PROVIDE(CafProcess_UpdateFocusLimitState     = 0x533f4a50); /* @func */
PROVIDE(CafDetection_RefinePeakIndex         = 0x5340e4ac); /* @func */
PROVIDE(CafProjectDependData_GetDetectParam  = 0x5341b5d8); /* @func */
PROVIDE(CafProjectDependData_GetScanParam    = 0x5341b69c); /* @func */

/* Stock runtime KB588 (GR III 18.3 mm) vs KB609 (GR IIIx 26.1 mm) selectors. */
PROVIDE(CommonPropertyManager_GetFocalLengthMm = 0x535564f4); /* @func */
PROVIDE(CommonPropertyManager_IsGr3xFocalLen   = 0x53556570); /* @func */
PROVIDE(SystemConfig_SetupProjectType          = 0x536b7718); /* @func */
PROVIDE(SystemConfig_GetProjectType            = 0x536b7ac4); /* @func */

/* Stock FocusControl stepper home-position getters (model-dependent KB588/KB609). */
PROVIDE(FocusControl_GetHpCoarseSpeedPps       = 0x53700660); /* @func */
PROVIDE(FocusControl_GetHpFineSpeedPps         = 0x537007a0); /* @func */
PROVIDE(FocusControl_GetHpDriveTable           = 0x537007e8); /* @func */
PROVIDE(FocusControl_GetHpBackoffPulses        = 0x53700820); /* @func */

/* Isolated runtime config & telemetry block in emulator/hook RAM arena. */
PROVIDE(g_sw_focus_limiter_cfg = 0x5f13f000);
PROVIDE(g_sw_focus_limiter_tel = 0x5f13f020);
PROVIDE(g_zaf_conf_cfg         = 0x5f13f040);
PROVIDE(g_zaf_conf_tel         = 0x5f13f060);
