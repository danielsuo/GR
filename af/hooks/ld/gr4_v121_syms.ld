/* Verified stock A7RTOS symbol addresses for Ricoh GR IV v1.21
 * (load base 0x53000000, size 0x0140ce00).
 * Clean-room symbolic addresses only — zero proprietary firmware bytes.
 */

/* Verified free executable code-cave window (7,680 zero bytes: 0x53002200..0x53004000). */
PROVIDE(GR_CAVE_ZAF_CONF_NEON_BASE = 0x53002600);

/* Stock ZAF (on-sensor PDAF) & math routines. */
PROVIDE(__aeabi_uidiv                        = 0x53154aa4); /* @func */
PROVIDE(ZafContrastBase_CalcFirstDiff        = 0x5360b584); /* @func */
PROVIDE(ZafCorrelationBase_CalcSadAndSsd     = 0x5360b750); /* @func */
PROVIDE(ZafContrast_EvaluateContrastGate     = 0x53634228); /* @func */
PROVIDE(ZafCorrelation_SelectBetterCandidate = 0x53634c3c); /* @func */
PROVIDE(ZafDefocus_PhaseToDefocusUm          = 0x53636690); /* @func */

/* Isolated runtime config & telemetry block in emulator/hook RAM arena. */
PROVIDE(g_zaf_conf_cfg = 0x5f13f040);
PROVIDE(g_zaf_conf_tel = 0x5f13f060);
