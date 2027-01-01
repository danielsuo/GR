@ Typed absolute stock ARM32 function symbols for Ricoh GR IV v1.21 (KB636).
@ Kept in a separate translation unit from gr4_cfw_af_tramp.S so the assembler
@ always emits R_ARM_JUMP24 / R_ARM_CALL relocations (never folding an absolute
@ `.set` address against unlinked section offset 0), and marked `%function` so
@ Thumb-2 callers emit interworking BLX (bit 0 == 0 -> ARM32).

.syntax unified
.cpu cortex-a7
.arm

.macro STOCK_ARM_FN name, addr
    .global \name
    .type \name, %function
    .set \name, \addr
.endm

STOCK_ARM_FN stock_ZafWaveData_SelectStackCount,     0x536402c4
STOCK_ARM_FN stock_ZafContrast_EvaluateContrastGate, 0x53634228
STOCK_ARM_FN stock_ZafCorrelation_Run,               0x53634e04
STOCK_ARM_FN stock_CafProcess_ZafPreSlew,            0x53622bc0
STOCK_ARM_FN stock_CafProcess_SearchContrastAfInit,  0x53623098
STOCK_ARM_FN stock_CafProcess_Scanning,              0x5362175c
STOCK_ARM_FN stock_CafProcess_StopScan,              0x5361a368
STOCK_ARM_FN stock_CafProcess_PeakReturn,            0x5362646c
STOCK_ARM_FN stock_CafProcess_WobbleGate,            0x536269f0
STOCK_ARM_FN stock_CafProcess_WobbleStep,            0x5361f6c8
STOCK_ARM_FN stock_CafProcess_AfcRetrigger,          0x53614ec4
STOCK_ARM_FN stock_OtherafProcess_Snap,              0x53633998
STOCK_ARM_FN stock_OtherafProcess_AcquireOwner,      0x5363390c
STOCK_ARM_FN stock_OtherafProcess_FinishNotify,      0x53633938
STOCK_ARM_FN stock_OtherafProcess_GetSnapDist,       0x53633800
STOCK_ARM_FN stock_AfNotify_Send,                    0x5360a4f0
STOCK_ARM_FN stock_LensFocusControl_SubmitCmd,       0x539526d4
STOCK_ARM_FN stock_LensFocusControl_CtrlCmd,         0x53955304
STOCK_ARM_FN stock_LensCalc_GetModeFlag,             0x5396b4dc
STOCK_ARM_FN stock_LensCalc_DistToInvDist,           0x5396b648
STOCK_ARM_FN stock_LensCalc_InvDistToPulse,          0x5396b6ec
STOCK_ARM_FN stock_LiveViewProcess_SmallYccDispatch, 0x5365ee94
STOCK_ARM_FN stock_TrackObjPipeSvc_Track,            0x538e8b7c
STOCK_ARM_FN stock_FaceDetect_GetSerchMainFace,      0x53896398
STOCK_ARM_FN stock_Cvcs_IsContrastAfSensorMode,      0x53882d00
STOCK_ARM_FN stock_LiveViewControl_RequestModeSwitch,0x536539d0
STOCK_ARM_FN stock_Mutex_IsOwnedByCurrentTask,       0x53908550
STOCK_ARM_FN stock_Mutex_Lock,                       0x539085c8
STOCK_ARM_FN stock_Mutex_Unlock,                     0x5390871c
STOCK_ARM_FN stock_TempData_ReadDc,                  0x53782520

@ Typed aliases for gr4_v121_hooks.cpp imports (ARM32, bit 0 == 0).
STOCK_ARM_FN AfLensControl_MoveFocus,                0x5360e2e8
STOCK_ARM_FN AfLensControl_StopFocus,                0x5360e468
STOCK_ARM_FN AfLensControl_SetNoOvershoot,           0x5360e4e4
STOCK_ARM_FN AfLensControl_SetFocusCtrlMode,         0x5360e6c4
STOCK_ARM_FN AfLensControl_GetMaxFocusPps,           0x5360e8a8
STOCK_ARM_FN AfLensControl_GetDirDiff,               0x5360e9b8
STOCK_ARM_FN LiveViewControl_CompletionAck,          0x53653910
STOCK_ARM_FN LiveViewControl_RequestModeSwitch,      0x536539d0
STOCK_ARM_FN Cvcs_IsContrastAfSensorMode,            0x53882d00
STOCK_ARM_FN Cvcs_ConvertDefectReadoutMode,          0x538852c4
STOCK_ARM_FN LensFocusControl_Replan,                0x53954ffc
