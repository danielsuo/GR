#![forbid(unsafe_code)]

//! Clean-room Ricoh GR IV (`v1.21`) hardware-in-the-loop (`fw/hil/ricoh-gr-iv`) target.
//!
//! Isolates all Ricoh GR IV firmware/hardware specifics strictly outside `af/`:
//! - [`manifest`]: Binary-verified stock Tier-0 transport audit (`mtpd` VID `0x25FB`,
//!   PIDs `0x2121/0x2123/0x2125/0x2127/0x2129` on `19c00000.dwc3`, `webapid` 25 HTTP
//!   `/v1/*` routes + `WS /v1/changes`, `camctld` `/tmp/server.sock`, `A7RTOS`
//!   `CaptureCommandProcessor` @ `0x535B_9528`, DNG `0xC634` MakerNote), Stage A
//!   zero-flash SD -> Core 3 Linux (`5.15.196 armv7l`) USB-C CDC-ACM (`usb_f_acm.ko`
//!   -> `/dev/ttyGS0`) + `5 GHz 802.11ax` (NXP IW612 `uap0`) bundle builder/auditor,
//!   and hard zero-flash + 8-partition safety-fence guards.
//! - [`daemon`]: `af-camd` Core 3 Linux RAM daemon service with lock-free
//!   double-buffered `< 50 ms` CRC32-verified `GR4N v1` NEON model/tune hot-swap,
//!   `40 MHz` ARMv7 arch-timer (`gr4.dts:482`) on-silicon Cortex-A7 NEON benchmarker
//!   (bit-exact `x86_64` == `armv7`), and pluggable `StageBMailboxDriver`.
//! - [`mailbox`]: Non-cached shareable Core 3 <-> `A7RTOS` `af_hil_mbox_v1` layout
//!   (`0x50AC_0200..0x50AC_1000`, `3,584 B`, seqlock + IEEE-CRC32, 8-slot `ZafWaveData`
//!   raw `u16` strip ring + `736x512` `Small YCC` `"GR4F"` descriptor + `288 B`
//!   CRC32-framed `gr4_af_trace_v1` `"GR4T"` record).
//! - [`stage_b_cave`]: Clean-room soft-float ARMv7 Thumb-2 `AP=6` RO Stage B `A7RTOS`
//!   code-cave hook (`CAVE_B` `0x5300_0D50..0x5300_2000`, `4,784 B`, `0` B mutable
//!   state in cave), verified in Unicorn 2.1.5 Cortex-A7 for in-RTOS `[-160, +400]`
//!   & `<= 2,500`/`1,500 pps` (at `T <= 5 C`) bounds, in-RTOS CRC32 rejection,
//!   seqlock telemetry export, Stock-vs-Candidate A/B switching, and dead-man
//!   heartbeat watchdog auto-revert with `0` persistent flash writes and `0` fenced
//!   partitions touched.

pub mod daemon;
pub mod mailbox;
pub mod manifest;
pub mod stage_b_cave;
pub mod tier0;
pub mod tier_b;

pub use daemon::{
    build_reference_split_pupil_gr4n, extract_uyvy_center_luma_patch, AfCamdService,
    DoubleBufferedGr4nStore, StageBMailboxDriver,
};
pub use mailbox::{
    CaveStatus, Gr4Mailbox, MailboxHeader, GR4_SMALL_YCC_MAGIC, GR4_TRACE_MAGIC, GR4_TRACE_VER_LEN,
    MAILBOX_MAGIC, MAILBOX_TOTAL_BYTES, MAILBOX_VERSION, TRACE_FLAG_HIL_CANDIDATE, TRACE_REC_BYTES,
};
pub use manifest::{
    assert_not_fenced_partition, assert_zero_flash_path, audit_sd_bundle, stage_sd_bundle,
    validate_elf32_arm_binary, Gr4TargetManifest, Gr4Tier0BridgeSpec, SdBundleAudit,
    GR4_ARCH_TIMER_HZ, GR4_CORE3_CAMCTLD_SOCK, GR4_CORE3_CDC_ACM_DEV, GR4_CORE3_IPC_PAGE_VA,
    GR4_CORE3_TMPFS_DIR, GR4_HIL_MBOX_BYTES, GR4_HIL_MBOX_VA, GR4_STOCK_PTP_ADVERTISED_OPS,
    GR4_STOCK_PTP_EXTRA_DISPATCHED_OPS, GR4_USB_PIDS_MTP, GR4_USB_PID_MTP_DEFAULT,
    GR4_USB_UDC_NAME, GR4_V121_A7RTOS_FULL_BIN_OFF, GR4_V121_A7RTOS_LOAD_VA,
    GR4_V121_ALC_MOVE_FOCUS_VA, GR4_V121_ALC_SET_CTRL_MODE_VA, GR4_V121_ALC_STOP_FOCUS_VA,
    GR4_V121_CAPTURE_CMD_PROC_VA, GR4_V121_CAVE_A_MAX_BYTES, GR4_V121_CAVE_A_VA,
    GR4_V121_CAVE_B_END, GR4_V121_CAVE_B_MAX_BYTES, GR4_V121_CAVE_B_VA, GR4_V121_DNG_PRIVDATA_VA,
    GR4_V121_HIL_RO_EXT_MAX_BYTES, GR4_V121_HIL_RO_EXT_VA, GR4_V121_IMAGE1_BASE_PA,
    GR4_V121_IMAGE1_END_PA, GR4_V121_LVP_SMALL_YCC_VA, GR4_V121_SMALL_YCC_SLOT_BYTES,
    GR4_V121_ZAF_CORR_RUN_VA, GR4_V121_ZWD_HEAD_OFF, GR4_V121_ZWD_RING_SLOTS,
    GR4_V121_ZWD_SLOT_STRIDE, GR4_V121_ZWD_VALID_OFF, RICOH_GR4_USB_VID, SAFETY_FENCED_PARTITIONS,
};
pub use stage_b_cave::{
    build_stage_b_cave, build_synthetic_rtos_stubs, StageBCaveArtifact, StageBCaveConfig,
    GR4_ALC_LFC_PTR_OFF, GR4_ALC_OWNER_ID_OFF, GR4_DEFAULT_ALC_OWNER_ID, GR4_LFC_BUSY_BYTE_OFF,
};
pub use tier0::{
    compute_luma_obs, encode_minimal_mjpeg_y8, encode_minimal_ricoh_dng, extract_first_mjpeg_frame,
    gr4_tier0_capability_flags, parse_dng_ricoh_makernote, CamctldClient, Gr4Tier0StockBridge,
    RicohMakerNoteAf, S1FocusReceipt, Tier0StockBridge, WebApiHttpClient, WebApiProps,
    WebApiResponse,
};
