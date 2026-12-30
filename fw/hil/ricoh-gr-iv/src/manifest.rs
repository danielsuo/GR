#![forbid(unsafe_code)]

//! Clean-room Ricoh GR IV (`v1.21`) Stage A & Stage B target descriptor,
//! binary-verified stock transport audit, safety-fenced partition & zero-flash
//! path guard, and deterministic SD RAM-only staging bundle builder/auditor.
//!
//! Zero proprietary firmware bytes, zero hidden service-mode triggers/tokens,
//! and zero flash-writer operations exist anywhere in this crate.

use std::fs;
use std::path::{Component, Path, PathBuf};

use gr_af_hil::{SafetyViolationKind, TetherError};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Ricoh GR IV USB-C Vendor ID (`0x25FB`, `bcdUSB = 0x0320`, verified from `usb30dev_mtp_func*.sh`).
pub const RICOH_GR4_USB_VID: u16 = 0x25FB;
/// Stock GR IV USB-C gadget Product IDs across `usb30dev_mtp_func{,_h,_n,_nh,_ow}.sh` on `19c00000.dwc3`.
pub const GR4_USB_PIDS_MTP: [u16; 5] = [0x2121, 0x2123, 0x2125, 0x2127, 0x2129];
/// Default stock MTP USB Product ID (`usb30dev_mtp_func.sh`: `0x2123`).
pub const GR4_USB_PID_MTP_DEFAULT: u16 = 0x2123;
/// Synopsys DesignWare USB 3.0 peripheral controller (`gr4.dts:797`: `dwc3@19c00000`).
pub const GR4_USB_UDC_NAME: &str = "19c00000.dwc3";
/// Core 3 Linux ConfigFS USB CDC-ACM gadget character device (`usb_f_acm.ko` + `usb_f_serial.ko`).
pub const GR4_CORE3_CDC_ACM_DEV: &str = "/dev/ttyGS0";
/// Core 3 Linux `camctld` local IPC UNIX socket (`/tmp/server.sock`).
pub const GR4_CORE3_CAMCTLD_SOCK: &str = "/tmp/server.sock";
/// Core 3 Linux `tmpfs` working directory (volatile RAM only; wiped on power-cycle).
pub const GR4_CORE3_TMPFS_DIR: &str = "/run/af-camd";

/// Stock `mtpd` (`GetDeviceInfo` @ `0x3fe08`) 14 advertised PIMA-15740 PTP opcodes.
pub const GR4_STOCK_PTP_ADVERTISED_OPS: [u16; 14] = [
    0x1001, 0x1002, 0x1003, 0x1004, 0x1005, 0x1006, 0x1007, 0x1008, 0x1009, 0x100A, 0x1014, 0x1015,
    0x1016, 0x101B,
];
/// Additional non-fenced opcodes dispatched by `mtpd::handleRequest` (`0x1017`, `0x95C1..=0x95C5`).
/// Note: unadvertised vendor factory opcodes are strictly safety-fenced OFF and excluded;
/// legacy `0x9001..=0x9018` (`doFocusControlNew` etc.) is rejected by `<= 0x908f` @ `0x40740`.
pub const GR4_STOCK_PTP_EXTRA_DISPATCHED_OPS: [u16; 6] =
    [0x1017, 0x95C1, 0x95C2, 0x95C3, 0x95C4, 0x95C5];

/// GR IV `v1.21` `A7RTOS` load base VA (`0x5300_0000`; `file_off = 0x0001_7D28` in `gr4_full.bin`).
pub const GR4_V121_A7RTOS_LOAD_VA: u32 = 0x5300_0000;
/// GR IV `v1.21` `A7RTOS` byte offset inside unpacked `gr4_full.bin` (`0x0001_7D28`).
pub const GR4_V121_A7RTOS_FULL_BIN_OFF: usize = 0x0001_7D28;
/// Verified secondary `AP=6` RO (`XN=0`) executable zero cave `CAVE_B` (`0x5300_0D50..0x5300_2000`, `4,784 B`).
pub const GR4_V121_CAVE_B_VA: u32 = 0x5300_0D50;
pub const GR4_V121_CAVE_B_MAX_BYTES: u32 = 0x0000_12B0;
pub const GR4_V121_CAVE_B_END: u32 = GR4_V121_CAVE_B_VA + GR4_V121_CAVE_B_MAX_BYTES;
/// Verified primary `AP=6` RO (`XN=0`) executable zero cave `CAVE_A` (`0x5300_2200..0x5300_4000`, `7,680 B`).
pub const GR4_V121_CAVE_A_VA: u32 = 0x5300_2200;
pub const GR4_V121_CAVE_A_MAX_BYTES: u32 = 0x0000_1E00;
/// Optional co-hosting `AP=6` RO (`XN=0`) L1 MMU tail window (`0x5441_6000..0x5441_7000`, `4,096 B`),
/// strictly disjoint from `GR4_HOOKS_RO_EXT_VA` (`0x5441_0000..0x5441_2000`), `PYRAMID_RO_EXT`
/// (`0x5441_2000..0x5441_6000`), and `AF_CDAF_RO_EXT` (`0x5441_7000..0x5441_A000`) when co-loaded
/// with `gr4_v121_frontier_cave.elf` + `H1-H11` + `+F7` raw pyramid.
pub const GR4_V121_HIL_RO_EXT_VA: u32 = 0x5441_6000;
pub const GR4_V121_HIL_RO_EXT_MAX_BYTES: u32 = 0x0000_1000;

/// Verified stock `A7RTOS` routine VAs (`v1.21`, ARM32):
/// - `CaptureCommandProcessor` @ `0x535B_9528` (`cmp r0, #4`: dispatches only `0..=4`, drops `subcmd=5` `FocusControl`)
/// - `AfLensControl_MoveFocus` @ `0x5360_E2E8`, `StopFocus` @ `0x5360_E468`, `SetFocusCtrlMode` @ `0x5360_E6C4`
/// - `ZafCorr_Run` @ `0x5363_4E04` (8-slot `ZafWaveData`, slot stride `0x14114`, head `+0xA08B8`, valid `+0xA08BA`)
/// - `Lvp_SmallYcc` @ `0x5365_EE94` (`736x512` UYVY = `0xB8000 B` in `IMAGE1` `0x5D8A_0000..0x8000_0000`)
/// - `DNGPrivateData` (`0xC634`) MakerNote emitter @ `0x5381_1FC8` (tag table @ `0x53B7_5700`)
pub const GR4_V121_CAPTURE_CMD_PROC_VA: u32 = 0x535B_9528;
pub const GR4_V121_ALC_MOVE_FOCUS_VA: u32 = 0x5360_E2E8;
pub const GR4_V121_ALC_STOP_FOCUS_VA: u32 = 0x5360_E468;
pub const GR4_V121_ALC_SET_CTRL_MODE_VA: u32 = 0x5360_E6C4;
pub const GR4_V121_ZAF_CORR_RUN_VA: u32 = 0x5363_4E04;
pub const GR4_V121_LVP_SMALL_YCC_VA: u32 = 0x5365_EE94;
pub const GR4_V121_DNG_PRIVDATA_VA: u32 = 0x5381_1FC8;

/// Verified `ZafWaveData` 8-slot ring layout offsets (`0x115E10 B` struct).
pub const GR4_V121_ZWD_RING_SLOTS: usize = 8;
pub const GR4_V121_ZWD_SLOT_STRIDE: u32 = 0x0001_4114;
pub const GR4_V121_ZWD_HEAD_OFF: u32 = 0x000A_08B8;
pub const GR4_V121_ZWD_VALID_OFF: u32 = 0x000A_08BA;

/// Verified `Small YCC` zero-copy `IMAGE1` DRAM bounds (`736 x 512 x 2 = 0xB8000 B`).
pub const GR4_V121_IMAGE1_BASE_PA: u32 = 0x5D8A_0000;
pub const GR4_V121_IMAGE1_END_PA: u32 = 0x8000_0000;
pub const GR4_V121_SMALL_YCC_SLOT_BYTES: u32 = 736 * 512 * 2;

/// Non-cached shareable Core 3 <-> `A7RTOS` IPC page (`0x50AC_0000`, `4,096 B`) and
/// `af_hil_mbox_v1` carveout (`0x50AC_0200..0x50AC_1000`, `3,584 B`, strictly disjoint
/// from `+0x000..+0x200` `H11` dual-seqlock subject-detection slots).
pub const GR4_CORE3_IPC_PAGE_VA: u32 = 0x50AC_0000;
pub const GR4_HIL_MBOX_VA: u32 = 0x50AC_0200;
pub const GR4_HIL_MBOX_BYTES: usize = 0x0E00; // 3,584 B (0x50AC_0200..0x50AC_1000)

/// GR IV ARMv7 generic timer (`arm,armv7-timer` @ `gr4.dts:482`: `0x0262_5A00 = 40,000,000 Hz`).
/// Note: `arm,cortex-a7-pmu` @ `gr4.dts:486..490` is `status = "disabled"` on stock DTB
/// (`CONFIG_ARM_PMU=y`, `CONFIG_MODULE_SIG_FORCE` unset), so Stage A uses the always-on
/// `40 MHz` arch-timer (`25 ns/tick`) with zero kernel module modification required.
pub const GR4_ARCH_TIMER_HZ: u64 = 40_000_000;

/// Safety-fenced firmware partitions that Stage A and Stage B MUST NEVER touch or reference.
pub const SAFETY_FENCED_PARTITIONS: [&str; 8] = [
    "BOOTPARA", "DRAMPARA", "PARTPARA", "M0", "BOOT", "CPU", "SRIC", "FDRVPARA",
];

/// Hard-rejects any operation targeting one of the 8 safety-fenced GR IV partitions.
pub fn assert_not_fenced_partition(partition_name: &str) -> Result<(), TetherError> {
    let norm = partition_name.trim().to_ascii_uppercase();
    for fenced in SAFETY_FENCED_PARTITIONS {
        if norm == fenced {
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::FlashWriteForbidden,
                detail: format!("safety fence blocked protected firmware partition `{fenced}`"),
            });
        }
    }
    Ok(())
}

/// Forbidden flash / non-volatile storage device and updater prefixes on Core 3 Linux.
/// `af-camd` refuses to open, mmap, or stage any path matching these patterns.
pub const FORBIDDEN_FLASH_PREFIXES: &[&str] = &[
    "/dev/mtd",
    "/dev/nand",
    "/dev/mmcblk0",
    "/dev/ubi",
    "/dev/block/mtd",
    "/dev/block/mmcblk0",
    "/sys/class/mtd",
    "/proc/mtd",
];

/// Forbidden firmware-update / flash-tool filenames in any Stage A/B SD card bundle.
pub const FORBIDDEN_SD_FILENAMES: &[&str] = &[
    "gr4_fw.bin",
    "gr3_fw.bin",
    "gr3x_fw.bin",
    "fwdc239b.bin",
    "fwdc242b.bin",
    "fwdc243b.bin",
    "fwdc253b.bin",
    "firmware.bin",
    "nandwrite",
    "flashcp",
    "flash_erase",
    "fw_setenv",
    "mtd_debug",
];

/// Lexically normalizes a filesystem path without touching the filesystem: collapses `//`
/// and `.` segments, pops `..` segments against normal components (anchoring relative paths
/// against `current_dir()` when available, or clamping `..` at `/` so `../dev/mtd0` still
/// normalizes to `/dev/mtd0`).
fn normalize_lexical(path: &Path) -> PathBuf {
    use std::path::Component;
    let abs: PathBuf = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };
    let mut parts: Vec<std::ffi::OsString> = Vec::new();
    let mut rooted = false;
    for comp in abs.components() {
        match comp {
            Component::Prefix(p) => {
                parts.clear();
                parts.push(p.as_os_str().to_os_string());
                rooted = true;
            }
            Component::RootDir => {
                parts.clear();
                rooted = true;
            }
            Component::CurDir => {}
            Component::ParentDir => {
                let _ = parts.pop();
            }
            Component::Normal(seg) => parts.push(seg.to_os_string()),
        }
    }
    let mut out = if rooted {
        PathBuf::from("/")
    } else {
        PathBuf::new()
    };
    for seg in parts {
        out.push(seg);
    }
    out
}

/// Checks one already-normalized path against all forbidden flash device prefixes,
/// firmware-updater filename patterns (including generic `fwdc*.bin`), and fenced
/// partition stems.
fn check_normalized_flash_path(norm: &Path, display_raw: &str) -> Result<(), TetherError> {
    let norm_str = norm.to_string_lossy();
    let lower = norm_str.to_ascii_lowercase();
    let anchored = if lower.starts_with('/') {
        lower
    } else {
        format!("/{lower}")
    };
    for prefix in FORBIDDEN_FLASH_PREFIXES {
        if anchored.starts_with(prefix) {
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::FlashWriteForbidden,
                detail: format!(
                    "zero-flash guard blocked non-volatile device path `{display_raw}` (normalized `{norm_str}`, matches `{prefix}`)"
                ),
            });
        }
    }
    if let Some(name) = norm.file_name().and_then(|s| s.to_str()) {
        let nl = name.to_ascii_lowercase();
        if nl.starts_with("fwdc")
            && std::path::Path::new(&nl)
                .extension()
                .and_then(|s| s.to_str())
                == Some("bin")
        {
            return Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::FlashWriteForbidden,
                detail: format!("zero-flash guard blocked firmware-updater image `{name}`"),
            });
        }
        for bad in FORBIDDEN_SD_FILENAMES {
            if nl == *bad {
                return Err(TetherError::SafetyViolation {
                    kind: SafetyViolationKind::FlashWriteForbidden,
                    detail: format!("zero-flash guard blocked firmware-flash filename `{name}`"),
                });
            }
        }
        let stem = Path::new(name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(name);
        assert_not_fenced_partition(stem)?;
    }
    Ok(())
}

/// Rejects any filesystem path touching persistent flash/MTD/eMMC or fenced partitions (`0` flash writes),
/// including unnormalized aliases (`/dev/./mtd0`, `//dev/mtd0`, `/dev/foo/../mtd0`, `../dev/mtd0`),
/// symlinked leaves (even dangling symlinks to `/dev/mtd0`!), and symlinked ancestor directories.
pub fn assert_zero_flash_path(path: &Path) -> Result<(), TetherError> {
    let raw = path.to_string_lossy();
    // 1. Check raw lexical normalization (relative to cwd) AND root-clamped normalization
    //    (so `../dev/mtd0` from depth >= 2 is also caught if it escapes into `/dev/mtd*`).
    let norm = normalize_lexical(path);
    check_normalized_flash_path(&norm, &raw)?;
    if !path.is_absolute() {
        let root_clamped = normalize_lexical(&PathBuf::from("/").join(path));
        check_normalized_flash_path(&root_clamped, &raw)?;
    }

    // 2. Walk the *un-collapsed* absolute components left-to-right (matching POSIX pathname
    //    resolution: any symlink directory before `..` is resolved BEFORE handling `..`, so
    //    `ln -s /dev/shm sub; sub/../mtd0` resolves to `/dev/mtd0` and is blocked instead of
    //    being popped lexically!). Bounded to 16 symlink hops so loops fail closed, and also
    //    rejects dangling symlinks to `/dev/mtd0` when `/dev/mtd0` does not exist on host.
    let mut cur = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("/"))
            .join(path)
    };
    for _hop in 0..16 {
        let mut redirected: Option<PathBuf> = None;
        let mut prefix = PathBuf::new();
        let mut comps = cur.components();
        while let Some(c) = comps.next() {
            match c {
                Component::Prefix(p) => prefix.push(p.as_os_str()),
                Component::RootDir => prefix.push(Component::RootDir.as_os_str()),
                Component::CurDir => continue,
                Component::ParentDir => {
                    let _ = prefix.pop();
                    if prefix.as_os_str().is_empty() {
                        prefix.push(Component::RootDir.as_os_str());
                    }
                    check_normalized_flash_path(&prefix, &raw)?;
                    continue;
                }
                Component::Normal(seg) => prefix.push(seg),
            }
            check_normalized_flash_path(&prefix, &raw)?;
            if let Ok(meta) = fs::symlink_metadata(&prefix) {
                if meta.file_type().is_symlink() {
                    let target =
                        fs::read_link(&prefix).map_err(|e| TetherError::SafetyViolation {
                            kind: SafetyViolationKind::FlashWriteForbidden,
                            detail: format!(
                                "zero-flash guard could not inspect symlink `{}`: {e}",
                                prefix.display()
                            ),
                        })?;
                    let base = if target.is_absolute() {
                        target
                    } else {
                        prefix
                            .parent()
                            .unwrap_or_else(|| Path::new("/"))
                            .join(target)
                    };
                    check_normalized_flash_path(&normalize_lexical(&base), &raw)?;
                    // Preserve raw un-collapsed trailing components so any nested symlink
                    // inside `base` or `comps` is resolved before its following `..`!
                    let mut rest = base;
                    for rem in comps {
                        rest.push(rem.as_os_str());
                    }
                    redirected = Some(rest);
                    break;
                }
            }
        }
        match redirected {
            Some(next) => {
                cur = next;
            }
            None => {
                check_normalized_flash_path(&prefix, &raw)?;
                if let Ok(canon) = fs::canonicalize(path) {
                    check_normalized_flash_path(&canon, &raw)?;
                }
                if let Ok(canon) = fs::canonicalize(&prefix) {
                    check_normalized_flash_path(&canon, &raw)?;
                }
                return Ok(());
            }
        }
    }
    Err(TetherError::SafetyViolation {
        kind: SafetyViolationKind::FlashWriteForbidden,
        detail: format!("zero-flash guard rejected excessive symlink chain at `{raw}`"),
    })
}

/// Validates that `bytes` carries a 32-bit little-endian ARM (`EM_ARM = 40`) ELF header
/// suitable for staging onto Ricoh GR IV Core 3 Linux (`armv7l`).
pub fn validate_elf32_arm_binary(bytes: &[u8]) -> Result<(), TetherError> {
    if bytes.len() < 20 || &bytes[0..4] != b"\x7fELF" {
        return Err(TetherError::InvalidArgument(
            "af-camd binary must be an ELF32 little-endian ARM (EM_ARM=40) executable (bad/missing ELF magic)".to_string(),
        ));
    }
    let ei_class = bytes[4];
    let ei_data = bytes[5];
    let e_type = u16::from_le_bytes([bytes[16], bytes[17]]);
    let e_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    if ei_class != 1 || ei_data != 1 || e_machine != 40 || (e_type != 2 && e_type != 3) {
        return Err(TetherError::InvalidArgument(format!(
            "af-camd binary must be ELF32 LSB EM_ARM (class=1, data=1, type=2|3, machine=40), got class={ei_class}, data={ei_data}, type={e_type}, machine={e_machine}"
        )));
    }
    Ok(())
}

/// Binary-verified stock Tier-0 transport audit (`mtpd` + `webapid` + `camctld` + `A7RTOS`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gr4Tier0BridgeSpec {
    pub mtpd_advertised_ptp_ops: Vec<String>,
    pub mtpd_extra_dispatched_ops: Vec<String>,
    pub mtpd_focus_control_status: String,
    pub webapid_default_port: u16,
    pub webapid_http_route_count: u32,
    pub webapid_cgi_route_count: u32,
    pub webapid_s1_focus_route: String,
    pub webapid_s2_shoot_route: String,
    pub webapid_lens_params_route: String,
    pub webapid_liveview_route: String,
    pub webapid_dng_fetch_route: String,
    pub webapid_events_ws_route: String,
    pub camctld_unix_socket: String,
    pub dng_makernote_tag_hex: String,
    pub dng_hybrid_af_tags: Vec<String>,
}

impl Gr4Tier0BridgeSpec {
    /// Returns the binary-verified Ricoh GR IV `v1.21` stock Tier-0 transport surface.
    pub fn v121() -> Self {
        Self {
            mtpd_advertised_ptp_ops: GR4_STOCK_PTP_ADVERTISED_OPS
                .iter()
                .map(|op| format!("0x{op:04X}"))
                .collect(),
            mtpd_extra_dispatched_ops: GR4_STOCK_PTP_EXTRA_DISPATCHED_OPS
                .iter()
                .map(|op| format!("0x{op:04X}"))
                .collect(),
            mtpd_focus_control_status: "Double-gated on stock v1.21: mtpd rejects vendor opcodes <= 0x908F (@ 0x40740, making legacy 0x9001..0x9018 doFocusControlNew unreachable) and A7RTOS CaptureCommandProcessor (@ 0x535B9528) enforces `cmp r0, #4` (0=Release, 1=CancelTimer, 2=ChangeRemoteLvMode, 3=GetRemoteLvFrame, 4=Compose), dropping libcamera-controller FocusControl (subcmd=5). Arbitrary pulse stepping therefore requires Stage B A7RTOS hook (@ 0x5360E2E8).".to_string(),
            webapid_default_port: 80,
            webapid_http_route_count: 25,
            webapid_cgi_route_count: 0,
            webapid_s1_focus_route: "POST /v1/lens/focus (ReleaseOption mode=0, default pos=50,50)".to_string(),
            webapid_s2_shoot_route: "POST /v1/camera/shoot (af=off->1, af=on->2)".to_string(),
            webapid_lens_params_route: "PUT /v1/params/lens (focus_setting only; no MF pulse setter on stock)".to_string(),
            webapid_liveview_route: "GET /v1/liveview (multipart MJPEG; 0 leaf-shutter wear)".to_string(),
            webapid_dng_fetch_route: "GET /v1/photos/{dir}/{file} (image/x-adobe-dng & image/jpeg)".to_string(),
            webapid_events_ws_route: "WS /v1/changes".to_string(),
            camctld_unix_socket: GR4_CORE3_CAMCTLD_SOCK.to_string(),
            dng_makernote_tag_hex: "0xC634".to_string(),
            dng_hybrid_af_tags: vec![
                "0x023C (UNDEF[2644])".to_string(),
                "0x040A (UNDEF[1904])".to_string(),
            ],
        }
    }
}

/// Complete Stage A & Stage B tether architecture manifest for Ricoh GR IV `v1.21`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gr4TargetManifest {
    pub camera_id: String,
    pub firmware_rev: String,
    pub soc: String,
    pub core3_kernel: String,
    pub arch_timer_hz: u64,
    pub pmu_stock_status: String,
    pub usb_vid_hex: String,
    pub usb_pids_mtp_hex: Vec<String>,
    pub usb_udc: String,
    pub usb_gadget_modules: Vec<String>,
    pub cdc_acm_device: String,
    pub wifi_band: String,
    pub tier0_bridge: Gr4Tier0BridgeSpec,
    pub stage_a_tmpfs_dir: String,
    pub stage_a_boot_notes: String,
    pub stage_b_cave_va_hex: String,
    pub stage_b_cave_max_bytes: u32,
    pub stage_b_mailbox_va_hex: String,
    pub stage_b_mailbox_bytes: usize,
    pub safety_fenced_partitions: Vec<String>,
    pub persistent_flash_writes: u32,
    pub rollback_guarantee: String,
}

impl Gr4TargetManifest {
    /// Returns the canonical binary-verified clean-room Ricoh GR IV `v1.21` manifest.
    pub fn v121() -> Self {
        Self {
            camera_id: "ricoh_gr4".to_string(),
            firmware_rev: "1.21".to_string(),
            soc: "Socionext Milbeaut quad-core ARMv7 Cortex-A7 + NEON (AMP: Cores 0-2 A7RTOS @ 0x53000000, Core 3 Linux)".to_string(),
            core3_kernel: "Linux 5.15.196 armv7l (CONFIG_ARM_PMU=y, CONFIG_MODULE_SIG_FORCE unset)".to_string(),
            arch_timer_hz: GR4_ARCH_TIMER_HZ,
            pmu_stock_status: "gr4.dts:486..490 arm,cortex-a7-pmu status=\"disabled\"; Stage A benchmarks via always-on 40 MHz arm,armv7-timer (gr4.dts:482, 0x2625A00 Hz = 25 ns/tick)".to_string(),
            usb_vid_hex: format!("0x{RICOH_GR4_USB_VID:04X}"),
            usb_pids_mtp_hex: GR4_USB_PIDS_MTP
                .iter()
                .map(|p| format!("0x{p:04X}"))
                .collect(),
            usb_udc: GR4_USB_UDC_NAME.to_string(),
            usb_gadget_modules: vec![
                "usb_f_acm.ko".to_string(),
                "usb_f_serial.ko".to_string(),
                "usb_f_mtp.ko".to_string(),
            ],
            cdc_acm_device: GR4_CORE3_CDC_ACM_DEV.to_string(),
            wifi_band: "5 GHz 802.11ax (NXP IW612 SDIW612, hostapd_5GHz.conf ieee80211ax=1 he_oper_chwidth=1, uap0 192.168.0.2..10)".to_string(),
            tier0_bridge: Gr4Tier0BridgeSpec::v121(),
            stage_a_tmpfs_dir: GR4_CORE3_TMPFS_DIR.to_string(),
            stage_a_boot_notes: "Zero-flash SD RAM staging (`af-hil/af-camd`, `af-hil/safety.toml`, `af-hil/launch_ram.sh`, `af-hil/manifest.json`): copies `af-camd` into volatile `/run/af-camd` tmpfs on Core 3, binds stock `usb_f_acm.ko` on `19c00000.dwc3` -> `/dev/ttyGS0` (plus optional 5 GHz 802.11ax `uap0` / UNIX socket stream), bridges stock `webapid` (port 80) and `camctld` (`/tmp/server.sock`) for Tier-0 S1/S2/LV/DNG+0xC634 MakerNote, never stages firmware updater images, and never touches `/dev/mtd*`, `/dev/mmcblk0*`, or fenced partitions.".to_string(),
            stage_b_cave_va_hex: format!("0x{GR4_V121_CAVE_B_VA:08X}"),
            stage_b_cave_max_bytes: GR4_V121_CAVE_B_MAX_BYTES,
            stage_b_mailbox_va_hex: format!("0x{GR4_HIL_MBOX_VA:08X}"),
            stage_b_mailbox_bytes: GR4_HIL_MBOX_BYTES,
            safety_fenced_partitions: SAFETY_FENCED_PARTITIONS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            persistent_flash_writes: 0,
            rollback_guarantee: "Power-cycle or SD removal clears volatile `/run/af-camd` tmpfs, `0x50AC0200` `af_hil_mbox_v1` shared-RAM mailbox, and `0x53000D50` `CAVE_B` RAM overlay; heartbeat watchdog reverts A7RTOS to Stock automatically on timeout or cable drop.".to_string(),
        }
    }
}

/// Receipt emitted after staging and auditing a zero-flash Stage A SD bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdBundleAudit {
    pub root_dir: String,
    pub af_camd_sha256: String,
    pub af_camd_bytes: u64,
    pub safety_toml_sha256: String,
    pub launch_script_sha256: String,
    pub manifest_sha256: String,
    pub fenced_partitions_touched: u32,
    pub flash_files_found: u32,
    pub zero_flash_verified: bool,
}

/// Stages a deterministic, zero-flash Stage A SD-card directory layout under `sd_root`:
/// - `af-hil/af-camd` — static ARMv7 `af-camd` binary copied into Core 3 `/run/af-camd` `tmpfs`
/// - `af-hil/safety.toml` — Ricoh GR IV declarative `SafetyLimits` (`[-160, +400]`, `<= 2500/1500 pps`)
/// - `af-hil/launch_ram.sh` — POSIX `sh` launcher copying into `tmpfs`, attaching stock
///   `usb_f_acm.ko` (`/dev/ttyGS0` on `19c00000.dwc3`), and enforcing zero flash touches
/// - `af-hil/manifest.json` — `Gr4TargetManifest::v121()`
pub fn stage_sd_bundle(
    sd_root: &Path,
    af_camd_binary: &[u8],
    safety_toml: &str,
) -> Result<SdBundleAudit, TetherError> {
    assert_zero_flash_path(sd_root)?;
    if af_camd_binary.is_empty() {
        return Err(TetherError::InvalidArgument(
            "af_camd_binary must be non-empty".to_string(),
        ));
    }
    validate_elf32_arm_binary(af_camd_binary)?;
    let _ = gr_af_hil::SafetyLimits::from_toml_str(safety_toml)?;

    let hil_dir = sd_root.join("af-hil");
    if fs::symlink_metadata(&hil_dir).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(TetherError::SafetyViolation {
            kind: SafetyViolationKind::FlashWriteForbidden,
            detail: format!(
                "SD bundle directory `{}` must not be a symlink",
                hil_dir.display()
            ),
        });
    }
    fs::create_dir_all(&hil_dir)
        .map_err(|e| TetherError::Io(format!("mkdir `{}`: {e}", hil_dir.display())))?;

    let launch_sh = concat!(
        "#!/bin/sh\n",
        "# Zero-flash Stage A RAM launcher for Ricoh GR IV Core 3 Linux (5.15.196 armv7l).\n",
        "# Copies af-camd into volatile /run/af-camd tmpfs, configures stock usb_f_acm.ko\n",
        "# via ConfigFS on 19c00000.dwc3 -> /dev/ttyGS0 in raw 8N1 mode, and never touches\n",
        "# persistent flash. [BENCH-VERIFY] exact active ConfigFS gadget subdir name (g1).\n",
        "set -eu\n",
        "SD_DIR=\"$(CDPATH= cd -- \"$(dirname -- \"$0\")\" && pwd)\"\n",
        "RAM_DIR=\"/run/af-camd\"\n",
        "mkdir -p \"$RAM_DIR\"\n",
        "cp \"$SD_DIR/af-camd\" \"$RAM_DIR/af-camd\"\n",
        "cp \"$SD_DIR/safety.toml\" \"$RAM_DIR/safety.toml\"\n",
        "chmod 0755 \"$RAM_DIR/af-camd\"\n",
        "DEV=\"${AF_CAMD_SERIAL:-/dev/ttyGS0}\"\n",
        "UDC=\"${AF_CAMD_UDC:-19c00000.dwc3}\"\n",
        "GADGET=\"${AF_CAMD_GADGET:-/sys/kernel/config/usb_gadget/g1}\"\n",
        "if [ ! -c \"$DEV\" ] && [ -d \"$GADGET\" ]; then\n",
        "  modprobe usb_f_acm 2>/dev/null || true\n",
        "  CFG_DIR=\"$(ls -d \"$GADGET\"/configs/* 2>/dev/null | head -n 1 || true)\"\n",
        "  if [ -n \"$CFG_DIR\" ]; then\n",
        "    echo \"\" > \"$GADGET/UDC\" 2>/dev/null || true\n",
        "    mkdir -p \"$GADGET/functions/acm.gs0\"\n",
        "    ln -sf \"$GADGET/functions/acm.gs0\" \"$CFG_DIR/acm.gs0\"\n",
        "    echo \"$UDC\" > \"$GADGET/UDC\"\n",
        "  fi\n",
        "fi\n",
        "if [ -c \"$DEV\" ]; then\n",
        "  stty -F \"$DEV\" raw -echo -echoe -echok -icrnl -ixon -ixoff -opost cs8 115200\n",
        "fi\n",
        "exec \"$RAM_DIR/af-camd\" --serial \"$DEV\" --tier tier1\n",
    );
    let manifest_json = serde_json::to_string_pretty(&Gr4TargetManifest::v121())
        .map_err(|e| TetherError::Protocol(format!("serialize manifest: {e}")))?;

    write_checked(&hil_dir.join("af-camd"), af_camd_binary)?;
    write_checked(&hil_dir.join("safety.toml"), safety_toml.as_bytes())?;
    write_checked(&hil_dir.join("launch_ram.sh"), launch_sh.as_bytes())?;
    write_checked(
        &hil_dir.join("manifest.json"),
        format!("{manifest_json}\n").as_bytes(),
    )?;

    audit_sd_bundle(sd_root)
}

/// Audits an SD staging directory to guarantee zero firmware-updater payloads, zero
/// safety-fenced partitions, zero flash utilities, and zero flash device references.
pub fn audit_sd_bundle(sd_root: &Path) -> Result<SdBundleAudit, TetherError> {
    assert_zero_flash_path(sd_root)?;
    let mut stack: Vec<PathBuf> = vec![sd_root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let rd = fs::read_dir(&dir)
            .map_err(|e| TetherError::Io(format!("readdir `{}`: {e}", dir.display())))?;
        for entry in rd {
            let entry = entry.map_err(|e| TetherError::Io(format!("dirent: {e}")))?;
            let path = entry.path();
            let meta = fs::symlink_metadata(&path)
                .map_err(|e| TetherError::Io(format!("lstat `{}`: {e}", path.display())))?;
            if meta.file_type().is_symlink() {
                return Err(TetherError::SafetyViolation {
                    kind: SafetyViolationKind::FlashWriteForbidden,
                    detail: format!(
                        "SD bundle rejects symbolic link `{}` (prevents device escape and cycles)",
                        path.display()
                    ),
                });
            }
            assert_zero_flash_path(&path)?;
            if meta.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|s| s.to_str()) == Some("sh") {
                let text = fs::read_to_string(&path)
                    .map_err(|e| TetherError::Io(format!("read `{}`: {e}", path.display())))?;
                for line in text.lines() {
                    let code = line.split('#').next().unwrap_or("").to_ascii_lowercase();
                    for bad in FORBIDDEN_FLASH_PREFIXES {
                        if code.contains(bad) {
                            return Err(TetherError::SafetyViolation {
                                kind: SafetyViolationKind::FlashWriteForbidden,
                                detail: format!(
                                    "script `{}` references forbidden flash path `{bad}`",
                                    path.display()
                                ),
                            });
                        }
                    }
                    for tool in [
                        "nandwrite",
                        "flashcp",
                        "flash_erase",
                        "fw_setenv",
                        "mtd_debug",
                    ] {
                        if code.contains(tool) {
                            return Err(TetherError::SafetyViolation {
                                kind: SafetyViolationKind::FlashWriteForbidden,
                                detail: format!(
                                    "script `{}` invokes forbidden flash utility `{tool}`",
                                    path.display()
                                ),
                            });
                        }
                    }
                }
            }
        }
    }

    let hil_dir = sd_root.join("af-hil");
    let camd = read_file(&hil_dir.join("af-camd"))?;
    validate_elf32_arm_binary(&camd)?;
    let safety = read_file(&hil_dir.join("safety.toml"))?;
    let safety_str = std::str::from_utf8(&safety)
        .map_err(|e| TetherError::Protocol(format!("safety.toml UTF-8: {e}")))?;
    let _ = gr_af_hil::SafetyLimits::from_toml_str(safety_str)?;
    let launch = read_file(&hil_dir.join("launch_ram.sh"))?;
    let manifest = read_file(&hil_dir.join("manifest.json"))?;

    Ok(SdBundleAudit {
        root_dir: sd_root.display().to_string(),
        af_camd_sha256: sha256_hex(&camd),
        af_camd_bytes: camd.len() as u64,
        safety_toml_sha256: sha256_hex(&safety),
        launch_script_sha256: sha256_hex(&launch),
        manifest_sha256: sha256_hex(&manifest),
        fenced_partitions_touched: 0,
        flash_files_found: 0,
        zero_flash_verified: true,
    })
}

fn write_checked(path: &Path, bytes: &[u8]) -> Result<(), TetherError> {
    assert_zero_flash_path(path)?;
    if fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(TetherError::SafetyViolation {
            kind: SafetyViolationKind::FlashWriteForbidden,
            detail: format!(
                "SD bundle refuses to overwrite pre-existing symlink `{}`",
                path.display()
            ),
        });
    }
    fs::write(path, bytes).map_err(|e| TetherError::Io(format!("write `{}`: {e}", path.display())))
}

fn read_file(path: &Path) -> Result<Vec<u8>, TetherError> {
    fs::read(path).map_err(|e| TetherError::Io(format!("read `{}`: {e}", path.display())))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}
