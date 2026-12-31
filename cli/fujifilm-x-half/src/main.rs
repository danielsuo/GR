//! `fujifilm-x-half` — native command-line installer, verifier, backup/recovery tool, and offline
//! `raw2dng` converter for Fujifilm X half (`FINEPIX X-HF1`) `Ver.2.00` (`docs/fujifilm-x-half.md` §1–§8).
//!
//! No `--force` or `--skip-backup` flag exists on any subcommand.

#![forbid(unsafe_code)]

mod usb_rusb;

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use gr_fw::targets::fujifilm_xhalf::constants::*;
use gr_fw::targets::fujifilm_xhalf::diagnostics::*;
use gr_fw::targets::fujifilm_xhalf::dng::{convert_raw_to_dng, DngOptions, Raw2DngInputs};
use gr_fw::targets::fujifilm_xhalf::error::{DiagnosticErrorCode, X5Error};
use gr_fw::targets::fujifilm_xhalf::firmware::*;
use gr_fw::targets::fujifilm_xhalf::installer::*;
use gr_fw::targets::fujifilm_xhalf::registry::*;
use gr_fw::targets::fujifilm_xhalf::usb::{PollPolicy, UsbCameraMode};
use gr_fw::targets::fujifilm_xhalf::{
    RELEASE_CHANGELOG_MD, RELEASE_CHANGELOG_PATH, RELEASE_CHANGELOG_SUMMARY, RELEASE_DATE,
};
use serde::{Deserialize, Serialize};

use crate::usb_rusb::{platform_permission_hint, scan_cameras, RusbTransport};

#[derive(Debug, Parser)]
#[command(
    name = "fujifilm-x-half",
    version,
    about = "Fujifilm X half (X-HF1) Ver.2.00 native in-camera DNG 1.4.0.0 installer & offline raw2dng converter"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Detect connected X half / iCatch V37 USB devices and optionally emit a non-PII diagnostic snapshot.
    Probe {
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
        /// Include an allowlist-only non-PII DiagnosticsSnapshot and pre-filled GitHub Issue URL (§8.6).
        #[arg(long)]
        diagnostics: bool,
        /// Issue category for `--diagnostics` URL generation.
        #[arg(long, value_enum, default_value_t = CliIssueCategory::BugReport)]
        issue_category: CliIssueCategory,
    },

    /// Match a firmware file against `FirmwareRegistry` (`Supported` -> `v<fuji>-x.5.<rev>`, `UnsupportedVersion`, `NotXHalfFirmware`).
    IdentifyFw {
        /// Path to candidate `FPUPDATE.DAT` (omit when passing `--list-supported`).
        #[arg(required_unless_present = "list_supported")]
        firmware: Option<PathBuf>,
        /// List all supported Fujifilm X half firmware versions and matching `x.5` release tags.
        #[arg(long)]
        list_supported: bool,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Offline self-check of a stock Fujifilm X half Ver.2.00 `FPUPDATE.DAT` (Gate G1, §2).
    VerifyFw {
        /// Path to stock Ver.2.00 `FPUPDATE.DAT` (`165,795,434` bytes).
        firmware: PathBuf,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Tier 0: RAM-only sidecar `.RAW` trial (`raw 1`, `0` NAND writes, §4.1) and Gate G3 `.RAW` verification.
    Trial {
        /// Send `raw 0` to turn RAM-only sidecar `.RAW` off instead of `raw 1`.
        #[arg(long)]
        disable: bool,
        /// Also trigger a still test shot (`mode 0x21` + `snap`) while in `Clbt` mode.
        #[arg(long)]
        capture: bool,
        /// USB control channel: primary `2aad:6500` (`apitest`) or fallback `2aad:6503` (`uvc`).
        #[arg(long, value_enum, default_value_t = CliTransport::Apitest)]
        transport: CliTransport,
        /// Verify a captured Tier-0 `DSCFxxxx.RAW` file (`{iCatCh}` + `raw2dng` round-trip) without USB.
        #[arg(long, value_name = "RAW_FILE")]
        verify_raw: Option<PathBuf>,
        /// Write the verified Gate G3 Tier-0 receipt JSON to this path (used by `x.5 install --tier0`).
        #[arg(long, value_name = "RECEIPT_JSON")]
        receipt_out: Option<PathBuf>,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Tier 1: Mandatory read-only calibration & NAND backup, two-pass manifest, and recovery `firmware.brn` (§4.2).
    Backup {
        /// Mounted SD card root directory (used with `--prepare-only` and `--verify-only`).
        #[arg(long, value_name = "SD_ROOT")]
        sd: Option<PathBuf>,
        /// Stock Ver.2.00 `FPUPDATE.DAT` (required with `--verify-only` to generate recovery `firmware.brn`).
        #[arg(long, value_name = "FPUPDATE_DAT")]
        firmware: Option<PathBuf>,
        /// Host directory where the verified backup bundle, `recovery/firmware.brn`, and `backup-manifest.json` are stored.
        #[arg(long, value_name = "BACKUP_DIR")]
        out: Option<PathBuf>,
        /// Stage `EnableTest.txt` (`"1\n"`) and read-only `X5_BACKUP/dump_mtd.sh` on `--sd` prior to `Clbt` boot.
        #[arg(long, conflicts_with = "verify_only")]
        prepare_only: bool,
        /// Verify a completed `X5_BACKUP/` dump on `--sd`, archive to `--out`, build `firmware.brn`, and seal `backup-manifest.json`.
        #[arg(long, conflicts_with = "prepare_only")]
        verify_only: bool,
        /// Linux `uid=0` bridge used for read-only `/dev/mtd*` snapshot during camera dump.
        #[arg(long, value_enum, default_value_t = CliLinuxBridge::AbilityWifi)]
        linux_bridge: CliLinuxBridge,
        /// Uncached DRAM scratch VA for `rsvfwr` / `write` of `FW1.BIN` (hex or decimal).
        #[arg(long, value_parser = parse_u32_auto, default_value = "0x46000000")]
        scratch_va: u32,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Stage `EnableTest.txt` and a verified, post-`fsync` read-back-checked patched firmware image on SD (§4.3.2, G5/G6).
    Stage {
        /// Mounted SD card root directory.
        #[arg(long, value_name = "SD_ROOT")]
        sd: PathBuf,
        /// Stock Ver.2.00 `FPUPDATE.DAT` (required unless `--sentinel-only`).
        #[arg(long, value_name = "FPUPDATE_DAT")]
        firmware: Option<PathBuf>,
        /// Stage only `EnableTest.txt` (`"1\n"`) and read-only `X5_BACKUP/dump_mtd.sh` (for Tier 0 / Tier 1).
        #[arg(long)]
        sentinel_only: bool,
        /// Built-in DRAM CODE patch profile (`v1` unified default; `p1`/`p2` legacy diagnostic).
        #[arg(long, value_enum, default_value_t = CliPatchProfile::V1)]
        profile: CliPatchProfile,
        /// Apply optional `V0` ASCII sub-version digit bump `'6' -> '7'` at `fw+0x08fe46c0` (`2.00` -> `2.01`).
        #[arg(long)]
        bump_subversion: bool,
        /// Tier-2 staging format: `path2b` (`FPUPDATE.DAT` `.brn`, recommended) or `path2a` (expert-only `X5_DRAM.BIN`, requires `--unsafe-expert-rsvfww`).
        #[arg(long, value_enum, default_value_t = CliInstallMode::Path2b)]
        mode: CliInstallMode,
        /// Explicit opt-in required to unlock deprecated expert-only `--mode path2a` (`rsvfww` direct raw-NAND write; standard installs always use `path2b`).
        #[arg(long, hide = true)]
        unsafe_expert_rsvfww: bool,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Tier 2: Persistent sidecar `.RAW` install gated on all mandatory safety checks `G1`–`G8` (§4.3, §5.2).
    Install {
        /// Path to stock Ver.2.00 `FPUPDATE.DAT` (Gate G1 & G5).
        #[arg(long, value_name = "FPUPDATE_DAT")]
        firmware: PathBuf,
        /// Path to verified camera-bound Tier-1 `backup-manifest.json` (Gates G2 & G4).
        #[arg(long, value_name = "MANIFEST_JSON")]
        backup: PathBuf,
        /// Path to verified Tier-0 receipt JSON (from `x.5 trial --verify-raw`) or a `DSCFxxxx.RAW` file (Gate G3).
        #[arg(long, value_name = "RECEIPT_OR_RAW")]
        tier0: PathBuf,
        /// Mounted SD card root holding the staged image (verified via `fsync` + physical read-back for Gate G6 & G7)
        /// or path to the staged SD image verified immediately before ejecting into the camera.
        #[arg(long, value_name = "SD_ROOT")]
        sd: PathBuf,
        /// Current camera battery percentage shown on the rear LCD (Gate G7 requires `>= 80`).
        #[arg(long, value_name = "PERCENT")]
        battery: u8,
        /// Confirm the camera was freshly cold-booted into `Clbt` mode without opening the FIRMWARE menu (Gate G8).
        #[arg(long)]
        confirm_fresh_boot: bool,
        /// Built-in DRAM CODE patch profile (`v1` unified default; `p1`/`p2` legacy diagnostic).
        #[arg(long, value_enum, default_value_t = CliPatchProfile::V1)]
        profile: CliPatchProfile,
        /// Expect optional `V0` ASCII sub-version digit bump `'6' -> '7'` at `fw+0x08fe46c0`.
        #[arg(long)]
        bump_subversion: bool,
        /// Tier-2 execution path: `path2b` (default volatile RAM stub -> stock `CardUpdate`) or `path2a` (expert-only `rsvfww`, requires `--unsafe-expert-rsvfww`).
        #[arg(long, value_enum, default_value_t = CliInstallMode::Path2b)]
        mode: CliInstallMode,
        /// Explicit opt-in required to unlock deprecated expert-only `--mode path2a` (`rsvfww` direct raw-NAND write; zeroes RSV `fw1.checksum1/2` and lacks `CardUpdate` transactional checksum protection).
        #[arg(long, hide = true)]
        unsafe_expert_rsvfww: bool,
        /// Uncached DRAM scratch VA for Path 2A immediate `rsvfwr` read-back dump.
        #[arg(long, value_parser = parse_u32_auto, default_value = "0x46000000")]
        scratch_va: u32,
        /// Verify a Path 2A `X5_VERIFY.BIN` NAND read-back file (and optionally `--restore-on-mismatch` over USB).
        #[arg(long, value_name = "X5_VERIFY_BIN")]
        verify_path2a: Option<PathBuf>,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Stage exact stock signed Ver.2.00 `FPUPDATE.DAT` for 60 s revert (R1), recovery `firmware.brn` (R2), or `HDR3` restore (§5.4).
    RevertStage {
        /// Mounted SD card root directory (required unless `--restore-hdr3` is run standalone).
        #[arg(long, value_name = "SD_ROOT")]
        sd: Option<PathBuf>,
        /// Stock Ver.2.00 `FPUPDATE.DAT` (`165,795,434` bytes, required when staging onto `--sd`).
        #[arg(long, value_name = "FPUPDATE_DAT")]
        firmware: Option<PathBuf>,
        /// Stage truncated unsigned `165,794,154`-B stock `firmware.brn` (Path R2 ISP recovery) instead of signed `FPUPDATE.DAT`.
        #[arg(long)]
        recovery_brn: bool,
        /// Keep `<sd>/EnableTest.txt` on Path R1 instead of removing it (`firmware.brn` is always removed on R1, and `EnableTest.txt`/`FPUPDATE.DAT` are always cleared on `--recovery-brn`).
        #[arg(long)]
        keep_service_files: bool,
        /// Step 1 of Path R3 (§5.5): SHA-256 verify `<sd>/X5_BACKUP/VFS/**` against `backup-manifest.json` and prepare clean `X5_BACKUP/VFS_VERIFY/` before ejecting the SD card into the camera.
        #[arg(long, value_name = "MANIFEST_JSON")]
        prepare_hdr3: Option<PathBuf>,
        /// Step 2 of Path R3 (§5.5): restore per-camera `HDR3` calibration files over `2aad:6500` (`LONG_IO`) and read back into `D:\X5_BACKUP\VFS_VERIFY\` (requires prior `--prepare-hdr3` or `--sd`).
        #[arg(long, value_name = "MANIFEST_JSON")]
        restore_hdr3: Option<PathBuf>,
        /// Step 3 of Path R3 (§5.5): SHA-256 verify post-copy `<sd>/X5_BACKUP/VFS_VERIFY/**` read-back files against `backup-manifest.json` after re-inserting the SD card.
        #[arg(long, value_name = "MANIFEST_JSON")]
        verify_hdr3_readback: Option<PathBuf>,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Offline `.RAW` -> Adobe DNG 1.4 converter (`DSCFxxxx.RAW` + optional `.DAK`/`.JPG`/`LSCIQ.BIN`/`LENIQ.BIN`, §6).
    Raw2dng {
        /// One or more `DSCFxxxx.RAW` files or directories containing `.RAW` files (never modified or deleted).
        #[arg(required = true, value_name = "INPUT")]
        inputs: Vec<PathBuf>,
        /// Per-camera `LSCIQ.BIN` (from Tier-1 backup) for 4-phase DNG `OpcodeList2` `GainMap` lens-shading metadata.
        #[arg(long, value_name = "LSCIQ_BIN")]
        lsc: Option<PathBuf>,
        /// Optional stock `FPUPDATE.DAT` to extract resident `BOOTLIQ:LSCIQ1.BIN` when `--lsc` is omitted.
        #[arg(long, value_name = "FPUPDATE_DAT")]
        firmware: Option<PathBuf>,
        /// Optional `LENIQ.BIN` (from Tier-1 backup) for `OpcodeList3` `WarpRectilinear` / fallback LSC metadata.
        #[arg(long, value_name = "LENIQ_BIN")]
        leniq: Option<PathBuf>,
        /// Explicit paired `DSCFxxxx.JPG` for EXIF/GPS/MakerNote copy (single-file mode; auto-discovered if omitted).
        #[arg(long, value_name = "JPEG_FILE")]
        jpg: Option<PathBuf>,
        /// Explicit paired `DSCFxxxx.DAK` dark frame (single-file mode; auto-discovered unless `--no-dak`).
        #[arg(long, value_name = "DAK_FILE", conflicts_with = "no_dak")]
        dak: Option<PathBuf>,
        /// Disable automatic `.DAK` dark-frame subtraction even when `<stem>.DAK` exists.
        #[arg(long)]
        no_dak: bool,
        /// Output `.DNG` file (single input) or output directory (defaults to `<input_dir>/<stem>.DNG`).
        #[arg(long, value_name = "OUT")]
        out: Option<PathBuf>,
        /// EXIF `Orientation` override (`1..=8`) or `auto` (JPEG EXIF -> 3:4 portrait default `1`).
        #[arg(long, default_value = "auto")]
        orientation: String,
        /// Override `BlackLevel` (single `u16` or four comma-separated per-phase `u16` values, e.g. `256` or `256,256,256,256`).
        #[arg(long)]
        black_level: Option<String>,
        /// Override `WhiteLevel` (single `u16`, e.g. `4095`).
        #[arg(long)]
        white_level: Option<u16>,
        /// Also embed opt-in `OpcodeList3` `WarpRectilinear` distortion metadata when `--leniq` is supplied.
        #[arg(long)]
        warp: bool,
        /// Preserve source `.RAW` modification timestamp on the emitted `.DNG`.
        #[arg(long)]
        keep_mtime: bool,
        /// Allow overwriting an existing `.DNG` file (source `.RAW` files are never overwritten).
        #[arg(long)]
        overwrite: bool,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Print the stored versioned changelog (`changelogs/fujifilm-x-half.md`).
    Changelog {
        /// Print only the concise release summary.
        #[arg(long)]
        summary: bool,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliTransport {
    Apitest,
    Uvc,
}

impl From<CliTransport> for ControlTransportKind {
    fn from(v: CliTransport) -> Self {
        match v {
            CliTransport::Apitest => Self::ApiTest,
            CliTransport::Uvc => Self::Uvc,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliLinuxBridge {
    AbilityWifi,
    SystemIpcd,
}

impl From<CliLinuxBridge> for LinuxRootBridge {
    fn from(v: CliLinuxBridge) -> Self {
        match v {
            CliLinuxBridge::AbilityWifi => Self::AbilityWifi,
            CliLinuxBridge::SystemIpcd => Self::SystemIpcd,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliPatchProfile {
    V1,
    P1,
    P2,
}

impl CliPatchProfile {
    fn into_profile(self, bump_subversion: bool) -> PatchProfile {
        match self {
            Self::V1 => PatchProfile::v1().with_version_bump(bump_subversion),
            Self::P1 => PatchProfile::p1().with_version_bump(bump_subversion),
            Self::P2 => PatchProfile::p2().with_version_bump(bump_subversion),
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliInstallMode {
    Path2b,
    Path2a,
}

impl From<CliInstallMode> for InstallMode {
    fn from(v: CliInstallMode) -> Self {
        match v {
            CliInstallMode::Path2b => Self::Path2b,
            CliInstallMode::Path2a => Self::Path2a,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliIssueCategory {
    BugReport,
    WindowsSupport,
    FirmwareSupport,
    Feedback,
}

impl From<CliIssueCategory> for IssueCategory {
    fn from(v: CliIssueCategory) -> Self {
        match v {
            CliIssueCategory::BugReport => Self::BugReport,
            CliIssueCategory::WindowsSupport => Self::WindowsSupport,
            CliIssueCategory::FirmwareSupport => Self::FirmwareSupport,
            CliIssueCategory::Feedback => Self::GeneralFeedback,
        }
    }
}

fn parse_u32_auto(s: &str) -> std::result::Result<u32, String> {
    let trimmed = s.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u32::from_str_radix(hex, 16).map_err(|e| format!("invalid hex u32 {s:?}: {e}"))
    } else {
        trimmed
            .parse::<u32>()
            .map_err(|e| format!("invalid u32 {s:?}: {e}"))
    }
}

fn main() {
    let cli = Cli::parse();
    if let Err(err) = run(cli) {
        eprintln!("error: {err:#}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Commands::Probe {
            json,
            diagnostics,
            issue_category,
        } => cmd_probe(json, diagnostics, issue_category.into()),
        Commands::IdentifyFw {
            firmware,
            list_supported,
            json,
        } => cmd_identify_fw(firmware.as_deref(), list_supported, json),
        Commands::VerifyFw { firmware, json } => cmd_verify_fw(&firmware, json),
        Commands::Trial {
            disable,
            capture,
            transport,
            verify_raw,
            receipt_out,
            json,
        } => cmd_trial(
            !disable,
            capture,
            transport.into(),
            verify_raw.as_deref(),
            receipt_out.as_deref(),
            json,
        ),
        Commands::Backup {
            sd,
            firmware,
            out,
            prepare_only,
            verify_only,
            linux_bridge,
            scratch_va,
            json,
        } => cmd_backup(BackupArgs {
            sd,
            firmware,
            out,
            prepare_only,
            verify_only,
            linux_bridge: linux_bridge.into(),
            scratch_va,
            json,
        }),
        Commands::Stage {
            sd,
            firmware,
            sentinel_only,
            profile,
            bump_subversion,
            mode,
            unsafe_expert_rsvfww,
            json,
        } => cmd_stage(
            &sd,
            firmware.as_deref(),
            sentinel_only,
            &profile.into_profile(bump_subversion),
            mode.into(),
            unsafe_expert_rsvfww,
            json,
        ),
        Commands::Install {
            firmware,
            backup,
            tier0,
            sd,
            battery,
            confirm_fresh_boot,
            profile,
            bump_subversion,
            mode,
            unsafe_expert_rsvfww,
            scratch_va,
            verify_path2a,
            json,
        } => cmd_install(InstallArgs {
            firmware,
            backup,
            tier0,
            sd,
            battery,
            confirm_fresh_boot,
            profile: profile.into_profile(bump_subversion),
            mode: mode.into(),
            unsafe_expert_rsvfww,
            scratch_va,
            verify_path2a,
            json,
        }),
        Commands::RevertStage {
            sd,
            firmware,
            recovery_brn,
            keep_service_files,
            prepare_hdr3,
            restore_hdr3,
            verify_hdr3_readback,
            json,
        } => cmd_revert_stage(RevertStageArgs {
            sd,
            firmware,
            recovery_brn,
            remove_sentinel: !keep_service_files,
            prepare_hdr3,
            restore_hdr3,
            verify_hdr3_readback,
            json,
        }),
        Commands::Raw2dng {
            inputs,
            lsc,
            firmware,
            leniq,
            jpg,
            dak,
            no_dak,
            out,
            orientation,
            black_level,
            white_level,
            warp,
            keep_mtime,
            overwrite,
            json,
        } => cmd_raw2dng(Raw2DngArgs {
            inputs,
            lsc,
            firmware,
            leniq,
            jpg,
            dak,
            no_dak,
            out,
            orientation,
            black_level,
            white_level,
            warp,
            keep_mtime,
            overwrite,
            json,
        }),
        Commands::Changelog { summary, json } => cmd_changelog(summary, json),
    }
}

// ---------------------------------------------------------------------------
// Subcommand implementations
// ---------------------------------------------------------------------------

fn cmd_changelog(summary: bool, json: bool) -> Result<()> {
    #[derive(Serialize)]
    struct ChangelogCliOutput {
        release_version: &'static str,
        release_date: &'static str,
        path: &'static str,
        sha256: String,
        summary: &'static str,
        markdown: Option<&'static str>,
    }

    if json {
        let out = ChangelogCliOutput {
            release_version: X5_RELEASE_TAG_V200,
            release_date: RELEASE_DATE,
            path: RELEASE_CHANGELOG_PATH,
            sha256: hex_encode_32(&sha256_bytes(RELEASE_CHANGELOG_MD.as_bytes())),
            summary: RELEASE_CHANGELOG_SUMMARY,
            markdown: (!summary).then_some(RELEASE_CHANGELOG_MD),
        };
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else if summary {
        println!("{RELEASE_CHANGELOG_SUMMARY}");
    } else {
        print!("{RELEASE_CHANGELOG_MD}");
    }
    Ok(())
}

fn cmd_probe(json: bool, with_diag: bool, category: IssueCategory) -> Result<()> {
    #[derive(Serialize)]
    struct ProbeDeviceJson {
        bus: u8,
        address: u8,
        vid_pid: String,
        mode: UsbCameraMode,
        label: &'static str,
        interfaces: Vec<(u8, u8)>,
    }
    #[derive(Serialize)]
    struct ProbeOutput {
        devices: Vec<ProbeDeviceJson>,
        #[serde(skip_serializing_if = "Option::is_none")]
        diagnostics: Option<DiagnosticsSnapshot>,
        #[serde(skip_serializing_if = "Option::is_none")]
        github_issue_url: Option<String>,
    }

    let (cams, scan_err) = match scan_cameras() {
        Ok(list) => (list, None),
        Err(e) if with_diag => (Vec::new(), Some(e.to_string())),
        Err(e) => return Err(e),
    };
    let last_err = if scan_err.is_some() {
        DiagnosticErrorCode::EUsbIo
    } else {
        DiagnosticErrorCode::None
    };
    let snap = if with_diag {
        Some(cli_diagnostics_snapshot(
            ActiveView::WizardStep1,
            SelectedMode::None,
            FirmwareDiagStatus::NotLoaded,
            LastGate::None,
            last_err,
            false,
        ))
    } else {
        None
    };
    let issue_url = match snap.as_ref() {
        Some(s) => Some(build_github_issue_url(category, Some(s))?),
        None => None,
    };

    let devices: Vec<ProbeDeviceJson> = cams
        .iter()
        .map(|c| ProbeDeviceJson {
            bus: c.bus,
            address: c.address,
            vid_pid: format!("{:04x}:{:04x}", c.info.vendor_id, c.info.product_id),
            mode: c.info.mode,
            label: c.mode_label(),
            interfaces: c.interfaces.clone(),
        })
        .collect();

    if json {
        let out = ProbeOutput {
            devices,
            diagnostics: snap,
            github_issue_url: issue_url,
        };
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    if devices.is_empty() {
        println!("No Fujifilm X half service-mode USB device (2aad:6500 / 2aad:6503) detected.");
        let hint = platform_permission_hint();
        if !hint.is_empty() {
            println!("{}", hint.trim_start());
        }
    } else {
        for d in &devices {
            println!(
                "bus {:03} addr {:03}  {}  {}",
                d.bus, d.address, d.vid_pid, d.label
            );
        }
    }
    if let (Some(s), Some(url)) = (snap, issue_url) {
        println!("\nDiagnostics snapshot (non-PII):\n{}", s.to_json_pretty()?);
        println!("\nPre-filled GitHub Issue URL:\n{url}");
    }
    Ok(())
}

fn cmd_identify_fw(firmware_path: Option<&Path>, list_supported: bool, json: bool) -> Result<()> {
    let registry = FirmwareRegistry::builtin();
    if list_supported && firmware_path.is_none() {
        if json {
            println!("{}", serde_json::to_string_pretty(registry.entries())?);
        } else {
            println!("Supported Fujifilm X half ({TARGET_CAMERA_MODEL}) firmware releases:");
            for e in registry.entries() {
                let profiles: Vec<&str> = e.supported_profiles.iter().map(|p| p.as_str()).collect();
                println!(
                    "  fuji {} (Ver.{}, internal {}) -> {}  profiles=[{}]  size={} B  sha256={}",
                    e.fuji_version,
                    e.fuji_display_version,
                    e.fuji_internal_version,
                    e.x5_release_tag,
                    profiles.join(","),
                    e.size_bytes,
                    e.stock_sha256
                );
            }
        }
        return Ok(());
    }

    let path = firmware_path.ok_or_else(|| anyhow!("missing firmware path"))?;
    let file = File::open(path)
        .with_context(|| format!("failed to open firmware image {}", path.display()))?;
    let fw_match = registry.identify_reader(BufReader::new(file))?;
    let support_url = if let Some(report) = FirmwareSupportReport::from_match(&fw_match) {
        let snap = cli_diagnostics_snapshot(
            ActiveView::WizardStep1,
            SelectedMode::None,
            FirmwareDiagStatus::from_firmware_match(&fw_match),
            LastGate::Evaluated {
                gate: GateId::G1,
                outcome: GateOutcome::Fail,
            },
            DiagnosticErrorCode::EFwUnsupportedVersion,
            false,
        );
        Some(build_firmware_support_issue_url(&report, Some(&snap))?)
    } else {
        None
    };

    #[derive(Serialize)]
    struct IdentifyFwJson {
        result: FirmwareMatch,
        #[serde(skip_serializing_if = "Option::is_none")]
        firmware_support_issue_url: Option<String>,
    }

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&IdentifyFwJson {
                result: fw_match,
                firmware_support_issue_url: support_url,
            })?
        );
        return Ok(());
    }

    match &fw_match {
        FirmwareMatch::Supported(entry) => {
            let profiles: Vec<&str> = entry
                .supported_profiles
                .iter()
                .map(|p| p.as_str())
                .collect();
            println!(
                "SUPPORTED: Fujifilm X half ({TARGET_CAMERA_MODEL}) firmware {} (Ver.{}, internal {})",
                entry.fuji_version, entry.fuji_display_version, entry.fuji_internal_version
            );
            println!("  x.5 release tag:    {}", entry.x5_release_tag);
            println!("  supported profiles: {}", profiles.join(", "));
            println!("  stock SHA-256:      {}", entry.stock_sha256);
            println!("  size:               {} bytes", entry.size_bytes);
        }
        FirmwareMatch::UnsupportedVersion {
            detected_version,
            detected_internal_version,
            sha256,
            size_bytes,
        } => {
            println!(
                "UNSUPPORTED VERSION: Fujifilm X half ({TARGET_CAMERA_MODEL}) firmware {} (internal {})",
                detected_version.as_deref().unwrap_or("unknown"),
                detected_internal_version.as_deref().unwrap_or("unknown"),
            );
            println!("  SHA-256: {sha256}");
            println!("  size:    {size_bytes} bytes");
            if let Some(url) = support_url {
                println!("  request support (0 firmware bytes uploaded):\n    {url}");
            }
        }
        FirmwareMatch::NotXHalfFirmware { reason } => {
            println!("NOT X HALF FIRMWARE: {reason}");
        }
    }
    Ok(())
}

fn cmd_verify_fw(firmware_path: &Path, json: bool) -> Result<()> {
    #[derive(Serialize)]
    struct VerifyFwJson {
        #[serde(skip_serializing_if = "Option::is_none")]
        registry_entry: Option<FirmwareSupportEntry>,
        report: FirmwareVerificationReport,
        patch_v1_checksum_hex: String,
        patch_v1_v0_checksum_hex: String,
        patch_p1_checksum_hex: String,
        patch_p1_v0_checksum_hex: String,
        patch_p2_checksum_hex: String,
        patch_p2_v0_checksum_hex: String,
    }

    let (witness, report) = stream_verify_stock_fw(firmware_path)?;
    witness.check()?;
    let registry_entry = FirmwareRegistry::builtin()
        .lookup_sha256(&report.fpupdate_sha256)
        .cloned();

    let v1_ck = PatchProfile::v1().expected_brn_checksum()?;
    let v1_v0_ck = PatchProfile::v1()
        .with_version_bump(true)
        .expected_brn_checksum()?;
    let p1_ck = PatchProfile::p1().expected_brn_checksum()?;
    let p1_v0_ck = PatchProfile::p1()
        .with_version_bump(true)
        .expected_brn_checksum()?;
    let p2_ck = PatchProfile::p2().expected_brn_checksum()?;
    let p2_v0_ck = PatchProfile::p2()
        .with_version_bump(true)
        .expected_brn_checksum()?;

    if json {
        let out = VerifyFwJson {
            registry_entry,
            report,
            patch_v1_checksum_hex: format!("0x{v1_ck:08x}"),
            patch_v1_v0_checksum_hex: format!("0x{v1_v0_ck:08x}"),
            patch_p1_checksum_hex: format!("0x{p1_ck:08x}"),
            patch_p1_v0_checksum_hex: format!("0x{p1_v0_ck:08x}"),
            patch_p2_checksum_hex: format!("0x{p2_ck:08x}"),
            patch_p2_v0_checksum_hex: format!("0x{p2_v0_ck:08x}"),
        };
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        println!(
            "OK: Fujifilm X half ({TARGET_CAMERA_MODEL}) stock firmware {TARGET_FIRMWARE_VERSION}"
        );
        if let Some(entry) = &registry_entry {
            println!(
                "  x.5 release tag: {} (fuji {}, internal {})",
                entry.x5_release_tag, entry.fuji_version, entry.fuji_internal_version
            );
        }
        println!(
            "  size:            {} bytes (0x{:08x})",
            report.fpupdate_size, report.fpupdate_size
        );
        println!("  FPUPDATE SHA256: {}", report.fpupdate_sha256);
        println!(
            "  BURN .brn SHA:   {} ({} B)",
            report.brn_sha256, report.brn_size
        );
        println!("  Stage-1 ISP SHA: {} ({ISP_SIZE} B)", report.isp_sha256);
        println!("  zImage SHA:      {}", report.zimage_sha256);
        println!("  SquashFS SHA:    {}", report.squashfs_sha256);
        println!(
            "  DRAM CODE SHA:   {} ({DRAM_CODE_SIZE} B)",
            report.dram_code_sha256
        );
        println!("  LSCIQ tmpl SHA:  {}", report.template_lsciq_sha256);
        println!("  LENIQ tmpl SHA:  {}", report.template_leniq_sha256);
        println!(
            "  fw+0x1fc:        0x{:08x} (sum_u32 == 0x{:08x})",
            report.brn_checksum, report.brn_sum_u32
        );
        println!(
            "  HDR3 table:      {} entries (COLD.BIN COLDDATA @ +0x{:x})",
            report.hdr3_paths.len(),
            report.cold_bin_colddata_offset
        );
        println!(
            "  Unified V1:      17 DRAM CODE hunks -> ck 0x{v1_ck:08x} (with V0: 0x{v1_v0_ck:08x})"
        );
        println!(
            "  Patch P1 site:   0x{:08x} @ VA 0x{PATCH_P1_VA:08x} -> ck 0x{p1_ck:08x} (with V0: 0x{p1_v0_ck:08x})",
            report.patch_p1_stock_word
        );
        println!(
            "  Patch P2 site:   0x{:08x} @ VA 0x{PATCH_P2_VA:08x} -> ck 0x{p2_ck:08x} (with V0: 0x{p2_v0_ck:08x})",
            report.patch_p2_stock_word
        );
        println!(
            "  VerifyOtaFw:     [0x{:08x}, 0x{:08x}] @ VA 0x{VERIFY_OTA_FW_VA:08x}",
            report.verify_ota_fw_words[0], report.verify_ota_fw_words[1]
        );
    }
    Ok(())
}

fn cmd_trial(
    enable: bool,
    capture: bool,
    transport_kind: ControlTransportKind,
    verify_raw: Option<&Path>,
    receipt_out: Option<&Path>,
    json: bool,
) -> Result<()> {
    if let Some(raw_path) = verify_raw {
        let raw_bytes = fs::read(raw_path)
            .with_context(|| format!("failed to read Tier-0 RAW {}", raw_path.display()))?;
        let receipt = verify_tier0_raw_capture(&raw_bytes)?;
        let encoded = serde_json::to_string_pretty(&receipt)?;
        if let Some(out_path) = receipt_out {
            atomic_write_bytes(out_path, encoded.as_bytes())?;
        }
        if json {
            println!("{encoded}");
        } else {
            println!(
                "OK: Gate G3 verified Tier-0 RAW ({}x{} active in {}x{}, CFA={}, {} B, sha256={})",
                receipt.active_w,
                receipt.active_h,
                receipt.even_w,
                receipt.buf_h,
                receipt.cfa.as_str(),
                receipt.raw_size,
                receipt.raw_sha256
            );
            if let Some(out_path) = receipt_out {
                println!("  receipt written: {}", out_path.display());
            }
        }
        return Ok(());
    }

    let cfg = Tier0Config {
        enable,
        trigger_capture: capture,
        transport: transport_kind,
        poll_policy: PollPolicy::DEFAULT,
    };
    let mut usb = match transport_kind {
        ControlTransportKind::ApiTest => RusbTransport::open_apitest()?,
        ControlTransportKind::Uvc => RusbTransport::open_uvc()?,
    };
    let receipt = execute_tier0_trial(&mut usb, &cfg)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&receipt)?);
    } else {
        println!(
            "OK: Tier-0 RAM-only sidecar .RAW {} (0 NAND writes; commands={:?})",
            if receipt.enabled {
                "ENABLED"
            } else {
                "DISABLED"
            },
            receipt.commands_sent
        );
        if receipt.enabled {
            println!(
                "  Unplug USB-C without power-cycling to shoot JPEG + DSCFxxxx.RAW; power OFF resets to stock."
            );
        }
    }
    Ok(())
}

struct BackupArgs {
    sd: Option<PathBuf>,
    firmware: Option<PathBuf>,
    out: Option<PathBuf>,
    prepare_only: bool,
    verify_only: bool,
    linux_bridge: LinuxRootBridge,
    scratch_va: u32,
    json: bool,
}

fn cmd_backup(args: BackupArgs) -> Result<()> {
    let BackupArgs {
        sd,
        firmware,
        out,
        prepare_only,
        verify_only,
        linux_bridge,
        scratch_va,
        json,
    } = args;
    let (sd, firmware, out) = (sd.as_deref(), firmware.as_deref(), out.as_deref());
    if prepare_only {
        let sd_root =
            sd.ok_or_else(|| anyhow!("--sd <SD_ROOT> is required with --prepare-only"))?;
        prepare_sd_for_backup(sd_root)?;
        if json {
            println!(
                "{}",
                serde_json::json!({
                    "prepared": true,
                    "sentinel": sd_root.join(ENABLE_TEST_FILENAME),
                    "mtd_script": sd_root.join("X5_BACKUP/dump_mtd.sh"),
                })
            );
        } else {
            println!(
                "OK: Prepared SD root {} with verified {} ('1\\n') and read-only X5_BACKUP/dump_mtd.sh.",
                sd_root.display(),
                ENABLE_TEST_FILENAME
            );
            println!(
                "  Next: insert SD into camera, set STILL/MOVIE = MOVIE and FLASH = ON, hold [PLAY] while powering on into Clbt (BootKey 0x00300002), connect USB-C, and run `x.5 backup`."
            );
        }
        return Ok(());
    }

    if verify_only {
        let sd_root = sd.ok_or_else(|| anyhow!("--sd <SD_ROOT> is required with --verify-only"))?;
        let fw_path = firmware
            .ok_or_else(|| anyhow!("--firmware <FPUPDATE.DAT> is required with --verify-only"))?;
        let out_dir =
            out.ok_or_else(|| anyhow!("--out <BACKUP_DIR> is required with --verify-only"))?;
        let manifest = verify_and_archive_backup(sd_root, fw_path, out_dir)?;
        let manifest_path = out_dir.join("backup-manifest.json");
        if json {
            println!("{}", manifest.to_json_pretty()?);
        } else {
            println!(
                "OK: Tier-1 backup verified & sealed (Gate G2 + G4 PASS, camera_fingerprint={})",
                manifest.short_fingerprint()
            );
            println!("  manifest:        {}", manifest_path.display());
            println!(
                "  recovery .brn:   {} ({} B, sha256={})",
                out_dir
                    .join("recovery")
                    .join(RECOVERY_BRN_FILENAME)
                    .display(),
                manifest.recovery_brn.size,
                manifest.recovery_brn.sha256
            );
            let inv = manifest.hdr3_inventory();
            println!(
                "  HDR3 archived:   {} (dual-read SHA-256 verified: {}/{} present), LSCIQ tables={}, MTD partitions={}",
                inv.summary_line(),
                inv.dual_read_verified_count,
                inv.present_count,
                manifest.lsciq.table_count,
                manifest.mtd_partitions.len()
            );
        }
        return Ok(());
    }

    // Live read-only on-camera Tier-1 dump over 2aad:6500.
    let cfg = Tier1DumpConfig {
        fw1_scratch_va: scratch_va,
        linux_bridge,
        fast_poll: PollPolicy::DEFAULT,
        long_poll: PollPolicy::LONG_IO,
    };
    let mut usb = RusbTransport::open_apitest()?;
    let receipt = execute_tier1_camera_dump(&mut usb, &cfg)?;
    if json {
        println!(
            "{}",
            serde_json::json!({
                "pass1_vfs_copies": receipt.pass1_vfs_copies,
                "pass2_vfs_copies": receipt.pass2_vfs_copies,
                "fw1_dumped_to": receipt.fw1_dumped_to,
                "mtd_script_invoked": receipt.mtd_script_invoked,
                "total_commands_acked": receipt.total_commands_acked,
                "nand_bytes_written": receipt.nand_bytes_written,
            })
        );
    } else {
        println!(
            "OK: Tier-1 read-only camera dump complete ({} commands acked, 0 NAND writes).",
            receipt.total_commands_acked
        );
        println!(
            "  Next: wait 30 s for MTD sync, power camera OFF, mount SD on computer, and run:\n  \
             x.5 backup --verify-only --sd <SD_ROOT> --firmware <FPUPDATE.DAT> --out <BACKUP_DIR>"
        );
    }
    Ok(())
}

fn ensure_path2a_expert_opt_in(mode: InstallMode, unsafe_expert_rsvfww: bool) -> Result<()> {
    if mode == InstallMode::Path2a && !unsafe_expert_rsvfww {
        bail!(
            "--mode path2a issues a direct non-transactional `rsvfww` raw-NAND write (which zeroes \
             NAND RSV `fw1.checksum1/2`) and is deprecated for all standard installs; use the \
             default `--mode path2b` (stock transactional CardUpdate), or pass \
             `--unsafe-expert-rsvfww` if you are deliberately testing the expert-only path"
        );
    }
    Ok(())
}

fn cmd_stage(
    sd_root: &Path,
    firmware: Option<&Path>,
    sentinel_only: bool,
    profile: &PatchProfile,
    mode: InstallMode,
    unsafe_expert_rsvfww: bool,
    json: bool,
) -> Result<()> {
    if !sentinel_only {
        ensure_path2a_expert_opt_in(mode, unsafe_expert_rsvfww)?;
    }
    ensure_dir_exists(sd_root, "SD card root")?;
    ensure_no_stale_recovery_brn(sd_root)?;
    let sentinel_path = write_and_verify_sentinel(sd_root)?;
    if sentinel_only {
        prepare_sd_for_backup(sd_root)?;
        if json {
            println!(
                "{}",
                serde_json::json!({
                    "sentinel": sentinel_path,
                    "sentinel_only": true,
                })
            );
        } else {
            println!(
                "OK: Staged verified {} ('1\\n') and read-only X5_BACKUP/dump_mtd.sh on {}.",
                ENABLE_TEST_FILENAME,
                sd_root.display()
            );
        }
        return Ok(());
    }

    let fw_path = firmware
        .ok_or_else(|| anyhow!("--firmware <FPUPDATE.DAT> is required unless --sentinel-only"))?;
    let _ = profile.validate()?;

    match mode {
        InstallMode::Path2b => {
            let target = sd_root.join(FPUPDATE_FILENAME);
            let (build, readback) = stage_patched_brn_verified(fw_path, &target, profile)?;
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "mode": "path2b",
                        "profile": build.profile_id,
                        "bump_subversion": build.bump_subversion,
                        "sentinel": sentinel_path,
                        "staged_path": target,
                        "size": readback.size,
                        "sha256": hex_encode_32(&readback.sha256),
                        "dram_sha256": hex_encode_32(&build.output_dram_sha256),
                        "isp_sha256": hex_encode_32(&readback.isp_sha256),
                        "brn_checksum_hex": format!("0x{:08x}", readback.brn_checksum),
                        "sum_u32": readback.sum_u32,
                        "modified_fw_offsets": build.modified_fw_offsets,
                    })
                );
            } else {
                println!(
                    "OK: Staged & read-back verified {} ({} B, profile={}, V0={})",
                    target.display(),
                    readback.size,
                    build.profile_id,
                    build.bump_subversion
                );
                println!("  sentinel:        {} ('1\\n')", sentinel_path.display());
                println!("  read-back SHA:   {}", hex_encode_32(&readback.sha256));
                println!(
                    "  Stage-1 ISP SHA: {} (untouched I1)",
                    hex_encode_32(&readback.isp_sha256)
                );
                println!(
                    "  fw+0x1fc:        0x{:08x} (sum_u32 == 0x{:08x}, I3)",
                    readback.brn_checksum, readback.sum_u32
                );
            }
        }
        InstallMode::Path2a => {
            let target = sd_root.join("X5_DRAM.BIN");
            let build = stage_patched_dram_verified(fw_path, &target, profile)?;
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "mode": "path2a",
                        "profile": build.profile_id,
                        "bump_subversion": build.bump_subversion,
                        "sentinel": sentinel_path,
                        "staged_path": target,
                        "size": build.output_size,
                        "sha256": hex_encode_32(&build.output_dram_sha256),
                        "modified_dram_offsets": build.modified_dram_offsets,
                    })
                );
            } else {
                println!(
                    "OK: Staged & read-back verified {} ({} B, profile={}, V0={})",
                    target.display(),
                    build.output_size,
                    build.profile_id,
                    build.bump_subversion
                );
                println!(
                    "  read-back SHA:   {}",
                    hex_encode_32(&build.output_dram_sha256)
                );
            }
        }
    }
    Ok(())
}

struct InstallArgs {
    firmware: PathBuf,
    backup: PathBuf,
    tier0: PathBuf,
    sd: PathBuf,
    battery: u8,
    confirm_fresh_boot: bool,
    profile: PatchProfile,
    mode: InstallMode,
    unsafe_expert_rsvfww: bool,
    scratch_va: u32,
    verify_path2a: Option<PathBuf>,
    json: bool,
}

fn cmd_install(args: InstallArgs) -> Result<()> {
    let InstallArgs {
        ref firmware,
        ref backup,
        ref tier0,
        ref sd,
        battery,
        confirm_fresh_boot,
        ref profile,
        mode,
        unsafe_expert_rsvfww,
        scratch_va,
        ref verify_path2a,
        json,
    } = args;
    ensure_path2a_expert_opt_in(mode, unsafe_expert_rsvfww)?;
    let (firmware_path, backup_manifest_path, tier0_path, sd_root, verify_path2a) = (
        firmware.as_path(),
        backup.as_path(),
        tier0.as_path(),
        sd.as_path(),
        verify_path2a.as_deref(),
    );
    // G1: Verify stock Ver.2.00 `FPUPDATE.DAT`.
    let (stock_witness, _) = stream_verify_stock_fw(firmware_path)?;

    // G2 & G4: Load & verify camera-bound Tier-1 `backup-manifest.json` + on-disk `recovery/firmware.brn`.
    let manifest_json = fs::read_to_string(backup_manifest_path).with_context(|| {
        format!(
            "failed to read Tier-1 backup manifest {}",
            backup_manifest_path.display()
        )
    })?;
    let manifest = BackupManifest::from_json_verified(&manifest_json)?;
    if let Some(backup_dir) = backup_manifest_path.parent() {
        let rec_path = backup_dir.join("recovery").join(RECOVERY_BRN_FILENAME);
        let rec_file = File::open(&rec_path).map_err(|e| {
            X5Error::BackupRecoveryMissing(format!(
                "missing recovery/firmware.brn alongside manifest ({}): {e}",
                rec_path.display()
            ))
        })?;
        verify_exact_readback(BufReader::new(rec_file), BRN_SIZE, &SHA256_STOCK_BRN)?;
    }

    // G3: Load Tier-0 receipt JSON or validate a direct `DSCFxxxx.RAW` capture.
    let tier0_receipt = load_or_verify_tier0_receipt(tier0_path)?;

    // G5 & G6: Recompute deterministic patched build into a sink (streaming, < 1 MiB RAM) and
    // physically read back the staged SD file + verify SD sentinel `EnableTest.txt` >= 1 byte.
    ensure_dir_exists(sd_root, "SD card root")?;
    ensure_no_stale_recovery_brn(sd_root)?;
    let sentinel_bytes = fs::read(sd_root.join(ENABLE_TEST_FILENAME)).map_err(|e| {
        X5Error::SdSentinelInvalid(format!(
            "missing {} on {}: {e}",
            ENABLE_TEST_FILENAME,
            sd_root.display()
        ))
    })?;
    validate_enable_test_sentinel(&sentinel_bytes)?;

    let staged = match mode {
        InstallMode::Path2b => {
            let build = build_patched_brn_streaming(
                BufReader::new(File::open(firmware_path)?),
                std::io::sink(),
                profile,
            )?;
            let staged_path = sd_root.join(FPUPDATE_FILENAME);
            let sd_file = File::open(&staged_path).map_err(|e| {
                X5Error::SdReadbackMismatch(format!(
                    "missing staged {} (run `x.5 stage` first): {e}",
                    staged_path.display()
                ))
            })?;
            let sd_readback =
                verify_brn_readback(BufReader::new(sd_file), &build.output_brn_sha256)?;
            StagedInstallArtifact::Path2b { build, sd_readback }
        }
        InstallMode::Path2a => {
            let build = build_patched_dram_streaming(
                BufReader::new(File::open(firmware_path)?),
                std::io::sink(),
                profile,
            )?;
            let staged_path = sd_root.join("X5_DRAM.BIN");
            let sd_file = File::open(&staged_path).map_err(|e| {
                X5Error::SdReadbackMismatch(format!(
                    "missing staged {} (run `x.5 stage --mode path2a` first): {e}",
                    staged_path.display()
                ))
            })?;
            let (sd_readback_size, sd_readback_sha256) = hash_reader(BufReader::new(sd_file))?;
            StagedInstallArtifact::Path2a {
                build,
                sd_readback_size,
                sd_readback_sha256,
            }
        }
    };

    // G7: Free space remaining on SD volume beyond the staged file.
    let sd_free_headroom_bytes = query_available_space_bytes(sd_root)?;

    let preflight = PreflightInput {
        stock_fw: &stock_witness,
        backup_manifest: &manifest,
        tier0_receipt: Some(&tier0_receipt),
        profile,
        staged: &staged,
        battery_percent: battery,
        sd_free_headroom_bytes,
        fresh_boot_confirmed: confirm_fresh_boot,
    };

    let plan = match evaluate_preflight_gates(&preflight) {
        Ok(p) => p,
        Err((report, err)) => {
            let (last_gate, gate_label) = match report.last() {
                Some(g) => (
                    LastGate::Evaluated {
                        gate: g.gate,
                        outcome: g.outcome,
                    },
                    g.gate.as_str().to_string(),
                ),
                None => (LastGate::None, "unknown".to_string()),
            };
            let snap = cli_diagnostics_snapshot(
                ActiveView::WizardStep4,
                SelectedMode::Tier2Path2b,
                FirmwareDiagStatus::VerifiedVer200,
                last_gate,
                err.diagnostic_code(),
                true,
            );
            if let Ok(url) = build_github_issue_url(IssueCategory::BugReport, Some(&snap)) {
                bail!(
                    "pre-flight safety gate {gate_label} FAILED ({}): {err}\n  report issue (non-PII): {url}",
                    err.diagnostic_code().as_str()
                );
            }
            bail!("pre-flight safety gate {gate_label} FAILED: {err}");
        }
    };

    // Optional post-Path-2A `X5_VERIFY.BIN` read-back check.
    if let Some(verify_file) = verify_path2a {
        let (sz, sha) = hash_reader(BufReader::new(File::open(verify_file)?))?;
        verify_path_2a_readback(&plan, sz, &sha)?;
        if json {
            println!(
                "{}",
                serde_json::json!({
                    "path2a_readback_verified": true,
                    "size": sz,
                    "sha256": hex_encode_32(&sha),
                })
            );
        } else {
            println!(
                "OK: Path 2A NAND FW1 read-back verified ({} B, sha256={}). Safe to remove EnableTest.txt & power-cycle.",
                sz,
                hex_encode_32(&sha)
            );
        }
        return Ok(());
    }

    // All gates G1..G8 passed -> execute Tier-2 USB sequence.
    let mut usb = RusbTransport::open_apitest()?;
    match mode {
        InstallMode::Path2b => {
            let receipt = execute_tier2_path_2b(&mut usb, &plan, PollPolicy::DEFAULT)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&receipt)?);
            } else {
                println!(
                    "OK: All gates G1-G8 PASSED and 5 volatile Path 2B RAM-stub commands acknowledged (profile={}, V0={}).",
                    receipt.profile_id, receipt.bump_subversion
                );
                println!("  Next (DO NOT power-cycle before step 2; cold-boot I-cache gate: must NOT have opened MENU -> FIRMWARE before this step because cmd> exposes dcachewb only):");
                println!("    1. Unplug the USB-C cable while the camera remains ON.");
                println!(
                    "    2. Open SET UP -> USER SETTING -> FIRMWARE and confirm the update (~90 s). If rejected with 0 writes, power off, cold-boot, and re-run without opening FIRMWARE first."
                );
                println!(
                    "    3. Wait for the camera to finish writing and complete before touching power or SD."
                );
                println!(
                    "    4. Runtime safety kill-switch: creating D:\\XHALF.OFF on SD reverts L+RAW/DNG hooks to stock 3-row L/M/S JPEG-only behavior without re-flashing."
                );
            }
        }
        InstallMode::Path2a => {
            let receipt = execute_tier2_path_2a(&mut usb, &plan, scratch_va, PollPolicy::LONG_IO)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&receipt)?);
            } else {
                println!(
                    "OK: All gates G1-G8 PASSED; Path 2A rsvfww + immediate FW1 read-back dumped to {}.",
                    receipt.verify_sd_vfs_path
                );
                println!("  Expected FW1 SHA-256: {}", receipt.expected_dram_sha256);
                println!(
                    "  Verify D:\\X5_VERIFY.BIN equals expected SHA-256 before deleting EnableTest.txt."
                );
            }
        }
    }
    Ok(())
}

/// Sibling receipt written by `x.5 revert-stage --prepare-hdr3 <MANIFEST> --sd <SD_ROOT>` recording
/// verified physical SD `X5_BACKUP/VFS/**` digests right before the card is ejected into the camera.
const HDR3_SD_VERIFIED_RECEIPT_FILENAME: &str = "hdr3-sd-verified.json";

#[derive(Debug, Serialize, Deserialize)]
struct Hdr3SdVerifiedReceipt {
    manifest_sha256: String,
    camera_fingerprint: String,
    observed: Vec<Hdr3FileDigest>,
}

struct RevertStageArgs {
    sd: Option<PathBuf>,
    firmware: Option<PathBuf>,
    recovery_brn: bool,
    remove_sentinel: bool,
    prepare_hdr3: Option<PathBuf>,
    restore_hdr3: Option<PathBuf>,
    verify_hdr3_readback: Option<PathBuf>,
    json: bool,
}

fn hdr3_receipt_path(manifest_path: &Path) -> PathBuf {
    manifest_path.with_file_name(HDR3_SD_VERIFIED_RECEIPT_FILENAME)
}

fn load_verified_manifest(manifest_path: &Path) -> Result<BackupManifest> {
    let text = fs::read_to_string(manifest_path)
        .with_context(|| format!("failed to read {}", manifest_path.display()))?;
    Ok(BackupManifest::from_json_verified(&text)?)
}

/// Hash every expected `HDR3` calibration file on `sd_root` under either `X5_BACKUP/VFS/**`
/// (`is_readback == false`) or `X5_BACKUP/VFS_VERIFY/**` (`is_readback == true`), leaving missing
/// entries absent so [`verify_hdr3_restore_sources`] / [`verify_hdr3_restore_readback`] fail closed
/// with [`X5Error::BackupHashMismatch`].
fn hash_sd_hdr3_files(
    sd_root: &Path,
    manifest: &BackupManifest,
    is_readback: bool,
) -> Result<Vec<Hdr3FileDigest>> {
    let expected = expected_hdr3_restore_files(manifest)?;
    let prefix = if is_readback {
        HDR3_RESTORE_VERIFY_REL_DIR
    } else {
        "X5_BACKUP/VFS"
    };
    let mut observed = Vec::with_capacity(expected.len());
    for rec in &expected {
        let path = sd_root.join(prefix).join(&rec.rel_path);
        if path.is_file() {
            let file =
                File::open(&path).with_context(|| format!("failed to open {}", path.display()))?;
            let (size, sha256) = hash_reader(BufReader::new(file))?;
            observed.push(Hdr3FileDigest {
                vfs_path: rec.vfs_path.clone(),
                size,
                sha256: hex_encode_32(&sha256),
            });
        }
    }
    Ok(observed)
}

/// Clear any stale `X5_BACKUP/VFS_VERIFY/` tree on `sd_root` and recreate clean parent directories
/// so camera-side `copy <vfs> D:\X5_BACKUP\VFS_VERIFY\...` read-back cannot inherit stale files.
fn reset_sd_hdr3_verify_dir(sd_root: &Path) -> Result<()> {
    let verify_root = sd_root.join(HDR3_RESTORE_VERIFY_REL_DIR);
    if verify_root.exists() {
        fs::remove_dir_all(&verify_root)
            .with_context(|| format!("failed to clear {}", verify_root.display()))?;
    }
    for sub in ["A/RO_RES/IQ", "B/USER_RES"] {
        let p = verify_root.join(sub);
        fs::create_dir_all(&p).with_context(|| format!("failed to create {}", p.display()))?;
    }
    Ok(())
}

/// Remove matching filenames from `sd_root` using ASCII case-insensitive matching so FAT32/exFAT
/// and case-sensitive filesystems never leave stale `FIRMWARE.BRN`, `enabletest.txt`, etc. behind.
fn remove_sd_root_files_case_insensitive(
    sd_root: &Path,
    targets: &[&str],
    exclude_exact: Option<&str>,
) -> Result<Vec<String>> {
    let mut removed = Vec::new();
    for entry in fs::read_dir(sd_root)
        .with_context(|| format!("failed to inspect SD card root {}", sd_root.display()))?
    {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if exclude_exact == Some(name_str) {
            continue;
        }
        if targets.iter().any(|t| name_str.eq_ignore_ascii_case(t)) {
            let p = entry.path();
            if p.is_file() || p.is_symlink() {
                fs::remove_file(&p).with_context(|| format!("failed to remove {}", p.display()))?;
                removed.push(name_str.to_string());
            }
        }
    }
    removed.sort();
    Ok(removed)
}

/// Enforce [`gr_fw::targets::fujifilm_xhalf::installer::check_sd_root_clean`] against every directory entry in `sd_root`.
fn ensure_sd_root_clean_for_recovery(sd_root: &Path) -> Result<()> {
    let mut names = Vec::new();
    for entry in fs::read_dir(sd_root)
        .with_context(|| format!("failed to inspect SD card root {}", sd_root.display()))?
    {
        let entry = entry?;
        if let Some(s) = entry.file_name().to_str() {
            names.push(s.to_string());
        }
    }
    check_sd_root_clean(&names)?;
    Ok(())
}

fn cmd_revert_stage(args: RevertStageArgs) -> Result<()> {
    let RevertStageArgs {
        sd,
        firmware,
        recovery_brn,
        remove_sentinel,
        prepare_hdr3,
        restore_hdr3,
        verify_hdr3_readback,
        json,
    } = args;
    let sd = sd.as_deref();
    let firmware = firmware.as_deref();

    let hdr3_flags = [
        prepare_hdr3.is_some(),
        restore_hdr3.is_some(),
        verify_hdr3_readback.is_some(),
    ]
    .into_iter()
    .filter(|b| *b)
    .count();
    if hdr3_flags > 1 {
        bail!(
            "pass only one of --prepare-hdr3, --restore-hdr3, or --verify-hdr3-readback per invocation"
        );
    }

    if let Some(manifest_path) = prepare_hdr3.as_deref() {
        let sd_root =
            sd.ok_or_else(|| anyhow!("--sd <SD_ROOT> is required with --prepare-hdr3"))?;
        ensure_dir_exists(sd_root, "SD card root")?;
        ensure_no_stale_recovery_brn(sd_root)?;
        let manifest = load_verified_manifest(manifest_path)?;
        let observed = hash_sd_hdr3_files(sd_root, &manifest, false)?;
        let verified_count = verify_hdr3_restore_sources(&manifest, &observed)?;
        reset_sd_hdr3_verify_dir(sd_root)?;
        let _ = write_and_verify_sentinel(sd_root)?;
        let receipt_path = hdr3_receipt_path(manifest_path);
        let receipt = Hdr3SdVerifiedReceipt {
            manifest_sha256: manifest.manifest_sha256.clone(),
            camera_fingerprint: manifest.camera_fingerprint.clone(),
            observed,
        };
        atomic_write_bytes(
            &receipt_path,
            serde_json::to_string_pretty(&receipt)?.as_bytes(),
        )?;
        if json {
            println!(
                "{}",
                serde_json::json!({
                    "mode": "prepare_hdr3",
                    "hdr3_source_files_verified": verified_count,
                    "camera_fingerprint": manifest.camera_fingerprint,
                    "receipt_path": receipt_path,
                })
            );
        } else {
            println!(
                "OK: Verified {verified_count} per-camera HDR3 calibration source files on {} (SHA-256 + size, camera={}).",
                sd_root.display(),
                manifest.short_fingerprint()
            );
            println!(
                "  Next: safely eject SD card, insert into camera, enter USB calibration mode (2aad:6500), and run:\n  \
                 x.5 revert-stage --restore-hdr3 {}",
                manifest_path.display()
            );
        }
        return Ok(());
    }

    if let Some(manifest_path) = restore_hdr3.as_deref() {
        let manifest = load_verified_manifest(manifest_path)?;
        let observed = if let Some(sd_root) = sd {
            ensure_dir_exists(sd_root, "SD card root")?;
            ensure_no_stale_recovery_brn(sd_root)?;
            let obs = hash_sd_hdr3_files(sd_root, &manifest, false)?;
            let _ = verify_hdr3_restore_sources(&manifest, &obs)?;
            reset_sd_hdr3_verify_dir(sd_root)?;
            obs
        } else {
            let receipt_path = hdr3_receipt_path(manifest_path);
            let receipt_text = fs::read_to_string(&receipt_path).map_err(|_| {
                X5Error::BackupMissingFile {
                    path: format!(
                        "{} (run `x.5 revert-stage --prepare-hdr3 {} --sd <SD_ROOT>` or pass `--sd <SD_ROOT>` to SHA-256 verify X5_BACKUP/VFS/** before sending any NAND copy)",
                        receipt_path.display(),
                        manifest_path.display()
                    ),
                }
            })?;
            let receipt: Hdr3SdVerifiedReceipt =
                serde_json::from_str(&receipt_text).with_context(|| {
                    format!(
                        "invalid HDR3 SD pre-verification receipt {}",
                        receipt_path.display()
                    )
                })?;
            if receipt.manifest_sha256 != manifest.manifest_sha256
                || receipt.camera_fingerprint != manifest.camera_fingerprint
            {
                return Err(X5Error::BackupHashMismatch {
                    path: receipt_path.display().to_string(),
                    expected: format!(
                        "manifest={} camera={}",
                        manifest.manifest_sha256, manifest.camera_fingerprint
                    ),
                    actual: format!(
                        "manifest={} camera={} (re-run --prepare-hdr3)",
                        receipt.manifest_sha256, receipt.camera_fingerprint
                    ),
                }
                .into());
            }
            let _ = verify_hdr3_restore_sources(&manifest, &receipt.observed)?;
            receipt.observed
        };
        let mut usb = RusbTransport::open_apitest()?;
        let receipt = execute_hdr3_restore(&mut usb, &manifest, &observed, PollPolicy::LONG_IO)?;
        if json {
            println!(
                "{}",
                serde_json::json!({
                    "mode": "restore_hdr3",
                    "hdr3_restored_files": receipt.restored_files,
                    "hdr3_readback_staged_files": receipt.readback_dumped_files,
                    "readback_dir": HDR3_RESTORE_VERIFY_REL_DIR,
                    "readback_verified": false,
                    "camera_fingerprint": receipt.camera_fingerprint,
                })
            );
        } else {
            println!(
                "OK: Copied {} per-camera HDR3 calibration files to NAND and staged {} read-back copies in D:\\X5_BACKUP\\VFS_VERIFY\\ (camera={}).",
                receipt.restored_files,
                receipt.readback_dumped_files,
                manifest.short_fingerprint()
            );
            println!(
                "  REQUIRED: power camera OFF, mount the SD card on this computer, and confirm bit-exact read-back:\n  \
                 x.5 revert-stage --verify-hdr3-readback {} --sd <SD_ROOT>",
                manifest_path.display()
            );
        }
        if firmware.is_none() {
            return Ok(());
        }
    }

    if let Some(manifest_path) = verify_hdr3_readback.as_deref() {
        let sd_root =
            sd.ok_or_else(|| anyhow!("--sd <SD_ROOT> is required with --verify-hdr3-readback"))?;
        ensure_dir_exists(sd_root, "SD card root")?;
        let manifest = load_verified_manifest(manifest_path)?;
        let observed = hash_sd_hdr3_files(sd_root, &manifest, true)?;
        let verified_count = verify_hdr3_restore_readback(&manifest, &observed)?;
        let verify_root = sd_root.join(HDR3_RESTORE_VERIFY_REL_DIR);
        if verify_root.exists() {
            let _ = fs::remove_dir_all(&verify_root);
        }
        let receipt_path = hdr3_receipt_path(manifest_path);
        if receipt_path.exists() {
            let _ = fs::remove_file(&receipt_path);
        }
        if json {
            println!(
                "{}",
                serde_json::json!({
                    "mode": "verify_hdr3_readback",
                    "hdr3_readback_verified_files": verified_count,
                    "readback_verified": true,
                    "camera_fingerprint": manifest.camera_fingerprint,
                })
            );
        } else {
            println!(
                "OK: Verified {verified_count} restored per-camera HDR3 calibration files bit-for-bit against backup-manifest.json (camera={}).",
                manifest.short_fingerprint()
            );
            println!(
                "  Remove EnableTest.txt from the SD card (or format the card in-camera once you have copied X5_BACKUP off) before normal shooting."
            );
        }
        return Ok(());
    }

    let sd_root = sd.ok_or_else(|| anyhow!("--sd <SD_ROOT> is required"))?;
    let fw_path = firmware.ok_or_else(|| anyhow!("--firmware <FPUPDATE.DAT> is required"))?;
    ensure_dir_exists(sd_root, "SD card root")?;

    if recovery_brn {
        // Match Web Path R2: refuse a stale `firmware.brn` first, clear any prior
        // `EnableTest.txt`, `FPUPDATE.DAT`, and Path 2A scratch files case-insensitively,
        // and confirm `check_sd_root_clean` passes before staging `firmware.brn`.
        ensure_no_stale_recovery_brn(sd_root)?;
        let removed = remove_sd_root_files_case_insensitive(
            sd_root,
            &[
                ENABLE_TEST_FILENAME,
                FPUPDATE_FILENAME,
                PATH2A_DRAM_FILENAME,
                PATH2A_VERIFY_FILENAME,
            ],
            None,
        )?;
        ensure_sd_root_clean_for_recovery(sd_root)?;
        let target = sd_root.join(RECOVERY_BRN_FILENAME);
        let rec = stage_recovery_brn_verified(fw_path, &target)?;
        if json {
            println!(
                "{}",
                serde_json::json!({
                    "mode": "recovery_brn",
                    "staged_path": target,
                    "size": rec.output_size,
                    "sha256": hex_encode_32(&rec.output_brn_sha256),
                    "sum_u32": rec.output_sum_u32,
                    "removed_service_files": removed,
                })
            );
        } else {
            println!(
                "OK: Staged & read-back verified Path R2 stock recovery {} ({} B, sha256={}).",
                target.display(),
                rec.output_size,
                hex_encode_32(&rec.output_brn_sha256)
            );
            if !removed.is_empty() {
                println!("  Removed service files: {}.", removed.join(", "));
            }
            println!(
                "  Insert this <= 32 GiB MBR/FAT32 SD card with a charged battery and switch POWER ON for automatic Stage-1 ISP recovery (§5.5; statically verified pre-hardware).\n  \
                 After recovery, delete firmware.brn from the card immediately before any normal boot."
            );
        }
    } else {
        // Remove any non-canonical case variant of `FPUPDATE.DAT` (e.g. `fpupdate.dat`) before
        // writing the canonical stock signed `FPUPDATE.DAT`.
        let _ = remove_sd_root_files_case_insensitive(
            sd_root,
            &[FPUPDATE_FILENAME],
            Some(FPUPDATE_FILENAME),
        )?;
        let target = sd_root.join(FPUPDATE_FILENAME);
        stage_stock_fpupdate_verified(fw_path, &target)?;
        // Unconditionally remove any `firmware.brn` (case-insensitive) on Path R1 regardless of
        // `--keep-service-files`, so a leftover Stage-1 ISP auto-burn image can never hijack the
        // `[PLAY] + POWER ON` stock signed `FPUPDATE.DAT` revert.
        let targets: &[&str] = if remove_sentinel {
            &[
                ENABLE_TEST_FILENAME,
                RECOVERY_BRN_FILENAME,
                PATH2A_DRAM_FILENAME,
                PATH2A_VERIFY_FILENAME,
            ]
        } else {
            &[RECOVERY_BRN_FILENAME]
        };
        let removed = remove_sd_root_files_case_insensitive(sd_root, targets, None)?;
        if json {
            println!(
                "{}",
                serde_json::json!({
                    "mode": "stock_signed_fpupdate",
                    "staged_path": target,
                    "size": FPUPDATE_SIZE,
                    "sha256": SHA256_STOCK_FPUPDATE_HEX,
                    "removed_service_files": removed,
                })
            );
        } else {
            println!(
                "OK: Staged & read-back verified 100% stock signed Ver.2.00 {} ({FPUPDATE_SIZE} B, sha256={SHA256_STOCK_FPUPDATE_HEX}).",
                target.display()
            );
            if !removed.is_empty() {
                println!("  Removed service files: {}.", removed.join(", "));
            }
            println!(
                "  Set STILL/MOVIE = STILL and FLASH = OFF (battery >= 80%), hold [PLAY] while powering on, and confirm the stock update prompt (§5.4; statically verified pre-hardware).\n  \
                 Note: L+RAW menu selection persists in B:\\USER_RES\\UISETUPO.BIN (+0x11e); switch IMAGE SIZE to L/M/S before reverting or run SET UP -> USER SETTING -> RESET afterward to clear persisted L+RAW."
            );
        }
    }
    Ok(())
}

struct Raw2DngArgs {
    inputs: Vec<PathBuf>,
    lsc: Option<PathBuf>,
    firmware: Option<PathBuf>,
    leniq: Option<PathBuf>,
    jpg: Option<PathBuf>,
    dak: Option<PathBuf>,
    no_dak: bool,
    out: Option<PathBuf>,
    orientation: String,
    black_level: Option<String>,
    white_level: Option<u16>,
    warp: bool,
    keep_mtime: bool,
    overwrite: bool,
    json: bool,
}

#[derive(Serialize)]
struct Raw2DngItemJson {
    input_raw: PathBuf,
    output_dng: PathBuf,
    dng_size: usize,
    active_w: u16,
    active_h: u16,
    even_w: u16,
    buf_h: u16,
    cfa: &'static str,
    orientation: u16,
    black_level: [u16; 4],
    white_level: u16,
    dak_subtracted: bool,
    lsc_table_applied: Option<String>,
    warp_applied: bool,
    exif_embedded: bool,
    gps_embedded: bool,
}

fn cmd_raw2dng(args: Raw2DngArgs) -> Result<()> {
    let raw_files = collect_raw_inputs(&args.inputs)?;
    if raw_files.len() > 1 && (args.jpg.is_some() || args.dak.is_some()) {
        bail!("--jpg and --dak may only be used with a single input .RAW file");
    }

    let orientation = parse_orientation_arg(&args.orientation)?;
    let black_level = match args.black_level.as_deref() {
        Some(s) => Some(parse_black_level_arg(s)?),
        None => None,
    };
    let dng_opts = DngOptions {
        orientation,
        black_level,
        white_level: args.white_level,
        subtract_dak: !args.no_dak,
        embed_warp: args.warp,
        ..Default::default()
    };

    let lsc_bytes = match (args.lsc.as_deref(), args.firmware.as_deref()) {
        (Some(p), _) => {
            Some(fs::read(p).with_context(|| format!("failed to read {}", p.display()))?)
        }
        (None, Some(fw_path)) => {
            use std::io::Seek;
            let (witness, _) = stream_verify_stock_fw(fw_path)?;
            witness.check()?;
            let mut f = File::open(fw_path)
                .with_context(|| format!("failed to open {}", fw_path.display()))?;
            f.seek(std::io::SeekFrom::Start(BOOTLIQ_LSCIQ1_FW_OFFSET))?;
            let mut buf = vec![0u8; BOOTLIQ_LSCIQ1_SIZE];
            f.read_exact(&mut buf)?;
            Some(buf)
        }
        (None, None) => None,
    };
    let leniq_bytes = match args.leniq.as_deref() {
        Some(p) => Some(fs::read(p).with_context(|| format!("failed to read {}", p.display()))?),
        None => None,
    };

    let out_is_dir = raw_files.len() > 1
        || args
            .out
            .as_deref()
            .is_some_and(|p| p.is_dir() || p.extension().is_none());
    if out_is_dir {
        if let Some(ref dir) = args.out {
            fs::create_dir_all(dir)
                .with_context(|| format!("failed to create output directory {}", dir.display()))?;
        }
    }

    let mut results = Vec::with_capacity(raw_files.len());
    for raw_path in &raw_files {
        let out_path = resolve_dng_output_path(raw_path, args.out.as_deref(), out_is_dir)?;
        if paths_refer_to_same_file(raw_path, &out_path) {
            bail!(
                "refusing to overwrite source .RAW file {} (SPEC.md §6.5)",
                raw_path.display()
            );
        }
        if out_path.exists() && !args.overwrite {
            bail!(
                "output {} already exists (pass --overwrite to replace)",
                out_path.display()
            );
        }

        let src_mtime = if args.keep_mtime {
            fs::metadata(raw_path).and_then(|m| m.modified()).ok()
        } else {
            None
        };
        let raw_bytes = fs::read(raw_path)
            .with_context(|| format!("failed to read RAW {}", raw_path.display()))?;

        let jpg_path = args
            .jpg
            .clone()
            .or_else(|| find_sibling_case_insensitive(raw_path, "JPG"));
        let jpg_bytes = match jpg_path.as_deref() {
            Some(p) => {
                Some(fs::read(p).with_context(|| format!("failed to read JPEG {}", p.display()))?)
            }
            None => None,
        };

        let dak_path = if args.no_dak {
            None
        } else {
            args.dak
                .clone()
                .or_else(|| find_sibling_case_insensitive(raw_path, "DAK"))
        };
        let dak_bytes = match dak_path.as_deref() {
            Some(p) => {
                Some(fs::read(p).with_context(|| format!("failed to read DAK {}", p.display()))?)
            }
            None => None,
        };

        let orig_name = raw_path
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_string);
        let mut per_file_opts = dng_opts.clone();
        per_file_opts.original_filename = orig_name;
        let converted = convert_raw_to_dng(
            &Raw2DngInputs {
                raw_bytes: &raw_bytes,
                dak_bytes: dak_bytes.as_deref(),
                jpeg_bytes: jpg_bytes.as_deref(),
                lsciq_bytes: lsc_bytes.as_deref(),
                leniq_bytes: leniq_bytes.as_deref(),
            },
            &per_file_opts,
        )
        .with_context(|| format!("failed to convert {}", raw_path.display()))?;

        atomic_write_bytes_with_mtime(&out_path, &converted.dng_bytes, src_mtime)?;

        results.push(Raw2DngItemJson {
            input_raw: raw_path.clone(),
            output_dng: out_path,
            dng_size: converted.dng_bytes.len(),
            active_w: converted.trailer.active_w,
            active_h: converted.trailer.active_h,
            even_w: converted.trailer.even_w,
            buf_h: converted.trailer.buf_h,
            cfa: converted.trailer.cfa.as_str(),
            orientation: converted.orientation,
            black_level: converted.black_level,
            white_level: converted.white_level,
            dak_subtracted: converted.dak_subtracted,
            lsc_table_applied: converted.lsc_table_applied,
            warp_applied: converted.warp_applied,
            exif_embedded: converted.exif_embedded,
            gps_embedded: converted.gps_embedded,
        });
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&results)?);
    } else {
        for r in &results {
            println!(
                "OK: {} -> {} ({}x{} {}, {} B, white={}, black={:?}, dak={}, lsc={}, exif={})",
                r.input_raw.display(),
                r.output_dng.display(),
                r.active_w,
                r.active_h,
                r.cfa,
                r.dng_size,
                r.white_level,
                r.black_level,
                r.dak_subtracted,
                r.lsc_table_applied.as_deref().unwrap_or("none"),
                r.exif_embedded
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Atomic SD/file staging, read-back verification, and Tier-1 archive helpers
// ---------------------------------------------------------------------------

fn stream_verify_stock_fw(
    path: &Path,
) -> Result<(VerifiedStockFirmware, FirmwareVerificationReport)> {
    let file =
        File::open(path).with_context(|| format!("failed to open firmware {}", path.display()))?;
    let reader = BufReader::with_capacity(256 * 1024, file);
    let report = verify_stock_fpupdate(reader)?;
    let witness = report.g1_witness();
    Ok((witness, report))
}

fn hash_reader<R: Read>(mut reader: R) -> Result<(u64, [u8; 32])> {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    let mut total = 0u64;
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total += n as u64;
        hasher.update(&buf[..n]);
    }
    Ok((total, hasher.finalize().into()))
}

fn ensure_dir_exists(dir: &Path, label: &str) -> Result<()> {
    let meta =
        fs::metadata(dir).with_context(|| format!("{label} {} does not exist", dir.display()))?;
    if !meta.is_dir() {
        bail!("{label} {} is not a directory", dir.display());
    }
    Ok(())
}

fn temp_sibling_path(target: &Path) -> Result<PathBuf> {
    let name = target
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| anyhow!("invalid target file path {}", target.display()))?;
    Ok(target.with_file_name(format!(".{name}.x5tmp")))
}

/// Write `bytes` to `target` via `<target>.x5tmp` + `flush` + `sync_all` + atomic `rename`.
fn atomic_write_bytes(target: &Path, bytes: &[u8]) -> Result<()> {
    atomic_write_bytes_with_mtime(target, bytes, None)
}

fn atomic_write_bytes_with_mtime(
    target: &Path,
    bytes: &[u8],
    mtime: Option<SystemTime>,
) -> Result<()> {
    if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    let tmp = temp_sibling_path(target)?;
    let write_res = (|| -> Result<()> {
        let mut f = File::create(&tmp)
            .with_context(|| format!("failed to create temp file {}", tmp.display()))?;
        f.write_all(bytes)?;
        f.flush()?;
        if let Some(t) = mtime {
            let _ = f.set_modified(t);
        }
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, target) {
        let _ = fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("failed to finalize {}", target.display()));
    }
    Ok(())
}

fn atomic_write_stream<F, T>(target: &Path, writer_fn: F) -> Result<T>
where
    F: FnOnce(&mut BufWriter<File>) -> Result<T>,
{
    if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    let tmp = temp_sibling_path(target)?;
    let outcome = (|| -> Result<T> {
        let file = File::create(&tmp)
            .with_context(|| format!("failed to create temp file {}", tmp.display()))?;
        let mut bw = BufWriter::with_capacity(256 * 1024, file);
        let val = writer_fn(&mut bw)?;
        bw.flush()?;
        let file = bw
            .into_inner()
            .map_err(|e| anyhow!("flush failed: {}", e.error()))?;
        file.sync_all()?;
        Ok(val)
    })();
    let val = match outcome {
        Ok(v) => v,
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
    };
    if let Err(e) = fs::rename(&tmp, target) {
        let _ = fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("failed to finalize {}", target.display()));
    }
    Ok(val)
}

fn write_and_verify_sentinel(sd_root: &Path) -> Result<PathBuf> {
    let sentinel = sd_root.join(ENABLE_TEST_FILENAME);
    atomic_write_bytes(&sentinel, ENABLE_TEST_CANONICAL_CONTENT)?;
    let readback = fs::read(&sentinel)?;
    validate_enable_test_sentinel(&readback)?;
    if readback != ENABLE_TEST_CANONICAL_CONTENT {
        return Err(X5Error::SdSentinelInvalid(
            "EnableTest.txt read-back content mismatch".to_string(),
        )
        .into());
    }
    Ok(sentinel)
}

/// Reject SD roots that contain a leftover `firmware.brn` (case-insensitive for FAT32/exFAT) so
/// normal `stage` / `backup` / `install` / `revert-stage` operations never trigger an unintended
/// Stage-1 ISP cold-boot auto-burn (`SPEC.md` §5.3).
fn ensure_no_stale_recovery_brn(sd_root: &Path) -> Result<()> {
    if sd_root
        .join(RECOVERY_BRN_FILENAME)
        .symlink_metadata()
        .is_ok()
    {
        return Err(X5Error::SdDirtyRoot(format!(
            "stale {RECOVERY_BRN_FILENAME} present on SD root {}; remove it before inserting the card into the camera",
            sd_root.display()
        ))
        .into());
    }
    for entry in fs::read_dir(sd_root)
        .with_context(|| format!("failed to inspect SD card root {}", sd_root.display()))?
    {
        let entry = entry?;
        let name = entry.file_name();
        if let Some(name_str) = name
            .to_str()
            .filter(|s| s.eq_ignore_ascii_case(RECOVERY_BRN_FILENAME))
        {
            return Err(X5Error::SdDirtyRoot(format!(
                "stale {name_str} present on SD root {}; remove it before inserting the card into the camera",
                sd_root.display()
            ))
            .into());
        }
    }
    Ok(())
}

fn prepare_sd_for_backup(sd_root: &Path) -> Result<()> {
    ensure_dir_exists(sd_root, "SD card root")?;
    ensure_no_stale_recovery_brn(sd_root)?;
    let _ = write_and_verify_sentinel(sd_root)?;
    let backup_root = sd_root.join("X5_BACKUP");
    for sub in [
        "VFS/A/RO_RES/IQ",
        "VFS/B/USER_RES",
        "VFS_P2/A/RO_RES/IQ",
        "VFS_P2/B/USER_RES",
        "NAND",
        "MTD",
    ] {
        fs::create_dir_all(backup_root.join(sub))?;
    }
    let script_path = backup_root.join("dump_mtd.sh");
    atomic_write_bytes(&script_path, DUMP_MTD_SCRIPT.as_bytes())?;
    let script_rb = fs::read(&script_path)?;
    if script_rb != DUMP_MTD_SCRIPT.as_bytes() {
        return Err(X5Error::SdReadbackMismatch(
            "X5_BACKUP/dump_mtd.sh read-back mismatch".to_string(),
        )
        .into());
    }
    Ok(())
}

fn stage_patched_brn_verified(
    fw_path: &Path,
    target: &Path,
    profile: &PatchProfile,
) -> Result<(PatchedBrnReceipt, BrnReadbackReceipt)> {
    let build = atomic_write_stream(target, |bw| {
        let src = BufReader::with_capacity(256 * 1024, File::open(fw_path)?);
        Ok(build_patched_brn_streaming(src, bw, profile)?)
    })?;
    let rb_file = BufReader::with_capacity(256 * 1024, File::open(target)?);
    let readback = verify_brn_readback(rb_file, &build.output_brn_sha256)?;
    if readback.sha256 != build.output_brn_sha256
        || readback.brn_checksum != build.brn_checksum
        || readback.sum_u32 != 0
    {
        let _ = fs::remove_file(target);
        return Err(X5Error::SdReadbackMismatch(
            "staged FPUPDATE.DAT post-fsync read-back failed".to_string(),
        )
        .into());
    }
    Ok((build, readback))
}

fn stage_patched_dram_verified(
    fw_path: &Path,
    target: &Path,
    profile: &PatchProfile,
) -> Result<PatchedDramReceipt> {
    let build = atomic_write_stream(target, |bw| {
        let src = BufReader::with_capacity(256 * 1024, File::open(fw_path)?);
        Ok(build_patched_dram_streaming(src, bw, profile)?)
    })?;
    let rb_file = BufReader::with_capacity(256 * 1024, File::open(target)?);
    if let Err(e) = verify_exact_readback(rb_file, DRAM_CODE_SIZE, &build.output_dram_sha256) {
        let _ = fs::remove_file(target);
        return Err(e.into());
    }
    Ok(build)
}

fn stage_recovery_brn_verified(fw_path: &Path, target: &Path) -> Result<RecoveryBrnReceipt> {
    let rec = atomic_write_stream(target, |bw| {
        let src = BufReader::with_capacity(256 * 1024, File::open(fw_path)?);
        Ok(build_recovery_brn_streaming(src, bw)?)
    })?;
    let rb = verify_brn_readback(
        BufReader::with_capacity(256 * 1024, File::open(target)?),
        &SHA256_STOCK_BRN,
    )?;
    if rb.size != BRN_SIZE
        || rb.sha256 != SHA256_STOCK_BRN
        || rb.sum_u32 != 0
        || rb.isp_sha256 != SHA256_STOCK_ISP
    {
        let _ = fs::remove_file(target);
        return Err(X5Error::SdReadbackMismatch(
            "recovery firmware.brn post-fsync read-back failed".to_string(),
        )
        .into());
    }
    Ok(rec)
}

fn stage_stock_fpupdate_verified(fw_path: &Path, target: &Path) -> Result<()> {
    let witness = atomic_write_stream(target, |bw| {
        let src = BufReader::with_capacity(256 * 1024, File::open(fw_path)?);
        Ok(copy_verified_stock_fpupdate(src, bw)?)
    })?;
    witness.check()?;
    let rb = BufReader::with_capacity(256 * 1024, File::open(target)?);
    if let Err(e) = verify_exact_readback(rb, FPUPDATE_SIZE, &SHA256_STOCK_FPUPDATE) {
        let _ = fs::remove_file(target);
        return Err(e.into());
    }
    Ok(())
}

fn verify_and_archive_backup(
    sd_root: &Path,
    fw_path: &Path,
    out_dir: &Path,
) -> Result<BackupManifest> {
    let sd_backup = sd_root.join("X5_BACKUP");
    ensure_dir_exists(&sd_backup, "SD X5_BACKUP directory")?;
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create backup dir {}", out_dir.display()))?;

    // Collect pass-1 & pass-2 bytes for all 21 HDR3 paths + supplementary VFS paths.
    let mut pass1_map: BTreeMap<&'static str, Vec<u8>> = BTreeMap::new();
    let mut pass2_map: BTreeMap<&'static str, Vec<u8>> = BTreeMap::new();

    let all_paths: Vec<(&'static str, &'static str)> = HDR3_SPECS
        .iter()
        .map(|s| (s.vfs_path, s.backup_rel_path))
        .chain(
            EXTRA_VFS_SPECS
                .iter()
                .map(|s| (s.vfs_path, s.backup_rel_path)),
        )
        .collect();

    for &(vfs_path, rel_path) in &all_paths {
        let p1 = sd_backup.join("VFS").join(rel_path);
        if p1.is_file() {
            let bytes = fs::read(&p1)?;
            atomic_write_bytes(&out_dir.join("VFS").join(rel_path), &bytes)?;
            pass1_map.insert(vfs_path, bytes);
        }
        let p2 = sd_backup.join("VFS_P2").join(rel_path);
        if p2.is_file() {
            pass2_map.insert(vfs_path, fs::read(&p2)?);
        }
    }

    // Stream-copy & hash live NAND `FW1.BIN`.
    let sd_fw1 = sd_backup.join("NAND/FW1.BIN");
    let out_fw1 = out_dir.join("NAND/FW1.BIN");
    let (fw1_size, fw1_sha256) = copy_and_hash_file(&sd_fw1, &out_fw1)?;

    // Verify atomic completion sentinel `MTD/DONE`, parse on-device `MTD/sha256sums.txt` (when
    // `sha256sum` was available) or BusyBox v1.23.2 `MTD/md5sums.txt` (stock `Ver.2.00` rootfs),
    // cross-check `MTD/proc_mtd.txt` exact partition names/sizes, and seal canonical host SHA-256.
    let mtd_dir = sd_backup.join("MTD");
    let done_path = mtd_dir.join("DONE");
    let done_text = fs::read_to_string(&done_path).map_err(|e| {
        X5Error::BackupMtdMismatch(format!(
            "missing atomic MTD completion sentinel {} (on-device dump incomplete or aborted): {e}",
            done_path.display()
        ))
    })?;
    let done = parse_mtd_done_sentinel(&done_text)?;
    atomic_write_bytes(&out_dir.join("MTD/DONE"), done_text.as_bytes())?;

    let mut proc_mtd_text: Option<String> = None;
    for meta_txt in [
        "proc_mtd.txt",
        "proc_cmdline.txt",
        "proc_cpuinfo.txt",
        "proc_meminfo.txt",
        "mount.txt",
    ] {
        let src = mtd_dir.join(meta_txt);
        if src.is_file() {
            let bytes = fs::read(&src)?;
            if meta_txt == "proc_mtd.txt" {
                proc_mtd_text = Some(String::from_utf8(bytes.clone()).map_err(|e| {
                    X5Error::BackupMtdMismatch(format!("invalid UTF-8 in proc_mtd.txt: {e}"))
                })?);
            }
            atomic_write_bytes(&out_dir.join("MTD").join(meta_txt), &bytes)?;
        }
    }

    let device_receipts: Vec<(String, MtdDeviceDigest)> = match done.algorithm {
        MtdReceiptAlgorithm::Sha256 => {
            let sums_path = mtd_dir.join("sha256sums.txt");
            let sums_text = fs::read_to_string(&sums_path).map_err(|e| {
                X5Error::BackupMtdMismatch(format!(
                    "missing on-device MTD receipts {}: {e}",
                    sums_path.display()
                ))
            })?;
            atomic_write_bytes(&out_dir.join("MTD/sha256sums.txt"), sums_text.as_bytes())?;
            parse_sha256sums(&sums_text)?
                .into_iter()
                .map(|(name, d)| (name, MtdDeviceDigest::Sha256(d)))
                .collect()
        }
        MtdReceiptAlgorithm::Md5 => {
            let sums_path = mtd_dir.join("md5sums.txt");
            let sums_text = fs::read_to_string(&sums_path).map_err(|e| {
                X5Error::BackupMtdMismatch(format!(
                    "missing on-device BusyBox MTD receipts {}: {e}",
                    sums_path.display()
                ))
            })?;
            atomic_write_bytes(&out_dir.join("MTD/md5sums.txt"), sums_text.as_bytes())?;
            parse_md5sums(&sums_text)?
                .into_iter()
                .map(|(name, d)| (name, MtdDeviceDigest::Md5(d)))
                .collect()
        }
    };

    let mut mtd_partitions = Vec::with_capacity(device_receipts.len());
    for (name, device_digest) in device_receipts {
        let src = mtd_dir.join(&name);
        let dst = out_dir.join("MTD").join(&name);
        let need_md5 = matches!(device_digest, MtdDeviceDigest::Md5(_));
        let (size, host_sha256, host_md5) = copy_and_hash_mtd_file(&src, &dst, need_md5)?;
        mtd_partitions.push(ObservedMtdPartition {
            name,
            size,
            host_sha256,
            host_md5,
            device_digest,
        });
    }

    // Pre-generate & post-fsync read-back-verify unsigned stock recovery `firmware.brn`.
    let recovery_path = out_dir.join("recovery").join(RECOVERY_BRN_FILENAME);
    let rec = stage_recovery_brn_verified(fw_path, &recovery_path)?;

    let vfs_files: Vec<ObservedVfsFile<'_>> = all_paths
        .iter()
        .map(|&(vfs_path, _)| ObservedVfsFile {
            vfs_path,
            pass1: pass1_map.get(vfs_path).map(Vec::as_slice),
            pass2: pass2_map.get(vfs_path).map(Vec::as_slice),
        })
        .collect();

    let manifest = build_backup_manifest(&BackupVerificationInput {
        created_at_utc: current_iso8601_utc(),
        vfs_files,
        fw1_size,
        fw1_sha256,
        mtd_partitions,
        proc_mtd: proc_mtd_text.as_deref(),
        mtd_done: Some(&done_text),
        recovery_brn_size: rec.output_size,
        recovery_brn_sha256: rec.output_brn_sha256,
    })?;

    let manifest_json = manifest.to_json_pretty()?;
    let manifest_path = out_dir.join("backup-manifest.json");
    atomic_write_bytes(&manifest_path, manifest_json.as_bytes())?;
    // Read back & re-verify the persisted manifest before declaring Tier 1 complete.
    let persisted = BackupManifest::from_json_verified(&fs::read_to_string(&manifest_path)?)?;
    Ok(persisted)
}

fn copy_and_hash_file(src: &Path, dst: &Path) -> Result<(u64, [u8; 32])> {
    let (size, sha, _) = copy_and_hash_mtd_file(src, dst, false)?;
    Ok((size, sha))
}

fn copy_and_hash_mtd_file(
    src: &Path,
    dst: &Path,
    compute_md5: bool,
) -> Result<(u64, [u8; 32], Option<[u8; 16]>)> {
    use sha2::{Digest, Sha256};
    let (size, sha, md5) = atomic_write_stream(dst, |bw| {
        let mut reader = BufReader::with_capacity(
            256 * 1024,
            File::open(src).with_context(|| format!("failed to open {}", src.display()))?,
        );
        let mut sha_hasher = Sha256::new();
        let mut md5_hasher = compute_md5.then(Md5Hasher::new);
        let mut total = 0u64;
        let mut buf = vec![0u8; 256 * 1024];
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            bw.write_all(&buf[..n])?;
            sha_hasher.update(&buf[..n]);
            if let Some(ref mut mh) = md5_hasher {
                mh.update(&buf[..n]);
            }
            total += n as u64;
        }
        let sha_digest: [u8; 32] = sha_hasher.finalize().into();
        let md5_digest = md5_hasher.map(Md5Hasher::finalize);
        Ok((total, sha_digest, md5_digest))
    })?;
    verify_exact_readback(
        BufReader::with_capacity(256 * 1024, File::open(dst)?),
        size,
        &sha,
    )?;
    Ok((size, sha, md5))
}

fn load_or_verify_tier0_receipt(path: &Path) -> Result<Tier0RawReceipt> {
    let ext_is_json = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    if ext_is_json {
        let text = fs::read_to_string(path)
            .with_context(|| format!("failed to read Tier-0 receipt {}", path.display()))?;
        let r: Tier0RawReceipt = serde_json::from_str(&text)
            .with_context(|| format!("invalid Tier-0 receipt JSON {}", path.display()))?;
        r.check()?;
        Ok(r)
    } else {
        let raw_bytes = fs::read(path)
            .with_context(|| format!("failed to read Tier-0 RAW {}", path.display()))?;
        Ok(verify_tier0_raw_capture(&raw_bytes)?)
    }
}

// ---------------------------------------------------------------------------
// raw2dng CLI helpers
// ---------------------------------------------------------------------------

fn collect_raw_inputs(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for p in inputs {
        let meta = fs::metadata(p)
            .with_context(|| format!("input path {} does not exist", p.display()))?;
        if meta.is_file() {
            files.push(p.clone());
        } else if meta.is_dir() {
            let mut dir_raws = Vec::new();
            for entry in fs::read_dir(p)? {
                let entry = entry?;
                let path = entry.path();
                if path.is_file()
                    && path
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("raw"))
                {
                    dir_raws.push(path);
                }
            }
            dir_raws.sort();
            if dir_raws.is_empty() {
                bail!("no .RAW files found in directory {}", p.display());
            }
            files.extend(dir_raws);
        }
    }
    Ok(files)
}

fn resolve_dng_output_path(
    raw_path: &Path,
    out: Option<&Path>,
    out_is_dir: bool,
) -> Result<PathBuf> {
    let stem = raw_path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| anyhow!("invalid input RAW filename {}", raw_path.display()))?;
    let dng_name = format!("{stem}.DNG");
    match out {
        None => Ok(raw_path.with_file_name(dng_name)),
        Some(dir) if out_is_dir => Ok(dir.join(dng_name)),
        Some(file) => Ok(file.to_path_buf()),
    }
}

fn find_sibling_case_insensitive(raw_path: &Path, target_ext: &str) -> Option<PathBuf> {
    let upper = raw_path.with_extension(target_ext.to_ascii_uppercase());
    if upper.is_file() {
        return Some(upper);
    }
    let lower = raw_path.with_extension(target_ext.to_ascii_lowercase());
    if lower.is_file() {
        return Some(lower);
    }
    None
}

fn paths_refer_to_same_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn parse_orientation_arg(s: &str) -> Result<Option<u16>> {
    let t = s.trim();
    if t.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let val: u16 = t
        .parse()
        .map_err(|_| anyhow!("invalid --orientation {s:?} (expected 'auto' or 1..=8)"))?;
    if !(1..=8).contains(&val) {
        bail!("invalid --orientation {val} (must be in 1..=8)");
    }
    Ok(Some(val))
}

fn parse_black_level_arg(s: &str) -> Result<[u16; 4]> {
    let parts: Vec<&str> = s.split(',').map(str::trim).collect();
    match parts.as_slice() {
        [single] => {
            let v: u16 = single
                .parse()
                .map_err(|_| anyhow!("invalid --black-level {s:?}"))?;
            Ok([v, v, v, v])
        }
        [a, b, c, d] => Ok([
            a.parse()
                .map_err(|_| anyhow!("invalid --black-level {s:?}"))?,
            b.parse()
                .map_err(|_| anyhow!("invalid --black-level {s:?}"))?,
            c.parse()
                .map_err(|_| anyhow!("invalid --black-level {s:?}"))?,
            d.parse()
                .map_err(|_| anyhow!("invalid --black-level {s:?}"))?,
        ]),
        _ => bail!(
            "invalid --black-level {s:?} (expected single u16 or 4 comma-separated u16 values)"
        ),
    }
}

// ---------------------------------------------------------------------------
// Pure-safe platform helpers (volume free space, UTC timestamp, diagnostics)
// ---------------------------------------------------------------------------

/// Parse the `Available` (1024-byte blocks) field from POSIX `df -Pk` stdout by anchoring on the
/// `Capacity` token (`<digits>%` or `-`), remaining exact even when column-0 `Filesystem` or
/// column-5 `Mounted on` contains spaces.
#[cfg(any(unix, test))]
fn parse_df_pk_available_kib(stdout: &str) -> Result<u64> {
    let data_line = stdout
        .lines()
        .skip(1)
        .find(|l| !l.trim().is_empty())
        .ok_or_else(|| anyhow!("unexpected `df -Pk` output (missing data line)"))?;
    let tokens: Vec<&str> = data_line.split_whitespace().collect();
    let is_capacity = |tok: &str| {
        tok == "-"
            || tok
                .strip_suffix('%')
                .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
    };
    let is_uint = |tok: &str| !tok.is_empty() && tok.bytes().all(|b| b.is_ascii_digit());
    // POSIX `df -Pk` emits: `<fs...> <1024-blocks> <used> <available> <capacity%> <mount...>`.
    let cap_idx = (4..tokens.len())
        .find(|&idx| {
            is_capacity(tokens[idx])
                && is_uint(tokens[idx - 1])
                && is_uint(tokens[idx - 2])
                && is_uint(tokens[idx - 3])
        })
        .ok_or_else(|| {
            anyhow!("missing POSIX `<blocks> <used> <avail> <cap%>` in `df -Pk` output")
        })?;
    tokens[cap_idx - 1]
        .parse()
        .context("invalid available-KiB integer in `df -Pk` output")
}

fn query_available_space_bytes(path: &Path) -> Result<u64> {
    #[cfg(unix)]
    {
        let out = Command::new("df")
            .args(["-Pk", "--"])
            .arg(path)
            .output()
            .context("failed to invoke `df -Pk` to check SD card free space (Gate G7)")?;
        if !out.status.success() {
            bail!(
                "`df -Pk` failed for {}: {}",
                path.display(),
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        let avail_kib = parse_df_pk_available_kib(&stdout)
            .with_context(|| format!("failed to parse `df -Pk` output for {}", path.display()))?;
        avail_kib
            .checked_mul(1024)
            .ok_or_else(|| anyhow!("available disk space overflow"))
    }
    #[cfg(windows)]
    {
        let out = Command::new("fsutil")
            .args(["volume", "diskfree"])
            .arg(path)
            .output()
            .context("failed to invoke `fsutil volume diskfree` for Gate G7")?;
        if !out.status.success() {
            bail!(
                "`fsutil volume diskfree` failed for {}: {}",
                path.display(),
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        if let Some((_, rhs)) = stdout.lines().next().and_then(|line| line.split_once(':')) {
            let digits: String = rhs
                .split('(')
                .next()
                .unwrap_or("")
                .chars()
                .filter(|c| c.is_ascii_digit())
                .collect();
            if let Ok(bytes) = digits.parse::<u64>() {
                return Ok(bytes);
            }
        }
        bail!("failed to parse `fsutil volume diskfree` output");
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        bail!("free disk space query unsupported on this target OS")
    }
}

/// Pure-Rust Howard Hinnant civil-from-days UTC ISO-8601 formatter (zero extra dependencies).
fn current_iso8601_utc() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_unix_utc(secs)
}

fn format_unix_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

fn host_coarse_os() -> (CoarseOs, CpuArch) {
    let family = if cfg!(target_os = "macos") {
        OsFamily::MacOs
    } else if cfg!(target_os = "windows") {
        OsFamily::Windows
    } else if cfg!(target_os = "linux") {
        OsFamily::Linux
    } else if cfg!(target_os = "android") {
        OsFamily::Android
    } else if cfg!(target_os = "ios") {
        OsFamily::Ios
    } else {
        OsFamily::Unknown
    };
    let arch = if cfg!(target_arch = "x86_64") {
        CpuArch::X86_64
    } else if cfg!(target_arch = "aarch64") {
        CpuArch::Arm64
    } else {
        CpuArch::Unknown
    };
    (CoarseOs::new(family, None), arch)
}

fn cli_diagnostics_snapshot(
    active_view: ActiveView,
    selected_mode: SelectedMode,
    fw_version: FirmwareDiagStatus,
    last_gate: LastGate,
    last_error_code: DiagnosticErrorCode,
    lsc_cached: bool,
) -> DiagnosticsSnapshot {
    let (os, arch) = host_coarse_os();
    DiagnosticsSnapshot {
        app_version: AppVersion::current(),
        os,
        arch,
        browser: CoarseBrowser::new(BrowserFamily::Cli, None),
        capabilities: DiagnosticCapabilities::default(),
        fw_version,
        active_view,
        selected_mode,
        last_gate,
        last_error_code,
        lsc_cached,
    }
}

#[cfg(test)]
mod cli_unit_tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn no_force_or_skip_backup_flag_exists_on_any_subcommand() {
        let cmd = Cli::command();
        for sub in cmd.get_subcommands() {
            for arg in sub.get_arguments() {
                if let Some(long) = arg.get_long() {
                    assert_ne!(
                        long,
                        "force",
                        "forbidden --force on subcommand {}",
                        sub.get_name()
                    );
                    assert!(
                        !long.contains("skip-backup") && !long.contains("no-backup"),
                        "forbidden backup-bypass flag --{long} on subcommand {}",
                        sub.get_name()
                    );
                }
            }
        }
    }

    #[test]
    fn required_subcommands_all_present() {
        let cmd = Cli::command();
        let names: Vec<&str> = cmd.get_subcommands().map(|s| s.get_name()).collect();
        for required in [
            "probe",
            "verify-fw",
            "trial",
            "backup",
            "stage",
            "install",
            "revert-stage",
            "raw2dng",
        ] {
            assert!(
                names.contains(&required),
                "missing required subcommand {required:?} (have {names:?})"
            );
        }
    }

    #[test]
    fn unix_utc_formatter_exact() {
        assert_eq!(format_unix_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_unix_utc(1_798_056_990), "2026-12-23T20:16:30Z");
    }

    #[test]
    fn parse_black_level_and_orientation_variants() {
        assert_eq!(parse_black_level_arg("256").unwrap(), [256, 256, 256, 256]);
        assert_eq!(
            parse_black_level_arg("255, 256, 257, 258").unwrap(),
            [255, 256, 257, 258]
        );
        assert!(parse_black_level_arg("256,256").is_err());
        assert_eq!(parse_orientation_arg("auto").unwrap(), None);
        assert_eq!(parse_orientation_arg("6").unwrap(), Some(6));
        assert!(parse_orientation_arg("0").is_err());
        assert!(parse_orientation_arg("9").is_err());
    }

    #[test]
    fn parse_df_pk_handles_spaces_in_filesystem_and_mountpoint() {
        let standard = "\
Filesystem     1024-blocks    Used Available Capacity Mounted on
/dev/disk2s1      62521344 1048576  61472768       2% /Volumes/Untitled
";
        assert_eq!(parse_df_pk_available_kib(standard).unwrap(), 61_472_768);

        let spaced_fs_and_mount = "\
Filesystem          1024-blocks   Used Available Capacity Mounted on
//host/My SD Card      31205376 524288  30681088       2% /Volumes/FUJI X HALF
";
        assert_eq!(
            parse_df_pk_available_kib(spaced_fs_and_mount).unwrap(),
            30_681_088
        );

        let dash_cap = "\
Filesystem 1024-blocks Used Available Capacity Mounted on
map auto_home 0 0 1048576 - /System/Volumes/Data/home
";
        assert_eq!(parse_df_pk_available_kib(dash_cap).unwrap(), 1_048_576);
        assert!(parse_df_pk_available_kib("Filesystem\n").is_err());
        assert!(parse_df_pk_available_kib("Filesystem\nbad line\n").is_err());
    }

    #[test]
    fn path2a_requires_explicit_unsafe_expert_rsvfww_flag() {
        assert!(ensure_path2a_expert_opt_in(InstallMode::Path2b, false).is_ok());
        let err = ensure_path2a_expert_opt_in(InstallMode::Path2a, false).unwrap_err();
        assert!(err.to_string().contains("--unsafe-expert-rsvfww"));
        assert!(ensure_path2a_expert_opt_in(InstallMode::Path2a, true).is_ok());
    }

    #[test]
    fn sd_root_case_insensitive_cleanup_and_clean_check() {
        let dir = std::env::temp_dir().join(format!(
            "x5_cli_sd_cleanup_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("enabletest.TXT"), b"1\n").unwrap();
        fs::write(dir.join("fpupdate.dat"), b"old").unwrap();
        fs::write(dir.join("FIRMWARE.BRN"), b"stale").unwrap();
        fs::write(dir.join("keep.txt"), b"ok").unwrap();

        assert!(ensure_sd_root_clean_for_recovery(&dir).is_err());
        let removed_r1_keep =
            remove_sd_root_files_case_insensitive(&dir, &[RECOVERY_BRN_FILENAME], None).unwrap();
        assert_eq!(removed_r1_keep, vec!["FIRMWARE.BRN"]);
        assert!(dir.join("enabletest.TXT").exists());
        assert!(ensure_sd_root_clean_for_recovery(&dir).is_err());

        let removed_r2 = remove_sd_root_files_case_insensitive(
            &dir,
            &[ENABLE_TEST_FILENAME, FPUPDATE_FILENAME],
            None,
        )
        .unwrap();
        assert_eq!(removed_r2, vec!["enabletest.TXT", "fpupdate.dat"]);
        assert!(ensure_sd_root_clean_for_recovery(&dir).is_ok());
        assert!(dir.join("keep.txt").exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
