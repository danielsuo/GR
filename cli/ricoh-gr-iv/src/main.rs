//! `ricoh-gr-iv` — clean-room, `#![forbid(unsafe_code)]` CLI for the Ricoh GR IV
//! (`KB636`, `v1.21`) deterministic `v1.21-gr4.1` custom-firmware patcher.
//!
//! Shares the exact same `gr_fw::targets::ricoh_gr4_cfw::release_v1` core as
//! `wasm/ricoh-gr-iv` (`https://libimg.github.io/camera/ricoh-gr-iv/`), so
//! native and in-browser builds produce byte-for-byte identical SHA-256 output.
//! Contains zero proprietary Ricoh firmware bytes and never bypasses mandatory
//! stock `v1.21` verification, backup creation, or `I1`–`I6` safety checks.

#![forbid(unsafe_code)]

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use gr_fw::targets::ricoh_gr::{sha256_hex, MAX_PACKED_LEN};
use gr_fw::targets::ricoh_gr4_cfw::constants::{GR4_PACKED_FILENAME, STOCK_V121_PACKED_SHA256};
use gr_fw::targets::ricoh_gr4_cfw::release_v1::{
    build_release_v1, build_stock_backup_zip, check_custom_flash_stage_allowed, diff_against_stock,
    inspect_firmware, pinned_patch_bundle, release_metadata, render_enable_cfg_and_readme,
    restore_stock_to_dir, verify_patch_bundle, verify_patched_release, AfReleaseBundle,
    CleanRoomPatchBundle, FirmwareKind, AFPACK_FILENAME, AFPACK_REPO_REL_PATH, AF_WEIGHTS_FILENAME,
    AF_WEIGHTS_REPO_REL_PATH, BUILD_RECEIPT_FILENAME, PATCH_BUNDLE_FILENAME,
    PINNED_PATCH_BUNDLE_JSON, RELEASE_CHANGELOG_MD, RELEASE_CHANGELOG_SUMMARY, RELEASE_VERSION,
};
use gr_fw::targets::ricoh_gr4_cfw::{
    parse_enable_cfg_strict, stage_enable_cfg_to_dir, CameraDrive, EnableConfig, PreflightInput,
    ENABLE_CFG_MAX_BYTES,
};
use serde::Serialize;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Maximum input file size accepted for firmware / backup ZIP reads (68 MiB).
const MAX_INPUT_BYTES: usize = MAX_PACKED_LEN + 4 * 1024 * 1024;
/// Maximum input file size accepted for `.patch.json` manifests (4 MiB).
const MAX_PATCH_JSON_BYTES: usize = 4 * 1024 * 1024;

#[derive(Parser, Debug)]
#[command(
    name = "ricoh-gr-iv",
    version = RELEASE_VERSION,
    about = "Clean-room deterministic patcher, verifier, ENABLE.CFG tool, and stock restore CLI for Ricoh GR IV v1.21"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Args, Debug, Clone)]
struct ArtifactArgs {
    /// Path to the pinned clean-room `ricoh-gr-iv-v1.21-gr4.1.afpack` bundle
    /// (auto-discovered beside the executable, cwd, or workspace root).
    #[arg(long)]
    af_pack: Option<PathBuf>,

    /// Path to the pinned self-trained `person_head_nano_v1.q7` weights
    /// (auto-discovered beside the executable, cwd, or workspace root).
    #[arg(long)]
    weights: Option<PathBuf>,
}

#[derive(Args, Debug, Clone, Copy)]
struct ToggleArgs {
    /// Master opt-in switch (`false` writes a Stage-0 100% stock dry-run config).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    enable: bool,

    /// Convenience alias for `--enable false` (Stage-0 first-boot stock dry-run).
    #[arg(long, default_value_t = false)]
    dry_run_cfg: bool,

    /// Enable Pillar 1: Updated Autofocus (`af=0|1`).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    af: bool,

    /// Enable Pillar 2: Instant UI On (`instant_ui=0|1`).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    instant_ui: bool,

    /// Enable Pillar 3: Extended Battery Life (`battery=0|1`).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    battery: bool,

    /// Enable Pillar 4: Wi-Fi & GR World Fixes (`wifi=0|1`).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    wifi: bool,
}

impl ToggleArgs {
    fn to_config(self) -> EnableConfig {
        EnableConfig {
            enable: self.enable && !self.dry_run_cfg,
            af: self.af,
            instant_ui: self.instant_ui,
            battery: self.battery,
            wifi: self.wifi,
        }
    }
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Inspect a firmware file (`fwdc248b.bin`, `gr4_v121.zip`, or backup `.zip`),
    /// or print supported `v1.21-gr4.1` release metadata with `--list-supported`.
    Inspect {
        /// Firmware or ZIP file to inspect.
        file: Option<PathBuf>,
        /// Print pinned `v1.21-gr4.1` release metadata without reading a file.
        #[arg(long)]
        list_supported: bool,
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Verify stock `v1.21`, save a mandatory verified stock backup ZIP, and
    /// deterministically build `v1.21-gr4.1` (`fwdc248b.bin`, `GR/ENABLE.CFG`,
    /// `GR/README.txt`, JSON receipt, and `.patch.json`).
    Build {
        /// Official stock `fwdc248b.bin`, `gr4_v121.zip`, or verified backup `.zip`.
        #[arg(long)]
        stock: PathBuf,
        /// Output directory for built artifacts (created if missing).
        #[arg(long)]
        out_dir: PathBuf,
        /// Optional explicit path for the mandatory verified stock backup ZIP
        /// (defaults to `<out-dir>/ricoh-gr-iv-v1.21-stock-backup.zip`).
        #[arg(long)]
        backup_out: Option<PathBuf>,
        #[command(flatten)]
        toggles: ToggleArgs,
        #[command(flatten)]
        artifacts: ArtifactArgs,
        /// Emit machine-readable JSON summary.
        #[arg(long)]
        json: bool,
    },

    /// Verify a patched `fwdc248b.bin` (against stock `v1.21` with full `I1`–`I6`
    /// audit), a clean-room `.patch.json` manifest, or a `GR/ENABLE.CFG` file.
    Verify {
        /// Official stock `fwdc248b.bin` / `gr4_v121.zip` (required with `--patched`).
        #[arg(long)]
        stock: Option<PathBuf>,
        /// Candidate patched `fwdc248b.bin` to audit against stock `v1.21`.
        #[arg(long)]
        patched: Option<PathBuf>,
        /// Clean-room `.patch.json` manifest to verify offline.
        #[arg(long)]
        patch_bundle: Option<PathBuf>,
        /// `GR/ENABLE.CFG` file to parse and CRC-32-verify strictly.
        #[arg(long)]
        enable_cfg: Option<PathBuf>,
        #[command(flatten)]
        artifacts: ArtifactArgs,
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Print the exact partition, hunk, and `INITFS` overlay diff between stock
    /// `v1.21` and a candidate patched `fwdc248b.bin`.
    Diff {
        /// Official stock `fwdc248b.bin` / `gr4_v121.zip`.
        #[arg(long)]
        stock: PathBuf,
        /// Candidate patched `fwdc248b.bin`.
        #[arg(long)]
        patched: PathBuf,
        #[command(flatten)]
        artifacts: ArtifactArgs,
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Export the inspectable zero-Ricoh-byte `ricoh-gr-iv-v1.21-gr4.1.patch.json`
    /// manifest (offline from the pinned verified bundle, or rebuilt live from
    /// `--stock`).
    ExportPatch {
        /// Output path (defaults to stdout when omitted).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Optional stock `fwdc248b.bin` to rebuild and audit the manifest live.
        #[arg(long)]
        stock: Option<PathBuf>,
        #[command(flatten)]
        artifacts: ArtifactArgs,
    },

    /// Generate a CRC-32-protected `GR/ENABLE.CFG` (and optional `GR/README.txt`)
    /// to switch pillars or Stage-0 dry-run without re-flashing.
    EnableCfg {
        /// Output directory (writes `ENABLE.CFG` and `README.txt` directly, or
        /// prints `ENABLE.CFG` to stdout when omitted).
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[command(flatten)]
        toggles: ToggleArgs,
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Stage `GR/ENABLE.CFG` and `GR/README.txt` onto a mounted removable
    /// microSD root (`C:\GR\`), preserving `DCIM/` and verifying SHA-256
    /// read-back. Direct `--firmware` staging remains gated by
    /// `CFW_FLASH_STAGE_ENABLED` pending on-camera Tier-0 `SYS_relc` validation.
    StageSd {
        /// Mounted removable microSD card root directory.
        #[arg(long)]
        sd: PathBuf,
        /// Optional custom `fwdc248b.bin` (refused while `CFW_FLASH_STAGE_ENABLED = false`).
        #[arg(long)]
        firmware: Option<PathBuf>,
        #[command(flatten)]
        toggles: ToggleArgs,
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// One-step stock `v1.21` restore: verify an official `fwdc248b.bin`,
    /// `gr4_v121.zip`, or stock backup `.zip`, copy `fwdc248b.bin` to the
    /// microSD root with SHA-256 read-back, and remove `GR/ENABLE.CFG` (keeping
    /// `DCIM/` untouched).
    RestoreStock {
        /// Official stock `fwdc248b.bin`, `gr4_v121.zip`, or verified backup `.zip`.
        #[arg(long)]
        stock: PathBuf,
        /// Mounted removable microSD card root directory.
        #[arg(long)]
        sd: PathBuf,
        /// Keep an existing `GR/ENABLE.CFG` instead of deleting it.
        #[arg(long, default_value_t = false)]
        keep_enable_cfg: bool,
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Print the stored versioned changelog (`changelogs/ricoh-gr-iv.md`).
    Changelog {
        /// Print only the concise summary stamped into `GR/README.txt` and receipts.
        #[arg(long)]
        summary: bool,
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
}

fn read_bounded(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    let f = fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut buf = Vec::new();
    f.take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("read {}", path.display()))?;
    if buf.len() > max_bytes {
        bail!(
            "{} exceeds maximum allowed size ({} B > {max_bytes} B)",
            path.display(),
            buf.len()
        );
    }
    Ok(buf)
}

fn write_synced_verified(path: &Path, bytes: &[u8]) -> Result<String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create directory {}", parent.display()))?;
        }
    }
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            bail!("refusing to overwrite symlink {}", path.display());
        }
    }
    let expected_sha = sha256_hex(bytes);
    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
            .with_context(|| format!("open {} for write", path.display()))?;
        f.write_all(bytes)
            .with_context(|| format!("write {}", path.display()))?;
        f.sync_all()
            .with_context(|| format!("sync {}", path.display()))?;
    }
    let readback = fs::read(path).with_context(|| format!("read back {}", path.display()))?;
    let actual_sha = sha256_hex(&readback);
    if actual_sha != expected_sha {
        bail!(
            "read-back SHA-256 mismatch for {}: expected {expected_sha}, got {actual_sha}",
            path.display()
        );
    }
    Ok(expected_sha)
}

fn resolve_artifact(
    explicit: Option<&Path>,
    filename: &str,
    repo_rel: &str,
    flag: &str,
) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(filename));
            for anc in dir.ancestors().take(5) {
                candidates.push(anc.join(repo_rel));
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join(filename));
        for anc in cwd.ancestors().take(5) {
            candidates.push(anc.join(repo_rel));
        }
    }
    for cand in &candidates {
        if cand.is_file() {
            return Ok(cand.clone());
        }
    }
    bail!("could not locate `{filename}`; pass `{flag} <path>` (repo path: `{repo_rel}`)")
}

fn load_af_bundle(args: &ArtifactArgs) -> Result<AfReleaseBundle> {
    let afpack = resolve_artifact(
        args.af_pack.as_deref(),
        AFPACK_FILENAME,
        AFPACK_REPO_REL_PATH,
        "--af-pack",
    )?;
    let weights = resolve_artifact(
        args.weights.as_deref(),
        AF_WEIGHTS_FILENAME,
        AF_WEIGHTS_REPO_REL_PATH,
        "--weights",
    )?;
    AfReleaseBundle::load_from_paths(&afpack, &weights).with_context(|| {
        format!(
            "verify AF artifacts ({}, {})",
            afpack.display(),
            weights.display()
        )
    })
}

fn print_json<T: Serialize + ?Sized>(val: &T) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(val)?);
    Ok(())
}

#[derive(Serialize)]
struct BuildCliSummary {
    release_version: String,
    stock_sha256: String,
    backup_zip_path: String,
    backup_zip_sha256: String,
    patched_path: String,
    patched_len: usize,
    patched_sha256: String,
    enable_cfg_path: String,
    enable_cfg_sha256: String,
    readme_path: String,
    receipt_path: String,
    patch_bundle_path: String,
    patch_bundle_sha256: String,
    fenced_partitions_identical: usize,
    fenced_firmware_files_verified: usize,
    all_invariants_passed: bool,
}

#[derive(Serialize)]
struct EnableCfgCliOutput {
    config_requested: EnableConfig,
    config_effective: EnableConfig,
    enable_cfg: String,
    enable_cfg_sha256: String,
    readme_sha256: String,
}

#[derive(Serialize)]
struct ChangelogCliOutput {
    release_version: &'static str,
    release_date: &'static str,
    path: &'static str,
    sha256: String,
    summary: &'static str,
    markdown: Option<&'static str>,
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect {
            file,
            list_supported,
            json,
        } => {
            if list_supported {
                let meta = release_metadata();
                if json {
                    print_json(&meta)?;
                } else {
                    println!(
                        "{} ({}) — {} ({})",
                        meta.camera_name, meta.camera_slug, meta.release_version, meta.release_date
                    );
                    println!(
                        "  Stock base:   {} v{} ({} B)",
                        meta.stock_filename, meta.stock_version, meta.stock_packed_len
                    );
                    println!("  Stock SHA256: {}", meta.stock_packed_sha256);
                    println!(
                        "  Patched:      {} B  SHA256 {}",
                        meta.patched_packed_len, meta.patched_packed_sha256
                    );
                    println!(
                        "  Fences:       {}/{} partitions byte-identical, 0/{} lib/firmware/* touched, {} hunks",
                        meta.fenced_partitions_count,
                        meta.total_partitions_count,
                        meta.fenced_firmware_count,
                        meta.expected_hunk_count
                    );
                }
                return Ok(());
            }
            let Some(path) = file else {
                bail!("provide a firmware <FILE> or pass --list-supported");
            };
            let data = read_bounded(&path, MAX_INPUT_BYTES)?;
            let info = inspect_firmware(&data);
            if json {
                print_json(&info)?;
            } else {
                println!("File:    {} ({} B)", path.display(), info.input_len);
                println!("SHA-256: {}", info.input_sha256);
                if let Some(ref psha) = info.packed_sha256 {
                    if psha != &info.input_sha256 {
                        println!("Inner:   {} ({} B)", psha, info.packed_len.unwrap_or(0));
                    }
                }
                println!("Kind:    {:?}", info.kind);
                println!("Status:  {}", info.message);
            }
            if info.kind == FirmwareKind::Rejected {
                bail!("{}", info.message);
            }
            Ok(())
        }

        Command::Build {
            stock,
            out_dir,
            backup_out,
            toggles,
            artifacts,
            json,
        } => {
            let stock_input = read_bounded(&stock, MAX_INPUT_BYTES)?;
            // Mandatory verified stock v1.21 backup written & read-back-verified BEFORE patching.
            let backup = build_stock_backup_zip(&stock_input)
                .context("verify stock v1.21 and create mandatory backup ZIP")?;
            let backup_path = backup_out.unwrap_or_else(|| out_dir.join(&backup.filename));
            let backup_zip_sha256 = write_synced_verified(&backup_path, &backup.bytes)?;

            let af = load_af_bundle(&artifacts)?;
            let cfg = toggles.to_config();
            let built = build_release_v1(&stock_input, &af, &cfg)
                .context("build and audit v1.21-gr4.1 firmware")?;

            let patched_path = out_dir.join(GR4_PACKED_FILENAME);
            let enable_cfg_path = out_dir.join("GR").join("ENABLE.CFG");
            let readme_path = out_dir.join("GR").join("README.txt");
            let receipt_path = out_dir.join(BUILD_RECEIPT_FILENAME);
            let patch_bundle_path = out_dir.join(PATCH_BUNDLE_FILENAME);

            let patched_sha256 = write_synced_verified(&patched_path, &built.packed)?;
            let enable_cfg_sha256 =
                write_synced_verified(&enable_cfg_path, built.enable_cfg_text.as_bytes())?;
            write_synced_verified(&readme_path, built.readme_text.as_bytes())?;
            let mut receipt_json = serde_json::to_string_pretty(&built.receipt)?;
            receipt_json.push('\n');
            write_synced_verified(&receipt_path, receipt_json.as_bytes())?;
            let patch_bundle_sha256 =
                write_synced_verified(&patch_bundle_path, built.patch_bundle_json.as_bytes())?;

            let summary = BuildCliSummary {
                release_version: built.receipt.release_version,
                stock_sha256: STOCK_V121_PACKED_SHA256.to_owned(),
                backup_zip_path: backup_path.display().to_string(),
                backup_zip_sha256,
                patched_path: patched_path.display().to_string(),
                patched_len: built.packed.len(),
                patched_sha256,
                enable_cfg_path: enable_cfg_path.display().to_string(),
                enable_cfg_sha256,
                readme_path: readme_path.display().to_string(),
                receipt_path: receipt_path.display().to_string(),
                patch_bundle_path: patch_bundle_path.display().to_string(),
                patch_bundle_sha256,
                fenced_partitions_identical: built.receipt.fenced_partitions_identical,
                fenced_firmware_files_verified: built.receipt.fenced_firmware_files_verified,
                all_invariants_passed: built.audit.all_passed,
            };
            if json {
                print_json(&summary)?;
            } else {
                println!(
                    "Built {} OK (I1-I6 passed, {}/13 partitions 0-diff, 0/{} lib/firmware/* touched)",
                    summary.release_version,
                    summary.fenced_partitions_identical,
                    summary.fenced_firmware_files_verified
                );
                println!(
                    "  Backup ZIP:   {} (sha256 {})",
                    summary.backup_zip_path, summary.backup_zip_sha256
                );
                println!(
                    "  Patched BIN:  {} ({} B, sha256 {})",
                    summary.patched_path, summary.patched_len, summary.patched_sha256
                );
                println!("  ENABLE.CFG:   {}", summary.enable_cfg_path);
                println!("  README.txt:   {}", summary.readme_path);
                println!("  Receipt:      {}", summary.receipt_path);
                println!("  Patch bundle: {}", summary.patch_bundle_path);
            }
            Ok(())
        }

        Command::Verify {
            stock,
            patched,
            patch_bundle,
            enable_cfg,
            artifacts,
            json,
        } => {
            if let Some(cfg_path) = enable_cfg {
                let raw = read_bounded(&cfg_path, ENABLE_CFG_MAX_BYTES)?;
                let parsed = parse_enable_cfg_strict(&raw)
                    .with_context(|| format!("verify {}", cfg_path.display()))?;
                if json {
                    print_json(&parsed)?;
                } else {
                    println!(
                        "ENABLE.CFG OK: enable={} af={} instant_ui={} battery={} wifi={}",
                        u8::from(parsed.enable),
                        u8::from(parsed.af),
                        u8::from(parsed.instant_ui),
                        u8::from(parsed.battery),
                        u8::from(parsed.wifi)
                    );
                }
                return Ok(());
            }
            if let Some(pb_path) = patch_bundle {
                let raw = read_bounded(&pb_path, MAX_PATCH_JSON_BYTES)?;
                let bundle: CleanRoomPatchBundle = serde_json::from_slice(&raw)
                    .with_context(|| format!("parse {}", pb_path.display()))?;
                verify_patch_bundle(&bundle)
                    .with_context(|| format!("verify {}", pb_path.display()))?;
                if json {
                    print_json(&bundle.audit)?;
                } else {
                    println!(
                        "Patch bundle OK: {} {} ({} hunks, {} caves, {} overlays, sha256 {})",
                        bundle.camera_slug,
                        bundle.release_version,
                        bundle.rtos_hunks.len(),
                        bundle.rtos_caves.len(),
                        bundle.initfs_overlays.len(),
                        bundle.patched_packed_sha256
                    );
                }
                return Ok(());
            }
            let (Some(stock_path), Some(patched_path)) = (stock, patched) else {
                bail!("pass --stock and --patched, or --patch-bundle, or --enable-cfg");
            };
            let stock_input = read_bounded(&stock_path, MAX_INPUT_BYTES)?;
            let candidate = read_bounded(&patched_path, MAX_PACKED_LEN)?;
            let af = load_af_bundle(&artifacts)?;
            let report = verify_patched_release(&stock_input, &candidate, &af)?;
            if json {
                print_json(&report.audit)?;
            } else {
                println!(
                    "Verified {} OK: {} B, sha256 {}, I1-I6 6/6, 11/13 fenced 0-diff, 0/{} lib/firmware/* touched",
                    report.release_version,
                    report.candidate_packed_len,
                    report.candidate_packed_sha256,
                    report.fenced_firmware_files_verified
                );
            }
            Ok(())
        }

        Command::Diff {
            stock,
            patched,
            artifacts,
            json,
        } => {
            let stock_input = read_bounded(&stock, MAX_INPUT_BYTES)?;
            let candidate = read_bounded(&patched, MAX_PACKED_LEN)?;
            let af = load_af_bundle(&artifacts)?;
            let report = diff_against_stock(&stock_input, &candidate, &af)?;
            if json {
                print_json(&report)?;
            } else {
                println!(
                    "Diff stock v1.21 ({} B) -> {} ({} B)",
                    report.stock_packed_len, report.release_version, report.candidate_packed_len
                );
                println!(
                    "Hunks: total={} (boot_gate={} af={} ui={} batt={} wifi={}), RTOS growth=+{} B, changed={} B",
                    report.hunk_counts.total,
                    report.hunk_counts.core_boot_gate,
                    report.hunk_counts.autofocus,
                    report.hunk_counts.instant_ui,
                    report.hunk_counts.battery,
                    report.hunk_counts.wifi,
                    report.rtos_growth_bytes,
                    report.rtos_changed_bytes
                );
                println!(
                    "{:<10} {:<6} {:>12} {:>12} {:>12}  SHA-256",
                    "PARTITION", "FENCED", "STOCK_B", "PATCHED_B", "DIFF_B"
                );
                for p in &report.partitions {
                    println!(
                        "{:<10} {:<6} {:>12} {:>12} {:>12}  {}",
                        p.kind,
                        if p.fenced { "yes" } else { "no" },
                        p.stock_payload_len,
                        p.payload_len,
                        p.diff_bytes,
                        p.sha256
                    );
                }
                println!(
                    "INITFS overlays: {} (0/{} lib/firmware/* touched)",
                    report.initfs_overlays.len(),
                    report.fenced_firmware_files_verified
                );
                for ov in &report.initfs_overlays {
                    println!(
                        "  {:<12} {:<44} {:>9} B  [{}]",
                        ov.op,
                        ov.path,
                        ov.output_len,
                        ov.pillars.join(",")
                    );
                }
            }
            Ok(())
        }

        Command::ExportPatch {
            out,
            stock,
            artifacts,
        } => {
            let payload = if let Some(stock_path) = stock {
                let stock_input = read_bounded(&stock_path, MAX_INPUT_BYTES)?;
                let af = load_af_bundle(&artifacts)?;
                let built = build_release_v1(&stock_input, &af, &EnableConfig::ALL_STOCK)?;
                built.patch_bundle_json
            } else {
                let _verified = pinned_patch_bundle()?;
                PINNED_PATCH_BUNDLE_JSON.to_owned()
            };
            if let Some(out_path) = out {
                let sha = write_synced_verified(&out_path, payload.as_bytes())?;
                println!(
                    "Exported {} ({} B, sha256 {sha})",
                    out_path.display(),
                    payload.len()
                );
            } else {
                print!("{payload}");
            }
            Ok(())
        }

        Command::EnableCfg {
            out_dir,
            toggles,
            json,
        } => {
            let cfg = toggles.to_config();
            let (cfg_text, readme_text) = render_enable_cfg_and_readme(&cfg)?;
            if let Some(dir) = out_dir {
                write_synced_verified(&dir.join("ENABLE.CFG"), cfg_text.as_bytes())?;
                write_synced_verified(&dir.join("README.txt"), readme_text.as_bytes())?;
            }
            if json {
                print_json(&EnableCfgCliOutput {
                    config_requested: cfg,
                    config_effective: cfg.effective(),
                    enable_cfg_sha256: sha256_hex(cfg_text.as_bytes()),
                    readme_sha256: sha256_hex(readme_text.as_bytes()),
                    enable_cfg: cfg_text,
                })?;
            } else {
                print!("{cfg_text}");
            }
            Ok(())
        }

        Command::StageSd {
            sd,
            firmware,
            toggles,
            json,
        } => {
            if let Some(fw_path) = firmware {
                let input = PreflightInput {
                    audit: None,
                    live_model_id: None,
                    live_version_word: None,
                    live_build_revision: None,
                    user_confirmed_model: false,
                    tier0_ram_trial_passed: false,
                    silicon_relc_decoded_sha256: None,
                    tier1_backup_verified: false,
                    sd_readback_sha256: None,
                    battery_percent: 0,
                    sd_free_bytes: 0,
                    power_loss_risk_acknowledged: false,
                    cold_emulation_passed: false,
                    sd_root_entries: Vec::new(),
                    sd_has_enable_cfg: false,
                };
                check_custom_flash_stage_allowed(&input).with_context(|| {
                    format!(
                        "refusing automated SD-root staging of {} (use `build` and verify G1-G8 manually)",
                        fw_path.display()
                    )
                })?;
            }
            let cfg = toggles.to_config();
            let receipt = stage_enable_cfg_to_dir(&sd, CameraDrive::MicroSdC, &cfg)?;
            if json {
                print_json(&receipt)?;
            } else {
                let eff = receipt.plan.effective_config;
                println!(
                    "Staged GR/ENABLE.CFG & GR/README.txt to {} (readback OK, DCIM untouched={})",
                    sd.display(),
                    receipt.plan.dcim_present_and_untouched
                );
                println!(
                    "  Effective: enable={} af={} instant_ui={} battery={} wifi={}",
                    u8::from(eff.enable),
                    u8::from(eff.af),
                    u8::from(eff.instant_ui),
                    u8::from(eff.battery),
                    u8::from(eff.wifi)
                );
            }
            Ok(())
        }

        Command::RestoreStock {
            stock,
            sd,
            keep_enable_cfg,
            json,
        } => {
            let stock_input = read_bounded(&stock, MAX_INPUT_BYTES)?;
            let receipt = restore_stock_to_dir(&stock_input, &sd, !keep_enable_cfg)?;
            if json {
                print_json(&receipt)?;
            } else {
                println!(
                    "Restored stock v1.21 {} to {} ({} B, sha256 {}, readback OK, removed_enable_cfg={})",
                    receipt.firmware_filename,
                    sd.display(),
                    receipt.bytes_written,
                    receipt.sha256,
                    receipt.removed_enable_cfg
                );
                println!("Next: insert microSD, power on holding MENU+Power (>= 80% battery), confirm update.");
            }
            Ok(())
        }

        Command::Changelog { summary, json } => {
            let meta = release_metadata();
            if json {
                print_json(&ChangelogCliOutput {
                    release_version: meta.release_version,
                    release_date: meta.release_date,
                    path: "changelogs/ricoh-gr-iv.md",
                    sha256: sha256_hex(RELEASE_CHANGELOG_MD.as_bytes()),
                    summary: RELEASE_CHANGELOG_SUMMARY,
                    markdown: (!summary).then_some(RELEASE_CHANGELOG_MD),
                })?;
            } else if summary {
                println!("{RELEASE_CHANGELOG_SUMMARY}");
            } else {
                print!("{RELEASE_CHANGELOG_MD}");
            }
            Ok(())
        }
    }
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err:#}");
        std::process::exit(1);
    }
}
