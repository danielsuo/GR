//! `gr` — multi-camera local CLI for `https://libimg.github.io/camera/`, sharing 100%
//! of its target catalog, read-only firmware inspection, verification,
//! zero-flash safety fences, stock backup, and reversible SD staging logic with
//! `gr-fw` and `gr-wasm`.

#![forbid(unsafe_code)]

use clap::{Parser, Subcommand, ValueEnum};
use gr_fw::{
    apply_patch_manifest_in_ram, build_stage_a_zip, build_stock_backup_zip, check_sd_root_clean,
    ensure_target_capability, gate_target_capability_for_input, inspect_firmware_bytes,
    is_root_firmware_filename, list_zip_entries, looks_like_zip, plan_sd_cleanup,
    release_for_model, request_flash_build, resolve_target_or_err, run_fence_self_test, sha256_hex,
    stage_trial_pack_for_target, target_for_ricoh_model, validate_rel_path, verify_firmware_input,
    verify_readback_digest, verify_stock_backup_zip, CameraModel, CameraTargetDescriptor,
    FlashBuildRequest, FocusLimiterPreset, HybridAfProfile, InstallerError, PatchManifest,
    ReadbackReceipt, SdRootEntry, StageAConfig, StageAManifest, StageARequest, TargetCapability,
    VendorId, APP_VERSION, BACKUP_MANIFEST_FILENAME, CAMERA_TARGETS, FLASH_INSTALL_ENABLED,
    STAGE_A_MANIFEST_SCHEMA, SUPPORTED_RELEASES,
};
use serde::Serialize;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ModelArg {
    Gr3,
    Gr3x,
    Gr4,
}

impl From<ModelArg> for CameraModel {
    fn from(m: ModelArg) -> Self {
        match m {
            ModelArg::Gr3 => Self::Kb588,
            ModelArg::Gr3x => Self::Kb609,
            ModelArg::Gr4 => Self::Kb636,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum FocusLimiterArg {
    Off,
    Street,
    Portrait,
    Mid,
}

impl From<FocusLimiterArg> for FocusLimiterPreset {
    fn from(v: FocusLimiterArg) -> Self {
        match v {
            FocusLimiterArg::Off => Self::Off,
            FocusLimiterArg::Street => Self::Street08mInf,
            FocusLimiterArg::Portrait => Self::Portrait05m3m,
            FocusLimiterArg::Mid => Self::Mid15mInf,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum AfProfileArg {
    Balanced,
    ZeroWobble,
    StockCompare,
}

impl From<AfProfileArg> for HybridAfProfile {
    fn from(v: AfProfileArg) -> Self {
        match v {
            AfProfileArg::Balanced => Self::Balanced,
            AfProfileArg::ZeroWobble => Self::ZeroWobble,
            AfProfileArg::StockCompare => Self::StockCompare,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "gr",
    version = APP_VERSION,
    about = "Multi-camera zero-flash firmware inspector, verifier, stock backup & reversible SD stager"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// List registered multi-vendor camera body and lens targets, capability tiers, and zero-flash safety policies.
    Targets {
        /// Optional vendor filter (`ricoh`, `panasonic`, `fujifilm`).
        #[arg(long)]
        vendor: Option<String>,
        /// Optional single target slug or legacy alias (`ricoh-gr-iv`, `gr4`, `panasonic-gm1`, `panasonic-h-fs12032`, `fujifilm-x100vi`, ...).
        #[arg(long)]
        target: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Read-only multi-vendor firmware inspection (Ricoh GR, Panasonic Lumix .bin/.lin, Fujifilm X .DAT, and .zip).
    Inspect {
        firmware: PathBuf,
        /// Optional target slug or legacy alias; omit to auto-detect from header/filename.
        #[arg(long)]
        target: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// List pinned official Ricoh GR firmware releases and safety-gate status.
    ListSupported {
        #[arg(long)]
        json: bool,
    },
    /// Inspect and validate camera-agnostic AF `CameraProfile` presets or `af/profiles/*.toml` files.
    Profiles {
        /// Built-in preset id (e.g. `ricoh_gr4`, `fuji_x100vi`, `ref_ff_dualpixel`) or path to a `.toml` profile; omit to list all built-in profiles.
        #[arg(long)]
        camera: Option<String>,
        /// Optional zoom focal length override in mm for interchangeable/zoom profiles.
        #[arg(long)]
        zoom_mm: Option<f64>,
        #[arg(long)]
        json: bool,
    },
    /// Verify a firmware package against a pinned `container_verify_and_ram_trial` release.
    Verify {
        firmware: PathBuf,
        #[arg(long, value_enum, conflicts_with = "target")]
        model: Option<ModelArg>,
        /// Optional registered target slug (e.g. `ricoh-gr-iv`, `gr4`); fails closed on read-only/tether-only targets.
        #[arg(long, conflicts_with = "model")]
        target: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Create a verified off-card stock firmware backup .zip (with readback check).
    Backup {
        firmware: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, value_enum, conflicts_with = "target")]
        model: Option<ModelArg>,
        /// Optional registered target slug; fails closed on targets without stock-backup verification.
        #[arg(long, conflicts_with = "model")]
        target: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Verify an existing gr-backup-*.zip archive against the official registry.
    VerifyBackup {
        backup: PathBuf,
        #[arg(long, value_enum, conflicts_with = "target")]
        model: Option<ModelArg>,
        /// Optional registered target slug; fails closed on targets without stock-backup verification.
        #[arg(long, conflicts_with = "model")]
        target: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Stage a non-destructive Stage A SD trial pack (gated to `container_verify_and_ram_trial` targets).
    StageTrial {
        firmware: PathBuf,
        #[arg(long, required_unless_present = "out_zip", conflicts_with = "out_zip")]
        sd: Option<PathBuf>,
        #[arg(long, required_unless_present = "sd", conflicts_with = "sd")]
        out_zip: Option<PathBuf>,
        #[arg(long, value_enum, conflicts_with = "target")]
        model: Option<ModelArg>,
        /// Optional registered target slug (e.g. `ricoh-gr-iv`, `gr4`); fails closed on read-only/tether-only targets.
        #[arg(long, conflicts_with = "model")]
        target: Option<String>,
        #[arg(long)]
        backup: Option<PathBuf>,
        #[arg(long)]
        include_stock_backup: bool,
        #[arg(long, value_enum, default_value = "street")]
        focus_limiter: FocusLimiterArg,
        #[arg(long, value_enum, default_value = "balanced")]
        af_profile: AfProfileArg,
        #[arg(long)]
        no_smart_snap: bool,
        #[arg(long)]
        no_telemetry_af: bool,
        #[arg(long)]
        telemetry_wifi: bool,
        #[arg(long)]
        telemetry_power: bool,
        #[arg(long)]
        clean_existing: bool,
        #[arg(long)]
        json: bool,
    },
    /// Re-read and SHA-256-verify a staged SD card (GR/manifest.json and any root fwdc*.bin).
    VerifySd {
        sd: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Validate and dry-run a gr-patch-manifest/v1 in RAM (never writes a flashable file).
    PatchDryRun {
        firmware: PathBuf,
        #[arg(long)]
        manifest: Option<PathBuf>,
        #[arg(long, value_enum, conflicts_with = "target")]
        model: Option<ModelArg>,
        /// Optional registered target slug; fails closed on read-only/tether-only targets.
        #[arg(long, conflicts_with = "model")]
        target: Option<String>,
        #[arg(long)]
        fence_self_test: bool,
        #[arg(long)]
        json: bool,
    },
    /// Attempt flash promotion (requires verified backup, battery >= 80%, --ack-risk;
    /// unconditionally gated off across all vendors by zero-flash safety policy).
    BuildFlash {
        firmware: PathBuf,
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        backup: Option<PathBuf>,
        #[arg(long)]
        target: Option<String>,
        #[arg(long, default_value_t = 0)]
        battery: u8,
        #[arg(long)]
        ack_risk: bool,
    },
    /// Stage unmodified official stock firmware to the SD root for factory restore (Ricoh GR only).
    RestoreStage {
        /// Official Ricoh .zip, fwdc*.bin, or verified gr-backup-*.zip.
        source: PathBuf,
        #[arg(long)]
        sd: PathBuf,
        #[arg(long, value_enum, conflicts_with = "target")]
        model: Option<ModelArg>,
        /// Optional registered target slug; fails closed on read-only/tether-only targets.
        #[arg(long, conflicts_with = "model")]
        target: Option<String>,
        #[arg(long)]
        remove_backup: bool,
        #[arg(long)]
        json: bool,
    },
    /// Remove managed GR staging files (root fwdc*.bin, GR/, optional GR_BACKUP/).
    /// Never touches DCIM/ or user files.
    CleanSd {
        sd: PathBuf,
        #[arg(long)]
        remove_backup: bool,
        #[arg(long)]
        json: bool,
    },
}

fn utc_now_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // Howard Hinnant civil-from-days conversion (UTC, no external date crate).
    let days = (secs / 86_400) as i64;
    let sod = secs % 86_400;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!(
        "{year:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        sod / 3600,
        (sod % 3600) / 60,
        sod % 60
    )
}

fn read_bytes(path: &Path) -> Result<Vec<u8>, InstallerError> {
    let file = File::open(path)
        .map_err(|e| InstallerError::Io(format!("reading {}: {e}", path.display())))?;
    let max_bytes = gr_fw::MAX_UNPACKED_LEN;
    let initial_cap = match file.metadata() {
        Ok(meta) => {
            if meta.len() > max_bytes as u64 {
                return Err(InstallerError::SizeMismatch {
                    component: "firmware input",
                    expected: max_bytes,
                    actual: usize::try_from(meta.len()).unwrap_or(usize::MAX),
                });
            }
            usize::try_from(meta.len()).unwrap_or(0)
        }
        Err(_) => 0,
    };
    let mut buf = Vec::with_capacity(initial_cap);
    let read_limit = (max_bytes as u64).saturating_add(1);
    file.take(read_limit)
        .read_to_end(&mut buf)
        .map_err(|e| InstallerError::Io(format!("reading {}: {e}", path.display())))?;
    if buf.len() > max_bytes {
        return Err(InstallerError::SizeMismatch {
            component: "firmware input",
            expected: max_bytes,
            actual: buf.len(),
        });
    }
    Ok(buf)
}

fn filename_hint(path: &Path) -> Option<&str> {
    path.file_name().and_then(|n| n.to_str())
}

fn write_and_readback(
    root: &Path,
    rel_path: &str,
    bytes: &[u8],
    expected_sha256: &str,
) -> Result<ReadbackReceipt, InstallerError> {
    validate_rel_path(rel_path)?;
    let dest = root.join(rel_path);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| InstallerError::Io(format!("creating {}: {e}", parent.display())))?;
    }
    {
        let mut f = File::create(&dest)
            .map_err(|e| InstallerError::Io(format!("creating {}: {e}", dest.display())))?;
        f.write_all(bytes)
            .map_err(|e| InstallerError::Io(format!("writing {}: {e}", dest.display())))?;
        f.sync_all()
            .map_err(|e| InstallerError::Io(format!("syncing {}: {e}", dest.display())))?;
    }
    let fresh = read_bytes(&dest)?;
    verify_readback_digest(
        rel_path,
        bytes.len() as u64,
        expected_sha256,
        fresh.len() as u64,
        &sha256_hex(&fresh),
    )
}

fn write_file_checked(path: &Path, bytes: &[u8], expected_sha: &str) -> Result<(), InstallerError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| InstallerError::Io(format!("creating {}: {e}", parent.display())))?;
    }
    {
        let mut f = File::create(path)
            .map_err(|e| InstallerError::Io(format!("creating {}: {e}", path.display())))?;
        f.write_all(bytes)
            .map_err(|e| InstallerError::Io(format!("writing {}: {e}", path.display())))?;
        f.sync_all()
            .map_err(|e| InstallerError::Io(format!("syncing {}: {e}", path.display())))?;
    }
    let fresh = read_bytes(path)?;
    let label = filename_hint(path).unwrap_or("output.zip");
    verify_readback_digest(
        label,
        bytes.len() as u64,
        expected_sha,
        fresh.len() as u64,
        &sha256_hex(&fresh),
    )?;
    Ok(())
}

fn read_sd_root_entries(sd: &Path) -> Result<Vec<SdRootEntry>, InstallerError> {
    if !sd.is_dir() {
        return Err(InstallerError::Io(format!(
            "SD path is not an existing directory: {}",
            sd.display()
        )));
    }
    let mut entries = Vec::new();
    for item in fs::read_dir(sd)
        .map_err(|e| InstallerError::Io(format!("listing {}: {e}", sd.display())))?
    {
        let item = item.map_err(|e| InstallerError::Io(e.to_string()))?;
        let ft = item
            .file_type()
            .map_err(|e| InstallerError::Io(e.to_string()))?;
        let name = item.file_name().to_string_lossy().into_owned();
        entries.push(SdRootEntry {
            name,
            is_dir: ft.is_dir(),
        });
    }
    Ok(entries)
}

fn apply_cleanup(sd: &Path, remove_backup: bool) -> Result<gr_fw::SdCleanupPlan, InstallerError> {
    let entries = read_sd_root_entries(sd)?;
    let plan = plan_sd_cleanup(&entries, remove_backup);
    for file in &plan.remove_files {
        let p = sd.join(file);
        fs::remove_file(&p)
            .map_err(|e| InstallerError::Io(format!("removing {}: {e}", p.display())))?;
    }
    for dir in &plan.remove_dirs {
        let p = sd.join(dir);
        fs::remove_dir_all(&p)
            .map_err(|e| InstallerError::Io(format!("removing {}: {e}", p.display())))?;
    }
    Ok(plan)
}

fn print_json<T: Serialize>(value: &T) -> Result<(), InstallerError> {
    let s = serde_json::to_string_pretty(value)
        .map_err(|e| InstallerError::DiagnosticsInvalid(e.to_string()))?;
    println!("{s}");
    Ok(())
}

enum CliError {
    Installer(InstallerError),
    Profile(String),
}

impl CliError {
    fn diagnostic_code(&self) -> &'static str {
        match self {
            Self::Installer(e) => e.diagnostic_code().as_str(),
            Self::Profile(_) => "camera_profile_invalid",
        }
    }
}

impl std::fmt::Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Installer(e) => e.fmt(f),
            Self::Profile(msg) => f.write_str(msg),
        }
    }
}

impl From<InstallerError> for CliError {
    fn from(e: InstallerError) -> Self {
        Self::Installer(e)
    }
}

fn enabled_capabilities(target: &CameraTargetDescriptor) -> Vec<&'static str> {
    TargetCapability::ALL
        .iter()
        .copied()
        .filter(|&cap| target.supports(cap))
        .map(TargetCapability::as_str)
        .collect()
}

fn gate_ricoh_operation(
    model: Option<ModelArg>,
    target: Option<&str>,
    file_name: Option<&str>,
    data: &[u8],
    capability: TargetCapability,
) -> Result<Option<CameraModel>, InstallerError> {
    if let Some(m) = model {
        let ricoh_model: CameraModel = m.into();
        ensure_target_capability(target_for_ricoh_model(ricoh_model), capability)?;
        return Ok(Some(ricoh_model));
    }
    gate_target_capability_for_input(target, file_name, data, capability)
}

fn filter_targets(
    vendor: Option<&str>,
    target: Option<&str>,
) -> Result<Vec<&'static CameraTargetDescriptor>, InstallerError> {
    let vendor_filter = match vendor.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => Some(VendorId::parse(raw).ok_or_else(|| {
            InstallerError::UnknownTarget(format!(
                "unknown vendor `{raw}` (expected `ricoh`, `panasonic`, or `fujifilm`)"
            ))
        })?),
        None => None,
    };
    let single = match target.map(str::trim).filter(|s| !s.is_empty()) {
        Some(slug) => Some(resolve_target_or_err(slug)?),
        None => None,
    };
    let mut out: Vec<&'static CameraTargetDescriptor> = match single {
        Some(t) => vec![t],
        None => CAMERA_TARGETS.iter().collect(),
    };
    if let Some(vf) = vendor_filter {
        out.retain(|t| t.vendor == vf);
    }
    Ok(out)
}

fn print_targets_plain(targets: &[&'static CameraTargetDescriptor]) {
    println!(
        "gr {APP_VERSION} — {} registered target(s) (flash_install_enabled={FLASH_INSTALL_ENABLED})",
        targets.len()
    );
    for t in targets {
        let caps = enabled_capabilities(t);
        println!(
            "  {:<21} [{}] {} ({}, mount: {})",
            t.slug,
            t.vendor.display_name(),
            t.display_name,
            t.kind,
            t.mount
        );
        println!(
            "    aliases     : {}",
            if t.aliases.is_empty() {
                "-".to_owned()
            } else {
                t.aliases.join(", ")
            }
        );
        println!(
            "    hardware    : {} [cpu={}, os={}]",
            t.hardware_summary, t.cpu_arch, t.os_kind
        );
        println!(
            "    tier        : {}{}",
            t.support_tier,
            match t.pinned_firmware_version {
                Some(v) => format!(" (pinned v{v})"),
                None => String::new(),
            }
        );
        println!(
            "    capabilities: {} (flash_write={})",
            caps.join(", "),
            t.capabilities.flash_write
        );
        println!(
            "    zero-flash  : flash_write_allowed={}, nvram_write_allowed={}, power_cycle_restores_stock={}, updater_globs=[{}], fenced=[{}], blocked_devices={} prefix(es), blocked_modes=[{}]",
            t.safety_policy.flash_write_allowed,
            t.safety_policy.persistent_nvram_write_allowed,
            t.safety_policy.power_cycle_restores_stock,
            t.safety_policy.blocked_updater_globs.join(", "),
            t.safety_policy.fenced_partitions.join(", "),
            t.safety_policy.blocked_device_nodes.len(),
            t.safety_policy.blocked_service_modes.join(", "),
        );
        println!(
            "    invariant   : {}",
            t.safety_policy.power_cycle_invariant
        );
    }
}

fn print_inspection_plain(rep: &gr_fw::MultiCameraInspection) {
    let slug = rep.target_slug.as_deref().unwrap_or("unpinned");
    println!(
        "INSPECT [{}]: {} ({}, vendor={}, format={})",
        serde_json::to_value(rep.status)
            .ok()
            .and_then(|v| v.as_str().map(str::to_owned))
            .unwrap_or_else(|| "inspected".to_owned()),
        rep.display_name,
        slug,
        rep.vendor,
        rep.format_classification
    );
    if let (Some(ref entry), Some(ref zsha)) = (&rep.archive_entry_name, &rep.archive_sha256) {
        println!("  archive   : entry={entry} zip_sha256={zsha}");
    }
    let st = &rep.structure;
    println!(
        "  payload   : {} B (align4={}, align16={}, align512={}, align4096={}) sha256={}",
        st.size_bytes, st.aligned_4, st.aligned_16, st.aligned_512, st.aligned_4096, st.sha256
    );
    println!(
        "  bytes     : head16={} distinct={}/256 nonzero={:.4} zero={} ff={}",
        st.leading_16_hex,
        st.distinct_byte_values,
        st.nonzero_ratio,
        st.zero_byte_count,
        st.ff_byte_count
    );
    let e = &st.entropy;
    println!(
        "  entropy   : overall={:.4} b/B ({}x{}B windows: min={:.4}, mean={:.4}, max={:.4}, high={}/{}, low={}/{}, sections={})",
        e.overall_bits_per_byte,
        e.window_count,
        e.window_size_bytes,
        e.min_window_bits_per_byte,
        e.mean_window_bits_per_byte,
        e.max_window_bits_per_byte,
        e.high_entropy_windows,
        e.window_count,
        e.low_entropy_windows,
        e.window_count,
        st.sections.len()
    );
    if !st.header_ascii_preview.is_empty() {
        let preview: Vec<String> = st
            .header_ascii_preview
            .iter()
            .map(|tok| format!("+0x{:02x}:{:?}", tok.offset_bytes, tok.text))
            .collect();
        println!("  ascii_hdr : {}", preview.join(", "));
    }
    let sf = &rep.safety;
    println!(
        "  safety    : tier={} flash_write_allowed={} trial_staging_allowed={} sd_root_updater_blocked={} power_cycle_restores_stock={}",
        sf.support_tier,
        sf.flash_write_allowed,
        sf.trial_staging_allowed,
        sf.updater_filename_blocked_from_sd_root,
        sf.power_cycle_restores_stock
    );
    println!("  provenance: {}", rep.analysis_provenance);
}

fn run(cli: Cli) -> Result<(), CliError> {
    match cli.command {
        Command::Targets {
            vendor,
            target,
            json,
        } => {
            let targets = filter_targets(vendor.as_deref(), target.as_deref())?;
            if json {
                print_json(&serde_json::json!({
                    "app_version": APP_VERSION,
                    "flash_install_enabled": FLASH_INSTALL_ENABLED,
                    "target_count": targets.len(),
                    "targets": targets,
                }))?;
            } else {
                print_targets_plain(&targets);
            }
        }
        Command::Inspect {
            firmware,
            target,
            json,
        } => {
            if let Some(ref slug) = target {
                let desc = resolve_target_or_err(slug)?;
                ensure_target_capability(desc, TargetCapability::ContainerInspect)?;
            }
            let data = read_bytes(&firmware)?;
            let report =
                inspect_firmware_bytes(target.as_deref(), filename_hint(&firmware), &data)?;
            if json {
                print_json(&report)?;
            } else {
                print_inspection_plain(&report);
            }
        }
        Command::ListSupported { json } => {
            if json {
                print_json(&serde_json::json!({
                    "app_version": APP_VERSION,
                    "flash_install_enabled": FLASH_INSTALL_ENABLED,
                    "releases": SUPPORTED_RELEASES,
                }))?;
            } else {
                println!("gr {APP_VERSION} (flash_install_enabled={FLASH_INSTALL_ENABLED})");
                for r in &SUPPORTED_RELEASES {
                    println!(
                        "  {:<7} ({}) v{}  {} / {}  {}  {}  sha256={}",
                        r.display_name,
                        r.model_code,
                        r.version,
                        r.zip_filename,
                        r.packed_filename,
                        r.card_kind,
                        r.battery_model,
                        r.packed_sha256
                    );
                }
            }
        }
        Command::Profiles {
            camera,
            zoom_mm,
            json,
        } => {
            let resolve = |spec: &str| -> Result<gr_af_core::CameraProfile, String> {
                let p = Path::new(spec);
                let profile = if spec.ends_with(".toml") || p.is_file() {
                    let raw = fs::read_to_string(p)
                        .map_err(|e| format!("failed to read camera profile {spec}: {e}"))?;
                    let parsed: gr_af_core::CameraProfile = toml::from_str(&raw)
                        .map_err(|e| format!("invalid camera profile TOML {spec}: {e}"))?;
                    parsed
                        .validate()
                        .map_err(|e| format!("invalid camera profile {spec}: {e}"))?;
                    parsed
                } else {
                    *gr_af_core::profiles::by_id_or_alias(spec).ok_or_else(|| {
                        let known: Vec<&str> = gr_af_core::profiles::ALL
                            .iter()
                            .map(|c| c.id.as_str())
                            .collect();
                        format!(
                            "unknown camera profile '{spec}' (expected a .toml path or one of: {})",
                            known.join(", ")
                        )
                    })?
                };
                match zoom_mm {
                    Some(fl) => profile.with_zoom_mm(fl).map_err(|e| {
                        format!("invalid --zoom-mm {fl} for {}: {e}", profile.id.as_str())
                    }),
                    None => Ok(profile),
                }
            };
            match camera {
                Some(spec) => {
                    let p = resolve(&spec).map_err(CliError::Profile)?;
                    if json {
                        print_json(&p)?;
                    } else {
                        println!(
                            "{} ({}) — f={:.1} mm F/{:.1}–{:.1}, sensor={:.1}x{:.1} mm ({:.2} um), crit_coc={:.2} um, lash={:.2} steps, pdaf={}",
                            p.display_name.as_str(),
                            p.id.as_str(),
                            p.lens.focal_length_mm,
                            p.lens.min_f_number,
                            p.lens.max_f_number,
                            p.sensor().width_mm,
                            p.sensor().height_mm,
                            p.sensor().pixel_pitch_um,
                            p.lens.coc_limit_um,
                            p.actuator().backlash_steps,
                            !matches!(p.phase_detect(), gr_af_core::PhaseDetectSpec::None),
                        );
                    }
                }
                None => {
                    if zoom_mm.is_some() {
                        return Err(CliError::Profile(
                            "--zoom-mm requires --camera <preset|path.toml>".to_string(),
                        ));
                    }
                    if json {
                        print_json(&gr_af_core::profiles::ALL)?;
                    } else {
                        for p in gr_af_core::profiles::ALL {
                            println!(
                                "  {:<24} {:<36} f={:>4.1}mm F/{:<3.1} pitch={:.2}um coc={:.1}um lash={:.1}st",
                                p.id.as_str(),
                                p.display_name.as_str(),
                                p.lens.focal_length_mm,
                                p.lens.min_f_number,
                                p.sensor().pixel_pitch_um,
                                p.lens.coc_limit_um,
                                p.actuator().backlash_steps,
                            );
                        }
                    }
                }
            }
        }
        Command::Verify {
            firmware,
            model,
            target,
            json,
        } => {
            let expected = match (model, target.as_deref()) {
                (Some(m), _) => {
                    let rm: CameraModel = m.into();
                    ensure_target_capability(
                        target_for_ricoh_model(rm),
                        TargetCapability::ContainerVerify,
                    )?;
                    Some(rm)
                }
                (None, Some(slug)) => {
                    let desc = resolve_target_or_err(slug)?;
                    ensure_target_capability(desc, TargetCapability::ContainerVerify)?;
                    desc.ricoh_model
                }
                (None, None) => None,
            };
            let data = read_bytes(&firmware)?;
            let verified = verify_firmware_input(&data, filename_hint(&firmware), expected)?;
            let r = &verified.report;
            if json {
                print_json(r)?;
            } else {
                println!(
                    "VERIFIED: Ricoh {} ({}) v{} ({}) — {} partitions, {}/8 fenced present (all verified)",
                    r.display_name,
                    r.model_code,
                    r.version,
                    r.internal_version,
                    r.partitions.len(),
                    r.fence.present_fenced_tags.len()
                );
                println!(
                    "  packed  : {} ({} B) {}",
                    r.packed_filename, r.packed_len, r.packed_sha256
                );
                println!(
                    "  unpacked: {} B {} (tail {}, sum32=0)",
                    r.unpacked_len, r.unpacked_sha256, r.unpacked_trailing_checksum_hex
                );
                println!("  covers  : {}", r.applicable_models);
            }
        }
        Command::Backup {
            firmware,
            out,
            model,
            target,
            json,
        } => {
            if let Some(ref slug) = target {
                let desc = resolve_target_or_err(slug)?;
                ensure_target_capability(desc, TargetCapability::StockBackupArchive)?;
            }
            let data = read_bytes(&firmware)?;
            let expected = gate_ricoh_operation(
                model,
                target.as_deref(),
                filename_hint(&firmware),
                &data,
                TargetCapability::StockBackupArchive,
            )?;
            let verified = verify_firmware_input(&data, filename_hint(&firmware), expected)?;
            let packed = verified.packed_bytes.as_deref().ok_or_else(|| {
                InstallerError::BackupInvalid(
                    "stock backup requires the official .zip or fwdc*.bin (not an unpacked stream)"
                        .to_owned(),
                )
            })?;
            let (zip_bytes, receipt) =
                build_stock_backup_zip(&verified.report, packed, &utc_now_iso8601())?;
            write_file_checked(&out, &zip_bytes, &receipt.zip_sha256)?;
            if json {
                print_json(&receipt)?;
            } else {
                println!(
                    "BACKUP OK: {} ({} B, sha256={})",
                    out.display(),
                    receipt.zip_len,
                    receipt.zip_sha256
                );
            }
        }
        Command::VerifyBackup {
            backup,
            model,
            target,
            json,
        } => {
            if let Some(ref slug) = target {
                let desc = resolve_target_or_err(slug)?;
                ensure_target_capability(desc, TargetCapability::StockBackupArchive)?;
            }
            let data = read_bytes(&backup)?;
            let expected = gate_ricoh_operation(
                model,
                target.as_deref(),
                filename_hint(&backup),
                &data,
                TargetCapability::StockBackupArchive,
            )?;
            let (receipt, _) = verify_stock_backup_zip(&data, expected)?;
            if json {
                print_json(&receipt)?;
            } else {
                println!(
                    "BACKUP VERIFIED: Ricoh {} v{} ({}, sha256={})",
                    receipt.manifest.display_name,
                    receipt.manifest.version,
                    receipt.manifest.packed_filename,
                    receipt.zip_sha256
                );
            }
        }
        Command::StageTrial {
            firmware,
            sd,
            out_zip,
            model,
            target,
            backup,
            include_stock_backup,
            focus_limiter,
            af_profile,
            no_smart_snap,
            no_telemetry_af,
            telemetry_wifi,
            telemetry_power,
            clean_existing,
            json,
        } => {
            if let Some(ref slug) = target {
                let desc = resolve_target_or_err(slug)?;
                ensure_target_capability(desc, TargetCapability::SdRamTrialPack)?;
            }
            let data = read_bytes(&firmware)?;
            let expected = gate_ricoh_operation(
                model,
                target.as_deref(),
                filename_hint(&firmware),
                &data,
                TargetCapability::SdRamTrialPack,
            )?;
            let verified = verify_firmware_input(&data, filename_hint(&firmware), expected)?;
            let target_desc = target_for_ricoh_model(verified.report.model);
            let backup_receipt = match backup {
                Some(ref p) => {
                    let bdata = read_bytes(p)?;
                    let (rec, _) = verify_stock_backup_zip(&bdata, Some(verified.report.model))?;
                    Some(rec)
                }
                None => None,
            };
            let config = StageAConfig {
                focus_limiter: focus_limiter.into(),
                af_profile: af_profile.into(),
                smart_snap_fallback: !no_smart_snap,
                telemetry_af_trace: !no_telemetry_af,
                telemetry_wifi_probe: telemetry_wifi,
                telemetry_power_log: telemetry_power,
                opt_in_sd_pack: true,
            };
            let pack = stage_trial_pack_for_target(
                target_desc.id,
                &StageARequest {
                    report: &verified.report,
                    backup: backup_receipt.as_ref(),
                    config: &config,
                    include_stock_backup_on_sd: include_stock_backup,
                    packed_bytes: verified.packed_bytes.as_deref(),
                    created_at_utc: &utc_now_iso8601(),
                },
            )?;

            if let Some(zip_path) = out_zip {
                let zip_bytes = build_stage_a_zip(&pack, verified.packed_bytes.as_deref())?;
                let zip_sha = sha256_hex(&zip_bytes);
                write_file_checked(&zip_path, &zip_bytes, &zip_sha)?;
                if json {
                    print_json(&serde_json::json!({
                        "out_zip": zip_path,
                        "zip_len": zip_bytes.len(),
                        "zip_sha256": zip_sha,
                        "manifest_sha256": pack.manifest_sha256,
                        "files": pack.expected_files,
                    }))?;
                } else {
                    println!(
                        "STAGE-A ZIP OK: {} ({} B, {} files, sha256={zip_sha})",
                        zip_path.display(),
                        zip_bytes.len(),
                        pack.expected_files.len()
                    );
                }
            } else if let Some(sd_dir) = sd {
                let entries = read_sd_root_entries(&sd_dir)?;
                let root_files: Vec<String> = entries
                    .iter()
                    .filter(|e| !e.is_dir)
                    .map(|e| e.name.clone())
                    .collect();
                if clean_existing {
                    for name in &root_files {
                        if is_root_firmware_filename(name) {
                            let p = sd_dir.join(name);
                            fs::remove_file(&p).map_err(|e| {
                                InstallerError::Io(format!("removing {}: {e}", p.display()))
                            })?;
                        }
                    }
                } else {
                    check_sd_root_clean(&root_files)?;
                }

                let mut receipts = Vec::with_capacity(pack.expected_files.len());
                for tf in &pack.text_files {
                    receipts.push(write_and_readback(
                        &sd_dir,
                        &tf.rel_path,
                        tf.content.as_bytes(),
                        &tf.sha256,
                    )?);
                }
                if let Some(ref copy) = pack.stock_backup_copy {
                    let packed = verified.packed_bytes.as_deref().ok_or_else(|| {
                        InstallerError::BackupInvalid("missing packed firmware bytes".to_owned())
                    })?;
                    receipts.push(write_and_readback(
                        &sd_dir,
                        &copy.rel_path,
                        packed,
                        &copy.sha256,
                    )?);
                }
                if json {
                    print_json(&serde_json::json!({
                        "sd": sd_dir,
                        "model": pack.model,
                        "version": pack.version,
                        "manifest_sha256": pack.manifest_sha256,
                        "readback": receipts,
                    }))?;
                } else {
                    println!(
                        "STAGE-A OK: {} file(s) written & readback-verified on {} (0 bytes flashed; remove card = 100% stock)",
                        receipts.len(),
                        sd_dir.display()
                    );
                }
            }
        }
        Command::VerifySd { sd, json } => {
            let entries = read_sd_root_entries(&sd)?;
            let mut receipts = Vec::new();
            let manifest_path = sd.join("GR/manifest.json");
            if manifest_path.is_file() {
                let raw = read_bytes(&manifest_path)?;
                let manifest: StageAManifest = serde_json::from_slice(&raw).map_err(|e| {
                    InstallerError::BackupInvalid(format!("malformed GR/manifest.json: {e}"))
                })?;
                if manifest.schema != STAGE_A_MANIFEST_SCHEMA {
                    return Err(InstallerError::BackupInvalid(format!(
                        "unexpected GR/manifest.json schema {:?}",
                        manifest.schema
                    ))
                    .into());
                }
                for f in &manifest.files {
                    validate_rel_path(&f.rel_path)?;
                    let bytes = read_bytes(&sd.join(&f.rel_path))?;
                    receipts.push(verify_readback_digest(
                        &f.rel_path,
                        f.size_bytes,
                        &f.sha256,
                        bytes.len() as u64,
                        &sha256_hex(&bytes),
                    )?);
                }
            }
            let mut root_fw_verified = Vec::new();
            for e in &entries {
                if !e.is_dir && is_root_firmware_filename(&e.name) {
                    let bytes = read_bytes(&sd.join(&e.name))?;
                    let v = verify_firmware_input(&bytes, Some(&e.name), None)?;
                    root_fw_verified.push(ReadbackReceipt {
                        rel_path: e.name.clone(),
                        size_bytes: bytes.len() as u64,
                        sha256: v.report.packed_sha256,
                        verified: true,
                    });
                }
            }
            if json {
                print_json(&serde_json::json!({
                    "stage_a_present": manifest_path.is_file(),
                    "stage_a_files": receipts,
                    "root_firmware": root_fw_verified,
                }))?;
            } else {
                println!(
                    "SD VERIFIED: stage_a_files={}, root_stock_firmware={}",
                    receipts.len(),
                    root_fw_verified.len()
                );
            }
        }
        Command::PatchDryRun {
            firmware,
            manifest,
            model,
            target,
            fence_self_test,
            json,
        } => {
            if let Some(ref slug) = target {
                let desc = resolve_target_or_err(slug)?;
                ensure_target_capability(desc, TargetCapability::InRamPatchDryRun)?;
            }
            let data = read_bytes(&firmware)?;
            let expected = gate_ricoh_operation(
                model,
                target.as_deref(),
                filename_hint(&firmware),
                &data,
                TargetCapability::InRamPatchDryRun,
            )?;
            let verified = verify_firmware_input(&data, filename_hint(&firmware), expected)?;
            let pm = match manifest {
                Some(ref p) => {
                    let raw = read_bytes(p)?;
                    serde_json::from_slice(&raw).map_err(|e| {
                        InstallerError::PatchInvalid(format!("malformed manifest JSON: {e}"))
                    })?
                }
                None => PatchManifest::identity_for(&verified.report),
            };
            let build = apply_patch_manifest_in_ram(
                &verified.unpacked_bytes,
                verified.report.model,
                &verified.report.version,
                &pm,
            )?;
            let probes = if fence_self_test || manifest.is_none() {
                Some(run_fence_self_test(
                    &verified.report.fence.present_fenced_tags,
                ))
            } else {
                None
            };
            if json {
                print_json(&serde_json::json!({
                    "receipt": build.receipt,
                    "fence_self_test": probes,
                }))?;
            } else {
                println!(
                    "DRY-RUN OK: {} ({} record(s), {} changed byte(s), tail {} -> {}, sum32=0, {} fenced byte-identical, flash_install_enabled={})",
                    build.receipt.manifest_name,
                    build.receipt.record_count,
                    build.receipt.total_changed_bytes,
                    build.receipt.before_trailing_checksum_hex,
                    build.receipt.after_trailing_checksum_hex,
                    build.receipt.fenced_partitions_checked.len(),
                    build.receipt.flash_install_enabled
                );
                if let Some(ps) = probes {
                    let rejected = ps.iter().filter(|p| p.rejected).count();
                    println!(
                        "  fence self-test: {rejected}/{} forbidden partitions rejected",
                        ps.len()
                    );
                }
            }
        }
        Command::BuildFlash {
            firmware,
            manifest,
            backup,
            target,
            battery,
            ack_risk,
        } => {
            if let Some(ref slug) = target {
                let desc = resolve_target_or_err(slug)?;
                ensure_target_capability(desc, TargetCapability::FlashWrite)?;
            }
            let backup_path = backup.ok_or(InstallerError::BackupRequired)?;
            let data = read_bytes(&firmware)?;
            let verified = verify_firmware_input(&data, filename_hint(&firmware), None)?;
            let bdata = read_bytes(&backup_path)?;
            let (backup_receipt, _) = verify_stock_backup_zip(&bdata, Some(verified.report.model))?;
            let raw_manifest = read_bytes(&manifest)?;
            let pm: PatchManifest = serde_json::from_slice(&raw_manifest).map_err(|e| {
                InstallerError::PatchInvalid(format!("malformed manifest JSON: {e}"))
            })?;
            let _ = request_flash_build(&FlashBuildRequest {
                unpacked: &verified.unpacked_bytes,
                report: &verified.report,
                manifest: &pm,
                backup: Some(&backup_receipt),
                battery_percent: battery,
                risk_acknowledged: ack_risk,
            })?;
        }
        Command::RestoreStage {
            source,
            sd,
            model,
            target,
            remove_backup,
            json,
        } => {
            if let Some(ref slug) = target {
                let desc = resolve_target_or_err(slug)?;
                ensure_target_capability(desc, TargetCapability::StockBackupArchive)?;
            }
            let data = read_bytes(&source)?;
            let expected = gate_ricoh_operation(
                model,
                target.as_deref(),
                filename_hint(&source),
                &data,
                TargetCapability::StockBackupArchive,
            )?;
            let is_backup_zip = looks_like_zip(&data)
                && list_zip_entries(&data)
                    .is_ok_and(|es| es.iter().any(|e| e.name == BACKUP_MANIFEST_FILENAME));
            let (rel, packed_owned) = if is_backup_zip {
                let (rec, packed) = verify_stock_backup_zip(&data, expected)?;
                (release_for_model(rec.manifest.model), packed)
            } else {
                let verified = verify_firmware_input(&data, filename_hint(&source), expected)?;
                let packed = verified.packed_bytes.ok_or_else(|| {
                    InstallerError::BackupInvalid(
                        "factory restore requires an official .zip, fwdc*.bin, or gr-backup-*.zip"
                            .to_owned(),
                    )
                })?;
                (release_for_model(verified.report.model), packed)
            };
            let packed = packed_owned.as_slice();
            let cleaned = apply_cleanup(&sd, remove_backup)?;
            let receipt = write_and_readback(&sd, rel.packed_filename, packed, rel.packed_sha256)?;
            if json {
                print_json(&serde_json::json!({
                    "cleaned": cleaned,
                    "restored": receipt,
                }))?;
            } else {
                println!(
                    "RESTORE STAGED: {} ({} B, sha256={}) on {} — hold MENU + POWER ON with a fully charged {} battery",
                    receipt.rel_path,
                    receipt.size_bytes,
                    receipt.sha256,
                    sd.display(),
                    rel.battery_model
                );
            }
        }
        Command::CleanSd {
            sd,
            remove_backup,
            json,
        } => {
            let plan = apply_cleanup(&sd, remove_backup)?;
            if json {
                print_json(&plan)?;
            } else {
                println!(
                    "SD CLEANED: removed {} file(s) and {} dir(s); preserved {} other root entr(ies)",
                    plan.remove_files.len(),
                    plan.remove_dirs.len(),
                    plan.preserved_count
                );
            }
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error [{}]: {err}", err.diagnostic_code());
            ExitCode::FAILURE
        }
    }
}
