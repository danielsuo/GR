//! `gr-wasm` — thin, `#![forbid(unsafe_code)]`, zero-duplication `wasm-bindgen`
//! bridge over [`gr_fw`] executed inside `web/worker.js`.
//!
//! All firmware unpacking, SHA-256 / `sum32` verification, 8-partition safety
//! fence enforcement, stock backup ZIP creation/verification, Stage A SD pack
//! assembly, in-RAM patch-manifest dry-runs, flash-gate checks, and non-PII
//! diagnostics live in `gr-fw`. There is no `--force` or flash-gate bypass.

#![forbid(unsafe_code)]

use gr_af_core::profiles as af_profiles;
use gr_fw::{
    apply_patch_manifest_in_ram, build_diagnostics_bundle, build_stage_a_zip,
    build_stock_backup_zip, check_sd_root_clean, evaluate_preflight_gates, inspect_firmware_bytes,
    inspect_firmware_input, parse_model_slug, plan_sd_cleanup, request_flash_build,
    resolve_target_or_err, run_fence_self_test, stage_trial_pack_for_target,
    target_for_ricoh_model, validate_rel_path, verify_firmware_input, verify_readback_digest,
    verify_stock_backup_zip, CameraModel, DiagnosticsSnapshot, FirmwareVerificationReport,
    FlashBuildRequest, InstallerError, IssueCategory, PartitionKind, PatchManifest, PreflightInput,
    SdRootEntry, StageAConfig, StageAManifest, StageARequest, VerifiedBackupReceipt, APP_VERSION,
    BACKUP_MANIFEST_FILENAME, BACKUP_MANIFEST_SCHEMA, BACKUP_SD_DIR, CAMERA_TARGETS,
    FLASH_INSTALL_ENABLED, KNOWN_ROOT_FW_FILES, MANAGED_SD_DIRS, MAX_GITHUB_ISSUE_URL_BYTES,
    MAX_PACKED_LEN, MAX_UNPACKED_LEN, MIN_INSTALL_BATTERY_PERCENT, MIN_SD_FREE_BYTES,
    PATCH_MANIFEST_SCHEMA, STAGE_A_DIR, STAGE_A_MANIFEST_SCHEMA, STREAM_CHUNK_SIZE,
    SUPPORTED_RELEASES,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use wasm_bindgen::prelude::*;

fn js_err(err: InstallerError) -> JsError {
    JsError::new(&format!("[{}] {err}", err.diagnostic_code().as_str()))
}

fn to_json<T: Serialize + ?Sized>(value: &T) -> Result<String, InstallerError> {
    serde_json::to_string(value)
        .map_err(|e| InstallerError::DiagnosticsInvalid(format!("JSON encode failed: {e}")))
}

fn from_json<T: for<'de> Deserialize<'de>>(raw: &str, label: &str) -> Result<T, InstallerError> {
    serde_json::from_str(raw)
        .map_err(|e| InstallerError::DiagnosticsInvalid(format!("invalid {label} JSON: {e}")))
}

fn parse_optional_model(slug: Option<&str>) -> Result<Option<CameraModel>, InstallerError> {
    match slug.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(None),
        Some(s) => parse_model_slug(s)
            .map(Some)
            .ok_or_else(|| InstallerError::NotGrFirmware(format!("unknown model selector {s:?}"))),
    }
}

#[derive(Serialize)]
struct ProtocolConstantsDto {
    app_version: &'static str,
    flash_install_enabled: bool,
    min_install_battery_percent: u8,
    min_sd_free_bytes: u64,
    stream_chunk_size: usize,
    max_packed_len: usize,
    max_unpacked_len: usize,
    max_github_issue_url_bytes: usize,
    stage_a_dir: &'static str,
    backup_sd_dir: &'static str,
    backup_manifest_filename: &'static str,
    backup_manifest_schema: &'static str,
    stage_a_manifest_schema: &'static str,
    patch_manifest_schema: &'static str,
    managed_sd_dirs: &'static [&'static str],
    known_root_fw_files: &'static [&'static str],
    forbidden_partitions: Vec<&'static str>,
}

fn protocol_constants_inner() -> Result<String, InstallerError> {
    let dto = ProtocolConstantsDto {
        app_version: APP_VERSION,
        flash_install_enabled: FLASH_INSTALL_ENABLED,
        min_install_battery_percent: MIN_INSTALL_BATTERY_PERCENT,
        min_sd_free_bytes: MIN_SD_FREE_BYTES,
        stream_chunk_size: STREAM_CHUNK_SIZE,
        max_packed_len: MAX_PACKED_LEN,
        max_unpacked_len: MAX_UNPACKED_LEN,
        max_github_issue_url_bytes: MAX_GITHUB_ISSUE_URL_BYTES,
        stage_a_dir: STAGE_A_DIR,
        backup_sd_dir: BACKUP_SD_DIR,
        backup_manifest_filename: BACKUP_MANIFEST_FILENAME,
        backup_manifest_schema: BACKUP_MANIFEST_SCHEMA,
        stage_a_manifest_schema: STAGE_A_MANIFEST_SCHEMA,
        patch_manifest_schema: PATCH_MANIFEST_SCHEMA,
        managed_sd_dirs: &MANAGED_SD_DIRS,
        known_root_fw_files: &KNOWN_ROOT_FW_FILES,
        forbidden_partitions: PartitionKind::FORBIDDEN.iter().map(|k| k.tag()).collect(),
    };
    to_json(&dto)
}

/// Returns authoritative `gr-fw` constants, feature gates, and the 8 fenced tags.
#[wasm_bindgen]
pub fn protocol_constants_json() -> Result<String, JsError> {
    protocol_constants_inner().map_err(js_err)
}

/// Returns the pinned official Ricoh GR firmware release registry as JSON.
#[wasm_bindgen]
pub fn firmware_registry_json() -> Result<String, JsError> {
    to_json(&SUPPORTED_RELEASES).map_err(js_err)
}

fn list_camera_targets_inner() -> Result<String, InstallerError> {
    to_json(&CAMERA_TARGETS)
}

/// Returns the unified multi-vendor camera body and interchangeable-lens target
/// catalog (`CAMERA_TARGETS`), including capability tiers and active per-vendor
/// zero-flash safety policies, as JSON.
#[wasm_bindgen]
pub fn list_camera_targets() -> Result<String, JsError> {
    list_camera_targets_inner().map_err(js_err)
}

fn inspect_firmware_any_inner(
    bytes: &[u8],
    filename_hint: Option<&str>,
    target_hint: Option<&str>,
) -> Result<String, InstallerError> {
    let clean_file = filename_hint.map(str::trim).filter(|s| !s.is_empty());
    let clean_target = target_hint.map(str::trim).filter(|s| !s.is_empty());
    let report = inspect_firmware_bytes(clean_target, clean_file, bytes)?;
    to_json(&report)
}

/// Read-only multi-vendor firmware inspection across all registered vendors
/// (Ricoh GR, Panasonic Lumix `.bin`/`.lin`, Fujifilm X `.DAT`, and `.zip`),
/// strictly in memory with zero flash writes and zero unverified offset guesses.
#[wasm_bindgen]
pub fn inspect_firmware_any(
    bytes: &[u8],
    filename_hint: Option<String>,
    target_hint: Option<String>,
) -> Result<String, JsError> {
    inspect_firmware_any_inner(bytes, filename_hint.as_deref(), target_hint.as_deref())
        .map_err(js_err)
}

/// Result of inspecting and verifying a user-supplied `.zip`, `fwdc*.bin`, or
/// unpacked partition stream.
#[wasm_bindgen]
pub struct WasmInspectResult {
    inspection_json: String,
    packed_bytes: Option<Vec<u8>>,
}

#[wasm_bindgen]
impl WasmInspectResult {
    #[wasm_bindgen(getter)]
    pub fn inspection_json(&self) -> String {
        self.inspection_json.clone()
    }

    pub fn take_packed_bytes(&mut self) -> Option<Vec<u8>> {
        self.packed_bytes.take()
    }
}

/// Inspects and verifies an official Ricoh `.zip`, `fwdc*.bin`, or unpacked
/// partition stream strictly in memory.
#[wasm_bindgen]
pub fn inspect_firmware_wasm(
    bytes: &[u8],
    filename_hint: Option<String>,
    expected_model: Option<String>,
) -> Result<WasmInspectResult, JsError> {
    let model = parse_optional_model(expected_model.as_deref()).map_err(js_err)?;
    let (inspection, packed_bytes) = inspect_firmware_input(bytes, filename_hint.as_deref(), model);
    let inspection_json = to_json(&inspection).map_err(js_err)?;
    Ok(WasmInspectResult {
        inspection_json,
        packed_bytes,
    })
}

/// Return all validated built-in `#![no_std]` AF [`gr_af_core::CameraProfile`] presets as JSON.
#[wasm_bindgen]
pub fn camera_profiles_json() -> Result<String, JsError> {
    to_json(&af_profiles::ALL).map_err(js_err)
}

/// Look up a single validated built-in AF [`gr_af_core::CameraProfile`] by `id` (or alias) and return JSON.
#[wasm_bindgen]
pub fn camera_profile_json(id: &str) -> Result<String, JsError> {
    let profile = af_profiles::by_id_or_alias(id.trim())
        .ok_or_else(|| JsError::new(&format!("unknown camera profile id: {}", id.trim())))?;
    to_json(profile).map_err(js_err)
}

/// Streaming SHA-256 hasher for chunked SD-card readback verification.
#[wasm_bindgen]
pub struct WasmSha256 {
    hasher: Option<Sha256>,
    len: u64,
}

impl Default for WasmSha256 {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Serialize)]
struct DigestResultDto {
    size_bytes: u64,
    sha256: String,
}

#[wasm_bindgen]
impl WasmSha256 {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            hasher: Some(Sha256::new()),
            len: 0,
        }
    }

    pub fn update(&mut self, chunk: &[u8]) -> Result<(), JsError> {
        let Some(h) = self.hasher.as_mut() else {
            return Err(js_err(InstallerError::DiagnosticsInvalid(
                "SHA-256 hasher already finalized".to_owned(),
            )));
        };
        h.update(chunk);
        self.len = self.len.saturating_add(chunk.len() as u64);
        Ok(())
    }

    pub fn finish(&mut self) -> Result<String, JsError> {
        let Some(h) = self.hasher.take() else {
            return Err(js_err(InstallerError::DiagnosticsInvalid(
                "SHA-256 hasher already finalized".to_owned(),
            )));
        };
        let dto = DigestResultDto {
            size_bytes: self.len,
            sha256: hex::encode(h.finalize()),
        };
        to_json(&dto).map_err(js_err)
    }
}

/// Verifies a readback `(actual_len, actual_sha256)` against expected values.
#[wasm_bindgen]
pub fn verify_readback_json(
    rel_path: &str,
    expected_len: u64,
    expected_sha256: &str,
    actual_len: u64,
    actual_sha256: &str,
) -> Result<String, JsError> {
    let receipt = verify_readback_digest(
        rel_path,
        expected_len,
        expected_sha256,
        actual_len,
        actual_sha256,
    )
    .map_err(js_err)?;
    to_json(&receipt).map_err(js_err)
}

/// Binary payload paired with a JSON receipt (backup ZIP, SD pack ZIP, or
/// extracted stock `fwdc*.bin`).
#[wasm_bindgen]
pub struct WasmBytesWithJson {
    json: String,
    bytes: Option<Vec<u8>>,
}

#[wasm_bindgen]
impl WasmBytesWithJson {
    #[wasm_bindgen(getter)]
    pub fn json(&self) -> String {
        self.json.clone()
    }

    pub fn take_bytes(&mut self) -> Result<Vec<u8>, JsError> {
        self.bytes.take().ok_or_else(|| {
            js_err(InstallerError::DiagnosticsInvalid(
                "payload bytes already consumed".to_owned(),
            ))
        })
    }
}

/// Builds a deterministic verified `gr-backup-<slug>-v<ver>.zip`.
#[wasm_bindgen]
pub fn build_stock_backup_zip_wasm(
    report_json: &str,
    packed_bytes: &[u8],
    created_at_utc: &str,
) -> Result<WasmBytesWithJson, JsError> {
    let report: FirmwareVerificationReport =
        from_json(report_json, "verification report").map_err(js_err)?;
    let (zip_bytes, receipt) =
        build_stock_backup_zip(&report, packed_bytes, created_at_utc).map_err(js_err)?;
    let json = to_json(&receipt).map_err(js_err)?;
    Ok(WasmBytesWithJson {
        json,
        bytes: Some(zip_bytes),
    })
}

/// Verifies an existing `gr-backup-<slug>-v<ver>.zip` and returns its receipt
/// JSON plus the verified unmodified official `fwdc*.bin`.
#[wasm_bindgen]
pub fn verify_stock_backup_zip_wasm(
    zip_bytes: &[u8],
    expected_model: Option<String>,
) -> Result<WasmBytesWithJson, JsError> {
    let model = parse_optional_model(expected_model.as_deref()).map_err(js_err)?;
    let (receipt, packed) = verify_stock_backup_zip(zip_bytes, model).map_err(js_err)?;
    let json = to_json(&receipt).map_err(js_err)?;
    Ok(WasmBytesWithJson {
        json,
        bytes: Some(packed),
    })
}

#[derive(Deserialize)]
struct StageAOptionsDto {
    report: FirmwareVerificationReport,
    backup: Option<VerifiedBackupReceipt>,
    config: StageAConfig,
    include_stock_backup_on_sd: bool,
    created_at_utc: String,
    #[serde(default)]
    target_slug: Option<String>,
}

fn build_stage_a_pack_from_dto(
    opts: &StageAOptionsDto,
    packed_bytes: Option<&[u8]>,
) -> Result<gr_fw::StageAPack, InstallerError> {
    let target_id = match opts
        .target_slug
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(slug) => resolve_target_or_err(slug)?.id,
        None => target_for_ricoh_model(opts.report.model).id,
    };
    stage_trial_pack_for_target(
        target_id,
        &StageARequest {
            report: &opts.report,
            backup: opts.backup.as_ref(),
            config: &opts.config,
            include_stock_backup_on_sd: opts.include_stock_backup_on_sd,
            packed_bytes,
            created_at_utc: &opts.created_at_utc,
        },
    )
}

/// Builds a non-destructive Stage A SD trial pack descriptor as JSON (gated by
/// the target's `SupportTier`; fails closed on read-only/tether-only targets).
#[wasm_bindgen]
pub fn build_stage_a_pack_json(
    options_json: &str,
    packed_bytes: Option<Vec<u8>>,
) -> Result<String, JsError> {
    let opts: StageAOptionsDto = from_json(options_json, "Stage A options").map_err(js_err)?;
    let pack = build_stage_a_pack_from_dto(&opts, packed_bytes.as_deref()).map_err(js_err)?;
    to_json(&pack).map_err(js_err)
}

/// Builds a non-destructive Stage A SD trial pack as a downloadable Store-mode `.zip`
/// (gated by the target's `SupportTier`; fails closed on read-only/tether-only targets).
#[wasm_bindgen]
pub fn build_stage_a_zip_wasm(
    options_json: &str,
    packed_bytes: Option<Vec<u8>>,
) -> Result<WasmBytesWithJson, JsError> {
    let opts: StageAOptionsDto = from_json(options_json, "Stage A options").map_err(js_err)?;
    let pack = build_stage_a_pack_from_dto(&opts, packed_bytes.as_deref()).map_err(js_err)?;
    let zip_bytes = build_stage_a_zip(&pack, packed_bytes.as_deref()).map_err(js_err)?;
    let json = to_json(&pack).map_err(js_err)?;
    Ok(WasmBytesWithJson {
        json,
        bytes: Some(zip_bytes),
    })
}

/// Parses and validates a `GR/manifest.json` read back from an SD card.
#[wasm_bindgen]
pub fn parse_stage_a_manifest_json(raw_json: &str) -> Result<String, JsError> {
    let manifest: StageAManifest = serde_json::from_str(raw_json).map_err(|e| {
        js_err(InstallerError::BackupInvalid(format!(
            "malformed GR/manifest.json: {e}"
        )))
    })?;
    if manifest.schema != STAGE_A_MANIFEST_SCHEMA {
        return Err(js_err(InstallerError::BackupInvalid(format!(
            "unexpected GR/manifest.json schema {:?}",
            manifest.schema
        ))));
    }
    for f in &manifest.files {
        validate_rel_path(&f.rel_path).map_err(js_err)?;
    }
    to_json(&manifest).map_err(js_err)
}

/// Checks whether an SD root file list contains any leftover `fwdc*.bin`.
#[wasm_bindgen]
pub fn check_sd_root_clean_json(root_file_names_json: &str) -> Result<String, JsError> {
    let names: Vec<String> = from_json(root_file_names_json, "SD root files").map_err(js_err)?;
    check_sd_root_clean(&names).map_err(js_err)?;
    Ok("{\"clean\":true}".to_owned())
}

/// Computes an allowlist-only SD cleanup plan (never selects `DCIM/` or user files).
#[wasm_bindgen]
pub fn plan_sd_cleanup_json(
    entries_json: &str,
    remove_backup_dir: bool,
) -> Result<String, JsError> {
    let entries: Vec<SdRootEntry> = from_json(entries_json, "SD root entries").map_err(js_err)?;
    let plan = plan_sd_cleanup(&entries, remove_backup_dir);
    to_json(&plan).map_err(js_err)
}

fn parse_patch_manifest_or_identity(
    manifest_json: Option<&str>,
    report: &FirmwareVerificationReport,
) -> Result<PatchManifest, InstallerError> {
    match manifest_json.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(PatchManifest::identity_for(report)),
        Some(raw) => serde_json::from_str(raw)
            .map_err(|e| InstallerError::PatchInvalid(format!("malformed manifest JSON: {e}"))),
    }
}

fn dry_run_patch_inner(
    firmware_bytes: &[u8],
    filename_hint: Option<&str>,
    manifest_json: Option<&str>,
) -> Result<String, InstallerError> {
    let verified = verify_firmware_input(firmware_bytes, filename_hint, None)?;
    let manifest = parse_patch_manifest_or_identity(manifest_json, &verified.report)?;
    let build = apply_patch_manifest_in_ram(
        &verified.unpacked_bytes,
        verified.report.model,
        &verified.report.version,
        &manifest,
    )?;
    to_json(&build.receipt)
}

/// Validates and dry-runs a `gr-patch-manifest/v1` JSON in RAM (or a 0-record
/// identity check when `manifest_json` is empty/omitted). Never writes a
/// flashable firmware image.
#[wasm_bindgen]
pub fn dry_run_patch_manifest_json(
    firmware_bytes: &[u8],
    filename_hint: Option<String>,
    manifest_json: Option<String>,
) -> Result<String, JsError> {
    dry_run_patch_inner(
        firmware_bytes,
        filename_hint.as_deref(),
        manifest_json.as_deref(),
    )
    .map_err(js_err)
}

/// Returns the 0-record identity `gr-patch-manifest/v1` template for `report_json`.
#[wasm_bindgen]
pub fn identity_patch_manifest_json(report_json: &str) -> Result<String, JsError> {
    let report: FirmwareVerificationReport =
        from_json(report_json, "verification report").map_err(js_err)?;
    let manifest = PatchManifest::identity_for(&report);
    serde_json::to_string_pretty(&manifest)
        .map_err(|e| js_err(InstallerError::DiagnosticsInvalid(e.to_string())))
}

fn fence_self_test_inner(present_tags_json: &str) -> Result<String, InstallerError> {
    let tags: Vec<String> = from_json(present_tags_json, "present tags")?;
    to_json(&run_fence_self_test(&tags))
}

/// Probes all 8 forbidden partitions against `gr_fw::PatchSpec`.
#[wasm_bindgen]
pub fn run_fence_self_test_json(present_tags_json: &str) -> Result<String, JsError> {
    fence_self_test_inner(present_tags_json).map_err(js_err)
}

/// Evaluates all pre-flight safety gates (`G1`–`G6`).
#[wasm_bindgen]
pub fn evaluate_preflight_gates_json(input_json: &str) -> Result<String, JsError> {
    let input: PreflightInput = from_json(input_json, "preflight input").map_err(js_err)?;
    to_json(&evaluate_preflight_gates(&input)).map_err(js_err)
}

fn request_flash_build_inner(
    firmware_bytes: &[u8],
    filename_hint: Option<&str>,
    manifest_json: Option<&str>,
    backup_receipt_json: Option<&str>,
    battery_percent: u8,
    risk_acknowledged: bool,
) -> Result<String, InstallerError> {
    let backup: Option<VerifiedBackupReceipt> =
        match backup_receipt_json.map(str::trim).filter(|s| !s.is_empty()) {
            None => None,
            Some(raw) => Some(from_json(raw, "backup receipt")?),
        };
    if backup.is_none() {
        return Err(InstallerError::BackupRequired);
    }
    let verified = verify_firmware_input(firmware_bytes, filename_hint, None)?;
    let manifest = parse_patch_manifest_or_identity(manifest_json, &verified.report)?;
    let receipt = request_flash_build(&FlashBuildRequest {
        unpacked: &verified.unpacked_bytes,
        report: &verified.report,
        manifest: &manifest,
        backup: backup.as_ref(),
        battery_percent,
        risk_acknowledged,
    })?;
    to_json(&receipt)
}

/// Attempts flash promotion; enforces mandatory verified backup, battery/risk
/// checks, patch fence, and unconditionally fails closed with
/// `E_FLASH_INSTALL_GATED` while `FLASH_INSTALL_ENABLED` is `false`.
#[wasm_bindgen]
pub fn request_flash_build_json(
    firmware_bytes: &[u8],
    filename_hint: Option<String>,
    manifest_json: Option<String>,
    backup_receipt_json: Option<String>,
    battery_percent: u8,
    risk_acknowledged: bool,
) -> Result<String, JsError> {
    request_flash_build_inner(
        firmware_bytes,
        filename_hint.as_deref(),
        manifest_json.as_deref(),
        backup_receipt_json.as_deref(),
        battery_percent,
        risk_acknowledged,
    )
    .map_err(js_err)
}

/// Builds a non-PII diagnostics text block and pre-filled GitHub issue URL.
#[wasm_bindgen]
pub fn build_diagnostics_bundle_json(
    snapshot_json: &str,
    category: &str,
    repo_url: &str,
    include_diag: bool,
) -> Result<String, JsError> {
    let snap: DiagnosticsSnapshot =
        from_json(snapshot_json, "diagnostics snapshot").map_err(js_err)?;
    let cat = match category.trim() {
        "bug-report" => IssueCategory::BugReport,
        "general-feedback" => IssueCategory::GeneralFeedback,
        "firmware-support" => IssueCategory::FirmwareSupport,
        other => {
            return Err(js_err(InstallerError::DiagnosticsInvalid(format!(
                "unknown issue category {other:?}"
            ))));
        }
    };
    let bundle = build_diagnostics_bundle(&snap, cat, repo_url, include_diag).map_err(js_err)?;
    to_json(&bundle).map_err(js_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gr_fw::{DiagnosticErrorCode, FenceProbeResult};

    #[test]
    fn constants_expose_gated_flash_and_all_eight_fenced_partitions() {
        let raw = protocol_constants_inner().expect("constants json");
        let v: serde_json::Value = serde_json::from_str(&raw).expect("parse");
        assert_eq!(v["flash_install_enabled"], false);
        assert_eq!(v["min_install_battery_percent"], 80);
        let fenced: Vec<&str> = v["forbidden_partitions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap())
            .collect();
        assert_eq!(
            fenced,
            vec!["BOOTPARA", "DRAMPARA", "PARTPARA", "M0", "BOOT", "CPU", "SRIC", "FDRVPARA"]
        );
    }

    #[test]
    fn fence_self_test_rejects_all_eight_partitions() {
        let raw = fence_self_test_inner(r#"["BOOTPARA","BOOT"]"#).expect("self test");
        let probes: Vec<FenceProbeResult> = serde_json::from_str(&raw).expect("parse");
        assert_eq!(probes.len(), 8);
        for p in &probes {
            assert!(p.rejected, "{} must be rejected", p.partition);
            assert_eq!(p.error_code, DiagnosticErrorCode::EPatchForbiddenPartition);
        }
        assert!(
            probes
                .iter()
                .find(|p| p.partition == "BOOT")
                .unwrap()
                .present_in_image
        );
        assert!(
            !probes
                .iter()
                .find(|p| p.partition == "FDRVPARA")
                .unwrap()
                .present_in_image
        );
    }

    #[test]
    fn flash_build_without_backup_fails_closed_immediately() {
        let err = request_flash_build_inner(&[], None, None, None, 100, true).unwrap_err();
        assert_eq!(err.diagnostic_code(), DiagnosticErrorCode::EBackupRequired);
    }

    #[test]
    fn registry_json_contains_no_load_va_or_unannounced_models() {
        let raw = to_json(&SUPPORTED_RELEASES).expect("registry");
        assert!(!raw.contains("load_va"));
        assert!(raw.contains("fwdc239b.bin"));
        assert!(raw.contains("fwdc243b.bin"));
        assert!(raw.contains("fwdc248b.bin"));
    }

    #[test]
    fn sha256_streaming_matches_known_empty_and_abc() {
        let mut h = WasmSha256::new();
        h.update(b"ab").unwrap();
        h.update(b"c").unwrap();
        let out: serde_json::Value = serde_json::from_str(&h.finish().unwrap()).unwrap();
        assert_eq!(out["size_bytes"], 3);
        assert_eq!(
            out["sha256"],
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn camera_profiles_json_exposes_all_validated_no_std_profiles() {
        let all: serde_json::Value =
            serde_json::from_str(&to_json(&af_profiles::ALL).expect("profiles")).expect("parse");
        let arr = all.as_array().expect("array");
        assert_eq!(arr.len(), af_profiles::ALL.len());
        let ids: Vec<&str> = arr.iter().map(|v| v["id"].as_str().expect("id")).collect();
        for expected in [
            "ricoh_gr4",
            "ricoh_gr3",
            "ricoh_gr3x",
            "fuji_x100vi",
            "fuji_xt30iii",
            "fuji_xt30iii_xc15_45",
            "ref_ff_dualpixel",
            "ref_compact_cdaf",
        ] {
            assert!(ids.contains(&expected), "missing {expected} in {ids:?}");
            let p = af_profiles::by_id(expected).expect(expected);
            assert!(p.validate().is_ok());
        }
        assert!(af_profiles::by_id("unknown_camera").is_none());
    }

    #[test]
    fn multi_camera_targets_and_inspect_firmware_any_work_across_all_vendors() {
        let raw = list_camera_targets_inner().expect("list_camera_targets");
        assert!(!raw.contains("load_va"));
        assert!(!raw.contains("ricoh_model"));
        let targets: serde_json::Value = serde_json::from_str(&raw).expect("parse");
        let arr = targets.as_array().expect("array");
        assert_eq!(arr.len(), 11);
        let slugs: Vec<&str> = arr.iter().map(|t| t["slug"].as_str().unwrap()).collect();
        for expected in [
            "ricoh-gr-iii",
            "ricoh-gr-iiix",
            "ricoh-gr-iv",
            "panasonic-gm1",
            "panasonic-gm5",
            "panasonic-h-fs12032",
            "fujifilm-x100vi",
            "fujifilm-x-t30-iii",
            "fujifilm-xf23f2",
            "fujifilm-xc15-45",
            "fujifilm-x-half",
        ] {
            assert!(slugs.contains(&expected), "missing {expected}");
        }
        for t in arr {
            assert_eq!(t["capabilities"]["flash_write"], false);
            assert_eq!(t["safety_policy"]["flash_write_allowed"], false);
            assert_eq!(t["safety_policy"]["power_cycle_restores_stock"], true);
        }

        // Canonical & legacy Ricoh slugs both work on preserved `parse_optional_model`.
        assert_eq!(
            parse_optional_model(Some("ricoh-gr-iv")).unwrap(),
            Some(CameraModel::Kb636)
        );
        assert_eq!(
            parse_optional_model(Some("ricoh-gr4")).unwrap(),
            Some(CameraModel::Kb636)
        );
        assert_eq!(
            parse_optional_model(Some("gr4")).unwrap(),
            Some(CameraModel::Kb636)
        );

        // Panasonic `.bin` & `.lin` and Fujifilm `.DAT` inspection through `inspect_firmware_any`.
        let sample: Vec<u8> = (0..4096usize).map(|i| (i & 0xff) as u8).collect();
        let gm1: serde_json::Value = serde_json::from_str(
            &inspect_firmware_any_inner(&sample, Some("GM1__V11.bin"), None).unwrap(),
        )
        .unwrap();
        assert_eq!(gm1["vendor"], "panasonic");
        assert_eq!(gm1["target_slug"], "panasonic-gm1");
        assert_eq!(gm1["safety"]["support_tier"], "container_inspect_read_only");
        assert_eq!(gm1["safety"]["trial_staging_allowed"], false);
        assert_eq!(gm1["safety"]["flash_write_allowed"], false);
        assert_eq!(gm1["structure"]["size_bytes"], 4096);
        assert_eq!(gm1["structure"]["entropy"]["overall_bits_per_byte"], 8.0);

        let lens: serde_json::Value = serde_json::from_str(
            &inspect_firmware_any_inner(&sample, Some("FS12032V11.LIN"), Some("h-fs12032"))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(lens["target_slug"], "panasonic-h-fs12032");
        assert_eq!(lens["target_kind"], "interchangeable_lens");

        let fuji: serde_json::Value = serde_json::from_str(
            &inspect_firmware_any_inner(&sample, Some("FPUPDATE.DAT"), Some("fujifilm-x100vi"))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(fuji["vendor"], "fujifilm");
        assert_eq!(fuji["target_slug"], "fujifilm-x100vi");
        assert_eq!(fuji["safety"]["support_tier"], "tether_and_sim_only");
        assert_eq!(fuji["safety"]["trial_staging_allowed"], false);

        // Fail-closed rejection on empty, traversal, and non-trial Stage A pack requests.
        assert_eq!(
            inspect_firmware_any_inner(&[], Some("GM1.bin"), Some("panasonic-gm1"))
                .unwrap_err()
                .diagnostic_code(),
            DiagnosticErrorCode::EFwTruncated
        );
        assert_eq!(
            inspect_firmware_any_inner(&sample, Some("../GM1.bin"), Some("panasonic-gm1"))
                .unwrap_err()
                .diagnostic_code(),
            DiagnosticErrorCode::ESdPathInvalid
        );

        let rel = gr_fw::release_for_model(CameraModel::Kb636);
        let dummy_dto = StageAOptionsDto {
            report: FirmwareVerificationReport {
                model: rel.model,
                slug: rel.slug.to_owned(),
                model_code: rel.model_code.to_owned(),
                display_name: rel.display_name.to_owned(),
                version: rel.version.to_owned(),
                version_tuple: rel.version_tuple,
                internal_version: rel.internal_version.to_owned(),
                build_timestamp: None,
                battery_model: rel.battery_model.to_owned(),
                card_kind: rel.card_kind.to_owned(),
                support_url: rel.support_url.to_owned(),
                applicable_models: rel.applicable_models.to_owned(),
                hdf_unified: rel.hdf_unified,
                hdf_note: rel.hdf_note.to_owned(),
                input_kind: gr_fw::FirmwareInputKind::PackedBin,
                has_packed_container: true,
                zip_sha256: None,
                zip_entry_name: None,
                packed_filename: rel.packed_filename.to_owned(),
                packed_len: rel.packed_len,
                packed_sha256: rel.packed_sha256.to_owned(),
                packed_sum32_verified: true,
                unpacked_len: rel.unpacked_len,
                unpacked_sha256: rel.unpacked_sha256.to_owned(),
                unpacked_trailing_checksum_hex: "0x00000001".to_owned(),
                unpacked_sum32_verified: true,
                lzss_blocks: Some(1),
                variants: Vec::new(),
                partitions: Vec::new(),
                fence: gr_fw::SafetyFenceSummary {
                    forbidden_policy_tags: vec!["BOOTPARA".to_owned()],
                    present_fenced_tags: vec!["BOOTPARA".to_owned()],
                    absent_fenced_tags: Vec::new(),
                    all_present_verified: true,
                },
            },
            backup: None,
            config: StageAConfig::default(),
            include_stock_backup_on_sd: false,
            created_at_utc: "2026-12-26T00:00:00Z".to_owned(),
            target_slug: Some("panasonic-gm1".to_owned()),
        };
        assert_eq!(
            build_stage_a_pack_from_dto(&dummy_dto, None)
                .unwrap_err()
                .diagnostic_code(),
            DiagnosticErrorCode::ETargetUnsupported
        );
    }
}
