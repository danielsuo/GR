//! `fujifilm-x-half-wasm` — thin, `#![forbid(unsafe_code)]`, zero-duplication `wasm-bindgen`
//! wrapper over [`gr_fw::targets::fujifilm_xhalf`] executed inside the dedicated Web Worker
//! (`web/fujifilm-x-half/worker.js`) of the static `x.5`
//! consumer Web App / PWA (`docs/fujifilm-x-half.md` §8).
//!
//! All firmware recognition, streaming SHA-256 / `SUNP BURN FILE` checksum & 4-byte patching,
//! `G1`–`G8` pre-flight gates, EP0 `0xC2`/`0xC0` packet framing, `1,024`-byte `g_dbg` parsing,
//! Tier-1 `DUMP_MTD_SCRIPT` & tamper-evident `BackupManifest` verification, `FIF1` calibration
//! inspection, store-mode backup ZIP assembly/reading, offline Adobe DNG 1.4 conversion, and
//! allowlist-only non-PII diagnostic + issue URL generation execute in `x5-core`. Neither `web/`
//! nor `fujifilm-x-half-wasm` exposes arbitrary raw USB command construction or any `--skip-backup` / `--force`
//! escape hatch.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gr_fw::targets::fujifilm_xhalf::constants::{
    hex_decode_16, hex_decode_32, hex_encode_16, hex_encode_32, sha256_bytes,
    BACKUP_MANIFEST_FILENAME, BRN_SIZE, COLDDATA_STOCK_USB_NIBBLE, DEFAULT_MAX_LSC_GAIN,
    ENABLE_TEST_CANONICAL_CONTENT, ENABLE_TEST_FILENAME, EP0_G_DBG_LEN, EXTRA_VFS_SPECS,
    FPUPDATE_FILENAME, FPUPDATE_SIZE, HDR3_SPECS, MAX_GITHUB_ISSUE_URL_BYTES,
    MIN_BACKUP_SD_FREE_BYTES, MIN_INSTALL_BATTERY_PERCENT, MIN_INSTALL_SD_HEADROOM_BYTES,
    MIN_TRIAL_SD_FREE_BYTES, RECOVERY_BRN_FILENAME, SHA256_STOCK_BRN_HEX,
    SHA256_STOCK_DRAM_CODE_HEX, SHA256_STOCK_FPUPDATE_HEX, SHA256_STOCK_ISP_HEX,
    STOCK_FUJI_DISPLAY_VERSION, STOCK_FUJI_INTERNAL_VERSION, STOCK_FUJI_VERSION, STREAM_CHUNK_SIZE,
    TARGET_CAMERA_MAKE, TARGET_CAMERA_MODEL, TARGET_FIRMWARE_VERSION, USB_APITEST_CLAIM_INTERFACE,
    USB_APITEST_CONFIG, USB_PID_APITEST, USB_VID_ICATCH, X5_RELEASE_TAG_V200,
};
use gr_fw::targets::fujifilm_xhalf::{
    build_backup_manifest, build_firmware_support_issue_url, build_firmware_support_mailto_url,
    build_github_issue_url, build_mailto_fallback_url,
    check_sd_root_clean as core_check_sd_root_clean, convert_raw_to_dng, encode_icatch_trailer,
    evaluate_preflight_gates, execute_hdr3_restore, execute_tier0_trial, execute_tier1_camera_dump,
    execute_tier2_path_2b, expected_hdr3_restore_files, is_windows_platform,
    locate_zip_central_directory, parse_md5sums, parse_mtd_done_sentinel, parse_raw_file,
    parse_sha256sums, parse_zip_central_directory, resolve_zip_entry_data_offset,
    validate_enable_test_sentinel, verify_dng_integrity, verify_hdr3_restore_readback,
    verify_hdr3_restore_sources, verify_tier0_raw_capture, ActiveView, AppVersion, BackupManifest,
    BackupVerificationInput, BrnReadbackReceipt, BrowserFamily, CfaPattern, CoarseBrowser,
    CoarseOs, ColdBinInfo, ControlTransportKind, CpuArch, Crc32Hasher, DiagnosticCapabilities,
    DiagnosticErrorCode, DiagnosticsSnapshot, DngOptions, Ep0InRequest, Ep0OutTransfer,
    Fif1Archive, FirmwareDiagStatus, FirmwareIdentifier, FirmwareMatch, FirmwareRegistry,
    FirmwareSupportReport, FirmwareVerificationReport, GDbgCompletion, GDbgStatus, GateId,
    GateOutcome, GateReport, Hdr3FileDigest, Hdr3InventorySummary, IssueCategory, LastGate,
    LeniqArchive, LinuxRootBridge, LscArchive, Md5Hasher, MtdDeviceDigest, MtdReceiptAlgorithm,
    ObservedMtdPartition, ObservedVfsFile, OsFamily, PatchProfile, PatchedBrnReceipt, PollPolicy,
    PreflightInput, Raw2DngInputs, RecoveryBrnReceipt, SelectedMode, StagedInstallArtifact,
    StoreZipWriter, StreamingBrnPatcher, StreamingBrnReadbackVerifier,
    StreamingExactReadbackVerifier, StreamingFirmwareVerifier, StreamingRecoveryBrnBuilder,
    Tier0Config, Tier0RawReceipt, Tier1DumpConfig, UsbCameraMode, UsbDeviceInfo, UsbTransport,
    VerifiedStockFirmware, X5Error, ZipCentralEntry, DUMP_MTD_SCRIPT, HDR3_RESTORE_VERIFY_REL_DIR,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use wasm_bindgen::prelude::*;

/// Optional metadata files written into `X5_BACKUP/MTD/` by [`DUMP_MTD_SCRIPT`].
const MTD_META_FILES: [&str; 5] = [
    "proc_mtd.txt",
    "proc_cmdline.txt",
    "proc_cpuinfo.txt",
    "proc_meminfo.txt",
    "mount.txt",
];

/// Format an [`X5Error`] with its closed [`DiagnosticErrorCode`] prefix (`"[E_CODE] message"`) so
/// the worker extracts exact allowlisted error codes without guessing from prose.
fn js_err(err: X5Error) -> JsError {
    JsError::new(&format!("[{}] {err}", err.diagnostic_code().as_str()))
}

fn to_json<T: Serialize + ?Sized>(value: &T) -> Result<String, X5Error> {
    serde_json::to_string(value)
        .map_err(|e| X5Error::DiagnosticsInvalid(format!("JSON encode failed: {e}")))
}

fn to_js_json<T: Serialize + ?Sized>(value: &T) -> Result<String, JsError> {
    to_json(value).map_err(js_err)
}

fn decode_sha256_arg(hex: &str, label: &str) -> Result<[u8; 32], X5Error> {
    hex_decode_32(hex).ok_or_else(|| {
        X5Error::SdReadbackMismatch(format!("{label} must be 64 ASCII hex characters"))
    })
}

// ---------------------------------------------------------------------------
// 1. Authoritative constants, firmware registry & SD preparation assets
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct UsbFilterDto {
    vendor_id: u16,
    product_id: u16,
    configuration: u8,
    claim_interface: u8,
    vendor_interface_class: u8,
}

#[derive(Serialize)]
struct Hdr3SpecDto {
    index: usize,
    vfs_path: &'static str,
    backup_rel_path: &'static str,
    mandatory: bool,
    two_pass_critical: bool,
}

#[derive(Serialize)]
struct ExtraVfsSpecDto {
    vfs_path: &'static str,
    backup_rel_path: &'static str,
    two_pass_critical: bool,
}

#[derive(Serialize)]
struct ProtocolConstantsDto {
    app_release_tag: &'static str,
    crate_version: &'static str,
    target_make: &'static str,
    target_model: &'static str,
    target_firmware: &'static str,
    fuji_version: &'static str,
    fuji_display_version: &'static str,
    fuji_internal_version: &'static str,
    fpupdate_size: u64,
    brn_size: u64,
    stream_chunk_size: usize,
    stock_fpupdate_sha256: &'static str,
    stock_brn_sha256: &'static str,
    stock_isp_sha256: &'static str,
    stock_dram_sha256: &'static str,
    enable_test_filename: &'static str,
    enable_test_size: u64,
    enable_test_sha256: String,
    dump_mtd_rel_path: &'static str,
    dump_mtd_size: u64,
    dump_mtd_sha256: String,
    recovery_brn_filename: &'static str,
    fpupdate_filename: &'static str,
    backup_manifest_filename: &'static str,
    kill_switch_sd_filename: &'static str,
    kill_switch_sd_vfs_path: &'static str,
    min_install_battery_percent: u8,
    min_install_sd_headroom_bytes: u64,
    min_backup_sd_free_bytes: u64,
    min_trial_sd_free_bytes: u64,
    usb: UsbFilterDto,
    hdr3_specs: Vec<Hdr3SpecDto>,
    extra_vfs_specs: Vec<ExtraVfsSpecDto>,
    mtd_meta_files: &'static [&'static str],
}

/// Return all authoritative `x5-core` protocol constants, USB identifiers, file sizes/hashes, and
/// `HDR3` preservation entries as JSON so `web/` duplicates zero protocol values.
#[wasm_bindgen]
pub fn protocol_constants_json() -> Result<String, JsError> {
    let dto = ProtocolConstantsDto {
        app_release_tag: X5_RELEASE_TAG_V200,
        crate_version: env!("CARGO_PKG_VERSION"),
        target_make: TARGET_CAMERA_MAKE,
        target_model: TARGET_CAMERA_MODEL,
        target_firmware: TARGET_FIRMWARE_VERSION,
        fuji_version: STOCK_FUJI_VERSION,
        fuji_display_version: STOCK_FUJI_DISPLAY_VERSION,
        fuji_internal_version: STOCK_FUJI_INTERNAL_VERSION,
        fpupdate_size: FPUPDATE_SIZE,
        brn_size: BRN_SIZE,
        stream_chunk_size: STREAM_CHUNK_SIZE,
        stock_fpupdate_sha256: SHA256_STOCK_FPUPDATE_HEX,
        stock_brn_sha256: SHA256_STOCK_BRN_HEX,
        stock_isp_sha256: SHA256_STOCK_ISP_HEX,
        stock_dram_sha256: SHA256_STOCK_DRAM_CODE_HEX,
        enable_test_filename: ENABLE_TEST_FILENAME,
        enable_test_size: ENABLE_TEST_CANONICAL_CONTENT.len() as u64,
        enable_test_sha256: hex_encode_32(&sha256_bytes(ENABLE_TEST_CANONICAL_CONTENT)),
        dump_mtd_rel_path: "X5_BACKUP/dump_mtd.sh",
        dump_mtd_size: DUMP_MTD_SCRIPT.len() as u64,
        dump_mtd_sha256: hex_encode_32(&sha256_bytes(DUMP_MTD_SCRIPT.as_bytes())),
        recovery_brn_filename: RECOVERY_BRN_FILENAME,
        fpupdate_filename: FPUPDATE_FILENAME,
        backup_manifest_filename: BACKUP_MANIFEST_FILENAME,
        kill_switch_sd_filename: "XHALF.OFF",
        kill_switch_sd_vfs_path: r"D:\XHALF.OFF",
        min_install_battery_percent: MIN_INSTALL_BATTERY_PERCENT,
        min_install_sd_headroom_bytes: MIN_INSTALL_SD_HEADROOM_BYTES,
        min_backup_sd_free_bytes: MIN_BACKUP_SD_FREE_BYTES,
        min_trial_sd_free_bytes: MIN_TRIAL_SD_FREE_BYTES,
        usb: UsbFilterDto {
            vendor_id: USB_VID_ICATCH,
            product_id: USB_PID_APITEST,
            configuration: USB_APITEST_CONFIG,
            claim_interface: USB_APITEST_CLAIM_INTERFACE,
            vendor_interface_class: 0xFF,
        },
        hdr3_specs: HDR3_SPECS
            .iter()
            .map(|s| Hdr3SpecDto {
                index: s.index,
                vfs_path: s.vfs_path,
                backup_rel_path: s.backup_rel_path,
                mandatory: s.mandatory,
                two_pass_critical: s.two_pass_critical,
            })
            .collect(),
        extra_vfs_specs: EXTRA_VFS_SPECS
            .iter()
            .map(|s| ExtraVfsSpecDto {
                vfs_path: s.vfs_path,
                backup_rel_path: s.backup_rel_path,
                two_pass_critical: s.two_pass_critical,
            })
            .collect(),
        mtd_meta_files: &MTD_META_FILES,
    };
    to_js_json(&dto)
}

/// Serialize the built-in [`FirmwareRegistry`] (`Ver.2.00` -> `v2.0.0-x.5.2`).
#[wasm_bindgen]
pub fn firmware_registry_json() -> Result<String, JsError> {
    to_js_json(FirmwareRegistry::builtin().entries())
}

/// Returns the full versioned `changelogs/fujifilm-x-half.md` Markdown text.
#[wasm_bindgen]
pub fn changelog_markdown() -> String {
    gr_fw::targets::fujifilm_xhalf::RELEASE_CHANGELOG_MD.to_owned()
}

/// Return the canonical `2`-byte `EnableTest.txt` sentinel (`b"1\n"`, `SPEC.md` §3.1).
#[wasm_bindgen]
pub fn enable_test_sentinel_bytes() -> Vec<u8> {
    ENABLE_TEST_CANONICAL_CONTENT.to_vec()
}

/// Validate a read-back `EnableTest.txt` buffer (enforces non-empty sentinel + canonical bytes).
#[wasm_bindgen]
pub fn validate_enable_test_bytes(bytes: &[u8]) -> Result<(), JsError> {
    validate_enable_test_sentinel(bytes).map_err(js_err)?;
    if bytes != ENABLE_TEST_CANONICAL_CONTENT {
        return Err(js_err(X5Error::SdReadbackMismatch(
            "EnableTest.txt read-back bytes do not match canonical sentinel".to_string(),
        )));
    }
    Ok(())
}

/// Return the exact read-only BusyBox-v1.23.2-compatible Tier-1 `X5_BACKUP/dump_mtd.sh` script.
#[wasm_bindgen]
pub fn dump_mtd_script_bytes() -> Vec<u8> {
    DUMP_MTD_SCRIPT.as_bytes().to_vec()
}

/// Validate a read-back `X5_BACKUP/dump_mtd.sh` buffer byte-for-byte against [`DUMP_MTD_SCRIPT`].
#[wasm_bindgen]
pub fn validate_dump_mtd_script_bytes(bytes: &[u8]) -> Result<(), JsError> {
    if bytes != DUMP_MTD_SCRIPT.as_bytes() {
        return Err(js_err(X5Error::SdReadbackMismatch(
            "X5_BACKUP/dump_mtd.sh read-back bytes do not match expected script".to_string(),
        )));
    }
    Ok(())
}

/// Case-insensitive SD-root cleanliness check rejecting stale `FPUPDATE.DAT` or `firmware.brn`
/// files before Step 1 SD preparation (`SPEC.md` §8.4, `E_SD_DIRTY_ROOT`).
#[wasm_bindgen]
pub fn check_sd_root_clean(entry_names_json: &str) -> Result<(), JsError> {
    check_sd_root_clean_inner(entry_names_json).map_err(js_err)
}

fn check_sd_root_clean_inner(entry_names_json: &str) -> Result<(), X5Error> {
    let names: Vec<String> = serde_json::from_str(entry_names_json).map_err(|e| {
        X5Error::SdDirtyRoot(format!("invalid SD root directory listing JSON: {e}"))
    })?;
    core_check_sd_root_clean(&names)
}

// ---------------------------------------------------------------------------
// 2. Streaming FirmwareRegistry matcher, G1 verifier, P1 patcher & G6 read-back
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct FirmwareIdentificationDto {
    firmware_match: FirmwareMatch,
    diag_status: &'static str,
    error_code: &'static str,
    support_report: Option<FirmwareSupportReport>,
    support_issue_title: Option<String>,
}

fn build_identification_dto(m: FirmwareMatch) -> FirmwareIdentificationDto {
    let diag_status = FirmwareDiagStatus::from_firmware_match(&m).as_str();
    let error_code = match &m {
        FirmwareMatch::Supported(_) => DiagnosticErrorCode::None,
        FirmwareMatch::UnsupportedVersion { .. } => DiagnosticErrorCode::EFwUnsupportedVersion,
        FirmwareMatch::NotXHalfFirmware { .. } => DiagnosticErrorCode::EFwNotXHalf,
    }
    .as_str();
    let support_report = FirmwareSupportReport::from_match(&m);
    let support_issue_title = support_report
        .as_ref()
        .map(FirmwareSupportReport::issue_title);
    FirmwareIdentificationDto {
        firmware_match: m,
        diag_status,
        error_code,
        support_report,
        support_issue_title,
    }
}

/// Constant-RAM streaming `FPUPDATE.DAT` identifier backed by [`FirmwareRegistry::builtin`].
#[wasm_bindgen]
pub struct WasmFirmwareIdentifier {
    // Feed an owned identifier created from a static-equivalent builtin snapshot on finish; wait:
    // `FirmwareIdentifier<'static>` borrows a `&'static FirmwareRegistry` via `OnceLock`.
    inner: Option<FirmwareIdentifier<'static>>,
}

fn builtin_registry() -> &'static FirmwareRegistry {
    use std::sync::OnceLock;
    static REG: OnceLock<FirmwareRegistry> = OnceLock::new();
    REG.get_or_init(FirmwareRegistry::builtin)
}

impl Default for WasmFirmwareIdentifier {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl WasmFirmwareIdentifier {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: Some(builtin_registry().identify_streaming()),
        }
    }

    pub fn update(&mut self, chunk: &[u8]) -> Result<(), JsError> {
        let Some(id) = self.inner.as_mut() else {
            return Err(JsError::new(
                "[E_FW_HEADER_INVALID] firmware identifier already finalized",
            ));
        };
        id.update(chunk);
        Ok(())
    }

    pub fn finish(&mut self) -> Result<String, JsError> {
        let Some(id) = self.inner.take() else {
            return Err(JsError::new(
                "[E_FW_HEADER_INVALID] firmware identifier already finalized",
            ));
        };
        to_js_json(&build_identification_dto(id.finish()))
    }
}

/// One-shot firmware identification helper for small in-memory slices.
#[wasm_bindgen]
pub fn identify_firmware_once(bytes: &[u8]) -> Result<String, JsError> {
    let m = builtin_registry().identify_bytes(bytes);
    to_js_json(&build_identification_dto(m))
}

#[derive(Serialize)]
struct VerifiedFirmwareDto {
    report: FirmwareVerificationReport,
    witness: VerifiedStockFirmware,
}

/// Single-pass streaming Gate `G1` verifier checking all 11 region SHA-256 digests, headers,
/// `sum_u32 == 0`, `HDR3[0..21]`, template `FIF1` archives, and stock instruction words.
#[wasm_bindgen]
pub struct WasmFirmwareVerifier {
    inner: Option<StreamingFirmwareVerifier>,
}

impl Default for WasmFirmwareVerifier {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl WasmFirmwareVerifier {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: Some(StreamingFirmwareVerifier::new()),
        }
    }

    pub fn update(&mut self, chunk: &[u8]) -> Result<(), JsError> {
        let Some(v) = self.inner.as_mut() else {
            return Err(JsError::new(
                "[E_FW_HEADER_INVALID] firmware verifier already finalized",
            ));
        };
        v.update(chunk).map_err(js_err)
    }

    pub fn finish(&mut self) -> Result<String, JsError> {
        let Some(v) = self.inner.take() else {
            return Err(JsError::new(
                "[E_FW_HEADER_INVALID] firmware verifier already finalized",
            ));
        };
        let report = v.finish().map_err(js_err)?;
        let witness = report.g1_witness();
        to_js_json(&VerifiedFirmwareDto { report, witness })
    }
}

/// Final chunk + verified JSON receipt returned when finishing a streaming `.brn` build.
#[wasm_bindgen]
pub struct WasmStreamFinish {
    tail: Vec<u8>,
    receipt_json: String,
}

#[wasm_bindgen]
impl WasmStreamFinish {
    pub fn tail_bytes(&self) -> Vec<u8> {
        self.tail.clone()
    }

    pub fn receipt_json(&self) -> String {
        self.receipt_json.clone()
    }
}

#[derive(Serialize)]
struct PatchedBrnReceiptView {
    receipt: PatchedBrnReceipt,
    output_size: u64,
    output_brn_sha256_hex: String,
    output_dram_sha256_hex: String,
    output_isp_sha256_hex: String,
    brn_checksum: u32,
    output_sum_u32: u32,
    modified_fw_offsets: Vec<u64>,
    modified_byte_count: usize,
}

/// Constant-memory streaming Path 2B unified `v2.0.0-x.5.2` (`V1`) `.brn` builder (`165,794,154` B, `G1`/`G5`/`I1`/`I4`).
#[wasm_bindgen]
pub struct WasmBrnPatcher {
    inner: Option<StreamingBrnPatcher>,
}

#[wasm_bindgen]
impl WasmBrnPatcher {
    /// Create a Path 2B streaming patcher for canonical unified `v2.0.0-x.5.2` (`PatchProfile::v1()`).
    #[wasm_bindgen(constructor)]
    pub fn new(bump_subversion: bool) -> Result<Self, JsError> {
        let profile = PatchProfile::v1().with_version_bump(bump_subversion);
        let inner = StreamingBrnPatcher::new(&profile).map_err(js_err)?;
        Ok(Self { inner: Some(inner) })
    }

    /// Feed the next `FPUPDATE.DAT` chunk and return the corresponding output `.brn` bytes.
    pub fn push(&mut self, chunk: &[u8]) -> Result<Vec<u8>, JsError> {
        let Some(p) = self.inner.as_mut() else {
            return Err(JsError::new(
                "[E_FW_HEADER_INVALID] streaming patcher already finalized",
            ));
        };
        let mut out = Vec::with_capacity(chunk.len());
        p.push(chunk, &mut |bytes| {
            out.extend_from_slice(bytes);
            Ok(())
        })
        .map_err(js_err)?;
        Ok(out)
    }

    /// Finalize and enforce exact diff set, untouched Stage-1 `ISP`, `sum_u32 == 0`, and SHA-256.
    pub fn finish(&mut self) -> Result<WasmStreamFinish, JsError> {
        let Some(p) = self.inner.take() else {
            return Err(JsError::new(
                "[E_FW_HEADER_INVALID] streaming patcher already finalized",
            ));
        };
        let mut tail = Vec::new();
        let receipt = p
            .finish(&mut |bytes| {
                tail.extend_from_slice(bytes);
                Ok(())
            })
            .map_err(js_err)?;
        let view = PatchedBrnReceiptView {
            output_size: receipt.output_size,
            output_brn_sha256_hex: hex_encode_32(&receipt.output_brn_sha256),
            output_dram_sha256_hex: hex_encode_32(&receipt.output_dram_sha256),
            output_isp_sha256_hex: hex_encode_32(&receipt.output_isp_sha256),
            brn_checksum: receipt.brn_checksum,
            output_sum_u32: receipt.output_sum_u32,
            modified_fw_offsets: receipt.modified_fw_offsets.clone(),
            modified_byte_count: receipt.modified_byte_count,
            receipt,
        };
        let receipt_json = to_js_json(&view)?;
        Ok(WasmStreamFinish { tail, receipt_json })
    }
}

#[derive(Serialize)]
struct RecoveryBrnReceiptView {
    receipt: RecoveryBrnReceipt,
    output_size: u64,
    output_brn_sha256_hex: String,
    output_isp_sha256_hex: String,
    brn_checksum: u32,
    output_sum_u32: u32,
}

/// Constant-memory streaming builder for unsigned stock `firmware.brn` (`165,794,154` B, `§5.5`).
#[wasm_bindgen]
pub struct WasmRecoveryBrnBuilder {
    inner: Option<StreamingRecoveryBrnBuilder>,
}

impl Default for WasmRecoveryBrnBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl WasmRecoveryBrnBuilder {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: Some(StreamingRecoveryBrnBuilder::new()),
        }
    }

    pub fn push(&mut self, chunk: &[u8]) -> Result<Vec<u8>, JsError> {
        let Some(b) = self.inner.as_mut() else {
            return Err(JsError::new(
                "[E_FW_HEADER_INVALID] recovery firmware.brn builder already finalized",
            ));
        };
        let mut out = Vec::with_capacity(chunk.len());
        b.push(chunk, &mut |bytes| {
            out.extend_from_slice(bytes);
            Ok(())
        })
        .map_err(js_err)?;
        Ok(out)
    }

    pub fn finish(&mut self) -> Result<WasmStreamFinish, JsError> {
        let Some(b) = self.inner.take() else {
            return Err(JsError::new(
                "[E_FW_HEADER_INVALID] recovery firmware.brn builder already finalized",
            ));
        };
        let mut tail = Vec::new();
        let receipt = b
            .finish(&mut |bytes| {
                tail.extend_from_slice(bytes);
                Ok(())
            })
            .map_err(js_err)?;
        let view = RecoveryBrnReceiptView {
            output_size: receipt.output_size,
            output_brn_sha256_hex: hex_encode_32(&receipt.output_brn_sha256),
            output_isp_sha256_hex: hex_encode_32(&receipt.output_isp_sha256),
            brn_checksum: receipt.brn_checksum,
            output_sum_u32: receipt.output_sum_u32,
            receipt,
        };
        let receipt_json = to_js_json(&view)?;
        Ok(WasmStreamFinish { tail, receipt_json })
    }
}

#[derive(Serialize)]
struct BrnReadbackReceiptView {
    receipt: BrnReadbackReceipt,
    size: u64,
    sha256_hex: String,
    isp_sha256_hex: String,
    brn_checksum: u32,
    sum_u32: u32,
}

/// Streaming Gate `G6` read-back verifier for a staged `.brn` image on physical SD storage.
#[wasm_bindgen]
pub struct WasmBrnReadbackVerifier {
    inner: Option<StreamingBrnReadbackVerifier>,
}

#[wasm_bindgen]
impl WasmBrnReadbackVerifier {
    #[wasm_bindgen(constructor)]
    pub fn new(expected_sha256_hex: &str) -> Result<Self, JsError> {
        let expected =
            decode_sha256_arg(expected_sha256_hex, "expected_sha256_hex").map_err(js_err)?;
        Ok(Self {
            inner: Some(StreamingBrnReadbackVerifier::new(expected)),
        })
    }

    pub fn update(&mut self, chunk: &[u8]) -> Result<(), JsError> {
        let Some(v) = self.inner.as_mut() else {
            return Err(JsError::new(
                "[E_SD_READBACK_MISMATCH] .brn read-back verifier already finalized",
            ));
        };
        v.update(chunk).map_err(js_err)
    }

    pub fn finish(&mut self) -> Result<String, JsError> {
        let Some(v) = self.inner.take() else {
            return Err(JsError::new(
                "[E_SD_READBACK_MISMATCH] .brn read-back verifier already finalized",
            ));
        };
        let receipt = v.finish().map_err(js_err)?;
        let view = BrnReadbackReceiptView {
            size: receipt.size,
            sha256_hex: hex_encode_32(&receipt.sha256),
            isp_sha256_hex: hex_encode_32(&receipt.isp_sha256),
            brn_checksum: receipt.brn_checksum,
            sum_u32: receipt.sum_u32,
            receipt,
        };
        to_js_json(&view)
    }
}

/// Streaming Gate `G6` exact byte-length + SHA-256 read-back verifier (used for factory-restore
/// `FPUPDATE.DAT`, `EnableTest.txt`, and `X5_BACKUP/dump_mtd.sh`).
#[wasm_bindgen]
pub struct WasmExactReadbackVerifier {
    inner: Option<StreamingExactReadbackVerifier>,
}

#[wasm_bindgen]
impl WasmExactReadbackVerifier {
    #[wasm_bindgen(constructor)]
    pub fn new(expected_size: u64, expected_sha256_hex: &str) -> Result<Self, JsError> {
        let expected =
            decode_sha256_arg(expected_sha256_hex, "expected_sha256_hex").map_err(js_err)?;
        Ok(Self {
            inner: Some(StreamingExactReadbackVerifier::new(expected_size, expected)),
        })
    }

    pub fn update(&mut self, chunk: &[u8]) -> Result<(), JsError> {
        let Some(v) = self.inner.as_mut() else {
            return Err(JsError::new(
                "[E_SD_READBACK_MISMATCH] exact read-back verifier already finalized",
            ));
        };
        v.update(chunk).map_err(js_err)
    }

    pub fn finish(&mut self) -> Result<(), JsError> {
        let Some(v) = self.inner.take() else {
            return Err(JsError::new(
                "[E_SD_READBACK_MISMATCH] exact read-back verifier already finalized",
            ));
        };
        v.finish().map_err(js_err)
    }
}

#[derive(Serialize)]
struct FileDigestDto {
    size: u64,
    sha256: String,
    crc32: u32,
    md5: Option<String>,
}

/// Single-pass streaming SHA-256 + IEEE 802.3 CRC-32 (+ optional BusyBox transport MD5) hasher for
/// Tier-1 backup ingestion and ZIP entry sealing.
#[wasm_bindgen]
pub struct WasmFileDigest {
    size: u64,
    sha256: Sha256,
    crc32: Crc32Hasher,
    md5: Option<Md5Hasher>,
    done: bool,
}

#[wasm_bindgen]
impl WasmFileDigest {
    #[wasm_bindgen(constructor)]
    pub fn new(compute_md5: bool) -> Self {
        Self {
            size: 0,
            sha256: Sha256::new(),
            crc32: Crc32Hasher::new(),
            md5: compute_md5.then(Md5Hasher::new),
            done: false,
        }
    }

    pub fn update(&mut self, chunk: &[u8]) -> Result<(), JsError> {
        if self.done {
            return Err(JsError::new("[E_IO] digest hasher already finalized"));
        }
        self.size = self
            .size
            .checked_add(chunk.len() as u64)
            .ok_or_else(|| JsError::new("[E_IO] digest byte count overflow"))?;
        self.sha256.update(chunk);
        self.crc32.update(chunk);
        if let Some(m) = self.md5.as_mut() {
            m.update(chunk);
        }
        Ok(())
    }

    pub fn finish(&mut self) -> Result<String, JsError> {
        if self.done {
            return Err(JsError::new("[E_IO] digest hasher already finalized"));
        }
        self.done = true;
        let sha: [u8; 32] = std::mem::take(&mut self.sha256).finalize().into();
        let md5 = self.md5.take().map(|m| hex_encode_16(&m.finalize()));
        to_js_json(&FileDigestDto {
            size: self.size,
            sha256: hex_encode_32(&sha),
            crc32: self.crc32.finalize(),
            md5,
        })
    }
}

// ---------------------------------------------------------------------------
// 3. WebUSB EP0 `0xC2`/`0xC0` packet builders & `1,024`-B `g_dbg` parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
struct Ep0OutSetupDto {
    request_type: &'static str,
    recipient: &'static str,
    bm_request_type: u8,
    request: u8,
    value: u16,
    index: u16,
    length: u16,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
struct Ep0InSetupDto {
    request_type: &'static str,
    recipient: &'static str,
    bm_request_type: u8,
    request: u8,
    value: u16,
    index: u16,
    length: u16,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum UsbPlanStepDto {
    Ep0Command {
        setup: Ep0OutSetupDto,
        packet: Vec<u8>,
        poll_interval_ms: u32,
        max_polls: u32,
        /// Non-technical progress label safe to show in the consumer wizard.
        stage: String,
    },
    Sleep {
        duration_ms: u32,
        stage: String,
    },
}

fn transfer_to_step(
    transfer: &Ep0OutTransfer,
    policy: PollPolicy,
    stage: String,
) -> UsbPlanStepDto {
    UsbPlanStepDto::Ep0Command {
        setup: Ep0OutSetupDto {
            request_type: "vendor",
            recipient: "device",
            bm_request_type: transfer.bm_request_type(),
            request: transfer.b_request(),
            value: transfer.w_value(),
            index: transfer.w_index(),
            length: transfer.w_length(),
        },
        packet: transfer.data().to_vec(),
        poll_interval_ms: policy.poll_interval_ms,
        max_polls: policy.max_polls,
        stage,
    }
}

/// Deterministic `UsbTransport` recorder that captures the exact EP0 `0xC2` packet sequence,
/// `PollPolicy` cadence, and inter-command settle delays produced by `x5-core`'s high-level
/// `execute_tier0_trial`, `execute_tier1_camera_dump`, and `execute_tier2_path_2b` workflows.
struct RecordingUsbTransport {
    steps: Vec<UsbPlanStepDto>,
    pending_out: Option<(Ep0OutTransfer, Option<u32>)>,
}

impl RecordingUsbTransport {
    fn new() -> Self {
        Self {
            steps: Vec::new(),
            pending_out: None,
        }
    }

    fn stage_for(transfer: &Ep0OutTransfer) -> String {
        let cmd = core::str::from_utf8(transfer.command_bytes()).unwrap_or("");
        if cmd == "raw 1" {
            "Enable temporary RAW capture".to_string()
        } else if cmd == "raw 0" {
            "Turn off temporary RAW capture".to_string()
        } else if cmd == "mode 0x21" {
            "Prepare still-photo mode".to_string()
        } else if cmd == "snap cap" {
            "Take test photo".to_string()
        } else if cmd.starts_with(r"copy A:\") || cmd.starts_with(r"copy B:\") {
            if cmd.contains(r"D:\X5_BACKUP\VFS_P2\") {
                "Verify camera calibration copy (pass 2 of 2)".to_string()
            } else if cmd.contains(r"D:\X5_BACKUP\VFS_VERIFY\") {
                "Read back restored calibration to SD card".to_string()
            } else {
                "Copy camera calibration to SD card (pass 1 of 2)".to_string()
            }
        } else if cmd.starts_with(r"copy D:\X5_BACKUP\VFS\") {
            "Restore camera calibration file".to_string()
        } else if cmd == "rsvhdr" || cmd.starts_with("rsvfwr ") {
            "Read current camera firmware (read-only)".to_string()
        } else if cmd.starts_with(r"write D:\X5_BACKUP\NAND\FW1.BIN ") {
            "Save current camera firmware snapshot to SD card".to_string()
        } else if cmd == "wifi linux 1" {
            "Start backup helper service".to_string()
        } else if cmd.starts_with("mkdir ") || cmd.starts_with("/usr/bin/ampmount") {
            "Mount SD card for full flash snapshot".to_string()
        } else if cmd.contains("dump_mtd.sh") {
            "Save full read-only flash backup to SD card".to_string()
        } else if cmd.starts_with("w l ") || cmd.starts_with("dcachewb ") {
            "Unlock one-time camera firmware update".to_string()
        } else {
            "Send verified camera command".to_string()
        }
    }

    fn policy_for(transfer: &Ep0OutTransfer, observed_interval_ms: Option<u32>) -> PollPolicy {
        let cmd = core::str::from_utf8(transfer.command_bytes()).unwrap_or("");
        // `snap cap` performs a full still exposure + SD write; always grant LONG_IO headroom.
        if cmd == "snap cap" {
            return PollPolicy::LONG_IO;
        }
        if observed_interval_ms == Some(PollPolicy::LONG_IO.poll_interval_ms) {
            PollPolicy::LONG_IO
        } else {
            PollPolicy::DEFAULT
        }
    }
}

impl UsbTransport for RecordingUsbTransport {
    fn device_info(&self) -> gr_fw::targets::fujifilm_xhalf::Result<UsbDeviceInfo> {
        Ok(UsbDeviceInfo {
            vendor_id: USB_VID_ICATCH,
            product_id: USB_PID_APITEST,
            mode: UsbCameraMode::ApiTest,
        })
    }

    fn control_out(
        &mut self,
        transfer: &Ep0OutTransfer,
    ) -> gr_fw::targets::fujifilm_xhalf::Result<()> {
        self.pending_out = Some((transfer.clone(), None));
        Ok(())
    }

    fn control_in(
        &mut self,
        _request: &Ep0InRequest,
    ) -> gr_fw::targets::fujifilm_xhalf::Result<Vec<u8>> {
        let mut buf = vec![0u8; EP0_G_DBG_LEN];
        if let Some((ref transfer, observed_sleep)) = self.pending_out {
            if observed_sleep.is_none() {
                // First poll returns Pending (`status = 0`) so CommandSession emits one poll
                // interval via `sleep_ms`, exposing the exact PollPolicy selected by `x5-core`.
                return Ok(buf);
            }
            let policy = Self::policy_for(transfer, observed_sleep);
            let stage = Self::stage_for(transfer);
            self.steps.push(transfer_to_step(transfer, policy, stage));
        }
        self.pending_out = None;
        // Complete: `Inputlen == 0` (`+0x08`) and `status == 1` (`+0x10`).
        buf[0x10..0x14].copy_from_slice(&1u32.to_le_bytes());
        Ok(buf)
    }

    fn sleep_ms(&mut self, ms: u32) {
        if let Some((_, ref mut slot)) = self.pending_out {
            if slot.is_none() {
                *slot = Some(ms);
                return;
            }
        }
        self.steps.push(UsbPlanStepDto::Sleep {
            duration_ms: ms,
            stage: "Wait for camera backup helper to settle".to_string(),
        });
    }
}

/// Return the canonical EP0 Vendor IN (`0xC0`, `wIndex = 0x0049`, `1,024` B) poll setup descriptor.
#[wasm_bindgen]
pub fn ep0_poll_request_json() -> Result<String, JsError> {
    let req = Ep0InRequest::g_dbg_poll();
    to_js_json(&Ep0InSetupDto {
        request_type: "vendor",
        recipient: "device",
        bm_request_type: req.bm_request_type(),
        request: req.b_request(),
        value: req.w_value(),
        index: req.w_index(),
        length: req.w_length(),
    })
}

#[derive(Serialize)]
struct GDbgStatusDto {
    state: &'static str,
    msg: u32,
    para: u32,
    input_len: u32,
    status: u32,
}

/// Parse a `1,024`-byte EP0 `0xC0`/`0x0049` `g_dbg` buffer via [`GDbgStatus::parse`] and enforce
/// the race-free completion predicate `(Inputlen == 0 && status == 1)` (`SPEC.md` §3.3.1).
#[wasm_bindgen]
pub fn parse_g_dbg(buf: &[u8]) -> Result<String, JsError> {
    let parsed = GDbgStatus::parse(buf).map_err(js_err)?;
    let state = match parsed.completion() {
        GDbgCompletion::Pending => "pending",
        GDbgCompletion::Complete => "complete",
        GDbgCompletion::ErrorLengthOrNul => return Err(js_err(X5Error::UsbEp0Status2)),
        GDbgCompletion::ErrorBadWValue => return Err(js_err(X5Error::UsbEp0Status5)),
        GDbgCompletion::ErrorUnexpected(status) => {
            return Err(js_err(X5Error::UsbEp0UnexpectedStatus {
                status,
                input_len: parsed.input_len,
            }));
        }
    };
    to_js_json(&GDbgStatusDto {
        state,
        msg: parsed.msg,
        para: parsed.para,
        input_len: parsed.input_len,
        status: parsed.status,
    })
}

#[derive(Serialize)]
struct UsbPlanResponse {
    poll_request: Ep0InSetupDto,
    steps: Vec<UsbPlanStepDto>,
    nand_bytes_written: u64,
}

fn poll_setup_dto() -> Ep0InSetupDto {
    let req = Ep0InRequest::g_dbg_poll();
    Ep0InSetupDto {
        request_type: "vendor",
        recipient: "device",
        bm_request_type: req.bm_request_type(),
        request: req.b_request(),
        value: req.w_value(),
        index: req.w_index(),
        length: req.w_length(),
    }
}

/// Build the verified Tier-0 RAM-only sidecar `.RAW` EP0 `0xC2` packet plan (`0` NAND writes).
#[wasm_bindgen]
pub fn plan_tier0_usb_json(enable: bool, trigger_capture: bool) -> Result<String, JsError> {
    let mut rec = RecordingUsbTransport::new();
    let cfg = Tier0Config {
        enable,
        trigger_capture,
        transport: ControlTransportKind::ApiTest,
        poll_policy: PollPolicy::DEFAULT,
    };
    let receipt = execute_tier0_trial(&mut rec, &cfg).map_err(js_err)?;
    to_js_json(&UsbPlanResponse {
        poll_request: poll_setup_dto(),
        steps: rec.steps,
        nand_bytes_written: receipt.nand_bytes_written,
    })
}

/// Gate `G3`: verify a Tier-0 `DSCFxxxx.RAW` capture by parsing its `{iCatCh}` footer and
/// round-tripping through `x5-core`'s DNG 1.4 encoder + integrity self-check.
#[wasm_bindgen]
pub fn verify_tier0_raw_json(raw_bytes: &[u8]) -> Result<String, JsError> {
    let receipt = verify_tier0_raw_capture(raw_bytes).map_err(js_err)?;
    to_js_json(&receipt)
}

/// Build the complete read-only Tier-1 on-camera backup EP0 `0xC2` packet plan (`0` NAND writes):
/// 2-pass `HDR3[0..21]` + supplementary VFS copies, live NAND `FW1.BIN`, and Linux `dump_mtd.sh`.
#[wasm_bindgen]
pub fn plan_tier1_dump_usb_json(use_linux5_fallback: bool) -> Result<String, JsError> {
    let mut rec = RecordingUsbTransport::new();
    let cfg = Tier1DumpConfig {
        linux_bridge: if use_linux5_fallback {
            LinuxRootBridge::SystemIpcd
        } else {
            LinuxRootBridge::AbilityWifi
        },
        ..Tier1DumpConfig::default()
    };
    let receipt = execute_tier1_camera_dump(&mut rec, &cfg).map_err(js_err)?;
    to_js_json(&UsbPlanResponse {
        poll_request: poll_setup_dto(),
        steps: rec.steps,
        nand_bytes_written: receipt.nand_bytes_written,
    })
}

#[derive(Deserialize)]
struct Path2bPlanRequest {
    stock_witness: VerifiedStockFirmware,
    backup_manifest_json: String,
    tier0_receipt: Option<Tier0RawReceipt>,
    bump_subversion: bool,
    patched_build: PatchedBrnReceipt,
    sd_readback: BrnReadbackReceipt,
    battery_percent: u8,
    sd_free_headroom_bytes: u64,
    fresh_boot_confirmed: bool,
}

#[derive(Serialize)]
struct Path2bGateDecisionDto {
    approved: bool,
    gate_report: GateReport,
    failed_gate: Option<GateId>,
    error_code: &'static str,
    error_message: Option<String>,
    camera_fingerprint: Option<String>,
    profile_id: Option<String>,
    poll_request: Option<Ep0InSetupDto>,
    steps: Vec<UsbPlanStepDto>,
}

/// Evaluate all eight pre-flight gates `G1`–`G8` and, if and only if [`ApprovedInstallPlan`] is
/// minted, return the five volatile Path 2B RAM-stub + `dcachewb` EP0 `0xC2` packets (`§4.3.3`).
///
/// There is no parameter or separate function capable of emitting these packets without passing
/// every gate `G1`–`G8`.
#[wasm_bindgen]
pub fn evaluate_and_plan_path_2b_json(request_json: &str) -> Result<String, JsError> {
    let req: Path2bPlanRequest = serde_json::from_str(request_json).map_err(|e| {
        js_err(X5Error::BackupManifestInvalid(format!(
            "invalid Path 2B preflight request: {e}"
        )))
    })?;
    let manifest: BackupManifest = match serde_json::from_str(&req.backup_manifest_json) {
        Ok(m) => m,
        Err(e) => {
            let err = X5Error::BackupManifestInvalid(format!("invalid backup-manifest.json: {e}"));
            let code = err.diagnostic_code();
            return to_js_json(&Path2bGateDecisionDto {
                approved: false,
                gate_report: GateReport {
                    checks: vec![gr_fw::targets::fujifilm_xhalf::GateCheck {
                        gate: GateId::G2,
                        outcome: GateOutcome::Fail,
                        error_code: code,
                    }],
                },
                failed_gate: Some(GateId::G2),
                error_code: code.as_str(),
                error_message: Some(err.to_string()),
                camera_fingerprint: None,
                profile_id: None,
                poll_request: None,
                steps: Vec::new(),
            });
        }
    };
    let profile = PatchProfile::v1().with_version_bump(req.bump_subversion);
    let staged = StagedInstallArtifact::Path2b {
        build: req.patched_build,
        sd_readback: req.sd_readback,
    };
    let input = PreflightInput {
        stock_fw: &req.stock_witness,
        backup_manifest: &manifest,
        tier0_receipt: req.tier0_receipt.as_ref(),
        profile: &profile,
        staged: &staged,
        battery_percent: req.battery_percent,
        sd_free_headroom_bytes: req.sd_free_headroom_bytes,
        fresh_boot_confirmed: req.fresh_boot_confirmed,
    };

    match evaluate_preflight_gates(&input) {
        Ok(plan) => {
            let mut rec = RecordingUsbTransport::new();
            execute_tier2_path_2b(&mut rec, &plan, PollPolicy::DEFAULT).map_err(js_err)?;
            to_js_json(&Path2bGateDecisionDto {
                approved: true,
                gate_report: plan.gate_report().clone(),
                failed_gate: None,
                error_code: DiagnosticErrorCode::None.as_str(),
                error_message: None,
                camera_fingerprint: Some(plan.camera_fingerprint().to_string()),
                profile_id: Some(plan.profile_id().to_string()),
                poll_request: Some(poll_setup_dto()),
                steps: rec.steps,
            })
        }
        Err((report, err)) => {
            let failed_gate = report.last().map(|c| c.gate);
            let error_code = err.diagnostic_code();
            to_js_json(&Path2bGateDecisionDto {
                approved: false,
                gate_report: report,
                failed_gate,
                error_code: error_code.as_str(),
                error_message: Some(err.to_string()),
                camera_fingerprint: None,
                profile_id: None,
                poll_request: None,
                steps: Vec::new(),
            })
        }
    }
}

#[derive(Serialize)]
struct ExpectedHdr3RestoreFileDto {
    vfs_path: String,
    rel_path: String,
    size: u64,
    sha256: String,
}

#[derive(Serialize)]
struct ExpectedHdr3RestoreListDto {
    manifest_sha256: String,
    verify_rel_dir: &'static str,
    files: Vec<ExpectedHdr3RestoreFileDto>,
}

#[derive(Serialize)]
struct Hdr3VerifyReceiptDto {
    manifest_sha256: String,
    verified_files: usize,
}

/// Return the ordered list of per-camera `HDR3` calibration files (plus any standalone
/// `COLDDATA.BIN` / `BADPIX.BIN`) required on the SD card for Path `R3` restore and post-copy
/// `X5_BACKUP/VFS_VERIFY/**` read-back (`SPEC.md` §5.5).
#[wasm_bindgen]
pub fn expected_hdr3_restore_files_json(manifest_json: &str) -> Result<String, JsError> {
    let manifest = BackupManifest::from_json_verified(manifest_json).map_err(js_err)?;
    let records = expected_hdr3_restore_files(&manifest).map_err(js_err)?;
    let mut files = Vec::with_capacity(records.len());
    for rec in records {
        let sha256 = rec.sha256.ok_or_else(|| {
            js_err(X5Error::BackupManifestInvalid(format!(
                "present file {} missing sha256",
                rec.vfs_path
            )))
        })?;
        files.push(ExpectedHdr3RestoreFileDto {
            vfs_path: rec.vfs_path,
            rel_path: rec.rel_path,
            size: rec.size,
            sha256,
        });
    }
    to_js_json(&ExpectedHdr3RestoreListDto {
        manifest_sha256: manifest.manifest_sha256,
        verify_rel_dir: HDR3_RESTORE_VERIFY_REL_DIR,
        files,
    })
}

/// Fail-closed SHA-256 + byte-length check of `X5_BACKUP/VFS/**` (`is_readback == false`) or
/// post-copy `X5_BACKUP/VFS_VERIFY/**` (`is_readback == true`) against a verified manifest.
#[wasm_bindgen]
pub fn verify_hdr3_restore_files_json(
    manifest_json: &str,
    observed_json: &str,
    is_readback: bool,
) -> Result<String, JsError> {
    let manifest = BackupManifest::from_json_verified(manifest_json).map_err(js_err)?;
    let observed: Vec<Hdr3FileDigest> = serde_json::from_str(observed_json).map_err(|e| {
        js_err(X5Error::BackupManifestInvalid(format!(
            "invalid observed HDR3 digest list JSON: {e}"
        )))
    })?;
    let verified_files = if is_readback {
        verify_hdr3_restore_readback(&manifest, &observed).map_err(js_err)?
    } else {
        verify_hdr3_restore_sources(&manifest, &observed).map_err(js_err)?
    };
    to_js_json(&Hdr3VerifyReceiptDto {
        manifest_sha256: manifest.manifest_sha256,
        verified_files,
    })
}

/// Build the hardened post-`firmware.brn`-recovery `HDR3` calibration restore EP0 `0xC2` packet
/// plan from a verified Tier-1 `backup-manifest.json` AND verified physical `X5_BACKUP/VFS/**` SD
/// digests (`SPEC.md` §5.5): refuses to emit any NAND `copy` unless every SD source file matches
/// `{size, sha256}`, schedules every copy under 120 s `PollPolicy::LONG_IO`, and appends immediate
/// post-copy NAND-to-SD read-back copies into `D:\X5_BACKUP\VFS_VERIFY\`.
#[wasm_bindgen]
pub fn plan_hdr3_restore_usb_json(
    manifest_json: &str,
    observed_sd_sources_json: &str,
) -> Result<String, JsError> {
    to_js_json(
        &plan_hdr3_restore_usb_inner(manifest_json, observed_sd_sources_json).map_err(js_err)?,
    )
}

fn plan_hdr3_restore_usb_inner(
    manifest_json: &str,
    observed_sd_sources_json: &str,
) -> Result<UsbPlanResponse, X5Error> {
    let manifest = BackupManifest::from_json_verified(manifest_json)?;
    let observed: Vec<Hdr3FileDigest> =
        serde_json::from_str(observed_sd_sources_json).map_err(|e| {
            X5Error::BackupManifestInvalid(format!("invalid observed SD source digests JSON: {e}"))
        })?;
    let expected = expected_hdr3_restore_files(&manifest)?;
    let nand_bytes_written: u64 = expected.iter().map(|f| f.size).sum();
    let mut rec = RecordingUsbTransport::new();
    execute_hdr3_restore(&mut rec, &manifest, &observed, PollPolicy::LONG_IO)?;
    Ok(UsbPlanResponse {
        poll_request: poll_setup_dto(),
        steps: rec.steps,
        nand_bytes_written,
    })
}

// ---------------------------------------------------------------------------
// 4. Tier-1 `BackupManifest`, `FIF1` calibration inspectors & store-mode ZIP
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct ParsedMtdReceiptsDto {
    algorithm: &'static str,
    sums_filename: &'static str,
    expected_count: usize,
    files: Vec<String>,
}

/// Validate `X5_BACKUP/MTD/DONE` and return which on-device receipt file (`sha256sums.txt` vs
/// BusyBox `md5sums.txt`) and partition count must be present.
#[wasm_bindgen]
pub fn parse_mtd_done_json(done_text: &str) -> Result<String, JsError> {
    let done = parse_mtd_done_sentinel(done_text).map_err(js_err)?;
    let (algorithm, sums_filename) = match done.algorithm {
        MtdReceiptAlgorithm::Sha256 => ("sha256", "sha256sums.txt"),
        MtdReceiptAlgorithm::Md5 => ("md5", "md5sums.txt"),
    };
    to_js_json(&ParsedMtdReceiptsDto {
        algorithm,
        sums_filename,
        expected_count: done.count,
        files: Vec::new(),
    })
}

/// Parse `MTD/DONE` + `MTD/{sha256sums,md5sums}.txt` and return the ordered `mtd<N>.bin` list to
/// stream-hash from the SD card.
#[wasm_bindgen]
pub fn parse_mtd_receipts_json(done_text: &str, sums_text: &str) -> Result<String, JsError> {
    let done = parse_mtd_done_sentinel(done_text).map_err(js_err)?;
    let (algorithm, sums_filename, files) = match done.algorithm {
        MtdReceiptAlgorithm::Sha256 => {
            let rows = parse_sha256sums(sums_text).map_err(js_err)?;
            (
                "sha256",
                "sha256sums.txt",
                rows.into_iter().map(|(n, _)| n).collect(),
            )
        }
        MtdReceiptAlgorithm::Md5 => {
            let rows = parse_md5sums(sums_text).map_err(js_err)?;
            (
                "md5",
                "md5sums.txt",
                rows.into_iter().map(|(n, _)| n).collect(),
            )
        }
    };
    to_js_json(&ParsedMtdReceiptsDto {
        algorithm,
        sums_filename,
        expected_count: done.count,
        files,
    })
}

#[derive(Serialize)]
struct VerifiedManifestSummaryDto {
    manifest_json: String,
    manifest: BackupManifest,
    short_fingerprint: String,
    present_hdr3_count: usize,
    hdr3_inventory: Hdr3InventorySummary,
    hdr3_summary_line: String,
    present_extra_count: usize,
    mtd_partition_count: usize,
    has_calibrated_lsciq: bool,
    stock_usb_mode: bool,
}

fn summarize_manifest(manifest: BackupManifest) -> Result<VerifiedManifestSummaryDto, X5Error> {
    manifest.verify()?;
    let manifest_json = manifest.to_json_pretty()?;
    // Round-trip verify identical to `fujifilm-x-half-cli`.
    let verified = BackupManifest::from_json_verified(&manifest_json)?;
    let short_fingerprint = verified.short_fingerprint().to_string();
    let hdr3_inventory = verified.hdr3_inventory();
    let hdr3_summary_line = hdr3_inventory.summary_line();
    let present_hdr3_count = hdr3_inventory.present_count;
    let present_extra_count = verified
        .extra_vfs_files
        .iter()
        .filter(|f| f.present)
        .count();
    let mtd_partition_count = verified.mtd_partitions.len();
    let has_calibrated_lsciq = verified.lsciq.per_unit_calibrated;
    let stock_usb_mode = verified.cold_bin.stock_usb_mode;
    Ok(VerifiedManifestSummaryDto {
        manifest_json,
        manifest: verified,
        short_fingerprint,
        present_hdr3_count,
        hdr3_inventory,
        hdr3_summary_line,
        present_extra_count,
        mtd_partition_count,
        has_calibrated_lsciq,
        stock_usb_mode,
    })
}

#[derive(Clone, Copy)]
struct ObservedMtdDigest {
    size: u64,
    sha256: [u8; 32],
    md5: Option<[u8; 16]>,
}

/// Incremental Tier-1 [`BackupManifest`] builder that accepts small VFS files directly and
/// streaming SHA-256/MD5 digests for multi-megabyte `FW1.BIN`, `mtd<N>.bin`, and `firmware.brn`.
#[wasm_bindgen]
pub struct WasmBackupManifestBuilder {
    created_at_utc: String,
    pass1: BTreeMap<String, Vec<u8>>,
    pass2: BTreeMap<String, Vec<u8>>,
    fw1: Option<(u64, [u8; 32])>,
    done_text: Option<String>,
    proc_mtd_text: Option<String>,
    device_receipts: Vec<(String, MtdDeviceDigest)>,
    mtd_observed: BTreeMap<String, ObservedMtdDigest>,
    recovery_brn: Option<(u64, [u8; 32])>,
}

#[wasm_bindgen]
impl WasmBackupManifestBuilder {
    #[wasm_bindgen(constructor)]
    pub fn new(created_at_utc: String) -> Self {
        Self {
            created_at_utc,
            pass1: BTreeMap::new(),
            pass2: BTreeMap::new(),
            fw1: None,
            done_text: None,
            proc_mtd_text: None,
            device_receipts: Vec::new(),
            mtd_observed: BTreeMap::new(),
            recovery_brn: None,
        }
    }

    pub fn add_vfs_pass1(&mut self, vfs_path: String, bytes: Vec<u8>) {
        self.pass1.insert(vfs_path, bytes);
    }

    pub fn add_vfs_pass2(&mut self, vfs_path: String, bytes: Vec<u8>) {
        self.pass2.insert(vfs_path, bytes);
    }

    pub fn set_fw1(&mut self, size: u64, sha256_hex: &str) -> Result<(), JsError> {
        let sha = hex_decode_32(sha256_hex).ok_or_else(|| {
            js_err(X5Error::BackupManifestInvalid(
                "FW1.BIN sha256 must be 64 ASCII hex chars".to_string(),
            ))
        })?;
        self.fw1 = Some((size, sha));
        Ok(())
    }

    pub fn set_mtd_receipts(
        &mut self,
        done_text: String,
        sums_text: &str,
        proc_mtd_text: Option<String>,
    ) -> Result<(), JsError> {
        let done = parse_mtd_done_sentinel(&done_text).map_err(js_err)?;
        self.device_receipts = match done.algorithm {
            MtdReceiptAlgorithm::Sha256 => parse_sha256sums(sums_text)
                .map_err(js_err)?
                .into_iter()
                .map(|(n, d)| (n, MtdDeviceDigest::Sha256(d)))
                .collect(),
            MtdReceiptAlgorithm::Md5 => parse_md5sums(sums_text)
                .map_err(js_err)?
                .into_iter()
                .map(|(n, d)| (n, MtdDeviceDigest::Md5(d)))
                .collect(),
        };
        self.done_text = Some(done_text);
        self.proc_mtd_text = proc_mtd_text;
        Ok(())
    }

    pub fn add_mtd_partition(
        &mut self,
        name: String,
        size: u64,
        host_sha256_hex: &str,
        host_md5_hex: Option<String>,
    ) -> Result<(), JsError> {
        let sha = hex_decode_32(host_sha256_hex).ok_or_else(|| {
            js_err(X5Error::BackupMtdMismatch(
                "MTD host_sha256 must be 64 ASCII hex chars".to_string(),
            ))
        })?;
        let md5 = match host_md5_hex {
            Some(ref h) => Some(hex_decode_16(h).ok_or_else(|| {
                js_err(X5Error::BackupMtdMismatch(
                    "MTD host_md5 must be 32 ASCII hex chars".to_string(),
                ))
            })?),
            None => None,
        };
        self.mtd_observed.insert(
            name,
            ObservedMtdDigest {
                size,
                sha256: sha,
                md5,
            },
        );
        Ok(())
    }

    pub fn set_recovery_brn(&mut self, size: u64, sha256_hex: &str) -> Result<(), JsError> {
        let sha = hex_decode_32(sha256_hex).ok_or_else(|| {
            js_err(X5Error::BackupRecoveryMissing(
                "recovery firmware.brn sha256 must be 64 ASCII hex chars".to_string(),
            ))
        })?;
        self.recovery_brn = Some((size, sha));
        Ok(())
    }

    pub fn build_verified_json(&self) -> Result<String, JsError> {
        let (fw1_size, fw1_sha256) = self.fw1.ok_or_else(|| {
            js_err(X5Error::BackupMissingFile {
                path: r"D:\X5_BACKUP\NAND\FW1.BIN".to_string(),
            })
        })?;
        let (recovery_brn_size, recovery_brn_sha256) = self.recovery_brn.ok_or_else(|| {
            js_err(X5Error::BackupRecoveryMissing(
                "unsigned stock recovery firmware.brn has not been generated yet".to_string(),
            ))
        })?;
        let done_text = self.done_text.as_deref().ok_or_else(|| {
            js_err(X5Error::BackupMtdMismatch(
                "missing atomic X5_BACKUP/MTD/DONE sentinel".to_string(),
            ))
        })?;

        let mut vfs_files = Vec::with_capacity(HDR3_SPECS.len() + EXTRA_VFS_SPECS.len());
        for spec in &HDR3_SPECS {
            vfs_files.push(ObservedVfsFile {
                vfs_path: spec.vfs_path,
                pass1: self.pass1.get(spec.vfs_path).map(Vec::as_slice),
                pass2: self.pass2.get(spec.vfs_path).map(Vec::as_slice),
            });
        }
        for spec in &EXTRA_VFS_SPECS {
            vfs_files.push(ObservedVfsFile {
                vfs_path: spec.vfs_path,
                pass1: self.pass1.get(spec.vfs_path).map(Vec::as_slice),
                pass2: self.pass2.get(spec.vfs_path).map(Vec::as_slice),
            });
        }

        let mut mtd_partitions = Vec::with_capacity(self.device_receipts.len());
        for (name, device_digest) in &self.device_receipts {
            let obs = self.mtd_observed.get(name).copied().ok_or_else(|| {
                js_err(X5Error::BackupMtdMismatch(format!(
                    "missing dumped MTD image {name}"
                )))
            })?;
            mtd_partitions.push(ObservedMtdPartition {
                name: name.clone(),
                size: obs.size,
                host_sha256: obs.sha256,
                host_md5: obs.md5,
                device_digest: *device_digest,
            });
        }

        let manifest = build_backup_manifest(&BackupVerificationInput {
            created_at_utc: self.created_at_utc.clone(),
            vfs_files,
            fw1_size,
            fw1_sha256,
            mtd_partitions,
            proc_mtd: self.proc_mtd_text.as_deref(),
            mtd_done: Some(done_text),
            recovery_brn_size,
            recovery_brn_sha256,
        })
        .map_err(js_err)?;

        let summary = summarize_manifest(manifest).map_err(js_err)?;
        to_js_json(&summary)
    }
}

/// Verify an existing `backup-manifest.json` (tamper-evident `manifest_sha256` seal, `G2` stock
/// `FW1.BIN`, all 21 `HDR3` rules, `LSCIQ.BIN` `FIF1`, `MTD` receipts, and `firmware.brn`).
#[wasm_bindgen]
pub fn verify_backup_manifest_json(manifest_json: &str) -> Result<String, JsError> {
    let manifest = BackupManifest::from_json_verified(manifest_json).map_err(js_err)?;
    let summary = summarize_manifest(manifest).map_err(js_err)?;
    to_js_json(&summary)
}

#[derive(Serialize)]
struct LsciqSummaryDto {
    size: usize,
    sha256: String,
    table_count: usize,
    has_calibrated_per_unit: bool,
}

/// Validate an `LSCIQ.BIN` `FIF1` lens-shading archive before caching it in IndexedDB (`§6.3`).
#[wasm_bindgen]
pub fn inspect_lsciq_fif1_json(bytes: &[u8]) -> Result<String, JsError> {
    let lsc = LscArchive::parse(bytes).map_err(js_err)?;
    to_js_json(&LsciqSummaryDto {
        size: bytes.len(),
        sha256: hex_encode_32(&sha256_bytes(bytes)),
        table_count: lsc.tables.len(),
        has_calibrated_per_unit: lsc.has_calibrated_per_unit(),
    })
}

#[derive(Serialize)]
struct LeniqSummaryDto {
    size: usize,
    sha256: String,
    ca_count: usize,
    ldc_table_count: usize,
    lsc_table_count: usize,
    warp_ready: bool,
}

/// Validate a `LENIQ.BIN` `FIF1` lens-correction archive before caching it in IndexedDB (`§6.4`).
#[wasm_bindgen]
pub fn inspect_leniq_fif1_json(bytes: &[u8]) -> Result<String, JsError> {
    let leniq = LeniqArchive::parse(bytes).map_err(js_err)?;
    let warp_ready = leniq.fit_warp_rectilinear(None).is_ok();
    to_js_json(&LeniqSummaryDto {
        size: bytes.len(),
        sha256: hex_encode_32(&sha256_bytes(bytes)),
        ca_count: leniq.ca_count,
        ldc_table_count: leniq.ldc_tables.len(),
        lsc_table_count: leniq.lsc_tables.len(),
        warp_ready,
    })
}

#[derive(Serialize)]
struct ColdBinSummaryDto {
    size: usize,
    camera_fingerprint: String,
    short_fingerprint: String,
    colddata_offset: usize,
    retail_flag: u8,
    stock_usb_mode: bool,
}

/// Validate a `COLD.BIN` `FIF1` archive (`COLDDATA.BIN` @ `+0x80`) and return its local-only
/// fingerprint (`SHA-256(COLD.BIN)`) and stock USB-mode status.
#[wasm_bindgen]
pub fn inspect_cold_bin_fif1_json(bytes: &[u8]) -> Result<String, JsError> {
    let info = ColdBinInfo::parse(bytes).map_err(js_err)?;
    let fp = hex_encode_32(&info.cold_bin_sha256);
    let short_fingerprint = fp[..8].to_string();
    to_js_json(&ColdBinSummaryDto {
        size: info.total_size,
        camera_fingerprint: fp,
        short_fingerprint,
        colddata_offset: info.colddata_offset,
        retail_flag: info.retail_flag,
        stock_usb_mode: (info.usb_mode & 0x000F) == COLDDATA_STOCK_USB_NIBBLE,
    })
}

#[derive(Serialize)]
struct Fif1MemberDto {
    name: String,
    offset: usize,
    size: usize,
}

#[derive(Serialize)]
struct Fif1SummaryDto {
    total_len: usize,
    header_checksum: u16,
    members: Vec<Fif1MemberDto>,
}

/// Validate any `FIF1` calibration archive header and member table.
#[wasm_bindgen]
pub fn inspect_fif1_archive_json(bytes: &[u8]) -> Result<String, JsError> {
    let fif = Fif1Archive::parse(bytes).map_err(js_err)?;
    to_js_json(&Fif1SummaryDto {
        total_len: fif.total_len(),
        header_checksum: fif.header_checksum(),
        members: fif
            .entries()
            .iter()
            .map(|e| Fif1MemberDto {
                name: e.name.clone(),
                offset: e.offset,
                size: e.size,
            })
            .collect(),
    })
}

/// Streaming Store-mode (`compression = 0`) ZIP archive writer for Step 3 `x.5-backup-*.zip` export.
#[wasm_bindgen]
pub struct WasmStoreZipWriter {
    inner: Option<StoreZipWriter>,
}

impl Default for WasmStoreZipWriter {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl WasmStoreZipWriter {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: Some(StoreZipWriter::new()),
        }
    }

    pub fn begin_entry(&mut self, path: &str, size: u64, crc32: u32) -> Result<Vec<u8>, JsError> {
        let Some(w) = self.inner.as_mut() else {
            return Err(JsError::new(
                "[E_BACKUP_MANIFEST_INVALID] ZIP writer already finalized",
            ));
        };
        w.begin_entry(path, size, crc32).map_err(js_err)
    }

    pub fn update_entry(&mut self, chunk: &[u8]) -> Result<(), JsError> {
        let Some(w) = self.inner.as_mut() else {
            return Err(JsError::new(
                "[E_BACKUP_MANIFEST_INVALID] ZIP writer already finalized",
            ));
        };
        w.update_entry(chunk).map_err(js_err)
    }

    pub fn end_entry(&mut self) -> Result<(), JsError> {
        let Some(w) = self.inner.as_mut() else {
            return Err(JsError::new(
                "[E_BACKUP_MANIFEST_INVALID] ZIP writer already finalized",
            ));
        };
        w.end_entry().map_err(js_err)
    }

    pub fn add_bytes(&mut self, path: &str, data: &[u8]) -> Result<Vec<u8>, JsError> {
        let Some(w) = self.inner.as_mut() else {
            return Err(JsError::new(
                "[E_BACKUP_MANIFEST_INVALID] ZIP writer already finalized",
            ));
        };
        w.add_bytes(path, data).map_err(js_err)
    }

    pub fn finish(&mut self) -> Result<Vec<u8>, JsError> {
        let Some(w) = self.inner.take() else {
            return Err(JsError::new(
                "[E_BACKUP_MANIFEST_INVALID] ZIP writer already finalized",
            ));
        };
        w.finish().map_err(js_err)
    }
}

/// Locate a backup `.zip` Central Directory from its trailing `<= 65,636` bytes.
#[wasm_bindgen]
pub fn locate_zip_cd_json(tail: &[u8], total_size: u64) -> Result<String, JsError> {
    let span = locate_zip_central_directory(tail, total_size).map_err(js_err)?;
    to_js_json(&span)
}

/// Parse and validate all file entries in a backup `.zip` Central Directory slice.
#[wasm_bindgen]
pub fn parse_zip_cd_json(
    cd_bytes: &[u8],
    expected_entries: u64,
    archive_size: u64,
) -> Result<String, JsError> {
    let entries =
        parse_zip_central_directory(cd_bytes, expected_entries, archive_size).map_err(js_err)?;
    to_js_json(&entries)
}

/// Validate a ZIP entry's 30-byte Local File Header prefix and return the payload start offset.
#[wasm_bindgen]
pub fn resolve_zip_data_offset(
    entry_json: &str,
    local_hdr_prefix: &[u8],
    archive_size: u64,
) -> Result<u64, JsError> {
    let entry: ZipCentralEntry = serde_json::from_str(entry_json).map_err(|e| {
        js_err(X5Error::BackupManifestInvalid(format!(
            "invalid ZIP entry JSON: {e}"
        )))
    })?;
    resolve_zip_entry_data_offset(&entry, local_hdr_prefix, archive_size).map_err(js_err)
}

// ---------------------------------------------------------------------------
// 5. Offline `raw2dng` Adobe DNG 1.4 encoder & integrity verifier (`§6`)
// ---------------------------------------------------------------------------

#[derive(Default, Deserialize)]
struct WasmDngOptionsInput {
    original_filename: Option<String>,
    orientation: Option<u16>,
    subtract_dak: Option<bool>,
    embed_warp: Option<bool>,
    max_lsc_gain: Option<f32>,
}

#[derive(Serialize)]
struct WasmDngSummaryDto {
    dng_size: usize,
    active_width: u16,
    active_height: u16,
    buffer_width: u16,
    buffer_height: u16,
    cfa: String,
    orientation: u16,
    black_level: [u16; 4],
    white_level: u16,
    raw_data_unique_id_hex: String,
    dak_subtracted: bool,
    lsc_table_applied: Option<String>,
    warp_applied: bool,
    exif_embedded: bool,
    gps_embedded: bool,
}

/// Converted DNG 1.4 byte buffer + conversion receipt (moves `dng_bytes` out once without copy).
#[wasm_bindgen]
pub struct WasmDngResult {
    dng_bytes: Vec<u8>,
    summary_json: String,
}

#[wasm_bindgen]
impl WasmDngResult {
    pub fn take_dng_bytes(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.dng_bytes)
    }

    pub fn summary_json(&self) -> String {
        self.summary_json.clone()
    }
}

/// Convert one `DSCFxxxx.RAW` (+ optional `.DAK`, `.JPG`, `LSCIQ.BIN`, `LENIQ.BIN`) into a
/// self-checked Adobe DNG 1.4 file in memory (`SPEC.md` §6, §8.4 Step 5).
#[wasm_bindgen]
pub fn convert_raw_to_dng_wasm(
    raw_bytes: &[u8],
    dak_bytes: Option<Vec<u8>>,
    jpeg_bytes: Option<Vec<u8>>,
    lsciq_bytes: Option<Vec<u8>>,
    leniq_bytes: Option<Vec<u8>>,
    options_json: &str,
) -> Result<WasmDngResult, JsError> {
    let parsed_opts: WasmDngOptionsInput = if options_json.trim().is_empty() {
        WasmDngOptionsInput::default()
    } else {
        serde_json::from_str(options_json).map_err(|e| {
            js_err(X5Error::RawTrailerInvalid(format!(
                "invalid DNG options JSON: {e}"
            )))
        })?
    };

    let options = DngOptions {
        original_filename: parsed_opts.original_filename,
        black_level: None,
        white_level: None,
        orientation: parsed_opts.orientation,
        subtract_dak: parsed_opts.subtract_dak.unwrap_or(true),
        max_lsc_gain: parsed_opts.max_lsc_gain.unwrap_or(DEFAULT_MAX_LSC_GAIN),
        embed_warp: parsed_opts.embed_warp.unwrap_or(false),
    };
    let inputs = Raw2DngInputs {
        raw_bytes,
        dak_bytes: dak_bytes.as_deref(),
        jpeg_bytes: jpeg_bytes.as_deref(),
        lsciq_bytes: lsciq_bytes.as_deref(),
        leniq_bytes: leniq_bytes.as_deref(),
    };

    let out = convert_raw_to_dng(&inputs, &options).map_err(js_err)?;
    // `convert_raw_to_dng` already executes `verify_dng_integrity` internally (§6.5).
    let summary = WasmDngSummaryDto {
        dng_size: out.dng_bytes.len(),
        active_width: out.trailer.active_w,
        active_height: out.trailer.active_h,
        buffer_width: out.trailer.even_w,
        buffer_height: out.trailer.buf_h,
        cfa: format!("{:?}", out.trailer.cfa),
        orientation: out.orientation,
        black_level: out.black_level,
        white_level: out.white_level,
        raw_data_unique_id_hex: hex_encode_16(&out.raw_data_unique_id),
        dak_subtracted: out.dak_subtracted,
        lsc_table_applied: out.lsc_table_applied,
        warp_applied: out.warp_applied,
        exif_embedded: out.exif_embedded,
        gps_embedded: out.gps_embedded,
    };
    let summary_json = to_js_json(&summary)?;
    Ok(WasmDngResult {
        dng_bytes: out.dng_bytes,
        summary_json,
    })
}

/// Inspect and validate the 512-byte `{iCatCh}` footer and exact byte length of a `.RAW` file.
#[wasm_bindgen]
pub fn inspect_raw_trailer_json(raw_bytes: &[u8]) -> Result<String, JsError> {
    let parsed = parse_raw_file(raw_bytes).map_err(js_err)?;
    to_js_json(&parsed.trailer)
}

#[derive(Serialize)]
struct VerifiedDngDto {
    width: u32,
    height: u32,
    active_area: [u32; 4],
    default_crop_size: [u32; 2],
    orientation: u16,
    dng_version: [u8; 4],
    gain_map_count: u32,
    warp_opcode_count: u32,
}

/// Run the `SPEC.md` §6.5 DNG 1.4 structural, opcode, `RawDataUniqueID`, and bit-exact pixel
/// round-trip integrity check on a `.DNG` against its source `.RAW` (when no `.DAK` was subtracted).
#[wasm_bindgen]
pub fn verify_dng_against_raw_json(
    dng_bytes: &[u8],
    raw_bytes: &[u8],
    raw_data_unique_id_hex: &str,
) -> Result<String, JsError> {
    let parsed = parse_raw_file(raw_bytes).map_err(js_err)?;
    let raw_uid = hex_decode_16(raw_data_unique_id_hex).ok_or_else(|| {
        js_err(X5Error::DngSelfCheck(
            "raw_data_unique_id_hex must be 32 ASCII hex characters".to_string(),
        ))
    })?;
    let s = verify_dng_integrity(dng_bytes, parsed.pixels_le, &raw_uid).map_err(js_err)?;
    to_js_json(&VerifiedDngDto {
        width: s.width,
        height: s.height,
        active_area: s.active_area,
        default_crop_size: s.default_crop_size,
        orientation: s.orientation,
        dng_version: s.dng_version,
        gain_map_count: s.gain_map_count,
        warp_opcode_count: s.warp_opcode_count,
    })
}

/// Encode a canonical 512-byte `{iCatCh}` Bayer RAW footer via [`encode_icatch_trailer`] (used by
/// browser self-tests so test harnesses never hand-assemble `{iCatCh}` trailers).
#[wasm_bindgen]
pub fn encode_icatch_trailer_bytes(
    active_w: u16,
    active_h: u16,
    cfa: &str,
) -> Result<Vec<u8>, JsError> {
    let pattern = match cfa.to_ascii_uppercase().as_str() {
        "RGGB" => CfaPattern::Rggb,
        "GRBG" => CfaPattern::Grbg,
        "GBRG" => CfaPattern::Gbrg,
        "BGGR" => CfaPattern::Bggr,
        _ => {
            return Err(js_err(X5Error::RawTrailerInvalid(format!(
                "unsupported CFA pattern {cfa:?}"
            ))));
        }
    };
    let footer = encode_icatch_trailer(active_w, active_h, pattern).map_err(js_err)?;
    Ok(footer.to_vec())
}

// ---------------------------------------------------------------------------
// 6. OS detection, allowlist `DiagnosticsSnapshot` & issue / fallback URLs
// ---------------------------------------------------------------------------

/// Windows v1 detection contract (`SPEC.md` §8.3.2), delegating directly to `x5-core`.
#[wasm_bindgen]
pub fn detect_windows_platform(ua_ch_platform: Option<String>, user_agent: Option<String>) -> bool {
    is_windows_platform(ua_ch_platform.as_deref(), user_agent.as_deref())
}

#[derive(Deserialize)]
struct UaBrandInput {
    brand: String,
    version: String,
}

#[derive(Serialize)]
struct CoarseEnvironmentDto {
    is_windows: bool,
    os_family: OsFamily,
    os_major: Option<u16>,
    os_label: String,
    arch: CpuArch,
    browser_family: BrowserFamily,
    browser_major: Option<u16>,
    browser_label: String,
}

fn parse_leading_major(raw: &str) -> Option<u16> {
    let trimmed = raw.trim();
    let digits: String = trimmed
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .map(|b| b as char)
        .collect();
    if digits.is_empty() {
        return None;
    }
    let val: u16 = digits.parse().ok()?;
    (1..=999).contains(&val).then_some(val)
}

fn extract_major_after(ua: &str, marker: &str) -> Option<u16> {
    let idx = ua.find(marker)?;
    parse_leading_major(&ua[idx + marker.len()..])
}

fn classify_os(
    ua_ch_platform: Option<&str>,
    ua_ch_platform_version: Option<&str>,
    user_agent: Option<&str>,
) -> CoarseOs {
    let is_win = is_windows_platform(ua_ch_platform, user_agent);
    let ch_major = ua_ch_platform_version.and_then(parse_leading_major);
    if is_win {
        // Chromium UA-CH maps Windows 11 to platformVersion major >= 13 and Windows 10 to 1..=12.
        // Legacy UA freezes at "Windows NT 10.0" for both 10 and 11, so leave major unset without UA-CH.
        let win_major = ch_major.map(|m| if m >= 13 { 11 } else { 10 });
        return CoarseOs::new(OsFamily::Windows, win_major);
    }

    if let Some(p) = ua_ch_platform.map(str::trim).filter(|s| !s.is_empty()) {
        let lower = p.to_ascii_lowercase();
        if lower == "macos" || lower == "mac os x" {
            return CoarseOs::new(OsFamily::MacOs, ch_major);
        }
        if lower == "chrome os" || lower == "chromeos" {
            return CoarseOs::new(OsFamily::ChromeOs, ch_major);
        }
        if lower == "android" {
            return CoarseOs::new(OsFamily::Android, ch_major);
        }
        if lower == "ios" || lower == "ipados" {
            return CoarseOs::new(OsFamily::Ios, ch_major);
        }
        if lower == "linux" {
            return CoarseOs::new(OsFamily::Linux, None);
        }
    }

    if let Some(ua) = user_agent {
        if ua.contains("CrOS") {
            return CoarseOs::new(OsFamily::ChromeOs, None);
        }
        if ua.contains("Android") {
            return CoarseOs::new(OsFamily::Android, extract_major_after(ua, "Android "));
        }
        if ua.contains("iPhone") || ua.contains("iPad") || ua.contains("iPod") {
            let major = extract_major_after(ua, "CPU iPhone OS ")
                .or_else(|| extract_major_after(ua, "CPU OS "));
            return CoarseOs::new(OsFamily::Ios, major);
        }
        if ua.contains("Mac OS X") || ua.contains("Macintosh") {
            return CoarseOs::new(OsFamily::MacOs, extract_major_after(ua, "Mac OS X "));
        }
        if ua.contains("Linux") {
            return CoarseOs::new(OsFamily::Linux, None);
        }
    }

    CoarseOs::new(OsFamily::Unknown, None)
}

fn classify_arch(ua_ch_arch: Option<&str>, ua_ch_bitness: Option<&str>) -> CpuArch {
    let Some(raw) = ua_ch_arch.map(str::trim).filter(|s| !s.is_empty()) else {
        return CpuArch::Unknown;
    };
    let bitness = ua_ch_bitness.map(str::trim).unwrap_or("");
    match raw.to_ascii_lowercase().as_str() {
        "arm64" | "aarch64" => CpuArch::Arm64,
        "arm" if bitness != "32" => CpuArch::Arm64,
        "x86_64" | "amd64" | "x64" => CpuArch::X86_64,
        "x86" if bitness != "32" => CpuArch::X86_64,
        _ => CpuArch::Unknown,
    }
}

fn classify_browser(ua_ch_brands_json: Option<&str>, user_agent: Option<&str>) -> CoarseBrowser {
    if let Some(brands) =
        ua_ch_brands_json.and_then(|json| serde_json::from_str::<Vec<UaBrandInput>>(json).ok())
    {
        for (needle, family) in [
            ("microsoft edge", BrowserFamily::Edge),
            ("google chrome", BrowserFamily::Chrome),
            ("chromium", BrowserFamily::Chromium),
        ] {
            if let Some(b) = brands
                .iter()
                .find(|b| b.brand.trim().eq_ignore_ascii_case(needle))
            {
                return CoarseBrowser::new(family, parse_leading_major(&b.version));
            }
        }
    }

    if let Some(ua) = user_agent {
        if let Some(m) = extract_major_after(ua, "Edg/")
            .or_else(|| extract_major_after(ua, "EdgiOS/"))
            .or_else(|| extract_major_after(ua, "EdgA/"))
        {
            return CoarseBrowser::new(BrowserFamily::Edge, Some(m));
        }
        if let Some(m) =
            extract_major_after(ua, "Firefox/").or_else(|| extract_major_after(ua, "FxiOS/"))
        {
            return CoarseBrowser::new(BrowserFamily::Firefox, Some(m));
        }
        if let Some(m) = extract_major_after(ua, "Chromium/") {
            return CoarseBrowser::new(BrowserFamily::Chromium, Some(m));
        }
        if let Some(m) =
            extract_major_after(ua, "Chrome/").or_else(|| extract_major_after(ua, "CriOS/"))
        {
            return CoarseBrowser::new(BrowserFamily::Chrome, Some(m));
        }
        if ua.contains("Safari/") {
            return CoarseBrowser::new(BrowserFamily::Safari, extract_major_after(ua, "Version/"));
        }
    }

    CoarseBrowser::new(BrowserFamily::Unknown, None)
}

/// Convert raw browser UA-CH / UA hints into closed, coarse, non-PII `x5-core` OS, architecture,
/// and browser enums (immediately discarding the raw `User-Agent` string, `SPEC.md` §8.3.2, §8.6.3).
#[wasm_bindgen]
pub fn detect_coarse_environment_json(
    ua_ch_platform: Option<String>,
    ua_ch_platform_version: Option<String>,
    ua_ch_arch: Option<String>,
    ua_ch_bitness: Option<String>,
    ua_ch_brands_json: Option<String>,
    user_agent: Option<String>,
) -> Result<String, JsError> {
    let is_windows = is_windows_platform(ua_ch_platform.as_deref(), user_agent.as_deref());
    let os = classify_os(
        ua_ch_platform.as_deref(),
        ua_ch_platform_version.as_deref(),
        user_agent.as_deref(),
    );
    let arch = classify_arch(ua_ch_arch.as_deref(), ua_ch_bitness.as_deref());
    let browser = classify_browser(ua_ch_brands_json.as_deref(), user_agent.as_deref());
    to_js_json(&CoarseEnvironmentDto {
        is_windows,
        os_family: os.family,
        os_major: os.major,
        os_label: os.format_label(),
        arch,
        browser_family: browser.family,
        browser_major: browser.major,
        browser_label: browser.format_label(),
    })
}

#[derive(Deserialize)]
struct FirmwareSupportInput {
    detected_version: Option<String>,
    detected_internal_version: Option<String>,
    sha256: String,
    size_bytes: u64,
}

#[derive(Deserialize)]
struct DiagnosticsBundleRequest {
    app_version: Option<String>,
    category: IssueCategory,
    include_diagnostics: bool,
    os_family: OsFamily,
    os_major: Option<u16>,
    arch: CpuArch,
    browser_family: BrowserFamily,
    browser_major: Option<u16>,
    capabilities: DiagnosticCapabilities,
    fw_status: String,
    active_view: ActiveView,
    selected_mode: SelectedMode,
    last_gate: Option<GateId>,
    last_gate_outcome: Option<GateOutcome>,
    last_error_code: String,
    lsc_cached: bool,
    firmware_report: Option<FirmwareSupportInput>,
    fallback_url: Option<String>,
}

#[derive(Serialize)]
struct DiagnosticsBundleResponse {
    category: &'static str,
    include_diagnostics: bool,
    diagnostics_text: String,
    diagnostics_json: String,
    preview_text: String,
    github_issue_url: String,
    github_url_bytes: usize,
    fallback_url: Option<String>,
    fallback_kind: Option<&'static str>,
}

const ALL_DIAGNOSTIC_ERROR_CODES: &[DiagnosticErrorCode] = &[
    DiagnosticErrorCode::None,
    DiagnosticErrorCode::EFwSizeMismatch,
    DiagnosticErrorCode::EFwSha256Mismatch,
    DiagnosticErrorCode::EFwUnsupportedVersion,
    DiagnosticErrorCode::EFwNotXHalf,
    DiagnosticErrorCode::EFwHeaderInvalid,
    DiagnosticErrorCode::EFwIspModified,
    DiagnosticErrorCode::EFwPatchWordMismatch,
    DiagnosticErrorCode::EFwPatchForbidden,
    DiagnosticErrorCode::EFwDiffViolation,
    DiagnosticErrorCode::EFwChecksumNonzero,
    DiagnosticErrorCode::EUsbNoDevice,
    DiagnosticErrorCode::EUsbWrongDevice,
    DiagnosticErrorCode::EUsbSecurityError,
    DiagnosticErrorCode::EUsbIo,
    DiagnosticErrorCode::EUsbCmdInvalid,
    DiagnosticErrorCode::EUsbEp0ShortRead,
    DiagnosticErrorCode::EUsbEp0Status2,
    DiagnosticErrorCode::EUsbEp0Status5,
    DiagnosticErrorCode::EUsbEp0UnexpectedStatus,
    DiagnosticErrorCode::EUsbTimeout,
    DiagnosticErrorCode::EBackupManifestInvalid,
    DiagnosticErrorCode::EBackupMissingFile,
    DiagnosticErrorCode::EBackupHashMismatch,
    DiagnosticErrorCode::EBackupColdInvalid,
    DiagnosticErrorCode::EBackupLsciqInvalid,
    DiagnosticErrorCode::EBackupFw1Mismatch,
    DiagnosticErrorCode::EBackupMtdMismatch,
    DiagnosticErrorCode::EBackupRecoveryMissing,
    DiagnosticErrorCode::ETier0NotVerified,
    DiagnosticErrorCode::ESdReadbackMismatch,
    DiagnosticErrorCode::ESdLowSpace,
    DiagnosticErrorCode::ESdSentinelInvalid,
    DiagnosticErrorCode::ESdDirtyRoot,
    DiagnosticErrorCode::EBatteryLow,
    DiagnosticErrorCode::EBootNotFresh,
    DiagnosticErrorCode::EPath2aVerifyMismatch,
    DiagnosticErrorCode::ERawTrailerInvalid,
    DiagnosticErrorCode::ERawSizeMismatch,
    DiagnosticErrorCode::EDakMismatch,
    DiagnosticErrorCode::EFif1Invalid,
    DiagnosticErrorCode::ELscInvalid,
    DiagnosticErrorCode::ELeniqInvalid,
    DiagnosticErrorCode::EExifInvalid,
    DiagnosticErrorCode::EDngSelfCheck,
    DiagnosticErrorCode::EDiagnosticsInvalid,
    DiagnosticErrorCode::EUrlTooLong,
    DiagnosticErrorCode::EIo,
];

fn parse_diagnostic_error_code(raw: &str) -> Result<DiagnosticErrorCode, X5Error> {
    ALL_DIAGNOSTIC_ERROR_CODES
        .iter()
        .copied()
        .find(|c| c.as_str() == raw)
        .ok_or_else(|| {
            X5Error::DiagnosticsInvalid(format!("unknown diagnostic error code {raw:?}"))
        })
}

fn parse_fw_diag_status(raw: &str) -> Result<FirmwareDiagStatus, X5Error> {
    match raw {
        "verified_ver200" | "X-HF1 Ver.2.00 (verified)" => Ok(FirmwareDiagStatus::VerifiedVer200),
        "unsupported_version" => Ok(FirmwareDiagStatus::UnsupportedVersion),
        "not_xhalf" => Ok(FirmwareDiagStatus::NotXHalf),
        "mismatch" => Ok(FirmwareDiagStatus::Mismatch),
        "not_loaded" => Ok(FirmwareDiagStatus::NotLoaded),
        other => Err(X5Error::DiagnosticsInvalid(format!(
            "unknown firmware diagnostic status {other:?}"
        ))),
    }
}

fn percent_encode_rfc3986(input: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(input.len() + 32);
    for &b in input.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                out.push(b as char);
            }
            _ => {
                out.push('%');
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0F) as usize] as char);
            }
        }
    }
    out
}

fn build_https_form_fallback_url(
    base: &str,
    category: IssueCategory,
    diagnostics_body: Option<&str>,
) -> Result<String, X5Error> {
    let rest = base.strip_prefix("https://").ok_or_else(|| {
        X5Error::DiagnosticsInvalid(
            "fallback_url must start with 'https://' or 'mailto:'".to_string(),
        )
    })?;
    if rest.is_empty()
        || !base.is_ascii()
        || base.bytes().any(|b| b <= 0x20 || b == 0x7F)
        || base.contains('#')
    {
        return Err(X5Error::DiagnosticsInvalid(
            "fallback_url must be a clean ASCII HTTPS URL without fragments or whitespace"
                .to_string(),
        ));
    }
    let authority = rest.split(['/', '?']).next().unwrap_or("");
    if authority.is_empty() || !authority.contains('.') || authority.contains('@') {
        return Err(X5Error::DiagnosticsInvalid(
            "fallback_url HTTPS host is invalid".to_string(),
        ));
    }
    let sep = if base.contains('?') { '&' } else { '?' };
    let mut url = format!("{base}{sep}category={}", category.slug());
    if let Some(diag) = diagnostics_body {
        url.push_str("&diagnostics=");
        url.push_str(&percent_encode_rfc3986(diag));
    }
    if !url.is_ascii() || url.len() > MAX_GITHUB_ISSUE_URL_BYTES {
        return Err(X5Error::UrlTooLong {
            actual: url.len(),
            limit: MAX_GITHUB_ISSUE_URL_BYTES,
        });
    }
    Ok(url)
}

/// Build the strict allowlist-only [`DiagnosticsSnapshot`], preview text, pre-filled GitHub Issue
/// URL (`<= 4,096` ASCII bytes), and optional zero-account `mailto:` (`<= 2,000` ASCII bytes) or
/// HTTPS form URL (`SPEC.md` §8.6.2–§8.6.4).
#[wasm_bindgen]
pub fn build_diagnostics_bundle_json(request_json: &str) -> Result<String, JsError> {
    build_diagnostics_bundle_inner(request_json).map_err(js_err)
}

fn build_diagnostics_bundle_inner(request_json: &str) -> Result<String, X5Error> {
    let req: DiagnosticsBundleRequest = serde_json::from_str(request_json).map_err(|e| {
        X5Error::DiagnosticsInvalid(format!("invalid diagnostics request JSON: {e}"))
    })?;

    let app_version = match req.app_version {
        Some(ref v) if !v.trim().is_empty() => AppVersion::new(v.trim())?,
        _ => AppVersion::current_release_tag(),
    };
    let last_gate = match (req.last_gate, req.last_gate_outcome) {
        (Some(gate), Some(outcome)) => LastGate::Evaluated { gate, outcome },
        (None, None) => LastGate::None,
        _ => {
            return Err(X5Error::DiagnosticsInvalid(
                "last_gate and last_gate_outcome must both be set or both be null".to_string(),
            ));
        }
    };

    let snapshot = DiagnosticsSnapshot {
        app_version,
        os: CoarseOs::new(req.os_family, req.os_major),
        arch: req.arch,
        browser: CoarseBrowser::new(req.browser_family, req.browser_major),
        capabilities: req.capabilities,
        fw_version: parse_fw_diag_status(&req.fw_status)?,
        active_view: req.active_view,
        selected_mode: req.selected_mode,
        last_gate,
        last_error_code: parse_diagnostic_error_code(&req.last_error_code)?,
        lsc_cached: req.lsc_cached,
    };

    let fw_report = match req.firmware_report {
        Some(r) if req.category == IssueCategory::FirmwareSupport => {
            Some(FirmwareSupportReport::new(
                r.detected_version,
                r.detected_internal_version,
                r.sha256,
                r.size_bytes,
            )?)
        }
        _ => None,
    };

    let diagnostics_text = snapshot.to_text();
    let diagnostics_json = snapshot.to_json_pretty()?;
    let preview_text = match (&fw_report, req.include_diagnostics) {
        (Some(r), true) => format!("{diagnostics_text}\n{}", r.to_text()),
        (Some(r), false) => r.to_text(),
        (None, _) => diagnostics_text.clone(),
    };

    let opt_snap = req.include_diagnostics.then_some(&snapshot);
    let github_issue_url = match &fw_report {
        Some(report) => build_firmware_support_issue_url(report, opt_snap)?,
        None => build_github_issue_url(req.category, opt_snap)?,
    };

    let (fallback_url, fallback_kind) = match req
        .fallback_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        None => (None, None),
        Some(target) if target.starts_with("mailto:") => {
            let recipient = &target["mailto:".len()..];
            let url = match &fw_report {
                Some(report) => build_firmware_support_mailto_url(recipient, report, opt_snap)?,
                None => build_mailto_fallback_url(recipient, req.category, opt_snap)?,
            };
            (Some(url), Some("mailto"))
        }
        Some(target) => {
            let body = match (&fw_report, req.include_diagnostics) {
                (Some(_), _) | (None, true) => Some(preview_text.as_str()),
                (None, false) => None,
            };
            let url = build_https_form_fallback_url(target, req.category, body)?;
            (Some(url), Some("form"))
        }
    };

    let github_url_bytes = github_issue_url.len();
    to_json(&DiagnosticsBundleResponse {
        category: req.category.slug(),
        include_diagnostics: req.include_diagnostics,
        diagnostics_text,
        diagnostics_json,
        preview_text,
        github_issue_url,
        github_url_bytes,
        fallback_url,
        fallback_kind,
    })
}

// ---------------------------------------------------------------------------
// Unit tests (run on native via `cargo test --workspace`)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use gr_fw::targets::fujifilm_xhalf::constants::{
        BRN_HEADER_SIZE, BRN_MAGIC, EP0_B_REQ_CLBT_READ, EP0_B_REQ_DBG_MSG, EP0_DBG_HEADER_LEN,
        EP0_W_INDEX_DBG_MSG, EP0_W_INDEX_G_DBG, MAX_LINUX_CMD_LEN, MAX_MAILTO_URL_BYTES,
        MAX_THREADX_CMD_LEN,
    };

    #[test]
    fn protocol_constants_and_sd_assets_match_x5_core() {
        let val: serde_json::Value =
            serde_json::from_str(&protocol_constants_json().unwrap()).unwrap();
        assert_eq!(val["app_release_tag"], "v2.0.0-x.5.2");
        assert_eq!(val["fpupdate_size"], FPUPDATE_SIZE);
        assert_eq!(val["brn_size"], BRN_SIZE);
        assert_eq!(val["usb"]["vendor_id"], 0x2AAD);
        assert_eq!(val["usb"]["product_id"], 0x6500);
        assert_eq!(val["hdr3_specs"].as_array().unwrap().len(), 21);
        assert_eq!(val["extra_vfs_specs"].as_array().unwrap().len(), 3);
        assert_eq!(val["min_install_battery_percent"], 80);

        let sentinel = enable_test_sentinel_bytes();
        assert_eq!(sentinel, b"1\n");
        validate_enable_test_bytes(&sentinel).unwrap();

        let script = dump_mtd_script_bytes();
        assert!(core::str::from_utf8(&script).unwrap().contains("md5sum"));
        validate_dump_mtd_script_bytes(&script).unwrap();

        check_sd_root_clean_inner(r#"["DCIM","MISC"]"#).unwrap();
        assert_eq!(
            check_sd_root_clean_inner(r#"["DCIM","Firmware.BRN"]"#)
                .unwrap_err()
                .diagnostic_code(),
            DiagnosticErrorCode::ESdDirtyRoot
        );
        assert_eq!(
            check_sd_root_clean_inner(r#"["fpupdate.dat"]"#)
                .unwrap_err()
                .diagnostic_code(),
            DiagnosticErrorCode::ESdDirtyRoot
        );
    }

    #[test]
    fn streaming_identifier_classifies_unsupported_and_non_xhalf_images() {
        // Synthetic future X half firmware (`v2.0x10.0x00` -> `2.10.0`).
        let brn_len = 0x1000u32;
        let mut fake_fw = vec![0u8; brn_len as usize + 0x500];
        fake_fw[..16].copy_from_slice(&BRN_MAGIC);
        fake_fw[0x10..0x14].copy_from_slice(&brn_len.to_le_bytes());
        let banner = b"FFSD_BRN:KC36D10 v2.0x10.0x00@HW_KC36D10_B0";
        fake_fw[BRN_HEADER_SIZE as usize..BRN_HEADER_SIZE as usize + banner.len()]
            .copy_from_slice(banner);

        let mut id = WasmFirmwareIdentifier::new();
        for chunk in fake_fw.chunks(257) {
            id.update(chunk).unwrap();
        }
        let parsed: serde_json::Value = serde_json::from_str(&id.finish().unwrap()).unwrap();
        assert_eq!(parsed["firmware_match"]["status"], "unsupported_version");
        assert_eq!(parsed["firmware_match"]["detected_version"], "2.1.0");
        assert_eq!(
            parsed["firmware_match"]["detected_internal_version"],
            "2.10.00"
        );
        assert_eq!(parsed["error_code"], "E_FW_UNSUPPORTED_VERSION");
        assert_eq!(
            parsed["support_issue_title"],
            "Request: Fujifilm X half firmware 2.1.0 support"
        );

        let bad: serde_json::Value =
            serde_json::from_str(&identify_firmware_once(b"not firmware").unwrap()).unwrap();
        assert_eq!(bad["firmware_match"]["status"], "not_x_half_firmware");
        assert_eq!(bad["error_code"], "E_FW_NOT_XHALF");
    }

    #[test]
    fn ep0_plans_and_g_dbg_parser_preserve_i6_stack_bounds_and_zero_nand_writes() {
        let poll: serde_json::Value =
            serde_json::from_str(&ep0_poll_request_json().unwrap()).unwrap();
        assert_eq!(poll["request"], EP0_B_REQ_CLBT_READ);
        assert_eq!(poll["index"], EP0_W_INDEX_G_DBG);
        assert_eq!(poll["length"], 1024);

        let mut g_dbg = vec![0u8; 1024];
        let p0: serde_json::Value = serde_json::from_str(&parse_g_dbg(&g_dbg).unwrap()).unwrap();
        assert_eq!(p0["state"], "pending");

        // status == 1 but Inputlen != 0 MUST stay pending (race-free §3.3.1 contract).
        g_dbg[0x08..0x0C].copy_from_slice(&5u32.to_le_bytes());
        g_dbg[0x10..0x14].copy_from_slice(&1u32.to_le_bytes());
        let p1: serde_json::Value = serde_json::from_str(&parse_g_dbg(&g_dbg).unwrap()).unwrap();
        assert_eq!(p1["state"], "pending");

        g_dbg[0x08..0x0C].copy_from_slice(&0u32.to_le_bytes());
        let p2: serde_json::Value = serde_json::from_str(&parse_g_dbg(&g_dbg).unwrap()).unwrap();
        assert_eq!(p2["state"], "complete");

        // Tier-0 with smoke capture gives `snap cap` LONG_IO timeout.
        let t0: serde_json::Value =
            serde_json::from_str(&plan_tier0_usb_json(true, true).unwrap()).unwrap();
        assert_eq!(t0["nand_bytes_written"], 0);
        let t0_steps = t0["steps"].as_array().unwrap();
        assert_eq!(t0_steps.len(), 3);
        assert_eq!(
            t0_steps[2]["poll_interval_ms"],
            PollPolicy::LONG_IO.poll_interval_ms
        );
        assert_eq!(t0_steps[2]["max_polls"], PollPolicy::LONG_IO.max_polls);

        // Tier-1 dump checks every single EP0 packet enforces I6 length & zero-NUL rules.
        let t1: serde_json::Value =
            serde_json::from_str(&plan_tier1_dump_usb_json(false).unwrap()).unwrap();
        assert_eq!(t1["nand_bytes_written"], 0);
        let steps = t1["steps"].as_array().unwrap();
        let mut sleep_durations = Vec::new();
        let mut cmd_count = 0usize;
        for step in steps {
            match step["kind"].as_str().unwrap() {
                "ep0_command" => {
                    cmd_count += 1;
                    assert_eq!(step["setup"]["request"], EP0_B_REQ_DBG_MSG);
                    assert_eq!(step["setup"]["index"], EP0_W_INDEX_DBG_MSG);
                    let pkt: Vec<u8> = step["packet"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_u64().unwrap() as u8)
                        .collect();
                    assert!(pkt[..EP0_DBG_HEADER_LEN].iter().all(|&b| b == 0));
                    let body = &pkt[EP0_DBG_HEADER_LEN..];
                    assert!(!body.contains(&0));
                    let w_value = step["setup"]["value"].as_u64().unwrap();
                    if w_value == 0 {
                        assert!((1..=MAX_THREADX_CMD_LEN).contains(&body.len()));
                    } else {
                        assert_eq!(w_value, 1);
                        assert!((1..=MAX_LINUX_CMD_LEN).contains(&body.len()));
                        assert!(!body.contains(&b'"'));
                    }
                }
                "sleep" => sleep_durations.push(step["duration_ms"].as_u64().unwrap()),
                other => panic!("unexpected step kind {other}"),
            }
        }
        // 24 pass1 + 22 pass2 (all 21 HDR3 + COLDDATA.BIN, X4) + rsvhdr + rsvfwr + write + wifi linux 1 + mkdir + ampmount + dump_mtd = 53
        assert_eq!(cmd_count, 53);
        assert_eq!(sleep_durations, vec![5_000, 1_000]);
    }

    #[test]
    fn raw2dng_wasm_converts_and_self_checks_synthetic_raw() {
        let w = 32u16;
        let h = 24u16;
        let footer = encode_icatch_trailer_bytes(w, h, "RGGB").unwrap();
        let mut raw = Vec::with_capacity((w as usize) * (h as usize) * 2 + footer.len());
        for y in 0..h as usize {
            for x in 0..w as usize {
                let sample: u16 = 256 + ((x * 37 + y * 53) as u16 & 0x07FF);
                raw.extend_from_slice(&sample.to_le_bytes());
            }
        }
        raw.extend_from_slice(&footer);

        let mut res = convert_raw_to_dng_wasm(
            &raw,
            None,
            None,
            None,
            None,
            r#"{"original_filename":"/Users/alice/DCIM/100_FUJI/DSCF0001.RAW","embed_warp":false}"#,
        )
        .unwrap();
        let summary: serde_json::Value = serde_json::from_str(&res.summary_json()).unwrap();
        assert_eq!(summary["active_width"], w);
        assert_eq!(summary["active_height"], h);
        assert_eq!(summary["orientation"], 6);

        let dng = res.take_dng_bytes();
        // Host path must have been stripped to basename by x5-core.
        assert!(!dng.windows(5).any(|s| s == b"alice"));
        let check: serde_json::Value = serde_json::from_str(
            &verify_dng_against_raw_json(
                &dng,
                &raw,
                summary["raw_data_unique_id_hex"].as_str().unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(check["width"], w as u32);
        assert_eq!(check["height"], h as u32);
        assert_eq!(check["dng_version"], serde_json::json!([1, 4, 0, 0]));

        let t0: serde_json::Value =
            serde_json::from_str(&verify_tier0_raw_json(&raw).unwrap()).unwrap();
        assert_eq!(t0["active_w"], w);
    }

    #[test]
    fn environment_and_diagnostics_bundle_enforce_allowlist_and_url_caps() {
        // Windows 11 via UA-CH
        let win: serde_json::Value = serde_json::from_str(
            &detect_coarse_environment_json(
                Some("Windows".into()),
                Some("15.0.0".into()),
                Some("x86".into()),
                Some("64".into()),
                Some(r#"[{"brand":"Chromium","version":"134"},{"brand":"Google Chrome","version":"134.0.6998.89"}]"#.into()),
                Some("Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/134.0.0.0".into()),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(win["is_windows"], true);
        assert_eq!(win["os_label"], "Windows 11");
        assert_eq!(win["arch"], "x86_64");
        assert_eq!(win["browser_label"], "Chrome 134");

        // Safari on macOS (legacy UA only)
        let mac: serde_json::Value = serde_json::from_str(
            &detect_coarse_environment_json(
                None,
                None,
                None,
                None,
                None,
                Some("Mozilla/5.0 (Macintosh; Intel Mac OS X 15_3) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.3 Safari/605.1.15".into()),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(mac["is_windows"], false);
        assert_eq!(mac["os_label"], "macOS 15");
        assert_eq!(mac["browser_label"], "Safari 18");

        // Opt-in diagnostics + mailto fallback
        let bundle_on: serde_json::Value = serde_json::from_str(
            &build_diagnostics_bundle_inner(
                r#"{
                    "category": "windows-support",
                    "include_diagnostics": true,
                    "os_family": "Windows",
                    "os_major": 11,
                    "arch": "x86_64",
                    "browser_family": "Chrome",
                    "browser_major": 134,
                    "capabilities": {
                        "secure_context": true,
                        "webusb": true,
                        "fsaa_dir_picker": true,
                        "service_worker": true,
                        "indexeddb": true,
                        "wasm": true,
                        "pwa_standalone": false
                    },
                    "fw_status": "not_loaded",
                    "active_view": "wizard_step_1",
                    "selected_mode": "none",
                    "last_gate": null,
                    "last_gate_outcome": null,
                    "last_error_code": "NONE",
                    "lsc_cached": false,
                    "fallback_url": "mailto:feedback@example.com"
                }"#,
            )
            .unwrap(),
        )
        .unwrap();
        let gh_url = bundle_on["github_issue_url"].as_str().unwrap();
        assert!(gh_url.starts_with(
            "https://github.com/libimg/camera/issues/new?template=windows-support.yml&labels=windows%2Cenhancement&title=Request%3A+Windows+support&diagnostics="
        ));
        assert!(gh_url.len() <= MAX_GITHUB_ISSUE_URL_BYTES);
        let mailto = bundle_on["fallback_url"].as_str().unwrap();
        assert!(mailto.starts_with("mailto:feedback@example.com?subject="));
        assert!(mailto.len() <= MAX_MAILTO_URL_BYTES);

        // Opt-out omits `diagnostics=` completely from both GitHub and HTTPS form URLs.
        let bundle_off: serde_json::Value = serde_json::from_str(
            &build_diagnostics_bundle_inner(
                r#"{
                    "category": "bug-report",
                    "include_diagnostics": false,
                    "os_family": "MacOs",
                    "os_major": 15,
                    "arch": "arm64",
                    "browser_family": "Chrome",
                    "browser_major": 134,
                    "capabilities": {
                        "secure_context": true,
                        "webusb": true,
                        "fsaa_dir_picker": true,
                        "service_worker": true,
                        "indexeddb": true,
                        "wasm": true,
                        "pwa_standalone": false
                    },
                    "fw_status": "verified_ver200",
                    "active_view": "wizard_step_3",
                    "selected_mode": "tier1",
                    "last_gate": "G4",
                    "last_gate_outcome": "fail",
                    "last_error_code": "E_BACKUP_HASH_MISMATCH",
                    "lsc_cached": false,
                    "fallback_url": "https://forms.example.com/x5"
                }"#,
            )
            .unwrap(),
        )
        .unwrap();
        assert!(!bundle_off["github_issue_url"]
            .as_str()
            .unwrap()
            .contains("diagnostics="));
        assert_eq!(
            bundle_off["fallback_url"],
            "https://forms.example.com/x5?category=bug-report"
        );

        // Reject unsafe non-HTTPS fallback schemes (e.g. `javascript:`).
        assert!(build_diagnostics_bundle_inner(
            r#"{
                    "category": "general-feedback",
                    "include_diagnostics": false,
                    "os_family": "Linux",
                    "os_major": null,
                    "arch": "x86_64",
                    "browser_family": "Chrome",
                    "browser_major": 134,
                    "capabilities": {
                        "secure_context": true,
                        "webusb": true,
                        "fsaa_dir_picker": true,
                        "service_worker": true,
                        "indexeddb": true,
                        "wasm": true,
                        "pwa_standalone": false
                    },
                    "fw_status": "not_loaded",
                    "active_view": "converter",
                    "selected_mode": "none",
                    "last_gate": null,
                    "last_gate_outcome": null,
                    "last_error_code": "NONE",
                    "lsc_cached": true,
                    "fallback_url": "javascript:alert(1)"
                }"#,
        )
        .is_err());

        // Every single DiagnosticErrorCode::as_str() round-trips cleanly (including E_FW_NOT_XHALF).
        for code in ALL_DIAGNOSTIC_ERROR_CODES {
            assert_eq!(parse_diagnostic_error_code(code.as_str()).unwrap(), *code);
        }
    }

    #[test]
    fn real_ver200_streams_through_wasm_wrappers_and_gates_when_env_set() {
        let Some(path) = std::env::var_os("X5_TEST_FPUPDATE_DAT") else {
            return;
        };
        let fw = std::fs::read(path).expect("read X5_TEST_FPUPDATE_DAT");

        // 1. Identify + G1 verify + P1 patch + recovery firmware.brn in 4 MiB streaming chunks.
        let mut id = WasmFirmwareIdentifier::new();
        let mut ver = WasmFirmwareVerifier::new();
        let mut patcher = WasmBrnPatcher::new(false).unwrap();
        let mut rec_builder = WasmRecoveryBrnBuilder::new();
        let mut p1_rb = WasmBrnReadbackVerifier::new(
            gr_fw::targets::fujifilm_xhalf::constants::SHA256_BRN_V1_V6_HEX,
        )
        .unwrap();
        let mut rec_rb = WasmBrnReadbackVerifier::new(SHA256_STOCK_BRN_HEX).unwrap();
        let mut exact_rb =
            WasmExactReadbackVerifier::new(FPUPDATE_SIZE, SHA256_STOCK_FPUPDATE_HEX).unwrap();

        for chunk in fw.chunks(STREAM_CHUNK_SIZE) {
            id.update(chunk).unwrap();
            ver.update(chunk).unwrap();
            exact_rb.update(chunk).unwrap();
            let p_out = patcher.push(chunk).unwrap();
            p1_rb.update(&p_out).unwrap();
            let r_out = rec_builder.push(chunk).unwrap();
            rec_rb.update(&r_out).unwrap();
        }
        let id_res: serde_json::Value = serde_json::from_str(&id.finish().unwrap()).unwrap();
        assert_eq!(id_res["firmware_match"]["status"], "supported");
        assert_eq!(id_res["firmware_match"]["x5_release_tag"], "v2.0.0-x.5.2");

        let ver_res: serde_json::Value = serde_json::from_str(&ver.finish().unwrap()).unwrap();
        exact_rb.finish().unwrap();

        let p_fin = patcher.finish().unwrap();
        p1_rb.update(&p_fin.tail_bytes()).unwrap();
        let p_rec: serde_json::Value = serde_json::from_str(&p_fin.receipt_json()).unwrap();
        let p_rb_rec: serde_json::Value = serde_json::from_str(&p1_rb.finish().unwrap()).unwrap();
        assert_eq!(p_rec["output_size"], BRN_SIZE);
        assert_eq!(
            p_rec["brn_checksum"],
            gr_fw::targets::fujifilm_xhalf::constants::CHECKSUM_V1_V6
        );
        assert_eq!(
            p_rec["output_brn_sha256_hex"],
            gr_fw::targets::fujifilm_xhalf::constants::SHA256_BRN_V1_V6_HEX
        );
        assert_eq!(
            p_rec["output_dram_sha256_hex"],
            gr_fw::targets::fujifilm_xhalf::constants::SHA256_DRAM_V1_V6_HEX
        );
        assert_eq!(p_rec["output_sum_u32"], 0);

        let r_fin = rec_builder.finish().unwrap();
        rec_rb.update(&r_fin.tail_bytes()).unwrap();
        let r_rec: serde_json::Value = serde_json::from_str(&r_fin.receipt_json()).unwrap();
        rec_rb.finish().unwrap();
        assert_eq!(r_rec["output_brn_sha256_hex"], SHA256_STOCK_BRN_HEX);

        // 2. Build Tier-1 BackupManifest using template COLD.BIN/LSCIQ.BIN/LENIQ.BIN from Ver.2.00
        //    plus BusyBox md5sums.txt MTD receipt; verify G1..G8 reject battery=79 and approve 85.
        let cold = &fw[gr_fw::targets::fujifilm_xhalf::constants::TEMPLATE_COLD_BIN_OFFSET as usize
            ..gr_fw::targets::fujifilm_xhalf::constants::TEMPLATE_COLD_BIN_OFFSET as usize
                + gr_fw::targets::fujifilm_xhalf::constants::TEMPLATE_COLD_BIN_SIZE];
        let lsc = &fw[gr_fw::targets::fujifilm_xhalf::constants::TEMPLATE_LSCIQ_BIN_OFFSET as usize
            ..gr_fw::targets::fujifilm_xhalf::constants::TEMPLATE_LSCIQ_BIN_OFFSET as usize
                + gr_fw::targets::fujifilm_xhalf::constants::TEMPLATE_LSCIQ_BIN_SIZE];
        let leniq = &fw[gr_fw::targets::fujifilm_xhalf::constants::TEMPLATE_LENIQ_BIN_OFFSET
            as usize
            ..gr_fw::targets::fujifilm_xhalf::constants::TEMPLATE_LENIQ_BIN_OFFSET as usize
                + gr_fw::targets::fujifilm_xhalf::constants::TEMPLATE_LENIQ_BIN_SIZE];
        assert!(inspect_cold_bin_fif1_json(cold).is_ok());
        assert!(inspect_lsciq_fif1_json(lsc).is_ok());
        assert!(inspect_leniq_fif1_json(leniq).is_ok());

        let mut mb = WasmBackupManifestBuilder::new("2026-12-23T21:00:00Z".into());
        mb.add_vfs_pass1(r"A:\RO_RES\COLD.BIN".into(), cold.to_vec());
        mb.add_vfs_pass2(r"A:\RO_RES\COLD.BIN".into(), cold.to_vec());
        for dp in [
            r"A:\RO_RES\DEFTPXL0.BIN",
            r"A:\RO_RES\DEFTPXL1.BIN",
            r"A:\RO_RES\BPCAP.BIN",
        ] {
            mb.add_vfs_pass1(dp.into(), vec![0x11, 0x22, 0x33, 0x44]);
            mb.add_vfs_pass2(dp.into(), vec![0x11, 0x22, 0x33, 0x44]);
        }
        mb.add_vfs_pass1(r"A:\RO_RES\IQ\LSCIQ.BIN".into(), lsc.to_vec());
        mb.add_vfs_pass2(r"A:\RO_RES\IQ\LSCIQ.BIN".into(), lsc.to_vec());
        mb.add_vfs_pass1(r"A:\RO_RES\IQ\LENIQ.BIN".into(), leniq.to_vec());
        mb.set_fw1(
            gr_fw::targets::fujifilm_xhalf::constants::DRAM_CODE_SIZE,
            SHA256_STOCK_DRAM_CODE_HEX,
        )
        .unwrap();

        let mtd0 = vec![0x5Au8; 4096];
        let mut md = WasmFileDigest::new(true);
        md.update(&mtd0).unwrap();
        let md_res: serde_json::Value = serde_json::from_str(&md.finish().unwrap()).unwrap();
        let md5_hex = md_res["md5"].as_str().unwrap();
        let sha_hex = md_res["sha256"].as_str().unwrap();
        mb.set_mtd_receipts(
            "ok count=1 hash=md5sum\n".into(),
            &format!("{md5_hex}  mtd0.bin\n"),
            Some("dev:    size   erasesize  name\nmtd0: 00001000 00001000 \"isp\"\n".into()),
        )
        .unwrap();
        mb.add_mtd_partition("mtd0.bin".into(), 4096, sha_hex, Some(md5_hex.into()))
            .unwrap();
        mb.set_recovery_brn(BRN_SIZE, SHA256_STOCK_BRN_HEX).unwrap();
        let built: serde_json::Value =
            serde_json::from_str(&mb.build_verified_json().unwrap()).unwrap();
        let manifest_json = built["manifest_json"].as_str().unwrap();

        let mut raw = vec![0x02u8; 16 * 12 * 2];
        raw.extend_from_slice(&encode_icatch_trailer_bytes(16, 12, "RGGB").unwrap());
        let t0_rec: serde_json::Value =
            serde_json::from_str(&verify_tier0_raw_json(&raw).unwrap()).unwrap();

        let low_bat_req = serde_json::json!({
            "stock_witness": ver_res["witness"],
            "backup_manifest_json": manifest_json,
            "tier0_receipt": t0_rec,
            "bump_subversion": false,
            "patched_build": p_rec["receipt"],
            "sd_readback": p_rb_rec["receipt"],
            "battery_percent": 79,
            "sd_free_headroom_bytes": MIN_INSTALL_SD_HEADROOM_BYTES,
            "fresh_boot_confirmed": true,
        });
        let denied: serde_json::Value = serde_json::from_str(
            &evaluate_and_plan_path_2b_json(&low_bat_req.to_string()).unwrap(),
        )
        .unwrap();
        assert_eq!(denied["approved"], false);
        assert_eq!(denied["failed_gate"], "G7");
        assert_eq!(denied["error_code"], "E_BATTERY_LOW");
        assert_eq!(denied["steps"].as_array().unwrap().len(), 0);

        let mut ok_req = low_bat_req;
        ok_req["battery_percent"] = serde_json::json!(85);
        let approved: serde_json::Value =
            serde_json::from_str(&evaluate_and_plan_path_2b_json(&ok_req.to_string()).unwrap())
                .unwrap();
        assert_eq!(approved["approved"], true);
        assert_eq!(
            approved["gate_report"]["checks"].as_array().unwrap().len(),
            8
        );
        assert_eq!(approved["steps"].as_array().unwrap().len(), 5);

        // 3. Hardened Path R3 WASM wrapper rejects missing/corrupt SD digests and schedules both
        //    restore + VFS_VERIFY read-back copies under 120 s `PollPolicy::LONG_IO`.
        let exp_r3: serde_json::Value =
            serde_json::from_str(&expected_hdr3_restore_files_json(manifest_json).unwrap())
                .unwrap();
        let exp_files = exp_r3["files"].as_array().unwrap();
        assert_eq!(exp_files.len(), 5);
        assert!(plan_hdr3_restore_usb_inner(manifest_json, "[]").is_err());
        let valid_obs: Vec<serde_json::Value> = exp_files
            .iter()
            .map(|f| {
                serde_json::json!({
                    "vfs_path": f["vfs_path"],
                    "size": f["size"],
                    "sha256": f["sha256"],
                })
            })
            .collect();
        let valid_obs_json = serde_json::to_string(&valid_obs).unwrap();
        let r3_plan = plan_hdr3_restore_usb_inner(manifest_json, &valid_obs_json).unwrap();
        assert_eq!(r3_plan.steps.len(), exp_files.len() * 2);
        assert!(r3_plan.nand_bytes_written > 0);
        for step in &r3_plan.steps {
            match step {
                UsbPlanStepDto::Ep0Command {
                    poll_interval_ms,
                    max_polls,
                    ..
                } => {
                    assert_eq!(*poll_interval_ms, PollPolicy::LONG_IO.poll_interval_ms);
                    assert_eq!(*max_polls, PollPolicy::LONG_IO.max_polls);
                }
                UsbPlanStepDto::Sleep { .. } => panic!("unexpected sleep in HDR3 restore plan"),
            }
        }
        assert!(verify_hdr3_restore_files_json(manifest_json, &valid_obs_json, true).is_ok());
    }

    #[test]
    fn changelog_markdown_exposes_stored_release() {
        use gr_fw::targets::fujifilm_xhalf::constants::{
            SHA256_FPUPDATE_V1_V6_HEX, SHA256_FPUPDATE_V1_V7_HEX,
        };
        let md = changelog_markdown();
        assert!(md.contains("v2.0.0-x.5.2"));
        assert!(md.contains(SHA256_FPUPDATE_V1_V6_HEX));
        assert!(md.contains(SHA256_FPUPDATE_V1_V7_HEX));
        assert!(md.contains("docs/fujifilm-x-half.md"));
    }
}
