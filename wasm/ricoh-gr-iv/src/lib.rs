//! `ricoh-gr-iv-wasm` — thin, `#![forbid(unsafe_code)]`, zero-duplication
//! `wasm-bindgen` bridge over [`gr_fw::targets::ricoh_gr4_cfw`] executed inside
//! the dedicated Web Worker (`web/ricoh-gr-iv/worker.js`).
//!
//! All firmware verification, stock `v1.21` backup ZIP generation, unified
//! 4-pillar `v1.21-gr4.1` patching, `I1`–`I6` auditing, `G1`–`G8` preflight
//! evaluation, `GR/ENABLE.CFG` CRC-32 encoding/parsing, `.patch.json`
//! verification, and one-step stock restore verification execute 100% locally
//! in WebAssembly with zero uploads and zero `--force` / `--skip-backup` bypass.

#![forbid(unsafe_code)]

use gr_fw::targets::ricoh_gr::sha256_hex;
use gr_fw::targets::ricoh_gr4_cfw::release_v1::{
    build_release_v1, build_stock_backup_zip, inspect_firmware, pinned_patch_bundle,
    release_metadata, render_enable_cfg_and_readme, verify_patch_bundle,
    verify_stock_restore_input, AfReleaseBundle, CleanRoomPatchBundle, PINNED_PATCH_BUNDLE_JSON,
    RELEASE_CHANGELOG_MD,
};
use gr_fw::targets::ricoh_gr4_cfw::{
    evaluate_preflight_gates, parse_enable_cfg_strict, EnableConfig, PreflightInput,
};
use serde::Serialize;
use wasm_bindgen::prelude::*;

fn to_js_json<T: Serialize + ?Sized>(val: &T) -> Result<String, JsError> {
    serde_json::to_string(val).map_err(|e| JsError::new(&format!("JSON encode failed: {e}")))
}

fn to_js_json_pretty<T: Serialize + ?Sized>(val: &T) -> Result<String, JsError> {
    let mut s = serde_json::to_string_pretty(val)
        .map_err(|e| JsError::new(&format!("JSON encode failed: {e}")))?;
    s.push('\n');
    Ok(s)
}

/// Returns authoritative `v1.21-gr4.1` release metadata as JSON so `web/`
/// duplicates zero protocol constants or raw 32-bit addresses.
#[wasm_bindgen]
pub fn release_metadata_json() -> Result<String, JsError> {
    to_js_json(&release_metadata())
}

/// Returns the full versioned `changelogs/ricoh-gr-iv.md` Markdown text.
#[wasm_bindgen]
pub fn changelog_markdown() -> String {
    RELEASE_CHANGELOG_MD.to_owned()
}

/// Returns the verified pinned zero-Ricoh-byte `ricoh-gr-iv-v1.21-gr4.1.patch.json`
/// manifest for offline audit inspection before dropping firmware.
#[wasm_bindgen]
pub fn pinned_patch_bundle_json() -> Result<String, JsError> {
    pinned_patch_bundle().map_err(|e| JsError::new(&e.to_string()))?;
    Ok(PINNED_PATCH_BUNDLE_JSON.to_owned())
}

/// Computes lowercase hex SHA-256 of an arbitrary byte slice (used for local
/// microSD read-back checks).
#[wasm_bindgen]
pub fn compute_sha256_hex(bytes: &[u8]) -> String {
    sha256_hex(bytes)
}

/// Inspects a user-supplied `fwdc248b.bin`, `gr4_v121.zip`, or backup `.zip`
/// and returns a serialized `FirmwareInspection`.
#[wasm_bindgen]
pub fn inspect_firmware_json(input: &[u8]) -> Result<String, JsError> {
    to_js_json(&inspect_firmware(input))
}

/// Handle holding a verified stock `v1.21` backup ZIP without base64 overhead.
#[wasm_bindgen]
pub struct WasmStockBackup {
    filename: String,
    zip_sha256: String,
    stock_packed_sha256: String,
    bytes: Vec<u8>,
}

#[wasm_bindgen]
impl WasmStockBackup {
    pub fn filename(&self) -> String {
        self.filename.clone()
    }

    pub fn zip_sha256(&self) -> String {
        self.zip_sha256.clone()
    }

    pub fn stock_packed_sha256(&self) -> String {
        self.stock_packed_sha256.clone()
    }

    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    pub fn take_bytes(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.bytes)
    }
}

/// Verifies stock `v1.21` and builds a round-trip-verified store-mode backup ZIP.
#[wasm_bindgen]
pub fn create_stock_backup(stock_input: &[u8]) -> Result<WasmStockBackup, JsError> {
    let backup = build_stock_backup_zip(stock_input).map_err(|e| JsError::new(&e.to_string()))?;
    Ok(WasmStockBackup {
        filename: backup.filename,
        zip_sha256: backup.zip_sha256,
        stock_packed_sha256: backup.stock_packed_sha256,
        bytes: backup.bytes,
    })
}

/// Verifies a stock `fwdc248b.bin`, `gr4_v121.zip`, or stock backup `.zip` and
/// returns the unmodified `fwdc248b.bin` bytes for one-step stock restore.
#[wasm_bindgen]
pub fn extract_verified_stock_restore(stock_input: &[u8]) -> Result<Vec<u8>, JsError> {
    verify_stock_restore_input(stock_input).map_err(|e| JsError::new(&e.to_string()))
}

#[derive(Serialize)]
struct EnableCfgBundleDto {
    requested: EnableConfig,
    effective: EnableConfig,
    enable_cfg: String,
    enable_cfg_sha256: String,
    readme: String,
    readme_sha256: String,
    rtos_enable_flags: u32,
}

/// Generates a CRC-32-protected `GR/ENABLE.CFG` and companion `GR/README.txt`.
#[wasm_bindgen]
pub fn generate_enable_cfg_json(
    enable: bool,
    af: bool,
    instant_ui: bool,
    battery: bool,
    wifi: bool,
) -> Result<String, JsError> {
    let cfg = EnableConfig {
        enable,
        af,
        instant_ui,
        battery,
        wifi,
    };
    let (enable_cfg, readme) =
        render_enable_cfg_and_readme(&cfg).map_err(|e| JsError::new(&e.to_string()))?;
    let dto = EnableCfgBundleDto {
        requested: cfg,
        effective: cfg.effective(),
        enable_cfg_sha256: sha256_hex(enable_cfg.as_bytes()),
        readme_sha256: sha256_hex(readme.as_bytes()),
        enable_cfg,
        readme,
        rtos_enable_flags: cfg.to_rtos_slot().enable_flags,
    };
    to_js_json(&dto)
}

/// Strictly parses and CRC-32-verifies an existing `GR/ENABLE.CFG` file.
#[wasm_bindgen]
pub fn verify_enable_cfg_json(bytes: &[u8]) -> Result<String, JsError> {
    let cfg = parse_enable_cfg_strict(bytes).map_err(|e| JsError::new(&e.to_string()))?;
    to_js_json(&cfg)
}

/// Evaluates all 8 `G1`–`G8` preflight gates from a serialized `PreflightInput`.
#[wasm_bindgen]
pub fn evaluate_preflight_json(input_json: &str) -> Result<String, JsError> {
    let input: PreflightInput = serde_json::from_str(input_json)
        .map_err(|e| JsError::new(&format!("invalid PreflightInput JSON: {e}")))?;
    to_js_json(&evaluate_preflight_gates(&input))
}

/// Verifies a serialized `CleanRoomPatchBundle` JSON string.
#[wasm_bindgen]
pub fn verify_patch_bundle_json(bundle_json: &str) -> Result<String, JsError> {
    let bundle: CleanRoomPatchBundle = serde_json::from_str(bundle_json)
        .map_err(|e| JsError::new(&format!("invalid patch bundle JSON: {e}")))?;
    verify_patch_bundle(&bundle).map_err(|e| JsError::new(&e.to_string()))?;
    to_js_json(&bundle.audit)
}

/// Handle holding a completed, audited `v1.21-gr4.1` build in WASM memory.
#[wasm_bindgen]
pub struct WasmReleaseBuild {
    packed: Vec<u8>,
    receipt_json: String,
    patch_bundle_json: String,
    enable_cfg: String,
    readme: String,
}

#[wasm_bindgen]
impl WasmReleaseBuild {
    pub fn packed_len(&self) -> usize {
        self.packed.len()
    }

    pub fn take_packed_bytes(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.packed)
    }

    pub fn receipt_json(&self) -> String {
        self.receipt_json.clone()
    }

    pub fn patch_bundle_json(&self) -> String {
        self.patch_bundle_json.clone()
    }

    pub fn enable_cfg(&self) -> String {
        self.enable_cfg.clone()
    }

    pub fn readme(&self) -> String {
        self.readme.clone()
    }
}

/// Builds, decode-back-verifies, and `I1`–`I6`-audits `v1.21-gr4.1` locally.
/// Requires `backup_verified == true` (enforcing the mandatory verified stock
/// `v1.21` backup gate at the WASM boundary as well as in the UI).
#[wasm_bindgen]
pub fn build_release(
    stock_input: &[u8],
    afpack_bytes: &[u8],
    weights_bytes: &[u8],
    enable_cfg_json: &str,
    backup_verified: bool,
) -> Result<WasmReleaseBuild, JsError> {
    if !backup_verified {
        return Err(JsError::new(
            "mandatory verified stock v1.21 backup must be saved before building",
        ));
    }
    let cfg: EnableConfig = serde_json::from_str(enable_cfg_json)
        .map_err(|e| JsError::new(&format!("invalid EnableConfig JSON: {e}")))?;
    let af = AfReleaseBundle::from_afpack_and_weights(afpack_bytes, weights_bytes)
        .map_err(|e| JsError::new(&e.to_string()))?;
    let out = build_release_v1(stock_input, &af, &cfg).map_err(|e| JsError::new(&e.to_string()))?;
    let receipt_json = to_js_json_pretty(&out.receipt)?;
    Ok(WasmReleaseBuild {
        packed: out.packed,
        receipt_json,
        patch_bundle_json: out.patch_bundle_json,
        enable_cfg: out.enable_cfg_text,
        readme: out.readme_text,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_and_enable_cfg_roundtrip_on_host() {
        let meta_json = release_metadata_json().expect("metadata json");
        let meta: serde_json::Value = serde_json::from_str(&meta_json).expect("parse meta");
        assert_eq!(meta["camera_slug"], "ricoh-gr-iv");
        assert_eq!(meta["release_version"], "v1.21-gr4.1");
        assert_eq!(meta["shared_flash_install_enabled"], false);
        assert_eq!(meta["fenced_partitions_count"], 11);
        assert_eq!(meta["fenced_firmware_count"], 25);

        let bundle_json = generate_enable_cfg_json(true, true, false, true, true).expect("cfg");
        let bundle: serde_json::Value = serde_json::from_str(&bundle_json).expect("parse cfg");
        let cfg_text = bundle["enable_cfg"].as_str().expect("enable_cfg str");
        let parsed_json = verify_enable_cfg_json(cfg_text.as_bytes()).expect("verify cfg");
        let parsed: EnableConfig = serde_json::from_str(&parsed_json).expect("parse back");
        assert_eq!(
            parsed,
            EnableConfig {
                enable: true,
                af: true,
                instant_ui: false,
                battery: true,
                wifi: true,
            }
        );

        let dry_json = generate_enable_cfg_json(false, true, true, true, true).expect("dry");
        let dry: serde_json::Value = serde_json::from_str(&dry_json).expect("parse dry");
        assert_eq!(dry["rtos_enable_flags"], 0);
        assert!(changelog_markdown().contains("v1.21-gr4.1"));
    }
}
