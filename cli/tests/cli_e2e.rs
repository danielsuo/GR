//! End-to-end tests for the `gr` CLI binary (hermetic + optional real firmware).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("gr_cli_test_{}_{}_{}", std::process::id(), tag, id));
        fs::create_dir(&p).expect("create unique temp dir");
        Self(p)
    }

    fn path(&self) -> &PathBuf {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn gr_bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_gr"))
}

#[test]
fn list_supported_and_clean_sd_preserve_dcim() {
    let out = gr_bin()
        .args(["list-supported", "--json"])
        .output()
        .expect("run list-supported");
    assert!(out.status.success());
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["flash_install_enabled"], false);
    assert_eq!(v["releases"].as_array().unwrap().len(), 3);

    let tmp = TempDir::new("clean");
    let sd = tmp.path();
    fs::create_dir_all(sd.join("DCIM/100RICOH")).unwrap();
    fs::write(sd.join("DCIM/100RICOH/R0000001.DNG"), b"precious-photo").unwrap();
    fs::create_dir_all(sd.join("GR")).unwrap();
    fs::write(sd.join("GR/config.json"), b"{}").unwrap();
    fs::create_dir_all(sd.join("GR_BACKUP")).unwrap();
    fs::write(sd.join("GR_BACKUP/keep.txt"), b"backup").unwrap();
    fs::write(sd.join("fwdc239b.bin"), b"stale").unwrap();

    let out = gr_bin()
        .arg("clean-sd")
        .arg(sd)
        .arg("--json")
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(!sd.join("GR").exists());
    assert!(!sd.join("fwdc239b.bin").exists());
    assert!(sd.join("GR_BACKUP/keep.txt").is_file());
    assert_eq!(
        fs::read(sd.join("DCIM/100RICOH/R0000001.DNG")).unwrap(),
        b"precious-photo"
    );

    let out2 = gr_bin()
        .arg("clean-sd")
        .arg(sd)
        .arg("--remove-backup")
        .output()
        .unwrap();
    assert!(out2.status.success());
    assert!(!sd.join("GR_BACKUP").exists());
    assert!(sd.join("DCIM/100RICOH/R0000001.DNG").is_file());
}

#[test]
fn verify_rejects_garbage_and_build_flash_requires_backup() {
    let tmp = TempDir::new("neg");
    let bad = tmp.path().join("nope.bin");
    fs::write(&bad, b"not a ricoh firmware").unwrap();
    let out = gr_bin().arg("verify").arg(&bad).output().unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("[E_FW_NOT_GR]"), "got: {stderr}");

    let out_flash = gr_bin()
        .arg("build-flash")
        .arg(&bad)
        .arg("--manifest")
        .arg(&bad)
        .args(["--battery", "100", "--ack-risk"])
        .output()
        .unwrap();
    assert!(!out_flash.status.success());
    let stderr = String::from_utf8_lossy(&out_flash.stderr);
    assert!(stderr.contains("[E_BACKUP_REQUIRED]"), "got: {stderr}");
}

#[test]
fn real_firmware_cli_full_lifecycle() {
    let root = std::env::var("GR_FW_ROOT")
        .ok()
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("GR_FW_DIR").ok().and_then(|p| {
                let pb = PathBuf::from(p);
                if pb.join("gr3_v221.zip").is_file() {
                    Some(pb)
                } else {
                    pb.parent().map(PathBuf::from)
                }
            })
        })
        .filter(|p| p.join("gr3_v221.zip").is_file());
    let Some(root) = root else {
        return;
    };

    let tmp = TempDir::new("lifecycle");
    let fw = root.join("gr3/fwdc239b.bin");
    let bak = tmp.path().join("gr-backup-gr3-v2.21.zip");
    let sd = tmp.path().join("sd");
    fs::create_dir_all(sd.join("DCIM/100RICOH")).unwrap();
    fs::write(sd.join("DCIM/100RICOH/R0000002.DNG"), b"keep-me").unwrap();

    // backup + verify-backup
    assert!(gr_bin()
        .arg("backup")
        .arg(&fw)
        .arg("--out")
        .arg(&bak)
        .status()
        .unwrap()
        .success());
    assert!(gr_bin()
        .arg("verify-backup")
        .arg(&bak)
        .status()
        .unwrap()
        .success());

    // stage-trial + verify-sd
    assert!(gr_bin()
        .arg("stage-trial")
        .arg(&fw)
        .arg("--sd")
        .arg(&sd)
        .arg("--backup")
        .arg(&bak)
        .arg("--include-stock-backup")
        .status()
        .unwrap()
        .success());
    assert!(sd.join("GR/manifest.json").is_file());
    assert!(sd.join("GR_BACKUP/fwdc239b.bin").is_file());
    assert!(!sd.join("fwdc239b.bin").exists());
    assert!(gr_bin()
        .arg("verify-sd")
        .arg(&sd)
        .status()
        .unwrap()
        .success());

    // stage-trial rejects dirty root when leftover fwdc*.bin exists
    fs::write(sd.join("fwdc239b.bin"), b"leftover").unwrap();
    let dirty = gr_bin()
        .arg("stage-trial")
        .arg(&fw)
        .arg("--sd")
        .arg(&sd)
        .output()
        .unwrap();
    assert!(!dirty.status.success());
    assert!(String::from_utf8_lossy(&dirty.stderr).contains("[E_SD_DIRTY_ROOT]"));

    // restore-stage from backup ZIP removes GR/ and writes verified stock fwdc239b.bin
    assert!(gr_bin()
        .arg("restore-stage")
        .arg(&bak)
        .arg("--sd")
        .arg(&sd)
        .status()
        .unwrap()
        .success());
    assert!(!sd.join("GR").exists());
    assert!(sd.join("fwdc239b.bin").is_file());
    assert_eq!(
        fs::read(sd.join("DCIM/100RICOH/R0000002.DNG")).unwrap(),
        b"keep-me"
    );
    assert!(gr_bin()
        .arg("verify-sd")
        .arg(&sd)
        .status()
        .unwrap()
        .success());

    // patch-dry-run rejects fenced BOOT partition
    let bad_manifest = tmp.path().join("boot_patch.json");
    fs::write(
        &bad_manifest,
        serde_json::json!({
            "schema": "gr-patch-manifest/v1",
            "name": "bad-boot",
            "model": "kb588",
            "base_version": "2.21",
            "base_unpacked_sha256": "aed094bf84870155bbc25e3151e042f50f37e6c1deec26532c98f39570c2ee5f",
            "records": [{
                "label": "touch-boot",
                "partition": "BOOT",
                "payload_offset": 0,
                "expected_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
                "replacement_hex": "00"
            }]
        })
        .to_string(),
    )
    .unwrap();
    let p_err = gr_bin()
        .arg("patch-dry-run")
        .arg(&fw)
        .arg("--manifest")
        .arg(&bad_manifest)
        .output()
        .unwrap();
    assert!(!p_err.status.success());
    assert!(String::from_utf8_lossy(&p_err.stderr).contains("[E_PATCH_FORBIDDEN_PARTITION]"));

    // build-flash fails closed with E_FLASH_INSTALL_GATED even with valid backup + identity manifest
    let id_manifest = tmp.path().join("identity.json");
    fs::write(
        &id_manifest,
        serde_json::json!({
            "schema": "gr-patch-manifest/v1",
            "name": "identity",
            "model": "kb588",
            "base_version": "2.21",
            "base_unpacked_sha256": "aed094bf84870155bbc25e3151e042f50f37e6c1deec26532c98f39570c2ee5f",
            "records": []
        })
        .to_string(),
    )
    .unwrap();
    let gated = gr_bin()
        .arg("build-flash")
        .arg(&fw)
        .arg("--manifest")
        .arg(&id_manifest)
        .arg("--backup")
        .arg(&bak)
        .args(["--battery", "100", "--ack-risk"])
        .output()
        .unwrap();
    assert!(!gated.status.success());
    assert!(String::from_utf8_lossy(&gated.stderr).contains("[E_FLASH_INSTALL_GATED]"));

    // clean-sd leaves DCIM intact
    assert!(gr_bin()
        .arg("clean-sd")
        .arg(&sd)
        .arg("--remove-backup")
        .status()
        .unwrap()
        .success());
    assert!(!sd.join("fwdc239b.bin").exists());
    assert!(!sd.join("GR_BACKUP").exists());
    assert!(sd.join("DCIM/100RICOH/R0000002.DNG").is_file());
}
