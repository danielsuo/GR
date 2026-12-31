//! End-to-end behavioral integration tests for the `fujifilm-x-half` CLI binary across offline `raw2dng`
//! (single, batch, `.DAK`, overwrite protection, non-destructive source preservation), `trial
//! --verify-raw`, `backup --prepare-only`, `stage --sentinel-only`, `probe --diagnostics`, and
//! optional `X5_TEST_FPUPDATE_DAT` real-firmware workflows (`verify-fw`, `backup --verify-only`,
//! `stage`, `install` gate refusal, and `revert-stage`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use gr_fw::targets::fujifilm_xhalf::constants::*;
use gr_fw::targets::fujifilm_xhalf::dng::{
    encode_icatch_trailer, verify_dng_integrity, CfaPattern,
};
use sha2::{Digest, Sha256};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "fujifilm-x-half-cli-test-{}-{tag}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn x5_bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_fujifilm-x-half"))
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().into()
}

fn make_raw(w: u16, h: u16, cfa: CfaPattern, base: u16, span: u16) -> Vec<u8> {
    let trailer = encode_icatch_trailer(w, h, cfa).unwrap();
    let even_w = ((w as usize) + 1) & !1;
    let mut buf = Vec::with_capacity(even_w * (h as usize) * 2 + RAW_TRAILER_SIZE);
    for i in 0..(even_w * (h as usize)) {
        let v = base + ((i * 19) % (span.max(1) as usize)) as u16;
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&trailer);
    buf
}

#[test]
fn cli_raw2dng_single_batch_dak_and_source_safety() {
    let tmp = TempDir::new("raw2dng");
    let dcim = tmp.path().join("100_FUJI");
    fs::create_dir_all(&dcim).unwrap();

    let raw1 = make_raw(24, 32, CfaPattern::Rggb, 260, 3200);
    let dak1 = make_raw(24, 32, CfaPattern::Rggb, 256, 4);
    let raw2 = make_raw(24, 32, CfaPattern::Gbrg, 260, 2800);
    let raw1_path = dcim.join("DSCF0001.RAW");
    let dak1_path = dcim.join("DSCF0001.DAK");
    let raw2_path = dcim.join("DSCF0002.RAW");
    fs::write(&raw1_path, &raw1).unwrap();
    fs::write(&dak1_path, &dak1).unwrap();
    fs::write(&raw2_path, &raw2).unwrap();

    // 1. Refuses --out pointing at the input .RAW file (§6.5).
    let same = x5_bin()
        .args(["raw2dng"])
        .arg(&raw1_path)
        .arg("--out")
        .arg(&raw1_path)
        .arg("--overwrite")
        .output()
        .unwrap();
    assert!(!same.status.success());
    assert_eq!(fs::read(&raw1_path).unwrap(), raw1);

    // 2. Single-file conversion with --no-dak --keep-mtime --json; verify bit-exact pixels.
    let single = x5_bin()
        .args(["raw2dng", "--no-dak", "--keep-mtime", "--json"])
        .arg(&raw1_path)
        .output()
        .unwrap();
    assert!(
        single.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&single.stderr)
    );
    let dng1_path = dcim.join("DSCF0001.DNG");
    let dng1 = fs::read(&dng1_path).unwrap();
    let mut uid1 = [0u8; 16];
    uid1.copy_from_slice(&sha256(&raw1)[..16]);
    verify_dng_integrity(&dng1, &raw1[..raw1.len() - 512], &uid1).unwrap();
    // Source RAW & DAK completely untouched.
    assert_eq!(fs::read(&raw1_path).unwrap(), raw1);
    assert_eq!(fs::read(&dak1_path).unwrap(), dak1);

    // 3. Refuses overwriting existing .DNG without --overwrite.
    let no_ov = x5_bin().arg("raw2dng").arg(&raw1_path).output().unwrap();
    assert!(!no_ov.status.success());

    // 4. Batch directory conversion into --out dir with auto-discovered .DAK on DSCF0001.
    let out_dir = tmp.path().join("dngs");
    let batch = x5_bin()
        .args(["raw2dng", "--json", "--out"])
        .arg(&out_dir)
        .arg(&dcim)
        .output()
        .unwrap();
    assert!(
        batch.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&batch.stderr)
    );
    let items: serde_json::Value = serde_json::from_slice(&batch.stdout).unwrap();
    let arr = items.as_array().unwrap();
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0]["dak_subtracted"], true);
    assert_eq!(arr[1]["dak_subtracted"], false);
    assert!(out_dir.join("DSCF0001.DNG").is_file());
    assert!(out_dir.join("DSCF0002.DNG").is_file());
}

#[test]
fn cli_trial_verify_sd_prepare_and_non_pii_probe_diagnostics() {
    let tmp = TempDir::new("prep");
    let sd = tmp.path().join("sd");
    fs::create_dir_all(&sd).unwrap();

    // backup --prepare-only stages canonical EnableTest.txt ('1\n') and read-only dump_mtd.sh.
    let prep = x5_bin()
        .args(["backup", "--prepare-only", "--sd"])
        .arg(&sd)
        .output()
        .unwrap();
    assert!(prep.status.success());
    assert_eq!(
        fs::read(sd.join("EnableTest.txt")).unwrap(),
        ENABLE_TEST_CANONICAL_CONTENT
    );
    assert!(sd.join("X5_BACKUP/dump_mtd.sh").is_file());
    assert!(sd.join("X5_BACKUP/VFS/A/RO_RES/IQ").is_dir());
    assert!(sd.join("X5_BACKUP/VFS/B/USER_RES").is_dir());

    // trial --verify-raw emits a valid Gate G3 Tier-0 receipt JSON.
    let raw_path = tmp.path().join("DSCF0001.RAW");
    let receipt_path = tmp.path().join("tier0.json");
    fs::write(&raw_path, make_raw(16, 12, CfaPattern::Rggb, 256, 3000)).unwrap();
    let trial = x5_bin()
        .args(["trial", "--verify-raw"])
        .arg(&raw_path)
        .arg("--receipt-out")
        .arg(&receipt_path)
        .arg("--json")
        .output()
        .unwrap();
    assert!(trial.status.success());
    let rec: serde_json::Value = serde_json::from_slice(&fs::read(&receipt_path).unwrap()).unwrap();
    assert_eq!(rec["dng_roundtrip_ok"], true);

    // probe --diagnostics --json produces a valid allowlist-only snapshot + <= 4,096-B issue URL.
    let probe = x5_bin()
        .args(["probe", "--diagnostics", "--json"])
        .output()
        .unwrap();
    assert!(
        probe.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let pj: serde_json::Value = serde_json::from_slice(&probe.stdout).unwrap();
    let diag = pj["diagnostics"].as_object().unwrap();
    assert_eq!(diag.len(), 11);
    let url = pj["github_issue_url"].as_str().unwrap();
    assert!(url.starts_with("https://github.com/libimg/camera/issues/new?template="));
    assert!(url.len() <= MAX_GITHUB_ISSUE_URL_BYTES);

    // Forbidden --force and --skip-backup are hard-rejected by clap argument parser.
    assert!(!x5_bin()
        .args(["install", "--force"])
        .output()
        .unwrap()
        .status
        .success());
    assert!(!x5_bin()
        .args(["install", "--skip-backup"])
        .output()
        .unwrap()
        .status
        .success());

    // Stale `firmware.brn` (including FAT32/exFAT uppercase `FIRMWARE.BRN`) on SD root is rejected
    // with `E_SD_DIRTY_ROOT` so inserting the card cannot trigger an unintended ISP auto-burn.
    for stale_name in [RECOVERY_BRN_FILENAME, "FIRMWARE.BRN"] {
        let dirty_sd = tmp.path().join(format!("dirty-{stale_name}"));
        fs::create_dir_all(&dirty_sd).unwrap();
        fs::write(dirty_sd.join(stale_name), b"stale").unwrap();
        let dirty_out = x5_bin()
            .args(["stage", "--sentinel-only", "--sd"])
            .arg(&dirty_sd)
            .output()
            .unwrap();
        assert!(!dirty_out.status.success());
        assert!(
            String::from_utf8_lossy(&dirty_out.stderr)
                .contains("unexpected firmware file already present on SD root"),
            "stderr={}",
            String::from_utf8_lossy(&dirty_out.stderr)
        );
    }

    // `x5 identify-fw` covers `--list-supported`, unsupported future X half version (`2.1.0` +
    // 1-click `firmware-support.yml` URL with SHA-256 and 0 uploaded bytes), and non-X-half file.
    let list_out = x5_bin()
        .args(["identify-fw", "--list-supported", "--json"])
        .output()
        .unwrap();
    assert!(list_out.status.success());
    let list_json: serde_json::Value = serde_json::from_slice(&list_out.stdout).unwrap();
    assert_eq!(list_json[0]["fuji_version"], "2.0.0");
    assert_eq!(list_json[0]["fuji_internal_version"], "2.00.06");
    assert_eq!(list_json[0]["x5_release_tag"], "v2.0.0-x.5.2");

    let future_fw = tmp.path().join("FPUPDATE_210.DAT");
    let mut future_bytes = vec![0u8; 0x1000];
    future_bytes[..BRN_MAGIC.len()].copy_from_slice(&BRN_MAGIC);
    future_bytes[0x10..0x14].copy_from_slice(&(0x0B00u32).to_le_bytes());
    let banner = b"FFSD_BRN:KC36D10 v2.0x10.0x01@HW_KC36D10_B0\0";
    future_bytes[0x240..0x240 + banner.len()].copy_from_slice(banner);
    fs::write(&future_fw, &future_bytes).unwrap();
    let future_out = x5_bin()
        .arg("identify-fw")
        .arg(&future_fw)
        .arg("--json")
        .output()
        .unwrap();
    assert!(future_out.status.success());
    let future_json: serde_json::Value = serde_json::from_slice(&future_out.stdout).unwrap();
    assert_eq!(future_json["result"]["status"], "unsupported_version");
    assert_eq!(future_json["result"]["detected_version"], "2.1.0");
    assert_eq!(
        future_json["result"]["detected_internal_version"],
        "2.10.01"
    );
    let fw_url = future_json["firmware_support_issue_url"].as_str().unwrap();
    assert!(fw_url.contains("template=firmware-support.yml"), "{fw_url}");
    assert!(fw_url.contains("fw_version=2.1.0"), "{fw_url}");
    assert!(!fw_url.contains("FPUPDATE_210.DAT"), "{fw_url}");

    let bogus_fw = tmp.path().join("NOT_XHALF.DAT");
    fs::write(&bogus_fw, b"PK\x03\x04not-a-firmware").unwrap();
    let bogus_out = x5_bin()
        .arg("identify-fw")
        .arg(&bogus_fw)
        .arg("--json")
        .output()
        .unwrap();
    assert!(bogus_out.status.success());
    let bogus_json: serde_json::Value = serde_json::from_slice(&bogus_out.stdout).unwrap();
    assert_eq!(bogus_json["result"]["status"], "not_x_half_firmware");
    assert!(bogus_json.get("firmware_support_issue_url").is_none());
}

#[test]
fn cli_real_firmware_end_to_end_when_env_set() {
    let Some(fw_os) = std::env::var_os("X5_TEST_FPUPDATE_DAT") else {
        return;
    };
    if fw_os.is_empty() {
        return;
    }
    let fw_path = PathBuf::from(fw_os);
    let tmp = TempDir::new("realfw");
    let sd = tmp.path().join("sd");
    let backup_out = tmp.path().join("backup");
    fs::create_dir_all(&sd).unwrap();

    // 1. verify-fw --json
    // 1. `x5 identify-fw` + `x5 verify-fw --json` on the real 165,795,434-B Ver.2.00 image.
    let id_out = x5_bin()
        .arg("identify-fw")
        .arg(&fw_path)
        .arg("--json")
        .output()
        .unwrap();
    assert!(id_out.status.success());
    let id_json: serde_json::Value = serde_json::from_slice(&id_out.stdout).unwrap();
    assert_eq!(id_json["result"]["status"], "supported");
    assert_eq!(id_json["result"]["fuji_version"], "2.0.0");
    assert_eq!(id_json["result"]["fuji_internal_version"], "2.00.06");
    assert_eq!(id_json["result"]["x5_release_tag"], "v2.0.0-x.5.2");
    assert_eq!(id_json["result"]["stock_sha256"], SHA256_STOCK_FPUPDATE_HEX);
    assert_eq!(
        id_json["result"]["supported_profiles"],
        serde_json::json!(["v1", "p1", "p2"])
    );
    assert!(id_json.get("firmware_support_issue_url").is_none());

    let vf = x5_bin()
        .args(["verify-fw", "--json"])
        .arg(&fw_path)
        .output()
        .unwrap();
    assert!(vf.status.success());
    let vj: serde_json::Value = serde_json::from_slice(&vf.stdout).unwrap();
    assert_eq!(vj["patch_p1_checksum_hex"], "0x03b1d3c0");
    assert_eq!(vj["patch_p1_v0_checksum_hex"], "0x03b1d3bf");

    // 2. Simulate a completed camera dump on `sd/X5_BACKUP/` and run `x5 backup --verify-only`.
    assert!(x5_bin()
        .args(["backup", "--prepare-only", "--sd"])
        .arg(&sd)
        .output()
        .unwrap()
        .status
        .success());
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = fs::File::open(&fw_path).unwrap();
        let mut slice = |off: u64, len: usize| {
            f.seek(SeekFrom::Start(off)).unwrap();
            let mut b = vec![0u8; len];
            f.read_exact(&mut b).unwrap();
            b
        };
        let cold = slice(TEMPLATE_COLD_BIN_OFFSET, TEMPLATE_COLD_BIN_SIZE);
        let lsc = slice(TEMPLATE_LSCIQ_BIN_OFFSET, TEMPLATE_LSCIQ_BIN_SIZE);
        let fw1 = slice(DRAM_CODE_OFFSET, DRAM_CODE_SIZE as usize);
        let mtd0 = slice(ISP_OFFSET, ISP_SIZE as usize);
        fs::write(sd.join("X5_BACKUP/VFS/A/RO_RES/COLD.BIN"), &cold).unwrap();
        fs::write(sd.join("X5_BACKUP/VFS_P2/A/RO_RES/COLD.BIN"), &cold).unwrap();
        for cal_name in ["DEFTPXL0.BIN", "DEFTPXL1.BIN", "DEFTPXL2.BIN", "BPCAP.BIN"] {
            fs::write(sd.join("X5_BACKUP/VFS/A/RO_RES").join(cal_name), cal_name).unwrap();
            fs::write(
                sd.join("X5_BACKUP/VFS_P2/A/RO_RES").join(cal_name),
                cal_name,
            )
            .unwrap();
        }
        fs::write(sd.join("X5_BACKUP/VFS/A/RO_RES/IQ/LSCIQ.BIN"), &lsc).unwrap();
        fs::write(sd.join("X5_BACKUP/VFS_P2/A/RO_RES/IQ/LSCIQ.BIN"), &lsc).unwrap();
        let mtd0_md5_hex = hex_encode_16(&gr_fw::targets::fujifilm_xhalf::md5_bytes(&mtd0));
        fs::write(sd.join("X5_BACKUP/NAND/FW1.BIN"), &fw1).unwrap();
        fs::write(sd.join("X5_BACKUP/MTD/mtd0.bin"), &mtd0).unwrap();
        fs::write(
            sd.join("X5_BACKUP/MTD/proc_mtd.txt"),
            format!(
                "dev:    size   erasesize  name\nmtd0: {:08x} 00020000 \"isp\"\n",
                mtd0.len()
            ),
        )
        .unwrap();
        fs::write(
            sd.join("X5_BACKUP/MTD/md5sums.txt"),
            format!("{mtd0_md5_hex}  mtd0.bin\n"),
        )
        .unwrap();
    }
    // Missing atomic `MTD/DONE` completion sentinel (interrupted on-device dump) fails closed.
    let no_done = x5_bin()
        .args(["backup", "--verify-only", "--sd"])
        .arg(&sd)
        .arg("--firmware")
        .arg(&fw_path)
        .arg("--out")
        .arg(&backup_out)
        .output()
        .unwrap();
    assert!(!no_done.status.success());

    // Complete the stock Ver.2.00 BusyBox `md5sum` dump with atomic `MTD/DONE` -> verifies & seals
    // canonical host SHA-256 (`SHA256_STOCK_ISP_HEX`) plus `device_receipt_algo == "md5"`.
    fs::write(sd.join("X5_BACKUP/MTD/DONE"), "ok count=1 hash=md5sum\n").unwrap();
    let bver = x5_bin()
        .args(["backup", "--verify-only", "--sd"])
        .arg(&sd)
        .arg("--firmware")
        .arg(&fw_path)
        .arg("--out")
        .arg(&backup_out)
        .output()
        .unwrap();
    assert!(
        bver.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&bver.stderr)
    );
    let manifest_path = backup_out.join("backup-manifest.json");
    assert!(manifest_path.is_file());
    let mj: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&manifest_path).unwrap()).unwrap();
    assert_eq!(mj["mtd_partitions"][0]["sha256"], SHA256_STOCK_ISP_HEX);
    assert_eq!(mj["mtd_partitions"][0]["device_receipt_algo"], "md5");
    assert_eq!(mj["mtd_partitions"][0]["device_digest_matched"], true);
    assert!(backup_out.join("MTD/md5sums.txt").is_file());
    assert!(backup_out.join("MTD/DONE").is_file());
    assert!(backup_out.join("MTD/proc_mtd.txt").is_file());
    assert_eq!(
        fs::metadata(backup_out.join("recovery/firmware.brn"))
            .unwrap()
            .len(),
        BRN_SIZE
    );

    // `sha256sums.txt` + `DONE (hash=sha256sum)` path also verifies cleanly when available.
    fs::remove_file(sd.join("X5_BACKUP/MTD/md5sums.txt")).unwrap();
    fs::write(
        sd.join("X5_BACKUP/MTD/sha256sums.txt"),
        format!("{SHA256_STOCK_ISP_HEX}  mtd0.bin\n"),
    )
    .unwrap();
    fs::write(sd.join("X5_BACKUP/MTD/DONE"), "ok count=1 hash=sha256sum\n").unwrap();
    let backup_out_sha = tmp.path().join("backup-archive-sha256");
    let bver_sha = x5_bin()
        .args(["backup", "--verify-only", "--sd"])
        .arg(&sd)
        .arg("--firmware")
        .arg(&fw_path)
        .arg("--out")
        .arg(&backup_out_sha)
        .output()
        .unwrap();
    assert!(
        bver_sha.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&bver_sha.stderr)
    );
    let mj_sha: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(backup_out_sha.join("backup-manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(mj_sha["mtd_partitions"][0]["sha256"], SHA256_STOCK_ISP_HEX);
    assert_eq!(mj_sha["mtd_partitions"][0]["device_receipt_algo"], "sha256");
    assert!(mj_sha["mtd_partitions"][0].get("device_md5").is_none());

    // 3. Stage patched Path 2B FPUPDATE.DAT, verify `install` hard-refuses battery=79% (G7) and
    //    missing --confirm-fresh-boot (G8) with contextual non-PII diagnostic issue URLs.
    assert!(x5_bin()
        .args(["stage", "--sd"])
        .arg(&sd)
        .arg("--firmware")
        .arg(&fw_path)
        .output()
        .unwrap()
        .status
        .success());
    let raw_path = tmp.path().join("DSCF0001.RAW");
    fs::write(&raw_path, make_raw(16, 12, CfaPattern::Rggb, 256, 3000)).unwrap();

    let low_bat = x5_bin()
        .args(["install", "--firmware"])
        .arg(&fw_path)
        .arg("--backup")
        .arg(&manifest_path)
        .arg("--tier0")
        .arg(&raw_path)
        .arg("--sd")
        .arg(&sd)
        .args(["--battery", "79", "--confirm-fresh-boot"])
        .output()
        .unwrap();
    assert!(!low_bat.status.success());
    let stderr_g7 = String::from_utf8_lossy(&low_bat.stderr);
    assert!(
        stderr_g7.contains("gate G7 FAILED (E_BATTERY_LOW)"),
        "{stderr_g7}"
    );

    let stale_boot = x5_bin()
        .args(["install", "--firmware"])
        .arg(&fw_path)
        .arg("--backup")
        .arg(&manifest_path)
        .arg("--tier0")
        .arg(&raw_path)
        .arg("--sd")
        .arg(&sd)
        .args(["--battery", "95"])
        .output()
        .unwrap();
    assert!(!stale_boot.status.success());
    let stderr_g8 = String::from_utf8_lossy(&stale_boot.stderr);
    assert!(
        stderr_g8.contains("gate G8 FAILED (E_BOOT_NOT_FRESH)"),
        "{stderr_g8}"
    );

    // 4. Stale `firmware.brn` on SD root blocks `x5 stage` and `x5 install` (`E_SD_DIRTY_ROOT`),
    //    and `x5 revert-stage` stages factory-stock signed FPUPDATE.DAT while cleaning up both
    //    `EnableTest.txt` and `firmware.brn`.
    fs::write(sd.join("firmware.brn"), b"stale").unwrap();
    let dirty_stage = x5_bin()
        .args(["stage", "--sd"])
        .arg(&sd)
        .arg("--firmware")
        .arg(&fw_path)
        .output()
        .unwrap();
    assert!(!dirty_stage.status.success());
    assert!(String::from_utf8_lossy(&dirty_stage.stderr)
        .contains("unexpected firmware file already present on SD root"));
    let dirty_install = x5_bin()
        .args(["install", "--firmware"])
        .arg(&fw_path)
        .arg("--backup")
        .arg(&manifest_path)
        .arg("--tier0")
        .arg(&raw_path)
        .arg("--sd")
        .arg(&sd)
        .args(["--battery", "85", "--confirm-fresh-boot"])
        .output()
        .unwrap();
    assert!(!dirty_install.status.success());
    assert!(String::from_utf8_lossy(&dirty_install.stderr)
        .contains("unexpected firmware file already present on SD root"));

    let rev = x5_bin()
        .args(["revert-stage", "--sd"])
        .arg(&sd)
        .arg("--firmware")
        .arg(&fw_path)
        .output()
        .unwrap();
    assert!(rev.status.success());
    assert_eq!(
        fs::metadata(sd.join("FPUPDATE.DAT")).unwrap().len(),
        FPUPDATE_SIZE
    );
    assert!(!sd.join("EnableTest.txt").exists());
    assert!(!sd.join("firmware.brn").exists());

    //    `--mode path2a` is refused without `--unsafe-expert-rsvfww`.
    let blocked_2a = x5_bin()
        .args(["stage", "--mode", "path2a", "--sd"])
        .arg(&sd)
        .arg("--firmware")
        .arg(&fw_path)
        .output()
        .unwrap();
    assert!(!blocked_2a.status.success());
    assert!(String::from_utf8_lossy(&blocked_2a.stderr).contains("--unsafe-expert-rsvfww"));

    //    Path R1 with `--keep-service-files` keeps `EnableTest.txt` but STILL removes `FIRMWARE.BRN`
    //    case-insensitively.
    fs::write(sd.join("EnableTest.txt"), b"1\n").unwrap();
    fs::write(sd.join("FIRMWARE.BRN"), b"stale").unwrap();
    let rev_keep = x5_bin()
        .args(["revert-stage", "--keep-service-files", "--sd"])
        .arg(&sd)
        .arg("--firmware")
        .arg(&fw_path)
        .output()
        .unwrap();
    assert!(rev_keep.status.success());
    assert!(sd.join("EnableTest.txt").exists());
    assert!(!sd.join("FIRMWARE.BRN").exists());

    //    Path R2 `--recovery-brn` clears `enabletest.txt` + `FPUPDATE.DAT` case-insensitively,
    //    stages `firmware.brn`, and refuses a second run while `firmware.brn` is already present.
    fs::remove_file(sd.join("EnableTest.txt")).unwrap();
    fs::write(sd.join("enabletest.TXT"), b"1\n").unwrap();
    let rev_r2 = x5_bin()
        .args(["revert-stage", "--recovery-brn", "--sd"])
        .arg(&sd)
        .arg("--firmware")
        .arg(&fw_path)
        .output()
        .unwrap();
    assert!(rev_r2.status.success());
    assert!(!sd.join("enabletest.TXT").exists());
    assert!(!sd.join("FPUPDATE.DAT").exists());
    assert_eq!(
        fs::metadata(sd.join("firmware.brn")).unwrap().len(),
        BRN_SIZE
    );
    let rev_r2_dirty = x5_bin()
        .args(["revert-stage", "--recovery-brn", "--sd"])
        .arg(&sd)
        .arg("--firmware")
        .arg(&fw_path)
        .output()
        .unwrap();
    assert!(!rev_r2_dirty.status.success());
    fs::remove_file(sd.join("firmware.brn")).unwrap();

    //    Path R3 `--restore-hdr3` refuses to run without prior `--prepare-hdr3` SD verification,
    //    and `--prepare-hdr3` + `--verify-hdr3-readback` verify SHA-256 fail-closed.
    let unprep_r3 = x5_bin()
        .args(["revert-stage", "--restore-hdr3"])
        .arg(&manifest_path)
        .output()
        .unwrap();
    assert!(!unprep_r3.status.success());
    assert!(String::from_utf8_lossy(&unprep_r3.stderr).contains("--prepare-hdr3"));
    let prep_r3 = x5_bin()
        .args(["revert-stage", "--prepare-hdr3"])
        .arg(&manifest_path)
        .arg("--sd")
        .arg(&sd)
        .output()
        .unwrap();
    assert!(
        prep_r3.status.success(),
        "prepare-hdr3 failed: {}",
        String::from_utf8_lossy(&prep_r3.stderr)
    );
    let bad_rb_r3 = x5_bin()
        .args(["revert-stage", "--verify-hdr3-readback"])
        .arg(&manifest_path)
        .arg("--sd")
        .arg(&sd)
        .output()
        .unwrap();
    assert!(!bad_rb_r3.status.success());
}

#[test]
fn changelog_subcommand_matches_stored_markdown_offline() {
    let out = x5_bin()
        .args(["changelog", "--json"])
        .output()
        .expect("changelog --json");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("json");
    assert_eq!(v["release_version"], "v2.0.0-x.5.2");
    assert_eq!(v["path"], "changelogs/fujifilm-x-half.md");
    assert_eq!(v["sha256"].as_str().map(str::len), Some(64));
    let md = v["markdown"].as_str().expect("markdown present");
    assert!(md.contains("v2.0.0-x.5.2"));
    assert!(md.contains(SHA256_FPUPDATE_V1_V6_HEX));
    assert!(md.contains(SHA256_FPUPDATE_V1_V7_HEX));
    assert!(md.contains("docs/fujifilm-x-half.md"));

    let sum_json = x5_bin()
        .args(["changelog", "--summary", "--json"])
        .output()
        .expect("changelog --summary --json");
    assert!(sum_json.status.success());
    let sv: serde_json::Value = serde_json::from_slice(&sum_json.stdout).expect("json");
    assert!(sv["markdown"].is_null());
    assert!(sv["summary"].as_str().unwrap().contains("v2.0.0-x.5.2"));

    let sum = x5_bin()
        .args(["changelog", "--summary"])
        .output()
        .expect("changelog --summary");
    assert!(sum.status.success());
    assert!(String::from_utf8_lossy(&sum.stdout).contains("v2.0.0-x.5.2"));

    let raw = x5_bin().arg("changelog").output().expect("changelog");
    assert!(raw.status.success());
    assert_eq!(String::from_utf8_lossy(&raw.stdout), md);
}
