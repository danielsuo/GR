//! End-to-end integration tests for multi-vendor `gr targets`, `gr inspect`,
//! and fail-closed `SupportTier`-gated `stage-trial` / `verify` / `backup` /
//! `patch-dry-run` / `restore-stage` / `build-flash` CLI workflows.

use gr_fw::{
    sha256_hex, sum_u32_le, write_store_zip, CONTAINER_FOOTER_LEN, CONTAINER_FW_TYPE,
    CONTAINER_HEADER_LEN, CONTAINER_MARKER,
};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "gr_cli_multicam_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ));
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

fn synthetic_payload(tag: &[u8]) -> Vec<u8> {
    let mut buf = vec![0u8; 4096];
    let n = tag.len().min(64);
    buf[..n].copy_from_slice(&tag[..n]);
    for (i, b) in buf[n..].iter_mut().enumerate() {
        *b = ((i * 13) & 0x3f) as u8;
    }
    for i in 0..4096usize {
        buf.push((i & 0xff) as u8);
    }
    buf.extend(core::iter::repeat_n(0xffu8, 4096));
    buf
}

fn synthetic_ricoh_gr4_container() -> Vec<u8> {
    let mut unpacked = Vec::new();
    let mut hdr = [0u8; 16];
    hdr[..8].copy_from_slice(b"BOOTPARA");
    hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&16u32.to_le_bytes());
    unpacked.extend_from_slice(&hdr);
    unpacked.extend_from_slice(&[0x55u8; 16]);
    let s = sum_u32_le(&unpacked).unwrap();
    unpacked.extend_from_slice(&s.wrapping_neg().to_le_bytes());

    let mut lzss = Vec::new();
    lzss.extend_from_slice(&(0x8000u16 | (unpacked.len() as u16)).to_be_bytes());
    lzss.extend_from_slice(&unpacked);
    lzss.extend_from_slice(&0u16.to_be_bytes());

    let model_id: u16 = 0x027c;
    let version = [1u8, 20, 0, 1];
    let mut buf = vec![0u8; CONTAINER_HEADER_LEN];
    buf[..8].copy_from_slice(b"RICOH\0\0\0");
    buf[0x08..0x0d].copy_from_slice(b"GR IV");
    buf[0x30..0x34].copy_from_slice(&u32::from(model_id).to_le_bytes());
    buf[0x38..0x3c].copy_from_slice(&version);
    buf[0x50..0x54].copy_from_slice(&version);
    buf[0x58..0x62].copy_from_slice(b"2026-11-10");
    buf[0x78..0x7a].copy_from_slice(&model_id.to_le_bytes());
    buf[0x7a..0x7c].copy_from_slice(&model_id.to_le_bytes());
    buf[0x7c..0x80].copy_from_slice(&CONTAINER_MARKER.to_le_bytes());
    buf.extend_from_slice(&lzss);
    while !buf.len().is_multiple_of(4) {
        buf.push(0);
    }
    let mut footer = [0u8; CONTAINER_FOOTER_LEN];
    footer[0..2].copy_from_slice(&model_id.to_le_bytes());
    footer[2..4].copy_from_slice(&model_id.to_le_bytes());
    footer[4..8].copy_from_slice(&CONTAINER_MARKER.to_le_bytes());
    footer[8..12].copy_from_slice(&CONTAINER_FW_TYPE.to_le_bytes());
    footer[12..16].copy_from_slice(&(lzss.len() as u32).to_le_bytes());
    footer[16..20].copy_from_slice(&(unpacked.len() as u32).to_le_bytes());
    buf.extend_from_slice(&footer);
    let body_sum = sum_u32_le(&buf).unwrap();
    let end = buf.len();
    buf[end - 4..end].copy_from_slice(&body_sum.wrapping_neg().to_le_bytes());
    buf
}

#[test]
fn targets_subcommand_lists_all_vendors_tiers_capabilities_and_safety_policies() {
    // JSON listing across all 11 targets.
    let out = gr_bin().args(["targets", "--json"]).output().unwrap();
    assert!(out.status.success(), "{:?}", out);
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["flash_install_enabled"], false);
    assert_eq!(v["target_count"], 11);
    let targets = v["targets"].as_array().unwrap();
    assert_eq!(targets.len(), 11);
    for t in targets {
        assert_eq!(t["capabilities"]["flash_write"], false);
        assert_eq!(t["safety_policy"]["flash_write_allowed"], false);
        assert_eq!(t["safety_policy"]["persistent_nvram_write_allowed"], false);
        assert_eq!(t["safety_policy"]["power_cycle_restores_stock"], true);
        assert!(!t["safety_policy"]["blocked_device_nodes"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(!t["safety_policy"]["blocked_updater_globs"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(!t["safety_policy"]["blocked_service_modes"]
            .as_array()
            .unwrap()
            .is_empty());
    }

    // Plain output covers all three vendors, tiers, and zero-flash invariants.
    let plain = gr_bin().arg("targets").output().unwrap();
    assert!(plain.status.success());
    let stdout = String::from_utf8_lossy(&plain.stdout);
    for needle in [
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
        "container_verify_and_ram_trial",
        "container_inspect_read_only",
        "tether_and_sim_only",
        "isolated_gated_patcher",
        "fwdc*.bin",
        "*.lin",
        "FPUPDATE.DAT",
        "flash_write_allowed=false",
    ] {
        assert!(stdout.contains(needle), "missing `{needle}` in:\n{stdout}");
    }

    // Vendor filter & legacy short-alias lookup.
    let pana = gr_bin()
        .args(["targets", "--vendor", "panasonic", "--json"])
        .output()
        .unwrap();
    assert!(pana.status.success());
    let pv: serde_json::Value = serde_json::from_slice(&pana.stdout).unwrap();
    assert_eq!(pv["target_count"], 3);

    let legacy = gr_bin()
        .args(["targets", "--target", "gr4", "--json"])
        .output()
        .unwrap();
    assert!(legacy.status.success());
    let lv: serde_json::Value = serde_json::from_slice(&legacy.stdout).unwrap();
    assert_eq!(lv["targets"][0]["slug"], "ricoh-gr-iv");

    // Unknown vendor & target fail closed with E_TARGET_UNKNOWN.
    let bad = gr_bin()
        .args(["targets", "--target", "canon-r5"])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("[E_TARGET_UNKNOWN]"));

    let bad_vendor = gr_bin()
        .args(["targets", "--vendor", "hasselblad"])
        .output()
        .unwrap();
    assert!(!bad_vendor.status.success());
    assert!(String::from_utf8_lossy(&bad_vendor.stderr).contains("[E_TARGET_UNKNOWN]"));
}

#[test]
fn inspect_subcommand_handles_ricoh_panasonic_body_lens_and_fujifilm_dat() {
    let tmp = TempDir::new("inspect");

    // 1. Panasonic GM1 body .bin (auto-detect, JSON + plain).
    let gm1_bytes = synthetic_payload(b"SAMPLE_GM1_HEADER\0");
    let gm1_path = tmp.path().join("GM1__V11.bin");
    fs::write(&gm1_path, &gm1_bytes).unwrap();

    let out = gr_bin()
        .arg("inspect")
        .arg(&gm1_path)
        .arg("--json")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["vendor"], "panasonic");
    assert_eq!(v["target_slug"], "panasonic-gm1");
    assert_eq!(v["status"], "read_only_structural_inspection");
    assert_eq!(v["structure"]["sha256"], sha256_hex(&gm1_bytes));
    assert_eq!(v["structure"]["size_bytes"], gm1_bytes.len());
    assert_eq!(v["structure"]["sections"].as_array().unwrap().len(), 3);
    assert_eq!(v["safety"]["support_tier"], "container_inspect_read_only");
    assert_eq!(v["safety"]["flash_write_allowed"], false);
    assert_eq!(v["safety"]["trial_staging_allowed"], false);
    assert_eq!(v["safety"]["updater_filename_blocked_from_sd_root"], true);
    assert_eq!(v["detail"]["header_offsets_assumed"], false);

    let plain = gr_bin().arg("inspect").arg(&gm1_path).output().unwrap();
    assert!(plain.status.success());
    let plain_out = String::from_utf8_lossy(&plain.stdout);
    assert!(plain_out.contains("panasonic-gm1"));
    assert!(plain_out.contains(&sha256_hex(&gm1_bytes)));
    assert!(plain_out.contains("tier=container_inspect_read_only"));

    // 2. Panasonic H-FS12032 12-32mm lens .lin (inside .zip & raw uppercase .LIN).
    let lin_bytes = synthetic_payload(b"SAMPLE_12032_HDR\0");
    let lin_zip_path = tmp.path().join("h_fs12032_update.zip");
    let lin_zip = write_store_zip(&[("FS12032V11.LIN", &lin_bytes)]).unwrap();
    fs::write(&lin_zip_path, &lin_zip).unwrap();

    let out_lin = gr_bin()
        .arg("inspect")
        .arg(&lin_zip_path)
        .arg("--json")
        .output()
        .unwrap();
    assert!(out_lin.status.success());
    let lv: serde_json::Value = serde_json::from_slice(&out_lin.stdout).unwrap();
    assert_eq!(lv["target_slug"], "panasonic-h-fs12032");
    assert_eq!(lv["target_kind"], "interchangeable_lens");
    assert_eq!(lv["structure"]["sha256"], sha256_hex(&lin_bytes));
    assert_eq!(lv["format_classification"], "panasonic_lumix_lens_lin");
    assert_eq!(lv["detail"]["package_kind"], "lens_firmware_lin");

    // 3. Fujifilm FPUPDATE.DAT & XF*.DAT (explicit --target + auto-detect).
    let dat_bytes = synthetic_payload(b"\x80\x81\x82\x83");
    let dat_path = tmp.path().join("FPUPDATE.DAT");
    fs::write(&dat_path, &dat_bytes).unwrap();

    let out_fuji = gr_bin()
        .arg("inspect")
        .arg(&dat_path)
        .args(["--target", "fujifilm-x100vi", "--json"])
        .output()
        .unwrap();
    assert!(out_fuji.status.success());
    let fv: serde_json::Value = serde_json::from_slice(&out_fuji.stdout).unwrap();
    assert_eq!(fv["vendor"], "fujifilm");
    assert_eq!(fv["target_slug"], "fujifilm-x100vi");
    assert_eq!(fv["structure"]["sha256"], sha256_hex(&dat_bytes));
    assert_eq!(fv["safety"]["support_tier"], "tether_and_sim_only");
    assert_eq!(fv["safety"]["trial_staging_allowed"], false);

    let xf_path = tmp.path().join("xf000023.dat");
    fs::write(&xf_path, &dat_bytes).unwrap();
    let out_xf = gr_bin()
        .arg("inspect")
        .arg(&xf_path)
        .args(["--target", "fujifilm-xf23f2", "--json"])
        .output()
        .unwrap();
    assert!(out_xf.status.success());
    let xfv: serde_json::Value = serde_json::from_slice(&out_xf.stdout).unwrap();
    assert_eq!(xfv["target_slug"], "fujifilm-xf23f2");
    assert_eq!(xfv["format_classification"], "fujifilm_xf_lens_dat");
    assert_eq!(xfv["detail"]["package_kind"], "xf_lens_dat");

    // 4. Ricoh GR IV synthetic container (auto-detect + legacy alias `gr4`).
    let gr4_bytes = synthetic_ricoh_gr4_container();
    let gr4_path = tmp.path().join("fwdc248b.bin");
    fs::write(&gr4_path, &gr4_bytes).unwrap();

    let out_gr4 = gr_bin()
        .arg("inspect")
        .arg(&gr4_path)
        .args(["--target", "gr4", "--json"])
        .output()
        .unwrap();
    assert!(out_gr4.status.success());
    let gv: serde_json::Value = serde_json::from_slice(&out_gr4.stdout).unwrap();
    assert_eq!(gv["vendor"], "ricoh");
    assert_eq!(gv["target_slug"], "ricoh-gr-iv");
    assert_eq!(
        gv["safety"]["support_tier"],
        "container_verify_and_ram_trial"
    );
    assert_eq!(gv["safety"]["flash_write_allowed"], false);

    // 5. Rejects empty file, oversized sparse file, and body/lens target mismatch fail-closed.
    let empty_path = tmp.path().join("empty.bin");
    fs::write(&empty_path, b"").unwrap();
    let bad_empty = gr_bin().arg("inspect").arg(&empty_path).output().unwrap();
    assert!(!bad_empty.status.success());
    assert!(String::from_utf8_lossy(&bad_empty.stderr).contains("[E_FW_TRUNCATED]"));

    let huge_path = tmp.path().join("oversized.bin");
    let huge_file = fs::File::create(&huge_path).unwrap();
    huge_file
        .set_len((gr_fw::MAX_UNPACKED_LEN as u64) + 1)
        .unwrap();
    drop(huge_file);
    let bad_huge = gr_bin()
        .arg("inspect")
        .arg(&huge_path)
        .args(["--target", "panasonic-gm1"])
        .output()
        .unwrap();
    assert!(!bad_huge.status.success());
    assert!(String::from_utf8_lossy(&bad_huge.stderr).contains("[E_FW_SIZE_MISMATCH]"));

    let bad_mm = gr_bin()
        .arg("inspect")
        .arg(&gm1_path)
        .args(["--target", "panasonic-h-fs12032"])
        .output()
        .unwrap();
    assert!(!bad_mm.status.success());
    assert!(String::from_utf8_lossy(&bad_mm.stderr).contains("[E_TARGET_MISMATCH]"));
}

#[test]
fn stage_and_mutating_commands_fail_closed_on_read_only_and_tether_only_targets() {
    let tmp = TempDir::new("gate");
    let sd = tmp.path().join("sd");
    fs::create_dir_all(&sd).unwrap();

    let sample = synthetic_payload(b"READ_ONLY_SAMPLE\0");
    let gm1_file = tmp.path().join("GM1__V11.bin");
    fs::write(&gm1_file, &sample).unwrap();
    let lin_file = tmp.path().join("FS12032V11.lin");
    fs::write(&lin_file, &sample).unwrap();
    let dat_file = tmp.path().join("FPUPDATE.DAT");
    fs::write(&dat_file, &sample).unwrap();

    // Every non-ContainerVerifyAndRamTrial target fails closed on stage-trial
    // with actionable `[E_TARGET_UNSUPPORTED]` naming target, tier, and capability,
    // and leaves the SD card directory 100% untouched.
    for (slug, expected_tier, file) in [
        ("panasonic-gm1", "container_inspect_read_only", &gm1_file),
        ("panasonic-gm5", "container_inspect_read_only", &gm1_file),
        (
            "panasonic-h-fs12032",
            "container_inspect_read_only",
            &lin_file,
        ),
        ("fujifilm-x100vi", "tether_and_sim_only", &dat_file),
        ("fujifilm-x-t30-iii", "tether_and_sim_only", &dat_file),
        ("fujifilm-xf23f2", "tether_and_sim_only", &dat_file),
        ("fujifilm-xc15-45", "tether_and_sim_only", &dat_file),
    ] {
        let out = gr_bin()
            .arg("stage-trial")
            .arg(file)
            .arg("--sd")
            .arg(&sd)
            .args(["--target", slug])
            .output()
            .unwrap();
        assert!(!out.status.success(), "{slug} must fail closed");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("[E_TARGET_UNSUPPORTED]")
                && stderr.contains(slug)
                && stderr.contains(expected_tier)
                && stderr.contains("sd_ram_trial_pack")
                && stderr.contains("gr inspect"),
            "unexpected stderr for {slug}: {stderr}"
        );
        assert_eq!(
            fs::read_dir(&sd).unwrap().count(),
            0,
            "SD dir modified on rejected {slug}"
        );
    }

    // Auto-detected Panasonic GM1 `.bin` and H-FS12032 `.lin` without `--target` also fail closed.
    for (file, expected_slug) in [
        (&gm1_file, "panasonic-gm1"),
        (&lin_file, "panasonic-h-fs12032"),
    ] {
        let out = gr_bin()
            .arg("stage-trial")
            .arg(file)
            .arg("--sd")
            .arg(&sd)
            .output()
            .unwrap();
        assert!(!out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("[E_TARGET_UNSUPPORTED]") && stderr.contains(expected_slug),
            "got: {stderr}"
        );
    }
    let generic_lin = tmp.path().join("JM101110.lin");
    fs::write(&generic_lin, &sample).unwrap();
    for (file, expected_slug) in [
        (&dat_file, "fujifilm-x100vi"),
        (&generic_lin, "panasonic-h-fs12032"),
    ] {
        let out = gr_bin()
            .arg("stage-trial")
            .arg(file)
            .arg("--sd")
            .arg(&sd)
            .output()
            .unwrap();
        assert!(!out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("[E_TARGET_UNSUPPORTED]") && stderr.contains(expected_slug),
            "got: {stderr}"
        );
    }

    // Verify, backup, patch-dry-run, restore-stage, and build-flash also fail closed on non-trial targets.
    let out_zip = tmp.path().join("backup.zip");
    assert!(String::from_utf8_lossy(
        &gr_bin()
            .arg("verify")
            .arg(&gm1_file)
            .args(["--target", "panasonic-gm1"])
            .output()
            .unwrap()
            .stderr
    )
    .contains("[E_TARGET_UNSUPPORTED]"));
    assert!(String::from_utf8_lossy(
        &gr_bin()
            .arg("backup")
            .arg(&dat_file)
            .arg("--out")
            .arg(&out_zip)
            .args(["--target", "fujifilm-x100vi"])
            .output()
            .unwrap()
            .stderr
    )
    .contains("[E_TARGET_UNSUPPORTED]"));
    assert!(!out_zip.exists());
    assert!(String::from_utf8_lossy(
        &gr_bin()
            .arg("patch-dry-run")
            .arg(&lin_file)
            .args(["--target", "panasonic-h-fs12032"])
            .output()
            .unwrap()
            .stderr
    )
    .contains("[E_TARGET_UNSUPPORTED]"));
    assert!(String::from_utf8_lossy(
        &gr_bin()
            .arg("restore-stage")
            .arg(&dat_file)
            .arg("--sd")
            .arg(&sd)
            .args(["--target", "fujifilm-x-t30-iii"])
            .output()
            .unwrap()
            .stderr
    )
    .contains("[E_TARGET_UNSUPPORTED]"));
    assert!(String::from_utf8_lossy(
        &gr_bin()
            .arg("build-flash")
            .arg(&gm1_file)
            .arg("--manifest")
            .arg(&gm1_file)
            .args([
                "--target",
                "panasonic-gm1",
                "--battery",
                "100",
                "--ack-risk"
            ])
            .output()
            .unwrap()
            .stderr
    )
    .contains("[E_TARGET_UNSUPPORTED]"));

    // Auto-detected Fujifilm FPUPDATE.DAT without --target fails closed and writes zero SD files.
    let fp_no_target = gr_bin()
        .arg("stage-trial")
        .arg(&dat_file)
        .arg("--sd")
        .arg(&sd)
        .output()
        .unwrap();
    assert!(!fp_no_target.status.success());
    assert_eq!(fs::read_dir(&sd).unwrap().count(), 0);

    // Ricoh canonical (`ricoh-gr-iv`) and legacy (`ricoh-gr4`, `gr4`) slugs pass the SupportTier gate
    // (failing only on synthetic unpinned version v1.20, never on E_TARGET_UNSUPPORTED).
    let gr4_synth = tmp.path().join("fwdc248b.bin");
    fs::write(&gr4_synth, synthetic_ricoh_gr4_container()).unwrap();
    for slug in ["ricoh-gr-iv", "ricoh-gr4", "gr4"] {
        let out = gr_bin()
            .arg("stage-trial")
            .arg(&gr4_synth)
            .arg("--sd")
            .arg(&sd)
            .args(["--target", slug])
            .output()
            .unwrap();
        assert!(!out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("[E_FW_UNSUPPORTED_VERSION]"),
            "expected Ricoh tier gate pass for {slug}, got: {stderr}"
        );
    }

    // Crafted ZIP with path-traversal entry (`../GM1.bin`) is rejected fail-closed by `gr inspect`.
    let mut bad_zip = write_store_zip(&[("sub/GM1.bin", &sample)]).unwrap();
    for w in 0..bad_zip.len().saturating_sub(11) {
        if &bad_zip[w..w + 11] == b"sub/GM1.bin" {
            bad_zip[w..w + 11].copy_from_slice(b"../GM1__bin");
        }
    }
    let bad_zip_path = tmp.path().join("traversal.zip");
    fs::write(&bad_zip_path, &bad_zip).unwrap();
    let trav = gr_bin().arg("inspect").arg(&bad_zip_path).output().unwrap();
    assert!(!trav.status.success());
    let trav_err = String::from_utf8_lossy(&trav.stderr);
    assert!(
        trav_err.contains("[E_SD_PATH_INVALID]") || trav_err.contains("[E_FW_ZIP_INVALID]"),
        "got: {trav_err}"
    );
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn synthetic_panasonic_upd_gm5() -> Vec<u8> {
    let body_len = 0x400 + 64;
    let mut buf = vec![0u8; 0x200 + body_len];
    buf[0x00..0x04].copy_from_slice(b"UPD\0");
    buf[0x04..0x08].copy_from_slice(&0x200u32.to_le_bytes());
    buf[0x08..0x0C].copy_from_slice(&0x200u32.to_le_bytes());
    buf[0x0C..0x0F].copy_from_slice(b"GM5");
    buf[0x1C..0x1E].copy_from_slice(&0x0110u16.to_le_bytes());
    buf[0x1E..0x20].copy_from_slice(&0x0110u16.to_le_bytes());
    buf[0x20..0x24].copy_from_slice(&4u32.to_le_bytes());
    buf[0x24..0x28].copy_from_slice(&0x0127_1748u32.to_le_bytes());
    buf[0x2C..0x30].copy_from_slice(&3u32.to_le_bytes());
    buf[0x34..0x38].copy_from_slice(&3u32.to_le_bytes());
    buf[0x38..0x3C].copy_from_slice(&0x200u32.to_le_bytes());
    buf[0x3C..0x40].copy_from_slice(&(body_len as u32).to_le_bytes());

    let mut mirror = [0u8; 0x40];
    mirror.copy_from_slice(&buf[..0x40]);
    let body = &mut buf[0x200..];
    body[..10].copy_from_slice(b"panasonic\0");
    body[0x20..0x60].fill(0x2a);
    body[0xA0..0xE0].copy_from_slice(&mirror);
    body[0xE8..0xEC].copy_from_slice(&2u32.to_le_bytes());
    for (i, (name, rel, flash)) in [("program", 0x400u32, 0u32), ("armcode", 0x420, 0x0176_0000)]
        .into_iter()
        .enumerate()
    {
        let e = &mut body[0xEC + i * 0x5C..0xEC + (i + 1) * 0x5C];
        e[..name.len()].copy_from_slice(name.as_bytes());
        e[0x0C..0x10].copy_from_slice(&rel.to_le_bytes());
        e[0x10..0x14].copy_from_slice(&32u32.to_le_bytes());
        e[0x14..0x18].copy_from_slice(&flash.to_le_bytes());
        e[0x18..0x1C].copy_from_slice(&3u32.to_le_bytes());
        e[0x3C..0x4C].fill(0x11);
    }
    body[0x400..0x440].fill(0x7c);
    let crc = crc32_ieee(&buf[0x200..]);
    buf[0x40..0x44].copy_from_slice(&crc.to_le_bytes());
    buf
}

fn synthetic_panasonic_pl_12_32() -> Vec<u8> {
    let payload_len = 64usize;
    let mut buf = vec![0u8; 0x20 + payload_len + 0x20];
    buf[0x00..0x02].copy_from_slice(b"PL");
    buf[0x02..0x04].copy_from_slice(&0x1020u16.to_le_bytes());
    buf[0x04..0x08].copy_from_slice(&0x0000_1000u32.to_le_bytes());
    buf[0x08..0x0C].copy_from_slice(&0x0001_0000u32.to_le_bytes());
    buf[0x0C..0x10].copy_from_slice(&(payload_len as u32).to_le_bytes());
    buf[0x10..0x12].copy_from_slice(&0x1200u16.to_le_bytes());
    buf[0x20..0x50].fill(0x33);
    for i in 0..16usize {
        buf[0x50 + i] = (i as u8) * 0x11;
    }
    let mut hdr = [0u8; 0x1C];
    hdr.copy_from_slice(&buf[..0x1C]);
    let trl = buf.len() - 0x20;
    buf[trl..trl + 0x1C].copy_from_slice(&hdr);
    let sum = sum_u32_le(&buf[..buf.len() - 4]).unwrap();
    let end = buf.len();
    buf[end - 4..end].copy_from_slice(&sum.wrapping_neg().to_le_bytes());
    buf
}

#[test]
fn inspect_verifies_panasonic_upd_and_pl_containers_and_rejects_tamper() {
    let tmp = TempDir::new("pana_containers");
    let sd = tmp.path().join("sd");
    fs::create_dir(&sd).unwrap();

    // Valid UPD\0 GM5 body .bin (auto-detected even under a generic filename).
    let upd = synthetic_panasonic_upd_gm5();
    let upd_path = tmp.path().join("body_update.bin");
    fs::write(&upd_path, &upd).unwrap();
    let out = gr_bin()
        .arg("inspect")
        .arg(&upd_path)
        .arg("--json")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["target_slug"], "panasonic-gm5");
    assert_eq!(v["status"], "read_only_container_checksum_verified");
    assert_eq!(v["format_classification"], "panasonic_lumix_upd_body_bin");
    assert_eq!(v["detail"]["integrity_status"], "crc32_verified_read_only");
    assert_eq!(v["detail"]["container"]["container_kind"], "upd_body");
    assert_eq!(v["detail"]["container"]["model_id"], "GM5");
    assert_eq!(v["detail"]["container"]["version_display"], "1.10");
    assert_eq!(v["detail"]["container"]["enc_mode_raw"], 3);
    assert_eq!(v["detail"]["container"]["hash_mode_raw"], 3);
    assert_eq!(v["detail"]["container"]["section_count"], 2);
    assert_eq!(v["detail"]["container"]["outer_crc32_verified"], true);
    assert_eq!(
        v["detail"]["container"]["signature_status"],
        "ecdsa_p256_present_unverified"
    );
    assert_eq!(v["safety"]["support_tier"], "container_inspect_read_only");
    assert_eq!(v["safety"]["flash_write_allowed"], false);
    assert_eq!(v["safety"]["trial_staging_allowed"], false);

    // Mismatched --target, tampered CRC-32, truncated header, and stage-trial all fail closed.
    let mismatch = gr_bin()
        .arg("inspect")
        .arg(&upd_path)
        .args(["--target", "panasonic-gm1"])
        .output()
        .unwrap();
    assert!(!mismatch.status.success());
    assert!(String::from_utf8_lossy(&mismatch.stderr).contains("[E_TARGET_MISMATCH]"));

    let mut bad_upd = upd.clone();
    bad_upd[0x610] ^= 0x01;
    let bad_upd_path = tmp.path().join("GM5_bad.bin");
    fs::write(&bad_upd_path, &bad_upd).unwrap();
    let bad_out = gr_bin().arg("inspect").arg(&bad_upd_path).output().unwrap();
    assert!(!bad_out.status.success());
    assert!(String::from_utf8_lossy(&bad_out.stderr).contains("[E_PART_SUM32_MISMATCH]"));

    let trunc_upd_path = tmp.path().join("GM5_trunc.bin");
    fs::write(&trunc_upd_path, &upd[..128]).unwrap();
    let trunc_out = gr_bin()
        .arg("inspect")
        .arg(&trunc_upd_path)
        .output()
        .unwrap();
    assert!(!trunc_out.status.success());
    assert!(String::from_utf8_lossy(&trunc_out.stderr).contains("[E_FW_TRUNCATED]"));

    let stage_upd = gr_bin()
        .arg("stage-trial")
        .arg(&upd_path)
        .arg("--sd")
        .arg(&sd)
        .output()
        .unwrap();
    assert!(!stage_upd.status.success());
    assert!(String::from_utf8_lossy(&stage_upd.stderr).contains("[E_TARGET_UNSUPPORTED]"));
    assert_eq!(fs::read_dir(&sd).unwrap().count(), 0);

    // Valid PL ES102012.lin (H-FS12032 12-32mm v1.20) inside ZIP and raw.
    let pl = synthetic_panasonic_pl_12_32();
    let pl_zip = write_store_zip(&[("ES102012.lin", &pl)]).unwrap();
    let pl_zip_path = tmp.path().join("FS12032V12.zip");
    fs::write(&pl_zip_path, &pl_zip).unwrap();
    let pl_out = gr_bin()
        .arg("inspect")
        .arg(&pl_zip_path)
        .arg("--json")
        .output()
        .unwrap();
    assert!(
        pl_out.status.success(),
        "{}",
        String::from_utf8_lossy(&pl_out.stderr)
    );
    let pv: serde_json::Value = serde_json::from_slice(&pl_out.stdout).unwrap();
    assert_eq!(pv["target_slug"], "panasonic-h-fs12032");
    assert_eq!(pv["status"], "read_only_container_checksum_verified");
    assert_eq!(
        pv["detail"]["integrity_status"],
        "word_sum_verified_read_only"
    );
    assert_eq!(pv["detail"]["container"]["container_kind"], "pl_lens");
    assert_eq!(pv["detail"]["container"]["device_id_hex"], "0x1020");
    assert_eq!(pv["detail"]["container"]["load_address_hex"], "0x00010000");
    assert_eq!(pv["detail"]["container"]["payload_size_bytes"], 64);
    assert_eq!(pv["detail"]["container"]["version_display"], "1.20");
    assert_eq!(pv["detail"]["container"]["sum_all_u32_le_zero"], true);
    assert_eq!(
        pv["detail"]["container"]["signature_status"],
        "unsigned_plaintext"
    );

    // Tampered word-sum, truncated trailer, and stage-trial on .lin fail closed.
    let mut bad_pl = pl.clone();
    bad_pl[0x24] ^= 0x04;
    let bad_pl_path = tmp.path().join("ES102012.lin");
    fs::write(&bad_pl_path, &bad_pl).unwrap();
    let bad_pl_out = gr_bin().arg("inspect").arg(&bad_pl_path).output().unwrap();
    assert!(!bad_pl_out.status.success());
    assert!(String::from_utf8_lossy(&bad_pl_out.stderr).contains("[E_PART_SUM32_MISMATCH]"));

    let trunc_pl_path = tmp.path().join("ES102012_short.lin");
    fs::write(&trunc_pl_path, &pl[..pl.len() - 8]).unwrap();
    let trunc_pl_out = gr_bin()
        .arg("inspect")
        .arg(&trunc_pl_path)
        .output()
        .unwrap();
    assert!(!trunc_pl_out.status.success());
    assert!(String::from_utf8_lossy(&trunc_pl_out.stderr).contains("[E_FW_TRUNCATED]"));

    let stage_pl = gr_bin()
        .arg("stage-trial")
        .arg(&pl_zip_path)
        .arg("--sd")
        .arg(&sd)
        .output()
        .unwrap();
    assert!(!stage_pl.status.success());
    assert!(String::from_utf8_lossy(&stage_pl.stderr).contains("[E_TARGET_UNSUPPORTED]"));
    assert_eq!(fs::read_dir(&sd).unwrap().count(), 0);
}
