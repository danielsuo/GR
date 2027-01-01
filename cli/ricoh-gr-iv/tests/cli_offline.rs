//! Offline integration tests for `ricoh-gr-iv` CLI (zero proprietary firmware
//! required).

#![forbid(unsafe_code)]

use std::fs;
use std::process::Command;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_ricoh-gr-iv"))
}

#[test]
fn inspect_list_supported_and_rejects_non_stock() {
    let out = bin()
        .args(["inspect", "--list-supported", "--json"])
        .output()
        .expect("run inspect --list-supported");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("json");
    assert_eq!(v["camera_slug"], "ricoh-gr-iv");
    assert_eq!(v["release_version"], "v1.21-gr4.2");
    assert_eq!(
        v["stock_packed_sha256"],
        "bf4d6c35f6da1c16ed5f2943af570eab8fef326f7501a2b3ce5413fa55ec5c99"
    );
    assert_eq!(v["expected_hunk_count"], 61);
    assert_eq!(v["expected_cave_count"], 8);
    assert_eq!(v["cfw_flash_stage_enabled"], false);
    let patched_sha = v["patched_packed_sha256"].as_str().expect("patched sha");
    assert_eq!(patched_sha.len(), 64, "must be stamped 64-hex SHA-256");
    assert!(patched_sha.bytes().all(|b| b.is_ascii_hexdigit()));

    let td = tempfile::tempdir().expect("tempdir");
    let bogus = td.path().join("bogus.bin");
    fs::write(&bogus, b"not a ricoh firmware").expect("write bogus");
    let rej = bin()
        .args(["inspect", "--json"])
        .arg(&bogus)
        .output()
        .expect("run inspect bogus");
    assert!(
        !rej.status.success(),
        "inspect must exit non-zero on rejected firmware"
    );
    let rv: serde_json::Value = serde_json::from_slice(&rej.stdout).expect("json");
    assert_eq!(rv["accepted_as_stock"], false);
    assert_eq!(rv["kind"], "rejected");
}

#[test]
fn changelog_and_export_verify_patch_bundle_offline() {
    let cl = bin()
        .args(["changelog", "--json"])
        .output()
        .expect("changelog --json");
    assert!(cl.status.success());
    let v: serde_json::Value = serde_json::from_slice(&cl.stdout).expect("json");
    let md = v["markdown"].as_str().expect("markdown");
    assert!(md.contains("v1.21-gr4.2"));
    assert!(md.contains("bf4d6c35f6da1c16ed5f2943af570eab8fef326f7501a2b3ce5413fa55ec5c99"));
    assert!(!md.contains("PENDING_AF_STAMP"));
    assert!(md.contains("11/13"));
    assert!(md.contains("0/25"));

    let sum = bin()
        .args(["changelog", "--summary"])
        .output()
        .expect("changelog --summary");
    assert!(sum.status.success());
    let sum_s = String::from_utf8(sum.stdout).expect("utf8");
    assert!(sum_s.contains("v1.21-gr4.2"));

    let td = tempfile::tempdir().expect("tempdir");
    let patch_path = td.path().join("ricoh-gr-iv-v1.21-gr4.2.patch.json");
    let exp = bin()
        .args(["export-patch", "--out"])
        .arg(&patch_path)
        .output()
        .expect("export-patch");
    assert!(
        exp.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&exp.stderr)
    );
    let raw = fs::read_to_string(&patch_path).expect("read patch.json");
    assert!(!raw.contains("PENDING_AF_STAMP"));
    assert!(!raw.contains("expected_stock_hex"));
    let pv: serde_json::Value = serde_json::from_str(&raw).expect("patch json");
    assert_eq!(pv["zero_proprietary_bytes"], true);
    assert_eq!(pv["rtos_hunks"].as_array().expect("hunks").len(), 61);
    assert_eq!(pv["rtos_caves"].as_array().expect("caves").len(), 8);
    assert_eq!(
        pv["fenced_firmware_files"].as_array().expect("fw").len(),
        25
    );

    let ver = bin()
        .args(["verify", "--patch-bundle"])
        .arg(&patch_path)
        .output()
        .expect("verify patch");
    assert!(
        ver.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&ver.stderr)
    );

    // Tampering with patched SHA-256 or a hunk must fail verification.
    let mut tampered = pv.clone();
    tampered["patched_packed_sha256"] = serde_json::Value::String("0".repeat(64));
    let bad_path = td.path().join("bad.patch.json");
    fs::write(&bad_path, serde_json::to_vec(&tampered).expect("ser")).expect("write bad");
    let bad_ver = bin()
        .args(["verify", "--patch-bundle"])
        .arg(&bad_path)
        .output()
        .expect("verify bad");
    assert!(!bad_ver.status.success(), "tampered bundle must fail");
}

#[test]
fn enable_cfg_all_16_subsets_stage_sd_and_restore_rejects_bad_stock() {
    let td = tempfile::tempdir().expect("tempdir");
    for mask in 0u8..16 {
        let af = (mask & 1) != 0;
        let ui = (mask & 2) != 0;
        let batt = (mask & 4) != 0;
        let wifi = (mask & 8) != 0;
        let dir = td.path().join(format!("m{mask:02}"));
        let out = bin()
            .args([
                "enable-cfg",
                "--enable",
                "true",
                "--af",
                if af { "true" } else { "false" },
                "--instant-ui",
                if ui { "true" } else { "false" },
                "--battery",
                if batt { "true" } else { "false" },
                "--wifi",
                if wifi { "true" } else { "false" },
                "--out-dir",
            ])
            .arg(&dir)
            .output()
            .expect("enable-cfg");
        assert!(
            out.status.success(),
            "mask={mask} stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let cfg_path = dir.join("ENABLE.CFG");
        let readme = fs::read_to_string(dir.join("README.txt")).expect("readme");
        assert!(readme.contains("v1.21-gr4.2"));
        assert!(readme.contains("bf4d6c35f6da1c16ed5f2943af570eab8fef326f7501a2b3ce5413fa55ec5c99"));

        let ver = bin()
            .args(["verify", "--enable-cfg"])
            .arg(&cfg_path)
            .output()
            .expect("verify cfg");
        assert!(
            ver.status.success(),
            "mask={mask} verify stderr={}",
            String::from_utf8_lossy(&ver.stderr)
        );
    }

    // Corrupt CRC must fail `verify --enable-cfg`.
    let bad_cfg = td.path().join("bad.cfg");
    let mut text = fs::read_to_string(td.path().join("m15/ENABLE.CFG")).expect("read");
    text = text.replace("wifi=1", "wifi=0");
    fs::write(&bad_cfg, text).expect("write bad cfg");
    let bad_ver = bin()
        .args(["verify", "--enable-cfg"])
        .arg(&bad_cfg)
        .output()
        .expect("verify bad cfg");
    assert!(!bad_ver.status.success(), "bad CRC must fail");

    // Stage-SD writes GR/ENABLE.CFG + GR/README.txt in dry-run mode while keeping DCIM/ intact.
    let sd = td.path().join("sd");
    let dcim = sd.join("DCIM/100RICOH");
    fs::create_dir_all(&dcim).expect("mkdir dcim");
    let photo = dcim.join("R0000001.DNG");
    fs::write(&photo, b"precious-photo-bytes").expect("write photo");

    let st = bin()
        .args(["stage-sd", "--dry-run-cfg", "--sd"])
        .arg(&sd)
        .output()
        .expect("stage-sd");
    assert!(
        st.status.success(),
        "stage-sd stderr: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    let staged_cfg = fs::read_to_string(sd.join("GR/ENABLE.CFG")).expect("staged cfg");
    assert!(staged_cfg.contains("enable=0\n"));
    assert!(sd.join("GR/README.txt").is_file());
    assert_eq!(fs::read(&photo).expect("photo"), b"precious-photo-bytes");

    // Direct `--firmware` staging is refused while CFW_FLASH_STAGE_ENABLED = false.
    let fake_fw = td.path().join("fwdc248b.bin");
    fs::write(&fake_fw, b"fake-fw").expect("write fake");
    let st_fw = bin()
        .args(["stage-sd", "--sd"])
        .arg(&sd)
        .arg("--firmware")
        .arg(&fake_fw)
        .output()
        .expect("stage-sd --firmware");
    assert!(!st_fw.status.success(), "--firmware must stay gated");
    assert!(!sd.join("fwdc248b.bin").exists());

    // restore-stock refuses unverified input and leaves GR/ENABLE.CFG + DCIM/ intact.
    let rs = bin()
        .args(["restore-stock", "--stock"])
        .arg(&fake_fw)
        .arg("--sd")
        .arg(&sd)
        .output()
        .expect("restore-stock fake");
    assert!(!rs.status.success(), "restore-stock must reject fake fw");
    assert!(!sd.join("fwdc248b.bin").exists());
    assert!(sd.join("GR/ENABLE.CFG").is_file());
    assert_eq!(fs::read(&photo).expect("photo"), b"precious-photo-bytes");
}

#[test]
fn f6_stage0_default_and_r6_same_dir_overlap_rejection() {
    let td = tempfile::tempdir().expect("tempdir");

    // F6: `enable-cfg` with NO `--enable` flag MUST default to Stage-0 (`enable=0`).
    let def_dir = td.path().join("default_cfg");
    let def_out = bin()
        .args(["enable-cfg", "--out-dir"])
        .arg(&def_dir)
        .output()
        .expect("default enable-cfg");
    assert!(
        def_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&def_out.stderr)
    );
    let def_text = fs::read_to_string(def_dir.join("ENABLE.CFG")).expect("read default ENABLE.CFG");
    assert!(
        def_text.contains("enable=0\n"),
        "F6: default ENABLE.CFG must emit enable=0, got:\n{def_text}"
    );
    let def_readme =
        fs::read_to_string(def_dir.join("README.txt")).expect("read default README.txt");
    assert!(
        def_readme.contains("STAGE-0 DISARMED DRY-RUN (enable=0"),
        "default README.txt must clearly state Stage-0 disarmed state, got:\n{def_readme}"
    );
    assert!(
        def_readme.contains("enable=1"),
        "default README.txt must explain how to arm with enable=1"
    );

    let armed_dir = td.path().join("armed_cfg");
    let armed_out = bin()
        .args(["enable-cfg", "--enable", "true", "--out-dir"])
        .arg(&armed_dir)
        .output()
        .expect("armed enable-cfg");
    assert!(armed_out.status.success());
    let armed_readme =
        fs::read_to_string(armed_dir.join("README.txt")).expect("read armed README.txt");
    assert!(
        armed_readme.contains("Mode: ARMED (enable=1)"),
        "armed README.txt must report ARMED mode, got:\n{armed_readme}"
    );
    let def_ver = bin()
        .args(["verify", "--enable-cfg"])
        .arg(def_dir.join("ENABLE.CFG"))
        .output()
        .expect("verify default cfg");
    assert!(def_ver.status.success());

    // R6: `build --stock /d/fwdc248b.bin --out-dir /d` MUST fail closed with
    // exit code 1 (not clap parse exit 2) and explicit overlap error before
    // touching the input file (even on non-stock input, path-safety check fires).
    let shared_dir = td.path().join("shared");
    fs::create_dir_all(&shared_dir).expect("mkdir shared");
    let inp = shared_dir.join("fwdc248b.bin");
    fs::write(&inp, b"sentinel-stock-bytes").expect("write inp");
    let ov = bin()
        .args(["build", "--stock"])
        .arg(&inp)
        .arg("--out-dir")
        .arg(&shared_dir)
        .output()
        .expect("build overlap");
    assert_eq!(
        ov.status.code(),
        Some(1),
        "R6: build must exit 1 on same-file overlap, stderr: {}",
        String::from_utf8_lossy(&ov.stderr)
    );
    let ov_err = String::from_utf8_lossy(&ov.stderr);
    assert!(
        ov_err.contains("refusing overlapping paths"),
        "R6: expected overlap error message, got: {ov_err}"
    );
    assert_eq!(
        fs::read(&inp).expect("read inp"),
        b"sentinel-stock-bytes",
        "R6: input file must remain untouched"
    );

    // R6 with --skip-backup: overlap protection remains 100% enforced.
    let ov_skip = bin()
        .args(["build", "--skip-backup", "--stock"])
        .arg(&inp)
        .arg("--out-dir")
        .arg(&shared_dir)
        .output()
        .expect("build --skip-backup overlap");
    assert_eq!(
        ov_skip.status.code(),
        Some(1),
        "R6: build --skip-backup must still exit 1 on overlap, stderr: {}",
        String::from_utf8_lossy(&ov_skip.stderr)
    );
    let ov_skip_err = String::from_utf8_lossy(&ov_skip.stderr);
    assert!(
        ov_skip_err.contains("refusing overlapping paths"),
        "R6: expected overlap error with --skip-backup, got: {ov_skip_err}"
    );
    assert_eq!(
        fs::read(&inp).expect("read inp"),
        b"sentinel-stock-bytes",
        "R6: input file must remain untouched under --skip-backup"
    );

    // R6: `restore-stock --stock /sd/fwdc248b.bin --sd /sd` MUST reject same-file overlap.
    let rs = bin()
        .args(["restore-stock", "--stock"])
        .arg(&inp)
        .arg("--sd")
        .arg(&shared_dir)
        .output()
        .expect("restore overlap");
    assert_eq!(
        rs.status.code(),
        Some(1),
        "R6: restore-stock must exit 1 on same-file overlap, stderr: {}",
        String::from_utf8_lossy(&rs.stderr)
    );
    let rs_err = String::from_utf8_lossy(&rs.stderr);
    assert!(
        rs_err.contains("refusing overlapping paths"),
        "R6: expected restore-stock overlap error, got: {rs_err}"
    );
    assert_eq!(fs::read(&inp).expect("read inp"), b"sentinel-stock-bytes");
}
