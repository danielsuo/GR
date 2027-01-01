//! Offline and env-gated real-firmware tests for the unified 4-pillar Ricoh
//! GR IV `v1.21-gr4.1` release assembler (`gr_fw::targets::ricoh_gr4_cfw::release_v1`).

#![forbid(unsafe_code)]

use gr_fw::targets::ricoh_gr::FLASH_INSTALL_ENABLED;
use gr_fw::targets::ricoh_gr4_cfw::release_v1::{
    build_release_v1, build_stock_backup_zip, collect_release_v1_hunks, decode_afpack_checked,
    diff_against_stock, encode_afpack, inspect_firmware, pinned_patch_bundle, release_metadata,
    render_enable_cfg_and_readme, restore_stock_to_dir, verify_af_weights_q7, verify_patch_bundle,
    verify_patched_release, verify_stock_restore_input, AfReleaseBundle, FirmwareKind,
    AFPACK_REPO_REL_PATH, AF_RO_EXT_LEN, AF_RO_EXT_TAIL_MAGIC, AF_WEIGHTS_REPO_REL_PATH,
    EXPECTED_RELEASE_V1_CAVE_COUNT, EXPECTED_RELEASE_V1_HUNK_COUNT, INITFS_COMPOSITION_ORDER,
    PINNED_AFPACK_LEN, PINNED_AFPACK_SHA256, PINNED_AF_CAMD_LEN, PINNED_AF_CAMD_SHA256,
    PINNED_AF_CAVE_A_LEN, PINNED_AF_CAVE_A_SHA256, PINNED_AF_CAVE_B_LEN, PINNED_AF_CAVE_B_SHA256,
    PINNED_AF_RO_EXT_SHA256, PINNED_AF_WEIGHTS_LEN, PINNED_AF_WEIGHTS_SHA256,
    PINNED_RELEASE_V1_PATCHED_LEN, PINNED_RELEASE_V1_PATCHED_SHA256,
    PINNED_RELEASE_V1_UNPACKED_LEN, PINNED_RELEASE_V1_UNPACKED_SHA256, RELEASE_CHANGELOG_MD,
    RELEASE_CHANGELOG_SUMMARY, RELEASE_VERSION,
};
use gr_fw::targets::ricoh_gr4_cfw::{
    parse_enable_cfg_strict, EnableConfig, InitfsOverlay, PatchPillar, PatchSet,
    CFW_FLASH_STAGE_ENABLED, STOCK_V121_PACKED_LEN, STOCK_V121_PACKED_SHA256,
};
use gr_fw_hooks::targets::ricoh_gr4_cfw_wifi::GR4_WIFI_FENCED_FIRMWARE_FILES;
use std::fs;
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn load_pinned_af_bundle() -> AfReleaseBundle {
    let root = repo_root();
    let afpack = fs::read(root.join(AFPACK_REPO_REL_PATH)).expect("read pinned .afpack");
    let weights = fs::read(root.join(AF_WEIGHTS_REPO_REL_PATH)).expect("read pinned .q7");
    AfReleaseBundle::from_afpack_and_weights(&afpack, &weights)
        .expect("decode pinned AfReleaseBundle")
}

#[test]
fn offline_release_v1_hunks_are_63_sorted_disjoint_and_flash_gates_closed() {
    const {
        assert!(!FLASH_INSTALL_ENABLED, "shared ricoh_gr must stay false");
        assert!(
            !CFW_FLASH_STAGE_ENABLED,
            "CFW_FLASH_STAGE_ENABLED stays false"
        );
    }
    assert_eq!(INITFS_COMPOSITION_ORDER, ["ui", "batt", "af", "wifi"]);

    let (hunks, manifests) = collect_release_v1_hunks();
    assert_eq!(hunks.len(), EXPECTED_RELEASE_V1_HUNK_COUNT);
    assert_eq!(manifests.len(), EXPECTED_RELEASE_V1_HUNK_COUNT);

    let (mut core, mut af, mut ui, mut batt, mut wifi) = (0, 0, 0, 0, 0);
    let mut prev_end = 0u32;
    for (h, m) in hunks.iter().zip(&manifests) {
        assert_eq!(h.va, m.va);
        assert_eq!(h.va % 4, 0, "hunk {} unaligned", h.name);
        assert_eq!(h.expected_stock.len(), 4);
        assert_eq!(h.replacement.len(), 4);
        assert!(
            h.va >= prev_end,
            "hunk {} @ {:#x} overlaps prev_end {:#x}",
            h.name,
            h.va,
            prev_end
        );
        prev_end = h.va + 4;
        assert_eq!(m.expected_stock_sha256.len(), 64);
        assert_eq!(m.replacement_hex.len(), 8);
        match h.pillar {
            PatchPillar::Core => core += 1,
            PatchPillar::Autofocus => af += 1,
            PatchPillar::InstantUi => ui += 1,
            PatchPillar::Battery => batt += 1,
            PatchPillar::Wifi => wifi += 1,
        }
    }
    assert_eq!((core, af, ui, batt, wifi), (2, 23, 22, 11, 4));
    assert_eq!(EXPECTED_RELEASE_V1_CAVE_COUNT, 8);

    // Every one of the 25 lib/firmware/* files is fenced against ReplaceFile & AddFile.
    assert_eq!(GR4_WIFI_FENCED_FIRMWARE_FILES.len(), 25);
    for &(path, sha) in &GR4_WIFI_FENCED_FIRMWARE_FILES {
        assert!(path.starts_with("lib/firmware/"), "{path}");
        assert_eq!(sha.len(), 64, "{path}");
        let ps = PatchSet {
            label: "fence-probe".to_owned(),
            rtos_hunks: Vec::new(),
            rtos_caves: Vec::new(),
            initfs_overlays: vec![InitfsOverlay::ReplaceFile {
                path: path.to_owned(),
                content: b"x".to_vec(),
                mode: None,
            }],
        };
        assert!(ps.validate().is_err(), "must reject {path}");
    }
    // Adding a brand-new file under lib/firmware/ is also rejected.
    let ps_new = PatchSet {
        label: "fence-probe-new".to_owned(),
        rtos_hunks: Vec::new(),
        rtos_caves: Vec::new(),
        initfs_overlays: vec![InitfsOverlay::AddFile {
            path: "lib/firmware/nxp/evil.bin".to_owned(),
            content: b"x".to_vec(),
            mode: 0o644,
            create_parent_dirs: true,
        }],
    };
    assert!(ps_new.validate().is_err());
}

#[test]
fn offline_pinned_afpack_weights_patch_bundle_and_changelogs_consistent() {
    let root = repo_root();
    let afpack_raw = fs::read(root.join(AFPACK_REPO_REL_PATH)).expect("read .afpack");
    assert_eq!(afpack_raw.len(), PINNED_AFPACK_LEN);
    assert!(afpack_raw.len() <= 1024 * 1024);

    let dec = decode_afpack_checked(&afpack_raw).expect("decode afpack");
    assert_eq!(dec.cave_b.len(), PINNED_AF_CAVE_B_LEN);
    assert_eq!(dec.cave_a.len(), PINNED_AF_CAVE_A_LEN);
    assert_eq!(dec.af_ro_ext.len(), AF_RO_EXT_LEN);
    assert_eq!(dec.af_camd.len(), PINNED_AF_CAMD_LEN);
    let tail_magic = u32::from_le_bytes(
        dec.af_ro_ext[AF_RO_EXT_LEN - 8..AF_RO_EXT_LEN - 4]
            .try_into()
            .expect("4B"),
    );
    assert_eq!(tail_magic, AF_RO_EXT_TAIL_MAGIC);
    assert_eq!(
        PINNED_AFPACK_SHA256.len()
            + PINNED_AF_CAVE_B_SHA256.len()
            + PINNED_AF_CAVE_A_SHA256.len()
            + PINNED_AF_RO_EXT_SHA256.len()
            + PINNED_AF_CAMD_SHA256.len(),
        5 * 64
    );

    // Rust encode_afpack -> decode_afpack_checked round-trip + tamper rejection.
    let reencoded =
        encode_afpack(&dec.cave_b, &dec.cave_a, &dec.af_ro_ext, &dec.af_camd).expect("reencode");
    let dec2 = decode_afpack_checked(&reencoded).expect("decode reencoded");
    assert_eq!(dec2.cave_b, dec.cave_b);
    assert_eq!(dec2.cave_a, dec.cave_a);
    assert_eq!(dec2.af_ro_ext, dec.af_ro_ext);
    assert_eq!(dec2.af_camd, dec.af_camd);

    let mut flipped = afpack_raw.clone();
    let last = flipped.len() - 1;
    flipped[last] ^= 0x01;
    assert!(decode_afpack_checked(&flipped).is_err());

    let weights_raw = fs::read(root.join(AF_WEIGHTS_REPO_REL_PATH)).expect("read .q7");
    assert_eq!(weights_raw.len(), PINNED_AF_WEIGHTS_LEN);
    assert_eq!(
        verify_af_weights_q7(&weights_raw).expect("verify q7"),
        PINNED_AF_WEIGHTS_SHA256
    );
    let mut bad_w = weights_raw.clone();
    bad_w[10] ^= 0x80;
    assert!(verify_af_weights_q7(&bad_w).is_err());

    let _bundle_af = load_pinned_af_bundle();

    // Pinned patch bundle matches constants and passes strict offline verification.
    let pb = pinned_patch_bundle().expect("pinned patch bundle");
    verify_patch_bundle(&pb).expect("verify pinned patch bundle");
    assert_eq!(pb.release_version, RELEASE_VERSION);
    assert!(pb.zero_proprietary_bytes);
    assert_eq!(pb.stock_packed_len, STOCK_V121_PACKED_LEN);
    assert_eq!(pb.stock_packed_sha256, STOCK_V121_PACKED_SHA256);
    assert_eq!(pb.patched_packed_len, PINNED_RELEASE_V1_PATCHED_LEN);
    assert_eq!(pb.patched_packed_sha256, PINNED_RELEASE_V1_PATCHED_SHA256);
    assert_eq!(pb.patched_unpacked_len, PINNED_RELEASE_V1_UNPACKED_LEN);
    assert_eq!(
        pb.patched_unpacked_sha256,
        PINNED_RELEASE_V1_UNPACKED_SHA256
    );
    assert_eq!(pb.rtos_hunks.len(), 62);
    assert_eq!(pb.rtos_caves.len(), 8);
    assert_eq!(pb.fenced_firmware_files.len(), 25);
    assert!(pb.audit.all_passed);

    // Changelogs & README carry exact stamped hashes and zero placeholders.
    let top_cl = fs::read_to_string(root.join("CHANGELOG.md")).expect("CHANGELOG.md");
    let xhalf_cl =
        fs::read_to_string(root.join("changelogs/fujifilm-x-half.md")).expect("x-half changelog");
    for (name, doc) in [
        ("CHANGELOG.md", top_cl.as_str()),
        ("changelogs/ricoh-gr-iv.md", RELEASE_CHANGELOG_MD),
        ("changelogs/fujifilm-x-half.md", xhalf_cl.as_str()),
    ] {
        assert!(!doc.contains("PENDING_AF_STAMP"), "{name} has placeholder");
    }
    assert!(top_cl.contains(PINNED_RELEASE_V1_PATCHED_SHA256));
    assert!(RELEASE_CHANGELOG_MD.contains(PINNED_RELEASE_V1_PATCHED_SHA256));
    assert!(RELEASE_CHANGELOG_MD.contains(PINNED_RELEASE_V1_UNPACKED_SHA256));
    assert!(RELEASE_CHANGELOG_MD.contains(STOCK_V121_PACKED_SHA256));
    assert!(RELEASE_CHANGELOG_SUMMARY.contains(RELEASE_VERSION));

    let meta = release_metadata();
    assert_eq!(meta.patched_packed_sha256, PINNED_RELEASE_V1_PATCHED_SHA256);
    assert_eq!(meta.patched_packed_len, PINNED_RELEASE_V1_PATCHED_LEN);

    let cfg = EnableConfig {
        enable: false,
        af: true,
        instant_ui: true,
        battery: true,
        wifi: true,
    };
    let (cfg_txt, readme) = render_enable_cfg_and_readme(&cfg).expect("render");
    assert_eq!(
        parse_enable_cfg_strict(cfg_txt.as_bytes()).expect("parse"),
        cfg
    );
    assert!(readme.contains(RELEASE_VERSION));
    assert!(readme.contains(PINNED_RELEASE_V1_PATCHED_SHA256));
    assert!(readme.contains(STOCK_V121_PACKED_SHA256));
}

#[test]
fn real_v121_unified_release_build_verify_diff_backup_and_restore() {
    let fw_path = match std::env::var("GR_FW_DIR").or_else(|_| std::env::var("GR_FW_ROOT")) {
        Ok(d) => {
            let p = PathBuf::from(d);
            if p.join("gr4/fwdc248b.bin").is_file() {
                p.join("gr4/fwdc248b.bin")
            } else if p.join("fwdc248b.bin").is_file() {
                p.join("fwdc248b.bin")
            } else if std::env::var("GR_REQUIRE_REAL_FW").as_deref() == Ok("1") {
                panic!("GR_REQUIRE_REAL_FW=1 but fwdc248b.bin missing under {p:?}");
            } else {
                return;
            }
        }
        Err(_) => {
            if std::env::var("GR_REQUIRE_REAL_FW").as_deref() == Ok("1") {
                panic!("GR_REQUIRE_REAL_FW=1 but GR_FW_DIR/GR_FW_ROOT unset");
            }
            return;
        }
    };

    let stock_bytes = fs::read(&fw_path).expect("read fwdc248b.bin");
    let insp = inspect_firmware(&stock_bytes);
    assert_eq!(insp.kind, FirmwareKind::StockV121Bin);
    assert!(insp.accepted_as_stock);

    // 1-bit flip rejected cleanly.
    let mut bad_stock = stock_bytes.clone();
    bad_stock[0x100] ^= 1;
    assert!(!inspect_firmware(&bad_stock).accepted_as_stock);

    // Mandatory stock backup ZIP round-trip + restore_stock_to_dir.
    let backup = build_stock_backup_zip(&stock_bytes).expect("backup zip");
    let b_insp = inspect_firmware(&backup.bytes);
    assert!(b_insp.accepted_as_stock);
    let restored_bytes = verify_stock_restore_input(&backup.bytes).expect("verify backup");
    assert_eq!(restored_bytes, stock_bytes);

    let sd = std::env::temp_dir().join(format!("gr4_rel_v1_sd_{}", std::process::id()));
    let _ = fs::remove_dir_all(&sd);
    fs::create_dir_all(sd.join("DCIM/100RICOH")).expect("dcim");
    fs::create_dir_all(sd.join("GR")).expect("gr");
    fs::write(sd.join("DCIM/100RICOH/R0000001.JPG"), b"keep-me").expect("jpg");
    fs::write(sd.join("GR/ENABLE.CFG"), b"enable=1\n").expect("cfg");
    let rr = restore_stock_to_dir(&backup.bytes, &sd, true).expect("restore");
    assert!(rr.removed_enable_cfg);
    assert!(!sd.join("GR/ENABLE.CFG").exists());
    assert_eq!(
        fs::read(sd.join("DCIM/100RICOH/R0000001.JPG")).expect("jpg"),
        b"keep-me"
    );
    assert_eq!(fs::read(sd.join("fwdc248b.bin")).expect("fw"), stock_bytes);
    let _ = fs::remove_dir_all(&sd);

    // Build v1.21-gr4.1 twice with different ENABLE.CFG toggles -> identical firmware SHA-256!
    let af = load_pinned_af_bundle();
    let cfg_all = EnableConfig {
        enable: true,
        af: true,
        instant_ui: true,
        battery: true,
        wifi: true,
    };
    let cfg_dry = EnableConfig {
        enable: false,
        af: false,
        instant_ui: true,
        battery: false,
        wifi: true,
    };
    let out1 = build_release_v1(&stock_bytes, &af, &cfg_all).expect("build 1");
    let out2 = build_release_v1(&stock_bytes, &af, &cfg_dry).expect("build 2");
    assert_eq!(out1.packed, out2.packed);
    assert_ne!(out1.enable_cfg_text, out2.enable_cfg_text);
    assert_eq!(out1.packed.len(), PINNED_RELEASE_V1_PATCHED_LEN);
    assert_eq!(
        out1.receipt.patched_packed_sha256,
        PINNED_RELEASE_V1_PATCHED_SHA256
    );
    assert_eq!(
        out1.receipt.patched_unpacked_sha256,
        PINNED_RELEASE_V1_UNPACKED_SHA256
    );
    assert!(out1.receipt.matches_pinned_release_sha256);
    assert!(out1.receipt.changelog_summary.contains(RELEASE_VERSION));
    assert_eq!(out1.patch_bundle, pinned_patch_bundle().expect("pinned"));

    // Inspect recognizes patched v1.21-gr4.1 (and does NOT accept it as stock input).
    let p_insp = inspect_firmware(&out1.packed);
    assert_eq!(p_insp.kind, FirmwareKind::PatchedV121Gr41);
    assert!(!p_insp.accepted_as_stock);

    // verify_patched_release & diff_against_stock pass; 1-bit flip fails.
    let rep = verify_patched_release(&stock_bytes, &out1.packed, &af).expect("verify");
    assert!(rep.matches_pinned_release_sha256);
    assert!(rep.audit.all_passed);
    let diff = diff_against_stock(&stock_bytes, &out1.packed, &af).expect("diff");
    assert_eq!(diff.fenced_firmware_files_verified, 25);

    let mut tampered = out1.packed.clone();
    tampered[0x200] ^= 1;
    assert!(verify_patched_release(&stock_bytes, &tampered, &af).is_err());
}
