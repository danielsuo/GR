//! Behavioral tests for the multi-vendor camera & lens catalog, per-vendor
//! non-bypassable zero-flash `FlashSafetyPolicy`, isolated `targets::*`
//! read-only inspection dispatch, and fail-closed `UnsupportedForTarget`
//! capability gating.

use gr_fw::targets::fujifilm_x::FujifilmPackageKind;
use gr_fw::targets::panasonic_lumix::PanasonicPackageKind;
use gr_fw::{
    classify_updater_filename, compute_structural_summary, ensure_target_capability,
    gate_target_capability_for_input, inspect_firmware_bytes, parse_model_slug, release_for_model,
    resolve_camera_target, resolve_target_or_err, sha256_hex, stage_trial_pack_for_target,
    sum_u32_le, target_for_ricoh_model, validate_target_sd_staging_path, write_store_zip,
    CameraModel, CameraTargetId, CpuArch, DiagnosticErrorCode, FirmwareInputKind,
    FirmwareVerificationReport, InspectionStatus, InstallerError, OsKind, SafetyFenceSummary,
    SectionRegime, StageAConfig, StageARequest, SupportTier, TargetCapability, TargetKind,
    VendorId, VendorInspectionDetail, CAMERA_TARGETS, CONTAINER_FOOTER_LEN, CONTAINER_FW_TYPE,
    CONTAINER_HEADER_LEN, CONTAINER_MARKER, FUJIFILM_FLASH_SAFETY_POLICY, MAX_PACKED_LEN,
    MAX_RICOH_UNPACKED_LEN, MAX_UNPACKED_LEN, MIN_INSPECT_BYTES, MODEL_ID_GR4_MONOCHROME,
    PANASONIC_FLASH_SAFETY_POLICY, RICOH_FLASH_SAFETY_POLICY,
};

fn build_mixed_regime_payload(ascii_banner: &[u8]) -> Vec<u8> {
    // Window 0 (4096 B): structured region with ASCII banner + repeating pattern.
    let mut out = vec![0u8; 4096];
    let n = ascii_banner.len().min(128);
    out[..n].copy_from_slice(&ascii_banner[..n]);
    for (idx, b) in out[n..].iter_mut().enumerate() {
        *b = ((idx * 7) & 0x1f) as u8;
    }
    // Window 1..3 (8192 B): uniform 0..=255 high-entropy (8.0 bits/byte) payload.
    for i in 0..8192usize {
        out.push((i & 0xff) as u8);
    }
    // Window 3 (4096 B): 0xFF tail padding (0.0 bits/byte).
    out.extend(core::iter::repeat_n(0xffu8, 4096));
    out
}

fn build_synthetic_ricoh_container(
    model_name: &str,
    model_id: u16,
    exif_model_id: u32,
    version: [u8; 4],
) -> Vec<u8> {
    let mut unpacked = Vec::new();
    let payload = [0x33u8; 16];
    let mut hdr = [0u8; 16];
    hdr[..8].copy_from_slice(b"BOOTPARA");
    hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    unpacked.extend_from_slice(&hdr);
    unpacked.extend_from_slice(&payload);
    let s = sum_u32_le(&unpacked).expect("aligned");
    unpacked.extend_from_slice(&s.wrapping_neg().to_le_bytes());

    let mut lzss = Vec::new();
    let bhdr: u16 = 0x8000 | (unpacked.len() as u16);
    lzss.extend_from_slice(&bhdr.to_be_bytes());
    lzss.extend_from_slice(&unpacked);
    lzss.extend_from_slice(&0u16.to_be_bytes());

    let mut buf = vec![0u8; CONTAINER_HEADER_LEN];
    buf[..8].copy_from_slice(b"RICOH\0\0\0");
    let nb = model_name.as_bytes();
    buf[0x08..0x08 + nb.len()].copy_from_slice(nb);
    buf[0x30..0x34].copy_from_slice(&u32::from(model_id).to_le_bytes());
    buf[0x34..0x38].copy_from_slice(&exif_model_id.to_le_bytes());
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
    footer[0x00..0x02].copy_from_slice(&model_id.to_le_bytes());
    footer[0x02..0x04].copy_from_slice(&model_id.to_le_bytes());
    footer[0x04..0x08].copy_from_slice(&CONTAINER_MARKER.to_le_bytes());
    footer[0x08..0x0c].copy_from_slice(&CONTAINER_FW_TYPE.to_le_bytes());
    footer[0x0c..0x10].copy_from_slice(&(lzss.len() as u32).to_le_bytes());
    footer[0x10..0x14].copy_from_slice(&(unpacked.len() as u32).to_le_bytes());
    buf.extend_from_slice(&footer);
    let total = sum_u32_le(&buf).expect("aligned");
    let csum = total.wrapping_neg();
    let end = buf.len();
    buf[end - 4..end].copy_from_slice(&csum.to_le_bytes());
    buf
}

fn synthetic_pinned_gr4_report() -> FirmwareVerificationReport {
    let rel = release_for_model(CameraModel::Kb636);
    FirmwareVerificationReport {
        model: rel.model,
        slug: rel.slug.to_owned(),
        model_code: rel.model_code.to_owned(),
        display_name: rel.display_name.to_owned(),
        version: rel.version.to_owned(),
        version_tuple: rel.version_tuple,
        internal_version: rel.internal_version.to_owned(),
        build_timestamp: Some("2026-11-10".to_owned()),
        battery_model: rel.battery_model.to_owned(),
        card_kind: rel.card_kind.to_owned(),
        support_url: rel.support_url.to_owned(),
        applicable_models: rel.applicable_models.to_owned(),
        hdf_unified: rel.hdf_unified,
        hdf_note: rel.hdf_note.to_owned(),
        input_kind: FirmwareInputKind::PackedBin,
        has_packed_container: true,
        zip_sha256: None,
        zip_entry_name: None,
        packed_filename: rel.packed_filename.to_owned(),
        packed_len: rel.packed_len,
        packed_sha256: rel.packed_sha256.to_owned(),
        packed_sum32_verified: true,
        unpacked_len: rel.unpacked_len,
        unpacked_sha256: rel.unpacked_sha256.to_owned(),
        unpacked_trailing_checksum_hex: "0x12345678".to_owned(),
        unpacked_sum32_verified: true,
        lzss_blocks: Some(1),
        variants: Vec::new(),
        partitions: Vec::new(),
        fence: SafetyFenceSummary {
            forbidden_policy_tags: vec!["BOOTPARA".to_owned()],
            present_fenced_tags: vec!["BOOTPARA".to_owned()],
            absent_fenced_tags: Vec::new(),
            all_present_verified: true,
        },
    }
}

#[test]
fn target_catalog_covers_all_vendors_bodies_lenses_aliases_and_invariants() {
    assert_eq!(CAMERA_TARGETS.len(), 10);
    assert_eq!(VendorId::ALL.len(), 3);
    assert_eq!(TargetKind::ALL.len(), 3);
    assert_eq!(CpuArch::ALL.len(), 7);
    assert_eq!(OsKind::ALL.len(), 3);
    assert_eq!(SupportTier::ALL.len(), 3);
    assert_eq!(TargetCapability::ALL.len(), 8);

    let expected = [
        (
            "ricoh-gr3",
            VendorId::Ricoh,
            TargetKind::FixedLensBody,
            SupportTier::ContainerVerifyAndRamTrial,
        ),
        (
            "ricoh-gr3x",
            VendorId::Ricoh,
            TargetKind::FixedLensBody,
            SupportTier::ContainerVerifyAndRamTrial,
        ),
        (
            "ricoh-gr4",
            VendorId::Ricoh,
            TargetKind::FixedLensBody,
            SupportTier::ContainerVerifyAndRamTrial,
        ),
        (
            "panasonic-gm1",
            VendorId::Panasonic,
            TargetKind::InterchangeableBody,
            SupportTier::ContainerInspectReadOnly,
        ),
        (
            "panasonic-gm5",
            VendorId::Panasonic,
            TargetKind::InterchangeableBody,
            SupportTier::ContainerInspectReadOnly,
        ),
        (
            "panasonic-h-fs12032",
            VendorId::Panasonic,
            TargetKind::InterchangeableLens,
            SupportTier::ContainerInspectReadOnly,
        ),
        (
            "fujifilm-x100vi",
            VendorId::Fujifilm,
            TargetKind::FixedLensBody,
            SupportTier::TetherAndSimOnly,
        ),
        (
            "fujifilm-xt30iii",
            VendorId::Fujifilm,
            TargetKind::InterchangeableBody,
            SupportTier::TetherAndSimOnly,
        ),
        (
            "fujifilm-xf23f2",
            VendorId::Fujifilm,
            TargetKind::InterchangeableLens,
            SupportTier::TetherAndSimOnly,
        ),
        (
            "fujifilm-xc15-45",
            VendorId::Fujifilm,
            TargetKind::InterchangeableLens,
            SupportTier::TetherAndSimOnly,
        ),
    ];

    for (slug, vendor, kind, tier) in expected {
        let t = resolve_camera_target(slug).unwrap_or_else(|| panic!("missing {slug}"));
        assert_eq!(t.slug, slug);
        assert_eq!(t.vendor, vendor);
        assert_eq!(t.kind, kind);
        assert_eq!(t.support_tier, tier);
        assert!(!t.capabilities.flash_write);
        assert!(!t.safety_policy.flash_write_allowed);
        assert!(!t.safety_policy.persistent_nvram_write_allowed);
        assert!(t.safety_policy.power_cycle_restores_stock);
        assert!(t.safety_policy.invariants_hold());
        assert!(t.capabilities.invariants_hold(t.support_tier));
        // Flash writes must fail closed on EVERY target, including Ricoh.
        assert_eq!(
            ensure_target_capability(t, TargetCapability::FlashWrite),
            Err(InstallerError::UnsupportedForTarget {
                target: t.id,
                tier: t.support_tier,
                capability: TargetCapability::FlashWrite,
            })
        );
    }

    // Legacy short Ricoh aliases resolve to canonical vendor-prefixed targets.
    assert_eq!(
        resolve_camera_target("gr3").map(|t| t.id),
        Some(CameraTargetId::RicohGr3)
    );
    assert_eq!(
        resolve_camera_target("GR3X").map(|t| t.id),
        Some(CameraTargetId::RicohGr3x)
    );
    assert_eq!(
        resolve_camera_target("gr4").map(|t| t.id),
        Some(CameraTargetId::RicohGr4)
    );
    assert_eq!(parse_model_slug("ricoh-gr3"), Some(CameraModel::Kb588));
    assert_eq!(parse_model_slug("ricoh-gr3x"), Some(CameraModel::Kb609));
    assert_eq!(parse_model_slug("ricoh-gr4"), Some(CameraModel::Kb636));
    assert_eq!(parse_model_slug("panasonic-gm1"), None);
    assert_eq!(target_for_ricoh_model(CameraModel::Kb636).slug, "ricoh-gr4");

    // Convenience aliases across Panasonic & Fujifilm.
    assert_eq!(
        resolve_camera_target("DMC-GM1").map(|t| t.id),
        Some(CameraTargetId::PanasonicGm1)
    );
    assert_eq!(
        resolve_camera_target("gm5").map(|t| t.id),
        Some(CameraTargetId::PanasonicGm5)
    );
    assert_eq!(
        resolve_camera_target("H-FS12032").map(|t| t.id),
        Some(CameraTargetId::PanasonicHFs12032)
    );
    assert_eq!(
        resolve_camera_target("fuji_x100vi").map(|t| t.id),
        Some(CameraTargetId::FujifilmX100vi)
    );
    assert_eq!(
        resolve_camera_target("x-t30-iii").map(|t| t.id),
        Some(CameraTargetId::FujifilmXt30iii)
    );
    assert_eq!(
        resolve_camera_target("xf23f2").map(|t| t.id),
        Some(CameraTargetId::FujifilmXf23f2)
    );
    assert_eq!(
        resolve_camera_target("xc15-45").map(|t| t.id),
        Some(CameraTargetId::FujifilmXc1545)
    );

    // Verify verified Panasonic CPU architectures, HIL/simulation capability flags,
    // and cross-crate `af_profile_id` resolution against `gr_af_core::profiles`.
    let gm1_t = resolve_camera_target("panasonic-gm1").expect("panasonic-gm1");
    assert_eq!(gm1_t.cpu_arch, CpuArch::PanasonicAm34);
    assert!(gm1_t.capabilities.stock_tether_hil);
    assert!(gm1_t.capabilities.af_simulation);
    assert_eq!(gm1_t.af_profile_id, Some("panasonic_gm1_12_32"));

    let gm5_t = resolve_camera_target("panasonic-gm5").expect("panasonic-gm5");
    assert_eq!(gm5_t.cpu_arch, CpuArch::PanasonicAm34);
    assert!(gm5_t.capabilities.stock_tether_hil);
    assert!(gm5_t.capabilities.af_simulation);
    assert_eq!(gm5_t.af_profile_id, Some("panasonic_gm5_12_32"));

    let lens_t = resolve_camera_target("panasonic-h-fs12032").expect("panasonic-h-fs12032");
    assert_eq!(lens_t.cpu_arch, CpuArch::ArmCortexM3);
    assert!(!lens_t.capabilities.stock_tether_hil);
    assert!(lens_t.capabilities.af_simulation);
    assert_eq!(lens_t.af_profile_id, Some("panasonic_gm1_12_32"));

    // Verify Fujifilm X CPU architectures, OS topology, and container/signature metadata.
    let x100vi_t = resolve_camera_target("fujifilm-x100vi").expect("fujifilm-x100vi");
    assert_eq!(x100vi_t.cpu_arch, CpuArch::Armv8aCortexA53);
    assert_eq!(x100vi_t.os_kind, OsKind::HybridRtosLinux);
    assert_eq!(x100vi_t.support_tier, SupportTier::TetherAndSimOnly);
    assert!(x100vi_t.hardware_summary.contains("type=8"));
    assert!(x100vi_t.hardware_summary.contains("v1.31"));
    assert!(x100vi_t.hardware_summary.contains("unencrypted"));
    assert!(x100vi_t.hardware_summary.contains("ASN.1 DER"));

    let xt30iii_t = resolve_camera_target("fujifilm-xt30iii").expect("fujifilm-xt30iii");
    assert_eq!(xt30iii_t.cpu_arch, CpuArch::Armv8aCortexA53);
    assert_eq!(xt30iii_t.os_kind, OsKind::HybridRtosLinux);
    assert!(xt30iii_t.hardware_summary.contains("FWUP0037.DAT"));
    assert!(xt30iii_t.hardware_summary.contains("v1.10"));
    assert!(xt30iii_t.hardware_summary.contains("unencrypted"));

    let xf23_t = resolve_camera_target("fujifilm-xf23f2").expect("fujifilm-xf23f2");
    assert_eq!(xf23_t.cpu_arch, CpuArch::UnverifiedLensMcu);
    assert_eq!(xf23_t.os_kind, OsKind::BareMetalMcu);
    assert!(xf23_t.hardware_summary.contains("no public .DAT"));

    let xc15_t = resolve_camera_target("fujifilm-xc15-45").expect("fujifilm-xc15-45");
    assert_eq!(xc15_t.cpu_arch, CpuArch::ArmCortexM);
    assert_eq!(xc15_t.os_kind, OsKind::BareMetalMcu);
    assert!(xc15_t.hardware_summary.contains("LX226A"));
    assert!(xc15_t.hardware_summary.contains("v1.12"));
    assert!(xc15_t.hardware_summary.contains("XFUP0029"));

    for target in CAMERA_TARGETS {
        assert_eq!(
            target.af_profile_id.is_some(),
            target.capabilities.af_simulation,
            "{} af_profile_id / af_simulation mismatch",
            target.slug
        );
    }

    assert_eq!(VendorId::parse("ricoh"), Some(VendorId::Ricoh));
    assert_eq!(VendorId::parse("LUMIX"), Some(VendorId::Panasonic));
    assert_eq!(VendorId::parse("fuji"), Some(VendorId::Fujifilm));
    assert_eq!(VendorId::parse("unknown"), None);

    let err = resolve_target_or_err("leica-q3").expect_err("unknown target");
    assert_eq!(err.diagnostic_code(), DiagnosticErrorCode::ETargetUnknown);
}

#[test]
fn per_vendor_flash_safety_policies_block_devices_updaters_and_service_modes() {
    for vendor in VendorId::ALL {
        let p = vendor.flash_safety_policy();
        for bad_dev in [
            "/dev/mtd0",
            "/dev/mtdblock4",
            "/dev/nand0",
            "/dev/mmcblk0",
            "/dev/mmcblk0p1",
            "/dev/mmcblk0boot0",
            "/dev/ubi0_0",
            "/dev/spidev0.0",
            "/dev/block/mtdblock2",
            "/dev/block/mmcblk0p3",
            "/sys/class/mtd/mtd0",
            "/sys/block/mmcblk0",
            "/proc/mtd",
            "/tmp/../dev/mtd0ro",
            "../../../dev/mmcblk0",
            "\\dev\\nand0",
            "/usr/sbin/nandwrite",
            "bin/flashcp",
            "FLASH_ERASE",
            "fw_setenv",
            "mtd_debug",
            "/safe\0/dev/mtd0",
        ] {
            assert!(
                p.is_blocked_device_path(bad_dev),
                "{vendor} policy failed to block {bad_dev:?}"
            );
        }
        for safe_path in [
            "/dev/mmcblk1p1",
            "/dev/ttyGS0",
            "/tmp/server.sock",
            "/run/af-camd/state",
            "GR/manifest.json",
            "DCIM/100RICOH/R0000001.DNG",
        ] {
            assert!(
                !p.is_blocked_device_path(safe_path),
                "{vendor} policy falsely blocked {safe_path:?}"
            );
        }
    }

    // Case-insensitive updater filename globs across Ricoh, Panasonic, and Fujifilm.
    for name in [
        "fwdc239b.bin",
        "FWDC243B.BIN",
        "Fwdc248b.Bin",
        "/mnt/sd/FWDC999Z.BIN",
        "gr4_fw.bin",
        "FIRMWARE.BIN",
    ] {
        assert!(RICOH_FLASH_SAFETY_POLICY.matches_updater_filename(name));
        assert_eq!(classify_updater_filename(name), Some(VendorId::Ricoh));
    }
    assert!(!RICOH_FLASH_SAFETY_POLICY.matches_updater_filename("manifest.json"));
    assert!(!RICOH_FLASH_SAFETY_POLICY.matches_updater_filename("fwdc239b.bin.bak"));

    for name in [
        "GM1__V11.bin",
        "gm5__v11.BIN",
        "JV10111.Bin",
        "FS12032V11.lin",
        "H-FS12032.LIN",
        "/media/card/JS12032.lin",
    ] {
        assert!(PANASONIC_FLASH_SAFETY_POLICY.matches_updater_filename(name));
        assert_eq!(classify_updater_filename(name), Some(VendorId::Panasonic));
    }
    assert!(!PANASONIC_FLASH_SAFETY_POLICY.matches_updater_filename("P1000001.RW2"));

    for name in [
        "FPUPDATE.DAT",
        "fpupdate.dat",
        "FpUpdate.Dat",
        "XF000011.DAT",
        "xf23f2.dat",
        "GF000001.DAT",
        "gf55.dat",
        "XC1545.DAT",
        "FWUP0002.DAT",
    ] {
        assert!(FUJIFILM_FLASH_SAFETY_POLICY.matches_updater_filename(name));
        assert_eq!(classify_updater_filename(name), Some(VendorId::Fujifilm));
    }
    assert!(!FUJIFILM_FLASH_SAFETY_POLICY.matches_updater_filename("DSCF0001.RAF"));
    assert!(!FUJIFILM_FLASH_SAFETY_POLICY.matches_updater_filename("FPUPDATE.DAT.bak"));
    assert_eq!(
        classify_updater_filename("DCIM/100RICOH/R0000001.DNG"),
        None
    );

    // Service-mode and partition fence checks.
    assert!(RICOH_FLASH_SAFETY_POLICY.is_blocked_service_mode("UNADVERTISED_VENDOR_FACTORY_PTP"));
    assert!(RICOH_FLASH_SAFETY_POLICY.is_fenced_partition("bootpara"));
    assert!(RICOH_FLASH_SAFETY_POLICY.is_fenced_partition("FDRVPARA"));
    assert!(!RICOH_FLASH_SAFETY_POLICY.is_fenced_partition("INITFS"));
    assert!(PANASONIC_FLASH_SAFETY_POLICY.is_blocked_service_mode("rom_backup_service_mode"));
    assert!(PANASONIC_FLASH_SAFETY_POLICY.is_fenced_partition("ANY_SECTION"));
    assert!(FUJIFILM_FLASH_SAFETY_POLICY.is_blocked_service_mode("disp_back_firmware_update_mode"));
    assert!(FUJIFILM_FLASH_SAFETY_POLICY.is_fenced_partition("ANY_SECTION"));

    // SD staging path validator blocks root updaters, flash tools, and traversal.
    assert!(validate_target_sd_staging_path(CameraTargetId::RicohGr4, "GR/manifest.json").is_ok());
    assert!(
        validate_target_sd_staging_path(CameraTargetId::RicohGr4, "GR_BACKUP/fwdc248b.bin").is_ok()
    );
    assert_eq!(
        validate_target_sd_staging_path(CameraTargetId::RicohGr4, "FWDC248B.BIN")
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ESafetyPolicyBlocked
    );
    assert_eq!(
        validate_target_sd_staging_path(CameraTargetId::RicohGr4, "GR/nandwrite")
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ESafetyPolicyBlocked
    );
    assert_eq!(
        validate_target_sd_staging_path(CameraTargetId::PanasonicGm1, "BACKUP/GM1__V11.bin")
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ESafetyPolicyBlocked
    );
    assert_eq!(
        validate_target_sd_staging_path(CameraTargetId::PanasonicHFs12032, "FS12032.LIN")
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ESafetyPolicyBlocked
    );
    assert_eq!(
        validate_target_sd_staging_path(CameraTargetId::FujifilmX100vi, "sub/fpupdate.dat")
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ESafetyPolicyBlocked
    );
    assert_eq!(
        validate_target_sd_staging_path(CameraTargetId::RicohGr4, "../fwdc248b.bin")
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ESdPathInvalid
    );
}

#[test]
fn trial_staging_fails_closed_with_unsupported_for_target_on_non_trial_tiers() {
    let report = synthetic_pinned_gr4_report();
    let cfg = StageAConfig::default();
    let req = StageARequest {
        report: &report,
        backup: None,
        config: &cfg,
        include_stock_backup_on_sd: false,
        packed_bytes: None,
        created_at_utc: "2026-12-26T00:00:00Z",
    };

    // Succeeds for matching ContainerVerifyAndRamTrial Ricoh GR IV target.
    let pack = stage_trial_pack_for_target(CameraTargetId::RicohGr4, &req).expect("ricoh-gr4 ok");
    assert_eq!(pack.model, CameraModel::Kb636);

    // Rejects mismatched Ricoh target with ModelMismatch.
    let mm = stage_trial_pack_for_target(CameraTargetId::RicohGr3, &req).unwrap_err();
    assert_eq!(mm.diagnostic_code(), DiagnosticErrorCode::EFwModelMismatch);

    // Fails closed with UnsupportedForTarget across every Panasonic & Fujifilm target.
    let non_trial = [
        (
            CameraTargetId::PanasonicGm1,
            SupportTier::ContainerInspectReadOnly,
        ),
        (
            CameraTargetId::PanasonicGm5,
            SupportTier::ContainerInspectReadOnly,
        ),
        (
            CameraTargetId::PanasonicHFs12032,
            SupportTier::ContainerInspectReadOnly,
        ),
        (
            CameraTargetId::FujifilmX100vi,
            SupportTier::TetherAndSimOnly,
        ),
        (
            CameraTargetId::FujifilmXt30iii,
            SupportTier::TetherAndSimOnly,
        ),
        (
            CameraTargetId::FujifilmXf23f2,
            SupportTier::TetherAndSimOnly,
        ),
        (
            CameraTargetId::FujifilmXc1545,
            SupportTier::TetherAndSimOnly,
        ),
    ];

    for (target_id, expected_tier) in non_trial {
        let err = stage_trial_pack_for_target(target_id, &req).expect_err("must fail closed");
        assert_eq!(
            err,
            InstallerError::UnsupportedForTarget {
                target: target_id,
                tier: expected_tier,
                capability: TargetCapability::SdRamTrialPack,
            }
        );
        assert_eq!(
            err.diagnostic_code(),
            DiagnosticErrorCode::ETargetUnsupported
        );

        for gated_cap in [
            TargetCapability::ContainerVerify,
            TargetCapability::StockBackupArchive,
            TargetCapability::SdRamTrialPack,
            TargetCapability::InRamPatchDryRun,
            TargetCapability::FlashWrite,
        ] {
            assert_eq!(
                gate_target_capability_for_input(
                    Some(target_id.slug()),
                    None,
                    b"0123456789abcdef",
                    gated_cap
                ),
                Err(InstallerError::UnsupportedForTarget {
                    target: target_id,
                    tier: expected_tier,
                    capability: gated_cap,
                })
            );
        }
    }

    // Auto-detected Panasonic/Fujifilm filenames (and ZIPs) also fail closed on staging.
    let sample = [0xa5u8; 64];
    assert_eq!(
        gate_target_capability_for_input(
            None,
            Some("GM1__V11.bin"),
            &sample,
            TargetCapability::SdRamTrialPack
        ),
        Err(InstallerError::UnsupportedForTarget {
            target: CameraTargetId::PanasonicGm1,
            tier: SupportTier::ContainerInspectReadOnly,
            capability: TargetCapability::SdRamTrialPack,
        })
    );
    let lin_zip = write_store_zip(&[("FS12032V11.LIN", &sample)]).expect("zip");
    assert_eq!(
        gate_target_capability_for_input(
            None,
            Some("lens_update.zip"),
            &lin_zip,
            TargetCapability::SdRamTrialPack
        ),
        Err(InstallerError::UnsupportedForTarget {
            target: CameraTargetId::PanasonicHFs12032,
            tier: SupportTier::ContainerInspectReadOnly,
            capability: TargetCapability::SdRamTrialPack,
        })
    );
}

#[test]
fn inspect_firmware_bytes_handles_panasonic_fujifilm_ricoh_and_zip_read_only() {
    // 1. Panasonic GM1 body .bin (auto-detected & explicit) and GM5 .bin.
    let gm1_bytes = build_mixed_regime_payload(b"SYNTH_BODY_SAMPLE\0");
    let gm1 = inspect_firmware_bytes(None, Some("GM1__V11.BIN"), &gm1_bytes).expect("gm1 inspect");
    assert_eq!(gm1.vendor, VendorId::Panasonic);
    assert_eq!(gm1.target_id, Some(CameraTargetId::PanasonicGm1));
    assert_eq!(gm1.target_slug.as_deref(), Some("panasonic-gm1"));
    assert_eq!(gm1.target_kind, Some(TargetKind::InterchangeableBody));
    assert_eq!(gm1.status, InspectionStatus::ReadOnlyStructuralInspection);
    assert_eq!(gm1.structure.size_bytes, gm1_bytes.len());
    assert_eq!(gm1.structure.sha256, sha256_hex(&gm1_bytes));
    assert!(gm1.structure.aligned_4096);
    assert_eq!(gm1.structure.entropy.window_count, 4);
    assert_eq!(gm1.structure.entropy.high_entropy_windows, 2);
    assert_eq!(gm1.structure.entropy.low_entropy_windows, 1);
    assert_eq!(gm1.structure.sections.len(), 3);
    assert_eq!(gm1.structure.sections[0].regime, SectionRegime::Structured);
    assert_eq!(gm1.structure.sections[1].regime, SectionRegime::HighEntropy);
    assert_eq!(
        (gm1.structure.sections[1].mean_entropy_bits_per_byte - 8.0).abs(),
        0.0
    );
    assert_eq!(gm1.structure.sections[2].regime, SectionRegime::OnesPadding);
    assert_eq!(
        gm1.structure.header_ascii_preview[0].text,
        "SYNTH_BODY_SAMPLE"
    );
    assert_eq!(
        gm1.safety.support_tier,
        SupportTier::ContainerInspectReadOnly
    );
    assert!(!gm1.safety.flash_write_allowed);
    assert!(!gm1.safety.trial_staging_allowed);
    assert!(gm1.safety.updater_filename_blocked_from_sd_root);
    match &gm1.detail {
        VendorInspectionDetail::PanasonicLumix(p) => {
            assert_eq!(p.package_kind, PanasonicPackageKind::BodyFirmwareBin);
            assert_eq!(p.detected_extension, ".bin");
            assert!(!p.header_offsets_assumed);
        }
        other => panic!("unexpected detail: {other:?}"),
    }

    let gm5 =
        inspect_firmware_bytes(Some("panasonic-gm5"), Some("JV_BODY.bin"), &gm1_bytes).unwrap();
    assert_eq!(gm5.target_id, Some(CameraTargetId::PanasonicGm5));

    // 2. Panasonic H-FS12032 12-32mm .lin lens (raw and wrapped in .zip).
    let lens_bytes = build_mixed_regime_payload(b"SYNTH_LENS_12032\0");
    let lens_zip = write_store_zip(&[("FS12032V11.lin", &lens_bytes)]).expect("zip");
    let lens = inspect_firmware_bytes(None, Some("fs12032.zip"), &lens_zip).expect("lens inspect");
    assert_eq!(lens.vendor, VendorId::Panasonic);
    assert_eq!(lens.target_id, Some(CameraTargetId::PanasonicHFs12032));
    assert_eq!(lens.target_slug.as_deref(), Some("panasonic-h-fs12032"));
    assert_eq!(lens.target_kind, Some(TargetKind::InterchangeableLens));
    assert_eq!(
        lens.archive_sha256.as_deref(),
        Some(sha256_hex(&lens_zip).as_str())
    );
    assert_eq!(lens.archive_entry_name.as_deref(), Some("FS12032V11.lin"));
    assert_eq!(lens.structure.sha256, sha256_hex(&lens_bytes));
    assert!(!lens.safety.trial_staging_allowed);
    assert!(!lens.safety.flash_write_allowed);
    match &lens.detail {
        VendorInspectionDetail::PanasonicLumix(p) => {
            assert_eq!(p.package_kind, PanasonicPackageKind::LensFirmwareLin);
            assert_eq!(p.detected_extension, ".lin");
            assert!(!p.header_offsets_assumed);
        }
        other => panic!("unexpected detail: {other:?}"),
    }

    // 3. Fujifilm FPUPDATE.DAT, XF*.DAT, XC*.DAT, and GF*.DAT read-only inspection.
    let fuji_bytes = build_mixed_regime_payload(b"\x01\x02\x03\x04");
    let x100 = inspect_firmware_bytes(Some("fujifilm-x100vi"), Some("fpupdate.dat"), &fuji_bytes)
        .expect("x100vi inspect");
    assert_eq!(x100.vendor, VendorId::Fujifilm);
    assert_eq!(x100.target_id, Some(CameraTargetId::FujifilmX100vi));
    assert_eq!(x100.safety.support_tier, SupportTier::TetherAndSimOnly);
    assert!(!x100.safety.trial_staging_allowed);
    assert!(!x100.safety.flash_write_allowed);
    assert!(x100.safety.updater_filename_blocked_from_sd_root);

    let auto_fp = inspect_firmware_bytes(None, Some("FPUPDATE.DAT"), &fuji_bytes).unwrap();
    assert_eq!(auto_fp.vendor, VendorId::Fujifilm);
    assert_eq!(auto_fp.target_id, None);
    assert!(auto_fp.safety.updater_filename_blocked_from_sd_root);

    let xf =
        inspect_firmware_bytes(Some("fujifilm-xf23f2"), Some("XF000011.DAT"), &fuji_bytes).unwrap();
    assert_eq!(xf.target_id, Some(CameraTargetId::FujifilmXf23f2));
    match &xf.detail {
        VendorInspectionDetail::FujifilmX(f) => {
            assert_eq!(f.package_kind, FujifilmPackageKind::XfLensDat);
            assert!(!f.header_offsets_assumed);
        }
        other => panic!("unexpected detail: {other:?}"),
    }

    let xc = inspect_firmware_bytes(Some("fujifilm-xc15-45"), Some("XC000005.DAT"), &fuji_bytes)
        .unwrap();
    assert_eq!(xc.target_id, Some(CameraTargetId::FujifilmXc1545));

    let gf = inspect_firmware_bytes(None, Some("GF000001.DAT"), &fuji_bytes).unwrap();
    assert_eq!(gf.vendor, VendorId::Fujifilm);
    assert_eq!(gf.target_id, None);
    match &gf.detail {
        VendorInspectionDetail::FujifilmX(f) => {
            assert_eq!(f.package_kind, FujifilmPackageKind::GfLensDat);
            assert_eq!(f.mount, "Fujifilm G");
        }
        other => panic!("unexpected detail: {other:?}"),
    }

    // 4. Ricoh GR synthetic container (canonical + legacy short alias + sibling variant).
    let gr3_synth = build_synthetic_ricoh_container("GR III", 0x024c, 0x1320e, [2, 20, 0, 1]);
    let gr3_auto = inspect_firmware_bytes(None, Some("fwdc239b.bin"), &gr3_synth).unwrap();
    let gr3_legacy = inspect_firmware_bytes(Some("gr3"), Some("fwdc239b.bin"), &gr3_synth).unwrap();
    let gr3_canon =
        inspect_firmware_bytes(Some("ricoh-gr3"), Some("fwdc239b.bin"), &gr3_synth).unwrap();
    assert_eq!(gr3_auto, gr3_legacy);
    assert_eq!(gr3_legacy, gr3_canon);
    assert_eq!(gr3_canon.vendor, VendorId::Ricoh);
    assert_eq!(gr3_canon.target_id, Some(CameraTargetId::RicohGr3));
    assert_eq!(gr3_canon.target_slug.as_deref(), Some("ricoh-gr3"));
    assert_eq!(
        gr3_canon.status,
        InspectionStatus::UnverifiedContainerRecognized
    );
    assert_eq!(
        gr3_canon.safety.support_tier,
        SupportTier::ContainerVerifyAndRamTrial
    );
    assert!(!gr3_canon.safety.flash_write_allowed);
    assert!(gr3_canon.safety.updater_filename_blocked_from_sd_root);

    let mono_synth = build_synthetic_ricoh_container(
        "GR IV Monochrome",
        MODEL_ID_GR4_MONOCHROME,
        0,
        [1, 11, 0, 1],
    );
    let mono = inspect_firmware_bytes(None, Some("fwdc255b.bin"), &mono_synth).unwrap();
    assert_eq!(mono.vendor, VendorId::Ricoh);
    assert_eq!(mono.target_id, None);
    assert!(!mono.safety.trial_staging_allowed);

    // JSON roundtrip proof.
    let encoded = serde_json::to_string(&gm1).expect("serialize");
    let decoded: gr_fw::MultiCameraInspection = serde_json::from_str(&encoded).expect("parse");
    assert_eq!(decoded, gm1);
}

#[test]
fn inspect_rejects_empty_truncated_oversized_traversal_and_mismatched_inputs() {
    // Empty and truncated inputs.
    assert_eq!(
        inspect_firmware_bytes(Some("panasonic-gm1"), Some("GM1.bin"), &[])
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwTruncated
    );
    assert_eq!(
        inspect_firmware_bytes(
            Some("fujifilm-x100vi"),
            Some("FPUPDATE.DAT"),
            &[0u8; MIN_INSPECT_BYTES - 1]
        )
        .unwrap_err()
        .diagnostic_code(),
        DiagnosticErrorCode::EFwTruncated
    );

    // Truncated Ricoh header.
    let mut trunc_ricoh = vec![0u8; 32];
    trunc_ricoh[..8].copy_from_slice(b"RICOH\0\0\0");
    assert_eq!(
        inspect_firmware_bytes(None, Some("fwdc239b.bin"), &trunc_ricoh)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwTruncated
    );

    // Oversized Panasonic (> 64 MiB), Ricoh (> 96 MiB), and global/Fujifilm (> 128 MiB) inputs.
    let over_packed = vec![0u8; MAX_PACKED_LEN + 1];
    assert_eq!(
        inspect_firmware_bytes(Some("panasonic-gm1"), Some("GM1.bin"), &over_packed)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwSizeMismatch
    );
    drop(over_packed);
    let over_ricoh = vec![0u8; MAX_RICOH_UNPACKED_LEN + 1];
    assert_eq!(
        inspect_firmware_bytes(Some("ricoh-gr4"), Some("gr4_full.bin"), &over_ricoh)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwSizeMismatch
    );
    drop(over_ricoh);
    let over_global = vec![0u8; MAX_UNPACKED_LEN + 1];
    assert_eq!(
        inspect_firmware_bytes(Some("fujifilm-x100vi"), Some("FPUPDATE.DAT"), &over_global)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwSizeMismatch
    );
    assert_eq!(
        gr_fw::targets::fujifilm_x::parse_fujifilm_dat_container(&over_global)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwSizeMismatch
    );
    drop(over_global);

    // Path-traversal, directory components, drive letters, and NUL bytes in filename hints.
    let ok_bytes = [0x42u8; 64];
    for bad_name in [
        "../GM1.bin",
        "..\\FPUPDATE.DAT",
        "/etc/passwd",
        "subdir/GM1.bin",
        "C:GM1.bin",
        "GM1\0.bin",
        "..",
        ".",
    ] {
        let err = inspect_firmware_bytes(Some("panasonic-gm1"), Some(bad_name), &ok_bytes)
            .expect_err(bad_name);
        assert_eq!(
            err.diagnostic_code(),
            DiagnosticErrorCode::ESdPathInvalid,
            "failed on {bad_name:?}: {err}"
        );
    }

    // Cross-kind and cross-vendor mismatches.
    assert_eq!(
        inspect_firmware_bytes(Some("panasonic-gm1"), Some("FS12032.lin"), &ok_bytes)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ETargetMismatch
    );
    assert_eq!(
        inspect_firmware_bytes(Some("panasonic-h-fs12032"), Some("GM1__V11.bin"), &ok_bytes)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ETargetMismatch
    );
    assert_eq!(
        inspect_firmware_bytes(Some("panasonic-gm1"), Some("FPUPDATE.DAT"), &ok_bytes)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ETargetMismatch
    );
    assert_eq!(
        inspect_firmware_bytes(Some("fujifilm-x100vi"), Some("XF000011.DAT"), &ok_bytes)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ETargetMismatch
    );
    assert_eq!(
        inspect_firmware_bytes(Some("fujifilm-xf23f2"), Some("FPUPDATE.DAT"), &ok_bytes)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ETargetMismatch
    );
    assert_eq!(
        inspect_firmware_bytes(Some("fujifilm-xf23f2"), Some("GF000001.DAT"), &ok_bytes)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ETargetMismatch
    );
    assert_eq!(
        inspect_firmware_bytes(Some("panasonic-gm1"), Some("fwdc239b.bin"), &ok_bytes)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ETargetMismatch
    );

    let ricoh = build_synthetic_ricoh_container("GR III", 0x024c, 0x1320e, [2, 20, 0, 1]);
    assert_eq!(
        inspect_firmware_bytes(Some("panasonic-gm1"), Some("GM1.bin"), &ricoh)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ETargetMismatch
    );
    assert_eq!(
        inspect_firmware_bytes(Some("fujifilm-xt30iii"), Some("FPUPDATE.DAT"), &ricoh)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ETargetMismatch
    );
    assert_eq!(
        inspect_firmware_bytes(Some("ricoh-gr4"), Some("fwdc239b.bin"), &ricoh)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwModelMismatch
    );

    // Entropy exactness for zero, two-symbol, and uniform buffers.
    let zeros = compute_structural_summary(&[0u8; 4096]);
    assert_eq!(zeros.entropy.overall_bits_per_byte, 0.0);
    assert_eq!(zeros.nonzero_ratio, 0.0);
    assert_eq!(zeros.sections[0].regime, SectionRegime::ZeroPadding);

    let alt: Vec<u8> = (0..4096).map(|i| (i & 1) as u8).collect();
    let alt_s = compute_structural_summary(&alt);
    assert_eq!(alt_s.entropy.overall_bits_per_byte, 1.0);
    assert_eq!(alt_s.distinct_byte_values, 2);
}
