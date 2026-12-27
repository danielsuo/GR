//! Synthetic positive, negative, tamper, truncation, and fail-closed safety
//! tests for Panasonic Lumix read-only `UPD\0` + `panasonic\0` body `.bin` and
//! `PL` MFT lens `.lin` container inspection.
//!
//! Contains zero proprietary firmware bytes and zero decryption/signing keys.

use gr_fw::targets::panasonic_lumix::{
    infer_panasonic_target_from_filename, parse_pl_lens_container, parse_upd_body_container,
    PanasonicContainerReport, PanasonicEncryptionMode, PanasonicHashMode, PanasonicIntegrityStatus,
    PanasonicPackageKind, PanasonicSignatureStatus, PL_DEVICE_ID_H_FS12032, PL_DEVICE_ID_H_FS35100,
    PL_HEADER_LEN, PL_MAGIC, PL_MIN_LEN, PL_TRAILER_LEN, PL_TRAILER_MIRROR_LEN,
    UPD_INNER_DIRECTORY_OFFSET, UPD_INNER_MAGIC, UPD_INNER_MIRROR_OFFSET,
    UPD_INNER_SECTION_COUNT_OFFSET, UPD_INNER_SIG_OFFSET, UPD_MAX_SECTIONS, UPD_OUTER_HEADER_LEN,
    UPD_OUTER_MAGIC, UPD_SECTION_ENTRY_LEN,
};
use gr_fw::{
    gate_target_capability_for_input, inspect_firmware_bytes, sha256_hex, sum_u32_le,
    write_store_zip, CameraTargetId, DiagnosticErrorCode, InspectionStatus, InstallerError,
    MultiCameraInspection, SupportTier, TargetCapability, TargetKind, VendorId,
    VendorInspectionDetail,
};
use sha2::{Digest, Sha256};

struct SynthUpdSpec<'a> {
    model_id: &'a str,
    ver_bcd: u16,
    ts_bcd: u32,
    hash_mode: u32,
    enc_mode: u32,
    sections: &'a [(&'a str, usize, u32)],
    sig_nonzero: bool,
}

fn build_synth_upd(spec: &SynthUpdSpec<'_>) -> Vec<u8> {
    let dir_end = UPD_INNER_DIRECTORY_OFFSET + spec.sections.len() * UPD_SECTION_ENTRY_LEN;
    let payload_start = dir_end.max(0x400).div_ceil(16) * 16;
    let total_payload: usize = spec.sections.iter().map(|&(_, sz, _)| sz).sum();
    let body_len = payload_start + total_payload;
    let mut buf = vec![0u8; UPD_OUTER_HEADER_LEN + body_len];

    // Outer 0x200 header.
    buf[0x00..0x04].copy_from_slice(UPD_OUTER_MAGIC);
    buf[0x04..0x08].copy_from_slice(&(UPD_OUTER_HEADER_LEN as u32).to_le_bytes());
    buf[0x08..0x0C].copy_from_slice(&0x200u32.to_le_bytes());
    buf[0x0C..0x0C + spec.model_id.len()].copy_from_slice(spec.model_id.as_bytes());
    buf[0x1C..0x1E].copy_from_slice(&spec.ver_bcd.to_le_bytes());
    buf[0x1E..0x20].copy_from_slice(&spec.ver_bcd.to_le_bytes());
    buf[0x20..0x24].copy_from_slice(&4u32.to_le_bytes());
    buf[0x24..0x28].copy_from_slice(&spec.ts_bcd.to_le_bytes());
    buf[0x2C..0x30].copy_from_slice(&spec.hash_mode.to_le_bytes());
    buf[0x34..0x38].copy_from_slice(&spec.enc_mode.to_le_bytes());
    buf[0x38..0x3C].copy_from_slice(&(UPD_OUTER_HEADER_LEN as u32).to_le_bytes());
    buf[0x3C..0x40].copy_from_slice(&(body_len as u32).to_le_bytes());

    // Inner panasonic\0 auth header + synthetic non-key signature bytes.
    let mut outer_prefix = [0u8; 0x40];
    outer_prefix.copy_from_slice(&buf[..0x40]);
    let body = &mut buf[UPD_OUTER_HEADER_LEN..];
    body[..UPD_INNER_MAGIC.len()].copy_from_slice(UPD_INNER_MAGIC);
    if spec.sig_nonzero {
        for (i, b) in body[UPD_INNER_SIG_OFFSET..UPD_INNER_SIG_OFFSET + 64]
            .iter_mut()
            .enumerate()
        {
            *b = ((i as u8).wrapping_mul(7)).wrapping_add(1);
        }
    }
    // 72-byte signed inner UPD\0 mirror with CRC field zeroed.
    body[UPD_INNER_MIRROR_OFFSET..UPD_INNER_MIRROR_OFFSET + 0x40].copy_from_slice(&outer_prefix);
    body[UPD_INNER_SECTION_COUNT_OFFSET..UPD_INNER_SECTION_COUNT_OFFSET + 4]
        .copy_from_slice(&(spec.sections.len() as u32).to_le_bytes());

    let mut cursor = payload_start;
    for (idx, &(name, sz, flash_off)) in spec.sections.iter().enumerate() {
        let mut plain = vec![0u8; sz];
        for (j, b) in plain.iter_mut().enumerate() {
            *b = ((idx * 31 + j * 17) & 0xff) as u8;
        }
        let digest = Sha256::digest(&plain);
        body[cursor..cursor + sz].copy_from_slice(&plain);

        let eoff = UPD_INNER_DIRECTORY_OFFSET + idx * UPD_SECTION_ENTRY_LEN;
        let entry = &mut body[eoff..eoff + UPD_SECTION_ENTRY_LEN];
        entry[..name.len()].copy_from_slice(name.as_bytes());
        entry[0x0C..0x10].copy_from_slice(&(cursor as u32).to_le_bytes());
        entry[0x10..0x14].copy_from_slice(&(sz as u32).to_le_bytes());
        entry[0x14..0x18].copy_from_slice(&flash_off.to_le_bytes());
        entry[0x18..0x1C].copy_from_slice(&3u32.to_le_bytes());
        entry[0x1C..0x3C].copy_from_slice(&digest);
        entry[0x3C..0x4C].fill((idx as u8).wrapping_add(0x10));
        cursor += sz;
    }

    restamp_upd_crc(&mut buf);
    buf
}

fn restamp_upd_crc(buf: &mut [u8]) {
    let body_off = u32::from_le_bytes(buf[0x38..0x3C].try_into().unwrap()) as usize;
    let crc = crc32fast::hash(&buf[body_off..]);
    buf[0x40..0x44].copy_from_slice(&crc.to_le_bytes());
}

fn build_synth_pl(
    device_id_bcd: u16,
    load_addr: u32,
    ver_bcd: u16,
    payload_len: usize,
    with_sentinel: bool,
) -> Vec<u8> {
    let mut buf = vec![0u8; PL_HEADER_LEN + payload_len + PL_TRAILER_LEN];
    buf[0x00..0x02].copy_from_slice(PL_MAGIC);
    buf[0x02..0x04].copy_from_slice(&device_id_bcd.to_le_bytes());
    buf[0x04..0x08].copy_from_slice(&0x0000_1000u32.to_le_bytes());
    buf[0x08..0x0C].copy_from_slice(&load_addr.to_le_bytes());
    buf[0x0C..0x10].copy_from_slice(&(payload_len as u32).to_le_bytes());
    buf[0x10..0x12].copy_from_slice(&ver_bcd.to_le_bytes());

    let payload = &mut buf[PL_HEADER_LEN..PL_HEADER_LEN + payload_len];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = ((i * 29 + 3) & 0xff) as u8;
    }
    if with_sentinel && payload_len >= 16 {
        let start = payload_len - 16;
        for (i, b) in payload[start..].iter_mut().enumerate() {
            *b = (i as u8) * 0x11;
        }
    }

    let mut hdr_mirror = [0u8; PL_TRAILER_MIRROR_LEN];
    hdr_mirror.copy_from_slice(&buf[..PL_TRAILER_MIRROR_LEN]);
    let trl_start = buf.len() - PL_TRAILER_LEN;
    buf[trl_start..trl_start + PL_TRAILER_MIRROR_LEN].copy_from_slice(&hdr_mirror);
    if buf.len().is_multiple_of(4) {
        restamp_pl_word_sum(&mut buf);
    }
    buf
}

fn restamp_pl_word_sum(buf: &mut [u8]) {
    let end = buf.len();
    let prefix_sum = sum_u32_le(&buf[..end - 4]).expect("4-byte aligned");
    buf[end - 4..end].copy_from_slice(&prefix_sum.wrapping_neg().to_le_bytes());
    assert_eq!(sum_u32_le(buf).unwrap(), 0);
}

#[test]
fn upd_body_inspects_gm1_gm5_gmc_gx7_and_modes_read_only() {
    let gm1_secs = [
        ("program", 64, 0x0000_0000),
        ("guires", 64, 0x0090_0000),
        ("program2", 48, 0x0140_0000),
        ("armcode", 48, 0x0176_0000),
        ("other", 32, 0x01b4_0000),
        ("eep", 16, 0x01fa_0000),
    ];
    let gm1_bin = build_synth_upd(&SynthUpdSpec {
        model_id: "GM1",
        ver_bcd: 0x0110,
        ts_bcd: 0x0416_1246,
        hash_mode: 3,
        enc_mode: 3,
        sections: &gm1_secs,
        sig_nonzero: true,
    });

    let rep = inspect_firmware_bytes(None, Some("GM1__V11.bin"), &gm1_bin).expect("gm1 upd");
    assert_eq!(rep.vendor, VendorId::Panasonic);
    assert_eq!(rep.target_id, Some(CameraTargetId::PanasonicGm1));
    assert_eq!(rep.target_slug.as_deref(), Some("panasonic-gm1"));
    assert_eq!(rep.target_kind, Some(TargetKind::InterchangeableBody));
    assert_eq!(rep.format_classification, "panasonic_lumix_upd_body_bin");
    assert_eq!(
        rep.status,
        InspectionStatus::ReadOnlyContainerChecksumVerified
    );
    assert_eq!(
        rep.safety.support_tier,
        SupportTier::ContainerInspectReadOnly
    );
    assert!(!rep.safety.flash_write_allowed);
    assert!(!rep.safety.trial_staging_allowed);
    assert!(rep.safety.updater_filename_blocked_from_sd_root);

    let VendorInspectionDetail::PanasonicLumix(summary) = &rep.detail else {
        panic!("expected PanasonicLumix detail");
    };
    assert_eq!(summary.package_kind, PanasonicPackageKind::BodyFirmwareBin);
    assert!(!summary.header_offsets_assumed);
    assert_eq!(
        summary.integrity_status,
        PanasonicIntegrityStatus::Crc32VerifiedReadOnly
    );
    let Some(PanasonicContainerReport::UpdBody(upd)) = &summary.container else {
        panic!("expected UpdBody report");
    };
    assert_eq!(upd.model_id, "GM1");
    assert_eq!(upd.known_model_label.as_deref(), Some("DMC-GM1"));
    assert_eq!(upd.version_display, "1.10");
    assert_eq!(upd.version_bcd_primary_hex, "0x0110");
    assert_eq!(upd.build_timestamp_display.as_deref(), Some("04-16 12:46"));
    assert_eq!(upd.hash_mode_raw, 3);
    assert_eq!(upd.hash_mode, PanasonicHashMode::Sha256EcdsaP256);
    assert_eq!(upd.enc_mode_raw, 3);
    assert_eq!(upd.enc_mode, PanasonicEncryptionMode::Aes128Cbc5Round);
    assert!(upd.outer_crc32_verified);
    assert_eq!(upd.inner_vendor_magic, "panasonic");
    assert_eq!(
        upd.signature_status,
        PanasonicSignatureStatus::EcdsaP256PresentUnverified
    );
    assert!(upd.inner_header_mirror_present);
    assert!(upd.inner_header_mirror_matches);
    assert_eq!(upd.signed_extent_offset, 0x2a0);
    assert_eq!(upd.signed_extent_len, 628); // 0x2a0..0x514
    assert_eq!(upd.signed_extent_sha256, sha256_hex(&gm1_bin[0x2a0..0x514]));
    assert_eq!(upd.section_count, 6);
    assert_eq!(upd.sections[0].name, "program");
    assert_eq!(upd.sections[0].file_offset, 0x600);
    assert_eq!(upd.sections[0].flash_offset_hex, "0x00000000");
    assert!(upd.sections[0].iv_present);
    assert!(upd.sections[0].tail_pad_zero);
    assert!(upd.safety_status.contains("ContainerInspectReadOnly"));
    assert!(upd.safety_status.contains("ECDSA"));

    // JSON round-trip, unhinted magic auto-detect, and ZIP-wrapped inspection.
    let json = serde_json::to_string(&rep).unwrap();
    let decoded: MultiCameraInspection = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, rep);

    let unhinted = inspect_firmware_bytes(None, None, &gm1_bin).expect("unhinted upd");
    assert_eq!(unhinted.target_id, Some(CameraTargetId::PanasonicGm1));
    assert_eq!(
        unhinted.status,
        InspectionStatus::ReadOnlyContainerChecksumVerified
    );

    let gm1_zip = write_store_zip(&[("GM1__V11.bin", &gm1_bin)]).unwrap();
    let zipped = inspect_firmware_bytes(None, Some("GM1V11.zip"), &gm1_zip).expect("zipped upd");
    assert_eq!(zipped.target_id, Some(CameraTargetId::PanasonicGm1));
    assert_eq!(zipped.archive_entry_name.as_deref(), Some("GM1__V11.bin"));
    assert_eq!(zipped.structure.sha256, sha256_hex(&gm1_bin));

    // GM5 8-section layout (signed extent 0x2a0..0x5cc = 812 B).
    let gm5_secs = [
        ("program", 32, 0x0000_0000),
        ("guires", 32, 0x0080_0000),
        ("program2", 32, 0x0140_0000),
        ("armcode", 32, 0x0176_0000),
        ("other", 32, 0x01b4_0000),
        ("eep_ow_a", 16, 0x01fa_0000),
        ("eep_ow_b", 16, 0x01fc_0000),
        ("eep_adjfix", 16, 0x01fe_0000),
    ];
    let gm5_bin = build_synth_upd(&SynthUpdSpec {
        model_id: "GM5",
        ver_bcd: 0x0110,
        ts_bcd: 0x0127_1748,
        hash_mode: 3,
        enc_mode: 3,
        sections: &gm5_secs,
        sig_nonzero: true,
    });
    let gm5 = inspect_firmware_bytes(Some("panasonic-gm5"), Some("GM5__V11.bin"), &gm5_bin)
        .expect("gm5 upd");
    assert_eq!(gm5.target_id, Some(CameraTargetId::PanasonicGm5));
    let gm5_upd = parse_upd_body_container(&gm5_bin).unwrap();
    assert_eq!(gm5_upd.section_count, 8);
    assert_eq!(gm5_upd.signed_extent_len, 812); // 0x2a0..0x5cc
    assert_eq!(
        gm5_upd.build_timestamp_display.as_deref(),
        Some("01-27 17:48")
    );

    // GMC (colette) and GX7 remain unpinned; header model ID beats misleading filename.
    let gmc_bin = build_synth_upd(&SynthUpdSpec {
        model_id: "GMC",
        ver_bcd: 0x0110,
        ts_bcd: 0x0521_1202,
        hash_mode: 3,
        enc_mode: 3,
        sections: &gm1_secs[..1],
        sig_nonzero: false,
    });
    let gmc = inspect_firmware_bytes(None, Some("GMC__V11.bin"), &gmc_bin).unwrap();
    assert_eq!(gmc.target_id, None);
    assert!(gmc.display_name.contains("colette"));
    assert_eq!(
        parse_upd_body_container(&gmc_bin).unwrap().signature_status,
        PanasonicSignatureStatus::EcdsaP256MissingOrZero
    );

    let gx7_bin = build_synth_upd(&SynthUpdSpec {
        model_id: "GX7",
        ver_bcd: 0x0130,
        ts_bcd: 0x0507_1843,
        hash_mode: 3,
        enc_mode: 3,
        sections: &gm1_secs[..1],
        sig_nonzero: true,
    });
    let gx7_renamed = inspect_firmware_bytes(None, Some("GM1__V11.bin"), &gx7_bin).unwrap();
    assert_eq!(gx7_renamed.target_id, None);
    assert!(gx7_renamed.display_name.contains("DMC-GX7"));
    assert_eq!(
        parse_upd_body_container(&gx7_bin).unwrap().version_display,
        "1.30"
    );

    // Other encMode/hashMode variants (and non-16B section allowed for plaintext mode 0).
    let mode0 = build_synth_upd(&SynthUpdSpec {
        model_id: "GM1",
        ver_bcd: 0x0100,
        ts_bcd: 0x9999_9999,
        hash_mode: 9,
        enc_mode: 0,
        sections: &[("raw", 13, 0)],
        sig_nonzero: false,
    });
    let m0 = parse_upd_body_container(&mode0).unwrap();
    assert_eq!(m0.enc_mode, PanasonicEncryptionMode::Plaintext);
    assert_eq!(m0.hash_mode, PanasonicHashMode::Unknown(9));
    assert_eq!(m0.signature_status, PanasonicSignatureStatus::AbsentOrZero);
    assert_eq!(m0.build_timestamp_display, None);

    // Outer-header flag drift vs inner mirror is surfaced honestly.
    let mut drifted = gm1_bin.clone();
    drifted[0x20] ^= 0x01;
    let d_rep = parse_upd_body_container(&drifted).unwrap();
    assert!(d_rep.inner_header_mirror_present);
    assert!(!d_rep.inner_header_mirror_matches);
}

#[test]
fn upd_body_fails_closed_on_tamper_truncation_bad_directory_and_mismatch() {
    let base = build_synth_upd(&SynthUpdSpec {
        model_id: "GM1",
        ver_bcd: 0x0110,
        ts_bcd: 0x0416_1246,
        hash_mode: 3,
        enc_mode: 3,
        sections: &[("program", 32, 0), ("armcode", 32, 0x1000)],
        sig_nonzero: true,
    });

    // Truncations and trailing byte.
    for cut in [16usize, 64, 0x1ff, 0x200, base.len() - 1] {
        let err = inspect_firmware_bytes(None, Some("GM1__V11.bin"), &base[..cut]).unwrap_err();
        assert_eq!(
            err.diagnostic_code(),
            DiagnosticErrorCode::EFwTruncated,
            "cut={cut}"
        );
    }
    let mut extra = base.clone();
    extra.push(0x00);
    assert_eq!(
        inspect_firmware_bytes(None, Some("GM1__V11.bin"), &extra)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwSizeMismatch
    );

    // 1-bit tamper in body payload and in stored outer CRC-32.
    let mut bad_payload = base.clone();
    let last = bad_payload.len() - 1;
    bad_payload[last] ^= 0x01;
    assert_eq!(
        inspect_firmware_bytes(None, Some("GM1__V11.bin"), &bad_payload)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EPartSum32Mismatch
    );

    let mut bad_crc = base.clone();
    bad_crc[0x40] ^= 0x80;
    assert_eq!(
        inspect_firmware_bytes(None, Some("GM1__V11.bin"), &bad_crc)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EPartSum32Mismatch
    );

    // Corrupted outer magic with intact inner `panasonic\0` must NOT silently degrade.
    let mut bad_outer_magic = base.clone();
    bad_outer_magic[0] = b'X';
    assert_eq!(
        inspect_firmware_bytes(None, Some("GM1__V11.bin"), &bad_outer_magic)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwHeaderInvalid
    );
    assert_eq!(
        parse_upd_body_container(&vec![0u8; 0x400])
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwHeaderInvalid
    );

    // Bad inner magic, outer header size, body_offset, overflow, BCD version, model ID.
    let mut bad_inner = base.clone();
    bad_inner[0x200] = b'P';
    restamp_upd_crc(&mut bad_inner);
    assert_eq!(
        parse_upd_body_container(&bad_inner)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwHeaderInvalid
    );

    let mut bad_hdr_sz = base.clone();
    bad_hdr_sz[0x04..0x08].copy_from_slice(&0x100u32.to_le_bytes());
    assert_eq!(
        parse_upd_body_container(&bad_hdr_sz)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwHeaderInvalid
    );

    let mut bad_body_off = base.clone();
    bad_body_off[0x38..0x3C].copy_from_slice(&0x100u32.to_le_bytes());
    assert_eq!(
        parse_upd_body_container(&bad_body_off)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwHeaderInvalid
    );

    let mut bad_bcd = base.clone();
    bad_bcd[0x1C..0x1E].copy_from_slice(&0x011au16.to_le_bytes());
    assert_eq!(
        parse_upd_body_container(&bad_bcd)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwHeaderInvalid
    );

    let mut bad_model_tail = base.clone();
    bad_model_tail[0x12] = b'Z';
    assert_eq!(
        parse_upd_body_container(&bad_model_tail)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwHeaderInvalid
    );

    let mut empty_model = base.clone();
    empty_model[0x0C..0x1C].fill(0);
    assert_eq!(
        parse_upd_body_container(&empty_model)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwHeaderInvalid
    );

    // Truncated inner body (< 0xEC) with valid CRC.
    let mut short_inner = base[..0x280].to_vec();
    short_inner[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    restamp_upd_crc(&mut short_inner);
    assert_eq!(
        parse_upd_body_container(&short_inner)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwTruncated
    );

    // Directory errors (all with recomputed CRC-32).
    let mut huge_nsec = base.clone();
    huge_nsec[0x2E8..0x2EC].copy_from_slice(&((UPD_MAX_SECTIONS + 1) as u32).to_le_bytes());
    restamp_upd_crc(&mut huge_nsec);
    assert_eq!(
        parse_upd_body_container(&huge_nsec)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwPartitionInvalid
    );

    let mut trunc_dir = base.clone();
    trunc_dir[0x2E8..0x2EC].copy_from_slice(&16u32.to_le_bytes());
    restamp_upd_crc(&mut trunc_dir);
    assert_eq!(
        parse_upd_body_container(&trunc_dir)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwTruncated
    );

    let mut sec_in_hdr = base.clone();
    sec_in_hdr[0x2EC + 0x0C..0x2EC + 0x10].copy_from_slice(&0x100u32.to_le_bytes());
    restamp_upd_crc(&mut sec_in_hdr);
    assert_eq!(
        parse_upd_body_container(&sec_in_hdr)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwPartitionInvalid
    );

    let mut sec_oob = base.clone();
    sec_oob[0x2EC + 0x10..0x2EC + 0x14].copy_from_slice(&0x1000u32.to_le_bytes());
    restamp_upd_crc(&mut sec_oob);
    assert_eq!(
        parse_upd_body_container(&sec_oob)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwPartitionInvalid
    );

    let mut sec_overlap = base.clone();
    let s1 = 0x2EC + UPD_SECTION_ENTRY_LEN;
    sec_overlap[s1 + 0x0C..s1 + 0x10].copy_from_slice(&0x410u32.to_le_bytes());
    restamp_upd_crc(&mut sec_overlap);
    assert_eq!(
        parse_upd_body_container(&sec_overlap)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwPartitionInvalid
    );

    let mut sec_unaligned = base.clone();
    sec_unaligned[0x2EC + 0x10..0x2EC + 0x14].copy_from_slice(&15u32.to_le_bytes());
    restamp_upd_crc(&mut sec_unaligned);
    assert_eq!(
        parse_upd_body_container(&sec_unaligned)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwPartitionInvalid
    );

    let mut sec_bad_pad = base.clone();
    sec_bad_pad[0x2EC + 0x5B] = 1;
    restamp_upd_crc(&mut sec_bad_pad);
    assert_eq!(
        parse_upd_body_container(&sec_bad_pad)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwPartitionInvalid
    );

    // Target mismatch & cross-kind (.lin carrying UPD\0).
    assert_eq!(
        inspect_firmware_bytes(Some("panasonic-gm5"), Some("GM1__V11.bin"), &base)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ETargetMismatch
    );
    assert_eq!(
        inspect_firmware_bytes(Some("panasonic-h-fs12032"), Some("ES102012.lin"), &base)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ETargetMismatch
    );
    assert_eq!(
        inspect_firmware_bytes(None, Some("ES102012.lin"), &base)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwHeaderInvalid
    );

    // Fail-closed flash/trial/verify/backup gating even when renamed or unnamed.
    for cap in [
        TargetCapability::ContainerVerify,
        TargetCapability::StockBackupArchive,
        TargetCapability::SdRamTrialPack,
        TargetCapability::InRamPatchDryRun,
        TargetCapability::FlashWrite,
    ] {
        assert_eq!(
            gate_target_capability_for_input(None, Some("renamed.bin"), &base, cap),
            Err(InstallerError::UnsupportedForTarget {
                target: CameraTargetId::PanasonicGm1,
                tier: SupportTier::ContainerInspectReadOnly,
                capability: cap,
            })
        );
        assert_eq!(
            gate_target_capability_for_input(None, None, &base, cap)
                .unwrap_err()
                .diagnostic_code(),
            DiagnosticErrorCode::ETargetUnsupported
        );
    }
}

#[test]
fn pl_lens_inspects_h_fs12032_and_fails_closed_on_tamper_or_truncation() {
    assert_eq!(
        infer_panasonic_target_from_filename("ES102012.lin"),
        Some(CameraTargetId::PanasonicHFs12032)
    );
    assert_eq!(infer_panasonic_target_from_filename("ES102313.lin"), None);

    let lin = build_synth_pl(PL_DEVICE_ID_H_FS12032, 0x0001_0000, 0x1200, 256, true);
    let rep = inspect_firmware_bytes(None, Some("ES102012.lin"), &lin).expect("pl 12-32");
    assert_eq!(rep.vendor, VendorId::Panasonic);
    assert_eq!(rep.target_id, Some(CameraTargetId::PanasonicHFs12032));
    assert_eq!(rep.target_slug.as_deref(), Some("panasonic-h-fs12032"));
    assert_eq!(rep.target_kind, Some(TargetKind::InterchangeableLens));
    assert_eq!(rep.format_classification, "panasonic_lumix_pl_lens_lin");
    assert_eq!(
        rep.status,
        InspectionStatus::ReadOnlyContainerChecksumVerified
    );
    assert_eq!(
        rep.safety.support_tier,
        SupportTier::ContainerInspectReadOnly
    );
    assert!(!rep.safety.flash_write_allowed);
    assert!(!rep.safety.trial_staging_allowed);

    let VendorInspectionDetail::PanasonicLumix(summary) = &rep.detail else {
        panic!("expected PanasonicLumix detail");
    };
    assert_eq!(
        summary.integrity_status,
        PanasonicIntegrityStatus::WordSumVerifiedReadOnly
    );
    let Some(PanasonicContainerReport::PlLens(pl)) = &summary.container else {
        panic!("expected PlLens report");
    };
    assert_eq!(pl.device_id_bcd, 0x1020);
    assert_eq!(pl.device_id_hex, "0x1020");
    assert!(pl.known_lens_name.as_deref().unwrap().contains("H-FS12032"));
    assert_eq!(pl.format_flags_hex, "0x00001000");
    assert_eq!(pl.load_address, 0x0001_0000);
    assert_eq!(pl.load_address_hex, "0x00010000");
    assert_eq!(pl.payload_size_bytes, 256);
    assert_eq!(pl.implied_flash_top, 0x0001_0100);
    assert_eq!(pl.version_bcd_hex, "0x1200");
    assert_eq!(pl.version_display, "1.20");
    assert!(pl.header_reserved_zero);
    assert!(pl.trailer_mirrors_header_28b);
    assert!(pl.sum_all_u32_le_zero);
    assert!(pl.payload_end_sentinel_present);
    assert!(!pl.encrypted);
    assert_eq!(
        pl.signature_status,
        PanasonicSignatureStatus::UnsignedPlaintext
    );
    assert_eq!(
        pl.payload_sha256,
        sha256_hex(&lin[PL_HEADER_LEN..lin.len() - PL_TRAILER_LEN])
    );

    // JSON round-trip, unhinted magic auto-detect, and ZIP-wrapped ES102012.lin.
    let decoded: MultiCameraInspection =
        serde_json::from_str(&serde_json::to_string(&rep).unwrap()).unwrap();
    assert_eq!(decoded, rep);
    assert_eq!(
        inspect_firmware_bytes(None, None, &lin).unwrap().target_id,
        Some(CameraTargetId::PanasonicHFs12032)
    );
    let zip = write_store_zip(&[("ES102012.lin", &lin)]).unwrap();
    let zrep = inspect_firmware_bytes(None, Some("FS12032V12.zip"), &zip).unwrap();
    assert_eq!(zrep.target_id, Some(CameraTargetId::PanasonicHFs12032));

    // Companion H-FS35100 (0x1023, v1.30): unpinned even if renamed ES102012.lin.
    let lin_35100 = build_synth_pl(PL_DEVICE_ID_H_FS35100, 0x0001_2000, 0x1300, 64, false);
    let rep_35100 = inspect_firmware_bytes(None, Some("ES102012.lin"), &lin_35100).unwrap();
    assert_eq!(rep_35100.target_id, None);
    assert!(rep_35100.display_name.contains("H-FS35100"));
    let pl_35100 = parse_pl_lens_container(&lin_35100).unwrap();
    assert_eq!(pl_35100.version_display, "1.30");
    assert!(!pl_35100.payload_end_sentinel_present);
    assert_eq!(
        inspect_firmware_bytes(
            Some("panasonic-h-fs12032"),
            Some("ES102313.lin"),
            &lin_35100
        )
        .unwrap_err()
        .diagnostic_code(),
        DiagnosticErrorCode::ETargetMismatch
    );

    // Minimal 64-byte empty-payload PL container and 4-nibble BCD version.
    let min_lin = build_synth_pl(0x9999, 0x0001_0000, 0x1234, 0, false);
    assert_eq!(min_lin.len(), PL_MIN_LEN);
    let min_pl = parse_pl_lens_container(&min_lin).unwrap();
    assert_eq!(min_pl.version_display, "1.23.4");
    assert_eq!(min_pl.known_lens_name, None);

    // Truncations, extra bytes, and non-4-byte alignment.
    for cut in [16usize, 32, 63, lin.len() - 4, lin.len() - 1] {
        assert_eq!(
            inspect_firmware_bytes(None, Some("ES102012.lin"), &lin[..cut])
                .unwrap_err()
                .diagnostic_code(),
            DiagnosticErrorCode::EFwTruncated,
            "cut={cut}"
        );
    }
    let mut extra = lin.clone();
    extra.extend_from_slice(&[0u8; 4]);
    assert_eq!(
        inspect_firmware_bytes(None, Some("ES102012.lin"), &extra)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwSizeMismatch
    );
    let unaligned = build_synth_pl(PL_DEVICE_ID_H_FS12032, 0x0001_0000, 0x1200, 6, false);
    assert_eq!(
        parse_pl_lens_container(&unaligned)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwHeaderInvalid
    );

    // 1-bit tamper in payload, trailer checksum, and header device ID.
    for off in [0x02usize, PL_HEADER_LEN + 7, lin.len() - 1] {
        let mut tampered = lin.clone();
        tampered[off] ^= 0x01;
        assert_eq!(
            inspect_firmware_bytes(None, Some("ES102012.lin"), &tampered)
                .unwrap_err()
                .diagnostic_code(),
            DiagnosticErrorCode::EPartSum32Mismatch,
            "off={off}"
        );
    }

    // Corrupted leading magic `XL` with intact `PL` trailer must fail closed.
    let mut bad_magic = lin.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        inspect_firmware_bytes(None, Some("ES102012.lin"), &bad_magic)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwHeaderInvalid
    );

    // Trailer mirror mismatch, non-zero reserved tail, flash-top overflow, bad BCD (recomputed sum).
    let mut bad_mirror = lin.clone();
    bad_mirror[0x02] ^= 0x01;
    restamp_pl_word_sum(&mut bad_mirror);
    assert_eq!(
        parse_pl_lens_container(&bad_mirror)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwHeaderInvalid
    );

    let mut bad_rsv = lin.clone();
    bad_rsv[0x15] = 0x01;
    let trl_start = bad_rsv.len() - PL_TRAILER_LEN;
    bad_rsv[trl_start + 0x15] = 0x01;
    restamp_pl_word_sum(&mut bad_rsv);
    assert_eq!(
        parse_pl_lens_container(&bad_rsv)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwHeaderInvalid
    );

    let overflow_lin = build_synth_pl(PL_DEVICE_ID_H_FS12032, 0xffff_fff0, 0x1200, 32, false);
    assert_eq!(
        parse_pl_lens_container(&overflow_lin)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwHeaderInvalid
    );

    let bad_bcd = build_synth_pl(PL_DEVICE_ID_H_FS12032, 0x0001_0000, 0x1a00, 16, false);
    assert_eq!(
        parse_pl_lens_container(&bad_bcd)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwHeaderInvalid
    );

    // Cross-kind (.bin carrying PL lens) and fail-closed trial/flash gating.
    assert_eq!(
        inspect_firmware_bytes(Some("panasonic-gm1"), Some("GM1.bin"), &lin)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ETargetMismatch
    );
    for cap in [
        TargetCapability::SdRamTrialPack,
        TargetCapability::FlashWrite,
        TargetCapability::ContainerVerify,
    ] {
        assert_eq!(
            gate_target_capability_for_input(None, Some("ES102012.lin"), &lin, cap),
            Err(InstallerError::UnsupportedForTarget {
                target: CameraTargetId::PanasonicHFs12032,
                tier: SupportTier::ContainerInspectReadOnly,
                capability: cap,
            })
        );
    }

    // Raw non-magic payload stays structural-only and never claims checksum verification.
    let raw: Vec<u8> = (0..128usize).map(|i| i as u8).collect();
    let raw_rep = inspect_firmware_bytes(None, Some("ES102012.lin"), &raw).unwrap();
    assert_eq!(
        raw_rep.status,
        InspectionStatus::ReadOnlyStructuralInspection
    );
    let VendorInspectionDetail::PanasonicLumix(raw_sum) = raw_rep.detail else {
        panic!("expected PanasonicLumix");
    };
    assert_eq!(
        raw_sum.integrity_status,
        PanasonicIntegrityStatus::StructuralOnlyUnrecognizedMagic
    );
    assert!(raw_sum.container.is_none());
}
