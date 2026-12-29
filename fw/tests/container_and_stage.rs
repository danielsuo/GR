//! Hermetic unit/integration tests for `gr-fw` container unpacking, ZIP handling,
//! 8-partition safety fence, in-RAM patch-manifest builder, Stage A SD staging,
//! stock backup, pre-flight gates, and non-PII diagnostics — plus optional
//! real-firmware checks when `GR_FW_DIR` or `GR_FW_ROOT` is set.

use flate2::write::DeflateEncoder;
use flate2::Compression;
use gr_fw::{
    apply_patch_manifest_in_ram, build_diagnostics_bundle, build_stage_a_pack, build_stage_a_zip,
    build_stock_backup_zip, check_sd_root_clean, evaluate_preflight_gates, extract_zip_entry,
    inspect_firmware_input, is_root_firmware_filename, list_zip_entries, parse_model_slug,
    parse_partitions, plan_sd_cleanup, release_for_model, request_flash_build, run_fence_self_test,
    sha256_hex, sum_u32_le, sum_u32_le_padded, summarize_partitions, unpack_container,
    unpack_lzss_type2, validate_rel_path, verify_firmware_input, verify_readback_digest,
    verify_stock_backup_zip, verify_unpacked_checksum, write_store_zip, CameraModel,
    DiagnosticErrorCode, DiagnosticsSnapshot, FirmwareInputKind, FirmwareInspection,
    FirmwareVerificationReport, FlashBuildRequest, FocusLimiterPreset, HybridAfProfile,
    IssueCategory, PartitionKind, PartitionSummary, PatchManifest, PatchRecord, PreflightInput,
    SafetyFenceSummary, SdRootEntry, StageAConfig, StageAManifest, StageARequest,
    BACKUP_MANIFEST_FILENAME, CONTAINER_FOOTER_LEN, CONTAINER_FW_TYPE, CONTAINER_HEADER_LEN,
    CONTAINER_MARKER, FLASH_INSTALL_ENABLED, MAX_GITHUB_ISSUE_URL_BYTES, MAX_RICOH_UNPACKED_LEN,
    MAX_UNPACKED_LEN, MODEL_ID_GR4_HDF, MODEL_ID_GR4_MONOCHROME, PATCH_MANIFEST_SCHEMA,
    STAGE_A_MANIFEST_SCHEMA, SUPPORTED_RELEASES,
};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

fn build_synthetic_unpacked(parts: &[(&str, &[u8])]) -> Vec<u8> {
    let mut buf = Vec::new();
    for &(tag, payload) in parts {
        assert!(tag.len() <= 8);
        assert_eq!(
            payload.len() % 4,
            0,
            "synthetic partition must be 4-aligned"
        );
        let mut hdr = [0u8; 16];
        hdr[..tag.len()].copy_from_slice(tag.as_bytes());
        hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
        hdr[12..16].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(&hdr);
        buf.extend_from_slice(payload);
    }
    let sum = sum_u32_le(&buf).expect("aligned");
    buf.extend_from_slice(&sum.wrapping_neg().to_le_bytes());
    assert_eq!(sum_u32_le(&buf).unwrap(), 0);
    buf
}

fn build_all_fenced_unpacked() -> Vec<u8> {
    let mut owned: Vec<(&str, Vec<u8>)> = Vec::new();
    for (idx, kind) in PartitionKind::FORBIDDEN.iter().enumerate() {
        owned.push((kind.tag(), vec![(idx as u8).wrapping_add(0x11); 16]));
    }
    owned.push(("RTOS", (0u8..64).collect()));
    owned.push(("LINUX", vec![0x42; 32]));
    owned.push(("INITFS", vec![0x77; 16]));
    let refs: Vec<(&str, &[u8])> = owned.iter().map(|(t, v)| (*t, v.as_slice())).collect();
    build_synthetic_unpacked(&refs)
}

fn encode_raw_lzss(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in payload.chunks(0x8000) {
        let hdr: u16 = if chunk.len() == 0x8000 {
            0x8000
        } else {
            0x8000 | (chunk.len() as u16)
        };
        out.extend_from_slice(&hdr.to_be_bytes());
        out.extend_from_slice(chunk);
    }
    out.extend_from_slice(&0u16.to_be_bytes());
    out
}

fn build_synthetic_container(
    model_name: &str,
    model_id: u16,
    exif_model_id: u32,
    version: [u8; 4],
    unpacked: &[u8],
) -> Vec<u8> {
    let stream = encode_raw_lzss(unpacked);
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

    buf.extend_from_slice(&stream);
    while !buf.len().is_multiple_of(4) {
        buf.push(0);
    }
    let mut footer = [0u8; CONTAINER_FOOTER_LEN];
    footer[0..2].copy_from_slice(&model_id.to_le_bytes());
    footer[2..4].copy_from_slice(&model_id.to_le_bytes());
    footer[4..8].copy_from_slice(&CONTAINER_MARKER.to_le_bytes());
    footer[8..12].copy_from_slice(&CONTAINER_FW_TYPE.to_le_bytes());
    footer[12..16].copy_from_slice(&(stream.len() as u32).to_le_bytes());
    footer[16..20].copy_from_slice(&(unpacked.len() as u32).to_le_bytes());
    buf.extend_from_slice(&footer);
    let body_sum = sum_u32_le(&buf).unwrap();
    let tail_off = buf.len() - 4;
    buf[tail_off..].copy_from_slice(&body_sum.wrapping_neg().to_le_bytes());
    assert_eq!(sum_u32_le(&buf).unwrap(), 0);
    buf
}

fn build_single_deflate_zip(name: &str, plain: &[u8], override_crc: Option<u32>) -> Vec<u8> {
    let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
    enc.write_all(plain).unwrap();
    let comp = enc.finish().unwrap();
    let crc = override_crc.unwrap_or_else(|| crc32fast::hash(plain));
    let nb = name.as_bytes();

    let mut out = Vec::new();
    // Local file header
    out.extend_from_slice(b"PK\x03\x04");
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&8u16.to_le_bytes()); // deflate
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&(plain.len() as u32).to_le_bytes());
    out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(nb);
    out.extend_from_slice(&comp);

    let cd_off = out.len() as u32;
    out.extend_from_slice(b"PK\x01\x02");
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&8u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&(plain.len() as u32).to_le_bytes());
    out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(nb);
    let cd_len = (out.len() as u32) - cd_off;

    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&cd_len.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn synthetic_report_for(model: CameraModel) -> FirmwareVerificationReport {
    let rel = release_for_model(model);
    let partitions: Vec<PartitionSummary> = rel
        .expected_partitions
        .iter()
        .map(|ep| PartitionSummary {
            tag: ep.kind.tag().to_owned(),
            policy: ep.kind.safety_policy(),
            fenced: !ep.kind.safety_policy().allows_patch(),
            size_bytes: ep.payload_len,
            res_entry_count: None,
            sum32_hex: format!("0x{:08x}", ep.sum32),
            sha256: sha256_hex(ep.kind.tag().as_bytes()),
        })
        .collect();
    let present_fenced_tags: Vec<String> = partitions
        .iter()
        .filter(|p| p.fenced)
        .map(|p| p.tag.clone())
        .collect();
    let absent_fenced_tags: Vec<String> = PartitionKind::FORBIDDEN
        .iter()
        .map(|k| k.tag().to_owned())
        .filter(|t| !present_fenced_tags.contains(t))
        .collect();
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
        unpacked_trailing_checksum_hex: "0x00000000".to_owned(),
        unpacked_sum32_verified: true,
        lzss_blocks: Some(1),
        variants: Vec::new(),
        partitions,
        fence: SafetyFenceSummary {
            forbidden_policy_tags: PartitionKind::FORBIDDEN
                .iter()
                .map(|k| k.tag().to_owned())
                .collect(),
            present_fenced_tags,
            absent_fenced_tags,
            all_present_verified: true,
        },
    }
}

#[test]
fn registry_and_model_slugs_are_consistent() {
    const { assert!(!FLASH_INSTALL_ENABLED) };
    assert_eq!(SUPPORTED_RELEASES.len(), 3);
    assert_eq!(parse_model_slug("gr3"), Some(CameraModel::Kb588));
    assert_eq!(parse_model_slug("GR3X"), Some(CameraModel::Kb609));
    assert_eq!(parse_model_slug("kb636"), Some(CameraModel::Kb636));
    assert_eq!(parse_model_slug("x-half"), None);
    for code in DiagnosticErrorCode::ALL {
        let json = serde_json::to_string(&code).unwrap();
        assert_eq!(json, format!("\"{}\"", code.as_str()));
    }
}

#[test]
fn synthetic_container_unpack_and_sum32_tamper() {
    let unpacked = build_all_fenced_unpacked();
    let packed = build_synthetic_container("GR III", 0x024c, 0x1320e, [2, 20, 0, 1], &unpacked);
    let (hdr, variants, got, blocks) = unpack_container(&packed).expect("unpack");
    assert_eq!(hdr.model_name, "GR III");
    assert_eq!(hdr.model_id, 0x024c);
    assert!(variants.is_empty());
    assert_eq!(got, unpacked);
    assert_eq!(blocks, 1);

    // 1-bit flip in payload triggers E_PART_SUM32_MISMATCH.
    let mut bad = packed.clone();
    bad[CONTAINER_HEADER_LEN + 4] ^= 1;
    let err = unpack_container(&bad).unwrap_err();
    assert_eq!(
        err.diagnostic_code(),
        DiagnosticErrorCode::EPartSum32Mismatch
    );

    // Decompression cap enforced (Ricoh stays strictly capped at 96 MiB).
    let err = unpack_lzss_type2(&[0, 0], MAX_RICOH_UNPACKED_LEN + 1).unwrap_err();
    assert_eq!(err.diagnostic_code(), DiagnosticErrorCode::EFwLzssInvalid);
    let err = unpack_lzss_type2(&[0, 0], MAX_UNPACKED_LEN + 1).unwrap_err();
    assert_eq!(err.diagnostic_code(), DiagnosticErrorCode::EFwLzssInvalid);

    // Missing terminator rejected.
    let err = unpack_lzss_type2(&[0x80, 0x01, 0xaa], 1).unwrap_err();
    assert_eq!(err.diagnostic_code(), DiagnosticErrorCode::EFwLzssInvalid);

    // summarize_partitions reports all 8 fenced tags and never leaks load_va.
    let table = parse_partitions(&unpacked).unwrap();
    let (summaries, fence) = summarize_partitions(&unpacked, &table);
    assert_eq!(summaries.len(), 11);
    assert_eq!(fence.present_fenced_tags.len(), 8);
    assert!(!serde_json::to_string(&summaries)
        .unwrap()
        .contains("load_va"));

    // 1-bit flip in unpacked stream fails verify_unpacked_checksum.
    let mut bad_unpacked = unpacked.clone();
    bad_unpacked[20] ^= 0x80;
    assert!(verify_unpacked_checksum(&bad_unpacked).is_err());

    // sum_u32_le_padded handles non-multiple-of-4 tail cleanly.
    assert_eq!(sum_u32_le_padded(&[1, 2, 3]), 0x0003_0201);
}

#[test]
fn inspect_classifies_empty_garbage_truncated_variant_version_and_mismatch() {
    assert_eq!(
        verify_firmware_input(&[], None, None)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwTruncated
    );
    assert_eq!(
        verify_firmware_input(b"RICOH\0\0\0short", Some("fwdc239b.bin"), None)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwTruncated
    );
    assert_eq!(
        verify_firmware_input(
            b"FUJIFILM FPUPDATE.DAT not ricoh",
            Some("FPUPDATE.DAT"),
            None
        )
        .unwrap_err()
        .diagnostic_code(),
        DiagnosticErrorCode::EFwNotGr
    );

    let unpacked = build_all_fenced_unpacked();

    // Standalone GR IV Monochrome & standalone GR IV HDF model IDs -> E_FW_UNSUPPORTED_VARIANT.
    let mono = build_synthetic_container(
        "GR IV Monochrome",
        MODEL_ID_GR4_MONOCHROME,
        0,
        [1, 11, 0, 1],
        &unpacked,
    );
    let (insp, bytes) = inspect_firmware_input(&mono, Some("gr4_mono_v111.bin"), None);
    assert!(bytes.is_none());
    match insp {
        FirmwareInspection::UnsupportedVariant {
            error_code,
            variant_label,
            ..
        } => {
            assert_eq!(error_code, DiagnosticErrorCode::EFwUnsupportedVariant);
            assert!(variant_label.contains("Monochrome"));
        }
        other => panic!("expected UnsupportedVariant, got {other:?}"),
    }

    let hdf = build_synthetic_container("GR IV HDF", MODEL_ID_GR4_HDF, 0, [1, 21, 0, 1], &unpacked);
    assert_eq!(
        verify_firmware_input(&hdf, Some("fwdc_hdf.bin"), None)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwUnsupportedVariant
    );

    // Older GR III v2.20 -> E_FW_UNSUPPORTED_VERSION.
    let old_gr3 = build_synthetic_container("GR III", 0x024c, 0x1320e, [2, 20, 10, 1], &unpacked);
    let (insp, _) =
        inspect_firmware_input(&old_gr3, Some("fwdc239b.bin"), Some(CameraModel::Kb588));
    match insp {
        FirmwareInspection::UnsupportedVersion {
            error_code,
            detected_version,
            supported_version,
            ..
        } => {
            assert_eq!(error_code, DiagnosticErrorCode::EFwUnsupportedVersion);
            assert_eq!(detected_version, "2.20");
            assert_eq!(supported_version, "2.21");
        }
        other => panic!("expected UnsupportedVersion, got {other:?}"),
    }

    // Wrong model selected -> E_FW_MODEL_MISMATCH.
    let (insp, _) =
        inspect_firmware_input(&old_gr3, Some("fwdc239b.bin"), Some(CameraModel::Kb609));
    match insp {
        FirmwareInspection::ModelMismatch {
            error_code,
            detected_slug,
            ..
        } => {
            assert_eq!(error_code, DiagnosticErrorCode::EFwModelMismatch);
            assert_eq!(detected_slug, "gr3");
        }
        other => panic!("expected ModelMismatch, got {other:?}"),
    }

    // Right model + right version but wrong (short) size -> E_FW_SIZE_MISMATCH or E_FW_TRUNCATED.
    let short_gr3 =
        build_synthetic_container("GR III", 0x024c, 0x1320e, [2, 21, 20, 29], &unpacked);
    let code = verify_firmware_input(&short_gr3, Some("fwdc239b.bin"), None)
        .unwrap_err()
        .diagnostic_code();
    assert!(
        matches!(
            code,
            DiagnosticErrorCode::EFwSizeMismatch | DiagnosticErrorCode::EFwTruncated
        ),
        "unexpected code {code}"
    );
}

#[test]
fn zip_roundtrip_deflate_crc_traversal_and_bomb_cap() {
    let z = write_store_zip(&[("GR/a.txt", b"hello"), ("GR/b.txt", b"world!")]).unwrap();
    let entries = list_zip_entries(&z).unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(extract_zip_entry(&z, &entries[0], 1024).unwrap(), b"hello");
    assert_eq!(extract_zip_entry(&z, &entries[1], 1024).unwrap(), b"world!");

    // Deflate round-trip + size cap + CRC mismatch.
    let payload = vec![b'Z'; 4096];
    let dz = build_single_deflate_zip("fwdc239b.bin", &payload, None);
    let de = list_zip_entries(&dz).unwrap();
    assert_eq!(extract_zip_entry(&dz, &de[0], 4096).unwrap(), payload);
    assert_eq!(
        extract_zip_entry(&dz, &de[0], 1024)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwZipInvalid
    );

    let bad_crc = build_single_deflate_zip("fwdc239b.bin", &payload, Some(0xdead_beef));
    let be = list_zip_entries(&bad_crc).unwrap();
    assert_eq!(
        extract_zip_entry(&bad_crc, &be[0], 8192)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwZipInvalid
    );

    // Path traversal rejected.
    for bad in [
        "",
        "../evil",
        "GR/../evil",
        "/abs",
        "GR\\evil",
        "GR/./a",
        "GR/a\0b",
    ] {
        assert_eq!(
            validate_rel_path(bad).unwrap_err().diagnostic_code(),
            DiagnosticErrorCode::ESdPathInvalid,
            "should reject {bad:?}"
        );
    }
    let trav_zip = build_single_deflate_zip("../fwdc239b.bin", b"abc", None);
    assert!(list_zip_entries(&trav_zip).is_err());

    // Empty / multi-bin ZIP rejected by verify_firmware_input.
    let no_bin = write_store_zip(&[("README.txt", b"hi")]).unwrap();
    assert_eq!(
        verify_firmware_input(&no_bin, Some("x.zip"), None)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwZipInvalid
    );
    let two_bin = write_store_zip(&[("a.bin", b"1"), ("b.bin", b"2")]).unwrap();
    assert_eq!(
        verify_firmware_input(&two_bin, Some("x.zip"), None)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwZipInvalid
    );
}

#[test]
fn patch_manifest_enforces_all_eight_fenced_partitions_and_recomputes_sum32() {
    let unpacked = build_all_fenced_unpacked();
    let base_sha = sha256_hex(&unpacked);
    let table = parse_partitions(&unpacked).unwrap();

    // 0-record identity preserves exact bytes.
    let identity = PatchManifest {
        schema: PATCH_MANIFEST_SCHEMA.to_owned(),
        name: "identity".to_owned(),
        model: CameraModel::Kb588,
        base_version: "2.21".to_owned(),
        base_unpacked_sha256: base_sha.clone(),
        records: Vec::new(),
    };
    let id_build =
        apply_patch_manifest_in_ram(&unpacked, CameraModel::Kb588, "2.21", &identity).unwrap();
    assert_eq!(id_build.unpacked_bytes, unpacked);
    assert_eq!(id_build.receipt.output_unpacked_sha256, base_sha);
    assert!(id_build.receipt.output_sum32_zero);
    assert!(id_build.receipt.fenced_partitions_byte_identical);
    assert_eq!(id_build.receipt.fenced_partitions_checked.len(), 8);
    assert!(!id_build.receipt.flash_install_enabled);
    assert!(id_build.receipt.dry_run_only);

    // Every single one of the 8 forbidden partitions MUST fail closed.
    for kind in PartitionKind::FORBIDDEN {
        let entry = table.entries.iter().find(|e| e.kind == kind).unwrap();
        let orig = &unpacked[entry.payload_offset..entry.payload_offset + 4];
        let mut m = identity.clone();
        m.records.push(PatchRecord {
            label: format!("probe-{}", kind.tag()),
            partition: kind.tag().to_owned(),
            payload_offset: 0,
            expected_sha256: sha256_hex(orig),
            replacement_hex: "01020304".to_owned(),
        });
        let err =
            apply_patch_manifest_in_ram(&unpacked, CameraModel::Kb588, "2.21", &m).unwrap_err();
        assert_eq!(
            err.diagnostic_code(),
            DiagnosticErrorCode::EPatchForbiddenPartition,
            "partition {} must be rejected",
            kind.tag()
        );
    }

    // Valid RTOS patch updates bytes, recomputes sum32 == 0, keeps all 8 fenced untouched.
    let rtos = table
        .entries
        .iter()
        .find(|e| e.kind == PartitionKind::Rtos)
        .unwrap();
    let orig_slice = &unpacked[rtos.payload_offset + 8..rtos.payload_offset + 12];
    let mut valid = identity.clone();
    valid.name = "rtos-demo".to_owned();
    valid.records.push(PatchRecord {
        label: "swap-4".to_owned(),
        partition: "RTOS".to_owned(),
        payload_offset: 8,
        expected_sha256: sha256_hex(orig_slice),
        replacement_hex: "deadbeef".to_owned(),
    });
    let built = apply_patch_manifest_in_ram(&unpacked, CameraModel::Kb588, "2.21", &valid).unwrap();
    assert_eq!(
        &built.unpacked_bytes[rtos.payload_offset + 8..rtos.payload_offset + 12],
        &[0xde, 0xad, 0xbe, 0xef]
    );
    assert!(verify_unpacked_checksum(&built.unpacked_bytes).is_ok());
    assert_eq!(built.receipt.total_written_bytes, 4);
    assert_eq!(built.receipt.total_changed_bytes, 4);
    assert_ne!(
        built.receipt.before_trailing_checksum_hex,
        built.receipt.after_trailing_checksum_hex
    );
    assert_eq!(built.receipt.partition_deltas.len(), 1);
    assert_eq!(built.receipt.partition_deltas[0].tag, "RTOS");
    for kind in PartitionKind::FORBIDDEN {
        let e = table.entries.iter().find(|e| e.kind == kind).unwrap();
        assert_eq!(
            &built.unpacked_bytes[e.header_offset..e.payload_offset + e.payload_len],
            &unpacked[e.header_offset..e.payload_offset + e.payload_len]
        );
    }

    // Out-of-bounds.
    let mut oob = identity.clone();
    oob.records.push(PatchRecord {
        label: "oob".to_owned(),
        partition: "RTOS".to_owned(),
        payload_offset: 62,
        expected_sha256: sha256_hex(&[0, 0, 0, 0]),
        replacement_hex: "00000000".to_owned(),
    });
    assert_eq!(
        apply_patch_manifest_in_ram(&unpacked, CameraModel::Kb588, "2.21", &oob)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EPatchOutOfBounds
    );

    // Overlapping records.
    let mut overlap = valid.clone();
    let orig2 = &unpacked[rtos.payload_offset + 10..rtos.payload_offset + 14];
    overlap.records.push(PatchRecord {
        label: "overlap".to_owned(),
        partition: "RTOS".to_owned(),
        payload_offset: 10,
        expected_sha256: sha256_hex(orig2),
        replacement_hex: "11223344".to_owned(),
    });
    assert_eq!(
        apply_patch_manifest_in_ram(&unpacked, CameraModel::Kb588, "2.21", &overlap)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EPatchOverlap
    );

    // Preimage mismatch.
    let mut bad_pre = valid.clone();
    bad_pre.records[0].expected_sha256 = sha256_hex(b"wrong");
    assert_eq!(
        apply_patch_manifest_in_ram(&unpacked, CameraModel::Kb588, "2.21", &bad_pre)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EPatchPreimageMismatch
    );

    // Base SHA / model mismatch.
    let mut bad_base = valid.clone();
    bad_base.base_unpacked_sha256 = sha256_hex(b"other");
    assert_eq!(
        apply_patch_manifest_in_ram(&unpacked, CameraModel::Kb588, "2.21", &bad_base)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EPatchBaseMismatch
    );
    assert_eq!(
        apply_patch_manifest_in_ram(&unpacked, CameraModel::Kb609, "1.71", &valid)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EPatchBaseMismatch
    );

    // Unknown partition & bad schema.
    let mut bad_part = valid.clone();
    bad_part.records[0].partition = "NOPE".to_owned();
    assert_eq!(
        apply_patch_manifest_in_ram(&unpacked, CameraModel::Kb588, "2.21", &bad_part)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EPatchInvalid
    );
    let mut bad_schema = valid.clone();
    bad_schema.schema = "gr-patch-manifest/v99".to_owned();
    assert_eq!(
        apply_patch_manifest_in_ram(&unpacked, CameraModel::Kb588, "2.21", &bad_schema)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EPatchInvalid
    );

    // Self-test reports 8/8 rejected.
    let probes = run_fence_self_test(&["BOOT".to_owned()]);
    assert_eq!(probes.len(), 8);
    assert!(probes.iter().all(|p| p.rejected));
}

#[test]
fn stage_a_pack_cleanup_readback_gates_and_diagnostics() {
    let report = synthetic_report_for(CameraModel::Kb636);
    let cfg = StageAConfig {
        focus_limiter: FocusLimiterPreset::Portrait05m3m,
        af_profile: HybridAfProfile::ZeroWobble,
        smart_snap_fallback: true,
        telemetry_af_trace: true,
        telemetry_wifi_probe: true,
        telemetry_power_log: false,
        opt_in_sd_pack: true,
    };
    let pack = build_stage_a_pack(&StageARequest {
        report: &report,
        backup: None,
        config: &cfg,
        include_stock_backup_on_sd: false,
        packed_bytes: None,
        created_at_utc: "2026-12-24T00:00:00Z",
    })
    .unwrap();
    assert!(pack.stock_backup_copy.is_none());
    assert!(pack
        .expected_files
        .iter()
        .all(|f| f.rel_path.starts_with("GR/")));
    assert!(!pack
        .expected_files
        .iter()
        .any(|f| is_root_firmware_filename(&f.rel_path)));

    let zip_bytes = build_stage_a_zip(&pack, None).unwrap();
    let entries = list_zip_entries(&zip_bytes).unwrap();
    assert_eq!(entries.len(), pack.expected_files.len());
    let mf_entry = entries
        .iter()
        .find(|e| e.name == "GR/manifest.json")
        .unwrap();
    let mf_raw = extract_zip_entry(&zip_bytes, mf_entry, 65536).unwrap();
    let mf: StageAManifest = serde_json::from_slice(&mf_raw).unwrap();
    assert_eq!(mf.schema, STAGE_A_MANIFEST_SCHEMA);
    assert!(!mf.writes_camera_flash);
    assert!(!mf.flash_install_enabled);
    assert!(!mf.contains_debug_tokens);
    let readme_entry = entries.iter().find(|e| e.name == "GR/README.txt").unwrap();
    let readme_raw = extract_zip_entry(&zip_bytes, readme_entry, 65536).unwrap();
    let readme_text = std::str::from_utf8(&readme_raw).unwrap();
    assert!(readme_text.contains("https://libimg.github.io/camera/"));

    // Dirty SD root detection.
    assert!(check_sd_root_clean(&["notes.txt".to_owned(), "R0001.DNG".to_owned()]).is_ok());
    assert_eq!(
        check_sd_root_clean(&["FWDC248B.BIN".to_owned()])
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ESdDirtyRoot
    );

    // Cleanup never touches DCIM or user files, and keeps GR_BACKUP unless asked.
    let sd_entries = vec![
        SdRootEntry {
            name: "DCIM".into(),
            is_dir: true,
        },
        SdRootEntry {
            name: "MISC".into(),
            is_dir: true,
        },
        SdRootEntry {
            name: "GR".into(),
            is_dir: true,
        },
        SdRootEntry {
            name: "GR_BACKUP".into(),
            is_dir: true,
        },
        SdRootEntry {
            name: "fwdc239b.bin".into(),
            is_dir: true,
        },
        SdRootEntry {
            name: "fwdc248b.bin".into(),
            is_dir: false,
        },
        SdRootEntry {
            name: "FWDC243B.BIN".into(),
            is_dir: false,
        },
        SdRootEntry {
            name: "fwdc_notes.txt".into(),
            is_dir: false,
        },
        SdRootEntry {
            name: "R0000001.DNG".into(),
            is_dir: false,
        },
        SdRootEntry {
            name: "../GR".into(),
            is_dir: true,
        },
    ];
    let keep = plan_sd_cleanup(&sd_entries, false);
    assert_eq!(keep.remove_dirs, vec!["GR"]);
    assert_eq!(keep.remove_files, vec!["FWDC243B.BIN", "fwdc248b.bin"]);
    assert_eq!(keep.preserved_count, 7);

    let drop_bak = plan_sd_cleanup(&sd_entries, true);
    assert_eq!(drop_bak.remove_dirs, vec!["GR", "GR_BACKUP"]);
    assert_eq!(drop_bak.preserved_count, 6);

    // Readback digest verification.
    let sha = sha256_hex(b"abc");
    assert!(verify_readback_digest("GR/a.txt", 3, &sha, 3, &sha).is_ok());
    assert_eq!(
        verify_readback_digest("GR/a.txt", 3, &sha, 3, &sha256_hex(b"abd"))
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ESdReadbackMismatch
    );
    assert_eq!(
        verify_readback_digest("GR/a.txt", 3, &sha, 4, &sha)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ESdReadbackMismatch
    );

    // Pre-flight gates: battery 79 fails, 80 passes G5, G6 always gated off.
    let low = evaluate_preflight_gates(&PreflightInput {
        firmware_verified: true,
        fence_verified: true,
        backup_verified: true,
        sd_readback_verified: true,
        battery_percent: 79,
        risk_acknowledged: true,
    });
    assert!(low.can_stage_trial);
    assert!(!low.g5_battery_and_risk_ok);
    assert!(!low.can_stage_flash);
    assert_eq!(low.blocking_code, DiagnosticErrorCode::EBatteryLow);

    let ready = evaluate_preflight_gates(&PreflightInput {
        firmware_verified: true,
        fence_verified: true,
        backup_verified: true,
        sd_readback_verified: true,
        battery_percent: 80,
        risk_acknowledged: true,
    });
    assert!(ready.g5_battery_and_risk_ok);
    assert!(!ready.g6_flash_install_enabled);
    assert!(!ready.can_stage_flash);
    assert_eq!(ready.blocking_code, DiagnosticErrorCode::EFlashInstallGated);

    // Diagnostics bundle strips arbitrary/PII strings & bounds URL length.
    let snap = DiagnosticsSnapshot {
        git_commit: "/Users/alice/secret".into(),
        selected_model: CameraModel::Kb588,
        current_step: "/home/alice/photos".into(),
        selected_mode: "stage_a_trial".into(),
        firmware_status: "verified".into(),
        backup_verified: true,
        sd_readback_verified: false,
        fs_access_available: true,
        os_family: "alice@example.com".into(),
        browser_family: "chrome".into(),
        last_error_code: DiagnosticErrorCode::EFwSha256Mismatch,
    };
    let bundle = build_diagnostics_bundle(
        &snap,
        IssueCategory::BugReport,
        "https://github.com/libimg/camera",
        true,
    )
    .unwrap();
    assert!(!bundle.text.contains("alice"));
    assert!(!bundle.text.contains("secret"));
    assert!(!bundle.github_url.contains("alice"));
    assert!(bundle
        .github_url
        .starts_with("https://github.com/libimg/camera/issues/new?"));
    assert!(bundle.github_url.len() <= MAX_GITHUB_ISSUE_URL_BYTES);
    assert!(build_diagnostics_bundle(
        &snap,
        IssueCategory::GeneralFeedback,
        "http://example.com/evil",
        false,
    )
    .is_err());

    // Flash build rejects missing backup.
    let err = request_flash_build(&FlashBuildRequest {
        unpacked: &[],
        report: &report,
        manifest: &PatchManifest::identity_for(&report),
        backup: None,
        battery_percent: 100,
        risk_acknowledged: true,
    })
    .unwrap_err();
    assert_eq!(err.diagnostic_code(), DiagnosticErrorCode::EBackupRequired);
}

fn find_real_fw_root() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("GR_FW_ROOT") {
        let pb = PathBuf::from(p);
        if pb.join("gr3_v221.zip").is_file() {
            return Some(pb);
        }
    }
    if let Ok(p) = std::env::var("GR_FW_DIR") {
        let pb = PathBuf::from(p);
        if pb.join("gr3_v221.zip").is_file() {
            return Some(pb);
        }
        if let Some(parent) = pb.parent() {
            if parent.join("gr3_v221.zip").is_file() {
                return Some(parent.to_path_buf());
            }
        }
    }
    None
}

#[test]
fn real_official_firmware_zip_bin_tamper_backup_and_flash_gate() {
    let Some(root) = find_real_fw_root() else {
        eprintln!("SKIP: GR_FW_DIR / GR_FW_ROOT not set (no official firmware archives)");
        return;
    };

    let cases = [
        (
            CameraModel::Kb588,
            "gr3_v221.zip",
            "gr3/fwdc239b.bin",
            "unpacked/gr3_full.bin",
            14,
            8,
        ),
        (
            CameraModel::Kb609,
            "gr3x_v171.zip",
            "gr3x/fwdc243b.bin",
            "unpacked/gr3x_full.bin",
            14,
            8,
        ),
        (
            CameraModel::Kb636,
            "gr4_v121.zip",
            "gr4/fwdc248b.bin",
            "unpacked/gr4_full.bin",
            13,
            7,
        ),
    ];

    for (model, zip_rel, bin_rel, unp_rel, part_count, fenced_count) in cases {
        let zip_bytes = fs::read(root.join(zip_rel)).unwrap();
        let vz = verify_firmware_input(&zip_bytes, Some(zip_rel), Some(model)).unwrap();
        assert_eq!(vz.report.input_kind, FirmwareInputKind::OfficialZip);
        assert_eq!(vz.report.partitions.len(), part_count);
        assert_eq!(vz.report.fence.present_fenced_tags.len(), fenced_count);
        assert!(vz.report.fence.all_present_verified);
        assert!(!serde_json::to_string(&vz.report)
            .unwrap()
            .contains("load_va"));

        let bin_bytes = fs::read(root.join(bin_rel)).unwrap();
        assert_eq!(vz.packed_bytes.as_deref(), Some(bin_bytes.as_slice()));

        let unp_path = root.join(unp_rel);
        if Path::new(&unp_path).is_file() {
            let unp_bytes = fs::read(&unp_path).unwrap();
            assert_eq!(vz.unpacked_bytes, unp_bytes);
        }

        // 1-bit flips in official .zip (byte 0 and middle) -> E_FW_SHA256_MISMATCH.
        for off in [0usize, zip_bytes.len() / 2] {
            let mut bad_zip = zip_bytes.clone();
            bad_zip[off] ^= 1;
            assert_eq!(
                verify_firmware_input(&bad_zip, Some(zip_rel), Some(model))
                    .unwrap_err()
                    .diagnostic_code(),
                DiagnosticErrorCode::EFwSha256Mismatch,
                "{zip_rel} flip at {off}"
            );
        }

        // 1-bit flips in packed fwdc*.bin (byte 0, version byte, middle, last byte).
        for off in [0usize, 0x38, bin_bytes.len() / 2, bin_bytes.len() - 1] {
            let mut bad_bin = bin_bytes.clone();
            bad_bin[off] ^= 1;
            assert_eq!(
                verify_firmware_input(&bad_bin, Some(bin_rel), Some(model))
                    .unwrap_err()
                    .diagnostic_code(),
                DiagnosticErrorCode::EFwSha256Mismatch,
                "{bin_rel} flip at {off}"
            );
        }

        // 1-bit flip in unpacked stream -> E_PART_SUM32_MISMATCH or E_FW_SHA256_MISMATCH.
        let mut bad_unp = vz.unpacked_bytes.clone();
        let mid = bad_unp.len() / 2;
        bad_unp[mid] ^= 1;
        let code = verify_firmware_input(&bad_unp, Some(unp_rel), Some(model))
            .unwrap_err()
            .diagnostic_code();
        assert!(
            matches!(
                code,
                DiagnosticErrorCode::EPartSum32Mismatch | DiagnosticErrorCode::EFwSha256Mismatch
            ),
            "{unp_rel} flip gave {code}"
        );

        // Full backup ZIP + verify + flash-gate check on GR III.
        if model == CameraModel::Kb588 {
            let (bak_zip, receipt) =
                build_stock_backup_zip(&vz.report, &bin_bytes, "2026-12-24T00:00:00Z").unwrap();
            let (rec2, extracted) = verify_stock_backup_zip(&bak_zip, Some(model)).unwrap();
            assert_eq!(rec2.manifest_sha256, receipt.manifest_sha256);
            assert_eq!(extracted, bin_bytes);

            // Tampered backup manifest rejected.
            let tampered_bak = write_store_zip(&[
                (BACKUP_MANIFEST_FILENAME, b"{\"schema\":\"bad\"}"),
                ("fwdc239b.bin", &bin_bytes),
            ])
            .unwrap();
            assert_eq!(
                verify_stock_backup_zip(&tampered_bak, Some(model))
                    .unwrap_err()
                    .diagnostic_code(),
                DiagnosticErrorCode::EBackupInvalid
            );

            // Flash gate still fails closed even with valid backup, 100% battery, and ack.
            let manifest = PatchManifest::identity_for(&vz.report);
            let err_low = request_flash_build(&FlashBuildRequest {
                unpacked: &vz.unpacked_bytes,
                report: &vz.report,
                manifest: &manifest,
                backup: Some(&receipt),
                battery_percent: 79,
                risk_acknowledged: true,
            })
            .unwrap_err();
            assert_eq!(err_low.diagnostic_code(), DiagnosticErrorCode::EBatteryLow);

            let err_ack = request_flash_build(&FlashBuildRequest {
                unpacked: &vz.unpacked_bytes,
                report: &vz.report,
                manifest: &manifest,
                backup: Some(&receipt),
                battery_percent: 100,
                risk_acknowledged: false,
            })
            .unwrap_err();
            assert_eq!(
                err_ack.diagnostic_code(),
                DiagnosticErrorCode::ERiskAckRequired
            );

            let err_gated = request_flash_build(&FlashBuildRequest {
                unpacked: &vz.unpacked_bytes,
                report: &vz.report,
                manifest: &manifest,
                backup: Some(&receipt),
                battery_percent: 100,
                risk_acknowledged: true,
            })
            .unwrap_err();
            assert_eq!(
                err_gated.diagnostic_code(),
                DiagnosticErrorCode::EFlashInstallGated
            );
        }

        // Cross-model mismatch.
        let other = match model {
            CameraModel::Kb588 => CameraModel::Kb609,
            CameraModel::Kb609 => CameraModel::Kb636,
            CameraModel::Kb636 => CameraModel::Kb588,
        };
        assert_eq!(
            verify_firmware_input(&bin_bytes, Some(bin_rel), Some(other))
                .unwrap_err()
                .diagnostic_code(),
            DiagnosticErrorCode::EFwModelMismatch
        );

        println!(
            "REAL_FW_OK: {} ({}) {} parts, {}/8 fenced, zip+bin+unpacked+tamper verified",
            vz.report.display_name, vz.report.version, part_count, fenced_count
        );
    }
}
