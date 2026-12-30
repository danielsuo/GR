//! Hermetic behavioral tests for read-only Fujifilm X `.DAT` body (`type=4/6/8`)
//! and raw plaintext Fujinon XF/XC lens (`type=4/5`) container inspection.
//!
//! Every fixture is 100% synthesized in memory — zero proprietary firmware
//! bytes, zero vendor keys, and zero real signatures.

use flate2::write::GzEncoder;
use flate2::Compression;
use gr_fw::targets::fujifilm_x::{
    detect_package_kind_from_bytes, infer_fujifilm_target_from_filename,
    parse_fujifilm_dat_container, FujifilmContainerReport, FujifilmEncryptionStatus,
    FujifilmHighEntropyOrigin, FujifilmIntegrityStatus, FujifilmLensMcuClass, FujifilmPackageKind,
    FujifilmPackageSummary, FujifilmPayloadTransform, FujifilmSignatureStatus,
    FUJIFILM_COMMON_HEADER_LEN, FUJIFILM_DER_SIG_MAX_LEN, FUJIFILM_HIGH_ENTROPY_WINDOW_BYTES,
    FUJIFILM_LENS_FW_BASE, FUJIFILM_LENS_INNER_HEADER_LEN, FUJIFILM_LENS_OUTER_BASE,
    FUJIFILM_METHOD4_HEADER_LEN, FUJIFILM_METHOD4_ID, FUJIFILM_METHOD4_PAGE_SIZE,
    FUJIFILM_MODEL_SLOT_COUNT, FUJIFILM_MODEL_TABLE_LEN, FUJIFILM_MODEL_TABLE_OFFSET,
    FUJIFILM_TYPE4_BODY_BASE, FUJIFILM_TYPE6_BODY_BASE, FUJIFILM_TYPE8_BODY_BASE,
};
use gr_fw::{
    gate_target_capability_for_input, inspect_firmware_bytes, write_store_zip, CameraTargetId,
    DiagnosticErrorCode, InspectionStatus, InstallerError, MultiCameraInspection, SupportTier,
    TargetCapability, TargetKind, VendorId, VendorInspectionDetail,
};
use std::io::Write;

fn put_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn ones_comp_sum(plain: &[u8]) -> u32 {
    let sum: u64 = plain.iter().map(|&b| u64::from(b)).sum();
    !(sum as u32)
}

fn write_body_model_ids(buf: &mut [u8], ids: &[&str]) {
    assert!(ids.len() <= FUJIFILM_MODEL_SLOT_COUNT);
    let mut encoded = String::with_capacity(FUJIFILM_MODEL_TABLE_LEN);
    for slot in 0..FUJIFILM_MODEL_SLOT_COUNT {
        let id = ids.get(slot).copied().unwrap_or("00000000");
        assert_eq!(id.len(), 8);
        encoded.push_str(&hex::encode(id.as_bytes()));
    }
    let dst = &mut buf
        [FUJIFILM_MODEL_TABLE_OFFSET..FUJIFILM_MODEL_TABLE_OFFSET + FUJIFILM_MODEL_TABLE_LEN];
    dst.copy_from_slice(encoded.as_bytes());
}

fn write_lens_model_id(buf: &mut [u8], id: &str) {
    assert!((1..=8).contains(&id.len()));
    let mut encoded = hex::encode(id.as_bytes());
    let empty_hex = hex::encode(b"00000000");
    for _ in 0..(FUJIFILM_MODEL_SLOT_COUNT - 1) {
        encoded.push_str(&empty_hex);
    }
    let dst = &mut buf
        [FUJIFILM_MODEL_TABLE_OFFSET..FUJIFILM_MODEL_TABLE_OFFSET + FUJIFILM_MODEL_TABLE_LEN];
    dst.fill(0);
    dst[..encoded.len()].copy_from_slice(encoded.as_bytes());
}

/// Builds a synthetic plaintext Method-4 LZ77 stream containing literal chunks
/// and one overlapping back-reference (if `with_backref` is true).
fn build_method4_stream(literal_data: &[u8], with_backref: bool) -> (Vec<u8>, usize) {
    let mut tokens = Vec::new();
    let mut unpacked = 0usize;
    for chunk in literal_data.chunks(127) {
        tokens.push(chunk.len() as u8);
        tokens.extend_from_slice(chunk);
        unpacked += chunk.len();
    }
    if with_backref && unpacked >= 4 {
        // dist = 4, len = 10 (overlapping copy)
        let dist: u16 = 4;
        let len: u8 = 10;
        tokens.push(0x80 | ((dist >> 4) as u8));
        tokens.push(((dist & 0x0f) as u8) << 4 | len);
        unpacked += usize::from(len);
    }
    let packed = FUJIFILM_METHOD4_HEADER_LEN + tokens.len();
    let pages = packed.div_ceil(FUJIFILM_METHOD4_PAGE_SIZE as usize) as u32;
    let mut out = vec![0u8; FUJIFILM_METHOD4_HEADER_LEN];
    put_u32(&mut out, 0, unpacked as u32);
    put_u32(&mut out, 4, packed as u32);
    put_u32(&mut out, 8, pages);
    put_u32(&mut out, 12, FUJIFILM_METHOD4_PAGE_SIZE);
    put_u32(&mut out, 16, FUJIFILM_METHOD4_ID);
    out.extend_from_slice(&tokens);
    (out, unpacked)
}

/// Builds a synthetic canonical ASN.1 DER `SEQUENCE { INTEGER(r), INTEGER(s) }`.
fn build_der_sig(r: &[u8], s: &[u8]) -> Vec<u8> {
    let seq_len = 2 + r.len() + 2 + s.len();
    let mut out = Vec::with_capacity(2 + seq_len);
    out.push(0x30);
    out.push(seq_len as u8);
    out.push(0x02);
    out.push(r.len() as u8);
    out.extend_from_slice(r);
    out.push(0x02);
    out.push(s.len() as u8);
    out.extend_from_slice(s);
    out
}

fn synth_der_sig_72() -> Vec<u8> {
    let mut r = vec![0x11u8; 33];
    r[0] = 0x00;
    r[1] = 0x81;
    let mut s = vec![0x22u8; 33];
    s[0] = 0x00;
    s[1] = 0x9a;
    let sig = build_der_sig(&r, &s);
    assert_eq!(sig.len(), FUJIFILM_DER_SIG_MAX_LEN);
    sig
}

fn build_type4_body(
    model_ids: &[&str],
    ver_bcd: (u32, u32),
    image_plain: &[u8],
    seg_a: Option<&[u8]>,
    seg_b: Option<&[u8]>,
) -> Vec<u8> {
    let mut buf = vec![0u8; FUJIFILM_TYPE4_BODY_BASE];
    put_u32(&mut buf, 0, 4);
    write_body_model_ids(&mut buf, model_ids);
    put_u32(&mut buf, 0x204, ver_bcd.0);
    put_u32(&mut buf, 0x208, ver_bcd.1);
    put_u32(&mut buf, 0x20c, ones_comp_sum(image_plain));
    put_u32(&mut buf, 0x210, 1);
    put_u32(&mut buf, 0x23c, 0);
    put_u32(&mut buf, 0x240, image_plain.len() as u32);
    buf.extend(image_plain.iter().map(|&b| !b));

    let write_opt = |buf: &mut Vec<u8>, off_at: usize, data: Option<&[u8]>| match data {
        Some(d) => {
            let rel = (buf.len() - FUJIFILM_TYPE4_BODY_BASE) as u32;
            put_u32(buf, off_at, rel);
            put_u32(buf, off_at + 4, d.len() as u32);
            put_u32(buf, off_at + 8, ones_comp_sum(d));
            buf.extend_from_slice(d);
        }
        None => {
            put_u32(buf, off_at, 0xffff_ffff);
            put_u32(buf, off_at + 4, 0);
            put_u32(buf, off_at + 8, 0xffff_ffff);
        }
    };
    write_opt(&mut buf, 0x244, seg_a);
    write_opt(&mut buf, 0x250, seg_b);
    buf
}

struct Body68Spec<'a> {
    container_type: u32,
    model_ids: &'a [&'a str],
    ver_bcd: (u32, u32),
    image_plain: &'a [u8],
    table_plain: &'a [u8],
    seg_a: Option<&'a [u8]>,
    seg_b: Option<&'a [u8]>,
    trailer_plain: Option<&'a [u8]>,
    eof_sig: &'a [u8],
}

fn build_type6_or_8_body(spec: Body68Spec<'_>) -> Vec<u8> {
    let (base, shift) = match spec.container_type {
        6 => (FUJIFILM_TYPE6_BODY_BASE, 0usize),
        8 => (FUJIFILM_TYPE8_BODY_BASE, 8usize),
        other => panic!("unexpected type {other}"),
    };
    let mut buf = vec![0u8; base];
    put_u32(&mut buf, 0, spec.container_type);
    write_body_model_ids(&mut buf, spec.model_ids);
    put_u32(&mut buf, 0x204, spec.ver_bcd.0);
    put_u32(&mut buf, 0x208, spec.ver_bcd.1);
    if spec.container_type == 8 {
        put_u32(&mut buf, 0x20c, 1);
        put_u32(&mut buf, 0x210, 5);
    }
    put_u32(&mut buf, 0x20c + shift, ones_comp_sum(spec.image_plain));
    put_u32(&mut buf, 0x210 + shift, ones_comp_sum(spec.table_plain));
    put_u32(&mut buf, 0x214 + shift, 0xffff_ffff);
    put_u32(&mut buf, 0x218 + shift, 1);
    put_u32(&mut buf, 0x244 + shift, 0);
    put_u32(&mut buf, 0x248 + shift, spec.image_plain.len() as u32);
    put_u32(&mut buf, 0x24c + shift, spec.image_plain.len() as u32);
    put_u32(&mut buf, 0x250 + shift, spec.table_plain.len() as u32);

    buf.extend(spec.image_plain.iter().map(|&b| !b));
    buf.extend(spec.table_plain.iter().map(|&b| !b));

    for (off_at, data) in [(0x25c + shift, spec.seg_a), (0x268 + shift, spec.seg_b)] {
        match data {
            Some(d) => {
                let rel = (buf.len() - base) as u32;
                put_u32(&mut buf, off_at, rel);
                put_u32(&mut buf, off_at + 4, d.len() as u32);
                put_u32(&mut buf, off_at + 8, ones_comp_sum(d));
                buf.extend_from_slice(d);
            }
            None => {
                put_u32(&mut buf, off_at, 0xffff_ffff);
                put_u32(&mut buf, off_at + 4, 0);
                put_u32(&mut buf, off_at + 8, 0);
            }
        }
    }

    match spec.trailer_plain {
        Some(t) => {
            let rel = (buf.len() - base) as u32;
            put_u32(&mut buf, 0x21c + shift, ones_comp_sum(t));
            put_u32(&mut buf, 0x220 + shift, rel);
            put_u32(&mut buf, 0x224 + shift, t.len() as u32);
            buf.extend(t.iter().map(|&b| !b));
        }
        None => {
            put_u32(&mut buf, 0x21c + shift, 0xffff_ffff);
            put_u32(&mut buf, 0x220 + shift, 0xffff_ffff);
            put_u32(&mut buf, 0x224 + shift, 0);
        }
    }

    buf.extend_from_slice(spec.eof_sig);
    buf
}

struct LensSpec<'a> {
    container_type: u32,
    subkind: u32,
    model_id: &'a str,
    inner_tag: &'a str,
    ver_bcd: (u32, u32),
    flash_base: u32,
    fw_plain: &'a [u8],
    seg_a: Option<&'a [u8]>,
}

fn build_lens_dat(spec: LensSpec<'_>) -> Vec<u8> {
    let mut buf = vec![0u8; FUJIFILM_LENS_FW_BASE];
    put_u32(&mut buf, 0, spec.container_type);
    write_lens_model_id(&mut buf, spec.model_id);
    put_u32(&mut buf, 0x204, spec.ver_bcd.0);
    put_u32(&mut buf, 0x208, spec.ver_bcd.1);
    let fw_cksum = ones_comp_sum(spec.fw_plain);
    put_u32(&mut buf, 0x20c, fw_cksum);
    put_u32(&mut buf, 0x210, spec.subkind);
    put_u32(&mut buf, 0x23c, 0);
    put_u32(
        &mut buf,
        0x240,
        (FUJIFILM_LENS_INNER_HEADER_LEN + spec.fw_plain.len()) as u32,
    );
    put_u32(&mut buf, 0x250, 0xffff_ffff);
    put_u32(&mut buf, 0x254, 0);
    put_u32(&mut buf, 0x258, 0);

    put_u32(
        &mut buf,
        0x25c,
        if spec.container_type == 5 { 0x3c } else { 0x02 },
    );
    let tag_bytes = spec.inner_tag.as_bytes();
    assert!(tag_bytes.len() <= 12);
    buf[0x260..0x260 + tag_bytes.len()].copy_from_slice(tag_bytes);
    put_u32(&mut buf, 0x270, spec.fw_plain.len() as u32);
    put_u32(&mut buf, 0x274, fw_cksum);
    put_u32(&mut buf, 0x278, spec.flash_base);

    buf.extend_from_slice(spec.fw_plain);
    match spec.seg_a {
        Some(d) => {
            let rel = (buf.len() - FUJIFILM_LENS_OUTER_BASE) as u32;
            put_u32(&mut buf, 0x244, rel);
            put_u32(&mut buf, 0x248, d.len() as u32);
            put_u32(&mut buf, 0x24c, ones_comp_sum(d));
            buf.extend_from_slice(d);
        }
        None => {
            put_u32(&mut buf, 0x244, 0xffff_ffff);
            put_u32(&mut buf, 0x248, 0);
            put_u32(&mut buf, 0x24c, 0);
        }
    }
    buf
}

fn unwrap_fuji(rep: &MultiCameraInspection) -> &FujifilmPackageSummary {
    match &rep.detail {
        VendorInspectionDetail::FujifilmX(f) => f,
        other => panic!("expected FujifilmX detail, got {other:?}"),
    }
}

#[test]
fn filename_classification_handles_shared_xfup_and_rejects_ambiguous_xf23() {
    // Official XFUP####.DAT prefix is shared by XF and XC lenses.
    assert_eq!(
        FujifilmPackageKind::from_filename("XFUP0029.DAT"),
        Some(FujifilmPackageKind::XMountLensDat)
    );
    assert_eq!(
        FujifilmPackageKind::from_filename("xfup0066.dat"),
        Some(FujifilmPackageKind::XMountLensDat)
    );
    // Legacy non-XFUP XF/XC/GF/body prefixes remain intact.
    assert_eq!(
        FujifilmPackageKind::from_filename("xf000023.dat"),
        Some(FujifilmPackageKind::XfLensDat)
    );
    assert_eq!(
        FujifilmPackageKind::from_filename("XC1545.DAT"),
        Some(FujifilmPackageKind::XcLensDat)
    );
    assert_eq!(
        FujifilmPackageKind::from_filename("FWUP0037.DAT"),
        Some(FujifilmPackageKind::BodyFpUpdateDat)
    );

    // Headerless XFUP0029.DAT is accepted for BOTH XC and XF lens targets, rejected for bodies.
    let opaque = [0x42u8; 64];
    assert!(
        inspect_firmware_bytes(Some("fujifilm-xc15-45"), Some("XFUP0029.DAT"), &opaque).is_ok()
    );
    assert!(inspect_firmware_bytes(Some("fujifilm-xf23f2"), Some("XFUP0029.DAT"), &opaque).is_ok());
    assert_eq!(
        inspect_firmware_bytes(Some("fujifilm-x100vi"), Some("XFUP0029.DAT"), &opaque)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ETargetMismatch
    );

    // Exact XF 23mm f/2 matches in both XfLensDat and GenericDat/Body arms.
    for good in [
        "xf23f2.dat",
        "xf23mmf2_r_wr.DAT",
        "xf-23-f2.dat",
        "xf_23_f2.0.dat",
        "custom_xf23f2_100.dat",
        "fwup_xf23mmf2.dat",
        "xfup_xf23f2.dat",
    ] {
        assert_eq!(
            infer_fujifilm_target_from_filename(good),
            Some(CameraTargetId::FujifilmXf23f2),
            "expected FujifilmXf23f2 for {good}"
        );
    }

    // Ambiguous bare xf23 and sibling f/1.4 & f/2.8 lenses MUST NOT match FujifilmXf23f2.
    for bad in [
        "xf23f14_101_XFUP0011.DAT",
        "xf23f28_110_XFUP0076.DAT",
        "xf23mmf14.dat",
        "xf23mmf28.dat",
        "xf23f2.8.dat",
        "xf23.dat",
        "xf_23_100.dat",
        "custom_xf23f14.dat",
        "custom_xf23f28.dat",
        "custom_xf23.dat",
        "fwup_xf23f28.dat",
        "x100vii_100.dat",
        "xc15_50.dat",
        "XFUP0029.DAT",
    ] {
        assert_eq!(
            infer_fujifilm_target_from_filename(bad),
            None,
            "unexpected match for {bad}"
        );
    }

    for xc in [
        "XC1545.DAT",
        "xc15_45_XFUP0029.DAT",
        "xc-15-45.dat",
        "backup_xc15-45_v112.dat",
    ] {
        assert_eq!(
            infer_fujifilm_target_from_filename(xc),
            Some(CameraTargetId::FujifilmXc1545),
            "expected FujifilmXc1545 for {xc}"
        );
    }
    assert_eq!(
        infer_fujifilm_target_from_filename("x100vi_131_FPUPDATE.DAT"),
        Some(CameraTargetId::FujifilmX100vi)
    );
    assert_eq!(
        infer_fujifilm_target_from_filename("xt30iii_110_FWUP0037.DAT"),
        Some(CameraTargetId::FujifilmXt30iii)
    );
}

#[test]
fn filename_agnostic_plaintext_xc_and_xf_lens_detection_and_checksums() {
    let fw_plain = b"SYNTH_CORTEX_M_LENS_FW_PLAINTEXT".repeat(32);
    let xc_bytes = build_lens_dat(LensSpec {
        container_type: 5,
        subkind: 4,
        model_id: "LX226A",
        inner_tag: "LX226A",
        ver_bcd: (0x01, 0x12),
        flash_base: 0x0800_0000,
        fw_plain: &fw_plain,
        seg_a: Some(b"META_XC"),
    });

    // Works identically under XFUP0029.DAT, FWUP0017.DAT, XC1545.DAT, FPUPDATE.DAT, or None.
    for name in [
        Some("XFUP0029.DAT"),
        Some("FWUP0017.DAT"),
        Some("XC1545.DAT"),
        Some("FPUPDATE.DAT"),
        None,
    ] {
        let rep = inspect_firmware_bytes(None, name, &xc_bytes).expect("xc inspect");
        assert_eq!(rep.vendor, VendorId::Fujifilm);
        assert_eq!(rep.target_id, Some(CameraTargetId::FujifilmXc1545));
        assert_eq!(rep.target_kind, Some(TargetKind::InterchangeableLens));
        assert_eq!(
            rep.status,
            InspectionStatus::ReadOnlyContainerChecksumVerified
        );
        assert_eq!(rep.format_classification, "fujifilm_lens_dat_type5");
        assert_eq!(rep.safety.support_tier, SupportTier::TetherAndSimOnly);
        assert!(!rep.safety.flash_write_allowed);
        assert!(!rep.safety.trial_staging_allowed);
        let detail = unwrap_fuji(&rep);
        assert_eq!(detail.package_kind, FujifilmPackageKind::XcLensDat);
        assert_eq!(
            detail.integrity_status,
            FujifilmIntegrityStatus::OnesComplementChecksumsVerifiedReadOnly
        );
        assert!(!detail.header_offsets_assumed);
        match detail.container.as_ref().expect("container") {
            FujifilmContainerReport::DatLens(lens) => {
                assert_eq!(lens.mcu_class, FujifilmLensMcuClass::ArmCortexM);
                assert_eq!(lens.model_ids, vec!["LX226A"]);
                assert_eq!(lens.inner_model_tag, "LX226A");
                assert_eq!(lens.version_display, "1.12");
                assert_eq!(lens.flash_base, 0x0800_0000);
                assert!(lens.inner_checksum_matches_outer);
                assert_eq!(
                    lens.payload_transform,
                    FujifilmPayloadTransform::RawPlaintext
                );
                assert!(!lens.signed);
                assert!(lens.whole_payload_unencrypted);
                assert_eq!(
                    lens.encryption_status,
                    FujifilmEncryptionStatus::Unencrypted
                );
                assert_eq!(lens.signature_status, FujifilmSignatureStatus::Unsigned);
                assert_eq!(lens.checksums_verified, 2);
                assert!(lens
                    .segments
                    .iter()
                    .all(|s| !s.inverted_xor_ff && s.verified));
            }
            other => panic!("expected DatLens, got {other:?}"),
        }
    }

    // Explicit --target fujifilm-xc15-45 succeeds even for XFUP0029.DAT & FWUP0017.DAT;
    // wrong targets fail closed with ETargetMismatch.
    assert!(
        inspect_firmware_bytes(Some("fujifilm-xc15-45"), Some("XFUP0029.DAT"), &xc_bytes).is_ok()
    );
    assert!(
        inspect_firmware_bytes(Some("fujifilm-xc15-45"), Some("FWUP0017.DAT"), &xc_bytes).is_ok()
    );
    for wrong in ["fujifilm-xf23f2", "fujifilm-x100vi", "fujifilm-x-t30-iii"] {
        assert_eq!(
            inspect_firmware_bytes(Some(wrong), Some("XFUP0029.DAT"), &xc_bytes)
                .unwrap_err()
                .diagnostic_code(),
            DiagnosticErrorCode::ETargetMismatch
        );
    }

    // Capability gating uses the header target (fujifilm-xc15-45) even for XFUP0029.DAT.
    assert_eq!(
        gate_target_capability_for_input(
            None,
            Some("XFUP0029.DAT"),
            &xc_bytes,
            TargetCapability::SdRamTrialPack
        ),
        Err(InstallerError::UnsupportedForTarget {
            target: CameraTargetId::FujifilmXc1545,
            tier: SupportTier::TetherAndSimOnly,
            capability: TargetCapability::SdRamTrialPack,
        })
    );

    // Gen-1 type=4 XF 35mm f/2 (LX223A) with non-zero 0x26c..0x270 word, named FWUP0017.DAT.
    let mut xf35 = build_lens_dat(LensSpec {
        container_type: 4,
        subkind: 2,
        model_id: "LX223A",
        inner_tag: "LX223A  s3 ",
        ver_bcd: (0x01, 0x01),
        flash_base: 0xfffa_0000,
        fw_plain: b"GEN1_LENS_IMAGE",
        seg_a: Some(b"A"),
    });
    put_u32(&mut xf35, 0x26c, 0x0000_031f);
    let rep35 = inspect_firmware_bytes(None, Some("FWUP0017.DAT"), &xf35).expect("xf35");
    assert_eq!(rep35.target_id, None);
    assert_eq!(rep35.target_kind, Some(TargetKind::InterchangeableLens));
    assert_eq!(
        unwrap_fuji(&rep35).package_kind,
        FujifilmPackageKind::XfLensDat
    );
    match unwrap_fuji(&rep35).container.as_ref().unwrap() {
        FujifilmContainerReport::DatLens(lens) => {
            assert_eq!(lens.mcu_class, FujifilmLensMcuClass::Gen1UnconfirmedIsa);
            assert_eq!(lens.known_lens_name.as_deref(), Some("XF 35mm f/2 R WR"));
            assert_eq!(lens.inner_model_tag, "LX223A  s3");
            assert_eq!(lens.version_display, "1.01");
        }
        other => panic!("expected DatLens, got {other:?}"),
    }

    // 7-char XC lens ID (LX211A3) and unknown lens ID ending in '0' (LX9900) preserved intact.
    let xc1650 = build_lens_dat(LensSpec {
        container_type: 5,
        subkind: 4,
        model_id: "LX211A3",
        inner_tag: "LX211A3",
        ver_bcd: (0x01, 0x13),
        flash_base: 0,
        fw_plain: b"XC1650",
        seg_a: None,
    });
    assert_eq!(
        detect_package_kind_from_bytes(&xc1650),
        Some(FujifilmPackageKind::XcLensDat)
    );

    let unknown_lens = build_lens_dat(LensSpec {
        container_type: 5,
        subkind: 4,
        model_id: "LX9900",
        inner_tag: "LX9900",
        ver_bcd: (0x01, 0x00),
        flash_base: 0,
        fw_plain: b"UNKNOWN_LENS",
        seg_a: None,
    });
    let rep_unk = inspect_firmware_bytes(None, Some("FWUP0017.DAT"), &unknown_lens).unwrap();
    assert_eq!(
        unwrap_fuji(&rep_unk).package_kind,
        FujifilmPackageKind::XMountLensDat
    );
    match unwrap_fuji(&rep_unk).container.as_ref().unwrap() {
        FujifilmContainerReport::DatLens(lens) => assert_eq!(lens.model_ids, vec!["LX9900"]),
        other => panic!("expected DatLens, got {other:?}"),
    }

    // Tampered lens byte fails checksum; inner checksum mismatch is surfaced.
    let mut bad_xc = xc_bytes.clone();
    bad_xc[FUJIFILM_LENS_FW_BASE + 5] ^= 0x01;
    assert_eq!(
        parse_fujifilm_dat_container(&bad_xc)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EPartSum32Mismatch
    );
    let mut bad_mirror = xc_bytes.clone();
    put_u32(&mut bad_mirror, 0x274, 0xdead_beef);
    match parse_fujifilm_dat_container(&bad_mirror).unwrap() {
        FujifilmContainerReport::DatLens(lens) => assert!(!lens.inner_checksum_matches_outer),
        other => panic!("expected DatLens, got {other:?}"),
    }

    // Single-entry ZIP containing XFUP0029.DAT works; multi-entry ZIP fails closed.
    let zip = write_store_zip(&[("XFUP0029.DAT", &xc_bytes)]).unwrap();
    let zrep = inspect_firmware_bytes(None, Some("xc.zip"), &zip).unwrap();
    assert_eq!(zrep.target_id, Some(CameraTargetId::FujifilmXc1545));
    let multi =
        write_store_zip(&[("XFUP0029.DAT", &xc_bytes), ("XFUP0036.DAT", &xc_bytes)]).unwrap();
    assert_eq!(
        inspect_firmware_bytes(None, Some("xc_multi.zip"), &multi)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwZipInvalid
    );
}

#[test]
fn parses_type4_type6_and_type8_bodies_with_xor_ff_and_method4_lz77() {
    let (m4, m4_unpacked) = build_method4_stream(b"FUJI_SYNTH_METHOD4_PAYLOAD_0123456789", true);
    let mut image_plain = vec![0u8; 64];
    let m4_rel = image_plain.len();
    image_plain.extend_from_slice(&m4);
    image_plain.extend(core::iter::repeat_n(0x41u8, 64));

    // type=4 body (X100F, 3/3 checksums, unsigned).
    let t4 = build_type4_body(
        &["00052271", "00052272"],
        (0x02, 0x12),
        &image_plain,
        Some(b"SEG_A"),
        Some(b"SEG_B"),
    );
    let r4 = inspect_firmware_bytes(None, Some("RANDOM_NAME.DAT"), &t4).expect("t4");
    assert_eq!(r4.target_id, None);
    assert_eq!(r4.target_kind, Some(TargetKind::FixedLensBody));
    assert_eq!(r4.format_classification, "fujifilm_body_dat_type4");
    match unwrap_fuji(&r4).container.as_ref().unwrap() {
        FujifilmContainerReport::DatBody(b) => {
            assert_eq!(b.container_type, 4);
            assert_eq!(b.known_model_label.as_deref(), Some("X100F"));
            assert_eq!(b.version_display, "2.12");
            assert_eq!(
                b.payload_transform,
                FujifilmPayloadTransform::BitwiseNotXorFf
            );
            assert!(!b.signed);
            assert!(b.whole_payload_unencrypted);
            assert_eq!(b.signature_status, FujifilmSignatureStatus::Unsigned);
            assert!(b.signature_trailer.is_none());
            assert_eq!(b.checksums_verified, 3);
            assert_eq!(b.method4_stream_count, 1);
            assert_eq!(b.method4_streams[0].rel_offset, m4_rel);
            assert_eq!(b.method4_streams[0].packed_bytes, m4.len());
            assert_eq!(b.method4_streams[0].unpacked_bytes, m4_unpacked);
            assert_eq!(b.method4_streams[0].pages, 1);
        }
        other => panic!("expected DatBody, got {other:?}"),
    }

    // type=6 body (X100V, 5/5 checksums including inverted trailer).
    let t6 = build_type6_or_8_body(Body68Spec {
        container_type: 6,
        model_ids: &["00055801"],
        ver_bcd: (0x03, 0x01),
        image_plain: &image_plain,
        table_plain: b"TABLE_DATA_1234",
        seg_a: Some(b"SA"),
        seg_b: Some(b"SB"),
        trailer_plain: Some(b"TRAILER_INV"),
        eof_sig: &[],
    });
    match parse_fujifilm_dat_container(&t6).expect("t6") {
        FujifilmContainerReport::DatBody(b) => {
            assert_eq!(b.container_type, 6);
            assert_eq!(b.known_model_label.as_deref(), Some("X100V"));
            assert_eq!(b.version_display, "3.01");
            assert_eq!(b.checksums_verified, 5);
            assert!(!b.signed);
            assert_eq!(b.method4_stream_count, 1);
        }
        other => panic!("expected DatBody, got {other:?}"),
    }

    // type=6 with 0xffffffff/0xffffffff absent trailer sentinel (as in X-T30 II).
    let mut t6_no_trl = build_type6_or_8_body(Body68Spec {
        container_type: 6,
        model_ids: &["00056801"],
        ver_bcd: (0x02, 0x04),
        image_plain: &image_plain,
        table_plain: b"TBL",
        seg_a: Some(b"SA"),
        seg_b: Some(b"SB"),
        trailer_plain: None,
        eof_sig: &[],
    });
    put_u32(&mut t6_no_trl, 0x224, 0xffff_ffff);
    assert!(parse_fujifilm_dat_container(&t6_no_trl).is_ok());

    // Unsigned type=4/6 rejects unexpected trailing bytes.
    let mut t4_extra = t4.clone();
    t4_extra.push(0x00);
    assert_eq!(
        parse_fujifilm_dat_container(&t4_extra)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwSizeMismatch
    );

    // type=8 body (X-T30 III, 4/4 checksums + 72 B strict ASN.1 DER trailer),
    // tested under FWUP0037.DAT, misleading XFUP9999.DAT, and unnamed None.
    let sig72 = synth_der_sig_72();
    let t8 = build_type6_or_8_body(Body68Spec {
        container_type: 8,
        model_ids: &["00058101", "00058291"],
        ver_bcd: (0x01, 0x10),
        image_plain: &image_plain,
        table_plain: b"XPROC5_TABLE",
        seg_a: Some(b"SEG_A_RAW"),
        seg_b: Some(b"SEG_B_RAW"),
        trailer_plain: None,
        eof_sig: &sig72,
    });
    for name in [Some("FWUP0037.DAT"), Some("XFUP9999.DAT"), None] {
        let r8 = inspect_firmware_bytes(None, name, &t8).expect("t8");
        assert_eq!(r8.target_id, Some(CameraTargetId::FujifilmXt30iii));
        assert_eq!(r8.format_classification, "fujifilm_body_dat_type8");
        assert_eq!(
            r8.status,
            InspectionStatus::ReadOnlyContainerChecksumVerified
        );
        let detail = unwrap_fuji(&r8);
        assert_eq!(detail.package_kind, FujifilmPackageKind::BodyFpUpdateDat);
        match detail.container.as_ref().unwrap() {
            FujifilmContainerReport::DatBody(b) => {
                assert_eq!(b.container_type, 8);
                assert_eq!(b.header_extra_u32, Some([1, 5]));
                assert_eq!(b.version_display, "1.10");
                assert_eq!(
                    b.payload_transform,
                    FujifilmPayloadTransform::BitwiseNotXorFf
                );
                assert!(b.signed);
                assert!(b.whole_payload_unencrypted);
                assert_eq!(b.encryption_status, FujifilmEncryptionStatus::Unencrypted);
                assert_eq!(
                    b.signature_status,
                    FujifilmSignatureStatus::Asn1DerEcdsaP256PresentUnverified
                );
                let tr = b.signature_trailer.as_ref().expect("sig trailer");
                assert_eq!(tr.len_bytes, 72);
                assert_eq!(tr.sequence_len_bytes, 70);
                assert_eq!(tr.r_len_bytes, 33);
                assert_eq!(tr.s_len_bytes, 33);
                assert!(tr.r_leading_zero_pad && tr.s_leading_zero_pad);
                assert!(!tr.cryptographically_verified);
                assert_eq!(b.checksums_verified, 4);
                assert_eq!(b.method4_stream_count, 1);
            }
            other => panic!("expected DatBody, got {other:?}"),
        }

        // JSON roundtrip & zero raw signature bytes leaked into JSON.
        let json = serde_json::to_string(&r8).expect("serialize");
        assert!(!json.contains(&hex::encode(&sig72[4..20])));
        let decoded: MultiCameraInspection = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(decoded, r8);
    }

    // Tampering any inverted (image/table) or raw (seg_a) byte fails checksum.
    for tamper_off in [
        FUJIFILM_TYPE8_BODY_BASE,
        FUJIFILM_TYPE8_BODY_BASE + image_plain.len(),
        FUJIFILM_TYPE8_BODY_BASE + image_plain.len() + b"XPROC5_TABLE".len(),
    ] {
        let mut bad = t8.clone();
        bad[tamper_off] ^= 0x01;
        assert_eq!(
            parse_fujifilm_dat_container(&bad)
                .unwrap_err()
                .diagnostic_code(),
            DiagnosticErrorCode::EPartSum32Mismatch
        );
    }

    // Legacy FujifilmPackageSummary JSON (without integrity_status/container) still deserializes.
    let legacy: FujifilmPackageSummary = serde_json::from_str(
        r#"{"package_kind":"body_fp_update_dat","detected_extension":".dat","mount":"Fixed","header_offsets_assumed":false,"sd_root_warning":"warn"}"#,
    )
    .expect("legacy json");
    assert_eq!(
        legacy.integrity_status,
        FujifilmIntegrityStatus::StructuralOnlyUnrecognizedHeader
    );
    assert!(legacy.container.is_none());
}

#[test]
fn type8_strict_asn1_der_signature_trailer_validation() {
    let make = |sig: &[u8]| {
        build_type6_or_8_body(Body68Spec {
            container_type: 8,
            model_ids: &["00057101"],
            ver_bcd: (0x01, 0x31),
            image_plain: b"X100VI_SYNTH_IMAGE",
            table_plain: b"TBL",
            seg_a: None,
            seg_b: None,
            trailer_plain: None,
            eof_sig: sig,
        })
    };

    // Valid 70 B (32+32, MSB=0) and 71 B (33+32) canonical DER P-256 signatures.
    let r32 = vec![0x7fu8; 32];
    let s32 = vec![0x42u8; 32];
    let mut r33 = vec![0x33u8; 33];
    r33[0] = 0x00;
    r33[1] = 0x80;
    for (sig, exp_len) in [
        (build_der_sig(&r32, &s32), 70),
        (build_der_sig(&r33, &s32), 71),
    ] {
        match parse_fujifilm_dat_container(&make(&sig)).expect("valid DER") {
            FujifilmContainerReport::DatBody(b) => {
                assert!(b.signed && b.whole_payload_unencrypted);
                assert_eq!(b.signature_trailer.unwrap().len_bytes, exp_len);
            }
            other => panic!("expected DatBody, got {other:?}"),
        }
    }

    // Missing or truncated trailers return EFwTruncated.
    let sig72 = synth_der_sig_72();
    for cut in [0, 1, 2, 10, 37, 71] {
        let err = parse_fujifilm_dat_container(&make(&sig72[..cut])).unwrap_err();
        assert_eq!(
            err.diagnostic_code(),
            DiagnosticErrorCode::EFwTruncated,
            "cut={cut}: {err}"
        );
    }

    // Malformed DER trailers fail cleanly with EFwHeaderInvalid (never reporting encryption).
    let mut bad_tag = sig72.clone();
    bad_tag[0] = 0x31;

    let mut bad_int_tag = sig72.clone();
    bad_int_tag[2] = 0x04;

    let mut redundant_zero = sig72.clone();
    redundant_zero[5] = 0x7f; // 0x00 followed by MSB=0

    let negative_r = build_der_sig(&[0x80u8; 32], &s32);

    let zero_r = build_der_sig(&[0x00], &s32);

    let mut over_256_r = vec![0x01u8; 33];
    over_256_r[0] = 0x01;
    let over_256 = build_der_sig(&over_256_r, &s32);

    let mut trailing_pad = build_der_sig(&r32, &s32);
    trailing_pad.extend_from_slice(&[0x00, 0x00]); // 72 B total with 2 B trailing junk

    let mut extra_inside_seq = build_der_sig(&r32, &s32);
    extra_inside_seq[1] += 2;
    extra_inside_seq.extend_from_slice(&[0x05, 0x00]);

    let mut over_72 = sig72.clone();
    over_72.push(0x00);

    let mut long_form_len = vec![0x30, 0x81, 70];
    long_form_len.extend_from_slice(&sig72[2..]);

    let all_zeros = vec![0u8; 72];

    for (label, bad_sig) in [
        ("bad_tag", bad_tag),
        ("bad_int_tag", bad_int_tag),
        ("redundant_zero", redundant_zero),
        ("negative_r", negative_r),
        ("zero_r", zero_r),
        ("over_256", over_256),
        ("trailing_pad", trailing_pad),
        ("extra_inside_seq", extra_inside_seq),
        ("over_72", over_72),
        ("long_form_len", long_form_len),
        ("all_zeros", all_zeros),
    ] {
        let err = parse_fujifilm_dat_container(&make(&bad_sig)).unwrap_err();
        assert_eq!(
            err.diagnostic_code(),
            DiagnosticErrorCode::EFwHeaderInvalid,
            "{label}: {err}"
        );
        let msg = err.to_string().to_ascii_lowercase();
        assert!(!msg.contains("encrypt"), "{label}: {msg}");
        assert!(!msg.contains("ricoh"), "{label}: {msg}");
    }
}

#[test]
fn high_entropy_accounting_separates_m4_gzip_opaque_subregion_and_uniform_payload() {
    let ws = FUJIFILM_HIGH_ENTROPY_WINDOW_BYTES;
    let uniform_64k: Vec<u8> = (0..ws).map(|i| (i & 0xff) as u8).collect();

    // 1. Localized 64 KiB opaque sub-region inside a 192 KiB type=4 body.
    let mut img_opaque = vec![0u8; ws];
    img_opaque.extend_from_slice(&uniform_64k);
    img_opaque.extend(core::iter::repeat_n(0x00u8, ws));
    let t4 = build_type4_body(&["00052271"], (0x02, 0x12), &img_opaque, None, None);
    match parse_fujifilm_dat_container(&t4).unwrap() {
        FujifilmContainerReport::DatBody(b) => {
            assert_eq!(
                b.encryption_status,
                FujifilmEncryptionStatus::UnencryptedWithOpaqueHighEntropyRegions
            );
            assert!(b.whole_payload_unencrypted);
            assert_eq!(b.high_entropy.total_windows, 3);
            assert_eq!(b.high_entropy.unaccounted_windows, 1);
            assert_eq!(b.high_entropy.unaccounted_bytes, ws);
            assert_eq!(b.high_entropy.regions.len(), 1);
            assert_eq!(b.high_entropy.regions[0].rel_offset, ws);
            assert_eq!(b.high_entropy.regions[0].mean_entropy_x10000, 80_000);
            assert_eq!(
                b.high_entropy.regions[0].origin,
                FujifilmHighEntropyOrigin::UnaccountedOutsideCompressed
            );
        }
        other => panic!("expected DatBody, got {other:?}"),
    }

    // 2. High-entropy 64 KiB window strictly inside a valid Method-4 LZ77 stream
    //    plus a high-entropy 64 KiB window strictly inside a verified gzip member.
    let (m4_hi, _) = build_method4_stream(&uniform_64k, false);
    assert!(m4_hi.len() > ws);
    let mut prng = 0x1234_5678_9abc_def0u64;
    let mut pseudo = vec![0u8; ws + 4096];
    for byte in &mut pseudo {
        prng = prng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        *byte = (prng >> 56) as u8;
    }
    let mut gz_enc = GzEncoder::new(Vec::new(), Compression::none());
    gz_enc.write_all(&pseudo).unwrap();
    let gz_bytes = gz_enc.finish().unwrap();

    let mut img_comp = m4_hi;
    // Pad so gzip starts 128 B before a 64 KiB boundary and spans the entire next 64 KiB window.
    let gz_win_start = 2 * ws;
    img_comp.resize(gz_win_start - 128, 0);
    img_comp.extend_from_slice(&gz_bytes);
    img_comp.resize(4 * ws, 0);
    let t8_comp = build_type6_or_8_body(Body68Spec {
        container_type: 8,
        model_ids: &["00057101"],
        ver_bcd: (0x01, 0x31),
        image_plain: &img_comp,
        table_plain: b"TBL",
        seg_a: None,
        seg_b: None,
        trailer_plain: None,
        eof_sig: &synth_der_sig_72(),
    });
    match parse_fujifilm_dat_container(&t8_comp).unwrap() {
        FujifilmContainerReport::DatBody(b) => {
            assert_eq!(b.encryption_status, FujifilmEncryptionStatus::Unencrypted);
            assert!(b.signed && b.whole_payload_unencrypted);
            assert_eq!(b.high_entropy.accounted_method4_windows, 1);
            assert_eq!(b.high_entropy.accounted_gzip_windows, 1);
            assert_eq!(b.high_entropy.unaccounted_windows, 0);
        }
        other => panic!("expected DatBody, got {other:?}"),
    }

    // 3. Truly uniform high-entropy payload (both 64 KiB and compact 4 KiB) outside streams.
    for len in [4096usize, ws] {
        let uniform: Vec<u8> = (0..len).map(|i| (i & 0xff) as u8).collect();
        let t8_uni = build_type6_or_8_body(Body68Spec {
            container_type: 8,
            model_ids: &["00057101"],
            ver_bcd: (0x01, 0x31),
            image_plain: &uniform,
            table_plain: b"T",
            seg_a: None,
            seg_b: None,
            trailer_plain: None,
            eof_sig: &synth_der_sig_72(),
        });
        match parse_fujifilm_dat_container(&t8_uni).unwrap() {
            FujifilmContainerReport::DatBody(b) => {
                assert_eq!(
                    b.encryption_status,
                    FujifilmEncryptionStatus::UniformHighEntropyUnaccounted,
                    "len={len}"
                );
                assert!(!b.whole_payload_unencrypted);
                assert_eq!(b.high_entropy.unaccounted_windows, 1);
            }
            other => panic!("expected DatBody, got {other:?}"),
        }
    }
}

#[test]
fn malformed_truncated_and_overflowing_inputs_fail_closed_without_panic() {
    let valid_t8 = build_type6_or_8_body(Body68Spec {
        container_type: 8,
        model_ids: &["00057101"],
        ver_bcd: (0x01, 0x31),
        image_plain: b"IMG_BYTES_012345",
        table_plain: b"TBL_BYTES",
        seg_a: Some(b"SA"),
        seg_b: Some(b"SB"),
        trailer_plain: None,
        eof_sig: &synth_der_sig_72(),
    });

    // Key boundary truncation points from 0 B through len - 1 return a clean error, zero panics.
    for cut in [
        0,
        1,
        3,
        4,
        15,
        16,
        20,
        21,
        256,
        0x200,
        0x203,
        0x204,
        FUJIFILM_COMMON_HEADER_LEN,
        FUJIFILM_TYPE4_BODY_BASE,
        FUJIFILM_TYPE6_BODY_BASE,
        FUJIFILM_TYPE8_BODY_BASE,
        valid_t8.len() - 72,
        valid_t8.len() - 1,
    ] {
        let err = parse_fujifilm_dat_container(&valid_t8[..cut]).unwrap_err();
        assert_eq!(
            err.diagnostic_code(),
            DiagnosticErrorCode::EFwTruncated,
            "cut={cut}: {err}"
        );
        let ierr =
            inspect_firmware_bytes(None, Some("FPUPDATE.DAT"), &valid_t8[..cut]).unwrap_err();
        assert_eq!(
            ierr.diagnostic_code(),
            DiagnosticErrorCode::EFwTruncated,
            "inspect cut={cut}: {ierr}"
        );
    }

    // Integer-overflow & out-of-bounds segment offsets/lengths.
    for (off, val) in [
        (0x250, u32::MAX),     // image len overflow/OOB
        (0x250, 0),            // empty required image
        (0x254, u32::MAX - 1), // table rel_off overflow/OOB
        (0x254, u32::MAX),     // absent required table
        (0x258, u32::MAX),     // table len overflow/OOB
        (0x264, u32::MAX - 1), // seg_a rel_off overflow/OOB
        (0x268, u32::MAX),     // seg_a len overflow/OOB
        (0x264, u32::MAX),     // sentinel off with non-zero seg_a len
        (0x204, 0x0a),         // invalid BCD major
        (0x208, 0x1f),         // invalid BCD minor
        (0x220, 2),            // invalid type=8 subkind
        (0x000, 7),            // unsupported container type
    ] {
        let mut bad = valid_t8.clone();
        put_u32(&mut bad, off, val);
        let err = parse_fujifilm_dat_container(&bad).unwrap_err();
        assert!(
            matches!(
                err.diagnostic_code(),
                DiagnosticErrorCode::EFwHeaderInvalid | DiagnosticErrorCode::EFwTruncated
            ),
            "off=0x{off:x} val=0x{val:x}: {err}"
        );
    }

    // Overlapping table & image segment rejected with EFwPartitionInvalid.
    let mut overlap = valid_t8.clone();
    put_u32(&mut overlap, 0x254, 4);
    assert_eq!(
        parse_fujifilm_dat_container(&overlap)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwPartitionInvalid
    );

    // Lens truncation at inner header, fw_len u32 overflow, and seg_a inside inner header.
    let valid_lens = build_lens_dat(LensSpec {
        container_type: 5,
        subkind: 4,
        model_id: "LX226A",
        inner_tag: "LX226A",
        ver_bcd: (0x01, 0x12),
        flash_base: 0,
        fw_plain: b"LENS_FW",
        seg_a: Some(b"META"),
    });
    assert_eq!(
        parse_fujifilm_dat_container(&valid_lens[..FUJIFILM_LENS_OUTER_BASE])
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwTruncated
    );
    let mut lens_ovf = valid_lens.clone();
    put_u32(&mut lens_ovf, 0x270, u32::MAX - 0x10);
    assert_eq!(
        parse_fujifilm_dat_container(&lens_ovf)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwHeaderInvalid
    );
    let mut lens_in_hdr = valid_lens.clone();
    put_u32(&mut lens_in_hdr, 0x244, 0x10);
    assert_eq!(
        parse_fujifilm_dat_container(&lens_in_hdr)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwPartitionInvalid
    );

    // All-zero model ID table rejected; mixed-model body IDs yield unpinned target.
    let empty_ids = build_type4_body(&[], (0x01, 0x00), b"DATA", None, None);
    assert_eq!(
        parse_fujifilm_dat_container(&empty_ids)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EFwHeaderInvalid
    );
    let mixed = build_type6_or_8_body(Body68Spec {
        container_type: 8,
        model_ids: &["00057101", "00058101"],
        ver_bcd: (0x01, 0x00),
        image_plain: b"DATA",
        table_plain: b"T",
        seg_a: None,
        seg_b: None,
        trailer_plain: None,
        eof_sig: &synth_der_sig_72(),
    });
    let rep_mixed = inspect_firmware_bytes(None, Some("FPUPDATE.DAT"), &mixed).unwrap();
    assert_eq!(rep_mixed.target_id, None);
}
