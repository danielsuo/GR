//! Optional real-firmware integration suite against an unmodified user-supplied Fujifilm X half
//! (`FINEPIX X-HF1`) `Ver.2.00` `FPUPDATE.DAT` pointed to by `X5_TEST_FPUPDATE_DAT`.
//!
//! When `X5_TEST_FPUPDATE_DAT` is unset (default in CI), tests return immediately so the repository
//! remains 100% free of copyrighted firmware blobs.

use std::fs::File;
use std::io::{sink, BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::PathBuf;

use gr_fw::targets::fujifilm_xhalf::constants::*;
use gr_fw::targets::fujifilm_xhalf::diagnostics::*;
use gr_fw::targets::fujifilm_xhalf::dng::*;
use gr_fw::targets::fujifilm_xhalf::fif1::*;
use gr_fw::targets::fujifilm_xhalf::firmware::*;
use gr_fw::targets::fujifilm_xhalf::installer::*;
use gr_fw::targets::fujifilm_xhalf::registry::*;

fn maybe_stock_fw_path() -> Option<PathBuf> {
    let val = std::env::var_os("X5_TEST_FPUPDATE_DAT")?;
    if val.is_empty() {
        return None;
    }
    Some(PathBuf::from(val))
}

fn read_slice(path: &PathBuf, offset: u64, len: usize) -> Vec<u8> {
    let mut f = File::open(path).expect("open X5_TEST_FPUPDATE_DAT");
    f.seek(SeekFrom::Start(offset)).expect("seek");
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).expect("read_exact");
    buf
}

#[test]
fn real_ver200_verification_streaming_patches_recovery_and_fif1_dng() {
    let Some(fw_path) = maybe_stock_fw_path() else {
        return;
    };

    // 0. FirmwareRegistry + streaming FirmwareIdentifier match Ver.2.00 -> `v2.0.0-x.5.2`, and
    //    flag a simulated re-spun `v2.0x00.0x07` as `UnsupportedVersion` with a 1-click issue URL.
    let fw_match = identify_firmware(BufReader::new(File::open(&fw_path).unwrap())).unwrap();
    let expected_entry = FirmwareSupportEntry::x_hf1_v2_0_0();
    assert_eq!(fw_match, FirmwareMatch::Supported(expected_entry.clone()));
    assert_eq!(expected_entry.fuji_version, "2.0.0");
    assert_eq!(expected_entry.fuji_display_version, "2.00");
    assert_eq!(expected_entry.fuji_internal_version, "2.00.06");
    assert_eq!(expected_entry.x5_release_tag, "v2.0.0-x.5.2");
    assert_eq!(expected_entry.stock_sha256, SHA256_STOCK_FPUPDATE_HEX);
    assert_eq!(
        expected_entry.supported_profiles,
        vec![BuiltinPatchId::V1, BuiltinPatchId::P1, BuiltinPatchId::P2]
    );
    // Unified v2.0.0-x.5.1 (V1 default, v6 + v7) end-to-end streaming patch & checksum closure.
    for (bump, exp_ck, exp_dram, exp_brn) in [
        (false, CHECKSUM_V1_V6, SHA256_DRAM_V1_V6, SHA256_BRN_V1_V6),
        (true, CHECKSUM_V1_V7, SHA256_DRAM_V1_V7, SHA256_BRN_V1_V7),
    ] {
        let prof = PatchProfile::v1().with_version_bump(bump);
        assert_eq!(prof.expected_brn_checksum().unwrap(), exp_ck);
        let rcpt = build_patched_brn_streaming(
            BufReader::new(File::open(&fw_path).unwrap()),
            sink(),
            &prof,
        )
        .expect("unified v1 streaming brn patch");
        assert_eq!(rcpt.output_size, BRN_SIZE);
        assert_eq!(rcpt.brn_checksum, exp_ck);
        assert_eq!(rcpt.output_sum_u32, 0);
        assert_eq!(rcpt.output_isp_sha256, SHA256_STOCK_ISP);
        assert_eq!(rcpt.output_dram_sha256, exp_dram);
        assert_eq!(rcpt.output_brn_sha256, exp_brn);
    }
    // Single-bit corruption inside unused C3 cave tail must fail closed with PatchWordMismatch.
    let mut bad_cave = std::fs::read(&fw_path).unwrap();
    bad_cave[0x09ab_df00] ^= 0x80;
    let err = build_patched_brn_streaming(Cursor::new(&bad_cave), sink(), &PatchProfile::v1())
        .expect_err("dirty C3 spare word must fail closed");
    assert!(matches!(
        err,
        gr_fw::targets::fujifilm_xhalf::X5Error::PatchWordMismatch { .. }
    ));
    // Verify all 17 V1_PATCH_HUNKS & 3 V1_CAVE_SPANS match real stock FPUPDATE.DAT byte-for-byte,
    // and verify offline `raw2dng` with real resident BOOTLIQ:LSCIQ1.BIN + factory LDC0+CA0 warp.
    for span in &gr_fw::targets::fujifilm_xhalf::patch_v1::V1_CAVE_SPANS {
        let cave_bytes = read_slice(&fw_path, span.fw_offset, span.len);
        assert!(
            cave_bytes.iter().all(|&b| b == 0),
            "cave {} not all-zero in stock FPUPDATE.DAT",
            span.name
        );
    }
    for hunk in &gr_fw::targets::fujifilm_xhalf::patch_v1::V1_PATCH_HUNKS {
        let stock = read_slice(&fw_path, hunk.fw_offset, hunk.patched.len());
        for (i, ch) in stock.as_chunks::<4>().0.iter().enumerate() {
            let w = u32::from_le_bytes(*ch);
            assert_eq!(w, hunk.expected_stock.word_at(i * 4), "hunk {}", hunk.id);
        }
    }
    let bootliq_lsciq1 = read_slice(&fw_path, BOOTLIQ_LSCIQ1_FW_OFFSET, BOOTLIQ_LSCIQ1_SIZE);
    let bootliq_arch = LscArchive::parse(&bootliq_lsciq1).expect("parse BOOTLIQ:LSCIQ1.BIN");
    assert_eq!(bootliq_arch.tables.len(), 1);
    assert!(!bootliq_arch.tables[0].is_template_placeholder());
    let op2_f28 = encode_opcode_list2_bootliq_lsciq1(
        &bootliq_arch.tables[0],
        CfaPattern::Rggb,
        4864,
        3648,
        0,
        4.0,
    )
    .expect("encode BOOTLIQ:LSCIQ1 f/2.8 GainMap");
    let op2_f11 = encode_opcode_list2_bootliq_lsciq1(
        &bootliq_arch.tables[0],
        CfaPattern::Rggb,
        4864,
        3648,
        12,
        4.0,
    )
    .expect("encode BOOTLIQ:LSCIQ1 f/11 GainMap");
    assert_eq!(op2_f28.len(), 77_172);
    assert_eq!(op2_f11.len(), 77_172);
    let g_corner_f28 = f32::from_be_bytes(op2_f28[96..100].try_into().unwrap());
    let g_corner_f11 = f32::from_be_bytes(op2_f11[96..100].try_into().unwrap());
    assert!(
        (g_corner_f28 - 3.390_136_7).abs() < 1e-4,
        "unexpected f/2.8 corner gain {g_corner_f28} (expected ~3.3901 matching C3b q8=217)"
    );
    assert!(
        (g_corner_f11 - 2.905_831_3).abs() < 1e-4,
        "unexpected f/11 corner gain {g_corner_f11} (expected ~2.9058 matching C3b q8=186)"
    );
    assert!(g_corner_f28 > g_corner_f11 && g_corner_f11 > 1.0);
    // Exact parity against in-camera C3b fixed-point radial aperture model across all 13 apertures
    // (13 * 4 * 60 * 80 = 249,600 IEEE-754 f32 GainMap entries, max_ulp <= 1).
    const INV_AP_SCALE: u64 = 0x6bdb_229a; // 1_809_523_354 = round(2^52 / (256 * 9722)), exact C3b literal
    let cfa_ch = [1usize, 0, 2, 3]; // Gr, R, B, Gb for CfaPattern::Grbg
    for av in 0u32..=12 {
        let op2 = encode_opcode_list2_bootliq_lsciq1(
            &bootliq_arch.tables[0],
            CfaPattern::Grbg,
            4864,
            3648,
            av,
            DEFAULT_MAX_LSC_GAIN,
        )
        .unwrap();
        let q8 = ((85 - av) * 256) / 100;
        let drop_q8 = (256 - q8) as u64;
        for (p, &ch) in cfa_ch.iter().enumerate() {
            let base = 4 + p * 19_292 + 92;
            for y in 0usize..60 {
                let dy = 2 * (y as i64) - 59;
                for x in 0usize..80 {
                    let dx = 2 * (x as i64) - 79;
                    let idx = y * 80 + x;
                    let u = bootliq_arch.tables[0].samples[idx][ch] as u32;
                    let e = (u >> 12) & 0xF;
                    let mant = 0x1000u64 | ((u & 0xFFF) as u64);
                    let r2 = (dx * dx + dy * dy) as u64;
                    let s_q20 = (1u64 << 20) - ((drop_q8 * r2 * INV_AP_SCALE) >> 32);
                    let prod = mant * s_q20; // Q32 when e == 7
                    let exp_unb = (e as i32) - 7;
                    let c3b_bits: u32 = if (exp_unb == 0 && prod <= (1u64 << 32))
                        || (exp_unb < 0 && (prod >> (-exp_unb)) <= (1u64 << 32))
                    {
                        0x3F80_0000
                    } else {
                        let lz = prod.leading_zeros() as i32;
                        let msb = 63 - lz;
                        let be = (127 + exp_unb + msb - 32) as u32;
                        let frac = ((prod >> (msb - 23)) & 0x7F_FFFF) as u32;
                        let rnd = ((prod >> (msb - 24)) & 1) as u32;
                        ((be << 23) | frac) + rnd
                    };
                    let off = base + idx * 4;
                    let rust_bits = u32::from_be_bytes(op2[off..off + 4].try_into().unwrap());
                    let ulp = rust_bits.abs_diff(c3b_bits);
                    assert!(
                        ulp <= 1,
                        "av={av} p={p} ({x},{y}): rust=0x{rust_bits:08x} c3b=0x{c3b_bits:08x} ulp={ulp}"
                    );
                }
            }
        }
    }
    let op3_factory =
        encode_opcode_list3_warp_rectilinear(&WarpRectilinearParams::XHF1_FACTORY_LDC0_CA0)
            .expect("encode factory LDC0+CA0 WarpRectilinear");
    assert_eq!(op3_factory.len(), 184);

    assert_eq!(
        FirmwareRegistry::builtin().latest_for_fuji_version("2.0.0"),
        Some(&expected_entry)
    );

    let reg = FirmwareRegistry::builtin();
    let mut id_exact = reg.identify_streaming();
    let mut id_v7 = reg.identify_streaming();
    {
        let mut f = File::open(&fw_path).unwrap();
        let mut buf = vec![0u8; 65_521]; // odd prime chunk size
        let mut pos = 0u64;
        loop {
            let n = f.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            id_exact.update(&buf[..n]);
            // `'6'` in `"FFSD_BRN:KC36D10 v2.0x00.0x06"` sits at `PATCH_V0_FW_OFFSET = 0x08fe46c0`.
            if pos <= PATCH_V0_FW_OFFSET && PATCH_V0_FW_OFFSET < pos + (n as u64) {
                let idx = (PATCH_V0_FW_OFFSET - pos) as usize;
                assert_eq!(buf[idx], b'6');
                buf[idx] = b'7';
            }
            id_v7.update(&buf[..n]);
            pos += n as u64;
        }
    }
    assert_eq!(id_exact.finish(), FirmwareMatch::Supported(expected_entry));
    let v7_match = id_v7.finish();
    match &v7_match {
        FirmwareMatch::UnsupportedVersion {
            detected_version,
            detected_internal_version,
            sha256,
            size_bytes,
        } => {
            assert_eq!(detected_version.as_deref(), Some("2.0.0"));
            assert_eq!(detected_internal_version.as_deref(), Some("2.00.07"));
            assert_ne!(sha256, SHA256_STOCK_FPUPDATE_HEX);
            assert_eq!(*size_bytes, FPUPDATE_SIZE);
        }
        other => panic!("expected UnsupportedVersion, got {other:?}"),
    }
    let sup_rep = FirmwareSupportReport::from_match(&v7_match).unwrap();
    let sup_url = build_firmware_support_issue_url(&sup_rep, None).unwrap();
    assert!(sup_url.contains("template=firmware-support.yml"));
    assert!(sup_url.contains("fw_version=2.0.0"));
    assert!(sup_url.contains("fw_internal_version=2.00.07"));
    assert!(sup_url.contains(sup_rep.sha256()));

    // 1. Full G1 streaming verification (all 11 SHA-256s, master header, 21 HDR3, IAB footer, sum_u32 == 0).
    let report = verify_stock_fpupdate(BufReader::new(File::open(&fw_path).unwrap())).unwrap();
    assert_eq!(report.fpupdate_size, FPUPDATE_SIZE);
    assert_eq!(report.fpupdate_sha256, SHA256_STOCK_FPUPDATE_HEX);
    assert_eq!(report.brn_size, BRN_SIZE);
    assert_eq!(report.brn_sha256, SHA256_STOCK_BRN_HEX);
    assert_eq!(report.brn_checksum, STOCK_BRN_CHECKSUM);
    assert_eq!(report.brn_sum_u32, 0);
    assert_eq!(report.isp_sha256, SHA256_STOCK_ISP_HEX);
    assert_eq!(report.zimage_sha256, SHA256_STOCK_ZIMAGE_HEX);
    assert_eq!(report.squashfs_sha256, SHA256_STOCK_SQUASHFS_HEX);
    assert_eq!(report.dram_code_sha256, SHA256_STOCK_DRAM_CODE_HEX);
    assert_eq!(report.template_lsciq_sha256, SHA256_TEMPLATE_LSCIQ_HEX);
    assert_eq!(report.template_leniq_sha256, SHA256_TEMPLATE_LENIQ_HEX);
    assert_eq!(report.hdr3_paths.len(), HDR3_ENTRY_COUNT);
    assert_eq!(report.cold_bin_colddata_offset, COLD_BIN_COLDDATA_OFFSET);
    assert_eq!(report.patch_p1_stock_word, PATCH_P1_STOCK_WORD);
    assert_eq!(report.patch_p2_stock_word, PATCH_P2_STOCK_WORD);
    assert_eq!(report.patch_v0_stock_word, PATCH_V0_STOCK_WORD);
    assert_eq!(report.verify_ota_fw_words, [0xE92D_4037, 0xE1A0_4000]);

    // 2. All 4 canonical PatchProfile configurations (`P1`, `P1+V0`, `P2`, `P2+V0`) match SPEC.md §4.4
    //    with sum_u32 == 0, untouched Stage-1 ISP, and exact modified-offset allowlists.
    let cases = [
        (
            PatchProfile::p1(),
            0x03B1_D3C0u32,
            SHA256_DRAM_P1_V6,
            SHA256_BRN_P1_V6,
            vec![BRN_CHECKSUM_OFFSET, PATCH_P1_FW_OFFSET],
        ),
        (
            PatchProfile::p1().with_version_bump(true),
            0x03B1_D3BFu32,
            SHA256_DRAM_P1_V7,
            SHA256_BRN_P1_V7,
            vec![BRN_CHECKSUM_OFFSET, PATCH_V0_FW_OFFSET, PATCH_P1_FW_OFFSET],
        ),
        (
            PatchProfile::p2(),
            0x2C12_63C4u32,
            SHA256_DRAM_P2_V6,
            SHA256_BRN_P2_V6,
            vec![BRN_CHECKSUM_OFFSET, PATCH_P2_FW_OFFSET],
        ),
        (
            PatchProfile::p2().with_version_bump(true),
            0x2C12_63C3u32,
            SHA256_DRAM_P2_V7,
            SHA256_BRN_P2_V7,
            vec![BRN_CHECKSUM_OFFSET, PATCH_V0_FW_OFFSET, PATCH_P2_FW_OFFSET],
        ),
    ];

    let mut p1_brn_receipt = None;
    for (profile, expected_ck, expected_dram_sha, expected_brn_sha, expected_offs) in &cases {
        let r = build_patched_brn_streaming(
            BufReader::new(File::open(&fw_path).unwrap()),
            sink(),
            profile,
        )
        .unwrap();
        assert_eq!(r.output_size, BRN_SIZE);
        assert_eq!(r.output_sum_u32, 0);
        assert_eq!(r.brn_checksum, *expected_ck);
        assert_eq!(r.output_dram_sha256, *expected_dram_sha);
        assert_eq!(r.output_brn_sha256, *expected_brn_sha);
        assert_eq!(r.output_isp_sha256, SHA256_STOCK_ISP);
        assert_eq!(r.modified_fw_offsets, *expected_offs);
        if profile.id() == "p1" && !profile.bump_subversion() {
            p1_brn_receipt = Some(r);
        }
    }

    // 3. Odd prime chunk-size invariance on the real 165.8 MiB image (`StreamingBrnPatcher` WASM API).
    let p1_expected = p1_brn_receipt.unwrap();
    let mut patcher = StreamingBrnPatcher::new(&PatchProfile::p1()).unwrap();
    let mut f = File::open(&fw_path).unwrap();
    let mut odd_buf = vec![0u8; 131_071];
    let mut streamed_bytes = 0u64;
    let mut count_emit = |out: &[u8]| -> gr_fw::targets::fujifilm_xhalf::Result<()> {
        streamed_bytes += out.len() as u64;
        Ok(())
    };
    loop {
        let n = f.read(&mut odd_buf).unwrap();
        if n == 0 {
            break;
        }
        patcher.push(&odd_buf[..n], &mut count_emit).unwrap();
    }
    let odd_receipt = patcher.finish(&mut count_emit).unwrap();
    assert_eq!(streamed_bytes, BRN_SIZE);
    assert_eq!(odd_receipt, p1_expected);

    // 4. Path 2A `X5_DRAM.BIN` (14,910,464 B) + in-memory exact read-back verification.
    let mut dram_buf = Vec::with_capacity(DRAM_CODE_SIZE as usize);
    let dram_rec = build_patched_dram_streaming(
        BufReader::new(File::open(&fw_path).unwrap()),
        &mut dram_buf,
        &PatchProfile::p1(),
    )
    .unwrap();
    assert_eq!(dram_buf.len() as u64, DRAM_CODE_SIZE);
    assert_eq!(dram_rec.output_dram_sha256, SHA256_DRAM_P1_V6);
    assert_eq!(dram_rec.modified_dram_offsets, vec![PATCH_P1_DRAM_OFFSET]);
    assert_eq!(dram_rec.modified_byte_count, 1);
    verify_exact_readback(Cursor::new(&dram_buf), DRAM_CODE_SIZE, &SHA256_DRAM_P1_V6).unwrap();

    // 5. Extensible custom multi-word PatchProfile (`P2` + `0x4015ee34` BAYER_16_BIT override, §4.3.1).
    let custom = PatchProfile::custom(
        "p2_rawfmt4",
        "P2 + snapRawFormatGet BAYER_16_BIT",
        vec![
            WordPatch::new(PATCH_P2_VA, 0x0A00_0004, 0xE1A0_0000, "p2"),
            WordPatch::new(0x4015_EE34, 0x01A0_0003, 0xE3A0_0004, "rawFmt=4"),
        ],
        false,
    )
    .unwrap();
    let custom_rec = build_patched_brn_streaming(
        BufReader::new(File::open(&fw_path).unwrap()),
        sink(),
        &custom,
    )
    .unwrap();
    assert_eq!(custom_rec.output_sum_u32, 0);
    assert_eq!(custom_rec.output_isp_sha256, SHA256_STOCK_ISP);
    assert_eq!(
        custom_rec.modified_fw_offsets,
        vec![BRN_CHECKSUM_OFFSET, 0x0914_2B54, PATCH_P2_FW_OFFSET]
    );

    // 6. Path R2 recovery `firmware.brn` and Path R1 verified stock `FPUPDATE.DAT` copy.
    let rec = build_recovery_brn_streaming(BufReader::new(File::open(&fw_path).unwrap()), sink())
        .unwrap();
    assert_eq!(rec.output_size, BRN_SIZE);
    assert_eq!(rec.output_brn_sha256, SHA256_STOCK_BRN);
    assert_eq!(rec.output_isp_sha256, SHA256_STOCK_ISP);
    assert_eq!(rec.output_sum_u32, 0);

    let stock_witness =
        copy_verified_stock_fpupdate(BufReader::new(File::open(&fw_path).unwrap()), sink())
            .unwrap();
    stock_witness.check().unwrap();

    // 7. Real `COLD.BIN`, `LSCIQ.BIN`, and `LENIQ.BIN` FIF1 archives + real `raw2dng` DNG 1.4
    //    (including `LENIQ.BIN` calibrated `LSCIQ2..3.BIN` -> `OpcodeList2` AND `LDC*.BIN` -> `OpcodeList3`!).
    let cold_bytes = read_slice(&fw_path, TEMPLATE_COLD_BIN_OFFSET, TEMPLATE_COLD_BIN_SIZE);
    let cold = ColdBinInfo::parse(&cold_bytes).unwrap();
    assert_eq!(cold.colddata_offset, 0x80);
    assert_eq!(cold.total_size, 1216);

    let lsciq_bytes = read_slice(&fw_path, TEMPLATE_LSCIQ_BIN_OFFSET, TEMPLATE_LSCIQ_BIN_SIZE);
    let lsciq = LscArchive::parse(&lsciq_bytes).unwrap();
    assert_eq!(lsciq.tables.len(), 16);
    assert!(!lsciq.has_calibrated_per_unit()); // stock template is uniform 0x6FFE

    let leniq_bytes = read_slice(&fw_path, TEMPLATE_LENIQ_BIN_OFFSET, TEMPLATE_LENIQ_BIN_SIZE);
    let leniq = LeniqArchive::parse(&leniq_bytes).unwrap();
    assert_eq!(leniq.lsc_tables.len(), 2); // LSCIQ2.BIN & LSCIQ3.BIN are real radial curves!
    assert!(!leniq.ldc_tables.is_empty());

    // Convert a synthetic RAW with real `LSCIQ.BIN` (skipped as 0x6FFE template) + real `LENIQ.BIN`
    // (applies calibrated fallback `LSCIQ2.BIN` to `OpcodeList2` and fitted `LDC` to `OpcodeList3`).
    let trailer = encode_icatch_trailer(32, 24, CfaPattern::Rggb).unwrap();
    let mut raw = vec![0u8; 32 * 24 * 2 + RAW_TRAILER_SIZE];
    for (i, px) in raw[..32 * 24 * 2]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .enumerate()
    {
        let v = 256u16 + ((i * 13) % 3500) as u16;
        px.copy_from_slice(&v.to_le_bytes());
    }
    raw[32 * 24 * 2..].copy_from_slice(&trailer);

    let dng = convert_raw_to_dng(
        &Raw2DngInputs {
            raw_bytes: &raw,
            lsciq_bytes: Some(&lsciq_bytes),
            leniq_bytes: Some(&leniq_bytes),
            ..Default::default()
        },
        &DngOptions {
            original_filename: Some("DSCF0001.RAW".to_string()),
            embed_warp: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(dng.lsc_table_applied.as_deref(), Some("LSCIQN3.BIN"));
    assert!(dng.warp_applied);
    let dng_check =
        verify_dng_integrity(&dng.dng_bytes, &raw[..32 * 24 * 2], &dng.raw_data_unique_id).unwrap();
    assert_eq!(dng_check.gain_map_count, 4);
    assert_eq!(dng_check.warp_opcode_count, 1);

    // 8. Real `COLD.BIN` + `LSCIQ.BIN` + `LENIQ.BIN` + stock `FW1` + stock `firmware.brn` seal a
    //    valid BackupManifest via the stock Ver.2.00 BusyBox `md5sums.txt` + `proc_mtd.txt` + `DONE` path.
    let isp_bytes = read_slice(&fw_path, ISP_OFFSET, ISP_SIZE as usize);
    let isp_md5 = md5_bytes(&isp_bytes);
    let proc_mtd = format!(
        "dev:    size   erasesize  name\nmtd0: {:08x} 00020000 \"isp\"\n",
        ISP_SIZE
    );
    let manifest = build_backup_manifest(&BackupVerificationInput {
        created_at_utc: "2026-12-23T20:30:00Z".to_string(),
        vfs_files: vec![
            ObservedVfsFile {
                vfs_path: COLD_BIN_VFS_PATH,
                pass1: Some(&cold_bytes),
                pass2: Some(&cold_bytes),
            },
            ObservedVfsFile {
                vfs_path: r"A:\RO_RES\DEFTPXL0.BIN",
                pass1: Some(b"dpxl0"),
                pass2: Some(b"dpxl0"),
            },
            ObservedVfsFile {
                vfs_path: r"A:\RO_RES\DEFTPXL1.BIN",
                pass1: Some(b"dpxl1"),
                pass2: Some(b"dpxl1"),
            },
            ObservedVfsFile {
                vfs_path: r"A:\RO_RES\DEFTPXL2.BIN",
                pass1: Some(b"dpxl2"),
                pass2: Some(b"dpxl2"),
            },
            ObservedVfsFile {
                vfs_path: r"A:\RO_RES\BPCAP.BIN",
                pass1: Some(b"bpcap"),
                pass2: Some(b"bpcap"),
            },
            ObservedVfsFile {
                vfs_path: LSCIQ_VFS_PATH,
                pass1: Some(&lsciq_bytes),
                pass2: Some(&lsciq_bytes),
            },
            ObservedVfsFile {
                vfs_path: LENIQ_VFS_PATH,
                pass1: Some(&leniq_bytes),
                pass2: None,
            },
        ],
        fw1_size: DRAM_CODE_SIZE,
        fw1_sha256: SHA256_STOCK_DRAM_CODE,
        mtd_partitions: vec![ObservedMtdPartition {
            name: "mtd0.bin".to_string(),
            size: ISP_SIZE,
            host_sha256: SHA256_STOCK_ISP,
            host_md5: Some(isp_md5),
            device_digest: MtdDeviceDigest::Md5(isp_md5),
        }],
        proc_mtd: Some(&proc_mtd),
        mtd_done: Some("ok count=1 hash=md5sum\n"),
        recovery_brn_size: rec.output_size,
        recovery_brn_sha256: rec.output_brn_sha256,
    })
    .unwrap();
    manifest.verify().unwrap();
    assert_eq!(manifest.mtd_partitions[0].sha256, SHA256_STOCK_ISP_HEX);
    assert_eq!(
        manifest.mtd_partitions[0].device_receipt_algo,
        MtdReceiptAlgorithm::Md5
    );
    assert_eq!(
        manifest.mtd_partitions[0].device_md5.as_deref(),
        Some(hex_encode_16(&isp_md5).as_str())
    );
}
