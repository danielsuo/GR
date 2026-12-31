//! Comprehensive deterministic test suite for `x5-core` covering `SPEC.md` §1–§8 invariants
//! (`I1`–`I6`), all pre-flight safety gates (`G1`–`G8`), all failure modes (`FM-01`–`FM-14`),
//! mock-USB Tier 0 / Tier 1 / Tier 2 (Path 2B & Path 2A) / `HDR3` restore workflows, `FIF1`
//! (`COLD.BIN`, `LSCIQ.BIN`, `LENIQ.BIN`) & `(4e,12m)` minifloat decoding, offline `raw2dng`
//! DNG 1.4 + JPEG EXIF/GPS/MakerNote + `.DAK` + `OpcodeList2`/`OpcodeList3`, and allowlist-only
//! non-PII `DiagnosticsSnapshot` + GitHub Issue URL generation.

use std::collections::VecDeque;

use gr_fw::targets::fujifilm_xhalf::constants::*;
use gr_fw::targets::fujifilm_xhalf::diagnostics::*;
use gr_fw::targets::fujifilm_xhalf::dng::*;
use gr_fw::targets::fujifilm_xhalf::error::{DiagnosticErrorCode, X5Error};
use gr_fw::targets::fujifilm_xhalf::exif::*;
use gr_fw::targets::fujifilm_xhalf::fif1::*;
use gr_fw::targets::fujifilm_xhalf::firmware::*;
use gr_fw::targets::fujifilm_xhalf::installer::*;
use gr_fw::targets::fujifilm_xhalf::registry::*;
use gr_fw::targets::fujifilm_xhalf::usb::*;
use sha2::{Digest, Sha256};

fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize().into()
}

// ---------------------------------------------------------------------------
// Synthetic FIF1 builders (`COLD.BIN`, calibrated/template `LSCIQ.BIN`, `LENIQ.BIN`)
// ---------------------------------------------------------------------------

/// Build a valid iCatch `FIF1` archive matching the exact X-HF1 firmware layout:
/// 16-B header (`u16 ck`, `u16 0x13f6`, `u16 0`, `u16 size_tag`, `"FIF1"`, `u32 count`)
/// plus `count * 16`-B directory entries (12-B NUL-padded ASCII name, `u32 size`)
/// padded to 64 B, followed by sequential 64-B-aligned member payloads.
fn build_fif1_archive(members: &[(&str, &[u8])]) -> Vec<u8> {
    let count = members.len();
    let dir_end = 0x10 + count * 0x10;
    let first_off = (dir_end + 0x3F) & !0x3F;
    let mut offsets = Vec::with_capacity(count);
    let mut cur = first_off;
    for &(_, body) in members {
        offsets.push(cur);
        cur += (body.len() + 0x3F) & !0x3F;
    }
    let total = cur;
    let mut buf = vec![0u8; total];
    buf[2..4].copy_from_slice(&0x13F6u16.to_le_bytes());
    let size_tag = u16::try_from(total - 8).unwrap_or(0xFFFF);
    buf[6..8].copy_from_slice(&size_tag.to_le_bytes());
    buf[8..12].copy_from_slice(b"FIF1");
    buf[12..16].copy_from_slice(&(count as u32).to_le_bytes());

    for (i, (&(name, body), &off)) in members.iter().zip(offsets.iter()).enumerate() {
        let base = 0x10 + i * 0x10;
        let nb = name.as_bytes();
        assert!(nb.len() <= 12);
        buf[base..base + nb.len()].copy_from_slice(nb);
        buf[base + 12..base + 16].copy_from_slice(&(body.len() as u32).to_le_bytes());
        buf[off..off + body.len()].copy_from_slice(body);
    }

    let ck: u16 = buf[2..first_off]
        .iter()
        .fold(0u16, |acc, &b| acc.wrapping_add(u16::from(b)));
    buf[0..2].copy_from_slice(&ck.to_le_bytes());
    buf
}

fn build_synthetic_cold_bin(retail_flag: u8, usb_mode: u16, serial_seed: u8) -> Vec<u8> {
    let mut colddata = [0u8; COLDDATA_SIZE];
    colddata[COLDDATA_RETAIL_FLAG_OFFSET] = retail_flag;
    colddata[0x10] = serial_seed;
    colddata[COLDDATA_USB_MODE_OFFSET..COLDDATA_USB_MODE_OFFSET + 2]
        .copy_from_slice(&usb_mode.to_le_bytes());
    // 4 entries -> 0x10 + 4*0x10 = 0x50 -> align64 = 0x80 (COLDDATA.BIN @ +0x80),
    // 0x80 + 0x400 + 3*0 = 0x480 or +1*0x40 = 0x4C0 (1,216 B, exact match to stock COLD.BIN).
    let bin = build_fif1_archive(&[
        ("COLDDATA.BIN", &colddata),
        ("COLDRSV1.BIN", &[0u8; 16]),
        ("COLDRSV2.BIN", &[]),
        ("COLDRSV3.BIN", &[]),
    ]);
    assert_eq!(bin.len(), 0x4C0);
    bin
}

/// Encode `val >= 1.0` into `(4e, 12m)` bias-7 minifloat for deterministic test grids.
fn encode_minifloat_4e12m(val: f32) -> u16 {
    assert!((0.5..256.0).contains(&val));
    let mut e = 7i32;
    let mut norm = val;
    while norm >= 2.0 {
        norm *= 0.5;
        e += 1;
    }
    while norm < 1.0 {
        norm *= 2.0;
        e -= 1;
    }
    let m = ((norm - 1.0) * 4096.0).round() as i32;
    let (e, m) = if m >= 4096 { (e + 1, 0) } else { (e, m) };
    (((e as u16) & 0xF) << 12) | ((m as u16) & 0xFFF)
}

/// Build a `38,464`-byte (`0x9640`) `LSCAAN*.BIN` / `LSCIQN*.BIN` member matching `SPEC.md` §6.3.
fn build_lsc_member(template_only: bool, corner_boost: f32) -> Vec<u8> {
    let mut buf = vec![0u8; 0x9640];
    buf[0..4].copy_from_slice(b"6500");
    buf[4..6].copy_from_slice(&0x0020u16.to_le_bytes());
    buf[6..8].copy_from_slice(&1u16.to_le_bytes());
    buf[16..20].copy_from_slice(&0x9628u32.to_le_bytes());
    buf[0x18..0x1C].copy_from_slice(b"PAR0");
    buf[0x1C..0x20].copy_from_slice(&0x18u32.to_le_bytes());
    buf[0x20..0x22].copy_from_slice(&80u16.to_le_bytes());
    buf[0x22..0x24].copy_from_slice(&60u16.to_le_bytes());
    buf[0x24..0x26].copy_from_slice(&4608u16.to_le_bytes());
    buf[0x26..0x28].copy_from_slice(&3456u16.to_le_bytes());
    buf[0x28] = 1;
    buf[0x29] = 1;
    buf[0x2A..0x2C].copy_from_slice(&12u16.to_le_bytes());
    buf[0x2C..0x2E].copy_from_slice(&4608u16.to_le_bytes());
    buf[0x2E..0x30].copy_from_slice(&3456u16.to_le_bytes());
    buf[0x38..0x3C].copy_from_slice(b"DAT0");
    buf[0x3C..0x40].copy_from_slice(&0x9600u32.to_le_bytes());

    let mut pos = 0x40usize;
    for gy in 0..60usize {
        let dy = (gy as f32 - 29.5) / 29.5;
        for gx in 0..80usize {
            let dx = (gx as f32 - 39.5) / 39.5;
            let r2 = 0.5 * (dx * dx + dy * dy);
            for ch in 0..4usize {
                let ch_bias = 1.0 + (ch as f32) * 0.01;
                let code = if template_only {
                    0x6FFEu16
                } else {
                    encode_minifloat_4e12m(ch_bias + corner_boost * r2)
                };
                buf[pos..pos + 2].copy_from_slice(&code.to_le_bytes());
                pos += 2;
            }
        }
    }
    assert_eq!(pos, buf.len());
    buf
}

fn build_calibrated_lsciq_bin() -> Vec<u8> {
    let cal0 = build_lsc_member(false, 0.85);
    let f28 = build_lsc_member(false, 1.10);
    let f40 = build_lsc_member(false, 0.55);
    let f56 = build_lsc_member(false, 0.35);
    build_fif1_archive(&[
        ("LSCAAN0.BIN", &cal0),
        ("LSCIQN1.BIN", &f28),
        ("LSCIQN2.BIN", &f40),
        ("LSCIQN3.BIN", &f56),
    ])
}

fn build_synthetic_raw(
    active_w: u16,
    active_h: u16,
    cfa: CfaPattern,
    base_level: u16,
    peak_level: u16,
) -> Vec<u8> {
    let trailer = encode_icatch_trailer(active_w, active_h, cfa).unwrap();
    let parsed_tr = IcatchTrailer::parse(&trailer).unwrap();
    let pixel_count = (parsed_tr.even_w as usize) * (parsed_tr.buf_h as usize);
    let mut out = Vec::with_capacity(pixel_count * 2 + RAW_TRAILER_SIZE);
    let span = (peak_level - base_level).max(1) as usize;
    for i in 0..pixel_count {
        let v = if i == 0 {
            peak_level
        } else {
            base_level + ((i * 17) % span) as u16
        };
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&trailer);
    out
}

// ---------------------------------------------------------------------------
// Deterministic Mock `UsbTransport` recording every wire packet & sleep
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum UsbEvent {
    Ep0Out {
        bm_request_type: u8,
        b_request: u8,
        w_value: u16,
        w_index: u16,
        w_length: u16,
        cmd: String,
    },
    Ep0In {
        bm_request_type: u8,
        b_request: u8,
        w_value: u16,
        w_index: u16,
        w_length: u16,
    },
    UvcXuSetCur {
        selector: u8,
        payload: Vec<u8>,
    },
    Sleep(u32),
}

struct MockUsb {
    info: UsbDeviceInfo,
    /// Queued `control_in` responses; when empty, returns a standard 1,024-B `status=1, Inputlen=0` ack.
    scripted_in: VecDeque<gr_fw::targets::fujifilm_xhalf::Result<Vec<u8>>>,
    /// Optional error injected on the Nth (0-based) `control_out`.
    fail_out_at: Option<usize>,
    out_count: usize,
    events: Vec<UsbEvent>,
}

impl MockUsb {
    fn apitest() -> Self {
        Self {
            info: UsbDeviceInfo {
                vendor_id: USB_VID_ICATCH,
                product_id: USB_PID_APITEST,
                mode: UsbCameraMode::ApiTest,
            },
            scripted_in: VecDeque::new(),
            fail_out_at: None,
            out_count: 0,
            events: Vec::new(),
        }
    }

    fn pccam() -> Self {
        Self {
            info: UsbDeviceInfo {
                vendor_id: USB_VID_ICATCH,
                product_id: USB_PID_PCCAM,
                mode: UsbCameraMode::PcCam,
            },
            scripted_in: VecDeque::new(),
            fail_out_at: None,
            out_count: 0,
            events: Vec::new(),
        }
    }

    fn g_dbg_frame(input_len: u32, status: u32) -> Vec<u8> {
        let mut buf = vec![0u8; EP0_G_DBG_LEN];
        buf[G_DBG_INPUTLEN_OFFSET..G_DBG_INPUTLEN_OFFSET + 4]
            .copy_from_slice(&input_len.to_le_bytes());
        buf[G_DBG_STATUS_OFFSET..G_DBG_STATUS_OFFSET + 4].copy_from_slice(&status.to_le_bytes());
        buf
    }

    fn sent_commands(&self) -> Vec<(u16, &str)> {
        self.events
            .iter()
            .filter_map(|e| match e {
                UsbEvent::Ep0Out { w_value, cmd, .. } => Some((*w_value, cmd.as_str())),
                _ => None,
            })
            .collect()
    }
}

impl UsbTransport for MockUsb {
    fn device_info(&self) -> gr_fw::targets::fujifilm_xhalf::Result<UsbDeviceInfo> {
        Ok(self.info)
    }

    fn control_out(
        &mut self,
        transfer: &Ep0OutTransfer,
    ) -> gr_fw::targets::fujifilm_xhalf::Result<()> {
        let idx = self.out_count;
        self.out_count += 1;
        if self.fail_out_at == Some(idx) {
            return Err(X5Error::UsbNoDevice);
        }
        // Assert exact 64-byte zero header and zero embedded/trailing NUL bytes on every packet.
        assert_eq!(&transfer.data()[..64], &[0u8; 64]);
        assert!(!transfer.command_bytes().contains(&0));
        let cmd = std::str::from_utf8(transfer.command_bytes())
            .unwrap()
            .to_string();
        self.events.push(UsbEvent::Ep0Out {
            bm_request_type: transfer.bm_request_type(),
            b_request: transfer.b_request(),
            w_value: transfer.w_value(),
            w_index: transfer.w_index(),
            w_length: transfer.w_length(),
            cmd,
        });
        Ok(())
    }

    fn control_in(
        &mut self,
        request: &Ep0InRequest,
    ) -> gr_fw::targets::fujifilm_xhalf::Result<Vec<u8>> {
        self.events.push(UsbEvent::Ep0In {
            bm_request_type: request.bm_request_type(),
            b_request: request.b_request(),
            w_value: request.w_value(),
            w_index: request.w_index(),
            w_length: request.w_length(),
        });
        self.scripted_in
            .pop_front()
            .unwrap_or_else(|| Ok(Self::g_dbg_frame(0, 1)))
    }

    fn uvc_xu_set_cur(
        &mut self,
        selector: u8,
        payload: &[u8],
    ) -> gr_fw::targets::fujifilm_xhalf::Result<()> {
        self.events.push(UsbEvent::UvcXuSetCur {
            selector,
            payload: payload.to_vec(),
        });
        Ok(())
    }

    fn sleep_ms(&mut self, ms: u32) {
        self.events.push(UsbEvent::Sleep(ms));
    }
}

// ---------------------------------------------------------------------------
// Valid baseline fixtures for Gate `G1`–`G8` matrix testing
// ---------------------------------------------------------------------------

fn make_valid_backup_manifest() -> BackupManifest {
    let cold = build_synthetic_cold_bin(1, 0x0008, 0x42);
    let lsc = build_calibrated_lsciq_bin();
    let sample_cal = b"per-camera-calibration-payload".as_slice();
    let standalone_cd = [0x08u8; COLDDATA_SIZE];

    let mut vfs = Vec::new();
    for spec in &HDR3_SPECS {
        let data: Option<&[u8]> = match spec.vfs_path {
            COLD_BIN_VFS_PATH => Some(&cold),
            LSCIQ_VFS_PATH => Some(&lsc),
            // Exercise copy-if-present absence on BOOTLSC.BIN while providing all other HDR3 files.
            r"A:\RO_RES\IQ\BOOTLSC.BIN" => None,
            _ => Some(sample_cal),
        };
        vfs.push(ObservedVfsFile {
            vfs_path: spec.vfs_path,
            pass1: data,
            pass2: if spec.two_pass_critical { data } else { None },
        });
    }
    // Provide two-pass verified standalone COLDDATA.BIN; leave LENIQ.BIN & BADPIX.BIN absent.
    vfs.push(ObservedVfsFile {
        vfs_path: STANDALONE_COLDDATA_VFS_PATH,
        pass1: Some(&standalone_cd),
        pass2: Some(&standalone_cd),
    });

    let mtd0_hash = sha256(b"mtd0-isp-readonly-dump");
    let mtd1_hash = sha256(b"mtd1-bootparam-readonly-dump");

    build_backup_manifest(&BackupVerificationInput {
        created_at_utc: "2026-12-23T20:00:00Z".to_string(),
        vfs_files: vfs,
        fw1_size: DRAM_CODE_SIZE,
        fw1_sha256: SHA256_STOCK_DRAM_CODE,
        mtd_partitions: vec![
            ObservedMtdPartition {
                name: "mtd0.bin".to_string(),
                size: ISP_SIZE,
                host_sha256: mtd0_hash,
                host_md5: None,
                device_digest: MtdDeviceDigest::Sha256(mtd0_hash),
            },
            ObservedMtdPartition {
                name: "mtd1.bin".to_string(),
                size: 65_536,
                host_sha256: mtd1_hash,
                host_md5: None,
                device_digest: MtdDeviceDigest::Sha256(mtd1_hash),
            },
        ],
        proc_mtd: Some(&format!(
            "dev:    size   erasesize  name\nmtd0: {:08x} 00020000 \"isp\"\nmtd1: 00010000 00010000 \"bootparam\"\n",
            ISP_SIZE
        )),
        mtd_done: Some("ok count=2 hash=sha256sum\n"),
        recovery_brn_size: BRN_SIZE,
        recovery_brn_sha256: SHA256_STOCK_BRN,
    })
    .unwrap()
}

fn make_valid_preflight_fixtures() -> (
    VerifiedStockFirmware,
    BackupManifest,
    Tier0RawReceipt,
    PatchProfile,
    PatchedBrnReceipt,
    BrnReadbackReceipt,
) {
    let stock = VerifiedStockFirmware {
        size: FPUPDATE_SIZE,
        sha256: SHA256_STOCK_FPUPDATE,
        isp_sha256: SHA256_STOCK_ISP,
        dram_code_sha256: SHA256_STOCK_DRAM_CODE,
    };
    let manifest = make_valid_backup_manifest();
    let raw = build_synthetic_raw(16, 12, CfaPattern::Rggb, 256, 3800);
    let tier0 = verify_tier0_raw_capture(&raw).unwrap();
    let profile = PatchProfile::p1();
    let build = PatchedBrnReceipt {
        profile_id: "p1".to_string(),
        bump_subversion: false,
        input_fpupdate_sha256: SHA256_STOCK_FPUPDATE,
        output_size: BRN_SIZE,
        output_brn_sha256: SHA256_BRN_P1_V6,
        output_dram_sha256: SHA256_DRAM_P1_V6,
        output_isp_sha256: SHA256_STOCK_ISP,
        brn_checksum: 0x03B1_D3C0,
        output_sum_u32: 0,
        modified_fw_offsets: vec![BRN_CHECKSUM_OFFSET, PATCH_P1_FW_OFFSET],
        modified_byte_count: 2,
    };
    let readback = BrnReadbackReceipt {
        size: BRN_SIZE,
        sha256: SHA256_BRN_P1_V6,
        isp_sha256: SHA256_STOCK_ISP,
        brn_checksum: 0x03B1_D3C0,
        sum_u32: 0,
    };
    (stock, manifest, tier0, profile, build, readback)
}

// ===========================================================================
// 1. Constants, PatchProfile extensibility & checksum invariants (I1, I3, I4)
// ===========================================================================

#[test]
fn spec_offsets_va_mappings_and_hdr3_table_exact() {
    assert_eq!(FPUPDATE_SIZE, 165_795_434);
    assert_eq!(BRN_SIZE, 165_794_154);
    assert_eq!(FPUPDATE_SIZE - BRN_SIZE, 0x500);
    assert_eq!(ISP_OFFSET, 0x0000_0200);
    assert_eq!(ISP_END, 0x000A_2C00);
    assert_eq!(ISP_SIZE, 666_112);
    assert_eq!(DRAM_CODE_OFFSET, 0x08FE_3D20);
    assert_eq!(DRAM_CODE_SIZE, 14_910_464);
    assert_eq!(dram_va_to_fw_offset(PATCH_P1_VA), Some(0x0911_003C));
    assert_eq!(dram_va_to_fw_offset(PATCH_P2_VA), Some(0x0917_8D24));
    assert_eq!(dram_va_to_fw_offset(PATCH_V0_VA), Some(0x08FE_46C0));
    assert_eq!(dram_va_to_fw_offset(0x3FFF_FFFF), None);
    assert_eq!(
        dram_va_to_fw_offset(DRAM_LOAD_BASE_VA + DRAM_CODE_SIZE as u32),
        None
    );
    assert_eq!(HDR3_SPECS.len(), 21);
    assert_eq!(HDR3_SPECS[0].vfs_path, r"A:\RO_RES\COLD.BIN");
    assert!(HDR3_SPECS[0].mandatory && HDR3_SPECS[0].two_pass_critical);
    assert_eq!(HDR3_SPECS[14].vfs_path, r"A:\RO_RES\IQ\LSCIQ.BIN");
    assert!(HDR3_SPECS[14].mandatory && HDR3_SPECS[14].two_pass_critical);
    assert_eq!(HDR3_SPECS[20].vfs_path, r"B:\USER_RES\LOG_FMT0.BIN");
}

#[test]
fn patch_profile_extensibility_and_boundary_guards() {
    // Built-in P1, P1+V0, P2, P2+V0 match SPEC.md §4.4 verbatim.
    assert_eq!(
        PatchProfile::p1().expected_brn_checksum().unwrap(),
        0x03B1_D3C0
    );
    assert_eq!(
        PatchProfile::p1()
            .with_version_bump(true)
            .expected_brn_checksum()
            .unwrap(),
        0x03B1_D3BF
    );
    assert_eq!(
        PatchProfile::p2().expected_brn_checksum().unwrap(),
        0x2C12_63C4
    );
    assert_eq!(
        PatchProfile::p2()
            .with_version_bump(true)
            .expected_brn_checksum()
            .unwrap(),
        0x2C12_63C3
    );

    // Extensible multi-word DRAM CODE custom profile (e.g. P2 + rawFmt override at 0x4015ee34, §4.3.1).
    let w_p2 = WordPatch::new(PATCH_P2_VA, 0x0A00_0004, 0xE1A0_0000, "p2");
    let w_fmt = WordPatch::new(0x4015_EE34, 0x01A0_0003, 0xE3A0_0004, "rawFmt=4");
    let multi = PatchProfile::custom(
        "p2_rawfmt4",
        "P2 + BAYER_16_BIT",
        vec![w_p2.clone(), w_fmt],
        true,
    )
    .unwrap();
    let validated = multi.validate().unwrap();
    assert_eq!(validated.len(), 3); // sorted: V0, rawFmt, P2
    assert_eq!(validated[0].fw_offset(), Some(PATCH_V0_FW_OFFSET));
    assert_eq!(validated[1].fw_offset(), Some(0x0914_2B54));
    assert_eq!(validated[2].fw_offset(), Some(PATCH_P2_FW_OFFSET));
    let expected_ck = recompute_brn_checksum(
        STOCK_BRN_CHECKSUM,
        &[
            (PATCH_V0_STOCK_WORD, PATCH_V0_PATCHED_WORD),
            (0x01A0_0003, 0xE3A0_0004),
            (0x0A00_0004, 0xE1A0_0000),
        ],
    );
    assert_eq!(multi.expected_brn_checksum().unwrap(), expected_ck);

    // Hard-reject out-of-DRAM VAs (I1/I2), unaligned VA, no-op word, empty edits, duplicate VAs, and V0 collision.
    for bad in [
        WordPatch::new(0x0000_0200, 1, 2, "below_dram"),
        WordPatch::new(0x3FFF_FFFC, 1, 2, "just_below_dram"),
        WordPatch::new(DRAM_LOAD_END_VA, 1, 2, "after_dram"),
        WordPatch::new(PATCH_P1_VA + 2, 1, 2, "unaligned"),
        WordPatch::new(PATCH_P1_VA, 0x1234, 0x1234, "noop"),
    ] {
        assert!(PatchProfile::custom("bad", "bad", vec![bad], false).is_err());
    }
    assert!(PatchProfile::custom("empty", "empty", vec![], false).is_err());
    assert!(PatchProfile::custom("dup", "dup", vec![w_p2.clone(), w_p2], false).is_err());
    assert!(PatchProfile::custom(
        "v0dup",
        "v0dup",
        vec![WordPatch::new(PATCH_V0_VA, 1, 2, "v0")],
        true,
    )
    .is_err());
}

#[test]
fn brn_checksum_hasher_handles_non_4byte_tail_and_arbitrary_chunks() {
    // 10 bytes (2 mod 4, exactly like BRN_SIZE = 0x09e1d16a): [w0][ck][b8, b9]
    let mut img = vec![0x11, 0x22, 0x33, 0x44, 0, 0, 0, 0, 0xAA, 0xBB];
    let partial = brn_sum_u32(&img);
    let ck = 0u32.wrapping_sub(partial);
    img[4..8].copy_from_slice(&ck.to_le_bytes());
    assert_eq!(brn_sum_u32(&img), 0);

    for chunk_size in [1usize, 2, 3, 4, 5, 7, 10] {
        let mut h = BrnChecksumHasher::new();
        for c in img.chunks(chunk_size) {
            h.update(c);
        }
        assert_eq!(h.finalize(), 0, "failed for chunk_size={chunk_size}");
    }
}

// ===========================================================================
// 2. USB EP0 `0xC2` / `0xC0` & UVC `CS = 0x1C` stack-safety guards (`I6`, §3.3)
// ===========================================================================

#[test]
fn usb_command_length_quote_nul_and_smuggle_guards() {
    // wValue = 1 (LinuxCmd / wifi cmd): strict 1..=58, no '"', '\0', '\r', '\n'.
    assert!(LinuxCmd::new("").is_err());
    assert!(LinuxCmd::new("a").is_ok());
    let ok_58 = "a".repeat(58);
    assert_eq!(LinuxCmd::new(&ok_58).unwrap().len(), 58);
    for bad_len in [59usize, 60, 63, 64, 69, 77, 82, 85, 110, 127] {
        let err = LinuxCmd::new("a".repeat(bad_len)).unwrap_err();
        assert_eq!(err.diagnostic_code(), DiagnosticErrorCode::EUsbCmdInvalid);
    }
    for forbidden in ["echo \"hi\"", "id\0", "id\n", "id\r", "id\x7f", "id\t"] {
        assert!(
            LinuxCmd::new(forbidden).is_err(),
            "must reject {forbidden:?}"
        );
    }

    // Wire layout of wValue = 1 transfer: 64 zero bytes + raw ASCII (no trailing NUL).
    let pkt = LinuxCmd::new("id >/media/diskd/v2.txt")
        .unwrap()
        .to_ep0_transfer();
    assert_eq!(pkt.bm_request_type(), 0x40);
    assert_eq!(pkt.b_request(), 0xC2);
    assert_eq!(pkt.w_value(), 1);
    assert_eq!(pkt.w_index(), 0x100D);
    assert_eq!(pkt.w_length(), 64 + 23);
    assert_eq!(pkt.data().len(), 64 + 23);
    assert_eq!(&pkt.data()[..64], &[0u8; 64]);
    assert_eq!(&pkt.data()[64..], b"id >/media/diskd/v2.txt");

    // wValue = 0 (ThreadxCmd / cmd>): strict 1..=127, printable ASCII only.
    assert!(ThreadxCmd::new("").is_err());
    assert!(ThreadxCmd::new("a".repeat(127)).is_ok());
    assert!(ThreadxCmd::new("a".repeat(128)).is_err());
    for forbidden in ["raw 1\0", "raw 1\n", "raw 1\r", "raw\t1"] {
        assert!(ThreadxCmd::new(forbidden).is_err());
    }

    // wifi linux 5 <tok>: strict 1..=61, no whitespace.
    assert!(Linux5Token::new("").is_err());
    assert!(Linux5Token::new("x".repeat(61)).is_ok());
    assert!(Linux5Token::new("x".repeat(62)).is_err());
    assert!(Linux5Token::new("sh /var/a").is_err());
    assert_eq!(
        Linux5Token::new("x".repeat(61))
            .unwrap()
            .to_threadx_cmd()
            .len(),
        13 + 61
    );

    // Anti-smuggling: direct `wifi cmd ...` and `wifi linux 5 ...` via wValue=0 or UVC MUST also
    // enforce the 58-B / 61-B / 63-B `param[64]` stack limits!
    assert!(ThreadxCmd::new(format!("wifi cmd \"{}\"", "a".repeat(58))).is_ok());
    assert!(ThreadxCmd::new(format!("wifi cmd \"{}\"", "a".repeat(59))).is_err());
    assert!(ThreadxCmd::new(format!("wifi cmd {}", "a".repeat(59))).is_err());
    assert!(ThreadxCmd::new("wifi cmd \"unterminated").is_err());
    assert!(ThreadxCmd::new(format!("wifi linux 5 {}", "x".repeat(61))).is_ok());
    assert!(ThreadxCmd::new(format!("wifi linux 5 {}", "x".repeat(62))).is_err());
    // cmdTokenize collapses unquoted inter-token runs of spaces into single spaces in `r4`, while
    // still capping `param` at 63 B (`5 <61>` == 63 B ok; `5 <62>` == 64 B rejected; `0x05 <58>` == 63 B ok).
    assert!(ThreadxCmd::new(format!("wifi linux 5   {}", "x".repeat(61))).is_ok());
    assert!(ThreadxCmd::new(format!("wifi linux 5   {}", "x".repeat(62))).is_err());
    assert!(ThreadxCmd::new(format!("wifi linux 0x05 {}", "x".repeat(58))).is_ok());
    assert!(ThreadxCmd::new(format!("wifi linux 0x05 {}", "x".repeat(59))).is_err());
    assert!(UvcCmd::new(format!("wifi cmd \"{}\"", "a".repeat(59))).is_err());

    // UVC CS = 0x1C: 1..=120 ASCII + 4-byte [03 FF 00 00] prefix + 1-byte trailing NUL.
    assert!(UvcCmd::new("").is_err());
    assert!(UvcCmd::new("a".repeat(120)).is_ok());
    assert!(UvcCmd::new("a".repeat(121)).is_err());
    let xu = UvcCmd::new("raw 1").unwrap().to_xu_payload();
    assert_eq!(xu, b"\x03\xff\x00\x00raw 1\x00");

    // Canonical SPEC.md commands & exact byte lengths.
    let [c1, c2] = linux_mount_diskd_cmds();
    assert_eq!(c1.as_str(), "mkdir -p /media/diskd");
    assert_eq!(c1.len(), 21);
    assert_eq!(
        c2.as_str(),
        "/usr/sbin/ampmount -o direct_rw -o disk=D /media/diskd &"
    );
    assert_eq!(c2.len(), 56);
    assert_eq!(
        linux_run_mtd_backup_cmd().as_str(),
        "sh /media/diskd/X5_BACKUP/dump_mtd.sh"
    );
    assert_eq!(linux_run_mtd_backup_cmd().len(), 37);
    assert_eq!(
        linux5_run_mtd_backup_token().as_str(),
        "sh</media/diskd/X5_BACKUP/dump_mtd.sh"
    );
    assert_eq!(linux5_run_mtd_backup_token().len(), 37);

    let stubs = path_2b_ram_stub_cmds();
    let stub_strs: Vec<&str> = stubs.iter().map(ThreadxCmd::as_str).collect();
    assert_eq!(
        stub_strs,
        vec![
            "w l 0x40583fc0 0xe3a00000",
            "w l 0x40583fc4 0xe12fff1e",
            "dcachewb 0x40583fc0 0x40",
            "w l 0x4048622c 0xe1a00000",
            "dcachewb 0x40486220 0x40",
        ]
    );

    // Exhaustive Invariant I6: cmdTokenize (`0x401ef390`, `"`/`'`, max 23 args) + all
    // WiFiMonitor_Dispatch (`0x406185f0`, table `0x40c0de48`) arms on both ThreadxCmd & UvcCmd.
    let assert_cmd_rejected = |s: &str| {
        assert!(
            ThreadxCmd::new(s).is_err(),
            "ThreadxCmd should reject {s:?}"
        );
        if s.len() <= MAX_UVC_CMD_LEN {
            assert!(UvcCmd::new(s).is_err(), "UvcCmd should reject {s:?}");
        }
    };
    let assert_cmd_accepted = |s: &str| {
        assert!(ThreadxCmd::new(s).is_ok(), "ThreadxCmd should accept {s:?}");
        if s.len() <= MAX_UVC_CMD_LEN {
            assert!(UvcCmd::new(s).is_ok(), "UvcCmd should accept {s:?}");
        }
    };

    // 1. Named entries `ipctest` and `btgp` + catch-all (`WiFiMonitor_PassToLinux`) param[64] cap.
    assert_cmd_rejected(&format!("wifi foo {}", "a".repeat(80)));
    assert_cmd_accepted(&format!("wifi foo {}", "a".repeat(58))); // r4 = "foo <58> " = 63 B
    assert_cmd_rejected(&format!("wifi foo {}", "a".repeat(59))); // r4 = 64 B (loses NUL)
    assert_cmd_accepted("wifi ipctest");
    assert_cmd_accepted(&format!("wifi ipctest {}", "a".repeat(63)));
    assert_cmd_rejected(&format!("wifi ipctest {}", "a".repeat(64)));
    assert_cmd_rejected(&format!("wifi ipctest {}", "a".repeat(80)));
    assert_cmd_accepted("wifi btgp");
    assert_cmd_accepted(&format!("wifi btgp {}", "a".repeat(63)));
    assert_cmd_rejected(&format!("wifi btgp {}", "a".repeat(64)));
    assert_cmd_rejected(&format!("wifi btgp {}", "a".repeat(80)));
    assert_cmd_accepted("wifi linux");
    assert_cmd_accepted(&format!("wifi linux 1 {}", "a".repeat(61)));
    assert_cmd_rejected(&format!("wifi linux 1 {}", "a".repeat(62)));

    // 2. Quoted token bypasses (`"` and `'`, adjacent quotes, embedded spaces, unterminated quotes).
    assert_cmd_rejected(&format!("wifi \"cmd\" {}", "a".repeat(80)));
    assert_cmd_rejected(&format!("'wifi' cmd {}", "a".repeat(80)));
    assert_cmd_rejected(&format!("wifi 'cmd' {}", "a".repeat(80)));
    assert_cmd_rejected(&format!("\"wifi\"\"cmd\" {}", "a".repeat(59)));
    assert_cmd_accepted(&format!("wifi cmd '{}'", "a".repeat(58)));
    assert_cmd_rejected(&format!("wifi cmd '{}'", "a".repeat(59)));
    assert_cmd_rejected("wifi cmd 'echo \"hi\"'");
    assert_cmd_rejected("wifi cmd a b");
    assert_cmd_rejected("wifi \"cmd id\"");
    assert_cmd_rejected(&format!("wifi \"ipctest\" {}", "a".repeat(64)));
    assert_cmd_rejected(&format!("'wifi' 'btgp' '{}'", "a".repeat(64)));
    assert_cmd_rejected(&format!("wifi \"linux\" 5 {}", "a".repeat(62)));
    assert_cmd_accepted(&format!("wifi \"linux\" \"0x5\" {}", "a".repeat(59))); // "0x5 <59>" = 63 B
    assert_cmd_rejected(&format!("wifi \"linux\" \"0x5\" {}", "a".repeat(60))); // "0x5 <60>" = 64 B
    assert_cmd_rejected("wifi linux 05 \"/a b\"");
    assert_cmd_rejected("wifi linux 5xyz /var/x");
    assert_cmd_rejected("wifi linux \"\" 5 /var/x");
    assert_cmd_rejected("wifi \"linux 5\" /var/x");
    assert_cmd_rejected("wifi linux -0xfffffffb /var/x");
    assert_cmd_rejected("wifi cmd \"unterminated");
    assert_cmd_rejected("wifi cmd 'unterminated");
    assert_cmd_rejected("raw '1");

    // 3. Bare `wifi` (`argv[1] == NULL`), empty subcommand, 16-B sp+0x00 tag cap, and argc <= 23.
    for bare in [
        "wifi",
        "  wifi  ",
        "\"wifi\"",
        "'wifi'",
        "   ",
        "wifi \"\"",
        "wifi ''",
        "wifi \"  \"",
    ] {
        assert_cmd_rejected(bare);
    }
    assert_cmd_accepted(&format!("wifi {}", "t".repeat(15)));
    assert_cmd_rejected(&format!("wifi {}", "t".repeat(16)));
    let argc_23 = vec!["a"; 23].join(" ");
    let argc_24 = vec!["a"; 24].join(" ");
    assert_cmd_accepted(&argc_23);
    assert_cmd_rejected(&argc_24);

    // 4. `dcachewb` (`0x402fad00`) strictly requires `va > 0x40000000` and aligned in-range end.
    assert!(gr_fw::targets::fujifilm_xhalf::usb::cmd_dcachewb(0x4000_0000, 0x20).is_err());
    assert!(gr_fw::targets::fujifilm_xhalf::usb::cmd_dcachewb(0x4000_0020, 0x20).is_ok());
    assert!(
        gr_fw::targets::fujifilm_xhalf::usb::cmd_dcachewb(DRAM_LOAD_END_VA - 0x20, 0x20).is_ok()
    );
    assert!(
        gr_fw::targets::fujifilm_xhalf::usb::cmd_dcachewb(DRAM_LOAD_END_VA - 0x20, 0x40).is_err()
    );
    assert_eq!(
        gr_fw::targets::fujifilm_xhalf::usb::cmd_snap().as_str(),
        "snap cap"
    );
}

#[test]
fn g_dbg_poller_handles_busy_transition_and_all_error_codes() {
    let policy = PollPolicy {
        poll_interval_ms: 5,
        max_polls: 4,
    };

    // Busy (Inputlen=5, status=0) -> Busy (Inputlen=0, status=0) -> Completed (Inputlen=0, status=1).
    let mut usb = MockUsb::apitest();
    usb.scripted_in.push_back(Ok(MockUsb::g_dbg_frame(5, 0)));
    usb.scripted_in.push_back(Ok(MockUsb::g_dbg_frame(0, 0)));
    usb.scripted_in.push_back(Ok(MockUsb::g_dbg_frame(0, 1)));
    let mut sess = CommandSession::open_apitest(&mut usb).unwrap();
    sess.exec_threadx(&ThreadxCmd::new("raw 1").unwrap(), policy)
        .unwrap();
    assert_eq!(sess.commands_acked(), 1);

    // Short read (< 1024 B) rejected.
    let mut usb = MockUsb::apitest();
    usb.scripted_in.push_back(Ok(vec![0u8; 512]));
    let err = CommandSession::open_apitest(&mut usb)
        .unwrap()
        .exec_threadx(&ThreadxCmd::new("raw 1").unwrap(), policy)
        .unwrap_err();
    assert_eq!(err.diagnostic_code(), DiagnosticErrorCode::EUsbEp0ShortRead);

    // status == 2, status == 5, unexpected status == 9, and timeout.
    for (frame, expected_code) in [
        (
            MockUsb::g_dbg_frame(0, 2),
            DiagnosticErrorCode::EUsbEp0Status2,
        ),
        (
            MockUsb::g_dbg_frame(0, 5),
            DiagnosticErrorCode::EUsbEp0Status5,
        ),
        (
            MockUsb::g_dbg_frame(0, 9),
            DiagnosticErrorCode::EUsbEp0UnexpectedStatus,
        ),
    ] {
        let mut usb = MockUsb::apitest();
        usb.scripted_in.push_back(Ok(frame));
        let err = CommandSession::open_apitest(&mut usb)
            .unwrap()
            .exec_threadx(&ThreadxCmd::new("raw 1").unwrap(), policy)
            .unwrap_err();
        assert_eq!(err.diagnostic_code(), expected_code);
    }

    let mut usb = MockUsb::apitest();
    for _ in 0..4 {
        usb.scripted_in.push_back(Ok(MockUsb::g_dbg_frame(5, 0)));
    }
    let err = CommandSession::open_apitest(&mut usb)
        .unwrap()
        .exec_threadx(&ThreadxCmd::new("raw 1").unwrap(), policy)
        .unwrap_err();
    assert_eq!(err.diagnostic_code(), DiagnosticErrorCode::EUsbTimeout);
}

// ===========================================================================
// 3. Mock-USB Tier 0, Tier 1, Tier 2 (Path 2B & Path 2A) & Failure Modes FM-01..FM-14
// ===========================================================================

#[test]
fn tier0_apitest_and_uvc_execute_with_zero_nand_writes() {
    let mut usb = MockUsb::apitest();
    let rec = execute_tier0_trial(
        &mut usb,
        &Tier0Config {
            enable: true,
            trigger_capture: true,
            transport: ControlTransportKind::ApiTest,
            poll_policy: PollPolicy::DEFAULT,
        },
    )
    .unwrap();
    assert_eq!(rec.nand_bytes_written, 0);
    assert_eq!(rec.commands_sent, vec!["raw 1", "mode 0x21", "snap cap"]);

    // Disable sends only `raw 0` even if trigger_capture is true.
    let mut usb = MockUsb::apitest();
    let off = execute_tier0_trial(
        &mut usb,
        &Tier0Config {
            enable: false,
            trigger_capture: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(off.commands_sent, vec!["raw 0"]);

    // Path 1B UVC fallback on `2aad:6503`.
    let mut uvc = MockUsb::pccam();
    let uvc_rec = execute_tier0_trial(
        &mut uvc,
        &Tier0Config {
            enable: true,
            trigger_capture: false,
            transport: ControlTransportKind::Uvc,
            poll_policy: PollPolicy::DEFAULT,
        },
    )
    .unwrap();
    assert_eq!(uvc_rec.commands_sent, vec!["raw 1"]);
    assert_eq!(
        uvc.events,
        vec![UsbEvent::UvcXuSetCur {
            selector: 0x1C,
            payload: b"\x03\xff\x00\x00raw 1\x00".to_vec(),
        }]
    );

    // Wrong USB mode rejected fail-closed.
    let err = execute_tier0_trial(&mut uvc, &Tier0Config::default()).unwrap_err();
    assert_eq!(err.diagnostic_code(), DiagnosticErrorCode::EUsbWrongDevice);
}

#[test]
fn tier1_camera_dump_is_strictly_read_only_across_both_linux_bridges() {
    for bridge in [LinuxRootBridge::AbilityWifi, LinuxRootBridge::SystemIpcd] {
        let mut usb = MockUsb::apitest();
        let receipt = execute_tier1_camera_dump(
            &mut usb,
            &Tier1DumpConfig {
                linux_bridge: bridge,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(receipt.nand_bytes_written, 0);
        assert_eq!(receipt.pass1_vfs_copies, 21 + 3);
        assert!(receipt.pass2_vfs_copies >= 9);
        assert!(receipt.mtd_script_invoked);

        let sent = usb.sent_commands();
        assert_eq!(sent.len(), receipt.total_commands_acked as usize);
        for &(wval, cmd) in &sent {
            if wval == 0 {
                assert!(cmd.len() <= 127);
                // Zero NAND flash writes or VFS A:/B: mutations permitted in Tier 1 (I2).
                assert!(
                    !cmd.starts_with("rsvfww"),
                    "forbidden NAND write in Tier 1: {cmd}"
                );
                assert!(
                    !cmd.starts_with("w "),
                    "forbidden RAM poke in Tier 1: {cmd}"
                );
                if cmd.starts_with("copy ") {
                    let parts: Vec<&str> = cmd.split(' ').collect();
                    assert_eq!(parts.len(), 3);
                    assert!(parts[1].starts_with(r"A:\") || parts[1].starts_with(r"B:\"));
                    assert!(parts[2].starts_with(r"D:\X5_BACKUP\VFS"));
                }
            } else {
                assert_eq!(wval, 1);
                assert!(cmd.len() <= 58, "I6 violation: {cmd}");
            }
        }
        assert!(usb.events.contains(&UsbEvent::Sleep(LINUX_BOOT_SETTLE_MS)));
        assert!(usb
            .events
            .contains(&UsbEvent::Sleep(LINUX_AMPMOUNT_SETTLE_MS)));
    }
}

#[test]
fn preflight_gates_g1_through_g8_and_failure_modes_fm01_to_fm14() {
    // FM-01: BootKey slide-switch mask 0x00300002 (STILL/MOVIE=MOVIE + FLASH=ON + [PLAY]).
    assert!(matches_clbt_boot_key(0x0030_0002));
    assert!(matches_clbt_boot_key(0x0030_0002 | 0x8000_0000));
    assert!(!matches_clbt_boot_key(0x0000_0002)); // only [PLAY]
    assert!(!matches_clbt_boot_key(0x0010_0002)); // missing FLASH
    assert!(!matches_clbt_boot_key(0x0020_0002)); // missing MOVIE
    assert!(!matches_clbt_boot_key(0x0030_0000)); // missing [PLAY]

    // FM-02: 0-byte EnableTest.txt rejected; >= 1 byte accepted.
    assert_eq!(
        validate_enable_test_sentinel(b"")
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::ESdSentinelInvalid
    );
    validate_enable_test_sentinel(ENABLE_TEST_CANONICAL_CONTENT).unwrap();

    // FM-03: Mid-sequence USB disconnect in Path 2B halts immediately without continuing.
    let (stock, manifest, tier0, profile, build, readback) = make_valid_preflight_fixtures();
    let staged_ok = StagedInstallArtifact::Path2b {
        build: build.clone(),
        sd_readback: readback.clone(),
    };
    let base_in = PreflightInput {
        stock_fw: &stock,
        backup_manifest: &manifest,
        tier0_receipt: Some(&tier0),
        profile: &profile,
        staged: &staged_ok,
        battery_percent: 80,
        sd_free_headroom_bytes: MIN_INSTALL_SD_HEADROOM_BYTES,
        fresh_boot_confirmed: true,
    };
    let approved_2b = evaluate_preflight_gates(&base_in).unwrap();
    assert!(approved_2b.gate_report().all_passed());

    let mut flaky_usb = MockUsb::apitest();
    flaky_usb.fail_out_at = Some(2);
    let err = execute_tier2_path_2b(&mut flaky_usb, &approved_2b, PollPolicy::DEFAULT).unwrap_err();
    assert_eq!(err.diagnostic_code(), DiagnosticErrorCode::EUsbNoDevice);
    assert_eq!(flaky_usb.sent_commands().len(), 2);

    // FM-04: Truncated or corrupted .RAW rejected fail-closed.
    let mut trunc_raw = build_synthetic_raw(16, 12, CfaPattern::Rggb, 256, 3000);
    trunc_raw.remove(0);
    assert!(parse_raw_file(&trunc_raw).is_err());
    assert!(verify_tier0_raw_capture(&trunc_raw).is_err());

    // FM-05 (G1 & G2): Wrong stock firmware or non-Ver.2.00 live camera FW1 blocked.
    let mut bad_stock = stock.clone();
    bad_stock.sha256[0] ^= 0xFF;
    let (rep, err) = evaluate_preflight_gates(&PreflightInput {
        stock_fw: &bad_stock,
        ..base_in.clone()
    })
    .unwrap_err();
    assert_eq!(rep.last().unwrap().gate, GateId::G1);
    assert_eq!(
        err.diagnostic_code(),
        DiagnosticErrorCode::EFwSha256Mismatch
    );

    let mut wrong_cam_fw1 = manifest.clone();
    wrong_cam_fw1.fw1.sha256 = "00".repeat(32);
    let (rep, err) = evaluate_preflight_gates(&PreflightInput {
        backup_manifest: &wrong_cam_fw1,
        ..base_in.clone()
    })
    .unwrap_err();
    assert_eq!(rep.last().unwrap().gate, GateId::G2);
    assert_eq!(
        err.diagnostic_code(),
        DiagnosticErrorCode::EBackupFw1Mismatch
    );

    // FM-08 (G3 & G4): Missing Tier-0 capture or tampered/incomplete backup manifest blocked.
    let (rep, err) = evaluate_preflight_gates(&PreflightInput {
        tier0_receipt: None,
        ..base_in.clone()
    })
    .unwrap_err();
    assert_eq!(rep.last().unwrap().gate, GateId::G3);
    assert_eq!(
        err.diagnostic_code(),
        DiagnosticErrorCode::ETier0NotVerified
    );

    let mut tampered_manifest = manifest.clone();
    tampered_manifest.created_at_utc = "2099-01-01T00:00:00Z".to_string();
    let (rep, err) = evaluate_preflight_gates(&PreflightInput {
        backup_manifest: &tampered_manifest,
        ..base_in.clone()
    })
    .unwrap_err();
    assert_eq!(rep.last().unwrap().gate, GateId::G4);
    assert_eq!(
        err.diagnostic_code(),
        DiagnosticErrorCode::EBackupManifestInvalid
    );

    // JSON round-trip of valid BackupManifest succeeds; editing 1 char fails verification.
    let json = manifest.to_json_pretty().unwrap();
    let round = BackupManifest::from_json_verified(&json).unwrap();
    assert_eq!(round, manifest);
    let corrupted_json = json.replacen("\"mtd0.bin\"", "\"mtd9.bin\"", 1);
    assert!(BackupManifest::from_json_verified(&corrupted_json).is_err());

    // FM-11 (G5): Stage-1 ISP modification or unallowlisted diff offset hard-blocked.
    let mut isp_touched = build.clone();
    isp_touched.output_isp_sha256[31] ^= 1;
    let staged_bad_isp = StagedInstallArtifact::Path2b {
        build: isp_touched,
        sd_readback: readback.clone(),
    };
    let (rep, err) = evaluate_preflight_gates(&PreflightInput {
        staged: &staged_bad_isp,
        ..base_in.clone()
    })
    .unwrap_err();
    assert_eq!(rep.last().unwrap().gate, GateId::G5);
    assert_eq!(err.diagnostic_code(), DiagnosticErrorCode::EFwIspModified);

    let mut extra_diff = build.clone();
    extra_diff.modified_fw_offsets.push(0x0911_0040);
    let staged_extra_diff = StagedInstallArtifact::Path2b {
        build: extra_diff,
        sd_readback: readback.clone(),
    };
    let (rep, err) = evaluate_preflight_gates(&PreflightInput {
        staged: &staged_extra_diff,
        ..base_in.clone()
    })
    .unwrap_err();
    assert_eq!(rep.last().unwrap().gate, GateId::G5);
    assert_eq!(err.diagnostic_code(), DiagnosticErrorCode::EFwDiffViolation);

    // FM-06 & FM-07 (G6): Bit flip on SD read-back and non-zero brn sum_u32 hard-blocked.
    let mut flipped_rb = readback.clone();
    flipped_rb.sha256[0] ^= 0x80;
    let staged_flip = StagedInstallArtifact::Path2b {
        build: build.clone(),
        sd_readback: flipped_rb,
    };
    let (rep, err) = evaluate_preflight_gates(&PreflightInput {
        staged: &staged_flip,
        ..base_in.clone()
    })
    .unwrap_err();
    assert_eq!(rep.last().unwrap().gate, GateId::G6);
    assert_eq!(
        err.diagnostic_code(),
        DiagnosticErrorCode::ESdReadbackMismatch
    );

    let mut bad_sum_rb = readback.clone();
    bad_sum_rb.sum_u32 = 1;
    let staged_bad_sum = StagedInstallArtifact::Path2b {
        build: build.clone(),
        sd_readback: bad_sum_rb,
    };
    let (rep, err) = evaluate_preflight_gates(&PreflightInput {
        staged: &staged_bad_sum,
        ..base_in.clone()
    })
    .unwrap_err();
    assert_eq!(rep.last().unwrap().gate, GateId::G6);
    assert_eq!(
        err.diagnostic_code(),
        DiagnosticErrorCode::EFwChecksumNonzero
    );

    // FM-10 (G7): Battery 79% rejected, SD headroom (512 MiB - 1) rejected.
    let (rep, err) = evaluate_preflight_gates(&PreflightInput {
        battery_percent: 79,
        ..base_in.clone()
    })
    .unwrap_err();
    assert_eq!(rep.last().unwrap().gate, GateId::G7);
    assert_eq!(err.diagnostic_code(), DiagnosticErrorCode::EBatteryLow);

    let (rep, err) = evaluate_preflight_gates(&PreflightInput {
        sd_free_headroom_bytes: MIN_INSTALL_SD_HEADROOM_BYTES - 1,
        ..base_in.clone()
    })
    .unwrap_err();
    assert_eq!(rep.last().unwrap().gate, GateId::G7);
    assert_eq!(err.diagnostic_code(), DiagnosticErrorCode::ESdLowSpace);

    // FM-09 (G8): Unconfirmed fresh boot (stale I-cache hazard) blocked for Path 2B.
    let (rep, err) = evaluate_preflight_gates(&PreflightInput {
        fresh_boot_confirmed: false,
        ..base_in.clone()
    })
    .unwrap_err();
    assert_eq!(rep.last().unwrap().gate, GateId::G8);
    assert_eq!(err.diagnostic_code(), DiagnosticErrorCode::EBootNotFresh);

    // Happy-path Tier 2 Path 2B delivers the exact 5 volatile RAM-stub + dcachewb commands.
    let mut ok_usb = MockUsb::apitest();
    let rec_2b = execute_tier2_path_2b(&mut ok_usb, &approved_2b, PollPolicy::DEFAULT).unwrap();
    assert_eq!(rec_2b.commands_acked.len(), 5);
    assert_eq!(rec_2b.camera_fingerprint, manifest.camera_fingerprint);
    assert!(execute_tier2_path_2a(
        &mut ok_usb,
        &approved_2b,
        DEFAULT_FW1_SCRATCH_VA,
        PollPolicy::DEFAULT
    )
    .is_err());

    // FM-12: Tier 2 Path 2A executes rsvfww + immediate rsvfwr/write, detects read-back mismatch,
    // and executes in-session stock FW1.BIN restore cleanly.
    let staged_2a = StagedInstallArtifact::Path2a {
        build: PatchedDramReceipt {
            profile_id: "p1".to_string(),
            bump_subversion: false,
            input_fpupdate_sha256: SHA256_STOCK_FPUPDATE,
            input_isp_sha256: SHA256_STOCK_ISP,
            output_size: DRAM_CODE_SIZE,
            output_dram_sha256: SHA256_DRAM_P1_V6,
            modified_dram_offsets: vec![PATCH_P1_DRAM_OFFSET],
            modified_byte_count: 1,
        },
        sd_readback_size: DRAM_CODE_SIZE,
        sd_readback_sha256: SHA256_DRAM_P1_V6,
    };
    let approved_2a = evaluate_preflight_gates(&PreflightInput {
        staged: &staged_2a,
        ..base_in
    })
    .unwrap();
    let mut usb_2a = MockUsb::apitest();
    let rec_2a = execute_tier2_path_2a(
        &mut usb_2a,
        &approved_2a,
        DEFAULT_FW1_SCRATCH_VA,
        PollPolicy::DEFAULT,
    )
    .unwrap();
    assert_eq!(
        rec_2a.commands_acked,
        vec![
            r"rsvfww D:\X5_DRAM.BIN",
            "rsvfwr 0x44000000 0x0e38400",
            r"write D:\X5_VERIFY.BIN 0x44000000 0x0e38400",
        ]
    );
    verify_path_2a_readback(&approved_2a, DRAM_CODE_SIZE, &SHA256_DRAM_P1_V6).unwrap();
    let mut bad_verify = SHA256_DRAM_P1_V6;
    bad_verify[15] ^= 0x01;
    assert_eq!(
        verify_path_2a_readback(&approved_2a, DRAM_CODE_SIZE, &bad_verify)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EPath2aVerifyMismatch
    );
    let restore_cmd = execute_path_2a_restore_stock_fw1(&mut usb_2a, PollPolicy::DEFAULT).unwrap();
    assert_eq!(restore_cmd, r"rsvfww D:\X5_BACKUP\NAND\FW1.BIN");

    // FM-13: Post-recovery HDR3 calibration restore copies all 20 present HDR3 + standalone COLDDATA.BIN.
    let restore_cmds = plan_hdr3_restore_commands(&manifest).unwrap();
    assert_eq!(restore_cmds.len(), 20 + 1);
    assert_eq!(
        restore_cmds[0].as_str(),
        r"copy D:\X5_BACKUP\VFS\A\RO_RES\COLD.BIN A:\RO_RES\COLD.BIN"
    );
    assert_eq!(
        restore_cmds.last().unwrap().as_str(),
        r"copy D:\X5_BACKUP\VFS\A\RO_RES\COLDDATA.BIN A:\RO_RES\COLDDATA.BIN"
    );
    assert!(plan_hdr3_restore_commands(&tampered_manifest).is_err());

    // FM-13b: Hardened Path R3 fails closed on missing/corrupt/duplicate SD sources (0 USB writes),
    // copies + dumps post-copy `D:\X5_BACKUP\VFS_VERIFY\...` under LONG_IO, and verifies read-back.
    let expected_hdr3 = expected_hdr3_restore_files(&manifest).unwrap();
    let valid_digests: Vec<Hdr3FileDigest> = expected_hdr3
        .iter()
        .map(|r| Hdr3FileDigest {
            vfs_path: r.vfs_path.clone(),
            size: r.size,
            sha256: r.sha256.clone().unwrap(),
        })
        .collect();
    let mut usb_r3 = MockUsb::apitest();
    assert!(execute_hdr3_restore(
        &mut usb_r3,
        &manifest,
        &valid_digests[1..],
        PollPolicy::LONG_IO
    )
    .is_err());
    assert!(usb_r3.sent_commands().is_empty());
    let mut bad_digests = valid_digests.clone();
    bad_digests[0].sha256 = "00".repeat(32);
    assert!(
        execute_hdr3_restore(&mut usb_r3, &manifest, &bad_digests, PollPolicy::LONG_IO).is_err()
    );
    assert!(usb_r3.sent_commands().is_empty());
    let mut dup_digests = valid_digests.clone();
    dup_digests.push(valid_digests[0].clone());
    assert!(verify_hdr3_restore_sources(&manifest, &dup_digests).is_err());
    let r3_receipt =
        execute_hdr3_restore(&mut usb_r3, &manifest, &valid_digests, PollPolicy::LONG_IO).unwrap();
    assert_eq!(r3_receipt.restored_files, 21);
    assert_eq!(r3_receipt.readback_dumped_files, 21);
    let r3_sent = usb_r3.sent_commands();
    assert_eq!(r3_sent.len(), 42);
    assert_eq!(
        r3_sent[21].1,
        r"copy A:\RO_RES\COLD.BIN D:\X5_BACKUP\VFS_VERIFY\A\RO_RES\COLD.BIN"
    );
    assert_eq!(
        verify_hdr3_restore_readback(&manifest, &valid_digests).unwrap(),
        21
    );
    assert!(verify_hdr3_restore_readback(&manifest, &bad_digests).is_err());

    // FM-14: Master header & IAB footer reject tampered magic/fields.
    assert!(verify_master_header(&[0u8; 512]).is_err());
    assert!(verify_iab_footer(&[0u8; IAB_FOOTER_SIZE]).is_err());
}

#[test]
fn tier1_backup_manifest_rejects_every_corruption_class() {
    let cold = build_synthetic_cold_bin(1, 0x0008, 0x99);
    let lsc = build_calibrated_lsciq_bin();
    let mtd_h = sha256(b"mtd0");

    let dpxl = b"deftpxl0-fixture";
    let dpxl1 = b"deftpxl1-fixture";
    let dpxl2 = b"deftpxl2-fixture";

    let make_base = || BackupVerificationInput {
        created_at_utc: "2026-12-23T20:00:00Z".to_string(),
        vfs_files: vec![
            ObservedVfsFile {
                vfs_path: COLD_BIN_VFS_PATH,
                pass1: Some(&cold),
                pass2: Some(&cold),
            },
            ObservedVfsFile {
                vfs_path: r"A:\RO_RES\DEFTPXL0.BIN",
                pass1: Some(dpxl),
                pass2: Some(dpxl),
            },
            ObservedVfsFile {
                vfs_path: r"A:\RO_RES\DEFTPXL1.BIN",
                pass1: Some(dpxl1),
                pass2: Some(dpxl1),
            },
            ObservedVfsFile {
                vfs_path: r"A:\RO_RES\DEFTPXL2.BIN",
                pass1: Some(dpxl2),
                pass2: Some(dpxl2),
            },
            ObservedVfsFile {
                vfs_path: r"A:\RO_RES\BPCAP.BIN",
                pass1: Some(b"bpcap-fixture"),
                pass2: Some(b"bpcap-fixture"),
            },
            ObservedVfsFile {
                vfs_path: LSCIQ_VFS_PATH,
                pass1: Some(&lsc),
                pass2: Some(&lsc),
            },
        ],
        fw1_size: DRAM_CODE_SIZE,
        fw1_sha256: SHA256_STOCK_DRAM_CODE,
        mtd_partitions: vec![ObservedMtdPartition {
            name: "mtd0.bin".to_string(),
            size: 1024,
            host_sha256: mtd_h,
            host_md5: None,
            device_digest: MtdDeviceDigest::Sha256(mtd_h),
        }],
        proc_mtd: None,
        mtd_done: None,
        recovery_brn_size: BRN_SIZE,
        recovery_brn_sha256: SHA256_STOCK_BRN,
    };

    // Minimal (only mandatory 5 HDR3 files present; 16 optional HDR3 absent) succeeds and reports
    // exact X4 present/absent counts (never conflates absent optional records with verified files).
    let minimal = build_backup_manifest(&make_base()).unwrap();
    assert!(minimal.cold_bin.stock_usb_mode);
    assert!(minimal.lsciq.per_unit_calibrated);
    assert!(HDR3_SPECS.iter().all(|s| s.two_pass_critical));
    let min_inv = minimal.hdr3_inventory();
    assert_eq!(min_inv.total_records, 21);
    assert_eq!(min_inv.mandatory_present_count, 5);
    assert_eq!(min_inv.optional_present_count, 0);
    assert_eq!(min_inv.present_count, 5);
    assert_eq!(min_inv.absent_optional_count, 16);
    assert_eq!(min_inv.dual_read_verified_count, 5);
    assert_eq!(
        min_inv.summary_line(),
        "5 present (5 mandatory + 0 optional), 16 optional absent / 21 HDR3 records"
    );

    // X4: 5 mandatory + 10 present optional + 6 absent optional -> passes iff all 15 present files
    // have matching pass-1 & pass-2 SHA-256, and reports exact breakdown.
    let opt_bytes = b"optional-hdr3-payload-v1";
    let opt_bad = b"optional-hdr3-payload-v2";
    let mut x4_in = make_base();
    for spec in HDR3_SPECS.iter().filter(|s| !s.mandatory).take(10) {
        x4_in.vfs_files.push(ObservedVfsFile {
            vfs_path: spec.vfs_path,
            pass1: Some(opt_bytes),
            pass2: Some(opt_bytes),
        });
    }
    let x4_manifest = build_backup_manifest(&x4_in).unwrap();
    let x4_inv = x4_manifest.hdr3_inventory();
    assert_eq!(x4_inv.total_records, 21);
    assert_eq!(x4_inv.present_count, 15);
    assert_eq!(x4_inv.mandatory_present_count, 5);
    assert_eq!(x4_inv.optional_present_count, 10);
    assert_eq!(x4_inv.absent_optional_count, 6);
    assert_eq!(x4_inv.dual_read_verified_count, 15);
    assert_eq!(
        x4_inv.summary_line(),
        "15 present (5 mandatory + 10 optional), 6 optional absent / 21 HDR3 records"
    );

    // X4: missing pass-2 on ANY present optional HDR3 file (e.g. BPVIDEO0.BIN) -> E_BACKUP_HASH_MISMATCH.
    let mut x4_no_p2 = x4_in.clone();
    x4_no_p2.vfs_files.last_mut().unwrap().pass2 = None;
    assert_eq!(
        build_backup_manifest(&x4_no_p2)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EBackupHashMismatch
    );

    // X4: pass-1 vs pass-2 mismatch on ANY present optional HDR3 file -> E_BACKUP_HASH_MISMATCH.
    let mut x4_bad_p2 = x4_in.clone();
    x4_bad_p2.vfs_files.last_mut().unwrap().pass2 = Some(opt_bad);
    assert_eq!(
        build_backup_manifest(&x4_bad_p2)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EBackupHashMismatch
    );

    // Missing COLD.BIN -> E_BACKUP_MISSING_FILE.
    let mut no_cold = make_base();
    no_cold.vfs_files.remove(0);
    assert_eq!(
        build_backup_manifest(&no_cold)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EBackupMissingFile
    );

    // Pass-1 vs Pass-2 mismatch on COLD.BIN -> E_BACKUP_HASH_MISMATCH.
    let cold_diff = build_synthetic_cold_bin(1, 0x0008, 0xAA);
    let mut p2_mismatch = make_base();
    p2_mismatch.vfs_files[0].pass2 = Some(&cold_diff);
    assert_eq!(
        build_backup_manifest(&p2_mismatch)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EBackupHashMismatch
    );

    // Missing Pass-2 on critical file -> E_BACKUP_HASH_MISMATCH.
    let mut no_p2 = make_base();
    no_p2.vfs_files[0].pass2 = None;
    assert_eq!(
        build_backup_manifest(&no_p2).unwrap_err().diagnostic_code(),
        DiagnosticErrorCode::EBackupHashMismatch
    );

    // MTD host vs device SHA-256 mismatch -> E_BACKUP_HASH_MISMATCH.
    let mut bad_mtd = make_base();
    bad_mtd.mtd_partitions[0].host_sha256[0] ^= 1;
    assert_eq!(
        build_backup_manifest(&bad_mtd)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EBackupHashMismatch
    );

    // Missing/wrong recovery firmware.brn -> E_BACKUP_RECOVERY_MISSING.
    let mut bad_rec = make_base();
    bad_rec.recovery_brn_sha256[0] ^= 1;
    assert_eq!(
        build_backup_manifest(&bad_rec)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EBackupRecoveryMissing
    );

    // Non-stock COLDDATA[0x6a] USB mode (low nibble != 8) accurately flagged.
    let apitest_cold = build_synthetic_cold_bin(1, 0x0004, 0x99);
    let mut toggled = make_base();
    toggled.vfs_files[0].pass1 = Some(&apitest_cold);
    toggled.vfs_files[0].pass2 = Some(&apitest_cold);
    let toggled_m = build_backup_manifest(&toggled).unwrap();
    assert!(!toggled_m.cold_bin.stock_usb_mode);

    // parse_sha256sums & parse_md5sums reject path traversal/duplicates and accept GNU/BusyBox formats.
    let line = format!(
        "{}  mtd0.bin\n{} *mtd1.bin\n",
        "ab".repeat(32),
        "cd".repeat(32)
    );
    assert_eq!(parse_sha256sums(&line).unwrap().len(), 2);
    assert!(parse_sha256sums(&format!("{}  ../evil.bin\n", "ab".repeat(32))).is_err());
    assert!(parse_sha256sums("").is_err());

    let md5_line = format!(
        "{}  mtd0.bin\n{} *mtd1.bin\n",
        "ab".repeat(16),
        "cd".repeat(16)
    );
    assert_eq!(parse_md5sums(&md5_line).unwrap().len(), 2);
    assert!(parse_md5sums(&format!("{}  ../evil.bin\n", "ab".repeat(16))).is_err());
    assert!(parse_md5sums(&format!("{0}  mtd0.bin\n{0}  mtd0.bin\n", "ab".repeat(16))).is_err());
    assert!(parse_md5sums("").is_err());

    // BusyBox v1.23.2 `md5sums.txt` fallback path (stock Ver.2.00 rootfs without `sha256sum`):
    // verifies on-device MD5 + `proc_mtd.txt` exact partition sizes + atomic `DONE` sentinel while
    // sealing canonical host SHA-256 as `MtdPartitionRecord.sha256`.
    let mtd_payload = b"busybox-v1.23.2-mtd0-image-payload";
    let mtd_sha = sha256(mtd_payload);
    let mtd_md5 = md5_bytes(mtd_payload);
    let proc_mtd_txt = format!(
        "dev:    size   erasesize  name\nmtd0: {:08x} 00020000 \"loader\"\n",
        mtd_payload.len()
    );
    let mut md5_in = make_base();
    md5_in.mtd_partitions = vec![ObservedMtdPartition {
        name: "mtd0.bin".to_string(),
        size: mtd_payload.len() as u64,
        host_sha256: mtd_sha,
        host_md5: Some(mtd_md5),
        device_digest: MtdDeviceDigest::Md5(mtd_md5),
    }];
    md5_in.proc_mtd = Some(&proc_mtd_txt);
    md5_in.mtd_done = Some("ok count=1 hash=md5sum\n");
    let md5_manifest = build_backup_manifest(&md5_in).unwrap();
    assert_eq!(
        md5_manifest.mtd_partitions[0].sha256,
        hex_encode_32(&mtd_sha)
    );
    assert_eq!(
        md5_manifest.mtd_partitions[0].device_receipt_algo,
        MtdReceiptAlgorithm::Md5
    );
    assert_eq!(
        md5_manifest.mtd_partitions[0].device_md5.as_deref(),
        Some(hex_encode_16(&mtd_md5).as_str())
    );
    let md5_json = md5_manifest.to_json_pretty().unwrap();
    assert_eq!(
        BackupManifest::from_json_verified(&md5_json).unwrap(),
        md5_manifest
    );

    // 1-bit flip in BusyBox device MD5, missing host_md5, wrong DONE count/algo, and truncated or
    // missing proc_mtd.txt partition all fail closed.
    let mut flipped_md5 = md5_in.clone();
    flipped_md5.mtd_partitions[0].host_md5.as_mut().unwrap()[15] ^= 1;
    assert_eq!(
        build_backup_manifest(&flipped_md5)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EBackupHashMismatch
    );
    let mut missing_host_md5 = md5_in.clone();
    missing_host_md5.mtd_partitions[0].host_md5 = None;
    assert_eq!(
        build_backup_manifest(&missing_host_md5)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EBackupMtdMismatch
    );
    let mut wrong_done = md5_in.clone();
    wrong_done.mtd_done = Some("ok count=2 hash=md5sum\n");
    assert_eq!(
        build_backup_manifest(&wrong_done)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EBackupMtdMismatch
    );
    let mut wrong_algo_done = md5_in.clone();
    wrong_algo_done.mtd_done = Some("ok count=1 hash=sha256sum\n");
    assert_eq!(
        build_backup_manifest(&wrong_algo_done)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EBackupMtdMismatch
    );
    let mut wrong_proc_size = md5_in.clone();
    wrong_proc_size.proc_mtd =
        Some("dev:    size   erasesize  name\nmtd0: 00080000 00020000 \"loader\"\n");
    assert_eq!(
        build_backup_manifest(&wrong_proc_size)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EBackupMtdMismatch
    );
    let mut missing_proc_part = md5_in.clone();
    let two_part_proc = format!("{proc_mtd_txt}mtd1: 00040000 00020000 \"kernel\"\n");
    missing_proc_part.proc_mtd = Some(&two_part_proc);
    assert_eq!(
        build_backup_manifest(&missing_proc_part)
            .unwrap_err()
            .diagnostic_code(),
        DiagnosticErrorCode::EBackupMtdMismatch
    );

    // Official RFC 1321 §A.5 MD5 test vectors + arbitrary streaming chunk sizes.
    for (msg, expected_hex) in [
        ("", "d41d8cd98f00b204e9800998ecf8427e"),
        ("a", "0cc175b9c0f1b6a831c399e269772661"),
        ("abc", "900150983cd24fb0d6963f7d28e17f72"),
        ("message digest", "f96b697d7cb7938d525a2f31aaf161d0"),
        (
            "abcdefghijklmnopqrstuvwxyz",
            "c3fcd3d76192e4007dfb496cca67e13b",
        ),
        (
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
            "d174ab98d277d9f5a5611c2c9f419d9f",
        ),
        (
            "12345678901234567890123456789012345678901234567890123456789012345678901234567890",
            "57edf4a22be3c955ac49da2e2107b67a",
        ),
    ] {
        assert_eq!(hex_encode_16(&md5_bytes(msg.as_bytes())), expected_hex);
        for chunk_len in [1usize, 3, 7, 55, 56, 63, 64, 65] {
            let mut h = Md5Hasher::new();
            for chunk in msg.as_bytes().chunks(chunk_len) {
                h.update(chunk);
            }
            assert_eq!(hex_encode_16(&h.finalize()), expected_hex);
        }
    }

    // DUMP_MTD_SCRIPT invariants: explicit PATH, sha256sum -> md5sum fallback, atomic DONE.tmp -> DONE,
    // and FUSE `/usr/bin/fusermount -u /media/diskd` unmount matching `/etc/init.d/ampmount`.
    assert!(DUMP_MTD_SCRIPT.contains("command -v sha256sum"));
    assert!(DUMP_MTD_SCRIPT.contains("HASH_CMD=md5sum"));
    assert!(DUMP_MTD_SCRIPT.contains("$OUT/md5sums.txt"));
    assert!(DUMP_MTD_SCRIPT.contains("mv \"$OUT/DONE.tmp\" \"$OUT/DONE\""));
    assert!(DUMP_MTD_SCRIPT.contains("/usr/bin/fusermount -u /media/diskd"));

    // Execute DUMP_MTD_SCRIPT end-to-end under POSIX `/bin/sh` with `sha256sum` absent (BusyBox
    // v1.23.2 environment: only `cat`, `mkdir`, `rm`, `mv`, `sync`, `mount`, `md5sum`) and verify
    // the emitted `md5sums.txt` + `proc_mtd.txt` + `DONE` pass host verification cleanly.
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        use std::process::Command;

        let tmp = std::env::temp_dir().join(format!(
            "x5-dump-mtd-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let bin_dir = tmp.join("bb_bin");
        let proc_dir = tmp.join("proc");
        let dev_dir = tmp.join("dev");
        let diskd_dir = tmp.join("diskd");
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::create_dir_all(&proc_dir).unwrap();
        std::fs::create_dir_all(&dev_dir).unwrap();
        std::fs::create_dir_all(&diskd_dir).unwrap();

        let find_tool = |name: &str| {
            ["/usr/bin", "/bin", "/usr/sbin", "/sbin"]
                .iter()
                .map(|d| std::path::PathBuf::from(d).join(name))
                .find(|p| p.is_file())
        };
        let required_tools = ["sh", "cat", "mkdir", "rm", "mv", "sync", "mount", "md5sum"];
        if required_tools.iter().all(|t| find_tool(t).is_some()) {
            for t in required_tools {
                symlink(find_tool(t).unwrap(), bin_dir.join(t)).unwrap();
            }
            // Confirm `sha256sum` is NOT present in our simulated BusyBox v1.23.2 PATH.
            assert!(!bin_dir.join("sha256sum").exists());

            let p0 = b"simulated-mtd0-bootloader-bytes!";
            let p1 = vec![0xA5u8; 4096];
            std::fs::write(dev_dir.join("mtd0ro"), p0).unwrap();
            std::fs::write(dev_dir.join("mtd1ro"), &p1).unwrap();
            std::fs::write(
                proc_dir.join("mtd"),
                format!(
                    "dev:    size   erasesize  name\nmtd0: {:08x} 00010000 \"boot\"\nmtd1: {:08x} 00010000 \"rootfs\"\n",
                    p0.len(),
                    p1.len()
                ),
            )
            .unwrap();
            for name in ["cmdline", "cpuinfo", "meminfo"] {
                std::fs::write(proc_dir.join(name), format!("{name}-stub\n")).unwrap();
            }

            let harnessed = DUMP_MTD_SCRIPT
                .replace(
                    "PATH=/usr/sbin:/usr/bin:/sbin:/bin",
                    &format!("PATH={}", bin_dir.display()),
                )
                .replace("/media/diskd", &diskd_dir.to_string_lossy())
                .replace("/proc/", &format!("{}/", proc_dir.display()))
                .replace("[ -c ", "[ -f ")
                .replace("/dev/mtd", &format!("{}/mtd", dev_dir.display()))
                .replace(
                    "/usr/bin/fusermount",
                    &format!("{}/fusermount", bin_dir.display()),
                );
            let script_file = tmp.join("dump_mtd.sh");
            std::fs::write(&script_file, &harnessed).unwrap();

            let run = Command::new(bin_dir.join("sh"))
                .arg(&script_file)
                .env("PATH", &bin_dir)
                .output()
                .unwrap();
            assert!(
                run.status.success(),
                "DUMP_MTD_SCRIPT exited {}: stderr={}",
                run.status,
                String::from_utf8_lossy(&run.stderr)
            );

            let out_mtd = diskd_dir.join("X5_BACKUP/MTD");
            assert!(!out_mtd.join("sha256sums.txt").exists());
            let done_txt = std::fs::read_to_string(out_mtd.join("DONE")).unwrap();
            let done = parse_mtd_done_sentinel(&done_txt).unwrap();
            assert_eq!(done.count, 2);
            assert_eq!(done.algorithm, MtdReceiptAlgorithm::Md5);

            let md5_txt = std::fs::read_to_string(out_mtd.join("md5sums.txt")).unwrap();
            let proc_txt = std::fs::read_to_string(out_mtd.join("proc_mtd.txt")).unwrap();
            let parsed_md5 = parse_md5sums(&md5_txt).unwrap();
            assert_eq!(parsed_md5.len(), 2);

            let mut obs = Vec::new();
            for (name, dev_md5) in parsed_md5 {
                let data = std::fs::read(out_mtd.join(&name)).unwrap();
                obs.push(ObservedMtdPartition {
                    name,
                    size: data.len() as u64,
                    host_sha256: sha256(&data),
                    host_md5: Some(md5_bytes(&data)),
                    device_digest: MtdDeviceDigest::Md5(dev_md5),
                });
            }
            let mut bb_in = make_base();
            bb_in.mtd_partitions = obs;
            bb_in.proc_mtd = Some(&proc_txt);
            bb_in.mtd_done = Some(&done_txt);
            let sealed = build_backup_manifest(&bb_in).unwrap();
            assert_eq!(sealed.mtd_partitions.len(), 2);
            assert_eq!(sealed.mtd_partitions[0].sha256, hex_encode_32(&sha256(p0)));
            assert_eq!(sealed.mtd_partitions[1].sha256, hex_encode_32(&sha256(&p1)));
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

// ===========================================================================
// 4. FIF1, `(4e,12m)` Minifloat, EXIF/GPS/MakerNote & Offline `raw2dng` DNG 1.4 (§6)
// ===========================================================================

#[test]
fn minifloat_4e12m_and_lsc_edge_clamped_gainmaps() {
    // SPEC.md §6.3: gain(v) = (1.0 + (v & 0x0FFF)/4096.0) * 2^(((v >> 12) & 0x0F) - 7).
    assert_eq!(decode_minifloat_4e12m(0x0000), 1.0 / 128.0);
    assert!((decode_minifloat_4e12m(0x7000) - 1.0).abs() < 1e-12);
    assert!((decode_minifloat_4e12m(0x6FFE) - 0.999_755_859_375).abs() < 1e-12);
    assert!((decode_minifloat_4e12m(0x8000) - 2.0).abs() < 1e-12);
    assert!((decode_minifloat_4e12m(0x8800) - 3.0).abs() < 1e-12);
    assert!((decode_minifloat_4e12m(0xAFFF) - 15.998_046_875).abs() < 1e-12);

    // Template-only 0x6FFE placeholder archive is flagged uncalibrated and never applied as GainMap.
    let tmpl_bin = build_fif1_archive(&[("LSCIQ1.BIN", &build_lsc_member(true, 0.0))]);
    let tmpl = LscArchive::parse(&tmpl_bin).unwrap();
    assert!(!tmpl.has_calibrated_per_unit());
    assert!(tmpl.select_table(Some(2.8)).is_none());
    assert!(
        encode_opcode_list2_gain_maps(&tmpl.tables[0], CfaPattern::Rggb, 3648, 4864, 4.0).is_err()
    );

    // Calibrated 3-table LSCIQ.BIN selects aperture-appropriate table and edge-clamps on 3648x4864.
    // Per-unit calibrated `LSCAAN0.BIN` takes precedence; nominal-only selects by aperture stop!
    let cal_bin = build_calibrated_lsciq_bin();
    let cal = LscArchive::parse(&cal_bin).unwrap();
    assert!(cal.has_calibrated_per_unit());
    assert_eq!(cal.select_table(Some(2.8)).unwrap().name, "LSCAAN0.BIN");
    let nom_bin = build_fif1_archive(&[
        ("LSCIQN1.BIN", &build_lsc_member(false, 1.10)),
        ("LSCIQN2.BIN", &build_lsc_member(false, 0.55)),
        ("LSCIQN3.BIN", &build_lsc_member(false, 0.35)),
    ]);
    let nom = LscArchive::parse(&nom_bin).unwrap();
    assert_eq!(nom.select_table(Some(2.8)).unwrap().name, "LSCIQN1.BIN");
    assert_eq!(nom.select_table(Some(4.0)).unwrap().name, "LSCIQN2.BIN");
    assert_eq!(nom.select_table(Some(8.0)).unwrap().name, "LSCIQN3.BIN");

    let op2 =
        encode_opcode_list2_gain_maps(&cal.tables[0], CfaPattern::Rggb, 4864, 3648, 4.0).unwrap();
    // 4-B count + 4 * (16-B header + 76-B GainMap header + 60*80*4 f32 gains) = 77,172 B.
    assert_eq!(op2.len(), 4 + 4 * (16 + 76 + 60 * 80 * 4));
    assert_eq!(u32::from_be_bytes([op2[0], op2[1], op2[2], op2[3]]), 4);
}

/// Build a minimal synthetic JPEG with APP1 Exif (IFD0 + ExifIFD + GPSIFD + Fujifilm MakerNote).
fn build_synthetic_jpeg_with_exif_gps_fuji() -> Vec<u8> {
    let mut tiff = Vec::new();
    tiff.extend_from_slice(b"II");
    tiff.extend_from_slice(&42u16.to_le_bytes());
    tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD0 @ 8

    // IFD0 @ 8: 3 entries (Orientation=6, ExifIFD, GPSIFD) -> 2 + 36 + 4 = 42 B (ends @ 50).
    let exif_ifd_off = 50u32;
    // ExifIFD @ 50: 4 entries (ExposureTime, FNumber, ISO=400, MakerNote) -> 2 + 48 + 4 = 54 B (ends @ 104).
    let gps_ifd_off = 104u32;
    // GPSIFD @ 104: 2 entries (GPSLatitudeRef="N\0", GPSLatitude) -> 2 + 24 + 4 = 30 B (ends @ 134).
    let data_off = 134u32;

    let push_entry = |buf: &mut Vec<u8>, tag: u16, ty: u16, cnt: u32, val: [u8; 4]| {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&cnt.to_le_bytes());
        buf.extend_from_slice(&val);
    };

    // IFD0
    tiff.extend_from_slice(&3u16.to_le_bytes());
    push_entry(&mut tiff, 0x0112, 3, 1, [6, 0, 0, 0]); // Orientation = 6
    push_entry(&mut tiff, 0x8769, 4, 1, exif_ifd_off.to_le_bytes()); // ExifIFD
    push_entry(&mut tiff, 0x8825, 4, 1, gps_ifd_off.to_le_bytes()); // GPSIFD
    tiff.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(tiff.len(), exif_ifd_off as usize);

    // Out-of-line pool offsets:
    // exp_time @ 134 (8 B: 1/250), fnumber @ 142 (8 B: 28/10), makernote @ 150 (48 B), gps_lat @ 198 (24 B)
    let exp_off = data_off;
    let fn_off = exp_off + 8;
    let mn_off = fn_off + 8;
    // Fujifilm MakerNote: "FUJIFILM" (8) + u32(12) (4) + u16(2) (2) + 2*12 (24) + u32(0) (4) + 3*u32 WB (12) = 54 B
    let mut mn = Vec::new();
    mn.extend_from_slice(b"FUJIFILM");
    mn.extend_from_slice(&12u32.to_le_bytes());
    mn.extend_from_slice(&2u16.to_le_bytes());
    // 0x1401 FilmMode (SHORT x 1 = 0x0600 Classic Chrome)
    push_entry(&mut mn, 0x1401, 3, 1, [0x00, 0x06, 0, 0]);
    // 0x2FF0 WB_GRBLevels (LONG x 3 @ mn+42: G=302, R=590, B=470)
    push_entry(&mut mn, 0x2FF0, 4, 3, 42u32.to_le_bytes());
    mn.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(mn.len(), 42);
    for v in [302u32, 590, 470] {
        mn.extend_from_slice(&v.to_le_bytes());
    }
    let gps_lat_off = mn_off + mn.len() as u32;

    // ExifIFD
    tiff.extend_from_slice(&4u16.to_le_bytes());
    push_entry(&mut tiff, 0x829A, 5, 1, exp_off.to_le_bytes()); // ExposureTime
    push_entry(&mut tiff, 0x829D, 5, 1, fn_off.to_le_bytes()); // FNumber = f/2.8
    push_entry(&mut tiff, 0x8827, 3, 1, 400u32.to_le_bytes()); // ISO = 400
    push_entry(&mut tiff, 0x927C, 7, mn.len() as u32, mn_off.to_le_bytes()); // MakerNote
    tiff.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(tiff.len(), gps_ifd_off as usize);

    // GPSIFD
    tiff.extend_from_slice(&2u16.to_le_bytes());
    push_entry(&mut tiff, 0x0001, 2, 2, [b'N', 0, 0, 0]); // GPSLatitudeRef
    push_entry(&mut tiff, 0x0002, 5, 3, gps_lat_off.to_le_bytes()); // GPSLatitude
    tiff.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(tiff.len(), data_off as usize);

    // Data pool
    tiff.extend_from_slice(&1u32.to_le_bytes());
    tiff.extend_from_slice(&250u32.to_le_bytes());
    tiff.extend_from_slice(&28u32.to_le_bytes());
    tiff.extend_from_slice(&10u32.to_le_bytes());
    tiff.extend_from_slice(&mn);
    for (n, d) in [(37u32, 1u32), (46, 1), (30, 1)] {
        tiff.extend_from_slice(&n.to_le_bytes());
        tiff.extend_from_slice(&d.to_le_bytes());
    }

    // Wrap in SOI + APP1 ("Exif\0\0" + tiff) + EOI.
    let app1_len = (2 + 6 + tiff.len()) as u16;
    let mut jpg = Vec::new();
    jpg.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xE1]);
    jpg.extend_from_slice(&app1_len.to_be_bytes());
    jpg.extend_from_slice(b"Exif\0\0");
    jpg.extend_from_slice(&tiff);
    jpg.extend_from_slice(&[0xFF, 0xD9]);
    jpg
}

#[test]
fn raw2dng_full_pipeline_cfa_dak_exif_gps_lsc_odd_width_and_tamper_checks() {
    let lsc = build_calibrated_lsciq_bin();
    let jpg = build_synthetic_jpeg_with_exif_gps_fuji();

    // Verify EXIF + GPS + Fujifilm MakerNote decoding first.
    let meta = parse_jpeg_exif(&jpg).unwrap();
    assert_eq!(meta.orientation, Some(6));
    assert_eq!(meta.iso_speed, Some(400));
    assert_eq!(meta.f_number, Some(URational::new(28, 10)));
    assert_eq!(meta.fuji_film_mode, Some(0x0600));
    let neutral = meta.fuji_as_shot_neutral.unwrap();
    assert!((neutral[0].to_f64().unwrap() - (302.0 / 590.0)).abs() < 1e-4);
    assert!((neutral[1].to_f64().unwrap() - 1.0).abs() < 1e-6);
    assert!((neutral[2].to_f64().unwrap() - (302.0 / 470.0)).abs() < 1e-4);
    assert!(meta.gps.is_some());

    // Convert across all 4 CFA orders + odd width (33 -> even_w=34) + DAK + JPEG + LSCIQ + path stripping.
    for cfa in [
        CfaPattern::Rggb,
        CfaPattern::Grbg,
        CfaPattern::Gbrg,
        CfaPattern::Bggr,
    ] {
        let raw = build_synthetic_raw(33, 24, cfa, 260, 3950);
        let dak = build_synthetic_raw(33, 24, cfa, 258, 262);
        let out = convert_raw_to_dng(
            &Raw2DngInputs {
                raw_bytes: &raw,
                dak_bytes: Some(&dak),
                jpeg_bytes: Some(&jpg),
                lsciq_bytes: Some(&lsc),
                leniq_bytes: None,
            },
            &DngOptions {
                original_filename: Some("/Users/secret_user/DCIM/100_FUJI/DSCF0042.RAW".into()),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(out.trailer.active_w, 33);
        assert_eq!(out.trailer.even_w, 34);
        assert_eq!(out.trailer.buf_h, 24);
        assert_eq!(out.trailer.cfa, cfa);
        assert_eq!(out.orientation, 6);
        assert_eq!(out.white_level, 4095);
        assert_eq!(out.black_level, [200, 200, 200, 200]);
        assert!(out.dak_subtracted);
        assert_eq!(out.lsc_table_applied.as_deref(), Some("LSCAAN0.BIN"));
        assert!(out.exif_embedded);
        assert!(out.gps_embedded);
        assert_eq!(&out.raw_data_unique_id, &sha256(&raw)[..16]);

        // Zero host-directory path leakage into DNG bytes; only basename DSCF0042.RAW embedded.
        assert!(!out
            .dng_bytes
            .windows(b"secret_user".len())
            .any(|w| w == b"secret_user"));
        assert!(out
            .dng_bytes
            .windows(b"DSCF0042.RAW\0".len())
            .any(|w| w == b"DSCF0042.RAW\0"));
    }

    // 16-bit auto-detection: 12-bit MSB-shifted (`low4 == 0` -> `65520`) vs full 16-bit (`65535`).
    let mut msb_raw = build_synthetic_raw(16, 12, CfaPattern::Rggb, 4096, 60_000);
    for px in msb_raw[..16 * 12 * 2].as_chunks_mut::<2>().0 {
        let v = u16::from_le_bytes(*px) & 0xFFF0;
        px.copy_from_slice(&v.to_le_bytes());
    }
    let msb_out = convert_raw_to_dng(
        &Raw2DngInputs {
            raw_bytes: &msb_raw,
            ..Default::default()
        },
        &DngOptions::default(),
    )
    .unwrap();
    assert_eq!(msb_out.white_level, 65_520);
    assert_eq!(msb_out.black_level, [3_200, 3_200, 3_200, 3_200]);

    let full16_raw = build_synthetic_raw(16, 12, CfaPattern::Rggb, 4096, 60_003);
    let full16_out = convert_raw_to_dng(
        &Raw2DngInputs {
            raw_bytes: &full16_raw,
            ..Default::default()
        },
        &DngOptions::default(),
    )
    .unwrap();
    assert_eq!(full16_out.white_level, 65_535);
    let summary = verify_dng_integrity(
        &msb_out.dng_bytes,
        &msb_raw[..msb_raw.len() - 512],
        &msb_out.raw_data_unique_id,
    )
    .unwrap();
    assert_eq!((summary.width, summary.height), (16, 12));

    // Flipping 1 pixel bit fails verify_dng_integrity.
    let mut tampered_dng = msb_out.dng_bytes.clone();
    *tampered_dng.last_mut().unwrap() ^= 0x01;
    assert!(verify_dng_integrity(
        &tampered_dng,
        &msb_raw[..msb_raw.len() - 512],
        &msb_out.raw_data_unique_id
    )
    .is_err());

    // Invalid BlackLevel >= WhiteLevel and mismatched .DAK dimensions rejected cleanly.
    assert!(convert_raw_to_dng(
        &Raw2DngInputs {
            raw_bytes: &msb_raw,
            ..Default::default()
        },
        &DngOptions {
            black_level: Some([4095; 4]),
            white_level: Some(4095),
            ..Default::default()
        },
    )
    .is_err());
    let wrong_dak = build_synthetic_raw(18, 12, CfaPattern::Rggb, 256, 300);
    assert!(convert_raw_to_dng(
        &Raw2DngInputs {
            raw_bytes: &msb_raw,
            dak_bytes: Some(&wrong_dak),
            ..Default::default()
        },
        &DngOptions::default(),
    )
    .is_err());
}

// ===========================================================================
// 5. Non-PII `DiagnosticsSnapshot`, Windows v1 detection & URL caps (`SPEC.md` §8.3, §8.6)
// ===========================================================================

#[test]
fn diagnostics_allowlist_non_pii_and_url_budget_enforced() {
    // Windows v1 detection rule (§8.3.2): userAgentData.platform first, userAgent regex fallback.
    assert!(is_windows_platform(Some("Windows"), None));
    assert!(!is_windows_platform(
        Some("macOS"),
        Some("Mozilla/5.0 (Windows NT 10.0)")
    ));
    assert!(is_windows_platform(
        None,
        Some("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
    ));
    assert!(!is_windows_platform(
        None,
        Some("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)")
    ));

    // AppVersion hard-rejects paths, emails, whitespace, and long hex SHA-256 digests.
    assert!(AppVersion::new("0.1.0").is_ok());
    assert!(AppVersion::new("0.1.0+06d3e7c").is_ok());
    for pii in [
        "/Users/alice/FPUPDATE.DAT",
        "alice@example.com",
        "0.1.0 secret",
        &format!("0.1.0+{}", "a".repeat(64)),
    ] {
        assert!(AppVersion::new(pii).is_err(), "must reject {pii:?}");
    }

    let snap = DiagnosticsSnapshot {
        app_version: AppVersion::new("0.1.0+06d3e7c").unwrap(),
        os: CoarseOs::new(OsFamily::MacOs, Some(15)),
        arch: CpuArch::Arm64,
        browser: CoarseBrowser::new(BrowserFamily::Chrome, Some(134)),
        capabilities: DiagnosticCapabilities {
            secure_context: true,
            webusb: true,
            fsaa_dir_picker: true,
            service_worker: true,
            indexeddb: true,
            wasm: true,
            pwa_standalone: false,
        },
        fw_version: FirmwareDiagStatus::VerifiedVer200,
        active_view: ActiveView::WizardStep4,
        selected_mode: SelectedMode::Tier2Path2b,
        last_gate: LastGate::Evaluated {
            gate: GateId::G7,
            outcome: GateOutcome::Fail,
        },
        last_error_code: DiagnosticErrorCode::EBatteryLow,
        lsc_cached: true,
    };

    // Exact 11 allowlisted keys — zero extra fields, zero hashes, zero paths.
    let parsed: serde_json::Value = serde_json::from_str(&snap.to_json_pretty().unwrap()).unwrap();
    let obj = parsed.as_object().unwrap();
    assert_eq!(obj.len(), 11);
    for key in [
        "app_version",
        "os",
        "arch",
        "browser",
        "capabilities",
        "fw_version",
        "active_view",
        "selected_mode",
        "last_gate",
        "last_error_code",
        "lsc_cached",
    ] {
        assert!(obj.contains_key(key), "missing allowlist key {key}");
    }
    assert_eq!(obj["last_gate"], "G7 fail");
    assert_eq!(obj["last_error_code"], "E_BATTERY_LOW");

    // Pre-filled GitHub Issue URLs (`<= 4,096` B ASCII) & zero-account mailto fallback (`<= 2,048` B).
    for cat in [
        IssueCategory::WindowsSupport,
        IssueCategory::FirmwareSupport,
        IssueCategory::BugReport,
        IssueCategory::GeneralFeedback,
    ] {
        assert_eq!(IssueCategory::from_slug(cat.slug()), Some(cat));
        let with_diag = build_github_issue_url(cat, Some(&snap)).unwrap();
        assert!(with_diag.is_ascii() && with_diag.len() <= MAX_GITHUB_ISSUE_URL_BYTES);
        assert!(with_diag.starts_with("https://github.com/libimg/camera/issues/new?template="));
        assert!(with_diag.contains("&diagnostics="));

        let without_diag = build_github_issue_url(cat, None).unwrap();
        assert!(without_diag.is_ascii() && without_diag.len() <= MAX_GITHUB_ISSUE_URL_BYTES);
        assert!(!without_diag.contains("diagnostics="));

        let mailto = build_mailto_fallback_url("feedback@example.com", cat, Some(&snap)).unwrap();
        assert!(mailto.is_ascii() && mailto.len() <= MAX_MAILTO_URL_BYTES);
        assert!(mailto.starts_with("mailto:feedback@example.com?subject="));
    }

    // Firmware-aligned release tags (`v2.0.0-x.5.1`, `v2.0.0-x.5.2`, `v2.0.0-x.5.2+06d3e7c`) are valid AppVersions.
    assert!(AppVersion::new("v2.0.0-x.5.1").is_ok());
    assert!(AppVersion::new("v2.0.0-x.5.2").is_ok());
    assert!(AppVersion::new("v2.0.0-x.5.2+06d3e7c").is_ok());
    assert_eq!(AppVersion::current_release_tag().as_str(), "v2.0.0-x.5.2");
}

#[test]
fn firmware_registry_identify_streaming_and_support_issue_url() {
    // 1. Canonical release-tag grammar (`v<fuji_semver>-x.5.<rev>`, starting from `v2.0.0-x.5.1`).
    assert_eq!(parse_x5_release_tag("v2.0.0-x.5.1"), Some(("2.0.0", 1)));
    assert_eq!(parse_x5_release_tag("v2.1.0-x.5.12"), Some(("2.1.0", 12)));
    for bad_tag in [
        "2.0.0-x.5.1",
        "v2.0.0-x5.1",
        "v2.0-x.5.1",
        "v2.0.0-x.5.0",
        "v2.0.0-x.5.01",
        "v02.0.0-x.5.1",
        "v2.0.0-rc.1",
        "",
    ] {
        assert_eq!(parse_x5_release_tag(bad_tag), None, "must reject {bad_tag}");
    }

    // 2. Builtin registry pins official Ver.2.00 (`2.0.0` / `2.00.06` -> `v2.0.0-x.5.1`).
    let builtin = FirmwareRegistry::builtin();
    assert_eq!(builtin.entries().len(), 1);
    let v200 = builtin
        .lookup_sha256(SHA256_STOCK_FPUPDATE_HEX)
        .expect("Ver.2.00 must be registered");
    assert_eq!(v200.fuji_version, STOCK_FUJI_VERSION);
    assert_eq!(v200.fuji_internal_version, STOCK_FUJI_INTERNAL_VERSION);
    assert_eq!(v200.x5_release_tag, X5_RELEASE_TAG_V200);
    assert_eq!(v200.size_bytes, FPUPDATE_SIZE);
    assert_eq!(
        v200.supported_profiles,
        vec![BuiltinPatchId::V1, BuiltinPatchId::P1, BuiltinPatchId::P2]
    );
    assert_eq!(builtin.latest_for_fuji_version("2.0.0"), Some(v200));
    assert_eq!(builtin.latest_for_fuji_version("v2.0.0"), Some(v200));
    assert_eq!(builtin.latest_for_fuji_version("2.1.0"), None);

    // Unified v2.0.0-x.5.1 (PatchProfile::v1) structural & DNG 1.4 profile invariants.
    {
        use gr_fw::targets::fujifilm_xhalf::patch_v1::*;
        let mut prev_end = DRAM_CODE_OFFSET;
        let mut span_sum = 0usize;
        for h in &V1_PATCH_HUNKS {
            assert_eq!(h.va % 4, 0, "{}", h.id);
            assert_eq!(h.patched.len() % 4, 0, "{}", h.id);
            assert_eq!(h.patched.len(), h.expected_stock.len(), "{}", h.id);
            assert_eq!(
                h.fw_offset,
                DRAM_CODE_OFFSET + (h.va - DRAM_LOAD_BASE_VA) as u64,
                "{}",
                h.id
            );
            assert!(h.fw_offset >= prev_end, "overlap at {}", h.id);
            let end = h.fw_offset + h.patched.len() as u64;
            assert!(end <= DRAM_CODE_END, "outside DRAM CODE: {}", h.id);
            assert!(end <= HDR3_OFFSET && h.fw_offset >= ISP_END, "{}", h.id);
            prev_end = end;
            span_sum += h.patched.len();
        }
        assert_eq!(span_sum, V1_TOTAL_PATCH_SPAN_BYTES);
        assert_eq!(
            hex_encode_32(&sha256_bytes(&CAVE_C1_DNG14_CODE)),
            CAVE_C1_DNG14_CODE_SHA256_HEX
        );
        assert_eq!(
            hex_encode_32(&sha256_bytes(&CAVE_C2_DNG14_TMPL)),
            CAVE_C2_DNG14_TMPL_SHA256_HEX
        );
        assert_eq!(
            hex_encode_32(&sha256_bytes(&CAVE_C3_MENU_HUD_RAW)),
            CAVE_C3_MENU_HUD_RAW_SHA256_HEX
        );
        assert_eq!(
            hex_encode_32(&sha256_bytes(&CAVE_C3B_DNG14_ENRICH)),
            CAVE_C3B_DNG14_ENRICH_SHA256_HEX
        );
        assert_eq!(PatchProfile::default(), PatchProfile::v1());
        assert_eq!(
            PatchProfile::v1().expected_brn_checksum().unwrap(),
            CHECKSUM_V1_V6
        );
        assert_eq!(
            PatchProfile::v1()
                .with_version_bump(true)
                .expected_brn_checksum()
                .unwrap(),
            CHECKSUM_V1_V7
        );
        // D50 ForwardMatrix1/2 row sums exact: [9642, 10000, 8249] / 10000, and CM1, CM2, FM1/2,
        // and fallback D65 AsShotNeutral match in-camera CAVE_C2_DNG14_TMPL byte-for-byte.
        let fm = FORWARD_MATRIX_D50;
        assert_eq!(fm[0].num + fm[1].num + fm[2].num, 9642);
        assert_eq!(fm[3].num + fm[4].num + fm[5].num, 10000);
        assert_eq!(fm[6].num + fm[7].num + fm[8].num, 8249);
        let encode_srat = |m: &[gr_fw::targets::fujifilm_xhalf::SRational; 9]| -> Vec<u8> {
            let mut b = Vec::with_capacity(72);
            for r in m {
                b.extend_from_slice(&r.num.to_le_bytes());
                b.extend_from_slice(&r.den.to_le_bytes());
            }
            b
        };
        let mut asn_bytes = Vec::with_capacity(24);
        for r in &DEFAULT_D65_AS_SHOT_NEUTRAL {
            asn_bytes.extend_from_slice(&r.num.to_le_bytes());
            asn_bytes.extend_from_slice(&r.den.to_le_bytes());
        }
        assert_eq!(
            &CAVE_C2_DNG14_TMPL[732..804],
            encode_srat(&COLOR_MATRIX1_STDA).as_slice()
        );
        assert_eq!(
            &CAVE_C2_DNG14_TMPL[804..876],
            encode_srat(&COLOR_MATRIX2_D65).as_slice()
        );
        assert_eq!(&CAVE_C2_DNG14_TMPL[876..900], asn_bytes.as_slice());
        assert_eq!(
            &CAVE_C2_DNG14_TMPL[984..1056],
            encode_srat(&FORWARD_MATRIX_D50).as_slice()
        );
        // All 8 X-HF1 color Film Simulation MakerNote 0x1401 encodings (0x40537784..0x405377e4).
        for (code, expected) in [
            (0x0000u16, "Fujifilm X half"),
            (0x0200, "Fujifilm X half - Velvia/Vivid"),
            (0x0120, "Fujifilm X half - ASTIA/Soft"),
            (0x0600, "Fujifilm X half - CLASSIC CHROME"),
            (0x0B00, "Fujifilm X half - REALA ACE"),
            (0x0800, "Fujifilm X half - CLASSIC Neg."),
            (0x0A00, "Fujifilm X half - NOSTALGIC Neg."),
            (0x0700, "Fujifilm X half - ETERNA/Cinema"),
        ] {
            assert_eq!(
                fuji_film_mode_profile_name(code),
                Some(expected),
                "0x{code:04x}"
            );
        }
        assert_eq!(fuji_film_mode_profile_name(0xFFFF), None);
        assert_eq!(xhf1_av_entry_for_f_number(Some(2.8)), 0);
        assert_eq!(xhf1_av_entry_for_f_number(Some(5.6)), 6);
        assert_eq!(xhf1_av_entry_for_f_number(Some(11.0)), 12);
        let op3 =
            encode_opcode_list3_warp_rectilinear(&WarpRectilinearParams::XHF1_FACTORY_LDC0_CA0)
                .unwrap();
        assert_eq!(op3.len(), 184);
    }

    // 3. Synthesize a valid `SUNP BURN FILE` + `0x500` footer + standalone `"FFSD_BRN:\0"` decoy + banner.
    let make_sunp_image = |banner: Option<&[u8]>, banner_off: usize, total_len: usize| -> Vec<u8> {
        let brn_len = total_len - 0x500;
        let mut img = vec![0u8; total_len];
        img[..BRN_MAGIC.len()].copy_from_slice(&BRN_MAGIC);
        img[0x10..0x14].copy_from_slice(&(brn_len as u32).to_le_bytes());
        let lit = b"FFSD_BRN:\0";
        if banner_off >= 0x220 {
            img[0x204..0x204 + lit.len()].copy_from_slice(lit);
        }
        if let Some(b) = banner {
            img[banner_off..banner_off + b.len()].copy_from_slice(b);
        }
        img
    };

    // 4. Custom multi-entry registry maps SHA-256 -> entry, picks latest `-x.5.<rev>`, and rejects bad rows.
    let syn_v200 = make_sunp_image(
        Some(b"FFSD_BRN:KC36D10 v2.0x00.0x06@HW_KC36D10_B0\0"),
        0x240,
        0x1000,
    );
    let syn_v200_hex = hex_encode_32(&sha256(&syn_v200));
    let e1 = FirmwareSupportEntry {
        fuji_version: "2.0.0".to_string(),
        fuji_display_version: "2.00".to_string(),
        fuji_internal_version: "2.00.06".to_string(),
        x5_release_tag: "v2.0.0-x.5.1".to_string(),
        size_bytes: syn_v200.len() as u64,
        stock_sha256: syn_v200_hex,
        supported_profiles: vec![BuiltinPatchId::P1, BuiltinPatchId::P2],
    };
    let e2 = FirmwareSupportEntry {
        fuji_version: "2.0.0".to_string(),
        fuji_display_version: "2.00".to_string(),
        fuji_internal_version: "2.00.08".to_string(),
        x5_release_tag: "v2.0.0-x.5.2".to_string(),
        size_bytes: 0x2000,
        stock_sha256: "a".repeat(64),
        supported_profiles: vec![BuiltinPatchId::P1],
    };
    let custom_reg = FirmwareRegistry::with_entries(vec![e1.clone(), e2]).unwrap();
    assert_eq!(
        custom_reg.identify_bytes(&syn_v200),
        FirmwareMatch::Supported(e1.clone())
    );
    assert_eq!(
        custom_reg
            .latest_for_fuji_version("2.0.0")
            .unwrap()
            .x5_release_tag,
        "v2.0.0-x.5.2"
    );
    assert!(FirmwareRegistry::with_entries(vec![]).is_err());
    assert!(FirmwareRegistry::with_entries(vec![e1.clone(), e1.clone()]).is_err());
    let mut bad_entry = e1.clone();
    bad_entry.x5_release_tag = "v2.1.0-x.5.1".to_string();
    assert!(FirmwareRegistry::with_entries(vec![bad_entry]).is_err());

    // 5. Unsupported future & older X half versions + 1-byte..64-byte chunk boundary invariance +
    //    JSON round-trip + `"firmware-support"` pre-filled issue & mailto URLs (0 firmware bytes!).
    for (banner, exp_ver, exp_internal) in [
        (
            &b"FFSD_BRN:KC36D10 v2.0x10.0x03@HW_KC36D10_B0\0"[..],
            Some("2.1.0"),
            Some("2.10.03"),
        ),
        (
            &b"FFSD_BRN:KC36D10 v2.0x01.0x00@HW_KC36D10_B0\0"[..],
            Some("2.0.1"),
            Some("2.01.00"),
        ),
        (
            &b"FFSD_BRN:KC36D10 v3.0x00.0x01@HW_KC36D10_C0\0"[..],
            Some("3.0.0"),
            Some("3.00.01"),
        ),
        (
            &b"FFSD_BRN:KC36D10 v1.0x30.0x02@HW_KC36D10_B0\0"[..],
            Some("1.3.0"),
            Some("1.30.02"),
        ),
        (&b""[..], None, None),
    ] {
        let img = make_sunp_image((!banner.is_empty()).then_some(banner), 0x223, 0x0C00);
        let expected_sha = hex_encode_32(&sha256(&img));
        let expected = FirmwareMatch::UnsupportedVersion {
            detected_version: exp_ver.map(str::to_string),
            detected_internal_version: exp_internal.map(str::to_string),
            sha256: expected_sha.clone(),
            size_bytes: img.len() as u64,
        };
        assert_eq!(identify_firmware_bytes(&img), expected);
        for chunk_sz in [1usize, 2, 3, 7, 8, 9, 10, 17, 64] {
            let mut st = builtin.identify_streaming();
            for c in img.chunks(chunk_sz) {
                st.update(c);
            }
            assert_eq!(
                st.finish(),
                expected,
                "chunk_sz={chunk_sz} banner={exp_ver:?}"
            );
        }

        let json = serde_json::to_string(&expected).unwrap();
        let back: FirmwareMatch = serde_json::from_str(&json).unwrap();
        assert_eq!(back, expected);

        let rep = FirmwareSupportReport::from_match(&expected).unwrap();
        let snap = DiagnosticsSnapshot {
            app_version: AppVersion::current_release_tag(),
            os: CoarseOs::new(OsFamily::MacOs, Some(15)),
            arch: CpuArch::Arm64,
            browser: CoarseBrowser::new(BrowserFamily::Chrome, Some(134)),
            capabilities: DiagnosticCapabilities {
                secure_context: true,
                webusb: true,
                fsaa_dir_picker: true,
                service_worker: true,
                indexeddb: true,
                wasm: true,
                pwa_standalone: false,
            },
            fw_version: FirmwareDiagStatus::from_firmware_match(&expected),
            active_view: ActiveView::WizardStep1,
            selected_mode: SelectedMode::None,
            last_gate: LastGate::Evaluated {
                gate: GateId::G1,
                outcome: GateOutcome::Fail,
            },
            last_error_code: DiagnosticErrorCode::EFwUnsupportedVersion,
            lsc_cached: false,
        };
        let url = build_firmware_support_issue_url(&rep, Some(&snap)).unwrap();
        assert!(url.is_ascii() && url.len() <= MAX_GITHUB_ISSUE_URL_BYTES);
        assert!(url.contains("template=firmware-support.yml"), "{url}");
        assert!(
            url.contains("labels=firmware-support%2Cenhancement"),
            "{url}"
        );
        assert!(url.contains(&format!("fw_sha256={expected_sha}")), "{url}");
        assert!(
            url.contains(&format!("fw_size_bytes={}", img.len())),
            "{url}"
        );
        assert!(url.contains("fw_bytes_uploaded%3A+0"), "{url}");
        if let Some(v) = exp_ver {
            assert!(url.contains(&format!("fw_version={v}")), "{url}");
        } else {
            assert!(url.contains("fw_version=unknown"), "{url}");
        }
        let mail =
            build_firmware_support_mailto_url("support@example.com", &rep, Some(&snap)).unwrap();
        assert!(mail.is_ascii() && mail.len() <= MAX_MAILTO_URL_BYTES);
        assert!(mail.contains(&expected_sha));
    }

    // 6. Rejects empty, tiny, non-SUNP (ZIP/JPEG/X-Trans), truncated, oversized tail, and other cameras.
    assert!(matches!(
        identify_firmware_bytes(b""),
        FirmwareMatch::NotXHalfFirmware { .. }
    ));
    assert!(matches!(
        identify_firmware_bytes(b"SUNP BURN FILE\0\0short"),
        FirmwareMatch::NotXHalfFirmware { .. }
    ));
    assert!(matches!(
        identify_firmware_bytes(&vec![b'P'; 4096]),
        FirmwareMatch::NotXHalfFirmware { .. }
    ));
    let mut truncated = make_sunp_image(
        Some(b"FFSD_BRN:KC36D10 v2.0x10.0x00@HW_KC36D10_B0\0"),
        0x240,
        0x1000,
    );
    truncated.truncate(0x0A00);
    assert!(matches!(
        identify_firmware_bytes(&truncated),
        FirmwareMatch::NotXHalfFirmware { ref reason } if reason.contains("truncated")
    ));
    let mut oversized = make_sunp_image(
        Some(b"FFSD_BRN:KC36D10 v2.0x10.0x00@HW_KC36D10_B0\0"),
        0x240,
        0x1000,
    );
    oversized.resize(0x2_0000, 0);
    assert!(matches!(
        identify_firmware_bytes(&oversized),
        FirmwareMatch::NotXHalfFirmware { ref reason } if reason.contains("trailing")
    ));
    let foreign = make_sunp_image(
        Some(b"FFSD_BRN:KC99Z01 v1.0x00.0x01@HW_KC99Z01_A0\0"),
        0x240,
        0x1000,
    );
    assert!(matches!(
        identify_firmware_bytes(&foreign),
        FirmwareMatch::NotXHalfFirmware { ref reason } if reason.contains("KC99Z01")
    ));
    assert!(FirmwareSupportReport::from_match(&FirmwareMatch::Supported(e1)).is_none());
    assert!(FirmwareSupportReport::from_match(&identify_firmware_bytes(&foreign)).is_none());
    assert!(FirmwareSupportReport::new(
        Some("/Users/alice/FPUPDATE.DAT".to_string()),
        None,
        "b".repeat(64),
        1024,
    )
    .is_err());
    assert!(
        FirmwareSupportReport::new(Some("2.1.0".to_string()), None, "not-a-sha", 1024).is_err()
    );
}
