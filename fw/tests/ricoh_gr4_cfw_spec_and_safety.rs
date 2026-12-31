#![cfg(feature = "std")]
//! Offline, zero-firmware-blob unit and negative failure-mode suite for the
//! isolated `gr_fw::targets::ricoh_gr4_cfw` module.

use gr_fw::targets::ricoh_gr4_cfw::constants::*;
use gr_fw::targets::ricoh_gr4_cfw::*;
use gr_fw::{
    sum_u32_le, unpack_container, unpack_lzss_type2, PartitionKind, SdRootEntry,
    CONTAINER_FOOTER_LEN, CONTAINER_HEADER_LEN, CONTAINER_MARKER, FLASH_INSTALL_ENABLED,
    MAX_PACKED_LEN, MIN_INSTALL_BATTERY_PERCENT, MIN_SD_FREE_BYTES, MODEL_ID_GR4_HDF,
    MODEL_ID_GR4_MONOCHROME, PARTITION_HEADER_LEN, VARIANT_ENTRY_LEN,
};
use std::collections::BTreeMap;
use std::fs;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("gr4_cfw_test_{prefix}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn xorshift_bytes(mut seed: u64, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        out.push((seed >> 24) as u8);
    }
    out
}

fn synthetic_gr4_header(model_id: u16, version: [u8; 4]) -> [u8; CONTAINER_HEADER_LEN] {
    let mut h = [0u8; CONTAINER_HEADER_LEN];
    h[0..8].copy_from_slice(b"RICOH\0\0\0");
    h[8..13].copy_from_slice(b"GR IV");
    h[0x30..0x34].copy_from_slice(&u32::from(model_id).to_le_bytes());
    h[0x38..0x3c].copy_from_slice(&version);
    h[0x3c..0x40].copy_from_slice(&(GR4_VARIANT_COUNT as u32).to_le_bytes());
    h[0x4c..0x50].copy_from_slice(&[version[3], version[2], version[1], version[0]]);
    h[0x50..0x54].copy_from_slice(&version);
    h[0x54..0x58].copy_from_slice(&GR4_BUILD_REVISION.to_le_bytes());
    h[0x58..0x6f].copy_from_slice(b"2026/09/09 11:32:01 JST");
    let pair = u32::from(model_id) | (u32::from(model_id) << 16);
    h[0x78..0x7c].copy_from_slice(&pair.to_le_bytes());
    h[0x7c..0x80].copy_from_slice(&CONTAINER_MARKER.to_le_bytes());
    h
}

fn synthetic_gr4_variants() -> [u8; GR4_VARIANT_TABLE_LEN] {
    let mut v = [0u8; GR4_VARIANT_TABLE_LEN];
    let specs = [
        (GR4_MODEL_ID, GR4_VERSION_WORD, "GR IV"),
        (
            MODEL_ID_GR4_MONOCHROME,
            GR4_MONOCHROME_DSP_VERSION_WORD,
            "GR IV Monochrome",
        ),
        (MODEL_ID_GR4_HDF, GR4_VERSION_WORD, "GR IV HDF"),
    ];
    for (i, (mid, dsp, name)) in specs.iter().enumerate() {
        let base = i * VARIANT_ENTRY_LEN;
        v[base..base + 4].copy_from_slice(&u32::from(*mid).to_le_bytes());
        v[base + 4..base + 8].copy_from_slice(&dsp.to_be_bytes());
        v[base + 8..base + 12].copy_from_slice(&GR4_VERSION_WORD.to_be_bytes());
        v[base + 12..base + 16].copy_from_slice(&GR4_VERSION_WORD.to_be_bytes());
        v[base + 0x1c..base + 0x1c + name.len()].copy_from_slice(name.as_bytes());
    }
    v
}

#[test]
fn compile_time_isolation_and_pinned_geometry_invariants() {
    const {
        assert!(
            !FLASH_INSTALL_ENABLED,
            "shared ricoh_gr must stay zero-flash"
        );
        assert!(
            !CFW_FLASH_STAGE_ENABLED,
            "CFW flash staging must stay gated off"
        );
    }
    assert_eq!(
        require_cfw_flash_stage_enabled(),
        Err(Gr4CfwError::FlashStageDisabled)
    );

    // 13 contiguous partitions summing to exact STOCK_V121_UNPACKED_LEN (with 4-B tail_ck).
    let mut cursor = 0usize;
    let mut fenced_count = 0usize;
    for pin in &STOCK_V121_PARTITIONS {
        assert_eq!(pin.stock_header_offset, cursor, "{}", pin.kind);
        assert_eq!(pin.sha256.len(), 64);
        assert!(pin.stock_payload_len.is_multiple_of(4));
        if pin.fenced {
            fenced_count += 1;
        } else {
            assert!(matches!(
                pin.kind,
                PartitionKind::Rtos | PartitionKind::InitFs
            ));
        }
        cursor += PARTITION_HEADER_LEN + pin.stock_payload_len;
    }
    assert_eq!(fenced_count, 11);
    assert_eq!(cursor + 4, STOCK_V121_UNPACKED_LEN);
    assert_eq!(
        STOCK_V121_PARTITIONS.last().unwrap().kind,
        PartitionKind::Res
    );

    // Forbidden VA ranges are strictly non-empty, sorted, non-overlapping, and
    // disjoint from CAVE_B, CAVE_A, RO_EXT, and normal boot 0x53aa2254..0x53aa2400.
    for (i, r) in FORBIDDEN_RTOS_VA_RANGES.iter().enumerate() {
        assert!(r.start_va < r.end_va, "{}", r.name);
        if i > 0 {
            assert!(
                FORBIDDEN_RTOS_VA_RANGES[i - 1].end_va <= r.start_va,
                "{} overlaps {}",
                FORBIDDEN_RTOS_VA_RANGES[i - 1].name,
                r.name
            );
        }
        for cave in &ALLOWED_RTOS_CAVE_REGIONS {
            assert!(
                !r.overlaps(cave.start_va, cave.end_va),
                "fence {} overlaps cave {}",
                r.name,
                cave.name
            );
        }
    }
    assert!(find_forbidden_va_overlap(RTOS_NORMAL_BOOT_VA, 0x53aa_2400).is_none());
    assert!(
        find_forbidden_va_overlap(RTOS_BOOT_MODE_FORK_VA, RTOS_BOOT_MODE_FORK_VA + 4).is_some()
    );
    assert!(find_forbidden_va_overlap(0x53aa_2250, 0x53aa_2254).is_some());
    assert!(find_forbidden_va_overlap(0x53aa_2400, 0x53aa_2404).is_some());
    assert!(find_forbidden_va_overlap(0x53aa_4858, 0x53aa_485c).is_some());
    assert!(find_forbidden_va_overlap(0x53aa_5acc, 0x53aa_5ad0).is_some());
    assert!(
        find_forbidden_va_overlap(RTOS_SHARED_UI_INIT_VA, RTOS_SHARED_UI_INIT_VA + 4).is_some()
    );
    assert!(find_forbidden_va_overlap(CFW_KILLSW_LMA_START_VA, CFW_KILLSW_LMA_END_VA).is_some());
    assert!(find_forbidden_va_overlap(RTOS_RO_EXT_GUARD_START_VA, RTOS_RO_EXT_START_VA).is_some());
}

#[test]
fn relc_encoder_never_emits_ext_zero_across_boundaries_and_prng() {
    for k in 0..10usize {
        let forbidden = 10 + 255 * k;
        assert_eq!(clamp_relc_match_len(forbidden), forbidden - 1);
        assert_eq!(clamp_relc_match_len(forbidden - 1), forbidden - 1);
        assert_eq!(clamp_relc_match_len(forbidden + 1), forbidden + 1);
    }

    let sizes = [
        0usize, 1, 2, 3, 9, 10, 11, 12, 16, 264, 265, 266, 267, 520, 521, 8191, 8192, 24_575,
        24_576, 24_577, 32_767, 32_768, 32_769, 49_152, 60_000,
    ];
    for &sz in &sizes {
        // Repeated byte run forces exact 1 + (sz - 1) match lengths (10, 265, 520, ...).
        let input = vec![0x42u8; sz];
        let (stream, enc_stats) = encode_relc_lzss(&input).expect("encode");
        let (stream2, _) = encode_relc_lzss(&input).expect("encode deterministic");
        assert_eq!(stream, stream2, "non-deterministic for size {sz}");
        assert_eq!(enc_stats.ext_zero_count, 0);
        assert_eq!(enc_stats.raw_0x8000_count, 0);
        assert_eq!(enc_stats.missing_eob_count, 0);
        assert_eq!(enc_stats.nonzero_trailing_flag_bits, 0);
        assert!(enc_stats.max_comp_in_len <= RELC_MAX_COMP_IN_LEN);
        assert!(enc_stats.max_comp_out_len <= RELC_STOCK_MAX_BLOCK_OUT_LEN);
        assert!(enc_stats.max_raw_len <= RELC_BLOCK_OUT_LEN);
        if sz >= RELC_STOCK_MAX_BLOCK_OUT_LEN {
            assert_eq!(
                enc_stats.max_comp_out_len, RELC_STOCK_MAX_BLOCK_OUT_LEN,
                "F7: compressible stream >= 32 KiB must emit a 32,768-B first block (size {sz})"
            );
        }

        let ver_stats = verify_relc_stream_envelope(&stream, sz).expect("verify envelope");
        assert_eq!(ver_stats, enc_stats);
        let (decoded, blocks) = unpack_lzss_type2(&stream, sz).expect("unpack");
        assert_eq!(decoded, input);
        assert_eq!(blocks, enc_stats.total_blocks);
    }

    // 1 MiB incompressible PRNG: must stay within worst-case raw formula.
    let prng = xorshift_bytes(0x0123_4567_89ab_cdef, 1024 * 1024);
    let (stream, stats) = encode_relc_lzss(&prng).expect("encode prng");
    assert!(stream.len() <= relc_worst_case_raw_stream_len(prng.len()));
    assert_eq!(stats.raw_blocks, 43);
    assert_eq!(stats.ext_zero_count, 0);
    let (decoded, _) = unpack_lzss_type2(&stream, prng.len()).expect("unpack prng");
    assert_eq!(decoded, prng);

    // Cross-block match after a raw block (24,576 B PRNG + repeated tail of last 4 KiB).
    let mut mixed = xorshift_bytes(0xfeed_face_cafe_babe, RELC_BLOCK_OUT_LEN);
    let tail = mixed[RELC_BLOCK_OUT_LEN - 4096..].to_vec();
    mixed.extend_from_slice(&tail);
    let mut streamed = Vec::new();
    let s = encode_relc_lzss_streaming(Cursor::new(&mixed), &mut streamed).expect("stream");
    assert_eq!(s.raw_blocks, 1);
    assert_eq!(s.comp_blocks, 1);
    assert!(s.cross_block_matches >= 1);
    assert_eq!(
        verify_relc_stream_envelope(&streamed, mixed.len()).unwrap(),
        s
    );
    assert_eq!(unpack_lzss_type2(&streamed, mixed.len()).unwrap().0, mixed);

    // Exact worst-case formula for stock v1.21 length.
    assert_eq!(
        relc_worst_case_raw_stream_len(STOCK_V121_UNPACKED_LEN),
        69_644_554
    );
}

#[test]
fn relc_envelope_verifier_rejects_every_silicon_hazard() {
    // 1. Forbidden ext == 0x00 (1 literal 'A', match dist=1 lc=7 ext=0 -> len=10, EOB).
    // flags: bit15=0 (lit), bit14=1 (match), bit13=1 (EOB) => 0x6000.
    let bad_ext0 = [
        0x00, 0x08, // bhdr = 8
        0x60, 0x00, // flags
        b'A', // lit
        0x07, 0x01, 0x00, // dist=1, lc=7, ext=0x00 (FORBIDDEN)
        0x00, 0x00, // EOB
        0x00, 0x00, // terminator
    ];
    // Existing generic decoder accepts it, strict RELC verifier MUST reject it.
    assert_eq!(unpack_lzss_type2(&bad_ext0, 11).unwrap().0, vec![b'A'; 11]);
    let err = verify_relc_stream_envelope(&bad_ext0, 11).unwrap_err();
    assert!(matches!(err, Gr4CfwError::RelcEnvelopeViolation(_)));
    assert!(err.to_string().contains("ext == 0x00"));

    // 2. Forbidden ext == 0x00 after 0xff (len = 265).
    let bad_ext_ff_0 = [
        0x00, 0x09, 0x60, 0x00, b'B', 0x07, 0x01, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];
    assert!(verify_relc_stream_envelope(&bad_ext_ff_0, 266)
        .unwrap_err()
        .to_string()
        .contains("ext == 0x00"));

    // 3. Forbidden 0x8000 raw block header.
    let mut bad_raw_32k = vec![0x80, 0x00];
    bad_raw_32k.resize(2 + 0x8000, 0);
    bad_raw_32k.extend_from_slice(&[0x00, 0x00]);
    assert!(verify_relc_stream_envelope(&bad_raw_32k, 0x8000)
        .unwrap_err()
        .to_string()
        .contains("0x8000"));

    // 4. Raw block > 24,576 B.
    let raw_len = RELC_BLOCK_OUT_LEN + 1;
    let mut bad_raw_big = (0x8000u16 | raw_len as u16).to_be_bytes().to_vec();
    bad_raw_big.resize(2 + raw_len, 0);
    bad_raw_big.extend_from_slice(&[0x00, 0x00]);
    assert!(verify_relc_stream_envelope(&bad_raw_big, raw_len).is_err());

    // 5. Non-zero trailing flag bits after EOB (bit15=1 EOB, bit0=1 stray).
    let bad_trail = [0x00, 0x04, 0x80, 0x01, 0x00, 0x00, 0x00, 0x00];
    assert!(verify_relc_stream_envelope(&bad_trail, 0)
        .unwrap_err()
        .to_string()
        .contains("trailing flag bits"));

    // 6. Missing EOB (16 literals filling exact block with no EOB token).
    let mut bad_no_eob = vec![0x00, 18, 0x00, 0x00];
    bad_no_eob.extend_from_slice(&[b'x'; 16]);
    bad_no_eob.extend_from_slice(&[0x00, 0x00]);
    assert!(verify_relc_stream_envelope(&bad_no_eob, 16)
        .unwrap_err()
        .to_string()
        .contains("missing mandatory EOB"));

    // 7. Missing or trailing-byte terminator.
    assert!(verify_relc_stream_envelope(&[0x80, 0x01, b'z'], 1).is_err());
    assert!(verify_relc_stream_envelope(&[0x00, 0x00, 0x00], 0).is_err());

    // 8. Output length mismatch (dst_end=0 overrun guard).
    assert!(verify_relc_stream_envelope(&[0x80, 0x02, b'a', b'b', 0x00, 0x00], 1).is_err());
    assert!(verify_relc_stream_envelope(&[0x80, 0x02, b'a', b'b', 0x00, 0x00], 3).is_err());
}

#[test]
fn container_framing_pad_gaps_dcimvac_and_checksum_sentinels() {
    let hdr = synthetic_gr4_header(GR4_MODEL_ID, GR4_VERSION_TUPLE);
    let vars = synthetic_gr4_variants();

    // Inner tail_ck skip sentinels: 0x00000000 and 0xffffffff.
    assert!(matches!(
        compute_inner_tail_checksum(&[0, 0, 0, 0]),
        Err(Gr4CfwError::ChecksumSkipSentinel { value: 0, .. })
    ));
    assert!(matches!(
        compute_inner_tail_checksum(&1u32.to_le_bytes()),
        Err(Gr4CfwError::ChecksumSkipSentinel {
            value: 0xffff_ffff,
            ..
        })
    ));
    assert_eq!(
        compute_inner_tail_checksum(&2u32.to_le_bytes()).unwrap(),
        0xffff_fffe
    );

    // Outer file_checksum skip sentinel: 0xffffffff (0x00000000 is allowed by FwDecoder).
    assert!(matches!(
        compute_outer_file_checksum(&1u32.to_le_bytes()),
        Err(Gr4CfwError::ChecksumSkipSentinel {
            value: 0xffff_ffff,
            ..
        })
    ));
    assert_eq!(compute_outer_file_checksum(&[0, 0, 0, 0]).unwrap(), 0);

    // comp_len == uncomp_len and comp_len > uncomp_len rejected (DCIMVAC hazard).
    let (comp, _) = encode_relc_lzss(&vec![0x55; 256]).unwrap();
    assert!(matches!(
        pack_container_from_stream(&hdr, &vars, &comp, comp.len()),
        Err(Gr4CfwError::RelcNotStrictlySmaller { .. })
    ));
    assert!(matches!(
        pack_container_from_stream(&hdr, &vars, &comp, comp.len() - 1),
        Err(Gr4CfwError::RelcNotStrictlySmaller { .. })
    ));
    assert!(matches!(
        pack_container_from_stream(
            &hdr,
            &vars,
            &comp,
            gr_fw::targets::ricoh_gr::MAX_RICOH_UNPACKED_LEN + 1,
        ),
        Err(Gr4CfwError::LimitExceeded { .. })
    ));

    // Exercise all 4 post-stream alignment pad gaps (0, 1, 2, 3).
    let mut seen_pads = [false; 4];
    for extra in 0..32usize {
        let mut payload = vec![0xaa; 256];
        payload.extend_from_slice(&xorshift_bytes(99, extra));
        let (stream, _) = encode_relc_lzss(&payload).unwrap();
        let pad = (4 - ((CONTAINER_HEADER_LEN + stream.len()) % 4)) % 4;
        let (packed, ck) = pack_container_from_stream(&hdr, &vars, &stream, payload.len()).unwrap();
        assert_ne!(ck, 0xffff_ffff);
        assert_eq!(sum_u32_le(&packed).unwrap(), 0);
        assert_eq!(
            packed.len(),
            CONTAINER_HEADER_LEN
                + stream.len()
                + pad
                + GR4_VARIANT_TABLE_LEN
                + CONTAINER_FOOTER_LEN
        );
        let (_, parsed_vars, decoded, _) = unpack_container(&packed).unwrap();
        assert_eq!(parsed_vars.len(), 3);
        assert_eq!(decoded, payload);
        seen_pads[pad] = true;
    }
    assert_eq!(seen_pads, [true, true, true, true]);
}

#[test]
fn cross_target_inputs_rejected_fail_closed() {
    // GR III (0x024c) and GR IIIx (0x0261) and GR IV Monochrome (0x0289) and GR IV v1.20.
    for (mid, ver) in [
        (0x024c, [2, 21, 0, 0]),
        (0x0261, [1, 71, 0, 0]),
        (MODEL_ID_GR4_MONOCHROME, [1, 11, 10, 5]),
        (GR4_MODEL_ID, [1, 20, 0, 0]),
        (GR4_MODEL_ID, [1, 22, 0, 0]),
    ] {
        let mut buf = synthetic_gr4_header(mid, ver).to_vec();
        buf.resize(CONTAINER_HEADER_LEN + CONTAINER_FOOTER_LEN, 0);
        assert!(
            matches!(
                verify_stock_v121(&buf),
                Err(Gr4CfwError::UnsupportedTarget(_))
            ),
            "mid=0x{mid:04x} ver={ver:?}"
        );
    }

    // Fujifilm X half SUNP BURN FILE, Fujifilm X type=4/8 inverted DAT, Panasonic UPD & PL.
    let mut xhalf = b"SUNP BURN FILE\0\0".to_vec();
    xhalf.resize(256, 0);
    assert!(matches!(
        verify_stock_v121(&xhalf),
        Err(Gr4CfwError::UnsupportedTarget(_))
    ));

    let fuji_x = vec![0xffu8; 256];
    assert!(matches!(
        verify_stock_v121(&fuji_x),
        Err(Gr4CfwError::UnsupportedTarget(_))
    ));

    let mut pana_body = b"UPD\0panasonic\0".to_vec();
    pana_body.resize(256, 0);
    assert!(matches!(
        verify_stock_v121(&pana_body),
        Err(Gr4CfwError::UnsupportedTarget(_))
    ));

    let mut pana_lens = b"PL\0\0".to_vec();
    pana_lens.resize(256, 0);
    assert!(matches!(
        verify_stock_v121(&pana_lens),
        Err(Gr4CfwError::UnsupportedTarget(_))
    ));

    // Right GR IV v1.21 header, wrong size.
    let mut short_gr4 = synthetic_gr4_header(GR4_MODEL_ID, GR4_VERSION_TUPLE).to_vec();
    short_gr4.resize(CONTAINER_HEADER_LEN + CONTAINER_FOOTER_LEN, 0);
    assert!(matches!(
        verify_stock_v121(&short_gr4),
        Err(Gr4CfwError::SizeMismatch { .. })
    ));
}

#[test]
fn patchset_validates_sorting_overlap_fences_caves_and_ro_ext() {
    // Every single forbidden VA range must reject a 1-byte hunk (or cave for RO_EXT guard).
    for fence in FORBIDDEN_RTOS_VA_RANGES {
        if fence.start_va < RTOS_STOCK_END_VA {
            for va in [fence.start_va, fence.end_va - 1] {
                let ps = PatchSet {
                    label: "bad".to_owned(),
                    rtos_hunks: vec![RtosHunk {
                        name: "probe".to_owned(),
                        pillar: PatchPillar::Core,
                        va,
                        expected_stock: vec![0],
                        replacement: vec![1],
                    }],
                    ..PatchSet::default()
                };
                assert!(
                    matches!(ps.validate(), Err(Gr4CfwError::ForbiddenVaOverlap { .. })),
                    "expected rejection at 0x{va:08x} ({})",
                    fence.name
                );
            }
        } else {
            let ps = PatchSet {
                label: "bad-guard".to_owned(),
                rtos_caves: vec![RtosCaveBlob {
                    name: "guard".to_owned(),
                    va: fence.start_va,
                    bytes: vec![0; 4],
                }],
                ..PatchSet::default()
            };
            assert!(matches!(
                ps.validate(),
                Err(Gr4CfwError::ForbiddenVaOverlap { .. })
            ));
        }
    }

    // Unsorted and overlapping hunks rejected.
    let h1 = RtosHunk {
        name: "h1".to_owned(),
        pillar: PatchPillar::Autofocus,
        va: 0x5363_4290,
        expected_stock: vec![0; 4],
        replacement: vec![1; 4],
    };
    let h2 = RtosHunk {
        name: "h2".to_owned(),
        pillar: PatchPillar::Autofocus,
        va: 0x5363_4292,
        expected_stock: vec![0; 4],
        replacement: vec![2; 4],
    };
    assert!(PatchSet {
        rtos_hunks: vec![h2.clone(), h1.clone()],
        ..PatchSet::default()
    }
    .validate()
    .is_err());
    assert!(PatchSet {
        rtos_hunks: vec![h1, h2],
        ..PatchSet::default()
    }
    .validate()
    .is_err());

    // Hunk inside CAVE_A rejected (must use RtosCaveBlob).
    assert!(PatchSet {
        rtos_hunks: vec![RtosHunk {
            name: "in-cave".to_owned(),
            pillar: PatchPillar::Core,
            va: RTOS_CAVE_A_START_VA,
            expected_stock: vec![0; 4],
            replacement: vec![1; 4],
        }],
        ..PatchSet::default()
    }
    .validate()
    .is_err());

    // Cave straddling CAVE_B into embedded header 0x53002000 rejected.
    assert!(matches!(
        PatchSet {
            rtos_caves: vec![RtosCaveBlob {
                name: "spill".to_owned(),
                va: RTOS_CAVE_B_END_VA - 4,
                bytes: vec![0; 8],
            }],
            ..PatchSet::default()
        }
        .validate(),
        Err(Gr4CfwError::ForbiddenVaOverlap { .. })
    ));

    // Cave exceeding L1 MMU 0x5500_0000 ceiling rejected; exact end 0x5500_0000 accepted.
    assert!(PatchSet {
        rtos_caves: vec![RtosCaveBlob {
            name: "over".to_owned(),
            va: RTOS_L1_MMU_RO_END_VA - 4,
            bytes: vec![0; 8],
        }],
        ..PatchSet::default()
    }
    .validate()
    .is_err());
    let exact = PatchSet {
        rtos_caves: vec![RtosCaveBlob {
            name: "edge".to_owned(),
            va: RTOS_L1_MMU_RO_END_VA - 4,
            bytes: vec![0; 4],
        }],
        ..PatchSet::default()
    }
    .validate()
    .unwrap();
    assert_eq!(exact.target_rtos_len, RTOS_MAX_LEN);
    assert!(exact.uses_ro_ext);

    // Unaligned cave VA rejected.
    assert!(PatchSet {
        rtos_caves: vec![RtosCaveBlob {
            name: "unaligned".to_owned(),
            va: RTOS_RO_EXT_START_VA + 2,
            bytes: vec![0; 4],
        }],
        ..PatchSet::default()
    }
    .validate()
    .is_err());

    // RO_EXT rounds up to 512-byte sector boundary.
    let layout = PatchSet {
        rtos_caves: vec![
            RtosCaveBlob {
                name: "cb".to_owned(),
                va: RTOS_CAVE_B_START_VA,
                bytes: vec![1; 16],
            },
            RtosCaveBlob {
                name: "ca".to_owned(),
                va: RTOS_CAVE_A_START_VA,
                bytes: vec![2; 16],
            },
            RtosCaveBlob {
                name: "ro".to_owned(),
                va: 0x5445_ff00,
                bytes: vec![3; 4],
            },
        ],
        ..PatchSet::default()
    }
    .validate()
    .unwrap();
    assert_eq!(layout.target_rtos_len, 0x0146_0000);
    assert_eq!(layout.rtos_growth_bytes, 0x0146_0000 - RTOS_STOCK_LEN);

    // Multi-pillar RO_EXT budget includes Pillar-4 Wi-Fi (0x5446_0000..0x5446_2000).
    assert_eq!(RTOS_RO_EXT_BUDGET_END_VA, 0x5446_2000);
    let wifi_layout = PatchSet {
        rtos_caves: vec![RtosCaveBlob {
            name: "wifi_ro_tail".to_owned(),
            va: RTOS_RO_EXT_BUDGET_END_VA - 4,
            bytes: vec![4; 4],
        }],
        ..PatchSet::default()
    }
    .validate()
    .unwrap();
    assert_eq!(wifi_layout.target_rtos_len, 0x0146_2000);
    assert_eq!(wifi_layout.rtos_growth_bytes, 0x0146_2000 - RTOS_STOCK_LEN);
}

#[test]
fn cpu_sric_partpara_mmu_and_post_res_walk_checks() {
    // Synthetic valid CPU partition (sum32_be == 0).
    let mut cpu = vec![0u8; CPU_LEN];
    cpu[CPU_MODEL_ID_OFF..CPU_MODEL_ID_OFF + 4]
        .copy_from_slice(&u32::from(GR4_MODEL_ID).to_le_bytes());
    for off in [CPU_MARKER_OFF_0, CPU_MARKER_OFF_1] {
        cpu[off..off + 4].copy_from_slice(&GR4_MODEL_PAIR.to_le_bytes());
        cpu[off + 4..off + 8].copy_from_slice(&CONTAINER_MARKER.to_le_bytes());
    }
    let ck = 0u32.wrapping_sub(sum_u32_be(&cpu).unwrap());
    cpu[CPU_CHECKSUM_OFF..CPU_CHECKSUM_OFF + 4].copy_from_slice(&ck.to_be_bytes());
    assert_eq!(verify_cpu_partition(&cpu).unwrap(), ck);
    cpu[CPU_CHECKSUM_OFF..CPU_CHECKSUM_OFF + 4].copy_from_slice(&0xffff_ffffu32.to_be_bytes());
    assert!(matches!(
        verify_cpu_partition(&cpu),
        Err(Gr4CfwError::ChecksumSkipSentinel { .. })
    ));

    // Synthetic valid SRIC partition (sum32_le == 0).
    let mut sric = vec![0u8; SRIC_LEN];
    sric[SRIC_MODEL_PAIR_OFF..SRIC_MODEL_PAIR_OFF + 4]
        .copy_from_slice(&GR4_MODEL_PAIR.to_le_bytes());
    let sck = 0u32.wrapping_sub(sum_u32_le(&sric).unwrap());
    sric[SRIC_LEN - 4..].copy_from_slice(&sck.to_le_bytes());
    assert_eq!(verify_sric_partition(&sric).unwrap(), sck);
    sric[SRIC_LEN - 4..].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
    assert!(matches!(
        verify_sric_partition(&sric),
        Err(Gr4CfwError::ChecksumSkipSentinel { .. })
    ));

    // Synthetic PARTPARA sector-fit check.
    let mut pp = vec![0u8; PARTPARA_LEN];
    pp[0..4].copy_from_slice(&PARTPARA_BASE_SECTOR.to_le_bytes());
    pp[4..8].copy_from_slice(&0x0007_0000u32.to_le_bytes()); // part[0] BOOT
    pp[20..24].copy_from_slice(&(RTOS_PARTPARA_MAX_LEN as u32).to_le_bytes()); // part[1] RTOS
    pp[36..40].copy_from_slice(&0x0001_0000u32.to_le_bytes()); // part[2]
    let tbl = parse_partpara(&pp).unwrap();
    assert_eq!(tbl.entries[1].start_sector, 2432);
    assert_eq!(tbl.entries[2].start_sector, 133_504);
    assert_eq!(
        verify_partpara_fit(&tbl, 1, RTOS_PARTPARA_MAX_LEN).unwrap(),
        131_072
    );
    assert!(verify_partpara_fit(&tbl, 1, RTOS_PARTPARA_MAX_LEN + 1).is_err());

    // Synthetic DspFwUpdate::Update post-RES 2-step walk (including phantom typ=4 rejection).
    let res_payload_len = STOCK_V121_PARTITIONS[12].stock_payload_len;
    let mut stream = Vec::new();
    for pin in &STOCK_V121_PARTITIONS[..12] {
        let mut hdr = [0u8; 16];
        hdr[..pin.kind.tag().len()].copy_from_slice(pin.kind.tag().as_bytes());
        hdr[8..10].copy_from_slice(&pin.typ.to_le_bytes());
        hdr[10..12].copy_from_slice(&pin.pidx.to_le_bytes());
        hdr[12..16].copy_from_slice(&0u32.to_le_bytes());
        stream.extend_from_slice(&hdr);
    }
    let res_hdr_off = stream.len();
    let mut res_hdr = [0u8; 16];
    res_hdr[..3].copy_from_slice(b"RES");
    res_hdr[8..10].copy_from_slice(&6u16.to_le_bytes());
    res_hdr[10..12].copy_from_slice(&0xffffu16.to_le_bytes());
    res_hdr[12..16].copy_from_slice(&RES_ENTRY_COUNT.to_le_bytes());
    stream.extend_from_slice(&res_hdr);
    stream.resize(stream.len() + res_payload_len + 4, 0);
    let s0 = res_hdr_off + 16 + RES_ENTRY_COUNT as usize;
    stream[s0 + 8..s0 + 10].copy_from_slice(&POST_RES_STEP0_TYP.to_le_bytes());
    stream[s0 + 12..s0 + 16].copy_from_slice(&POST_RES_STEP0_LEN.to_le_bytes());
    let s1 = s0 + 16 + POST_RES_STEP0_LEN as usize;
    stream[s1 + 8..s1 + 10].copy_from_slice(&POST_RES_STEP1_TYP.to_le_bytes());
    stream[s1 + 12..s1 + 16].copy_from_slice(&POST_RES_STEP1_LEN.to_le_bytes());

    let walk = simulate_dsp_fw_update_walk(&stream).expect("valid 2-step walk");
    assert_eq!(walk.post_res_steps.len(), 2);
    assert!(walk.clean_exit);

    // Phantom typ=1..=6 must fail closed.
    for phantom in 1u16..=6 {
        stream[s0 + 8..s0 + 10].copy_from_slice(&phantom.to_le_bytes());
        assert!(simulate_dsp_fw_update_walk(&stream)
            .unwrap_err()
            .to_string()
            .contains("phantom"));
    }
    // Extra trailing bytes change rem and must fail closed.
    stream[s0 + 8..s0 + 10].copy_from_slice(&POST_RES_STEP0_TYP.to_le_bytes());
    stream.extend_from_slice(&[0; 4]);
    assert!(simulate_dsp_fw_update_walk(&stream).is_err());
}

#[test]
fn lz4_and_squashfs_roundtrip_boundaries_and_overlay_fences() {
    // LZ4 edge sizes (0, 1, 5, 12, 13, 19, 270, 131072) + PRNG + overlap.
    for &sz in &[0usize, 1, 4, 5, 11, 12, 13, 15, 19, 270, 4096, 131_072] {
        let rep = vec![b'Z'; sz];
        let c = lz4_compress_block(&rep);
        assert_eq!(lz4_decompress_block(&c, sz).unwrap(), rep);
        let rnd = xorshift_bytes(0x1234 + sz as u64, sz);
        let cr = lz4_compress_block(&rnd);
        assert_eq!(lz4_decompress_block(&cr, sz).unwrap(), rnd);
    }
    assert!(lz4_decompress_block(&[], 16).is_err());
    // Zero offset rejected.
    assert!(lz4_decompress_block(&[0x10, b'a', 0x00, 0x00, 0x10, b'b'], 16).is_err());

    // Build a synthetic SquashFS tree exercising >256 entries in one dir (multi-header
    // + >8 KiB spanning metadata), empty dir, empty file, duplicate fragments,
    // multi-block file (>131072 B), symlink, blk/chr devnodes, fifo, socket, multi-UID/GID.
    let mut big_dir = BTreeMap::new();
    for i in 0..300u32 {
        let name = format!("item_{i:03}.txt").into_bytes();
        let data = if i % 2 == 0 {
            b"shared-duplicate-fragment-payload".to_vec()
        } else {
            format!("unique-payload-{i:03}-{}", "x".repeat(40)).into_bytes()
        };
        big_dir.insert(
            name,
            SquashfsNode {
                mode: 0o644,
                uid: if i == 7 { 1000 } else { 0 },
                gid: if i == 7 { 100 } else { 0 },
                mtime: 1_700_000_000 + i,
                kind: SquashfsNodeKind::RegularFile(data),
            },
        );
    }
    let mut dev_dir = BTreeMap::new();
    dev_dir.insert(
        b"null".to_vec(),
        SquashfsNode {
            mode: 0o666,
            uid: 0,
            gid: 0,
            mtime: 1_700_000_000,
            kind: SquashfsNodeKind::CharDevice((1 << 8) | 3),
        },
    );
    dev_dir.insert(
        b"ram0".to_vec(),
        SquashfsNode {
            mode: 0o660,
            uid: 0,
            gid: 0,
            mtime: 1_700_000_000,
            kind: SquashfsNodeKind::BlockDevice(1 << 8),
        },
    );
    let mut etc_dir = BTreeMap::new();
    etc_dir.insert(
        b"rc.local".to_vec(),
        SquashfsNode {
            mode: 0o755,
            uid: 0,
            gid: 0,
            mtime: 1_700_000_010,
            kind: SquashfsNodeKind::RegularFile(b"#!/bin/sh\nexit 0\n".to_vec()),
        },
    );
    etc_dir.insert(
        b"link_to_dev".to_vec(),
        SquashfsNode {
            mode: 0o777,
            uid: 0,
            gid: 0,
            mtime: 1_700_000_010,
            kind: SquashfsNodeKind::Symlink(b"/dev".to_vec()),
        },
    );
    let mut root_children = BTreeMap::new();
    root_children.insert(
        b"big".to_vec(),
        SquashfsNode {
            mode: 0o755,
            uid: 0,
            gid: 0,
            mtime: 1_700_000_000,
            kind: SquashfsNodeKind::Directory(big_dir),
        },
    );
    root_children.insert(
        b"dev".to_vec(),
        SquashfsNode {
            mode: 0o755,
            uid: 0,
            gid: 0,
            mtime: 1_700_000_000,
            kind: SquashfsNodeKind::Directory(dev_dir),
        },
    );
    root_children.insert(
        b"empty_dir".to_vec(),
        SquashfsNode {
            mode: 0o755,
            uid: 0,
            gid: 0,
            mtime: 1_700_000_000,
            kind: SquashfsNodeKind::Directory(BTreeMap::new()),
        },
    );
    root_children.insert(
        b"empty_file".to_vec(),
        SquashfsNode {
            mode: 0o644,
            uid: 0,
            gid: 0,
            mtime: 1_700_000_000,
            kind: SquashfsNodeKind::RegularFile(Vec::new()),
        },
    );
    root_children.insert(
        b"etc".to_vec(),
        SquashfsNode {
            mode: 0o755,
            uid: 0,
            gid: 0,
            mtime: 1_700_000_000,
            kind: SquashfsNodeKind::Directory(etc_dir),
        },
    );
    let mut large = vec![0x33u8; 131_072];
    large.extend_from_slice(&xorshift_bytes(77, 131_072));
    large.extend_from_slice(&vec![0x77u8; 5000]);
    root_children.insert(
        b"large.blob".to_vec(),
        SquashfsNode {
            mode: 0o640,
            uid: 0,
            gid: 0,
            mtime: 1_700_000_000,
            kind: SquashfsNodeKind::RegularFile(large),
        },
    );
    root_children.insert(
        b"pipe".to_vec(),
        SquashfsNode {
            mode: 0o600,
            uid: 0,
            gid: 0,
            mtime: 1_700_000_000,
            kind: SquashfsNodeKind::Fifo,
        },
    );
    root_children.insert(
        b"sock".to_vec(),
        SquashfsNode {
            mode: 0o700,
            uid: 0,
            gid: 0,
            mtime: 1_700_000_000,
            kind: SquashfsNodeKind::Socket,
        },
    );
    let root = SquashfsNode {
        mode: 0o755,
        uid: 0,
        gid: 0,
        mtime: STOCK_V121_INITFS_MKFS_TIME,
        kind: SquashfsNodeKind::Directory(root_children),
    };

    let (img1, rep1) = write_squashfs_lz4(&root, STOCK_V121_INITFS_MKFS_TIME).unwrap();
    let (img2, rep2) = write_squashfs_lz4(&root, STOCK_V121_INITFS_MKFS_TIME).unwrap();
    assert_eq!(img1, img2);
    assert_eq!(rep1, rep2);
    assert_eq!(rep1.flags, SQUASHFS_STOCK_FLAGS);
    assert_eq!(rep1.block_size, SQUASHFS_BLOCK_SIZE);
    assert_eq!(rep1.id_count, 3);
    assert!(rep1.deduplicated_files >= 149);
    assert!(img1.len().is_multiple_of(INITFS_ALIGN_BYTES));

    let parsed = parse_squashfs_lz4(&img1).unwrap();
    assert_eq!(parsed.root, root);

    // Reject non-LZ4 compression, xattrs, and non-zero trailing padding.
    let mut bad_comp = img1.clone();
    bad_comp[20..22].copy_from_slice(&1u16.to_le_bytes()); // zlib
    assert!(parse_squashfs_superblock(&bad_comp).is_err());

    let mut bad_xattr = img1.clone();
    bad_xattr[56..64].copy_from_slice(&128u64.to_le_bytes());
    assert!(parse_squashfs_superblock(&bad_xattr).is_err());

    if rep1.bytes_used < img1.len() {
        let mut bad_pad = img1.clone();
        bad_pad[rep1.bytes_used] = 1;
        assert!(parse_squashfs_superblock(&bad_pad).is_err());
    }

    // Valid overlay: replace + add with created parent dir.
    let overlays = vec![
        InitfsOverlay::ReplaceFile {
            path: "etc/rc.local".to_owned(),
            content: b"#!/bin/sh\necho ok\nexit 0\n".to_vec(),
            mode: None,
        },
        InitfsOverlay::AddFile {
            path: "opt/gr4/policy.conf".to_owned(),
            content: b"mode=gated\n".to_vec(),
            mode: 0o644,
            create_parent_dirs: true,
        },
    ];
    let (ov_img, ov_rep) = repack_initfs_with_overlays(&img1, &overlays).unwrap();
    assert_eq!(ov_rep.counts.total, rep1.counts.total + 3); // opt, opt/gr4, policy.conf
    let ov_tree = parse_squashfs_lz4(&ov_img).unwrap();
    assert_eq!(ov_tree.get("etc/rc.local").unwrap().mode, 0o755);
    assert_eq!(ov_tree.get("opt/gr4/policy.conf").unwrap().mode, 0o644);

    // Forbidden overlay paths, modes, and flash-tool/device payloads.
    for bad_path in [
        "",
        "/etc/rc.local",
        "etc/",
        "etc/../etc/rc.local",
        "etc/./rc.local",
        "etc//rc.local",
        "etc\\rc.local",
        "etc/bad\0name",
        "dev/null",
        "dev/mtd0",
        "proc/mtd",
        "sys/class/mtd/x",
        "lib/firmware/regulatory.db",
        "lib/firmware/regulatory.db.p7s",
        "usr/sbin/flash_erase",
        "usr/bin/nandwrite",
    ] {
        let ov = InitfsOverlay::AddFile {
            path: bad_path.to_owned(),
            content: b"ok".to_vec(),
            mode: 0o644,
            create_parent_dirs: true,
        };
        assert!(
            validate_initfs_overlay(&ov).is_err(),
            "should reject path {bad_path:?}"
        );
    }
    for bad_body in [
        b"dd if=x of=/dev/mtd0".as_slice(),
        b"cat /dev/mmcblk0".as_slice(),
        b"flash_erase /x 0 0".as_slice(),
        b"nandwrite -p".as_slice(),
        b"fw_setenv bootcmd x".as_slice(),
    ] {
        let ov = InitfsOverlay::ReplaceFile {
            path: "etc/rc.local".to_owned(),
            content: bad_body.to_vec(),
            mode: None,
        };
        assert!(validate_initfs_overlay(&ov).is_err());
    }
    // Setuid bit rejected.
    assert!(validate_initfs_overlay(&InitfsOverlay::AddFile {
        path: "opt/x".to_owned(),
        content: b"ok".to_vec(),
        mode: 0o4755,
        create_parent_dirs: true,
    })
    .is_err());
    // Symlink traversal and replacing a symlink rejected.
    assert!(repack_initfs_with_overlays(
        &img1,
        &[InitfsOverlay::AddFile {
            path: "etc/link_to_dev/x".to_owned(),
            content: b"ok".to_vec(),
            mode: 0o644,
            create_parent_dirs: true,
        }]
    )
    .is_err());
    assert!(repack_initfs_with_overlays(
        &img1,
        &[InitfsOverlay::ReplaceFile {
            path: "etc/link_to_dev".to_owned(),
            content: b"ok".to_vec(),
            mode: None,
        }]
    )
    .is_err());

    // Hard 31 MiB slram0 cap enforced on write.
    let mut huge_children = BTreeMap::new();
    huge_children.insert(
        b"huge".to_vec(),
        SquashfsNode {
            mode: 0o644,
            uid: 0,
            gid: 0,
            mtime: 0,
            kind: SquashfsNodeKind::RegularFile(xorshift_bytes(0x9999, INITFS_SLRAM0_MAX_LEN)),
        },
    );
    let huge_root = SquashfsNode {
        mode: 0o755,
        uid: 0,
        gid: 0,
        mtime: 0,
        kind: SquashfsNodeKind::Directory(huge_children),
    };
    assert!(matches!(
        write_squashfs_lz4(&huge_root, 0),
        Err(Gr4CfwError::LimitExceeded {
            limit: INITFS_SLRAM0_MAX_LEN,
            ..
        })
    ));
}

#[test]
fn killswitch_cfg_ipc_and_dcim_safe_sd_staging() {
    let cfg = EnableConfig {
        enable: true,
        af: true,
        instant_ui: true,
        battery: false,
        wifi: false,
    };
    let encoded = encode_enable_cfg(&cfg);
    assert!(encoded.contains("wifi=0\n"));
    assert!(encoded.len() <= ENABLE_CFG_MAX_BYTES);
    assert_eq!(parse_enable_cfg_strict(encoded.as_bytes()).unwrap(), cfg);
    assert_eq!(parse_enable_cfg_fail_closed(encoded.as_bytes()), cfg);

    // RTOS 12-B slot + Core 3 Linux IPC word round-trip and fail-closed guards.
    let slot = cfg.to_rtos_slot();
    assert_eq!(slot.boot_magic, CFW_BOOT_MAGIC);
    assert_ne!(slot.enable_flags & CFW_FLAG_MASTER_ARMED, 0);
    assert_ne!(slot.enable_flags & CFW_FLAG_AF_ACTUATOR_FENCE, 0);
    assert_eq!(
        RtosKillSwitchSlot::from_le_bytes(slot.to_le_bytes()).decode_effective(),
        cfg
    );
    // Faulting the actuator fence disables AF while leaving UI intact.
    let mut faulted = slot;
    faulted.fault_latch = CFW_FLAG_AF_ACTUATOR_FENCE;
    assert!(!faulted.decode_effective().af);
    assert!(faulted.decode_effective().instant_ui);
    // Wrong magic or zeroed flags -> ALL_STOCK.
    let mut bad_magic = slot;
    bad_magic.boot_magic ^= 1;
    assert_eq!(bad_magic.decode_effective(), EnableConfig::ALL_STOCK);
    assert_eq!(
        RtosKillSwitchSlot::STOCK_ZERO.decode_effective(),
        EnableConfig::ALL_STOCK
    );

    let ipc = cfg.to_linux_ipc_slot();
    assert_eq!(ipc.magic, LINUX_IPC_MAGIC);
    assert_eq!(&ipc.to_le_bytes()[..4], b"G4LX");
    assert_eq!(ipc.enable_flags, slot.enable_flags);
    assert_eq!(
        slot.enable_flags,
        CFW_FLAG_MASTER_ARMED | 0x0000_7fff | (1 << 20) | (1 << 21)
    );
    let all_on = EnableConfig {
        enable: true,
        af: true,
        instant_ui: true,
        battery: true,
        wifi: true,
    };
    assert_eq!(
        all_on.to_rtos_slot().enable_flags,
        CFW_FLAG_MASTER_ARMED
            | CFW_FLAG_AF_DEFAULT
            | CFW_FLAG_INSTANT_UI_DEFAULT
            | CFW_FLAG_BATTERY_DEFAULT
            | CFW_FLAG_WIFI_DEFAULT
    );
    assert_eq!(CFW_FLAG_BATT_MASK, 0x0300_0000);
    assert_eq!(CFW_FLAG_BATTERY_DEFAULT, (1 << 24) | (1 << 25));
    assert_eq!(CFW_FLAG_WIFI_T1, 1 << 26);
    assert_eq!(CFW_FLAG_WIFI_T2, 1 << 27);
    assert_eq!(CFW_FLAG_WIFI_DEFAULT, 0x0c00_0000);
    assert_eq!(CFW_FLAG_WIFI_MASK, 0x0c00_0000);
    assert_eq!(CFW_FLAG_BATT_MASK & CFW_FLAG_WIFI_MASK, 0);
    assert_eq!(
        CFW_FLAG_AF_MASK
            | CFW_FLAG_UI_MASK
            | CFW_FLAG_BATT_MASK
            | CFW_FLAG_WIFI_MASK
            | CFW_FLAG_FW_MASK
            | CFW_FLAG_MASTER_ARMED,
        u32::MAX
    );

    // Wi-Fi-only must never alias battery=true (regression for 0x0f00_0000 overlap),
    // and faulting b26 disables Wi-Fi while faulting b27 alone leaves Tier 1 active.
    let wifi_only = EnableConfig {
        enable: true,
        af: false,
        instant_ui: false,
        battery: false,
        wifi: true,
    };
    assert!(wifi_only.is_any_active());
    let wifi_enc = encode_enable_cfg(&wifi_only);
    assert!(wifi_enc.contains("battery=0\nwifi=1\ncrc32="));
    assert_eq!(
        parse_enable_cfg_strict(wifi_enc.as_bytes()).unwrap(),
        wifi_only
    );
    let wifi_slot = wifi_only.to_rtos_slot();
    assert_eq!(wifi_slot.enable_flags, 0x8c00_0000);
    assert_eq!(wifi_slot.decode_effective(), wifi_only);
    let wifi_ipc = wifi_only.to_linux_ipc_slot();
    assert_eq!(
        LinuxIpcSlot::from_le_bytes(wifi_ipc.to_le_bytes()).decode_effective(false),
        wifi_only
    );
    assert_eq!(wifi_ipc.decode_effective(true), EnableConfig::ALL_STOCK);
    let mut wifi_t2_fault = wifi_slot;
    wifi_t2_fault.fault_latch = CFW_FLAG_WIFI_T2;
    assert!(wifi_t2_fault.decode_effective().wifi);
    assert!(!wifi_t2_fault.decode_effective().battery);
    let mut wifi_t1_fault = wifi_slot;
    wifi_t1_fault.fault_latch = CFW_FLAG_WIFI_T1;
    assert!(!wifi_t1_fault.decode_effective().wifi);
    assert!(!wifi_t1_fault.decode_effective().battery);
    let b27_only = decode_linux_ipc(
        LINUX_IPC_MAGIC,
        CFW_FLAG_MASTER_ARMED | CFW_FLAG_WIFI_T2,
        false,
    );
    assert!(b27_only.enable && !b27_only.wifi && !b27_only.battery);
    let b26_only = decode_linux_ipc(
        LINUX_IPC_MAGIC,
        CFW_FLAG_MASTER_ARMED | CFW_FLAG_WIFI_T1,
        false,
    );
    assert!(b26_only.enable && b26_only.wifi && !b26_only.battery);
    let wifi_stage = build_enable_sd_stage(&wifi_only, CameraDrive::MicroSdC, &[]).unwrap();
    assert!(wifi_stage.files[1]
        .content
        .contains("Effective state: enable=1 af=0 instant_ui=0 battery=0 wifi=1\n"));

    // Legacy 6-key ENABLE.CFG (omitting optional wifi=) defaults to wifi=false.
    let six_key =
        "schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=1\ninstant_ui=1\nbattery=0\n";
    let six_key = format!(
        "{six_key}crc32={:08x}\n",
        crc32fast::hash(six_key.as_bytes())
    );
    assert_eq!(parse_enable_cfg_strict(six_key.as_bytes()).unwrap(), cfg);
    // CRLF with wifi=1 and reordered optional key before crc32= also parses cleanly.
    let crlf_wifi = "schema=gr4-cfw-enable/v1\r\ntarget=gr4-v1.21\r\nwifi=1\r\nenable=1\r\naf=0\r\ninstant_ui=0\r\nbattery=0\r\n";
    let crlf_wifi = format!(
        "{crlf_wifi}crc32={:08x}\r\n",
        crc32fast::hash(crlf_wifi.as_bytes())
    );
    assert_eq!(
        parse_enable_cfg_strict(crlf_wifi.as_bytes()).unwrap(),
        wifi_only
    );
    assert_eq!(LINUX_IPC_MAGIC_VA, 0x50ac_1000);
    assert_eq!(LINUX_IPC_FLAGS_VA, 0x50ac_1004);
    assert_eq!(
        LinuxIpcSlot::from_le_bytes(ipc.to_le_bytes()).decode_effective(false),
        cfg
    );
    assert_eq!(
        decode_linux_ipc(ipc.magic, ipc.enable_flags, true),
        EnableConfig::ALL_STOCK
    );
    assert_eq!(
        decode_linux_ipc(ipc.magic, ipc.enable_flags & !CFW_FLAG_MASTER_ARMED, false),
        EnableConfig::ALL_STOCK
    );
    assert!(
        !decode_linux_ipc(
            ipc.magic,
            ipc.enable_flags & !CFW_FLAG_AF_ACTUATOR_FENCE,
            false
        )
        .af
    );
    assert_eq!(
        decode_linux_ipc(0xdead_beef, ipc.enable_flags, false),
        EnableConfig::ALL_STOCK
    );

    // enable=0 forces all pillars off and encodes 0 slot / 0 IPC slot.
    let disabled = EnableConfig {
        enable: false,
        af: true,
        instant_ui: true,
        battery: true,
        wifi: true,
    };
    let dis_enc = encode_enable_cfg(&disabled);
    assert_eq!(
        parse_enable_cfg_fail_closed(dis_enc.as_bytes()),
        EnableConfig::ALL_STOCK
    );
    assert_eq!(disabled.to_rtos_slot(), RtosKillSwitchSlot::STOCK_ZERO);
    assert_eq!(disabled.to_linux_ipc_slot(), LinuxIpcSlot::STOCK_ZERO);

    // Malformed / bit-flipped / truncated / unknown key / duplicate / oversized -> ALL_STOCK.
    let flipped = encoded.replace("battery=0", "battery=1");
    assert!(parse_enable_cfg_strict(flipped.as_bytes()).is_err());
    assert_eq!(
        parse_enable_cfg_fail_closed(flipped.as_bytes()),
        EnableConfig::ALL_STOCK
    );
    let no_crc = encoded.split("crc32=").next().unwrap();
    assert_eq!(
        parse_enable_cfg_fail_closed(no_crc.as_bytes()),
        EnableConfig::ALL_STOCK
    );
    assert_eq!(parse_enable_cfg_fail_closed(b""), EnableConfig::ALL_STOCK);
    assert_eq!(
        parse_enable_cfg_fail_closed(&vec![b'#'; ENABLE_CFG_MAX_BYTES + 1]),
        EnableConfig::ALL_STOCK
    );
    let with_unknown = "schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=1\ninstant_ui=0\nbattery=0\nextra=1\n";
    let with_unknown = format!(
        "{with_unknown}crc32={:08x}\n",
        crc32fast::hash(with_unknown.as_bytes())
    );
    assert_eq!(
        parse_enable_cfg_fail_closed(with_unknown.as_bytes()),
        EnableConfig::ALL_STOCK
    );
    let with_dup = "schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\nenable=1\naf=1\ninstant_ui=0\nbattery=0\n";
    let with_dup = format!(
        "{with_dup}crc32={:08x}\n",
        crc32fast::hash(with_dup.as_bytes())
    );
    assert_eq!(
        parse_enable_cfg_fail_closed(with_dup.as_bytes()),
        EnableConfig::ALL_STOCK
    );
    for bad_wifi_body in [
        "schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=0\ninstant_ui=0\nbattery=0\nwifi=0\nwifi=1\n",
        "schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=0\ninstant_ui=0\nbattery=0\nwifi=2\n",
        "schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=0\ninstant_ui=0\nbattery=0\nwifi=true\n",
        "schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=0\ninstant_ui=0\nbattery=0\nwifi=\n",
    ] {
        let signed = format!(
            "{bad_wifi_body}crc32={:08x}\n",
            crc32fast::hash(bad_wifi_body.as_bytes())
        );
        assert!(parse_enable_cfg_strict(signed.as_bytes()).is_err());
        assert_eq!(
            parse_enable_cfg_fail_closed(signed.as_bytes()),
            EnableConfig::ALL_STOCK
        );
    }
    let wifi_after_crc = format!("{six_key}wifi=1\n");
    assert!(parse_enable_cfg_strict(wifi_after_crc.as_bytes()).is_err());
    let mut with_nul = encoded.as_bytes().to_vec();
    with_nul.push(0);
    assert_eq!(
        parse_enable_cfg_fail_closed(&with_nul),
        EnableConfig::ALL_STOCK
    );

    // Boot-mode & MENU+Power & card-present gating.
    assert_eq!(
        evaluate_boot_killswitch(0, 0, true, Some(encoded.as_bytes())),
        cfg
    );
    for bad_mode in [1, 2, 5, 6, 7, 8, 10] {
        assert_eq!(
            evaluate_boot_killswitch(bad_mode, 0, true, Some(encoded.as_bytes())),
            EnableConfig::ALL_STOCK
        );
    }
    assert_eq!(
        evaluate_boot_killswitch(0, MENU_POWER_FLAG_MAGIC, true, Some(encoded.as_bytes())),
        EnableConfig::ALL_STOCK
    );
    assert_eq!(
        evaluate_boot_killswitch(0, 0, false, Some(encoded.as_bytes())),
        EnableConfig::ALL_STOCK
    );
    assert_eq!(
        evaluate_boot_killswitch(0, 0, true, None),
        EnableConfig::ALL_STOCK
    );

    // Camera drive path checks: ONLY C:\ allowed.
    assert!(validate_camera_enable_path(r"C:\GR\ENABLE.CFG").is_ok());
    assert!(validate_camera_enable_path(r"C:\GR\README.txt").is_ok());
    for bad in [
        r"I:\GR\ENABLE.CFG",
        r"H:\GR\ENABLE.CFG",
        r"E:\GR\ENABLE.CFG",
        r"B:\GR\ENABLE.CFG",
        r"C:\DCIM\ENABLE.CFG",
        r"C:\FWDC248B.BIN",
        "GR/ENABLE.CFG",
    ] {
        assert!(validate_camera_enable_path(bad).is_err(), "{bad}");
    }

    // Filesystem DCIM-safe staging.
    let tmp = TempDirGuard::new("sd");
    let dcim = tmp.path().join("DCIM").join("100RICOH");
    fs::create_dir_all(&dcim).unwrap();
    let photo = dcim.join("R0000001.JPG");
    fs::write(&photo, b"precious-photo-bytes").unwrap();

    assert!(stage_enable_cfg_to_dir(tmp.path(), CameraDrive::InternalUserI, &cfg).is_err());
    assert!(stage_enable_cfg_to_dir(tmp.path(), CameraDrive::InternalOtaH, &cfg).is_err());
    assert!(stage_enable_cfg_to_dir(&dcim, CameraDrive::MicroSdC, &cfg).is_err());

    let receipt = stage_enable_cfg_to_dir(tmp.path(), CameraDrive::MicroSdC, &cfg).unwrap();
    assert!(receipt.readback_verified);
    assert!(receipt.plan.dcim_present_and_untouched);
    assert_eq!(fs::read(&photo).unwrap(), b"precious-photo-bytes");
    assert_eq!(
        fs::read_to_string(tmp.path().join("GR/ENABLE.CFG")).unwrap(),
        encoded
    );
    assert!(tmp.path().join("GR/README.txt").is_file());

    // Stale root updater/bypass blocks staging.
    fs::write(tmp.path().join("FWBYPASS"), b"").unwrap();
    assert!(stage_enable_cfg_to_dir(tmp.path(), CameraDrive::MicroSdC, &cfg).is_err());
    fs::remove_file(tmp.path().join("FWBYPASS")).unwrap();

    // Symlink escape from GR/ENABLE.CFG into DCIM is refused.
    #[cfg(unix)]
    {
        let cfg_path = tmp.path().join("GR/ENABLE.CFG");
        fs::remove_file(&cfg_path).unwrap();
        std::os::unix::fs::symlink(&photo, &cfg_path).unwrap();
        assert!(stage_enable_cfg_to_dir(tmp.path(), CameraDrive::MicroSdC, &cfg).is_err());
        assert_eq!(fs::read(&photo).unwrap(), b"precious-photo-bytes");
    }
}

#[test]
fn preflight_gates_g1_to_g8_fail_closed_and_respect_compile_gate() {
    let audit = SafetyAuditReport {
        patchset_label: "test".to_owned(),
        all_passed: true,
        flash_stage_enabled: CFW_FLASH_STAGE_ENABLED,
        stock_packed_sha256: STOCK_V121_PACKED_SHA256.to_owned(),
        stock_unpacked_sha256: STOCK_V121_UNPACKED_SHA256.to_owned(),
        repacked_sha256: "a".repeat(64),
        repacked_unpacked_sha256: "b".repeat(64),
        version_word: GR4_VERSION_WORD,
        fw_type: 2,
        packed_len: 39_000_000,
        comp_len: 38_999_000,
        uncomp_len: STOCK_V121_UNPACKED_LEN,
        pad_len: 0,
        outer_file_checksum: 0x1234_5678,
        inner_tail_checksum: 0x8765_4321,
        cpu_checksum_be: CPU_STOCK_CHECKSUM_BE,
        sric_checksum_le: SRIC_STOCK_CHECKSUM_LE,
        image1_peak_bytes: 125_000_000,
        image1_free_bytes: IMAGE1_POOL_LEN - 125_000_000,
        rtos_len: RTOS_STOCK_LEN,
        rtos_growth_bytes: 0,
        rtos_sectors: (RTOS_STOCK_LEN / 512) as u32,
        rtos_changed_bytes: 0,
        rtos_l1_mmu_sections_verified: 21,
        initfs_len: 21_975_040,
        initfs_sectors: 21_975_040 / 512,
        initfs_bytes_used: STOCK_V121_INITFS_BYTES_USED,
        initfs_bytes_used_sha256: STOCK_V121_INITFS_BYTES_USED_SHA256.to_owned(),
        initfs_slram0_free_bytes: INITFS_SLRAM0_MAX_LEN - 21_975_040,
        initfs_inode_count: STOCK_V121_INITFS_INODE_COUNT,
        fenced_firmware_files_verified: 25,
        relc_stats: RelcStreamStats::default(),
        dsp_walk: DspFwUpdateWalkReport {
            real_headers_visited: 13,
            res_header_offset: 0x03df_c968,
            post_res_steps: vec![
                PostResStep {
                    offset: 0x03df_c997,
                    typ: POST_RES_STEP0_TYP,
                    hdr_len: POST_RES_STEP0_LEN,
                    remaining_after_header: 0x0046_d13d,
                    exited: false,
                },
                PostResStep {
                    offset: 0x0415_bda7,
                    typ: POST_RES_STEP1_TYP,
                    hdr_len: POST_RES_STEP1_LEN,
                    remaining_after_header: POST_RES_STEP1_REM,
                    exited: true,
                },
            ],
            clean_exit: true,
        },
        partitions: STOCK_V121_PARTITIONS
            .iter()
            .map(|p| PartitionAuditEntry {
                kind: p.kind,
                fenced: p.fenced,
                header_offset: p.stock_header_offset,
                payload_len: p.stock_payload_len,
                stock_payload_len: p.stock_payload_len,
                diff_bytes: 0,
                sum32_le: p.sum32_le,
                sha256: p.sha256.to_owned(),
            })
            .collect(),
        invariants: [
            InvariantId::I1,
            InvariantId::I2,
            InvariantId::I3,
            InvariantId::I4,
            InvariantId::I5,
            InvariantId::I6,
        ]
        .into_iter()
        .map(|id| InvariantCheck {
            id,
            passed: true,
            summary: "ok".to_owned(),
        })
        .collect(),
    };
    let good = PreflightInput {
        audit: Some(audit),
        live_model_id: Some(GR4_MODEL_ID),
        live_version_word: Some(GR4_VERSION_WORD),
        live_build_revision: Some(GR4_BUILD_REVISION),
        user_confirmed_model: true,
        tier0_ram_trial_passed: true,
        silicon_relc_decoded_sha256: Some("b".repeat(64)),
        tier1_backup_verified: true,
        sd_readback_sha256: Some("a".repeat(64)),
        battery_percent: MIN_INSTALL_BATTERY_PERCENT,
        sd_free_bytes: MIN_SD_FREE_BYTES,
        power_loss_risk_acknowledged: true,
        cold_emulation_passed: true,
        sd_root_entries: vec![SdRootEntry {
            name: "DCIM".to_owned(),
            is_dir: true,
        }],
        sd_has_enable_cfg: false,
    };

    let rep = evaluate_preflight_gates(&good);
    assert!(rep.all_gates_passed);
    assert!(!rep.can_stage_flash, "compile-time gate must stay false");
    assert_eq!(rep.gates.len(), 8);

    // GR IV HDF passes G2; Monochrome fails G2.
    let mut hdf = good.clone();
    hdf.live_model_id = Some(MODEL_ID_GR4_HDF);
    assert!(evaluate_preflight_gates(&hdf).all_gates_passed);

    let mut mono = good.clone();
    mono.live_model_id = Some(MODEL_ID_GR4_MONOCHROME);
    assert!(!evaluate_preflight_gates(&mono).gates[1].passed);

    // Battery 79% fails G7; stale KB636*.BIN or ENABLE.CFG fails G8; packed > 64 MiB fails G6.
    let mut low_batt = good.clone();
    low_batt.battery_percent = 79;
    assert!(!evaluate_preflight_gates(&low_batt).gates[6].passed);

    let mut dirty_sd = good.clone();
    dirty_sd.sd_root_entries.push(SdRootEntry {
        name: "KB636FAC.BIN".to_owned(),
        is_dir: false,
    });
    assert!(!evaluate_preflight_gates(&dirty_sd).gates[7].passed);

    let mut has_cfg = good.clone();
    has_cfg.sd_has_enable_cfg = true;
    assert!(!evaluate_preflight_gates(&has_cfg).gates[7].passed);

    let mut too_big = good.clone();
    too_big.audit.as_mut().unwrap().packed_len = MAX_PACKED_LEN + 4;
    assert!(!evaluate_preflight_gates(&too_big).gates[5].passed);

    // Forged empty partitions/invariants list fails G5.
    let mut empty_parts = good;
    empty_parts.audit.as_mut().unwrap().partitions.clear();
    assert!(!evaluate_preflight_gates(&empty_parts).gates[4].passed);
}
