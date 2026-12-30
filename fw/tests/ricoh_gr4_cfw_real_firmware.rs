#![cfg(feature = "std")]
//! Optional real-firmware integration suite against an unmodified user-supplied
//! Ricoh GR IV (`KB636`) `v1.21` `fwdc248b.bin` pointed to by
//! `GR4_TEST_FWDC248B`.
//!
//! Optional companion environment variables:
//! - `GR4_TEST_GR3_FW`: official GR III `fwdc239b.bin` (cross-target reject)
//! - `GR4_TEST_GR3X_FW`: official GR IIIx `fwdc243b.bin` (cross-target reject)
//! - `GR4_TEST_FUJI_FW`: official Fujifilm `FPUPDATE.DAT` (cross-target reject)
//! - `GR4_TEST_UNSQUASHFS`: path to an independent `unsquashfs` binary to
//!   cross-validate the repacked `INITFS` images (`-s`, `-lln`, `-d` SHA-256)
//! - `GR4_TEST_DUMP_DIR`: optional directory to emit `initfs_lossless.sqsh` and
//!   `initfs_overlay.sqsh` for external inspection
//!
//! When `GR4_TEST_FWDC248B` is unset (default in CI), tests return immediately
//! so the repository remains 100% free of proprietary firmware blobs.

use gr_fw::targets::ricoh_gr4_cfw::constants::*;
use gr_fw::targets::ricoh_gr4_cfw::*;
use gr_fw::{
    sha256_hex, sum_u32_le, unpack_container, PartitionKind, MAX_PACKED_LEN, PARTITION_HEADER_LEN,
    RTOS_LOAD_VA,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

fn env_path(name: &str) -> Option<PathBuf> {
    let val = std::env::var_os(name)?;
    if val.is_empty() {
        None
    } else {
        Some(PathBuf::from(val))
    }
}

struct TempDirGuard(PathBuf);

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

fn verify_with_unsquashfs(
    unsquashfs: &Path,
    stock_img: &[u8],
    repacked_img: &[u8],
    overlay_img: &[u8],
    expected_stock: &SquashfsTree,
    expected_overlay: &SquashfsTree,
) {
    let work = std::env::temp_dir().join(format!("gr4_cfw_unsq_{}", std::process::id()));
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).expect("create unsquashfs work dir");
    let _guard = TempDirGuard(work.clone());

    let stock_p = work.join("stock.sqsh");
    let rep_p = work.join("repacked.sqsh");
    let ov_p = work.join("overlay.sqsh");
    fs::write(&stock_p, stock_img).unwrap();
    fs::write(&rep_p, repacked_img).unwrap();
    fs::write(&ov_p, overlay_img).unwrap();

    // Compare `unsquashfs -lln` (modes, uid/gid, file size or major/minor, mtime, path, symlink).
    // Directory byte sizes reflect SquashFS directory-table grouping, so normalize dir size col.
    let run_lln = |img: &Path| -> Vec<String> {
        let out = Command::new(unsquashfs)
            .args(["-lln"])
            .arg(img)
            .output()
            .expect("run unsquashfs -lln");
        assert!(
            out.status.success(),
            "unsquashfs -lln failed on {}: {}",
            img.display(),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8(out.stdout).expect("utf8 lln");
        text.lines()
            .map(|line| {
                if line.starts_with('d') {
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    // mode uid/gid <dir_size> date time path...
                    format!("{} {} <DIR> {}", parts[0], parts[1], parts[3..].join(" "))
                } else {
                    line.to_owned()
                }
            })
            .collect()
    };

    let stock_lln = run_lln(&stock_p);
    let rep_lln = run_lln(&rep_p);
    assert_eq!(stock_lln.len(), STOCK_V121_INITFS_INODE_COUNT as usize);
    assert_eq!(
        stock_lln, rep_lln,
        "unsquashfs -lln mismatch between stock and lossless-repacked INITFS"
    );

    // Check `unsquashfs -s` on both repacked and overlay images.
    for (label, p, exp_inodes) in [
        ("lossless", &rep_p, expected_stock.counts.total),
        ("overlay", &ov_p, expected_overlay.counts.total),
    ] {
        let out = Command::new(unsquashfs)
            .arg("-s")
            .arg(p)
            .output()
            .expect("run unsquashfs -s");
        assert!(out.status.success(), "unsquashfs -s failed ({label})");
        let s = String::from_utf8_lossy(&out.stdout);
        assert!(s.contains("Compression lz4"), "{label}: {s}");
        assert!(s.contains("Block size 131072"), "{label}: {s}");
        assert!(
            s.contains(&format!("Number of inodes {exp_inodes}")),
            "{label}: {s}"
        );
        assert!(s.contains("Number of xattr ids 0"), "{label}: {s}");
        assert!(
            s.contains("Filesystem is exportable via NFS"),
            "{label}: {s}"
        );
    }

    // Compare full `unsquashfs -pf -` pseudo-file dumps (includes inline file
    // contents, mtimes, modes, uid/gid, symlinks, and all 37 blk/chr devnodes).
    let run_pf_sha = |img: &Path| -> (usize, String) {
        let out = Command::new(unsquashfs)
            .args(["-pf", "-"])
            .arg(img)
            .output()
            .expect("run unsquashfs -pf -");
        assert!(
            out.status.success(),
            "unsquashfs -pf failed on {}: {}",
            img.display(),
            String::from_utf8_lossy(&out.stderr)
        );
        (out.stdout.len(), sha256_hex(&out.stdout))
    };
    let (stock_pf_len, stock_pf_sha) = run_pf_sha(&stock_p);
    let (rep_pf_len, rep_pf_sha) = run_pf_sha(&rep_p);
    assert_eq!(
        (stock_pf_len, &stock_pf_sha),
        (rep_pf_len, &rep_pf_sha),
        "unsquashfs -pf pseudo-file mismatch between stock and lossless-repacked INITFS"
    );
    eprintln!("[unsquashfs -pf] IDENTICAL: {rep_pf_len} B sha256={rep_pf_sha}");

    // Extract all regular files, dirs, and symlinks with `-strict-errors`,
    // excluding only the 37 root-only mknod blk/chr device nodes (already
    // verified via `-lln` and `-pf` above), and compare every file SHA-256 and
    // symlink target against `unsquashfs` output (including stock itself).
    let dev_exclude = work.join("devnodes.exclude");
    let mut dev_lines = String::new();
    let mut dev_count = 0usize;
    for entry in expected_stock.manifest() {
        if entry.kind == "blk" || entry.kind == "chr" {
            dev_lines.push_str(&entry.path);
            dev_lines.push('\n');
            dev_count += 1;
        }
    }
    assert_eq!(dev_count, 37);
    fs::write(&dev_exclude, &dev_lines).unwrap();

    let extract_and_check = |label: &str, p: &Path, tree: &SquashfsTree| {
        let dest = work.join(format!("ext_{label}"));
        let out = Command::new(unsquashfs)
            .args([
                "-no-progress",
                "-no-xattrs",
                "-strict-errors",
                "-p",
                "4",
                "-exclude-file",
            ])
            .arg(&dev_exclude)
            .arg("-d")
            .arg(&dest)
            .arg(p)
            .output()
            .expect("run unsquashfs extract");
        assert!(
            out.status.success(),
            "unsquashfs extract failed ({label}): {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let mut checked_files = 0usize;
        let mut checked_syms = 0usize;
        let mut checked_dirs = 0usize;
        for entry in tree.manifest() {
            let full = if entry.path.is_empty() {
                dest.clone()
            } else {
                dest.join(&entry.path)
            };
            match entry.kind.as_str() {
                "file" => {
                    let bytes = fs::read(&full)
                        .unwrap_or_else(|e| panic!("{label}: read {}: {e}", entry.path));
                    assert_eq!(bytes.len(), entry.size, "{label}: {}", entry.path);
                    assert_eq!(
                        Some(sha256_hex(&bytes)),
                        entry.sha256,
                        "{label}: sha256 {}",
                        entry.path
                    );
                    checked_files += 1;
                }
                "symlink" => {
                    let tgt = fs::read_link(&full)
                        .unwrap_or_else(|e| panic!("{label}: read_link {}: {e}", entry.path));
                    assert_eq!(
                        Some(tgt.to_string_lossy().into_owned()),
                        entry.symlink_target,
                        "{label}: symlink {}",
                        entry.path
                    );
                    checked_syms += 1;
                }
                "dir" => {
                    assert!(full.is_dir(), "{label}: missing dir {}", entry.path);
                    checked_dirs += 1;
                }
                _ => {}
            }
        }
        assert_eq!(checked_files, tree.counts.regular_files as usize);
        assert_eq!(checked_syms, tree.counts.symlinks as usize);
        assert_eq!(checked_dirs, tree.counts.directories as usize);
        eprintln!(
            "[unsquashfs {label}] OK: dirs={checked_dirs} files={checked_files} symlinks={checked_syms} total_inodes={}",
            tree.counts.total
        );
    };

    extract_and_check("stock", &stock_p, expected_stock);
    extract_and_check("lossless", &rep_p, expected_stock);
    extract_and_check("overlay", &ov_p, expected_overlay);

    let ov_lln = run_lln(&ov_p);
    assert_eq!(ov_lln.len(), expected_overlay.counts.total as usize);
    let dev_only = |lines: &[String]| -> Vec<String> {
        lines
            .iter()
            .filter(|l| l.starts_with('b') || l.starts_with('c'))
            .cloned()
            .collect()
    };
    let stock_devs = dev_only(&stock_lln);
    assert_eq!(stock_devs.len(), 37);
    assert_eq!(stock_devs, dev_only(&rep_lln));
    assert_eq!(stock_devs, dev_only(&ov_lln));
}

#[test]
fn real_gr4_v121_lossless_repack_ro_ext_initfs_and_negative_audits() {
    let Some(fw_path) = env_path("GR4_TEST_FWDC248B") else {
        eprintln!("SKIP: GR4_TEST_FWDC248B unset; skipping real GR IV v1.21 verification");
        return;
    };
    let stock_packed =
        fs::read(&fw_path).unwrap_or_else(|e| panic!("failed to read {}: {e}", fw_path.display()));

    // 1. Verify pinned stock v1.21 (G1).
    let t0 = Instant::now();
    let stock = verify_stock_v121(&stock_packed).expect("verify stock GR IV v1.21");
    eprintln!(
        "[stock] verified in {:?}: blocks={} (comp={} raw={}) ext0={} max_comp_in={} max_comp_out={}",
        t0.elapsed(),
        stock.relc_stats.total_blocks,
        stock.relc_stats.comp_blocks,
        stock.relc_stats.raw_blocks,
        stock.relc_stats.ext_zero_count,
        stock.relc_stats.max_comp_in_len,
        stock.relc_stats.max_comp_out_len,
    );
    assert_eq!(stock.relc_stats.total_blocks, 2834);
    assert_eq!(stock.relc_stats.ext_zero_count, 0);

    // 2. Tampered v1.21 (1-bit flip) and real cross-target firmware rejected.
    let mut tampered = stock_packed.clone();
    tampered[0x1000] ^= 1;
    assert!(matches!(
        verify_stock_v121(&tampered),
        Err(Gr4CfwError::Sha256Mismatch { .. })
    ));
    drop(tampered);

    for var in ["GR4_TEST_GR3_FW", "GR4_TEST_GR3X_FW", "GR4_TEST_FUJI_FW"] {
        if let Some(p) = env_path(var) {
            let bytes = fs::read(&p).unwrap_or_else(|e| panic!("read {var}: {e}"));
            let err = verify_stock_v121(&bytes).expect_err("foreign FW must fail closed");
            assert!(
                matches!(err, Gr4CfwError::UnsupportedTarget(_)),
                "{var}: unexpected {err:?}"
            );
            eprintln!("[reject {var}] OK: {err}");
        }
    }

    // 3. Full lossless repack_and_verify_v121(stock, empty) + determinism + timing.
    let t_enc = Instant::now();
    let (raw_stream, enc_stats) = encode_relc_lzss(&stock.unpacked).expect("encode stock");
    let enc_dt = t_enc.elapsed();
    assert_eq!(enc_stats.ext_zero_count, 0);
    drop(raw_stream);

    let t_full = Instant::now();
    let rep1 = repack_and_verify_v121(&stock_packed, &PatchSet::empty()).expect("lossless repack");
    let full_dt = t_full.elapsed();
    let rep2 =
        repack_and_verify_from_verified(&stock, &PatchSet::empty()).expect("lossless repack 2");
    assert_eq!(
        rep1.packed, rep2.packed,
        "repack must be byte-deterministic"
    );
    assert_eq!(rep1.audit, rep2.audit);
    assert!(rep1.audit.all_passed);
    assert!(!rep1.audit.flash_stage_enabled);
    assert_eq!(rep1.audit.invariants.len(), 6);
    assert_eq!(rep1.audit.partitions.len(), 13);
    assert!(rep1.audit.partitions.iter().all(|p| p.diff_bytes == 0));
    assert_eq!(rep1.audit.relc_stats.ext_zero_count, 0);
    assert!(rep1.audit.comp_len < rep1.audit.uncomp_len);
    assert!(rep1.audit.packed_len <= MAX_PACKED_LEN);
    assert_eq!(rep1.audit.inner_tail_checksum, STOCK_V121_TAIL_CHECKSUM);
    assert_eq!(
        rep1.audit.repacked_unpacked_sha256,
        STOCK_V121_UNPACKED_SHA256
    );
    assert_eq!(sum_u32_le(&rep1.packed).unwrap(), 0);
    let (_, _, unpacked_back, _) = unpack_container(&rep1.packed).expect("unpack repacked");
    assert_eq!(unpacked_back, stock.unpacked, "0 diff bytes required");
    drop(unpacked_back);
    eprintln!(
        "[repack lossless] enc={enc_dt:?} full={full_dt:?} packed={} B (delta={:+}) comp_len={} pad={} file_ck=0x{:08x} sha256={} ext0={} blocks={} (comp={} raw={}) max_comp_in={} image1_free={} B",
        rep1.audit.packed_len,
        rep1.audit.packed_len as isize - STOCK_V121_PACKED_LEN as isize,
        rep1.audit.comp_len,
        rep1.audit.pad_len,
        rep1.audit.outer_file_checksum,
        rep1.audit.repacked_sha256,
        rep1.audit.relc_stats.ext_zero_count,
        rep1.audit.relc_stats.total_blocks,
        rep1.audit.relc_stats.comp_blocks,
        rep1.audit.relc_stats.raw_blocks,
        rep1.audit.relc_stats.max_comp_in_len,
        rep1.audit.image1_free_bytes,
    );

    // 4. Lossless INITFS 898/898 SquashFS 4.0 LZ4 round-trip + overlay round-trip.
    assert!(stock.partition_payload(PartitionKind::FdrvPara).is_none());
    let stock_initfs = stock
        .partition_payload(PartitionKind::InitFs)
        .expect("INITFS present");
    let stock_tree = parse_squashfs_lz4(stock_initfs).expect("parse stock INITFS");
    assert_eq!(stock_tree.counts.total, 898);
    assert_eq!(stock_tree.counts.directories, 152);
    assert_eq!(stock_tree.counts.regular_files, 507);
    assert_eq!(stock_tree.counts.symlinks, 202);
    assert_eq!(stock_tree.counts.block_devices, 19);
    assert_eq!(stock_tree.counts.char_devices, 18);

    let t_sq = Instant::now();
    let (initfs_rep, sq_report) =
        repack_initfs_with_overlays(stock_initfs, &[]).expect("lossless INITFS repack");
    let sq_dt = t_sq.elapsed();
    let (initfs_rep2, _) =
        repack_initfs_with_overlays(stock_initfs, &[]).expect("lossless INITFS repack 2");
    assert_eq!(
        initfs_rep, initfs_rep2,
        "INITFS repack must be deterministic"
    );
    assert_eq!(sq_report.counts, stock_tree.counts);
    assert_eq!(sq_report.flags, SQUASHFS_STOCK_FLAGS);
    assert_eq!(sq_report.block_size, SQUASHFS_BLOCK_SIZE);
    assert!(sq_report.padded_len <= INITFS_SLRAM0_MAX_LEN);
    let rep_tree = parse_squashfs_lz4(&initfs_rep).expect("re-parse INITFS");
    assert_eq!(stock_tree.manifest(), rep_tree.manifest());
    eprintln!(
        "[initfs lossless] dt={sq_dt:?} len={} B (delta={:+}) bytes_used={} frags={} dedup={} slram0_free={} B sha256={}",
        sq_report.padded_len,
        sq_report.padded_len as isize - stock_initfs.len() as isize,
        sq_report.bytes_used,
        sq_report.fragment_count,
        sq_report.deduplicated_files,
        sq_report.slram0_free_bytes,
        sq_report.padded_sha256,
    );

    // 5. Combined CAVE_A + CAVE_B + RO_EXT (up to 0x5446_2000) + RTOS hunk + INITFS overlay
    //    (replace etc/rc.local + add new regular file under created dir + ~2 MiB payload).
    let stock_rtos = stock
        .partition_payload(PartitionKind::Rtos)
        .expect("RTOS present");
    let hook_va = 0x5363_f6ec;
    let hook_off = (hook_va - RTOS_LOAD_VA) as usize;
    let orig_word = stock_rtos[hook_off..hook_off + 4].to_vec();
    let arm_nop = vec![0x00, 0xf0, 0x20, 0xe3]; // ARMv7 NOP (clean-room synthetic probe)

    let SquashfsNodeKind::RegularFile(orig_rc) =
        &stock_tree.get("etc/rc.local").expect("etc/rc.local").kind
    else {
        panic!("etc/rc.local is not a regular file");
    };
    let mut new_rc = orig_rc.clone();
    new_rc.extend_from_slice(b"\n# gr4-cfw-gated-canary\n");

    // Pre-image mismatch must fail closed.
    let mut wrong_orig = orig_word.clone();
    wrong_orig[0] ^= 0xff;
    assert!(matches!(
        repack_and_verify_from_verified(
            &stock,
            &PatchSet {
                label: "bad-preimage".to_owned(),
                rtos_hunks: vec![RtosHunk {
                    name: "probe".to_owned(),
                    pillar: PatchPillar::Autofocus,
                    va: hook_va,
                    expected_stock: wrong_orig,
                    replacement: arm_nop.clone(),
                }],
                ..PatchSet::default()
            }
        ),
        Err(Gr4CfwError::PreImageMismatch { .. })
    ));

    let mut synthetic_payload = xorshift_bytes(0x5a5a_1234_9876_fedc, 2 * 1024 * 1024 + 5000);
    synthetic_payload.extend_from_slice(&vec![0x11u8; 512 * 1024]);
    let overlays = vec![
        InitfsOverlay::ReplaceFile {
            path: "etc/rc.local".to_owned(),
            content: new_rc,
            mode: None,
        },
        InitfsOverlay::AddFile {
            path: "opt/gr4/canary.txt".to_owned(),
            content: b"schema=gr4-cfw-canary/v1\n".to_vec(),
            mode: 0o644,
            create_parent_dirs: true,
        },
        InitfsOverlay::AddFile {
            path: "opt/gr4/payload.blob".to_owned(),
            content: synthetic_payload,
            mode: 0o644,
            create_parent_dirs: false,
        },
    ];
    let (initfs_ov, ov_report) =
        repack_initfs_with_overlays(stock_initfs, &overlays).expect("overlay INITFS repack");
    let ov_tree = parse_squashfs_lz4(&initfs_ov).expect("parse overlay INITFS");
    assert_eq!(ov_report.counts.total, 902); // 898 + opt + opt/gr4 + canary.txt + payload.blob

    if let Some(dump_dir) = env_path("GR4_TEST_DUMP_DIR") {
        fs::create_dir_all(&dump_dir).unwrap();
        fs::write(dump_dir.join("initfs_lossless.sqsh"), &initfs_rep).unwrap();
        fs::write(dump_dir.join("initfs_overlay.sqsh"), &initfs_ov).unwrap();
    }
    if let Some(unsq) = env_path("GR4_TEST_UNSQUASHFS") {
        verify_with_unsquashfs(
            &unsq,
            stock_initfs,
            &initfs_rep,
            &initfs_ov,
            &stock_tree,
            &ov_tree,
        );
    }

    let combined_ps = PatchSet {
        label: "synthetic-ro-ext-and-initfs".to_owned(),
        rtos_hunks: vec![RtosHunk {
            name: "probe_hook".to_owned(),
            pillar: PatchPillar::Autofocus,
            va: hook_va,
            expected_stock: orig_word,
            replacement: arm_nop.clone(),
        }],
        rtos_caves: vec![
            RtosCaveBlob {
                name: "cave_b_nop".to_owned(),
                va: RTOS_CAVE_B_START_VA,
                bytes: arm_nop.clone(),
            },
            RtosCaveBlob {
                name: "cave_a_nop".to_owned(),
                va: RTOS_CAVE_A_START_VA,
                bytes: arm_nop.clone(),
            },
            RtosCaveBlob {
                name: "ro_ext_hdr".to_owned(),
                va: RTOS_RO_EXT_START_VA,
                bytes: arm_nop.clone(),
            },
            RtosCaveBlob {
                name: "ro_ext_ui".to_owned(),
                va: 0x5441_6000,
                bytes: arm_nop.clone(),
            },
            RtosCaveBlob {
                name: "ro_ext_tail".to_owned(),
                va: RTOS_RO_EXT_BUDGET_END_VA - 4,
                bytes: arm_nop,
            },
        ],
        initfs_overlays: overlays,
    };
    let combined =
        repack_and_verify_from_verified(&stock, &combined_ps).expect("combined RO_EXT + INITFS");
    assert!(combined.audit.all_passed);
    assert_eq!(combined.audit.rtos_len, 0x0146_2000);
    assert_eq!(
        combined.audit.rtos_growth_bytes,
        0x0146_2000 - RTOS_STOCK_LEN
    );
    assert_eq!(combined.audit.rtos_sectors, 0x0146_2000 / 512);
    assert_eq!(combined.audit.rtos_l1_mmu_sections_verified, 21);
    assert_eq!(combined.audit.initfs_inode_count, 902);
    assert_eq!(combined.audit.dsp_walk.post_res_steps.len(), 2);
    assert!(combined
        .audit
        .partitions
        .iter()
        .filter(|p| p.fenced)
        .all(|p| p.diff_bytes == 0));
    eprintln!(
        "[repack combined] rtos=0x{:x} (+{} B) initfs={} B unpacked={} B packed={} B post_res={} res_off=0x{:08x} sha256={}",
        combined.audit.rtos_len,
        combined.audit.rtos_growth_bytes,
        combined.audit.initfs_len,
        combined.audit.uncomp_len,
        combined.audit.packed_len,
        combined.audit.dsp_walk.post_res_steps.len(),
        combined.audit.dsp_walk.res_header_offset,
        combined.audit.repacked_sha256,
    );

    // 6. Negative post-build auditor checks (tampered fenced partition, bumped version,
    //    outer skip sentinel, unauthorized RTOS byte, tampered RES).
    // 6a. Outer checksum skip sentinel 0xffffffff.
    let mut bad_ck = rep1.packed.clone();
    let n = bad_ck.len();
    bad_ck[n - 4..].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
    assert!(matches!(
        audit_repacked_against_verified(&stock, &bad_ck, &PatchSet::empty()),
        Err(Gr4CfwError::ChecksumSkipSentinel { .. })
    ));

    // 6b. Bumped version in outer header (with valid recomputed outer checksum).
    let mut bumped = rep1.packed.clone();
    bumped[0x3b] = 13;
    bumped[0x53] = 13;
    let new_ck = compute_outer_file_checksum(&bumped[..n - 4]).unwrap();
    bumped[n - 4..].copy_from_slice(&new_ck.to_le_bytes());
    assert!(matches!(
        audit_repacked_against_verified(&stock, &bumped, &PatchSet::empty()),
        Err(Gr4CfwError::VersionMismatch(_))
    ));

    // 6c. Tampered BOOT (fenced) partition with valid inner & outer checksums.
    let mut bad_unp = stock.unpacked.clone();
    let boot_off = STOCK_V121_PARTITIONS[4].stock_header_offset + PARTITION_HEADER_LEN;
    bad_unp[boot_off] ^= 1;
    let ulen = bad_unp.len();
    let tail = compute_inner_tail_checksum(&bad_unp[..ulen - 4]).unwrap();
    bad_unp[ulen - 4..].copy_from_slice(&tail.to_le_bytes());
    let (cs, _) = encode_relc_lzss(&bad_unp).unwrap();
    let (bad_boot_packed, _) =
        pack_container_from_stream(&stock.header, &stock.variants, &cs, bad_unp.len()).unwrap();
    assert!(matches!(
        audit_repacked_against_verified(&stock, &bad_boot_packed, &PatchSet::empty()),
        Err(Gr4CfwError::FencedPartitionViolation {
            partition: PartitionKind::Boot,
            ..
        })
    ));

    // 6d. Tampered RTOS byte in recovery cone (0x53183a70) with valid checksums.
    let mut bad_rtos = stock_rtos.to_vec();
    bad_rtos[(RTOS_SHARED_UI_INIT_VA - RTOS_LOAD_VA) as usize] ^= 1;
    let (bad_rtos_unp, _) = assemble_unpacked_v121(&stock, &bad_rtos, stock_initfs).unwrap();
    let (cs, _) = encode_relc_lzss(&bad_rtos_unp).unwrap();
    let (bad_rtos_packed, _) =
        pack_container_from_stream(&stock.header, &stock.variants, &cs, bad_rtos_unp.len())
            .unwrap();
    assert!(matches!(
        audit_repacked_against_verified(&stock, &bad_rtos_packed, &PatchSet::empty()),
        Err(Gr4CfwError::ForbiddenVaOverlap {
            fence: "shared_ui_init_boot_mode_6",
            ..
        })
    ));

    // 6e. Auditing combined image against empty PatchSet fails closed.
    assert!(audit_repacked_against_verified(&stock, &combined.packed, &PatchSet::empty()).is_err());

    // 6f. Tampered RES (fenced, last) partition with valid inner & outer checksums.
    let mut bad_res_unp = stock.unpacked.clone();
    let res_data_off = STOCK_V121_PARTITIONS[12].stock_header_offset + PARTITION_HEADER_LEN + 64;
    bad_res_unp[res_data_off] ^= 1;
    let res_tail = compute_inner_tail_checksum(&bad_res_unp[..ulen - 4]).unwrap();
    bad_res_unp[ulen - 4..].copy_from_slice(&res_tail.to_le_bytes());
    let (cs, _) = encode_relc_lzss(&bad_res_unp).unwrap();
    let (bad_res_packed, _) =
        pack_container_from_stream(&stock.header, &stock.variants, &cs, bad_res_unp.len()).unwrap();
    assert!(matches!(
        audit_repacked_against_verified(&stock, &bad_res_packed, &PatchSet::empty()),
        Err(Gr4CfwError::FencedPartitionViolation {
            partition: PartitionKind::Res,
            ..
        })
    ));

    // 6g. L1 MMU descriptor corruption, unaligned RTOS, 32 MiB ceiling, and dirty CAVE_A.
    let mut mmu_rtos = stock_rtos.to_vec();
    mmu_rtos.resize(RTOS_MAX_LEN, 0);
    assert_eq!(verify_rtos_l1_mmu_ro_exec(&mmu_rtos).unwrap(), 32);
    mmu_rtos.extend_from_slice(&[0; 512]);
    assert!(matches!(
        verify_rtos_l1_mmu_ro_exec(&mmu_rtos),
        Err(Gr4CfwError::LimitExceeded { .. })
    ));
    mmu_rtos.truncate(RTOS_STOCK_LEN + 4);
    assert!(matches!(
        verify_rtos_l1_mmu_ro_exec(&mmu_rtos),
        Err(Gr4CfwError::UnalignedLength { .. })
    ));
    mmu_rtos.truncate(RTOS_STOCK_LEN);
    mmu_rtos[RTOS_L1_MMU_TABLE_OFF + 0x544 * 4..RTOS_L1_MMU_TABLE_OFF + 0x544 * 4 + 4]
        .copy_from_slice(&0x5441_4c26u32.to_le_bytes()); // AP=3 RW instead of AP=6 RO
    assert!(matches!(
        verify_rtos_l1_mmu_ro_exec(&mmu_rtos),
        Err(Gr4CfwError::MmuInvalid(_))
    ));
    mmu_rtos[(RTOS_CAVE_A_START_VA - RTOS_LOAD_VA) as usize + 2] = 0x7f;
    assert!(matches!(
        apply_rtos_patches(
            &mmu_rtos,
            &PatchSet {
                rtos_caves: vec![RtosCaveBlob {
                    name: "dirty".to_owned(),
                    va: RTOS_CAVE_A_START_VA,
                    bytes: vec![1; 4],
                }],
                ..PatchSet::default()
            }
        ),
        Err(Gr4CfwError::NonZeroCaveByte { byte: 0x7f, .. })
    ));

    // 6h. Verify JSON serialization of SafetyAuditReport.
    let json = serde_json::to_string(&combined.audit).expect("serialize audit");
    let roundtrip: SafetyAuditReport = serde_json::from_str(&json).expect("deserialize audit");
    assert_eq!(roundtrip, combined.audit);
}
