//! Read-only integration tests against unpacked stock Ricoh GR firmware binaries.
//! Gracefully skips when `GR_FW_DIR` is unset or empty; fails loudly if `GR_FW_DIR` is set to
//! a missing or corrupt directory.

use gr_fw::{CameraModel, FirmwareImage, PartitionKind, PatchSpec, SafetyViolation};
use std::path::PathBuf;

fn fw_dir() -> Option<PathBuf> {
    match std::env::var("GR_FW_DIR") {
        Ok(v) if !v.trim().is_empty() => Some(PathBuf::from(v)),
        _ => {
            eprintln!("SKIP: GR_FW_DIR unset; skipping real-binary gr-fw verification");
            None
        }
    }
}

#[test]
fn verify_stock_images_partitions_and_af_tables() {
    let Some(dir) = fw_dir() else {
        return;
    };

    let gr3 = FirmwareImage::open_from_dir(&dir, CameraModel::Kb588).expect("open GR III v2.21");
    let gr3x = FirmwareImage::open_from_dir(&dir, CameraModel::Kb609).expect("open GR IIIx v1.71");
    let gr4 = FirmwareImage::open_from_dir(&dir, CameraModel::Kb636).expect("open GR IV v1.21");

    // BOOTPARA and DRAMPARA are byte-identical across all three SC2000A bodies.
    for kind in [PartitionKind::BootPara, PartitionKind::DramPara] {
        let h3 = gr3.partition_sha256(kind).unwrap();
        assert_eq!(h3, gr3x.partition_sha256(kind).unwrap(), "{kind} GR3/GR3x");
        assert_eq!(h3, gr4.partition_sha256(kind).unwrap(), "{kind} GR3/GR4");
    }

    // GR III and GR IIIx share byte-identical Core 3 LINUX and INITFS.
    for kind in [
        PartitionKind::Linux,
        PartitionKind::InitFs,
        PartitionKind::ShellCmd,
    ] {
        assert_eq!(
            gr3.partition_sha256(kind).unwrap(),
            gr3x.partition_sha256(kind).unwrap(),
            "{kind} GR3/GR3x"
        );
    }

    // GR III/IIIx include FDRVPARA; GR IV omits it.
    assert!(gr3.partitions().get(PartitionKind::FdrvPara).is_some());
    assert!(gr3x.partitions().get(PartitionKind::FdrvPara).is_some());
    assert!(gr4.partitions().get(PartitionKind::FdrvPara).is_none());

    // Safety fence holds against every real partition offset on all three images.
    for img in [&gr3, &gr3x, &gr4] {
        for kind in PartitionKind::FORBIDDEN {
            if let Some(entry) = img.partitions().get(kind) {
                assert_eq!(
                    PatchSpec::for_file_offset(img.partitions(), entry.payload_offset, vec![0]),
                    Err(SafetyViolation::ForbiddenPartition(kind))
                );
            }
        }
    }

    // Verify GR III and GR IIIx extracted AF tables match clean-room specs.
    let t3 = gr3.extract_af_tables().expect("extract GR3 AF");
    let t3x = gr3x.extract_af_tables().expect("extract GR3x AF");
    let s3 = CameraModel::Kb588.spec();
    let s3x = CameraModel::Kb609.spec();
    let s4 = CameraModel::Kb636.spec();

    assert_eq!(t3.caf, s3.caf);
    assert_eq!(t3x.caf, s3x.caf);
    assert_eq!(t3.snap_presets_cm, s3.snap_presets_cm);
    assert_eq!(t3x.snap_presets_cm, s3x.snap_presets_cm);
    assert_eq!(t3.zaf.x0_norm, s3.pdaf.x0_norm);
    assert_eq!(t3.zaf.x1_norm, s3.pdaf.x1_norm);
    assert_eq!(t3.zaf.pairs_per_row, s3.pdaf.pairs_per_row);
    assert_eq!(t3.zaf.y_rows_norm.len(), 11);
    assert_eq!(t3.zaf.y_rows_norm[0], s3.pdaf.y0_norm);
    assert_eq!(t3.zaf.y_rows_norm[10], s3.pdaf.y_last_norm);
    assert_eq!(t3.lens.ramp, Some(s3.lens.ramp));
    assert_eq!(t3x.lens.ramp, Some(s3x.lens.ramp));
    assert_eq!(t3.lens.sensitivity_a, s3.lens.sensitivity_a);
    assert_eq!(t3.lens.sensitivity_b, s3.lens.sensitivity_b);
    assert_eq!(t3x.lens.sensitivity_a, s3x.lens.sensitivity_a);
    assert_eq!(t3x.lens.sensitivity_b, s3x.lens.sensitivity_b);

    // Verify GR IV 4-column Rosetta Stone (including swapped KB609/KB588 LensFocusControl cols).
    let ros = gr4.extract_gr4_rosetta().expect("extract GR4 Rosetta");
    assert_eq!(ros.kb636.caf, s4.caf);
    assert_eq!(ros.kb609.caf, t3.caf); // GR III v2.21 / IIIx v1.71 live table == GR IV col 1.
    assert_eq!(ros.kb588.caf.confirm_steps, [23, 23, 15, 10, 13, 13]);
    assert_eq!(ros.kb636.snap_presets_cm, s4.snap_presets_cm);
    assert_eq!(ros.kb636.sw_focus_limiter_bounds, Some((450, 2500)));

    for (ext, spec) in [(&ros.kb588, s3), (&ros.kb609, s3x), (&ros.kb636, s4)] {
        assert_eq!(ext.zaf.active_width_px, Some(spec.optics.active_width_px));
        assert_eq!(ext.zaf.x0_norm, spec.pdaf.x0_norm);
        assert_eq!(ext.zaf.x1_norm, spec.pdaf.x1_norm);
        assert_eq!(ext.zaf.pairs_per_row, spec.pdaf.pairs_per_row);
        assert_eq!(ext.zaf.logical_cols, Some(spec.pdaf.logical_cols));
        assert_eq!(ext.zaf.y_rows_norm.len(), spec.pdaf.rows as usize);
        assert_eq!(ext.zaf.y_rows_norm[0], spec.pdaf.y0_norm);
        assert_eq!(*ext.zaf.y_rows_norm.last().unwrap(), spec.pdaf.y_last_norm);
        assert_eq!(ext.zaf.shading_mode, Some(spec.pdaf.shading_mode));
        assert_eq!(ext.zaf.corr_gates, Some((480, 600, 69)));
        assert_eq!(
            ext.zaf.defocus_poly_normal,
            Some(spec.pdaf.defocus_poly_normal)
        );
        assert_eq!(
            ext.zaf.defocus_poly_macro,
            Some(spec.pdaf.defocus_poly_macro)
        );
        assert_eq!(ext.zaf.av_max_disparity.len(), 97);
        assert_eq!(ext.zaf.av_max_disparity, t3.zaf.av_max_disparity);
        assert_eq!(ext.iso_gain_q13, t3.iso_gain_q13);

        assert_eq!(ext.lens.max_slew_pps, spec.lens.max_slew_pps);
        assert_eq!(ext.lens.scan_max_pps, spec.lens.scan_max_pps);
        assert_eq!(ext.lens.soft_min_pulse, Some(spec.lens.soft_min_pulse));
        assert_eq!(ext.lens.soft_max_pulse, Some(spec.lens.soft_max_pulse));
        assert_eq!(ext.lens.hard_min_pulse, Some(spec.lens.hard_min_pulse));
        assert_eq!(ext.lens.hard_max_pulse, Some(spec.lens.hard_max_pulse));
        assert_eq!(ext.lens.hp_pulse, Some(spec.lens.hp_pulse));
        assert_eq!(ext.lens.backlash_pulses, Some(spec.lens.backlash_pulses));
        assert_eq!(ext.lens.settle_pulses, Some(spec.lens.settle_pulses));
        assert_eq!(
            ext.lens.barrel_stroke_pulses,
            Some(spec.lens.barrel_stroke_pulses)
        );
        assert_eq!(ext.lens.wobble_pulses, Some(spec.lens.wobble_pulses));
        assert_eq!(ext.lens.sensitivity_a, spec.lens.sensitivity_a);
        assert_eq!(ext.lens.sensitivity_b, spec.lens.sensitivity_b);
    }

    assert_eq!(t3.zaf.av_max_disparity[0], 40);
    assert_eq!(t3.zaf.av_max_disparity[1], 39);
    assert_eq!(t3.zaf.av_max_disparity[2], 28);
    assert_eq!(t3.zaf.av_max_disparity[96], 4);
    assert_eq!(t3.iso_gain_q13[0], 8192);
    assert_eq!(t3.iso_gain_q13[8], 2_097_152);
    assert!(gr3.extract_gr4_rosetta().is_err());

    eprintln!(
        "VERIFIED: GR3 ({}), GR3x ({}), GR4 ({}) partitions + SHA-256 + sum32 + AF/CAF/ZAF/Lens tables",
        &gr3.sha256()[..12],
        &gr3x.sha256()[..12],
        &gr4.sha256()[..12],
    );
}
