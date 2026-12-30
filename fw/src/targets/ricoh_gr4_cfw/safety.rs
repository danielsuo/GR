//! Non-bypassable `I1`–`I6` post-build firmware safety auditor, `G1`–`G8`
//! pre-flight gate evaluator, `PARTPARA` & L1-MMU verifiers, and literal
//! `DspFwUpdate::Update` post-`RES` 2-step walk simulator for Ricoh GR IV
//! `v1.21` (`fwdc248b.bin`).

use super::constants::{
    CFW_FLASH_STAGE_ENABLED, CFW_KILLSW_LMA_END_VA, CFW_KILLSW_LMA_START_VA,
    CHECKSUM_SKIP_SENTINEL_ONES, CHECKSUM_SKIP_SENTINEL_ZERO, CPU_CHECKSUM_OFF, CPU_LEN,
    CPU_MARKER_OFF_0, CPU_MARKER_OFF_1, CPU_MODEL_ID_OFF, CPU_STOCK_CHECKSUM_BE,
    EMMC_PART_TABLE_LEN, EMMC_SECTOR_BYTES, FORBIDDEN_RTOS_VA_RANGES, GR4_BUILD_REVISION,
    GR4_MODEL_ID, GR4_MODEL_PAIR, GR4_MONOCHROME_DSP_VERSION_WORD, GR4_VARIANT_COUNT,
    GR4_VARIANT_TABLE_LEN, GR4_VERSION_TUPLE, GR4_VERSION_WORD, ICONBIN_PADDED_COPY_LEN,
    IMAGE1_POOL_LEN, INITFS_ALIGN_BYTES, INITFS_SLRAM0_MAX_LEN, PARTPARA_BASE_SECTOR,
    PARTPARA_ENTRY_COUNT, PARTPARA_ENTRY_LEN, PARTPARA_INITFS_INDEX, PARTPARA_LEN,
    PARTPARA_RTOS_INDEX, POST_RES_EXPECTED_STEPS, POST_RES_STEP0_LEN, POST_RES_STEP0_TYP,
    POST_RES_STEP1_LEN, POST_RES_STEP1_REM, POST_RES_STEP1_TYP, RES_ENTRY_COUNT,
    RTOS_DRIVE_FORMAT_COLS, RTOS_DRIVE_FORMAT_FW_TYPE2_COL, RTOS_DRIVE_FORMAT_ROWS,
    RTOS_DRIVE_FORMAT_TABLE_VA, RTOS_EMBEDDED_HEADER_OFF, RTOS_EMBEDDED_META_END_OFF,
    RTOS_L1_MMU_DATA_SECTION_DESC, RTOS_L1_MMU_RO_EXEC_ATTRS, RTOS_L1_MMU_TABLE_OFF, RTOS_MAX_LEN,
    RTOS_STOCK_END_VA, RTOS_STOCK_LEN, RTOS_VERSION_GETTER_VA, SQUASHFS_STOCK_FLAGS, SRIC_LEN,
    SRIC_MODEL_PAIR_OFF, SRIC_STOCK_CHECKSUM_LE, STOCK_V121_FILE_CHECKSUM,
    STOCK_V121_INITFS_BYTES_USED, STOCK_V121_INITFS_BYTES_USED_SHA256,
    STOCK_V121_INITFS_INODE_COUNT, STOCK_V121_PACKED_LEN, STOCK_V121_PACKED_SHA256,
    STOCK_V121_PARTITIONS, STOCK_V121_TAIL_CHECKSUM, STOCK_V121_UNPACKED_LEN,
    STOCK_V121_UNPACKED_SHA256,
};
use super::error::{Gr4CfwError, Result};
use super::killswitch::check_initial_flash_sd_clean;
use super::patchset::{apply_rtos_patches, PatchSet};
use super::repack::{verify_relc_stream_envelope, RelcStreamStats};
use super::squashfs::{
    apply_initfs_overlays, parse_squashfs_lz4, parse_squashfs_superblock, SquashfsNode,
    SquashfsNodeKind, SquashfsTree,
};
use crate::targets::ricoh_gr::{
    parse_container_footer, parse_container_header, parse_partitions, sha256_hex, sum_u32_le,
    unpack_container, verify_unpacked_checksum, PartitionKind, SdRootEntry, CONTAINER_FOOTER_LEN,
    CONTAINER_FW_TYPE, CONTAINER_HEADER_LEN, CONTAINER_MARKER, FLASH_INSTALL_ENABLED,
    MAX_PACKED_LEN, MAX_RICOH_UNPACKED_LEN, MIN_INSTALL_BATTERY_PERCENT, MIN_SD_FREE_BYTES,
    MODEL_ID_GR4_HDF, MODEL_ID_GR4_MONOCHROME, PARTITION_HEADER_LEN, RTOS_LOAD_VA,
    VARIANT_ENTRY_LEN,
};
use gr_fw_hooks::targets::ricoh_gr4_cfw_wifi::GR4_WIFI_FENCED_FIRMWARE_FILES;
use serde::{Deserialize, Serialize};

fn rd_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn rd_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn rd_u32_be(buf: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

/// Computes the modular 32-bit big-endian word sum over `data` (used by `CPU`).
pub fn sum_u32_be(data: &[u8]) -> Result<u32> {
    if !data.len().is_multiple_of(4) {
        return Err(Gr4CfwError::UnalignedLength {
            component: "big-endian checksum buffer",
            actual: data.len(),
            align: 4,
        });
    }
    let mut acc = 0u32;
    for &chunk in data.as_chunks::<4>().0 {
        acc = acc.wrapping_add(u32::from_be_bytes(chunk));
    }
    Ok(acc)
}

/// Verifies `CPU` (Renesas RX) sub-MCU markers, non-sentinel BE checksum word,
/// and `sum32_be == 0` (matching `CpuFwUpdate::Check` at `0x5385_a3fc`).
pub fn verify_cpu_partition(cpu: &[u8]) -> Result<u32> {
    if cpu.len() != CPU_LEN {
        return Err(Gr4CfwError::SizeMismatch {
            component: "CPU partition",
            expected: CPU_LEN,
            actual: cpu.len(),
        });
    }
    if rd_u32_le(cpu, CPU_MODEL_ID_OFF) != u32::from(GR4_MODEL_ID) {
        return Err(Gr4CfwError::FencedPartitionViolation {
            partition: PartitionKind::Cpu,
            reason: format!(
                "model_id 0x{:08x} != 0x{:04x}",
                rd_u32_le(cpu, CPU_MODEL_ID_OFF),
                GR4_MODEL_ID
            ),
        });
    }
    for off in [CPU_MARKER_OFF_0, CPU_MARKER_OFF_1] {
        if rd_u32_le(cpu, off) != GR4_MODEL_PAIR || rd_u32_le(cpu, off + 4) != CONTAINER_MARKER {
            return Err(Gr4CfwError::FencedPartitionViolation {
                partition: PartitionKind::Cpu,
                reason: format!("invalid marker pair at +0x{off:x}"),
            });
        }
    }
    let ck = rd_u32_be(cpu, CPU_CHECKSUM_OFF);
    if ck == CHECKSUM_SKIP_SENTINEL_ONES {
        return Err(Gr4CfwError::ChecksumSkipSentinel {
            component: "CPU checksum (BE)",
            value: ck,
        });
    }
    let sum = sum_u32_be(cpu)?;
    if sum != 0 {
        return Err(Gr4CfwError::ChecksumMismatch {
            component: "CPU sum32_be",
            expected: 0,
            actual: sum,
        });
    }
    Ok(ck)
}

/// Verifies `SRIC` (TMPM343 IBIS) sub-MCU marker, non-sentinel LE checksum
/// word, and `sum32_le == 0` (matching `SricFwUpdate::Check` at `0x5385_c53c`).
pub fn verify_sric_partition(sric: &[u8]) -> Result<u32> {
    if sric.len() != SRIC_LEN {
        return Err(Gr4CfwError::SizeMismatch {
            component: "SRIC partition",
            expected: SRIC_LEN,
            actual: sric.len(),
        });
    }
    if rd_u32_le(sric, SRIC_MODEL_PAIR_OFF) != GR4_MODEL_PAIR {
        return Err(Gr4CfwError::FencedPartitionViolation {
            partition: PartitionKind::Sric,
            reason: format!(
                "invalid model pair 0x{:08x} at +0x{SRIC_MODEL_PAIR_OFF:x}",
                rd_u32_le(sric, SRIC_MODEL_PAIR_OFF)
            ),
        });
    }
    let ck = rd_u32_le(sric, sric.len() - 4);
    if ck == CHECKSUM_SKIP_SENTINEL_ONES {
        return Err(Gr4CfwError::ChecksumSkipSentinel {
            component: "SRIC checksum (LE)",
            value: ck,
        });
    }
    let sum = sum_u32_le(sric).map_err(|e| Gr4CfwError::ContainerInvalid(e.to_string()))?;
    if sum != 0 {
        return Err(Gr4CfwError::ChecksumMismatch {
            component: "SRIC sum32_le",
            expected: 0,
            actual: sum,
        });
    }
    Ok(ck)
}

/// One decoded entry from `PARTPARA` (`32` entries, `512` B/sector).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartParaEntry {
    pub index: usize,
    pub start_sector: u32,
    pub area_bytes: u32,
    pub area_sectors: u32,
    pub load_va: u32,
    pub init_sector: u32,
    pub entry_va: u32,
}

/// Parsed 32-entry `PARTPARA` partition-map descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartParaTable {
    pub base_sector: u32,
    pub entries: Vec<PartParaEntry>,
}

/// Parses the 516-byte `PARTPARA` partition payload.
pub fn parse_partpara(payload: &[u8]) -> Result<PartParaTable> {
    if payload.len() != PARTPARA_LEN {
        return Err(Gr4CfwError::PartParaInvalid(format!(
            "expected {PARTPARA_LEN} bytes, got {}",
            payload.len()
        )));
    }
    let base_sector = rd_u32_le(payload, 0);
    if base_sector != PARTPARA_BASE_SECTOR {
        return Err(Gr4CfwError::PartParaInvalid(format!(
            "unexpected base_sector 0x{base_sector:x} (expected 0x{PARTPARA_BASE_SECTOR:x})"
        )));
    }
    let mut entries = Vec::with_capacity(PARTPARA_ENTRY_COUNT);
    let mut cur_sec = base_sector;
    for i in 0..PARTPARA_ENTRY_COUNT {
        let off = 4 + i * PARTPARA_ENTRY_LEN;
        let area_bytes = rd_u32_le(payload, off);
        let load_va = rd_u32_le(payload, off + 4);
        let init_sector = rd_u32_le(payload, off + 8);
        let entry_va = rd_u32_le(payload, off + 12);
        if !(area_bytes as usize).is_multiple_of(EMMC_SECTOR_BYTES) {
            return Err(Gr4CfwError::PartParaInvalid(format!(
                "entry {i} area_bytes 0x{area_bytes:x} not 512-byte aligned"
            )));
        }
        let area_sectors = area_bytes / (EMMC_SECTOR_BYTES as u32);
        entries.push(PartParaEntry {
            index: i,
            start_sector: cur_sec,
            area_bytes,
            area_sectors,
            load_va,
            init_sector,
            entry_va,
        });
        cur_sec = cur_sec
            .checked_add(area_sectors)
            .ok_or_else(|| Gr4CfwError::PartParaInvalid("sector cursor overflow".to_owned()))?;
    }
    Ok(PartParaTable {
        base_sector,
        entries,
    })
}

/// Checks `FwPartition::WritePartData`'s exact sector-fit guard (`0x5385_fe88`):
/// `part[pidx].start_sec + ceil(byte_len / 512) <= part[pidx + 1].start_sec`.
pub fn verify_partpara_fit(table: &PartParaTable, pidx: usize, byte_len: usize) -> Result<u32> {
    let entry = table.entries.get(pidx).ok_or_else(|| {
        Gr4CfwError::PartParaInvalid(format!("partition index {pidx} out of range"))
    })?;
    let next = table.entries.get(pidx + 1).ok_or_else(|| {
        Gr4CfwError::PartParaInvalid(format!("missing next partition after index {pidx}"))
    })?;
    let sectors = u32::try_from(byte_len.div_ceil(EMMC_SECTOR_BYTES))
        .map_err(|_| Gr4CfwError::PartParaInvalid("sector count overflow".to_owned()))?;
    let end_sec = entry
        .start_sector
        .checked_add(sectors)
        .ok_or_else(|| Gr4CfwError::PartParaInvalid("end sector overflow".to_owned()))?;
    if end_sec > next.start_sector {
        return Err(Gr4CfwError::PartParaInvalid(format!(
            "part[{pidx}] ({byte_len} B = {sectors} sectors) ends at sector {end_sec} > part[{}].start_sector {}",
            pidx + 1,
            next.start_sector
        )));
    }
    Ok(sectors)
}

/// Verifies `RTOS` length, 512-byte sector alignment, and that every 1 MiB L1
/// MMU section covering `0x5300_0000..0x5300_0000 + rtos.len()` is identity
/// mapped `AP=6` RO+X (`0x1c826`), with `0x5500_0000` unchanged (`0x5501_4c26`).
pub fn verify_rtos_l1_mmu_ro_exec(rtos: &[u8]) -> Result<usize> {
    if rtos.len() < RTOS_STOCK_LEN {
        return Err(Gr4CfwError::SizeMismatch {
            component: "RTOS payload (minimum stock length)",
            expected: RTOS_STOCK_LEN,
            actual: rtos.len(),
        });
    }
    if rtos.len() > RTOS_MAX_LEN {
        return Err(Gr4CfwError::LimitExceeded {
            component: "RTOS payload (L1 MMU AP=6 RO+X cap)",
            actual: rtos.len(),
            limit: RTOS_MAX_LEN,
        });
    }
    if !rtos.len().is_multiple_of(EMMC_SECTOR_BYTES) {
        return Err(Gr4CfwError::UnalignedLength {
            component: "RTOS payload",
            actual: rtos.len(),
            align: EMMC_SECTOR_BYTES,
        });
    }
    let start_mb = (RTOS_LOAD_VA >> 20) as usize;
    let sections = rtos.len().div_ceil(1024 * 1024);
    for mb in start_mb..start_mb + sections {
        let desc = rd_u32_le(rtos, RTOS_L1_MMU_TABLE_OFF + mb * 4);
        let expected = ((mb as u32) << 20) | RTOS_L1_MMU_RO_EXEC_ATTRS;
        if desc != expected {
            return Err(Gr4CfwError::MmuInvalid(format!(
                "L1 MMU section 0x{mb:03x}00000 descriptor 0x{desc:08x} != expected 0x{expected:08x}"
            )));
        }
    }
    let data_desc = rd_u32_le(rtos, RTOS_L1_MMU_TABLE_OFF + 0x550 * 4);
    if data_desc != RTOS_L1_MMU_DATA_SECTION_DESC {
        return Err(Gr4CfwError::MmuInvalid(format!(
            "L1 MMU .data section 0x55000000 descriptor 0x{data_desc:08x} != expected 0x{RTOS_L1_MMU_DATA_SECTION_DESC:08x}"
        )));
    }
    Ok(sections)
}

fn decode_arm_movw_movt_r0(movw: u32, movt: u32) -> Option<u32> {
    if (movw & 0xfff0_f000) != 0xe300_0000 || (movt & 0xfff0_f000) != 0xe340_0000 {
        return None;
    }
    let lo = ((movw >> 4) & 0xf000) | (movw & 0x0fff);
    let hi = ((movt >> 4) & 0xf000) | (movt & 0x0fff);
    Some((hi << 16) | lo)
}

/// Verifies that the numeric firmware version `1.21.10.12` (`0x0115_0a0c`) is
/// un-bumped in the outer header, all 3 variant entries, embedded `RTOS+0x2000`,
/// and the `RTOS` version getter at `0x53aa_1c74`.
pub fn verify_version_unbumped(
    header: &[u8; CONTAINER_HEADER_LEN],
    variants: &[u8; GR4_VARIANT_TABLE_LEN],
    rtos: &[u8],
) -> Result<()> {
    let hdr_dsp = rd_u32_be(header, 0x38);
    let hdr_cpu = rd_u32_le(header, 0x4c);
    let hdr_sric = rd_u32_be(header, 0x50);
    let hdr_rev = rd_u32_le(header, 0x54);
    if hdr_dsp != GR4_VERSION_WORD || hdr_cpu != GR4_VERSION_WORD || hdr_sric != GR4_VERSION_WORD {
        return Err(Gr4CfwError::VersionMismatch(format!(
            "outer header versions dsp=0x{hdr_dsp:08x} cpu=0x{hdr_cpu:08x} sric=0x{hdr_sric:08x} (expected 0x{GR4_VERSION_WORD:08x})"
        )));
    }
    if hdr_rev != GR4_BUILD_REVISION {
        return Err(Gr4CfwError::VersionMismatch(format!(
            "outer header build revision 0x{hdr_rev:08x} != 0x{GR4_BUILD_REVISION:08x}"
        )));
    }

    let expected_variants = [
        (u32::from(GR4_MODEL_ID), GR4_VERSION_WORD),
        (
            u32::from(MODEL_ID_GR4_MONOCHROME),
            GR4_MONOCHROME_DSP_VERSION_WORD,
        ),
        (u32::from(MODEL_ID_GR4_HDF), GR4_VERSION_WORD),
    ];
    for (i, &(exp_mid, exp_dsp)) in expected_variants.iter().enumerate() {
        let base = i * VARIANT_ENTRY_LEN;
        let mid = rd_u32_le(variants, base);
        let dsp = rd_u32_be(variants, base + 4);
        let cpu = rd_u32_be(variants, base + 8);
        let sric = rd_u32_be(variants, base + 12);
        if mid != exp_mid || dsp != exp_dsp || cpu != GR4_VERSION_WORD || sric != GR4_VERSION_WORD {
            return Err(Gr4CfwError::VersionMismatch(format!(
                "variant[{i}] mid=0x{mid:x} dsp=0x{dsp:08x} cpu=0x{cpu:08x} sric=0x{sric:08x}"
            )));
        }
    }

    if rtos.len() < RTOS_STOCK_LEN {
        return Err(Gr4CfwError::SizeMismatch {
            component: "RTOS payload",
            expected: RTOS_STOCK_LEN,
            actual: rtos.len(),
        });
    }
    let emb_dsp = rd_u32_be(rtos, RTOS_EMBEDDED_HEADER_OFF + 0x38);
    if emb_dsp != GR4_VERSION_WORD {
        return Err(Gr4CfwError::VersionMismatch(format!(
            "embedded RTOS+0x2038 DSP version 0x{emb_dsp:08x} != 0x{GR4_VERSION_WORD:08x}"
        )));
    }
    let getter_off = (RTOS_VERSION_GETTER_VA - RTOS_LOAD_VA) as usize;
    let movw = rd_u32_le(rtos, getter_off);
    let movt = rd_u32_le(rtos, getter_off + 4);
    if decode_arm_movw_movt_r0(movw, movt) != Some(GR4_VERSION_WORD) {
        return Err(Gr4CfwError::VersionMismatch(format!(
            "RTOS version getter at 0x{RTOS_VERSION_GETTER_VA:08x} does not return 0x{GR4_VERSION_WORD:08x}"
        )));
    }
    Ok(())
}

/// Verifies the `fw_type = 2` column of the 9×14 drive-format table at
/// `0x53fe_31e8` (`B:`, `E:`, `F:`, `I:`, `M:` remain `0` = never formatted).
pub fn verify_drive_format_table(rtos: &[u8]) -> Result<()> {
    let base = (RTOS_DRIVE_FORMAT_TABLE_VA - RTOS_LOAD_VA) as usize;
    if rtos.len() < base + RTOS_DRIVE_FORMAT_ROWS * RTOS_DRIVE_FORMAT_COLS {
        return Err(Gr4CfwError::ContainerInvalid(
            "RTOS truncated before drive-format table".to_owned(),
        ));
    }
    for (row, &expected) in RTOS_DRIVE_FORMAT_FW_TYPE2_COL.iter().enumerate() {
        let actual = rtos[base + row * RTOS_DRIVE_FORMAT_COLS + 2];
        if actual != expected {
            return Err(Gr4CfwError::UnauthorizedRtosDiff {
                va: RTOS_DRIVE_FORMAT_TABLE_VA + (row * RTOS_DRIVE_FORMAT_COLS + 2) as u32,
            });
        }
    }
    Ok(())
}

/// One post-`RES` overshoot step executed by stock `DspFwUpdate::Update`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostResStep {
    pub offset: usize,
    pub typ: u16,
    pub hdr_len: u32,
    pub remaining_after_header: u32,
    pub exited: bool,
}

/// Result of literally simulating `DspFwUpdate::Update` (`0x5385_bd80..0x5385_be2c`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DspFwUpdateWalkReport {
    pub real_headers_visited: usize,
    pub res_header_offset: usize,
    pub post_res_steps: Vec<PostResStep>,
    pub clean_exit: bool,
}

/// Literally simulates `DspFwUpdate::Update`'s header loop starting at offset 0
/// with `r4 = unpacked.len()`.
///
/// After `RES` (`typ = 6`), the stock updater advances by `hdr_len = 0x1f`
/// (entry count, not byte length) into `RES[0]` payload. This verifier requires
/// `RES` to be entry 12 (last of 13) and the post-`RES` overshoot to take the
/// exact 2 harmless steps (`typ=82, len=0x0035_f400` ->
/// `typ=49395, len=0x6d8d_8d3e > rem=0x0010_dd2d`) with zero phantom
/// `typ in 1..=6` dispatches.
pub fn simulate_dsp_fw_update_walk(unpacked: &[u8]) -> Result<DspFwUpdateWalkReport> {
    let mut r5 = 0usize;
    let mut r4 = u32::try_from(unpacked.len())
        .map_err(|_| Gr4CfwError::UpdaterWalkFailed("unpacked length exceeds u32".to_owned()))?;
    let mut real_visited = 0usize;
    let mut res_offset: Option<usize> = None;
    let mut post_res_steps = Vec::new();

    while r4 != 0 {
        if r4 < 16 || unpacked.len().saturating_sub(r5) < 16 {
            return Err(Gr4CfwError::UpdaterWalkFailed(format!(
                "header underflow at offset 0x{r5:08x} (rem={r4})"
            )));
        }
        let typ = rd_u16_le(unpacked, r5 + 8);
        let pidx = rd_u16_le(unpacked, r5 + 10);
        r4 -= 16;
        let r7 = r5 + 16;
        let r3 = rd_u32_le(unpacked, r5 + 12);

        if res_offset.is_none() {
            let Some(pin) = STOCK_V121_PARTITIONS.get(real_visited) else {
                return Err(Gr4CfwError::UpdaterWalkFailed(format!(
                    "unexpected extra partition before RES at 0x{r5:08x}"
                )));
            };
            if typ != pin.typ || pidx != pin.pidx {
                return Err(Gr4CfwError::UpdaterWalkFailed(format!(
                    "entry {real_visited} ({}) has (typ={typ}, pidx=0x{pidx:04x}), expected ({}, 0x{:04x})",
                    pin.kind, pin.typ, pin.pidx
                )));
            }
            if typ == 6 {
                if r3 != RES_ENTRY_COUNT {
                    return Err(Gr4CfwError::UpdaterWalkFailed(format!(
                        "RES hdr_len 0x{r3:x} != expected 0x{RES_ENTRY_COUNT:x}"
                    )));
                }
                res_offset = Some(r5);
            }
            real_visited += 1;
            if r4 < r3 {
                return Err(Gr4CfwError::UpdaterWalkFailed(format!(
                    "premature exit at partition {} (rem=0x{r4:x} < len=0x{r3:x})",
                    pin.kind
                )));
            }
            r5 = r7 + r3 as usize;
            r4 -= r3;
        } else {
            if (1..=6).contains(&typ) {
                return Err(Gr4CfwError::UpdaterWalkFailed(format!(
                    "phantom executable post-RES header typ={typ} at offset 0x{r5:08x}"
                )));
            }
            let exited = r4 < r3;
            post_res_steps.push(PostResStep {
                offset: r5,
                typ,
                hdr_len: r3,
                remaining_after_header: r4,
                exited,
            });
            if post_res_steps.len() > POST_RES_EXPECTED_STEPS {
                return Err(Gr4CfwError::UpdaterWalkFailed(format!(
                    "post-RES walk exceeded {POST_RES_EXPECTED_STEPS} steps"
                )));
            }
            if exited {
                break;
            }
            r5 = r7 + r3 as usize;
            r4 -= r3;
        }
    }

    let res_header_offset = res_offset.ok_or_else(|| {
        Gr4CfwError::UpdaterWalkFailed("RES partition was never reached".to_owned())
    })?;
    if real_visited != STOCK_V121_PARTITIONS.len() {
        return Err(Gr4CfwError::UpdaterWalkFailed(format!(
            "visited {real_visited} partitions before RES, expected {}",
            STOCK_V121_PARTITIONS.len()
        )));
    }
    if post_res_steps.len() != POST_RES_EXPECTED_STEPS {
        return Err(Gr4CfwError::UpdaterWalkFailed(format!(
            "post-RES walk took {} step(s), expected {POST_RES_EXPECTED_STEPS}",
            post_res_steps.len()
        )));
    }
    let s0 = post_res_steps[0];
    let s1 = post_res_steps[1];
    if s0.typ != POST_RES_STEP0_TYP || s0.hdr_len != POST_RES_STEP0_LEN || s0.exited {
        return Err(Gr4CfwError::UpdaterWalkFailed(format!(
            "unexpected post-RES step 0: typ={} len=0x{:08x} exited={}",
            s0.typ, s0.hdr_len, s0.exited
        )));
    }
    if s1.typ != POST_RES_STEP1_TYP
        || s1.hdr_len != POST_RES_STEP1_LEN
        || s1.remaining_after_header != POST_RES_STEP1_REM
        || !s1.exited
    {
        return Err(Gr4CfwError::UpdaterWalkFailed(format!(
            "unexpected post-RES step 1: typ={} len=0x{:08x} rem=0x{:08x} exited={}",
            s1.typ, s1.hdr_len, s1.remaining_after_header, s1.exited
        )));
    }

    Ok(DspFwUpdateWalkReport {
        real_headers_visited: real_visited,
        res_header_offset,
        post_res_steps,
        clean_exit: true,
    })
}

/// Verified, unmodified stock Ricoh GR IV `v1.21` firmware held in memory.
#[derive(Debug, Clone)]
pub struct VerifiedStockV121 {
    pub packed_sha256: String,
    pub unpacked_sha256: String,
    pub header: [u8; CONTAINER_HEADER_LEN],
    pub variants: [u8; GR4_VARIANT_TABLE_LEN],
    pub unpacked: Vec<u8>,
    pub partpara: PartParaTable,
    pub relc_stats: RelcStreamStats,
}

impl VerifiedStockV121 {
    /// Returns the payload slice of a pinned partition inside `self.unpacked`,
    /// or `None` for partitions absent from GR IV `v1.21` (such as `FDRVPARA`).
    pub fn partition_payload(&self, kind: PartitionKind) -> Option<&[u8]> {
        let pin = STOCK_V121_PARTITIONS.iter().find(|p| p.kind == kind)?;
        let start = pin.stock_header_offset + PARTITION_HEADER_LEN;
        self.unpacked.get(start..start + pin.stock_payload_len)
    }

    pub(crate) fn require_partition(&self, kind: PartitionKind) -> Result<&[u8]> {
        self.partition_payload(kind).ok_or_else(|| {
            Gr4CfwError::PartitionLayoutInvalid(format!("missing pinned stock partition {kind}"))
        })
    }
}

fn classify_foreign_input(data: &[u8]) -> Option<Gr4CfwError> {
    if data.starts_with(b"SUNP BURN FILE") {
        return Some(Gr4CfwError::UnsupportedTarget(
            "detected Fujifilm X half SUNP BURN FILE container".to_owned(),
        ));
    }
    if data.starts_with(b"UPD\0") || data.starts_with(b"PL\0\0") {
        return Some(Gr4CfwError::UnsupportedTarget(
            "detected Panasonic Lumix firmware container".to_owned(),
        ));
    }
    if data.starts_with(b"RICOH\0\0\0") && data.len() >= CONTAINER_HEADER_LEN + CONTAINER_FOOTER_LEN
    {
        if let Ok(hdr) = parse_container_header(data) {
            if hdr.model_id != GR4_MODEL_ID {
                return Some(Gr4CfwError::UnsupportedTarget(format!(
                    "detected Ricoh model `{}` (0x{:04x}), expected GR IV (0x{GR4_MODEL_ID:04x})",
                    hdr.model_name, hdr.model_id
                )));
            }
            if hdr.version_tuple != GR4_VERSION_TUPLE {
                return Some(Gr4CfwError::UnsupportedTarget(format!(
                    "detected GR IV version {:?}, expected {:?}",
                    hdr.version_tuple, GR4_VERSION_TUPLE
                )));
            }
        }
    } else if !data.starts_with(b"RICOH\0\0\0") {
        return Some(Gr4CfwError::UnsupportedTarget(
            "missing RICOH Type-2 container magic (foreign or non-GR firmware)".to_owned(),
        ));
    }
    None
}

/// Gate `G1`: strictly verifies an unmodified stock Ricoh GR IV `v1.21`
/// `fwdc248b.bin` container (exact length, SHA-256, all 4 additive-zero
/// checksums, all 13 partition digests, `INITFS` `bytes_used` digest, `RELC`
/// envelope, `PARTPARA`, L1 MMU, version, drive-format table, and post-`RES`
/// walk).
pub fn verify_stock_v121(stock_packed: &[u8]) -> Result<VerifiedStockV121> {
    if let Some(err) = classify_foreign_input(stock_packed) {
        return Err(err);
    }
    if stock_packed.len() != STOCK_V121_PACKED_LEN {
        return Err(Gr4CfwError::SizeMismatch {
            component: "stock fwdc248b.bin",
            expected: STOCK_V121_PACKED_LEN,
            actual: stock_packed.len(),
        });
    }
    let packed_sha256 = sha256_hex(stock_packed);
    if packed_sha256 != STOCK_V121_PACKED_SHA256 {
        return Err(Gr4CfwError::Sha256Mismatch {
            component: "stock fwdc248b.bin".to_owned(),
            expected: STOCK_V121_PACKED_SHA256.to_owned(),
            actual: packed_sha256,
        });
    }

    let footer = parse_container_footer(stock_packed)
        .map_err(|e| Gr4CfwError::ContainerInvalid(e.to_string()))?;
    if footer.file_checksum == CHECKSUM_SKIP_SENTINEL_ONES {
        return Err(Gr4CfwError::ChecksumSkipSentinel {
            component: "stock outer file_checksum",
            value: footer.file_checksum,
        });
    }
    if footer.file_checksum != STOCK_V121_FILE_CHECKSUM {
        return Err(Gr4CfwError::ChecksumMismatch {
            component: "stock outer file_checksum",
            expected: STOCK_V121_FILE_CHECKSUM,
            actual: footer.file_checksum,
        });
    }
    if footer.comp_len >= footer.uncomp_len {
        return Err(Gr4CfwError::RelcNotStrictlySmaller {
            comp_len: footer.comp_len,
            uncomp_len: footer.uncomp_len,
        });
    }

    let (parsed_hdr, _, unpacked, _) =
        unpack_container(stock_packed).map_err(|e| Gr4CfwError::ContainerInvalid(e.to_string()))?;
    if parsed_hdr.variant_count != GR4_VARIANT_COUNT {
        return Err(Gr4CfwError::ContainerInvalid(format!(
            "expected {GR4_VARIANT_COUNT} variants, got {}",
            parsed_hdr.variant_count
        )));
    }
    let relc_stats = verify_relc_stream_envelope(
        &stock_packed[CONTAINER_HEADER_LEN..CONTAINER_HEADER_LEN + footer.comp_len],
        footer.uncomp_len,
    )?;

    if unpacked.len() != STOCK_V121_UNPACKED_LEN {
        return Err(Gr4CfwError::SizeMismatch {
            component: "stock unpacked stream",
            expected: STOCK_V121_UNPACKED_LEN,
            actual: unpacked.len(),
        });
    }
    let unpacked_sha256 = sha256_hex(&unpacked);
    if unpacked_sha256 != STOCK_V121_UNPACKED_SHA256 {
        return Err(Gr4CfwError::Sha256Mismatch {
            component: "stock unpacked stream".to_owned(),
            expected: STOCK_V121_UNPACKED_SHA256.to_owned(),
            actual: unpacked_sha256,
        });
    }
    let tail_ck = verify_unpacked_checksum(&unpacked)
        .map_err(|e| Gr4CfwError::ContainerInvalid(e.to_string()))?;
    if tail_ck != STOCK_V121_TAIL_CHECKSUM {
        return Err(Gr4CfwError::ChecksumMismatch {
            component: "stock inner tail_ck",
            expected: STOCK_V121_TAIL_CHECKSUM,
            actual: tail_ck,
        });
    }

    let table = parse_partitions(&unpacked)
        .map_err(|e| Gr4CfwError::PartitionLayoutInvalid(e.to_string()))?;
    if table.entries.len() != STOCK_V121_PARTITIONS.len() || table.alignment_pad_len != 0 {
        return Err(Gr4CfwError::PartitionLayoutInvalid(
            "stock partition count or post-RES padding mismatch".to_owned(),
        ));
    }
    for (entry, pin) in table.entries.iter().zip(&STOCK_V121_PARTITIONS) {
        if entry.kind != pin.kind
            || entry.header_offset != pin.stock_header_offset
            || entry.flags != pin.expected_flags()
            || entry.payload_len != pin.stock_payload_len
        {
            return Err(Gr4CfwError::PartitionLayoutInvalid(format!(
                "stock partition {} header mismatch",
                pin.kind
            )));
        }
        let payload = &unpacked[entry.payload_offset..entry.payload_offset + entry.payload_len];
        let sum = sum_u32_le(payload).map_err(|e| Gr4CfwError::ContainerInvalid(e.to_string()))?;
        if sum != pin.sum32_le {
            return Err(Gr4CfwError::ChecksumMismatch {
                component: "stock partition sum32_le",
                expected: pin.sum32_le,
                actual: sum,
            });
        }
        let crc = crc32fast::hash(payload);
        if crc != pin.crc32 {
            return Err(Gr4CfwError::ChecksumMismatch {
                component: "stock partition crc32",
                expected: pin.crc32,
                actual: crc,
            });
        }
        let sha = sha256_hex(payload);
        if sha != pin.sha256 {
            return Err(Gr4CfwError::Sha256Mismatch {
                component: format!("stock partition {}", pin.kind),
                expected: pin.sha256.to_owned(),
                actual: sha,
            });
        }
    }

    let mut header = [0u8; CONTAINER_HEADER_LEN];
    header.copy_from_slice(&stock_packed[..CONTAINER_HEADER_LEN]);
    let var_start = stock_packed.len() - CONTAINER_FOOTER_LEN - GR4_VARIANT_TABLE_LEN;
    let mut variants = [0u8; GR4_VARIANT_TABLE_LEN];
    variants.copy_from_slice(&stock_packed[var_start..var_start + GR4_VARIANT_TABLE_LEN]);

    let partpara_pin = STOCK_V121_PARTITIONS[2];
    let partpara = parse_partpara(
        &unpacked[partpara_pin.stock_header_offset + PARTITION_HEADER_LEN
            ..partpara_pin.stock_header_offset
                + PARTITION_HEADER_LEN
                + partpara_pin.stock_payload_len],
    )?;

    let stock = VerifiedStockV121 {
        packed_sha256,
        unpacked_sha256,
        header,
        variants,
        unpacked,
        partpara,
        relc_stats,
    };

    let cpu_ck = verify_cpu_partition(stock.require_partition(PartitionKind::Cpu)?)?;
    if cpu_ck != CPU_STOCK_CHECKSUM_BE {
        return Err(Gr4CfwError::ChecksumMismatch {
            component: "stock CPU checksum (BE)",
            expected: CPU_STOCK_CHECKSUM_BE,
            actual: cpu_ck,
        });
    }
    let sric_ck = verify_sric_partition(stock.require_partition(PartitionKind::Sric)?)?;
    if sric_ck != SRIC_STOCK_CHECKSUM_LE {
        return Err(Gr4CfwError::ChecksumMismatch {
            component: "stock SRIC checksum (LE)",
            expected: SRIC_STOCK_CHECKSUM_LE,
            actual: sric_ck,
        });
    }

    let rtos = stock.require_partition(PartitionKind::Rtos)?;
    verify_rtos_l1_mmu_ro_exec(rtos)?;
    verify_version_unbumped(&stock.header, &stock.variants, rtos)?;
    verify_drive_format_table(rtos)?;
    verify_killswitch_lma_zero(rtos)?;

    let initfs = stock.require_partition(PartitionKind::InitFs)?;
    let sb = parse_squashfs_superblock(initfs)?;
    if sb.bytes_used as usize != STOCK_V121_INITFS_BYTES_USED
        || sb.inode_count != STOCK_V121_INITFS_INODE_COUNT
        || sb.flags != SQUASHFS_STOCK_FLAGS
    {
        return Err(Gr4CfwError::SquashfsInvalid(
            "stock INITFS superblock does not match pinned v1.21".to_owned(),
        ));
    }
    let initfs_used_sha = sha256_hex(&initfs[..STOCK_V121_INITFS_BYTES_USED]);
    if initfs_used_sha != STOCK_V121_INITFS_BYTES_USED_SHA256 {
        return Err(Gr4CfwError::Sha256Mismatch {
            component: "stock INITFS bytes_used".to_owned(),
            expected: STOCK_V121_INITFS_BYTES_USED_SHA256.to_owned(),
            actual: initfs_used_sha,
        });
    }

    simulate_dsp_fw_update_walk(&stock.unpacked)?;
    Ok(stock)
}

fn verify_killswitch_lma_zero(rtos: &[u8]) -> Result<()> {
    let start = (CFW_KILLSW_LMA_START_VA - RTOS_LOAD_VA) as usize;
    let end = (CFW_KILLSW_LMA_END_VA - RTOS_LOAD_VA) as usize;
    if let Some((rel, _)) = rtos[start..end].iter().enumerate().find(|(_, &b)| b != 0) {
        return Err(Gr4CfwError::UnauthorizedRtosDiff {
            va: CFW_KILLSW_LMA_START_VA + rel as u32,
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// I1-I6 post-build SafetyAuditReport
// ---------------------------------------------------------------------------

/// Formal safety invariant identifier (`I1`–`I6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InvariantId {
    I1,
    I2,
    I3,
    I4,
    I5,
    I6,
}

/// Result of one `I1`–`I6` invariant check inside [`SafetyAuditReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InvariantCheck {
    pub id: InvariantId,
    pub passed: bool,
    pub summary: String,
}

/// Per-partition audit record inside [`SafetyAuditReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartitionAuditEntry {
    pub kind: PartitionKind,
    pub fenced: bool,
    pub header_offset: usize,
    pub payload_len: usize,
    pub stock_payload_len: usize,
    pub diff_bytes: usize,
    pub sum32_le: u32,
    pub sha256: String,
}

/// Machine-readable, non-bypassable post-build `I1`–`I6` safety audit report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetyAuditReport {
    pub patchset_label: String,
    pub all_passed: bool,
    pub flash_stage_enabled: bool,
    pub stock_packed_sha256: String,
    pub stock_unpacked_sha256: String,
    pub repacked_sha256: String,
    pub repacked_unpacked_sha256: String,
    pub version_word: u32,
    pub fw_type: u32,
    pub packed_len: usize,
    pub comp_len: usize,
    pub uncomp_len: usize,
    pub pad_len: usize,
    pub outer_file_checksum: u32,
    pub inner_tail_checksum: u32,
    pub cpu_checksum_be: u32,
    pub sric_checksum_le: u32,
    pub image1_peak_bytes: usize,
    pub image1_free_bytes: usize,
    pub rtos_len: usize,
    pub rtos_growth_bytes: usize,
    pub rtos_sectors: u32,
    pub rtos_changed_bytes: usize,
    pub rtos_l1_mmu_sections_verified: usize,
    pub initfs_len: usize,
    pub initfs_sectors: u32,
    pub initfs_bytes_used: usize,
    pub initfs_bytes_used_sha256: String,
    pub initfs_slram0_free_bytes: usize,
    pub initfs_inode_count: u32,
    pub fenced_firmware_files_verified: usize,
    pub relc_stats: RelcStreamStats,
    pub dsp_walk: DspFwUpdateWalkReport,
    pub partitions: Vec<PartitionAuditEntry>,
    pub invariants: Vec<InvariantCheck>,
}

fn count_non_dir_nodes(node: &SquashfsNode) -> usize {
    match &node.kind {
        SquashfsNodeKind::Directory(children) => children.values().map(count_non_dir_nodes).sum(),
        _ => 1,
    }
}

/// Verifies that every one of the 25 pinned `lib/firmware/*` regulatory and
/// NXP IW612 radio-firmware files in `tree` is an unmodified regular file
/// matching its exact stock `v1.21` SHA-256, with zero extra or missing
/// non-directory entries under `lib/firmware`.
pub fn verify_fenced_firmware_tree(tree: &SquashfsTree) -> Result<usize> {
    let fw_dir = tree.get("lib/firmware").ok_or_else(|| {
        Gr4CfwError::SquashfsInvalid("missing protected `lib/firmware` directory".to_owned())
    })?;
    if !matches!(fw_dir.kind, SquashfsNodeKind::Directory(_)) {
        return Err(Gr4CfwError::SquashfsInvalid(
            "`lib/firmware` is not a directory".to_owned(),
        ));
    }
    let total_entries = count_non_dir_nodes(fw_dir);
    if total_entries != GR4_WIFI_FENCED_FIRMWARE_FILES.len() {
        return Err(Gr4CfwError::OverlayRejected(format!(
            "`lib/firmware` contains {total_entries} non-directory entries, expected exact {}",
            GR4_WIFI_FENCED_FIRMWARE_FILES.len()
        )));
    }
    for &(rel_path, expected_sha) in &GR4_WIFI_FENCED_FIRMWARE_FILES {
        let node = tree.get(rel_path).ok_or_else(|| {
            Gr4CfwError::OverlayRejected(format!(
                "missing fenced regulatory/radio firmware file `{rel_path}`"
            ))
        })?;
        let SquashfsNodeKind::RegularFile(data) = &node.kind else {
            return Err(Gr4CfwError::OverlayRejected(format!(
                "fenced regulatory/radio firmware path `{rel_path}` is not a regular file"
            )));
        };
        let actual_sha = sha256_hex(data);
        if actual_sha != expected_sha {
            return Err(Gr4CfwError::Sha256Mismatch {
                component: format!("INITFS:{rel_path}"),
                expected: expected_sha.to_owned(),
                actual: actual_sha,
            });
        }
    }
    Ok(GR4_WIFI_FENCED_FIRMWARE_FILES.len())
}

pub(crate) fn audit_repacked_with_decoded(
    stock: &VerifiedStockV121,
    repacked_packed: &[u8],
    decoded: &[u8],
    patchset: &PatchSet,
) -> Result<SafetyAuditReport> {
    if repacked_packed.len() > MAX_PACKED_LEN {
        return Err(Gr4CfwError::LimitExceeded {
            component: "repacked fwdc248b.bin",
            actual: repacked_packed.len(),
            limit: MAX_PACKED_LEN,
        });
    }
    if decoded.len() > MAX_RICOH_UNPACKED_LEN {
        return Err(Gr4CfwError::LimitExceeded {
            component: "repacked unpacked stream",
            actual: decoded.len(),
            limit: MAX_RICOH_UNPACKED_LEN,
        });
    }

    let layout = patchset.validate()?;

    let hdr = parse_container_header(repacked_packed)
        .map_err(|e| Gr4CfwError::ContainerInvalid(e.to_string()))?;
    let footer = parse_container_footer(repacked_packed)
        .map_err(|e| Gr4CfwError::ContainerInvalid(e.to_string()))?;
    if hdr.model_id != GR4_MODEL_ID
        || footer.model_id != GR4_MODEL_ID
        || footer.fw_type != CONTAINER_FW_TYPE
        || hdr.variant_count != GR4_VARIANT_COUNT
    {
        return Err(Gr4CfwError::ContainerInvalid(
            "repacked container model_id, fw_type, or variant_count mismatch".to_owned(),
        ));
    }
    if footer.file_checksum == CHECKSUM_SKIP_SENTINEL_ONES {
        return Err(Gr4CfwError::ChecksumSkipSentinel {
            component: "outer packed file_checksum",
            value: footer.file_checksum,
        });
    }
    let outer_sum =
        sum_u32_le(repacked_packed).map_err(|e| Gr4CfwError::ContainerInvalid(e.to_string()))?;
    if outer_sum != 0 {
        return Err(Gr4CfwError::ChecksumMismatch {
            component: "outer packed sum32_le",
            expected: 0,
            actual: outer_sum,
        });
    }
    if footer.comp_len >= footer.uncomp_len {
        return Err(Gr4CfwError::RelcNotStrictlySmaller {
            comp_len: footer.comp_len,
            uncomp_len: footer.uncomp_len,
        });
    }

    let var_start = repacked_packed
        .len()
        .checked_sub(CONTAINER_FOOTER_LEN + GR4_VARIANT_TABLE_LEN)
        .filter(|&s| s >= CONTAINER_HEADER_LEN)
        .ok_or_else(|| {
            Gr4CfwError::ContainerInvalid("variant table overlaps container header".to_owned())
        })?;
    let comp_end = CONTAINER_HEADER_LEN
        .checked_add(footer.comp_len)
        .ok_or_else(|| Gr4CfwError::ContainerInvalid("compressed length overflow".to_owned()))?;
    if comp_end > var_start || var_start - comp_end > 3 {
        return Err(Gr4CfwError::ContainerInvalid(
            "invalid post-stream alignment padding".to_owned(),
        ));
    }
    let pad_slice = &repacked_packed[comp_end..var_start];
    if pad_slice.iter().any(|&b| b != 0) {
        return Err(Gr4CfwError::ContainerInvalid(
            "non-zero post-stream alignment padding".to_owned(),
        ));
    }

    let mut rep_header = [0u8; CONTAINER_HEADER_LEN];
    rep_header.copy_from_slice(&repacked_packed[..CONTAINER_HEADER_LEN]);
    let mut rep_variants = [0u8; GR4_VARIANT_TABLE_LEN];
    rep_variants.copy_from_slice(&repacked_packed[var_start..var_start + GR4_VARIANT_TABLE_LEN]);
    if rep_header != stock.header {
        return Err(Gr4CfwError::VersionMismatch(
            "outer 128-byte header differs from stock v1.21".to_owned(),
        ));
    }
    if rep_variants != stock.variants {
        return Err(Gr4CfwError::VersionMismatch(
            "outer 3-entry variant table differs from stock v1.21".to_owned(),
        ));
    }

    let relc_stats = verify_relc_stream_envelope(
        &repacked_packed[CONTAINER_HEADER_LEN..comp_end],
        decoded.len(),
    )?;
    if relc_stats.ext_zero_count != 0
        || relc_stats.raw_0x8000_count != 0
        || relc_stats.missing_eob_count != 0
        || relc_stats.nonzero_trailing_flag_bits != 0
    {
        return Err(Gr4CfwError::RelcEnvelopeViolation(
            "repacked RELC stream failed strict counter check".to_owned(),
        ));
    }

    // Inner unpacked checksum + both skip sentinels.
    let inner_tail_checksum = verify_unpacked_checksum(decoded)
        .map_err(|e| Gr4CfwError::ContainerInvalid(e.to_string()))?;
    if inner_tail_checksum == CHECKSUM_SKIP_SENTINEL_ZERO
        || inner_tail_checksum == CHECKSUM_SKIP_SENTINEL_ONES
    {
        return Err(Gr4CfwError::ChecksumSkipSentinel {
            component: "inner unpacked tail_ck",
            value: inner_tail_checksum,
        });
    }

    // IMAGE1 peak footprint check.
    let image1_peak_bytes = repacked_packed
        .len()
        .checked_add(decoded.len())
        .and_then(|v| v.checked_add(ICONBIN_PADDED_COPY_LEN))
        .and_then(|v| v.checked_add(EMMC_PART_TABLE_LEN))
        .ok_or_else(|| Gr4CfwError::ContainerInvalid("IMAGE1 footprint overflow".to_owned()))?;
    if image1_peak_bytes > IMAGE1_POOL_LEN {
        return Err(Gr4CfwError::LimitExceeded {
            component: "IMAGE1 updater DRAM peak",
            actual: image1_peak_bytes,
            limit: IMAGE1_POOL_LEN,
        });
    }

    // Partition layout and 0-byte diff across all 11 fenced partitions.
    let table = parse_partitions(decoded)
        .map_err(|e| Gr4CfwError::PartitionLayoutInvalid(e.to_string()))?;
    if table.get(PartitionKind::FdrvPara).is_some() {
        return Err(Gr4CfwError::FencedPartitionViolation {
            partition: PartitionKind::FdrvPara,
            reason: "unexpected FDRVPARA partition in GR IV image".to_owned(),
        });
    }
    if table.entries.len() != STOCK_V121_PARTITIONS.len() {
        return Err(Gr4CfwError::PartitionLayoutInvalid(format!(
            "expected {} partitions, got {}",
            STOCK_V121_PARTITIONS.len(),
            table.entries.len()
        )));
    }
    if table.alignment_pad_len != 0 {
        return Err(Gr4CfwError::PartitionLayoutInvalid(format!(
            "expected 0 gap bytes after RES, got {}",
            table.alignment_pad_len
        )));
    }

    let mut part_audits = Vec::with_capacity(STOCK_V121_PARTITIONS.len());
    let mut new_rtos_slice: &[u8] = &[];
    let mut new_initfs_slice: &[u8] = &[];
    let mut new_cpu_slice: &[u8] = &[];
    let mut new_sric_slice: &[u8] = &[];
    let mut rtos_changed_bytes = 0usize;

    for (entry, pin) in table.entries.iter().zip(&STOCK_V121_PARTITIONS) {
        if entry.kind != pin.kind {
            return Err(Gr4CfwError::PartitionLayoutInvalid(format!(
                "partition order mismatch: expected {}, got {}",
                pin.kind, entry.kind
            )));
        }
        if entry.flags != pin.expected_flags() {
            return Err(Gr4CfwError::PartitionLayoutInvalid(format!(
                "partition {} flags 0x{:08x} != expected 0x{:08x}",
                pin.kind,
                entry.flags,
                pin.expected_flags()
            )));
        }
        let payload = &decoded[entry.payload_offset..entry.payload_offset + entry.payload_len];
        let stock_payload = stock.require_partition(pin.kind)?;
        let sum = sum_u32_le(payload).map_err(|e| Gr4CfwError::ContainerInvalid(e.to_string()))?;
        let sha = sha256_hex(payload);

        let diff_bytes = if pin.fenced {
            let stock_hdr = &stock.unpacked
                [pin.stock_header_offset..pin.stock_header_offset + PARTITION_HEADER_LEN];
            let new_hdr = &decoded[entry.header_offset..entry.header_offset + PARTITION_HEADER_LEN];
            if new_hdr != stock_hdr {
                return Err(Gr4CfwError::FencedPartitionViolation {
                    partition: pin.kind,
                    reason: "16-byte partition header modified".to_owned(),
                });
            }
            if payload.len() != pin.stock_payload_len
                || payload != stock_payload
                || sha != pin.sha256
            {
                return Err(Gr4CfwError::FencedPartitionViolation {
                    partition: pin.kind,
                    reason: format!(
                        "payload modified (len={} vs {}, sha256={sha})",
                        payload.len(),
                        pin.stock_payload_len
                    ),
                });
            }
            if pin.kind == PartitionKind::Cpu {
                new_cpu_slice = payload;
            } else if pin.kind == PartitionKind::Sric {
                new_sric_slice = payload;
            }
            0
        } else if pin.kind == PartitionKind::Rtos {
            new_rtos_slice = payload;
            let common = payload
                .iter()
                .zip(stock_payload)
                .filter(|(a, b)| a != b)
                .count();
            let extra_nz = if payload.len() > stock_payload.len() {
                payload[stock_payload.len()..]
                    .iter()
                    .filter(|&&b| b != 0)
                    .count()
            } else {
                0
            };
            rtos_changed_bytes = common + extra_nz;
            common + payload.len().abs_diff(stock_payload.len())
        } else {
            new_initfs_slice = payload;
            let common = payload
                .iter()
                .zip(stock_payload)
                .filter(|(a, b)| a != b)
                .count();
            common + payload.len().abs_diff(stock_payload.len())
        };

        part_audits.push(PartitionAuditEntry {
            kind: pin.kind,
            fenced: pin.fenced,
            header_offset: entry.header_offset,
            payload_len: entry.payload_len,
            stock_payload_len: pin.stock_payload_len,
            diff_bytes,
            sum32_le: sum,
            sha256: sha,
        });
    }

    let cpu_checksum_be = verify_cpu_partition(new_cpu_slice)?;
    let sric_checksum_le = verify_sric_partition(new_sric_slice)?;

    // RTOS L1-MMU, PARTPARA, version, drive-format table, forbidden VAs, and exact diff closure.
    let rtos_l1_mmu_sections_verified = verify_rtos_l1_mmu_ro_exec(new_rtos_slice)?;
    let rtos_sectors =
        verify_partpara_fit(&stock.partpara, PARTPARA_RTOS_INDEX, new_rtos_slice.len())?;
    verify_version_unbumped(&rep_header, &rep_variants, new_rtos_slice)?;
    let stock_rtos = stock.require_partition(PartitionKind::Rtos)?;
    if new_rtos_slice[RTOS_EMBEDDED_HEADER_OFF..RTOS_EMBEDDED_META_END_OFF]
        != stock_rtos[RTOS_EMBEDDED_HEADER_OFF..RTOS_EMBEDDED_META_END_OFF]
    {
        return Err(Gr4CfwError::VersionMismatch(
            "embedded RTOS header/variant table (0x2000..0x2200) modified".to_owned(),
        ));
    }
    verify_drive_format_table(new_rtos_slice)?;
    verify_killswitch_lma_zero(new_rtos_slice)?;

    for fence in FORBIDDEN_RTOS_VA_RANGES {
        let s = (fence.start_va - RTOS_LOAD_VA) as usize;
        let e = (fence.end_va - RTOS_LOAD_VA) as usize;
        if fence.end_va <= RTOS_STOCK_END_VA {
            if let Some(rel) = new_rtos_slice[s..e]
                .iter()
                .zip(&stock_rtos[s..e])
                .position(|(a, b)| a != b)
            {
                return Err(Gr4CfwError::ForbiddenVaOverlap {
                    name: "repacked_rtos_diff".to_owned(),
                    start_va: fence.start_va + rel as u32,
                    end_va: fence.start_va + rel as u32 + 1,
                    fence: fence.name,
                    fence_start: fence.start_va,
                    fence_end: fence.end_va,
                });
            }
        } else if new_rtos_slice.len() > s {
            let hi = e.min(new_rtos_slice.len());
            if let Some((rel, _)) = new_rtos_slice[s..hi]
                .iter()
                .enumerate()
                .find(|(_, &b)| b != 0)
            {
                return Err(Gr4CfwError::ForbiddenVaOverlap {
                    name: "repacked_rtos_guard".to_owned(),
                    start_va: fence.start_va + rel as u32,
                    end_va: fence.start_va + rel as u32 + 1,
                    fence: fence.name,
                    fence_start: fence.start_va,
                    fence_end: fence.end_va,
                });
            }
        }
    }

    let (expected_rtos, _) = apply_rtos_patches(stock_rtos, patchset)?;
    if new_rtos_slice.len() != expected_rtos.len() {
        return Err(Gr4CfwError::SizeMismatch {
            component: "repacked RTOS payload",
            expected: expected_rtos.len(),
            actual: new_rtos_slice.len(),
        });
    }
    if let Some(pos) = new_rtos_slice
        .iter()
        .zip(&expected_rtos)
        .position(|(a, b)| a != b)
    {
        return Err(Gr4CfwError::UnauthorizedRtosDiff {
            va: RTOS_LOAD_VA + pos as u32,
        });
    }
    drop(expected_rtos);

    // INITFS alignment, slram0 cap, PARTPARA fit, SquashFS 4.0 LZ4, and overlay closure.
    if !new_initfs_slice.len().is_multiple_of(INITFS_ALIGN_BYTES) {
        return Err(Gr4CfwError::UnalignedLength {
            component: "INITFS payload",
            actual: new_initfs_slice.len(),
            align: INITFS_ALIGN_BYTES,
        });
    }
    if new_initfs_slice.len() > INITFS_SLRAM0_MAX_LEN {
        return Err(Gr4CfwError::LimitExceeded {
            component: "INITFS payload (slram0)",
            actual: new_initfs_slice.len(),
            limit: INITFS_SLRAM0_MAX_LEN,
        });
    }
    let initfs_sectors = verify_partpara_fit(
        &stock.partpara,
        PARTPARA_INITFS_INDEX,
        new_initfs_slice.len(),
    )?;
    let initfs_sb = parse_squashfs_superblock(new_initfs_slice)?;
    if initfs_sb.flags != SQUASHFS_STOCK_FLAGS {
        return Err(Gr4CfwError::SquashfsInvalid(format!(
            "INITFS flags 0x{:04x} != expected 0x{SQUASHFS_STOCK_FLAGS:04x}",
            initfs_sb.flags
        )));
    }
    let stock_initfs = stock.require_partition(PartitionKind::InitFs)?;
    let fenced_firmware_files_verified = if patchset.initfs_overlays.is_empty() {
        if new_initfs_slice != stock_initfs {
            return Err(Gr4CfwError::SquashfsInvalid(
                "INITFS differs from stock v1.21 with empty initfs_overlays".to_owned(),
            ));
        }
        // `stock_initfs` is already pinned by `STOCK_V121_INITFS_SHA256`.
        GR4_WIFI_FENCED_FIRMWARE_FILES.len()
    } else {
        let mut expected_tree = parse_squashfs_lz4(stock_initfs)?;
        apply_initfs_overlays(&mut expected_tree, &patchset.initfs_overlays)?;
        let actual_tree = parse_squashfs_lz4(new_initfs_slice)?;
        if actual_tree.counts != expected_tree.counts || actual_tree.root != expected_tree.root {
            return Err(Gr4CfwError::SquashfsInvalid(
                "repacked INITFS tree does not match stock + declared overlays".to_owned(),
            ));
        }
        verify_fenced_firmware_tree(&actual_tree)?
    };
    let initfs_bytes_used = initfs_sb.bytes_used as usize;
    let initfs_bytes_used_sha256 = sha256_hex(&new_initfs_slice[..initfs_bytes_used]);

    // Literal DspFwUpdate::Update post-RES 2-step overshoot check.
    let dsp_walk = simulate_dsp_fw_update_walk(decoded)?;

    let repacked_sha256 = sha256_hex(repacked_packed);
    let repacked_unpacked_sha256 = sha256_hex(decoded);
    let shared_zero_flash_intact = !FLASH_INSTALL_ENABLED;

    let invariants = vec![
        InvariantCheck {
            id: InvariantId::I1,
            passed: true,
            summary: "11/11 fenced partitions byte-identical (0 diff bytes), RES last, no FDRVPARA, fw_type=2".to_owned(),
        },
        InvariantCheck {
            id: InvariantId::I2,
            passed: true,
            summary: "fw_type=2 drive-format table (0x53fe31e8) intact: B:/E:/F:/I:/M: preserved (0), PARTPARA unchanged".to_owned(),
        },
        InvariantCheck {
            id: InvariantId::I3,
            passed: true,
            summary: format!(
                "0 bytes touched in {} forbidden VA ranges (boot_mode 5/6/10 cone + 0x53183a70); version 0x{GR4_VERSION_WORD:08x} un-bumped",
                FORBIDDEN_RTOS_VA_RANGES.len()
            ),
        },
        InvariantCheck {
            id: InvariantId::I4,
            passed: true,
            summary: format!(
                "exact diff closure, 4/4 sum32==0 (no skip sentinels), comp_len < uncomp_len, ext0=0, packed<=64MiB, INITFS<=31MiB, post-RES={} steps",
                dsp_walk.post_res_steps.len()
            ),
        },
        InvariantCheck {
            id: InvariantId::I5,
            passed: true,
            summary: format!(
                "kill-switch LMA (0x5440cdf4..0x5440ce00) all-zero; CPU/SRIC/PMIC/thermal/lens/IBIS/FS fences intact; 0/{fenced_firmware_files_verified} lib/firmware/* touched; overlays flash-tool-free"
            ),
        },
        InvariantCheck {
            id: InvariantId::I6,
            passed: shared_zero_flash_intact,
            summary: format!(
                "bounded inputs, forbid(unsafe_code), ricoh_gr::FLASH_INSTALL_ENABLED={FLASH_INSTALL_ENABLED}, CFW_FLASH_STAGE_ENABLED={CFW_FLASH_STAGE_ENABLED}"
            ),
        },
    ];
    let all_passed = invariants.iter().all(|c| c.passed);

    Ok(SafetyAuditReport {
        patchset_label: patchset.label.clone(),
        all_passed,
        flash_stage_enabled: CFW_FLASH_STAGE_ENABLED,
        stock_packed_sha256: stock.packed_sha256.clone(),
        stock_unpacked_sha256: stock.unpacked_sha256.clone(),
        repacked_sha256,
        repacked_unpacked_sha256,
        version_word: GR4_VERSION_WORD,
        fw_type: CONTAINER_FW_TYPE,
        packed_len: repacked_packed.len(),
        comp_len: footer.comp_len,
        uncomp_len: footer.uncomp_len,
        pad_len: pad_slice.len(),
        outer_file_checksum: footer.file_checksum,
        inner_tail_checksum,
        cpu_checksum_be,
        sric_checksum_le,
        image1_peak_bytes,
        image1_free_bytes: IMAGE1_POOL_LEN - image1_peak_bytes,
        rtos_len: new_rtos_slice.len(),
        rtos_growth_bytes: layout.rtos_growth_bytes,
        rtos_sectors,
        rtos_changed_bytes,
        rtos_l1_mmu_sections_verified,
        initfs_len: new_initfs_slice.len(),
        initfs_sectors,
        initfs_bytes_used,
        initfs_bytes_used_sha256,
        initfs_slram0_free_bytes: INITFS_SLRAM0_MAX_LEN - new_initfs_slice.len(),
        initfs_inode_count: initfs_sb.inode_count,
        fenced_firmware_files_verified,
        relc_stats,
        dsp_walk,
        partitions: part_audits,
        invariants,
    })
}

/// Unpacks and audits a candidate repacked `fwdc248b.bin` against a
/// pre-verified stock `v1.21` image and declared [`PatchSet`].
pub fn audit_repacked_against_verified(
    stock: &VerifiedStockV121,
    repacked_packed: &[u8],
    patchset: &PatchSet,
) -> Result<SafetyAuditReport> {
    if repacked_packed.len() > MAX_PACKED_LEN {
        return Err(Gr4CfwError::LimitExceeded {
            component: "repacked fwdc248b.bin",
            actual: repacked_packed.len(),
            limit: MAX_PACKED_LEN,
        });
    }
    let footer = parse_container_footer(repacked_packed)
        .map_err(|e| Gr4CfwError::ContainerInvalid(e.to_string()))?;
    if footer.file_checksum == CHECKSUM_SKIP_SENTINEL_ONES {
        return Err(Gr4CfwError::ChecksumSkipSentinel {
            component: "outer packed file_checksum",
            value: footer.file_checksum,
        });
    }
    if footer.comp_len >= footer.uncomp_len {
        return Err(Gr4CfwError::RelcNotStrictlySmaller {
            comp_len: footer.comp_len,
            uncomp_len: footer.uncomp_len,
        });
    }
    let (_, _, decoded, _) = unpack_container(repacked_packed)
        .map_err(|e| Gr4CfwError::ContainerInvalid(e.to_string()))?;
    audit_repacked_with_decoded(stock, repacked_packed, &decoded, patchset)
}

/// Verifies `stock_packed` and audits `repacked_packed` against `patchset`.
pub fn audit_repacked_v121(
    stock_packed: &[u8],
    repacked_packed: &[u8],
    patchset: &PatchSet,
) -> Result<SafetyAuditReport> {
    let stock = verify_stock_v121(stock_packed)?;
    audit_repacked_against_verified(&stock, repacked_packed, patchset)
}

// ---------------------------------------------------------------------------
// G1-G8 mandatory pre-flight gate evaluator
// ---------------------------------------------------------------------------

/// Mandatory pre-flight gate identifier (`G1`–`G8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GateId {
    G1,
    G2,
    G3,
    G4,
    G5,
    G6,
    G7,
    G8,
}

/// Outcome of one `G1`–`G8` pre-flight gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateCheck {
    pub id: GateId,
    pub passed: bool,
    pub detail: String,
}

/// Inputs evaluated by [`evaluate_preflight_gates`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightInput {
    pub audit: Option<SafetyAuditReport>,
    pub live_model_id: Option<u16>,
    pub live_version_word: Option<u32>,
    pub live_build_revision: Option<u32>,
    pub user_confirmed_model: bool,
    pub tier0_ram_trial_passed: bool,
    pub silicon_relc_decoded_sha256: Option<String>,
    pub tier1_backup_verified: bool,
    pub sd_readback_sha256: Option<String>,
    pub battery_percent: u8,
    pub sd_free_bytes: u64,
    pub power_loss_risk_acknowledged: bool,
    pub cold_emulation_passed: bool,
    pub sd_root_entries: Vec<SdRootEntry>,
    pub sd_has_enable_cfg: bool,
}

/// Result of evaluating all 8 mandatory pre-flight gates (`G1`–`G8`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightReport {
    pub gates: Vec<GateCheck>,
    pub all_gates_passed: bool,
    pub flash_stage_enabled: bool,
    /// `true` only when `all_gates_passed && CFW_FLASH_STAGE_ENABLED`.
    pub can_stage_flash: bool,
}

/// Evaluates all 8 mandatory pre-flight gates (`G1`–`G8`) fail-closed.
pub fn evaluate_preflight_gates(input: &PreflightInput) -> PreflightReport {
    let audit = input.audit.as_ref();

    let g1_ok = audit.is_some_and(|a| {
        a.stock_packed_sha256 == STOCK_V121_PACKED_SHA256
            && a.stock_unpacked_sha256 == STOCK_V121_UNPACKED_SHA256
    });
    let g2_model_ok = matches!(input.live_model_id, Some(GR4_MODEL_ID | MODEL_ID_GR4_HDF));
    let g2_ok = g2_model_ok
        && input.live_version_word == Some(GR4_VERSION_WORD)
        && input.live_build_revision == Some(GR4_BUILD_REVISION)
        && input.user_confirmed_model;
    let g3_ok = input.tier0_ram_trial_passed
        && audit.is_some_and(|a| {
            input.silicon_relc_decoded_sha256.as_deref()
                == Some(a.repacked_unpacked_sha256.as_str())
        });
    let g4_ok = input.tier1_backup_verified;
    let g5_ok = audit.is_some_and(|a| {
        a.all_passed
            && a.invariants.len() == 6
            && a.invariants.iter().all(|c| c.passed)
            && a.partitions.len() == STOCK_V121_PARTITIONS.len()
            && a.fw_type == CONTAINER_FW_TYPE
            && a.version_word == GR4_VERSION_WORD
            && a.initfs_len <= INITFS_SLRAM0_MAX_LEN
            && a.rtos_len <= RTOS_MAX_LEN
            && a.fenced_firmware_files_verified == GR4_WIFI_FENCED_FIRMWARE_FILES.len()
            && a.dsp_walk.clean_exit
            && a.dsp_walk.post_res_steps.len() == POST_RES_EXPECTED_STEPS
            && a.partitions.iter().filter(|p| p.fenced).count() == 11
            && a.partitions
                .iter()
                .filter(|p| p.fenced)
                .all(|p| p.diff_bytes == 0)
    });
    let g6_ok = audit.is_some_and(|a| {
        a.comp_len < a.uncomp_len
            && a.packed_len <= MAX_PACKED_LEN
            && a.outer_file_checksum != CHECKSUM_SKIP_SENTINEL_ONES
            && a.inner_tail_checksum != CHECKSUM_SKIP_SENTINEL_ZERO
            && a.inner_tail_checksum != CHECKSUM_SKIP_SENTINEL_ONES
            && a.relc_stats.ext_zero_count == 0
            && a.relc_stats.raw_0x8000_count == 0
            && a.relc_stats.missing_eob_count == 0
            && a.relc_stats.nonzero_trailing_flag_bits == 0
            && input.sd_readback_sha256.as_deref() == Some(a.repacked_sha256.as_str())
    });
    let g7_ok = input.battery_percent >= MIN_INSTALL_BATTERY_PERCENT
        && input.sd_free_bytes >= MIN_SD_FREE_BYTES
        && input.power_loss_risk_acknowledged;
    let sd_blockers = check_initial_flash_sd_clean(&input.sd_root_entries, input.sd_has_enable_cfg);
    let g8_ok = input.cold_emulation_passed && sd_blockers.is_empty();

    let gates = vec![
        GateCheck {
            id: GateId::G1,
            passed: g1_ok,
            detail: if g1_ok {
                "pinned stock GR IV v1.21 packed & unpacked SHA-256 verified".to_owned()
            } else {
                "missing or mismatched stock GR IV v1.21 audit".to_owned()
            },
        },
        GateCheck {
            id: GateId::G2,
            passed: g2_ok,
            detail: if g2_ok {
                "live GR IV / GR IV HDF v1.21.10.12 (0x237a47c2) confirmed".to_owned()
            } else if input.live_model_id == Some(MODEL_ID_GR4_MONOCHROME) {
                "GR IV Monochrome (0x0289) is not pinned for this build".to_owned()
            } else {
                "live camera model/version/build-revision/confirmation missing or mismatched"
                    .to_owned()
            },
        },
        GateCheck {
            id: GateId::G3,
            passed: g3_ok,
            detail: if g3_ok {
                "Tier-0 RAM trial and silicon SYS_relc decoded SHA-256 match".to_owned()
            } else {
                "Tier-0 RAM trial or silicon SYS_relc SHA-256 verification missing".to_owned()
            },
        },
        GateCheck {
            id: GateId::G4,
            passed: g4_ok,
            detail: if g4_ok {
                "Tier-1 off-camera backup ZIP verified".to_owned()
            } else {
                "Tier-1 off-camera backup ZIP not verified".to_owned()
            },
        },
        GateCheck {
            id: GateId::G5,
            passed: g5_ok,
            detail: if g5_ok {
                "I1-I6 diff, fence, recovery-cone, and post-RES audit passed".to_owned()
            } else {
                "I1-I6 safety audit missing or failed".to_owned()
            },
        },
        GateCheck {
            id: GateId::G6,
            passed: g6_ok,
            detail: if g6_ok {
                "checksums, RELC round-trip, and microSD read-back SHA-256 match".to_owned()
            } else {
                "checksum/RELC invariant or microSD read-back SHA-256 mismatch".to_owned()
            },
        },
        GateCheck {
            id: GateId::G7,
            passed: g7_ok,
            detail: if g7_ok {
                format!(
                    "battery {}% >= {MIN_INSTALL_BATTERY_PERCENT}%, SD free {} B >= {MIN_SD_FREE_BYTES} B, risk acknowledged",
                    input.battery_percent, input.sd_free_bytes
                )
            } else {
                format!(
                    "requires battery >= {MIN_INSTALL_BATTERY_PERCENT}% (got {}%), SD free >= {MIN_SD_FREE_BYTES} B (got {} B), and power-loss acknowledgement",
                    input.battery_percent, input.sd_free_bytes
                )
            },
        },
        GateCheck {
            id: GateId::G8,
            passed: g8_ok,
            detail: if g8_ok {
                "cold-emulation green and initial-flash microSD root clean".to_owned()
            } else if !input.cold_emulation_passed {
                "cold-emulation gate has not passed".to_owned()
            } else {
                sd_blockers.join("; ")
            },
        },
    ];
    let all_gates_passed = gates.iter().all(|g| g.passed);
    PreflightReport {
        gates,
        all_gates_passed,
        flash_stage_enabled: CFW_FLASH_STAGE_ENABLED,
        can_stage_flash: all_gates_passed && CFW_FLASH_STAGE_ENABLED,
    }
}

/// Non-bypassable compile-time guard for staging a flashable `FWDC248B.BIN`.
/// Always returns [`Gr4CfwError::FlashStageDisabled`] while
/// [`CFW_FLASH_STAGE_ENABLED`] is `false`.
pub fn require_cfw_flash_stage_enabled() -> Result<()> {
    if CFW_FLASH_STAGE_ENABLED {
        Ok(())
    } else {
        Err(Gr4CfwError::FlashStageDisabled)
    }
}
