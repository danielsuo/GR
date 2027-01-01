//! Unified 4-pillar Ricoh GR IV (`ricoh-gr-iv`, `KB636`) `v1.21-gr4.1`
//! clean-room custom-firmware patch assembler, `GR4AFP1` deterministic AF
//! artifact bundle codec, inspectable zero-Ricoh-byte `.patch.json` manifest
//! export/verify, verified stock `v1.21` backup ZIP & one-step stock restore,
//! and build-receipt generator.
//!
//! Shared identically between native `cli/ricoh-gr-iv` and browser
//! `wasm/ricoh-gr-iv` (`wasm32-unknown-unknown`) so both produce the exact same
//! byte-for-byte deterministic patched `fwdc248b.bin` SHA-256.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero proprietary Ricoh firmware bytes,
//! zero embedded raw binary blobs, and zero mutation of `crate::targets::ricoh_gr`
//! (`FLASH_INSTALL_ENABLED = false`).

use super::constants::{
    CFW_FLASH_STAGE_ENABLED, GR4_BUILD_REVISION, GR4_MODEL_ID, GR4_PACKED_FILENAME,
    GR4_VERSION_TUPLE, GR4_VERSION_WORD, INITFS_SLRAM0_MAX_LEN, RTOS_CAVE_A_END_VA,
    RTOS_CAVE_A_START_VA, RTOS_CAVE_B_END_VA, RTOS_CAVE_B_START_VA, RTOS_MAX_LEN,
    RTOS_RO_EXT_BUDGET_END_VA, STOCK_V121_PACKED_LEN, STOCK_V121_PACKED_SHA256,
    STOCK_V121_PARTITIONS, STOCK_V121_UNPACKED_LEN, STOCK_V121_UNPACKED_SHA256, STOCK_V121_ZIP_LEN,
    STOCK_V121_ZIP_SHA256,
};
use super::error::{Gr4CfwError, Result};
use super::killswitch::{
    build_enable_sd_stage, CameraDrive, EnableConfig, ENABLE_CFG_REL_PATH, ENABLE_README_REL_PATH,
    ENABLE_SD_DIR,
};
use super::patchset::{InitfsOverlay, PatchPillar, PatchSet, RtosCaveBlob, RtosHunk};
use super::repack::repack_and_verify_from_verified;
use super::safety::{
    audit_repacked_against_verified, evaluate_preflight_gates, require_cfw_flash_stage_enabled,
    verify_fenced_firmware_tree, verify_stock_v121, PartitionAuditEntry, PreflightInput,
    PreflightReport, SafetyAuditReport, VerifiedStockV121,
};
use super::squashfs::{parse_squashfs_lz4, SquashfsNodeKind, SquashfsTree};
use crate::targets::ricoh_gr::{
    parse_container_header, sha256_hex, PartitionKind, CONTAINER_FOOTER_LEN, CONTAINER_FW_TYPE,
    CONTAINER_HEADER_LEN, FLASH_INSTALL_ENABLED, MAX_PACKED_LEN, MIN_INSTALL_BATTERY_PERCENT,
    MIN_SD_FREE_BYTES, MODEL_ID_GR4_HDF, MODEL_ID_GR4_MONOCHROME, RTOS_LOAD_VA,
};
use crate::zip::{extract_zip_entry, list_zip_entries, looks_like_zip, write_store_zip};
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use gr_fw_hooks::targets::ricoh_gr4_cfw_af::{self as af_hook, Gr4AfHunkTier, GR4_CFW_AF_HUNKS};
use gr_fw_hooks::targets::ricoh_gr4_cfw_batt::{
    self as batt, BattInitfsOptions, BattTier, ElfPatchSite, BLED_POLL_SITES, ECO_BLED_PATH,
    ECO_NETMGRD_PATH, ECO_SYSMGRD_BLE_PATH, ECO_SYSMGRD_BOTH_PATH, ECO_SYSMGRD_POLL_PATH,
    ECO_WEBAPID_PATH, GR4_BATT_CAVE_BYTES, GR4_BATT_CAVE_SHA256, GR4_BATT_HUNKS,
    GR4_BATT_RO_EXT_VA, LAZY_IW612_HELPER_PATH, NETMGRD_POLL_SITES, SYSMGRD_BLE_ADV_SITES,
    SYSMGRD_POLL_SITES, WEBAPID_POLL_SITES,
};
use gr_fw_hooks::targets::ricoh_gr4_cfw_gate::{
    self as gate, GR4_BOOT_GATE_CAVE_BYTES, GR4_BOOT_GATE_CAVE_SHA256, GR4_BOOT_GATE_HUNKS,
    GR4_BOOT_GATE_RO_EXT_VA, GR4_RECOVERY_VENEERS_BYTES, GR4_RECOVERY_VENEERS_SHA256,
    GR4_RECOVERY_VENEERS_VA,
};
use gr_fw_hooks::targets::ricoh_gr4_cfw_ui::{
    self as ui, UiTier, GR4_UI_CAVE_BYTES, GR4_UI_CAVE_SHA256, GR4_UI_CAVE_VA, GR4_UI_HUNKS,
};
use gr_fw_hooks::targets::ricoh_gr4_cfw_wifi::{
    self as wifi, WifiInitfsOptions, WifiTier, GR4_WIFI_CAVE_BYTES, GR4_WIFI_CAVE_SHA256,
    GR4_WIFI_FENCED_FIRMWARE_FILES, GR4_WIFI_HUNKS, GR4_WIFI_LIB_SH, GR4_WIFI_RO_EXT_VA,
    LIBGR4_WIFI_SOCK_BYTES, LIBGR4_WIFI_SOCK_SHA256, WEBAPID_KEEPALIVE_SITES, WIFI_HELPER_PATH,
    WIFI_SOCK_SHIM_PATH, WIFI_WEBAPID_PATH,
};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;

/// Canonical Apotelyt-style `<manufacturer>-<model>` camera slug.
pub const CAMERA_SLUG: &str = "ricoh-gr-iv";
/// Human-readable camera display name.
pub const CAMERA_DISPLAY_NAME: &str = "Ricoh GR IV";
/// Release revision identifier.
pub const RELEASE_VERSION: &str = "v1.21-gr4.5";
/// Release date (ISO-8601, Pacific calendar date).
pub const RELEASE_DATE: &str = "2027-01-01";
/// Canonical `INITFS` pillar composition order.
pub const INITFS_COMPOSITION_ORDER: [&str; 4] = ["ui", "batt", "af", "wifi"];
/// Schema identifier for [`CleanRoomPatchBundle`].
pub const PATCH_BUNDLE_SCHEMA: &str = "libimg.camera.patch-bundle/v1";
/// Schema identifier for [`ReleaseBuildReceipt`].
pub const BUILD_RECEIPT_SCHEMA: &str = "libimg.camera.build-receipt/v1";
/// Schema identifier for the verified stock backup ZIP manifest.
pub const BACKUP_MANIFEST_SCHEMA: &str = "libimg.camera.stock-backup/v1";
/// Standard filename for the exported clean-room patch manifest.
pub const PATCH_BUNDLE_FILENAME: &str = "ricoh-gr-iv-v1.21-gr4.5.patch.json";
/// Standard filename for the JSON build receipt.
pub const BUILD_RECEIPT_FILENAME: &str = "ricoh-gr-iv-v1.21-gr4.5.receipt.json";
/// Standard filename for the verified stock `v1.21` backup ZIP.
pub const STOCK_BACKUP_ZIP_FILENAME: &str = "ricoh-gr-iv-v1.21-stock-backup.zip";
/// Standard filename for the pinned clean-room AF artifact bundle.
pub const AFPACK_FILENAME: &str = "ricoh-gr-iv-v1.21-gr4.1.afpack";
/// Repo-relative path to the pinned clean-room AF artifact bundle.
pub const AFPACK_REPO_REL_PATH: &str =
    "fw/src/targets/ricoh-gr-iv/artifacts/ricoh-gr-iv-v1.21-gr4.1.afpack";
/// Standard filename for the self-trained `PersonHead-Nano` v1 Q7 weights.
pub const AF_WEIGHTS_FILENAME: &str = "person_head_nano_v1.q7";
/// Repo-relative path to the self-trained `PersonHead-Nano` v1 Q7 weights.
pub const AF_WEIGHTS_REPO_REL_PATH: &str = "af/vision/weights/person_head_nano_v1.q7";

/// Relative `INITFS` install paths for Pillar 1 Core 3 AF artifacts.
pub const AF_CAMD_INITFS_PATH: &str = "usr/bin/af-camd";
pub const AF_WEIGHTS_INITFS_PATH: &str = "usr/share/gr4-cfw/person_head_nano_v1.q7";
pub const AF_LAUNCHER_INITFS_PATH: &str = "usr/bin/gr4-af-camd-start.sh";

/// `GR4AFP1` binary container framing constants.
pub const AFPACK_MAGIC: &[u8; 8] = b"GR4AFP1\0";
pub const AFPACK_FORMAT_VERSION: u32 = 1;
pub const AFPACK_ENTRY_COUNT: usize = 4;
pub const AFPACK_ENTRY_NAMES: [&str; AFPACK_ENTRY_COUNT] =
    ["cave_b", "cave_a", "af_ro_ext", "af-camd"];
/// Hard ceiling for the compressed `.afpack` container (1 MiB).
pub const AFPACK_MAX_BYTES: usize = 1024 * 1024;
/// Hard ceiling for decompressed `af-camd` (4 MiB).
pub const AF_CAMD_MAX_BYTES: usize = 4 * 1024 * 1024;
/// `AF_RO_EXT` base VA, exact flat size, and tail magic (`"G4AF"` LE).
pub const AF_RO_EXT_VA: u32 = 0x5441_0000;
pub const AF_RO_EXT_LEN: usize = 0x0003_0000;
pub const AF_RO_EXT_TAIL_MAGIC: u32 = 0x4641_3447;
/// Magic prefix for self-trained `PersonHead-Nano` v1 `.q7` weights.
pub const AF_WEIGHTS_MAGIC: &[u8; 6] = b"GRPHQ7";

/// Pinned self-trained `PersonHead-Nano` v1 Q7 weights size and SHA-256
/// (matches `af/vision/weights/weights_meta.json`).
pub const PINNED_AF_WEIGHTS_LEN: usize = 108_456;
pub const PINNED_AF_WEIGHTS_SHA256: &str =
    "ac8aaf2a651fbbc3c14522e64a8090656e46408de1f3b36d5504875f4d9d4754";

/// Pinned clean-room `v1.21-gr4.5` AF artifact bundle digests
/// (matches `artifacts/artifacts_meta.json`, built by `scripts/build_gr4_cfw_afpack.py`).
pub const PINNED_AFPACK_LEN: usize = 675_830;
pub const PINNED_AFPACK_SHA256: &str =
    "063ba1b3e507f3be72bfcb31bba85c6ea2cb43e59073461a8fac50ae7aa5dfff";
pub const PINNED_AF_CAVE_B_LEN: usize = 4_414;
pub const PINNED_AF_CAVE_B_SHA256: &str =
    "072e42b40bb23ae342cdee9514140a427903b298960034fbd231c7834101c564";
pub const PINNED_AF_CAVE_A_LEN: usize = 7_088;
pub const PINNED_AF_CAVE_A_SHA256: &str =
    "474409383e919da9d52f94fb5192e5c599030b561be9e5f42f05b1286e6db011";
pub const PINNED_AF_RO_EXT_SHA256: &str =
    "b456fb28153c540d71f794ce1e58a03aa5d9772dc79c19181899b4d15b3a3db0";
pub const PINNED_AF_CAMD_LEN: usize = 976_420;
pub const PINNED_AF_CAMD_SHA256: &str =
    "31384f9b62b6f68e8e9d94ba9c90a497c5a43530daafa81e2163dfb5ce9fd528";

/// Pinned deterministic `v1.21-gr4.5` patched `fwdc248b.bin` size and digests.
pub const PINNED_RELEASE_V1_PATCHED_LEN: usize = 41_267_656;
pub const PINNED_RELEASE_V1_PATCHED_SHA256: &str =
    "44bcdfa1b7abdc4482096eae3af2675b6719f2b121d6ccf78db64996f8ffb176";
pub const PINNED_RELEASE_V1_UNPACKED_LEN: usize = 70_799_588;
pub const PINNED_RELEASE_V1_UNPACKED_SHA256: &str =
    "c768132fd7ad2a09848008f6b7a81644e02003fcaba6830a21ebf184adfcb3b5";

/// Expected total disjoint 4-byte `A7RTOS` hook hunks in `v1.21-gr4.5`
/// (`2` boot_gate [BG-01 + BG-02 Camera Information badge] + `23` AF + `22` UI + `11` BATT + `4` WIFI = `62`).
pub const EXPECTED_RELEASE_V1_HUNK_COUNT: usize = 62;

/// Expected number of clean-room `A7RTOS` cave blobs in `v1.21-gr4.5`
/// (`cave_b`, `cave_a`, `recovery_veneers`, `boot_gate`, `af_ro_ext`, `instant_ui`, `battery`, `wifi`).
pub const EXPECTED_RELEASE_V1_CAVE_COUNT: usize = 8;

/// Clean-room Core 3 Linux conditional `af-camd` launcher script.
pub const AF_CAMD_LAUNCHER_SH: &str =
    include_str!("../../../hooks/ricoh-gr-iv/af/af_camd_rc_local.sh");

/// Full versioned Markdown changelog from `changelogs/ricoh-gr-iv.md`.
pub const RELEASE_CHANGELOG_MD: &str = include_str!("../../../../changelogs/ricoh-gr-iv.md");

/// Pinned zero-Ricoh-byte `ricoh-gr-iv-v1.21-gr4.5.patch.json` manifest.
pub const PINNED_PATCH_BUNDLE_JSON: &str =
    include_str!("artifacts/ricoh-gr-iv-v1.21-gr4.5.patch.json");

/// Parses and verifies the embedded pinned [`CleanRoomPatchBundle`] without
/// requiring a local copy of stock `fwdc248b.bin`.
pub fn pinned_patch_bundle() -> Result<CleanRoomPatchBundle> {
    if PINNED_PATCH_BUNDLE_JSON.is_empty() {
        return Err(Gr4CfwError::PatchSetInvalid(
            "pinned v1.21-gr4.5 patch bundle is not yet stamped".to_owned(),
        ));
    }
    let bundle: CleanRoomPatchBundle = serde_json::from_str(PINNED_PATCH_BUNDLE_JSON)
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("parse pinned patch bundle: {e}")))?;
    verify_patch_bundle(&bundle)?;
    Ok(bundle)
}

/// Concise per-pillar changelog summary stamped into `GR/README.txt` and JSON
/// build receipts.
pub const RELEASE_CHANGELOG_SUMMARY: &str = "\
Changelog summary — v1.21-gr4.5 (2027-01-01, P0 AF-C deadlock/micro-hunt fix + Ver.1.21-gr4.5 Camera Information badge):
- Autofocus P0 Lockup & Micro-Hunt Fix (af=1, 23 hunks + Core 3 af-camd):
  eliminates real-silicon AF-C hand-in/out hard lockup and barrel-retract wedge
  (P09 WobbleStep always runs stock so CafProcess_EventLoop never deadlocks on
  EventFlag mask 0x02 / blocks Power-Off StopReq; P12/P13/P14 active non-pre-S1
  moves incl. WobbleObj_Move and CafProcess::FailReturn never reject with
  return 1, pacing pps on duty_over instead; P12 forwards a4 verbatim so
  [lfc+0x1e8]==[alc+0x18] without ~16,000-pulse PeakReturn drift; P10 writes
  *r3=*a4=0 on suppression + 2-frame upward-FV settle ratchet eliminating
  post-lock micro-hunt; P07 keeps stock backlash compensation and resets
  afc_hold_latched on state 128; P05/P06 guarded StopScan & unconditional scan
  reset; P15/P16/P17 LFC/coil-phase parity). [emulation-verified]
- Clean On-Camera Version Badge (BG-02 @ 0x531feaf4, MENU -> Setup -> Camera Information):
  shows 'Ver.1.21-gr4.5' when armed with 0 faults (zero pillar letters),
  'gr4.5 F<8-hex>' if any sticky fault bit tripped, or 'gr4.5 OFF[:<code>]'
  when disarmed; numeric DSP version remains untouched at 1.21.10.12 for
  one-step stock v1.21 restore.
- Non-blocking Post-Spawn Boot Gate (BG-01 @ 0x53aa3a54, sole caller 0x53aa2390):
  runs AFTER SYS/lens, APP/UI, FE/LiveView/AF, BE, sound preload, Phase 19/20,
  and boot-complete EventFlag::Set launch in parallel (0 ms UI launch delay);
  strictly unreachable in recovery/updater modes {5,6,7,8,10}; tear-free atomic
  CFW_KILLSW + Core 3 G4LX publication.
- Instant UI On (instant_ui=1, 22 hunks, 1,120 B cave + INITFS): early HUD
  overlap with lens/sensor readiness, fast DISPOFF/DISPON wake (~133.3 ms @
  60 Hz), skips 1,000 ms normal goodbye hold (error warnings & 5-way flush
  intact), 6,000->5 ms welcome splash, zero slide animations, faster inputs &
  G4LX+complement-guard Linux boot/shutdown (0 /dev/mem writes on Stage-0). [binary-verified]
- Battery Life (battery=1, 11 hunks, 916 B cave + INITFS): fixes +-0.5 deg IMU
  MonPS deadband & ExitMonPS-during-Sleep bugs, 3 s MonPS / 13 nt dim / 10 s
  sleep cap / 20 s deep-sleep demote, lazy webapid & IW612 load (stock sync
  rc.local ordering preserved when disabled), side-by-side 500 ms eco daemons.
  Stock 3-core SMP IDLE and printf are 100% unmodified (BT-T2-01/02 removed).
  Projected DB-120 gains [datasheet-estimate, pending on-camera measurement].
- Wi-Fi & GR World (wifi=1, 4 hunks, 676 B cave + 3,372 B RTLD_NEXT shim + INITFS):
  16-bug camera-side pack for stock GR World (hostapd state=ENABLED, locked
  start/stop/ble/IW612, /tmp/wlan_mode pre-create, WPA2/WPA3 transition & ch165
  fixes, 9->99 DHCP IPs with RAM lease file, dlsym(RTLD_NEXT) TCP-only shim
  scoped strictly to webapid via run_app /bin/busybox env, 14 sysctls, 5->15 s
  webapid keep-alive, handoff sleep/APO guard). 0/25 lib/firmware/* touched.
- Safety, Recovery & On-Camera Status (boot_gate, 2 hunks BG-01 + BG-02, 2,708 B
  cave + 576 B in-stock-span recovery veneers at 0x53003db0): 11/13 partitions
  0-byte diff, 0/68 forbidden VA ranges touched, 0/25 lib/firmware/* touched,
  numeric version un-bumped at 1.21.10.12 (1-step stock v1.21 restore preserved),
  MENU->Setup->Camera Information displays live 'Ver.1.21-gr4.5' / 'gr4.5 F<8-hex>' / 'gr4.5 OFF:<code>'
  badge, bounded 1,000 ms SD mount wait in parallel with UI when card present (0 ms when absent),
  in-firmware hardware model-ID gate (0x027c GR IV / 0x028a HDF only; 0x0289
  Monochrome blocked), zero-write Stage-0 dry-run default (enable=0), Mode-6
  recovery independent of appended RTOS tail, stock-matched 32 KiB RELC block 0.";

/// Raw, unpinned entries decoded from a `GR4AFP1` container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedAfPack {
    pub cave_b: Vec<u8>,
    pub cave_a: Vec<u8>,
    pub af_ro_ext: Vec<u8>,
    pub af_camd: Vec<u8>,
}

/// SHA-256-verified clean-room Pillar 1 AF release artifacts required to
/// assemble `v1.21-gr4.1` identically on native hosts and `wasm32`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AfReleaseBundle {
    pub afpack_len: usize,
    pub afpack_sha256: String,
    pub cave_b: Vec<u8>,
    pub cave_a: Vec<u8>,
    pub af_ro_ext: Vec<u8>,
    pub af_camd: Vec<u8>,
    pub weights_q7: Vec<u8>,
}

fn rd_u32_le(buf: &[u8], off: usize) -> Result<u32> {
    let slice = buf
        .get(off..off + 4)
        .ok_or_else(|| Gr4CfwError::ContainerInvalid("truncated GR4AFP1 header".to_owned()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn afpack_entry_max_len(name: &str) -> Result<usize> {
    match name {
        "cave_b" => Ok((RTOS_CAVE_B_END_VA - RTOS_CAVE_B_START_VA) as usize),
        "cave_a" => Ok((RTOS_CAVE_A_END_VA - RTOS_CAVE_A_START_VA) as usize),
        "af_ro_ext" => Ok(AF_RO_EXT_LEN),
        "af-camd" => Ok(AF_CAMD_MAX_BYTES),
        other => Err(Gr4CfwError::ContainerInvalid(format!(
            "unexpected GR4AFP1 entry `{other}`"
        ))),
    }
}

fn validate_af_ro_ext(bytes: &[u8]) -> Result<()> {
    if bytes.len() != AF_RO_EXT_LEN {
        return Err(Gr4CfwError::SizeMismatch {
            component: "AF_RO_EXT",
            expected: AF_RO_EXT_LEN,
            actual: bytes.len(),
        });
    }
    let magic = rd_u32_le(bytes, AF_RO_EXT_LEN - 8)?;
    if magic != AF_RO_EXT_TAIL_MAGIC {
        return Err(Gr4CfwError::ContainerInvalid(format!(
            "AF_RO_EXT tail magic 0x{magic:08x} != expected 0x{AF_RO_EXT_TAIL_MAGIC:08x}"
        )));
    }
    let expected_crc = rd_u32_le(bytes, AF_RO_EXT_LEN - 4)?;
    let actual_crc = crc32fast::hash(&bytes[..AF_RO_EXT_LEN - 4]);
    if actual_crc != expected_crc {
        return Err(Gr4CfwError::ChecksumMismatch {
            component: "AF_RO_EXT tail CRC-32",
            expected: expected_crc,
            actual: actual_crc,
        });
    }
    Ok(())
}

fn validate_af_camd_elf(bytes: &[u8]) -> Result<()> {
    // Minimal ELF32 LE ARM executable header check (e_ident + e_type + e_machine).
    if bytes.len() < 52 || &bytes[..4] != b"\x7fELF" {
        return Err(Gr4CfwError::ContainerInvalid(
            "af-camd is not a valid ELF binary".to_owned(),
        ));
    }
    if bytes[4] != 1 || bytes[5] != 1 {
        return Err(Gr4CfwError::ContainerInvalid(
            "af-camd must be ELF32 little-endian".to_owned(),
        ));
    }
    let e_type = u16::from_le_bytes([bytes[16], bytes[17]]);
    let e_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    if !matches!(e_type, 2 | 3) || e_machine != 40 {
        return Err(Gr4CfwError::ContainerInvalid(format!(
            "af-camd ELF header mismatch (e_type={e_type}, e_machine={e_machine}, expected EM_ARM=40)"
        )));
    }
    Ok(())
}

/// Encodes the four clean-room Pillar 1 AF artifacts into a deterministic
/// zlib-compressed `GR4AFP1` container.
pub fn encode_afpack(
    cave_b: &[u8],
    cave_a: &[u8],
    af_ro_ext: &[u8],
    af_camd: &[u8],
) -> Result<Vec<u8>> {
    validate_af_ro_ext(af_ro_ext)?;
    validate_af_camd_elf(af_camd)?;
    let entries: [(&str, &[u8]); AFPACK_ENTRY_COUNT] = [
        ("cave_b", cave_b),
        ("cave_a", cave_a),
        ("af_ro_ext", af_ro_ext),
        ("af-camd", af_camd),
    ];
    let mut out = Vec::with_capacity(16);
    out.extend_from_slice(AFPACK_MAGIC);
    out.extend_from_slice(&AFPACK_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&(AFPACK_ENTRY_COUNT as u32).to_le_bytes());
    for (name, raw) in entries {
        let max_len = afpack_entry_max_len(name)?;
        if raw.is_empty() {
            return Err(Gr4CfwError::ContainerInvalid(format!(
                "GR4AFP1 entry `{name}` must be non-empty"
            )));
        }
        if raw.len() > max_len {
            return Err(Gr4CfwError::LimitExceeded {
                component: "GR4AFP1 entry",
                actual: raw.len(),
                limit: max_len,
            });
        }
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::best());
        enc.write_all(raw)
            .map_err(|e| Gr4CfwError::io("compress GR4AFP1 entry", e))?;
        let comp = enc
            .finish()
            .map_err(|e| Gr4CfwError::io("finish GR4AFP1 zlib stream", e))?;
        let digest = hex::decode(sha256_hex(raw)).map_err(|e| {
            Gr4CfwError::ContainerInvalid(format!("internal SHA-256 decode error: {e}"))
        })?;
        let name_len = u8::try_from(name.len())
            .map_err(|_| Gr4CfwError::ContainerInvalid("GR4AFP1 entry name too long".to_owned()))?;
        let raw_len = u32::try_from(raw.len())
            .map_err(|_| Gr4CfwError::ContainerInvalid("GR4AFP1 raw_len overflow".to_owned()))?;
        let comp_len = u32::try_from(comp.len())
            .map_err(|_| Gr4CfwError::ContainerInvalid("GR4AFP1 comp_len overflow".to_owned()))?;
        out.push(name_len);
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&comp_len.to_le_bytes());
        out.extend_from_slice(&digest);
        out.extend_from_slice(&comp);
    }
    if out.len() > AFPACK_MAX_BYTES {
        return Err(Gr4CfwError::LimitExceeded {
            component: "GR4AFP1 bundle",
            actual: out.len(),
            limit: AFPACK_MAX_BYTES,
        });
    }
    Ok(out)
}

/// Decodes and structurally verifies a `GR4AFP1` container (magic, version,
/// canonical entry order, bounded zlib decompression, per-entry SHA-256,
/// `AF_RO_EXT` tail magic/CRC-32, `af-camd` ELF32 ARM header, and zero trailing
/// bytes). Does not check the `v1.21-gr4.1` release SHA-256 pins; callers
/// building `v1.21-gr4.1` must use [`AfReleaseBundle::from_afpack_and_weights`].
pub fn decode_afpack_checked(bytes: &[u8]) -> Result<DecodedAfPack> {
    if bytes.len() > AFPACK_MAX_BYTES {
        return Err(Gr4CfwError::LimitExceeded {
            component: "GR4AFP1 bundle",
            actual: bytes.len(),
            limit: AFPACK_MAX_BYTES,
        });
    }
    if bytes.len() < 16 || &bytes[..8] != AFPACK_MAGIC {
        return Err(Gr4CfwError::ContainerInvalid(
            "missing GR4AFP1 magic header".to_owned(),
        ));
    }
    let version = rd_u32_le(bytes, 8)?;
    if version != AFPACK_FORMAT_VERSION {
        return Err(Gr4CfwError::ContainerInvalid(format!(
            "unsupported GR4AFP1 version {version} (expected {AFPACK_FORMAT_VERSION})"
        )));
    }
    let count = rd_u32_le(bytes, 12)? as usize;
    if count != AFPACK_ENTRY_COUNT {
        return Err(Gr4CfwError::ContainerInvalid(format!(
            "GR4AFP1 entry count {count} != expected {AFPACK_ENTRY_COUNT}"
        )));
    }

    let mut pos = 16usize;
    let mut decoded: Vec<Vec<u8>> = Vec::with_capacity(AFPACK_ENTRY_COUNT);
    for &expected_name in &AFPACK_ENTRY_NAMES {
        let &name_len_b = bytes.get(pos).ok_or_else(|| {
            Gr4CfwError::ContainerInvalid("truncated GR4AFP1 entry name length".to_owned())
        })?;
        pos += 1;
        let name_len = usize::from(name_len_b);
        let name_bytes = bytes.get(pos..pos + name_len).ok_or_else(|| {
            Gr4CfwError::ContainerInvalid("truncated GR4AFP1 entry name".to_owned())
        })?;
        pos += name_len;
        let name = std::str::from_utf8(name_bytes).map_err(|_| {
            Gr4CfwError::ContainerInvalid("non-UTF-8 GR4AFP1 entry name".to_owned())
        })?;
        if name != expected_name {
            return Err(Gr4CfwError::ContainerInvalid(format!(
                "GR4AFP1 entry order mismatch: got `{name}`, expected `{expected_name}`"
            )));
        }
        let raw_len = rd_u32_le(bytes, pos)? as usize;
        let comp_len = rd_u32_le(bytes, pos + 4)? as usize;
        pos += 8;
        let digest_bytes = bytes.get(pos..pos + 32).ok_or_else(|| {
            Gr4CfwError::ContainerInvalid("truncated GR4AFP1 entry SHA-256".to_owned())
        })?;
        pos += 32;
        let expected_sha = hex::encode(digest_bytes);
        let max_len = afpack_entry_max_len(name)?;
        if raw_len == 0 {
            return Err(Gr4CfwError::ContainerInvalid(format!(
                "GR4AFP1 entry `{name}` has zero raw_len"
            )));
        }
        if raw_len > max_len {
            return Err(Gr4CfwError::LimitExceeded {
                component: "GR4AFP1 decompressed entry",
                actual: raw_len,
                limit: max_len,
            });
        }
        let comp_end = pos
            .checked_add(comp_len)
            .ok_or_else(|| Gr4CfwError::ContainerInvalid("GR4AFP1 comp_len overflow".to_owned()))?;
        let comp = bytes.get(pos..comp_end).ok_or_else(|| {
            Gr4CfwError::ContainerInvalid(format!("truncated GR4AFP1 payload for `{name}`"))
        })?;
        pos = comp_end;

        let mut raw = Vec::with_capacity(raw_len);
        let limit = (raw_len as u64).saturating_add(1);
        ZlibDecoder::new(comp)
            .take(limit)
            .read_to_end(&mut raw)
            .map_err(|e| {
                Gr4CfwError::ContainerInvalid(format!("GR4AFP1 zlib error in `{name}`: {e}"))
            })?;
        if raw.len() != raw_len {
            return Err(Gr4CfwError::SizeMismatch {
                component: "GR4AFP1 decompressed entry",
                expected: raw_len,
                actual: raw.len(),
            });
        }
        let actual_sha = sha256_hex(&raw);
        if actual_sha != expected_sha {
            return Err(Gr4CfwError::Sha256Mismatch {
                component: format!("GR4AFP1:{name}"),
                expected: expected_sha,
                actual: actual_sha,
            });
        }
        decoded.push(raw);
    }

    if pos != bytes.len() {
        return Err(Gr4CfwError::ContainerInvalid(format!(
            "GR4AFP1 has {} unexpected trailing bytes",
            bytes.len() - pos
        )));
    }

    let mut it = decoded.into_iter();
    let (Some(cave_b), Some(cave_a), Some(af_ro_ext), Some(af_camd)) =
        (it.next(), it.next(), it.next(), it.next())
    else {
        return Err(Gr4CfwError::ContainerInvalid(
            "incomplete GR4AFP1 entry list".to_owned(),
        ));
    };
    validate_af_ro_ext(&af_ro_ext)?;
    validate_af_camd_elf(&af_camd)?;
    Ok(DecodedAfPack {
        cave_b,
        cave_a,
        af_ro_ext,
        af_camd,
    })
}

fn check_pin(
    component: &'static str,
    data: &[u8],
    exp_len: usize,
    exp_sha: &str,
) -> Result<String> {
    if data.len() != exp_len {
        return Err(Gr4CfwError::SizeMismatch {
            component,
            expected: exp_len,
            actual: data.len(),
        });
    }
    let actual = sha256_hex(data);
    if actual != exp_sha {
        return Err(Gr4CfwError::Sha256Mismatch {
            component: component.to_owned(),
            expected: exp_sha.to_owned(),
            actual,
        });
    }
    Ok(actual)
}

/// Verifies the self-trained `PersonHead-Nano` v1 `.q7` weights against the
/// pinned magic, length, and SHA-256.
pub fn verify_af_weights_q7(weights_bytes: &[u8]) -> Result<String> {
    if !weights_bytes.starts_with(AF_WEIGHTS_MAGIC) {
        return Err(Gr4CfwError::ContainerInvalid(
            "PersonHead-Nano weights missing GRPHQ7 magic".to_owned(),
        ));
    }
    check_pin(
        AF_WEIGHTS_FILENAME,
        weights_bytes,
        PINNED_AF_WEIGHTS_LEN,
        PINNED_AF_WEIGHTS_SHA256,
    )
}

impl AfReleaseBundle {
    /// Decodes and strictly verifies the pinned `v1.21-gr4.1` `.afpack` and
    /// `person_head_nano_v1.q7` weights in memory (WASM-safe, fail-closed).
    pub fn from_afpack_and_weights(afpack_bytes: &[u8], weights_bytes: &[u8]) -> Result<Self> {
        let afpack_sha256 = check_pin(
            AFPACK_FILENAME,
            afpack_bytes,
            PINNED_AFPACK_LEN,
            PINNED_AFPACK_SHA256,
        )?;
        let _weights_sha = verify_af_weights_q7(weights_bytes)?;
        let decoded = decode_afpack_checked(afpack_bytes)?;
        check_pin(
            "AF cave_b",
            &decoded.cave_b,
            PINNED_AF_CAVE_B_LEN,
            PINNED_AF_CAVE_B_SHA256,
        )?;
        check_pin(
            "AF cave_a",
            &decoded.cave_a,
            PINNED_AF_CAVE_A_LEN,
            PINNED_AF_CAVE_A_SHA256,
        )?;
        check_pin(
            "AF af_ro_ext",
            &decoded.af_ro_ext,
            AF_RO_EXT_LEN,
            PINNED_AF_RO_EXT_SHA256,
        )?;
        check_pin(
            "AF af-camd",
            &decoded.af_camd,
            PINNED_AF_CAMD_LEN,
            PINNED_AF_CAMD_SHA256,
        )?;
        Ok(Self {
            afpack_len: afpack_bytes.len(),
            afpack_sha256,
            cave_b: decoded.cave_b,
            cave_a: decoded.cave_a,
            af_ro_ext: decoded.af_ro_ext,
            af_camd: decoded.af_camd,
            weights_q7: weights_bytes.to_vec(),
        })
    }

    /// Reads and verifies the pinned `.afpack` and `.q7` files from disk.
    pub fn load_from_paths(afpack_path: &Path, weights_path: &Path) -> Result<Self> {
        let afpack_bytes = read_bounded_file(afpack_path, AFPACK_MAX_BYTES, "read .afpack")?;
        let weights_bytes =
            read_bounded_file(weights_path, PINNED_AF_WEIGHTS_LEN, "read .q7 weights")?;
        Self::from_afpack_and_weights(&afpack_bytes, &weights_bytes)
    }
}

fn read_bounded_file(path: &Path, max_bytes: usize, context: &'static str) -> Result<Vec<u8>> {
    let f = fs::File::open(path).map_err(|e| Gr4CfwError::io(context, e))?;
    let mut buf = Vec::new();
    f.take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| Gr4CfwError::io(context, e))?;
    if buf.len() > max_bytes {
        return Err(Gr4CfwError::LimitExceeded {
            component: context,
            actual: buf.len(),
            limit: max_bytes,
        });
    }
    Ok(buf)
}

/// Zero-Ricoh-byte metadata record for one 4-byte `A7RTOS` hook hunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchHunkManifest {
    pub id: String,
    pub pillar: PatchPillar,
    pub tier: String,
    pub va: u32,
    pub rtos_offset: usize,
    pub len: usize,
    pub expected_stock_sha256: String,
    pub replacement_hex: String,
    pub replacement_sha256: String,
    pub target_symbol: String,
    pub target_va: u32,
    pub boot_mode6_reachable: bool,
    pub summary: String,
}

/// Metadata record for one clean-room `A7RTOS` code-cave blob.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchCaveManifest {
    pub name: String,
    pub pillar: PatchPillar,
    pub region: String,
    pub va: u32,
    pub len: usize,
    pub sha256: String,
}

/// Zero-Ricoh-byte record for one Thumb-2 patch site inside a side-by-side
/// Core 3 Linux ELF derived locally from the user's stock `INITFS`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElfPatchSiteManifest {
    pub offset: usize,
    pub len: usize,
    pub expected_stock_sha256: String,
    pub replacement_hex: String,
    pub summary: String,
}

fn elf_site_manifests(sites: &[ElfPatchSite]) -> Vec<ElfPatchSiteManifest> {
    sites
        .iter()
        .map(|s| ElfPatchSiteManifest {
            offset: s.offset,
            len: s.replacement.len(),
            expected_stock_sha256: s.expected_stock_sha256.to_owned(),
            replacement_hex: hex::encode(s.replacement),
            summary: s.summary.to_owned(),
        })
        .collect()
}

/// Zero-Ricoh-byte metadata record for one `INITFS` overlay operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InitfsOverlayManifest {
    pub path: String,
    pub op: String,
    pub origin: String,
    pub pillars: Vec<String>,
    pub mode_octal: String,
    pub stock_source_path: Option<String>,
    pub stock_len: Option<usize>,
    pub stock_sha256: Option<String>,
    pub output_len: usize,
    pub output_sha256: String,
    pub elf_patch_sites: Vec<ElfPatchSiteManifest>,
}

/// One pinned, immutable `lib/firmware/*` regulatory/radio file digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FencedFirmwareFile {
    pub path: String,
    pub sha256: String,
}

/// One entry inside [`AfArtifactsManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AfArtifactEntryManifest {
    pub name: String,
    pub raw_len: usize,
    pub raw_sha256: String,
}

/// Metadata pinning the clean-room Pillar 1 AF bundle and Q7 weights.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AfArtifactsManifest {
    pub afpack_filename: String,
    pub afpack_len: usize,
    pub afpack_sha256: String,
    pub weights_filename: String,
    pub weights_len: usize,
    pub weights_sha256: String,
    pub entries: Vec<AfArtifactEntryManifest>,
}

/// Per-pillar `A7RTOS` hunk count breakdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PillarHunkCounts {
    pub core_boot_gate: usize,
    pub autofocus: usize,
    pub instant_ui: usize,
    pub battery: usize,
    pub wifi: usize,
    pub total: usize,
}

/// Inspectable, clean-room `ricoh-gr-iv-v1.21-gr4.1.patch.json` manifest
/// containing **zero** proprietary Ricoh firmware bytes (only SHA-256 digests
/// of stock pre-images, our clean-room replacement words/cave digests, exact
/// partition/byte diff counts, and the full `I1`–`I6` [`SafetyAuditReport`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanRoomPatchBundle {
    pub schema: String,
    pub camera_slug: String,
    pub camera_name: String,
    pub release_version: String,
    pub release_date: String,
    pub zero_proprietary_bytes: bool,
    pub initfs_composition_order: Vec<String>,
    pub stock_filename: String,
    pub stock_version: String,
    pub stock_packed_len: usize,
    pub stock_packed_sha256: String,
    pub stock_unpacked_len: usize,
    pub stock_unpacked_sha256: String,
    pub patched_packed_len: usize,
    pub patched_packed_sha256: String,
    pub patched_unpacked_len: usize,
    pub patched_unpacked_sha256: String,
    pub hunk_counts: PillarHunkCounts,
    pub rtos_hunks: Vec<PatchHunkManifest>,
    pub rtos_caves: Vec<PatchCaveManifest>,
    pub initfs_overlays: Vec<InitfsOverlayManifest>,
    pub af_artifacts: AfArtifactsManifest,
    pub fenced_partitions_count: usize,
    pub fenced_partitions_touched: usize,
    pub fenced_firmware_count: usize,
    pub fenced_firmware_touched: usize,
    pub fenced_firmware_files: Vec<FencedFirmwareFile>,
    pub audit: SafetyAuditReport,
}

/// Assembled `v1.21-gr4.1` [`PatchSet`] paired with its zero-Ricoh-byte
/// manifest descriptors.
#[derive(Debug, Clone)]
pub struct AssembledReleaseV1 {
    pub patchset: PatchSet,
    pub hunk_manifests: Vec<PatchHunkManifest>,
    pub cave_manifests: Vec<PatchCaveManifest>,
    pub overlay_manifests: Vec<InitfsOverlayManifest>,
    pub af_artifacts: AfArtifactsManifest,
}

fn require_regular_file<'a>(tree: &'a SquashfsTree, path: &str) -> Result<(&'a [u8], u16)> {
    let node = tree.get(path).ok_or_else(|| {
        Gr4CfwError::SquashfsInvalid(format!("missing required stock INITFS file `{path}`"))
    })?;
    match &node.kind {
        SquashfsNodeKind::RegularFile(data) => Ok((data.as_slice(), node.mode & 0o0777)),
        _ => Err(Gr4CfwError::SquashfsInvalid(format!(
            "stock INITFS path `{path}` is not a regular file"
        ))),
    }
}

fn require_utf8<'a>(path: &str, bytes: &'a [u8]) -> Result<&'a str> {
    std::str::from_utf8(bytes).map_err(|e| {
        Gr4CfwError::SquashfsInvalid(format!("stock INITFS `{path}` is not valid UTF-8: {e}"))
    })
}

fn verify_embedded_pillar_caves() -> Result<()> {
    gate::verify_pinned_boot_gate_cave()
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("boot_gate cave invalid: {e}")))?;
    gate::verify_pinned_recovery_veneers_cave()
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("recovery_veneers cave invalid: {e}")))?;
    if !ui::verify_cave_bytes_sha256() {
        return Err(Gr4CfwError::PatchSetInvalid(
            "instant_ui cave SHA-256 mismatch".to_owned(),
        ));
    }
    batt::verify_pinned_batt_cave()
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("battery cave invalid: {e}")))?;
    wifi::verify_pinned_wifi_cave()
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("wifi cave invalid: {e}")))?;
    wifi::verify_pinned_wifi_sock_so()
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("libgr4_wifi_sock.so invalid: {e}")))?;
    Ok(())
}

fn push_replace_script(
    overlays: &mut Vec<InitfsOverlay>,
    manifests: &mut Vec<InitfsOverlayManifest>,
    path: &str,
    pillars: &[&str],
    stock: (&[u8], u16),
    transformed: String,
) {
    let (stock_bytes, stock_mode) = stock;
    let content = transformed.into_bytes();
    manifests.push(InitfsOverlayManifest {
        path: path.to_owned(),
        op: "replace_file".to_owned(),
        origin: "stock_script_transform".to_owned(),
        pillars: pillars.iter().map(|s| (*s).to_owned()).collect(),
        mode_octal: format!("0{stock_mode:03o}"),
        stock_source_path: Some(path.to_owned()),
        stock_len: Some(stock_bytes.len()),
        stock_sha256: Some(sha256_hex(stock_bytes)),
        output_len: content.len(),
        output_sha256: sha256_hex(&content),
        elf_patch_sites: Vec::new(),
    });
    overlays.push(InitfsOverlay::ReplaceFile {
        path: path.to_owned(),
        content,
        mode: None,
    });
}

fn push_add_clean_room(
    overlays: &mut Vec<InitfsOverlay>,
    manifests: &mut Vec<InitfsOverlayManifest>,
    path: &str,
    pillars: &[&str],
    mode: u16,
    create_parent_dirs: bool,
    content: Vec<u8>,
) {
    manifests.push(InitfsOverlayManifest {
        path: path.to_owned(),
        op: "add_file".to_owned(),
        origin: "clean_room".to_owned(),
        pillars: pillars.iter().map(|s| (*s).to_owned()).collect(),
        mode_octal: format!("0{mode:03o}"),
        stock_source_path: None,
        stock_len: None,
        stock_sha256: None,
        output_len: content.len(),
        output_sha256: sha256_hex(&content),
        elf_patch_sites: Vec::new(),
    });
    overlays.push(InitfsOverlay::AddFile {
        path: path.to_owned(),
        content,
        mode,
        create_parent_dirs,
    });
}

struct SideBySideElf<'a> {
    dest_path: &'a str,
    pillar: &'a str,
    stock_path: &'a str,
    stock_bytes: &'a [u8],
    sites: Vec<ElfPatchSiteManifest>,
    content: Vec<u8>,
}

fn push_add_side_by_side_elf(
    overlays: &mut Vec<InitfsOverlay>,
    manifests: &mut Vec<InitfsOverlayManifest>,
    spec: SideBySideElf<'_>,
) {
    manifests.push(InitfsOverlayManifest {
        path: spec.dest_path.to_owned(),
        op: "add_file".to_owned(),
        origin: "stock_elf_side_by_side".to_owned(),
        pillars: vec![spec.pillar.to_owned()],
        mode_octal: "0755".to_owned(),
        stock_source_path: Some(spec.stock_path.to_owned()),
        stock_len: Some(spec.stock_bytes.len()),
        stock_sha256: Some(sha256_hex(spec.stock_bytes)),
        output_len: spec.content.len(),
        output_sha256: sha256_hex(&spec.content),
        elf_patch_sites: spec.sites,
    });
    overlays.push(InitfsOverlay::AddFile {
        path: spec.dest_path.to_owned(),
        content: spec.content,
        mode: 0o755,
        create_parent_dirs: true,
    });
}

/// Returns the static (non-firmware-dependent) `A7RTOS` hunk descriptors for
/// `v1.21-gr4.1`, sorted strictly by VA.
pub fn collect_release_v1_hunks() -> (Vec<RtosHunk>, Vec<PatchHunkManifest>) {
    let mut hunks = Vec::with_capacity(EXPECTED_RELEASE_V1_HUNK_COUNT);
    let mut manifests = Vec::with_capacity(EXPECTED_RELEASE_V1_HUNK_COUNT);

    // Shared boot_gate (2 hunks: BG-01 @ 0x53aa_3a54 + BG-02 About version badge @ 0x531f_eaf4).
    for bg in &GR4_BOOT_GATE_HUNKS {
        hunks.push(RtosHunk {
            name: bg.id.to_owned(),
            pillar: PatchPillar::Core,
            va: bg.va,
            expected_stock: bg.expected_stock.to_vec(),
            replacement: bg.replacement.to_vec(),
        });
        manifests.push(PatchHunkManifest {
            id: bg.id.to_owned(),
            pillar: PatchPillar::Core,
            tier: "core".to_owned(),
            va: bg.va,
            rtos_offset: bg.rtos_offset(),
            len: bg.replacement.len(),
            expected_stock_sha256: bg.expected_stock_sha256.to_owned(),
            replacement_hex: hex::encode(bg.replacement),
            replacement_sha256: sha256_hex(&bg.replacement),
            target_symbol: bg.target_symbol.to_owned(),
            target_va: bg.target_va,
            boot_mode6_reachable: bg.boot_mode6_reachable,
            summary: bg.summary.to_owned(),
        });
    }

    // Pillar 1: Updated Autofocus (23 hunks P01..P23).
    for h in &GR4_CFW_AF_HUNKS {
        let tier = match h.tier {
            Gr4AfHunkTier::TierA => "tier_a",
            Gr4AfHunkTier::TierB => "tier_b",
            Gr4AfHunkTier::TierAB => "tier_ab",
            Gr4AfHunkTier::Optional => "optional",
        };
        let replacement = h.new_bl_bytes();
        hunks.push(RtosHunk {
            name: h.id.to_owned(),
            pillar: PatchPillar::Autofocus,
            va: h.va,
            expected_stock: h.orig_u32.to_le_bytes().to_vec(),
            replacement: replacement.to_vec(),
        });
        manifests.push(PatchHunkManifest {
            id: h.id.to_owned(),
            pillar: PatchPillar::Autofocus,
            tier: tier.to_owned(),
            va: h.va,
            rtos_offset: h.rtos_offset() as usize,
            len: replacement.len(),
            expected_stock_sha256: h.orig_sha256.to_owned(),
            replacement_hex: hex::encode(replacement),
            replacement_sha256: sha256_hex(&replacement),
            target_symbol: format!("gr4_af_tramp_{}", h.id.to_ascii_lowercase()),
            target_va: h.trampoline_va,
            boot_mode6_reachable: false,
            summary: format!(
                "{} (slot {}, bit b{}, default {})",
                h.name,
                h.slot,
                h.enable_bit,
                if h.default_enabled() { "on" } else { "off" }
            ),
        });
    }

    // Pillar 2: Instant UI On (22 hunks).
    for h in &GR4_UI_HUNKS {
        let tier = match h.tier {
            UiTier::Tier1 => "tier1",
            UiTier::Tier2 => "tier2",
        };
        hunks.push(RtosHunk {
            name: h.id.to_owned(),
            pillar: PatchPillar::InstantUi,
            va: h.va,
            expected_stock: h.expected_stock.to_vec(),
            replacement: h.replacement.to_vec(),
        });
        manifests.push(PatchHunkManifest {
            id: h.id.to_owned(),
            pillar: PatchPillar::InstantUi,
            tier: tier.to_owned(),
            va: h.va,
            rtos_offset: h.rtos_offset(),
            len: h.replacement.len(),
            expected_stock_sha256: h.expected_stock_sha256.to_owned(),
            replacement_hex: hex::encode(h.replacement),
            replacement_sha256: sha256_hex(&h.replacement),
            target_symbol: h.shim_symbol.to_owned(),
            target_va: h.shim_va,
            boot_mode6_reachable: h.boot_mode6_reachable,
            summary: h.description.to_owned(),
        });
    }

    // Pillar 3: Extended Battery Life (13 hunks).
    for h in &GR4_BATT_HUNKS {
        let tier = match h.tier {
            BattTier::Tier1 => "tier1",
            BattTier::Tier2 => "tier2",
        };
        hunks.push(RtosHunk {
            name: h.id.to_owned(),
            pillar: PatchPillar::Battery,
            va: h.va,
            expected_stock: h.expected_stock.to_vec(),
            replacement: h.replacement.to_vec(),
        });
        manifests.push(PatchHunkManifest {
            id: h.id.to_owned(),
            pillar: PatchPillar::Battery,
            tier: tier.to_owned(),
            va: h.va,
            rtos_offset: h.rtos_offset(),
            len: h.replacement.len(),
            expected_stock_sha256: h.expected_stock_sha256.to_owned(),
            replacement_hex: hex::encode(h.replacement),
            replacement_sha256: sha256_hex(&h.replacement),
            target_symbol: h.shim_symbol.to_owned(),
            target_va: h.shim_va,
            boot_mode6_reachable: h.boot_mode6_reachable,
            summary: h.summary.to_owned(),
        });
    }

    // Pillar 4: Wi-Fi & GR World Fixes (4 hunks).
    for h in &GR4_WIFI_HUNKS {
        let tier = match h.tier {
            WifiTier::Tier1 => "tier1",
            WifiTier::Tier2 => "tier2",
        };
        hunks.push(RtosHunk {
            name: h.id.to_owned(),
            pillar: PatchPillar::Wifi,
            va: h.va,
            expected_stock: h.expected_stock.to_vec(),
            replacement: h.replacement.to_vec(),
        });
        manifests.push(PatchHunkManifest {
            id: h.id.to_owned(),
            pillar: PatchPillar::Wifi,
            tier: tier.to_owned(),
            va: h.va,
            rtos_offset: h.rtos_offset(),
            len: h.replacement.len(),
            expected_stock_sha256: h.expected_stock_sha256.to_owned(),
            replacement_hex: hex::encode(h.replacement),
            replacement_sha256: sha256_hex(&h.replacement),
            target_symbol: h.shim_symbol.to_owned(),
            target_va: h.shim_va,
            boot_mode6_reachable: h.boot_mode6_reachable,
            summary: h.summary.to_owned(),
        });
    }

    hunks.sort_by_key(|h| h.va);
    manifests.sort_by_key(|m| m.va);
    (hunks, manifests)
}

fn count_hunks_by_pillar(manifests: &[PatchHunkManifest]) -> PillarHunkCounts {
    let mut counts = PillarHunkCounts {
        core_boot_gate: 0,
        autofocus: 0,
        instant_ui: 0,
        battery: 0,
        wifi: 0,
        total: manifests.len(),
    };
    for m in manifests {
        match m.pillar {
            PatchPillar::Core => counts.core_boot_gate += 1,
            PatchPillar::Autofocus => counts.autofocus += 1,
            PatchPillar::InstantUi => counts.instant_ui += 1,
            PatchPillar::Battery => counts.battery += 1,
            PatchPillar::Wifi => counts.wifi += 1,
        }
    }
    counts
}

/// Assembles the unified 4-pillar `v1.21-gr4.1` [`PatchSet`] against a
/// pre-verified stock `v1.21` image and pinned [`AfReleaseBundle`], composing
/// `INITFS` transforms in canonical `UI -> BATT -> AF -> WIFI` order.
pub fn assemble_release_v1_patchset(
    stock: &VerifiedStockV121,
    af: &AfReleaseBundle,
) -> Result<AssembledReleaseV1> {
    verify_embedded_pillar_caves()?;
    let (rtos_hunks, hunk_manifests) = collect_release_v1_hunks();

    let cave_b_sha = sha256_hex(&af.cave_b);
    let cave_a_sha = sha256_hex(&af.cave_a);
    let af_ro_ext_sha = sha256_hex(&af.af_ro_ext);
    let af_camd_sha = sha256_hex(&af.af_camd);
    let weights_sha = sha256_hex(&af.weights_q7);

    let rtos_caves = vec![
        RtosCaveBlob {
            name: "af_cave_b".to_owned(),
            va: RTOS_CAVE_B_START_VA,
            bytes: af.cave_b.clone(),
        },
        RtosCaveBlob {
            name: "af_cave_a".to_owned(),
            va: RTOS_CAVE_A_START_VA,
            bytes: af.cave_a.clone(),
        },
        RtosCaveBlob {
            name: "recovery_veneers".to_owned(),
            va: GR4_RECOVERY_VENEERS_VA,
            bytes: GR4_RECOVERY_VENEERS_BYTES.to_vec(),
        },
        RtosCaveBlob {
            name: "boot_gate".to_owned(),
            va: GR4_BOOT_GATE_RO_EXT_VA,
            bytes: GR4_BOOT_GATE_CAVE_BYTES.to_vec(),
        },
        RtosCaveBlob {
            name: "af_ro_ext".to_owned(),
            va: AF_RO_EXT_VA,
            bytes: af.af_ro_ext.clone(),
        },
        RtosCaveBlob {
            name: "instant_ui".to_owned(),
            va: GR4_UI_CAVE_VA,
            bytes: GR4_UI_CAVE_BYTES.to_vec(),
        },
        RtosCaveBlob {
            name: "battery".to_owned(),
            va: GR4_BATT_RO_EXT_VA,
            bytes: GR4_BATT_CAVE_BYTES.to_vec(),
        },
        RtosCaveBlob {
            name: "wifi".to_owned(),
            va: GR4_WIFI_RO_EXT_VA,
            bytes: GR4_WIFI_CAVE_BYTES.to_vec(),
        },
    ];

    let cave_manifests = vec![
        PatchCaveManifest {
            name: "af_cave_b".to_owned(),
            pillar: PatchPillar::Autofocus,
            region: "CAVE_B".to_owned(),
            va: RTOS_CAVE_B_START_VA,
            len: af.cave_b.len(),
            sha256: cave_b_sha.clone(),
        },
        PatchCaveManifest {
            name: "af_cave_a".to_owned(),
            pillar: PatchPillar::Autofocus,
            region: "CAVE_A".to_owned(),
            va: RTOS_CAVE_A_START_VA,
            len: af.cave_a.len(),
            sha256: cave_a_sha.clone(),
        },
        PatchCaveManifest {
            name: "recovery_veneers".to_owned(),
            pillar: PatchPillar::Core,
            region: "CAVE_A".to_owned(),
            va: GR4_RECOVERY_VENEERS_VA,
            len: GR4_RECOVERY_VENEERS_BYTES.len(),
            sha256: GR4_RECOVERY_VENEERS_SHA256.to_owned(),
        },
        PatchCaveManifest {
            name: "boot_gate".to_owned(),
            pillar: PatchPillar::Core,
            region: "RO_EXT".to_owned(),
            va: GR4_BOOT_GATE_RO_EXT_VA,
            len: GR4_BOOT_GATE_CAVE_BYTES.len(),
            sha256: GR4_BOOT_GATE_CAVE_SHA256.to_owned(),
        },
        PatchCaveManifest {
            name: "af_ro_ext".to_owned(),
            pillar: PatchPillar::Autofocus,
            region: "RO_EXT".to_owned(),
            va: AF_RO_EXT_VA,
            len: af.af_ro_ext.len(),
            sha256: af_ro_ext_sha.clone(),
        },
        PatchCaveManifest {
            name: "instant_ui".to_owned(),
            pillar: PatchPillar::InstantUi,
            region: "RO_EXT".to_owned(),
            va: GR4_UI_CAVE_VA,
            len: GR4_UI_CAVE_BYTES.len(),
            sha256: GR4_UI_CAVE_SHA256.to_owned(),
        },
        PatchCaveManifest {
            name: "battery".to_owned(),
            pillar: PatchPillar::Battery,
            region: "RO_EXT".to_owned(),
            va: GR4_BATT_RO_EXT_VA,
            len: GR4_BATT_CAVE_BYTES.len(),
            sha256: GR4_BATT_CAVE_SHA256.to_owned(),
        },
        PatchCaveManifest {
            name: "wifi".to_owned(),
            pillar: PatchPillar::Wifi,
            region: "RO_EXT".to_owned(),
            va: GR4_WIFI_RO_EXT_VA,
            len: GR4_WIFI_CAVE_BYTES.len(),
            sha256: GR4_WIFI_CAVE_SHA256.to_owned(),
        },
    ];

    let stock_initfs = stock.require_partition(PartitionKind::InitFs)?;
    let tree = parse_squashfs_lz4(stock_initfs)?;
    verify_fenced_firmware_tree(&tree)?;

    // Read stock scripts & binaries (strictly inside memory from user-supplied stock v1.21).
    let stock_rc = require_regular_file(&tree, "etc/rc.local")?;
    let stock_shutdown = require_regular_file(&tree, "usr/bin/shutdown.sh")?;
    let stock_start_wlan = require_regular_file(&tree, "usr/bin/start_wlan.sh")?;
    let stock_stop_wlan = require_regular_file(&tree, "usr/bin/stop_wlan.sh")?;
    let stock_ble_enable = require_regular_file(&tree, "usr/bin/ble_enable.sh")?;
    let (stock_sysmgrd, _) = require_regular_file(&tree, "usr/bin/sysmgrd")?;
    let (stock_netmgrd, _) = require_regular_file(&tree, "usr/bin/netmgrd")?;
    let (stock_bled, _) = require_regular_file(&tree, "usr/bin/bled")?;
    let (stock_webapid, _) = require_regular_file(&tree, "usr/bin/webapid")?;

    // Canonical `UI -> BATT -> AF -> WIFI` composition on `etc/rc.local`.
    let ui_rc = ui::transform_stock_rc_local(require_utf8("etc/rc.local", stock_rc.0)?)
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("UI rc.local transform: {e}")))?;
    let bt_rc =
        batt::transform_rc_local(ui_rc.as_bytes(), BattInitfsOptions::TIER1_AND_TIER2, false)
            .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("BATT rc.local transform: {e}")))?;
    let af_rc = af_hook::transform_rc_local_for_af_camd(&bt_rc.rc_local)
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("AF rc.local transform: {e}")))?;
    let final_rc =
        wifi::transform_rc_local(af_rc.as_bytes(), WifiInitfsOptions::TIER1_AND_TIER2, false)
            .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("WIFI rc.local transform: {e}")))?;

    let raw_load_iw612 = bt_rc.load_iw612_sh.ok_or_else(|| {
        Gr4CfwError::PatchSetInvalid("BATT TIER1_AND_TIER2 did not emit gr4_load_iw612.sh".into())
    })?;
    let final_load_iw612 = wifi::transform_gr4_load_iw612_sh(raw_load_iw612.as_bytes())
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("WIFI gr4_load_iw612.sh: {e}")))?;

    // `usr/bin/shutdown.sh`: UI -> BATT.
    let ui_shutdown =
        ui::transform_stock_shutdown_sh(require_utf8("usr/bin/shutdown.sh", stock_shutdown.0)?)
            .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("UI shutdown.sh transform: {e}")))?;
    let final_shutdown = batt::transform_shutdown_sh(ui_shutdown.as_bytes(), false)
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("BATT shutdown.sh transform: {e}")))?;

    // `start_wlan.sh`, `stop_wlan.sh`, `ble_enable.sh`: BATT -> WIFI.
    let bt_start = batt::transform_start_wlan_sh(stock_start_wlan.0, true, true)
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("BATT start_wlan.sh: {e}")))?;
    let final_start = wifi::transform_start_wlan_sh(bt_start.as_bytes(), false)
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("WIFI start_wlan.sh: {e}")))?;

    let bt_stop = batt::transform_stop_wlan_sh(stock_stop_wlan.0, true)
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("BATT stop_wlan.sh: {e}")))?;
    let final_stop = wifi::transform_stop_wlan_sh(bt_stop.as_bytes(), false)
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("WIFI stop_wlan.sh: {e}")))?;

    let bt_ble = batt::transform_ble_enable_sh(stock_ble_enable.0, true)
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("BATT ble_enable.sh: {e}")))?;
    let final_ble = wifi::transform_ble_enable_sh(bt_ble.as_bytes(), false)
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("WIFI ble_enable.sh: {e}")))?;

    // Side-by-side eco & Wi-Fi ELFs (zero stock `/usr/bin` ELFs modified in place).
    let eco_sysmgrd_both = batt::build_sysmgrd_eco(stock_sysmgrd, true, true, true)
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("BATT sysmgrd eco (both): {e}")))?;
    let eco_sysmgrd_poll = batt::build_sysmgrd_eco(stock_sysmgrd, true, false, true)
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("BATT sysmgrd eco (poll): {e}")))?;
    let eco_sysmgrd_ble = batt::build_sysmgrd_eco(stock_sysmgrd, false, true, true)
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("BATT sysmgrd eco (ble): {e}")))?;
    let eco_netmgrd = batt::build_netmgrd_eco(stock_netmgrd, true)
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("BATT netmgrd eco: {e}")))?;
    let eco_bled = batt::build_bled_eco(stock_bled, true)
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("BATT bled eco: {e}")))?;
    let eco_webapid = batt::build_webapid_eco(stock_webapid, true)
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("BATT webapid eco: {e}")))?;
    let wifi_webapid = wifi::build_webapid_wifi(stock_webapid, true)
        .map_err(|e| Gr4CfwError::PatchSetInvalid(format!("WIFI webapid: {e}")))?;

    let mut initfs_overlays = Vec::with_capacity(20);
    let mut overlay_manifests = Vec::with_capacity(20);

    push_replace_script(
        &mut initfs_overlays,
        &mut overlay_manifests,
        "etc/rc.local",
        &["ui", "batt", "af", "wifi"],
        stock_rc,
        final_rc,
    );
    push_replace_script(
        &mut initfs_overlays,
        &mut overlay_manifests,
        "usr/bin/shutdown.sh",
        &["ui", "batt"],
        stock_shutdown,
        final_shutdown,
    );
    push_replace_script(
        &mut initfs_overlays,
        &mut overlay_manifests,
        "usr/bin/start_wlan.sh",
        &["batt", "wifi"],
        stock_start_wlan,
        final_start,
    );
    push_replace_script(
        &mut initfs_overlays,
        &mut overlay_manifests,
        "usr/bin/stop_wlan.sh",
        &["batt", "wifi"],
        stock_stop_wlan,
        final_stop,
    );
    push_replace_script(
        &mut initfs_overlays,
        &mut overlay_manifests,
        "usr/bin/ble_enable.sh",
        &["batt", "wifi"],
        stock_ble_enable,
        final_ble,
    );

    // `gr4_load_iw612.sh` factors the IW612 block out of stock `etc/rc.local`.
    let load_iw612_bytes = final_load_iw612.into_bytes();
    overlay_manifests.push(InitfsOverlayManifest {
        path: LAZY_IW612_HELPER_PATH.to_owned(),
        op: "add_file".to_owned(),
        origin: "stock_script_transform".to_owned(),
        pillars: vec!["batt".to_owned(), "wifi".to_owned()],
        mode_octal: "0755".to_owned(),
        stock_source_path: Some("etc/rc.local".to_owned()),
        stock_len: Some(stock_rc.0.len()),
        stock_sha256: Some(sha256_hex(stock_rc.0)),
        output_len: load_iw612_bytes.len(),
        output_sha256: sha256_hex(&load_iw612_bytes),
        elf_patch_sites: Vec::new(),
    });
    initfs_overlays.push(InitfsOverlay::AddFile {
        path: LAZY_IW612_HELPER_PATH.to_owned(),
        content: load_iw612_bytes,
        mode: 0o755,
        create_parent_dirs: false,
    });

    // Clean-room helpers, socket shim, and Pillar 1 Core 3 AF daemon + weights.
    push_add_clean_room(
        &mut initfs_overlays,
        &mut overlay_manifests,
        WIFI_HELPER_PATH,
        &["wifi"],
        0o755,
        false,
        GR4_WIFI_LIB_SH.as_bytes().to_vec(),
    );
    push_add_clean_room(
        &mut initfs_overlays,
        &mut overlay_manifests,
        WIFI_SOCK_SHIM_PATH,
        &["wifi"],
        0o755,
        true,
        LIBGR4_WIFI_SOCK_BYTES.to_vec(),
    );
    push_add_clean_room(
        &mut initfs_overlays,
        &mut overlay_manifests,
        AF_CAMD_INITFS_PATH,
        &["af"],
        0o755,
        false,
        af.af_camd.clone(),
    );
    push_add_clean_room(
        &mut initfs_overlays,
        &mut overlay_manifests,
        AF_WEIGHTS_INITFS_PATH,
        &["af"],
        0o644,
        true,
        af.weights_q7.clone(),
    );
    push_add_clean_room(
        &mut initfs_overlays,
        &mut overlay_manifests,
        AF_LAUNCHER_INITFS_PATH,
        &["af"],
        0o755,
        false,
        AF_CAMD_LAUNCHER_SH.as_bytes().to_vec(),
    );

    let mut sysmgrd_both_sites = elf_site_manifests(&SYSMGRD_POLL_SITES);
    sysmgrd_both_sites.extend(elf_site_manifests(&SYSMGRD_BLE_ADV_SITES));
    for spec in [
        SideBySideElf {
            dest_path: ECO_SYSMGRD_BOTH_PATH,
            pillar: "batt",
            stock_path: "usr/bin/sysmgrd",
            stock_bytes: stock_sysmgrd,
            sites: sysmgrd_both_sites,
            content: eco_sysmgrd_both,
        },
        SideBySideElf {
            dest_path: ECO_SYSMGRD_POLL_PATH,
            pillar: "batt",
            stock_path: "usr/bin/sysmgrd",
            stock_bytes: stock_sysmgrd,
            sites: elf_site_manifests(&SYSMGRD_POLL_SITES),
            content: eco_sysmgrd_poll,
        },
        SideBySideElf {
            dest_path: ECO_SYSMGRD_BLE_PATH,
            pillar: "batt",
            stock_path: "usr/bin/sysmgrd",
            stock_bytes: stock_sysmgrd,
            sites: elf_site_manifests(&SYSMGRD_BLE_ADV_SITES),
            content: eco_sysmgrd_ble,
        },
        SideBySideElf {
            dest_path: ECO_NETMGRD_PATH,
            pillar: "batt",
            stock_path: "usr/bin/netmgrd",
            stock_bytes: stock_netmgrd,
            sites: elf_site_manifests(&NETMGRD_POLL_SITES),
            content: eco_netmgrd,
        },
        SideBySideElf {
            dest_path: ECO_BLED_PATH,
            pillar: "batt",
            stock_path: "usr/bin/bled",
            stock_bytes: stock_bled,
            sites: elf_site_manifests(&BLED_POLL_SITES),
            content: eco_bled,
        },
        SideBySideElf {
            dest_path: ECO_WEBAPID_PATH,
            pillar: "batt",
            stock_path: "usr/bin/webapid",
            stock_bytes: stock_webapid,
            sites: elf_site_manifests(&WEBAPID_POLL_SITES),
            content: eco_webapid,
        },
        SideBySideElf {
            dest_path: WIFI_WEBAPID_PATH,
            pillar: "wifi",
            stock_path: "usr/bin/webapid",
            stock_bytes: stock_webapid,
            sites: elf_site_manifests(&WEBAPID_KEEPALIVE_SITES),
            content: wifi_webapid,
        },
    ] {
        push_add_side_by_side_elf(&mut initfs_overlays, &mut overlay_manifests, spec);
    }

    initfs_overlays.sort_by(|a, b| a.path().cmp(b.path()));
    overlay_manifests.sort_by(|a, b| a.path.cmp(&b.path));

    let patchset = PatchSet {
        label: format!("{CAMERA_SLUG}-{RELEASE_VERSION}"),
        rtos_hunks,
        rtos_caves,
        initfs_overlays,
    };
    let layout = patchset.validate()?;
    let budget_max = (RTOS_RO_EXT_BUDGET_END_VA - RTOS_LOAD_VA) as usize;
    if layout.target_rtos_len > budget_max {
        return Err(Gr4CfwError::LimitExceeded {
            component: "RTOS payload (v1.21-gr4.5 RO_EXT budget)",
            actual: layout.target_rtos_len,
            limit: budget_max,
        });
    }

    let af_artifacts = AfArtifactsManifest {
        afpack_filename: AFPACK_FILENAME.to_owned(),
        afpack_len: af.afpack_len,
        afpack_sha256: af.afpack_sha256.clone(),
        weights_filename: AF_WEIGHTS_FILENAME.to_owned(),
        weights_len: af.weights_q7.len(),
        weights_sha256: weights_sha,
        entries: vec![
            AfArtifactEntryManifest {
                name: "cave_b".to_owned(),
                raw_len: af.cave_b.len(),
                raw_sha256: cave_b_sha,
            },
            AfArtifactEntryManifest {
                name: "cave_a".to_owned(),
                raw_len: af.cave_a.len(),
                raw_sha256: cave_a_sha,
            },
            AfArtifactEntryManifest {
                name: "af_ro_ext".to_owned(),
                raw_len: af.af_ro_ext.len(),
                raw_sha256: af_ro_ext_sha,
            },
            AfArtifactEntryManifest {
                name: "af-camd".to_owned(),
                raw_len: af.af_camd.len(),
                raw_sha256: af_camd_sha,
            },
        ],
    };

    Ok(AssembledReleaseV1 {
        patchset,
        hunk_manifests,
        cave_manifests,
        overlay_manifests,
        af_artifacts,
    })
}

/// Builds a [`CleanRoomPatchBundle`] from an assembled release and its
/// verified [`SafetyAuditReport`].
pub fn build_patch_bundle(
    assembled: &AssembledReleaseV1,
    audit: SafetyAuditReport,
) -> CleanRoomPatchBundle {
    let fenced_partitions_count = audit.partitions.iter().filter(|p| p.fenced).count();
    let fenced_partitions_touched = audit
        .partitions
        .iter()
        .filter(|p| p.fenced && p.diff_bytes != 0)
        .count();
    let fenced_firmware_files = GR4_WIFI_FENCED_FIRMWARE_FILES
        .iter()
        .map(|&(path, sha256)| FencedFirmwareFile {
            path: path.to_owned(),
            sha256: sha256.to_owned(),
        })
        .collect();
    CleanRoomPatchBundle {
        schema: PATCH_BUNDLE_SCHEMA.to_owned(),
        camera_slug: CAMERA_SLUG.to_owned(),
        camera_name: CAMERA_DISPLAY_NAME.to_owned(),
        release_version: RELEASE_VERSION.to_owned(),
        release_date: RELEASE_DATE.to_owned(),
        zero_proprietary_bytes: true,
        initfs_composition_order: INITFS_COMPOSITION_ORDER
            .iter()
            .map(|s| (*s).to_owned())
            .collect(),
        stock_filename: GR4_PACKED_FILENAME.to_owned(),
        stock_version: "1.21.10.12".to_owned(),
        stock_packed_len: STOCK_V121_PACKED_LEN,
        stock_packed_sha256: STOCK_V121_PACKED_SHA256.to_owned(),
        stock_unpacked_len: STOCK_V121_UNPACKED_LEN,
        stock_unpacked_sha256: STOCK_V121_UNPACKED_SHA256.to_owned(),
        patched_packed_len: audit.packed_len,
        patched_packed_sha256: audit.repacked_sha256.clone(),
        patched_unpacked_len: audit.uncomp_len,
        patched_unpacked_sha256: audit.repacked_unpacked_sha256.clone(),
        hunk_counts: count_hunks_by_pillar(&assembled.hunk_manifests),
        rtos_hunks: assembled.hunk_manifests.clone(),
        rtos_caves: assembled.cave_manifests.clone(),
        initfs_overlays: assembled.overlay_manifests.clone(),
        af_artifacts: assembled.af_artifacts.clone(),
        fenced_partitions_count,
        fenced_partitions_touched,
        fenced_firmware_count: GR4_WIFI_FENCED_FIRMWARE_FILES.len(),
        fenced_firmware_touched: 0,
        fenced_firmware_files,
        audit,
    }
}

/// Strictly verifies a deserialized [`CleanRoomPatchBundle`] against the
/// `v1.21-gr4.1` schema, pinned digests, hunk/cave/fence tables, and `I1`–`I6`
/// audit report.
pub fn verify_patch_bundle(bundle: &CleanRoomPatchBundle) -> Result<()> {
    if bundle.schema != PATCH_BUNDLE_SCHEMA {
        return Err(Gr4CfwError::PatchSetInvalid(format!(
            "unsupported patch bundle schema `{}`",
            bundle.schema
        )));
    }
    if bundle.camera_slug != CAMERA_SLUG || bundle.release_version != RELEASE_VERSION {
        return Err(Gr4CfwError::PatchSetInvalid(format!(
            "unexpected patch bundle target `{}` `{}`",
            bundle.camera_slug, bundle.release_version
        )));
    }
    if !bundle.zero_proprietary_bytes {
        return Err(Gr4CfwError::PatchSetInvalid(
            "patch bundle must declare zero_proprietary_bytes = true".to_owned(),
        ));
    }
    let expected_order: Vec<&str> = bundle
        .initfs_composition_order
        .iter()
        .map(String::as_str)
        .collect();
    if expected_order.as_slice() != INITFS_COMPOSITION_ORDER {
        return Err(Gr4CfwError::PatchSetInvalid(
            "INITFS composition order must be [ui, batt, af, wifi]".to_owned(),
        ));
    }
    if bundle.stock_packed_len != STOCK_V121_PACKED_LEN
        || bundle.stock_packed_sha256 != STOCK_V121_PACKED_SHA256
        || bundle.stock_unpacked_len != STOCK_V121_UNPACKED_LEN
        || bundle.stock_unpacked_sha256 != STOCK_V121_UNPACKED_SHA256
    {
        return Err(Gr4CfwError::PatchSetInvalid(
            "patch bundle stock v1.21 pin mismatch".to_owned(),
        ));
    }
    if bundle.patched_packed_len != PINNED_RELEASE_V1_PATCHED_LEN
        || bundle.patched_packed_sha256 != PINNED_RELEASE_V1_PATCHED_SHA256
        || bundle.patched_unpacked_len != PINNED_RELEASE_V1_UNPACKED_LEN
        || bundle.patched_unpacked_sha256 != PINNED_RELEASE_V1_UNPACKED_SHA256
    {
        return Err(Gr4CfwError::Sha256Mismatch {
            component: "patch bundle patched fwdc248b.bin".to_owned(),
            expected: PINNED_RELEASE_V1_PATCHED_SHA256.to_owned(),
            actual: bundle.patched_packed_sha256.clone(),
        });
    }
    let (_, expected_hunks) = collect_release_v1_hunks();
    if bundle.rtos_hunks.len() != EXPECTED_RELEASE_V1_HUNK_COUNT
        || bundle.rtos_hunks != expected_hunks
    {
        return Err(Gr4CfwError::PatchSetInvalid(format!(
            "patch bundle rtos_hunks mismatch (got {}, expected {EXPECTED_RELEASE_V1_HUNK_COUNT})",
            bundle.rtos_hunks.len()
        )));
    }
    if bundle.hunk_counts != count_hunks_by_pillar(&bundle.rtos_hunks) {
        return Err(Gr4CfwError::PatchSetInvalid(
            "patch bundle hunk_counts disagree with rtos_hunks".to_owned(),
        ));
    }
    let expected_caves = [
        (
            "af_cave_b",
            RTOS_CAVE_B_START_VA,
            PINNED_AF_CAVE_B_LEN,
            PINNED_AF_CAVE_B_SHA256,
        ),
        (
            "af_cave_a",
            RTOS_CAVE_A_START_VA,
            PINNED_AF_CAVE_A_LEN,
            PINNED_AF_CAVE_A_SHA256,
        ),
        (
            "recovery_veneers",
            GR4_RECOVERY_VENEERS_VA,
            GR4_RECOVERY_VENEERS_BYTES.len(),
            GR4_RECOVERY_VENEERS_SHA256,
        ),
        (
            "boot_gate",
            GR4_BOOT_GATE_RO_EXT_VA,
            GR4_BOOT_GATE_CAVE_BYTES.len(),
            GR4_BOOT_GATE_CAVE_SHA256,
        ),
        (
            "af_ro_ext",
            AF_RO_EXT_VA,
            AF_RO_EXT_LEN,
            PINNED_AF_RO_EXT_SHA256,
        ),
        (
            "instant_ui",
            GR4_UI_CAVE_VA,
            GR4_UI_CAVE_BYTES.len(),
            GR4_UI_CAVE_SHA256,
        ),
        (
            "battery",
            GR4_BATT_RO_EXT_VA,
            GR4_BATT_CAVE_BYTES.len(),
            GR4_BATT_CAVE_SHA256,
        ),
        (
            "wifi",
            GR4_WIFI_RO_EXT_VA,
            GR4_WIFI_CAVE_BYTES.len(),
            GR4_WIFI_CAVE_SHA256,
        ),
    ];
    if bundle.rtos_caves.len() != EXPECTED_RELEASE_V1_CAVE_COUNT {
        return Err(Gr4CfwError::PatchSetInvalid(format!(
            "patch bundle rtos_caves count {} != {EXPECTED_RELEASE_V1_CAVE_COUNT}",
            bundle.rtos_caves.len()
        )));
    }
    for (cave, &(name, va, len, sha)) in bundle.rtos_caves.iter().zip(&expected_caves) {
        if cave.name != name || cave.va != va || cave.len != len || cave.sha256 != sha {
            return Err(Gr4CfwError::PatchSetInvalid(format!(
                "patch bundle cave `{name}` pin mismatch"
            )));
        }
    }
    if bundle.af_artifacts.afpack_len != PINNED_AFPACK_LEN
        || bundle.af_artifacts.afpack_sha256 != PINNED_AFPACK_SHA256
        || bundle.af_artifacts.weights_len != PINNED_AF_WEIGHTS_LEN
        || bundle.af_artifacts.weights_sha256 != PINNED_AF_WEIGHTS_SHA256
        || bundle.af_artifacts.entries.len() != AFPACK_ENTRY_COUNT
    {
        return Err(Gr4CfwError::PatchSetInvalid(
            "patch bundle AF artifact pin mismatch".to_owned(),
        ));
    }
    let expected_af_entries = [
        ("cave_b", PINNED_AF_CAVE_B_LEN, PINNED_AF_CAVE_B_SHA256),
        ("cave_a", PINNED_AF_CAVE_A_LEN, PINNED_AF_CAVE_A_SHA256),
        ("af_ro_ext", AF_RO_EXT_LEN, PINNED_AF_RO_EXT_SHA256),
        ("af-camd", PINNED_AF_CAMD_LEN, PINNED_AF_CAMD_SHA256),
    ];
    for (entry, &(name, len, sha)) in bundle.af_artifacts.entries.iter().zip(&expected_af_entries) {
        if entry.name != name || entry.raw_len != len || entry.raw_sha256 != sha {
            return Err(Gr4CfwError::PatchSetInvalid(format!(
                "patch bundle AF entry `{name}` pin mismatch"
            )));
        }
    }
    if bundle.fenced_partitions_count != 11 || bundle.fenced_partitions_touched != 0 {
        return Err(Gr4CfwError::PatchSetInvalid(
            "patch bundle must record 11 fenced partitions with 0 touched".to_owned(),
        ));
    }
    if bundle.fenced_firmware_count != GR4_WIFI_FENCED_FIRMWARE_FILES.len()
        || bundle.fenced_firmware_touched != 0
        || bundle.fenced_firmware_files.len() != GR4_WIFI_FENCED_FIRMWARE_FILES.len()
    {
        return Err(Gr4CfwError::PatchSetInvalid(
            "patch bundle must record 0/25 fenced lib/firmware/* files touched".to_owned(),
        ));
    }
    for (entry, &(exp_path, exp_sha)) in bundle
        .fenced_firmware_files
        .iter()
        .zip(&GR4_WIFI_FENCED_FIRMWARE_FILES)
    {
        if entry.path != exp_path || entry.sha256 != exp_sha {
            return Err(Gr4CfwError::PatchSetInvalid(format!(
                "patch bundle fenced firmware entry mismatch for `{exp_path}`"
            )));
        }
    }
    for ov in &bundle.initfs_overlays {
        if wifi::is_fenced_firmware_path(&ov.path) {
            return Err(Gr4CfwError::OverlayRejected(format!(
                "patch bundle overlay touches fenced `{}`",
                ov.path
            )));
        }
    }
    let a = &bundle.audit;
    if !a.all_passed
        || a.invariants.len() != 6
        || !a.invariants.iter().all(|i| i.passed)
        || a.stock_packed_sha256 != STOCK_V121_PACKED_SHA256
        || a.stock_unpacked_sha256 != STOCK_V121_UNPACKED_SHA256
        || a.repacked_sha256 != bundle.patched_packed_sha256
        || a.repacked_unpacked_sha256 != bundle.patched_unpacked_sha256
        || a.packed_len != bundle.patched_packed_len
        || a.uncomp_len != bundle.patched_unpacked_len
        || a.version_word != GR4_VERSION_WORD
        || a.fw_type != CONTAINER_FW_TYPE
        || a.rtos_len > RTOS_MAX_LEN
        || a.initfs_len > INITFS_SLRAM0_MAX_LEN
        || a.fenced_firmware_files_verified != GR4_WIFI_FENCED_FIRMWARE_FILES.len()
        || a.partitions.len() != STOCK_V121_PARTITIONS.len()
        || a.partitions.iter().filter(|p| p.fenced).count() != 11
        || a.partitions.iter().any(|p| p.fenced && p.diff_bytes != 0)
    {
        return Err(Gr4CfwError::PatchSetInvalid(
            "patch bundle embedded SafetyAuditReport failed verification".to_owned(),
        ));
    }
    Ok(())
}

/// Deterministic JSON build receipt emitted alongside patched `fwdc248b.bin`
/// (zero timestamps, zero PII, zero proprietary bytes).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseBuildReceipt {
    pub schema: String,
    pub camera_slug: String,
    pub release_version: String,
    pub release_date: String,
    pub stock_packed_len: usize,
    pub stock_packed_sha256: String,
    pub patched_packed_len: usize,
    pub patched_packed_sha256: String,
    pub patched_unpacked_len: usize,
    pub patched_unpacked_sha256: String,
    pub matches_pinned_release_sha256: bool,
    pub patch_bundle_sha256: String,
    pub enable_config_requested: EnableConfig,
    pub enable_config_effective: EnableConfig,
    pub enable_cfg_sha256: String,
    pub readme_sha256: String,
    pub hunk_counts: PillarHunkCounts,
    pub fenced_partitions_identical: usize,
    pub total_partitions: usize,
    pub fenced_firmware_files_verified: usize,
    pub fenced_firmware_files_touched: usize,
    pub shared_flash_install_enabled: bool,
    pub cfw_flash_stage_enabled: bool,
    pub changelog_path: String,
    pub changelog_sha256: String,
    pub changelog_summary: String,
    pub audit: SafetyAuditReport,
}

/// Complete output of [`build_release_v1`].
#[derive(Debug, Clone)]
pub struct ReleaseBuildOutput {
    pub packed: Vec<u8>,
    pub audit: SafetyAuditReport,
    pub patch_bundle: CleanRoomPatchBundle,
    pub patch_bundle_json: String,
    pub receipt: ReleaseBuildReceipt,
    pub enable_cfg_text: String,
    pub readme_text: String,
}

/// Renders the deterministic `(GR/ENABLE.CFG, GR/README.txt)` pair for `cfg`.
pub fn render_enable_cfg_and_readme(cfg: &EnableConfig) -> Result<(String, String)> {
    let plan = build_enable_sd_stage(cfg, CameraDrive::MicroSdC, &[])?;
    let mut cfg_text = None;
    let mut readme_text = None;
    for f in plan.files {
        if f.rel_path == ENABLE_CFG_REL_PATH {
            cfg_text = Some(f.content);
        } else if f.rel_path == ENABLE_README_REL_PATH {
            readme_text = Some(f.content);
        }
    }
    match (cfg_text, readme_text) {
        (Some(c), Some(r)) => Ok((c, r)),
        _ => Err(Gr4CfwError::SdStagingRejected(
            "enable SD stage plan missing ENABLE.CFG or README.txt".to_owned(),
        )),
    }
}

/// Builds, decode-back-verifies, and audits `v1.21-gr4.1` from a pre-verified
/// stock `v1.21` image and pinned [`AfReleaseBundle`].
pub fn build_release_v1_from_verified(
    stock: &VerifiedStockV121,
    af: &AfReleaseBundle,
    enable_cfg: &EnableConfig,
) -> Result<ReleaseBuildOutput> {
    let assembled = assemble_release_v1_patchset(stock, af)?;
    let repacked = repack_and_verify_from_verified(stock, &assembled.patchset)?;
    let audit = repacked.audit;
    if audit.packed_len != PINNED_RELEASE_V1_PATCHED_LEN
        || audit.repacked_sha256 != PINNED_RELEASE_V1_PATCHED_SHA256
        || audit.uncomp_len != PINNED_RELEASE_V1_UNPACKED_LEN
        || audit.repacked_unpacked_sha256 != PINNED_RELEASE_V1_UNPACKED_SHA256
    {
        return Err(Gr4CfwError::Sha256Mismatch {
            component: format!(
                "{CAMERA_SLUG} {RELEASE_VERSION} patched fwdc248b.bin (packed_len={}, unpacked_len={}, unpacked_sha256={})",
                audit.packed_len, audit.uncomp_len, audit.repacked_unpacked_sha256
            ),
            expected: PINNED_RELEASE_V1_PATCHED_SHA256.to_owned(),
            actual: audit.repacked_sha256,
        });
    }
    let patch_bundle = build_patch_bundle(&assembled, audit.clone());
    verify_patch_bundle(&patch_bundle)?;
    let mut patch_bundle_json = serde_json::to_string_pretty(&patch_bundle)
        .map_err(|e| Gr4CfwError::ContainerInvalid(format!("serialize patch bundle JSON: {e}")))?;
    patch_bundle_json.push('\n');
    let patch_bundle_sha256 = sha256_hex(patch_bundle_json.as_bytes());
    let (enable_cfg_text, readme_text) = render_enable_cfg_and_readme(enable_cfg)?;
    let receipt = ReleaseBuildReceipt {
        schema: BUILD_RECEIPT_SCHEMA.to_owned(),
        camera_slug: CAMERA_SLUG.to_owned(),
        release_version: RELEASE_VERSION.to_owned(),
        release_date: RELEASE_DATE.to_owned(),
        stock_packed_len: STOCK_V121_PACKED_LEN,
        stock_packed_sha256: STOCK_V121_PACKED_SHA256.to_owned(),
        patched_packed_len: audit.packed_len,
        patched_packed_sha256: audit.repacked_sha256.clone(),
        patched_unpacked_len: audit.uncomp_len,
        patched_unpacked_sha256: audit.repacked_unpacked_sha256.clone(),
        matches_pinned_release_sha256: true,
        patch_bundle_sha256,
        enable_config_requested: *enable_cfg,
        enable_config_effective: enable_cfg.effective(),
        enable_cfg_sha256: sha256_hex(enable_cfg_text.as_bytes()),
        readme_sha256: sha256_hex(readme_text.as_bytes()),
        hunk_counts: patch_bundle.hunk_counts,
        fenced_partitions_identical: patch_bundle.fenced_partitions_count,
        total_partitions: audit.partitions.len(),
        fenced_firmware_files_verified: audit.fenced_firmware_files_verified,
        fenced_firmware_files_touched: 0,
        shared_flash_install_enabled: FLASH_INSTALL_ENABLED,
        cfw_flash_stage_enabled: CFW_FLASH_STAGE_ENABLED,
        changelog_path: "changelogs/ricoh-gr-iv.md".to_owned(),
        changelog_sha256: sha256_hex(RELEASE_CHANGELOG_MD.as_bytes()),
        changelog_summary: RELEASE_CHANGELOG_SUMMARY.to_owned(),
        audit: audit.clone(),
    };
    Ok(ReleaseBuildOutput {
        packed: repacked.packed,
        audit,
        patch_bundle,
        patch_bundle_json,
        receipt,
        enable_cfg_text,
        readme_text,
    })
}

/// Verifies raw stock `fwdc248b.bin` (or `gr4_v121.zip` / stock backup `.zip`)
/// and builds `v1.21-gr4.1`.
pub fn build_release_v1(
    stock_input: &[u8],
    af: &AfReleaseBundle,
    enable_cfg: &EnableConfig,
) -> Result<ReleaseBuildOutput> {
    let stock_packed = unwrap_stock_input(stock_input)?;
    let stock = verify_stock_v121(&stock_packed)?;
    build_release_v1_from_verified(&stock, af, enable_cfg)
}

/// Extracts `fwdc248b.bin` from an official `gr4_v121.zip` or a verified stock
/// backup ZIP, or returns raw `fwdc248b.bin` bytes directly.
pub fn unwrap_stock_input(input: &[u8]) -> Result<Vec<u8>> {
    if !looks_like_zip(input) {
        return Ok(input.to_vec());
    }
    let entries = list_zip_entries(input)
        .map_err(|e| Gr4CfwError::ContainerInvalid(format!("invalid ZIP archive: {e}")))?;
    let mut matches = entries.iter().filter(|e| {
        if e.is_dir {
            return false;
        }
        let leaf = e.name.rsplit('/').next().unwrap_or(&e.name);
        leaf.eq_ignore_ascii_case(GR4_PACKED_FILENAME)
    });
    let Some(entry) = matches.next() else {
        return Err(Gr4CfwError::UnsupportedTarget(format!(
            "ZIP archive does not contain `{GR4_PACKED_FILENAME}`"
        )));
    };
    if matches.next().is_some() {
        return Err(Gr4CfwError::ContainerInvalid(format!(
            "ZIP archive contains multiple `{GR4_PACKED_FILENAME}` entries"
        )));
    }
    extract_zip_entry(input, entry, MAX_PACKED_LEN)
        .map_err(|e| Gr4CfwError::ContainerInvalid(format!("extract `{}` failed: {e}", entry.name)))
}

/// Classification returned by [`inspect_firmware`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FirmwareKind {
    StockV121Bin,
    StockV121Zip,
    StockV121BackupZip,
    PatchedV121Gr41,
    Rejected,
}

/// Human- and machine-readable result of inspecting a user-supplied file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirmwareInspection {
    pub kind: FirmwareKind,
    pub accepted_as_stock: bool,
    pub input_len: usize,
    pub input_sha256: String,
    pub packed_len: Option<usize>,
    pub packed_sha256: Option<String>,
    pub detected_model: Option<String>,
    pub detected_version: Option<String>,
    pub target_release: Option<String>,
    pub message: String,
}

/// Inspects an arbitrary user-supplied buffer and classifies it as official
/// stock GR IV `v1.21` (`.bin`, `gr4_v121.zip`, or stock backup `.zip`),
/// pinned patched `v1.21-gr4.1`, or rejected with a clear reason.
pub fn inspect_firmware(input: &[u8]) -> FirmwareInspection {
    let input_len = input.len();
    let input_sha256 = sha256_hex(input);
    let is_zip = looks_like_zip(input);

    let packed = match unwrap_stock_input(input) {
        Ok(b) => b,
        Err(e) => {
            return FirmwareInspection {
                kind: FirmwareKind::Rejected,
                accepted_as_stock: false,
                input_len,
                input_sha256,
                packed_len: None,
                packed_sha256: None,
                detected_model: None,
                detected_version: None,
                target_release: None,
                message: e.to_string(),
            };
        }
    };

    let packed_len = packed.len();
    let packed_sha256 = if is_zip {
        sha256_hex(&packed)
    } else {
        input_sha256.clone()
    };

    let (detected_model, detected_version) = if packed.starts_with(b"RICOH\0\0\0")
        && packed.len() >= CONTAINER_HEADER_LEN + CONTAINER_FOOTER_LEN
    {
        match parse_container_header(&packed) {
            Ok(hdr) => (
                Some(hdr.model_name),
                Some(format!(
                    "{}.{}.{}.{}",
                    hdr.version_tuple[0],
                    hdr.version_tuple[1],
                    hdr.version_tuple[2],
                    hdr.version_tuple[3]
                )),
            ),
            Err(_) => (None, None),
        }
    } else {
        (None, None)
    };

    if packed_len == STOCK_V121_PACKED_LEN && packed_sha256 == STOCK_V121_PACKED_SHA256 {
        let kind = if !is_zip {
            FirmwareKind::StockV121Bin
        } else if input_len == STOCK_V121_ZIP_LEN && input_sha256 == STOCK_V121_ZIP_SHA256 {
            FirmwareKind::StockV121Zip
        } else {
            FirmwareKind::StockV121BackupZip
        };
        return FirmwareInspection {
            kind,
            accepted_as_stock: true,
            input_len,
            input_sha256,
            packed_len: Some(packed_len),
            packed_sha256: Some(packed_sha256),
            detected_model: detected_model.or_else(|| Some(CAMERA_DISPLAY_NAME.to_owned())),
            detected_version: detected_version.or_else(|| Some("1.21.10.12".to_owned())),
            target_release: Some(RELEASE_VERSION.to_owned()),
            message: format!(
                "Verified official Ricoh GR IV v1.21 (1.21.10.12) — ready for {RELEASE_VERSION}"
            ),
        };
    }

    if PINNED_RELEASE_V1_PATCHED_SHA256.len() == 64
        && packed_len == PINNED_RELEASE_V1_PATCHED_LEN
        && packed_sha256 == PINNED_RELEASE_V1_PATCHED_SHA256
    {
        return FirmwareInspection {
            kind: FirmwareKind::PatchedV121Gr41,
            accepted_as_stock: false,
            input_len,
            input_sha256,
            packed_len: Some(packed_len),
            packed_sha256: Some(packed_sha256),
            detected_model,
            detected_version,
            target_release: Some(RELEASE_VERSION.to_owned()),
            message: format!(
                "Matches deterministic patched Ricoh GR IV {RELEASE_VERSION} (not unmodified stock v1.21)"
            ),
        };
    }

    let reason = match verify_stock_v121(&packed) {
        Err(e) => e.to_string(),
        Ok(_) => "unexpected stock verification mismatch".to_owned(),
    };
    FirmwareInspection {
        kind: FirmwareKind::Rejected,
        accepted_as_stock: false,
        input_len,
        input_sha256,
        packed_len: Some(packed_len),
        packed_sha256: Some(packed_sha256),
        detected_model,
        detected_version,
        target_release: None,
        message: reason,
    }
}

/// Verified store-mode stock `v1.21` backup ZIP produced locally before
/// patching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StockBackupZip {
    pub filename: String,
    pub bytes: Vec<u8>,
    pub zip_sha256: String,
    pub stock_packed_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StockBackupManifest {
    schema: String,
    camera_slug: String,
    camera_name: String,
    stock_version: String,
    firmware_filename: String,
    firmware_len: usize,
    firmware_sha256: String,
    unpacked_len: usize,
    unpacked_sha256: String,
    for_release: String,
}

/// Builds a deterministic, store-mode stock `v1.21` backup ZIP containing the
/// verified unmodified `fwdc248b.bin`, `SHA256SUMS.txt`, `RESTORE.txt`, and
/// `backup-manifest.json`, then verifies the ZIP entry round-trip SHA-256.
pub fn build_stock_backup_zip(stock_input: &[u8]) -> Result<StockBackupZip> {
    let stock_packed = unwrap_stock_input(stock_input)?;
    let _verified = verify_stock_v121(&stock_packed)?;
    let sha_line = format!("{STOCK_V121_PACKED_SHA256}  {GR4_PACKED_FILENAME}\n");
    let restore_txt = format!(
        "Ricoh GR IV Official Stock v1.21 Backup — One-Step Restore\n\
         ==========================================================\n\
         \n\
         File:    {GR4_PACKED_FILENAME} ({STOCK_V121_PACKED_LEN} bytes)\n\
         Version: 1.21.10.12 (official unmodified Ricoh GR IV v1.21)\n\
         SHA-256: {STOCK_V121_PACKED_SHA256}\n\
         \n\
         To restore 100% stock firmware:\n\
         1. Charge your DB-120 battery to >= {MIN_INSTALL_BATTERY_PERCENT}%.\n\
         2. Copy {GR4_PACKED_FILENAME} from this ZIP to the root of a formatted\n\
            microSD card (>= 512 MiB free) and delete GR/ENABLE.CFG if present.\n\
            (Or use the Restore tab at https://libimg.github.io/camera/ricoh-gr-iv/\n\
            or `ricoh-gr-iv restore-stock --stock {STOCK_BACKUP_ZIP_FILENAME} --sd <mount>`.)\n\
         3. Insert the microSD card into the camera and power on while holding\n\
            MENU + Power. Confirm the update (version stays 1.21.10.12).\n\
         4. After the update completes, delete {GR4_PACKED_FILENAME} from the card.\n"
    );
    let manifest = StockBackupManifest {
        schema: BACKUP_MANIFEST_SCHEMA.to_owned(),
        camera_slug: CAMERA_SLUG.to_owned(),
        camera_name: CAMERA_DISPLAY_NAME.to_owned(),
        stock_version: "1.21.10.12".to_owned(),
        firmware_filename: GR4_PACKED_FILENAME.to_owned(),
        firmware_len: STOCK_V121_PACKED_LEN,
        firmware_sha256: STOCK_V121_PACKED_SHA256.to_owned(),
        unpacked_len: STOCK_V121_UNPACKED_LEN,
        unpacked_sha256: STOCK_V121_UNPACKED_SHA256.to_owned(),
        for_release: RELEASE_VERSION.to_owned(),
    };
    let mut manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| Gr4CfwError::ContainerInvalid(format!("serialize backup manifest: {e}")))?;
    manifest_json.push('\n');
    let bytes = write_store_zip(&[
        (GR4_PACKED_FILENAME, &stock_packed),
        ("SHA256SUMS.txt", sha_line.as_bytes()),
        ("RESTORE.txt", restore_txt.as_bytes()),
        ("backup-manifest.json", manifest_json.as_bytes()),
    ])
    .map_err(|e| Gr4CfwError::ContainerInvalid(format!("write stock backup ZIP: {e}")))?;

    // Verify round-trip extraction and exact SHA-256.
    let extracted = unwrap_stock_input(&bytes)?;
    let stock_packed_sha256 = check_pin(
        "backup ZIP fwdc248b.bin",
        &extracted,
        STOCK_V121_PACKED_LEN,
        STOCK_V121_PACKED_SHA256,
    )?;
    let zip_sha256 = sha256_hex(&bytes);
    Ok(StockBackupZip {
        filename: STOCK_BACKUP_ZIP_FILENAME.to_owned(),
        bytes,
        zip_sha256,
        stock_packed_sha256,
    })
}

/// Verifies a candidate stock restore input (`.bin`, `gr4_v121.zip`, or stock
/// backup `.zip`) and returns the exact verified unmodified `fwdc248b.bin`.
pub fn verify_stock_restore_input(stock_input: &[u8]) -> Result<Vec<u8>> {
    let packed = unwrap_stock_input(stock_input)?;
    let _verified = verify_stock_v121(&packed)?;
    Ok(packed)
}

/// Diff summary returned by [`diff_against_stock`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseDiffReport {
    pub release_version: String,
    pub stock_packed_len: usize,
    pub stock_packed_sha256: String,
    pub candidate_packed_len: usize,
    pub candidate_packed_sha256: String,
    pub matches_pinned_release_sha256: bool,
    pub hunk_counts: PillarHunkCounts,
    pub rtos_growth_bytes: usize,
    pub rtos_changed_bytes: usize,
    pub initfs_overlays: Vec<InitfsOverlayManifest>,
    pub fenced_firmware_files_verified: usize,
    pub fenced_firmware_files_touched: usize,
    pub partitions: Vec<PartitionAuditEntry>,
    pub audit: SafetyAuditReport,
}

/// Audits and verifies a candidate patched `fwdc248b.bin` against verified
/// stock `v1.21` and the `v1.21-gr4.1` patch set.
pub fn verify_patched_release(
    stock_input: &[u8],
    candidate_packed: &[u8],
    af: &AfReleaseBundle,
) -> Result<ReleaseDiffReport> {
    let stock_packed = unwrap_stock_input(stock_input)?;
    let stock = verify_stock_v121(&stock_packed)?;
    let assembled = assemble_release_v1_patchset(&stock, af)?;
    let audit = audit_repacked_against_verified(&stock, candidate_packed, &assembled.patchset)?;
    let matches_pinned = audit.packed_len == PINNED_RELEASE_V1_PATCHED_LEN
        && audit.repacked_sha256 == PINNED_RELEASE_V1_PATCHED_SHA256;
    if !matches_pinned {
        return Err(Gr4CfwError::Sha256Mismatch {
            component: format!("candidate {RELEASE_VERSION} fwdc248b.bin"),
            expected: PINNED_RELEASE_V1_PATCHED_SHA256.to_owned(),
            actual: audit.repacked_sha256,
        });
    }
    Ok(ReleaseDiffReport {
        release_version: RELEASE_VERSION.to_owned(),
        stock_packed_len: STOCK_V121_PACKED_LEN,
        stock_packed_sha256: STOCK_V121_PACKED_SHA256.to_owned(),
        candidate_packed_len: audit.packed_len,
        candidate_packed_sha256: audit.repacked_sha256.clone(),
        matches_pinned_release_sha256: matches_pinned,
        hunk_counts: count_hunks_by_pillar(&assembled.hunk_manifests),
        rtos_growth_bytes: audit.rtos_growth_bytes,
        rtos_changed_bytes: audit.rtos_changed_bytes,
        initfs_overlays: assembled.overlay_manifests,
        fenced_firmware_files_verified: audit.fenced_firmware_files_verified,
        fenced_firmware_files_touched: 0,
        partitions: audit.partitions.clone(),
        audit,
    })
}

/// Computes the exact partition, hunk, and `INITFS` overlay diff between stock
/// `v1.21` and a candidate patched `fwdc248b.bin` (alias enforcing full
/// `I1`–`I6` closure against `v1.21-gr4.1`).
pub fn diff_against_stock(
    stock_input: &[u8],
    candidate_packed: &[u8],
    af: &AfReleaseBundle,
) -> Result<ReleaseDiffReport> {
    verify_patched_release(stock_input, candidate_packed, af)
}

/// Receipt returned by [`restore_stock_to_dir`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StockRestoreReceipt {
    pub firmware_filename: String,
    pub bytes_written: usize,
    pub sha256: String,
    pub readback_verified: bool,
    pub removed_enable_cfg: bool,
    pub dcim_present_and_untouched: bool,
}

fn validate_sd_root_dir(sd_root: &Path) -> Result<()> {
    if let Some(s) = sd_root.to_str() {
        let b = s.as_bytes();
        if b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && b[2] == b'\\' {
            let ch = (b[0] as char).to_ascii_uppercase();
            if matches!(ch, 'I' | 'H' | 'A' | 'B' | 'E' | 'F' | 'G' | 'J' | 'M') && !cfg!(windows) {
                return Err(Gr4CfwError::SdStagingRejected(format!(
                    "refusing internal camera drive path `{s}`"
                )));
            }
        }
    }
    if sd_root.components().any(|c| {
        c.as_os_str()
            .to_str()
            .is_some_and(|n| n.eq_ignore_ascii_case("DCIM"))
    }) {
        return Err(Gr4CfwError::SdStagingRejected(
            "refusing to write inside a `DCIM` directory".to_owned(),
        ));
    }
    let meta = fs::metadata(sd_root).map_err(|e| Gr4CfwError::io("stat SD root", e))?;
    if !meta.is_dir() {
        return Err(Gr4CfwError::SdStagingRejected(
            "SD root path is not a directory".to_owned(),
        ));
    }
    Ok(())
}

/// Stages a verified, unmodified official stock `v1.21` `fwdc248b.bin` (from a
/// raw `.bin`, `gr4_v121.zip`, or stock backup `.zip`) onto a mounted microSD
/// root, syncs and verifies SHA-256 read-back, and optionally deletes
/// `GR/ENABLE.CFG` while leaving `DCIM/` and all other files untouched.
pub fn restore_stock_to_dir(
    stock_input: &[u8],
    sd_root: &Path,
    remove_enable_cfg: bool,
) -> Result<StockRestoreReceipt> {
    validate_sd_root_dir(sd_root)?;
    let stock_packed = verify_stock_restore_input(stock_input)?;

    let mut dcim_present = false;
    for item in fs::read_dir(sd_root).map_err(|e| Gr4CfwError::io("read SD root", e))? {
        let item = item.map_err(|e| Gr4CfwError::io("read SD root entry", e))?;
        let name = item.file_name().to_string_lossy().into_owned();
        let lower = name.to_ascii_lowercase();
        if lower == "dcim" {
            dcim_present = true;
        }
        let ft = item
            .file_type()
            .map_err(|e| Gr4CfwError::io("stat SD root entry", e))?;
        if !ft.is_dir()
            && (lower == "fwbypass" || (lower.starts_with("kb636") && lower.ends_with(".bin")))
        {
            return Err(Gr4CfwError::SdStagingRejected(format!(
                "remove stale factory/bypass file `{name}` before staging stock restore"
            )));
        }
    }

    let dest = sd_root.join(GR4_PACKED_FILENAME);
    match fs::symlink_metadata(&dest) {
        Ok(meta) => {
            let ft = meta.file_type();
            if ft.is_symlink() || !ft.is_file() {
                return Err(Gr4CfwError::SdStagingRejected(format!(
                    "refusing to overwrite non-regular file or symlink `{GR4_PACKED_FILENAME}`"
                )));
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(Gr4CfwError::io("stat restore target", e)),
    }

    let tmp_dest = sd_root.join(format!(".{GR4_PACKED_FILENAME}.tmp.{}", std::process::id()));
    let write_res = (|| -> Result<String> {
        {
            let mut f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp_dest)
                .map_err(|e| Gr4CfwError::io("open restore temp file", e))?;
            f.write_all(&stock_packed)
                .map_err(|e| Gr4CfwError::io("write stock fwdc248b.bin", e))?;
            f.sync_all()
                .map_err(|e| Gr4CfwError::io("sync stock fwdc248b.bin", e))?;
        }
        let readback =
            fs::read(&tmp_dest).map_err(|e| Gr4CfwError::io("read back stock restore", e))?;
        let sha256 = check_pin(
            "restored stock fwdc248b.bin",
            &readback,
            STOCK_V121_PACKED_LEN,
            STOCK_V121_PACKED_SHA256,
        )?;
        fs::rename(&tmp_dest, &dest).map_err(|e| Gr4CfwError::io("rename stock restore", e))?;
        Ok(sha256)
    })();
    let sha256 = match write_res {
        Ok(sha) => sha,
        Err(err) => {
            let _ = fs::remove_file(&tmp_dest);
            return Err(err);
        }
    };

    let mut removed_enable_cfg = false;
    if remove_enable_cfg {
        let gr_dir = sd_root.join(ENABLE_SD_DIR);
        if let Ok(gr_meta) = fs::symlink_metadata(&gr_dir) {
            if gr_meta.file_type().is_symlink() {
                return Err(Gr4CfwError::SdStagingRejected(
                    "refusing to traverse symlink at `GR`".to_owned(),
                ));
            }
            if gr_meta.file_type().is_dir() {
                let cfg_path = gr_dir.join("ENABLE.CFG");
                match fs::symlink_metadata(&cfg_path) {
                    Ok(m) if m.file_type().is_file() => {
                        fs::remove_file(&cfg_path)
                            .map_err(|e| Gr4CfwError::io("remove GR/ENABLE.CFG", e))?;
                        removed_enable_cfg = true;
                    }
                    Ok(_) => {
                        return Err(Gr4CfwError::SdStagingRejected(
                            "refusing to remove non-regular `GR/ENABLE.CFG`".to_owned(),
                        ));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(Gr4CfwError::io("stat GR/ENABLE.CFG", e)),
                }
            }
        }
    }

    Ok(StockRestoreReceipt {
        firmware_filename: GR4_PACKED_FILENAME.to_owned(),
        bytes_written: stock_packed.len(),
        sha256,
        readback_verified: true,
        removed_enable_cfg,
        dcim_present_and_untouched: dcim_present,
    })
}

/// Evaluates `G1`–`G8` and enforces [`CFW_FLASH_STAGE_ENABLED`] before any
/// automated staging of a custom `fwdc248b.bin` to a microSD root.
pub fn check_custom_flash_stage_allowed(input: &PreflightInput) -> Result<PreflightReport> {
    require_cfw_flash_stage_enabled()?;
    let report = evaluate_preflight_gates(input);
    if !report.can_stage_flash {
        return Err(Gr4CfwError::SdStagingRejected(
            "one or more G1-G8 preflight gates did not pass".to_owned(),
        ));
    }
    Ok(report)
}

/// Authoritative release metadata exposed to `cli/ricoh-gr-iv` and
/// `wasm/ricoh-gr-iv` so `web/ricoh-gr-iv/` duplicates zero protocol constants.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ReleaseMetadata {
    pub camera_slug: &'static str,
    pub camera_name: &'static str,
    pub release_version: &'static str,
    pub release_date: &'static str,
    pub stock_filename: &'static str,
    pub stock_version: &'static str,
    pub stock_version_tuple: [u8; 4],
    pub stock_version_word: u32,
    pub stock_build_revision: u32,
    pub model_id_gr4: u16,
    pub model_id_gr4_hdf: u16,
    pub model_id_gr4_monochrome: u16,
    pub stock_packed_len: usize,
    pub stock_packed_sha256: &'static str,
    pub stock_zip_len: usize,
    pub stock_zip_sha256: &'static str,
    pub stock_unpacked_len: usize,
    pub stock_unpacked_sha256: &'static str,
    pub patched_packed_len: usize,
    pub patched_packed_sha256: &'static str,
    pub patched_unpacked_len: usize,
    pub patched_unpacked_sha256: &'static str,
    pub patch_bundle_filename: &'static str,
    pub build_receipt_filename: &'static str,
    pub stock_backup_zip_filename: &'static str,
    pub afpack_filename: &'static str,
    pub afpack_len: usize,
    pub afpack_sha256: &'static str,
    pub af_weights_filename: &'static str,
    pub af_weights_len: usize,
    pub af_weights_sha256: &'static str,
    pub wifi_sock_shim_len: usize,
    pub wifi_sock_shim_sha256: &'static str,
    pub min_install_battery_percent: u8,
    pub min_sd_free_bytes: u64,
    pub initfs_slram0_max_len: usize,
    pub expected_hunk_count: usize,
    pub expected_cave_count: usize,
    pub fenced_partitions_count: usize,
    pub total_partitions_count: usize,
    pub fenced_firmware_count: usize,
    pub shared_flash_install_enabled: bool,
    pub cfw_flash_stage_enabled: bool,
    pub initfs_composition_order: [&'static str; 4],
    pub changelog_summary: &'static str,
}

/// Returns the authoritative [`ReleaseMetadata`] for `v1.21-gr4.1`.
pub fn release_metadata() -> ReleaseMetadata {
    ReleaseMetadata {
        camera_slug: CAMERA_SLUG,
        camera_name: CAMERA_DISPLAY_NAME,
        release_version: RELEASE_VERSION,
        release_date: RELEASE_DATE,
        stock_filename: GR4_PACKED_FILENAME,
        stock_version: "1.21.10.12",
        stock_version_tuple: GR4_VERSION_TUPLE,
        stock_version_word: GR4_VERSION_WORD,
        stock_build_revision: GR4_BUILD_REVISION,
        model_id_gr4: GR4_MODEL_ID,
        model_id_gr4_hdf: MODEL_ID_GR4_HDF,
        model_id_gr4_monochrome: MODEL_ID_GR4_MONOCHROME,
        stock_packed_len: STOCK_V121_PACKED_LEN,
        stock_packed_sha256: STOCK_V121_PACKED_SHA256,
        stock_zip_len: STOCK_V121_ZIP_LEN,
        stock_zip_sha256: STOCK_V121_ZIP_SHA256,
        stock_unpacked_len: STOCK_V121_UNPACKED_LEN,
        stock_unpacked_sha256: STOCK_V121_UNPACKED_SHA256,
        patched_packed_len: PINNED_RELEASE_V1_PATCHED_LEN,
        patched_packed_sha256: PINNED_RELEASE_V1_PATCHED_SHA256,
        patched_unpacked_len: PINNED_RELEASE_V1_UNPACKED_LEN,
        patched_unpacked_sha256: PINNED_RELEASE_V1_UNPACKED_SHA256,
        patch_bundle_filename: PATCH_BUNDLE_FILENAME,
        build_receipt_filename: BUILD_RECEIPT_FILENAME,
        stock_backup_zip_filename: STOCK_BACKUP_ZIP_FILENAME,
        afpack_filename: AFPACK_FILENAME,
        afpack_len: PINNED_AFPACK_LEN,
        afpack_sha256: PINNED_AFPACK_SHA256,
        af_weights_filename: AF_WEIGHTS_FILENAME,
        af_weights_len: PINNED_AF_WEIGHTS_LEN,
        af_weights_sha256: PINNED_AF_WEIGHTS_SHA256,
        wifi_sock_shim_len: LIBGR4_WIFI_SOCK_BYTES.len(),
        wifi_sock_shim_sha256: LIBGR4_WIFI_SOCK_SHA256,
        min_install_battery_percent: MIN_INSTALL_BATTERY_PERCENT,
        min_sd_free_bytes: MIN_SD_FREE_BYTES,
        initfs_slram0_max_len: INITFS_SLRAM0_MAX_LEN,
        expected_hunk_count: EXPECTED_RELEASE_V1_HUNK_COUNT,
        expected_cave_count: EXPECTED_RELEASE_V1_CAVE_COUNT,
        fenced_partitions_count: 11,
        total_partitions_count: STOCK_V121_PARTITIONS.len(),
        fenced_firmware_count: GR4_WIFI_FENCED_FIRMWARE_FILES.len(),
        shared_flash_install_enabled: FLASH_INSTALL_ENABLED,
        cfw_flash_stage_enabled: CFW_FLASH_STAGE_ENABLED,
        initfs_composition_order: INITFS_COMPOSITION_ORDER,
        changelog_summary: RELEASE_CHANGELOG_SUMMARY,
    }
}
