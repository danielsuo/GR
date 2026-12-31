//! Three-tier installer state machine (`Tier 0 -> Tier 1 -> Tier 2`), mandatory two-pass
//! calibration & NAND `BackupManifest` verification, `G1`–`G8` pre-flight safety gates, Path 2B
//! volatile RAM-stub executor, Path 2A direct `rsvfww` + immediate read-back verifier, and
//! post-recovery `HDR3` calibration restore planner (`SPEC.md` §3–§5, §8.4).
//!
//! No `--force` or `--skip-backup` escape hatch exists anywhere in this module: Tier-2 execution
//! requires an [`ApprovedInstallPlan`], whose fields are private and constructible exclusively by
//! passing every single gate `G1` through `G8`.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::constants::*;
use super::diagnostics::{GateId, GateOutcome};
use super::dng::{convert_raw_to_dng, CfaPattern, DngOptions, Raw2DngInputs};
use super::error::{DiagnosticErrorCode, Result, X5Error};
use super::fif1::{ColdBinInfo, LeniqArchive, LscArchive};
use super::firmware::{
    BrnReadbackReceipt, PatchProfile, PatchedBrnReceipt, PatchedDramReceipt, VerifiedStockFirmware,
};
use super::usb::*;

pub const BACKUP_MANIFEST_SCHEMA_VERSION: u32 = 1;

// ---------------------------------------------------------------------------
// SD-card sentinel (`D:\EnableTest.txt`) & deterministic read-only `dump_mtd.sh`
// ---------------------------------------------------------------------------

/// Validate `D:\EnableTest.txt` contents (`SPEC.md` §3.1): `CheckEnableTestTxt` (`VA 0x40521984`)
/// returns `0` on a missing or 0-byte file, so `len >= 1` is mandatory.
pub fn validate_enable_test_sentinel(bytes: &[u8]) -> Result<()> {
    if bytes.is_empty() {
        return Err(X5Error::SdSentinelInvalid(
            "EnableTest.txt is 0 bytes (CheckEnableTestTxt requires >= 1 byte; canonical '1\\n')"
                .to_string(),
        ));
    }
    Ok(())
}

/// Assert an SD card root directory listing is free of any stale `firmware.brn` or `FPUPDATE.DAT`
/// (case-insensitive for FAT32/exFAT) before staging an install, factory-restore, or ISP-recovery
/// image (`SPEC.md` §5.4, §5.5, §8.4; `E_SD_DIRTY_ROOT`).
pub fn check_sd_root_clean<S: AsRef<str>>(entry_names: &[S]) -> Result<()> {
    for entry in entry_names {
        let name = entry.as_ref();
        if name.eq_ignore_ascii_case(RECOVERY_BRN_FILENAME) {
            return Err(X5Error::SdDirtyRoot(
                "remove existing firmware.brn from the SD card root before preparing the card"
                    .to_string(),
            ));
        }
        if name.eq_ignore_ascii_case(FPUPDATE_FILENAME) {
            return Err(X5Error::SdDirtyRoot(
                "remove existing FPUPDATE.DAT from the SD card root before preparing the card"
                    .to_string(),
            ));
        }
    }
    Ok(())
}

/// Deterministic, strictly read-only Linux MTD snapshot script staged at
/// `D:\X5_BACKUP\dump_mtd.sh` and executed as `uid=0` `root` via
/// `sh /media/diskd/X5_BACKUP/dump_mtd.sh` (`37` B `<= 58` B, `SPEC.md` §4.2, §8.4).
///
/// Captures `/proc/mtd`, `/proc/cmdline`, `/proc/cpuinfo`, `/proc/meminfo`, `mount`, every
/// `/dev/mtd*ro` (falling back to `/dev/mtdblock*` read-only), and on-device checksum receipts
/// (`sha256sum` -> `sha256sums.txt` when available, falling back to BusyBox v1.23.2 `md5sum` ->
/// `md5sums.txt` on the stock `Ver.2.00` companion Linux rootfs, which omits `sha256sum`), writes
/// an atomic `$OUT/DONE` completion sentinel, syncs, and unmounts FUSE `/media/diskd` cleanly via
/// `/usr/bin/fusermount -u` (matching `/etc/init.d/ampmount`) with `umount` fallback.
///
/// The host always computes and seals canonical SHA-256 (`MtdPartitionRecord.sha256`) as the
/// primary backup digest while verifying the on-device receipt + `proc_mtd.txt` partition sizes +
/// `DONE` sentinel for end-to-end camera-to-SD-to-host transport integrity.
pub const DUMP_MTD_SCRIPT: &str = "\
#!/bin/sh
set -eu
PATH=/usr/sbin:/usr/bin:/sbin:/bin
export PATH
OUT=/media/diskd/X5_BACKUP/MTD
mkdir -p \"$OUT\"
rm -f \"$OUT/DONE\" \"$OUT/DONE.tmp\" \"$OUT/sha256sums.txt\" \"$OUT/md5sums.txt\"
cat /proc/mtd > \"$OUT/proc_mtd.txt\"
cat /proc/cmdline > \"$OUT/proc_cmdline.txt\"
cat /proc/cpuinfo > \"$OUT/proc_cpuinfo.txt\"
cat /proc/meminfo > \"$OUT/proc_meminfo.txt\"
mount > \"$OUT/mount.txt\"
if command -v sha256sum >/dev/null 2>&1; then
  HASH_CMD=sha256sum
  SUMS=\"$OUT/sha256sums.txt\"
else
  HASH_CMD=md5sum
  SUMS=\"$OUT/md5sums.txt\"
fi
: > \"$SUMS\"
COUNT=0
while IFS=: read -r dev rest; do
  case \"$dev\" in
    mtd[0-9]*)
      idx=\"${dev#mtd}\"
      img=\"$OUT/${dev}.bin\"
      if [ -c \"/dev/mtd${idx}ro\" ]; then
        cat \"/dev/mtd${idx}ro\" > \"$img\"
      elif [ -b \"/dev/mtdblock${idx}\" ]; then
        dd if=\"/dev/mtdblock${idx}\" of=\"$img\" bs=65536 2>/dev/null
      else
        continue
      fi
      (cd \"$OUT\" && \"$HASH_CMD\" \"${dev}.bin\") >> \"$SUMS\"
      COUNT=$((COUNT + 1))
      ;;
  esac
done < \"$OUT/proc_mtd.txt\"
[ \"$COUNT\" -gt 0 ]
printf 'ok count=%s hash=%s\\n' \"$COUNT\" \"$HASH_CMD\" > \"$OUT/DONE.tmp\"
sync
mv \"$OUT/DONE.tmp\" \"$OUT/DONE\"
sync
cd /
/usr/bin/fusermount -u /media/diskd 2>/dev/null || umount /media/diskd 2>/dev/null || true
";

/// Pure-safe-Rust streaming RFC 1321 MD5 verifier (`wasm32`-clean, zero external deps).
///
/// Used **exclusively** to verify on-device BusyBox v1.23.2 `md5sums.txt` transport-integrity
/// receipts produced by the stock `Ver.2.00` companion Linux rootfs (which does not include
/// `sha256sum`). Canonical sealed backup digests in [`BackupManifest`] are always SHA-256.
#[derive(Debug, Clone)]
pub struct Md5Hasher {
    state: [u32; 4],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Md5Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Md5Hasher {
    /// RFC 1321 §3.4 sine table `T[i] = floor(2^32 * abs(sin(i + 1)))`.
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ];

    /// RFC 1321 §3.4 per-round left-rotation counts.
    const S: [[u32; 4]; 4] = [
        [7, 12, 17, 22],
        [5, 9, 14, 20],
        [4, 11, 16, 23],
        [6, 10, 15, 21],
    ];

    pub const fn new() -> Self {
        Self {
            state: [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress(state: &mut [u32; 4], block: &[u8; 64]) {
        let mut m = [0u32; 16];
        for (i, word) in m.iter_mut().enumerate() {
            *word = u32::from_le_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        let [mut a, mut b, mut c, mut d] = *state;
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let tmp = d;
            d = c;
            c = b;
            b = b.wrapping_add(
                a.wrapping_add(f)
                    .wrapping_add(Self::K[i])
                    .wrapping_add(m[g])
                    .rotate_left(Self::S[i / 16][i % 4]),
            );
            a = tmp;
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                Self::compress(&mut self.state, &self.buf);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            Self::compress(&mut self.state, &block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 16] {
        let bit_len = self.total_bytes.wrapping_mul(8).to_le_bytes();
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            Self::compress(&mut self.state, &self.buf);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len);
        Self::compress(&mut self.state, &self.buf);

        let mut out = [0u8; 16];
        for (i, w) in self.state.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Compute an RFC 1321 MD5 transport-integrity digest over an in-memory byte slice.
pub fn md5_bytes(data: &[u8]) -> [u8; 16] {
    let mut h = Md5Hasher::new();
    h.update(data);
    h.finalize()
}

/// On-device checksum algorithm recorded in `X5_BACKUP/MTD/{sha256sums,md5sums}.txt` and `DONE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MtdReceiptAlgorithm {
    /// On-device `sha256sum` -> `sha256sums.txt`.
    #[default]
    Sha256,
    /// On-device BusyBox v1.23.2 `md5sum` -> `md5sums.txt` (stock `Ver.2.00` rootfs fallback;
    /// primary manifest digest remains host-computed SHA-256).
    Md5,
}

/// On-device digest receipt paired with a dumped `/dev/mtd*` image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtdDeviceDigest {
    /// 32-byte digest from `MTD/sha256sums.txt`.
    Sha256([u8; 32]),
    /// 16-byte digest from `MTD/md5sums.txt` (BusyBox v1.23.2 fallback).
    Md5([u8; 16]),
}

impl MtdDeviceDigest {
    pub const fn algorithm(&self) -> MtdReceiptAlgorithm {
        match self {
            Self::Sha256(_) => MtdReceiptAlgorithm::Sha256,
            Self::Md5(_) => MtdReceiptAlgorithm::Md5,
        }
    }
}

/// Parsed entry from Linux `/proc/mtd` (`mtd<N>: <size_hex> <erasesize_hex> "<name>"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcMtdEntry {
    /// Canonical dump filename (`"mtd<N>.bin"`).
    pub filename: String,
    /// Device name (`"mtd<N>"`).
    pub dev: String,
    /// Exact partition size in bytes.
    pub size: u64,
    /// Eraseblock size in bytes.
    pub erasesize: u64,
    /// Partition label (without surrounding quotes).
    pub label: String,
}

/// Parsed completion sentinel written atomically to `X5_BACKUP/MTD/DONE` by [`DUMP_MTD_SCRIPT`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtdDoneSentinel {
    pub count: usize,
    pub algorithm: MtdReceiptAlgorithm,
}

fn parse_checksum_lines<const N: usize>(
    text: &str,
    file_label: &str,
    algo_label: &str,
    decode: fn(&str) -> Option<[u8; N]>,
) -> Result<Vec<(String, [u8; N])>> {
    let mut out: Vec<(String, [u8; N])> = Vec::new();
    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let hex = parts.next().ok_or_else(|| {
            X5Error::BackupMtdMismatch(format!("malformed {file_label} line {}", line_no + 1))
        })?;
        let name_raw = parts.next().ok_or_else(|| {
            X5Error::BackupMtdMismatch(format!(
                "missing filename on {file_label} line {}",
                line_no + 1
            ))
        })?;
        if parts.next().is_some() {
            return Err(X5Error::BackupMtdMismatch(format!(
                "unexpected trailing tokens on {file_label} line {}",
                line_no + 1
            )));
        }
        let digest = decode(hex).ok_or_else(|| {
            X5Error::BackupMtdMismatch(format!(
                "invalid {algo_label} hex on {file_label} line {}",
                line_no + 1
            ))
        })?;
        let unstarred = name_raw.strip_prefix('*').unwrap_or(name_raw);
        if unstarred.contains('\\') || unstarred.split('/').any(|seg| seg == "..") {
            return Err(X5Error::BackupMtdMismatch(format!(
                "path traversal in {file_label} line {}: {name_raw:?}",
                line_no + 1
            )));
        }
        let name = unstarred.rsplit('/').next().unwrap_or(unstarred);
        if name.is_empty() || name == "." {
            return Err(X5Error::BackupMtdMismatch(format!(
                "unsafe filename in {file_label} line {}",
                line_no + 1
            )));
        }
        if out.iter().any(|(existing, _)| existing == name) {
            return Err(X5Error::BackupMtdMismatch(format!(
                "duplicate filename {name:?} in {file_label} line {}",
                line_no + 1
            )));
        }
        out.push((name.to_string(), digest));
    }
    if out.is_empty() {
        return Err(X5Error::BackupMtdMismatch(format!(
            "{file_label} contains zero MTD partition entries"
        )));
    }
    Ok(out)
}

/// Parse an on-device `sha256sums.txt` receipt (`<64-hex>  <filename>` per line).
pub fn parse_sha256sums(text: &str) -> Result<Vec<(String, [u8; 32])>> {
    parse_checksum_lines(text, "sha256sums.txt", "SHA-256", hex_decode_32)
}

/// Parse an on-device BusyBox `md5sums.txt` receipt (`<32-hex>  <filename>` per line).
pub fn parse_md5sums(text: &str) -> Result<Vec<(String, [u8; 16])>> {
    parse_checksum_lines(text, "md5sums.txt", "MD5", hex_decode_16)
}

/// Parse Linux `/proc/mtd` (`proc_mtd.txt`) to cross-check dumped partition names and exact byte
/// sizes against the camera kernel's MTD table.
pub fn parse_proc_mtd(text: &str) -> Result<Vec<ProcMtdEntry>> {
    let mut out = Vec::new();
    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with("dev:") {
            continue;
        }
        let Some((dev_raw, rest)) = line.split_once(':') else {
            return Err(X5Error::BackupMtdMismatch(format!(
                "malformed proc_mtd.txt line {}: missing ':'",
                line_no + 1
            )));
        };
        let dev = dev_raw.trim();
        let Some(idx_str) = dev.strip_prefix("mtd") else {
            return Err(X5Error::BackupMtdMismatch(format!(
                "unexpected device {dev:?} on proc_mtd.txt line {}",
                line_no + 1
            )));
        };
        if idx_str.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
            return Err(X5Error::BackupMtdMismatch(format!(
                "invalid MTD index {dev:?} on proc_mtd.txt line {}",
                line_no + 1
            )));
        }
        let mut fields = rest.trim().splitn(3, char::is_whitespace);
        let size_hex = fields.next().filter(|s| !s.is_empty()).ok_or_else(|| {
            X5Error::BackupMtdMismatch(format!("missing size on proc_mtd.txt line {}", line_no + 1))
        })?;
        let rest_after_size = rest.trim()[size_hex.len()..].trim_start();
        let mut fields2 = rest_after_size.splitn(2, char::is_whitespace);
        let erase_hex = fields2.next().filter(|s| !s.is_empty()).ok_or_else(|| {
            X5Error::BackupMtdMismatch(format!(
                "missing erasesize on proc_mtd.txt line {}",
                line_no + 1
            ))
        })?;
        let label_raw = fields2.next().unwrap_or("").trim();
        let size = u64::from_str_radix(size_hex, 16).map_err(|_| {
            X5Error::BackupMtdMismatch(format!(
                "invalid hex size {size_hex:?} on proc_mtd.txt line {}",
                line_no + 1
            ))
        })?;
        let erasesize = u64::from_str_radix(erase_hex, 16).map_err(|_| {
            X5Error::BackupMtdMismatch(format!(
                "invalid hex erasesize {erase_hex:?} on proc_mtd.txt line {}",
                line_no + 1
            ))
        })?;
        if size == 0 {
            return Err(X5Error::BackupMtdMismatch(format!(
                "zero-byte partition {dev:?} on proc_mtd.txt line {}",
                line_no + 1
            )));
        }
        let label = label_raw
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(label_raw)
            .to_string();
        let filename = format!("{dev}.bin");
        if out.iter().any(|e: &ProcMtdEntry| e.dev == dev) {
            return Err(X5Error::BackupMtdMismatch(format!(
                "duplicate partition {dev:?} on proc_mtd.txt line {}",
                line_no + 1
            )));
        }
        out.push(ProcMtdEntry {
            filename,
            dev: dev.to_string(),
            size,
            erasesize,
            label,
        });
    }
    if out.is_empty() {
        return Err(X5Error::BackupMtdMismatch(
            "proc_mtd.txt contains zero mtd partitions".to_string(),
        ));
    }
    Ok(out)
}

/// Parse the atomic `X5_BACKUP/MTD/DONE` sentinel (`ok count=<N> hash=<sha256sum|md5sum>`).
pub fn parse_mtd_done_sentinel(text: &str) -> Result<MtdDoneSentinel> {
    let line = text.trim();
    let mut parts = line.split_ascii_whitespace();
    if parts.next() != Some("ok") {
        return Err(X5Error::BackupMtdMismatch(format!(
            "invalid MTD/DONE completion sentinel: {line:?}"
        )));
    }
    let mut count: Option<usize> = None;
    let mut algorithm: Option<MtdReceiptAlgorithm> = None;
    for kv in parts {
        if let Some(v) = kv.strip_prefix("count=") {
            let parsed: usize = v
                .parse()
                .map_err(|_| X5Error::BackupMtdMismatch(format!("invalid MTD/DONE count={v:?}")))?;
            if parsed == 0 || count.replace(parsed).is_some() {
                return Err(X5Error::BackupMtdMismatch(format!(
                    "invalid or duplicate MTD/DONE count={v:?}"
                )));
            }
        } else if let Some(v) = kv.strip_prefix("hash=") {
            let algo = match v {
                "sha256sum" => MtdReceiptAlgorithm::Sha256,
                "md5sum" => MtdReceiptAlgorithm::Md5,
                _ => {
                    return Err(X5Error::BackupMtdMismatch(format!(
                        "unsupported MTD/DONE hash={v:?}"
                    )));
                }
            };
            if algorithm.replace(algo).is_some() {
                return Err(X5Error::BackupMtdMismatch(
                    "duplicate MTD/DONE hash field".to_string(),
                ));
            }
        } else {
            return Err(X5Error::BackupMtdMismatch(format!(
                "unexpected token {kv:?} in MTD/DONE sentinel"
            )));
        }
    }
    match (count, algorithm) {
        (Some(count), Some(algorithm)) => Ok(MtdDoneSentinel { count, algorithm }),
        _ => Err(X5Error::BackupMtdMismatch(
            "incomplete MTD/DONE sentinel (expected `ok count=<N> hash=<sha256sum|md5sum>`)"
                .to_string(),
        )),
    }
}

// ---------------------------------------------------------------------------
// Tier 0 — RAM-Only Sidecar `.RAW` Trial (`0` NAND writes, SPEC.md §4.1, `G3`)
// ---------------------------------------------------------------------------

/// USB control transport selection for Tier 0 (`SPEC.md` §3.3, §4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlTransportKind {
    /// Primary Path 1A: `2aad:6500` EP0 Vendor OUT `0xC2` + Vendor IN `0xC0`/`0x0049`.
    #[default]
    ApiTest,
    /// Fallback Path 1B: `2aad:6503` UVC Extension Unit `SET_CUR` `CS = 0x1C`.
    Uvc,
}

/// Options for Tier-0 RAM-only `raw 1` / `raw 0` execution (`0` NAND writes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tier0Config {
    pub enable: bool,
    /// If `true` (and `enable == true`), also send `mode 0x21` and `snap` for a `Clbt` test shot.
    pub trigger_capture: bool,
    pub transport: ControlTransportKind,
    pub poll_policy: PollPolicy,
}

impl Default for Tier0Config {
    fn default() -> Self {
        Self {
            enable: true,
            trigger_capture: false,
            transport: ControlTransportKind::ApiTest,
            poll_policy: PollPolicy::DEFAULT,
        }
    }
}

/// Receipt from a Tier-0 RAM-only USB command sequence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tier0CommandReceipt {
    pub enabled: bool,
    pub capture_triggered: bool,
    pub transport: ControlTransportKind,
    pub commands_sent: Vec<String>,
    pub nand_bytes_written: u64,
}

/// Execute Tier-0 RAM-only sidecar `.RAW` toggle (`raw 1` / `raw 0`, `0` NAND writes, `§4.1`).
pub fn execute_tier0_trial<T: UsbTransport>(
    transport: &mut T,
    config: &Tier0Config,
) -> Result<Tier0CommandReceipt> {
    let mut cmds = vec![cmd_raw(config.enable)];
    if config.enable && config.trigger_capture {
        cmds.push(cmd_mode_still_snap());
        cmds.push(cmd_snap());
    }

    let mut sent = Vec::with_capacity(cmds.len());
    match config.transport {
        ControlTransportKind::ApiTest => {
            let snap_cmd = cmd_snap();
            let mut session = CommandSession::open_apitest(transport)?;
            for cmd in &cmds {
                let policy = if cmd.as_str() == snap_cmd.as_str() {
                    PollPolicy::LONG_IO
                } else {
                    config.poll_policy
                };
                session.exec_threadx(cmd, policy)?;
                sent.push(cmd.as_str().to_string());
            }
        }
        ControlTransportKind::Uvc => {
            for cmd in &cmds {
                let uvc = UvcCmd::new(cmd.as_str())?;
                exec_uvc_command(transport, &uvc)?;
                sent.push(cmd.as_str().to_string());
            }
        }
    }

    Ok(Tier0CommandReceipt {
        enabled: config.enable,
        capture_triggered: config.enable && config.trigger_capture,
        transport: config.transport,
        commands_sent: sent,
        nand_bytes_written: 0,
    })
}

/// Gate `G3` witness: verified Tier-0 `DSCFxxxx.RAW` captured and round-tripped through `raw2dng`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tier0RawReceipt {
    pub raw_size: usize,
    pub raw_sha256: String,
    pub even_w: u16,
    pub buf_h: u16,
    pub active_w: u16,
    pub active_h: u16,
    pub cfa: CfaPattern,
    pub dng_roundtrip_ok: bool,
}

impl Tier0RawReceipt {
    /// Validate structural invariants of a Gate `G3` receipt.
    pub fn check(&self) -> Result<()> {
        if !self.dng_roundtrip_ok {
            return Err(X5Error::Tier0NotVerified(
                "Tier-0 RAW did not complete raw2dng round-trip verification".to_string(),
            ));
        }
        if hex_decode_32(&self.raw_sha256).is_none() {
            return Err(X5Error::Tier0NotVerified(
                "Tier-0 RAW SHA-256 is invalid".to_string(),
            ));
        }
        if self.active_w == 0
            || self.active_h == 0
            || self.even_w < self.active_w
            || !self.even_w.is_multiple_of(2)
            || self.buf_h < self.active_h
        {
            return Err(X5Error::Tier0NotVerified(
                "Tier-0 RAW dimensions invalid".to_string(),
            ));
        }
        let expected = (self.even_w as usize)
            .checked_mul(2)
            .and_then(|s| s.checked_mul(self.buf_h as usize))
            .and_then(|p| p.checked_add(RAW_TRAILER_SIZE))
            .ok_or_else(|| X5Error::Tier0NotVerified("Tier-0 RAW size overflow".to_string()))?;
        if self.raw_size != expected {
            return Err(X5Error::Tier0NotVerified(format!(
                "Tier-0 RAW size {} != expected {expected}",
                self.raw_size
            )));
        }
        Ok(())
    }
}

/// Validate a captured Tier-0 `DSCFxxxx.RAW` file (`{iCatCh}` + exact size + `raw2dng` round-trip)
/// to satisfy Gate `G3` (`SPEC.md` §5.2).
pub fn verify_tier0_raw_capture(raw_bytes: &[u8]) -> Result<Tier0RawReceipt> {
    let inputs = Raw2DngInputs {
        raw_bytes,
        ..Default::default()
    };
    let out = convert_raw_to_dng(&inputs, &DngOptions::default())?;
    let sha = sha256_bytes(raw_bytes);
    Ok(Tier0RawReceipt {
        raw_size: raw_bytes.len(),
        raw_sha256: hex_encode_32(&sha),
        even_w: out.trailer.even_w,
        buf_h: out.trailer.buf_h,
        active_w: out.trailer.active_w,
        active_h: out.trailer.active_h,
        cfa: out.trailer.cfa,
        dng_roundtrip_ok: true,
    })
}

// ---------------------------------------------------------------------------
// Tier 1 — Mandatory Read-Only Calibration & NAND Backup (`SPEC.md` §4.2, `G2`, `G4`)
// ---------------------------------------------------------------------------

/// Linux `uid=0` `root` bridge selection for Tier-1 MTD dump (`SPEC.md` §3.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinuxRootBridge {
    /// Bridge #1 (default): EP0 `0xC2` `wValue = 1` -> `AbilityWiFi` (`1 <= L <= 58`).
    #[default]
    AbilityWifi,
    /// Bridge #2 (independent backup): `wValue = 0` `wifi linux 5 <tok>` -> `systemipcd` (`<= 61`).
    SystemIpcd,
}

/// Configuration for the read-only Tier-1 on-camera dump sequence (`0` NAND writes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tier1DumpConfig {
    pub fw1_scratch_va: u32,
    pub linux_bridge: LinuxRootBridge,
    pub fast_poll: PollPolicy,
    pub long_poll: PollPolicy,
}

impl Default for Tier1DumpConfig {
    fn default() -> Self {
        Self {
            fw1_scratch_va: DEFAULT_FW1_SCRATCH_VA,
            linux_bridge: LinuxRootBridge::AbilityWifi,
            fast_poll: PollPolicy::DEFAULT,
            long_poll: PollPolicy::LONG_IO,
        }
    }
}

/// Receipt from the on-camera read-only Tier-1 USB dump sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tier1DumpReceipt {
    pub pass1_vfs_copies: usize,
    pub pass2_vfs_copies: usize,
    pub fw1_dumped_to: String,
    pub mtd_script_invoked: bool,
    pub total_commands_acked: u32,
    pub nand_bytes_written: u64,
}

fn sd_vfs_backup_path(pass: u8, rel: &str) -> String {
    let root = if pass == 1 {
        r"D:\X5_BACKUP\VFS\"
    } else {
        r"D:\X5_BACKUP\VFS_P2\"
    };
    let mut s = String::with_capacity(root.len() + rel.len());
    s.push_str(root);
    for ch in rel.chars() {
        s.push(if ch == '/' { '\\' } else { ch });
    }
    s
}

/// Execute the full read-only Tier-1 backup sequence over `2aad:6500` (`0` NAND writes, `§4.2`):
///
/// 1. Pass-1 `cmd> copy` of all 21 `HDR3` files + `LENIQ.BIN` + standalone `COLDDATA.BIN`/`BADPIX.BIN`.
/// 2. Pass-2 independent `cmd> copy` of every critical per-camera file for two-pass hash comparison.
/// 3. `cmd> rsvhdr`, `rsvfwr <scratch_va> 0x0e38400`, and `write D:\X5_BACKUP\NAND\FW1.BIN ...`.
/// 4. `cmd> wifi linux 1`, 5 s settle, two `<= 58`-B `/media/diskd` mount packets, 1 s settle, and
///    `sh /media/diskd/X5_BACKUP/dump_mtd.sh` (`37` B `<= 58` B).
pub fn execute_tier1_camera_dump<T: UsbTransport>(
    transport: &mut T,
    config: &Tier1DumpConfig,
) -> Result<Tier1DumpReceipt> {
    // Pre-build and validate every single command before sending the first USB packet.
    let mut pass1_cmds = Vec::with_capacity(HDR3_SPECS.len() + EXTRA_VFS_SPECS.len());
    let mut pass2_cmds = Vec::new();

    for spec in &HDR3_SPECS {
        pass1_cmds.push(cmd_copy_to_sd(
            spec.vfs_path,
            &sd_vfs_backup_path(1, spec.backup_rel_path),
        )?);
        if spec.two_pass_critical {
            pass2_cmds.push(cmd_copy_to_sd(
                spec.vfs_path,
                &sd_vfs_backup_path(2, spec.backup_rel_path),
            )?);
        }
    }
    for extra in &EXTRA_VFS_SPECS {
        pass1_cmds.push(cmd_copy_to_sd(
            extra.vfs_path,
            &sd_vfs_backup_path(1, extra.backup_rel_path),
        )?);
        if extra.two_pass_critical {
            pass2_cmds.push(cmd_copy_to_sd(
                extra.vfs_path,
                &sd_vfs_backup_path(2, extra.backup_rel_path),
            )?);
        }
    }

    let fw1_dst = r"D:\X5_BACKUP\NAND\FW1.BIN";
    let fw1_size = DRAM_CODE_SIZE as u32;
    let rsvhdr_cmd = cmd_rsvhdr();
    let rsvfwr_cmd = cmd_rsvfwr(config.fw1_scratch_va, fw1_size)?;
    let write_fw1_cmd = cmd_write_sd(fw1_dst, config.fw1_scratch_va, fw1_size)?;
    let boot_linux_cmd = cmd_wifi_linux_boot();
    let [mkdir_cmd, ampmount_cmd] = linux_mount_diskd_cmds();
    let run_mtd_linux = linux_run_mtd_backup_cmd();
    let run_mtd_linux5 = linux5_run_mtd_backup_token().to_threadx_cmd();

    let mut session = CommandSession::open_apitest(transport)?;
    // NAND VFS copies include 615,744-B `LSCIQ.BIN` and 104,768-B `LENIQ.BIN`; grant full
    // `LONG_IO` (120 s) headroom so slow SD cards never false-timeout mid-copy.
    for cmd in &pass1_cmds {
        session.exec_threadx(cmd, config.long_poll)?;
    }
    for cmd in &pass2_cmds {
        session.exec_threadx(cmd, config.long_poll)?;
    }

    session.exec_threadx(&rsvhdr_cmd, config.fast_poll)?;
    session.exec_threadx(&rsvfwr_cmd, config.long_poll)?;
    session.exec_threadx(&write_fw1_cmd, config.long_poll)?;

    session.exec_threadx(&boot_linux_cmd, config.long_poll)?;
    session.sleep_ms(LINUX_BOOT_SETTLE_MS);
    session.exec_linux(&mkdir_cmd, config.fast_poll)?;
    session.exec_linux(&ampmount_cmd, config.fast_poll)?;
    session.sleep_ms(LINUX_AMPMOUNT_SETTLE_MS);

    match config.linux_bridge {
        LinuxRootBridge::AbilityWifi => {
            session.exec_linux(&run_mtd_linux, config.long_poll)?;
        }
        LinuxRootBridge::SystemIpcd => {
            session.exec_threadx(&run_mtd_linux5, config.long_poll)?;
        }
    }

    let acked = session.commands_acked();
    Ok(Tier1DumpReceipt {
        pass1_vfs_copies: pass1_cmds.len(),
        pass2_vfs_copies: pass2_cmds.len(),
        fw1_dumped_to: fw1_dst.to_string(),
        mtd_script_invoked: true,
        total_commands_acked: acked,
        nand_bytes_written: 0,
    })
}

/// Manifest record for one backed-up VFS file (`HDR3[0..21]` or supplementary file).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackupFileRecord {
    pub vfs_path: String,
    pub rel_path: String,
    pub mandatory: bool,
    pub two_pass_required: bool,
    pub present: bool,
    pub size: u64,
    pub sha256: Option<String>,
    pub two_pass_verified: bool,
}

/// Manifest record for one backed-up Linux `/dev/mtd*` partition image.
///
/// `sha256` is always the canonical sealed host SHA-256 primary digest; `device_receipt_algo`
/// (and `device_md5` when BusyBox `md5sum` fallback was used on stock `Ver.2.00`) records the
/// verified on-device transport-integrity receipt from `sha256sums.txt` or `md5sums.txt`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MtdPartitionRecord {
    pub name: String,
    pub size: u64,
    pub sha256: String,
    pub device_receipt_algo: MtdReceiptAlgorithm,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_md5: Option<String>,
    pub device_digest_matched: bool,
}

/// Embedded summary of validated `A:\RO_RES\COLD.BIN` (`HDR3[00]`) inside [`BackupManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColdBackupSummary {
    pub total_size: u64,
    pub cold_bin_sha256: String,
    pub colddata_offset: usize,
    pub colddata_size: usize,
    pub colddata_sha256: String,
    pub retail_flag: u8,
    pub usb_mode: u16,
    pub stock_usb_mode: bool,
}

/// Embedded summary of validated `A:\RO_RES\IQ\LSCIQ.BIN` (`HDR3[14]`) inside [`BackupManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LsciqBackupSummary {
    pub total_size: u64,
    pub sha256: String,
    pub table_count: usize,
    pub per_unit_calibrated: bool,
}

/// Exact presence and dual-read SHA-256 verification breakdown over all 21 `SUNP BURN HDR 3`
/// records (`X4`: never conflates absent optional records with saved/verified payloads).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hdr3InventorySummary {
    pub total_records: usize,
    pub present_count: usize,
    pub mandatory_present_count: usize,
    pub optional_present_count: usize,
    pub absent_optional_count: usize,
    pub dual_read_verified_count: usize,
}

impl Hdr3InventorySummary {
    /// Human-readable one-line breakdown:
    /// `"15 present (5 mandatory + 10 optional), 6 optional absent / 21 HDR3 records"`.
    pub fn summary_line(&self) -> String {
        format!(
            "{} present ({} mandatory + {} optional), {} optional absent / {} HDR3 records",
            self.present_count,
            self.mandatory_present_count,
            self.optional_present_count,
            self.absent_optional_count,
            self.total_records
        )
    }
}

/// Embedded summary of live NAND `FW1.BIN` (`DRAM CODE`) and staged recovery `firmware.brn`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BinaryArtifactRecord {
    pub size: u64,
    pub sha256: String,
}

/// Camera-bound, tamper-evident Tier-1 `backup-manifest.json` (`SPEC.md` §4.2, §5.2 `G2`/`G4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackupManifest {
    pub schema_version: u32,
    pub target_model: String,
    pub target_firmware: String,
    /// ISO-8601 UTC creation timestamp supplied by the host shell (e.g. `"2026-12-23T20:00:00Z"`).
    pub created_at_utc: String,
    /// Camera fingerprint = lowercase hex `SHA-256(A:\RO_RES\COLD.BIN)` (`§4.2, §8.2.1`).
    pub camera_fingerprint: String,
    pub cold_bin: ColdBackupSummary,
    pub lsciq: LsciqBackupSummary,
    /// Exactly 21 entries in canonical `SUNP BURN HDR 3` order (`HDR3_SPECS[0..21]`).
    pub hdr3_files: Vec<BackupFileRecord>,
    /// Supplementary VFS entries (`LENIQ.BIN`, standalone `COLDDATA.BIN`, `BADPIX.BIN`).
    pub extra_vfs_files: Vec<BackupFileRecord>,
    /// Live NAND `FW1.BIN` (`14,910,464` B, must equal stock `Ver.2.00` `DRAM CODE` for `G2`/`G4`).
    pub fw1: BinaryArtifactRecord,
    /// Read-only Linux `/dev/mtd*` images (canonical host SHA-256 + verified on-device
    /// `sha256sums.txt` or BusyBox `md5sums.txt` transport receipt).
    pub mtd_partitions: Vec<MtdPartitionRecord>,
    /// Pre-generated unsigned stock recovery `firmware.brn` (`165,794,154` B, `8ccf3478...`).
    pub recovery_brn: BinaryArtifactRecord,
    /// Self-integrity SHA-256 over all preceding manifest fields.
    pub manifest_sha256: String,
}

/// Raw two-pass byte observations for one VFS path fed into [`build_backup_manifest`].
#[derive(Debug, Clone)]
pub struct ObservedVfsFile<'a> {
    pub vfs_path: &'a str,
    pub pass1: Option<&'a [u8]>,
    pub pass2: Option<&'a [u8]>,
}

/// Host-verified MTD partition entry fed into [`build_backup_manifest`].
#[derive(Debug, Clone)]
pub struct ObservedMtdPartition {
    pub name: String,
    pub size: u64,
    /// Canonical primary SHA-256 computed on the host over the copied `mtd<N>.bin`.
    pub host_sha256: [u8; 32],
    /// Host-computed RFC 1321 MD5 (required when `device_digest` is [`MtdDeviceDigest::Md5`]).
    pub host_md5: Option<[u8; 16]>,
    /// On-device checksum receipt from `MTD/sha256sums.txt` or BusyBox `MTD/md5sums.txt`.
    pub device_digest: MtdDeviceDigest,
}

/// Inputs required to construct and verify a Tier-1 [`BackupManifest`] (`SPEC.md` §4.2).
#[derive(Debug, Clone)]
pub struct BackupVerificationInput<'a> {
    pub created_at_utc: String,
    pub vfs_files: Vec<ObservedVfsFile<'a>>,
    pub fw1_size: u64,
    pub fw1_sha256: [u8; 32],
    pub mtd_partitions: Vec<ObservedMtdPartition>,
    /// Optional contents of `MTD/proc_mtd.txt`; when supplied, every kernel `mtd<N>` partition and
    /// its exact byte size must match `mtd_partitions`.
    pub proc_mtd: Option<&'a str>,
    /// Optional contents of atomic `MTD/DONE` sentinel; when supplied, partition count and receipt
    /// algorithm must match `mtd_partitions`.
    pub mtd_done: Option<&'a str>,
    pub recovery_brn_size: u64,
    pub recovery_brn_sha256: [u8; 32],
}

impl BackupManifest {
    fn compute_seal(&self) -> Result<String> {
        #[derive(Serialize)]
        struct CanonicalBody<'a> {
            schema_version: u32,
            target_model: &'a str,
            target_firmware: &'a str,
            created_at_utc: &'a str,
            camera_fingerprint: &'a str,
            cold_bin: &'a ColdBackupSummary,
            lsciq: &'a LsciqBackupSummary,
            hdr3_files: &'a [BackupFileRecord],
            extra_vfs_files: &'a [BackupFileRecord],
            fw1: &'a BinaryArtifactRecord,
            mtd_partitions: &'a [MtdPartitionRecord],
            recovery_brn: &'a BinaryArtifactRecord,
        }
        let body = CanonicalBody {
            schema_version: self.schema_version,
            target_model: &self.target_model,
            target_firmware: &self.target_firmware,
            created_at_utc: &self.created_at_utc,
            camera_fingerprint: &self.camera_fingerprint,
            cold_bin: &self.cold_bin,
            lsciq: &self.lsciq,
            hdr3_files: &self.hdr3_files,
            extra_vfs_files: &self.extra_vfs_files,
            fw1: &self.fw1,
            mtd_partitions: &self.mtd_partitions,
            recovery_brn: &self.recovery_brn,
        };
        let json = serde_json::to_vec(&body)
            .map_err(|e| X5Error::BackupManifestInvalid(format!("seal serialize failed: {e}")))?;
        let mut h = Sha256::new();
        h.update(b"x5-backup-manifest-v1\0");
        h.update(&json);
        let digest: [u8; 32] = h.finalize().into();
        Ok(hex_encode_32(&digest))
    }

    /// Re-verify every Gate `G2` and `G4` invariant on this manifest (including tamper seal, all
    /// 21 `HDR3` paths, mandatory two-pass `COLD.BIN` + `COLDDATA.BIN` @ `+0x80`, `LSCIQ.BIN`,
    /// copy-if-present `COLDDATA.BIN`/`BADPIX.BIN`, stock `FW1` SHA-256, `mtd*`, and recovery
    /// `firmware.brn`).
    pub fn verify(&self) -> Result<()> {
        if self.schema_version != BACKUP_MANIFEST_SCHEMA_VERSION {
            return Err(X5Error::BackupManifestInvalid(format!(
                "unsupported schema_version {} (expected {BACKUP_MANIFEST_SCHEMA_VERSION})",
                self.schema_version
            )));
        }
        if self.target_model != TARGET_CAMERA_MODEL
            || self.target_firmware != TARGET_FIRMWARE_VERSION
        {
            return Err(X5Error::BackupManifestInvalid(format!(
                "manifest target {} {} != expected {TARGET_CAMERA_MODEL} {TARGET_FIRMWARE_VERSION}",
                self.target_model, self.target_firmware
            )));
        }
        if self.created_at_utc.trim().is_empty() {
            return Err(X5Error::BackupManifestInvalid(
                "created_at_utc must be non-empty".to_string(),
            ));
        }

        // Tamper-evident self-hash check.
        let expected_seal = self.compute_seal()?;
        if self.manifest_sha256 != expected_seal {
            return Err(X5Error::BackupManifestInvalid(
                "manifest_sha256 integrity seal mismatch (manifest modified or corrupted)"
                    .to_string(),
            ));
        }

        // Gate G2: live camera FW1 == stock Ver.2.00 DRAM CODE (checked prior to other G4 details
        // only when called after verify_fw1; also enforced unconditionally here).
        self.verify_fw1()?;

        // All 21 HDR3 paths in exact canonical table order.
        if self.hdr3_files.len() != HDR3_ENTRY_COUNT {
            return Err(X5Error::BackupManifestInvalid(format!(
                "hdr3_files has {} entries (expected {HDR3_ENTRY_COUNT})",
                self.hdr3_files.len()
            )));
        }
        for (spec, rec) in HDR3_SPECS.iter().zip(self.hdr3_files.iter()) {
            if rec.vfs_path != spec.vfs_path || rec.rel_path != spec.backup_rel_path {
                return Err(X5Error::BackupManifestInvalid(format!(
                    "HDR3[{:02}] path mismatch: expected {}, got {}",
                    spec.index, spec.vfs_path, rec.vfs_path
                )));
            }
            if rec.mandatory != spec.mandatory || rec.two_pass_required != spec.two_pass_critical {
                return Err(X5Error::BackupManifestInvalid(format!(
                    "HDR3[{:02}] policy flags tampered for {}",
                    spec.index, spec.vfs_path
                )));
            }
            verify_file_record(rec)?;
        }

        // Supplementary VFS files (`LENIQ.BIN`, standalone `COLDDATA.BIN`, `BADPIX.BIN`).
        if self.extra_vfs_files.len() != EXTRA_VFS_SPECS.len() {
            return Err(X5Error::BackupManifestInvalid(format!(
                "extra_vfs_files has {} entries (expected {})",
                self.extra_vfs_files.len(),
                EXTRA_VFS_SPECS.len()
            )));
        }
        for (spec, rec) in EXTRA_VFS_SPECS.iter().zip(self.extra_vfs_files.iter()) {
            if rec.vfs_path != spec.vfs_path
                || rec.rel_path != spec.backup_rel_path
                || rec.two_pass_required != spec.two_pass_critical
            {
                return Err(X5Error::BackupManifestInvalid(format!(
                    "extra VFS entry mismatch for {}",
                    spec.vfs_path
                )));
            }
            verify_file_record(rec)?;
        }

        // COLD.BIN (`HDR3[00]`) + embedded 1,024-B COLDDATA.BIN @ +0x80 + camera fingerprint binding.
        let cold_rec = &self.hdr3_files[0];
        if hex_decode_32(&self.camera_fingerprint).is_none()
            || hex_decode_32(&self.cold_bin.cold_bin_sha256).is_none()
            || hex_decode_32(&self.cold_bin.colddata_sha256).is_none()
        {
            return Err(X5Error::BackupColdInvalid(
                "invalid COLD.BIN / fingerprint SHA-256 hex".to_string(),
            ));
        }
        if self.camera_fingerprint != self.cold_bin.cold_bin_sha256
            || cold_rec.sha256.as_deref() != Some(self.cold_bin.cold_bin_sha256.as_str())
            || cold_rec.size != self.cold_bin.total_size
        {
            return Err(X5Error::BackupColdInvalid(
                "camera_fingerprint does not match HDR3[00] COLD.BIN digest".to_string(),
            ));
        }
        if self.cold_bin.colddata_offset != COLD_BIN_COLDDATA_OFFSET
            || self.cold_bin.colddata_size != COLDDATA_SIZE
        {
            return Err(X5Error::BackupColdInvalid(format!(
                "COLDDATA.BIN offset=0x{:x} size={} (expected 0x{COLD_BIN_COLDDATA_OFFSET:x}, {COLDDATA_SIZE})",
                self.cold_bin.colddata_offset, self.cold_bin.colddata_size
            )));
        }

        // LSCIQ.BIN (`HDR3[14]`) structural binding.
        let lsc_rec = &self.hdr3_files[14];
        if self.lsciq.table_count == 0
            || lsc_rec.sha256.as_deref() != Some(self.lsciq.sha256.as_str())
            || lsc_rec.size != self.lsciq.total_size
        {
            return Err(X5Error::BackupLsciqInvalid(
                "LSCIQ.BIN summary inconsistent with HDR3[14] record".to_string(),
            ));
        }

        // Read-only Linux MTD partitions.
        if self.mtd_partitions.is_empty() {
            return Err(X5Error::BackupMtdMismatch(
                "zero MTD partitions recorded in backup manifest".to_string(),
            ));
        }
        for mtd in &self.mtd_partitions {
            let md5_consistent = match (mtd.device_receipt_algo, mtd.device_md5.as_deref()) {
                (MtdReceiptAlgorithm::Sha256, None) => true,
                (MtdReceiptAlgorithm::Md5, Some(hex16)) => hex_decode_16(hex16).is_some(),
                _ => false,
            };
            if mtd.name.is_empty()
                || mtd.size == 0
                || hex_decode_32(&mtd.sha256).is_none()
                || !mtd.device_digest_matched
                || !md5_consistent
            {
                return Err(X5Error::BackupMtdMismatch(format!(
                    "MTD partition {:?} failed digest verification",
                    mtd.name
                )));
            }
        }

        // Staged stock recovery `firmware.brn` (`165,794,154` B, `8ccf3478...37eca6bb`).
        if self.recovery_brn.size != BRN_SIZE || self.recovery_brn.sha256 != SHA256_STOCK_BRN_HEX {
            return Err(X5Error::BackupRecoveryMissing(format!(
                "expected size={BRN_SIZE} sha256={SHA256_STOCK_BRN_HEX}, got size={} sha256={}",
                self.recovery_brn.size, self.recovery_brn.sha256
            )));
        }

        Ok(())
    }

    /// Gate `G2`: verify camera `FW1.BIN` matches stock `Ver.2.00` `DRAM CODE` bit-for-bit.
    pub fn verify_fw1(&self) -> Result<()> {
        if self.fw1.size != DRAM_CODE_SIZE || self.fw1.sha256 != SHA256_STOCK_DRAM_CODE_HEX {
            return Err(X5Error::BackupFw1Mismatch {
                detail: format!(
                    "size={} sha256={} (expected size={DRAM_CODE_SIZE} sha256={SHA256_STOCK_DRAM_CODE_HEX})",
                    self.fw1.size, self.fw1.sha256
                ),
            });
        }
        Ok(())
    }

    /// First 8 lowercase hex characters of `camera_fingerprint` for `x5-backup-<YYYYMMDD>-<fp8>`.
    pub fn short_fingerprint(&self) -> &str {
        &self.camera_fingerprint[..self.camera_fingerprint.len().min(8)]
    }

    /// Exact `HDR3` calibration/user-data presence and dual-read verification breakdown across all
    /// 21 `SUNP BURN HDR 3` records (`X4`).
    pub fn hdr3_inventory(&self) -> Hdr3InventorySummary {
        let total_records = self.hdr3_files.len();
        let mandatory_present_count = self
            .hdr3_files
            .iter()
            .filter(|f| f.present && f.mandatory)
            .count();
        let optional_present_count = self
            .hdr3_files
            .iter()
            .filter(|f| f.present && !f.mandatory)
            .count();
        let present_count = mandatory_present_count + optional_present_count;
        let absent_optional_count = self
            .hdr3_files
            .iter()
            .filter(|f| !f.present && !f.mandatory)
            .count();
        let dual_read_verified_count = self
            .hdr3_files
            .iter()
            .filter(|f| f.present && f.two_pass_verified)
            .count();
        Hdr3InventorySummary {
            total_records,
            present_count,
            mandatory_present_count,
            optional_present_count,
            absent_optional_count,
            dual_read_verified_count,
        }
    }

    pub fn to_json_pretty(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| X5Error::BackupManifestInvalid(format!("serialize failed: {e}")))
    }

    /// Parse and immediately verify a `backup-manifest.json` string (fail-closed at boundary).
    pub fn from_json_verified(json: &str) -> Result<Self> {
        let manifest: Self = serde_json::from_str(json)
            .map_err(|e| X5Error::BackupManifestInvalid(format!("JSON parse failed: {e}")))?;
        manifest.verify()?;
        Ok(manifest)
    }
}

fn verify_file_record(rec: &BackupFileRecord) -> Result<()> {
    if !rec.present {
        if rec.mandatory {
            return Err(X5Error::BackupMissingFile {
                path: rec.vfs_path.clone(),
            });
        }
        if rec.size != 0 || rec.sha256.is_some() || rec.two_pass_verified {
            return Err(X5Error::BackupManifestInvalid(format!(
                "absent file {} has non-empty size/sha256",
                rec.vfs_path
            )));
        }
        return Ok(());
    }
    let Some(ref hex) = rec.sha256 else {
        return Err(X5Error::BackupManifestInvalid(format!(
            "present file {} is missing sha256",
            rec.vfs_path
        )));
    };
    if hex_decode_32(hex).is_none() {
        return Err(X5Error::BackupManifestInvalid(format!(
            "present file {} has invalid sha256 hex",
            rec.vfs_path
        )));
    }
    if rec.two_pass_required && !rec.two_pass_verified {
        return Err(X5Error::BackupHashMismatch {
            path: rec.vfs_path.clone(),
            expected: hex.clone(),
            actual: "<missing-pass-2>".to_string(),
        });
    }
    Ok(())
}

fn build_vfs_record(
    vfs_path: &str,
    rel_path: &str,
    mandatory: bool,
    two_pass_required: bool,
    obs: Option<&ObservedVfsFile<'_>>,
) -> Result<BackupFileRecord> {
    let pass1 = obs.and_then(|o| o.pass1);
    let pass2 = obs.and_then(|o| o.pass2);
    match pass1 {
        None => {
            if mandatory {
                return Err(X5Error::BackupMissingFile {
                    path: vfs_path.to_string(),
                });
            }
            if pass2.is_some() {
                return Err(X5Error::BackupHashMismatch {
                    path: vfs_path.to_string(),
                    expected: "<absent-in-pass-1>".to_string(),
                    actual: "<present-in-pass-2>".to_string(),
                });
            }
            Ok(BackupFileRecord {
                vfs_path: vfs_path.to_string(),
                rel_path: rel_path.to_string(),
                mandatory,
                two_pass_required,
                present: false,
                size: 0,
                sha256: None,
                two_pass_verified: false,
            })
        }
        Some(p1) => {
            let h1 = hex_encode_32(&sha256_bytes(p1));
            let two_pass_verified = match pass2 {
                Some(p2) => {
                    let h2 = hex_encode_32(&sha256_bytes(p2));
                    if p1.len() != p2.len() || h1 != h2 {
                        return Err(X5Error::BackupHashMismatch {
                            path: vfs_path.to_string(),
                            expected: h1,
                            actual: h2,
                        });
                    }
                    true
                }
                None if two_pass_required => {
                    return Err(X5Error::BackupHashMismatch {
                        path: vfs_path.to_string(),
                        expected: h1,
                        actual: "<missing-pass-2>".to_string(),
                    });
                }
                None => false,
            };
            Ok(BackupFileRecord {
                vfs_path: vfs_path.to_string(),
                rel_path: rel_path.to_string(),
                mandatory,
                two_pass_required,
                present: true,
                size: p1.len() as u64,
                sha256: Some(h1),
                two_pass_verified,
            })
        }
    }
}

/// Verify a complete Tier-1 backup snapshot (two-pass `HDR3` digests, `COLD.BIN` `FIF1` +
/// `COLDDATA.BIN` @ `+0x80`, `LSCIQ.BIN` `FIF1`, optional `LENIQ.BIN`/`COLDDATA.BIN`/`BADPIX.BIN`,
/// live `FW1.BIN == stock Ver.2.00 DRAM CODE`, on-device `mtd*` digests, and staged recovery
/// `firmware.brn`) and seal a camera-bound [`BackupManifest`] (`SPEC.md` §4.2, `G2`, `G4`).
pub fn build_backup_manifest(input: &BackupVerificationInput<'_>) -> Result<BackupManifest> {
    let find_obs = |vfs: &str| input.vfs_files.iter().find(|o| o.vfs_path == vfs);

    let mut hdr3_files = Vec::with_capacity(HDR3_ENTRY_COUNT);
    for spec in &HDR3_SPECS {
        hdr3_files.push(build_vfs_record(
            spec.vfs_path,
            spec.backup_rel_path,
            spec.mandatory,
            spec.two_pass_critical,
            find_obs(spec.vfs_path),
        )?);
    }

    let mut extra_vfs_files = Vec::with_capacity(EXTRA_VFS_SPECS.len());
    for spec in &EXTRA_VFS_SPECS {
        extra_vfs_files.push(build_vfs_record(
            spec.vfs_path,
            spec.backup_rel_path,
            false,
            spec.two_pass_critical,
            find_obs(spec.vfs_path),
        )?);
    }

    // Parse & validate mandatory COLD.BIN (`HDR3[00]`, FIF1 w/ 1,024-B COLDDATA.BIN @ +0x80).
    let cold_bytes = find_obs(COLD_BIN_VFS_PATH)
        .and_then(|o| o.pass1)
        .ok_or_else(|| X5Error::BackupMissingFile {
            path: COLD_BIN_VFS_PATH.to_string(),
        })?;
    let cold = ColdBinInfo::parse(cold_bytes)?;
    let cold_sha_hex = hex_encode_32(&cold.cold_bin_sha256);
    let cold_summary = ColdBackupSummary {
        total_size: cold.total_size as u64,
        cold_bin_sha256: cold_sha_hex.clone(),
        colddata_offset: cold.colddata_offset,
        colddata_size: COLDDATA_SIZE,
        colddata_sha256: hex_encode_32(&cold.colddata_sha256),
        retail_flag: cold.retail_flag,
        usb_mode: cold.usb_mode,
        stock_usb_mode: cold.is_stock_usb_mode(),
    };

    // If standalone `A:\RO_RES\COLDDATA.BIN` exists, verify it is exactly 1,024 bytes.
    if let Some(standalone_cd) = find_obs(STANDALONE_COLDDATA_VFS_PATH).and_then(|o| o.pass1) {
        if standalone_cd.len() != COLDDATA_SIZE {
            return Err(X5Error::BackupColdInvalid(format!(
                "standalone COLDDATA.BIN is {} bytes (expected {COLDDATA_SIZE})",
                standalone_cd.len()
            )));
        }
    }

    // Parse & validate mandatory LSCIQ.BIN (`HDR3[14]`, FIF1 6500/0x0020 integrity).
    let lsc_bytes = find_obs(LSCIQ_VFS_PATH)
        .and_then(|o| o.pass1)
        .ok_or_else(|| X5Error::BackupMissingFile {
            path: LSCIQ_VFS_PATH.to_string(),
        })?;
    let lsc =
        LscArchive::parse(lsc_bytes).map_err(|e| X5Error::BackupLsciqInvalid(e.to_string()))?;
    let lsciq_summary = LsciqBackupSummary {
        total_size: lsc_bytes.len() as u64,
        sha256: hex_encode_32(&sha256_bytes(lsc_bytes)),
        table_count: lsc.tables.len(),
        per_unit_calibrated: lsc.has_calibrated_per_unit(),
    };

    // If optional `A:\RO_RES\IQ\LENIQ.BIN` is present, verify its FIF1 structure too.
    if let Some(leniq_bytes) = find_obs(LENIQ_VFS_PATH).and_then(|o| o.pass1) {
        let _ = LeniqArchive::parse(leniq_bytes)?;
    }

    // Gate G2/G4: FW1.BIN must equal exact stock Ver.2.00 DRAM CODE.
    if input.fw1_size != DRAM_CODE_SIZE || input.fw1_sha256 != SHA256_STOCK_DRAM_CODE {
        return Err(X5Error::BackupFw1Mismatch {
            detail: format!(
                "size={} sha256={} (expected size={DRAM_CODE_SIZE} sha256={SHA256_STOCK_DRAM_CODE_HEX})",
                input.fw1_size,
                hex_encode_32(&input.fw1_sha256)
            ),
        });
    }

    // Verify every MTD partition host digest equals on-device `sha256sum` or BusyBox `md5sum`
    // receipt, while always sealing host SHA-256 as the primary canonical digest.
    if input.mtd_partitions.is_empty() {
        return Err(X5Error::BackupMtdMismatch(
            "at least one verified /dev/mtd* partition dump is required".to_string(),
        ));
    }
    let done_sentinel = input.mtd_done.map(parse_mtd_done_sentinel).transpose()?;
    if let Some(done) = done_sentinel {
        if done.count != input.mtd_partitions.len() {
            return Err(X5Error::BackupMtdMismatch(format!(
                "MTD/DONE count {} != observed partition count {}",
                done.count,
                input.mtd_partitions.len()
            )));
        }
    }
    let mut mtd_partitions = Vec::with_capacity(input.mtd_partitions.len());
    for part in &input.mtd_partitions {
        if part.name.is_empty()
            || part.name.contains('/')
            || part.name.contains('\\')
            || part.name.contains("..")
        {
            return Err(X5Error::BackupMtdMismatch(format!(
                "invalid MTD partition filename {:?}",
                part.name
            )));
        }
        if part.size == 0 {
            return Err(X5Error::BackupMtdMismatch(format!(
                "MTD partition {:?} is 0 bytes",
                part.name
            )));
        }
        if mtd_partitions
            .iter()
            .any(|rec: &MtdPartitionRecord| rec.name == part.name)
        {
            return Err(X5Error::BackupMtdMismatch(format!(
                "duplicate MTD partition {:?}",
                part.name
            )));
        }
        if let Some(done) = done_sentinel {
            if done.algorithm != part.device_digest.algorithm() {
                return Err(X5Error::BackupMtdMismatch(format!(
                    "MTD partition {:?} receipt algorithm {:?} != MTD/DONE algorithm {:?}",
                    part.name,
                    part.device_digest.algorithm(),
                    done.algorithm
                )));
            }
        }
        let (device_receipt_algo, device_md5) = match part.device_digest {
            MtdDeviceDigest::Sha256(device_sha256) => {
                if part.host_sha256 != device_sha256 {
                    return Err(X5Error::BackupHashMismatch {
                        path: format!("MTD/{}", part.name),
                        expected: hex_encode_32(&device_sha256),
                        actual: hex_encode_32(&part.host_sha256),
                    });
                }
                (MtdReceiptAlgorithm::Sha256, None)
            }
            MtdDeviceDigest::Md5(device_md5) => {
                let host_md5 = part.host_md5.ok_or_else(|| {
                    X5Error::BackupMtdMismatch(format!(
                        "MTD partition {:?} uses BusyBox md5sums.txt receipt but host_md5 is missing",
                        part.name
                    ))
                })?;
                if host_md5 != device_md5 {
                    return Err(X5Error::BackupHashMismatch {
                        path: format!("MTD/{}", part.name),
                        expected: hex_encode_16(&device_md5),
                        actual: hex_encode_16(&host_md5),
                    });
                }
                (MtdReceiptAlgorithm::Md5, Some(hex_encode_16(&host_md5)))
            }
        };
        mtd_partitions.push(MtdPartitionRecord {
            name: part.name.clone(),
            size: part.size,
            sha256: hex_encode_32(&part.host_sha256),
            device_receipt_algo,
            device_md5,
            device_digest_matched: true,
        });
    }
    if let Some(proc_mtd_text) = input.proc_mtd {
        let declared = parse_proc_mtd(proc_mtd_text)?;
        if declared.len() != mtd_partitions.len() {
            return Err(X5Error::BackupMtdMismatch(format!(
                "proc_mtd.txt declares {} partition(s) but {} dump(s) observed",
                declared.len(),
                mtd_partitions.len()
            )));
        }
        for entry in &declared {
            let obs = mtd_partitions
                .iter()
                .find(|p| p.name == entry.filename)
                .ok_or_else(|| {
                    X5Error::BackupMtdMismatch(format!(
                        "missing MTD dump {} ({:?}) declared in proc_mtd.txt",
                        entry.filename, entry.label
                    ))
                })?;
            if obs.size != entry.size {
                return Err(X5Error::BackupMtdMismatch(format!(
                    "MTD/{} size {} B != proc_mtd.txt declared size {} B (0x{:x})",
                    entry.filename, obs.size, entry.size, entry.size
                )));
            }
        }
    }

    // Recovery `firmware.brn` must equal exact truncated stock Ver.2.00 SUNP BURN FILE.
    if input.recovery_brn_size != BRN_SIZE || input.recovery_brn_sha256 != SHA256_STOCK_BRN {
        return Err(X5Error::BackupRecoveryMissing(format!(
            "size={} sha256={} (expected size={BRN_SIZE} sha256={SHA256_STOCK_BRN_HEX})",
            input.recovery_brn_size,
            hex_encode_32(&input.recovery_brn_sha256)
        )));
    }

    let mut manifest = BackupManifest {
        schema_version: BACKUP_MANIFEST_SCHEMA_VERSION,
        target_model: TARGET_CAMERA_MODEL.to_string(),
        target_firmware: TARGET_FIRMWARE_VERSION.to_string(),
        created_at_utc: input.created_at_utc.clone(),
        camera_fingerprint: cold_sha_hex,
        cold_bin: cold_summary,
        lsciq: lsciq_summary,
        hdr3_files,
        extra_vfs_files,
        fw1: BinaryArtifactRecord {
            size: input.fw1_size,
            sha256: hex_encode_32(&input.fw1_sha256),
        },
        mtd_partitions,
        recovery_brn: BinaryArtifactRecord {
            size: input.recovery_brn_size,
            sha256: hex_encode_32(&input.recovery_brn_sha256),
        },
        manifest_sha256: String::new(),
    };
    manifest.manifest_sha256 = manifest.compute_seal()?;
    manifest.verify()?;
    Ok(manifest)
}

/// Host-relative SD card directory where [`execute_hdr3_restore`] dumps immediate post-copy NAND
/// read-backs for byte-for-byte verification (`D:\X5_BACKUP\VFS_VERIFY\`).
pub const HDR3_RESTORE_VERIFY_REL_DIR: &str = "X5_BACKUP/VFS_VERIFY";

/// Observed size and SHA-256 of a per-camera calibration file on the SD card, used both before
/// Path `R3` (`X5_BACKUP/VFS/**`) and after post-copy NAND read-back (`X5_BACKUP/VFS_VERIFY/**`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hdr3FileDigest {
    pub vfs_path: String,
    pub size: u64,
    pub sha256: String,
}

impl Hdr3FileDigest {
    /// Compute the canonical [`Hdr3FileDigest`] for `bytes` associated with camera `vfs_path`.
    pub fn from_bytes(vfs_path: impl Into<String>, bytes: &[u8]) -> Self {
        Self {
            vfs_path: vfs_path.into(),
            size: bytes.len() as u64,
            sha256: hex_encode_32(&sha256_bytes(bytes)),
        }
    }
}

/// Receipt from [`execute_hdr3_restore`] after all verified SD-to-NAND `copy` commands and
/// immediate NAND-to-SD read-back `copy` commands acknowledge cleanly (`SPEC.md` §5.3, §5.5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hdr3RestoreReceipt {
    pub restored_files: usize,
    pub readback_dumped_files: usize,
    pub verify_sd_vfs_dir: String,
    pub camera_fingerprint: String,
}

fn sd_vfs_restore_verify_path(rel: &str) -> String {
    let root = r"D:\X5_BACKUP\VFS_VERIFY\";
    let mut s = String::with_capacity(root.len() + rel.len());
    s.push_str(root);
    for ch in rel.chars() {
        s.push(if ch == '/' { '\\' } else { ch });
    }
    s
}

/// Return the ordered list of present per-camera `HDR3` calibration records (plus standalone
/// `COLDDATA.BIN` / `BADPIX.BIN` when present in the Tier-1 backup) covered by Path `R3` restore.
pub fn expected_hdr3_restore_files(manifest: &BackupManifest) -> Result<Vec<BackupFileRecord>> {
    manifest.verify()?;
    let mut files = Vec::new();
    for rec in &manifest.hdr3_files {
        if rec.present {
            files.push(rec.clone());
        }
    }
    for rec in &manifest.extra_vfs_files {
        if rec.present
            && (rec.vfs_path == STANDALONE_COLDDATA_VFS_PATH
                || rec.vfs_path == STANDALONE_BADPIX_VFS_PATH)
        {
            files.push(rec.clone());
        }
    }
    Ok(files)
}

fn verify_hdr3_restore_digests(
    manifest: &BackupManifest,
    observed: &[Hdr3FileDigest],
    sd_rel_prefix: &str,
) -> Result<usize> {
    let expected = expected_hdr3_restore_files(manifest)?;
    for rec in &expected {
        let sd_path = format!("{sd_rel_prefix}/{}", rec.rel_path);
        let mut matches = observed.iter().filter(|o| o.vfs_path == rec.vfs_path);
        let Some(obs) = matches.next() else {
            return Err(X5Error::BackupMissingFile { path: sd_path });
        };
        if matches.next().is_some() {
            return Err(X5Error::BackupManifestInvalid(format!(
                "duplicate observed calibration digest for {}",
                rec.vfs_path
            )));
        }
        let expected_hex = rec.sha256.as_deref().ok_or_else(|| {
            X5Error::BackupManifestInvalid(format!("present file {} missing sha256", rec.vfs_path))
        })?;
        let expected_sha = hex_decode_32(expected_hex).ok_or_else(|| {
            X5Error::BackupManifestInvalid(format!(
                "present file {} has invalid sha256 hex",
                rec.vfs_path
            ))
        })?;
        let obs_lower = obs.sha256.to_ascii_lowercase();
        let Some(actual_sha) = hex_decode_32(&obs_lower) else {
            return Err(X5Error::BackupHashMismatch {
                path: sd_path,
                expected: expected_hex.to_string(),
                actual: obs.sha256.clone(),
            });
        };
        if obs.size != rec.size {
            return Err(X5Error::BackupHashMismatch {
                path: sd_path,
                expected: format!("{} B ({expected_hex})", rec.size),
                actual: format!("{} B ({obs_lower})", obs.size),
            });
        }
        if actual_sha != expected_sha {
            return Err(X5Error::BackupHashMismatch {
                path: sd_path,
                expected: expected_hex.to_string(),
                actual: obs_lower,
            });
        }
    }
    Ok(expected.len())
}

/// Fail-closed pre-copy guard for Path `R3`: verify every physical `X5_BACKUP/VFS/**` calibration
/// file on the SD card matches the sealed manifest's `{size, sha256}` before issuing any NAND `copy`.
pub fn verify_hdr3_restore_sources(
    manifest: &BackupManifest,
    observed_sd_sources: &[Hdr3FileDigest],
) -> Result<usize> {
    verify_hdr3_restore_digests(manifest, observed_sd_sources, "X5_BACKUP/VFS")
}

/// Fail-closed post-copy verification for Path `R3`: verify every NAND file copied back to
/// `X5_BACKUP/VFS_VERIFY/**` matches the sealed manifest's `{size, sha256}` byte-for-byte.
pub fn verify_hdr3_restore_readback(
    manifest: &BackupManifest,
    observed_sd_readback: &[Hdr3FileDigest],
) -> Result<usize> {
    verify_hdr3_restore_digests(manifest, observed_sd_readback, HDR3_RESTORE_VERIFY_REL_DIR)
}

/// Build `cmd> copy` commands to restore every present per-camera `HDR3` file (plus standalone
/// `COLDDATA.BIN` / `BADPIX.BIN` if present in Tier-1 backup) after an interrupted flash recovery
/// (`SPEC.md` §5.3, §5.5).
pub fn plan_hdr3_restore_commands(manifest: &BackupManifest) -> Result<Vec<ThreadxCmd>> {
    let files = expected_hdr3_restore_files(manifest)?;
    let mut cmds = Vec::with_capacity(files.len());
    for rec in &files {
        let src = sd_vfs_backup_path(1, &rec.rel_path);
        cmds.push(cmd_copy_from_sd_backup(&src, &rec.vfs_path)?);
    }
    Ok(cmds)
}

/// Build post-copy `cmd> copy` commands dumping every restored NAND `A:\RO_RES\*` / `B:\USER_RES\*`
/// calibration file back to `D:\X5_BACKUP\VFS_VERIFY\...` for host SHA-256 read-back verification.
pub fn plan_hdr3_restore_readback_commands(manifest: &BackupManifest) -> Result<Vec<ThreadxCmd>> {
    let files = expected_hdr3_restore_files(manifest)?;
    let mut cmds = Vec::with_capacity(files.len());
    for rec in &files {
        let dst = sd_vfs_restore_verify_path(&rec.rel_path);
        cmds.push(cmd_copy_to_sd(&rec.vfs_path, &dst)?);
    }
    Ok(cmds)
}

/// Execute hardened Path `R3` per-camera `HDR3` calibration restore over `2aad:6500` (`§5.3, §5.5`):
///
/// 1. Enforces [`verify_hdr3_restore_sources`] on all `X5_BACKUP/VFS/**` files before opening USB.
/// 2. Copies each verified file from `D:\X5_BACKUP\VFS\...` to NAND using `poll_policy`
///    (callers pass [`PollPolicy::LONG_IO`], 120 s, for large files like 615,744-B `LSCIQ.BIN`).
/// 3. Immediately copies every restored NAND file back to `D:\X5_BACKUP\VFS_VERIFY\...` under the
///    same `poll_policy` so the host can confirm exact byte-for-byte restoration via
///    [`verify_hdr3_restore_readback`].
pub fn execute_hdr3_restore<T: UsbTransport>(
    transport: &mut T,
    manifest: &BackupManifest,
    observed_sd_sources: &[Hdr3FileDigest],
    poll_policy: PollPolicy,
) -> Result<Hdr3RestoreReceipt> {
    verify_hdr3_restore_sources(manifest, observed_sd_sources)?;
    let restore_cmds = plan_hdr3_restore_commands(manifest)?;
    let readback_cmds = plan_hdr3_restore_readback_commands(manifest)?;

    let mut session = CommandSession::open_apitest(transport)?;
    for cmd in &restore_cmds {
        session.exec_threadx(cmd, poll_policy)?;
    }
    for cmd in &readback_cmds {
        session.exec_threadx(cmd, poll_policy)?;
    }

    Ok(Hdr3RestoreReceipt {
        restored_files: restore_cmds.len(),
        readback_dumped_files: readback_cmds.len(),
        verify_sd_vfs_dir: r"D:\X5_BACKUP\VFS_VERIFY".to_string(),
        camera_fingerprint: manifest.camera_fingerprint.clone(),
    })
}

// ---------------------------------------------------------------------------
// Tier 2 — Mandatory Pre-Flight Gates (`G1`–`G8`) & Path 2B / Path 2A (`§4.3, §5.2`)
// ---------------------------------------------------------------------------

/// Tier-2 persistent installation mode (`SPEC.md` §4.3.3, §4.3.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstallMode {
    /// Recommended primary: 5 volatile RAM-stub + `dcachewb` commands -> stock `CardUpdate`.
    #[default]
    Path2b,
    /// Minimal-write-scope CLI alternative: `cmd> rsvfww D:\X5_DRAM.BIN` + immediate read-back.
    Path2a,
}

/// Verified build + SD read-back evidence paired with [`InstallMode`] for gates `G5` & `G6`.
#[derive(Debug, Clone)]
pub enum StagedInstallArtifact {
    Path2b {
        build: PatchedBrnReceipt,
        sd_readback: BrnReadbackReceipt,
    },
    Path2a {
        build: PatchedDramReceipt,
        sd_readback_size: u64,
        sd_readback_sha256: [u8; 32],
    },
}

impl StagedInstallArtifact {
    pub const fn mode(&self) -> InstallMode {
        match self {
            Self::Path2b { .. } => InstallMode::Path2b,
            Self::Path2a { .. } => InstallMode::Path2a,
        }
    }
}

/// Complete evidence bundle evaluated by [`evaluate_preflight_gates`] (`G1`–`G8`, `SPEC.md` §5.2).
#[derive(Debug, Clone)]
pub struct PreflightInput<'a> {
    /// `G1`: verified stock `Ver.2.00` `FPUPDATE.DAT` witness.
    pub stock_fw: &'a VerifiedStockFirmware,
    /// `G2` & `G4`: verified camera-bound Tier-1 `backup-manifest.json`.
    pub backup_manifest: &'a BackupManifest,
    /// `G3`: verified Tier-0 `DSCFxxxx.RAW` receipt (`None` fails `G3`).
    pub tier0_receipt: Option<&'a Tier0RawReceipt>,
    /// Target `PatchProfile` (`P1` default, `P2` alt, or custom multi-word `DRAM CODE` profile).
    pub profile: &'a PatchProfile,
    /// `G5` & `G6`: build diff/ISP audit + physical SD post-`fsync` read-back evidence.
    pub staged: &'a StagedInstallArtifact,
    /// `G7`: camera battery percentage (must be `>= 80`).
    pub battery_percent: u8,
    /// `G7`: free space remaining on SD card *beyond* the staged image (must be `>= 512 MiB`).
    pub sd_free_headroom_bytes: u64,
    /// `G8`: user/session confirmation of fresh cold boot (target code I-cache-cold for Path 2B).
    pub fresh_boot_confirmed: bool,
}

/// Single gate outcome entry in a [`GateReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateCheck {
    pub gate: GateId,
    pub outcome: GateOutcome,
    pub error_code: DiagnosticErrorCode,
}

/// Ordered audit trail of evaluated gates `G1`–`G8`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateReport {
    pub checks: Vec<GateCheck>,
}

impl GateReport {
    fn record_pass(&mut self, gate: GateId) {
        self.checks.push(GateCheck {
            gate,
            outcome: GateOutcome::Pass,
            error_code: DiagnosticErrorCode::None,
        });
    }

    fn record_fail(&mut self, gate: GateId, err: &X5Error) {
        self.checks.push(GateCheck {
            gate,
            outcome: GateOutcome::Fail,
            error_code: err.diagnostic_code(),
        });
    }

    pub fn last(&self) -> Option<&GateCheck> {
        self.checks.last()
    }

    pub fn all_passed(&self) -> bool {
        self.checks.len() == 8 && self.checks.iter().all(|c| c.outcome == GateOutcome::Pass)
    }
}

/// Sealed capability token proving all eight gates `G1`–`G8` passed; required to execute Tier 2.
#[derive(Debug, Clone)]
pub struct ApprovedInstallPlan {
    mode: InstallMode,
    profile_id: String,
    bump_subversion: bool,
    camera_fingerprint: String,
    expected_image_sha256: [u8; 32],
    expected_dram_sha256: [u8; 32],
    report: GateReport,
}

impl ApprovedInstallPlan {
    pub const fn mode(&self) -> InstallMode {
        self.mode
    }

    pub fn profile_id(&self) -> &str {
        &self.profile_id
    }

    pub const fn bump_subversion(&self) -> bool {
        self.bump_subversion
    }

    pub fn camera_fingerprint(&self) -> &str {
        &self.camera_fingerprint
    }

    pub const fn expected_image_sha256(&self) -> &[u8; 32] {
        &self.expected_image_sha256
    }

    pub const fn expected_dram_sha256(&self) -> &[u8; 32] {
        &self.expected_dram_sha256
    }

    pub fn gate_report(&self) -> &GateReport {
        &self.report
    }
}

/// Evaluate all mandatory pre-flight safety gates `G1`–`G8` in strict order (`SPEC.md` §5.2).
///
/// On failure, returns both the failing [`X5Error`] and the partial [`GateReport`] naming the
/// exact failed [`GateId`] and closed [`DiagnosticErrorCode`] (for §8.6.1 contextual reporting).
pub fn evaluate_preflight_gates(
    input: &PreflightInput<'_>,
) -> core::result::Result<ApprovedInstallPlan, (GateReport, X5Error)> {
    let mut report = GateReport::default();

    macro_rules! gate {
        ($id:expr, $expr:expr) => {
            match $expr {
                Ok(val) => {
                    report.record_pass($id);
                    val
                }
                Err(err) => {
                    report.record_fail($id, &err);
                    return Err((report, err));
                }
            }
        };
    }

    // G1: Stock Firmware Match (exact X-HF1 Ver.2.00 size & SHA-256).
    gate!(GateId::G1, input.stock_fw.check());

    // G2: Live Camera Version Match (FW1.BIN == stock Ver.2.00 DRAM CODE).
    gate!(GateId::G2, input.backup_manifest.verify_fw1());

    // G3: Tier-0 Validation Passed (valid DSCFxxxx.RAW + raw2dng round-trip).
    gate!(
        GateId::G3,
        match input.tier0_receipt {
            Some(r) => r.check(),
            None => Err(X5Error::Tier0NotVerified(
                "run 'x.5 trial' and validate at least one DSCFxxxx.RAW capture first".to_string(),
            )),
        }
    );

    // G4: Tier-1 Backup Verified (sealed manifest, 21 HDR3 incl. COLD.BIN FIF1, FW1, mtd*, recovery.brn).
    gate!(GateId::G4, input.backup_manifest.verify());

    // G5: Diff & Stage-1 ISP Audit (allowlisted offsets only + untouched Stage-1 ISP).
    let (expected_image_sha256, expected_dram_sha256) = gate!(
        GateId::G5,
        verify_g5_diff_and_isp(input.profile, input.staged)
    );

    // G6: Checksum & SD Read-Back (sum_u32 == 0 and physical SD SHA-256 == expected).
    gate!(
        GateId::G6,
        verify_g6_checksum_and_readback(input.profile, input.staged, &expected_image_sha256)
    );

    // G7: Power & Storage Headroom (battery >= 80% and SD headroom >= 512 MiB).
    gate!(
        GateId::G7,
        verify_g7_power_and_storage(input.battery_percent, input.sd_free_headroom_bytes)
    );

    // G8: Protocol & Cache Readiness (fresh boot confirmed for Path 2B I-cache safety).
    gate!(
        GateId::G8,
        if input.staged.mode() == InstallMode::Path2b && !input.fresh_boot_confirmed {
            Err(X5Error::BootNotFresh)
        } else {
            Ok(())
        }
    );

    Ok(ApprovedInstallPlan {
        mode: input.staged.mode(),
        profile_id: input.profile.id().to_string(),
        bump_subversion: input.profile.bump_subversion(),
        camera_fingerprint: input.backup_manifest.camera_fingerprint.clone(),
        expected_image_sha256,
        expected_dram_sha256,
        report,
    })
}

fn verify_g5_diff_and_isp(
    profile: &PatchProfile,
    staged: &StagedInstallArtifact,
) -> Result<([u8; 32], [u8; 32])> {
    let _ = profile.validate()?;
    match staged {
        StagedInstallArtifact::Path2b { build, .. } => {
            if build.input_fpupdate_sha256 != SHA256_STOCK_FPUPDATE {
                return Err(X5Error::FirmwareSha256Mismatch {
                    component: "FPUPDATE.DAT",
                    expected: SHA256_STOCK_FPUPDATE_HEX.to_string(),
                    actual: hex_encode_32(&build.input_fpupdate_sha256),
                });
            }
            if build.output_isp_sha256 != SHA256_STOCK_ISP {
                return Err(X5Error::Stage1IspModified {
                    expected: SHA256_STOCK_ISP_HEX.to_string(),
                    actual: hex_encode_32(&build.output_isp_sha256),
                });
            }
            if build.profile_id != profile.id()
                || build.bump_subversion != profile.bump_subversion()
            {
                return Err(X5Error::PatchDiffViolation(
                    "staged .brn profile does not match requested PatchProfile".to_string(),
                ));
            }
            if build.output_size != BRN_SIZE {
                return Err(X5Error::FirmwareSizeMismatch {
                    expected: BRN_SIZE,
                    actual: build.output_size,
                });
            }
            let allowlisted = profile.allowlisted_brn_offsets()?;
            let expected_ck = profile.expected_brn_checksum()?;
            let expected_offs: Vec<u64> = if expected_ck == STOCK_BRN_CHECKSUM {
                allowlisted
                    .into_iter()
                    .filter(|&o| o != BRN_CHECKSUM_OFFSET)
                    .collect()
            } else {
                allowlisted
            };
            if build.modified_fw_offsets != expected_offs {
                return Err(X5Error::PatchDiffViolation(format!(
                    "modified fw+ offsets {:x?} != allowlisted {:x?}",
                    build.modified_fw_offsets, expected_offs
                )));
            }
            if let Some(exp_dram) = profile.expected_dram_sha256() {
                if build.output_dram_sha256 != exp_dram {
                    return Err(X5Error::FirmwareSha256Mismatch {
                        component: "patched DRAM CODE",
                        expected: hex_encode_32(&exp_dram),
                        actual: hex_encode_32(&build.output_dram_sha256),
                    });
                }
            }
            if let Some(exp_brn) = profile.expected_brn_sha256() {
                if build.output_brn_sha256 != exp_brn {
                    return Err(X5Error::FirmwareSha256Mismatch {
                        component: "patched SUNP BURN FILE",
                        expected: hex_encode_32(&exp_brn),
                        actual: hex_encode_32(&build.output_brn_sha256),
                    });
                }
            }
            Ok((build.output_brn_sha256, build.output_dram_sha256))
        }
        StagedInstallArtifact::Path2a { build, .. } => {
            if build.input_fpupdate_sha256 != SHA256_STOCK_FPUPDATE {
                return Err(X5Error::FirmwareSha256Mismatch {
                    component: "FPUPDATE.DAT",
                    expected: SHA256_STOCK_FPUPDATE_HEX.to_string(),
                    actual: hex_encode_32(&build.input_fpupdate_sha256),
                });
            }
            if build.input_isp_sha256 != SHA256_STOCK_ISP {
                return Err(X5Error::Stage1IspModified {
                    expected: SHA256_STOCK_ISP_HEX.to_string(),
                    actual: hex_encode_32(&build.input_isp_sha256),
                });
            }
            if build.profile_id != profile.id()
                || build.bump_subversion != profile.bump_subversion()
            {
                return Err(X5Error::PatchDiffViolation(
                    "staged X5_DRAM.BIN profile does not match requested PatchProfile".to_string(),
                ));
            }
            if build.output_size != DRAM_CODE_SIZE {
                return Err(X5Error::FirmwareSizeMismatch {
                    expected: DRAM_CODE_SIZE,
                    actual: build.output_size,
                });
            }
            let allowlisted = profile.allowlisted_dram_offsets()?;
            if build.modified_dram_offsets != allowlisted {
                return Err(X5Error::PatchDiffViolation(format!(
                    "modified dram+ offsets {:x?} != allowlisted {:x?}",
                    build.modified_dram_offsets, allowlisted
                )));
            }
            if let Some(exp_dram) = profile.expected_dram_sha256() {
                if build.output_dram_sha256 != exp_dram {
                    return Err(X5Error::FirmwareSha256Mismatch {
                        component: "patched DRAM CODE",
                        expected: hex_encode_32(&exp_dram),
                        actual: hex_encode_32(&build.output_dram_sha256),
                    });
                }
            }
            Ok((build.output_dram_sha256, build.output_dram_sha256))
        }
    }
}

fn verify_g6_checksum_and_readback(
    profile: &PatchProfile,
    staged: &StagedInstallArtifact,
    expected_sha: &[u8; 32],
) -> Result<()> {
    match staged {
        StagedInstallArtifact::Path2b { build, sd_readback } => {
            let expected_ck = profile.expected_brn_checksum()?;
            if build.output_sum_u32 != 0 {
                return Err(X5Error::FirmwareChecksumNonzero {
                    sum: build.output_sum_u32,
                });
            }
            if sd_readback.sum_u32 != 0 {
                return Err(X5Error::FirmwareChecksumNonzero {
                    sum: sd_readback.sum_u32,
                });
            }
            if sd_readback.size != BRN_SIZE {
                return Err(X5Error::SdReadbackMismatch(format!(
                    "SD FPUPDATE.DAT size {} != expected {BRN_SIZE}",
                    sd_readback.size
                )));
            }
            if sd_readback.isp_sha256 != SHA256_STOCK_ISP {
                return Err(X5Error::Stage1IspModified {
                    expected: SHA256_STOCK_ISP_HEX.to_string(),
                    actual: hex_encode_32(&sd_readback.isp_sha256),
                });
            }
            if sd_readback.brn_checksum != expected_ck || build.brn_checksum != expected_ck {
                return Err(X5Error::SdReadbackMismatch(format!(
                    "SD fw+0x1fc 0x{:08x} != expected 0x{expected_ck:08x}",
                    sd_readback.brn_checksum
                )));
            }
            if &sd_readback.sha256 != expected_sha {
                return Err(X5Error::SdReadbackMismatch(format!(
                    "SD read-back SHA-256 {} != expected {}",
                    hex_encode_32(&sd_readback.sha256),
                    hex_encode_32(expected_sha)
                )));
            }
            Ok(())
        }
        StagedInstallArtifact::Path2a {
            sd_readback_size,
            sd_readback_sha256,
            ..
        } => {
            if *sd_readback_size != DRAM_CODE_SIZE {
                return Err(X5Error::SdReadbackMismatch(format!(
                    "SD X5_DRAM.BIN size {sd_readback_size} != expected {DRAM_CODE_SIZE}"
                )));
            }
            if sd_readback_sha256 != expected_sha {
                return Err(X5Error::SdReadbackMismatch(format!(
                    "SD X5_DRAM.BIN SHA-256 {} != expected {}",
                    hex_encode_32(sd_readback_sha256),
                    hex_encode_32(expected_sha)
                )));
            }
            Ok(())
        }
    }
}

fn verify_g7_power_and_storage(battery_percent: u8, sd_free_headroom_bytes: u64) -> Result<()> {
    if battery_percent < MIN_INSTALL_BATTERY_PERCENT {
        return Err(X5Error::BatteryLow {
            percent: battery_percent,
            minimum: MIN_INSTALL_BATTERY_PERCENT,
        });
    }
    if sd_free_headroom_bytes < MIN_INSTALL_SD_HEADROOM_BYTES {
        return Err(X5Error::SdLowSpace {
            required: MIN_INSTALL_SD_HEADROOM_BYTES,
            available: sd_free_headroom_bytes,
        });
    }
    Ok(())
}

/// Receipt from executing Tier-2 Path 2B's five volatile RAM-stub commands (`SPEC.md` §4.3.3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Path2bReceipt {
    pub profile_id: String,
    pub bump_subversion: bool,
    pub camera_fingerprint: String,
    pub commands_acked: Vec<String>,
}

/// Execute Tier-2 Path 2B (`SPEC.md` §4.3.3): deliver and synchronously `0xC0`/`0x0049`-ack the
/// five volatile `VerifyOtaFw` + version-gate `w l` / `dcachewb` commands (`I3`, `I6`, `G8`).
///
/// After this returns `Ok`, the user unplugs USB-C without power-cycling and confirms
/// `SET UP -> USER SETTING -> FIRMWARE` to invoke stock transactional `CardUpdate` (`I5`).
pub fn execute_tier2_path_2b<T: UsbTransport>(
    transport: &mut T,
    plan: &ApprovedInstallPlan,
    poll_policy: PollPolicy,
) -> Result<Path2bReceipt> {
    if plan.mode != InstallMode::Path2b {
        return Err(X5Error::PatchProfileForbidden(
            "ApprovedInstallPlan is for Path 2A, not Path 2B".to_string(),
        ));
    }
    let cmds = path_2b_ram_stub_cmds();
    let mut session = CommandSession::open_apitest(transport)?;
    let mut acked = Vec::with_capacity(cmds.len());
    for cmd in &cmds {
        session.exec_threadx(cmd, poll_policy)?;
        acked.push(cmd.as_str().to_string());
    }
    Ok(Path2bReceipt {
        profile_id: plan.profile_id.clone(),
        bump_subversion: plan.bump_subversion,
        camera_fingerprint: plan.camera_fingerprint.clone(),
        commands_acked: acked,
    })
}

/// Receipt from executing Tier-2 Path 2A (`rsvfww` + immediate `rsvfwr`/`write` read-back, §4.3.4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Path2aReceipt {
    pub profile_id: String,
    pub camera_fingerprint: String,
    pub expected_dram_sha256: String,
    pub verify_sd_vfs_path: String,
    pub commands_acked: Vec<String>,
}

/// Execute Tier-2 Path 2A (`SPEC.md` §4.3.4): write single-slot NAND `FW1` via
/// `rsvfww D:\X5_DRAM.BIN` and immediately dump live NAND `FW1` back to `D:\X5_VERIFY.BIN` via
/// `rsvfwr` + `write` before powering off.
pub fn execute_tier2_path_2a<T: UsbTransport>(
    transport: &mut T,
    plan: &ApprovedInstallPlan,
    scratch_va: u32,
    poll_policy: PollPolicy,
) -> Result<Path2aReceipt> {
    if plan.mode != InstallMode::Path2a {
        return Err(X5Error::PatchProfileForbidden(
            "ApprovedInstallPlan is for Path 2B, not Path 2A".to_string(),
        ));
    }
    let fw1_size = DRAM_CODE_SIZE as u32;
    let verify_vfs = r"D:\X5_VERIFY.BIN";
    let cmds = [
        cmd_rsvfww(r"D:\X5_DRAM.BIN")?,
        cmd_rsvfwr(scratch_va, fw1_size)?,
        cmd_write_sd(verify_vfs, scratch_va, fw1_size)?,
    ];
    let mut session = CommandSession::open_apitest(transport)?;
    let mut acked = Vec::with_capacity(cmds.len());
    for cmd in &cmds {
        session.exec_threadx(cmd, poll_policy)?;
        acked.push(cmd.as_str().to_string());
    }
    Ok(Path2aReceipt {
        profile_id: plan.profile_id.clone(),
        camera_fingerprint: plan.camera_fingerprint.clone(),
        expected_dram_sha256: hex_encode_32(&plan.expected_dram_sha256),
        verify_sd_vfs_path: verify_vfs.to_string(),
        commands_acked: acked,
    })
}

/// Verify `D:\X5_VERIFY.BIN` dumped immediately after Path 2A `rsvfww` (`SPEC.md` §4.3.4, §5.3).
pub fn verify_path_2a_readback(
    plan: &ApprovedInstallPlan,
    verify_size: u64,
    verify_sha256: &[u8; 32],
) -> Result<()> {
    if verify_size != DRAM_CODE_SIZE || verify_sha256 != &plan.expected_dram_sha256 {
        return Err(X5Error::Path2aVerifyMismatch {
            expected: hex_encode_32(&plan.expected_dram_sha256),
            actual: hex_encode_32(verify_sha256),
        });
    }
    Ok(())
}

/// In-session Path 2A mismatch recovery (`SPEC.md` §4.3.4, §5.3): re-flash stock
/// `D:\X5_BACKUP\NAND\FW1.BIN` via `rsvfww` while ThreadX is still running in DRAM.
pub fn execute_path_2a_restore_stock_fw1<T: UsbTransport>(
    transport: &mut T,
    poll_policy: PollPolicy,
) -> Result<String> {
    let cmd = cmd_rsvfww(r"D:\X5_BACKUP\NAND\FW1.BIN")?;
    let mut session = CommandSession::open_apitest(transport)?;
    session.exec_threadx(&cmd, poll_policy)?;
    Ok(cmd.as_str().to_string())
}
