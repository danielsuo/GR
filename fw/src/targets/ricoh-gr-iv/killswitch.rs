//! Fail-closed `C:\GR\ENABLE.CFG` opt-in kill-switch codec, shared `A7RTOS`
//! (`0x5505_84f4..0x5505_8500`) and Core 3 Linux IPC flag-word contracts, and
//! `DCIM/`-safe microSD-only staging helpers.
//!
//! Missing, empty, oversized, malformed, CRC-mismatched, wrong-target, or
//! `enable=0` configs always fail closed to [`EnableConfig::ALL_STOCK`] (100%
//! stock `v1.21` execution). Staging is strictly limited to removable microSD
//! (`C:\`); internal user memory (`I:\`), OTA staging (`H:\`), and all internal
//! calibration/system drives are unconditionally rejected.

use super::constants::CFW_KILLSW_SLOT_LEN;
use super::error::{Gr4CfwError, Result};
use crate::targets::ricoh_gr::{
    is_root_firmware_filename, sha256_hex, SdRootEntry, StagedTextFile,
};
use crate::zip::validate_rel_path;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

/// Required `schema=` identifier in `GR/ENABLE.CFG`.
pub const ENABLE_CFG_SCHEMA: &str = "gr4-cfw-enable/v1";
/// Required `target=` identifier in `GR/ENABLE.CFG`.
pub const ENABLE_CFG_TARGET: &str = "gr4-v1.21";
/// Hard byte-length ceiling for `GR/ENABLE.CFG` (invariant `I6`).
pub const ENABLE_CFG_MAX_BYTES: usize = 1024;

/// Managed directory on removable microSD (`C:\GR\`).
pub const ENABLE_SD_DIR: &str = "GR";
/// Relative microSD path for the opt-in config file.
pub const ENABLE_CFG_REL_PATH: &str = "GR/ENABLE.CFG";
/// Relative microSD path for the companion human-readable README.
pub const ENABLE_README_REL_PATH: &str = "GR/README.txt";
/// Camera-side path for the opt-in config file (removable microSD only).
pub const ENABLE_CFG_CAMERA_PATH: &str = r"C:\GR\ENABLE.CFG";
/// Camera-side path for the companion README (removable microSD only).
pub const ENABLE_README_CAMERA_PATH: &str = r"C:\GR\README.txt";

/// `MENU`+Power boot-flag mailbox word address and asserted magic.
pub const MENU_POWER_FLAG_VA: u32 = 0x5080_000c;
pub const MENU_POWER_FLAG_MAGIC: u32 = 0x5aa5_a55a;

/// `A7RTOS` `cfw_boot_magic` (`"GR41"`) stored at `0x5505_84f4` after opt-in.
pub const CFW_BOOT_MAGIC: u32 = 0x4752_3431;
/// `cfw_enable_flags` (`0x5505_84f8`) bit assignments:
/// - `b00..=b19`: autofocus (`b11` = mandatory actuator fence)
/// - `b20..=b23`: instant UI
/// - `b24..=b25`: battery life
/// - `b26..=b27`: Wi-Fi & GR World connectivity
/// - `b28..=b30`: core/firmware reserved
/// - `b31`: master armed (single atomic store of `0` disables all pillars)
pub const CFW_FLAG_AF_MASK: u32 = 0x000f_ffff;
pub const CFW_FLAG_AF_ACTUATOR_FENCE: u32 = 1 << 11;
/// Default autofocus hook mask (`b00..=b14`, including `b11` actuator fence;
/// optional `b15..=b19` remain off by default).
pub const CFW_FLAG_AF_DEFAULT: u32 = 0x0000_7fff;
pub const CFW_FLAG_UI_MASK: u32 = 0x00f0_0000;
pub const CFW_FLAG_INSTANT_UI_T1: u32 = 1 << 20;
pub const CFW_FLAG_INSTANT_UI_T2: u32 = 1 << 21;
/// Default instant-UI mask (`b20 | b21`, Tier 1 + Tier 2).
pub const CFW_FLAG_INSTANT_UI_DEFAULT: u32 = CFW_FLAG_INSTANT_UI_T1 | CFW_FLAG_INSTANT_UI_T2;
pub const CFW_FLAG_BATT_MASK: u32 = 0x0300_0000;
pub const CFW_FLAG_BATTERY_T1: u32 = 1 << 24;
pub const CFW_FLAG_BATTERY_T2: u32 = 1 << 25;
/// Default battery-life mask (`b24 | b25`, Tier 1 + Tier 2).
pub const CFW_FLAG_BATTERY_DEFAULT: u32 = CFW_FLAG_BATTERY_T1 | CFW_FLAG_BATTERY_T2;
pub const CFW_FLAG_WIFI_MASK: u32 = 0x0c00_0000;
pub const CFW_FLAG_WIFI_T1: u32 = 1 << 26;
pub const CFW_FLAG_WIFI_T2: u32 = 1 << 27;
/// Default Wi-Fi & GR World connectivity mask (`b26 | b27`, Tier 1 + Tier 2).
pub const CFW_FLAG_WIFI_DEFAULT: u32 = CFW_FLAG_WIFI_T1 | CFW_FLAG_WIFI_T2;
pub const CFW_FLAG_FW_MASK: u32 = 0x7000_0000;
pub const CFW_FLAG_MASTER_ARMED: u32 = 1 << 31;

/// Core 3 Linux non-cached IPC mirror contract (microSD is disabled in the Core
/// 3 Linux DTB, so `A7RTOS` publishes `magic` at `0x50ac_1000` and an exact
/// mirror of `cfw_enable_flags` at `0x50ac_1004`).
pub const LINUX_IPC_MAGIC_VA: u32 = 0x50ac_1000;
pub const LINUX_IPC_FLAGS_VA: u32 = 0x50ac_1004;
/// Little-endian `"G4LX"` magic word stored at [`LINUX_IPC_MAGIC_VA`].
pub const LINUX_IPC_MAGIC: u32 = 0x584c_3447;
/// Byte length of the 2-word Core 3 Linux IPC slot (`magic` + `enable_flags`).
pub const LINUX_IPC_SLOT_LEN: usize = 8;

/// Parsed opt-in configuration from `C:\GR\ENABLE.CFG`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct EnableConfig {
    pub enable: bool,
    pub af: bool,
    pub instant_ui: bool,
    pub battery: bool,
    #[serde(default)]
    pub wifi: bool,
}

impl EnableConfig {
    /// All features disabled (100% stock `v1.21` behavior).
    pub const ALL_STOCK: Self = Self {
        enable: false,
        af: false,
        instant_ui: false,
        battery: false,
        wifi: false,
    };

    /// Returns the effective configuration: if `!self.enable` or no pillar is
    /// selected, every pillar is forced off (100% stock, matching `gr4_boot_gate.S`).
    pub const fn effective(self) -> Self {
        if self.is_any_active() {
            self
        } else {
            Self::ALL_STOCK
        }
    }

    /// Returns `true` iff `enable` is set and at least one pillar is active.
    pub const fn is_any_active(self) -> bool {
        self.enable && (self.af || self.instant_ui || self.battery || self.wifi)
    }

    /// Encodes the effective configuration into the 12-byte `A7RTOS`
    /// kill-switch slot (`0x5505_84f4..0x5505_8500`).
    pub const fn to_rtos_slot(self) -> RtosKillSwitchSlot {
        let eff = self.effective();
        if !eff.enable {
            return RtosKillSwitchSlot::STOCK_ZERO;
        }
        let mut flags = CFW_FLAG_MASTER_ARMED;
        if eff.af {
            flags |= CFW_FLAG_AF_DEFAULT;
        }
        if eff.instant_ui {
            flags |= CFW_FLAG_INSTANT_UI_DEFAULT;
        }
        if eff.battery {
            flags |= CFW_FLAG_BATTERY_DEFAULT;
        }
        if eff.wifi {
            flags |= CFW_FLAG_WIFI_DEFAULT;
        }
        RtosKillSwitchSlot {
            boot_magic: CFW_BOOT_MAGIC,
            enable_flags: flags,
            fault_latch: 0,
        }
    }

    /// Encodes the effective configuration into the 8-byte Core 3 Linux
    /// non-cached IPC slot (`0x50ac_1000` `"G4LX"` magic + `0x50ac_1004` exact
    /// mirror of `cfw_enable_flags`; all-zero whenever disabled).
    pub const fn to_linux_ipc_slot(self) -> LinuxIpcSlot {
        let rtos = self.to_rtos_slot();
        if rtos.boot_magic != CFW_BOOT_MAGIC {
            return LinuxIpcSlot::STOCK_ZERO;
        }
        LinuxIpcSlot {
            magic: LINUX_IPC_MAGIC,
            enable_flags: rtos.enable_flags,
        }
    }
}

/// 12-byte auto-zeroed `A7RTOS` kill-switch slot at `0x5505_84f4..0x5505_8500`
/// (LMA `0x5440_cdf4..0x5440_ce00`, copied as zeros on every cold/warm boot).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RtosKillSwitchSlot {
    pub boot_magic: u32,
    pub enable_flags: u32,
    pub fault_latch: u32,
}

impl RtosKillSwitchSlot {
    /// Stock zero-initialized slot (all pillars disabled).
    pub const STOCK_ZERO: Self = Self {
        boot_magic: 0,
        enable_flags: 0,
        fault_latch: 0,
    };

    /// Serializes the slot as 12 little-endian bytes.
    pub fn to_le_bytes(self) -> [u8; CFW_KILLSW_SLOT_LEN] {
        let mut out = [0u8; CFW_KILLSW_SLOT_LEN];
        out[0..4].copy_from_slice(&self.boot_magic.to_le_bytes());
        out[4..8].copy_from_slice(&self.enable_flags.to_le_bytes());
        out[8..12].copy_from_slice(&self.fault_latch.to_le_bytes());
        out
    }

    /// Deserializes the slot from 12 little-endian bytes.
    pub fn from_le_bytes(bytes: [u8; CFW_KILLSW_SLOT_LEN]) -> Self {
        Self {
            boot_magic: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            enable_flags: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            fault_latch: u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        }
    }

    /// Decodes active pillars fail-closed.
    ///
    /// Returns [`EnableConfig::ALL_STOCK`] unless `boot_magic == CFW_BOOT_MAGIC`
    /// and `CFW_FLAG_MASTER_ARMED` is set and un-faulted. Autofocus is reported
    /// active only when the mandatory actuator fence (`b11`) is armed and
    /// un-faulted. Wi-Fi is reported active only when Tier 1 (`b26`) is armed
    /// and un-faulted (`b27` alone remains disabled, matching `gr4_wifi_cave.S`
    /// and Core 3 `G4LX` tier decoding).
    pub const fn decode_effective(self) -> EnableConfig {
        if self.boot_magic != CFW_BOOT_MAGIC {
            return EnableConfig::ALL_STOCK;
        }
        let active = self.enable_flags & !self.fault_latch;
        if (active & CFW_FLAG_MASTER_ARMED) == 0 {
            return EnableConfig::ALL_STOCK;
        }
        let af_fence_ok = (active & CFW_FLAG_AF_ACTUATOR_FENCE) != 0;
        let af = af_fence_ok && (active & CFW_FLAG_AF_MASK) != 0;
        let instant_ui = (active & CFW_FLAG_UI_MASK) != 0;
        let battery = (active & CFW_FLAG_BATT_MASK) != 0;
        let wifi = (active & CFW_FLAG_WIFI_T1) != 0;
        EnableConfig {
            enable: true,
            af,
            instant_ui,
            battery,
            wifi,
        }
    }
}

/// 8-byte Core 3 Linux non-cached IPC mirror at `0x50ac_1000..0x50ac_1008`
/// (`magic = 0x584c_3447` `"G4LX"` LE, `enable_flags` = exact mirror of
/// `0x5505_84f8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LinuxIpcSlot {
    pub magic: u32,
    pub enable_flags: u32,
}

impl LinuxIpcSlot {
    /// Stock zero-initialized IPC slot (all pillars disabled).
    pub const STOCK_ZERO: Self = Self {
        magic: 0,
        enable_flags: 0,
    };

    /// Serializes the slot as 8 little-endian bytes (`b"G4LX"` + flags when armed).
    pub fn to_le_bytes(self) -> [u8; LINUX_IPC_SLOT_LEN] {
        let mut out = [0u8; LINUX_IPC_SLOT_LEN];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4..8].copy_from_slice(&self.enable_flags.to_le_bytes());
        out
    }

    /// Deserializes the slot from 8 little-endian bytes.
    pub fn from_le_bytes(bytes: [u8; LINUX_IPC_SLOT_LEN]) -> Self {
        Self {
            magic: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            enable_flags: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        }
    }

    /// Decodes active pillars fail-closed.
    ///
    /// Returns [`EnableConfig::ALL_STOCK`] when `restricted_startup == true`
    /// (Core 3 `startup_mode == "restrict"`), `magic != LINUX_IPC_MAGIC`, or
    /// `CFW_FLAG_MASTER_ARMED` is unset. Autofocus also requires `b11`
    /// (`CFW_FLAG_AF_ACTUATOR_FENCE`), and Wi-Fi requires `b26`
    /// (`CFW_FLAG_WIFI_T1`).
    pub const fn decode_effective(self, restricted_startup: bool) -> EnableConfig {
        if restricted_startup || self.magic != LINUX_IPC_MAGIC {
            return EnableConfig::ALL_STOCK;
        }
        RtosKillSwitchSlot {
            boot_magic: CFW_BOOT_MAGIC,
            enable_flags: self.enable_flags,
            fault_latch: 0,
        }
        .decode_effective()
    }
}

/// Decodes a Core 3 Linux IPC `(magic, enable_flags)` pair fail-closed.
pub const fn decode_linux_ipc(
    magic: u32,
    enable_flags: u32,
    restricted_startup: bool,
) -> EnableConfig {
    LinuxIpcSlot {
        magic,
        enable_flags,
    }
    .decode_effective(restricted_startup)
}

const fn bit_char(v: bool) -> char {
    if v {
        '1'
    } else {
        '0'
    }
}

/// Formats a canonical, deterministic, CRC32-protected `GR/ENABLE.CFG`.
///
/// The trailing `crc32=` is the lowercase 8-hex-digit IEEE CRC-32 over every
/// byte strictly preceding the `crc32=` line.
pub fn encode_enable_cfg(cfg: &EnableConfig) -> String {
    let body = format!(
        "schema={ENABLE_CFG_SCHEMA}\n\
         target={ENABLE_CFG_TARGET}\n\
         enable={}\n\
         af={}\n\
         instant_ui={}\n\
         battery={}\n\
         wifi={}\n",
        bit_char(cfg.enable),
        bit_char(cfg.af),
        bit_char(cfg.instant_ui),
        bit_char(cfg.battery),
        bit_char(cfg.wifi),
    );
    let crc = crc32fast::hash(body.as_bytes());
    format!("{body}crc32={crc:08x}\n")
}

fn parse_bool_bit(key: &str, val: &str) -> Result<bool> {
    match val {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err(Gr4CfwError::EnableCfgInvalid(format!(
            "key `{key}` must be `0` or `1`, got `{val}`"
        ))),
    }
}

fn parse_lower_hex_u32(val: &str) -> Result<u32> {
    if val.len() != 8
        || !val
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(Gr4CfwError::EnableCfgInvalid(
            "crc32 must be exactly 8 lowercase hex digits".to_owned(),
        ));
    }
    u32::from_str_radix(val, 16)
        .map_err(|_| Gr4CfwError::EnableCfgInvalid("invalid crc32 hex".to_owned()))
}

fn set_once<T>(slot: &mut Option<T>, key: &str, value: T) -> Result<()> {
    if slot.is_some() {
        return Err(Gr4CfwError::EnableCfgInvalid(format!(
            "duplicate key `{key}`"
        )));
    }
    *slot = Some(value);
    Ok(())
}

/// Strictly parses and validates a raw `GR/ENABLE.CFG` byte slice.
///
/// Accepts `<= 1024` bytes of printable ASCII with LF or CRLF line endings,
/// optional blank lines and `#` comment lines before `crc32=`, and requires
/// `schema`, `target`, `enable`, `af`, `instant_ui`, `battery`, an optional
/// unique 7th key `wifi` (`0` or `1`, defaulting to `false` when omitted), and
/// a final matching `crc32=` line with zero unknown or duplicate keys.
pub fn parse_enable_cfg_strict(bytes: &[u8]) -> Result<EnableConfig> {
    if bytes.is_empty() {
        return Err(Gr4CfwError::EnableCfgInvalid("empty config".to_owned()));
    }
    if bytes.len() > ENABLE_CFG_MAX_BYTES {
        return Err(Gr4CfwError::EnableCfgInvalid(format!(
            "config size {} exceeds {ENABLE_CFG_MAX_BYTES} bytes",
            bytes.len()
        )));
    }
    for (idx, &b) in bytes.iter().enumerate() {
        let ok = (0x20..=0x7e).contains(&b) || b == b'\n' || b == b'\r';
        if !ok {
            return Err(Gr4CfwError::EnableCfgInvalid(format!(
                "non-ASCII or control byte 0x{b:02x} at offset {idx}"
            )));
        }
        if b == b'\r' && bytes.get(idx + 1) != Some(&b'\n') {
            return Err(Gr4CfwError::EnableCfgInvalid(format!(
                "bare CR without LF at offset {idx}"
            )));
        }
    }

    let mut schema: Option<&str> = None;
    let mut target: Option<&str> = None;
    let mut enable: Option<bool> = None;
    let mut af: Option<bool> = None;
    let mut instant_ui: Option<bool> = None;
    let mut battery: Option<bool> = None;
    let mut wifi: Option<bool> = None;
    let mut crc_seen: Option<(usize, u32)> = None;

    let mut pos = 0usize;
    while pos < bytes.len() {
        let line_start = pos;
        let line_end = match bytes[pos..].iter().position(|&b| b == b'\n') {
            Some(rel) => {
                pos += rel + 1;
                line_start + rel
            }
            None => {
                pos = bytes.len();
                bytes.len()
            }
        };
        let mut raw_line = &bytes[line_start..line_end];
        if raw_line.last() == Some(&b'\r') {
            raw_line = &raw_line[..raw_line.len() - 1];
        }
        let line = std::str::from_utf8(raw_line)
            .map_err(|_| Gr4CfwError::EnableCfgInvalid("invalid ASCII line".to_owned()))?;
        if line.is_empty() {
            continue;
        }
        if crc_seen.is_some() {
            return Err(Gr4CfwError::EnableCfgInvalid(
                "crc32 must be the final non-empty line".to_owned(),
            ));
        }
        if line.starts_with('#') {
            continue;
        }
        let (key, val) = line.split_once('=').ok_or_else(|| {
            Gr4CfwError::EnableCfgInvalid(format!("malformed line (missing `=`): `{line}`"))
        })?;
        match key {
            "schema" => set_once(&mut schema, key, val)?,
            "target" => set_once(&mut target, key, val)?,
            "enable" => set_once(&mut enable, key, parse_bool_bit(key, val)?)?,
            "af" => set_once(&mut af, key, parse_bool_bit(key, val)?)?,
            "instant_ui" => set_once(&mut instant_ui, key, parse_bool_bit(key, val)?)?,
            "battery" => set_once(&mut battery, key, parse_bool_bit(key, val)?)?,
            "wifi" => set_once(&mut wifi, key, parse_bool_bit(key, val)?)?,
            "crc32" => {
                let parsed = parse_lower_hex_u32(val)?;
                crc_seen = Some((line_start, parsed));
            }
            _ => {
                return Err(Gr4CfwError::EnableCfgInvalid(format!(
                    "unknown key `{key}`"
                )));
            }
        }
    }

    match schema {
        Some(ENABLE_CFG_SCHEMA) => {}
        Some(other) => {
            return Err(Gr4CfwError::EnableCfgInvalid(format!(
                "unsupported schema `{other}` (expected `{ENABLE_CFG_SCHEMA}`)"
            )));
        }
        None => {
            return Err(Gr4CfwError::EnableCfgInvalid(
                "missing required key `schema`".to_owned(),
            ));
        }
    }
    match target {
        Some(ENABLE_CFG_TARGET) => {}
        Some(other) => {
            return Err(Gr4CfwError::EnableCfgInvalid(format!(
                "unsupported target `{other}` (expected `{ENABLE_CFG_TARGET}`)"
            )));
        }
        None => {
            return Err(Gr4CfwError::EnableCfgInvalid(
                "missing required key `target`".to_owned(),
            ));
        }
    }
    let enable = enable
        .ok_or_else(|| Gr4CfwError::EnableCfgInvalid("missing required key `enable`".to_owned()))?;
    let af =
        af.ok_or_else(|| Gr4CfwError::EnableCfgInvalid("missing required key `af`".to_owned()))?;
    let instant_ui = instant_ui.ok_or_else(|| {
        Gr4CfwError::EnableCfgInvalid("missing required key `instant_ui`".to_owned())
    })?;
    let battery = battery.ok_or_else(|| {
        Gr4CfwError::EnableCfgInvalid("missing required key `battery`".to_owned())
    })?;
    let (crc_line_start, expected_crc) = crc_seen
        .ok_or_else(|| Gr4CfwError::EnableCfgInvalid("missing required key `crc32`".to_owned()))?;
    let actual_crc = crc32fast::hash(&bytes[..crc_line_start]);
    if actual_crc != expected_crc {
        return Err(Gr4CfwError::EnableCfgInvalid(format!(
            "crc32 mismatch: expected {expected_crc:08x}, computed {actual_crc:08x}"
        )));
    }

    Ok(EnableConfig {
        enable,
        af,
        instant_ui,
        battery,
        wifi: wifi.unwrap_or(false),
    })
}

/// Fail-closed parser: returns [`EnableConfig::ALL_STOCK`] on any parse/CRC
/// error or when `enable != 1`.
pub fn parse_enable_cfg_fail_closed(bytes: &[u8]) -> EnableConfig {
    match parse_enable_cfg_strict(bytes) {
        Ok(cfg) => cfg.effective(),
        Err(_) => EnableConfig::ALL_STOCK,
    }
}

/// Evaluates the full `A7RTOS` normal-boot kill-switch gate.
///
/// Custom features arm only when `boot_mode == 0` (normal boot; excludes
/// ModeSet `5`, SD update `6`, remote update `10`, and playback/special modes),
/// `MENU`+Power is not asserted (`menu_flag_word != 0x5aa5_a55a`), a removable
/// microSD card is physically present, and `C:\GR\ENABLE.CFG` passes strict
/// validation with `enable=1`.
pub fn evaluate_boot_killswitch(
    boot_mode: u32,
    menu_flag_word: u32,
    sd_card_present: bool,
    cfg_bytes: Option<&[u8]>,
) -> EnableConfig {
    if boot_mode != 0 || menu_flag_word == MENU_POWER_FLAG_MAGIC || !sd_card_present {
        return EnableConfig::ALL_STOCK;
    }
    match cfg_bytes {
        Some(raw) => parse_enable_cfg_fail_closed(raw),
        None => EnableConfig::ALL_STOCK,
    }
}

/// Ricoh GR IV camera drive letters. Only [`CameraDrive::MicroSdC`] may ever
/// hold `GR/ENABLE.CFG`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraDrive {
    /// `C:\` — removable microSD card (sole allowed opt-in drive).
    MicroSdC,
    /// `I:\` — ~53 GB internal user photo memory (strictly forbidden).
    InternalUserI,
    /// `H:\` — internal OTA staging drive (strictly forbidden).
    InternalOtaH,
    /// `A:\`, `B:\`, `E:\`, `F:\`, `G:\`, `J:\`, `M:\`, or any other drive.
    OtherInternal(char),
}

impl CameraDrive {
    pub fn from_letter(ch: char) -> Self {
        match ch.to_ascii_uppercase() {
            'C' => Self::MicroSdC,
            'I' => Self::InternalUserI,
            'H' => Self::InternalOtaH,
            other => Self::OtherInternal(other),
        }
    }

    pub const fn letter(self) -> char {
        match self {
            Self::MicroSdC => 'C',
            Self::InternalUserI => 'I',
            Self::InternalOtaH => 'H',
            Self::OtherInternal(c) => c,
        }
    }

    pub fn require_microsd(self) -> Result<()> {
        if self == Self::MicroSdC {
            Ok(())
        } else {
            Err(Gr4CfwError::SdStagingRejected(format!(
                "refusing to stage onto camera drive `{}:\\`; only removable microSD `C:\\` is permitted",
                self.letter()
            )))
        }
    }
}

/// Validates a camera-side staging path: must target `C:\GR\ENABLE.CFG` or
/// `C:\GR\README.txt` and never `I:\`, `H:\`, or `DCIM`.
pub fn validate_camera_enable_path(path: &str) -> Result<()> {
    if path.contains('\0') {
        return Err(Gr4CfwError::SdStagingRejected(
            "camera path contains NUL byte".to_owned(),
        ));
    }
    let bytes = path.as_bytes();
    if bytes.len() < 3 || !bytes[0].is_ascii_alphabetic() || bytes[1] != b':' || bytes[2] != b'\\' {
        return Err(Gr4CfwError::SdStagingRejected(format!(
            "expected explicit `C:\\` camera path, got `{path}`"
        )));
    }
    CameraDrive::from_letter(bytes[0] as char).require_microsd()?;
    if path.eq_ignore_ascii_case(ENABLE_CFG_CAMERA_PATH)
        || path.eq_ignore_ascii_case(ENABLE_README_CAMERA_PATH)
    {
        Ok(())
    } else {
        Err(Gr4CfwError::SdStagingRejected(format!(
            "camera path `{path}` is outside allowlisted `{ENABLE_CFG_CAMERA_PATH}` and `{ENABLE_README_CAMERA_PATH}`"
        )))
    }
}

/// Returns `true` if a microSD root filename is a forbidden factory updater or
/// bypass marker (`KB636*.BIN`, `FWBYPASS`, or a known `fwdc*.bin` updater).
pub fn is_stale_flash_root_file(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == "fwbypass"
        || (lower.starts_with("kb636") && lower.ends_with(".bin"))
        || is_root_firmware_filename(name)
}

/// Checks a microSD root listing for Gate `G8` initial-flash cleanliness
/// (no stale `KB636*.BIN`, `FWBYPASS`, or `GR/ENABLE.CFG` on first boot).
pub fn check_initial_flash_sd_clean(
    root_entries: &[SdRootEntry],
    has_enable_cfg: bool,
) -> Vec<String> {
    let mut blockers = Vec::new();
    for entry in root_entries {
        if entry.is_dir {
            continue;
        }
        let lower = entry.name.to_ascii_lowercase();
        if lower == "fwbypass" || (lower.starts_with("kb636") && lower.ends_with(".bin")) {
            blockers.push(format!("stale factory/bypass root file `{}`", entry.name));
        }
    }
    if has_enable_cfg {
        blockers.push(format!(
            "`{ENABLE_CFG_REL_PATH}` must be absent during initial flash so first boot proves stock behavior"
        ));
    }
    blockers
}

/// In-memory `DCIM/`-safe staging plan for `C:\GR\ENABLE.CFG` and `C:\GR\README.txt`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnableSdStagePlan {
    pub camera_drive: CameraDrive,
    pub effective_config: EnableConfig,
    pub rtos_slot: RtosKillSwitchSlot,
    pub linux_ipc_slot: LinuxIpcSlot,
    pub files: Vec<StagedTextFile>,
    pub preserved_root_entries: Vec<String>,
    pub dcim_present_and_untouched: bool,
}

fn render_readme(cfg: &EnableConfig) -> String {
    let eff = cfg.effective();
    let mode_section = if eff.enable {
        "Mode: ARMED (enable=1)\n\
         First-boot recommendation:\n\
         - Flash patched fwdc248b.bin first with NO GR/ENABLE.CFG on the card to\n\
           confirm a 100% stock v1.21 boot before arming custom pillars.\n\
         - Delete fwdc248b.bin from the card root, then copy this GR/ENABLE.CFG\n\
           and GR/README.txt into C:\\GR\\ to arm your selected pillars.\n\
         - Change toggles anytime by regenerating GR/ENABLE.CFG — no re-flash."
    } else {
        "Mode: STAGE-0 DISARMED DRY-RUN (enable=0 — default)\n\
         - This default GR/ENABLE.CFG has enable=0, so all custom pillars remain\n\
           OFF and the camera boots 100% stock v1.21 even with this file present.\n\
         - After verifying your first boot, regenerate GR/ENABLE.CFG with\n\
           enable=1 (via the browser patcher's Update Toggles tab or\n\
           `ricoh-gr-iv enable-cfg --enable true ...`) to arm selected pillars.\n\
         - Do not hand-edit ENABLE.CFG without recomputing crc32=; any CRC\n\
           mismatch fails closed to 100% stock v1.21."
    };
    format!(
        "Ricoh GR IV {ver} Opt-In Configuration (C:\\GR\\ENABLE.CFG)\n\
         ================================================================\n\
         \n\
         Release: {ver} ({date})\n\
         Schema: {ENABLE_CFG_SCHEMA}\n\
         Target: {ENABLE_CFG_TARGET}\n\
         Pinned stock v1.21 SHA-256:   {stock_sha}\n\
         Pinned patched {ver} SHA-256: {patched_sha}\n\
         Effective state: enable={} af={} instant_ui={} battery={} wifi={}\n\
         \n\
         {mode_section}\n\
         \n\
         Safety & 3-layer stock recovery:\n\
         - This file belongs ONLY on the removable microSD card (C:\\GR\\).\n\
         - Never copy it to internal camera memory (I:\\) or OTA storage (H:\\).\n\
         - Your DCIM/ photos and all other card directories are never modified.\n\
         - Layer 1 (instant): power off, eject the microSD card, or delete\n\
           GR/ENABLE.CFG (or set enable=0 via the patcher/CLI).\n\
         - Layer 2 (button bypass): boot into playback mode (PLAY+Power) or\n\
           hold MENU at power-on with no fwdc248b.bin present.\n\
         - Layer 3 (1-step stock restore): copy your verified stock v1.21\n\
           fwdc248b.bin (SHA-256 above) to the microSD root, remove\n\
           GR/ENABLE.CFG, and power on holding MENU+Power (version stays\n\
           un-bumped at 1.21.10.12 so stock v1.21 is accepted directly).\n\
         - ENABLE.CFG is CRC-32 protected. Any missing, truncated, or edited\n\
           file with a mismatched crc32 fails closed to 100% stock v1.21.\n\
         \n\
         {summary}\n\
         Full changelog: https://github.com/libimg/camera/blob/main/changelogs/ricoh-gr-iv.md\n",
        bit_char(eff.enable),
        bit_char(eff.af),
        bit_char(eff.instant_ui),
        bit_char(eff.battery),
        bit_char(eff.wifi),
        mode_section = mode_section,
        ver = super::release_v1::RELEASE_VERSION,
        date = super::release_v1::RELEASE_DATE,
        stock_sha = super::constants::STOCK_V121_PACKED_SHA256,
        patched_sha = super::release_v1::PINNED_RELEASE_V1_PATCHED_SHA256,
        summary = super::release_v1::RELEASE_CHANGELOG_SUMMARY,
    )
}

/// Builds a deterministic, WASM-safe staging plan for `GR/ENABLE.CFG` and
/// `GR/README.txt` on removable microSD `C:\`.
///
/// Rejects non-`C:\` drives, a non-directory `GR` entry collision, and any
/// stale factory/bypass/updater file at the card root. Preserves `DCIM/` and
/// every other existing root entry untouched.
pub fn build_enable_sd_stage(
    cfg: &EnableConfig,
    drive: CameraDrive,
    existing_root: &[SdRootEntry],
) -> Result<EnableSdStagePlan> {
    drive.require_microsd()?;
    validate_camera_enable_path(ENABLE_CFG_CAMERA_PATH)?;
    validate_camera_enable_path(ENABLE_README_CAMERA_PATH)?;

    let mut preserved = Vec::new();
    let mut dcim_present = false;
    for entry in existing_root {
        if entry.name.eq_ignore_ascii_case("DCIM") {
            dcim_present = true;
        }
        if entry.name.eq_ignore_ascii_case(ENABLE_SD_DIR) && !entry.is_dir {
            return Err(Gr4CfwError::SdStagingRejected(
                "existing root entry `GR` is a file, not a directory".to_owned(),
            ));
        }
        if !entry.is_dir && is_stale_flash_root_file(&entry.name) {
            return Err(Gr4CfwError::SdStagingRejected(format!(
                "remove root firmware/bypass file `{}` before staging `{ENABLE_CFG_REL_PATH}`",
                entry.name
            )));
        }
        if !entry.name.eq_ignore_ascii_case(ENABLE_SD_DIR) {
            preserved.push(entry.name.clone());
        }
    }
    preserved.sort();

    let cfg_text = encode_enable_cfg(cfg);
    let readme_text = render_readme(cfg);
    let mut files = Vec::with_capacity(2);
    for (rel_path, content) in [
        (ENABLE_CFG_REL_PATH, cfg_text),
        (ENABLE_README_REL_PATH, readme_text),
    ] {
        validate_rel_path(rel_path)
            .map_err(|e| Gr4CfwError::SdStagingRejected(format!("invalid path {rel_path}: {e}")))?;
        let sha256 = sha256_hex(content.as_bytes());
        files.push(StagedTextFile {
            rel_path: rel_path.to_owned(),
            size_bytes: content.len() as u64,
            sha256,
            content,
        });
    }

    Ok(EnableSdStagePlan {
        camera_drive: drive,
        effective_config: cfg.effective(),
        rtos_slot: cfg.to_rtos_slot(),
        linux_ipc_slot: cfg.to_linux_ipc_slot(),
        files,
        preserved_root_entries: preserved,
        dcim_present_and_untouched: dcim_present,
    })
}

/// Receipt returned after writing, syncing, and reading back `GR/ENABLE.CFG`
/// and `GR/README.txt` on a mounted microSD directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnableSdStageReceipt {
    pub plan: EnableSdStagePlan,
    pub readback_verified: bool,
}

fn reject_symlink_or_wrong_kind(path: &Path, expect_dir: bool, label: &str) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            let ft = meta.file_type();
            if ft.is_symlink() {
                return Err(Gr4CfwError::SdStagingRejected(format!(
                    "refusing to follow symlink at `{label}`"
                )));
            }
            if expect_dir && !ft.is_dir() {
                return Err(Gr4CfwError::SdStagingRejected(format!(
                    "`{label}` exists and is not a directory"
                )));
            }
            if !expect_dir && !ft.is_file() {
                return Err(Gr4CfwError::SdStagingRejected(format!(
                    "`{label}` exists and is not a regular file"
                )));
            }
            Ok(true)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(Gr4CfwError::io("stat SD staging target", e)),
    }
}

/// Writes `GR/ENABLE.CFG` and `GR/README.txt` into a mounted microSD root,
/// refusing non-`C:\` camera drives, `DCIM` root targets, symlinks, and stale
/// root updater/bypass files, then syncs and verifies SHA-256 read-back.
pub fn stage_enable_cfg_to_dir(
    sd_root: &Path,
    drive: CameraDrive,
    cfg: &EnableConfig,
) -> Result<EnableSdStageReceipt> {
    drive.require_microsd()?;
    if let Some(s) = sd_root.to_str() {
        let b = s.as_bytes();
        if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
            let ch = (b[0] as char).to_ascii_uppercase();
            if matches!(ch, 'I' | 'H' | 'A' | 'B' | 'E' | 'F' | 'G' | 'J' | 'M')
                && b.get(2) == Some(&b'\\')
                && !cfg!(windows)
            {
                return Err(Gr4CfwError::SdStagingRejected(format!(
                    "refusing camera drive path `{s}`"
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
            "refusing to stage inside a `DCIM` directory".to_owned(),
        ));
    }
    let root_meta = fs::metadata(sd_root).map_err(|e| Gr4CfwError::io("stat SD root", e))?;
    if !root_meta.is_dir() {
        return Err(Gr4CfwError::SdStagingRejected(
            "SD root path is not a directory".to_owned(),
        ));
    }

    let mut existing = Vec::new();
    for item in fs::read_dir(sd_root).map_err(|e| Gr4CfwError::io("read SD root", e))? {
        let item = item.map_err(|e| Gr4CfwError::io("read SD root entry", e))?;
        let name = item.file_name().to_string_lossy().into_owned();
        let ft = item
            .file_type()
            .map_err(|e| Gr4CfwError::io("stat SD root entry", e))?;
        existing.push(SdRootEntry {
            name,
            is_dir: ft.is_dir(),
        });
    }

    let plan = build_enable_sd_stage(cfg, drive, &existing)?;

    let gr_dir = sd_root.join(ENABLE_SD_DIR);
    if !reject_symlink_or_wrong_kind(&gr_dir, true, ENABLE_SD_DIR)? {
        fs::create_dir(&gr_dir).map_err(|e| Gr4CfwError::io("create GR directory", e))?;
    }

    for staged in &plan.files {
        let leaf = staged
            .rel_path
            .strip_prefix("GR/")
            .ok_or_else(|| Gr4CfwError::SdStagingRejected("path escapes GR/".to_owned()))?;
        let dest = gr_dir.join(leaf);
        reject_symlink_or_wrong_kind(&dest, false, &staged.rel_path)?;
        {
            let mut f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&dest)
                .map_err(|e| Gr4CfwError::io("open staged file", e))?;
            f.write_all(staged.content.as_bytes())
                .map_err(|e| Gr4CfwError::io("write staged file", e))?;
            f.sync_all()
                .map_err(|e| Gr4CfwError::io("sync staged file", e))?;
        }

        let readback = fs::read(&dest).map_err(|e| Gr4CfwError::io("read back staged file", e))?;
        let actual_sha = sha256_hex(&readback);
        if actual_sha != staged.sha256 {
            return Err(Gr4CfwError::Sha256Mismatch {
                component: staged.rel_path.clone(),
                expected: staged.sha256.clone(),
                actual: actual_sha,
            });
        }
    }

    Ok(EnableSdStageReceipt {
        plan,
        readback_verified: true,
    })
}
