//! Vendor-agnostic, `#![no_std]`-clean multi-camera and interchangeable-lens
//! target registry, capability tiers, and compile-time-verified non-bypassable
//! per-vendor zero-flash safety policies.
//!
//! Every target in [`CAMERA_TARGETS`] carries an explicit [`SupportTier`],
//! [`CapabilitySet`], and [`FlashSafetyPolicy`]. Flash writes and persistent
//! NVRAM modifications are unconditionally disabled across every vendor and
//! tier (`flash_write == false`, `flash_write_allowed == false`), and
//! operations outside a target's [`CapabilitySet`] fail closed.

use crate::targets::ricoh_gr::CameraModel;
use core::fmt;
use serde::{Deserialize, Serialize};

/// Registered camera and lens manufacturer family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VendorId {
    Ricoh,
    Panasonic,
    Fujifilm,
}

impl VendorId {
    pub const ALL: [Self; 3] = [Self::Ricoh, Self::Panasonic, Self::Fujifilm];

    pub const fn slug(self) -> &'static str {
        match self {
            Self::Ricoh => "ricoh",
            Self::Panasonic => "panasonic",
            Self::Fujifilm => "fujifilm",
        }
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Ricoh => "Ricoh",
            Self::Panasonic => "Panasonic Lumix",
            Self::Fujifilm => "Fujifilm",
        }
    }

    pub const fn flash_safety_policy(self) -> FlashSafetyPolicy {
        match self {
            Self::Ricoh => RICOH_FLASH_SAFETY_POLICY,
            Self::Panasonic => PANASONIC_FLASH_SAFETY_POLICY,
            Self::Fujifilm => FUJIFILM_FLASH_SAFETY_POLICY,
        }
    }

    /// Parses a case-insensitive vendor identifier (`ricoh`, `panasonic`/`lumix`,
    /// `fujifilm`/`fuji`).
    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim();
        if eq_ascii_case(s, "ricoh") {
            Some(Self::Ricoh)
        } else if eq_ascii_case(s, "panasonic")
            || eq_ascii_case(s, "lumix")
            || eq_ascii_case(s, "panasonic-lumix")
            || eq_ascii_case(s, "panasonic_lumix")
        {
            Some(Self::Panasonic)
        } else if eq_ascii_case(s, "fujifilm")
            || eq_ascii_case(s, "fuji")
            || eq_ascii_case(s, "fujifilm-x")
            || eq_ascii_case(s, "fujifilm_x")
        {
            Some(Self::Fujifilm)
        } else {
            None
        }
    }
}

impl fmt::Display for VendorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.slug())
    }
}

/// Hardware form-factor classification for a registered target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetKind {
    FixedLensBody,
    InterchangeableBody,
    InterchangeableLens,
}

impl TargetKind {
    pub const ALL: [Self; 3] = [
        Self::FixedLensBody,
        Self::InterchangeableBody,
        Self::InterchangeableLens,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FixedLensBody => "fixed_lens_body",
            Self::InterchangeableBody => "interchangeable_body",
            Self::InterchangeableLens => "interchangeable_lens",
        }
    }

    pub const fn is_lens(self) -> bool {
        matches!(self, Self::InterchangeableLens)
    }
}

impl fmt::Display for TargetKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Verified processor architecture class for a registered target.
///
/// Targets whose binary instruction set has not been clean-room verified from
/// official firmware containers deliberately use [`Self::UnverifiedBodySoc`] or
/// [`Self::UnverifiedLensMcu`] rather than guessing proprietary internals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CpuArch {
    /// Clean-room verified ARMv7-A Cortex-A7 + VFPv4/NEON (e.g. Milbeaut SC2000A).
    Armv7aCortexA7,
    /// Clean-room verified ARMv8-A / AArch64 Cortex-A53 (e.g. Fujifilm X-Processor 5 / Socionext MARBLE).
    Armv8aCortexA53,
    /// Clean-room verified ARM Cortex-M microcontroller family (exact sub-core not yet pinned, e.g. Fujifilm `type=5` X-mount lens MCU).
    ArmCortexM,
    /// Clean-room verified ARM Cortex-M3 (ARMv7-M Thumb-2, e.g. Panasonic MFT lens MCU).
    ArmCortexM3,
    /// Clean-room verified Panasonic MN103S / AM34 UniPhier body SoC (+ ARMv7-A Wi-Fi/UI core).
    PanasonicAm34,
    /// Vendor imaging SoC whose exact firmware ISA is not yet binary-pinned in `gr-fw`.
    UnverifiedBodySoc,
    /// Interchangeable-lens focus/OIS microcontroller (ISA not yet binary-pinned in `gr-fw`).
    UnverifiedLensMcu,
}

impl CpuArch {
    pub const ALL: [Self; 7] = [
        Self::Armv7aCortexA7,
        Self::Armv8aCortexA53,
        Self::ArmCortexM,
        Self::ArmCortexM3,
        Self::PanasonicAm34,
        Self::UnverifiedBodySoc,
        Self::UnverifiedLensMcu,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Armv7aCortexA7 => "armv7a_cortex_a7",
            Self::Armv8aCortexA53 => "armv8a_cortex_a53",
            Self::ArmCortexM => "arm_cortex_m",
            Self::ArmCortexM3 => "arm_cortex_m3",
            Self::PanasonicAm34 => "panasonic_am34",
            Self::UnverifiedBodySoc => "unverified_body_soc",
            Self::UnverifiedLensMcu => "unverified_lens_mcu",
        }
    }
}

impl fmt::Display for CpuArch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Runtime operating-system topology on a registered body or lens target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OsKind {
    /// Real-time OS cores paired with an auxiliary embedded Linux subsystem (e.g. Ricoh GR III/IIIx/IV, Fujifilm X-Processor 5).
    HybridRtosLinux,
    /// Proprietary vendor body firmware / RTOS.
    ProprietaryRtos,
    /// Bare-metal or dedicated RTOS lens controller firmware.
    BareMetalMcu,
}

impl OsKind {
    pub const ALL: [Self; 3] = [
        Self::HybridRtosLinux,
        Self::ProprietaryRtos,
        Self::BareMetalMcu,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HybridRtosLinux => "hybrid_rtos_linux",
            Self::ProprietaryRtos => "proprietary_rtos",
            Self::BareMetalMcu => "bare_metal_mcu",
        }
    }
}

impl fmt::Display for OsKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Fail-closed firmware & hardware capability tier for a registered target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SupportTier {
    /// Pinned cryptographic container unpack/verification, verified off-card stock
    /// backup, safety-fenced in-RAM patch dry-runs, and reversible zero-flash SD
    /// trial-pack staging. Persistent flash writes remain unconditionally disabled.
    ContainerVerifyAndRamTrial,
    /// Read-only in-memory structural, SHA-256, entropy, and safety-tier inspection
    /// of user-supplied vendor firmware containers. Zero unpacking assumptions,
    /// zero SD trial-pack staging, and zero flash writes.
    ContainerInspectReadOnly,
    /// Closed-loop autofocus physics simulation, stock-firmware tether evaluation,
    /// and read-only file-level SHA-256/entropy/safety inspection only. Zero
    /// container unpacking, zero SD trial-pack staging, and zero flash writes.
    TetherAndSimOnly,
    /// Read-only pinned container inspection inside the shared zero-flash
    /// `gr`/`gr-wasm` dispatcher (`flash_write == false`,
    /// `flash_write_allowed == false`, `allows_trial_staging() == false`), with
    /// a dedicated, strictly isolated, mandatory-backup reversible patcher and
    /// installer module gated by its own exact stock SHA-256 and `G1`–`G8`
    /// safety contract (currently Fujifilm X half `x.5` via
    /// `targets::fujifilm_xhalf`, `cli/fujifilm-x-half`, and `web/fujifilm-x-half/`).
    IsolatedGatedPatcher,
}

impl SupportTier {
    pub const ALL: [Self; 4] = [
        Self::ContainerVerifyAndRamTrial,
        Self::ContainerInspectReadOnly,
        Self::TetherAndSimOnly,
        Self::IsolatedGatedPatcher,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ContainerVerifyAndRamTrial => "container_verify_and_ram_trial",
            Self::ContainerInspectReadOnly => "container_inspect_read_only",
            Self::TetherAndSimOnly => "tether_and_sim_only",
            Self::IsolatedGatedPatcher => "isolated_gated_patcher",
        }
    }

    pub const fn allows_trial_staging(self) -> bool {
        matches!(self, Self::ContainerVerifyAndRamTrial)
    }
}

impl fmt::Display for SupportTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Discrete operation gated by [`CapabilitySet`] and [`SupportTier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetCapability {
    ContainerInspect,
    ContainerVerify,
    StockBackupArchive,
    SdRamTrialPack,
    InRamPatchDryRun,
    StockTetherHil,
    AfSimulation,
    FlashWrite,
}

impl TargetCapability {
    pub const ALL: [Self; 8] = [
        Self::ContainerInspect,
        Self::ContainerVerify,
        Self::StockBackupArchive,
        Self::SdRamTrialPack,
        Self::InRamPatchDryRun,
        Self::StockTetherHil,
        Self::AfSimulation,
        Self::FlashWrite,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ContainerInspect => "container_inspect",
            Self::ContainerVerify => "container_verify",
            Self::StockBackupArchive => "stock_backup_archive",
            Self::SdRamTrialPack => "sd_ram_trial_pack",
            Self::InRamPatchDryRun => "in_ram_patch_dry_run",
            Self::StockTetherHil => "stock_tether_hil",
            Self::AfSimulation => "af_simulation",
            Self::FlashWrite => "flash_write",
        }
    }
}

impl fmt::Display for TargetCapability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Explicit per-target capability matrix. Compile-time checked against
/// [`SupportTier`] and the repository-wide zero-flash invariant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CapabilitySet {
    pub container_inspect: bool,
    pub container_verify: bool,
    pub stock_backup_archive: bool,
    pub sd_ram_trial_pack: bool,
    pub in_ram_patch_dry_run: bool,
    pub stock_tether_hil: bool,
    pub af_simulation: bool,
    /// Always `false` across every target and vendor (non-bypassable zero-flash fence).
    pub flash_write: bool,
}

impl CapabilitySet {
    pub const fn supports(self, cap: TargetCapability) -> bool {
        match cap {
            TargetCapability::ContainerInspect => self.container_inspect,
            TargetCapability::ContainerVerify => self.container_verify,
            TargetCapability::StockBackupArchive => self.stock_backup_archive,
            TargetCapability::SdRamTrialPack => self.sd_ram_trial_pack,
            TargetCapability::InRamPatchDryRun => self.in_ram_patch_dry_run,
            TargetCapability::StockTetherHil => self.stock_tether_hil,
            TargetCapability::AfSimulation => self.af_simulation,
            TargetCapability::FlashWrite => self.flash_write,
        }
    }

    /// Returns `true` iff this capability set satisfies all non-bypassable
    /// zero-flash and support-tier monotonicity invariants.
    pub const fn invariants_hold(self, tier: SupportTier) -> bool {
        if self.flash_write || !self.container_inspect {
            return false;
        }
        match tier {
            SupportTier::ContainerVerifyAndRamTrial => {
                self.container_verify
                    && self.stock_backup_archive
                    && self.sd_ram_trial_pack
                    && self.in_ram_patch_dry_run
            }
            SupportTier::ContainerInspectReadOnly
            | SupportTier::TetherAndSimOnly
            | SupportTier::IsolatedGatedPatcher => {
                !self.container_verify
                    && !self.stock_backup_archive
                    && !self.sd_ram_trial_pack
                    && !self.in_ram_patch_dry_run
            }
        }
    }
}

/// Shared non-volatile flash device and raw flash-utility blockers enforced
/// across all camera vendors.
pub const COMMON_BLOCKED_FLASH_DEVICES: &[&str] = &[
    "/dev/mtd",
    "/dev/nand",
    "/dev/mmcblk0",
    "/dev/ubi",
    "/dev/spidev",
    "/dev/block/mtd",
    "/dev/block/mmcblk0",
    "/sys/class/mtd",
    "/sys/block/mmcblk0",
    "/proc/mtd",
];

/// Raw flash-programming binaries blocked in every staging bundle and daemon path.
pub const COMMON_BLOCKED_FLASH_TOOLS: &[&str] = &[
    "nandwrite",
    "flashcp",
    "flash_erase",
    "flash_eraseall",
    "fw_setenv",
    "mtd_debug",
    "ubiupdatevol",
    "ubiformat",
];

/// Non-bypassable per-vendor zero-flash safety policy.
///
/// There is intentionally no runtime flag, environment variable, or builder
/// method that enables flash writes, persistent NVRAM edits, factory/service
/// flash modes, or SD-root firmware-updater staging for trial runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FlashSafetyPolicy {
    pub vendor: VendorId,
    pub flash_write_allowed: bool,
    pub persistent_nvram_write_allowed: bool,
    pub power_cycle_restores_stock: bool,
    pub blocked_device_nodes: &'static [&'static str],
    pub blocked_flash_tools: &'static [&'static str],
    pub blocked_updater_globs: &'static [&'static str],
    pub blocked_service_modes: &'static [&'static str],
    pub fenced_partitions: &'static [&'static str],
    pub fence_all_partitions: bool,
    pub power_cycle_invariant: &'static str,
}

impl FlashSafetyPolicy {
    /// Compile-time invariant check enforced on every vendor and target entry.
    pub const fn invariants_hold(&self) -> bool {
        !self.flash_write_allowed
            && !self.persistent_nvram_write_allowed
            && self.power_cycle_restores_stock
            && !self.blocked_device_nodes.is_empty()
            && !self.blocked_flash_tools.is_empty()
            && !self.blocked_updater_globs.is_empty()
            && !self.blocked_service_modes.is_empty()
            && !self.fenced_partitions.is_empty()
            && !self.power_cycle_invariant.is_empty()
    }

    /// Returns `true` if `filename_or_path` matches any blocked firmware-updater
    /// filename glob for this vendor (case-insensitive, checked on the basename).
    pub fn matches_updater_filename(&self, filename_or_path: &str) -> bool {
        if filename_or_path.as_bytes().contains(&0) {
            return false;
        }
        let trimmed = filename_or_path.trim_end_matches(['/', '\\']);
        let base = trimmed.rsplit(['/', '\\']).next().unwrap_or("");
        if base.is_empty() || base == "." || base == ".." {
            return false;
        }
        self.blocked_updater_globs
            .iter()
            .any(|glob| glob_match_ascii_case(glob, base))
    }

    /// Returns `true` if `path` resolves (after lexical `.`/`..` and separator
    /// normalization) to a blocked non-volatile flash device node or flash tool.
    ///
    /// Fails closed (`true`) on NUL/control characters or excessive path depth.
    pub fn is_blocked_device_path(&self, path: &str) -> bool {
        let bytes = path.as_bytes();
        if bytes.iter().any(|&b| b < 0x20 || b == 0x7f) {
            return true;
        }
        let mut stack = [""; 64];
        let mut depth = 0usize;
        let mut saw_root_or_escape = path.starts_with('/') || path.starts_with('\\');
        for seg in path.split(['/', '\\']) {
            if seg.is_empty() || seg == "." {
                continue;
            }
            if seg == ".." {
                if depth > 0 {
                    depth -= 1;
                } else {
                    saw_root_or_escape = true;
                }
                continue;
            }
            if depth >= stack.len() {
                return true;
            }
            stack[depth] = seg;
            depth += 1;
        }
        if depth == 0 {
            return false;
        }
        let last = stack[depth - 1];
        if self
            .blocked_flash_tools
            .iter()
            .any(|tool| eq_ascii_case(last, tool))
        {
            return true;
        }
        if saw_root_or_escape
            || eq_ascii_case(stack[0], "dev")
            || eq_ascii_case(stack[0], "sys")
            || eq_ascii_case(stack[0], "proc")
        {
            for prefix in self.blocked_device_nodes {
                if normalized_segments_match_prefix(&stack[..depth], prefix) {
                    return true;
                }
            }
        }
        false
    }

    /// Returns `true` if `mode` names a blocked factory/service/updater mode
    /// (case-insensitive).
    pub fn is_blocked_service_mode(&self, mode: &str) -> bool {
        let trimmed = mode.trim();
        !trimmed.is_empty()
            && self
                .blocked_service_modes
                .iter()
                .any(|blocked| eq_ascii_case(trimmed, blocked))
    }

    /// Returns `true` if `partition_tag` is unconditionally write-fenced under
    /// this policy (case-insensitive; always `true` when `fence_all_partitions`
    /// is set on read-only/tether-only vendor policies).
    pub fn is_fenced_partition(&self, partition_tag: &str) -> bool {
        if self.fence_all_partitions {
            return true;
        }
        let trimmed = partition_tag.trim();
        self.fenced_partitions
            .iter()
            .any(|tag| eq_ascii_case(trimmed, tag))
    }
}

/// Non-bypassable zero-flash safety policy for Ricoh GR III / IIIx / IV.
pub const RICOH_FLASH_SAFETY_POLICY: FlashSafetyPolicy = FlashSafetyPolicy {
    vendor: VendorId::Ricoh,
    flash_write_allowed: false,
    persistent_nvram_write_allowed: false,
    power_cycle_restores_stock: true,
    blocked_device_nodes: COMMON_BLOCKED_FLASH_DEVICES,
    blocked_flash_tools: COMMON_BLOCKED_FLASH_TOOLS,
    blocked_updater_globs: &["fwdc*.bin", "gr*_fw.bin", "firmware.bin"],
    blocked_service_modes: &[
        "sd_root_firmware_updater",
        "unadvertised_vendor_factory_ptp",
        "persistent_mtd_or_emmc_flash",
        "debug_unlock_token",
    ],
    fenced_partitions: &[
        "BOOTPARA", "DRAMPARA", "PARTPARA", "M0", "BOOT", "CPU", "SRIC", "FDRVPARA",
    ],
    fence_all_partitions: false,
    power_cycle_invariant:
        "Zero bytes written to internal flash/eMMC; removing the SD/microSD card and power-cycling restores 100% stock Ricoh firmware.",
};

/// Non-bypassable zero-flash safety policy for Panasonic Lumix bodies and MFT lenses.
pub const PANASONIC_FLASH_SAFETY_POLICY: FlashSafetyPolicy = FlashSafetyPolicy {
    vendor: VendorId::Panasonic,
    flash_write_allowed: false,
    persistent_nvram_write_allowed: false,
    power_cycle_restores_stock: true,
    blocked_device_nodes: COMMON_BLOCKED_FLASH_DEVICES,
    blocked_flash_tools: COMMON_BLOCKED_FLASH_TOOLS,
    blocked_updater_globs: &["*.bin", "*.lin"],
    blocked_service_modes: &[
        "sd_root_body_bin_updater",
        "sd_root_lens_lin_updater",
        "rom_backup_service_mode",
        "factory_eeprom_adjustment",
    ],
    fenced_partitions: &["ALL_BODY_FLASH", "ALL_LENS_MCU_FLASH", "ALL_EEPROM_CAL"],
    fence_all_partitions: true,
    power_cycle_invariant:
        "Read-only host inspection and stock-protocol tethering only; never copy body *.bin or lens *.lin files to an SD root, and power-cycling always boots 100% unmodified stock firmware.",
};

/// Non-bypassable zero-flash safety policy for Fujifilm X bodies and lenses.
pub const FUJIFILM_FLASH_SAFETY_POLICY: FlashSafetyPolicy = FlashSafetyPolicy {
    vendor: VendorId::Fujifilm,
    flash_write_allowed: false,
    persistent_nvram_write_allowed: false,
    power_cycle_restores_stock: true,
    blocked_device_nodes: COMMON_BLOCKED_FLASH_DEVICES,
    blocked_flash_tools: COMMON_BLOCKED_FLASH_TOOLS,
    blocked_updater_globs: &[
        "FPUPDATE.DAT",
        "XF*.DAT",
        "GF*.DAT",
        "XC*.DAT",
        "FWUP*.DAT",
    ],
    blocked_service_modes: &[
        "sd_root_fpupdate_dat_updater",
        "sd_root_lens_dat_updater",
        "disp_back_firmware_update_mode",
        "factory_service_calibration",
    ],
    fenced_partitions: &["ALL_BODY_FLASH", "ALL_LENS_MCU_FLASH", "ALL_EEPROM_CAL"],
    fence_all_partitions: true,
    power_cycle_invariant:
        "Tether, simulation, and read-only host .DAT inspection only; never copy FPUPDATE.DAT, FWUP*.DAT, or XF*/GF*/XC*.DAT to an SD root, and power-cycling always boots 100% unmodified stock firmware.",
};

/// Non-bypassable safety policy for Fujifilm X half (`X-HF1`, `KC36D10`) in
/// the shared `gr`/`gr-wasm` dispatcher.
///
/// The shared dispatcher remains strictly zero-flash (`flash_write_allowed =
/// false`). Persistent `v2.0.0-x.5.1` `DRAM CODE`-only patching/staging is
/// isolated exclusively inside `targets::fujifilm_xhalf` (`cli/fujifilm-x-half`,
/// `web/fujifilm-x-half/`)
/// behind mandatory `I1`–`I6` invariants, `G1`–`G8` gates, verified backup, and
/// exact stock SHA-256 matching; Stage-1 `ISP`, `DRAMPAR`, Linux, `RES A/B`,
/// and all 21 `HDR3` calibration files remain immutable.
pub const FUJIFILM_XHALF_FLASH_SAFETY_POLICY: FlashSafetyPolicy = FlashSafetyPolicy {
    vendor: VendorId::Fujifilm,
    flash_write_allowed: false,
    persistent_nvram_write_allowed: false,
    power_cycle_restores_stock: true,
    blocked_device_nodes: COMMON_BLOCKED_FLASH_DEVICES,
    blocked_flash_tools: COMMON_BLOCKED_FLASH_TOOLS,
    blocked_updater_globs: &["FPUPDATE.DAT", "firmware.brn", "*.brn"],
    blocked_service_modes: &[
        "sd_root_fpupdate_dat_updater",
        "sd_root_firmware_brn_isp_recovery",
        "ungated_clbt_service_mode",
        "direct_stage1_isp_or_hdr3_write",
    ],
    fenced_partitions: &["ISP", "DRAMPAR", "LINUX", "RES_A", "RES_B", "HDR3_CAL"],
    fence_all_partitions: false,
    power_cycle_invariant:
        "Shared gr/gr-wasm inspection and x.5 Tier-0 RAM trial write zero bytes to flash (power-cycling restores 100% stock). Persistent v2.0.0-x.5.1 DRAM CODE-only setup runs solely through the isolated x.5 workflow (fujifilm-x-half CLI / web/fujifilm-x-half/) under mandatory G1-G8 gates, verified backup, and R1/R2/R3 stock recovery.",
};

/// Canonical Apotelyt-style `<manufacturer>-<model>` identifier for every target
/// in [`CAMERA_TARGETS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CameraTargetId {
    #[serde(rename = "ricoh-gr-iii", alias = "ricoh-gr3")]
    RicohGr3,
    #[serde(rename = "ricoh-gr-iiix", alias = "ricoh-gr3x")]
    RicohGr3x,
    #[serde(rename = "ricoh-gr-iv", alias = "ricoh-gr4")]
    RicohGr4,
    PanasonicGm1,
    PanasonicGm5,
    #[serde(rename = "panasonic-h-fs12032")]
    PanasonicHFs12032,
    FujifilmX100vi,
    #[serde(rename = "fujifilm-x-t30-iii", alias = "fujifilm-xt30iii")]
    FujifilmXt30iii,
    FujifilmXf23f2,
    #[serde(rename = "fujifilm-xc15-45")]
    FujifilmXc1545,
    #[serde(rename = "fujifilm-x-half", alias = "fujifilm-xhalf")]
    FujifilmXhalf,
}

impl CameraTargetId {
    pub const ALL: [Self; 11] = [
        Self::RicohGr3,
        Self::RicohGr3x,
        Self::RicohGr4,
        Self::PanasonicGm1,
        Self::PanasonicGm5,
        Self::PanasonicHFs12032,
        Self::FujifilmX100vi,
        Self::FujifilmXt30iii,
        Self::FujifilmXf23f2,
        Self::FujifilmXc1545,
        Self::FujifilmXhalf,
    ];

    pub const fn slug(self) -> &'static str {
        match self {
            Self::RicohGr3 => "ricoh-gr-iii",
            Self::RicohGr3x => "ricoh-gr-iiix",
            Self::RicohGr4 => "ricoh-gr-iv",
            Self::PanasonicGm1 => "panasonic-gm1",
            Self::PanasonicGm5 => "panasonic-gm5",
            Self::PanasonicHFs12032 => "panasonic-h-fs12032",
            Self::FujifilmX100vi => "fujifilm-x100vi",
            Self::FujifilmXt30iii => "fujifilm-x-t30-iii",
            Self::FujifilmXf23f2 => "fujifilm-xf23f2",
            Self::FujifilmXc1545 => "fujifilm-xc15-45",
            Self::FujifilmXhalf => "fujifilm-x-half",
        }
    }

    pub const fn descriptor(self) -> &'static CameraTargetDescriptor {
        match self {
            Self::RicohGr3 => &CAMERA_TARGETS[0],
            Self::RicohGr3x => &CAMERA_TARGETS[1],
            Self::RicohGr4 => &CAMERA_TARGETS[2],
            Self::PanasonicGm1 => &CAMERA_TARGETS[3],
            Self::PanasonicGm5 => &CAMERA_TARGETS[4],
            Self::PanasonicHFs12032 => &CAMERA_TARGETS[5],
            Self::FujifilmX100vi => &CAMERA_TARGETS[6],
            Self::FujifilmXt30iii => &CAMERA_TARGETS[7],
            Self::FujifilmXf23f2 => &CAMERA_TARGETS[8],
            Self::FujifilmXc1545 => &CAMERA_TARGETS[9],
            Self::FujifilmXhalf => &CAMERA_TARGETS[10],
        }
    }
}

impl fmt::Display for CameraTargetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.slug())
    }
}

/// Complete, static descriptor for one registered camera body or lens target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CameraTargetDescriptor {
    pub id: CameraTargetId,
    pub slug: &'static str,
    pub aliases: &'static [&'static str],
    pub vendor: VendorId,
    pub display_name: &'static str,
    pub kind: TargetKind,
    pub mount: &'static str,
    pub hardware_summary: &'static str,
    pub cpu_arch: CpuArch,
    pub os_kind: OsKind,
    pub support_tier: SupportTier,
    pub capabilities: CapabilitySet,
    pub firmware_extensions: &'static [&'static str],
    pub pinned_firmware_version: Option<&'static str>,
    pub af_profile_id: Option<&'static str>,
    #[serde(skip_serializing)]
    pub ricoh_model: Option<CameraModel>,
    pub safety_policy: FlashSafetyPolicy,
}

impl CameraTargetDescriptor {
    pub const fn supports(&self, cap: TargetCapability) -> bool {
        self.capabilities.supports(cap)
    }

    pub fn matches_slug_or_alias(&self, query: &str) -> bool {
        let q = query.trim();
        if q.is_empty() {
            return false;
        }
        eq_ascii_case(self.slug, q) || self.aliases.iter().any(|alias| eq_ascii_case(alias, q))
    }
}

const RICOH_GR3_CAPS: CapabilitySet = CapabilitySet {
    container_inspect: true,
    container_verify: true,
    stock_backup_archive: true,
    sd_ram_trial_pack: true,
    in_ram_patch_dry_run: true,
    stock_tether_hil: false,
    af_simulation: true,
    flash_write: false,
};

const RICOH_GR4_CAPS: CapabilitySet = CapabilitySet {
    stock_tether_hil: true,
    ..RICOH_GR3_CAPS
};

const PANASONIC_BODY_CAPS: CapabilitySet = CapabilitySet {
    container_inspect: true,
    container_verify: false,
    stock_backup_archive: false,
    sd_ram_trial_pack: false,
    in_ram_patch_dry_run: false,
    stock_tether_hil: true,
    af_simulation: true,
    flash_write: false,
};

const PANASONIC_LENS_CAPS: CapabilitySet = CapabilitySet {
    container_inspect: true,
    container_verify: false,
    stock_backup_archive: false,
    sd_ram_trial_pack: false,
    in_ram_patch_dry_run: false,
    stock_tether_hil: false,
    af_simulation: true,
    flash_write: false,
};

const FUJIFILM_SIM_CAPS: CapabilitySet = CapabilitySet {
    container_inspect: true,
    container_verify: false,
    stock_backup_archive: false,
    sd_ram_trial_pack: false,
    in_ram_patch_dry_run: false,
    stock_tether_hil: false,
    af_simulation: true,
    flash_write: false,
};

const FUJIFILM_XHALF_CAPS: CapabilitySet = CapabilitySet {
    container_inspect: true,
    container_verify: false,
    stock_backup_archive: false,
    sd_ram_trial_pack: false,
    in_ram_patch_dry_run: false,
    stock_tether_hil: false,
    af_simulation: false,
    flash_write: false,
};

/// Unified authoritative registry of all registered camera bodies and lenses
/// across Ricoh GR, Panasonic Lumix, Fujifilm X, and Fujifilm X half.
pub const CAMERA_TARGETS: [CameraTargetDescriptor; 11] = [
    CameraTargetDescriptor {
        id: CameraTargetId::RicohGr3,
        slug: "ricoh-gr-iii",
        aliases: &["ricoh-gr3", "gr3", "gr-iii", "gr_iii", "ricoh_gr3", "kb588"],
        vendor: VendorId::Ricoh,
        display_name: "Ricoh GR III",
        kind: TargetKind::FixedLensBody,
        mount: "Fixed",
        hardware_summary: "24.2 MP APS-C IMX293 (26.35% 1D PDAF), 18.3 mm f/2.8 leaf shutter, 3-axis IBIS, Milbeaut SC2000A (KB588)",
        cpu_arch: CpuArch::Armv7aCortexA7,
        os_kind: OsKind::HybridRtosLinux,
        support_tier: SupportTier::ContainerVerifyAndRamTrial,
        capabilities: RICOH_GR3_CAPS,
        firmware_extensions: &[".bin", ".zip"],
        pinned_firmware_version: Some("2.21"),
        af_profile_id: Some("ricoh_gr3"),
        ricoh_model: Some(CameraModel::Kb588),
        safety_policy: RICOH_FLASH_SAFETY_POLICY,
    },
    CameraTargetDescriptor {
        id: CameraTargetId::RicohGr3x,
        slug: "ricoh-gr-iiix",
        aliases: &[
            "ricoh-gr3x",
            "gr3x",
            "gr-iiix",
            "gr_iiix",
            "ricoh_gr3x",
            "kb609",
        ],
        vendor: VendorId::Ricoh,
        display_name: "Ricoh GR IIIx",
        kind: TargetKind::FixedLensBody,
        mount: "Fixed",
        hardware_summary: "24.2 MP APS-C IMX293 (26.35% 1D PDAF), 26.1 mm f/2.8 leaf shutter, 3-axis IBIS, Milbeaut SC2000A (KB609)",
        cpu_arch: CpuArch::Armv7aCortexA7,
        os_kind: OsKind::HybridRtosLinux,
        support_tier: SupportTier::ContainerVerifyAndRamTrial,
        capabilities: RICOH_GR3_CAPS,
        firmware_extensions: &[".bin", ".zip"],
        pinned_firmware_version: Some("1.71"),
        af_profile_id: Some("ricoh_gr3x"),
        ricoh_model: Some(CameraModel::Kb609),
        safety_policy: RICOH_FLASH_SAFETY_POLICY,
    },
    CameraTargetDescriptor {
        id: CameraTargetId::RicohGr4,
        slug: "ricoh-gr-iv",
        aliases: &["ricoh-gr4", "gr4", "gr-iv", "gr_iv", "ricoh_gr4", "kb636"],
        vendor: VendorId::Ricoh,
        display_name: "Ricoh GR IV",
        kind: TargetKind::FixedLensBody,
        mount: "Fixed",
        hardware_summary: "25.7 MP APS-C BSI IMX571 (62.53% 1D PDAF), 18.3 mm f/2.8 leaf shutter, 5-axis IBIS, Milbeaut SC2000A (KB636)",
        cpu_arch: CpuArch::Armv7aCortexA7,
        os_kind: OsKind::HybridRtosLinux,
        support_tier: SupportTier::ContainerVerifyAndRamTrial,
        capabilities: RICOH_GR4_CAPS,
        firmware_extensions: &[".bin", ".zip"],
        pinned_firmware_version: Some("1.21"),
        af_profile_id: Some("ricoh_gr4"),
        ricoh_model: Some(CameraModel::Kb636),
        safety_policy: RICOH_FLASH_SAFETY_POLICY,
    },
    CameraTargetDescriptor {
        id: CameraTargetId::PanasonicGm1,
        slug: "panasonic-gm1",
        aliases: &["gm1", "dmc-gm1", "dmc_gm1", "lumix-gm1", "panasonic_gm1"],
        vendor: VendorId::Panasonic,
        display_name: "Panasonic Lumix DMC-GM1",
        kind: TargetKind::InterchangeableBody,
        mount: "Micro Four Thirds",
        hardware_summary: "16.0 MP Live MOS Micro Four Thirds (17.3x13.0 mm), Venus Engine (MN103S/AM34 + ARMv7-A), 240 fps CDAF, no IBIS, Wi-Fi",
        cpu_arch: CpuArch::PanasonicAm34,
        os_kind: OsKind::ProprietaryRtos,
        support_tier: SupportTier::ContainerInspectReadOnly,
        capabilities: PANASONIC_BODY_CAPS,
        firmware_extensions: &[".bin", ".zip"],
        pinned_firmware_version: None,
        af_profile_id: Some("panasonic_gm1_12_32"),
        ricoh_model: None,
        safety_policy: PANASONIC_FLASH_SAFETY_POLICY,
    },
    CameraTargetDescriptor {
        id: CameraTargetId::PanasonicGm5,
        slug: "panasonic-gm5",
        aliases: &["gm5", "dmc-gm5", "dmc_gm5", "lumix-gm5", "panasonic_gm5"],
        vendor: VendorId::Panasonic,
        display_name: "Panasonic Lumix DMC-GM5",
        kind: TargetKind::InterchangeableBody,
        mount: "Micro Four Thirds",
        hardware_summary: "16.0 MP Live MOS Micro Four Thirds (17.3x13.0 mm), Venus Engine (MN103S/AM34 + ARMv7-A), 240 fps CDAF, EVF, no IBIS, Wi-Fi",
        cpu_arch: CpuArch::PanasonicAm34,
        os_kind: OsKind::ProprietaryRtos,
        support_tier: SupportTier::ContainerInspectReadOnly,
        capabilities: PANASONIC_BODY_CAPS,
        firmware_extensions: &[".bin", ".zip"],
        pinned_firmware_version: None,
        af_profile_id: Some("panasonic_gm5_12_32"),
        ricoh_model: None,
        safety_policy: PANASONIC_FLASH_SAFETY_POLICY,
    },
    CameraTargetDescriptor {
        id: CameraTargetId::PanasonicHFs12032,
        slug: "panasonic-h-fs12032",
        aliases: &[
            "h-fs12032",
            "h_fs12032",
            "fs12032",
            "lumix-12-32",
            "panasonic_h_fs12032",
        ],
        vendor: VendorId::Panasonic,
        display_name: "Panasonic Lumix G Vario 12-32mm f/3.5-5.6 ASPH. MEGA O.I.S. (H-FS12032)",
        kind: TargetKind::InterchangeableLens,
        mount: "Micro Four Thirds",
        hardware_summary: "12-32 mm f/3.5-5.6 collapsible MFT zoom, internal-focus 240 fps stepping drive, MEGA O.I.S., ARM Cortex-M3 MCU (H-FS12032)",
        cpu_arch: CpuArch::ArmCortexM3,
        os_kind: OsKind::BareMetalMcu,
        support_tier: SupportTier::ContainerInspectReadOnly,
        capabilities: PANASONIC_LENS_CAPS,
        firmware_extensions: &[".lin", ".zip"],
        pinned_firmware_version: None,
        af_profile_id: Some("panasonic_gm1_12_32"),
        ricoh_model: None,
        safety_policy: PANASONIC_FLASH_SAFETY_POLICY,
    },
    CameraTargetDescriptor {
        id: CameraTargetId::FujifilmX100vi,
        slug: "fujifilm-x100vi",
        aliases: &["x100vi", "fuji-x100vi", "fuji_x100vi", "fujifilm_x100vi"],
        vendor: VendorId::Fujifilm,
        display_name: "Fujifilm X100VI",
        kind: TargetKind::FixedLensBody,
        mount: "Fixed",
        hardware_summary: "40.2 MP APS-C X-Trans CMOS 5 HR, 23 mm f/2 II leaf shutter, 4-stop ND, 5-axis IBIS, X-Processor 5 (Socionext MARBLE 4x Cortex-A53 AArch64 RTOS + Linux 4.9.92; FPUPDATE.DAT type=8, v1.31 verified: b^0xFF + Method-4 LZ77, unencrypted, 72 B ASN.1 DER ECDSA/SHA-256 signature trailer)",
        cpu_arch: CpuArch::Armv8aCortexA53,
        os_kind: OsKind::HybridRtosLinux,
        support_tier: SupportTier::TetherAndSimOnly,
        capabilities: FUJIFILM_SIM_CAPS,
        firmware_extensions: &[".dat", ".zip"],
        pinned_firmware_version: None,
        af_profile_id: Some("fuji_x100vi"),
        ricoh_model: None,
        safety_policy: FUJIFILM_FLASH_SAFETY_POLICY,
    },
    CameraTargetDescriptor {
        id: CameraTargetId::FujifilmXt30iii,
        slug: "fujifilm-x-t30-iii",
        aliases: &[
            "fujifilm-xt30iii",
            "xt30iii",
            "x-t30iii",
            "x-t30-iii",
            "fuji-xt30iii",
            "fuji_xt30iii",
            "fujifilm_xt30iii",
        ],
        vendor: VendorId::Fujifilm,
        display_name: "Fujifilm X-T30 III",
        kind: TargetKind::InterchangeableBody,
        mount: "Fujifilm X",
        hardware_summary: "26.1 MP APS-C X-Trans CMOS 4 BSI, focal-plane shutter, no IBIS, X-Processor 5 (Socionext MARBLE 4x Cortex-A53 AArch64 RTOS + Linux 4.9.92; FWUP0037.DAT type=8, v1.10 verified: b^0xFF + Method-4 LZ77, unencrypted, 72 B ASN.1 DER ECDSA/SHA-256 signature trailer)",
        cpu_arch: CpuArch::Armv8aCortexA53,
        os_kind: OsKind::HybridRtosLinux,
        support_tier: SupportTier::TetherAndSimOnly,
        capabilities: FUJIFILM_SIM_CAPS,
        firmware_extensions: &[".dat", ".zip"],
        pinned_firmware_version: None,
        af_profile_id: Some("fuji_xt30iii"),
        ricoh_model: None,
        safety_policy: FUJIFILM_FLASH_SAFETY_POLICY,
    },
    CameraTargetDescriptor {
        id: CameraTargetId::FujifilmXf23f2,
        slug: "fujifilm-xf23f2",
        aliases: &[
            "xf23f2",
            "xf23mmf2",
            "fuji-xf23f2",
            "fuji_xf23f2",
            "fujifilm_xf23f2",
        ],
        vendor: VendorId::Fujifilm,
        display_name: "Fujifilm XF 23mm f/2 R WR",
        kind: TargetKind::InterchangeableLens,
        mount: "Fujifilm X",
        hardware_summary: "23 mm f/2-f/16 weather-resistant X-mount prime, internal-focus stepping drive, no lens OIS (no public .DAT firmware update yet; factory v1.00, MCU ISA unverified)",
        cpu_arch: CpuArch::UnverifiedLensMcu,
        os_kind: OsKind::BareMetalMcu,
        support_tier: SupportTier::TetherAndSimOnly,
        capabilities: FUJIFILM_SIM_CAPS,
        firmware_extensions: &[".dat", ".zip"],
        pinned_firmware_version: None,
        af_profile_id: Some("fuji_xt30iii"),
        ricoh_model: None,
        safety_policy: FUJIFILM_FLASH_SAFETY_POLICY,
    },
    CameraTargetDescriptor {
        id: CameraTargetId::FujifilmXc1545,
        slug: "fujifilm-xc15-45",
        aliases: &[
            "xc15-45",
            "xc15_45",
            "xc1545",
            "fuji-xc15-45",
            "fuji_xc15_45",
            "fujifilm_xc15_45",
        ],
        vendor: VendorId::Fujifilm,
        display_name: "Fujifilm XC 15-45mm f/3.5-5.6 OIS PZ",
        kind: TargetKind::InterchangeableLens,
        mount: "Fujifilm X",
        hardware_summary: "15-45 mm f/3.5-5.6 X-mount power zoom, internal-focus stepping drive, optical image stabilization (OIS), ARM Cortex-M MCU (LX226A; v1.12 verified: 3-rev .zip XFUP0029/XFUP0036/XFUP0066.DAT, type=5 unsigned raw plaintext)",
        cpu_arch: CpuArch::ArmCortexM,
        os_kind: OsKind::BareMetalMcu,
        support_tier: SupportTier::TetherAndSimOnly,
        capabilities: FUJIFILM_SIM_CAPS,
        firmware_extensions: &[".dat", ".zip"],
        pinned_firmware_version: None,
        af_profile_id: Some("fuji_xt30iii_xc15_45"),
        ricoh_model: None,
        safety_policy: FUJIFILM_FLASH_SAFETY_POLICY,
    },
    CameraTargetDescriptor {
        id: CameraTargetId::FujifilmXhalf,
        slug: "fujifilm-x-half",
        aliases: &[
            "fujifilm-xhalf",
            "xhalf",
            "x-half",
            "x_half",
            "x-hf1",
            "xhf1",
            "x_hf1",
            "x.5",
            "x5",
            "fuji-xhalf",
            "fuji_xhalf",
            "fujifilm_xhalf",
            "kc36d10",
        ],
        vendor: VendorId::Fujifilm,
        display_name: "Fujifilm X half (X-HF1)",
        kind: TargetKind::FixedLensBody,
        mount: "Fixed",
        hardware_summary: "17.7 MP 1-inch vertical 3:4 Bayer IMX283 (4864x3648), FUJINON 10.8 mm f/2.8, iCatchtek SPCA6500 (CA6500A) dual-core Cortex-A7 ThreadX + Linux (KC36D10; pinned Ver. 2.00 / 2.00.06, isolated x.5 v2.0.0-x.5.1)",
        cpu_arch: CpuArch::Armv7aCortexA7,
        os_kind: OsKind::HybridRtosLinux,
        support_tier: SupportTier::IsolatedGatedPatcher,
        capabilities: FUJIFILM_XHALF_CAPS,
        firmware_extensions: &[".dat", ".zip"],
        pinned_firmware_version: Some("2.00"),
        af_profile_id: None,
        ricoh_model: None,
        safety_policy: FUJIFILM_XHALF_FLASH_SAFETY_POLICY,
    },
];

/// Resolves a canonical Apotelyt-style target slug (`ricoh-gr-iv`,
/// `panasonic-gm1`, `panasonic-h-fs12032`, `fujifilm-x100vi`,
/// `fujifilm-x-half`, ...) or legacy short alias (`gr3`,
/// `gr3x`, `gr4`, `kb588`, `gm1`, `x100vi`, ...) case-insensitively.
pub fn resolve_camera_target(slug_or_alias: &str) -> Option<&'static CameraTargetDescriptor> {
    CAMERA_TARGETS
        .iter()
        .find(|target| target.matches_slug_or_alias(slug_or_alias))
}

/// Returns the canonical [`CameraTargetDescriptor`] for a Ricoh [`CameraModel`].
pub const fn target_for_ricoh_model(model: CameraModel) -> &'static CameraTargetDescriptor {
    match model {
        CameraModel::Kb588 => &CAMERA_TARGETS[0],
        CameraModel::Kb609 => &CAMERA_TARGETS[1],
        CameraModel::Kb636 => &CAMERA_TARGETS[2],
    }
}

/// Returns the vendor whose blocked firmware-updater filename globs match
/// `filename_or_path` (checking specific Ricoh `fwdc*.bin` and Fujifilm `*.DAT`
/// rules before Panasonic's catch-all `*.bin` / `*.lin` rule).
pub fn classify_updater_filename(filename_or_path: &str) -> Option<VendorId> {
    if RICOH_FLASH_SAFETY_POLICY.matches_updater_filename(filename_or_path) {
        Some(VendorId::Ricoh)
    } else if FUJIFILM_FLASH_SAFETY_POLICY.matches_updater_filename(filename_or_path)
        || FUJIFILM_XHALF_FLASH_SAFETY_POLICY.matches_updater_filename(filename_or_path)
    {
        Some(VendorId::Fujifilm)
    } else if PANASONIC_FLASH_SAFETY_POLICY.matches_updater_filename(filename_or_path) {
        Some(VendorId::Panasonic)
    } else {
        None
    }
}

const fn ascii_lower(b: u8) -> u8 {
    if b >= b'A' && b <= b'Z' {
        b + 32
    } else {
        b
    }
}

const fn eq_ascii_case(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut i = 0;
    while i < ab.len() {
        if ascii_lower(ab[i]) != ascii_lower(bb[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// Bounded iterative ASCII case-insensitive glob matcher supporting `*`
/// (zero or more bytes). Zero heap allocation and zero backtracking blowup.
fn glob_match_ascii_case(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let mut pi = 0usize;
    let mut ti = 0usize;
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && p[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if pi < p.len() && ascii_lower(p[pi]) == ascii_lower(t[ti]) {
            pi += 1;
            ti += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

fn normalized_segments_match_prefix(segments: &[&str], prefix: &str) -> bool {
    let mut p_iter = prefix.split('/').filter(|s| !s.is_empty()).peekable();
    let mut idx = 0usize;
    while let Some(p_seg) = p_iter.next() {
        let Some(&s_seg) = segments.get(idx) else {
            return false;
        };
        let is_last_prefix_seg = p_iter.peek().is_none();
        if is_last_prefix_seg {
            // Prefix-match the final segment so `/dev/mtd` catches `/dev/mtd0`,
            // `/dev/mtdblock0`, and `/dev/mtd/by-name`, and `/dev/mmcblk0`
            // catches `/dev/mmcblk0p1` and `/dev/mmcblk0boot0` while leaving
            // external `/dev/mmcblk1p1` unblocked.
            if s_seg.len() < p_seg.len() {
                return false;
            }
            let sb = s_seg.as_bytes();
            let pb = p_seg.as_bytes();
            let mut k = 0;
            while k < pb.len() {
                if ascii_lower(sb[k]) != ascii_lower(pb[k]) {
                    return false;
                }
                k += 1;
            }
            return true;
        } else if !eq_ascii_case(s_seg, p_seg) {
            return false;
        }
        idx += 1;
    }
    false
}

const fn verify_catalog_invariants() -> bool {
    if CAMERA_TARGETS.len() != CameraTargetId::ALL.len() {
        return false;
    }
    let mut i = 0;
    while i < CAMERA_TARGETS.len() {
        let t = &CAMERA_TARGETS[i];
        if !eq_ascii_case(t.slug, t.id.slug()) {
            return false;
        }
        if !eq_ascii_case(t.vendor.slug(), t.safety_policy.vendor.slug()) {
            return false;
        }
        if !t.safety_policy.invariants_hold() {
            return false;
        }
        if !t.capabilities.invariants_hold(t.support_tier) {
            return false;
        }
        let is_ricoh_trial = matches!(t.vendor, VendorId::Ricoh)
            && matches!(t.support_tier, SupportTier::ContainerVerifyAndRamTrial);
        if t.ricoh_model.is_some() != is_ricoh_trial {
            return false;
        }
        if t.firmware_extensions.is_empty() || t.display_name.is_empty() {
            return false;
        }
        // Ensure zero duplicate canonical slugs or aliases across the catalog.
        let mut j = i + 1;
        while j < CAMERA_TARGETS.len() {
            let u = &CAMERA_TARGETS[j];
            if eq_ascii_case(t.slug, u.slug) {
                return false;
            }
            let mut ai = 0;
            while ai < t.aliases.len() {
                if eq_ascii_case(t.aliases[ai], u.slug) {
                    return false;
                }
                let mut aj = 0;
                while aj < u.aliases.len() {
                    if eq_ascii_case(t.aliases[ai], u.aliases[aj]) {
                        return false;
                    }
                    aj += 1;
                }
                ai += 1;
            }
            let mut aj = 0;
            while aj < u.aliases.len() {
                if eq_ascii_case(t.slug, u.aliases[aj]) {
                    return false;
                }
                aj += 1;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

// Compile-time zero-flash, tier-monotonicity, and slug/alias uniqueness proof.
const _: () = assert!(verify_catalog_invariants());
