//! Isolated Ricoh GR III (`ricoh-gr-iii`, `KB588`, `v2.21`) and GR IIIx
//! (`ricoh-gr-iiix`, `KB609`, `v1.71`) `#![no_std]` code-cave layout, hook-site
//! SHA-256 constants, and `std`-gated freestanding ARMv7 C++17 cave builders.

use crate::contract::{CaveIsa, CaveRegionDescriptor, HookSiteSpec, TargetHookContract};

/// Default GR III `v2.21` / GR IIIx `v1.71` cave address for `SwFocusLimiter`.
pub const GR3_SW_FOCUS_LIMITER_CAVE_VA: u32 = 0x5300_2200;
/// Maximum byte capacity reserved for `SwFocusLimiter` cave (`1,024 B`).
pub const GR3_SW_FOCUS_LIMITER_CAVE_MAX: u32 = 0x0000_0400;
/// Verified stock `BL 0x533f136c` site in GR III/IIIx `CafProcess::UpdateFocusLimitState`.
pub const GR3_SW_FOCUS_LIMITER_HOOK_VA: u32 = 0x533f_4a6c;
/// Expected SHA-256 of the 4 stock bytes at [`GR3_SW_FOCUS_LIMITER_HOOK_VA`].
pub const GR3_SW_FOCUS_LIMITER_HOOK_SHA256: &str =
    "1c8423acc7c5e392488bda1b4f9321d482900b93918aa4b48159789de8a23d1c";

/// Default cave address for `ZafConf` ARMv7 NEON INT8 `PhaseConf-MLP` (GR3/3x & GR4).
pub const ZAF_CONF_NEON_CAVE_VA: u32 = 0x5300_2600;
/// Maximum byte capacity reserved for `ZafConf` NEON MLP cave (`4,096 B`).
pub const ZAF_CONF_NEON_CAVE_MAX: u32 = 0x0000_1000;
/// Verified stock `BL 0x533eaa54` site in GR III/IIIx `ZafContrast::CalcShiftedLrContrast`.
pub const GR3_ZAF_CONF_HOOK_VA: u32 = 0x5341_bc0c;
/// Expected SHA-256 of the 4 stock bytes at [`GR3_ZAF_CONF_HOOK_VA`].
pub const GR3_ZAF_CONF_HOOK_SHA256: &str =
    "952112a5e476919531fcc21a2e5e6d197d901332272354da3404da175362b18e";

/// Shared volatile RAM control/telemetry slot VAs matched to `ld/gr3_v221_syms.ld`
/// and `ld/gr4_v121_syms.ld`.
pub const SW_FOCUS_LIMITER_CFG_VA: u32 = 0x5f13_f000;
pub const SW_FOCUS_LIMITER_TEL_VA: u32 = 0x5f13_f020;
pub const ZAF_CONF_CFG_VA: u32 = 0x5f13_f040;
pub const ZAF_CONF_TEL_VA: u32 = 0x5f13_f060;

/// Verified executable zero-cave windows on GR III `v2.21` / GR IIIx `v1.71`.
pub const RICOH_GR3_CAVE_REGIONS: [CaveRegionDescriptor; 2] = [
    CaveRegionDescriptor {
        name: "SW_FOCUS_LIMITER_CAVE",
        base_va: GR3_SW_FOCUS_LIMITER_CAVE_VA,
        max_bytes: GR3_SW_FOCUS_LIMITER_CAVE_MAX,
        isa: CaveIsa::Arm,
        read_only_exec: true,
    },
    CaveRegionDescriptor {
        name: "ZAF_CONF_NEON_CAVE",
        base_va: ZAF_CONF_NEON_CAVE_VA,
        max_bytes: ZAF_CONF_NEON_CAVE_MAX,
        isa: CaveIsa::Arm,
        read_only_exec: true,
    },
];

/// Verified stock ARM32 `BL` hook sites shared by GR III `v2.21` and GR IIIx `v1.71`.
pub const RICOH_GR3_HOOK_SITES: [HookSiteSpec; 2] = [
    HookSiteSpec {
        name: "CAF_UPDATE_FOCUS_LIMIT_STATE_BL",
        va: GR3_SW_FOCUS_LIMITER_HOOK_VA,
        word_sha256: GR3_SW_FOCUS_LIMITER_HOOK_SHA256,
        expected_bl_target: Some(0x533f_136c),
    },
    HookSiteSpec {
        name: "ZAF_CALC_SHIFTED_LR_CONTRAST_BL",
        va: GR3_ZAF_CONF_HOOK_VA,
        word_sha256: GR3_ZAF_CONF_HOOK_SHA256,
        expected_bl_target: Some(0x533e_aa54),
    },
];

/// Exported freestanding C++17 cave entry points for GR III / GR IIIx.
pub const RICOH_GR3_HOOK_EXPORTS: [&str; 2] = ["gr_cave_sw_focus_limiter", "gr_cave_zaf_conf_neon"];

/// Registered `#![no_std]` hook contract for Ricoh GR III (`ricoh-gr-iii`, `v2.21`).
pub const RICOH_GR3_V221_HOOK_CONTRACT: TargetHookContract = TargetHookContract {
    target_slug: "ricoh-gr-iii",
    aliases: &["ricoh-gr3", "gr3", "gr-iii", "gr_iii", "ricoh_gr3", "kb588"],
    vendor_slug: "ricoh",
    firmware_version: "2.21",
    controller_exports: &[],
    hook_exports: &RICOH_GR3_HOOK_EXPORTS,
    cave_regions: &RICOH_GR3_CAVE_REGIONS,
    hook_sites: &RICOH_GR3_HOOK_SITES,
    actuator_fence: None,
    mailbox: None,
};

/// Registered `#![no_std]` hook contract for Ricoh GR IIIx (`ricoh-gr-iiix`, `v1.71`).
pub const RICOH_GR3X_V171_HOOK_CONTRACT: TargetHookContract = TargetHookContract {
    target_slug: "ricoh-gr-iiix",
    aliases: &[
        "ricoh-gr3x",
        "gr3x",
        "gr-iiix",
        "gr_iiix",
        "ricoh_gr3x",
        "kb609",
    ],
    vendor_slug: "ricoh",
    firmware_version: "1.71",
    controller_exports: &[],
    hook_exports: &RICOH_GR3_HOOK_EXPORTS,
    cave_regions: &RICOH_GR3_CAVE_REGIONS,
    hook_sites: &RICOH_GR3_HOOK_SITES,
    actuator_fence: None,
    mailbox: None,
};

const _: () = assert!(RICOH_GR3_V221_HOOK_CONTRACT.invariants_hold());
const _: () = assert!(RICOH_GR3X_V171_HOOK_CONTRACT.invariants_hold());

/// Path to `ld/gr3_v221_syms.ld`.
#[cfg(feature = "std")]
pub fn gr3_v221_syms_path() -> std::path::PathBuf {
    crate::hooks_root_dir().join("ld/gr3_v221_syms.ld")
}

/// Compiles `cpp/sw_focus_limiter.cpp` for GR III `v2.21` / GR IIIx `v1.71`
/// against `ld/gr3_v221_syms.ld` into [`GR3_SW_FOCUS_LIMITER_CAVE_VA`].
#[cfg(feature = "std")]
pub fn build_gr3_sw_focus_limiter_cave(
    toolchain: &crate::CaveToolchain,
) -> Result<crate::CompiledCave, crate::CaveBuildError> {
    let root = crate::hooks_root_dir();
    crate::CompiledCave::build(
        toolchain,
        &crate::CaveBuildSpec {
            sources: vec![root.join("cpp/sw_focus_limiter.cpp")],
            include_dirs: vec![root.join("cpp")],
            symbol_scripts: vec![gr3_v221_syms_path()],
            extra_symbols: std::collections::BTreeMap::new(),
            defines: vec![("GR_TARGET_GR3".into(), "1".into())],
            entry_symbol: "gr_cave_sw_focus_limiter".into(),
            cave_va: GR3_SW_FOCUS_LIMITER_CAVE_VA,
            max_size: GR3_SW_FOCUS_LIMITER_CAVE_MAX,
            isa: CaveIsa::Arm,
        },
    )
}

/// Compiles `cpp/zaf_conf_neon_mlp.cpp` (ARMv7 NEON INT8 `8 -> 16 -> 1` MLP)
/// for GR III `v2.21` / GR IIIx `v1.71` against `ld/gr3_v221_syms.ld`.
#[cfg(feature = "std")]
pub fn build_gr3_zaf_conf_neon_cave(
    toolchain: &crate::CaveToolchain,
) -> Result<crate::CompiledCave, crate::CaveBuildError> {
    let root = crate::hooks_root_dir();
    crate::CompiledCave::build(
        toolchain,
        &crate::CaveBuildSpec {
            sources: vec![root.join("cpp/zaf_conf_neon_mlp.cpp")],
            include_dirs: vec![root.join("cpp")],
            symbol_scripts: vec![gr3_v221_syms_path()],
            extra_symbols: std::collections::BTreeMap::new(),
            defines: vec![("GR_TARGET_GR3".into(), "1".into())],
            entry_symbol: "gr_cave_zaf_conf_neon".into(),
            cave_va: ZAF_CONF_NEON_CAVE_VA,
            max_size: ZAF_CONF_NEON_CAVE_MAX,
            isa: CaveIsa::Arm,
        },
    )
}
