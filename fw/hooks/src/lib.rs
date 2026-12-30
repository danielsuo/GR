#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

//! Camera-agnostic `#![no_std]` autofocus hook, code-cave layout, actuator
//! safety-fence, and volatile shared-RAM mailbox/telemetry contract
//! ([`contract`]), paired with strictly isolated per-camera target bindings
//! ([`targets`]) and a `std`-gated host freestanding ARMv7-A Cortex-A7 C++17
//! code-cave builder.
//!
//! With `default-features = false`, this crate compiles as pure `#![no_std]`
//! with zero heap or OS dependencies (verified on `thumbv7em-none-eabihf` and
//! `armv7-unknown-linux-musleabihf`). It has **zero** dependency on Unicorn or
//! any GPLv2 library and contains **zero** proprietary firmware bytes.

pub mod contract;
pub mod targets;

/// Backwards-compatible module alias for [`targets::ricoh_gr4`].
pub use targets::ricoh_gr4 as gr4_v121;

pub use contract::{
    extract_phase_conf_features_q7, ieee_crc32, seqlock_read_consistent, seqlock_write_in_progress,
    CaveIsa, CaveProfile, CaveRegionDescriptor, FocusLimitMode, HookActuatorFence, HookMailboxSpec,
    HookSiteSpec, PhaseConfFeatures, PhaseConfOperatingConfig, SwFocusLimiterConfig,
    SwFocusLimiterTelemetry, TargetHookContract, TelemetryRingHeader, ZafConfConfig,
    ZafConfTelemetry, FRONTIER_CONTROLLER_ABI_EXPORTS, TELEMETRY_RING_HEADER_BYTES,
};
#[cfg(feature = "std")]
pub use targets::ricoh_gr3::{
    build_gr3_sw_focus_limiter_cave, build_gr3_zaf_conf_neon_cave, gr3_v221_syms_path,
};
pub use targets::ricoh_gr3::{
    GR3_SW_FOCUS_LIMITER_CAVE_MAX, GR3_SW_FOCUS_LIMITER_CAVE_VA, GR3_SW_FOCUS_LIMITER_HOOK_SHA256,
    GR3_SW_FOCUS_LIMITER_HOOK_VA, GR3_ZAF_CONF_HOOK_SHA256, GR3_ZAF_CONF_HOOK_VA,
    SW_FOCUS_LIMITER_CFG_VA, SW_FOCUS_LIMITER_TEL_VA, ZAF_CONF_CFG_VA, ZAF_CONF_NEON_CAVE_MAX,
    ZAF_CONF_NEON_CAVE_VA, ZAF_CONF_TEL_VA,
};
#[cfg(feature = "std")]
pub use targets::ricoh_gr4::{build_gr4_zaf_conf_neon_cave, gr4_v121_syms_path};
pub use targets::ricoh_gr4::{GR4_ZAF_CONF_HOOK_SHA256, GR4_ZAF_CONF_HOOK_VA};
pub use targets::{hook_contract_for_target, HOOK_TARGET_CONTRACTS};

#[cfg(feature = "std")]
mod host {
    use super::*;
    use std::collections::BTreeMap;
    use std::fmt::Write as _;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use serde::{Deserialize, Serialize};
    use sha2::{Digest, Sha256};
    use thiserror::Error;

    /// Errors produced when compiling or linking a freestanding C++ code cave.
    #[derive(Debug, Error)]
    pub enum CaveBuildError {
        #[error("required LLVM tool `{tool}` not found (checked {candidates:?})")]
        MissingTool {
            tool: &'static str,
            candidates: Vec<String>,
        },
        #[error("invalid cave layout: {reason}")]
        InvalidLayout { reason: String },
        #[error("invalid C/ELF identifier `{name}` in {role} (must match [A-Za-z_][A-Za-z0-9_]*)")]
        InvalidSymbolName { role: &'static str, name: String },
        #[error("failed to execute `{program}`: {source}")]
        Io {
            program: String,
            #[source]
            source: std::io::Error,
        },
        #[error("`{stage}` failed with status {status}: {stderr}")]
        ToolFailed {
            stage: &'static str,
            status: String,
            stderr: String,
        },
        #[error(
            "compiled cave `{entry}` is empty or exceeds max_size ({size} > {max_size} bytes)"
        )]
        SizeOutOfBounds {
            entry: String,
            size: usize,
            max_size: u32,
        },
        #[error("entry symbol `{entry}` missing from linked cave ELF")]
        MissingEntrySymbol { entry: String },
        #[error("soft-float AP=6 RO ELF audit failed for `{artifact}`: {reason}")]
        AuditFailed { artifact: String, reason: String },
    }

    /// Discovered host LLVM cross-compilation toolchain for `armv7a-none-eabi`.
    #[derive(Debug, Clone)]
    pub struct CaveToolchain {
        pub clangxx: PathBuf,
        pub lld: PathBuf,
        /// True when `lld` points to `rust-lld` (which requires leading `-flavor gnu`).
        pub lld_flavor_gnu: bool,
        pub objcopy: PathBuf,
        pub nm: PathBuf,
    }

    impl CaveToolchain {
        /// Probes standard system paths, `PATH`, and the active Rust toolchain's
        /// bundled `rust-lld` (`-flavor gnu`) for `clang++`, `ld.lld`,
        /// `llvm-objcopy`, and `llvm-nm`.
        pub fn discover() -> Result<Self, CaveBuildError> {
            let (lld, lld_flavor_gnu) = find_lld()?;
            Ok(Self {
                clangxx: find_tool(
                    "clang++",
                    "GR_CLANGXX",
                    &["clang++-19", "clang++-18", "clang++"],
                )?,
                lld,
                lld_flavor_gnu,
                objcopy: find_tool(
                    "llvm-objcopy",
                    "GR_LLVM_OBJCOPY",
                    &["llvm-objcopy-19", "llvm-objcopy-18", "llvm-objcopy"],
                )?,
                nm: find_tool(
                    "llvm-nm",
                    "GR_LLVM_NM",
                    &["llvm-nm-19", "llvm-nm-18", "llvm-nm"],
                )?,
            })
        }
    }

    pub(crate) fn find_tool(
        tool: &'static str,
        env_key: &str,
        names: &[&str],
    ) -> Result<PathBuf, CaveBuildError> {
        let mut tried = Vec::new();
        if let Ok(explicit) = std::env::var(env_key) {
            if !explicit.is_empty() {
                let p = PathBuf::from(&explicit);
                if is_runnable(&p) {
                    return Ok(p);
                }
                tried.push(explicit);
            }
        }
        for name in names {
            let usr = PathBuf::from("/usr/bin").join(name);
            if is_runnable(&usr) {
                return Ok(usr);
            }
            tried.push(usr.display().to_string());
            let candidate = PathBuf::from(name);
            if is_runnable(&candidate) {
                return Ok(candidate);
            }
            tried.push((*name).to_string());
        }
        Err(CaveBuildError::MissingTool {
            tool,
            candidates: tried,
        })
    }

    fn find_lld() -> Result<(PathBuf, bool), CaveBuildError> {
        match find_tool("ld.lld", "GR_LLD", &["ld.lld-19", "ld.lld-18", "ld.lld"]) {
            Ok(path) => {
                let needs_flavor = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.contains("rust-lld"));
                Ok((path, needs_flavor))
            }
            Err(CaveBuildError::MissingTool {
                tool,
                mut candidates,
            }) => {
                if let Some(rust_lld) = discover_rust_lld() {
                    return Ok((rust_lld, true));
                }
                candidates.push("<rustc target-libdir>/../bin/rust-lld".into());
                Err(CaveBuildError::MissingTool { tool, candidates })
            }
            Err(other) => Err(other),
        }
    }

    pub(crate) fn discover_rust_lld() -> Option<PathBuf> {
        let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
        let out = Command::new(rustc)
            .args(["--print", "target-libdir"])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let libdir = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
        let candidate = libdir.parent()?.join("bin").join("rust-lld");
        let ok = Command::new(&candidate)
            .args(["-flavor", "gnu", "--version"])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        ok.then_some(candidate)
    }

    fn is_runnable(path: &Path) -> bool {
        let mut cmd = Command::new(path);
        if path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.contains("rust-lld"))
        {
            cmd.args(["-flavor", "gnu"]);
        }
        cmd.arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    /// Specification for compiling a freestanding C++17 `A7RTOS` code cave.
    #[derive(Debug, Clone)]
    pub struct CaveBuildSpec {
        pub sources: Vec<PathBuf>,
        pub include_dirs: Vec<PathBuf>,
        pub symbol_scripts: Vec<PathBuf>,
        pub extra_symbols: BTreeMap<String, u32>,
        pub defines: Vec<(String, String)>,
        pub entry_symbol: String,
        pub cave_va: u32,
        pub max_size: u32,
        pub isa: CaveIsa,
    }

    /// Compiled, position-pinned flat binary payload ready for in-RAM overlay splice.
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct CompiledCave {
        pub entry_symbol: String,
        pub cave_va: u32,
        /// Architectural entry VA (with bit 0 set when [`CaveIsa::Thumb2`]).
        pub entry_va: u32,
        pub isa: CaveIsa,
        pub bytes: Vec<u8>,
        pub sha256: String,
        pub symbols: BTreeMap<String, u32>,
    }

    impl CompiledCave {
        /// Compiles and links `spec` into a flat binary verified to contain zero
        /// writable `.data`/`.bss`, zero `.init_array` static constructors, and
        /// zero exception unwinding tables.
        pub fn build(
            toolchain: &CaveToolchain,
            spec: &CaveBuildSpec,
        ) -> Result<Self, CaveBuildError> {
            Self::build_with_profile(toolchain, spec, CaveProfile::HardFloatNeonO2)
        }

        /// Compiles and links `spec` under an explicit [`CaveProfile`].
        pub fn build_with_profile(
            toolchain: &CaveToolchain,
            spec: &CaveBuildSpec,
            profile: CaveProfile,
        ) -> Result<Self, CaveBuildError> {
            let (cave, _) = Self::build_inner(toolchain, spec, profile, false)?;
            Ok(cave)
        }

        pub(crate) fn build_inner(
            toolchain: &CaveToolchain,
            spec: &CaveBuildSpec,
            profile: CaveProfile,
            audit_soft_float: bool,
        ) -> Result<(Self, Option<gr4_v121::SoftFloatElfAudit>), CaveBuildError> {
            if spec.sources.is_empty() {
                return Err(CaveBuildError::InvalidLayout {
                    reason: "at least one C++ source file is required".into(),
                });
            }
            validate_c_ident("entry_symbol", &spec.entry_symbol)?;
            for name in spec.extra_symbols.keys() {
                validate_c_ident("extra_symbols", name)?;
            }
            for (name, _) in &spec.defines {
                validate_c_ident("defines", name)?;
            }
            if !spec.cave_va.is_multiple_of(4) {
                return Err(CaveBuildError::InvalidLayout {
                    reason: format!("cave_va {:#010x} must be 4-byte aligned", spec.cave_va),
                });
            }
            if spec.max_size == 0 || !spec.max_size.is_multiple_of(4) {
                return Err(CaveBuildError::InvalidLayout {
                    reason: format!(
                        "max_size {:#x} must be non-zero and 4-byte aligned",
                        spec.max_size
                    ),
                });
            }
            let cave_end_va = spec.cave_va.checked_add(spec.max_size).ok_or_else(|| {
                CaveBuildError::InvalidLayout {
                    reason: format!(
                        "cave_va {:#010x} + max_size {:#x} overflows 32-bit address space",
                        spec.cave_va, spec.max_size
                    ),
                }
            })?;

            let work = tempfile::tempdir().map_err(|source| CaveBuildError::Io {
                program: "tempdir".into(),
                source,
            })?;

            let isa_flag = match spec.isa {
                CaveIsa::Arm => "-marm",
                CaveIsa::Thumb2 => "-mthumb",
            };

            let mut objects = Vec::with_capacity(spec.sources.len());
            for (idx, src) in spec.sources.iter().enumerate() {
                let obj = work.path().join(format!("unit_{idx}.o"));
                let mut cmd = Command::new(&toolchain.clangxx);
                match profile {
                    CaveProfile::HardFloatNeonO2 => {
                        cmd.args([
                            "-target",
                            "armv7a-none-eabi",
                            "-mcpu=cortex-a7",
                            "-mfpu=neon-vfpv4",
                            "-mfloat-abi=hard",
                            isa_flag,
                            "-std=c++17",
                            "-O2",
                        ]);
                    }
                    CaveProfile::SoftFloatNoFpuOz => {
                        cmd.args([
                            "--target=armv7-none-eabi",
                            "-mcpu=cortex-a7",
                            isa_flag,
                            "-mfloat-abi=soft",
                            "-mfpu=none",
                            "-std=c++17",
                            "-Oz",
                        ]);
                    }
                }
                cmd.args([
                    "-ffreestanding",
                    "-fno-builtin",
                    "-fno-exceptions",
                    "-fno-rtti",
                    "-fno-unwind-tables",
                    "-fno-asynchronous-unwind-tables",
                    "-fno-threadsafe-statics",
                    "-fno-stack-protector",
                    "-fno-pic",
                    "-ffunction-sections",
                    "-fdata-sections",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-c",
                ]);
                for inc in &spec.include_dirs {
                    cmd.arg("-I").arg(inc);
                }
                for (k, v) in &spec.defines {
                    if v.is_empty() {
                        cmd.arg(format!("-D{k}"));
                    } else {
                        cmd.arg(format!("-D{k}={v}"));
                    }
                }
                cmd.arg(src).arg("-o").arg(&obj);
                run_checked(&mut cmd, "clang++")?;
                if audit_soft_float {
                    gr4_v121::check_object_no_aeabi(toolchain, &obj, &spec.entry_symbol)?;
                }
                objects.push(obj);
            }

            // Assemble zero-byte `STT_FUNC` definitions for `/* @func */`-tagged
            // `PROVIDE(...)` entries in `symbol_scripts` plus `extra_symbols`
            // (with `extra_symbols` taking precedence) so `ld.lld` emits exact
            // ARM <-> Thumb-2 `BL`/`BLX` interworking (bit 0 == 0 -> ARM `STT_FUNC`,
            // bit 0 == 1 -> Thumb `STT_FUNC`), while `--fatal-warnings` rejects any
            // untyped `STT_NOTYPE` branch target fail-closed.
            let mut func_symbols = collect_script_func_symbols(&spec.symbol_scripts)?;
            for (name, addr) in &spec.extra_symbols {
                func_symbols.insert(name.clone(), *addr);
            }
            if !func_symbols.is_empty() {
                let mut asm = String::from(".syntax unified\n");
                for (name, addr) in &func_symbols {
                    let _ = writeln!(asm, ".global {name}");
                    let _ = writeln!(asm, ".type {name}, %function");
                    let _ = writeln!(asm, ".set {name}, {addr:#010x}");
                }
                let asm_path = work.path().join("ext_syms.s");
                let asm_obj = work.path().join("ext_syms.o");
                fs::write(&asm_path, asm).map_err(|source| CaveBuildError::Io {
                    program: "write ext_syms.s".into(),
                    source,
                })?;
                let mut cmd = Command::new(&toolchain.clangxx);
                match profile {
                    CaveProfile::HardFloatNeonO2 => {
                        cmd.args(["-target", "armv7a-none-eabi", "-mcpu=cortex-a7", "-c"]);
                    }
                    CaveProfile::SoftFloatNoFpuOz => {
                        cmd.args([
                            "--target=armv7-none-eabi",
                            "-mcpu=cortex-a7",
                            "-mfloat-abi=soft",
                            "-mfpu=none",
                            "-c",
                        ]);
                    }
                }
                cmd.arg(&asm_path).arg("-o").arg(&asm_obj);
                run_checked(&mut cmd, "clang++")?;
                objects.push(asm_obj);
            }

            let ld_script = render_linker_script(spec);
            let ld_path = work.path().join("cave.ld");
            fs::write(&ld_path, ld_script).map_err(|source| CaveBuildError::Io {
                program: "write cave.ld".into(),
                source,
            })?;

            let elf_path = work.path().join("cave.elf");
            let mut link = Command::new(&toolchain.lld);
            if toolchain.lld_flavor_gnu {
                link.args(["-flavor", "gnu"]);
            }
            link.args([
                "--gc-sections",
                "--fatal-warnings",
                "--orphan-handling=error",
                "-nostdlib",
            ]);
            if matches!(profile, CaveProfile::SoftFloatNoFpuOz) {
                link.arg("--no-undefined");
            }
            for sym_ld in &spec.symbol_scripts {
                link.arg("-T").arg(sym_ld);
            }
            link.arg("-T").arg(&ld_path);
            for obj in &objects {
                link.arg(obj);
            }
            link.arg("-o").arg(&elf_path);
            run_checked(&mut link, "ld.lld")?;

            let mut nm_cmd = Command::new(&toolchain.nm);
            nm_cmd.args(["--defined-only", "-n"]).arg(&elf_path);
            let nm_out = run_checked(&mut nm_cmd, "llvm-nm")?;
            let symbols = parse_cave_nm_symbols(&nm_out);
            let raw_entry = symbols.get(&spec.entry_symbol).copied().ok_or_else(|| {
                CaveBuildError::MissingEntrySymbol {
                    entry: spec.entry_symbol.clone(),
                }
            })?;
            let entry_addr = raw_entry & !1;
            if !(spec.cave_va..cave_end_va).contains(&entry_addr) {
                return Err(CaveBuildError::InvalidLayout {
                reason: format!(
                    "entry `{}` resolved to {entry_addr:#010x}, outside cave [{:#010x}, {cave_end_va:#010x})",
                    spec.entry_symbol, spec.cave_va
                ),
            });
            }
            let entry_va = match spec.isa {
                CaveIsa::Arm => entry_addr,
                CaveIsa::Thumb2 => entry_addr | 1,
            };

            let bin_path = work.path().join("cave.bin");
            let mut copy = Command::new(&toolchain.objcopy);
            copy.args(["-O", "binary", "--only-section=.cave"])
                .arg(&elf_path)
                .arg(&bin_path);
            run_checked(&mut copy, "llvm-objcopy")?;

            let mut bytes = fs::read(&bin_path).map_err(|source| CaveBuildError::Io {
                program: "read cave.bin".into(),
                source,
            })?;
            // Pad to 4-byte boundary so instruction alignment stays canonical.
            while bytes.len() % 4 != 0 {
                bytes.push(0);
            }
            if bytes.is_empty() || bytes.len() > spec.max_size as usize {
                return Err(CaveBuildError::SizeOutOfBounds {
                    entry: spec.entry_symbol.clone(),
                    size: bytes.len(),
                    max_size: spec.max_size,
                });
            }

            let audit = if audit_soft_float {
                Some(gr4_v121::audit_soft_float_elf(
                    toolchain,
                    &elf_path,
                    &spec.entry_symbol,
                )?)
            } else {
                None
            };

            let sha256 = hex_sha256(&bytes);
            Ok((
                Self {
                    entry_symbol: spec.entry_symbol.clone(),
                    cave_va: spec.cave_va,
                    entry_va,
                    isa: spec.isa,
                    bytes,
                    sha256,
                    symbols,
                },
                audit,
            ))
        }
    }

    fn render_linker_script(spec: &CaveBuildSpec) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "ENTRY({entry});", entry = spec.entry_symbol);
        let _ = writeln!(
            s,
            "MEMORY {{ CAVE (rx) : ORIGIN = {:#010x}, LENGTH = {:#x} }}",
            spec.cave_va, spec.max_size
        );
        s.push_str(
        r#"SECTIONS {
  . = ORIGIN(CAVE);
  .cave : ALIGN(4) {
    __gr_cave_start = .;
    KEEP(*(.text.entry .text.entry.*))
    *(.text .text.*)
    . = ALIGN(4);
    *(.rodata .rodata.*)
    . = ALIGN(4);
  } > CAVE
  .init_array (NOLOAD) : {
    KEEP(*(.preinit_array .preinit_array.* .init_array .init_array.* .fini_array .fini_array.* .ctors .ctors.* .dtors .dtors.*))
  }
  .data (NOLOAD) : {
    *(.data .data.* .sdata .sdata.* .data.rel.ro .data.rel.ro.* .tdata .tdata.* .got .got.* .plt .plt.* .iplt .iplt.* .igot .igot.*)
  }
  .bss (NOLOAD) : {
    *(.bss .bss.* .sbss .sbss.* .tbss .tbss.* COMMON)
  }
  .relocs (NOLOAD) : {
    *(.rel.* .rela.*)
  }
  .symtab   0 : { *(.symtab) }
  .strtab   0 : { *(.strtab) }
  .shstrtab 0 : { *(.shstrtab) }
  /DISCARD/ : {
    *(.ARM.exidx* .ARM.extab* .ARM.attributes .comment .comment.* .note* .eh_frame* .debug* .llvm_addrsig)
  }
}
ASSERT(ADDR(.cave) == ORIGIN(CAVE), "cave output section shifted above cave_va; align cave_va to max input alignment");
ASSERT(__gr_cave_start == ORIGIN(CAVE), "cave start shifted above cave_va; align cave_va to max input alignment");
ASSERT(SIZEOF(.init_array) == 0, "static init/fini constructors forbidden in A7RTOS code cave");
ASSERT(SIZEOF(.data) == 0, "writable .data/.tdata/.data.rel.ro/.got forbidden in read/exec A7RTOS code cave");
ASSERT(SIZEOF(.bss) == 0, "writable .bss/.tbss forbidden in read/exec A7RTOS code cave");
ASSERT(SIZEOF(.relocs) == 0, "dynamic relocations forbidden in position-pinned A7RTOS code cave");
"#,
    );
        s
    }

    pub(crate) fn run_checked(
        cmd: &mut Command,
        stage: &'static str,
    ) -> Result<String, CaveBuildError> {
        let prog = cmd.get_program().to_string_lossy().into_owned();
        let out = cmd.output().map_err(|source| CaveBuildError::Io {
            program: prog,
            source,
        })?;
        if !out.status.success() {
            return Err(CaveBuildError::ToolFailed {
                stage,
                status: out.status.to_string(),
                stderr: String::from_utf8_lossy(&out.stderr).trim().to_owned(),
            });
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    fn validate_c_ident(role: &'static str, name: &str) -> Result<(), CaveBuildError> {
        let mut bytes = name.bytes();
        let valid = match bytes.next() {
            Some(first) if first.is_ascii_alphabetic() || first == b'_' => {
                bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
            }
            _ => false,
        };
        if !valid {
            return Err(CaveBuildError::InvalidSymbolName {
                role,
                name: name.to_owned(),
            });
        }
        Ok(())
    }

    /// Parses `PROVIDE(<ident> = 0x<hex>); /* @func */` entries from linker scripts
    /// so stock firmware functions carry `STT_FUNC` metadata for exact ARM <-> Thumb-2
    /// `BL`/`BLX` interworking (while untyped `PROVIDE` targets fail `--fatal-warnings`).
    fn collect_script_func_symbols(
        scripts: &[PathBuf],
    ) -> Result<BTreeMap<String, u32>, CaveBuildError> {
        let mut out = BTreeMap::new();
        for path in scripts {
            let content = fs::read_to_string(path).map_err(|source| CaveBuildError::Io {
                program: format!("read {}", path.display()),
                source,
            })?;
            for raw_line in content.lines() {
                if !raw_line.contains("@func") {
                    continue;
                }
                let Some(rest) = raw_line.trim_start().strip_prefix("PROVIDE(") else {
                    continue;
                };
                let Some((inside, _)) = rest.split_once(')') else {
                    return Err(CaveBuildError::InvalidLayout {
                        reason: format!(
                            "malformed @func PROVIDE in {}: `{raw_line}`",
                            path.display()
                        ),
                    });
                };
                let Some((name_raw, addr_raw)) = inside.split_once('=') else {
                    return Err(CaveBuildError::InvalidLayout {
                        reason: format!(
                            "malformed @func PROVIDE in {}: `{raw_line}`",
                            path.display()
                        ),
                    });
                };
                let name = name_raw.trim();
                validate_c_ident("symbol_scripts(@func)", name)?;
                let addr_str = addr_raw.trim();
                let addr = if let Some(hex) = addr_str
                    .strip_prefix("0x")
                    .or_else(|| addr_str.strip_prefix("0X"))
                {
                    u32::from_str_radix(hex, 16)
                } else {
                    addr_str.parse::<u32>()
                }
                .map_err(|_| CaveBuildError::InvalidLayout {
                    reason: format!(
                        "invalid @func address `{addr_str}` for `{name}` in {}",
                        path.display()
                    ),
                })?;
                out.insert(name.to_owned(), addr);
            }
        }
        Ok(out)
    }

    pub(crate) fn parse_cave_nm_symbols(stdout: &str) -> BTreeMap<String, u32> {
        let mut map = BTreeMap::new();
        for line in stdout.lines() {
            let mut parts = line.split_whitespace();
            let (Some(addr_hex), Some(kind), Some(name)) =
                (parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            if matches!(kind, "A" | "a") || name.starts_with('$') || name == "__gr_cave_start" {
                continue;
            }
            if let Ok(addr) = u32::from_str_radix(addr_hex, 16) {
                map.insert(name.to_owned(), addr);
            }
        }
        map
    }

    pub(crate) fn hex_sha256(bytes: &[u8]) -> String {
        let digest = Sha256::digest(bytes);
        let mut out = String::with_capacity(64);
        for b in digest {
            let _ = write!(out, "{b:02x}");
        }
        out
    }

    /// Root directory of `fw/hooks/` containing `cpp/` and `ld/`.
    pub fn hooks_root_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    }

    /// Specification for compiling an inline freestanding C++17 code-cave snippet.
    #[derive(Debug, Clone)]
    pub struct InlineCaveSpec<'a> {
        pub cpp_source: &'a str,
        pub entry_symbol: &'a str,
        pub cave_va: u32,
        pub max_size: u32,
        pub isa: CaveIsa,
        pub extra_symbols: BTreeMap<String, u32>,
    }

    /// Compiles an inline freestanding C++17 snippet into a flat cave binary (used
    /// by hermetic synthetic ARM32/Thumb-2/NEON tests and rapid A/B experiments).
    pub fn compile_inline_cpp_cave(
        toolchain: &CaveToolchain,
        inline: &InlineCaveSpec<'_>,
    ) -> Result<CompiledCave, CaveBuildError> {
        let dir = tempfile::tempdir().map_err(|source| CaveBuildError::Io {
            program: "tempdir".into(),
            source,
        })?;
        let src = dir.path().join("inline_cave.cpp");
        fs::write(&src, inline.cpp_source).map_err(|source| CaveBuildError::Io {
            program: "write inline_cave.cpp".into(),
            source,
        })?;
        CompiledCave::build(
            toolchain,
            &CaveBuildSpec {
                sources: vec![src],
                include_dirs: vec![hooks_root_dir().join("cpp")],
                symbol_scripts: Vec::new(),
                extra_symbols: inline.extra_symbols.clone(),
                defines: Vec::new(),
                entry_symbol: inline.entry_symbol.into(),
                cave_va: inline.cave_va,
                max_size: inline.max_size,
                isa: inline.isa,
            },
        )
    }

    /// Self-trained clean-room INT8 `8 -> 16 -> 1` ReLU `PhaseConf-MLP` weight
    /// artifact (`fw/hooks/weights/phase_conf_mlp_v1.json`, 145 signed INT8 bytes).
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    pub struct PhaseConfMlpWeights {
        pub schema_version: String,
        pub model_name: String,
        pub license: String,
        pub provenance: String,
        pub split_lock_sha256: String,
        pub train_scenes: usize,
        pub val_scenes: usize,
        pub holdout_scenes_used: usize,
        pub seed: u64,
        pub weights_sha256: String,
        pub w1: [[i8; 8]; 16],
        pub w2: [i8; 16],
        pub b2: i8,
        pub operating_gr3: PhaseConfOperatingConfig,
        pub operating_gr3x: PhaseConfOperatingConfig,
        pub operating_gr4: PhaseConfOperatingConfig,
    }

    /// Errors produced when loading or verifying [`PhaseConfMlpWeights`].
    #[derive(Debug, Error)]
    pub enum WeightsError {
        #[error("failed to read weights file `{path}`: {source}")]
        Io {
            path: String,
            #[source]
            source: std::io::Error,
        },
        #[error("failed to parse weights JSON `{path}`: {source}")]
        Json {
            path: String,
            #[source]
            source: serde_json::Error,
        },
        #[error("invalid PhaseConf-MLP weights `{path}`: {reason}")]
        Invalid { path: String, reason: String },
    }

    impl PhaseConfMlpWeights {
        /// Total raw signed INT8 parameter count (`16 * 8 + 16 + 1 = 145` bytes).
        pub const PARAM_BYTES: usize = 16 * 8 + 16 + 1;

        /// Canonical path to the self-trained INT8 weights JSON artifact.
        pub fn default_json_path() -> PathBuf {
            hooks_root_dir()
                .join("weights")
                .join("phase_conf_mlp_v1.json")
        }

        /// Canonical path to the generated freestanding C++17 weight header.
        pub fn default_header_path() -> PathBuf {
            hooks_root_dir()
                .join("cpp")
                .join("phase_conf_mlp_weights.hpp")
        }

        /// Loads and verifies the canonical self-trained weights artifact, asserting
        /// its pinned SHA-256 and zero `locked_holdout` usage.
        pub fn load_verified_default() -> Result<Self, WeightsError> {
            Self::load_verified(&Self::default_json_path())
        }

        /// Loads and verifies a weights JSON artifact from `path`.
        pub fn load_verified(path: &Path) -> Result<Self, WeightsError> {
            let display = path.display().to_string();
            let text = fs::read_to_string(path).map_err(|source| WeightsError::Io {
                path: display.clone(),
                source,
            })?;
            let w: Self = serde_json::from_str(&text).map_err(|source| WeightsError::Json {
                path: display.clone(),
                source,
            })?;
            if w.schema_version != "1.0.0" {
                return Err(WeightsError::Invalid {
                    path: display,
                    reason: format!(
                        "unsupported schema_version {:?} (expected \"1.0.0\")",
                        w.schema_version
                    ),
                });
            }
            if w.holdout_scenes_used != 0 {
                return Err(WeightsError::Invalid {
                    path: display,
                    reason: format!(
                        "holdout_scenes_used must be 0, got {}",
                        w.holdout_scenes_used
                    ),
                });
            }
            let actual = w.compute_weights_sha256();
            if actual != w.weights_sha256 {
                return Err(WeightsError::Invalid {
                    path: display,
                    reason: format!(
                        "weights_sha256 mismatch: expected {}, got {actual}",
                        w.weights_sha256
                    ),
                });
            }
            Ok(w)
        }

        /// Serializes the 145 signed INT8 weights (`w1[16][8] || w2[16] || b2`).
        pub fn raw_param_bytes(&self) -> [u8; Self::PARAM_BYTES] {
            let mut out = [0u8; Self::PARAM_BYTES];
            let mut k = 0;
            for row in &self.w1 {
                for &v in row {
                    out[k] = v as u8;
                    k += 1;
                }
            }
            for &v in &self.w2 {
                out[k] = v as u8;
                k += 1;
            }
            out[k] = self.b2 as u8;
            out
        }

        /// Computes lowercase hex SHA-256 over [`Self::raw_param_bytes`].
        pub fn compute_weights_sha256(&self) -> String {
            let digest = Sha256::digest(self.raw_param_bytes());
            let mut s = String::with_capacity(64);
            for b in digest {
                let _ = write!(s, "{b:02x}");
            }
            s
        }

        /// Bit-exact host mirror of `run_phase_conf_mlp_neon` in `cpp/zaf_conf_neon_mlp.cpp`,
        /// returning `(mlp_logit_q7, confidence_q8)`.
        pub fn eval_q7(&self, feat: [i8; 8]) -> (i16, u8) {
            let mut hidden = [0i8; 16];
            for (u, row) in self.w1.iter().enumerate() {
                let acc: i32 = feat
                    .iter()
                    .zip(row.iter())
                    .map(|(&x, &w)| i32::from(x) * i32::from(w))
                    .sum();
                hidden[u] = (acc >> 6).clamp(0, 127) as i8;
            }
            let out_acc: i32 = hidden
                .iter()
                .zip(self.w2.iter())
                .map(|(&h, &w)| i32::from(h) * i32::from(w))
                .sum();
            let logit = ((out_acc >> 6) + i32::from(self.b2)).clamp(-32_768, 32_767) as i16;
            let conf_q8 = (128 + i32::from(logit)).clamp(0, 255) as u8;
            (logit, conf_q8)
        }

        /// Renders the exact freestanding C++17 `phase_conf_mlp_weights.hpp` text.
        pub fn render_cpp_header(&self) -> String {
            let mut s = String::new();
            let _ = writeln!(
            s,
            "// Auto-generated by `scripts/train_phase_conf_mlp.py` from self-trained clean-room"
        );
            let _ = writeln!(
            s,
            "// INT8 8 -> 16 -> 1 ReLU PhaseConf-MLP weights (`fw/hooks/weights/phase_conf_mlp_v1.json`)."
        );
            let _ = writeln!(
                s,
                "// License: {}. Zero proprietary bytes or third-party data.",
                self.license
            );
            let _ = writeln!(s, "// Raw 145-byte INT8 SHA-256: {}", self.weights_sha256);
            let _ = writeln!(s, "#pragma once\n");
            let _ = writeln!(s, "#include <stdint.h>\n");
            let _ = writeln!(s, "namespace gr::hooks::weights {{\n");
            let _ = writeln!(s, "alignas(16) constexpr int8_t kPhaseConfW1[16][8] = {{");
            for row in &self.w1 {
                let cells: Vec<String> = row.iter().map(|v| format!("{v:4}")).collect();
                let _ = writeln!(s, "    {{{}}},", cells.join(", "));
            }
            let _ = writeln!(s, "}};\n");
            let _ = writeln!(s, "alignas(16) constexpr int8_t kPhaseConfW2[16] = {{");
            let lo: Vec<String> = self.w2[..8].iter().map(|v| format!("{v:4}")).collect();
            let hi: Vec<String> = self.w2[8..].iter().map(|v| format!("{v:4}")).collect();
            let _ = writeln!(s, "    {},", lo.join(", "));
            let _ = writeln!(s, "    {},", hi.join(", "));
            let _ = writeln!(s, "}};\n");
            let _ = writeln!(s, "constexpr int8_t kPhaseConfB2 = {};\n", self.b2);
            let _ = writeln!(s, "}}  // namespace gr::hooks::weights");
            s
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn compiles_all_three_production_caves_within_budget_and_deterministically() {
            let tc = CaveToolchain::discover().expect("discover LLVM armv7a toolchain");

            let lim1 = build_gr3_sw_focus_limiter_cave(&tc).expect("build gr3 sw_focus_limiter");
            let lim2 = build_gr3_sw_focus_limiter_cave(&tc).expect("rebuild gr3 sw_focus_limiter");
            assert_eq!(lim1.cave_va, GR3_SW_FOCUS_LIMITER_CAVE_VA);
            assert_eq!(lim1.entry_va, GR3_SW_FOCUS_LIMITER_CAVE_VA);
            assert_eq!(lim1.sha256, lim2.sha256, "cave build must be deterministic");
            assert!(lim1.bytes.len() <= GR3_SW_FOCUS_LIMITER_CAVE_MAX as usize);

            let zaf3 = build_gr3_zaf_conf_neon_cave(&tc).expect("build gr3 zaf_conf_neon_mlp");
            assert_eq!(zaf3.cave_va, ZAF_CONF_NEON_CAVE_VA);
            assert_eq!(zaf3.entry_va, ZAF_CONF_NEON_CAVE_VA);
            assert!(zaf3.bytes.len() <= ZAF_CONF_NEON_CAVE_MAX as usize);

            let zaf4 = build_gr4_zaf_conf_neon_cave(&tc).expect("build gr4 zaf_conf_neon_mlp");
            assert_eq!(zaf4.cave_va, ZAF_CONF_NEON_CAVE_VA);
            assert_eq!(zaf4.entry_va, ZAF_CONF_NEON_CAVE_VA);
            assert!(zaf4.bytes.len() <= ZAF_CONF_NEON_CAVE_MAX as usize);
        }

        #[test]
        fn rejects_writable_globals_in_read_exec_code_cave() {
            let tc = CaveToolchain::discover().expect("discover LLVM armv7a toolchain");
            let bad = r#"
            #include <stdint.h>
            static uint32_t s_forbidden_bss_counter;
            extern "C" __attribute__((section(".text.entry"), used))
            uint32_t bad_entry(uint32_t x) {
                s_forbidden_bss_counter += x;
                return s_forbidden_bss_counter;
            }
        "#;
            let err = compile_inline_cpp_cave(
                &tc,
                &InlineCaveSpec {
                    cpp_source: bad,
                    entry_symbol: "bad_entry",
                    cave_va: 0x5300_2200,
                    max_size: 0x400,
                    isa: CaveIsa::Arm,
                    extra_symbols: BTreeMap::new(),
                },
            )
            .expect_err("writable .bss inside RX cave must fail closed");
            assert!(
                matches!(
                    err,
                    CaveBuildError::ToolFailed {
                        stage: "ld.lld",
                        ..
                    }
                ),
                "unexpected error: {err}"
            );
        }

        #[test]
        fn rejects_alignas_vma_skew_orphans_fini_tls_untyped_thumb_bl_and_bad_idents() {
            let tc = CaveToolchain::discover().expect("discover LLVM armv7a toolchain");

            // 1. Misaligned cave_va (8B, not 16B) for `alignas(16)` `.rodata` in
            // `zaf_conf_neon_mlp.cpp` must fail closed instead of silently shifting VMA.
            let mut misaligned = CaveBuildSpec {
                sources: vec![hooks_root_dir().join("cpp/zaf_conf_neon_mlp.cpp")],
                include_dirs: vec![hooks_root_dir().join("cpp")],
                symbol_scripts: vec![gr3_v221_syms_path()],
                entry_symbol: "gr_cave_zaf_conf_neon".into(),
                cave_va: 0x5300_2208,
                max_size: ZAF_CONF_NEON_CAVE_MAX,
                isa: CaveIsa::Arm,
                defines: Vec::new(),
                extra_symbols: BTreeMap::new(),
            };
            let skew_err = CompiledCave::build(&tc, &misaligned)
                .expect_err("alignas(16) cave at 0x53002208 must fail closed");
            match skew_err {
                CaveBuildError::ToolFailed {
                    stage: "ld.lld",
                    stderr,
                    ..
                } => assert!(
                    stderr.contains("cave output section shifted above cave_va"),
                    "expected VMA-shift assertion, got: {stderr}"
                ),
                other => panic!("unexpected error: {other}"),
            }
            misaligned.cave_va = 0x5300_2210;
            let aligned =
                CompiledCave::build(&tc, &misaligned).expect("16B-aligned cave_va must succeed");
            assert_eq!(aligned.cave_va, 0x5300_2210);
            assert_eq!(aligned.entry_va, 0x5300_2210);

            // 2. Orphan sections, `.fini_array` destructors, and `.tdata`/`.tbss` fail closed.
            for (label, snippet) in [
                (
                    "orphan",
                    r#"
                #include <stdint.h>
                __attribute__((section(".mystery_orphan"), used))
                extern const volatile uint32_t kOrphan = 0x12345678u;
                extern "C" __attribute__((section(".text.entry"), used))
                uint32_t entry() { return kOrphan; }
                "#,
                ),
                (
                    "fini_array",
                    r#"
                #include <stdint.h>
                static void on_fini() {}
                __attribute__((section(".fini_array"), used))
                void (*const kFini)(void) = &on_fini;
                extern "C" __attribute__((section(".text.entry"), used))
                uint32_t entry() { return 1u; }
                "#,
                ),
                (
                    "tdata",
                    r#"
                #include <stdint.h>
                __attribute__((section(".tdata"), used))
                static volatile uint32_t s_tls_init = 9u;
                extern "C" __attribute__((section(".text.entry"), used))
                uint32_t entry() { return s_tls_init; }
                "#,
                ),
                (
                    "tbss",
                    r#"
                #include <stdint.h>
                __attribute__((section(".tbss"), used))
                static volatile uint32_t s_tls_zero;
                extern "C" __attribute__((section(".text.entry"), used))
                uint32_t entry() { return s_tls_zero; }
                "#,
                ),
            ] {
                let err = compile_inline_cpp_cave(
                    &tc,
                    &InlineCaveSpec {
                        cpp_source: snippet,
                        entry_symbol: "entry",
                        cave_va: 0x5300_2200,
                        max_size: 0x400,
                        isa: CaveIsa::Arm,
                        extra_symbols: BTreeMap::new(),
                    },
                )
                .expect_err("forbidden/orphan section must fail closed");
                assert!(
                    matches!(
                        err,
                        CaveBuildError::ToolFailed {
                            stage: "ld.lld",
                            ..
                        }
                    ),
                    "{label}: unexpected error {err}"
                );
            }

            // 3. `CaveIsa::Thumb2` against `gr3_v221_syms.ld` succeeds under `--fatal-warnings`
            // and emits a true interworking `BLX (T2)` to ARM `0x533f136c` (never `BL (T1)`).
            let thumb_lim = CompiledCave::build(
                &tc,
                &CaveBuildSpec {
                    sources: vec![hooks_root_dir().join("cpp/sw_focus_limiter.cpp")],
                    include_dirs: vec![hooks_root_dir().join("cpp")],
                    symbol_scripts: vec![gr3_v221_syms_path()],
                    entry_symbol: "gr_cave_sw_focus_limiter".into(),
                    cave_va: GR3_SW_FOCUS_LIMITER_CAVE_VA,
                    max_size: GR3_SW_FOCUS_LIMITER_CAVE_MAX,
                    isa: CaveIsa::Thumb2,
                    defines: Vec::new(),
                    extra_symbols: BTreeMap::new(),
                },
            )
            .expect("Thumb-2 sw_focus_limiter against gr3_v221_syms.ld must interwork cleanly");
            assert_eq!(thumb_lim.entry_va, GR3_SW_FOCUS_LIMITER_CAVE_VA | 1);
            let found_blx_to_stock =
                (0..thumb_lim.bytes.len().saturating_sub(3))
                    .step_by(2)
                    .any(|off| {
                        let hw1 =
                            u16::from_le_bytes([thumb_lim.bytes[off], thumb_lim.bytes[off + 1]]);
                        let hw2 = u16::from_le_bytes([
                            thumb_lim.bytes[off + 2],
                            thumb_lim.bytes[off + 3],
                        ]);
                        // Thumb-2 `BLX (T2)`: hw1 = 11110 S imm10H, hw2 = 11 J1 0 J2 imm10L 0.
                        if (hw1 & 0xf800) != 0xf000 || (hw2 & 0xd001) != 0xc000 {
                            return false;
                        }
                        let s = u32::from((hw1 >> 10) & 1);
                        let imm10h = u32::from(hw1 & 0x03ff);
                        let j1 = u32::from((hw2 >> 13) & 1);
                        let j2 = u32::from((hw2 >> 11) & 1);
                        let imm10l = u32::from((hw2 >> 1) & 0x03ff);
                        let i1 = (!(j1 ^ s)) & 1;
                        let i2 = (!(j2 ^ s)) & 1;
                        let raw25 =
                            (s << 24) | (i1 << 23) | (i2 << 22) | (imm10h << 12) | (imm10l << 2);
                        let signed = ((raw25 << 7) as i32) >> 7;
                        let pc_aligned = ((thumb_lim.cave_va + off as u32) + 4) & !3;
                        (i64::from(pc_aligned) + i64::from(signed)) == 0x533f_136c
                    });
            assert!(
                found_blx_to_stock,
                "Thumb-2 sw_focus_limiter must emit interworking BLX (T2) to 0x533f136c"
            );

            // Conversely, an untyped `STT_NOTYPE` `PROVIDE(...)` called from Thumb-2
            // must fail closed under `ld.lld --fatal-warnings`.
            let tmp = tempfile::tempdir().unwrap();
            let untyped_ld = tmp.path().join("untyped.ld");
            let caller_cpp = tmp.path().join("caller.cpp");
            fs::write(&untyped_ld, "PROVIDE(untyped_arm_target = 0x533f136c);\n").unwrap();
            fs::write(
                &caller_cpp,
                r#"
            #include <stdint.h>
            extern "C" uint32_t untyped_arm_target(uint32_t);
            extern "C" __attribute__((section(".text.entry"), used))
            uint32_t entry(uint32_t x) { return untyped_arm_target(x) + 1u; }
            "#,
            )
            .unwrap();
            let untyped_err = CompiledCave::build(
                &tc,
                &CaveBuildSpec {
                    sources: vec![caller_cpp.clone()],
                    include_dirs: Vec::new(),
                    symbol_scripts: vec![untyped_ld],
                    entry_symbol: "entry".into(),
                    cave_va: 0x5300_2200,
                    max_size: 0x400,
                    isa: CaveIsa::Thumb2,
                    defines: Vec::new(),
                    extra_symbols: BTreeMap::new(),
                },
            )
            .expect_err("Thumb-2 BL to STT_NOTYPE PROVIDE must fail --fatal-warnings");
            assert!(matches!(
                untyped_err,
                CaveBuildError::ToolFailed {
                    stage: "ld.lld",
                    ..
                }
            ));

            // 4. Reject non-identifier symbol/define names before script/asm interpolation.
            for bad_name in ["", "9lead", "bad; ASSERT(0, \"x\")", "foo\n.word 0", "a-b"] {
                let err = CompiledCave::build(
                    &tc,
                    &CaveBuildSpec {
                        sources: vec![caller_cpp.clone()],
                        include_dirs: Vec::new(),
                        symbol_scripts: Vec::new(),
                        entry_symbol: bad_name.into(),
                        cave_va: 0x5300_2200,
                        max_size: 0x400,
                        isa: CaveIsa::Arm,
                        defines: Vec::new(),
                        extra_symbols: BTreeMap::new(),
                    },
                )
                .expect_err("invalid entry_symbol must fail closed");
                assert!(matches!(
                    err,
                    CaveBuildError::InvalidSymbolName {
                        role: "entry_symbol",
                        ..
                    }
                ));

                let mut bad_extra = BTreeMap::new();
                bad_extra.insert(bad_name.to_owned(), 0x5300_0100);
                let err = CompiledCave::build(
                    &tc,
                    &CaveBuildSpec {
                        sources: vec![caller_cpp.clone()],
                        include_dirs: Vec::new(),
                        symbol_scripts: Vec::new(),
                        entry_symbol: "entry".into(),
                        cave_va: 0x5300_2200,
                        max_size: 0x400,
                        isa: CaveIsa::Arm,
                        defines: Vec::new(),
                        extra_symbols: bad_extra,
                    },
                )
                .expect_err("invalid extra_symbols key must fail closed");
                assert!(matches!(
                    err,
                    CaveBuildError::InvalidSymbolName {
                        role: "extra_symbols",
                        ..
                    }
                ));
            }
        }

        #[test]
        fn no_std_hook_contract_mailbox_and_target_registry_preserve_ricoh_gr4_reexports() {
            // IEEE 802.3 CRC-32 standard check vector ("123456789" -> 0xCBF43926).
            assert_eq!(ieee_crc32(b"123456789"), 0xcbf4_3926);

            // Seqlock consistency invariants.
            assert!(!seqlock_write_in_progress(0));
            assert!(seqlock_write_in_progress(1));
            assert!(seqlock_read_consistent(4, 4));
            assert!(!seqlock_read_consistent(5, 5));
            assert!(!seqlock_read_consistent(4, 6));

            // Telemetry ring header fixed-size 16 B LE roundtrip & tamper rejection.
            let mb = targets::ricoh_gr4::RICOH_GR4_MAILBOX_SPEC;
            let hdr = TelemetryRingHeader {
                magic: mb.trace_ring_magic,
                version: mb.trace_format_version,
                flags: 0,
                record_bytes: mb.trace_record_bytes as u16,
                capacity: 64,
                write_seq: 7,
            };
            let raw = hdr.to_le_bytes();
            assert_eq!(
                TelemetryRingHeader::decode_checked(
                    raw,
                    mb.trace_ring_magic,
                    mb.trace_format_version,
                    mb.trace_record_bytes as u16
                ),
                Some(hdr)
            );
            assert_eq!(
                TelemetryRingHeader::decode_checked(
                    raw,
                    mb.trace_ring_magic ^ 1,
                    mb.trace_format_version,
                    mb.trace_record_bytes as u16
                ),
                None
            );

            // Actuator fence clamping & cold derate on `targets::ricoh_gr4`.
            let fence = targets::ricoh_gr4::RICOH_GR4_ACTUATOR_FENCE;
            assert_eq!(fence.clamp_steps(-999), gr4_v121::GR4_SOFT_MIN_PULSE);
            assert_eq!(fence.clamp_steps(999), gr4_v121::GR4_SOFT_MAX_PULSE);
            assert_eq!(fence.clamp_steps(120), 120);
            assert_eq!(fence.clamp_rate_sps(4000, 240), gr4_v121::GR4_MAX_WARM_PPS);
            assert_eq!(fence.clamp_rate_sps(4000, 50), gr4_v121::GR4_MAX_COLD_PPS);
            assert_eq!(fence.clamp_rate_sps(1, 240), gr4_v121::GR4_MIN_DRIVE_PPS);
            assert!(fence.pre_trigger_duty_within_cap(200, 50));
            assert!(!fence.pre_trigger_duty_within_cap(200, 51));

            // Canonical + legacy target lookup and `gr4_v121` == `targets::ricoh_gr4` parity.
            let gr4 = hook_contract_for_target("ricoh-gr-iv").expect("ricoh-gr-iv");
            assert_eq!(hook_contract_for_target("gr4"), Some(gr4));
            assert_eq!(hook_contract_for_target("KB636"), Some(gr4));
            assert_eq!(gr4.controller_exports, &FRONTIER_CONTROLLER_ABI_EXPORTS);
            assert!(gr4.cave_regions[0].contains_addr(gr4_v121::GR4_CAVE_B_VA));
            assert!(!gr4.cave_regions[0].contains_addr(gr4_v121::GR4_CAVE_A_VA));
            assert_eq!(
                hook_contract_for_target("gr3").map(|c| c.target_slug),
                Some("ricoh-gr-iii")
            );
            assert_eq!(
                hook_contract_for_target("ricoh-gr-iiix").map(|c| c.firmware_version),
                Some("1.71")
            );
            // Non-hooked read-only & tether-only targets return None (fail-closed).
            assert!(hook_contract_for_target("panasonic-gm1").is_none());
            assert!(hook_contract_for_target("panasonic-h-fs12032").is_none());
            assert!(hook_contract_for_target("fujifilm-x100vi").is_none());
        }
    }
}

#[cfg(feature = "std")]
pub use host::{
    compile_inline_cpp_cave, hooks_root_dir, CaveBuildError, CaveBuildSpec, CaveToolchain,
    CompiledCave, InlineCaveSpec, PhaseConfMlpWeights, WeightsError,
};
#[cfg(feature = "std")]
pub(crate) use host::{
    discover_rust_lld, find_tool, hex_sha256, parse_cave_nm_symbols, run_checked,
};
