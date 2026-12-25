//! Freestanding ARMv7-A Cortex-A7 + VFPv4/NEON C++17 code-cave compiler,
//! linker-script generator, and fixed-layout ABI types for Ricoh GR `A7RTOS`.
//!
//! This crate intentionally has **zero** dependency on Unicorn or any GPLv2
//! library so it lives cleanly under `fw/hooks/` and produces deterministic,
//! position-pinned flat binary payloads linked against clean-room symbol files
//! (`ld/gr3_v221_syms.ld`, `ld/gr4_v121_syms.ld`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

pub mod gr4_v121;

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
/// Verified stock `BL 0x5360b584` site in GR IV `v1.21` `ZafContrast::EvaluateContrastGate`.
pub const GR4_ZAF_CONF_HOOK_VA: u32 = 0x5363_4290;
/// Expected SHA-256 of the 4 stock bytes at [`GR4_ZAF_CONF_HOOK_VA`].
pub const GR4_ZAF_CONF_HOOK_SHA256: &str =
    "55c6486b989ce9a055735ce0188ef5cad4f8f5fed1415ab7543ec84b0519e9be";

/// Runtime RAM control/telemetry addresses matched to `ld/gr3_v221_syms.ld` & `ld/gr4_v121_syms.ld`.
pub const SW_FOCUS_LIMITER_CFG_VA: u32 = 0x5f13_f000;
pub const SW_FOCUS_LIMITER_TEL_VA: u32 = 0x5f13_f020;
pub const ZAF_CONF_CFG_VA: u32 = 0x5f13_f040;
pub const ZAF_CONF_TEL_VA: u32 = 0x5f13_f060;

/// Instruction-set state for compiled freestanding code caves and branch sites.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaveIsa {
    Arm,
    Thumb2,
}

/// Compiler ABI/FPU/optimization profile for freestanding C++17 `A7RTOS` caves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaveProfile {
    /// Existing Cortex-A7 hard-float VFPv4/NEON `-O2` profile (e.g. `PhaseConf-MLP`).
    HardFloatNeonO2,
    /// Strict soft-float, zero-VFP/NEON (`-mfpu=none -mfloat-abi=soft`) `-Oz`
    /// profile for GR IV `v1.21` `AP=6` RO hook trampolines & telemetry.
    SoftFloatNoFpuOz,
}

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
    #[error("compiled cave `{entry}` is empty or exceeds max_size ({size} > {max_size} bytes)")]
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

fn find_tool(tool: &'static str, env_key: &str, names: &[&str]) -> Result<PathBuf, CaveBuildError> {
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

fn discover_rust_lld() -> Option<PathBuf> {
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
    pub fn build(toolchain: &CaveToolchain, spec: &CaveBuildSpec) -> Result<Self, CaveBuildError> {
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

fn run_checked(cmd: &mut Command, stage: &'static str) -> Result<String, CaveBuildError> {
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

fn parse_cave_nm_symbols(stdout: &str) -> BTreeMap<String, u32> {
    let mut map = BTreeMap::new();
    for line in stdout.lines() {
        let mut parts = line.split_whitespace();
        let (Some(addr_hex), Some(kind), Some(name)) = (parts.next(), parts.next(), parts.next())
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

fn hex_sha256(bytes: &[u8]) -> String {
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

/// Path to `ld/gr3_v221_syms.ld`.
pub fn gr3_v221_syms_path() -> PathBuf {
    hooks_root_dir().join("ld/gr3_v221_syms.ld")
}

/// Path to `ld/gr4_v121_syms.ld`.
pub fn gr4_v121_syms_path() -> PathBuf {
    hooks_root_dir().join("ld/gr4_v121_syms.ld")
}

/// Compiles `cpp/sw_focus_limiter.cpp` for GR III `v2.21` / GR IIIx `v1.71`
/// against `ld/gr3_v221_syms.ld` into [`GR3_SW_FOCUS_LIMITER_CAVE_VA`].
pub fn build_gr3_sw_focus_limiter_cave(
    toolchain: &CaveToolchain,
) -> Result<CompiledCave, CaveBuildError> {
    let root = hooks_root_dir();
    CompiledCave::build(
        toolchain,
        &CaveBuildSpec {
            sources: vec![root.join("cpp/sw_focus_limiter.cpp")],
            include_dirs: vec![root.join("cpp")],
            symbol_scripts: vec![gr3_v221_syms_path()],
            extra_symbols: BTreeMap::new(),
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
pub fn build_gr3_zaf_conf_neon_cave(
    toolchain: &CaveToolchain,
) -> Result<CompiledCave, CaveBuildError> {
    let root = hooks_root_dir();
    CompiledCave::build(
        toolchain,
        &CaveBuildSpec {
            sources: vec![root.join("cpp/zaf_conf_neon_mlp.cpp")],
            include_dirs: vec![root.join("cpp")],
            symbol_scripts: vec![gr3_v221_syms_path()],
            extra_symbols: BTreeMap::new(),
            defines: vec![("GR_TARGET_GR3".into(), "1".into())],
            entry_symbol: "gr_cave_zaf_conf_neon".into(),
            cave_va: ZAF_CONF_NEON_CAVE_VA,
            max_size: ZAF_CONF_NEON_CAVE_MAX,
            isa: CaveIsa::Arm,
        },
    )
}

/// Compiles `cpp/zaf_conf_neon_mlp.cpp` (ARMv7 NEON INT8 `8 -> 16 -> 1` MLP)
/// for GR IV `v1.21` against `ld/gr4_v121_syms.ld`.
pub fn build_gr4_zaf_conf_neon_cave(
    toolchain: &CaveToolchain,
) -> Result<CompiledCave, CaveBuildError> {
    let root = hooks_root_dir();
    CompiledCave::build(
        toolchain,
        &CaveBuildSpec {
            sources: vec![root.join("cpp/zaf_conf_neon_mlp.cpp")],
            include_dirs: vec![root.join("cpp")],
            symbol_scripts: vec![gr4_v121_syms_path()],
            extra_symbols: BTreeMap::new(),
            defines: vec![("GR_TARGET_GR4".into(), "1".into())],
            entry_symbol: "gr_cave_zaf_conf_neon".into(),
            cave_va: ZAF_CONF_NEON_CAVE_VA,
            max_size: ZAF_CONF_NEON_CAVE_MAX,
            isa: CaveIsa::Arm,
        },
    )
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

/// Focus-limiter mode matching `gr::hooks::FocusLimitMode` in `cpp/gr_cave_abi.hpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum FocusLimitMode {
    Off = 0,
    MacroWindow = 1,
    NearPriority = 2,
    FarInfinity = 3,
}

/// Host mirror of `gr::hooks::SwFocusLimiterConfig` (`24` bytes, LE).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwFocusLimiterConfig {
    pub enabled: bool,
    pub override_mode: FocusLimitMode,
    pub last_move_dir: i8,
    pub backlash_pulses: u8,
    pub min_pulse: i32,
    pub max_pulse: i32,
    pub hw_min_pulse: i32,
    pub hw_max_pulse: i32,
    pub candidate_pulse: i32,
}

impl SwFocusLimiterConfig {
    pub const BYTE_LEN: usize = 24;

    pub fn disabled() -> Self {
        Self {
            enabled: false,
            override_mode: FocusLimitMode::Off,
            last_move_dir: 0,
            backlash_pulses: 0,
            min_pulse: 0,
            max_pulse: 0,
            hw_min_pulse: 0,
            hw_max_pulse: 0,
            candidate_pulse: 0,
        }
    }

    pub fn to_le_bytes(self) -> [u8; Self::BYTE_LEN] {
        let mut b = [0u8; Self::BYTE_LEN];
        b[0] = u8::from(self.enabled);
        b[1] = self.override_mode as u8;
        b[2] = self.last_move_dir as u8;
        b[3] = self.backlash_pulses;
        b[4..8].copy_from_slice(&self.min_pulse.to_le_bytes());
        b[8..12].copy_from_slice(&self.max_pulse.to_le_bytes());
        b[12..16].copy_from_slice(&self.hw_min_pulse.to_le_bytes());
        b[16..20].copy_from_slice(&self.hw_max_pulse.to_le_bytes());
        b[20..24].copy_from_slice(&self.candidate_pulse.to_le_bytes());
        b
    }
}

/// Host mirror of `gr::hooks::SwFocusLimiterTelemetry` (`24` bytes, LE).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwFocusLimiterTelemetry {
    pub invocations: u32,
    pub stock_mode: u32,
    pub effective_mode: u32,
    pub clamped_pulse: i32,
    pub compensated_pulse: i32,
    pub clamp_applied: bool,
    pub backlash_applied: bool,
}

impl SwFocusLimiterTelemetry {
    pub const BYTE_LEN: usize = 24;

    pub fn from_le_bytes(b: [u8; Self::BYTE_LEN]) -> Self {
        Self {
            invocations: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            stock_mode: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            effective_mode: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            clamped_pulse: i32::from_le_bytes([b[12], b[13], b[14], b[15]]),
            compensated_pulse: i32::from_le_bytes([b[16], b[17], b[18], b[19]]),
            clamp_applied: b[20] != 0,
            backlash_applied: b[21] != 0,
        }
    }
}

/// Host mirror of `gr::hooks::ZafConfConfig` (`16` bytes, LE).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZafConfConfig {
    pub enabled: bool,
    pub min_confidence_q8: u8,
    pub second_best_ratio_q7: u8,
    pub max_flip_pct_q7: u8,
    pub noise_floor_per_px: u16,
    pub left_contrast_hint: u32,
    pub soft_attenuate: bool,
}

impl ZafConfConfig {
    pub const BYTE_LEN: usize = 16;

    pub fn disabled() -> Self {
        Self {
            enabled: false,
            min_confidence_q8: 0,
            second_best_ratio_q7: 0,
            max_flip_pct_q7: 0,
            noise_floor_per_px: 0,
            left_contrast_hint: 0,
            soft_attenuate: false,
        }
    }

    pub fn default_active(noise_floor_per_px: u16) -> Self {
        Self {
            enabled: true,
            min_confidence_q8: 128,
            second_best_ratio_q7: 32,
            max_flip_pct_q7: 32,
            noise_floor_per_px,
            left_contrast_hint: 0,
            soft_attenuate: false,
        }
    }

    pub fn to_le_bytes(self) -> [u8; Self::BYTE_LEN] {
        let mut b = [0u8; Self::BYTE_LEN];
        b[0] = u8::from(self.enabled);
        b[1] = self.min_confidence_q8;
        b[2] = self.second_best_ratio_q7;
        b[3] = self.max_flip_pct_q7;
        b[4..6].copy_from_slice(&self.noise_floor_per_px.to_le_bytes());
        b[8..12].copy_from_slice(&self.left_contrast_hint.to_le_bytes());
        b[12..16].copy_from_slice(&u32::from(self.soft_attenuate).to_le_bytes());
        b
    }
}

/// Host mirror of `gr::hooks::ZafConfTelemetry` (`24` bytes, LE).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZafConfTelemetry {
    pub invocations: u32,
    pub raw_contrast: u32,
    pub effective_contrast: u32,
    pub max_adj_diff: u16,
    pub sign_flips: u16,
    pub confidence_q8: u8,
    pub gate_passed: bool,
    pub noise_rejected: bool,
    pub alias_rejected: bool,
    pub mlp_logit_q7: i16,
}

impl ZafConfTelemetry {
    pub const BYTE_LEN: usize = 24;

    pub fn from_le_bytes(b: [u8; Self::BYTE_LEN]) -> Self {
        Self {
            invocations: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            raw_contrast: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            effective_contrast: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            max_adj_diff: u16::from_le_bytes([b[12], b[13]]),
            sign_flips: u16::from_le_bytes([b[14], b[15]]),
            confidence_q8: b[16],
            gate_passed: b[17] != 0,
            noise_rejected: b[18] != 0,
            alias_rejected: b[19] != 0,
            mlp_logit_q7: i16::from_le_bytes([b[20], b[21]]),
        }
    }
}

/// Validation-selected operating gate parameters for the `PhaseConf-MLP` cave.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhaseConfOperatingConfig {
    pub min_confidence_q8: u8,
    pub soft_attenuate: bool,
    pub max_flip_pct_q7: u8,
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

/// Bit-exact Q0.7 feature vector extracted by `cpp/zaf_conf_neon_mlp.cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhaseConfFeatures {
    pub features_q7: [i8; 8],
    pub max_adj_diff: u16,
    pub sign_flips: u16,
    pub strong_edges: u16,
}

fn ratio_q7(num: u32, den: u32) -> u8 {
    if den == 0 {
        return if num > 0 { 127 } else { 0 };
    }
    if num >= den {
        return 127;
    }
    let mut q = 0u32;
    let mut rem = num;
    for b in (0..=6).rev() {
        let gap = den - rem;
        if rem >= gap {
            rem -= gap;
            q |= 1u32 << b;
        } else {
            rem <<= 1;
        }
    }
    q.min(127) as u8
}

/// Bit-exact host mirror of `analyze_waveform_neon` + feature extraction in
/// `cpp/zaf_conf_neon_mlp.cpp` (verified against Unicorn ARMv7 NEON telemetry).
pub fn extract_phase_conf_features_q7(
    raw_contrast: u32,
    samples: &[u16],
    pairs: u32,
    lag: u32,
    noise_floor_per_px: u16,
    second_best_ratio_q7: u8,
    left_contrast_hint: u32,
) -> PhaseConfFeatures {
    let mut max_adj_diff = 0u16;
    let mut sign_flips = 0u16;
    let mut strong_edges = 0u16;

    let valid = pairs > 0
        && lag > 0
        && lag <= 0x7fff_ffff
        && pairs <= (0x7fff_ffff - lag)
        && (pairs as usize + lag as usize) <= samples.len();

    if valid {
        let p = pairs as usize;
        let l = lag as usize;
        for i in 0..p {
            let d = samples[i].abs_diff(samples[i + l]);
            if d > max_adj_diff {
                max_adj_diff = d;
            }
        }
        let db = if noise_floor_per_px > 2 {
            noise_floor_per_px >> 1
        } else {
            2
        };
        let stripe_thr = if max_adj_diff > 16 {
            max_adj_diff >> 2
        } else {
            8
        };
        let mut strong_acc = 0u64;
        let mut flips_acc = 0u64;
        let mut k = 0usize;
        if p >= 9 {
            while p - k >= 9 {
                for lane in 0..8 {
                    let i = k + lane;
                    let d0 = samples[i + l].abs_diff(samples[i]);
                    let d1 = samples[i + 1 + l].abs_diff(samples[i + 1]);
                    if d0 > stripe_thr {
                        strong_acc += 1;
                    }
                    if d0 > db && d1 > db {
                        let pos_to_neg =
                            samples[i + l] > samples[i] && samples[i + 1 + l] < samples[i + 1];
                        let neg_to_pos =
                            samples[i + l] < samples[i] && samples[i + 1 + l] > samples[i + 1];
                        if pos_to_neg || neg_to_pos {
                            flips_acc += 1;
                        }
                    }
                }
                k += 8;
            }
        }
        let mut prev_sign = 0i32;
        if k > 0 {
            let diff = i32::from(samples[k - 1 + l]) - i32::from(samples[k - 1]);
            if diff > i32::from(db) {
                prev_sign = 1;
            } else if -diff > i32::from(db) {
                prev_sign = -1;
            }
        }
        for i in k..p {
            let diff = i32::from(samples[i + l]) - i32::from(samples[i]);
            let adiff = diff.unsigned_abs() as u16;
            if adiff > stripe_thr {
                strong_acc += 1;
            }
            if adiff > db {
                let s = if diff > 0 { 1 } else { -1 };
                if prev_sign != 0 && s != prev_sign {
                    flips_acc += 1;
                }
                prev_sign = s;
            }
        }
        strong_edges = strong_acc.min(u64::from(u16::MAX)) as u16;
        sign_flips = flips_acc.min(u64::from(u16::MAX)) as u16;
        if strong_edges >= 6 && sign_flips < strong_edges - 1 {
            sign_flips = strong_edges - 1;
        }
    }

    let span = pairs.saturating_add(1);
    let span_den = span.saturating_add(1);
    let total_noise = u32::from(noise_floor_per_px).saturating_mul(span);
    let snr_q7: i32 = if raw_contrast > total_noise {
        i32::from(ratio_q7(raw_contrast - total_noise, raw_contrast))
    } else {
        -i32::from(ratio_q7(
            total_noise - raw_contrast,
            total_noise.saturating_add(1),
        ))
    };
    let crest_q7 = ratio_q7(u32::from(max_adj_diff) * 4, raw_contrast.saturating_add(1));
    let peak_ref = u32::from(noise_floor_per_px) * 4 + 16;
    let peak_snr_q7 = if u32::from(max_adj_diff) > peak_ref {
        ratio_q7(u32::from(max_adj_diff), u32::from(max_adj_diff) + peak_ref)
    } else {
        0
    };
    let flip_q7 = ratio_q7(u32::from(sign_flips) * 2, span_den);
    let asym_q7 = if left_contrast_hint > 0 {
        let hi = left_contrast_hint.max(raw_contrast);
        let lo = left_contrast_hint.min(raw_contrast);
        ratio_q7(hi - lo, hi)
    } else {
        0
    };
    let stripe_q7 = if sign_flips >= 4 && strong_edges >= 6 {
        ratio_q7(u32::from(strong_edges) * 3, span_den)
    } else {
        0
    };
    let sat = |v: i32| v.clamp(-127, 127) as i8;
    PhaseConfFeatures {
        features_q7: [
            sat(snr_q7),
            sat(i32::from(crest_q7)),
            sat(i32::from(peak_snr_q7)),
            sat(i32::from(flip_q7)),
            sat(i32::from(second_best_ratio_q7 & 0x7f)),
            sat(i32::from(asym_q7)),
            sat(i32::from(stripe_q7)),
            64,
        ],
        max_adj_diff,
        sign_flips,
        strong_edges,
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
                    let hw1 = u16::from_le_bytes([thumb_lim.bytes[off], thumb_lim.bytes[off + 1]]);
                    let hw2 =
                        u16::from_le_bytes([thumb_lim.bytes[off + 2], thumb_lim.bytes[off + 3]]);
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
}
