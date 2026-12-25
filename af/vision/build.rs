//! Zero-dependency assembler driver for `afnn_neon_a7.S` (and the separate
//! raw-asm AAPCS-VFP verifier `afnn_aapcs_check.S`) on 32-bit ARM targets with
//! `feature = "neon"`. No-op on `x86_64`, `wasm32`, and non-`neon` builds.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn find_tool(env_keys: &[&str], candidates: &[&str]) -> String {
    for key in env_keys {
        if let Ok(val) = env::var(key) {
            if !val.trim().is_empty() {
                return val;
            }
        }
    }
    for cand in candidates {
        if let Ok(status) = Command::new(cand)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
        {
            if status.success() {
                return (*cand).to_string();
            }
        }
    }
    panic!(
        "gr-af-vision: could not find required tool (checked env {env_keys:?} and {candidates:?})"
    );
}

fn assemble(clang: &str, target: &str, src: &Path, obj: &Path) {
    let status = Command::new(clang)
        .arg(format!("--target={target}"))
        .args([
            "-mcpu=cortex-a7",
            "-mfpu=neon-vfpv4",
            "-mfloat-abi=hard",
            "-marm",
            "-Wall",
            "-Werror",
            "-c",
        ])
        .arg(src)
        .arg("-o")
        .arg(obj)
        .status()
        .unwrap_or_else(|e| panic!("gr-af-vision: failed to spawn {clang}: {e}"));
    if !status.success() {
        panic!(
            "gr-af-vision: {clang} failed assembling {} for {target} ({status})",
            src.display()
        );
    }
}

fn main() {
    println!("cargo:rerun-if-changed=asm/afnn_neon_a7.S");
    println!("cargo:rerun-if-changed=asm/afnn_aapcs_check.S");
    println!("cargo:rerun-if-env-changed=GR_ARM_CLANG");
    println!("cargo:rerun-if-env-changed=CLANG");
    println!("cargo:rerun-if-env-changed=GR_ARM_AR");

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").expect("CARGO_CFG_TARGET_ARCH");
    let has_neon = env::var_os("CARGO_FEATURE_NEON").is_some();
    if target_arch != "arm" || !has_neon {
        return;
    }

    let target = env::var("TARGET").expect("TARGET");
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));

    let clang = find_tool(
        &["GR_ARM_CLANG", "CLANG"],
        &["clang-19", "clang-20", "clang-18", "clang"],
    );
    let ar = find_tool(
        &["GR_ARM_AR"],
        &["llvm-ar-19", "llvm-ar-20", "llvm-ar-18", "llvm-ar", "ar"],
    );

    let neon_obj = out_dir.join("afnn_neon_a7.o");
    let aapcs_obj = out_dir.join("afnn_aapcs_check.o");
    assemble(
        &clang,
        &target,
        &manifest_dir.join("asm/afnn_neon_a7.S"),
        &neon_obj,
    );
    assemble(
        &clang,
        &target,
        &manifest_dir.join("asm/afnn_aapcs_check.S"),
        &aapcs_obj,
    );

    let lib_path = out_dir.join("libafnn_neon_a7.a");
    let _ = fs::remove_file(&lib_path);
    let status = Command::new(&ar)
        .arg("rcs")
        .arg(&lib_path)
        .arg(&neon_obj)
        .arg(&aapcs_obj)
        .status()
        .unwrap_or_else(|e| panic!("gr-af-vision: failed to spawn {ar}: {e}"));
    if !status.success() {
        panic!("gr-af-vision: {ar} failed creating libafnn_neon_a7.a ({status})");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=afnn_neon_a7");
}
