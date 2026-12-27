//! `gr-rtos-emu` CLI: hermetic ARM32/NEON harness self-test (`selftest`) and
//! Ricoh GR `A7RTOS` fixture-backed stock-vs-patched C++ code-cave JSON
//! differential runner (`diff`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use gr_fw_hooks::{compile_inline_cpp_cave, CaveIsa, CaveToolchain, InlineCaveSpec};
use gr_sim_camera::ReadNoiseMode;
use gr_sim_cpu_rtos::af_functions::{
    exec_gr3_caf_refine_peak_index, exec_gr3_runtime_model_probe,
    exec_gr3_zaf_scale_contrast_threshold, exec_gr4_zaf_contrast_gate,
    exec_gr4_zaf_phase_to_defocus_um, exec_zaf_calc_sad_and_ssd, exec_zaf_select_better_candidate,
    reference_sad_and_ssd, ZafCandidateInput,
};
use gr_sim_cpu_rtos::{
    export_zaf_train_val_dataset, firmware_dir_from_env, format_unicorn_markdown_report,
    run_differential_suites, run_unicorn_fixture_smoke, run_unicorn_rgbd_benchmark, sha256_hex,
    A7RtosImage, A7RtosLayout, AddrRange, BenchSplit, CallSpec, DiffSuiteFilter, FirmwareModel,
    PatchOverlay, ProjectId, RtosHarness, RtosRgbdConfig, PAGE_SIZE,
};
use serde::Serialize;

#[derive(Debug, Serialize)]
struct SelftestReport {
    tool: &'static str,
    hermetic_unicorn_neon_cpp_cave_ok: bool,
    cpacr: String,
    fpexc: String,
    firmware_dir: Option<String>,
    firmware_checks: Option<FirmwareSelftestSummary>,
    all_passed: bool,
}

#[derive(Debug, Serialize)]
struct FirmwareSelftestSummary {
    gr3_rtos_sha256: String,
    gr3x_rtos_sha256: String,
    gr4_rtos_sha256: String,
    gr3_gr3x_total_diff_bytes: usize,
    gr3_gr3x_af_text_sha256: String,
    kb588_focal_mm: f32,
    kb609_focal_mm: f32,
    stock_functions_verified: usize,
    diff_suites_passed: usize,
}

fn main() -> ExitCode {
    match run_cli(std::env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run_cli(args: Vec<String>) -> Result<(), String> {
    let Some(cmd) = args.first().map(String::as_str) else {
        return Err(usage());
    };
    match cmd {
        "selftest" => cmd_selftest(&args[1..]),
        "diff" => cmd_diff(&args[1..]),
        "export-zaf-train" => cmd_export_zaf_train(&args[1..]),
        "bench-rgbd" => cmd_bench_rgbd(&args[1..]),
        "-h" | "--help" | "help" => {
            println!("{}", usage());
            Ok(())
        }
        other => Err(format!("unknown subcommand `{other}`\n{}", usage())),
    }
}

fn usage() -> String {
    [
        "Usage:",
        "  gr-rtos-emu selftest [--fw-dir <DIR>] [--json]",
        "  gr-rtos-emu diff [--fw-dir <DIR>] [--suite all|limiter|zaf-gr3|zaf-gr4] [--out <FILE>]",
        "  gr-rtos-emu export-zaf-train [--fw-dir <DIR>] [--data-dir <DIR>] [--cache-dir <DIR>] [--draws <N>] [--threads <N>] --out <FILE>",
        "  gr-rtos-emu bench-rgbd [--fw-dir <DIR>] [--data-dir <DIR>] [--cache-dir <DIR>] [--split val|holdout|train] [--fixture-only] [--noise-mode optical_black|active_area_post_nr] [--threads <N>] [--no-passthrough] [--no-limiter] [--out <FILE>] [--md-out <FILE>]",
        "",
        "If --fw-dir is omitted, GR_FW_DIR is used when set (`selftest` still runs the",
        "hermetic ARM32+NEON+C++ cave self-test when neither is provided).",
    ]
    .join("\n")
}

fn cmd_selftest(args: &[String]) -> Result<(), String> {
    let mut fw_dir: Option<PathBuf> = None;
    let mut json_only = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--fw-dir" => {
                i += 1;
                let val = args.get(i).ok_or("--fw-dir requires a path")?;
                fw_dir = Some(PathBuf::from(val));
            }
            "--json" => json_only = true,
            "-h" | "--help" => {
                println!("{}", usage());
                return Ok(());
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
        i += 1;
    }
    let fw_dir = fw_dir.or_else(firmware_dir_from_env);

    let (cpacr, fpexc) = run_hermetic_selftest()?;
    let fw_summary = match fw_dir.as_deref() {
        Some(dir) => Some(run_firmware_selftest(dir)?),
        None => None,
    };

    let report = SelftestReport {
        tool: "gr-rtos-emu",
        hermetic_unicorn_neon_cpp_cave_ok: true,
        cpacr: format!("{cpacr:#010x}"),
        fpexc: format!("{fpexc:#010x}"),
        firmware_dir: fw_dir.map(|p| p.display().to_string()),
        firmware_checks: fw_summary,
        all_passed: true,
    };

    if json_only {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "selftest PASS: hermetic=ok CPACR={} FPEXC={} firmware={}",
            report.cpacr,
            report.fpexc,
            match &report.firmware_checks {
                Some(s) => format!(
                    "ok ({} stock fns, {} diff suites, GR3/3x diff={}B non-AF, KB588={:.1}mm KB609={:.1}mm)",
                    s.stock_functions_verified,
                    s.diff_suites_passed,
                    s.gr3_gr3x_total_diff_bytes,
                    s.kb588_focal_mm,
                    s.kb609_focal_mm,
                ),
                None => "skipped (GR_FW_DIR unset)".into(),
            }
        );
    }
    Ok(())
}

fn cmd_diff(args: &[String]) -> Result<(), String> {
    let mut fw_dir: Option<PathBuf> = None;
    let mut suite = DiffSuiteFilter::All;
    let mut out_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--fw-dir" => {
                i += 1;
                fw_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--fw-dir requires a path")?,
                ));
            }
            "--suite" => {
                i += 1;
                suite = match args.get(i).map(String::as_str) {
                    Some("all") => DiffSuiteFilter::All,
                    Some("limiter") => DiffSuiteFilter::Limiter,
                    Some("zaf-gr3") => DiffSuiteFilter::ZafGr3,
                    Some("zaf-gr4") => DiffSuiteFilter::ZafGr4,
                    other => {
                        return Err(format!(
                            "invalid --suite {:?} (expected all|limiter|zaf-gr3|zaf-gr4)",
                            other
                        ));
                    }
                };
            }
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(
                    args.get(i).ok_or("--out requires a file path")?,
                ));
            }
            "-h" | "--help" => {
                println!("{}", usage());
                return Ok(());
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
        i += 1;
    }

    let dir = fw_dir
        .or_else(firmware_dir_from_env)
        .ok_or("diff requires --fw-dir <DIR> or GR_FW_DIR environment variable")?;
    let report = run_differential_suites(&dir, suite).map_err(|e| e.to_string())?;
    let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;

    if let Some(path) = out_path {
        fs::write(&path, format!("{json}\n"))
            .map_err(|e| format!("write `{}`: {e}", path.display()))?;
    } else {
        println!("{json}");
    }

    if !report.all_passed {
        return Err("one or more differential assertions failed".into());
    }
    Ok(())
}

fn cmd_export_zaf_train(args: &[String]) -> Result<(), String> {
    let mut fw_dir: Option<PathBuf> = None;
    let mut data_dir = PathBuf::from("data");
    let mut cache_dir: Option<PathBuf> = None;
    let mut draws = 3u32;
    let mut threads = 4usize;
    let mut out_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--fw-dir" => {
                i += 1;
                fw_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--fw-dir requires a path")?,
                ));
            }
            "--data-dir" => {
                i += 1;
                data_dir = PathBuf::from(args.get(i).ok_or("--data-dir requires a path")?);
            }
            "--cache-dir" => {
                i += 1;
                cache_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--cache-dir requires a path")?,
                ));
            }
            "--draws" => {
                i += 1;
                draws = args
                    .get(i)
                    .ok_or("--draws requires an integer")?
                    .parse()
                    .map_err(|e| format!("invalid --draws: {e}"))?;
            }
            "--threads" => {
                i += 1;
                threads = args
                    .get(i)
                    .ok_or("--threads requires an integer")?
                    .parse()
                    .map_err(|e| format!("invalid --threads: {e}"))?;
            }
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(
                    args.get(i).ok_or("--out requires a file path")?,
                ));
            }
            "-h" | "--help" => {
                println!("{}", usage());
                return Ok(());
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
        i += 1;
    }
    let fw = fw_dir
        .or_else(firmware_dir_from_env)
        .ok_or("export-zaf-train requires --fw-dir <DIR> or GR_FW_DIR")?;
    let out = out_path.ok_or("export-zaf-train requires --out <FILE>")?;
    let cache = cache_dir.or_else(|| std::env::var_os("GR_DATA_CACHE_DIR").map(PathBuf::from));
    let ds = export_zaf_train_val_dataset(&fw, &data_dir, cache.as_deref(), draws, threads)
        .map_err(|e| e.to_string())?;
    let json = serde_json::to_string(&ds).map_err(|e| e.to_string())?;
    fs::write(&out, format!("{json}\n")).map_err(|e| format!("write `{}`: {e}", out.display()))?;
    println!(
        "exported {} train/val ZAF zone samples (train_scenes={}, val_scenes={}, holdout_loaded={}) -> {}",
        ds.samples.len(),
        ds.train_scenes,
        ds.val_scenes,
        ds.holdout_scenes_loaded,
        out.display(),
    );
    Ok(())
}

fn cmd_bench_rgbd(args: &[String]) -> Result<(), String> {
    let mut fw_dir: Option<PathBuf> = None;
    let mut data_dir = PathBuf::from("data");
    let mut cache_dir: Option<PathBuf> = None;
    let mut split = BenchSplit::Holdout;
    let mut fixture_only = false;
    let mut noise_mode = ReadNoiseMode::OpticalBlack;
    let mut threads = 4usize;
    let mut verify_passthrough = true;
    let mut eval_sw_limiter = true;
    let mut out_path: Option<PathBuf> = None;
    let mut md_out: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--fw-dir" => {
                i += 1;
                fw_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--fw-dir requires a path")?,
                ));
            }
            "--data-dir" => {
                i += 1;
                data_dir = PathBuf::from(args.get(i).ok_or("--data-dir requires a path")?);
            }
            "--cache-dir" => {
                i += 1;
                cache_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--cache-dir requires a path")?,
                ));
            }
            "--split" => {
                i += 1;
                split = match args.get(i).map(String::as_str) {
                    Some("train") => BenchSplit::Train,
                    Some("val") => BenchSplit::Val,
                    Some("holdout") | Some("locked_holdout") => BenchSplit::Holdout,
                    other => {
                        return Err(format!(
                            "invalid --split {other:?} (expected train|val|holdout)"
                        ));
                    }
                };
            }
            "--fixture-only" => fixture_only = true,
            "--noise-mode" => {
                i += 1;
                noise_mode = match args.get(i).map(String::as_str) {
                    Some("optical_black") | Some("ob") => ReadNoiseMode::OpticalBlack,
                    Some("active_area_post_nr") | Some("post_nr") => {
                        ReadNoiseMode::ActiveAreaPostNr
                    }
                    other => {
                        return Err(format!(
                            "invalid --noise-mode {other:?} (expected optical_black|active_area_post_nr)"
                        ));
                    }
                };
            }
            "--threads" => {
                i += 1;
                threads = args
                    .get(i)
                    .ok_or("--threads requires an integer")?
                    .parse()
                    .map_err(|e| format!("invalid --threads: {e}"))?;
            }
            "--no-passthrough" => verify_passthrough = false,
            "--no-limiter" => eval_sw_limiter = false,
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(
                    args.get(i).ok_or("--out requires a file path")?,
                ));
            }
            "--md-out" => {
                i += 1;
                md_out = Some(PathBuf::from(
                    args.get(i).ok_or("--md-out requires a file path")?,
                ));
            }
            "-h" | "--help" => {
                println!("{}", usage());
                return Ok(());
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
        i += 1;
    }

    let fw = fw_dir
        .or_else(firmware_dir_from_env)
        .ok_or("bench-rgbd requires --fw-dir <DIR> or GR_FW_DIR")?;
    let report = if fixture_only {
        run_unicorn_fixture_smoke(&fw, &data_dir).map_err(|e| e.to_string())?
    } else {
        let mut cfg = RtosRgbdConfig::new(fw, data_dir, split);
        cfg.cache_root =
            cache_dir.or_else(|| std::env::var_os("GR_DATA_CACHE_DIR").map(PathBuf::from));
        cfg.noise_mode = noise_mode;
        cfg.threads = threads;
        cfg.verify_passthrough = verify_passthrough;
        cfg.eval_sw_limiter = eval_sw_limiter;
        run_unicorn_rgbd_benchmark(&cfg).map_err(|e| e.to_string())?
    };

    let md = format_unicorn_markdown_report(&report);
    if let Some(path) = &out_path {
        let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        fs::write(path, format!("{json}\n"))
            .map_err(|e| format!("write `{}`: {e}", path.display()))?;
    }
    if let Some(path) = &md_out {
        fs::write(path, &md).map_err(|e| format!("write `{}`: {e}", path.display()))?;
    }
    print!("{md}");

    if report.total_abi_safety_violations != 0 || report.total_motor_safety_violations != 0 {
        return Err(format!(
            "safety violation detected: abi={}, motor={}",
            report.total_abi_safety_violations, report.total_motor_safety_violations
        ));
    }
    if report.all_passthrough_bit_identical == Some(false) || !report.disk_firmware_untouched {
        return Err("pass-through identity or disk-immutability check failed".into());
    }
    if verify_passthrough && report.all_passthrough_bit_identical != Some(true) {
        return Err("expected verified pass-through bit-identity across all bodies".into());
    }
    Ok(())
}

fn run_hermetic_selftest() -> Result<(u32, u32), String> {
    let base_va = 0x5300_0000_u32;
    let layout = A7RtosLayout {
        name: "synthetic_selftest",
        base_va,
        image_size: 2 * PAGE_SIZE,
        text_end_va: base_va + PAGE_SIZE,
        data_lma_va: 0,
        data_vma_va: 0,
        data_size: 0,
        bss_range: None,
        allowed_text_patch: AddrRange::new(base_va + 0x100, base_va + PAGE_SIZE),
        forbidden_zones: vec![("vectors", AddrRange::new(base_va, base_va + 0x100))],
        cave_windows: vec![AddrRange::new(base_va + 0x400, base_va + 0xc00)],
        cpu_mhz: 600,
    };

    // Synthetic stock function @ 0x53000100 calling helper @ 0x53000120:
    //   0x53000100: push {r4, lr}; bl 0x53000120; pop {r4, pc}
    //   0x53000120: add r0, r0, r1; bx lr
    let mut bytes = vec![0u8; (2 * PAGE_SIZE) as usize];
    for (off, insn) in [
        (0x100usize, 0xe92d_4010_u32),
        (0x104, 0xeb00_0005),
        (0x108, 0xe8bd_8010),
        (0x120, 0xe080_0001),
        (0x124, 0xe12f_ff1e),
    ] {
        bytes[off..off + 4].copy_from_slice(&insn.to_le_bytes());
    }
    let hook_sha = sha256_hex(&bytes[0x104..0x108]);
    let stock_img = A7RtosImage::from_synthetic(layout, bytes);

    let tc = CaveToolchain::discover().map_err(|e| e.to_string())?;
    let cpp = r#"
        #include <arm_neon.h>
        #include <stdint.h>
        extern "C" uint32_t stock_add(uint32_t a, uint32_t b);
        extern "C" __attribute__((section(".text.entry"), used))
        uint32_t neon_cave_hook(uint32_t a, uint32_t b) {
            const uint32_t s = stock_add(a, b);
            const uint16x4_t va = vdup_n_u16(static_cast<uint16_t>(s & 0xffffu));
            const uint16x4_t vb = vdup_n_u16(3u);
            const uint32x4_t prod = vmull_u16(va, vb);
            return vgetq_lane_u32(prod, 0);
        }
    "#;
    let mut syms = BTreeMap::new();
    syms.insert("stock_add".into(), base_va + 0x120);
    let cave = compile_inline_cpp_cave(
        &tc,
        &InlineCaveSpec {
            cpp_source: cpp,
            entry_symbol: "neon_cave_hook",
            cave_va: base_va + 0x400,
            max_size: 0x400,
            isa: CaveIsa::Arm,
            extra_symbols: syms,
        },
    )
    .map_err(|e| e.to_string())?;

    let mut overlay = PatchOverlay::new();
    overlay.add_compiled_cave(&cave).add_bl_hook(
        "synthetic_bl",
        base_va + 0x104,
        CaveIsa::Arm,
        cave.entry_va,
        hook_sha,
    );
    let applied = overlay.apply(&stock_img).map_err(|e| e.to_string())?;

    let mut h_stock = RtosHarness::new(stock_img).map_err(|e| e.to_string())?;
    let regs = h_stock.vfp_neon_control_regs();
    let mut h_patch = RtosHarness::new(applied.image).map_err(|e| e.to_string())?;

    let s_out = h_stock
        .call(&CallSpec::new(base_va + 0x100, [17, 25, 0, 0]))
        .map_err(|e| e.to_string())?;
    let p_out = h_patch
        .call(&CallSpec::new(base_va + 0x100, [17, 25, 0, 0]))
        .map_err(|e| e.to_string())?;
    if s_out.r0 != 42 || p_out.r0 != 126 {
        return Err(format!(
            "hermetic A/B mismatch: stock={} (exp 42), patched={} (exp 126)",
            s_out.r0, p_out.r0
        ));
    }
    Ok(regs)
}

fn run_firmware_selftest(dir: &Path) -> Result<FirmwareSelftestSummary, String> {
    let gr3 = A7RtosImage::load_from_dir(FirmwareModel::Gr3V221, dir).map_err(|e| e.to_string())?;
    let gr3x =
        A7RtosImage::load_from_dir(FirmwareModel::Gr3xV171, dir).map_err(|e| e.to_string())?;
    let gr4 = A7RtosImage::load_from_dir(FirmwareModel::Gr4V121, dir).map_err(|e| e.to_string())?;
    let parity = A7RtosImage::verify_gr3_gr3x_parity(&gr3, &gr3x).map_err(|e| e.to_string())?;

    let mut h3 = RtosHarness::new(gr3.clone()).map_err(|e| e.to_string())?;
    let mut h4 = RtosHarness::new(gr4.clone()).map_err(|e| e.to_string())?;

    let l: Vec<u16> = (0..23).map(|i| 400 + i * 37).collect();
    let r: Vec<u16> = (0..23).map(|i| 412 + i * 35).collect();
    let (exp_sad, exp_ssd) = reference_sad_and_ssd(&l, &r);
    let sad3 = exec_zaf_calc_sad_and_ssd(&mut h3, &l, &r).map_err(|e| e.to_string())?;
    let sad4 = exec_zaf_calc_sad_and_ssd(&mut h4, &l, &r).map_err(|e| e.to_string())?;
    if (sad3.sad, sad3.ssd) != (exp_sad, exp_ssd) || (sad4.sad, sad4.ssd) != (exp_sad, exp_ssd) {
        return Err("ZafCorrelationBase::CalcSadAndSsd oracle mismatch".into());
    }

    let cand = exec_zaf_select_better_candidate(
        &mut h3,
        ZafCandidateInput {
            has_existing_best: true,
            best_sad: 500,
            best_contrast: 1000,
            best_tag: 1,
            cand_sad: 300,
            cand_contrast: 1000,
            cand_tag: 2,
        },
    )
    .map_err(|e| e.to_string())?;
    if !cand.replaced || cand.selected_tag != 2 {
        return Err("ZafCorrelation::SelectBetterCandidate mismatch".into());
    }

    let (scaled, _) =
        exec_gr3_zaf_scale_contrast_threshold(&mut h3, 0, 0).map_err(|e| e.to_string())?;
    if scaled != 576 {
        return Err(format!("ScaleContrastThreshold expected 576, got {scaled}"));
    }

    let (peak, _) = exec_gr3_caf_refine_peak_index(&mut h3, &[10.0, 42.5, 39.0, 12.0], 2)
        .map_err(|e| e.to_string())?;
    if peak != 1 {
        return Err(format!(
            "CafDetection::RefinePeakIndex expected 1, got {peak}"
        ));
    }

    let kb588 =
        exec_gr3_runtime_model_probe(&mut h3, ProjectId::Kb588Gr3).map_err(|e| e.to_string())?;
    let kb609 =
        exec_gr3_runtime_model_probe(&mut h3, ProjectId::Kb609Gr3x).map_err(|e| e.to_string())?;
    if (kb588.focal_length_mm - 18.3).abs() > 1e-4 || (kb609.focal_length_mm - 26.1).abs() > 1e-4 {
        return Err("runtime KB588/KB609 focal-length branch mismatch".into());
    }

    let gate4 = exec_gr4_zaf_contrast_gate(&mut h4, 0, &l, &r, false).map_err(|e| e.to_string())?;
    if !gate4.gate_passed {
        return Err("GR4 ZafContrast::EvaluateContrastGate expected pass".into());
    }
    let (defocus_um, _) =
        exec_gr4_zaf_phase_to_defocus_um(&mut h4, 120, 2.5, 0, 0).map_err(|e| e.to_string())?;
    if defocus_um <= 300 {
        return Err(format!("GR4 PhaseToDefocusUm unexpected {defocus_um}"));
    }

    let diff = run_differential_suites(dir, DiffSuiteFilter::All).map_err(|e| e.to_string())?;
    if !diff.all_passed {
        return Err("differential suite failure during selftest".into());
    }

    Ok(FirmwareSelftestSummary {
        gr3_rtos_sha256: gr3.sha256,
        gr3x_rtos_sha256: gr3x.sha256,
        gr4_rtos_sha256: gr4.sha256,
        gr3_gr3x_total_diff_bytes: parity.total_differing_bytes,
        gr3_gr3x_af_text_sha256: parity.af_text_sha256,
        kb588_focal_mm: kb588.focal_length_mm,
        kb609_focal_mm: kb609.focal_length_mm,
        stock_functions_verified: 8,
        diff_suites_passed: diff.suites.len(),
    })
}
