#![forbid(unsafe_code)]

//! `af-hil` — camera-agnostic tethered hardware-in-the-loop autofocus CLI.
//!
//! Subcommands: `probe`, `bracket`, `calibrate`, `collect`, `hillclimb`,
//! `bench-model`, `revert`.
//!
//! Supports simulated bodies (`--transport sim`, optional `--dr` unknown-tolerance
//! unit), USB-C CDC-ACM serial devices (`--transport serial:/dev/ttyACM0`), UNIX
//! domain sockets (`--transport unix:/path/to.sock`), and spawned stdio `af-hil-rpc`
//! agents (`--transport spawn:<program> [args...]`, used for end-to-end host <->
//! `qemu-arm af-camd` testing).

use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitCode, Stdio};

use clap::{Parser, Subcommand};
use gr_af_hil::{
    identify_body, run_focus_bracket, run_hillclimb, write_dataset_shard, BenchRequest,
    BodyCalibration, BodyTolerance, BracketConfig, CameraHilProfile, GuardedTransport,
    HillClimbConfig, HotSwapPayload, HotSwapSlot, RpcClient, SafetyLimits, SimTransport,
    SysIdConfig, TetherError, TetherTransport,
};
use serde::Serialize;

#[derive(Debug, Parser)]
#[command(
    name = "af-hil",
    about = "Camera-agnostic tethered AF hardware-in-the-loop calibration & hill-climbing CLI"
)]
struct Cli {
    /// Built-in camera profile slug (`ricoh_gr4`, `ricoh_gr3`, `ricoh_gr3x`,
    /// `ref_ff_dualpixel`, `ref_compact_cdaf`, `fuji_x100vi`, `fuji_xt30iii`,
    /// `panasonic_gm1_12_32`, `panasonic_gm5_12_32`).
    #[arg(long, default_value = "ricoh_gr4")]
    camera: String,

    /// Optional attached lens ID for interchangeable-lens bodies (e.g. `xf_35mm_f1_4_r`).
    #[arg(long)]
    lens: Option<String>,

    /// Optional custom `SafetyLimits` TOML file overriding built-in profile limits.
    #[arg(long)]
    safety_toml: Option<PathBuf>,

    /// Tether endpoint: `sim`, `serial:<dev>`, `unix:<sock>`, or `spawn:<cmdline>`.
    #[arg(long, default_value = "sim")]
    transport: String,

    /// Explicit mechanical shutter budget override (default `0` = zero-wear electronic LV).
    #[arg(long)]
    max_shutter_actuations: Option<u32>,

    /// Simulate an unknown out-of-tolerance physical unit (`--transport sim` only).
    #[arg(long, default_value_t = false)]
    dr: bool,

    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 20261225)]
    seed: u64,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Probe camera capabilities (`Tier 0/1/2`), mounted lens, health, and active `SafetyLimits`.
    Probe,
    /// Run a self-labeled bidirectional focus-bracket sweep (`0` shutter wear by default).
    Bracket {
        #[arg(long, default_value = "scene_0")]
        scene_id: String,
        #[arg(long, allow_hyphen_values = true)]
        start: Option<i32>,
        #[arg(long, allow_hyphen_values = true)]
        end: Option<i32>,
        #[arg(long, default_value_t = 4)]
        stride: i32,
        #[arg(long)]
        f_number: Option<f64>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Run `< 30`-sweep per-body system ID (backlash, phase slope, zero-point, focus shift, noise).
    Calibrate {
        #[arg(long, default_value_t = 24)]
        max_sweeps: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Collect `af/data`-compatible self-labeled real-sensor shards with `valid_mask`.
    Collect {
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value = "hil_shard_0000")]
        shard_stem: String,
        #[arg(long, default_value_t = 3)]
        scenes: usize,
        #[arg(long, default_value_t = 4)]
        stride: i32,
    },
    /// Run safe interleaved Stock-vs-Candidate trust-region Pareto hill-climbing (`<= 60` trials).
    Hillclimb {
        #[arg(long, default_value_t = 60)]
        max_trials: usize,
        #[arg(long, default_value = "val")]
        split: String,
        /// Optional `BodyCalibration` JSON from `af-hil calibrate --out cal.json`.
        #[arg(long)]
        calibration: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Optionally hot-swap a quantized model (`< 50 ms`) and benchmark via on-silicon timer.
    BenchModel {
        /// Optional quantized model container file to hot-swap before benchmarking.
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, default_value = "af_model_v1")]
        schema_tag: String,
        #[arg(long, default_value_t = 2)]
        warmup: u16,
        #[arg(long, default_value_t = 16)]
        iters: u16,
    },
    /// Immediately stop motion, unload RAM overrides, and revert device to stock (`0` flash writes).
    Revert,
}

struct SpawnedRpc {
    client: Option<RpcClient<ChildStdout, ChildStdin>>,
    child: Child,
}

impl SpawnedRpc {
    fn client_mut(&mut self) -> Result<&mut RpcClient<ChildStdout, ChildStdin>, TetherError> {
        self.client
            .as_mut()
            .ok_or_else(|| TetherError::Disconnected("spawned RPC client closed".to_string()))
    }
}

impl Drop for SpawnedRpc {
    fn drop(&mut self) {
        // Drop `client` FIRST to close child stdin (clean EOF -> Stock revert), then reap!
        drop(self.client.take());
        for _ in 0..20 {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl TetherTransport for SpawnedRpc {
    fn probe(&mut self) -> Result<gr_af_hil::DeviceCaps, TetherError> {
        self.client_mut()?.probe()
    }
    fn health(&mut self) -> Result<gr_af_hil::DeviceHealth, TetherError> {
        self.client_mut()?.health()
    }
    fn heartbeat(&mut self, ttl_ms: u32) -> Result<gr_af_hil::DeviceHealth, TetherError> {
        self.client_mut()?.heartbeat(ttl_ms)
    }
    fn step_to(&mut self, t: i32, v: u32) -> Result<gr_af_hil::StepReceipt, TetherError> {
        self.client_mut()?.step_to(t, v)
    }
    fn set_aperture(&mut self, f: f64) -> Result<f64, TetherError> {
        self.client_mut()?.set_aperture(f)
    }
    fn capture_snapshot(&mut self) -> Result<gr_af_hil::LiveSnapshot, TetherError> {
        self.client_mut()?.capture_snapshot()
    }
    fn capture_raw_still(&mut self) -> Result<gr_af_hil::RawStillAnchor, TetherError> {
        self.client_mut()?.capture_raw_still()
    }
    fn hot_swap(&mut self, p: &HotSwapPayload) -> Result<gr_af_hil::HotSwapReceipt, TetherError> {
        self.client_mut()?.hot_swap(p)
    }
    fn bench_model(&mut self, r: &BenchRequest) -> Result<gr_af_hil::BenchReceipt, TetherError> {
        self.client_mut()?.bench_model(r)
    }
    fn set_controller_slot(
        &mut self,
        s: gr_af_hil::ControllerSlot,
    ) -> Result<gr_af_hil::ControllerSlot, TetherError> {
        self.client_mut()?.set_controller_slot(s)
    }
    fn run_af_trial(
        &mut self,
        r: &gr_af_hil::TrialRequest,
    ) -> Result<gr_af_hil::TrialOutcome, TetherError> {
        self.client_mut()?.run_af_trial(r)
    }
    fn revert_to_stock(&mut self) -> Result<gr_af_hil::DeviceHealth, TetherError> {
        self.client_mut()?.revert_to_stock()
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("af-hil error: {e}");
            ExitCode::from(1)
        }
    }
}

fn load_limits(cli: &Cli) -> Result<(CameraHilProfile, SafetyLimits), TetherError> {
    let mut profile = CameraHilProfile::builtin(&cli.camera)?;
    // Load `--safety-toml` FIRST so custom `[[lens]]` tables registered in TOML work
    // cleanly on real transports (`serial:`, `unix:`, `spawn:`) even when unknown to
    // the built-in profile; only require `profile.with_lens` when `--transport sim`.
    let mut limits = match &cli.safety_toml {
        Some(path) => SafetyLimits::from_toml_file(path)?,
        None => profile.safety.clone(),
    };
    if let Some(lens_id) = &cli.lens {
        limits.apply_registered_lens(lens_id)?;
        if cli.transport == "sim" {
            profile = profile.with_lens(lens_id)?;
        } else if let Ok(p) = profile.clone().with_lens(lens_id) {
            profile = p;
        }
    }
    if let Some(max_shutter) = cli.max_shutter_actuations {
        limits.max_shutter_actuations = max_shutter;
    }
    limits.validate()?;
    Ok((profile, limits))
}

fn run(cli: Cli) -> Result<(), TetherError> {
    let (profile, limits) = load_limits(&cli)?;
    if cli.transport == "sim" {
        let tol = if cli.dr {
            BodyTolerance::sample_dr(&profile, cli.seed)
        } else {
            BodyTolerance::nominal_for(&profile)
        };
        let sim = SimTransport::new(profile, tol, cli.seed);
        let mut guarded = GuardedTransport::connect(sim, limits)?;
        execute_cmd(&mut guarded, &cli.cmd, cli.seed)
    } else if let Some(dev) = cli.transport.strip_prefix("serial:") {
        let rx = OpenOptions::new()
            .read(true)
            .open(dev)
            .map_err(|e| TetherError::Io(format!("open serial `{dev}` for read: {e}")))?;
        let tx = OpenOptions::new()
            .write(true)
            .open(dev)
            .map_err(|e| TetherError::Io(format!("open serial `{dev}` for write: {e}")))?;
        let mut guarded = GuardedTransport::connect(RpcClient::new(rx, tx), limits)?;
        execute_cmd(&mut guarded, &cli.cmd, cli.seed)
    } else if let Some(sock) = cli.transport.strip_prefix("unix:") {
        #[cfg(unix)]
        {
            let rx = std::os::unix::net::UnixStream::connect(sock)
                .map_err(|e| TetherError::Io(format!("connect unix `{sock}`: {e}")))?;
            let tx = rx
                .try_clone()
                .map_err(|e| TetherError::Io(format!("clone unix `{sock}`: {e}")))?;
            let mut guarded = GuardedTransport::connect(RpcClient::new(rx, tx), limits)?;
            execute_cmd(&mut guarded, &cli.cmd, cli.seed)
        }
        #[cfg(not(unix))]
        {
            let _ = sock;
            Err(TetherError::InvalidArgument(
                "unix: transport requires a Unix host".to_string(),
            ))
        }
    } else if let Some(cmdline) = cli.transport.strip_prefix("spawn:") {
        let parts: Vec<&str> = cmdline.split_whitespace().collect();
        let Some((prog, args)) = parts.split_first() else {
            return Err(TetherError::InvalidArgument(
                "spawn: requires a non-empty command".to_string(),
            ));
        };
        let mut child = Command::new(prog)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| TetherError::Io(format!("spawn `{prog}`: {e}")))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| TetherError::Io("missing child stdin".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| TetherError::Io("missing child stdout".to_string()))?;
        let rpc = SpawnedRpc {
            client: Some(RpcClient::new(stdout, stdin)),
            child,
        };
        let mut guarded = GuardedTransport::connect(rpc, limits)?;
        execute_cmd(&mut guarded, &cli.cmd, cli.seed)
    } else {
        Err(TetherError::InvalidArgument(format!(
            "unsupported --transport `{}` (expected sim | serial:<dev> | unix:<sock> | spawn:<cmd>)",
            cli.transport
        )))
    }
}

#[derive(Serialize)]
struct ProbeOutput<'a> {
    caps: &'a gr_af_hil::DeviceCaps,
    health: gr_af_hil::DeviceHealth,
    safety: &'a SafetyLimits,
}

#[derive(Serialize)]
struct BenchOutput {
    hot_swap: Option<gr_af_hil::HotSwapReceipt>,
    bench: gr_af_hil::BenchReceipt,
    flash_writes: u32,
}

fn execute_cmd<T: TetherTransport>(
    g: &mut GuardedTransport<T>,
    cmd: &Cmd,
    seed: u64,
) -> Result<(), TetherError> {
    match cmd {
        Cmd::Probe => {
            let health = g.health()?;
            emit_json(
                &ProbeOutput {
                    caps: g.caps(),
                    health,
                    safety: g.limits(),
                },
                None,
            )
        }
        Cmd::Bracket {
            scene_id,
            start,
            end,
            stride,
            f_number,
            out,
        } => {
            let (def_lo, def_hi) = default_bracket_bounds(g.limits());
            let mut bcfg = BracketConfig::zero_wear(
                scene_id.clone(),
                start.unwrap_or(def_lo),
                end.unwrap_or(def_hi),
                *stride,
                16,
                g.limits().max_velocity_sps,
            );
            bcfg.f_number = *f_number;
            let res = run_focus_bracket(g, &bcfg)?;
            emit_json(&res, out.as_deref())
        }
        Cmd::Calibrate { max_sweeps, out } => {
            let (lo, hi) = default_bracket_bounds(g.limits());
            let center = (lo + hi) / 2;
            let half = ((hi - lo) / 2).max(24);
            let cfg = SysIdConfig {
                max_sweeps: *max_sweeps,
                half_span_steps: half,
                stride_steps: (half / 32).clamp(2, 32),
                ..SysIdConfig::default()
            };
            let cal = identify_body(g, &cfg, |_t, _idx, _stopped| Ok(center))?;
            emit_json(&cal, out.as_deref())
        }
        Cmd::Collect {
            out_dir,
            shard_stem,
            scenes,
            stride,
        } => {
            let (lo, hi) = default_bracket_bounds(g.limits());
            let mut all_records = Vec::new();
            let mut accepted = 0usize;
            let mut rejected = 0usize;
            for i in 0..*scenes {
                let bcfg = BracketConfig::zero_wear(
                    format!("collect_scene_{i}"),
                    lo,
                    hi,
                    *stride,
                    16,
                    g.limits().max_velocity_sps,
                );
                match run_focus_bracket(g, &bcfg) {
                    Ok(res) => {
                        accepted += 1;
                        all_records.extend(res.records);
                    }
                    Err(TetherError::SceneMotionRejected { .. }) => {
                        rejected += 1;
                    }
                    Err(e) => return Err(e),
                }
            }
            let manifest = write_dataset_shard(
                out_dir,
                shard_stem,
                &all_records,
                accepted,
                rejected,
                g.audit().shutter_actuations,
            )?;
            emit_json(&manifest, None)
        }
        Cmd::Hillclimb {
            max_trials,
            split,
            calibration,
            out,
        } => {
            let cal: Option<BodyCalibration> = match calibration {
                Some(p) => {
                    let bytes = fs::read(p)
                        .map_err(|e| TetherError::Io(format!("read `{}`: {e}", p.display())))?;
                    Some(
                        serde_json::from_slice(&bytes)
                            .map_err(|e| TetherError::Protocol(format!("parse cal JSON: {e}")))?,
                    )
                }
                None => None,
            };
            let cfg = HillClimbConfig {
                split_label: split.clone(),
                max_trials: *max_trials,
                seed,
                ..HillClimbConfig::default()
            };
            let report = run_hillclimb(g, &cfg, cal.as_ref())?;
            emit_json(&report, out.as_deref())
        }
        Cmd::BenchModel {
            model,
            schema_tag,
            warmup,
            iters,
        } => {
            let hot_swap = match model {
                Some(path) => {
                    let data = fs::read(path)
                        .map_err(|e| TetherError::Io(format!("read `{}`: {e}", path.display())))?;
                    let payload = HotSwapPayload::new(HotSwapSlot::Model, schema_tag.clone(), data);
                    Some(g.hot_swap(&payload)?)
                }
                None => None,
            };
            let bench = g.bench_model(&BenchRequest {
                warmup_iters: *warmup,
                measure_iters: *iters,
                input_seed: seed,
            })?;
            let out = BenchOutput {
                hot_swap,
                bench,
                flash_writes: g.audit().flash_writes_observed,
            };
            emit_json(&out, None)
        }
        Cmd::Revert => {
            let health = g.revert_to_stock()?;
            emit_json(&health, None)
        }
    }
}

fn default_bracket_bounds(lim: &SafetyLimits) -> (i32, i32) {
    let span = lim.pos_max_steps - lim.pos_min_steps;
    let margin = (span / 10).max(16);
    let lo = (lim.pos_min_steps + margin).min(lim.pos_max_steps - 20);
    let hi = (lim.pos_max_steps - margin).max(lo + 20);
    (lo, hi)
}

fn emit_json<S: Serialize>(val: &S, out: Option<&Path>) -> Result<(), TetherError> {
    let text = serde_json::to_string_pretty(val)
        .map_err(|e| TetherError::Protocol(format!("JSON serialize: {e}")))?;
    if let Some(path) = out {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| TetherError::Io(format!("mkdir `{}`: {e}", parent.display())))?;
            }
        }
        fs::write(path, format!("{text}\n"))
            .map_err(|e| TetherError::Io(format!("write `{}`: {e}", path.display())))?;
    }
    println!("{text}");
    Ok(())
}
