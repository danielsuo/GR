#![forbid(unsafe_code)]

//! `af-camd` — zero-flash Core 3 Linux RAM daemon for Ricoh GR IV v1.21.
//!
//! Cross-compiles cleanly to `armv7-unknown-linux-musleabihf` / `gnueabihf`
//! (Cortex-A7 + NEON, Linux 5.15.196 armv7l) and executes end-to-end under
//! `qemu-arm -cpu cortex-a7` or on
//! Core 3 `/run/af-camd` tmpfs over USB-C CDC-ACM (`/dev/ttyGS0`), UNIX domain
//! stream (local/Wi-Fi tunnel), or stdio (`af-hil-rpc` v1 with IEEE CRC-32 framing).

use std::fs::{self, OpenOptions};
use std::io;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use clap::Parser;
use gr_af_hil::{
    BenchRequest, CameraHilProfile, HotSwapPayload, HotSwapSlot, RpcServer, TetherError,
    TetherTier, TetherTransport,
};
use gr_fw_hil_ricoh_gr4::{
    assert_zero_flash_path, build_reference_split_pupil_gr4n, stage_sd_bundle,
    validate_elf32_arm_binary, AfCamdService, Gr4TargetManifest,
};

/// Frame-boundary socket poll interval driving `AfCamdService::poll_watchdog` so a hung
/// host that stops sending heartbeats without closing the fd auto-reverts to `Stock`.
const WATCHDOG_POLL_INTERVAL: Duration = Duration::from_millis(50);

#[derive(Debug, Parser)]
#[command(
    name = "af-camd",
    about = "Zero-flash Ricoh GR IV Core 3 Linux RAM daemon (af-hil-rpc v1)"
)]
struct Args {
    /// Serve `af-hil-rpc` v1 over stdin/stdout (used by `af-hil --transport spawn:...` & QEMU).
    #[arg(long, default_value_t = false)]
    stdio: bool,

    /// Serve `af-hil-rpc` v1 over a USB-C CDC-ACM gadget character device (e.g. `/dev/ttyGS0`).
    #[arg(long)]
    serial: Option<PathBuf>,

    /// Serve one `af-hil-rpc` v1 session over a UNIX domain stream socket in `/run/af-camd/`.
    #[arg(long)]
    unix: Option<PathBuf>,

    /// Active capability tier: `tier0` (stock bridge), `tier1` (Stage A RAM daemon), or
    /// `tier2` (Stage A + Stage B RTOS hook).
    #[arg(long, default_value = "tier1")]
    tier: String,

    /// Explicit opt-in to the synthetic in-RAM sensor/actuator testbed (for CI / `qemu-arm`).
    /// Never enabled implicitly on live `--serial` / `--unix` / `launch_ram.sh`!
    #[arg(long, default_value_t = false)]
    sim_backend: bool,

    /// Simulate unknown manufacturing tolerances (requires `--sim-backend`).
    #[arg(long, default_value_t = false)]
    dr: bool,

    /// Deterministic PRNG seed for `--sim-backend` and `--self-check`.
    #[arg(long, default_value_t = 20261225)]
    seed: u64,

    /// Run a zero-flash in-RAM `GR4N v1` hot-swap + Cortex-A7 NEON self-check and print JSON.
    #[arg(long, default_value_t = false)]
    self_check: bool,

    /// Emit a valid reference `GR4N v1` `SplitPupilNet` model file to `<PATH>` and exit.
    #[arg(long)]
    emit_ref_gr4n: Option<PathBuf>,

    /// Stage and audit a non-destructive Stage A zero-flash SD directory layout at `<DIR>`.
    #[arg(long)]
    stage_sd: Option<PathBuf>,

    /// Path to the cross-compiled static ARMv7 `af-camd` ELF32 binary for `--stage-sd`
    /// (verified `ELFCLASS32` LSB `EM_ARM == 40`; defaults to `current_exe()` when run on ARMv7).
    #[arg(long)]
    af_camd_bin: Option<PathBuf>,

    /// Print the clean-room Ricoh GR IV v1.21 Stage A + Stage B manifest JSON and exit.
    #[arg(long, default_value_t = false)]
    print_manifest: bool,
}

fn main() -> ExitCode {
    let args = Args::parse();
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("af-camd error: {e}");
            ExitCode::from(1)
        }
    }
}

fn parse_tier(s: &str) -> Result<TetherTier, TetherError> {
    match s {
        "tier0" | "stock" => Ok(TetherTier::Tier0Stock),
        "tier1" | "stage-a" => Ok(TetherTier::Tier1RamAgent),
        "tier2" | "stage-b" => Ok(TetherTier::Tier2LiveLoop),
        other => Err(TetherError::InvalidArgument(format!(
            "unknown --tier `{other}` (expected tier0 | tier1 | tier2)"
        ))),
    }
}

fn run(args: Args) -> Result<(), TetherError> {
    if args.print_manifest {
        let json = serde_json::to_string_pretty(&Gr4TargetManifest::v121())
            .map_err(|e| TetherError::Protocol(format!("manifest JSON: {e}")))?;
        println!("{json}");
        return Ok(());
    }

    if let Some(out) = &args.emit_ref_gr4n {
        assert_zero_flash_path(out)?;
        let model = build_reference_split_pupil_gr4n(args.seed)?;
        fs::write(out, model.as_slice())
            .map_err(|e| TetherError::Io(format!("write `{}`: {e}", out.display())))?;
        return Ok(());
    }

    if let Some(sd_dir) = &args.stage_sd {
        assert_zero_flash_path(sd_dir)?;
        let bin_path = match &args.af_camd_bin {
            Some(p) => {
                assert_zero_flash_path(p)?;
                p.clone()
            }
            None => {
                std::env::current_exe().map_err(|e| TetherError::Io(format!("current_exe: {e}")))?
            }
        };
        let bin = fs::read(&bin_path)
            .map_err(|e| TetherError::Io(format!("read `{}`: {e}", bin_path.display())))?;
        validate_elf32_arm_binary(&bin)?;
        let safety_toml = CameraHilProfile::builtin("ricoh_gr4")?
            .safety
            .to_toml_string();
        let audit = stage_sd_bundle(sd_dir, &bin, &safety_toml)?;
        let json = serde_json::to_string_pretty(&audit)
            .map_err(|e| TetherError::Protocol(format!("audit JSON: {e}")))?;
        println!("{json}");
        return Ok(());
    }

    if args.dr && !args.sim_backend {
        return Err(TetherError::InvalidArgument(
            "--dr requires explicit --sim-backend (never enabled silently on live transports)"
                .to_string(),
        ));
    }

    let tier = parse_tier(&args.tier)?;
    let mut svc = if args.sim_backend {
        AfCamdService::new_sim(tier, args.dr, args.seed)?
    } else {
        AfCamdService::new_live(tier)?
    };

    if args.self_check {
        let gr4n = build_reference_split_pupil_gr4n(args.seed)?;
        let payload = HotSwapPayload::new(HotSwapSlot::Model, "gr4n_v1", gr4n.as_slice().to_vec());
        let swap = svc.hot_swap(&payload)?;
        let bench = svc.bench_model(&BenchRequest {
            warmup_iters: 2,
            measure_iters: 16,
            input_seed: args.seed,
        })?;
        let reverted = svc.revert_to_stock()?;
        let report = serde_json::json!({
            "arch": std::env::consts::ARCH,
            "tier": tier,
            "hot_swap": swap,
            "bench": bench,
            "reverted_slot": reverted.active_slot,
            "flash_write_count": reverted.flash_write_count,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&report)
                .map_err(|e| TetherError::Protocol(format!("JSON: {e}")))?
        );
        return Ok(());
    }

    if let Some(serial_path) = &args.serial {
        // Hard zero-flash boundary guard: refuse any `/dev/mtd*` or `/dev/mmcblk0*` path!
        assert_zero_flash_path(serial_path)?;
        let mut rx = OpenOptions::new()
            .read(true)
            .open(serial_path)
            .map_err(|e| TetherError::Io(format!("open `{}`: {e}", serial_path.display())))?;
        let mut tx = OpenOptions::new()
            .write(true)
            .open(serial_path)
            .map_err(|e| TetherError::Io(format!("open `{}`: {e}", serial_path.display())))?;
        let mut server = RpcServer::new(svc);
        let _ = server.serve_until_eof(&mut rx, &mut tx)?;
        return Ok(());
    }

    if let Some(sock_path) = &args.unix {
        assert_zero_flash_path(sock_path)?;
        #[cfg(unix)]
        {
            let _ = fs::remove_file(sock_path);
            let listener = std::os::unix::net::UnixListener::bind(sock_path)
                .map_err(|e| TetherError::Io(format!("bind `{}`: {e}", sock_path.display())))?;
            let (mut stream, _) = listener
                .accept()
                .map_err(|e| TetherError::Io(format!("accept `{}`: {e}", sock_path.display())))?;
            stream
                .set_read_timeout(Some(WATCHDOG_POLL_INTERVAL))
                .map_err(|e| TetherError::Io(format!("set_read_timeout: {e}")))?;
            let mut tx = stream
                .try_clone()
                .map_err(|e| TetherError::Io(format!("clone unix stream: {e}")))?;
            let mut server = RpcServer::new(svc);
            let res = server.serve_until_eof(&mut stream, &mut tx);
            let _ = fs::remove_file(sock_path);
            let _ = res?;
            return Ok(());
        }
        #[cfg(not(unix))]
        {
            return Err(TetherError::InvalidArgument(
                "--unix requires a Unix target".to_string(),
            ));
        }
    }

    if args.stdio {
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut rx = stdin.lock();
        let mut tx = stdout.lock();
        let mut server = RpcServer::new(svc);
        let _ = server.serve_until_eof(&mut rx, &mut tx)?;
        return Ok(());
    }

    Err(TetherError::InvalidArgument(
        "specify one of --stdio, --serial <dev>, --unix <sock>, --self-check, --stage-sd <dir>, --emit-ref-gr4n <path>, or --print-manifest".to_string(),
    ))
}
