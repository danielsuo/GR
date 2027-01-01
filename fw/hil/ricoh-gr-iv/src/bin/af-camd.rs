#![deny(unsafe_code)]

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

    /// Run the advisory Core 3 Tier-B `PersonHead-Nano` Q7 H11 IPC loop
    /// (gated on `0x50AC_1000` `"G4LX"` + `b31|b0` and `kCore3TxFlagWakeDemand`).
    #[arg(long, default_value_t = false)]
    tier_b: bool,

    /// Path to the `PersonHead-Nano` `.q7` weights file for `--tier-b`.
    #[arg(long)]
    weights: Option<PathBuf>,

    /// Optional 8 KiB shared-memory file backing `0x50AC_0000` (page 0) and
    /// `0x50AC_1000` (page 1) for `--tier-b` QEMU/CI verification (defaults to `/dev/mem`).
    #[arg(long)]
    shm_ipc: Option<PathBuf>,

    /// Optional file backing a validated `IMAGE1` `SmallYcc` UYVY slot for `--tier-b`
    /// when `--shm-ipc` is set (mapped starting at `0x5D8A_0000`).
    #[arg(long)]
    shm_ycc: Option<PathBuf>,

    /// Optional bounded runtime in milliseconds for `--tier-b` (0 = run forever).
    #[arg(long, default_value_t = 0)]
    max_runtime_ms: u64,

    /// Optional maximum inference count for `--tier-b` (0 = unlimited).
    #[arg(long, default_value_t = 0)]
    max_inferences: u64,

    /// Exit immediately with status 0 if `G4LX` (`0x50AC_1000`) is disabled.
    #[arg(long, default_value_t = false)]
    exit_if_disabled: bool,

    /// Idle sleep interval in milliseconds when `wake_demand == 0` or `G4LX` is off.
    #[arg(long, default_value_t = 100)]
    idle_sleep_ms: u64,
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

    if args.tier_b {
        return run_tier_b_cli(&args);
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
        "specify one of --stdio, --serial <dev>, --unix <sock>, --tier-b, --self-check, --stage-sd <dir>, --emit-ref-gr4n <path>, or --print-manifest".to_string(),
    ))
}

#[cfg(not(target_os = "linux"))]
fn run_tier_b_cli(_args: &Args) -> Result<(), TetherError> {
    Err(TetherError::InvalidArgument(
        "--tier-b requires Linux (Core 3 armv7l or qemu-arm)".to_string(),
    ))
}

#[cfg(target_os = "linux")]
fn run_tier_b_cli(args: &Args) -> Result<(), TetherError> {
    use gr_fw_hil_ricoh_gr4::tier_b::{g4lx_af_enabled, run_tier_b_loop, TierBConfig, TierBStats};
    use std::sync::Arc;

    let weights_path = args.weights.as_ref().ok_or_else(|| {
        TetherError::InvalidArgument("--tier-b requires --weights <person_head_nano.q7>".into())
    })?;
    assert_zero_flash_path(weights_path)?;

    let shm_pair = match (&args.shm_ipc, &args.shm_ycc) {
        (Some(ipc), Some(ycc)) => {
            assert_zero_flash_path(ipc)?;
            assert_zero_flash_path(ycc)?;
            Some((ipc.as_path(), ycc.as_path()))
        }
        (None, None) => None,
        _ => {
            return Err(TetherError::InvalidArgument(
                "--shm-ipc and --shm-ycc must be passed together".into(),
            ));
        }
    };

    // Fail-closed read-only 4 KiB G4LX gate check FIRST when `--exit-if-disabled`
    // is set — before reading `.q7` weights, opening `/dev/mem` `O_RDWR`,
    // allocating inference arenas, or spawning any thread.
    if args.exit_if_disabled {
        let (magic, flags, inv_flags) = match shm_pair {
            Some((ipc, _)) => devmem_bus::probe_g4lx_shm_ro(ipc)?,
            None => devmem_bus::probe_g4lx_devmem_ro()?,
        };
        if !g4lx_af_enabled(magic, flags, inv_flags) {
            let json = serde_json::to_string_pretty(&TierBStats::default())
                .map_err(|e| TetherError::Protocol(format!("tier-b stats JSON: {e}")))?;
            println!("{json}");
            return Ok(());
        }
    }

    let q7_bytes = fs::read(weights_path)
        .map_err(|e| TetherError::Io(format!("read `{}`: {e}", weights_path.display())))?;

    let bus = match shm_pair {
        Some((ipc, ycc)) => devmem_bus::MmapIpcBus::open_shm(ipc, ycc)?,
        None => devmem_bus::MmapIpcBus::open_devmem()?,
    };

    let cfg = TierBConfig {
        idle_sleep: Duration::from_millis(args.idle_sleep_ms.max(1)),
        max_runtime: (args.max_runtime_ms > 0).then(|| Duration::from_millis(args.max_runtime_ms)),
        max_inferences: (args.max_inferences > 0).then_some(args.max_inferences),
        exit_if_disabled: args.exit_if_disabled,
        ..TierBConfig::default()
    };
    let stats = run_tier_b_loop(Arc::new(bus), &q7_bytes, cfg)?;
    let json = serde_json::to_string_pretty(&stats)
        .map_err(|e| TetherError::Protocol(format!("tier-b stats JSON: {e}")))?;
    println!("{json}");
    Ok(())
}

/// Minimal `O_SYNC` `mmap` bus for Core 3 Linux `/dev/mem` (`0x50AC_0000` RW,
/// `0x50AC_1000` RO, validated `IMAGE1` `SmallYcc` RO) and `--shm-ipc` QEMU tests.
/// Uses strictly 32-bit aligned `read_volatile`/`write_volatile` + `dmb sy`/`dsb sy`
/// (zero `LDREX/STREX`, zero unaligned accesses, zero PL0 `CNTPCT`).
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
mod devmem_bus {
    use std::fs::{File, OpenOptions};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::{FileExt, OpenOptionsExt};
    use std::path::Path;
    use std::ptr::{self, NonNull};

    use gr_af_hil::TetherError;
    use gr_fw_hil_ricoh_gr4::manifest::GR4_V121_IMAGE1_BASE_PA;
    use gr_fw_hil_ricoh_gr4::tier_b::{
        is_valid_image1_ycc, TierBIpcBus, GR4_LINUX_IPC_PAGE_VA, H11_IPC_PAGE_BYTES, H11_TX_BASE_VA,
    };

    const PAGE_SIZE: usize = 4096;
    const IPC_WORDS: usize = H11_IPC_PAGE_BYTES / 4;

    struct MappedRegion {
        ptr: NonNull<u8>,
        len: usize,
    }

    impl MappedRegion {
        fn map(
            file: &File,
            offset: u64,
            len: usize,
            prot: libc::c_int,
        ) -> Result<Self, TetherError> {
            let off = libc::off_t::try_from(offset).map_err(|_| {
                TetherError::InvalidArgument(format!("mmap offset out of range: {offset:#x}"))
            })?;
            // SAFETY: `file` is a valid open fd, `len > 0`, `offset` is page-aligned,
            // and `MAP_SHARED` returns either `MAP_FAILED` or a page-aligned mapping
            // owned exclusively by this `MappedRegion` until `Drop::munmap`.
            let raw = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    len,
                    prot,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    off,
                )
            };
            if raw == libc::MAP_FAILED {
                return Err(TetherError::Io(format!(
                    "mmap(off={offset:#x}, len={len:#x}): {}",
                    std::io::Error::last_os_error()
                )));
            }
            let ptr = NonNull::new(raw.cast::<u8>())
                .ok_or_else(|| TetherError::Io("mmap returned null".into()))?;
            Ok(Self { ptr, len })
        }
    }

    impl Drop for MappedRegion {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` and `self.len` come from a successful `libc::mmap`.
            unsafe {
                let _ = libc::munmap(self.ptr.as_ptr().cast::<libc::c_void>(), self.len);
            }
        }
    }

    enum YccSource {
        DevMem(File),
        ShmFile(File),
    }

    pub struct MmapIpcBus {
        ipc: MappedRegion,
        g4lx: MappedRegion,
        ycc: YccSource,
    }

    // SAFETY: All accesses to `ipc` and `g4lx` are single-word 32-bit aligned
    // volatile loads/stores on disjoint producer slots (`slot[0..31]` on the
    // inference thread, `slot[32]` `hb_seq` on the heartbeat thread, `g4lx`
    // read-only) ordered by explicit `dmb sy`/`dsb sy` barriers; `ycc` uses
    // position-independent `mmap` or `pread` (`FileExt::read_exact_at`).
    unsafe impl Send for MmapIpcBus {}
    unsafe impl Sync for MmapIpcBus {}

    fn dmb_sy_barrier() {
        #[cfg(target_arch = "arm")]
        // SAFETY: `dmb sy` is an unprivileged ARMv7 full-system memory barrier.
        unsafe {
            core::arch::asm!("dmb sy", options(nostack, preserves_flags));
        }
        #[cfg(not(target_arch = "arm"))]
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }

    fn read_g4lx_region(g4lx: &MappedRegion) -> (u32, u32, u32) {
        let base = g4lx.ptr.as_ptr().cast::<u32>();
        // SAFETY: `g4lx.ptr` is page-aligned (4 KiB, PROT_READ); words 0..=2 are in bounds.
        let magic = unsafe { ptr::read_volatile(base) };
        dmb_sy_barrier();
        let flags = unsafe { ptr::read_volatile(base.add(1)) };
        dmb_sy_barrier();
        let inv_flags = unsafe { ptr::read_volatile(base.add(2)) };
        (magic, flags, inv_flags)
    }

    /// Opens `/dev/mem` strictly `O_RDONLY | O_SYNC` and maps only the 4 KiB
    /// `G4LX` gate page (`0x50AC_1000`, `PROT_READ`) to read `(magic, flags, inv_flags)`.
    pub fn probe_g4lx_devmem_ro() -> Result<(u32, u32, u32), TetherError> {
        let ro = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_SYNC)
            .open("/dev/mem")
            .map_err(|e| TetherError::Io(format!("open /dev/mem O_RDONLY|O_SYNC: {e}")))?;
        let g4lx = MappedRegion::map(
            &ro,
            u64::from(GR4_LINUX_IPC_PAGE_VA),
            PAGE_SIZE,
            libc::PROT_READ,
        )?;
        Ok(read_g4lx_region(&g4lx))
    }

    /// Opens `--shm-ipc` strictly `O_RDONLY` and maps only the 4 KiB `G4LX`
    /// gate page (`offset = 0x1000`, `PROT_READ`) to read `(magic, flags, inv_flags)`.
    pub fn probe_g4lx_shm_ro(ipc_path: &Path) -> Result<(u32, u32, u32), TetherError> {
        let ro = File::open(ipc_path)
            .map_err(|e| TetherError::Io(format!("open `{}`: {e}", ipc_path.display())))?;
        let meta = ro
            .metadata()
            .map_err(|e| TetherError::Io(format!("stat `{}`: {e}", ipc_path.display())))?;
        if meta.len() < (H11_IPC_PAGE_BYTES + PAGE_SIZE) as u64 {
            return Err(TetherError::InvalidArgument(format!(
                "--shm-ipc `{}` must be >= {} bytes (got {})",
                ipc_path.display(),
                H11_IPC_PAGE_BYTES + PAGE_SIZE,
                meta.len()
            )));
        }
        let g4lx = MappedRegion::map(&ro, H11_IPC_PAGE_BYTES as u64, PAGE_SIZE, libc::PROT_READ)?;
        Ok(read_g4lx_region(&g4lx))
    }

    impl MmapIpcBus {
        pub fn open_devmem() -> Result<Self, TetherError> {
            let rw = OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(libc::O_SYNC)
                .open("/dev/mem")
                .map_err(|e| TetherError::Io(format!("open /dev/mem O_RDWR|O_SYNC: {e}")))?;
            let ro = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_SYNC)
                .open("/dev/mem")
                .map_err(|e| TetherError::Io(format!("open /dev/mem O_RDONLY|O_SYNC: {e}")))?;
            let ipc = MappedRegion::map(
                &rw,
                u64::from(H11_TX_BASE_VA),
                H11_IPC_PAGE_BYTES,
                libc::PROT_READ | libc::PROT_WRITE,
            )?;
            let g4lx = MappedRegion::map(
                &ro,
                u64::from(GR4_LINUX_IPC_PAGE_VA),
                PAGE_SIZE,
                libc::PROT_READ,
            )?;
            Ok(Self {
                ipc,
                g4lx,
                ycc: YccSource::DevMem(ro),
            })
        }

        pub fn open_shm(ipc_path: &Path, ycc_path: &Path) -> Result<Self, TetherError> {
            let rw = OpenOptions::new()
                .read(true)
                .write(true)
                .open(ipc_path)
                .map_err(|e| TetherError::Io(format!("open `{}`: {e}", ipc_path.display())))?;
            let meta = rw
                .metadata()
                .map_err(|e| TetherError::Io(format!("stat `{}`: {e}", ipc_path.display())))?;
            if meta.len() < (H11_IPC_PAGE_BYTES + PAGE_SIZE) as u64 {
                return Err(TetherError::InvalidArgument(format!(
                    "--shm-ipc `{}` must be >= {} bytes (got {})",
                    ipc_path.display(),
                    H11_IPC_PAGE_BYTES + PAGE_SIZE,
                    meta.len()
                )));
            }
            let ycc_file = File::open(ycc_path)
                .map_err(|e| TetherError::Io(format!("open `{}`: {e}", ycc_path.display())))?;
            let ipc = MappedRegion::map(
                &rw,
                0,
                H11_IPC_PAGE_BYTES,
                libc::PROT_READ | libc::PROT_WRITE,
            )?;
            let g4lx =
                MappedRegion::map(&rw, H11_IPC_PAGE_BYTES as u64, PAGE_SIZE, libc::PROT_READ)?;
            Ok(Self {
                ipc,
                g4lx,
                ycc: YccSource::ShmFile(ycc_file),
            })
        }
    }

    impl TierBIpcBus for MmapIpcBus {
        fn read_ipc_u32(&self, word_idx: usize) -> u32 {
            assert!(word_idx < IPC_WORDS, "IPC word index OOB: {word_idx}");
            // SAFETY: `ipc.ptr` is page-aligned (4 KiB) and `word_idx < 1024`.
            unsafe { ptr::read_volatile(self.ipc.ptr.as_ptr().cast::<u32>().add(word_idx)) }
        }

        fn write_ipc_u32(&self, word_idx: usize, val: u32) {
            assert!(word_idx < IPC_WORDS, "IPC word index OOB: {word_idx}");
            // SAFETY: `ipc.ptr` is page-aligned (4 KiB, PROT_WRITE) and `word_idx < 1024`.
            unsafe {
                ptr::write_volatile(self.ipc.ptr.as_ptr().cast::<u32>().add(word_idx), val);
            }
        }

        fn read_g4lx_gate(&self) -> (u32, u32, u32) {
            read_g4lx_region(&self.g4lx)
        }

        fn dmb_sy(&self) {
            dmb_sy_barrier();
        }

        fn dsb_sy(&self) {
            #[cfg(target_arch = "arm")]
            // SAFETY: `dsb sy` is an unprivileged ARMv7 full-system data sync barrier.
            unsafe {
                core::arch::asm!("dsb sy", options(nostack, preserves_flags));
            }
            #[cfg(not(target_arch = "arm"))]
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        }

        fn read_small_ycc(&self, ycc_pa: u32, dst: &mut [u8]) -> Result<(), TetherError> {
            if !is_valid_image1_ycc(ycc_pa, dst.len()) || (ycc_pa & 3) != 0 {
                return Err(TetherError::InvalidArgument(format!(
                    "rejected SmallYcc PA {ycc_pa:#x} len={}",
                    dst.len()
                )));
            }
            match &self.ycc {
                YccSource::ShmFile(f) => {
                    let rel = u64::from(ycc_pa - GR4_V121_IMAGE1_BASE_PA);
                    f.read_exact_at(dst, rel)
                        .map_err(|e| TetherError::Io(format!("read shm_ycc @ {rel:#x}: {e}")))
                }
                YccSource::DevMem(ro) => {
                    let page_mask = (PAGE_SIZE - 1) as u32;
                    let page_off = (ycc_pa & page_mask) as usize;
                    let map_base = u64::from(ycc_pa & !page_mask);
                    let map_len = (page_off + dst.len()).div_ceil(PAGE_SIZE) * PAGE_SIZE;
                    let reg = MappedRegion::map(ro, map_base, map_len, libc::PROT_READ)?;
                    let src_u32 = reg.ptr.as_ptr().cast::<u32>();
                    let start_word = page_off / 4;
                    let full_words = dst.len() / 4;
                    for i in 0..full_words {
                        // SAFETY: `ycc_pa` is 4-B aligned and `(start_word + i + 1) * 4 <= map_len`.
                        let w = unsafe { ptr::read_volatile(src_u32.add(start_word + i)) };
                        dst[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                    }
                    let tail = dst.len() % 4;
                    if tail != 0 {
                        // SAFETY: `map_len` is a multiple of 4096 and `page_off + dst.len() <= map_len`.
                        let w = unsafe { ptr::read_volatile(src_u32.add(start_word + full_words)) };
                        dst[full_words * 4..].copy_from_slice(&w.to_le_bytes()[..tail]);
                    }
                    Ok(())
                }
            }
        }

        fn boost_heartbeat_thread(&self) {
            // SAFETY: `libc::sched_param` is a plain C integer/timespec struct (musl
            // includes sporadic-server fields omitted on glibc), so zero-init is valid.
            // Best-effort `SCHED_FIFO` on the calling thread (`pid = 0`) returns `-1`
            // (`EPERM`) harmlessly when unprivileged (e.g. `qemu-arm`).
            unsafe {
                let mut param: libc::sched_param = std::mem::zeroed();
                param.sched_priority = 10;
                let _ = libc::sched_setscheduler(0, libc::SCHED_FIFO, &param);
            }
        }
    }
}
