//! `gr-af-data` CLI: `{fetch,dedup,build,verify,clean,run}`.

use clap::{Args, Parser, Subcommand};
use gr_af_data::build::{run_build, BuildOptions};
use gr_af_data::camera::{CameraProfile, DEFAULT_CAMERA_ID};
use gr_af_data::config::SourceRegistry;
use gr_af_data::cross_zone::{run_inner_phase, InnerPhaseOptions};
use gr_af_data::dedup::{run_dedup, DedupOptions};
use gr_af_data::disk::{dir_size_bytes, remove_stale_parts};
use gr_af_data::error::{DataError, DataResult};
use gr_af_data::fetch::{run_fetch, FetchOptions};
use gr_af_data::report::PipelineReport;
use gr_af_data::shard::ShardVersion;
use gr_af_data::verify::{run_verify, VerifyOptions};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser, Debug)]
#[command(
    name = "gr-af-data",
    about = "Fault-tolerant, camera-agnostic raw-to-final autofocus dataset pipeline"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args, Debug, Clone)]
struct CommonArgs {
    /// Working/output directory for ephemeral raw, canonical, and final shards.
    #[arg(long, visible_alias = "out-dir")]
    work_dir: PathBuf,

    /// Declarative source registry TOML.
    #[arg(long, default_value = "af/data/sources.toml")]
    registry: PathBuf,

    /// Label-free benchmark leakage fence JSON.
    #[arg(long, default_value = "af/data/bench_leakage_fence.json")]
    fence: PathBuf,

    /// Benchmark manifest JSON (metadata only; cached pixels are never read).
    #[arg(long, default_value = "data/manifest.json")]
    bench_manifest: PathBuf,

    /// Sensor noise calibration JSON.
    #[arg(long, default_value = "data/sensor_noise_calibration.json")]
    calibration: PathBuf,

    /// Built-in camera profile name or path to a custom camera TOML.
    #[arg(long, default_value = DEFAULT_CAMERA_ID)]
    camera: String,

    /// Comma-separated subset of source IDs to process (default: all enabled).
    #[arg(long, value_delimiter = ',')]
    sources: Vec<String>,

    /// Local drop-in directory mapping `<source_id>=<path>` (repeatable).
    #[arg(long = "local-dir")]
    local_dirs: Vec<String>,

    /// Minimum free disk percentage safety floor.
    #[arg(long, default_value_t = 20.0)]
    min_free_pct: f64,

    /// Fail closed on any operational/data skip or fault.
    #[arg(long)]
    strict: bool,

    /// Permit exiting 0 when 0 usable items are produced.
    #[arg(long)]
    allow_empty: bool,

    /// Optional Rayon worker thread cap.
    #[arg(long)]
    threads: Option<usize>,
}

#[derive(Args, Debug, Clone)]
struct FetchArgs {
    #[arg(long)]
    offline: bool,
    #[arg(long, default_value_t = 8)]
    concurrency: usize,
    #[arg(long, default_value_t = 3)]
    max_retries: u32,
    #[arg(long, default_value_t = 20)]
    connect_timeout_s: u64,
    #[arg(long, default_value_t = 60)]
    read_timeout_s: u64,
    #[arg(long)]
    max_artifacts_per_source: Option<usize>,
}

#[derive(Args, Debug, Clone)]
struct DedupArgs {
    #[arg(long, default_value_t = 384)]
    max_canon_side: usize,
    #[arg(long, default_value_t = 1024)]
    bundle_size: usize,
    #[arg(long)]
    max_frames_per_source: Option<usize>,
    /// Optional Python interpreter for `decode_raw.py` (`.ARW`/`.RAF`/`.CR2`).
    #[arg(long)]
    raw_python: Option<PathBuf>,
    /// Optional `decode_raw.py` helper script path.
    #[arg(long, default_value = "af/data/tools/decode_raw.py")]
    raw_script: PathBuf,
    /// Optional peer `dedup_index.jsonl` to exclude (SHA-256, Flickr photo ID,
    /// and exact `(dhash64, phash64)`) for cross-host dedup (repeatable).
    #[arg(long = "exclude-index")]
    exclude_indexes: Vec<PathBuf>,
    /// Delete staged `raw/<source>` downloads once canonical bundles/shards finalize.
    #[arg(long)]
    purge_raw: bool,
}

#[derive(Args, Debug, Clone)]
struct BuildArgs {
    #[arg(long, default_value_t = 20_261_225)]
    seed: u64,
    #[arg(long, default_value_t = 1)]
    scenenet_per_image: usize,
    #[arg(long, default_value_t = 2)]
    split_pupil_per_image: usize,
    #[arg(long, default_value_t = 1)]
    defocus2_per_image: usize,
    #[arg(long, default_value_t = 1)]
    defocus3_per_image: usize,
    #[arg(long, default_value = "")]
    shard_prefix: String,
    /// Output shard format version: `1` (`AFDSHD01`, default) or `2` (`AFDSHD02`
    /// superset with native-res linear DfD ROI, `4x4` 4-octave sub-tile grid,
    /// `K <= 8` dark phase stack, and 2-step paired phase strips).
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=2))]
    shard_version: u8,
    /// Delete each `canonical/*.afdc` bundle right after its shards finalize.
    #[arg(long)]
    purge_canonical: bool,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Download upstream raw artifacts (resumable, mirror fallback, fault-tolerant).
    Fetch {
        #[command(flatten)]
        common: CommonArgs,
        #[command(flatten)]
        fetch: FetchArgs,
    },
    /// Stream, SPDX-filter, decode, leakage-gate, split 95/5, and bundle canonical images.
    Dedup {
        #[command(flatten)]
        common: CommonArgs,
        #[command(flatten)]
        dedup: DedupArgs,
    },
    /// Render forward-optics `AFDSHD01` sensor shards for `--camera <profile>`.
    Build {
        #[command(flatten)]
        common: CommonArgs,
        #[command(flatten)]
        build: BuildArgs,
        #[arg(long)]
        purge_raw: bool,
    },
    /// Re-verify SHA-256, SPDX, zero leakage, zero cross-split overlap, and physics bounds.
    Verify {
        #[command(flatten)]
        common: CommonArgs,
        #[arg(long)]
        allow_missing_shards: bool,
    },
    /// Remove staged raw downloads, stale `.part` files, and optionally canonical/shards.
    Clean {
        #[arg(long, visible_alias = "out-dir")]
        work_dir: PathBuf,
        #[arg(long)]
        raw: bool,
        #[arg(long)]
        canonical: bool,
        #[arg(long)]
        teachers: bool,
        #[arg(long)]
        shards: bool,
        #[arg(long)]
        all: bool,
    },
    /// Render strictly causal inner-PDAF split-pupil anchor observations (`AFDCZP01`)
    /// from `canonical/*.afdc` bundles for phase-blind outer-zone ROIs.
    InnerPhase {
        #[arg(long)]
        work_dir: PathBuf,
        #[arg(long, default_value = "data/sensor_noise_calibration.json")]
        calibration: PathBuf,
        #[arg(long, default_value = DEFAULT_CAMERA_ID)]
        camera: String,
        #[arg(long)]
        requests: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Optional `x0,y0,x1,y1` PDAF coverage box override (e.g. narrower partial-PDAF test).
        #[arg(long, value_delimiter = ',')]
        pdaf_box: Option<Vec<f64>>,
        #[arg(long, default_value_t = 20_261_225)]
        seed: u64,
        /// Causal stationary dark-frame stack count (`1..=8`) applied at `EV <= -2`.
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=8))]
        stack_n_dark: u8,
        /// Disable domain-randomized plant tolerances (nominal optics/noise only).
        #[arg(long)]
        nominal: bool,
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Run `fetch -> dedup -> build -> verify` end-to-end.
    Run {
        #[command(flatten)]
        common: CommonArgs,
        #[command(flatten)]
        fetch: FetchArgs,
        #[command(flatten)]
        dedup: DedupArgs,
        #[command(flatten)]
        build: BuildArgs,
    },
}

fn parse_local_dirs(items: &[String]) -> DataResult<BTreeMap<String, PathBuf>> {
    let mut map = BTreeMap::new();
    for item in items {
        let (k, v) = match item.split_once('=') {
            Some(pair) => pair,
            // Bare `--local-dir <path>` (e.g. from `af/scripts/fetch_data.sh`)
            // maps to the built-in `local_custom` drop-in source.
            None => ("local_custom", item.as_str()),
        };
        if k.trim().is_empty() || v.trim().is_empty() {
            return Err(DataError::InvalidConfig {
                path: PathBuf::from("--local-dir"),
                reason: format!("empty key or path in `{item}`"),
            });
        }
        map.insert(k.trim().to_string(), PathBuf::from(v.trim()));
    }
    Ok(map)
}

fn normalize_common(mut c: CommonArgs) -> CommonArgs {
    // Allow `--sources path/to/sources.toml` as shorthand for `--registry`
    // (matches `af/scripts/fetch_data.sh`).
    if c.sources.len() == 1 && c.sources[0].ends_with(".toml") {
        c.registry = PathBuf::from(c.sources.remove(0));
    }
    c
}

fn init_threads(threads: Option<usize>) {
    if let Some(n) = threads {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(n.max(1))
            .build_global();
    }
}

fn make_fetch_opts(c: &CommonArgs, f: &FetchArgs, ld: BTreeMap<String, PathBuf>) -> FetchOptions {
    let mut o = FetchOptions::new(c.work_dir.clone());
    o.sources_filter = c.sources.clone();
    o.local_dirs = ld;
    o.offline = f.offline;
    o.concurrency = f.concurrency;
    o.max_retries = f.max_retries;
    o.connect_timeout_s = f.connect_timeout_s;
    o.read_timeout_s = f.read_timeout_s;
    o.min_free_pct = c.min_free_pct;
    o.max_artifacts_per_source = f.max_artifacts_per_source;
    o.strict = c.strict;
    o.allow_empty = c.allow_empty;
    o
}

fn make_dedup_opts(c: &CommonArgs, d: &DedupArgs, ld: BTreeMap<String, PathBuf>) -> DedupOptions {
    let mut o = DedupOptions::new(
        c.work_dir.clone(),
        c.fence.clone(),
        c.bench_manifest.clone(),
    );
    o.sources_filter = c.sources.clone();
    o.local_dirs = ld;
    o.exclude_indexes = d.exclude_indexes.clone();
    o.max_canon_side = d.max_canon_side;
    o.bundle_size = d.bundle_size;
    o.max_frames_override = d.max_frames_per_source;
    o.raw_helper = d
        .raw_python
        .as_ref()
        .map(|py| (py.clone(), d.raw_script.clone()));
    o.min_free_pct = c.min_free_pct;
    o.purge_raw = d.purge_raw;
    o.strict = c.strict;
    o.allow_empty = c.allow_empty;
    o
}

fn make_build_opts(
    c: &CommonArgs,
    b: &BuildArgs,
    cam: CameraProfile,
    purge_raw: bool,
) -> BuildOptions {
    let mut o = BuildOptions::new(
        c.work_dir.clone(),
        c.fence.clone(),
        c.bench_manifest.clone(),
        c.calibration.clone(),
        cam,
    );
    o.sources_filter = c.sources.clone();
    o.seed = b.seed;
    o.scenenet_per_image = b.scenenet_per_image;
    o.split_pupil_per_image = b.split_pupil_per_image;
    o.defocus2_per_image = b.defocus2_per_image;
    o.defocus3_per_image = b.defocus3_per_image;
    o.shard_prefix = b.shard_prefix.clone();
    o.shard_version = if b.shard_version == 2 {
        ShardVersion::V2
    } else {
        ShardVersion::V1
    };
    o.min_free_pct = c.min_free_pct;
    o.purge_raw = purge_raw;
    o.purge_canonical = b.purge_canonical;
    o.strict = c.strict;
    o.allow_empty = c.allow_empty;
    o
}

fn run_cli(cli: Cli) -> DataResult<()> {
    match cli.cmd {
        Cmd::Fetch { common, fetch } => {
            let common = normalize_common(common);
            init_threads(common.threads);
            let cam = CameraProfile::resolve(&common.camera)?;
            let reg = SourceRegistry::load(&common.registry)?;
            let ld = parse_local_dirs(&common.local_dirs)?;
            let mut rep = PipelineReport::load_or_new(
                &common.work_dir.join("pipeline_report.json"),
                &cam.camera_id,
                reg.rejected_sources.len(),
            );
            let ready = run_fetch(
                &reg,
                &common.registry,
                &make_fetch_opts(&common, &fetch, ld),
                &mut rep,
            )?;
            println!("fetch ok: {ready} artifact(s) ready");
        }
        Cmd::Dedup { common, dedup } => {
            let common = normalize_common(common);
            init_threads(common.threads);
            let cam = CameraProfile::resolve(&common.camera)?;
            let reg = SourceRegistry::load(&common.registry)?;
            let ld = parse_local_dirs(&common.local_dirs)?;
            let mut rep = PipelineReport::load_or_new(
                &common.work_dir.join("pipeline_report.json"),
                &cam.camera_id,
                reg.rejected_sources.len(),
            );
            let n = run_dedup(
                &reg,
                &common.registry,
                &make_dedup_opts(&common, &dedup, ld),
                &mut rep,
            )?;
            println!("dedup ok: {n} unique image(s) indexed");
        }
        Cmd::Build {
            common,
            build,
            purge_raw,
        } => {
            let common = normalize_common(common);
            init_threads(common.threads);
            let cam = CameraProfile::resolve(&common.camera)?;
            let reg = SourceRegistry::load(&common.registry)?;
            let mut rep = PipelineReport::load_or_new(
                &common.work_dir.join("pipeline_report.json"),
                &cam.camera_id,
                reg.rejected_sources.len(),
            );
            let cm = run_build(&make_build_opts(&common, &build, cam, purge_raw), &mut rep)?;
            println!(
                "build ok: camera={} shards={} tuples={} bytes={}",
                cm.camera_id,
                cm.shards.len(),
                cm.total_tuples,
                cm.total_bytes
            );
        }
        Cmd::Verify {
            common,
            allow_missing_shards,
        } => {
            let common = normalize_common(common);
            init_threads(common.threads);
            let _ = SourceRegistry::load(&common.registry)?;
            let vr = run_verify(&VerifyOptions {
                work_dir: common.work_dir,
                fence_path: common.fence,
                manifest_path: common.bench_manifest,
                min_free_pct: common.min_free_pct,
                allow_empty: common.allow_empty,
                allow_missing_shards,
            })?;
            println!(
                "verify ok: camera={} images={} shards={}/{} tuples={} min_dhash={:?} min_phash={:?}",
                vr.camera_id,
                vr.indexed_images,
                vr.shards_verified,
                vr.shards_expected,
                vr.total_tuples_verified,
                vr.min_dhash_observed,
                vr.min_phash_observed
            );
        }
        Cmd::Clean {
            work_dir,
            raw,
            canonical,
            teachers,
            shards,
            all,
        } => {
            let clean_raw = all || raw || (!canonical && !teachers && !shards);
            let mut freed = 0u64;
            let parts = remove_stale_parts(&work_dir);
            for (flag, sub) in [
                (clean_raw, "raw"),
                (true, ".tmp_raw"),
                (all || canonical, "canonical"),
                (all || teachers, "teachers"),
                (all || shards, "shards"),
            ] {
                if flag {
                    let p = work_dir.join(sub);
                    if p.exists() {
                        freed += dir_size_bytes(&p);
                        fs::remove_dir_all(&p).map_err(|e| DataError::io(&p, e))?;
                    }
                }
            }
            for (flag, f) in [
                (all || canonical, "dedup_index.jsonl"),
                (all || shards, "corpus_manifest.json"),
                (all || canonical || shards, "verify_report.json"),
                (all, "pipeline_report.json"),
            ] {
                if flag {
                    let p = work_dir.join(f);
                    if p.is_file() {
                        freed += fs::metadata(&p).map_or(0, |m| m.len());
                        fs::remove_file(&p).map_err(|e| DataError::io(&p, e))?;
                    }
                }
            }
            println!("clean ok: removed {parts} .part file(s), freed {freed} bytes");
        }
        Cmd::InnerPhase {
            work_dir,
            calibration,
            camera,
            requests,
            out,
            pdaf_box,
            seed,
            stack_n_dark,
            nominal,
            threads,
        } => {
            init_threads(threads);
            let cam = CameraProfile::resolve(&camera)?;
            let pdaf_box_override = match pdaf_box {
                None => None,
                Some(v) if v.len() == 4 => Some([v[0], v[1], v[2], v[3]]),
                Some(v) => {
                    return Err(DataError::InvalidConfig {
                        path: PathBuf::from("--pdaf-box"),
                        reason: format!("expected 4 comma-separated floats, got {}", v.len()),
                    });
                }
            };
            let sum = run_inner_phase(&InnerPhaseOptions {
                work_dir,
                calibration_path: calibration,
                requests_path: requests,
                out_path: out,
                camera: cam,
                pdaf_box_override,
                seed,
                stack_n_dark,
                domain_randomize: !nominal,
            })?;
            println!(
                "inner-phase ok: rows={} matched={} valid_anchors={} bytes={} sha256={}",
                sum.num_rows, sum.num_matched, sum.num_valid_anchors, sum.out_bytes, sum.out_sha256
            );
        }
        Cmd::Run {
            common,
            fetch,
            dedup,
            build,
        } => {
            let common = normalize_common(common);
            init_threads(common.threads);
            let cam = CameraProfile::resolve(&common.camera)?;
            let reg = SourceRegistry::load(&common.registry)?;
            let ld = parse_local_dirs(&common.local_dirs)?;
            let mut rep = PipelineReport::load_or_new(
                &common.work_dir.join("pipeline_report.json"),
                &cam.camera_id,
                reg.rejected_sources.len(),
            );
            let ready = run_fetch(
                &reg,
                &common.registry,
                &make_fetch_opts(&common, &fetch, ld.clone()),
                &mut rep,
            )?;
            let indexed = run_dedup(
                &reg,
                &common.registry,
                &make_dedup_opts(&common, &dedup, ld),
                &mut rep,
            )?;
            let cm = run_build(
                &make_build_opts(&common, &build, cam, dedup.purge_raw),
                &mut rep,
            )?;
            let vr = run_verify(&VerifyOptions {
                work_dir: common.work_dir,
                fence_path: common.fence,
                manifest_path: common.bench_manifest,
                min_free_pct: common.min_free_pct,
                allow_empty: common.allow_empty,
                allow_missing_shards: false,
            })?;
            println!(
                "run ok: camera={} ready={ready} images={indexed} shards={} tuples={} min_dhash={:?} min_phash={:?}",
                cm.camera_id,
                cm.shards.len(),
                cm.total_tuples,
                vr.min_dhash_observed,
                vr.min_phash_observed
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run_cli(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("gr-af-data error: {e}");
            ExitCode::FAILURE
        }
    }
}
