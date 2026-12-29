//! Fault-tolerant HTTP/HTTPS fetcher built on `ureq` + `rustls` (zero raw
//! socket plumbing, zero external subprocess shell-outs).
//!
//! Features:
//! - Bounded retries with exponential backoff (and capped `Retry-After` on 429/503)
//! - Ordered fallback mirrors per artifact
//! - HTTP `Range: bytes=<n>-` resume on `.part` files (handles `206`, `200` reset, `416`)
//! - Atomic `.part` -> final rename and optional SHA-256 verification
//! - Dynamic catalog expansion (`PolyHavenHdris`, `HfTreePgm`)
//! - `--local-dir` drop-ins and `--offline` mode
//! - `--min-free-pct` disk headroom guard before and during downloads
//! - Never panics or aborts on unavailable URLs; logs typed [`SkipReason`] counts

use crate::config::{ArtifactSpec, DynamicCatalog, SourceRegistry, SourceSpec};
use crate::disk::{check_disk_headroom, part_path, query_disk_stats, sha256_file};
use crate::error::{DataError, DataResult};
use crate::report::{PipelineReport, SkipEvent};
use crate::types::SkipReason;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

const USER_AGENT: &str = "gr-af-data/0.1 (+https://github.com/libimg/camera)";
const DISK_CHECK_INTERVAL_BYTES: u64 = 256 * 1024 * 1024;
const MAX_CATALOG_BYTES: u64 = 32 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct FetchOptions {
    pub work_dir: PathBuf,
    pub sources_filter: Vec<String>,
    pub local_dirs: BTreeMap<String, PathBuf>,
    pub offline: bool,
    pub concurrency: usize,
    pub max_retries: u32,
    pub base_backoff_ms: u64,
    pub max_backoff_ms: u64,
    pub connect_timeout_s: u64,
    pub read_timeout_s: u64,
    /// Optional total body-transfer timeout in seconds per HTTP request
    /// (separate from `read_timeout_s` so multi-GB archives do not time out at
    /// 60 s; progress-making interrupts resume via HTTP `Range`).
    pub body_timeout_s: Option<u64>,
    pub min_free_pct: f64,
    pub max_artifacts_per_source: Option<usize>,
    pub strict: bool,
    pub allow_empty: bool,
}

impl FetchOptions {
    pub fn new(work_dir: PathBuf) -> Self {
        Self {
            work_dir,
            sources_filter: Vec::new(),
            local_dirs: BTreeMap::new(),
            offline: false,
            concurrency: 8,
            max_retries: 3,
            base_backoff_ms: 500,
            max_backoff_ms: 15_000,
            connect_timeout_s: 20,
            read_timeout_s: 60,
            body_timeout_s: Some(14_400),
            min_free_pct: 20.0,
            max_artifacts_per_source: None,
            strict: false,
            allow_empty: false,
        }
    }
}

#[derive(Debug, Clone)]
pub enum ArtifactOutcome {
    AlreadyPresent {
        bytes: u64,
    },
    Downloaded {
        bytes_written: u64,
        resumed: bool,
        from_mirror: bool,
    },
    Skipped {
        reason: SkipReason,
        detail: String,
    },
}

fn build_agent(opts: &FetchOptions) -> ureq::Agent {
    let cfg = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .user_agent(USER_AGENT)
        .timeout_connect(Some(Duration::from_secs(opts.connect_timeout_s.max(1))))
        .timeout_recv_response(Some(Duration::from_secs(opts.read_timeout_s.max(1))))
        .timeout_recv_body(opts.body_timeout_s.map(|s| Duration::from_secs(s.max(1))))
        .max_redirects(10)
        .build();
    cfg.into()
}

fn classify_ureq_err(err: &ureq::Error) -> (SkipReason, bool, String) {
    match err {
        ureq::Error::Timeout(_) => (SkipReason::HttpTimeout, true, err.to_string()),
        ureq::Error::Io(ioe) => {
            if matches!(
                ioe.kind(),
                std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
            ) {
                (SkipReason::HttpTimeout, true, ioe.to_string())
            } else {
                (SkipReason::NetworkError, true, ioe.to_string())
            }
        }
        _ => (SkipReason::NetworkError, true, err.to_string()),
    }
}

fn classify_status(status: u16) -> (SkipReason, bool) {
    match status {
        404 => (SkipReason::HttpNotFound, false),
        410 => (SkipReason::HttpGone, false),
        401 | 403 => (SkipReason::HttpForbidden, false),
        408 => (SkipReason::HttpTimeout, true),
        429 => (SkipReason::HttpRateLimited, true),
        500..=599 => (SkipReason::HttpServerError, true),
        _ => (SkipReason::HttpClientError, false),
    }
}

fn backoff_duration(opts: &FetchOptions, attempt: u32, retry_after_s: Option<u64>) -> Duration {
    let shift = attempt.min(10);
    let exp = opts.base_backoff_ms.saturating_mul(1u64 << shift);
    let ms = match retry_after_s {
        Some(s) => s.saturating_mul(1_000).max(exp),
        None => exp,
    }
    .min(opts.max_backoff_ms);
    Duration::from_millis(ms)
}

fn parse_content_range_start(hdr: &str) -> Option<u64> {
    // Expected: "bytes <start>-<end>/<total>"
    let rest = hdr.trim().strip_prefix("bytes ")?;
    let (start_s, _) = rest.split_once('-')?;
    start_s.trim().parse::<u64>().ok()
}

fn fetch_json_value(
    agent: &ureq::Agent,
    url: &str,
) -> Result<serde_json::Value, (SkipReason, String)> {
    let resp = match agent.get(url).call() {
        Ok(r) => r,
        Err(e) => {
            let (reason, _, msg) = classify_ureq_err(&e);
            return Err((reason, msg));
        }
    };
    let status = resp.status().as_u16();
    if status != 200 {
        let (reason, _) = classify_status(status);
        return Err((reason, format!("HTTP {status} for {url}")));
    }
    let mut reader = resp.into_body().into_reader().take(MAX_CATALOG_BYTES);
    let mut buf = Vec::new();
    if let Err(e) = reader.read_to_end(&mut buf) {
        let reason = if e.kind() == std::io::ErrorKind::TimedOut {
            SkipReason::HttpTimeout
        } else {
            SkipReason::NetworkError
        };
        return Err((reason, e.to_string()));
    }
    serde_json::from_slice(&buf).map_err(|e| (SkipReason::CatalogParseError, e.to_string()))
}

fn expand_catalog(
    agent: &ureq::Agent,
    cat: &DynamicCatalog,
) -> Result<Vec<ArtifactSpec>, (SkipReason, String)> {
    match cat {
        DynamicCatalog::PolyHavenHdris {
            api_url,
            resolution,
            max_items,
        } => {
            let val = fetch_json_value(agent, api_url)?;
            let Some(obj) = val.as_object() else {
                return Err((
                    SkipReason::CatalogParseError,
                    "Poly Haven catalog root is not a JSON object".to_string(),
                ));
            };
            let mut slugs: Vec<&String> = obj.keys().collect();
            slugs.sort();
            let mut out = Vec::new();
            for slug in slugs {
                if out.len() >= *max_items {
                    break;
                }
                if !slug
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                {
                    continue;
                }
                let fname = format!("{slug}_{resolution}.hdr");
                let url = format!(
                    "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/{resolution}/{fname}"
                );
                let fallback = if resolution != "1k" {
                    Some(vec![format!(
                        "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/{slug}_1k.hdr"
                    )])
                } else {
                    None
                };
                out.push(ArtifactSpec {
                    name: fname,
                    url,
                    mirrors: fallback,
                    sha256: None,
                    optional: Some(true),
                });
            }
            Ok(out)
        }
        DynamicCatalog::HfTreePgm {
            repo,
            prefix,
            max_scenes,
            max_per_scene,
        } => {
            let url =
                format!("https://huggingface.co/api/datasets/{repo}/tree/main/{prefix}?limit=200");
            let val = fetch_json_value(agent, &url)?;
            let Some(arr) = val.as_array() else {
                return Err((
                    SkipReason::CatalogParseError,
                    "HF tree response is not a JSON array".to_string(),
                ));
            };
            let mut scenes: Vec<String> = arr
                .iter()
                .filter(|x| x.get("type").and_then(|t| t.as_str()) == Some("directory"))
                .filter_map(|x| x.get("path").and_then(|p| p.as_str()).map(str::to_string))
                .collect();
            scenes.sort();
            scenes.truncate(*max_scenes);
            let mut out = Vec::new();
            for sc in scenes {
                let sc_name = sc.rsplit('/').next().unwrap_or("scene");
                for sub in ["gt", "rain"] {
                    let meta_rel = format!("{sc}/{sub}/metadata.csv");
                    out.push(ArtifactSpec {
                        name: format!("{sc_name}/{sub}/metadata.csv"),
                        url: format!(
                            "https://huggingface.co/datasets/{repo}/resolve/main/{meta_rel}"
                        ),
                        mirrors: None,
                        sha256: None,
                        optional: Some(true),
                    });
                    let cam_url = format!(
                        "https://huggingface.co/api/datasets/{repo}/tree/main/{sc}/{sub}/camera_0?limit=100"
                    );
                    let Ok(cval) = fetch_json_value(agent, &cam_url) else {
                        continue;
                    };
                    let Some(carr) = cval.as_array() else {
                        continue;
                    };
                    let mut files: Vec<(String, Option<String>)> = carr
                        .iter()
                        .filter_map(|x| {
                            let p = x.get("path")?.as_str()?;
                            if !p.to_ascii_lowercase().ends_with(".pgm") {
                                return None;
                            }
                            let oid = x
                                .get("lfs")
                                .and_then(|l| l.get("oid"))
                                .and_then(|o| o.as_str())
                                .filter(|s| s.len() == 64)
                                .map(str::to_string);
                            Some((p.to_string(), oid))
                        })
                        .collect();
                    files.sort_by(|a, b| a.0.cmp(&b.0));
                    let cap = (*max_per_scene / 2).max(1);
                    let step = (files.len() / cap).max(1);
                    for (p, oid) in files.into_iter().step_by(step).take(cap) {
                        let base = p.rsplit('/').next().unwrap_or("raw.pgm");
                        out.push(ArtifactSpec {
                            name: format!("{sc_name}/{sub}/{base}"),
                            url: format!("https://huggingface.co/datasets/{repo}/resolve/main/{p}"),
                            mirrors: None,
                            sha256: oid,
                            optional: Some(true),
                        });
                    }
                }
            }
            Ok(out)
        }
    }
}

fn verify_expected_sha(path: &Path, expected: Option<&str>) -> Result<(), String> {
    let Some(exp) = expected else {
        return Ok(());
    };
    let (actual, _) = sha256_file(path).map_err(|e| e.to_string())?;
    if actual != exp.to_ascii_lowercase() {
        return Err(format!("expected sha256 {exp}, got {actual}"));
    }
    Ok(())
}

/// Downloads a single artifact with `Range` resume, bounded retries, mirror
/// fallback, disk-headroom guard, optional SHA-256 check, and atomic rename.
pub fn fetch_artifact(
    agent: &ureq::Agent,
    artifact: &ArtifactSpec,
    dst: &Path,
    opts: &FetchOptions,
) -> ArtifactOutcome {
    if let Ok(md) = fs::metadata(dst) {
        if md.is_file() && md.len() > 0 {
            if verify_expected_sha(dst, artifact.sha256.as_deref()).is_ok() {
                return ArtifactOutcome::AlreadyPresent { bytes: md.len() };
            }
            let _ = fs::remove_file(dst);
        }
    }
    if opts.offline {
        return ArtifactOutcome::Skipped {
            reason: SkipReason::SourceOffline,
            detail: "offline mode and artifact not cached locally".to_string(),
        };
    }
    if let Some(parent) = dst.parent() {
        if let Err(e) = fs::create_dir_all(parent) {
            return ArtifactOutcome::Skipped {
                reason: SkipReason::NetworkError,
                detail: format!("mkdir failed: {e}"),
            };
        }
    }
    if let Err(e) = check_disk_headroom(dst, opts.min_free_pct, 0) {
        return ArtifactOutcome::Skipped {
            reason: SkipReason::DiskHeadroomLow,
            detail: e.to_string(),
        };
    }

    let tmp = part_path(dst);
    let urls = artifact.all_urls();
    let mut last_reason = SkipReason::NetworkError;
    let mut last_detail = String::from("no URLs configured");

    for (url_idx, url) in urls.iter().enumerate() {
        let from_mirror = url_idx > 0;
        if from_mirror {
            // Do not blindly append bytes from a different mirror/resolution onto a prior .part.
            let _ = fs::remove_file(&tmp);
        }
        let mut attempt = 0u32;
        loop {
            let existing = fs::metadata(&tmp)
                .ok()
                .filter(|m| m.is_file())
                .map_or(0, |m| m.len());
            let mut req = agent.get(*url);
            if existing > 0 {
                req = req.header("Range", format!("bytes={existing}-"));
            }
            let resp = match req.call() {
                Ok(r) => r,
                Err(e) => {
                    let (reason, retryable, msg) = classify_ureq_err(&e);
                    last_reason = reason;
                    last_detail = format!("{url}: {msg}");
                    if retryable && attempt < opts.max_retries {
                        thread::sleep(backoff_duration(opts, attempt, None));
                        attempt += 1;
                        continue;
                    }
                    break;
                }
            };

            let status = resp.status().as_u16();
            if status == 416 && existing > 0 {
                // Either already complete or stale .part; if checksum passes or Content-Range
                // says `bytes */<existing>`, finalize, otherwise restart cleanly once.
                let total_matches = resp
                    .headers()
                    .get("content-range")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.rsplit('/').next())
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .is_some_and(|t| t == existing);
                if total_matches
                    && verify_expected_sha(&tmp, artifact.sha256.as_deref()).is_ok()
                    && fs::rename(&tmp, dst).is_ok()
                {
                    return ArtifactOutcome::Downloaded {
                        bytes_written: 0,
                        resumed: true,
                        from_mirror,
                    };
                }
                let _ = fs::remove_file(&tmp);
                if attempt < opts.max_retries {
                    attempt += 1;
                    continue;
                }
                last_reason = SkipReason::HttpClientError;
                last_detail = format!("{url}: HTTP 416");
                break;
            }

            if status != 200 && status != 206 {
                let (reason, retryable) = classify_status(status);
                let retry_after = resp
                    .headers()
                    .get("retry-after")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.trim().parse::<u64>().ok());
                last_reason = reason;
                last_detail = format!("{url}: HTTP {status}");
                if retryable && attempt < opts.max_retries {
                    thread::sleep(backoff_duration(opts, attempt, retry_after));
                    attempt += 1;
                    continue;
                }
                break;
            }

            let content_len = resp
                .headers()
                .get("content-length")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.trim().parse::<u64>().ok());
            if let Some(cl) = content_len {
                if let Err(e) = check_disk_headroom(dst, opts.min_free_pct, cl) {
                    return ArtifactOutcome::Skipped {
                        reason: SkipReason::DiskHeadroomLow,
                        detail: e.to_string(),
                    };
                }
            }

            let resumed = status == 206
                && existing > 0
                && resp
                    .headers()
                    .get("content-range")
                    .and_then(|v| v.to_str().ok())
                    .and_then(parse_content_range_start)
                    .is_none_or(|s| s == existing);

            let file_res = if resumed {
                OpenOptions::new().create(true).append(true).open(&tmp)
            } else {
                File::create(&tmp)
            };
            let mut out = match file_res {
                Ok(f) => f,
                Err(e) => {
                    return ArtifactOutcome::Skipped {
                        reason: SkipReason::NetworkError,
                        detail: format!("open .part failed: {e}"),
                    };
                }
            };

            let mut reader = resp.into_body().into_reader();
            let mut buf = vec![0u8; 1 << 20];
            let mut written = 0u64;
            let mut since_check = 0u64;
            let mut stream_err: Option<(SkipReason, String)> = None;
            loop {
                match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if let Err(e) = out.write_all(&buf[..n]) {
                            stream_err = Some((SkipReason::NetworkError, format!("write: {e}")));
                            break;
                        }
                        written += n as u64;
                        since_check += n as u64;
                        if since_check >= DISK_CHECK_INTERVAL_BYTES {
                            since_check = 0;
                            if let Err(e) = check_disk_headroom(dst, opts.min_free_pct, 0) {
                                let _ = out.flush();
                                return ArtifactOutcome::Skipped {
                                    reason: SkipReason::DiskHeadroomLow,
                                    detail: e.to_string(),
                                };
                            }
                        }
                    }
                    Err(e) => {
                        let reason = if matches!(
                            e.kind(),
                            std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                        ) {
                            SkipReason::HttpTimeout
                        } else {
                            SkipReason::NetworkError
                        };
                        stream_err = Some((reason, format!("{url}: read error: {e}")));
                        break;
                    }
                }
            }
            let _ = out.flush();
            drop(out);

            if let Some((reason, msg)) = stream_err {
                last_reason = reason;
                last_detail = msg;
                if attempt < opts.max_retries {
                    thread::sleep(backoff_duration(opts, attempt, None));
                    attempt += 1;
                    continue;
                }
                break;
            }

            if let Some(cl) = content_len {
                if written != cl {
                    last_reason = SkipReason::TruncatedArchive;
                    last_detail = format!("{url}: short body {written} != {cl}");
                    if attempt < opts.max_retries {
                        thread::sleep(backoff_duration(opts, attempt, None));
                        attempt += 1;
                        continue;
                    }
                    break;
                }
            }

            if let Err(msg) = verify_expected_sha(&tmp, artifact.sha256.as_deref()) {
                let _ = fs::remove_file(&tmp);
                last_reason = SkipReason::ChecksumMismatch;
                last_detail = format!("{url}: {msg}");
                break;
            }

            if let Err(e) = fs::rename(&tmp, dst) {
                return ArtifactOutcome::Skipped {
                    reason: SkipReason::NetworkError,
                    detail: format!("atomic rename failed: {e}"),
                };
            }
            return ArtifactOutcome::Downloaded {
                bytes_written: written,
                resumed,
                from_mirror,
            };
        }
    }

    ArtifactOutcome::Skipped {
        reason: last_reason,
        detail: last_detail,
    }
}

/// Resolves the raw directory for `src`, honoring `--local-dir <id>=<path>`.
pub fn resolve_source_raw_dir(
    work_dir: &Path,
    src: &SourceSpec,
    local_dirs: &BTreeMap<String, PathBuf>,
) -> PathBuf {
    if let Some(p) = local_dirs.get(&src.id) {
        p.clone()
    } else {
        work_dir.join("raw").join(&src.id)
    }
}

/// Executes the `fetch` stage across selected sources in `registry`.
pub fn run_fetch(
    registry: &SourceRegistry,
    registry_path: &Path,
    opts: &FetchOptions,
    report: &mut PipelineReport,
) -> DataResult<u64> {
    let t0 = Instant::now();
    fs::create_dir_all(opts.work_dir.join("raw"))
        .map_err(|e| DataError::io(opts.work_dir.join("raw"), e))?;
    let selected = registry.select(&opts.sources_filter, registry_path)?;
    let explicit = !opts.sources_filter.is_empty();
    let agent = build_agent(opts);

    let mut tasks: Vec<(SourceSpec, ArtifactSpec, PathBuf)> = Vec::new();
    let mut ready_total = 0u64;

    for src in selected {
        report.ensure_source(src);
        if !src.enabled && !explicit {
            report.record_source_skip(src, SkipReason::SourceDisabled, 1);
            continue;
        }
        if let Some(ld) = opts.local_dirs.get(&src.id) {
            if ld.is_dir() {
                let sr = report.ensure_source(src);
                sr.artifacts_requested += 1;
                sr.artifacts_ready += 1;
                ready_total += 1;
            } else {
                report.record_source_skip(src, SkipReason::MissingLocalDir, 1);
                report.push_event(SkipEvent {
                    stage: "fetch".to_string(),
                    source_id: src.id.clone(),
                    reason: SkipReason::MissingLocalDir,
                    item: ld.display().to_string(),
                    detail: "provided --local-dir does not exist".to_string(),
                });
            }
            continue;
        }
        let raw_dir = opts.work_dir.join("raw").join(&src.id);
        if src.local_only {
            let has_files = fs::read_dir(&raw_dir)
                .ok()
                .is_some_and(|mut rd| rd.next().is_some());
            if has_files {
                let sr = report.ensure_source(src);
                sr.artifacts_requested += 1;
                sr.artifacts_ready += 1;
                ready_total += 1;
            } else {
                report.record_source_skip(src, SkipReason::MissingLocalDir, 1);
                report.push_event(SkipEvent {
                    stage: "fetch".to_string(),
                    source_id: src.id.clone(),
                    reason: SkipReason::MissingLocalDir,
                    item: raw_dir.display().to_string(),
                    detail: "optional local-only drop-in not provided".to_string(),
                });
            }
            continue;
        }

        let mut arts = src.artifacts.clone();
        if let Some(cat) = &src.catalog {
            if opts.offline {
                let has_files = fs::read_dir(&raw_dir)
                    .ok()
                    .is_some_and(|mut rd| rd.next().is_some());
                if has_files {
                    let sr = report.ensure_source(src);
                    sr.artifacts_ready += 1;
                    ready_total += 1;
                } else {
                    report.record_source_skip(src, SkipReason::SourceOffline, 1);
                }
            } else {
                match expand_catalog(&agent, cat) {
                    Ok(extra) => arts.extend(extra),
                    Err((reason, detail)) => {
                        report.record_source_skip(src, reason, 1);
                        report.push_event(SkipEvent {
                            stage: "fetch".to_string(),
                            source_id: src.id.clone(),
                            reason,
                            item: "catalog".to_string(),
                            detail,
                        });
                    }
                }
            }
        }
        if let Some(cap) = opts.max_artifacts_per_source {
            arts.truncate(cap);
        }
        for a in arts {
            let dst = raw_dir.join(&a.name);
            tasks.push((src.clone(), a, dst));
        }
    }

    let n_threads = opts.concurrency.clamp(1, 64);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .build()
        .map_err(|e| DataError::InvalidConfig {
            path: registry_path.to_path_buf(),
            reason: format!("thread pool: {e}"),
        })?;

    let rep_mu = Mutex::new(report);
    let ready_mu = Mutex::new(ready_total);
    pool.install(|| {
        tasks.par_iter().for_each(|(src, art, dst)| {
            let outcome = fetch_artifact(&agent, art, dst, opts);
            let mut rep = rep_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            rep.ensure_source(src).artifacts_requested += 1;
            match outcome {
                ArtifactOutcome::AlreadyPresent { .. } => {
                    rep.ensure_source(src).artifacts_ready += 1;
                    *ready_mu
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) += 1;
                }
                ArtifactOutcome::Downloaded {
                    bytes_written,
                    resumed,
                    from_mirror,
                } => {
                    let sr = rep.ensure_source(src);
                    sr.artifacts_ready += 1;
                    sr.artifacts_downloaded += 1;
                    sr.bytes_downloaded += bytes_written;
                    if resumed {
                        sr.artifacts_resumed += 1;
                    }
                    if from_mirror {
                        sr.artifacts_from_mirror += 1;
                    }
                    *ready_mu
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) += 1;
                    if bytes_written >= 50 * 1024 * 1024 {
                        eprintln!(
                            "[fetch] ok {}/{} ({:.1} MB{}{})",
                            src.id,
                            art.name,
                            bytes_written as f64 / 1e6,
                            if resumed { ", resumed" } else { "" },
                            if from_mirror { ", mirror" } else { "" },
                        );
                    }
                }
                ArtifactOutcome::Skipped { reason, detail } => {
                    rep.record_source_skip(src, reason, 1);
                    rep.push_event(SkipEvent {
                        stage: "fetch".to_string(),
                        source_id: src.id.clone(),
                        reason,
                        item: art.name.clone(),
                        detail: detail.clone(),
                    });
                    eprintln!(
                        "[fetch] skip {}/{}: {:?} ({})",
                        src.id, art.name, reason, detail
                    );
                }
            }
        });
    });

    let report = rep_mu
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ready = ready_mu
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    report.disk_stats = query_disk_stats(&opts.work_dir).ok();
    report.mark_stage("fetch", t0.elapsed().as_secs_f64());
    report.save(&opts.work_dir.join("pipeline_report.json"))?;

    if opts.strict {
        let faults = report.strict_fault_count();
        if faults > 0 {
            return Err(DataError::StrictFailure {
                stage: "fetch",
                skipped: faults,
            });
        }
    }
    if ready == 0 && !opts.allow_empty {
        return Err(DataError::EmptyOutput { stage: "fetch" });
    }
    Ok(ready)
}
