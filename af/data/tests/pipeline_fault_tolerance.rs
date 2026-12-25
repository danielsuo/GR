//! Fast, 100% offline behavioral & fault-tolerance tests for `gr-af-data`.
//!
//! Covers:
//! - Checked-in `sources.toml` + `bench_leakage_fence.json` (230 entries, zero
//!   reads of cached benchmark pixels)
//! - Fail-closed SPDX gate on sources, annotations, teachers, and `AFDTCH01`
//! - Multi-layer leakage gate (dataset, scene/room, SHA-256, author, Flickr ID,
//!   URL, `dHash64 >= 11` & `pHash64 >= 12` across orig + hflip + multi-crop)
//! - Deterministic 95/5 scene-grouped split
//! - HTTP fault tolerance via `tiny_http` (404, 410, 429 retry/exhaust, 500,
//!   timeout, SHA-256 mismatch, mirror fallback, Range resume, `--offline`,
//!   missing `--local-dir`, `--strict`, `--allow-empty`)
//! - Corrupt/truncated archives, corrupt images/RAWs, unsupported `.arw`,
//!   NaN/Inf & degenerate depth, missing optional depth/FG/face/eye/teacher/EXIF
//!   (`valid_mask` bits), `.part` recovery, `--purge-raw` safety, and `clean`
//! - Native linear RAW/HDR (`10^4:1+` dynamic range) vs sRGB tagging
//! - Deterministic `--seed` byte-identical shard SHA-256s
//! - Strict `obs` vs `gt` separation + tampered-shard detection in `verify`
//! - All 8 built-in camera profiles (incl. `fuji_x100vi`, `fuji_xt30iii`,
//!   `fuji_xt30iii_xf23`, `ref_ff_dualpixel`, `ref_compact_cdaf`) + custom TOML

use gr_af_data::build::{run_build, BuildOptions};
use gr_af_data::camera::{CameraProfile, CfaPattern, LensMount, PhaseSensorKind};
use gr_af_data::canonical::{read_teacher_overlay, MASK_H, MASK_W, TEACHER_MAGIC};
use gr_af_data::config::SourceRegistry;
use gr_af_data::dedup::{run_dedup, DedupOptions};
use gr_af_data::disk::sha256_hex;
use gr_af_data::error::DataError;
use gr_af_data::fetch::{run_fetch, FetchOptions};
use gr_af_data::leakage::{assign_group_split, CandidateMeta, LeakageFence};
use gr_af_data::phash::{compute_hashes_rgb8, compute_multicrop_hashes_rgb8, MULTI_CROP_VIEWS};
use gr_af_data::report::PipelineReport;
use gr_af_data::shard::{write_shard, RawTensor, ShardWriteSpec, TensorGroup};
use gr_af_data::types::{CorpusSplit, ShardKind, SkipReason, SpdxLicense, ValidMask};
use gr_af_data::verify::{run_verify, VerifyOptions};
use image::{ImageBuffer, Luma, Rgb};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use tempfile::TempDir;
use tiny_http::{Header, Response, Server, StatusCode};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("repo root")
        .to_path_buf()
}

fn fence_path() -> PathBuf {
    repo_root().join("af/data/bench_leakage_fence.json")
}

fn manifest_path() -> PathBuf {
    repo_root().join("data/manifest.json")
}

fn calibration_path() -> PathBuf {
    repo_root().join("data/sensor_noise_calibration.json")
}

fn sources_path() -> PathBuf {
    repo_root().join("af/data/sources.toml")
}

/// Generates a rich, deterministic, high-entropy synthetic RGB image with
/// distinct asymmetric features (so it is far from all 230 benchmark hashes
/// and distinct from its own horizontal flip).
fn make_synth_rgb(w: usize, h: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let bx = (x / 6) as u64;
            let by = (y / 6) as u64;
            let mut z = seed
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(bx.wrapping_mul(0xbf58_476d_1ce4_e5b9))
                .wrapping_add(by.wrapping_mul(0x94d0_49bb_1331_11eb));
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let fine = (((x * 17 + y * 31) as u64 ^ seed) & 0x3f) as u8;
            let r = ((z & 0xff) as u8).saturating_add(fine / 2);
            let g = (((z >> 8) & 0xff) as u8).wrapping_add(fine);
            let b = (((z >> 16) & 0xff) as u8).wrapping_sub(fine / 3);
            let i = (y * w + x) * 3;
            out[i] = r;
            out[i + 1] = g;
            out[i + 2] = b;
        }
    }
    out
}

fn hflip_rgb(rgb: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; rgb.len()];
    for y in 0..h {
        for x in 0..w {
            let si = (y * w + (w - 1 - x)) * 3;
            let di = (y * w + x) * 3;
            out[di..di + 3].copy_from_slice(&rgb[si..si + 3]);
        }
    }
    out
}

fn write_png_rgb(path: &Path, w: u32, h: u32, rgb: &[u8]) {
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(w, h, rgb.to_vec()).expect("valid rgb buffer");
    img.save(path).expect("save png");
}

fn write_png_u16(path: &Path, w: u32, h: u32, vals: &[u16]) {
    let img: ImageBuffer<Luma<u16>, Vec<u16>> =
        ImageBuffer::from_raw(w, h, vals.to_vec()).expect("valid u16 buffer");
    img.save(path).expect("save u16 png");
}

fn write_png_u8(path: &Path, w: u32, h: u32, vals: &[u8]) {
    let img: ImageBuffer<Luma<u8>, Vec<u8>> =
        ImageBuffer::from_raw(w, h, vals.to_vec()).expect("valid u8 buffer");
    img.save(path).expect("save u8 png");
}

fn write_pfm_rgb(path: &Path, w: usize, h: usize, rgb: &[f32]) {
    let mut buf = Vec::with_capacity(32 + w * h * 12);
    write!(buf, "PF\n{w} {h}\n-1.0\n").expect("hdr");
    for y in (0..h).rev() {
        for x in 0..w {
            let i = (y * w + x) * 3;
            buf.extend_from_slice(&rgb[i].to_le_bytes());
            buf.extend_from_slice(&rgb[i + 1].to_le_bytes());
            buf.extend_from_slice(&rgb[i + 2].to_le_bytes());
        }
    }
    fs::write(path, buf).expect("write pfm");
}

fn write_bayer_pgm16(path: &Path, w: usize, h: usize, seed: u64) {
    let mut buf = Vec::with_capacity(32 + w * h * 2);
    write!(buf, "P5\n{w} {h}\n65535\n").expect("hdr");
    for y in 0..h {
        for x in 0..w {
            let bx = (x / 10) as u64;
            let by = (y / 10) as u64;
            let mut z = seed
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(bx.wrapping_mul(0xbf58_476d_1ce4_e5b9))
                .wrapping_add(by.wrapping_mul(0x94d0_49bb_1331_11eb));
            z = (z ^ (z >> 29)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let v: u16 = if x < 8 && y < 8 {
                65_000
            } else {
                ((z & 0x0fff) as u16).max(4)
            };
            buf.extend_from_slice(&v.to_be_bytes());
        }
    }
    fs::write(path, buf).expect("write pgm");
}

fn write_local_registry(path: &Path, per_item_filter: bool) {
    let toml = format!(
        r#"schema_version = 1

[[sources]]
id = "fixture_local"
modality = "m1_metric_rgbd"
adapter = "local_generic"
spdx = "CC0-1.0"
license_url = "https://creativecommons.org/publicdomain/zero/1.0/"
enabled = true
local_only = true
per_item_license_filter = {per_item_filter}
grouping = "parent_dir"
depth_scale_m = 0.001

[[sources]]
id = "missing_opt"
modality = "m3_dual_pixel"
adapter = "dpdd_local"
spdx = "MIT"
license_url = "https://opensource.org/licenses/MIT"
enabled = true
local_only = true
grouping = "image_id"
"#
    );
    fs::write(path, toml).expect("write registry");
}

fn write_teacher_file(path: &Path, spdx: &str, sample_id: &str) {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).expect("mkdir");
    }
    let f = fs::File::create(path).expect("create");
    let mut enc = zstd::Encoder::new(f, 1).expect("zstd");
    enc.write_all(TEACHER_MAGIC).expect("magic");
    let meta = format!(r#"{{"teacher_spdx":["{spdx}"],"count":1}}"#);
    enc.write_all(&(meta.len() as u32).to_le_bytes())
        .expect("ml");
    enc.write_all(meta.as_bytes()).expect("m");
    let rh = format!(
        r#"{{"sample_id":"{sample_id}","depth_w":0,"depth_h":0,"has_depth":false,"has_fg":false,"has_face":true,"has_eye":false}}"#
    );
    enc.write_all(&(rh.len() as u32).to_le_bytes()).expect("rl");
    enc.write_all(rh.as_bytes()).expect("r");
    let mut face = vec![0u8; MASK_W * MASK_H];
    face[10 * MASK_W + 20] = 255;
    enc.write_all(&face).expect("face");
    enc.finish().expect("finish");
}

#[test]
fn checked_in_registry_and_fence_are_valid_and_disjoint() {
    let reg = SourceRegistry::load(&sources_path()).expect("load sources.toml");
    assert!(reg.sources.len() >= 14);
    assert!(!reg.teachers.is_empty());
    assert!(reg.rejected_sources.len() >= 10);

    let fence = LeakageFence::load(&fence_path(), &manifest_path()).expect("load fence");
    assert_eq!(fence.entry_count, 230);
    assert!(fence.blocked_scene_count() > 0);
    assert!(fence.blocked_author_count() > 0 || fence.blocked_flickr_owner_count() > 0);
    assert!(fence.blocked_flickr_photo_count() > 0);

    for src in &reg.sources {
        assert!(
            !fence.is_forbidden_dataset(&src.id),
            "source `{}` must not be a forbidden benchmark dataset",
            src.id
        );
    }
    for bad in [
        "middlebury_2014",
        "middlebury_2021",
        "eth3d_dslr",
        "bop_hope",
        "diode_val",
        "diode_train",
        "coco_val2017",
        "open_images_v5_val",
    ] {
        assert!(fence.is_forbidden_dataset(bad), "`{bad}` must be blocked");
    }
}

#[test]
fn spdx_gate_fails_closed_on_non_permissive_sources_teachers_and_overlays() {
    let td = TempDir::new().expect("tmp");
    let rejected = [
        "CC-BY-NC-4.0",
        "CC-BY-SA-4.0",
        "CC-BY-ND-4.0",
        "CC-BY-NC-SA-3.0",
        "GPL-3.0-only",
        "research-only",
        "unknown",
        "",
    ];
    for lic in rejected {
        assert!(
            matches!(
                SpdxLicense::parse_strict("x", lic),
                Err(DataError::UnapprovedLicense { .. })
            ),
            "expected rejection for `{lic}`"
        );

        let p = td.path().join("bad_src.toml");
        fs::write(
            &p,
            format!(
                r#"schema_version = 1
[[sources]]
id = "s"
modality = "m4_photo"
adapter = "local_generic"
spdx = "{lic}"
license_url = "https://example.org/license"
enabled = true
local_only = true
grouping = "image_id"
"#
            ),
        )
        .expect("write");
        assert!(
            SourceRegistry::load(&p).is_err(),
            "source `{lic}` must fail"
        );

        let pt = td.path().join("bad_teacher.toml");
        fs::write(
            &pt,
            format!(
                r#"schema_version = 1
[[sources]]
id = "s"
modality = "m4_photo"
adapter = "local_generic"
spdx = "MIT"
license_url = "https://example.org/license"
enabled = true
local_only = true
grouping = "image_id"
[[teachers]]
id = "t"
role = "depth"
model_ref = "example/model"
spdx = "{lic}"
license_url = "https://example.org/license"
"#
            ),
        )
        .expect("write");
        assert!(
            SourceRegistry::load(&pt).is_err(),
            "teacher `{lic}` must fail"
        );
    }

    // Missing `spdx` field fails closed.
    let pm = td.path().join("missing_spdx.toml");
    fs::write(
        &pm,
        r#"schema_version = 1
[[sources]]
id = "s"
modality = "m4_photo"
adapter = "local_generic"
license_url = "https://example.org/license"
enabled = true
local_only = true
grouping = "image_id"
"#,
    )
    .expect("write");
    assert!(SourceRegistry::load(&pm).is_err());

    // Teacher overlay with CC-BY-NC fails closed; corrupt overlay is skipped (Ok(Err)).
    let bad_ov = td.path().join("bad.afdt");
    write_teacher_file(&bad_ov, "CC-BY-NC-4.0", "s:1");
    assert!(matches!(
        read_teacher_overlay(&bad_ov),
        Err(DataError::UnapprovedLicense { .. })
    ));
    let ok_ov = td.path().join("ok.afdt");
    write_teacher_file(&ok_ov, "Apache-2.0", "s:1");
    assert_eq!(read_teacher_overlay(&ok_ov).unwrap().unwrap().len(), 1);
    let corrupt_ov = td.path().join("corrupt.afdt");
    fs::write(&corrupt_ov, b"not-zstd-garbage").expect("write");
    assert!(read_teacher_overlay(&corrupt_ov).unwrap().is_err());

    // COCO Flickr IDs: strictly {4, 8}.
    assert_eq!(
        SpdxLicense::from_coco_flickr_id(4),
        Some(SpdxLicense::CcBy2)
    );
    assert_eq!(
        SpdxLicense::from_coco_flickr_id(8),
        Some(SpdxLicense::PublicDomain)
    );
    for id in [-1, 0, 1, 2, 3, 5, 6, 7, 9] {
        assert_eq!(SpdxLicense::from_coco_flickr_id(id), None);
    }

    // Open Images license URLs.
    assert_eq!(
        SpdxLicense::from_open_images_url("https://creativecommons.org/licenses/by/2.0/"),
        Some(SpdxLicense::CcBy2)
    );
    assert_eq!(
        SpdxLicense::from_open_images_url("https://creativecommons.org/licenses/by-sa/2.0/"),
        None
    );
    assert_eq!(
        SpdxLicense::from_open_images_url("https://creativecommons.org/licenses/by-nc/4.0/"),
        None
    );
}

#[test]
fn leakage_fence_fails_closed_and_blocks_all_layers_and_multicrop() {
    let td = TempDir::new().expect("tmp");
    // Missing fence
    assert!(LeakageFence::load(&td.path().join("nope.json"), &manifest_path()).is_err());
    // Corrupt JSON
    let bad = td.path().join("bad.json");
    fs::write(&bad, "{not json").expect("write");
    assert!(LeakageFence::load(&bad, &manifest_path()).is_err());
    // Tampered manifest_sha256
    let raw = fs::read_to_string(fence_path()).expect("read fence");
    let mut val: serde_json::Value = serde_json::from_str(&raw).expect("parse");
    val["manifest_sha256"] = serde_json::Value::String("0".repeat(64));
    let tampered = td.path().join("tampered.json");
    fs::write(&tampered, serde_json::to_vec(&val).unwrap()).expect("write");
    assert!(LeakageFence::load(&tampered, &manifest_path()).is_err());

    let fence = LeakageFence::load(&fence_path(), &manifest_path()).expect("load");
    // Metadata checks: scene/room, exact SHA-256, and URL.
    let base = CandidateMeta {
        dataset_id: "clean_ds",
        image_id: "img_1",
        scene_or_room: "diode_scene_00020",
        raw_sha256: "deadbeef",
        source_url: None,
        landing_url: None,
        author: None,
        author_profile_url: None,
        flickr_photo_id: None,
    };
    assert_eq!(
        fence.check_meta(&base).unwrap_err().0,
        SkipReason::LeakageSceneOrRoom
    );
    let sha_hit = CandidateMeta {
        scene_or_room: "unique_room_xyz",
        raw_sha256: "a6e79c4062c9e360ba428fe2570204aed2dfb85112e5d3a76518bbc8fc8e0a91",
        ..base
    };
    assert_eq!(
        fence.check_meta(&sha_hit).unwrap_err().0,
        SkipReason::LeakageExactSha256
    );

    // Perceptual orig + hflip + multi-crop (9 views) on synthetic image (0 cached pixels read).
    let (w, h) = (128, 96);
    let img = make_synth_rgb(w, h, 4242);
    let flipped = hflip_rgb(&img, w, h);
    let views = compute_multicrop_hashes_rgb8(&img, w, h);
    assert_eq!(views.len(), MULTI_CROP_VIEWS);
    assert!(fence.check_rgb8(&img, w, h).is_ok());

    let orig_h = compute_hashes_rgb8(&img, w, h);
    let flip_h = compute_hashes_rgb8(&flipped, w, h);
    let f_orig = fence
        .clone()
        .with_extra_test_entry("synth_bench_0", orig_h, flip_h);
    assert!(f_orig.check_rgb8(&img, w, h).is_err());
    assert!(f_orig.check_rgb8(&flipped, w, h).is_err());

    // Add ONLY a corner/center crop view's hash as the synthetic benchmark entry:
    // the full image must still be rejected via multi-crop matching!
    let f_crop = fence
        .clone()
        .with_extra_test_entry("synth_crop", views[4], views[4]);
    let (reason, res) = f_crop.check_rgb8(&img, w, h).unwrap_err();
    assert!(reason.is_leakage_rejection());
    assert_eq!(res.min_dhash, 0);

    // Deterministic 95/5 group split across 2,000 groups.
    let mut val_n = 0usize;
    let mut tr_set = HashSet::new();
    let mut va_set = HashSet::new();
    for i in 0..2000 {
        let g = format!("scene_{i:04}");
        let s1 = assign_group_split("ds", &g);
        let s2 = assign_group_split("ds", &g.to_ascii_uppercase());
        assert_eq!(s1, s2);
        match s1 {
            CorpusSplit::CorpusTrain => {
                tr_set.insert(g);
            }
            CorpusSplit::CorpusVal => {
                val_n += 1;
                va_set.insert(g);
            }
        }
    }
    assert!(tr_set.is_disjoint(&va_set));
    assert!(
        (60..=140).contains(&val_n),
        "expected ~100/2000 val, got {val_n}"
    );
}

#[test]
fn http_fetch_handles_404_410_429_500_timeout_mirror_range_checksum_and_offline() {
    let server = Arc::new(Server::http("127.0.0.1:0").expect("bind tiny_http"));
    let addr = server.server_addr().to_ip().expect("ip");
    let base = format!("http://{addr}");
    let stop = Arc::new(AtomicBool::new(false));
    let rl_hits = Arc::new(AtomicUsize::new(0));
    let range_seen = Arc::new(AtomicBool::new(false));

    let payload_ok = b"HELLO_AUTOFOCUS_PAYLOAD_0123456789".to_vec();
    let payload_sha = sha256_hex(&payload_ok);
    let payload_resume = b"PART_ONE_0123456789_PART_TWO_ABCDEF".to_vec();
    let resume_sha = sha256_hex(&payload_resume);

    let srv = Arc::clone(&server);
    let stop_t = Arc::clone(&stop);
    let rl_t = Arc::clone(&rl_hits);
    let rng_t = Arc::clone(&range_seen);
    let ok_t = payload_ok.clone();
    let res_t = payload_resume.clone();
    let handle = thread::spawn(move || {
        while !stop_t.load(Ordering::Relaxed) {
            let Ok(Some(req)) = srv.recv_timeout(Duration::from_millis(50)) else {
                continue;
            };
            let url = req.url().to_string();
            let rl_c = Arc::clone(&rl_t);
            let rng_c = Arc::clone(&rng_t);
            let ok_c = ok_t.clone();
            let res_c = res_t.clone();
            thread::spawn(move || match url.as_str() {
                "/ok.bin" | "/mirror_ok.bin" => {
                    let _ = req.respond(Response::from_data(ok_c));
                }
                "/missing.bin" | "/primary_dead.bin" => {
                    let _ = req.respond(Response::empty(StatusCode(404)));
                }
                "/gone.bin" => {
                    let _ = req.respond(Response::empty(StatusCode(410)));
                }
                "/err500.bin" => {
                    let _ = req.respond(Response::empty(StatusCode(500)));
                }
                "/rl_always.bin" => {
                    let _ = req.respond(Response::empty(StatusCode(429)));
                }
                "/rl_once.bin" => {
                    let n = rl_c.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        let _ = req.respond(Response::empty(StatusCode(429)));
                    } else {
                        let _ = req.respond(Response::from_data(ok_c));
                    }
                }
                "/slow.bin" => {
                    thread::sleep(Duration::from_millis(1400));
                    let _ = req.respond(Response::from_data(ok_c));
                }
                "/badsha.bin" => {
                    let _ = req.respond(Response::from_data(b"CORRUPTED".to_vec()));
                }
                "/resume.bin" => {
                    let hdr = req
                        .headers()
                        .iter()
                        .find(|h| h.field.equiv("Range"))
                        .map(|h| h.value.as_str().to_string());
                    if let Some(start) = hdr
                        .as_deref()
                        .and_then(|s| s.strip_prefix("bytes="))
                        .and_then(|s| s.strip_suffix('-'))
                        .and_then(|s| s.parse::<usize>().ok())
                    {
                        if start < res_c.len() {
                            rng_c.store(true, Ordering::SeqCst);
                            let slice = res_c[start..].to_vec();
                            let cr = Header::from_bytes(
                                "Content-Range",
                                format!("bytes {start}-{}/{}", res_c.len() - 1, res_c.len()),
                            )
                            .unwrap();
                            let _ = req.respond(
                                Response::from_data(slice)
                                    .with_status_code(StatusCode(206))
                                    .with_header(cr),
                            );
                            return;
                        }
                    }
                    let _ = req.respond(Response::from_data(res_c));
                }
                _ => {
                    let _ = req.respond(Response::empty(StatusCode(404)));
                }
            });
        }
    });

    let td = TempDir::new().expect("tmp");
    let reg_path = td.path().join("sources.toml");
    fs::write(
        &reg_path,
        format!(
            r#"schema_version = 1
[[sources]]
id = "http_src"
modality = "m4_photo"
adapter = "local_generic"
spdx = "CC0-1.0"
license_url = "https://creativecommons.org/publicdomain/zero/1.0/"
enabled = true
grouping = "image_id"
artifacts = [
  {{ name = "ok.bin", url = "{base}/ok.bin", sha256 = "{payload_sha}" }},
  {{ name = "mirrored.bin", url = "{base}/primary_dead.bin", mirrors = ["{base}/mirror_ok.bin"], sha256 = "{payload_sha}" }},
  {{ name = "rl_once.bin", url = "{base}/rl_once.bin" }},
  {{ name = "resume.bin", url = "{base}/resume.bin", sha256 = "{resume_sha}" }},
  {{ name = "missing.bin", url = "{base}/missing.bin" }},
  {{ name = "gone.bin", url = "{base}/gone.bin" }},
  {{ name = "err500.bin", url = "{base}/err500.bin" }},
  {{ name = "rl_always.bin", url = "{base}/rl_always.bin" }},
  {{ name = "slow.bin", url = "{base}/slow.bin" }},
  {{ name = "badsha.bin", url = "{base}/badsha.bin", sha256 = "{payload_sha}" }},
]
[[sources]]
id = "opt_local"
modality = "m3_dual_pixel"
adapter = "dpdd_local"
spdx = "MIT"
license_url = "https://opensource.org/licenses/MIT"
enabled = true
local_only = true
grouping = "image_id"
"#
        ),
    )
    .expect("write reg");

    let work = td.path().join("work");
    let raw_dir = work.join("raw/http_src");
    fs::create_dir_all(&raw_dir).expect("mkdir");
    // Seed a partial `.part` file to exercise HTTP Range resume.
    fs::write(raw_dir.join("resume.bin.part"), &payload_resume[..10]).expect("part");

    let reg = SourceRegistry::load(&reg_path).expect("load");
    let mut opts = FetchOptions::new(work.clone());
    opts.concurrency = 8;
    opts.max_retries = 1;
    opts.base_backoff_ms = 10;
    opts.max_backoff_ms = 20;
    opts.connect_timeout_s = 1;
    opts.read_timeout_s = 1;
    opts.min_free_pct = 0.5;

    let mut rep = PipelineReport::new("ricoh_gr4", 0);
    let ready = run_fetch(&reg, &reg_path, &opts, &mut rep).expect("fault-tolerant fetch");
    assert_eq!(ready, 4);
    assert!(
        range_seen.load(Ordering::SeqCst),
        "expected HTTP Range request"
    );
    assert_eq!(
        fs::read(raw_dir.join("resume.bin")).unwrap(),
        payload_resume
    );
    assert_eq!(fs::read(raw_dir.join("mirrored.bin")).unwrap(), payload_ok);
    assert_eq!(rep.skip_counts.get(&SkipReason::HttpNotFound), Some(&1));
    assert_eq!(rep.skip_counts.get(&SkipReason::HttpGone), Some(&1));
    assert_eq!(rep.skip_counts.get(&SkipReason::HttpServerError), Some(&1));
    assert_eq!(rep.skip_counts.get(&SkipReason::HttpRateLimited), Some(&1));
    assert_eq!(rep.skip_counts.get(&SkipReason::HttpTimeout), Some(&1));
    assert_eq!(rep.skip_counts.get(&SkipReason::ChecksumMismatch), Some(&1));
    assert_eq!(rep.skip_counts.get(&SkipReason::MissingLocalDir), Some(&1));
    assert!(work.join("pipeline_report.json").is_file());

    // `--strict` fails closed when faults occurred.
    let mut strict_opts = opts.clone();
    strict_opts.strict = true;
    strict_opts.offline = true;
    let mut strict_rep = PipelineReport::new("ricoh_gr4", 0);
    assert!(matches!(
        run_fetch(&reg, &reg_path, &strict_opts, &mut strict_rep),
        Err(DataError::StrictFailure { .. })
    ));

    // Fresh empty dir in `--offline` fails closed unless `--allow-empty`.
    let empty_work = td.path().join("empty");
    let mut off_opts = FetchOptions::new(empty_work);
    off_opts.offline = true;
    off_opts.min_free_pct = 0.5;
    let mut off_rep = PipelineReport::new("ricoh_gr4", 0);
    assert!(matches!(
        run_fetch(&reg, &reg_path, &off_opts, &mut off_rep),
        Err(DataError::EmptyOutput { .. })
    ));
    off_opts.allow_empty = true;
    assert_eq!(
        run_fetch(&reg, &reg_path, &off_opts, &mut off_rep).unwrap(),
        0
    );

    stop.store(true, Ordering::Relaxed);
    let _ = handle.join();
}

#[test]
fn end_to_end_fault_tolerance_raw_hdr_determinism_and_purge_safety() {
    let td = TempDir::new().expect("tmp");
    let reg_path = td.path().join("sources.toml");
    write_local_registry(&reg_path, true);

    let fix = td.path().join("user_fixtures");
    let sc_a = fix.join("room_alpha");
    let sc_b = fix.join("room_beta");
    fs::create_dir_all(&sc_a).expect("mkdir");
    fs::create_dir_all(&sc_b).expect("mkdir");

    let (w, h) = (96usize, 64usize);
    // 1. Clean sRGB with valid metric depth + FG + face + eye + EXIF sidecar.
    let rgb1 = make_synth_rgb(w, h, 101);
    write_png_rgb(&sc_a.join("clean_full.png"), w as u32, h as u32, &rgb1);
    let dep1: Vec<u16> = (0..w * h).map(|i| (800 + ((i % w) * 40)) as u16).collect();
    write_png_u16(
        &sc_a.join("clean_full.depth.png"),
        w as u32,
        h as u32,
        &dep1,
    );
    let mut m = vec![0u8; w * h];
    for y in 16..48 {
        for x in 30..66 {
            m[y * w + x] = 255;
        }
    }
    write_png_u8(&sc_a.join("clean_full.fg.png"), w as u32, h as u32, &m);
    write_png_u8(&sc_a.join("clean_full.face.png"), w as u32, h as u32, &m);
    write_png_u8(&sc_a.join("clean_full.eye.png"), w as u32, h as u32, &m);
    fs::write(
        sc_a.join("clean_full.meta.json"),
        r#"{"spdx":"CC-BY-4.0","exif":{"iso":400,"exposure_s":0.01,"f_number":2.8}}"#,
    )
    .expect("meta");

    // 2. Exact intra-corpus duplicate of clean_full.png -> skipped.
    fs::copy(sc_a.join("clean_full.png"), sc_a.join("dup.png")).expect("copy");

    // 3. sRGB with NaN/Inf depth -> image kept, depth masked out.
    let rgb2 = make_synth_rgb(w, h, 202);
    write_png_rgb(&sc_a.join("nan_depth.png"), w as u32, h as u32, &rgb2);
    let mut nan_bytes = Vec::with_capacity(w * h * 4);
    for i in 0..w * h {
        let v = if i % 2 == 0 { f32::NAN } else { f32::INFINITY };
        nan_bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(sc_a.join("nan_depth.depth.f32"), nan_bytes).expect("nan");

    // 4. sRGB with all-zero degenerate depth -> image kept, depth masked out.
    let rgb3 = make_synth_rgb(w, h, 303);
    write_png_rgb(&sc_b.join("zero_depth.png"), w as u32, h as u32, &rgb3);
    write_png_u16(
        &sc_b.join("zero_depth.depth.png"),
        w as u32,
        h as u32,
        &vec![0u16; w * h],
    );

    // 5. Unclipped native linear HDR PFM with > 10^4:1 dynamic range (no optional annots).
    let base_hdr = make_synth_rgb(w, h, 404);
    let mut hdr = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            if x < 10 && y < 10 {
                hdr[i] = 200.0;
                hdr[i + 1] = 200.0;
                hdr[i + 2] = 200.0;
            } else if x >= 64 && y >= 32 {
                hdr[i] = 0.001;
                hdr[i + 1] = 0.001;
                hdr[i + 2] = 0.001;
            } else {
                for c in 0..3 {
                    hdr[i + c] = 0.001 + (f32::from(base_hdr[i + c]) / 255.0) * 0.5;
                }
            }
        }
    }
    write_pfm_rgb(&sc_b.join("hdr_raw.pfm"), w, h, &hdr);

    // 6. Native 16-bit linear Bayer PGM.
    write_bayer_pgm16(&sc_b.join("bayer.pgm"), 128, 96, 505);

    // 7. Per-item non-permissive CC-BY-NC-4.0 sidecar -> rejected.
    let rgb_nc = make_synth_rgb(w, h, 606);
    write_png_rgb(&sc_b.join("nc_item.png"), w as u32, h as u32, &rgb_nc);
    fs::write(sc_b.join("nc_item.meta.json"), r#"{"spdx":"CC-BY-NC-4.0"}"#).expect("meta");

    // 8. Corrupt PNG, corrupt DNG, unsupported .arw, truncated .zip, truncated .tar.gz.
    fs::write(sc_b.join("corrupt.png"), b"\x89PNG\r\n\x1a\nbroken").expect("cpng");
    fs::write(sc_b.join("corrupt.dng"), b"II*\x00broken").expect("cdng");
    fs::write(sc_b.join("camera.arw"), b"fake-sony-arw").expect("arw");
    fs::write(sc_b.join("trunc.zip"), b"PK\x03\x04truncated").expect("zip");
    fs::write(sc_b.join("trunc.tar.gz"), b"\x1f\x8b\x08\x00truncated").expect("tgz");

    let work = td.path().join("work");
    // Seed stale `.part` bundle & `.part` shard + a staged `raw/stale` file.
    fs::create_dir_all(work.join("canonical")).expect("mkdir");
    fs::create_dir_all(work.join("shards")).expect("mkdir");
    fs::create_dir_all(work.join("raw/staged_tmp")).expect("mkdir");
    fs::write(work.join("canonical/stale.afdc.part"), b"partial").expect("part");
    fs::write(work.join("shards/stale.afds.part"), b"partial").expect("part");
    fs::write(work.join("raw/staged_tmp/blob.bin"), b"123456").expect("blob");

    let reg = SourceRegistry::load(&reg_path).expect("load");
    let mut rep = PipelineReport::new("ricoh_gr4", 0);
    let mut dopts = DedupOptions::new(work.clone(), fence_path(), manifest_path());
    dopts
        .local_dirs
        .insert("fixture_local".to_string(), fix.clone());
    dopts.min_free_pct = 0.5;
    dopts.purge_raw = true;
    let indexed = run_dedup(&reg, &reg_path, &dopts, &mut rep).expect("dedup");
    assert_eq!(
        indexed, 5,
        "expected 5 valid unique images, skips={:?}",
        rep.skip_counts
    );
    // User's `--local-dir` MUST NEVER be deleted by `--purge-raw`!
    assert!(sc_a.join("clean_full.png").is_file());
    assert!(!work.join("canonical/stale.afdc.part").exists());

    assert_eq!(
        rep.skip_counts.get(&SkipReason::DuplicateIntraCorpus),
        Some(&1)
    );
    assert_eq!(
        rep.skip_counts.get(&SkipReason::RejectedItemLicense),
        Some(&1)
    );
    assert_eq!(rep.skip_counts.get(&SkipReason::CorruptImage), Some(&1));
    assert_eq!(rep.skip_counts.get(&SkipReason::CorruptRaw), Some(&1));
    assert_eq!(
        rep.skip_counts.get(&SkipReason::UnsupportedRawCodec),
        Some(&1)
    );
    assert_eq!(rep.skip_counts.get(&SkipReason::CorruptArchive), Some(&1));
    assert_eq!(rep.skip_counts.get(&SkipReason::TruncatedArchive), Some(&1));
    assert_eq!(rep.skip_counts.get(&SkipReason::DepthNanOrInf), Some(&1));
    assert_eq!(rep.skip_counts.get(&SkipReason::DepthDegenerate), Some(&1));
    assert_eq!(rep.skip_counts.get(&SkipReason::MissingLocalDir), Some(&1));
    assert!(
        rep.skip_counts
            .get(&SkipReason::MissingOptionalDepth)
            .copied()
            .unwrap_or(0)
            >= 2
    );
    assert!(
        rep.skip_counts
            .get(&SkipReason::MissingOptionalFgMask)
            .copied()
            .unwrap_or(0)
            >= 4
    );
    assert!(
        rep.skip_counts
            .get(&SkipReason::MissingOptionalExif)
            .copied()
            .unwrap_or(0)
            >= 4
    );

    // Seed a corrupt teacher overlay -> build must skip it cleanly without aborting.
    fs::create_dir_all(work.join("teachers")).expect("mkdir");
    fs::write(work.join("teachers/fixture_local_00000.afdt"), b"bad").expect("ov");

    let cam = CameraProfile::resolve("ricoh_gr4").expect("gr4");
    let mut bopts = BuildOptions::new(
        work.clone(),
        fence_path(),
        manifest_path(),
        calibration_path(),
        cam.clone(),
    );
    bopts.seed = 777;
    bopts.min_free_pct = 0.5;
    bopts.purge_raw = true;
    let cm1 = run_build(&bopts, &mut rep).expect("build 1");
    assert_eq!(cm1.total_tuples, 25);
    assert!(!work.join("shards/stale.afds.part").exists());
    assert!(!work.join("raw").exists(), "staged raw/ should be purged");
    assert!(sc_a.join("clean_full.png").is_file(), "local-dir preserved");
    assert_eq!(
        rep.skip_counts.get(&SkipReason::RecoveredPartialShard),
        Some(&2)
    );
    assert_eq!(
        rep.skip_counts.get(&SkipReason::CorruptTeacherOverlay),
        Some(&1)
    );

    let vr = run_verify(&VerifyOptions {
        work_dir: work.clone(),
        fence_path: fence_path(),
        manifest_path: manifest_path(),
        min_free_pct: 0.5,
        allow_empty: false,
        allow_missing_shards: false,
    })
    .expect("verify");
    assert!(vr.passed);
    assert_eq!(vr.oracle_obs_violations, 0);
    assert_eq!(vr.leakage_violations, 0);
    assert_eq!(vr.cross_split_group_overlaps, 0);
    assert_eq!(vr.cross_split_shard_group_overlaps, 0);
    assert_eq!(vr.physics.non_finite_values, 0);
    assert_eq!(
        vr.physics.native_raw_tuples, 10,
        "2 RAW/HDR imgs * 5 tuples"
    );
    assert!(
        vr.physics.max_native_raw_dyn_range >= 10_000.0,
        "expected >=10^4:1 HDR ratio, got {}",
        vr.physics.max_native_raw_dyn_range
    );
    assert_eq!(
        vr.physics.valid_mask_bit_counts.get("metric_depth"),
        Some(&5),
        "only clean_full has valid metric depth"
    );
    assert_eq!(vr.physics.valid_mask_bit_counts.get("fg_mask"), Some(&5));
    assert_eq!(vr.physics.valid_mask_bit_counts.get("exif"), Some(&5));
    for clip_val in vr.physics.clip_u16_values.keys() {
        assert_eq!(*clip_val, 48_497);
    }

    // Deterministic `--seed`: rebuild from scratch -> byte-identical shard SHA-256s.
    let shas1: BTreeMap<String, String> = cm1
        .shards
        .iter()
        .map(|s| (s.rel_path.clone(), s.sha256.clone()))
        .collect();
    fs::remove_dir_all(work.join("shards")).expect("rm shards");
    let mut rep2 = PipelineReport::new("ricoh_gr4", 0);
    let cm2 = run_build(&bopts, &mut rep2).expect("build 2");
    let shas2: BTreeMap<String, String> = cm2
        .shards
        .iter()
        .map(|s| (s.rel_path.clone(), s.sha256.clone()))
        .collect();
    assert_eq!(shas1, shas2, "same --seed must yield byte-identical shards");

    // Tampered shard fails `verify`.
    let first_shard = work.join(&cm2.shards[0].rel_path);
    let mut bytes = fs::read(&first_shard).expect("read");
    let last = bytes.len() - 1;
    bytes[last] ^= 0xff;
    fs::write(&first_shard, bytes).expect("tamper");
    assert!(run_verify(&VerifyOptions {
        work_dir: work.clone(),
        fence_path: fence_path(),
        manifest_path: manifest_path(),
        min_free_pct: 0.5,
        allow_empty: false,
        allow_missing_shards: false,
    })
    .is_err());

    // CLI `clean --all` wipes ephemeral outputs cleanly.
    let bin = env!("CARGO_BIN_EXE_gr-af-data");
    let st = Command::new(bin)
        .args(["clean", "--work-dir", work.to_str().unwrap(), "--all"])
        .status()
        .expect("run clean");
    assert!(st.success());
    assert!(!work.join("shards").exists());
    assert!(!work.join("canonical").exists());
    assert!(!work.join("corpus_manifest.json").exists());
}

#[test]
fn write_shard_rejects_oracle_tokens_in_obs() {
    let td = TempDir::new().expect("tmp");
    let cam = CameraProfile::resolve("ricoh_gr4").expect("gr4");
    let bad_tensor = write_shard(
        &td.path().join("bad.afds"),
        ShardWriteSpec {
            shard_id: "bad".to_string(),
            rel_path: "bad.afds".to_string(),
            kind: ShardKind::Scenenet,
            split: CorpusSplit::CorpusTrain,
            camera: &cam,
            seed: 1,
            num_samples: 1,
            valid_masks: &[ValidMask::IMAGE],
            source_counts: BTreeMap::new(),
            spdx_counts: BTreeMap::new(),
            feature_names: BTreeMap::new(),
            tensors: vec![RawTensor::u8(
                TensorGroup::Obs,
                "true_opt_pulse",
                vec![1, 1],
                vec![0],
            )],
        },
    );
    assert!(bad_tensor.is_err());

    let mut fnm = BTreeMap::new();
    fnm.insert(
        "obs.scalar".to_string(),
        vec!["ev".to_string(), "phase_gain".to_string()],
    );
    let bad_col = write_shard(
        &td.path().join("bad2.afds"),
        ShardWriteSpec {
            shard_id: "bad2".to_string(),
            rel_path: "bad2.afds".to_string(),
            kind: ShardKind::Scenenet,
            split: CorpusSplit::CorpusTrain,
            camera: &cam,
            seed: 1,
            num_samples: 1,
            valid_masks: &[ValidMask::IMAGE],
            source_counts: BTreeMap::new(),
            spdx_counts: BTreeMap::new(),
            feature_names: fnm,
            tensors: vec![RawTensor::u8(
                TensorGroup::Obs,
                "scalar",
                vec![1, 2],
                vec![0, 0],
            )],
        },
    );
    assert!(bad_col.is_err());
}

#[test]
fn all_builtin_camera_profiles_and_custom_toml_build_and_verify() {
    // Sense-check Fujifilm X-Trans 6x6 & interchangeable-lens & CDAF-only invariants.
    let x100 = CameraProfile::resolve("fuji_x100vi").expect("x100vi");
    assert_eq!(x100.cfa_pattern, CfaPattern::XTrans6x6);
    assert_eq!(x100.cfa_pattern.period(), (6, 6));
    assert!((x100.pixel_pitch_um - 3.04).abs() < 1e-6);
    assert!((x100.focal_length_mm - 23.0).abs() < 1e-6);
    assert!((x100.max_aperture_f - 2.0).abs() < 1e-6);
    assert!(x100.has_ibis);
    assert!(!x100.lens_mount.is_interchangeable());
    assert_eq!(x100.phase_sensor, PhaseSensorKind::MaskedSplitPupil);

    let xt30 = CameraProfile::resolve("fuji_xt30iii").expect("xt30iii");
    assert_eq!(xt30.cfa_pattern, CfaPattern::XTrans6x6);
    assert!((xt30.pixel_pitch_um - 3.76).abs() < 1e-6);
    assert!(!xt30.has_ibis);
    assert!(xt30.lens_mount.is_interchangeable());
    assert!(xt30.lens_mount.has_ois());
    if let LensMount::Interchangeable {
        focal_min_mm,
        focal_max_mm,
        max_aperture_wide_f,
        max_aperture_tele_f,
        ..
    } = xt30.lens_mount
    {
        assert!((focal_min_mm - 15.0).abs() < 1e-6);
        assert!((focal_max_mm - 45.0).abs() < 1e-6);
        assert!((max_aperture_wide_f - 3.5).abs() < 1e-6);
        assert!((max_aperture_tele_f - 5.6).abs() < 1e-6);
    }

    let xt30_xf23 = CameraProfile::resolve("fuji_xt30iii_xf23").expect("xt30iii_xf23");
    assert!(xt30_xf23.lens_mount.is_interchangeable());
    assert!((xt30_xf23.focal_length_mm - 23.0).abs() < 1e-6);

    let td = TempDir::new().expect("tmp");
    let reg_path = td.path().join("sources.toml");
    write_local_registry(&reg_path, false);
    let fix = td.path().join("fix/s0");
    fs::create_dir_all(&fix).expect("mkdir");
    let (w, h) = (96usize, 64usize);
    write_png_rgb(
        &fix.join("a.png"),
        w as u32,
        h as u32,
        &make_synth_rgb(w, h, 901),
    );
    let dep: Vec<u16> = (0..w * h).map(|i| (1000 + (i % w) * 30) as u16).collect();
    write_png_u16(&fix.join("a.depth.png"), w as u32, h as u32, &dep);

    let work = td.path().join("work");
    let reg = SourceRegistry::load(&reg_path).expect("load");
    let mut rep = PipelineReport::new("ricoh_gr4", 0);
    let mut dopts = DedupOptions::new(work.clone(), fence_path(), manifest_path());
    dopts.sources_filter = vec!["fixture_local".to_string()];
    dopts
        .local_dirs
        .insert("fixture_local".to_string(), td.path().join("fix"));
    dopts.min_free_pct = 0.5;
    assert_eq!(run_dedup(&reg, &reg_path, &dopts, &mut rep).unwrap(), 1);

    // Also serialize a custom camera TOML (monochrome CDAF-only body) and resolve it.
    let mut custom = CameraProfile::resolve("ref_compact_cdaf").expect("cdaf");
    custom.camera_id = "custom_mono_cdaf".to_string();
    custom.cfa_pattern = CfaPattern::Monochrome;
    let custom_path = td.path().join("custom_cam.toml");
    fs::write(&custom_path, toml::to_string_pretty(&custom).unwrap()).expect("toml");

    let mut specs: Vec<String> = CameraProfile::BUILTINS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    specs.push(custom_path.to_string_lossy().to_string());

    for spec in specs {
        let cam = CameraProfile::resolve(&spec).unwrap_or_else(|e| panic!("{spec}: {e}"));
        let _ = fs::remove_dir_all(work.join("shards"));
        let _ = fs::remove_file(work.join("corpus_manifest.json"));
        let mut bopts = BuildOptions::new(
            work.clone(),
            fence_path(),
            manifest_path(),
            calibration_path(),
            cam.clone(),
        );
        bopts.seed = 42;
        bopts.split_pupil_per_image = 1;
        bopts.min_free_pct = 0.5;
        let mut brep = PipelineReport::new(&cam.camera_id, 0);
        let cm = run_build(&bopts, &mut brep).unwrap_or_else(|e| panic!("build {spec}: {e}"));
        assert_eq!(cm.camera_id, cam.camera_id);

        let vr = run_verify(&VerifyOptions {
            work_dir: work.clone(),
            fence_path: fence_path(),
            manifest_path: manifest_path(),
            min_free_pct: 0.5,
            allow_empty: false,
            allow_missing_shards: false,
        })
        .unwrap_or_else(|e| panic!("verify {spec}: {e}"));
        assert!(vr.passed);
        assert_eq!(vr.physics.non_finite_values, 0);
        if cam.phase_sensor == PhaseSensorKind::None {
            assert_eq!(
                vr.physics.valid_mask_bit_counts.get("phase_strips"),
                None,
                "CDAF-only `{}` must never set PHASE_STRIPS",
                cam.camera_id
            );
            assert!(
                !cm.shards.iter().any(|s| s.kind == ShardKind::SplitPupil),
                "CDAF-only `{}` must omit split_pupil shards",
                cam.camera_id
            );
        }
    }
}

#[test]
fn exclude_index_and_flickr_id_dedup_across_runs() {
    let td = tempfile::tempdir().expect("tempdir");
    let reg_path = td.path().join("sources.toml");
    write_local_registry(&reg_path, false);
    let reg = SourceRegistry::load(&reg_path).expect("load reg");

    // Peer run A: 2 distinct images, one carrying a Flickr photo ID (9988776655).
    let raw_a = td.path().join("raw_a");
    fs::create_dir_all(&raw_a).expect("mkdir");
    let img_a1 = make_synth_rgb(160, 120, 9101);
    let img_a2 = make_synth_rgb(160, 120, 9102);
    write_png_rgb(&raw_a.join("a1.png"), 160, 120, &img_a1);
    fs::write(
        raw_a.join("a1.meta.json"),
        r#"{"source_url":"https://farm4.staticflickr.com/3377/9988776655_abcdef1234_z.jpg"}"#,
    )
    .expect("meta");
    write_png_rgb(&raw_a.join("a2.png"), 160, 120, &img_a2);

    let work_a = td.path().join("work_a");
    let mut da = DedupOptions::new(work_a.clone(), fence_path(), manifest_path());
    da.local_dirs.insert("fixture_local".to_string(), raw_a);
    da.min_free_pct = 0.5;
    let mut rep_a = PipelineReport::new("ricoh_gr4", 0);
    let na = run_dedup(&reg, &reg_path, &da, &mut rep_a).expect("dedup a");
    assert_eq!(na, 2);

    // Run B:
    // - b1: different pixels/SHA-256, SAME Flickr ID 9988776655 (re-encoded) -> dropped
    // - b2: exact same bytes as a2 -> dropped
    // - b3: fresh image with Flickr ID 9988776656 -> kept
    // - b4: different pixels/SHA-256, SAME Flickr ID 9988776656 (intra-run) -> dropped
    // - b5: fresh image with Flickr ID 9988776657 -> kept
    let raw_b = td.path().join("raw_b");
    fs::create_dir_all(&raw_b).expect("mkdir");
    write_png_rgb(
        &raw_b.join("b1.png"),
        160,
        120,
        &make_synth_rgb(160, 120, 9103),
    );
    fs::write(
        raw_b.join("b1.meta.json"),
        r#"{"source_url":"https://farm4.staticflickr.com/3377/9988776655_deadbeef00_o.jpg"}"#,
    )
    .expect("meta");
    write_png_rgb(&raw_b.join("b2.png"), 160, 120, &img_a2);
    write_png_rgb(
        &raw_b.join("b3.png"),
        160,
        120,
        &make_synth_rgb(160, 120, 9104),
    );
    fs::write(
        raw_b.join("b3.meta.json"),
        r#"{"source_url":"https://farm4.staticflickr.com/3377/9988776656_1111111111_z.jpg"}"#,
    )
    .expect("meta");
    write_png_rgb(
        &raw_b.join("b4.png"),
        160,
        120,
        &make_synth_rgb(160, 120, 9105),
    );
    fs::write(
        raw_b.join("b4.meta.json"),
        r#"{"source_url":"https://farm4.staticflickr.com/3377/9988776656_2222222222_o.jpg"}"#,
    )
    .expect("meta");
    write_png_rgb(
        &raw_b.join("b5.png"),
        160,
        120,
        &make_synth_rgb(160, 120, 9106),
    );
    fs::write(
        raw_b.join("b5.meta.json"),
        r#"{"source_url":"https://farm4.staticflickr.com/3377/9988776657_3333333333_z.jpg"}"#,
    )
    .expect("meta");

    let work_b = td.path().join("work_b");
    let mut db = DedupOptions::new(work_b.clone(), fence_path(), manifest_path());
    db.local_dirs.insert("fixture_local".to_string(), raw_b);
    db.exclude_indexes.push(work_a.join("dedup_index.jsonl"));
    db.min_free_pct = 0.5;
    let mut rep_b = PipelineReport::new("ricoh_gr4", 0);
    let nb = run_dedup(&reg, &reg_path, &db, &mut rep_b).expect("dedup b");
    assert_eq!(nb, 2, "only b3 and b5 should survive");
    assert_eq!(
        rep_b
            .skip_counts
            .get(&SkipReason::DuplicateIntraCorpus)
            .copied(),
        Some(3),
        "b1 (peer flickr), b2 (peer sha), and b4 (intra flickr) must be skipped"
    );

    // Build & verify clean, then tamper b5's flickr_photo_id to collide with b3
    // and assert verify fails closed on duplicate_flickr_id.
    let mut bo = BuildOptions::new(
        work_b.clone(),
        fence_path(),
        manifest_path(),
        calibration_path(),
        CameraProfile::ricoh_gr4(),
    );
    bo.min_free_pct = 0.5;
    run_build(&bo, &mut rep_b).expect("build b");
    let vo = VerifyOptions {
        work_dir: work_b.clone(),
        fence_path: fence_path(),
        manifest_path: manifest_path(),
        min_free_pct: 0.5,
        allow_empty: false,
        allow_missing_shards: false,
    };
    let vr = run_verify(&vo).expect("verify b");
    assert_eq!(vr.duplicate_flickr_id, 0);

    let idx_p = work_b.join("dedup_index.jsonl");
    let tampered = fs::read_to_string(&idx_p)
        .expect("read idx")
        .replace("9988776657", "9988776656");
    fs::write(&idx_p, tampered).expect("write tampered");
    let err = run_verify(&vo).expect_err("duplicate flickr_photo_id must fail verify");
    assert!(
        err.to_string().contains("duplicate flickr_photo_id"),
        "unexpected error: {err}"
    );
}
