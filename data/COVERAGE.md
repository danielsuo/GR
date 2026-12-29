# Ricoh GR AF Benchmark Suite (`ricoh-gr-af-bench-v1`) — Coverage & Provenance

Real-photograph metric-depth RGB-D, human street/portrait detection, and Ricoh GR raw DNG
sensor noise/MTF50 calibration suite. Structured to copy 1:1 into `github.com/libimg/camera/data/`:
top-level metadata and `fetch_and_verify.py` are git-committable (`<= 2 MiB`, zero binary blobs);
all downloaded/standardized binaries and third-party published PTC tables live under gitignored
`cache/{rgbd,human,dng}/` (`<= 2.5 GB`).

## 1. Suite Totals & Split Lock

- **Split lock SHA-256:** `a26103a9d642c133583b86dcf35a4d68b2f0951716f54ea4ebd53d48feafdcde`
- **`sensor_noise_calibration.json` SHA-256:** `62ec29515ee7337d8c72e110bb8bff3f3cdb9ac28d50eebb85639f5ebad73ad6`
- **RGB-D metric-depth scenes:** **150** across **5** datasets (4 independent labs) and **54** disjoint physical scene groups — `45` train (30.0%) / `30` val (20.0%) / `75` holdout (50.0%), **0** cross-split scene leakage.
- **Human street/portrait scenes:** **80** across **2** datasets and **80** disjoint scene/author groups — `24` train (30.0%) / `16` val (20.0%) / `40` holdout (50.0%), **0** cross-split leakage.
- **Human GT boxes:** **692** total (`person=306`, `head=233`, `face=88`, `eye=65`).
- **Ricoh GR raw `.DNG` samples:** **14** real 14-bit camera-written DNGs (10 GR III `KB588`, 3 GR IIIx `KB609`, 1 GR IV Monochrome `KB636`-family; 0 Bayer GR IV — flagged unavailable below) + **5** cached external PTC reference files.
- **Offline CI fixture:** `fixture_smoke_64x64` (CC0-1.0 synthetic 64×64, `1.5 m` FG / `4.0 m` BG / 4 `NaN` corners; generated deterministically on the fly into `$TMPDIR` and checked against `manifest.json` `rgb_sha256`/`depth_sha256`, never checked in; excluded from benchmark counts and splits).
- **Verified asset SHA-256s:** `401` (`2` fixture + `300` RGB-D PNG/f32 + `80` human PNG + `14` DNG + `5` external refs), plus `sensor_noise_calibration.json`.

```bash
# Offline CI (zero cache required, pure Python 3 stdlib)
python3 fetch_and_verify.py --fixture-only

# Full offline verification (pure Python 3 stdlib; optional numpy fast-path)
python3 fetch_and_verify.py --verify-only --cache-dir ./cache

# Idempotent fetch-if-missing + full verification (respects $GR_DATA_DIR)
GR_DATA_DIR=/path/to/cache python3 fetch_and_verify.py
```

## 2. Metric-Depth RGB-D Pack (`cache/rgbd/`)

Format: 8-bit sRGB PNG (`<id>.png`) + raw IEEE-754 `f32` little-endian row-major `H×W` metric
depth in meters (`<id>.depth.f32`), invalid/Inf/zero/negative pixels masked as quiet `NaN`.
Every `target_roi` has `>= 92%` valid finite depth in `[0.06, 100.0] m` (exceeding the `90%` gate)
and relative depth IQR `(p75 - p25) / median <= 0.15`.

### 2.1 Datasets & Licenses

| Dataset | `depth_source` | Resolution (ds) | Groups | Train | Val | Holdout | Total | License |
|---|---|---|---:|---:|---:|---:|---:|---|
| `middlebury_2014` | `calibrated_stereo` | ~1440×994 (2×) | 21 | 6 | 5 | 12 | 23 | Middlebury-Stereo-Open-Citation (permission to use and publish with citation) |
| `middlebury_2021` | `calibrated_stereo` | 960×540 (2×; 3/38 `midd2021_ladder*` portrait 540×960) | 11 | 11 | 8 | 19 | 38 | Middlebury-Stereo-Open-Citation (permission to use and publish with citation) |
| `diode_val` | `laser_lidar` | 1024×768 (1×) | 6 | 12 | 6 | 18 | 36 | MIT |
| `eth3d_dslr` | `laser_lidar` | 1008×672 (6×) | 8 | 8 | 6 | 14 | 28 | CC-BY-NC-SA-4.0 |
| `bop_hope` | `structured_light` | 960×540 (2×) | 8 | 8 | 5 | 12 | 25 | CC-BY-NC-SA-4.0 (per hope/dataset_info.md; HF mirror card lists cc-by-sa-4.0) |

Physical-scene grouping rules (zero leakage):
- **Middlebury 2014:** trailing digits stripped (`Sword1`/`Sword2` → `midd2014_sword`); `Playroom`/`Playtable` merged into `midd2014_play`.
- **Middlebury 2021:** trailing digits stripped (`chess1/2/3` + all `ambient/` `T0`/`F0`/`L0` exposures → `midd2021_chess`).
- **DIODE val:** grouped by `scene_00019..00024` (1 indoor + 1 outdoor per split); target ROIs gated `>= 0.6 m` (FARO Focus S350 spec min range).
- **ETH3D DSLR:** grouped by scene (`pipes`, `meadow`, `office`, `terrace`, `courtyard`, `playground`, `kicker`, `delivery_area`); distorted `_dslr_jpg` paired with matching distorted `_dslr_depth` (pixel-exact alignment verified visually).
- **BOP HOPE:** grouped by the 8 physical household/office environments (`hope_env_1..8`, 5 configs × up to 5 lighting variations each, verified against `hope/dataset_info.md` and contact sheet); target ROIs gated `<= 3.0 m` (RealSense D415 calibrated range).
- **Excluded:** Google Dual-Pixel (DPMVD) — excluded from strict metric-depth because its README specifies unknown absolute metric scale.

### 2.2 PDAF Box Geometry (Strict Containment)

From Phase 2A `ZafOperationConfig` normalized by `(2,949,120, 1,966,080)` (1D horizontal L/R masked PDAF, center-to-center):
- **IMX293 (GR III / GR IIIx, 26.35%):** `x ∈ [0.24916653, 0.75099996]`, `y ∈ [0.23750000, 0.76250000]` (`16×11`, `2,761` L/R pairs).
- **IMX571 (GR IV, 62.53%):** `x ∈ [0.06136949, 0.93927646]`, `y ∈ [0.14462229, 0.85683136]` (`16×15`, `6,795` L/R pairs).
- Every RGB-D `target_roi` is **strictly** inside IMX293 (`pdaf_center_imx293`), **strictly** inside IMX571 and **disjoint** from IMX293 (`pdaf_mid_imx571_only`), or **strictly disjoint** from IMX571 (`pdaf_outer_cdaf_only`, placed in `y ∈ [0.016, 0.114]` or `[0.885, 0.983]`, also outside the `±½`-band edge-to-edge margin).

### 2.3 RGB-D Regime Coverage Matrix

| Regime tag | Train | Val | Holdout | Total | Quantitative criterion |
|---|---:|---:|---:|---:|---|
| `dist_macro_close` | 5 | 2 | 6 | 13 | `0.06 <= z < 0.5 m` (RealSense D415, 0.403–0.499 m) |
| `dist_near_portrait` | 10 | 6 | 19 | 35 | `0.5 <= z < 1.5 m` |
| `dist_street` | 19 | 14 | 32 | 65 | `1.5 <= z <= 8.0 m` |
| `dist_far_infinity` | 11 | 8 | 18 | 37 | `8.0 < z <= 100.0 m` |
| `pdaf_center_imx293` | 19 | 13 | 31 | 63 | Entire ROI inside IMX293 26.35% box |
| `pdaf_mid_imx571_only` | 14 | 9 | 24 | 47 | Entire ROI inside IMX571 62.53%, disjoint from IMX293 |
| `pdaf_outer_cdaf_only` | 12 | 8 | 20 | 40 | Entire ROI disjoint from IMX571 62.53% box |
| `fg_busy_bg` | 20 | 10 | 27 | 57 | `bg_depth - fg_depth >= 1.0 m`, `bg_grad_rms >= 0.045`, `>= 0.85 * fg_grad_rms` |
| `horizontal_dominant` | 16 | 8 | 20 | 44 | `E_gy / E_gx >= 3.5`, `grad_y_rms >= 0.025` (1D H-PDAF blind spot) |
| `periodic_aliasing` | 10 | 6 | 19 | 35 | `(acx >= 0.35 & gx_rms >= 0.025)` or `(acy >= 0.50 & gy_rms >= 0.025)` |
| `low_contrast` | 11 | 6 | 19 | 36 | `luma_std <= 0.028`, `grad_rms <= 0.012`, `p95-p5 <= 0.095` |
| `hdr_specular` | 16 | 10 | 23 | 49 | `p99.9 >= 0.95`, `med <= 0.45`, `DR >= 8×`, `0.0002 <= spec_frac <= 0.18` |
| `dark_point_specular` | 4 | 1 | 6 | 11 | `med <= 0.24`, `p99.9 >= 0.92`, `DR >= 18×`, `spec_frac <= 0.10` |
| `dim_low_light` | 8 | 4 | 12 | 24 | `srgb_luma_median <= 0.20` (incl. Middlebury 2021 `T0`/`L0` dim) |
| `strong_backlight` | 11 | 6 | 18 | 35 | `surround_p80_lin / fg_med_lin >= 5.0`, `surround_p92_lin >= 0.45`, `fg_med_lin <= 0.12` |

- **Observed `subject_depth_m` span:** `0.4030 m` to `23.8281 m`.
- **Horizontal-axis periodic aliasing (`acx >= 0.35`):** `28` of `35` `periodic_aliasing` scenes directly alias along the 1D horizontal L/R PDAF axis.
- **Linear radiance & specular boost metadata:** Every scene carries `radiance_metadata` (`srgb_iec61966_2_1`, linear luma percentiles, `specular_threshold_linear=0.88792`, `specular_pixel_fraction`, `specular_hotspot_clusters`, `specular_boost_linear`, `specular_boost_source`). `3` Middlebury 2021 `ambient/` scenes carry empirically measured multi-exposure bracket boosts (`measured_multi_exposure_bracket`, paired against short-exposure `im0e0.png`); single-exposure clipped SDR scenes are explicitly labeled `recommended_inverse_tonemap_heuristic`. Note: `dark_point_specular` captures dark/low-key indoor/outdoor/flash/angled-light metric-depth scenes (not exclusively outdoor midnight neon); outdoor night street photos appear in the human `dim_night` pack, and `sim/world` can scale linear radiance to `-4..+2 EV` while applying `specular_boost_linear` for realistic bokeh circles.

## 3. Human Street/Portrait Eval Pack (`cache/human/`)

Standardized to 8-bit sRGB PNG (`max(W, H) <= 1024`). Open Images V5 val provides direct
human-annotated `person`/`head`/`face`/`eye` boxes (`IsDepiction=1`, `IsGroupOf=1`, and
non-identity EXIF/Rotation entries excluded; grouped by author hash). COCO val2017 provides
human-annotated `person` boxes + 17 keypoints (`NoDerivs` licenses 3 & 6 excluded); COCO
`head` boxes are explicitly tagged `source_kind: "keypoint_derived_from_gt"` (from `>= 3`
labeled facial keypoints, clipped to the person box).

| Dataset | Train | Val | Holdout | Total | Licenses |
|---|---:|---:|---:|---:|---|
| `open_images_v5_val` | 14 | 9 | 23 | 46 | CC-BY-2.0 (46) |
| `coco_val2017` | 10 | 7 | 17 | 34 | CC-BY-2.0 (18), CC-BY-NC-2.0 (1), CC-BY-NC-SA-2.0 (1), CC-BY-SA-2.0 (14) |

| Human regime tag | Train | Val | Holdout | Total |
|---|---:|---:|---:|---:|
| `bright` | 10 | 7 | 17 | 34 |
| `dim_night` | 6 | 3 | 8 | 17 |
| `backlit` | 9 | 7 | 15 | 31 |
| `profile_angled` | 12 | 9 | 19 | 40 |
| `partially_occluded` | 18 | 13 | 31 | 62 |
| `small_street_distance` | 9 | 7 | 14 | 30 |
| `multi_person` (bonus) | 13 | 10 | 21 | 44 |

- **Known Open Images V5 overlapping GT boxes (retained verbatim):** `oi_058fb6cfa9a0874c` contains one `person_girl`/`person_man` pair with IoU `0.85`, and `oi_01c04124383a9a02` contains two overlapping `face` pairs with IoU `~0.6`. Downstream detector recall scorers should account for or deduplicate these pairs as appropriate.
- **Transport note:** DIODE URLs use `https://diode-dataset.s3.amazonaws.com`; COCO `source_url` entries remain `http://images.cocodataset.org` because its HTTPS endpoint fails TLS certificate hostname verification (every downloaded JPEG is verified against `upstream_sha256`).

## 4. Ricoh GR Raw DNG Noise & MTF50 Calibration (`sensor_noise_calibration.json`)

All 14 camera-written DNGs are **DNG 1.2.0.0, 14-bit ITU-T T.81 SOF3 lossless JPEG** and
**omit Adobe DNG `NoiseProfile` (tag 51041)**. Every file was decoded byte-exact to `FFD9` EOI
for: (a) 5σ-clipped top masked optical-black (OB) read noise outside `ActiveArea`, (b) robust
IRLS flat-patch photon-transfer curve (PTC) on plane-detrended 16×16 blocks and 2D diagonal
Haar-HH, and (c) 4×-oversampled natural slanted-edge MTF50 (raw linear green-quincunx for
Bayer, full plane for Monochrome; lower bound vs a lab ISO-12233 chart).

| Sample ID | Model | ISO (eff) | HC | f/# | BL / WL | OB σ (DN) | PTC `g_det` (DN/e⁻) | PTC `g_hh` | PTC `rn` (DN) | `R²` (rel RMSE) | Best MTF50 (cy/px) | License |
|---|---|---:|:---:|---:|---|---:|---:|---:|---:|---|---:|---|
| `gr3_rpu_iso100` | RICOH GR III | 100 (100) | N | 5.0 | 64/16314 | 1.815 | 0.714 | 0.617 | 0.00 | 0.9970 (2.8%) | — | CC0-1.0 |
| `gr3_immich_iso100` | RICOH GR III | 100 (100) | N | 5.0 | 64/16315 | 1.992 | 0.893 | 0.841 | 0.86 | 0.9985 (7.6%) | 0.1863 | Public-Domain-per-README |
| `gr3_pixls51870_iso200` | RICOH GR III | 200 (100) | Y | 2.8 | 64/16314 | 1.821 | 0.644 | 0.633 | 1.48 | 0.9978 (4.0%) | 0.2957 | CC-BY-SA-4.0 |
| `gr3_pb12_iso100` | RICOH GR III | 100 (100) | N | 2.8 | 64/16312 | 2.370 | 0.842 | 0.708 | 2.60 | 0.9955 (12.8%) | — | public_review_sample_local_eval_only |
| `gr3_pb01_iso200` | RICOH GR III | 200 (100) | Y | 4.0 | 64/16312 | 2.271 | 0.730 | 0.678 | 0.00 | 0.9443 (10.6%) | 0.3356 | public_review_sample_local_eval_only |
| `gr3_pb04_iso200_f8` | RICOH GR III | 200 (100) | Y | 8.0 | 64/16312 | 2.268 | 0.761 | 0.684 | 0.90 | 0.9921 (9.8%) | 0.2624 | public_review_sample_local_eval_only |
| `gr3_pb27_iso320` | RICOH GR III | 320 (160) | Y | 2.8 | 128/16249 | 2.918 | 1.153 | 0.993 | 0.00 | 0.9679 (9.1%) | 0.2002 | public_review_sample_local_eval_only |
| `gr3_pb33_iso400` | RICOH GR III | 400 (200) | Y | 2.8 | 128/16122 | 3.398 | 1.318 | 1.243 | 0.00 | 0.9686 (8.3%) | 0.1155 | public_review_sample_local_eval_only |
| `gr3_pb02_iso500_hc` | RICOH GR III | 500 (250) | Y | 4.0 | 256/15867 | 3.570 | 1.587 | 1.475 | 3.51 | 0.9931 (7.1%) | 0.2809 | public_review_sample_local_eval_only |
| `gr3_pb44_iso500_native` | RICOH GR III | 500 (500) | N | 4.0 | 512/15355 | 6.620 | 2.532 | 2.229 | 0.00 | 0.9749 (12.0%) | 0.3533 | public_review_sample_local_eval_only |
| `gr3x_rpu_iso100` | RICOH GR IIIx | 100 (100) | N | 4.0 | 64/16315 | 1.876 | 0.753 | 0.705 | 0.00 | 0.9975 (6.0%) | 0.1011 | CC0-1.0 |
| `gr3x_pixls43642_iso1250` | RICOH GR IIIx | 1250 (625) | Y | 4.0 | 512/15358 | 6.990 | 2.392 | 2.210 | 2.92 | 0.9910 (5.6%) | 0.2691 | CC-BY-SA-4.0 |
| `gr3x_pixls57252_iso1600` | RICOH GR IIIx | 1600 (800) | Y | 2.8 | 512/15353 | 9.507 | 3.914 | 3.334 | 4.36 | 0.9721 (8.1%) | — | CC-BY-SA-4.0 |
| `gr4mono_rapidraw2214_iso320` | RICOH GR IV Monochrome | 320 (160) | Y | 7.1 | 64/16317 | 1.752 | 0.596 | 0.541 | 2.19 | 0.9780 (7.7%) | 0.1813 | public_issue_sample_local_eval_only |

### 4.1 Key Empirical Findings & Honest Gaps

- **Highlight Correction 1-stop pull:** Native-gain DNGs carry `BaselineExposure ≈ -0.51..-0.59 EV`; Highlight-Correction DNGs pull analog gain by 1 stop (`+0.41..+0.49 EV`). Compare `gr3_pb02_iso500_hc` (`BL=256, WL=15867, g=1.587`) vs `gr3_pb44_iso500_native` (`BL=512, WL=15355, g=2.532`).
- **Optical-black vs active-area PPU raw NR:** At effective ISO `>= 500–800`, top masked OB rows remain white noise (`OB_std ≈ diff_stride2_sigma`, e.g. `6.99 DN` on GR IIIx ISO 1250 and `9.51 DN` on ISO 1600) while active-area PTC intercepts drop to `2.92 DN` and `4.36 DN`, consistent with Ricoh PPU companion-ISP baked-in raw NR. Where a scene lacks deep shadows, `rn_ptc` clamps to `0.00 DN`; use `optical_black_top.std_dn_5sig` (or cached published PTC) for the read-noise floor.
- **MTF50 baselines (natural edges):** GR III `0.3533 cy/px` (`90.2 lp/mm`, f/4, `gr3_pb44_iso500_native`; clean knife edge; note `gr3_pb01_iso200`'s `0.3356` crop showed a faint dark seam on visual inspection, while `gr3_pixls51870_iso200` `0.2957` and `gr3_pb04_iso200_f8` `0.2624` are clean single-step edges), GR IIIx `0.2691 cy/px` (`68.7 lp/mm`, f/4, `gr3x_pixls43642_iso1250`), GR IV Monochrome `0.1813 cy/px` (`48.2 lp/mm`, f/7.1, `gr4mono_rapidraw2214_iso320`).
- **Cross-check vs cached PhotonsToPhotos:** GR III eff-ISO 100 (`gr3_pixls51870_iso200`) shot gain `+0.43%`, read σ `-8.20%`; GR IV Mono eff-ISO 160 shot gain `+4.53%`, read σ `+10.21%`.
- **High-ISO (`3200..204800`) & Bayer GR IV (`KB636`) gaps (zero fabricated numbers):**
  - No public **Bayer color GR IV** `.DNG` was reachable without auth/anti-bot (`raw.pixls.us` 404; `dpreview`, `imaging-resource`, `ephotozine`, `amateurphotographer`, `pentaxforums` HTTP 403; `photographyblog`, `cameralabs` 404; `ricoh-imaging.co.jp` JPEG-only; Wikimedia/Flickr 0 DNGs; `web.archive.org` 503). Full `probe_log` is recorded in `sensor_noise_calibration.json`.
  - `photographyblog.com` GR III ISO `800..102400` shots are JPEG-only (`.dng` returns 404). Thus empirical DNG PTC spans nominal ISO `100..500` (GR III), `100..1600` (GR IIIx, shared IMX293), and `320` (GR IV Monochrome, eff ISO 160).
  - Full-range **published PTC curves** are cached exclusively in **gitignored** `cache/dng/external_refs/published_ptc_reference.json` (never copied verbatim into committed files to preserve license hygiene): PhotonsToPhotos 14-bit `RN_ADU`/`RN_e`/`PDR` (Copyright William J. Claff, All Rights Reserved — GR III ISO `100..102400` [31 pts], GR IV ISO `100..204800` [34 pts], GR IV Monochrome ISO `160..409600` [35 pts]) and darktable `noiseprofiles.json` (GPL-3.0-or-later — GR III `100..102400` [31], GR IIIx `100..102400` [31], GR IV `100..204800` [34]).
  - Note on `cache/dng/` licensing: 5 DNGs are openly redistributable (`CC0-1.0` / `CC-BY-SA-4.0`); the remaining 9 (`photographyblog` review samples, `immich` test-asset, `RapidRAW#2214` issue sample) are flagged `open_redistributable: false` and kept strictly in gitignored `cache/dng/` for local evaluation only.

## 5. Reproducibility Notes

- `fetch_and_verify.py` verifies `100%` of SHA-256s, PNG IHDR dimensions, full-frame IEEE-754 `f32` LE finiteness/positivity, ROI depth validity/medians, strict PDAF zone containment, quantitative regime-tag thresholds, non-empty `train`/`val`/`holdout` counts, `split_lock_sha256`, zero cross-split leakage, human box/keypoint bounds, raw DNG TIFF/EXIF tags, recomputed PTC residuals (`fit_detrend` & `fit_haar_hh`), `iso_coverage_matrix` consistency, zero orphan files in `cache/`, and disk budgets (`<= 2 MiB` committable, `<= 2.5 GB` total).
- Note: re-materializing PNGs from upstream with a different `Pillow`/`libpng`/`zlib` version can change compressed PNG bytes even when decoded pixels match; `human_scenes` also records `upstream_sha256` for the raw JPEG, and `PhotonsToPhotos` live HTML pages may change SHA-256 if upstream adds new cameras later.
