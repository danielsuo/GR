---
name: source-data
description: Curate strictly permissive autofocus training corpora and run a zero-stored-data, missing-data-tolerant, zero-leakage raw-to-sensor-shard pipeline across RGB-D, linear RAW, Dual-Pixel, and photo sources. Use when adding datasets, auditing SPDX licenses, enforcing leakage fences, or generating camera-specific AF shards. Don't use for camera optics calibration (use model-lens-and-camera) or JAX model training (use train-models).
---

# Source Autofocus Training Data

Build reproducible, ephemeral sensor-space training shards from upstream raw
datasets without storing or re-hosting any dataset bytes in git. Every dataset
and optional teacher checkpoint must clear a permissive SPDX gate and a
multi-layer leakage fence before forward-optics synthesis into `obs`/`gt`
shards.

## Core Formulas & Invariants

### Four Complementary Modalities (M1–M4)

| Tier | Modality | What It Teaches | Key Caveat |
|---|---|---|---|
| M1 | Metric RGB-D / LiDAR / stereo | True occlusion edges, absolute depth, multi-plane defocus | Often indoor-biased or clipped sRGB; drop `NaN`/`Inf`/`<= 0` depth |
| M2 | 12–16-bit linear RAW (Bayer, X-Trans, low-light) | Real `10^4:1` HDR speculars, `EV -4` photon/read/row noise | Never assume 2×2 RGGB; handle 6×6 X-Trans & monochrome |
| M3 | Real Dual-Pixel / split-pupil | Authentic asymmetric pupil PSF, vignetting, crosstalk | Check license carefully; many academic DP sets are NC/custom |
| M4 | Street, portrait, eye, macro, night photos | Subject diversity, dense semantics, high-volume MoE scaling | Needs permissive pseudo-label teachers; mask absent GT bits |

### License & Zero-Storage Policy

- **Allowed SPDX only:** `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`,
  `CC0-1.0`, `CC-BY-2.0`/`3.0`/`4.0`, and verified `Public-Domain`.
- **Reject upfront (and log why):** `CC-BY-NC*`, `CC-BY-SA*`, `CC-BY-ND*`,
  research-only, custom vendor terms, and unknown/missing licenses. Apply the
  same gate to **both** datasets and optional teacher checkpoints (e.g., use an
  `Apache-2.0` depth teacher and `MIT`/`BSD` detector, never an NC variant).
- **Zero stored data:** Commit only declarative `af/data/sources.toml`,
  label-free leakage fences, and pipeline code. Stream from upstream URLs (with
  fallback mirrors) or `--local-dir` drop-ins; write atomic `.part` -> rename
  shards and pass `--purge-raw` to delete staged raw archives once verified.

### Linear-Light Radiometry & Forward-Optics Synthesis

Real optics blur **photons**, not gamma-encoded pixels. A `100×` specular point
clipped to sRGB `1.0` shrinks into a dim disc when defocused, hiding the exact
night-street false locks seen at `EV -4`:

- **Native RAW (`NATIVE_RAW = 1`):** Subtract optical-black pedestal, divide by
  white level, stay in linear photon space (`L_lin = (DN - black) / (white - black)`).
  Preserve CFA layout: Bayer 2×2 uses 2-px-aligned crops (50% green); X-Trans
  6×6 uses 6-px-aligned crops (20/36 = 55.6% green) so green-site PDAF spacing
  is not corrupted.
- **sRGB fallback (`NATIVE_RAW = 0`):** Apply exact piecewise inverse sRGB
  (`c / 12.92` for `c <= 0.04045`, else `((c + 0.055) / 1.055)^2.4`) plus
  calibrated inverse-tonemap highlight expansion, and tag `NATIVE_RAW = 0` so
  models and audits can distinguish synthetic HDR from true RAW.
- **Single photon draw:** Render noiseless layered defocus once per optical
  step, then draw shot + read + row noise **once** per exposure and share that
  draw across every derived feature (raw strip, pyramid, correlation, CDAF).
  Drawing noise twice falsely inflates SNR by `sqrt(2)`.
- **Split-pupil shift:** Synthesize L/R strips with `d_px = Δz' / K_pd`, where
  `K_pd = (3π / 4) * N * p / b`, across the target EV ladder (e.g.
  `[+12, +6, +2, 0, -2, -4]`), aperture range, and 1/2/3-step focus trajectories.

### Multi-Layer Zero-Leakage Gate (Fail-Closed)

Never read cached benchmark `val` or `holdout` pixels during ingestion. Gate
every candidate against a label-free fence (`af/data/bench_leakage_fence.json`
+ `data/manifest.json`) in order:

1. **Source / group blocklist:** Entire benchmark datasets, rooms, video
   sequences, photo IDs, normalized URLs, and author/owner IDs or slugs.
2. **Exact digest:** Raw upstream and decoded image `SHA-256`.
3. **Perceptual hash:** Require Hamming distance `dHash64 >= 11` **and**
   `pHash64 >= 12` across `orig`, `hflip`, and multi-crop views.
4. **Grouped split:** Hash `group_key = (source, room_or_seq_or_author)` to
   assign a deterministic `95/5` `corpus_train` / `corpus_val` split so
   adjacent frames or sibling photos never straddle splits.

### Missing-Data Tolerance & `valid_mask`

Offline mirrors, HTTP `404`/`410`/`429`/`5xx`, timeouts, truncated archives,
corrupt images, `NaN`/`Inf` depth, and missing optional annotations must never
abort a run. Skip bad records, ignore `.part` shards, record typed `SkipReason`
counts in `pipeline_report.json`, and emit a per-sample `valid_mask` bitmask
(defined in [`af/scripts/af_common.py`](../../scripts/af_common.py);
overridable via `corpus_manifest.json` `valid_mask_bits`):

| Bit | Name | Meaning | Bit | Name | Meaning |
|---:|---|---|---:|---|---|
| `1<<0` | `defocus` | Signed `defocus_um` / `defocus_steps` | `1<<5` | `teacher_prior` | Optional teacher `mu`/`sigma` |
| `1<<1` | `phase_obs` | L/R phase strips present in `obs` | `1<<6` | `exif_meta` | Exposure/lens EXIF present |
| `1<<2` | `depth_metric` | Valid finite `depth_m > 0` | `1<<7` | `native_raw` | Unclipped linear RAW source |
| `1<<3` | `fg_mask` | Foreground occupancy label | `1<<8` | `confidence` | Reliability / in-focus label |
| `1<<4` | `subject_box` | Face/head/eye/subject box | `1<<9` | `dfd_pair` | 2–3 frame LV defocus sequence |

**Fail closed ONLY on:** unapproved/missing SPDX, missing/corrupt leakage fence,
oracle/GT key inside `obs`, `holdout` record in training, `0` usable items
(unless `--allow-empty`), or explicit `--strict`.

## Workflow & Commands

1. Audit candidate source & teacher SPDX; append accepted and rejected entries
   with license URLs to `af/data/sources.toml`.
2. Run the existing manifest & leakage self-test, then invoke
   [`af/scripts/fetch_data.sh`](../../scripts/fetch_data.sh) (wraps
   `gr-af-data run` from `af/data/`, or `--smoke` when offline).
3. Inspect `pipeline_report.json` and `fetch_report.md` for `SkipReason` counts,
   `valid_mask` coverage, and per-shard `SHA-256`.

```bash
# Offline deterministic fixture shards (no network, no stored datasets)
./af/scripts/fetch_data.sh --camera ricoh_gr4 --out-dir /tmp/af_smoke_gr4 --seed 20261224 --smoke

# Full raw-to-final pipeline via af/data (gr-af-data), purging staged raw files
./af/scripts/fetch_data.sh --camera ricoh_gr4 --sources af/data/sources.toml \
  --out-dir /tmp/af_corpus_gr4 --seed 20261224 --purge-raw

# Verify benchmark manifest & leakage-gate self-test offline
python3 -B train/leakage.py --bench-manifest data/manifest.json --self-test
```

## Worked Examples

- **Masked-PDAF compact (Ricoh GR IV, `ricoh_gr4`):** `18.3 mm f/2.8`,
  `3.76 µm` Bayer 2×2, `K_pd = 24.81 µm/px`, `62.53%` PDAF coverage. Emit
  `9×116` L/R strips clipped at `48,497` plus `128×96` defocused LV. For
  peripheral ROIs outside the `62.53%` zone, omit `phase_l`/`phase_r` and clear
  `PHASE_OBS` (`1<<1`) while keeping `DFD_PAIR` (`1<<9`). (For X-Trans 6×6
  compacts like `fuji_x100vi` / `fuji_xt30iii`, align RAW crops to 6 px and
  use `144`- / `128`-px green-site strips clipped at `16,383`.)
- **Dual-Pixel + VCM mirrorless (`ref_ff_dualpixel`):** `50 mm f/1.4`,
  `6.00 µm` Bayer 2×2, `K_pd = 19.79 µm/px`, `100%` pair density, `90%`
  coverage. Emit `16×160` L/R strips (`adc_clip = 16,383`) and `192×128` LV at
  `240 Hz` phase / `120 Hz` LV. Prioritize M3 real Dual-Pixel + M2 linear RAW
  because `f/1.4` produces wide bokeh discs (`CoC` saturates quickly off-focus).
- **CDAF-only compact (`ref_compact_cdaf`):** `23 mm f/2.0`, `3.91 µm`, zero
  phase pixels. Omit `phase_l`/`phase_r` on every sample (`PHASE_OBS = 0`) and
  synthesize 2–3 frame `160×120` defocused LV trajectories (`DFD_PAIR = 1`)
  with known `delta_step` probes (e.g. `±4` steps = `±34 µm`) and dual-band
  CDAF sharpness stats.

## Verification Checklist

- [ ] Every dataset and teacher has a verified permissive SPDX entry (rejections logged).
- [ ] Zero dataset blobs, images, or `.part` shards staged in git (`python3 scripts/check_clean.py`).
- [ ] Leakage fence checked IDs, rooms/sequences, authors, SHA-256, and `dHash64 >= 11` / `pHash64 >= 12` (`orig + hflip + multi-crop`).
- [ ] `corpus_train` and `corpus_val` share zero `group_key` values.
- [ ] `obs` contains strictly observable keys; `valid_mask` clears every absent optional channel.
- [ ] `pipeline_report.json` accounts for every skipped file/record via typed `SkipReason`.

## Anti-Patterns

- **Committing or mirroring raw datasets:** Creates license drift and repo bloat; ship the deterministic pipeline instead.
- **Random per-image splitting:** Leaks near-identical frames from the same room, burst, or photographer across `train`/`val`.
- **Blurring sRGB directly or dropping `hflip` hashes:** Destroys HDR specular bokeh physics and misses mirrored benchmark duplicates.
- **Filling missing labels with `0.0` without clearing `valid_mask`:** Trains the model to predict zero defocus/depth/foreground on unlabeled samples.
- **Aborting the whole run on one 404 or `NaN` depth pixel:** Public URLs rot; degrade cleanly with `SkipReason` and fail closed only on safety/license/leakage invariants.
