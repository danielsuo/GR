# `af/data` (`gr-af-data`)

Fault-tolerant, camera-agnostic, raw-to-final autofocus training dataset pipeline.

**Zero datasets or media blobs are stored or re-hosted in this repository.**
`gr-af-data` regenerates ephemeral forward-optics sensor shards (`AFDSHD01`,
`.afds`) directly from upstream raw URLs declared in `af/data/sources.toml` or
user-supplied `--local-dir` drop-ins, and supports `--purge-raw` and `clean` to
discard staged downloads once shards finalize.

## Quick start

```bash
# Build the CLI
cargo build --release -p gr-af-data

# End-to-end run on a subset of sources (defaults to --camera ricoh_gr4)
./target/release/gr-af-data run \
  --work-dir /path/to/ephemeral_corpus \
  --sources poly_haven_hdri,tum_rgbd,dpdd_local \
  --camera ricoh_gr4 \
  --purge-raw

# Or run stages independently (each is idempotent and resumable)
gr-af-data fetch  --work-dir /path/to/corpus --concurrency 16
gr-af-data dedup  --work-dir /path/to/corpus --raw-python /path/to/venv/bin/python
# Optional permissive teacher overlay stage (safe to skip):
python3 af/data/tools/label_teachers.py --work-dir /path/to/corpus \
  --yunet-onnx /path/to/face_detection_yunet_2023mar.onnx --yunet-spdx MIT
gr-af-data build  --work-dir /path/to/corpus --camera ricoh_gr4 --seed 20261225 --purge-raw
gr-af-data verify --work-dir /path/to/corpus
gr-af-data clean  --work-dir /path/to/corpus --raw   # or --canonical / --shards / --all
```

To supply a local permissive folder (RGB, RGB-D, uncompressed DNG/TIFF,
Radiance `.hdr`, `.exr`, `.pfm`, 16-bit Bayer `.pgm`, or `.arw`/`.raf`/`.cr2`
with `--raw-python`):

```bash
gr-af-data run --work-dir /path/to/corpus --offline \
  --sources local_custom --local-dir local_custom=/path/to/my_captures
```

`--purge-raw` only removes staged downloads under `<work-dir>/raw/`; it never
deletes a user-supplied `--local-dir`.

## Camera profiles (`--camera`)

`gr-af-data` is camera-agnostic and records `camera_id`, `lens_id`,
`cfa_pattern`, `has_ibis`, `has_ois`, `has_phase_sensor`, and the full
`CameraProfile` in every `AFDSHD01` shard header:

| Preset | CFA | Pixel pitch | Lens / Mount | Phase sensor | Stabilization |
|---|---|---|---|---|---|
| `ricoh_gr4` (default) | Bayer RGGB | 3.76 µm | Fixed 18.3 mm f/2.8 | Masked PDAF (exact `gr4_plant`) | IBIS |
| `ricoh_gr3` | Bayer RGGB | 3.91 µm | Fixed 18.3 mm f/2.8 | Masked PDAF | IBIS |
| `ricoh_gr3x` | Bayer RGGB | 3.91 µm | Fixed 26.1 mm f/2.8 | Masked PDAF | IBIS |
| `fuji_x100vi` | X-Trans 6×6 | 3.04 µm | Fixed 23 mm f/2 | Masked PDAF | IBIS |
| `fuji_xt30iii` | X-Trans 6×6 | 3.76 µm | X-mount XC 15–45 mm f/3.5–5.6 | Masked PDAF | Lens OIS |
| `fuji_xt30iii_xf23` | X-Trans 6×6 | 3.76 µm | X-mount XF 23 mm f/2 | Masked PDAF | None |
| `ref_ff_dualpixel` | Bayer RGGB | 6.00 µm | Interchangeable 50 mm f/1.8 | Dual-Pixel | IBIS |
| `ref_compact_cdaf` | Bayer RGGB | 2.40 µm | Fixed 8.8 mm f/1.8 | None (CDAF-only) | None |

Pass `--camera path/to/camera.toml` for a custom body/lens profile. On
CDAF-only cameras, `split_pupil` shards are omitted and
`ValidMask::PHASE_STRIPS` is strictly `0`.

## Licensing, leakage gate, and fault tolerance

- **Strict permissive SPDX only** (`Apache-2.0`, `MIT`, `BSD-2-Clause`,
  `BSD-3-Clause`, `CC0-1.0`, `CC-BY-2.0/3.0/4.0`, `CC-PDM-1.0`,
  `Public-Domain`, `Unlicense`). `CC-BY-NC`, `CC-BY-SA`, `CC-BY-ND`, research-only, custom,
  and unknown licenses fail closed on datasets, annotations, and teacher
  overlays. Evaluated-and-rejected sources are logged in `sources.toml` under
  `[[rejected_sources]]`. COCO 2017 retains strictly Flickr license IDs `4` and
  `8`; Open Images filters every row against its per-image license CSV.
- **Un-bypassable zero-leakage gate**: loads the label-free
  `af/data/bench_leakage_fence.json` (230 entries: 150 RGB-D + 80 human) and
  verifies its `manifest_sha256` against `data/manifest.json` without ever
  reading cached benchmark pixels. Blocks forbidden dataset families,
  rooms/scenes, image IDs, authors/Flickr owners, Flickr photo IDs, URLs, exact
  SHA-256, and perceptual near-duplicates (`dHash64 >= 11`, `pHash64 >= 12`
  across `orig + hflip + multi-crop`, 9 views).
- **Deterministic `95/5` split**: `corpus_train` / `corpus_val` assigned by
  SHA-256 of `(source_id, group_id)` (room, 3D environment, scene, or author;
  TartanAir V2 groups by top-level environment so sibling trajectories stay in
  the same split),
  independent of ingestion order or missing files. Deduplicates by both
  `raw_sha256` and `flickr_photo_id` (catching re-encoded Flickr photos shared
  across COCO and Open Images); pass `--exclude-index <peer/dedup_index.jsonl>`
  (repeatable; also excludes exact `(dhash64, phash64)` pairs) when sharding `dedup` across multiple machines, and `verify`
  enforces zero duplicate `raw_sha256` or `flickr_photo_id`.
- **Missing-data tolerance**: offline sources, HTTP `404`/`410`/`429`/`5xx`,
  timeouts, checksum mismatches, missing `--local-dir`, truncated/corrupt
  archives, corrupt images/RAWs, `NaN`/`Inf`/degenerate depth maps, missing
  optional annotations/teachers/EXIF, and interrupted `.part` files never panic
  or abort. Every skip is recorded under a typed `SkipReason` in
  `pipeline_report.json`, and absent channels are cleared in per-sample
  `meta.valid_mask`. The pipeline fails closed **only** on unapproved/missing
  SPDX, missing/corrupt leakage fence, `0` usable items (unless
  `--allow-empty`), or explicit `--strict`.

## Linear-light RAW/HDR & shard layout (`AFDSHD01`)

- Native 12–16-bit linear RAW/HDR inputs (`.hdr`, `.exr`, `.pfm`, 16-bit linear
  PNG, 16-bit Bayer `.pgm`, uncompressed DNG/TIFF, and optional
  `tools/decode_raw.py` for `.arw`/`.raf`/`.cr2`) stay directly in unclipped
  linear photon space (`is_native_raw = 1`, zero sRGB inverse-CRF or synthetic
  specular boost). sRGB inputs use calibrated inverse-CRF + specular expansion
  (`is_native_raw = 0`).
- `AFDSHD01` stores a 64-byte-aligned JSON header followed by contiguous
  64-byte-aligned little-endian tensors partitioned strictly into `obs`, `gt`,
  and `meta` (oracle tokens are rejected in `obs` at both write and read time).
- Shard families: `scenenet`, `split_pupil`, `defocus2`, `defocus3`, and
  `dual_pixel` (when M3 real L/R captures are present). For `scenenet`, the
  initial focus pulse mixes 50% independent pre-S1 lens parking distances with
  50% `subject ± 120` pulses (so macro frames stay informative; drop
  `cmd_rel_pulse` from `obs.scalar` when training a strictly lens-position-free
  monocular depth head). Multi-step `split_pupil` moves (`si >= 1`) are driven
  strictly by the prior step's observable phase estimate (randomized gain
  `U(0.5, 1.35) + N(0, 6)` when `conf > 0.15`, 70%) mixed with target-independent
  symmetric open-loop probes (never ground-truth `subject_rel_pulse`); `verify`
  audits low-confidence `delta_cmd_pulse` correlation against hidden GT.
  `obs.zaf_valid_mask` is stored as `[N, 2] u32` (`bits_0_31`, `bits_32_48`),
  and `af_dataset.py` losslessly splits any `uint64` leaf (such as
  `meta.sample_hash` / `meta.group_hash`) into `[..., 2] uint32` when
  `to_jax=True` under JAX default 32-bit mode (`jax_enable_x64=False`).
- `--work-dir` also accepts `--out-dir` (and `--sources path/to/sources.toml` /
  bare `--local-dir <path>` -> `local_custom`) for compatibility with
  `af/scripts/fetch_data.sh`.

## NumPy / JAX streaming loader (`af/data/python/af_dataset.py`)

`af_dataset.py` depends on `numpy` only (plus optional `jax`; see
`af/data/pyproject.toml`, zero PyTorch dependency). Every batch has a fixed
leading `batch_size` (tail rows zero-padded with `batch_mask = False` and
`valid_mask = 0`) so `jax.jit` never recompiles:

```python
import jax
from af_dataset import AfShardDataset, ValidMask

ds = AfShardDataset("/path/to/corpus", kind="scenenet", split="corpus_train")
for batch in ds.iter_batches(batch_size=64, prefetch=2, to_jax=True, device=jax.devices()[0]):
    has_depth = ValidMask.has(batch["valid_mask"], ValidMask.METRIC_DEPTH) & batch["batch_mask"]
    ...
```

## Tests

```bash
cargo test -p gr-af-data
python3 af/data/python/test_af_dataset.py
```
