# Evaluation Data (`ricoh-gr-af-bench-v1`)

Only lightweight declarative metadata, calibration JSON, and verification scripts are committed
under `data/` (`<= 2 MiB` total, zero binary/image/depth blobs). Large RGB-D, human-subject, and
DNG corpora live in the gitignored `data/cache/` directory and are fetched/verified locally by
SHA-256 checksum. The tiny CC0-1.0 64×64 offline CI smoke fixture (`fixture_smoke_64x64`) is
generated deterministically on the fly into `$TMPDIR` and verified against `manifest.json`
(`rgb_sha256` and `depth_sha256`).

Layout (loaded by `gr_sim_world::DataManifest` and `gr_sim_camera::SensorNoiseCalibration`):

- `manifest.json` — v1.0.0 checksummed manifest (`150` metric-depth RGB-D scenes `45/30/75` across
  `54` disjoint physical scene groups, `80` human scenes `24/16/40`, `ci_fixture`, and
  `split_lock_sha256`) with locked `train` / `val` / `holdout` (`locked_holdout`) splits
- `sensor_noise_calibration.json` — empirical IMX293 / IMX571-family 14-bit DNG optical-black,
  PTC, and natural-edge MTF50 calibration (`14` real DNGs; zero verbatim third-party PTC tables)
- `fetch_and_verify.py` — reproducible, idempotent downloader and SHA-256 verifier populating
  `data/cache/` (pure Python 3 stdlib for verification)
- `COVERAGE.md` — full dataset, license, regime, and split coverage summary
- `cache/` — gitignored local corpus storage (`rgbd/`, `human/`, `dng/`; never committed)

## Verification

```bash
# Offline CI (no cache required)
python3 data/fetch_and_verify.py --fixture-only --cache-dir /nonexistent

# Full local cache verification (401 asset SHA-256s + DNG TIFF/EXIF + PTC residuals)
python3 data/fetch_and_verify.py --verify-only

# Idempotent fetch-if-missing + full verification (respects $GR_DATA_DIR)
python3 data/fetch_and_verify.py
```

Never place proprietary firmware images, extracted firmware blobs, or debug tokens here.
