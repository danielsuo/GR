# Evaluation Data

Only lightweight metadata, calibration JSON, verification scripts, and tiny CI fixtures are
committed under `data/`. Large RGB-D, human-subject, and DNG corpora live in the gitignored
`data/cache/` directory and are fetched/verified locally by checksum.

Expected layout (loaded by `gr_sim_world::DataManifest`):

- `manifest.json` — checksummed entries with locked `train` / `val` / `locked_holdout` splits
- `sensor_noise_calibration.json` — empirical IMX293 / IMX571 noise parameters
- `fetch_and_verify.py` — reproducible downloader and SHA-256 verifier populating `data/cache/`
- `COVERAGE.md` — regime and split coverage summary
- `cache/` — gitignored local corpus storage (never committed)

Never place proprietary firmware images, extracted firmware blobs, or debug tokens here.
