#!/usr/bin/env bash
# Camera-agnostic raw-to-final AF dataset entrypoint.
# Wraps `af/data` (`gr-af-data run`) with an offline deterministic `--smoke`
# fixture generator for CI, offline development, or pre-fetch checks.
# Zero datasets are stored in git; pass `--purge-raw` to drop staged raw files.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON:-python3}"

CAMERA="ricoh_gr4"
LENS=""
FOCAL_MM=""
SOURCES=""
OUT_DIR=""
LOCAL_DIR=""
SEED="20261224"
SAMPLES="64"
PURGE_RAW=0
SMOKE=0
STRICT=0
ALLOW_EMPTY=0
JSON_OUT=""
MD_OUT=""
GR_AF_DATA_BIN="${GR_AF_DATA_BIN:-}"

usage() {
  cat <<'EOF'
Usage: af/scripts/fetch_data.sh --out-dir <dir> [options]

Options:
  --camera <profile|path.toml>  Camera preset or TOML path (default: ricoh_gr4).
                                Built-ins: ricoh_gr4, ricoh_gr3, ricoh_gr3x,
                                fuji_x100vi, fuji_xt30iii, ref_ff_dualpixel,
                                ref_compact_cdaf.
  --lens <preset|path.toml>     Optional interchangeable lens (e.g. xf_23mm_f2,
                                xc_15_45mm_ois; smoke mode).
  --focal-length-mm <mm>        Optional zoom focal length (smoke mode).
  --sources <list|path.toml>    Source IDs or sources.toml passed to gr-af-data.
  --out-dir <dir>               Destination directory for generated shards (required).
  --local-dir <dir>             Optional local raw drop-in directory for gr-af-data.
  --seed <int>                  Deterministic PRNG seed (default: 20261224).
  --purge-raw                   Delete staged raw files once shards finalize.
  --smoke                       Generate offline deterministic synthetic fixture
                                shards instead of downloading upstream datasets.
  --samples <int>               Total fixture samples for --smoke (default: 64).
  --strict                      Fail on skipped/missing items in gr-af-data.
  --allow-empty                 Allow 0 usable items without failing.
  --json-out <path>             Summary JSON path (default: <out-dir>/fetch_report.json).
  --md-out <path>               Summary Markdown path (default: <out-dir>/fetch_report.md).
  --gr-af-data-bin <path>       Explicit path to a prebuilt gr-af-data binary.
  -h, --help                    Show this help and exit.
EOF
}

need_arg() {
  if [[ $# -lt 2 || -z "${2}" ]]; then
    echo "error: option ${1} requires a value" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --camera) need_arg "$@"; CAMERA="$2"; shift 2 ;;
    --lens) need_arg "$@"; LENS="$2"; shift 2 ;;
    --focal-length-mm) need_arg "$@"; FOCAL_MM="$2"; shift 2 ;;
    --sources) need_arg "$@"; SOURCES="$2"; shift 2 ;;
    --out-dir) need_arg "$@"; OUT_DIR="$2"; shift 2 ;;
    --local-dir) need_arg "$@"; LOCAL_DIR="$2"; shift 2 ;;
    --seed) need_arg "$@"; SEED="$2"; shift 2 ;;
    --samples) need_arg "$@"; SAMPLES="$2"; shift 2 ;;
    --json-out) need_arg "$@"; JSON_OUT="$2"; shift 2 ;;
    --md-out) need_arg "$@"; MD_OUT="$2"; shift 2 ;;
    --gr-af-data-bin) need_arg "$@"; GR_AF_DATA_BIN="$2"; shift 2 ;;
    --purge-raw) PURGE_RAW=1; shift ;;
    --smoke) SMOKE=1; shift ;;
    --strict) STRICT=1; shift ;;
    --allow-empty) ALLOW_EMPTY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option '$1' (see --help)" >&2; exit 2 ;;
  esac
done

if [[ -z "${OUT_DIR}" ]]; then
  echo "error: --out-dir is required (see --help)" >&2
  exit 2
fi
if ! [[ "${SEED}" =~ ^-?[0-9]+$ ]]; then
  echo "error: --seed must be an integer (got '${SEED}')" >&2
  exit 2
fi
if ! [[ "${SAMPLES}" =~ ^[0-9]+$ ]]; then
  echo "error: --samples must be a positive integer (got '${SAMPLES}')" >&2
  exit 2
fi

JSON_OUT="${JSON_OUT:-${OUT_DIR}/fetch_report.json}"
MD_OUT="${MD_OUT:-${OUT_DIR}/fetch_report.md}"

if [[ "${SMOKE}" -eq 1 ]]; then
  smoke_args=(
    "${SCRIPT_DIR}/af_common.py" generate-smoke
    --camera "${CAMERA}"
    --out-dir "${OUT_DIR}"
    --seed "${SEED}"
    --samples "${SAMPLES}"
    --sources "${SOURCES:-synthetic_smoke}"
    --json-out "${JSON_OUT}"
    --md-out "${MD_OUT}"
  )
  if [[ -n "${LENS}" ]]; then
    smoke_args+=(--lens "${LENS}")
  fi
  if [[ -n "${FOCAL_MM}" ]]; then
    smoke_args+=(--focal-length-mm "${FOCAL_MM}")
  fi
  if [[ "${PURGE_RAW}" -eq 1 ]]; then
    echo "info: --smoke generates zero raw staging files (--purge-raw is a no-op)" >&2
  fi
  exec "${PYTHON_BIN}" -B "${smoke_args[@]}"
fi

if [[ -n "${LENS}" || -n "${FOCAL_MM}" ]]; then
  echo "error: --lens and --focal-length-mm apply to --smoke; pass a composed --camera <path.toml> to gr-af-data" >&2
  exit 2
fi

# Validate camera profile before launching a potentially long pipeline run.
"${PYTHON_BIN}" -B "${SCRIPT_DIR}/af_common.py" list-cameras --camera "${CAMERA}" >/dev/null

runner=()
if [[ -n "${GR_AF_DATA_BIN}" ]]; then
  if [[ ! -x "${GR_AF_DATA_BIN}" ]]; then
    echo "error: --gr-af-data-bin is not executable: ${GR_AF_DATA_BIN}" >&2
    exit 2
  fi
  runner=("${GR_AF_DATA_BIN}")
elif [[ -x "${REPO_ROOT}/target/release/gr-af-data" ]]; then
  runner=("${REPO_ROOT}/target/release/gr-af-data")
elif command -v gr-af-data >/dev/null 2>&1; then
  runner=("gr-af-data")
elif [[ -f "${REPO_ROOT}/af/data/Cargo.toml" ]] && command -v cargo >/dev/null 2>&1; then
  runner=(cargo run --release --manifest-path "${REPO_ROOT}/Cargo.toml" -p gr-af-data --)
else
  echo "error: gr-af-data is not available (no binary found and af/data/Cargo.toml or cargo missing)." >&2
  echo "hint: pass --smoke to generate deterministic offline fixture shards, or build af/data first." >&2
  exit 2
fi

mkdir -p "${OUT_DIR}"
run_args=(run --camera "${CAMERA}" --out-dir "${OUT_DIR}" --seed "${SEED}")
if [[ -n "${SOURCES}" ]]; then
  run_args+=(--sources "${SOURCES}")
fi
if [[ -n "${LOCAL_DIR}" ]]; then
  run_args+=(--local-dir "${LOCAL_DIR}")
fi
if [[ "${PURGE_RAW}" -eq 1 ]]; then
  run_args+=(--purge-raw)
fi
if [[ "${STRICT}" -eq 1 ]]; then
  run_args+=(--strict)
fi
if [[ "${ALLOW_EMPTY}" -eq 1 ]]; then
  run_args+=(--allow-empty)
fi

"${runner[@]}" "${run_args[@]}"

sum_args=(
  "${SCRIPT_DIR}/af_common.py" summarize-fetch
  --camera "${CAMERA}"
  --out-dir "${OUT_DIR}"
  --seed "${SEED}"
  --sources "${SOURCES:-default}"
  --json-out "${JSON_OUT}"
  --md-out "${MD_OUT}"
)
if [[ "${PURGE_RAW}" -eq 1 ]]; then
  sum_args+=(--purge-raw)
fi
exec "${PYTHON_BIN}" -B "${sum_args[@]}"
