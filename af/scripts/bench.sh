#!/usr/bin/env bash
# One-command camera-agnostic AF benchmarking wrapper around af/scripts/bench.py.
# Adds `--smoke` for a fast offline run without triggering a Cargo release build.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON:-python3}"

SMOKE=0
HAS_OUT=0
HAS_SPLIT=0
HAS_TRIALS=0
HAS_ITERS=0
FORWARD=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke)
      SMOKE=1
      shift
      ;;
    --out-dir|--out-dir=*|--json-out|--json-out=*|--md-out|--md-out=*)
      HAS_OUT=1
      FORWARD+=("$1")
      shift
      ;;
    --split|--split=*)
      HAS_SPLIT=1
      FORWARD+=("$1")
      shift
      ;;
    --trials-per-regime|--trials-per-regime=*)
      HAS_TRIALS=1
      FORWARD+=("$1")
      shift
      ;;
    --bench-iters|--bench-iters=*)
      HAS_ITERS=1
      FORWARD+=("$1")
      shift
      ;;
    -h|--help)
      "${PYTHON_BIN}" -B "${SCRIPT_DIR}/bench.py" --help
      cat <<'EOF'

Wrapper options (bench.sh):
  --smoke               Fast offline defaults (--no-build --trials-per-regime 8
                        --bench-iters 20 --warmup-iters 2).
EOF
      exit 0
      ;;
    *)
      FORWARD+=("$1")
      shift
      ;;
  esac
done

ARGS=()
if [[ "${HAS_SPLIT}" -eq 0 ]]; then
  ARGS+=(--split val)
fi
if [[ "${SMOKE}" -eq 1 ]]; then
  ARGS+=(--no-build --warmup-iters 2)
  if [[ "${HAS_TRIALS}" -eq 0 ]]; then
    ARGS+=(--trials-per-regime 8)
  fi
  if [[ "${HAS_ITERS}" -eq 0 ]]; then
    ARGS+=(--bench-iters 20)
  fi
fi
if [[ "${HAS_OUT}" -eq 0 ]]; then
  echo "error: specify --out-dir (or --json-out / --md-out) so reports are saved outside git" >&2
  exit 2
fi

exec "${PYTHON_BIN}" -B "${SCRIPT_DIR}/bench.py" "${ARGS[@]}" "${FORWARD[@]}"
