#!/usr/bin/env bash
# Idempotent user-space setup for ARMv7-A Cortex-A7 cross-compilation and qemu-arm (no sudo).
#
# Usage:
#   ./scripts/bootstrap_qemu.sh          # check and install missing pieces into ~/.local
#   ./scripts/bootstrap_qemu.sh --check  # verify only; exit non-zero if anything is missing

set -euo pipefail

CHECK_ONLY=0
if [[ "${1:-}" == "--check" ]]; then
  CHECK_ONLY=1
elif [[ $# -gt 0 ]]; then
  echo "Usage: $0 [--check]" >&2
  exit 2
fi

ARM_TARGET="armv7-unknown-linux-musleabihf"
LOCAL_BIN="${HOME}/.local/bin"
OPT_DIR="${HOME}/.local/opt/qemu-user"
export PATH="${LOCAL_BIN}:${PATH}"

# 1. Rust target (uses bundled rust-lld for self-contained static musl linking).
if rustup target list --installed | grep -qx "${ARM_TARGET}"; then
  echo "OK: rustup target ${ARM_TARGET} installed"
elif [[ "${CHECK_ONLY}" -eq 1 ]]; then
  echo "MISSING: rustup target ${ARM_TARGET}" >&2
  exit 1
else
  echo "Installing rustup target ${ARM_TARGET}..."
  rustup target add "${ARM_TARGET}"
fi

# 2. qemu-arm with cortex-a7 support.
QEMU_BIN="$(command -v qemu-arm || true)"
if [[ -z "${QEMU_BIN}" && -x "${OPT_DIR}/usr/bin/qemu-arm" ]]; then
  if [[ "${CHECK_ONLY}" -eq 0 ]]; then
    mkdir -p "${LOCAL_BIN}"
    ln -sf "${OPT_DIR}/usr/bin/qemu-arm" "${LOCAL_BIN}/qemu-arm"
  fi
  QEMU_BIN="${OPT_DIR}/usr/bin/qemu-arm"
fi

if [[ -z "${QEMU_BIN}" ]]; then
  if [[ "${CHECK_ONLY}" -eq 1 ]]; then
    echo "MISSING: qemu-arm (install qemu-user or run $0)" >&2
    exit 1
  fi
  if ! command -v apt-get >/dev/null 2>&1 || ! command -v dpkg-deb >/dev/null 2>&1; then
    echo "ERROR: qemu-arm not found and apt-get/dpkg-deb unavailable; install qemu-user manually." >&2
    exit 1
  fi
  TMP_DL="$(mktemp -d "${TMPDIR:-/tmp}/gr_qemu_dl.XXXXXX")"
  trap 'rm -rf "${TMP_DL}"' EXIT
  echo "Downloading Debian/Ubuntu qemu-user package into ${OPT_DIR} (no sudo)..."
  (cd "${TMP_DL}" && apt-get download qemu-user)
  mkdir -p "${OPT_DIR}" "${LOCAL_BIN}"
  dpkg-deb -x "${TMP_DL}"/qemu-user*.deb "${OPT_DIR}"
  ln -sf "${OPT_DIR}/usr/bin/qemu-arm" "${LOCAL_BIN}/qemu-arm"
  QEMU_BIN="${LOCAL_BIN}/qemu-arm"
fi

CPU_LIST="$("${QEMU_BIN}" -cpu help 2>&1 || true)"
if ! grep -qw "cortex-a7" <<<"${CPU_LIST}"; then
  echo "ERROR: ${QEMU_BIN} does not report cortex-a7 CPU support" >&2
  exit 1
fi

echo "OK: $("${QEMU_BIN}" --version | head -n 1) (${QEMU_BIN}, cortex-a7 supported)"
