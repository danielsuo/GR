#!/usr/bin/env bash
# Reproducible freestanding ARMv7-A Cortex-A7 (A32, soft-float, zero VFP/NEON)
# build for the Ricoh GR IV v1.21 Eco-Instant battery AP=6 RO code cave.
#
# Usage:
#   ./fw/hooks/ricoh-gr-iv/batt/build.sh <out_dir>
#
# Writes gr4_batt_cave.o, gr4_batt_cave.elf, and gr4_batt_cave.bin into <out_dir>
# (always outside the repository tree so no binary artifacts are tracked).

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <out_dir>" >&2
  exit 2
fi

OUT_DIR="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${OUT_DIR}"

find_tool() {
  local name="$1"
  command -v "${name}-19" || command -v "${name}-18" || command -v "${name}"
}

CLANG="${CLANG:-$(find_tool clang)}"
OBJCOPY="${OBJCOPY:-$(find_tool llvm-objcopy)}"

LLD_CMD=()
if [[ -n "${LLD:-}" ]]; then
  # shellcheck disable=SC2206
  LLD_CMD=(${LLD})
elif command -v ld.lld-19 >/dev/null 2>&1; then
  LLD_CMD=(ld.lld-19)
elif command -v ld.lld-18 >/dev/null 2>&1; then
  LLD_CMD=(ld.lld-18)
elif command -v ld.lld >/dev/null 2>&1; then
  LLD_CMD=(ld.lld)
elif command -v rustc >/dev/null 2>&1; then
  SYSROOT="$(rustc --print sysroot)"
  HOST_TRIPLE="$(rustc -vV | awk '/^host:/ {print $2}')"
  LLVM_BIN="${SYSROOT}/lib/rustlib/${HOST_TRIPLE}/bin"
  if [[ -x "${LLVM_BIN}/gcc-ld/ld.lld" ]]; then
    LLD_CMD=("${LLVM_BIN}/gcc-ld/ld.lld")
  elif [[ -x "${LLVM_BIN}/rust-lld" ]]; then
    LLD_CMD=("${LLVM_BIN}/rust-lld" -flavor gnu)
  fi
fi

if [[ ${#LLD_CMD[@]} -eq 0 ]]; then
  echo "ERROR: no ld.lld / rust-lld linker found" >&2
  exit 1
fi

CAVE_BASE="${CAVE_BASE:-0x54450000}"
UI_STATE_VA="${UI_STATE_VA:-0x58fe2000}"

OBJ="${OUT_DIR}/gr4_batt_cave.o"
ELF="${OUT_DIR}/gr4_batt_cave.elf"
BIN="${OUT_DIR}/gr4_batt_cave.bin"

"${CLANG}" \
  --target=armv7a-none-eabi \
  -marm \
  -mcpu=cortex-a7 \
  -mfloat-abi=soft \
  -mfpu=none \
  -c "${SCRIPT_DIR}/gr4_batt_cave.S" \
  -o "${OBJ}"

"${LLD_CMD[@]}" \
  -nostdlib \
  --no-undefined \
  --build-id=none \
  --orphan-handling=error \
  "--defsym=CAVE_BASE=${CAVE_BASE}" \
  "--defsym=ui_state_va=${UI_STATE_VA}" \
  -T "${SCRIPT_DIR}/gr4_batt_cave.ld" \
  "${OBJ}" \
  -o "${ELF}"

"${OBJCOPY}" -O binary -j .text "${ELF}" "${BIN}"

SIZE="$(wc -c < "${BIN}" | tr -d ' ')"
SHA256="$(sha256sum "${BIN}" | awk '{print $1}')"
echo "gr4_batt_cave.bin: ${SIZE} bytes, sha256=${SHA256}"
