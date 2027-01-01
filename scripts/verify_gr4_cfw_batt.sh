#!/usr/bin/env bash
# Deterministic verification gate for the Ricoh GR IV v1.21 Eco-Instant battery
# cave (0x54450000, 11 A7RTOS hunks + INITFS transforms) and shared normal-boot
# C:\GR\ENABLE.CFG boot_gate loader (0x5440f000, BG-01 @ 0x53aa3a54).
#
# Usage:
#   ./scripts/verify_gr4_cfw_batt.sh [--require-fw]
#
# Honors GR_FW_DIR (pointing at the directory holding gr4_full.bin, or its
# parent holding unpacked/gr4_full.bin and gr4_rootfs/) and CARGO_TOOLCHAIN
# (e.g. "+1.93.0" or "+1.101.0").

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REQUIRE_FW="${GR4_REQUIRE_FW:-0}"
if [[ "${1:-}" == "--require-fw" ]]; then
  REQUIRE_FW=1
elif [[ $# -ne 0 ]]; then
  echo "usage: $0 [--require-fw]" >&2
  exit 2
fi

export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}"
export RUST_TEST_THREADS="${RUST_TEST_THREADS:-8}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-8}"

CARGO_ARGS=()
if [[ -n "${CARGO_TOOLCHAIN:-}" ]]; then
  CARGO_ARGS+=("${CARGO_TOOLCHAIN}")
fi

find_tool() {
  local name="$1"
  command -v "${name}-19" || command -v "${name}-18" || command -v "${name}"
}

READELF="$(find_tool llvm-readelf)"
OBJDUMP="$(find_tool llvm-objdump)"
NM="$(find_tool llvm-nm)"

EXPECTED_BATT_LEN=916
EXPECTED_BATT_SHA="4244fd38ac73e6f22b048b70e54b1ba702c117d0856437e1655c8bb2c6bc3bf0"
EXPECTED_GATE_LEN=2708
EXPECTED_GATE_SHA="b818f3a626a17f8d3cbeadae0d30fc11e62c56d34afe53111535af23c81dcc78"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

audit_cave() {
  local label="$1"
  local script="$2"
  local stem="$3"
  local exp_len="$4"
  local exp_sha="$5"
  local code_end_sym="$6"
  local out="${TMP_DIR}/${label}"

  echo "==> [1/4] Rebuild & audit ${label}"
  "${script}" "${out}"

  local elf="${out}/${stem}.elf"
  local bin="${out}/${stem}.bin"
  local got_len got_sha
  got_len="$(wc -c < "${bin}" | tr -d ' ')"
  got_sha="$(sha256sum "${bin}" | awk '{print $1}')"
  if [[ "${got_len}" != "${exp_len}" || "${got_sha}" != "${exp_sha}" ]]; then
    echo "FAIL: ${label} mismatch: got ${got_len} B ${got_sha}, expected ${exp_len} B ${exp_sha}" >&2
    exit 1
  fi

  # Verify zero forbidden RW/rodata/GOT/PLT sections and zero undefined symbols.
  "${READELF}" -S -W "${elf}" | awk '
    $0 ~ /\.(data|bss|rodata|got|plt|init_array|fini_array|rw_forbidden)/ {
      print "FAIL: forbidden section: " $0 > "/dev/stderr"; exit 1
    }
  '
  if "${NM}" -u "${elf}" | grep -q .; then
    echo "FAIL: ${label} has undefined symbols" >&2
    "${NM}" -u "${elf}" >&2
    exit 1
  fi

  # Verify pure A32 code range: 0 <unknown>, 0 VFP/NEON/coproc/svc instructions.
  local start_hex stop_hex
  start_hex="$("${NM}" -n "${elf}" | awk '$3 == "CAVE_BASE" {print "0x" $1}')"
  stop_hex="$("${NM}" -n "${elf}" | awk -v s="${code_end_sym}" '$3 == s {print "0x" $1}')"
  local dis="${out}/${stem}.dis"
  "${OBJDUMP}" -d --mcpu=cortex-a7 --mattr=-vfp2,-vfp3,-vfp4,-neon \
    --start-address="${start_hex}" --stop-address="${stop_hex}" "${elf}" > "${dis}"
  python3 -B - "${dis}" "${label}" <<'PY'
import pathlib, re, sys
dis_path, label = pathlib.Path(sys.argv[1]), sys.argv[2]
insn_re = re.compile(r"^\s*[0-9a-f]+:\s+[0-9a-f]{8}\s+(\S+)")
bad_re = re.compile(r"^(<unknown>|v[a-z]|mrc|mcr|mrrc|mcrr|cdp|ldc|stc|svc|smc|hvc|bkpt|udf|f[a-z])")
count = 0
for line in dis_path.read_text().splitlines():
    m = insn_re.match(line)
    if not m:
        continue
    count += 1
    mnem = m.group(1)
    if bad_re.match(mnem):
        print(f"FAIL: {label} forbidden instruction: {line}", file=sys.stderr)
        sys.exit(1)
assert count > 0, f"{label}: 0 instructions decoded"
print(f"    ISA OK ({label}): {count} pure A32 insns, 0 unknown, 0 VFP/NEON/coproc/svc")
PY
}

audit_cave "batt" \
  "${REPO_ROOT}/fw/hooks/ricoh-gr-iv/batt/build.sh" \
  "gr4_batt_cave" \
  "${EXPECTED_BATT_LEN}" \
  "${EXPECTED_BATT_SHA}" \
  "bt_t2_end"

audit_cave "boot_gate" \
  "${REPO_ROOT}/fw/hooks/ricoh-gr-iv/boot_gate/build.sh" \
  "gr4_boot_gate" \
  "${EXPECTED_GATE_LEN}" \
  "${EXPECTED_GATE_SHA}" \
  "bg_code_end"

# Verify gr4_boot_gate ASCII tail ends with exact zero padding and never names I:\, H:\, or DCIM.
python3 -B - "${TMP_DIR}/boot_gate/gr4_boot_gate.bin" <<'PY'
import pathlib, sys
data = pathlib.Path(sys.argv[1]).read_bytes()
expected = (
    b"C:\\GR\\ENABLE.CFG\x00"
    b"schema=gr4-cfw-enable/v1"
    b"target=gr4-v1.21"
    b"enable="
    b"af="
    b"instant_ui="
    b"battery="
    b"wifi="
    b"crc32="
    b"Ver.1.21-gr4.5\x00"
    b"SDMTCFSZOPRDCR0\x000\x00MDPL"
    b"\x00\x00"
)
tail = data[len(data) - len(expected):]
assert tail == expected, f"unexpected boot_gate tail: {tail!r}"
for bad in (b"I:\\", b"H:\\", b"DCIM"):
    assert bad not in data
print(f"    TAIL OK (boot_gate): {len(tail)} B exact ASCII + diag table (4-B aligned)")
PY

cd "${REPO_ROOT}"

echo "==> [2/4] gr-fw-hooks unit tests & no_std + GPL-isolation check"
cargo "${CARGO_ARGS[@]}" test -p gr-fw-hooks --lib ricoh_gr4_cfw
cargo "${CARGO_ARGS[@]}" check -p gr-fw-hooks --no-default-features
if cargo "${CARGO_ARGS[@]}" tree -p gr-fw-hooks | grep -qi unicorn; then
  echo "FAIL: gr-fw-hooks transitively depends on unicorn" >&2
  exit 1
fi

echo "==> [3/4] Unicorn Cortex-A7 + INITFS dash suite (GR4_REQUIRE_FW=${REQUIRE_FW})"
GR4_REQUIRE_FW="${REQUIRE_FW}" \
  cargo "${CARGO_ARGS[@]}" test -p gr-sim-cpu-rtos --test gr4_cfw_batt_unicorn

echo "==> [4/4] Clean-room hygiene check"
python3 -B scripts/check_clean.py

echo "VERIFY_GR4_CFW_BATT OK (batt=${EXPECTED_BATT_LEN}B ${EXPECTED_BATT_SHA:0:12}, boot_gate=${EXPECTED_GATE_LEN}B ${EXPECTED_GATE_SHA:0:12}, require_fw=${REQUIRE_FW})"
