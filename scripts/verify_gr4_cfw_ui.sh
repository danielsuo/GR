#!/usr/bin/env bash
# Reproducible build, ELF/ISA audit, SHA-256 parity, and verification gate for
# the Ricoh GR IV (KB636, v1.21) Instant UI On AP=6 RO code cave, 22 A7RTOS
# hunks, and Core 3 Linux INITFS transforms (LX-T2-01 / LX-T2-02).
#
# Usage:
#   ./scripts/verify_gr4_cfw_ui.sh [--require-fw] [--skip-cargo]
#
# When GR_FW_DIR is set (or --require-fw is passed), also runs the real-v1.21
# Unicorn cold-emulation suite (UC-UI-00, 00b, 01..12) and real stock rootfs
# INITFS transform + dash/ash execution checks.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

REQUIRE_FW=0
SKIP_CARGO=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --require-fw)
      REQUIRE_FW=1
      shift
      ;;
    --skip-cargo)
      SKIP_CARGO=1
      shift
      ;;
    *)
      echo "usage: $0 [--require-fw] [--skip-cargo]" >&2
      exit 2
      ;;
  esac
done

find_tool() {
  local name="$1"
  command -v "${name}-19" || command -v "${name}-18" || command -v "${name}"
}

READELF="${READELF:-$(find_tool llvm-readelf)}"
OBJDUMP="${OBJDUMP:-$(find_tool llvm-objdump)}"
LLVM_NM="${LLVM_NM:-$(find_tool llvm-nm)}"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/gr4_cfw_ui_verify.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "=== [1/4] Reproducible ARM32 cave build (twice, isolated dirs) ==="
"${ROOT_DIR}/fw/hooks/ricoh-gr-iv/ui/build.sh" "${TMP_DIR}/a"
"${ROOT_DIR}/fw/hooks/ricoh-gr-iv/ui/build.sh" "${TMP_DIR}/b"
cmp "${TMP_DIR}/a/gr4_ui_cave.bin" "${TMP_DIR}/b/gr4_ui_cave.bin"

echo "=== [2/4] ELF section, ISA (0 VFP/NEON/BLX/unknown), symbol & SHA-256 audit ==="
"${READELF}" -S "${TMP_DIR}/a/gr4_ui_cave.elf" > "${TMP_DIR}/sections.txt"
"${LLVM_NM}" -n "${TMP_DIR}/a/gr4_ui_cave.elf" > "${TMP_DIR}/nm.txt"
"${OBJDUMP}" -d --triple=armv7a-none-eabi --mcpu=cortex-a7 \
  "${TMP_DIR}/a/gr4_ui_cave.elf" > "${TMP_DIR}/disasm.txt"

python3 -B - "${ROOT_DIR}" "${TMP_DIR}" <<'PY'
import hashlib
import json
import pathlib
import re
import struct
import sys

root = pathlib.Path(sys.argv[1])
tmp = pathlib.Path(sys.argv[2])
manifest = json.loads((root / "fw/hooks/ricoh-gr-iv/ui/manifest.json").read_text("utf-8"))
rs_text = (root / "fw/hooks/src/targets/ricoh_gr4_cfw_ui.rs").read_text("utf-8")
cave_bin = (tmp / "a/gr4_ui_cave.bin").read_bytes()
cave_sha = hashlib.sha256(cave_bin).hexdigest()

# 1. Exact size & SHA-256 vs manifest and Rust GR4_UI_CAVE_BYTES.
exp_len = manifest["cave"]["byte_len"]
exp_sha = manifest["cave"]["sha256"]
assert len(cave_bin) == exp_len <= 2048, f"bad cave len {len(cave_bin)} vs {exp_len}"
assert cave_sha == exp_sha, f"cave sha256 {cave_sha} != manifest {exp_sha}"

m = re.search(
    rf"pub const GR4_UI_CAVE_BYTES: \[u8; {exp_len}\] = \[(.*?)\];",
    rs_text,
    re.S,
)
assert m is not None, "GR4_UI_CAVE_BYTES declaration not found"
rs_bytes = bytes(int(tok, 16) for tok in re.findall(r"0x[0-9a-fA-F]{2}", m.group(1)))
assert rs_bytes == cave_bin, "GR4_UI_CAVE_BYTES differs from freshly built gr4_ui_cave.bin"
assert f'"{exp_sha}"' in rs_text, "GR4_UI_CAVE_SHA256 mismatch"

# 2. Single allocatable .text AX section at 0x54440000; 0 .data/.bss/.rodata/.got/.plt.
sec_text = (tmp / "sections.txt").read_text("utf-8")
alloc_secs = []
for line in sec_text.splitlines():
    sm = re.match(
        r"\s*\[\s*\d+\]\s+(\S+)\s+(\S+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+\S+\s+([A-Z]*)",
        line,
    )
    if not sm:
        continue
    name, _typ, addr, _off, size, flags = sm.groups()
    if name in {".data", ".bss", ".rodata", ".got", ".got.plt", ".plt", ".ARM.exidx", ".ARM.extab"}:
        raise SystemExit(f"FAIL: forbidden section {name} present")
    if "A" in flags:
        alloc_secs.append((name, int(addr, 16), int(size, 16), flags))
assert alloc_secs == [(".text", 0x54440000, exp_len, "AX")], f"bad alloc sections: {alloc_secs}"

# 3. Symbols match manifest 1:1 and zero undefined symbols.
syms = {}
allowed_ext = set()
for line in (tmp / "nm.txt").read_text("utf-8").splitlines():
    parts = line.split()
    if len(parts) == 2 and parts[0] == "U":
        raise SystemExit(f"FAIL: undefined symbol {parts[1]}")
    if len(parts) == 3:
        addr, kind, name = int(parts[0], 16), parts[1], parts[2]
        if kind == "T":
            syms[name] = f"0x{addr:08x}"
        elif kind == "A" and name.startswith("stock_"):
            allowed_ext.add(addr)
assert syms == manifest["cave"]["symbols"], f"symbol mismatch: {syms} vs {manifest['cave']['symbols']}"

# 4. ISA audit across [0x54440000, ui_litpool_start): 0 <unknown>, 0 VFP/NEON, 0 BLX, 0 thunks.
lit_va = int(syms["ui_litpool_start"], 16)
insn_count = 0
for line in (tmp / "disasm.txt").read_text("utf-8").splitlines():
    dm = re.match(r"^\s*([0-9a-f]{8}):\s+([0-9a-f]{8})\s+(\S+)(.*)$", line)
    if not dm:
        continue
    va = int(dm.group(1), 16)
    if va >= lit_va:
        continue
    insn_count += 1
    mnem = dm.group(3)
    if mnem == "<unknown>" or mnem.startswith("v") or mnem.startswith("blx") or mnem in {"udf", "bkpt", "svc"}:
        raise SystemExit(f"FAIL: forbidden instruction at {va:#x}: {line}")
assert insn_count == (lit_va - 0x54440000) // 4, f"decoded {insn_count} insns"

# Verify every external B/BL target is in the linker script's stock_* allowlist.
ext_branches = 0
for off in range(0, lit_va - 0x54440000, 4):
    w = struct.unpack_from("<I", cave_bin, off)[0]
    if (w >> 28) != 0xF and ((w >> 24) & 0xF) in (0xA, 0xB):
        imm = w & 0xFFFFFF
        if imm & 0x800000:
            imm -= 0x1000000
        tgt = 0x54440000 + off + 8 + (imm << 2)
        if not (0x54440000 <= tgt < lit_va):
            assert tgt in allowed_ext, f"unexpected external branch target {tgt:#x} at +{off:#x}"
            ext_branches += 1

# 5. Verify all 22 hunk replacement encodings & stock SHA-256s in manifest.
hunks = manifest["hunks"]
assert len(hunks) == 22
for h in hunks:
    va = int(h["va"], 16)
    shim_va = int(syms[h["shim"]], 16)
    assert int(h["shim_va"], 16) == shim_va
    stock = bytes.fromhex(h["expected_stock_hex"])
    assert len(stock) == 4 and hashlib.sha256(stock).hexdigest() == h["expected_stock_sha256"]
    if h["kind"] == "vtable":
        exp_repl = struct.pack("<I", shim_va)
    else:
        imm = (shim_va - (va + 8)) >> 2
        assert -(1 << 23) <= imm < (1 << 23), f"{h['id']} branch out of range: {imm}"
        op = 0xEB000000 if h["kind"] == "bl" else 0xEA000000
        exp_repl = struct.pack("<I", op | (imm & 0xFFFFFF))
    assert h["replacement_hex"] == exp_repl.hex(), f"{h['id']} repl mismatch"

print(
    f"[PASS] cave={len(cave_bin)} B (0x{len(cave_bin):x}) <= 2048 B, "
    f"sha256={cave_sha}, {insn_count} A32 insns + {(len(cave_bin) - insn_count * 4) // 4} litpool words, "
    f"single .text AX, 0 VFP/NEON/BLX/unknown, {ext_branches} verified external branches, "
    f"{len(syms)} symbols, 22/22 hunks OK"
)
PY

if [[ "${SKIP_CARGO}" -eq 1 ]]; then
  echo "=== [3/4] & [4/4] Skipped (--skip-cargo) ==="
  exit 0
fi

export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}"
export RUST_TEST_THREADS="${RUST_TEST_THREADS:-8}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-8}"

if [[ "${REQUIRE_FW}" -eq 1 ]]; then
  export GR4_REQUIRE_FW=1
fi

echo "=== [3/4] gr-fw-hooks no_std check + descriptor/fence/INITFS (QM-UI-01) tests ==="
cargo clippy -p gr-fw-hooks --no-default-features -- -D warnings
cargo test -p gr-fw-hooks ricoh_gr4_cfw_ui

echo "=== [4/4] Unicorn ARM32 cold-emulation suite (gr4_cfw_ui_unicorn) ==="
cargo test -p gr-sim-cpu-rtos --test gr4_cfw_ui_unicorn

echo "ALL GR4 CFW UI CHECKS PASSED."
