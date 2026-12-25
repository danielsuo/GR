#!/usr/bin/env bash
# Deterministic ARMv7-A Cortex-A7 NEON gate for the `afnn`
# inference runtime and `AFNN` v1 container (shared by scripts/verify.sh and
# .github/workflows/ci.yml).
#
# Checks:
#   1. Cross-assembles `af/vision/asm/afnn_neon_a7.S` for BOTH
#      `armv7-unknown-linux-musleabihf` (repo-canonical static QEMU target) and
#      `armv7-unknown-linux-gnueabihf` (`-mcpu=cortex-a7 -mfpu=neon-vfpv4
#      -mfloat-abi=hard -marm -Wall -Werror`), asserting byte-identical `.text`,
#      0 relocations, 0 undefined symbols, 0 `.data`/`.bss`/`.rodata` (only
#      `.text` is ALLOC, `AX`), and exact 22 leaf kernel symbols.
#      Also builds `af/vision` `afnn_neon_verify` (host + static ARMv7 musl) and
#      runs the `afnn` unit test binary on `qemu-arm -cpu cortex-a7` (plus
#      `cargo build --lib --target armv7-unknown-linux-gnueabihf` when that
#      rustup target is installed).
#   2. Static ISA + source-hygiene audit:
#      - All 22 leaf asm kernels: 0 FP/VFP float ops, 0 ARMv8-only ops,
#        0 `bl`/`blx`/`svc`/`bkpt`/`udf` (incl. conditional), 0 NEON multiplies
#        (outside `vqrdmulh.s32` requant) in multiply-free kernels
#        (`u0b`, `k7c`, `u3c`, `u1e`, `u4a`), `vpush {d8..}` whenever
#        `d8..d15`/`q4..q7` is touched, hoisted `ldrhne` in `u3c`, and strided
#        `pld [r0, r8, lsl #2]` in `u4a`.
#      - All `gr_af_vision::afnn::*` Rust symbols in the linked ARM ELF:
#        0 FP/VFP float ops and 0 ARMv8-only ops.
#      - Source hygiene on `af/vision/src/afnn*`: 0 `unsafe` outside
#        `ffi.rs`, 0 `static mut`, 0 `#[allow(...)]`, 0 `.unwrap()`/`.expect()`,
#        0 `panic!`/`todo!`/`unimplemented!`/`unreachable!`, 0 `f32`/`f64`.
#   3. End-to-end `x86_64` (`scalar-ref`) vs `qemu-arm -cpu cortex-a7`
#      (`armv7-neon`) bit-exact SHA-256 parity (0 LSB drift) across all kernels,
#      adversarial overflow/tail shapes, synthetic `SceneNet` + `SplitPupilNet`
#      + `DefocusNet` + `K`-expert delta-MoE graphs, and malformed-`AFNN` tests,
#      with raw-asm AAPCS-VFP `r4-r11, d8-d15, sp` canary checks enabled on ARM
#      (`aapcs_mask == 0x3fffff`, all 22/22 leaf kernels exercised).
#   4. Dynamic QEMU-ARM (`-cpu cortex-a7 -d in_asm,exec,nochain -dfilter ...`)
#      TB-trace scoring under the exact W3A/W3A+ `a7_strict_64b` pipeline model,
#      mapping TB PCs through `llvm-objdump` so Capstone and capstone-less
#      (`OBJD-T`/`OBJD-A`) QEMU builds produce identical cycle counts, asserting 0
#      unparsed insns, 0 dynamic FP insns, and `|delta| <= 3.0%` vs all 21
#      pinned W3A / W3A+ v3 `comp_cyc_strict` anchors.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

JSON_OUT=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --json-out)
      JSON_OUT="$2"
      shift 2
      ;;
    *)
      echo "usage: $0 [--json-out PATH]" >&2
      exit 2
      ;;
  esac
done

export PATH="${HOME}/.local/bin:${PATH}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
ARM_TARGET="armv7-unknown-linux-musleabihf"
GNU_TARGET="armv7-unknown-linux-gnueabihf"

QEMU_ARM="${QEMU_ARM:-$(command -v qemu-arm)}"
SYSROOT="$(rustc --print sysroot)"
HOST_TRIPLE="$(rustc -vV | awk '/^host:/ {print $2}')"
LLVM_BIN="${SYSROOT}/lib/rustlib/${HOST_TRIPLE}/bin"

find_llvm_tool() {
  local name="$1"
  if [[ -x "${LLVM_BIN}/${name}" ]]; then
    echo "${LLVM_BIN}/${name}"
  else
    command -v "${name}-19" || command -v "${name}-20" || command -v "${name}-18" || command -v "${name}"
  fi
}

CLANG="${GR_ARM_CLANG:-${CLANG:-$(command -v clang-19 || command -v clang-20 || command -v clang-18 || command -v clang)}}"
OBJDUMP="${OBJDUMP:-$(find_llvm_tool llvm-objdump)}"
READELF="${READELF:-$(find_llvm_tool llvm-readelf)}"
LLVM_NM="${LLVM_NM:-$(find_llvm_tool llvm-nm)}"
OBJCOPY="${OBJCOPY:-$(find_llvm_tool llvm-objcopy)}"
TARGET_DIR="$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/afnn_neon_arm.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "=== [1/4] Assemble afnn_neon_a7.S (musl + gnueabihf) & build gr-af-vision ==="
ASM_FLAGS=(-mcpu=cortex-a7 -mfpu=neon-vfpv4 -mfloat-abi=hard -marm -Wall -Werror -c)
"${CLANG}" "--target=${ARM_TARGET}" "${ASM_FLAGS[@]}" af/vision/asm/afnn_neon_a7.S -o "${TMP_DIR}/musl.o"
"${CLANG}" "--target=${GNU_TARGET}" "${ASM_FLAGS[@]}" af/vision/asm/afnn_neon_a7.S -o "${TMP_DIR}/gnu.o"
"${CLANG}" "--target=${GNU_TARGET}" "${ASM_FLAGS[@]}" af/vision/asm/afnn_aapcs_check.S -o "${TMP_DIR}/aapcs_gnu.o"
"${OBJCOPY}" -O binary --only-section=.text "${TMP_DIR}/musl.o" "${TMP_DIR}/musl.text"
"${OBJCOPY}" -O binary --only-section=.text "${TMP_DIR}/gnu.o" "${TMP_DIR}/gnu.text"

if command -v rustup >/dev/null 2>&1 && rustup target list --installed | grep -qx "${GNU_TARGET}"; then
  RUSTFLAGS="-C target-cpu=cortex-a7" \
    cargo build --release --lib -p gr-af-vision --no-default-features --features neon --target "${GNU_TARGET}" --quiet
  echo "gnueabihf rustc lib build: OK (no_std + neon, -C target-cpu=cortex-a7)"
fi

cargo build --release -p gr-af-vision --example afnn_neon_verify --quiet
cargo build --release -p gr-af-vision --target "${ARM_TARGET}" --features std,neon --example afnn_neon_verify --quiet
cargo test --release -p gr-af-vision --test afnn_neon --target "${ARM_TARGET}" --quiet
cargo test --release -p gr-af-vision --test camera_agnostic_models --target "${ARM_TARGET}" --quiet

HOST_BIN="${TARGET_DIR}/release/examples/afnn_neon_verify"
ARM_BIN="${TARGET_DIR}/${ARM_TARGET}/release/examples/afnn_neon_verify"
FILE_INFO="$(file "${ARM_BIN}")"
echo "${FILE_INFO}" >&2
grep -q "statically linked" <<<"${FILE_INFO}"

echo "=== [2/4] Host x86_64 vs qemu-arm Cortex-A7 bit-exact parity + raw-asm AAPCS ==="
"${HOST_BIN}" parity --dump "${TMP_DIR}/host_parity.bin" > "${TMP_DIR}/host_parity.txt"
"${QEMU_ARM}" -cpu cortex-a7 "${ARM_BIN}" parity --aapcs --dump "${TMP_DIR}/arm_parity.bin" > "${TMP_DIR}/arm_parity.txt"

echo "=== [3/4] ISA / reloc / section / hygiene audit & [4/4] a7_strict_64b QEMU TB-trace ==="
python3 -B - \
  "${ROOT_DIR}" \
  "${TMP_DIR}" \
  "${ARM_BIN}" \
  "${QEMU_ARM}" \
  "${OBJDUMP}" \
  "${READELF}" \
  "${LLVM_NM}" \
  "${CARGO_BUILD_JOBS}" \
  "${JSON_OUT}" <<'PY'
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

root = Path(sys.argv[1])
tmp = Path(sys.argv[2])
arm_bin = Path(sys.argv[3])
qemu_arm = sys.argv[4]
objdump = sys.argv[5]
readelf = sys.argv[6]
llvm_nm = sys.argv[7]
jobs = max(1, min(8, int(sys.argv[8])))
json_out = sys.argv[9]

EXPECTED_KERNELS = [
    "k1a_pw_q7x8_2x4_neon",
    "k2a_dw3x3_s8_s1_neon",
    "k2a_dw3x3_s8_s2_neon",
    "k2b_dw5x5_s8_s1_neon",
    "k3_wino_in_neon",
    "k3_wino_out_neon",
    "k4b_w4a8_vtbl_dequant_4x2_neon",
    "k4c_w4a8_unpack_4x2_neon",
    "k5b_tl2_lut_build_neon",
    "k7c_tern_tl2_blk50_4x16_neon",
    "k7a_pw_s8_blk50_2x4_neon",
    "u0a_costvol_1d_u16_u64_neon",
    "u0b_tern_tl2_chunk_4x16_neon",
    "u1d_w1a8_lut4_build_neon",
    "u1e_w1a8_lut4_4x16_neon",
    "u3b_pw_w4a8_bcsr_4x2_neon",
    "u3c_tern_tl2_bcsr_4x16_neon",
    "u4a_shiftconv_s8_neon",
    "u4d_dw3x3_w5_s16_neon",
    "u5a_moe_router_s8_neon",
    "u5b_gyro_warp_tile_sad_neon",
    "u5c_ycc422_down4_s8_neon",
]
EXPECTED_SET = set(EXPECTED_KERNELS)

NEON_MULFREE = {
    "k7c_tern_tl2_blk50_4x16_neon",
    "u0b_tern_tl2_chunk_4x16_neon",
    "u1e_w1a8_lut4_4x16_neon",
    "u3c_tern_tl2_bcsr_4x16_neon",
    "u4a_shiftconv_s8_neon",
}

CONDS = ("eq", "ne", "cs", "hs", "cc", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le")
FORBIDDEN_CALLS = (
    {"bl", "blx", "svc", "bkpt", "udf", "hlt"}
    | {f"bl{c}" for c in CONDS}
    | {f"blx{c}" for c in CONDS}
)
FORBIDDEN_ARMV8 = {
    "sdot", "vsdot", "udot", "vudot", "vusdot", "vsudot",
    "vmmla", "vsmmla", "vummla", "vusmmla",
    "vrinta", "vrintn", "vrintp", "vrintm", "vrintx", "vrintz", "vrintr",
    "vcvta", "vcvtn", "vcvtp", "vcvtm", "vmaxnm", "vminnm",
    "vsel", "vseleq", "vselge", "vselgt", "vselvs",
    "vcadd", "vcmla", "vjcvt", "vfmab", "vfmat", "vbfdot", "vbfmmla",
    "aese", "aesd", "aesmc", "aesimc",
    "sha1c", "sha1p", "sha1m", "sha1h", "sha1su0", "sha1su1",
    "sha256h", "sha256h2", "sha256su0", "sha256su1",
    "crc32b", "crc32h", "crc32w", "crc32cb", "crc32ch", "crc32cw",
    "lda", "ldab", "ldah", "ldaex", "ldaexb", "ldaexh", "ldaexd",
    "stl", "stlb", "stlh", "stlex", "stlexb", "stlexh", "stlexd",
    "sevl", "hlt",
}
FORBIDDEN_FP_BASES = {
    "vcvt", "vcvtr", "vcvtb", "vcvtt", "vsqrt", "vdiv",
    "vfma", "vfms", "vfnma", "vfnms", "vnmla", "vnmls", "vnmul",
    "vrecpe", "vrecps", "vrsqrte", "vrsqrts", "vcmp", "vcmpe",
    "vmrs", "vmsr",
}
SREG_RE = re.compile(r"\bs(?:3[01]|[12][0-9]|[0-9])\b")

# ---- 1. Parity & AAPCS check ----
host_lines = (tmp / "host_parity.txt").read_text("utf-8").splitlines()
arm_lines = (tmp / "arm_parity.txt").read_text("utf-8").splitlines()
host_cases = [ln for ln in host_lines if ln.startswith("CASE ")]
arm_cases = [ln for ln in arm_lines if ln.startswith("CASE ")]
assert len(host_cases) >= 100 and host_cases == arm_cases, (
    f"CASE lines diverged: host={len(host_cases)} arm={len(arm_cases)} "
    f"first_diff={next(((a, b) for a, b in zip(host_cases, arm_cases) if a != b), None)}"
)

def parse_summary(lines: list[str]) -> dict[str, str]:
    sums = [ln for ln in lines if ln.startswith("SUMMARY ")]
    assert len(sums) == 1, sums
    return dict(tok.split("=", 1) for tok in sums[0].split()[1:])

hs = parse_summary(host_lines)
as_ = parse_summary(arm_lines)
assert hs["arch"] == "x86_64" and hs["backend"] == "scalar-ref", hs
assert as_["arch"] == "arm" and as_["backend"] == "armv7-neon", as_
assert hs["cases"] == as_["cases"] == str(len(host_cases))
assert hs["bytes"] == as_["bytes"]
assert hs["malformed_ok"] == as_["malformed_ok"] and int(hs["malformed_ok"]) >= 200
assert hs["PARITY_SHA256"] == as_["PARITY_SHA256"], (hs, as_)
host_dump = (tmp / "host_parity.bin").read_bytes()
arm_dump = (tmp / "arm_parity.bin").read_bytes()
assert host_dump == arm_dump and len(host_dump) > int(hs["bytes"]), "raw parity dump diverged"
assert hashlib.sha256(host_dump).hexdigest() == hs["PARITY_SHA256"], "SHA-256 self-check vs hashlib failed"
assert int(as_["aapcs_calls"]) >= len(EXPECTED_KERNELS), as_
assert int(as_["aapcs_mask"], 16) == (1 << len(EXPECTED_KERNELS)) - 1, as_
print(
    f"PARITY OK: cases={hs['cases']} bytes={hs['bytes']} malformed_ok={hs['malformed_ok']} "
    f"aapcs_calls={as_['aapcs_calls']} aapcs_mask={as_['aapcs_mask']} (22/22) "
    f"sha256={hs['PARITY_SHA256']}"
)

# ---- 2. Object section / reloc / undef / byte-identity audit ----
musl_text = (tmp / "musl.text").read_bytes()
gnu_text = (tmp / "gnu.text").read_bytes()
text_sha = hashlib.sha256(gnu_text).hexdigest()
assert musl_text == gnu_text and len(gnu_text) > 0, "musl vs gnueabihf .text mismatch"

sec_re = re.compile(
    r"^\s*\[\s*\d+\]\s+(\S+)\s+(\S+)\s+[0-9a-f]+\s+[0-9a-f]+\s+([0-9a-f]+)\s+[0-9a-f]+\s+([A-Za-z]*)\s+\d+\s+\d+\s+\d+"
)
for obj_name in ("musl.o", "gnu.o"):
    obj = tmp / obj_name
    rel = subprocess.check_output([readelf, "-r", "-W", str(obj)], text=True)
    assert "no relocations" in rel.lower(), f"unexpected reloc in {obj_name}: {rel}"
    undef = subprocess.check_output([llvm_nm, "-u", str(obj)], text=True).strip()
    assert undef == "", f"unexpected undef sym in {obj_name}: {undef}"
    secs = subprocess.check_output([readelf, "-S", "-W", str(obj)], text=True)
    alloc_secs = []
    for ln in secs.splitlines():
        m = sec_re.match(ln)
        if not m:
            continue
        sname, _, sz_hex, flg = m.groups()
        if "A" in flg and int(sz_hex, 16) > 0:
            alloc_secs.append((sname, flg, int(sz_hex, 16)))
        assert sname not in (".data", ".bss", ".rodata") or int(sz_hex, 16) == 0, (obj_name, ln)
    assert alloc_secs == [(".text", "AX", len(gnu_text))], (obj_name, alloc_secs)
    nm_out = subprocess.check_output([llvm_nm, "--defined-only", "-g", str(obj)], text=True)
    got_syms = {ln.split()[-1] for ln in nm_out.splitlines() if ln.strip()}
    assert got_syms == EXPECTED_SET, f"{obj_name} sym mismatch: {got_syms ^ EXPECTED_SET}"

# ---- 3. Source hygiene audit (strip // comments and /* */ comments) ----
def strip_rust_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)

src_files = [root / "af/vision/src/afnn.rs"] + sorted((root / "af/vision/src/afnn").glob("*.rs"))
for sf in src_files:
    code = strip_rust_comments(sf.read_text("utf-8"))
    for pat, label in [
        (r"\bstatic\s+mut\b", "static mut"),
        (r"#!?\s*\[\s*allow\s*\(", "#[allow(...)]"),
        (r"\.unwrap\s*\(", ".unwrap()"),
        (r"\.expect\s*\(", ".expect()"),
        (r"\.unwrap_or_default\s*\(", ".unwrap_or_default()"),
        (r"\b(?:panic|todo|unimplemented|unreachable)!", "panic macro"),
        (r"\bf(?:32|64)\b", "float type"),
    ]:
        m = re.search(pat, code)
        assert m is None, f"hygiene violation ({label}) in {sf}: {m.group(0)}"
    if sf.name != "ffi.rs":
        m = re.search(r"\bunsafe\b", code)
        assert m is None, f"unsafe outside ffi.rs in {sf}"

# ---- 4. Disassemble & ISA-audit all 22 leaf kernels + afnn Rust symbols ----
nm_elf = subprocess.check_output([llvm_nm, "--defined-only", "-S", "-n", str(arm_bin)], text=True)
elf_syms: list[tuple[int, int, str]] = []
for ln in nm_elf.splitlines():
    parts = ln.split()
    if len(parts) == 4 and parts[2] in ("T", "t") and parts[3] in EXPECTED_SET:
        elf_syms.append((int(parts[0], 16), int(parts[1], 16), parts[3]))
elf_syms.sort()
assert {n for _, _, n in elf_syms} == EXPECTED_SET, elf_syms

def is_fp_insn(mnem: str, base: str, ops: str) -> bool:
    if any(t in mnem for t in (".f16", ".f32", ".f64")):
        return True
    if base in FORBIDDEN_FP_BASES:
        return True
    if base.startswith("v") and SREG_RE.search(ops):
        return True
    return False

objd_insn_re = re.compile(
    r"^\s*([0-9a-f]+):\s+([0-9a-f]{2}(?:\s+[0-9a-f]{2}){3}|[0-9a-f]{8})\s+(\S+)(?:\s+(.*))?$",
    re.I,
)
pc_to_raw: dict[int, str] = {}
total_leaf_insns = 0
mulfree_ok: set[str] = set()
u3c_hoisted = False
u4a_strided_pld = False

for addr, size, name in elf_syms:
    dis = subprocess.check_output(
        [
            objdump, "-d", "--mcpu=cortex-a7", "--mattr=+neon,+vfp4",
            f"--start-address=0x{addr:x}", f"--stop-address=0x{addr + size:x}",
            str(arm_bin),
        ],
        text=True,
    )
    has_vpush = False
    uses_callee_d = False
    seq: list[tuple[str, str]] = []
    for ln in dis.splitlines():
        m = objd_insn_re.match(ln)
        if not m:
            continue
        pc = int(m.group(1), 16)
        raw_hex = m.group(2).replace(" ", "")
        mnem = m.group(3).lower()
        ops_full = (m.group(4) or "").strip()
        if mnem.startswith("."):
            continue
        # Strip trailing comments and <sym+off> annotations from branch operands.
        ops = ops_full.split("@")[0].split(";")[0]
        ops = re.sub(r"<[^>]*>", "", ops).strip().lower()
        base = mnem.split(".")[0]
        assert base not in FORBIDDEN_ARMV8, f"ARMv8 op {mnem} in {name}: {ln}"
        assert not is_fp_insn(mnem, base, ops), f"FP/VFP op {mnem} in {name}: {ln}"
        assert base not in FORBIDDEN_CALLS, f"non-leaf/trap op {mnem} in {name}: {ln}"
        if name in NEON_MULFREE:
            assert base not in ("vmul", "vmull", "vmla", "vmlal", "vmls", "vmlsl"), (
                f"NEON multiply {mnem} in multiply-free {name}: {ln}"
            )
        if base == "vpush" and "d8" in ops:
            has_vpush = True
        if re.search(r"\b(?:d(?:8|9|1[0-5])|q[4-7])\b", ops):
            uses_callee_d = True
        if name == "u4a_shiftconv_s8_neon" and base == "pld" and "lsl #2" in ops:
            u4a_strided_pld = True
        seq.append((mnem, ops))
        pc_to_raw[pc] = f"{raw_hex} {mnem} {ops}".strip()
        total_leaf_insns += 1
    assert not (uses_callee_d and not has_vpush), f"missing vpush {{d8..}} in {name}"
    if name in NEON_MULFREE:
        mulfree_ok.add(name)
    if name == "u3c_tern_tl2_bcsr_4x16_neon":
        for i, (mn, _) in enumerate(seq):
            if mn == "ldrhne":
                tail = [m2 for m2, _ in seq[i + 1 : i + 6]]
                if "bne" in tail and tail[: tail.index("bne")].count("vaddw.s8") >= 2:
                    u3c_hoisted = True

assert mulfree_ok == NEON_MULFREE
assert u3c_hoisted, "u3c missing hoisted ldrhne before final two vaddw.s8 (W3A+ P3-2)"
assert u4a_strided_pld, "u4a missing strided pld [r0, r8, lsl #2] (W3A+ P2-1)"

# Audit all Rust gr_af_vision::afnn::* functions in the linked ARM ELF for 0 FP / 0 ARMv8.
nm_dem = subprocess.check_output([llvm_nm, "--defined-only", "-S", "-n", "-C", str(arm_bin)], text=True)
rust_ranges: list[tuple[int, int, str]] = []
for ln in nm_dem.splitlines():
    parts = ln.split(None, 3)
    if len(parts) == 4 and parts[2] in ("T", "t") and "gr_af_vision::afnn::" in parts[3]:
        rust_ranges.append((int(parts[0], 16) & ~1, int(parts[1], 16), parts[3]))
rust_insns = 0
for addr, size, name in rust_ranges:
    if size == 0:
        continue
    dis = subprocess.check_output(
        [
            objdump, "-d", "--mcpu=cortex-a7", "--mattr=+neon,+vfp4",
            f"--start-address=0x{addr:x}", f"--stop-address=0x{addr + size:x}",
            str(arm_bin),
        ],
        text=True,
    )
    for ln in dis.splitlines():
        m = objd_insn_re.match(ln)
        if not m:
            continue
        mnem = m.group(3).lower()
        if mnem.startswith("."):
            continue
        ops = re.sub(r"<[^>]*>", "", (m.group(4) or "").split("@")[0].split(";")[0]).strip().lower()
        base = mnem.split(".")[0]
        assert base not in FORBIDDEN_ARMV8, f"ARMv8 op {mnem} in Rust {name}: {ln}"
        assert not is_fp_insn(mnem, base, ops), f"FP/VFP op {mnem} in Rust {name}: {ln}"
        rust_insns += 1

print(
    f"ISA OK: 22 leaf kernels (.text={len(gnu_text)} B, {total_leaf_insns} insns, "
    f"musl==gnueabihf sha256={text_sha[:16]}...), 0 relocs, 0 undefs, 0 .data/.bss/.rodata, "
    f"0 FP, 0 ARMv8, 0 bl/blx, {len(mulfree_ok)}/5 mul-free, u3c_hoisted=OK, u4a_strided_pld=OK, "
    f"Rust afnn={len(rust_ranges)} syms ({rust_insns} insns, 0 FP, 0 ARMv8), hygiene=OK"
)

# ---- 5. Exact W3A/W3A+ a7_strict_64b pipeline model (zero drift vs a7_cycle_model_u.py) ----
GPR_ALIAS = {"sb": "r9", "sl": "r10", "fp": "r11", "ip": "r12", "sp": "r13", "lr": "r14", "pc": "r15"}
REG_TOK_RE = re.compile(r"\b(q(?:1[0-5]|[0-9])|d(?:3[01]|[12][0-9]|[0-9])|r(?:1[0-5]|[0-9])|sb|sl|fp|ip|sp|lr|pc)\b")
BRACE_RE = re.compile(r"\{([^}]*)\}")
HEX_PREFIX_RE = re.compile(r"^(?:[0-9a-f]{8}|[0-9a-f]{4}(?:\s+[0-9a-f]{4})?)\s+(\S+)(?:\s+(.*))?$", re.I)
COND_BX = {f"bx{cc}" for cc in CONDS}

KNOWN_NEON_BASES = {
    "vld1", "vld2", "vld3", "vld4", "vst1", "vst2", "vst3", "vst4",
    "vldr", "vstr", "vldm", "vldmia", "vldmdb", "vstm", "vstmia", "vstmdb",
    "vpush", "vpop", "vtbl", "vtbx",
    "vmull", "vqdmull", "vmlal", "vmlsl", "vqdmlal", "vqdmlsl",
    "vuzp", "vzip", "vtrn", "vmul", "vmla", "vmls", "vqrdmulh", "vqdmulh",
    "vaddw", "vsubw", "vpadal", "vabal", "vaddl", "vsubl", "vpaddl", "vmovl", "vshll", "vabdl",
    "vmovn", "vqmovn", "vqmovun", "vshrn", "vrshrn", "vqshrn", "vqrshrn",
    "vqrshl", "vqshl", "vrshl", "vshl", "vshr", "vrshr", "vsra", "vrsra", "vsli", "vsri",
    "vand", "veor", "vorr", "vorn", "vbic", "vmvn", "vbsl", "vbit", "vbif",
    "vext", "vdup", "vmov", "vrev16", "vrev32", "vrev64",
    "vadd", "vsub", "vqadd", "vqsub", "vhadd", "vhsub", "vrhadd", "vabd", "vaba",
    "vmax", "vmin", "vabs", "vqabs", "vneg", "vqneg", "vtst",
    "vpadd", "vpmax", "vpmin", "vcnt", "vclz", "vcls",
    "vceq", "vcge", "vcgt", "vcle", "vclt", "vswp",
}
KNOWN_INT_BASES = {
    "b", "bx", "beq", "bne", "bcs", "bhs", "bcc", "blo", "bmi", "bpl",
    "bvs", "bvc", "bhi", "bls", "bge", "blt", "bgt", "ble", "cbz", "cbnz",
    "pld", "pldw", "pli", "nop", "it", "ite", "itt",
    "push", "pop", "ldm", "ldmia", "ldmdb", "ldmib", "ldmda", "stm", "stmia", "stmdb", "stmib", "stmda",
    "ldr", "ldrb", "ldrsb", "ldrh", "ldrsh", "ldrd",
    "str", "strb", "strh", "strd",
    "smull", "umull", "smlal", "umlal", "smmul", "smmulr", "smmla", "smmlar",
    "mul", "mla", "mls", "smlabb", "smlad", "smulbb", "smlabt", "smlatb", "smlatt",
    "cmp", "cmn", "tst", "teq",
    "ssat", "usat", "qadd", "qsub", "qdadd", "qdsub",
    "sxtb", "uxtb", "sxth", "uxth", "sbfx", "ubfx", "bfi", "bfc", "clz", "pkhbt", "pkhtb", "rev", "rev16",
    "mov", "movs", "movw", "movt", "mvn", "mvns", "adr",
    "add", "adds", "adc", "adcs", "sub", "subs", "sbc", "sbcs", "rsb", "rsbs", "rsc",
    "and", "ands", "orr", "orrs", "eor", "eors", "bic", "bics",
    "lsl", "lsls", "lsr", "lsrs", "asr", "asrs", "ror", "rors", "rrx",
    "usad8", "usada8", "sel", "sdiv", "udiv", "umaal", "sxtah", "uxtah", "sxtab", "uxtab",
} | COND_BX

def expand_reg(tok: str) -> list[str]:
    tok = GPR_ALIAS.get(tok, tok)
    if tok.startswith("q"):
        n = int(tok[1:])
        return [f"d{2*n}", f"d{2*n+1}"]
    return [tok]

def expand_reg_list(s: str) -> list[str]:
    out: list[str] = []
    for part in s.split(","):
        part = re.sub(r"\[[^\]]*\]", "", part.strip())
        if "-" in part:
            a, b = [GPR_ALIAS.get(x.strip(), x.strip()) for x in part.split("-", 1)]
            if a and b and a[0] == b[0] and a[1:].isdigit() and b[1:].isdigit():
                for i in range(int(a[1:]), int(b[1:]) + 1):
                    out.extend(expand_reg(f"{a[0]}{i}"))
                continue
        for m in REG_TOK_RE.findall(part):
            out.extend(expand_reg(m))
    return out

def split_top_commas(ops: str) -> list[str]:
    parts, cur, depth = [], [], 0
    for ch in ops:
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts

def strip_cond(base: str) -> str:
    if base.startswith("v") or base in ("pld", "pldw", "nop", "bx", "b", "bl", "blx"):
        return base
    for cc in CONDS:
        if base.endswith(cc) and len(base) > len(cc) + 1:
            stem = base[:-len(cc)]
            if stem in (
                "mov", "movs", "movw", "movt", "mvn", "add", "adds", "adc", "sub", "subs", "sbc",
                "rsb", "rsbs", "cmp", "cmn", "tst", "and", "ands", "orr", "orrs", "eor", "eors",
                "bic", "lsl", "lsr", "asr", "ldr", "ldrb", "ldrsb", "ldrh", "ldrsh", "str",
                "strb", "strh", "mul", "mla", "ssat", "usat", "sxtb", "uxtb", "sxth", "uxth",
                "b", "pop", "push", "adr", "clz", "qadd", "qsub",
            ):
                return stem
    return base

@dataclass(frozen=True)
class Insn:
    mnem: str
    base: str
    ops: str
    unit: str
    issue: int
    lat: int
    acc_fwd: int
    acc_kind: str
    reads: tuple[str, ...]
    acc_reads: tuple[str, ...]
    writes: tuple[str, ...]
    is_sp_str: bool
    is_vld: bool
    is_cond_br: bool
    br_target: int | None
    is_fp: bool
    is_pld: bool

def classify_insn_strict(raw: str, unparsed: set[str]) -> Insn:
    m = HEX_PREFIX_RE.match(raw.strip())
    if not m:
        unparsed.add(f"RAW:{raw.strip()}")
        return Insn(raw, "nop", "", "alu", 1, 1, 0, "", (), (), (), False, False, False, None, False, False)
    mnem = m.group(1).lower()
    ops = (m.group(2) or "").split("@")[0].split(";")[0].strip().lower()
    is_fp = any(t in mnem for t in (".f32", ".f64", ".f16"))
    base_raw = mnem.split(".")[0]
    base = strip_cond(base_raw)
    base_chk = base
    if base_chk == base_raw and not base_raw.startswith("v"):
        for cc in CONDS:
            if base_raw.endswith(cc) and base_raw[:-2] in (
                "lsls", "lsrs", "asrs", "rors", "orrs", "eors", "bics", "mvns", "adcs", "sbcs", "rsc", "rscs",
            ):
                base_chk = base_raw[:-2]
                break
    if base_raw in COND_BX:
        rd = tuple(r for t in REG_TOK_RE.findall(ops) for r in expand_reg(t))
        return Insn(mnem, base_raw, ops, "br", 1, 1, 0, "", rd, (), (), False, False, True, None, False, False)
    if base_chk.startswith("v"):
        if base_chk not in KNOWN_NEON_BASES:
            unparsed.add(mnem)
    elif base_chk not in KNOWN_INT_BASES and base_raw not in KNOWN_INT_BASES:
        unparsed.add(mnem)

    args = split_top_commas(ops) if ops else []

    def regs_of(s: str) -> list[str]:
        if "{" in s:
            bm = BRACE_RE.search(s)
            return expand_reg_list(bm.group(1)) if bm else []
        return [r for t in REG_TOK_RE.findall(s) for r in expand_reg(t)]

    if base_raw in (
        "b", "bx", "beq", "bne", "bcs", "bhs", "bcc", "blo", "bmi", "bpl",
        "bvs", "bvc", "bhi", "bls", "bge", "blt", "bgt", "ble", "cbz", "cbnz",
    ):
        tm = re.search(r"#?0x([0-9a-f]+)", ops)
        tgt = int(tm.group(1), 16) if tm else None
        return Insn(mnem, base_raw, ops, "br", 1, 1, 0, "", tuple(regs_of(ops)), (), (), False, False, base_raw not in ("b", "bx"), tgt, is_fp, False)
    if base in ("pld", "pldw", "pli"):
        return Insn(mnem, base, ops, "pld", 1, 0, 0, "", tuple(regs_of(ops)), (), (), False, False, False, None, is_fp, True)
    if base in ("nop", "it", "ite", "itt"):
        return Insn(mnem, base, ops, "alu", 1, 0, 0, "", (), (), (), False, False, False, None, is_fp, False)
    if base.startswith("vld") or base.startswith("vst"):
        is_ld = base.startswith("vld")
        if base in ("vldm", "vldmia", "vldmdb", "vstm", "vstmia", "vstmdb") and len(args) >= 2:
            addr_regs, dregs = regs_of(args[0]), regs_of(args[1])
        else:
            dregs = regs_of(args[0]) if args else []
            addr_regs = [r for a in args[1:] for r in regs_of(a)]
        n_d = max(1, len(dregs))
        if is_ld:
            lat = 5 if base == "vld4" else 4
            return Insn(mnem, base, ops, "neon_ls", n_d, lat, 0, "", tuple(addr_regs), (), tuple(dregs), False, True, False, None, is_fp, False)
        return Insn(mnem, base, ops, "neon_ls", n_d, 1, 0, "", tuple(dregs + addr_regs), (), (), False, False, False, None, is_fp, False)
    if base in ("vpush", "vpop"):
        dregs = regs_of(ops)
        n_d = max(1, len(dregs))
        if base == "vpush":
            return Insn(mnem, base, ops, "neon_ls", n_d, 1, 0, "", tuple(dregs + ["r13"]), (), ("r13",), False, False, False, None, is_fp, False)
        return Insn(mnem, base, ops, "neon_ls", n_d, 4, 0, "", ("r13",), (), tuple(dregs + ["r13"]), False, True, False, None, is_fp, False)
    if base.startswith("v"):
        dst = regs_of(args[0]) if args else []
        src = [r for a in args[1:] for r in regs_of(a)]
        is_q_dst = len(dst) >= 2
        if base in ("vtbl", "vtbx"):
            tbl = regs_of(args[1]) if len(args) > 1 else ["d0"]
            tlen = max(1, min(4, len(tbl)))
            return Insn(mnem, base, ops, "neon", tlen, 2 + tlen, 0, "", tuple(src), (), tuple(dst), False, False, False, None, is_fp, False)
        if base in ("vmull", "vqdmull"):
            iss = 4 if "32" in mnem else 2
            return Insn(mnem, base, ops, "neon", iss, 5, iss, "mla", tuple(src), (), tuple(dst), False, False, False, None, is_fp, False)
        if base in ("vmlal", "vmlsl", "vqdmlal", "vqdmlsl"):
            iss = 4 if "32" in mnem else 2
            return Insn(mnem, base, ops, "neon", iss, 5, iss, "mla", tuple(src), tuple(dst), tuple(dst), False, False, False, None, is_fp, False)
        if base in ("vuzp", "vzip", "vtrn"):
            both = tuple(dst + src)
            return Insn(mnem, base, ops, "neon", 4 if is_q_dst else 2, 3, 0, "", both, (), both, False, False, False, None, is_fp, False)
        if base in ("vmul", "vmla", "vmls"):
            iss = (4 if any(s in mnem for s in (".i32", ".s32", ".u32")) else 2) if is_q_dst else (2 if "32" in mnem else 1)
            return Insn(mnem, base, ops, "neon", iss, 5, iss, "mla", tuple(src), tuple(dst) if base != "vmul" else (), tuple(dst), False, False, False, None, is_fp, False)
        if base in ("vqrdmulh", "vqdmulh"):
            iss = (4 if "32" in mnem else 2) if is_q_dst else (2 if "32" in mnem else 1)
            return Insn(mnem, base, ops, "neon", iss, 6, 0, "", tuple(src), (), tuple(dst), False, False, False, None, is_fp, False)
        if base in ("vaddw", "vsubw", "vpadal", "vabal"):
            if base in ("vaddw", "vsubw") and len(args) >= 3:
                acc, other = regs_of(args[1]), regs_of(args[2])
            else:
                acc, other = dst, src
            iss = 2 if is_q_dst else 1
            return Insn(mnem, base, ops, "neon", iss, 3, iss, "addw", tuple(other), tuple(acc), tuple(dst), False, False, False, None, is_fp, False)
        if base in ("vaddl", "vsubl", "vpaddl", "vmovl", "vshll", "vabdl"):
            return Insn(mnem, base, ops, "neon", 2, 3, 2, "addw", tuple(src), (), tuple(dst), False, False, False, None, is_fp, False)
        if base in ("vmovn", "vqmovn", "vqmovun", "vshrn", "vrshrn", "vqshrn", "vqrshrn"):
            return Insn(mnem, base, ops, "neon", 2, 3, 0, "", tuple(src), (), tuple(dst), False, False, False, None, is_fp, False)
        if base in ("vqrshl", "vqshl", "vrshl", "vshl", "vshr", "vrshr", "vsra"):
            lat = 4 if base in ("vqrshl", "vqshl", "vrshl") else 3
            return Insn(mnem, base, ops, "neon", 2 if is_q_dst else 1, lat, 0, "", tuple(src), (), tuple(dst), False, False, False, None, is_fp, False)
        if base == "vmov" and len(args) == 3:
            r0, r1, r2 = regs_of(args[0]), regs_of(args[1]), regs_of(args[2])
            if r0 and r1 and r0[0].startswith("r") and r1[0].startswith("r"):
                return Insn(mnem, base, ops, "neon", 1, 4, 0, "", tuple(r2), (), tuple(r0 + r1), False, False, False, None, is_fp, False)
        if base in ("vand", "veor", "vorr", "vbic", "vmvn", "vbsl", "vbit", "vbif", "vext", "vdup", "vmov", "vrev16", "vrev32", "vrev64"):
            if any(r.startswith("r") for r in dst):
                return Insn(mnem, base, ops, "neon", 1, 4, 0, "", tuple(src), (), tuple(dst), False, False, False, None, is_fp, False)
            if any(r.startswith("r") for r in src):
                return Insn(mnem, base, ops, "neon", 2 if is_q_dst else 1, 3, 0, "", tuple(src), (), tuple(dst), False, False, False, None, is_fp, False)
            return Insn(mnem, base, ops, "neon", 2 if is_q_dst else 1, 2, 0, "", tuple(src), (), tuple(dst), False, False, False, None, is_fp, False)
        return Insn(mnem, base, ops, "neon", 2 if is_q_dst else 1, 3, 0, "", tuple(src), (), tuple(dst), False, False, False, None, is_fp, False)
    if base in ("push", "pop") or base.startswith(("ldm", "stm")):
        is_ld = base == "pop" or base.startswith("ldm")
        bm = BRACE_RE.search(ops)
        rlist = expand_reg_list(bm.group(1)) if bm else ["r0"]
        iss = max(1, (len(rlist) + 1) // 2)
        if is_ld:
            return Insn(mnem, base, ops, "lsu", iss, 3, 0, "", ("r13",), (), tuple(rlist), False, False, False, None, is_fp, False)
        return Insn(mnem, base, ops, "lsu", iss, 1, 0, "", tuple(rlist + ["r13"]), (), (), False, False, False, None, is_fp, False)
    if base.startswith("ldr"):
        dst = regs_of(args[0]) if args else []
        if base == "ldrd" and len(args) >= 2:
            dst += regs_of(args[1])
            src_args = args[2:]
        else:
            src_args = args[1:]
        return Insn(mnem, base, ops, "lsu", 1, 3, 0, "", tuple(r for a in src_args for r in regs_of(a)), (), tuple(dst), False, False, False, None, is_fp, False)
    if base.startswith("str"):
        src = [r for a in args for r in regs_of(a)]
        return Insn(mnem, base, ops, "lsu", 1, 1, 0, "", tuple(src), (), (), "[sp" in ops or "[r13" in ops, False, False, None, is_fp, False)
    if base in ("smull", "umull", "smlal", "umlal", "smmul", "smmulr", "smmla", "smmlar"):
        if base in ("smull", "umull", "smlal", "umlal") and len(args) >= 4:
            dst, src = regs_of(args[0]) + regs_of(args[1]), regs_of(args[2]) + regs_of(args[3])
        else:
            dst = regs_of(args[0]) if args else []
            src = [r for a in args[1:] for r in regs_of(a)]
        return Insn(mnem, base, ops, "mul", 2, 4, 0, "", tuple(src), (), tuple(dst), False, False, False, None, is_fp, False)
    if base in ("mul", "mla", "mls", "smlabb", "smlad", "smulbb"):
        dst = regs_of(args[0]) if args else []
        return Insn(mnem, base, ops, "mul", 1, 3, 0, "", tuple(r for a in args[1:] for r in regs_of(a)), (), tuple(dst), False, False, False, None, is_fp, False)
    if base in ("cmp", "cmn", "tst", "teq"):
        return Insn(mnem, base, ops, "alu", 1, 1, 0, "", tuple(r for a in args for r in regs_of(a)), (), (), False, False, False, None, is_fp, False)
    dst = regs_of(args[0]) if args else []
    src = [r for a in args[1:] for r in regs_of(a)]
    if base in ("ssat", "usat", "qadd", "qsub", "sxtb", "uxtb", "sxth", "uxth", "sbfx", "ubfx", "bfi", "clz", "pkhbt") or len(args) >= 4:
        return Insn(mnem, base, ops, "alu_c", 1, 2, 0, "", tuple(src), (), tuple(dst), False, False, False, None, is_fp, False)
    return Insn(mnem, base, ops, "alu", 1, 1, 0, "", tuple(src), (), tuple(dst), False, False, False, None, is_fp, False)

def sim_tb(insns: list[Insn], is_loop: bool) -> tuple[float, float]:
    if not insns:
        return 0.0, 0.0
    iters = 3 if is_loop else 1
    ready: dict[str, int] = {}
    prod_kind: dict[str, tuple[str, int]] = {}
    cyc = slot_used = neon_free = lsu_free = stall_total = 0
    slot0_unit = ""
    last_sp_str_cyc = -100
    iter_end_cyc, iter_end_stall = [], []

    def can_dual(u0: str, u1: str) -> bool:
        return (
            (u0 == "alu" and u1 in ("alu", "br", "lsu", "pld"))
            or (u0 in ("lsu", "pld") and u1 in ("alu", "br"))
            or (u0 == "alu_c" and u1 == "br")
            or (u0 in ("neon", "neon_ls") and u1 in ("alu", "br"))
        )

    for _ in range(iters):
        for ins in insns:
            if (slot_used == 1 and not can_dual(slot0_unit, ins.unit)) or slot_used >= 2:
                cyc += 1
                slot_used = 0
            t_struct = cyc
            if ins.unit in ("neon", "neon_ls"):
                t_struct = max(t_struct, neon_free)
            if ins.unit in ("lsu", "pld", "neon_ls"):
                t_struct = max(t_struct, lsu_free)
            t_dep = t_struct
            for r in ins.reads:
                if r != "r15":
                    t_dep = max(t_dep, ready.get(r, 0))
            for r in ins.acc_reads:
                pk = prod_kind.get(r)
                if pk is not None and pk[0] == ins.acc_kind and ins.acc_kind:
                    t_dep = max(t_dep, pk[1])
                else:
                    t_dep = max(t_dep, ready.get(r, 0))
            if ins.is_vld and (t_dep - last_sp_str_cyc) < 5 and ("[sp" in ins.ops or "[0]}" in ins.ops):
                t_dep = last_sp_str_cyc + 5
            if t_dep > t_struct:
                stall_total += t_dep - t_struct
            if t_dep > cyc:
                cyc = t_dep
                slot_used = 0
            if ins.unit in ("neon", "neon_ls"):
                neon_free = cyc + ins.issue
            if ins.unit in ("lsu", "pld", "neon_ls"):
                lsu_free = cyc + ins.issue
            if ins.is_sp_str:
                last_sp_str_cyc = cyc
            for r in ins.writes:
                if r == "r15":
                    continue
                ready[r] = cyc + ins.lat
                if ins.acc_kind and ins.acc_fwd > 0:
                    prod_kind[r] = (ins.acc_kind, cyc + ins.acc_fwd)
                else:
                    prod_kind.pop(r, None)
            if ins.issue > 1 and ins.unit in ("mul", "lsu"):
                cyc += ins.issue
                slot_used = 0
            elif slot_used == 0:
                slot0_unit = ins.unit
                slot_used = 1
            else:
                cyc += 1
                slot_used = 0
        iter_end_cyc.append(max(cyc + (1 if slot_used else 0), neon_free, lsu_free))
        iter_end_stall.append(stall_total)

    if is_loop:
        return float(iter_end_cyc[2] - iter_end_cyc[1]), float(iter_end_stall[2] - iter_end_stall[1])
    return float(iter_end_cyc[0]), float(iter_end_stall[0])

# Pinned W3A (scored_cases.json) / W3A+ v3 (scored_cases_u.json) anchors:
# (trace_case, ref_id, macs, mispred_cyc, ref_dyn_insns, ref_comp_cyc_strict)
ANCHORS = [
    ("k1a_m1s1_s3",         "W3A:m1s1_s3__k1a_neon",             12582912, 24576.0, 3617162, 6360478.0),
    ("k1a_pw_2048",         "W3U:pw_2048__k1a_neon",              2097152,  1024.0,  581450, 1027550.0),
    ("k7a_m1s1_s3",         "W3A:m1s1_s3__k7a_blk50_neon",       12582912, 24576.0, 1933710, 3463843.0),
    ("k4b_m1s1_s3",         "W3A:m1s1_s3__k4b_vtbl_neon",        12582912, 24576.0, 4454155, 6279200.0),
    ("k4c_m1s1_s3",         "W3A:m1s1_s3__k4c_unpack_neon",      12582912, 24576.0, 4239115, 6254624.0),
    ("u3b_pw_2048_sp75",    "W3U:pw_2048__u3b_w4_sp75",           2097152,  1024.0,  177934,  256035.0),
    ("u0b_pw_768_e2e",      "W3U:pw_768__u0b_tl2_e2e",            9437184,  1536.0, 1984764, 3045629.0),
    ("k7c_rv09_s4_e2e",     "W3A:rv09_s4__k7c_tern_blk50_e2e",    3538944,  1152.0,  469808,  774252.0),
    ("u3c_pw_768_sp75_e2e", "W3U:pw_768__u3c_tl2_sp75_e2e",       9437184,  1536.0,  629444,  972821.0),
    ("u1e_pw_768_e2e",      "W3U:pw_768__u1e_w1a8_lut4_e2e",      9437184,  1536.0, 1401889, 1771549.0),
    ("k2a_32x48x64",        "W3U:dw3_32x48x64__k2a_neon",          884736,     0.0,  501718,  961895.0),
    ("k2a_s2_16x24x192",    "W3U:dw3s2_16x24x192__k2a_s2_neon",    663552,     0.0,  391116,  842486.0),
    ("k2b_16x24x64",        "W3U:dw5_16x24x64__k2b_neon",          614400,     0.0,  322118,  556727.0),
    ("u4d_32x48x64",        "W3U:dw3_32x48x64__u4d_dw3_w5_s16",    884736,     0.0,  261572,  451611.0),
    ("u4a_s1_32x48x64",     "W3U:dw3_32x48x64__u4a_shift_s1",      884736,     0.0,   36465,   32131.0),
    ("u4a_s2_16x24x192",    "W3U:dw3s2_16x24x192__u4a_shift_s2",   663552,     0.0,   29489,   25299.0),
    ("k3c_8x8x128",         "W3A:c3_rep_128__k3c_wino8_e2e",      9437184,  8192.0, 1369184, 2334082.0),
    ("u0a_256x33",          "W3U:cv1_long__u0a_neon",                8448,     0.0,    9324,   17380.0),
    ("u5a_256x64",          "W3U:moe_256x64__u5a_router_neon",      16384,     0.0,    6132,    9961.0),
    ("u5b_int_128x192",     "W3U:warp_128x192__u5b_warp_int",       24576,     0.0,   32112,   47914.0),
    ("u5c_128x184",         "W3U:ycc_128x184__u5c_ycc422_neon",     23552,     0.0,   24200,   50443.0),
]

merged: list[list[int]] = []
for addr, size, _ in elf_syms:
    end = addr + size
    if merged and addr <= merged[-1][1] + 64:
        merged[-1][1] = max(merged[-1][1], end)
    else:
        merged.append([addr, end])
dfilter = ",".join(f"0x{a:x}+0x{b - a:x}" for a, b in merged)

asm_pc_re = re.compile(r"^0x([0-9a-fA-F]+):(?:\s|$)")
objd_hex_re = re.compile(r"^OBJD-([TA]):\s*([0-9a-fA-F]+)\s*$")
tr_re = re.compile(r"^Trace\s+\d+:\s+0x[0-9a-fA-F]+\s+\[[0-9a-fA-F]+/([0-9a-fA-F]+)/")

def run_one_trace(case: str) -> tuple[str, dict[int, tuple[int, ...]], Counter[int]]:
    proc = subprocess.Popen(
        [
            qemu_arm, "-cpu", "cortex-a7",
            "-d", "in_asm,exec,nochain",
            "-dfilter", dfilter,
            str(arm_bin), "trace", case,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    assert proc.stderr is not None
    tbs: dict[int, tuple[int, ...]] = {}
    execs: Counter[int] = Counter()
    cur_pcs: list[int] = []
    cur_hex_len = 0
    cur_mode: str | None = None

    def flush() -> None:
        nonlocal cur_pcs, cur_hex_len, cur_mode
        if cur_pcs:
            pc0 = cur_pcs[0]
            if pc0 in pc_to_raw:
                if cur_mode is not None:
                    # Capstone-less QEMU prints "OBJD-T:" for Target (vs "OBJD-H:" for
                    # Host), not Thumb; all 22 leaf kernels are pure -marm (4 B/insn).
                    assert cur_mode in ("T", "A") and cur_hex_len > 0 and cur_hex_len % 8 == 0, (
                        case, hex(pc0), cur_mode, cur_hex_len
                    )
                    tbs[pc0] = tuple(pc0 + 4 * i for i in range(cur_hex_len // 8))
                else:
                    tbs[pc0] = tuple(cur_pcs)
        cur_pcs = []
        cur_hex_len = 0
        cur_mode = None

    for ln in proc.stderr:
        c0 = ln[0] if ln else ""
        if c0 == "T":
            if cur_pcs:
                flush()
            mt = tr_re.match(ln)
            if mt:
                execs[int(mt.group(1), 16)] += 1
        elif c0 == "0":
            mp = asm_pc_re.match(ln)
            if mp:
                cur_pcs.append(int(mp.group(1), 16))
        elif c0 == "O":
            mh = objd_hex_re.match(ln)
            if mh:
                cur_mode = mh.group(1)
                cur_hex_len += len(mh.group(2))
        elif c0 == "I" and ln.startswith("IN:"):
            flush()
        elif cur_pcs:
            flush()
    flush()
    rc = proc.wait()
    assert rc == 0, f"qemu-arm trace {case} exited {rc}"
    return case, tbs, execs

t0 = time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
    traced = {
        c: (tbs, execs)
        for c, tbs, execs in ex.map(run_one_trace, [a[0] for a in ANCHORS])
    }
trace_wall = time.monotonic() - t0

unparsed: set[str] = set()
tb_cache: dict[tuple[int, ...], tuple[float, float, int, int, int]] = {}
rows = []
failures = []
max_abs_pct = 0.0
total_dyn_insns = 0
total_dyn_fp = 0

for case, ref_id, macs, mispred, ref_insns, ref_cyc in ANCHORS:
    tbs, execs = traced[case]
    assert execs, f"no executed TBs captured for {case}"
    # Coalesce TBs split solely at a 4 KiB guest page boundary so cycle scoring
    # is invariant to `.text` link-address shifts across rustc versions.
    leaf_execs = {pc: cnt for pc, cnt in execs.items() if pc in pc_to_raw}
    leaf_tbs: dict[int, tuple[int, ...]] = {}
    br_targets: set[int] = set()
    for pc in leaf_execs:
        pcs = tbs.get(pc)
        assert pcs is not None, f"missing IN: TB for 0x{pc:x} in {case}"
        leaf_tbs[pc] = pcs
        last_raw = pc_to_raw.get(pcs[-1])
        assert last_raw is not None, f"TB PC 0x{pcs[-1]:x} outside leaf kernel disassembly in {case}"
        last_ins = classify_insn_strict(last_raw, unparsed)
        if last_ins.br_target is not None:
            br_targets.add(last_ins.br_target)
    for pc in sorted(leaf_execs):
        if pc not in leaf_execs:
            continue
        while True:
            pcs = leaf_tbs[pc]
            nxt = pcs[-1] + 4
            if (nxt & 0xFFF) != 0 or nxt not in leaf_execs or nxt in br_targets:
                break
            if leaf_execs[nxt] != leaf_execs[pc]:
                break
            last_ins = classify_insn_strict(pc_to_raw[pcs[-1]], unparsed)
            if last_ins.unit == "br" or "r15" in last_ins.writes:
                break
            leaf_tbs[pc] = pcs + leaf_tbs.pop(nxt)
            del leaf_execs[nxt]

    dyn_insns = dyn_pld = dyn_fp = dyn_tbs = 0
    comp = mispred
    stall = 0.0
    for pc, cnt in leaf_execs.items():
        pcs = leaf_tbs[pc]
        if pcs not in tb_cache:
            insns = []
            for p in pcs:
                raw = pc_to_raw.get(p)
                assert raw is not None, f"TB PC 0x{p:x} outside leaf kernel disassembly in {case}"
                insns.append(classify_insn_strict(raw, unparsed))
            last = insns[-1]
            is_loop = last.is_cond_br and last.br_target == pcs[0]
            cy, st = sim_tb(insns, is_loop)
            tb_cache[pcs] = (
                cy,
                st,
                len(insns),
                sum(1 for i in insns if i.is_pld),
                sum(1 for i in insns if i.is_fp),
            )
        cy, st, ni, np_, nf = tb_cache[pcs]
        dyn_tbs += cnt
        dyn_insns += cnt * ni
        dyn_pld += cnt * np_
        dyn_fp += cnt * nf
        comp += cnt * cy
        stall += cnt * st
    assert dyn_fp == 0, f"dynamic FP insn in {case}: {dyn_fp}"
    pct = (comp - ref_cyc) / ref_cyc * 100.0
    mpc = macs / comp
    max_abs_pct = max(max_abs_pct, abs(pct))
    total_dyn_insns += dyn_insns
    total_dyn_fp += dyn_fp
    ok = abs(pct) <= 3.0
    if not ok:
        failures.append(f"{case}: {comp:.1f} vs {ref_cyc:.1f} ({pct:+.2f}%)")
    print(
        f"  {case:21s} insns={dyn_insns:7d} (ref {ref_insns:7d}) "
        f"cyc={comp:9.0f} (ref {ref_cyc:9.0f}, {pct:+6.2f}%) "
        f"MAC/cyc={mpc:6.3f} pld={dyn_pld:6d} {'OK' if ok else 'FAIL'}"
    )
    rows.append({
        "case": case,
        "ref_id": ref_id,
        "macs": macs,
        "dyn_tbs": dyn_tbs,
        "dyn_insns": dyn_insns,
        "ref_dyn_insns": ref_insns,
        "dyn_pld": dyn_pld,
        "comp_cyc_strict": round(comp, 1),
        "stall_cyc_strict": round(stall, 1),
        "ref_comp_cyc_strict": ref_cyc,
        "delta_pct": round(pct, 4),
        "mac_per_cyc_l1_strict": round(mpc, 4),
    })

assert not unparsed, f"unparsed dynamic mnemonics: {sorted(unparsed)}"
assert not failures, f"a7_strict_64b cycle drift > 3.0%: {failures}"
print(
    f"CYCLES OK: {len(rows)}/{len(rows)} anchors within <= 3.0% "
    f"(max |delta|={max_abs_pct:.2f}%, total_dyn_insns={total_dyn_insns}, "
    f"dyn_fp={total_dyn_fp}, unparsed=0, wall={trace_wall:.2f}s)"
)

if json_out:
    Path(json_out).write_text(
        json.dumps(
            {
                "parity_sha256": hs["PARITY_SHA256"],
                "cases": int(hs["cases"]),
                "bytes": int(hs["bytes"]),
                "malformed_ok": int(hs["malformed_ok"]),
                "aapcs_calls": int(as_["aapcs_calls"]),
                "aapcs_mask": as_["aapcs_mask"],
                "leaf_kernels": len(EXPECTED_KERNELS),
                "text_bytes": len(gnu_text),
                "text_sha256": text_sha,
                "leaf_static_insns": total_leaf_insns,
                "rust_afnn_syms": len(rust_ranges),
                "rust_afnn_insns": rust_insns,
                "max_abs_cycle_delta_pct": round(max_abs_pct, 4),
                "total_dyn_insns": total_dyn_insns,
                "anchors": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
PY
