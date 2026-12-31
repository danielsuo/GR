#!/usr/bin/env bash
# Reproducible clean-room builder for the Ricoh GR IV v1.21-gr4.1 AF patch pack:
#   - CAVE_B (0x53000d50..0x53002000) + CAVE_A (0x53002200..0x53004000)
#   - PYRAMID_RO_EXT (0x54412000..0x54416000)
#   - HOOKS_RO_EXT (0x54410000..0x54412000)
#   - AF_CDAF_RO_EXT (0x54417000..0x5441A000)
#   - TRACKER_RO_EXT (0x5441A000..0x5443E000)
#   - AF_RO_EXT flat image (0x54410000..0x54440000, 196,608 B, tail CRC-32 @ +0x2FFFC)
#   - Optional (--with-af-camd): stripped Core 3 Linux ARMv7 NEON `af-camd`
#
# Usage: build.sh <out_dir> [--with-af-camd]
set -euo pipefail

export LC_ALL=C
export LANG=C
export TZ=UTC
export SOURCE_DATE_EPOCH=0

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <out_dir> [--with-af-camd]" >&2
  exit 2
fi

OUT_DIR="$(mkdir -p "$1" && cd "$1" && pwd)"
WITH_AF_CAMD=0
if [[ "${2:-}" == "--with-af-camd" ]]; then
  WITH_AF_CAMD=1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOOKS_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="$(cd "${HOOKS_DIR}/../.." && pwd)"

pick_tool() {
  local env_val="$1"; shift
  if [[ -n "${env_val}" ]]; then echo "${env_val}"; return 0; fi
  for cand in "$@"; do
    if command -v "${cand}" >/dev/null 2>&1; then
      command -v "${cand}"
      return 0
    fi
  done
  echo "missing required tool (tried: $*)" >&2
  return 1
}

CARGO_BIN="${CARGO:-cargo}"
RUSTC_BIN="${RUSTC:-rustc}"
CLANG="$(pick_tool "${GR_CLANG:-}" clang-19 clang-18 clang)"
LLVM_MC="$(pick_tool "${GR_LLVM_MC:-}" llvm-mc-19 llvm-mc-18 llvm-mc)"
LLVM_NM="$(pick_tool "${GR_LLVM_NM:-}" llvm-nm-19 llvm-nm-18 llvm-nm)"
LLVM_OBJCOPY="$(pick_tool "${GR_LLVM_OBJCOPY:-}" llvm-objcopy-19 llvm-objcopy-18 llvm-objcopy)"
LLVM_STRIP="$(pick_tool "${GR_LLVM_STRIP:-}" llvm-strip-19 llvm-strip-18 llvm-strip)"

SYSROOT="$("${RUSTC_BIN}" --print sysroot)"
RUST_LLD="$(find "${SYSROOT}/lib/rustlib" -name rust-lld -type f | head -n 1)"
if [[ -z "${RUST_LLD}" ]]; then
  echo "rust-lld not found under ${SYSROOT}" >&2
  exit 1
fi

WORK_DIR="${OUT_DIR}/_work"
mkdir -p "${WORK_DIR}"
TARGET_DIR="${GR4_CFW_AF_TARGET_DIR:-${WORK_DIR}/cargo_target}"
ARM_TARGET="armv7a-none-eabi"
REPO_ROOT_REAL="$(cd "${REPO_ROOT}" && pwd -P)"
CARGO_HOME_REAL="$(cd "${CARGO_HOME:-${HOME}/.cargo}" 2>/dev/null && pwd -P || printf '%s' "${CARGO_HOME:-${HOME}/.cargo}")"
HOME_REAL="$(cd "${HOME}" 2>/dev/null && pwd -P || printf '%s' "${HOME}")"
WORK_DIR_REAL="$(cd "${WORK_DIR}" && pwd -P)"

# Deterministic RUSTC_WRAPPER:
#   1. Injects --remap-path-prefix outside RUSTFLAGS so Cargo never hashes host
#      or repo-root paths into `-C metadata`.
#   2. Normalizes `-C metadata=<hash>` to a deterministic hash of
#      (crate_name, crate_types, target, remapped_src_path, sorted_cfgs),
#      eliminating root-path-dependent LLVM -Oz fat-LTO symbol/rodata drift (R5)
#      while leaving `-C extra-filename` intact for Cargo's `--extern` wiring.
DET_RUSTC="${WORK_DIR}/det_rustc.py"
cat > "${DET_RUSTC}" <<'PY'
#!/usr/bin/env python3
import hashlib, os, sys

rustc = sys.argv[1]
args = list(sys.argv[2:])

is_probe = any(a in ("-vV", "--version", "--print") or a.startswith("--print=") for a in args)
if is_probe:
    os.execv(rustc, [rustc] + args)

raw_remaps = [p for p in os.environ.get("GR_DET_REMAPS", "").split("\n") if "=" in p]
remaps = []
for pair in raw_remaps:
    src, dst = pair.split("=", 1)
    if src:
        remaps.append((src, dst))

def remap_path(p: str) -> str:
    # Match rustc's reverse-order (last match wins) --remap-path-prefix rule.
    for src, dst in reversed(remaps):
        if p == src or p.startswith(src + "/"):
            return dst + p[len(src):]
    return p

crate_name = ""
target = ""
crate_types = []
cfgs = []
src_rs = ""
i = 0
while i < len(args):
    a = args[i]
    if a == "--crate-name" and i + 1 < len(args):
        crate_name = args[i + 1]
        i += 2
        continue
    if a == "--target" and i + 1 < len(args):
        target = args[i + 1]
        i += 2
        continue
    if a == "--crate-type" and i + 1 < len(args):
        crate_types.append(args[i + 1])
        i += 2
        continue
    if a == "--cfg" and i + 1 < len(args):
        cfgs.append(args[i + 1])
        i += 2
        continue
    if not a.startswith("-") and a.endswith(".rs"):
        src_rs = remap_path(os.path.realpath(a) if os.path.exists(a) else a)
    i += 1

det_key = "\0".join([
    crate_name,
    ",".join(sorted(crate_types)),
    target,
    src_rs,
    "\x1f".join(sorted(cfgs)),
]).encode("utf-8")
det_meta = hashlib.sha256(det_key).hexdigest()[:16]

out_args = []
i = 0
while i < len(args):
    a = args[i]
    if a == "-C" and i + 1 < len(args) and args[i + 1].startswith("metadata="):
        out_args.extend(["-C", f"metadata={det_meta}"])
        i += 2
        continue
    if a.startswith("-Cmetadata="):
        out_args.append(f"-Cmetadata={det_meta}")
        i += 1
        continue
    out_args.append(a)
    i += 1

for src, dst in remaps:
    out_args.append(f"--remap-path-prefix={src}={dst}")

os.execv(rustc, [rustc] + out_args)
PY
chmod +x "${DET_RUSTC}"

GR_DET_REMAPS="$(printf '%s\n' \
  "${HOME_REAL}=/build" \
  "${HOME}=/build" \
  "${CARGO_HOME_REAL}=/cargo" \
  "${WORK_DIR_REAL}=/work" \
  "${WORK_DIR}=/work" \
  "${REPO_ROOT_REAL}=/src" \
  "${REPO_ROOT}=/src")"
export GR_DET_REMAPS

# Keep RUSTFLAGS 100% free of host/repo/work paths.
ARM_RUSTFLAGS="-C opt-level=z -C panic=abort -C force-unwind-tables=no -C codegen-units=1 -C debuginfo=0 -C strip=none -C target-cpu=cortex-a7 -C target-feature=+thumb-mode,-neon,-vfp2,-vfp3,-vfp4 -C relocation-model=static"

export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}"

# 1. Compile gr-af-core (embedded-abi, no_std, soft-float armv7a-none-eabi).
CORE_OBJ="${WORK_DIR}/gr_af_core.o"
env -u CARGO_ENCODED_RUSTFLAGS \
  CARGO_TARGET_DIR="${TARGET_DIR}" \
  RUSTC_WRAPPER="${DET_RUSTC}" \
  RUSTFLAGS="${ARM_RUSTFLAGS}" \
  "${CARGO_BIN}" rustc --release --offline -p gr-af-core --lib \
    --no-default-features --features embedded-abi \
    --target "${ARM_TARGET}" --quiet \
    --manifest-path "${REPO_ROOT}/Cargo.toml" \
    -- --emit="obj=${CORE_OBJ}"

# Minimal freestanding scalar memset/memcpy for standalone CAVE_A/B & PYRAMID.
cat > "${WORK_DIR}/rt_mem.s" <<'ASM'
  .syntax unified
  .thumb
  .section .text.memset,"ax",%progbits
  .global memset
  .type memset,%function
  .thumb_func
memset:
  mov r3, r0
1:
  cbz r2, 2f
  strb r1, [r3], #1
  subs r2, r2, #1
  b 1b
2:
  bx lr
  .size memset, .-memset

  .section .text.memcpy,"ax",%progbits
  .global memcpy
  .type memcpy,%function
  .thumb_func
memcpy:
  mov r3, r0
1:
  cbz r2, 2f
  ldrb r12, [r1], #1
  strb r12, [r3], #1
  subs r2, r2, #1
  b 1b
2:
  bx lr
  .size memcpy, .-memcpy

  .section .text.aeabi_mem,"ax",%progbits
  .global __aeabi_memcpy
  .global __aeabi_memcpy4
  .global __aeabi_memcpy8
  .type __aeabi_memcpy,%function
  .type __aeabi_memcpy4,%function
  .type __aeabi_memcpy8,%function
  .thumb_func
__aeabi_memcpy:
__aeabi_memcpy4:
__aeabi_memcpy8:
  b memcpy
  .global __aeabi_memclr
  .global __aeabi_memclr4
  .global __aeabi_memclr8
  .type __aeabi_memclr,%function
  .type __aeabi_memclr4,%function
  .type __aeabi_memclr8,%function
  .thumb_func
__aeabi_memclr:
__aeabi_memclr4:
__aeabi_memclr8:
  mov r2, r1
  movs r1, #0
  b memset
  .global __aeabi_memset
  .global __aeabi_memset4
  .global __aeabi_memset8
  .type __aeabi_memset,%function
  .type __aeabi_memset4,%function
  .type __aeabi_memset8,%function
  .thumb_func
__aeabi_memset:
__aeabi_memset4:
__aeabi_memset8:
  mov r3, r1
  mov r1, r2
  mov r2, r3
  b memset

  .section .text.aeabi_uread4,"ax",%progbits
  .global __aeabi_uread4
  .type __aeabi_uread4,%function
  .thumb_func
__aeabi_uread4:
  push {r0, lr}
  mov r1, r0
  mov r0, sp
  movs r2, #4
  bl memcpy
  pop {r0, pc}
  .size __aeabi_uread4, .-__aeabi_uread4

  .section .text.aeabi_uwrite4,"ax",%progbits
  .global __aeabi_uwrite4
  .type __aeabi_uwrite4,%function
  .thumb_func
__aeabi_uwrite4:
  push {r0, lr}
  mov r0, r1
  mov r1, sp
  movs r2, #4
  bl memcpy
  pop {r0, pc}
  .size __aeabi_uwrite4, .-__aeabi_uwrite4

  .section .text.aeabi_uread8,"ax",%progbits
  .global __aeabi_uread8
  .type __aeabi_uread8,%function
  .thumb_func
__aeabi_uread8:
  push {r0, r1, r2, lr}
  mov r1, r0
  mov r0, sp
  movs r2, #8
  bl memcpy
  pop {r0, r1, r2, pc}
  .size __aeabi_uread8, .-__aeabi_uread8

  .section .text.aeabi_uwrite8,"ax",%progbits
  .global __aeabi_uwrite8
  .type __aeabi_uwrite8,%function
  .thumb_func
__aeabi_uwrite8:
  push {r0, r1, r2, lr}
  mov r0, r2
  mov r1, sp
  movs r2, #8
  bl memcpy
  pop {r0, r1, r2, pc}
  .size __aeabi_uwrite8, .-__aeabi_uwrite8
ASM
(cd "${WORK_DIR}" && "${LLVM_MC}" --triple=thumbv7a-none-eabi --mcpu=cortex-a7 --filetype=obj \
  rt_mem.s -o rt_mem.o)

# 2. Link CAVE_B + CAVE_A (gr4_cfw_af_frontier.elf).
FRONTIER_ELF="${OUT_DIR}/gr4_cfw_af_frontier.elf"
"${RUST_LLD}" -flavor gnu --build-id=none --gc-sections --icf=all --orphan-handling=error \
  --unresolved-symbols=report-all \
  -T "${SCRIPT_DIR}/gr4_cfw_af_frontier.ld" \
  "${CORE_OBJ}" "${WORK_DIR}/rt_mem.o" -o "${FRONTIER_ELF}"

# 3. Link standalone PYRAMID_RO_EXT (0x54412000..0x54416000).
PYRAMID_ELF="${OUT_DIR}/gr4_cfw_af_pyramid.elf"
"${RUST_LLD}" -flavor gnu --build-id=none --gc-sections --icf=all --orphan-handling=error \
  --unresolved-symbols=report-all \
  -T "${SCRIPT_DIR}/gr4_cfw_af_pyramid.ld" \
  "${CORE_OBJ}" "${WORK_DIR}/rt_mem.o" -o "${PYRAMID_ELF}"

# 4. Isolate only af_cdaf_q16_* globals from gr_af_core.o (which is LLVM IR
#    bitcode under release thin-LTO) so af_frontier_* resolve to CAVE_A/B &
#    PYRAMID_RO_EXT without duplicate definitions.
CDAF_RAW_OBJ="${WORK_DIR}/gr_af_cdaf_raw.o"
CDAF_OBJ="${WORK_DIR}/gr_af_cdaf.o"
"${RUST_LLD}" -flavor gnu -r --gc-sections \
  -u af_frontier_seqlock \
  -u af_cdaf_q16_reset \
  -u af_cdaf_q16_observe \
  -u af_cdaf_q16_should_retrigger \
  -u af_cdaf_q16_deadband \
  -u af_cdaf_q16_thermal_check \
  "${CORE_OBJ}" -o "${CDAF_RAW_OBJ}"
"${LLVM_OBJCOPY}" \
  --keep-global-symbol=af_frontier_seqlock \
  --keep-global-symbol=af_cdaf_q16_reset \
  --keep-global-symbol=af_cdaf_q16_observe \
  --keep-global-symbol=af_cdaf_q16_should_retrigger \
  --keep-global-symbol=af_cdaf_q16_deadband \
  --keep-global-symbol=af_cdaf_q16_thermal_check \
  "${CDAF_RAW_OBJ}" "${CDAF_OBJ}"

# Emit typed Thumb-2 symbol bridge for CAVE_A/B + PYRAMID_RO_EXT exports.
python3 - "${LLVM_NM}" "${FRONTIER_ELF}" "${PYRAMID_ELF}" "${WORK_DIR}/ext_syms.s" <<'PY'
import subprocess, sys
nm, f_elf, p_elf, out_s = sys.argv[1:]
def syms(path):
    d = {}
    for line in subprocess.check_output([nm, "--defined-only", path], text=True).splitlines():
        parts = line.split()
        if len(parts) >= 3:
            d[parts[2]] = int(parts[0], 16)
    return d
fs = syms(f_elf)
ps = syms(p_elf)
lines = [".syntax unified", ".thumb"]
for name in ("af_frontier_init", "af_frontier_pre_trigger", "af_frontier_on_trigger",
             "af_frontier_step", "af_frontier_state_bytes"):
    va = fs[name] | 1
    lines += [f".global {name}", f".type {name}, %function", f".set {name}, {va:#010x}"]
va = ps["af_frontier_raw_pyramid"] | 1
lines += [".global af_frontier_raw_pyramid", ".type af_frontier_raw_pyramid, %function",
          f".set af_frontier_raw_pyramid, {va:#010x}"]
open(out_s, "w").write("\n".join(lines) + "\n")
PY
(cd "${WORK_DIR}" && "${LLVM_MC}" --triple=thumbv7a-none-eabi --mcpu=cortex-a7 --filetype=obj \
  ext_syms.s -o ext_syms.o)

# 5. Build gr-af-vision (no_std, zero neon, zero alloc) + tracker_shim staticlib
#    via a scratch standalone Cargo manifest (inherits repo Cargo.lock, fat LTO).
TRK_PKG="${WORK_DIR}/tracker_pkg"
mkdir -p "${TRK_PKG}"
cat > "${TRK_PKG}/Cargo.toml" <<TOML
[package]
name = "gr4-tracker-shim"
version = "0.1.0"
edition = "2021"
publish = false

[workspace]

[lib]
name = "gr4_tracker_shim"
path = "${SCRIPT_DIR}/tracker_shim.rs"
crate-type = ["staticlib"]

[dependencies]
gr-af-vision = { path = "${REPO_ROOT}/af/vision", default-features = false }

[profile.release]
opt-level = "z"
lto = "fat"
codegen-units = 1
panic = "abort"
debug = 0
strip = "none"
TOML
cp "${REPO_ROOT}/Cargo.lock" "${TRK_PKG}/Cargo.lock"
env -u CARGO_ENCODED_RUSTFLAGS \
  CARGO_TARGET_DIR="${TARGET_DIR}/tracker" \
  RUSTC_WRAPPER="${DET_RUSTC}" \
  RUSTFLAGS="${ARM_RUSTFLAGS}" \
  "${CARGO_BIN}" build --release --offline \
    --target "${ARM_TARGET}" --quiet \
    --manifest-path "${TRK_PKG}/Cargo.toml"
TRACKER_LIB="${TARGET_DIR}/tracker/${ARM_TARGET}/release/libgr4_tracker_shim.a"

# 6. Compile ARM32 stock-symbol TU, trampolines/pivots/mem + Thumb-2 C++17.
ASM_FLAGS=(
  --target=armv7a-none-eabi -mcpu=cortex-a7 -mfloat-abi=soft -mfpu=none
  -fno-ident
  "-ffile-prefix-map=${REPO_ROOT_REAL}=/src"
  "-ffile-prefix-map=${REPO_ROOT}=/src"
  "-fdebug-prefix-map=${REPO_ROOT_REAL}=/src"
  "-fdebug-prefix-map=${REPO_ROOT}=/src"
)
"${CLANG}" "${ASM_FLAGS[@]}" \
  -c "${SCRIPT_DIR}/gr4_cfw_af_syms.S" -o "${WORK_DIR}/gr4_cfw_af_syms.o"
"${CLANG}" "${ASM_FLAGS[@]}" \
  -c "${SCRIPT_DIR}/gr4_cfw_af_tramp.S" -o "${WORK_DIR}/gr4_cfw_af_tramp.o"

CXX_FLAGS=(
  --target=armv7a-none-eabi -mcpu=cortex-a7 -mthumb
  -mfloat-abi=soft -mfpu=none
  -std=c++17 -Oz -ffreestanding -fno-builtin -fno-ident
  -fno-exceptions -fno-rtti -fno-unwind-tables -fno-asynchronous-unwind-tables
  -fno-stack-protector -fno-pic -fno-pie
  -ffunction-sections -fdata-sections
  "-ffile-prefix-map=${REPO_ROOT_REAL}=/src"
  "-ffile-prefix-map=${REPO_ROOT}=/src"
  "-fdebug-prefix-map=${REPO_ROOT_REAL}=/src"
  "-fdebug-prefix-map=${REPO_ROOT}=/src"
  -Wall -Wextra -Werror -nostdinc++ -nostdlib
)
"${CLANG}" "${CXX_FLAGS[@]}" -c "${HOOKS_DIR}/cpp/gr4_v121_hooks.cpp" \
  -o "${WORK_DIR}/gr4_v121_hooks.o"
"${CLANG}" "${CXX_FLAGS[@]}" -c "${SCRIPT_DIR}/gr4_cfw_af_mlp.cpp" \
  -o "${WORK_DIR}/gr4_cfw_af_mlp.o"
"${CLANG}" "${CXX_FLAGS[@]}" -c "${SCRIPT_DIR}/gr4_cfw_af_handlers.cpp" \
  -o "${WORK_DIR}/gr4_cfw_af_handlers.o"

# 7. Link unified HOOKS_RO_EXT + AF_CDAF_RO_EXT + TRACKER_RO_EXT ELF.
EXT_ELF="${OUT_DIR}/gr4_cfw_af_ext.elf"
"${RUST_LLD}" -flavor gnu --build-id=none --gc-sections --icf=all --orphan-handling=error \
  --unresolved-symbols=report-all \
  -T "${SCRIPT_DIR}/gr4_cfw_af.ld" \
  "${WORK_DIR}/gr4_cfw_af_syms.o" \
  "${WORK_DIR}/gr4_cfw_af_tramp.o" \
  "${WORK_DIR}/gr4_v121_hooks.o" \
  "${WORK_DIR}/gr4_cfw_af_mlp.o" \
  "${WORK_DIR}/gr4_cfw_af_handlers.o" \
  "${CDAF_OBJ}" \
  "${WORK_DIR}/ext_syms.o" \
  "${TRACKER_LIB}" \
  -o "${EXT_ELF}"

# 8. Extract flat section binaries + assemble 196,608 B AF_RO_EXT with tail CRC-32.
"${LLVM_OBJCOPY}" -O binary --only-section=.cave_b "${FRONTIER_ELF}" "${OUT_DIR}/cave_b.bin"
"${LLVM_OBJCOPY}" -O binary --only-section=.cave_a --only-section=.cave_a_rodata \
  "${FRONTIER_ELF}" "${OUT_DIR}/cave_a.bin"
"${LLVM_OBJCOPY}" -O binary --only-section=.pyr_ro --only-section=.pyr_rodata \
  "${PYRAMID_ELF}" "${OUT_DIR}/pyramid_ro.bin"
"${LLVM_OBJCOPY}" -O binary --only-section=.hooks_ro --only-section=.hooks_rodata \
  "${EXT_ELF}" "${OUT_DIR}/hooks_ro.bin"
"${LLVM_OBJCOPY}" -O binary --only-section=.af_cdaf_ro --only-section=.af_cdaf_rodata \
  "${EXT_ELF}" "${OUT_DIR}/af_cdaf_ro.bin"
"${LLVM_OBJCOPY}" -O binary --only-section=.tracker_ro --only-section=.tracker_rodata \
  "${EXT_ELF}" "${OUT_DIR}/tracker_ro.bin"

python3 - "${OUT_DIR}" <<'PY'
import hashlib, json, pathlib, struct, sys, zlib
out = pathlib.Path(sys.argv[1])
BASE = 0x54410000
TOTAL = 0x30000  # 0x54410000..0x54440000 (196,608 B)
buf = bytearray(TOTAL)
parts = [
    ("hooks_ro",   0x54410000, 0x02000),
    ("pyramid_ro", 0x54412000, 0x04000),
    ("af_cdaf_ro", 0x54417000, 0x03000),
    ("tracker_ro", 0x5441a000, 0x24000),
]
meta = {}
for name, va, cap in [("cave_b", 0x53000d50, 0x12b0), ("cave_a", 0x53002200, 0x1e00)] + parts:
    b = (out / f"{name}.bin").read_bytes()
    assert 0 < len(b) <= cap, f"{name}: {len(b)} > {cap}"
    meta[name] = {
        "va": f"{va:#010x}",
        "bytes": len(b),
        "cap": cap,
        "spare": cap - len(b),
        "sha256": hashlib.sha256(b).hexdigest(),
    }
    if va >= BASE:
        off = va - BASE
        buf[off:off + len(b)] = b

# Stamp AF_RO_GUARD tail magic ("G4AF" = 0x46413447) + IEEE CRC-32 over [0..0x2FFFC).
struct.pack_into("<I", buf, TOTAL - 8, 0x46413447)
crc = zlib.crc32(buf[:TOTAL - 4]) & 0xFFFFFFFF
struct.pack_into("<I", buf, TOTAL - 4, crc)
(out / "af_ro_ext.bin").write_bytes(buf)
meta["af_ro_ext"] = {
    "va": f"{BASE:#010x}",
    "bytes": TOTAL,
    "tail_crc32": f"{crc:#010x}",
    "sha256": hashlib.sha256(buf).hexdigest(),
}
(out / "build_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
print(json.dumps(meta, indent=2))
PY

# 9. Optional Core 3 Linux static ARMv7 NEON af-camd build.
if [[ "${WITH_AF_CAMD}" -eq 1 ]]; then
  (
    cd "${REPO_ROOT}"
    env -u CARGO_ENCODED_RUSTFLAGS \
      RUSTC_WRAPPER="${DET_RUSTC}" \
      RUSTFLAGS="-C target-cpu=cortex-a7 -C target-feature=+crt-static -C link-self-contained=yes -C link-arg=--build-id=none" \
      CARGO_TARGET_DIR="${TARGET_DIR}" \
      "${CARGO_BIN}" build --release --offline -p gr-fw-hil-ricoh-gr4 --bin af-camd \
        --target armv7-unknown-linux-musleabihf --quiet
  )
  cp "${TARGET_DIR}/armv7-unknown-linux-musleabihf/release/af-camd" "${OUT_DIR}/af-camd.unstripped"
  "${LLVM_STRIP}" --strip-all -R .comment -o "${OUT_DIR}/af-camd" "${OUT_DIR}/af-camd.unstripped"
  cp "${REPO_ROOT}/af/vision/weights/person_head_nano_v1.q7" "${OUT_DIR}/person_head_nano_v1.q7"
  cp "${SCRIPT_DIR}/af_camd_rc_local.sh" "${OUT_DIR}/af_camd_rc_local.sh"
  chmod +x "${OUT_DIR}/af-camd" "${OUT_DIR}/af_camd_rc_local.sh"
  ls -lh "${OUT_DIR}/af-camd" "${OUT_DIR}/person_head_nano_v1.q7"
fi
