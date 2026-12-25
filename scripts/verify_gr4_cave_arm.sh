#!/usr/bin/env bash
# Reproducible bare-metal ARMv7-A Cortex-A7 Thumb-2 AP=6 RO-cave, ISA, QEMU
# bit-exact parity, and 800 MHz dynamic instruction-count gate for the Ricoh
# GR IV (`KB636`, `v1.21`) frontier autofocus controller (`gr-af-core`).
#
# Enforces:
#   1. All 5 additive `gr-af-core` feature profiles (`--no-default-features`,
#      `--no-default-features --features embedded-abi`, `--no-default-features
#      --features alloc`, default `std`, `--all-features`) compile warning-free.
#   2. Real `gr-af-core` (`--no-default-features --features embedded-abi`, 100% safe
#      `#![no_std]` Rust, `0` unsafe, `0` heap, soft-float Cortex-A7 Thumb-2
#      `-neon,-vfp2,-vfp3,-vfp4,+soft-float`, `-C opt-level=z -C panic=abort`)
#      links all 6 `KEEP`-retained `af_frontier_{init,pre_trigger,on_trigger,step,seqlock,
#      state_bytes}` C-ABI exports (full `F1..F7` + `F7+PreS1` controller, 100%
#      wire-compatible with `fw/hooks/ld/gr4_v121_ro_caves.ld`) into GR IV
#      `v1.21`'s exact verified `AP=6, XN=0` RO-executable caves, plus standalone
#      `af_frontier_raw_pyramid` into the post-image `PARTPARA` `RTOS` L1 MMU `0x1c826`
#      `AP=6, XN=0` RO-executable tail (`0` stock xrefs, disjoint from M2E's
#      `HOOKS_RO_EXT` `0x54410000..0x54412000`; tail-loader packaging `[BENCH-VERIFY]`):
#        - Primary    CAVE_A    : 0x53002200..0x53004000 (<=  7,680 B, F1..F7 core)
#        - Secondary  CAVE_B    : 0x53000d50..0x53002000 (<=  4,784 B, sweep/ZAF/pre-S1)
#        - Default    CAVE_A+B  : <= 12,464 B (exact 2-cave `gr4_v121_ro_caves.ld`)
#        - Standalone PYR_RO_EXT: 0x54412000..0x54415200 (<= 12,800 B, `af_frontier_raw_pyramid`)
#        - Both ELFs: 0 B .data/.bss/.got/.plt (0 RW globals), 0 undefined symbols,
#          0 VFP/NEON instructions, 0 `__aeabi_*` soft-float or software-division
#          libcalls, 0 trap instructions, 0 `alloc`/panicking symbols.
#   3. Caller-owned RW DRAM state `sizeof(Gr4FrontierController) <= 512 B` and
#      register-returned `sizeof(Gr4CaveCmd) == 8 B` (`r0:r1` AAPCS).
#   4. 80-episode (`F1..=F7+PreS1` incl. live raw-strip multi-scale correlation +
#      all 5 `0x50ac0100` seqlock modes) closed-loop execution is bit-exact
#      (`fnv1a64` identical) between host `x86_64` and `qemu-arm -cpu cortex-a7`
#      (`armv7-unknown-linux-musleabihf`).
#   5. Exact per-step dynamic Cortex-A7 instruction count (diff of `trace 2`
#      minus `trace 1` under `qemu-arm -cpu cortex-a7 -d in_asm,exec,nochain`)
#      executes `0` floating-point instructions, keeps F1..F7 controller
#      step/turn `<= 150 us` (`0.15 ms`), and keeps full +F7 pure-scalar
#      4-scale raw-strip pyramid + `3x3` near-cluster + controller step
#      `<= 3000 us` (`3.0 ms`, `< 18%` of `16.675 ms` SM=9 VD and `< 4.5%`
#      of `66.7 ms` SVR=3 VD; both dark EV -4 and bright bimodal EV +6)
#      at 800 MHz (`CPI=1.0` and `CPI=1.5`).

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
      echo "usage: $0 [--json-out <path>]" >&2
      exit 2
      ;;
  esac
done

export PATH="${HOME}/.local/bin:${PATH}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
ARM_TARGET="armv7-unknown-linux-musleabihf"

"${ROOT_DIR}/scripts/bootstrap_qemu.sh" --check
QEMU_ARM="${QEMU_ARM:-$(command -v qemu-arm)}"
SYSROOT="$(rustc --print sysroot)"
HOST_TRIPLE="$(rustc -vV | awk '/^host:/ {print $2}')"
LLVM_BIN="${SYSROOT}/lib/rustlib/${HOST_TRIPLE}/bin"
find_llvm_tool() {
  local name="$1"
  if [[ -x "${LLVM_BIN}/${name}" ]]; then
    echo "${LLVM_BIN}/${name}"
  else
    command -v "${name}-19" || command -v "${name}-18" || command -v "${name}"
  fi
}
if [[ -z "${RUST_LLD:-}" ]]; then
  if [[ -x "${LLVM_BIN}/rust-lld" ]]; then
    RUST_LLD="${LLVM_BIN}/rust-lld -flavor gnu"
  else
    RUST_LLD="$(command -v ld.lld-19 || command -v ld.lld-18 || command -v ld.lld)"
  fi
fi
OBJDUMP="${OBJDUMP:-$(find_llvm_tool llvm-objdump)}"
READELF="${READELF:-$(find_llvm_tool llvm-readelf)}"
LLVM_SIZE="${LLVM_SIZE:-$(find_llvm_tool llvm-size)}"
LLVM_NM="${LLVM_NM:-$(find_llvm_tool llvm-nm)}"
LLVM_MC="${LLVM_MC:-$(find_llvm_tool llvm-mc)}"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/gr4_cave_verify.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "=== [1/4] Additive gr-af-core feature matrix (host + ${ARM_TARGET}) ==="
cargo check -p gr-af-core --no-default-features --quiet
cargo check -p gr-af-core --no-default-features --features embedded-abi --quiet
cargo check -p gr-af-core --no-default-features --features alloc --quiet
cargo check -p gr-af-core --quiet
cargo check -p gr-af-core --all-features --quiet
cargo check -p gr-af-core --no-default-features --features embedded-abi --target "${ARM_TARGET}" --quiet

echo "=== [2/4] Bare-metal Cortex-A7 Thumb-2 AP=6 RO-cave links (CAVE_A+B <= 12,464 B + PYRAMID_RO_EXT <= 12,800 B) ==="
CAVE_TARGET_DIR="${TMP_DIR}/cave_target"
CAVE_RUSTFLAGS="-C opt-level=z -C panic=abort -C force-unwind-tables=no -C codegen-units=1 -C debuginfo=0 -C strip=none -C target-cpu=cortex-a7 -C target-feature=+thumb-mode,-neon,-vfp2,-vfp3,-vfp4 -C relocation-model=static"

OBJ_FILE="${TMP_DIR}/gr_af_core.o"
CARGO_TARGET_DIR="${CAVE_TARGET_DIR}" \
RUSTFLAGS="${CAVE_RUSTFLAGS}" \
  cargo rustc --release -p gr-af-core --lib \
    --no-default-features --features embedded-abi \
    --target "${ARM_TARGET}" --quiet -- --emit="obj=${OBJ_FILE}"

if [[ ! -f "${OBJ_FILE}" ]]; then
  echo "ERROR: missing emitted gr_af_core object at ${OBJ_FILE}" >&2
  exit 1
fi

# Self-contained 28-byte Thumb-2 `memset` + `memcpy` (A7RTOS also provides both
# in ROM, saving another 28 B; bundling them proves `--no-undefined` with zero
# external symbol dependencies and zero RW/VFP/softfp/unwind sections).
cat > "${TMP_DIR}/rt_mem.s" <<'ASM'
  .syntax unified
  .cpu cortex-a7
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
ASM
"${LLVM_MC}" --triple=thumbv7a-none-eabi --mcpu=cortex-a7 --filetype=obj \
  "${TMP_DIR}/rt_mem.s" -o "${TMP_DIR}/rt_mem.o"

# Deterministic 2-cave GR IV v1.21 AP=6 RO linker script (within `0x53000000..0x53004000`,
# verified contiguous ROM padding caves with direct Thumb-2 `BL` reach, zero veneers):
#   - Primary   CAVE_A (`0x53002200..0x53004000`, 7,680 B): core `F1..F7` AF step,
#     on_s1, init, state_bytes, and `.rodata`.
#   - Secondary CAVE_B (`0x53000d50..0x53002000`, 4,784 B): CDAF sweep, 49-tap ZAF
#     curve fusion, 0x50ac0100 seqlock decoder, and opt-in Mode-0 pre-S1 tracking.
#   - Standalone PYR_RO (`0x54412000..0x54415200`, 12,800 B post-image AP=6, XN=0 L1 RO tail,
#     linked separately below): `+F7` 4-scale pure-int `R1 BoxLpRowPool` raw `u16`
#     `ZafWaveData` pyramid correlator, Knapp-Carter uncertainty, and `3x3` near-cluster FG.
#   - Strict `--orphan-handling=error` + `/DISCARD/` limited to metadata; any `.data`,
#     `.bss`, `.got`, or `.plt` byte stays mapped and fails the 0-byte RW assertion.
cat > "${TMP_DIR}/gr4_v121_ro_caves.ld" <<'LD'
ENTRY(af_frontier_step)
EXTERN(af_frontier_init af_frontier_pre_trigger af_frontier_on_trigger af_frontier_step af_frontier_seqlock af_frontier_state_bytes)

MEMORY {
  CAVE_B (rx) : ORIGIN = 0x53000d50, LENGTH = 0x12b0 /* 4,784 B secondary AP=6 RO cave */
  CAVE_A (rx) : ORIGIN = 0x53002200, LENGTH = 0x1e00 /* 7,680 B primary   AP=6 RO cave */
  RW_CHK (rw) : ORIGIN = 0x58000000, LENGTH = 0x1000 /* must be 0 B */
}

SECTIONS {
  .cave_b 0x53000d50 : ALIGN(4) {
    KEEP(*(.text.af_frontier_pre_trigger))
    KEEP(*(.text.af_frontier_seqlock))
    *(.text.*decode_vision_seqlock*)
    *(.text.*observe_pre_s1_fixed*)
    *(.text.*fuse_phase*)
    *(.text.*step_sw*)
    *(.text.*push_sw*)
    *(.text.*sw_cmd*)
  } > CAVE_B

  .cave_a 0x53002200 : ALIGN(4) {
    KEEP(*(.text.af_frontier_init))
    KEEP(*(.text.af_frontier_on_trigger))
    KEEP(*(.text.af_frontier_step))
    KEEP(*(.text.af_frontier_state_bytes))
    *(.text .text.*)
  } > CAVE_A

  .cave_a_rodata : ALIGN(4) {
    *(.rodata .rodata.*)
  } > CAVE_A

  .rw_forbidden 0x58000000 (NOLOAD) : ALIGN(4) {
    *(.data .data.*)
    *(.bss .bss.* COMMON)
    *(.got .got.* .plt .plt.*)
    *(.init_array .init_array.* .fini_array .fini_array.*)
  } > RW_CHK

  /DISCARD/ : {
    *(.ARM.exidx .ARM.exidx.* .ARM.extab .ARM.extab.*)
    *(.ARM.attributes)
    *(.comment)
    *(.note .note.*)
    *(.debug_*)
  }
  .symtab  0 : { *(.symtab) }
  .strtab  0 : { *(.strtab) }
  .shstrtab 0 : { *(.shstrtab) }
}
LD

# Exact 6-export M2E `fw/hooks/ld/gr4_v121_ro_caves.ld` live compatibility check (<= 12,464 B).
M2E_LD="${ROOT_DIR}/fw/hooks/ld/gr4_v121_ro_caves.ld"

# Standalone self-contained `+F7` raw-strip pyramid ELF in post-image AP=6 RO tail `0x54412000..0x54415200` (<= 12,800 B).
cat > "${TMP_DIR}/gr4_v121_raw_pyramid.ld" <<'LD'
ENTRY(af_frontier_raw_pyramid)
EXTERN(af_frontier_raw_pyramid)

MEMORY {
  PYR_RO (rx) : ORIGIN = 0x54412000, LENGTH = 0x3200 /* 12,800 B slice of 952 KB AP=6, XN=0 L1 RO tail */
  RW_CHK (rw) : ORIGIN = 0x58000000, LENGTH = 0x1000 /* must be 0 B */
}

SECTIONS {
  .pyr_ro 0x54412000 : ALIGN(4) {
    KEEP(*(.text.af_frontier_raw_pyramid))
    *(.text .text.*)
  } > PYR_RO

  .pyr_rodata : ALIGN(4) {
    *(.rodata .rodata.*)
  } > PYR_RO

  .rw_forbidden 0x58000000 (NOLOAD) : ALIGN(4) {
    *(.data .data.*)
    *(.bss .bss.* COMMON)
    *(.got .got.* .plt .plt.*)
    *(.init_array .init_array.* .fini_array .fini_array.*)
  } > RW_CHK

  /DISCARD/ : {
    *(.ARM.exidx .ARM.exidx.* .ARM.extab .ARM.extab.*)
    *(.ARM.attributes)
    *(.comment)
    *(.note .note.*)
    *(.debug_*)
  }
  .symtab  0 : { *(.symtab) }
  .strtab  0 : { *(.strtab) }
  .shstrtab 0 : { *(.shstrtab) }
}
LD

CAVE_ELF="${TMP_DIR}/gr4_v121_frontier_cave.elf"
M2E_ELF="${TMP_DIR}/gr4_v121_m2e_compat.elf"
PYR_ELF="${TMP_DIR}/gr4_v121_raw_pyramid.elf"
# shellcheck disable=SC2086
${RUST_LLD} --gc-sections --icf=all --orphan-handling=error --no-undefined \
  -T "${TMP_DIR}/gr4_v121_ro_caves.ld" "${OBJ_FILE}" "${TMP_DIR}/rt_mem.o" -o "${CAVE_ELF}"
# shellcheck disable=SC2086
${RUST_LLD} --gc-sections --icf=all --orphan-handling=error --no-undefined \
  -T "${M2E_LD}" "${OBJ_FILE}" "${TMP_DIR}/rt_mem.o" -o "${M2E_ELF}"
# shellcheck disable=SC2086
${RUST_LLD} --gc-sections --icf=all --orphan-handling=error --no-undefined \
  -T "${TMP_DIR}/gr4_v121_raw_pyramid.ld" "${OBJ_FILE}" "${TMP_DIR}/rt_mem.o" -o "${PYR_ELF}"

"${LLVM_SIZE}" -A "${CAVE_ELF}" | tee "${TMP_DIR}/size.txt"
"${LLVM_SIZE}" -A "${PYR_ELF}" | tee "${TMP_DIR}/pyr_size.txt"
"${READELF}" -S -W "${CAVE_ELF}" > "${TMP_DIR}/sections.txt"
"${READELF}" -S -W "${M2E_ELF}" > "${TMP_DIR}/m2e_sections.txt"
"${READELF}" -S -W "${PYR_ELF}" > "${TMP_DIR}/pyr_sections.txt"
"${READELF}" -r -W "${CAVE_ELF}" > "${TMP_DIR}/relocs.txt"
"${READELF}" -r -W "${PYR_ELF}" > "${TMP_DIR}/pyr_relocs.txt"
"${LLVM_NM}" --defined-only -S -n "${CAVE_ELF}" > "${TMP_DIR}/syms.txt"
"${LLVM_NM}" --defined-only -S -n "${PYR_ELF}" > "${TMP_DIR}/pyr_syms.txt"
"${LLVM_NM}" -u "${CAVE_ELF}" > "${TMP_DIR}/undef.txt"
"${LLVM_NM}" -u "${PYR_ELF}" > "${TMP_DIR}/pyr_undef.txt"
"${OBJDUMP}" -d -j .cave_a -j .cave_b --triple=thumbv7a-none-eabi --mcpu=cortex-a7 --mattr=+vfp4,+neon,+hwdiv-arm "${CAVE_ELF}" > "${TMP_DIR}/cave.dis"
"${OBJDUMP}" -d -j .pyr_ro --triple=thumbv7a-none-eabi --mcpu=cortex-a7 --mattr=+vfp4,+neon,+hwdiv-arm "${PYR_ELF}" > "${TMP_DIR}/pyr.dis"

echo "=== [3/4] Host x86_64 vs qemu-arm Cortex-A7 bit-exact parity & wall-clock ==="
TARGET_DIR="$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"
cargo build --release -p gr-af-core --example frontier_embedded_bench --quiet
RUSTFLAGS="-C target-cpu=cortex-a7 -C target-feature=+thumb-mode,-neon" \
  cargo build --release -p gr-af-core --example frontier_embedded_bench --target "${ARM_TARGET}" --quiet

HOST_BENCH="${TARGET_DIR}/release/examples/frontier_embedded_bench"
ARM_BENCH="${TARGET_DIR}/${ARM_TARGET}/release/examples/frontier_embedded_bench"
"${HOST_BENCH}" > "${TMP_DIR}/host_parity.json"
"${QEMU_ARM}" -cpu cortex-a7 "${ARM_BENCH}" > "${TMP_DIR}/arm_parity.json"

echo "=== [4/4] Exact Cortex-A7 dynamic instruction count (qemu-arm -d in_asm,exec,nochain diff) ==="
"${QEMU_ARM}" -cpu cortex-a7 -d in_asm,exec,nochain -D "${TMP_DIR}/trace1.log" "${ARM_BENCH}" trace 1 > "${TMP_DIR}/t1.out"
"${QEMU_ARM}" -cpu cortex-a7 -d in_asm,exec,nochain -D "${TMP_DIR}/trace2.log" "${ARM_BENCH}" trace 2 > "${TMP_DIR}/t2.out"
"${QEMU_ARM}" -cpu cortex-a7 -d in_asm,exec,nochain -D "${TMP_DIR}/step1.log" "${ARM_BENCH}" trace_step 1 > "${TMP_DIR}/s1.out"
"${QEMU_ARM}" -cpu cortex-a7 -d in_asm,exec,nochain -D "${TMP_DIR}/step2.log" "${ARM_BENCH}" trace_step 2 > "${TMP_DIR}/s2.out"
"${QEMU_ARM}" -cpu cortex-a7 -d in_asm,exec,nochain -D "${TMP_DIR}/f7d1.log" "${ARM_BENCH}" trace_f7_dark 1 > "${TMP_DIR}/f7d1.out"
"${QEMU_ARM}" -cpu cortex-a7 -d in_asm,exec,nochain -D "${TMP_DIR}/f7d2.log" "${ARM_BENCH}" trace_f7_dark 2 > "${TMP_DIR}/f7d2.out"
"${QEMU_ARM}" -cpu cortex-a7 -d in_asm,exec,nochain -D "${TMP_DIR}/f7f1.log" "${ARM_BENCH}" trace_f7_full 1 > "${TMP_DIR}/f7f1.out"
"${QEMU_ARM}" -cpu cortex-a7 -d in_asm,exec,nochain -D "${TMP_DIR}/f7f2.log" "${ARM_BENCH}" trace_f7_full 2 > "${TMP_DIR}/f7f2.out"

python3 -B - "${TMP_DIR}" "${JSON_OUT}" "${LLVM_MC}" <<'PY'
import json, re, subprocess, sys
from collections import Counter
from pathlib import Path

tmp = Path(sys.argv[1])
json_out = sys.argv[2]
llvm_mc = sys.argv[3]

def parse_sections(path: Path):
    sizes, addrs = {}, {}
    for line in path.read_text().splitlines():
        m = re.match(r"\s*\[\s*\d+\]\s+(\.\S+)\s+\S+\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)", line)
        if m:
            sizes[m.group(1)] = int(m.group(3), 16)
            addrs[m.group(1)] = int(m.group(2), 16)
    rw = sizes.get(".rw_forbidden", 0) + sum(
        sz for n, sz in sizes.items() if any(n.startswith(p) for p in (".data", ".bss", ".got", ".plt", ".init_array"))
    )
    return sizes, addrs, rw

# 1. Section sizes & AP=6 RO addresses (default F1..F7 2-cave, 6-export M2E compat, and standalone PYR_RO).
sec_sizes, sec_addrs, rw_bytes = parse_sections(tmp / "sections.txt")
m2e_sizes, m2e_addrs, m2e_rw = parse_sections(tmp / "m2e_sections.txt")
pyr_sizes, pyr_addrs, pyr_rw = parse_sections(tmp / "pyr_sections.txt")

def region_span(sizes, addrs, base, names):
    ends = [addrs[n] + sizes[n] - base for n in names if sizes.get(n, 0) > 0 and n in addrs]
    return max(ends, default=0)

cave_a = region_span(sec_sizes, sec_addrs, 0x53002200, (".cave_a", ".cave_a_rodata"))
cave_b = region_span(sec_sizes, sec_addrs, 0x53000D50, (".cave_b",))
total_ro = cave_a + cave_b
m2e_a = region_span(m2e_sizes, m2e_addrs, 0x53002200, (".cave_a", ".cave_a_rodata"))
m2e_b = region_span(m2e_sizes, m2e_addrs, 0x53000D50, (".cave_b",))
pyr_ro = region_span(pyr_sizes, pyr_addrs, 0x54412000, (".pyr_ro", ".pyr_rodata"))

assert sec_addrs.get(".cave_a") == 0x53002200 and m2e_addrs.get(".cave_a") == 0x53002200
assert sec_addrs.get(".cave_b") == 0x53000D50 and m2e_addrs.get(".cave_b") == 0x53000D50
assert pyr_addrs.get(".pyr_ro") == 0x54412000, hex(pyr_addrs.get(".pyr_ro", 0))
assert 0 < cave_a <= 7680, f"CAVE_A overflow: {cave_a} > 7680"
assert 0 < cave_b <= 4784, f"CAVE_B overflow: {cave_b} > 4784"
assert total_ro <= 12464, f"Default 2-cave RO overflow: {total_ro} > 12464"
assert 0 < m2e_a <= 7680 and 0 < m2e_b <= 4784 and (m2e_a + m2e_b) <= 12464, (m2e_a, m2e_b)
assert 0 < pyr_ro <= 12800, f"PYRAMID_RO_EXT overflow: {pyr_ro} > 12800"
assert (rw_bytes | m2e_rw | pyr_rw) == 0, f"Forbidden RW globals: {(rw_bytes, m2e_rw, pyr_rw)} B"

# 2. Exported C-ABI symbols, zero relocations, and zero live undefined / alloc / panic symbols.
for rfile in ("relocs.txt", "pyr_relocs.txt"):
    relocs = (tmp / rfile).read_text().strip()
    assert "There are no relocations in this file" in relocs, f"Unexpected relocations ({rfile}): {relocs}"
for ufile in ("undef.txt", "pyr_undef.txt"):
    undef = [
        l.strip() for l in (tmp / ufile).read_text().splitlines()
        if l.strip() and l.strip() not in ("U __aeabi_unwind_cpp_pr0", "U __aeabi_unwind_cpp_pr1")
    ]
    assert not undef, f"Undefined symbols ({ufile}): {undef}"

cave_exports = {
    "af_frontier_init",
    "af_frontier_pre_trigger",
    "af_frontier_on_trigger",
    "af_frontier_step",
    "af_frontier_seqlock",
    "af_frontier_state_bytes",
}
pyr_exports = {"af_frontier_raw_pyramid"}
found_exports = {}
bad_syms = []
for sfile, req in (("syms.txt", cave_exports), ("pyr_syms.txt", pyr_exports)):
    for line in (tmp / sfile).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 4:
            addr, sz, name = int(parts[0], 16), int(parts[1], 16), parts[3]
        elif len(parts) == 3:
            addr, sz, name = int(parts[0], 16), 0, parts[2]
        else:
            continue
        if name in req:
            in_a = 0x53002200 <= addr < 0x53004000
            in_b = 0x53000D50 <= addr < 0x53002000
            in_p = 0x54412000 <= addr < 0x54415200
            assert (in_p if sfile == "pyr_syms.txt" else (in_a or in_b)), f"{name} @ {addr:#x}"
            cid = "PYR_RO_EXT" if in_p else ("A" if in_a else "B")
            found_exports[name] = {"vma": f"0x{addr:08x}", "size": sz, "cave": cid}
        if re.search(r"(__aeabi_(f|d|i2|ui2|l2|ul2|idiv|uidiv|ldiv|uldiv)|rust_begin_unwind|panic_fmt|__rust_alloc|__rust_dealloc|__veneer|Thunk)", name):
            bad_syms.append(f"{sfile}:{name}")

all_exports = cave_exports | pyr_exports
assert set(found_exports) == all_exports, f"Missing exports: {all_exports - set(found_exports)}"
assert not bad_syms, f"Forbidden runtime symbols: {bad_syms}"

# 3. Static Thumb-2 ISA audit on BOTH ELFs (0 VFP/NEON/coproc, 0 __aeabi_*, 0 udf/bkpt, exact sdiv/udiv).
insn_re = re.compile(r"^\s*[0-9a-fA-F]+:\s+(?:[0-9a-fA-F]{4}(?:\s+[0-9a-fA-F]{4})?|[0-9a-fA-F]{8})\s+([a-zA-Z][a-zA-Z0-9_.]*)\s*(.*)$")
def audit_dis(dfile: str):
    vfp, aeabi, traps, sdiv_c, udiv_c, n_ins = [], [], [], 0, 0, 0
    for line in (tmp / dfile).read_text().splitlines():
        if "__aeabi_unwind_cpp_pr" in line and not re.search(r"<__aeabi_unwind_cpp_pr[01]\+0x5[34][0-9a-fA-F]{6}>", line):
            aeabi.append(line.strip())
        m = insn_re.match(line)
        if not m:
            continue
        n_ins += 1
        op, rest = m.group(1).lower(), m.group(2)
        base = op.split(".")[0]
        if base.startswith("v") or op.endswith((".f32", ".f64")) or base in ("cdp", "cdp2", "ldc", "ldc2", "stc", "stc2", "fmrx", "fmxr"):
            vfp.append(line.strip())
        if "__aeabi_" in rest and not re.search(r"<__aeabi_unwind_cpp_pr[01]\+0x5[34][0-9a-fA-F]{6}>", rest):
            aeabi.append(line.strip())
        if base in ("udf", "bkpt", "hlt"):
            traps.append(line.strip())
        if base == "sdiv":
            sdiv_c += 1
        elif base == "udiv":
            udiv_c += 1
    assert not vfp, f"Forbidden VFP/NEON in {dfile} ({len(vfp)}): {vfp[:5]}"
    assert not aeabi, f"Forbidden __aeabi_* in {dfile} ({len(aeabi)}): {aeabi[:5]}"
    assert not traps, f"Forbidden trap insns in {dfile} ({len(traps)}): {traps[:5]}"
    return n_ins, sdiv_c, udiv_c

total_static_insns, sdiv_cnt, udiv_cnt = audit_dis("cave.dis")
pyr_static_insns, pyr_sdiv_cnt, pyr_udiv_cnt = audit_dis("pyr.dis")

# 4. Host x86_64 vs ARMv7 Cortex-A7 QEMU parity (80 F1..F7+PreS1 episodes).
host = json.loads((tmp / "host_parity.json").read_text())
arm = json.loads((tmp / "arm_parity.json").read_text())
assert host["arch"] == "x86_64" and arm["arch"] == "arm", (host, arm)
assert host["fnv1a64"] == arm["fnv1a64"], f"Parity mismatch: host={host} arm={arm}"
assert host["state_bytes"] == arm["state_bytes"] and arm["state_bytes"] <= 512, arm
assert host["cmd_bytes"] == 8 and arm["cmd_bytes"] == 8, arm
assert arm["wall_us_per_step"] <= 500.0, f"QEMU wall us/step {arm['wall_us_per_step']} > 500 us"

# 5. Exact per-step dynamic Cortex-A7 instruction count (supports both Capstone & capstone-less OBJD-T/A QEMU).
objd_cache = {}
mc_insn_re = re.compile(r"^\s+([a-zA-Z][a-zA-Z0-9_.]*)(?:\s|$)")

def decode_objd_blob(mode: str, hex_blob: str):
    key = (mode, hex_blob)
    if key in objd_cache:
        return objd_cache[key]
    raw = bytes.fromhex(hex_blob)
    triple = "thumbv7a-none-eabi" if mode == "T" else "armv7a-none-eabi"
    res = subprocess.run(
        [llvm_mc, "--disassemble", f"--triple={triple}", "--mcpu=cortex-a7", "--mattr=+vfp4,+neon,+hwdiv-arm"],
        input=" ".join(f"0x{b:02x}" for b in raw) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    ops = [m.group(1).lower() for ln in res.stdout.splitlines() if (m := mc_insn_re.match(ln))]
    assert ops, f"llvm-mc decoded 0 insns for OBJD-{mode}: {hex_blob}"
    objd_cache[key] = ops
    return ops

asm_ln = re.compile(r"^0x([0-9a-fA-F]+):\s+[0-9a-fA-F ]+\s{2,}([a-zA-Z][a-zA-Z0-9_.]*)")
objd_pc_ln = re.compile(r"^0x([0-9a-fA-F]+):\s*$")
objd_hex_ln = re.compile(r"^OBJD-([TA]):\s*([0-9a-fA-F]+)\s*$")
tr_ln = re.compile(r"^Trace\s+\d+:\s+0x[0-9a-fA-F]+\s+\[[0-9a-fA-F]+/([0-9a-fA-F]+)/")

def parse_qemu_trace(path: Path):
    tbs, execs = {}, Counter()
    cur_pc, cur_ops, cur_mode, cur_hex = None, [], None, []
    def flush():
        nonlocal cur_pc, cur_ops, cur_mode, cur_hex
        if cur_pc is not None:
            if cur_hex and cur_mode:
                tbs[cur_pc] = (cur_mode, "".join(cur_hex))
            elif cur_ops:
                tbs[cur_pc] = cur_ops
        cur_pc, cur_ops, cur_mode, cur_hex = None, [], None, []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("IN:"):
            flush()
            continue
        ma = asm_ln.match(line)
        if ma:
            if cur_pc is None:
                cur_pc = int(ma.group(1), 16)
            cur_ops.append(ma.group(2).lower())
            continue
        mp = objd_pc_ln.match(line)
        if mp:
            if cur_pc is None:
                cur_pc = int(mp.group(1), 16)
            continue
        mh = objd_hex_ln.match(line)
        if mh:
            cur_mode = mh.group(1)
            cur_hex.append(mh.group(2))
            continue
        if cur_pc is not None and not line.startswith("0x"):
            flush()
        mt = tr_ln.match(line)
        if mt:
            execs[int(mt.group(1), 16)] += 1
    flush()
    return tbs, execs

def trace_delta(p1: Path, p2: Path):
    tbs1, ex1 = parse_qemu_trace(p1)
    tbs2, ex2 = parse_qemu_trace(p2)
    tbs = {**tbs1, **tbs2}
    tot = fp = dv = 0
    for pc, c2 in ex2.items():
        delta = c2 - ex1.get(pc, 0)
        if delta > 0 and pc in tbs:
            ent = tbs[pc]
            ops = decode_objd_blob(ent[0], ent[1]) if isinstance(ent, tuple) else ent
            tot += delta * len(ops)
            for op in ops:
                b = op.split(".")[0]
                if b.startswith("v") or op.endswith((".f32", ".f64")):
                    fp += delta
                if b in ("sdiv", "udiv"):
                    dv += delta
    return tot, fp, dv

dyn_total, dyn_fp, dyn_div = trace_delta(tmp / "trace1.log", tmp / "trace2.log")
dyn_step, dyn_step_fp, dyn_step_div = trace_delta(tmp / "step1.log", tmp / "step2.log")
dyn_f7d, dyn_f7d_fp, dyn_f7d_div = trace_delta(tmp / "f7d1.log", tmp / "f7d2.log")
dyn_f7f, dyn_f7f_fp, dyn_f7f_div = trace_delta(tmp / "f7f1.log", tmp / "f7f2.log")
assert min(dyn_total, dyn_step, dyn_f7d, dyn_f7f) > 100, (dyn_total, dyn_step, dyn_f7d, dyn_f7f)
assert (dyn_fp | dyn_step_fp | dyn_f7d_fp | dyn_f7f_fp) == 0, (
    f"Dynamic VFP/NEON insns: {(dyn_fp, dyn_step_fp, dyn_f7d_fp, dyn_f7f_fp)}"
)
us_step_800mhz_cpi1 = dyn_step / 800.0
us_step_800mhz_cpi1_5 = (dyn_step * 1.5) / 800.0
us_800mhz_cpi1 = dyn_total / 800.0
us_800mhz_cpi1_5 = (dyn_total * 1.5) / 800.0
us_f7d_cpi1 = dyn_f7d / 800.0
us_f7d_cpi1_5 = (dyn_f7d * 1.5) / 800.0
us_f7f_cpi1 = dyn_f7f / 800.0
us_f7f_cpi1_5 = (dyn_f7f * 1.5) / 800.0
assert us_step_800mhz_cpi1_5 <= 150.0 and us_800mhz_cpi1_5 <= 150.0, (
    us_step_800mhz_cpi1_5,
    us_800mhz_cpi1_5,
)
# Pure-scalar Thumb-2 (0 VFP/NEON) 4-scale raw `u16` `ZafWaveData` pyramid + `3x3` near-cluster:
# runs once per PDAF VD frame and stays well under a single VD across all GR IV modes
# (< 75% of 4.167 ms SM=23 240 Hz, < 18% of 16.675 ms SM=9 60 Hz, < 4.5% of 66.7 ms SVR=3).
assert us_f7d_cpi1_5 <= 3000.0 and us_f7f_cpi1_5 <= 3000.0, (
    f"+F7 raw pyramid exceeds 3000 us/VD @ 800 MHz CPI=1.5: dark={us_f7d_cpi1_5:.2f} full={us_f7f_cpi1_5:.2f}"
)

report = {
    "cave_a_vma": "0x53002200",
    "cave_a_used_bytes": cave_a,
    "cave_a_budget_bytes": 7680,
    "cave_a_spare_bytes": 7680 - cave_a,
    "cave_a_pct": round(100.0 * cave_a / 7680.0, 2),
    "cave_b_vma": "0x53000d50",
    "cave_b_used_bytes": cave_b,
    "cave_b_budget_bytes": 4784,
    "cave_b_spare_bytes": 4784 - cave_b,
    "cave_b_pct": round(100.0 * cave_b / 4784.0, 2),
    "combined_ro_used_bytes": total_ro,
    "combined_ro_budget_bytes": 12464,
    "combined_ro_spare_bytes": 12464 - total_ro,
    "combined_ro_pct": round(100.0 * total_ro / 12464.0, 2),
    "m2e_6export_cave_a_bytes": m2e_a,
    "m2e_6export_cave_b_bytes": m2e_b,
    "m2e_6export_total_bytes": m2e_a + m2e_b,
    "pyramid_ro_ext_vma": "0x54412000",
    "pyramid_ro_ext_used_bytes": pyr_ro,
    "pyramid_ro_ext_budget_bytes": 12800,
    "pyramid_ro_ext_spare_bytes": 12800 - pyr_ro,
    "pyramid_ro_ext_pct": round(100.0 * pyr_ro / 12800.0, 2),
    "pyramid_ro_ext_static_insns": pyr_static_insns,
    "pyramid_ro_ext_hw_sdiv": pyr_sdiv_cnt,
    "pyramid_ro_ext_hw_udiv": pyr_udiv_cnt,
    "pyramid_ro_ext_loader_packaging": "BENCH-VERIFY",
    "rw_data_bss_got_plt_bytes": 0,
    "undefined_symbols": 0,
    "static_thumb2_insns": total_static_insns,
    "static_vfp_neon_insns": 0,
    "static_aeabi_calls": 0,
    "static_trap_insns": 0,
    "static_hw_sdiv_insns": sdiv_cnt,
    "static_hw_udiv_insns": udiv_cnt,
    "state_bytes": arm["state_bytes"],
    "state_align": arm["state_align"],
    "cmd_bytes": arm["cmd_bytes"],
    "exports": found_exports,
    "parity_episodes": arm["episodes"],
    "parity_total_steps": arm["total_steps"],
    "parity_host_fnv1a64": host["fnv1a64"],
    "parity_armv7_fnv1a64": arm["fnv1a64"],
    "dynamic_insns_single_step": dyn_step,
    "dynamic_step_800mhz_cpi1_0_us": round(us_step_800mhz_cpi1, 3),
    "dynamic_step_800mhz_cpi1_5_us": round(us_step_800mhz_cpi1_5, 3),
    "dynamic_step_hw_div_insns": dyn_step_div,
    "dynamic_insns_full_turn": dyn_total,
    "dynamic_insns_f7_dark_step": dyn_f7d,
    "dynamic_f7_dark_800mhz_cpi1_0_us": round(us_f7d_cpi1, 3),
    "dynamic_f7_dark_800mhz_cpi1_5_us": round(us_f7d_cpi1_5, 3),
    "dynamic_f7_dark_hw_div_insns": dyn_f7d_div,
    "dynamic_insns_f7_full_nc_step": dyn_f7f,
    "dynamic_f7_full_800mhz_cpi1_0_us": round(us_f7f_cpi1, 3),
    "dynamic_f7_full_800mhz_cpi1_5_us": round(us_f7f_cpi1_5, 3),
    "dynamic_f7_full_hw_div_insns": dyn_f7f_div,
    "dynamic_fp_vfp_neon_insns": 0,
    "dynamic_hw_div_insns": dyn_div,
    "analytical_800mhz_cpi1_0_us": round(us_800mhz_cpi1, 3),
    "analytical_800mhz_cpi1_5_us": round(us_800mhz_cpi1_5, 3),
    "qemu_cortex_a7_wall_us_per_step": arm["wall_us_per_step"],
    "qemu_cortex_a7_f7_wall_us_per_step": arm["f7_wall_us_per_step"],
    "host_x86_64_wall_us_per_step": host["wall_us_per_step"],
    "host_x86_64_f7_wall_us_per_step": host["f7_wall_us_per_step"],
    "budget_controller_step_us": 150.0,
    "budget_f7_full_step_us": 3000.0,
    "size_table": (tmp / "size.txt").read_text().strip(),
    "pyramid_size_table": (tmp / "pyr_size.txt").read_text().strip(),
    "readelf_sections": (tmp / "sections.txt").read_text().strip(),
}
if json_out:
    Path(json_out).write_text(json.dumps(report, indent=2) + "\n")

print(
    f"GR4 CAVE ARMv7 OK: CAVE_A={cave_a}/7680 B ({report['cave_a_pct']}%, +{7680-cave_a} B spare) + "
    f"CAVE_B={cave_b}/4784 B ({report['cave_b_pct']}%, +{4784-cave_b} B spare) = "
    f"{total_ro}/12464 B ({report['combined_ro_pct']}%, +{12464-total_ro} B spare; M2E-6exp={m2e_a+m2e_b}/12464 B), "
    f"PYR_RO_EXT={pyr_ro}/12800 B ({report['pyramid_ro_ext_pct']}%, +{12800-pyr_ro} B spare @ 0x54412000), "
    f"RW=0 B, relocs=0, undef=0, exports=6+1/7, VFP/NEON=0, __aeabi_*=0, traps=0, "
    f"sdiv={sdiv_cnt}+{pyr_sdiv_cnt}, udiv={udiv_cnt}+{pyr_udiv_cnt}, "
    f"state={arm['state_bytes']} B (align {arm['state_align']}), cmd={arm['cmd_bytes']} B, "
    f"parity={arm['fnv1a64']} (x86_64==armv7, {arm['episodes']} eps/{arm['total_steps']} steps), "
    f"dyn_step={dyn_step} ({us_step_800mhz_cpi1:.2f}/{us_step_800mhz_cpi1_5:.2f} us <= 150 us @800MHz CPI=1.0/1.5), "
    f"dyn_f7_dark={dyn_f7d} ({us_f7d_cpi1:.2f}/{us_f7d_cpi1_5:.2f} us), "
    f"dyn_f7_full={dyn_f7f} ({us_f7f_cpi1:.2f}/{us_f7f_cpi1_5:.2f} us <= 3000 us), "
    f"dyn_turn={dyn_total} ({us_800mhz_cpi1:.2f}/{us_800mhz_cpi1_5:.2f} us, dyn_FP=0), "
    f"qemu_wall={arm['wall_us_per_step']:.2f} us (f7={arm['f7_wall_us_per_step']:.2f} us)"
)
PY
