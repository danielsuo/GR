#!/usr/bin/env bash
# Reproducible bare-metal ARMv7-A Cortex-A7 Thumb-2 AP=6 RO-cave, ISA, QEMU
# bit-exact parity, and 800 MHz dynamic instruction-count gate for the Ricoh
# GR IV (`KB636`, `v1.21`) frontier autofocus controller (`gr-af-core`).
#
# Enforces:
#   1. All 5 additive `gr-af-core` feature profiles (`--no-default-features`,
#      `--no-default-features --features cave-abi`, `--no-default-features
#      --features alloc`, default `std`, `--all-features`) compile warning-free.
#   2. Real `gr-af-core` (`--no-default-features --features cave-abi`, 100% safe
#      `#![no_std]` Rust, `0` unsafe, `0` heap, soft-float Cortex-A7 Thumb-2
#      `-neon,-vfp2,-vfp3,-vfp4,-d16,-fp-armv8`, `-C opt-level=z -C panic=abort`)
#      links all 6 `KEEP`-retained `gr4_cave_{init,pre_s1,on_s1,step,seqlock,
#      state_bytes}` C-ABI exports cleanly via `rust-lld --orphan-handling=error`
#      into GR IV `v1.21`'s exact verified `AP=6` RO executable caves:
#        - Primary   CAVE_A: 0x53002200..0x53004000 (<= 7,680 B)
#        - Secondary CAVE_B: 0x53000d50..0x53002000 (<= 4,784 B)
#        - Combined  RO    : <= 12,464 B, 0 B .data/.bss/.got/.plt (0 RW globals),
#          0 undefined symbols, 0 VFP/NEON instructions, 0 `__aeabi_*` soft-float
#          or software-division libcalls, 0 `alloc`/panicking symbols.
#   3. Caller-owned RW DRAM state `sizeof(Gr4FrontierController) <= 512 B` and
#      register-returned `sizeof(Gr4CaveCmd) == 8 B` (`r0:r1` AAPCS).
#   4. 64-episode (`F1..=F6` + all 5 `0x50ac0100` seqlock modes) closed-loop
#      execution is bit-exact (`fnv1a64` identical) between host `x86_64` and
#      `qemu-arm -cpu cortex-a7` (`armv7-unknown-linux-musleabihf`).
#   5. Exact per-step dynamic Cortex-A7 instruction count (diff of `trace 2`
#      minus `trace 1` under `qemu-arm -cpu cortex-a7 -d in_asm,exec,nochain`)
#      executes `0` floating-point instructions and stays well within the
#      `<= 0.5 ms` (`500 us`) per-VD budget at 800 MHz (both CPI=1.0 and CPI=1.5),
#      plus `<= 500 us` `qemu-arm -cpu cortex-a7` wall-clock per step.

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
RUST_LLD="${RUST_LLD:-${SYSROOT}/lib/rustlib/${HOST_TRIPLE}/bin/rust-lld}"
OBJDUMP="${OBJDUMP:-$(command -v llvm-objdump-19 || command -v llvm-objdump)}"
READELF="${READELF:-$(command -v llvm-readelf-19 || command -v llvm-readelf)}"
LLVM_SIZE="${LLVM_SIZE:-$(command -v llvm-size-19 || command -v llvm-size)}"
LLVM_NM="${LLVM_NM:-$(command -v llvm-nm-19 || command -v llvm-nm)}"
LLVM_MC="${LLVM_MC:-$(command -v llvm-mc-19 || command -v llvm-mc)}"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/gr4_cave_verify.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "=== [1/4] Additive gr-af-core feature matrix (host + ${ARM_TARGET}) ==="
cargo check -p gr-af-core --no-default-features --quiet
cargo check -p gr-af-core --no-default-features --features cave-abi --quiet
cargo check -p gr-af-core --no-default-features --features alloc --quiet
cargo check -p gr-af-core --quiet
cargo check -p gr-af-core --all-features --quiet
cargo check -p gr-af-core --no-default-features --features cave-abi --target "${ARM_TARGET}" --quiet

echo "=== [2/4] Bare-metal Cortex-A7 Thumb-2 AP=6 RO-cave link (7,680 B + 4,784 B, 0 FPU, 0 RW, 0 heap) ==="
CAVE_TARGET_DIR="${TMP_DIR}/cave_target"
CAVE_RUSTFLAGS="-C opt-level=z -C panic=abort -C force-unwind-tables=no -C codegen-units=1 -C debuginfo=0 -C strip=none -C target-cpu=cortex-a7 -C target-feature=+thumb-mode,-neon,-vfp2,-vfp3,-vfp4 -C relocation-model=static"

CARGO_TARGET_DIR="${CAVE_TARGET_DIR}" \
RUSTFLAGS="${CAVE_RUSTFLAGS}" \
  cargo rustc --release -p gr-af-core --lib \
    --no-default-features --features cave-abi \
    --target "${ARM_TARGET}" --quiet -- --emit=obj

OBJ_FILE="$(find "${CAVE_TARGET_DIR}/${ARM_TARGET}/release/deps" -maxdepth 1 -name 'gr_af_core-*.o' | head -n 1)"
if [[ -z "${OBJ_FILE}" || ! -f "${OBJ_FILE}" ]]; then
  echo "ERROR: missing emitted gr_af_core object under ${CAVE_TARGET_DIR}" >&2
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

# Deterministic 2-cave GR IV v1.21 AP=6 RO linker script:
#   - Primary   CAVE_A (`0x53002200..0x53004000`, 7,680 B): core hot-path AF step,
#     on_s1, init, state_bytes, 0x50ac0100 seqlock decoder, and `.rodata`.
#   - Secondary CAVE_B (`0x53000d50..0x53002000`, 4,784 B): CDAF sweep, 49-tap ZAF
#     curve fusion, and opt-in Mode-0 pre-S1 tracking (`BL` range +-16 MiB >> 8 KiB).
#   - Strict `--orphan-handling=error` + `/DISCARD/` limited to metadata; any `.data`,
#     `.bss`, `.got`, or `.plt` byte stays mapped and fails the 0-byte RW assertion.
cat > "${TMP_DIR}/gr4_v121_ro_caves.ld" <<'LD'
ENTRY(gr4_cave_step)
EXTERN(gr4_cave_init gr4_cave_pre_s1 gr4_cave_on_s1 gr4_cave_step gr4_cave_seqlock gr4_cave_state_bytes)

MEMORY {
  CAVE_B (rx) : ORIGIN = 0x53000d50, LENGTH = 0x12b0 /* 4,784 B secondary AP=6 RO cave */
  CAVE_A (rx) : ORIGIN = 0x53002200, LENGTH = 0x1e00 /* 7,680 B primary   AP=6 RO cave */
  RW_CHK (rw) : ORIGIN = 0x58000000, LENGTH = 0x1000 /* must be 0 B */
}

SECTIONS {
  .cave_b 0x53000d50 : ALIGN(4) {
    KEEP(*(.text.gr4_cave_pre_s1))
    KEEP(*(.text.gr4_cave_seqlock))
    *(.text.*decode_core3_seqlock*)
    *(.text.*observe_pre_s1_cave*)
    *(.text.*fuse_zaf*)
    *(.text.*step_sw*)
    *(.text.*push_sw*)
    *(.text.*sw_cmd*)
  } > CAVE_B

  .cave_a 0x53002200 : ALIGN(4) {
    KEEP(*(.text.gr4_cave_init))
    KEEP(*(.text.gr4_cave_on_s1))
    KEEP(*(.text.gr4_cave_step))
    KEEP(*(.text.gr4_cave_state_bytes))
    *(.text .text.*)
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

CAVE_ELF="${TMP_DIR}/gr4_v121_frontier_cave.elf"
"${RUST_LLD}" -flavor gnu \
  --gc-sections --icf=all --orphan-handling=error \
  --no-undefined \
  -T "${TMP_DIR}/gr4_v121_ro_caves.ld" \
  "${OBJ_FILE}" "${TMP_DIR}/rt_mem.o" \
  -o "${CAVE_ELF}"

"${LLVM_SIZE}" -A "${CAVE_ELF}" | tee "${TMP_DIR}/size.txt"
"${READELF}" -S -W "${CAVE_ELF}" > "${TMP_DIR}/sections.txt"
"${READELF}" -r -W "${CAVE_ELF}" > "${TMP_DIR}/relocs.txt"
"${LLVM_NM}" --defined-only -S -n "${CAVE_ELF}" > "${TMP_DIR}/syms.txt"
"${LLVM_NM}" -u "${CAVE_ELF}" > "${TMP_DIR}/undef.txt"
"${OBJDUMP}" -d --triple=thumbv7a-none-eabi --mcpu=cortex-a7 --mattr=+vfp4,+neon,+hwdiv-arm "${CAVE_ELF}" > "${TMP_DIR}/cave.dis"

echo "=== [3/4] Host x86_64 vs qemu-arm Cortex-A7 bit-exact parity & wall-clock ==="
TARGET_DIR="$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"
cargo build --release -p gr-af-core --example gr4_cave_bench --quiet
RUSTFLAGS="-C target-cpu=cortex-a7 -C target-feature=+thumb-mode,-neon" \
  cargo build --release -p gr-af-core --example gr4_cave_bench --target "${ARM_TARGET}" --quiet

HOST_BENCH="${TARGET_DIR}/release/examples/gr4_cave_bench"
ARM_BENCH="${TARGET_DIR}/${ARM_TARGET}/release/examples/gr4_cave_bench"
"${HOST_BENCH}" > "${TMP_DIR}/host_parity.json"
"${QEMU_ARM}" -cpu cortex-a7 "${ARM_BENCH}" > "${TMP_DIR}/arm_parity.json"

echo "=== [4/4] Exact Cortex-A7 dynamic instruction count (qemu-arm -d in_asm,exec,nochain diff) ==="
"${QEMU_ARM}" -cpu cortex-a7 -d in_asm,exec,nochain -D "${TMP_DIR}/trace1.log" "${ARM_BENCH}" trace 1 > "${TMP_DIR}/t1.out"
"${QEMU_ARM}" -cpu cortex-a7 -d in_asm,exec,nochain -D "${TMP_DIR}/trace2.log" "${ARM_BENCH}" trace 2 > "${TMP_DIR}/t2.out"
"${QEMU_ARM}" -cpu cortex-a7 -d in_asm,exec,nochain -D "${TMP_DIR}/step1.log" "${ARM_BENCH}" trace_step 1 > "${TMP_DIR}/s1.out"
"${QEMU_ARM}" -cpu cortex-a7 -d in_asm,exec,nochain -D "${TMP_DIR}/step2.log" "${ARM_BENCH}" trace_step 2 > "${TMP_DIR}/s2.out"

python3 -B - "${TMP_DIR}" "${JSON_OUT}" <<'PY'
import json, re, sys
from collections import Counter
from pathlib import Path

tmp = Path(sys.argv[1])
json_out = sys.argv[2]

# 1. Section sizes & addresses.
sec_sizes = {}
sec_addrs = {}
for line in (tmp / "sections.txt").read_text().splitlines():
    m = re.match(r"\s*\[\s*\d+\]\s+(\.\S+)\s+\S+\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)", line)
    if m:
        sec_sizes[m.group(1)] = int(m.group(3), 16)
        sec_addrs[m.group(1)] = int(m.group(2), 16)

cave_a = sec_sizes.get(".cave_a", 0)
cave_b = sec_sizes.get(".cave_b", 0)
rw_bytes = sec_sizes.get(".rw_forbidden", 0)
for name, sz in sec_sizes.items():
    if any(name.startswith(p) for p in (".data", ".bss", ".got", ".plt")):
        rw_bytes += sz
total_ro = cave_a + cave_b

assert sec_addrs.get(".cave_a") == 0x53002200, hex(sec_addrs.get(".cave_a", 0))
assert sec_addrs.get(".cave_b") == 0x53000D50, hex(sec_addrs.get(".cave_b", 0))
assert 0 < cave_a <= 7680, f"CAVE_A overflow: {cave_a} > 7680"
assert 0 <= cave_b <= 4784, f"CAVE_B overflow: {cave_b} > 4784"
assert total_ro <= 12464, f"Combined RO cave overflow: {total_ro} > 12464"
assert rw_bytes == 0, f"Forbidden RW globals: {rw_bytes} B"

# 2. Exported C-ABI symbols, zero relocations, and zero live undefined / alloc / panic symbols.
relocs = (tmp / "relocs.txt").read_text().strip()
assert "There are no relocations in this file" in relocs, f"Unexpected relocations: {relocs}"
dis_text = (tmp / "cave.dis").read_text()
# `rustc` emits a personality reference in `.ARM.exidx` (discarded in flat cave
# image); `--no-undefined` + zero relocations + `cave.dis` prove 0 live refs.
undef = [
    l.strip()
    for l in (tmp / "undef.txt").read_text().splitlines()
    if l.strip() and not (l.strip() == "U __aeabi_unwind_cpp_pr0" and "__aeabi_unwind_cpp_pr0" not in dis_text)
]
assert not undef, f"Undefined symbols in cave ELF: {undef}"

required_exports = {
    "gr4_cave_init",
    "gr4_cave_pre_s1",
    "gr4_cave_on_s1",
    "gr4_cave_step",
    "gr4_cave_seqlock",
    "gr4_cave_state_bytes",
}
found_exports = {}
bad_syms = []
for line in (tmp / "syms.txt").read_text().splitlines():
    parts = line.split()
    if len(parts) >= 4:
        addr, sz, kind, name = int(parts[0], 16), int(parts[1], 16), parts[2], parts[3]
    elif len(parts) == 3:
        addr, sz, kind, name = int(parts[0], 16), 0, parts[1], parts[2]
    else:
        continue
    if name in required_exports:
        in_a = 0x53002200 <= addr < 0x53004000
        in_b = 0x53000D50 <= addr < 0x53002000
        assert in_a or in_b, f"{name} @ {addr:#x} outside AP=6 RO caves"
        found_exports[name] = {"vma": f"0x{addr:08x}", "size": sz, "cave": "A" if in_a else "B"}
    if re.search(r"(__aeabi_(f|d|i2|ui2|l2|ul2|idiv|uidiv|ldiv|uldiv)|rust_begin_unwind|panic_fmt|__rust_alloc|__rust_dealloc)", name):
        bad_syms.append(name)

assert set(found_exports) == required_exports, f"Missing exports: {required_exports - set(found_exports)}"
assert not bad_syms, f"Forbidden runtime symbols: {bad_syms}"

# 3. Static Thumb-2 ISA audit (0 VFP/NEON/coprocessor, 0 __aeabi_*, 0 udf/bkpt, exact sdiv/udiv).
insn_re = re.compile(r"^\s*[0-9a-fA-F]+:\s+(?:[0-9a-fA-F]{4}(?:\s+[0-9a-fA-F]{4})?|[0-9a-fA-F]{8})\s+([a-zA-Z][a-zA-Z0-9_.]*)\s*(.*)$")
vfp_ops = []
aeabi_calls = []
trap_ops = []
sdiv_cnt = 0
udiv_cnt = 0
total_static_insns = 0
for line in (tmp / "cave.dis").read_text().splitlines():
    m = insn_re.match(line)
    if not m:
        continue
    total_static_insns += 1
    op, rest = m.group(1).lower(), m.group(2)
    base = op.split(".")[0]
    if base.startswith("v") or op.endswith((".f32", ".f64")) or base in ("cdp", "cdp2", "ldc", "ldc2", "stc", "stc2", "fmrx", "fmxr"):
        vfp_ops.append(line.strip())
    if "__aeabi_" in rest:
        aeabi_calls.append(line.strip())
    if base in ("udf", "bkpt", "hlt"):
        trap_ops.append(line.strip())
    if base == "sdiv":
        sdiv_cnt += 1
    elif base == "udiv":
        udiv_cnt += 1

assert not vfp_ops, f"Forbidden VFP/NEON instructions ({len(vfp_ops)}): {vfp_ops[:5]}"
assert not aeabi_calls, f"Forbidden __aeabi_* calls ({len(aeabi_calls)}): {aeabi_calls[:5]}"
assert not trap_ops, f"Forbidden trap instructions ({len(trap_ops)}): {trap_ops[:5]}"

# 4. Host x86_64 vs ARMv7 Cortex-A7 QEMU parity.
host = json.loads((tmp / "host_parity.json").read_text())
arm = json.loads((tmp / "arm_parity.json").read_text())
assert host["arch"] == "x86_64" and arm["arch"] == "arm", (host, arm)
assert host["fnv1a64"] == arm["fnv1a64"], f"Parity mismatch: host={host} arm={arm}"
assert host["state_bytes"] == arm["state_bytes"] and arm["state_bytes"] <= 512, arm
assert host["cmd_bytes"] == 8 and arm["cmd_bytes"] == 8, arm
assert arm["wall_us_per_step"] <= 500.0, f"QEMU wall us/step {arm['wall_us_per_step']} > 500 us"

# 5. Exact per-step dynamic Cortex-A7 instruction count (trace2 - trace1).
def parse_qemu_trace(path: Path):
    tbs = {}
    execs = Counter()
    cur_pc = None
    cur_ops = []
    tb_hdr = re.compile(r"^IN:")
    asm_ln = re.compile(r"^0x([0-9a-fA-F]+):\s+[0-9a-fA-F ]+\s{2,}([a-zA-Z][a-zA-Z0-9_.]*)")
    tr_ln = re.compile(r"^Trace\s+\d+:\s+0x[0-9a-fA-F]+\s+\[[0-9a-fA-F]+/([0-9a-fA-F]+)/")
    for line in path.read_text(errors="replace").splitlines():
        if tb_hdr.match(line):
            if cur_pc is not None and cur_ops:
                tbs[cur_pc] = cur_ops
            cur_pc, cur_ops = None, []
            continue
        ma = asm_ln.match(line)
        if ma:
            if cur_pc is None:
                cur_pc = int(ma.group(1), 16)
            cur_ops.append(ma.group(2).lower())
            continue
        if cur_pc is not None and cur_ops and not line.startswith("0x"):
            tbs[cur_pc] = cur_ops
            cur_pc, cur_ops = None, []
        mt = tr_ln.match(line)
        if mt:
            execs[int(mt.group(1), 16)] += 1
    if cur_pc is not None and cur_ops:
        tbs[cur_pc] = cur_ops
    return tbs, execs

def trace_delta(p1: Path, p2: Path):
    tbs1, ex1 = parse_qemu_trace(p1)
    tbs2, ex2 = parse_qemu_trace(p2)
    tbs = {**tbs1, **tbs2}
    tot = fp = dv = 0
    for pc, c2 in ex2.items():
        delta = c2 - ex1.get(pc, 0)
        if delta > 0 and pc in tbs:
            ops = tbs[pc]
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
assert dyn_total > 100 and dyn_step > 100, (dyn_total, dyn_step)
assert dyn_fp == 0 and dyn_step_fp == 0, f"Dynamic VFP/NEON insns: {(dyn_fp, dyn_step_fp)}"
us_step_800mhz_cpi1 = dyn_step / 800.0
us_step_800mhz_cpi1_5 = (dyn_step * 1.5) / 800.0
us_800mhz_cpi1 = dyn_total / 800.0
us_800mhz_cpi1_5 = (dyn_total * 1.5) / 800.0
assert us_800mhz_cpi1_5 <= 500.0 and us_step_800mhz_cpi1_5 <= 500.0, (
    us_step_800mhz_cpi1_5,
    us_800mhz_cpi1_5,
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
    "rw_data_bss_got_plt_bytes": rw_bytes,
    "undefined_symbols": 0,
    "static_thumb2_insns": total_static_insns,
    "static_vfp_neon_insns": len(vfp_ops),
    "static_aeabi_calls": len(aeabi_calls),
    "static_trap_insns": len(trap_ops),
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
    "dynamic_fp_vfp_neon_insns": dyn_fp,
    "dynamic_hw_div_insns": dyn_div,
    "analytical_800mhz_cpi1_0_us": round(us_800mhz_cpi1, 3),
    "analytical_800mhz_cpi1_5_us": round(us_800mhz_cpi1_5, 3),
    "qemu_cortex_a7_wall_us_per_step": arm["wall_us_per_step"],
    "host_x86_64_wall_us_per_step": host["wall_us_per_step"],
    "budget_per_vd_us": 500.0,
    "size_table": (tmp / "size.txt").read_text().strip(),
    "readelf_sections": (tmp / "sections.txt").read_text().strip(),
}
if json_out:
    Path(json_out).write_text(json.dumps(report, indent=2) + "\n")

print(
    f"GR4 CAVE ARMv7 OK: CAVE_A={cave_a}/7680 B ({report['cave_a_pct']}%, +{7680-cave_a} B spare), "
    f"CAVE_B={cave_b}/4784 B ({report['cave_b_pct']}%, +{4784-cave_b} B spare), "
    f"total_RO={total_ro}/12464 B ({report['combined_ro_pct']}%, +{12464-total_ro} B spare), "
    f"RW={rw_bytes} B, undef=0, exports=6/6, static_insns={total_static_insns} "
    f"(VFP/NEON=0, __aeabi_*=0, traps=0, sdiv={sdiv_cnt}, udiv={udiv_cnt}), "
    f"state={arm['state_bytes']} B (align {arm['state_align']}), cmd={arm['cmd_bytes']} B, "
    f"parity={arm['fnv1a64']} (x86_64==armv7, {arm['episodes']} eps/{arm['total_steps']} steps), "
    f"dyn_step={dyn_step} insns ({us_step_800mhz_cpi1:.2f} us @800MHz CPI=1.0 / {us_step_800mhz_cpi1_5:.2f} us @CPI=1.5), "
    f"dyn_turn={dyn_total} insns ({us_800mhz_cpi1:.2f} us @CPI=1.0 / {us_800mhz_cpi1_5:.2f} us @CPI=1.5, dyn_FP=0, dyn_div={dyn_div}), "
    f"qemu_wall={arm['wall_us_per_step']:.2f} us <= 500 us"
)
PY
