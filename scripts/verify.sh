#!/usr/bin/env bash
# Deterministic verification gate for the GR device-free workspace.
#
# Verified reference toolchain (x86_64 Debian Linux, 2026-12-24 UTC, no sudo):
#   rustc          : ~/.cargo/bin/rustc — rustc 1.93.0 (254b59607 2026-01-19)
#   cargo          : ~/.cargo/bin/cargo — cargo 1.93.0 (083ac5135 2025-12-15)
#   rustup         : ~/.cargo/bin/rustup — rustup 1.28.2 (e4f3ad6f8 2025-04-28)
#   rustup targets : armv7-unknown-linux-musleabihf (user-space), x86_64-unknown-linux-gnu
#   rust-lld       : $(rustc --print sysroot)/lib/rustlib/x86_64-unknown-linux-gnu/bin/rust-lld
#   clang-19       : /usr/bin/clang-19 — Debian clang version 19.1.7 (10.1+build1)
#   llvm-objdump-19: /usr/bin/llvm-objdump-19 — Debian LLVM version 19.1.7
#   qemu-arm       : ~/.local/opt/qemu-user/usr/bin/qemu-arm (symlinked at ~/.local/bin/qemu-arm;
#                    extracted user-space from Debian qemu-user 1:11.1.4+ds-1 via
#                    scripts/bootstrap_qemu.sh, no sudo) — qemu-arm 11.1.4
#   Not required   : arm-linux-gnueabihf-*, qemu-system-arm, system libunicorn, Python unicorn/capstone
#                    (absent on reference host; static musl links via bundled rust-lld).
#
# Note on stable Rust 1.93 32-bit ARM NEON:
#   `cfg(target_feature = "neon")` is not exposed on stable rustc for `target_arch = "arm"`, so
#   `gr-af-vision` gates its NEON `core::arch::asm!` backend on `feature = "neon"` (default),
#   emits `.fpu neon-vfpv4`, and clobbers `d0..d15` explicitly so LLVM saves/restores AAPCS-VFP
#   callee-saved `d8..d15`. Stage 5 verifies both `backend == "armv7-neon"` and the actual NEON
#   opcodes + `vpush` prologues in the compiled static ELF.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

export PATH="${HOME}/.local/bin:${PATH}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
ARM_TARGET="armv7-unknown-linux-musleabihf"
FW_DIR="${GR_FW_VERIFY_DIR:-/tmp/ricoh_gr_fw/unpacked}"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/gr_verify.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

TARGET_DIR="$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"

echo "=== [0/7] Toolchain ==="
"${ROOT_DIR}/scripts/bootstrap_qemu.sh" --check
QEMU_ARM="${QEMU_ARM:-$(command -v qemu-arm)}"
OBJDUMP="${OBJDUMP:-$(command -v llvm-objdump-19 || command -v llvm-objdump)}"
echo "rustc    : $(rustc --version)"
echo "cargo    : $(cargo --version)"
echo "objdump  : $("${OBJDUMP}" --version | head -n 1) (${OBJDUMP})"
echo "jobs     : ${CARGO_BUILD_JOBS} | target_dir: ${TARGET_DIR}"

echo "=== [1/7] cargo fmt --check ==="
cargo fmt --all -- --check

echo "=== [2/7] cargo clippy (host + ${ARM_TARGET}) & no_std checks ==="
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p gr-af-vision -p gr-core3-qemu --target "${ARM_TARGET}" --all-targets -- -D warnings
cargo clippy -p gr-fw --no-default-features -- -D warnings
cargo clippy -p gr-af-core --no-default-features -- -D warnings
cargo clippy -p gr-af-core --no-default-features --target "${ARM_TARGET}" -- -D warnings

echo "=== [3/7] cargo test --workspace (GR_FW_DIR unset) ==="
env -u GR_FW_DIR cargo test --workspace

echo "=== [4/7] cargo test --workspace (GR_FW_DIR=${FW_DIR}) ==="
if [[ ! -d "${FW_DIR}" ]]; then
  echo "ERROR: expected stock firmware directory ${FW_DIR} (override via GR_FW_VERIFY_DIR)" >&2
  exit 1
fi
GR_FW_DIR="${FW_DIR}" cargo test --workspace -- --nocapture 2>&1 | tee "${TMP_DIR}/fw_test.log"
grep -q "VERIFIED: GR3 " "${TMP_DIR}/fw_test.log"

echo "=== [5/7] Core 3 ARMv7-A Cortex-A7 NEON + HTTP Range/206 parity ==="
cargo test -p gr-af-vision -p gr-core3-qemu --target "${ARM_TARGET}"
cargo test --release -p gr-af-vision --target "${ARM_TARGET}"
cargo build --release -p gr-core3-qemu --bin gr-core3-parity
cargo build --release -p gr-core3-qemu --target "${ARM_TARGET}" --bin gr-core3-parity

HOST_BIN="${TARGET_DIR}/release/gr-core3-parity"
ARM_BIN="${TARGET_DIR}/${ARM_TARGET}/release/gr-core3-parity"
file "${ARM_BIN}"
"${HOST_BIN}" > "${TMP_DIR}/parity_x86.json"
"${QEMU_ARM}" -cpu cortex-a7 "${ARM_BIN}" > "${TMP_DIR}/parity_arm.json"

"${OBJDUMP}" -d --mcpu=cortex-a7 --mattr=+neon,+vfp4 --demangle "${ARM_BIN}" > "${TMP_DIR}/arm.dis"

python3 - "${TMP_DIR}/parity_x86.json" "${TMP_DIR}/parity_arm.json" "${TMP_DIR}/arm.dis" <<'PY'
import json, re, sys

x86 = json.load(open(sys.argv[1]))
arm = json.load(open(sys.argv[2]))
dis = open(sys.argv[3]).read()

assert x86["arch"] == "x86_64" and x86["backend"] == "scalar-ref", x86
assert arm["arch"] == "arm" and arm["backend"] == "armv7-neon", arm
assert x86["payload_sha256"] == arm["payload_sha256"], (
    f"SHA mismatch: x86={x86['payload_sha256']} arm={arm['payload_sha256']}"
)
assert x86["payload"] == arm["payload"], "payload JSON diverged"
assert all(v["matched_local_scalar"] for v in arm["payload"]["conv_vectors"])

required_ops = [
    "vmull.s8", "vmlal.s8", "vpadal.s16", "vaddw.s16", "vpadd.i32",
    "vqrdmulh.s32", "vrshl.s32", "vqadd.s32", "vqmovn.s32", "vqmovn.s16",
    "vmax.s8", "vmin.s8",
]
counts = {}
for op in required_ops:
    c = len(re.findall(r"\b" + re.escape(op) + r"\b", dis))
    assert c > 0, f"missing expected NEON opcode {op}"
    counts[op] = c

for forbidden in ("sdot", "vsdot", "udot", "vudot"):
    c = len(re.findall(r"\t" + forbidden + r"\b", dis))
    assert c == 0, f"unexpected ARMv8.2+ opcode {forbidden} (count={c})"

for fn in ("dwconv3x3_chw8_row_neon", "pwconv1x1_gemv_4xk_neon", "requantize_x8_neon"):
    m = re.search(rf"^[0-9a-f]+ <gr_af_vision::q7x8::{fn}::[^>]+>:\n((?:.*\n){{1,4}})", dis, re.M)
    assert m is not None, f"missing symbol {fn}"
    assert "vpush\t{d8" in m.group(1), f"{fn} missing AAPCS-VFP vpush for d8+: {m.group(1)}"

print(
    f"PARITY OK: {len(arm['payload']['conv_vectors'])} conv vectors + "
    f"{len(arm['payload']['range_cases'])} Range cases | "
    f"x86_64/scalar-ref == arm/armv7-neon | sha256={arm['payload_sha256']}"
)
print("NEON opcodes:", " ".join(f"{k}={v}" for k, v in counts.items()))
print("AAPCS-VFP prologues: vpush {d8..} verified in all 3 NEON kernels; 0 ARMv8.2 dotprod ops")
PY

echo "=== [6/7] 14-regime AF benchmark via gr-sim (14,000 holdout/camera, <5s, byte-identical) ==="
cargo build --release -p gr-sim-eval --bin gr-sim
BENCH_BIN="${TARGET_DIR}/release/gr-sim"
python3 - "${BENCH_BIN}" "${TMP_DIR}/bench1.json" "${TMP_DIR}/bench2.json" <<'PY'
import json, subprocess, sys, time

bench, out1, out2 = sys.argv[1], sys.argv[2], sys.argv[3]
t0 = time.monotonic()
subprocess.run([bench, "--holdout-trials", "14000", "--json-out", out1], check=True)
dt = time.monotonic() - t0
assert dt < 5.0, f"benchmark exceeded 5.0s budget: {dt:.3f}s"

subprocess.run(
    [bench, "--holdout-trials", "14000", "--json-out", out2],
    check=True,
    stdout=subprocess.DEVNULL,
)
b1 = open(out1, "rb").read()
b2 = open(out2, "rb").read()
assert b1 == b2, "gr-sim JSON output is not byte-identical across runs"

data = json.loads(b1)
max_pps_caps = {"kb588": 2000, "kb609": 1500, "kb636": 2500}
for m in data["models"]:
    key = m["model"].lower()
    cap = max_pps_caps[key]
    for label, sc in [
        ("stock", m["stock_holdout"]),
        ("cand_default", m["candidate_default_holdout"]),
        ("cand_tuned", m["hill_climb"]["holdout_scorecard"]),
    ]:
        assert sc["trials"] == 14000
        assert sc["safety_violations"] == 0, f"{key} {label} safety violation"
        assert sc["clamped_cmds"] == 0, f"{key} {label} clamped_cmds={sc['clamped_cmds']}"
        assert sc["max_applied_pps"] <= cap, f"{key} {label} pps {sc['max_applied_pps']} > {cap}"

print(f"BENCH OK: wall={dt:.3f}s (<5.0s), byte-identical JSON ({len(b1)} bytes), 0 safety violations, 0 clamped cmds")
PY

echo "=== [7/7] Zero-proprietary-bytes, isolation & hygiene check ==="
python3 "${ROOT_DIR}/scripts/check_clean.py" "${ROOT_DIR}"

echo "=== ALL 7 VERIFICATION STAGES PASSED ==="
