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

if [[ -d "${HOME}/.linuxbrew/bin" ]]; then
  export PATH="${HOME}/.linuxbrew/bin:${PATH}"
fi
export PATH="${HOME}/.local/bin:${PATH}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
ARM_TARGET="armv7-unknown-linux-musleabihf"
FW_DIR="${GR_FW_VERIFY_DIR:-/tmp/ricoh_gr_fw/unpacked}"
DATA_DIR="${GR_VERIFY_DATA_DIR:-${ROOT_DIR}/data}"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/gr_verify.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

TARGET_DIR="$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"

echo "=== [0/8] Toolchain ==="
"${ROOT_DIR}/scripts/bootstrap_qemu.sh" --check
QEMU_ARM="${QEMU_ARM:-$(command -v qemu-arm)}"
OBJDUMP="${OBJDUMP:-$(command -v llvm-objdump-19 || command -v llvm-objdump)}"
echo "rustc    : $(rustc --version)"
echo "cargo    : $(cargo --version)"
echo "objdump  : $("${OBJDUMP}" --version | head -n 1) (${OBJDUMP})"
echo "jobs     : ${CARGO_BUILD_JOBS} | target_dir: ${TARGET_DIR}"

echo "=== [1/8] cargo fmt --check ==="
cargo fmt --all -- --check

echo "=== [2/8] cargo clippy (host + ${ARM_TARGET}) & no_std checks ==="
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p gr-af-vision -p gr-core3-qemu --target "${ARM_TARGET}" --all-targets -- -D warnings
cargo clippy -p gr-fw --no-default-features -- -D warnings
cargo clippy -p gr-af-core --no-default-features -- -D warnings
cargo clippy -p gr-af-core --no-default-features --features embedded-abi -- -D warnings
cargo clippy -p gr-af-core --all-features -- -D warnings
cargo clippy -p gr-af-core --no-default-features --target "${ARM_TARGET}" -- -D warnings
cargo clippy -p gr-af-core --no-default-features --features embedded-abi --target "${ARM_TARGET}" -- -D warnings
cargo clippy -p gr-af-vision --no-default-features -- -D warnings
cargo clippy -p gr-af-vision --no-default-features --features neon --target "${ARM_TARGET}" -- -D warnings
cargo clippy -p gr-af-vision --no-default-features --features alloc,neon --target "${ARM_TARGET}" -- -D warnings
PYTHONPYCACHEPREFIX="${TMP_DIR}/pycache" python3 -m py_compile train/*.py scripts/*.py af/scripts/*.py

echo "=== [3/8] cargo test --workspace & hermetic Unicorn/C++17-cave selftest (GR_FW_DIR unset) ==="
python3 -B "${ROOT_DIR}/scripts/train_phase_conf_mlp.py" --check
python3 -B "${ROOT_DIR}/af/scripts/test_pipeline_smoke.py"
env -u GR_FW_DIR cargo test --workspace
env -u GR_FW_DIR cargo run -p gr-sim-cpu-rtos --bin gr-rtos-emu -- selftest --json > "${TMP_DIR}/rtos_hermetic.json"
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["all_passed"] and d["hermetic_unicorn_neon_cpp_cave_ok"] and d["firmware_checks"] is None, d' "${TMP_DIR}/rtos_hermetic.json"

echo "=== [4/8] cargo test --workspace & real-firmware Unicorn A7RTOS + C++17 cave proofs (GR_FW_DIR=${FW_DIR}) ==="
if [[ ! -d "${FW_DIR}" ]]; then
  echo "ERROR: expected stock firmware directory ${FW_DIR} (override via GR_FW_VERIFY_DIR)" >&2
  exit 1
fi
GR_FW_DIR="${FW_DIR}" cargo test --workspace -- --nocapture 2>&1 | tee "${TMP_DIR}/fw_test.log"
grep -q "VERIFIED: GR3 " "${TMP_DIR}/fw_test.log"
cargo run --release -p gr-sim-cpu-rtos --bin gr-rtos-emu -- selftest --fw-dir "${FW_DIR}" --json > "${TMP_DIR}/rtos_fw.json"
cargo run --release -p gr-sim-cpu-rtos --bin gr-rtos-emu -- diff --fw-dir "${FW_DIR}" --suite all --out "${TMP_DIR}/rtos_diff.json"
cargo run --release -p gr-sim-cpu-rtos --bin gr-rtos-emu -- bench-rgbd --fw-dir "${FW_DIR}" --fixture-only --out "${TMP_DIR}/rtos_rgbd_smoke.json" > /dev/null
python3 - "${TMP_DIR}/rtos_fw.json" "${TMP_DIR}/rtos_diff.json" "${TMP_DIR}/rtos_rgbd_smoke.json" <<'PY'
import json, sys
fw, diff, sm = [json.load(open(p)) for p in sys.argv[1:4]]
assert fw["all_passed"] and fw["firmware_checks"]["diff_suites_passed"] == 3 and fw["firmware_checks"]["stock_functions_verified"] >= 8
assert diff["all_passed"] and len(diff["suites"]) == 3
assert sm["all_passthrough_bit_identical"] and sm["disk_firmware_untouched"]
assert sm["total_abi_safety_violations"] == 0 and sm["total_motor_safety_violations"] == 0
assert sm["weights_holdout_scenes_used"] == 0 and len(sm["bodies"]) == 3
print("UNICORN A7RTOS OK: 3 firmwares selftest + 3 C++17/NEON cave diff suites + 2D fixture coupled smoke, 0 violations")
PY

echo "=== [5/8] ARMv7-A Cortex-A7 NEON + HTTP Range/206 parity ==="
cargo test -p gr-af-vision -p gr-core3-qemu --target "${ARM_TARGET}"
cargo test --release -p gr-af-vision --target "${ARM_TARGET}"
cargo build --release -p gr-core3-qemu --bin gr-core3-parity
cargo build --release -p gr-core3-qemu --target "${ARM_TARGET}" --bin gr-core3-parity

HOST_BIN="${TARGET_DIR}/release/gr-core3-parity"
ARM_BIN="${TARGET_DIR}/${ARM_TARGET}/release/gr-core3-parity"
file "${ARM_BIN}"
"${HOST_BIN}" > "${TMP_DIR}/parity_x86.json"
"${QEMU_ARM}" -cpu cortex-a7 "${ARM_BIN}" > "${TMP_DIR}/parity_arm.json"
"${ROOT_DIR}/scripts/verify_gr4_cave_arm.sh" --json-out "${TMP_DIR}/gr4_cave_arm.json"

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
    m = re.search(rf"^[0-9a-f]+ <gr_af_vision::q7x8::{fn}(?:::[^>]+)?>:\n((?:.*\n){{1,4}})", dis, re.M)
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

GR_VERIFY_DATA_DIR="${DATA_DIR}" QEMU_ARM="${QEMU_ARM}" OBJDUMP="${OBJDUMP}" \
  "${ROOT_DIR}/scripts/verify_vision_arm.sh"
QEMU_ARM="${QEMU_ARM}" OBJDUMP="${OBJDUMP}" \
  "${ROOT_DIR}/scripts/verify_afnn_neon_arm.sh" --json-out "${TMP_DIR}/afnn_neon_arm.json"

echo "=== [6/8] 14-regime AF benchmark via gr-sim (14,000 holdout/camera, <5s, byte-identical) ==="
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

echo "=== [7/8] Dataset integrity, leakage gate, 2D RGB-D & closed-loop vision->AF benchmark ==="
python3 -B "${ROOT_DIR}/data/fetch_and_verify.py" --fixture-only --cache-dir /nonexistent
PROV_DIR="${GR_PROVENANCE_DIR:-${DATA_DIR}/cache/models/provenance}"
if [[ -d "${PROV_DIR}" ]]; then
  python3 -B "${ROOT_DIR}/train/leakage.py" \
    --bench-manifest "${ROOT_DIR}/data/manifest.json" \
    --train-tsv-dir "${PROV_DIR}" \
    --self-test \
    --json-out "${TMP_DIR}/leak.json"
  python3 -B - "${TMP_DIR}/leak.json" "${ROOT_DIR}/train/leakage_report.json" "${ROOT_DIR}/data/manifest.json" <<'PY'
import hashlib, json, sys
got = json.load(open(sys.argv[1]))
pin = json.load(open(sys.argv[2]))
live_sha = hashlib.sha256(open(sys.argv[3], "rb").read()).hexdigest()
assert got["blocklist"]["manifest_sha256"] == live_sha, "leakage report did not hash live data/manifest.json"
# train/leakage_report.json retains the training-time manifest_sha256 (before
# metadata-only layout_note / ci_fixture / https URL updates); verify the
# split_lock_sha256 and every blocklist count remain strictly identical.
got_bl = {k: v for k, v in got["blocklist"].items() if k != "manifest_sha256"}
pin_bl = {k: v for k, v in pin["blocklist"].items() if k != "manifest_sha256"}
assert got_bl == pin_bl, f"blocklist drifted vs train/leakage_report.json: {got_bl} != {pin_bl}"
assert got["tsv_check"] == pin["tsv_check"], "provenance TSVs drifted vs train/leakage_report.json"
assert got["tsv_check"]["overlaps"] == 0
print(
    f"PROVENANCE PIN OK: {got['tsv_check']['checked_records']} records, "
    f"{got['tsv_check']['shard_count']} shards, 0 overlaps "
    f"(split_lock={got_bl['split_lock_sha256'][:16]}..., manifest={live_sha[:16]}...)"
)
PY
else
  python3 -B "${ROOT_DIR}/train/leakage.py" --bench-manifest "${ROOT_DIR}/data/manifest.json" --self-test
fi
python3 -B - "${BENCH_BIN}" "${ROOT_DIR}" "${TMP_DIR}" "${DATA_DIR}" <<'PY'
import json, os, subprocess, sys, time

bench, root, tmp, data_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
max_pps_caps = {"kb588": 2000, "kb609": 1500, "kb636": 2500}

def check_sc(key, label, sc, expected_trials):
    assert sc["trials"] == expected_trials, f"{key} {label} trials={sc['trials']} != {expected_trials}"
    assert sc["safety_violations"] == 0, f"{key} {label} safety violation"
    assert sc["clamped_cmds"] == 0, f"{key} {label} clamped_cmds={sc['clamped_cmds']}"
    assert sc["max_applied_pps"] <= max_pps_caps[key], f"{key} {label} pps {sc['max_applied_pps']}"

s1, s2 = os.path.join(tmp, "rgbd_smoke1.json"), os.path.join(tmp, "rgbd_smoke2.json")
subprocess.run([bench, "rgbd", "--fixture-only", "--json-out", s1], check=True)
subprocess.run([bench, "rgbd", "--fixture-only", "--json-out", s2], check=True, stdout=subprocess.DEVNULL)
b1, b2 = open(s1, "rb").read(), open(s2, "rb").read()
assert b1 == b2, "gr-sim rgbd --fixture-only JSON is not byte-identical"
smoke = json.loads(b1)
for body in smoke["bodies"]:
    k = body["model"].lower()
    check_sc(k, "smoke_stock", body["stock"], 6)
    check_sc(k, "smoke_cand", body["candidate"], 6)
print(f"RGBD FIXTURE SMOKE OK: byte-identical ({len(b1)} bytes), 3 bodies x 6 EV, 0 violations")

v1, v2 = os.path.join(tmp, "vaf_smoke1.json"), os.path.join(tmp, "vaf_smoke2.json")
subprocess.run([bench, "vision-af", "--fixture-only", "--json-out", v1], check=True)
subprocess.run([bench, "vision-af", "--fixture-only", "--json-out", v2], check=True, stdout=subprocess.DEVNULL)
vb1, vb2 = open(v1, "rb").read(), open(v2, "rb").read()
assert vb1 == vb2, "gr-sim vision-af --fixture-only JSON is not byte-identical"
vsmoke = json.loads(vb1)
assert not vsmoke["fixture_triggered"], "non-human smoke fixture triggered PersonHead-Nano"
for body in vsmoke["bodies"]:
    k = body["model"].lower()
    check_sc(k, "vaf_fx", body["fixture_candidate"], 2)
    check_sc(k, "vaf_syn_center", body["synthetic_center_candidate"], 2)
    check_sc(k, "vaf_syn_hinted", body["synthetic_hinted_candidate"], 2)
    assert (
        body["synthetic_hinted_candidate"]["crit_coc"]["locked_hit_rate_1_0_coc"]
        > body["synthetic_center_candidate"]["crit_coc"]["locked_hit_rate_1_0_coc"]
    ), f"{k}: hinted did not beat center on synthetic off-center subject"
print(f"VISION-AF FIXTURE SMOKE OK: byte-identical ({len(vb1)} bytes), 3 bodies x 2 EV, 0 violations")

cache_dir = os.path.join(data_dir, "cache")
cache_rgbd = os.path.join(cache_dir, "rgbd")
if os.path.isdir(cache_rgbd):
    subprocess.run(
        [
            sys.executable,
            "-B",
            os.path.join(root, "data", "fetch_and_verify.py"),
            "--verify-only",
            "--cache-dir",
            cache_dir,
        ],
        check=True,
    )
    iters = os.environ.get("GR_RGBD_VERIFY_ITERS", "0")
    out = os.path.join(tmp, "rgbd_full.json")
    t0 = time.monotonic()
    subprocess.run(
        [
            bench,
            "rgbd",
            "--data-dir",
            data_dir,
            "--hill-climb-iters",
            iters,
            "--threads",
            "4",
            "--json-out",
            out,
        ],
        check=True,
    )
    dt = time.monotonic() - t0
    rep = json.loads(open(out, "rb").read())
    assert len(rep["models"]) == 3
    for m in rep["models"]:
        k = m["model"].lower()
        assert m["stock_train"]["scenes"] == 45
        assert m["stock_val"]["scenes"] == 30
        ho = m["holdout"]
        assert ho is not None and ho["stock"]["scenes"] == 75
        assert len(ho["stock"]["per_regime"]) == 15
        assert len(ho["candidate_selected"]["per_regime"]) == 15
        for label, sc in [
            ("stock_tr", m["stock_train"]["overall"]),
            ("cand_tr", m["hill_climb"]["selected_train"]["overall"]),
        ]:
            check_sc(k, label, sc, 270)
        for label, sc in [
            ("stock_va", m["stock_val"]["overall"]),
            ("cand_va", m["hill_climb"]["selected_val"]["overall"]),
        ]:
            check_sc(k, label, sc, 180)
        for label, sc in [
            ("stock_ho", ho["stock"]["overall"]),
            ("cand_def_ho", ho["candidate_default"]["overall"]),
            ("cand_sel_ho", ho["candidate_selected"]["overall"]),
        ]:
            check_sc(k, label, sc, 450)
    print(f"RGBD FULL 150-SCENE OK: wall={dt:.3f}s (iters={iters}), 3 bodies x 45/30/75 x 6 EV, 15 regimes, 0 violations")
    cache_human = os.path.join(cache_dir, "human")
    if os.path.isdir(cache_human):
        vout = os.path.join(tmp, "vision_af_full.json")
        tv0 = time.monotonic()
        subprocess.run(
            [bench, "vision-af", "--data-dir", data_dir, "--threads", "4", "--json-out", vout],
            check=True,
        )
        vdt = time.monotonic() - tv0
        vrep = json.loads(open(vout, "rb").read())
        for sp_key in ("human_train_val", "human_locked_holdout"):
            sp = vrep[sp_key]
            assert sp["anchors"]["scenes"] == 40
            for b in sp["bodies"]:
                k = b["model"].lower()
                for mkey in ("center_stock", "center_candidate", "vision_candidate"):
                    check_sc(k, f"{sp_key}_{mkey}", b[mkey]["overall"], 240)
        nh_ho = vrep["rgbd_non_human_locked_holdout"]
        assert nh_ho["scenes"] == 75
        assert nh_ho["trigger_rate"] <= 0.10, f"non-human holdout trigger_rate={nh_ho['trigger_rate']}"
        for b in nh_ho["bodies"]:
            k = b["model"].lower()
            check_sc(k, "nh_no_hint", b["candidate_no_hint"], 450)
            check_sc(k, "nh_with_hint", b["candidate_with_hint"], 450)
        print(
            f"VISION-AF FULL OK: wall={vdt:.3f}s, 40+40 human, "
            f"non-human holdout FP={nh_ho['triggered_scenes']}/75 ({nh_ho['trigger_rate']*100:.1f}% <= 10%), 0 violations"
        )
else:
    print("RGBD FULL 150-SCENE SKIPPED: data/cache/rgbd not present (offline fixture-only mode)")
PY

echo "=== [8/8] Zero-proprietary-bytes, isolation & hygiene check ==="
python3 "${ROOT_DIR}/scripts/check_clean.py" "${ROOT_DIR}"

echo "=== ALL 8 VERIFICATION STAGES PASSED ==="
