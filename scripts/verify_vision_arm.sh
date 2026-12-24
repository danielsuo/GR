#!/usr/bin/env bash
# Deterministic ARMv7-A Cortex-A7 NEON parity, ISA audit, and <=15 ms @ 600 MHz
# analytical budget gate for PersonHead-Nano v1 on the real self-trained .q7
# weights (shared by scripts/verify.sh and .github/workflows/ci.yml).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

export PATH="${HOME}/.local/bin:${PATH}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
ARM_TARGET="armv7-unknown-linux-musleabihf"
QEMU_ARM="${QEMU_ARM:-$(command -v qemu-arm)}"
OBJDUMP="${OBJDUMP:-$(command -v llvm-objdump-19 || command -v llvm-objdump)}"
WEIGHTS_Q7="${GR_WEIGHTS:-${ROOT_DIR}/af/vision/weights/person_head_nano_v1.q7}"
DATA_DIR="${GR_VERIFY_DATA_DIR:-${ROOT_DIR}/data}"
TARGET_DIR="$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/gr_vision_arm.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

test -f "${WEIGHTS_Q7}" || { echo "FAIL: missing weights ${WEIGHTS_Q7}" >&2; exit 1; }

cargo build --release -p gr-core3-qemu --bin gr-core3-vision
cargo build --release -p gr-core3-qemu --target "${ARM_TARGET}" --bin gr-core3-vision

HOST_BIN="${TARGET_DIR}/release/gr-core3-vision"
ARM_BIN="${TARGET_DIR}/${ARM_TARGET}/release/gr-core3-vision"
FILE_INFO="$(file "${ARM_BIN}")"
echo "${FILE_INFO}" >&2
grep -q "statically linked" <<<"${FILE_INFO}"

# `infer` must fail closed when neither --weights nor --synthetic-seed is passed.
if "${HOST_BIN}" infer >/dev/null 2>&1; then
  echo "FAIL: gr-core3-vision infer succeeded without --weights or --synthetic-seed" >&2
  exit 1
fi

PARITY_IMGS=()
EXPECT_REAL=0
if [[ -d "${DATA_DIR}/cache/human" ]]; then
  python3 -B - "${DATA_DIR}" "${TMP_DIR}/parity_imgs.txt" <<'PY'
import json, sys
from pathlib import Path
data = Path(sys.argv[1])
m = json.loads((data / "manifest.json").read_text("utf-8"))
imgs = [str(data / s["image_path"]) for s in m["human_scenes"] if s["split"] in ("train", "val")]
assert len(imgs) == 40, len(imgs)
Path(sys.argv[2]).write_text("\n".join(imgs) + "\n", encoding="utf-8")
PY
  mapfile -t PARITY_IMGS < "${TMP_DIR}/parity_imgs.txt"
  EXPECT_REAL=40
fi

"${HOST_BIN}" --weights "${WEIGHTS_Q7}" parity --json-out "${TMP_DIR}/vision_x86.json" "${PARITY_IMGS[@]}"
"${QEMU_ARM}" -cpu cortex-a7 "${ARM_BIN}" --weights "${WEIGHTS_Q7}" parity --json-out "${TMP_DIR}/vision_arm.json" "${PARITY_IMGS[@]}"

python3 -B - \
  "${TMP_DIR}/vision_x86.json" \
  "${TMP_DIR}/vision_arm.json" \
  "${ROOT_DIR}/train/weights_meta.json" \
  "${ROOT_DIR}/af/vision/weights/weights_meta.json" \
  "${ROOT_DIR}/train/thresholds.json" \
  "${WEIGHTS_Q7}" \
  "${EXPECT_REAL}" <<'PY'
import hashlib, json, sys
from pathlib import Path

x86 = json.load(open(sys.argv[1]))
arm = json.load(open(sys.argv[2]))
export_meta = json.load(open(sys.argv[3]))
prov_meta = json.load(open(sys.argv[4]))
thr = json.load(open(sys.argv[5]))
q7_bytes = Path(sys.argv[6]).read_bytes()
expect_real = int(sys.argv[7])

q7_sha = hashlib.sha256(q7_bytes).hexdigest()
assert q7_bytes.startswith(b"GRPHQ7\x00\x01"), "bad GRPHQ7 magic"
assert len(q7_bytes) == export_meta["q7_file_bytes"] == prov_meta["byte_len"] <= 131072
assert q7_sha == export_meta["weights_sha256"] == prov_meta["sha256"] == thr["weights_sha256"]
assert prov_meta["self_trained_from_scratch"] is True
assert prov_meta["third_party_pretrained_weights"] is False
assert thr["holdout_scenes_touched"] == 0

assert x86["arch"] == "x86_64" and x86["backend"] == "scalar-ref", (x86["arch"], x86["backend"])
assert arm["arch"] == "arm" and arm["backend"] == "armv7-neon", (arm["arch"], arm["backend"])
assert arm["payload"]["weights_sha256"] == q7_sha
assert arm["payload"]["luts_sha256"] == export_meta["luts_sha256"] == prov_meta["luts_sha256"]
assert arm["payload"]["person_score_thr_q16"] == thr["person_thr_q16"]
assert arm["payload"]["head_score_thr_q16"] == thr["head_thr_q16"]
assert arm["payload"]["nms_iou_thr_q16"] == thr["nms_thr_q16"]
assert x86["payload_sha256"] == arm["payload_sha256"], (
    f"payload SHA mismatch: x86={x86['payload_sha256']} arm={arm['payload_sha256']}"
)
assert x86["payload"] == arm["payload"], "payload JSON diverged"

n_syn = 0
n_real = 0
n_dets = 0
for c in arm["payload"]["cases"]:
    assert c["matched_local_scalar_tensors"], f"tensor mismatch: {c['name']}"
    assert c["matched_local_scalar_detections"], f"det mismatch: {c['name']}"
    if c["kind"] == "synthetic":
        n_syn += 1
        exp = export_meta["python_int8_golden_head_sha256"][c["name"]]
        assert c["head_sha256"] == exp, f"Python INT8 golden mismatch on {c['name']}"
    else:
        n_real += 1
        n_dets += len(c["detections"])
assert n_syn == 4 and n_real == expect_real, (n_syn, n_real, expect_real)
print(
    f"PERSONHEAD Q7 PARITY OK: {n_syn} synthetic (Python==Rust==NEON) + {n_real} real images "
    f"({(n_syn + n_real) * 38} tensors, {n_dets} dets), "
    f"weights_sha256={q7_sha[:16]}..., payload_sha256={arm['payload_sha256']}"
)
PY

python3 -B "${ROOT_DIR}/scripts/count_arm_insns.py" \
  --elf "${ARM_BIN}" \
  --qemu "${QEMU_ARM}" \
  --objdump "${OBJDUMP}" \
  --weights "${WEIGHTS_Q7}" \
  --json-out "${TMP_DIR}/insns.json" > /dev/null
"${QEMU_ARM}" -cpu cortex-a7 "${ARM_BIN}" --weights "${WEIGHTS_Q7}" profile --iters 10 --json-out "${TMP_DIR}/profile.json"

python3 -B - "${TMP_DIR}/profile.json" "${TMP_DIR}/insns.json" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
ins = json.load(open(sys.argv[2]))
assert p["total_param_and_lut_bytes"] <= 120 * 1024, p["total_param_and_lut_bytes"]
assert p["q7_file_bytes"] + p["lut_bytes"] <= 120 * 1024, p["q7_file_bytes"]
assert p["peak_ram_with_input_and_heads_bytes"] <= 160 * 1024, p["peak_ram_with_input_and_heads_bytes"]
assert p["analytical_q7x8_ms_600mhz"] <= 15.0, p["analytical_q7x8_ms_600mhz"]
assert p["analytical_q7x8_padded_stem_ms_600mhz"] <= 15.0, p["analytical_q7x8_padded_stem_ms_600mhz"]
dyn = ins["dynamic_single_frame_qemu"]
expected_neon_macs = p["stem_padded_macs"] + p["dw3_macs"] + p["pw1_macs"]
assert dyn["neon_s8_macs_executed"] == expected_neon_macs, (
    f"NEON MAC mismatch: {dyn['neon_s8_macs_executed']} != {expected_neon_macs}"
)
assert dyn["instructions"]["fp_f32_f64"] == 0
assert ins["static_isa"]["forbidden_armv8_total"] == 0
print(
    f"PERSONHEAD BUDGET & ISA OK: macs={p['total_macs']} (neon_exec={dyn['neon_s8_macs_executed']}), "
    f"q7={p['q7_file_bytes']} B, weights+LUT={p['total_param_and_lut_bytes']} B "
    f"({p['total_param_and_lut_bytes']/1024:.2f} KiB <= 120 KiB), "
    f"arena={p['arena_bytes']} B (total_ram={p['peak_ram_with_input_and_heads_bytes']} B <= 160 KiB), "
    f"dyn_insns={dyn['instructions']['total']} ({dyn['macs_per_dynamic_insn']} MAC/insn, 0 FP, 0 ARMv8), "
    f"analytical_600MHz={p['analytical_q7x8_ms_600mhz']} ms "
    f"(padded {p['analytical_q7x8_padded_stem_ms_600mhz']} ms <= 15 ms), "
    f"analytical_800MHz={p['analytical_q7x8_ms_800mhz']} ms"
)
PY
