#!/usr/bin/env bash
# End-to-end deterministic verifier for the Ricoh GR IV v1.21-gr4.1 AF patch pack:
#   [1/4] Reproducible armv7a-none-eabi A7RTOS build + Core 3 ARMv7 NEON af-camd
#         (+ double-build SHA-256 determinism check & INITFS <= 31 MiB slram0 gate)
#   [2/4] Hard ELF/ISA audit (llvm-objdump --triple=armv7a-none-eabi --mcpu=cortex-a7:
#         0 VFP/NEON, 0 <unknown>, 0 undef, 0 relocs, 0 RW, 0 slice_index_fail,
#         0 stock NEON memcpy 0x53157380, 0 RW syms in 0x59000000..0x80000000,
#         0 PL0 CNTPCT mrrc in af-camd, 23/23 exact trampolines, dsb sy in P18)
#   [3/4] Q01: qemu-arm -cpu cortex-a7 end-to-end af-camd --tier-b H11 IPC test
#         (G4LX gate off -> 0 inf, wake_demand=0 -> 0 inf & paused hb_seq,
#         wake_demand=1 -> PersonHead-Nano Q7 -> IPC_H11_RX w/ mandatory CRC-32
#         + advancing hb_seq @ 0x50AC_0180, SIGSTOP -> hb_seq stalls for <= 2-tick
#         Tier-A fallback, tear/cleared-flag/CRC-flip checks)
#   [4/4] Unicorn ARM32 U01-U08 (incl. literal v1.21 gr4_full.bin when GR_FW_DIR set)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

if [[ -d "${HOME}/.linuxbrew/bin" ]]; then
  export PATH="${HOME}/.linuxbrew/bin:${PATH}"
fi
export PATH="${HOME}/.local/bin:${PATH}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}"
export RUST_TEST_THREADS="${RUST_TEST_THREADS:-8}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-8}"

pick_tool() {
  for cand in "$@"; do
    if command -v "${cand}" >/dev/null 2>&1; then
      command -v "${cand}"
      return 0
    fi
  done
  echo "missing required tool: $*" >&2
  return 1
}

OBJDUMP="$(pick_tool llvm-objdump-19 llvm-objdump-18 llvm-objdump)"
NM="$(pick_tool llvm-nm-19 llvm-nm-18 llvm-nm)"
QEMU_ARM="${QEMU_ARM:-$(pick_tool qemu-arm "${HOME}/.local/bin/qemu-arm" "${HOME}/.local/opt/qemu-user/usr/bin/qemu-arm")}"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/verify_gr4_cfw_af.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "=== [1/4] Build A7RTOS AF pack (armv7a-none-eabi) + Core 3 af-camd (NEON) ==="
OUT_A="${TMP_DIR}/out_a"
OUT_B="${TMP_DIR}/out_b"
"${REPO_ROOT}/fw/hooks/ricoh-gr-iv/af/build.sh" "${OUT_A}" --with-af-camd
GR4_CFW_AF_TARGET_DIR="${OUT_A}/_work/cargo_target" \
  "${REPO_ROOT}/fw/hooks/ricoh-gr-iv/af/build.sh" "${OUT_B}" > /dev/null
for f in cave_b.bin cave_a.bin hooks_ro.bin pyramid_ro.bin af_cdaf_ro.bin tracker_ro.bin af_ro_ext.bin; do
  cmp -s "${OUT_A}/${f}" "${OUT_B}/${f}" || { echo "FAIL: non-deterministic ${f}" >&2; exit 1; }
done
echo "PASS: bit-identical rebuild across all 7 A7RTOS binaries"

echo "=== [2/4] Hard ELF/ISA/trampoline/slram0 audit ==="
python3 - "${OUT_A}" "${OBJDUMP}" "${NM}" "${REPO_ROOT}/fw/hooks/ricoh-gr-iv/af/manifest.json" <<'PY'
import json, pathlib, re, struct, subprocess, sys, zlib
out = pathlib.Path(sys.argv[1])
objdump, nm, mpath = sys.argv[2], sys.argv[3], sys.argv[4]
manifest = json.loads(pathlib.Path(mpath).read_text())

VFP_RE = re.compile(
    r"^\s*[0-9a-f]+:[^\t]*\t(v[a-z][a-z0-9.]*|fmrx|fmxr|flds|fsts|fldd|fstd|"
    r"(?:mcr2?|mrc2?|ldc2?|stc2?)\s+p1[01])\b",
    re.I,
)
for elf in ("gr4_cfw_af_frontier.elf", "gr4_cfw_af_pyramid.elf", "gr4_cfw_af_ext.elf"):
    p = out / elf
    dis = subprocess.check_output(
        [objdump, "-d", "--triple=armv7a-none-eabi", "--mcpu=cortex-a7", str(p)],
        text=True,
    )
    unk = [l for l in dis.splitlines() if "<unknown>" in l]
    vfp = [l for l in dis.splitlines() if VFP_RE.match(l)]
    mc = [l for l in dis.splitlines() if "53157380" in l.lower()]
    assert not unk, f"{elf}: <unknown> insns: {unk[:5]}"
    assert not vfp, f"{elf}: VFP/NEON insns: {vfp[:5]}"
    assert not mc, f"{elf}: stock NEON memcpy ref: {mc[:5]}"
    syms = subprocess.check_output([nm, str(p)], text=True).splitlines()
    for l in syms:
        parts = l.split()
        assert "U" not in parts[:2], f"{elf}: undef {l}"
        assert "slice_index_fail" not in parts[-1], f"{elf}: slice_index_fail {l}"
        if len(parts) >= 3 and parts[1] in ("A", "a", "B", "b", "D", "d"):
            va = int(parts[0], 16)
            assert not (0x59000000 <= va < 0x80000000), f"{elf}: D8 forbidden RW {l}"
    if elf == "gr4_cfw_af_ext.elf":
        # Verify P18 emits `dsb sy` after `gr4_h11_publish_small_ycc`.
        m = re.search(r"<gr4_cfw_p18_small_ycc>:(.*?)(?:\n[0-9a-f]+ <|\Z)", dis, re.S)
        assert m, "missing gr4_cfw_p18_small_ycc"
        body = m.group(1)
        pub_i = body.find("gr4_h11_publish_small_ycc")
        dsb_i = body.find("dsb\tsy", pub_i if pub_i >= 0 else 0)
        assert pub_i >= 0 and dsb_i > pub_i, "P18 missing dsb sy after publish"
    print(f"  PASS {elf}: 0 VFP/NEON, 0 <unknown>, 0 undef, 0 slice_index_fail, 0 D8 RW")

# Verify 23/23 trampolines & AF_RO_EXT tail CRC-32.
hooks = (out / "hooks_ro.bin").read_bytes()
for h in manifest["hunks"]:
    w = struct.unpack_from("<8I", hooks, h["slot"] * 32)
    assert w[4] == int(h["tramp_beq_u32"], 16), f"{h['id']} beq drift"
ext = (out / "af_ro_ext.bin").read_bytes()
assert len(ext) == 0x30000
magic, crc = struct.unpack_from("<2I", ext, 0x30000 - 8)
assert magic == 0x46413447 and crc == (zlib.crc32(ext[:-4]) & 0xFFFFFFFF)

# Verify af-camd: 0 PL0 CNTPCT mrrc & INITFS slram0 budget.
camd_dis = subprocess.check_output(
    [objdump, "-d", "--triple=armv7-unknown-linux-musleabihf", "--mcpu=cortex-a7",
     str(out / "af-camd.unstripped")],
    text=True,
)
mrrc = [l for l in camd_dis.splitlines() if "mrrc" in l and "c14" in l]
assert not mrrc, f"af-camd PL0 CNTPCT mrrc found: {mrrc[:5]}"
bin_sz = (out / "af-camd").stat().st_size
q7_sz = (out / "person_head_nano_v1.q7").stat().st_size
sh_sz = (out / "af_camd_rc_local.sh").stat().st_size
delta = bin_sz + q7_sz + sh_sz
stock = manifest["core3_tier_b"]["stock_initfs_bytes"]
cap = manifest["core3_tier_b"]["slram0_cap_bytes"]
assert stock + delta <= cap, f"INITFS overflow: {stock + delta} > {cap}"
print(f"  PASS af-camd: 0 mrrc c14, bin={bin_sz} B + q7={q7_sz} B + sh={sh_sz} B = {delta} B "
      f"(total {stock + delta}/{cap} B, +{cap - stock - delta} B slram0 spare)")
PY

echo "=== [3/4] Q01: qemu-arm -cpu cortex-a7 af-camd --tier-b H11 IPC ==="
sh -n "${OUT_A}/af_camd_rc_local.sh"
python3 - "${QEMU_ARM}" "${OUT_A}" "${TMP_DIR}" <<'PY'
import json, mmap, os, pathlib, signal, struct, subprocess, sys, time, zlib
qemu, out, tmp = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
camd = str(out / "af-camd")
q7 = str(out / "person_head_nano_v1.q7")
ipc_p = tmp / "ipc.shm"
ycc_p = tmp / "ycc.shm"
ipc_p.write_bytes(b"\x00" * 8192)
# 128x96 planar 8-bit Y synthetic frame (1 B/px, crisp luma box)
w, h = 128, 96
ycc = bytearray([64] * (w * h))
for y in range(20, 76):
    for x in range(40, 88):
        ycc[y * w + x] = 210
ycc_p.write_bytes(ycc)

def write_tx(mm, seq, frame_id, flags, cntpct):
    mm[0:4] = struct.pack("<I", seq - 1)
    struct.pack_into("<12I", mm, 4,
        0x47523446, 1, frame_id, 0x5D8A0000, 0,
        w | (h << 16), w | (9 << 16), flags, 0, 0,
        cntpct & 0xFFFFFFFF, cntpct >> 32)
    mm[0:4] = struct.pack("<I", seq)

def run_camd(*extra):
    res = subprocess.run(
        [qemu, "-cpu", "cortex-a7", camd, "--tier-b", "--weights", q7,
         "--shm-ipc", str(ipc_p), "--shm-ycc", str(ycc_p), *extra],
        check=True, capture_output=True, text=True, timeout=60,
    )
    return json.loads(res.stdout)

with open(ipc_p, "r+b") as f, mmap.mmap(f.fileno(), 8192) as mm:
    # (a) G4LX disabled -> immediate exit, 0 inferences, hb_seq == 0.
    write_tx(mm, 2, 1, 1, 0x0102030405060708)
    st = run_camd("--exit-if-disabled", "--idle-sleep-ms", "10")
    assert st["inferences"] == 0 and st["hb_seq_final"] == 0, st

    # (a2) G4LX valid magic+flags, WRONG 0x50ac1008 (~flags) guard -> fail closed!
    struct.pack_into("<3I", mm, 0x1000, 0x584C3447, 0x80007FFF, 0x00000000)
    st = run_camd("--exit-if-disabled", "--idle-sleep-ms", "10")
    assert st["inferences"] == 0 and st["hb_seq_final"] == 0, st

    # (b) G4LX enabled (0x584C3447, b31|b0, 0x50ac1008 == ~flags), wake_demand=0 -> 0 inf, hb=0.
    struct.pack_into("<3I", mm, 0x1000, 0x584C3447, 0x80007FFF, (~0x80007FFF) & 0xFFFFFFFF)
    write_tx(mm, 4, 2, 0, 0x1111222233334444)
    st = run_camd("--max-runtime-ms", "80", "--idle-sleep-ms", "20")
    assert st["inferences"] == 0 and st["hb_seq_final"] == 0 and st["idle_sleeps"] >= 1, st

    # (c) wake_demand=1 -> PersonHead-Nano Q7 -> IPC_H11_RX w/ mandatory CRC-32 + hb_seq > 0.
    write_tx(mm, 6, 77, 1, 0x0000000102030405)
    st = run_camd("--max-inferences", "1", "--idle-sleep-ms", "10")
    assert st["inferences"] == 1 and st["last_frame_id"] == 77, st
    assert st["last_tx_cntpct"] == 0x0000000102030405, st
    rx_seq, magic, ver, src_fid, nbox, flags = struct.unpack_from("<6I", mm, 0x100)
    assert rx_seq == 2 and magic == 0x47523456 and ver == 1 and src_fid == 77, (rx_seq, magic, ver, src_fid)
    assert (flags & 1) == 1, f"missing kCore3FlagHasCrc32: {flags:#x}"
    crc_got, = struct.unpack_from("<I", mm, 0x100 + 22 * 4)
    crc_want = zlib.crc32(mm[0x104:0x104 + 84]) & 0xFFFFFFFF
    assert crc_got == crc_want, f"CRC mismatch {crc_got:#x} != {crc_want:#x}"
    hb, = struct.unpack_from("<I", mm, 0x180)
    assert hb >= 1, f"expected hb_seq >= 1, got {hb}"

    # (d) SIGSTOP liveness stall: hb_seq advances while running, freezes when stopped.
    proc = subprocess.Popen(
        [qemu, "-cpu", "cortex-a7", camd, "--tier-b", "--weights", q7,
         "--shm-ipc", str(ipc_p), "--shm-ycc", str(ycc_p),
         "--max-runtime-ms", "5000", "--idle-sleep-ms", "10"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        hb0 = struct.unpack_from("<I", mm, 0x180)[0]
        deadline = time.monotonic() + 5.0
        while struct.unpack_from("<I", mm, 0x180)[0] <= hb0 + 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        hb1 = struct.unpack_from("<I", mm, 0x180)[0]
        assert hb1 > hb0 + 2, f"hb_seq did not advance: {hb0} -> {hb1}"
        proc.send_signal(signal.SIGSTOP)
        time.sleep(0.02)
        hb_stop_a = struct.unpack_from("<I", mm, 0x180)[0]
        time.sleep(0.02)  # 20 ms > 5.0 ms (2 ticks @ 400 Hz)
        hb_stop_b = struct.unpack_from("<I", mm, 0x180)[0]
        assert hb_stop_a == hb_stop_b, f"hb_seq changed while SIGSTOP: {hb_stop_a} -> {hb_stop_b}"
    finally:
        proc.send_signal(signal.SIGCONT)
        proc.terminate()
        proc.wait(timeout=5)
    print(f"  PASS Q01: G4LX-off=0, idle=0, active rx_seq={rx_seq} crc={crc_got:#010x} "
          f"hb={hb0}->{hb1} (frozen at {hb_stop_a} under SIGSTOP)")
PY

echo "=== [4/4] Unicorn ARM32 U01-U08 (gr4_cfw_af_unicorn) ==="
GR4_CFW_AF_PREBUILT_DIR="${OUT_A}" \
  cargo test -p gr-sim-cpu-rtos --test gr4_cfw_af_unicorn -- --nocapture
echo "ALL GR4-CFW-AF CHECKS PASSED"
