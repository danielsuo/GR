#!/usr/bin/env bash
# End-to-end deterministic release verifier for Ricoh GR IV v1.21-gr4.1:
#   [1/7] Reproducible GR4AFP1 rebuild check from source (rustc 1.93.0)
#   [2/7] Native `ricoh-gr-iv` CLI full workflow on real fwdc248b.bin
#   [3/7] Unicorn ARM32 literal stock FwDecoder+RELC + unified 63-hook + 16-subset
#         test on the repacked fwdc248b.bin (dumps Unicorn-decoded INITFS)
#   [4/7] Independent `unsquashfs` audit of the Unicorn-decoded INITFS
#         (916 inodes, 18 overlays, 25/25 lib/firmware/*, 0 untouched diffs)
#   [5/7] Live `qemu-arm -cpu cortex-a7` on the extracted repacked INITFS:
#         af-camd --tier-b (Q01), libgr4_wifi_sock.so LD_PRELOAD + gr4_wifi_lib.sh,
#         and composed rootfs shell scripts (sh -n + busybox ash -n + gate checks)
#   [6/7] `./web/build.sh` + headless Chrome CDP E2E (SHA256(browser) == SHA256(CLI))
#   [7/7] `python3 -B scripts/check_clean.py`
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export PATH="${HOME}/.local/bin:${PATH}"
if [[ -d "${HOME}/.linuxbrew/bin" ]]; then
  export PATH="${PATH}:${HOME}/.linuxbrew/bin"
fi
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}"
export RUST_TEST_THREADS="${RUST_TEST_THREADS:-8}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-8}"

FW_ROOT="${GR_FW_DIR:-${GR_FW_ROOT:-}}"
if [[ -z "${FW_ROOT}" ]]; then
  echo "FAIL: set GR_FW_DIR to directory containing gr4/fwdc248b.bin and gr4_rootfs/" >&2
  exit 1
fi
STOCK_FW="${FW_ROOT}/gr4/fwdc248b.bin"
STOCK_ROOTFS="${FW_ROOT}/gr4_rootfs"
[[ -f "${STOCK_FW}" ]] || { echo "FAIL: missing ${STOCK_FW}" >&2; exit 1; }
[[ -d "${STOCK_ROOTFS}" ]] || { echo "FAIL: missing ${STOCK_ROOTFS}" >&2; exit 1; }

UNSQUASHFS="${UNSQUASHFS:-$(command -v unsquashfs || true)}"
[[ -n "${UNSQUASHFS}" && -x "${UNSQUASHFS}" ]] || { echo "FAIL: unsquashfs not found" >&2; exit 1; }
QEMU_ARM="${QEMU_ARM:-$(command -v qemu-arm || true)}"
[[ -n "${QEMU_ARM}" && -x "${QEMU_ARM}" ]] || { echo "FAIL: qemu-arm not found" >&2; exit 1; }
CLANG="${GR_CLANG:-$(command -v clang-19 || command -v clang-18 || command -v clang)}"
RUST_LLD="$(command -v ld.lld-19 || command -v ld.lld || true)"
if [[ -n "${RUST_LLD}" ]]; then
  LLD_CMD=("${RUST_LLD}")
else
  SYSROOT="$(rustc --print sysroot)"
  HOST_TRIPLE="$(rustc -vV | awk '/^host:/ {print $2}')"
  LLD_CMD=("${SYSROOT}/lib/rustlib/${HOST_TRIPLE}/bin/rust-lld" -flavor gnu)
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/verify_gr4_cfw_release.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

if [[ "${SKIP_AFPACK_REBUILD:-0}" != "1" ]]; then
  echo "=== [1/7] Reproducible GR4AFP1 rebuild check (rustc 1.93.0) ==="
  python3 -B scripts/build_gr4_cfw_afpack.py --check --toolchain 1.93.0
else
  echo "=== [1/7] GR4AFP1 rebuild skipped (SKIP_AFPACK_REBUILD=1) ==="
fi

echo "=== [2/7] Native ricoh-gr-iv CLI workflow on real fwdc248b.bin ==="
cargo build --locked --release -p ricoh-gr-iv-cli --quiet
TARGET_DIR="$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"
CLI="${TARGET_DIR}/release/ricoh-gr-iv"
OUT_DIR="${TMP_DIR}/cli_out"
"${CLI}" inspect "${STOCK_FW}"
"${CLI}" build --stock "${STOCK_FW}" --out-dir "${OUT_DIR}" --dry-run-cfg
"${CLI}" verify --stock "${STOCK_FW}" --patched "${OUT_DIR}/fwdc248b.bin"
"${CLI}" verify --patch-bundle "${OUT_DIR}/ricoh-gr-iv-v1.21-gr4.1.patch.json"
"${CLI}" verify --enable-cfg "${OUT_DIR}/GR/ENABLE.CFG"
"${CLI}" diff --stock "${STOCK_FW}" --patched "${OUT_DIR}/fwdc248b.bin" --json > "${TMP_DIR}/diff.json"
"${CLI}" export-patch --out "${TMP_DIR}/exported.patch.json"
cmp -s "${OUT_DIR}/ricoh-gr-iv-v1.21-gr4.1.patch.json" "${TMP_DIR}/exported.patch.json"
cmp -s "${OUT_DIR}/ricoh-gr-iv-v1.21-gr4.1.patch.json" \
  "fw/src/targets/ricoh_gr4_cfw/artifacts/ricoh-gr-iv-v1.21-gr4.1.patch.json"
mkdir -p "${TMP_DIR}/sd/DCIM/100RICOH"
printf 'photo-sentinel' > "${TMP_DIR}/sd/DCIM/100RICOH/R0000001.DNG"
"${CLI}" stage-sd --sd "${TMP_DIR}/sd" --af true --instant-ui true --battery true --wifi true
"${CLI}" restore-stock --stock "${OUT_DIR}/ricoh-gr-iv-v1.21-stock-backup.zip" --sd "${TMP_DIR}/sd"
cmp -s "${TMP_DIR}/sd/fwdc248b.bin" "${STOCK_FW}"
[[ ! -e "${TMP_DIR}/sd/GR/ENABLE.CFG" ]]
[[ "$(cat "${TMP_DIR}/sd/DCIM/100RICOH/R0000001.DNG")" == "photo-sentinel" ]]
"${CLI}" changelog --summary > /dev/null
CLI_SHA="$(sha256sum "${OUT_DIR}/fwdc248b.bin" | awk '{print $1}')"
CLI_LEN="$(stat -c '%s' "${OUT_DIR}/fwdc248b.bin")"
echo "PASS CLI: patched=${CLI_LEN} B sha256=${CLI_SHA}, backup+restore byte-identical"

echo "=== [3/7] Unicorn ARM32 stock FwDecoder+RELC & unified 63-hook integration ==="
INITFS_IMG="${TMP_DIR}/initfs.sqfs"
GR_FW_DIR="${FW_ROOT}" GR_REQUIRE_REAL_FW=1 \
  GR4_CFW_PATCHED_BIN="${OUT_DIR}/fwdc248b.bin" \
  GR4_CFW_DUMP_INITFS="${INITFS_IMG}" \
  cargo test --locked --release -p gr-sim-cpu-rtos --test gr4_cfw_release_unicorn -- --nocapture

echo "=== [4/7] Independent unsquashfs audit of Unicorn-decoded INITFS ==="
"${UNSQUASHFS}" -v 2>&1 | head -n 1 || true
"${UNSQUASHFS}" -s "${INITFS_IMG}" | tee "${TMP_DIR}/sqfs_stat.txt"
EXT_ROOT="${TMP_DIR}/patched_rootfs"
# Exclude /dev special nodes so unprivileged extraction does not need mknod
# (device nodes are still listed and counted in `unsquashfs -ll -n` below).
"${UNSQUASHFS}" -no-progress -q -f -d "${EXT_ROOT}" -excludes "${INITFS_IMG}" 'dev/*'
"${UNSQUASHFS}" -ll -n "${INITFS_IMG}" > "${TMP_DIR}/sqfs_list.txt"
python3 -B - "${EXT_ROOT}" "${STOCK_ROOTFS}" "${OUT_DIR}/ricoh-gr-iv-v1.21-gr4.1.patch.json" "${TMP_DIR}/sqfs_stat.txt" <<'PY'
import hashlib, json, os, pathlib, re, sys
ext, stock, pb_p, stat_p = map(pathlib.Path, sys.argv[1:5])
pb = json.loads(pb_p.read_text())
stat_txt = stat_p.read_text()
m_in = re.search(r"Number of inodes\s+(\d+)", stat_txt)
assert m_in and int(m_in.group(1)) == pb["audit"]["initfs_inode_count"] == 916, stat_txt
assert "Compression lz4" in stat_txt, stat_txt

def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

overlays = {o["path"]: o for o in pb["initfs_overlays"]}
assert len(overlays) == 18
for rel, ov in overlays.items():
    fp = ext / rel
    assert fp.is_file() and not fp.is_symlink(), f"missing overlay {rel}"
    assert fp.stat().st_size == ov["output_len"], f"len {rel}"
    assert sha(fp) == ov["output_sha256"], f"sha {rel}"
    mode = fp.stat().st_mode & 0o7777
    assert f"{mode:04o}" == ov["mode_octal"], f"mode {rel}: {mode:04o} != {ov['mode_octal']}"

# 25/25 lib/firmware/* exact match.
for fw in pb["fenced_firmware_files"]:
    rel = fw["path"]
    assert sha(ext / rel) == fw["sha256"] == sha(stock / rel), f"fenced fw drift {rel}"

# Every non-overlay regular file & symlink matches stock byte-for-byte.
checked_reg = 0
checked_sym = 0
for root_d, dirs, files in os.walk(stock):
    rd = pathlib.Path(root_d)
    rel_d = rd.relative_to(stock)
    if rel_d.parts and rel_d.parts[0] == "dev":
        continue
    for name in files:
        sp = rd / name
        rel = sp.relative_to(stock).as_posix()
        ep = ext / rel
        if sp.is_symlink():
            assert ep.is_symlink() and os.readlink(ep) == os.readlink(sp), f"symlink {rel}"
            checked_sym += 1
        elif sp.is_file():
            if rel in overlays:
                assert overlays[rel]["op"] == "replace_file", rel
            else:
                assert ep.is_file() and not ep.is_symlink(), f"missing {rel}"
                assert sha(ep) == sha(sp), f"unexpected diff in {rel}"
                checked_reg += 1

# No extra files beyond overlays.
for root_d, dirs, files in os.walk(ext):
    rd = pathlib.Path(root_d)
    rel_d = rd.relative_to(ext)
    if rel_d.parts and rel_d.parts[0] == "dev":
        continue
    for name in files:
        rel = (rd / name).relative_to(ext).as_posix()
        if not (stock / rel).exists() and not (stock / rel).is_symlink():
            assert rel in overlays and overlays[rel]["op"] == "add_file", f"stray file {rel}"

print(f"PASS unsquashfs: 916 inodes, LZ4, 18/18 overlays exact, 25/25 lib/firmware/* exact, "
      f"{checked_reg} untouched regular files + {checked_sym} symlinks byte-identical, 0 stray files")
PY

echo "=== [5/7] Live QEMU ARMv7 Cortex-A7 on extracted repacked INITFS ==="
# (a) Syntax-check all 8 composed shell scripts with host /bin/sh AND camera's busybox ash under qemu-arm.
for s in etc/rc.local usr/bin/shutdown.sh usr/bin/start_wlan.sh usr/bin/stop_wlan.sh \
         usr/bin/ble_enable.sh usr/bin/gr4_load_iw612.sh usr/bin/gr4_wifi_lib.sh \
         usr/bin/gr4-af-camd-start.sh; do
  /bin/sh -n "${EXT_ROOT}/${s}"
  "${QEMU_ARM}" -cpu cortex-a7 -L "${EXT_ROOT}" "${EXT_ROOT}/bin/busybox.nosuid" sh -n "${EXT_ROOT}/${s}"
done
echo "  PASS: 8/8 composed scripts pass /bin/sh -n and QEMU ARMv7 camera busybox ash -n"

# (b) Verify composed etc/rc.local tail executes gr4-af-camd-start.sh after /tmp/mounted
#     and verify gr4_wifi_lib.sh tier under QEMU ARMv7 busybox ash for all G4LX states.
mkdir -p "${TMP_DIR}/qmock"
cat > "${TMP_DIR}/qmock/devmem2" <<'SH'
#!/bin/sh
case "$1" in
  0x50ac1000) echo "Read at address  0x50AC1000 (0xb6f00000): ${DM_LM}" ;;
  0x50ac1004) echo "Read at address  0x50AC1004 (0xb6f00004): ${DM_LF}" ;;
esac
SH
chmod +x "${TMP_DIR}/qmock/devmem2"

for spec in "0x00000000:0x8C000000:0" "0x584C3447:0x80000000:0" "0x584C3447:0x83307FFF:0" \
            "0x584C3447:0x84000000:1" "0x584C3447:0x8F307FFF:2"; do
  IFS=: read -r lm lf want <<< "${spec}"
  got="$("${QEMU_ARM}" -cpu cortex-a7 -L "${EXT_ROOT}" \
    -E "PATH=${TMP_DIR}/qmock:/usr/bin:/bin" -E "DM_LM=${lm}" -E "DM_LF=${lf}" \
    "${EXT_ROOT}/bin/busybox.nosuid" sh "${EXT_ROOT}/usr/bin/gr4_wifi_lib.sh" tier)"
  [[ "${got}" == "${want}" ]] || { echo "FAIL: gr4_wifi_lib tier ${spec} got=${got}" >&2; exit 1; }
done
echo "  PASS: QEMU busybox ash gr4_wifi_lib.sh tier (5/5 G4LX states)"

# (c) Live QEMU ARMv7 af-camd --tier-b (extracted from repacked INITFS) + Q7 weights.
python3 -B - "${QEMU_ARM}" "${EXT_ROOT}" "${TMP_DIR}" <<'PY'
import json, mmap, pathlib, signal, struct, subprocess, sys, time, zlib
qemu, ext, tmp = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
camd = str(ext / "usr/bin/af-camd")
q7 = str(ext / "usr/share/gr4-cfw/person_head_nano_v1.q7")
ipc_p, ycc_p = tmp / "ipc.shm", tmp / "ycc.shm"
ipc_p.write_bytes(b"\x00" * 8192)
w, h = 128, 96
ycc = bytearray([128] * (w * h * 2))
for y in range(20, 76):
    for x in range(40, 88):
        ycc[(y * w + x) * 2 + 1] = 210
ycc_p.write_bytes(ycc)

def write_tx(mm, seq, fid, flags, cntpct):
    mm[0:4] = struct.pack("<I", seq - 1)
    struct.pack_into("<12I", mm, 4, 0x47523446, 1, fid, 0x5D8A0000, 0,
                     w | (h << 16), w | (9 << 16), flags, 0, 0,
                     cntpct & 0xFFFFFFFF, cntpct >> 32)
    mm[0:4] = struct.pack("<I", seq)

def run_camd(*extra):
    r = subprocess.run(
        [qemu, "-cpu", "cortex-a7", camd, "--tier-b", "--weights", q7,
         "--shm-ipc", str(ipc_p), "--shm-ycc", str(ycc_p), *extra],
        check=True, capture_output=True, text=True, timeout=60,
    )
    return json.loads(r.stdout)

with open(ipc_p, "r+b") as f, mmap.mmap(f.fileno(), 8192) as mm:
    write_tx(mm, 2, 1, 1, 0x0102030405060708)
    st = run_camd("--exit-if-disabled", "--idle-sleep-ms", "10")
    assert st["inferences"] == 0 and st["hb_seq_final"] == 0, st

    struct.pack_into("<2I", mm, 0x1000, 0x584C3447, 0x8F307FFF)
    write_tx(mm, 4, 2, 0, 0x1111222233334444)
    st = run_camd("--max-runtime-ms", "80", "--idle-sleep-ms", "20")
    assert st["inferences"] == 0 and st["hb_seq_final"] == 0 and st["idle_sleeps"] >= 1, st

    write_tx(mm, 6, 99, 1, 0x0000000102030405)
    st = run_camd("--max-inferences", "1", "--idle-sleep-ms", "10")
    assert st["inferences"] == 1 and st["last_frame_id"] == 99, st
    rx_seq, magic, ver, src_fid, _nbox, flags = struct.unpack_from("<6I", mm, 0x100)
    assert (rx_seq, magic, ver, src_fid) == (2, 0x47523456, 1, 99) and (flags & 1) == 1
    (crc_got,) = struct.unpack_from("<I", mm, 0x100 + 88)
    assert crc_got == (zlib.crc32(mm[0x104:0x104 + 84]) & 0xFFFFFFFF)
    (hb,) = struct.unpack_from("<I", mm, 0x180)
    assert hb >= 1

    proc = subprocess.Popen(
        [qemu, "-cpu", "cortex-a7", camd, "--tier-b", "--weights", q7,
         "--shm-ipc", str(ipc_p), "--shm-ycc", str(ycc_p),
         "--max-runtime-ms", "5000", "--idle-sleep-ms", "10"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        hb0 = struct.unpack_from("<I", mm, 0x180)[0]
        dl = time.monotonic() + 5.0
        while struct.unpack_from("<I", mm, 0x180)[0] <= hb0 + 2 and time.monotonic() < dl:
            time.sleep(0.01)
        hb1 = struct.unpack_from("<I", mm, 0x180)[0]
        assert hb1 > hb0 + 2
        proc.send_signal(signal.SIGSTOP)
        time.sleep(0.02)
        a = struct.unpack_from("<I", mm, 0x180)[0]
        time.sleep(0.02)
        b = struct.unpack_from("<I", mm, 0x180)[0]
        assert a == b
    finally:
        proc.send_signal(signal.SIGCONT)
        proc.terminate()
        proc.wait(timeout=5)
    print(f"  PASS QEMU af-camd --tier-b (-Oz extracted): off=0, idle=0, active crc={crc_got:#010x}, hb={hb0}->{hb1} (SIGSTOP={a})")
PY

# (d) Live QEMU ARMv7 LD_PRELOAD of extracted usr/lib/gr4-wifi/libgr4_wifi_sock.so
#     against extracted lib/libc.so.6 (IPv4 accept/accept4 -> 6 setsockopt each = 12).
cat > "${TMP_DIR}/sock_probe.c" <<'C'
typedef unsigned short u16;
typedef unsigned int u32;
struct sockaddr_in { u16 family; u16 port; u32 addr; unsigned char pad[8]; };
extern int socket(int, int, int);
extern int bind(int, const void *, u32);
extern int listen(int, int);
extern int getsockname(int, void *, u32 *);
extern int connect(int, const void *, u32);
extern int accept(int, void *, u32 *);
extern int accept4(int, void *, u32 *, int);
extern int getsockopt(int, int, int, void *, u32 *);
extern int close(int);
extern long write(int, const void *, unsigned long);
extern void _exit(int) __attribute__((noreturn));
static void check_one(int use4, int expect_tuned) {
    int s = socket(2, 1, 0);
    struct sockaddr_in a = {2, 0, 0x0100007f, {0}};
    u32 al = sizeof(a);
    if (s < 0 || bind(s, &a, al) != 0 || listen(s, 4) != 0 || getsockname(s, &a, &al) != 0) _exit(2);
    int c = socket(2, 1, 0);
    if (c < 0 || connect(c, &a, al) != 0) _exit(3);
    int p = use4 ? accept4(s, 0, 0, 0) : accept(s, 0, 0);
    if (p < 0) _exit(4);
    int nodelay = -1, keep = -1;
    u32 vl = 4;
    if (getsockopt(p, 6, 1, &nodelay, &vl) != 0) _exit(5);
    vl = 4;
    if (getsockopt(p, 1, 9, &keep, &vl) != 0) _exit(6);
    if ((nodelay != 0) != expect_tuned || (keep != 0) != expect_tuned) _exit(7);
    close(p); close(c); close(s);
}
void probe_main(int argc, char **argv) __attribute__((noreturn));
void probe_main(int argc, char **argv) {
    int tuned = (argc > 1 && argv[1][0] == '1');
    check_one(0, tuned);
    check_one(1, tuned);
    write(1, "OK\n", 3);
    _exit(0);
}
__attribute__((naked, noreturn)) void _start(void) {
    __asm__ volatile("ldr r0, [sp]\n add r1, sp, #4\n mov r2, sp\n bic r2, r2, #7\n mov sp, r2\n bl probe_main\n");
}
C
"${CLANG}" --target=armv7-unknown-linux-gnueabi -mthumb -mcpu=cortex-a7 \
  -mfloat-abi=soft -mfpu=none -ffreestanding -nostdlib -fPIE -O2 -Wall -Wextra -Werror \
  -c "${TMP_DIR}/sock_probe.c" -o "${TMP_DIR}/sock_probe.o"
"${LLD_CMD[@]}" -pie -nostdlib -e _start -dynamic-linker /lib/ld-linux.so.3 \
  "${TMP_DIR}/sock_probe.o" "${EXT_ROOT}/lib/libc.so.6" -o "${TMP_DIR}/sock_probe"
"${QEMU_ARM}" -cpu cortex-a7 -L "${EXT_ROOT}" -strace "${TMP_DIR}/sock_probe" 0 \
  > "${TMP_DIR}/sp0.out" 2> "${TMP_DIR}/sp0.str"
"${QEMU_ARM}" -cpu cortex-a7 -L "${EXT_ROOT}" -strace \
  -E "LD_PRELOAD=${EXT_ROOT}/usr/lib/gr4-wifi/libgr4_wifi_sock.so" -E "LD_BIND_NOW=1" \
  "${TMP_DIR}/sock_probe" 1 > "${TMP_DIR}/sp1.out" 2> "${TMP_DIR}/sp1.str"
grep -q '^OK$' "${TMP_DIR}/sp0.out" && grep -q '^OK$' "${TMP_DIR}/sp1.out"
C0="$(grep -c 'setsockopt(' "${TMP_DIR}/sp0.str" || true)"
C1="$(grep -c 'setsockopt(' "${TMP_DIR}/sp1.str" || true)"
[[ "${C0}" == "0" && "${C1}" == "12" ]] || { echo "FAIL: setsockopt off=${C0} on=${C1}" >&2; exit 1; }
echo "  PASS QEMU libgr4_wifi_sock.so (extracted): off setsockopt=${C0}, on setsockopt=${C1} (TCP_NODELAY+SO_KEEPALIVE)"

# (e) Execute composed etc/rc.local under QEMU busybox ash in a sandboxed mock
#     verifying UI=0/AF=1 and UI=1/AF=1 both invoke gr4-af-camd-start.sh after /tmp/mounted,
#     and AF=0 / G4LX=0 exits 0 without invoking af-camd.
python3 -B - "${QEMU_ARM}" "${EXT_ROOT}" "${TMP_DIR}" <<'PY'
import os, pathlib, subprocess, sys
qemu, ext, tmp = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
launcher = (ext / "usr/bin/gr4-af-camd-start.sh").read_text()
sb = tmp / "af_sb"
sb.mkdir()
(sb / "mounted").write_text("")
(sb / "q7").write_text("x")
log = sb / "invoked.log"
fake_camd = sb / "af-camd"
fake_camd.write_text(f"#!/bin/sh\necho \"$*\" >> '{log}'\n")
fake_camd.chmod(0o755)
fake_dm = sb / "devmem"
fake_dm.write_text("#!/bin/sh\ncase \"$1\" in 0x50AC1000) echo \"$DM_M\";; 0x50AC1004) echo \"$DM_F\";; esac\n")
fake_dm.chmod(0o755)
patched_l = (
    launcher.replace(
        "#!/bin/sh\n",
        "#!/bin/sh\ndevmem() { case \"$1\" in 0x50AC1000) echo \"$DM_M\";; 0x50AC1004) echo \"$DM_F\";; esac; }\n",
        1,
    )
    .replace("/tmp/mounted", str(sb / "mounted"))
    .replace("/usr/bin/af-camd", str(fake_camd))
    .replace("/usr/share/gr4-cfw/person_head_nano_v1.q7", str(sb / "q7"))
    .replace("/run/af-camd/", str(sb / "none/"))
    .replace(" >/dev/null 2>&1 &", " >/dev/null 2>&1")
)
lp = sb / "launcher.sh"
lp.write_text(patched_l)
for m, f, expect in [
    ("0x00000000", "0x8F307FFF", False),
    ("0x584C3447", "0x8F300000", False),
    ("0x584C3447", "0x00007FFF", False),
    ("0x584C3447", "0x80007FFF", True),
    ("0x584C3447", "0x8F307FFF", True),
]:
    if log.exists():
        log.unlink()
    subprocess.run(
        [qemu, "-cpu", "cortex-a7", "-L", str(ext),
         "-E", f"PATH={sb}:/usr/bin:/bin", "-E", f"DM_M={m}", "-E", f"DM_F={f}",
         str(ext / "bin/busybox.nosuid"), "sh", str(lp)],
        check=True, timeout=10,
    )
    assert log.exists() == expect, f"launcher G4LX={m}/{f} expect={expect}"

# Also execute the exact composed /tmp/mounted -> gr4-af-camd-start.sh snippet
# from extracted etc/rc.local for both GR4_UI_T2=0 and GR4_UI_T2=1.
rc = (ext / "etc/rc.local").read_text()
i0 = rc.index('if [ "$GR4_UI_T2" = "1" ]; then\n    until [ -f "/tmp/mounted" ]')
i1 = rc.index("gr4-af-camd-start.sh || true", i0) + len("gr4-af-camd-start.sh || true")
lp.chmod(0o755)
snip = rc[i0:i1].replace("/tmp/mounted", str(sb / "mounted")).replace("/usr/bin/gr4-af-camd-start.sh", str(lp))
for ui_t2 in ("0", "1"):
    if log.exists():
        log.unlink()
    subprocess.run(
        [qemu, "-cpu", "cortex-a7", "-L", str(ext),
         "-E", f"PATH={sb}:/usr/bin:/bin", "-E", f"GR4_UI_T2={ui_t2}",
         "-E", "DM_M=0x584C3447", "-E", "DM_F=0x80007FFF",
         str(ext / "bin/busybox.nosuid"), "sh", "-c", snip],
        check=True, timeout=10,
    )
    assert log.exists(), f"rc.local snippet failed to launch af-camd for GR4_UI_T2={ui_t2}"
print("  PASS QEMU busybox ash gr4-af-camd-start.sh gate (5/5 G4LX) + rc.local UI_T2=0/1")
PY

echo "=== [6/7] Build web/dist & run headless Chrome WebAssembly E2E ==="
./web/build.sh
SHOT_ARGS=()
if [[ -n "${GR4_SCREENSHOTS_DIR:-}" ]]; then
  SHOT_ARGS=(--screenshots-dir "${GR4_SCREENSHOTS_DIR}")
fi
python3 -B scripts/verify_gr4_cfw_web_e2e.py \
  --dist "${REPO_ROOT}/web/dist" \
  --stock "${STOCK_FW}" \
  --expected-patched-sha256 "${CLI_SHA}" \
  --expected-patched-len "${CLI_LEN}" \
  "${SHOT_ARGS[@]}"

echo "=== [7/7] Clean-room repository hygiene check ==="
python3 -B scripts/check_clean.py
echo "ALL GR4-CFW v1.21-gr4.1 RELEASE CHECKS PASSED"
