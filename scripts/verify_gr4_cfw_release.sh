#!/usr/bin/env bash
# End-to-end deterministic release verifier for Ricoh GR IV v1.21-gr4.3:
#   [1/7] Reproducible GR4AFP1 rebuild check from source (rustc 1.93.0)
#   [2/7] Native `ricoh-gr-iv` CLI full workflow on real fwdc248b.bin + independent C RELC decode
#   [3/7] Unicorn ARM32 literal stock FwDecoder+RELC + BOOT dynamic sector-load +
#         Mode-6 unmapped-tail recovery + unified 62-hook + 16-subset test (dumps INITFS)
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
# R6: same-dir overwrite rejection leaves stock input byte-identical.
SAME_DIR="${TMP_DIR}/same_dir"
mkdir -p "${SAME_DIR}"
cp "${STOCK_FW}" "${SAME_DIR}/fwdc248b.bin"
if "${CLI}" build --stock "${SAME_DIR}/fwdc248b.bin" --out-dir "${SAME_DIR}" 2>/dev/null; then
  echo "FAIL: R6 CLI allowed same-dir stock overwrite" >&2
  exit 1
fi
cmp -s "${SAME_DIR}/fwdc248b.bin" "${STOCK_FW}"
# F6: default `build` (without --enable) MUST emit Stage-0 enable=0.
"${CLI}" build --stock "${STOCK_FW}" --out-dir "${OUT_DIR}"
grep -q '^enable=0$' "${OUT_DIR}/GR/ENABLE.CFG"
# --skip-backup emits byte-identical fwdc248b.bin without redundant stock backup ZIP.
SKIP_OUT_DIR="${TMP_DIR}/cli_skip_out"
"${CLI}" build --skip-backup --stock "${STOCK_FW}" --out-dir "${SKIP_OUT_DIR}"
cmp -s "${OUT_DIR}/fwdc248b.bin" "${SKIP_OUT_DIR}/fwdc248b.bin"
[[ ! -e "${SKIP_OUT_DIR}/ricoh-gr-iv-v1.21-stock-backup.zip" ]]
"${CLI}" verify --stock "${STOCK_FW}" --patched "${OUT_DIR}/fwdc248b.bin"
"${CLI}" verify --patch-bundle "${OUT_DIR}/ricoh-gr-iv-v1.21-gr4.3.patch.json"
"${CLI}" verify --enable-cfg "${OUT_DIR}/GR/ENABLE.CFG"
"${CLI}" diff --stock "${STOCK_FW}" --patched "${OUT_DIR}/fwdc248b.bin" --json > "${TMP_DIR}/diff.json"
"${CLI}" export-patch --out "${TMP_DIR}/exported.patch.json"
cmp -s "${OUT_DIR}/ricoh-gr-iv-v1.21-gr4.3.patch.json" "${TMP_DIR}/exported.patch.json"
cmp -s "${OUT_DIR}/ricoh-gr-iv-v1.21-gr4.3.patch.json" \
  "fw/src/targets/ricoh-gr-iv/artifacts/ricoh-gr-iv-v1.21-gr4.3.patch.json"
mkdir -p "${TMP_DIR}/sd/DCIM/100RICOH"
printf 'photo-sentinel' > "${TMP_DIR}/sd/DCIM/100RICOH/R0000001.DNG"
"${CLI}" stage-sd --sd "${TMP_DIR}/sd" --enable true --af true --instant-ui true --battery true --wifi true
"${CLI}" restore-stock --stock "${OUT_DIR}/ricoh-gr-iv-v1.21-stock-backup.zip" --sd "${TMP_DIR}/sd"
cmp -s "${TMP_DIR}/sd/fwdc248b.bin" "${STOCK_FW}"
[[ ! -e "${TMP_DIR}/sd/GR/ENABLE.CFG" ]]
[[ "$(cat "${TMP_DIR}/sd/DCIM/100RICOH/R0000001.DNG")" == "photo-sentinel" ]]
"${CLI}" changelog --summary > /dev/null
CLI_SHA="$(sha256sum "${OUT_DIR}/fwdc248b.bin" | awk '{print $1}')"
CLI_LEN="$(stat -c '%s' "${OUT_DIR}/fwdc248b.bin")"
# Independent standalone C RELC Type-2 LZSS decoder check (AC4(a) / F7):
# verifies outer/inner checksums == 0, block0_out == 32768, max_raw <= 24576,
# ext_zero == 0, and byte-exact unpacked SHA-256 matching receipt.json.
cat > "${TMP_DIR}/relc_check.c" <<'C'
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rd_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint16_t rd_be16(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 3;
    fseek(f, 0, SEEK_END);
    long sz_l = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz_l < 0x220 || (sz_l & 3) != 0) return 4;
    size_t sz = (size_t)sz_l;
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (!buf || fread(buf, 1, sz, f) != sz) return 5;
    fclose(f);

    uint32_t outer_sum = 0;
    for (size_t i = 0; i < sz; i += 4) outer_sum += rd_le32(buf + i);
    if (outer_sum != 0) { fprintf(stderr, "outer_sum=%08x\n", outer_sum); return 6; }

    uint32_t comp_len = rd_le32(buf + sz - 12);
    uint32_t uncomp_len = rd_le32(buf + sz - 8);
    if (comp_len >= uncomp_len) return 7;
    size_t pad_len = (4u - ((0x80u + comp_len) % 4u)) % 4u;
    if (0x80u + comp_len + pad_len + 0x180u + 0x18u != sz) return 8;

    const uint8_t *src = buf + 0x80;
    uint8_t *out = (uint8_t *)malloc(uncomp_len);
    if (!out) return 10;
    size_t pos = 0, out_pos = 0, blk_idx = 0, blk0_out = 0;
    while (1) {
        if (pos + 2 > comp_len) return 11;
        uint16_t hdr = rd_be16(src + pos);
        pos += 2;
        if (hdr == 0) {
            if (pos != comp_len) return 12;
            break;
        }
        size_t blk_start = out_pos;
        if (hdr & 0x8000) {
            size_t rlen = hdr & 0x7fff;
            if (rlen == 0 || rlen > 24576 || pos + rlen > comp_len || out_pos + rlen > uncomp_len) return 13;
            memcpy(out + out_pos, src + pos, rlen);
            pos += rlen;
            out_pos += rlen;
        } else {
            size_t clen = hdr;
            if (clen > 0x5ff8 || pos + clen > comp_len) return 14;
            size_t end = pos + clen;
            int got_eob = 0;
            while (pos < end && !got_eob) {
                if (pos + 2 > end) return 15;
                uint16_t flags = rd_be16(src + pos);
                pos += 2;
                for (int bit = 15; bit >= 0; bit--) {
                    if ((flags & (uint16_t)(1u << bit)) == 0) {
                        if (pos >= end || out_pos >= uncomp_len) return 16;
                        out[out_pos++] = src[pos++];
                    } else {
                        if (pos + 2 > end) return 17;
                        uint8_t b0 = src[pos++], b1 = src[pos++];
                        size_t dist = ((size_t)(b0 & 0xf8u) << 5) | (size_t)b1;
                        size_t lc = (size_t)(b0 & 7u);
                        if (dist == 0) {
                            uint16_t rem = (uint16_t)((1u << bit) - 1u);
                            if (lc != 0 || (flags & rem) != 0 || pos != end) return 18;
                            got_eob = 1;
                            break;
                        }
                        size_t mlen = lc + 3u;
                        if (lc == 7u) {
                            uint8_t ext;
                            do {
                                if (pos >= end) return 19;
                                ext = src[pos++];
                                if (ext == 0) return 20; /* silicon ext==0 hazard */
                                mlen += ext;
                            } while (ext == 0xffu);
                        }
                        if (dist > out_pos || out_pos + mlen > uncomp_len) return 21;
                        for (size_t k = 0; k < mlen; k++) {
                            out[out_pos] = out[out_pos - dist];
                            out_pos++;
                        }
                    }
                }
            }
            if (!got_eob || pos != end) return 22;
        }
        size_t bout = out_pos - blk_start;
        if (blk_idx == 0) {
            blk0_out = bout;
            if (bout != 32768) { fprintf(stderr, "F7 block0_out=%zu != 32768\n", bout); return 22; }
        } else if (bout > 24576) {
            fprintf(stderr, "block %zu out=%zu > 24576\n", blk_idx, bout);
            return 23;
        }
        blk_idx++;
    }
    if (out_pos != uncomp_len || (uncomp_len & 3u) != 0) return 24;
    uint32_t inner_sum = 0;
    for (size_t i = 0; i < uncomp_len; i += 4) inner_sum += rd_le32(out + i);
    if (inner_sum != 0) { fprintf(stderr, "inner_sum=%08x\n", inner_sum); return 9; }
    FILE *wf = fopen(argv[2], "wb");
    if (!wf || fwrite(out, 1, uncomp_len, wf) != uncomp_len) return 25;
    fclose(wf);
    printf("PASS C-RELC: %zu blocks, block0=%zu B, uncomp=%u B, outer=0, inner=0, ext0=0\n",
           blk_idx, blk0_out, uncomp_len);
    free(out);
    free(buf);
    return 0;
}
C
"${CLANG}" -O2 -Wall -Wextra -Werror "${TMP_DIR}/relc_check.c" -o "${TMP_DIR}/relc_check"
"${TMP_DIR}/relc_check" "${OUT_DIR}/fwdc248b.bin" "${TMP_DIR}/c_decoded.bin"
C_DEC_SHA="$(sha256sum "${TMP_DIR}/c_decoded.bin" | awk '{print $1}')"
EXP_UNP_SHA="$(python3 -B -c "import json,sys; print(json.load(open(sys.argv[1]))['patched_unpacked_sha256'])" "${OUT_DIR}/ricoh-gr-iv-v1.21-gr4.3.receipt.json")"
[[ "${C_DEC_SHA}" == "${EXP_UNP_SHA}" ]] || { echo "FAIL: C-RELC sha256 ${C_DEC_SHA} != ${EXP_UNP_SHA}" >&2; exit 1; }
rm -f "${TMP_DIR}/c_decoded.bin"
echo "PASS CLI: patched=${CLI_LEN} B sha256=${CLI_SHA}, C-RELC=${C_DEC_SHA:0:12}, F6 Stage-0 default, R6 same-dir refusal, backup+restore byte-identical"

echo "=== [3/7] Unicorn ARM32 stock FwDecoder+RELC & unified 62-hook + Mode-6 unmapped-tail integration ==="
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
python3 -B - "${EXT_ROOT}" "${STOCK_ROOTFS}" "${OUT_DIR}/ricoh-gr-iv-v1.21-gr4.3.patch.json" "${TMP_DIR}/sqfs_stat.txt" <<'PY'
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

# Verify every absolute executable path referenced by composed shell overlays
# exists inside the extracted patched rootfs (shift-left P1.1 / missing-binary gate).
checked_execs = set()
for srel in (
    "etc/rc.local", "usr/bin/shutdown.sh", "usr/bin/start_wlan.sh",
    "usr/bin/stop_wlan.sh", "usr/bin/ble_enable.sh", "usr/bin/gr4_load_iw612.sh",
    "usr/bin/gr4_wifi_lib.sh", "usr/bin/gr4-af-camd-start.sh",
):
    txt = (ext / srel).read_text("utf-8", errors="replace")
    for line in txt.splitlines():
        if line.lstrip().startswith("#"):
            continue
        for m in re.finditer(r"(?<![A-Za-z0-9_./-])(/(?:bin|sbin|usr/bin|usr/sbin)/[A-Za-z0-9._-]+)", line):
            ep_rel = m.group(1).lstrip("/")
            target = ext / ep_rel
            assert target.exists() or target.is_symlink(), (
                f"missing absolute executable /{ep_rel} referenced by {srel}"
            )
            checked_execs.add("/" + ep_rel)

print(f"PASS unsquashfs: 916 inodes, LZ4, 18/18 overlays exact, 25/25 lib/firmware/* exact, "
      f"{checked_reg} untouched regular files + {checked_sym} symlinks byte-identical, "
      f"{len(checked_execs)} referenced absolute executables verified in rootfs, 0 stray files")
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
  0x50ac1008)
    if [ -n "${DM_LG:-}" ]; then
      echo "Read at address  0x50AC1008 (0xb6f00008): ${DM_LG}"
    elif [ -n "${DM_LF:-}" ]; then
      _fh="0x${DM_LF#0x}"; _fh="${_fh%????}"; _fl="0x${DM_LF#0x????}"
      printf 'Read at address  0x50AC1008 (0xb6f00008): 0x%04X%04X\n' $((_fh ^ 65535)) $((_fl ^ 65535))
    else
      exit 1
    fi ;;
esac
SH
chmod +x "${TMP_DIR}/qmock/devmem2"

for spec in "0x00000000:0x8C000000::0" "0x584C3447:0x80000000::0" "0x584C3447:0x83307FFF::0" \
            "0x584C3447:0x84000000::1" "0x584C3447:0x8F307FFF::2" "0x584C3447:0x8F307FFF:0x00000000:0"; do
  IFS=: read -r lm lf lg want <<< "${spec}"
  got="$("${QEMU_ARM}" -cpu cortex-a7 -L "${EXT_ROOT}" \
    -E "PATH=${TMP_DIR}/qmock:/usr/bin:/bin" -E "DM_LM=${lm}" -E "DM_LF=${lf}" -E "DM_LG=${lg}" \
    "${EXT_ROOT}/bin/busybox.nosuid" sh "${EXT_ROOT}/usr/bin/gr4_wifi_lib.sh" tier)"
  [[ "${got}" == "${want}" ]] || { echo "FAIL: gr4_wifi_lib tier ${spec} got=${got}" >&2; exit 1; }
done
echo "  PASS: QEMU busybox ash gr4_wifi_lib.sh tier (6/6 G4LX states incl. F4 complement guard)"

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

    # Armed with mismatched 0x50ac1008 complement must fail closed (0 inferences).
    struct.pack_into("<3I", mm, 0x1000, 0x584C3447, 0x8F307FFF, 0x00000000)
    write_tx(mm, 4, 2, 1, 0x1111222233334444)
    st = run_camd("--exit-if-disabled", "--idle-sleep-ms", "10")
    assert st["inferences"] == 0 and st["hb_seq_final"] == 0, st

    # Armed with valid G4LX magic + flags + ~flags complement.
    struct.pack_into("<3I", mm, 0x1000, 0x584C3447, 0x8F307FFF, (~0x8F307FFF) & 0xFFFFFFFF)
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
#     against extracted lib/libc.so.6 (IPv4 accept/accept4 -> 6 setsockopt each = 12;
#     AF_UNIX accept -> 0 TCP setsockopt, proving F10 RTLD_NEXT + SO_TYPE + AF filter).
cat > "${TMP_DIR}/sock_probe.c" <<'C'
typedef unsigned short u16;
typedef unsigned int u32;
struct sockaddr_in { u16 family; u16 port; u32 addr; unsigned char pad[8]; };
struct sockaddr_un { u16 family; char path[108]; };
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
static void check_unix(void) {
    int s = socket(1, 1, 0);
    struct sockaddr_un u = {1, {0}};
    u.path[0] = 0; u.path[1] = 'g'; u.path[2] = 'r'; u.path[3] = '4'; u.path[4] = 'u';
    u32 ul = 2 + 5;
    if (s < 0 || bind(s, &u, ul) != 0 || listen(s, 4) != 0) _exit(8);
    int c = socket(1, 1, 0);
    if (c < 0 || connect(c, &u, ul) != 0) _exit(9);
    int p = accept(s, 0, 0);
    if (p < 0) _exit(10);
    close(p); close(c); close(s);
}
void probe_main(int argc, char **argv) __attribute__((noreturn));
void probe_main(int argc, char **argv) {
    int tuned = (argc > 1 && argv[1][0] == '1');
    check_one(0, tuned);
    check_one(1, tuned);
    check_unix();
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
# P1.1: verify camera's /bin/busybox symlink + `env` applet under QEMU ARMv7
# parses and exports LD_PRELOAD=/usr/lib/gr4-wifi/libgr4_wifi_sock.so cleanly.
[[ -L "${EXT_ROOT}/bin/busybox" || -x "${EXT_ROOT}/bin/busybox" ]]
BB_ENV_OUT="$("${QEMU_ARM}" -cpu cortex-a7 -L "${EXT_ROOT}" \
  "${EXT_ROOT}/bin/busybox.nosuid" env LD_PRELOAD=/usr/lib/gr4-wifi/libgr4_wifi_sock.so)"
printf '%s\n' "${BB_ENV_OUT}" | grep -qx 'LD_PRELOAD=/usr/lib/gr4-wifi/libgr4_wifi_sock.so'
grep -q '^OK$' "${TMP_DIR}/sp0.out" && grep -q '^OK$' "${TMP_DIR}/sp1.out"
C0="$(grep -c 'setsockopt(' "${TMP_DIR}/sp0.str" || true)"
C1="$(grep -c 'setsockopt(' "${TMP_DIR}/sp1.str" || true)"
[[ "${C0}" == "0" && "${C1}" == "12" ]] || { echo "FAIL: setsockopt off=${C0} on=${C1}" >&2; exit 1; }
echo "  PASS QEMU libgr4_wifi_sock.so (extracted, F10 RTLD_NEXT + /bin/busybox env): off setsockopt=${C0}, on setsockopt=${C1} (12 TCP + 0 AF_UNIX)"

# (e) Execute composed gr4-af-camd-start.sh under QEMU busybox ash with REAL stock
#     rootfs PATH (zero `devmem` mock!) + `/usr/bin/devmem2` mock & missing-devmem2 fail-closed check.
python3 -B - "${QEMU_ARM}" "${EXT_ROOT}" "${TMP_DIR}" <<'PY'
import os, pathlib, subprocess, sys
qemu, ext, tmp = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
launcher = (ext / "usr/bin/gr4-af-camd-start.sh").read_text()
assert "/usr/bin/devmem2" in launcher and "command -v devmem " not in launcher, "R2: launcher must use /usr/bin/devmem2"
# Confirm stock rootfs has /usr/bin/devmem2, /bin/sed, /bin/cat and ZERO devmem applet.
assert (ext / "usr/bin/devmem2").is_file(), "expected stock /usr/bin/devmem2"
assert (ext / "bin/sed").is_symlink() and (ext / "bin/cat").is_symlink(), "expected stock busybox sed/cat"
for d in ("bin", "sbin", "usr/bin", "usr/sbin"):
    assert not (ext / d / "devmem").exists() and not (ext / d / "devmem").is_symlink(), f"unexpected devmem in {d}"
sb = tmp / "af_sb"
sb.mkdir()
sb_bin = sb / "stock_bin"
sb_bin.mkdir()
bb = ext / "bin/busybox.nosuid"
# P2.4: wrap the camera's actual ARMv7 busybox.nosuid applets via qemu-arm
# (zero host sed/cat fallback, zero devmem applet).
for applet in ("cat", "sed"):
    wrap = sb_bin / applet
    wrap.write_text(f"#!/bin/sh\nexec '{qemu}' -cpu cortex-a7 -L '{ext}' '{bb}' {applet} \"$@\"\n")
    wrap.chmod(0o755)
(sb / "mounted").write_text("")
(sb / "q7").write_text("x")
log = sb / "invoked.log"
fake_camd = sb / "af-camd"
fake_camd.write_text(f"#!/bin/sh\necho \"$*\" >> '{log}'\n")
fake_camd.chmod(0o755)
fake_dm2 = sb / "devmem2"
fake_dm2.write_text(
    "#!/bin/sh\n"
    "PREFIX=\"${DM_PREFIX:-Read at address }\"\n"
    "case \"$1\" in\n"
    "  0x50AC1000|0x50ac1000) [ -n \"$DM_M\" ] && echo \"$PREFIX 0x50AC1000 (0xb6f00000): $DM_M\" || exit 1 ;;\n"
    "  0x50AC1004|0x50ac1004) [ -n \"$DM_F\" ] && echo \"$PREFIX 0x50AC1004 (0xb6f00004): $DM_F\" || exit 1 ;;\n"
    "  0x50AC1008|0x50ac1008) [ -n \"$DM_C\" ] && echo \"$PREFIX 0x50AC1008 (0xb6f00008): $DM_C\" || exit 1 ;;\n"
    "esac\n"
)
fake_dm2.chmod(0o755)
patched_l = (
    launcher
    .replace("/usr/bin/devmem2", str(fake_dm2))
    .replace("/tmp/mounted", str(sb / "mounted"))
    .replace("/tmp/startup_mode", str(sb / "startup_mode"))
    .replace("/usr/bin/af-camd", str(fake_camd))
    .replace("/usr/share/gr4-cfw/person_head_nano_v1.q7", str(sb / "q7"))
    .replace("/run/af-camd/", str(sb / "none/"))
    .replace(" >/dev/null 2>&1 &", " >/dev/null 2>&1")
)
lp = sb / "launcher.sh"
lp.write_text(patched_l)
lp.chmod(0o755)
# Real-stock-rootfs PATH test with MISSING devmem2 -> must exit 0 and NOT launch af-camd.
lp_nodm = sb / "launcher_nodm.sh"
lp_nodm.write_text(patched_l.replace(str(fake_dm2), str(sb / "missing_devmem2")))
lp_nodm.chmod(0o755)
subprocess.run(
    [qemu, "-cpu", "cortex-a7", "-L", str(ext),
     "-E", f"PATH={sb_bin}",
     str(bb), "sh", str(lp_nodm)],
    check=True, timeout=10,
)
assert not log.exists(), "R2: missing /usr/bin/devmem2 MUST fail closed with 0 af-camd exec"

for m, f, c_ovr, mode, prefix, expect in [
    ("0x00000000", "0x8F307FFF", None, "normal", "Read at address ", False),
    ("0x584C3447", "0x8F300000", None, "normal", "Read at address ", False),
    ("0x584C3447", "0x00007FFF", None, "normal", "Read at address ", False),
    ("0x584C3447", "0x80007FFF", "0x00000000", "normal", "Read at address ", False),
    ("0x584C3447", "0x80007FFF", None, "restrict", "Read at address ", False),
    ("0x584C3447", "0x80007FFF", None, "normal", "Read at address ", True),
    ("0x584C3447", "0x8F307FFF", None, "normal", "Value at address", True),
]:
    if log.exists():
        log.unlink()
    c_val = c_ovr if c_ovr is not None else f"0x{(~int(f, 16)) & 0xFFFFFFFF:08X}"
    (sb / "startup_mode").write_text(mode + "\n")
    subprocess.run(
        [qemu, "-cpu", "cortex-a7", "-L", str(ext),
         "-E", f"PATH={sb_bin}", "-E", f"DM_M={m}", "-E", f"DM_F={f}", "-E", f"DM_C={c_val}", "-E", f"DM_PREFIX={prefix}",
         str(bb), "sh", str(lp)],
        check=True, timeout=10,
    )
    assert log.exists() == expect, f"launcher G4LX={m}/{f}/{c_val}/{mode}/{prefix} expect={expect}"

# Also execute the exact composed /tmp/mounted -> gr4-af-camd-start.sh snippet
# from extracted etc/rc.local for both GR4_UI_T2=0 and GR4_UI_T2=1.
rc = (ext / "etc/rc.local").read_text()
i0 = rc.index('if [ "$GR4_UI_T2" = "1" ]; then\n    until [ -f "/tmp/mounted" ]')
i1 = rc.index("gr4-af-camd-start.sh || true", i0) + len("gr4-af-camd-start.sh || true")
snip = rc[i0:i1].replace("/tmp/mounted", str(sb / "mounted")).replace("/usr/bin/gr4-af-camd-start.sh", str(lp))
(sb / "startup_mode").write_text("normal\n")
for ui_t2 in ("0", "1"):
    if log.exists():
        log.unlink()
    subprocess.run(
        [qemu, "-cpu", "cortex-a7", "-L", str(ext),
         "-E", f"PATH={sb_bin}", "-E", f"GR4_UI_T2={ui_t2}",
         "-E", "DM_M=0x584C3447", "-E", "DM_F=0x80007FFF", "-E", "DM_C=0x7FFF8000",
         str(bb), "sh", "-c", snip],
        check=True, timeout=10,
    )
    assert log.exists(), f"rc.local snippet failed to launch af-camd for GR4_UI_T2={ui_t2}"
print("  PASS QEMU busybox ash gr4-af-camd-start.sh R2 /usr/bin/devmem2 + ~flags gate (7/7 + missing-devmem2) + rc.local UI_T2=0/1")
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
echo "ALL GR4-CFW v1.21-gr4.3 RELEASE CHECKS PASSED"
