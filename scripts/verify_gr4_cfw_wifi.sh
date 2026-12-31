#!/usr/bin/env bash
# Deterministic verification gate for the Ricoh GR IV (KB636, v1.21) Pillar-4
# Wi-Fi & GR World AP=6 RO code cave (0x54460000, 4 A7RTOS BL hunks),
# freestanding ARMv7 soft-float LD_PRELOAD shim (libgr4_wifi_sock.so), and
# Core 3 Linux INITFS transforms (WF-LX-T1-01..07, WF-LX-T2-01).
#
# Usage:
#   ./scripts/verify_gr4_cfw_wifi.sh [--require-fw] [--skip-cargo]
#
# Honors GR_FW_DIR (pointing at the directory holding gr4_full.bin, or its
# parent holding unpacked/gr4_full.bin and gr4_rootfs/), QEMU_ARM (defaults to
# qemu-arm on PATH or ~/.local/bin/qemu-arm), and CARGO_TOOLCHAIN (e.g.
# "+1.93.0" or "+1.101.0").

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

REQUIRE_FW="${GR4_REQUIRE_FW:-0}"
SKIP_CARGO=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --require-fw)
      REQUIRE_FW=1
      shift
      ;;
    --skip-cargo)
      SKIP_CARGO=1
      shift
      ;;
    *)
      echo "usage: $0 [--require-fw] [--skip-cargo]" >&2
      exit 2
      ;;
  esac
done

export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}"
export RUST_TEST_THREADS="${RUST_TEST_THREADS:-8}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-8}"

CARGO_ARGS=()
if [[ -n "${CARGO_TOOLCHAIN:-}" ]]; then
  CARGO_ARGS+=("${CARGO_TOOLCHAIN}")
fi

find_tool() {
  local name="$1"
  command -v "${name}-19" || command -v "${name}-18" || command -v "${name}"
}

CLANG="${CLANG:-$(find_tool clang)}"
READELF="${READELF:-$(find_tool llvm-readelf)}"
OBJDUMP="${OBJDUMP:-$(find_tool llvm-objdump)}"
LLVM_NM="${LLVM_NM:-$(find_tool llvm-nm)}"

LLD_CMD=()
if [[ -n "${LLD:-}" ]]; then
  # shellcheck disable=SC2206
  LLD_CMD=(${LLD})
elif command -v ld.lld-19 >/dev/null 2>&1; then
  LLD_CMD=(ld.lld-19)
elif command -v ld.lld-18 >/dev/null 2>&1; then
  LLD_CMD=(ld.lld-18)
elif command -v ld.lld >/dev/null 2>&1; then
  LLD_CMD=(ld.lld)
else
  SYSROOT="$(rustc --print sysroot)"
  HOST_TRIPLE="$(rustc -vV | awk '/^host:/ {print $2}')"
  LLVM_BIN="${SYSROOT}/lib/rustlib/${HOST_TRIPLE}/bin"
  if [[ -x "${LLVM_BIN}/gcc-ld/ld.lld" ]]; then
    LLD_CMD=("${LLVM_BIN}/gcc-ld/ld.lld")
  else
    LLD_CMD=("${LLVM_BIN}/rust-lld" -flavor gnu)
  fi
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/gr4_cfw_wifi_verify.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "=== [1/6] Reproducible cave + libgr4_wifi_sock.so build (dual isolated dirs) ==="
"${REPO_ROOT}/fw/hooks/ricoh-gr-iv/wifi/build.sh" "${TMP_DIR}/a"
"${REPO_ROOT}/fw/hooks/ricoh-gr-iv/wifi/build.sh" "${TMP_DIR}/b"
cmp "${TMP_DIR}/a/gr4_wifi_cave.bin" "${TMP_DIR}/b/gr4_wifi_cave.bin"
cmp "${TMP_DIR}/a/libgr4_wifi_sock.so" "${TMP_DIR}/b/libgr4_wifi_sock.so"

echo "=== [2/6] ELF section, ISA, symbol, SHA-256 & keepalive-timeline audit ==="
"${READELF}" -S -W "${TMP_DIR}/a/gr4_wifi_cave.elf" > "${TMP_DIR}/cave_sections.txt"
"${LLVM_NM}" -n "${TMP_DIR}/a/gr4_wifi_cave.elf" > "${TMP_DIR}/cave_nm.txt"
"${OBJDUMP}" -d --triple=armv7a-none-eabi --mcpu=cortex-a7 \
  --mattr=-vfp2,-vfp3,-vfp4,-neon \
  "${TMP_DIR}/a/gr4_wifi_cave.elf" > "${TMP_DIR}/cave_dis.txt"

"${READELF}" -S -l -d -W "${TMP_DIR}/a/libgr4_wifi_sock.so" > "${TMP_DIR}/so_readelf.txt"
"${LLVM_NM}" -D "${TMP_DIR}/a/libgr4_wifi_sock.so" > "${TMP_DIR}/so_nm.txt"
"${OBJDUMP}" -d "${TMP_DIR}/a/libgr4_wifi_sock.so" > "${TMP_DIR}/so_dis.txt"

python3 -B - "${REPO_ROOT}" "${TMP_DIR}" <<'PY'
import hashlib
import json
import pathlib
import re
import struct
import sys

root = pathlib.Path(sys.argv[1])
tmp = pathlib.Path(sys.argv[2])
manifest = json.loads((root / "fw/hooks/ricoh-gr-iv/wifi/manifest.json").read_text("utf-8"))
rs_text = (root / "fw/hooks/src/targets/ricoh_gr4_cfw_wifi.rs").read_text("utf-8")

def extract_rs_bytes(name: str, exp_len: int) -> bytes:
    m = re.search(rf"pub const {name}: \[u8; {exp_len}\] = \[(.*?)\];", rs_text, re.S)
    assert m is not None, f"{name}[{exp_len}] not found in ricoh_gr4_cfw_wifi.rs"
    return bytes(int(tok, 16) for tok in re.findall(r"0x[0-9a-fA-F]{2}", m.group(1)))

# 1. Cave size & SHA-256 vs manifest and Rust array.
cave_bin = (tmp / "a/gr4_wifi_cave.bin").read_bytes()
cave_sha = hashlib.sha256(cave_bin).hexdigest()
exp_cave_len = manifest["cave"]["byte_len"]
exp_cave_sha = manifest["cave"]["sha256"]
assert len(cave_bin) == exp_cave_len == 676 <= manifest["cave"]["reserved_bytes"]
assert cave_sha == exp_cave_sha, f"cave sha {cave_sha} != {exp_cave_sha}"
assert extract_rs_bytes("GR4_WIFI_CAVE_BYTES", exp_cave_len) == cave_bin
assert f'"{exp_cave_sha}"' in rs_text

# 2. Single allocatable .text AX section at 0x54460000; zero forbidden sections.
forbidden_secs = {
    ".data", ".bss", ".rodata", ".got", ".got.plt", ".plt",
    ".init_array", ".fini_array", ".rw_forbidden", ".ARM.exidx", ".ARM.extab",
}
alloc_secs = []
for line in (tmp / "cave_sections.txt").read_text("utf-8").splitlines():
    sm = re.match(
        r"\s*\[\s*\d+\]\s+(\S+)\s+(\S+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+\S+\s+([A-Z]*)",
        line,
    )
    if not sm:
        continue
    name, _typ, addr, _off, size, flags = sm.groups()
    if name in forbidden_secs:
        raise SystemExit(f"FAIL: forbidden cave section {name}")
    if "A" in flags:
        alloc_secs.append((name, int(addr, 16), int(size, 16), flags))
assert alloc_secs == [(".text", 0x54460000, exp_cave_len, "AX")], f"bad alloc: {alloc_secs}"

# 3. Symbols match manifest 1:1 and zero undefined symbols.
syms = {}
allowed_ext = set()
for line in (tmp / "cave_nm.txt").read_text("utf-8").splitlines():
    parts = line.split()
    if len(parts) == 2 and parts[0] == "U":
        raise SystemExit(f"FAIL: undefined cave symbol {parts[1]}")
    if len(parts) == 3:
        addr, kind, name = int(parts[0], 16), parts[1], parts[2]
        if kind in ("T", "t") and not name.startswith("$") and not name.startswith(".L"):
            syms[name] = f"0x{addr:08x}"
        elif kind == "A" and name.startswith("stock_"):
            allowed_ext.add(addr)
assert syms == manifest["cave"]["symbols"], f"symbols mismatch: {syms}"

# 4. Pure A32 ISA audit: 0 <unknown>, 0 VFP/NEON/coproc/BLX/svc/bkpt/udf.
bad_re = re.compile(r"^(<unknown>|v[a-z]|blx|mrc|mcr|mrrc|mcrr|cdp|ldc|stc|svc|smc|hvc|bkpt|udf|f[a-z])")
insn_count = 0
for line in (tmp / "cave_dis.txt").read_text("utf-8").splitlines():
    dm = re.match(r"^\s*([0-9a-f]{8}):\s+([0-9a-f]{8})\s+(\S+)", line)
    if not dm:
        continue
    insn_count += 1
    if bad_re.match(dm.group(3)):
        raise SystemExit(f"FAIL: forbidden instruction: {line}")
assert insn_count == exp_cave_len // 4 == manifest["cave"]["insn_count"], f"insns={insn_count}"

ext_branches = 0
for off in range(0, exp_cave_len, 4):
    w = struct.unpack_from("<I", cave_bin, off)[0]
    if (w >> 28) != 0xF and ((w >> 24) & 0xF) in (0xA, 0xB):
        imm = w & 0xFFFFFF
        if imm & 0x800000:
            imm -= 0x1000000
        tgt = 0x54460000 + off + 8 + (imm << 2)
        if not (0x54460000 <= tgt < 0x54460000 + exp_cave_len):
            assert tgt in allowed_ext, f"unexpected external branch {tgt:#x} at +{off:#x}"
            ext_branches += 1

# 5. All 4 hunk BL encodings (with signed 24-bit range) & stock SHA-256s.
hunks = manifest["hunks"]
assert len(hunks) == 4
for h in hunks:
    va = int(h["va"], 16)
    shim_va = int(syms[h["shim"]], 16)
    assert int(h["shim_va"], 16) == shim_va
    stock = bytes.fromhex(h["expected_stock_hex"])
    assert len(stock) == 4 and hashlib.sha256(stock).hexdigest() == h["expected_stock_sha256"]
    target_va = int(h["veneer_va"], 16) if "veneer_va" in h else shim_va
    diff = target_va - (va + 8)
    assert diff % 4 == 0
    imm = diff >> 2
    assert -(1 << 23) <= imm < (1 << 23), f"{h['id']} branch out of range: {imm}"
    exp_repl = struct.pack("<I", 0xEB000000 | (imm & 0xFFFFFF))
    assert h["replacement_hex"] == exp_repl.hex(), f"{h['id']} repl mismatch"

# 6. libgr4_wifi_sock.so audit (pinned bytes + freshly rebuilt bytes).
shim = manifest["sock_shim"]
exp_so_len = shim["byte_len"]
exp_so_sha = shim["sha256"]
pinned_so = extract_rs_bytes("LIBGR4_WIFI_SOCK_BYTES", exp_so_len)
assert hashlib.sha256(pinned_so).hexdigest() == exp_so_sha
pinned_so_path = tmp / "pinned_libgr4_wifi_sock.so"
pinned_so_path.write_bytes(pinned_so)
pinned_so_path.chmod(0o755)

rebuilt_so = (tmp / "a/libgr4_wifi_sock.so").read_bytes()
rebuilt_sha = hashlib.sha256(rebuilt_so).hexdigest()
assert len(rebuilt_so) == exp_so_len == 3372, f"rebuilt so len={len(rebuilt_so)}"
assert struct.unpack_from("<I", rebuilt_so, 36)[0] == 0x05000200
lp_len = shim["load_prefix_len"]
assert hashlib.sha256(pinned_so[:lp_len]).hexdigest() == shim["load_prefix_sha256"]
assert rebuilt_so[:lp_len] == pinned_so[:lp_len], "rebuilt PT_LOAD prefix differs from pinned"
if rebuilt_sha != exp_so_sha:
    # Only allow the non-alloc .comment section (LLD version banner) to differ.
    cm = re.search(
        r"\.comment\s+PROGBITS\s+[0-9a-f]+\s+([0-9a-f]+)\s+([0-9a-f]+)",
        (tmp / "so_readelf.txt").read_text("utf-8"),
    )
    assert cm is not None, f"so sha mismatch {rebuilt_sha} != {exp_so_sha}"
    c_off, c_sz = int(cm.group(1), 16), int(cm.group(2), 16)
    outside = [i for i in range(exp_so_len) if rebuilt_so[i] != pinned_so[i] and not (c_off <= i < c_off + c_sz)]
    assert not outside, f"so differs outside .comment at {outside[:8]}"
    so_match = f"PT_LOAD+non-comment exact (rebuilt {rebuilt_sha[:12]}, pinned {exp_so_sha[:12]})"
else:
    so_match = f"byte-exact {exp_so_sha}"

so_re = (tmp / "so_readelf.txt").read_text("utf-8")
assert "VERSYM" not in so_re and "INIT_ARRAY" not in so_re and "(INIT)" not in so_re
assert re.search(r"GNU_STACK\s+\S+\s+\S+\s+\S+\s+\S+\s+\S+\s+RW\s+", so_re), "GNU_STACK must be RW"
assert "(SONAME)" in so_re and "[libgr4_wifi_sock.so]" in so_re

exports, undef = [], []
for line in (tmp / "so_nm.txt").read_text("utf-8").splitlines():
    parts = line.split()
    if len(parts) == 2 and parts[0] == "U":
        undef.append(parts[1])
    elif len(parts) == 3 and parts[1] == "T":
        exports.append(parts[2])
assert sorted(exports) == shim["exports"], f"exports={exports}"
assert sorted(undef) == shim["undefined"], f"undef={undef}"

so_dis = (tmp / "so_dis.txt").read_text("utf-8")
assert "#0x61a8" in so_dis and "#0x3a98" not in so_dis, "TCP_USER_TIMEOUT=25000 (0x61a8) missing"

# Extract GR4_WIFI_LIB_SH for QEMU G4LX gating check.
hm = re.search(r'pub const GR4_WIFI_LIB_SH: &str = r##"(.*?)"##;', rs_text, re.S)
assert hm is not None, "GR4_WIFI_LIB_SH not found"
(tmp / "gr4_wifi_lib.sh").write_text(hm.group(1), "utf-8")
(tmp / "gr4_wifi_lib.sh").chmod(0o755)

# 7. Exact Linux 5.15 tcp_keepalive_timer() timeline (HZ=100).
opts = shim["options"]
hz = 100
t_j, probes, times = opts["TCP_KEEPIDLE"] * hz, 0, []
utmo_j = opts["TCP_USER_TIMEOUT"] * hz // 1000
while not (t_j >= utmo_j and probes > 0):
    probes += 1
    times.append(t_j / hz)
    t_j += opts["TCP_KEEPINTVL"] * hz
assert times == [10.0, 13.0, 16.0, 19.0, 22.0] and t_j / hz == 25.0
assert opts["TCP_KEEPIDLE"] + opts["TCP_KEEPCNT"] * opts["TCP_KEEPINTVL"] == 25

print(
    f"[PASS] cave={len(cave_bin)} B sha256={cave_sha}, {insn_count} pure A32 insns, "
    f"single .text AX, 0 VFP/NEON/BLX/unknown, {ext_branches} ext branches, "
    f"{len(syms)} symbols, 4/4 hunks OK"
)
print(
    f"[PASS] libgr4_wifi_sock.so={exp_so_len} B ({so_match}), e_flags=0x05000200, "
    f"GNU_STACK=RW, no VERSYM/INIT, exports={sorted(exports)}, undef={undef}, "
    f"TCP_USER_TIMEOUT=25000 (5 probes @ 10/13/16/19/22s, RST @ 25s)"
)
PY

resolve_rootfs() {
  if [[ -z "${GR_FW_DIR:-}" ]]; then
    return 1
  fi
  if [[ -d "${GR_FW_DIR}/gr4_rootfs" ]]; then
    printf '%s\n' "${GR_FW_DIR}/gr4_rootfs"
    return 0
  fi
  local parent
  parent="$(dirname "${GR_FW_DIR}")"
  if [[ -d "${parent}/gr4_rootfs" ]]; then
    printf '%s\n' "${parent}/gr4_rootfs"
    return 0
  fi
  return 1
}

echo "=== [3/6] QEMU ARMv7 Cortex-A7 LD_PRELOAD test (libgr4_wifi_sock.so) ==="
ROOTFS="$(resolve_rootfs || true)"
if [[ -z "${ROOTFS}" ]]; then
  if [[ "${REQUIRE_FW}" -eq 1 ]]; then
    echo "FAIL: --require-fw set but gr4_rootfs not found (GR_FW_DIR=${GR_FW_DIR:-unset})" >&2
    exit 1
  fi
  echo "    [SKIP] GR_FW_DIR/gr4_rootfs not set"
else
  QEMU_ARM="${QEMU_ARM:-$(command -v qemu-arm || true)}"
  if [[ -z "${QEMU_ARM}" && -x "${HOME}/.local/bin/qemu-arm" ]]; then
    QEMU_ARM="${HOME}/.local/bin/qemu-arm"
  fi
  if [[ -z "${QEMU_ARM}" ]]; then
    echo "FAIL: qemu-arm not found (run ./scripts/bootstrap_qemu.sh)" >&2
    exit 1
  fi

  cat > "${TMP_DIR}/sock_probe.c" <<'C'
/* Freestanding-entry ARMv7 soft-float probe dynamically linked against
 * stock Core 3 glibc 2.35 (libc.so.6 + /lib/ld-linux.so.3). Calls accept()
 * and accept4() through the PLT so LD_PRELOAD interposition is exercised. */
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;

extern int *__errno_location(void);
extern int socket(int domain, int type, int protocol);
extern int bind(int fd, const void *addr, u32 addrlen);
extern int listen(int fd, int backlog);
extern int connect(int fd, const void *addr, u32 addrlen);
extern int accept(int fd, void *addr, u32 *addrlen);
extern int accept4(int fd, void *addr, u32 *addrlen, int flags);
extern int getsockname(int fd, void *addr, u32 *addrlen);
extern int getsockopt(int fd, int level, int optname, void *optval, u32 *optlen);
extern int close(int fd);
extern int unlink(const char *path);
extern int write(int fd, const void *buf, u32 count);
extern void _exit(int status) __attribute__((noreturn));

#define AF_UNIX          1
#define AF_INET          2
#define AF_INET6         10
#define SOCK_STREAM      1
#define SOCK_NONBLOCK    0x00000800
#define SOCK_CLOEXEC     0x00080000
#define SOL_SOCKET       1
#define SO_KEEPALIVE     9
#define IPPROTO_TCP      6
#define TCP_NODELAY      1
#define TCP_KEEPIDLE     4
#define TCP_KEEPINTVL    5
#define TCP_KEEPCNT      6
#define TCP_USER_TIMEOUT 18
#define EBADF            9
#define EAGAIN           11

struct sa_in {
    u16 family;
    u16 port;
    u8 addr[4];
    u8 zero[8];
};

struct sa_in6 {
    u16 family;
    u16 port;
    u32 flowinfo;
    u8 addr[16];
    u32 scope_id;
};

struct sa_un {
    u16 family;
    char path[108];
};

static u32 slen(const char *s) {
    u32 n = 0;
    while (s[n]) n++;
    return n;
}

static void put_s(const char *s) { (void)write(1, s, slen(s)); }

static void put_i(int v) {
    char buf[16];
    int i = 15;
    unsigned int u = v < 0 ? (unsigned int)(-v) : (unsigned int)v;
    buf[i--] = '\0';
    if (u == 0) buf[i--] = '0';
    while (u > 0) { buf[i--] = (char)('0' + (u % 10)); u /= 10; }
    if (v < 0) buf[i--] = '-';
    put_s(&buf[i + 1]);
}

static void fail(const char *msg, int got, int exp) {
    put_s("FAIL "); put_s(msg);
    put_s(" got="); put_i(got);
    put_s(" exp="); put_i(exp);
    put_s("\n");
    _exit(1);
}

static int get_opt(int fd, int level, int opt, const char *label) {
    int val = -12345;
    u32 len = (u32)sizeof(val);
    if (getsockopt(fd, level, opt, &val, &len) != 0) {
        fail(label, *__errno_location(), 0);
    }
    return val;
}

static void check_tcp(int fd, int tuned, const char *tag) {
    int nd = get_opt(fd, IPPROTO_TCP, TCP_NODELAY, "TCP_NODELAY");
    int ka = get_opt(fd, SOL_SOCKET, SO_KEEPALIVE, "SO_KEEPALIVE");
    int ki = get_opt(fd, IPPROTO_TCP, TCP_KEEPIDLE, "TCP_KEEPIDLE");
    int kv = get_opt(fd, IPPROTO_TCP, TCP_KEEPINTVL, "TCP_KEEPINTVL");
    int kc = get_opt(fd, IPPROTO_TCP, TCP_KEEPCNT, "TCP_KEEPCNT");
    int ut = get_opt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, "TCP_USER_TIMEOUT");
    put_s("TCP "); put_s(tag);
    put_s(" fd="); put_i(fd);
    put_s(" nd="); put_i(nd);
    put_s(" ka="); put_i(ka);
    put_s(" ki="); put_i(ki);
    put_s(" kv="); put_i(kv);
    put_s(" kc="); put_i(kc);
    put_s(" ut="); put_i(ut);
    put_s("\n");
    if (tuned) {
        if (nd != 1) fail("nd", nd, 1);
        if (ka != 1) fail("ka", ka, 1);
        if (ki != 10) fail("ki", ki, 10);
        if (kv != 3) fail("kv", kv, 3);
        if (kc != 5) fail("kc", kc, 5);
        if (ut != 25000) fail("ut", ut, 25000);
    } else {
        if (nd != 0) fail("stock_nd", nd, 0);
        if (ka != 0) fail("stock_ka", ka, 0);
        if (ut != 0) fail("stock_ut", ut, 0);
    }
}

static void zero_mem(void *p, u32 n) {
    volatile u8 *b = (volatile u8 *)p;
    for (u32 i = 0; i < n; i++) b[i] = 0;
}

static void test_ipv4(int tuned) {
    struct sa_in a;
    zero_mem(&a, sizeof(a));
    a.family = AF_INET;
    a.addr[0] = 127; a.addr[3] = 1;
    int s = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
    if (s < 0) fail("v4_socket", *__errno_location(), 0);
    if (bind(s, &a, sizeof(a)) != 0) fail("v4_bind", *__errno_location(), 0);
    if (listen(s, 4) != 0) fail("v4_listen", *__errno_location(), 0);
    u32 alen = sizeof(a);
    if (getsockname(s, &a, &alen) != 0) fail("v4_gsn", *__errno_location(), 0);

    /* Non-blocking EAGAIN on both accept and accept4. */
    *__errno_location() = 0;
    if (accept(s, 0, 0) != -1 || *__errno_location() != EAGAIN)
        fail("accept_eagain", *__errno_location(), EAGAIN);
    *__errno_location() = 0;
    if (accept4(s, 0, 0, SOCK_CLOEXEC) != -1 || *__errno_location() != EAGAIN)
        fail("accept4_eagain", *__errno_location(), EAGAIN);

    for (int use4 = 0; use4 < 2; use4++) {
        int c = socket(AF_INET, SOCK_STREAM, 0);
        if (c < 0) fail("v4_csock", *__errno_location(), 0);
        if (connect(c, &a, sizeof(a)) != 0) fail("v4_conn", *__errno_location(), 0);
        *__errno_location() = 77;
        int afd = use4 ? accept4(s, 0, 0, SOCK_CLOEXEC) : accept(s, 0, 0);
        if (afd < 0) fail("v4_accept", *__errno_location(), 0);
        if (*__errno_location() != 77) fail("v4_errno_preserved", *__errno_location(), 77);
        check_tcp(afd, tuned, use4 ? "v4_accept4" : "v4_accept");
        close(afd);
        close(c);
    }
    close(s);
}

static void test_ipv6(int tuned) {
    struct sa_in6 a;
    zero_mem(&a, sizeof(a));
    a.family = AF_INET6;
    a.addr[15] = 1;
    int s = socket(AF_INET6, SOCK_STREAM, 0);
    if (s < 0) fail("v6_socket", *__errno_location(), 0);
    if (bind(s, &a, sizeof(a)) != 0) fail("v6_bind", *__errno_location(), 0);
    if (listen(s, 4) != 0) fail("v6_listen", *__errno_location(), 0);
    u32 alen = sizeof(a);
    if (getsockname(s, &a, &alen) != 0) fail("v6_gsn", *__errno_location(), 0);

    for (int use4 = 0; use4 < 2; use4++) {
        int c = socket(AF_INET6, SOCK_STREAM, 0);
        if (c < 0) fail("v6_csock", *__errno_location(), 0);
        if (connect(c, &a, sizeof(a)) != 0) fail("v6_conn", *__errno_location(), 0);
        int afd = use4 ? accept4(s, 0, 0, SOCK_CLOEXEC) : accept(s, 0, 0);
        if (afd < 0) fail("v6_accept", *__errno_location(), 0);
        check_tcp(afd, tuned, use4 ? "v6_accept4" : "v6_accept");
        close(afd);
        close(c);
    }
    close(s);
}

static void test_unix(const char *path) {
    struct sa_un a;
    zero_mem(&a, sizeof(a));
    a.family = AF_UNIX;
    u32 n = slen(path);
    if (n >= sizeof(a.path)) fail("un_path_len", (int)n, 107);
    for (u32 i = 0; i < n; i++) a.path[i] = path[i];
    (void)unlink(path);
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0) fail("un_socket", *__errno_location(), 0);
    if (bind(s, &a, 2 + n + 1) != 0) fail("un_bind", *__errno_location(), 0);
    if (listen(s, 4) != 0) fail("un_listen", *__errno_location(), 0);
    for (int use4 = 0; use4 < 2; use4++) {
        int c = socket(AF_UNIX, SOCK_STREAM, 0);
        if (c < 0) fail("un_csock", *__errno_location(), 0);
        if (connect(c, &a, 2 + n + 1) != 0) fail("un_conn", *__errno_location(), 0);
        int afd = use4 ? accept4(s, 0, 0, SOCK_CLOEXEC) : accept(s, 0, 0);
        if (afd < 0) fail("un_accept", *__errno_location(), 0);
        int ka = get_opt(afd, SOL_SOCKET, SO_KEEPALIVE, "un_ka");
        if (ka != 0) fail("un_ka_nonzero", ka, 0);
        put_s("UNIX "); put_s(use4 ? "accept4" : "accept");
        put_s(" fd="); put_i(afd); put_s(" ka="); put_i(ka); put_s("\n");
        close(afd);
        close(c);
    }
    close(s);
    (void)unlink(path);
}

void probe_main(long *sp) __attribute__((noreturn, used));
void probe_main(long *sp) {
    long argc = sp[0];
    char **argv = (char **)(sp + 1);
    if (argc != 3) fail("argc", (int)argc, 3);
    int tuned = (argv[1][0] == 't');

    *__errno_location() = 0;
    if (accept(-1, 0, 0) != -1 || *__errno_location() != EBADF)
        fail("accept_ebadf", *__errno_location(), EBADF);
    *__errno_location() = 0;
    if (accept4(-1, 0, 0, 0) != -1 || *__errno_location() != EBADF)
        fail("accept4_ebadf", *__errno_location(), EBADF);

    if (argv[1][0] == 'u') {
        test_unix(argv[2]);
    } else {
        test_ipv4(tuned);
        test_ipv6(tuned);
        test_unix(argv[2]);
    }
    put_s("PROBE_OK\n");
    _exit(0);
}

__attribute__((naked, noreturn)) void _start(void) {
    __asm__ volatile(
        "mov r0, sp\n"
        "bic r1, r0, #7\n"
        "mov sp, r1\n"
        "bl probe_main\n"
    );
}
C

  "${CLANG}" \
    --target=armv7-unknown-linux-gnueabi \
    -mthumb -mcpu=cortex-a7 -mfloat-abi=soft -mfpu=none \
    -ffreestanding -nostdlib -fPIE -O2 -Wall -Wextra -Werror \
    -c "${TMP_DIR}/sock_probe.c" -o "${TMP_DIR}/sock_probe.o"
  "${LLD_CMD[@]}" \
    -pie -nostdlib -e _start \
    -dynamic-linker /lib/ld-linux.so.3 \
    "${TMP_DIR}/sock_probe.o" "${ROOTFS}/lib/libc.so.6" \
    -o "${TMP_DIR}/sock_probe"

  # Gate LD_PRELOAD through the real extracted gr4_wifi_lib.sh `tier` reader.
  mkdir -p "${TMP_DIR}/qmock"
  cat > "${TMP_DIR}/qmock/devmem2" <<'SH'
#!/bin/sh
case "$1" in
  0x50ac1000) echo "Read at address  0x50AC1000 (0xb6f00000): ${DM_LM}" ;;
  0x50ac1004) echo "Read at address  0x50AC1004 (0xb6f00004): ${DM_LF}" ;;
  0x50ac1008)
    _fh="0x${DM_LF#0x}"; _fh="${_fh%????}"; _fl="0x${DM_LF#0x????}"
    printf 'Read at address  0x50AC1008 (0xb6f00008): 0x%04X%04X\n' $((_fh ^ 65535)) $((_fl ^ 65535))
    ;;
esac
SH
  chmod +x "${TMP_DIR}/qmock/devmem2"

  run_qemu_case() {
    local label="$1" lm="$2" lf="$3" exp_tier="$4" so_path="$5" mode="$6" exp_setsockopt="$7"
    local tier wf_preload out_f str_f sock_p
    tier="$(PATH="${TMP_DIR}/qmock:${PATH}" DM_LM="${lm}" DM_LF="${lf}" /bin/sh "${TMP_DIR}/gr4_wifi_lib.sh" tier)"
    if [[ "${tier}" != "${exp_tier}" ]]; then
      echo "FAIL: ${label} tier=${tier} != ${exp_tier}" >&2
      exit 1
    fi
    wf_preload=""
    if [[ "${tier}" -ge 1 && -r "${so_path}" ]]; then
      wf_preload="${so_path}"
    fi
    out_f="${TMP_DIR}/q_${label}.out"
    str_f="${TMP_DIR}/q_${label}.strace"
    sock_p="${TMP_DIR}/u_${label}.sock"
    if [[ -n "${wf_preload}" ]]; then
      "${QEMU_ARM}" -cpu cortex-a7 -L "${ROOTFS}" -strace \
        -E "LD_PRELOAD=${wf_preload}" \
        -E "LD_BIND_NOW=1" \
        "${TMP_DIR}/sock_probe" "${mode}" "${sock_p}" > "${out_f}" 2> "${str_f}"
    else
      "${QEMU_ARM}" -cpu cortex-a7 -L "${ROOTFS}" -strace \
        -E "LD_BIND_NOW=1" \
        "${TMP_DIR}/sock_probe" "${mode}" "${sock_p}" > "${out_f}" 2> "${str_f}"
    fi
    grep -q '^PROBE_OK$' "${out_f}"
    local cnt
    cnt="$(grep -c 'setsockopt(' "${str_f}" || true)"
    if [[ "${cnt}" != "${exp_setsockopt}" ]]; then
      echo "FAIL: ${label} setsockopt count=${cnt} != ${exp_setsockopt}" >&2
      cat "${out_f}" >&2
      grep 'setsockopt(' "${str_f}" >&2 || true
      exit 1
    fi
    echo "    [PASS] qemu ${label}: G4LX=${lm}/${lf} -> WF_TIER=${tier}, setsockopt=${cnt}"
  }

  # 4 IP accepts (v4 accept, v4 accept4, v6 accept, v6 accept4) * 6 opts = 24; AF_UNIX = 0.
  run_qemu_case "off_master" "0x584C3447" "0x80000000" 0 "${TMP_DIR}/pinned_libgr4_wifi_sock.so" stock 0
  run_qemu_case "off_batt"   "0x584C3447" "0x83000000" 0 "${TMP_DIR}/pinned_libgr4_wifi_sock.so" stock 0
  run_qemu_case "off_b27"    "0x584C3447" "0x88000000" 0 "${TMP_DIR}/pinned_libgr4_wifi_sock.so" stock 0
  run_qemu_case "off_magic"  "0x00000000" "0x8C000000" 0 "${TMP_DIR}/pinned_libgr4_wifi_sock.so" stock 0
  run_qemu_case "on_t1"      "0x584C3447" "0x84000000" 1 "${TMP_DIR}/pinned_libgr4_wifi_sock.so" tuned 24
  run_qemu_case "on_t2"      "0x584C3447" "0x8C000000" 2 "${TMP_DIR}/pinned_libgr4_wifi_sock.so" tuned 24
  run_qemu_case "on_unix"    "0x584C3447" "0x8C000000" 2 "${TMP_DIR}/pinned_libgr4_wifi_sock.so" unix  0
  if ! cmp -s "${TMP_DIR}/pinned_libgr4_wifi_sock.so" "${TMP_DIR}/a/libgr4_wifi_sock.so"; then
    run_qemu_case "on_rebuilt" "0x584C3447" "0x8C000000" 2 "${TMP_DIR}/a/libgr4_wifi_sock.so" tuned 24
  fi

  # Confirm sock_probe imports versioned accept@GLIBC_2.4 (matching stock webapid)
  # and stock glibc 2.35 ld-linux.so.3 maps libgr4_wifi_sock.so cleanly ahead of
  # libc.so.6 for both stock run_app and stock webapid.
  "${LLVM_NM}" -D "${TMP_DIR}/sock_probe" > "${TMP_DIR}/probe_nm.txt"
  "${LLVM_NM}" -D "${ROOTFS}/usr/bin/webapid" > "${TMP_DIR}/webapid_nm.txt"
  grep -q 'accept@GLIBC_2\.4' "${TMP_DIR}/probe_nm.txt"
  grep -q 'accept@GLIBC_2\.4' "${TMP_DIR}/webapid_nm.txt"
  for target in run_app webapid; do
    ldd_out="${TMP_DIR}/ldd_${target}.out"
    "${QEMU_ARM}" -cpu cortex-a7 -L "${ROOTFS}" \
      -E "LD_PRELOAD=${TMP_DIR}/pinned_libgr4_wifi_sock.so" \
      -E "LD_BIND_NOW=1" \
      -E "LD_WARN=1" \
      "${ROOTFS}/lib/ld-linux.so.3" --list "${ROOTFS}/usr/bin/${target}" > "${ldd_out}" 2>&1
    grep -q 'pinned_libgr4_wifi_sock.so' "${ldd_out}"
    if grep -qE 'undefined symbol|not found|ERROR:' "${ldd_out}"; then
      echo "FAIL: ld-linux.so.3 warning on ${target}:" >&2
      cat "${ldd_out}" >&2
      exit 1
    fi
    echo "    [PASS] qemu ld-linux.so.3 --list + LD_PRELOAD OK on stock ${target}"
  done
fi

if [[ "${SKIP_CARGO}" -eq 1 ]]; then
  echo "=== [4/6]..[6/6] Skipped (--skip-cargo) ==="
  exit 0
fi

echo "=== [4/6] gr-fw & gr-fw-hooks tests, no_std & GPL-isolation check ==="
cargo "${CARGO_ARGS[@]}" test -p gr-fw --test ricoh_gr4_cfw_spec_and_safety
cargo "${CARGO_ARGS[@]}" test -p gr-fw-hooks --lib ricoh_gr4_cfw
cargo "${CARGO_ARGS[@]}" clippy -p gr-fw --no-default-features -- -D warnings
cargo "${CARGO_ARGS[@]}" clippy -p gr-fw-hooks --no-default-features -- -D warnings
for pkg in gr-fw gr-fw-hooks; do
  if cargo "${CARGO_ARGS[@]}" tree -p "${pkg}" | grep -qi unicorn; then
    echo "FAIL: ${pkg} transitively depends on unicorn" >&2
    exit 1
  fi
done

echo "=== [5/6] Unicorn Cortex-A7 + INITFS dash/ash suite (GR4_REQUIRE_FW=${REQUIRE_FW}) ==="
GR4_REQUIRE_FW="${REQUIRE_FW}" \
  cargo "${CARGO_ARGS[@]}" test -p gr-sim-cpu-rtos --test gr4_cfw_wifi_unicorn

echo "=== [6/6] Clean-room hygiene check ==="
python3 -B scripts/check_clean.py

echo "VERIFY_GR4_CFW_WIFI OK (cave=676B 9c68dd1b8c47, sock_so=3372B 4ee8fba31ecf, require_fw=${REQUIRE_FW})"
