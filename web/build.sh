#!/usr/bin/env bash
# Deterministic static bundle builder for the GR WebAssembly PWA.
#
# Builds `wasm/` (`gr-wasm`) for `wasm32-unknown-unknown --release`, generates the
# ES-module JS/WASM glue via the exact `wasm-bindgen` version locked in `Cargo.lock`,
# copies strictly self-hosted assets into `web/dist/` (or `$1`, keeping `index.html`
# byte-exact), renders deterministic PNG PWA icons with pure Python stdlib (so zero
# `.png` or `.wasm` binaries are ever checked into git), stamps `gitCommit` in
# `config.js` and a content-addressed Service Worker cache name in `sw.js`, and
# audits the bundle for strict CSP, relative paths, and zero external subresources.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${1:-${SCRIPT_DIR}/dist}"

LOCKED_WB_VER="$(
  awk '
    $0 == "name = \"wasm-bindgen\"" { found = 1; next }
    found && /^version = / { gsub(/"/, "", $3); print $3; exit }
  ' "${REPO_ROOT}/Cargo.lock"
)"

if ! command -v wasm-bindgen >/dev/null 2>&1; then
  echo "error: wasm-bindgen CLI not found; install with: cargo install --locked wasm-bindgen-cli --version ${LOCKED_WB_VER}" >&2
  exit 1
fi

INSTALLED_WB_VER="$(wasm-bindgen --version | awk '{ print $2 }')"
if [[ "${INSTALLED_WB_VER}" != "${LOCKED_WB_VER}" ]]; then
  echo "error: wasm-bindgen CLI (${INSTALLED_WB_VER}) does not match Cargo.lock (${LOCKED_WB_VER})" >&2
  exit 1
fi

TARGET_DIR="$(
  cargo metadata --manifest-path "${REPO_ROOT}/Cargo.toml" --format-version 1 --no-deps \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])'
)"

echo "==> Building gr-wasm (wasm32-unknown-unknown, release)…"
CARGO_HOME_DIR="$(cd "${CARGO_HOME:-${HOME}/.cargo}" 2>/dev/null && pwd -P || printf '%s' "${CARGO_HOME:-${HOME}/.cargo}")"
REPO_ROOT_REAL="$(cd "${REPO_ROOT}" && pwd -P)"
HOME_REAL="$(cd "${HOME}" 2>/dev/null && pwd -P || printf '%s' "${HOME}")"
REMAP_FLAGS="--remap-path-prefix=${CARGO_HOME_DIR}=/cargo --remap-path-prefix=${REPO_ROOT_REAL}=/src --remap-path-prefix=${HOME_REAL}=/home --remap-path-prefix=${HOME}=/home"
RUSTFLAGS="${RUSTFLAGS:+${RUSTFLAGS} }${REMAP_FLAGS}" \
  cargo build \
  --manifest-path "${REPO_ROOT}/Cargo.toml" \
  --locked \
  --release \
  -p gr-wasm \
  --target wasm32-unknown-unknown

WASM_INPUT="${TARGET_DIR}/wasm32-unknown-unknown/release/gr_wasm.wasm"

echo "==> Building gr-af-lab-wasm (wasm32-unknown-unknown, size-optimized release)…"
AF_LAB_TARGET_DIR="${TARGET_DIR}/af-lab-wasm"
CARGO_TARGET_DIR="${AF_LAB_TARGET_DIR}" \
CARGO_PROFILE_RELEASE_OPT_LEVEL=z \
CARGO_PROFILE_RELEASE_LTO=fat \
CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 \
CARGO_PROFILE_RELEASE_PANIC=abort \
CARGO_PROFILE_RELEASE_STRIP=symbols \
RUSTFLAGS="${RUSTFLAGS:+${RUSTFLAGS} }${REMAP_FLAGS} -C target-feature=+bulk-memory,+nontrapping-fptoint,+sign-ext" \
  cargo build \
  --manifest-path "${REPO_ROOT}/Cargo.toml" \
  --locked \
  --release \
  -p gr-af-lab-wasm \
  --target wasm32-unknown-unknown

AF_LAB_WASM_INPUT="${AF_LAB_TARGET_DIR}/wasm32-unknown-unknown/release/gr_af_lab_wasm.wasm"

rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}/pkg" "${OUT_DIR}/icons" "${OUT_DIR}/af-lab"

echo "==> Running wasm-bindgen (${INSTALLED_WB_VER})…"
wasm-bindgen \
  --target web \
  --no-typescript \
  --out-dir "${OUT_DIR}/pkg" \
  "${WASM_INPUT}"

cp "${AF_LAB_WASM_INPUT}" "${OUT_DIR}/af-lab/gr_af_lab_wasm.wasm"

if command -v wasm-opt >/dev/null 2>&1; then
  echo "==> Running wasm-opt -Oz…"
  wasm-opt -Oz --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
    "${OUT_DIR}/pkg/gr_wasm_bg.wasm" \
    -o "${OUT_DIR}/pkg/gr_wasm_bg.wasm"
  wasm-opt -Oz --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals \
    "${OUT_DIR}/af-lab/gr_af_lab_wasm.wasm" \
    -o "${OUT_DIR}/af-lab/gr_af_lab_wasm.wasm"
fi

STATIC_FILES=(
  index.html
  styles.css
  config.js
  app.js
  worker.js
  sd.js
  sw.js
  manifest.webmanifest
)
for f in "${STATIC_FILES[@]}"; do
  cp "${SCRIPT_DIR}/${f}" "${OUT_DIR}/${f}"
done

cp "${SCRIPT_DIR}/icons/icon.svg" "${OUT_DIR}/icons/icon.svg"
cp "${SCRIPT_DIR}/icons/icon-maskable.svg" "${OUT_DIR}/icons/icon-maskable.svg"

for f in index.html lab.css lab.js; do
  cp "${SCRIPT_DIR}/af-lab/${f}" "${OUT_DIR}/af-lab/${f}"
done
cp "${REPO_ROOT}/af/vision/weights/person_head_nano_v1.q7" "${OUT_DIR}/af-lab/person_head_nano_v1.q7"

# Disable Jekyll processing on GitHub Pages so every asset is served verbatim.
: > "${OUT_DIR}/.nojekyll"

GIT_SHA="dev"
if command -v git >/dev/null 2>&1 && git -C "${REPO_ROOT}" rev-parse --short=7 HEAD >/dev/null 2>&1; then
  GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short=7 HEAD)"
fi

python3 -B - "${OUT_DIR}" "${GIT_SHA}" <<'PY'
import hashlib
import math
import pathlib
import re
import struct
import sys
import zlib

out = pathlib.Path(sys.argv[1])
git_sha = sys.argv[2]

# --- Deterministic pure-stdlib PNG PWA icon renderer (matches icons/icon*.svg) ---
BG = (24, 23, 21)         # #181715
TOP = (38, 36, 32)        # #262420
SEAM = (58, 55, 48)       # #3A3730
INNER = (32, 30, 27)      # #201E1B
IVORY = (246, 244, 239)   # #F6F4EF
ACCENT = (217, 74, 36)    # #D94A24


def in_rounded_rect(x, y, x0, y0, x1, y1, r):
    if x < x0 or x > x1 or y < y0 or y > y1:
        return False
    cx = min(max(x, x0 + r), x1 - r)
    cy = min(max(y, y0 + r), y1 - r)
    dx, dy = x - cx, y - cy
    return dx * dx + dy * dy <= r * r


def in_glyph_gr(x, y, cy_center):
    """Crisp geometric 'GR' monogram in 512x512 coordinates centered at (256, cy_center)."""
    dy = y - cy_center
    # 'G' centered at (216, cy_center), outer r=38, inner r=24, gap on upper-right.
    gx = x - 216.0
    gd2 = gx * gx + dy * dy
    if 24.0 * 24.0 <= gd2 <= 38.0 * 38.0:
        ang = math.atan2(dy, gx)  # -pi..pi, y down
        if not (-0.68 < ang < 0.08):
            return True
    if 216.0 <= x <= 254.0 and -6.0 <= dy <= 7.0:
        return True
    # 'R' spanning x=268..326, dy=-37..37, stroke=13.
    if 268.0 <= x <= 281.0 and -37.0 <= dy <= 37.0:
        return True
    if 281.0 <= x <= 302.0 and (-37.0 <= dy <= -24.0 or -6.0 <= dy <= 7.0):
        return True
    rx, ry = x - 302.0, dy + 15.0
    if rx >= 0.0:
        rd2 = rx * rx + ry * ry
        if 9.0 * 9.0 <= rd2 <= 22.0 * 22.0:
            return True
    # Diagonal leg from (295, 2) to (320, 37) with half-width 6.8.
    if 2.0 <= dy <= 37.0:
        t = (dy - 2.0) / 35.0
        lx = 295.0 + t * 23.0
        if abs(x - lx) <= 7.2:
            return True
    return False


def sample_icon(x, y, maskable):
    if not maskable and not in_rounded_rect(x, y, 0.0, 0.0, 512.0, 512.0, 112.0):
        return (0, 0, 0, 0)
    col = BG
    if not maskable:
        if 56.0 <= y <= 142.0 and in_rounded_rect(x, y, 56.0, 56.0, 456.0, 210.0, 68.0):
            col = TOP
        if 56.0 <= x <= 456.0 and 141.0 <= y <= 144.0:
            col = SEAM
        if (x - 404.0) ** 2 + (y - 99.0) ** 2 <= 14.0 ** 2:
            col = ACCENT
        cy = 296.0
    else:
        if (x - 372.0) ** 2 + (y - 140.0) ** 2 <= 11.0 ** 2:
            col = ACCENT
        cy = 256.0

    d2 = (x - 256.0) ** 2 + (y - cy) ** 2
    if d2 <= 107.0 ** 2:
        col = INNER
    elif d2 <= 117.0 ** 2:
        col = ACCENT
    elif 130.0 ** 2 <= d2 <= 142.0 ** 2:
        col = IVORY

    if 175.0 <= x <= 332.0 and abs(y - cy) <= 40.0 and in_glyph_gr(x, y, cy):
        col = IVORY
    return (col[0], col[1], col[2], 255)


def write_png(path, size, maskable):
    scale = 512.0 / size
    offsets = (0.25, 0.75)  # 2x2 supersampling for crisp anti-aliased edges
    raw = bytearray()
    for py in range(size):
        raw.append(0)  # filter: None
        for px in range(size):
            r = g = b = a = 0
            for oy in offsets:
                sy = (py + oy) * scale
                for ox in offsets:
                    sr, sg, sb, sa = sample_icon((px + ox) * scale, sy, maskable)
                    r += sr
                    g += sg
                    b += sb
                    a += sa
            raw.extend((r >> 2, g >> 2, b >> 2, a >> 2))

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=9)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


for fname, sz, is_mask in (
    ("icon-180.png", 180, False),
    ("icon-192.png", 192, False),
    ("icon-512.png", 512, False),
    ("icon-maskable-512.png", 512, True),
):
    write_png(out / "icons" / fname, sz, is_mask)

# --- Stamp gitCommit in config.js and content-addressed CACHE_NAME in sw.js ---
cfg_path = out / "config.js"
cfg = cfg_path.read_text(encoding="utf-8")
cfg_new, n = re.subn(r'gitCommit:\s*"[^"]*"', f'gitCommit: "{git_sha}"', cfg, count=1)
assert n == 1, "expected gitCommit field in config.js"
cfg_path.write_text(cfg_new, encoding="utf-8")

sw_path = out / "sw.js"
sw = sw_path.read_text(encoding="utf-8")
precache = re.findall(r'"(\./[^"]+)"', sw.split("PRECACHE_ASSETS", 1)[1].split("];", 1)[0])
assert precache, "PRECACHE_ASSETS in sw.js must not be empty"

h = hashlib.sha256()
for rel in sorted(precache):
    p = out / rel[2:]
    assert p.is_file(), f"missing precached asset in dist: {rel}"
    h.update(rel.encode("utf-8") + b"\0")
    h.update(p.read_bytes())
digest12 = h.hexdigest()[:12]

sw_new, n = re.subn(
    r'const CACHE_NAME = "gr-pwa-[^"]+";',
    f'const CACHE_NAME = "gr-pwa-v0.1.0-{digest12}";',
    sw,
    count=1,
)
assert n == 1, "expected CACHE_NAME in sw.js"
sw_path.write_text(sw_new, encoding="utf-8")

# --- Audit: strict CSP, zero external subresources, zero root-relative URLs ---
for rel_html in ("index.html", "af-lab/index.html"):
    html = (out / rel_html).read_text(encoding="utf-8")
    assert 'http-equiv="Content-Security-Policy"' in html, f"missing CSP meta tag in {rel_html}"
    assert "default-src 'self'" in html, f"CSP must lock default-src to 'self' in {rel_html}"
    assert "script-src 'self' 'wasm-unsafe-eval'" in html, f"CSP must restrict script-src in {rel_html}"
    assert "connect-src 'self'" in html, f"CSP must lock connect-src to 'self' in {rel_html}"
    for bad in re.findall(r'<(?:script|link|img)[^>]+(?:src|href)="https?://[^"]+"', html, re.I):
        raise SystemExit(f"forbidden external subresource in {rel_html}: {bad}")
    for bad in re.findall(r'(?:src|href)="/[^/]', html):
        raise SystemExit(f"forbidden root-relative URL in {rel_html} (breaks /camera/ subpath): {bad}")
    assert 'style="' not in html, f"inline style attribute violates style-src 'self' in {rel_html}"

for rel_css in ("styles.css", "af-lab/lab.css"):
    css = (out / rel_css).read_text(encoding="utf-8")
    assert "http://" not in css and "https://" not in css, f"forbidden external URL in {rel_css}"

wasm_size = (out / "pkg" / "gr_wasm_bg.wasm").stat().st_size
lab_wasm_path = out / "af-lab" / "gr_af_lab_wasm.wasm"
assert lab_wasm_path.is_file() and lab_wasm_path.stat().st_size > 1024, "missing gr_af_lab_wasm.wasm"
lab_wasm_size = lab_wasm_path.stat().st_size
print(
    f"==> Bundle ready at {out} (commit={git_sha}, cache=gr-pwa-v0.1.0-{digest12}, "
    f"wasm={wasm_size:,} B, af_lab_wasm={lab_wasm_size:,} B)"
)
PY
