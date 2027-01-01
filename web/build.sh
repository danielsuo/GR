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

echo "==> Building gr-wasm, fujifilm-x-half-wasm & ricoh-gr-iv-wasm (wasm32-unknown-unknown, release)…"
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
  -p fujifilm-x-half-wasm \
  -p ricoh-gr-iv-wasm \
  --target wasm32-unknown-unknown

WASM_INPUT="${TARGET_DIR}/wasm32-unknown-unknown/release/gr_wasm.wasm"
XHALF_WASM_INPUT="${TARGET_DIR}/wasm32-unknown-unknown/release/fujifilm_x_half_wasm.wasm"
GR4_WASM_INPUT="${TARGET_DIR}/wasm32-unknown-unknown/release/ricoh_gr_iv_wasm.wasm"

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
mkdir -p "${OUT_DIR}/pkg" "${OUT_DIR}/icons" "${OUT_DIR}/af-lab" "${OUT_DIR}/fujifilm-x-half/pkg" "${OUT_DIR}/fujifilm-x-half/icons" "${OUT_DIR}/ricoh-gr-iv/pkg" "${OUT_DIR}/ricoh-gr-iv/icons"

echo "==> Running wasm-bindgen (${INSTALLED_WB_VER})…"
wasm-bindgen \
  --target web \
  --no-typescript \
  --out-dir "${OUT_DIR}/pkg" \
  "${WASM_INPUT}"
wasm-bindgen \
  --target web \
  --no-typescript \
  --out-dir "${OUT_DIR}/fujifilm-x-half/pkg" \
  "${XHALF_WASM_INPUT}"
wasm-bindgen \
  --target web \
  --no-typescript \
  --out-dir "${OUT_DIR}/ricoh-gr-iv/pkg" \
  "${GR4_WASM_INPUT}"

cp "${AF_LAB_WASM_INPUT}" "${OUT_DIR}/af-lab/gr_af_lab_wasm.wasm"

if command -v wasm-opt >/dev/null 2>&1; then
  echo "==> Running wasm-opt…"
  wasm-opt -Oz --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
    "${OUT_DIR}/pkg/gr_wasm_bg.wasm" \
    -o "${OUT_DIR}/pkg/gr_wasm_bg.wasm"
  wasm-opt -Oz --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
    "${OUT_DIR}/fujifilm-x-half/pkg/fujifilm_x_half_wasm_bg.wasm" \
    -o "${OUT_DIR}/fujifilm-x-half/pkg/fujifilm_x_half_wasm_bg.wasm"
  wasm-opt -Oz --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
    "${OUT_DIR}/ricoh-gr-iv/pkg/ricoh_gr_iv_wasm_bg.wasm" \
    -o "${OUT_DIR}/ricoh-gr-iv/pkg/ricoh_gr_iv_wasm_bg.wasm"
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

XHALF_STATIC_FILES=(
  index.html
  styles.css
  config.js
  app.js
  worker.js
  usb.js
  sd.js
  idb.js
  sw.js
  manifest.webmanifest
)
for f in "${XHALF_STATIC_FILES[@]}"; do
  cp "${SCRIPT_DIR}/fujifilm-x-half/${f}" "${OUT_DIR}/fujifilm-x-half/${f}"
done
cp "${SCRIPT_DIR}/fujifilm-x-half/icons/icon.svg" "${OUT_DIR}/fujifilm-x-half/icons/icon.svg"
cp "${SCRIPT_DIR}/fujifilm-x-half/icons/icon-maskable.svg" "${OUT_DIR}/fujifilm-x-half/icons/icon-maskable.svg"

GR4_STATIC_FILES=(
  index.html
  styles.css
  config.js
  app.js
  sd.js
  worker.js
  sw.js
  manifest.webmanifest
)
for f in "${GR4_STATIC_FILES[@]}"; do
  cp "${SCRIPT_DIR}/ricoh-gr-iv/${f}" "${OUT_DIR}/ricoh-gr-iv/${f}"
done
cp "${SCRIPT_DIR}/ricoh-gr-iv/icons/icon.svg" "${OUT_DIR}/ricoh-gr-iv/icons/icon.svg"
cp "${SCRIPT_DIR}/ricoh-gr-iv/icons/icon-maskable.svg" "${OUT_DIR}/ricoh-gr-iv/icons/icon-maskable.svg"
cp "${REPO_ROOT}/fw/src/targets/ricoh-gr-iv/artifacts/ricoh-gr-iv-v1.21-gr4.1.afpack" \
  "${OUT_DIR}/ricoh-gr-iv/ricoh-gr-iv-v1.21-gr4.1.afpack"
cp "${REPO_ROOT}/af/vision/weights/person_head_nano_v1.q7" \
  "${OUT_DIR}/ricoh-gr-iv/person_head_nano_v1.q7"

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


X5_RAW_INNER = (38, 25, 21)  # #261915


def in_glyph_x(x, y, cx, cy, s):
    """Crisp geometric lowercase 'x' centered at (cx, cy) scaled by s."""
    dx, dy = (x - cx) / s, (y - cy) / s
    if abs(dx) > 28.0 or abs(dy) > 27.0:
        return False
    return abs(dx - dy * 0.82) <= 7.8 or abs(dx + dy * 0.82) <= 7.8


def in_glyph_dot5(x, y, cx, cy, s):
    """Crisp geometric '.5' centered at (cx, cy) scaled by s."""
    dx, dy = (x - cx) / s, (y - cy) / s
    # Period '.' near baseline left.
    if (dx + 28.0) ** 2 + (dy - 24.0) ** 2 <= 7.5 ** 2:
        return True
    # '5' spanning dx=-12..34, dy=-32..32, stroke=12.
    if -11.0 <= dx <= 31.0 and -32.0 <= dy <= -20.0:
        return True
    if -11.0 <= dx <= 1.0 and -32.0 <= dy <= 2.0:
        return True
    if -11.0 <= dx <= 13.0 and -8.0 <= dy <= 3.0:
        return True
    if -10.0 <= dx <= 13.0 and 20.0 <= dy <= 32.0:
        return True
    bx, by = dx - 13.0, dy - 12.0
    if bx >= 0.0 and 8.0 ** 2 <= bx * bx + by * by <= 20.0 ** 2:
        return True
    return False


def sample_x5_icon(x, y, maskable):
    """Paired 3:4 half-frame x.5 icon matching web/fujifilm-x-half/icons/icon*.svg."""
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
        if in_rounded_rect(x, y, 82.0, 182.0, 242.0, 418.0, 20.0):
            col = BG if in_rounded_rect(x, y, 94.0, 194.0, 230.0, 406.0, 12.0) else IVORY
        if in_rounded_rect(x, y, 270.0, 182.0, 430.0, 418.0, 20.0):
            col = X5_RAW_INNER if in_rounded_rect(x, y, 282.0, 194.0, 418.0, 406.0, 12.0) else ACCENT
        if in_glyph_x(x, y, 162.0, 304.0, 1.0) or in_glyph_dot5(x, y, 350.0, 298.0, 1.0):
            col = IVORY
    else:
        if (x - 384.0) ** 2 + (y - 134.0) ** 2 <= 11.0 ** 2:
            col = ACCENT
        if in_rounded_rect(x, y, 112.0, 164.0, 244.0, 352.0, 16.0):
            col = BG if in_rounded_rect(x, y, 123.0, 175.0, 233.0, 341.0, 10.0) else IVORY
        if in_rounded_rect(x, y, 268.0, 164.0, 400.0, 352.0, 16.0):
            col = X5_RAW_INNER if in_rounded_rect(x, y, 279.0, 175.0, 389.0, 341.0, 10.0) else ACCENT
        if in_glyph_x(x, y, 178.0, 262.0, 0.82) or in_glyph_dot5(x, y, 334.0, 258.0, 0.82):
            col = IVORY
    return (col[0], col[1], col[2], 255)


def write_png(path, size, maskable, sampler=sample_icon):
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
                    sr, sg, sb, sa = sampler((px + ox) * scale, sy, maskable)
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
    write_png(out / "icons" / fname, sz, is_mask, sample_icon)
    (out / "ricoh-gr-iv" / "icons" / fname).write_bytes((out / "icons" / fname).read_bytes())
    write_png(out / "fujifilm-x-half" / "icons" / fname, sz, is_mask, sample_x5_icon)


# --- Stamp gitCommit in config.js and content-addressed CACHE_NAME in sw.js ---
def stamp_pwa(app_dir, cache_pattern, cache_fmt):
    cfg_path = app_dir / "config.js"
    cfg = cfg_path.read_text(encoding="utf-8")
    cfg_new, n = re.subn(r'gitCommit:\s*"[^"]*"', f'gitCommit: "{git_sha}"', cfg, count=1)
    assert n == 1, f"expected gitCommit field in {cfg_path}"
    cfg_path.write_text(cfg_new, encoding="utf-8")

    sw_path = app_dir / "sw.js"
    sw = sw_path.read_text(encoding="utf-8")
    precache_block = sw.split("PRECACHE_ASSETS", 1)[1].split("];", 1)[0]
    raw_entries = re.findall(r'"([^"]+)"', precache_block)
    assert raw_entries, f"PRECACHE_ASSETS in {sw_path} must not be empty"
    for entry in raw_entries:
        assert entry.startswith("./"), f"non-relative PRECACHE_ASSETS entry in {sw_path}: {entry}"
    precache = [e for e in raw_entries if e != "./"]
    assert precache, f"PRECACHE_ASSETS in {sw_path} must list concrete files"

    h = hashlib.sha256()
    for rel in sorted(precache):
        p = app_dir / rel[2:]
        assert p.is_file(), f"missing precached asset in {app_dir}: {rel}"
        h.update(rel.encode("utf-8") + b"\0")
        h.update(p.read_bytes())
    digest12 = h.hexdigest()[:12]
    cache_name = cache_fmt.format(git_sha=git_sha, digest12=digest12)

    sw_new, n = re.subn(
        cache_pattern,
        f'const CACHE_NAME = "{cache_name}";',
        sw,
        count=1,
    )
    assert n == 1, f"expected CACHE_NAME in {sw_path}"
    sw_path.write_text(sw_new, encoding="utf-8")
    return cache_name


gr_cache = stamp_pwa(out, r'const CACHE_NAME = "gr-pwa-[^"]+";', "gr-pwa-v0.1.0-{digest12}")
xhalf_cache = stamp_pwa(
    out / "fujifilm-x-half",
    r'const CACHE_NAME = "fujifilm-x-half-pwa-[^"]+";',
    "fujifilm-x-half-pwa-v2.0.0-x.5.2-wizard4-{git_sha}-{digest12}",
)
gr4_cache = stamp_pwa(
    out / "ricoh-gr-iv",
    r'const CACHE_NAME = "ricoh-gr-iv-pwa-[^"]+";',
    "ricoh-gr-iv-pwa-v1.21-gr4.4-wizard6-{git_sha}-{digest12}",
)

# --- Audit: strict CSP, zero external subresources, zero root-relative URLs ---
for rel_html in ("index.html", "af-lab/index.html", "fujifilm-x-half/index.html", "ricoh-gr-iv/index.html"):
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

for rel_css in ("styles.css", "af-lab/lab.css", "fujifilm-x-half/styles.css", "ricoh-gr-iv/styles.css"):
    css = (out / rel_css).read_text(encoding="utf-8")
    assert "http://" not in css and "https://" not in css, f"forbidden external URL in {rel_css}"

wasm_size = (out / "pkg" / "gr_wasm_bg.wasm").stat().st_size
xhalf_wasm_path = out / "fujifilm-x-half" / "pkg" / "fujifilm_x_half_wasm_bg.wasm"
assert xhalf_wasm_path.is_file() and xhalf_wasm_path.stat().st_size > 1024, "missing fujifilm_x_half_wasm_bg.wasm"
xhalf_wasm_size = xhalf_wasm_path.stat().st_size
gr4_wasm_path = out / "ricoh-gr-iv" / "pkg" / "ricoh_gr_iv_wasm_bg.wasm"
assert gr4_wasm_path.is_file() and gr4_wasm_path.stat().st_size > 1024, "missing ricoh_gr_iv_wasm_bg.wasm"
gr4_wasm_size = gr4_wasm_path.stat().st_size
gr4_afpack_size = (out / "ricoh-gr-iv" / "ricoh-gr-iv-v1.21-gr4.1.afpack").stat().st_size
lab_wasm_path = out / "af-lab" / "gr_af_lab_wasm.wasm"
assert lab_wasm_path.is_file() and lab_wasm_path.stat().st_size > 1024, "missing gr_af_lab_wasm.wasm"
lab_wasm_size = lab_wasm_path.stat().st_size
print(
    f"==> Bundle ready at {out} (commit={git_sha}, cache={gr_cache}, xhalf_cache={xhalf_cache}, "
    f"gr4_cache={gr4_cache}, wasm={wasm_size:,} B, xhalf_wasm={xhalf_wasm_size:,} B, "
    f"gr4_wasm={gr4_wasm_size:,} B, gr4_afpack={gr4_afpack_size:,} B, af_lab_wasm={lab_wasm_size:,} B)"
)
PY
