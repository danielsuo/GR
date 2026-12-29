#!/usr/bin/env python3
"""Idempotent fetcher and verifier for the Ricoh GR AF benchmark suite.

Designed to live at `data/fetch_and_verify.py` inside `github.com/libimg/camera`
(or standalone in `~/data/gr_bench/`).

Verification uses ONLY the Python 3 standard library (with an optional numpy
fast-path for full-frame f32 depth scanning when numpy is installed).
Fetching raw DNGs and external PTC references also uses only the standard
library; re-materializing missing standardized RGB-D or human PNGs from
upstream additionally requires `numpy` and `Pillow` (plus `7z` for ETH3D).

Usage:
  python3 fetch_and_verify.py --verify-only
  python3 fetch_and_verify.py --fixture-only          # offline CI (no cache/)
  python3 fetch_and_verify.py --cache-dir /path/cache # fetch missing + verify
  GR_DATA_DIR=/path/cache python3 fetch_and_verify.py --verify-only
"""

from __future__ import annotations

import argparse
import array
import collections
import concurrent.futures
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Any

MAX_COMMITTABLE_BYTES = 2 * 1024 * 1024  # 2 MiB
MAX_TOTAL_BYTES = 2_500_000_000          # 2.5 GB (decimal, strictly < 2.5 GiB)
PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def _generate_ci_fixture(out_dir: Path) -> tuple[Path, Path, bytes]:
    """Deterministically synthesize the 64x64 CC0-1.0 offline CI smoke fixture into `out_dir`.

    Matches `sim/world/src/rgbd.rs::synthesize_smoke_64x64` byte-for-byte so zero binary
    image or depth blobs are checked into the repository.
    """
    w = h = 64
    rgb = bytearray()
    scanlines = bytearray()
    depth = bytearray()
    for y in range(h):
        scanlines.append(0)  # PNG filter type 0 (None)
        for x in range(w):
            if 9 <= y <= 10 and 51 <= x <= 52:
                px = (255, 255, 255)
            elif 24 <= y < 40 and 24 <= x < 32:
                px = (160, 110, 80)
            elif 24 <= y < 40 and 32 <= x < 40:
                px = (70, 95, 140)
            elif (x // 2) % 2 == 0:
                px = (210, 210, 210)
            else:
                px = (45, 45, 45)
            rgb.extend(px)
            scanlines.extend(px)
            if x in (0, w - 1) and y in (0, h - 1):
                depth += struct.pack("<I", 0x7FC00000)
            elif 24 <= y < 40 and 24 <= x < 40:
                depth += struct.pack("<f", 1.5)
            else:
                depth += struct.pack("<f", 4.0)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png_bytes = (
        PNG_SIG
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(scanlines), level=6))
        + _png_chunk(b"IEND", b"")
    )
    png_path = out_dir / "smoke_64x64.png"
    depth_path = out_dir / "smoke_64x64.depth.f32"
    png_path.write_bytes(png_bytes)
    depth_path.write_bytes(bytes(depth))
    return png_path, depth_path, bytes(rgb)


def _decode_filter0_png_rgb(path: Path, width: int, height: int) -> bytes:
    raw = path.read_bytes()
    if not raw.startswith(PNG_SIG):
        raise ValueError(f"bad PNG signature: {path}")
    pos = len(PNG_SIG)
    idat = bytearray()
    while pos + 12 <= len(raw):
        ln, tag = struct.unpack(">I4s", raw[pos : pos + 8])
        if tag == b"IDAT":
            idat.extend(raw[pos + 8 : pos + 8 + ln])
        pos += 12 + ln
    dec = zlib.decompress(bytes(idat))
    stride = width * 3
    if len(dec) != height * (stride + 1):
        raise ValueError(f"unexpected decoded PNG size: {len(dec)}")
    out = bytearray()
    for y in range(height):
        row_off = y * (stride + 1)
        if dec[row_off] != 0:
            raise ValueError(f"unexpected PNG filter byte: {dec[row_off]}")
        out.extend(dec[row_off + 1 : row_off + 1 + stride])
    return bytes(out)


DEFAULT_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# Exact PDAF boxes from Phase 2A ZafOperationConfig / (2949120, 1966080).
IMX293_BOX = (734822 / 2949120, 466944 / 1966080, 2214789 / 2949120, 1499136 / 1966080)
IMX571_BOX = (180986 / 2949120, 284339 / 1966080, 2770039 / 2949120, 1684599 / 1966080)

STD_ISOS = [
    100, 125, 160, 200, 250, 320, 400, 500, 640, 800,
    1000, 1250, 1600, 2000, 2500, 3200, 4000, 5000, 6400, 8000,
    10000, 12800, 16000, 20000, 25600, 32000, 40000, 51200, 64000, 80000,
    102400, 128000, 160000, 204800, 256000, 320000, 409600,
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_matches(path: Path, expected_sha: str, expected_bytes: int | None = None) -> bool:
    if not path.is_file():
        return False
    if expected_bytes is not None and path.stat().st_size != expected_bytes:
        return False
    return sha256_file(path) == expected_sha


def resolve_cache_path(rel_path: str, cache_dir: Path) -> Path:
    if not rel_path.startswith("cache/"):
        raise ValueError(f"Expected cache/-relative path, got {rel_path!r}")
    sub = rel_path[len("cache/"):]
    p = (cache_dir / sub).resolve()
    root = cache_dir.resolve()
    if root not in p.parents:
        raise ValueError(f"Path traversal blocked: {rel_path!r}")
    return p


def _resolve_under(root_dir: Path, rel_name: str) -> Path:
    if not rel_name or "\\" in rel_name or Path(rel_name).is_absolute():
        raise ValueError(f"Unsafe archive member path: {rel_name!r}")
    root = root_dir.resolve()
    p = (root_dir / rel_name).resolve()
    if root not in p.parents:
        raise ValueError(f"Archive path traversal blocked: {rel_name!r}")
    return p


def atomic_download(url: str, dst: Path, headers: dict[str, str] | None = None,
                    expected_sha: str | None = None, timeout: int = 120) -> None:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Disallowed download URL scheme (expected http/https): {url!r}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    hdrs = {"User-Agent": DEFAULT_UA}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_dl_", dir=str(dst.parent))
    tmp = Path(tmp_name)
    try:
        h = hashlib.sha256()
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(req, timeout=timeout) as resp:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                h.update(chunk)
        got = h.hexdigest()
        if expected_sha is not None and got != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch downloading {url}: got {got}, want {expected_sha}")
        os.chmod(tmp, 0o644)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_wr_", dir=str(dst.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        os.chmod(tmp, 0o644)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_png_ihdr(path: Path) -> tuple[int, int, int, int]:
    with path.open("rb") as f:
        head = f.read(29)
    if len(head) < 29 or head[:8] != PNG_SIG:
        raise ValueError(f"Invalid PNG signature: {path}")
    length, ctype = struct.unpack(">I4s", head[8:16])
    if length != 13 or ctype != b"IHDR":
        raise ValueError(f"Invalid PNG IHDR chunk: {path}")
    w, h, bit_depth, color_type = struct.unpack(">IIBB", head[16:26])
    return w, h, bit_depth, color_type


def box_inside(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return a[0] >= b[0] and a[1] >= b[1] and a[2] <= b[2] and a[3] <= b[3]


def box_disjoint(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3]


def strict_pdaf_zone(box_norm: tuple[float, float, float, float]) -> str | None:
    if box_inside(box_norm, IMX293_BOX):
        return "pdaf_center_imx293"
    if box_inside(box_norm, IMX571_BOX) and box_disjoint(box_norm, IMX293_BOX):
        return "pdaf_mid_imx571_only"
    if box_disjoint(box_norm, IMX571_BOX):
        return "pdaf_outer_cdaf_only"
    return None


def point_pdaf_zone(cx: float, cy: float) -> str:
    if IMX293_BOX[0] <= cx <= IMX293_BOX[2] and IMX293_BOX[1] <= cy <= IMX293_BOX[3]:
        return "pdaf_center_imx293"
    if IMX571_BOX[0] <= cx <= IMX571_BOX[2] and IMX571_BOX[1] <= cy <= IMX571_BOX[3]:
        return "pdaf_mid_imx571_only"
    return "pdaf_outer_cdaf_only"


def dist_tier(z: float) -> str:
    if z < 0.5:
        return "dist_macro_close"
    if z < 1.5:
        return "dist_near_portrait"
    if z <= 8.0:
        return "dist_street"
    return "dist_far_infinity"


# ---- Pure-stdlib TIFF/DNG EXIF tag reader ----

_TIFF_TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8, 12: 8}


def _read_tiff_ifd(f: Any, offset: int, endian: str) -> dict[int, Any]:
    f.seek(offset)
    raw_n = f.read(2)
    if len(raw_n) < 2:
        return {}
    (n,) = struct.unpack(endian + "H", raw_n)
    entries = f.read(n * 12)
    out: dict[int, Any] = {}
    for i in range(n):
        tag, typ, cnt = struct.unpack_from(endian + "HHI", entries, i * 12)
        val_bytes = entries[i * 12 + 8: i * 12 + 12]
        sz = _TIFF_TYPE_SIZES.get(typ)
        if sz is None or cnt > 64:
            continue
        total = sz * cnt
        if total <= 4:
            buf = val_bytes[:total]
        else:
            (vo,) = struct.unpack(endian + "I", val_bytes)
            f.seek(vo)
            buf = f.read(total)
            if len(buf) < total:
                continue
        if typ == 2:
            out[tag] = buf.split(b"\x00", 1)[0].decode("ascii", "replace").strip()
        elif typ in (1, 7):
            vals = list(buf)
            out[tag] = vals[0] if cnt == 1 else vals
        elif typ == 3:
            vals = list(struct.unpack(f"{endian}{cnt}H", buf))
            out[tag] = vals[0] if cnt == 1 else vals
        elif typ == 4:
            vals = list(struct.unpack(f"{endian}{cnt}I", buf))
            out[tag] = vals[0] if cnt == 1 else vals
        elif typ == 5:
            pairs = struct.unpack(f"{endian}{2*cnt}I", buf)
            vals = [pairs[2*j] / pairs[2*j+1] if pairs[2*j+1] else 0.0 for j in range(cnt)]
            out[tag] = vals[0] if cnt == 1 else vals
        elif typ == 10:
            pairs = struct.unpack(f"{endian}{2*cnt}i", buf)
            vals = [pairs[2*j] / pairs[2*j+1] if pairs[2*j+1] else 0.0 for j in range(cnt)]
            out[tag] = vals[0] if cnt == 1 else vals
        elif typ == 12:
            vals = list(struct.unpack(f"{endian}{cnt}d", buf))
            out[tag] = vals[0] if cnt == 1 else vals
    return out


def inspect_dng_tags(path: Path) -> tuple[dict[int, Any], dict[int, Any], dict[int, Any]]:
    with path.open("rb") as f:
        hdr = f.read(8)
        if hdr[:2] == b"II":
            endian = "<"
        elif hdr[:2] == b"MM":
            endian = ">"
        else:
            raise ValueError(f"Not a TIFF/DNG file: {path}")
        magic, ifd0_off = struct.unpack(endian + "HI", hdr[2:8])
        if magic != 42:
            raise ValueError(f"Bad TIFF magic {magic}: {path}")
        ifd0 = _read_tiff_ifd(f, ifd0_off, endian)
        exif = _read_tiff_ifd(f, ifd0[34665], endian) if 34665 in ifd0 else {}
        sub_offs = ifd0.get(330, [])
        if isinstance(sub_offs, int):
            sub_offs = [sub_offs]
        raw_ifd = ifd0
        for so in sub_offs:
            si = _read_tiff_ifd(f, so, endian)
            if si.get(254) == 0 and si.get(262) in (32803, 34892):
                raw_ifd = si
                break
    return ifd0, exif, raw_ifd


# ---- Published PTC parser (for rebuilding gitignored published_ptc_reference.json) ----

def _parse_p2p_series(html: str, target_name: str) -> dict[str, Any]:
    for line in html.splitlines():
        if f"name: '{target_name}'" not in line:
            continue
        fwc_m = re.search(r"fwc:\s*([\d.]+)", line)
        uev_m = re.search(r"unityEv:\s*([\d.]+)", line)
        ll_m = re.search(r"lowLightEv:\s*([\d.]+)", line)
        dm = re.search(r"data:\s*\[(.*)\]\s*\}", line)
        if not dm:
            continue
        pts = []
        for tok in re.finditer(r"\[([\d.\-]+),([\d.\-]+)\]|\{([^}]*(?:\{[^}]*\}[^}]*)*)\}", dm.group(1)):
            if tok.group(1) is not None:
                x, y = float(tok.group(1)), float(tok.group(2))
                nr, ext = False, False
            else:
                body = tok.group(3)
                xm = re.search(r"x:\s*([\d.\-]+)", body)
                ym = re.search(r"y:\s*([\d.\-]+)", body)
                if not xm or not ym:
                    continue
                x, y = float(xm.group(1)), float(ym.group(1))
                nr = "triangle-down" in body
                ext = "fillColor:'white'" in body
            pts.append({"sv": x, "y": y, "nr_flagged": nr, "extended_iso": ext})
        return {
            "fwc_e": float(fwc_m.group(1)) if fwc_m else None,
            "unity_ev": float(uev_m.group(1)) if uev_m else None,
            "low_light_ev": float(ll_m.group(1)) if ll_m else None,
            "points": pts,
        }
    raise RuntimeError(f"Series {target_name!r} not found in PhotonsToPhotos HTML")


def rebuild_published_ptc_ref(ext_dir: Path) -> None:
    h_adu = (ext_dir / "p2p_RN_ADU.htm").read_text(errors="replace")
    h_e = (ext_dir / "p2p_RN_e.htm").read_text(errors="replace")
    h_pdr = (ext_dir / "p2p_PDR.htm").read_text(errors="replace")
    p2p_parsed: dict[str, Any] = {}
    for key, rn_name, pdr_name in [
        ("gr3_kb588", "Ricoh GR III_14", "Ricoh GR III"),
        ("gr4_kb636", "Ricoh GR IV_14", "Ricoh GR IV"),
        ("gr4_mono_kb636_variant", "Ricoh GR IV Monochrome_14", "Ricoh GR IV Monochrome"),
    ]:
        sa = _parse_p2p_series(h_adu, rn_name)
        se = _parse_p2p_series(h_e, rn_name)
        sp = _parse_p2p_series(h_pdr, pdr_name)
        by_sv_e = {round(p["sv"], 2): p for p in se["points"]}
        by_sv_p = {round(p["sv"], 2): p for p in sp["points"]}
        rows = []
        for pa in sa["points"]:
            svk = round(pa["sv"], 2)
            pe = by_sv_e.get(svk)
            pp = by_sv_p.get(svk)
            rn_dn = 2.0 ** pa["y"]
            rn_e = (2.0 ** pe["y"]) if pe else None
            gain = (rn_dn / rn_e) if (rn_e and rn_e > 0) else None
            exact_iso = 3.125 * (2.0 ** pa["sv"])
            iso_nom = min(STD_ISOS, key=lambda v: abs(math.log2(v / exact_iso)))
            rows.append({
                "iso_nominal": iso_nom,
                "sv": pa["sv"],
                "read_sigma_dn": round(rn_dn, 4),
                "read_sigma_e": round(rn_e, 4) if rn_e is not None else None,
                "shot_gain_dn_per_e": round(gain, 5) if gain is not None else None,
                "pdr_ev": round(pp["y"], 2) if pp else None,
                "raw_nr_flagged": pa["nr_flagged"],
                "extended_iso": pa["extended_iso"],
            })
        p2p_parsed[key] = {
            "series_name": rn_name,
            "fwc_e": se["fwc_e"],
            "unity_ev": se["unity_ev"],
            "unity_iso": round(3.125 * (2.0 ** se["unity_ev"]), 1) if se["unity_ev"] else None,
            "low_light_ev": sp["low_light_ev"],
            "per_iso": rows,
        }
    dt_raw = json.loads((ext_dir / "darktable_noiseprofiles.json").read_text())
    dt_parsed: dict[str, Any] = {}
    for m in dt_raw["noiseprofiles"]:
        if m.get("maker") == "Ricoh":
            for mod in m["models"]:
                if mod["model"] == "GR III":
                    dt_parsed["gr3_kb588"] = mod
                elif mod["model"] == "GR IIIx":
                    dt_parsed["gr3x_kb609"] = mod
                elif mod["model"] == "GR IV":
                    dt_parsed["gr4_kb636"] = mod
    pub_ref = {
        "notice": (
            "GITIGNORED local-cache reference file. Do NOT commit to git: "
            "PhotonsToPhotos is Copyright William J. Claff (All rights reserved) "
            "and darktable noiseprofiles.json is GPL-3.0-or-later."
        ),
        "photonstophotos": {
            "license": "Copyright 2026 William J. Claff, All rights reserved (local reference only; do not redistribute)",
            "urls": {
                "rn_adu": "https://www.photonstophotos.net/Charts/RN_ADU.htm",
                "rn_e": "https://www.photonstophotos.net/Charts/RN_e.htm",
                "pdr": "https://www.photonstophotos.net/Charts/PDR.htm",
            },
            "models": p2p_parsed,
        },
        "darktable_noiseprofiles": {
            "license": "GPL-3.0-or-later (local reference only; do not commit into non-GPL repos)",
            "url": "https://raw.githubusercontent.com/darktable-org/darktable/f35ff999b70a5a3f1d8d773bebe252e537f0ef82/data/noiseprofiles.json",
            "domain_note": (
                "Fitted as var_c(x) = a_c * x + b_c on darktable's normalized [0,1] "
                "demosaiced 1-level Haar-decomposed profiling PFM (NOT raw-Bayer DN)."
            ),
            "models": dt_parsed,
        },
    }
    atomic_write_bytes(
        ext_dir / "published_ptc_reference.json",
        json.dumps(pub_ref, indent=2, sort_keys=False).encode("utf-8"),
    )


# ---- Idempotent fetch & re-materialization ----

def _require_imaging() -> tuple[Any, Any]:
    try:
        import numpy as np  # type: ignore
        from PIL import Image  # type: ignore
        return np, Image
    except ImportError as exc:
        raise RuntimeError(
            "Re-materializing missing RGB-D/human PNGs requires `numpy` and `Pillow` "
            "(verification of an already-populated cache is pure stdlib)."
        ) from exc


def _save_png_atomic(im: Any, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_png_", suffix=".png", dir=str(dst.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        im.save(tmp, format="PNG", compress_level=6)
        os.chmod(tmp, 0o644)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _ds_rgb_box(np: Any, rgb: Any, k: int) -> Any:
    if k == 1:
        return rgb
    h, w = rgb.shape[:2]
    nh, nw = h // k, w // k
    return np.rint(rgb[:nh*k, :nw*k].reshape(nh, k, nw, k, 3).mean(axis=(1, 3))).astype(np.uint8)


def _ds_depth_median(np: Any, dep: Any, k: int) -> Any:
    if k == 1:
        return dep.astype(np.float32, copy=False)
    h, w = dep.shape
    nh, nw = h // k, w // k
    blk = dep[:nh*k, :nw*k].reshape(nh, k, nw, k).transpose(0, 2, 1, 3).reshape(nh * nw, k * k)
    has_any = np.any(np.isfinite(blk), axis=1)
    out = np.full(nh * nw, np.nan, dtype=np.float32)
    if has_any.any():
        sub = np.sort(blk[has_any], axis=1)
        cnt = np.sum(np.isfinite(sub), axis=1)
        rows = np.arange(sub.shape[0])
        out[has_any] = 0.5 * (sub[rows, (cnt - 1) // 2] + sub[rows, cnt // 2])
    return out.reshape(nh, nw)


def _read_pfm(np: Any, path: Path) -> Any:
    with path.open("rb") as f:
        hdr = f.readline().decode("ascii").strip()
        if hdr != "Pf":
            raise ValueError(f"Expected grayscale Pf in {path}, got {hdr!r}")
        w, h = map(int, f.readline().decode("ascii").strip().split())
        scale = float(f.readline().decode("ascii").strip())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(f, dtype=endian + "f4", count=w * h)
    return np.flipud(data.reshape(h, w)).astype(np.float32, copy=True)


def _parse_midd_calib(path: Path) -> tuple[float, float, float]:
    txt = path.read_text()
    m0 = re.search(r"cam0=\[([^\]]+)\]", txt)
    md = re.search(r"doffs=([\d.\-eE+]+)", txt)
    mb = re.search(r"baseline=([\d.\-eE+]+)", txt)
    if not (m0 and md and mb):
        raise ValueError(f"Malformed Middlebury calib.txt: {path}")
    fx = float(m0.group(1).replace(";", " ").split()[0])
    return fx, float(md.group(1)), float(mb.group(1))


def fetch_missing(manifest: dict[str, Any], cal: dict[str, Any], cache_dir: Path) -> int:
    """Fetch only assets missing or failing SHA-256. Returns count of fetched items."""
    fetched = 0

    # 1. DNGs (pure stdlib)
    for s in cal["samples"]:
        dst = resolve_cache_path(s["path"], cache_dir)
        if file_matches(dst, s["sha256"], s["bytes"]):
            continue
        print(f"[fetch] DNG {s['id']} <- {s['source_url']}", flush=True)
        atomic_download(s["source_url"], dst, s.get("fetch_headers"), s["sha256"], timeout=300)
        fetched += 1

    # 2. External PTC refs (pure stdlib)
    derived_ref = None
    for ref in cal["external_references_cached"]:
        dst = resolve_cache_path(ref["path"], cache_dir)
        if ref["url"].startswith("derived_locally_from:"):
            derived_ref = (ref, dst)
            continue
        if file_matches(dst, ref["sha256"], ref["bytes"]):
            continue
        print(f"[fetch] ext_ref {ref['id']} <- {ref['url']}", flush=True)
        atomic_download(ref["url"], dst, expected_sha=ref["sha256"], timeout=120)
        fetched += 1
    if derived_ref is not None:
        ref, dst = derived_ref
        if not file_matches(dst, ref["sha256"], ref["bytes"]):
            print(f"[build] {ref['id']}", flush=True)
            rebuild_published_ptc_ref(dst.parent)
            fetched += 1

    # 3. Human PNGs
    missing_human = [
        e for e in manifest["human_scenes"]
        if not file_matches(resolve_cache_path(e["image_path"], cache_dir), e["image_sha256"], e["image_bytes"])
    ]
    if missing_human:
        _, Image = _require_imaging()
        with tempfile.TemporaryDirectory(prefix="gr_bench_human_") as td:
            for e in missing_human:
                tmp_jpg = Path(td) / f"{e['id']}.jpg"
                print(f"[fetch] human {e['id']} <- {e['source_url']}", flush=True)
                atomic_download(e["source_url"], tmp_jpg, expected_sha=e["upstream_sha256"])
                im = Image.open(tmp_jpg).convert("RGB")
                if im.size != (e["width"], e["height"]):
                    im = im.resize((e["width"], e["height"]), Image.Resampling.LANCZOS)
                _save_png_atomic(im, resolve_cache_path(e["image_path"], cache_dir))
                tmp_jpg.unlink(missing_ok=True)
                fetched += 1

    # 4. RGB-D scenes (grouped by dataset/archive so each archive downloads at most once)
    missing_rgbd: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for e in manifest["rgbd_scenes"]:
        ip = resolve_cache_path(e["image_path"], cache_dir)
        dp = resolve_cache_path(e["depth_path"], cache_dir)
        if not (file_matches(ip, e["image_sha256"], e["image_bytes"])
                and file_matches(dp, e["depth_sha256"], e["depth_bytes"])):
            missing_rgbd[e["dataset"]].append(e)

    if missing_rgbd:
        np, Image = _require_imaging()
        with tempfile.TemporaryDirectory(prefix="gr_bench_rgbd_") as td:
            tdp = Path(td)
            # Middlebury 2014 & 2021 (direct per-file URLs)
            for ds in ("middlebury_2014", "middlebury_2021"):
                for e in missing_rgbd.get(ds, []):
                    print(f"[fetch] {e['id']} <- {e['source_url']}", flush=True)
                    rp, pp, cp = tdp / "im.png", tdp / "disp.pfm", tdp / "calib.txt"
                    atomic_download(e["source_url"], rp)
                    atomic_download(e["depth_source_url"], pp)
                    atomic_download(e["calib_source_url"], cp)
                    rgb = _ds_rgb_box(np, np.asarray(Image.open(rp).convert("RGB"), dtype=np.uint8), 2)
                    fx, doffs, bl = _parse_midd_calib(cp)
                    disp = _read_pfm(np, pp)
                    denom = disp + doffs
                    ok = np.isfinite(disp) & (disp > 0.0) & (denom > 0.0)
                    z = np.full_like(disp, np.nan, dtype=np.float32)
                    z[ok] = (bl * fx) / denom[ok] / 1000.0
                    z[~((z > 0.0) & (z <= 1000.0))] = np.nan
                    dep = _ds_depth_median(np, z, 2)
                    dep_le = np.where(np.isfinite(dep) & (dep > 0.0), dep, np.float32(np.nan)).astype("<f4")
                    _save_png_atomic(Image.fromarray(rgb), resolve_cache_path(e["image_path"], cache_dir))
                    atomic_write_bytes(resolve_cache_path(e["depth_path"], cache_dir), dep_le.tobytes())
                    fetched += 1

            # DIODE val (single tar.gz)
            if missing_rgbd.get("diode_val"):
                items = missing_rgbd["diode_val"]
                arc = tdp / "diode_val.tar.gz"
                print(f"[fetch] DIODE val archive ({len(items)} missing scenes)", flush=True)
                atomic_download(items[0]["source_url"], arc, timeout=900)
                want = {m for e in items for m in (e["archive_member"], e["depth_archive_member"], e["mask_archive_member"])}
                ext = tdp / "diode"
                ext.mkdir(exist_ok=True)
                with tarfile.open(arc, "r:gz") as tf:
                    for member in tf:
                        name = member.name.lstrip("./")
                        if name in want and member.isfile():
                            out_p = _resolve_under(ext, name)
                            out_p.parent.mkdir(parents=True, exist_ok=True)
                            src_f = tf.extractfile(member)
                            assert src_f is not None
                            with out_p.open("wb") as of:
                                shutil.copyfileobj(src_f, of)
                for e in items:
                    rgb_p = _resolve_under(ext, e["archive_member"])
                    dep_p = _resolve_under(ext, e["depth_archive_member"])
                    msk_p = _resolve_under(ext, e["mask_archive_member"])
                    rgb = np.asarray(Image.open(rgb_p).convert("RGB"), dtype=np.uint8)
                    d = np.load(dep_p, allow_pickle=False).squeeze().astype(np.float32)
                    m = np.load(msk_p, allow_pickle=False).squeeze()
                    dep_le = np.where((m > 0) & np.isfinite(d) & (d > 0.0) & (d <= 350.0), d, np.float32(np.nan)).astype("<f4")
                    _save_png_atomic(Image.fromarray(rgb), resolve_cache_path(e["image_path"], cache_dir))
                    atomic_write_bytes(resolve_cache_path(e["depth_path"], cache_dir), dep_le.tobytes())
                    fetched += 1
                arc.unlink(missing_ok=True)
                shutil.rmtree(ext, ignore_errors=True)

            # BOP HOPE (single zip)
            if missing_rgbd.get("bop_hope"):
                items = missing_rgbd["bop_hope"]
                arc = tdp / "hope_test_realsense.zip"
                print(f"[fetch] BOP HOPE archive ({len(items)} missing scenes)", flush=True)
                atomic_download(items[0]["source_url"], arc, timeout=600)
                with zipfile.ZipFile(arc) as zf:
                    for e in items:
                        with zf.open(e["archive_member"]) as rf:
                            rgb = _ds_rgb_box(np, np.asarray(Image.open(rf).convert("RGB"), dtype=np.uint8), 2)
                        with zf.open(e["depth_archive_member"]) as df:
                            raw = np.asarray(Image.open(df), dtype=np.float32)
                        z = raw * float(e["intrinsics"]["depth_scale_mm"]) / 1000.0
                        z = np.where(np.isfinite(z) & (z > 0.0) & (z <= 100.0), z, np.nan).astype(np.float32)
                        dep = _ds_depth_median(np, z, 2)
                        dep_le = np.where(np.isfinite(dep) & (dep > 0.0), dep, np.float32(np.nan)).astype("<f4")
                        _save_png_atomic(Image.fromarray(rgb), resolve_cache_path(e["image_path"], cache_dir))
                        atomic_write_bytes(resolve_cache_path(e["depth_path"], cache_dir), dep_le.tobytes())
                        fetched += 1
                arc.unlink(missing_ok=True)

            # ETH3D DSLR (per-scene .7z pairs)
            if missing_rgbd.get("eth3d_dslr"):
                if shutil.which("7z") is None:
                    raise RuntimeError("Re-materializing ETH3D DSLR scenes requires `7z` on PATH.")
                by_pair: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
                for e in missing_rgbd["eth3d_dslr"]:
                    by_pair[(e["source_url"], e["depth_source_url"])].append(e)
                for (ju, du), items in by_pair.items():
                    j7, d7, ext = tdp / "j.7z", tdp / "d.7z", tdp / "eth"
                    ext.mkdir(exist_ok=True)
                    print(f"[fetch] ETH3D {ju} ({len(items)} missing frames)", flush=True)
                    atomic_download(ju, j7, timeout=900)
                    atomic_download(du, d7, timeout=900)
                    j_members = [e["archive_member"] for e in items]
                    d_members = [e["depth_archive_member"] for e in items]
                    for mem in j_members + d_members:
                        _resolve_under(ext, mem)
                    subprocess.run(["7z", "x", "-y", f"-o{ext}", "--", str(j7)] + j_members,
                                   check=True, stdout=subprocess.DEVNULL)
                    subprocess.run(["7z", "x", "-y", f"-o{ext}", "--", str(d7)] + d_members,
                                   check=True, stdout=subprocess.DEVNULL)
                    for e in items:
                        im = Image.open(_resolve_under(ext, e["archive_member"])).convert("RGB")
                        iw, ih = im.size
                        rgb = _ds_rgb_box(np, np.asarray(im, dtype=np.uint8), 6)
                        raw = np.fromfile(_resolve_under(ext, e["depth_archive_member"]), dtype="<f4").reshape(ih, iw)
                        raw = np.where(np.isfinite(raw) & (raw > 0.0) & (raw <= 1000.0), raw, np.nan)
                        dep = _ds_depth_median(np, raw, 6)
                        dep_le = np.where(np.isfinite(dep) & (dep > 0.0), dep, np.float32(np.nan)).astype("<f4")
                        _save_png_atomic(Image.fromarray(rgb), resolve_cache_path(e["image_path"], cache_dir))
                        atomic_write_bytes(resolve_cache_path(e["depth_path"], cache_dir), dep_le.tobytes())
                        fetched += 1
                    j7.unlink(missing_ok=True)
                    d7.unlink(missing_ok=True)
                    shutil.rmtree(ext, ignore_errors=True)
    return fetched


# ---- Depth verification worker (pure stdlib; optional numpy fast-path) ----

def _check_depth_file(args: tuple[str, int, int, str, list[int], list[int] | None, float, float]) -> dict[str, Any]:
    path_s, w, h, want_sha, troi, broi, z_lo, z_hi = args
    p = Path(path_s)
    if not p.is_file():
        return {"error": f"missing depth file {path_s}"}
    raw = p.read_bytes()
    if len(raw) != w * h * 4:
        return {"error": f"depth byte size {len(raw)} != {w*h*4} for {path_s}"}
    got_sha = hashlib.sha256(raw).hexdigest()
    if got_sha != want_sha:
        return {"error": f"depth sha256 mismatch for {path_s}: got {got_sha}, want {want_sha}"}

    try:
        import numpy as np  # type: ignore
        arr = np.frombuffer(raw, dtype="<f4").reshape(h, w)
        is_nan = np.isnan(arr)
        bad = int(np.count_nonzero(~is_nan & (~np.isfinite(arr) | (arr <= 0.0))))
        nan_cnt = int(np.count_nonzero(is_nan))

        def roi_stat(box: list[int]) -> tuple[float, float]:
            x0, y0, x1, y1 = box
            sub = arr[y0:y1, x0:x1]
            ok = sub[np.isfinite(sub) & (sub >= z_lo) & (sub <= z_hi)]
            vf = float(ok.size) / float(sub.size)
            med = float(np.median(ok)) if ok.size else float("nan")
            return vf, med

        t_vf, t_med = roi_stat(troi)
        b_res = roi_stat(broi) if broi is not None else None
        return {"bad_px": bad, "nan_px": nan_cnt, "t_vf": t_vf, "t_med": t_med, "b_res": b_res}
    except ImportError:
        pass

    # Pure-stdlib IEEE754 f32 LE bit check:
    # For uint32 u: NaN iff (u & 0x7fffffff) > 0x7f800000;
    # finite strictly positive iff 0 < u < 0x7f800000.
    uarr = array.array("I")
    uarr.frombytes(raw)
    if sys.byteorder != "little":
        uarr.byteswap()
    bad = 0
    nan_cnt = 0
    for u in uarr:
        if 0 < u < 0x7F800000:
            continue
        if (u & 0x7FFFFFFF) > 0x7F800000:
            nan_cnt += 1
        else:
            bad += 1

    farr = array.array("f")
    farr.frombytes(raw)
    if sys.byteorder != "little":
        farr.byteswap()

    def roi_stat_py(box: list[int]) -> tuple[float, float]:
        x0, y0, x1, y1 = box
        vals: list[float] = []
        for y in range(y0, y1):
            base = y * w
            for v in farr[base + x0: base + x1]:
                if z_lo <= v <= z_hi:  # False for NaN and Inf
                    vals.append(v)
        tot = (x1 - x0) * (y1 - y0)
        return len(vals) / tot, (statistics.median(vals) if vals else float("nan"))

    t_vf, t_med = roi_stat_py(troi)
    b_res = roi_stat_py(broi) if broi is not None else None
    return {"bad_px": bad, "nan_px": nan_cnt, "t_vf": t_vf, "t_med": t_med, "b_res": b_res}


# ---- Main verification ----

def verify_all(data_dir: Path, cache_dir: Path, fixture_only: bool = False) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    mpath = data_dir / "manifest.json"
    cpath = data_dir / "sensor_noise_calibration.json"
    manifest = json.loads(mpath.read_text())
    cal = json.loads(cpath.read_text())

    # 1. Committable size & hygiene (exclude cache/ and __pycache__/)
    committable_bytes = 0
    cache_resolved = cache_dir.resolve()
    for root, dirs, files in os.walk(data_dir):
        rp = Path(root).resolve()
        dirs[:] = [
            d for d in dirs
            if d not in ("cache", "__pycache__") and (rp / d).resolve() != cache_resolved
        ]
        for fn in files:
            if fn.endswith(".pyc"):
                continue
            fp = Path(root) / fn
            committable_bytes += fp.stat().st_size
            low = fn.lower()
            check(
                not low.endswith(
                    (".dng", ".raw", ".bin", ".jpg", ".jpeg", ".png", ".gif", ".webp", ".f32", ".npy", ".npz")
                ),
                f"Disallowed binary/image/depth file in committable tree: {fp}",
            )
    check(committable_bytes <= MAX_COMMITTABLE_BYTES,
          f"Committable size {committable_bytes} exceeds {MAX_COMMITTABLE_BYTES} bytes (2 MiB)")

    # 2. Calibration file SHA-256 & deterministically generated offline CI fixture
    cal_sha = sha256_file(cpath)
    check(cal_sha == manifest["sensor_noise_calibration"]["sha256"],
          f"sensor_noise_calibration.json sha256 mismatch: {cal_sha}")
    check(len(cal["samples"]) == manifest["sensor_noise_calibration"]["n_dng_samples"],
          "n_dng_samples mismatch")
    check(len(cal["external_references_cached"]) == manifest["sensor_noise_calibration"]["n_external_refs"],
          "n_external_refs mismatch")

    sha_checked = 0
    fx = manifest["ci_fixture"]
    with tempfile.TemporaryDirectory(prefix="gr_ci_fixture_") as fx_tmp:
        fx_ip, fx_dp, fx_rgb = _generate_ci_fixture(Path(fx_tmp))
        rgb_sha = hashlib.sha256(fx_rgb).hexdigest()
        if len(fx_rgb) == fx["rgb_bytes"] and rgb_sha == fx["rgb_sha256"]:
            sha_checked += 1
            check(read_png_ihdr(fx_ip) == (fx["width"], fx["height"], 8, 2), "CI fixture PNG IHDR mismatch")
            check(_decode_filter0_png_rgb(fx_ip, fx["width"], fx["height"]) == fx_rgb,
                  "CI fixture PNG round-trip RGB mismatch")
        else:
            errors.append(f"CI fixture RGB sha256/bytes mismatch: len={len(fx_rgb)} sha={rgb_sha}")
        fx_res = _check_depth_file((
            str(fx_dp), fx["width"], fx["height"], fx["depth_sha256"],
            fx["target_roi_xyxy_px"], fx["background_roi_xyxy_px"], 0.06, 100.0,
        ))
    check("error" not in fx_res, f"CI fixture depth error: {fx_res.get('error')}")
    if "error" not in fx_res:
        sha_checked += 1
        check(fx_res["bad_px"] == 0, f"CI fixture has {fx_res['bad_px']} non-positive/Inf pixels")
        check(fx_res["nan_px"] == fx["expected_nan_pixels"], "CI fixture NaN count mismatch")
        check(fx_res["t_vf"] == 1.0 and abs(fx_res["t_med"] - fx["subject_depth_m"]) < 1e-4,
              "CI fixture target ROI depth mismatch")
        check(fx_res["b_res"] is not None and abs(fx_res["b_res"][1] - fx["background_depth_m"]) < 1e-4,
              "CI fixture bg ROI depth mismatch")

    # 3. PDAF geometry & split lock
    pg = manifest["pdaf_geometry"]
    for i in range(4):
        check(abs(pg["imx293_gr3_gr3x"]["norm_xyxy"][i] - IMX293_BOX[i]) < 1e-7, "IMX293 PDAF box mismatch")
        check(abs(pg["imx571_gr4"]["norm_xyxy"][i] - IMX571_BOX[i]) < 1e-7, "IMX571 PDAF box mismatch")

    rgbd = manifest["rgbd_scenes"]
    human = manifest["human_scenes"]
    check(len(rgbd) >= 80, f"Expected >= 80 RGB-D scenes, got {len(rgbd)}")
    check(len(human) >= 40, f"Expected >= 40 human scenes, got {len(human)}")
    rgbd_datasets = {e["dataset"] for e in rgbd}
    check(len(rgbd_datasets) >= 3, f"Expected >= 3 RGB-D datasets, got {len(rgbd_datasets)}")

    lock_lines = sorted(
        [f"rgbd|{e['id']}|{e['physical_scene_id']}|{e['split']}" for e in rgbd]
        + [f"human|{e['id']}|{e['physical_scene_id']}|{e['split']}" for e in human]
    )
    got_lock = hashlib.sha256("\n".join(lock_lines).encode("utf-8")).hexdigest()
    check(got_lock == manifest["split_policy"]["split_lock_sha256"],
          f"split_lock_sha256 mismatch: got {got_lock}")

    # Check 30/20/50 split ratios, unique IDs, unique image SHA-256s, zero physical-scene leakage
    for pack_name, items, count_key in [("rgbd", rgbd, "rgbd_counts"), ("human", human, "human_counts")]:
        ids = [e["id"] for e in items]
        check(len(ids) == len(set(ids)), f"Duplicate IDs in {pack_name}")
        shas = [e["image_sha256"] for e in items]
        check(len(shas) == len(set(shas)), f"Duplicate image_sha256 in {pack_name}")
        sc_to_splits: dict[str, set[str]] = collections.defaultdict(set)
        sp_cnt = collections.Counter()
        for e in items:
            check(e["split"] in ("train", "val", "holdout"), f"Bad split in {e['id']}: {e['split']}")
            sc_to_splits[e["physical_scene_id"]].add(e["split"])
            sp_cnt[e["split"]] += 1
        leaks = {g: sorted(v) for g, v in sc_to_splits.items() if len(v) > 1}
        check(not leaks, f"Cross-split physical-scene leakage in {pack_name}: {leaks}")
        for s, want_f in (("train", 0.30), ("val", 0.20), ("holdout", 0.50)):
            check(sp_cnt[s] == manifest["split_policy"][count_key][s],
                  f"{pack_name} {s} count mismatch vs split_policy")
            frac = sp_cnt[s] / len(items)
            check(abs(frac - want_f) <= 0.01,
                  f"{pack_name} {s} fraction {frac:.4f} deviates from {want_f}")

    # 4. RGB-D metadata + regime coverage
    z_lo, z_hi = manifest["depth_validity_bounds_m"]
    min_vf = manifest["target_roi_min_valid_fraction"]
    allowed_ds = set(manifest["allowed_depth_sources"])
    rgbd_cov: dict[str, dict[str, int]] = {
        t: {"train": 0, "val": 0, "holdout": 0} for t in manifest["required_rgbd_regime_tags"]
    }
    expected_cache_files: set[Path] = set()
    depth_jobs = []

    for e in rgbd:
        eid = e["id"]
        w, h = e["width"], e["height"]
        check(e["depth_source"] in allowed_ds, f"{eid}: invalid depth_source {e['depth_source']}")
        check(bool(e["source_url"] and e["depth_source_url"] and e["license"] and e["license_url"]),
              f"{eid}: missing provenance/license")
        check(e["image_path"].startswith("cache/rgbd/") and e["depth_path"].startswith("cache/rgbd/"),
              f"{eid}: paths must live under cache/rgbd/")
        check(e["depth_bytes"] == w * h * 4, f"{eid}: depth_bytes != w*h*4")

        tr = e["target_roi"]
        tx0, ty0, tx1, ty1 = tr["bbox_xyxy_px"]
        check(0 <= tx0 < tx1 <= w and 0 <= ty0 < ty1 <= h, f"{eid}: invalid target_roi px")
        tbn = (tx0 / w, ty0 / h, tx1 / w, ty1 / h)
        zone = strict_pdaf_zone(tbn)
        check(zone == tr["pdaf_zone"], f"{eid}: target_roi not strictly in {tr['pdaf_zone']} (got {zone})")
        tags = set(e["regime_tags"])
        check(zone in tags, f"{eid}: missing zone tag {zone}")
        check(sum(t.startswith("pdaf_") for t in tags) == 1, f"{eid}: must have exactly 1 pdaf_ tag")
        dt = dist_tier(e["subject_depth_m"])
        check(dt in tags and sum(t.startswith("dist_") for t in tags) == 1,
              f"{eid}: dist tag mismatch for z={e['subject_depth_m']}")
        check(z_lo <= e["subject_depth_m"] <= z_hi, f"{eid}: subject_depth_m out of bounds")
        check(tr["valid_depth_fraction"] >= min_vf, f"{eid}: valid_depth_fraction < {min_vf}")

        br = e.get("background_roi")
        if br is not None:
            bx0, by0, bx1, by1 = br["bbox_xyxy_px"]
            check(0 <= bx0 < bx1 <= w and 0 <= by0 < by1 <= h, f"{eid}: invalid bg_roi px")
            check(box_disjoint((tx0, ty0, tx1, ty1), (bx0, by0, bx1, by1)),
                  f"{eid}: bg_roi overlaps target_roi")
            check(br["valid_depth_fraction"] >= 0.80, f"{eid}: bg_roi valid_depth_fraction < 0.80")
            check(abs((br["bg_depth_m"] - e["subject_depth_m"]) - br["depth_gap_m"]) <= 0.002,
                  f"{eid}: bg depth_gap_m mismatch")

        m = tr["metrics"]
        rad = e["radiance_metadata"]
        check(rad["specular_boost_linear"] >= 1.0, f"{eid}: specular_boost_linear < 1.0")
        check(rad["specular_boost_source"] in {
            "none_unclipped", "measured_multi_exposure_bracket",
            "measured_multi_exposure_bracket_unclipped", "recommended_inverse_tonemap_heuristic",
        }, f"{eid}: unknown specular_boost_source")
        if "fg_busy_bg" in tags:
            check(br is not None and br["depth_gap_m"] >= 1.0 and br["grad_rms"] >= 0.045,
                  f"{eid}: fg_busy_bg tag violates gap>=1.0m or grad_rms>=0.045")
        if "horizontal_dominant" in tags:
            check(m["horiz_edge_energy_ratio_egy_over_egx"] >= 3.5 and m["grad_y_rms"] >= 0.025,
                  f"{eid}: horizontal_dominant tag violates threshold")
        if "periodic_aliasing" in tags:
            check((m["autocorr_x_peak"] >= 0.35 and m["grad_x_rms"] >= 0.025)
                  or (m["autocorr_y_peak"] >= 0.50 and m["grad_y_rms"] >= 0.025),
                  f"{eid}: periodic_aliasing tag violates threshold")
        if "low_contrast" in tags:
            check(m["luma_std_srgb"] <= 0.028 and m["grad_rms"] <= 0.012,
                  f"{eid}: low_contrast tag violates threshold")
        if "hdr_specular" in tags:
            check(rad["srgb_luma_p999"] >= 0.95 and rad["dynamic_range_ratio_p999_over_med"] >= 8.0,
                  f"{eid}: hdr_specular tag violates threshold")
        if "dark_point_specular" in tags:
            check(rad["srgb_luma_median"] <= 0.24 and rad["srgb_luma_p999"] >= 0.92
                  and rad["dynamic_range_ratio_p999_over_med"] >= 18.0,
                  f"{eid}: dark_point_specular tag violates threshold")
        if "dim_low_light" in tags:
            check(rad["srgb_luma_median"] <= 0.20, f"{eid}: dim_low_light tag violates threshold")
        if "strong_backlight" in tags:
            check(m["backlight_ratio_surround_p80_over_fg"] >= 5.0 and m["surround_p92_linear"] >= 0.45,
                  f"{eid}: strong_backlight tag violates threshold")

        for t in tags:
            if t in rgbd_cov:
                rgbd_cov[t][e["split"]] += 1

        if not fixture_only:
            ip = resolve_cache_path(e["image_path"], cache_dir)
            dp = resolve_cache_path(e["depth_path"], cache_dir)
            expected_cache_files.add(ip)
            expected_cache_files.add(dp)
            if file_matches(ip, e["image_sha256"], e["image_bytes"]):
                sha_checked += 1
                check(read_png_ihdr(ip) == (w, h, 8, 2), f"{eid}: PNG IHDR mismatch")
            else:
                errors.append(f"{eid}: missing or sha256/bytes mismatch on {ip}")
            depth_jobs.append((
                str(dp), w, h, e["depth_sha256"],
                tr["bbox_xyxy_px"], br["bbox_xyxy_px"] if br else None, z_lo, z_hi,
            ))

    for t, counts in rgbd_cov.items():
        check(counts["holdout"] >= 1, f"RGB-D regime {t} has empty holdout!")
        check(counts["train"] >= 1 and counts["val"] >= 1,
              f"RGB-D regime {t} missing train/val: {counts}")

    if depth_jobs:
        workers = min(8, max(1, os.cpu_count() or 1))
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_check_depth_file, depth_jobs, chunksize=4))
        for e, res in zip(rgbd, results):
            eid = e["id"]
            if "error" in res:
                errors.append(f"{eid}: {res['error']}")
                continue
            sha_checked += 1
            check(res["bad_px"] == 0, f"{eid}: {res['bad_px']} non-positive or Inf depth pixels")
            check(res["t_vf"] >= min_vf, f"{eid}: target ROI valid fraction {res['t_vf']:.4f} < {min_vf}")
            check(abs(res["t_vf"] - e["target_roi"]["valid_depth_fraction"]) <= 1e-3,
                  f"{eid}: target ROI valid fraction drift")
            check(abs(res["t_med"] - e["subject_depth_m"]) <= 1e-3,
                  f"{eid}: target ROI median {res['t_med']:.4f} != {e['subject_depth_m']:.4f}")
            if e.get("background_roi") is not None and res["b_res"] is not None:
                b_vf, b_med = res["b_res"]
                check(b_vf >= 0.80, f"{eid}: bg ROI valid fraction {b_vf:.4f} < 0.80")
                check(abs(b_med - e["background_roi"]["bg_depth_m"]) <= 1e-3,
                      f"{eid}: bg ROI median {b_med:.4f} != {e['background_roi']['bg_depth_m']:.4f}")

    # 5. Human eval pack
    human_cov: dict[str, dict[str, int]] = {
        t: {"train": 0, "val": 0, "holdout": 0} for t in manifest["required_human_regime_tags"]
    }
    total_boxes = collections.Counter()
    for e in human:
        eid = e["id"]
        w, h = e["width"], e["height"]
        check(bool(e["source_url"] and e["license"] and e["license_url"]),
              f"{eid}: missing provenance/license")
        check("-ND-" not in e["license"] and "NoDerivs" not in e["license"],
              f"{eid}: NoDerivs license disallowed for transcoded PNG: {e['license']}")
        check(e["image_path"].startswith("cache/human/"), f"{eid}: path must live under cache/human/")
        bc = collections.Counter()
        for b in e["boxes"]:
            cat = b["category"]
            check(cat in ("person", "head", "face", "eye"), f"{eid}: bad box category {cat}")
            x0, y0, x1, y1 = b["bbox_xyxy_px"]
            check(0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h, f"{eid}: invalid box {b['bbox_xyxy_px']}")
            nx0, ny0, nx1, ny1 = b["bbox_xyxy_norm"]
            check(
                abs(nx0 - x0 / w) <= 2e-4 and abs(ny0 - y0 / h) <= 2e-4
                and abs(nx1 - x1 / w) <= 2e-4 and abs(ny1 - y1 / h) <= 2e-4,
                f"{eid}: bbox_xyxy_norm inconsistent with px",
            )
            bc[cat] += 1
            total_boxes[cat] += 1
        for cat in ("person", "head", "face", "eye"):
            check(bc[cat] == e["box_counts"][cat], f"{eid}: box_counts[{cat}] mismatch")
        check(bc["person"] >= 1 and (bc["head"] >= 1 or bc["face"] >= 1),
              f"{eid}: must have >=1 person and >=1 head/face box")
        for kp_entry in e.get("keypoints_persons", []):
            kps = kp_entry["keypoints_xyv"]
            check(len(kps) == 17, f"{eid}: expected 17 keypoints, got {len(kps)}")
            for x, y, v in kps:
                check(v in (0, 1, 2), f"{eid}: bad keypoint visibility {v}")
                if v > 0:
                    check(0.0 <= x <= w and 0.0 <= y <= h, f"{eid}: keypoint out of bounds ({x},{y})")
        pt = e["primary_target_bbox_xyxy_norm"]
        check(point_pdaf_zone(0.5 * (pt[0] + pt[2]), 0.5 * (pt[1] + pt[3])) == e["primary_pdaf_zone"],
              f"{eid}: primary_pdaf_zone mismatch")
        for t in e["regime_tags"]:
            if t in human_cov:
                human_cov[t][e["split"]] += 1
        if not fixture_only:
            ip = resolve_cache_path(e["image_path"], cache_dir)
            expected_cache_files.add(ip)
            if file_matches(ip, e["image_sha256"], e["image_bytes"]):
                sha_checked += 1
                check(read_png_ihdr(ip) == (w, h, 8, 2), f"{eid}: PNG IHDR mismatch")
            else:
                errors.append(f"{eid}: missing or sha256/bytes mismatch on {ip}")

    for t, counts in human_cov.items():
        check(counts["holdout"] >= 1, f"Human regime {t} has empty holdout!")
        check(counts["train"] >= 1 and counts["val"] >= 1,
              f"Human regime {t} missing train/val: {counts}")

    # 6. DNG calibration, PTC residual recomputation, & raw TIFF/EXIF check
    dng_residuals: dict[str, Any] = {}
    for s in cal["samples"]:
        sid = s["id"]
        check(bool(s["source_url"] and s["license"] and s["license_url"]),
              f"{sid}: missing DNG provenance/license")
        check(s["path"].startswith("cache/dng/"), f"{sid}: path must live under cache/dng/")
        pch = s["primary_channel"]
        ptc = s["empirical_ptc"][pch]
        check(ptc["status"] == "ok" and len(ptc.get("bins", [])) >= 5, f"{sid}: missing primary PTC bins")
        bins = ptc.get("bins", [])
        for fit_key, var_key in (("fit_detrend", "var_detrend_dn2"), ("fit_haar_hh", "var_hh_dn2")):
            ft = ptc[fit_key]
            g = ft["shot_gain_dn_per_e"]
            r0 = ft["read_var_dn2"]
            check(g > 0.0 and r0 >= 0.0, f"{sid} {fit_key}: invalid gain/read_var")
            check(abs(math.sqrt(r0) - ft["read_sigma_dn"]) <= 0.002,
                  f"{sid} {fit_key}: read_sigma_dn != sqrt(read_var_dn2)")
            xs = [b["mu_dn"] for b in bins]
            ys = [b[var_key] for b in bins]
            preds = [g * x + r0 for x in xs]
            rels = [(y - p) / max(p, 1e-3) for y, p in zip(ys, preds)]
            inl = [i for i, rl in enumerate(rels) if abs(rl) <= 0.30]
            if len(inl) < 3:
                inl = list(range(len(xs)))
            yi = [ys[i] for i in inl]
            pi = [preds[i] for i in inl]
            ri = [rels[i] for i in inl]
            ybar = sum(yi) / len(yi)
            ss_res = sum((y - p) ** 2 for y, p in zip(yi, pi))
            ss_tot = sum((y - ybar) ** 2 for y in yi)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            rel_rmse = math.sqrt(sum(r * r for r in ri) / len(ri))
            rmse = math.sqrt(ss_res / len(yi))
            check(len(inl) == ft["n_inlier_bins"],
                  f"{sid} {fit_key}: inlier count {len(inl)} != {ft['n_inlier_bins']}")
            check(abs(r2 - ft["r2_inliers"]) <= 0.001,
                  f"{sid} {fit_key}: r2 {r2:.4f} != {ft['r2_inliers']:.4f}")
            check(abs(rel_rmse - ft["rel_rmse_inliers"]) <= 0.001,
                  f"{sid} {fit_key}: rel_rmse {rel_rmse:.4f} != {ft['rel_rmse_inliers']:.4f}")
            check(abs(rmse - ft["rmse_var_dn2_inliers"]) <= max(0.05, 0.001 * rmse),
                  f"{sid} {fit_key}: rmse {rmse:.3f} != {ft['rmse_var_dn2_inliers']:.3f}")
            check(r2 >= 0.90 and rel_rmse <= 0.20,
                  f"{sid} {fit_key}: poor PTC fit r2={r2:.4f} rel_rmse={rel_rmse:.4f}")
            if fit_key == "fit_detrend":
                dng_residuals[sid] = {
                    "r2": round(r2, 4), "rel_rmse": round(rel_rmse, 4),
                    "inliers": f"{len(inl)}/{len(bins)}",
                }
        ob = s["optical_black_top"]
        check(ob["status"] == "ok" and ob["std_dn_5sig"] > 0.5 and ob["n_pixels_kept"] >= 10000,
              f"{sid}: invalid optical_black_top measurement")

        if not fixture_only:
            dp = resolve_cache_path(s["path"], cache_dir)
            expected_cache_files.add(dp)
            if file_matches(dp, s["sha256"], s["bytes"]):
                sha_checked += 1
                ifd0, exif, raw_ifd = inspect_dng_tags(dp)
                ex = s["exif"]
                check(ifd0.get(271) == ex["make"], f"{sid}: EXIF Make mismatch")
                check(ifd0.get(272) == ex["model"], f"{sid}: EXIF Model mismatch")
                iso_got = exif.get(34855) or exif.get(34865)
                check(iso_got == ex["iso"], f"{sid}: EXIF ISO {iso_got} != {ex['iso']}")
                check(raw_ifd.get(256) == ex["raw_width"] and raw_ifd.get(257) == ex["raw_height"],
                      f"{sid}: raw dims mismatch")
                check(raw_ifd.get(258) == 14, f"{sid}: BitsPerSample != 14")
                check(raw_ifd.get(50714) == ex["black_level"], f"{sid}: BlackLevel mismatch")
                check(raw_ifd.get(50717) == ex["white_level"], f"{sid}: WhiteLevel mismatch")
                check(raw_ifd.get(50829) == ex["active_area_tlbr"], f"{sid}: ActiveArea mismatch")
                check(raw_ifd.get(33422) == ex["cfa_pattern"], f"{sid}: CFAPattern mismatch")
                check(raw_ifd.get(51041, ifd0.get(51041)) == ex["dng_noise_profile_tag_51041"],
                      f"{sid}: NoiseProfile tag 51041 mismatch")
                fl_got = exif.get(37386)
                fn_got = exif.get(33437)
                be_got = ifd0.get(50730, raw_ifd.get(50730))
                check(isinstance(fl_got, (int, float)) and abs(fl_got - ex["focal_length_mm"]) <= 0.01,
                      f"{sid}: EXIF FocalLength (37386) {fl_got!r} != {ex['focal_length_mm']}")
                check(isinstance(fn_got, (int, float)) and abs(fn_got - ex["f_number"]) <= 0.01,
                      f"{sid}: EXIF FNumber (33437) {fn_got!r} != {ex['f_number']}")
                check(isinstance(be_got, (int, float)) and abs(be_got - ex["baseline_exposure_ev"]) <= 0.01,
                      f"{sid}: DNG BaselineExposure (50730) {be_got!r} != {ex['baseline_exposure_ev']}")
            else:
                errors.append(f"{sid}: missing or sha256/bytes mismatch on {dp}")

    # Verify external refs & ISO coverage matrix consistency
    pub_ref_data = None
    for ref in cal["external_references_cached"]:
        check(ref["path"].startswith("cache/dng/external_refs/"), f"{ref['id']}: bad path")
        if not fixture_only:
            rp = resolve_cache_path(ref["path"], cache_dir)
            expected_cache_files.add(rp)
            if file_matches(rp, ref["sha256"], ref["bytes"]):
                sha_checked += 1
                if ref["id"] == "published_ptc_reference_parsed":
                    pub_ref_data = json.loads(rp.read_text())
            else:
                errors.append(f"{ref['id']}: missing or sha256/bytes mismatch on {rp}")

    for mkey, iso_map in cal["iso_coverage_matrix"].items():
        for iso_s, cell in iso_map.items():
            iso = int(iso_s)
            want_emp = [s["id"] for s in cal["samples"] if s["model_key"] == mkey and s["exif"]["iso"] == iso]
            check(cell["empirical_dng_ids"] == want_emp, f"iso_matrix {mkey}/{iso} empirical mismatch")
            if pub_ref_data is not None:
                p2p_m = pub_ref_data["photonstophotos"]["models"].get(mkey, {}).get("per_iso", [])
                dt_m = pub_ref_data["darktable_noiseprofiles"]["models"].get(mkey, {}).get("profiles", [])
                check(cell["p2p_cached"] == any(r["iso_nominal"] == iso for r in p2p_m),
                      f"iso_matrix {mkey}/{iso} p2p_cached mismatch")
                check(cell["darktable_cached"] == any(p["iso"] == iso for p in dt_m),
                      f"iso_matrix {mkey}/{iso} darktable_cached mismatch")

    # 7. Cache disk budget & orphan check
    cache_bytes = 0
    orphans: list[str] = []
    if not fixture_only:
        for root, _, files in os.walk(cache_dir):
            for fn in files:
                fp = (Path(root) / fn).resolve()
                cache_bytes += fp.stat().st_size
                if fp not in expected_cache_files:
                    orphans.append(str(fp))
        check(not orphans, f"Unexpected orphan files in cache/: {orphans[:10]} (total {len(orphans)})")
        check(committable_bytes + cache_bytes <= MAX_TOTAL_BYTES,
              f"Total size {committable_bytes + cache_bytes} exceeds {MAX_TOTAL_BYTES} bytes (2.5 GB)")

    summary = {
        "mode": "fixture_only" if fixture_only else "full",
        "ok": not errors,
        "error_count": len(errors),
        "sha256_verified": sha_checked,
        "committable_bytes": committable_bytes,
        "cache_bytes": cache_bytes,
        "total_bytes": committable_bytes + cache_bytes,
        "split_lock_sha256": got_lock,
        "rgbd_total": len(rgbd),
        "rgbd_datasets": sorted(rgbd_datasets),
        "rgbd_splits": manifest["split_policy"]["rgbd_counts"],
        "rgbd_physical_scene_groups": len({e["physical_scene_id"] for e in rgbd}),
        "rgbd_coverage": rgbd_cov,
        "human_total": len(human),
        "human_splits": manifest["split_policy"]["human_counts"],
        "human_physical_scene_groups": len({e["physical_scene_id"] for e in human}),
        "human_boxes": dict(total_boxes),
        "human_coverage": human_cov,
        "dng_samples": len(cal["samples"]),
        "dng_ptc_residuals": dng_residuals,
        "orphan_cache_files": len(orphans),
    }
    return errors, summary


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Idempotent fetcher/verifier for ricoh-gr-af-bench-v1")
    ap.add_argument("--data-dir", type=Path, default=script_dir,
                    help="Directory containing manifest.json & sensor_noise_calibration.json")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="Cache directory (default: $GR_DATA_DIR or <data-dir>/cache)")
    ap.add_argument("--verify-only", action="store_true",
                    help="Never download; fail if any cached asset is missing or mismatched")
    ap.add_argument("--fixture-only", action="store_true",
                    help="Offline CI mode: verify metadata, splits, PTC residuals & generated smoke fixture only")
    ap.add_argument("--json-summary", type=Path, default=None,
                    help="Optional path to write machine-readable verification summary JSON")
    args = ap.parse_args()

    data_dir = args.data_dir.resolve()
    if args.cache_dir is not None:
        cache_dir = args.cache_dir.resolve()
    elif os.environ.get("GR_DATA_DIR"):
        cache_dir = Path(os.environ["GR_DATA_DIR"]).resolve()
    else:
        cache_dir = (data_dir / "cache").resolve()

    fetched = 0
    if not args.verify_only and not args.fixture_only:
        manifest = json.loads((data_dir / "manifest.json").read_text())
        cal = json.loads((data_dir / "sensor_noise_calibration.json").read_text())
        fetched = fetch_missing(manifest, cal, cache_dir)

    errors, summary = verify_all(data_dir, cache_dir, fixture_only=args.fixture_only)
    summary["fetched_count"] = fetched

    if args.json_summary is not None:
        atomic_write_bytes(args.json_summary, json.dumps(summary, indent=2).encode("utf-8"))

    print(
        f"[verify] mode={summary['mode']} fetched={fetched} sha256_ok={summary['sha256_verified']} "
        f"committable={summary['committable_bytes']/1024:.1f} KiB "
        f"total={summary['total_bytes']/(1024*1024):.1f} MiB "
        f"rgbd={summary['rgbd_total']} ({summary['rgbd_physical_scene_groups']} groups) "
        f"human={summary['human_total']} ({sum(summary['human_boxes'].values())} boxes) "
        f"dng={summary['dng_samples']} orphans={summary['orphan_cache_files']}"
    )
    if errors:
        print(f"[FAIL] {len(errors)} error(s):", file=sys.stderr)
        for err in errors[:50]:
            print(f"  - {err}", file=sys.stderr)
        if len(errors) > 50:
            print(f"  ... and {len(errors) - 50} more", file=sys.stderr)
        return 1
    print(f"[PASS] All checks passed (split_lock={summary['split_lock_sha256'][:16]}...).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
