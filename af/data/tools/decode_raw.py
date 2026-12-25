#!/usr/bin/env python3
"""Optional linear-light proprietary RAW (.ARW/.RAF/.CR2/compressed DNG) decoder.

Invoked by `gr-af-data dedup --raw-python <python>` when encountering a camera
RAW codec not handled by the pure-Rust uncompressed DNG/TIFF/PGM/HDR/EXR/PFM
decoders. Requires `rawpy` and `numpy` (MIT/BSD).

Outputs:
- stdout: little-endian 3-channel float32 PFM (`PF`) in **unclipped linear
  photon space** (black-level subtracted, `gamma=(1, 1)`, `no_auto_bright=True`,
  16-bit/float demosaic, `HighlightMode.Ignore` (unclipped, LibRaw mode 1) with
  no sRGB tone curve).
- stderr: optional `EXIF_JSON:{...}` line when ISO/exposure/aperture are known.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def _area_downsample(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w, c = img.shape
    if max(h, w) <= max_side:
        return img.astype(np.float32, copy=False)
    scale = max_side / float(max(h, w))
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(w * scale)))
    # Fast exact box-average using integer stride pre-binning + index reduction.
    step = max(1, min(h // nh, w // nw))
    if step > 1:
        bh = (h // step) * step
        bw = (w // step) * step
        img = (
            img[:bh, :bw]
            .reshape(bh // step, step, bw // step, step, c)
            .mean(axis=(1, 3), dtype=np.float32)
        )
        h, w, _ = img.shape
    if h == nh and w == nw:
        return img.astype(np.float32, copy=False)
    ys = np.linspace(0, h - 1, nh, dtype=np.float32)
    xs = np.linspace(0, w - 1, nw, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    top = img[y0][:, x0] * (1.0 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1.0 - wx) + img[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--max-side", type=int, default=384)
    args = ap.parse_args()

    try:
        import rawpy  # type: ignore[import-not-found]
    except ImportError:
        sys.stderr.write("rawpy not installed\n")
        return 2

    try:
        with rawpy.imread(args.input) as raw:
            # Linear 16-bit demosaic, half_size=True preserves full SNR & speed
            # for both Bayer and Fujifilm X-Trans 6x6 without sRGB clipping.
            rgb16 = raw.postprocess(
                gamma=(1, 1),
                no_auto_bright=True,
                output_bps=16,
                use_camera_wb=True,
                half_size=True,
                highlight_mode=rawpy.HighlightMode.Ignore,
                output_color=rawpy.ColorSpace.sRGB,
            )
            exif: dict[str, float | int | None] = {
                "iso": None,
                "exposure_s": None,
                "f_number": None,
                "focal_length_mm": None,
            }
            if hasattr(raw, "other"):
                other = raw.other
                iso = getattr(other, "iso_speed", 0)
                shutter = getattr(other, "shutter", 0.0)
                ap_f = getattr(other, "aperture", 0.0)
                fl = getattr(other, "focal_len", 0.0)
                if iso and iso > 0:
                    exif["iso"] = int(round(float(iso)))
                if shutter and shutter > 0:
                    exif["exposure_s"] = float(shutter)
                if ap_f and ap_f > 0:
                    exif["f_number"] = float(ap_f)
                if fl and fl > 0:
                    exif["focal_length_mm"] = float(fl)
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"decode error: {exc}\n")
        return 1

    lin = rgb16.astype(np.float32) / 65535.0
    lin = _area_downsample(lin, max(64, args.max_side))
    # Preserve full highlight-to-shadow ratio in linear photon space by
    # anchoring median positive luminance near 0.18 (highlights remain > 1.0).
    luma = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    pos = luma[luma > 0.0]
    if pos.size > 0:
        med = float(np.median(pos))
        if med > 1e-6:
            lin = lin * np.float32(0.18 / med)
    lin = np.maximum(np.nan_to_num(lin, nan=0.0, posinf=0.0, neginf=0.0), 0.0)

    if any(v is not None for v in exif.values()):
        sys.stderr.write("EXIF_JSON:" + json.dumps(exif) + "\n")

    h, w, _ = lin.shape
    # PFM stores rows bottom-to-top; negative scale means little-endian.
    flipped = np.ascontiguousarray(lin[::-1], dtype="<f4")
    sys.stdout.buffer.write(f"PF\n{w} {h}\n-1.0\n".encode("ascii"))
    sys.stdout.buffer.write(flipped.tobytes())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
