#!/usr/bin/env python3
"""Optional, strictly permissive teacher overlay generator (`AFDTCH01`, `.afdt`).

This stage is **completely optional**: `gr-af-data build` succeeds cleanly when
no `.afdt` overlays exist (leaving `TEACHER_DEPTH` / `TEACHER_SEMANTICS` bits
cleared in `valid_mask` and recording `missing_optional_teacher`).

Supported permissive ONNX teachers (zero PyTorch dependency):
- Face + 5-point eye landmarks: OpenCV Zoo YuNet (`MIT`), via `opencv-python-headless`.
- Optional metric depth ONNX: e.g. Depth-Anything-V2-Small (`Apache-2.0`) exported
  to ONNX, via `onnxruntime`. Base/Large/Giant (`CC-BY-NC-4.0`) are strictly
  rejected by the SPDX allowlist and model-name guard.

Writes `work_dir/teachers/<bundle_stem>.afdt` atomically (`.part` -> rename).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np

CANON_MAGIC = b"AFDCAN01"
TEACHER_MAGIC = b"AFDTCH01"
MASK_W = 48
MASK_H = 32
DP_W = 192
DP_H = 128

ALLOWED_SPDX = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "CC0-1.0",
        "CC-BY-2.0",
        "CC-BY-3.0",
        "CC-BY-4.0",
        "CC-PDM-1.0",
        "Public-Domain",
        "Unlicense",
    }
)

FORBIDDEN_TEACHER_TOKENS = (
    "vitb",
    "vitl",
    "vitg",
    "depth-anything-v2-base",
    "depth-anything-v2-large",
    "depth-anything-v2-giant",
    "insightface",
    "buffalo_",
)


def validate_teacher_license(model_path: str, spdx: str) -> None:
    if spdx not in ALLOWED_SPDX:
        raise ValueError(f"unapproved teacher SPDX {spdx!r} for {model_path}")
    lc = model_path.lower()
    for tok in FORBIDDEN_TEACHER_TOKENS:
        if tok in lc:
            raise ValueError(
                f"teacher {model_path!r} matches non-permissive token {tok!r}"
            )


def _read_exact(stream: Any, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError(f"expected {n} bytes, got {len(buf)}")
        buf.extend(chunk)
    return bytes(buf)


def iter_canonical_bundle(path: Path) -> list[tuple[dict[str, Any], np.ndarray]]:
    import zstandard as zstd  # type: ignore[import-not-found]

    out: list[tuple[dict[str, Any], np.ndarray]] = []
    with path.open("rb") as fh:
        with zstd.ZstdDecompressor().stream_reader(fh) as r:
            if _read_exact(r, 8) != CANON_MAGIC:
                raise ValueError(f"bad AFDCAN01 magic in {path}")
            (count,) = struct.unpack("<I", _read_exact(r, 4))
            for _ in range(count):
                (hlen,) = struct.unpack("<I", _read_exact(r, 4))
                hdr = json.loads(_read_exact(r, hlen).decode("utf-8"))
                w, h = int(hdr["w"]), int(hdr["h"])
                srgb = np.frombuffer(_read_exact(r, w * h * 3), dtype=np.uint8).reshape(
                    (h, w, 3)
                )
                skip = 0
                if hdr.get("has_linear_f16"):
                    skip += w * h * 3 * 2
                if hdr.get("has_depth_f16"):
                    skip += w * h * 2
                for k in ("has_fg_mask", "has_face_mask", "has_eye_mask"):
                    if hdr.get(k):
                        skip += MASK_W * MASK_H
                if hdr.get("has_dual_pixel"):
                    skip += 2 * DP_W * DP_H * 2
                if hdr.get("has_dp_conf"):
                    skip += DP_W * DP_H
                if skip:
                    _read_exact(r, skip)
                out.append((hdr, srgb.copy()))
    return out


def _fill_rect(mask: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> None:
    ix0 = min(MASK_W - 1, max(0, int(np.floor(x0 * MASK_W))))
    ix1 = min(MASK_W, max(ix0 + 1, int(np.ceil(x1 * MASK_W))))
    iy0 = min(MASK_H - 1, max(0, int(np.floor(y0 * MASK_H))))
    iy1 = min(MASK_H, max(iy0 + 1, int(np.ceil(y1 * MASK_H))))
    mask[iy0:iy1, ix0:ix1] = 255


def write_teacher_overlay(
    dst: Path,
    teacher_spdx: list[str],
    entries: list[
        tuple[str, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]
    ],
) -> None:
    import zstandard as zstd  # type: ignore[import-not-found]

    for s in teacher_spdx:
        if s not in ALLOWED_SPDX:
            raise ValueError(f"unapproved teacher SPDX {s!r}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    meta = json.dumps({"teacher_spdx": teacher_spdx, "count": len(entries)}).encode("utf-8")
    with tmp.open("wb") as fh:
        with zstd.ZstdCompressor(level=1).stream_writer(fh) as w:
            w.write(TEACHER_MAGIC)
            w.write(struct.pack("<I", len(meta)))
            w.write(meta)
            for sid, depth, fg, face, eye in entries:
                dh, dw = (depth.shape[0], depth.shape[1]) if depth is not None else (0, 0)
                rh = json.dumps(
                    {
                        "sample_id": sid,
                        "depth_w": int(dw),
                        "depth_h": int(dh),
                        "has_depth": depth is not None,
                        "has_fg": fg is not None,
                        "has_face": face is not None,
                        "has_eye": eye is not None,
                    }
                ).encode("utf-8")
                w.write(struct.pack("<I", len(rh)))
                w.write(rh)
                if depth is not None:
                    w.write(np.ascontiguousarray(depth, dtype="<f2").tobytes())
                for m in (fg, face, eye):
                    if m is not None:
                        w.write(np.ascontiguousarray(m, dtype=np.uint8).tobytes())
    tmp.replace(dst)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--yunet-onnx", type=str, default=None)
    ap.add_argument("--yunet-spdx", type=str, default="MIT")
    ap.add_argument("--depth-onnx", type=str, default=None)
    ap.add_argument("--depth-spdx", type=str, default="Apache-2.0")
    ap.add_argument("--depth-size", type=int, default=256)
    ap.add_argument("--max-bundles", type=int, default=0)
    args = ap.parse_args()

    spdx_list: list[str] = []
    detector = None
    cv2_mod = None
    if args.yunet_onnx:
        validate_teacher_license(args.yunet_onnx, args.yunet_spdx)
        if not Path(args.yunet_onnx).is_file():
            sys.stderr.write(f"[teachers] missing YuNet model {args.yunet_onnx}; skipping\n")
        else:
            import cv2  # type: ignore[import-not-found]

            cv2_mod = cv2
            detector = cv2.FaceDetectorYN.create(args.yunet_onnx, "", (320, 320), 0.7, 0.3, 32)
            spdx_list.append(args.yunet_spdx)

    depth_sess = None
    if args.depth_onnx:
        validate_teacher_license(args.depth_onnx, args.depth_spdx)
        if not Path(args.depth_onnx).is_file():
            sys.stderr.write(f"[teachers] missing depth model {args.depth_onnx}; skipping\n")
        else:
            import onnxruntime as ort  # type: ignore[import-not-found]

            depth_sess = ort.InferenceSession(args.depth_onnx)
            spdx_list.append(args.depth_spdx)

    if not spdx_list:
        print("[teachers] no teacher checkpoints active; nothing to do (optional stage)")
        return 0

    canon_dir = args.work_dir / "canonical"
    out_dir = args.work_dir / "teachers"
    bundles = sorted(canon_dir.glob("*.afdc"))
    if args.max_bundles > 0:
        bundles = bundles[: args.max_bundles]

    done = 0
    skipped = 0
    for bp in bundles:
        dst = out_dir / f"{bp.stem}.afdt"
        if dst.is_file():
            continue
        try:
            recs = iter_canonical_bundle(bp)
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"[teachers] skip corrupt bundle {bp.name}: {exc}\n")
            skipped += 1
            continue
        entries = []
        for hdr, srgb in recs:
            h, w, _ = srgb.shape
            depth_arr = None
            face_arr = None
            eye_arr = None
            if detector is not None and cv2_mod is not None and not hdr.get("has_face_mask"):
                detector.setInputSize((w, h))
                bgr = srgb[:, :, ::-1]
                _, faces = detector.detect(bgr)
                face_arr = np.zeros((MASK_H, MASK_W), dtype=np.uint8)
                eye_arr = np.zeros((MASK_H, MASK_W), dtype=np.uint8)
                if faces is not None:
                    for f in faces:
                        x, y, bw, bh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                        _fill_rect(face_arr, x / w, y / h, (x + bw) / w, (y + bh) / h)
                        for ex, ey in ((float(f[4]), float(f[5])), (float(f[6]), float(f[7]))):
                            _fill_rect(
                                eye_arr,
                                ex / w - 0.01,
                                ey / h - 0.01,
                                ex / w + 0.01,
                                ey / h + 0.01,
                            )
            if depth_sess is not None and not hdr.get("has_depth_f16"):
                inp = depth_sess.get_inputs()[0]
                ds = args.depth_size
                ys = np.linspace(0, h - 1, ds).astype(np.int64)
                xs = np.linspace(0, w - 1, ds).astype(np.int64)
                x = srgb[ys][:, xs].astype(np.float32) / 255.0
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                x = ((x - mean) / std).transpose(2, 0, 1)[None]
                pred = np.asarray(depth_sess.run(None, {inp.name: x})[0], dtype=np.float32)
                pred = np.squeeze(pred)
                if pred.ndim == 2 and np.isfinite(pred).mean() > 0.5:
                    depth_arr = np.clip(pred, 0.05, 150.0).astype(np.float16)
            if depth_arr is not None or face_arr is not None or eye_arr is not None:
                entries.append((str(hdr["sample_id"]), depth_arr, None, face_arr, eye_arr))
        write_teacher_overlay(dst, sorted(set(spdx_list)), entries)
        done += 1
    print(f"[teachers] wrote {done} overlay(s), skipped {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
