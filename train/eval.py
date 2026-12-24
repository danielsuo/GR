#!/usr/bin/env python3
"""Split-gated calibration, frozen holdout evaluation, classical baselines, and
visual contact-sheet generator for PersonHead-Nano on `gr_bench`.

Two strictly separated subcommands prevent holdout leakage:
  - `calibrate`: reads ONLY `split in ('train', 'val')` (40 human + 75 RGB-D
    non-human scenes). Hard-asserts zero `holdout` scenes are opened. Writes
    `thresholds.json` bound to `weights_sha256` and `manifest_sha256`.
  - `evaluate`: loads frozen `thresholds.json`, asserts `weights_sha256` and
    `manifest_sha256` match the compiled `gr-core3-vision` binary and benchmark
    manifest, and evaluates ONCE on `locked_holdout` (40 human + 75 RGB-D
    scenes) plus `train`/`val`/`train+val` reference splits, across all 7
    street regimes, side-by-side against OpenCV Haar frontalface (Apache-2.0)
    and a center-weighted Sobel/Tenengrad contrast-peak ROI baseline.

All PersonHead-Nano predictions come directly from the compiled Rust INT8
`gr-core3-vision` binary (optionally executed via `--qemu` on ARMv7).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REGIMES = (
    "bright",
    "dim_night",
    "backlit",
    "profile_angled",
    "partially_occluded",
    "small_street_distance",
    "multi_person",
)
FPPI_LEVELS = (0.1, 0.25, 0.5, 1.0)
Q16_SCALE = 65535.0
INPUT_W = 128
INPUT_H = 96


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prob_to_q16(p: float) -> int:
    """Matches `DecodeConfig::prob_to_q16` (f32) in `af/vision/src/decode.rs`."""
    pf = np.float32(p)
    if pf <= np.float32(0.0):
        return 0
    if pf >= np.float32(1.0):
        return 65535
    return min(65535, max(0, int(pf * np.float32(65535.0) + np.float32(0.5))))


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = aa + ab - inter
    return inter / union if union > 0.0 else 0.0


def pt_in_box(x: float, y: float, b: tuple[float, float, float, float]) -> bool:
    return b[0] <= x <= b[2] and b[1] <= y <= b[3]


def extract_gt(scene: dict[str, Any]) -> dict[str, list[tuple[float, float, float, float]]]:
    """Extract normalized `[x0, y0, x1, y1]` GT boxes without mutating manifest data.

    `head_or_face` keeps every `head` box plus any `face` box with `IoU < 0.3`
    against all `head` boxes (so face-only Open Images subjects count once and
    subjects annotated with both `head` and `face` are not double-counted).
    """
    persons, heads, faces, eyes = [], [], [], []
    for b in scene.get("boxes", []):
        cat = b["category"]
        xyxy = tuple(float(v) for v in b["bbox_xyxy_norm"])
        assert len(xyxy) == 4
        if cat == "person":
            persons.append(xyxy)
        elif cat == "head":
            heads.append(xyxy)
        elif cat == "face":
            faces.append(xyxy)
        elif cat == "eye":
            eyes.append(xyxy)
    head_or_face = list(heads)
    for f in faces:
        if all(box_iou(f, h) < 0.3 for h in heads):
            head_or_face.append(f)
    return {
        "person": persons,
        "head_strict": heads,
        "face_strict": faces,
        "head_or_face": head_or_face,
        "head_and_face_raw": heads + faces,
        "eye": eyes,
    }


def af_priority_q16(d: dict[str, Any]) -> int:
    """Bit-exact mirror of `af_priority` in `af/vision/src/decode.rs`."""
    cx = (d["x0_q16"] + d["x1_q16"]) // 2
    cy = (d["y0_q16"] + d["y1_q16"]) // 2
    dist = min(65536, abs(cx - 32768) + abs(cy - 32768))
    center_bonus = 256 - (dist >> 8)
    w = d["x1_q16"] - d["x0_q16"]
    h = d["y1_q16"] - d["y0_q16"]
    side = math.isqrt(w * h)
    size_bonus = min(128, side >> 8)
    return (d["score_q16"] * (768 + center_bonus + size_bonus)) >> 10


def select_af_target_q16(dets: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Bit-exact mirror of `select_af_target` in `af/vision/src/decode.rs`."""
    for cls, anchor in (("head", "head_eye_plane"), ("person", "person_upper_torso")):
        best_d = None
        best_pr = -1
        for d in dets:
            if d["class"] != cls:
                continue
            pr = af_priority_q16(d)
            if best_d is None or (pr, d["score_q16"]) > (best_pr, best_d["score_q16"]):
                best_d = d
                best_pr = pr
        if best_d is not None:
            x = (best_d["x0_q16"] + best_d["x1_q16"]) // 2
            h = best_d["y1_q16"] - best_d["y0_q16"]
            if cls == "head":
                y = min(65535, best_d["y0_q16"] + (h * 45 + 50) // 100)
            else:
                y = min(65535, best_d["y0_q16"] + (h + 2) // 4)
            return {
                "anchor": anchor,
                "x_q16": x,
                "y_q16": y,
                "score_q16": best_d["score_q16"],
                "priority_u32": best_pr,
                "box_x0_q16": best_d["x0_q16"],
                "box_y0_q16": best_d["y0_q16"],
                "box_x1_q16": best_d["x1_q16"],
                "box_y1_q16": best_d["y1_q16"],
            }
    return None


def det_to_norm(d: dict[str, Any]) -> tuple[float, tuple[float, float, float, float]]:
    return (
        d["score_q16"] / Q16_SCALE,
        (
            d["x0_q16"] / Q16_SCALE,
            d["y0_q16"] / Q16_SCALE,
            d["x1_q16"] / Q16_SCALE,
            d["y1_q16"] / Q16_SCALE,
        ),
    )


def run_rust_infer(
    runner_bin: Path,
    weights_path: Path,
    bench_dir: Path,
    scenes: list[dict[str, Any]],
    person_thr: float,
    head_thr: float,
    nms_thr: float,
    qemu: str | None = None,
) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_path = Path(tf.name)
    try:
        cmd: list[str] = []
        if qemu:
            cmd.extend([qemu, "-cpu", "cortex-a7"])
        cmd.extend(
            [
                str(runner_bin),
                "--weights",
                str(weights_path),
                "infer",
                "--person-thr",
                f"{person_thr:.6f}",
                "--head-thr",
                f"{head_thr:.6f}",
                "--nms-thr",
                f"{nms_thr:.6f}",
                "--json-out",
                str(out_path),
            ]
        )
        cmd.extend(str(bench_dir / s["image_path"]) for s in scenes)
        subprocess.run(cmd, check=True)
        rep = json.loads(out_path.read_text("utf-8"))
    finally:
        out_path.unlink(missing_ok=True)
    assert len(rep["items"]) == len(scenes)
    return rep


def compute_pr_metrics(
    preds_by_img: list[list[tuple[float, tuple[float, float, float, float]]]],
    gts_by_img: list[list[tuple[float, float, float, float]]],
    iou_thr: float = 0.5,
) -> dict[str, Any]:
    """All-point continuous-interpolation AP@IoU and recall@FPPI."""
    n_img = len(gts_by_img)
    n_gt = sum(len(g) for g in gts_by_img)
    flat: list[tuple[float, int, tuple[float, float, float, float]]] = []
    for i, plist in enumerate(preds_by_img):
        for sc, bx in plist:
            flat.append((sc, i, bx))
    flat.sort(key=lambda t: (-t[0], t[1]))

    matched = [[False] * len(g) for g in gts_by_img]
    tp_list = []
    fp_list = []
    for _sc, i, bx in flat:
        best_j = -1
        best_iou = 0.0
        for j, gb in enumerate(gts_by_img[i]):
            v = box_iou(bx, gb)
            if v > best_iou:
                best_iou = v
                best_j = j
        if best_iou >= iou_thr and best_j >= 0 and not matched[i][best_j]:
            matched[i][best_j] = True
            tp_list.append(1.0)
            fp_list.append(0.0)
        else:
            tp_list.append(0.0)
            fp_list.append(1.0)

    if n_gt == 0:
        return {
            "n_images": n_img,
            "n_gt": 0,
            "ap50": None,
            "recall_at_fppi": {str(k): None for k in FPPI_LEVELS},
        }
    if not flat:
        return {
            "n_images": n_img,
            "n_gt": n_gt,
            "ap50": 0.0,
            "recall_at_fppi": {str(k): 0.0 for k in FPPI_LEVELS},
        }

    tp = np.cumsum(np.array(tp_list, dtype=np.float64))
    fp = np.cumsum(np.array(fp_list, dtype=np.float64))
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-12)
    fppi = fp / max(1, n_img)

    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for k in range(len(mpre) - 2, -1, -1):
        mpre[k] = max(mpre[k], mpre[k + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    r_fppi = {}
    for lvl in FPPI_LEVELS:
        ok = np.where(fppi <= lvl + 1e-12)[0]
        r_fppi[str(lvl)] = round(float(rec[ok[-1]]) if len(ok) else 0.0, 4)

    return {
        "n_images": n_img,
        "n_gt": n_gt,
        "ap50": round(ap, 4),
        "recall_at_fppi": r_fppi,
    }


def compute_op_metrics(
    preds_by_img: list[list[tuple[float, tuple[float, float, float, float]]]],
    gts_by_img: list[list[tuple[float, float, float, float]]],
    iou_thr: float = 0.5,
) -> dict[str, Any]:
    n_img = len(gts_by_img)
    n_gt = sum(len(g) for g in gts_by_img)
    tp = 0
    fp = 0
    for plist, glist in zip(preds_by_img, gts_by_img):
        used = [False] * len(glist)
        for _sc, bx in sorted(plist, key=lambda t: -t[0]):
            bj, bv = -1, 0.0
            for j, gb in enumerate(glist):
                v = box_iou(bx, gb)
                if v > bv:
                    bv = v
                    bj = j
            if bv >= iou_thr and bj >= 0 and not used[bj]:
                used[bj] = True
                tp += 1
            else:
                fp += 1
    fn = n_gt - tp
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / n_gt if n_gt else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "n_gt": n_gt,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fppi": round(fp / max(1, n_img), 4),
    }


def compute_af_metrics(
    scenes: list[dict[str, Any]],
    targets: list[tuple[float, float, str] | None],
) -> dict[str, Any]:
    """Evaluate AF target `(x_norm, y_norm, anchor)` or `None` (fallback)."""
    n = len(scenes)
    trig = 0
    h_anc = 0
    p_anc = 0
    hit_hf = 0
    hit_hs = 0
    hit_ps = 0
    hit_any = 0
    hit_prim = 0
    bg_grab = 0
    for s, tgt in zip(scenes, targets):
        if tgt is None:
            continue
        x, y, anc = tgt
        trig += 1
        if anc == "head_eye_plane":
            h_anc += 1
        elif anc == "person_upper_torso":
            p_anc += 1
        gt = extract_gt(s)
        in_hs = any(pt_in_box(x, y, b) for b in gt["head_strict"])
        in_hf = any(pt_in_box(x, y, b) for b in gt["head_and_face_raw"])
        in_ps = any(pt_in_box(x, y, b) for b in gt["person"])
        in_any = in_hf or in_ps
        prim = s.get("primary_target_bbox_xyxy_norm")
        in_prim = bool(prim and pt_in_box(x, y, tuple(float(v) for v in prim)))
        hit_hs += int(in_hs)
        hit_hf += int(in_hf)
        hit_ps += int(in_ps)
        hit_any += int(in_any)
        hit_prim += int(in_prim)
        bg_grab += int(not in_any)

    dn = max(1, n)
    dt = max(1, trig)
    return {
        "n_scenes": n,
        "triggered": trig,
        "trigger_rate": round(trig / dn, 4),
        "fallback_rate": round((n - trig) / dn, 4),
        "head_anchor_rate": round(h_anc / dn, 4),
        "person_anchor_rate": round(p_anc / dn, 4),
        "hit_head_or_face_count": hit_hf,
        "hit_head_or_face": round(hit_hf / dn, 4),
        "hit_head_strict": round(hit_hs / dn, 4),
        "hit_person_strict": round(hit_ps / dn, 4),
        "hit_any_subject_count": hit_any,
        "hit_any_subject": round(hit_any / dn, 4),
        "hit_primary_target": round(hit_prim / dn, 4),
        "background_grab_count": bg_grab,
        "background_grab_rate": round(bg_grab / dn, 4),
        "hit_head_or_face_when_triggered": round(hit_hf / dt, 4) if trig else None,
        "hit_any_subject_when_triggered": round(hit_any / dt, 4) if trig else None,
    }


def center_contrast_roi(gray: np.ndarray, grid_x: int = 9, grid_y: int = 7, sigma: float = 0.35) -> tuple[float, float]:
    """Classical center-weighted Tenengrad (Sobel energy) peak AF cell center."""
    h, w = gray.shape
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    energy = gx * gx + gy * gy
    best_score = -1.0
    best_pt = (0.5, 0.5)
    for ry in range(grid_y):
        y0, y1 = (ry * h) // grid_y, ((ry + 1) * h) // grid_y
        cy = (ry + 0.5) / grid_y
        for rx in range(grid_x):
            x0, x1 = (rx * w) // grid_x, ((rx + 1) * w) // grid_x
            cx = (rx + 0.5) / grid_x
            d2 = (cx - 0.5) ** 2 + (cy - 0.5) ** 2
            wt = math.exp(-d2 / (2.0 * sigma * sigma))
            sc = float(energy[y0:y1, x0:x1].mean()) * wt
            if sc > best_score:
                best_score = sc
                best_pt = (cx, cy)
    return best_pt


def run_haar_on_gray(
    cascade: cv2.CascadeClassifier,
    gray: np.ndarray,
    min_neighbors: int,
    scale_factor: float = 1.1,
    resize_128x96: bool = False,
) -> list[tuple[float, tuple[float, float, float, float]]]:
    """Run OpenCV Haar frontalface returning `(level_weight, xyxy_norm)`."""
    sh, sw = gray.shape
    if resize_128x96:
        sc = min(INPUT_W / sw, INPUT_H / sh)
        nw, nh = max(1, int(round(sw * sc))), max(1, int(round(sh * sc)))
        px, py = (INPUT_W - nw) // 2, (INPUT_H - nh) // 2
        canvas = np.full((INPUT_H, INPUT_W), 128, dtype=np.uint8)
        canvas[py : py + nh, px : px + nw] = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
        inp = cv2.equalizeHist(canvas)
        min_sz = (12, 12)
    else:
        inp = cv2.equalizeHist(gray)
        nw, nh, px, py = sw, sh, 0, 0
        min_sz = (20, 20)

    rects, _levels, weights = cascade.detectMultiScale3(
        inp,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_sz,
        outputRejectLevels=True,
    )
    out: list[tuple[float, tuple[float, float, float, float]]] = []
    if len(rects) == 0:
        return out
    for (x, y, rw, rh), wt in zip(rects, np.asarray(weights).reshape(-1)):
        x0 = min(1.0, max(0.0, (float(x) - px) / nw))
        y0 = min(1.0, max(0.0, (float(y) - py) / nh))
        x1 = min(1.0, max(0.0, (float(x + rw) - px) / nw))
        y1 = min(1.0, max(0.0, (float(y + rh) - py) / nh))
        if x1 > x0 and y1 > y0:
            out.append((float(wt), (x0, y0, x1, y1)))
    out.sort(key=lambda t: -t[0])
    return out


def haar_af_target(
    dets: list[tuple[float, tuple[float, float, float, float]]],
) -> tuple[float, float, str] | None:
    if not dets:
        return None
    # Same center+size+confidence style tie-break, anchored at (cx, y0 + 0.45*h).
    best = None
    best_key = -1e18
    for sc, (x0, y0, x1, y1) in dets:
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        dist = min(1.0, abs(cx - 0.5) + abs(cy - 0.5))
        side = min(0.5, math.sqrt(max(0.0, (x1 - x0) * (y1 - y0))))
        wt = 0.75 + 0.25 * (1.0 - dist) + 0.25 * side
        key = max(sc, 0.01) * wt
        if key > best_key:
            best_key = key
            best = (cx, min(1.0, y0 + 0.45 * (y1 - y0)), "head_eye_plane")
    return best


def load_gray(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def load_cascade() -> cv2.CascadeClassifier:
    xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cc = cv2.CascadeClassifier(str(xml))
    if cc.empty():
        raise SystemExit(f"failed to load OpenCV Haar cascade: {xml}")
    return cc


def summarize_rgbd_fp(
    scenes: list[dict[str, Any]],
    triggered_info: list[dict[str, Any] | None],
) -> dict[str, Any]:
    by_ds: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    hits = []
    for s, info in zip(scenes, triggered_info):
        by_ds[s["dataset"]][1] += 1
        if info is not None:
            by_ds[s["dataset"]][0] += 1
            hits.append({"id": s["id"], "dataset": s["dataset"], "split": s["split"], **info})
    n = len(scenes)
    return {
        "n_scenes": n,
        "false_triggers": len(hits),
        "false_trigger_rate": round(len(hits) / max(1, n), 4),
        "by_dataset": {
            k: {"false_triggers": v[0], "n": v[1], "rate": round(v[0] / max(1, v[1]), 4)}
            for k, v in sorted(by_ds.items())
        },
        "triggered_scenes": hits,
    }


def find_overlapping_gt_notes(scenes: list[dict[str, Any]], thr: float = 0.80) -> list[dict[str, Any]]:
    notes = []
    for s in scenes:
        by_cat: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
        for b in s.get("boxes", []):
            by_cat[b["category"]].append(tuple(float(v) for v in b["bbox_xyxy_norm"]))
        for cat, bs in sorted(by_cat.items()):
            for i in range(len(bs)):
                for j in range(i + 1, len(bs)):
                    v = box_iou(bs[i], bs[j])
                    if v >= thr:
                        notes.append({"id": s["id"], "split": s["split"], "category": cat, "iou": round(v, 4)})
    return notes


def cmd_calibrate(args: argparse.Namespace) -> None:
    cv2.setNumThreads(min(4, args.threads))
    manifest_path = args.bench_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    manifest_sha = sha256_file(manifest_path)

    h_tv = [s for s in manifest["human_scenes"] if s["split"] in ("train", "val")]
    r_tv = [s for s in manifest["rgbd_scenes"] if s["split"] in ("train", "val")]
    assert len(h_tv) == 40 and all(s["split"] != "holdout" for s in h_tv)
    assert len(r_tv) == 75 and all(s["split"] != "holdout" for s in r_tv)

    gts = [extract_gt(s) for s in h_tv]
    gt_p = [g["person"] for g in gts]
    gt_hf = [g["head_or_face"] for g in gts]

    nms_grid = [0.35, 0.40, 0.45, 0.50, 0.55]
    thr_grid = [round(0.25 + 0.025 * i, 3) for i in range(25)]  # 0.25 .. 0.85

    # Run low-threshold RGB-D once (NMS doesn't change max score per class).
    r_rep = run_rust_infer(args.runner, args.weights, args.bench_dir, r_tv, 0.05, 0.05, 0.45, args.qemu)
    weights_sha = r_rep["weights_sha256"]
    r_max_p = [
        max((d["score_q16"] for d in it["detections"] if d["class"] == "person"), default=0)
        for it in r_rep["items"]
    ]
    r_max_h = [
        max((d["score_q16"] for d in it["detections"] if d["class"] == "head"), default=0)
        for it in r_rep["items"]
    ]

    def search(max_fpr: float) -> tuple[dict[str, Any] | None, dict[float, dict[str, Any]]]:
        best: dict[str, Any] | None = None
        best_obj = -1e9
        nms_cache: dict[float, dict[str, Any]] = {}
        for nms in nms_grid:
            rep = run_rust_infer(args.runner, args.weights, args.bench_dir, h_tv, 0.02, 0.02, nms, args.qemu)
            assert rep["weights_sha256"] == weights_sha
            nms_cache[nms] = rep
            items = rep["items"]
            # Precompute per-threshold F1 for person and head.
            p_f1 = {}
            h_f1 = {}
            for t in thr_grid:
                tq = prob_to_q16(t)
                pp = [[det_to_norm(d) for d in it["detections"] if d["class"] == "person" and d["score_q16"] >= tq] for it in items]
                hp = [[det_to_norm(d) for d in it["detections"] if d["class"] == "head" and d["score_q16"] >= tq] for it in items]
                p_f1[t] = compute_op_metrics(pp, gt_p)
                h_f1[t] = compute_op_metrics(hp, gt_hf)

            for pt in thr_grid:
                ptq = prob_to_q16(pt)
                for ht in thr_grid:
                    htq = prob_to_q16(ht)
                    rfp = sum(1 for mp, mh in zip(r_max_p, r_max_h) if mp >= ptq or mh >= htq)
                    rfpr = rfp / len(r_tv)
                    if rfpr > max_fpr + 1e-12:
                        continue
                    tgts = []
                    for it in items:
                        fd = [
                            d
                            for d in it["detections"]
                            if (d["class"] == "person" and d["score_q16"] >= ptq)
                            or (d["class"] == "head" and d["score_q16"] >= htq)
                        ]
                        af = select_af_target_q16(fd)
                        tgts.append(
                            None if af is None else (af["x_q16"] / Q16_SCALE, af["y_q16"] / Q16_SCALE, af["anchor"])
                        )
                    afm = compute_af_metrics(h_tv, tgts)
                    obj = (
                        0.45 * afm["hit_head_or_face"]
                        + 0.25 * afm["hit_any_subject"]
                        + 0.15 * p_f1[pt]["f1"]
                        + 0.15 * h_f1[ht]["f1"]
                        - 0.50 * rfpr
                    )
                    if obj > best_obj:
                        best_obj = obj
                        best = {
                            "person_thr": pt,
                            "head_thr": ht,
                            "nms_thr": nms,
                            "person_thr_q16": ptq,
                            "head_thr_q16": htq,
                            "nms_thr_q16": prob_to_q16(nms),
                            "objective": round(obj, 5),
                            "rgbd_tv_false_triggers": rfp,
                            "rgbd_tv_n": len(r_tv),
                            "rgbd_tv_fpr": round(rfpr, 4),
                            "af_tv": afm,
                            "person_op_tv": p_f1[pt],
                            "head_or_face_op_tv": h_f1[ht],
                        }
        return best, nms_cache

    best, nms_cache = search(args.max_calib_rgbd_fpr)
    used_cap = args.max_calib_rgbd_fpr
    if best is None:
        best, nms_cache = search(0.10)
        used_cap = 0.10
    if best is None:
        raise SystemExit("CALIBRATE FAIL: no threshold pair in [0.25, 0.85] met RGB-D FPR <= 0.10")

    # Verify Python select_af_target_q16 matches live Rust binary at chosen thresholds.
    h_exact = run_rust_infer(
        args.runner, args.weights, args.bench_dir, h_tv, best["person_thr"], best["head_thr"], best["nms_thr"], args.qemu
    )
    r_exact = run_rust_infer(
        args.runner, args.weights, args.bench_dir, r_tv, best["person_thr"], best["head_thr"], best["nms_thr"], args.qemu
    )
    assert h_exact["person_score_thr_q16"] == best["person_thr_q16"], (
        h_exact["person_score_thr_q16"], best["person_thr_q16"]
    )
    assert h_exact["head_score_thr_q16"] == best["head_thr_q16"], (
        h_exact["head_score_thr_q16"], best["head_thr_q16"]
    )
    assert h_exact["nms_iou_thr_q16"] == best["nms_thr_q16"], (
        h_exact["nms_iou_thr_q16"], best["nms_thr_q16"]
    )
    assert weights_sha == sha256_file(args.weights)
    for it in h_exact["items"]:
        assert select_af_target_q16(it["detections"]) == it["af_target"], f"AF mismatch on {it['name']}"
    exact_rfp = sum(1 for it in r_exact["items"] if it["af_target"] is not None)
    assert exact_rfp == best["rgbd_tv_false_triggers"], (exact_rfp, best["rgbd_tv_false_triggers"])

    low_items = nms_cache[best["nms_thr"]]["items"]
    ap_p = compute_pr_metrics(
        [[det_to_norm(d) for d in it["detections"] if d["class"] == "person"] for it in low_items], gt_p
    )
    ap_hf = compute_pr_metrics(
        [[det_to_norm(d) for d in it["detections"] if d["class"] == "head"] for it in low_items], gt_hf
    )

    # Calibrate OpenCV Haar frontalface (fullres) weight threshold on train+val under same FPR cap.
    cascade = load_cascade()
    h_grays = [load_gray(args.bench_dir / s["image_path"]) for s in h_tv]
    r_grays = [load_gray(args.bench_dir / s["image_path"]) for s in r_tv]
    haar_h_raw = [run_haar_on_gray(cascade, g, min_neighbors=3) for g in h_grays]
    haar_r_raw = [run_haar_on_gray(cascade, g, min_neighbors=3) for g in r_grays]
    haar_best = None
    haar_best_obj = -1e9
    for wt in [round(0.0 + 0.5 * i, 2) for i in range(25)]:  # 0.0 .. 12.0
        rfp = sum(1 for ds in haar_r_raw if any(sc >= wt for sc, _ in ds))
        rfpr = rfp / len(r_tv)
        if rfpr > max(used_cap, 0.10) + 1e-12:
            continue
        tgts = [haar_af_target([(sc, b) for sc, b in ds if sc >= wt]) for ds in haar_h_raw]
        afm = compute_af_metrics(h_tv, tgts)
        obj = 0.7 * afm["hit_head_or_face"] + 0.3 * afm["hit_any_subject"] - 0.5 * rfpr
        if obj > haar_best_obj:
            haar_best_obj = obj
            haar_best = {
                "min_neighbors": 3,
                "min_level_weight": wt,
                "rgbd_tv_false_triggers": rfp,
                "rgbd_tv_fpr": round(rfpr, 4),
                "af_tv_hit_head_or_face": afm["hit_head_or_face"],
                "af_tv_hit_any_subject": afm["hit_any_subject"],
            }
    if haar_best is None:
        haar_best = {"min_neighbors": 5, "min_level_weight": 0.0, "note": "fallback_default"}

    out = {
        "weights_sha256": weights_sha,
        "manifest_sha256": manifest_sha,
        "split_lock_sha256": (manifest.get("split_policy") or {}).get("split_lock_sha256"),
        "calibrated_on_splits": ["train", "val"],
        "holdout_scenes_touched": 0,
        "max_calib_rgbd_fpr_used": used_cap,
        "objective_formula": "0.45*af_hit_head_or_face + 0.25*af_hit_any_subject + 0.15*f1_person + 0.15*f1_head_or_face - 0.50*rgbd_tv_fpr",
        "person_thr": best["person_thr"],
        "head_thr": best["head_thr"],
        "nms_thr": best["nms_thr"],
        "person_thr_q16": best["person_thr_q16"],
        "head_thr_q16": best["head_thr_q16"],
        "nms_thr_q16": best["nms_thr_q16"],
        "calib_summary": {
            **best,
            "person_pr_tv": ap_p,
            "head_or_face_pr_tv": ap_hf,
        },
        "haar_fullres_calibrated": haar_best,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"CALIBRATED (train+val only, 0 holdout): p={best['person_thr']} h={best['head_thr']} "
        f"nms={best['nms_thr']} | AP50 p={ap_p['ap50']} hf={ap_hf['ap50']} | "
        f"AF hf={best['af_tv']['hit_head_or_face']} any={best['af_tv']['hit_any_subject']} | "
        f"RGBD_tv FP={best['rgbd_tv_false_triggers']}/{len(r_tv)} ({best['rgbd_tv_fpr']:.3f}) | "
        f"Haar calib={haar_best}"
    )


def _eval_subset(
    scenes: list[dict[str, Any]],
    idxs: list[int],
    ph_low: list[dict[str, Any]],
    ph_op: list[dict[str, Any]],
    haar_full_low: list[list[tuple[float, tuple[float, float, float, float]]]],
    haar_full_def: list[list[tuple[float, tuple[float, float, float, float]]]],
    haar_full_cal: list[list[tuple[float, tuple[float, float, float, float]]]],
    haar_128_low: list[list[tuple[float, tuple[float, float, float, float]]]],
    haar_128_def: list[list[tuple[float, tuple[float, float, float, float]]]],
    contrast_pts: list[tuple[float, float]],
) -> dict[str, Any]:
    sub = [scenes[i] for i in idxs]
    gts = [extract_gt(s) for s in sub]
    gt_p = [g["person"] for g in gts]
    gt_hf = [g["head_or_face"] for g in gts]
    gt_hs = [g["head_strict"] for g in gts]
    gt_fs = [g["face_strict"] for g in gts]

    ph_lp = [[det_to_norm(d) for d in ph_low[i]["detections"] if d["class"] == "person"] for i in idxs]
    ph_lh = [[det_to_norm(d) for d in ph_low[i]["detections"] if d["class"] == "head"] for i in idxs]
    ph_op_p = [[det_to_norm(d) for d in ph_op[i]["detections"] if d["class"] == "person"] for i in idxs]
    ph_op_h = [[det_to_norm(d) for d in ph_op[i]["detections"] if d["class"] == "head"] for i in idxs]

    ph_af = []
    ph_af_fb = []
    for i in idxs:
        af = ph_op[i]["af_target"]
        cp = contrast_pts[i]
        if af is None:
            ph_af.append(None)
            ph_af_fb.append((cp[0], cp[1], "contrast_fallback"))
        else:
            t = (af["x_q16"] / Q16_SCALE, af["y_q16"] / Q16_SCALE, af["anchor"])
            ph_af.append(t)
            ph_af_fb.append(t)

    hf_l = [haar_full_low[i] for i in idxs]
    hf_d = [haar_full_def[i] for i in idxs]
    hf_c = [haar_full_cal[i] for i in idxs]
    h1_l = [haar_128_low[i] for i in idxs]
    h1_d = [haar_128_def[i] for i in idxs]

    hf_d_af = [haar_af_target(ds) for ds in hf_d]
    hf_d_fb = [
        t if t is not None else (contrast_pts[i][0], contrast_pts[i][1], "contrast_fallback")
        for i, t in zip(idxs, hf_d_af)
    ]
    hf_c_af = [haar_af_target(ds) for ds in hf_c]
    hf_c_fb = [
        t if t is not None else (contrast_pts[i][0], contrast_pts[i][1], "contrast_fallback")
        for i, t in zip(idxs, hf_c_af)
    ]
    h1_d_af = [haar_af_target(ds) for ds in h1_d]
    ctr_af = [(contrast_pts[i][0], contrast_pts[i][1], "contrast_roi") for i in idxs]
    mid_af = [(0.5, 0.5, "center_point") for _ in idxs]

    return {
        "n_scenes": len(sub),
        "person_head_nano": {
            "person_pr": compute_pr_metrics(ph_lp, gt_p),
            "person_op": compute_op_metrics(ph_op_p, gt_p),
            "head_or_face_pr": compute_pr_metrics(ph_lh, gt_hf),
            "head_or_face_op": compute_op_metrics(ph_op_h, gt_hf),
            "head_strict_pr": compute_pr_metrics(ph_lh, gt_hs),
            "face_strict_pr": compute_pr_metrics(ph_lh, gt_fs),
            "af_detector_only": compute_af_metrics(sub, ph_af),
            "af_plus_contrast_fallback": compute_af_metrics(sub, ph_af_fb),
        },
        "haar_frontalface_fullres": {
            "head_or_face_pr": compute_pr_metrics(hf_l, gt_hf),
            "face_strict_pr": compute_pr_metrics(hf_l, gt_fs),
            "default_mn5_head_or_face_op": compute_op_metrics(hf_d, gt_hf),
            "default_mn5_af_only": compute_af_metrics(sub, hf_d_af),
            "default_mn5_af_plus_contrast": compute_af_metrics(sub, hf_d_fb),
            "calibrated_head_or_face_op": compute_op_metrics(hf_c, gt_hf),
            "calibrated_af_only": compute_af_metrics(sub, hf_c_af),
            "calibrated_af_plus_contrast": compute_af_metrics(sub, hf_c_fb),
        },
        "haar_frontalface_128x96": {
            "head_or_face_pr": compute_pr_metrics(h1_l, gt_hf),
            "default_mn5_head_or_face_op": compute_op_metrics(h1_d, gt_hf),
            "default_mn5_af_only": compute_af_metrics(sub, h1_d_af),
        },
        "center_contrast_roi": {"af": compute_af_metrics(sub, ctr_af)},
        "center_point": {"af": compute_af_metrics(sub, mid_af)},
    }


def _draw_panel(
    img_path: Path,
    tw: int,
    th: int,
    header_h: int,
    title: str,
    subtitle: str,
    status_color: tuple[int, int, int],
    gt: dict[str, list[tuple[float, float, float, float]]] | None,
    ph_item: dict[str, Any],
    haar_dets: list[tuple[float, tuple[float, float, float, float]]],
    contrast_pt: tuple[float, float] | None,
    font: ImageFont.ImageFont,
    line_w: int = 2,
) -> Image.Image:
    panel = Image.new("RGB", (tw, th + header_h), (24, 26, 30))
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
    sw, sh = rgb.size
    sc = min(tw / sw, th / sh)
    nw, nh = max(1, int(round(sw * sc))), max(1, int(round(sh * sc)))
    px, py = (tw - nw) // 2, header_h + (th - nh) // 2
    panel.paste(rgb.resize((nw, nh), Image.Resampling.BILINEAR), (px, py))
    dr = ImageDraw.Draw(panel)

    def mbox(b: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
        return (
            px + int(round(b[0] * nw)),
            py + int(round(b[1] * nh)),
            px + int(round(b[2] * nw)),
            py + int(round(b[3] * nh)),
        )

    if gt is not None:
        for b in gt["person"]:
            dr.rectangle(mbox(b), outline=(60, 210, 95), width=max(1, line_w - 1))
        for b in gt["head_or_face"]:
            dr.rectangle(mbox(b), outline=(50, 220, 240), width=line_w)

    for _sc, b in haar_dets:
        x0, y0, x1, y1 = mbox(b)
        for sx in range(x0, x1, 8):
            dr.line([(sx, y0), (min(x1, sx + 4), y0)], fill=(245, 245, 245), width=1)
            dr.line([(sx, y1), (min(x1, sx + 4), y1)], fill=(245, 245, 245), width=1)
        for sy in range(y0, y1, 8):
            dr.line([(x0, sy), (x0, min(y1, sy + 4))], fill=(245, 245, 245), width=1)
            dr.line([(x1, sy), (x1, min(y1, sy + 4))], fill=(245, 245, 245), width=1)

    for d in ph_item["detections"]:
        sc_f, b = det_to_norm(d)
        col = (255, 145, 30) if d["class"] == "person" else (255, 65, 200)
        x0, y0, x1, y1 = mbox(b)
        dr.rectangle((x0, y0, x1, y1), outline=col, width=line_w)
        if tw >= 320:
            tag = f"{'P' if d['class']=='person' else 'H'}{sc_f:.2f}"
            dr.text((x0 + 2, max(header_h, y0 - 11)), tag, fill=col, font=font)

    if contrast_pt is not None:
        cx = px + int(round(contrast_pt[0] * nw))
        cy = py + int(round(contrast_pt[1] * nh))
        r = 5
        dr.line([(cx - r, cy - r), (cx + r, cy + r)], fill=(235, 60, 60), width=2)
        dr.line([(cx - r, cy + r), (cx + r, cy - r)], fill=(235, 60, 60), width=2)

    af = ph_item["af_target"]
    if af is not None:
        ax = px + int(round(af["x_q16"] / Q16_SCALE * nw))
        ay = py + int(round(af["y_q16"] / Q16_SCALE * nh))
        r = 8 if tw >= 320 else 6
        dr.ellipse((ax - r, ay - r, ax + r, ay + r), outline=(255, 235, 50), width=2)
        dr.line([(ax - r - 3, ay), (ax + r + 3, ay)], fill=(255, 235, 50), width=2)
        dr.line([(ax, ay - r - 3), (ax, ay + r + 3)], fill=(255, 235, 50), width=2)

    dr.rectangle((0, 0, tw - 1, header_h - 1), fill=(18, 20, 24))
    dr.rectangle((0, 0, 6, header_h - 1), fill=status_color)
    dr.text((10, 3), title[: tw // 6], fill=(240, 242, 245), font=font)
    dr.text((10, 16), subtitle[: tw // 6], fill=(175, 182, 192), font=font)
    dr.rectangle((0, 0, tw - 1, th + header_h - 1), outline=(55, 60, 68), width=1)
    return panel


def _classify_af_outcome(scene: dict[str, Any], ph_item: dict[str, Any]) -> tuple[str, tuple[int, int, int]]:
    af = ph_item["af_target"]
    if af is None:
        return "MISS/FB", (180, 180, 180)
    x, y = af["x_q16"] / Q16_SCALE, af["y_q16"] / Q16_SCALE
    gt = extract_gt(scene)
    if any(pt_in_box(x, y, b) for b in gt["head_and_face_raw"]):
        return "HEAD_HIT", (50, 220, 120)
    if any(pt_in_box(x, y, b) for b in gt["person"]):
        return "BODY_HIT", (245, 190, 40)
    return "BG_GRAB", (240, 65, 65)


def _save_grid(panels: list[Image.Image], cols: int, banner: str, out_path: Path, font: ImageFont.ImageFont) -> None:
    if not panels:
        return
    pw, ph = panels[0].size
    rows = (len(panels) + cols - 1) // cols
    bh = 40
    sheet = Image.new("RGB", (cols * pw, bh + rows * ph), (14, 16, 20))
    dr = ImageDraw.Draw(sheet)
    dr.text((12, 6), banner, fill=(245, 247, 250), font=font)
    legend = (
        "Legend: GT person=GREEN | GT head/face=CYAN | Pred person=ORANGE | Pred head=MAGENTA | "
        "AF target=YELLOW crosshair | Haar(mn5)=WHITE dashed | Contrast ROI=RED X"
    )
    dr.text((12, 22), legend, fill=(190, 198, 210), font=font)
    for i, p in enumerate(panels):
        sheet.paste(p, ((i % cols) * pw, bh + (i // cols) * ph))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG", optimize=True)


def render_contact_sheets(
    bench_dir: Path,
    scenes: list[dict[str, Any]],
    ph_op: list[dict[str, Any]],
    haar_def: list[list[tuple[float, tuple[float, float, float, float]]]],
    contrast_pts: list[tuple[float, float]],
    rgbd_scenes: list[dict[str, Any]],
    rgbd_op: list[dict[str, Any]],
    out_dir: Path,
    label: str,
) -> list[str]:
    font = ImageFont.load_default()
    written = []

    # 1. Full 8x5 contact sheet of all scenes in the split.
    all_panels = []
    outcomes = []
    for i, s in enumerate(scenes):
        st, col = _classify_af_outcome(s, ph_op[i])
        outcomes.append((i, st, col))
        af = ph_op[i]["af_target"]
        sc_s = f"{af['score_q16']/Q16_SCALE:.2f}" if af else "-"
        tags = ",".join(t[:6] for t in s["regime_tags"][:3])
        all_panels.append(
            _draw_panel(
                bench_dir / s["image_path"],
                260,
                195,
                30,
                f"[{st}] {s['id'][:18]} ({sc_s})",
                tags,
                col,
                extract_gt(s),
                ph_op[i],
                haar_def[i],
                contrast_pts[i],
                font,
                line_w=2,
            )
        )
    p_all = out_dir / f"{label}_all_{len(scenes)}.png"
    _save_grid(all_panels, 8, f"PersonHead-Nano INT8 (128x96) - ALL {len(scenes)} {label} scenes", p_all, font)
    written.append(str(p_all))

    # 2. Zoomed 4x4 successes (top 8 diverse HEAD_HIT/BODY_HIT) & failures (bottom 8 BG_GRAB/MISS/BODY_HIT).
    succ = [x for x in outcomes if x[1] == "HEAD_HIT"]
    body = [x for x in outcomes if x[1] == "BODY_HIT"]
    bg = [x for x in outcomes if x[1] == "BG_GRAB"]
    miss = [x for x in outcomes if x[1] == "MISS/FB"]
    # Pick diverse regimes for successes.
    picked_s = []
    used_i = set()
    for reg in REGIMES:
        for i, st, col in succ:
            if i not in used_i and reg in scenes[i]["regime_tags"]:
                picked_s.append((i, st, col))
                used_i.add(i)
                break
    for x in succ + body:
        if len(picked_s) >= 8:
            break
        if x[0] not in used_i:
            picked_s.append(x)
            used_i.add(x[0])
    picked_f = []
    for x in bg + miss + body:
        if len(picked_f) >= 8:
            break
        if x[0] not in used_i:
            picked_f.append(x)
            used_i.add(x[0])

    hi_panels = []
    for i, st, col in picked_s + picked_f:
        s = scenes[i]
        af = ph_op[i]["af_target"]
        anc = f"{af['anchor'][:4]}:{af['score_q16']/Q16_SCALE:.2f}" if af else "fallback"
        tags = ",".join(s["regime_tags"])
        hi_panels.append(
            _draw_panel(
                bench_dir / s["image_path"],
                400,
                300,
                32,
                f"[{st}] {s['id']} | {anc} | haar={len(haar_def[i])}",
                tags,
                col,
                extract_gt(s),
                ph_op[i],
                haar_def[i],
                contrast_pts[i],
                font,
                line_w=2,
            )
        )
    p_hi = out_dir / f"{label}_successes_and_failures.png"
    _save_grid(
        hi_panels,
        4,
        f"PersonHead-Nano INT8 (128x96) - {label} Successes (top {len(picked_s)}) & Failures/Hard Cases (bottom {len(picked_f)})",
        p_hi,
        font,
    )
    written.append(str(p_hi))

    # 3. Non-human RGB-D false-trigger inspection sheet (if any triggered).
    fp_panels = []
    for s, it in zip(rgbd_scenes, rgbd_op):
        if it["af_target"] is None:
            continue
        af = it["af_target"]
        fp_panels.append(
            _draw_panel(
                bench_dir / s["image_path"],
                360,
                270,
                32,
                f"[RGBD_FP] {s['id']}",
                f"{s['dataset']} ({s['split']}) {af['anchor']} {af['score_q16']/Q16_SCALE:.3f}",
                (240, 65, 65),
                None,
                it,
                [],
                None,
                font,
                line_w=2,
            )
        )
    if fp_panels:
        p_fp = out_dir / f"{label}_rgbd_false_triggers.png"
        _save_grid(
            fp_panels,
            min(4, len(fp_panels)),
            f"PersonHead-Nano INT8 - Non-human RGB-D False Triggers ({len(fp_panels)}/{len(rgbd_scenes)})",
            p_fp,
            font,
        )
        written.append(str(p_fp))
    return written


def cmd_evaluate(args: argparse.Namespace) -> None:
    cv2.setNumThreads(min(4, args.threads))
    manifest_path = args.bench_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    manifest_sha = sha256_file(manifest_path)
    thr = json.loads(args.thresholds.read_text("utf-8"))
    if thr["manifest_sha256"] != manifest_sha:
        raise SystemExit(f"manifest SHA mismatch: {thr['manifest_sha256']} != {manifest_sha}")
    if thr.get("holdout_scenes_touched", -1) != 0:
        raise SystemExit("thresholds.json must be calibrated with holdout_scenes_touched == 0")

    pt, ht, nms = float(thr["person_thr"]), float(thr["head_thr"]), float(thr["nms_thr"])
    h_all = manifest["human_scenes"]
    r_all = manifest["rgbd_scenes"]
    if args.train_val_only:
        h_all = [s for s in h_all if s["split"] in ("train", "val")]
        r_all = [s for s in r_all if s["split"] in ("train", "val")]
        assert all(s["split"] != "holdout" for s in h_all + r_all)

    ph_low_rep = run_rust_infer(args.runner, args.weights, args.bench_dir, h_all, 0.02, 0.02, nms, args.qemu)
    ph_op_rep = run_rust_infer(args.runner, args.weights, args.bench_dir, h_all, pt, ht, nms, args.qemu)
    r_op_rep = run_rust_infer(args.runner, args.weights, args.bench_dir, r_all, pt, ht, nms, args.qemu)
    for rep in (ph_low_rep, ph_op_rep, r_op_rep):
        if rep["weights_sha256"] != thr["weights_sha256"]:
            raise SystemExit(
                f"weights_sha256 mismatch: binary={rep['weights_sha256']} vs thresholds={thr['weights_sha256']}"
            )
    assert ph_op_rep["person_score_thr_q16"] == thr["person_thr_q16"]
    assert ph_op_rep["head_score_thr_q16"] == thr["head_thr_q16"]
    assert ph_op_rep["nms_iou_thr_q16"] == thr["nms_thr_q16"]

    cascade = load_cascade()
    hc = thr["haar_fullres_calibrated"]
    hc_mn = int(hc["min_neighbors"])
    hc_wt = float(hc["min_level_weight"])

    haar_full_low, haar_full_def, haar_full_cal = [], [], []
    haar_128_low, haar_128_def, contrast_pts = [], [], []
    for s in h_all:
        g = load_gray(args.bench_dir / s["image_path"])
        haar_full_low.append(run_haar_on_gray(cascade, g, min_neighbors=1))
        haar_full_def.append(run_haar_on_gray(cascade, g, min_neighbors=5))
        raw_c = run_haar_on_gray(cascade, g, min_neighbors=hc_mn)
        haar_full_cal.append([(sc, b) for sc, b in raw_c if sc >= hc_wt])
        haar_128_low.append(run_haar_on_gray(cascade, g, min_neighbors=1, resize_128x96=True))
        haar_128_def.append(run_haar_on_gray(cascade, g, min_neighbors=5, resize_128x96=True))
        contrast_pts.append(center_contrast_roi(g))

    def ev(idxs: list[int]) -> dict[str, Any]:
        return _eval_subset(
            h_all,
            idxs,
            ph_low_rep["items"],
            ph_op_rep["items"],
            haar_full_low,
            haar_full_def,
            haar_full_cal,
            haar_128_low,
            haar_128_def,
            contrast_pts,
        )

    splits_out: dict[str, Any] = {
        "train": ev([i for i, s in enumerate(h_all) if s["split"] == "train"]),
        "val": ev([i for i, s in enumerate(h_all) if s["split"] == "val"]),
        "train_val": ev([i for i, s in enumerate(h_all) if s["split"] in ("train", "val")]),
    }

    # RGB-D non-human false-trigger rates (PersonHead-Nano + Haar baselines).
    ph_r_info = []
    for it in r_op_rep["items"]:
        af = it["af_target"]
        if af is None:
            ph_r_info.append(None)
        else:
            ph_r_info.append(
                {
                    "anchor": af["anchor"],
                    "score": round(af["score_q16"] / Q16_SCALE, 4),
                    "n_dets": len(it["detections"]),
                }
            )
    haar_r_def_info = []
    haar_r_cal_info = []
    for s in r_all:
        g = load_gray(args.bench_dir / s["image_path"])
        hd = run_haar_on_gray(cascade, g, min_neighbors=5)
        haar_r_def_info.append({"score": round(hd[0][0], 3), "n_dets": len(hd)} if hd else None)
        hcr = [(sc, b) for sc, b in run_haar_on_gray(cascade, g, min_neighbors=hc_mn) if sc >= hc_wt]
        haar_r_cal_info.append({"score": round(hcr[0][0], 3), "n_dets": len(hcr)} if hcr else None)

    def r_sub(pred) -> dict[str, Any]:
        ix = [i for i, s in enumerate(r_all) if pred(s)]
        sc = [r_all[i] for i in ix]
        return {
            "person_head_nano": summarize_rgbd_fp(sc, [ph_r_info[i] for i in ix]),
            "haar_fullres_default_mn5": summarize_rgbd_fp(sc, [haar_r_def_info[i] for i in ix]),
            "haar_fullres_calibrated": summarize_rgbd_fp(sc, [haar_r_cal_info[i] for i in ix]),
        }

    rgbd_out: dict[str, Any] = {"train_val": r_sub(lambda s: s["split"] in ("train", "val"))}
    regimes_out: dict[str, Any] = {}
    per_scene_holdout: list[dict[str, Any]] = []
    sheets_written: list[str] = []

    if not args.train_val_only:
        ho_idx = [i for i, s in enumerate(h_all) if s["split"] == "holdout"]
        assert len(ho_idx) == 40
        splits_out["locked_holdout"] = ev(ho_idx)
        for reg in REGIMES:
            rix = [i for i in ho_idx if reg in h_all[i]["regime_tags"]]
            regimes_out[reg] = ev(rix)
        rgbd_out["locked_holdout"] = r_sub(lambda s: s["split"] == "holdout")
        rgbd_out["all_150"] = r_sub(lambda _s: True)
        for i in ho_idx:
            s = h_all[i]
            it = ph_op_rep["items"][i]
            st, _ = _classify_af_outcome(s, it)
            af = it["af_target"]
            per_scene_holdout.append(
                {
                    "id": s["id"],
                    "dataset": s["dataset"],
                    "regime_tags": s["regime_tags"],
                    "head_sha256": it["head_sha256"],
                    "outcome": st,
                    "n_pred_person": sum(1 for d in it["detections"] if d["class"] == "person"),
                    "n_pred_head": sum(1 for d in it["detections"] if d["class"] == "head"),
                    "af_anchor": af["anchor"] if af else None,
                    "af_score": round(af["score_q16"] / Q16_SCALE, 4) if af else None,
                    "haar_def_n": len(haar_full_def[i]),
                }
            )
        if args.sheets_dir:
            r_ho_ix = [i for i, s in enumerate(r_all) if s["split"] == "holdout"]
            sheets_written = render_contact_sheets(
                args.bench_dir,
                [h_all[i] for i in ho_idx],
                [ph_op_rep["items"][i] for i in ho_idx],
                [haar_full_def[i] for i in ho_idx],
                [contrast_pts[i] for i in ho_idx],
                [r_all[i] for i in r_ho_ix],
                [r_op_rep["items"][i] for i in r_ho_ix],
                args.sheets_dir,
                "holdout",
            )
    elif args.sheets_dir:
        sheets_written = render_contact_sheets(
            args.bench_dir,
            h_all,
            ph_op_rep["items"],
            haar_full_def,
            contrast_pts,
            r_all,
            r_op_rep["items"],
            args.sheets_dir,
            "train_val",
        )

    report = {
        "runner_arch": ph_op_rep["arch"],
        "runner_backend": ph_op_rep["backend"],
        "weights_sha256": ph_op_rep["weights_sha256"],
        "manifest_sha256": manifest_sha,
        "split_lock_sha256": (manifest.get("split_policy") or {}).get("split_lock_sha256"),
        "thresholds_sha256": sha256_file(args.thresholds),
        "opencv_version": cv2.__version__,
        "train_val_only": bool(args.train_val_only),
        "operating_thresholds": {
            "person_thr": pt,
            "head_thr": ht,
            "nms_thr": nms,
            "person_thr_q16": thr["person_thr_q16"],
            "head_thr_q16": thr["head_thr_q16"],
            "nms_thr_q16": thr["nms_thr_q16"],
            "haar_fullres_calibrated": hc,
        },
        "gt_definition_note": (
            "head_or_face = all GT 'head' boxes plus any GT 'face' box with IoU < 0.3 "
            "against all GT 'head' boxes (avoids double-counting subjects annotated with both). "
            "AF hit_head_or_face checks point inside any raw GT 'head' or 'face' box. "
            "No GT boxes were modified or dropped."
        ),
        "overlapping_gt_pairs_iou_ge_080": find_overlapping_gt_notes(h_all, 0.80),
        "splits": splits_out,
        "locked_holdout_by_regime": regimes_out,
        "rgbd_non_human_false_triggers": rgbd_out,
        "locked_holdout_per_scene": per_scene_holdout,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"EVAL WROTE {args.out} ({args.out.stat().st_size} B); sheets={sheets_written}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="Calibrate thresholds ONLY on train+val (0 holdout)")
    c.add_argument("--bench-dir", type=Path, required=True)
    c.add_argument("--runner", type=Path, required=True)
    c.add_argument("--weights", type=Path, required=True, help="Path to GRPHQ7 v1 .q7 weights file")
    c.add_argument("--qemu", help="Optional qemu-arm path when --runner is ARMv7 ELF")
    c.add_argument("--max-calib-rgbd-fpr", type=float, default=0.06)
    c.add_argument("--threads", type=int, default=4)
    c.add_argument("--out", type=Path, required=True)

    e = sub.add_parser("evaluate", help="Evaluate frozen weights + thresholds")
    e.add_argument("--bench-dir", type=Path, required=True)
    e.add_argument("--runner", type=Path, required=True)
    e.add_argument("--weights", type=Path, required=True, help="Path to GRPHQ7 v1 .q7 weights file")
    e.add_argument("--qemu", help="Optional qemu-arm path when --runner is ARMv7 ELF")
    e.add_argument("--thresholds", type=Path, required=True)
    e.add_argument("--train-val-only", action="store_true", help="Dry-run without touching holdout")
    e.add_argument("--sheets-dir", type=Path, help="Optional output dir (outside repo) for PNG contact sheets")
    e.add_argument("--threads", type=int, default=4)
    e.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "calibrate":
        cmd_calibrate(args)
    else:
        cmd_evaluate(args)


if __name__ == "__main__":
    main()
