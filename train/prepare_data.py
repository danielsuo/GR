#!/usr/bin/env python3
"""Reproducibly build a clean-room, zero-leakage PersonHead-Nano training cache.

Sources (strictly training splits, open non-NoDerivs licenses):
  - COCO train2017 (annotations CC-BY-4.0; images filtered to CC-BY-2.0,
    CC-BY-SA-2.0, No-known-copyright, US-Gov [IDs 4, 5, 7, 8], or optionally
    all non-ND [1, 2, 4, 5, 7, 8] if --allow-nc is set):
      * Person-positive images: exhaustive `person` GT (`iscrowd=0`),
        `iscrowd=1` marked ignore for both classes, `head` derived from >= 3
        labeled facial keypoints (nose, eyes, ears) clipped to the person box,
        and upper 45% of any person with < 3 labeled facial keypoints marked
        `head_ignore` so unannotated real heads are never penalized.
      * Person-free negative images: zero `person` annotations in both
        `instances_train2017.json` and `person_keypoints_train2017.json`.
  - Open Images V6 train (annotations CC-BY-4.0; images strictly CC-BY-2.0,
    identity rotation only):
      * Images containing BOTH >= 1 person (`Person`/`Man`/`Woman`/`Boy`/`Girl`)
        AND >= 1 `Human head` (or `Human face`).
      * `IsDepiction=1` images skipped; `IsGroupOf=1` boxes added to ignore.
      * Overlapping person-family boxes deduplicated at IoU >= 0.75.
      * `head` boxes = all `Human head` boxes plus any `Human face` box with
        IoU < 0.30 against all `Human head` boxes.

Every image is checked against `leakage.Blocklist` both BEFORE download (ID,
Flickr photo ID, Flickr owner, author, URLs) and AFTER download (full 256-bit
raw JPEG SHA-256). Images are resized with aspect ratio preserved to
`max(W, H) <= 256` and saved as compact quality-95 RGB JPEGs inside `--out-dir`
(raw full-resolution bytes are discarded immediately after hashing).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from PIL import Image

from leakage import (
    Blocklist,
    extract_flickr_owner,
    extract_flickr_photo_id,
    verify_jsonl,
    verify_tsv_shards,
)

COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
OI_CLASS_URL = "https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv"
OI_IMG_URL = "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv"
OI_BBOX_URL = "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv"
OI_CC_BY_URL = "https://creativecommons.org/licenses/by/2.0/"

COCO_LICENSES_PERMISSIVE = {
    4: "CC-BY-2.0",
    5: "CC-BY-SA-2.0",
    7: "Flickr-No-Known-Restrictions",
    8: "US-Gov-PD",
}
COCO_LICENSES_NC = {
    1: "CC-BY-NC-SA-2.0",
    2: "CC-BY-NC-2.0",
}

OI_PERSON_NAMES = {"Person", "Man", "Woman", "Boy", "Girl"}
OI_HEAD_NAME = "Human head"
OI_FACE_NAME = "Human face"

# COCO categories that provide rich indoor/street clutter & specular negatives.
CLUTTER_CAT_NAMES = {
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "bottle", "wine glass", "cup", "bowl", "book", "clock", "vase",
    "microwave", "oven", "sink", "refrigerator", "car", "bicycle", "motorcycle",
    "bus", "truck", "traffic light", "bench", "backpack", "handbag", "suitcase",
    "cat", "dog", "teddy bear",
}


def box_iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = aa + ab - inter
    return inter / denom if denom > 0.0 else 0.0


def dedup_boxes(boxes: list[list[float]], iou_thr: float = 0.75) -> list[list[float]]:
    if len(boxes) <= 1:
        return boxes
    ordered = sorted(
        boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True
    )
    kept: list[list[float]] = []
    for b in ordered:
        if all(box_iou(b, k) < iou_thr for k in kept):
            kept.append(b)
    return kept


def clamp_box(x0: float, y0: float, x1: float, y1: float) -> Optional[list[float]]:
    x0 = max(0.0, min(1.0, x0))
    y0 = max(0.0, min(1.0, y0))
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    if x1 - x0 < 1e-3 or y1 - y0 < 1e-3:
        return None
    return [round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5)]


def ensure_download(url: str, dst: Path) -> None:
    if dst.is_file() and dst.stat().st_size > 0:
        return
    if not (url.startswith("https://") or url.startswith("http://")):
        raise ValueError(f"unsupported URL scheme: {url}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"downloading {url} -> {dst}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "personhead-nano/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dst)


def ensure_metadata(meta_dir: Path) -> None:
    kp_json = meta_dir / "annotations" / "person_keypoints_train2017.json"
    inst_json = meta_dir / "annotations" / "instances_train2017.json"
    if not (kp_json.is_file() and inst_json.is_file()):
        zpath = meta_dir / "annotations_trainval2017.zip"
        ensure_download(COCO_ANN_URL, zpath)
        print("extracting COCO train2017 annotations...", flush=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extract("annotations/person_keypoints_train2017.json", meta_dir)
            zf.extract("annotations/instances_train2017.json", meta_dir)
    ensure_download(OI_CLASS_URL, meta_dir / "class-descriptions-boxable.csv")
    ensure_download(OI_IMG_URL, meta_dir / "train-images-boxable-with-rotation.csv")
    ensure_download(OI_BBOX_URL, meta_dir / "oidv6-train-annotations-bbox.csv")


def select_coco_candidates(
    meta_dir: Path,
    bl: Blocklist,
    rng: random.Random,
    n_pos: int,
    n_neg: int,
    allow_nc: bool,
    rejected: Counter,
) -> tuple[list[dict], list[dict]]:
    allowed_lic = dict(COCO_LICENSES_PERMISSIVE)
    if allow_nc:
        allowed_lic.update(COCO_LICENSES_NC)

    print("loading COCO person_keypoints_train2017.json...", flush=True)
    kp_data = json.loads(
        (meta_dir / "annotations" / "person_keypoints_train2017.json").read_text("utf-8")
    )
    print("loading COCO instances_train2017.json...", flush=True)
    inst_data = json.loads(
        (meta_dir / "annotations" / "instances_train2017.json").read_text("utf-8")
    )

    clutter_ids = {
        c["id"] for c in inst_data["categories"] if c["name"] in CLUTTER_CAT_NAMES
    }
    inst_person_imgs: set[int] = set()
    clutter_imgs: set[int] = set()
    for ann in inst_data["annotations"]:
        cid = ann["category_id"]
        if cid == 1:
            inst_person_imgs.add(ann["image_id"])
        elif cid in clutter_ids:
            clutter_imgs.add(ann["image_id"])
    del inst_data

    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in kp_data["annotations"]:
        if ann.get("category_id") == 1:
            anns_by_img[ann["image_id"]].append(ann)

    pos_with_head: list[dict] = []
    pos_no_head: list[dict] = []
    neg_clutter: list[dict] = []
    neg_other: list[dict] = []

    for img in kp_data["images"]:
        lic_id = img.get("license")
        if lic_id not in allowed_lic:
            continue
        iid_int = int(img["id"])
        iid = str(iid_int).zfill(12)
        w, h = float(img["width"]), float(img["height"])
        if w < 64 or h < 64:
            continue
        src_url = f"http://images.cocodataset.org/train2017/{iid}.jpg"
        f_url = img.get("flickr_url") or ""
        f_pid = extract_flickr_photo_id(f_url)
        reason = bl.check_record(
            image_id=iid,
            flickr_photo_id=f_pid,
            source_url=src_url,
            landing_url=f_url,
        )
        if reason is not None:
            rejected[f"coco_pre_{reason}"] += 1
            continue

        anns = anns_by_img.get(iid_int)
        if not anns and iid_int not in inst_person_imgs:
            rec = {
                "dataset": "coco_train2017_neg",
                "image_id": iid,
                "license": allowed_lic[lic_id],
                "source_url": src_url,
                "landing_url": f_url,
                "flickr_photo_id": f_pid or "",
                "flickr_owner": "",
                "author": "",
                "person": [],
                "head": [],
                "person_ignore": [],
                "head_ignore": [],
                "sup_person": True,
                "sup_head": True,
            }
            if iid_int in clutter_imgs:
                neg_clutter.append(rec)
            else:
                neg_other.append(rec)
            continue

        if not anns:
            continue

        persons: list[list[float]] = []
        heads: list[list[float]] = []
        p_ign: list[list[float]] = []
        h_ign: list[list[float]] = []
        for ann in anns:
            bx, by, bw, bh = ann["bbox"]
            pb = clamp_box(bx / w, by / h, (bx + bw) / w, (by + bh) / h)
            if pb is None:
                continue
            if ann.get("iscrowd", 0):
                p_ign.append(pb)
                h_ign.append(pb)
                continue
            persons.append(pb)
            kps = ann.get("keypoints") or []
            pts = []
            for k in range(5):
                if 3 * k + 2 < len(kps) and kps[3 * k + 2] > 0:
                    pts.append((float(kps[3 * k]), float(kps[3 * k + 1])))
            if len(pts) >= 3:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                cx = 0.5 * (min(xs) + max(xs))
                cy = 0.5 * (min(ys) + max(ys))
                span = max(max(xs) - min(xs), max(ys) - min(ys))
                if span >= 3.0:
                    hw = 1.52 * span
                    hh = 1.58 * span
                    hx0 = max(bx, cx - 0.5 * hw)
                    hy0 = max(by, cy - 0.5 * hh)
                    hx1 = min(bx + bw, cx + 0.5 * hw)
                    hy1 = min(by + bh, cy + 0.5 * hh)
                    hb = clamp_box(hx0 / w, hy0 / h, hx1 / w, hy1 / h)
                    if hb is not None:
                        heads.append(hb)
                        continue
            # Unlabeled/tiny facial keypoints: ignore upper 45% of person box for head loss.
            ign = clamp_box(pb[0], pb[1], pb[2], pb[1] + 0.45 * (pb[3] - pb[1]))
            if ign is not None:
                h_ign.append(ign)

        if not persons:
            continue
        rec = {
            "dataset": "coco_train2017_pos",
            "image_id": iid,
            "license": allowed_lic[lic_id],
            "source_url": src_url,
            "landing_url": f_url,
            "flickr_photo_id": f_pid or "",
            "flickr_owner": "",
            "author": "",
            "person": persons,
            "head": heads,
            "person_ignore": p_ign,
            "head_ignore": h_ign,
            "sup_person": True,
            "sup_head": True,
        }
        if heads:
            pos_with_head.append(rec)
        else:
            pos_no_head.append(rec)

    print(
        f"COCO eligible (allow_nc={allow_nc}): pos_with_head={len(pos_with_head)}, "
        f"pos_no_head={len(pos_no_head)}, neg_clutter={len(neg_clutter)}, "
        f"neg_other={len(neg_other)}",
        flush=True,
    )
    rng.shuffle(pos_with_head)
    rng.shuffle(pos_no_head)
    rng.shuffle(neg_clutter)
    rng.shuffle(neg_other)

    # Prefer 85% images with >=1 labeled head, 15% person-only (backs/distant),
    # with 10% oversampling headroom for any transient HTTP failure.
    want_pos = int(n_pos * 1.1)
    n_wh = min(len(pos_with_head), int(want_pos * 0.85))
    pos_sel = pos_with_head[:n_wh] + pos_no_head[: max(0, want_pos - n_wh)]
    if len(pos_sel) < want_pos:
        pos_sel += pos_with_head[n_wh : n_wh + (want_pos - len(pos_sel))]

    want_neg = int(n_neg * 1.1)
    n_cl = min(len(neg_clutter), int(want_neg * 0.80))
    neg_sel = neg_clutter[:n_cl] + neg_other[: max(0, want_neg - n_cl)]
    if len(neg_sel) < want_neg:
        neg_sel += neg_clutter[n_cl : n_cl + (want_neg - len(neg_sel))]

    return pos_sel, neg_sel


def select_oi_candidates(
    meta_dir: Path,
    bl: Blocklist,
    rng: random.Random,
    n_oi: int,
    rejected: Counter,
) -> list[dict]:
    if n_oi <= 0:
        return []
    person_mids: set[str] = set()
    head_mid = ""
    face_mid = ""
    with (meta_dir / "class-descriptions-boxable.csv").open("r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            mid, name = row[0].strip(), row[1].strip()
            if name in OI_PERSON_NAMES:
                person_mids.add(mid)
            elif name == OI_HEAD_NAME:
                head_mid = mid
            elif name == OI_FACE_NAME:
                face_mid = mid
    assert len(person_mids) == 5 and head_mid and face_mid, (
        person_mids, head_mid, face_mid
    )
    target_mids = person_mids | {head_mid, face_mid}

    print("scanning Open Images V6 train bbox CSV (deterministic hash subsample)...", flush=True)
    # oidv6-train-annotations-bbox.csv is ~14.6M rows; Open Images ImageIDs are
    # 16-char uniform hex, so sampling a deterministic prefix set (e.g. first
    # hex char in {'0','1','2','3','4','5'}) yields ~37.5% of all 1.74M images
    # (~60k+ person+head images) quickly while keeping memory tiny.
    # Because we keep ALL rows for any selected ImageID, annotations stay complete.
    keep_prefixes = set("012345")
    boxes_p: dict[str, list[list[float]]] = defaultdict(list)
    boxes_h: dict[str, list[list[float]]] = defaultdict(list)
    boxes_f: dict[str, list[list[float]]] = defaultdict(list)
    ign_p: dict[str, list[list[float]]] = defaultdict(list)
    ign_h: dict[str, list[list[float]]] = defaultdict(list)
    depiction_imgs: set[str] = set()

    with (meta_dir / "oidv6-train-annotations-bbox.csv").open("r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        idx = {k: i for i, k in enumerate(header)}
        i_id = idx["ImageID"]
        i_lbl = idx["LabelName"]
        i_x0, i_x1 = idx["XMin"], idx["XMax"]
        i_y0, i_y1 = idx["YMin"], idx["YMax"]
        i_grp = idx["IsGroupOf"]
        i_dep = idx["IsDepiction"]
        for line in f:
            if not line or line[0] not in keep_prefixes:
                continue
            parts = line.rstrip("\n").split(",")
            lbl = parts[i_lbl]
            if lbl not in target_mids:
                continue
            iid = parts[i_id]
            if parts[i_dep] == "1":
                depiction_imgs.add(iid)
                continue
            b = clamp_box(
                float(parts[i_x0]),
                float(parts[i_y0]),
                float(parts[i_x1]),
                float(parts[i_y1]),
            )
            if b is None:
                continue
            is_grp = parts[i_grp] == "1"
            if lbl in person_mids:
                (ign_p if is_grp else boxes_p)[iid].append(b)
            elif lbl == head_mid:
                (ign_h if is_grp else boxes_h)[iid].append(b)
            else:
                (ign_h if is_grp else boxes_f)[iid].append(b)

    both_ids = {
        iid
        for iid in boxes_p
        if iid not in depiction_imgs and (iid in boxes_h or iid in boxes_f)
    }
    print(f"OI V6 candidate images with person + (head|face): {len(both_ids)}", flush=True)

    cands_head: list[dict] = []
    cands_face_only: list[dict] = []
    with (meta_dir / "train-images-boxable-with-rotation.csv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        reader = csv.DictReader(f)
        for row in reader:
            iid = row["ImageID"].strip().lower()
            if iid not in both_ids:
                continue
            if row.get("License", "").strip() != OI_CC_BY_URL:
                continue
            rot = (row.get("Rotation") or "").strip()
            if rot not in ("", "0", "0.0"):
                continue
            landing = (row.get("OriginalLandingURL") or "").strip()
            prof = (row.get("AuthorProfileURL") or "").strip()
            author = (row.get("Author") or "").strip()
            src_url = f"https://open-images-dataset.s3.amazonaws.com/train/{iid}.jpg"
            f_pid = extract_flickr_photo_id(landing)
            f_own = extract_flickr_owner(landing) or extract_flickr_owner(prof)
            reason = bl.check_record(
                image_id=iid,
                flickr_photo_id=f_pid,
                flickr_owner=f_own,
                author=author,
                source_url=src_url,
                landing_url=landing,
                author_profile_url=prof,
            )
            if reason is not None:
                rejected[f"oi_pre_{reason}"] += 1
                continue

            ps = dedup_boxes(boxes_p[iid], iou_thr=0.75)
            hs = dedup_boxes(boxes_h.get(iid, []), iou_thr=0.75)
            fs = boxes_f.get(iid, [])
            has_direct_head = len(hs) > 0
            for fb in fs:
                if all(box_iou(fb, hb) < 0.30 for hb in hs):
                    hs.append(fb)
            if not ps or not hs:
                continue
            # Ignore regions: group-of boxes, plus any person upper-45% if no
            # head box lies near it? Keep OI head supervision strict only when
            # direct head exists; for face-only images, ignore upper-45% of
            # persons without a matching face (e.g. back-of-head).
            hi = list(ign_h.get(iid, [])) + list(ign_p.get(iid, []))
            if not has_direct_head:
                for pb in ps:
                    top = [pb[0], pb[1], pb[2], pb[1] + 0.45 * (pb[3] - pb[1])]
                    if all(box_iou(top, hb) < 0.05 for hb in hs):
                        c = clamp_box(*top)
                        if c is not None:
                            hi.append(c)
            rec = {
                "dataset": "open_images_v6_train",
                "image_id": iid,
                "license": "CC-BY-2.0",
                "source_url": src_url,
                "landing_url": landing,
                "author_profile_url": prof,
                "flickr_photo_id": f_pid or "",
                "flickr_owner": f_own or "",
                "author": author,
                "person": ps,
                "head": hs,
                "person_ignore": list(ign_p.get(iid, [])),
                "head_ignore": hi,
                "sup_person": True,
                "sup_head": True,
            }
            if has_direct_head:
                cands_head.append(rec)
            else:
                cands_face_only.append(rec)

    print(
        f"OI eligible after license/rot/leakage: direct_head={len(cands_head)}, "
        f"face_only={len(cands_face_only)}",
        flush=True,
    )
    rng.shuffle(cands_head)
    rng.shuffle(cands_face_only)
    want = int(n_oi * 1.15)
    n_dh = min(len(cands_head), int(want * 0.90))
    sel = cands_head[:n_dh] + cands_face_only[: max(0, want - n_dh)]
    if len(sel) < want:
        sel += cands_head[n_dh : n_dh + (want - len(sel))]
    return sel


def fetch_one(
    rec: dict, img_dir: Path, bl: Blocklist, max_side: int
) -> tuple[str, Optional[dict]]:
    url = rec["source_url"]
    if not (url.startswith("https://") or url.startswith("http://")):
        return "bad_scheme", None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "personhead-nano/0.1"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read(32 * 1024 * 1024 + 1)
        if len(raw) > 32 * 1024 * 1024:
            return "too_large", None
    except Exception:
        return "http_error", None

    raw_sha = hashlib.sha256(raw).hexdigest()
    reason = bl.check_record(
        image_id=rec["image_id"],
        sha256_hex=raw_sha,
        flickr_photo_id=rec.get("flickr_photo_id"),
        flickr_owner=rec.get("flickr_owner"),
        author=rec.get("author"),
        source_url=url,
        landing_url=rec.get("landing_url"),
        author_profile_url=rec.get("author_profile_url"),
    )
    if reason is not None:
        return f"leak_{reason}", None

    try:
        with Image.open(io.BytesIO(raw)) as im:
            # Skip non-identity EXIF orientation to match benchmark box alignment.
            exif = im.getexif()
            orient = exif.get(274, 1) if exif else 1
            if orient not in (None, 0, 1):
                return "exif_rotated", None
            im_rgb = im.convert("RGB")
            w, h = im_rgb.size
            if w < 64 or h < 64:
                return "too_small", None
            scale = min(1.0, max_side / float(max(w, h)))
            nw = max(16, int(round(w * scale)))
            nh = max(16, int(round(h * scale)))
            if (nw, nh) != (w, h):
                im_rgb = im_rgb.resize((nw, nh), Image.Resampling.BILINEAR)
            rel = f"{rec['dataset']}_{rec['image_id']}.jpg"
            dst = img_dir / rel
            im_rgb.save(dst, format="JPEG", quality=95, subsampling=0)
    except Exception:
        return "decode_error", None

    out = dict(rec)
    out["raw_sha256"] = raw_sha
    out["orig_w"] = w
    out["orig_h"] = h
    out["cache_w"] = nw
    out["cache_h"] = nh
    out["cache_rel"] = rel
    return "ok", out


def fetch_pool(
    label: str,
    cands: list[dict],
    target: int,
    img_dir: Path,
    bl: Blocklist,
    max_side: int,
    workers: int,
    rejected: Counter,
) -> list[dict]:
    kept: list[dict] = []
    if target <= 0 or not cands:
        return kept
    print(f"fetching {label}: target={target} from {len(cands)} candidates (workers={workers})...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        it = iter(cands)
        in_flight = set()
        for _ in range(min(workers * 2, len(cands))):
            in_flight.add(ex.submit(fetch_one, next(it), img_dir, bl, max_side))
        while in_flight and len(kept) < target:
            done_iter = as_completed(in_flight)
            fut = next(done_iter)
            in_flight.remove(fut)
            status, rec = fut.result()
            if status == "ok" and rec is not None:
                kept.append(rec)
                if len(kept) % 2000 == 0 or len(kept) == target:
                    print(f"  {label}: {len(kept)}/{target}", flush=True)
            else:
                rejected[f"{label}_{status}"] += 1
            if len(kept) + len(in_flight) < target + workers:
                try:
                    in_flight.add(ex.submit(fetch_one, next(it), img_dir, bl, max_side))
                except StopIteration:
                    pass
        for fut in in_flight:
            fut.cancel()
    # Deterministic order regardless of HTTP completion timing.
    kept.sort(key=lambda r: r["image_id"])
    return kept[:target]


def write_tsv_shards(records: list[dict], tsv_dir: Path, max_bytes: int = 220 * 1024) -> list[Path]:
    tsv_dir.mkdir(parents=True, exist_ok=True)
    for old in tsv_dir.glob("train_ids_*.tsv"):
        old.unlink()
    header = "dataset\timage_id\tsplit\tlicense\tflickr_photo_id\tflickr_owner\tauthor\traw_sha256\n"
    shards: list[Path] = []
    buf = [header]
    size = len(header.encode("utf-8"))
    idx = 0

    def flush() -> None:
        nonlocal buf, size, idx
        if len(buf) <= 1:
            return
        p = tsv_dir / f"train_ids_{idx:02d}.tsv"
        p.write_text("".join(buf), encoding="utf-8")
        shards.append(p)
        idx += 1
        buf = [header]
        size = len(header.encode("utf-8"))

    for r in records:
        own = (r.get("flickr_owner") or "").replace("\t", " ").replace("\n", " ").replace("\r", " ")
        auth = (r.get("author") or "").replace("\t", " ").replace("\n", " ").replace("\r", " ")
        line = (
            f"{r['dataset']}\t{r['image_id']}\t{r['split']}\t{r['license']}\t"
            f"{r.get('flickr_photo_id', '')}\t{own}\t{auth}\t{r['raw_sha256']}\n"
        )
        b = len(line.encode("utf-8"))
        if size + b > max_bytes:
            flush()
        buf.append(line)
        size += b
    flush()
    return shards


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench-manifest", type=Path, required=True)
    ap.add_argument("--meta-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tsv-dir", type=Path, required=True)
    ap.add_argument("--report-out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--n-coco-pos", type=int, default=10000)
    ap.add_argument("--n-oi-pos", type=int, default=8000)
    ap.add_argument("--n-coco-neg", type=int, default=6000)
    ap.add_argument("--max-side", type=int, default=256)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--allow-nc", action="store_true")
    args = ap.parse_args()

    bl = Blocklist.from_manifest(args.bench_manifest)
    ensure_metadata(args.meta_dir)

    rng = random.Random(args.seed)
    rejected: Counter = Counter()

    coco_pos_c, coco_neg_c = select_coco_candidates(
        args.meta_dir, bl, rng, args.n_coco_pos, args.n_coco_neg, args.allow_nc, rejected
    )
    oi_c = select_oi_candidates(args.meta_dir, bl, rng, args.n_oi_pos, rejected)

    img_dir = args.out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    coco_pos = fetch_pool("coco_pos", coco_pos_c, args.n_coco_pos, img_dir, bl, args.max_side, args.workers, rejected)
    oi_pos = fetch_pool("oi_pos", oi_c, args.n_oi_pos, img_dir, bl, args.max_side, args.workers, rejected)
    coco_neg = fetch_pool("coco_neg", coco_neg_c, args.n_coco_neg, img_dir, bl, args.max_side, args.workers, rejected)

    # Deterministic internal train/val split (for checkpoint selection only).
    split_rng = random.Random(args.seed + 1)
    all_recs: list[dict] = []
    for group, n_val in ((coco_pos, 400), (oi_pos, 400), (coco_neg, 200)):
        idxs = list(range(len(group)))
        split_rng.shuffle(idxs)
        val_set = set(idxs[: min(n_val, max(1, len(group) // 10))])
        for i, r in enumerate(group):
            r["split"] = "val" if i in val_set else "train"
            all_recs.append(r)

    index_path = args.out_dir / "train_index.jsonl"
    with index_path.open("w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")

    # Hard fail-closed verification of full 256-bit SHA-256 JSONL & TSV shards.
    jsonl_check = verify_jsonl(bl, index_path)
    shards = write_tsv_shards(all_recs, args.tsv_dir)
    tsv_check = verify_tsv_shards(bl, shards)

    box_totals = {
        "person": sum(len(r["person"]) for r in all_recs),
        "head": sum(len(r["head"]) for r in all_recs),
        "person_ignore": sum(len(r["person_ignore"]) for r in all_recs),
        "head_ignore": sum(len(r["head_ignore"]) for r in all_recs),
    }
    report = {
        "seed": args.seed,
        "allow_nc": args.allow_nc,
        "max_side": args.max_side,
        "blocklist": bl.summary(),
        "jsonl_check": jsonl_check,
        "tsv_check": tsv_check,
        "box_totals": box_totals,
        "splits": dict(sorted(Counter(r["split"] for r in all_recs).items())),
        "filtered_or_failed_counts": dict(sorted(rejected.items())),
        "provenance_notes": {
            "coco_annotations_license": "CC-BY-4.0",
            "open_images_annotations_license": "CC-BY-4.0",
            "coco_flickr_owner_note": (
                "COCO 2017 JSON supplies staticflickr photo IDs without owner IDs "
                "or author names; COCO records are checked by image ID, full 256-bit "
                "raw JPEG SHA-256, Flickr photo ID, and URLs."
            ),
            "open_images_flickr_owner_note": (
                "Open Images V6 train records are checked by image ID, full 256-bit "
                "raw JPEG SHA-256, Flickr photo ID, Flickr owner slug (landing + "
                "profile URL), normalized author display name, and URLs."
            ),
        },
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"PREPARE DONE: {len(all_recs)} images, boxes={box_totals}, rejected={dict(rejected)}", flush=True)


if __name__ == "__main__":
    main()
