#!/usr/bin/env python3
"""Reproducible FCOS+IoU anchor-free trainer + q7x8 QAT for PersonHead-Nano.

Strictly clean-room PyTorch (BSD-3-Clause), zero GPL-licensed code or weights.
Enforces the `leakage.py` zero-overlap gate against the benchmark manifest before
epoch 0. Never reads `holdout` scenes; optional `--bench-tv-dir` evaluates ONLY
`split in ('train', 'val')` for diagnostic logging, while checkpoint selection
uses the internal validation split of the training corpus.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from leakage import Blocklist, verify_jsonl
from model import (
    INPUT_H,
    INPUT_W,
    S_IN,
    STRIDES,
    PersonHeadNano,
    letterbox_rgb_box_i8,
    rgb_to_ycbcr_i8,
)

# Scale ranges (in max(l, t, r, b) pixels at 128x96) for P2(s4), P3(s8), P4(s16).
SCALE_RANGES = ((0.0, 16.0), (12.0, 36.0), (28.0, 1e4))
CENTER_RADIUS = 1.5
MIN_BOX_PX = 2.0


def build_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, ss, lo, hi = [], [], [], [], []
    for s, (r0, r1) in zip(STRIDES, SCALE_RANGES):
        gh, gw = INPUT_H // s, INPUT_W // s
        gy, gx = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
        xs.append(((gx + 0.5) * s).reshape(-1))
        ys.append(((gy + 0.5) * s).reshape(-1))
        ss.append(np.full(gh * gw, s, dtype=np.float32))
        lo.append(np.full(gh * gw, r0, dtype=np.float32))
        hi.append(np.full(gh * gw, r1, dtype=np.float32))
    return (
        np.concatenate(xs).astype(np.float32),
        np.concatenate(ys).astype(np.float32),
        np.concatenate(ss).astype(np.float32),
        np.concatenate(lo).astype(np.float32),
        np.concatenate(hi).astype(np.float32),
    )


GRID_X, GRID_Y, GRID_S, GRID_LO, GRID_HI = build_grid()
NUM_CELLS = GRID_X.shape[0]  # 768 + 192 + 48 = 1008


def assign_fcos_targets(
    boxes_px: np.ndarray,
    ign_px: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign FCOS targets for one class across all 1008 cells.

    Returns:
      cls_t: [N] float32 in {0.0 (neg), 1.0 (pos), -1.0 (ignore)}
      box_t: [N, 4] float32 GT xyxy in 128x96 pixels (valid where cls_t == 1)
      wt_t:  [N] float32 centerness weight (valid where cls_t == 1)
    """
    cls_t = np.zeros(NUM_CELLS, dtype=np.float32)
    box_t = np.zeros((NUM_CELLS, 4), dtype=np.float32)
    wt_t = np.zeros(NUM_CELLS, dtype=np.float32)

    if len(ign_px) > 0:
        in_ign = (
            (GRID_X[:, None] >= ign_px[None, :, 0])
            & (GRID_X[:, None] <= ign_px[None, :, 2])
            & (GRID_Y[:, None] >= ign_px[None, :, 1])
            & (GRID_Y[:, None] <= ign_px[None, :, 3])
        ).any(axis=1)
        cls_t[in_ign] = -1.0

    if len(boxes_px) == 0:
        return cls_t, box_t, wt_t

    x0, y0, x1, y1 = boxes_px[:, 0], boxes_px[:, 1], boxes_px[:, 2], boxes_px[:, 3]
    bw = x1 - x0
    bh = y1 - y0
    areas = bw * bh
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)

    l = GRID_X[:, None] - x0[None, :]
    t = GRID_Y[:, None] - y0[None, :]
    r = x1[None, :] - GRID_X[:, None]
    b = y1[None, :] - GRID_Y[:, None]
    in_box = np.minimum(np.minimum(l, t), np.minimum(r, b)) > 0.0

    rad = (CENTER_RADIUS * GRID_S)[:, None]
    in_ctr = (np.abs(GRID_X[:, None] - cx[None, :]) <= rad) & (
        np.abs(GRID_Y[:, None] - cy[None, :]) <= rad
    )
    max_reg = np.maximum(np.maximum(l, t), np.maximum(r, b))
    in_scale = (max_reg >= GRID_LO[:, None]) & (max_reg <= GRID_HI[:, None])

    cand = in_box & in_ctr & in_scale
    cost = np.where(cand, areas[None, :], np.inf)
    best_gt = cost.argmin(axis=1)
    best_cost = cost[np.arange(NUM_CELLS), best_gt]
    pos = np.isfinite(best_cost)

    if pos.any():
        gi = best_gt[pos]
        cls_t[pos] = 1.0
        box_t[pos] = boxes_px[gi]
        lp = np.maximum(GRID_X[pos] - x0[gi], 0.05)
        tp = np.maximum(GRID_Y[pos] - y0[gi], 0.05)
        rp = np.maximum(x1[gi] - GRID_X[pos], 0.05)
        bp = np.maximum(y1[gi] - GRID_Y[pos], 0.05)
        ctr = np.sqrt(
            (np.minimum(lp, rp) / np.maximum(lp, rp))
            * (np.minimum(tp, bp) / np.maximum(tp, bp))
        )
        wt_t[pos] = np.clip(ctr, 0.2, 1.0)

    # Guarantee at least 1 positive cell (nearest center on best scale) for
    # small boxes (e.g. 3-6 px heads) that miss cell centers, smallest last.
    order = np.argsort(-areas)
    matched_gts = set(best_gt[pos].tolist()) if pos.any() else set()
    for g in order:
        if int(g) in matched_gts:
            continue
        half = 0.5 * max(float(bw[g]), float(bh[g]))
        if half <= 14.0:
            s_idx, off = 0, 0
        elif half <= 32.0:
            s_idx, off = 1, 768
        else:
            s_idx, off = 2, 768 + 192
        s = STRIDES[s_idx]
        gh, gw = INPUT_H // s, INPUT_W // s
        gx = max(0, min(gw - 1, int(cx[g] // s)))
        gy = max(0, min(gh - 1, int(cy[g] // s)))
        ci = off + gy * gw + gx
        cls_t[ci] = 1.0
        box_t[ci] = boxes_px[g]
        wt_t[ci] = 1.0

    return cls_t, box_t, wt_t


def _clip_filter_boxes(
    boxes: np.ndarray, orig_areas: np.ndarray, min_vis: float = 0.25
) -> tuple[np.ndarray, np.ndarray]:
    if len(boxes) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0, 4), np.float32)
    b = boxes.copy()
    b[:, 0] = np.clip(b[:, 0], 0.0, INPUT_W)
    b[:, 1] = np.clip(b[:, 1], 0.0, INPUT_H)
    b[:, 2] = np.clip(b[:, 2], 0.0, INPUT_W)
    b[:, 3] = np.clip(b[:, 3], 0.0, INPUT_H)
    w = b[:, 2] - b[:, 0]
    h = b[:, 3] - b[:, 1]
    area = w * h
    vis = area / np.maximum(orig_areas, 1e-6)
    keep = (w >= MIN_BOX_PX) & (h >= MIN_BOX_PX) & (vis >= min_vis)
    tiny_ign = (~keep) & (w >= 0.8) & (h >= 0.8)
    return b[keep], b[tiny_ign]


def _affine_letterbox(
    rgb: np.ndarray,
    rec: dict,
    rng: np.random.Generator,
    augment: bool,
    mild: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sh, sw, _ = rgb.shape
    p = np.array(rec["person"], dtype=np.float32).reshape(-1, 4)
    h = np.array(rec["head"], dtype=np.float32).reshape(-1, 4)
    pi = np.array(rec["person_ignore"], dtype=np.float32).reshape(-1, 4)
    hi = np.array(rec["head_ignore"], dtype=np.float32).reshape(-1, 4)

    if not augment:
        ycbcr, (nw, nh, px, py) = letterbox_rgb_box_i8(rgb)
        scale_v = np.array([nw, nh, nw, nh], np.float32)
        off_v = np.array([px, py, px, py], np.float32)
        return (
            ycbcr,
            p * scale_v + off_v,
            h * scale_v + off_v,
            pi * scale_v + off_v,
            hi * scale_v + off_v,
        )

    if rng.random() < 0.5:
        rgb = rgb[:, ::-1, :]
        for arr in (p, h, pi, hi):
            if len(arr):
                x0 = 1.0 - arr[:, 2]
                x1 = 1.0 - arr[:, 0]
                arr[:, 0], arr[:, 2] = x0, x1

    base_s = min(INPUT_W / sw, INPUT_H / sh)
    if mild:
        s_mul = float(rng.uniform(0.75, 1.35))
        ar_jit = float(rng.uniform(0.95, 1.05))
    else:
        s_mul = float(np.exp(rng.uniform(math.log(0.50), math.log(1.85))))
        ar_jit = float(rng.uniform(0.90, 1.10))
    sx = base_s * s_mul * math.sqrt(ar_jit)
    sy = base_s * s_mul / math.sqrt(ar_jit)
    nw = max(16, int(round(sw * sx)))
    nh = max(16, int(round(sh * sy)))
    interp = cv2.INTER_AREA if (nw < sw and nh < sh) else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)

    if nw <= INPUT_W:
        ox = int(rng.integers(0, INPUT_W - nw + 1))
    else:
        ox = -int(rng.integers(0, nw - INPUT_W + 1))
    if nh <= INPUT_H:
        oy = int(rng.integers(0, INPUT_H - nh + 1))
    else:
        oy = -int(rng.integers(0, nh - INPUT_H + 1))

    canvas = np.full((INPUT_H, INPUT_W, 3), 128, dtype=np.uint8)
    dx0, dy0 = max(0, ox), max(0, oy)
    dx1, dy1 = min(INPUT_W, ox + nw), min(INPUT_H, oy + nh)
    sx0, sy0 = dx0 - ox, dy0 - oy
    canvas[dy0:dy1, dx0:dx1] = resized[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]

    sv = np.array([nw, nh, nw, nh], np.float32)
    ov = np.array([ox, oy, ox, oy], np.float32)

    def xform(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(arr) == 0:
            return np.zeros((0, 4), np.float32), np.zeros((0, 4), np.float32)
        t = arr * sv + ov
        oa = (t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1])
        return _clip_filter_boxes(t, oa, min_vis=0.25)

    pk, p_tiny = xform(p)
    hk, h_tiny = xform(h)
    pik, _ = xform(pi)
    hik, _ = xform(hi)
    if len(p_tiny):
        pik = np.concatenate([pik, p_tiny], axis=0)
    if len(h_tiny):
        hik = np.concatenate([hik, h_tiny], axis=0)
    return canvas, pk, hk, pik, hik


def _apply_street_photometric(
    canvas: np.ndarray,
    persons: np.ndarray,
    heads: np.ndarray,
    rng: np.random.Generator,
    mild: bool,
) -> np.ndarray:
    img = canvas.astype(np.float32)
    p_scale = 0.55 if mild else 1.0

    # 1. Backlight / silhouette + glare gradient (apply dark-patch mask to
    #    random regions on negatives too so no spurious box-shadow shortcut forms).
    if rng.random() < 0.25 * p_scale:
        if rng.random() < 0.7:
            mask = np.zeros((INPUT_H, INPUT_W), dtype=np.float32)
            if len(persons) > 0 and rng.random() < 0.75:
                for bx0, by0, bx1, by1 in persons:
                    ix0, iy0 = int(bx0), int(by0)
                    ix1, iy1 = max(ix0 + 1, int(bx1)), max(iy0 + 1, int(by1))
                    mask[iy0:iy1, ix0:ix1] = 1.0
            else:
                for _ in range(int(rng.integers(1, 3))):
                    rw = int(rng.integers(10, 60))
                    rh = int(rng.integers(16, 75))
                    rx = int(rng.integers(0, INPUT_W - rw + 1))
                    ry = int(rng.integers(0, INPUT_H - rh + 1))
                    mask[ry : ry + rh, rx : rx + rw] = 1.0
            mask = cv2.GaussianBlur(mask, (15, 15), 4.5)[:, :, None]
            fg_gain = float(rng.uniform(0.35, 0.75))
            bg_gain = float(rng.uniform(1.25, 2.20))
            img = img * (mask * fg_gain + (1.0 - mask) * bg_gain)
        # Directional or radial bright glare / veiling flare.
        gy = np.linspace(0.0, 1.0, INPUT_H, dtype=np.float32)[:, None]
        gx = np.linspace(0.0, 1.0, INPUT_W, dtype=np.float32)[None, :]
        cx, cy = float(rng.uniform(0.1, 0.9)), float(rng.uniform(0.0, 0.5))
        rad = float(rng.uniform(0.18, 0.55))
        glare = np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2.0 * rad * rad))
        img = img + glare[:, :, None] * float(rng.uniform(25.0, 110.0))

    # 2. Specular bokeh/hotspot clutter (prevents face hallucination on highlights).
    if rng.random() < 0.15 * p_scale:
        for _ in range(int(rng.integers(1, 5))):
            sx = int(rng.integers(0, INPUT_W))
            sy = int(rng.integers(0, INPUT_H))
            sr = int(rng.integers(1, 5))
            val = float(rng.uniform(210.0, 255.0))
            cv2.circle(img, (sx, sy), sr, (val, val, val), -1)

    # 3. Low-light / dim-night OR general brightness/contrast/tint jitter.
    r = rng.random()
    if r < 0.28 * p_scale:
        gamma = float(rng.uniform(1.25, 2.30))
        gain = float(rng.uniform(0.28, 0.75))
        img = np.clip(img / 255.0, 0.0, 1.0)
        img = (img ** gamma) * gain * 255.0
        tint = rng.uniform(0.82, 1.18, size=(1, 1, 3)).astype(np.float32)
        img = img * tint
        # Poisson-Gaussian shot + read noise.
        shot_k = float(rng.uniform(0.0, 0.6))
        read_s = float(rng.uniform(2.0, 14.0))
        sigma = np.sqrt(np.maximum(img, 0.0) * shot_k + read_s * read_s)
        img = img + rng.normal(0.0, 1.0, size=img.shape).astype(np.float32) * sigma
    elif r < 0.75 * p_scale:
        alpha = float(rng.uniform(0.75, 1.30))
        beta = float(rng.uniform(-22.0, 22.0))
        tint = rng.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
        img = img * alpha * tint + beta
        if rng.random() < 0.25:
            ns = float(rng.uniform(1.5, 6.0))
            img = img + rng.normal(0.0, ns, size=img.shape).astype(np.float32)

    # 4. Mild defocus blur (initially out-of-focus street AF starts).
    if rng.random() < 0.18 * p_scale:
        sig = float(rng.uniform(0.45, 1.35))
        img = cv2.GaussianBlur(img, (0, 0), sig)

    # 5. Partial occlusion / cutout (never erase >50% of a head).
    if rng.random() < 0.22 * p_scale and len(persons) > 0:
        idx = int(rng.integers(0, len(persons)))
        bx0, by0, bx1, by1 = persons[idx]
        bw, bh = bx1 - bx0, by1 - by0
        if bw >= 8 and bh >= 10:
            ow = int(max(2, bw * rng.uniform(0.18, 0.45)))
            oh = int(max(2, bh * rng.uniform(0.15, 0.35)))
            ox = int(rng.uniform(bx0, max(bx0 + 1, bx1 - ow)))
            oy = int(rng.uniform(by0 + 0.15 * bh, max(by0 + 0.15 * bh + 1, by1 - oh)))
            ox1, oy1 = min(INPUT_W, ox + ow), min(INPUT_H, oy + oh)
            ok = True
            for hx0, hy0, hx1, hy1 in heads:
                ix = max(0.0, min(ox1, hx1) - max(ox, hx0))
                iy = max(0.0, min(oy1, hy1) - max(oy, hy0))
                ha = max(1e-3, (hx1 - hx0) * (hy1 - hy0))
                if (ix * iy) / ha > 0.45:
                    ok = False
                    break
            if ok:
                col = rng.uniform(10.0, 220.0, size=(3,)).astype(np.float32)
                img[oy:oy1, ox:ox1] = col

    # 6. Grayscale (monochrome sensor / sodium-vapor night robustness).
    if rng.random() < 0.08:
        lum = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
        img = np.repeat(lum[:, :, None], 3, axis=2)

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


class PersonHeadDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        img_dir: Path,
        augment: bool,
        seed: int,
        preload_bytes: bool = True,
    ) -> None:
        self.records = records
        self.img_dir = img_dir
        self.augment = augment
        self.seed = seed
        self.epoch = 0
        self.mosaic_prob = 0.25 if augment else 0.0
        self.mild = False
        self._blobs: list[bytes] | None = None
        if preload_bytes:
            self._blobs = [(img_dir / r["cache_rel"]).read_bytes() for r in records]

    def _load_rgb(self, i: int) -> np.ndarray:
        if self._blobs is not None:
            buf = np.frombuffer(self._blobs[i], dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        else:
            bgr = cv2.imread(str(self.img_dir / self.records[i]["cache_rel"]), cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def _make_mosaic(self, idx: int, rng: np.random.Generator):
        idxs = [idx] + rng.integers(0, len(self.records), size=3).tolist()
        canvas = np.full((INPUT_H, INPUT_W, 3), 128, dtype=np.uint8)
        mx = int(rng.integers(INPUT_W // 3, 2 * INPUT_W // 3))
        my = int(rng.integers(INPUT_H // 3, 2 * INPUT_H // 3))
        quads = [(0, 0, mx, my), (mx, 0, INPUT_W, my), (0, my, mx, INPUT_H), (mx, my, INPUT_W, INPUT_H)]
        ps, hs, pis, his = [], [], [], []
        for qi, (qx0, qy0, qx1, qy1) in zip(idxs, quads):
            rgb = self._load_rgb(qi)
            rec = self.records[qi]
            qw, qh = qx1 - qx0, qy1 - qy0
            sh, sw, _ = rgb.shape
            flip = rng.random() < 0.5
            if flip:
                rgb = rgb[:, ::-1, :]
            sc = min(qw / sw, qh / sh) * float(rng.uniform(0.9, 1.35))
            nw, nh = max(8, int(round(sw * sc))), max(8, int(round(sh * sc)))
            res = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if nw < sw else cv2.INTER_LINEAR)
            ox = qx0 + (qw - nw) // 2
            oy = qy0 + (qh - nh) // 2
            dx0, dy0 = max(qx0, ox), max(qy0, oy)
            dx1, dy1 = min(qx1, ox + nw), min(qy1, oy + nh)
            canvas[dy0:dy1, dx0:dx1] = res[dy0 - oy : dy1 - oy, dx0 - ox : dx1 - ox]

            def map_q(key: str):
                arr = np.array(rec[key], dtype=np.float32).reshape(-1, 4)
                if len(arr) == 0:
                    return arr, arr
                if flip:
                    x0, x1 = 1.0 - arr[:, 2], 1.0 - arr[:, 0]
                    arr[:, 0], arr[:, 2] = x0, x1
                t = arr * np.array([nw, nh, nw, nh], np.float32) + np.array([ox, oy, ox, oy], np.float32)
                oa = (t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1])
                t[:, 0] = np.clip(t[:, 0], qx0, qx1)
                t[:, 1] = np.clip(t[:, 1], qy0, qy1)
                t[:, 2] = np.clip(t[:, 2], qx0, qx1)
                t[:, 3] = np.clip(t[:, 3], qy0, qy1)
                return _clip_filter_boxes(t, oa, min_vis=0.30)

            pk, pt = map_q("person")
            hk, ht = map_q("head")
            pik, _ = map_q("person_ignore")
            hik, _ = map_q("head_ignore")
            ps.append(pk); hs.append(hk)
            pis.extend([pik, pt]); his.extend([hik, ht])
        return (
            canvas,
            np.concatenate(ps, 0),
            np.concatenate(hs, 0),
            np.concatenate(pis, 0),
            np.concatenate(his, 0),
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rng = np.random.default_rng((self.seed * 1000003 + self.epoch * 99991 + idx) & 0xFFFFFFFFFFFFFFFF)
        if not self.augment:
            rgb = self._load_rgb(idx)
            ycbcr, p, h, pi, hi = _affine_letterbox(rgb, self.records[idx], rng, False, False)
        else:
            if self.mosaic_prob > 0.0 and rng.random() < self.mosaic_prob:
                canvas, p, h, pi, hi = self._make_mosaic(idx, rng)
            else:
                rgb = self._load_rgb(idx)
                canvas, p, h, pi, hi = _affine_letterbox(
                    rgb, self.records[idx], rng, True, self.mild
                )
            canvas = _apply_street_photometric(canvas, p, h, rng, self.mild)
            ycbcr = rgb_to_ycbcr_i8(canvas)

        cp, bp, wp = assign_fcos_targets(p, pi)
        ch, bh, wh = assign_fcos_targets(h, hi)
        x = (ycbcr.astype(np.float32) * S_IN).transpose(2, 0, 1)
        return (
            torch.from_numpy(x),
            torch.from_numpy(cp),
            torch.from_numpy(bp),
            torch.from_numpy(wp),
            torch.from_numpy(ch),
            torch.from_numpy(bh),
            torch.from_numpy(wh),
        )


def _flatten_heads(outs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
    parts = [o.permute(0, 2, 3, 1).reshape(o.shape[0], -1, o.shape[1]) for o in outs]
    return torch.cat(parts, dim=1)  # [B, 1008, 12]


def _focal_loss(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    valid = targets >= 0.0
    if not valid.any():
        return logits.sum() * 0.0
    lv = logits[valid]
    tv = targets[valid]
    bce = F.binary_cross_entropy_with_logits(lv, tv, reduction="none")
    p = torch.sigmoid(lv)
    pt = p * tv + (1.0 - p) * (1.0 - tv)
    at = alpha * tv + (1.0 - alpha) * (1.0 - tv)
    return (at * ((1.0 - pt) ** gamma) * bce).sum()


def _giou_and_iou(pred: torch.Tensor, gt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ix0 = torch.maximum(pred[:, 0], gt[:, 0])
    iy0 = torch.maximum(pred[:, 1], gt[:, 1])
    ix1 = torch.minimum(pred[:, 2], gt[:, 2])
    iy1 = torch.minimum(pred[:, 3], gt[:, 3])
    inter = (ix1 - ix0).clamp(min=0.0) * (iy1 - iy0).clamp(min=0.0)
    ap = (pred[:, 2] - pred[:, 0]).clamp(min=1e-4) * (pred[:, 3] - pred[:, 1]).clamp(min=1e-4)
    ag = (gt[:, 2] - gt[:, 0]).clamp(min=1e-4) * (gt[:, 3] - gt[:, 1]).clamp(min=1e-4)
    union = (ap + ag - inter).clamp(min=1e-4)
    iou = inter / union
    ex0 = torch.minimum(pred[:, 0], gt[:, 0])
    ey0 = torch.minimum(pred[:, 1], gt[:, 1])
    ex1 = torch.maximum(pred[:, 2], gt[:, 2])
    ey1 = torch.maximum(pred[:, 3], gt[:, 3])
    enc = (ex1 - ex0).clamp(min=1e-4) * (ey1 - ey0).clamp(min=1e-4)
    giou = iou - (enc - union) / enc
    return giou, iou


def compute_loss(
    outs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    batch_targets,
    gx_t: torch.Tensor,
    gy_t: torch.Tensor,
    gs_t: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    cp, bp, wp, ch, bh, wh = batch_targets
    pred = _flatten_heads(outs)
    bsz = pred.shape[0]
    gx = gx_t.unsqueeze(0).expand(bsz, -1)
    gy = gy_t.unsqueeze(0).expand(bsz, -1)
    gs = gs_t.unsqueeze(0).expand(bsz, -1)

    total_cls = pred.new_tensor(0.0)
    total_reg = pred.new_tensor(0.0)
    total_iou = pred.new_tensor(0.0)

    for c_idx, i_idx, r_off, ct, bt, wt in (
        (0, 2, 4, cp, bp, wp),
        (1, 3, 8, ch, bh, wh),
    ):
        pos = ct == 1.0
        n_pos = pos.sum().clamp(min=1).float()
        total_cls = total_cls + _focal_loss(pred[:, :, c_idx], ct) / n_pos
        if pos.any():
            reg = pred[:, :, r_off : r_off + 4][pos]
            sp = gs[pos].unsqueeze(-1)
            dist = torch.exp(reg.clamp(-4.0, 3.96875)) * sp
            px = gx[pos]
            py = gy[pos]
            pbox = torch.stack(
                [px - dist[:, 0], py - dist[:, 1], px + dist[:, 2], py + dist[:, 3]],
                dim=-1,
            )
            gbox = bt[pos]
            wpos = wt[pos]
            giou, iou = _giou_and_iou(pbox, gbox)
            wsum = wpos.sum().clamp(min=1e-4)
            total_reg = total_reg + ((1.0 - giou) * wpos).sum() / wsum
            iou_tgt = iou.detach().clamp(0.0, 1.0)
            total_iou = total_iou + F.binary_cross_entropy_with_logits(
                pred[:, :, i_idx][pos], iou_tgt
            )

    loss = 1.5 * total_cls + 2.0 * total_reg + 0.75 * total_iou
    return loss, {
        "loss": float(loss.item()),
        "cls": float(total_cls.item()),
        "reg": float(total_reg.item()),
        "iou": float(total_iou.item()),
    }


def _nms_np(boxes: np.ndarray, scores: np.ndarray, thr: float = 0.45, topk: int = 50):
    if len(scores) == 0:
        return boxes, scores
    order = np.argsort(-scores)[:200]
    keep = []
    while len(order) > 0 and len(keep) < topk:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        ix = np.maximum(0.0, np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0]))
        iy = np.maximum(0.0, np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1]))
        inter = ix * iy
        ai = max(1e-6, (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1]))
        ar = np.maximum(1e-6, (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1]))
        iou = inter / (ai + ar - inter)
        order = rest[iou <= thr]
    return boxes[keep], scores[keep]


def _ap50(all_preds: list[tuple[int, float, np.ndarray]], gts_by_img: list[np.ndarray]) -> float:
    n_gt = sum(len(g) for g in gts_by_img)
    if n_gt == 0 or not all_preds:
        return 0.0
    all_preds.sort(key=lambda t: -t[1])
    matched = [np.zeros(len(g), dtype=bool) for g in gts_by_img]
    tp = np.zeros(len(all_preds), dtype=np.float64)
    fp = np.zeros(len(all_preds), dtype=np.float64)
    for k, (ii, _, pb) in enumerate(all_preds):
        gb = gts_by_img[ii]
        if len(gb) == 0:
            fp[k] = 1.0
            continue
        ix = np.maximum(0.0, np.minimum(pb[2], gb[:, 2]) - np.maximum(pb[0], gb[:, 0]))
        iy = np.maximum(0.0, np.minimum(pb[3], gb[:, 3]) - np.maximum(pb[1], gb[:, 1]))
        inter = ix * iy
        ap = max(1e-9, (pb[2] - pb[0]) * (pb[3] - pb[1]))
        ag = np.maximum(1e-9, (gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1]))
        ious = inter / (ap + ag - inter)
        j = int(ious.argmax())
        if ious[j] >= 0.5 and not matched[ii][j]:
            matched[ii][j] = True
            tp[k] = 1.0
        else:
            fp[k] = 1.0
    ctp = np.cumsum(tp)
    cfp = np.cumsum(fp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


@torch.no_grad()
def eval_samples(
    model: PersonHeadNano,
    xs_t: torch.Tensor,
    lbs: list[tuple[int, int, int, int]],
    gt_p: list[np.ndarray],
    gt_h: list[np.ndarray],
    is_neg: list[bool],
    batch_size: int = 128,
) -> dict[str, float]:
    model.eval()
    preds_p: list[tuple[int, float, np.ndarray]] = []
    preds_h: list[tuple[int, float, np.ndarray]] = []
    neg_fp_035 = 0
    neg_fp_045 = 0
    n_neg = sum(is_neg)
    for start in range(0, len(xs_t), batch_size):
        xb = xs_t[start : start + batch_size].to(memory_format=torch.channels_last)
        flat = _flatten_heads(model(xb)).cpu().numpy()
        for bi in range(flat.shape[0]):
            ii = start + bi
            nw, nh, px, py = lbs[ii]
            f = flat[bi]
            max_sc = 0.0
            for c_idx, i_idx, r_off, dst in ((0, 2, 4, preds_p), (1, 3, 8, preds_h)):
                pc = 1.0 / (1.0 + np.exp(-f[:, c_idx]))
                pi = 1.0 / (1.0 + np.exp(-f[:, i_idx]))
                sc = np.sqrt(pc * pi)
                if sc.max() > max_sc:
                    max_sc = float(sc.max())
                sel = sc >= 0.05
                if not sel.any():
                    continue
                d = np.exp(f[sel, r_off : r_off + 4]) * GRID_S[sel, None]
                x0 = np.clip((GRID_X[sel] - d[:, 0] - px) / nw, 0.0, 1.0)
                y0 = np.clip((GRID_Y[sel] - d[:, 1] - py) / nh, 0.0, 1.0)
                x1 = np.clip((GRID_X[sel] + d[:, 2] - px) / nw, 0.0, 1.0)
                y1 = np.clip((GRID_Y[sel] + d[:, 3] - py) / nh, 0.0, 1.0)
                boxes = np.stack([x0, y0, x1, y1], axis=-1)
                bk, sk = _nms_np(boxes, sc[sel], thr=0.45, topk=40)
                for b, s in zip(bk, sk):
                    dst.append((ii, float(s), b))
            if is_neg[ii]:
                if max_sc >= 0.35:
                    neg_fp_035 += 1
                if max_sc >= 0.45:
                    neg_fp_045 += 1
    app = _ap50(preds_p, gt_p)
    aph = _ap50(preds_h, gt_h)
    return {
        "ap50_person": round(app, 4),
        "ap50_head": round(aph, 4),
        "map50": round(0.5 * (app + aph), 4),
        "neg_fp_035": round(neg_fp_035 / max(1, n_neg), 4) if n_neg else 0.0,
        "neg_fp_045": round(neg_fp_045 / max(1, n_neg), 4) if n_neg else 0.0,
    }


def _pack_val_from_records(records: list[dict], img_dir: Path):
    xs, lbs, gtp, gth, neg = [], [], [], [], []
    for r in records:
        with Image.open(img_dir / r["cache_rel"]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        ycbcr, lb = letterbox_rgb_box_i8(rgb)
        xs.append((ycbcr.astype(np.float32) * S_IN).transpose(2, 0, 1))
        lbs.append(lb)
        gtp.append(np.array(r["person"], np.float32).reshape(-1, 4))
        gth.append(np.array(r["head"], np.float32).reshape(-1, 4))
        neg.append(len(r["person"]) == 0 and len(r["head"]) == 0)
    return torch.from_numpy(np.stack(xs)), lbs, gtp, gth, neg


def _pack_bench_tv(manifest_path: Path, bench_dir: Path):
    data = json.loads(manifest_path.read_text("utf-8"))
    xs, lbs, gtp, gth, neg = [], [], [], [], []
    for s in data["human_scenes"]:
        # Hard guard: NEVER load holdout scenes during training!
        if s["split"] not in ("train", "val"):
            continue
        p = bench_dir / s["image_path"]
        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        ycbcr, lb = letterbox_rgb_box_i8(rgb)
        xs.append((ycbcr.astype(np.float32) * S_IN).transpose(2, 0, 1))
        lbs.append(lb)
        pb = [b["bbox_xyxy_norm"] for b in s["boxes"] if b["category"] == "person"]
        hb = [b["bbox_xyxy_norm"] for b in s["boxes"] if b["category"] == "head"]
        gtp.append(np.array(pb, np.float32).reshape(-1, 4))
        gth.append(np.array(hb, np.float32).reshape(-1, 4))
        neg.append(False)
    assert len(xs) == 40, f"expected 40 train+val scenes, got {len(xs)}"
    return torch.from_numpy(np.stack(xs)), lbs, gtp, gth, neg


def _worker_init(_wid: int) -> None:
    cv2.setNumThreads(0)


@torch.no_grad()
def _update_ema(ema: nn.Module, src: nn.Module, decay: float) -> None:
    for ep, sp in zip(ema.parameters(), src.parameters()):
        ep.data.mul_(decay).add_(sp.data, alpha=1.0 - decay)
    for eb, sb in zip(ema.buffers(), src.buffers()):
        eb.data.copy_(sb.data)


@torch.no_grad()
def _allreduce_grads(params: list[nn.Parameter], world_size: int) -> None:
    flat = torch.cat(
        [(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params]
    )
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat.div_(world_size)
    off = 0
    for p in params:
        n = p.numel()
        p.grad = flat[off : off + n].view_as(p).clone()
        off += n


@torch.no_grad()
def _sync_float_buffers(model: nn.Module, ema: nn.Module, world_size: int) -> None:
    bufs = [b for b in model.buffers() if b.is_floating_point()]
    if not bufs:
        return
    flat = torch.cat([b.reshape(-1) for b in bufs])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat.div_(world_size)
    off = 0
    for b in bufs:
        n = b.numel()
        b.copy_(flat[off : off + n].view_as(b))
        off += n
    for eb, sb in zip(ema.buffers(), model.buffers()):
        eb.data.copy_(sb.data)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--bench-manifest", type=Path, required=True)
    ap.add_argument("--bench-tv-dir", type=Path, help="Optional dir with ONLY train+val PNGs")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--qat-epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--qat-lr", type=float, default=4e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=5)
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = rank == 0
    if world_size > 1:
        if hasattr(os, "sched_getaffinity"):
            avail = sorted(os.sched_getaffinity(0))
            if len(avail) >= world_size * args.threads:
                chunk = len(avail) // world_size
                os.sched_setaffinity(0, avail[local_rank * chunk : (local_rank + 1) * chunk])
        dist.init_process_group(backend="gloo")

    cv2.setNumThreads(0)
    torch.set_num_threads(args.threads)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Hard zero-overlap gate before touching any training sample.
    index_path = args.data_dir / "train_index.jsonl"
    bl = Blocklist.from_manifest(args.bench_manifest)
    leak_res = verify_jsonl(bl, index_path)
    if is_main:
        print(
            f"LEAKAGE GATE PASS: {leak_res['checked_records']} records, 0 overlaps "
            f"(index_sha256={leak_res['index_sha256'][:16]}...)",
            flush=True,
        )

    records = [json.loads(line) for line in index_path.read_text("utf-8").splitlines() if line.strip()]
    tr_recs = [r for r in records if r["split"] == "train"]
    va_recs = [r for r in records if r["split"] == "val"]
    img_dir = args.data_dir / "images"
    if is_main:
        print(
            f"loading dataset: train={len(tr_recs)}, internal_val={len(va_recs)}, "
            f"world_size={world_size}, global_bs={args.batch_size * world_size}",
            flush=True,
        )

    tr_ds = PersonHeadDataset(tr_recs, img_dir, augment=True, seed=args.seed, preload_bytes=True)
    val_pack = _pack_val_from_records(va_recs, img_dir) if is_main else None
    tv_pack = (
        _pack_bench_tv(args.bench_manifest, args.bench_tv_dir)
        if (is_main and args.bench_tv_dir)
        else None
    )

    model = PersonHeadNano().to(memory_format=torch.channels_last)
    params = list(model.parameters())
    ema = copy.deepcopy(model)
    n_params = sum(p.numel() for p in params)
    if is_main:
        print(f"PersonHeadNano params (incl. BN): {n_params}", flush=True)

    gx_t = torch.from_numpy(GRID_X)
    gy_t = torch.from_numpy(GRID_Y)
    gs_t = torch.from_numpy(GRID_S)

    if is_main:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    history: list[dict] = []
    best_fp32_map = -1.0
    best_fp32_path = args.out_dir / "best_fp32.pt"
    t_start = time.monotonic()

    def run_epoch(ep: int, is_qat: bool, lr_now: float) -> dict[str, float]:
        tr_ds.epoch = ep
        if is_qat:
            tr_ds.mosaic_prob = 0.0
            tr_ds.mild = True
        elif ep >= args.epochs - 15:
            tr_ds.mosaic_prob = 0.0
            tr_ds.mild = True
        else:
            tr_ds.mosaic_prob = 0.25
            tr_ds.mild = False

        for pg in opt.param_groups:
            pg["lr"] = lr_now

        gen = torch.Generator()
        gen.manual_seed(args.seed + ep * 131)
        sampler = None
        if world_size > 1:
            sampler = DistributedSampler(
                tr_ds,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=args.seed,
                drop_last=True,
            )
            sampler.set_epoch(ep)
        loader = DataLoader(
            tr_ds,
            batch_size=args.batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=args.num_workers,
            drop_last=True,
            generator=gen,
            worker_init_fn=_worker_init,
        )
        steps_per_ep = max(1, len(loader))
        model.train()
        if is_qat:
            model.set_qat(True)
        sums = {"loss": 0.0, "cls": 0.0, "reg": 0.0, "iou": 0.0}
        steps = 0
        for batch in loader:
            xb = batch[0].to(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            outs = model(xb)
            loss, stats = compute_loss(outs, batch[1:], gx_t, gy_t, gs_t)
            loss.backward()
            if world_size > 1:
                _allreduce_grads(params, world_size)
            nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            gstep = (ep - 1) * steps_per_ep + steps
            decay = 0.992 if is_qat else min(0.997, (1.0 + gstep) / (10.0 + gstep))
            _update_ema(ema, model, decay)
            for k in sums:
                sums[k] += stats[k]
            steps += 1
        if world_size > 1:
            if not is_qat:
                _sync_float_buffers(model, ema, world_size)
            vec = torch.tensor([sums["loss"], sums["cls"], sums["reg"], sums["iou"]], dtype=torch.float64)
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
            vec.div_(world_size)
            for k, v in zip(("loss", "cls", "reg", "iou"), vec.tolist()):
                sums[k] = v
        return {k: round(v / max(1, steps), 4) for k, v in sums.items()}

    # Stage 1: FP32 training.
    warmup = 5
    for ep in range(1, args.epochs + 1):
        t0 = time.monotonic()
        if ep <= warmup:
            lr_now = args.lr * (ep / warmup)
        else:
            prog = (ep - warmup) / max(1, args.epochs - warmup)
            lr_now = args.lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        stats = run_epoch(ep, False, lr_now)
        dt = time.monotonic() - t0
        if is_main:
            row: dict = {"stage": "fp32", "epoch": ep, "lr": round(lr_now, 6), "sec": round(dt, 2), **stats}
            if ep == 1 or ep % args.eval_every == 0 or ep == args.epochs:
                assert val_pack is not None
                ema.set_qat(False)
                vm = eval_samples(ema, *val_pack)
                row["val"] = vm
                if tv_pack is not None:
                    row["bench_tv"] = eval_samples(ema, *tv_pack)
                if vm["map50"] > best_fp32_map:
                    best_fp32_map = vm["map50"]
                    torch.save({"state_dict": ema.state_dict(), "epoch": ep, "val": vm}, best_fp32_path)
                print(
                    f"[fp32 {ep:03d}/{args.epochs}] {dt:5.1f}s lr={lr_now:.2e} loss={stats['loss']:.3f} "
                    f"val_p={vm['ap50_person']:.3f} val_h={vm['ap50_head']:.3f} val_m={vm['map50']:.3f} "
                    f"nfp45={vm['neg_fp_045']:.3f}"
                    + (
                        f" | tv_p={row['bench_tv']['ap50_person']:.3f} tv_h={row['bench_tv']['ap50_head']:.3f}"
                        if "bench_tv" in row
                        else ""
                    ),
                    flush=True,
                )
            else:
                print(
                    f"[fp32 {ep:03d}/{args.epochs}] {dt:5.1f}s lr={lr_now:.2e} loss={stats['loss']:.3f} "
                    f"(cls={stats['cls']:.3f} reg={stats['reg']:.3f} iou={stats['iou']:.3f})",
                    flush=True,
                )
            history.append(row)
        if world_size > 1:
            dist.barrier()

    # Stage 2: QAT fine-tuning from best FP32 EMA checkpoint.
    ckpt = torch.load(best_fp32_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.set_qat(True)
    ema = copy.deepcopy(model)
    ema.set_qat(True)
    best_qat_path = args.out_dir / "best_qat.pt"
    ptq_val = None
    ptq_tv = None
    best_qat_map = -1.0
    if is_main:
        assert val_pack is not None
        ptq_val = eval_samples(ema, *val_pack)
        ptq_tv = eval_samples(ema, *tv_pack) if tv_pack is not None else None
        print(f"[ptq  00/{args.qat_epochs}] val={ptq_val} tv={ptq_tv}", flush=True)
        best_qat_map = ptq_val["map50"]
        torch.save({"state_dict": ema.state_dict(), "epoch": 0, "val": ptq_val}, best_qat_path)
    if world_size > 1:
        dist.barrier()

    opt = torch.optim.AdamW(params, lr=args.qat_lr, weight_decay=1e-5)
    for qep in range(1, args.qat_epochs + 1):
        t0 = time.monotonic()
        prog = (qep - 1) / max(1, args.qat_epochs)
        lr_now = args.qat_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        stats = run_epoch(args.epochs + qep, True, lr_now)
        dt = time.monotonic() - t0
        if is_main:
            assert val_pack is not None
            ema.set_qat(True)
            vm = eval_samples(ema, *val_pack)
            row = {"stage": "qat", "epoch": qep, "lr": round(lr_now, 6), "sec": round(dt, 2), **stats, "val": vm}
            if tv_pack is not None:
                row["bench_tv"] = eval_samples(ema, *tv_pack)
            if vm["map50"] >= best_qat_map:
                best_qat_map = vm["map50"]
                torch.save({"state_dict": ema.state_dict(), "epoch": qep, "val": vm}, best_qat_path)
            print(
                f"[qat  {qep:02d}/{args.qat_epochs}] {dt:5.1f}s lr={lr_now:.2e} loss={stats['loss']:.3f} "
                f"val_p={vm['ap50_person']:.3f} val_h={vm['ap50_head']:.3f} val_m={vm['map50']:.3f} "
                f"nfp45={vm['neg_fp_045']:.3f}"
                + (
                    f" | tv_p={row['bench_tv']['ap50_person']:.3f} tv_h={row['bench_tv']['ap50_head']:.3f}"
                    if "bench_tv" in row
                    else ""
                ),
                flush=True,
            )
            history.append(row)
        if world_size > 1:
            dist.barrier()

    if is_main:
        log = {
            "seed": args.seed,
            "torch_version": torch.__version__,
            "world_size": world_size,
            "epochs": args.epochs,
            "qat_epochs": args.qat_epochs,
            "batch_size_per_rank": args.batch_size,
            "global_batch_size": args.batch_size * world_size,
            "lr": args.lr,
            "qat_lr": args.qat_lr,
            "weight_decay": args.weight_decay,
            "threads_per_rank": args.threads,
            "num_workers_per_rank": args.num_workers,
            "params_incl_bn": n_params,
            "train_count": len(tr_recs),
            "internal_val_count": len(va_recs),
            "train_index_sha256": leak_res["index_sha256"],
            "bench_manifest_sha256": bl.manifest_sha256,
            "total_wall_sec": round(time.monotonic() - t_start, 2),
            "best_fp32_map50": best_fp32_map,
            "ptq_val": ptq_val,
            "ptq_bench_tv": ptq_tv,
            "best_qat_map50": best_qat_map,
            "history": history,
        }
        (args.out_dir / "training_log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
        print(f"TRAIN DONE in {log['total_wall_sec']:.1f}s: best_fp32={best_fp32_map:.4f}, best_qat={best_qat_map:.4f}", flush=True)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
