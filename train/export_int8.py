#!/usr/bin/env python3
"""Export a trained PersonHead-Nano checkpoint to a deterministic `GRPHQ7` v1 `.q7` file.

Also provides a pure-NumPy integer-only reference forward pass matching ARMv7-A
`VQRDMULH.S32` + `VQRSHL.S32` + `VQADD.S32` + saturating narrow to `i8`, and
writes a compact JSON metadata file with the pinned `.q7` SHA-256, IEEE CRC-32,
LUT SHA-256, and golden INT8 head digests. Self-trained `.q7` artifacts (e.g.
`af/vision/weights/person_head_nano_v1.q7`, pinned by companion
`af/vision/weights/weights_meta.json`) are loaded at runtime by
`gr_af_vision::weights::OwnedPersonHeadWeights::load_from_q7_bytes`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import zlib
from pathlib import Path

import numpy as np
import torch

from model import (
    HEAD_SCALES,
    INPUT_H,
    INPUT_W,
    Q7_MAX,
    Q7_MIN,
    S_IN,
    S_LIN6,
    S_LOGIT,
    S_REG,
    S_RELU6,
    ZP_IN,
    ZP_LIN6,
    ZP_RELU6,
    PersonHeadNano,
)

I32_MIN = -(1 << 31)
I32_MAX = (1 << 31) - 1
MAX_WEIGHT_BYTES = 120 * 1024


def quantize_multiplier(real_m: float) -> tuple[int, int]:
    """Decompose real_m >= 0 into (mult in [0, i32::MAX], shift in [-31, 15]).

    Matches `vqrshl_s32(vqrdmulh_s32(acc, mult), shift)` where negative `shift`
    is a rounding right shift and positive `shift` is a saturating left shift.
    """
    if real_m <= 0.0:
        return 0, 0
    mant, exp = math.frexp(real_m)  # real_m = mant * 2^exp, mant in [0.5, 1.0)
    q = int(round(mant * (1 << 31)))
    if q == (1 << 31):
        q //= 2
        exp += 1
    if exp < -31:
        return 0, 0
    if exp > 15:
        raise ValueError(f"requant multiplier {real_m} exceeds shift=15 (exp={exp})")
    assert 0 <= q <= I32_MAX
    return q, exp


def pack_dw_weights(w_q: np.ndarray) -> np.ndarray:
    """[C, 1, 3, 3] -> [C/8, 9, 8] flattened (CHW8)."""
    c = w_q.shape[0]
    assert c % 8 == 0 and w_q.shape[1:] == (1, 3, 3)
    return w_q.reshape(c // 8, 8, 9).transpose(0, 2, 1).reshape(-1).astype(np.int8)


def pack_pw_weights(w_q: np.ndarray) -> np.ndarray:
    """[C_out, C_in] -> [C_out/4, C_in/K, 4, K] where K=32 if C_in%32==0 else 16."""
    co, ci = w_q.shape
    assert co % 4 == 0 and (ci % 32 == 0 or ci == 16), (co, ci)
    k = 32 if ci % 32 == 0 else 16
    return (
        w_q.reshape(co // 4, 4, ci // k, k)
        .transpose(0, 2, 1, 3)
        .reshape(-1)
        .astype(np.int8)
    )


def pack_stem_weights(w_q: np.ndarray) -> np.ndarray:
    """[16, 3, 3, 3] (O, C, kH, kW) -> NHWC-ordered 27 padded to 32 -> [4, 1, 4, 32]."""
    co, ci, kh, kw = w_q.shape
    assert (co, ci, kh, kw) == (16, 3, 3, 3)
    hwc = w_q.transpose(0, 2, 3, 1).reshape(co, 27)
    padded = np.zeros((co, 32), dtype=np.int8)
    padded[:, :27] = hwc
    return pack_pw_weights(padded)


def quantize_conv_layer(
    name: str,
    kind: str,
    w_f: np.ndarray,
    b_f: np.ndarray,
    s_in: float,
    zp_in: int,
    s_out: float | tuple[float, ...],
    zp_out: int,
) -> dict:
    co = w_f.shape[0]
    fan_in = int(np.prod(w_f.shape[1:]))
    s_outs = (s_out,) * co if isinstance(s_out, float) else s_out
    assert len(s_outs) == co

    w_q = np.zeros_like(w_f, dtype=np.int8)
    bias_q = np.zeros(co, dtype=np.int32)
    mult = np.zeros(co, dtype=np.int32)
    shift = np.zeros(co, dtype=np.int8)
    max_m = 0.0
    max_acc_bound = 0

    for oc in range(co):
        wc = w_f[oc].astype(np.float64)
        bc = float(b_f[oc])
        amax = float(np.max(np.abs(wc)))
        # Floor s_w so bias_q stays comfortably inside i32 even on near-dead channels.
        min_sw_bias = abs(bc) / (s_in * 5.0e8)
        s_w = max(amax / float(Q7_MAX), 1e-5, min_sw_bias)
        qc = np.clip(np.rint(wc / s_w), Q7_MIN, Q7_MAX).astype(np.int8)
        w_q[oc] = qc
        # Fold input zero-point: sum(w * (q_a - zp_in)) = sum(w * q_a) - zp_in * sum(w).
        w_sum = int(qc.astype(np.int64).sum())
        bq = int(round(bc / (s_in * s_w))) - int(zp_in) * w_sum
        # Worst-case i32 accumulator bound for extremal q_a in [-128, 127].
        worst_mac = 128 * Q7_MAX * fan_in
        bound = abs(bq) + worst_mac
        if bound > I32_MAX:
            raise ValueError(
                f"{name}[{oc}] accumulator bound {bound} overflows i32 (bq={bq})"
            )
        max_acc_bound = max(max_acc_bound, bound)
        bias_q[oc] = bq

        real_m = (s_in * s_w) / float(s_outs[oc])
        max_m = max(max_m, real_m)
        m_q, sh = quantize_multiplier(real_m)
        mult[oc] = m_q
        shift[oc] = sh

    if kind == "stem":
        packed = pack_stem_weights(w_q)
    elif kind == "dw":
        packed = pack_dw_weights(w_q)
    elif kind == "pw":
        packed = pack_pw_weights(w_q.reshape(co, -1))
    else:
        raise ValueError(f"unknown kind {kind}")

    assert int(packed.min()) >= Q7_MIN and int(packed.max()) <= Q7_MAX
    return {
        "name": name,
        "kind": kind,
        "c_out": co,
        "fan_in": fan_in,
        "zp_in": zp_in,
        "zp_out": zp_out,
        "w_q_raw": w_q,
        "w_packed": packed,
        "bias": bias_q,
        "mult": mult,
        "shift": shift,
        "max_real_m": max_m,
        "max_acc_bound": max_acc_bound,
    }


def extract_layers(model: PersonHeadNano) -> list[dict]:
    model.eval()
    layers: list[dict] = []

    def add_cbn(name: str, kind: str, mod, s_in: float, zp_in: int) -> None:
        with torch.no_grad():
            wf, bf = mod.folded_wb()
        s_out = S_RELU6 if mod.act == "relu6" else S_LIN6
        zp_out = ZP_RELU6 if mod.act == "relu6" else ZP_LIN6
        layers.append(
            quantize_conv_layer(
                name, kind, wf.cpu().numpy(), bf.cpu().numpy(), s_in, zp_in, s_out, zp_out
            )
        )

    def add_ds(prefix: str, mod) -> None:
        add_cbn(f"{prefix}_dw", "dw", mod.dw, S_RELU6, ZP_RELU6)
        add_cbn(f"{prefix}_pw", "pw", mod.pw, S_RELU6, ZP_RELU6)

    def add_head(name: str, mod) -> None:
        with torch.no_grad():
            wf = mod.conv.weight.cpu().numpy()
            bf = mod.conv.bias.cpu().numpy()
        layers.append(
            quantize_conv_layer(name, "pw", wf, bf, S_RELU6, ZP_RELU6, HEAD_SCALES, 0)
        )

    add_cbn("stem", "stem", model.stem, S_IN, ZP_IN)
    add_ds("s2_0", model.s2_0)
    add_ds("s2_1", model.s2_1)
    add_cbn("lat_p2", "pw", model.lat_p2, S_RELU6, ZP_RELU6)
    add_ds("s3_0", model.s3_0)
    add_ds("s3_1", model.s3_1)
    add_cbn("lat_p3", "pw", model.lat_p3, S_RELU6, ZP_RELU6)
    add_ds("s4_0", model.s4_0)
    add_ds("s4_1", model.s4_1)
    add_ds("s4_2", model.s4_2)
    add_ds("s4_3", model.s4_3)
    add_cbn("lat_p4", "pw", model.lat_p4, S_RELU6, ZP_RELU6)
    add_ds("s5_0", model.s5_0)
    add_ds("s5_1", model.s5_1)
    add_cbn("lat_p5", "pw", model.lat_p5, S_RELU6, ZP_RELU6)
    add_ds("fpn4", model.fpn4)
    add_ds("fpn3", model.fpn3)
    add_cbn("up_p2", "pw", model.up_p2, S_RELU6, ZP_RELU6)
    add_ds("fpn2", model.fpn2)
    add_head("head_p2", model.head_p2)
    add_head("head_p3", model.head_p3)
    add_head("head_p4", model.head_p4)
    return layers


def build_luts() -> tuple[list[int], list[int]]:
    sig_lut: list[int] = []
    exp_lut: list[int] = []
    for q in range(-128, 128):
        z = q * S_LOGIT
        s = 1.0 / (1.0 + math.exp(-z))
        sig_lut.append(max(0, min(65535, int(round(s * 65535.0)))))
        e = math.exp(q * S_REG)
        ev = int(round(e * 1024.0))
        assert 0 <= ev <= 65535, (q, ev)
        exp_lut.append(ev)
    return sig_lut, exp_lut


def _requant_np(acc: np.ndarray, mult: np.ndarray, shift: np.ndarray, zp_out: int) -> np.ndarray:
    a = acc.astype(np.int64)
    m = mult.astype(np.int64)
    prod = (a * m + (1 << 30)) >> 31
    ovf = (a == I32_MIN) & (m == I32_MIN)
    scaled = np.where(ovf, I32_MAX, prod).astype(np.int64)
    sh = shift.astype(np.int64)
    out = np.empty_like(scaled)
    for c in range(scaled.shape[-1]):
        sc = int(sh[c])
        col = scaled[..., c]
        if sc == 0:
            out[..., c] = col
        elif sc < 0:
            r = -sc
            out[..., c] = (col + (1 << (r - 1))) >> r
        else:
            out[..., c] = np.clip(col << sc, I32_MIN, I32_MAX)
    out = np.clip(out + int(zp_out), -128, 127)
    return out.astype(np.int8)


def _conv_nhwc_np(x: np.ndarray, layer: dict, stride: int = 1) -> np.ndarray:
    h, w, ci = x.shape
    kind = layer["kind"]
    wq = layer["w_q_raw"].astype(np.int32)
    if kind == "pw":
        wm = wq.reshape(layer["c_out"], ci).T
        acc = x.astype(np.int32) @ wm + layer["bias"]
    elif kind == "dw":
        pad = np.pad(x, ((1, 1), (1, 1), (0, 0)), constant_values=layer["zp_in"]).astype(np.int32)
        ho, wo = h // stride, w // stride
        acc = np.broadcast_to(layer["bias"], (ho, wo, ci)).copy()
        for ky in range(3):
            for kx in range(3):
                acc += pad[ky : ky + ho * stride : stride, kx : kx + wo * stride : stride, :] * wq[:, 0, ky, kx]
    elif kind == "stem":
        pad = np.pad(x, ((1, 1), (1, 1), (0, 0)), constant_values=0).astype(np.int32)
        ho, wo = h // stride, w // stride
        acc = np.broadcast_to(layer["bias"], (ho, wo, layer["c_out"])).copy()
        for ky in range(3):
            for kx in range(3):
                patch = pad[ky : ky + ho * stride : stride, kx : kx + wo * stride : stride, :]
                acc += patch @ wq[:, :, ky, kx].T
    else:
        raise ValueError(kind)
    return _requant_np(acc, layer["mult"], layer["shift"], layer["zp_out"])


def _add_lin6_np(base: np.ndarray, delta: np.ndarray) -> np.ndarray:
    return np.clip(base.astype(np.int16) + 2 * delta.astype(np.int16), -128, 127).astype(np.int8)


def _up2_np(x: np.ndarray) -> np.ndarray:
    return x.repeat(2, axis=0).repeat(2, axis=1)


def forward_int8_np(
    ycbcr_i8: np.ndarray, layers: list[dict]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact integer-only reference forward pass matching Rust scalar & ARMv7 NEON."""
    assert ycbcr_i8.shape == (INPUT_H, INPUT_W, 3) and ycbcr_i8.dtype == np.int8
    lm = {l["name"]: l for l in layers}

    def ds(x: np.ndarray, p: str, stride: int = 1, res: bool = False) -> np.ndarray:
        h = _conv_nhwc_np(x, lm[f"{p}_dw"], stride=stride)
        h = _conv_nhwc_np(h, lm[f"{p}_pw"], stride=1)
        return _add_lin6_np(x, h) if res else h

    h = _conv_nhwc_np(ycbcr_i8, lm["stem"], stride=2)
    p2 = ds(ds(h, "s2_0", 2, False), "s2_1", 1, True)
    l2 = _conv_nhwc_np(p2, lm["lat_p2"])
    p3 = ds(ds(p2, "s3_0", 2, False), "s3_1", 1, True)
    l3 = _conv_nhwc_np(p3, lm["lat_p3"])
    p4 = ds(p3, "s4_0", 2, False)
    p4 = ds(p4, "s4_1", 1, True)
    p4 = ds(p4, "s4_2", 1, True)
    p4 = ds(p4, "s4_3", 1, True)
    l4 = _conv_nhwc_np(p4, lm["lat_p4"])
    p5 = ds(ds(p4, "s5_0", 2, False), "s5_1", 1, True)
    f5 = _conv_nhwc_np(p5, lm["lat_p5"])
    f4 = ds(_add_lin6_np(_up2_np(f5), l4), "fpn4", 1, False)
    f3 = ds(_add_lin6_np(_up2_np(f4), l3), "fpn3", 1, False)
    u2 = _conv_nhwc_np(f3, lm["up_p2"])
    f2 = ds(_add_lin6_np(_up2_np(u2), l2), "fpn2", 1, False)
    return (
        _conv_nhwc_np(f2, lm["head_p2"]),
        _conv_nhwc_np(f3, lm["head_p3"]),
        _conv_nhwc_np(f4, lm["head_p4"]),
    )


Q7_MAGIC = b"GRPHQ7\x00\x01"
Q7_FORMAT_VERSION = 1
Q7_ARCH_ID = 0x0080_0060
Q7_LAYER_ORDER = (
    "stem",
    "s2_0_dw", "s2_0_pw",
    "s2_1_dw", "s2_1_pw",
    "lat_p2",
    "s3_0_dw", "s3_0_pw",
    "s3_1_dw", "s3_1_pw",
    "lat_p3",
    "s4_0_dw", "s4_0_pw",
    "s4_1_dw", "s4_1_pw",
    "s4_2_dw", "s4_2_pw",
    "s4_3_dw", "s4_3_pw",
    "lat_p4",
    "s5_0_dw", "s5_0_pw",
    "s5_1_dw", "s5_1_pw",
    "lat_p5",
    "fpn4_dw", "fpn4_pw",
    "fpn3_dw", "fpn3_pw",
    "up_p2",
    "fpn2_dw", "fpn2_pw",
    "head_p2", "head_p3", "head_p4",
)


def emit_q7_weights(
    layers: list[dict],
    out_q7: Path,
    meta_out: Path,
    training_info: dict | None = None,
) -> dict:
    by_name = {l["name"]: l for l in layers}
    if set(by_name) != set(Q7_LAYER_ORDER):
        raise SystemExit(f"FAIL: layer set mismatch vs Q7_LAYER_ORDER: {sorted(by_name)}")
    ordered = [by_name[n] for n in Q7_LAYER_ORDER]

    sig_lut, exp_lut = build_luts()
    lut_raw = struct.pack(f"<{len(sig_lut)}H", *sig_lut) + struct.pack(f"<{len(exp_lut)}H", *exp_lut)
    luts_sha = hashlib.sha256(lut_raw).hexdigest()

    w_buf = bytearray()
    b_buf = bytearray()
    m_buf = bytearray()
    s_buf = bytearray()
    z_buf = bytearray()
    total_ch = 0
    for l in ordered:
        w_buf.extend(l["w_packed"].astype(np.int8).tobytes())
        b_buf.extend(l["bias"].astype("<i4").tobytes())
        m_buf.extend(l["mult"].astype("<i4").tobytes())
        s_buf.extend(l["shift"].astype(np.int8).tobytes())
        z_buf.extend(struct.pack("<b", int(l["zp_out"])))
        total_ch += int(l["c_out"])
    z_buf.append(0)  # reserved zero padding byte

    w_bytes = len(w_buf)
    b_bytes = len(b_buf)
    m_bytes = len(m_buf)
    s_bytes = len(s_buf)
    lut_bytes = len(lut_raw)
    total_bytes = w_bytes + b_bytes + m_bytes + s_bytes
    total_with_luts = total_bytes + lut_bytes

    payload = bytes(w_buf + b_buf + m_buf + s_buf + z_buf)
    crc32 = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(
        "<8sIIIIII",
        Q7_MAGIC,
        Q7_FORMAT_VERSION,
        Q7_ARCH_ID,
        len(ordered),
        w_bytes,
        total_ch,
        crc32,
    )
    q7_blob = header + payload
    if len(q7_blob) + lut_bytes > MAX_WEIGHT_BYTES:
        raise SystemExit(
            f"FAIL: .q7+LUTs {len(q7_blob) + lut_bytes} B > {MAX_WEIGHT_BYTES} B"
        )
    weights_sha = hashlib.sha256(q7_blob).hexdigest()

    out_q7.parent.mkdir(parents=True, exist_ok=True)
    out_q7.write_bytes(q7_blob)

    # Golden deterministic synthetic input digest (Python NumPy INT8 ref vs Rust).
    golden_digests = {}
    for label, arr in (
        ("all_zero", np.zeros((INPUT_H, INPUT_W, 3), dtype=np.int8)),
        ("all_neg128", np.full((INPUT_H, INPUT_W, 3), -128, dtype=np.int8)),
        ("all_pos127", np.full((INPUT_H, INPUT_W, 3), 127, dtype=np.int8)),
        (
            "ramp",
            (
                (np.arange(INPUT_H * INPUT_W * 3, dtype=np.int64) * 37 + 13) % 256
                - 128
            )
            .astype(np.int8)
            .reshape(INPUT_H, INPUT_W, 3),
        ),
    ):
        o2, o3, o4 = forward_int8_np(arr, ordered)
        gh = hashlib.sha256()
        gh.update(o2.tobytes())
        gh.update(o3.tobytes())
        gh.update(o4.tobytes())
        golden_digests[label] = gh.hexdigest()

    meta = {
        "format": "GRPHQ7",
        "format_version": Q7_FORMAT_VERSION,
        "arch_id": f"0x{Q7_ARCH_ID:08x}",
        "artifact_name": out_q7.name,
        "q7_file_bytes": len(q7_blob),
        "payload_crc32": f"0x{crc32:08x}",
        "weights_sha256": weights_sha,
        "luts_sha256": luts_sha,
        "weight_q7_bytes": w_bytes,
        "bias_i32_bytes": b_bytes,
        "mult_i32_bytes": m_bytes,
        "shift_i8_bytes": s_bytes,
        "lut_bytes": lut_bytes,
        "total_param_bytes": total_bytes,
        "total_param_and_lut_bytes": total_with_luts,
        "budget_bytes": MAX_WEIGHT_BYTES,
        "max_real_multiplier": max(l["max_real_m"] for l in ordered),
        "min_shift": int(min(int(l["shift"].min()) for l in ordered)),
        "max_shift": int(max(int(l["shift"].max()) for l in ordered)),
        "max_i32_acc_bound": max(l["max_acc_bound"] for l in ordered),
        "i32_max": I32_MAX,
        "python_int8_golden_head_sha256": golden_digests,
        **({"training": training_info} if training_info is not None else {}),
        "layers": [
            {
                "name": l["name"],
                "kind": l["kind"],
                "c_out": l["c_out"],
                "w_bytes": int(l["w_packed"].nbytes),
                "zp_out": int(l["zp_out"]),
                "max_real_m": round(l["max_real_m"], 6),
                "shift_range": [int(l["shift"].min()), int(l["shift"].max())],
                "max_acc_bound": l["max_acc_bound"],
            }
            for l in ordered
        ],
    }
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, help="PyTorch .pt state dict (omit for --random-init)")
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-q7", type=Path, required=True, help="Output .q7 path")
    ap.add_argument("--meta-out", type=Path, required=True)
    ap.add_argument("--training-log", type=Path, help="Optional training_log.json to embed config/seed")
    ap.add_argument("--leakage-report", type=Path, help="Optional leakage_report.json to embed license/provenance")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    model = PersonHeadNano()
    ckpt_meta: dict = {}
    if args.random_init:
        pass
    elif args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state = ckpt["state_dict"]
            ckpt_meta = {
                "checkpoint_name": args.checkpoint.name,
                "checkpoint_epoch": ckpt.get("epoch"),
                "checkpoint_val": ckpt.get("val"),
            }
        else:
            state = ckpt
            ckpt_meta = {"checkpoint_name": args.checkpoint.name}
        model.load_state_dict(state, strict=True)
    else:
        raise SystemExit("supply --checkpoint or --random-init")

    training_info: dict | None = None
    if args.training_log is not None or args.leakage_report is not None:
        training_info = {
            "origin": "self-trained from scratch (zero pretrained weights, zero GPL code/weights)",
            "weights_license": "follows repository license (unset pending owner confirmation)",
            **ckpt_meta,
        }
        if args.training_log is not None:
            tlog = json.loads(args.training_log.read_text("utf-8"))
            training_info["config"] = {
                k: tlog[k]
                for k in (
                    "seed", "torch_version", "world_size", "epochs", "qat_epochs",
                    "batch_size_per_rank", "global_batch_size", "lr", "qat_lr",
                    "weight_decay", "params_incl_bn", "train_count",
                    "internal_val_count", "train_index_sha256",
                    "bench_manifest_sha256", "best_fp32_map50", "best_qat_map50",
                )
                if k in tlog
            }
        if args.leakage_report is not None:
            lrep = json.loads(args.leakage_report.read_text("utf-8"))
            training_info["provenance"] = {
                "checked_records": lrep["tsv_check"]["checked_records"],
                "overlaps_with_bench": lrep["tsv_check"]["overlaps"],
                "by_dataset": lrep["tsv_check"]["by_dataset"],
                "by_image_license": lrep["tsv_check"]["by_license"],
                "annotations_license": "CC-BY-4.0 (COCO 2017 & Open Images V6)",
                "provenance_shards_concat_sha256": lrep["tsv_check"]["shards_concat_sha256"],
                "split_lock_sha256": lrep["blocklist"]["split_lock_sha256"],
            }

    layers = extract_layers(model)
    meta = emit_q7_weights(layers, args.out_q7, args.meta_out, training_info=training_info)
    print(
        f"EXPORT OK: {args.out_q7.name} ({meta['q7_file_bytes']} B) "
        f"sha256={meta['weights_sha256'][:16]}... crc32={meta['payload_crc32']} "
        f"params={meta['total_param_bytes']} B +LUTs={meta['total_param_and_lut_bytes']} B "
        f"({meta['total_param_and_lut_bytes']/1024:.2f} KiB) "
        f"shift=[{meta['min_shift']},{meta['max_shift']}] max_acc={meta['max_i32_acc_bound']}"
    )


if __name__ == "__main__":
    main()
