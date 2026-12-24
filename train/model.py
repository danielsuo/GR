"""PersonHead-Nano (E3) PyTorch definition with exact q7x8 QAT fake-quantization.

Architecture (128x96x3 BT.601 YCbCr i8 input, 8.27 MMAC, ~107 KiB quantized):
  - stem:   Conv3x3(3->16, s=2, pad=1) + BN + ReLU6           [48x64x16]
  - s2_0:   DSConv(16->32, s=2)                               [24x32x32]
  - s2_1:   DSConvRes(32->32, s=1)                            [24x32x32] -> lat_p2(16, Lin6)
  - s3_0:   DSConv(32->64, s=2)                               [12x16x64]
  - s3_1:   DSConvRes(64->64, s=1)                            [12x16x64] -> lat_p3(32, Lin6)
  - s4_0:   DSConv(64->96, s=2)                               [6x8x96]
  - s4_1..3: 3x DSConvRes(96->96, s=1)                        [6x8x96]   -> lat_p4(32, Lin6)
  - s5_0:   DSConv(96->128, s=2)                              [3x4x128]
  - s5_1:   DSConvRes(128->128, s=1)                          [3x4x128]  -> lat_p5(32, ReLU6)
  - fpn4:   ReLU6(Up2x(lat_p5) + lat_p4) -> DSConv(32->32)    [6x8x32]   -> head_p4(12)
  - fpn3:   ReLU6(Up2x(fpn4) + lat_p3)   -> DSConv(32->32)    [12x16x32] -> head_p3(12)
  - up_p2:  PW(32->16) + BN + ReLU6                           [12x16x16]
  - fpn2:   ReLU6(Up2x(up_p2) + lat_p2)  -> DSConv(16->16)    [24x32x16] -> head_p2(12)

Head channels (12 per cell, zero-point 0):
  0: cls_person, 1: cls_head, 2: iou_person, 3: iou_head   (scale 1/16, [-8, +7.9375])
  4..7:  person log(l, t, r, b / stride)                   (scale 1/32, [-4, +3.96875])
  8..11: head   log(l, t, r, b / stride)                   (scale 1/32, [-4, +3.96875])
"""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_W = 128
INPUT_H = 96
STRIDES = (4, 8, 16)
HEAD_CH = 12

Q7_MIN = -63
Q7_MAX = 63

S_IN = 1.0 / 128.0
ZP_IN = 0

S_RELU6 = 6.0 / 255.0
ZP_RELU6 = -128

S_LIN6 = 12.0 / 255.0
ZP_LIN6 = 0
LIN6_MIN = -128.0 * S_LIN6
LIN6_MAX = 127.0 * S_LIN6

S_LOGIT = 1.0 / 16.0
S_REG = 1.0 / 32.0
HEAD_SCALES = (S_LOGIT,) * 4 + (S_REG,) * 8


def rgb_to_ycbcr_i8(rgb: np.ndarray) -> np.ndarray:
    """Exact integer BT.601 full-range sRGB u8 [H,W,3] -> YCbCr i8 [H,W,3]."""
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    y = (77 * r + 150 * g + 29 * b + 128) >> 8
    cb = ((-43 * r - 85 * g + 128 * b + 128) >> 8) + 128
    cr = ((128 * r - 107 * g - 21 * b + 128) >> 8) + 128
    out = np.empty(rgb.shape, dtype=np.int8)
    out[..., 0] = (np.clip(y, 0, 255) - 128).astype(np.int8)
    out[..., 1] = (np.clip(cb, 0, 255) - 128).astype(np.int8)
    out[..., 2] = (np.clip(cr, 0, 255) - 128).astype(np.int8)
    return out


def letterbox_rgb_box_i8(rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Deterministic integer box-average letterbox to 128x96 YCbCr i8.

    Matches `gr_af_vision::preprocess::letterbox_rgb_to_ycbcr_i8` bit-for-bit.
    Returns (ycbcr_i8 [96, 128, 3], (nw, nh, pad_x, pad_y)).
    """
    sh, sw, _ = rgb.shape
    if sw * INPUT_H >= sh * INPUT_W:
        nw = INPUT_W
        nh = max(1, min(INPUT_H, (sh * INPUT_W + sw // 2) // sw))
    else:
        nh = INPUT_H
        nw = max(1, min(INPUT_W, (sw * INPUT_H + sh // 2) // sh))
    pad_x = (INPUT_W - nw) // 2
    pad_y = (INPUT_H - nh) // 2

    canvas = np.full((INPUT_H, INPUT_W, 3), 128, dtype=np.uint8)
    # Fast prefix-sum exact integer box average over [y0, y1) x [x0, x1).
    cs = np.zeros((sh + 1, sw + 1, 3), dtype=np.int64)
    cs[1:, 1:, :] = rgb.astype(np.int64).cumsum(axis=0).cumsum(axis=1)
    ys = np.arange(nh, dtype=np.int64)
    xs = np.arange(nw, dtype=np.int64)
    y0 = (ys * sh) // nh
    y1 = np.minimum(sh, np.maximum(y0 + 1, ((ys + 1) * sh + nh - 1) // nh))
    x0 = (xs * sw) // nw
    x1 = np.minimum(sw, np.maximum(x0 + 1, ((xs + 1) * sw + nw - 1) // nw))

    s = (
        cs[y1[:, None], x1[None, :]]
        - cs[y0[:, None], x1[None, :]]
        - cs[y1[:, None], x0[None, :]]
        + cs[y0[:, None], x0[None, :]]
    )
    cnt = ((y1 - y0)[:, None] * (x1 - x0)[None, :])[:, :, None]
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = ((s + (cnt // 2)) // cnt).astype(
        np.uint8
    )
    return rgb_to_ycbcr_i8(canvas), (nw, nh, pad_x, pad_y)


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def fake_quant_q7_per_channel(w: torch.Tensor) -> torch.Tensor:
    amax = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True)
    scale = torch.clamp(amax / float(Q7_MAX), min=1e-5)
    q = torch.clamp(_ste_round(w / scale), float(Q7_MIN), float(Q7_MAX))
    return q * scale


def fake_quant_relu6(x: torch.Tensor, qat: bool) -> torch.Tensor:
    x = torch.clamp(x, 0.0, 6.0)
    if not qat:
        return x
    q = torch.clamp(_ste_round(x / S_RELU6) + ZP_RELU6, -128.0, 127.0)
    return (q - ZP_RELU6) * S_RELU6


def fake_quant_lin6(x: torch.Tensor, qat: bool) -> torch.Tensor:
    x = torch.clamp(x, LIN6_MIN, LIN6_MAX)
    if not qat:
        return x
    q = torch.clamp(_ste_round(x / S_LIN6), -128.0, 127.0)
    return q * S_LIN6


def fake_quant_head(x: torch.Tensor, qat: bool) -> torch.Tensor:
    logits = torch.clamp(x[:, :4], -128.0 * S_LOGIT, 127.0 * S_LOGIT)
    regs = torch.clamp(x[:, 4:], -128.0 * S_REG, 127.0 * S_REG)
    if qat:
        logits = torch.clamp(_ste_round(logits / S_LOGIT), -128.0, 127.0) * S_LOGIT
        regs = torch.clamp(_ste_round(regs / S_REG), -128.0, 127.0) * S_REG
    return torch.cat([logits, regs], dim=1)


class ConvBNAct(nn.Module):
    def __init__(
        self,
        c_in: int,
        c_out: int,
        kernel_size: int,
        stride: int = 1,
        groups: int = 1,
        act: str = "relu6",
    ) -> None:
        super().__init__()
        assert act in ("relu6", "lin6")
        pad = kernel_size // 2
        self.conv = nn.Conv2d(
            c_in, c_out, kernel_size, stride=stride, padding=pad, groups=groups, bias=False
        )
        self.bn = nn.BatchNorm2d(c_out, eps=1e-3, momentum=0.05)
        self.act = act
        self.qat = False

    def folded_wb(self) -> tuple[torch.Tensor, torch.Tensor]:
        inv_std = torch.rsqrt(self.bn.running_var + self.bn.eps)
        factor = self.bn.weight * inv_std
        w_f = self.conv.weight * factor.view(-1, 1, 1, 1)
        b_f = self.bn.bias - self.bn.running_mean * factor
        return w_f, b_f

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat:
            # During QAT, BN running stats are frozen and folded weights are
            # fake-quantized to symmetric q7 [-63, 63] per output channel.
            w_f, b_f = self.folded_wb()
            w_q = fake_quant_q7_per_channel(w_f)
            y = F.conv2d(
                x,
                w_q,
                b_f,
                stride=self.conv.stride,
                padding=self.conv.padding,
                groups=self.conv.groups,
            )
        else:
            y = self.bn(self.conv(x))
        if self.act == "relu6":
            return fake_quant_relu6(y, self.qat)
        return fake_quant_lin6(y, self.qat)


class HeadConv(nn.Module):
    def __init__(self, c_in: int, c_out: int = HEAD_CH) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 1, bias=True)
        self.qat = False
        nn.init.normal_(self.conv.weight, std=0.01)
        nn.init.zeros_(self.conv.bias)
        with torch.no_grad():
            prior_b = -math.log((1.0 - 0.01) / 0.01)
            self.conv.bias[0] = prior_b
            self.conv.bias[1] = prior_b
            self.conv.bias[2] = 0.0
            self.conv.bias[3] = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat:
            w_q = fake_quant_q7_per_channel(self.conv.weight)
            y = F.conv2d(x, w_q, self.conv.bias)
        else:
            y = self.conv(x)
        return fake_quant_head(y, self.qat)


class DSConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1, residual: bool = False) -> None:
        super().__init__()
        if residual:
            assert c_in == c_out and stride == 1
        self.residual = residual
        self.dw = ConvBNAct(c_in, c_in, 3, stride=stride, groups=c_in, act="relu6")
        self.pw = ConvBNAct(c_in, c_out, 1, stride=1, groups=1, act="lin6" if residual else "relu6")
        self.qat = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw(self.dw(x))
        if self.residual:
            return fake_quant_relu6(x + h, self.qat)
        return h


class PersonHeadNano(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qat = False
        self.stem = ConvBNAct(3, 16, 3, stride=2, act="relu6")

        self.s2_0 = DSConv(16, 32, stride=2, residual=False)
        self.s2_1 = DSConv(32, 32, stride=1, residual=True)
        self.lat_p2 = ConvBNAct(32, 16, 1, act="lin6")

        self.s3_0 = DSConv(32, 64, stride=2, residual=False)
        self.s3_1 = DSConv(64, 64, stride=1, residual=True)
        self.lat_p3 = ConvBNAct(64, 32, 1, act="lin6")

        self.s4_0 = DSConv(64, 96, stride=2, residual=False)
        self.s4_1 = DSConv(96, 96, stride=1, residual=True)
        self.s4_2 = DSConv(96, 96, stride=1, residual=True)
        self.s4_3 = DSConv(96, 96, stride=1, residual=True)
        self.lat_p4 = ConvBNAct(96, 32, 1, act="lin6")

        self.s5_0 = DSConv(96, 128, stride=2, residual=False)
        self.s5_1 = DSConv(128, 128, stride=1, residual=True)
        self.lat_p5 = ConvBNAct(128, 32, 1, act="relu6")

        self.fpn4 = DSConv(32, 32, stride=1, residual=False)
        self.fpn3 = DSConv(32, 32, stride=1, residual=False)
        self.up_p2 = ConvBNAct(32, 16, 1, act="relu6")
        self.fpn2 = DSConv(16, 16, stride=1, residual=False)

        self.head_p2 = HeadConv(16, HEAD_CH)
        self.head_p3 = HeadConv(32, HEAD_CH)
        self.head_p4 = HeadConv(32, HEAD_CH)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, ConvBNAct):
                nn.init.kaiming_normal_(m.conv.weight, mode="fan_out", nonlinearity="relu")
                nn.init.ones_(m.bn.weight)
                nn.init.zeros_(m.bn.bias)

    def set_qat(self, enabled: bool) -> None:
        self.qat = enabled
        for m in self.modules():
            if isinstance(m, (ConvBNAct, HeadConv, DSConv)):
                m.qat = enabled
            if enabled and isinstance(m, nn.BatchNorm2d):
                m.eval()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        p2 = self.s2_1(self.s2_0(h))
        l2 = self.lat_p2(p2)

        p3 = self.s3_1(self.s3_0(p2))
        l3 = self.lat_p3(p3)

        p4 = self.s4_3(self.s4_2(self.s4_1(self.s4_0(p3))))
        l4 = self.lat_p4(p4)

        p5 = self.s5_1(self.s5_0(p4))
        f5 = self.lat_p5(p5)

        u4 = F.interpolate(f5, scale_factor=2, mode="nearest")
        f4 = self.fpn4(fake_quant_relu6(u4 + l4, self.qat))

        u3 = F.interpolate(f4, scale_factor=2, mode="nearest")
        f3 = self.fpn3(fake_quant_relu6(u3 + l3, self.qat))

        u2 = F.interpolate(self.up_p2(f3), scale_factor=2, mode="nearest")
        f2 = self.fpn2(fake_quant_relu6(u2 + l2, self.qat))

        return self.head_p2(f2), self.head_p3(f3), self.head_p4(f4)
