#!/usr/bin/env python3
"""Exact ARMv7-A Cortex-A7 static ISA audit + dynamic instruction counter.

1. Disassembles the static ARMv7 ELF with `llvm-objdump -d --mcpu=cortex-a7
   --mattr=+neon,+vfp4 --demangle`, asserts presence of required ARMv7 NEON
   q7x8 opcodes, zero ARMv8-only opcodes, and AAPCS-VFP `vpush {d8...}`
   prologues on every NEON kernel touching `d8-d15`.
2. Runs `qemu-arm -cpu cortex-a7 -d in_asm,exec,nochain <elf> trace --iters N`
   for N=1 and N=2 and diffs the exact per-translation-block executed
   instruction counts to isolate a single `forward() + decode()` frame with
   zero startup/CLI/validation overhead, asserting zero floating-point
   (`.f32`/`.f64`) instructions executed inside the frame.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

REQUIRED_OPS = (
    "vmull.s8",
    "vmlal.s8",
    "vpadal.s16",
    "vaddw.s16",
    "vpadd.i32",
    "vqrdmulh.s32",
    "vqrshl.s32",
    "vqadd.s32",
    "vqadd.s8",
    "vqmovn.s32",
    "vqmovn.s16",
)

FORBIDDEN_ARMV8_OPS = (
    "sdot",
    "vsdot",
    "udot",
    "vudot",
    "vrinta",
    "vrintn",
    "vrintp",
    "vrintm",
    "vcvta",
    "vcvtn",
    "vcvtp",
    "vcvtm",
    "vmaxnm",
    "vminnm",
    "vsel",
    "vmmla",
    "vsmmla",
    "vummla",
    "vusdot",
)

AAPCS_VPUSH_KERNELS = (
    "pwconv1x1_2x4xk_neon",
    "pwconv1x1_2x4x16_neon",
    "dwconv3x3_chw8_row_req_neon",
)

CATS = (
    "total",
    "neon_mac_s8",
    "neon_widen_s16",
    "neon_requant",
    "neon_mem",
    "neon_other",
    "fp_f32_f64",
    "scalar_mem",
    "scalar_alu_branch",
)

INSN_LINE_RE = re.compile(
    r"^0x([0-9a-f]+):\s+(?:[0-9a-f]{4,8}\s+)+([a-z][a-z0-9.]*)"
)
TRACE_RE = re.compile(r"^Trace \d+: (0x[0-9a-f]+) \[[0-9a-f]+/([0-9a-f]+)/")


def classify_mnemonic(mn: str) -> str:
    if mn in ("vmull.s8", "vmlal.s8"):
        return "neon_mac_s8"
    if mn in ("vpadal.s16", "vaddw.s16", "vpaddl.s16"):
        return "neon_widen_s16"
    if mn.startswith(("vqrdmulh", "vqrshl", "vrshl", "vqadd", "vqmovn")):
        return "neon_requant"
    if mn.startswith(("vld", "vst", "vpush", "vpop")):
        return "neon_mem"
    if ".f32" in mn or ".f64" in mn or ".f16" in mn:
        return "fp_f32_f64"
    if mn.startswith("v"):
        return "neon_other"
    if mn.startswith(("ldr", "str", "ldm", "stm", "push", "pop", "pld")):
        return "scalar_mem"
    return "scalar_alu_branch"


def audit_static_isa(objdump: str, elf: Path) -> dict:
    dis = subprocess.check_output(
        [objdump, "-d", "--mcpu=cortex-a7", "--mattr=+neon,+vfp4", "--demangle", str(elf)],
        text=True,
    )
    req_counts = {}
    for op in REQUIRED_OPS:
        c = len(re.findall(r"\b" + re.escape(op) + r"\b", dis))
        if c == 0:
            raise SystemExit(f"ISA FAIL: missing required ARMv7 NEON opcode {op}")
        req_counts[op] = c

    forbidden_counts = {}
    for op in FORBIDDEN_ARMV8_OPS:
        c = len(re.findall(r"\t" + re.escape(op) + r"(?:\.|\b)", dis))
        if c != 0:
            raise SystemExit(f"ISA FAIL: forbidden ARMv8+ opcode {op} (count={c})")
        forbidden_counts[op] = 0

    aapcs_ok = {}
    for fn in AAPCS_VPUSH_KERNELS:
        m = re.search(
            rf"^[0-9a-f]+ <gr_af_vision::kernels::{fn}(?:::[^>]+)?>:\n((?:.*\n){{1,4}})",
            dis,
            re.M,
        )
        if m is None:
            raise SystemExit(f"ISA FAIL: missing kernel symbol {fn}")
        if "vpush\t{d8" not in m.group(1):
            raise SystemExit(f"ISA FAIL: {fn} missing AAPCS-VFP vpush for d8+: {m.group(1)}")
        aapcs_ok[fn] = True

    # Count static instructions inside gr_af_vision::* symbols (and check 0 fp in hot path).
    in_vision = False
    in_hot = False
    cur_sym = ""
    vision_static_insns = 0
    hot_static_insns = 0
    hot_fp_hits = []
    for line in dis.splitlines():
        if line and line[0] in "0123456789abcdef" and line.endswith(">:"):
            lt = line.find("<")
            cur_sym = line[lt + 1 : -2] if lt != -1 else ""
            in_vision = cur_sym.startswith("gr_af_vision::")
            in_hot = in_vision and "prob_to_q16" not in cur_sym and "fmt::" not in cur_sym
            continue
        if in_vision and "\t" in line:
            parts = line.split("\t")
            if len(parts) >= 2:
                mn = parts[1].strip()
                if mn and mn[0].isalpha():
                    vision_static_insns += 1
                    if in_hot:
                        hot_static_insns += 1
                        if any(t in mn for t in (".f32", ".f64", ".f16")):
                            hot_fp_hits.append(f"{cur_sym}: {mn}")
    if hot_fp_hits:
        raise SystemExit(f"ISA FAIL: floating-point opcode in gr_af_vision hot path: {hot_fp_hits[:5]}")

    return {
        "required_neon_opcodes": req_counts,
        "forbidden_armv8_opcodes_checked": list(FORBIDDEN_ARMV8_OPS),
        "forbidden_armv8_total": sum(forbidden_counts.values()),
        "aapcs_vfp_vpush_d8_verified": aapcs_ok,
        "gr_af_vision_static_insns": vision_static_insns,
        "gr_af_vision_hot_static_insns": hot_static_insns,
        "gr_af_vision_hot_fp_insns": 0,
    }


def trace_iters(
    qemu: str, elf: Path, iters: int, weights: Path | None = None
) -> tuple[Counter, int, Counter]:
    cmd = [qemu, "-cpu", "cortex-a7", "-d", "in_asm,exec,nochain", str(elf)]
    if weights is not None:
        cmd.extend(["--weights", str(weights)])
    cmd.extend(["trace", "--iters", str(iters)])
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1 << 20,
    )
    assert proc.stderr is not None
    tb_by_ptr: dict[str, tuple[str, dict[str, int]]] = {}
    tb_by_pc: dict[int, tuple[str, dict[str, int]]] = {}
    pending_pc: int | None = None
    pending_sym = ""
    pending_counts: dict[str, int] | None = None
    in_block = False
    last_translated: tuple[int, str, dict[str, int]] | None = None

    totals: Counter = Counter()
    by_sym: Counter = Counter()
    tb_execs = 0

    for line in proc.stderr:
        if line.startswith("IN:"):
            in_block = True
            pending_pc = None
            pending_sym = line[3:].strip() or "<anon>"
            pending_counts = {}
            continue
        if in_block:
            if line.startswith("0x"):
                m = INSN_LINE_RE.match(line)
                if m:
                    if pending_pc is None:
                        pending_pc = int(m.group(1), 16)
                    cat = classify_mnemonic(m.group(2))
                    assert pending_counts is not None
                    pending_counts[cat] = pending_counts.get(cat, 0) + 1
                    pending_counts["total"] = pending_counts.get("total", 0) + 1
                continue
            in_block = False
            if pending_pc is not None and pending_counts is not None:
                tb_by_pc[pending_pc] = (pending_sym, pending_counts)
                last_translated = (pending_pc, pending_sym, pending_counts)
        if line.startswith("Trace "):
            m = TRACE_RE.match(line)
            if not m:
                continue
            ptr = m.group(1)
            pc = int(m.group(2), 16)
            if last_translated is not None and last_translated[0] == pc:
                tb_by_ptr[ptr] = (last_translated[1], last_translated[2])
                last_translated = None
            entry = tb_by_ptr.get(ptr)
            if entry is None:
                entry = tb_by_pc.get(pc)
                if entry is None:
                    raise SystemExit(f"TRACE FAIL: unknown TB ptr={ptr} pc=0x{pc:x}")
                tb_by_ptr[ptr] = entry
            sym, cnts = entry
            for k, v in cnts.items():
                totals[k] += v
            by_sym[sym] += cnts.get("total", 0)
            tb_execs += 1

    rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"TRACE FAIL: qemu-arm exited {rc}")
    return totals, tb_execs, by_sym


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--elf", type=Path, required=True)
    ap.add_argument("--qemu", default="qemu-arm")
    ap.add_argument("--objdump", default="llvm-objdump")
    ap.add_argument("--weights", type=Path, help="Optional .q7 weights file (default: seeded synthetic)")
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--skip-dynamic", action="store_true")
    args = ap.parse_args()

    static = audit_static_isa(args.objdump, args.elf)
    report: dict = {
        "elf_name": args.elf.name,
        "elf_bytes": args.elf.stat().st_size,
        "cpu": "cortex-a7",
        "weights_source": f"q7:{args.weights.name}" if args.weights else "synthetic:default",
        "static_isa": static,
    }

    if not args.skip_dynamic:
        c1, tb1, s1 = trace_iters(args.qemu, args.elf, 1, args.weights)
        c2, tb2, s2 = trace_iters(args.qemu, args.elf, 2, args.weights)
        delta = {k: int(c2[k] - c1[k]) for k in CATS}
        if delta["total"] <= 0:
            raise SystemExit(f"TRACE FAIL: non-positive frame delta {delta}")
        if delta["fp_f32_f64"] != 0:
            raise SystemExit(f"TRACE FAIL: executed {delta['fp_f32_f64']} FP insns in frame!")
        sym_delta = {k: int(s2[k] - s1[k]) for k in set(s1) | set(s2) if s2[k] - s1[k] != 0}
        top_syms = sorted(sym_delta.items(), key=lambda kv: -kv[1])[:12]
        # Each vmull.s8/vmlal.s8 performs 8 int8 MACs.
        neon_macs_executed = delta["neon_mac_s8"] * 8
        report["dynamic_single_frame_qemu"] = {
            "method": "qemu-arm -cpu cortex-a7 -d in_asm,exec,nochain (trace --iters 2 minus --iters 1)",
            "note": "Exact emulated dynamic ARMv7 instruction count for one forward()+decode() on ramp input (NOT on-device cycle count).",
            "tb_execs_delta": tb2 - tb1,
            "instructions": delta,
            "neon_s8_macs_executed": neon_macs_executed,
            "macs_per_dynamic_insn": round(neon_macs_executed / delta["total"], 4),
            "top_symbols_by_insns": [{"symbol": k, "insns": v} for k, v in top_syms],
        }

    text = json.dumps(report, indent=2) + "\n"
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
