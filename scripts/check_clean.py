#!/usr/bin/env python3
"""Zero-proprietary-bytes, crate-isolation, and Rust hygiene check for this repo."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN_EXT = {
    ".bin", ".img", ".fw", ".elf", ".rom", ".so", ".o", ".a", ".wasm",
    ".cpio", ".sqsh", ".squashfs", ".gz", ".xz", ".lz4", ".bz2", ".zst",
    ".dng", ".raw", ".zip", ".tar", ".7z", ".dat",
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".ico",
    ".ppm", ".pgm", ".exr", ".pfm", ".hdr",
    ".f32", ".f64", ".npy", ".npz",
}
MAX_FILE_BYTES = 256 * 1024
# Explicit size overrides for large UTF-8 text metadata (still checked for NUL & hex blobs).
MAX_FILE_BYTES_OVERRIDES = {
    "data/manifest.json": 1536 * 1024,
}

HEX_ARRAY_RE = re.compile(r"(?:0x[0-9a-fA-F]{2}\s*,\s*){16,}")
LONG_HEX_RE = re.compile(r"[0-9a-fA-F]{128,}")
RUST_ROOTS = ("fw/", "af/", "sim/", "wasm/", "cli/")
WEB_VA_RE = re.compile(r"\b0x[0-9a-fA-F]{8}\b")
WEB_VA_ALLOW = {"0x00000000", "0xffffffff"}
HYGIENE_PATS = [
    ("include_bytes!", re.compile(r"\binclude_bytes!")),
    ("allow(dead_code)", re.compile(r"allow\([^)]*dead_code")),
    ("allow(too_many_arguments)", re.compile(r"allow\([^)]*too_many_arguments")),
    ("TcpStream/TcpListener", re.compile(r"\bTcp(?:Stream|Listener)\b")),
    ("unwrap_or_default", re.compile(r"\.unwrap_or_default\(\)")),
]


def check_files(root: Path) -> int:
    out = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
    )
    files = [f for f in out.decode("utf-8").split("\0") if f]
    checked = 0
    for rel in files:
        if rel.startswith("vendor/") or "/vendor/" in rel:
            raise SystemExit(f"FAIL: vendored files are forbidden (install deps instead): {rel}")
        path = root / rel
        if not path.is_file():
            continue
        checked += 1
        base = os.path.basename(rel).lower()
        _, ext = os.path.splitext(base)
        if base.startswith("fwdc"):
            raise SystemExit(f"FAIL: forbidden firmware filename: {rel}")
        if ext in FORBIDDEN_EXT:
            raise SystemExit(f"FAIL: forbidden binary/image/depth/archive extension: {rel}")
        raw = path.read_bytes()
        limit = MAX_FILE_BYTES_OVERRIDES.get(rel, MAX_FILE_BYTES)
        if len(raw) > limit:
            raise SystemExit(f"FAIL: file exceeds {limit // 1024} KiB: {rel} ({len(raw)} B)")
        if b"\x00" in raw:
            raise SystemExit(f"FAIL: NUL byte (binary blob) in {rel}")
        text = raw.decode("utf-8")
        if HEX_ARRAY_RE.search(text):
            raise SystemExit(f"FAIL: hex byte-dump array (>=16 bytes) in {rel}")
        if rel != "Cargo.lock" and LONG_HEX_RE.search(text):
            raise SystemExit(f"FAIL: long hex blob (>=128 chars) in {rel}")
        if rel.startswith(RUST_ROOTS) and rel.endswith(".rs"):
            for label, pat in HYGIENE_PATS:
                if pat.search(text):
                    raise SystemExit(f"FAIL: hygiene violation ({label}) in {rel}")
        if rel.startswith("web/"):
            if "load_va" in text:
                raise SystemExit(f"FAIL: firmware load_va reference in {rel}")
            for m in WEB_VA_RE.finditer(text):
                if m.group(0).lower() not in WEB_VA_ALLOW:
                    raise SystemExit(f"FAIL: 32-bit hex address/VA literal {m.group(0)} in {rel}")
    return checked


def check_af_isolation(root: Path) -> None:
    meta = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--format-version", "1", "--no-deps"],
            cwd=root,
        )
    )
    for pkg in meta["packages"]:
        if pkg["name"] in ("gr-fw", "gr-wasm", "gr-cli", "gr-af-core", "gr-af-vision"):
            for dep in pkg["dependencies"]:
                if dep["name"].startswith("gr-sim-") or dep["name"] == "gr-core3-qemu":
                    raise SystemExit(
                        f"FAIL: {pkg['name']} must not depend on {dep['name']}"
                    )


def check_head_commit_email(root: Path) -> None:
    emails = subprocess.check_output(
        ["git", "log", "-1", "--format=%ae%n%ce", "HEAD"], cwd=root, text=True
    ).splitlines()
    for email in emails:
        norm = email.strip().lower()
        if not (norm.endswith("@users.noreply.github.com") or norm == "noreply@github.com"):
            raise SystemExit(
                f"FAIL: HEAD commit uses non-noreply email {email!r}; "
                "use a GitHub noreply email (@users.noreply.github.com)"
            )


def main() -> None:
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    checked = check_files(root)
    check_af_isolation(root)
    check_head_commit_email(root)
    print(
        f"CLEAN OK: {checked} tracked/unignored files checked; "
        "0 vendor/ or binary/image blobs, 0 hygiene hits, af/* decoupled from sim/*, HEAD email OK"
    )


if __name__ == "__main__":
    main()
