#!/usr/bin/env python3
"""Reproducibly build or verify the clean-room GR4AFP1 AF artifact bundle.

Compiles Pillar 1 `cave_b`, `cave_a`, and `af_ro_ext` via
`fw/hooks/ricoh-gr-iv/af/build.sh` plus a size-optimized, path-remapped, stripped
static ARMv7 NEON `af-camd` (`-Oz`, `lto=fat`, `panic=abort`, `codegen-units=1`,
`strip --strip-all`), verifies `0` PL0 `CNTPCT` (`mrrc ... c14`) instructions
and `0` leaked host paths, and packs the four entries into a deterministic
zlib-9 `GR4AFP1` bundle (`ricoh-gr-iv-v1.21-gr4.1.afpack`) with companion
`artifacts_meta.json`.

Usage:
  python3 -B scripts/build_gr4_cfw_afpack.py --write [--toolchain 1.93.0]
  python3 -B scripts/build_gr4_cfw_afpack.py --check [--toolchain 1.93.0]
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import tomllib
import zlib
from pathlib import Path

MAGIC = b"GR4AFP1\x00"
FORMAT_VERSION = 1
ENTRY_NAMES = ("cave_b", "cave_a", "af_ro_ext", "af-camd")
MAX_BUNDLE_BYTES = 1024 * 1024
AF_RO_EXT_LEN = 0x30000
AF_RO_EXT_TAIL_MAGIC = 0x46413447
DEFAULT_TOOLCHAIN = "1.93.0"
BUNDLE_NAME = "ricoh-gr-iv-v1.21-gr4.1.afpack"
META_NAME = "artifacts_meta.json"


def pick_tool(env_name: str, candidates: tuple[str, ...]) -> str:
    explicit = os.environ.get(env_name, "")
    if explicit:
        return explicit
    for cand in candidates:
        found = shutil.which(cand)
        if found:
            return found
    raise SystemExit(f"FAIL: missing required tool (tried {candidates})")


def encode_afpack(entries: dict[str, bytes]) -> bytes:
    out = bytearray()
    out.extend(MAGIC)
    out.extend(struct.pack("<II", FORMAT_VERSION, len(ENTRY_NAMES)))
    for name in ENTRY_NAMES:
        raw = entries[name]
        comp = zlib.compress(raw, level=9)
        digest = hashlib.sha256(raw).digest()
        nb = name.encode("utf-8")
        out.append(len(nb))
        out.extend(nb)
        out.extend(struct.pack("<II", len(raw), len(comp)))
        out.extend(digest)
        out.extend(comp)
    if len(out) > MAX_BUNDLE_BYTES:
        raise SystemExit(f"FAIL: GR4AFP1 bundle {len(out)} B exceeds {MAX_BUNDLE_BYTES} B")
    return bytes(out)


def build_artifacts(repo_root: Path, toolchain: str, work_dir: Path) -> tuple[bytes, dict]:
    cargo_bin = subprocess.check_output(
        ["rustup", "which", "--toolchain", toolchain, "cargo"], text=True
    ).strip()
    rustc_bin = subprocess.check_output(
        ["rustup", "which", "--toolchain", toolchain, "rustc"], text=True
    ).strip()
    rustc_ver = subprocess.check_output([rustc_bin, "--version"], text=True).strip()
    clang = pick_tool("GR_CLANG", ("clang-19", "clang-18", "clang"))
    clang_ver = subprocess.check_output([clang, "--version"], text=True).splitlines()[0].strip()
    objdump = pick_tool("GR_LLVM_OBJDUMP", ("llvm-objdump-19", "llvm-objdump-18", "llvm-objdump"))
    strip_bin = pick_tool("GR_LLVM_STRIP", ("llvm-strip-19", "llvm-strip-18", "llvm-strip"))

    af_out = work_dir / "af_out"
    af_out.mkdir(parents=True, exist_ok=True)
    af_script = repo_root / "fw/hooks/ricoh-gr-iv/af/build.sh"
    if not af_script.is_file():
        raise SystemExit(f"FAIL: missing {af_script}")

    env = os.environ.copy()
    env["CARGO"] = cargo_bin
    env["RUSTC"] = rustc_bin
    env["GR_CLANG"] = clang
    env.setdefault("CARGO_BUILD_JOBS", "8")
    env["RUSTUP_TOOLCHAIN"] = toolchain
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    env["TZ"] = "UTC"
    env["SOURCE_DATE_EPOCH"] = "0"
    subprocess.run(["bash", str(af_script), str(af_out)], cwd=repo_root, env=env, check=True)

    # Build size-optimized, path-remapped static ARMv7 NEON af-camd in a
    # minimal scratch workspace with a deterministic RUSTC_WRAPPER (keeps
    # host/temp/repo paths out of RUSTFLAGS and normalizes `-C metadata` so
    # LLVM -Oz fat-LTO symbol/rodata ordering is 100% root-path-independent).
    camd_ws = work_dir / "camd_ws"
    camd_ws.mkdir(parents=True, exist_ok=True)
    for sub in (".cargo", "af/core", "af/hil", "af/vision", "fw/hil/ricoh-gr-iv"):
        shutil.copytree(repo_root / sub, camd_ws / sub)
    ws_toml, n_sub = re.subn(
        r"members = \[.*?\]",
        'members = [\n    "af/core",\n    "af/hil",\n    "af/vision",\n    "fw/hil/ricoh-gr-iv",\n]',
        (repo_root / "Cargo.toml").read_text("utf-8"),
        count=1,
        flags=re.S,
    )
    if n_sub != 1:
        raise SystemExit("FAIL: could not rewrite workspace members in scratch Cargo.toml")
    (camd_ws / "Cargo.toml").write_text(ws_toml, encoding="utf-8")
    shutil.copy2(repo_root / "Cargo.lock", camd_ws / "Cargo.lock")

    home = os.environ.get("HOME", "")
    home_real = os.path.realpath(home) if home else ""
    cargo_home = os.path.realpath(os.environ.get("CARGO_HOME", os.path.join(home_real, ".cargo")))
    repo_real = os.path.realpath(repo_root)
    camd_ws_real = os.path.realpath(camd_ws)
    work_dir_real = os.path.realpath(work_dir)

    det_rustc = af_out / "_work" / "det_rustc.py"
    if not det_rustc.is_file():
        raise SystemExit(f"FAIL: missing deterministic rustc wrapper {det_rustc}")

    remaps = []
    if home_real:
        remaps.append(f"{home_real}=/build")
    if home and home != home_real:
        remaps.append(f"{home}=/build")
    remaps.extend([
        f"{cargo_home}=/cargo",
        f"{work_dir_real}=/work",
        f"{work_dir}=/work",
        f"{repo_real}=/src",
        f"{camd_ws_real}=/src",
        f"{camd_ws}=/src",
    ])

    # Keep RUSTFLAGS 100% free of host/repo/work paths.
    rustflags = [
        "-C", "target-cpu=cortex-a7",
        "-C", "target-feature=+crt-static",
        "-C", "link-self-contained=yes",
        "-C", "link-arg=--build-id=none",
    ]

    camd_target = work_dir / "camd_target"
    camd_env = env.copy()
    camd_env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    camd_env["RUSTC_WRAPPER"] = str(det_rustc)
    camd_env["GR_DET_REMAPS"] = "\n".join(remaps)
    camd_env["RUSTFLAGS"] = " ".join(rustflags)
    camd_env["CARGO_TARGET_DIR"] = str(camd_target)
    camd_env["CARGO_PROFILE_RELEASE_OPT_LEVEL"] = "z"
    camd_env["CARGO_PROFILE_RELEASE_LTO"] = "fat"
    camd_env["CARGO_PROFILE_RELEASE_CODEGEN_UNITS"] = "1"
    camd_env["CARGO_PROFILE_RELEASE_PANIC"] = "abort"
    camd_env["CARGO_PROFILE_RELEASE_STRIP"] = "none"
    subprocess.run(
        [
            cargo_bin,
            "build",
            "--offline",
            "--release",
            "-p",
            "gr-fw-hil-ricoh-gr4",
            "--bin",
            "af-camd",
            "--target",
            "armv7-unknown-linux-musleabihf",
            "--quiet",
        ],
        cwd=camd_ws,
        env=camd_env,
        check=True,
    )
    def lock_pkgs(path: Path) -> set[tuple[str, str, str, str]]:
        data = tomllib.loads(path.read_text("utf-8"))
        return {
            (p["name"], p["version"], p.get("source", ""), p.get("checksum", ""))
            for p in data.get("package", [])
        }

    drift = lock_pkgs(camd_ws / "Cargo.lock") - lock_pkgs(repo_root / "Cargo.lock")
    if drift:
        raise SystemExit(f"FAIL: scratch af-camd Cargo.lock drifted from repo Cargo.lock: {sorted(drift)}")
    unstripped = camd_target / "armv7-unknown-linux-musleabihf/release/af-camd"
    dis = subprocess.check_output(
        [objdump, "-d", "--triple=armv7-unknown-linux-musleabihf", "--mcpu=cortex-a7", str(unstripped)],
        text=True,
    )
    mrrc_hits = [ln for ln in dis.splitlines() if "mrrc" in ln and "c14" in ln]
    if mrrc_hits:
        raise SystemExit(f"FAIL: af-camd contains {len(mrrc_hits)} forbidden PL0 mrrc c14 insns")

    stripped = work_dir / "af-camd"
    subprocess.run(
        [strip_bin, "--strip-all", "-R", ".comment", "-o", str(stripped), str(unstripped)],
        check=True,
    )

    entries = {
        "cave_b": (af_out / "cave_b.bin").read_bytes(),
        "cave_a": (af_out / "cave_a.bin").read_bytes(),
        "af_ro_ext": (af_out / "af_ro_ext.bin").read_bytes(),
        "af-camd": stripped.read_bytes(),
    }
    ro = entries["af_ro_ext"]
    if len(ro) != AF_RO_EXT_LEN:
        raise SystemExit(f"FAIL: af_ro_ext len {len(ro)} != {AF_RO_EXT_LEN}")
    tmagic, tcrc = struct.unpack_from("<II", ro, AF_RO_EXT_LEN - 8)
    if tmagic != AF_RO_EXT_TAIL_MAGIC or (zlib.crc32(ro[:-4]) & 0xFFFFFFFF) != tcrc:
        raise SystemExit("FAIL: af_ro_ext tail magic/CRC-32 mismatch")

    forbidden = [
        b"/home/",
        b"/Users/",
        b"RICOH\x00\x00\x00",
        repo_real.encode("utf-8"),
        camd_ws_real.encode("utf-8"),
    ]
    for p in (home, home_real, cargo_home):
        if len(p) > 4:
            forbidden.append(p.encode("utf-8"))
    for name, data in entries.items():
        for needle in forbidden:
            if needle in data:
                raise SystemExit(f"FAIL: {name} leaks forbidden path/marker {needle!r}")

    packed = encode_afpack(entries)
    meta = {
        "file": BUNDLE_NAME,
        "release": "v1.21-gr4.1",
        "camera_slug": "ricoh-gr-iv",
        "magic": "GR4AFP1",
        "format_version": FORMAT_VERSION,
        "clean_room_from_source": True,
        "zero_proprietary_bytes": True,
        "byte_len": len(packed),
        "sha256": hashlib.sha256(packed).hexdigest(),
        "build_recipe": {
            "script": "scripts/build_gr4_cfw_afpack.py",
            "af_cave_script": "fw/hooks/ricoh-gr-iv/af/build.sh",
            "rustc": rustc_ver,
            "clang": clang_ver,
            "af_camd_target": "armv7-unknown-linux-musleabihf",
            "af_camd_profile": "opt-level=z, lto=fat, codegen-units=1, panic=abort, strip-all",
            "af_camd_pl0_cntpct_mrrc_count": 0,
            "af_ro_ext_tail_crc32": f"{tcrc:#010x}",
        },
        "entries": [
            {
                "name": name,
                "raw_len": len(entries[name]),
                "raw_sha256": hashlib.sha256(entries[name]).hexdigest(),
            }
            for name in ENTRY_NAMES
        ],
    }
    return packed, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="Write pinned .afpack and artifacts_meta.json")
    mode.add_argument("--check", action="store_true", help="Rebuild from source and assert parity with pinned bundle")
    ap.add_argument("--toolchain", default=DEFAULT_TOOLCHAIN)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    art_dir = repo_root / "fw/src/targets/ricoh-gr-iv/artifacts"
    bundle_path = art_dir / BUNDLE_NAME
    meta_path = art_dir / META_NAME

    with tempfile.TemporaryDirectory(prefix="gr4_afpack_") as td:
        packed, meta = build_artifacts(repo_root, args.toolchain, Path(td))

    if args.write:
        art_dir.mkdir(parents=True, exist_ok=True)
        bundle_path.write_bytes(packed)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(meta, indent=2))
        return

    pinned_meta = json.loads(meta_path.read_text("utf-8"))
    pinned_bytes = bundle_path.read_bytes()
    if meta["entries"] != pinned_meta["entries"]:
        raise SystemExit(
            f"FAIL: rebuilt AF entries differ from pinned {meta_path}\n"
            f"rebuilt={json.dumps(meta['entries'], indent=2)}\n"
            f"pinned={json.dumps(pinned_meta['entries'], indent=2)}"
        )
    if packed != pinned_bytes:
        raise SystemExit(
            f"FAIL: rebuilt {BUNDLE_NAME} SHA-256 {meta['sha256']} != pinned {pinned_meta['sha256']}"
        )
    print(
        f"AFPACK REPRODUCIBLE OK: {BUNDLE_NAME} ({len(packed):,} B, sha256={meta['sha256']}, "
        f"4/4 entries byte-identical, 0 PL0 mrrc c14, 0 path leaks)"
    )


if __name__ == "__main__":
    main()
