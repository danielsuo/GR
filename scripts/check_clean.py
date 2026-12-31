#!/usr/bin/env python3
"""Multi-vendor zero-proprietary-bytes, crate-isolation, and Rust hygiene check."""

import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import zlib
from pathlib import Path

# Blocks proprietary firmware containers (Ricoh .bin, Panasonic body .bin & lens
# .lin, Fujifilm .dat, generic .fw/.img/.rom/.upd/.elf), archives, images, and
# unpinned binary/weight artifacts (matched case-insensitively).
FORBIDDEN_EXT = {
    ".bin", ".brn", ".lin", ".dat", ".upd", ".img", ".fw", ".elf", ".rom", ".so", ".o", ".a", ".wasm",
    ".cpio", ".sqsh", ".squashfs", ".gz", ".xz", ".lz4", ".bz2", ".zst",
    ".dng", ".raw", ".rw2", ".raf", ".zip", ".tar", ".7z",
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".ico",
    ".ppm", ".pgm", ".exr", ".pfm", ".hdr",
    ".f32", ".f64", ".npy", ".npz",
    ".pt", ".pth", ".onnx", ".safetensors", ".tsv",
}
# Case-insensitive multi-vendor firmware-updater filename patterns (Ricoh
# fwdc*.bin, Panasonic body *.bin / lens *.lin, Fujifilm FPUPDATE.DAT /
# XF*.DAT / GF*.DAT / XC*.DAT / FWUP*.DAT).
FORBIDDEN_FW_NAME_RES = [
    ("ricoh updater", re.compile(r"^(?:fwdc|gr\d[a-z0-9_-]*_fw\.bin$)")),
    ("panasonic lens updater", re.compile(r"\.lin$")),
    (
        "panasonic body/lens updater",
        re.compile(r"^(?:(?:dmc|dc)[-_]?)?gm[15][a-z0-9_.-]*\.bin$|^(?:h[-_]?fs|fs)12032"),
    ),
    (
        "fujifilm updater",
        re.compile(r"^(?:fpupdate|(?:xf|gf|xc|fwup)[a-z0-9_.-]*)\.dat$"),
    ),
    (
        "fujifilm x half brn recovery image",
        re.compile(r"^firmware\.brn$"),
    ),
]
REQUIRED_DOCS = (
    "README.md",
    "SPEC.md",
    "CHANGELOG.md",
    "changelogs/ricoh-gr-iv.md",
    "changelogs/fujifilm-x-half.md",
    "docs/adding_a_camera.md",
    "docs/fujifilm-x-half.md",
    "docs/ricoh-gr-iv.md",
    "docs/harnessed_functions.md",
)
MAX_FILE_BYTES = 256 * 1024
# Explicit size overrides for large UTF-8 text metadata (still checked for NUL & hex blobs).
MAX_FILE_BYTES_OVERRIDES = {
    "data/manifest.json": 1536 * 1024,
}
# Self-trained quantized INT8 weights are permitted ONLY under af/*/weights/*.q7 when
# explicitly pinned in the companion weights_meta.json with self_trained_from_scratch == true.
SELF_TRAINED_Q7_RE = re.compile(r"^af/[a-z0-9_-]+/weights/[a-z0-9_.-]+\.q7$")
SELF_TRAINED_Q7_MAGIC = b"GRPHQ7"
MAX_SELF_TRAINED_Q7_BYTES = 131072
# Reproducible clean-room compiled AF release bundles (GR4AFP1, zero proprietary
# firmware bytes) are permitted ONLY under fw/src/targets/ricoh-gr-iv/artifacts/
# when strictly pinned by SHA-256 and per-entry decompressed SHA-256 in the
# companion artifacts_meta.json (rebuilt/checked via scripts/build_gr4_cfw_afpack.py).
CLEAN_ROOM_AFPACK_RE = re.compile(
    r"^fw/src/targets/ricoh-gr-iv/artifacts/ricoh-gr-iv-v[0-9a-z.-]+\.afpack$"
)
CLEAN_ROOM_AFPACK_MAGIC = b"GR4AFP1\x00"
CLEAN_ROOM_AFPACK_ENTRIES = ("cave_b", "cave_a", "af_ro_ext", "af-camd")
MAX_CLEAN_ROOM_AFPACK_BYTES = 1024 * 1024
MAX_CLEAN_ROOM_AFPACK_ENTRY_BYTES = {
    "cave_b": 0x12B0,
    "cave_a": 0x1E00,
    "af_ro_ext": 0x30000,
    "af-camd": 4 * 1024 * 1024,
}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

HEX_ARRAY_RE = re.compile(r"(?:0x[0-9a-fA-F]{2}\s*,\s*){16,}")
# Exact SHA-256 & byte-length pins for the 4 original clean-room hand-written
# ARM32 code caves and DNG 1.4.0.0 TIFF/IFD template in Fujifilm X half
# `v2.0.0-x.5.2` (zero proprietary firmware bytes; every cave patches an
# all-zero DRAM CODE span). Any extra hex array or 1-byte drift fails closed.
PINNED_CLEAN_ROOM_HEX_ARRAYS = {
    "fw/src/targets/fujifilm-x-half/patch_v1.rs": (
        ("CAVE_C1_DNG14_CODE", 816, "bf77912ea074883fc336244632c29889baa160f314ab50e64efb22c85e8ccdff"),
        ("CAVE_C2_DNG14_TMPL", 1120, "22b440aaa49bd637d8fa4c0d8e410cbb5bbfff01e1c01983181b74a305a465d1"),
        ("CAVE_C3_MENU_HUD_RAW", 1588, "c77b258dcc7472a63f6a3ecec122c0402a6624b430fef88aafb5d7c9acda45ab"),
        ("CAVE_C3B_DNG14_ENRICH", 1012, "b84d76bc50ba830c168bf7585db31e4f5e0d17e28d3f9a8e37c7b9f3b08e64db"),
    ),
    "fw/hooks/src/targets/ricoh_gr4_cfw_batt.rs": (
        ("GR4_BATT_CAVE_BYTES", 916, "4244fd38ac73e6f22b048b70e54b1ba702c117d0856437e1655c8bb2c6bc3bf0"),
    ),
    "fw/hooks/src/targets/ricoh_gr4_cfw_gate.rs": (
        ("GR4_BOOT_GATE_CAVE_BYTES", 2100, "86064e1ae88269175aae819d9b5e4231918de3d006f9376b10660a4c621774e8"),
        ("GR4_RECOVERY_VENEERS_BYTES", 576, "c7c3985f6627403576b1b5e7e867a437943fe36452588f6510ec544e2f74c2a0"),
    ),
    "fw/hooks/src/targets/ricoh_gr4_cfw_ui.rs": (
        ("GR4_UI_CAVE_BYTES", 1120, "da76cf2761a8dbfff747dc65feadcd7d0da87405f632011862912d8a32119bdf"),
    ),
    "fw/hooks/src/targets/ricoh_gr4_cfw_wifi.rs": (
        ("GR4_WIFI_CAVE_BYTES", 676, "9c68dd1b8c47231aea5a00d14e2a486eddff2f0d48ef944fae2394e3209e8b11"),
        ("LIBGR4_WIFI_SOCK_BYTES", 3372, "4ee8fba31ecff6e4976de43f6fbd82993ca83357a9cf6bed6b50442cbb53e295"),
    ),
}
INT_DUMP_RE = re.compile(r"(?:-?\d+\s*,\s*){64,}")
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


def verify_self_trained_q7(rel: str, path: Path) -> None:
    if not SELF_TRAINED_Q7_RE.match(rel):
        raise SystemExit(
            f"FAIL: .q7 weight file is only allowed under af/*/weights/: {rel}"
        )
    if path.is_symlink():
        raise SystemExit(f"FAIL: .q7 weight file must not be a symlink: {rel}")
    meta_path = path.parent / "weights_meta.json"
    if not meta_path.is_file():
        raise SystemExit(f"FAIL: missing companion weights_meta.json for {rel}")
    meta = json.loads(meta_path.read_text("utf-8"))
    if not isinstance(meta, dict):
        raise SystemExit(f"FAIL: {meta_path} must be a JSON object")
    entries = meta["weights"] if isinstance(meta.get("weights"), list) else [meta]
    matches = [e for e in entries if isinstance(e, dict) and e.get("file") == path.name]
    if len(matches) != 1:
        raise SystemExit(
            f"FAIL: {rel} must have exactly one explicit entry in {meta_path.name} (found {len(matches)})"
        )
    entry = matches[0]
    if entry.get("self_trained_from_scratch") is not True:
        raise SystemExit(
            f"FAIL: {rel} must declare self_trained_from_scratch: true in {meta_path.name}"
        )
    if entry.get("third_party_pretrained_weights") is not False:
        raise SystemExit(
            f"FAIL: {rel} must declare third_party_pretrained_weights: false in {meta_path.name}"
        )
    raw = path.read_bytes()
    if len(raw) > MAX_SELF_TRAINED_Q7_BYTES:
        raise SystemExit(
            f"FAIL: {rel} exceeds {MAX_SELF_TRAINED_Q7_BYTES} B limit ({len(raw)} B)"
        )
    expected_magic = SELF_TRAINED_Q7_MAGIC.decode("ascii")
    if entry.get("magic") != expected_magic or not raw.startswith(SELF_TRAINED_Q7_MAGIC):
        raise SystemExit(f"FAIL: {rel} must start with {expected_magic} magic")
    byte_len = entry.get("byte_len")
    if type(byte_len) is not int or byte_len != len(raw):
        raise SystemExit(
            f"FAIL: {rel} byte_len mismatch (meta={byte_len!r}, actual={len(raw)})"
        )
    expected_sha = entry.get("sha256")
    actual_sha = hashlib.sha256(raw).hexdigest()
    if not isinstance(expected_sha, str) or not SHA256_RE.match(expected_sha) or actual_sha != expected_sha:
        raise SystemExit(
            f"FAIL: {rel} SHA-256 mismatch (meta={expected_sha!r}, actual={actual_sha})"
        )


def verify_clean_room_afpack(rel: str, path: Path) -> None:
    if not CLEAN_ROOM_AFPACK_RE.match(rel):
        raise SystemExit(
            f"FAIL: .afpack bundle is only allowed under fw/src/targets/ricoh-gr-iv/artifacts/: {rel}"
        )
    if path.is_symlink():
        raise SystemExit(f"FAIL: .afpack bundle must not be a symlink: {rel}")
    meta_path = path.parent / "artifacts_meta.json"
    if not meta_path.is_file():
        raise SystemExit(f"FAIL: missing companion artifacts_meta.json for {rel}")
    meta = json.loads(meta_path.read_text("utf-8"))
    if not isinstance(meta, dict) or meta.get("file") != path.name:
        raise SystemExit(f"FAIL: {meta_path} must pin file={path.name!r}")
    if meta.get("clean_room_from_source") is not True:
        raise SystemExit(f"FAIL: {rel} must declare clean_room_from_source: true")
    if meta.get("zero_proprietary_bytes") is not True:
        raise SystemExit(f"FAIL: {rel} must declare zero_proprietary_bytes: true")
    raw = path.read_bytes()
    if len(raw) > MAX_CLEAN_ROOM_AFPACK_BYTES:
        raise SystemExit(f"FAIL: {rel} exceeds {MAX_CLEAN_ROOM_AFPACK_BYTES} B ({len(raw)} B)")
    if len(raw) < 16 or not raw.startswith(CLEAN_ROOM_AFPACK_MAGIC):
        raise SystemExit(f"FAIL: {rel} must start with GR4AFP1 magic")
    if type(meta.get("byte_len")) is not int or meta["byte_len"] != len(raw):
        raise SystemExit(f"FAIL: {rel} byte_len mismatch (meta={meta.get('byte_len')!r}, actual={len(raw)})")
    actual_sha = hashlib.sha256(raw).hexdigest()
    exp_sha = meta.get("sha256")
    if not isinstance(exp_sha, str) or not SHA256_RE.match(exp_sha) or actual_sha != exp_sha:
        raise SystemExit(f"FAIL: {rel} SHA-256 mismatch (meta={exp_sha!r}, actual={actual_sha})")
    ver, count = struct.unpack_from("<II", raw, 8)
    if ver != 1 or count != len(CLEAN_ROOM_AFPACK_ENTRIES):
        raise SystemExit(f"FAIL: {rel} invalid header version={ver} count={count}")
    meta_entries = meta.get("entries")
    if not isinstance(meta_entries, list) or len(meta_entries) != len(CLEAN_ROOM_AFPACK_ENTRIES):
        raise SystemExit(f"FAIL: {meta_path} must list exact {len(CLEAN_ROOM_AFPACK_ENTRIES)} entries")
    pos = 16
    for exp_name, me in zip(CLEAN_ROOM_AFPACK_ENTRIES, meta_entries):
        nlen = raw[pos]
        pos += 1
        name = raw[pos : pos + nlen].decode("utf-8")
        pos += nlen
        raw_len, comp_len = struct.unpack_from("<II", raw, pos)
        pos += 8
        hdr_sha = raw[pos : pos + 32].hex()
        pos += 32
        if name != exp_name or not isinstance(me, dict) or me.get("name") != exp_name:
            raise SystemExit(f"FAIL: {rel} entry mismatch (got {name!r}, expected {exp_name!r})")
        max_len = MAX_CLEAN_ROOM_AFPACK_ENTRY_BYTES[exp_name]
        if raw_len == 0 or raw_len > max_len or pos + comp_len > len(raw):
            raise SystemExit(f"FAIL: {rel} entry {name} length out of bounds")
        dec = zlib.decompressobj().decompress(raw[pos : pos + comp_len], raw_len + 1)
        pos += comp_len
        if len(dec) != raw_len or me.get("raw_len") != raw_len:
            raise SystemExit(f"FAIL: {rel} entry {name} decompressed size mismatch")
        dec_sha = hashlib.sha256(dec).hexdigest()
        if dec_sha != hdr_sha or me.get("raw_sha256") != dec_sha:
            raise SystemExit(f"FAIL: {rel} entry {name} SHA-256 mismatch")
        if name == "af_ro_ext":
            if len(dec) != 0x30000:
                raise SystemExit(f"FAIL: {rel} af_ro_ext must be 196608 B")
            tmagic, tcrc = struct.unpack_from("<II", dec, len(dec) - 8)
            if tmagic != 0x46413447 or (zlib.crc32(dec[:-4]) & 0xFFFFFFFF) != tcrc:
                raise SystemExit(f"FAIL: {rel} af_ro_ext tail magic/CRC-32 mismatch")
        if name == "af-camd":
            if len(dec) < 52 or dec[:6] != b"\x7fELF\x01\x01" or struct.unpack_from("<H", dec, 18)[0] != 40:
                raise SystemExit(f"FAIL: {rel} af-camd must be ELF32 LE EM_ARM")
        for needle in (b"/home/", b"/Users/", b"RICOH\x00\x00\x00"):
            if needle in dec:
                raise SystemExit(f"FAIL: {rel} entry {name} contains forbidden string {needle!r}")
        for env_key in ("HOME", "CARGO_HOME"):
            val = os.environ.get(env_key, "")
            if len(val) > 4 and (
                val.encode("utf-8") in dec or os.path.realpath(val).encode("utf-8") in dec
            ):
                raise SystemExit(f"FAIL: {rel} entry {name} leaks host {env_key} path")
    if pos != len(raw):
        raise SystemExit(f"FAIL: {rel} has {len(raw) - pos} trailing bytes")


def check_files(root: Path) -> tuple[int, int]:
    out = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
    )
    files = [f for f in out.decode("utf-8").split("\0") if f]
    checked = 0
    verified_q7 = 0
    for rel in files:
        if rel.startswith("vendor/") or "/vendor/" in rel:
            raise SystemExit(f"FAIL: vendored files are forbidden (install deps instead): {rel}")
        if rel.startswith("reports/") or "/reports/" in rel:
            raise SystemExit(f"FAIL: generated reports/ artifacts are forbidden in git: {rel}")
        path = root / rel
        if not path.is_file():
            continue
        checked += 1
        base = os.path.basename(rel).lower()
        _, ext = os.path.splitext(base)
        for fw_label, fw_re in FORBIDDEN_FW_NAME_RES:
            if fw_re.search(base):
                raise SystemExit(f"FAIL: forbidden firmware filename ({fw_label}): {rel}")
        if ext == ".q7":
            verify_self_trained_q7(rel, path)
            verified_q7 += 1
            continue
        if ext == ".afpack":
            verify_clean_room_afpack(rel, path)
            continue
        if ext in FORBIDDEN_EXT:
            raise SystemExit(f"FAIL: forbidden binary/image/depth/archive/shard extension: {rel}")
        raw = path.read_bytes()
        limit = MAX_FILE_BYTES_OVERRIDES.get(rel, MAX_FILE_BYTES)
        if len(raw) > limit:
            raise SystemExit(f"FAIL: file exceeds {limit // 1024} KiB: {rel} ({len(raw)} B)")
        if b"\x00" in raw:
            raise SystemExit(f"FAIL: NUL byte (binary blob) in {rel}")
        text = raw.decode("utf-8")
        if rel in PINNED_CLEAN_ROOM_HEX_ARRAYS:
            expected_pins = PINNED_CLEAN_ROOM_HEX_ARRAYS[rel]
            found = list(HEX_ARRAY_RE.finditer(text))
            if len(found) != len(expected_pins):
                raise SystemExit(
                    f"FAIL: expected exactly {len(expected_pins)} pinned hex arrays in {rel}, "
                    f"found {len(found)}"
                )
            for (name, exp_len, exp_sha), match in zip(expected_pins, found):
                decl_re = re.compile(
                    rf"pub const {re.escape(name)}: \[u8; {exp_len}\] = \[\s*$"
                )
                if not decl_re.search(text[: match.start()]):
                    raise SystemExit(
                        f"FAIL: unpinned hex byte-dump array (expected {name}[{exp_len}]) in {rel}"
                    )
                if not text[match.end() :].lstrip().startswith("];"):
                    raise SystemExit(
                        f"FAIL: trailing bytes after pinned hex array {name} in {rel}"
                    )
                arr_bytes = bytes(int(tok, 16) for tok in re.findall(r"0x[0-9a-fA-F]{2}", match.group(0)))
                arr_sha = hashlib.sha256(arr_bytes).hexdigest()
                if len(arr_bytes) != exp_len or arr_sha != exp_sha:
                    raise SystemExit(
                        f"FAIL: pinned hex array {name} mismatch in {rel} "
                        f"(len={len(arr_bytes)}/{exp_len}, sha256={arr_sha})"
                    )
        elif HEX_ARRAY_RE.search(text):
            raise SystemExit(f"FAIL: hex byte-dump array (>=16 bytes) in {rel}")
        if rel != "Cargo.lock" and LONG_HEX_RE.search(text):
            raise SystemExit(f"FAIL: long hex blob (>=128 chars) in {rel}")
        if rel.startswith(RUST_ROOTS) and rel.endswith(".rs"):
            if INT_DUMP_RE.search(text):
                raise SystemExit(f"FAIL: dumped integer array (>=64 items) in {rel}")
            for label, pat in HYGIENE_PATS:
                if pat.search(text):
                    raise SystemExit(f"FAIL: hygiene violation ({label}) in {rel}")
        if rel.startswith("web/"):
            if "load_va" in text:
                raise SystemExit(f"FAIL: firmware load_va reference in {rel}")
            for m in WEB_VA_RE.finditer(text):
                if m.group(0).lower() not in WEB_VA_ALLOW:
                    raise SystemExit(f"FAIL: 32-bit hex address/VA literal {m.group(0)} in {rel}")
    return checked, verified_q7


def check_af_isolation(root: Path) -> None:
    meta = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--format-version", "1"],
            cwd=root,
        )
    )
    ws_ids = set(meta["workspace_members"])
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    pkg_names = {p["id"]: p["name"] for p in meta["packages"]}

    def reachable(start_id: str) -> set[str]:
        seen: set[str] = set()
        stack = [d["pkg"] for d in nodes[start_id]["deps"]]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            for d in nodes[cur]["deps"]:
                stack.append(d["pkg"])
        return {pkg_names[i] for i in seen}

    for pid in ws_ids:
        name = pkg_names[pid]
        trans = reachable(pid)
        if name in (
            "gr-fw",
            "gr-wasm",
            "gr-af-lab-wasm",
            "gr-cli",
            "fujifilm-x-half-cli",
            "fujifilm-x-half-wasm",
            "ricoh-gr-iv-cli",
            "ricoh-gr-iv-wasm",
            "gr-af-core",
            "gr-fw-hooks",
            "gr-fw-hil-ricoh-gr4",
            "gr-af-vision",
        ):
            for dep_name in sorted(trans):
                if (
                    dep_name.startswith("gr-sim-")
                    or dep_name == "gr-core3-qemu"
                    or dep_name.startswith("unicorn")
                ):
                    raise SystemExit(
                        f"FAIL: {name} must not depend (directly or transitively) on {dep_name}"
                    )
        if name in ("gr-af-core", "gr-af-vision"):
            for dep_name in sorted(trans):
                if dep_name in ("gr-fw", "gr-fw-hooks") or dep_name.startswith("gr-fw-"):
                    raise SystemExit(
                        f"FAIL: camera-agnostic {name} must not depend on firmware crate {dep_name}"
                    )
        if name != "gr-sim-cpu-rtos":
            for dep_name in sorted(trans):
                if dep_name.startswith("unicorn"):
                    raise SystemExit(
                        f"FAIL: {name} must not depend (directly or transitively) on GPL "
                        f"{dep_name} (confined strictly to gr-sim-cpu-rtos)"
                    )

    if (root / "af" / "hooks").exists():
        raise SystemExit("FAIL: af/hooks must live under fw/hooks (af/ stays firmware-free)")

    fw_va_re = re.compile(
        r"\b0x(?:5_?0_?a_?c|5_?3_?[0-9a-f]_?[0-9a-f]|5_?4_?4_?1|5_?f_?1_?3)"
        r"(?:_?[0-9a-f]){4}(?:_?[ui](?:8|16|32|64|size))?\b",
        re.IGNORECASE,
    )
    fw_sym_re = re.compile(
        r"\b(?:fwdc\d+[a-z]?|FPUPDATE|BOOTPARA|DRAMPARA|PARTPARA|FDRVPARA|SRIC|"
        r"ZafWaveData|SetFocusCtrlMode|EnableAfDebugDataSave|CAF_Debug|"
        r"A7RTOS|SC2000A|KB588|KB609|KB636|gr4_v121|gr3_v221|gr3x_v171|gr4_neon|gr4_cave)\b"
    )
    ricoh_only_sym_re = re.compile(
        r"\b(?:fwdc\d*[a-z]?|BOOTPARA|DRAMPARA|PARTPARA|FDRVPARA|SRIC|"
        r"ZafWaveData|SetFocusCtrlMode|EnableAfDebugDataSave|CAF_Debug|"
        r"A7RTOS|SC2000A|KB588|KB609|KB636|gr4_v121|gr3_v221|gr3x_v171|gr4_neon|gr4_cave)\b"
    )
    fw_reg_re = re.compile(
        r"\bMDSEL\s*=\s*0x[0-9a-fA-F]+|\[(?:cvcs|lvp)\s*\+\s*0x[0-9a-fA-F]+\]"
    )
    # FIPS 180-4 SHA-256 round constant K[43] = floor(2^32 * cbrt(193)) = 0x53380d13.
    fw_va_allow = {"0x53380d13"}

    def assert_no_fw_leak(path: Path, sym_re: re.Pattern[str], scope_label: str) -> None:
        txt = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(root)
        for m in fw_va_re.finditer(txt):
            norm = re.sub(r"[ui](?:8|16|32|64|size)$", "", m.group(0).replace("_", "").lower())
            if norm not in fw_va_allow:
                raise SystemExit(
                    f"FAIL: firmware address {m.group(0)} leaked into {scope_label} {rel}"
                )
        if m := sym_re.search(txt):
            raise SystemExit(
                f"FAIL: firmware symbol {m.group(0)} leaked into {scope_label} {rel}"
            )
        if m := fw_reg_re.search(txt):
            raise SystemExit(
                f"FAIL: firmware register offset {m.group(0)} leaked into {scope_label} {rel}"
            )

    for sub in ("af/core", "af/vision", "af/profiles"):
        base = root / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix not in (".rs", ".toml", ".S", ".s", ".h", ".c"):
                continue
            assert_no_fw_leak(p, fw_sym_re, "camera-agnostic")

    # Enforce strict vendor-target isolation inside fw/ and fw/hooks/: Ricoh
    # virtual addresses and partition/RTOS symbols must stay inside
    # fw/src/targets/ricoh-gr* and fw/hooks/src/targets/ricoh_gr*.
    for rel_isolated in (
        "fw/hooks/src/contract.rs",
        "fw/src/targets/panasonic-lumix/mod.rs",
        "fw/src/targets/fujifilm-x/mod.rs",
        "fw/src/targets/fujifilm-x-half/mod.rs",
    ):
        iso_path = root / rel_isolated
        if not iso_path.is_file():
            raise SystemExit(f"FAIL: missing expected isolated module: {rel_isolated}")
        assert_no_fw_leak(iso_path, ricoh_only_sym_re, "vendor-isolated")
    for rel_iso_dir in (
        "fw/src/targets/panasonic-lumix",
        "fw/src/targets/fujifilm-x",
        "fw/src/targets/fujifilm-x-half",
    ):
        for iso_path in sorted((root / rel_iso_dir).rglob("*.rs")):
            assert_no_fw_leak(iso_path, ricoh_only_sym_re, "vendor-isolated")


def check_required_docs(root: Path) -> None:
    for rel_doc in REQUIRED_DOCS:
        doc_path = root / rel_doc
        if not doc_path.is_file() or doc_path.stat().st_size == 0:
            raise SystemExit(f"FAIL: missing or empty required documentation: {rel_doc}")


def check_no_git_tags(root: Path) -> None:
    tags = subprocess.check_output(["git", "tag", "--list"], cwd=root, text=True).strip()
    if tags:
        raise SystemExit(f"FAIL: unexpected git release tags present: {tags.splitlines()!r}")


def check_self_trained_weights(root: Path) -> None:
    trainer = root / "scripts" / "train_phase_conf_mlp.py"
    if trainer.is_file():
        subprocess.run(
            [sys.executable, "-B", str(trainer), "--check"],
            cwd=root,
            check=True,
            stdout=subprocess.DEVNULL,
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
    checked, verified_q7 = check_files(root)
    check_required_docs(root)
    check_af_isolation(root)
    check_self_trained_weights(root)
    check_no_git_tags(root)
    check_head_commit_email(root)
    print(
        f"CLEAN OK: {checked} tracked/unignored files checked "
        f"({verified_q7} pinned self-trained GRPHQ7 .q7 verified); "
        "0 vendor/, reports/, multi-vendor firmware (.bin/.lin/.dat), or 3P binary blobs, "
        "0 hygiene hits, 0 tags, af/* & fw/* vendor-isolated and GPL/sim-free, "
        "docs & PhaseConf-MLP SHA OK, HEAD email OK"
    )


if __name__ == "__main__":
    main()
