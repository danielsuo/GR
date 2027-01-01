#!/usr/bin/env python3
"""Headless Chrome CDP end-to-end verifier for `web/dist/ricoh-gr-iv/`.

Pure Python stdlib (zero pip dependencies). Serves `web/dist` under `/camera/`
on `127.0.0.1:<ephemeral>`, launches headless Chrome with remote debugging,
and verifies:
  1. Root `/camera/` links to `./ricoh-gr-iv/` (nav, card, footer).
  2. `/camera/ricoh-gr-iv/` loads WASM + `.afpack` + `.q7` with 0 console/JS/CSP
     errors, 0 failed network requests, 0 third-party requests, and 0 PWA
     `Page.getInstallabilityErrors`.
  3. Wrong/bogus file is rejected cleanly; `btn-step-1-next` stays locked.
  4. Real 38.9 MB `fwdc248b.bin` verifies locally as stock `v1.21` (`bf4d6c35...`)
     with ZERO mandatory stock-backup-ZIP step/blocker (`btn-save-backup` absent).
  5. Single-step wizard transitions: strictly ONE step panel visible at a time
     (`visible_steps == 1`), `1 -> Next -> 2 -> Next -> 3 -> Next -> 4`, `Back`,
     step-bar click, focus management, disabled-`Next` gating (Monochrome,
     battery < 80%, incomplete checklist), Stage-0 `enable=0` default, dynamic
     `ENABLE.CFG` refresh on Step 2 edit without rebuilding, and re-upload reset.
  6. Clicking `btn-build` runs the Web Worker WASM patcher, measures wall time,
     downloads `fwdc248b.bin`, `ENABLE.CFG`, `README.txt`, receipt JSON, and
     `.patch.json`, and asserts `SHA256(browser_patched) == SHA256(cli_patched)`.
  7. Standalone "Update Toggles Only" tab generates valid CRC-32 `ENABLE.CFG`
     across all 16 `(af, instant_ui, battery, wifi)` subsets + Stage-0 dry-run,
     and verifies a valid vs corrupted `ENABLE.CFG` upload.
  8. "Restore Stock" tab verifies stock `v1.21`, downloads byte-identical stock
     `fwdc248b.bin` (`bf4d6c35...`), and tests optional stock recovery ZIP export.
  9. "Audit & Partition Diff" tab shows 11/13 fenced, 0/25 regulatory files
     touched, 62 hunks, 6 invariants, 25 firmware rows.
 10. "Changelog" tab renders `v1.21-gr4.5` with exact pinned SHA-256 and zero
     `PENDING_AF_STAMP`.
 11. Light/dark theme toggle parity and zero horizontal overflow at both
     desktop (`1280x800`) and mobile (`390x844`), saving optional screenshots.
 12. Fujifilm X half `/camera/fujifilm-x-half/` single-step wizard check
     (strictly 1 visible step panel, zero stacked below-wizard sections,
     tabbed Tools & Restore / Changelog, and full `1 -> Next -> 2 -> Back -> 1
     -> Next -> 2 -> Next -> 3` transitions when `--fuji-stock` is provided).
"""

import argparse
import base64
import functools
import hashlib
import http.server
import json
import mimetypes
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zlib
from pathlib import Path

STOCK_SHA256 = "bf4d6c35f6da1c16ed5f2943af570eab8fef326f7501a2b3ce5413fa55ec5c99"
STOCK_LEN = 38_917_288
DEFAULT_PATCHED_SHA256 = "44bcdfa1b7abdc4482096eae3af2675b6719f2b121d6ccf78db64996f8ffb176"
DEFAULT_PATCHED_LEN = 41_267_656
FORBIDDEN_CHECK_JARGON = (
    "0x0289",
    "Stage-0",
    "Mode-6",
    "RELC",
    "C:\\GR\\ENABLE.CFG",
    "G4LX",
    "Partition 11",
    "KB636",
    "FWBYPASS",
    "gate G7",
    "dcachewb",
)

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/manifest+json", ".webmanifest")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("application/octet-stream", ".afpack")
mimetypes.add_type("application/octet-stream", ".q7")


class QuietSubpathHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, dist_dir: str, **kwargs):
        super().__init__(*args, directory=dist_dir, **kwargs)

    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean == "/camera":
            clean = "/"
        elif clean.startswith("/camera/"):
            clean = clean[len("/camera") :]
        else:
            clean = "/__not_found__"
        return super().translate_path(clean)

    def do_GET(self):
        if self.path == "/camera/ricoh-gr-iv":
            self.send_response(301)
            self.send_header("Location", "/camera/ricoh-gr-iv/")
            self.end_headers()
            return
        if self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        super().do_GET()

    def log_message(self, fmt, *args):
        pass


class CdpClient:
    def __init__(self, ws_url: str):
        assert ws_url.startswith("ws://")
        rest = ws_url[5:]
        hostport, path = rest.split("/", 1)
        host, port_s = hostport.split(":")
        self.sock = socket.create_connection((host, int(port_s)), timeout=120)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET /{path} HTTP/1.1\r\n"
            f"Host: {hostport}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("CDP handshake EOF")
            buf += chunk
        hdr, self._extra = buf.split(b"\r\n\r\n", 1)
        if b"101" not in hdr.splitlines()[0]:
            raise RuntimeError(f"CDP handshake failed: {hdr!r}")
        self._next_id = 1
        self.events = []

    def _recv_exact(self, n: int) -> bytes:
        out = bytearray()
        if self._extra:
            take = min(n, len(self._extra))
            out.extend(self._extra[:take])
            self._extra = self._extra[take:]
        while len(out) < n:
            chunk = self.sock.recv(min(65536, n - len(out)))
            if not chunk:
                raise RuntimeError("CDP socket EOF")
            out.extend(chunk)
        return bytes(out)

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        hdr = bytearray([0x80 | opcode])
        ln = len(payload)
        if ln < 126:
            hdr.append(0x80 | ln)
        elif ln < 65536:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", ln))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", ln))
        mask = os.urandom(4)
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(hdr) + masked)

    def _recv_msg(self) -> dict:
        while True:
            b0, b1 = self._recv_exact(2)
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            ln = b1 & 0x7F
            if ln == 126:
                (ln,) = struct.unpack("!H", self._recv_exact(2))
            elif ln == 127:
                (ln,) = struct.unpack("!Q", self._recv_exact(8))
            mask = self._recv_exact(4) if masked else b""
            data = self._recv_exact(ln)
            if masked:
                data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
            if opcode == 9:
                self._send_frame(10, data)
                continue
            if opcode == 10:
                continue
            if opcode == 8:
                raise RuntimeError("CDP websocket closed")
            return json.loads(data.decode("utf-8"))

    def call(self, method: str, params: dict | None = None, timeout: float = 60.0) -> dict:
        cid = self._next_id
        self._next_id += 1
        self._send_frame(1, json.dumps({"id": cid, "method": method, "params": params or {}}).encode("utf-8"))
        deadline = time.monotonic() + timeout
        while True:
            rem = max(0.1, deadline - time.monotonic())
            self.sock.settimeout(rem)
            msg = self._recv_msg()
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} error: {msg['error']}")
                return msg.get("result", {})
            self.events.append(msg)

    def eval_js(self, expr: str, await_promise: bool = True, timeout: float = 60.0):
        res = self.call(
            "Runtime.evaluate",
            {"expression": expr, "returnByValue": True, "awaitPromise": await_promise},
            timeout=timeout,
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception in {expr!r}: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def wait_js(self, expr: str, timeout: float = 30.0, label: str = ""):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            last = self.eval_js(expr)
            if last:
                return last
            time.sleep(0.05)
        raise AssertionError(f"Timed out waiting for {label or expr} (last={last!r})")

    def set_file(self, selector: str, file_path: Path) -> None:
        doc = self.call("DOM.getDocument")
        node = self.call("DOM.querySelector", {"nodeId": doc["root"]["nodeId"], "selector": selector})
        nid = node.get("nodeId", 0)
        assert nid > 0, f"selector not found: {selector}"
        self.call("DOM.setFileInputFiles", {"nodeId": nid, "files": [str(file_path)]})

    def screenshot(self, path: Path) -> None:
        res = self.call("Page.captureScreenshot", {"format": "png"})
        path.write_bytes(base64.b64decode(res["data"]))

    def close(self) -> None:
        self.sock.close()


def verify_enable_cfg_crc(text: str) -> dict[str, str]:
    assert text.endswith("\n"), f"missing trailing LF: {text!r}"
    lines = text[:-1].split("\n")
    assert lines[-1].startswith("crc32="), f"missing crc32 line: {lines}"
    body = ("\n".join(lines[:-1]) + "\n").encode("ascii")
    want = f"{zlib.crc32(body) & 0xFFFFFFFF:08x}"
    got = lines[-1].split("=", 1)[1]
    assert got == want, f"ENABLE.CFG CRC mismatch: got {got}, want {want}"
    kv = dict(ln.split("=", 1) for ln in lines)
    assert kv["schema"] == "gr4-cfw-enable/v1"
    assert kv["target"] == "kb636-v1.21" or kv["target"] == "gr4-v1.21"
    return kv


def wait_cdp_download(
    cdp: CdpClient, dl_dir: Path, start_idx: int, timeout: float = 30.0
) -> tuple[Path, str]:
    deadline = time.monotonic() + timeout
    names: dict[str, str] = {}
    while time.monotonic() < deadline:
        for ev in cdp.events[start_idx:]:
            m = ev.get("method")
            p = ev.get("params", {})
            if m == "Browser.downloadWillBegin":
                names[p["guid"]] = p.get("suggestedFilename", "")
            elif m == "Browser.downloadProgress" and p.get("state") == "completed":
                guid = p["guid"]
                fp = dl_dir / guid
                if fp.is_file() and fp.stat().st_size > 0:
                    return fp, names.get(guid, "")
        cdp.eval_js("1", await_promise=False, timeout=5.0)
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for CDP download in {dl_dir} (have={list(dl_dir.iterdir())})")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    fw_dir = Path(os.environ.get("GR_FW_DIR", "/tmp/ricoh_gr_fw"))
    default_stock = fw_dir / "gr4" / "fwdc248b.bin"
    if not default_stock.is_file():
        default_stock = fw_dir / "fwdc248b.bin"
    default_fuji = Path(os.environ.get("FUJI_XHALF_FW", "/tmp/fuji_xhalf_fw/FPUPDATE.DAT"))

    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", default=repo_root / "web" / "dist", type=Path)
    ap.add_argument("--stock", default=default_stock, type=Path)
    ap.add_argument("--expected-patched-sha256", default=DEFAULT_PATCHED_SHA256)
    ap.add_argument("--expected-patched-len", default=DEFAULT_PATCHED_LEN, type=int)
    ap.add_argument("--fuji-stock", default=default_fuji if default_fuji.is_file() else None, type=Path)
    ap.add_argument("--screenshots-dir", type=Path)
    args = ap.parse_args()

    chrome = (
        os.environ.get("CHROME")
        or shutil.which("google-chrome")
        or shutil.which("chromium")
        or shutil.which("chromium-browser")
    )
    if not chrome:
        raise SystemExit("FAIL: no headless Chrome/Chromium binary found")

    handler = functools.partial(QuietSubpathHandler, dist_dir=str(args.dist.resolve()))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    origin = f"http://127.0.0.1:{port}"
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    with tempfile.TemporaryDirectory(prefix="gr4_web_e2e_") as td_s:
        td = Path(td_s)
        profile = td / "profile"
        dl_dir = td / "downloads"
        dl_dir.mkdir()
        bogus = td / "not_gr4.bin"
        bogus.write_bytes(b"wrong firmware payload" * 16)

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            dbg_port = s.getsockname()[1]

        proc = subprocess.Popen(
            [
                chrome,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--no-first-run",
                "--no-default-browser-check",
                f"--user-data-dir={profile}",
                f"--remote-debugging-port={dbg_port}",
                "--remote-allow-origins=*",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        cdp = None
        try:
            ws_url = None
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{dbg_port}/json/list", timeout=1) as r:
                        tabs = json.loads(r.read().decode("utf-8"))
                    for t in tabs:
                        if t.get("type") == "page":
                            ws_url = t["webSocketDebuggerUrl"]
                            break
                    if ws_url:
                        break
                except Exception:
                    time.sleep(0.1)
            assert ws_url, "Chrome DevTools endpoint did not come up"

            cdp = CdpClient(ws_url)
            cdp.call("Page.enable")
            cdp.call("Runtime.enable")
            cdp.call("Log.enable")
            cdp.call("Network.enable")
            cdp.call("DOM.enable")
            cdp.call(
                "Browser.setDownloadBehavior",
                {"behavior": "allowAndName", "downloadPath": str(dl_dir), "eventsEnabled": True},
            )
            cdp.call(
                "Emulation.setDeviceMetricsOverride",
                {"width": 1280, "height": 800, "deviceScaleFactor": 1, "mobile": False},
            )

            def assert_gr4_visible_step(expected_step: int) -> None:
                info = cdp.eval_js(
                    """
                    (() => {
                      const steps = [1, 2, 3, 4].map(i => ({
                        i,
                        visible: !document.getElementById('step-' + i).hidden,
                        ariaCurrent: document.getElementById('chip-step-' + i).getAttribute('aria-current'),
                      }));
                      return {
                        visibleIds: steps.filter(s => s.visible).map(s => s.i),
                        currentIds: steps.filter(s => s.ariaCurrent === 'step').map(s => s.i),
                      };
                    })()
                    """
                )
                assert info["visibleIds"] == [expected_step], (
                    f"expected strictly step {expected_step} visible, got {info}"
                )
                assert info["currentIds"] == [expected_step], (
                    f"expected aria-current='step' on chip {expected_step}, got {info}"
                )

            # 1. Root landing page links to ./ricoh-gr-iv/ and ./fujifilm-x-half/.
            cdp.call("Page.navigate", {"url": f"{origin}/camera/"})
            cdp.wait_js("Boolean(document.getElementById('link-card-ricoh-gr-iv'))", label="root link")
            links = cdp.eval_js(
                "['link-ricoh-gr-iv','link-card-ricoh-gr-iv','link-footer-ricoh-gr-iv']"
                ".map(id => document.getElementById(id)?.getAttribute('href'))"
            )
            assert links == ["./ricoh-gr-iv/"] * 3, f"bad root links: {links}"
            xhalf_links = cdp.eval_js(
                "['link-x5','link-footer-x5']"
                ".map(id => document.getElementById(id)?.getAttribute('href'))"
            )
            assert xhalf_links == ["./fujifilm-x-half/"] * 2, f"bad root xhalf links: {xhalf_links}"

            # 2. Navigate to /camera/ricoh-gr-iv/ and wait for WASM ready.
            cdp.events.clear()
            cdp.call("Page.navigate", {"url": f"{origin}/camera/ricoh-gr-iv/"})
            cdp.wait_js(
                "document.getElementById('wasm-pill')?.classList.contains('is-ok') || "
                "(document.getElementById('wasm-pill-text')?.textContent || '').toLowerCase().includes('ready')",
                timeout=30,
                label="WASM ready",
            )
            cdp.wait_js(
                "Boolean(document.getElementById('solo-cfg-preview')?.textContent?.includes('crc32='))",
                timeout=15,
                label="initial ENABLE.CFG preview",
            )
            # Wait briefly for SW registration and check PWA installability.
            cdp.wait_js("navigator.serviceWorker.getRegistration().then(r => Boolean(r))", timeout=15, label="SW reg")
            inst = cdp.call("Page.getInstallabilityErrors")
            assert inst.get("installabilityErrors", []) == [], f"PWA installability errors: {inst}"

            if args.screenshots_dir:
                args.screenshots_dir.mkdir(parents=True, exist_ok=True)
                cdp.screenshot(args.screenshots_dir / "gr4_desktop_light_step1.png")

            # Verify strictly single-step wizard, auto-verified pill, & zero redundant mandatory stock backup step.
            assert_gr4_visible_step(1)
            assert cdp.eval_js("document.getElementById('btn-save-backup') === null") is True, (
                "mandatory stock backup button must be removed from Patch flow"
            )
            assert cdp.eval_js("document.getElementById('btn-step-1-next').getAttribute('aria-disabled')") == "true"
            assert cdp.eval_js("document.getElementById('chip-step-2').disabled") is True
            assert "Waiting for stock firmware file" in cdp.eval_js(
                "document.getElementById('stock-auto-pill').textContent"
            )
            assert cdp.eval_js("document.getElementById('stock-auto-pill').classList.contains('is-ok')") is False

            # Clicking gated Step 1 Next must NOT advance, and must pulse the dropzone with a clear hint.
            cdp.eval_js("document.getElementById('btn-step-1-next').click()")
            assert_gr4_visible_step(1)
            assert cdp.eval_js("document.getElementById('stock-dropzone').classList.contains('is-attention')") is True

            # 3. Wrong file rejected; Step 1 Next stays gated and auto-pill reports error cleanly.
            cdp.set_file("#input-stock-file", bogus)
            cdp.wait_js("!document.getElementById('stock-result').hidden", label="bogus result")
            assert_gr4_visible_step(1)
            assert cdp.eval_js("document.getElementById('btn-step-1-next').getAttribute('aria-disabled')") == "true"
            assert cdp.eval_js("document.getElementById('stock-auto-pill').classList.contains('is-err')") is True
            assert cdp.eval_js("document.getElementById('chip-step-2').disabled") is True

            # 4. Drop real 38.9 MB fwdc248b.bin -> auto-pill turns green & Step 1 Next unlocks with ZERO backup download!
            cdp.set_file("#input-stock-file", args.stock.resolve())
            cdp.wait_js(
                "document.getElementById('btn-step-1-next').getAttribute('aria-disabled') === null",
                timeout=30,
                label="stock verified",
            )
            assert_gr4_visible_step(1)
            assert cdp.eval_js("document.getElementById('stock-auto-pill').classList.contains('is-ok')") is True
            assert "Stock v1.21 verified automatically" in cdp.eval_js(
                "document.getElementById('stock-auto-pill').textContent"
            )
            assert cdp.eval_js("document.getElementById('stock-tech-disclosure').open") is False

            # 5. Click Next -> Step 2 (Quick Safety Check & Choose Features).
            cdp.eval_js("document.getElementById('btn-step-1-next').click()")
            assert_gr4_visible_step(2)
            assert cdp.eval_js("document.activeElement?.id") == "heading-step-2"
            # F6: Stage-0 dry-run checkbox MUST be checked by default.
            assert cdp.eval_js("document.getElementById('cfg-dry-run').checked") is True, (
                "F6: #cfg-dry-run must default to checked (Stage-0 enable=0)"
            )
            # Legacy confusing preflight controls MUST be gone.
            for removed_id in (
                "select-model",
                "input-battery",
                "chk-sd",
                "chk-dcim",
                "chk-risk",
                "gates-summary",
                "input-relc-sha",
                "chk-tier0",
            ):
                assert cdp.eval_js(f"document.getElementById('{removed_id}') === null") is True, (
                    f"legacy confusing preflight element #{removed_id} must be removed"
                )
            # Redesigned auto-check pill, collapsed technical disclosure, and 2 jargon-free human check cards.
            assert cdp.eval_js("document.getElementById('preflight-auto-pill').classList.contains('is-ok')") is True
            assert "Stock v1.21 verified automatically" in cdp.eval_js(
                "document.getElementById('preflight-auto-pill').textContent"
            )
            assert cdp.eval_js("document.getElementById('tech-verification-disclosure').open") is False
            gr4_card_texts = cdp.eval_js(
                "Array.from(document.querySelectorAll('#step-2 .preflight-card')).map(el => el.textContent)"
            )
            assert len(gr4_card_texts) == 2, f"GR IV must have exactly 2 human preflight cards: {gr4_card_texts}"
            for txt in gr4_card_texts:
                for jargon in FORBIDDEN_CHECK_JARGON:
                    assert jargon not in txt, f"jargon {jargon!r} leaked into GR IV check label: {txt!r}"
            assert cdp.eval_js("document.getElementById('preflight-ready-count').textContent.trim()") == "0 of 2 ready"
            assert cdp.eval_js("document.getElementById('state-step-2').textContent.trim()") == "2 checks left"
            assert "Camera Information" in cdp.eval_js("document.getElementById('card-chk-model').textContent")
            for pid in ("panel-patcher", "panel-toggles", "panel-restore"):
                assert "About This Device" not in cdp.eval_js(f"document.getElementById('{pid}').textContent"), (
                    f"GR IV #{pid} must use real-camera menu path 'Camera Information', not 'About This Device'"
                )
            assert cdp.eval_js("document.getElementById('btn-step-2-next').getAttribute('aria-disabled')") == "true"
            assert "both boxes" in cdp.eval_js("document.getElementById('step-2-hint').textContent").lower()

            # Clicking gated Step 2 Next must NOT advance, and must pulse the first unchecked card (#card-chk-model).
            cdp.eval_js("document.getElementById('btn-step-2-next').click()")
            assert_gr4_visible_step(2)
            assert cdp.eval_js("document.getElementById('card-chk-model').classList.contains('is-attention')") is True

            # Click full-row Card 1 -> 1 of 2 ready, clicking Next pulses Card 2 (#card-chk-battery).
            cdp.eval_js("document.getElementById('card-chk-model').click()")
            assert cdp.eval_js("document.getElementById('chk-model').checked") is True
            assert cdp.eval_js("document.getElementById('card-chk-model').classList.contains('is-checked')") is True
            assert cdp.eval_js("document.getElementById('preflight-ready-count').textContent.trim()") == "1 of 2 ready"
            assert cdp.eval_js("document.getElementById('btn-step-2-next').getAttribute('aria-disabled')") == "true"
            if args.screenshots_dir:
                cdp.eval_js("window.scrollTo(0, 120);")
                time.sleep(0.1)
                cdp.screenshot(args.screenshots_dir / "gr4_desktop_light_step2_partial.png")
            cdp.eval_js("document.getElementById('btn-step-2-next').click()")
            assert_gr4_visible_step(2)
            assert cdp.eval_js("document.getElementById('card-chk-battery').classList.contains('is-attention')") is True
            assert "battery" in cdp.eval_js("document.getElementById('step-2-hint').textContent").lower()

            # Click full-row Card 2 -> 2 of 2 ready (green) and Step 2 Next unlocks immediately!
            cdp.eval_js("document.getElementById('card-chk-battery').click()")
            cdp.wait_js(
                "document.getElementById('btn-step-2-next').getAttribute('aria-disabled') === null",
                timeout=10,
                label="step 2 unlocked",
            )
            assert cdp.eval_js("document.getElementById('card-chk-battery').classList.contains('is-checked')") is True
            assert cdp.eval_js("document.getElementById('preflight-ready-count').textContent.trim()") == "2 of 2 ready"
            assert cdp.eval_js("document.getElementById('preflight-ready-count').classList.contains('is-ok')") is True
            assert cdp.eval_js("document.getElementById('state-step-2').textContent.trim()") == "Ready"

            # Unchecking either card re-gates Step 2 Next cleanly; re-checking unlocks it.
            cdp.eval_js("document.getElementById('card-chk-model').click()")
            assert cdp.eval_js("document.getElementById('btn-step-2-next').getAttribute('aria-disabled')") == "true"
            assert cdp.eval_js("document.getElementById('preflight-ready-count').textContent.trim()") == "1 of 2 ready"
            cdp.eval_js("document.getElementById('card-chk-model').click()")
            assert cdp.eval_js("document.getElementById('btn-step-2-next').getAttribute('aria-disabled')") is None
            assert cdp.eval_js("document.querySelectorAll('[style]').length") == 0

            if args.screenshots_dir:
                cdp.eval_js("window.scrollTo(0, 120);")
                time.sleep(0.15)
                cdp.screenshot(args.screenshots_dir / "gr4_desktop_light_step2.png")
                cdp.eval_js("document.getElementById('btn-theme').click()")
                time.sleep(0.15)
                cdp.screenshot(args.screenshots_dir / "gr4_desktop_dark_step2.png")
                cdp.eval_js("document.getElementById('btn-theme').click()")
                time.sleep(0.1)

            # Test Back -> Step 1 -> Next -> Step 2 -> Next -> Step 3.
            cdp.eval_js("document.getElementById('btn-step-2-back').click()")
            assert_gr4_visible_step(1)
            cdp.eval_js("document.getElementById('btn-step-1-next').click()")
            assert_gr4_visible_step(2)
            cdp.eval_js("document.getElementById('btn-step-2-next').click()")
            assert_gr4_visible_step(3)
            assert cdp.eval_js("document.activeElement?.id") == "heading-step-3"
            assert cdp.eval_js("document.getElementById('btn-build').disabled") is False
            assert cdp.eval_js("document.getElementById('btn-step-3-next').disabled") is True

            # 6. Build v1.21-gr4.5 in browser WebAssembly Web Worker!
            t0 = time.monotonic()
            cdp.eval_js("document.getElementById('btn-build').click()")
            cdp.wait_js(
                "!document.getElementById('step-3-ready').hidden || !document.getElementById('build-error').hidden",
                timeout=90,
                label="WASM build finish",
            )
            build_s = time.monotonic() - t0
            err_hidden = cdp.eval_js("document.getElementById('build-error').hidden")
            if not err_hidden:
                raise AssertionError(
                    "WASM build failed: " + str(cdp.eval_js("document.getElementById('build-error-msg').textContent"))
                )
            assert_gr4_visible_step(3)
            # Step 3 Next -> MUST stay locked until SD card write + read-back SHA-256 verification passes!
            assert cdp.eval_js("document.getElementById('btn-step-3-next').disabled") is True, (
                "Step 3 Next must stay disabled until SD write + read-back verification succeeds"
            )
            ui_sha = cdp.eval_js("document.getElementById('out-patched-sha').textContent.trim()")
            assert ui_sha == args.expected_patched_sha256, f"UI SHA {ui_sha} != {args.expected_patched_sha256}"
            size_time_txt = cdp.eval_js("document.getElementById('out-size-time').textContent.trim()")

            # Install in-memory FileSystemDirectoryHandle mock helper for GR IV direct SD write + fault injection.
            cdp.eval_js(
                """
                (() => {
                  function makeMemDir(name, initFiles = {}, initDirs = {}, opts = {}) {
                    const files = new Map();
                    const dirs = new Map();
                    for (const [k, v] of Object.entries(initFiles)) {
                      files.set(k, v instanceof Uint8Array ? v : new TextEncoder().encode(String(v)));
                    }
                    for (const [k, v] of Object.entries(initDirs)) {
                      dirs.set(k, v);
                    }
                    const dir = {
                      kind: 'directory',
                      name,
                      _files: files,
                      _dirs: dirs,
                      async *entries() {
                        for (const [k, d] of dirs.entries()) yield [k, d];
                        for (const [k] of files.entries()) {
                          yield [k, await dir.getFileHandle(k, { create: false })];
                        }
                      },
                      async getDirectoryHandle(seg, { create = false } = {}) {
                        if (dirs.has(seg)) return dirs.get(seg);
                        if (!create) throw new DOMException('Not found', 'NotFoundError');
                        const sub = makeMemDir(seg, {}, {}, opts);
                        dirs.set(seg, sub);
                        return sub;
                      },
                      async getFileHandle(fn, { create = false } = {}) {
                        if (!files.has(fn)) {
                          if (!create) throw new DOMException('Not found', 'NotFoundError');
                          files.set(fn, new Uint8Array(0));
                        }
                        return {
                          kind: 'file',
                          name: fn,
                          async createWritable() {
                            const chunks = [];
                            return {
                              async write(chunk) {
                                const u = chunk instanceof Uint8Array ? new Uint8Array(chunk) : new Uint8Array(await chunk.arrayBuffer());
                                chunks.push(u);
                              },
                              async close() {
                                const total = chunks.reduce((s, c) => s + c.byteLength, 0);
                                const out = new Uint8Array(total);
                                let off = 0;
                                for (const c of chunks) { out.set(c, off); off += c.byteLength; }
                                files.set(fn, out);
                              },
                              async abort() {},
                            };
                          },
                          async getFile() {
                            let bytes = files.get(fn) || new Uint8Array(0);
                            if (opts.corruptFile && fn.toLowerCase() === opts.corruptFile.toLowerCase() && bytes.byteLength > 16) {
                              bytes = new Uint8Array(bytes);
                              bytes[16] ^= 0xff;
                            }
                            return new File([bytes], fn, { type: 'application/octet-stream' });
                          },
                        };
                      },
                      async removeEntry(entryName) {
                        files.delete(entryName);
                        dirs.delete(entryName);
                      },
                    };
                    return dir;
                  }
                  window.__makeMemDir = makeMemDir;
                })()
                """
            )

            # 6a. Fault-injection test: flipped byte on read-back MUST fail verification and keep Next -> disabled!
            cdp.eval_js(
                """
                window.__corruptSd = window.__makeMemDir('SD_CORRUPT', {}, {}, { corruptFile: 'fwdc248b.bin' });
                window.showDirectoryPicker = async () => window.__corruptSd;
                document.getElementById('btn-write-sd').click();
                """
            )
            cdp.wait_js(
                "!document.getElementById('sd-status').hidden && document.getElementById('sd-status').className.includes('is-err')",
                timeout=30,
                label="corrupt-write fault detection",
            )
            assert cdp.eval_js("document.getElementById('btn-step-3-next').disabled") is True, (
                "Corrupt SD read-back MUST keep Step 3 Next disabled!"
            )
            assert "MISMATCH" in cdp.eval_js("document.getElementById('sd-verify-tbody').textContent")

            # 6b. System-root refusal test: OS root markers (bin/ + etc/) refused without writing.
            cdp.eval_js(
                """
                window.__sysRoot = window.__makeMemDir('ROOT', {}, {
                  bin: window.__makeMemDir('bin'),
                  etc: window.__makeMemDir('etc'),
                });
                window.showDirectoryPicker = async () => window.__sysRoot;
                document.getElementById('btn-write-sd').click();
                """
            )
            cdp.wait_js(
                "document.getElementById('sd-status-msg').textContent.includes('operating-system root')",
                timeout=10,
                label="system root refusal",
            )
            assert cdp.eval_js("document.getElementById('btn-step-3-next').disabled") is True

            # 6c. Happy-path Direct SD Write + Automatic Post-Write Read-Back SHA-256 Verification!
            # Seed DCIM/100RICOH/R0000001.JPG sentinel to prove DCIM/ is never touched.
            cdp.eval_js(
                """
                window.__goodSd = window.__makeMemDir('GR4_SD', {}, {
                  DCIM: window.__makeMemDir('DCIM', {}, {
                    '100RICOH': window.__makeMemDir('100RICOH', { 'R0000001.JPG': 'SENTINEL_JPEG_BYTES_GR4' }),
                  }),
                });
                window.showDirectoryPicker = async () => window.__goodSd;
                document.getElementById('btn-write-sd').click();
                """
            )
            cdp.wait_js(
                "!document.getElementById('sd-status').hidden && document.getElementById('sd-status').className.includes('is-ok')",
                timeout=30,
                label="direct SD write + auto read-back verify",
            )
            assert cdp.eval_js("document.getElementById('btn-step-3-next').disabled") is False, (
                "Step 3 Next must unlock after all 3 SD files verify byte-for-byte"
            )
            sd_check = cdp.eval_js(
                """
                (() => {
                  const sd = window.__goodSd;
                  const fw = sd._files.get('fwdc248b.bin');
                  const gr = sd._dirs.get('GR');
                  const cfg = gr && gr._files.get('ENABLE.CFG');
                  const rd = gr && gr._files.get('README.txt');
                  const dcim = sd._dirs.get('DCIM')?._dirs.get('100RICOH')?._files.get('R0000001.JPG');
                  const rows = Array.from(document.querySelectorAll('#sd-verify-tbody tr')).map(tr => tr.textContent);
                  return {
                    fwLen: fw ? fw.byteLength : -1,
                    cfgText: cfg ? new TextDecoder().decode(cfg) : '',
                    readmeText: rd ? new TextDecoder().decode(rd) : '',
                    dcimText: dcim ? new TextDecoder().decode(dcim) : '',
                    rows,
                  };
                })()
                """
            )
            assert sd_check["fwLen"] == args.expected_patched_len, sd_check
            assert sd_check["dcimText"] == "SENTINEL_JPEG_BYTES_GR4", f"DCIM sentinel damaged: {sd_check}"
            assert len(sd_check["rows"]) == 3 and all("VERIFIED" in r for r in sd_check["rows"]), sd_check["rows"]
            cfg_sd_kv = verify_enable_cfg_crc(sd_check["cfgText"])
            assert cfg_sd_kv["enable"] == "0", f"SD ENABLE.CFG must default to enable=0: {cfg_sd_kv}"
            assert "STAGE-0 DISARMED DRY-RUN (enable=0" in sd_check["readmeText"]

            # Test Re-verify SD Card button on happy-path handle too.
            cdp.eval_js("document.getElementById('btn-reverify-sd').click()")
            cdp.wait_js(
                "!document.getElementById('btn-step-3-next').disabled && document.getElementById('sd-status').className.includes('is-ok')",
                timeout=20,
                label="re-verify SD card",
            )

            if args.screenshots_dir:
                time.sleep(0.1)
                cdp.screenshot(args.screenshots_dir / "gr4_desktop_light_step3.png")

            # Also verify manual-download fallback buttons produce byte-identical CLI artifacts.
            cdp.eval_js("document.getElementById('manual-dl-disclosure').open = true")

            def click_dl(btn_id: str, expected_name: str | None = None) -> Path:
                idx = len(cdp.events)
                cdp.eval_js(f"document.getElementById('{btn_id}').click()")
                fp, sname = wait_cdp_download(cdp, dl_dir, idx, timeout=30)
                if expected_name is not None:
                    assert sname == expected_name, f"{btn_id}: got {sname!r}, want {expected_name!r}"
                return fp

            dl_fw = click_dl("btn-dl-fw", "fwdc248b.bin")
            dl_cfg = click_dl("btn-dl-cfg", "ENABLE.CFG")
            dl_readme = click_dl("btn-dl-readme", "README.txt")
            dl_receipt = click_dl("btn-dl-receipt", "ricoh-gr-iv-v1.21-gr4.5.receipt.json")
            dl_patch = click_dl("btn-dl-patch", "ricoh-gr-iv-v1.21-gr4.5.patch.json")

            assert dl_fw.stat().st_size == args.expected_patched_len, (
                f"browser fw len {dl_fw.stat().st_size} != {args.expected_patched_len}"
            )
            browser_sha = sha256_file(dl_fw)
            assert browser_sha == args.expected_patched_sha256, (
                f"browser SHA {browser_sha} != CLI SHA {args.expected_patched_sha256}"
            )
            cfg_kv = verify_enable_cfg_crc(dl_cfg.read_text("ascii"))
            assert cfg_kv["enable"] == "0", f"F6: default browser build must emit enable=0, got {cfg_kv}"
            readme_txt = dl_readme.read_text("utf-8")
            assert args.expected_patched_sha256 in readme_txt
            assert "STAGE-0 DISARMED DRY-RUN (enable=0" in readme_txt, readme_txt
            rec = json.loads(dl_receipt.read_text("utf-8"))
            assert rec["patched_packed_sha256"] == args.expected_patched_sha256
            assert rec["matches_pinned_release_sha256"] is True
            pb = json.loads(dl_patch.read_text("utf-8"))
            assert pb["zero_proprietary_bytes"] is True
            assert len(pb["rtos_hunks"]) == 62

            # Edge Case 2: Back -> change pillar toggles / dry-run -> Next -> Step 3 updates ENABLE.CFG dynamically
            # AND re-locks Next until the updated ENABLE.CFG is written & verified to SD!
            cdp.eval_js("document.getElementById('btn-step-3-back').click()")
            assert_gr4_visible_step(2)
            cdp.eval_js(
                """
                (() => {
                  const set = (id, v) => {
                    const e = document.getElementById(id);
                    e.checked = v;
                    e.dispatchEvent(new Event('change', {bubbles: true}));
                  };
                  set('cfg-dry-run', false);
                  set('cfg-wifi', false);
                })()
                """
            )
            cdp.eval_js("document.getElementById('btn-step-2-next').click()")
            assert_gr4_visible_step(3)
            cdp.wait_js(
                "document.getElementById('out-cfg-mode').textContent.includes('Armed (enable=1)')",
                timeout=10,
                label="dynamic ENABLE.CFG refresh",
            )
            assert cdp.eval_js("document.getElementById('btn-step-3-next').disabled") is True, (
                "Changing toggles after SD write must require re-writing & verifying SD"
            )
            dl_cfg_armed = click_dl("btn-dl-cfg", "ENABLE.CFG")
            armed_kv = verify_enable_cfg_crc(dl_cfg_armed.read_text("ascii"))
            assert (armed_kv["enable"], armed_kv["wifi"]) == ("1", "0"), f"dynamic cfg mismatch: {armed_kv}"
            dl_readme_armed = click_dl("btn-dl-readme", "README.txt")
            assert "Mode: ARMED (enable=1)" in dl_readme_armed.read_text("utf-8")

            # Re-write updated ENABLE.CFG to SD and verify Next unlocks cleanly.
            cdp.eval_js("document.getElementById('btn-write-sd').click()")
            cdp.wait_js(
                "!document.getElementById('btn-step-3-next').disabled && document.getElementById('sd-status').className.includes('is-ok')",
                timeout=30,
                label="re-write SD after toggle change",
            )

            # Click Next -> Step 4 (Flash on Camera & Rollback) + wireframe & post-flash 1-click checks.
            cdp.eval_js("document.getElementById('btn-step-3-next').click()")
            assert_gr4_visible_step(4)
            assert cdp.eval_js("document.activeElement?.id") == "heading-step-4"

            # Verify GR IV click-through inline SVG wireframe boot guide (NO autoplay by default,
            # step pills ABOVE <svg>, Back/Next navigation, optional Play demo toggle, and
            # 3-step click-through After Update stepper).
            wf_info = cdp.eval_js(
                """
                (() => {
                  const card = document.getElementById('boot-wireframe');
                  const svg = document.getElementById('wf-svg');
                  const pills = card ? card.querySelector('.wf-phases') : null;
                  const rect = svg ? svg.getBoundingClientRect() : null;
                  const pillsRect = pills ? pills.getBoundingClientRect() : null;
                  const box = document.getElementById('after-update-box');
                  return {
                    hasSvg: Boolean(svg && svg.tagName.toLowerCase() === 'svg'),
                    role: svg?.getAttribute('role'),
                    width: rect ? rect.width : 0,
                    height: rect ? rect.height : 0,
                    svgTop: rect ? rect.top : 0,
                    pillsBottom: pillsRect ? pillsRect.bottom : 999999,
                    mode: card?.dataset.mode,
                    phase: card?.dataset.phase,
                    running: card?.dataset.running,
                    paused: card?.dataset.paused,
                    inlineStyleCount: document.querySelectorAll('[style]').length,
                    cfwMode: box?.dataset.cfwMode,
                    postStep: box?.dataset.postStep,
                    armBtnHidden: document.getElementById('btn-step-4-arm-sd')?.hidden,
                    svgText: svg ? svg.textContent : '',
                  };
                })()
                """
            )
            assert wf_info["hasSvg"] and wf_info["role"] == "img", wf_info
            assert wf_info["width"] > 200 and wf_info["height"] > 100, wf_info
            assert wf_info["pillsBottom"] <= wf_info["svgTop"] + 4, (
                f"GR IV step pills must sit ABOVE the wireframe SVG: {wf_info}"
            )
            assert wf_info["mode"] == "flash" and wf_info["phase"] == "1", wf_info
            assert wf_info["running"] == "false" and wf_info["paused"] == "false", (
                f"GR IV wireframe must NOT autoplay by default: {wf_info}"
            )
            assert wf_info["inlineStyleCount"] == 0, f"CSP inline style violation: {wf_info}"
            assert "1.21 → 1.21" in wf_info["svgText"], wf_info["svgText"]
            assert wf_info["cfwMode"] == "armed" and wf_info["postStep"] == "1", wf_info
            assert wf_info["armBtnHidden"] is True, wf_info

            # Verify wireframe does NOT auto-advance after waiting > 3 seconds.
            time.sleep(3.1)
            assert cdp.eval_js("document.getElementById('boot-wireframe').dataset.phase") == "1", (
                "GR IV wireframe must remain on step 1 with zero autoplay after >3s"
            )
            assert cdp.eval_js("document.getElementById('boot-wireframe').dataset.running") == "false"

            # Click through phases 1 -> 2 -> 3 -> 4 via Next step -> button, and back via Back + step pills.
            for expected_ph, want_substr in ((2, "MENU"), (3, "Power"), (4, "1.21 → 1.21")):
                cdp.eval_js("document.getElementById('wf-btn-next').click()")
                st = cdp.eval_js(
                    "({p: document.getElementById('boot-wireframe').dataset.phase, c: document.getElementById('wf-caption').textContent})"
                )
                assert st["p"] == str(expected_ph), st
                assert want_substr.lower() in st["c"].lower(), st
            assert cdp.eval_js("document.getElementById('wf-btn-next').disabled") is True
            cdp.eval_js("document.getElementById('wf-btn-prev').click()")
            assert cdp.eval_js("document.getElementById('boot-wireframe').dataset.phase") == "3"
            cdp.eval_js("document.querySelector('#boot-wireframe [data-wf-phase=\"2\"]').click()")
            assert cdp.eval_js("document.getElementById('boot-wireframe').dataset.phase") == "2"

            # Click through "After update completes" 3-step stepper (1 -> 2 -> 3 -> 1).
            assert cdp.eval_js("document.getElementById('after-pane-1').hidden") is False
            assert cdp.eval_js("document.getElementById('after-pane-2').hidden") is True
            assert cdp.eval_js("document.getElementById('after-pane-3').hidden") is True
            cdp.eval_js("document.getElementById('after-btn-next').click()")
            assert cdp.eval_js("document.getElementById('after-update-box').dataset.postStep") == "2"
            assert cdp.eval_js("document.getElementById('after-pane-2').hidden") is False
            assert cdp.eval_js("document.getElementById('after-pane-1').hidden") is True
            cdp.eval_js("document.getElementById('after-btn-next').click()")
            assert cdp.eval_js("document.getElementById('after-update-box').dataset.postStep") == "3"
            assert cdp.eval_js("document.getElementById('after-pane-3').hidden") is False
            assert cdp.eval_js("document.getElementById('after-btn-next').disabled") is True
            assert "Ver.1.21-gr4.5" in cdp.eval_js("document.getElementById('after-pane-3').textContent")
            cdp.eval_js("document.getElementById('after-tab-1').click()")
            assert cdp.eval_js("document.getElementById('after-update-box').dataset.postStep") == "1"

            if args.screenshots_dir:
                # Capture Step 4 desktop light on Phase 3 (pills above SVG + After update stepper) and Phase 4
                cdp.eval_js("document.querySelector('#boot-wireframe [data-wf-phase=\"3\"]').click(); window.scrollTo(0, 140);")
                time.sleep(0.15)
                cdp.screenshot(args.screenshots_dir / "gr4_desktop_light_step4.png")
                cdp.eval_js("document.querySelector('#boot-wireframe [data-wf-phase=\"4\"]').click(); document.getElementById('after-update-box').scrollIntoView({block:'center'});")
                time.sleep(0.15)
                cdp.screenshot(args.screenshots_dir / "gr4_desktop_light_step4_p4.png")

            # Mode switcher: Flash / Restore (MENU + Power) <-> Bypass to Stock (PLAY + Power)
            cdp.eval_js("document.getElementById('wf-mode-bypass').click()")
            bypass_st = cdp.eval_js(
                """
                ({
                  mode: document.getElementById('boot-wireframe').dataset.mode,
                  phase: document.getElementById('boot-wireframe').dataset.phase,
                  p2Label: document.querySelector('#boot-wireframe [data-wf-phase="2"] .wf-phase-label').textContent,
                  caption: document.getElementById('wf-caption').textContent,
                })
                """
            )
            assert bypass_st["mode"] == "bypass" and bypass_st["phase"] == "1", bypass_st
            assert "PLAY" in bypass_st["p2Label"], bypass_st
            cdp.eval_js("document.getElementById('wf-mode-flash').click()")
            assert cdp.eval_js("document.getElementById('boot-wireframe').dataset.mode") == "flash"

            # Optional Play demo / Stop demo toggle + prefers-reduced-motion stop.
            assert cdp.eval_js("document.getElementById('wf-btn-toggle').textContent.trim()") == "Play demo"
            cdp.eval_js("document.getElementById('wf-btn-toggle').click()")
            assert cdp.eval_js("document.getElementById('boot-wireframe').dataset.running") == "true"
            assert cdp.eval_js("document.getElementById('wf-btn-toggle').textContent.trim()") == "Stop demo"
            cdp.call(
                "Emulation.setEmulatedMedia",
                {"features": [{"name": "prefers-reduced-motion", "value": "reduce"}]},
            )
            cdp.wait_js(
                "document.getElementById('boot-wireframe').dataset.paused === 'true' && document.getElementById('boot-wireframe').dataset.running === 'false'",
                timeout=5,
                label="GR IV prefers-reduced-motion stop demo",
            )
            cdp.call(
                "Emulation.setEmulatedMedia",
                {"features": [{"name": "prefers-reduced-motion", "value": "no-preference"}]},
            )
            cdp.wait_js(
                "document.getElementById('boot-wireframe').dataset.paused === 'false' && document.getElementById('boot-wireframe').dataset.running === 'false'",
                timeout=5,
                label="GR IV stays manual after reduced-motion cleared",
            )

            # Desktop Dark + Mobile Light screenshots of Step 4 + zero overflow check on Step 4!
            if args.screenshots_dir:
                cdp.eval_js("document.getElementById('btn-theme').click(); document.querySelector('#boot-wireframe [data-wf-phase=\"3\"]').click(); window.scrollTo(0, 140);")
                time.sleep(0.15)
                cdp.screenshot(args.screenshots_dir / "gr4_desktop_dark_step4.png")
                cdp.call(
                    "Emulation.setDeviceMetricsOverride",
                    {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True},
                )
                cdp.eval_js("document.getElementById('btn-theme').click(); document.getElementById('boot-wireframe').scrollIntoView({block:'start'});")
                time.sleep(0.15)
                ov_s4_mob = cdp.eval_js(
                    "({sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth})"
                )
                assert ov_s4_mob["sw"] <= ov_s4_mob["cw"] + 1, f"GR IV Step 4 mobile overflow: {ov_s4_mob}"
                cdp.screenshot(args.screenshots_dir / "gr4_mobile_light_step4.png")
                cdp.call(
                    "Emulation.setDeviceMetricsOverride",
                    {"width": 1280, "height": 800, "deviceScaleFactor": 1, "mobile": False},
                )

            # Timer hygiene: starting demo then leaving Step 4 MUST stop the interval (`data-running === "false"`).
            cdp.eval_js("document.getElementById('wf-btn-toggle').click()")
            assert cdp.eval_js("document.getElementById('boot-wireframe').dataset.running") == "true"
            cdp.eval_js("document.getElementById('btn-step-4-back').click()")
            assert_gr4_visible_step(3)
            assert cdp.eval_js("document.getElementById('boot-wireframe').dataset.running") == "false", (
                "Boot wireframe timer must pause when leaving Step 4"
            )

            # Dry-Run Step 4 context-aware mode + 1-click "Clean Up & Arm SD Card" button!
            cdp.eval_js("document.getElementById('btn-step-3-back').click()")
            assert_gr4_visible_step(2)
            cdp.eval_js(
                """
                (() => {
                  const e = document.getElementById('cfg-dry-run');
                  e.checked = true;
                  e.dispatchEvent(new Event('change', {bubbles: true}));
                })()
                """
            )
            cdp.eval_js("document.getElementById('btn-step-2-next').click()")
            assert_gr4_visible_step(3)
            cdp.wait_js(
                "document.getElementById('out-cfg-mode').textContent.includes('Stage-0')",
                timeout=10,
                label="back to Stage-0 dry-run",
            )
            cdp.eval_js("document.getElementById('btn-write-sd').click()")
            cdp.wait_js(
                "!document.getElementById('btn-step-3-next').disabled && document.getElementById('sd-status').className.includes('is-ok')",
                timeout=30,
                label="re-write dry-run SD",
            )
            cdp.eval_js("document.getElementById('btn-step-3-next').click()")
            assert_gr4_visible_step(4)
            dry_box = cdp.eval_js(
                """
                ({
                  cfwMode: document.getElementById('after-update-box').dataset.cfwMode,
                  armBtnHidden: document.getElementById('btn-step-4-arm-sd').hidden,
                  badge: document.getElementById('after-expected-badge').textContent,
                })
                """
            )
            assert dry_box == {
                "cfwMode": "dry-run",
                "armBtnHidden": False,
                "badge": "gr4.5 OFF:0",
            }, dry_box
            # Click 1-button "Clean Up & Arm SD Card" on Step 4!
            cdp.eval_js("document.getElementById('after-tab-1').click(); document.getElementById('btn-step-4-arm-sd').click()")
            cdp.wait_js(
                "!document.getElementById('step-4-sd-verify-wrap').hidden && document.getElementById('step-4-remove-status').className.includes('is-ok')",
                timeout=15,
                label="Step 4 1-click remove fwdc248b.bin & arm features",
            )
            # User MUST stay on Step 4, fwdc248b.bin must be removed, GR/ENABLE.CFG must be enable=1, DCIM intact!
            assert_gr4_visible_step(4)
            s4_sd = cdp.eval_js(
                """
                (() => {
                  const sd = window.__goodSd;
                  const hasFw = sd._files.has('fwdc248b.bin');
                  const cfgBytes = sd._dirs.get('GR')?._files.get('ENABLE.CFG');
                  const dcim = sd._dirs.get('DCIM')?._dirs.get('100RICOH')?._files.get('R0000001.JPG');
                  return {
                    hasFw,
                    cfgText: cfgBytes ? new TextDecoder().decode(cfgBytes) : '',
                    dcimText: dcim ? new TextDecoder().decode(dcim) : '',
                    rows: Array.from(document.querySelectorAll('#step-4-sd-verify-tbody tr')).map(tr => tr.textContent),
                    cfwMode: document.getElementById('after-update-box').dataset.cfwMode,
                    badge: document.getElementById('after-expected-badge').textContent,
                  };
                })()
                """
            )
            assert s4_sd["hasFw"] is False, f"fwdc248b.bin must be deleted by Step 4 button: {s4_sd}"
            s4_kv = verify_enable_cfg_crc(s4_sd["cfgText"])
            assert s4_kv["enable"] == "1" and s4_kv["wifi"] == "0", s4_kv
            assert s4_sd["dcimText"] == "SENTINEL_JPEG_BYTES_GR4", s4_sd
            assert any("REMOVED" in r for r in s4_sd["rows"]) and any("VERIFIED (enable=1)" in r for r in s4_sd["rows"]), s4_sd["rows"]
            assert all("NaN" not in r for r in s4_sd["rows"]), f"unexpected NaN in Step 4 verify table: {s4_sd['rows']}"
            assert s4_sd["cfwMode"] == "armed", s4_sd
            assert s4_sd["badge"] == "Ver.1.21-gr4.5", s4_sd
            if args.screenshots_dir:
                cdp.eval_js("document.getElementById('after-update-box').scrollIntoView({block:'center'});")
                time.sleep(0.15)
                cdp.screenshot(args.screenshots_dir / "gr4_desktop_light_step4_after_arm.png")

            # Re-write Step 3 SD so subsequent cross-tab Toggles/Restore invalidation checks see state.sdVerified === true!
            cdp.eval_js("document.getElementById('btn-step-4-back').click()")
            assert_gr4_visible_step(3)
            cdp.eval_js("document.getElementById('btn-write-sd').click()")
            cdp.wait_js(
                "!document.getElementById('btn-step-3-next').disabled && document.getElementById('sd-status').className.includes('is-ok')",
                timeout=30,
                label="re-stage Step 3 before cross-tab checks",
            )

            # Cross-tab P1 checks while state.build is active:
            # (a) Toggles tab stale-handle recovery (simulate ejected SD handle throwing NotFoundError,
            #     auto-clearing cached handle, re-opening showDirectoryPicker, and succeeding on fresh handle)
            # (b) Cross-tab sdVerified invalidation when Toggles writes a different ENABLE.CFG (enable=0 vs armed enable=1)
            cdp.eval_js("document.getElementById('tab-toggles').click()")
            cdp.wait_js("!document.getElementById('panel-toggles').hidden", label="toggles tab (cross-tab)")
            cdp.eval_js(
                """
                (() => {
                  const origEntries = window.__goodSd.entries.bind(window.__goodSd);
                  let tripped = false;
                  window.__pickerCalls = 0;
                  window.__goodSd.entries = async function* () {
                    if (!tripped) {
                      tripped = true;
                      throw new DOMException('Handle ejected', 'NotFoundError');
                    }
                    yield* origEntries();
                  };
                  window.__freshSd = window.__makeMemDir('GR4_SD_REMOUNTED', {}, {
                    DCIM: window.__makeMemDir('DCIM', {}, {
                      '100RICOH': window.__makeMemDir('100RICOH', { 'R0000001.JPG': 'SENTINEL_JPEG_BYTES_GR4' }),
                    }),
                  });
                  window.showDirectoryPicker = async () => {
                    window.__pickerCalls += 1;
                    return window.__freshSd;
                  };
                  const e = document.getElementById('solo-dry-run');
                  e.checked = true;
                  e.dispatchEvent(new Event('change', {bubbles: true}));
                })()
                """
            )
            cdp.wait_js("document.getElementById('solo-cfg-preview').textContent.includes('enable=0\\n')")
            cdp.eval_js("document.getElementById('btn-solo-write-sd').click()")
            cdp.wait_js(
                "!document.getElementById('solo-sd-verify-wrap').hidden && document.getElementById('solo-verify-result').className.includes('is-ok')",
                timeout=15,
                label="stale-handle recovery in Toggles SD write",
            )
            assert cdp.eval_js("window.__pickerCalls") == 1, "Stale handle must trigger fresh showDirectoryPicker"
            # Cross-tab invalidation: Step 3 (which was armed enable=1) MUST now have Next disabled!
            assert cdp.eval_js("document.getElementById('btn-step-3-next').disabled") is True, (
                "Writing different ENABLE.CFG from Toggles must invalidate Step 3 sdVerified"
            )
            assert "Toggles tab" in cdp.eval_js("document.getElementById('sd-status-title').textContent")

            # Re-verify Step 3 on freshSd so we can also test Restore cross-tab invalidation!
            cdp.eval_js("document.getElementById('tab-patcher').click()")
            cdp.wait_js("!document.getElementById('panel-patcher').hidden", label="back to patch")
            cdp.eval_js("document.getElementById('btn-write-sd').click()")
            cdp.wait_js(
                "!document.getElementById('btn-step-3-next').disabled && document.getElementById('sd-status').className.includes('is-ok')",
                timeout=30,
                label="re-verify step 3 before restore cross-tab check",
            )
            # Now switch to Restore tab and write stock v1.21 -> must remove GR/ENABLE.CFG, preserve DCIM, AND invalidate Step 3!
            cdp.eval_js("document.getElementById('tab-restore').click()")
            cdp.wait_js("!document.getElementById('panel-restore').hidden", label="restore tab (cross-tab)")
            cdp.eval_js("document.getElementById('btn-restore-write-sd').click()")
            cdp.wait_js(
                "!document.getElementById('restore-sd-status').hidden && document.getElementById('restore-sd-status').className.includes('is-ok')",
                timeout=30,
                label="restore direct SD write (cross-tab)",
            )
            assert cdp.eval_js("document.getElementById('btn-step-3-next').disabled") is True, (
                "Writing stock firmware from Restore tab must invalidate Step 3 sdVerified"
            )
            assert "Restore tab" in cdp.eval_js("document.getElementById('sd-status-title').textContent")
            restore_cross = cdp.eval_js(
                """
                (() => {
                  const sd = window.__freshSd;
                  const fw = sd._files.get('fwdc248b.bin');
                  const gr = sd._dirs.get('GR');
                  const hasCfg = gr ? gr._files.has('ENABLE.CFG') : false;
                  const dcim = sd._dirs.get('DCIM')?._dirs.get('100RICOH')?._files.get('R0000001.JPG');
                  return {
                    fwLen: fw ? fw.byteLength : -1,
                    hasCfg,
                    dcimText: dcim ? new TextDecoder().decode(dcim) : '',
                    rows: Array.from(document.querySelectorAll('#restore-sd-verify-tbody tr')).map(tr => tr.textContent),
                  };
                })()
                """
            )
            assert restore_cross["fwLen"] == STOCK_LEN, restore_cross
            assert restore_cross["hasCfg"] is False, restore_cross
            assert restore_cross["dcimText"] == "SENTINEL_JPEG_BYTES_GR4", restore_cross
            assert any("VERIFIED STOCK" in r for r in restore_cross["rows"]) and any("ABSENT" in r for r in restore_cross["rows"])

            # Return to Patch tab -> completed step-bar click jumps straight back to Step 1.
            cdp.eval_js("document.getElementById('tab-patcher').click()")
            cdp.wait_js("!document.getElementById('panel-patcher').hidden", label="patch tab for edge case 1")
            cdp.eval_js("document.getElementById('chip-step-1').click()")
            assert_gr4_visible_step(1)
            # Edge Case 1: re-uploading bogus file resets downstream build & locks Steps 2-4.
            cdp.set_file("#input-stock-file", bogus)
            cdp.wait_js(
                "document.getElementById('btn-step-1-next').getAttribute('aria-disabled') === 'true'",
                timeout=10,
                label="re-upload reset",
            )
            assert cdp.eval_js("document.getElementById('chip-step-2').disabled") is True
            assert cdp.eval_js("document.getElementById('chip-step-3').disabled") is True
            assert cdp.eval_js("document.getElementById('chip-step-4').disabled") is True
            assert cdp.eval_js("document.getElementById('step-3-ready').hidden") is True
            # Restore valid stock file on Step 1 so theme/mobile screenshots show a crisp active state.
            cdp.set_file("#input-stock-file", args.stock.resolve())
            cdp.wait_js(
                "document.getElementById('btn-step-1-next').getAttribute('aria-disabled') === null",
                timeout=30,
                label="re-verify stock",
            )

            # 7. Standalone Update Toggles Only tab: all 16 subsets + dry-run + verify upload.
            cdp.eval_js("document.getElementById('tab-toggles').click()")
            cdp.wait_js("!document.getElementById('panel-toggles').hidden", label="toggles tab")
            for mask in range(16):
                af, ui, bt, wf = bool(mask & 1), bool(mask & 2), bool(mask & 4), bool(mask & 8)
                cdp.eval_js(
                    f"""
                    (() => {{
                      const set = (id, v) => {{
                        const e = document.getElementById(id);
                        e.checked = v;
                        e.dispatchEvent(new Event('change', {{bubbles: true}}));
                      }};
                      set('solo-dry-run', false);
                      set('solo-af', {str(af).lower()});
                      set('solo-ui', {str(ui).lower()});
                      set('solo-batt', {str(bt).lower()});
                      set('solo-wifi', {str(wf).lower()});
                    }})()
                    """
                )
                want_lines = (
                    f"enable=1\\naf={int(af)}\\ninstant_ui={int(ui)}\\nbattery={int(bt)}\\nwifi={int(wf)}\\n"
                )
                cdp.wait_js(
                    f"document.getElementById('solo-cfg-preview').textContent.includes('{want_lines}')",
                    timeout=5,
                    label=f"solo mask {mask}",
                )
                kv = verify_enable_cfg_crc(cdp.eval_js("document.getElementById('solo-cfg-preview').textContent"))
                assert (kv["enable"], kv["af"], kv["instant_ui"], kv["battery"], kv["wifi"]) == (
                    "1", str(int(af)), str(int(ui)), str(int(bt)), str(int(wf))
                )
            # Dry-run toggle.
            cdp.eval_js(
                "{ const e=document.getElementById('solo-dry-run'); e.checked=true; e.dispatchEvent(new Event('change',{bubbles:true})); }"
            )
            cdp.wait_js("document.getElementById('solo-cfg-preview').textContent.includes('enable=0\\n')")
            verify_enable_cfg_crc(cdp.eval_js("document.getElementById('solo-cfg-preview').textContent"))

            # Verify valid & tampered ENABLE.CFG upload.
            cdp.set_file("#input-verify-cfg", dl_cfg)
            cdp.wait_js("!document.getElementById('solo-verify-result').hidden", label="verify cfg ok")
            bad_cfg = td / "bad.cfg"
            bad_cfg.write_text(dl_cfg.read_text("ascii").replace("wifi=1", "wifi=0"), encoding="ascii")
            cdp.set_file("#input-verify-cfg", bad_cfg)
            cdp.wait_js(
                "document.getElementById('solo-verify-result').className.includes('err') || "
                "document.getElementById('solo-verify-result').className.includes('bad') || "
                "document.getElementById('solo-verify-title').textContent.toLowerCase().includes('invalid') || "
                "document.getElementById('solo-verify-title').textContent.toLowerCase().includes('fail')",
                label="verify cfg bad",
            )

            # Direct SD write on Toggles tab (reuses connected SD handle, verifies SHA-256 + CRC-32).
            cdp.eval_js("document.getElementById('btn-solo-write-sd').click()")
            cdp.wait_js(
                "!document.getElementById('solo-sd-verify-wrap').hidden && document.getElementById('solo-verify-result').className.includes('is-ok')",
                timeout=15,
                label="toggles direct SD write + verify",
            )

            # 8. One-step Stock Restore tab (direct SD write + remove ENABLE.CFG + DCIM untouched + optional ZIP + 3-step post-restore stepper).
            cdp.eval_js("document.getElementById('tab-restore').click()")
            cdp.wait_js("!document.getElementById('panel-restore').hidden", label="restore tab")
            assert cdp.eval_js("document.getElementById('restore-after-box').dataset.postStep") == "1"
            cdp.eval_js("document.querySelector('#restore-after-box .post-nav-next').click()")
            assert cdp.eval_js("document.getElementById('restore-after-box').dataset.postStep") == "2"
            cdp.eval_js("document.querySelector('#restore-after-box .post-nav-next').click()")
            assert cdp.eval_js("document.getElementById('restore-after-box').dataset.postStep") == "3"
            assert "Ver. 1.21" in cdp.eval_js("document.getElementById('restore-after-pane-3').textContent")
            cdp.eval_js("document.getElementById('restore-after-tab-1').click()")
            assert cdp.eval_js("document.getElementById('restore-after-box').dataset.postStep") == "1"
            cdp.set_file("#input-restore-file", args.stock.resolve())
            cdp.wait_js("!document.getElementById('btn-dl-restore').disabled", timeout=30, label="restore ready")
            cdp.eval_js("document.getElementById('btn-restore-write-sd').click()")
            cdp.wait_js(
                "!document.getElementById('restore-sd-status').hidden && document.getElementById('restore-sd-status').className.includes('is-ok')",
                timeout=30,
                label="restore direct SD write + verify",
            )
            restore_sd_check = cdp.eval_js(
                """
                (() => {
                  const sd = window.__freshSd;
                  const fw = sd._files.get('fwdc248b.bin');
                  const gr = sd._dirs.get('GR');
                  const hasCfg = gr ? gr._files.has('ENABLE.CFG') : false;
                  const dcim = sd._dirs.get('DCIM')?._dirs.get('100RICOH')?._files.get('R0000001.JPG');
                  return {
                    fwLen: fw ? fw.byteLength : -1,
                    hasCfg,
                    dcimText: dcim ? new TextDecoder().decode(dcim) : '',
                    rows: Array.from(document.querySelectorAll('#restore-sd-verify-tbody tr')).map(tr => tr.textContent),
                  };
                })()
                """
            )
            assert restore_sd_check["fwLen"] == STOCK_LEN, restore_sd_check
            assert restore_sd_check["hasCfg"] is False, f"Restore must remove GR/ENABLE.CFG: {restore_sd_check}"
            assert restore_sd_check["dcimText"] == "SENTINEL_JPEG_BYTES_GR4", restore_sd_check
            assert any("VERIFIED STOCK" in r for r in restore_sd_check["rows"]) and any("ABSENT" in r for r in restore_sd_check["rows"])
            dl_restored = click_dl("btn-dl-restore")
            assert dl_restored.stat().st_size == STOCK_LEN
            assert sha256_file(dl_restored) == STOCK_SHA256
            backup_zip = click_dl("btn-dl-restore-zip", "ricoh-gr-iv-v1.21-stock-backup.zip")
            assert backup_zip.stat().st_size > STOCK_LEN

            # 9. Audit & Partition Diff tab.
            cdp.eval_js("document.getElementById('tab-audit').click()")
            cdp.wait_js("!document.getElementById('panel-audit').hidden", label="audit tab")
            counts = cdp.eval_js(
                """
                ({
                  parts: document.querySelectorAll('#audit-parts-tbody tr').length,
                  inv: document.querySelectorAll('#audit-inv-tbody tr').length,
                  hunks: document.querySelectorAll('#audit-hunks-tbody tr').length,
                  fw: document.querySelectorAll('#audit-fw-tbody tr').length,
                  fenced: document.getElementById('stat-fenced-parts').textContent.trim(),
                  reg: document.getElementById('stat-reg-files').textContent.trim(),
                })
                """
            )
            assert counts["parts"] == 13 and counts["inv"] == 6 and counts["hunks"] == 62 and counts["fw"] == 25, counts
            assert "11/13" in counts["fenced"].replace(" ", "") and "0/25" in counts["reg"].replace(" ", ""), counts

            # 10. Changelog tab.
            cdp.eval_js("document.getElementById('tab-changelog').click()")
            cdp.wait_js("!document.getElementById('panel-changelog').hidden", label="changelog tab")
            cl_txt = cdp.eval_js("document.getElementById('changelog-body').textContent")
            assert "v1.21-gr4.5" in cl_txt and args.expected_patched_sha256 in cl_txt
            assert "PENDING_AF_STAMP" not in cl_txt

            # 11. Theme toggle + desktop (1280x800) & mobile (390x844) zero horizontal overflow.
            cdp.eval_js("document.getElementById('tab-patcher').click(); window.scrollTo(0, 0);")
            t_before = cdp.eval_js("document.documentElement.getAttribute('data-theme')")
            cdp.eval_js("document.getElementById('btn-theme').click()")
            t_after = cdp.eval_js("document.documentElement.getAttribute('data-theme')")
            assert t_before != t_after, f"theme did not toggle: {t_before}"
            if args.screenshots_dir:
                time.sleep(0.2)
                cdp.screenshot(args.screenshots_dir / "gr4_desktop_dark_step1.png")

            for w, h, mob in ((1280, 800, False), (390, 844, True)):
                cdp.call(
                    "Emulation.setDeviceMetricsOverride",
                    {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": mob},
                )
                for tab_id in ("tab-patcher", "tab-toggles", "tab-restore", "tab-audit", "tab-changelog"):
                    cdp.eval_js(f"document.getElementById('{tab_id}').click()")
                    time.sleep(0.05)
                    ov = cdp.eval_js(
                        "({sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth})"
                    )
                    assert ov["sw"] <= ov["cw"] + 1, f"horizontal overflow at {w}x{h} {tab_id}: {ov}"
            if args.screenshots_dir:
                cdp.eval_js("document.getElementById('tab-patcher').click(); document.getElementById('btn-theme').click(); window.scrollTo(0,0);")
                time.sleep(0.2)
                cdp.screenshot(args.screenshots_dir / "gr4_mobile_light_step1.png")
                cdp.eval_js("document.getElementById('btn-step-1-next').click(); window.scrollTo(0,0);")
                time.sleep(0.2)
                cdp.screenshot(args.screenshots_dir / "gr4_mobile_light_step2.png")

            # 12. Fujifilm X half single-step wizard + tabbed Tools/Changelog verification.
            cdp.call(
                "Emulation.setDeviceMetricsOverride",
                {"width": 1280, "height": 800, "deviceScaleFactor": 1, "mobile": False},
            )
            cdp.call("Page.navigate", {"url": f"{origin}/camera/fujifilm-x-half/"})
            cdp.wait_js(
                "document.documentElement.dataset.x5Ready === '1'",
                timeout=30,
                label="X half WASM ready",
            )
            xhalf_inst = cdp.call("Page.getInstallabilityErrors")
            assert xhalf_inst.get("installabilityErrors", []) == [], f"X half PWA errors: {xhalf_inst}"

            def assert_xhalf_visible_step(expected_step: str) -> None:
                info = cdp.eval_js(
                    """
                    (() => {
                      const steps = ['prepare','install','ready'].map(s => ({
                        s,
                        visible: !document.getElementById('panel-' + s).hidden,
                        ariaCurrent: document.getElementById('tab-' + s).getAttribute('aria-current'),
                      }));
                      return {
                        visibleIds: steps.filter(x => x.visible).map(x => x.s),
                        currentIds: steps.filter(x => x.ariaCurrent === 'step').map(x => x.s),
                        toolsHidden: document.getElementById('view-panel-tools').hidden,
                        changelogHidden: document.getElementById('view-panel-changelog').hidden,
                      };
                    })()
                    """
                )
                assert info["visibleIds"] == [expected_step], f"X half visible steps: {info}"
                assert info["currentIds"] == [expected_step], f"X half aria-current: {info}"
                assert info["toolsHidden"] is True and info["changelogHidden"] is True, (
                    f"X half secondary views must not stack below Setup wizard: {info}"
                )

            assert_xhalf_visible_step("prepare")
            assert cdp.eval_js("document.getElementById('btn-step-prepare-next').getAttribute('aria-disabled')") == "true"
            assert "Waiting for stock firmware file" in cdp.eval_js(
                "document.getElementById('fw-auto-pill').textContent"
            )
            assert cdp.eval_js("document.getElementById('fw-auto-pill').classList.contains('is-ok')") is False
            # Clicking gated Step 1 Next stays on Step 1 and pulses the dropzone.
            cdp.eval_js("document.getElementById('btn-step-prepare-next').click()")
            assert_xhalf_visible_step("prepare")
            assert cdp.eval_js("document.getElementById('fw-dropzone').classList.contains('is-attention')") is True
            if args.screenshots_dir:
                time.sleep(0.15)
                cdp.screenshot(args.screenshots_dir / "xhalf_desktop_light_step1.png")

            xhalf_steps_tested = "step1-gated"
            if args.fuji_stock and args.fuji_stock.is_file():
                cdp.set_file("#input-fw-file", args.fuji_stock.resolve())
                cdp.wait_js(
                    "!document.getElementById('btn-prep-sd').disabled",
                    timeout=45,
                    label="X half Ver. 2.00 verified",
                )
                assert cdp.eval_js("document.getElementById('fw-auto-pill').classList.contains('is-ok')") is True
                assert "Stock v2.00 verified automatically" in cdp.eval_js(
                    "document.getElementById('fw-auto-pill').textContent"
                )
                # Next -> MUST remain gated until SD card write + read-back SHA-256 verification completes!
                assert cdp.eval_js("document.getElementById('btn-step-prepare-next').getAttribute('aria-disabled')") == "true", (
                    "X half Step 1 Next must stay gated until SD write + read-back SHA-256 passes"
                )
                cdp.eval_js("document.getElementById('btn-step-prepare-next').click()")
                assert_xhalf_visible_step("prepare")
                assert cdp.eval_js("document.getElementById('btn-prep-sd').classList.contains('is-attention')") is True
                # Use native Chromium OPFS (real structured-cloneable FileSystemDirectoryHandle!) as showDirectoryPicker,
                # seeding a DCIM sentinel to confirm photos are untouched!
                cdp.eval_js(
                    """
                    (async () => {
                      const root = await navigator.storage.getDirectory();
                      for await (const [n] of root.entries()) {
                        await root.removeEntry(n, { recursive: true });
                      }
                      const dcim = await root.getDirectoryHandle('DCIM', { create: true });
                      const sub = await dcim.getDirectoryHandle('100_FUJI', { create: true });
                      const f = await sub.getFileHandle('DSCF0001.JPG', { create: true });
                      const w = await f.createWritable();
                      await w.write(new TextEncoder().encode('SENTINEL_FUJI_JPG'));
                      await w.close();
                      window.showDirectoryPicker = async () => root;
                    })()
                    """
                )
                cdp.eval_js("document.getElementById('btn-prep-sd').click()")
                cdp.wait_js(
                    "document.getElementById('btn-step-prepare-next').getAttribute('aria-disabled') === null",
                    timeout=120,
                    label="X half direct SD write + auto G6 read-back SHA-256",
                )
                xhalf_sd = cdp.eval_js(
                    """
                    (async () => {
                      const root = await navigator.storage.getDirectory();
                      const dcim = await root.getDirectoryHandle('DCIM');
                      const sub = await dcim.getDirectoryHandle('100_FUJI');
                      const f = await sub.getFileHandle('DSCF0001.JPG');
                      const dcimText = await (await f.getFile()).text();
                      const rows = Array.from(document.querySelectorAll('#sd-verify-tbody tr')).map(tr => tr.textContent);
                      return { dcimText, rows };
                    })()
                    """
                )
                assert xhalf_sd["dcimText"] == "SENTINEL_FUJI_JPG", xhalf_sd
                assert len(xhalf_sd["rows"]) == 3 and all("VERIFIED" in r for r in xhalf_sd["rows"]), xhalf_sd["rows"]
                if args.screenshots_dir:
                    time.sleep(0.15)
                    cdp.screenshot(args.screenshots_dir / "xhalf_desktop_light_step1_verified.png")

                cdp.eval_js("document.getElementById('btn-step-prepare-next').click()")
                assert_xhalf_visible_step("install")
                assert cdp.eval_js("document.activeElement?.id") == "heading-install"

                # Verify redesigned X half preflight UX in Step 2 (Unlock & install):
                # 1) Legacy unclickable gate-strip & legalese box removed.
                for removed_id in ("gate-fw", "gate-sd", "gate-backup", "gate-raw", "chk-risk-ack"):
                    assert cdp.eval_js(f"document.getElementById('{removed_id}') === null") is True, (
                        f"legacy X half preflight element #{removed_id} must be removed"
                    )
                # 2) Auto-verified pill green, technical details collapsed, 2 jargon-free human check cards.
                assert cdp.eval_js("document.getElementById('x5-auto-pill').classList.contains('is-ok')") is True
                assert "Stock v2.00" in cdp.eval_js("document.getElementById('x5-auto-pill').textContent")
                assert cdp.eval_js("document.getElementById('x5-tech-details').open") is False
                x5_card_texts = cdp.eval_js(
                    "Array.from(document.querySelectorAll('#panel-install .preflight-card')).map(el => el.textContent)"
                )
                assert len(x5_card_texts) == 2, f"X half must have exactly 2 human preflight cards: {x5_card_texts}"
                for txt in x5_card_texts:
                    for jargon in FORBIDDEN_CHECK_JARGON:
                        assert jargon not in txt, f"jargon {jargon!r} leaked into X half check label: {txt!r}"
                assert cdp.eval_js("document.getElementById('x5-preflight-count').textContent.trim()") == "0 of 2 ready"
                assert cdp.eval_js("document.getElementById('btn-run-install').getAttribute('aria-disabled')") == "true"

                # 3) Clicking gated Unlock camera pulses first unchecked card, then second, then backup button.
                cdp.eval_js("document.getElementById('btn-run-install').click()")
                assert cdp.eval_js("document.getElementById('card-chk-model-version').classList.contains('is-attention')") is True
                cdp.eval_js("document.getElementById('card-chk-model-version').click()")
                assert cdp.eval_js("document.getElementById('chk-model-version').checked") is True
                assert cdp.eval_js("document.getElementById('card-chk-model-version').classList.contains('is-checked')") is True
                assert cdp.eval_js("document.getElementById('x5-preflight-count').textContent.trim()") == "1 of 2 ready"
                if args.screenshots_dir:
                    cdp.eval_js("document.getElementById('x5-auto-pill').scrollIntoView({block: 'start'});")
                    time.sleep(0.1)
                    cdp.screenshot(args.screenshots_dir / "xhalf_desktop_light_step2_partial.png")
                cdp.eval_js("document.getElementById('btn-run-install').click()")
                assert cdp.eval_js("document.getElementById('card-chk-battery-ready').classList.contains('is-attention')") is True
                cdp.eval_js("document.getElementById('card-chk-battery-ready').click()")
                assert cdp.eval_js("document.getElementById('chk-battery-ready').checked") is True
                assert cdp.eval_js("document.getElementById('card-chk-battery-ready').classList.contains('is-checked')") is True
                assert cdp.eval_js("document.getElementById('x5-preflight-count').textContent.trim()") == "2 of 2 ready"
                assert cdp.eval_js("document.getElementById('x5-preflight-count').classList.contains('is-ok')") is True
                assert "save your camera backup" in cdp.eval_js(
                    "document.getElementById('install-gate-hint').textContent"
                ).lower()
                assert cdp.eval_js("document.querySelectorAll('[style]').length") == 0

                if args.screenshots_dir:
                    cdp.eval_js("document.getElementById('x5-auto-pill').scrollIntoView({block: 'start'});")
                    time.sleep(0.15)
                    cdp.screenshot(args.screenshots_dir / "xhalf_desktop_light_step2.png")
                    cdp.call(
                        "Emulation.setEmulatedMedia",
                        {"features": [{"name": "prefers-color-scheme", "value": "dark"}]},
                    )
                    time.sleep(0.15)
                    cdp.screenshot(args.screenshots_dir / "xhalf_desktop_dark_step2.png")
                    cdp.call(
                        "Emulation.setEmulatedMedia",
                        {"features": [{"name": "prefers-color-scheme", "value": "light"}]},
                    )
                    cdp.call(
                        "Emulation.setDeviceMetricsOverride",
                        {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True},
                    )
                    cdp.eval_js("document.getElementById('x5-auto-pill').scrollIntoView({block: 'start'});")
                    time.sleep(0.15)
                    ov_x5_s2 = cdp.eval_js(
                        "({sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth})"
                    )
                    assert ov_x5_s2["sw"] <= ov_x5_s2["cw"] + 1, f"X half Step 2 mobile overflow: {ov_x5_s2}"
                    cdp.screenshot(args.screenshots_dir / "xhalf_mobile_light_step2.png")
                    cdp.call(
                        "Emulation.setDeviceMetricsOverride",
                        {"width": 1280, "height": 800, "deviceScaleFactor": 1, "mobile": False},
                    )
                cdp.eval_js("document.getElementById('btn-step-install-back').click()")
                assert_xhalf_visible_step("prepare")
                cdp.eval_js("document.getElementById('btn-step-prepare-next').click()")
                assert_xhalf_visible_step("install")
                cdp.eval_js("document.getElementById('btn-step-install-next').click()")
                assert_xhalf_visible_step("ready")
                assert cdp.eval_js("document.activeElement?.id") == "heading-ready"

                # Verify X half click-through inline SVG wireframe boot guide on Step 3 (#panel-ready)
                # (NO autoplay by default, step pills ABOVE <svg>, Back/Next navigation, and 3-step After Update stepper)
                x5_wf = cdp.eval_js(
                    """
                    (() => {
                      const card = document.getElementById('boot-wireframe');
                      const svg = document.getElementById('wf-svg');
                      const pills = card ? card.querySelector('.wf-phases') : null;
                      const rect = svg ? svg.getBoundingClientRect() : null;
                      const pillsRect = pills ? pills.getBoundingClientRect() : null;
                      return {
                        hasSvg: Boolean(svg && svg.tagName.toLowerCase() === 'svg'),
                        role: svg?.getAttribute('role'),
                        width: rect ? rect.width : 0,
                        height: rect ? rect.height : 0,
                        svgTop: rect ? rect.top : 0,
                        pillsBottom: pillsRect ? pillsRect.bottom : 999999,
                        mode: card?.dataset.mode,
                        phase: card?.dataset.phase,
                        running: card?.dataset.running,
                        paused: card?.dataset.paused,
                        inlineStyleCount: document.querySelectorAll('[style]').length,
                        hasRestoreClone: Boolean(document.getElementById('restore-boot-wireframe')),
                        restoreRunning: document.getElementById('restore-boot-wireframe')?.dataset.running,
                        svgText: svg ? svg.textContent : '',
                      };
                    })()
                    """
                )
                assert x5_wf["hasSvg"] and x5_wf["role"] == "img", x5_wf
                assert x5_wf["width"] > 200 and x5_wf["height"] > 100, x5_wf
                assert x5_wf["pillsBottom"] <= x5_wf["svgTop"] + 4, (
                    f"X half step pills must sit ABOVE the wireframe SVG: {x5_wf}"
                )
                assert x5_wf["mode"] == "updater" and x5_wf["phase"] == "1", x5_wf
                assert x5_wf["running"] == "false" and x5_wf["paused"] == "false", (
                    f"X half wireframe must NOT autoplay by default: {x5_wf}"
                )
                assert x5_wf["inlineStyleCount"] == 0, x5_wf
                assert x5_wf["hasRestoreClone"] and x5_wf["restoreRunning"] == "false", x5_wf
                assert "2.00 → 2.00" in x5_wf["svgText"], x5_wf["svgText"]

                # Verify X half wireframe does NOT auto-advance after > 3 seconds.
                time.sleep(3.1)
                assert cdp.eval_js("document.getElementById('boot-wireframe').dataset.phase") == "1", (
                    "X half wireframe must remain on step 1 with zero autoplay after >3s"
                )

                # Click through phases 1 -> 2 -> 3 -> 4 via Next step -> button, and back via Back + step pills.
                for expected_ph in (2, 3, 4):
                    cdp.eval_js("document.getElementById('wf-btn-next').click()")
                    assert cdp.eval_js("document.getElementById('boot-wireframe').dataset.phase") == str(expected_ph)
                cdp.eval_js("document.getElementById('wf-btn-prev').click()")
                assert cdp.eval_js("document.getElementById('boot-wireframe').dataset.phase") == "3"

                # Click through X half "After update completes" 3-step stepper (1 -> 2 -> 3 -> 1).
                assert cdp.eval_js("document.getElementById('after-update-box').dataset.postStep") == "1"
                assert cdp.eval_js("document.getElementById('x5-after-pane-1').hidden") is False
                assert cdp.eval_js("document.getElementById('x5-after-pane-2').hidden") is True
                cdp.eval_js("document.getElementById('x5-after-btn-next').click()")
                assert cdp.eval_js("document.getElementById('after-update-box').dataset.postStep") == "2"
                assert cdp.eval_js("document.getElementById('x5-after-pane-2').hidden") is False
                cdp.eval_js("document.getElementById('x5-after-btn-next').click()")
                assert cdp.eval_js("document.getElementById('after-update-box').dataset.postStep") == "3"
                assert cdp.eval_js("document.getElementById('x5-after-pane-3').hidden") is False
                assert "L + RAW" in cdp.eval_js("document.getElementById('x5-after-pane-3').textContent")
                cdp.eval_js("document.getElementById('x5-after-tab-1').click()")
                assert cdp.eval_js("document.getElementById('after-update-box').dataset.postStep") == "1"

                if args.screenshots_dir:
                    cdp.eval_js("window.scrollTo(0, 120);")
                    time.sleep(0.15)
                    cdp.screenshot(args.screenshots_dir / "xhalf_desktop_light_step3.png")
                    cdp.call(
                        "Emulation.setEmulatedMedia",
                        {"features": [{"name": "prefers-color-scheme", "value": "dark"}]},
                    )
                    time.sleep(0.15)
                    cdp.screenshot(args.screenshots_dir / "xhalf_desktop_dark_step3.png")
                    cdp.call(
                        "Emulation.setEmulatedMedia",
                        {"features": [{"name": "prefers-color-scheme", "value": "light"}]},
                    )
                    cdp.call(
                        "Emulation.setDeviceMetricsOverride",
                        {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True},
                    )
                    cdp.eval_js("window.scrollTo(0, 110);")
                    time.sleep(0.15)
                    ov_x5_s3 = cdp.eval_js(
                        "({sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth})"
                    )
                    assert ov_x5_s3["sw"] <= ov_x5_s3["cw"] + 1, f"X half Step 3 mobile overflow: {ov_x5_s3}"
                    cdp.screenshot(args.screenshots_dir / "xhalf_mobile_light_step3.png")
                    cdp.call(
                        "Emulation.setDeviceMetricsOverride",
                        {"width": 1280, "height": 800, "deviceScaleFactor": 1, "mobile": False},
                    )

                cdp.eval_js("document.getElementById('wf-mode-path2b').click()")
                assert cdp.eval_js("document.getElementById('boot-wireframe').dataset.mode") == "path2b"
                assert "USB" in cdp.eval_js("document.querySelector('#boot-wireframe [data-wf-phase=\"2\"] .wf-phase-label').textContent")
                cdp.eval_js("document.getElementById('wf-mode-updater').click()")
                assert cdp.eval_js("document.getElementById('boot-wireframe').dataset.mode") == "updater"

                # Optional Play demo toggle + prefers-reduced-motion stop + leaving Step 3 stops demo.
                cdp.eval_js("document.getElementById('wf-btn-toggle').click()")
                assert cdp.eval_js("document.getElementById('boot-wireframe').dataset.running") == "true"
                cdp.call(
                    "Emulation.setEmulatedMedia",
                    {"features": [{"name": "prefers-reduced-motion", "value": "reduce"}]},
                )
                cdp.wait_js(
                    "document.getElementById('boot-wireframe').dataset.running === 'false'",
                    timeout=5,
                    label="X half prefers-reduced-motion stop demo",
                )
                cdp.call(
                    "Emulation.setEmulatedMedia",
                    {"features": [{"name": "prefers-reduced-motion", "value": "no-preference"}]},
                )
                cdp.wait_js(
                    "document.getElementById('boot-wireframe').dataset.paused === 'false'",
                    timeout=5,
                    label="X half prefers-reduced-motion cleared",
                )
                cdp.eval_js("document.getElementById('wf-btn-toggle').click()")
                assert cdp.eval_js("document.getElementById('boot-wireframe').dataset.running") == "true"

                cdp.eval_js("document.getElementById('btn-step-ready-back').click()")
                assert_xhalf_visible_step("install")
                assert cdp.eval_js("document.getElementById('boot-wireframe').dataset.running") == "false", (
                    "X half Step 3 wireframe timer must pause when leaving Step 3"
                )

                # X half corrupt-write fault injection: flip 1 byte of FPUPDATE.DAT in OPFS -> Re-verify MUST fail & re-lock Next!
                cdp.eval_js("document.getElementById('btn-step-install-back').click()")
                assert_xhalf_visible_step("prepare")
                cdp.eval_js(
                    """
                    (async () => {
                      const root = await navigator.storage.getDirectory();
                      const fh = await root.getFileHandle('FPUPDATE.DAT');
                      const w = await fh.createWritable({ keepExistingData: true });
                      await w.seek(32);
                      await w.write(new Uint8Array([0xAA]));
                      await w.close();
                    })()
                    """
                )
                cdp.eval_js("document.getElementById('btn-reverify-sd').click()")
                cdp.wait_js(
                    "document.getElementById('sd-prep-status').className.includes('callout-err')",
                    timeout=60,
                    label="X half corrupt-write detection",
                )
                assert cdp.eval_js("document.getElementById('btn-step-prepare-next').getAttribute('aria-disabled')") == "true", (
                    "X half corrupt read-back MUST re-gate Step 1 Next!"
                )
                assert "MISMATCH" in cdp.eval_js("document.getElementById('sd-verify-tbody').textContent")

                # Verify 1-click "Remove FPUPDATE.DAT from SD Card" button leaves DCIM untouched!
                cdp.eval_js("document.getElementById('btn-ready-remove-fw').click()")
                cdp.wait_js(
                    "!document.getElementById('ready-remove-status').hidden && document.getElementById('ready-remove-status').className.includes('callout-ok')",
                    timeout=15,
                    label="X half 1-click remove FPUPDATE.DAT",
                )
                x5_after_rm = cdp.eval_js(
                    """
                    (async () => {
                      const root = await navigator.storage.getDirectory();
                      let hasFp = false;
                      for await (const [n] of root.entries()) {
                        if (n.toLowerCase() === 'fpupdate.dat') hasFp = true;
                      }
                      const dcim = await root.getDirectoryHandle('DCIM');
                      const sub = await dcim.getDirectoryHandle('100_FUJI');
                      const f = await sub.getFileHandle('DSCF0001.JPG');
                      return { hasFp, dcimText: await (await f.getFile()).text() };
                    })()
                    """
                )
                assert x5_after_rm["hasFp"] is False and x5_after_rm["dcimText"] == "SENTINEL_FUJI_JPG", x5_after_rm

                # Verify #restore-boot-wireframe stays manual (no autoplay) inside #drawer-restore,
                # and its step pills sit above the SVG & advance cleanly on click.
                cdp.eval_js("document.getElementById('view-tab-tools').click(); document.getElementById('drawer-restore').open = true; document.getElementById('drawer-restore').dispatchEvent(new Event('toggle'));")
                assert cdp.eval_js("document.getElementById('restore-boot-wireframe').dataset.running") == "false"
                cdp.eval_js("document.getElementById('restore-wf-btn-next').click()")
                assert cdp.eval_js("document.getElementById('restore-boot-wireframe').dataset.phase") == "2"
                cdp.eval_js("document.getElementById('drawer-restore').open = false; document.getElementById('drawer-restore').dispatchEvent(new Event('toggle'));")
                assert cdp.eval_js("document.getElementById('restore-boot-wireframe').dataset.running") == "false"

                # Clean up OPFS after test.
                cdp.eval_js(
                    "(async () => { const r = await navigator.storage.getDirectory(); for await (const [n] of r.entries()) await r.removeEntry(n, {recursive:true}); })()"
                )
                xhalf_steps_tested = "sd-verify+wireframe+rm-fw+corrupt-fault+1->2->1->2->3->2"

            # Verify X half Tools & Restore and Changelog tabs + desktop/mobile zero overflow.
            for w, h, mob in ((1280, 800, False), (390, 844, True)):
                cdp.call(
                    "Emulation.setDeviceMetricsOverride",
                    {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": mob},
                )
                for vtab in ("view-tab-setup", "view-tab-tools", "view-tab-changelog"):
                    cdp.eval_js(f"document.getElementById('{vtab}').click()")
                    time.sleep(0.05)
                    ov = cdp.eval_js(
                        "({sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth})"
                    )
                    assert ov["sw"] <= ov["cw"] + 1, f"X half overflow at {w}x{h} {vtab}: {ov}"
            if args.screenshots_dir:
                cdp.eval_js("document.getElementById('view-tab-setup').click(); window.scrollTo(0,0);")
                time.sleep(0.15)
                cdp.screenshot(args.screenshots_dir / "xhalf_mobile_light.png")

            # Drain events & audit 0 console errors, 0 JS exceptions, 0 CSP, 0 3P, 0 failed network.
            console_errs, js_excs, log_errs, bad_net, third_party = [], [], [], [], []
            for ev in cdp.events:
                m = ev.get("method")
                p = ev.get("params", {})
                if m == "Runtime.consoleAPICalled" and p.get("type") == "error":
                    console_errs.append(p.get("args"))
                elif m == "Runtime.exceptionThrown":
                    js_excs.append(p.get("exceptionDetails"))
                elif m == "Log.entryAdded":
                    entry = p.get("entry", {})
                    if entry.get("level") == "error" or entry.get("source") == "security":
                        log_errs.append(entry)
                elif m == "Network.requestWillBeSent":
                    url = p.get("request", {}).get("url", "")
                    if not (url.startswith(origin + "/") or url.startswith("blob:") or url.startswith("data:")):
                        third_party.append(url)
                elif m == "Network.responseReceived":
                    resp = p.get("response", {})
                    if resp.get("status", 0) >= 400:
                        bad_net.append((resp.get("status"), resp.get("url")))
                elif m == "Network.loadingFailed" and not p.get("canceled"):
                    bad_net.append(p)

            assert not console_errs, f"console errors: {console_errs}"
            assert not js_excs, f"JS exceptions: {js_excs}"
            assert not log_errs, f"log/CSP errors: {log_errs}"
            assert not third_party, f"third-party requests: {third_party}"
            assert not bad_net, f"failed network requests: {bad_net}"

            print(
                f"WEB E2E PASS: browser_sha256={browser_sha} ({dl_fw.stat().st_size:,} B, "
                f"matches CLI), wall={build_s:.2f}s ({size_time_txt}), "
                f"optional_restore_zip={backup_zip.stat().st_size:,} B, restore_sha256={STOCK_SHA256[:12]}..., "
                f"16/16 ENABLE.CFG CRCs + dry-run + dynamic-refresh, audit={counts['parts']}p/{counts['inv']}i/{counts['hunks']}h/{counts['fw']}fw, "
                f"xhalf={xhalf_steps_tested}, PWA installability=0, overflow=0 (1280x800 & 390x844), "
                f"console=0 js=0 csp=0 net=0 3p=0"
            )
        finally:
            if cdp is not None:
                try:
                    cdp.close()
                except Exception:
                    pass
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            httpd.shutdown()


if __name__ == "__main__":
    main()
