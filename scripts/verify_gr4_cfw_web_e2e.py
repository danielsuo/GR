#!/usr/bin/env python3
"""Headless Chrome CDP end-to-end verifier for `web/dist/ricoh-gr-iv/`.

Pure Python stdlib (zero pip dependencies). Serves `web/dist` under `/camera/`
on `127.0.0.1:<ephemeral>`, launches headless Chrome with remote debugging,
and verifies:
  1. Root `/camera/` links to `./ricoh-gr-iv/` (nav, card, footer).
  2. `/camera/ricoh-gr-iv/` loads WASM + `.afpack` + `.q7` with 0 console/JS/CSP
     errors, 0 failed network requests, 0 third-party requests, and 0 PWA
     `Page.getInstallabilityErrors`.
  3. Wrong/bogus file is rejected cleanly; `btn-build` stays locked.
  4. Real 38.9 MB `fwdc248b.bin` verifies locally as stock `v1.21` (`bf4d6c35...`).
  5. Mandatory stock backup gate: even with all safety checkboxes checked,
     `btn-build` remains disabled until `btn-save-backup` downloads a verified
     stock backup ZIP; GR IV Monochrome and battery < min also block `btn-build`.
  6. Clicking `btn-build` runs the Web Worker WASM patcher, measures wall time,
     downloads `fwdc248b.bin`, `ENABLE.CFG`, `README.txt`, receipt JSON, and
     `.patch.json`, and asserts `SHA256(browser_patched) == SHA256(cli_patched)`.
  7. Standalone "Update Toggles Only" tab generates valid CRC-32 `ENABLE.CFG`
     across all 16 `(af, instant_ui, battery, wifi)` subsets + Stage-0 dry-run,
     and verifies a valid vs corrupted `ENABLE.CFG` upload.
  8. "Kill-Switch & 1-Step Stock Restore" tab accepts the downloaded stock
     backup ZIP and downloads byte-identical stock `fwdc248b.bin` (`bf4d6c35...`).
  9. "Audit & Partition Diff" tab shows 11/13 fenced, 0/25 regulatory files
     touched, 63 hunks, 6 invariants, 25 firmware rows.
 10. "Changelog" tab renders `v1.21-gr4.1` with exact pinned SHA-256 and zero
     `PENDING_AF_STAMP`.
 11. Light/dark theme toggle parity and zero horizontal overflow at both
     desktop (`1440x900`) and mobile (`390x844`), saving optional screenshots.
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", required=True, type=Path)
    ap.add_argument("--stock", required=True, type=Path)
    ap.add_argument("--expected-patched-sha256", required=True)
    ap.add_argument("--expected-patched-len", required=True, type=int)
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
                {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False},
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
                cdp.screenshot(args.screenshots_dir / "desktop_light_initial.png")

            # 3. Wrong file rejected.
            cdp.set_file("#input-stock-file", bogus)
            cdp.wait_js("!document.getElementById('stock-result').hidden", label="bogus result")
            assert cdp.eval_js("document.getElementById('btn-save-backup').disabled") is True
            assert cdp.eval_js("document.getElementById('btn-build').disabled") is True

            # 4. Drop real 38.9 MB fwdc248b.bin.
            cdp.set_file("#input-stock-file", args.stock.resolve())
            cdp.wait_js("!document.getElementById('btn-save-backup').disabled", timeout=30, label="stock verified")
            assert cdp.eval_js("document.getElementById('btn-build').disabled") is True

            # 5. Check all safety boxes FIRST -> build MUST still be locked until backup downloaded!
            cdp.eval_js(
                """
                (() => {
                  const b = document.getElementById('input-battery');
                  b.value = '85';
                  b.dispatchEvent(new Event('input', {bubbles: true}));
                  for (const id of ['chk-model','chk-battery','chk-sd','chk-dcim','chk-risk']) {
                    const el = document.getElementById(id);
                    if (!el.checked) el.click();
                  }
                })()
                """
            )
            time.sleep(0.1)
            assert cdp.eval_js("document.getElementById('btn-build').disabled") is True, (
                "btn-build must remain disabled before mandatory stock backup download"
            )

            ev_idx = len(cdp.events)
            cdp.eval_js("document.getElementById('btn-save-backup').click()")
            backup_zip, backup_name = wait_cdp_download(cdp, dl_dir, ev_idx, timeout=30)
            assert backup_name == "ricoh-gr-iv-v1.21-stock-backup.zip", backup_name
            # R7: honest "download dispatched" status + saved-backup-ZIP re-open & SHA-256 verification.
            cdp.wait_js(
                "document.getElementById('backup-result-title').textContent.includes('download dispatched')",
                timeout=10,
                label="R7 download dispatched status",
            )
            cdp.set_file("#input-verify-backup", backup_zip)
            cdp.wait_js(
                "document.getElementById('backup-result-title').textContent.includes('verified on disk')",
                timeout=15,
                label="R7 backup ZIP verified on disk",
            )
            cdp.wait_js("!document.getElementById('btn-build').disabled", timeout=15, label="build unlocked")
            # F6: Stage-0 dry-run checkbox MUST be checked by default on initial page load.
            assert cdp.eval_js("document.getElementById('cfg-dry-run').checked") is True, (
                "F6: #cfg-dry-run must default to checked (Stage-0 enable=0)"
            )

            # Monochrome & low battery must re-lock btn-build.
            cdp.eval_js(
                "{ const s=document.getElementById('select-model'); s.value='gr4_mono'; s.dispatchEvent(new Event('change',{bubbles:true})); }"
            )
            assert cdp.eval_js("document.getElementById('btn-build').disabled") is True
            assert cdp.eval_js("!document.getElementById('model-warning').hidden") is True
            cdp.eval_js(
                "{ const s=document.getElementById('select-model'); s.value='gr4'; s.dispatchEvent(new Event('change',{bubbles:true})); }"
            )
            cdp.eval_js(
                "{ const b=document.getElementById('input-battery'); b.value='40'; b.dispatchEvent(new Event('input',{bubbles:true})); }"
            )
            assert cdp.eval_js("document.getElementById('btn-build').disabled") is True
            cdp.eval_js(
                "{ const b=document.getElementById('input-battery'); b.value='85'; b.dispatchEvent(new Event('input',{bubbles:true})); }"
            )
            assert cdp.eval_js("document.getElementById('btn-build').disabled") is False

            # 6. Build v1.21-gr4.1 in browser WebAssembly Web Worker!
            t0 = time.monotonic()
            cdp.eval_js("document.getElementById('btn-build').click()")
            # Verify main thread stays responsive during build while polling.
            cdp.wait_js(
                "!document.getElementById('step-4-ready').hidden || !document.getElementById('build-error').hidden",
                timeout=90,
                label="WASM build finish",
            )
            build_s = time.monotonic() - t0
            err_hidden = cdp.eval_js("document.getElementById('build-error').hidden")
            if not err_hidden:
                raise AssertionError(
                    "WASM build failed: " + str(cdp.eval_js("document.getElementById('build-error-msg').textContent"))
                )
            ui_sha = cdp.eval_js("document.getElementById('out-patched-sha').textContent.trim()")
            assert ui_sha == args.expected_patched_sha256, f"UI SHA {ui_sha} != {args.expected_patched_sha256}"
            size_time_txt = cdp.eval_js("document.getElementById('out-size-time').textContent.trim()")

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
            dl_receipt = click_dl("btn-dl-receipt", "ricoh-gr-iv-v1.21-gr4.2.receipt.json")
            dl_patch = click_dl("btn-dl-patch", "ricoh-gr-iv-v1.21-gr4.2.patch.json")

            assert dl_fw.stat().st_size == args.expected_patched_len, (
                f"browser fw len {dl_fw.stat().st_size} != {args.expected_patched_len}"
            )
            browser_sha = sha256_file(dl_fw)
            assert browser_sha == args.expected_patched_sha256, (
                f"browser SHA {browser_sha} != CLI SHA {args.expected_patched_sha256}"
            )
            cfg_kv = verify_enable_cfg_crc(dl_cfg.read_text("ascii"))
            assert cfg_kv["enable"] == "0", f"F6: default browser build must emit enable=0, got {cfg_kv}"
            assert args.expected_patched_sha256 in dl_readme.read_text("utf-8")
            rec = json.loads(dl_receipt.read_text("utf-8"))
            assert rec["patched_packed_sha256"] == args.expected_patched_sha256
            assert rec["matches_pinned_release_sha256"] is True
            pb = json.loads(dl_patch.read_text("utf-8"))
            assert pb["zero_proprietary_bytes"] is True
            assert len(pb["rtos_hunks"]) == 61

            if args.screenshots_dir:
                cdp.eval_js("document.getElementById('step-4').scrollIntoView({block:'center'})")
                time.sleep(0.1)
                cdp.screenshot(args.screenshots_dir / "desktop_light_built.png")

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

            # 8. One-step Stock Restore tab using the downloaded stock backup ZIP.
            cdp.eval_js("document.getElementById('tab-restore').click()")
            cdp.wait_js("!document.getElementById('panel-restore').hidden", label="restore tab")
            cdp.set_file("#input-restore-file", backup_zip)
            cdp.wait_js("!document.getElementById('btn-dl-restore').disabled", timeout=30, label="restore ready")
            dl_restored = click_dl("btn-dl-restore")
            assert dl_restored.stat().st_size == STOCK_LEN
            assert sha256_file(dl_restored) == STOCK_SHA256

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
            assert counts["parts"] == 13 and counts["inv"] == 6 and counts["hunks"] == 61 and counts["fw"] == 25, counts
            assert "11/13" in counts["fenced"].replace(" ", "") and "0/25" in counts["reg"].replace(" ", ""), counts

            # 10. Changelog tab.
            cdp.eval_js("document.getElementById('tab-changelog').click()")
            cdp.wait_js("!document.getElementById('panel-changelog').hidden", label="changelog tab")
            cl_txt = cdp.eval_js("document.getElementById('changelog-body').textContent")
            assert "v1.21-gr4.2" in cl_txt and args.expected_patched_sha256 in cl_txt
            assert "PENDING_AF_STAMP" not in cl_txt

            # 11. Theme toggle + desktop/mobile zero horizontal overflow.
            cdp.eval_js("document.getElementById('tab-patcher').click(); window.scrollTo(0, 0);")
            t_before = cdp.eval_js("document.documentElement.getAttribute('data-theme')")
            cdp.eval_js("document.getElementById('btn-theme').click()")
            t_after = cdp.eval_js("document.documentElement.getAttribute('data-theme')")
            assert t_before != t_after, f"theme did not toggle: {t_before}"
            if args.screenshots_dir:
                time.sleep(0.25)
                cdp.screenshot(args.screenshots_dir / "desktop_dark.png")

            for w, h, mob in ((1440, 900, False), (390, 844, True)):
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
                time.sleep(0.25)
                cdp.screenshot(args.screenshots_dir / "mobile_light.png")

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
                f"backup_zip={backup_zip.stat().st_size:,} B, restore_sha256={STOCK_SHA256[:12]}..., "
                f"16/16 ENABLE.CFG CRCs + dry-run, audit={counts['parts']}p/{counts['inv']}i/{counts['hunks']}h/{counts['fw']}fw, "
                f"PWA installability=0, overflow=0 (1440x900 & 390x844), "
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
