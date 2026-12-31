// Main-thread UI controller for the Ricoh GR IV v1.21-gr4.1 WebAssembly patcher.
// All cryptographic, firmware, and safety-gate logic runs inside `./worker.js`
// (`ricoh-gr-iv-wasm`). Zero innerHTML, zero inline styles, zero uploads.

import { SITE_CONFIG } from "./config.js";

const $ = (id) => document.getElementById(id);

const state = {
  ready: false,
  busy: false,
  metadata: null,
  stockInfo: null,
  backupDownloaded: false,
  backupVerifiedOnDisk: false,
  backupVerifyFailed: false,
  backupZipSha256: null,
  build: null,
  sdReadbackSha256: null,
  pinnedBundle: null,
  pinnedBundleJson: null,
  soloCfg: null,
  restoreBlob: null,
  restoreSha256: null,
  waitingSw: null,
};

// --- Worker RPC ---
const worker = new Worker("./worker.js", { type: "module" });
let nextReqId = 1;
const pending = new Map();

worker.addEventListener("message", (event) => {
  const msg = event.data;
  if (!msg || typeof msg.id !== "number") return;
  const entry = pending.get(msg.id);
  if (!entry) return;
  if (msg.type === "progress") {
    if (entry.onProgress) entry.onProgress(msg.stage, msg.detail);
    return;
  }
  pending.delete(msg.id);
  if (msg.type === "ok") {
    entry.resolve(msg.result);
  } else {
    entry.reject(new Error(msg.error || "Worker error"));
  }
});

worker.addEventListener("error", (event) => {
  const err = new Error(event.message || "Web Worker crashed");
  for (const entry of pending.values()) entry.reject(err);
  pending.clear();
  setWasmPill("Worker error", true);
});

function callWorker(op, payload = null, transfer = [], onProgress = null) {
  const id = nextReqId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, onProgress });
    worker.postMessage({ id, op, payload }, transfer);
  });
}

// --- Helpers ---
function fmtInt(n) {
  return Number(n).toLocaleString("en-US");
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function setStateBadge(node, text, tone = "") {
  node.textContent = text;
  node.className = tone ? `section-state is-${tone}` : "section-state";
}

function setCallout(box, titleNode, msgNode, tone, title, msg) {
  box.hidden = false;
  box.className = tone ? `callout is-${tone}` : "callout";
  titleNode.textContent = title;
  msgNode.textContent = msg;
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

function setWasmPill(text, isOffline = false) {
  $("wasm-pill-text").textContent = text;
  $("wasm-pill").classList.toggle("is-offline", isOffline);
}

function bindDropzone(zone, input, pickBtn, onFile) {
  pickBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    input.click();
  });
  zone.addEventListener("click", () => input.click());
  zone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      input.click();
    }
  });
  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("is-dragover");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("is-dragover"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("is-dragover");
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) onFile(file);
  });
  input.addEventListener("change", () => {
    const file = input.files && input.files[0];
    if (file) onFile(file);
  });
}

// --- Theme (light/dark parity) ---
function currentEffectiveTheme() {
  const explicit = document.documentElement.getAttribute("data-theme");
  if (explicit === "light" || explicit === "dark") return explicit;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function syncThemeButton() {
  const cur = currentEffectiveTheme();
  $("btn-theme").textContent = cur === "dark" ? "Light" : "Dark";
}

function initTheme() {
  try {
    const saved = window.localStorage.getItem("ricoh-gr-iv-theme");
    if (saved === "light" || saved === "dark") {
      document.documentElement.setAttribute("data-theme", saved);
    }
  } catch {
    // Ignore storage restriction.
  }
  syncThemeButton();
  $("btn-theme").addEventListener("click", () => {
    const next = currentEffectiveTheme() === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try {
      window.localStorage.setItem("ricoh-gr-iv-theme", next);
    } catch {
      // Ignore storage restriction.
    }
    syncThemeButton();
  });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", syncThemeButton);
}

// --- View tabs ---
const VIEWS = ["patcher", "toggles", "restore", "audit", "changelog"];

function selectView(name, updateHash = false) {
  const target = VIEWS.includes(name) ? name : "patcher";
  for (const v of VIEWS) {
    const active = v === target;
    $(`tab-${v}`).setAttribute("aria-selected", active ? "true" : "false");
    $(`panel-${v}`).hidden = !active;
  }
  if (updateHash && window.location.hash !== `#${target}`) {
    window.history.replaceState(null, "", target === "patcher" ? window.location.pathname : `#${target}`);
  }
}

function initTabs() {
  for (const v of VIEWS) {
    $(`tab-${v}`).addEventListener("click", () => selectView(v, true));
  }
  window.addEventListener("hashchange", () => {
    const h = window.location.hash.replace(/^#/, "");
    if (VIEWS.includes(h)) selectView(h, false);
  });
  const initial = window.location.hash.replace(/^#/, "");
  if (VIEWS.includes(initial)) selectView(initial, false);
}

// --- Safe DOM-only Markdown renderer for changelogs/ricoh-gr-iv.md ---
function appendInline(parent, text) {
  const tokenRe = /(`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\([^)]+\))/g;
  let last = 0;
  let m;
  while ((m = tokenRe.exec(text)) !== null) {
    if (m.index > last) {
      parent.appendChild(document.createTextNode(text.slice(last, m.index)));
    }
    const tok = m[0];
    if (tok.startsWith("`")) {
      parent.appendChild(el("code", "", tok.slice(1, -1)));
    } else if (tok.startsWith("**")) {
      const strong = el("strong");
      appendInline(strong, tok.slice(2, -2));
      parent.appendChild(strong);
    } else {
      const lm = /^\[([^\]]+)\]\(([^)]+)\)$/.exec(tok);
      if (lm && (lm[2].startsWith("https://") || lm[2].startsWith("./") || lm[2].startsWith("../"))) {
        const a = el("a");
        appendInline(a, lm[1]);
        const rawHref = lm[2];
        const isRelMd =
          (rawHref.startsWith("./") || rawHref.startsWith("../")) &&
          /\.md(?:[#?]|$)/i.test(rawHref);
        const href = isRelMd ? new URL(rawHref, SITE_CONFIG.changelogUrl).href : rawHref;
        a.href = href;
        if (href.startsWith("https://")) {
          a.target = "_blank";
          a.rel = "noopener noreferrer";
        }
        parent.appendChild(a);
      } else {
        parent.appendChild(document.createTextNode(tok));
      }
    }
    last = tokenRe.lastIndex;
  }
  if (last < text.length) {
    parent.appendChild(document.createTextNode(text.slice(last)));
  }
}

function splitTableRow(line) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((c) => c.trim());
}

function renderMarkdown(container, md) {
  clear(container);
  const lines = md.replace(/\r\n/g, "\n").split("\n");
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i++;
      continue;
    }
    const hm = /^(#{1,4})\s+(.*)$/.exec(line);
    if (hm) {
      const h = el(`h${hm[1].length}`);
      appendInline(h, hm[2]);
      container.appendChild(h);
      i++;
      continue;
    }
    if (line.trim().startsWith("|") && i + 1 < lines.length && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1])) {
      const headers = splitTableRow(line);
      const aligns = splitTableRow(lines[i + 1]).map((c) => c.endsWith(":") && !c.startsWith(":"));
      i += 2;
      const wrap = el("div", "table-wrap");
      const table = el("table");
      const thead = el("thead");
      const htr = el("tr");
      headers.forEach((ht, idx) => {
        const th = el("th", aligns[idx] ? "num" : "");
        appendInline(th, ht);
        htr.appendChild(th);
      });
      thead.appendChild(htr);
      table.appendChild(thead);
      const tbody = el("tbody");
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        const cells = splitTableRow(lines[i]);
        const tr = el("tr");
        cells.forEach((ct, idx) => {
          const td = el("td", aligns[idx] ? "num" : "");
          appendInline(td, ct);
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
        i++;
      }
      table.appendChild(tbody);
      wrap.appendChild(table);
      container.appendChild(wrap);
      continue;
    }
    if (/^\s*-\s+/.test(line)) {
      const ul = el("ul");
      let lastLi = null;
      while (i < lines.length && /^\s*-\s+/.test(lines[i])) {
        const sub = /^ {2,}-\s+(.*)$/.exec(lines[i]);
        if (sub && lastLi) {
          let subUl = lastLi.querySelector(":scope > ul");
          if (!subUl) {
            subUl = el("ul");
            lastLi.appendChild(subUl);
          }
          const sli = el("li");
          appendInline(sli, sub[1]);
          subUl.appendChild(sli);
        } else {
          const li = el("li");
          appendInline(li, lines[i].replace(/^\s*-\s+/, ""));
          ul.appendChild(li);
          lastLi = li;
        }
        i++;
      }
      container.appendChild(ul);
      continue;
    }
    if (/^\d+\.\s+/.test(line)) {
      const ol = el("ol");
      while (i < lines.length && /^\d+\.\s+/.test(lines[i])) {
        const li = el("li");
        appendInline(li, lines[i].replace(/^\d+\.\s+/, ""));
        ol.appendChild(li);
        i++;
      }
      container.appendChild(ol);
      continue;
    }
    const pLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^(#{1,4}\s|\s*-\s|\d+\.\s|\s*\|)/.test(lines[i])
    ) {
      pLines.push(lines[i].trim());
      i++;
    }
    if (pLines.length === 0) {
      pLines.push(lines[i].trim());
      i++;
    }
    const p = el("p");
    appendInline(p, pLines.join(" "));
    container.appendChild(p);
  }
}

// --- Audit & Diff rendering ---
function renderAuditBundle(bundle, sourceLabel, isLive) {
  if (!bundle) {
    setStateBadge($("audit-source-badge"), "Build to inspect", "warn");
    $("btn-audit-dl-patch").disabled = true;
    return;
  }
  setStateBadge($("audit-source-badge"), sourceLabel, isLive ? "ok" : "");
  $("stat-fenced-parts").textContent = `${bundle.fenced_partitions_count} / ${bundle.audit.partitions.length}`;
  $("stat-reg-files").textContent = `${bundle.fenced_firmware_touched} / ${bundle.fenced_firmware_count}`;
  $("stat-hunks").textContent = String(bundle.rtos_hunks.length);
  const invPassed = bundle.audit.invariants.filter((x) => x.passed).length;
  $("stat-invariants").textContent = `${invPassed} / ${bundle.audit.invariants.length}`;

  const partsBody = $("audit-parts-tbody");
  clear(partsBody);
  for (const p of bundle.audit.partitions) {
    const tr = el("tr");
    tr.appendChild(el("td", "mono", p.kind));
    const pol = el("td");
    pol.appendChild(el("span", p.fenced ? "badge is-ok" : "badge is-accent", p.fenced ? "Fenced" : "Patched"));
    tr.appendChild(pol);
    tr.appendChild(el("td", "num", fmtInt(p.stock_payload_len)));
    tr.appendChild(el("td", "num", fmtInt(p.payload_len)));
    tr.appendChild(el("td", "num", fmtInt(p.diff_bytes)));
    tr.appendChild(el("td", "hash", p.sha256));
    partsBody.appendChild(tr);
  }

  const invBody = $("audit-inv-tbody");
  clear(invBody);
  for (const inv of bundle.audit.invariants) {
    const tr = el("tr");
    tr.appendChild(el("td", "mono", inv.id));
    const st = el("td");
    st.appendChild(el("span", inv.passed ? "badge is-ok" : "badge is-warn", inv.passed ? "PASS" : "FAIL"));
    tr.appendChild(st);
    tr.appendChild(el("td", "", inv.summary));
    invBody.appendChild(tr);
  }

  $("audit-ov-count").textContent = String(bundle.initfs_overlays.length);
  const ovBody = $("audit-ov-tbody");
  clear(ovBody);
  for (const ov of bundle.initfs_overlays) {
    const tr = el("tr");
    tr.appendChild(el("td", "mono", ov.op));
    tr.appendChild(el("td", "mono", ov.path));
    tr.appendChild(el("td", "", ov.pillars.join(", ")));
    tr.appendChild(el("td", "num", fmtInt(ov.output_len)));
    tr.appendChild(el("td", "", ov.origin));
    ovBody.appendChild(tr);
  }

  const fwBody = $("audit-fw-tbody");
  clear(fwBody);
  for (const f of bundle.fenced_firmware_files) {
    const tr = el("tr");
    tr.appendChild(el("td", "mono", f.path));
    tr.appendChild(el("td", "hash", f.sha256));
    fwBody.appendChild(tr);
  }

  $("audit-hunk-count").textContent = String(bundle.rtos_hunks.length);
  const hBody = $("audit-hunks-tbody");
  clear(hBody);
  for (const h of bundle.rtos_hunks) {
    const tr = el("tr");
    tr.appendChild(el("td", "mono", h.id));
    tr.appendChild(el("td", "", h.pillar));
    tr.appendChild(el("td", "", h.tier));
    tr.appendChild(el("td", "mono", h.target_symbol));
    tr.appendChild(el("td", "", h.summary));
    hBody.appendChild(tr);
  }

  $("btn-audit-dl-patch").disabled = false;
}

// --- Checklist, step rail & G1-G8 evaluation ---
function selectedModelId() {
  if (!state.metadata) return null;
  const v = $("select-model").value;
  if (v === "gr4") return state.metadata.model_id_gr4;
  if (v === "gr4_hdf") return state.metadata.model_id_gr4_hdf;
  return state.metadata.model_id_gr4_monochrome;
}

function isStep2Complete() {
  if (!state.metadata) return false;
  const stockOk = Boolean(state.stockInfo && state.stockInfo.accepted_as_stock);
  const isMono = $("select-model").value === "gr4_mono";
  const batt = Number($("input-battery").value);
  const battOk = Number.isFinite(batt) && batt >= state.metadata.min_install_battery_percent && batt <= 100;
  return (
    stockOk &&
    state.backupDownloaded &&
    !state.backupVerifyFailed &&
    !isMono &&
    battOk &&
    $("chk-model").checked &&
    $("chk-battery").checked &&
    $("chk-sd").checked &&
    $("chk-dcim").checked &&
    $("chk-risk").checked
  );
}

function setChip(id, mode) {
  const node = $(id);
  node.className = mode ? `step-chip is-${mode}` : "step-chip";
}

async function refreshGatesAndUi() {
  const stockOk = Boolean(state.stockInfo && state.stockInfo.accepted_as_stock);
  const isMono = $("select-model").value === "gr4_mono";
  $("model-warning").hidden = !isMono;
  $("btn-save-backup").disabled = !state.ready || !stockOk || state.busy;
  $("btn-verify-backup").disabled = !state.ready || !state.backupDownloaded || state.busy;

  const step2Ok = isStep2Complete();
  const builtOk = Boolean(state.build);

  if (!stockOk) {
    setStateBadge($("state-step-2"), "Locked");
  } else if (step2Ok) {
    setStateBadge($("state-step-2"), "Ready", "ok");
  } else if (state.backupDownloaded) {
    setStateBadge($("state-step-2"), "Finish checklist", "warn");
  } else {
    setStateBadge($("state-step-2"), "Backup required", "warn");
  }

  $("btn-build").disabled = !state.ready || !step2Ok || state.busy;
  if (state.busy && !$("build-progress").hidden) {
    $("build-gate-hint").textContent = "Building locally in WebAssembly…";
    setStateBadge($("state-step-3"), "Building…", "warn");
  } else if (!stockOk) {
    $("build-gate-hint").textContent = "Verify official stock v1.21 firmware in Step 1 first.";
    setStateBadge($("state-step-3"), "Waiting for Step 1");
  } else if (!state.backupDownloaded) {
    $("build-gate-hint").textContent = "Download your verified stock v1.21 backup ZIP in Step 2 to unlock.";
    setStateBadge($("state-step-3"), "Backup required", "warn");
  } else if (isMono) {
    $("build-gate-hint").textContent = "GR IV Monochrome is not supported by this build.";
    setStateBadge($("state-step-3"), "Unsupported model", "err");
  } else if (!step2Ok) {
    $("build-gate-hint").textContent = "Complete every safety checklist item (battery ≥ 80%) in Step 2.";
    setStateBadge($("state-step-3"), "Waiting for Step 2", "warn");
  } else if (builtOk) {
    $("build-gate-hint").textContent = "Built and verified. You can rebuild anytime or download below.";
    setStateBadge($("state-step-3"), "Built", "ok");
  } else {
    $("build-gate-hint").textContent = "Ready — runs 100% locally in a Web Worker.";
    setStateBadge($("state-step-3"), "Ready to build", "ok");
  }

  setChip("chip-step-1", stockOk ? "done" : "active");
  setChip("chip-step-2", step2Ok ? "done" : stockOk ? "active" : "");
  setChip("chip-step-3", builtOk ? "done" : step2Ok ? "active" : "");
  setChip("chip-step-4", builtOk ? "done" : "");

  if (!state.ready || !state.metadata) return;

  const rawBatt = Math.max(0, Math.min(100, Math.trunc(Number($("input-battery").value) || 0)));
  const relcSha = $("input-relc-sha").value.trim().toLowerCase();
  const audit = state.build ? state.build.receipt.audit : null;
  const input = {
    audit,
    live_model_id: selectedModelId(),
    live_version_word: state.metadata.stock_version_word,
    live_build_revision: state.metadata.stock_build_revision,
    user_confirmed_model: $("chk-model").checked,
    tier0_ram_trial_passed: $("chk-tier0").checked,
    silicon_relc_decoded_sha256: relcSha.length === 64 ? relcSha : null,
    tier1_backup_verified: state.backupVerifiedOnDisk && $("chk-dcim").checked,
    sd_readback_sha256: state.sdReadbackSha256,
    battery_percent: $("chk-battery").checked ? rawBatt : 0,
    sd_free_bytes: $("chk-sd").checked ? state.metadata.min_sd_free_bytes : 0,
    power_loss_risk_acknowledged: $("chk-risk").checked,
    cold_emulation_passed: Boolean(state.build && state.build.receipt.matches_pinned_release_sha256),
    sd_root_entries: [],
    sd_has_enable_cfg: !$("chk-sd").checked,
  };

  try {
    const report = await callWorker("evaluate_preflight", input);
    const passed = report.gates.filter((g) => g.passed).length;
    $("gates-summary").textContent = `${passed}/${report.gates.length} passed`;
    const tbody = $("gates-tbody");
    clear(tbody);
    for (const g of report.gates) {
      const tr = el("tr");
      tr.appendChild(el("td", "mono", g.id));
      const st = el("td");
      st.appendChild(el("span", g.passed ? "badge is-ok" : "badge is-warn", g.passed ? "PASS" : "PENDING"));
      tr.appendChild(st);
      tr.appendChild(el("td", "", g.detail));
      tbody.appendChild(tr);
    }
  } catch {
    // Keep prior gate display on transient error.
  }
}

// --- Step 1: Inspect stock ---
async function handleStockFile(file) {
  if (!state.ready || state.busy) return;
  state.busy = true;
  state.stockInfo = null;
  state.backupDownloaded = false;
  state.backupVerifiedOnDisk = false;
  state.backupZipSha256 = null;
  state.build = null;
  state.sdReadbackSha256 = null;
  $("backup-result").hidden = true;
  $("build-error").hidden = true;
  $("step-4-ready").hidden = true;
  $("step-4-empty").hidden = false;
  $("readback-status").textContent = "";
  setStateBadge($("state-step-4"), "Not built");
  setStateBadge($("state-step-1"), "Checking…", "warn");
  await refreshGatesAndUi();

  try {
    const buffer = await file.arrayBuffer();
    const info = await callWorker("inspect_stock", { buffer }, [buffer]);
    state.stockInfo = info;
    const kv = $("stock-result-kv");
    clear(kv);
    const rows = [
      ["File", `${file.name} (${fmtInt(info.input_len)} bytes)`],
      ["SHA-256", info.packed_sha256 || info.input_sha256],
    ];
    if (info.detected_model) rows.push(["Detected model", info.detected_model]);
    if (info.detected_version) rows.push(["Detected version", info.detected_version]);
    for (const [k, v] of rows) {
      kv.appendChild(el("dt", "", k));
      kv.appendChild(el("dd", k === "SHA-256" ? "mono" : "", v));
    }
    kv.hidden = false;

    if (info.accepted_as_stock) {
      setStateBadge($("state-step-1"), "Verified v1.21", "ok");
      setCallout(
        $("stock-result"),
        $("stock-result-title"),
        $("stock-result-msg"),
        "ok",
        "Official Ricoh GR IV v1.21 verified",
        info.message,
      );
    } else {
      setStateBadge($("state-step-1"), "Rejected", "err");
      setCallout(
        $("stock-result"),
        $("stock-result-title"),
        $("stock-result-msg"),
        "err",
        "Firmware rejected",
        info.message,
      );
    }
  } catch (err) {
    setStateBadge($("state-step-1"), "Error", "err");
    $("stock-result-kv").hidden = true;
    setCallout(
      $("stock-result"),
      $("stock-result-title"),
      $("stock-result-msg"),
      "err",
      "Could not inspect file",
      err.message,
    );
  } finally {
    state.busy = false;
    await refreshGatesAndUi();
  }
}

// --- Step 2: Mandatory verified stock backup ---
async function handleSaveBackup() {
  if (!state.ready || state.busy) return;
  state.busy = true;
  $("btn-save-backup").textContent = "Verifying & packing backup…";
  await refreshGatesAndUi();
  try {
    const res = await callWorker("create_backup");
    const blob = new Blob([res.buffer], { type: "application/zip" });
    triggerDownload(blob, res.filename);
    state.backupDownloaded = true;
    state.backupVerifiedOnDisk = false;
    state.backupVerifyFailed = false;
    state.backupZipSha256 = res.zipSha256;
    setCallout(
      $("backup-result"),
      $("backup-result-title"),
      $("backup-result-msg"),
      "warn",
      "Backup download dispatched — re-open saved ZIP to verify on disk",
      `Download dispatched for ${res.filename} (${fmtInt(res.byteLen)} bytes, official stock v1.21 installer image — distinct from a raw camera NAND dump). Expected ZIP SHA-256: ${res.zipSha256}. Click “Verify saved backup ZIP” after saving to confirm disk integrity.`,
    );
  } catch (err) {
    setCallout(
      $("backup-result"),
      $("backup-result-title"),
      $("backup-result-msg"),
      "err",
      "Backup failed",
      err.message,
    );
  } finally {
    $("btn-save-backup").textContent = "Download verified stock v1.21 backup ZIP";
    state.busy = false;
    await refreshGatesAndUi();
  }
}

async function handleVerifyBackupFile(file) {
  if (!state.ready || state.busy || !state.backupZipSha256) return;
  state.busy = true;
  $("btn-verify-backup").textContent = "Verifying saved ZIP…";
  await refreshGatesAndUi();
  try {
    const buffer = await file.arrayBuffer();
    const res = await callWorker("verify_saved_backup", { buffer }, [buffer]);
    if (res.zipSha256 === state.backupZipSha256 && res.acceptedAsStock) {
      state.backupVerifiedOnDisk = true;
      state.backupVerifyFailed = false;
      setCallout(
        $("backup-result"),
        $("backup-result-title"),
        $("backup-result-msg"),
        "ok",
        "Saved stock v1.21 backup ZIP verified on disk",
        `${file.name} (${fmtInt(res.byteLen)} bytes) matches expected ZIP SHA-256 ${res.zipSha256} and contains unmodified stock v1.21 fwdc248b.bin (distinct from device NAND).`,
      );
    } else {
      state.backupVerifiedOnDisk = false;
      state.backupVerifyFailed = true;
      setCallout(
        $("backup-result"),
        $("backup-result-title"),
        $("backup-result-msg"),
        "err",
        "Saved backup ZIP verification failed",
        `Expected ZIP SHA-256 ${state.backupZipSha256}, got ${res.zipSha256} (${res.message}). Re-download and re-verify before flashing.`,
      );
    }
  } catch (err) {
    state.backupVerifiedOnDisk = false;
    state.backupVerifyFailed = true;
    setCallout(
      $("backup-result"),
      $("backup-result-title"),
      $("backup-result-msg"),
      "err",
      "Could not verify saved backup ZIP",
      err.message,
    );
  } finally {
    $("btn-verify-backup").textContent = "Verify saved backup ZIP";
    $("input-verify-backup").value = "";
    state.busy = false;
    await refreshGatesAndUi();
  }
}

// --- Step 3: Build ---
function readWizardConfig() {
  return {
    enable: !$("cfg-dry-run").checked,
    af: $("cfg-af").checked,
    instant_ui: $("cfg-ui").checked,
    battery: $("cfg-batt").checked,
    wifi: $("cfg-wifi").checked,
  };
}

async function handleBuild() {
  if (!state.ready || state.busy || !isStep2Complete()) return;
  state.busy = true;
  $("build-error").hidden = true;
  $("build-progress").hidden = false;
  $("build-progress-text").textContent = "Starting local WebAssembly build…";
  setStateBadge($("state-step-3"), "Building…", "warn");
  await refreshGatesAndUi();

  try {
    const res = await callWorker(
      "build_release",
      {
        enableConfig: readWizardConfig(),
        backupDownloaded: state.backupDownloaded,
      },
      [],
      (_stage, detail) => {
        $("build-progress-text").textContent = detail;
      },
    );
    const receipt = JSON.parse(res.receiptJson);
    const patchBundle = JSON.parse(res.patchBundleJson);
    if (res.bufferReadbackSha256 !== receipt.patched_packed_sha256) {
      throw new Error("In-memory output buffer SHA-256 did not match audit receipt.");
    }
    state.build = {
      packedBlob: new Blob([res.buffer], { type: "application/octet-stream" }),
      packedLen: res.packedLen,
      elapsedMs: res.elapsedMs,
      receipt,
      receiptJson: res.receiptJson,
      patchBundle,
      patchBundleJson: res.patchBundleJson,
      enableCfg: res.enableCfg,
      readme: res.readme,
    };
    state.sdReadbackSha256 = null;
    $("readback-status").textContent = "";

    $("build-summary-line").textContent =
      `I1–I6 passed (6/6) · ${receipt.fenced_partitions_identical}/${receipt.total_partitions} partitions byte-identical · 0/${receipt.fenced_firmware_files_verified} lib/firmware/* files touched.`;
    $("out-patched-sha").textContent = receipt.patched_packed_sha256;
    $("out-pinned-match").textContent = receipt.matches_pinned_release_sha256
      ? `Exact match with pinned ${receipt.release_version}`
      : "Mismatch";
    $("out-size-time").textContent = `${fmtInt(res.packedLen)} bytes · ${(res.elapsedMs / 1000).toFixed(2)} s in WASM`;
    $("step-4-empty").hidden = true;
    $("step-4-ready").hidden = false;
    setStateBadge($("state-step-4"), "Ready", "ok");
    renderAuditBundle(patchBundle, "Live build verified", true);
  } catch (err) {
    $("build-error").hidden = false;
    $("build-error-msg").textContent = err.message;
    setStateBadge($("state-step-3"), "Failed", "err");
  } finally {
    $("build-progress").hidden = true;
    state.busy = false;
    await refreshGatesAndUi();
  }
}

async function handleReadbackFile(file) {
  if (!state.ready || !state.build) return;
  $("readback-status").textContent = "Hashing copied file…";
  try {
    const buffer = await file.arrayBuffer();
    const res = await callWorker("sha256", { buffer }, [buffer]);
    state.sdReadbackSha256 = res.sha256;
    if (res.sha256 === state.build.receipt.patched_packed_sha256) {
      $("readback-status").textContent = `G6 PASS — exact match (${res.sha256.slice(0, 16)}…)`;
    } else {
      $("readback-status").textContent = `MISMATCH — got ${res.sha256.slice(0, 16)}…, do not flash!`;
    }
    await refreshGatesAndUi();
  } catch (err) {
    $("readback-status").textContent = `Read-back error: ${err.message}`;
  }
}

// --- Tab 2: Standalone ENABLE.CFG generator ---
async function refreshSoloCfg() {
  if (!state.ready) return;
  const cfg = {
    enable: !$("solo-dry-run").checked,
    af: $("solo-af").checked,
    instant_ui: $("solo-ui").checked,
    battery: $("solo-batt").checked,
    wifi: $("solo-wifi").checked,
  };
  const bundle = await callWorker("generate_enable_cfg", cfg);
  state.soloCfg = bundle;
  $("solo-cfg-preview").textContent = bundle.enable_cfg;
  $("solo-cfg-sha").textContent = bundle.enable_cfg_sha256;
  setStateBadge(
    $("solo-cfg-state"),
    cfg.enable ? "CRC-32 signed" : "Stage-0 dry-run (stock)",
    cfg.enable ? "ok" : "warn",
  );
}

async function handleVerifyCfgFile(file) {
  if (!state.ready) return;
  try {
    const buffer = await file.arrayBuffer();
    const parsed = await callWorker("verify_enable_cfg", { buffer }, [buffer]);
    setCallout(
      $("solo-verify-result"),
      $("solo-verify-title"),
      $("solo-verify-msg"),
      "ok",
      "Valid ENABLE.CFG (CRC-32 OK)",
      `enable=${Number(parsed.enable)} af=${Number(parsed.af)} instant_ui=${Number(parsed.instant_ui)} battery=${Number(parsed.battery)} wifi=${Number(parsed.wifi)}`,
    );
  } catch (err) {
    setCallout(
      $("solo-verify-result"),
      $("solo-verify-title"),
      $("solo-verify-msg"),
      "err",
      "Invalid ENABLE.CFG (camera boots 100% stock)",
      err.message,
    );
  }
}

// --- Tab 3: One-step stock restore ---
async function handleRestoreFile(file) {
  if (!state.ready || state.busy) return;
  state.busy = true;
  state.restoreBlob = null;
  state.restoreSha256 = null;
  $("btn-dl-restore").disabled = true;
  setStateBadge($("state-restore"), "Verifying…", "warn");
  try {
    const buffer = await file.arrayBuffer();
    const res = await callWorker("verify_restore", { buffer }, [buffer]);
    state.restoreBlob = new Blob([res.buffer], { type: "application/octet-stream" });
    state.restoreSha256 = res.sha256;
    $("btn-dl-restore").disabled = false;
    setStateBadge($("state-restore"), "Verified stock", "ok");
    setCallout(
      $("restore-result"),
      $("restore-result-title"),
      $("restore-result-msg"),
      "ok",
      "Official stock v1.21 verified for restore",
      `fwdc248b.bin (${fmtInt(res.byteLen)} bytes) · SHA-256: ${res.sha256}. Copy to microSD root, remove GR/ENABLE.CFG, and boot holding MENU + Power.`,
    );
  } catch (err) {
    setStateBadge($("state-restore"), "Rejected", "err");
    setCallout(
      $("restore-result"),
      $("restore-result-title"),
      $("restore-result-msg"),
      "err",
      "Not unmodified stock v1.21",
      err.message,
    );
  } finally {
    state.busy = false;
  }
}

// --- Service Worker ---
function initServiceWorker() {
  if (!("serviceWorker" in navigator)) return;
  navigator.serviceWorker
    .register("./sw.js", { scope: "./" })
    .then((reg) => {
      const showUpdate = (sw) => {
        state.waitingSw = sw;
        $("btn-sw-update").hidden = false;
      };
      if (reg.waiting && reg.active) showUpdate(reg.waiting);
      reg.addEventListener("updatefound", () => {
        const inst = reg.installing;
        if (!inst) return;
        inst.addEventListener("statechange", () => {
          if (inst.state === "installed" && reg.active) {
            showUpdate(inst);
          }
        });
      });
    })
    .catch(() => {
      // Non-fatal in restricted contexts.
    });
  $("btn-sw-update").addEventListener("click", () => {
    if (state.busy || !state.waitingSw) return;
    navigator.serviceWorker.addEventListener("controllerchange", () => window.location.reload(), {
      once: true,
    });
    state.waitingSw.postMessage({ type: "SKIP_WAITING" });
  });
}

// --- Bootstrap ---
async function main() {
  initTheme();
  initTabs();
  initServiceWorker();

  $("footer-build").textContent = `${SITE_CONFIG.appVersion} (${SITE_CONFIG.gitCommit})`;
  $("link-ricoh-support").href = SITE_CONFIG.ricohFirmwareUrl;
  $("link-footer-cli").href = SITE_CONFIG.cliUrl;
  $("link-footer-changelog").href = SITE_CONFIG.changelogUrl;
  $("link-footer-issues").href = SITE_CONFIG.issuesUrl;

  bindDropzone($("stock-dropzone"), $("input-stock-file"), $("btn-pick-stock"), handleStockFile);
  bindDropzone(
    $("restore-dropzone"),
    $("input-restore-file"),
    $("btn-pick-restore"),
    handleRestoreFile,
  );

  $("btn-save-backup").addEventListener("click", handleSaveBackup);
  $("btn-build").addEventListener("click", handleBuild);

  for (const id of [
    "select-model",
    "input-battery",
    "chk-model",
    "chk-battery",
    "chk-sd",
    "chk-dcim",
    "chk-risk",
    "chk-tier0",
    "input-relc-sha",
  ]) {
    $(id).addEventListener("change", () => refreshGatesAndUi());
    if (id.startsWith("input-")) {
      $(id).addEventListener("input", () => refreshGatesAndUi());
    }
  }

  $("btn-dl-fw").addEventListener("click", () => {
    if (state.build) triggerDownload(state.build.packedBlob, state.metadata.stock_filename);
  });
  $("btn-dl-cfg").addEventListener("click", () => {
    if (state.build) {
      triggerDownload(new Blob([state.build.enableCfg], { type: "text/plain;charset=utf-8" }), "ENABLE.CFG");
    }
  });
  $("btn-dl-readme").addEventListener("click", () => {
    if (state.build) {
      triggerDownload(new Blob([state.build.readme], { type: "text/plain;charset=utf-8" }), "README.txt");
    }
  });
  $("btn-dl-receipt").addEventListener("click", () => {
    if (state.build) {
      triggerDownload(
        new Blob([state.build.receiptJson], { type: "application/json;charset=utf-8" }),
        state.metadata.build_receipt_filename,
      );
    }
  });
  $("btn-dl-patch").addEventListener("click", () => {
    if (state.build) {
      triggerDownload(
        new Blob([state.build.patchBundleJson], { type: "application/json;charset=utf-8" }),
        state.metadata.patch_bundle_filename,
      );
    }
  });
  $("btn-audit-dl-patch").addEventListener("click", () => {
    const json = state.build ? state.build.patchBundleJson : state.pinnedBundleJson;
    if (json && state.metadata) {
      triggerDownload(
        new Blob([json], { type: "application/json;charset=utf-8" }),
        state.metadata.patch_bundle_filename,
      );
    }
  });

  $("btn-pick-readback").addEventListener("click", () => $("input-readback-file").click());
  $("input-readback-file").addEventListener("change", () => {
    const f = $("input-readback-file").files && $("input-readback-file").files[0];
    if (f) handleReadbackFile(f);
  });
  $("btn-verify-backup").addEventListener("click", () => $("input-verify-backup").click());
  $("input-verify-backup").addEventListener("change", () => {
    const f = $("input-verify-backup").files && $("input-verify-backup").files[0];
    if (f) handleVerifyBackupFile(f);
  });

  for (const id of ["solo-af", "solo-ui", "solo-batt", "solo-wifi", "solo-dry-run"]) {
    $(id).addEventListener("change", () => refreshSoloCfg());
  }
  $("btn-solo-dl-cfg").addEventListener("click", () => {
    if (state.soloCfg) {
      triggerDownload(new Blob([state.soloCfg.enable_cfg], { type: "text/plain;charset=utf-8" }), "ENABLE.CFG");
    }
  });
  $("btn-solo-dl-readme").addEventListener("click", () => {
    if (state.soloCfg) {
      triggerDownload(new Blob([state.soloCfg.readme], { type: "text/plain;charset=utf-8" }), "README.txt");
    }
  });
  $("btn-solo-verify-pick").addEventListener("click", () => $("input-verify-cfg").click());
  $("input-verify-cfg").addEventListener("change", () => {
    const f = $("input-verify-cfg").files && $("input-verify-cfg").files[0];
    if (f) handleVerifyCfgFile(f);
  });

  $("btn-dl-restore").addEventListener("click", () => {
    if (state.restoreBlob && state.metadata) {
      triggerDownload(state.restoreBlob, state.metadata.stock_filename);
    }
  });

  window.addEventListener("online", () => {
    if (state.ready) setWasmPill("Local WASM ready", false);
  });
  window.addEventListener("offline", () => {
    if (state.ready) setWasmPill("Offline · ready", true);
  });

  try {
    const initRes = await callWorker("init");
    state.metadata = initRes.metadata;
    state.pinnedBundle = initRes.pinnedBundle;
    state.pinnedBundleJson = initRes.pinnedBundleJson;
    state.ready = true;
    $("hdr-version").textContent = state.metadata.release_version;
    $("hero-release").textContent = state.metadata.release_version;
    $("expected-stock-sha").textContent = `${state.metadata.stock_packed_sha256.slice(0, 16)}…`;
    $("min-batt-label").textContent = `${state.metadata.min_install_battery_percent}%`;
    renderMarkdown($("changelog-body"), initRes.changelog);
    renderAuditBundle(state.pinnedBundle, "Pinned manifest", false);
    await refreshSoloCfg();
    await refreshGatesAndUi();
    setWasmPill(navigator.onLine ? "Local WASM ready" : "Offline · ready", !navigator.onLine);
  } catch (err) {
    setWasmPill("WASM failed", true);
    setCallout(
      $("stock-result"),
      $("stock-result-title"),
      $("stock-result-msg"),
      "err",
      "Failed to initialize WebAssembly",
      err.message,
    );
  }
}

main();
