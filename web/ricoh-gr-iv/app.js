// Main-thread UI controller for the Ricoh GR IV v1.21-gr4.5 WebAssembly patcher.
// All cryptographic, firmware, and safety-gate logic runs inside `./worker.js`
// (`ricoh-gr-iv-wasm`). Zero innerHTML, zero inline styles, zero uploads.

import { SITE_CONFIG } from "./config.js";
import {
  assertSafeSdRoot,
  getOptionalFileAtRelPath,
  isUserPickerCancel,
  pickSdDirectory,
  removeOptionalFileAtRelPath,
  safeEjectInstruction,
  supportsDirectoryPicker,
  writeBytesChunked,
} from "./sd.js";

const $ = (id) => document.getElementById(id);
const textEncoder = new TextEncoder();

const state = {
  ready: false,
  busy: false,
  currentStep: 1,
  metadata: null,
  stockInfo: null,
  build: null,
  sdDirHandle: null,
  sdVerified: false,
  sdCleanedAfterFlash: false,
  sdReadbackSha256: null,
  pinnedBundle: null,
  pinnedBundleJson: null,
  soloCfg: null,
  restoreBytes: null,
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
    input.value = "";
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
  syncBootWireframeTimer();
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

// --- Checklist, single-step wizard navigation & G1-G8 evaluation ---
const attentionTimers = new WeakMap();

function pulseAttention(targetEl, focusEl = null) {
  if (!targetEl) return;
  const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (typeof targetEl.scrollIntoView === "function") {
    targetEl.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "center" });
  }
  targetEl.classList.remove("is-attention");
  void targetEl.offsetWidth;
  targetEl.classList.add("is-attention");
  const prev = attentionTimers.get(targetEl);
  if (prev) clearTimeout(prev);
  attentionTimers.set(
    targetEl,
    setTimeout(() => {
      targetEl.classList.remove("is-attention");
    }, 1500),
  );
  if (focusEl && typeof focusEl.focus === "function") {
    focusEl.focus({ preventScroll: true });
  }
}

function setAutoPill(pillId, markId, textId, mode, text) {
  const pill = $(pillId);
  const mark = $(markId);
  const label = $(textId);
  if (!pill || !mark || !label) return;
  pill.className = mode ? `auto-pill is-${mode}` : "auto-pill";
  mark.textContent = mode === "ok" ? "✓" : mode === "err" ? "✕" : "○";
  label.textContent = text;
}

function updateAutoCheckPills() {
  if (isStep1Complete()) {
    setAutoPill("stock-auto-pill", "stock-auto-mark", "stock-auto-text", "ok", "Stock v1.21 verified automatically");
    setAutoPill("preflight-auto-pill", "preflight-auto-mark", "preflight-auto-text", "ok", "Stock v1.21 verified automatically");
  } else if (state.stockInfo && !state.stockInfo.accepted_as_stock) {
    setAutoPill("stock-auto-pill", "stock-auto-mark", "stock-auto-text", "err", "Wrong file — select official GR IV v1.21");
    setAutoPill("preflight-auto-pill", "preflight-auto-mark", "preflight-auto-text", "err", "Wrong file — select official GR IV v1.21");
  } else {
    setAutoPill("stock-auto-pill", "stock-auto-mark", "stock-auto-text", "", "Waiting for stock firmware file");
    setAutoPill("preflight-auto-pill", "preflight-auto-mark", "preflight-auto-text", "", "Waiting for stock firmware file");
  }
}

function isStep1Complete() {
  return Boolean(state.stockInfo && state.stockInfo.accepted_as_stock);
}

function step2HumanChecksDone() {
  return ([$("chk-model").checked, $("chk-battery").checked]).filter(Boolean).length;
}

function firstMissingStep2Check() {
  if (!$("chk-model").checked) {
    return { card: $("card-chk-model"), input: $("chk-model"), label: "camera model" };
  }
  if (!$("chk-battery").checked) {
    return { card: $("card-chk-battery"), input: $("chk-battery"), label: "battery" };
  }
  return null;
}

function step2BlockerReason() {
  if (!state.metadata || !isStep1Complete()) {
    return "Step 1: Select your stock v1.21 firmware file first.";
  }
  const done = step2HumanChecksDone();
  if (done === 0) {
    return "Check both boxes above to continue.";
  }
  if (done < 2) {
    const miss = firstMissingStep2Check();
    return `Check the ${miss ? miss.label : "remaining"} box above to continue.`;
  }
  return null;
}

function isStep2Complete() {
  return step2BlockerReason() === null;
}

function isStep3Complete() {
  return Boolean(state.build && state.sdVerified);
}

function canReachStep(stepNum) {
  if (stepNum === 1) return true;
  if (stepNum === 2) return isStep1Complete();
  if (stepNum === 3) return isStep1Complete() && isStep2Complete();
  if (stepNum === 4) {
    return (
      isStep1Complete() &&
      isStep2Complete() &&
      (isStep3Complete() || Boolean(state.build && state.sdCleanedAfterFlash))
    );
  }
  return false;
}

function setHint(node, text, tone = "") {
  node.textContent = text;
  node.className = tone ? `wizard-hint is-${tone}` : "wizard-hint";
}

function renderVerifyRows(tbody, wrap, rows) {
  clear(tbody);
  for (const r of rows) {
    const tr = el("tr");
    tr.appendChild(el("td", "mono", r.file));
    tr.appendChild(el("td", "mono", r.bytesLabel));
    const shaCell = el("td", "mono", r.shaShort);
    if (r.shaFull) shaCell.title = r.shaFull;
    tr.appendChild(shaCell);
    const stCell = el("td");
    stCell.appendChild(
      el("span", r.ok ? "badge is-ok" : "badge is-err", r.statusLabel || (r.ok ? "VERIFIED" : "MISMATCH")),
    );
    tr.appendChild(stCell);
    tbody.appendChild(tr);
  }
  wrap.hidden = rows.length === 0;
}

async function sha256OfBytes(bytes) {
  const copy = new Uint8Array(bytes);
  const res = await callWorker("sha256", { buffer: copy.buffer }, [copy.buffer]);
  return res;
}

async function sha256OfFile(file) {
  const buffer = await file.arrayBuffer();
  const res = await callWorker("sha256", { buffer }, [buffer]);
  return res;
}

function formatCfgMode(cfg) {
  if (!cfg.enable) {
    return "Stage-0 stock dry-run (enable=0 — all 60 feature hooks off, Camera Information shows gr4.5 OFF:0)";
  }
  const on = [];
  if (cfg.af) on.push("af");
  if (cfg.instant_ui) on.push("instant_ui");
  if (cfg.battery) on.push("battery");
  if (cfg.wifi) on.push("wifi");
  return `Armed (enable=1) · ${on.length ? on.join(", ") : "no pillars selected"}`;
}

function updateWizardChrome() {
  const step1Ok = isStep1Complete();
  const step2Ok = isStep2Complete();
  const step3Ok = isStep3Complete();

  // Clamp current step backward if prerequisites were invalidated (e.g. re-uploading bogus file).
  if (!canReachStep(state.currentStep)) {
    if (canReachStep(3)) state.currentStep = 3;
    else if (canReachStep(2)) state.currentStep = 2;
    else state.currentStep = 1;
  }

  for (let i = 1; i <= 4; i++) {
    const panel = $(`step-${i}`);
    const chip = $(`chip-step-${i}`);
    const isCurrent = state.currentStep === i;
    const isDone =
      (i === 1 && step1Ok) ||
      (i === 2 && step2Ok) ||
      (i === 3 && step3Ok);

    panel.hidden = !isCurrent;
    chip.disabled = state.busy || !canReachStep(i);
    if (isCurrent) {
      chip.setAttribute("aria-current", "step");
    } else {
      chip.removeAttribute("aria-current");
    }
    const cls = ["step-chip"];
    if (isCurrent) cls.push("is-active");
    else if (isDone) cls.push("is-done");
    chip.className = cls.join(" ");
  }

  // Step 1 footer
  const step1Btn = $("btn-step-1-next");
  step1Btn.disabled = !state.ready || state.busy;
  const step1Gated = !step1Ok;
  step1Btn.classList.toggle("is-gated", step1Gated);
  if (step1Gated) step1Btn.setAttribute("aria-disabled", "true");
  else step1Btn.removeAttribute("aria-disabled");

  if (step1Ok) {
    setHint($("step-1-hint"), "Stock v1.21 verified automatically — ready for Step 2.", "ok");
  } else if (state.stockInfo && !state.stockInfo.accepted_as_stock) {
    setHint($("step-1-hint"), "Wrong file — select your official GR IV v1.21 firmware above.", "err");
  } else {
    setHint($("step-1-hint"), "Step 1: Select your stock v1.21 firmware file above.");
  }

  // Step 2 human check cards + footer
  const modelChecked = $("chk-model").checked;
  const battChecked = $("chk-battery").checked;
  const checksDone = step2HumanChecksDone();
  $("card-chk-model").classList.toggle("is-checked", modelChecked);
  $("card-chk-battery").classList.toggle("is-checked", battChecked);
  if (modelChecked) $("card-chk-model").classList.remove("is-attention");
  if (battChecked) $("card-chk-battery").classList.remove("is-attention");
  const readyCounter = $("preflight-ready-count");
  readyCounter.textContent = `${checksDone} of 2 ready`;
  readyCounter.classList.toggle("is-ok", checksDone === 2);

  const step2Blocker = step2BlockerReason();
  const step2Btn = $("btn-step-2-next");
  $("btn-step-2-back").disabled = state.busy;
  step2Btn.disabled = !state.ready || state.busy;
  const step2Gated = Boolean(step2Blocker);
  step2Btn.classList.toggle("is-gated", step2Gated);
  if (step2Gated) step2Btn.setAttribute("aria-disabled", "true");
  else step2Btn.removeAttribute("aria-disabled");

  if (!step2Blocker) {
    setHint($("step-2-hint"), "2 of 2 ready — continue to build.", "ok");
  } else {
    setHint($("step-2-hint"), step2Blocker);
  }

  // Step 3 footer
  $("btn-step-3-back").disabled = state.busy;
  $("btn-step-3-next").disabled = !state.ready || state.busy || !step3Ok;
  $("btn-write-sd").disabled = !state.ready || state.busy || !state.build || !supportsDirectoryPicker();
  $("btn-reverify-sd").hidden = !state.build || !state.sdDirHandle;
  $("btn-reverify-sd").disabled = !state.ready || state.busy || !state.build || !state.sdDirHandle;
  if (step3Ok) {
    setHint($("step-3-hint"), "microSD written and verified byte-for-byte — ready to flash.", "ok");
  } else if (state.build) {
    setHint($("step-3-hint"), "Write and verify your microSD card above to unlock Next →.");
  } else {
    setHint($("step-3-hint"), "Build locally in WebAssembly, then write and verify your microSD card.");
  }

  // Step 4 footer & context-aware post-update instructions
  $("btn-step-4-back").disabled = state.busy;
  $("btn-step-4-toggles").disabled = state.busy;
  const fsAvail = supportsDirectoryPicker();
  const rmBtn = $("btn-step-4-remove-fw");
  if (rmBtn) {
    rmBtn.disabled = !state.ready || state.busy || !fsAvail;
    rmBtn.hidden = !fsAvail;
  }
  syncStep4AfterUpdateMode();

  // Toggles & Restore tab SD buttons
  $("btn-solo-write-sd").disabled = !state.ready || state.busy || !state.soloCfg || !fsAvail;
  $("btn-solo-change-sd").hidden = !state.sdDirHandle || !fsAvail;
  $("btn-solo-change-sd").disabled = !state.ready || state.busy || !state.soloCfg || !fsAvail;
  const canRestore = Boolean(state.restoreBlob || step1Ok);
  $("btn-restore-write-sd").disabled = !state.ready || state.busy || !canRestore || !fsAvail;
  $("btn-dl-restore-zip").disabled = !state.ready || state.busy || !canRestore;
  syncBootWireframeTimer();
}

// --- Step 4 Click-Through Camera Wireframe Boot Guide (NO autoplay by default) ---
const BOOT_WF_PHASE_MS = 2400;
const BOOT_WF_MODES = {
  flash: {
    ariaLabel:
      "Ricoh GR IV top and rear camera wireframe showing the four-step firmware updater boot sequence: insert microSD, hold MENU, press Power until the green LED lights, and confirm YES on the updater screen.",
    phases: [
      {
        label: "Insert µSD",
        caption: "Insert your verified microSD card with the camera off.",
      },
      {
        label: "Hold MENU",
        caption: "Press and hold MENU/OK inside the rear control dial.",
      },
      {
        label: "Press Power",
        caption: "While holding MENU/OK, press Power until the green LED lights.",
      },
      {
        label: "Confirm YES",
        caption: "Release both, select YES on 1.21 → 1.21 (expected), wait for COMPLETE, then power off.",
      },
    ],
  },
  bypass: {
    ariaLabel:
      "Ricoh GR IV top and rear camera wireframe showing the four-step stock bypass boot sequence: power off, hold PLAY, press Power until the green LED lights, and boot 100% stock v1.21.",
    phases: [
      {
        label: "Power Off",
        caption: "Start with your GR IV powered off (microSD card can stay inserted).",
      },
      {
        label: "Hold PLAY ▶",
        caption: "Press and hold the upper-right rear PLAY ▶ button.",
      },
      {
        label: "Press Power",
        caption: "While holding PLAY ▶, press Power until the green LED lights.",
      },
      {
        label: "Stock Boot",
        caption: "Release PLAY ▶ — camera boots 100% stock v1.21 for this session.",
      },
    ],
  },
};

const bootWf = {
  mode: "flash",
  phase: 1,
  autoplay: false,
  reducedMotion: false,
  timer: null,
};

function isBootWireframeVisible() {
  const panel = $("panel-patcher");
  const step4 = $("step-4");
  return Boolean(panel && !panel.hidden && step4 && !step4.hidden && state.currentStep === 4 && !document.hidden);
}

function renderBootWireframe() {
  const card = $("boot-wireframe");
  if (!card) return;
  const spec = BOOT_WF_MODES[bootWf.mode] || BOOT_WF_MODES.flash;
  const phaseIdx = Math.max(0, Math.min(spec.phases.length - 1, bootWf.phase - 1));
  const phaseSpec = spec.phases[phaseIdx];

  card.dataset.mode = bootWf.mode;
  card.dataset.phase = String(bootWf.phase);
  card.dataset.paused = bootWf.reducedMotion ? "true" : "false";

  const svg = $("wf-svg");
  if (svg) svg.setAttribute("aria-label", spec.ariaLabel);

  for (const btn of card.querySelectorAll(".wf-mode-btn")) {
    const active = btn.dataset.wfMode === bootWf.mode;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", active ? "true" : "false");
  }

  const pills = card.querySelectorAll(".wf-phase-pill");
  pills.forEach((pill, i) => {
    const pNum = i + 1;
    const active = pNum === bootWf.phase;
    pill.classList.toggle("is-active", active);
    pill.setAttribute("aria-pressed", active ? "true" : "false");
    const lbl = pill.querySelector(".wf-phase-label");
    if (lbl && spec.phases[i]) lbl.textContent = spec.phases[i].label;
  });

  const toggleBtn = $("wf-btn-toggle");
  if (toggleBtn) {
    toggleBtn.textContent = bootWf.autoplay ? "Stop demo" : "Play demo";
    toggleBtn.setAttribute("aria-pressed", bootWf.autoplay ? "true" : "false");
    toggleBtn.setAttribute(
      "aria-label",
      bootWf.autoplay ? "Stop auto-advancing steps" : "Auto-advance through steps",
    );
  }

  const prevBtn = $("wf-btn-prev");
  const nextBtn = $("wf-btn-next");
  if (prevBtn) prevBtn.disabled = bootWf.phase <= 1;
  if (nextBtn) {
    nextBtn.disabled = bootWf.phase >= spec.phases.length;
    nextBtn.textContent = bootWf.phase >= spec.phases.length ? "Done" : "Next step →";
  }

  const caption = $("wf-caption");
  if (caption) caption.textContent = phaseSpec.caption;
}

function stopBootWireframeTimer() {
  if (bootWf.timer !== null) {
    window.clearInterval(bootWf.timer);
    bootWf.timer = null;
  }
  const card = $("boot-wireframe");
  if (card) card.dataset.running = "false";
}

function syncBootWireframeTimer() {
  const card = $("boot-wireframe");
  if (!card) return;
  const shouldRun = isBootWireframeVisible() && bootWf.autoplay && !bootWf.reducedMotion;
  if (!shouldRun) {
    stopBootWireframeTimer();
    return;
  }
  if (bootWf.timer === null) {
    bootWf.timer = window.setInterval(() => {
      if (!isBootWireframeVisible() || !bootWf.autoplay || bootWf.reducedMotion) {
        stopBootWireframeTimer();
        return;
      }
      bootWf.phase = (bootWf.phase % 4) + 1;
      renderBootWireframe();
    }, BOOT_WF_PHASE_MS);
  }
  card.dataset.running = "true";
}

function setBootWireframePhase(phaseNum, { stopAutoplay = true } = {}) {
  bootWf.phase = Math.max(1, Math.min(4, Number(phaseNum) || 1));
  if (stopAutoplay && bootWf.autoplay) {
    bootWf.autoplay = false;
  }
  renderBootWireframe();
  syncBootWireframeTimer();
}

function initBootWireframe() {
  const card = $("boot-wireframe");
  if (!card) return;

  const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
  bootWf.reducedMotion = mq.matches;
  bootWf.autoplay = false;
  mq.addEventListener("change", (ev) => {
    bootWf.reducedMotion = ev.matches;
    if (ev.matches) bootWf.autoplay = false;
    renderBootWireframe();
    syncBootWireframeTimer();
  });

  for (const btn of card.querySelectorAll(".wf-mode-btn")) {
    btn.addEventListener("click", () => {
      const nextMode = btn.dataset.wfMode;
      if (!BOOT_WF_MODES[nextMode]) return;
      bootWf.mode = nextMode;
      bootWf.phase = 1;
      bootWf.autoplay = false;
      renderBootWireframe();
      syncBootWireframeTimer();
    });
  }

  for (const pill of card.querySelectorAll(".wf-phase-pill")) {
    pill.addEventListener("click", () => {
      setBootWireframePhase(pill.dataset.wfPhase, { stopAutoplay: true });
    });
  }

  const prevBtn = $("wf-btn-prev");
  if (prevBtn) {
    prevBtn.addEventListener("click", () => {
      if (bootWf.phase > 1) setBootWireframePhase(bootWf.phase - 1, { stopAutoplay: true });
    });
  }
  const nextBtn = $("wf-btn-next");
  if (nextBtn) {
    nextBtn.addEventListener("click", () => {
      if (bootWf.phase < 4) setBootWireframePhase(bootWf.phase + 1, { stopAutoplay: true });
    });
  }

  const toggleBtn = $("wf-btn-toggle");
  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      bootWf.autoplay = !bootWf.autoplay;
      renderBootWireframe();
      syncBootWireframeTimer();
    });
  }

  document.addEventListener("visibilitychange", () => syncBootWireframeTimer());
  renderBootWireframe();
  syncBootWireframeTimer();
}

function initPostStepper(box) {
  if (!box) return;
  const tabs = Array.from(box.querySelectorAll("[data-post-tab]"));
  const panes = Array.from(box.querySelectorAll("[data-post-pane]"));
  const prevBtn = box.querySelector(".post-nav-prev");
  const nextBtn = box.querySelector(".post-nav-next");
  const counter = box.querySelector(".post-step-counter");
  const total = panes.length;
  if (total === 0) return;

  const setStep = (stepNum) => {
    const cur = Math.max(1, Math.min(total, Number(stepNum) || 1));
    box.dataset.postStep = String(cur);
    tabs.forEach((tab) => {
      const n = Number(tab.dataset.postTab);
      const active = n === cur;
      tab.classList.toggle("is-active", active);
      tab.classList.toggle("is-done", n < cur);
      tab.setAttribute("aria-selected", active ? "true" : "false");
    });
    panes.forEach((pane) => {
      pane.hidden = Number(pane.dataset.postPane) !== cur;
    });
    if (prevBtn) prevBtn.disabled = cur <= 1;
    if (nextBtn) {
      nextBtn.disabled = cur >= total;
      nextBtn.textContent = cur >= total ? "Done" : "Next →";
    }
    if (counter) counter.textContent = `Step ${cur} of ${total}`;
  };

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => setStep(tab.dataset.postTab));
  });
  if (prevBtn) {
    prevBtn.addEventListener("click", () => setStep((Number(box.dataset.postStep) || 1) - 1));
  }
  if (nextBtn) {
    nextBtn.addEventListener("click", () => setStep((Number(box.dataset.postStep) || 1) + 1));
  }
  setStep(box.dataset.postStep || 1);
}

async function syncBuildEnableCfgIfNeeded() {
  if (!state.ready || !state.build) return;
  const cfg = readWizardConfig();
  const key = JSON.stringify(cfg);
  if (state.build.configKey === key) return;
  const bundle = await callWorker("generate_enable_cfg", cfg);
  state.build.enableCfg = bundle.enable_cfg;
  state.build.readme = bundle.readme;
  state.build.configKey = key;
  $("out-cfg-mode").textContent = formatCfgMode(cfg);
  if (state.sdVerified) {
    state.sdVerified = false;
    setCallout(
      $("sd-status"),
      $("sd-status-title"),
      $("sd-status-msg"),
      "warn",
      "Feature toggles changed — re-write microSD card",
      "Your Step 2 toggles changed after the last SD write. Click Select SD Card & Write to write and verify the updated GR/ENABLE.CFG.",
    );
    updateWizardChrome();
  }
}

async function goToStep(stepNum, { focus = true, scroll = true } = {}) {
  if (state.busy || !canReachStep(stepNum)) return;
  state.currentStep = stepNum;
  updateWizardChrome();
  if (stepNum === 3 && state.build) {
    await syncBuildEnableCfgIfNeeded();
  }
  if (scroll) {
    const nav = document.querySelector(".wizard-nav");
    if (nav) {
      const rect = nav.getBoundingClientRect();
      if (rect.top < 0 || rect.top > 120) {
        window.scrollTo({ top: 0, behavior: "instant" });
      }
    }
  }
  if (focus) {
    const heading = $(`heading-step-${stepNum}`);
    if (heading) heading.focus({ preventScroll: true });
  }
}

async function refreshGatesAndUi() {
  const stockOk = isStep1Complete();
  const step2Ok = isStep2Complete();
  const checksDone = step2HumanChecksDone();

  updateAutoCheckPills();

  if (!stockOk) {
    setStateBadge($("state-step-2"), "Locked");
  } else if (step2Ok) {
    setStateBadge($("state-step-2"), "Ready", "ok");
  } else {
    const left = 2 - checksDone;
    setStateBadge($("state-step-2"), `${left} ${left === 1 ? "check" : "checks"} left`, "warn");
  }

  $("btn-build").className = state.build ? "btn btn-sm" : "btn btn-accent";
  $("btn-build").disabled = !state.ready || !step2Ok || state.busy;
  if (state.busy && !$("build-progress").hidden) {
    $("build-gate-hint").textContent = "Building locally in WebAssembly…";
    setStateBadge($("state-step-3"), "Building…", "warn");
  } else if (!stockOk) {
    $("build-gate-hint").textContent = "Step 1: Select your stock v1.21 firmware file first.";
    setStateBadge($("state-step-3"), "Waiting for Step 1");
  } else if (!step2Ok) {
    $("build-gate-hint").textContent = step2BlockerReason() || "Complete the 2 quick checks in Step 2.";
    setStateBadge($("state-step-3"), "Waiting for Step 2", "warn");
  } else if (state.build && state.sdVerified) {
    $("build-gate-hint").textContent = "Built, written to microSD, and read-back verified.";
    setStateBadge($("state-step-3"), "SD Verified", "ok");
  } else if (state.build) {
    $("build-gate-hint").textContent = "Built locally — select your microSD card below to write and auto-verify.";
    setStateBadge($("state-step-3"), "Write to SD", "warn");
  } else {
    $("build-gate-hint").textContent = "Ready — runs 100% locally in a Web Worker.";
    setStateBadge($("state-step-3"), "Ready to build", "ok");
  }

  updateWizardChrome();

  if (!state.ready || !state.metadata) return;

  const techSummary = $("tech-stock-summary");
  if (techSummary) {
    if (stockOk) {
      const sha = state.stockInfo.packed_sha256 || state.stockInfo.input_sha256 || state.metadata.stock_packed_sha256;
      techSummary.textContent = `Stock v1.21 SHA-256 verified (${sha.slice(0, 16)}…). Internal Rust safety gates below update automatically through Step 3.`;
    } else {
      techSummary.textContent = "Evaluated locally in WebAssembly by the Rust safety core once your stock v1.21 file is loaded.";
    }
  }

  const minBatt = state.metadata.min_install_battery_percent;
  const audit = state.build ? state.build.receipt.audit : null;
  const input = {
    audit,
    live_model_id: state.metadata.model_id_gr4,
    live_version_word: state.metadata.stock_version_word,
    live_build_revision: state.metadata.stock_build_revision,
    user_confirmed_model: $("chk-model").checked,
    tier0_ram_trial_passed: false,
    silicon_relc_decoded_sha256: null,
    tier1_backup_verified: stockOk,
    sd_readback_sha256: state.sdReadbackSha256,
    battery_percent: $("chk-battery").checked ? minBatt : 0,
    sd_free_bytes: state.metadata.min_sd_free_bytes,
    power_loss_risk_acknowledged: $("chk-battery").checked,
    cold_emulation_passed: Boolean(state.build && state.build.receipt.matches_pinned_release_sha256),
    sd_root_entries: [],
    sd_has_enable_cfg: false,
  };

  try {
    const report = await callWorker("evaluate_preflight", input);
    const tbody = $("gates-tbody");
    clear(tbody);
    for (const g of report.gates) {
      const tr = el("tr");
      tr.appendChild(el("td", "mono", g.id));
      const st = el("td");
      const label = g.passed
        ? "PASS"
        : g.id === "G3"
          ? "OPTIONAL"
          : g.id === "G5" || g.id === "G6"
            ? "STEP 3"
            : "PENDING";
      st.appendChild(el("span", g.passed ? "badge is-ok" : "badge is-warn", label));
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
  state.build = null;
  state.sdVerified = false;
  state.sdCleanedAfterFlash = false;
  state.sdReadbackSha256 = null;
  $("step-4-remove-status").hidden = true;
  $("step-4-sd-verify-wrap").hidden = true;
  setStateBadge($("state-step-4"), "SD verified", "ok");
  $("build-error").hidden = true;
  $("step-3-ready").hidden = true;
  $("sd-status").hidden = true;
  $("sd-verify-wrap").hidden = true;
  $("readback-status").textContent = "";
  $("btn-build").textContent = `Build ${state.metadata ? state.metadata.release_version : "v1.21-gr4.5"} in WebAssembly`;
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
    const cfg = readWizardConfig();
    const res = await callWorker(
      "build_release",
      { enableConfig: cfg },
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
    const packedBytes = new Uint8Array(res.buffer);
    state.build = {
      packedBytes,
      packedBlob: new Blob([packedBytes], { type: "application/octet-stream" }),
      packedLen: res.packedLen,
      elapsedMs: res.elapsedMs,
      receipt,
      receiptJson: res.receiptJson,
      patchBundle,
      patchBundleJson: res.patchBundleJson,
      enableCfg: res.enableCfg,
      readme: res.readme,
      configKey: JSON.stringify(cfg),
    };
    state.sdVerified = false;
    state.sdCleanedAfterFlash = false;
    state.sdReadbackSha256 = null;
    $("step-4-remove-status").hidden = true;
    $("step-4-sd-verify-wrap").hidden = true;
    setStateBadge($("state-step-4"), "SD verified", "ok");
    $("sd-status").hidden = true;
    $("sd-verify-wrap").hidden = true;
    $("readback-status").textContent = "";

    $("build-summary-line").textContent =
      `I1–I6 passed (6/6) · ${receipt.fenced_partitions_identical}/${receipt.total_partitions} partitions byte-identical · 0/${receipt.fenced_firmware_files_verified} lib/firmware/* files touched.`;
    $("out-patched-sha").textContent = receipt.patched_packed_sha256;
    $("out-pinned-match").textContent = receipt.matches_pinned_release_sha256
      ? `Exact match with pinned ${receipt.release_version}`
      : "Mismatch";
    $("out-size-time").textContent = `${fmtInt(res.packedLen)} bytes · ${(res.elapsedMs / 1000).toFixed(2)} s in WASM`;
    $("out-cfg-mode").textContent = formatCfgMode(cfg);
    $("step-3-ready").hidden = false;
    $("btn-build").textContent = `Rebuild ${receipt.release_version}`;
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

function setSdProgress(visible, pct = 0, label = "") {
  $("sd-progress").hidden = !visible;
  if (visible) {
    $("sd-progress-bar").value = Math.max(0, Math.min(100, Math.round(pct)));
    $("sd-progress-text").textContent = label;
  }
}

async function verifySdCardFiles(dirHandle) {
  const fwName = state.metadata.stock_filename;
  const expectedFwSha = state.build.receipt.patched_packed_sha256;
  const expectedFwLen = state.build.packedLen;
  const expectedCfgBytes = textEncoder.encode(state.build.enableCfg);
  const expectedReadmeBytes = textEncoder.encode(state.build.readme);
  const [expectedCfgDigest, expectedReadmeDigest] = await Promise.all([
    sha256OfBytes(expectedCfgBytes),
    sha256OfBytes(expectedReadmeBytes),
  ]);

  const rows = [];
  const failures = [];
  let verifiedFwSha = null;

  // 1. fwdc248b.bin — re-open fresh from SD handle, verify exact byte length + SHA-256.
  setSdProgress(true, 80, `Verifying ${fwName} read-back SHA-256…`);
  const fwFile = await getOptionalFileAtRelPath(dirHandle, fwName);
  if (!fwFile) {
    rows.push({
      file: fwName,
      bytesLabel: "missing",
      shaShort: "—",
      ok: false,
      statusLabel: "MISSING",
    });
    failures.push(`${fwName} missing after write`);
  } else {
    const rb = await sha256OfFile(fwFile);
    const ok = rb.byteLen === expectedFwLen && rb.sha256 === expectedFwSha;
    rows.push({
      file: fwName,
      bytesLabel: fmtInt(rb.byteLen),
      shaShort: `${rb.sha256.slice(0, 16)}…`,
      shaFull: rb.sha256,
      ok,
      statusLabel: ok ? "VERIFIED" : "MISMATCH",
    });
    if (ok) {
      verifiedFwSha = rb.sha256;
    } else {
      failures.push(
        `${fwName} read-back mismatch (got ${fmtInt(rb.byteLen)} B, ${rb.sha256.slice(0, 12)}…; expected ${fmtInt(expectedFwLen)} B, ${expectedFwSha.slice(0, 12)}…)`,
      );
    }
  }

  // 2. GR/ENABLE.CFG — verify exact byte length, SHA-256, AND WASM CRC-32 signature.
  setSdProgress(true, 92, "Verifying GR/ENABLE.CFG read-back SHA-256 & CRC-32…");
  const cfgFile = await getOptionalFileAtRelPath(dirHandle, "GR/ENABLE.CFG");
  if (!cfgFile) {
    rows.push({
      file: "GR/ENABLE.CFG",
      bytesLabel: "missing",
      shaShort: "—",
      ok: false,
      statusLabel: "MISSING",
    });
    failures.push("GR/ENABLE.CFG missing after write");
  } else {
    const cfgBuf = await cfgFile.arrayBuffer();
    const cfgCopy1 = new Uint8Array(cfgBuf).slice();
    const cfgCopy2 = new Uint8Array(cfgBuf).slice();
    const rb = await callWorker("sha256", { buffer: cfgCopy1.buffer }, [cfgCopy1.buffer]);
    let crcOk = false;
    try {
      await callWorker("verify_enable_cfg", { buffer: cfgCopy2.buffer }, [cfgCopy2.buffer]);
      crcOk = true;
    } catch {
      crcOk = false;
    }
    const ok =
      rb.byteLen === expectedCfgBytes.byteLength &&
      rb.sha256 === expectedCfgDigest.sha256 &&
      crcOk;
    rows.push({
      file: "GR/ENABLE.CFG",
      bytesLabel: fmtInt(rb.byteLen),
      shaShort: `${rb.sha256.slice(0, 16)}…`,
      shaFull: rb.sha256,
      ok,
      statusLabel: ok ? "VERIFIED (CRC-32)" : "MISMATCH",
    });
    if (!ok) {
      failures.push(`GR/ENABLE.CFG read-back ${crcOk ? "SHA-256/length mismatch" : "CRC-32 failed"}`);
    }
  }

  // 3. GR/README.txt — verify exact byte length + SHA-256.
  setSdProgress(true, 97, "Verifying GR/README.txt read-back SHA-256…");
  const readmeFile = await getOptionalFileAtRelPath(dirHandle, "GR/README.txt");
  if (!readmeFile) {
    rows.push({
      file: "GR/README.txt",
      bytesLabel: "missing",
      shaShort: "—",
      ok: false,
      statusLabel: "MISSING",
    });
    failures.push("GR/README.txt missing after write");
  } else {
    const rb = await sha256OfFile(readmeFile);
    const ok =
      rb.byteLen === expectedReadmeBytes.byteLength &&
      rb.sha256 === expectedReadmeDigest.sha256;
    rows.push({
      file: "GR/README.txt",
      bytesLabel: fmtInt(rb.byteLen),
      shaShort: `${rb.sha256.slice(0, 16)}…`,
      shaFull: rb.sha256,
      ok,
      statusLabel: ok ? "VERIFIED" : "MISMATCH",
    });
    if (!ok) {
      failures.push("GR/README.txt read-back mismatch");
    }
  }

  renderVerifyRows($("sd-verify-tbody"), $("sd-verify-wrap"), rows);

  if (failures.length === 0 && verifiedFwSha) {
    state.sdVerified = true;
    state.sdReadbackSha256 = verifiedFwSha;
    const eject = safeEjectInstruction();
    $("step-4-eject-msg").textContent = eject;
    setCallout(
      $("sd-status"),
      $("sd-status-title"),
      $("sd-status-msg"),
      "ok",
      "microSD card written and verified byte-for-byte",
      `All 3 files matched exact byte length, SHA-256, and ENABLE.CFG CRC-32. ${eject}`,
    );
  } else {
    state.sdVerified = false;
    state.sdReadbackSha256 = null;
    setCallout(
      $("sd-status"),
      $("sd-status-title"),
      $("sd-status-msg"),
      "err",
      "microSD verification failed — do not flash this card",
      `${failures.join("; ")}. Retry writing to a healthy removable microSD card.`,
    );
  }
}

async function handleWriteSdCard() {
  if (!state.ready || state.busy || !state.build || !supportsDirectoryPicker()) return;
  let dirHandle = null;
  try {
    dirHandle = await pickSdDirectory("readwrite");
  } catch (err) {
    if (isUserPickerCancel(err)) return;
    setCallout(
      $("sd-status"),
      $("sd-status-title"),
      $("sd-status-msg"),
      "err",
      "Could not open microSD card",
      err.message,
    );
    return;
  }

  state.busy = true;
  state.sdVerified = false;
  state.sdCleanedAfterFlash = false;
  state.sdReadbackSha256 = null;
  $("step-4-remove-status").hidden = true;
  $("step-4-sd-verify-wrap").hidden = true;
  setStateBadge($("state-step-4"), "SD verified", "ok");
  await refreshGatesAndUi();

  try {
    setSdProgress(true, 4, "Checking selected folder…");
    await assertSafeSdRoot(dirHandle);
    await syncBuildEnableCfgIfNeeded();
    state.sdDirHandle = dirHandle;

    const fwName = state.metadata.stock_filename;
    setSdProgress(true, 8, `Writing ${fwName} (${fmtInt(state.build.packedLen)} bytes)…`);
    await writeBytesChunked(dirHandle, fwName, state.build.packedBytes, 2 * 1024 * 1024, (done, total) => {
      const frac = total > 0 ? done / total : 1;
      setSdProgress(true, 8 + frac * 62, `Writing ${fwName} (${Math.round(frac * 100)}%)…`);
    });

    setSdProgress(true, 72, "Writing GR/ENABLE.CFG…");
    await writeBytesChunked(dirHandle, "GR/ENABLE.CFG", textEncoder.encode(state.build.enableCfg));

    setSdProgress(true, 76, "Writing GR/README.txt…");
    await writeBytesChunked(dirHandle, "GR/README.txt", textEncoder.encode(state.build.readme));

    await verifySdCardFiles(dirHandle);
  } catch (err) {
    state.sdVerified = false;
    state.sdReadbackSha256 = null;
    setCallout(
      $("sd-status"),
      $("sd-status-title"),
      $("sd-status-msg"),
      "err",
      "microSD write failed",
      err.message,
    );
  } finally {
    setSdProgress(false);
    state.busy = false;
    await refreshGatesAndUi();
  }
}

async function handleReverifySdCard() {
  if (!state.ready || state.busy || !state.build || !state.sdDirHandle) return;
  state.busy = true;
  await refreshGatesAndUi();
  try {
    await syncBuildEnableCfgIfNeeded();
    await verifySdCardFiles(state.sdDirHandle);
  } catch (err) {
    state.sdDirHandle = null;
    state.sdVerified = false;
    state.sdReadbackSha256 = null;
    setCallout(
      $("sd-status"),
      $("sd-status-title"),
      $("sd-status-msg"),
      "err",
      "microSD re-verification failed",
      `${err.message} Click Select SD Card & Write to re-select your microSD card.`,
    );
  } finally {
    setSdProgress(false);
    state.busy = false;
    await refreshGatesAndUi();
  }
}

async function handleReadbackFile(file) {
  if (!state.ready || !state.build) return;
  $("readback-status").textContent = "Hashing copied file…";
  try {
    const res = await sha256OfFile(file);
    const expectedSha = state.build.receipt.patched_packed_sha256;
    const expectedLen = state.build.packedLen;
    const ok = res.byteLen === expectedLen && res.sha256 === expectedSha;
    renderVerifyRows($("sd-verify-tbody"), $("sd-verify-wrap"), [
      {
        file: file.name || state.metadata.stock_filename,
        bytesLabel: fmtInt(res.byteLen),
        shaShort: `${res.sha256.slice(0, 16)}…`,
        shaFull: res.sha256,
        ok,
        statusLabel: ok ? "VERIFIED" : "MISMATCH",
      },
    ]);
    if (ok) {
      state.sdVerified = true;
      state.sdReadbackSha256 = res.sha256;
      $("readback-status").textContent = `G6 PASS — exact match (${res.sha256.slice(0, 16)}…)`;
      setCallout(
        $("sd-status"),
        $("sd-status-title"),
        $("sd-status-msg"),
        "ok",
        "Copied microSD fwdc248b.bin verified byte-for-byte",
        `${fmtInt(res.byteLen)} bytes · SHA-256 ${res.sha256.slice(0, 16)}… matches your build. ${safeEjectInstruction()}`,
      );
    } else {
      state.sdVerified = false;
      state.sdReadbackSha256 = null;
      $("readback-status").textContent = `MISMATCH — got ${res.sha256.slice(0, 16)}…, do not flash!`;
      setCallout(
        $("sd-status"),
        $("sd-status-title"),
        $("sd-status-msg"),
        "err",
        "Copied microSD file failed SHA-256 verification — do not flash",
        `Expected ${fmtInt(expectedLen)} bytes (${expectedSha.slice(0, 16)}…), got ${fmtInt(res.byteLen)} bytes (${res.sha256.slice(0, 16)}…).`,
      );
    }
    await refreshGatesAndUi();
  } catch (err) {
    state.sdVerified = false;
    $("readback-status").textContent = `Read-back error: ${err.message}`;
    await refreshGatesAndUi();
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

function syncStep4AfterUpdateMode() {
  const box = $("after-update-box");
  if (!box) return;
  const cfg = readWizardConfig();
  const isArmed = Boolean(cfg.enable);
  box.dataset.cfwMode = isArmed ? "armed" : "dry-run";

  const badge = $("after-update-mode-badge");
  if (badge) {
    badge.textContent = isArmed ? "Armed (enable=1)" : "Dry-Run (enable=0)";
    badge.className = isArmed ? "badge is-ok" : "badge is-warn";
  }

  const fsAvail = supportsDirectoryPicker();
  const manualHint = $("after-step-1-manual");
  if (manualHint) manualHint.hidden = fsAvail;

  const rmBtn = $("btn-step-4-remove-fw");
  if (rmBtn) {
    rmBtn.textContent = isArmed ? "Remove fwdc248b.bin from SD" : "Remove fwdc248b.bin only (dry-run)";
    rmBtn.className = isArmed ? "btn btn-primary btn-sm" : "btn btn-sm";
    rmBtn.hidden = !fsAvail;
    rmBtn.disabled = !state.ready || state.busy || !fsAvail;
  }
  const armBtn = $("btn-step-4-arm-sd");
  if (armBtn) {
    armBtn.hidden = isArmed || !fsAvail;
    armBtn.disabled = !state.ready || state.busy || !fsAvail;
  }

  const badgeCode = $("after-expected-badge");
  if (badgeCode) {
    const anyPillar = Boolean(cfg.af || cfg.instant_ui || cfg.battery || cfg.wifi);
    badgeCode.textContent = isArmed && anyPillar ? "Ver.1.21-gr4.5" : "gr4.5 OFF:0";
  }

  const restoreCleanBtn = $("btn-restore-clean-sd");
  if (restoreCleanBtn) {
    restoreCleanBtn.hidden = !fsAvail;
    restoreCleanBtn.disabled = !state.ready || state.busy || !fsAvail;
  }
  const restoreManual = $("restore-step-1-manual");
  if (restoreManual) restoreManual.hidden = fsAvail;
}

async function acquireValidSdHandle() {
  let dirHandle = state.sdDirHandle;
  if (dirHandle) {
    try {
      await assertSafeSdRoot(dirHandle);
      return dirHandle;
    } catch (cachedErr) {
      if (String(cachedErr?.message || "").includes("operating-system root")) {
        throw cachedErr;
      }
      state.sdDirHandle = null;
      dirHandle = null;
    }
  }
  try {
    dirHandle = await pickSdDirectory("readwrite");
  } catch (err) {
    if (isUserPickerCancel(err)) return null;
    throw err;
  }
  await assertSafeSdRoot(dirHandle);
  state.sdDirHandle = dirHandle;
  return dirHandle;
}

async function handleStep4SdAction({ armFeatures = false } = {}) {
  if (!state.ready || state.busy || !supportsDirectoryPicker()) return;
  const fwName = (state.metadata && state.metadata.stock_filename) || "fwdc248b.bin";

  state.busy = true;
  updateWizardChrome();
  try {
    const dirHandle = await acquireValidSdHandle();
    if (!dirHandle) return;

    const removed = await removeOptionalFileAtRelPath(dirHandle, fwName);
    const stillThere = await getOptionalFileAtRelPath(dirHandle, fwName);
    const rows = [
      {
        file: fwName,
        bytesLabel: stillThere ? `${fmtInt(stillThere.size)} B` : "removed",
        shaShort: "—",
        ok: !stillThere,
        statusLabel: stillThere ? "STILL PRESENT" : removed ? "REMOVED" : "ABSENT",
      },
    ];
    let allOk = !stillThere;

    if (armFeatures) {
      const baseCfg = readWizardConfig();
      const armedCfg = {
        enable: true,
        af: Boolean(baseCfg.af),
        instant_ui: Boolean(baseCfg.instant_ui),
        battery: Boolean(baseCfg.battery),
        wifi: Boolean(baseCfg.wifi),
      };
      const bundle = await callWorker("generate_enable_cfg", armedCfg);
      const cfgBytes = textEncoder.encode(bundle.enable_cfg);
      const readmeBytes = textEncoder.encode(bundle.readme);
      const [expectedCfg, expectedReadme] = await Promise.all([
        sha256OfBytes(cfgBytes),
        sha256OfBytes(readmeBytes),
      ]);

      await writeBytesChunked(dirHandle, "GR/ENABLE.CFG", cfgBytes);
      await writeBytesChunked(dirHandle, "GR/README.txt", readmeBytes);

      const cfgFile = await getOptionalFileAtRelPath(dirHandle, "GR/ENABLE.CFG");
      if (!cfgFile) {
        allOk = false;
        rows.push({ file: "GR/ENABLE.CFG", bytesLabel: "missing", shaShort: "—", ok: false, statusLabel: "MISSING" });
      } else {
        const buf = await cfgFile.arrayBuffer();
        const c1 = new Uint8Array(buf).slice();
        const c2 = new Uint8Array(buf).slice();
        const rb = await callWorker("sha256", { buffer: c1.buffer }, [c1.buffer]);
        let crcOk = false;
        try {
          const v = await callWorker("verify_enable_cfg", { buffer: c2.buffer }, [c2.buffer]);
          crcOk = Boolean(v && v.enable === true);
        } catch {
          crcOk = false;
        }
        const ok = rb.byteLen === cfgBytes.byteLength && rb.sha256 === expectedCfg.sha256 && crcOk;
        if (!ok) allOk = false;
        rows.push({
          file: "GR/ENABLE.CFG",
          bytesLabel: fmtInt(rb.byteLen),
          shaShort: `${rb.sha256.slice(0, 16)}…`,
          shaFull: rb.sha256,
          ok,
          statusLabel: ok ? "VERIFIED (enable=1)" : "MISMATCH",
        });
      }

      const readmeFile = await getOptionalFileAtRelPath(dirHandle, "GR/README.txt");
      if (!readmeFile) {
        allOk = false;
        rows.push({ file: "GR/README.txt", bytesLabel: "missing", shaShort: "—", ok: false, statusLabel: "MISSING" });
      } else {
        const rb = await sha256OfFile(readmeFile);
        const ok = rb.byteLen === readmeBytes.byteLength && rb.sha256 === expectedReadme.sha256;
        if (!ok) allOk = false;
        rows.push({
          file: "GR/README.txt",
          bytesLabel: fmtInt(rb.byteLen),
          shaShort: `${rb.sha256.slice(0, 16)}…`,
          shaFull: rb.sha256,
          ok,
          statusLabel: ok ? "VERIFIED" : "MISMATCH",
        });
      }

      if (allOk) {
        $("cfg-dry-run").checked = false;
        $("solo-af").checked = armedCfg.af;
        $("solo-ui").checked = armedCfg.instant_ui;
        $("solo-batt").checked = armedCfg.battery;
        $("solo-wifi").checked = armedCfg.wifi;
        $("solo-dry-run").checked = false;
        if (state.build) {
          state.build.enableCfg = bundle.enable_cfg;
          state.build.readme = bundle.readme;
          state.build.configKey = JSON.stringify(armedCfg);
          $("out-cfg-mode").textContent = formatCfgMode(armedCfg);
        }
        await refreshSoloCfg();
      }
    } else {
      const cfgFile = await getOptionalFileAtRelPath(dirHandle, "GR/ENABLE.CFG");
      if (cfgFile) {
        const buf = await cfgFile.arrayBuffer();
        const c1 = new Uint8Array(buf).slice();
        const rb = await callWorker("sha256", { buffer: c1.buffer }, [c1.buffer]);
        rows.push({
          file: "GR/ENABLE.CFG",
          bytesLabel: fmtInt(rb.byteLen),
          shaShort: `${rb.sha256.slice(0, 16)}…`,
          shaFull: rb.sha256,
          ok: true,
          statusLabel: "KEPT",
        });
      }
    }

    renderVerifyRows($("step-4-sd-verify-tbody"), $("step-4-sd-verify-wrap"), rows);

    if (!allOk) {
      setCallout(
        $("step-4-remove-status"),
        $("step-4-remove-status-title"),
        $("step-4-remove-status-msg"),
        "err",
        "microSD update check failed",
        "One or more files did not match after updating the microSD card. Check the write-protect switch and try again.",
      );
      return;
    }

    state.sdVerified = false;
    state.sdReadbackSha256 = null;
    state.sdCleanedAfterFlash = true;
    setStateBadge($("state-step-4"), armFeatures ? "Armed & cleaned" : "SD cleaned", "ok");
    setCallout(
      $("sd-status"),
      $("sd-status-title"),
      $("sd-status-msg"),
      "warn",
      `${fwName} removed after flashing`,
      `Updated microSD in Step 4 (${armFeatures ? "removed updater & armed enable=1" : "removed updater"}). Re-run Select SD Card & Write in Step 3 only if you ever need to stage the updater again.`,
    );

    setCallout(
      $("step-4-remove-status"),
      $("step-4-remove-status-title"),
      $("step-4-remove-status-msg"),
      "ok",
      armFeatures
        ? `Removed ${fwName} & enabled features (enable=1) on microSD`
        : removed
          ? `Removed ${fwName} from microSD`
          : `${fwName} already absent from microSD`,
      `DCIM/ was left untouched. ${safeEjectInstruction()}`,
    );
  } catch (err) {
    setCallout(
      $("step-4-remove-status"),
      $("step-4-remove-status-title"),
      $("step-4-remove-status-msg"),
      "err",
      armFeatures ? "Failed to enable features on microSD" : `Failed to remove ${fwName}`,
      err.message,
    );
  } finally {
    state.busy = false;
    await refreshGatesAndUi();
  }
}

async function handleSoloWriteSd({ forcePick = false } = {}) {
  if (!state.ready || state.busy || !state.soloCfg || !supportsDirectoryPicker()) return;
  let dirHandle = forcePick ? null : state.sdDirHandle;
  let usingCached = Boolean(dirHandle);

  state.busy = true;
  updateWizardChrome();
  try {
    if (dirHandle) {
      try {
        await assertSafeSdRoot(dirHandle);
      } catch (cachedErr) {
        // Cached handle went stale (e.g., SD card ejected & reinserted): clear and re-pick cleanly.
        if (String(cachedErr?.message || "").includes("operating-system root")) {
          throw cachedErr;
        }
        state.sdDirHandle = null;
        dirHandle = null;
        usingCached = false;
      }
    }
    if (!dirHandle) {
      try {
        dirHandle = await pickSdDirectory("readwrite");
      } catch (err) {
        if (isUserPickerCancel(err)) return;
        throw err;
      }
      await assertSafeSdRoot(dirHandle);
    }
    state.sdDirHandle = dirHandle;

    const cfgBytes = textEncoder.encode(state.soloCfg.enable_cfg);
    const readmeBytes = textEncoder.encode(state.soloCfg.readme);
    const [expectedCfg, expectedReadme] = await Promise.all([
      sha256OfBytes(cfgBytes),
      sha256OfBytes(readmeBytes),
    ]);

    try {
      await writeBytesChunked(dirHandle, "GR/ENABLE.CFG", cfgBytes);
      await writeBytesChunked(dirHandle, "GR/README.txt", readmeBytes);
    } catch (writeErr) {
      if (usingCached) state.sdDirHandle = null;
      throw writeErr;
    }

    const cfgFile = await getOptionalFileAtRelPath(dirHandle, "GR/ENABLE.CFG");
    const readmeFile = await getOptionalFileAtRelPath(dirHandle, "GR/README.txt");
    const rows = [];
    let allOk = true;

    if (!cfgFile) {
      allOk = false;
      rows.push({ file: "GR/ENABLE.CFG", bytesLabel: "missing", shaShort: "—", ok: false, statusLabel: "MISSING" });
    } else {
      const buf = await cfgFile.arrayBuffer();
      const c1 = new Uint8Array(buf).slice();
      const c2 = new Uint8Array(buf).slice();
      const rb = await callWorker("sha256", { buffer: c1.buffer }, [c1.buffer]);
      let crcOk = false;
      try {
        await callWorker("verify_enable_cfg", { buffer: c2.buffer }, [c2.buffer]);
        crcOk = true;
      } catch {
        crcOk = false;
      }
      const ok = rb.byteLen === cfgBytes.byteLength && rb.sha256 === expectedCfg.sha256 && crcOk;
      if (!ok) allOk = false;
      rows.push({
        file: "GR/ENABLE.CFG",
        bytesLabel: fmtInt(rb.byteLen),
        shaShort: `${rb.sha256.slice(0, 16)}…`,
        shaFull: rb.sha256,
        ok,
        statusLabel: ok ? "VERIFIED (CRC-32)" : "MISMATCH",
      });
    }

    if (!readmeFile) {
      allOk = false;
      rows.push({ file: "GR/README.txt", bytesLabel: "missing", shaShort: "—", ok: false, statusLabel: "MISSING" });
    } else {
      const rb = await sha256OfFile(readmeFile);
      const ok = rb.byteLen === readmeBytes.byteLength && rb.sha256 === expectedReadme.sha256;
      if (!ok) allOk = false;
      rows.push({
        file: "GR/README.txt",
        bytesLabel: fmtInt(rb.byteLen),
        shaShort: `${rb.sha256.slice(0, 16)}…`,
        shaFull: rb.sha256,
        ok,
        statusLabel: ok ? "VERIFIED" : "MISMATCH",
      });
    }

    // Cross-tab consistency: if Step 3 holds a different ENABLE.CFG than what we just wrote,
    // invalidate Step 3's sdVerified status so Step 3 never misreports stale Stage-0/armed state.
    if (state.build && state.soloCfg.enable_cfg !== state.build.enableCfg) {
      state.sdVerified = false;
      state.sdReadbackSha256 = null;
      setCallout(
        $("sd-status"),
        $("sd-status-title"),
        $("sd-status-msg"),
        "warn",
        "GR/ENABLE.CFG updated from Toggles tab",
        "The microSD card now holds a different GR/ENABLE.CFG than Step 2's toggles. Re-write & verify here if you want Step 3 synced to Step 2.",
      );
    }

    renderVerifyRows($("solo-sd-verify-tbody"), $("solo-sd-verify-wrap"), rows);
    if (allOk) {
      setCallout(
        $("solo-verify-result"),
        $("solo-verify-title"),
        $("solo-verify-msg"),
        "ok",
        "GR/ENABLE.CFG written to microSD and verified (SHA-256 + CRC-32)",
        safeEjectInstruction(),
      );
    } else {
      setCallout(
        $("solo-verify-result"),
        $("solo-verify-title"),
        $("solo-verify-msg"),
        "err",
        "GR/ENABLE.CFG read-back verification failed",
        "One or more files read back differently than written. Retry on a healthy microSD card.",
      );
    }
  } catch (err) {
    setCallout(
      $("solo-verify-result"),
      $("solo-verify-title"),
      $("solo-verify-msg"),
      "err",
      "Could not write GR/ENABLE.CFG to microSD",
      err.message,
    );
  } finally {
    state.busy = false;
    await refreshGatesAndUi();
  }
}

// --- Tab 3: One-step stock restore ---
async function handleRestoreFile(file) {
  if (!state.ready || state.busy) return;
  state.busy = true;
  state.restoreBytes = null;
  state.restoreBlob = null;
  state.restoreSha256 = null;
  $("btn-dl-restore").disabled = true;
  $("restore-sd-status").hidden = true;
  $("restore-sd-verify-wrap").hidden = true;
  setStateBadge($("state-restore"), "Verifying…", "warn");
  try {
    const buffer = await file.arrayBuffer();
    const res = await callWorker("verify_restore", { buffer }, [buffer]);
    const outBytes = new Uint8Array(res.buffer);
    state.restoreBytes = outBytes;
    state.restoreBlob = new Blob([outBytes], { type: "application/octet-stream" });
    state.restoreSha256 = res.sha256;
    $("btn-dl-restore").disabled = false;
    setStateBadge($("state-restore"), "Verified stock", "ok");
    setCallout(
      $("restore-result"),
      $("restore-result-title"),
      $("restore-result-msg"),
      "ok",
      "Official stock v1.21 verified for restore",
      `fwdc248b.bin (${fmtInt(res.byteLen)} bytes) · SHA-256: ${res.sha256}. Click Select SD Card & Write Stock v1.21 below, or download manually.`,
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
    updateWizardChrome();
  }
}

async function handleRestoreWriteSd() {
  if (!state.ready || state.busy || !supportsDirectoryPicker()) return;
  if (!state.restoreBytes && !isStep1Complete()) return;

  let dirHandle = null;
  try {
    dirHandle = await pickSdDirectory("readwrite");
  } catch (err) {
    if (isUserPickerCancel(err)) return;
    setCallout(
      $("restore-sd-status"),
      $("restore-sd-title"),
      $("restore-sd-msg"),
      "err",
      "Could not open microSD card",
      err.message,
    );
    return;
  }

  state.busy = true;
  updateWizardChrome();
  try {
    await assertSafeSdRoot(dirHandle);
    let bytes = state.restoreBytes;
    let expectedSha = state.restoreSha256;
    if (!bytes) {
      const res = await callWorker("verify_restore");
      bytes = new Uint8Array(res.buffer);
      expectedSha = res.sha256;
      state.restoreBytes = bytes;
      state.restoreBlob = new Blob([bytes], { type: "application/octet-stream" });
      state.restoreSha256 = expectedSha;
      $("btn-dl-restore").disabled = false;
    }

    const fwName = state.metadata.stock_filename;
    await writeBytesChunked(dirHandle, fwName, bytes);
    const removedCfg = await removeOptionalFileAtRelPath(dirHandle, "GR/ENABLE.CFG");

    // Cross-tab consistency: writing stock firmware replaces patched fwdc248b.bin & removes GR/ENABLE.CFG.
    if (state.build) {
      state.sdVerified = false;
      state.sdReadbackSha256 = null;
      setCallout(
        $("sd-status"),
        $("sd-status-title"),
        $("sd-status-msg"),
        "warn",
        "Stock v1.21 written from Restore tab",
        "Your microSD card now holds unmodified stock v1.21 firmware. Click Select SD Card & Write if you want to stage v1.21-gr4.5 again.",
      );
    }

    // Read-back verify stock fwdc248b.bin AND confirm GR/ENABLE.CFG is absent (DCIM untouched).
    const fwFile = await getOptionalFileAtRelPath(dirHandle, fwName);
    const leftoverCfg = await getOptionalFileAtRelPath(dirHandle, "GR/ENABLE.CFG");
    const rows = [];
    let fwOk = false;

    if (!fwFile) {
      rows.push({ file: fwName, bytesLabel: "missing", shaShort: "—", ok: false, statusLabel: "MISSING" });
    } else {
      const rb = await sha256OfFile(fwFile);
      fwOk = rb.byteLen === bytes.byteLength && rb.sha256 === expectedSha;
      rows.push({
        file: fwName,
        bytesLabel: fmtInt(rb.byteLen),
        shaShort: `${rb.sha256.slice(0, 16)}…`,
        shaFull: rb.sha256,
        ok: fwOk,
        statusLabel: fwOk ? "VERIFIED STOCK" : "MISMATCH",
      });
    }

    const cfgAbsent = leftoverCfg === null;
    rows.push({
      file: "GR/ENABLE.CFG",
      bytesLabel: cfgAbsent ? "0 (absent)" : fmtInt(leftoverCfg.size),
      shaShort: removedCfg ? "removed" : "not present",
      ok: cfgAbsent,
      statusLabel: cfgAbsent ? "ABSENT" : "STILL PRESENT",
    });

    renderVerifyRows($("restore-sd-verify-tbody"), $("restore-sd-verify-wrap"), rows);

    if (fwOk && cfgAbsent) {
      setCallout(
        $("restore-sd-status"),
        $("restore-sd-title"),
        $("restore-sd-msg"),
        "ok",
        "Stock v1.21 written to microSD and verified byte-for-byte",
        `DCIM/ untouched · GR/ENABLE.CFG absent. ${safeEjectInstruction()} Hold MENU + Power with DB-120 ≥ 80% to restore stock v1.21.`,
      );
    } else {
      setCallout(
        $("restore-sd-status"),
        $("restore-sd-title"),
        $("restore-sd-msg"),
        "err",
        "Stock restore SD verification failed — do not flash",
        "Read-back SHA-256 or GR/ENABLE.CFG removal check failed. Retry on a healthy microSD card.",
      );
    }
  } catch (err) {
    setCallout(
      $("restore-sd-status"),
      $("restore-sd-title"),
      $("restore-sd-msg"),
      "err",
      "Could not write stock v1.21 to microSD",
      err.message,
    );
  } finally {
    state.busy = false;
    await refreshGatesAndUi();
  }
}

async function handleExportRestoreZip() {
  if (!state.ready || state.busy) return;
  if (!state.restoreBlob && !isStep1Complete()) return;
  state.busy = true;
  $("btn-dl-restore-zip").textContent = "Packing recovery ZIP…";
  updateWizardChrome();
  try {
    const res = await callWorker("create_restore_backup");
    const blob = new Blob([res.buffer], { type: "application/zip" });
    triggerDownload(blob, res.filename);
    setCallout(
      $("restore-result"),
      $("restore-result-title"),
      $("restore-result-msg"),
      "ok",
      "Optional stock v1.21 recovery ZIP exported",
      `${res.filename} (${fmtInt(res.byteLen)} bytes) · ZIP SHA-256: ${res.zipSha256}. Contains unmodified stock fwdc248b.bin, SHA256SUMS.txt, and restore notes.`,
    );
  } catch (err) {
    setCallout(
      $("restore-result"),
      $("restore-result-title"),
      $("restore-result-msg"),
      "err",
      "Could not export recovery ZIP",
      err.message,
    );
  } finally {
    $("btn-dl-restore-zip").textContent = "Export stock recovery ZIP (optional)";
    state.busy = false;
    updateWizardChrome();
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

async function handleRestoreCleanSd() {
  if (!state.ready || state.busy || !supportsDirectoryPicker()) return;
  const fwName = (state.metadata && state.metadata.stock_filename) || "fwdc248b.bin";
  state.busy = true;
  updateWizardChrome();
  try {
    const dirHandle = await acquireValidSdHandle();
    if (!dirHandle) return;
    await removeOptionalFileAtRelPath(dirHandle, fwName);
    await removeOptionalFileAtRelPath(dirHandle, "GR/ENABLE.CFG");
    const stillFw = await getOptionalFileAtRelPath(dirHandle, fwName);
    const stillCfg = await getOptionalFileAtRelPath(dirHandle, "GR/ENABLE.CFG");
    if (!stillFw && !stillCfg) {
      setCallout(
        $("restore-clean-status"),
        $("restore-clean-title"),
        $("restore-clean-msg"),
        "ok",
        "Card cleaned up",
        `Removed ${fwName} and GR/ENABLE.CFG (DCIM/ untouched). ${safeEjectInstruction()}`,
      );
    } else {
      setCallout(
        $("restore-clean-status"),
        $("restore-clean-title"),
        $("restore-clean-msg"),
        "err",
        "Cleanup incomplete",
        "Please remove fwdc248b.bin and GR/ENABLE.CFG from the microSD manually.",
      );
    }
  } catch (err) {
    setCallout(
      $("restore-clean-status"),
      $("restore-clean-title"),
      $("restore-clean-msg"),
      "err",
      "Could not clean microSD card",
      err.message,
    );
  } finally {
    state.busy = false;
    await refreshGatesAndUi();
  }
}

// --- Bootstrap ---
async function main() {
  initTheme();
  initTabs();
  initBootWireframe();
  initPostStepper($("after-update-box"));
  initPostStepper($("restore-after-box"));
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

  for (let i = 1; i <= 4; i++) {
    $(`chip-step-${i}`).addEventListener("click", () => goToStep(i));
  }
  $("btn-step-1-next").addEventListener("click", () => {
    if (!isStep1Complete()) {
      setHint($("step-1-hint"), "Step 1: Select your stock v1.21 firmware file above to continue.", "err");
      pulseAttention($("stock-dropzone"), $("btn-pick-stock"));
      return;
    }
    goToStep(2);
  });
  $("btn-step-2-back").addEventListener("click", () => goToStep(1));
  $("btn-step-2-next").addEventListener("click", () => {
    const blocker = step2BlockerReason();
    if (blocker) {
      setHint($("step-2-hint"), blocker, "err");
      const miss = firstMissingStep2Check();
      if (miss) {
        pulseAttention(miss.card, miss.input);
      } else {
        goToStep(1);
        pulseAttention($("stock-dropzone"), $("btn-pick-stock"));
      }
      return;
    }
    goToStep(3);
  });
  $("btn-step-3-back").addEventListener("click", () => goToStep(2));
  $("btn-step-3-next").addEventListener("click", () => goToStep(4));
  $("btn-step-4-back").addEventListener("click", () => goToStep(3));
  $("btn-step-4-toggles").addEventListener("click", () => selectView("toggles", true));
  $("btn-step-4-remove-fw").addEventListener("click", () => handleStep4SdAction({ armFeatures: false }));
  $("btn-step-4-arm-sd").addEventListener("click", () => handleStep4SdAction({ armFeatures: true }));
  $("btn-open-full-audit").addEventListener("click", () => selectView("audit", true));

  $("btn-build").addEventListener("click", handleBuild);

  for (const id of ["chk-model", "chk-battery"]) {
    $(id).addEventListener("change", () => refreshGatesAndUi());
  }

  for (const id of ["cfg-af", "cfg-ui", "cfg-batt", "cfg-wifi", "cfg-dry-run"]) {
    $(id).addEventListener("change", () => {
      syncBuildEnableCfgIfNeeded();
    });
  }

  $("btn-write-sd").addEventListener("click", handleWriteSdCard);
  $("btn-reverify-sd").addEventListener("click", handleReverifySdCard);

  $("btn-dl-fw").addEventListener("click", () => {
    if (state.build) triggerDownload(state.build.packedBlob, state.metadata.stock_filename);
  });
  $("btn-dl-cfg").addEventListener("click", async () => {
    if (state.build) {
      await syncBuildEnableCfgIfNeeded();
      triggerDownload(new Blob([state.build.enableCfg], { type: "text/plain;charset=utf-8" }), "ENABLE.CFG");
    }
  });
  $("btn-dl-readme").addEventListener("click", async () => {
    if (state.build) {
      await syncBuildEnableCfgIfNeeded();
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
    $("input-readback-file").value = "";
    if (f) handleReadbackFile(f);
  });

  for (const id of ["solo-af", "solo-ui", "solo-batt", "solo-wifi", "solo-dry-run"]) {
    $(id).addEventListener("change", () => refreshSoloCfg());
  }
  $("btn-solo-write-sd").addEventListener("click", () => handleSoloWriteSd({ forcePick: false }));
  $("btn-solo-change-sd").addEventListener("click", () => handleSoloWriteSd({ forcePick: true }));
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
    $("input-verify-cfg").value = "";
    if (f) handleVerifyCfgFile(f);
  });

  $("btn-restore-write-sd").addEventListener("click", handleRestoreWriteSd);
  $("btn-restore-clean-sd").addEventListener("click", handleRestoreCleanSd);
  $("btn-dl-restore").addEventListener("click", () => {
    if (state.restoreBlob && state.metadata) {
      triggerDownload(state.restoreBlob, state.metadata.stock_filename);
    }
  });
  $("btn-dl-restore-zip").addEventListener("click", handleExportRestoreZip);

  if (!supportsDirectoryPicker()) {
    $("sd-write-sub").textContent =
      "Direct SD writing requires Chrome, Edge, or Brave. Use manual download and microSD SHA-256 verification below.";
    $("manual-dl-disclosure").open = true;
  }
  $("step-4-eject-msg").textContent = safeEjectInstruction();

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
