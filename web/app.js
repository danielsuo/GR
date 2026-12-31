// Main UI controller for the GR 3-step client-side WebAssembly PWA.
// Shared lineage with web/fujifilm-x-half/: zero external dependencies, zero uploads,
// strict CSP (no inline styles or scripts), and all safety/verification logic
// delegated to `gr-wasm` (`gr-fw`) inside `worker.js`.

import { SITE_CONFIG } from "./config.js";
import {
  applyCleanupPlan,
  getOptionalFileAtRelPath,
  listRootEntries,
  pickSdDirectory,
  pickZipSaveHandle,
  removeEmptyRootFileIfPresent,
  safeEjectInstruction,
  supportsDirectoryPicker,
  supportsSaveFilePicker,
  triggerBlobDownload,
  writeBytesChunked,
  writeBytesToHandle,
} from "./sd.js";

const $ = (id) => document.getElementById(id);
const TEXT_ENCODER = new TextEncoder();

const MODEL_SLUG_TO_ID = Object.freeze({
  gr3: "kb588",
  gr3x: "kb609",
  gr4: "kb636",
});

const SHORT_TARGET_LABELS = Object.freeze({
  "panasonic-gm1": "DMC-GM1",
  "panasonic-gm5": "DMC-GM5",
  "panasonic-h-fs12032": "H-FS12032",
  "fujifilm-x100vi": "X100VI",
  "fujifilm-x-t30-iii": "X-T30 III",
  "fujifilm-xf23f2": "XF 23mm f/2",
  "fujifilm-xc15-45": "XC 15–45mm",
  "fujifilm-x-half": "X half (x.5)",
});

const TARGET_KIND_LABELS = Object.freeze({
  fixed_lens_body: "Fixed-lens body",
  interchangeable_body: "Body",
  interchangeable_lens: "Lens",
});

const SUPPORT_TIER_LABELS = Object.freeze({
  container_verify_and_ram_trial: "Verify & SD trial",
  container_inspect_read_only: "Inspect read-only",
  tether_and_sim_only: "Tether & sim only",
  isolated_gated_patcher: "Isolated x.5 (G1–G8)",
});

const VENDOR_COPY = Object.freeze({
  panasonic: Object.freeze({
    label: "Panasonic Lumix",
    dropTitle: "Drop a Lumix .bin, .lin, or .zip firmware file here",
    dropHint:
      "Read-only: checks UPD\\0 body headers, IEEE CRC-32, enc/hash modes, section directory & ECDSA status (zero keys), or PL lens 32-B header/trailer & sum32 == 0.",
    gateTier: "container_inspect_read_only · No flash",
    gateCopy:
      "Panasonic Lumix bodies and MFT lenses are strictly read-only (ContainerInspectReadOnly). Stock backup, Stage A SD trial staging, patch dry-runs, and flash writes are blocked. Never copy *.bin or *.lin files to an SD card root during inspection or tethered testing.",
  }),
  fujifilm: Object.freeze({
    label: "Fujifilm X",
    dropTitle: "Drop FPUPDATE.DAT, XF*/XC*/GF*.DAT, or .zip here",
    dropHint:
      "Read-only: computes exact size, alignment, SHA-256, printable ASCII preview, 4,096-byte Shannon entropy layout, and zero-flash safety policy (no proprietary offsets assumed).",
    gateTier: "tether_and_sim_only · No flash",
    gateCopy:
      "Fujifilm X bodies and lenses are strictly tether, simulation, and read-only inspection (TetherAndSimOnly). Stock backup, Stage A SD trial staging, patch dry-runs, and flash writes are blocked. Never copy FPUPDATE.DAT or XF*/XC*/GF*.DAT to an SD card root during testing.",
  }),
});

function detectEnvironment() {
  const ua = navigator.userAgent || "";
  let osFamily = "other";
  if (/CrOS/i.test(ua)) osFamily = "chromeos";
  else if (/Android/i.test(ua)) osFamily = "android";
  else if (/iPhone|iPad|iPod/i.test(ua)) osFamily = "ios";
  else if (/Windows/i.test(ua)) osFamily = "windows";
  else if (/Macintosh|Mac OS X/i.test(ua)) osFamily = "macos";
  else if (/Linux/i.test(ua)) osFamily = "linux";

  let browserFamily = "other";
  if (/Edg\//i.test(ua)) browserFamily = "edge";
  else if (/Firefox\//i.test(ua)) browserFamily = "firefox";
  else if (/Chrome\//i.test(ua) || /CriOS\//i.test(ua)) browserFamily = "chrome";
  else if (/Safari\//i.test(ua)) browserFamily = "safari";

  return { osFamily, browserFamily };
}

const ENV = detectEnvironment();

const state = {
  constants: null,
  registry: [],
  targets: [],
  selectedVendor: "ricoh",
  pinnedTargetSlug: null,
  detectedTargetSlug: null,
  readonlyReport: null,
  selectedSlug: "gr3",
  currentStep: "prepare",
  selectedMode: "none",
  firmwareStatus: "not_loaded",
  firmwareReport: null,
  lastDroppedFile: null,
  pendingSwitchSlug: null,
  lastSupportReport: "",
  backupReceipt: null,
  restoreMeta: null,
  restoreSourceKind: "none", // "none" | "active" | "restore"
  // Always cleared via resetStagedReadback() across every SD/model/firmware transition.
  stagedInstallReadback: null,
  stagedRestoreReadback: null,
  lastDownloadedPack: null,
  pendingDirtyDirHandle: null,
  lastErrorCode: "NONE",
  busyCount: 0,
  waitingWorker: null,
  deferredInstallPrompt: null,
};

// ---------------------------------------------------------------------------
// Worker RPC bridge
// ---------------------------------------------------------------------------

const worker = new Worker("./worker.js", { type: "module" });
let nextRpcId = 1;
const pendingRpc = new Map();

worker.addEventListener("message", (event) => {
  const msg = event.data || {};
  const entry = pendingRpc.get(msg.id);
  if (!entry) return;
  if (msg.type === "progress") {
    if (entry.onProgress) entry.onProgress(msg.fraction, msg.label);
    return;
  }
  pendingRpc.delete(msg.id);
  if (msg.type === "ok") {
    entry.resolve(msg.result);
  } else {
    const err = new Error(msg.message || "Worker error");
    err.code = msg.code || "E_IO";
    entry.reject(err);
  }
});

worker.addEventListener("error", (event) => {
  const err = new Error(event.message || "WebAssembly worker failed");
  err.code = "E_IO";
  for (const [, entry] of pendingRpc) entry.reject(err);
  pendingRpc.clear();
});

function workerCall(op, payload = {}, onProgress = null) {
  return new Promise((resolve, reject) => {
    const id = nextRpcId++;
    pendingRpc.set(id, { resolve, reject, onProgress });
    worker.postMessage({ id, op, payload });
  });
}

function isAbortError(err) {
  return Boolean(err && (err.name === "AbortError" || err.code === 20));
}

function normalizeErrorMessage(code, message) {
  const text = String(message || code);
  if (
    code === "E_FW_HEADER_INVALID" &&
    /^invalid Ricoh firmware container header\/footer:\s*(?:Panasonic |input carries Panasonic )/.test(
      text,
    )
  ) {
    return text.replace(
      "invalid Ricoh firmware container header/footer:",
      "Invalid firmware container header/footer:",
    );
  }
  return text;
}

function extractError(err) {
  if (err && typeof err.code === "string" && err.code.startsWith("E_")) {
    return { code: err.code, message: normalizeErrorMessage(err.code, err.message || err.code) };
  }
  const raw = String((err && err.message) || err || "Unexpected error");
  const m = /^\[(E_[A-Z0-9_]+)\]\s*(.*)$/s.exec(raw);
  if (m) return { code: m[1], message: normalizeErrorMessage(m[1], m[2]) };
  return { code: "E_IO", message: raw };
}

function utcNowIso() {
  return new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
}

function formatBytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MiB`;
}

function isFlashEnabled() {
  return Boolean(
    SITE_CONFIG.flashInstallEnabled === true &&
      state.constants &&
      state.constants.flash_install_enabled === true,
  );
}

function currentRelease() {
  return state.registry.find((r) => r.slug === state.selectedSlug) || null;
}

function setBusy(delta) {
  state.busyCount = Math.max(0, state.busyCount + delta);
  if (state.busyCount === 0 && state.waitingWorker) {
    $("btn-sw-update").hidden = false;
  }
  syncControls();
}

function setProgress(prefix, fraction, label) {
  const wrap = $(`${prefix}-progress`);
  if (fraction === null) {
    wrap.hidden = true;
    return;
  }
  wrap.hidden = false;
  const clamped = Math.max(0, Math.min(1, Number(fraction) || 0));
  $(`${prefix}-progress-bar`).value = Math.round(clamped * 1000);
  $(`${prefix}-progress-pct`).textContent = `${Math.round(clamped * 100)}%`;
  if (label) $(`${prefix}-progress-label`).textContent = label;
}

function setSimpleCallout(prefix, kind, title, body) {
  const el = $(`${prefix}-status`);
  if (!kind) {
    el.hidden = true;
    return;
  }
  el.hidden = false;
  el.className = `callout${kind === "neutral" ? "" : ` callout-${kind}`}`;
  $(`${prefix}-status-title`).textContent = title;
  $(`${prefix}-status-body`).textContent = body;
}

function setStateLabel(id, text, tone = "") {
  const el = $(id);
  el.textContent = text;
  el.className = `section-state${tone ? ` is-${tone}` : ""}`;
}

function setGateChip(id, met, locked = false) {
  const el = $(id);
  el.classList.toggle("is-met", Boolean(met) && !locked);
  el.classList.toggle("is-locked", Boolean(locked));
  const mark = el.querySelector(".gate-mark");
  if (mark) mark.textContent = locked ? "⊘" : met ? "✓" : "○";
}

function getBatteryPercent() {
  const raw = Number($("input-battery").value);
  if (!Number.isFinite(raw)) return 0;
  return Math.max(0, Math.min(100, Math.trunc(raw)));
}

function readStageAConfig() {
  return {
    focus_limiter: $("cfg-focus-limiter").value,
    af_profile: $("cfg-af-profile").value,
    smart_snap_fallback: $("cfg-smart-snap").checked,
    telemetry_af_trace: $("cfg-tel-af").checked,
    telemetry_wifi_probe: $("cfg-tel-wifi").checked,
    telemetry_power_log: $("cfg-tel-power").checked,
    opt_in_sd_pack: true,
  };
}

/**
 * Unconditionally resets staged SD readback state across trial, restore,
 * cleanup, config-change, model-switch, and firmware-change transitions.
 */
function resetStagedReadback({ keepStageStatus = false } = {}) {
  state.stagedInstallReadback = null;
  state.stagedRestoreReadback = null;
  state.lastDownloadedPack = null;
  $("gate-sd").dataset.stagedReadback = "false";
  document.documentElement.dataset.stagedReadback = "false";
  $("btn-verify-manifest-file").hidden = true;
  if (!keepStageStatus) {
    setStateLabel("stage-state-label", "Not staged");
  }
  syncReadyPanel();
  syncControls();
}

function syncReadyPanel() {
  const rel = currentRelease();
  const cardKind = rel ? rel.card_kind : "SD";
  $("ready-eject-text").textContent = safeEjectInstruction(ENV.osFamily, cardKind);

  const pill = $("sd-pill");
  if (state.stagedInstallReadback) {
    const rb = state.stagedInstallReadback;
    setStateLabel("ready-state-label", "Stage A verified", "ok");
    $("ready-summary").textContent =
      `Stage A trial pack verified for Ricoh ${rb.displayName} v${rb.version} ` +
      `(${rb.fileCount} file(s) read back & SHA-256 matched; manifest ${rb.manifestSha256.slice(0, 12)}…). ` +
      `Zero bytes are written to camera flash.`;
    pill.hidden = false;
    pill.classList.add("is-ok");
    $("sd-pill-text").textContent = "Stage A verified";
  } else if (state.stagedRestoreReadback) {
    const rr = state.stagedRestoreReadback;
    setStateLabel("ready-state-label", "Stock restore staged", "warn");
    $("ready-summary").textContent =
      `Unmodified official ${rr.packedFilename} (Ricoh ${rr.displayName} v${rr.version}, ` +
      `SHA-256 ${rr.sha256.slice(0, 12)}…) is staged and readback-verified at your ${rr.cardKind} card root. ` +
      `Hold MENU + POWER with a fully charged ${rr.batteryModel} battery to reinstall, then clean the card.`;
    pill.hidden = false;
    pill.classList.remove("is-ok");
    $("sd-pill-text").textContent = "Restore staged";
  } else {
    setStateLabel("ready-state-label", "Awaiting staging");
    $("ready-summary").textContent =
      "Complete Step 1 and Step 2 to stage a non-destructive Stage A trial pack, or use " +
      "Restore factory firmware below to place unmodified official stock firmware on your card.";
    pill.hidden = true;
    pill.classList.remove("is-ok");
  }
}

function effectiveRestoreSource() {
  if (state.restoreSourceKind === "restore" && state.restoreMeta) {
    return { kind: "restore", meta: state.restoreMeta };
  }
  const r = state.firmwareReport;
  if (r && r.has_packed_container) {
    return {
      kind: "active",
      meta: {
        model: r.model,
        slug: r.slug,
        display_name: r.display_name,
        version: r.version,
        packed_filename: r.packed_filename,
        packed_len: r.packed_len,
        packed_sha256: r.packed_sha256,
        battery_model: r.battery_model,
        card_kind: r.card_kind,
      },
    };
  }
  return null;
}

function syncControls() {
  const busy = state.busyCount > 0;
  const hasDir = supportsDirectoryPicker();
  const hasSave = supportsSaveFilePicker();
  const hasFw = Boolean(state.firmwareReport);
  const hasPacked = Boolean(state.firmwareReport && state.firmwareReport.has_packed_container);
  const hasBackup = Boolean(state.backupReceipt);
  const hasReadback = Boolean(state.stagedInstallReadback);
  const flashOn = isFlashEnabled();

  $("browser-banner").hidden = hasDir;
  $("clean-manual-hint").hidden = hasDir;

  // Step 1
  $("btn-choose-fw").disabled = busy;
  $("btn-save-backup").disabled = busy || !hasPacked;
  $("btn-save-backup").hidden = !hasSave;
  $("btn-download-backup").disabled = busy || !hasPacked;
  $("btn-download-backup").classList.toggle("btn-primary", !hasSave);
  $("btn-verify-backup").disabled = busy;

  // Step 2
  const includeBak = $("cfg-include-backup");
  includeBak.disabled = busy || !hasPacked;
  if (!hasPacked && includeBak.checked) includeBak.checked = false;

  $("btn-stage-sd").hidden = !hasDir;
  $("btn-stage-sd").disabled = busy || !hasFw || !SITE_CONFIG.stageATrialEnabled;
  $("btn-download-pack").disabled = busy || !hasFw || !SITE_CONFIG.stageATrialEnabled;
  $("btn-download-pack").classList.toggle("btn-primary", !hasDir);
  $("btn-verify-sd").hidden = !hasDir;
  $("btn-verify-sd").disabled = busy;

  // Flash gate: always disabled unless BOTH JS and Rust flags are true (never today).
  const minBatt = state.constants ? state.constants.min_install_battery_percent : 80;
  const safetyOk = getBatteryPercent() >= minBatt && $("chk-risk-ack").checked;
  $("btn-build-flash").disabled =
    !flashOn || busy || !hasFw || !hasBackup || !hasReadback || !safetyOk;
  $("btn-check-flash-gates").disabled = busy;

  // Gate strip
  setGateChip("gate-fw", hasFw);
  setGateChip("gate-fence", hasFw && state.firmwareReport.fence.all_present_verified);
  setGateChip("gate-backup", hasBackup);
  setGateChip("gate-sd", hasReadback);
  $("gate-sd").dataset.stagedReadback = hasReadback ? "true" : "false";
  document.documentElement.dataset.stagedReadback = hasReadback ? "true" : "false";
  setGateChip("gate-safety", safetyOk);
  setGateChip("gate-flash", flashOn, !flashOn);

  // Step rail completion marks
  $("tab-prepare").classList.toggle("is-done", hasFw);
  $("tab-stage").classList.toggle("is-done", hasReadback);

  // Step 3
  $("btn-ready-verify-sd").hidden = !hasDir;
  $("btn-ready-verify-sd").disabled = busy;
  $("btn-ready-clean-sd").hidden = !hasDir;
  $("btn-ready-clean-sd").disabled = busy;

  // Dry-run drawer
  $("btn-run-dry-run").disabled = busy || !hasFw || !SITE_CONFIG.patchDryRunEnabled;
  $("btn-load-identity").disabled = busy || !hasFw;
  $("btn-load-boot-probe").disabled = busy || !hasFw;
  $("btn-fence-selftest").disabled = busy;

  // Restore drawer
  const rs = effectiveRestoreSource();
  if (rs) {
    $("restore-source-label").textContent =
      `Ready: Ricoh ${rs.meta.display_name} v${rs.meta.version} · ${rs.meta.packed_filename} ` +
      `(${formatBytes(rs.meta.packed_len)}, ${rs.meta.packed_sha256.slice(0, 12)}…)`;
  } else {
    $("restore-source-label").textContent = "No stock firmware loaded yet.";
  }
  $("btn-restore-stage").hidden = !hasDir;
  $("btn-restore-stage").disabled = busy || !rs;
  $("btn-restore-download").disabled = busy || !rs;
  $("btn-restore-download").classList.toggle("btn-primary", !hasDir);
  $("btn-restore-verify-file").disabled = busy || !rs;
  $("btn-pick-restore-source").disabled = busy;

  // Clean drawer
  $("btn-clean-sd").hidden = !hasDir;
  $("btn-clean-sd").disabled = busy;
}

function renderTargetsCatalogTable() {
  const tbody = $("targets-catalog-tbody");
  tbody.textContent = "";
  $("drawer-targets-hint").textContent =
    `${state.targets.length} registered targets · zero-flash policies`;

  for (const t of state.targets) {
    const tr = document.createElement("tr");

    const tdName = document.createElement("td");
    tdName.className = "mono";
    tdName.textContent = t.slug;
    tdName.title = t.display_name;

    const tdKind = document.createElement("td");
    const kindLabel = TARGET_KIND_LABELS[t.kind] || t.kind;
    tdKind.textContent = `${t.mount} · ${kindLabel}`;

    const tdTier = document.createElement("td");
    const tierTag = document.createElement("span");
    tierTag.className =
      t.support_tier === "container_verify_and_ram_trial" ||
      t.support_tier === "isolated_gated_patcher"
        ? "tag tag-ok"
        : "tag tag-warn";
    tierTag.textContent = SUPPORT_TIER_LABELS[t.support_tier] || t.support_tier;
    tierTag.title = t.support_tier;
    tdTier.appendChild(tierTag);

    const tdExt = document.createElement("td");
    tdExt.className = "mono";
    tdExt.textContent = (t.firmware_extensions || []).join(", ");

    const tdFlash = document.createElement("td");
    tdFlash.className = "mono";
    if (t.support_tier === "isolated_gated_patcher") {
      const a = document.createElement("a");
      a.href = "./fujifilm-x-half/";
      a.textContent = "x.5 only";
      a.title = "Blocked in shared gr app; isolated G1–G8-gated workflow in ./fujifilm-x-half/";
      tdFlash.appendChild(a);
    } else {
      tdFlash.textContent =
        t.safety_policy && t.safety_policy.flash_write_allowed ? "Blocked" : "Never";
    }

    tr.append(tdName, tdKind, tdTier, tdExt, tdFlash);
    tbody.appendChild(tr);
  }
}

function renderCatalogTargetGrid(vendor) {
  const grid = $("catalog-target-grid");
  grid.textContent = "";
  const items = state.targets.filter((t) => t.vendor === vendor);
  grid.classList.toggle("is-two-col", items.length === 4);

  for (const t of items) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.id = `target-${t.slug}`;
    btn.className = "model-card";
    btn.dataset.targetSlug = t.slug;
    btn.title = `${t.display_name} — ${t.hardware_summary}`;
    const isPinned = state.pinnedTargetSlug === t.slug;
    const isDetected = !isPinned && state.detectedTargetSlug === t.slug;
    btn.setAttribute("aria-pressed", isPinned ? "true" : "false");
    if (isDetected) btn.classList.add("is-detected");

    const top = document.createElement("span");
    top.className = "model-card-top";
    const name = document.createElement("span");
    name.className = "model-card-name";
    name.textContent = SHORT_TARGET_LABELS[t.slug] || t.display_name;
    const badge = document.createElement("span");
    badge.className = "model-card-ver";
    badge.textContent = isPinned ? "Pinned" : isDetected ? "Detected" : "RO";
    top.append(name, badge);

    const meta1 = document.createElement("span");
    meta1.className = "model-card-meta";
    meta1.textContent = `${t.mount} · ${TARGET_KIND_LABELS[t.kind] || t.kind}`;

    const meta2 = document.createElement("span");
    meta2.className = "model-card-meta";
    meta2.textContent = `${(t.firmware_extensions || []).join(" / ")} · no flash`;

    btn.append(top, meta1, meta2);
    btn.addEventListener("click", () => {
      if (state.busyCount === 0) togglePinnedTarget(t.slug);
    });
    grid.appendChild(btn);
  }
}

function applyVendorCopy() {
  const vendor = state.selectedVendor;
  const isRicoh = vendor === "ricoh";

  document.querySelectorAll(".vendor-tab").forEach((btn) => {
    btn.setAttribute("aria-pressed", btn.dataset.vendor === vendor ? "true" : "false");
  });

  $("ricoh-model-grid").hidden = !isRicoh;
  $("model-hdf-note").hidden = !isRicoh;
  $("model-release-note").hidden = !isRicoh;
  $("link-ricoh-download").hidden = !isRicoh;
  $("backup-section").hidden = !isRicoh;
  $("prepare-next-row").hidden = !isRicoh;

  $("catalog-target-grid").hidden = isRicoh;
  $("catalog-target-note").hidden = isRicoh;
  $("readonly-gate-section").hidden = isRicoh;

  if (isRicoh) {
    applyModelCopy();
    return;
  }

  const copy = VENDOR_COPY[vendor] || VENDOR_COPY.panasonic;
  renderCatalogTargetGrid(vendor);

  const pinned = state.pinnedTargetSlug
    ? state.targets.find((t) => t.slug === state.pinnedTargetSlug)
    : null;
  const noteText = $("catalog-target-note-text");
  noteText.textContent = "";
  const strong = document.createElement("strong");
  if (pinned) {
    strong.textContent = `Pinned target (${pinned.slug}): `;
    noteText.append(
      strong,
      document.createTextNode(
        `${pinned.display_name}. Mismatched models, lenses, or extensions fail closed.`,
      ),
    );
    $("btn-clear-target-pin").hidden = false;
  } else {
    strong.textContent = "Auto-detect active: ";
    noteText.append(
      strong,
      document.createTextNode(
        `drop any ${copy.label} (or Ricoh GR) package, or click a card above to enforce a specific target.`,
      ),
    );
    $("btn-clear-target-pin").hidden = true;
  }

  $("fw-dropzone-title").textContent = copy.dropTitle;
  $("fw-dropzone-hint").textContent = copy.dropHint;
  if (pinned && pinned.slug === "fujifilm-x-half") {
    $("readonly-gate-tier").textContent = "isolated_gated_patcher · Read-only here";
    const gateEl = $("readonly-gate-copy");
    gateEl.textContent =
      "This shared inspector is strictly read-only for Fujifilm X half (X-HF1). For mandatory-backup G1–G8-gated v2.0.0-x.5.2 DNG 1.4 setup, restore, and offline RAW → DNG conversion, ";
    const x5Link = document.createElement("a");
    x5Link.href = "./fujifilm-x-half/";
    x5Link.textContent = "open the dedicated x.5 web app →";
    gateEl.appendChild(x5Link);
  } else {
    $("readonly-gate-tier").textContent = copy.gateTier;
    $("readonly-gate-copy").textContent = copy.gateCopy;
  }
}

function clearInspectionUi({ keepLastFile = false } = {}) {
  state.firmwareReport = null;
  state.readonlyReport = null;
  state.detectedTargetSlug = null;
  state.firmwareStatus = "not_loaded";
  state.backupReceipt = null;
  state.pendingSwitchSlug = null;
  state.pendingDirtyDirHandle = null;
  if (!keepLastFile) state.lastDroppedFile = null;
  state.lastSupportReport = "";
  state.lastErrorCode = "NONE";

  $("fw-verified").hidden = true;
  $("fw-readonly").hidden = true;
  $("fw-alert").hidden = true;
  setStateLabel("fw-state-label", "Not loaded");
  setStateLabel("backup-state-label", "Required for flash builds");
  setSimpleCallout("backup", null);
  $("stage-status").hidden = true;
  $("flash-gate-status").hidden = true;
  $("dryrun-status").hidden = true;
  $("input-patch-manifest").value = "";
  setSimpleCallout("ready", null);
  resetStagedReadback();
}

async function selectVendor(vendor) {
  if (!["ricoh", "panasonic", "fujifilm"].includes(vendor)) return;
  if (state.selectedVendor === vendor && !state.pinnedTargetSlug) return;
  state.selectedVendor = vendor;
  state.pinnedTargetSlug = null;
  clearInspectionUi();
  applyVendorCopy();
  await workerCall("clear_firmware");
  syncControls();
}

async function togglePinnedTarget(slug) {
  state.pinnedTargetSlug = state.pinnedTargetSlug === slug ? null : slug;
  state.detectedTargetSlug = null;
  applyVendorCopy();
}

function applyModelCopy() {
  const rel = currentRelease();
  document.querySelectorAll("#ricoh-model-grid .model-card").forEach((btn) => {
    btn.setAttribute("aria-pressed", btn.dataset.model === state.selectedSlug ? "true" : "false");
  });
  if (!rel) return;

  const hdfEl = $("model-hdf-note");
  hdfEl.textContent = "";
  const strong = document.createElement("strong");
  strong.textContent = "HDF & editions: ";
  hdfEl.append(strong, document.createTextNode(rel.hdf_note));

  $("model-release-note").textContent = rel.release_note;
  if (state.selectedVendor === "ricoh") {
    $("fw-dropzone-title").textContent =
      `Drop ${rel.zip_filename} or ${rel.packed_filename} here (or any Lumix / Fujifilm file)`;
    $("fw-dropzone-hint").textContent =
      "Ricoh GR: exact model, version, SHA-256, Type-2 LZSS, sum32 & 8-partition fence. Panasonic .bin/.lin and Fujifilm .DAT auto-detect as read-only.";
  }
  const link = $("link-ricoh-download");
  link.href = rel.support_url;
  link.textContent = `Official Ricoh ${rel.display_name} page ↗`;
  $("backup-fw-name").textContent = rel.packed_filename;

  document.querySelectorAll("[data-card-kind]").forEach((el) => {
    el.textContent = rel.card_kind;
  });
  document.querySelectorAll("[data-battery-model]").forEach((el) => {
    el.textContent = rel.battery_model;
  });
  $("btn-stage-sd").textContent = `Stage to ${rel.card_kind} card…`;
  $("btn-download-pack").textContent = `Download ${rel.card_kind} pack (.zip)`;
  $("btn-verify-sd").textContent = `Verify staged ${rel.card_kind} card…`;
  syncReadyPanel();
}

async function selectModel(slug, { keepLastFile = false } = {}) {
  if (!MODEL_SLUG_TO_ID[slug]) return;
  if (state.selectedVendor === "ricoh" && state.selectedSlug === slug) return;
  state.selectedVendor = "ricoh";
  state.pinnedTargetSlug = null;
  state.selectedSlug = slug;
  clearInspectionUi({ keepLastFile });
  applyVendorCopy();
  await workerCall("clear_firmware");
  syncControls();
}

// ---------------------------------------------------------------------------
// Navigation & drawers
// ---------------------------------------------------------------------------

function goToStep(step, { updateHash = false } = {}) {
  if (!["prepare", "stage", "ready"].includes(step)) return;
  state.currentStep = step;
  for (const s of ["prepare", "stage", "ready"]) {
    const tab = $(`tab-${s}`);
    const panel = $(`panel-${s}`);
    if (s === step) {
      tab.setAttribute("aria-current", "step");
      panel.hidden = false;
    } else {
      tab.removeAttribute("aria-current");
      panel.hidden = true;
    }
  }
  if (updateHash) {
    history.replaceState(null, "", `#${step}`);
  }
}

function openDrawer(name, { scroll = true } = {}) {
  const el = $(`drawer-${name}`);
  if (!el) return;
  el.open = true;
  if (scroll) el.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function applyHashRoute() {
  const h = (location.hash || "").replace(/^#/, "").toLowerCase();
  if (["prepare", "stage", "ready"].includes(h)) {
    goToStep(h);
  } else if (["targets", "dry-run", "restore", "clean", "faq"].includes(h)) {
    openDrawer(h, { scroll: false });
  }
}

// ---------------------------------------------------------------------------
// Step 1: Firmware verification & stock backup
// ---------------------------------------------------------------------------

function renderVerifiedFirmware(report) {
  $("fw-alert").hidden = true;
  $("fw-readonly").hidden = true;
  $("fw-verified").hidden = false;
  setStateLabel("fw-state-label", `Verified v${report.version}`, "ok");

  $("fw-verified-title").textContent =
    `Official Ricoh ${report.display_name} (${report.model_code}) firmware verified`;
  $("fw-verified-badge").textContent = `v${report.version} · ${report.internal_version}`;

  const kindLabel =
    report.input_kind === "official_zip"
      ? "official .zip"
      : report.input_kind === "zip_archive"
        ? ".zip archive"
        : report.input_kind === "packed_bin"
          ? report.packed_filename
          : "unpacked stream";
  const present = report.fence.present_fenced_tags.length;
  const totalFence = report.fence.forbidden_policy_tags.length;
  const absentNote =
    report.fence.absent_fenced_tags.length > 0
      ? ` (${report.fence.absent_fenced_tags.join(", ")} absent on ${report.display_name}; still forbidden)`
      : "";
  $("fw-verified-body").textContent =
    `Checked ${kindLabel}: exact SHA-256, ${report.partitions.length} partitions, ` +
    `sum32 == 0, and ${present}/${totalFence} fenced partitions present & verified${absentNote}.` +
    (report.has_packed_container
      ? ""
      : " Note: drop the official .zip or fwdc*.bin to create a stock restore backup.");
  $("fw-verified-covers").textContent = `Covers: ${report.applicable_models}.`;

  // 8-partition safety fence pills
  const pills = $("fw-fence-pills");
  pills.textContent = "";
  const presentSet = new Set(report.fence.present_fenced_tags);
  for (const tag of report.fence.forbidden_policy_tags) {
    const span = document.createElement("span");
    const isPresent = presentSet.has(tag);
    span.className = `fence-pill${isPresent ? "" : " is-absent"}`;
    span.textContent = isPresent ? `✓ ${tag}` : `– ${tag} (n/a)`;
    span.title = isPresent
      ? `${tag}: verified & unconditionally write-forbidden`
      : `${tag}: not present in this image; still unconditionally write-forbidden`;
    pills.appendChild(span);
  }

  // Digest summary (strictly no firmware memory addresses)
  const lines = [
    `model    : ${report.display_name} (${report.model_code}) v${report.version} (${report.internal_version})`,
    `input    : ${report.input_kind}${report.zip_entry_name ? ` (${report.zip_entry_name})` : ""}`,
  ];
  if (report.zip_sha256) lines.push(`zip sha  : ${report.zip_sha256}`);
  lines.push(
    `packed   : ${report.packed_filename} (${report.packed_len.toLocaleString()} B) ${report.packed_sha256}`,
    `unpacked : ${report.unpacked_len.toLocaleString()} B ${report.unpacked_sha256}`,
    `tail     : ${report.unpacked_trailing_checksum_hex} (sum32 == 0)`,
  );
  if (report.lzss_blocks !== null && report.lzss_blocks !== undefined) {
    lines.push(`lzss     : ${report.lzss_blocks} Type-2 block(s)`);
  }
  if (report.variants && report.variants.length > 0) {
    lines.push(
      `variants : ${report.variants.map((v) => `${v.name} (id ${v.model_id}, min ${v.min_version})`).join("; ")}`,
    );
  }
  $("fw-digest-summary").textContent = lines.join("\n");

  // Partition table (strictly no firmware memory addresses)
  const tbody = $("fw-part-tbody");
  tbody.textContent = "";
  for (const p of report.partitions) {
    const tr = document.createElement("tr");

    const tdTag = document.createElement("td");
    tdTag.className = "mono";
    tdTag.textContent = p.tag;

    const tdPol = document.createElement("td");
    const badge = document.createElement("span");
    if (p.fenced) {
      badge.className = "tag tag-ok";
      badge.textContent = "Fenced (RO)";
    } else if (p.policy === "restricted_code") {
      badge.className = "tag tag-warn";
      badge.textContent = "Code (gated)";
    } else {
      badge.className = "tag";
      badge.textContent = "Userland / asset";
    }
    tdPol.appendChild(badge);

    const tdSize = document.createElement("td");
    tdSize.className = "mono num";
    tdSize.textContent = formatBytes(p.size_bytes);
    tdSize.title = `${p.size_bytes.toLocaleString()} bytes`;

    const tdSum = document.createElement("td");
    tdSum.className = "mono";
    tdSum.textContent = p.sum32_hex;

    const tdSha = document.createElement("td");
    tdSha.className = "mono";
    tdSha.textContent = `${p.sha256.slice(0, 12)}…`;
    tdSha.title = p.sha256;

    tr.append(tdTag, tdPol, tdSize, tdSum, tdSha);
    tbody.appendChild(tr);
  }
}

function appendKv(dl, label, value) {
  const item = document.createElement("div");
  item.className = "inspect-kv-item";
  const dt = document.createElement("dt");
  dt.textContent = label;
  const dd = document.createElement("dd");
  dd.textContent = value;
  item.append(dt, dd);
  dl.appendChild(item);
}

function populateReadonlyTable(headers, rows) {
  const wrap = $("fw-readonly-table-wrap");
  const thead = $("fw-readonly-thead");
  const tbody = $("fw-readonly-tbody");
  thead.textContent = "";
  tbody.textContent = "";
  if (!rows.length) {
    wrap.hidden = true;
    return;
  }
  const hr = document.createElement("tr");
  for (const h of headers) {
    const th = document.createElement("th");
    th.scope = "col";
    if (h.num) th.className = "num";
    th.textContent = h.label;
    hr.appendChild(th);
  }
  thead.appendChild(hr);
  for (const cells of rows) {
    const tr = document.createElement("tr");
    for (const c of cells) {
      const td = document.createElement("td");
      if (c.cls) td.className = c.cls;
      if (c.title) td.title = c.title;
      td.textContent = c.text;
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
  wrap.hidden = false;
}

function formatSignatureStatus(status) {
  switch (status) {
    case "ecdsa_p256_present_unverified":
      return "ECDSA P-256 present (unverified; no keys)";
    case "ecdsa_p256_missing_or_zero":
      return "ECDSA P-256 slot zeroed";
    case "unsigned_plaintext":
      return "Unsigned plaintext (no signature)";
    case "unknown_mode_present_unverified":
      return "Signature slot present (unknown mode)";
    default:
      return "Absent / zeroed";
  }
}

function renderReadonlyInspection(report) {
  $("fw-verified").hidden = true;
  $("fw-alert").hidden = true;
  const box = $("fw-readonly");
  box.hidden = false;

  const detail = report.detail || {};
  const container = detail.container || null;
  const st = report.structure;
  const sf = report.safety;
  const checksumOk =
    report.status === "read_only_container_checksum_verified" ||
    report.status === "verified_pinned_release";

  box.className = `callout callout-readonly${checksumOk ? " is-checksum-ok" : ""}`;
  $("fw-readonly-title").textContent = report.display_name;

  const intBadge = $("fw-readonly-integrity-badge");
  if (detail.vendor_format === "fujifilm_xhalf") {
    if (detail.gate_g1_verified) {
      intBadge.className = "fw-match-badge";
      intBadge.textContent = `Gate G1 verified · ${detail.matching_x5_release || "x.5"}`;
      setStateLabel("fw-state-label", `Read-only · ${detail.matching_x5_release || "verified"}`, "ok");
    } else {
      intBadge.className = "fw-match-badge is-neutral";
      intBadge.textContent = "Unpinned X half BRN";
      setStateLabel("fw-state-label", "Read-only · unpinned");
    }
  } else if (container && container.container_kind === "upd_body") {
    intBadge.className = "fw-match-badge";
    intBadge.textContent = "CRC-32 verified";
    setStateLabel("fw-state-label", `Read-only · v${container.version_display}`, "ok");
  } else if (container && container.container_kind === "pl_lens") {
    intBadge.className = "fw-match-badge";
    intBadge.textContent = "sum32 == 0 verified";
    setStateLabel("fw-state-label", `Read-only · v${container.version_display}`, "ok");
  } else {
    intBadge.className = "fw-match-badge is-neutral";
    intBadge.textContent = "Structural only";
    setStateLabel("fw-state-label", "Read-only inspected");
  }
  $("fw-readonly-noflash-badge").textContent = "Read-only · No flash";

  const dl = $("fw-readonly-specs");
  dl.textContent = "";

  const summaryLines = [
    `target   : ${report.target_slug || "unpinned"} (${report.vendor})`,
    `format   : ${report.format_classification}`,
    `tier     : ${sf.support_tier} (flash_write_allowed=${sf.flash_write_allowed}, trial_staging_allowed=${sf.trial_staging_allowed})`,
    `size     : ${st.size_bytes.toLocaleString()} B (align4=${st.aligned_4}, align16=${st.aligned_16}, align4096=${st.aligned_4096})`,
    `sha256   : ${st.sha256}`,
    `entropy  : ${st.entropy.overall_bits_per_byte.toFixed(4)} b/B (${st.entropy.window_count} × ${st.entropy.window_size_bytes} B windows)`,
  ];
  if (report.archive_entry_name && report.archive_sha256) {
    summaryLines.push(`archive  : ${report.archive_entry_name} (${report.archive_sha256})`);
  }

  if (container && container.container_kind === "upd_body") {
    const mirrorNote =
      container.inner_header_mirror_present && !container.inner_header_mirror_matches
        ? " Note: outer header differs from the inner signed UPD\\0 mirror."
        : "";
    $("fw-readonly-body").textContent = `${container.safety_status}${mirrorNote}`;
    appendKv(
      dl,
      "Model / version",
      `${container.model_id} · v${container.version_display} (${container.version_bcd_primary_hex})`,
    );
    appendKv(
      dl,
      "Outer IEEE CRC-32",
      `${container.outer_crc32_hex} (${container.outer_crc32_verified ? "verified" : "failed"})`,
    );
    appendKv(dl, "Encryption mode", container.enc_mode_label);
    appendKv(dl, "Hash / auth mode", container.hash_mode_label);
    appendKv(dl, "Signature status", formatSignatureStatus(container.signature_status));
    appendKv(
      dl,
      "Sections / size",
      `${container.section_count} section(s) · ${formatBytes(st.size_bytes)}`,
    );
    appendKv(
      dl,
      "Build stamp (BCD)",
      container.build_timestamp_display
        ? `${container.build_timestamp_display} (${container.build_timestamp_bcd_hex})`
        : container.build_timestamp_bcd_hex,
    );
    appendKv(dl, "Safety tier", sf.support_tier);

    summaryLines.push(
      `signed   : ${container.signed_extent_len} B @ +0x${container.signed_extent_offset.toString(16)} sha256=${container.signed_extent_sha256}`,
      `mirror   : present=${container.inner_header_mirror_present}, matches=${container.inner_header_mirror_matches}`,
    );
    $("fw-readonly-details-summary").textContent =
      `Section directory (${container.section_count}), SHA-256 & entropy`;
    populateReadonlyTable(
      [
        { label: "Section" },
        { label: "Size", num: true },
        { label: "Flags" },
        { label: "IV" },
        { label: "Declared SHA-256" },
      ],
      (container.sections || []).map((s) => [
        { text: s.name, cls: "mono" },
        {
          text: formatBytes(s.size_bytes),
          cls: "mono num",
          title: `${s.size_bytes.toLocaleString()} bytes`,
        },
        { text: String(s.flags), cls: "mono" },
        { text: s.iv_present ? "yes" : "no", cls: "mono" },
        {
          text: `${s.declared_plaintext_sha256.slice(0, 12)}…`,
          cls: "mono",
          title: s.declared_plaintext_sha256,
        },
      ]),
    );
  } else if (container && container.container_kind === "pl_lens") {
    $("fw-readonly-body").textContent = container.safety_status;
    appendKv(
      dl,
      "Device ID",
      container.known_lens_name
        ? `${container.device_id_hex} · ${container.known_lens_name}`
        : container.device_id_hex,
    );
    appendKv(dl, "Version", `v${container.version_display} (${container.version_bcd_hex})`);
    appendKv(
      dl,
      "Word-sum check",
      `${container.trailer_checksum_le_hex} (sum_all_u32_le == 0)`,
    );
    appendKv(
      dl,
      "Trailer mirror",
      container.trailer_mirrors_header_28b ? "28/28 B exact match" : "mismatch",
    );
    appendKv(
      dl,
      "Load addr / top",
      `${container.load_address_hex} → ${container.implied_flash_top_hex}`,
    );
    appendKv(
      dl,
      "Payload size",
      `${formatBytes(container.payload_size_bytes)} (${container.payload_size_bytes.toLocaleString()} B)`,
    );
    appendKv(dl, "Signature status", formatSignatureStatus(container.signature_status));
    appendKv(dl, "Safety tier", sf.support_tier);

    summaryLines.push(
      `flags    : ${container.format_flags_hex} (sentinel=${container.payload_end_sentinel_present})`,
      `payload  : sha256=${container.payload_sha256}`,
    );
    $("fw-readonly-details-summary").textContent = "Digests & entropy layout";
    populateReadonlyTable(
      [
        { label: "Offset" },
        { label: "Length", num: true },
        { label: "Regime" },
        { label: "Entropy (b/B)", num: true },
      ],
      (st.sections || []).map((sec) => [
        { text: `0x${sec.offset_bytes.toString(16)}`, cls: "mono" },
        { text: formatBytes(sec.len_bytes), cls: "mono num" },
        { text: sec.regime, cls: "mono" },
        { text: sec.mean_entropy_bits_per_byte.toFixed(4), cls: "mono num" },
      ]),
    );
  } else if (detail.vendor_format === "fujifilm_xhalf") {
    const bodyEl = $("fw-readonly-body");
    bodyEl.textContent = `${report.analysis_provenance} `;
    const x5Link = document.createElement("a");
    x5Link.href = "./fujifilm-x-half/";
    x5Link.textContent = "Open x.5 installer & RAW → DNG →";
    bodyEl.appendChild(x5Link);
    appendKv(dl, "Container / project", `SUNP BURN FILE · ${detail.project_id || "KC36D10"}`);
    appendKv(dl, "Gate G1 status", detail.gate_g1_verified ? "Verified (pinned)" : "Unpinned (blocked)");
    if (detail.matching_x5_release) {
      appendKv(dl, "Matching x.5 release", detail.matching_x5_release);
    }
    if (detail.brn_checksum_hex) {
      appendKv(
        dl,
        "BRN checksum",
        `${detail.brn_checksum_hex} (${detail.brn_sum32_zero ? "sum32 == 0" : "mismatch"})`,
      );
    }
    if (typeof detail.hdr3_entry_count === "number") {
      appendKv(dl, "HDR3 cal entries", `${detail.hdr3_entry_count}`);
    }
    appendKv(dl, "Safety tier", sf.support_tier);
    $("fw-readonly-details-summary").textContent = "Digests & entropy layout";
    populateReadonlyTable(
      [
        { label: "Offset" },
        { label: "Length", num: true },
        { label: "Regime" },
        { label: "Entropy (b/B)", num: true },
      ],
      (st.sections || []).map((sec) => [
        { text: `0x${sec.offset_bytes.toString(16)}`, cls: "mono" },
        { text: formatBytes(sec.len_bytes), cls: "mono num" },
        { text: sec.regime, cls: "mono" },
        { text: sec.mean_entropy_bits_per_byte.toFixed(4), cls: "mono num" },
      ]),
    );
  } else {
    $("fw-readonly-body").textContent =
      `Format-agnostic read-only byte inspection (${detail.package_kind || report.format_classification}). ` +
      "No proprietary header offsets were assumed and no container checksum was claimed verified.";
    appendKv(dl, "Package kind", detail.package_kind || report.format_classification);
    appendKv(dl, "Mount", detail.mount || "—");
    appendKv(
      dl,
      "Size",
      `${formatBytes(st.size_bytes)} (${st.size_bytes.toLocaleString()} B)`,
    );
    appendKv(
      dl,
      "Shannon entropy",
      `${st.entropy.overall_bits_per_byte.toFixed(4)} bits/byte`,
    );
    appendKv(dl, "SHA-256", `${st.sha256.slice(0, 16)}…`);
    appendKv(dl, "Safety tier", sf.support_tier);

    if (st.header_ascii_preview && st.header_ascii_preview.length > 0) {
      summaryLines.push(
        `ascii    : ${st.header_ascii_preview.map((t) => `+0x${t.offset_bytes.toString(16)}:"${t.text}"`).join(", ")}`,
      );
    }
    $("fw-readonly-details-summary").textContent = "Digests & entropy layout";
    populateReadonlyTable(
      [
        { label: "Offset" },
        { label: "Length", num: true },
        { label: "Regime" },
        { label: "Entropy (b/B)", num: true },
      ],
      (st.sections || []).map((sec) => [
        { text: `0x${sec.offset_bytes.toString(16)}`, cls: "mono" },
        { text: formatBytes(sec.len_bytes), cls: "mono num" },
        { text: sec.regime, cls: "mono" },
        { text: sec.mean_entropy_bits_per_byte.toFixed(4), cls: "mono num" },
      ]),
    );
  }

  summaryLines.push(`blocked  : ${(sf.blocked_updater_globs || []).join(", ")}`);
  $("fw-readonly-summary").textContent = summaryLines.join("\n");

  const pills = $("fw-readonly-pills");
  pills.textContent = "";
  const pillItems = [
    ["✓ Flash writes blocked", false],
    ["✓ SD trial blocked", false],
    [
      sf.updater_filename_blocked_from_sd_root
        ? "✓ SD-root updater blocked"
        : "– SD-root check n/a",
      !sf.updater_filename_blocked_from_sd_root,
    ],
    ["✓ All partitions fenced", !sf.fence_all_partitions],
    ["✓ Power-cycle: 100% stock", !sf.power_cycle_restores_stock],
  ];
  for (const [label, muted] of pillItems) {
    const span = document.createElement("span");
    span.className = `fence-pill${muted ? " is-absent" : ""}`;
    span.textContent = label;
    pills.appendChild(span);
  }

  $("fw-readonly-warning").textContent = detail.sd_root_warning || sf.power_cycle_invariant;
}

function renderFirmwareAlert({
  tone = "err",
  title,
  code,
  body,
  report = "",
  switchSlug = null,
  switchLabel = "",
  showRequestSupport = false,
}) {
  $("fw-verified").hidden = true;
  $("fw-readonly").hidden = true;
  const box = $("fw-alert");
  box.hidden = false;
  box.className = `callout callout-${tone}`;
  $("fw-alert-title").textContent = title;
  const codeEl = $("fw-alert-code");
  codeEl.textContent = code;
  codeEl.className = `err-code-badge${tone === "warn" ? " is-warn" : ""}`;
  $("fw-alert-body").textContent = body;

  const repEl = $("fw-alert-report");
  state.lastSupportReport = report || "";
  repEl.hidden = !report;
  repEl.textContent = report;

  state.pendingSwitchSlug = switchSlug;
  const swBtn = $("btn-fw-switch-model");
  swBtn.hidden = !switchSlug;
  if (switchSlug) swBtn.textContent = switchLabel || "Switch model & re-verify";

  $("btn-fw-copy-report").hidden = !report;
  $("btn-fw-request-support").hidden = !showRequestSupport;
  setStateLabel("fw-state-label", code, tone);
}

async function inspectFirmwareFile(file) {
  if (!file) return;
  state.lastDroppedFile = file;
  state.firmwareReport = null;
  state.readonlyReport = null;
  state.detectedTargetSlug = null;
  state.backupReceipt = null;
  state.pendingSwitchSlug = null;
  state.lastSupportReport = "";
  state.pendingDirtyDirHandle = null;
  $("fw-verified").hidden = true;
  $("fw-readonly").hidden = true;
  $("fw-alert").hidden = true;
  $("stage-status").hidden = true;
  $("flash-gate-status").hidden = true;
  $("dryrun-status").hidden = true;
  setStateLabel("backup-state-label", "Required for flash builds");
  setSimpleCallout("backup", null);
  setSimpleCallout("ready", null);
  resetStagedReadback();
  if (state.selectedVendor !== "ricoh") {
    renderCatalogTargetGrid(state.selectedVendor);
  }
  setStateLabel("fw-state-label", "Inspecting…");

  const targetHint = state.selectedVendor === "ricoh" ? null : state.pinnedTargetSlug;
  const expectedRicohModel = state.selectedVendor === "ricoh" ? state.selectedSlug : null;

  setBusy(1);
  try {
    const result = await workerCall(
      "inspect_firmware_any",
      { file, targetHint, expectedRicohModel },
      (frac, label) => setProgress("fw", frac, label),
    );

    if (result.mode === "readonly") {
      const report = result.report;
      state.readonlyReport = report;
      state.firmwareStatus = "not_loaded";
      state.lastErrorCode = "NONE";
      if (report.vendor === "panasonic" || report.vendor === "fujifilm") {
        if (state.selectedVendor !== report.vendor) {
          state.selectedVendor = report.vendor;
          state.pinnedTargetSlug = null;
        }
        state.detectedTargetSlug = report.target_slug || null;
        applyVendorCopy();
      }
      renderReadonlyInspection(report);
      return;
    }

    const { inspection } = result;
    if (state.selectedVendor !== "ricoh") {
      state.selectedVendor = "ricoh";
      state.pinnedTargetSlug = null;
      if (inspection.outcome === "verified" && MODEL_SLUG_TO_ID[inspection.report.slug]) {
        state.selectedSlug = inspection.report.slug;
      } else if (inspection.slug && MODEL_SLUG_TO_ID[inspection.slug]) {
        state.selectedSlug = inspection.slug;
      }
      applyVendorCopy();
    }

    if (inspection.outcome === "verified") {
      state.firmwareReport = inspection.report;
      state.firmwareStatus = "verified";
      state.lastErrorCode = "NONE";
      renderVerifiedFirmware(inspection.report);
    } else if (inspection.outcome === "model_mismatch") {
      state.firmwareStatus = "model_mismatch";
      state.lastErrorCode = inspection.error_code;
      renderFirmwareAlert({
        tone: "warn",
        title: `This looks like Ricoh ${inspection.detected_display_name} firmware`,
        code: inspection.error_code,
        body: inspection.message,
        switchSlug: inspection.detected_slug,
        switchLabel: `Switch to ${inspection.detected_display_name} & re-verify`,
      });
    } else if (inspection.outcome === "unsupported_version") {
      state.firmwareStatus = "unsupported_version";
      state.lastErrorCode = inspection.error_code;
      renderFirmwareAlert({
        tone: "warn",
        title: `Unsupported ${inspection.display_name} firmware v${inspection.detected_version}`,
        code: inspection.error_code,
        body: `${inspection.message} Currently pinned: v${inspection.supported_version}.`,
        report: inspection.support_report,
        showRequestSupport: true,
      });
    } else if (inspection.outcome === "unsupported_variant") {
      state.firmwareStatus = "unsupported_variant";
      state.lastErrorCode = inspection.error_code;
      renderFirmwareAlert({
        tone: "warn",
        title: `Unsupported variant: ${inspection.variant_label}`,
        code: inspection.error_code,
        body: inspection.message,
        report: inspection.support_report,
        showRequestSupport: true,
      });
    } else {
      state.firmwareStatus = "error";
      state.lastErrorCode = inspection.error_code;
      renderFirmwareAlert({
        tone: "err",
        title: "Firmware verification failed",
        code: inspection.error_code,
        body: inspection.message,
      });
    }
  } catch (err) {
    const e = extractError(err);
    state.firmwareStatus = "error";
    state.lastErrorCode = e.code;
    renderFirmwareAlert({
      tone: "err",
      title: "Firmware verification failed",
      code: e.code,
      body: e.message,
    });
  } finally {
    setProgress("fw", null);
    setBusy(-1);
  }
}

async function saveStockBackup({ usePicker }) {
  if (!state.firmwareReport || !state.firmwareReport.has_packed_container) return;
  const rel = currentRelease();
  const suggested = `gr-backup-${rel.slug}-v${rel.version}.zip`;

  let saveHandle = null;
  if (usePicker && supportsSaveFilePicker()) {
    try {
      saveHandle = await pickZipSaveHandle(suggested, "GR Stock Firmware Backup (.zip)");
    } catch (err) {
      if (isAbortError(err)) return;
      const e = extractError(err);
      state.lastErrorCode = e.code;
      setSimpleCallout("backup", "err", `Could not open save dialog (${e.code})`, e.message);
      return;
    }
  }

  setBusy(1);
  try {
    const { receipt, bytes } = await workerCall(
      "build_stock_backup_zip",
      { createdAtUtc: utcNowIso() },
      (f, l) => setProgress("backup", f * 0.6, l),
    );

    if (saveHandle) {
      const chunkSize = state.constants.stream_chunk_size;
      const fresh = await writeBytesToHandle(saveHandle, bytes, chunkSize, (done, total) => {
        setProgress("backup", 0.6 + (total > 0 ? done / total : 1) * 0.2, "Writing backup…");
      });
      await workerCall(
        "verify_file_readback",
        {
          file: fresh,
          relPath: receipt.suggested_filename,
          expectedLen: receipt.zip_len,
          expectedSha256: receipt.zip_sha256,
        },
        (f) => setProgress("backup", 0.8 + f * 0.2, "Verifying saved backup SHA-256…"),
      );
      state.backupReceipt = receipt;
      state.lastErrorCode = "NONE";
      setStateLabel("backup-state-label", "Saved & verified", "ok");
      setSimpleCallout(
        "backup",
        "ok",
        "Stock backup saved & readback-verified",
        `${receipt.suggested_filename} (${formatBytes(receipt.zip_len)}) · SHA-256 ${receipt.zip_sha256}.`,
      );
    } else {
      triggerBlobDownload(
        new Blob([bytes], { type: "application/zip" }),
        receipt.suggested_filename,
      );
      state.backupReceipt = receipt;
      state.lastErrorCode = "NONE";
      setStateLabel("backup-state-label", "Downloaded", "ok");
      setSimpleCallout(
        "backup",
        "ok",
        "Stock backup downloaded",
        `${receipt.suggested_filename} (${formatBytes(receipt.zip_len)}) · SHA-256 ${receipt.zip_sha256}. ` +
          `Use "Verify existing backup…" anytime to re-check the saved file on disk.`,
      );
    }
  } catch (err) {
    const e = extractError(err);
    state.lastErrorCode = e.code;
    setStateLabel("backup-state-label", e.code, "err");
    setSimpleCallout("backup", "err", `Backup failed (${e.code})`, e.message);
  } finally {
    setProgress("backup", null);
    setBusy(-1);
  }
}

async function verifyExistingBackup(file) {
  if (!file) return;
  setBusy(1);
  try {
    const { receipt } = await workerCall(
      "verify_stock_backup_zip",
      { file, expectedModel: state.selectedSlug, store: "none" },
      (f, l) => setProgress("backup", f, l),
    );
    state.backupReceipt = receipt;
    state.lastErrorCode = "NONE";
    setStateLabel("backup-state-label", "Verified", "ok");
    setSimpleCallout(
      "backup",
      "ok",
      `Backup verified: Ricoh ${receipt.manifest.display_name} v${receipt.manifest.version}`,
      `${receipt.manifest.packed_filename} (${formatBytes(receipt.manifest.packed_len)}) · ` +
        `archive SHA-256 ${receipt.zip_sha256}.`,
    );
  } catch (err) {
    const e = extractError(err);
    state.backupReceipt = null;
    state.lastErrorCode = e.code;
    setStateLabel("backup-state-label", e.code, "err");
    setSimpleCallout("backup", "err", `Backup verification failed (${e.code})`, e.message);
  } finally {
    setProgress("backup", null);
    setBusy(-1);
  }
}

// ---------------------------------------------------------------------------
// Step 2: Stage A SD trial staging, readback & gated flash check
// ---------------------------------------------------------------------------

function showStageStatus({
  kind,
  title,
  body,
  code = "",
  ejectNote = "",
  showCleanRetry = false,
  showHelp = false,
  receiptsText = "",
}) {
  const box = $("stage-status");
  box.hidden = false;
  box.className = `callout${kind === "neutral" ? "" : ` callout-${kind}`}`;
  $("stage-status-title").textContent = title;
  $("stage-status-body").textContent = body;

  const codeEl = $("stage-status-code");
  codeEl.hidden = !code;
  codeEl.textContent = code;
  codeEl.className = `err-code-badge${kind === "warn" ? " is-warn" : ""}`;

  const ej = $("stage-eject-note");
  ej.hidden = !ejectNote;
  ej.textContent = ejectNote;

  $("btn-stage-clean-retry").hidden = !showCleanRetry;
  $("stage-status-actions").hidden = !showCleanRetry && !showHelp;

  const det = $("stage-receipt-details");
  det.hidden = !receiptsText;
  $("stage-receipt-pre").textContent = receiptsText;
}

async function stageTrialToSd({ dirHandle = null, cleanExisting = false } = {}) {
  if (!state.firmwareReport) return;
  let handle = dirHandle;
  if (!handle) {
    try {
      handle = await pickSdDirectory("readwrite");
    } catch (err) {
      if (isAbortError(err)) return;
      const e = extractError(err);
      state.lastErrorCode = e.code;
      showStageStatus({
        kind: "err",
        title: "Could not access card folder",
        code: e.code,
        body: e.message,
        showHelp: true,
      });
      return;
    }
  }

  state.selectedMode = "stage_a_trial";
  state.pendingDirtyDirHandle = null;
  resetStagedReadback();
  setSimpleCallout("ready", null);
  setStateLabel("stage-state-label", "Staging…");

  setBusy(1);
  try {
    setProgress("stage", 0.05, "Inspecting card root…");
    const entries = await listRootEntries(handle);
    if (cleanExisting) {
      const plan = await workerCall("plan_sd_cleanup", { entries, removeBackupDir: false });
      await applyCleanupPlan(handle, {
        remove_files: plan.remove_files,
        remove_dirs: [],
        preserved_count: plan.preserved_count,
      });
    } else {
      const rootFileNames = entries.filter((e) => !e.is_dir).map((e) => e.name);
      await workerCall("check_sd_root_clean", { rootFileNames });
    }

    setProgress("stage", 0.12, "Building Stage A manifest & config…");
    const includeStockBackupOnSd = $("cfg-include-backup").checked;
    const pack = await workerCall("build_stage_a_pack", {
      backup: state.backupReceipt,
      config: readStageAConfig(),
      includeStockBackupOnSd,
      createdAtUtc: utcNowIso(),
    });

    const chunkSize = state.constants.stream_chunk_size;
    const totalFiles = pack.text_files.length + (pack.stock_backup_copy ? 1 : 0);
    const receipts = [];
    let idx = 0;

    for (const tf of pack.text_files) {
      const bytes = TEXT_ENCODER.encode(tf.content);
      setProgress("stage", 0.15 + (idx / totalFiles) * 0.75, `Writing ${tf.rel_path}…`);
      const fresh = await writeBytesChunked(handle, tf.rel_path, bytes, chunkSize);
      const rec = await workerCall("verify_file_readback", {
        file: fresh,
        relPath: tf.rel_path,
        expectedLen: tf.size_bytes,
        expectedSha256: tf.sha256,
      });
      receipts.push(rec);
      idx += 1;
    }

    if (pack.stock_backup_copy) {
      const copy = pack.stock_backup_copy;
      const { bytes } = await workerCall("get_packed_firmware", { source: "active" });
      const fresh = await writeBytesChunked(handle, copy.rel_path, bytes, chunkSize, (d, t) => {
        setProgress(
          "stage",
          0.5 + (t > 0 ? d / t : 1) * 0.25,
          `Writing ${copy.rel_path}…`,
        );
      });
      const rec = await workerCall(
        "verify_file_readback",
        {
          file: fresh,
          relPath: copy.rel_path,
          expectedLen: copy.size_bytes,
          expectedSha256: copy.sha256,
        },
        (f) => setProgress("stage", 0.75 + f * 0.23, `Verifying ${copy.rel_path}…`),
      );
      receipts.push(rec);
    }

    setProgress("stage", 1, "Readback verified");
    state.stagedInstallReadback = {
      displayName: state.firmwareReport.display_name,
      version: state.firmwareReport.version,
      fileCount: receipts.length,
      manifestSha256: pack.manifest_sha256,
      receipts,
    };
    state.lastErrorCode = "NONE";
    setStateLabel("stage-state-label", "Readback verified", "ok");
    showStageStatus({
      kind: "ok",
      title: `Stage A pack written & readback-verified (${receipts.length} files)`,
      body:
        `All ${receipts.length} file(s) matched SHA-256 on fresh readback. ` +
        `No root fwdc*.bin was written and zero camera flash is modified.`,
      ejectNote: safeEjectInstruction(ENV.osFamily, state.firmwareReport.card_kind),
      receiptsText: receipts
        .map((r) => `OK  ${r.sha256}  ${r.size_bytes} B  ${r.rel_path}`)
        .join("\n"),
    });
    syncReadyPanel();
  } catch (err) {
    const e = extractError(err);
    state.lastErrorCode = e.code;
    resetStagedReadback({ keepStageStatus: true });
    if (e.code === "E_SD_DIRTY_ROOT") {
      state.pendingDirtyDirHandle = handle;
      setStateLabel("stage-state-label", "Dirty root", "warn");
      showStageStatus({
        kind: "warn",
        title: "Leftover firmware updater found at card root",
        code: e.code,
        body:
          `${e.message}. Remove it before staging Stage A so the camera cannot start an ` +
          `accidental firmware update.`,
        showCleanRetry: true,
        showHelp: true,
      });
    } else {
      setStateLabel("stage-state-label", e.code, "err");
      showStageStatus({
        kind: "err",
        title: "SD staging failed",
        code: e.code,
        body: e.message,
        showHelp: true,
      });
    }
  } finally {
    setProgress("stage", null);
    setBusy(-1);
  }
}

async function downloadStageAPack() {
  if (!state.firmwareReport) return;
  state.selectedMode = "stage_a_trial";
  resetStagedReadback();
  setBusy(1);
  try {
    const { pack, bytes } = await workerCall(
      "build_stage_a_zip",
      {
        backup: state.backupReceipt,
        config: readStageAConfig(),
        includeStockBackupOnSd: $("cfg-include-backup").checked,
        createdAtUtc: utcNowIso(),
      },
      (f, l) => setProgress("stage", f, l),
    );
    triggerBlobDownload(
      new Blob([bytes], { type: "application/zip" }),
      pack.suggested_zip_filename,
    );
    state.lastDownloadedPack = pack;
    state.lastErrorCode = "NONE";
    $("btn-verify-manifest-file").hidden = false;
    setStateLabel("stage-state-label", "Pack downloaded", "warn");
    showStageStatus({
      kind: "neutral",
      title: `Downloaded ${pack.suggested_zip_filename} (${formatBytes(bytes.byteLength)})`,
      body:
        `Unzip into the root of your ${state.firmwareReport.card_kind} card so GR/ sits at the ` +
        `top level (and ensure no leftover fwdc*.bin sits at the root). Then click ` +
        `"Verify copied manifest.json…" or run gr verify-sd /path/to/card.`,
      ejectNote: safeEjectInstruction(ENV.osFamily, state.firmwareReport.card_kind),
      receiptsText: pack.expected_files
        .map((f) => `${f.sha256}  ${f.size_bytes} B  ${f.rel_path}`)
        .join("\n"),
    });
  } catch (err) {
    const e = extractError(err);
    state.lastErrorCode = e.code;
    setStateLabel("stage-state-label", e.code, "err");
    showStageStatus({
      kind: "err",
      title: "Could not build SD pack",
      code: e.code,
      body: e.message,
      showHelp: true,
    });
  } finally {
    setProgress("stage", null);
    setBusy(-1);
  }
}

async function verifyCopiedManifestFile(file) {
  if (!file || !state.lastDownloadedPack) return;
  const pack = state.lastDownloadedPack;
  const mf = pack.expected_files.find((f) => f.rel_path === "GR/manifest.json");
  if (!mf) return;
  setBusy(1);
  try {
    const rec = await workerCall("verify_file_readback", {
      file,
      relPath: mf.rel_path,
      expectedLen: mf.size_bytes,
      expectedSha256: mf.sha256,
    });
    state.lastErrorCode = "NONE";
    setStateLabel("stage-state-label", "Manifest matched", "ok");
    showStageStatus({
      kind: "ok",
      title: "Copied GR/manifest.json matched SHA-256",
      body:
        `Verified ${rec.rel_path} (${rec.size_bytes} B, ${rec.sha256}). For full multi-file ` +
        `readback verification (G4), use "Verify staged SD card…" in Chrome/Edge or gr verify-sd.`,
    });
  } catch (err) {
    const e = extractError(err);
    state.lastErrorCode = e.code;
    setStateLabel("stage-state-label", e.code, "err");
    showStageStatus({
      kind: "err",
      title: "Manifest readback mismatch",
      code: e.code,
      body: e.message,
      showHelp: true,
    });
  } finally {
    setBusy(-1);
  }
}

async function verifyStagedSd(target = "stage") {
  let handle;
  try {
    handle = await pickSdDirectory("read");
  } catch (err) {
    if (isAbortError(err)) return;
    const e = extractError(err);
    state.lastErrorCode = e.code;
    if (target === "ready") {
      setSimpleCallout("ready", "err", `Could not read card (${e.code})`, e.message);
    } else {
      showStageStatus({ kind: "err", title: "Could not read card", code: e.code, body: e.message });
    }
    return;
  }

  resetStagedReadback();
  setBusy(1);
  try {
    const mfFile = await getOptionalFileAtRelPath(handle, "GR/manifest.json");
    if (!mfFile) {
      throw new Error("[E_BACKUP_INVALID] no GR/manifest.json found on the selected card");
    }
    const rawJson = await mfFile.text();
    const manifest = await workerCall("parse_stage_a_manifest", { rawJson });
    const expectedModelId = MODEL_SLUG_TO_ID[state.selectedSlug];
    if (expectedModelId && manifest.model !== expectedModelId) {
      throw new Error(
        `[E_FW_MODEL_MISMATCH] card is staged for Ricoh ${manifest.display_name} v${manifest.version}; switch camera model in Step 1 to verify it`,
      );
    }
    const receipts = [];
    for (let i = 0; i < manifest.files.length; i += 1) {
      const entry = manifest.files[i];
      const f = await getOptionalFileAtRelPath(handle, entry.rel_path);
      if (!f) {
        throw new Error(`[E_SD_READBACK_MISMATCH] missing staged file: ${entry.rel_path}`);
      }
      const rec = await workerCall(
        "verify_file_readback",
        {
          file: f,
          relPath: entry.rel_path,
          expectedLen: entry.size_bytes,
          expectedSha256: entry.sha256,
        },
        (frac) =>
          setProgress(
            "stage",
            (i + frac) / Math.max(1, manifest.files.length),
            `Verifying ${entry.rel_path}…`,
          ),
      );
      receipts.push(rec);
    }

    // Also verify no unexpected leftover root fwdc*.bin sits beside Stage A.
    const rootEntries = await listRootEntries(handle);
    const rootFileNames = rootEntries.filter((e) => !e.is_dir).map((e) => e.name);
    await workerCall("check_sd_root_clean", { rootFileNames });

    const mfDigest = await workerCall("hash_file", { file: mfFile });
    state.stagedInstallReadback = {
      displayName: manifest.display_name,
      version: manifest.version,
      fileCount: receipts.length,
      manifestSha256: mfDigest.sha256,
      receipts,
    };
    state.lastErrorCode = "NONE";
    setStateLabel("stage-state-label", "Readback verified", "ok");
    const msg =
      `Verified ${receipts.length} manifest-listed file(s) for Ricoh ${manifest.display_name} ` +
      `v${manifest.version}; card root is free of fwdc*.bin.`;
    showStageStatus({
      kind: "ok",
      title: "Staged SD card verified",
      body: msg,
      receiptsText: receipts
        .map((r) => `OK  ${r.sha256}  ${r.size_bytes} B  ${r.rel_path}`)
        .join("\n"),
    });
    if (target === "ready") {
      setSimpleCallout("ready", "ok", "Staged SD card verified", msg);
    }
    syncReadyPanel();
  } catch (err) {
    const e = extractError(err);
    state.lastErrorCode = e.code;
    resetStagedReadback({ keepStageStatus: true });
    setStateLabel("stage-state-label", e.code, "err");
    showStageStatus({
      kind: "err",
      title: "SD verification failed",
      code: e.code,
      body: e.message,
      showHelp: true,
    });
    if (target === "ready") {
      setSimpleCallout("ready", "err", `SD verification failed (${e.code})`, e.message);
    }
  } finally {
    setProgress("stage", null);
    setBusy(-1);
  }
}

async function checkFlashGates() {
  setBusy(1);
  try {
    const report = await workerCall("evaluate_preflight_gates", {
      input: {
        firmware_verified: Boolean(state.firmwareReport),
        fence_verified: Boolean(
          state.firmwareReport && state.firmwareReport.fence.all_present_verified,
        ),
        backup_verified: Boolean(state.backupReceipt),
        sd_readback_verified: Boolean(state.stagedInstallReadback),
        battery_percent: getBatteryPercent(),
        risk_acknowledged: $("chk-risk-ack").checked,
      },
    });
    // Also exercise the Rust flash-build entry point to prove fail-closed enforcement.
    let rustCode = report.blocking_code;
    let rustMsg =
      "On-camera flash promotion is disabled (flashInstallEnabled: false) pending physical-hardware sign-off.";
    try {
      await workerCall("request_flash_build", {
        manifestJson: null,
        backupReceipt: state.backupReceipt,
        batteryPercent: getBatteryPercent(),
        riskAcknowledged: $("chk-risk-ack").checked,
      });
    } catch (err) {
      const e = extractError(err);
      rustCode = e.code;
      rustMsg = e.message;
    }
    state.lastErrorCode = rustCode;
    $("flash-gate-status").hidden = false;
    $("flash-gate-title").textContent =
      rustCode === "E_FLASH_INSTALL_GATED"
        ? "All prerequisite checks passed — flash build remains gated off"
        : "Flash build blocked by pre-flight gate";
    $("flash-gate-code").textContent = rustCode;
    $("flash-gate-body").textContent =
      `${rustMsg} (can_stage_trial=${report.can_stage_trial}, can_stage_flash=${report.can_stage_flash}).`;
  } finally {
    setBusy(-1);
  }
}

// ---------------------------------------------------------------------------
// Optional tools: Patch dry-run, Factory restore, Clean SD
// ---------------------------------------------------------------------------

function showDryRunStatus(kind, title, body, code = "", output = "") {
  const box = $("dryrun-status");
  box.hidden = false;
  box.className = `callout callout-${kind}`;
  $("dryrun-status-title").textContent = title;
  $("dryrun-status-body").textContent = body;
  const codeEl = $("dryrun-status-code");
  codeEl.hidden = !code;
  codeEl.textContent = code;
  codeEl.className = `err-code-badge${kind === "warn" ? " is-warn" : ""}`;
  const pre = $("dryrun-output");
  pre.hidden = !output;
  pre.textContent = output;
}

async function runPatchDryRun() {
  if (!state.firmwareReport) return;
  state.selectedMode = "patch_dry_run";
  setBusy(1);
  try {
    const manifestJson = $("input-patch-manifest").value.trim() || null;
    const { receipt } = await workerCall("dry_run_patch_manifest", { manifestJson });
    state.lastErrorCode = "NONE";
    showDryRunStatus(
      "ok",
      `Dry-run passed: ${receipt.manifest_name}`,
      `${receipt.record_count} record(s), ${receipt.total_changed_bytes} changed byte(s), ` +
        `tail ${receipt.before_trailing_checksum_hex} → ${receipt.after_trailing_checksum_hex} ` +
        `(sum32 == 0), ${receipt.fenced_partitions_checked.length} fenced partition(s) byte-identical. ` +
        `No flashable file was written.`,
      "",
      JSON.stringify(receipt, null, 2),
    );
  } catch (err) {
    const e = extractError(err);
    state.lastErrorCode = e.code;
    showDryRunStatus("err", "Patch manifest rejected (fail-closed)", e.message, e.code);
  } finally {
    setBusy(-1);
  }
}

async function runFenceSelfTest() {
  state.selectedMode = "patch_dry_run";
  setBusy(1);
  try {
    const presentTags = state.firmwareReport
      ? state.firmwareReport.fence.present_fenced_tags
      : [];
    const { probes } = await workerCall("run_fence_self_test", { presentTags });
    const rejected = probes.filter((p) => p.rejected).length;
    const lines = probes.map(
      (p) =>
        `${p.rejected ? "REJECTED" : "FAIL    "}  ${p.partition.padEnd(8)}  ` +
        `${p.error_code}  ${p.present_in_image ? "(present)" : "(policy)"}`,
    );
    showDryRunStatus(
      rejected === probes.length ? "ok" : "err",
      `8-partition safety fence: ${rejected}/${probes.length} rejected`,
      "Every write-forbidden partition was probed through gr_fw::PatchSpec in WebAssembly.",
      "",
      lines.join("\n"),
    );
  } catch (err) {
    const e = extractError(err);
    state.lastErrorCode = e.code;
    showDryRunStatus("err", "Fence self-test error", e.message, e.code);
  } finally {
    setBusy(-1);
  }
}

async function loadIdentityTemplate() {
  if (!state.firmwareReport) return;
  const { manifestJson } = await workerCall("identity_patch_manifest");
  $("input-patch-manifest").value = manifestJson;
}

async function loadBootProbe() {
  if (!state.firmwareReport) return;
  const { manifestJson } = await workerCall("identity_patch_manifest");
  const m = JSON.parse(manifestJson);
  m.name = "forbidden-boot-probe";
  m.records = [
    {
      label: "probe-fenced-boot",
      partition: "BOOT",
      payload_offset: 0,
      expected_sha256: "0".repeat(64),
      replacement_hex: "00",
    },
  ];
  $("input-patch-manifest").value = JSON.stringify(m, null, 2);
}

async function loadRestoreSource(file) {
  if (!file) return;
  state.selectedMode = "factory_restore";
  state.restoreMeta = null;
  state.restoreSourceKind = "none";
  resetStagedReadback();
  setBusy(1);
  try {
    const isZip = file.name.toLowerCase().endsWith(".zip");
    let loaded = null;
    if (isZip) {
      try {
        const res = await workerCall(
          "verify_stock_backup_zip",
          { file, expectedModel: null, store: "restore" },
          (f, l) => setProgress("restore", f, l),
        );
        loaded = res.restoreMeta;
      } catch (err) {
        // Only fall back to official-firmware ZIP inspection when the archive is
        // not a gr-backup ZIP (i.e. has no backup-manifest.json at all).
        const isMissingManifest =
          err &&
          err.code === "E_BACKUP_INVALID" &&
          /missing backup-manifest\.json/i.test(err.message || "");
        if (!isMissingManifest) throw err;
      }
    }
    if (!loaded) {
      const res = await workerCall(
        "inspect_firmware",
        { file, expectedModel: null, store: "restore" },
        (f, l) => setProgress("restore", f, l),
      );
      if (res.inspection.outcome !== "verified") {
        const err = new Error(res.inspection.message);
        err.code = res.inspection.error_code;
        throw err;
      }
      loaded = res.restoreMeta;
    }
    state.restoreMeta = loaded;
    state.restoreSourceKind = "restore";
    state.lastErrorCode = "NONE";
    setSimpleCallout(
      "restore",
      "ok",
      `Verified stock restore source: Ricoh ${loaded.display_name} v${loaded.version}`,
      `${loaded.packed_filename} (${formatBytes(loaded.packed_len)}) · SHA-256 ${loaded.packed_sha256}.`,
    );
  } catch (err) {
    const e = extractError(err);
    state.lastErrorCode = e.code;
    setSimpleCallout("restore", "err", `Restore source rejected (${e.code})`, e.message);
  } finally {
    setProgress("restore", null);
    setBusy(-1);
  }
}

async function stageFactoryRestore() {
  const rs = effectiveRestoreSource();
  if (!rs) return;
  let handle;
  try {
    handle = await pickSdDirectory("readwrite");
  } catch (err) {
    if (isAbortError(err)) return;
    const e = extractError(err);
    state.lastErrorCode = e.code;
    setSimpleCallout("restore", "err", `Could not access card (${e.code})`, e.message);
    return;
  }

  state.selectedMode = "factory_restore";
  // Reset stagedInstallReadback so a restore never leaves G4 showing Stage A verified.
  resetStagedReadback();
  setSimpleCallout("ready", null);

  setBusy(1);
  try {
    setProgress("restore", 0.08, "Cleaning managed staging entries…");
    const entries = await listRootEntries(handle);
    const plan = await workerCall("plan_sd_cleanup", {
      entries,
      removeBackupDir: $("chk-restore-remove-backup").checked,
    });
    const cleaned = await applyCleanupPlan(handle, plan);

    const { bytes } = await workerCall("get_packed_firmware", { source: rs.kind });
    const chunkSize = state.constants.stream_chunk_size;
    let fresh;
    try {
      fresh = await writeBytesChunked(
        handle,
        rs.meta.packed_filename,
        bytes,
        chunkSize,
        (d, t) =>
          setProgress(
            "restore",
            0.15 + (t > 0 ? d / t : 1) * 0.45,
            `Writing ${rs.meta.packed_filename}…`,
          ),
      );
    } catch (writeErr) {
      await removeEmptyRootFileIfPresent(handle, rs.meta.packed_filename);
      throw writeErr;
    }

    const rec = await workerCall(
      "verify_file_readback",
      {
        file: fresh,
        relPath: rs.meta.packed_filename,
        expectedLen: rs.meta.packed_len,
        expectedSha256: rs.meta.packed_sha256,
      },
      (f) =>
        setProgress("restore", 0.6 + f * 0.4, `Verifying ${rs.meta.packed_filename} SHA-256…`),
    );

    state.stagedInstallReadback = null;
    state.stagedRestoreReadback = {
      displayName: rs.meta.display_name,
      version: rs.meta.version,
      packedFilename: rs.meta.packed_filename,
      sha256: rec.sha256,
      batteryModel: rs.meta.battery_model,
      cardKind: rs.meta.card_kind,
    };
    state.lastErrorCode = "NONE";
    setSimpleCallout(
      "restore",
      "ok",
      `Factory restore staged & verified (${rs.meta.packed_filename})`,
      `SHA-256 ${rec.sha256} (${formatBytes(rec.size_bytes)}). Removed ` +
        `${cleaned.removedFiles.length} file(s) and ${cleaned.removedDirs.length} folder(s); ` +
        `preserved ${cleaned.preservedCount} other root entr(ies). ` +
        safeEjectInstruction(ENV.osFamily, rs.meta.card_kind),
    );
    syncReadyPanel();
  } catch (err) {
    const e = extractError(err);
    state.lastErrorCode = e.code;
    resetStagedReadback();
    setSimpleCallout("restore", "err", `Factory restore failed (${e.code})`, e.message);
  } finally {
    setProgress("restore", null);
    setBusy(-1);
  }
}

async function downloadRestoreFirmware() {
  const rs = effectiveRestoreSource();
  if (!rs) return;
  state.selectedMode = "factory_restore";
  resetStagedReadback();
  setBusy(1);
  try {
    const { bytes } = await workerCall("get_packed_firmware", { source: rs.kind });
    triggerBlobDownload(
      new Blob([bytes], { type: "application/octet-stream" }),
      rs.meta.packed_filename,
    );
    setSimpleCallout(
      "restore",
      "neutral",
      `Downloaded ${rs.meta.packed_filename}`,
      `Copy it to the root of your ${rs.meta.card_kind} card, remove any GR/ folder, and ` +
        `click "Verify copied fwdc*.bin…" to confirm SHA-256 ${rs.meta.packed_sha256}.`,
    );
  } catch (err) {
    const e = extractError(err);
    state.lastErrorCode = e.code;
    setSimpleCallout("restore", "err", `Download failed (${e.code})`, e.message);
  } finally {
    setBusy(-1);
  }
}

async function verifyRestoreCopiedFile(file) {
  const rs = effectiveRestoreSource();
  if (!file || !rs) return;
  resetStagedReadback();
  setBusy(1);
  try {
    const rec = await workerCall(
      "verify_file_readback",
      {
        file,
        relPath: rs.meta.packed_filename,
        expectedLen: rs.meta.packed_len,
        expectedSha256: rs.meta.packed_sha256,
      },
      (f, l) => setProgress("restore", f, l),
    );
    state.stagedRestoreReadback = {
      displayName: rs.meta.display_name,
      version: rs.meta.version,
      packedFilename: rs.meta.packed_filename,
      sha256: rec.sha256,
      batteryModel: rs.meta.battery_model,
      cardKind: rs.meta.card_kind,
    };
    state.lastErrorCode = "NONE";
    setSimpleCallout(
      "restore",
      "ok",
      `Copied ${rs.meta.packed_filename} verified`,
      `Exact SHA-256 match (${rec.sha256}, ${formatBytes(rec.size_bytes)}).`,
    );
    syncReadyPanel();
  } catch (err) {
    const e = extractError(err);
    state.lastErrorCode = e.code;
    setSimpleCallout("restore", "err", `Readback mismatch (${e.code})`, e.message);
  } finally {
    setProgress("restore", null);
    setBusy(-1);
  }
}

async function cleanSdCard({ removeBackupDir = false, target = "clean" } = {}) {
  let handle;
  try {
    handle = await pickSdDirectory("readwrite");
  } catch (err) {
    if (isAbortError(err)) return;
    const e = extractError(err);
    state.lastErrorCode = e.code;
    setSimpleCallout(target, "err", `Could not access card (${e.code})`, e.message);
    return;
  }

  state.selectedMode = "clean_sd";
  resetStagedReadback();
  setBusy(1);
  try {
    const entries = await listRootEntries(handle);
    const plan = await workerCall("plan_sd_cleanup", { entries, removeBackupDir });
    const res = await applyCleanupPlan(handle, plan);
    state.lastErrorCode = "NONE";
    const removedList = [...res.removedFiles, ...res.removedDirs.map((d) => `${d}/`)];
    const summary =
      (removedList.length > 0
        ? `Removed: ${removedList.join(", ")}. `
        : "No managed GR files were present. ") +
      `Preserved ${res.preservedCount} other root entr(ies) (DCIM/ and user files untouched).`;
    setSimpleCallout("clean", "ok", "SD card cleaned", summary);
    if (target === "ready") {
      setSimpleCallout("ready", "ok", "SD card cleaned", summary);
    }
    syncReadyPanel();
  } catch (err) {
    const e = extractError(err);
    state.lastErrorCode = e.code;
    setSimpleCallout(target, "err", `Cleanup failed (${e.code})`, e.message);
  } finally {
    setBusy(-1);
  }
}

// ---------------------------------------------------------------------------
// Feedback & Diagnostics modal
// ---------------------------------------------------------------------------

async function copyText(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    await navigator.clipboard.writeText(text);
    return true;
  }
  return false;
}

async function refreshDiagnostics() {
  const category = $("help-category-select").value;
  const includeDiag = $("chk-include-diag").checked;
  const snapshot = {
    git_commit: SITE_CONFIG.gitCommit,
    selected_model: MODEL_SLUG_TO_ID[state.selectedSlug] || "kb588",
    current_step: state.currentStep,
    selected_mode: state.selectedMode,
    firmware_status: state.firmwareStatus,
    backup_verified: Boolean(state.backupReceipt),
    sd_readback_verified: Boolean(state.stagedInstallReadback),
    fs_access_available: supportsDirectoryPicker(),
    os_family: ENV.osFamily,
    browser_family: ENV.browserFamily,
    last_error_code: state.lastErrorCode || "NONE",
  };
  const bundle = await workerCall("build_diagnostics_bundle", {
    snapshot,
    category,
    repoUrl: SITE_CONFIG.repoUrl,
    includeDiag,
  });
  $("help-preview-wrap").hidden = !includeDiag;
  $("help-preview").textContent = bundle.text;
  $("btn-github-diag").href = bundle.github_url;

  const fb = $("btn-fallback-diag");
  const fbUrl = (SITE_CONFIG.feedback && SITE_CONFIG.feedback.fallbackUrl) || "";
  if (fbUrl.startsWith("https://")) {
    const u = new URL(fbUrl);
    u.searchParams.set("category", category);
    if (includeDiag) u.searchParams.set("diagnostics", bundle.text);
    if (u.toString().length <= 4096) {
      fb.href = u.toString();
      fb.hidden = false;
    } else {
      fb.hidden = true;
    }
  } else {
    fb.hidden = true;
  }
  $("help-offline-note").hidden = navigator.onLine !== false;
}

async function openHelpModal(category = "bug-report") {
  $("help-category-select").value = category;
  $("help-copy-feedback").textContent = "";
  await refreshDiagnostics();
  const dlg = $("help-dialog");
  if (!dlg.open) dlg.showModal();
}

// ---------------------------------------------------------------------------
// PWA: Service Worker, offline indicator, install prompt
// ---------------------------------------------------------------------------

function syncOnlineState() {
  const offline = navigator.onLine === false;
  $("offline-pill").hidden = !offline;
  $("help-offline-note").hidden = !offline;
}

function registerPwa() {
  window.addEventListener("online", syncOnlineState);
  window.addEventListener("offline", syncOnlineState);
  syncOnlineState();

  window.addEventListener("beforeinstallprompt", (event) => {
    event.preventDefault();
    state.deferredInstallPrompt = event;
    $("btn-install-pwa").hidden = false;
  });
  window.addEventListener("appinstalled", () => {
    state.deferredInstallPrompt = null;
    $("btn-install-pwa").hidden = true;
  });
  $("btn-install-pwa").addEventListener("click", async () => {
    if (!state.deferredInstallPrompt) return;
    const prompt = state.deferredInstallPrompt;
    state.deferredInstallPrompt = null;
    $("btn-install-pwa").hidden = true;
    await prompt.prompt();
  });

  if ("serviceWorker" in navigator && window.isSecureContext) {
    navigator.serviceWorker
      .register("./sw.js", { scope: "./" })
      .then((reg) => {
        const trackWaiting = (sw) => {
          if (!sw) return;
          state.waitingWorker = sw;
          if (state.busyCount === 0) $("btn-sw-update").hidden = false;
        };
        if (reg.waiting) trackWaiting(reg.waiting);
        reg.addEventListener("updatefound", () => {
          const installing = reg.installing;
          if (!installing) return;
          installing.addEventListener("statechange", () => {
            if (installing.state === "installed" && navigator.serviceWorker.controller) {
              trackWaiting(installing);
            }
          });
        });
      })
      .catch(() => {
        // Offline caching is progressive enhancement; core app still works.
      });

    let refreshing = false;
    navigator.serviceWorker.addEventListener("controllerchange", () => {
      if (refreshing || !state.waitingWorker) return;
      refreshing = true;
      location.reload();
    });
  }

  $("btn-sw-update").addEventListener("click", () => {
    if (state.busyCount > 0 || !state.waitingWorker) return;
    state.waitingWorker.postMessage({ type: "SKIP_WAITING" });
  });
}

// ---------------------------------------------------------------------------
// Event wiring & boot
// ---------------------------------------------------------------------------

function bindEvents() {
  // Step tabs & next/back
  document.querySelectorAll(".step-tab").forEach((btn) => {
    btn.addEventListener("click", () => goToStep(btn.dataset.step, { updateHash: true }));
  });
  $("btn-to-stage").addEventListener("click", () => goToStep("stage", { updateHash: true }));
  $("btn-back-prepare").addEventListener("click", () => goToStep("prepare", { updateHash: true }));
  $("btn-to-ready").addEventListener("click", () => goToStep("ready", { updateHash: true }));
  $("btn-back-stage").addEventListener("click", () => goToStep("stage", { updateHash: true }));
  window.addEventListener("hashchange", applyHashRoute);

  // Vendor family & Ricoh model selector
  document.querySelectorAll(".vendor-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (state.busyCount === 0) selectVendor(btn.dataset.vendor);
    });
  });
  $("btn-clear-target-pin").addEventListener("click", () => {
    if (state.busyCount === 0) {
      state.pinnedTargetSlug = null;
      applyVendorCopy();
    }
  });
  $("btn-switch-to-ricoh").addEventListener("click", () => {
    if (state.busyCount === 0) selectVendor("ricoh");
  });
  document.querySelectorAll("#ricoh-model-grid .model-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (state.busyCount === 0) selectModel(btn.dataset.model);
    });
  });

  // Dropzone & firmware input
  const dz = $("fw-dropzone");
  const fwInput = $("input-fw");
  $("btn-choose-fw").addEventListener("click", () => fwInput.click());
  fwInput.addEventListener("change", () => {
    const file = fwInput.files && fwInput.files[0];
    fwInput.value = "";
    if (file) inspectFirmwareFile(file);
  });
  for (const ev of ["dragenter", "dragover"]) {
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.add("is-dragover");
    });
  }
  for (const ev of ["dragleave", "drop"]) {
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.remove("is-dragover");
    });
  }
  dz.addEventListener("drop", (e) => {
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file && state.busyCount === 0) inspectFirmwareFile(file);
  });

  $("btn-fw-switch-model").addEventListener("click", async () => {
    const slug = state.pendingSwitchSlug;
    const file = state.lastDroppedFile;
    if (!slug || !file) return;
    await selectModel(slug, { keepLastFile: true });
    await inspectFirmwareFile(file);
  });
  $("btn-fw-copy-report").addEventListener("click", async () => {
    if (!state.lastSupportReport) return;
    const ok = await copyText(state.lastSupportReport);
    $("btn-fw-copy-report").textContent = ok ? "Copied" : "Select text above";
  });
  $("btn-fw-request-support").addEventListener("click", () => openHelpModal("firmware-support"));
  $("btn-fw-report-issue").addEventListener("click", () => openHelpModal("bug-report"));

  // Backup
  $("btn-save-backup").addEventListener("click", () => saveStockBackup({ usePicker: true }));
  $("btn-download-backup").addEventListener("click", () => saveStockBackup({ usePicker: false }));
  $("btn-verify-backup").addEventListener("click", () => $("input-backup").click());
  $("input-backup").addEventListener("change", () => {
    const file = $("input-backup").files && $("input-backup").files[0];
    $("input-backup").value = "";
    if (file) verifyExistingBackup(file);
  });

  // Stage A config changes invalidate prior staged readback
  for (const id of [
    "cfg-focus-limiter",
    "cfg-af-profile",
    "cfg-smart-snap",
    "cfg-tel-af",
    "cfg-tel-wifi",
    "cfg-tel-power",
    "cfg-include-backup",
  ]) {
    $(id).addEventListener("change", () => {
      if (state.stagedInstallReadback || state.lastDownloadedPack) {
        resetStagedReadback();
      }
    });
  }

  $("btn-stage-sd").addEventListener("click", () => stageTrialToSd());
  $("btn-stage-clean-retry").addEventListener("click", () =>
    stageTrialToSd({ dirHandle: state.pendingDirtyDirHandle, cleanExisting: true }),
  );
  $("btn-download-pack").addEventListener("click", () => downloadStageAPack());
  $("btn-verify-sd").addEventListener("click", () => verifyStagedSd("stage"));
  $("btn-verify-manifest-file").addEventListener("click", () => $("input-verify-manifest").click());
  $("input-verify-manifest").addEventListener("change", () => {
    const file = $("input-verify-manifest").files && $("input-verify-manifest").files[0];
    $("input-verify-manifest").value = "";
    if (file) verifyCopiedManifestFile(file);
  });
  $("btn-stage-help").addEventListener("click", () => openHelpModal("bug-report"));

  // Flash gate controls
  $("input-battery").addEventListener("input", syncControls);
  $("chk-risk-ack").addEventListener("change", syncControls);
  $("btn-check-flash-gates").addEventListener("click", () => checkFlashGates());
  $("btn-build-flash").addEventListener("click", () => checkFlashGates());
  $("btn-open-dry-run").addEventListener("click", () => openDrawer("dry-run"));

  // Step 3
  $("btn-ready-verify-sd").addEventListener("click", () => verifyStagedSd("ready"));
  $("btn-ready-clean-sd").addEventListener("click", () =>
    cleanSdCard({ removeBackupDir: false, target: "ready" }),
  );
  $("btn-ready-open-restore").addEventListener("click", () => openDrawer("restore"));

  // Dry-run drawer
  $("btn-run-dry-run").addEventListener("click", () => runPatchDryRun());
  $("btn-fence-selftest").addEventListener("click", () => runFenceSelfTest());
  $("btn-load-identity").addEventListener("click", () => loadIdentityTemplate());
  $("btn-load-boot-probe").addEventListener("click", () => loadBootProbe());
  $("btn-pick-manifest").addEventListener("click", () => $("input-manifest-file").click());
  $("input-manifest-file").addEventListener("change", async () => {
    const file = $("input-manifest-file").files && $("input-manifest-file").files[0];
    $("input-manifest-file").value = "";
    if (file) $("input-patch-manifest").value = await file.text();
  });

  // Restore drawer
  $("btn-pick-restore-source").addEventListener("click", () => $("input-restore-source").click());
  $("input-restore-source").addEventListener("change", () => {
    const file = $("input-restore-source").files && $("input-restore-source").files[0];
    $("input-restore-source").value = "";
    if (file) loadRestoreSource(file);
  });
  $("btn-restore-stage").addEventListener("click", () => stageFactoryRestore());
  $("btn-restore-download").addEventListener("click", () => downloadRestoreFirmware());
  $("btn-restore-verify-file").addEventListener("click", () => $("input-restore-readback").click());
  $("input-restore-readback").addEventListener("change", () => {
    const file = $("input-restore-readback").files && $("input-restore-readback").files[0];
    $("input-restore-readback").value = "";
    if (file) verifyRestoreCopiedFile(file);
  });

  // Clean drawer
  $("btn-clean-sd").addEventListener("click", () =>
    cleanSdCard({ removeBackupDir: $("chk-clean-remove-backup").checked, target: "clean" }),
  );

  // Banner & feedback modal
  $("btn-banner-copy-link").addEventListener("click", async () => {
    const ok = await copyText(location.href);
    $("btn-banner-copy-link").textContent = ok ? "Link copied" : "Copy from address bar";
  });
  $("btn-open-help").addEventListener("click", () => openHelpModal("bug-report"));
  $("btn-footer-help").addEventListener("click", () => openHelpModal("bug-report"));
  $("btn-future-suggest").addEventListener("click", () => openHelpModal("general-feedback"));
  $("btn-close-help").addEventListener("click", () => $("help-dialog").close());
  $("help-category-select").addEventListener("change", () => refreshDiagnostics());
  $("chk-include-diag").addEventListener("change", () => refreshDiagnostics());
  $("btn-copy-diag").addEventListener("click", async () => {
    const ok = await copyText($("help-preview").textContent || "");
    $("help-copy-feedback").textContent = ok
      ? "Diagnostics copied to clipboard."
      : "Could not access clipboard — copy the preview text above.";
  });
}

async function boot() {
  bindEvents();
  registerPwa();
  $("footer-version").textContent = `GR · ${SITE_CONFIG.appVersion} (${SITE_CONFIG.gitCommit})`;
  $("link-footer-repo").href = SITE_CONFIG.repoUrl;
  $("link-footer-spec").href = SITE_CONFIG.specUrl;
  $("link-banner-cli").href = SITE_CONFIG.repoUrl;
  document.documentElement.dataset.stagedReadback = "false";

  try {
    const { constants, registry, targets } = await workerCall("init");
    state.constants = constants;
    state.registry = registry;
    state.targets = Array.isArray(targets) ? targets : [];
    const ricohSummary = registry.map((r) => `${r.display_name} v${r.version}`).join(" · ");
    $("hero-supported-fw").textContent =
      state.targets.length > 0
        ? `${state.targets.length} targets · ${ricohSummary}`
        : ricohSummary;
    $("hero-flash-status").textContent = isFlashEnabled()
      ? "Flash enabled"
      : "On-camera flash gated";
    renderTargetsCatalogTable();
    applyVendorCopy();
    syncControls();
    applyHashRoute();
    document.documentElement.dataset.grReady = "true";
  } catch (err) {
    const e = extractError(err);
    state.lastErrorCode = e.code;
    renderFirmwareAlert({
      tone: "err",
      title: "Could not initialize local WebAssembly engine",
      code: e.code,
      body: e.message,
    });
    document.documentElement.dataset.grReady = "error";
  }
}

boot();
