// x.5 — Minimalist 3-step WebUSB + WebAssembly PWA controller (SPEC.md §8).
//
// Zero safety-gate, firmware-verification, binary-patching, USB-framing, `g_dbg` polling,
// backup-manifest, ZIP, FIF1 calibration, DNG 1.4, or diagnostic-URL logic lives in JavaScript:
// every operation executes inside `worker.js` via `wasm/fujifilm-x-half` (`gr_fw::targets::fujifilm_xhalf`).

import { SITE_CONFIG } from "./config.js";
import {
  clearAllCameraProfiles,
  getCameraProfile,
  listCameraProfiles,
  saveCameraProfile,
} from "./idb.js";
import {
  collectSdBackupFiles,
  fileExistsInDirectory,
  getOptionalFileAtRelPath,
  getOrCreateFileAtRelPath,
  listRootEntryNames,
  pickSdDirectory,
  pickZipSaveHandle,
  prepareSdCard,
  removeBackupStagingFolder,
  removeEmptyRootFileIfPresent,
  removeHdr3VerifyFolder,
  removeRootFilesCaseInsensitive,
  resetHdr3VerifyFolder,
  safeEjectInstruction,
  scanPhotoDirectoryReadOnly,
  stemOf,
  supportsDirectoryPicker,
  supportsSaveFilePicker,
  triggerBlobDownload,
  writeDngToDirectory,
} from "./sd.js";
import { CameraUsbController } from "./usb.js";

const VIEWS = ["setup", "tools", "changelog"];
const STEPS = ["prepare", "install", "ready"];
const DRAWERS = ["trial", "convert", "restore", "recovery"];

const $ = (id) => document.getElementById(id);

// RPC bridge to the dedicated `fujifilm-x-half-wasm` module worker.
class WasmWorkerClient {
  #worker;
  #nextId = 1;
  #pending = new Map();

  constructor(scriptUrl) {
    this.#worker = new Worker(scriptUrl, { type: "module" });
    this.#worker.addEventListener("message", (event) => {
      const msg = event.data || {};
      const slot = this.#pending.get(msg.id);
      if (!slot) return;
      if (msg.type === "progress") {
        if (slot.onProgress) slot.onProgress(msg.fraction, msg.label);
        return;
      }
      if (msg.type === "result") {
        this.#pending.delete(msg.id);
        if (msg.ok) {
          slot.resolve(msg.result);
        } else {
          const err = new Error(msg.error?.message || "Operation failed.");
          err.code = msg.error?.code || "E_IO";
          slot.reject(err);
        }
      }
    });
    this.#worker.addEventListener("error", (event) => {
      const err = new Error(event.message || "Background worker stopped unexpectedly.");
      err.code = "E_IO";
      for (const slot of this.#pending.values()) {
        slot.reject(err);
      }
      this.#pending.clear();
    });
  }

  call(action, payload = {}, onProgress = null) {
    const id = this.#nextId;
    this.#nextId += 1;
    return new Promise((resolve, reject) => {
      this.#pending.set(id, { resolve, reject, onProgress });
      this.#worker.postMessage({ id, action, payload });
    });
  }
}

// Application state — firmware and backup archives remain strictly in-memory; only verified
// per-camera calibration (`LSCIQ.BIN` / `LENIQ.BIN`) is cached in origin-scoped IndexedDB.
const state = {
  worker: null,
  usb: null,
  constants: null,
  registry: null,
  env: {
    is_windows: false,
    os_family: "unknown",
    os_major: null,
    arch: "unknown",
    browser_family: "unknown",
    browser_major: null,
  },
  isWindows: false,
  webusbAvailable: false,
  fsAccessAvailable: false,

  currentView: "setup",
  currentStep: "prepare",
  activeDrawer: null,
  selectedMode: "none",
  lastGate: null,
  lastGateOutcome: null,
  lastErrorCode: "NONE",
  criticalOpActive: false,
  waitingSw: null,

  // Step 1 — Firmware (G1) & SD preparation + patched FPUPDATE.DAT (G5, G6)
  fwFile: null,
  fwWitness: null,
  fwReport: null,
  fwEntry: null,
  fwStatus: "not_loaded",
  unsupportedReport: null,
  unsupportedDiag: null,
  sdPrepared: false,
  sdDirHandle: null,
  pendingDirtySdHandle: null,
  pendingDirtyTrialSdHandle: null,
  stagedInstallBuild: null,
  stagedInstallReadback: null,

  // Step 2 — Backup (G2, G4), sensor check (G3), and Path 2B unlock (G7, G8)
  trialCompleted: false,
  tier0Receipt: null,
  backupDumpCompleted: false,
  backupSummary: null,
  backupZipName: null,
  installCompleted: false,
  usbSessionTainted: false,

  // Optional drawers — Emergency recovery & offline RAW -> DNG converter
  pendingEmergencyBuild: null,
  recoveryCardVerified: false,
  hdr3VerifiedSources: null,
  hdr3ReadbackPending: false,
  calibration: null,
  dngQueue: [],
  dngOutDirHandle: null,
  dngRunning: false,
  dngCancelRequested: false,

  // PWA install prompt
  deferredInstallPrompt: null,
};

function formatMegabytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 MB";
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function setProgress(prefix, visible, fraction = 0, label = "") {
  const wrap = $(`${prefix}-progress`);
  if (!wrap) return;
  wrap.hidden = !visible;
  if (!visible) return;
  const clamped = Math.max(0, Math.min(1, Number.isFinite(fraction) ? fraction : 0));
  const bar = $(`${prefix}-progress-bar`);
  const pct = $(`${prefix}-progress-pct`);
  const lbl = $(`${prefix}-progress-label`);
  if (bar) bar.value = Math.round(clamped * 1000);
  if (pct) pct.textContent = `${Math.round(clamped * 100)}%`;
  if (lbl && label) lbl.textContent = label;
}

function showCallout(baseId, variant, title, body, { showActions = false } = {}) {
  const box = $(baseId);
  if (!box) return;
  box.className = `callout${variant ? ` callout-${variant}` : ""}`;
  box.setAttribute("role", variant === "err" ? "alert" : "status");
  box.hidden = false;
  const titleEl = $(`${baseId}-title`);
  const bodyEl = $(`${baseId}-body`);
  const actionsEl = $(`${baseId}-actions`);
  if (titleEl) titleEl.textContent = title;
  if (bodyEl) bodyEl.textContent = body;
  if (actionsEl) actionsEl.hidden = !showActions;
}

function friendlyMessageForError(err) {
  const code = (err && typeof err.code === "string" && err.code) || "E_IO";
  switch (code) {
    case "E_FW_NOT_XHALF":
      return {
        code,
        title: "Not a Fujifilm X half firmware file",
        body: "Choose the official X half (X-HF1) FPUPDATE.DAT file (~166 MB) from Fujifilm Support — not a .zip, photo, or firmware for another camera.",
      };
    case "E_FW_SIZE_MISMATCH":
    case "E_FW_HEADER_INVALID":
    case "E_FW_SHA256_MISMATCH":
    case "E_FW_ISP_MODIFIED":
    case "E_FW_PATCH_WORD_MISMATCH":
      return {
        code,
        title: "Firmware file did not pass verification",
        body: "This file looks incomplete or modified. Download a fresh copy of X half Ver. 2.00 FPUPDATE.DAT from Fujifilm Support and try again.",
      };
    case "E_SD_DIRTY_ROOT":
      return {
        code,
        title: "An existing update file is on this SD card",
        body: "This card already has a firmware.brn or FPUPDATE.DAT at its top level. Replace it cleanly below so no stale update file remains.",
      };
    case "E_SD_READBACK_MISMATCH":
    case "E_SD_LOW_SPACE":
      return {
        code,
        title: "SD card verification did not pass",
        body: "The file read back from the SD card did not match. Confirm the card is unlocked, formatted in-camera, and has at least 2 GB of free space, then try again.",
      };
    case "E_USB_PERMISSION":
      return {
        code,
        title: "No camera selected",
        body: "Boot your X half in Service Mode with the prepared SD card, connect a USB-C data cable, click again, and choose the camera in the browser prompt.",
      };
    case "E_USB_NO_DEVICE":
      if (!state.webusbAvailable) {
        return {
          code,
          title: "Open in Chrome or Edge to connect your camera",
          body: "Direct USB camera connection requires Google Chrome or Microsoft Edge on macOS, Linux, ChromeOS, or Android over HTTPS.",
        };
      }
      return {
        code,
        title: "No camera selected",
        body: "Make sure your X half is turned on in Service Mode (or USB MODE) and connected with a USB-C data cable, then try again.",
      };
    case "E_USB_NOT_FOUND":
    case "E_USB_UNSUPPORTED":
      return {
        code,
        title: "Open in Chrome or Edge to connect your camera",
        body: "Open this page in Google Chrome or Microsoft Edge on macOS, Linux, ChromeOS, or Android (with a USB-C data cable).",
      };
    case "E_USB_CLAIM_FAILED":
      return {
        code,
        title: "Another app is using the camera",
        body: "Close Photos, Image Capture, Lightroom, or any Fujifilm utility, unplug and replug the USB-C cable, and try again. (On Linux, confirm your USB device access rule.)",
      };
    case "E_USB_DISCONNECTED":
      return {
        code,
        title: "Camera disconnected",
        body: "No permanent changes were made. Power the camera off and back on, reconnect your USB-C data cable, and try again.",
      };
    case "E_USB_TIMEOUT":
    case "E_USB_STATUS_FAIL":
    case "E_USB_PROTOCOL":
    case "E_CMD_TOO_LONG":
    case "E_CMD_INVALID":
      return {
        code,
        title: "Camera did not finish the command",
        body: "No permanent changes were made. Turn the camera off, confirm the prepared SD card is inserted with 2 GB+ free, boot cleanly, and try again.",
      };
    case "E_CAMERA_FW_MISMATCH":
    case "E_BACKUP_FW1_MISMATCH":
      return {
        code,
        title: "Camera firmware does not match official Ver. 2.00",
        body: "Update your X half to official Fujifilm Ver. 2.00 first (or if x.5 is already installed, no need to install again). No changes were made.",
      };
    case "E_TIER0_NOT_VERIFIED":
      return {
        code,
        title: "Verify one test .RAW capture first",
        body: "Select a DSCFxxxx.RAW captured by your camera (or capture one using 'Try RAW in memory first' below) to confirm sensor output before installing.",
      };
    case "E_BACKUP_MISSING_FILE":
    case "E_BACKUP_HASH_MISMATCH":
    case "E_BACKUP_TWOPASS_MISMATCH":
    case "E_BACKUP_COLD_INVALID":
    case "E_BACKUP_LSCIQ_INVALID":
    case "E_BACKUP_MANIFEST_INVALID":
    case "E_BACKUP_RECOVERY_MISSING":
      return {
        code,
        title: "Camera backup is incomplete or unverified",
        body: "Confirm you selected the top level of the SD card containing X5_BACKUP (with at least 2 GB free), or run Step 2 backup again.",
      };
    case "E_BACKUP_MTD_MISMATCH":
      return {
        code,
        title: "Flash partition backup did not finish cleanly",
        body: "Check that the SD card has at least 2 GB free and wait ~30 seconds after backup before turning the camera off, or retry with the alternate method below.",
      };
    case "E_BATTERY_LOW":
      return {
        code,
        title: "Charge your camera battery to 80% or higher",
        body: "Always use a battery at 80% or higher before running a firmware update.",
      };
    case "E_FRESH_BOOT_REQUIRED":
      return {
        code,
        title: "Fresh power-on required",
        body: "Power the camera off and back on normally (without opening the FIRMWARE menu), reconnect USB-C, and try again.",
      };
    case "E_RAW_NOT_ICATCH":
    case "E_RAW_SIZE_MISMATCH":
    case "E_RAW_GEOMETRY_INVALID":
    case "E_RAW_CFA_UNSUPPORTED":
      return {
        code,
        title: "Not a valid X half .RAW capture",
        body: "Choose an unmodified DSCFxxxx.RAW file (~35–42 MB) from your X half's DCIM folder.",
      };
    case "E_DAK_MISMATCH":
      return {
        code,
        title: "Paired dark-frame file (.DAK) does not match",
        body: "Uncheck dark-frame subtraction in the converter to convert this photo without it.",
      };
    case "E_FIF1_INVALID":
      return {
        code,
        title: "Unrecognized calibration file",
        body: "Choose your saved x.5-backup-xhalf-*.zip archive, or an unmodified LSCIQ.BIN or LENIQ.BIN file from VFS/A/RO_RES/IQ/.",
      };
    case "E_DNG_SELFCHECK_FAILED":
      return {
        code,
        title: "Converted DNG did not pass verification",
        body: "Your original .RAW file is untouched. Try converting it again or report the issue.",
      };
    case "E_ZIP_INVALID":
      return {
        code,
        title: "Could not read that backup .zip",
        body: "Choose an unmodified x.5-backup-xhalf-*.zip created by x.5.",
      };
    default:
      return {
        code,
        title: "Something went wrong",
        body:
          err?.message && !err.message.includes("/") && !err.message.includes("\\")
            ? err.message
            : "Confirm your SD card and cable, then try again.",
      };
  }
}

function recordError(err) {
  const friendly = friendlyMessageForError(err);
  state.lastErrorCode = friendly.code;
  return friendly;
}

function isUserPickerCancel(err) {
  return Boolean(err && (err.name === "AbortError" || err.code === 20));
}

function wireDropzone(zoneEl, onFiles) {
  if (!zoneEl) return;
  const stop = (e) => {
    e.preventDefault();
    e.stopPropagation();
  };
  for (const evt of ["dragenter", "dragover"]) {
    zoneEl.addEventListener(evt, (e) => {
      stop(e);
      zoneEl.classList.add("is-dragover");
    });
  }
  for (const evt of ["dragleave", "dragend"]) {
    zoneEl.addEventListener(evt, (e) => {
      stop(e);
      zoneEl.classList.remove("is-dragover");
    });
  }
  zoneEl.addEventListener("drop", (e) => {
    stop(e);
    zoneEl.classList.remove("is-dragover");
    const files = e.dataTransfer?.files;
    if (files && files.length > 0) onFiles(Array.from(files));
  });
}

async function withCriticalOp(fn) {
  state.criticalOpActive = true;
  try {
    return await fn();
  } finally {
    state.criticalOpActive = false;
  }
}

async function copyTextToClipboard(text) {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    await navigator.clipboard.writeText(text);
    return true;
  }
  return false;
}

// Case-insensitive exact filename guard on all manual SD read-backs (`FPUPDATE.DAT` & `firmware.brn`).
function requireExactSdFilename(file, expectedName) {
  const actual = typeof file?.name === "string" ? file.name.trim() : "";
  if (actual.toLowerCase() !== expectedName.toLowerCase()) {
    const err = new Error(
      `Selected file is "${actual || "(unknown)"}"; camera requires exact filename "${expectedName}".`,
    );
    err.code = "E_SD_READBACK_MISMATCH";
    err.customFriendly = {
      code: "E_SD_READBACK_MISMATCH",
      title: `Rename file to ${expectedName}`,
      body: `The file selected is not named ${expectedName} (browsers often append "(1)"). Rename it to exactly ${expectedName} at the SD card root, then select it again to verify.`,
    };
    throw err;
  }
}

// =============================================================================
// Safety gate state & minimalist 3-step UI synchronization
// =============================================================================
function invalidateStagedInstall({ clearBuild = true } = {}) {
  state.sdPrepared = false;
  state.stagedInstallReadback = null;
  if (clearBuild) {
    state.stagedInstallBuild = null;
  }
  const techWrap = $("sd-tech-wrap");
  if (techWrap) techWrap.hidden = true;
  const sdStatus = $("sd-prep-status");
  if (sdStatus) sdStatus.hidden = true;
  updateChrome();
}

function isSdStagedAndVerified() {
  return Boolean(state.stagedInstallBuild && state.stagedInstallReadback);
}

const attentionTimers = new WeakMap();

function pulseAttention(targetEl, focusEl = null) {
  if (!targetEl) return;
  const reduced =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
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

function areAllPreUnlockGatesMet() {
  return Boolean(
    state.fwWitness &&
      isSdStagedAndVerified() &&
      state.backupSummary &&
      state.tier0Receipt,
  );
}

function humanChecksDoneCount() {
  return ([$("chk-model-version").checked, $("chk-battery-ready").checked]).filter(Boolean).length;
}

function firstMissingHumanCheck() {
  if (!$("chk-model-version").checked) {
    return {
      card: $("card-chk-model-version"),
      input: $("chk-model-version"),
      label: "camera model & v2.00",
    };
  }
  if (!$("chk-battery-ready").checked) {
    return {
      card: $("card-chk-battery-ready"),
      input: $("chk-battery-ready"),
      label: "battery",
    };
  }
  return null;
}

function getInstallBlocker() {
  const hasFw = Boolean(state.fwWitness);
  const sdVerified = isSdStagedAndVerified();
  const hasBackup = Boolean(state.backupSummary);
  const hasRaw = Boolean(state.tier0Receipt);
  const checksDone = humanChecksDoneCount();
  const miss = firstMissingHumanCheck();

  if (checksDone < 2 && miss) {
    const base =
      checksDone === 0
        ? "Check both boxes above to continue."
        : `Check the ${miss.label} box above to continue.`;
    const suffix = !hasBackup
      ? " (Also save your camera backup above first.)"
      : !hasRaw
        ? " (Also verify a test .RAW above first.)"
        : "";
    return { message: base + suffix, targetEl: miss.card, focusEl: miss.input };
  }
  if (!hasFw) {
    return {
      message: "Step 1: Select your stock Ver. 2.00 FPUPDATE.DAT file first.",
      targetEl: $("fw-dropzone"),
      focusEl: $("btn-pick-fw"),
    };
  }
  if (!sdVerified) {
    return {
      message: "2 of 2 ready — write & verify your SD card first.",
      targetEl: $("missing-gate-actions").hidden ? $("btn-prep-sd") : $("missing-gate-actions"),
      focusEl: $("btn-restage-sd").hidden ? $("btn-prep-sd") : $("btn-restage-sd"),
    };
  }
  if (!hasBackup) {
    return {
      message: "2 of 2 ready — save your camera backup above first.",
      targetEl: $("btn-backup-run"),
      focusEl: $("btn-backup-run"),
    };
  }
  if (!hasRaw) {
    return {
      message: "2 of 2 ready — verify a test .RAW from your camera above first.",
      targetEl: $("missing-gate-actions"),
      focusEl: $("btn-verify-gate-raw"),
    };
  }
  if (state.usbSessionTainted) {
    return {
      message: "Power the camera off, unplug USB-C, and boot fresh before unlocking.",
      targetEl: $("btn-run-install"),
      focusEl: $("btn-run-install"),
    };
  }
  if (state.isWindows) {
    return {
      message: "2 of 2 ready — direct USB requires macOS, Linux, ChromeOS, or Android.",
      targetEl: $("btn-run-install"),
      focusEl: $("btn-run-install"),
    };
  }
  if (!state.webusbAvailable) {
    return {
      message: "2 of 2 ready — open in Chrome or Edge to connect your camera via USB.",
      targetEl: $("btn-run-install"),
      focusEl: $("btn-run-install"),
    };
  }
  return null;
}

function isUnlockAllowed() {
  return Boolean(
    state.webusbAvailable &&
      !state.isWindows &&
      !state.usbSessionTainted &&
      areAllPreUnlockGatesMet() &&
      $("chk-model-version").checked &&
      $("chk-battery-ready").checked,
  );
}

function updateChrome() {
  const hasFw = Boolean(state.fwWitness);
  const sdVerified = isSdStagedAndVerified();
  const hasBackup = Boolean(state.backupSummary);
  const hasRaw = Boolean(state.tier0Receipt);
  const step1Done = hasFw && sdVerified;
  const checksDone = humanChecksDoneCount();

  // 3-step rail ticks & gating
  $("tab-prepare").classList.toggle("is-done", step1Done);
  $("num-prepare").textContent = step1Done ? "✓" : "01";

  $("tab-install").disabled = !step1Done;
  $("tab-install").classList.toggle("is-done", state.installCompleted);
  $("num-install").textContent = state.installCompleted ? "✓" : "02";

  $("tab-ready").disabled = !step1Done;
  $("tab-ready").classList.toggle("is-done", state.installCompleted);

  // Auto-verified inline pills (Step 1 + Step 2)
  const fwFailed =
    !hasFw && (state.fwStatus === "unsupported_version" || state.fwStatus === "mismatch");
  if (hasFw) {
    setAutoPill(
      "fw-auto-pill",
      "fw-auto-mark",
      "fw-auto-text",
      "ok",
      "Stock v2.00 verified automatically",
    );
    setAutoPill(
      "x5-auto-pill",
      "x5-auto-mark",
      "x5-auto-text",
      "ok",
      sdVerified
        ? "Stock v2.00 & SD card verified automatically"
        : "Stock v2.00 verified automatically",
    );
  } else if (fwFailed) {
    setAutoPill(
      "fw-auto-pill",
      "fw-auto-mark",
      "fw-auto-text",
      "err",
      "Wrong file — select official Ver. 2.00 FPUPDATE.DAT",
    );
    setAutoPill(
      "x5-auto-pill",
      "x5-auto-mark",
      "x5-auto-text",
      "err",
      "Wrong file — select official Ver. 2.00 FPUPDATE.DAT",
    );
  } else {
    setAutoPill(
      "fw-auto-pill",
      "fw-auto-mark",
      "fw-auto-text",
      "",
      "Waiting for stock firmware file",
    );
    setAutoPill(
      "x5-auto-pill",
      "x5-auto-mark",
      "x5-auto-text",
      "",
      "Waiting for stock firmware file",
    );
  }

  // Step 1 -> Step 2 bottom footer Next button & 1-line inline status hint
  const prepNextBtn = $("btn-step-prepare-next");
  const prepHint = $("prepare-next-hint");
  if (prepNextBtn) {
    prepNextBtn.classList.toggle("is-gated", !step1Done);
    if (step1Done) prepNextBtn.removeAttribute("aria-disabled");
    else prepNextBtn.setAttribute("aria-disabled", "true");
  }
  if (prepHint) {
    if (step1Done) {
      prepHint.textContent = "Stock v2.00 and SD card verified — ready for Step 2.";
      prepHint.className = "step-next-hint is-ok";
    } else if (hasFw) {
      prepHint.textContent = "Stock v2.00 verified — click Select SD Card & Write above to continue.";
      prepHint.className = "step-next-hint";
    } else {
      prepHint.textContent = "Step 1: Select your stock Ver. 2.00 firmware file above.";
      prepHint.className = "step-next-hint";
    }
  }
  const installHint = $("install-next-hint");
  if (installHint) {
    if (state.installCompleted) {
      installHint.textContent = "Install unlocked — continue to shooting guide.";
      installHint.className = "step-next-hint is-ok";
    } else {
      installHint.textContent = "Back up per-camera calibration and unlock above, or review Step 3.";
      installHint.className = "step-next-hint";
    }
  }

  // Step 1 section states & buttons
  const fwState = $("fw-step-state");
  fwState.textContent = hasFw ? "Verified" : "Ver. 2.00";
  fwState.classList.toggle("is-ok", hasFw);

  const sdState = $("sd-step-state");
  if (sdVerified) {
    sdState.textContent = "Verified";
    sdState.classList.add("is-ok");
  } else if (state.stagedInstallBuild) {
    sdState.textContent = "Verify on SD";
    sdState.classList.remove("is-ok");
  } else {
    sdState.textContent = "2 GB+ free";
    sdState.classList.remove("is-ok");
  }

  $("btn-prep-sd").disabled = !hasFw;
  $("btn-reverify-sd").hidden = !hasFw || !state.sdDirHandle || !state.stagedInstallBuild;
  $("btn-reverify-sd").disabled = !hasFw || !state.sdDirHandle || !state.stagedInstallBuild;
  $("btn-download-prep").disabled = !hasFw;
  $("btn-verify-staged-fw").hidden = !state.stagedInstallBuild || sdVerified;

  // Step 2 backup emphasis & states
  const backupState = $("backup-step-state");
  if (hasBackup) {
    backupState.textContent = "Saved";
    backupState.classList.add("is-ok");
  } else if (state.backupDumpCompleted) {
    backupState.textContent = "Save .zip";
    backupState.classList.remove("is-ok");
  } else {
    backupState.textContent = "Required";
    backupState.classList.remove("is-ok");
  }

  const runBackupBtn = $("btn-backup-run");
  const saveZipBtn = $("btn-backup-verify-sd");
  const emphasizeSave = state.backupDumpCompleted && !hasBackup;
  runBackupBtn.classList.toggle("btn-primary", !emphasizeSave);
  saveZipBtn.classList.toggle("btn-primary", emphasizeSave);

  // Step 2 quick human check cards & counter
  const modelChecked = $("chk-model-version").checked;
  const battChecked = $("chk-battery-ready").checked;
  $("card-chk-model-version").classList.toggle("is-checked", modelChecked);
  $("card-chk-battery-ready").classList.toggle("is-checked", battChecked);
  if (modelChecked) $("card-chk-model-version").classList.remove("is-attention");
  if (battChecked) $("card-chk-battery-ready").classList.remove("is-attention");
  const preflightCounter = $("x5-preflight-count");
  if (preflightCounter) {
    preflightCounter.textContent = `${checksDone} of 2 ready`;
    preflightCounter.classList.toggle("is-ok", checksDone === 2);
  }

  // Collapsed technical verification details rows
  const setTechRow = (id, ok, doneText, pendingText) => {
    const node = $(id);
    if (!node) return;
    node.textContent = ok ? doneText : pendingText;
    node.classList.toggle("is-ok", ok);
  };
  setTechRow("x5-tech-fw", hasFw, "✓ Verified automatically", "Waiting for Step 1");
  setTechRow("x5-tech-sd", sdVerified, "✓ Byte-for-byte verified", "Waiting for Step 1");
  setTechRow("x5-tech-backup", hasBackup, "✓ Backup .zip verified", "Save backup above");
  setTechRow("x5-tech-raw", hasRaw, "✓ Test .RAW verified", "Verify test .RAW");

  // Surface inline one-click completion buttons only when backup is saved and a specific check remains
  const needRestage = hasFw && hasBackup && !sdVerified;
  const needRaw = hasBackup && !hasRaw;
  $("btn-restage-sd").hidden = !needRestage;
  $("btn-verify-gate-raw").hidden = !needRaw;
  $("btn-open-trial-inline").hidden = !needRaw || !state.webusbAvailable;
  $("missing-gate-actions").hidden = !(needRestage || needRaw);
  const missingPrompt = $("missing-gate-prompt");
  if (missingPrompt) {
    missingPrompt.textContent = needRestage
      ? "Write and verify FPUPDATE.DAT on your SD card to continue:"
      : "Verify one test .RAW photo from your camera (or capture one in memory) to unlock:";
  }

  const installState = $("install-step-state");
  if (state.installCompleted) {
    installState.textContent = "Unlocked";
    installState.classList.add("is-ok");
  } else if (checksDone < 2) {
    installState.textContent = `${checksDone} of 2 checks`;
    installState.classList.remove("is-ok");
  } else if (areAllPreUnlockGatesMet() && state.usbSessionTainted) {
    installState.textContent = "Power-cycle camera";
    installState.classList.remove("is-ok");
  } else if (areAllPreUnlockGatesMet()) {
    installState.textContent = "Ready to unlock";
    installState.classList.add("is-ok");
  } else if (hasBackup) {
    installState.textContent = !hasFw
      ? "Select firmware in Step 1"
      : !sdVerified
        ? "Verify SD card"
        : "Verify test .RAW";
    installState.classList.remove("is-ok");
  } else {
    installState.textContent = "2 of 2 ready · Save backup";
    installState.classList.remove("is-ok");
  }

  const usbDisabled = state.isWindows || !state.webusbAvailable;
  const usbDisabledTitle = state.isWindows
    ? "Direct USB is unavailable on Windows — use macOS, Linux, ChromeOS, or Android."
    : !state.webusbAvailable
      ? "Open in Chrome or Edge to connect your camera"
      : "";

  const unlockAllowed = isUnlockAllowed();
  const unlockBtn = $("btn-run-install");
  unlockBtn.classList.toggle("is-gated", !unlockAllowed);
  if (unlockAllowed) {
    unlockBtn.removeAttribute("aria-disabled");
    unlockBtn.removeAttribute("title");
  } else {
    unlockBtn.setAttribute("aria-disabled", "true");
    if (usbDisabled) {
      unlockBtn.title = usbDisabledTitle;
    } else if (state.usbSessionTainted) {
      unlockBtn.title =
        "Power the camera off, unplug USB-C, and boot fresh before unlocking.";
    } else {
      unlockBtn.removeAttribute("title");
    }
  }

  const installGateHint = $("install-gate-hint");
  if (installGateHint) {
    if (unlockAllowed) {
      installGateHint.textContent = "All checks ready — connect USB-C and click Unlock camera.";
      installGateHint.className = "cta-hint is-ok";
    } else {
      const blocker = getInstallBlocker();
      installGateHint.textContent = blocker ? blocker.message : "Complete the checks above to unlock.";
      installGateHint.className = "cta-hint";
    }
  }

  // Secondary tools enablement
  $("btn-stage-restore").disabled = !hasFw;
  $("btn-stage-emergency").disabled = !hasFw;
  const hdr3Ready =
    hasBackup &&
    state.hdr3VerifiedSources &&
    state.hdr3VerifiedSources.manifestJson === state.backupSummary.manifest_json;
  const prepCalBtn = $("btn-prepare-calibration");
  if (prepCalBtn) prepCalBtn.disabled = !hasBackup || !state.fsAccessAvailable;
  const restoreCalBtn = $("btn-restore-calibration");
  restoreCalBtn.disabled = !hdr3Ready || usbDisabled;
  if (usbDisabled) {
    restoreCalBtn.title = usbDisabledTitle;
  } else {
    restoreCalBtn.removeAttribute("title");
  }
  const verifyCalBtn = $("btn-verify-calibration-readback");
  if (verifyCalBtn) {
    verifyCalBtn.hidden = !state.hdr3ReadbackPending;
    verifyCalBtn.disabled = !hasBackup || !state.fsAccessAvailable;
  }

  // Hard-disable every WebUSB button whenever WebUSB is unavailable or on Windows (SPEC.md §8.3.2)
  for (const usbBtnId of [
    "btn-backup-run",
    "btn-backup-retry-alt",
    "btn-trial-enable",
    "btn-trial-snap",
    "btn-trial-disable",
  ]) {
    const el = $(usbBtnId);
    if (!el) continue;
    el.disabled = usbDisabled;
    if (usbDisabled) {
      el.title = usbDisabledTitle;
    } else {
      el.removeAttribute("title");
    }
  }

  // Post-update FPUPDATE.DAT cleanup button
  const readyRemoveBtn = $("btn-ready-remove-fw");
  if (readyRemoveBtn) {
    readyRemoveBtn.hidden = !state.fsAccessAvailable;
    readyRemoveBtn.disabled = !state.fsAccessAvailable;
  }

  // Platform banners
  $("windows-banner").hidden = !state.isWindows;
  $("browser-banner").hidden =
    state.isWindows || state.webusbAvailable || state.activeDrawer === "convert";
  syncAllBootWireframeTimers();
}

// =============================================================================
// Click-through inline SVG camera wireframe boot guide (NO autoplay by default)
// =============================================================================
const X5_WF_PHASE_MS = 2400;
const X5_WF_MODES = {
  updater: {
    ariaLabel:
      "Fujifilm X half top and rear camera wireframe showing the four-step firmware updater and restore boot sequence: insert SD card, hold PLAY, switch Power ON, and confirm 2.00 to 2.00 update.",
    phases: [
      {
        label: "Insert SD",
        caption: "Insert your verified SD card (camera off, STILL mode, FLASH off).",
      },
      {
        label: "Hold PLAY ▶",
        caption: "Press and hold the upper-right rear PLAY ▶ button.",
      },
      {
        label: "Power ON",
        caption: "While holding PLAY ▶, switch Power ON until the screen wakes.",
      },
      {
        label: "Confirm",
        caption: "Release PLAY ▶, confirm 2.00 → 2.00 (~2 min), then power off.",
      },
    ],
  },
  path2b: {
    ariaLabel:
      "Fujifilm X half top and rear camera wireframe showing the Tier-0 and Path 2B sequence: fresh cold boot without opening MENU, connect USB-C, run RAM unlock, then open MENU to FIRMWARE.",
    phases: [
      {
        label: "Cold Boot",
        caption: "Switch Power ON normally (do not open MENU yet).",
      },
      {
        label: "Connect USB-C",
        caption: "Plug a USB-C data cable into the camera's left-side port.",
      },
      {
        label: "RAM Unlock",
        caption: "Click Unlock camera in Step 2 (RAM-only, zero flash writes).",
      },
      {
        label: "MENU → FW",
        caption: "Unplug USB-C, open MENU → FIRMWARE, confirm 2.00 → 2.00, then power off.",
      },
    ],
  },
};

const x5WfInstances = [];

function isWfCardVisible(card) {
  if (!card || document.hidden) return false;
  const setupPanel = $("view-panel-setup");
  const toolsPanel = $("view-panel-tools");
  const readyPanel = $("panel-ready");
  const restoreDrawer = $("drawer-restore");
  if (card.dataset.wfInstance === "ready") {
    return Boolean(setupPanel && !setupPanel.hidden && readyPanel && !readyPanel.hidden);
  }
  if (card.dataset.wfInstance === "restore") {
    return Boolean(toolsPanel && !toolsPanel.hidden && restoreDrawer && restoreDrawer.open);
  }
  return false;
}

function renderWfInstance(inst) {
  const { card } = inst;
  const spec = X5_WF_MODES[inst.mode] || X5_WF_MODES.updater;
  const idx = Math.max(0, Math.min(spec.phases.length - 1, inst.phase - 1));
  const phaseSpec = spec.phases[idx];

  card.dataset.mode = inst.mode;
  card.dataset.phase = String(inst.phase);
  card.dataset.paused = inst.reducedMotion ? "true" : "false";

  const svg = card.querySelector(".wf-svg");
  if (svg) svg.setAttribute("aria-label", spec.ariaLabel);

  for (const btn of card.querySelectorAll(".wf-mode-btn")) {
    const active = btn.dataset.wfMode === inst.mode;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", active ? "true" : "false");
  }

  const pills = card.querySelectorAll(".wf-phase-pill");
  pills.forEach((pill, i) => {
    const active = i + 1 === inst.phase;
    pill.classList.toggle("is-active", active);
    pill.setAttribute("aria-pressed", active ? "true" : "false");
    const lbl = pill.querySelector(".wf-phase-label");
    if (lbl && spec.phases[i]) lbl.textContent = spec.phases[i].label;
  });

  const toggleBtn = card.querySelector(".wf-play-btn");
  if (toggleBtn) {
    toggleBtn.textContent = inst.autoplay ? "Stop demo" : "Play demo";
    toggleBtn.setAttribute("aria-pressed", inst.autoplay ? "true" : "false");
    toggleBtn.setAttribute(
      "aria-label",
      inst.autoplay ? "Stop auto-advancing steps" : "Auto-advance through steps",
    );
  }

  const prevBtn = card.querySelector(".wf-nav-prev");
  const nextBtn = card.querySelector(".wf-nav-next");
  if (prevBtn) prevBtn.disabled = inst.phase <= 1;
  if (nextBtn) {
    nextBtn.disabled = inst.phase >= spec.phases.length;
    nextBtn.textContent = inst.phase >= spec.phases.length ? "Done" : "Next step →";
  }

  const caption = card.querySelector(".wf-caption");
  if (caption) caption.textContent = phaseSpec.caption;
}

function stopWfInstanceTimer(inst) {
  if (inst.timer !== null) {
    window.clearInterval(inst.timer);
    inst.timer = null;
  }
  inst.card.dataset.running = "false";
}

function syncWfInstanceTimer(inst) {
  const shouldRun = isWfCardVisible(inst.card) && inst.autoplay && !inst.reducedMotion;
  if (!shouldRun) {
    stopWfInstanceTimer(inst);
    return;
  }
  if (inst.timer === null) {
    inst.timer = window.setInterval(() => {
      if (!isWfCardVisible(inst.card) || !inst.autoplay || inst.reducedMotion) {
        stopWfInstanceTimer(inst);
        return;
      }
      inst.phase = (inst.phase % 4) + 1;
      renderWfInstance(inst);
    }, X5_WF_PHASE_MS);
  }
  inst.card.dataset.running = "true";
}

function syncAllBootWireframeTimers() {
  for (const inst of x5WfInstances) {
    syncWfInstanceTimer(inst);
  }
}

function bindWfCard(card, initialMode = "updater") {
  const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
  const inst = {
    card,
    mode: initialMode,
    phase: 1,
    autoplay: false,
    reducedMotion: mq.matches,
    timer: null,
  };
  x5WfInstances.push(inst);

  const setPhase = (nextPhase) => {
    inst.phase = Math.max(1, Math.min(4, Number(nextPhase) || 1));
    inst.autoplay = false;
    renderWfInstance(inst);
    syncWfInstanceTimer(inst);
  };

  for (const btn of card.querySelectorAll(".wf-mode-btn")) {
    btn.addEventListener("click", () => {
      const nextMode = btn.dataset.wfMode;
      if (!X5_WF_MODES[nextMode]) return;
      inst.mode = nextMode;
      inst.phase = 1;
      inst.autoplay = false;
      renderWfInstance(inst);
      syncWfInstanceTimer(inst);
    });
  }

  for (const pill of card.querySelectorAll(".wf-phase-pill")) {
    pill.addEventListener("click", () => setPhase(pill.dataset.wfPhase));
  }

  const prevBtn = card.querySelector(".wf-nav-prev");
  if (prevBtn) {
    prevBtn.addEventListener("click", () => {
      if (inst.phase > 1) setPhase(inst.phase - 1);
    });
  }
  const nextBtn = card.querySelector(".wf-nav-next");
  if (nextBtn) {
    nextBtn.addEventListener("click", () => {
      if (inst.phase < 4) setPhase(inst.phase + 1);
    });
  }

  const toggleBtn = card.querySelector(".wf-play-btn");
  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      inst.autoplay = !inst.autoplay;
      renderWfInstance(inst);
      syncWfInstanceTimer(inst);
    });
  }

  renderWfInstance(inst);
  syncWfInstanceTimer(inst);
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

function initBootWireframes() {
  const primary = $("boot-wireframe");
  if (!primary) return;
  bindWfCard(primary, "updater");
  initPostStepper($("after-update-box"));

  // Clone once into #drawer-restore (single SVG source of truth, unique IDs, zero innerHTML).
  const mount = $("restore-wf-mount");
  if (mount && mount.childElementCount === 0) {
    const clone = primary.cloneNode(true);
    clone.id = "restore-boot-wireframe";
    clone.dataset.wfInstance = "restore";
    clone.setAttribute("aria-labelledby", "wf-caption-restore");
    for (const node of clone.querySelectorAll("[id]")) {
      if (node.id === "wf-caption-ready") {
        node.id = "wf-caption-restore";
      } else {
        node.id = `restore-${node.id}`;
      }
    }
    mount.appendChild(clone);
    bindWfCard(clone, "updater");
  }

  const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
  mq.addEventListener("change", (ev) => {
    for (const inst of x5WfInstances) {
      inst.reducedMotion = ev.matches;
      if (ev.matches) inst.autoplay = false;
      renderWfInstance(inst);
      syncWfInstanceTimer(inst);
    }
  });

  $("drawer-restore")?.addEventListener("toggle", () => syncAllBootWireframeTimers());
  document.addEventListener("visibilitychange", () => syncAllBootWireframeTimers());
}

async function handleRemoveFpupdateFromSd() {
  if (!state.fsAccessAvailable) return;
  let dirHandle = state.sdDirHandle;
  const statusBox = $("ready-remove-status");
  const statusTitle = $("ready-remove-status-title");
  const statusBody = $("ready-remove-status-body");
  try {
    if (dirHandle) {
      try {
        await listRootEntryNames(dirHandle);
      } catch {
        state.sdDirHandle = null;
        dirHandle = null;
      }
    }
    if (!dirHandle) {
      dirHandle = await pickSdDirectory("readwrite");
      state.sdDirHandle = dirHandle;
    }
    const removed = await removeRootFilesCaseInsensitive(dirHandle, ["FPUPDATE.DAT"]);
    const stillThere = await fileExistsInDirectory(dirHandle, "FPUPDATE.DAT");
    if (stillThere) {
      statusBox.className = "callout callout-err";
      statusTitle.textContent = "Could not remove FPUPDATE.DAT";
      statusBody.textContent = "FPUPDATE.DAT is still on the SD card. Check the write-protect switch or delete it manually.";
      statusBox.hidden = false;
      return;
    }
    statusBox.className = "callout callout-ok";
    statusTitle.textContent =
      removed.length > 0 ? "Removed FPUPDATE.DAT from SD card" : "FPUPDATE.DAT already absent from SD card";
    statusBody.textContent = `DCIM/ photos were left untouched. ${safeEjectInstruction(state.env?.os_family)}`;
    statusBox.hidden = false;
  } catch (err) {
    if (err && (err.name === "AbortError" || err.name === "NotAllowedError")) return;
    statusBox.className = "callout callout-err";
    statusTitle.textContent = "Failed to remove FPUPDATE.DAT";
    statusBody.textContent = err?.message || String(err);
    statusBox.hidden = false;
  }
}

function selectView(view, { updateHash = true } = {}) {
  const target = VIEWS.includes(view) ? view : "setup";
  state.currentView = target;
  for (const v of VIEWS) {
    const active = v === target;
    $(`view-tab-${v}`)?.setAttribute("aria-selected", active ? "true" : "false");
    const panel = $(`view-panel-${v}`);
    if (panel) panel.hidden = !active;
  }
  if (updateHash) {
    const nextHash =
      target === "setup"
        ? state.currentStep === "prepare"
          ? ""
          : `#${state.currentStep}`
        : `#${target}`;
    const nextUrl = `${window.location.pathname}${window.location.search}${nextHash}`;
    if (`${window.location.pathname}${window.location.search}${window.location.hash}` !== nextUrl) {
      history.replaceState(null, "", nextUrl);
    }
  }
  updateChrome();
}

function selectStep(step, { updateHash = true, focus = false } = {}) {
  if (step === "changelog" || step === "tools") {
    selectView(step, { updateHash });
    return;
  }
  if (DRAWERS.includes(step)) {
    openDrawer(step, { scroll: true, updateHash });
    return;
  }
  const alias = step === "backup" ? "install" : step;
  const target = STEPS.includes(alias) ? alias : "prepare";
  if (target !== "prepare" && !(state.fwWitness && isSdStagedAndVerified())) {
    state.currentStep = "prepare";
    selectView("setup", { updateHash: false });
    updateChrome();
    return;
  }
  state.currentStep = target;
  selectView("setup", { updateHash: false });

  for (const s of STEPS) {
    const tab = $(`tab-${s}`);
    const panel = $(`panel-${s}`);
    const active = s === target;
    if (active) {
      tab.setAttribute("aria-current", "step");
    } else {
      tab.removeAttribute("aria-current");
    }
    panel.hidden = !active;
  }

  if (updateHash) {
    const nextHash = target === "prepare" ? "" : `#${target}`;
    const nextUrl = `${window.location.pathname}${window.location.search}${nextHash}`;
    if (`${window.location.pathname}${window.location.search}${window.location.hash}` !== nextUrl) {
      history.replaceState(null, "", nextUrl);
    }
  }
  updateChrome();
  if (focus) {
    const nav = document.querySelector(".step-nav");
    if (nav) {
      const rect = nav.getBoundingClientRect();
      if (rect.top < 0 || rect.top > 120) {
        window.scrollTo({ top: 0, behavior: "instant" });
      }
    }
    $(`heading-${target}`)?.focus({ preventScroll: true });
  }
}

function openDrawer(name, { scroll = true, updateHash = true } = {}) {
  if (!DRAWERS.includes(name)) return;
  selectView("tools", { updateHash: false });
  for (const d of DRAWERS) {
    const el = $(`drawer-${d}`);
    if (el) el.open = d === name;
  }
  state.activeDrawer = name;
  if (updateHash && window.location.hash !== `#${name}`) {
    history.replaceState(null, "", `#${name}`);
  }
  updateChrome();
  if (scroll) {
    const target = $(`drawer-${name}`);
    target?.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

function applyReadyModeConfig() {
  const ver = SITE_CONFIG.appVersion || "v2.0.0-x.5.2";
  $("ready-mode-tag").textContent = `${ver} · Native DNG`;
}

function updateUsbPill(connected, info) {
  const pill = $("usb-pill");
  const text = $("usb-pill-text");
  if (connected && state.webusbAvailable) {
    pill.className = "status-indicator is-ok";
    text.textContent = `${info?.productName || "X half"} connected`;
    pill.hidden = false;
  } else {
    pill.hidden = true;
  }
}

function updateOfflinePill() {
  const pill = $("offline-pill");
  const text = $("offline-pill-text");
  const offlineNow = typeof navigator !== "undefined" && navigator.onLine === false;
  if (offlineNow) {
    pill.className = "status-indicator is-ok";
    text.textContent = "Offline";
    pill.hidden = false;
  } else {
    pill.hidden = true;
  }
}

// =============================================================================
// Environment & non-PII diagnostics (SPEC.md §8.6)
// =============================================================================
async function detectEnvironment() {
  let uaChPlatform = null;
  let uaChPlatformVersion = null;
  let uaChArch = null;
  let uaChBitness = null;
  let uaChBrands = null;

  const uaData = typeof navigator !== "undefined" ? navigator.userAgentData : null;
  if (uaData) {
    uaChPlatform = uaData.platform || null;
    if (Array.isArray(uaData.brands)) {
      uaChBrands = uaData.brands.map((b) => ({
        brand: String(b.brand || ""),
        version: String(b.version || ""),
      }));
    }
    if (typeof uaData.getHighEntropyValues === "function") {
      try {
        const hi = await uaData.getHighEntropyValues([
          "platformVersion",
          "architecture",
          "bitness",
        ]);
        uaChPlatformVersion = hi.platformVersion || null;
        uaChArch = hi.architecture || null;
        uaChBitness = hi.bitness || null;
      } catch {
        // Optional high-entropy hints; x5-core falls back cleanly.
      }
    }
  }

  // Read-only OS simulation query (`?simulate_os=windows`) for deterministic UI verification.
  const simOs =
    typeof window !== "undefined"
      ? new URLSearchParams(window.location.search).get("simulate_os")
      : null;
  const simWindows = Boolean(simOs && simOs.toLowerCase() === "windows");
  if (simWindows) {
    uaChPlatform = "Windows";
    uaChPlatformVersion = "15.0.0";
  }
  const userAgent = simWindows
    ? "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36"
    : typeof navigator !== "undefined"
      ? navigator.userAgent
      : "";

  const [env, win] = await Promise.all([
    state.worker.call("detect_environment", {
      uaChPlatform,
      uaChPlatformVersion,
      uaChArch,
      uaChBitness,
      uaChBrands,
      userAgent,
    }),
    state.worker.call("detect_windows", { uaChPlatform, userAgent }),
  ]);

  state.env = env;
  state.isWindows = Boolean(win.is_windows);
  state.webusbAvailable = CameraUsbController.isSupported() && !state.isWindows;
  state.fsAccessAvailable = supportsDirectoryPicker();

  if (state.isWindows) {
    await configureWindowsBanner();
  } else {
    $("windows-banner").hidden = true;
  }

  $("btn-pick-dng-outdir").hidden = !state.fsAccessAvailable;
  $("btn-pick-raw-sd").hidden = !state.fsAccessAvailable;
  updateUsbPill(false, null);
}

function currentActiveView() {
  if (state.activeDrawer === "convert") return "converter";
  if (state.activeDrawer === "restore") return "restore";
  if (state.activeDrawer === "recovery") return "recovery";
  if (state.activeDrawer === "trial") return "wizard_step_2";
  switch (state.currentStep) {
    case "prepare":
      return "wizard_step_1";
    case "install":
      return state.backupSummary ? "wizard_step_4" : "wizard_step_3";
    case "ready":
      return "wizard_step_5";
    default:
      return "wizard_step_1";
  }
}

function currentCapabilities() {
  const standalone =
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(display-mode: standalone)").matches;
  return {
    secure_context: typeof window !== "undefined" && window.isSecureContext === true,
    webusb: CameraUsbController.isSupported(),
    fsaa_dir_picker: state.fsAccessAvailable,
    service_worker: typeof navigator !== "undefined" && "serviceWorker" in navigator,
    indexeddb: typeof indexedDB !== "undefined" && indexedDB !== null,
    wasm: typeof WebAssembly !== "undefined",
    pwa_standalone: Boolean(standalone),
  };
}

function buildDiagInput(overrides = {}) {
  const category = overrides.category || "bug-report";
  const firmwareReport =
    category === "firmware-support" && state.unsupportedReport
      ? {
          detected_version: state.unsupportedReport.detected_version ?? null,
          detected_internal_version: state.unsupportedReport.detected_internal_version ?? null,
          sha256: state.unsupportedReport.sha256,
          size_bytes: state.unsupportedReport.size_bytes,
        }
      : null;
  const hasGate = Boolean(state.lastGate && state.lastGateOutcome);
  return {
    app_version: SITE_CONFIG.appVersion || null,
    category,
    include_diagnostics: true,
    os_family: state.env.os_family || "unknown",
    os_major: state.env.os_major ?? null,
    arch: state.env.arch || "unknown",
    browser_family: state.env.browser_family || "unknown",
    browser_major: state.env.browser_major ?? null,
    capabilities: currentCapabilities(),
    fw_status: state.fwStatus || "not_loaded",
    active_view: currentActiveView(),
    selected_mode: state.selectedMode || "none",
    last_gate: hasGate ? state.lastGate : null,
    last_gate_outcome: hasGate ? state.lastGateOutcome : null,
    last_error_code: state.lastErrorCode || "NONE",
    lsc_cached: Boolean(state.calibration?.hasCalibratedLsc),
    firmware_report: firmwareReport,
    fallback_url: SITE_CONFIG.feedback?.fallbackUrl || null,
    ...overrides,
  };
}

// =============================================================================
// Step 1 — Firmware verification (G1) + 1-click SD card preparation (G5, G6)
// =============================================================================
async function handleFirmwareFileSelected(file) {
  if (!file) return;

  $("fw-result-ok").hidden = true;
  $("fw-result-unsupported").hidden = true;
  $("fw-result-err").hidden = true;
  $("sd-prep-status").hidden = true;
  $("sd-verify-wrap").hidden = true;
  $("sd-tech-wrap").hidden = true;

  state.fwFile = null;
  state.fwWitness = null;
  state.fwReport = null;
  state.fwEntry = null;
  state.unsupportedReport = null;
  state.unsupportedDiag = null;
  state.sdPrepared = false;
  state.sdDirHandle = null;
  state.pendingDirtySdHandle = null;
  state.stagedInstallBuild = null;
  state.stagedInstallReadback = null;
  updateChrome();

  try {
    const res = await state.worker.call(
      "identify_and_verify_firmware",
      { file },
      (fraction, label) => setProgress("fw", true, fraction, label),
    );
    setProgress("fw", false);

    if (res.outcome === "supported") {
      state.fwFile = file;
      state.fwWitness = res.witness;
      state.fwReport = res.report;
      state.fwEntry = res.entry;
      state.fwStatus = "verified_ver200";
      state.lastGate = "G1";
      state.lastGateOutcome = "pass";
      state.lastErrorCode = "NONE";

      const fujiDisp = res.entry.fuji_display_version || "2.00";
      const x5Tag = res.entry.x5_release_tag || SITE_CONFIG.appVersion;
      $("fw-ok-title").textContent = `Official X half Ver. ${fujiDisp} matched`;
      $("fw-match-badge").textContent = `Ver. ${fujiDisp} → ${x5Tag}`;
      $("fw-match-release").textContent = x5Tag;
      $("fw-ok-tech").textContent = [
        `Model:            ${state.constants.target_make} ${state.constants.target_model}`,
        `Release match:    Ver. ${fujiDisp} (internal ${res.entry.fuji_internal_version}) → ${x5Tag}`,
        `File size:        ${res.report.fpupdate_size.toLocaleString("en-US")} bytes`,
        `File SHA-256:     ${res.report.fpupdate_sha256}`,
        `Main SHA-256:     ${res.report.dram_code_sha256}`,
      ].join("\n");
      $("fw-result-ok").hidden = false;
      updateChrome();
      return;
    }

    state.lastGate = "G1";
    state.lastGateOutcome = "fail";

    if (res.outcome === "unsupported_version") {
      state.fwStatus = "unsupported_version";
      state.lastErrorCode = "E_FW_UNSUPPORTED_VERSION";
      state.unsupportedReport = res.support_report;

      const verLabel = res.detected_display_version
        ? `Ver. ${res.detected_display_version}`
        : res.detected_version
          ? `Ver. ${res.detected_version}`
          : null;
      const supportedList = (state.registry || [])
        .map((r) => `Ver. ${r.fuji_display_version}`)
        .join(", ");

      $("fw-unsupported-title").textContent = verLabel
        ? `Fujifilm X half ${verLabel} is not supported yet`
        : "Firmware version not supported yet";
      $("fw-unsupported-body").textContent = verLabel
        ? `Detected genuine Fujifilm X half ${verLabel}. This release of x.5 supports ${supportedList || "Ver. 2.00"}.`
        : `Detected genuine Fujifilm X half firmware outside the supported list (${supportedList || "Ver. 2.00"}).`;

      const diag = await state.worker.call(
        "build_diagnostics",
        buildDiagInput({
          category: "firmware-support",
          include_diagnostics: true,
          fw_status: "unsupported_version",
          last_error_code: "E_FW_UNSUPPORTED_VERSION",
        }),
      );
      state.unsupportedDiag = diag;

      const ghBtn = $("btn-request-fw-github");
      ghBtn.textContent = verLabel
        ? `Request support for ${verLabel}`
        : "Request support for this version";
      ghBtn.href = diag.github_issue_url;

      const emailBtn = $("btn-request-fw-email");
      if (diag.fallback_url) {
        emailBtn.textContent =
          diag.fallback_kind === "mailto" ? "Email report" : "Request without GitHub";
        emailBtn.href = diag.fallback_url;
        emailBtn.hidden = false;
      } else {
        emailBtn.hidden = true;
      }
      $("fw-unsupported-preview").textContent = diag.preview_text;
      $("fw-result-unsupported").hidden = false;
      updateChrome();
      return;
    }

    state.fwStatus = res.diag_status || "mismatch";
    const friendly = recordError({ code: res.error_code, message: res.reason });
    $("fw-err-title").textContent = friendly.title;
    $("fw-err-body").textContent = friendly.body;
    $("fw-result-err").hidden = false;
    updateChrome();
  } catch (err) {
    setProgress("fw", false);
    state.fwStatus = "mismatch";
    const friendly = recordError(err);
    $("fw-err-title").textContent = friendly.title;
    $("fw-err-body").textContent = friendly.body;
    $("fw-result-err").hidden = false;
    updateChrome();
  }
}

/**
 * Shared 1-click SD preparation: asserts clean root (no stale `firmware.brn` or `FPUPDATE.DAT`),
 * writes + read-back-verifies `EnableTest.txt` and `X5_BACKUP/dump_mtd.sh`, then streams patched
 * `FPUPDATE.DAT` (never `firmware.brn`) and runs full Gate `G6` byte-for-byte read-back.
 */
async function stageHelpersAndPatchedFirmware(dirHandle, progressPrefix, { cleanExisting }) {
  const stagedFilename = state.constants.fpupdate_filename;
  return withCriticalOp(async () => {
    setProgress(progressPrefix, true, 0.01, "Checking SD card…");
    if (cleanExisting) {
      await removeRootFilesCaseInsensitive(dirHandle, ["firmware.brn", "FPUPDATE.DAT"]);
    }
    const entryNames = await listRootEntryNames(dirHandle);
    await state.worker.call("check_sd_root_clean", { entryNames });
    await prepareSdCard(dirHandle, (a, p) => state.worker.call(a, p));
    const targetFileHandle = await getOrCreateFileAtRelPath(dirHandle, stagedFilename);
    try {
      return await state.worker.call(
        "stage_patched_brn",
        { file: state.fwFile, targetFileHandle },
        (fraction, label) =>
          setProgress(progressPrefix, true, 0.03 + 0.97 * fraction, label),
      );
    } catch (err) {
      await removeEmptyRootFileIfPresent(dirHandle, stagedFilename);
      throw err;
    }
  });
}

function renderXhalfSdVerifyRows(rows) {
  const wrap = $("sd-verify-wrap");
  const tbody = $("sd-verify-tbody");
  if (!wrap || !tbody) return;
  while (tbody.firstChild) tbody.removeChild(tbody.firstChild);
  for (const r of rows) {
    const tr = document.createElement("tr");
    const tdFile = document.createElement("td");
    tdFile.textContent = r.file;
    const tdBytes = document.createElement("td");
    tdBytes.textContent = r.bytesLabel;
    const tdCheck = document.createElement("td");
    tdCheck.textContent = r.checkLabel;
    if (r.shaFull) tdCheck.title = r.shaFull;
    const tdStatus = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = r.ok ? "sd-verify-badge is-ok" : "sd-verify-badge is-err";
    badge.textContent = r.statusLabel || (r.ok ? "VERIFIED" : "MISMATCH");
    tdStatus.appendChild(badge);
    tr.append(tdFile, tdBytes, tdCheck, tdStatus);
    tbody.appendChild(tr);
  }
  wrap.hidden = rows.length === 0;
}

async function handlePrepareSdClick({ cleanExisting = false } = {}) {
  if (!state.fwFile || !state.fwWitness) return;
  if (!state.fsAccessAvailable) {
    await handleManualDownloadPrep();
    return;
  }

  $("sd-tech-wrap").hidden = true;
  $("sd-verify-wrap").hidden = true;
  let dirHandle = null;
  try {
    dirHandle =
      cleanExisting && state.pendingDirtySdHandle
        ? state.pendingDirtySdHandle
        : await pickSdDirectory("readwrite");

    invalidateStagedInstall();
    const res = await stageHelpersAndPatchedFirmware(dirHandle, "sd", { cleanExisting });
    setProgress("sd", false);

    const stagedFilename = state.constants.fpupdate_filename;
    const assets = await state.worker.call("get_sd_prep_assets");
    state.sdDirHandle = dirHandle;
    state.pendingDirtySdHandle = null;
    state.sdPrepared = true;
    state.stagedInstallBuild = res.build;
    state.stagedInstallReadback = res.readback;
    state.selectedMode = "tier2_2b";
    state.lastGate = "G6";
    state.lastGateOutcome = "pass";
    state.lastErrorCode = "NONE";

    $("btn-prep-sd-clean").hidden = true;
    $("btn-sd-prep-help").hidden = true;
    renderXhalfSdVerifyRows([
      {
        file: state.constants.enable_test_filename,
        bytesLabel: `${assets.enableTestBytes.byteLength.toLocaleString("en-US")} B`,
        checkLabel: "Exact byte match",
        ok: true,
        statusLabel: "VERIFIED",
      },
      {
        file: state.constants.dump_mtd_rel_path,
        bytesLabel: `${assets.dumpMtdBytes.byteLength.toLocaleString("en-US")} B`,
        checkLabel: "Exact byte match",
        ok: true,
        statusLabel: "VERIFIED",
      },
      {
        file: stagedFilename,
        bytesLabel: `${res.build.output_size.toLocaleString("en-US")} B`,
        checkLabel: `SHA-256 ${res.readback.sha256_hex.slice(0, 16)}…`,
        shaFull: res.readback.sha256_hex,
        ok: true,
        statusLabel: "VERIFIED",
      },
    ]);
    $("sd-tech").textContent = [
      `Staged files:      ${state.constants.enable_test_filename}, ${state.constants.dump_mtd_rel_path}, ${stagedFilename}`,
      `Firmware size:     ${res.build.output_size.toLocaleString("en-US")} bytes`,
      `Read-back SHA-256: ${res.readback.sha256_hex}`,
      `Modified bytes:    ${res.build.modified_byte_count} bytes vs. stock Ver. 2.00 (checksums verified)`,
    ].join("\n");
    $("sd-tech-wrap").hidden = false;

    showCallout(
      "sd-prep-status",
      "ok",
      "SD card written and verified byte-for-byte",
      `${safeEjectInstruction(state.env.os_family)} Continue to Step 2.`,
      { showActions: false },
    );
    updateChrome();
  } catch (err) {
    setProgress("sd", false);
    if (isUserPickerCancel(err)) return;
    const friendly = recordError(err);
    const isDirty = friendly.code === "E_SD_DIRTY_ROOT";
    state.pendingDirtySdHandle = isDirty ? dirHandle : null;
    $("btn-prep-sd-clean").hidden = !isDirty;
    $("btn-sd-prep-help").hidden = false;
    renderXhalfSdVerifyRows([
      {
        file: state.constants.fpupdate_filename,
        bytesLabel: "—",
        checkLabel: friendly.code || "Read-back error",
        ok: false,
        statusLabel: isDirty ? "BLOCKED" : "MISMATCH",
      },
    ]);
    showCallout("sd-prep-status", "err", friendly.title, friendly.body, { showActions: true });
    updateChrome();
  }
}

async function handleReverifySdClick() {
  if (!state.fwFile || !state.fwWitness || !state.sdDirHandle || !state.stagedInstallBuild) return;
  const dirHandle = state.sdDirHandle;
  const stagedFilename = state.constants.fpupdate_filename;
  try {
    setProgress("sd", true, 0.05, "Re-reading SD card helpers…");
    const assets = await state.worker.call("get_sd_prep_assets");
    const enableFile = await getOptionalFileAtRelPath(dirHandle, assets.enableTestFilename);
    const dumpFile = await getOptionalFileAtRelPath(dirHandle, assets.dumpMtdRelPath);
    const fwFile = await getOptionalFileAtRelPath(dirHandle, stagedFilename);
    if (!enableFile || !dumpFile || !fwFile) {
      throw new Error("One or more staged files are missing from the selected SD card.");
    }
    const enableRb = new Uint8Array(await enableFile.arrayBuffer());
    const dumpRb = new Uint8Array(await dumpFile.arrayBuffer());
    await state.worker.call("verify_sd_prep_readback", {
      enableTestBytes: enableRb,
      dumpMtdBytes: dumpRb,
    });
    const res = await state.worker.call(
      "verify_brn_readback",
      {
        file: fwFile,
        expectedSha256Hex: state.stagedInstallBuild.output_brn_sha256_hex,
      },
      (fraction, label) => setProgress("sd", true, 0.1 + 0.9 * fraction, label),
    );
    setProgress("sd", false);
    state.sdPrepared = true;
    state.stagedInstallReadback = res.readback;
    state.lastGate = "G6";
    state.lastGateOutcome = "pass";
    state.lastErrorCode = "NONE";
    renderXhalfSdVerifyRows([
      {
        file: assets.enableTestFilename,
        bytesLabel: `${enableRb.byteLength.toLocaleString("en-US")} B`,
        checkLabel: "Exact byte match",
        ok: true,
        statusLabel: "VERIFIED",
      },
      {
        file: assets.dumpMtdRelPath,
        bytesLabel: `${dumpRb.byteLength.toLocaleString("en-US")} B`,
        checkLabel: "Exact byte match",
        ok: true,
        statusLabel: "VERIFIED",
      },
      {
        file: stagedFilename,
        bytesLabel: `${fwFile.size.toLocaleString("en-US")} B`,
        checkLabel: `SHA-256 ${res.readback.sha256_hex.slice(0, 16)}…`,
        shaFull: res.readback.sha256_hex,
        ok: true,
        statusLabel: "VERIFIED",
      },
    ]);
    showCallout(
      "sd-prep-status",
      "ok",
      "SD card re-verified byte-for-byte",
      `${safeEjectInstruction(state.env.os_family)} Continue to Step 2.`,
      { showActions: false },
    );
    updateChrome();
  } catch (err) {
    setProgress("sd", false);
    state.sdPrepared = false;
    state.stagedInstallReadback = null;
    const friendly = recordError(err);
    renderXhalfSdVerifyRows([
      {
        file: stagedFilename,
        bytesLabel: "—",
        checkLabel: friendly.code || "Read-back mismatch",
        ok: false,
        statusLabel: "MISMATCH",
      },
    ]);
    $("btn-prep-sd-clean").hidden = true;
    $("btn-sd-prep-help").hidden = false;
    showCallout("sd-prep-status", "err", friendly.title, friendly.body, { showActions: true });
    updateChrome();
  }
}

async function handleManualDownloadPrep() {
  if (!state.fwFile || !state.fwWitness) return;
  $("sd-tech-wrap").hidden = true;
  $("sd-verify-wrap").hidden = true;
  state.stagedInstallBuild = null;
  state.stagedInstallReadback = null;
  updateChrome();

  const stagedFilename = state.constants.fpupdate_filename;
  try {
    const assets = await state.worker.call("get_sd_prep_assets");
    const res = await withCriticalOp(() =>
      state.worker.call(
        "stage_patched_brn",
        { file: state.fwFile, targetFileHandle: null },
        (fraction, label) => setProgress("sd", true, fraction, label),
      ),
    );
    setProgress("sd", false);

    state.stagedInstallBuild = res.build;
    state.stagedInstallReadback = null;
    state.selectedMode = "tier2_2b";
    state.lastErrorCode = "NONE";

    triggerBlobDownload(
      new Blob([assets.enableTestBytes], { type: "text/plain" }),
      assets.enableTestFilename,
    );
    setTimeout(() => {
      triggerBlobDownload(
        new Blob([assets.dumpMtdBytes], { type: "text/x-shellscript" }),
        "dump_mtd.sh",
      );
    }, 220);
    if (res.downloadBlob) {
      setTimeout(() => {
        triggerBlobDownload(res.downloadBlob, stagedFilename);
      }, 480);
    }

    $("btn-prep-sd-clean").hidden = true;
    $("btn-sd-prep-help").hidden = true;
    showCallout(
      "sd-prep-status",
      "warn",
      `Copy files to your SD card, then verify ${stagedFilename}`,
      `Remove any firmware.brn or old ${stagedFilename} from the card. Place ${assets.enableTestFilename} and ${stagedFilename} (named exactly ${stagedFilename}) at the top level and dump_mtd.sh inside X5_BACKUP (${assets.dumpMtdRelPath}), then click 'Verify ${stagedFilename} on SD card…' above.`,
      { showActions: false },
    );
    updateChrome();
  } catch (err) {
    setProgress("sd", false);
    const friendly = recordError(err);
    $("btn-prep-sd-clean").hidden = true;
    $("btn-sd-prep-help").hidden = false;
    showCallout("sd-prep-status", "err", friendly.title, friendly.body, { showActions: true });
    updateChrome();
  }
}

async function handleManualStagedReadback(file, { progressPrefix = "sd", statusId = "sd-prep-status" } = {}) {
  if (!file || !state.stagedInstallBuild) return;
  state.stagedInstallReadback = null;
  const stagedFilename = state.constants.fpupdate_filename;
  try {
    requireExactSdFilename(file, stagedFilename);
    const res = await state.worker.call(
      "verify_brn_readback",
      {
        file,
        expectedSha256Hex: state.stagedInstallBuild.output_brn_sha256_hex,
      },
      (fraction, label) => setProgress(progressPrefix, true, fraction, label),
    );
    setProgress(progressPrefix, false);
    state.sdPrepared = true;
    state.stagedInstallReadback = res.readback;
    state.selectedMode = "tier2_2b";
    state.lastGate = "G6";
    state.lastGateOutcome = "pass";
    state.lastErrorCode = "NONE";
    if (statusId === "sd-prep-status") {
      renderXhalfSdVerifyRows([
        {
          file: stagedFilename,
          bytesLabel: `${file.size.toLocaleString("en-US")} B`,
          checkLabel: `SHA-256 ${res.readback.sha256_hex.slice(0, 16)}…`,
          shaFull: res.readback.sha256_hex,
          ok: true,
          statusLabel: "VERIFIED",
        },
      ]);
    }
    showCallout(
      statusId,
      "ok",
      `${stagedFilename} verified byte-for-byte on SD card`,
      `Confirm ${state.constants.enable_test_filename} and ${state.constants.dump_mtd_rel_path} are in place with no firmware.brn on the card. ${safeEjectInstruction(state.env.os_family)}`,
      { showActions: false },
    );
    updateChrome();
  } catch (err) {
    setProgress(progressPrefix, false);
    const friendly = err?.customFriendly
      ? ((state.lastErrorCode = err.customFriendly.code), err.customFriendly)
      : recordError(err);
    if (statusId === "sd-prep-status") {
      $("btn-prep-sd-clean").hidden = true;
      $("btn-sd-prep-help").hidden = false;
      renderXhalfSdVerifyRows([
        {
          file: stagedFilename,
          bytesLabel: "—",
          checkLabel: friendly.code || "Read-back mismatch",
          ok: false,
          statusLabel: "MISMATCH",
        },
      ]);
    }
    showCallout(statusId, "err", friendly.title, friendly.body, {
      showActions: statusId === "sd-prep-status",
    });
    updateChrome();
  }
}

async function handleRestageSdInStep2() {
  if (!state.fwFile || !state.fwWitness) return;
  if (!state.fsAccessAvailable) {
    if (state.stagedInstallBuild) {
      $("input-staged-readback").value = "";
      $("input-staged-readback").click();
    } else {
      selectStep("prepare");
      await handleManualDownloadPrep();
    }
    return;
  }
  try {
    const dirHandle = await pickSdDirectory("readwrite");
    invalidateStagedInstall();
    const res = await stageHelpersAndPatchedFirmware(dirHandle, "install", { cleanExisting: true });
    setProgress("install", false);
    state.sdPrepared = true;
    state.stagedInstallBuild = res.build;
    state.stagedInstallReadback = res.readback;
    state.selectedMode = "tier2_2b";
    state.lastGate = "G6";
    state.lastGateOutcome = "pass";
    state.lastErrorCode = "NONE";
    $("install-post-steps").hidden = true;
    $("btn-cleanup-sd").hidden = true;
    $("btn-goto-ready").hidden = true;
    $("btn-install-help").hidden = true;
    showCallout(
      "install-final-status",
      "ok",
      `Updated ${state.constants.fpupdate_filename} verified on SD card`,
      `${safeEjectInstruction(state.env.os_family)} Follow the three lines above to power on normally and unlock.`,
      { showActions: false },
    );
    updateChrome();
  } catch (err) {
    setProgress("install", false);
    if (isUserPickerCancel(err)) return;
    const friendly = recordError(err);
    $("install-post-steps").hidden = true;
    $("btn-cleanup-sd").hidden = true;
    $("btn-goto-ready").hidden = true;
    $("btn-install-help").hidden = false;
    showCallout("install-final-status", "err", friendly.title, friendly.body, {
      showActions: true,
    });
    updateChrome();
  }
}

// =============================================================================
// Shared USB connect helper
// =============================================================================
async function ensureUsbConnected(statusId, onErrorPrepare = null) {
  if (state.usb.isConnected()) return true;
  try {
    await state.usb.connect();
    state.lastErrorCode = "NONE";
    return true;
  } catch (err) {
    const friendly = recordError(err);
    if (onErrorPrepare) onErrorPrepare(friendly);
    showCallout(statusId, "err", friendly.title, friendly.body, { showActions: true });
    return false;
  }
}

// =============================================================================
// Step 2 — Mandatory Camera Backup (G2, G3, G4) & Path 2B Unlock (G1..G8)
// =============================================================================
async function persistAndApplyCalibration(calibration) {
  if (!calibration || !calibration.lsciqBytes) return;
  state.calibration = calibration;
  try {
    await saveCameraProfile(calibration);
  } catch {
    // IndexedDB unavailable (strict private browsing); retain in-memory for this session.
  }
  renderCalibrationBar();
  updateChrome();
}

function presentVerifiedBackup(summary, zipLabel, savedHint) {
  state.backupSummary = summary;
  state.backupZipName = zipLabel;
  state.hdr3VerifiedSources = null;
  state.hdr3ReadbackPending = false;
  state.selectedMode = "tier1";
  state.lastGate = "G4";
  state.lastGateOutcome = "pass";
  state.lastErrorCode = "NONE";

  $("btn-backup-retry-alt").hidden = true;
  $("btn-backup-help").hidden = true;

  const mtdAlgo = String(
    summary.manifest.mtd_partitions?.[0]?.device_receipt_algo || "md5",
  ).toUpperCase();
  const hdr3Inv = summary.hdr3_inventory;
  const hdr3Line = summary.hdr3_summary_line
    ? `${summary.hdr3_summary_line} (dual-read SHA-256: ${hdr3Inv?.dual_read_verified_count ?? summary.present_hdr3_count}/${hdr3Inv?.present_count ?? summary.present_hdr3_count} present)`
    : `${summary.present_hdr3_count} present / 21 HDR3 records (dual-read SHA-256)`;
  $("backup-tech").textContent = [
    `Archive:             ${zipLabel}`,
    `Created (UTC):       ${summary.manifest.created_at_utc}`,
    `Calibration files:   ${hdr3Line}`,
    `Lens shading (LSC):  ${summary.has_calibrated_lsciq ? "Per-camera LSCIQ.BIN cached locally" : "Generic table"}`,
    `Camera firmware:     Ver. 2.00 exact match`,
    `Flash partitions:    ${summary.mtd_partition_count} verified (${mtdAlgo} + SHA-256)`,
    `Emergency recovery:  recovery/${state.constants.recovery_brn_filename} included`,
    `Manifest SHA-256:    ${summary.manifest.manifest_sha256}`,
  ].join("\n");
  $("backup-tech-wrap").hidden = false;

  const nextHint = isSdStagedAndVerified()
    ? `${safeEjectInstruction(state.env.os_family)} Keep your backup .zip somewhere safe, then complete Unlock & install below.`
    : "Keep your backup .zip somewhere safe, then complete the remaining check under Unlock & install below.";

  showCallout(
    "backup-status",
    "ok",
    `Backup saved (${zipLabel})`,
    `${savedHint} Emergency recovery firmware.brn is inside the .zip and your camera's LSCIQ.BIN calibration is cached locally. ${nextHint}`,
    { showActions: false },
  );
  updateChrome();
}

async function runCameraBackupDump({ useLinux5Fallback = false } = {}) {
  if (state.isWindows || !state.webusbAvailable) return;
  const connected = await ensureUsbConnected("backup-status", () => {
    $("btn-backup-retry-alt").hidden = true;
    $("btn-backup-help").hidden = false;
  });
  if (!connected) return;

  $("backup-tech-wrap").hidden = true;
  state.usbSessionTainted = true;
  updateChrome();
  try {
    // Capture one transient self-test `.RAW` frame on ThreadX before the read-only backup dump so
    // Gate `G3` verifies automatically when the SD card is read in step 2 (zero NAND writes, and
    // raw mode is returned to 0 immediately). Non-fatal if camera state declines capture.
    if (!state.tier0Receipt && !useLinux5Fallback) {
      const resetPlan = await state.worker.call("plan_tier0_usb", {
        enable: false,
        triggerCapture: false,
      });
      let snapSent = false;
      try {
        const snapPlan = await state.worker.call("plan_tier0_usb", {
          enable: true,
          triggerCapture: true,
        });
        await withCriticalOp(async () => {
          snapSent = true;
          await state.usb.executePlan(snapPlan, ({ fraction }) =>
            setProgress("backup", true, 0.08 * fraction, "Running sensor self-check…"),
          );
        });
        state.trialCompleted = true;
      } catch {
        // Proceed with the mandatory read-only backup; G3 can still verify any existing .RAW.
      } finally {
        if (snapSent && state.usb.isConnected()) {
          try {
            await withCriticalOp(() => state.usb.executePlan(resetPlan, () => {}));
          } catch {
            // Transient RAM flag also clears automatically on power-off.
          }
        }
      }
    }

    const plan = await state.worker.call("plan_tier1_dump_usb", { useLinux5Fallback });
    await withCriticalOp(async () => {
      await state.usb.executePlan(plan, ({ fraction, stage }) =>
        setProgress("backup", true, 0.08 + 0.92 * fraction, stage),
      );
    });
    setProgress("backup", false);
    state.backupDumpCompleted = true;
    state.lastErrorCode = "NONE";
    $("btn-backup-retry-alt").hidden = true;
    $("btn-backup-help").hidden = true;
    showCallout(
      "backup-status",
      "ok",
      "Backup written to SD card — save your .zip next",
      "Wait about 30 seconds for all files to finish saving (you can also enable Service Mode option 14 USB MODE now), then power off, unplug USB-C, insert the SD card into this computer, and click 'Save backup .zip from SD…'.",
      { showActions: false },
    );
    updateChrome();
  } catch (err) {
    setProgress("backup", false);
    const friendly = recordError(err);
    $("btn-backup-retry-alt").hidden = useLinux5Fallback;
    $("btn-backup-help").hidden = false;
    showCallout("backup-status", "err", friendly.title, friendly.body, { showActions: true });
    updateChrome();
  }
}

async function autoVerifySdArtifactsDuringBackup(dirHandle) {
  // 1. Gate G3: verify the newest `.RAW` capture on the SD card (`{iCatCh}` + full DNG round-trip).
  if (!state.tier0Receipt) {
    try {
      const photos = await scanPhotoDirectoryReadOnly(dirHandle);
      const raws = photos
        .filter((p) => /\.raw$/i.test(p.name))
        .sort((a, b) => b.name.localeCompare(a.name, "en", { numeric: true }));
      for (const candidate of raws.slice(0, 3)) {
        try {
          const receipt = await state.worker.call("verify_tier0_raw", { file: candidate.file });
          state.tier0Receipt = receipt;
          state.trialCompleted = true;
          break;
        } catch {
          // Skip unrelated/truncated capture and check next candidate.
        }
      }
    } catch {
      // If no DCIM/.RAW exists yet, the inline G3 check remains visible and required.
    }
  }

  // 2. Gate G6 consistency: ensure the SD card actually holds the verified Path 2B `FPUPDATE.DAT`
  //    and zero stray `firmware.brn`.
  const strayBrn = await getOptionalFileAtRelPath(
    dirHandle,
    state.constants.recovery_brn_filename,
  );
  const fpFile = await getOptionalFileAtRelPath(dirHandle, state.constants.fpupdate_filename);
  if (strayBrn) {
    state.stagedInstallReadback = null;
    return;
  }
  if (!fpFile || fpFile.size !== state.constants.brn_size) {
    state.stagedInstallReadback = null;
    return;
  }
  if (state.stagedInstallBuild) {
    try {
      const rb = await state.worker.call(
        "verify_brn_readback",
        {
          file: fpFile,
          expectedSha256Hex: state.stagedInstallBuild.output_brn_sha256_hex,
        },
        (fraction, label) => setProgress("backup", true, fraction, label),
      );
      state.sdPrepared = true;
      state.stagedInstallReadback = rb.readback;
    } catch {
      state.stagedInstallReadback = null;
    }
  }
}

async function handleVerifyAndSaveBackupFromSd() {
  if (!state.fwFile || !state.fwWitness) {
    $("btn-backup-retry-alt").hidden = true;
    $("btn-backup-help").hidden = true;
    showCallout(
      "backup-status",
      "warn",
      "Drop official Ver. 2.00 FPUPDATE.DAT in Step 1 first",
      "Your backup .zip embeds a verified emergency recovery firmware.brn built from official Ver. 2.00 FPUPDATE.DAT.",
      { showActions: false },
    );
    return;
  }
  if (!state.fsAccessAvailable) {
    $("btn-backup-retry-alt").hidden = true;
    $("btn-backup-help").hidden = true;
    showCallout(
      "backup-status",
      "warn",
      "Open in Chrome or Edge to read X5_BACKUP from your SD card",
      "If you already saved an x.5-backup-xhalf-*.zip archive, click 'Load existing .zip' above.",
      { showActions: false },
    );
    return;
  }

  try {
    const dirHandle = await pickSdDirectory("read");
    setProgress("backup", true, 0.01, "Reading X5_BACKUP from SD card…");
    const sdFiles = await collectSdBackupFiles(dirHandle, state.constants, (a, p) =>
      state.worker.call(a, p),
    );

    let zipSaveHandle = null;
    if (supportsSaveFilePicker()) {
      const today = new Date().toISOString().slice(0, 10).replace(/-/g, "");
      try {
        zipSaveHandle = await pickZipSaveHandle(`x.5-backup-xhalf-${today}.zip`);
      } catch (saveErr) {
        if (isUserPickerCancel(saveErr)) {
          setProgress("backup", false);
          return;
        }
        // User activation may expire after slow card scans; fall back to automatic download.
      }
    }

    const packed = await withCriticalOp(() =>
      state.worker.call(
        "verify_and_pack_backup",
        {
          ...sdFiles,
          fwFile: state.fwFile,
          zipSaveHandle,
        },
        (fraction, label) => setProgress("backup", true, fraction, label),
      ),
    );

    if (!packed.savedViaHandle && packed.zipBlob) {
      triggerBlobDownload(packed.zipBlob, packed.zipFilename);
    }

    await autoVerifySdArtifactsDuringBackup(dirHandle);
    setProgress("backup", false);

    await persistAndApplyCalibration(packed.calibration);
    const savedName = zipSaveHandle?.name || packed.zipFilename;
    presentVerifiedBackup(
      packed.manifestSummary,
      savedName,
      packed.savedViaHandle
        ? `Saved ${savedName} (${formatMegabytes(packed.zipSize)}).`
        : `Downloading ${savedName} (${formatMegabytes(packed.zipSize)}).`,
    );
  } catch (err) {
    setProgress("backup", false);
    if (isUserPickerCancel(err)) return;
    const friendly = recordError(err);
    $("btn-backup-retry-alt").hidden = friendly.code !== "E_BACKUP_MTD_MISMATCH";
    $("btn-backup-help").hidden = false;
    showCallout("backup-status", "err", friendly.title, friendly.body, { showActions: true });
    updateChrome();
  }
}

async function handleImportExistingBackupZip(file) {
  if (!file) return;
  $("backup-tech-wrap").hidden = true;
  try {
    const imported = await state.worker.call(
      "import_backup_zip",
      { file, calibrationOnly: false },
      (fraction, label) => setProgress("backup", true, fraction, label),
    );
    setProgress("backup", false);
    await persistAndApplyCalibration(imported.calibration);
    presentVerifiedBackup(
      imported.manifestSummary,
      `x.5-backup-xhalf-${imported.manifestSummary.short_fingerprint}.zip`,
      "All calibration files, flash partitions, firmware snapshot, and recovery firmware.brn verified.",
    );
  } catch (err) {
    setProgress("backup", false);
    const friendly = recordError(err);
    $("btn-backup-retry-alt").hidden = true;
    $("btn-backup-help").hidden = false;
    showCallout("backup-status", "err", friendly.title, friendly.body, { showActions: true });
    updateChrome();
  }
}

async function handleCommitInstallOnCamera() {
  if (!isUnlockAllowed()) {
    const blocker = getInstallBlocker();
    const hint = $("install-gate-hint");
    if (blocker) {
      if (hint) {
        hint.textContent = blocker.message;
        hint.className = "cta-hint is-err";
      }
      pulseAttention(blocker.targetEl, blocker.focusEl);
    }
    return;
  }

  $("install-post-steps").hidden = true;
  const connected = await ensureUsbConnected("install-final-status", () => {
    $("btn-cleanup-sd").hidden = true;
    $("btn-goto-ready").hidden = true;
    $("btn-install-help").hidden = false;
  });
  if (!connected) return;

  try {
    // `x5-core::evaluate_preflight_gates` enforces all eight gates G1..G8 (including sealed
    // `manifest_sha256`, G3 `.RAW` DNG round-trip receipt, G5 allowlist & untouched Stage-1 ISP,
    // G6 read-back SHA-256, G7 >= 80% battery & SD headroom, and G8 fresh boot) before emitting
    // the 5 volatile Path 2B EP0 commands.
    state.selectedMode = "tier2_2b";
    const decision = await state.worker.call("evaluate_and_plan_path_2b", {
      stock_witness: state.fwWitness,
      backup_manifest_json: state.backupSummary.manifest_json,
      tier0_receipt: state.tier0Receipt || null,
      bump_subversion: false,
      patched_build: state.stagedInstallBuild.receipt,
      sd_readback: state.stagedInstallReadback.receipt,
      battery_percent: state.constants.min_install_battery_percent,
      sd_free_headroom_bytes: state.constants.min_install_sd_headroom_bytes,
      fresh_boot_confirmed: !state.usbSessionTainted,
    });
    if (!decision.approved || !decision.poll_request) {
      state.lastGate = decision.failed_gate || "G6";
      state.lastGateOutcome = "fail";
      const gateErr = new Error(
        decision.error_message || "Blocked by a pre-install safety gate.",
      );
      gateErr.code = decision.error_code || "E_SD_READBACK_MISMATCH";
      throw gateErr;
    }

    state.lastGate = "G8";
    state.lastGateOutcome = "pass";
    await withCriticalOp(async () => {
      await state.usb.executePlan(
        { poll_request: decision.poll_request, steps: decision.steps },
        ({ fraction, stage }) => setProgress("install", true, fraction, stage),
      );
    });
    setProgress("install", false);

    state.installCompleted = true;
    state.lastErrorCode = "NONE";
    $("install-post-steps").hidden = false;
    $("btn-cleanup-sd").hidden = !state.fsAccessAvailable;
    $("btn-goto-ready").hidden = false;
    $("btn-install-help").hidden = true;
    showCallout(
      "install-final-status",
      "ok",
      "Camera unlocked — finish the update on your camera",
      "Follow these four steps in order:",
      { showActions: true },
    );
    updateChrome();
  } catch (err) {
    setProgress("install", false);
    const friendly = recordError(err);
    $("install-post-steps").hidden = true;
    $("btn-cleanup-sd").hidden = true;
    $("btn-goto-ready").hidden = true;
    $("btn-install-help").hidden = false;
    showCallout("install-final-status", "err", friendly.title, friendly.body, {
      showActions: true,
    });
    updateChrome();
  }
}

async function handleCleanupSdAfterInstall() {
  if (!state.fsAccessAvailable) return;
  try {
    const dirHandle = await pickSdDirectory("readwrite");
    invalidateStagedInstall();
    state.hdr3VerifiedSources = null;
    await withCriticalOp(async () => {
      await removeRootFilesCaseInsensitive(dirHandle, [
        "firmware.brn",
        "EnableTest.txt",
        "FPUPDATE.DAT",
      ]);
      await removeBackupStagingFolder(dirHandle);
    });
    $("install-post-steps").hidden = true;
    $("btn-cleanup-sd").hidden = true;
    $("btn-goto-ready").hidden = false;
    $("btn-install-help").hidden = true;
    showCallout(
      "install-final-status",
      "ok",
      "Temporary setup files removed",
      `Your photos were untouched. ${safeEjectInstruction(state.env.os_family)}`,
      { showActions: true },
    );
  } catch (err) {
    if (isUserPickerCancel(err)) return;
    const friendly = recordError(err);
    $("btn-install-help").hidden = false;
    showCallout("install-final-status", "err", friendly.title, friendly.body, {
      showActions: true,
    });
  }
}

// =============================================================================
// Optional Tool (a) — Try RAW in memory first (Tier-0 RAM-only trial)
// =============================================================================
async function runTrial({ enable, triggerCapture }) {
  if (state.isWindows || !state.webusbAvailable) return;
  $("btn-trial-clean-sd").hidden = true;
  const connected = await ensureUsbConnected("trial-status", () => {
    $("btn-trial-help").hidden = false;
  });
  if (!connected) return;

  state.usbSessionTainted = true;
  updateChrome();

  try {
    const plan = await state.worker.call("plan_tier0_usb", { enable, triggerCapture });
    await withCriticalOp(async () => {
      await state.usb.executePlan(plan, ({ fraction, stage }) =>
        setProgress("trial", true, fraction, stage),
      );
    });
    setProgress("trial", false);
    state.selectedMode = "tier0_a";
    state.lastErrorCode = "NONE";
    $("btn-trial-help").hidden = true;

    if (enable) {
      state.trialCompleted = true;
      showCallout(
        "trial-status",
        "ok",
        triggerCapture
          ? "Temporary RAW enabled and test photo captured"
          : "Temporary RAW enabled for this session",
        "Each shutter press saves paired .JPG and .RAW files (~2–3 seconds per shot). Zero flash changes were made — switching the camera off restores stock behavior.",
        { showActions: false },
      );
    } else {
      showCallout(
        "trial-status",
        "ok",
        "Temporary RAW turned off",
        "Your camera is back to standard JPEG-only capture.",
        { showActions: false },
      );
    }
    updateChrome();
  } catch (err) {
    setProgress("trial", false);
    const friendly = recordError(err);
    $("btn-trial-help").hidden = false;
    showCallout("trial-status", "err", friendly.title, friendly.body, { showActions: true });
  }
}

async function handleTrialOnlySdPrep({ cleanExisting = false } = {}) {
  if (!state.fsAccessAvailable) {
    try {
      const assets = await state.worker.call("get_sd_prep_assets");
      triggerBlobDownload(
        new Blob([assets.enableTestBytes], { type: "text/plain" }),
        assets.enableTestFilename,
      );
      $("btn-trial-clean-sd").hidden = true;
      $("btn-trial-help").hidden = true;
      showCallout(
        "trial-status",
        "warn",
        `Copy ${assets.enableTestFilename} to the top level of your SD card`,
        `Remove any old firmware.brn or FPUPDATE.DAT from the card, then ${safeEjectInstruction(state.env.os_family).toLowerCase()}`,
        { showActions: false },
      );
    } catch (err) {
      const friendly = recordError(err);
      $("btn-trial-clean-sd").hidden = true;
      $("btn-trial-help").hidden = false;
      showCallout("trial-status", "err", friendly.title, friendly.body, { showActions: true });
    }
    return;
  }

  let dirHandle = null;
  try {
    dirHandle =
      cleanExisting && state.pendingDirtyTrialSdHandle
        ? state.pendingDirtyTrialSdHandle
        : await pickSdDirectory("readwrite");
    if (cleanExisting) {
      invalidateStagedInstall();
    }
    await withCriticalOp(() =>
      prepareSdCard(dirHandle, (a, p) => state.worker.call(a, p), {
        removeStaleUpdateFiles: cleanExisting,
      }),
    );
    state.pendingDirtyTrialSdHandle = null;
    state.lastErrorCode = "NONE";
    $("btn-trial-clean-sd").hidden = true;
    $("btn-trial-help").hidden = true;
    showCallout(
      "trial-status",
      "ok",
      "Trial helper written to SD card",
      `${safeEjectInstruction(state.env.os_family)} Boot in Service Mode (see Step 2) and connect USB-C.`,
      { showActions: false },
    );
  } catch (err) {
    if (isUserPickerCancel(err)) return;
    const friendly = recordError(err);
    const isDirty = friendly.code === "E_SD_DIRTY_ROOT";
    state.pendingDirtyTrialSdHandle = isDirty ? dirHandle : null;
    $("btn-trial-clean-sd").hidden = !isDirty;
    $("btn-trial-help").hidden = false;
    showCallout("trial-status", "err", friendly.title, friendly.body, { showActions: true });
  }
}

async function handleVerifyTrialRaw(file, { statusId = "trial-status" } = {}) {
  if (!file) return;
  try {
    const res = await state.worker.call("verify_tier0_raw", { file });
    state.trialCompleted = true;
    state.tier0Receipt = res;
    state.selectedMode = "tier0_a";
    state.lastGate = "G3";
    state.lastGateOutcome = "pass";
    state.lastErrorCode = "NONE";
    if (statusId === "trial-status") {
      $("btn-trial-clean-sd").hidden = true;
      $("btn-trial-help").hidden = true;
    } else if (statusId === "install-final-status") {
      $("install-post-steps").hidden = true;
      $("btn-cleanup-sd").hidden = true;
      $("btn-goto-ready").hidden = true;
      $("btn-install-help").hidden = true;
    }
    showCallout(
      statusId,
      "ok",
      "X half .RAW capture verified",
      `Confirmed ${res.active_w.toLocaleString("en-US")} × ${res.active_h.toLocaleString("en-US")} uncompressed 12-bit Bayer capture (${formatMegabytes(res.raw_size)}).`,
      { showActions: false },
    );
    updateChrome();
  } catch (err) {
    const friendly = recordError(err);
    if (statusId === "trial-status") {
      $("btn-trial-clean-sd").hidden = true;
      $("btn-trial-help").hidden = false;
    } else if (statusId === "install-final-status") {
      $("install-post-steps").hidden = true;
      $("btn-cleanup-sd").hidden = true;
      $("btn-goto-ready").hidden = true;
      $("btn-install-help").hidden = false;
    }
    showCallout(statusId, "err", friendly.title, friendly.body, { showActions: true });
  }
}

// =============================================================================
// Optional Tool (c) — Restore factory Fujifilm Ver. 2.00 firmware
// =============================================================================
async function handleStageFactoryRestore() {
  if (!state.fwFile || !state.fwWitness) {
    showCallout(
      "restore-status",
      "warn",
      "Verify official Ver. 2.00 FPUPDATE.DAT in Step 1 first",
      "Drop your unmodified FPUPDATE.DAT in Step 1, then click again.",
      { showActions: false },
    );
    return;
  }
  if (!state.fsAccessAvailable) {
    showCallout(
      "restore-status",
      "warn",
      "Copy your official FPUPDATE.DAT to the SD card root",
      "Remove any firmware.brn or EnableTest.txt, place official FPUPDATE.DAT at the top level of your SD card, and click 'Verify FPUPDATE.DAT on SD…' to confirm every byte.",
      { showActions: false },
    );
    return;
  }

  try {
    state.selectedMode = "factory_restore";
    const dirHandle = await pickSdDirectory("readwrite");
    invalidateStagedInstall();
    await withCriticalOp(async () => {
      await removeRootFilesCaseInsensitive(dirHandle, [
        "firmware.brn",
        "FPUPDATE.DAT",
        "EnableTest.txt",
      ]);
      const entryNames = await listRootEntryNames(dirHandle);
      await state.worker.call("check_sd_root_clean", { entryNames });
      const targetFileHandle = await getOrCreateFileAtRelPath(
        dirHandle,
        state.constants.fpupdate_filename,
      );
      try {
        await state.worker.call(
          "stage_factory_restore",
          { file: state.fwFile, targetFileHandle },
          (fraction, label) => setProgress("restore", true, fraction, label),
        );
      } catch (err) {
        await removeEmptyRootFileIfPresent(dirHandle, state.constants.fpupdate_filename);
        throw err;
      }
    });
    setProgress("restore", false);
    state.lastGate = "G6";
    state.lastGateOutcome = "pass";
    state.lastErrorCode = "NONE";
    showCallout(
      "restore-status",
      "ok",
      "Original Fujifilm Ver. 2.00 FPUPDATE.DAT verified on SD card",
      `${safeEjectInstruction(state.env.os_family)} Hold PLAY (with STILL and FLASH OFF) while turning the camera on to restore factory firmware (statically verified pre-hardware). Note: L+RAW persists in UISETUPO.BIN (+0x11e); switch IMAGE SIZE to L/M/S before reverting or run SET UP → USER SETTING → RESET afterward to clear persisted L+RAW.`,
      { showActions: false },
    );
  } catch (err) {
    setProgress("restore", false);
    if (isUserPickerCancel(err)) return;
    const friendly = recordError(err);
    showCallout("restore-status", "err", friendly.title, friendly.body, { showActions: true });
  }
}

async function handleVerifyRestoreFileOnSd(file) {
  if (!file) return;
  try {
    state.selectedMode = "factory_restore";
    requireExactSdFilename(file, state.constants.fpupdate_filename);
    await state.worker.call(
      "verify_exact_readback",
      {
        file,
        expectedSize: state.constants.fpupdate_size,
        expectedSha256Hex: state.constants.stock_fpupdate_sha256,
      },
      (fraction, label) => setProgress("restore", true, fraction, label),
    );
    setProgress("restore", false);
    state.lastGate = "G6";
    state.lastGateOutcome = "pass";
    state.lastErrorCode = "NONE";
    showCallout(
      "restore-status",
      "ok",
      "Original Fujifilm Ver. 2.00 FPUPDATE.DAT verified",
      `Ensure no firmware.brn or EnableTest.txt is on the card. ${safeEjectInstruction(state.env.os_family)} Then hold PLAY while powering on.`,
      { showActions: false },
    );
  } catch (err) {
    setProgress("restore", false);
    const friendly = err?.customFriendly
      ? ((state.lastErrorCode = err.customFriendly.code), err.customFriendly)
      : recordError(err);
    showCallout("restore-status", "err", friendly.title, friendly.body, { showActions: true });
  }
}

// =============================================================================
// Optional Tool (d) — Emergency SD recovery (`firmware.brn`)
// =============================================================================
async function handleStageEmergencyRecovery() {
  if (!state.fwFile || !state.fwWitness) {
    showCallout(
      "recovery-status",
      "warn",
      "Verify official Ver. 2.00 FPUPDATE.DAT in Step 1 first",
      "x.5 builds recovery firmware.brn locally from your verified official Ver. 2.00 FPUPDATE.DAT.",
      { showActions: false },
    );
    return;
  }

  try {
    state.selectedMode = "isp_recovery";
    let dirHandle = null;
    let targetFileHandle = null;
    if (state.fsAccessAvailable) {
      dirHandle = await pickSdDirectory("readwrite");
      invalidateStagedInstall();
      await removeRootFilesCaseInsensitive(dirHandle, [
        "firmware.brn",
        "FPUPDATE.DAT",
        "EnableTest.txt",
      ]);
      const entryNames = await listRootEntryNames(dirHandle);
      await state.worker.call("check_sd_root_clean", { entryNames });
      targetFileHandle = await getOrCreateFileAtRelPath(
        dirHandle,
        state.constants.recovery_brn_filename,
      );
    }

    let res;
    try {
      res = await withCriticalOp(() =>
        state.worker.call(
          "stage_recovery_brn",
          { file: state.fwFile, targetFileHandle },
          (fraction, label) => setProgress("recovery", true, fraction, label),
        ),
      );
    } catch (err) {
      if (dirHandle && targetFileHandle) {
        await removeEmptyRootFileIfPresent(dirHandle, state.constants.recovery_brn_filename);
      }
      throw err;
    }
    setProgress("recovery", false);
    state.lastErrorCode = "NONE";

    if (res.mode === "direct_sd" && res.readback) {
      state.recoveryCardVerified = true;
      state.lastGate = "G6";
      state.lastGateOutcome = "pass";
      $("btn-verify-emergency-file").hidden = true;
      showCallout(
        "recovery-status",
        "ok",
        "Recovery firmware.brn written and verified byte-for-byte",
        `Confirm this SD card is FAT32 (32 GB or smaller, not exFAT). ${safeEjectInstruction(state.env.os_family)} Delete firmware.brn immediately after recovery.`,
        { showActions: false },
      );
    } else if (res.downloadBlob) {
      state.pendingEmergencyBuild = res.build;
      $("btn-verify-emergency-file").hidden = false;
      triggerBlobDownload(res.downloadBlob, state.constants.recovery_brn_filename);
      showCallout(
        "recovery-status",
        "warn",
        "Copy firmware.brn to a FAT32 SD card (≤ 32 GB), then verify",
        "Place firmware.brn at the top level of the card (named exactly firmware.brn), then click 'Verify firmware.brn on SD…' above.",
        { showActions: false },
      );
    }
    updateChrome();
  } catch (err) {
    setProgress("recovery", false);
    if (isUserPickerCancel(err)) return;
    const friendly = recordError(err);
    showCallout("recovery-status", "err", friendly.title, friendly.body, { showActions: true });
  }
}

async function handleVerifyEmergencyFile(file) {
  if (!file || !state.pendingEmergencyBuild) return;
  try {
    state.selectedMode = "isp_recovery";
    requireExactSdFilename(file, state.constants.recovery_brn_filename);
    await state.worker.call(
      "verify_brn_readback",
      {
        file,
        expectedSha256Hex: state.pendingEmergencyBuild.output_brn_sha256_hex,
      },
      (fraction, label) => setProgress("recovery", true, fraction, label),
    );
    setProgress("recovery", false);
    state.recoveryCardVerified = true;
    state.pendingEmergencyBuild = null;
    state.lastGate = "G6";
    state.lastGateOutcome = "pass";
    state.lastErrorCode = "NONE";
    $("btn-verify-emergency-file").hidden = true;
    showCallout(
      "recovery-status",
      "ok",
      "Recovery firmware.brn verified byte-for-byte",
      `${safeEjectInstruction(state.env.os_family)} Insert with a charged battery, turn on, leave untouched for 3–5 minutes, then delete firmware.brn.`,
      { showActions: false },
    );
    updateChrome();
  } catch (err) {
    setProgress("recovery", false);
    const friendly = err?.customFriendly
      ? ((state.lastErrorCode = err.customFriendly.code), err.customFriendly)
      : recordError(err);
    showCallout("recovery-status", "err", friendly.title, friendly.body, { showActions: true });
  }
}

async function collectHdr3SdEntries(dirHandle, manifestJson, isReadback) {
  const expected = await state.worker.call("expected_hdr3_restore_files", { manifestJson });
  const prefix = isReadback ? expected.verify_rel_dir : "X5_BACKUP/VFS";
  const entries = [];
  for (const item of expected.files) {
    const file = await getOptionalFileAtRelPath(dirHandle, `${prefix}/${item.rel_path}`);
    if (file) {
      entries.push({ vfsPath: item.vfs_path, file });
    }
  }
  return { expected, entries };
}

async function handlePrepareCalibrationOnSd() {
  if (!state.backupSummary?.manifest_json) {
    showCallout(
      "recovery-status",
      "warn",
      "Load your Step 2 backup .zip first",
      "Use 'Load existing .zip' in Step 2, then return here.",
      { showActions: false },
    );
    return;
  }
  if (!state.fsAccessAvailable) return;
  try {
    state.selectedMode = "isp_recovery";
    const manifestJson = state.backupSummary.manifest_json;
    const dirHandle = await pickSdDirectory("readwrite");
    const entryNames = await listRootEntryNames(dirHandle);
    await state.worker.call("check_sd_root_clean", { entryNames });
    const { entries } = await collectHdr3SdEntries(dirHandle, manifestJson, false);
    const verified = await state.worker.call(
      "hash_and_verify_hdr3_files",
      { manifestJson, entries, isReadback: false },
      (fraction, label) => setProgress("recovery", true, fraction, label),
    );
    await withCriticalOp(async () => {
      await resetHdr3VerifyFolder(dirHandle);
      await prepareSdCard(dirHandle, (a, p) => state.worker.call(a, p));
    });
    setProgress("recovery", false);
    state.hdr3VerifiedSources = {
      manifestJson,
      manifestSha256: verified.manifest_sha256,
      observed: verified.observed,
    };
    state.hdr3ReadbackPending = false;
    state.lastErrorCode = "NONE";
    showCallout(
      "recovery-status",
      "ok",
      `${verified.verified_files} calibration files verified on SD card`,
      `${safeEjectInstruction(state.env.os_family)} Insert the card into your camera, boot in Service Mode, connect USB-C, and click 'Restore factory calibration'.`,
      { showActions: false },
    );
    updateChrome();
  } catch (err) {
    setProgress("recovery", false);
    if (isUserPickerCancel(err)) return;
    state.hdr3VerifiedSources = null;
    const friendly = recordError(err);
    showCallout("recovery-status", "err", friendly.title, friendly.body, { showActions: true });
    updateChrome();
  }
}

async function handleRestoreCalibration() {
  if (state.isWindows || !state.webusbAvailable) return;
  if (!state.backupSummary?.manifest_json) {
    showCallout(
      "recovery-status",
      "warn",
      "Load your Step 2 backup .zip first",
      "Use 'Load existing .zip' in Step 2, then return here.",
      { showActions: false },
    );
    return;
  }
  if (
    !state.hdr3VerifiedSources ||
    state.hdr3VerifiedSources.manifestJson !== state.backupSummary.manifest_json
  ) {
    showCallout(
      "recovery-status",
      "warn",
      "Verify calibration files on your SD card first",
      "Click 'Verify calibration on SD…' so x.5 checks every X5_BACKUP/VFS file by SHA-256 before copying to the camera.",
      { showActions: false },
    );
    return;
  }
  const connected = await ensureUsbConnected("recovery-status");
  if (!connected) return;

  state.usbSessionTainted = true;
  updateChrome();
  try {
    state.selectedMode = "isp_recovery";
    const plan = await state.worker.call("plan_hdr3_restore_usb", {
      manifestJson: state.backupSummary.manifest_json,
      observedSdSources: state.hdr3VerifiedSources.observed,
    });
    await withCriticalOp(async () => {
      await state.usb.executePlan(plan, ({ fraction, stage }) =>
        setProgress("recovery", true, fraction, stage),
      );
    });
    setProgress("recovery", false);
    state.hdr3ReadbackPending = true;
    state.lastErrorCode = "NONE";
    showCallout(
      "recovery-status",
      "warn",
      "Calibration copied — verify read-back from SD card",
      "Power the camera off, unplug USB-C, insert the SD card into this computer, and click 'Verify restored calibration…' to confirm every file matched byte-for-byte.",
      { showActions: false },
    );
    updateChrome();
  } catch (err) {
    setProgress("recovery", false);
    const friendly = recordError(err);
    showCallout("recovery-status", "err", friendly.title, friendly.body, { showActions: true });
    updateChrome();
  }
}

async function handleVerifyCalibrationReadback() {
  if (!state.backupSummary?.manifest_json || !state.fsAccessAvailable) return;
  try {
    state.selectedMode = "isp_recovery";
    const manifestJson = state.backupSummary.manifest_json;
    const dirHandle = await pickSdDirectory("readwrite");
    const { entries } = await collectHdr3SdEntries(dirHandle, manifestJson, true);
    const verified = await state.worker.call(
      "hash_and_verify_hdr3_files",
      { manifestJson, entries, isReadback: true },
      (fraction, label) => setProgress("recovery", true, fraction, label),
    );
    await removeHdr3VerifyFolder(dirHandle);
    setProgress("recovery", false);
    state.hdr3ReadbackPending = false;
    state.hdr3VerifiedSources = null;
    state.lastErrorCode = "NONE";
    showCallout(
      "recovery-status",
      "ok",
      `${verified.verified_files} factory calibration files restored and verified`,
      `Every restored file matched your backup manifest byte-for-byte. Remove EnableTest.txt before normal shooting. ${safeEjectInstruction(state.env.os_family)}`,
      { showActions: false },
    );
    updateChrome();
  } catch (err) {
    setProgress("recovery", false);
    if (isUserPickerCancel(err)) return;
    const friendly = recordError(err);
    showCallout("recovery-status", "err", friendly.title, friendly.body, { showActions: true });
    updateChrome();
  }
}

// =============================================================================
// Optional Tool (b) — Offline Calibrated RAW -> Adobe DNG 1.4 Converter
// =============================================================================
function renderCalibrationBar() {
  const cal = state.calibration;
  const summary = $("cal-summary");
  const loadBtn = $("btn-load-cal");
  const forgetBtn = $("btn-forget-cal");
  const warpChk = $("chk-dng-warp");
  const hint = $("convert-drawer-hint");

  if (cal && cal.lsciqBytes) {
    const hasWarp = Boolean(cal.leniqBytes);
    if (cal.hasCalibratedLsc) {
      summary.textContent = hasWarp
        ? "Per-camera LSCIQ.BIN + LENIQ.BIN loaded locally"
        : "Per-camera LSCIQ.BIN lens shading loaded locally";
      hint.textContent = "Calibrated · works offline in any browser";
    } else {
      summary.textContent = "Camera calibration loaded · standard color profile";
      hint.textContent = "Works in any browser, including Safari, Firefox & Windows";
    }
    loadBtn.textContent = "Switch backup";
    forgetBtn.hidden = false;
    warpChk.disabled = !hasWarp;
    if (!hasWarp) warpChk.checked = false;
  } else {
    summary.textContent = "Standard X half color profile · add backup .zip for per-camera shading";
    hint.textContent = "Works in any browser, including Safari, Firefox & Windows";
    loadBtn.textContent = "Load backup .zip or calibration";
    forgetBtn.hidden = true;
    warpChk.checked = false;
    warpChk.disabled = true;
  }
}

async function handleCalibrationFileSelected(file) {
  if (!file) return;
  try {
    const lower = file.name.toLowerCase();
    if (lower.endsWith(".zip")) {
      const res = await state.worker.call(
        "import_backup_zip",
        { file, calibrationOnly: true },
        (fraction, label) => setProgress("dng", true, fraction, label),
      );
      setProgress("dng", false);
      await persistAndApplyCalibration(res.calibration);
      showCallout(
        "dng-status",
        "ok",
        "Per-camera calibration cached locally",
        "Applied automatically to every converted DNG in this browser, including offline.",
        { showActions: false },
      );
      return;
    }

    const parsed = await state.worker.call("inspect_calibration_file", { file });
    if (parsed.kind === "lsciq") {
      await persistAndApplyCalibration({
        cameraFingerprint: state.calibration?.cameraFingerprint || parsed.summary.sha256,
        hasCalibratedLsc: parsed.summary.has_calibrated_per_unit,
        lsciqBytes: parsed.bytes,
        leniqBytes: state.calibration?.leniqBytes || null,
        deftpxl0Bytes: state.calibration?.deftpxl0Bytes || null,
        deftpxl1Bytes: state.calibration?.deftpxl1Bytes || null,
        bpcapBytes: state.calibration?.bpcapBytes || null,
        manifestJson: state.calibration?.manifestJson || null,
      });
      showCallout(
        "dng-status",
        "ok",
        "Lens shading calibration (LSCIQ.BIN) loaded",
        "Cached locally for offline DNG conversion.",
        { showActions: false },
      );
    } else {
      if (!state.calibration?.lsciqBytes) {
        showCallout(
          "dng-status",
          "warn",
          "Load your backup .zip or LSCIQ.BIN first",
          "Add your backup .zip or LSCIQ.BIN first, then attach LENIQ.BIN for distortion metadata.",
          { showActions: false },
        );
        return;
      }
      await persistAndApplyCalibration({
        ...state.calibration,
        leniqBytes: parsed.bytes,
      });
      $("chk-dng-warp").checked = true;
      showCallout(
        "dng-status",
        "ok",
        "Lens distortion profile (LENIQ.BIN) loaded",
        "Non-destructive distortion metadata is enabled for your next conversion.",
        { showActions: false },
      );
    }
  } catch (err) {
    setProgress("dng", false);
    const friendly = recordError(err);
    showCallout("dng-status", "err", friendly.title, friendly.body, { showActions: true });
  }
}

async function handleForgetCalibration() {
  state.calibration = null;
  try {
    await clearAllCameraProfiles();
  } catch {
    // Ignore storage deletion failure.
  }
  renderCalibrationBar();
  updateChrome();
  showCallout(
    "dng-status",
    "ok",
    "Cached calibration removed",
    "Your saved backup .zip on disk was not changed.",
    { showActions: false },
  );
}

function addFilesToDngQueue(entries) {
  const byKey = new Map(state.dngQueue.map((item) => [item.key, item]));
  const incoming = new Map();

  for (const item of entries) {
    const file = item.file || item;
    const name = String(item.name || file.name || "");
    const ext = name.slice(name.lastIndexOf(".") + 1).toLowerCase();
    if (!["raw", "jpg", "jpeg", "dak"].includes(ext)) continue;
    const stem = stemOf(name);
    const key = item.groupKey || stem.toUpperCase();
    let bucket = incoming.get(key);
    if (!bucket) {
      bucket = { key, stem, rawFile: null, rawName: null, jpgFile: null, dakFile: null };
      incoming.set(key, bucket);
    }
    if (ext === "raw") {
      bucket.rawFile = file;
      bucket.rawName = name;
      bucket.stem = stem;
    } else if (ext === "jpg" || ext === "jpeg") {
      bucket.jpgFile = file;
    } else if (ext === "dak") {
      bucket.dakFile = file;
    }
  }

  let updated = 0;
  for (const [key, bucket] of incoming.entries()) {
    const existing = byKey.get(key);
    if (existing) {
      if (bucket.rawFile) {
        existing.rawFile = bucket.rawFile;
        existing.rawName = bucket.rawName;
        existing.status = "queued";
        existing.note = "";
        existing.dngBlob = null;
      }
      if (bucket.jpgFile) existing.jpgFile = bucket.jpgFile;
      if (bucket.dakFile) existing.dakFile = bucket.dakFile;
      updated += 1;
    } else if (bucket.rawFile) {
      byKey.set(key, {
        key,
        stem: bucket.stem,
        rawName: bucket.rawName,
        dngName: `${bucket.stem}.DNG`,
        rawFile: bucket.rawFile,
        jpgFile: bucket.jpgFile,
        dakFile: bucket.dakFile,
        status: "queued",
        note: "",
        dngBlob: null,
      });
      updated += 1;
    }
  }

  state.dngQueue = Array.from(byKey.values()).sort((a, b) =>
    a.rawName.localeCompare(b.rawName, "en", { numeric: true }),
  );
  renderDngQueue();

  if (updated === 0) {
    showCallout(
      "dng-status",
      "warn",
      "No .RAW files found",
      "Select one or more DSCFxxxx.RAW captures (plus optional matching .JPG and .DAK files).",
      { showActions: false },
    );
  } else {
    $("dng-status").hidden = true;
  }
}

function renderDngQueue() {
  const wrap = $("dng-queue-wrap");
  const list = $("dng-queue-list");
  const count = state.dngQueue.length;
  wrap.hidden = count === 0;
  $("btn-clear-dng").hidden = count === 0 || state.dngRunning;
  $("btn-convert-all").disabled = count === 0 || state.dngRunning;
  $("btn-convert-all").textContent =
    count <= 1 ? "Convert to DNG" : `Convert ${count} photos`;

  if (count === 0) {
    list.replaceChildren();
    return;
  }

  const doneCount = state.dngQueue.filter((q) => q.status === "done").length;
  const skippedCount = state.dngQueue.filter((q) => q.status === "skipped").length;
  $("dng-queue-summary").textContent =
    doneCount > 0 || skippedCount > 0
      ? `${doneCount} done${skippedCount ? ` · ${skippedCount} skipped` : ""} / ${count}`
      : `${count} ${count === 1 ? "photo" : "photos"}`;

  const frag = document.createDocumentFragment();
  for (const item of state.dngQueue) {
    const li = document.createElement("li");
    li.className = "queue-row";

    const main = document.createElement("div");
    main.className = "queue-main";

    const name = document.createElement("span");
    name.className = "queue-name";
    name.textContent = `${item.rawName} → ${item.dngName}`;
    main.appendChild(name);

    const sub = document.createElement("span");
    sub.className = "queue-sub";
    const meta = [formatMegabytes(item.rawFile.size)];
    if (item.jpgFile) meta.push("EXIF paired");
    if (item.dakFile) meta.push("dark frame paired");
    if (item.note) meta.push(item.note);
    sub.textContent = meta.join(" · ");
    main.appendChild(sub);

    const right = document.createElement("div");
    right.className = "queue-right";

    const tag = document.createElement("span");
    if (item.status === "done") {
      tag.className = "tag tag-ok";
      tag.textContent = "Verified";
    } else if (item.status === "working") {
      tag.className = "tag tag-warn";
      tag.textContent = "Converting…";
    } else if (item.status === "skipped") {
      tag.className = "tag";
      tag.textContent = "Skipped";
    } else if (item.status === "error") {
      tag.className = "tag tag-err";
      tag.textContent = "Failed";
    } else {
      tag.className = "tag";
      tag.textContent = "Ready";
    }
    right.appendChild(tag);

    if (item.dngBlob) {
      const dl = document.createElement("button");
      dl.type = "button";
      dl.className = "btn btn-sm";
      dl.textContent = "Save .DNG";
      dl.addEventListener("click", () => triggerBlobDownload(item.dngBlob, item.dngName));
      right.appendChild(dl);
    }

    li.append(main, right);
    frag.appendChild(li);
  }
  list.replaceChildren(frag);
}

async function handlePickDngOutDir() {
  if (!state.fsAccessAvailable) return;
  try {
    state.dngOutDirHandle = await pickSdDirectory("readwrite");
    const lbl = $("dng-outdir-label");
    lbl.textContent = "Saving to chosen folder";
    lbl.hidden = false;
  } catch (err) {
    if (!isUserPickerCancel(err)) {
      const friendly = recordError(err);
      showCallout("dng-status", "err", friendly.title, friendly.body, { showActions: true });
    }
  }
}

async function runDngBatchConversion() {
  if (state.dngRunning || state.dngQueue.length === 0) return;

  state.dngRunning = true;
  state.dngCancelRequested = false;
  $("btn-cancel-dng").hidden = state.dngQueue.length <= 1;
  $("dng-status").hidden = true;
  renderDngQueue();

  const skipExisting = $("chk-dng-skip-existing").checked;
  const subtractDak = $("chk-dng-dak").checked;
  const embedWarp = $("chk-dng-warp").checked && Boolean(state.calibration?.leniqBytes);
  const total = state.dngQueue.length;
  let converted = 0;
  let skipped = 0;
  let failed = 0;

  try {
    for (let i = 0; i < total; i += 1) {
      if (state.dngCancelRequested) break;
      const item = state.dngQueue[i];

      if (
        state.dngOutDirHandle &&
        skipExisting &&
        (await fileExistsInDirectory(state.dngOutDirHandle, item.dngName))
      ) {
        item.status = "skipped";
        item.note = "already exists";
        skipped += 1;
        setProgress("dng", true, (i + 1) / total, `Skipped ${item.dngName}`);
        renderDngQueue();
        continue;
      }

      item.status = "working";
      item.note = "";
      item.dngBlob = null;
      renderDngQueue();

      try {
        const res = await state.worker.call(
          "convert_raw_to_dng",
          {
            rawFile: item.rawFile,
            rawName: item.rawName,
            dakFile: subtractDak ? item.dakFile : null,
            jpgFile: item.jpgFile,
            lsciqBytes: state.calibration?.lsciqBytes || null,
            leniqBytes: embedWarp ? state.calibration?.leniqBytes : null,
            subtractDak,
            embedWarp,
          },
          (subFrac) =>
            setProgress(
              "dng",
              true,
              (i + subFrac) / total,
              `Converting ${i + 1} of ${total} (${item.rawName})…`,
            ),
        );

        const s = res.summary;
        const lscNote = s.lsc_table_applied
          ? `per-camera LSC (${s.lsc_table_applied})`
          : "neutral LSC";

        if (state.dngOutDirHandle) {
          await writeDngToDirectory(state.dngOutDirHandle, item.dngName, res.dngBytes);
          item.dngBlob = null;
          item.note = `${s.active_width}×${s.active_height} · ${lscNote}`;
        } else {
          const blob = new Blob([res.dngBytes], { type: "image/x-adobe-dng" });
          triggerBlobDownload(blob, item.dngName);
          item.dngBlob = total <= 8 ? blob : null;
          item.note = `${s.active_width}×${s.active_height} · ${lscNote}`;
        }
        item.status = "done";
        converted += 1;
      } catch (err) {
        const friendly = recordError(err);
        item.status = "error";
        item.note = friendly.title;
        failed += 1;
      }
      renderDngQueue();
    }
  } finally {
    state.dngRunning = false;
    $("btn-cancel-dng").hidden = true;
    setProgress("dng", false);
    renderDngQueue();
  }

  if (failed === 0 && !state.dngCancelRequested) {
    state.lastErrorCode = "NONE";
    showCallout(
      "dng-status",
      "ok",
      converted === 1
        ? "1 photo converted to Adobe DNG 1.4"
        : `${converted} photos converted to Adobe DNG 1.4${skipped ? ` (${skipped} skipped)` : ""}`,
      state.calibration?.hasCalibratedLsc
        ? "Verified losslessly with your camera's non-destructive lens profile."
        : "Verified losslessly and ready for Lightroom, Capture One, Apple Photos, or Darktable.",
      { showActions: false },
    );
  } else if (state.dngCancelRequested) {
    showCallout(
      "dng-status",
      "warn",
      "Conversion stopped",
      `Converted ${converted} of ${total} before stopping.`,
      { showActions: false },
    );
  } else {
    showCallout(
      "dng-status",
      "err",
      `${converted} converted · ${failed} could not be converted`,
      "Check the items marked Failed below. Your original .RAW files were untouched.",
      { showActions: true },
    );
  }
}

// =============================================================================
// Windows banner & privacy-first Feedback modal (SPEC.md §8.3.2, §8.6)
// =============================================================================
let currentDiagBundle = null;
let windowsDiagBundle = null;

async function configureWindowsBanner() {
  const banner = $("windows-banner");
  if (!banner) return;
  try {
    windowsDiagBundle = await state.worker.call(
      "build_diagnostics",
      buildDiagInput({ category: "windows-support", include_diagnostics: true }),
    );
    $("btn-windows-request-github").href = windowsDiagBundle.github_issue_url;
    const fb = $("btn-windows-fallback");
    if (windowsDiagBundle.fallback_url) {
      fb.textContent =
        windowsDiagBundle.fallback_kind === "mailto" ? "Request by email" : "Request without GitHub";
      fb.href = windowsDiagBundle.fallback_url;
      fb.hidden = false;
    } else {
      fb.hidden = true;
    }
  } catch {
    // Static pre-filled windows-support.yml href remains in place.
  }
  banner.hidden = false;
}

async function refreshHelpDialogPreview() {
  const category = $("help-category-select").value;
  const includeDiag = $("chk-include-diag").checked;
  $("help-copy-feedback").textContent = "";

  currentDiagBundle = await state.worker.call(
    "build_diagnostics",
    buildDiagInput({ category, include_diagnostics: includeDiag }),
  );

  const hasPreview =
    includeDiag || (category === "firmware-support" && Boolean(state.unsupportedReport));
  $("help-preview").textContent = hasPreview
    ? currentDiagBundle.preview_text
    : "No diagnostics attached — opens a blank issue form.";
  $("btn-copy-diag").disabled = !hasPreview;
  $("btn-github-diag").href = currentDiagBundle.github_issue_url;

  const fallbackBtn = $("btn-fallback-diag");
  if (currentDiagBundle.fallback_url) {
    fallbackBtn.textContent =
      currentDiagBundle.fallback_kind === "mailto" ? "Send by email" : "Send without GitHub";
    fallbackBtn.href = currentDiagBundle.fallback_url;
    fallbackBtn.hidden = false;
  } else {
    fallbackBtn.hidden = true;
  }
}

async function openHelpDialog(preferredCategory = null) {
  $("help-copy-feedback").textContent = "";
  const offlineNote = $("help-offline-note");
  if (offlineNote) {
    offlineNote.hidden = typeof navigator === "undefined" || navigator.onLine !== false;
  }
  const category =
    preferredCategory ||
    (state.lastErrorCode === "E_FW_UNSUPPORTED_VERSION"
      ? "firmware-support"
      : state.isWindows
        ? "windows-support"
        : "bug-report");
  $("help-category-select").value = category;
  await refreshHelpDialogPreview();
  const dialog = $("help-dialog");
  if (typeof dialog.showModal === "function") {
    if (!dialog.open) dialog.showModal();
  } else {
    dialog.setAttribute("open", "");
  }
}

function closeHelpDialog() {
  const dialog = $("help-dialog");
  if (typeof dialog.close === "function" && dialog.open) {
    dialog.close();
  } else {
    dialog.removeAttribute("open");
  }
}

// =============================================================================
// Event wiring & startup
// =============================================================================
function bindUiEvents() {
  // Top-level mode tabs
  for (const v of VIEWS) {
    $(`view-tab-${v}`)?.addEventListener("click", () => selectView(v));
  }
  $("link-changelog")?.addEventListener("click", (e) => {
    e.preventDefault();
    selectView("changelog");
  });
  $("btn-step-ready-tools")?.addEventListener("click", () => selectView("tools"));

  // 3-step rail & continuation buttons
  for (const s of STEPS) {
    $(`tab-${s}`).addEventListener("click", () => selectStep(s, { focus: true }));
  }
  for (const btn of document.querySelectorAll("[data-goto]")) {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-goto");
      if (btn.id === "btn-step-prepare-next" && !(state.fwWitness && isSdStagedAndVerified())) {
        const hint = $("prepare-next-hint");
        if (!state.fwWitness) {
          if (hint) {
            hint.textContent = "Step 1: Select your stock Ver. 2.00 firmware file above.";
            hint.className = "step-next-hint is-err";
          }
          pulseAttention($("fw-dropzone"), $("btn-pick-fw"));
        } else {
          if (hint) {
            hint.textContent = "Stock v2.00 verified — click Select SD Card & Write above to continue.";
            hint.className = "step-next-hint is-err";
          }
          pulseAttention($("btn-prep-sd"), $("btn-prep-sd"));
        }
        return;
      }
      selectStep(target, { focus: true });
    });
  }

  // Quiet single-open accordion behavior for secondary tool drawers
  for (const name of DRAWERS) {
    const el = $(`drawer-${name}`);
    el.addEventListener("toggle", () => {
      if (el.open) {
        for (const other of DRAWERS) {
          if (other !== name) {
            const otherEl = $(`drawer-${other}`);
            if (otherEl && otherEl.open) otherEl.open = false;
          }
        }
        state.activeDrawer = name;
      } else if (state.activeDrawer === name) {
        state.activeDrawer = null;
      }
      updateChrome();
    });
  }

  // Direct drawer openers (Step 3, Step 2 inline G3 helper, Windows & Safari/Firefox banners)
  $("btn-ready-open-convert")?.addEventListener("click", () => openDrawer("convert"));
  $("btn-ready-open-restore").addEventListener("click", () => openDrawer("restore"));
  $("btn-windows-dng").addEventListener("click", () => openDrawer("convert"));
  $("btn-banner-dng").addEventListener("click", () => openDrawer("convert"));
  $("btn-open-trial-inline").addEventListener("click", () => openDrawer("trial"));

  // Step 1 — Firmware & SD preparation
  $("btn-pick-fw").addEventListener("click", () => {
    $("input-fw-file").value = "";
    $("input-fw-file").click();
  });
  $("input-fw-file").addEventListener("change", (e) => {
    handleFirmwareFileSelected(e.target.files?.[0]);
  });
  wireDropzone($("fw-dropzone"), (files) => handleFirmwareFileSelected(files[0]));

  $("btn-copy-fw-report").addEventListener("click", async () => {
    const text = state.unsupportedDiag?.preview_text;
    if (!text) return;
    const ok = await copyTextToClipboard(text);
    if (ok) {
      $("btn-copy-fw-report").textContent = "Copied";
      setTimeout(() => {
        $("btn-copy-fw-report").textContent = "Copy report";
      }, 2200);
    }
  });

  $("btn-prep-sd").addEventListener("click", () => handlePrepareSdClick({ cleanExisting: false }));
  $("btn-reverify-sd").addEventListener("click", () => handleReverifySdClick());
  $("btn-prep-sd-clean").addEventListener("click", () =>
    handlePrepareSdClick({ cleanExisting: true }),
  );
  $("btn-download-prep").addEventListener("click", () => handleManualDownloadPrep());
  $("btn-verify-staged-fw").addEventListener("click", () => {
    $("input-staged-readback").value = "";
    $("input-staged-readback").click();
  });
  $("input-staged-readback").addEventListener("change", (e) => {
    handleManualStagedReadback(e.target.files?.[0]);
  });

  // Step 2 — Mandatory backup, inline gate recovery, checkboxes & Path 2B unlock
  $("btn-backup-run").addEventListener("click", () =>
    runCameraBackupDump({ useLinux5Fallback: false }),
  );
  $("btn-backup-retry-alt").addEventListener("click", () =>
    runCameraBackupDump({ useLinux5Fallback: true }),
  );
  $("btn-backup-verify-sd").addEventListener("click", () => handleVerifyAndSaveBackupFromSd());
  $("btn-backup-load-zip").addEventListener("click", () => {
    $("input-backup-zip").value = "";
    $("input-backup-zip").click();
  });
  $("input-backup-zip").addEventListener("change", (e) => {
    handleImportExistingBackupZip(e.target.files?.[0]);
  });

  $("btn-restage-sd").addEventListener("click", () => handleRestageSdInStep2());
  $("btn-verify-gate-raw").addEventListener("click", () => {
    $("input-gate-raw").value = "";
    $("input-gate-raw").click();
  });
  $("input-gate-raw").addEventListener("change", (e) => {
    handleVerifyTrialRaw(e.target.files?.[0], { statusId: "install-final-status" });
  });

  $("chk-model-version").addEventListener("change", () => updateChrome());
  $("chk-battery-ready").addEventListener("change", () => updateChrome());
  $("btn-run-install").addEventListener("click", () => handleCommitInstallOnCamera());
  $("btn-cleanup-sd").addEventListener("click", () => handleCleanupSdAfterInstall());
  $("btn-goto-ready").addEventListener("click", () => selectStep("ready"));

  // Optional (a) — Try RAW in memory first
  $("btn-trial-enable").addEventListener("click", () =>
    runTrial({ enable: true, triggerCapture: false }),
  );
  $("btn-trial-snap").addEventListener("click", () =>
    runTrial({ enable: true, triggerCapture: true }),
  );
  $("btn-trial-disable").addEventListener("click", () =>
    runTrial({ enable: false, triggerCapture: false }),
  );
  $("btn-trial-prep-sd").addEventListener("click", () =>
    handleTrialOnlySdPrep({ cleanExisting: false }),
  );
  $("btn-trial-clean-sd").addEventListener("click", () =>
    handleTrialOnlySdPrep({ cleanExisting: true }),
  );
  $("btn-pick-trial-raw").addEventListener("click", () => {
    $("input-trial-raw").value = "";
    $("input-trial-raw").click();
  });
  $("input-trial-raw").addEventListener("change", (e) => {
    handleVerifyTrialRaw(e.target.files?.[0], { statusId: "trial-status" });
  });

  // Optional (b) — Offline RAW -> DNG converter
  $("btn-load-cal").addEventListener("click", () => {
    $("input-cal-file").value = "";
    $("input-cal-file").click();
  });
  $("input-cal-file").addEventListener("change", (e) => {
    handleCalibrationFileSelected(e.target.files?.[0]);
  });
  $("btn-forget-cal").addEventListener("click", () => handleForgetCalibration());

  $("btn-pick-raw-files").addEventListener("click", () => {
    $("input-raw-files").value = "";
    $("input-raw-files").click();
  });
  $("input-raw-files").addEventListener("change", (e) => {
    const files = e.target.files;
    if (files && files.length > 0) addFilesToDngQueue(Array.from(files));
  });
  wireDropzone($("dng-dropzone"), (files) => addFilesToDngQueue(files));

  $("btn-pick-raw-sd").addEventListener("click", async () => {
    if (!state.fsAccessAvailable) return;
    try {
      const dir = await pickSdDirectory("read");
      const found = await scanPhotoDirectoryReadOnly(dir);
      addFilesToDngQueue(found);
    } catch (err) {
      if (!isUserPickerCancel(err)) {
        const friendly = recordError(err);
        showCallout("dng-status", "err", friendly.title, friendly.body, { showActions: true });
      }
    }
  });
  $("btn-pick-dng-outdir").addEventListener("click", () => handlePickDngOutDir());
  $("btn-convert-all").addEventListener("click", () => runDngBatchConversion());
  $("btn-cancel-dng").addEventListener("click", () => {
    state.dngCancelRequested = true;
  });
  $("btn-clear-dng").addEventListener("click", () => {
    if (state.dngRunning) return;
    state.dngQueue = [];
    $("dng-status").hidden = true;
    renderDngQueue();
  });

  // Optional (c) — Restore factory firmware
  $("btn-stage-restore").addEventListener("click", () => handleStageFactoryRestore());
  $("btn-verify-restore-file").addEventListener("click", () => {
    $("input-restore-readback").value = "";
    $("input-restore-readback").click();
  });
  $("input-restore-readback").addEventListener("change", (e) => {
    handleVerifyRestoreFileOnSd(e.target.files?.[0]);
  });

  // Optional (d) — Emergency SD recovery (`firmware.brn`)
  $("btn-stage-emergency").addEventListener("click", () => handleStageEmergencyRecovery());
  $("btn-verify-emergency-file").addEventListener("click", () => {
    $("input-emergency-readback").value = "";
    $("input-emergency-readback").click();
  });
  $("input-emergency-readback").addEventListener("change", (e) => {
    handleVerifyEmergencyFile(e.target.files?.[0]);
  });
  $("btn-prepare-calibration")?.addEventListener("click", () => handlePrepareCalibrationOnSd());
  $("btn-restore-calibration").addEventListener("click", () => handleRestoreCalibration());
  $("btn-verify-calibration-readback")?.addEventListener("click", () =>
    handleVerifyCalibrationReadback(),
  );

  // Future directions -> Feedback modal (general-feedback)
  $("btn-future-suggest").addEventListener("click", () => openHelpDialog("general-feedback"));

  // Feedback & diagnostics entry points
  for (const id of [
    "btn-open-help",
    "btn-footer-help",
    "btn-global-error-help",
    "btn-fw-err-help",
    "btn-sd-prep-help",
    "btn-backup-help",
    "btn-install-help",
    "btn-trial-help",
    "btn-dng-help",
    "btn-restore-help",
    "btn-recovery-help",
  ]) {
    $(id)?.addEventListener("click", () => openHelpDialog());
  }

  $("btn-windows-copy-diag").addEventListener("click", async () => {
    const bundle =
      windowsDiagBundle ||
      (await state.worker.call(
        "build_diagnostics",
        buildDiagInput({ category: "windows-support", include_diagnostics: true }),
      ));
    const ok = await copyTextToClipboard(bundle.preview_text || "");
    const note = $("windows-banner-note");
    note.textContent = ok
      ? "Copied non-personal Windows diagnostics to clipboard."
      : "Clipboard unavailable — open Feedback above to copy the summary.";
    note.hidden = false;
  });

  $("btn-banner-copy-link").addEventListener("click", async () => {
    const cleanUrl = `${window.location.origin}${window.location.pathname}`;
    const ok = await copyTextToClipboard(cleanUrl);
    if (ok) {
      $("btn-banner-copy-link").textContent = "Copied";
      setTimeout(() => {
        $("btn-banner-copy-link").textContent = "Copy link";
      }, 2200);
    }
  });

  $("btn-close-help").addEventListener("click", () => closeHelpDialog());
  $("help-dialog").addEventListener("click", (e) => {
    if (e.target === $("help-dialog")) closeHelpDialog();
  });
  $("help-category-select").addEventListener("change", () => refreshHelpDialogPreview());
  $("chk-include-diag").addEventListener("change", () => refreshHelpDialogPreview());
  $("btn-copy-diag").addEventListener("click", async () => {
    if (!currentDiagBundle?.preview_text) return;
    const ok = await copyTextToClipboard(currentDiagBundle.preview_text);
    $("help-copy-feedback").textContent = ok
      ? "Copied to clipboard."
      : "Clipboard unavailable — select and copy the text above.";
  });

  // Safe user-initiated Service Worker rotation (never mid-USB/SD/DNG operation)
  $("btn-sw-update").addEventListener("click", () => {
    if (state.criticalOpActive || state.dngRunning || !state.waitingSw) return;
    navigator.serviceWorker.addEventListener(
      "controllerchange",
      () => window.location.reload(),
      { once: true },
    );
    state.waitingSw.postMessage({ type: "SKIP_WAITING" });
  });

  // PWA install prompt & offline indicator
  window.addEventListener("beforeinstallprompt", (event) => {
    event.preventDefault();
    state.deferredInstallPrompt = event;
    $("btn-install-pwa").hidden = false;
  });
  $("btn-install-pwa").addEventListener("click", async () => {
    const ev = state.deferredInstallPrompt;
    if (!ev) return;
    state.deferredInstallPrompt = null;
    $("btn-install-pwa").hidden = true;
    await ev.prompt();
  });
  window.addEventListener("appinstalled", () => {
    state.deferredInstallPrompt = null;
    $("btn-install-pwa").hidden = true;
  });
  window.addEventListener("online", () => updateOfflinePill());
  window.addEventListener("offline", () => updateOfflinePill());

  // Guard active USB/SD operations against accidental tab close
  window.addEventListener("beforeunload", (event) => {
    if (state.criticalOpActive) {
      event.preventDefault();
      event.returnValue = "";
    }
  });

  window.addEventListener("hashchange", () => {
    const h = window.location.hash.replace(/^#/, "");
    if (h === "changelog" || h === "tools" || h === "setup") {
      selectView(h, { updateHash: false });
    } else if (h) {
      selectStep(h, { updateHash: false });
    }
  });
}

async function registerServiceWorker() {
  if (
    typeof window === "undefined" ||
    !window.isSecureContext ||
    !("serviceWorker" in navigator)
  ) {
    return;
  }
  try {
    const reg = await navigator.serviceWorker.register("./sw.js", { scope: "./" });
    const surfaceWaiting = (sw) => {
      if (!sw) return;
      state.waitingSw = sw;
      $("btn-sw-update").hidden = false;
    };
    if (reg.waiting && reg.active) {
      surfaceWaiting(reg.waiting);
    }
    reg.addEventListener("updatefound", () => {
      const installing = reg.installing;
      if (!installing) return;
      installing.addEventListener("statechange", () => {
        // Check reg.active (not navigator.serviceWorker.controller) so first install
        // after navigating from the parent /camera/ SW scope does not flag an update.
        if (installing.state === "installed" && reg.active) {
          surfaceWaiting(installing);
        }
      });
    });
    updateOfflinePill();
  } catch {
    // Continue cleanly online if Service Worker registration is restricted.
  }
}

// --- Safe DOM-only Markdown renderer for changelogs/fujifilm-x-half.md ---
function mdEl(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function appendMarkdownInline(parent, text) {
  const tokenRe = /(`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\([^)]+\))/g;
  let last = 0;
  let m;
  while ((m = tokenRe.exec(text)) !== null) {
    if (m.index > last) {
      parent.appendChild(document.createTextNode(text.slice(last, m.index)));
    }
    const tok = m[0];
    if (tok.startsWith("`")) {
      parent.appendChild(mdEl("code", "", tok.slice(1, -1)));
    } else if (tok.startsWith("**")) {
      const strong = mdEl("strong");
      appendMarkdownInline(strong, tok.slice(2, -2));
      parent.appendChild(strong);
    } else {
      const lm = /^\[([^\]]+)\]\(([^)]+)\)$/.exec(tok);
      if (lm && (lm[2].startsWith("https://") || lm[2].startsWith("./") || lm[2].startsWith("../"))) {
        const a = mdEl("a");
        appendMarkdownInline(a, lm[1]);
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

function splitMarkdownTableRow(line) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((c) => c.trim());
}

function renderMarkdown(container, md) {
  if (!container || typeof md !== "string") return;
  container.replaceChildren();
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
      const h = mdEl(`h${hm[1].length}`);
      appendMarkdownInline(h, hm[2]);
      container.appendChild(h);
      i++;
      continue;
    }
    if (line.trim().startsWith("|") && i + 1 < lines.length && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1])) {
      const headers = splitMarkdownTableRow(line);
      const aligns = splitMarkdownTableRow(lines[i + 1]).map((c) => c.endsWith(":") && !c.startsWith(":"));
      i += 2;
      const wrap = mdEl("div", "table-wrap");
      const table = mdEl("table");
      const thead = mdEl("thead");
      const htr = mdEl("tr");
      headers.forEach((ht, idx) => {
        const th = mdEl("th", aligns[idx] ? "num" : "");
        appendMarkdownInline(th, ht);
        htr.appendChild(th);
      });
      thead.appendChild(htr);
      table.appendChild(thead);
      const tbody = mdEl("tbody");
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        const cells = splitMarkdownTableRow(lines[i]);
        const tr = mdEl("tr");
        cells.forEach((ct, idx) => {
          const td = mdEl("td", aligns[idx] ? "num" : "");
          appendMarkdownInline(td, ct);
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
      const ul = mdEl("ul");
      let lastLi = null;
      while (i < lines.length && /^\s*-\s+/.test(lines[i])) {
        const sub = /^ {2,}-\s+(.*)$/.exec(lines[i]);
        if (sub && lastLi) {
          let subUl = lastLi.querySelector(":scope > ul");
          if (!subUl) {
            subUl = mdEl("ul");
            lastLi.appendChild(subUl);
          }
          const sli = mdEl("li");
          appendMarkdownInline(sli, sub[1]);
          subUl.appendChild(sli);
        } else {
          const li = mdEl("li");
          appendMarkdownInline(li, lines[i].replace(/^\s*-\s+/, ""));
          ul.appendChild(li);
          lastLi = li;
        }
        i++;
      }
      container.appendChild(ul);
      continue;
    }
    if (/^\d+\.\s+/.test(line)) {
      const ol = mdEl("ol");
      while (i < lines.length && /^\d+\.\s+/.test(lines[i])) {
        const li = mdEl("li");
        appendMarkdownInline(li, lines[i].replace(/^\d+\.\s+/, ""));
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
    const p = mdEl("p");
    appendMarkdownInline(p, pLines.join(" "));
    container.appendChild(p);
  }
}

async function boot() {
  $("link-footer-repo").href = SITE_CONFIG.cliUrl;
  $("link-footer-changelog").href = SITE_CONFIG.changelogUrl;
  $("link-changelog-github").href = SITE_CONFIG.changelogUrl;
  $("link-footer-license").href = SITE_CONFIG.licenseUrl;
  $("link-footer-fuji").href = SITE_CONFIG.fujifilmFirmwareUrl;
  $("link-fuji-fw").href = SITE_CONFIG.fujifilmFirmwareUrl;
  $("link-banner-cli").href = SITE_CONFIG.repoUrl;
  $("link-windows-issues").href = SITE_CONFIG.windowsTrackingUrl;

  const commitSuffix =
    SITE_CONFIG.gitCommit && SITE_CONFIG.gitCommit !== "dev" ? ` · ${SITE_CONFIG.gitCommit}` : "";
  const displayVer = SITE_CONFIG.appVersion.startsWith("v")
    ? SITE_CONFIG.appVersion
    : `v${SITE_CONFIG.appVersion}`;
  $("footer-version").textContent = `x.5 ${displayVer}${commitSuffix}`;

  applyReadyModeConfig();
  initBootWireframes();
  bindUiEvents();
  $("btn-ready-remove-fw")?.addEventListener("click", handleRemoveFpupdateFromSd);
  registerServiceWorker();

  try {
    state.worker = new WasmWorkerClient(new URL("./worker.js", import.meta.url));
    const init = await state.worker.call("init");
    state.constants = init.constants;
    state.registry = init.registry;
    renderMarkdown($("changelog-body"), init.changelog);

    if (Array.isArray(init.registry) && init.registry.length > 0) {
      const supported = init.registry.map((r) => `Ver. ${r.fuji_display_version}`).join(", ");
      $("hero-supported-fw").textContent = `X half ${supported}`;
    }

    state.usb = new CameraUsbController({
      usbSpec: init.constants.usb,
      parseGDbg: (bytes) => state.worker.call("parse_g_dbg", { bytes }),
      onStateChange: (connected, info) => {
        if (!connected) {
          state.usbSessionTainted = false;
        }
        updateUsbPill(connected, info);
        updateChrome();
      },
    });

    await detectEnvironment();

    // Restore cached per-camera calibration from IndexedDB for instant offline DNG conversion.
    try {
      const profiles = await listCameraProfiles();
      if (profiles.length > 0) {
        const saved = await getCameraProfile(profiles[0].cameraFingerprint);
        if (saved && saved.lsciqBytes) {
          state.calibration = saved;
        }
      }
    } catch {
      // IndexedDB unavailable; continue cleanly.
    }
    renderCalibrationBar();

    const initialHash = window.location.hash.replace(/^#/, "");
    if (initialHash === "changelog" || initialHash === "tools") {
      selectStep("prepare", { updateHash: false });
      selectView(initialHash, { updateHash: false });
    } else if (DRAWERS.includes(initialHash)) {
      selectStep("prepare", { updateHash: false });
      openDrawer(initialHash, { scroll: true, updateHash: false });
    } else {
      selectStep(initialHash || "prepare", { updateHash: false });
    }
    document.documentElement.dataset.x5Ready = "1";
  } catch (err) {
    const friendly = recordError(err);
    $("global-error-title").textContent = "Could not start the x.5 engine";
    $("global-error-body").textContent = `${friendly.body} Use a current version of Chrome, Edge, Safari, or Firefox with WebAssembly enabled.`;
    $("global-error").hidden = false;
  }
}

boot();
