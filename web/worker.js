// Dedicated module Web Worker running `gr-wasm` (`gr-fw` compiled to WebAssembly).
//
// Zero firmware parsing, checksum, safety-fence, ZIP framing, patch validation,
// or diagnostic-URL logic is implemented in JavaScript: every operation delegates
// to `gr-wasm` -> `gr-fw` and frees WASM handles in `finally` blocks.

import initWasm, {
  WasmSha256,
  build_diagnostics_bundle_json,
  build_stage_a_pack_json,
  build_stage_a_zip_wasm,
  build_stock_backup_zip_wasm,
  check_sd_root_clean_json,
  dry_run_patch_manifest_json,
  evaluate_preflight_gates_json,
  firmware_registry_json,
  identity_patch_manifest_json,
  inspect_firmware_any,
  inspect_firmware_wasm,
  list_camera_targets,
  parse_stage_a_manifest_json,
  plan_sd_cleanup_json,
  protocol_constants_json,
  request_flash_build_json,
  run_fence_self_test_json,
  verify_readback_json,
  verify_stock_backup_zip_wasm,
} from "./pkg/gr_wasm.js";

let initPromise = null;
let CONSTANTS = null;
let REGISTRY = null;
let TARGETS = null;

// Active verified firmware retained solely in worker RAM (never uploaded/cached).
let activePackedBytes = null;
let activeSourceBytes = null;
let activeSourceHint = null;
let activeReport = null;

// Optional separate verified stock packed bytes loaded for factory restore.
let restorePackedBytes = null;
let restoreMeta = null;

function clearActiveFirmware() {
  activePackedBytes = null;
  activeSourceBytes = null;
  activeSourceHint = null;
  activeReport = null;
}

function clearRestoreFirmware() {
  restorePackedBytes = null;
  restoreMeta = null;
}

async function ensureReady() {
  if (!initPromise) {
    initPromise = (async () => {
      await initWasm();
      CONSTANTS = JSON.parse(protocol_constants_json());
      REGISTRY = JSON.parse(firmware_registry_json());
      TARGETS = JSON.parse(list_camera_targets());
      return CONSTANTS;
    })();
  }
  return initPromise;
}

function parseErrorCode(message) {
  const m = /^\[(E_[A-Z0-9_]+)\]\s*(.*)$/s.exec(String(message || ""));
  if (m) return { code: m[1], message: m[2] };
  return { code: "E_IO", message: String(message || "Unexpected worker error") };
}

async function readFileBytes(file, maxBytes, onProgress) {
  if (!file) throw new Error("[E_IO] no file provided");
  if (file.size > maxBytes) {
    throw new Error(
      `[E_FW_SIZE_MISMATCH] file is ${file.size} bytes (exceeds ${maxBytes}-byte safety limit)`,
    );
  }
  const chunkSize = CONSTANTS.stream_chunk_size;
  const out = new Uint8Array(file.size);
  let offset = 0;
  while (offset < file.size) {
    const end = Math.min(offset + chunkSize, file.size);
    const buf = await file.slice(offset, end).arrayBuffer();
    out.set(new Uint8Array(buf), offset);
    offset = end;
    if (onProgress) onProgress(offset, file.size);
  }
  return out;
}

async function hashFileStreaming(file, onProgress) {
  const chunkSize = CONSTANTS.stream_chunk_size;
  const hasher = new WasmSha256();
  try {
    let offset = 0;
    while (offset < file.size) {
      const end = Math.min(offset + chunkSize, file.size);
      const buf = await file.slice(offset, end).arrayBuffer();
      hasher.update(new Uint8Array(buf));
      offset = end;
      if (onProgress) onProgress(offset, file.size);
    }
    return JSON.parse(hasher.finish());
  } finally {
    hasher.free();
  }
}

function looksLikeRicohFilename(name) {
  if (!name) return false;
  const lower = String(name).trim().toLowerCase();
  return (
    /^fwdc[a-z0-9_-]*\.bin$/.test(lower) ||
    lower.startsWith("gr3_") ||
    lower.startsWith("gr3x_") ||
    lower.startsWith("gr4_")
  );
}

function runRicohInspect(raw, fileName, expectedModel, store) {
  const res = inspect_firmware_wasm(raw, fileName || null, expectedModel || null);
  try {
    const inspection = JSON.parse(res.inspection_json);
    if (inspection.outcome === "verified") {
      const packed = res.take_packed_bytes() || null;
      if (store === "active") {
        activeReport = inspection.report;
        activePackedBytes = packed;
        activeSourceBytes = packed || raw;
        activeSourceHint = packed ? inspection.report.packed_filename : fileName || null;
      } else if (store === "restore") {
        if (!packed) {
          throw new Error(
            "[E_BACKUP_INVALID] factory restore requires an official .zip, fwdc*.bin, or gr-backup-*.zip",
          );
        }
        restorePackedBytes = packed;
        restoreMeta = {
          model: inspection.report.model,
          slug: inspection.report.slug,
          display_name: inspection.report.display_name,
          version: inspection.report.version,
          packed_filename: inspection.report.packed_filename,
          packed_len: inspection.report.packed_len,
          packed_sha256: inspection.report.packed_sha256,
          battery_model: inspection.report.battery_model,
          card_kind: inspection.report.card_kind,
        };
      }
    }
    return { inspection, restoreMeta: store === "restore" ? restoreMeta : null };
  } finally {
    res.free();
  }
}

async function handle(op, payload, emitProgress) {
  await ensureReady();

  switch (op) {
    case "init":
      return { constants: CONSTANTS, registry: REGISTRY, targets: TARGETS };

    case "list_camera_targets":
      return { targets: TARGETS };

    case "clear_firmware":
      clearActiveFirmware();
      return { ok: true };

    case "clear_restore":
      clearRestoreFirmware();
      return { ok: true };

    case "inspect_firmware": {
      const { file, expectedModel = null, store = "active" } = payload;
      if (store === "active") clearActiveFirmware();
      if (store === "restore") clearRestoreFirmware();

      emitProgress(0.05, "Reading file locally…");
      const raw = await readFileBytes(file, CONSTANTS.max_unpacked_len, (done, total) => {
        const frac = total > 0 ? done / total : 1;
        emitProgress(0.05 + frac * 0.35, "Reading file locally…");
      });

      emitProgress(0.45, "Checking SHA-256, unpacking & verifying partitions…");
      const out = runRicohInspect(raw, file.name || null, expectedModel || null, store);
      emitProgress(1, "Done");
      return out;
    }

    case "inspect_firmware_any": {
      const { file, targetHint = null, expectedRicohModel = null } = payload;
      // Always clear retained Ricoh firmware first so read-only or failed
      // inspections can never leave stale bytes available for backup/staging.
      clearActiveFirmware();

      emitProgress(0.05, "Reading file locally…");
      const raw = await readFileBytes(file, CONSTANTS.max_unpacked_len, (done, total) => {
        const frac = total > 0 ? done / total : 1;
        emitProgress(0.05 + frac * 0.35, "Reading file locally…");
      });

      const fileName = file.name || null;
      const cleanHint = targetHint ? String(targetHint).trim() : null;
      const hintedTarget = cleanHint
        ? TARGETS.find((t) => t.slug === cleanHint || (t.aliases || []).includes(cleanHint))
        : null;

      // Fast path for standard Ricoh filenames (or an explicit Ricoh target)
      // avoids unpacking a ~30 MB official archive twice while keeping 100% of
      // the Ricoh verification/backup/staging path intact.
      if (
        (hintedTarget && hintedTarget.vendor === "ricoh") ||
        (!cleanHint && looksLikeRicohFilename(fileName))
      ) {
        emitProgress(0.45, "Checking SHA-256, unpacking & verifying partitions…");
        const out = runRicohInspect(
          raw,
          fileName,
          hintedTarget ? hintedTarget.slug : expectedRicohModel,
          "active",
        );
        emitProgress(1, "Done");
        return { mode: "ricoh", inspection: out.inspection, report: null };
      }

      emitProgress(0.45, "Inspecting firmware container locally (read-only)…");
      const report = JSON.parse(inspect_firmware_any(raw, fileName, cleanHint));
      if (report.vendor === "ricoh") {
        emitProgress(0.75, "Verifying Ricoh GR partitions & safety fence…");
        const out = runRicohInspect(raw, fileName, expectedRicohModel, "active");
        emitProgress(1, "Done");
        return { mode: "ricoh", inspection: out.inspection, report };
      }

      emitProgress(1, "Done");
      return { mode: "readonly", inspection: null, report };
    }

    case "build_stock_backup_zip": {
      if (!activeReport || !activePackedBytes) {
        throw new Error(
          "[E_BACKUP_INVALID] verify an official .zip or fwdc*.bin first (unpacked streams cannot produce a stock restore backup)",
        );
      }
      emitProgress(0.2, "Building verified stock backup archive…");
      const res = build_stock_backup_zip_wasm(
        JSON.stringify(activeReport),
        activePackedBytes,
        payload.createdAtUtc,
      );
      try {
        const receipt = JSON.parse(res.json);
        const bytes = res.take_bytes();
        emitProgress(1, "Backup archive ready");
        return {
          __transfer: [bytes.buffer],
          receipt,
          bytes,
        };
      } finally {
        res.free();
      }
    }

    case "verify_stock_backup_zip": {
      const { file, expectedModel = null, store = "none" } = payload;
      if (store === "restore") clearRestoreFirmware();
      emitProgress(0.1, "Reading backup archive…");
      const raw = await readFileBytes(file, CONSTANTS.max_packed_len + 1024 * 1024, (d, t) => {
        emitProgress(0.1 + (t > 0 ? d / t : 1) * 0.4, "Reading backup archive…");
      });
      emitProgress(0.55, "Verifying backup manifest & stock firmware SHA-256…");
      const res = verify_stock_backup_zip_wasm(raw, expectedModel || null);
      try {
        const receipt = JSON.parse(res.json);
        const packed = res.take_bytes();
        if (store === "restore") {
          const rel = REGISTRY.find((r) => r.model === receipt.manifest.model);
          restorePackedBytes = packed;
          restoreMeta = {
            model: receipt.manifest.model,
            slug: rel ? rel.slug : "",
            display_name: receipt.manifest.display_name,
            version: receipt.manifest.version,
            packed_filename: receipt.manifest.packed_filename,
            packed_len: receipt.manifest.packed_len,
            packed_sha256: receipt.manifest.packed_sha256,
            battery_model: rel ? rel.battery_model : "DB-110",
            card_kind: rel ? rel.card_kind : "SD",
          };
        }
        emitProgress(1, "Backup verified");
        return { receipt, restoreMeta: store === "restore" ? restoreMeta : null };
      } finally {
        res.free();
      }
    }

    case "get_packed_firmware": {
      const source = payload.source === "restore" ? restorePackedBytes : activePackedBytes;
      if (!source) {
        throw new Error("[E_BACKUP_INVALID] no verified packed stock firmware loaded in memory");
      }
      const copy = source.slice();
      return { __transfer: [copy.buffer], bytes: copy };
    }

    case "build_stage_a_pack": {
      if (!activeReport) {
        throw new Error("[E_FW_NOT_GR] verify official firmware in Step 1 first");
      }
      const opts = {
        report: activeReport,
        backup: payload.backup || null,
        config: payload.config,
        include_stock_backup_on_sd: Boolean(payload.includeStockBackupOnSd),
        created_at_utc: payload.createdAtUtc,
      };
      const packed = opts.include_stock_backup_on_sd ? activePackedBytes || undefined : undefined;
      return JSON.parse(build_stage_a_pack_json(JSON.stringify(opts), packed));
    }

    case "build_stage_a_zip": {
      if (!activeReport) {
        throw new Error("[E_FW_NOT_GR] verify official firmware in Step 1 first");
      }
      emitProgress(0.2, "Assembling Stage A SD pack (.zip)…");
      const opts = {
        report: activeReport,
        backup: payload.backup || null,
        config: payload.config,
        include_stock_backup_on_sd: Boolean(payload.includeStockBackupOnSd),
        created_at_utc: payload.createdAtUtc,
      };
      const packed = opts.include_stock_backup_on_sd ? activePackedBytes || undefined : undefined;
      const res = build_stage_a_zip_wasm(JSON.stringify(opts), packed);
      try {
        const pack = JSON.parse(res.json);
        const bytes = res.take_bytes();
        emitProgress(1, "SD pack ready");
        return { __transfer: [bytes.buffer], pack, bytes };
      } finally {
        res.free();
      }
    }

    case "parse_stage_a_manifest":
      return JSON.parse(parse_stage_a_manifest_json(payload.rawJson));

    case "hash_file":
      return hashFileStreaming(payload.file);

    case "verify_file_readback": {
      const { file, relPath, expectedLen, expectedSha256 } = payload;
      const digest = await hashFileStreaming(file, (done, total) => {
        emitProgress(total > 0 ? done / total : 1, `Verifying readback: ${relPath}`);
      });
      return JSON.parse(
        verify_readback_json(
          relPath,
          BigInt(expectedLen),
          expectedSha256,
          BigInt(digest.size_bytes),
          digest.sha256,
        ),
      );
    }

    case "check_sd_root_clean":
      return JSON.parse(check_sd_root_clean_json(JSON.stringify(payload.rootFileNames || [])));

    case "plan_sd_cleanup":
      return JSON.parse(
        plan_sd_cleanup_json(
          JSON.stringify(payload.entries || []),
          Boolean(payload.removeBackupDir),
        ),
      );

    case "identity_patch_manifest": {
      if (!activeReport) {
        throw new Error("[E_FW_NOT_GR] verify official firmware in Step 1 first");
      }
      return { manifestJson: identity_patch_manifest_json(JSON.stringify(activeReport)) };
    }

    case "dry_run_patch_manifest": {
      if (!activeSourceBytes) {
        throw new Error("[E_FW_NOT_GR] verify official firmware in Step 1 first");
      }
      emitProgress(0.25, "Running safety-fenced patch dry-run in RAM…");
      const receipt = JSON.parse(
        dry_run_patch_manifest_json(
          activeSourceBytes,
          activeSourceHint,
          payload.manifestJson || null,
        ),
      );
      emitProgress(1, "Dry-run complete");
      return { receipt };
    }

    case "run_fence_self_test":
      return {
        probes: JSON.parse(run_fence_self_test_json(JSON.stringify(payload.presentTags || []))),
      };

    case "evaluate_preflight_gates":
      return JSON.parse(evaluate_preflight_gates_json(JSON.stringify(payload.input)));

    case "request_flash_build": {
      const fw = activeSourceBytes || new Uint8Array(0);
      return JSON.parse(
        request_flash_build_json(
          fw,
          activeSourceHint,
          payload.manifestJson || null,
          payload.backupReceipt ? JSON.stringify(payload.backupReceipt) : null,
          Number(payload.batteryPercent ?? 0),
          Boolean(payload.riskAcknowledged),
        ),
      );
    }

    case "build_diagnostics_bundle":
      return JSON.parse(
        build_diagnostics_bundle_json(
          JSON.stringify(payload.snapshot),
          payload.category,
          payload.repoUrl,
          Boolean(payload.includeDiag),
        ),
      );

    default:
      throw new Error(`[E_IO] unknown worker operation: ${op}`);
  }
}

self.addEventListener("message", async (event) => {
  const { id, op, payload } = event.data || {};
  if (typeof id !== "number") return;
  const emitProgress = (fraction, label) => {
    self.postMessage({ id, type: "progress", fraction, label });
  };
  try {
    const result = await handle(op, payload || {}, emitProgress);
    let transfer = [];
    if (result && Array.isArray(result.__transfer)) {
      transfer = result.__transfer;
      delete result.__transfer;
    }
    self.postMessage({ id, type: "ok", result }, transfer);
  } catch (err) {
    const parsed = parseErrorCode(err && err.message ? err.message : String(err));
    self.postMessage({ id, type: "error", code: parsed.code, message: parsed.message });
  }
});
