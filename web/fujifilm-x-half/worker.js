// Dedicated module Web Worker running `fujifilm-x-half-wasm` (`x5-core` compiled to WebAssembly, SPEC.md §8.1).
//
// Zero safety, checksum, packet-framing, FIF1, RAW/DNG, ZIP header, or diagnostic-URL logic is
// implemented in JavaScript: every operation delegates to `wasm/fujifilm-x-half` -> `fw/src/targets/fujifilm-x-half` and
// releases WASM struct handles in `finally` blocks so peak worker memory remains bounded.

import initWasm, {
  WasmBackupManifestBuilder,
  WasmBrnPatcher,
  WasmBrnReadbackVerifier,
  WasmExactReadbackVerifier,
  WasmFileDigest,
  WasmFirmwareIdentifier,
  WasmFirmwareVerifier,
  WasmRecoveryBrnBuilder,
  WasmStoreZipWriter,
  build_diagnostics_bundle_json,
  changelog_markdown,
  check_sd_root_clean,
  convert_raw_to_dng_wasm,
  detect_coarse_environment_json,
  detect_windows_platform,
  dump_mtd_script_bytes,
  enable_test_sentinel_bytes,
  encode_icatch_trailer_bytes,
  ep0_poll_request_json,
  evaluate_and_plan_path_2b_json,
  expected_hdr3_restore_files_json,
  firmware_registry_json,
  inspect_cold_bin_fif1_json,
  inspect_fif1_archive_json,
  inspect_leniq_fif1_json,
  inspect_lsciq_fif1_json,
  inspect_raw_trailer_json,
  locate_zip_cd_json,
  parse_g_dbg,
  parse_mtd_done_json,
  parse_mtd_receipts_json,
  parse_zip_cd_json,
  plan_hdr3_restore_usb_json,
  plan_tier0_usb_json,
  plan_tier1_dump_usb_json,
  protocol_constants_json,
  resolve_zip_data_offset,
  validate_dump_mtd_script_bytes,
  validate_enable_test_bytes,
  verify_backup_manifest_json,
  verify_dng_against_raw_json,
  verify_hdr3_restore_files_json,
  verify_tier0_raw_json,
} from "./pkg/fujifilm_x_half_wasm.js";

let initPromise = null;
let CONSTANTS = null;

async function ensureReady() {
  if (!initPromise) {
    initPromise = (async () => {
      await initWasm();
      CONSTANTS = JSON.parse(protocol_constants_json());
      return CONSTANTS;
    })();
  }
  return initPromise;
}

function parseCodedError(err, fallbackCode = "E_IO") {
  const raw = err instanceof Error ? err.message : String(err ?? "Unexpected error");
  const match = /^\[([A-Z0-9_]+)\]\s*([\s\S]*)$/.exec(raw);
  if (match) {
    return { code: match[1], message: match[2] || match[1] };
  }
  if (err && typeof err.code === "string" && /^E_[A-Z0-9_]+$/.test(err.code)) {
    return { code: err.code, message: raw };
  }
  return { code: fallbackCode, message: raw };
}

function codedError(code, message) {
  return new Error(`[${code}] ${message}`);
}

function emitProgress(id, fraction, label) {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(fraction) ? fraction : 0));
  self.postMessage({ type: "progress", id, fraction: clamped, label });
}

async function streamBlobChunks(blob, chunkSize, onChunk) {
  const total = blob.size;
  let offset = 0;
  while (offset < total) {
    const end = Math.min(offset + chunkSize, total);
    const buf = await blob.slice(offset, end).arrayBuffer();
    const view = new Uint8Array(buf);
    await onChunk(view, end, total);
    offset = end;
  }
}

function safeFree(handle) {
  if (handle && typeof handle.free === "function") {
    try {
      handle.free();
    } catch {
      // Handle was already consumed/freed.
    }
  }
}

async function digestBlob(blob, computeMd5, chunkSize, onProgress) {
  const hasher = new WasmFileDigest(Boolean(computeMd5));
  try {
    await streamBlobChunks(blob, chunkSize, async (chunk, done, total) => {
      hasher.update(chunk);
      if (onProgress) onProgress(total > 0 ? done / total : 1);
    });
    return JSON.parse(hasher.finish());
  } finally {
    safeFree(hasher);
  }
}

function formatFujiDisplayVersion(semver) {
  if (typeof semver !== "string") return null;
  const parts = semver.split(".");
  if (parts.length !== 3) return semver;
  const [maj, min, pat] = parts.map((p) => Number.parseInt(p, 10));
  if ([maj, min, pat].some((n) => !Number.isFinite(n))) return semver;
  // Fujifilm public X-series format displays major.minor+patch as e.g. 2.00, 2.10, 2.11.
  if (min < 10 && pat < 10) {
    return `${maj}.${min}${pat}`;
  }
  return semver;
}

// 1. Single-pass streaming FirmwareRegistry match + Gate G1 verification.
async function handleIdentifyAndVerifyFirmware(id, { file }) {
  const c = await ensureReady();
  if (!(file instanceof Blob)) {
    throw codedError("E_FW_NOT_XHALF", "Please select a firmware file first.");
  }

  const identifier = new WasmFirmwareIdentifier();
  const tryG1 = file.size === c.fpupdate_size;
  const verifier = tryG1 ? new WasmFirmwareVerifier() : null;
  let verifierErr = null;

  try {
    emitProgress(id, 0, "Checking firmware file…");
    if (file.size > 0) {
      await streamBlobChunks(file, c.stream_chunk_size, async (chunk, done, total) => {
        identifier.update(chunk);
        if (verifier && !verifierErr) {
          try {
            verifier.update(chunk);
          } catch (e) {
            verifierErr = parseCodedError(e, "E_FW_SHA256_MISMATCH");
          }
        }
        emitProgress(id, done / total, "Verifying firmware locally…");
      });
    }

    const ident = JSON.parse(identifier.finish());
    const fm = ident.firmware_match;

    if (fm.status === "supported") {
      if (verifierErr) {
        return {
          outcome: "corrupt_known",
          diag_status: "mismatch",
          error_code: verifierErr.code,
          reason: verifierErr.message,
        };
      }
      const verified = JSON.parse(verifier.finish());
      emitProgress(id, 1, "Firmware verified.");
      return {
        outcome: "supported",
        entry: fm,
        diag_status: "verified_ver200",
        error_code: "NONE",
        report: verified.report,
        witness: verified.witness,
      };
    }

    if (fm.status === "unsupported_version") {
      // Distinguish a corrupted/modified copy of the known 2.00.06 build from a genuinely
      // different Fujifilm X half firmware version (e.g. 1.20, 1.30, 2.01, 2.10, 3.00).
      const isCorruptSameBuild =
        fm.detected_version === c.fuji_version &&
        fm.detected_internal_version === c.fuji_internal_version;
      if (isCorruptSameBuild) {
        return {
          outcome: "corrupt_known",
          diag_status: "mismatch",
          error_code: verifierErr ? verifierErr.code : "E_FW_SHA256_MISMATCH",
          detected_version: fm.detected_version,
          detected_display_version: c.fuji_display_version,
          size_bytes: fm.size_bytes,
          reason:
            "This looks like Fujifilm X half Ver. 2.00 firmware, but its contents do not match the official unmodified Fujifilm file. Please download a fresh copy of FPUPDATE.DAT from Fujifilm and try again.",
        };
      }

      emitProgress(id, 1, "Unsupported firmware version detected.");
      return {
        outcome: "unsupported_version",
        diag_status: "unsupported_version",
        error_code: "E_FW_UNSUPPORTED_VERSION",
        detected_version: fm.detected_version || null,
        detected_display_version: formatFujiDisplayVersion(fm.detected_version),
        detected_internal_version: fm.detected_internal_version || null,
        size_bytes: fm.size_bytes,
        support_report: ident.support_report || null,
        support_issue_title: ident.support_issue_title || null,
      };
    }

    emitProgress(id, 1, "File is not Fujifilm X half firmware.");
    return {
      outcome: "not_xhalf",
      diag_status: "not_xhalf",
      error_code: ident.error_code || "E_FW_NOT_XHALF",
      reason: fm.reason,
      size_bytes: file.size,
    };
  } finally {
    safeFree(identifier);
    safeFree(verifier);
  }
}

async function verifyBrnReadbackFile(id, file, expectedSha256Hex, progressStart, progressSpan, label) {
  const c = await ensureReady();
  const rb = new WasmBrnReadbackVerifier(expectedSha256Hex);
  try {
    await streamBlobChunks(file, c.stream_chunk_size, async (chunk, done, total) => {
      rb.update(chunk);
      emitProgress(id, progressStart + progressSpan * (done / total), label);
    });
    return JSON.parse(rb.finish());
  } finally {
    safeFree(rb);
  }
}

async function verifyExactReadbackFile(
  id,
  file,
  expectedSize,
  expectedSha256Hex,
  progressStart,
  progressSpan,
  label,
) {
  const c = await ensureReady();
  const rb = new WasmExactReadbackVerifier(BigInt(expectedSize), expectedSha256Hex);
  try {
    await streamBlobChunks(file, c.stream_chunk_size, async (chunk, done, total) => {
      rb.update(chunk);
      emitProgress(id, progressStart + progressSpan * (done / total), label);
    });
    rb.finish();
  } finally {
    safeFree(rb);
  }
}

// 2. Streaming Path 2B unified v2.0.0-x.5.1 (V1) builder + immediate Gate G6 SD read-back verification.
async function handleStagePatchedBrn(id, { file, targetFileHandle }) {
  const c = await ensureReady();
  const patcher = new WasmBrnPatcher(false);
  let writable = null;
  const fallbackChunks = targetFileHandle ? null : [];
  let buildView = null;
  try {
    if (targetFileHandle) {
      writable = await targetFileHandle.createWritable();
    }
    const writeSpan = targetFileHandle ? 0.55 : 0.98;
    await streamBlobChunks(file, c.stream_chunk_size, async (chunk, done, total) => {
      const out = patcher.push(chunk);
      if (out.byteLength > 0) {
        if (writable) {
          await writable.write(out);
        } else {
          fallbackChunks.push(out);
        }
      }
      emitProgress(id, writeSpan * (done / total), "Writing updated firmware…");
    });

    const fin = patcher.finish();
    try {
      const tail = fin.tail_bytes();
      if (tail.byteLength > 0) {
        if (writable) {
          await writable.write(tail);
        } else {
          fallbackChunks.push(tail);
        }
      }
      buildView = JSON.parse(fin.receipt_json());
    } finally {
      safeFree(fin);
    }

    if (writable) {
      emitProgress(id, 0.57, "Flushing file to SD card…");
      await writable.close();
      writable = null;
    }
  } catch (err) {
    if (writable) {
      try {
        await writable.abort();
      } catch {
        // Ignore abort cleanup error.
      }
    }
    throw err;
  } finally {
    safeFree(patcher);
  }

  if (targetFileHandle) {
    const freshFile = await targetFileHandle.getFile();
    const readbackView = await verifyBrnReadbackFile(
      id,
      freshFile,
      buildView.output_brn_sha256_hex,
      0.58,
      0.42,
      "Re-reading SD card to verify every byte…",
    );
    emitProgress(id, 1, "Updated firmware verified on SD card.");
    return {
      mode: "direct_sd",
      build: buildView,
      readback: readbackView,
      downloadBlob: null,
    };
  }

  emitProgress(id, 1, "Updated firmware ready to save — verify on SD card next.");
  return {
    mode: "download_requires_readback",
    build: buildView,
    readback: null,
    downloadBlob: new Blob(fallbackChunks, { type: "application/octet-stream" }),
  };
}

// 3. Streaming unsigned stock `firmware.brn` builder + Gate G6 read-back (Step 3 & Emergency §5.5).
async function handleStageRecoveryBrn(id, { file, targetFileHandle }) {
  const c = await ensureReady();
  const builder = new WasmRecoveryBrnBuilder();
  let writable = null;
  const fallbackChunks = targetFileHandle ? null : [];
  let buildView = null;
  try {
    if (targetFileHandle) {
      writable = await targetFileHandle.createWritable();
    }
    const writeSpan = targetFileHandle ? 0.55 : 0.98;
    await streamBlobChunks(file, c.stream_chunk_size, async (chunk, done, total) => {
      const out = builder.push(chunk);
      if (out.byteLength > 0) {
        if (writable) {
          await writable.write(out);
        } else {
          fallbackChunks.push(out);
        }
      }
      emitProgress(id, writeSpan * (done / total), "Writing emergency recovery file…");
    });

    const fin = builder.finish();
    try {
      const tail = fin.tail_bytes();
      if (tail.byteLength > 0) {
        if (writable) {
          await writable.write(tail);
        } else {
          fallbackChunks.push(tail);
        }
      }
      buildView = JSON.parse(fin.receipt_json());
    } finally {
      safeFree(fin);
    }

    if (writable) {
      emitProgress(id, 0.57, "Flushing recovery file to SD card…");
      await writable.close();
      writable = null;
    }
  } catch (err) {
    if (writable) {
      try {
        await writable.abort();
      } catch {
        // Ignore abort cleanup error.
      }
    }
    throw err;
  } finally {
    safeFree(builder);
  }

  if (targetFileHandle) {
    const freshFile = await targetFileHandle.getFile();
    const readbackView = await verifyBrnReadbackFile(
      id,
      freshFile,
      buildView.output_brn_sha256_hex,
      0.58,
      0.42,
      "Re-reading recovery file from SD card…",
    );
    emitProgress(id, 1, "Emergency recovery card verified.");
    return {
      mode: "direct_sd",
      build: buildView,
      readback: readbackView,
      downloadBlob: null,
    };
  }

  emitProgress(id, 1, "Recovery file ready — copy to FAT32 SD card and verify.");
  return {
    mode: "download_requires_readback",
    build: buildView,
    readback: null,
    downloadBlob: new Blob(fallbackChunks, { type: "application/octet-stream" }),
  };
}

// 4. Streaming factory-stock `FPUPDATE.DAT` copy + Gate G6 exact read-back (Step 4 Restore §5.4).
async function handleStageFactoryRestore(id, { file, targetFileHandle }) {
  const c = await ensureReady();
  if (!targetFileHandle) {
    throw codedError(
      "E_SD_READBACK_MISMATCH",
      "Select the SD card folder or copy your official FPUPDATE.DAT directly and verify it.",
    );
  }
  const verifier = new WasmFirmwareVerifier();
  let writable = null;
  try {
    writable = await targetFileHandle.createWritable();
    await streamBlobChunks(file, c.stream_chunk_size, async (chunk, done, total) => {
      verifier.update(chunk);
      await writable.write(chunk);
      emitProgress(id, 0.55 * (done / total), "Copying original Fujifilm firmware to SD card…");
    });
    verifier.finish();
    emitProgress(id, 0.57, "Flushing original firmware to SD card…");
    await writable.close();
    writable = null;
  } catch (err) {
    if (writable) {
      try {
        await writable.abort();
      } catch {
        // Ignore abort cleanup error.
      }
    }
    throw err;
  } finally {
    safeFree(verifier);
  }

  const freshFile = await targetFileHandle.getFile();
  await verifyExactReadbackFile(
    id,
    freshFile,
    c.fpupdate_size,
    c.stock_fpupdate_sha256,
    0.58,
    0.42,
    "Re-reading original firmware from SD card…",
  );
  emitProgress(id, 1, "Factory restore SD card verified.");
  return {
    size: c.fpupdate_size,
    sha256: c.stock_fpupdate_sha256,
  };
}

// 5. Tier-1 Backup verification + streaming Store-mode `x.5-backup-xhalf-<YYYYMMDD>-<fp8>.zip` export.
async function handleVerifyAndPackBackup(id, payload) {
  const c = await ensureReady();
  const {
    pass1Entries, // Array<{ vfsPath, relPath, file }>
    pass2Entries, // Array<{ vfsPath, relPath, file }>
    fw1File, // File
    mtdDoneText, // string
    mtdSumsName, // "md5sums.txt" | "sha256sums.txt"
    mtdSumsText, // string
    mtdMetaEntries, // Array<{ name, bytes }>
    mtdBinEntries, // Array<{ name, file }>
    fwFile, // Verified Step-1 official FPUPDATE.DAT File
    zipSaveHandle, // Optional FileSystemFileHandle for direct zero-RAM-accumulation streaming
  } = payload;

  if (!(fwFile instanceof Blob)) {
    throw codedError(
      "E_BACKUP_RECOVERY_MISSING",
      "Add and verify official Fujifilm Ver. 2.00 FPUPDATE.DAT in Step 1 before finalizing your safety backup.",
    );
  }
  if (!(fw1File instanceof Blob)) {
    throw codedError(
      "E_BACKUP_MISSING_FILE",
      "Camera firmware snapshot (X5_BACKUP/NAND/FW1.BIN) was not found on the SD card.",
    );
  }

  const createdAtUtc = new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
  const mb = new WasmBackupManifestBuilder(createdAtUtc);
  const vfsPass1Bytes = new Map();
  let manifestSummary = null;
  let fw1Digest = null;
  const mtdDigests = new Map();
  let recReceipt = null;
  let recCrc32 = 0;

  try {
    emitProgress(id, 0.03, "Checking two-pass camera calibration files…");
    for (const item of pass1Entries || []) {
      const bytes = new Uint8Array(await item.file.arrayBuffer());
      mb.add_vfs_pass1(item.vfsPath, bytes);
      vfsPass1Bytes.set(item.relPath, bytes);
    }
    for (const item of pass2Entries || []) {
      const bytes = new Uint8Array(await item.file.arrayBuffer());
      mb.add_vfs_pass2(item.vfsPath, bytes);
    }

    emitProgress(id, 0.08, "Verifying camera firmware version (Ver. 2.00)…");
    fw1Digest = await digestBlob(fw1File, false, c.stream_chunk_size, (f) =>
      emitProgress(id, 0.08 + 0.1 * f, "Verifying camera firmware snapshot…"),
    );
    mb.set_fw1(BigInt(fw1Digest.size), fw1Digest.sha256);

    const parsedMtd = JSON.parse(parse_mtd_receipts_json(mtdDoneText, mtdSumsText));
    const useMd5 = parsedMtd.algorithm === "md5";
    let procMtdText = null;
    for (const meta of mtdMetaEntries || []) {
      if (meta.name === "proc_mtd.txt") {
        procMtdText = new TextDecoder("utf-8", { fatal: true }).decode(meta.bytes);
      }
    }
    mb.set_mtd_receipts(mtdDoneText, mtdSumsText, procMtdText);

    const binList = mtdBinEntries || [];
    for (let i = 0; i < binList.length; i += 1) {
      const entry = binList[i];
      const base = 0.18 + (0.24 * i) / Math.max(1, binList.length);
      const span = 0.24 / Math.max(1, binList.length);
      const d = await digestBlob(entry.file, useMd5, c.stream_chunk_size, (f) =>
        emitProgress(
          id,
          base + span * f,
          `Verifying camera flash partition ${i + 1} of ${binList.length}…`,
        ),
      );
      mtdDigests.set(entry.name, d);
      mb.add_mtd_partition(entry.name, BigInt(d.size), d.sha256, useMd5 ? d.md5 : null);
    }

    // Verify recovery `firmware.brn` digest and CRC-32 from Step-1 FPUPDATE.DAT in streaming chunks.
    const recBuilder = new WasmRecoveryBrnBuilder();
    const recHasher = new WasmFileDigest(false);
    try {
      await streamBlobChunks(fwFile, c.stream_chunk_size, async (chunk, done, total) => {
        const out = recBuilder.push(chunk);
        if (out.byteLength > 0) recHasher.update(out);
        emitProgress(id, 0.42 + 0.18 * (done / total), "Preparing emergency recovery image…");
      });
      const fin = recBuilder.finish();
      try {
        const tail = fin.tail_bytes();
        if (tail.byteLength > 0) recHasher.update(tail);
        recReceipt = JSON.parse(fin.receipt_json());
      } finally {
        safeFree(fin);
      }
      const recDigest = JSON.parse(recHasher.finish());
      recCrc32 = recDigest.crc32;
    } finally {
      safeFree(recBuilder);
      safeFree(recHasher);
    }

    mb.set_recovery_brn(BigInt(recReceipt.output_size), recReceipt.output_brn_sha256_hex);
    manifestSummary = JSON.parse(mb.build_verified_json());
  } finally {
    safeFree(mb);
  }

  // Assemble the streaming Store-mode `x.5-backup-xhalf-<YYYYMMDD>-<fp8>.zip` archive.
  const dateStamp = createdAtUtc.slice(0, 10).replace(/-/g, "");
  const zipFilename = `x.5-backup-xhalf-${dateStamp}-${manifestSummary.short_fingerprint}.zip`;
  const encoder = new TextEncoder();
  const zip = new WasmStoreZipWriter();
  let writable = null;
  const blobParts = zipSaveHandle ? null : [];
  let zipSize = 0;

  const emitBytes = async (u8) => {
    if (u8.byteLength === 0) return;
    zipSize += u8.byteLength;
    if (writable) {
      await writable.write(u8);
    } else {
      blobParts.push(u8);
    }
  };

  const writeStreamedZipEntry = async (entryPath, file, digest, startFrac, spanFrac, label) => {
    const hdr = zip.begin_entry(entryPath, BigInt(digest.size), digest.crc32);
    await emitBytes(hdr);
    await streamBlobChunks(file, c.stream_chunk_size, async (chunk, done, total) => {
      zip.update_entry(chunk);
      await emitBytes(chunk);
      emitProgress(id, startFrac + spanFrac * (done / total), label);
    });
    zip.end_entry();
  };

  try {
    if (zipSaveHandle) {
      writable = await zipSaveHandle.createWritable();
    }
    emitProgress(id, 0.62, "Packing verified backup archive (.zip)…");

    await emitBytes(
      zip.add_bytes(c.backup_manifest_filename, encoder.encode(manifestSummary.manifest_json)),
    );

    // All present HDR3[0..21] + supplementary VFS files in canonical order.
    const orderedRelPaths = [
      ...c.hdr3_specs.map((s) => s.backup_rel_path),
      ...c.extra_vfs_specs.map((s) => s.backup_rel_path),
    ];
    for (const rel of orderedRelPaths) {
      const bytes = vfsPass1Bytes.get(rel);
      if (bytes) {
        await emitBytes(zip.add_bytes(`VFS/${rel}`, bytes));
      }
    }

    // Live NAND `FW1.BIN`.
    await writeStreamedZipEntry(
      "NAND/FW1.BIN",
      fw1File,
      fw1Digest,
      0.64,
      0.06,
      "Adding camera firmware snapshot to backup .zip…",
    );

    // MTD completion sentinel, on-device checksums, /proc metadata, and partition dumps.
    await emitBytes(zip.add_bytes("MTD/DONE", encoder.encode(mtdDoneText)));
    await emitBytes(zip.add_bytes(`MTD/${mtdSumsName}`, encoder.encode(mtdSumsText)));
    for (const meta of mtdMetaEntries || []) {
      await emitBytes(zip.add_bytes(`MTD/${meta.name}`, new Uint8Array(meta.bytes)));
    }
    const binList = mtdBinEntries || [];
    for (let i = 0; i < binList.length; i += 1) {
      const entry = binList[i];
      const base = 0.7 + (0.12 * i) / Math.max(1, binList.length);
      const span = 0.12 / Math.max(1, binList.length);
      await writeStreamedZipEntry(
        `MTD/${entry.name}`,
        entry.file,
        mtdDigests.get(entry.name),
        base,
        span,
        `Adding flash partition ${i + 1} of ${binList.length} to backup .zip…`,
      );
    }

    // Stream unsigned stock recovery `recovery/firmware.brn` straight into the ZIP without buffering.
    const recHdr = zip.begin_entry(
      `recovery/${c.recovery_brn_filename}`,
      BigInt(recReceipt.output_size),
      recCrc32,
    );
    await emitBytes(recHdr);
    const recBuilder2 = new WasmRecoveryBrnBuilder();
    try {
      await streamBlobChunks(fwFile, c.stream_chunk_size, async (chunk, done, total) => {
        const out = recBuilder2.push(chunk);
        if (out.byteLength > 0) {
          zip.update_entry(out);
          await emitBytes(out);
        }
        emitProgress(
          id,
          0.82 + 0.16 * (done / total),
          "Adding emergency recovery firmware.brn to backup .zip…",
        );
      });
      const fin2 = recBuilder2.finish();
      try {
        const tail = fin2.tail_bytes();
        if (tail.byteLength > 0) {
          zip.update_entry(tail);
          await emitBytes(tail);
        }
      } finally {
        safeFree(fin2);
      }
    } finally {
      safeFree(recBuilder2);
    }
    zip.end_entry();

    await emitBytes(zip.finish());
    if (writable) {
      emitProgress(id, 0.99, "Finalizing backup .zip on disk…");
      await writable.close();
      writable = null;
    }
  } catch (err) {
    if (writable) {
      try {
        await writable.abort();
      } catch {
        // Ignore abort cleanup error.
      }
    }
    throw err;
  } finally {
    safeFree(zip);
  }

  emitProgress(id, 1, "Safety backup verified and packed.");
  return {
    manifestSummary,
    zipFilename,
    zipSize,
    savedViaHandle: Boolean(zipSaveHandle),
    zipBlob: blobParts ? new Blob(blobParts, { type: "application/zip" }) : null,
    calibration: {
      cameraFingerprint: manifestSummary.manifest.camera_fingerprint,
      hasCalibratedLsc: manifestSummary.has_calibrated_lsciq,
      lsciqBytes: vfsPass1Bytes.get("A/RO_RES/IQ/LSCIQ.BIN") || null,
      leniqBytes: vfsPass1Bytes.get("A/RO_RES/IQ/LENIQ.BIN") || null,
      deftpxl0Bytes: vfsPass1Bytes.get("A/RO_RES/DEFTPXL0.BIN") || null,
      deftpxl1Bytes: vfsPass1Bytes.get("A/RO_RES/DEFTPXL1.BIN") || null,
      bpcapBytes: vfsPass1Bytes.get("A/RO_RES/BPCAP.BIN") || null,
      manifestJson: manifestSummary.manifest_json,
    },
  };
}

async function listZipEntries(file) {
  const tailLen = Math.min(file.size, 65_636);
  const tail = new Uint8Array(await file.slice(file.size - tailLen, file.size).arrayBuffer());
  const span = JSON.parse(locate_zip_cd_json(tail, BigInt(file.size)));
  const cdBytes = new Uint8Array(
    await file.slice(span.cd_offset, span.cd_offset + span.cd_size).arrayBuffer(),
  );
  const entries = JSON.parse(
    parse_zip_cd_json(cdBytes, BigInt(span.entry_count), BigInt(file.size)),
  );
  const map = new Map();
  for (const e of entries) {
    map.set(e.path, e);
  }
  return map;
}

async function getZipEntrySlice(file, entry) {
  const lfh = new Uint8Array(
    await file.slice(entry.local_header_offset, entry.local_header_offset + 30).arrayBuffer(),
  );
  const dataOff = Number(resolve_zip_data_offset(JSON.stringify(entry), lfh, BigInt(file.size)));
  return file.slice(dataOff, dataOff + entry.compressed_size);
}

async function readZipEntryBytesVerified(file, entry, maxBytes = 8 * 1024 * 1024) {
  if (entry.uncompressed_size > maxBytes) {
    throw codedError(
      "E_BACKUP_MANIFEST_INVALID",
      `Archive entry ${entry.path} is larger than expected (${entry.uncompressed_size} bytes).`,
    );
  }
  const slice = await getZipEntrySlice(file, entry);
  let bytes;
  if (entry.compression_method === 0) {
    bytes = new Uint8Array(await slice.arrayBuffer());
  } else if (entry.compression_method === 8 && typeof DecompressionStream !== "undefined") {
    const stream = slice.stream().pipeThrough(new DecompressionStream("deflate-raw"));
    bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  } else {
    throw codedError(
      "E_BACKUP_MANIFEST_INVALID",
      `Unsupported ZIP compression method (${entry.compression_method}) in ${entry.path}.`,
    );
  }
  if (bytes.byteLength !== entry.uncompressed_size) {
    throw codedError(
      "E_BACKUP_HASH_MISMATCH",
      `Archive entry ${entry.path} length does not match its ZIP header.`,
    );
  }
  const hasher = new WasmFileDigest(false);
  let digest;
  try {
    hasher.update(bytes);
    digest = JSON.parse(hasher.finish());
  } finally {
    safeFree(hasher);
  }
  if (digest.crc32 !== entry.crc32) {
    throw codedError(
      "E_BACKUP_HASH_MISMATCH",
      `Archive entry ${entry.path} failed its ZIP integrity check (CRC-32 mismatch).`,
    );
  }
  return { bytes, sha256: digest.sha256, size: digest.size };
}

async function verifyZipEntryDigestStreaming(file, entry, chunkSize, onProgress) {
  const slice = await getZipEntrySlice(file, entry);
  const hasher = new WasmFileDigest(false);
  let digest;
  try {
    if (entry.compression_method === 0) {
      await streamBlobChunks(slice, chunkSize, async (chunk, done, total) => {
        hasher.update(chunk);
        if (onProgress) onProgress(total > 0 ? done / total : 1);
      });
    } else if (entry.compression_method === 8 && typeof DecompressionStream !== "undefined") {
      const reader = slice.stream().pipeThrough(new DecompressionStream("deflate-raw")).getReader();
      let seen = 0;
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        seen += value.byteLength;
        if (seen > entry.uncompressed_size) {
          throw codedError(
            "E_BACKUP_HASH_MISMATCH",
            `Archive entry ${entry.path} exceeded declared size.`,
          );
        }
        hasher.update(value);
        if (onProgress && entry.uncompressed_size > 0) {
          onProgress(seen / entry.uncompressed_size);
        }
      }
    } else {
      throw codedError(
        "E_BACKUP_MANIFEST_INVALID",
        `Unsupported ZIP compression method (${entry.compression_method}) in ${entry.path}.`,
      );
    }
    digest = JSON.parse(hasher.finish());
  } finally {
    safeFree(hasher);
  }
  if (digest.size !== entry.uncompressed_size || digest.crc32 !== entry.crc32) {
    throw codedError(
      "E_BACKUP_HASH_MISMATCH",
      `Archive entry ${entry.path} failed its ZIP integrity check.`,
    );
  }
  return digest;
}

// 6. Re-import a saved `x.5-backup-xhalf-*.zip` (full G2/G4 verification in Step 3, or fast calibration
//    import in Step 5).
async function handleImportBackupZip(id, { file, calibrationOnly }) {
  const c = await ensureReady();
  emitProgress(id, 0.05, "Reading backup archive directory…");
  const entries = await listZipEntries(file);

  const manifestEntry = entries.get(c.backup_manifest_filename);
  if (!manifestEntry && !calibrationOnly) {
    throw codedError(
      "E_BACKUP_MANIFEST_INVALID",
      "This .zip file does not contain backup-manifest.json from an x.5 safety backup.",
    );
  }

  let manifestSummary = null;
  if (manifestEntry) {
    const { bytes } = await readZipEntryBytesVerified(file, manifestEntry, 2 * 1024 * 1024);
    const json = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    manifestSummary = JSON.parse(verify_backup_manifest_json(json));
  }

  const readOptionalVfs = async (relPath, expectedSha) => {
    const entry = entries.get(`VFS/${relPath}`) || entries.get(relPath);
    if (!entry) return null;
    const res = await readZipEntryBytesVerified(file, entry, 4 * 1024 * 1024);
    if (expectedSha && res.sha256 !== expectedSha) {
      throw codedError(
        "E_BACKUP_HASH_MISMATCH",
        `Calibration file ${relPath} does not match backup-manifest.json.`,
      );
    }
    return res.bytes;
  };

  if (!calibrationOnly && manifestSummary) {
    const m = manifestSummary.manifest;
    emitProgress(id, 0.12, "Verifying all backed-up calibration files…");
    for (const rec of [...m.hdr3_files, ...m.extra_vfs_files]) {
      if (!rec.present) continue;
      const entry = entries.get(`VFS/${rec.rel_path}`);
      if (!entry) {
        throw codedError(
          "E_BACKUP_MISSING_FILE",
          `Backup archive is missing required file VFS/${rec.rel_path}.`,
        );
      }
      const d = await verifyZipEntryDigestStreaming(file, entry, c.stream_chunk_size);
      if (d.size !== rec.size || d.sha256 !== rec.sha256) {
        throw codedError(
          "E_BACKUP_HASH_MISMATCH",
          `File VFS/${rec.rel_path} failed SHA-256 verification against backup-manifest.json.`,
        );
      }
    }

    const fw1Entry = entries.get("NAND/FW1.BIN");
    if (!fw1Entry) {
      throw codedError("E_BACKUP_MISSING_FILE", "Backup archive is missing NAND/FW1.BIN.");
    }
    const fw1D = await verifyZipEntryDigestStreaming(file, fw1Entry, c.stream_chunk_size, (f) =>
      emitProgress(id, 0.2 + 0.15 * f, "Verifying camera firmware snapshot in .zip…"),
    );
    if (fw1D.size !== m.fw1.size || fw1D.sha256 !== m.fw1.sha256) {
      throw codedError(
        "E_BACKUP_FW1_MISMATCH",
        "NAND/FW1.BIN in backup archive does not match backup-manifest.json.",
      );
    }

    for (let i = 0; i < m.mtd_partitions.length; i += 1) {
      const part = m.mtd_partitions[i];
      const mtdEntry = entries.get(`MTD/${part.name}`);
      if (!mtdEntry) {
        throw codedError("E_BACKUP_MTD_MISMATCH", `Backup archive is missing MTD/${part.name}.`);
      }
      const base = 0.35 + (0.3 * i) / Math.max(1, m.mtd_partitions.length);
      const span = 0.3 / Math.max(1, m.mtd_partitions.length);
      const md = await verifyZipEntryDigestStreaming(file, mtdEntry, c.stream_chunk_size, (f) =>
        emitProgress(
          id,
          base + span * f,
          `Verifying flash partition ${i + 1} of ${m.mtd_partitions.length}…`,
        ),
      );
      if (md.size !== part.size || md.sha256 !== part.sha256) {
        throw codedError(
          "E_BACKUP_MTD_MISMATCH",
          `MTD/${part.name} failed SHA-256 verification against backup-manifest.json.`,
        );
      }
    }

    const recEntry =
      entries.get(`recovery/${c.recovery_brn_filename}`) || entries.get(c.recovery_brn_filename);
    if (!recEntry) {
      throw codedError(
        "E_BACKUP_RECOVERY_MISSING",
        "Backup archive is missing recovery/firmware.brn.",
      );
    }
    const recD = await verifyZipEntryDigestStreaming(file, recEntry, c.stream_chunk_size, (f) =>
      emitProgress(id, 0.65 + 0.32 * f, "Verifying emergency recovery image in .zip…"),
    );
    if (recD.size !== m.recovery_brn.size || recD.sha256 !== m.recovery_brn.sha256) {
      throw codedError(
        "E_BACKUP_RECOVERY_MISSING",
        "recovery/firmware.brn in backup archive does not match official Ver. 2.00.",
      );
    }
  }

  const lsciqBytes = await readOptionalVfs(
    "A/RO_RES/IQ/LSCIQ.BIN",
    manifestSummary?.manifest?.lsciq?.sha256 || null,
  );
  if (!lsciqBytes) {
    throw codedError(
      "E_BACKUP_LSCIQ_INVALID",
      "No LSCIQ.BIN lens calibration file was found inside this archive.",
    );
  }
  const lscInfo = JSON.parse(inspect_lsciq_fif1_json(lsciqBytes));

  const leniqBytes = await readOptionalVfs("A/RO_RES/IQ/LENIQ.BIN", null);
  if (leniqBytes) {
    inspect_leniq_fif1_json(leniqBytes);
  }

  let cameraFingerprint = manifestSummary?.manifest?.camera_fingerprint || null;
  if (!cameraFingerprint) {
    const coldBytes = await readOptionalVfs("A/RO_RES/COLD.BIN", null);
    if (coldBytes) {
      cameraFingerprint = JSON.parse(inspect_cold_bin_fif1_json(coldBytes)).camera_fingerprint;
    } else {
      cameraFingerprint = lscInfo.sha256;
    }
  }

  const deftpxl0Bytes = await readOptionalVfs("A/RO_RES/DEFTPXL0.BIN", null);
  const deftpxl1Bytes = await readOptionalVfs("A/RO_RES/DEFTPXL1.BIN", null);
  const bpcapBytes = await readOptionalVfs("A/RO_RES/BPCAP.BIN", null);

  emitProgress(id, 1, "Backup archive verified.");
  return {
    manifestSummary,
    calibration: {
      cameraFingerprint,
      hasCalibratedLsc: lscInfo.has_calibrated_per_unit,
      lsciqBytes,
      leniqBytes,
      deftpxl0Bytes,
      deftpxl1Bytes,
      bpcapBytes,
      manifestJson: manifestSummary?.manifest_json || null,
    },
  };
}

// 7. Standalone calibration file import (`LSCIQ.BIN` or `LENIQ.BIN`) for Step 5.
async function handleInspectCalibrationFile({ file }) {
  await ensureReady();
  const bytes = new Uint8Array(await file.arrayBuffer());
  // Validate outer FIF1 structure first, then classify as LSCIQ vs LENIQ via x5-core parsers.
  inspect_fif1_archive_json(bytes);
  try {
    const leniq = JSON.parse(inspect_leniq_fif1_json(bytes));
    if (leniq.ldc_table_count > 0 || leniq.ca_count > 0) {
      return { kind: "leniq", summary: leniq, bytes };
    }
  } catch {
    // Not a LENIQ archive; test LSCIQ next.
  }
  const lsciq = JSON.parse(inspect_lsciq_fif1_json(bytes));
  return { kind: "lsciq", summary: lsciq, bytes };
}

// 8. Offline single-capture `DSCFxxxx.RAW -> DSCFxxxx.DNG` DNG 1.4 encoder (§6, Step 5).
async function handleConvertRawToDng(id, payload) {
  await ensureReady();
  const { rawFile, rawName, dakFile, jpgFile, lsciqBytes, leniqBytes, subtractDak, embedWarp } =
    payload;
  emitProgress(id, 0.1, "Reading RAW photo…");
  const rawBytes = new Uint8Array(await rawFile.arrayBuffer());
  const dakBytes = dakFile ? new Uint8Array(await dakFile.arrayBuffer()) : undefined;
  const jpgBytes = jpgFile ? new Uint8Array(await jpgFile.arrayBuffer()) : undefined;
  const lsc = lsciqBytes ? new Uint8Array(lsciqBytes) : undefined;
  const leniq = leniqBytes ? new Uint8Array(leniqBytes) : undefined;

  // Pass only a clean basename; `x5-core` also strips any directory components independently.
  const baseName = String(rawName || rawFile.name || "DSCF0001.RAW")
    .split(/[\\/]/)
    .pop();

  emitProgress(id, 0.4, "Encoding & self-checking Adobe DNG 1.4…");
  const result = convert_raw_to_dng_wasm(
    rawBytes,
    dakBytes,
    jpgBytes,
    lsc,
    leniq,
    JSON.stringify({
      original_filename: baseName,
      subtract_dak: Boolean(subtractDak),
      embed_warp: Boolean(embedWarp),
    }),
  );
  try {
    const summary = JSON.parse(result.summary_json());
    const dngBytes = result.take_dng_bytes();
    emitProgress(id, 1, "DNG verified.");
    return {
      value: { dngBytes, summary },
      transfer: [dngBytes.buffer],
    };
  } finally {
    safeFree(result);
  }
}

async function dispatch(id, action, payload = {}) {
  const c = await ensureReady();
  switch (action) {
    case "init":
      return {
        constants: c,
        registry: JSON.parse(firmware_registry_json()),
        ep0PollRequest: JSON.parse(ep0_poll_request_json()),
        changelog: changelog_markdown(),
      };

    case "detect_environment":
      return JSON.parse(
        detect_coarse_environment_json(
          payload.uaChPlatform ?? undefined,
          payload.uaChPlatformVersion ?? undefined,
          payload.uaChArch ?? undefined,
          payload.uaChBitness ?? undefined,
          payload.uaChBrands ? JSON.stringify(payload.uaChBrands) : undefined,
          payload.userAgent ?? undefined,
        ),
      );

    case "detect_windows":
      return {
        is_windows: detect_windows_platform(
          payload.uaChPlatform ?? undefined,
          payload.userAgent ?? undefined,
        ),
      };

    case "build_diagnostics":
      return JSON.parse(build_diagnostics_bundle_json(JSON.stringify(payload)));

    case "get_sd_prep_assets":
      return {
        enableTestFilename: c.enable_test_filename,
        enableTestBytes: enable_test_sentinel_bytes(),
        dumpMtdRelPath: c.dump_mtd_rel_path,
        dumpMtdBytes: dump_mtd_script_bytes(),
      };

    case "check_sd_root_clean":
      check_sd_root_clean(JSON.stringify(payload.entryNames || []));
      return { clean: true };

    case "verify_sd_prep_readback":
      validate_enable_test_bytes(new Uint8Array(payload.enableTestBytes));
      validate_dump_mtd_script_bytes(new Uint8Array(payload.dumpMtdBytes));
      return { verified: true };

    case "identify_and_verify_firmware":
      return handleIdentifyAndVerifyFirmware(id, payload);

    case "stage_patched_brn":
      return handleStagePatchedBrn(id, payload);

    case "stage_recovery_brn":
      return handleStageRecoveryBrn(id, payload);

    case "stage_factory_restore":
      return handleStageFactoryRestore(id, payload);

    case "verify_brn_readback": {
      const readback = await verifyBrnReadbackFile(
        id,
        payload.file,
        payload.expectedSha256Hex,
        0,
        1,
        "Re-reading file from SD card to verify every byte…",
      );
      return { readback };
    }

    case "verify_exact_readback":
      await verifyExactReadbackFile(
        id,
        payload.file,
        payload.expectedSize,
        payload.expectedSha256Hex,
        0,
        1,
        "Re-reading original firmware from SD card…",
      );
      return { verified: true };

    case "plan_tier0_usb":
      return JSON.parse(plan_tier0_usb_json(Boolean(payload.enable), Boolean(payload.triggerCapture)));

    case "verify_tier0_raw": {
      const rawBytes = new Uint8Array(await payload.file.arrayBuffer());
      return JSON.parse(verify_tier0_raw_json(rawBytes));
    }

    case "plan_tier1_dump_usb":
      return JSON.parse(plan_tier1_dump_usb_json(Boolean(payload.useLinux5Fallback)));

    case "evaluate_and_plan_path_2b":
      return JSON.parse(evaluate_and_plan_path_2b_json(JSON.stringify(payload)));

    case "expected_hdr3_restore_files":
      return JSON.parse(expected_hdr3_restore_files_json(String(payload.manifestJson || "")));

    case "hash_and_verify_hdr3_files": {
      const c = await ensureReady();
      const manifestJson = String(payload.manifestJson || "");
      const entries = Array.isArray(payload.entries) ? payload.entries : [];
      const isReadback = Boolean(payload.isReadback);
      const observed = [];
      for (let i = 0; i < entries.length; i += 1) {
        const item = entries[i];
        if (!item || !item.file) continue;
        emitProgress(
          id,
          entries.length > 0 ? i / entries.length : 0,
          isReadback
            ? `Verifying restored calibration (${i + 1}/${entries.length})…`
            : `Checking calibration file on SD card (${i + 1}/${entries.length})…`,
        );
        const dig = await digestBlob(item.file, false, c.stream_chunk_size);
        observed.push({
          vfs_path: String(item.vfsPath || ""),
          size: Number(dig.size),
          sha256: String(dig.sha256),
        });
      }
      const receipt = JSON.parse(
        verify_hdr3_restore_files_json(manifestJson, JSON.stringify(observed), isReadback),
      );
      emitProgress(id, 1, "Calibration files verified.");
      return { ...receipt, observed };
    }

    case "plan_hdr3_restore_usb":
      return JSON.parse(
        plan_hdr3_restore_usb_json(
          String(payload.manifestJson || ""),
          JSON.stringify(Array.isArray(payload.observedSdSources) ? payload.observedSdSources : []),
        ),
      );

    case "parse_g_dbg":
      return JSON.parse(parse_g_dbg(new Uint8Array(payload.bytes)));

    case "parse_mtd_done":
      return JSON.parse(parse_mtd_done_json(String(payload.doneText || "")));

    case "verify_and_pack_backup":
      return handleVerifyAndPackBackup(id, payload);

    case "import_backup_zip":
      return handleImportBackupZip(id, payload);

    case "verify_backup_manifest":
      return JSON.parse(verify_backup_manifest_json(String(payload.manifestJson || "")));

    case "inspect_calibration_file":
      return handleInspectCalibrationFile(payload);

    case "inspect_raw_trailer": {
      const bytes = new Uint8Array(await payload.file.arrayBuffer());
      return JSON.parse(inspect_raw_trailer_json(bytes));
    }

    case "convert_raw_to_dng":
      return handleConvertRawToDng(id, payload);

    case "verify_dng_against_raw":
      return JSON.parse(
        verify_dng_against_raw_json(
          new Uint8Array(payload.dngBytes),
          new Uint8Array(payload.rawBytes),
          String(payload.rawDataUniqueIdHex || ""),
        ),
      );

    case "encode_icatch_trailer":
      return {
        trailer: encode_icatch_trailer_bytes(
          Number(payload.activeWidth),
          Number(payload.activeHeight),
          String(payload.cfa || "RGGB"),
        ),
      };

    default:
      throw codedError("E_IO", `Unknown worker action: ${action}`);
  }
}

self.addEventListener("message", async (event) => {
  const { id, action, payload } = event.data || {};
  if (typeof id !== "number" || typeof action !== "string") return;
  try {
    const out = await dispatch(id, action, payload);
    if (out && typeof out === "object" && Array.isArray(out.transfer) && "value" in out) {
      self.postMessage({ type: "result", id, ok: true, result: out.value }, out.transfer);
    } else {
      self.postMessage({ type: "result", id, ok: true, result: out });
    }
  } catch (err) {
    const coded = parseCodedError(err, "E_IO");
    self.postMessage({ type: "result", id, ok: false, error: coded });
  }
});
