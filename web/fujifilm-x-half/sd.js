// File System Access API (`showDirectoryPicker` / `showSaveFilePicker`) helpers and universal
// download/file-picker fallback for SD-card staging, `G6` read-back, backup ingestion, and
// read-only `DCIM/` photo discovery (SPEC.md §8.2.1, §8.4).

export function supportsDirectoryPicker() {
  return (
    typeof window !== "undefined" &&
    window.isSecureContext === true &&
    typeof window.showDirectoryPicker === "function"
  );
}

export function supportsSaveFilePicker() {
  return (
    typeof window !== "undefined" &&
    window.isSecureContext === true &&
    typeof window.showSaveFilePicker === "function"
  );
}

export async function pickSdDirectory(mode = "readwrite") {
  return window.showDirectoryPicker({ mode });
}

export async function pickZipSaveHandle(suggestedName) {
  return window.showSaveFilePicker({
    suggestedName,
    types: [
      {
        description: "x.5 Camera Safety Backup (.zip)",
        accept: { "application/zip": [".zip"] },
      },
    ],
  });
}

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.rel = "noopener";
  document.body.appendChild(link);
  link.click();
  link.remove();
  // Keep the object URL alive briefly so large streaming downloads start reliably on all browsers.
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

export async function listRootEntryNames(dirHandle) {
  const names = [];
  for await (const [name] of dirHandle.entries()) {
    names.push(name);
  }
  return names;
}

async function resolveSubdir(rootHandle, segments, create) {
  let current = rootHandle;
  for (const seg of segments) {
    current = await current.getDirectoryHandle(seg, { create });
  }
  return current;
}

export async function getOrCreateFileAtRelPath(rootHandle, relPath) {
  const parts = relPath.split("/").filter(Boolean);
  const fileName = parts.pop();
  const dir = parts.length > 0 ? await resolveSubdir(rootHandle, parts, true) : rootHandle;
  return dir.getFileHandle(fileName, { create: true });
}

export async function getOptionalFileAtRelPath(rootHandle, relPath) {
  const parts = relPath.split("/").filter(Boolean);
  const fileName = parts.pop();
  // Walk directories and match final file case-insensitively (FAT32/exFAT uppercases 8.3 names).
  let dir = rootHandle;
  for (const seg of parts) {
    let next = null;
    for await (const [name, handle] of dir.entries()) {
      if (handle.kind === "directory" && name.toLowerCase() === seg.toLowerCase()) {
        next = handle;
        break;
      }
    }
    if (!next) return null;
    dir = next;
  }
  for await (const [name, handle] of dir.entries()) {
    if (handle.kind === "file" && name.toLowerCase() === fileName.toLowerCase()) {
      return handle.getFile();
    }
  }
  return null;
}

export async function writeBytesAndReadBack(rootHandle, relPath, bytes) {
  const handle = await getOrCreateFileAtRelPath(rootHandle, relPath);
  const writable = await handle.createWritable();
  try {
    await writable.write(bytes);
    await writable.close();
  } catch (err) {
    try {
      await writable.abort();
    } catch {
      // Ignore abort error.
    }
    throw err;
  }
  // Gate G6 discipline: re-open a fresh File from the committed handle and return its raw bytes.
  const fresh = await handle.getFile();
  return new Uint8Array(await fresh.arrayBuffer());
}

export async function removeRootFilesCaseInsensitive(rootHandle, targetNames) {
  const lowerTargets = new Set(targetNames.map((n) => n.toLowerCase()));
  const removed = [];
  for await (const [name, handle] of rootHandle.entries()) {
    if (handle.kind === "file" && lowerTargets.has(name.toLowerCase())) {
      await rootHandle.removeEntry(name);
      removed.push(name);
    }
  }
  return removed;
}

export async function removeBackupStagingFolder(rootHandle) {
  for await (const [name, handle] of rootHandle.entries()) {
    if (handle.kind === "directory" && name.toLowerCase() === "x5_backup") {
      await rootHandle.removeEntry(name, { recursive: true });
      return true;
    }
  }
  return false;
}

/**
 * Remove a newly created empty/partial 0-byte root file stub left behind when `getFileHandle(...,
 * { create: true })` succeeded but streaming staging subsequently threw or aborted.
 */
export async function removeEmptyRootFileIfPresent(rootHandle, fileName) {
  try {
    const handle = await rootHandle.getFileHandle(fileName, { create: false });
    const file = await handle.getFile();
    if (file.size === 0) {
      await rootHandle.removeEntry(fileName);
    }
  } catch {
    // Best-effort cleanup; preserve the original staging error.
  }
}

/**
 * Clear any stale `X5_BACKUP/VFS_VERIFY/` folder on the SD card and create clean subdirectories
 * so Path R3 post-copy NAND read-back cannot inherit stale calibration files.
 */
export async function resetHdr3VerifyFolder(rootHandle) {
  const backupDir = await rootHandle.getDirectoryHandle("X5_BACKUP", { create: true });
  for await (const [name, handle] of backupDir.entries()) {
    if (handle.kind === "directory" && name.toLowerCase() === "vfs_verify") {
      await backupDir.removeEntry(name, { recursive: true });
    }
  }
  await resolveSubdir(backupDir, ["VFS_VERIFY", "A", "RO_RES", "IQ"], true);
  await resolveSubdir(backupDir, ["VFS_VERIFY", "B", "USER_RES"], true);
}

/** Remove `X5_BACKUP/VFS_VERIFY/` after successful Path R3 read-back verification. */
export async function removeHdr3VerifyFolder(rootHandle) {
  try {
    const backupDir = await rootHandle.getDirectoryHandle("X5_BACKUP", { create: false });
    for await (const [name, handle] of backupDir.entries()) {
      if (handle.kind === "directory" && name.toLowerCase() === "vfs_verify") {
        await backupDir.removeEntry(name, { recursive: true });
      }
    }
  } catch {
    // Best-effort cleanup.
  }
}

/**
 * Step 1: Prepare an SD card with canonical `EnableTest.txt` (2 B) and read-only
 * `X5_BACKUP/dump_mtd.sh`, checking root cleanliness first and verifying exact G6 read-back via
 * the `fujifilm-x-half-wasm` worker.
 */
export async function prepareSdCard(dirHandle, workerCall, { removeStaleUpdateFiles = false } = {}) {
  const assets = await workerCall("get_sd_prep_assets");
  if (removeStaleUpdateFiles) {
    await removeRootFilesCaseInsensitive(dirHandle, ["FPUPDATE.DAT", "firmware.brn"]);
  }
  const entryNames = await listRootEntryNames(dirHandle);
  await workerCall("check_sd_root_clean", { entryNames });

  const enableTestRb = await writeBytesAndReadBack(
    dirHandle,
    assets.enableTestFilename,
    assets.enableTestBytes,
  );
  const dumpMtdRb = await writeBytesAndReadBack(
    dirHandle,
    assets.dumpMtdRelPath,
    assets.dumpMtdBytes,
  );
  await workerCall("verify_sd_prep_readback", {
    enableTestBytes: enableTestRb,
    dumpMtdBytes: dumpMtdRb,
  });
  return {
    enableTestFilename: assets.enableTestFilename,
    dumpMtdRelPath: assets.dumpMtdRelPath,
  };
}

/**
 * Step 3: Collect read-only File references from `X5_BACKUP/` on the mounted SD card for
 * constant-RAM verification and `.zip` export inside `worker.js`.
 */
export async function collectSdBackupFiles(dirHandle, constants, workerCall) {
  // Accept either the SD card root (containing `X5_BACKUP/`) or the `X5_BACKUP/` folder itself.
  const hasRootPrefix = Boolean(await getOptionalFileAtRelPath(dirHandle, "X5_BACKUP/MTD/DONE"));
  const hasDirectMtd =
    !hasRootPrefix && Boolean(await getOptionalFileAtRelPath(dirHandle, "MTD/DONE"));
  const prefix = hasRootPrefix ? "X5_BACKUP/" : hasDirectMtd ? "" : "X5_BACKUP/";

  const allVfs = [
    ...constants.hdr3_specs.map((s) => ({
      vfsPath: s.vfs_path,
      relPath: s.backup_rel_path,
      twoPass: s.two_pass_critical,
    })),
    ...constants.extra_vfs_specs.map((s) => ({
      vfsPath: s.vfs_path,
      relPath: s.backup_rel_path,
      twoPass: s.two_pass_critical,
    })),
  ];

  const pass1Entries = [];
  const pass2Entries = [];
  for (const spec of allVfs) {
    const f1 = await getOptionalFileAtRelPath(dirHandle, `${prefix}VFS/${spec.relPath}`);
    if (f1) {
      pass1Entries.push({ vfsPath: spec.vfsPath, relPath: spec.relPath, file: f1 });
    }
    if (spec.twoPass) {
      const f2 = await getOptionalFileAtRelPath(dirHandle, `${prefix}VFS_P2/${spec.relPath}`);
      if (f2) {
        pass2Entries.push({ vfsPath: spec.vfsPath, relPath: spec.relPath, file: f2 });
      }
    }
  }

  const fw1File = await getOptionalFileAtRelPath(dirHandle, `${prefix}NAND/FW1.BIN`);
  if (!fw1File) {
    const err = new Error(
      "Could not find X5_BACKUP/NAND/FW1.BIN on this SD card. Make sure the camera backup step completed and you selected the top level of the SD card.",
    );
    err.code = "E_BACKUP_MISSING_FILE";
    throw err;
  }

  const doneFile = await getOptionalFileAtRelPath(dirHandle, `${prefix}MTD/DONE`);
  if (!doneFile) {
    const err = new Error(
      "The camera's full flash snapshot did not finish yet (X5_BACKUP/MTD/DONE is missing). Re-run the camera backup step and wait for it to complete before removing the card.",
    );
    err.code = "E_BACKUP_MTD_MISMATCH";
    throw err;
  }
  const mtdDoneText = await doneFile.text();
  const doneParsed = await workerCall("parse_mtd_done", { doneText: mtdDoneText });

  const sumsFile = await getOptionalFileAtRelPath(
    dirHandle,
    `${prefix}MTD/${doneParsed.sums_filename}`,
  );
  if (!sumsFile) {
    const err = new Error(
      `Missing camera verification receipt (X5_BACKUP/MTD/${doneParsed.sums_filename}) on the SD card.`,
    );
    err.code = "E_BACKUP_MTD_MISMATCH";
    throw err;
  }
  const mtdSumsText = await sumsFile.text();

  const mtdMetaEntries = [];
  for (const metaName of constants.mtd_meta_files) {
    const mf = await getOptionalFileAtRelPath(dirHandle, `${prefix}MTD/${metaName}`);
    if (mf) {
      mtdMetaEntries.push({ name: metaName, bytes: new Uint8Array(await mf.arrayBuffer()) });
    }
  }

  // Locate every `mtd<N>.bin` file present under `MTD/`.
  let mtdDir = dirHandle;
  for (const seg of `${prefix}MTD`.split("/").filter(Boolean)) {
    for await (const [name, handle] of mtdDir.entries()) {
      if (handle.kind === "directory" && name.toLowerCase() === seg.toLowerCase()) {
        mtdDir = handle;
        break;
      }
    }
  }
  const mtdBinEntries = [];
  for await (const [name, handle] of mtdDir.entries()) {
    if (handle.kind === "file" && /^mtd\d+\.bin$/i.test(name)) {
      mtdBinEntries.push({ name: name.toLowerCase(), file: await handle.getFile() });
    }
  }
  mtdBinEntries.sort((a, b) => a.name.localeCompare(b.name, "en", { numeric: true }));

  return {
    pass1Entries,
    pass2Entries,
    fw1File,
    mtdDoneText,
    mtdSumsName: doneParsed.sums_filename,
    mtdSumsText,
    mtdMetaEntries,
    mtdBinEntries,
  };
}

/**
 * Step 5: Read-only discovery of `.RAW`, `.JPG`/`.JPEG`, and `.DAK` captures from an SD card root
 * (scanning `DCIM/*`) or any user-selected photo folder. Never modifies or deletes source files.
 */
export async function scanPhotoDirectoryReadOnly(dirHandle) {
  const files = [];
  const collectFlat = async (folder, prefix) => {
    for await (const [name, handle] of folder.entries()) {
      if (handle.kind === "file" && /\.(raw|dak|jpe?g)$/i.test(name)) {
        const file = await handle.getFile();
        files.push({ file, groupKey: `${prefix}${stemOf(name).toUpperCase()}`, name });
      }
    }
  };

  let dcim = null;
  for await (const [name, handle] of dirHandle.entries()) {
    if (handle.kind === "directory" && name.toLowerCase() === "dcim") {
      dcim = handle;
      break;
    }
  }

  if (dcim) {
    for await (const [subName, subHandle] of dcim.entries()) {
      if (subHandle.kind === "directory") {
        await collectFlat(subHandle, `${subName.toUpperCase()}/`);
      }
    }
  }
  await collectFlat(dirHandle, "");
  return files;
}

export function stemOf(filename) {
  const base = String(filename || "")
    .split(/[\\/]/)
    .pop();
  const dot = base.lastIndexOf(".");
  return dot > 0 ? base.slice(0, dot) : base;
}

export async function fileExistsInDirectory(dirHandle, filename) {
  const target = filename.toLowerCase();
  for await (const [name, handle] of dirHandle.entries()) {
    if (handle.kind === "file" && name.toLowerCase() === target) {
      return true;
    }
  }
  return false;
}

export async function writeDngToDirectory(dirHandle, filename, dngBytes) {
  const handle = await dirHandle.getFileHandle(filename, { create: true });
  const writable = await handle.createWritable();
  try {
    await writable.write(dngBytes);
    await writable.close();
  } catch (err) {
    try {
      await writable.abort();
    } catch {
      // Ignore abort error.
    }
    throw err;
  }
}

/** OS-specific plain-English safe-eject reminder after SD-card writes (SPEC.md §8.2.1). */
export function safeEjectInstruction(osFamily) {
  switch (String(osFamily || "").toLowerCase()) {
    case "macos":
      return "In Finder, click the Eject icon next to your SD card and wait for it to disappear before pulling the card out.";
    case "chromeos":
      return "In the Files app, click the Eject button next to your SD card before removing it.";
    case "android":
      return "In your Files app or notification shade, tap Eject / Unmount for the SD card reader before unplugging it.";
    case "linux":
      return "Click Eject / Safely Remove next to your SD card in your file manager and wait for it to unmount before removing it.";
    default:
      return "Always Eject / Safely Remove your SD card in your system's file manager before pulling it out.";
  }
}
