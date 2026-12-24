// File System Access API (`showDirectoryPicker` / `showSaveFilePicker`) helpers
// and universal download fallback for Ricoh GR SD / microSD staging, streaming
// readback SHA-256 verification, factory restore, and DCIM-safe cleanup.

const ALLOWED_MANAGED_DIRS = new Set(["gr", "gr_backup"]);
const ROOT_FW_RE = /^fwdc[a-z0-9]{0,8}\.bin$/i;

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

export async function pickZipSaveHandle(suggestedName, description = "GR Archive (.zip)") {
  return window.showSaveFilePicker({
    suggestedName,
    types: [
      {
        description,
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
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

function splitSafeRelPath(relPath) {
  if (typeof relPath !== "string" || !relPath || relPath.startsWith("/") || relPath.includes("\\")) {
    throw new Error(`[E_SD_PATH_INVALID] unsafe relative path: ${relPath}`);
  }
  const parts = relPath.split("/");
  if (parts.some((p) => !p || p === "." || p === ".." || p.includes("\0"))) {
    throw new Error(`[E_SD_PATH_INVALID] unsafe relative path: ${relPath}`);
  }
  return parts;
}

export async function listRootEntries(dirHandle) {
  const entries = [];
  for await (const [name, handle] of dirHandle.entries()) {
    entries.push({ name, is_dir: handle.kind === "directory" });
  }
  return entries;
}

async function resolveSubdir(rootHandle, segments, create) {
  let current = rootHandle;
  for (const seg of segments) {
    current = await current.getDirectoryHandle(seg, { create });
  }
  return current;
}

export async function getOrCreateFileAtRelPath(rootHandle, relPath) {
  const parts = splitSafeRelPath(relPath);
  const fileName = parts.pop();
  const dir = parts.length > 0 ? await resolveSubdir(rootHandle, parts, true) : rootHandle;
  return dir.getFileHandle(fileName, { create: true });
}

export async function getOptionalFileAtRelPath(rootHandle, relPath) {
  const parts = splitSafeRelPath(relPath);
  const fileName = parts.pop();
  // Case-insensitive walk for FAT32 / exFAT cards.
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

/**
 * Writes `bytes` to `relPath` in bounded chunks, closes/commits the writable,
 * and re-opens a fresh `File` from the handle for SHA-256 readback verification.
 */
export async function writeBytesToHandle(fileHandle, bytes, chunkSize = 2 * 1024 * 1024, onChunk) {
  const view = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const writable = await fileHandle.createWritable();
  try {
    let written = 0;
    while (written < view.byteLength) {
      const end = Math.min(written + chunkSize, view.byteLength);
      await writable.write(view.subarray(written, end));
      written = end;
      if (onChunk) onChunk(written, view.byteLength);
    }
    await writable.close();
  } catch (err) {
    try {
      await writable.abort();
    } catch {
      // Preserve the original write failure.
    }
    throw err;
  }
  return fileHandle.getFile();
}

export async function writeBytesChunked(rootHandle, relPath, bytes, chunkSize, onChunk) {
  const handle = await getOrCreateFileAtRelPath(rootHandle, relPath);
  return writeBytesToHandle(handle, bytes, chunkSize, onChunk);
}

/**
 * Removes a newly created 0-byte root stub left behind when writing aborted.
 */
export async function removeEmptyRootFileIfPresent(rootHandle, fileName) {
  if (!ROOT_FW_RE.test(fileName)) return;
  try {
    const handle = await rootHandle.getFileHandle(fileName, { create: false });
    const file = await handle.getFile();
    if (file.size === 0) {
      await rootHandle.removeEntry(fileName);
    }
  } catch {
    // Best-effort cleanup; preserve original error.
  }
}

/**
 * Executes an allowlist-only cleanup plan returned by `gr-fw::plan_sd_cleanup`.
 * Defense-in-depth refuses any entry outside `fwdc*.bin`, `GR/`, or `GR_BACKUP/`,
 * so `DCIM/` and user files can never be deleted.
 */
export async function applyCleanupPlan(rootHandle, plan) {
  const removedFiles = [];
  const removedDirs = [];

  for (const name of plan.remove_files || []) {
    if (!ROOT_FW_RE.test(name) || name.includes("/") || name.includes("\\")) {
      throw new Error(`[E_SD_PATH_INVALID] refusing to remove non-allowlisted file: ${name}`);
    }
    await rootHandle.removeEntry(name);
    removedFiles.push(name);
  }

  for (const name of plan.remove_dirs || []) {
    if (!ALLOWED_MANAGED_DIRS.has(name.toLowerCase())) {
      throw new Error(`[E_SD_PATH_INVALID] refusing to remove non-allowlisted folder: ${name}`);
    }
    await rootHandle.removeEntry(name, { recursive: true });
    removedDirs.push(name);
  }

  return {
    removedFiles,
    removedDirs,
    preservedCount: plan.preserved_count ?? 0,
  };
}

/** Plain-English safe-eject reminder after SD / microSD writes. */
export function safeEjectInstruction(osFamily, cardKind = "SD") {
  const card = cardKind === "microSD" ? "microSD card" : "SD card";
  switch (String(osFamily || "").toLowerCase()) {
    case "macos":
      return `In Finder, click the Eject icon next to your ${card} and wait for it to disappear before pulling it out.`;
    case "windows":
      return `Use Safely Remove Hardware (or right-click Eject in File Explorer) before removing your ${card}.`;
    case "chromeos":
      return `In the Files app, click the Eject button next to your ${card} before removing it.`;
    case "android":
      return `In your Files app or notification shade, tap Eject / Unmount before unplugging your ${card} reader.`;
    case "linux":
      return `Click Eject / Safely Remove next to your ${card} in your file manager and wait for it to unmount before removing it.`;
    default:
      return `Always Eject / Safely Remove your ${card} in your system's file manager before pulling it out.`;
  }
}
