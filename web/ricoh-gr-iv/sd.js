// File System Access API (`showDirectoryPicker`) helpers for Ricoh GR IV
// direct microSD writing, automatic post-write read-back SHA-256 verification,
// DCIM-safe GR/ENABLE.CFG updates, and 1-step stock restore.

const SYSTEM_ROOT_MARKERS = new Set([
  "bin",
  "sbin",
  "usr",
  "etc",
  "var",
  "proc",
  "sys",
  "dev",
  "system",
  "library",
  "applications",
  "windows",
  "program files",
  "program files (x86)",
  "programdata",
  "users",
  "home",
]);

export function supportsDirectoryPicker() {
  return (
    typeof window !== "undefined" &&
    window.isSecureContext === true &&
    typeof window.showDirectoryPicker === "function"
  );
}

export async function pickSdDirectory(mode = "readwrite") {
  return window.showDirectoryPicker({ mode });
}

export function isUserPickerCancel(err) {
  return Boolean(err && (err.name === "AbortError" || err.name === "NotAllowedError"));
}

function splitSafeRelPath(relPath) {
  if (typeof relPath !== "string" || !relPath || relPath.startsWith("/") || relPath.includes("\\")) {
    throw new Error(`Unsafe relative path: ${relPath}`);
  }
  const parts = relPath.split("/");
  if (parts.some((p) => !p || p === "." || p === ".." || p.includes("\0"))) {
    throw new Error(`Unsafe relative path: ${relPath}`);
  }
  return parts;
}

export async function listRootEntries(dirHandle) {
  const entries = [];
  for await (const [name, handle] of dirHandle.entries()) {
    entries.push({ name, isDir: handle.kind === "directory" });
  }
  return entries;
}

/**
 * Refuses obvious OS/system root directories so a mis-clicked folder picker
 * can never write firmware into `/` or `C:\`. Never modifies `DCIM/`.
 */
export async function assertSafeSdRoot(dirHandle) {
  const entries = await listRootEntries(dirHandle);
  let systemHits = 0;
  for (const e of entries) {
    if (e.isDir && SYSTEM_ROOT_MARKERS.has(e.name.toLowerCase())) {
      systemHits += 1;
    }
  }
  if (systemHits >= 2) {
    throw new Error(
      "Selected folder looks like an operating-system root directory, not a removable microSD card. Choose the top-level folder of your microSD card instead.",
    );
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
 * Removes a single file at `relPath` case-insensitively if present (never
 * touches `DCIM/` or any other directory). Returns `true` if a file was removed.
 */
export async function removeOptionalFileAtRelPath(rootHandle, relPath) {
  const parts = splitSafeRelPath(relPath);
  if (parts.some((p) => p.toLowerCase() === "dcim")) {
    throw new Error("Refusing to modify DCIM/");
  }
  const fileName = parts.pop();
  let dir = rootHandle;
  for (const seg of parts) {
    let next = null;
    for await (const [name, handle] of dir.entries()) {
      if (handle.kind === "directory" && name.toLowerCase() === seg.toLowerCase()) {
        next = handle;
        break;
      }
    }
    if (!next) return false;
    dir = next;
  }
  let removed = false;
  for await (const [name, handle] of dir.entries()) {
    if (handle.kind === "file" && name.toLowerCase() === fileName.toLowerCase()) {
      await dir.removeEntry(name);
      removed = true;
    }
  }
  return removed;
}

/**
 * Writes `bytes` to `relPath` in bounded chunks, flushes via `writable.close()`,
 * and re-opens a fresh `File` from the handle for post-write SHA-256 read-back.
 */
export async function writeBytesChunked(
  rootHandle,
  relPath,
  bytes,
  chunkSize = 2 * 1024 * 1024,
  onChunk = null,
) {
  const view = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const fileHandle = await getOrCreateFileAtRelPath(rootHandle, relPath);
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

export function safeEjectInstruction() {
  const ua = typeof navigator !== "undefined" ? navigator.userAgent || "" : "";
  if (/Mac OS X|Macintosh/i.test(ua)) {
    return "In Finder, click the Eject icon next to your microSD card and wait for it to disappear before removing it.";
  }
  if (/Windows/i.test(ua)) {
    return "Use Safely Remove Hardware (or right-click Eject in File Explorer) before removing your microSD card.";
  }
  if (/CrOS/i.test(ua)) {
    return "In the Files app, click Eject next to your microSD card before removing it.";
  }
  return "Always Eject / Safely Remove your microSD card in your system's file manager before removing it.";
}
