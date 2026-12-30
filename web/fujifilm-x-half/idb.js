// On-device IndexedDB convenience cache for verified per-camera calibration files and
// backup-manifest.json, keyed by SHA-256(COLD.BIN) (SPEC.md §8.2.1).
//
// IndexedDB is strictly a convenience cache for offline RAW -> DNG conversion: Gate G4 unlocks
// only after the mandatory full Tier-1 `x.5-backup-xhalf-*.zip` is saved, and users can wipe all cached
// profiles in one click ("Remove saved camera data").

const DB_NAME = "x5-camera-cache";
const DB_VERSION = 1;
const STORE_PROFILES = "camera_profiles";

function isAvailable() {
  return typeof indexedDB !== "undefined" && indexedDB !== null;
}

function openDb() {
  return new Promise((resolve, reject) => {
    if (!isAvailable()) {
      reject(new Error("IndexedDB is unavailable in this browser."));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_PROFILES)) {
        db.createObjectStore(STORE_PROFILES, { keyPath: "cameraFingerprint" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error("Could not open local camera cache."));
  });
}

function toStoredBytes(value) {
  if (!value) return null;
  if (value instanceof Uint8Array) {
    // Store an exact-length detached copy so caller buffers cannot alias the record.
    return value.slice();
  }
  if (value instanceof ArrayBuffer) {
    return new Uint8Array(value.slice(0));
  }
  return null;
}

export async function requestPersistentStorage() {
  try {
    if (navigator.storage && typeof navigator.storage.persist === "function") {
      return await navigator.storage.persist();
    }
  } catch {
    // Best-effort only; never blocks backup or conversion.
  }
  return false;
}

/**
 * Save or update a verified camera calibration record keyed by `cameraFingerprint`.
 * All binary blobs (`lsciqBytes`, optional `leniqBytes` and defect-pixel maps) must already have
 * passed `fujifilm-x-half-wasm` FIF1 / BackupManifest verification before calling.
 */
export async function saveCameraProfile(profile) {
  if (!profile || typeof profile.cameraFingerprint !== "string" || !profile.cameraFingerprint) {
    throw new Error("Missing camera fingerprint for local profile cache.");
  }
  const db = await openDb();
  try {
    const existing = await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_PROFILES, "readonly");
      const req = tx.objectStore(STORE_PROFILES).get(profile.cameraFingerprint);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });

    const shortId = profile.cameraFingerprint.slice(0, 8);
    const record = {
      cameraFingerprint: profile.cameraFingerprint,
      shortId,
      label:
        (typeof profile.label === "string" && profile.label.trim()) ||
        (existing && existing.label) ||
        `Fujifilm X half (${shortId})`,
      savedAtUtc: new Date().toISOString(),
      hasCalibratedLsc: Boolean(profile.hasCalibratedLsc),
      lsciqBytes: toStoredBytes(profile.lsciqBytes) ?? existing?.lsciqBytes ?? null,
      leniqBytes: toStoredBytes(profile.leniqBytes) ?? existing?.leniqBytes ?? null,
      deftpxl0Bytes: toStoredBytes(profile.deftpxl0Bytes) ?? existing?.deftpxl0Bytes ?? null,
      deftpxl1Bytes: toStoredBytes(profile.deftpxl1Bytes) ?? existing?.deftpxl1Bytes ?? null,
      bpcapBytes: toStoredBytes(profile.bpcapBytes) ?? existing?.bpcapBytes ?? null,
      manifestJson:
        typeof profile.manifestJson === "string"
          ? profile.manifestJson
          : (existing?.manifestJson ?? null),
    };

    await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_PROFILES, "readwrite");
      tx.objectStore(STORE_PROFILES).put(record);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error || new Error("Could not save camera calibration locally."));
      tx.onabort = () => reject(tx.error || new Error("Local calibration save was aborted."));
    });

    await requestPersistentStorage();
    return summarizeRecord(record);
  } finally {
    db.close();
  }
}

function summarizeRecord(rec) {
  return {
    cameraFingerprint: rec.cameraFingerprint,
    shortId: rec.shortId || rec.cameraFingerprint.slice(0, 8),
    label: rec.label || `Fujifilm X half (${rec.cameraFingerprint.slice(0, 8)})`,
    savedAtUtc: rec.savedAtUtc || null,
    hasLsciq: rec.lsciqBytes instanceof Uint8Array && rec.lsciqBytes.byteLength > 0,
    lsciqSize: rec.lsciqBytes instanceof Uint8Array ? rec.lsciqBytes.byteLength : 0,
    hasCalibratedLsc: Boolean(rec.hasCalibratedLsc),
    hasLeniq: rec.leniqBytes instanceof Uint8Array && rec.leniqBytes.byteLength > 0,
    leniqSize: rec.leniqBytes instanceof Uint8Array ? rec.leniqBytes.byteLength : 0,
    hasManifest: typeof rec.manifestJson === "string" && rec.manifestJson.length > 0,
  };
}

export async function listCameraProfiles() {
  if (!isAvailable()) return [];
  let db;
  try {
    db = await openDb();
  } catch {
    return [];
  }
  try {
    const rows = await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_PROFILES, "readonly");
      const req = tx.objectStore(STORE_PROFILES).getAll();
      req.onsuccess = () => resolve(req.result || []);
      req.onerror = () => reject(req.error);
    });
    return rows
      .map(summarizeRecord)
      .sort((a, b) => String(b.savedAtUtc || "").localeCompare(String(a.savedAtUtc || "")));
  } finally {
    db.close();
  }
}

export async function getCameraProfile(cameraFingerprint) {
  if (!isAvailable() || !cameraFingerprint) return null;
  const db = await openDb();
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_PROFILES, "readonly");
      const req = tx.objectStore(STORE_PROFILES).get(cameraFingerprint);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });
  } finally {
    db.close();
  }
}

export async function renameCameraProfile(cameraFingerprint, newLabel) {
  const cleaned = String(newLabel || "").trim().slice(0, 64);
  if (!cleaned) return null;
  const rec = await getCameraProfile(cameraFingerprint);
  if (!rec) return null;
  rec.label = cleaned;
  return saveCameraProfile(rec);
}

export async function clearAllCameraProfiles() {
  if (!isAvailable()) return;
  const db = await openDb();
  try {
    await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_PROFILES, "readwrite");
      tx.objectStore(STORE_PROFILES).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}
