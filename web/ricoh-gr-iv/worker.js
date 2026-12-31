// Dedicated Web Worker hosting `ricoh-gr-iv-wasm` so SHA-256 verification,
// stock backup ZIP creation, RELC LZSS + SquashFS 4.0 LZ4 patching, and
// I1-I6 auditing never block the main UI thread. Zero uploads; fetches only
// same-origin precached clean-room AF artifacts.

import init, {
  build_release,
  changelog_markdown,
  compute_sha256_hex,
  create_stock_backup,
  evaluate_preflight_json,
  extract_verified_stock_restore,
  generate_enable_cfg_json,
  inspect_firmware_json,
  pinned_patch_bundle_json,
  release_metadata_json,
  verify_enable_cfg_json,
  verify_patch_bundle_json,
} from "./pkg/ricoh_gr_iv_wasm.js";
import { SITE_CONFIG } from "./config.js";

let initPromise = null;
let stockBytes = null;
let stockAccepted = false;
let backupVerifiedSha = null;
let afpackBytes = null;
let weightsBytes = null;

async function ensureInit() {
  if (!initPromise) {
    initPromise = init();
  }
  await initPromise;
}

async function fetchSameOriginBytes(relUrl, label) {
  const url = new URL(relUrl, self.location.href);
  if (url.origin !== self.location.origin) {
    throw new Error(`Refusing cross-origin fetch for ${label}`);
  }
  const resp = await fetch(url.toString(), { credentials: "same-origin" });
  if (!resp.ok) {
    throw new Error(`Failed to load local ${label} (HTTP ${resp.status})`);
  }
  return new Uint8Array(await resp.arrayBuffer());
}

async function ensureAfArtifacts() {
  if (!afpackBytes || !weightsBytes) {
    const [pack, weights] = await Promise.all([
      fetchSameOriginBytes(SITE_CONFIG.afpackUrl, "clean-room AF bundle"),
      fetchSameOriginBytes(SITE_CONFIG.weightsUrl, "PersonHead-Nano Q7 weights"),
    ]);
    afpackBytes = pack;
    weightsBytes = weights;
  }
}

function postProgress(id, stage, detail) {
  self.postMessage({ id, type: "progress", stage, detail });
}

self.addEventListener("message", async (event) => {
  const msg = event.data;
  if (!msg || typeof msg.id !== "number") return;
  const { id, op, payload } = msg;

  try {
    await ensureInit();
    switch (op) {
      case "init": {
        const metadata = JSON.parse(release_metadata_json());
        const changelog = changelog_markdown();
        let pinnedBundle = null;
        let pinnedBundleJson = null;
        try {
          pinnedBundleJson = pinned_patch_bundle_json();
          pinnedBundle = JSON.parse(pinnedBundleJson);
        } catch {
          pinnedBundle = null;
        }
        self.postMessage({
          id,
          type: "ok",
          result: { metadata, changelog, pinnedBundle, pinnedBundleJson },
        });
        break;
      }

      case "inspect_stock": {
        const bytes = new Uint8Array(payload.buffer);
        postProgress(id, "inspect", "Checking SHA-256 and container header locally…");
        const info = JSON.parse(inspect_firmware_json(bytes));
        backupVerifiedSha = null;
        if (info.accepted_as_stock) {
          stockBytes = bytes;
          stockAccepted = true;
        } else {
          stockBytes = null;
          stockAccepted = false;
        }
        self.postMessage({ id, type: "ok", result: info });
        break;
      }

      case "clear_stock": {
        stockBytes = null;
        stockAccepted = false;
        backupVerifiedSha = null;
        self.postMessage({ id, type: "ok", result: true });
        break;
      }

      case "create_backup": {
        if (!stockAccepted || !stockBytes) {
          throw new Error("Load and verify official stock Ricoh GR IV v1.21 firmware first.");
        }
        postProgress(id, "backup", "Verifying all 13 stock partitions and building backup ZIP…");
        const handle = create_stock_backup(stockBytes);
        try {
          const filename = handle.filename();
          const zipSha256 = handle.zip_sha256();
          const stockPackedSha256 = handle.stock_packed_sha256();
          const out = handle.take_bytes();
          backupVerifiedSha = stockPackedSha256;
          self.postMessage(
            {
              id,
              type: "ok",
              result: {
                filename,
                zipSha256,
                stockPackedSha256,
                byteLen: out.byteLength,
                buffer: out.buffer,
              },
            },
            [out.buffer],
          );
        } finally {
          handle.free();
        }
        break;
      }

      case "verify_saved_backup": {
        const bytes = new Uint8Array(payload.buffer);
        const zipSha256 = compute_sha256_hex(bytes);
        const info = JSON.parse(inspect_firmware_json(bytes));
        self.postMessage({
          id,
          type: "ok",
          result: {
            zipSha256,
            byteLen: bytes.byteLength,
            acceptedAsStock: Boolean(info.accepted_as_stock),
            kind: info.kind,
            packedSha256: info.packed_sha256,
            message: info.message,
          },
        });
        break;
      }

      case "build_release": {
        if (!stockAccepted || !stockBytes) {
          throw new Error("Load and verify official stock Ricoh GR IV v1.21 firmware first.");
        }
        if (!backupVerifiedSha || payload.backupDownloaded !== true) {
          throw new Error("Save and verify your mandatory stock v1.21 backup before building.");
        }
        postProgress(id, "artifacts", "Loading pinned clean-room autofocus bundle…");
        await ensureAfArtifacts();
        postProgress(
          id,
          "patch",
          "Patching RTOS & INITFS, repacking, decoding back, and running I1–I6 safety audit…",
        );
        const t0 = performance.now();
        const handle = build_release(
          stockBytes,
          afpackBytes,
          weightsBytes,
          JSON.stringify(payload.enableConfig),
          true,
        );
        const elapsedMs = Math.round(performance.now() - t0);
        try {
          const receiptJson = handle.receipt_json();
          const patchBundleJson = handle.patch_bundle_json();
          const enableCfg = handle.enable_cfg();
          const readme = handle.readme();
          const packed = handle.take_packed_bytes();
          const bufferReadbackSha256 = compute_sha256_hex(packed);
          self.postMessage(
            {
              id,
              type: "ok",
              result: {
                elapsedMs,
                packedLen: packed.byteLength,
                bufferReadbackSha256,
                receiptJson,
                patchBundleJson,
                enableCfg,
                readme,
                buffer: packed.buffer,
              },
            },
            [packed.buffer],
          );
        } finally {
          handle.free();
        }
        break;
      }

      case "generate_enable_cfg": {
        const c = payload;
        const bundle = JSON.parse(
          generate_enable_cfg_json(
            Boolean(c.enable),
            Boolean(c.af),
            Boolean(c.instant_ui),
            Boolean(c.battery),
            Boolean(c.wifi),
          ),
        );
        self.postMessage({ id, type: "ok", result: bundle });
        break;
      }

      case "verify_enable_cfg": {
        const bytes = new Uint8Array(payload.buffer);
        const parsed = JSON.parse(verify_enable_cfg_json(bytes));
        self.postMessage({ id, type: "ok", result: parsed });
        break;
      }

      case "evaluate_preflight": {
        const report = JSON.parse(evaluate_preflight_json(JSON.stringify(payload)));
        self.postMessage({ id, type: "ok", result: report });
        break;
      }

      case "verify_patch_bundle": {
        const audit = JSON.parse(verify_patch_bundle_json(payload.json));
        self.postMessage({ id, type: "ok", result: audit });
        break;
      }

      case "sha256": {
        const bytes = new Uint8Array(payload.buffer);
        const sha256 = compute_sha256_hex(bytes);
        self.postMessage({ id, type: "ok", result: { sha256, byteLen: bytes.byteLength } });
        break;
      }

      case "verify_restore": {
        const bytes = new Uint8Array(payload.buffer);
        postProgress(id, "restore", "Verifying official stock v1.21 checksums and all 13 partitions…");
        const out = extract_verified_stock_restore(bytes);
        const sha256 = compute_sha256_hex(out);
        self.postMessage(
          {
            id,
            type: "ok",
            result: { sha256, byteLen: out.byteLength, buffer: out.buffer },
          },
          [out.buffer],
        );
        break;
      }

      default:
        throw new Error(`Unknown worker operation: ${String(op)}`);
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    self.postMessage({ id, type: "err", error: message });
  }
});
