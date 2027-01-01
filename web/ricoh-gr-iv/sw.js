// Offline-first, subpath-safe Service Worker for the Ricoh GR IV patcher PWA.
//
// Invariants:
// 1. All precached URLs are strictly relative (`./...`) so the bundle works
//    under `https://libimg.github.io/camera/ricoh-gr-iv/` or any root origin.
// 2. Never calls `skipWaiting()` automatically during `install`; waits for an
//    explicit user click on "Update available" so active builds are never cut.
// 3. Never caches user firmware, backups, photos, or cross-origin requests.

const CACHE_PREFIX = "ricoh-gr-iv-pwa-";
const CACHE_NAME = "ricoh-gr-iv-pwa-v1.21-gr4.2-wizard2";

const PRECACHE_ASSETS = [
  "./",
  "./index.html",
  "./styles.css",
  "./config.js",
  "./app.js",
  "./sd.js",
  "./worker.js",
  "./manifest.webmanifest",
  "./icons/icon.svg",
  "./icons/icon-maskable.svg",
  "./icons/icon-180.png",
  "./icons/icon-192.png",
  "./icons/icon-512.png",
  "./icons/icon-maskable-512.png",
  "./pkg/ricoh_gr_iv_wasm.js",
  "./pkg/ricoh_gr_iv_wasm_bg.wasm",
  "./ricoh-gr-iv-v1.21-gr4.1.afpack",
  "./person_head_nano_v1.q7",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then(async (cache) => {
      const requests = PRECACHE_ASSETS.map(
        (rel) => new Request(new URL(rel, self.registration.scope).toString(), { cache: "reload" }),
      );
      await cache.addAll(requests);
    }),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then(async (keys) => {
      await Promise.all(
        keys
          .filter((key) => key.startsWith(CACHE_PREFIX) && key !== CACHE_NAME)
          .map((key) => caches.delete(key)),
      );
      await self.clients.claim();
    }),
  );
});

self.addEventListener("message", (event) => {
  if (event.data && event.data.type === "SKIP_WAITING") {
    self.skipWaiting();
  }
});

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET") return;

  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  if (!url.href.startsWith(self.registration.scope)) return;

  event.respondWith(
    caches.open(CACHE_NAME).then(async (cache) => {
      if (request.mode === "navigate") {
        const indexUrl = new URL("./index.html", self.registration.scope).toString();
        const cachedIndex = (await cache.match(indexUrl)) || (await cache.match(request));
        if (cachedIndex) return cachedIndex;
      }
      const cached = await cache.match(request);
      if (cached) return cached;
      return fetch(request);
    }),
  );
});
