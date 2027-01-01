// Offline-first, subpath-safe Service Worker for the x.5 PWA (SPEC.md §8.1, §8.5).
//
// Invariants:
// 1. All precached URLs are strictly relative (`./...`) so the identical bundle operates cleanly
//    under a subpath (`https://libimg.github.io/camera/fujifilm-x-half/`) or a root origin.
// 2. Never calls `skipWaiting()` automatically during `install`: a newly fetched revision stays in
//    `waiting` state until the next idle launch or an explicit user click on "Update ready — reload"
//    when zero WebUSB, SD-card, or DNG conversion work is active.
// 3. Never caches firmware, photos, or cross-origin requests.

const CACHE_PREFIX = "fujifilm-x-half-pwa-";
const CACHE_NAME = "fujifilm-x-half-pwa-v2.0.0-x.5.2-wizard3";

const PRECACHE_ASSETS = [
  "./",
  "./index.html",
  "./styles.css",
  "./config.js",
  "./app.js",
  "./worker.js",
  "./usb.js",
  "./sd.js",
  "./idb.js",
  "./manifest.webmanifest",
  "./icons/icon.svg",
  "./icons/icon-maskable.svg",
  "./icons/icon-180.png",
  "./icons/icon-192.png",
  "./icons/icon-512.png",
  "./icons/icon-maskable-512.png",
  "./pkg/fujifilm_x_half_wasm.js",
  "./pkg/fujifilm_x_half_wasm_bg.wasm",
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
      // Serve navigation requests from the precached index.html (ignoring UI query params).
      if (request.mode === "navigate") {
        const indexUrl = new URL("./index.html", self.registration.scope).toString();
        const cachedIndex = (await cache.match(indexUrl)) || (await cache.match(request));
        if (cachedIndex) return cachedIndex;
      }

      const cached = await cache.match(request);
      if (cached) return cached;

      const response = await fetch(request);
      return response;
    }),
  );
});
