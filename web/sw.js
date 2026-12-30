// Offline-first, subpath-safe Service Worker for the GR PWA.
//
// Invariants:
// 1. All precached URLs are strictly relative (`./...`) so the identical bundle operates cleanly
//    under a subpath (`https://libimg.github.io/camera/`) or a root origin.
// 2. Never calls `skipWaiting()` automatically during `install`: a newly fetched revision stays in
//    `waiting` state until the next idle launch or an explicit user click on "Update available"
//    when zero firmware verification, backup, or SD-card work is active.
// 3. Never caches firmware files, backups, photos, or cross-origin requests.

const CACHE_PREFIX = "gr-pwa-";
const CACHE_NAME = "gr-pwa-v0.1.0";

const PRECACHE_ASSETS = [
  "./",
  "./index.html",
  "./styles.css",
  "./config.js",
  "./app.js",
  "./worker.js",
  "./sd.js",
  "./manifest.webmanifest",
  "./icons/icon.svg",
  "./icons/icon-maskable.svg",
  "./icons/icon-180.png",
  "./icons/icon-192.png",
  "./icons/icon-512.png",
  "./icons/icon-maskable-512.png",
  "./pkg/gr_wasm.js",
  "./pkg/gr_wasm_bg.wasm",
  "./af-lab/index.html",
  "./af-lab/lab.css",
  "./af-lab/lab.js",
  "./af-lab/gr_af_lab_wasm.wasm",
  "./af-lab/person_head_nano_v1.q7",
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

  // Let standalone camera PWAs and their own scoped Service Workers handle
  // every request under their subpaths without root-shell interception.
  const scopePath = new URL(self.registration.scope).pathname;
  if (
    url.pathname === `${scopePath}fujifilm-x-half` ||
    url.pathname.startsWith(`${scopePath}fujifilm-x-half/`) ||
    url.pathname === `${scopePath}ricoh-gr-iv` ||
    url.pathname.startsWith(`${scopePath}ricoh-gr-iv/`)
  ) {
    return;
  }

  event.respondWith(
    caches.open(CACHE_NAME).then(async (cache) => {
      if (request.mode === "navigate") {
        const isAfLab =
          url.pathname === `${scopePath}af-lab` ||
          url.pathname.startsWith(`${scopePath}af-lab/`);
        const shellUrl = new URL(
          isAfLab ? "./af-lab/index.html" : "./index.html",
          self.registration.scope,
        ).toString();
        const cachedShell = (await cache.match(shellUrl)) || (await cache.match(request));
        if (cachedShell) return cachedShell;
      }

      const cached = await cache.match(request);
      if (cached) return cached;

      return fetch(request);
    }),
  );
});
