// PS59 service worker — makes the whole app (shell + bundle-backed API GETs)
// available with zero internet after the first load. The route planner itself
// is a POST to the LOCAL server on this machine and is never cached here.
//
// Bump VERSION when the bundle or web assets change so old caches are dropped.
const VERSION = "ps59-v9";  // bumped: Vercel deploy + sw.js cache-guard fix
const SHELL = ["/", "/index.html", "/style.css", "/app.js", "/proj3031.js"];
// Every bundle-backed GET the UI can issue (leads match app.js S.leads).
// Query URLs are listed explicitly: the cache is matched with the query string.
// /plan is a POST — deliberately absent: planning always hits the local server.
const LEAD_Q = (p) => ["0", "1", "2", "3", "5", "7"].map((L) => `${p}${L}`);
const DATA = ["/health", "/provenance", "/scenarios", "/state/layers",
  "/coastline", "/ports", "/locations?limit=500",
  ...LEAD_Q("/risk/"), ...LEAD_Q("/forecasts?lead=")];

self.addEventListener("install", (e) => {
  e.waitUntil(
    caches.open(VERSION).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter((k) => k !== VERSION).map((k) => caches.delete(k)));
    // Warm the data cache in the background so the very next offline reload
    // has everything; individual failures must not abort activation.
    const cache = await caches.open(VERSION);
    await Promise.all(DATA.map(async (u) => {
      try { if (!await cache.match(u)) await cache.add(u); } catch (_) { /* endpoint absent */ }
    }));
    await self.clients.claim();
  })());
});

self.addEventListener("message", (e) => {
  // The page reports the GETs it actually used (boot can race first-time SW
  // registration, so the fetch handler never saw them); cache them too.
  if (e.data && e.data.type === "warm" && Array.isArray(e.data.urls)) {
    caches.open(VERSION).then((c) => Promise.all(e.data.urls.map(async (u) => {
      try { if (!await c.match(u)) await c.add(u); } catch (_) { /* absent/4xx */ }
    })));
  }
});

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET") return;                       // POST /plan etc. pass through
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;        // never touch other hosts

  const isShell = SHELL.some((p) => url.pathname === p || url.pathname === "/");

  e.respondWith((async () => {
    if (isShell) {
      // Network-first for app shell: always try to get fresh assets.
      // On failure (offline), serve from cache so the app still boots.
      try {
        const resp = await fetch(req);
        if (resp.ok) {
          const cache = await caches.open(VERSION);
          cache.put(req, resp.clone());                   // keep cache warm
        }
        return resp;
      } catch (_) {
        const hit = await caches.match(req);
        if (hit) return hit;
        throw _;
      }
    } else {
      // Cache-first for data / bundle endpoints (large blobs, rarely change).
      const hit = await caches.match(req);
      if (hit) return hit;
      try {
        const resp = await fetch(req);
        // Only cache genuine successes — never store 4xx/5xx or network errors.
        if (resp.ok) {
          const cache = await caches.open(VERSION);
          cache.put(req, resp.clone());                   // populate for offline use
        }
        return resp;
      } catch (err) {
        // Network failure and no cached copy: re-throw so the app can handle it.
        throw err;
      }
    }
  })());
});
