// Offline shell; market.json is always fetched fresh when online, cached copy otherwise.
const CACHE = "twapp-__V__";  // filled with the commit id at deploy
const SHELL = ["./", "index.html", "style.css?v=__V__", "app.js?v=__V__", "manifest.webmanifest",
               "icon-192.png", "icon-512.png"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== CACHE)
    .map((k) => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin) return;
  // network first for everything: the app is tiny and data changes daily
  // revalidate with the server every time (cheap ETag check), so a new version shows up at once
  e.respondWith(fetch(url.href, { cache: "no-cache", credentials: "same-origin" }).then((r) => {
    const copy = r.clone();
    caches.open(CACHE).then((c) => c.put(e.request, copy));
    return r;
  }).catch(() => caches.match(e.request, { ignoreSearch: true })));
});
