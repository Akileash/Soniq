// Soniq service worker: keeps the app shell for a fast start and shows alerts.
// Browsers only run it on https or localhost; on a plain Wi-Fi address the app works without it.
const SHELL = "soniq-shell-v6";
const FILES = ["/", "/app.css", "/app.js", "/manifest.webmanifest", "/icons/icon-192.png", "/icons/apple-touch-icon.png"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(SHELL).then((c) => c.addAll(FILES)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== SHELL).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin) return;
  if (url.pathname.startsWith("/api/") || url.pathname.startsWith("/runs/")) return; // always live
  e.respondWith(fetch(e.request).then((r) => {
    if (!r.ok) return r;
    const copy = r.clone();
    caches.open(SHELL).then((c) => c.put(e.request, copy));
    return r;
  }).catch(() => caches.match(e.request)));
});

// An alert sent to a phone that turned them on (soniq/push.py). It always shows something: phones take the
// permission away from apps that don't.
self.addEventListener("push", (e) => {
  let n = {};
  try { n = e.data.json().notification || {}; } catch (err) { /* shows the plain words below */ }
  e.waitUntil(self.registration.showNotification(n.title || "Soniq heard a sound", {
    body: n.body || "Open Soniq to see it.", icon: "/icons/icon-192.png", badge: "/icons/icon-192.png",
    tag: "soniq", renotify: true, vibrate: [400, 150, 400, 150, 800], data: { url: n.navigate },
  }));
});

self.addEventListener("notificationclick", (e) => {
  e.notification.close();
  let to = new URL("/", location.origin);
  try { const u = new URL(e.notification.data.url); if (u.origin === location.origin) to = u; } catch (err) { /* the start page */ }
  const run = to.searchParams.get("run");
  e.waitUntil(self.clients.matchAll({ type: "window", includeUncontrolled: true }).then((cs) => {
    for (const c of cs) if ("focus" in c) { if (run) c.postMessage({ run }); return c.focus(); }
    return self.clients.openWindow(to.pathname + to.search);
  }));
});
