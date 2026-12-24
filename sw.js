/* PureStem Studio — Self-Destructing Service Worker (v4.2)
 * Permanently clears old purestem-studio-* caches and unregisters itself
 * so iOS Safari NEVER gets stuck on a blank white screen or stale cache.
 * Has ZERO fetch listeners — never intercepts any network request.
 */
self.addEventListener('install', () => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((k) => k.startsWith('purestem-studio-'))
            .map((k) => caches.delete(k))
        )
      )
      .then(() => self.clients.claim())
      .then(() => self.registration.unregister())
      .catch(() => {})
  );
});
