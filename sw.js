const CACHE_NAME = 'purestem-studio-v5';
const CORE_ASSETS = [
  './',
  './index.html',
  './styles.css?v=5',
  './browser-ai.js?v=5',
  './dsp-engine.js?v=5',
  './app.js?v=5',
  './manifest.json'
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(CORE_ASSETS)).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys
          .filter((k) => k.startsWith('purestem-studio-') && k !== CACHE_NAME)
          .map((k) => caches.delete(k))
      )
    )
  );
});

// Network-first for same-origin app shell; NEVER intercept CDN / HuggingFace requests
self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  if (event.request.url.includes('/api/') || !event.request.url.startsWith(self.location.origin)) return;
  event.respondWith(
    fetch(event.request)
      .then((res) => {
        const clone = res.clone();
        caches.open(CACHE_NAME).then((cache) => cache.put(event.request, clone));
        return res;
      })
      .catch(() => caches.match(event.request))
  );
});
