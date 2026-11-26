const CACHE_NAME = "cucumber-leaf-v2";
const FILES = [
    "./",
    "./static/manifest.json",
    "./static/icon-192.png",
    "./static/icon-512.png",
    "./static/tfjs_model/model.json",
    "./static/tfjs_model/group1-shard1of3.bin",
    "./static/tfjs_model/group1-shard2of3.bin",
    "./static/tfjs_model/group1-shard3of3.bin"
];

self.addEventListener("install", event => {
    event.waitUntil(caches.open(CACHE_NAME).then(cache => cache.addAll(FILES)));
    self.skipWaiting();
});

self.addEventListener("activate", event => {
    event.waitUntil(
        caches.keys().then(keys =>
            Promise.all(keys.filter(key => key !== CACHE_NAME).map(key => caches.delete(key)))
        ).then(() => self.clients.claim())
    );
});

self.addEventListener("fetch", event => {
    if (event.request.method !== "GET") return;
    event.respondWith(
        fetch(event.request).then(response => {
            if (response.ok && new URL(event.request.url).origin === self.location.origin) {
                const copy = response.clone();
                caches.open(CACHE_NAME).then(cache => cache.put(event.request, copy));
            }
            return response;
        }).catch(() => caches.match(event.request).then(cached => cached || caches.match("./")))
    );
});
