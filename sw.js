// 萬物皆魔杖：加入主畫面（PWA）用的離線快取
// - 遊戲頁：每次先抓新版（3 秒抓不到、或沒網路，就用手機裡存的那份）→ 更新照樣會進來
// - MediaPipe 辨識程式（cdn.jsdelivr.net，網址有版本號、內容不會變）與手部模型：存一次之後直接從手機讀
const VER = 'wand-app-v1';
const CORE = ['./', './manifest.webmanifest', './icon-192.png', './icon-512.png', './apple-touch-icon.png'];
self.addEventListener('install', e => {
  e.waitUntil(caches.open(VER).then(c => Promise.all(CORE.map(u => c.add(u).catch(() => {})))).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k.startsWith('wand-app-') && k !== VER).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});
const isPage = (req, url) => req.mode === 'navigate' || (url.origin === location.origin && /\/(index\.html)?$/.test(url.pathname));
async function pageFirst(req) {
  const c = await caches.open(VER);
  const net = fetch(req.url, { cache: 'no-cache' }).then(r => { if (r && r.ok) c.put('./', r.clone()).catch(() => {}); return r; });
  net.catch(() => {});
  try {
    const first = await Promise.race([net, new Promise(ok => setTimeout(() => ok(null), 3000))]);
    if (first && first.ok) return first;
  } catch (e) {}
  const hit = (await c.match('./')) || (await c.match(req, { ignoreSearch: true }));
  if (hit) return hit;
  try { return await net; } catch (e) { return Response.error(); }
}
async function cacheFirst(req) {
  const c = await caches.open(VER), hit = await c.match(req);
  if (hit) return hit;
  const net = await fetch(req);
  if (net && (net.ok || net.type === 'opaque')) c.put(req, net.clone()).catch(() => {});
  return net;
}
self.addEventListener('fetch', e => {
  const req = e.request; if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.searchParams.has('sim')) return;   // 測試模式不經過快取
  if (isPage(req, url)) { e.respondWith(pageFirst(req)); return; }
  if (url.hostname === 'cdn.jsdelivr.net' && /@\d/.test(url.pathname)) { e.respondWith(cacheFirst(req)); return; }
  if (url.hostname === 'storage.googleapis.com' && url.pathname.startsWith('/mediapipe-models/')) { e.respondWith(cacheFirst(req)); return; }
  if (url.origin === location.origin && /\.(png|webmanifest)$/.test(url.pathname)) { e.respondWith(cacheFirst(req)); return; }
});
