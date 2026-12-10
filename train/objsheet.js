// 輸出模型方向總覽圖：node train/objsheet.js <輸出.png>
const pw = require('playwright'), http = require('http'), fs = require('fs'), path = require('path');
const root = __dirname, PORT = 8977, mime = { '.html': 'text/html', '.json': 'application/json', '.glb': 'model/gltf-binary' };
const srv = http.createServer((q, r) => { const u = decodeURIComponent(q.url.split('?')[0]); fs.readFile(path.join(root, u), (e, d) => { if (e) { r.writeHead(404); r.end(); } else { r.writeHead(200, { 'content-type': mime[path.extname(u)] || 'application/octet-stream' }); r.end(d); } }); }).listen(PORT);
(async () => { const br = await pw.chromium.launch({ args: ['--use-angle=d3d11', '--enable-gpu'] }), pg = await br.newPage(); pg.on('pageerror', e => console.log('頁面錯誤', e.message));
  await pg.goto(`http://localhost:${PORT}/objsheet.html`); await pg.waitForFunction(() => window.DONE, null, { timeout: 120000 });
  await (await pg.$('#o')).screenshot({ path: process.argv[2] }); console.log('ok'); await br.close(); srv.close(); })();
