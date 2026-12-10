// 端對端測試 AI 模式：假攝影機播 train/data/fake.y4m（mkvideo.py 做的），遊戲切到 AI 棍子，比對杖頭和正確答案
// 用法：node train/e2e.js [wasm]（預設瀏覽器有 WebGPU 就用 WebGPU）
const pw = require('playwright'), http = require('http'), fs = require('fs'), path = require('path');
const root = path.join(__dirname, '..'), PORT = 8981, ANS = JSON.parse(fs.readFileSync(path.join(__dirname, 'data/fake.json')));
const mime = { '.html': 'text/html', '.js': 'text/javascript', '.onnx': 'application/octet-stream', '.json': 'application/json', '.webmanifest': 'application/manifest+json', '.png': 'image/png' };
const srv = http.createServer((q, r) => { let u = decodeURIComponent(q.url.split('?')[0]); if (u.endsWith('/')) u += 'index.html'; fs.readFile(path.join(root, u), (e, d) => { if (e) { r.writeHead(404); r.end(); } else { r.writeHead(200, { 'content-type': mime[path.extname(u)] || 'application/octet-stream' }); r.end(d); } }); }).listen(PORT);
(async () => {
  const br = await pw.chromium.launch({ args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream', '--use-file-for-fake-video-capture=' + path.join(__dirname, 'data/fake.y4m'), '--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=d3d11'] });
  const pg = await br.newPage({ viewport: { width: 900, height: 600 } }); pg.on('pageerror', e => console.log('頁面錯誤', e.message));
  pg.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') console.log('console', m.text().slice(0, 200)); });
  await pg.goto(`http://localhost:${PORT}/index.html?e2e`);
  if (process.argv[2] === 'wasm') await pg.evaluate(() => { window.__opt = window.__opt || {}; window.__opt.aiWasm = 1; });
  await pg.click('#go'); await pg.waitForFunction(() => window.__e2e, null, { timeout: 30000 });
  await pg.evaluate(() => window.__e2e.setDet('ai')); await pg.waitForFunction(() => window.__e2e.st().ep, null, { timeout: 60000 });
  const rec = []; const t0 = Date.now();
  while (Date.now() - t0 < 45000) { rec.push(await pg.evaluate(() => { const s = window.__e2e.st(); return { vt: s.vt, ai: s.ai, aw: s.aw, ah: s.ah, ep: s.ep, ms: s.ms }; })); await new Promise(r => setTimeout(r, 60)); }
  // 每筆對到影片第幾張（每張 20 幀、30 fps；只看每張的後半段，避開切換時的延遲）
  let ok = 0, n = 0, fp = 0, nn = 0, miss = 0; const errs = [];
  for (const r of rec) { const fr = Math.floor(r.vt * 30) % (ANS.length * 20), k = Math.floor(fr / 20); if (fr % 20 < 10) continue; const a = ANS[k], tip = r.ai && r.ai.tip;
    if (!a) { nn++; if (tip) fp++; continue; } if (!a[2]) continue; n++;
    if (!tip) { miss++; continue; } const e = Math.hypot(tip[0] / r.aw - a[0], tip[1] / r.ah - a[1]); errs.push(e); if (e < 0.06) ok++; }
  errs.sort((a, b) => a - b);
  const L = rec[rec.length - 1];
  console.log(`AI(${L.ep}) 每次 ${L.ms.toFixed(1)} ms｜有棍子 ${n} 筆：杖頭誤差 < 0.06 畫面寬 ${ok}（${(ok / n * 100).toFixed(0)}%）、沒偵測到 ${miss}、誤差中位數 ${errs.length ? errs[errs.length >> 1].toFixed(3) : '-'}｜沒拿棍子 ${nn} 筆：誤認 ${fp}`);
  await br.close(); srv.close();
})();
