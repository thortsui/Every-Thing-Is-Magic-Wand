// 3D 手測試（V0.4.0）：用 Hand-have-sword 同一個手部 3D 模型（WebXR generic-hand）擺成握拳、握一根棍子揮動，
// 背景用 Hand-have-sword 的森林貼圖和概念圖（照片／插畫），算繪成連續畫面，測快速模式（找圓圓的拳頭）和精準模式（MediaPipe）。
// 用法：node tests/hand3d-test.js [段數] [模式 fast|hand|both]（需要全域 playwright；要連網路載入 three.js、手部模型、背景圖）
const pw = require('playwright'), http = require('http'), fs = require('fs'), path = require('path');
const root = path.join(__dirname, '..'), OUT = path.join(__dirname, 'out'), N = +(process.argv[2] || 12), MODE = process.argv[3] || 'both';
fs.mkdirSync(OUT, { recursive: true });
const mime = { '.html': 'text/html', '.js': 'text/javascript', '.png': 'image/png', '.webmanifest': 'application/manifest+json' };
const srv = http.createServer((q, r) => { let u = q.url.split('?')[0]; if (u.endsWith('/')) u += 'index.html'; fs.readFile(path.join(root, decodeURIComponent(u)), (e, d) => { if (e) { r.writeHead(404); r.end(); } else { r.writeHead(200, { 'content-type': mime[path.extname(u)] || 'application/octet-stream' }); r.end(d); } }); }).listen(8962);
(async () => {
  const b = await pw.chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const pg = await b.newPage({ viewport: { width: 1000, height: 700 } }); const errs = []; pg.on('pageerror', e => errs.push(e.message));
  await pg.goto('http://localhost:8962/tests/hand3d.html?w=640'); await pg.evaluate(() => H3.ready);
  await pg.waitForFunction(() => document.getElementById('game').contentWindow.__sim, null, { timeout: 30000 });
  // 截幾張場景圖看看長什麼樣子
  for (const k of [0, 3, 9, 14]) { await pg.evaluate(k => { window.SNAP = { k, f: 30 }; return H3.runSeq(true, 'fast', k, 31); }, k);
    const u = await pg.evaluate(() => window.SNAP.url); fs.writeFileSync(path.join(OUT, `hand3d-${k}.jpg`), Buffer.from(u.split(',')[1], 'base64')); }
  const res = {};
  for (const mode of MODE === 'both' ? ['fast', 'hand'] : [MODE]) {
    const st = [], no = [];
    for (let k = 0; k < N; k++) st.push(await pg.evaluate(([k, m]) => H3.runSeq(true, m, k), [k, mode]));
    for (let k = 0; k < Math.ceil(N / 2); k++) no.push(await pg.evaluate(([k, m]) => H3.runSeq(false, m, k + 100), [k, mode]));
    const meds = st.map(x => x.med).filter(x => x != null).sort((a, b) => a - b);
    res[mode] = { 有棍子: st, 沒棍子: no,
      摘要: `有棍子 ${N} 段：${st.filter(x => x.locked > 10).length} 段能鎖定，杖尖誤差中位數（各段）${meds.length ? meds[meds.length >> 1] : '-'}，誤差 <15% 的段數 ${meds.filter(x => x < 0.15).length}；沒棍子 ${no.length} 段：${no.filter(x => x.locked > 0).length} 段誤鎖（共 ${no.reduce((a, x) => a + x.locked, 0)} 幀）；每幀 ${(st.reduce((a, x) => a + x.ms, 0) / N).toFixed(1)} ms` };
    console.log(mode, JSON.stringify(res[mode].有棍子.map(x => [x.locked, x.med, x.p90, x.hand, x.lk])), JSON.stringify(res[mode].沒棍子.map(x => x.locked)));
    console.log(mode, res[mode].摘要);
  }
  console.log('錯誤', JSON.stringify(errs));
  await b.close(); srv.close();
})().catch(e => { console.error(e); process.exit(1); });
