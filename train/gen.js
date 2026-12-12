// 產生訓練資料：node train/gen.js <張數> [起始編號]（需要 playwright）→ train/data/images|labels/{train,val}，每 20 張取 1 張當驗證
const pw = require('playwright'), http = require('http'), fs = require('fs'), path = require('path');
const root = path.join(__dirname, '..'), OUT = path.resolve(process.env.OUTDIR || path.join(__dirname, 'data')), N = +(process.argv[2] || 1000), K0 = +(process.argv[3] || 0), PORT = +(process.env.PORT || 8971);
const mime = { '.glb': 'model/gltf-binary', '.json': 'application/json', '.html': 'text/html', '.js': 'text/javascript', '.jpg': 'image/jpeg', '.png': 'image/png' };
const srv = http.createServer((q, r) => { const u = decodeURIComponent(q.url.split('?')[0]); fs.readFile(path.join(root, u), (e, d) => { if (e) { r.writeHead(404); r.end(); } else { r.writeHead(200, { 'content-type': mime[path.extname(u)] || 'application/octet-stream' }); r.end(d); } }); }).listen(PORT);
for (const s of ['train', 'val']) for (const t of ['images', 'labels']) fs.mkdirSync(path.join(OUT, t, s), { recursive: true });
fs.writeFileSync(path.join(OUT, 'data.yaml'), `path: ${OUT.split(path.sep).join("/")}\ntrain: images/train\nval: images/val\nkpt_shape: [2, 3]\nflip_idx: [0, 1]\nnames:\n  0: wand\n`);
(async () => {
  const br = await pw.chromium.launch({ args: process.platform === 'win32' ? ['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist'] : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }), pg = await br.newPage();
  pg.on('pageerror', e => console.log('頁面錯誤', e.message));
  await pg.goto(`http://localhost:${PORT}/train/gen.html?w=320`);
  if (process.env.GENOPT) await pg.evaluate(o => Object.assign(window.GEN.OPT, o), JSON.parse(process.env.GENOPT));   // 除錯：例如 GENOPT='{"hs":0.65}' 固定手的大小
  const bgs = fs.readdirSync(path.join(__dirname, 'bg')).filter(f => f.endsWith('.jpg')).map(f => '/train/bg/' + f);
  console.log('背景', await pg.evaluate(u => window.GEN.loadBgs(u), bgs));
  const mf = path.join(__dirname, 'objs', 'manifest.json');
  if (fs.existsSync(mf)) console.log('GLB 模型', await pg.evaluate(u => window.GEN.loadObjs(u), '/train/objs/manifest.json'));
  const st = {}; let n = 0, t0 = Date.now();
  for (let k = K0; n < N; k++) {
    const r = await pg.evaluate(k => window.GEN.gen(k).catch(e => { throw new Error(e.stack); }), k); if (!r) continue;
    const sp = k % 20 === 0 ? 'val' : 'train', nm = 'g' + String(k).padStart(6, '0');
    fs.writeFileSync(path.join(OUT, 'images', sp, nm + '.jpg'), Buffer.from(r.url.split(',')[1], 'base64'));
    fs.writeFileSync(path.join(OUT, 'labels', sp, nm + '.txt'), r.lab ? r.lab + '\n' : '');
    st[r.kind] = (st[r.kind] || 0) + 1; n++;
    if (n % 1000 === 0) console.log(n, '張', ((Date.now() - t0) / n).toFixed(1), 'ms/張', JSON.stringify(st));
  }
  console.log('完成', n, '張，下一個起始編號', JSON.stringify(st)); await br.close(); srv.close();
})();
