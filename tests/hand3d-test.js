// 3D 手測試：用 Hand-have-sword 同一個手部 3D 模型（WebXR generic-hand），擺成 5 種握法（拿劍、反手、拿菜刀、握筆、指揮棒），
// 握 6 種柱狀物（筆、筷子、尺、拐杖、湯匙、魔杖），揮動 2 秒；背景用 Hand-have-sword 的森林貼圖和概念圖、6 種膚色、一半有前臂。
// 每種握法 × 每種物品各一段，再加沒拿東西的段；統計「能鎖定、杖尖準」的比例。
// 用法：node tests/hand3d-test.js [模式 oracle|hand|fast] [每組段數=1] [snap]
//   oracle：給程式 3D 手真正的關節位置（只測找棍子）；hand：真的跑 MediaPipe（遊戲的精準模式）；fast：快速模式
// （需要全域 playwright；要連網路載入 three.js、手部模型、背景圖）
const pw = require('playwright'), http = require('http'), fs = require('fs'), path = require('path');
const root = path.join(__dirname, '..'), OUT = path.join(__dirname, 'out'), MODE = process.argv[2] || 'oracle', REP = +(process.argv[3] || 1), SNAP = process.argv[4] === 'snap';
fs.mkdirSync(OUT, { recursive: true });
const mime = { '.html': 'text/html', '.js': 'text/javascript', '.png': 'image/png', '.webmanifest': 'application/manifest+json' };
const srv = http.createServer((q, r) => { let u = q.url.split('?')[0]; if (u.endsWith('/')) u += 'index.html'; fs.readFile(path.join(root, decodeURIComponent(u)), (e, d) => { if (e) { r.writeHead(404); r.end(); } else { r.writeHead(200, { 'content-type': mime[path.extname(u)] || 'application/octet-stream' }); r.end(d); } }); }).listen(+(process.env.PORT || 8962));
(async () => {
  const b = await pw.chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const pg = await b.newPage({ viewport: { width: 1000, height: 700 } }); const errs = []; pg.on('pageerror', e => errs.push(e.message));
  await pg.goto(`http://localhost:${process.env.PORT || 8962}/tests/hand3d.html?w=640`); await pg.evaluate(() => H3.ready);
  await pg.waitForFunction(() => document.getElementById('game').contentWindow.__sim, null, { timeout: 30000 });
  if (process.env.OPT) await pg.evaluate(o => Object.assign(document.getElementById('game').contentWindow.__opt, o), JSON.parse(process.env.OPT));   // 測試用開關
  const { GRIPS, OBJS } = await pg.evaluate(() => ({ GRIPS: H3.GRIPS, OBJS: H3.OBJS }));
  // 判斷一段算不算成功：鎖定 ≥ 20 幀，而且杖尖誤差中位數 < 棍長 20%（杖尖常在畫面外的拐杖：方向誤差中位數 < 0.15 弧度）
  const good = x => x.locked >= 20 && (x.vis >= 15 ? x.med != null && x.med < 0.2 : x.angMed != null && x.angMed < 0.15);
  const rows = []; let k = 0;
  if (SNAP) { const shots = [];   // 每種握法、每種物品各截一張，確認場景長得對
    for (const g of GRIPS) for (const o of OBJS) { await pg.evaluate(([g, o, k]) => { window.SNAP = { k, f: 20 }; return H3.runSeq({ grip: g, obj: o, withStick: true, mode: 'oracle', k }, 21); }, [g, o, k]);
      shots.push(await pg.evaluate(() => window.SNAP.url)); k++; }
    fs.writeFileSync(path.join(OUT, 'hand3d-snaps.json'), JSON.stringify({ GRIPS, OBJS, shots })); console.log('截圖', shots.length); await b.close(); srv.close(); return; }
  for (let r = 0; r < REP; r++) for (const g of GRIPS) for (const o of OBJS) rows.push(await pg.evaluate(([g, o, k, m]) => H3.runSeq({ grip: g, obj: o, withStick: true, mode: m, k }), [g, o, k++, MODE]));
  const none = []; for (let i = 0; i < 10 * REP; i++) none.push(await pg.evaluate(([g, k, m]) => H3.runSeq({ grip: g, obj: 'wand', withStick: false, mode: m, k }), [GRIPS[i % GRIPS.length], 500 + i, MODE]));
  const by = (key) => Object.fromEntries([...new Set(rows.map(x => x[key]))].map(v => { const a = rows.filter(x => x[key] === v); return [v, `${a.filter(good).length}/${a.length}`]; }));
  console.log(MODE, '各段', JSON.stringify(rows.map(x => `${x.grip}/${x.obj} 鎖${x.locked} 誤差${x.med} 方向${x.angMed}${MODE === 'hand' ? ' 手' + x.hand : ''}${good(x) ? ' ✓' : ''}`)));
  console.log(MODE, '握法', JSON.stringify(by('grip')), '物品', JSON.stringify(by('obj')));
  console.log(MODE, `成功 ${rows.filter(good).length}/${rows.length}；沒拿東西 ${none.filter(x => x.locked > 0).length}/${none.length} 段誤鎖（共 ${none.reduce((a, x) => a + x.locked, 0)} 幀）；每幀 ${(rows.reduce((a, x) => a + x.ms, 0) / rows.length).toFixed(1)} ms`);
  console.log(MODE, `穩定度：有拿東西的段共鎖定 ${rows.reduce((a, x) => a + x.locked, 0)} 幀，中途掉掉 ${rows.reduce((a, x) => a + (x.drops || 0), 0)} 次`);
  { const tm = rows.filter(x => x.tiltMed != null); if (tm.length) { const v = tm.map(x => x.tiltMed).sort((a, b) => a - b);
    console.log(MODE, `筆朝鏡頭：${tm.length} 段有量到，杖尖誤差（÷ 沒轉之前的棍長）中位數 ${v[v.length >> 1]}，< 0.2 的 ${v.filter(x => x < 0.2).length} 段；棍子看起來縮成原本的 ${JSON.stringify(rows.map(x => x.shrink))}`); } }
  if (rows.some(x => x.hideN)) { const v = rows.filter(x => x.hideMed != null).map(x => x.hideMed).sort((a, b) => a - b);
    console.log(MODE, `只剩杖頭（第 30 幀後認不出手）：後 30 幀平均追到 ${(rows.reduce((a, x) => a + x.hideN, 0) / rows.length).toFixed(1)} 幀，誤差中位數 ${v.length ? v[v.length >> 1] : null}，${v.filter(x => x < 0.2).length}/${rows.length} 段誤差 < 0.2`); }
  if (process.env.DROPS) console.log(MODE, '掉掉', JSON.stringify(await pg.evaluate(() => window.DROPS || [])));
  console.log('骨架統計', JSON.stringify(await pg.evaluate(() => { const k = document.getElementById('game').contentWindow.__sks; return k || null; })));
  console.log(MODE, '誤鎖的段', JSON.stringify(none.map((x, i) => [500 + i, x.grip, x.locked]).filter(x => x[2] > 0)));
  console.log('錯誤', JSON.stringify(errs));
  await b.close(); srv.close();
})().catch(e => { console.error(e); process.exit(1); });
