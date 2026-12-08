// 咒語測試（V0.2.0）：
// 1. 認形狀：合成「手畫」的形狀（歪斜、比例不同、抖動、起點與方向隨機、沒畫回起點或畫過頭），統計每種形狀認對的比例；亂畫的線不該被認成咒語
// 2. 鏡頭模式的「停一下 → 畫 → 停一下」：用 30 fps 的杖尖位置餵進去，要放出對的咒語
// 3. 練習模式：用滑鼠真的在畫面上畫圓，要放出 Solvira
// 4. 七種咒語特效截圖（tests/out/spells.png）
// 5. 語音施咒：聽到的英文 → 咒語
// 用法：node tests/spell-test.js [port]（需要全域 playwright：NODE_PATH 指到全域 node_modules）
const pw = require('playwright'), http = require('http'), fs = require('fs'), path = require('path');
const root = path.join(__dirname, '..'), port = +(process.argv[2] || 8961), OUT = path.join(__dirname, 'out');
fs.mkdirSync(OUT, { recursive: true });
const mime = { '.html': 'text/html', '.js': 'text/javascript', '.png': 'image/png', '.webmanifest': 'application/manifest+json' };
const srv = http.createServer((q, r) => { let u = q.url.split('?')[0]; if (u.endsWith('/')) u += 'index.html'; fs.readFile(path.join(root, decodeURIComponent(u)), (e, d) => { if (e) { r.writeHead(404); r.end(); } else { r.writeHead(200, { 'content-type': mime[path.extname(u)] || 'application/octet-stream' }); r.end(d); } }); }).listen(port);

(async () => {
  const b = await pw.chromium.launch();
  const pg = await b.newPage({ viewport: { width: 900, height: 600 } });
  const errs = []; pg.on('pageerror', e => errs.push(e.message)); pg.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
  await pg.goto(`http://localhost:${port}/?sim`);
  await pg.waitForFunction(() => window.__sim);

  // ── 1. 認形狀 ──
  const r1 = await pg.evaluate(() => {
    const S = window.__sim;
    let seed = 777; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647, R = (a, b) => a + rnd() * (b - a);
    const poly = (vs, closed) => { const p = vs.slice(); if (closed) p.push(vs[0]); return p; };
    const along = (p, n) => { const out = []; for (let i = 1; i < p.length; i++) for (let k = 0; k < n; k++) { const t = k / n; out.push([p[i - 1][0] + (p[i][0] - p[i - 1][0]) * t, p[i - 1][1] + (p[i][1] - p[i - 1][1]) * t]); } out.push(p[p.length - 1]); return out; };
    const closedFrom = (vs) => {   // 從周長上隨機一點開始、隨機方向、沒畫回或畫過頭一點
      let v = rnd() < 0.5 ? vs.slice() : vs.slice().reverse(); const dense = along(poly(v, true), 30), n = dense.length - 1, st = (rnd() * n) | 0, extra = Math.round(R(-0.07, 0.1) * n), out = [];
      for (let i = 0; i <= n + extra; i++) out.push(dense[(st + i) % n]); return out; };
    const J = () => R(-0.1, 0.1);
    const GEN = {
      circle: () => { const a0 = R(0, 6.28), d = rnd() < 0.5 ? 1 : -1, sw = R(0.92, 1.12) * 6.283, ax = R(0.8, 1.25), p = []; for (let i = 0; i <= 60; i++) { const a = a0 + d * sw * i / 60; p.push([0.5 + 0.5 * ax * Math.cos(a), 0.5 + 0.5 * Math.sin(a)]); } return p; },
      triangle: () => closedFrom([[0.5 + J(), 0 + J()], [1 + J(), 0.87 + J()], [0 + J(), 0.87 + J()]]),
      square: () => { const ax = R(0.75, 1.35); return closedFrom([[0 + J() * 0.7, 0 + J() * 0.7], [ax + J() * 0.7, 0 + J() * 0.7], [ax + J() * 0.7, 1 + J() * 0.7], [0 + J() * 0.7, 1 + J() * 0.7]]); },
      zigzag: () => { const k = (rnd() * 3) | 0, vs = k === 0 ? [[0.65, 0], [0.2, 0.55], [0.75, 0.45], [0.3, 1]] : k === 1 ? [[0, 0], [1, 0], [0, 1], [1, 1]] : [[0, 1], [0.25, 0], [0.5, 1], [0.75, 0], [1, 1]];
        const v = vs.map(([x, y]) => [x + J() * 0.7, y + J() * 0.7]); return along(rnd() < 0.5 ? v : v.reverse(), 20); },
      spiral: () => { const turns = R(1.7, 2.6), a0 = R(0, 6.28), d = rnd() < 0.5 ? 1 : -1, ax = R(0.85, 1.2), p = []; for (let i = 0; i <= 90; i++) { const t = i / 90, a = a0 + d * t * turns * 6.283, r = 0.05 + 0.45 * t; p.push([0.5 + r * ax * Math.cos(a), 0.5 + r * Math.sin(a)]); } return rnd() < 0.5 ? p : p.reverse(); },
      vee: () => { const k = rnd() < 0.6, v = (k ? [[0, 0], [0.5, 1], [1, 0]] : [[0, 0.55], [0.35, 1], [1, 0]]).map(([x, y]) => [x + J(), y + J()]); return along(rnd() < 0.5 ? v : v.reverse(), 25); },
      line: () => { const p = []; const bend = R(-0.06, 0.06); for (let i = 0; i <= 30; i++) { const t = i / 30; p.push([t, 0.5 + bend * Math.sin(t * Math.PI)]); } return p; },
    };
    const toScreen = (p, lineAny) => { const sz = R(150, 360), rot = lineAny ? R(0, 6.28) : R(-0.21, 0.21), cx = R(250, 650), cy = R(200, 400), ph = [R(0, 6), R(0, 6)], f = R(2, 5), amp = R(0.01, 0.03);
      return p.map(([x, y], i) => { const u = (x - 0.5) + amp * Math.sin(i / p.length * f * 6.28 + ph[0]) + R(-0.005, 0.005), v = (y - 0.5) + amp * Math.sin(i / p.length * f * 6.28 + ph[1]) + R(-0.005, 0.005);
        return [cx + (u * Math.cos(rot) - v * Math.sin(rot)) * sz, cy + (u * Math.sin(rot) + v * Math.cos(rot)) * sz]; }); };
    const out = { per: {}, confusion: {}, ms: 0 }, dOk = [], dScr = []; S.setAll(true);
    let n = 0;
    for (const id of Object.keys(GEN)) { let ok = 0, none = 0; const conf = {};
      for (let k = 0; k < 120; k++) { const pts = toScreen(GEN[id](), id === 'line'); const t0 = performance.now(), r = S.recognize(pts); out.ms += performance.now() - t0; n++;
        if (r && r.id === id && id !== 'line') dOk.push(r.d);
        if (r && r.ok !== false && r.id === id) ok++; else if (!r || r.ok === false) none++; else conf[r.id] = (conf[r.id] || 0) + 1; }
      out.per[id] = `${ok}/120`; if (none) conf['(沒認出)'] = none; out.confusion[id] = conf; }
    // 亂畫：平滑的隨機走動
    let fp = 0; const fpIds = {};
    for (let k = 0; k < 150; k++) { let x = 450, y = 300, a = R(0, 6.28), w = 0; const p = [];
      for (let i = 0; i < 70; i++) { w += R(-0.25, 0.25); w *= 0.9; a += w; x += Math.cos(a) * 6; y += Math.sin(a) * 6; p.push([x, y]); }
      const r = S.recognize(p); if (r && r.id !== 'line') dScr.push(r.d); if (r && r.ok !== false && r.id !== 'line') { fp++; fpIds[r.id] = (fpIds[r.id] || 0) + 1; } }
    const q = (a, f) => { if (!a.length) return null; a.sort((x, y) => x - y); return +a[Math.floor(f * (a.length - 1))].toFixed(3); };
    out.dOk = [0.5, 0.9, 0.97, 1].map(f => q(dOk, f)); out.dScribble = [0, 0.05, 0.1, 0.5].map(f => q(dScr, f)); S.setAll(false);
    out.scribble = `${fp}/150 被認成咒語 ${JSON.stringify(fpIds)}`; out.ms = +(out.ms / n).toFixed(2);
    return out;
  });
  console.log('認形狀', JSON.stringify(r1, null, 1));

  // ── 2. 鏡頭模式：停 → 畫 → 停 ──
  const r2 = await pg.evaluate(async () => {
    const S = window.__sim, [W, H] = S.size(), res = {};
    const shapes = { circle: t => [0.5 + 0.18 * Math.cos(t * 6.6), 0.5 + 0.25 * Math.sin(t * 6.6)], spiral: t => [0.5 + (0.03 + 0.2 * t) * Math.cos(t * 13.5), 0.5 + (0.03 + 0.28 * t) * Math.sin(t * 13.5)],
      vee: t => t < 0.5 ? [0.35 + t * 0.3, 0.3 + t * 0.8] : [0.5 + (t - 0.5) * 0.3, 0.7 - (t - 0.5) * 0.8] };
    let now = performance.now() / 1000 + 10;
    for (const [id, f] of Object.entries(shapes)) {
      document.querySelector('#spell .nm').textContent = '';
      for (let i = 0; i < 15; i++) { const p = f(0); S.feed(p[0] + (Math.random() - 0.5) * 0.002, p[1], now, 'cam'); now += 1 / 30; }   // 停在起點
      for (let i = 0; i <= 45; i++) { const p = f(i / 45); S.feed(p[0], p[1], now, 'cam'); now += 1 / 30; }                         // 畫 1.5 秒
      for (let i = 0; i < 15; i++) { const p = f(1); S.feed(p[0] + (Math.random() - 0.5) * 0.002, p[1], now, 'cam'); now += 1 / 30; }   // 停住
      res[id] = document.querySelector('#spell .nm').textContent; now += 1; }
    return res;
  });
  console.log('鏡頭模式', JSON.stringify(r2));

  // ── 5. 語音施咒：聽到的字 → 哪個咒語；喊「fire」會放出發爾 ──
  const r5 = await pg.evaluate(async () => { const S = window.__sim, m = {};
    for (const t of ['Fire!', 'ice', 'Thunder', 'shield', 'tornado', 'arrow', 'flowers', 'hello world', 'I like fries', 'nice price']) m[t] = S.matchSpell(t);
    await new Promise(r => setTimeout(r, 1800)); document.querySelector('#spell .nm').textContent = '';
    const id = S.voiceResult('fire'), nm = document.querySelector('#spell .nm').textContent, again = S.voiceResult('fire');   // 馬上再喊一次不會重複放
    return { 對應: m, 喊fire: id, 橫幅: nm, 馬上再喊: again }; });
  console.log('語音施咒', JSON.stringify(r5));

  // ── 4. 特效截圖 ──
  const ids = ['circle', 'zigzag', 'triangle', 'spiral', 'line', 'vee', 'square'];
  for (const id of ids) {
    await pg.evaluate(id => { const S = window.__sim, [W, H] = S.size(), now = performance.now() / 1000; S.parts.length = 0; S.FX.length = 0; S.trail.length = 0;
      S.cast(id, { cx: W * 0.5, cy: H * 0.55, r: 110, start: [W * 0.2, H * 0.6], end: [W * 0.45, H * 0.5], dir: 1, t0: now, t1: now }, now); }, id);
    await pg.waitForTimeout(id === 'vee' ? 1500 : id === 'line' ? 150 : 450);
    await pg.screenshot({ path: path.join(OUT, `spell-${id}.png`) });
  }

  // ── 3. 練習模式：滑鼠畫圓 ──
  const pg2 = await b.newPage({ viewport: { width: 900, height: 600 } }); pg2.on('pageerror', e => errs.push('practice: ' + e.message));
  await pg2.goto(`http://localhost:${port}/`); await pg2.click('#practice');
  await pg2.mouse.move(450 + 150, 300); await pg2.mouse.down();
  for (let i = 0; i <= 40; i++) { const a = i / 40 * 6.5; await pg2.mouse.move(450 + 150 * Math.cos(a), 300 + 130 * Math.sin(a)); await pg2.waitForTimeout(16); }
  await pg2.mouse.up(); await pg2.waitForTimeout(500);
  const r3 = await pg2.$eval('#spell .nm', e => e.textContent);
  await pg2.screenshot({ path: path.join(OUT, 'practice.png') });
  await pg2.click('#bBook'); await pg2.waitForTimeout(200); await pg2.screenshot({ path: path.join(OUT, 'book.png') });
  console.log('練習模式滑鼠畫圓', JSON.stringify(r3));
  console.log('錯誤', JSON.stringify(errs));
  await b.close(); srv.close();
})().catch(e => { console.error(e); process.exit(1); });
