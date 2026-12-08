// 快速模式測試（V0.4.0）：不用手部關節點，只靠「圓圓的膚色拳頭＋穿出來的直棍」找杖尖。合成畫面和 stick-test.js 相同。
// 用法：node tests/stick-test.js [port]（需要全域 playwright：NODE_PATH 指到全域 node_modules）
const pw = require('playwright'), http = require('http'), fs = require('fs'), path = require('path');
const root = path.join(__dirname, '..'), port = +(process.argv[2] || 8951), OUT = path.join(__dirname, 'out');
fs.mkdirSync(OUT, { recursive: true });
const mime = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.png': 'image/png', '.webmanifest': 'application/manifest+json' };
const srv = http.createServer((q, r) => { let u = q.url.split('?')[0]; if (u.endsWith('/')) u += 'index.html'; fs.readFile(path.join(root, decodeURIComponent(u)), (e, d) => { if (e) { r.writeHead(404); r.end(); } else { r.writeHead(200, { 'content-type': mime[path.extname(u)] || 'application/octet-stream' }); r.end(d); } }); }).listen(port);

(async () => {
  const b = await pw.chromium.launch({ args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const pg = await b.newPage({ viewport: { width: 900, height: 600 } });
  const errs = []; pg.on('pageerror', e => errs.push(e.message)); pg.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
  await pg.goto(`http://localhost:${port}/?sim`);
  await pg.waitForFunction(() => window.__sim);

  // ── 1. 找棍子 ──
  const r = await pg.evaluate(async () => {
    const S = window.__sim;
    let seed = 12345; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    // 拳頭 21 點（手的座標：手腕在原點、手指朝 -y，單位＝手腕到中指根部）
    const FIST = [[0,0],[-0.3,-0.25],[-0.48,-0.55],[-0.45,-0.85],[-0.25,-1.0],[-0.32,-0.95],[-0.34,-1.22],[-0.33,-1.12],[-0.3,-1.0],[-0.08,-1.0],[-0.09,-1.27],[-0.09,-1.15],[-0.08,-1.03],
      [0.14,-0.95],[0.15,-1.2],[0.15,-1.1],[0.14,-0.99],[0.33,-0.85],[0.35,-1.07],[0.34,-0.98],[0.32,-0.9]];
    const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
    const W = 320, H = 240, cv = new OffscreenCanvas(W, H), g = cv.getContext('2d', { willReadFrequently: true });
    const col = () => `rgb(${rnd() * 255 | 0},${rnd() * 255 | 0},${rnd() * 255 | 0})`;
    function scene(withStick, blur, cross) {
      const gr = g.createLinearGradient(0, 0, W, H); gr.addColorStop(0, col()); gr.addColorStop(1, col()); g.fillStyle = gr; g.fillRect(0, 0, W, H);
      for (let k = 0; k < 8; k++) { g.fillStyle = col(); g.globalAlpha = 0.5 + rnd() * 0.5; g.fillRect(rnd() * W - 40, rnd() * H - 40, 30 + rnd() * 140, 30 + rnd() * 120); }   // 雜物
      g.globalAlpha = 1;
      const hs = 28 + rnd() * 30, rot = rnd() * Math.PI * 2, cx = W * (0.3 + rnd() * 0.4), cy = H * (0.35 + rnd() * 0.4);
      const tr = ([x, y]) => [cx + (x * Math.cos(rot) - y * Math.sin(rot)) * hs, cy + (x * Math.sin(rot) + y * Math.cos(rot)) * hs];
      const P = FIST.map(tr);
      let F = [0, 0]; for (const i of [5, 9, 13, 17, 6, 10, 14, 18]) { F[0] += P[i][0] / 8; F[1] += P[i][1] / 8; }
      // 背景的細直線（電線、筆畫）：預設不穿過手；cross＝故意讓一條穿過拳頭、兩頭延伸到畫面外
      const segD = (ax, ay, bx, by) => { const vx = bx - ax, vy = by - ay, t = Math.max(0, Math.min(1, ((F[0] - ax) * vx + (F[1] - ay) * vy) / (vx * vx + vy * vy))); return Math.hypot(ax + vx * t - F[0], ay + vy * t - F[1]); };
      for (let k = 0; k < 3; k++) { let a; for (let tries = 0; tries < 30; tries++) { a = [rnd() * W, rnd() * H, rnd() * W, rnd() * H]; if (segD(...a) > hs * 1.4) break; }
        g.strokeStyle = col(); g.lineWidth = 1 + rnd() * 2; g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(a[2], a[3]); g.stroke(); }
      if (cross) { const a = rnd() * Math.PI; g.strokeStyle = col(); g.lineWidth = 2 + rnd() * 3; g.beginPath(); g.moveTo(F[0] - Math.cos(a) * 900, F[1] - Math.sin(a) * 900); g.lineTo(F[0] + Math.cos(a) * 900, F[1] + Math.sin(a) * 900); g.stroke(); }
      let tip = null, L = 0, sw = 0;
      if (withStick) {
        const tilt = (rnd() - 0.5) * 0.7, a = rot + Math.PI + tilt;   // 杖尖往食指那側（手的 -x），稍微斜
        L = hs * (1.6 + rnd() * 2.4); sw = 2 + rnd() * 5; const back = hs * (0.4 + rnd() * 0.5);
        tip = [F[0] + Math.cos(a) * L, F[1] + Math.sin(a) * L];
        g.strokeStyle = col(); g.lineWidth = sw; g.lineCap = 'butt';
        g.beginPath(); g.moveTo(F[0] - Math.cos(a) * back, F[1] - Math.sin(a) * back); g.lineTo(tip[0], tip[1]); g.stroke();
      }
      g.fillStyle = `rgb(${200 + rnd() * 40 | 0},${140 + rnd() * 40 | 0},${110 + rnd() * 30 | 0})`;   // 拳頭（皮膚色）蓋在棍子上
      const dot = (x, y, r) => { g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); };
      for (const [a0, b0] of BONES) for (let k = 0; k <= 6; k++) { const t = k / 6; dot(P[a0][0] + (P[b0][0] - P[a0][0]) * t, P[a0][1] + (P[b0][1] - P[a0][1]) * t, hs * 0.14); }
      dot((P[0][0] + P[9][0]) / 2, (P[0][1] + P[9][1]) / 2, hs * 0.4);
      let img = g.getImageData(0, 0, W, H);
      if (blur) { const c2 = new OffscreenCanvas(W, H), g2 = c2.getContext('2d', { willReadFrequently: true }); g2.filter = 'blur(0.8px)'; g2.drawImage(cv, 0, 0); img = g2.getImageData(0, 0, W, H); }
      const d = img.data; for (let i = 0; i < d.length; i += 4) { const nz = (rnd() - 0.5) * 8; d[i] += nz + (rnd() - 0.5) * 6; d[i + 1] += nz + (rnd() - 0.5) * 6; d[i + 2] += nz + (rnd() - 0.5) * 6; }   // 雜訊（亮度＋各色）
      const lm = P.map(([x, y]) => ({ x: (x + (rnd() - 0.5) * hs * 0.08) / W, y: (y + (rnd() - 0.5) * hs * 0.08) / H, z: 0 }));   // 關節點有一點誤差
      const inside = tip && tip[0] > 9 && tip[0] < W - 9 && tip[1] > 9 && tip[1] < H - 9;
      return { img, lm, tip, L, sw, hs, inside };
    }
    const fast = (img, prev, narrow) => { const t0 = performance.now(), fs = S.findFists(img); let best = null;
      for (const f of fs) { const r = S.findStick(img, f, prev, narrow); if (r && (!best || r.score > best.score)) best = r; }
      fastMs += performance.now() - t0; fastN++; return best; };
    let fastMs = 0, fastN = 0;
    const res = { pos: 0, ok: 0, near: 0, miss: 0, wrong: 0, neg: 0, fp: 0, ms: 0, fails: [] };
    for (let k = 0; k < 400; k++) {
      const s = scene(true, k % 2 === 1); if (!s.inside) continue; res.pos++;
      { const P = s.lm.map(p => [p.x * W, p.y * H]); let F = [0, 0]; for (const i of [5, 9, 13, 17, 6, 10, 14, 18]) { F[0] += P[i][0] / 8; F[1] += P[i][1] / 8; }
        const fs = S.findFists(s.img); res.nF = (res.nF || 0) + fs.length; let bd = 1e9, bf = null; for (const f of fs) { const d = Math.hypot(f.F[0] - F[0], f.F[1] - F[1]); if (d < bd) { bd = d; bf = f; } }
        (res.dF = res.dF || []).push(bf ? bd / s.hs : 9); if (bf) (res.kR = res.kR || []).push(s.hs / bf.r); if (bf && fs[0] !== bf) res.notFirst = (res.notFirst || 0) + 1; }
      const t0 = performance.now(), f = fast(s.img, null); res.ms += performance.now() - t0;
      { const g = f; if (g) { const t1 = performance.now(), fn = fast(s.img, Math.atan2(s.tip[1] - g.F[1], s.tip[0] - g.F[0]), true); res.msN = (res.msN || 0) + performance.now() - t1; res.nN = (res.nN || 0) + 1; if (fn && Math.hypot(fn.tip[0] - s.tip[0], fn.tip[1] - s.tip[1]) <= Math.max(6, s.L * 0.1)) res.okN = (res.okN || 0) + 1; } }
      if (!f) { res.miss++; if (res.fails.length < 12) res.fails.push({ k, why: 'miss', sw: +s.sw.toFixed(1), hs: +s.hs.toFixed(0) }); continue; }
      const e = Math.hypot(f.tip[0] - s.tip[0], f.tip[1] - s.tip[1]);
      if (e <= Math.max(6, s.L * 0.1)) res.ok++; else if (e <= s.L * 0.3) res.near++; else { res.wrong++; { const P = s.lm.map(p => [p.x * W, p.y * H]); let F = [0, 0]; for (const i of [5, 9, 13, 17, 6, 10, 14, 18]) { F[0] += P[i][0] / 8; F[1] += P[i][1] / 8; } if (Math.hypot(f.F[0] - F[0], f.F[1] - F[1]) > s.hs) res.wrongBlob = (res.wrongBlob || 0) + 1; else { const a = Math.atan2(s.tip[1] - F[1], s.tip[0] - F[0]); (res.wrongAng = res.wrongAng || []).push(+(Math.abs(((f.ang - a + 9 * Math.PI) % (2 * Math.PI)) - Math.PI)).toFixed(1)); } } if (res.fails.length < 12) res.fails.push({ k, why: 'wrong', err: +e.toFixed(0), L: +s.L.toFixed(0) }); }
    }
    for (let k = 0; k < 200; k++) { const s = scene(false, k % 2 === 1); res.neg++; if (fast(s.img, null)) res.fp++; }
    res.cross = 0; res.crossFp = 0; for (let k = 0; k < 100; k++) { const s = scene(false, false, true); res.cross++; if (fast(s.img, null)) res.crossFp++; }
    const q = (a, f) => { a.sort((x, y) => x - y); return +a[Math.floor(f * (a.length - 1))].toFixed(2); };
    res.diag = { 拳心誤差_hs: [0.5, 0.75, 0.9].map(f => q(res.dF, f)), hs除以r: [0.1, 0.5, 0.9].map(f => q(res.kR, f)), 平均幾團: +(res.nF / res.pos).toFixed(1), 不是第一團: res.notFirst }; delete res.dF; delete res.kR;
    res.ms = +(res.ms / res.pos).toFixed(2); res.msN = +(res.msN / res.nN).toFixed(2); res.narrow = `已鎖定時（只找原方向附近）：${res.okN}/${res.nN} 杖尖正確，每幀 ${res.msN} ms`;
    // ── 連續畫面：固定背景、手一邊移動一邊轉 ──
    function seq(withStick, nF) {
      const bg = new OffscreenCanvas(W, H), gb = bg.getContext('2d');
      const gr = gb.createLinearGradient(0, 0, W, H); gr.addColorStop(0, col()); gr.addColorStop(1, col()); gb.fillStyle = gr; gb.fillRect(0, 0, W, H);
      for (let k = 0; k < 8; k++) { gb.fillStyle = col(); gb.globalAlpha = 0.5 + rnd() * 0.5; gb.fillRect(rnd() * W - 40, rnd() * H - 40, 30 + rnd() * 140, 30 + rnd() * 120); }
      gb.globalAlpha = 1;
      for (let k = 0; k < 3; k++) { gb.strokeStyle = col(); gb.lineWidth = 1 + rnd() * 2; gb.beginPath(); gb.moveTo(rnd() * W, rnd() * H); gb.lineTo(rnd() * W, rnd() * H); gb.stroke(); }
      S.reset();
      const hs = 32 + rnd() * 16, tilt = (rnd() - 0.5) * 0.6, L = hs * (2 + rnd() * 1.5), sw = 2.5 + rnd() * 4, scol = col(), back = hs * 0.6, rot0 = rnd() * 6.28, ph = rnd() * 6.28;
      const skin = `rgb(${200 + rnd() * 40 | 0},${140 + rnd() * 40 | 0},${110 + rnd() * 30 | 0})`;
      let locked = 0; const errs = [];
      for (let f = 0; f < nF; f++) {
        const t = f / nF, cx = W * 0.5 + Math.cos(t * 6 + ph) * W * 0.18, cy = H * 0.55 + Math.sin(t * 9 + ph) * H * 0.12, rot = rot0 + Math.sin(t * 5) * 0.8;
        const tr = ([x, y]) => [cx + (x * Math.cos(rot) - y * Math.sin(rot)) * hs, cy + (x * Math.sin(rot) + y * Math.cos(rot)) * hs];
        const P = FIST.map(tr); let F = [0, 0]; for (const i of [5, 9, 13, 17, 6, 10, 14, 18]) { F[0] += P[i][0] / 8; F[1] += P[i][1] / 8; }
        g.drawImage(bg, 0, 0);
        const a = rot + Math.PI + tilt, tip = [F[0] + Math.cos(a) * L, F[1] + Math.sin(a) * L];
        if (withStick) { g.strokeStyle = scol; g.lineWidth = sw; g.beginPath(); g.moveTo(F[0] - Math.cos(a) * back, F[1] - Math.sin(a) * back); g.lineTo(tip[0], tip[1]); g.stroke(); }
        g.fillStyle = skin; const dot = (x, y, r) => { g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); };
        for (const [a0, b0] of BONES) for (let k = 0; k <= 6; k++) { const q = k / 6; dot(P[a0][0] + (P[b0][0] - P[a0][0]) * q, P[a0][1] + (P[b0][1] - P[a0][1]) * q, hs * 0.14); }
        dot((P[0][0] + P[9][0]) / 2, (P[0][1] + P[9][1]) / 2, hs * 0.4);
        const img = g.getImageData(0, 0, W, H), d = img.data;
        for (let i = 0; i < d.length; i += 4) { const nz = (rnd() - 0.5) * 8; d[i] += nz + (rnd() - 0.5) * 6; d[i + 1] += nz + (rnd() - 0.5) * 6; d[i + 2] += nz + (rnd() - 0.5) * 6; }
        const lm = P.map(([x, y]) => ({ x: (x + (rnd() - 0.5) * hs * 0.06) / W, y: (y + (rnd() - 0.5) * hs * 0.06) / H, z: 0 }));
        const ffs = S.findFists(img), tq = performance.now(), wasW = S.WAND.mode, got = S.stepBlob(ffs, img, f / 30); if (!withStick && wasW !== 'wand' && S.WAND.mode === 'wand' && S.WAND.dbg) { const dd = S.WAND.dbg; if (!res.snap) { const c3 = new OffscreenCanvas(W, H), g3 = c3.getContext('2d'); g3.putImageData(img, 0, 0); g3.strokeStyle = '#0ff'; g3.lineWidth = 1; g3.beginPath(); g3.moveTo(dd.base[0], dd.base[1]); g3.lineTo(dd.tip[0], dd.tip[1]); g3.stroke(); g3.strokeStyle = '#f0f'; for (const q of ffs) { g3.beginPath(); g3.arc(q.F[0], q.F[1], q.r, 0, 7); g3.stroke(); } res.snapP = c3.convertToBlob().then(b => new Promise(r => { const fr = new FileReader(); fr.onload = () => r(fr.result); fr.readAsDataURL(b); })); res.snap = 1; } (res.lockInfo = res.lockInfo || []).push({ dF: +(Math.hypot(S.WAND.bF[0] - F[0], S.WAND.bF[1] - F[1]) / hs).toFixed(2), len: +(dd.len / hs).toFixed(2), tipFromTrueF: +(Math.hypot(dd.tip[0] - F[0], dd.tip[1] - F[1]) / hs).toFixed(2), edge: dd.edge, fill: +dd.fill.toFixed(2) }); } seqMs += performance.now() - tq; seqN++;
        if (got) { locked++; const inside = tip[0] > 9 && tip[0] < W - 9 && tip[1] > 9 && tip[1] < H - 9; if (withStick && inside) errs.push(Math.hypot(got[0] - tip[0], got[1] - tip[1]) / L); }
      }
      (withStick ? (res.locksStick = res.locksStick || []) : (res.locksNone = res.locksNone || [])).push((S.WAND.locks || []).map(l => +(l.sA / l.sS).toFixed(2))); S.WAND.locks = [];
      errs.sort((x, y) => x - y);
      return { locked, med: errs.length ? +errs[errs.length >> 1].toFixed(3) : null, p90: errs.length ? +errs[Math.floor(errs.length * 0.9)].toFixed(3) : null };
    }
    let seqMs = 0, seqN = 0; res.seqStick = []; res.seqNone = [];
    for (let k = 0; k < 12; k++) res.seqStick.push(seq(true, 60));
    for (let k = 0; k < 12; k++) res.seqNone.push(seq(false, 60));
    res.seqMs = +(seqMs / seqN).toFixed(2);
    // 揮太快（棍子糊掉）：用手的座標推回杖尖
    const s = scene(true, false), f = S.findStick(s.img, s.lm, null);
    if (f) { const P = s.lm.map(p => [p.x * 320, p.y * 240]), rel = S.toRel(P, f.tip), Q = P.map(([x, y]) => [x * 0.9 + 20, y * 0.9 + 10]), back = S.fromRel(Q, rel);
      res.relErr = +Math.hypot(back[0] - (f.tip[0] * 0.9 + 20), back[1] - (f.tip[1] * 0.9 + 10)).toFixed(3); }
    if (res.snapP) res.snap = await res.snapP; delete res.snapP;
    return res;
  });
  if (r.snap) { fs.writeFileSync(path.join(OUT, 'fast-lock.png'), Buffer.from(r.snap.split(',')[1], 'base64')); delete r.snap; }
  console.log('找棍子', JSON.stringify(r));

  await b.close(); srv.close();
})().catch(e => { console.error(e); process.exit(1); });
