# 網頁版說明：一張畫面 → 模型的每一步，用真實數字算一次（每一筆都跟模型輸出比對）。
# 用法：python train/explain_web.py [圖片] [權重]   → 產生 train/out/web/index.html 和 img/
import sys, os, math, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as Fn
from ultralytics import YOLO

H0 = os.path.dirname(os.path.abspath(__file__))
IMG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H0, 'data2/images/val/g601260.jpg')
WTS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(H0, 'runs/wand/weights/best.pt')
OD = os.path.join(H0, 'out/web'); os.makedirs(OD + '/img', exist_ok=True)
torch.set_grad_enabled(False)

# ───── 跑模型，攔下每層輸出與乘法次數 ─────
yolo = YOLO(WTS); net = yolo.model.float().eval(); head = net.model[-1]
src = cv2.imread(IMG); sh, sw = src.shape[:2]
k = 320 / max(sw, sh); nw, nh = round(sw * k), round(sh * k); px, py = (320 - nw) // 2, (320 - nh) // 2
lb = np.full((320, 320, 3), 114, np.uint8); lb[py:py + nh, px:px + nw] = cv2.resize(src, (nw, nh))
x0 = torch.from_numpy(lb[:, :, ::-1].copy()).permute(2, 0, 1).float()[None] / 255
macs, OUTS, hooks = {}, {}, []
def cnt(li):
    def h(m, i, o): macs[li] = macs.get(li, 0) + o.numel() * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
    return h
for li, L in enumerate(net.model):
    for m in L.modules():
        if isinstance(m, nn.Conv2d): hooks.append(m.register_forward_hook(cnt(li)))
    def rec(m, i, o, li=li): OUTS[li] = o
    hooks.append(L.register_forward_hook(rec))
y = net(x0)[0][0]
for h in hooks: h.remove()
att = net.model[10].m[0].attn; macs[10] += att.num_heads * 100 * 100 * (att.key_dim + att.head_dim)
tot = sum(macs.values()); nparam = sum(p.numel() for p in net.parameters())
conf = y[4].numpy(); best = int(conf.argmax()); sizes, strides, offs = [40, 20, 10], [8, 16, 32], [0, 1600, 2000]
sc = 0 if best < 1600 else 1 if best < 2000 else 2; gy, gx = divmod(best - offs[sc], sizes[sc]); st = strides[sc]
G = (float(y[5, best]), float(y[6, best])); T = (float(y[8, best]), float(y[9, best]))
mid = (G[0] * 0.4 + T[0] * 0.6, G[1] * 0.4 + T[1] * 0.6)
sig = lambda v: 1 / (1 + math.exp(-v)); silu = lambda v: v * sig(v)
def chk(a, b, what, tol=2e-3): assert abs(float(a) - float(b)) < tol * max(1, abs(float(b))), f'{what}: {float(a)} ≠ {float(b)}'
def conv_at(mod, xin, c, oy, ox):
    cv, bn = mod.conv, mod.bn; kk, s, p = cv.kernel_size[0], cv.stride[0], cv.padding[0]
    xp = Fn.pad(xin[0], (p, p, p, p)); patch = xp[:, oy * s:oy * s + kk, ox * s:ox * s + kk]; w = cv.weight[c]; prod = patch * w; S = float(prod.sum())
    mu, var, g, b, eps = float(bn.running_mean[c]), float(bn.running_var[c]), float(bn.weight[c]), float(bn.bias[c]), bn.eps
    yb = (S - mu) / math.sqrt(var + eps) * g + b; z = silu(yb); chk(z, mod(xin)[0, c, oy, ox], 'Conv')
    return dict(patch=patch.numpy(), w=w.numpy(), prod=prod.numpy(), S=S, mu=mu, var=var, g=g, b=b, eps=eps, yb=yb, z=z, cin=cv.in_channels)

# ───── 圖片 ─────
def save(name, bgr): cv2.imwrite(f'{OD}/img/{name}.png', bgr); return f'img/{name}.png'
def cmap(a, cm=cv2.COLORMAP_VIRIDIS):
    a = np.asarray(a, np.float32); return cv2.applyColorMap(np.uint8(np.clip((a - a.min()) / (a.max() - a.min() + 1e-9), 0, 1) * 255), cm)
def up(a, w, interp=cv2.INTER_NEAREST): return cv2.resize(a, (w, int(a.shape[0] * w / a.shape[1])), interpolation=interp)
def dot(im, p, col, r):
    cv2.circle(im, (int(p[0]), int(p[1])), r + 3, (255, 255, 255), -1, cv2.LINE_AA); cv2.circle(im, (int(p[0]), int(p[1])), r, col, -1, cv2.LINE_AA)
Gs, Ts = ((G[0] - px) / k, (G[1] - py) / k), ((T[0] - px) / k, (T[1] - py) / k)
hero = up(src, 960, cv2.INTER_CUBIC); s3 = 960 / sw
cv2.line(hero, (int(Gs[0] * s3), int(Gs[1] * s3)), (int(Ts[0] * s3), int(Ts[1] * s3)), (0, 230, 255), 4, cv2.LINE_AA)
dot(hero, (Gs[0] * s3, Gs[1] * s3), (40, 140, 255), 9); dot(hero, (Ts[0] * s3, Ts[1] * s3), (40, 40, 230), 9)
I = dict(hero=save('hero', hero), src=save('src', src), lb=save('lb', up(lb, 640, cv2.INTER_LINEAR)))
for ci, nm in enumerate(['r', 'g', 'b']):
    ch = np.zeros_like(lb); ch[:, :, 2 - ci] = lb[:, :, 2 - ci]; I['ch' + nm] = save('ch' + nm, up(ch, 320))
thumbs = {}
for li in range(23):
    o = OUTS[li][0].numpy(); c = int(o.reshape(o.shape[0], -1).std(1).argmax()); thumbs[li] = save(f'L{li}', up(cmap(o[c]), 120))
# 第 0 層
oy, ox = int(mid[1] // 2), int(mid[0] // 2); f0 = OUTS[0][0]; c0 = int(f0[:, oy, ox].abs().argmax()); r0 = conv_at(net.model[0], x0, c0, oy, ox)
iy, ix = oy * 2 - 1, ox * 2 - 1; z = lb.copy(); zc = z[max(0, iy - 24):iy + 27, max(0, ix - 24):ix + 27].copy()
zc = up(zc, 408); s8 = 408 / (min(320, ix + 27) - max(0, ix - 24)); o_ = (ix - max(0, ix - 24), iy - max(0, iy - 24))
cv2.rectangle(zc, (int(o_[0] * s8), int(o_[1] * s8)), (int((o_[0] + 3) * s8), int((o_[1] + 3) * s8)), (0, 230, 255), 3)
I['zoom'] = save('zoom', zc)
g16 = np.full((4 * 162, 4 * 162, 3), 255, np.uint8)
for c in range(16): r_, q_ = divmod(c, 4); g16[r_ * 162:r_ * 162 + 160, q_ * 162:q_ * 162 + 160] = cmap(f0[c].numpy())
I['f16'] = save('f16', g16)
# 第 1 層
oy1, ox1 = int(mid[1] // 4), int(mid[0] // 4); f1 = OUTS[1][0]; c1 = int(f1[:, oy1, ox1].abs().argmax()); r1 = conv_at(net.model[1], OUTS[0], c1, oy1, ox1)
# C3k2
L2 = net.model[2]; xin = OUTS[1]; a1 = L2.cv1(xin); ya, yb_ = a1.chunk(2, 1); bt = L2.m[0]; bt2 = bt.cv2(bt.cv1(yb_)); res = yb_ + bt2 if bt.add else bt2
cat = torch.cat([ya, yb_, res], 1); chk(L2.cv2(cat)[0, 0, oy1, ox1], OUTS[2][0, 0, oy1, ox1], 'C3k2')
cc = int(res[0, :, oy1, ox1].abs().argmax()); co = int(OUTS[2][0, :, oy1, ox1].abs().argmax()); r2 = conv_at(L2.cv2, cat, co, oy1, ox1)
# SPPF
L9 = net.model[9]; s1 = L9.cv1(OUTS[8]); m1 = L9.m(s1); m2 = L9.m(m1); m3 = L9.m(m2)
gy9, gx9 = int(mid[1] // 32), int(mid[0] // 32); c9 = int(s1[0, :, gy9, gx9].abs().argmax())
win = Fn.pad(s1[0, c9], (2, 2, 2, 2), value=float('nan'))[gy9:gy9 + 5, gx9:gx9 + 5].numpy(); chk(np.nanmax(win), m1[0, c9, gy9, gx9], 'SPPF')
# 注意力
L10 = net.model[10]; a10, b10 = L10.cv1(OUTS[9]).split((L10.c, L10.c), 1); A = L10.m[0].attn
q, kk_, vv = A.qkv(b10).view(1, A.num_heads, A.key_dim * 2 + A.head_dim, 100).split([A.key_dim, A.key_dim, A.head_dim], 2)
sco = (q.transpose(-2, -1) @ kk_) * A.scale; wts = sco.softmax(-1)
xa = A.proj((vv @ wts.transpose(-2, -1)).view(1, -1, 10, 10) + A.pe(vv.reshape(1, -1, 10, 10))); chk(xa[0, 0, 3, 3], A(b10)[0, 0, 3, 3], '注意力')
pos = gy9 * 10 + gx9; sv = sco[0, 0, pos].numpy(); wv = wts[0, 0, pos].numpy(); qv = q[0, 0, :, pos].numpy(); ex = np.exp(sv - sv.max())
def onlb(m10, cm):
    hm = cv2.resize(cmap(m10, cm), (320, 320), interpolation=cv2.INTER_NEAREST); im = cv2.addWeighted(lb, 0.45, hm, 0.55, 0)
    cv2.rectangle(im, (gx9 * 32, gy9 * 32), (gx9 * 32 + 31, gy9 * 32 + 31), (255, 255, 255), 2); return up(im, 320)
I['asc'] = save('asc', onlb(sv.reshape(10, 10), cv2.COLORMAP_INFERNO)); I['awt'] = save('awt', onlb(wv.reshape(10, 10), cv2.COLORMAP_INFERNO))
# 上採樣
u = OUTS[11][0]; bl = OUTS[10][0, 0, gy9:gy9 + 2, gx9:gx9 + 2].numpy(); bu = u[0, gy9 * 2:gy9 * 2 + 4, gx9 * 2:gx9 * 2 + 4].numpy()
# 信心熱圖（三種格子）
for si, (n_, o_s) in enumerate(zip(sizes, offs)):
    hm = cv2.resize(cmap(conf[o_s:o_s + n_ * n_].reshape(n_, n_), cv2.COLORMAP_INFERNO), (320, 320), interpolation=cv2.INTER_NEAREST)
    im = cv2.addWeighted(lb, 0.35, hm, 0.65, 0)
    if si == sc: cv2.rectangle(im, (gx * st, gy * st), (gx * st + st - 1, gy * st + st - 1), (255, 255, 255), 2)
    I[f'cf{n_}'] = save(f'cf{n_}', im)
# 預測頭最後一步
def last_in(mod):
    d = {}; hk = mod.register_forward_hook(lambda m, i, o: d.__setitem__('i', i[0][0, :, gy, gx].clone()) or d.__setitem__('o', o[0, :, gy, gx].clone())); net(x0); hk.remove(); return d
dc = last_in(head.cv3[sc][-1]); xv = dc['i'].numpy(); w3 = head.cv3[sc][-1].weight[0, :, 0, 0].numpy(); b3 = float(head.cv3[sc][-1].bias[0]); p3 = xv * w3; logit = p3.sum() + b3
chk(sig(logit), conf[best], '信心')
lg = last_in(head.cv2[sc][-1])['o'].reshape(4, 16).numpy(); E = np.exp(lg - lg.max(1, keepdims=True)); P = E / E.sum(1, keepdims=True); EV = (P * np.arange(16)).sum(1)
kr = last_in(head.cv4[sc][-1])['o'].numpy()
for j, ref in [(0, G[0]), (1, G[1]), (3, T[0]), (4, T[1])]: chk((kr[j] * 2 + (gx if j in (0, 3) else gy)) * st, ref, '關鍵點')
pt = up(lb, 640, cv2.INTER_LINEAR); s2 = 2
for i in range(0, 321, st): cv2.line(pt, (i * s2, 0), (i * s2, 640), (200, 200, 200), 1); cv2.line(pt, (0, i * s2), (640, i * s2), (200, 200, 200), 1)
cx, cy = (gx + .5) * st * s2, (gy + .5) * st * s2
cv2.rectangle(pt, (gx * st * s2, gy * st * s2), ((gx + 1) * st * s2, (gy + 1) * st * s2), (0, 230, 255), 4)
for p_, col in [(G, (40, 140, 255)), (T, (40, 40, 230))]: cv2.arrowedLine(pt, (int(cx), int(cy)), (int(p_[0] * s2), int(p_[1] * s2)), col, 3, cv2.LINE_AA, tipLength=.06); dot(pt, (p_[0] * s2, p_[1] * s2), col, 8)
I['pts'] = save('pts', pt)

# ───── HTML 小工具 ─────
def n(v, d=3, sign=True): s = f'{v:+.{d}f}' if sign else f'{v:.{d}f}'; return s.replace('-', '−')
def grid(a, d=3, sign=True, hl=None, cap=''):
    rows = ''.join('<tr>' + ''.join(f'<td{" class=hl" if hl and hl(r, c) else ""}>{"—" if np.isnan(a[r, c]) else n(a[r, c], d, sign)}</td>' for c in range(a.shape[1])) + '</tr>' for r in range(a.shape[0]))
    return f'<figure class=gr><table class=g>{rows}</table>{f"<figcaption>{cap}</figcaption>" if cap else ""}</figure>'
def fig(src_, cap, w=''): return f'<figure class=im{(" " + w) if w else ""}><img src="{src_}" alt="{cap}" loading=lazy><figcaption>{cap}</figcaption></figure>'
def eq(*ls): return '<div class=eq>' + ''.join(f'<div>{l}</div>' for l in ls) + '</div>'
def ok(model): return f'<p class=ok>模型實際輸出 <b>{model}</b>，和上面自己算的一致</p>'
def bars(rows, mx, signed=False):   # rows: (標籤, 數值, 顯示文字)
    h = ''
    for lab, v, t in rows:
        wpc = abs(v) / mx * (50 if signed else 100); left = 50 - wpc if signed and v < 0 else 50 if signed else 0
        h += f'<tr><th>{lab}</th><td class=bar><span class="{"neg" if v < 0 else "pos"}" style="left:{left:.1f}%;width:{wpc:.1f}%"></span>{"<i></i>" if signed else ""}</td><td class=num>{t}</td></tr>'
    return f'<div class=scroll><table class=bars>{h}</table></div>'

NAMES = {'Conv': '卷積', 'C3k2': 'C3k2 區塊', 'SPPF': 'SPPF 金字塔池化', 'C2PSA': 'C2PSA 注意力', 'Upsample': '上採樣', 'Concat': '合併', 'Pose': '預測頭'}
PART = lambda li: '骨幹' if li <= 10 else '頸部' if li <= 22 else '預測頭'
mxm = max(macs.values())
layer_rows = ''.join(
    f'<tr><td class=num>{li}</td><td>{PART(li)}</td><td>{NAMES.get(type(L).__name__, type(L).__name__)}</td>'
    f'<td class=num>{"×".join(map(str, OUTS[li].shape[1:])) if li < 23 else "11×2100"}</td>'
    f'<td class=num>{macs.get(li, 0) / 1e6:.1f} M</td><td class=bar><span class=pos style="width:{macs.get(li, 0) / mxm * 100:.1f}%"></span></td>'
    f'<td>{f"<img src={thumbs[li]} alt=第{li}層 loading=lazy>" if li in thumbs else ""}</td></tr>' for li, L in enumerate(net.model))

SECS = []
def sec(id_, nav, h, body): SECS.append((id_, nav, h, body))

sec('input', '鏡頭畫面', '畫面先補成 320×320 的正方形', f'''
<p>模型只吃 320×320 的正方形。鏡頭給的是 {sw}×{sh}，所以先等比例縮放（×{k:.2f}），上下各補 {py} 列灰色（數值 114）。不直接拉伸，是為了不讓棍子變形；補的灰色不像任何東西，模型會忽略它。</p>
<div class=two>{fig(I['src'], f'原始畫面 {sw}×{sh}')}{fig(I['lb'], f'補邊後 320×320（上下各 {py} 列）')}</div>''')

pr, pg_, pb = lb[int(mid[1]), int(mid[0])][::-1]
sec('tensor', '轉成數字', '一張圖其實是 307,200 個 0～1 的數字', f'''
<p>把紅、綠、藍三種顏色拆成三張圖，每個像素的值（0～255）除以 255。結果是 3 × 320 × 320 ＝ 307,200 個數字，排成形狀 [1, 3, 320, 320] 的「張量」。後面所有計算，都只是在這堆數字上做乘法和加法。</p>
<div class=three>{fig(I['chr'], '紅')}{fig(I['chg'], '綠')}{fig(I['chb'], '藍')}</div>
{eq(f'棍子上的一個像素 ({int(mid[0])}, {int(mid[1])})：紅 {pr} → {pr / 255:.3f}，綠 {pg_} → {pg_ / 255:.3f}，藍 {pb} → {pb / 255:.3f}')}''')

sec('layers', '24 層總表', f'整個模型 24 層，一張畫面做 {tot / 1e6:.0f} 百萬次乘加', f'''
<p>骨幹（0～10 層）把圖一路縮小、張數變多：從「哪裡有邊緣」慢慢變成「哪裡有拿著棍子的手」。頸部（11～22 層）把不同大小的結果混回來。預測頭（第 23 層）在 2,100 個位置各給一個答案。右邊的小圖是每層「變化最大」的那一張特徵圖。</p>
<div class=scroll><table class="t layers"><thead><tr><th>層</th><th>部位</th><th>種類</th><th>輸出（張數×高×寬）</th><th>乘加</th><th></th><th>特徵圖</th></tr></thead><tbody>{layer_rows}</tbody></table></div>
<p class=note>總共 {nparam:,} 個權重（都是訓練學出來的），{tot / 1e6:.0f} M 次乘加 ≈ {tot * 2 / 1e9:.2f} G 次運算。</p>''')

def conv_tables(r, nm):
    return ''.join(f'<div class=row3><h4>{c}色</h4>{grid(r["patch"][i], cap="輸入 3×3（÷255 後）", sign=False)}<span class=op>×</span>{grid(r["w"][i], cap="權重 3×3")}<span class=op>＝</span>{grid(r["prod"][i], cap=f"乘積，小計 {n(r["prod"][i].sum(), 4)}")}</div>' for i, c in enumerate(nm))
sec('conv0', '第 0 層卷積', '卷積：一小塊輸入乘上一組權重，全部加起來', f'''
<p>算第 0 層第 {c0} 號偵測器在輸出點 ({ox}, {oy}) 的值。步長 2、補邊 1，所以它看的是輸入第 {iy}～{iy + 2} 列、第 {ix}～{ix + 2} 行，也就是左圖黃框裡的 3×3 像素，每個像素有紅綠藍三個數字。</p>
<div class=two>{fig(I['zoom'], '輸入放大，黃框＝這次看的 3×3')}{fig(I['f16'], '第 0 層 16 個偵測器的輸出（160×160）')}</div>
{conv_tables(r0, ['紅', '綠', '藍'])}
<h3>① 加總</h3>{eq(f'27 個乘積全部加起來：S ＝ {n(r0["S"], 4)}')}
<h3>② BatchNorm（標準化）</h3><p>訓練時記下這個偵測器的平均 μ、變異數 σ²，以及學到的縮放 γ、平移 β。</p>
{eq('y ＝ (S − μ) ÷ √(σ² + ε) × γ + β', f'＝ ({n(r0["S"], 4)} − ({n(r0["mu"], 4)})) ÷ √({r0["var"]:.4f} + {r0["eps"]:.0e}) × {n(r0["g"], 4)} + {n(r0["b"], 4)}',
     f'＝ {n(r0["S"] - r0["mu"], 4)} ÷ {math.sqrt(r0["var"] + r0["eps"]):.4f} × {n(r0["g"], 4)} + {n(r0["b"], 4)}', f'＝ <b>{n(r0["yb"], 4)}</b>')}
<h3>③ SiLU 激活</h3><p>z ＝ y ÷ (1 + e^(−y))。負的值會被壓到接近 0，正的值幾乎不變，模型因此能表達「有」或「沒有」。</p>
{eq(f'z ＝ {n(r0["yb"], 4)} ÷ (1 + e^({n(-r0["yb"], 4)})) ＝ {n(r0["yb"], 4)} ÷ {1 + math.exp(-r0["yb"]):.4f} ＝ <b>{n(r0["z"], 4)}</b>')}
{ok(n(float(f0[c0, oy, ox]), 4))}
<p>整層等於把這套計算（27 次乘法＋BN＋SiLU）在 160×160 ＝ 25,600 個位置、對 16 個偵測器各做一次：16 × 25,600 × 27 ＝ {16 * 25600 * 27:,} 次乘法。</p>''')

sub = np.array([r1['prod'][c].sum() for c in range(16)])
sec('conv1', '第 1 層', '第 1 層：同時看前一層的 16 張圖', f'''
<p>從這一層開始，輸入已經不是紅綠藍，而是第 0 層的 16 張特徵圖。第 {c1} 號偵測器在 ({ox1}, {oy1}) 的值 ＝ 16 個通道 × 3×3 ＝ 144 個乘積的總和。下表是每個通道 9 個乘積的小計：</p>
{bars([(f'通道 {c}', sub[c], n(sub[c], 3)) for c in range(16)], np.abs(sub).max(), True)}
{eq(f'16 個小計加總 S ＝ {n(r1["S"], 4)}', f'BatchNorm → {n(r1["yb"], 4)}', f'SiLU → <b>{n(r1["z"], 4)}</b>')}
{ok(n(float(f1[c1, oy1, ox1]), 4))}
<p>正的通道支持這個偵測器亮起來，負的則壓低它；這就是「把邊緣組合成形狀」。整層：32 個偵測器 × 80×80 × 144 ＝ {32 * 6400 * 144:,} 次乘法。</p>''')

p2 = r2['prod'][:, 0, 0]; o2 = np.argsort(-np.abs(p2))[:12]
sec('c3k2', 'C3k2 區塊', 'C3k2：保留原本的資訊，只「補充」新發現', f'''
<p>第 2 層是 C3k2 區塊，裡面有 4 個卷積。資料流向：輸入 {xin.shape[1]} 張 → 1×1 卷積變 {a1.shape[1]} 張 → 拆成 a、b 兩半（各 {ya.shape[1]} 張）→ b 經過「瓶頸」（兩次 3×3 卷積）→ 跟 b 本身相加（殘差）→ a、b、相加結果疊成 {cat.shape[1]} 張 → 1×1 卷積變 {OUTS[2].shape[1]} 張。</p>
<h3>殘差相加（第 {cc} 號通道，位置 ({ox1}, {oy1})）</h3>
{eq(f'b ＝ {n(float(yb_[0, cc, oy1, ox1]), 4)}', f'瓶頸(b) ＝ {n(float(bt2[0, cc, oy1, ox1]), 4)}　（3×3 卷積 → BN → SiLU，再一次）', f'相加 ＝ <b>{n(float(res[0, cc, oy1, ox1]), 4)}</b>')}
<p>原本的值直接傳下去，瓶頸只負責加上新的東西。層數很深時，訊息也不會越傳越弱。</p>
<h3>最後的 1×1 卷積（第 {co} 號輸出）</h3>
<p>1×1 卷積不看鄰居，只把同一個位置上 {r2['cin']} 個通道「加權相加」。貢獻最大的 12 項：</p>
{bars([(f'#{c} 權重×值', p2[c], n(p2[c], 4)) for c in o2], np.abs(p2).max(), True)}
{eq(f'{r2["cin"]} 項加總 S ＝ {n(r2["S"], 4)}', f'BatchNorm → {n(r2["yb"], 4)}　SiLU → <b>{n(r2["z"], 4)}</b>')}
{ok(n(float(OUTS[2][0, co, oy1, ox1]), 4))}''')

wm = np.nanmax(win)
sec('sppf', 'SPPF', 'SPPF：連取三次最大值，一格就能看到大範圍', f'''
<p>到第 9 層時，圖已經縮成 10×10，每格對應原圖 32×32 像素。SPPF 在每格周圍 5×5 的範圍取最大值（超出邊界的不算），連做三次。第 {c9} 號通道、位置 ({gx9}, {gy9}) 的 5×5 視窗：</p>
{grid(win, hl=lambda r, c: win[r, c] == wm, cap='黃色那格是最大值')}
{eq(f'第 1 次（看 5×5）→ {n(float(m1[0, c9, gy9, gx9]), 4)}', f'第 2 次（等於看 9×9）→ {n(float(m2[0, c9, gy9, gx9]), 4)}', f'第 3 次（等於看 13×13，整張圖）→ {n(float(m3[0, c9, gy9, gx9]), 4)}')}
<p>把原本的和三次結果疊成 {s1.shape[1]}×4 ＝ {4 * s1.shape[1]} 張，再用 1×1 卷積混合成 256 張。取最大值不需要乘法，所以很便宜。</p>''')

top = np.argsort(-wv)[:6]
sec('attn', '注意力', '注意力：每一格去「問」其他 99 格', f'''
<p>第 10 層的注意力讓遠方的格子互相參考，例如杖頭那格能知道拳頭在哪裡。以棍子所在的第 ({gx9}, {gy9}) 格、第 1 個注意力頭為例：</p>
<ol><li>這格算出一個<b>查詢向量 q</b>（{A.key_dim} 個數字，前 8 個：{'、'.join(n(v_, 2) for v_ in qv[:8])}）。</li>
<li>每一格都有一個<b>鑰匙 k</b>。q 和每一格的 k 做點積（對應相乘再相加），再乘 1/√{A.key_dim} ＝ {A.scale:.3f}，得到 100 個分數。</li>
<li><b>softmax</b>：每個分數取 e 的次方，再除以全部的總和，結果是 100 個加起來剛好等於 1 的權重。</li>
<li>輸出 ＝ Σ 權重 × 那一格的<b>值 v</b>。</li></ol>
<div class=two>{fig(I['asc'], '原始分數（白框＝發問的格子）')}{fig(I['awt'], 'softmax 後的權重')}</div>
<div class=scroll><table class=t><thead><tr><th>格子</th><th>分數</th><th>e^(分數−最大)</th><th>權重</th></tr></thead><tbody>
{''.join(f'<tr><td>({t % 10}, {t // 10})</td><td class=num>{n(sv[t], 2)}</td><td class=num>{ex[t]:.3f}</td><td class=num>{wv[t]:.3f}</td></tr>' for t in top)}
</tbody></table></div><p class=note>100 格的 e^ 總和 ＝ {ex.sum():.3f}；權重總和 ＝ {wv.sum():.3f}。softmax 會放大差距：分數只差一點，權重就差很多。</p>''')

sec('neck', '頸部', '頸部：把抽象的小圖放大，和細節多的大圖疊在一起', f'''
<p><b>上採樣</b>：每格直接複製成 2×2，不需要乘法。</p>
<div class=row3>{grid(bl, cap='10×10 的 2×2 小塊')}<span class=op>→</span>{grid(bu, cap='20×20 的 4×4 小塊')}</div>
<p><b>合併</b>：把 {u.shape[0]} 張放大後的圖，和骨幹第 6 層的 {OUTS[6].shape[1]} 張（20×20、細節較多）疊成 {OUTS[12].shape[1]} 張，只是疊在一起。之後再過 C3k2；同樣的事再做一次到 40×40，再反方向縮回 20×20、10×10。</p>
<p>最後得到三組結果，送進預測頭：40×40（64 張，抓小東西）、20×20（128 張）、10×10（256 張，抓大東西）。</p>''')

o3 = np.argsort(-np.abs(p3))
sec('head', '預測頭：信心', f'預測頭：這格是魔杖的信心是 {conf[best]:.3f}', f'''
<p>2,100 個位置（40² ＋ 20² ＋ 10²）各自回答「這裡是不是魔杖」。下面三張是信心的熱圖，亮的代表高分。背景的直線和手臂都是暗的，只有手握棍子的地方亮起來。</p>
<div class=three>{fig(I['cf40'], '40×40（每格 8 像素）')}{fig(I['cf20'], '20×20（每格 16 像素）')}{fig(I['cf10'], '10×10（每格 32 像素）')}</div>
<p>最高分的是 {sizes[sc]}×{sizes[sc]} 的第 ({gx}, {gy}) 格。它的信心分支經過兩組 3×3 卷積後，最後一步是 1×1 卷積：{len(xv)} 個特徵各乘一個權重，再加上偏移。貢獻最大的 14 項：</p>
{bars([(f'特徵 #{c}　{n(xv[c], 2)} × {n(w3[c], 2)}', p3[c], n(p3[c], 4)) for c in o3[:14]], np.abs(p3).max(), True)}
{eq(f'其餘 {len(xv) - 14} 項合計 {n(p3[o3[14:]].sum(), 4)}', f'{len(xv)} 項加總 ＝ {n(p3.sum(), 4)}，加偏移 {n(b3, 4)} ＝ 原始分數 {n(logit, 4)}',
     f'sigmoid：1 ÷ (1 + e^({n(-logit, 4)})) ＝ 1 ÷ {1 + math.exp(-logit):.4f} ＝ <b>{sig(logit):.4f}</b>')}
{ok(f'{conf[best]:.4f}')}
<p>遊戲裡信心低於 0.4，就當作沒拿東西。</p>''')

SIDE = ['左', '上', '右', '下']
sec('dfl', '框（DFL）', '框的邊界：猜 0～15 每個答案的機率，再取期望值', f'''
<p>框的四個邊各用 16 個數字表示：不是直接猜一個距離，而是給 0～15 格每個答案一個分數，經過 softmax 變成機率，再算期望值 Σ i × 機率。以「左邊」為例：</p>
<div class=scroll><table class="t dfl"><thead><tr><th>i</th><th>分數</th><th>e^(分數−最大)</th><th>機率</th><th>i × 機率</th><th></th></tr></thead><tbody>
{''.join(f'<tr{" class=hl" if P[0, i] > .1 else ""}><td class=num>{i}</td><td class=num>{n(lg[0, i], 2)}</td><td class=num>{E[0, i]:.4f}</td><td class=num>{P[0, i]:.4f}</td><td class=num>{i * P[0, i]:.4f}</td><td class=bar><span class=pos style="width:{P[0, i] * 100:.1f}%"></span></td></tr>' for i in range(16))}
</tbody></table></div>
{eq(f'e^ 總和 ＝ {E[0].sum():.4f}；期望值 ＝ <b>{EV[0]:.3f} 格</b> × 步長 {st} ＝ {EV[0] * st:.1f} 像素',
     '四個邊：' + '、'.join(f'{SIDE[i]} {EV[i]:.2f} 格（{EV[i] * st:.0f} px）' for i in range(4)))}
<p class=note>框只在訓練時輔助；遊戲用的是下一段的兩個點。</p>''')

sec('points', '兩個點', '兩個點：（原始值 × 2 ＋ 格子座標）× 步長', f'''
<p>同一格的關鍵點分支輸出 6 個原始數字：{'、'.join(n(v_, 3) for v_ in kr)}，依序是拳心的 x、y、看得見，以及杖頭的 x、y、看得見。</p>
<div class=two>{fig(I['pts'], f'黃框＝第 ({gx}, {gy}) 格；箭頭指向算出來的兩點（格線每 {st} 像素）')}<div>
<h3 class=blue>拳心</h3>{eq(f'x ＝ ({n(kr[0], 4)} × 2 ＋ {gx}) × {st} ＝ <b>{G[0]:.2f}</b>', f'y ＝ ({n(kr[1], 4)} × 2 ＋ {gy}) × {st} ＝ <b>{G[1]:.2f}</b>', f'看得見 ＝ sigmoid({n(kr[2], 2)}) ＝ {sig(kr[2]):.4f}')}
<h3 class=red>杖頭</h3>{eq(f'x ＝ ({n(kr[3], 4)} × 2 ＋ {gx}) × {st} ＝ <b>{T[0]:.2f}</b>', f'y ＝ ({n(kr[4], 4)} × 2 ＋ {gy}) × {st} ＝ <b>{T[1]:.2f}</b>', f'看得見 ＝ sigmoid({n(kr[5], 2)}) ＝ {sig(kr[5]):.4f}')}
</div></div>
<p>乘 2 讓點可以落在格子外面：杖頭常常離拳頭很遠，不一定在同一格裡。</p>
<h3>換回原畫面</h3>{eq(f'扣掉上方補的 {py} 列，再除以縮放 {k:.2f}', f'拳心 ({Gs[0]:.1f}, {Gs[1]:.1f})　杖頭 ({Ts[0]:.1f}, {Ts[1]:.1f})')}''')

sec('game', '遊戲處理', '遊戲拿到兩個點之後，還有三道防線', f'''
<ol><li><b>門檻</b>：信心低於 0.4，就當作這一幀沒拿東西。</li>
<li><b>確認 0.5 秒</b>：要連續被認定是魔杖 0.5 秒，才出現光點和光痕；確認前中斷超過 0.2 秒就重新計時。出現之後，要找不到超過 0.5 秒才消失，短暫找不到時光點停在最後的位置。</li>
<li><b>去掉亂跳</b>：新的杖頭如果比上一個遠超過 0.05 ＋ 5 × 經過秒數（以畫面寬度為 1），就先不理；同一個新位置連續出現 3 幀，或已經過了 0.3 秒，才接受。</li></ol>
<p>手機上，每一幀先縮成 320×240 送進模型（優先用 WebGPU，不行就用 WASM），算完才拿下一幀，所以畫面不會卡住。</p>''')

sec('summary', '總結', '模型其實只做這幾件事，重複幾億次', f'''
<div class=scroll><table class=t><thead><tr><th>運算</th><th>在哪裡</th><th>怎麼算</th></tr></thead><tbody>
<tr><td>卷積</td><td>幾乎每一層</td><td>對應相乘、全部加起來</td></tr>
<tr><td>BatchNorm</td><td>每個卷積後</td><td>(S − μ) ÷ √(σ² + ε) × γ + β</td></tr>
<tr><td>SiLU</td><td>每個卷積後</td><td>y ÷ (1 + e^(−y))</td></tr>
<tr><td>取最大值</td><td>SPPF</td><td>5×5 範圍裡挑最大</td></tr>
<tr><td>注意力</td><td>第 10 層</td><td>點積 → softmax → 加權平均</td></tr>
<tr><td>複製放大／疊通道</td><td>頸部</td><td>不用乘法</td></tr>
<tr><td>sigmoid</td><td>信心、看得見</td><td>1 ÷ (1 + e^(−x))</td></tr>
<tr><td>期望值</td><td>框</td><td>softmax 後 Σ i × 機率</td></tr>
<tr><td>解碼</td><td>兩個點</td><td>(原始值 × 2 ＋ 格子) × 步長</td></tr></tbody></table></div>
<p>{nparam:,} 個權重全都是從 3 萬多張合成圖學出來的。這張畫面一共 {tot / 1e6:.0f} M 次乘加，最後得到信心 {conf[best]:.3f}、拳心 ({Gs[0]:.0f}, {Gs[1]:.0f})、杖頭 ({Ts[0]:.0f}, {Ts[1]:.0f})。</p>
<p class=note>這張是合成的驗證圖。換成真實截圖：<code>python train/explain_web.py 圖片路徑</code></p>''')

# ───── 組頁面 ─────
CSS = '''/* VOICE 技術說明書：冷靜、精確，數字是主角
   IDEA 工程計算書：一頁一頁算給你看，每個結果都有出處
   PICTURE 首屏是模型實際看到的畫面加上算出來的兩點，下面一條「圖變小、張數變多」的流程帶
   COLOUR 白底黑字、混凝土灰面板、安全黃只標「答案」
   TYPE Hanken Grotesk + Noto Sans TC，數字用等寬數字
   LAYOUT 桌機左側固定目錄＋右側內容；手機上方標題、圖，目錄按鈕浮在右下 */
:root{color-scheme:light dark;--bg:light-dark(#fff,#1a1a19);--ink:light-dark(#111,#ecebe6);--mute:light-dark(#5d5d58,#a5a49d);--pane:light-dark(#ebebe7,#262624);--line:light-dark(#d8d8d4,#3a3a37);--hi:#ffe600;--hiInk:#111;--blue:light-dark(#1d5fd1,#77a7ff);--red:light-dark(#c4321f,#ff7a66)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:24px;scroll-behavior:smooth}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
body{margin:0;background:var(--bg);color:var(--ink);font:16.5px/1.65 "Hanken Grotesk","Noto Sans TC",system-ui,sans-serif;overflow-x:clip}
img{max-width:100%;display:block}
h1{font-size:clamp(32px,4.6vw,50px);line-height:1.08;letter-spacing:-.02em;margin:0 0 14px;text-wrap:balance;font-weight:700}
h2{font-size:clamp(24px,3vw,32px);line-height:1.15;letter-spacing:-.01em;margin:0 0 14px;text-wrap:balance}
h3{font-size:18px;margin:26px 0 8px}h4{margin:0;font-size:15px;align-self:center;width:2.5em}
.blue{color:var(--blue)}.red{color:var(--red)}
.top{padding:clamp(24px,4vw,56px) max(5vw,16px) 28px;border-bottom:1px solid var(--line)}
.lead{font-size:19px;max-width:60ch;margin:0 0 26px;color:var(--mute)}
.hero{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:28px;align-items:stretch}
.hero img{width:100%;border-radius:4px}
.kf{display:grid;grid-template-columns:1fr 1fr;gap:2px;background:var(--line);border:1px solid var(--line);align-content:stretch}
.kf div{background:var(--bg);padding:16px 18px;display:flex;flex-direction:column;justify-content:center}
.kf b{font-size:clamp(28px,3.4vw,42px);line-height:1;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.kf span{color:var(--mute);font-size:14px;margin-top:6px}
.kf .ans{background:var(--hi);color:var(--hiInk)}.kf .ans span{color:#333}
.flow{display:flex;gap:8px;align-items:flex-end;overflow-x:auto;padding:26px 0 4px}
.st{flex:1 0 92px;display:flex;flex-direction:column;align-items:center;text-align:center;font-size:13px;color:var(--mute)}
.st i{display:block;background:var(--pane);border:1.5px solid var(--ink);margin-bottom:10px}
.st b{color:var(--ink);font-size:14px}
.wrap{display:grid;grid-template-columns:230px minmax(0,1fr);max-width:1240px;margin:0 auto}
nav.toc{position:sticky;top:0;align-self:start;max-height:100vh;overflow:auto;padding:28px 12px 28px max(16px,2vw);border-right:1px solid var(--line)}
.toc a{display:flex;gap:10px;padding:7px 10px;color:var(--mute);text-decoration:none;border-radius:4px;font-size:15px;line-height:1.35}
.toc a span{font-variant-numeric:tabular-nums;width:1.4em;flex:none}
.toc a:hover{background:var(--pane);color:var(--ink)}
.toc a.on{background:var(--hi);color:var(--hiInk);font-weight:600}
.toc a:focus-visible,.pn a:focus-visible,#tb:focus-visible{outline:3px solid var(--blue);outline-offset:2px}
main{padding:0 max(4vw,16px) 80px}
section{padding:44px 0 36px;border-bottom:1px solid var(--line);max-width:880px}
section>p,section li{max-width:68ch}
.k{color:var(--mute);font-size:14px;margin:0 0 6px}
.two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px;align-items:start;margin:18px 0}
.three{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:18px 0}
figure{margin:0}figure.im img{width:100%;border-radius:3px;image-rendering:auto}
figcaption{font-size:13.5px;color:var(--mute);margin-top:6px}
.row3{display:flex;flex-wrap:wrap;gap:10px 12px;align-items:center;margin:12px 0}
.op{font-size:22px;color:var(--mute)}
.gr{overflow-x:auto}
table.g{border-collapse:separate;border-spacing:3px;font-variant-numeric:tabular-nums;font-size:14px}
.g td{background:var(--pane);padding:4px 7px;text-align:right;white-space:nowrap}
.g td.hl,tr.hl td{background:var(--hi);color:var(--hiInk)}
.eq{background:var(--pane);border-left:3px solid var(--ink);padding:12px 16px;margin:12px 0;font-variant-numeric:tabular-nums;overflow-x:auto}
.eq div{white-space:nowrap;line-height:1.9}
.ok{font-weight:600}.ok b{background:var(--hi);color:var(--hiInk);padding:1px 6px}
.note{color:var(--mute);font-size:14.5px}
.scroll{overflow-x:auto;margin:12px 0}
table.t{border-collapse:collapse;font-size:15px;width:100%}
.t th{text-align:left;font-weight:600;color:var(--mute);font-size:13.5px;border-bottom:1.5px solid var(--ink);padding:6px 10px}
.t td{border-bottom:1px solid var(--line);padding:6px 10px;vertical-align:middle}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.layers img{width:64px;height:auto;border-radius:2px}
.layers td{white-space:nowrap}
td.bar{width:30%;min-width:90px;position:relative}
td.bar span{position:absolute;top:30%;height:40%;background:var(--ink)}
td.bar span.neg{background:var(--red)}td.bar i{position:absolute;left:50%;top:15%;height:70%;border-left:1px solid var(--mute)}
.layers td.bar span{left:0}
table.bars{border-collapse:collapse;width:100%;font-size:14.5px}
.bars th{text-align:left;font-weight:500;padding:4px 12px 4px 0;white-space:nowrap;font-variant-numeric:tabular-nums}
.bars td{padding:4px 0;height:28px}.bars td.num{padding-left:12px;width:6em}
.pn{display:flex;justify-content:space-between;gap:12px;margin-top:28px;font-size:15px}
.pn a{color:var(--ink);text-decoration:none;border:1px solid var(--line);padding:10px 14px;border-radius:4px;min-height:44px;display:flex;align-items:center}
.pn a:hover{background:var(--pane)}
#tb{display:none}
code{background:var(--pane);padding:1px 6px;border-radius:3px;overflow-wrap:anywhere}
@media(max-width:900px){.wrap{display:block}nav.toc{position:fixed;inset:auto 12px 76px auto;max-height:70vh;width:min(300px,calc(100vw - 24px));background:var(--bg);border:1px solid var(--line);border-radius:8px;box-shadow:0 8px 30px rgba(0,0,0,.25);display:none;z-index:5;padding:10px}
nav.toc.open{display:block}#tb{display:flex;align-items:center;gap:8px;position:fixed;right:12px;bottom:16px;z-index:6;background:var(--ink);color:var(--bg);border:0;border-radius:24px;padding:0 20px;height:48px;font:600 16px "Hanken Grotesk","Noto Sans TC",sans-serif;cursor:pointer}}
@media(max-width:700px){.flow{flex-wrap:wrap;overflow:visible}.st{flex:1 0 28%}.hero{grid-template-columns:1fr}.two{grid-template-columns:1fr}.three{grid-template-columns:repeat(3,minmax(0,1fr));gap:6px}}'''

flow = [('畫面', f'{sw}×{sh}', 3, 120), ('補邊', '3×320×320', 3, 120), ('骨幹前段', '64×80×80', 64, 80), ('骨幹後段', '256×10×10', 256, 34), ('頸部', '三組 40/20/10', 128, 56), ('預測頭', '2,100 格', 11, 46), ('兩個點', '拳心＋杖頭', 1, 20)]
def stack(ch, s): nn_ = max(1, int(math.log2(ch)) - 1) if ch > 1 else 1; return f'<i style="width:{s}px;height:{s}px;box-shadow:' + ','.join(f'{j * 4}px {-j * 4}px 0 -1px var(--bg),{j * 4}px {-j * 4}px 0 0 var(--ink)' for j in range(1, nn_)) + ('none' if nn_ == 1 else '') + '"></i>'
flowh = ''.join(f'<div class=st>{stack(c, s)}<b>{a}</b>{b}</div>' for a, b, c, s in flow)
toc = ''.join(f'<a href="#{i}"><span>{j + 1}</span>{nv}</a>' for j, (i, nv, h, b) in enumerate(SECS))
body = ''
for j, (i, nv, h, b) in enumerate(SECS):
    pv = f'<a href="#{SECS[j - 1][0]}">← {SECS[j - 1][1]}</a>' if j else '<span></span>'
    nx = f'<a href="#{SECS[j + 1][0]}">{SECS[j + 1][1]} →</a>' if j + 1 < len(SECS) else '<a href="#top">回到最上面 ↑</a>'
    body += f'<section id="{i}"><p class=k>第 {j + 1} 段／共 {len(SECS)} 段</p><h2>{h}</h2>{b}<div class=pn>{pv}{nx}</div></section>'

HTML = f'''<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>魔杖模型計算過程</title>
<meta name="claude:search" content="把魔杖偵測 AI 模型（YOLO 姿態模型）對一張畫面的完整計算過程，用真實數字一步步展開的說明網頁。左側目錄可以跳到卷積、BatchNorm、SiLU、注意力、預測頭、DFL、關鍵點解碼等各段，由上往下逐段閱讀。像一本工程計算書，數字表格配上特徵圖與熱圖。">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@400;500;600;700&family=Noto+Sans+TC:wght@400;500;700&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body>
<header class=top id=top><h1>魔杖模型怎麼從一張畫面算出棍子</h1>
<p class=lead>同一張畫面從頭算到尾：每一種運算都用真實數字算一次，並且跟模型的實際輸出比對過（誤差小於 0.2%）。左邊目錄可以直接跳到任何一段。</p>
<div class=hero>{fig(I['hero'], '模型看到的畫面；橘點＝拳心，紅點＝杖頭，黃線＝推算出的棍子')}
<div class=kf><div class=ans><b>{conf[best]:.3f}</b><span>是魔杖的信心（門檻 0.4）</span></div><div><b>{tot / 1e6:.0f} M</b><span>一張畫面的乘加次數</span></div>
<div><b>{nparam / 1e6:.2f} M</b><span>訓練學出來的權重</span></div><div><b>2,100</b><span>候選位置，挑最高分</span></div>
<div><b>({Gs[0]:.0f}, {Gs[1]:.0f})</b><span>拳心座標</span></div><div><b>({Ts[0]:.0f}, {Ts[1]:.0f})</b><span>杖頭座標</span></div></div></div>
<div class=flow>{flowh}</div><p class=note>流程：圖越來越小、張數越來越多（方塊大小＝解析度，疊幾層＝張數多寡），最後在 2,100 個位置各給一個答案。</p></header>
<div class=wrap><nav class=toc id=toc aria-label="目錄">{toc}</nav><main>{body}</main></div>
<button id=tb aria-controls=toc aria-expanded=false>目錄</button>
<script>{{
const toc=document.getElementById('toc'),tb=document.getElementById('tb'),links=[...toc.querySelectorAll('a')];
tb.addEventListener('click',()=>{{const o=toc.classList.toggle('open');tb.setAttribute('aria-expanded',o)}});
links.forEach(a=>a.addEventListener('click',()=>{{toc.classList.remove('open');tb.setAttribute('aria-expanded',false)}}));
const mark=id=>links.forEach(a=>a.classList.toggle('on',a.getAttribute('href')==='#'+id));
const obs=new IntersectionObserver(es=>{{for(const e of es)if(e.isIntersecting)mark(e.target.id)}},{{rootMargin:'-20% 0px -70% 0px'}});
document.querySelectorAll('main section').forEach(s=>obs.observe(s));
if(location.hash)mark(location.hash.slice(1));
}}</script></body></html>'''
open(f'{OD}/index.html', 'w', encoding='utf-8').write(HTML)
print('完成', OD, len(HTML), '字元', len(os.listdir(OD + '/img')), '張圖')
