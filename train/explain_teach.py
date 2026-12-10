# 教學版說明網頁（講法參考李宏毅教授：先講要解決的問題，再講做法；每個名詞都有「是什麼／在做什麼／為什麼要」）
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


# ═════════ 教學版內容：先講「要解決什麼問題」，再講做法；每個名詞都有小卡 ═════════
import csv
T_ = T   # 杖頭座標（下面 T 改當名詞連結函式）
TERMS = {   # 名詞, 英文, 是什麼, 在做什麼, 為什麼要
 'model': ('模型', 'Model', '一個很大的數學函式，裡面有很多可以調整的數字。', '輸入一張圖，輸出「有沒有魔杖」「拳心在哪」「杖頭在哪」。', '棍子的顏色、長短、角度、握法太多種，人寫不出規則；所以改成給電腦看很多例子，讓它自己調出答案。'),
 'param': ('參數（權重、偏移）', 'Parameter / Weight / Bias', f'函式裡的未知數。這個模型總共有 {nparam:,} 個。', '權重決定「每個輸入要看重多少」，偏移是最後再加上的一個常數。', '它們不是人設定的，是訓練時自動調出來的；模型「學到的東西」就存在這些數字裡。'),
 'tensor': ('張量', 'Tensor', '多維的數字陣列。', '一張彩色圖 ＝ 3 × 高 × 寬 的數字方塊。', '電腦只會算數字，所以圖片要先變成數字。'),
 'channel': ('通道', 'Channel', '張量裡的其中「一張」圖。', '一開始的 3 個通道是紅、綠、藍；之後每個通道是一個偵測器的結果。', '每種特徵各存一張，互不干擾，下一層才能自由組合。'),
 'letterbox': ('補邊', 'Letterbox', '等比例縮放後，在空出來的地方補灰色，變成正方形。', '讓任何大小的畫面都變成 320×320。', '模型只吃固定大小；如果直接拉伸，棍子的角度會變，算出來的方向就不準。'),
 'norm255': ('數值縮放（÷255）', 'Normalization', '把 0～255 的像素值除以 255。', '讓輸入落在 0～1 之間。', '數字範圍太大，訓練時會很不穩定。'),
 'conv': ('卷積', 'Convolution', '把一小塊輸入和一組權重「對應位置相乘、全部加起來」，然後滑過整張圖，每個位置都做一次。', '在整張圖上找某一種小樣式（例如斜的亮暗交界）。', '利用兩個觀察：找小樣式只要看一小塊（感受野），同一種樣式可能出現在任何地方（參數共享）。'),
 'filter': ('偵測器（濾波器）', 'Filter / Kernel', '一組權重，大小是 3×3×輸入通道數。', '對某一種樣式反應特別大，其他樣式反應小。', '每個偵測器負責找一種特徵；一層有很多個，就能同時找很多種。'),
 'rf': ('感受野', 'Receptive field', '一個輸出點「看得到」的輸入範圍。', '第 0 層每點只看 3×3；疊越多層，看到的範圍越大。', '一開始只要找小樣式，不必看整張圖，能省下大量參數；後面的層再把小樣式拼成大東西。'),
 'share': ('參數共享', 'Parameter sharing', '同一個偵測器用同一組權重，掃過圖上所有位置。', '在左上角找斜線，和在右下角找斜線，用的是同一組數字。', '棍子可能出現在畫面任何地方，沒必要每個位置各學一次。'),
 'stride': ('步長', 'Stride', '偵測器每次往旁邊移動幾格。', '步長 2 會讓輸出的長、寬都變成一半。', '減少計算量，也讓後面的層用同樣的 3×3 看到更大的範圍。'),
 'padding': ('補零', 'Padding', '在輸入的邊緣外面多補一圈 0。', '讓偵測器在邊緣也能完整地放上去。', '不補的話，每經過一層圖就縮一圈，邊緣的東西也會被忽略。'),
 'fmap': ('特徵圖', 'Feature map', '一個偵測器在整張圖上的輸出結果。', '亮的地方代表「這裡有這種樣式」。', '它就是下一層的輸入，讓下一層在「樣式」上繼續找更大的樣式。'),
 'bn': ('批次正規化', 'BatchNorm', '公式 (S − μ) ÷ √(σ² + ε) × γ + β。', '把每個偵測器的輸出拉回差不多的範圍。', '就像把各科考試換成標準分數再比較：每個偵測器的數字大小差很多，統一後訓練比較快、比較穩。γ 和 β 讓模型自己決定最後要什麼範圍。'),
 'act': ('激活函數', 'Activation function', '每個數字都經過一個「彎曲」的函數。', '讓模型不只是乘法加法的直線組合。', '只有乘加的話，疊 100 層也等於 1 層的乘加，畫不出複雜的形狀；加了彎曲，疊越多層越能表達複雜的東西。'),
 'silu': ('SiLU', 'Sigmoid Linear Unit', 'y × sigmoid(y)，也就是 y ÷ (1 + e^(−y))。', '負的值壓到接近 0，正的值幾乎原封不動。', '像一個軟的開關：有特徵就讓它通過，沒有就關掉。比硬切的 ReLU 平滑，訓練效果比較好。'),
 'sigmoid': ('sigmoid', 'Sigmoid', '1 ÷ (1 + e^(−x))。', '把任何數字壓到 0～1 之間。', '0～1 可以直接當成「機率」或「有多確定」來讀。'),
 'layer': ('層', 'Layer', '一次完整的運算；它的輸出是下一層的輸入。', '一層一層從簡單到複雜：邊緣 → 形狀 → 手拿著棍子。', '每一層只要在前一層的基礎上多組合一點，難的問題就被拆成很多個簡單的步驟。'),
 'conv1x1': ('1×1 卷積', '1×1 Convolution', '偵測器只有 1×1 大小，只看同一個位置。', '把同一個位置上所有通道的值「加權相加」。', '用來混合不同偵測器的結果、改變通道數，而且非常便宜。'),
 'residual': ('殘差連接', 'Residual connection', '輸出 ＝ 輸入 ＋ 新算出來的東西。', '把原本的資訊直接往下傳，新的計算只負責「補充」。', '像傳話遊戲：如果每個人只能憑記憶重說，傳到後面就走樣；讓原話直接傳下去，每個人只加註解，很深的網路才訓練得動。'),
 'bottleneck': ('瓶頸', 'Bottleneck', '兩個 3×3 卷積組成的小模組，常搭配殘差連接。', '在輸入上多找一層特徵，再加回去。', '它是 C3k2 裡面真正「做事」的地方。'),
 'c3k2': ('C3k2 區塊', 'C3k2 block', '先把通道拆成兩半：一半經過瓶頸，一半直接傳，最後疊起來用 1×1 卷積混合。', '在不花太多計算的情況下，多找一層特徵。', '只讓一半的資料做昂貴的計算，效果差不多，但手機跑得快。'),
 'backbone': ('骨幹', 'Backbone', '模型的第 0～10 層。', '把圖片轉成一疊越來越小、越來越抽象的特徵圖。', '負責「看懂」畫面裡有什麼。'),
 'pool': ('最大池化', 'Max pooling', '在一個範圍裡只留下最大值。', '只保留「這附近有沒有這種特徵」，不管精確位置。', '沒有參數、不用乘法，非常便宜；把圖縮小也不會改變「有沒有棍子」。'),
 'sppf': ('SPPF', 'Spatial Pyramid Pooling – Fast', '連續做 3 次 5×5 最大池化，把每一次的結果都疊起來。', '同時得到看 5×5、9×9、13×13 範圍的資訊。', '讓一格就能知道「附近很大範圍裡有沒有棍子」，對大小不同的棍子都有用。'),
 'attn': ('自注意力', 'Self-attention', '每一格依照「和自己有多相關」，去取用其他所有格子的資訊。', '讓距離很遠的兩格也能互相參考。', '卷積只看得到鄰居；但杖頭那格需要知道遠處的拳頭在哪，才能判斷這真的是一根被握著的棍子。'),
 'qkv': ('查詢、鑰匙、值', 'Query / Key / Value', '每一格算出三個向量：q＝我想找什麼、k＝我是什麼、v＝我能提供什麼。', '用 q 和每一格的 k 比對決定要聽誰的，再按比例拿走對方的 v。', '把「找誰」和「拿什麼」分開，模型可以更有彈性地決定怎麼溝通。'),
 'dot': ('點積', 'Dot product', '兩組數字對應相乘再相加。', '衡量兩個向量有多像。', '越像，值越大，所以可以拿來當「相關程度」。'),
 'softmax': ('softmax', 'Softmax', 'e^(每個分數) ÷ 全部 e^(分數) 的總和。', '把一組分數變成加起來剛好等於 1 的比例。', '比例可以直接當權重或機率；而且分數差一點，比例就差很多，能凸顯最重要的那幾個。'),
 'upsample': ('上採樣', 'Upsample', '每一格直接複製成 2×2。', '把小圖放大兩倍。', '小圖要先放大，才能和大圖疊在一起。'),
 'concat': ('合併', 'Concatenation', '把兩疊特徵圖在通道方向疊在一起。', '下一層可以同時看到兩邊的資訊。', '大圖細節多、位置準；小圖看得廣、比較懂整體。兩個一起看，才能又認得出來又定得準。'),
 'neck': ('頸部', 'Neck', '模型的第 11～22 層。', '把不同大小的特徵圖混在一起，最後輸出三種大小。', '魔杖在畫面裡可大可小、可遠可近，需要不同的格子大小來抓。'),
 'head': ('預測頭', 'Head', '模型的最後一層，有三組分支：信心、框、關鍵點。', '把特徵翻譯成答案。', '前面都在「理解」，這裡才「回答」。'),
 'grid': ('格子', 'Grid / Anchor', '把畫面切成 40×40、20×20、10×10，一共 2,100 格。', '每一格都當一個小偵測員，回答「我這附近有沒有魔杖、兩個點在哪」。', '整張圖只要算一次，所有位置就同時有答案，這就是 YOLO（You Only Look Once）快的原因。'),
 'logit': ('原始分數', 'Logit', 'sigmoid 之前的數字，可以是任何正負值。', '正得越多代表越像，負得越多代表越不像。', '網路直接輸出不受限的數字比較好學，最後再用 sigmoid 換成 0～1。'),
 'conf': ('信心', 'Confidence', '0～1 之間的數字。', '代表「這格有魔杖」的把握有多大。', '遊戲用它來決定要不要相信這一幀：低於 0.4 就當作沒拿東西。'),
 'dfl': ('DFL', 'Distribution Focal Loss', '距離不直接猜一個數，而是給 0～15 每個答案一個機率。', '最後取期望值當答案。', '邊界模糊的時候（例如動態模糊），可以說「大概在 3 或 4 之間」，比硬猜一個數準。'),
 'ev': ('期望值', 'Expected value', 'Σ 數值 × 機率。', '按機率加權平均。', '可以得到介於整數之間的答案，例如 3.7 格。'),
 'kpt': ('關鍵點', 'Keypoint', '模型要找的特定點：拳心、杖頭。', '兩點連成一線，就是棍子。', '遊戲只需要知道杖頭在哪、棍子朝哪，不需要描出整根棍子的輪廓。'),
 'decode': ('解碼', 'Decode', '（原始值 × 2 ＋ 格子座標）× 步長。', '把「相對於格子的小數字」換成真正的像素座標。', '要網路直接輸出 0～320 的大數字很難學；只輸出「離我這格偏多少」的小數字比較容易。'),
 'mac': ('乘加', 'MAC (Multiply–Accumulate)', '乘一次再加進總和。', '用來計算模型有多「重」。', '估算手機每秒能跑幾張；這個模型一張畫面約 8 億次。'),
 'loss': ('損失', 'Loss', '一個數字，表示模型的答案和正確答案差多少。', '訓練時要讓它越小越好。', '有了「差多少」，電腦才知道參數該往哪邊調。'),
 'gd': ('梯度下降', 'Gradient descent', '算出每個參數往哪個方向動，損失會變小，然後往那邊動一小步。', '一直重複，參數就慢慢調到好的位置。', '266 萬個參數不可能人工調，只能讓電腦用這個方法自動找。'),
 'epoch': ('訓練輪數', 'Epoch', '把所有訓練圖片完整看過一遍，算一輪。', '這個模型訓練了 80 輪。', '只看一遍學不會，要反覆看很多遍。'),
 'synth': ('合成資料', 'Synthetic data', '用 3D 的手握各種棍子，由電腦畫出來的圖。', '每張圖都自動附上正確答案（拳心、杖頭在哪）。', '真實照片要一張張人工標記，太慢；合成圖可以一次做幾萬張，各種角度、握法、背景都有。'),
 'yolo': ('YOLO', 'You Only Look Once', '一種只看一次整張圖，就同時輸出所有答案的模型架構。', '這個模型是 YOLO11n-pose（n＝最小號，pose＝找關鍵點）。', '速度快，適合每秒要跑好幾十張的遊戲。'),
 'onnx': ('ONNX／WebGPU／WASM', 'Runtime', 'ONNX 是模型的檔案格式；WebGPU、WASM 是瀏覽器執行運算的方式。', '讓同一個模型能在手機瀏覽器裡跑。', 'WebGPU 用顯示卡最快；不支援時改用 WASM（用 CPU）。'),
}
where = {}
def cards(*keys, sec_id=''):
    h = ''
    for kx in keys:
        nm, en, a, b, c = TERMS[kx]; where.setdefault(kx, sec_id)
        h += f'<div class=card id="t-{kx}"><h4>{nm}<small>{en}</small></h4><dl><dt>是什麼</dt><dd>{a}</dd><dt>在做什麼</dt><dd>{b}</dd><dt>為什麼要</dt><dd>{c}</dd></dl></div>'
    return f'<div class=cards><p class=ch>這段出現的名詞</p>{h}</div>'
def Q(t): return f'<div class=qq><b>要解決的問題</b><p>{t}</p></div>'
def T(kx, txt=None): return f'<a class=term href="#t-{kx}">{txt or TERMS[kx][0]}</a>'

SECS = []
def sec(id_, nav, h, body): SECS.append((id_, nav, h, body))

sec('idea', '模型就是一個函式', '先講結論：模型就是一個函式', f'''
{Q('遊戲要知道玩家手上的棍子在哪裡、指向哪裡。可是棍子有長有短、顏色不同、握法不同，背景還有很多「也是直線」的東西。要怎麼寫程式判斷？')}
<p>答案是：不自己寫規則，而是找一個{T('model', '函式')}，讓它從大量例子裡學會。這個函式長這樣：</p>
<div class=fx><div class=fxbox><b>輸入</b>一張畫面<br><small>{sw}×{sh} 的彩色圖</small></div><span class=arr>→</span>
<div class="fxbox mid"><b>f（ 圖 ；θ ）</b><small>θ ＝ {nparam:,} 個{T('param', '參數')}</small></div><span class=arr>→</span>
<div class=fxbox><b>輸出</b>信心 {conf[best]:.3f}<br>拳心 ({Gs[0]:.0f}, {Gs[1]:.0f})<br>杖頭 ({Ts[0]:.0f}, {Ts[1]:.0f})</div></div>
<p>θ 是函式裡的未知數。<b>怎麼算</b>（第 2～13 段）是固定的，人設計好的；<b>θ 是多少</b>（第 15 段）是訓練時從 3 萬多張例子自動找出來的。</p>
<p>所以「模型怎麼跑」這個問題，其實就是：給定一張圖和這 {nparam/1e6:.2f} 百萬個數字，按照固定的步驟一路乘、一路加，算出答案。下面就拿這張畫面，一步一步真的算一次。每個算出來的數字都跟模型的實際輸出比對過。</p>
{cards('model', 'param', 'yolo', sec_id='idea')}''')

sec('input', '畫面補成正方形', '第一步：把畫面變成模型能吃的大小', f'''
{Q(f'模型只能接受固定大小（320×320）的正方形，但鏡頭給的是 {sw}×{sh} 的長方形。')}
<p>最直覺的做法是硬拉成正方形。但拉伸會把斜的棍子角度拉歪，算出來的方向就錯了。所以改成：等比例縮放（×{k:.2f}），上下各補 {py} 列灰色。灰色的數值是 114，不像任何東西，模型很快就學會忽略它。</p>
<div class=two>{fig(I['src'], f'原始畫面 {sw}×{sh}')}{fig(I['lb'], f'補邊後 320×320（上下各 {py} 列灰色）')}</div>
{cards('letterbox', sec_id='input')}''')

pr, pg_, pb = lb[int(mid[1]), int(mid[0])][::-1]
sec('tensor', '圖片變成數字', '對電腦來說，一張圖就是一個數字方塊', f'''
{Q('電腦不會「看」，只會算數字。')}
<p>把彩色圖拆成紅、綠、藍三張，每個像素是 0～255 的整數，再除以 255 變成 0～1。這樣一張圖就變成一個 3 × 320 × 320 的數字方塊，一共 307,200 個數字，叫做{T('tensor', '張量')}。這三張就是三個{T('channel', '通道')}。</p>
<div class=three>{fig(I['chr'], '紅色通道')}{fig(I['chg'], '綠色通道')}{fig(I['chb'], '藍色通道')}</div>
{eq(f'棍子上的一個像素 ({int(mid[0])}, {int(mid[1])})：紅 {pr} ÷ 255 ＝ {pr / 255:.3f}，綠 {pg_} ÷ 255 ＝ {pg_ / 255:.3f}，藍 {pb} ÷ 255 ＝ {pb / 255:.3f}')}
<p>後面所有的計算，都只是在這 307,200 個數字上做乘法和加法。</p>
{cards('tensor', 'channel', 'norm255', sec_id='tensor')}''')

def conv_tables(r, nm):
    return ''.join(f'<div class=row3><h5>{c}</h5>{grid(r["patch"][i], cap="輸入 3×3", sign=False)}<span class=op>×</span>{grid(r["w"][i], cap="權重 3×3")}<span class=op>＝</span>{grid(r["prod"][i], cap=f"乘積，小計 {n(r["prod"][i].sum(), 4)}")}</div>' for i, c in enumerate(nm))
sec('conv', '卷積：找小樣式', '卷積：用同一組權重，在整張圖上找同一種小樣式', f'''
{Q('要找到棍子，該從哪裡開始？如果一次看整張 320×320，每個像素都配一個權重，參數會多到學不起來。')}
<p>想想人怎麼認出一根棍子：先看到「一條斜斜的亮暗交界」，再看到「兩條平行的交界」，再看到「這個長條從手裡伸出來」。由此有兩個觀察：</p>
<ol><li><b>觀察一：找小樣式不用看整張圖。</b>「斜的亮暗交界」只要看 3×3 個像素就看得出來。所以每個偵測器只看一小塊，這一小塊叫{T('rf', '感受野')}。</li>
<li><b>觀察二：同一種樣式可能出現在任何地方。</b>棍子可能在左上，也可能在右下。所以同一個偵測器用同一組權重，掃過整張圖的每個位置，這叫{T('share', '參數共享')}。</li></ol>
<p>把這兩個觀察合起來，就是{T('conv', '卷積')}。下面實際算一次：第 0 層第 {c0} 號{T('filter', '偵測器')}在輸出位置 ({ox}, {oy}) 的值。{T('stride', '步長')}是 2、{T('padding', '補零')} 1 格，所以它看的是輸入第 {iy}～{iy + 2} 列、第 {ix}～{ix + 2} 行（左圖黃框）。</p>
<div class=two>{fig(I['zoom'], '輸入放大；黃框＝這次看的 3×3 像素')}{fig(I['f16'], '第 0 層 16 個偵測器各自的結果（特徵圖）')}</div>
<h3>算法：對應位置相乘，全部加起來</h3>
{conv_tables(r0, ['紅', '綠', '藍'])}
{eq(f'3 個顏色 × 9 格 ＝ 27 個乘積，全部加起來：S ＝ <b>{n(r0["S"], 4)}</b>')}
<p>這組權重是訓練學出來的。權重有正有負：正的位置希望亮、負的位置希望暗，所以它在「一邊亮、一邊暗」的地方總和最大，是一個<b>邊緣偵測器</b>。右圖 16 張{T('fmap', '特徵圖')}就是 16 個偵測器各自掃完整張圖的結果，亮的地方就是找到了。</p>
<p>整層：160 × 160 個位置 × 16 個偵測器 × 27 次乘法 ＝ {16 * 25600 * 27:,} 次乘法。</p>
{cards('conv', 'filter', 'rf', 'share', 'stride', 'padding', 'fmap', sec_id='conv')}''')

xs = np.linspace(-5, 5, 81); sp = ' '.join(f'{50 + xv * 9:.1f},{60 - silu(xv) * 9:.1f}' for xv in xs); yb0 = min(4.8, r0['yb'])
sec('bnact', 'BatchNorm 與 SiLU', '每次卷積之後，還要「統一刻度」再「過開關」', f'''
{Q('卷積算出來的 S 有的偵測器動不動就幾十，有的只有零點幾，刻度不一致，後面很難學。而且只有乘法和加法，模型再深也只能畫直線。')}
<h3>① {T('bn', '批次正規化（BatchNorm）')}：統一刻度</h3>
<p>就像各科考試的滿分不同，要比較就先換成標準分數：減掉平均、除以標準差。訓練時已經記下這個偵測器的平均 μ 和變異數 σ²；再乘上學到的 γ、加上 β，讓模型自己決定最後要什麼範圍。</p>
{eq('y ＝ (S − μ) ÷ √(σ² + ε) × γ + β', f'＝ ({n(r0["S"], 4)} − ({n(r0["mu"], 4)})) ÷ √({r0["var"]:.4f} + {r0["eps"]:.0e}) × {n(r0["g"], 4)} + {n(r0["b"], 4)}',
     f'＝ {n(r0["S"] - r0["mu"], 4)} ÷ {math.sqrt(r0["var"] + r0["eps"]):.4f} × {n(r0["g"], 4)} + {n(r0["b"], 4)} ＝ <b>{n(r0["yb"], 4)}</b>')}
<h3>② {T('act', '激活函數')} {T('silu', 'SiLU')}：過一個軟開關</h3>
<p>你可能會問：為什麼不能只有乘加？因為「乘完加、再乘完加」不管疊幾層，合起來還是一次乘加，永遠只能畫直線。中間加一個<b>會彎的函數</b>，疊越多層，就能組出越複雜的形狀。</p>
<div class=two><div>{eq(f'z ＝ y ÷ (1 + e^(−y))', f'＝ {n(r0["yb"], 4)} ÷ (1 + e^({n(-r0["yb"], 4)}))', f'＝ {n(r0["yb"], 4)} ÷ {1 + math.exp(-r0["yb"]):.4f} ＝ <b>{n(r0["z"], 4)}</b>')}
{ok(n(float(f0[c0, oy, ox]), 4))}<p>這裡 y 很大，代表「這裡的確有斜線邊緣」，所以 SiLU 讓它幾乎原封不動地通過。如果 y 是負的，就會被壓到接近 0，也就是「沒有」。</p></div>
<figure class=svgf><svg viewBox="0 0 100 70" role=img aria-label="SiLU 曲線"><line x1=5 y1=60 x2=95 y2=60 class=ax /><line x1=50 y1=5 x2=50 y2=68 class=ax /><polyline points="{sp}" class=cv /><circle cx="{50 + yb0 * 9:.1f}" cy="{60 - silu(yb0) * 9:.1f}" r=2.2 class=pt /></svg><figcaption>SiLU 曲線：左邊（負）趴在 0 附近，右邊（正）幾乎是直線。點＝這次的值</figcaption></figure></div>
{cards('bn', 'act', 'silu', sec_id='bnact')}''')

sub = np.array([r1['prod'][c].sum() for c in range(16)])
sec('deeper', '疊更多層', '疊第二層：在「樣式」上面找更大的樣式', f'''
{Q('第 0 層只會找邊緣，可是棍子不只是邊緣，而是「兩條平行邊緣中間夾著一條」。')}
<p>做法是再疊一{T('layer', '層')}卷積，但這次的輸入不是紅綠藍，而是第 0 層的 16 張特徵圖。第 1 層的每個偵測器同時看 16 張圖的 3×3，等於在問：「這附近是不是同時有 A 邊緣、B 邊緣，而沒有 C？」。</p>
<p>而且第 1 層的 3×3 對應到原圖已經是 7×7 的範圍；層越多，看得越大。下面是第 {c1} 號偵測器在 ({ox1}, {oy1})，16 個通道各自 9 個乘積的小計：</p>
{bars([(f'通道 {c}', sub[c], n(sub[c], 3)) for c in range(16)], np.abs(sub).max(), True)}
{eq(f'16 個小計加總 S ＝ {n(r1["S"], 4)}', f'BatchNorm → {n(r1["yb"], 4)}', f'SiLU → <b>{n(r1["z"], 4)}</b>')}
{ok(n(float(f1[c1, oy1, ox1]), 4))}
<p>黑色往右的通道在「支持」，紅色往左的在「反對」。第 {int(np.argsort(-sub)[0])}、{int(np.argsort(-sub)[1])} 號通道支持得最多，代表這個偵測器主要在找「這兩種邊緣同時出現」的地方。整層：32 個偵測器 × 80×80 個位置 × 144 ＝ {32 * 6400 * 144:,} 次乘法。</p>
{cards('layer', sec_id='deeper')}''')

p2 = r2['prod'][:, 0, 0]; o2 = np.argsort(-np.abs(p2))[:12]
sec('c3k2', 'C3k2：殘差', '層疊深了會「傳話傳歪」，所以讓原話直接傳下去', f'''
{Q('層越多看得越廣，但網路很深時，前面的資訊一層一層被改寫，傳到後面就走樣，訓練也會卡住。同時手機的計算量有限。')}
<p>玩過傳話遊戲就知道：每個人只憑記憶重說一遍，傳到第十個人就完全不一樣了。解法是讓原話直接傳下去，每個人只在旁邊<b>加註解</b>。這就是{T('residual', '殘差連接')}：輸出 ＝ 輸入 ＋ 新算的東西。</p>
<p>第 2 層是一個 {T('c3k2', 'C3k2 區塊')}，資料是這樣流的：</p>
<ol><li>輸入 {xin.shape[1]} 張 → {T('conv1x1', '1×1 卷積')}變成 {a1.shape[1]} 張</li><li>拆成 a、b 兩半，各 {ya.shape[1]} 張</li>
<li>b 經過{T('bottleneck', '瓶頸')}（兩次 3×3 卷積），結果加回 b 本身（殘差）</li><li>a、b、相加結果疊成 {cat.shape[1]} 張 → 1×1 卷積 → {OUTS[2].shape[1]} 張</li></ol>
<p>a 那一半完全不做計算，直接傳下去，所以只花一半的力氣。</p>
<h3>殘差相加（第 {cc} 號通道，位置 ({ox1}, {oy1})）</h3>
{eq(f'原話 b ＝ {n(float(yb_[0, cc, oy1, ox1]), 4)}', f'註解：瓶頸(b) ＝ {n(float(bt2[0, cc, oy1, ox1]), 4)}', f'相加 ＝ <b>{n(float(res[0, cc, oy1, ox1]), 4)}</b>')}
<h3>最後的 1×1 卷積（第 {co} 號輸出）</h3>
<p>1×1 卷積不看鄰居，只把「同一個位置」上 {r2['cin']} 個通道加權相加，等於在問：「這些偵測器的意見，合起來怎麼說？」。貢獻最大的 12 項：</p>
{bars([(f'#{c} 權重 × 值', p2[c], n(p2[c], 4)) for c in o2], np.abs(p2).max(), True)}
{eq(f'{r2["cin"]} 項加總 S ＝ {n(r2["S"], 4)}', f'BatchNorm → {n(r2["yb"], 4)}　SiLU → <b>{n(r2["z"], 4)}</b>')}
{ok(n(float(OUTS[2][0, co, oy1, ox1]), 4))}
{cards('residual', 'bottleneck', 'c3k2', 'conv1x1', 'backbone', sec_id='c3k2')}''')

wm = np.nanmax(win)
sec('sppf', 'SPPF：拉遠看', 'SPPF：不管精確位置，只問「附近有沒有」', f'''
{Q('到第 9 層，圖已經縮成 10×10，每格代表原圖 32×32 像素。但棍子很長，常常跨好幾格；一格要怎麼知道「整根棍子」的事？')}
<p>第三個觀察：<b>把圖縮小，不會改變「有沒有棍子」</b>。所以可以在一個範圍裡只留最大值，這叫{T('pool', '最大池化')}。它不用乘法、沒有參數，非常便宜。</p>
<p>{T('sppf', 'SPPF')} 把 5×5 的最大池化連做三次。每多做一次，就等於看得更大：5×5 → 9×9 → 13×13（已經超過整張 10×10）。第 {c9} 號通道在 ({gx9}, {gy9}) 的 5×5 視窗：</p>
{grid(win, hl=lambda r, c: win[r, c] == wm, cap='黃色＝最大值；— ＝超出邊界不算')}
{eq(f'第 1 次（看 5×5）→ {n(float(m1[0, c9, gy9, gx9]), 4)}', f'第 2 次（等於看 9×9）→ {n(float(m2[0, c9, gy9, gx9]), 4)}', f'第 3 次（等於看 13×13）→ {n(float(m3[0, c9, gy9, gx9]), 4)}')}
<p>最後把原本的和三次的結果疊成 {s1.shape[1]} × 4 ＝ {4 * s1.shape[1]} 張，再用 1×1 卷積混成 256 張。這樣每一格同時知道「我這裡」「附近」「更遠」三種範圍的情況。</p>
{cards('pool', 'sppf', sec_id='sppf')}''')

top = np.argsort(-wv)[:6]
sec('attn', '注意力：遠距離溝通', '注意力：讓每一格去「問」其他所有格', f'''
{Q('卷積只看得到鄰居。可是杖頭那格要判斷「我是不是一根被握著的棍子的頭」，必須知道遠處的拳頭在哪裡。')}
<p>想像 100 個格子在開會。每一格都準備三樣東西：</p>
<ul><li><b>q（查詢）</b>：我想找什麼樣的格子？</li><li><b>k（鑰匙）</b>：我是什麼樣的格子？（名牌）</li><li><b>v（值）</b>：如果你聽我的，我提供這些資訊。</li></ul>
<p>每一格拿自己的 q 去和每個人的 k 做{T('dot', '點積')}：越像，分數越高。分數經過 {T('softmax', 'softmax')} 變成加起來等於 1 的比例，再照比例把大家的 v 加起來。這就是{T('attn', '自注意力')}。</p>
<p>以棍子所在的第 ({gx9}, {gy9}) 格為例，它的 q 前 8 個數字：{'、'.join(n(v_, 2) for v_ in qv[:8])}（共 {A.key_dim} 個）。和 100 格的 k 做點積，再乘 1/√{A.key_dim} ＝ {A.scale:.3f}（讓分數不要太大）：</p>
<div class=two>{fig(I['asc'], '原始分數（白框＝發問的格子）')}{fig(I['awt'], 'softmax 後的比例：只有少數幾格拿到大份')}</div>
<div class=scroll><table class=t><thead><tr><th>被問的格子</th><th>分數</th><th>e^(分數 − 最大)</th><th>比例</th></tr></thead><tbody>
{''.join(f'<tr><td>({t % 10}, {t // 10})</td><td class=num>{n(sv[t], 2)}</td><td class=num>{ex[t]:.3f}</td><td class=num>{wv[t]:.3f}</td></tr>' for t in top)}
</tbody></table></div>
<p class=note>100 格的 e^ 總和 ＝ {ex.sum():.3f}；比例總和 ＝ {wv.sum():.3f}。分數差一點，e^ 之後就差一截，這就是 softmax「凸顯重點」的效果。</p>
{cards('attn', 'qkv', 'dot', 'softmax', sec_id='attn')}''')

sec('neck', '頸部：大小一起看', '頸部：看得懂的小圖 ＋ 位置準的大圖', f'''
{Q('骨幹最後的 10×10 很「懂」畫面，但每格 32 像素，位置很粗；前面 40×40 的圖位置準，但還不太懂。魔杖又可大可小。')}
<p>做法是把兩種圖混在一起：</p>
<ol><li>{T('upsample', '上採樣')}：把 10×10 每格複製成 2×2，變成 20×20。</li>
<li>{T('concat', '合併')}：和骨幹第 6 層的 20×20（{OUTS[6].shape[1]} 張）疊在一起，變成 {OUTS[12].shape[1]} 張。</li>
<li>再過 C3k2 消化；同樣的事再做一次到 40×40，然後反方向縮回 20×20、10×10。</li></ol>
<div class=row3>{grid(bl, cap='10×10 的 2×2 小塊')}<span class=op>→</span>{grid(bu, cap='放大成 20×20 的 4×4 小塊')}</div>
<p>最後得到三種大小的結果，交給預測頭：40×40（抓小的、遠的魔杖）、20×20、10×10（抓大的、近的魔杖）。</p>
{cards('upsample', 'concat', 'neck', sec_id='neck')}''')

o3 = np.argsort(-np.abs(p3))
sec('head', '預測頭：信心', f'預測頭：2,100 個小偵測員，最有把握的是 {conf[best]:.3f}', f'''
{Q('最後要回答「魔杖在哪」。可是魔杖可能在畫面任何地方，要怎麼回答？')}
<p>把畫面切成{T('grid', '格子')}：40×40 ＋ 20×20 ＋ 10×10 ＝ 2,100 格。每一格都是一個小偵測員，各自回答「我這附近有沒有魔杖」。整張圖只算一次，2,100 個答案同時出來，這就是 YOLO（You Only Look Once）的意思。</p>
<div class=three>{fig(I['cf40'], '40×40（每格 8 像素）')}{fig(I['cf20'], '20×20（每格 16 像素）')}{fig(I['cf10'], '10×10（每格 32 像素）')}</div>
<p>越亮越有把握。背景的直線、手臂都是暗的，只有手握著棍子的地方亮起來：模型學到的不是「直線」，而是「被手握著的細長東西」。</p>
<h3>最高分那格是怎麼算的</h3>
<p>{sizes[sc]}×{sizes[sc]} 的第 ({gx}, {gy}) 格。前面經過兩組卷積後，最後一步把 {len(xv)} 個特徵各乘一個權重再相加，得到{T('logit', '原始分數')}。貢獻最大的 14 項：</p>
{bars([(f'特徵 #{c}　{n(xv[c], 2)} × {n(w3[c], 2)}', p3[c], n(p3[c], 4)) for c in o3[:14]], np.abs(p3).max(), True)}
{eq(f'其餘 {len(xv) - 14} 項合計 {n(p3[o3[14:]].sum(), 4)}', f'{len(xv)} 項加總 {n(p3.sum(), 4)}，加上偏移 {n(b3, 4)} ＝ 原始分數 {n(logit, 4)}',
     f'{T("sigmoid")}：1 ÷ (1 + e^({n(-logit, 4)})) ＝ 1 ÷ {1 + math.exp(-logit):.4f} ＝ <b>{sig(logit):.4f}</b>')}
{ok(f'{conf[best]:.4f}')}
<p>原始分數可以是任何正負數，sigmoid 把它壓成 0～1，就能當成{T('conf', '信心')}來讀。遊戲裡信心低於 0.4，就當作沒拿東西。</p>
{cards('head', 'grid', 'logit', 'sigmoid', 'conf', sec_id='head')}''')

SIDE = ['左', '上', '右', '下']
sec('dfl', '框：機率投票', '框的邊界：不硬猜一個數，而是讓 16 個答案投票', f'''
{Q('棍子在揮動時會模糊，邊界到底在哪其實不確定。要模型直接猜「左邊離中心 3.7 格」很難學。')}
<p>{T('dfl', 'DFL')} 的想法是：給 0、1、2、…、15 格每個答案一個分數，用 softmax 變成機率，再取{T('ev', '期望值')}。模型可以說「大概 3 或 4，比較偏 4」，而不必硬給一個數。以「左邊」為例：</p>
<div class=scroll><table class="t dfl"><thead><tr><th>i（格）</th><th>分數</th><th>e^(分數 − 最大)</th><th>機率</th><th>i × 機率</th><th></th></tr></thead><tbody>
{''.join(f'<tr{" class=hl" if P[0, i] > .1 else ""}><td class=num>{i}</td><td class=num>{n(lg[0, i], 2)}</td><td class=num>{E[0, i]:.4f}</td><td class=num>{P[0, i]:.4f}</td><td class=num>{i * P[0, i]:.4f}</td><td class=bar><span class=pos style="width:{P[0, i] * 100:.1f}%"></span></td></tr>' for i in range(16))}
</tbody></table></div>
{eq(f'期望值 ＝ Σ i × 機率 ＝ <b>{EV[0]:.3f} 格</b>，× 步長 {st} ＝ {EV[0] * st:.1f} 像素', '四個邊：' + '、'.join(f'{SIDE[i]} {EV[i]:.2f} 格' for i in range(4)))}
<p class=note>框主要在訓練時幫忙；遊戲用的是下一段的兩個點。</p>
{cards('dfl', 'ev', sec_id='dfl')}''')

sec('points', '兩個點', '兩個點：從「離我這格偏多少」換回像素座標', f'''
{Q('遊戲只需要兩個點：拳心和杖頭，連起來就是棍子。但要網路直接吐出 0～320 的座標很難學。')}
<p>所以讓網路只輸出「離這格偏多少」的小數字，再{T('decode', '解碼')}：（原始值 × 2 ＋ 格子座標）× 步長。乘 2 是為了讓點可以落在格子外面，因為杖頭常常離拳頭很遠。</p>
<p>同一格的{T('kpt', '關鍵點')}分支輸出 6 個數字：{'、'.join(n(v_, 3) for v_ in kr)}，依序是拳心 x、y、看得見，以及杖頭 x、y、看得見。</p>
<div class=two>{fig(I['pts'], f'黃框＝第 ({gx}, {gy}) 格；箭頭指向算出的兩點（格線每 {st} 像素）')}<div>
<h3 class=c1>拳心</h3>{eq(f'x ＝ ({n(kr[0], 4)} × 2 ＋ {gx}) × {st} ＝ <b>{G[0]:.2f}</b>', f'y ＝ ({n(kr[1], 4)} × 2 ＋ {gy}) × {st} ＝ <b>{G[1]:.2f}</b>', f'看得見 ＝ sigmoid({n(kr[2], 2)}) ＝ {sig(kr[2]):.4f}')}
<h3 class=c2>杖頭</h3>{eq(f'x ＝ ({n(kr[3], 4)} × 2 ＋ {gx}) × {st} ＝ <b>{T_[0]:.2f}</b>', f'y ＝ ({n(kr[4], 4)} × 2 ＋ {gy}) × {st} ＝ <b>{T_[1]:.2f}</b>', f'看得見 ＝ sigmoid({n(kr[5], 2)}) ＝ {sig(kr[5]):.4f}')}
</div></div>
<h3>換回原本的畫面</h3>{eq(f'扣掉上方補的 {py} 列，再除以縮放 {k:.2f}', f'拳心 ({Gs[0]:.1f}, {Gs[1]:.1f})　杖頭 ({Ts[0]:.1f}, {Ts[1]:.1f})')}
{cards('kpt', 'decode', sec_id='points')}''')

sec('layers', '全部串起來', f'全部串起來：24 層，一張畫面 {tot / 1e6:.0f} M 次乘加', f'''
<p>前面看的都是其中幾層的一個點。整個模型就是這 24 層依序做下去。右邊的小圖是每層「變化最大」的一張特徵圖：越往後，圖越小，也越看不出原本的樣子，因為它表示的是更抽象的東西。</p>
<div class=scroll><table class="t layers"><thead><tr><th>層</th><th>部位</th><th>種類</th><th>輸出（張數 × 高 × 寬）</th><th>{T('mac', '乘加')}</th><th></th><th>特徵圖</th></tr></thead><tbody>{layer_rows}</tbody></table></div>
<p>最花時間的是前面解析度高的層。手機上一張畫面要 {tot / 1e6:.0f} M 次乘加，所以模型要選最小號（n），輸入也只用 320。</p>
{cards('mac', sec_id='layers')}''')

# 訓練曲線
rows = list(csv.DictReader(open(os.path.join(os.path.dirname(WTS), '..', 'results.csv'))))
lt = [sum(float(r[c]) for c in r if c.strip().startswith('train/')) for r in rows]; lv = [sum(float(r[c]) for c in r if c.strip().startswith('val/')) for r in rows]
mp = [float(r['metrics/mAP50-95(P)'].strip() if 'metrics/mAP50-95(P)' in r else 0) for r in rows]
mx_ = max(lt + lv)
def poly(v): return ' '.join(f'{40 + i * 540 / (len(v) - 1):.1f},{20 + (1 - x / mx_) * 200:.1f}' for i, x in enumerate(v))
ndata = len(os.listdir(os.path.join(H0, 'data/images/train'))) if os.path.isdir(os.path.join(H0, 'data/images/train')) else 30000
sec('train', '參數從哪來', f'那 {nparam / 1e6:.2f} M 個參數是怎麼來的？', f'''
{Q('前面每一步用到的權重、偏移、γ、β，都是現成的數字。它們從哪裡來？')}
<p>訓練就是三個步驟：</p>
<ol><li><b>寫出有未知數的函式</b>：就是前面那 24 層，未知數是 {nparam:,} 個參數。一開始全部是亂數。</li>
<li><b>定義什麼叫「好」</b>：準備 {ndata:,} 張{T('synth', '合成圖')}，每張都知道正確的拳心、杖頭在哪。模型答案和正確答案差多少，就是{T('loss', '損失')}。</li>
<li><b>找出讓損失最小的參數</b>：用{T('gd', '梯度下降')}，每看一批圖，就把每個參數往「讓損失變小」的方向微調一點。全部圖看過一遍叫一個{T('epoch', '輪')}，這個模型練了 {len(rows)} 輪。</li></ol>
<figure class=svgf><svg viewBox="0 0 600 250" role=img aria-label="訓練過程損失下降"><line x1=40 y1=220 x2=580 y2=220 class=ax /><line x1=40 y1=20 x2=40 y2=220 class=ax />
<polyline points="{poly(lt)}" class=cv /><polyline points="{poly(lv)}" class="cv c2" /><text x=40 y=240 class=tx>第 1 輪</text><text x=580 y=240 class=tx text-anchor=end>第 {len(rows)} 輪</text>
<text x=575 y="{20 + (1 - lt[-1] / mx_) * 200 - 8:.0f}" class=tx text-anchor=end>訓練圖的損失 {lt[0]:.2f} → {lt[-1]:.2f}</text><text x=575 y="{20 + (1 - lv[-1] / mx_) * 200 + 18:.0f}" class="tx c2" text-anchor=end>沒看過的驗證圖 {lv[0]:.2f} → {lv[-1]:.2f}</text></svg>
<figcaption>損失一路往下：模型越練越準。沒看過的驗證圖也跟著下降，代表它不是死背，而是真的學會了</figcaption></figure>
<p>訓練完，兩個點的準確度指標（mAP50-95）從第 1 輪的 {mp[0]:.2f} 升到 {mp[-1]:.2f}（1 是滿分）。不過這是在合成圖上的成績，真實鏡頭的表現還要實際玩過才知道。</p>
{cards('synth', 'loss', 'gd', 'epoch', sec_id='train')}''')

sec('game', '遊戲裡怎麼用', '遊戲拿到兩個點之後，還有三道防線', f'''
{Q('模型偶爾會看錯一兩幀；如果直接拿來畫光痕，光點會亂跳。')}
<ol><li><b>門檻</b>：信心低於 0.4，就當作這一幀沒拿東西。</li>
<li><b>確認 0.5 秒</b>：要連續被認定是魔杖 0.5 秒，才出現光點和光痕；確認前中斷超過 0.2 秒就重新計時。出現之後，要找不到超過 0.5 秒才消失。</li>
<li><b>去掉亂跳</b>：新的杖頭如果離上一個超過 0.05 ＋ 5 × 經過秒數（畫面寬度算 1），就先不理；同一個新位置連續出現 3 幀，或已經過了 0.3 秒，才接受。</li></ol>
<p>手機上，每一幀先縮成 320×240 送進模型（{T('onnx', 'WebGPU，不行就用 WASM')}），算完才拿下一幀，所以畫面不會卡住。</p>
{cards('onnx', sec_id='game')}''')

gl = ''.join(f'<tr><td><a href="#t-{kx}">{v[0]}</a></td><td>{v[1]}</td><td>{v[3]}</td><td><a href="#{where.get(kx, "")}">{dict((s[0], s[1]) for s in SECS).get(where.get(kx, ""), "")}</a></td></tr>' for kx, v in TERMS.items())
sec('glossary', '名詞小辭典', '名詞小辭典', f'''
<p>全部名詞照出現順序排列。點名詞會跳到它的完整解釋卡（是什麼／在做什麼／為什麼要）。</p>
<div class=scroll><table class="t gl"><thead><tr><th>名詞</th><th>英文</th><th>在做什麼</th><th>出現在</th></tr></thead><tbody>{gl}</tbody></table></div>
<p class=note>這張是合成的驗證圖。想換成真實截圖：<code>python train/explain_teach.py 圖片路徑</code></p>''')

# ───── 組頁面 ─────
CSS = '''/* VOICE 上課講義：口語、先問問題再給答案，數字是證據
   IDEA 一份課堂講義：每段「要解決的問題」→ 直覺 → 真的算一次 → 名詞小卡
   PICTURE 首屏是「函式」示意：畫面 → f(圖;θ) → 答案，旁邊是模型實際看到的畫面
   COLOUR 白底黑字、混凝土灰面板、安全黃只標「答案與目前位置」
   TYPE Hanken Grotesk + Noto Sans TC，數字等寬
   LAYOUT 桌機左側固定目錄＋右側內容；手機上方標題、圖，右下「目錄」按鈕 */
:root{color-scheme:light dark;--bg:light-dark(#fff,#1a1a19);--ink:light-dark(#111,#ecebe6);--mute:light-dark(#5d5d58,#a5a49d);--pane:light-dark(#ebebe7,#262624);--line:light-dark(#d8d8d4,#3a3a37);--hi:#ffe600;--hiInk:#111;--c1:light-dark(#d9730d,#ffa14d);--c2:light-dark(#c4321f,#ff7a66)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:24px;scroll-behavior:smooth}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
body{margin:0;background:var(--bg);color:var(--ink);font:16.5px/1.75 "Hanken Grotesk","Noto Sans TC",system-ui,sans-serif;overflow-x:clip}
img{max-width:100%;display:block}
h1{font-size:clamp(32px,4.6vw,50px);line-height:1.08;letter-spacing:-.02em;margin:0 0 14px;text-wrap:balance}
h2{font-size:clamp(24px,3vw,32px);line-height:1.2;margin:0 0 16px;text-wrap:balance}
h3{font-size:18px;margin:28px 0 8px}h5{margin:0;font-size:15px;width:2em}
.c1{color:var(--c1)}.c2{color:var(--c2)}
.top{padding:clamp(24px,4vw,56px) max(5vw,16px) 32px;border-bottom:1px solid var(--line)}
.lead{font-size:18.5px;max-width:62ch;margin:0 0 24px;color:var(--mute)}
.lead a{color:inherit}
.hero{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,1fr);gap:28px}
.kf{display:grid;grid-template-columns:1fr 1fr;gap:1px;background:var(--line);border:1px solid var(--line)}
.kf div{background:var(--bg);padding:16px 18px;display:flex;flex-direction:column;justify-content:center}
.kf b{font-size:clamp(26px,3.2vw,40px);line-height:1;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.kf span{color:var(--mute);font-size:14px;margin-top:6px}
.kf .ans{background:var(--hi);color:var(--hiInk)}.kf .ans span{color:#333}
.wrap{display:grid;grid-template-columns:230px minmax(0,1fr);max-width:1240px;margin:0 auto}
nav.toc{position:sticky;top:0;align-self:start;max-height:100vh;overflow:auto;padding:28px 12px 28px max(16px,2vw);border-right:1px solid var(--line)}
.toc a{display:flex;gap:10px;padding:7px 10px;color:var(--mute);text-decoration:none;border-radius:4px;font-size:15px;line-height:1.35}
.toc a span{font-variant-numeric:tabular-nums;width:1.4em;flex:none}
.toc a:hover{background:var(--pane);color:var(--ink)}
.toc a.on{background:var(--hi);color:var(--hiInk);font-weight:600}
a:focus-visible,#tb:focus-visible{outline:3px solid var(--c1);outline-offset:2px}
main{padding:0 max(4vw,16px) 80px}
section{padding:44px 0 36px;border-bottom:1px solid var(--line);max-width:880px}
section>p,section li{max-width:68ch}
.k{color:var(--mute);font-size:14px;margin:0 0 6px}
.qq{border:1.5px solid var(--ink);padding:14px 18px;margin:0 0 20px;max-width:68ch}
.qq b{font-size:14px}.qq p{margin:4px 0 0;font-size:17.5px}
a.term{color:inherit;text-decoration:underline dotted 1.5px;text-underline-offset:4px;font-weight:600}
a.term:hover{background:var(--hi);color:var(--hiInk)}
.fx{display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin:18px 0}
.fxbox{border:1.5px solid var(--ink);padding:14px 18px;flex:1 1 160px;line-height:1.6}
.fxbox b{display:block;font-size:14px;color:var(--mute)}.fxbox.mid{background:var(--hi);color:var(--hiInk);text-align:center}.fxbox.mid b{font-size:22px;color:var(--hiInk)}
.fxbox small{display:block;font-size:14px}.arr{font-size:26px}
.two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px;align-items:start;margin:18px 0}
.three{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:18px 0}
figure{margin:0}figure.im img{width:100%;border-radius:3px}
figcaption{font-size:13.5px;color:var(--mute);margin-top:6px;line-height:1.5}
.svgf{margin:18px 0}.svgf svg{width:100%;height:auto;display:block;max-height:340px}
.ax,.cv{vector-effect:non-scaling-stroke}.ax{stroke:var(--mute);stroke-width:1}.cv{fill:none;stroke:var(--ink);stroke-width:2.2}.cv.c2{stroke:var(--c2)}.pt{fill:var(--c2)}
.tx{font-size:14px;fill:var(--ink);paint-order:stroke;stroke:var(--bg);stroke-width:4px}.tx.c2{fill:var(--c2)}
.row3{display:flex;flex-wrap:wrap;gap:10px 12px;align-items:center;margin:12px 0}
.op{font-size:22px;color:var(--mute)}
.gr{overflow-x:auto}
table.g{border-collapse:separate;border-spacing:3px;font-variant-numeric:tabular-nums;font-size:14px;line-height:1.4}
.g td{background:var(--pane);padding:4px 7px;text-align:right;white-space:nowrap}
.g td.hl,tr.hl td{background:var(--hi);color:var(--hiInk)}
.eq{background:var(--pane);border-left:3px solid var(--ink);padding:12px 16px;margin:12px 0;font-variant-numeric:tabular-nums;overflow-x:auto}
.eq div{white-space:nowrap;line-height:1.9}
.ok{font-weight:600}.ok b{background:var(--hi);color:var(--hiInk);padding:1px 6px}
.note{color:var(--mute);font-size:14.5px}
.scroll{overflow-x:auto;margin:12px 0}
table.t{border-collapse:collapse;font-size:15px;width:100%;line-height:1.5}
.t th{text-align:left;font-weight:600;color:var(--mute);font-size:13.5px;border-bottom:1.5px solid var(--ink);padding:6px 10px}
.t td{border-bottom:1px solid var(--line);padding:7px 10px;vertical-align:middle}
.t a{color:inherit}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.layers img{width:64px;border-radius:2px}.layers td{white-space:nowrap}
td.bar{width:30%;min-width:90px;position:relative}
td.bar span{position:absolute;top:30%;height:40%;background:var(--ink)}
td.bar span.neg{background:var(--c2)}td.bar i{position:absolute;left:50%;top:15%;height:70%;border-left:1px solid var(--mute)}
.layers td.bar span{left:0}
table.bars{border-collapse:collapse;width:100%;font-size:14.5px}
.bars th{text-align:left;font-weight:500;padding:4px 12px 4px 0;white-space:nowrap;font-variant-numeric:tabular-nums}
.bars td{padding:4px 0;height:28px}.bars td.num{padding-left:12px;width:6em}
.cards{margin-top:28px;display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:12px}
.ch{grid-column:1/-1;margin:0;font-weight:600;font-size:15px}
.card{background:var(--pane);padding:14px 16px;border-radius:4px;scroll-margin-top:24px}
.card:target{outline:3px solid var(--hi)}
.card h4{margin:0 0 8px;font-size:17px;line-height:1.3}.card small{display:block;font-weight:400;color:var(--mute);font-size:13px}
.card dl{margin:0;font-size:14.5px;line-height:1.6}.card dt{font-weight:600;font-size:13px;color:var(--mute);margin-top:6px}.card dd{margin:0}
.pn{display:flex;justify-content:space-between;gap:12px;margin-top:28px;font-size:15px}
.pn a{color:var(--ink);text-decoration:none;border:1px solid var(--line);padding:10px 14px;border-radius:4px;min-height:44px;display:flex;align-items:center}
.pn a:hover{background:var(--pane)}
#tb{display:none}
code{background:var(--pane);padding:1px 6px;border-radius:3px;overflow-wrap:anywhere}
@media(max-width:900px){.wrap{display:block}nav.toc{position:fixed;inset:auto 12px 76px auto;max-height:70vh;width:min(300px,calc(100vw - 24px));background:var(--bg);border:1px solid var(--line);border-radius:8px;box-shadow:0 8px 30px rgba(0,0,0,.25);display:none;z-index:5;padding:10px}
nav.toc.open{display:block}#tb{display:flex;align-items:center;position:fixed;right:12px;bottom:16px;z-index:6;background:var(--ink);color:var(--bg);border:0;border-radius:24px;padding:0 20px;height:48px;font:600 16px "Hanken Grotesk","Noto Sans TC",sans-serif;cursor:pointer}}
@media(max-width:700px){.hero{grid-template-columns:1fr}.two{grid-template-columns:1fr}.three{gap:6px}.arr{transform:rotate(90deg);width:100%;text-align:center}}'''

toc = ''.join(f'<a href="#{i}"><span>{j + 1}</span>{nv}</a>' for j, (i, nv, h, b) in enumerate(SECS))
body = ''
for j, (i, nv, h, b) in enumerate(SECS):
    pv = f'<a href="#{SECS[j - 1][0]}">← {SECS[j - 1][1]}</a>' if j else '<span></span>'
    nx = f'<a href="#{SECS[j + 1][0]}">{SECS[j + 1][1]} →</a>' if j + 1 < len(SECS) else '<a href="#top">回到最上面 ↑</a>'
    body += f'<section id="{i}"><p class=k>第 {j + 1} 段／共 {len(SECS)} 段</p><h2>{h}</h2>{b}<div class=pn>{pv}{nx}</div></section>'
HTML = f'''<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>魔杖模型計算過程</title>
<meta name="claude:search" content="用上課講義的方式，一步步解說魔杖偵測 AI 模型（YOLO 姿態模型）怎麼從一張畫面算出棍子：每段先講要解決的問題，再用真實數字算一次，並附上每個名詞「是什麼、在做什麼、為什麼要」的解釋卡和名詞小辭典。左側目錄可跳到任一段。">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@400;500;600;700&family=Noto+Sans+TC:wght@400;500;700&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body>
<header class=top id=top><h1>AI 怎麼從一張畫面找到魔杖</h1>
<p class=lead>每一段都先講「遇到什麼問題」，再講「怎麼解決」，最後拿同一張畫面真的算一次。數字都跟模型的實際輸出比對過。有虛線底線的名詞可以點，每段最後也有名詞小卡。講法參考<a href="https://speech.ee.ntu.edu.tw/~hylee/">李宏毅教授的機器學習課程</a>：先問為什麼，再看怎麼做。</p>
<div class=hero>{fig(I['hero'], '模型看到的畫面；橘點＝拳心，紅點＝杖頭，黃線＝算出來的棍子')}
<div class=kf><div class=ans><b>{conf[best]:.3f}</b><span>是魔杖的信心（門檻 0.4）</span></div><div><b>{tot / 1e6:.0f} M</b><span>一張畫面的乘加次數</span></div>
<div><b>{nparam / 1e6:.2f} M</b><span>訓練學出來的參數</span></div><div><b>2,100</b><span>個小偵測員，挑最有把握的</span></div>
<div><b>({Gs[0]:.0f}, {Gs[1]:.0f})</b><span>拳心座標</span></div><div><b>({Ts[0]:.0f}, {Ts[1]:.0f})</b><span>杖頭座標</span></div></div></div></header>
<div class=wrap><nav class=toc id=toc aria-label="目錄">{toc}</nav><main>{body}</main></div>
<button id=tb aria-controls=toc aria-expanded=false>目錄</button>
<script>{{
const toc=document.getElementById('toc'),tb=document.getElementById('tb'),links=[...toc.querySelectorAll('a')];
tb.addEventListener('click',()=>{{const o=toc.classList.toggle('open');tb.setAttribute('aria-expanded',o)}});
links.forEach(a=>a.addEventListener('click',()=>{{toc.classList.remove('open');tb.setAttribute('aria-expanded',false)}}));
const mark=id=>links.forEach(a=>a.classList.toggle('on',a.getAttribute('href')==='#'+id));
const obs=new IntersectionObserver(es=>{{for(const e of es)if(e.isIntersecting)mark(e.target.id)}},{{rootMargin:'-20% 0px -70% 0px'}});
document.querySelectorAll('main section').forEach(s=>obs.observe(s));
const h=location.hash.slice(1),s0=h&&document.getElementById(h);if(s0)mark(s0.closest('section')?.id||h);
}}</script></body></html>'''
open(f'{OD}/index.html', 'w', encoding='utf-8').write(HTML)
print('完成', OD, len(HTML), '字元；名詞', len(TERMS), '個')
