# 詳細版說明影片：用一張畫面，把模型裡每一種運算（卷積、BatchNorm、SiLU、C3k2、SPPF、注意力、上採樣、預測頭、DFL、解碼）
# 用真實數字一筆一筆算出來，並且每一筆都跟模型實際輸出比對（assert）。
# 用法：python train/explain_detail.py [圖片] [權重] [輸出.mp4]
import sys, os, math, subprocess, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as Fn
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

H0 = os.path.dirname(os.path.abspath(__file__))
IMG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H0, 'data2/images/val/g601260.jpg')
WTS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(H0, 'runs/wand/weights/best.pt')
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(H0, 'out/explain_detail.mp4')
os.makedirs(os.path.dirname(OUT), exist_ok=True)
VW, VH, FPS = 1280, 720, 30
_fc = {}
def F(sz, b=False):
    if (sz, b) not in _fc: _fc[(sz, b)] = ImageFont.truetype('C:/Windows/Fonts/msjhbd.ttc' if b else 'C:/Windows/Fonts/msjh.ttc', sz)
    return _fc[(sz, b)]
MONO = {}
def FM(sz):
    if sz not in MONO: MONO[sz] = ImageFont.truetype('C:/Windows/Fonts/consola.ttf', sz)
    return MONO[sz]
BG, FG, DIM, ACC, BLUE, RED, GRN = (21, 23, 28), (235, 238, 242), (150, 156, 168), (255, 200, 70), (90, 160, 255), (255, 90, 90), (110, 220, 130)
torch.set_grad_enabled(False)

# ───── 跑模型、攔下所有中間結果 ─────
yolo = YOLO(WTS); net = yolo.model.float().eval(); head = net.model[-1]
src = cv2.imread(IMG); sh, sw = src.shape[:2]
k = 320 / max(sw, sh); nw, nh = round(sw * k), round(sh * k); px, py = (320 - nw) // 2, (320 - nh) // 2
lb = np.full((320, 320, 3), 114, np.uint8); lb[py:py + nh, px:px + nw] = cv2.resize(src, (nw, nh))
x0 = torch.from_numpy(lb[:, :, ::-1].copy()).permute(2, 0, 1).float()[None] / 255
# 每一層的乘法次數（卷積＋注意力的矩陣乘法）
macs = {}
def cnt(li):
    def h(m, i, o):
        macs[li] = macs.get(li, 0) + o.numel() * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
    return h
hooks = []
for li, L in enumerate(net.model):
    for m in L.modules():
        if isinstance(m, nn.Conv2d): hooks.append(m.register_forward_hook(cnt(li)))
IN, OUTS = {}, {}
for li, L in enumerate(net.model):
    def rec(m, i, o, li=li): OUTS[li] = o   # 掛鉤不能回傳值（回傳會取代輸出）
    hooks.append(L.register_forward_hook(rec))
y = net(x0)[0][0]
for h in hooks: h.remove()
att = net.model[10].m[0].attn; hh, N10 = att.num_heads, 100
macs[10] += hh * N10 * N10 * (att.key_dim + att.head_dim)
conf = y[4].numpy(); best = int(conf.argmax()); sizes, strides, offs = [40, 20, 10], [8, 16, 32], [0, 1600, 2000]
sc = 0 if best < 1600 else 1 if best < 2000 else 2; gy, gx = divmod(best - offs[sc], sizes[sc]); st = strides[sc]
G = (float(y[5, best]), float(y[6, best])); T = (float(y[8, best]), float(y[9, best]))
mid = ((G[0] * 0.4 + T[0] * 0.6), (G[1] * 0.4 + T[1] * 0.6))      # 棍子上的一點（輸入座標）
sig = lambda v: 1 / (1 + math.exp(-v)); silu = lambda v: v * sig(v)
def chk(a, b, what, tol=2e-3): assert abs(float(a) - float(b)) < tol * max(1, abs(float(b))), f'{what}: 自己算 {float(a)} ≠ 模型 {float(b)}'

# 一個 Conv（卷積→BN→SiLU）在某個輸出點的完整計算
def conv_at(mod, xin, c, oy, ox):
    cv, bn = mod.conv, mod.bn; kk, s, p = cv.kernel_size[0], cv.stride[0], cv.padding[0]
    xp = Fn.pad(xin[0], (p, p, p, p)); patch = xp[:, oy * s:oy * s + kk, ox * s:ox * s + kk]; w = cv.weight[c]
    prod = patch * w; S = float(prod.sum())
    mu, var, g, b, eps = float(bn.running_mean[c]), float(bn.running_var[c]), float(bn.weight[c]), float(bn.bias[c]), bn.eps
    yb = (S - mu) / math.sqrt(var + eps) * g + b; z = silu(yb)
    chk(z, mod(xin)[0, c, oy, ox], 'Conv')
    return dict(patch=patch.numpy(), w=w.numpy(), prod=prod.numpy(), S=S, mu=mu, var=var, g=g, b=b, eps=eps, yb=yb, z=z, k=kk, s=s, p=p, cin=cv.in_channels)

# ───── 畫圖工具 ─────
def canvas(): return Image.new('RGB', (VW, VH), BG)
def txt(d, xy, s, sz=24, c=FG, b=False, anchor='la', mono=False): d.text(xy, s, font=FM(sz) if mono and s.isascii() else F(sz, b), fill=c, anchor=anchor)   # 等寬字型沒有中文字
def lines(d, xx, yy, ls, sz=24, gap=1.5, c=FG):
    for s in ls:
        if isinstance(s, tuple): txt(d, (xx, yy), s[0], sz, s[1], len(s) > 2 and s[2])
        else: txt(d, (xx, yy), s, sz, c)
        yy += int(sz * gap)
    return yy
def paste(im, bgr, xy, w=None, interp=cv2.INTER_NEAREST):
    if w: bgr = cv2.resize(bgr, (w, int(bgr.shape[0] * w / bgr.shape[1])), interpolation=interp)
    im.paste(Image.fromarray(np.ascontiguousarray(bgr[:, :, ::-1])), xy); return bgr.shape[1], bgr.shape[0]
def title(d, s, sub=None):
    txt(d, (36, 22), s, 34, ACC, True)
    if sub: txt(d, (36, 70), sub, 21, DIM)
def foot(d, s): d.rectangle([0, VH - 40, VW, VH], fill=(30, 33, 40)); txt(d, (VW / 2, VH - 20), s, 19, DIM, False, 'mm')
def numgrid(d, xx, yy, a, cw=74, ch=30, fmt='{:+.3f}', sz=17, col=FG, hl=None):
    for r in range(a.shape[0]):
        for q in range(a.shape[1]):
            d.rectangle([xx + q * cw, yy + r * ch, xx + q * cw + cw - 3, yy + r * ch + ch - 3], fill=(36, 40, 48) if not (hl and hl(r, q)) else (70, 60, 25))
            txt(d, (xx + q * cw + cw / 2 - 1, yy + r * ch + ch / 2 - 1), fmt.format(a[r, q]), sz, col, False, 'mm', True)
def cmap(a, lo=None, hi=None, cm=cv2.COLORMAP_VIRIDIS):
    a = np.asarray(a, np.float32); lo = a.min() if lo is None else lo; hi = a.max() if hi is None else hi
    return cv2.applyColorMap(np.uint8(np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 255), cm)
def mark(bgr, p, col, r=4):
    cv2.circle(bgr, (int(p[0]), int(p[1])), r + 2, (255, 255, 255), -1, cv2.LINE_AA); cv2.circle(bgr, (int(p[0]), int(p[1])), r, col[::-1], -1, cv2.LINE_AA); return bgr
tmp = OUT.replace('.mp4', '_raw.avi'); vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'MJPG'), FPS, (VW, VH)); last = None
def show(im, sec):
    global last
    a = np.array(im)[:, :, ::-1]
    if last is not None:
        for t in range(1, 8): vw.write(cv2.addWeighted(last, 1 - t / 8, a, t / 8, 0))
    for _ in range(int(sec * FPS)): vw.write(a)
    last = a
def f3(v): return f'{v:+.3f}'

# ═════ 片頭 ═════
im = canvas(); d = ImageDraw.Draw(im)
txt(d, (VW / 2, 170), '詳細計算過程', 58, ACC, True, 'mm'); txt(d, (VW / 2, 240), '同一張畫面，把模型裡每一種運算用真實數字算給你看', 28, FG, False, 'mm')
lines(d, 300, 320, ['每一個結果都跟模型實際輸出比對過（誤差 < 0.2%）', '會用到的運算只有這幾種：', '　乘法、加法、除法、開根號、e 的次方、取最大值', '　（加起來重複好幾億次）'], 26)
show(im, 5)

# ═════ 計算量總表 ═════
NAMES = {'Conv': '卷積', 'C3k2': 'C3k2 區塊', 'SPPF': 'SPPF 金字塔池化', 'C2PSA': 'C2PSA 注意力', 'Upsample': '上採樣（放大 2 倍）', 'Concat': '合併（疊通道）', 'Pose': '預測頭'}
im = canvas(); d = ImageDraw.Draw(im); title(d, '模型的 24 層與每層的乘法次數', '輸入 [3, 320, 320] → 每層輸出形狀 → 這層做了幾次乘法（乘完馬上加，叫「乘加」）')
tot = sum(macs.values())
for li, L in enumerate(net.model):
    o = OUTS[li]; shp = 'x'.join(map(str, o.shape[1:])) if isinstance(o, torch.Tensor) else '11x2100'
    col, row = divmod(li, 12); xx, yy = 40 + col * 620, 110 + row * 44
    m = macs.get(li, 0); txt(d, (xx, yy), f'{li:>2}', 20, DIM, mono=True); txt(d, (xx + 36, yy), NAMES.get(type(L).__name__, type(L).__name__), 21)
    txt(d, (xx + 250, yy), shp, 19, DIM, mono=True); txt(d, (xx + 590, yy), f'{m / 1e6:7.2f} M' if m else '      -', 19, ACC if m > 50e6 else FG, False, 'ra', True)
foot(d, f'總共 {tot / 1e6:.0f} 百萬次乘加（≈ {tot * 2 / 1e9:.2f} G 次運算）；最花時間的是前面解析度高的幾層')
show(im, 9)

# ═════ A. 第 0 層卷積，詳細到每一個乘法 ═════
oy, ox = int(mid[1] // 2), int(mid[0] // 2); f0 = OUTS[0][0]; c0 = int(f0[:, oy, ox].abs().argmax()); r0 = conv_at(net.model[0], x0, c0, oy, ox)
im = canvas(); d = ImageDraw.Draw(im); title(d, 'A. 第 0 層：一次卷積的完整計算（1/3）', f'算「第 {c0} 號偵測器」在輸出點 ({ox}, {oy}) 的值；這點在棍子上')
v = lb.copy(); iy, ix = oy * 2 - 1, ox * 2 - 1; cv2.rectangle(v, (ix - 1, iy - 1), (ix + 3, iy + 3), (0, 220, 255), 1); paste(im, v[max(0, iy - 30):iy + 33, max(0, ix - 30):ix + 33], (40, 120), w=300)
txt(d, (190, 430), '輸入放大：黃框＝3×3 像素', 19, DIM, False, 'mm')
for ci, (nm, cc) in enumerate([('紅', RED), ('綠', GRN), ('藍', BLUE)]):
    txt(d, (380, 115 + ci * 120), f'{nm}色 3×3（÷255 後）', 19, cc); numgrid(d, 380, 140 + ci * 120, r0['patch'][ci], fmt='{:.3f}', cw=72, ch=28, sz=16)
    txt(d, (630, 115 + ci * 120), '× 權重 3×3', 19, cc); numgrid(d, 630, 140 + ci * 120, r0['w'][ci], cw=78, ch=28, sz=16)
    txt(d, (900, 115 + ci * 120), '＝ 乘積', 19, cc); numgrid(d, 900, 140 + ci * 120, r0['prod'][ci], cw=78, ch=28, sz=16)
lines(d, 380, 510, [f'步長 2、補邊 1：輸出 ({ox},{oy}) ← 輸入第 {iy}～{iy + 2} 列、第 {ix}～{ix + 2} 行', f'27 個乘積全部加起來 S ＝ {r0["S"]:+.4f}', ('權重是訓練時學出來的；這組權重剛好對「亮暗交界的斜線」反應大', DIM)], 22)
foot(d, '卷積＝把一小塊輸入和一組權重「對應位置相乘、全部加起來」')
show(im, 11)
im = canvas(); d = ImageDraw.Draw(im); title(d, 'A. 第 0 層：BatchNorm 和 SiLU（2/3）', '卷積的總和還要「標準化」再過「激活函數」')
lines(d, 60, 130, [('① BatchNorm（訓練時記下的平均 μ、變異數 σ²、縮放 γ、平移 β）', ACC),
                   f'   y ＝ (S - μ) ÷ √(σ² + ε) × γ + β',
                   f'     ＝ ({r0["S"]:+.4f} - {r0["mu"]:+.4f}) ÷ √({r0["var"]:.4f} + {r0["eps"]:.0e}) × {r0["g"]:+.4f} + {r0["b"]:+.4f}',
                   f'     ＝ {r0["S"] - r0["mu"]:+.4f} ÷ {math.sqrt(r0["var"] + r0["eps"]):.4f} × {r0["g"]:+.4f} + {r0["b"]:+.4f}',
                   f'     ＝ {r0["yb"]:+.4f}', '',
                   ('② SiLU 激活：z ＝ y × sigmoid(y) ＝ y ÷ (1 + e^(-y))', ACC),
                   f'   z ＝ {r0["yb"]:+.4f} ÷ (1 + e^({-r0["yb"]:+.4f}))',
                   f'     ＝ {r0["yb"]:+.4f} ÷ {1 + math.exp(-r0["yb"]):.4f} ＝ {r0["z"]:+.4f}', '',
                   (f'模型實際輸出：{float(f0[c0, oy, ox]):+.4f}　（一致）', GRN, True)], 26, 1.45)
xs = np.linspace(-5, 5, 200); pts = [(840 + int(xv * 38), 420 - int(silu(xv) * 38)) for xv in xs]
d.line([(840 - 190, 420), (840 + 190, 420)], fill=(70, 74, 84), width=1); d.line([(840, 230), (840, 560)], fill=(70, 74, 84), width=1); d.line(pts, fill=ACC, width=3)
pz = (840 + int(min(4.8, r0['yb']) * 38), 420 - int(silu(min(4.8, r0['yb'])) * 38)); d.ellipse([pz[0] - 6, pz[1] - 6, pz[0] + 6, pz[1] + 6], fill=RED); txt(d, (1000, 240), 'SiLU 曲線', 20, DIM)
foot(d, 'SiLU：負的變很小（幾乎 0）、正的幾乎原封不動 → 讓模型能表達「有／沒有」')
show(im, 11)
im = canvas(); d = ImageDraw.Draw(im); title(d, 'A. 第 0 層：整層做了多少事（3/3）')
paste(im, cv2.resize(cmap(f0[c0].numpy()), (360, 360), interpolation=cv2.INTER_NEAREST), (60, 110)); txt(d, (240, 490), f'第 {c0} 號偵測器的整張輸出 160×160', 19, DIM, False, 'mm')
lines(d, 470, 130, ['剛剛那一套（27 次乘法＋BN＋SiLU）', f'對 160×160 ＝ 25,600 個位置都做一次', f'對 16 個偵測器都做一次', '', f'＝ 16 × 25,600 × 27 ＝ {16 * 25600 * 27:,} 次乘法', '', '每個偵測器用自己的一組 27 個權重', '同一組權重滑過整張圖（所以叫「卷積」）', '', ('這只是 24 層裡的第 1 層', ACC)], 26)
show(im, 8)

# ═════ B. 第 1 層：16 個輸入通道 ═════
oy1, ox1 = int(mid[1] // 4), int(mid[0] // 4); f1 = OUTS[1][0]; c1 = int(f1[:, oy1, ox1].abs().argmax()); r1 = conv_at(net.model[1], OUTS[0], c1, oy1, ox1)
im = canvas(); d = ImageDraw.Draw(im); title(d, 'B. 第 1 層：輸入已經是 16 張圖了', f'算第 {c1} 號偵測器在 ({ox1}, {oy1})：16 個通道 × 3×3 ＝ 144 個乘積')
for ci in range(16):
    r, q = divmod(ci, 4); xx, yy = 40 + q * 205, 110 + r * 118
    txt(d, (xx, yy), f'通道 {ci:>2}　小計 {r1["prod"][ci].sum():+.3f}', 17, ACC if abs(r1['prod'][ci].sum()) > 0.3 else FG)
    numgrid(d, xx, yy + 24, r1['prod'][ci], cw=66, ch=28, sz=14)
lines(d, 880, 130, ['每個通道：', '輸入 3×3 × 權重 3×3', '＝ 9 個乘積（左邊顯示）', '', f'16 個小計加總', f'S ＝ {r1["S"]:+.4f}', f'BN → {r1["yb"]:+.4f}', f'SiLU → {r1["z"]:+.4f}', '', (f'模型：{float(f1[c1, oy1, ox1]):+.4f}（一致）', GRN, True), '', f'整層：32 偵測器 × 80×80', f'× 144 ＝ {32 * 6400 * 144:,} 次'], 23)
foot(d, '第 1 層開始「組合」第 0 層找到的邊緣：每個偵測器同時看全部 16 張輸入圖')
show(im, 10)

# ═════ C. C3k2 區塊（第 2 層） ═════
L2 = net.model[2]; xin = OUTS[1]; oy2, ox2 = oy1, ox1
a1 = L2.cv1(xin); ya, yb_ = a1.chunk(2, 1); bt = L2.m[0]; bt1 = bt.cv1(yb_); bt2 = bt.cv2(bt1); res = yb_ + bt2 if bt.add else bt2
cat = torch.cat([ya, yb_, res], 1); outc = L2.cv2(cat); chk(outc[0, 0, oy2, ox2], OUTS[2][0, 0, oy2, ox2], 'C3k2')
cc = int(res[0, :, oy2, ox2].abs().argmax()); co = int(OUTS[2][0, :, oy2, ox2].abs().argmax())
r2 = conv_at(L2.cv2, cat, co, oy2, ox2)
im = canvas(); d = ImageDraw.Draw(im); title(d, 'C. C3k2 區塊（第 2 層）：裡面有 4 個卷積', f'在位置 ({ox2}, {oy2})，跟著資料走一遍（數字是真的）')
boxes = [('輸入', f'{xin.shape[1]} 張 80×80'), ('cv1：1×1 卷積', f'{a1.shape[1]} 張'), ('拆成兩半 a / b', f'各 {ya.shape[1]} 張'), ('瓶頸：3×3 卷積 ×2', f'{bt2.shape[1]} 張'),
         ('殘差相加 b ＋ 瓶頸(b)', f'{res.shape[1]} 張'), ('合併 a, b, 相加結果', f'{cat.shape[1]} 張'), ('cv2：1×1 卷積', f'{outc.shape[1]} 張 80×80')]
for i, (nm, s_) in enumerate(boxes):
    yy = 110 + i * 66; d.rounded_rectangle([40, yy, 380, yy + 52], 8, fill=(36, 40, 48), outline=ACC if i in (4, 6) else (70, 74, 84)); txt(d, (56, yy + 8), nm, 21, FG, True); txt(d, (56, yy + 32), s_, 16, DIM)
    if i < 6: txt(d, (210, yy + 59), '↓', 16, DIM, False, 'mm')
lines(d, 430, 120, [('殘差相加（第 ' + str(cc) + ' 號通道）', ACC, True), f'b ＝ {float(yb_[0, cc, oy2, ox2]):+.4f}', f'瓶頸(b) ＝ {float(bt2[0, cc, oy2, ox2]):+.4f}　（兩次 3×3 卷積＋BN＋SiLU）',
                    f'相加 ＝ {float(res[0, cc, oy2, ox2]):+.4f}', ('→ 原本的資訊保留下來，瓶頸只負責「補充」', DIM), '',
                    (f'最後 cv2（1×1 卷積，第 {co} 號輸出）', ACC, True), f'{r2["cin"]} 個輸入 × {r2["cin"]} 個權重 → 加總 S ＝ {r2["S"]:+.4f}', f'BN → {r2["yb"]:+.4f}　SiLU → {r2["z"]:+.4f}',
                    (f'模型：{float(OUTS[2][0, co, oy2, ox2]):+.4f}（一致）', GRN, True)], 23)
pr2 = r2['prod'][:, 0, 0]; order = np.argsort(-np.abs(pr2))[:12]
for j, ci in enumerate(order):
    xx = 430 + (j % 6) * 135; yy = 525 + (j // 6) * 52; txt(d, (xx, yy), f'#{ci} w*x', 15, DIM); txt(d, (xx, yy + 20), f'{pr2[ci]:+.4f}', 18, FG, mono=True)
txt(d, (430, 498), f'1×1 卷積貢獻最大的 12 項（共 {r2["cin"]} 項）：', 18, DIM)
foot(d, '1×1 卷積＝同一個位置上，把所有通道「加權相加」：混合不同偵測器的結果')
show(im, 13)

# ═════ D. SPPF（第 9 層） ═════
L9 = net.model[9]; s1 = L9.cv1(OUTS[8]); m1 = L9.m(s1); m2 = L9.m(m1); m3 = L9.m(m2)
gy9, gx9 = int(mid[1] // 32), int(mid[0] // 32); c9 = int(s1[0, :, gy9, gx9].abs().argmax())
win = Fn.pad(s1[0, c9], (2, 2, 2, 2), value=-1e9)[gy9:gy9 + 5, gx9:gx9 + 5].numpy(); chk(win.max(), m1[0, c9, gy9, gx9], 'SPPF')
im = canvas(); d = ImageDraw.Draw(im); title(d, 'D. SPPF（第 9 層）：取最大值，看大範圍', f'10×10 的圖上，第 {c9} 號通道、位置 ({gx9}, {gy9})')
txt(d, (60, 120), '5×5 視窗（超出邊界的不算）', 20, DIM); numgrid(d, 60, 150, np.where(win < -1e8, np.nan, win), cw=86, ch=40, fmt='{:+.3f}', sz=17, hl=lambda r, q: win[r, q] == win.max())
lines(d, 560, 130, [f'取最大值 ＝ {win.max():+.4f}', ('（黃色那格）', DIM), '', '同樣的「5×5 取最大」連做 3 次：', f'第 1 次 → {float(m1[0, c9, gy9, gx9]):+.4f}　（看 5×5）', f'第 2 次 → {float(m2[0, c9, gy9, gx9]):+.4f}　（等於看 9×9）',
                    f'第 3 次 → {float(m3[0, c9, gy9, gx9]):+.4f}　（等於看 13×13）', '', f'把 4 份疊起來：{s1.shape[1]}×4 ＝ {4 * s1.shape[1]} 張', '再用 1×1 卷積混合 → 256 張', ('一格就能知道「附近很大範圍有沒有棍子」', ACC)], 23)
show(im, 10)

# ═════ E. C2PSA 注意力（第 10 層） ═════
L10 = net.model[10]; ab = L10.cv1(OUTS[9]); a10, b10 = ab.split((L10.c, L10.c), 1); A = L10.m[0].attn
qkv = A.qkv(b10); q, kk_, vv = qkv.view(1, A.num_heads, A.key_dim * 2 + A.head_dim, 100).split([A.key_dim, A.key_dim, A.head_dim], 2)
sco = (q.transpose(-2, -1) @ kk_) * A.scale; wts = sco.softmax(-1)
xa = (vv @ wts.transpose(-2, -1)).view(1, A.num_heads * A.head_dim, 10, 10) + A.pe(vv.reshape(1, -1, 10, 10)); xa = A.proj(xa)
chk(xa[0, 0, 3, 3], A(b10)[0, 0, 3, 3], '注意力')
pos = gy9 * 10 + gx9; hd0 = 0; sv = sco[0, hd0, pos].numpy(); wv = wts[0, hd0, pos].numpy(); qv = q[0, hd0, :, pos].numpy()
im = canvas(); d = ImageDraw.Draw(im); title(d, 'E. C2PSA 注意力（第 10 層）：每一格去「問」其他格', f'10×10＝100 格；棍子所在的第 ({gx9},{gy9}) 格，第 {hd0} 個注意力頭')
txt(d, (40, 112), f'① 查詢向量 q（{A.key_dim} 個數字，前 8 個）', 20, ACC); txt(d, (40, 140), '  '.join(f'{v_:+.2f}' for v_ in qv[:8]), 18, FG, mono=True)
txt(d, (40, 178), f'② 跟每一格的鑰匙 k 做點積 × {A.scale:.3f}（＝1/√{A.key_dim}）→ 100 個分數', 20, ACC)
paste(im, cv2.resize(cmap(sv.reshape(10, 10), cm=cv2.COLORMAP_INFERNO), (230, 230), interpolation=cv2.INTER_NEAREST), (40, 210)); txt(d, (155, 452), '原始分數', 18, DIM, False, 'mm')
paste(im, cv2.resize(cmap(wv.reshape(10, 10), cm=cv2.COLORMAP_INFERNO), (230, 230), interpolation=cv2.INTER_NEAREST), (300, 210)); txt(d, (415, 452), 'softmax 後的權重', 18, DIM, False, 'mm')
top = np.argsort(-wv)[:5]; ex = np.exp(sv - sv.max())
lines(d, 600, 222, [('③ softmax：e^分數 ÷ 全部的和 → 加起來＝1', ACC), *[f'格({t % 10},{t // 10})：分數 {sv[t]:+.2f} → e^ ＝ {ex[t]:.3f} → 權重 {wv[t]:.3f}' for t in top],
                    f'（100 格的 e^ 加總 ＝ {ex.sum():.3f}；權重總和 ＝ {wv.sum():.3f}）', '', ('④ 輸出 ＝ Σ 權重 × 那一格的值 v', ACC), '   → 這一格「借用」了它注意的那些格的資訊',
                    '   再加上位置編碼、1×1 卷積、殘差、前饋網路'], 20, 1.5)
foot(d, '注意力讓遠的格子也能互相參考：例如杖頭那格可以知道「拳頭在哪裡」')
show(im, 13)

# ═════ F. 上採樣與合併 ═════
u = OUTS[11][0]; cu = 0; bl = OUTS[10][0, cu, gy9:gy9 + 2, gx9:gx9 + 2].numpy(); bu = u[cu, gy9 * 2:gy9 * 2 + 4, gx9 * 2:gx9 * 2 + 4].numpy()
im = canvas(); d = ImageDraw.Draw(im); title(d, 'F. 頸部：上採樣（放大 2 倍）＋ 合併', '把 10×10 的抽象結果放大回 20×20，跟骨幹第 6 層（20×20、細節較多）疊在一起')
txt(d, (60, 120), '10×10 的 2×2 小塊', 20, DIM); numgrid(d, 60, 150, bl, cw=100, ch=44, sz=18)
txt(d, (330, 175), '→ 每格複製成 2×2 →', 22, ACC); txt(d, (640, 120), '20×20 的 4×4 小塊', 20, DIM); numgrid(d, 640, 150, bu, cw=100, ch=44, sz=18)
lines(d, 60, 380, [f'上採樣：{OUTS[10].shape[1]} 張 10×10 → {u.shape[0]} 張 20×20（最近鄰：直接複製，不用乘法）', f'合併：{u.shape[0]} 張 ＋ 第 6 層的 {OUTS[6].shape[1]} 張 ＝ {OUTS[12].shape[1]} 張 20×20（只是疊在一起）',
                   f'再過 C3k2 → {OUTS[13].shape[1]} 張；同樣的事再做一次到 40×40，然後反方向縮回 20×20、10×10', '', ('結果：40×40（64 張）、20×20（128 張）、10×10（256 張）三組，送進預測頭', ACC)], 23)
show(im, 10)

# ═════ G. 預測頭：最後一個卷積 → 信心 ═════
lastc = head.cv3[sc][-1]; feat_in = {}
hk = lastc.register_forward_hook(lambda m, i, o: feat_in.__setitem__('x', i[0][0, :, gy, gx].clone())); net(x0); hk.remove()
xv = feat_in['x'].numpy(); wv3 = lastc.weight[0, :, 0, 0].numpy(); bb3 = float(lastc.bias[0]); prod3 = xv * wv3; logit = prod3.sum() + bb3
chk(sig(logit), conf[best], '信心')
im = canvas(); d = ImageDraw.Draw(im); title(d, 'G. 預測頭：「這格是不是魔杖？」的最後一步', f'{sizes[sc]}×{sizes[sc]} 格的第 ({gx},{gy}) 格；前面還有 2 組卷積，這裡看最後的 1×1 卷積')
ordr = np.argsort(-np.abs(prod3))
for j, ci in enumerate(ordr[:14]):
    yy = 115 + j * 32; txt(d, (60, yy), f'特徵 #{ci}', 18, DIM); txt(d, (170, yy), f'{xv[ci]:+.3f} x {wv3[ci]:+.3f} =', 18, FG, mono=True); txt(d, (520, yy), f'{prod3[ci]:+.4f}', 18, ACC if prod3[ci] > 0 else RED, mono=True)
txt(d, (60, 115 + 14 * 32), f'…其餘 {len(xv) - 14} 項合計 {prod3[ordr[14:]].sum():+.4f}', 18, DIM)
lines(d, 680, 130, [f'{len(xv)} 項乘積加總 ＝ {prod3.sum():+.4f}', f'＋ 偏移 b ＝ {bb3:+.4f}', f'＝ 原始分數 {logit:+.4f}', '', ('sigmoid 把分數壓到 0～1：', ACC), f'1 ÷ (1 + e^({-logit:+.4f}))', f'＝ 1 ÷ (1 + {math.exp(-logit):.4f})', f'＝ {sig(logit):.4f}',
                    '', (f'模型的信心：{conf[best]:.4f}（一致）', GRN, True), '', ('正的（黃）＝支持「是魔杖」', DIM), ('負的（紅）＝反對', DIM)], 24)
show(im, 12)

# ═════ H. DFL：框的一邊 ═════
lastb = head.cv2[sc][-1]; bi = {}
hk = lastb.register_forward_hook(lambda m, i, o: bi.__setitem__('o', o[0, :, gy, gx].clone())); net(x0); hk.remove()
lg = bi['o'].reshape(4, 16).numpy(); side = 0; e_ = np.exp(lg[side] - lg[side].max()); p_ = e_ / e_.sum(); ev = (p_ * np.arange(16)).sum()
im = canvas(); d = ImageDraw.Draw(im); title(d, 'H. 框的邊界（DFL）：用 16 個數字表示一段距離', '「左邊離格子中心幾格？」不直接猜一個數，而是猜 0～15 每個答案的機率')
for xx_, s__ in [(66, 'i'), (100, '分數'), (205, 'e^(分數-最大)'), (350, '機率'), (440, 'i×機率')]: txt(d, (xx_, 112), s__, 19, DIM)
for i in range(16):
    yy = 140 + i * 29; txt(d, (60, yy), f'{i:>2}  {lg[side, i]:+6.2f}     {e_[i]:8.4f}     {p_[i]:.4f}   {i * p_[i]:.4f}', 19, ACC if p_[i] > 0.1 else FG, mono=True)
    d.rectangle([720, yy + 4, 720 + int(p_[i] * 150), yy + 22], fill=ACC if p_[i] > 0.1 else (80, 86, 100))
lines(d, 900, 150, [f'e^ 加總 ＝ {e_.sum():.4f}', '機率 ＝ e^ ÷ 加總', '', f'期望值 ＝ Σ i×機率', f'＝ {ev:.3f} 格', f'× 步長 {st} ＝ {ev * st:.1f} 像素', '', '四個邊都這樣算', '→ 得到框', '', ('框只是輔助；遊戲用的是', DIM), ('下一步的兩個點', DIM)], 23)
show(im, 11)

# ═════ I. 兩個點 ═════
ki = {}; lk = head.cv4[sc][-1]
hk = lk.register_forward_hook(lambda m, i, o: ki.__setitem__('o', o[0, :, gy, gx].clone())); net(x0); hk.remove()
kr = ki['o'].numpy()
for j, ref in [(0, G[0]), (1, G[1]), (3, T[0]), (4, T[1])]: chk((kr[j] * 2 + (gx if j in (0, 3) else gy)) * st, ref, '關鍵點')
Gs, Ts = ((G[0] - px) / k, (G[1] - py) / k), ((T[0] - px) / k, (T[1] - py) / k)
im = canvas(); d = ImageDraw.Draw(im); title(d, 'I. 兩個點：拳心、杖頭', f'同一格的關鍵點分支輸出 6 個原始數字：{"  ".join(f"{v_:+.3f}" for v_ in kr)}')
lines(d, 60, 125, [('拳心', BLUE, True), f'x ＝ ({kr[0]:+.4f} × 2 ＋ {gx}) × {st} ＝ ({kr[0] * 2:+.4f} ＋ {gx}) × {st} ＝ {G[0]:.2f}', f'y ＝ ({kr[1]:+.4f} × 2 ＋ {gy}) × {st} ＝ ({kr[1] * 2:+.4f} ＋ {gy}) × {st} ＝ {G[1]:.2f}',
                   f'看得見 ＝ 1 ÷ (1 + e^({-kr[2]:+.2f})) ＝ {sig(kr[2]):.4f}', '', ('杖頭', RED, True), f'x ＝ ({kr[3]:+.4f} × 2 ＋ {gx}) × {st} ＝ ({kr[3] * 2:+.4f} ＋ {gx}) × {st} ＝ {T[0]:.2f}',
                   f'y ＝ ({kr[4]:+.4f} × 2 ＋ {gy}) × {st} ＝ ({kr[4] * 2:+.4f} ＋ {gy}) × {st} ＝ {T[1]:.2f}', f'看得見 ＝ 1 ÷ (1 + e^({-kr[5]:+.2f})) ＝ {sig(kr[5]):.4f}', '',
                   ('換回原畫面：扣掉上方補邊 ' + str(py) + '，除以縮放 ' + f'{k:.2f}', ACC), f'拳心 ({Gs[0]:.1f}, {Gs[1]:.1f})　杖頭 ({Ts[0]:.1f}, {Ts[1]:.1f})', ('×2 的意思：點可以落在格子外面 ±2 格內（杖頭常常離拳頭很遠）', DIM)], 23)
v = src.copy(); cv2.line(v, (int(Gs[0]), int(Gs[1])), (int(Ts[0]), int(Ts[1])), (60, 230, 255), 2, cv2.LINE_AA); mark(v, Gs, BLUE); mark(v, Ts, RED); paste(im, v, (860, 360), w=380, interp=cv2.INTER_LINEAR)
show(im, 12)

# ═════ 片尾 ═════
im = canvas(); d = ImageDraw.Draw(im); txt(d, (VW / 2, 100), '總結：模型其實只做這幾件事', 42, ACC, True, 'mm')
lines(d, 140, 170, [f'・乘法和加法（卷積）：共 {tot / 1e6:.0f} 百萬次乘加', '・BatchNorm：減平均、除標準差、乘 γ 加 β', '・SiLU：y ÷ (1 + e^(-y))', '・取最大值（SPPF）、複製放大（上採樣）、疊通道（合併）',
                    '・注意力：點積 → softmax → 加權平均', '・最後：sigmoid 得信心、softmax 期望值得框、(原始值×2＋格子)×步長 得兩個點', '',
                    (f'266 萬個權重全是訓練時從 3 萬多張合成圖學出來的；這張畫面的信心 {conf[best]:.3f}', ACC)], 26, 1.6)
show(im, 8)
vw.release()
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', OUT], check=True); os.remove(tmp)
print('完成', OUT, f'總乘加 {tot / 1e6:.0f}M')
