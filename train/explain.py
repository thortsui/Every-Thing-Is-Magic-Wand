# 做一支說明影片：拿一張畫面，用真的模型一步一步算，把每一層的真實中間結果畫出來
# 用法：python train/explain.py [圖片] [權重] [輸出.mp4]
import sys, os, math, subprocess, numpy as np, cv2, torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

H0 = os.path.dirname(os.path.abspath(__file__))
IMG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H0, 'data2/images/val/g601260.jpg')
WTS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(H0, 'runs/wand/weights/best.pt')
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(H0, 'out/explain.mp4')
os.makedirs(os.path.dirname(OUT), exist_ok=True)
VW, VH, FPS = 1280, 720, 30
FONT = 'C:/Windows/Fonts/msjh.ttc'; FONTB = 'C:/Windows/Fonts/msjhbd.ttc'
_fc = {}
def F(sz, b=False):
    k = (sz, b)
    if k not in _fc: _fc[k] = ImageFont.truetype(FONTB if b else FONT, sz)
    return _fc[k]
BG, FG, DIM, ACC, BLUE, RED = (21, 23, 28), (235, 238, 242), (150, 156, 168), (255, 200, 70), (90, 160, 255), (255, 80, 80)

# ───── 1. 真的跑模型，攔下每一層的輸出 ─────
yolo = YOLO(WTS); net = yolo.model.float().eval(); head = net.model[-1]
src = cv2.imread(IMG); sh, sw = src.shape[:2]
k = 320 / max(sw, sh); nw, nh = round(sw * k), round(sh * k); px, py = (320 - nw) // 2, (320 - nh) // 2
lb = np.full((320, 320, 3), 114, np.uint8); lb[py:py + nh, px:px + nw] = cv2.resize(src, (nw, nh))
rgb = lb[:, :, ::-1].copy(); x = torch.from_numpy(rgb).permute(2, 0, 1).float()[None] / 255
NP = sum(p.numel() for p in net.parameters())
try:   # 計算量要在掛鉤之前算（它會用別的大小再跑一次模型）
    from ultralytics.utils.torch_utils import get_flops; GF = get_flops(net, 320)
except Exception: GF = 0
feats, hd = {}, {}
for i, m in enumerate(net.model[:-1]): m.register_forward_hook(lambda mod, inp, out, i=i: feats.__setitem__(i, out.detach()[0]))
for nm in ('cv2', 'cv3', 'cv4'):
    for s in range(3): getattr(head, nm)[s].register_forward_hook(lambda mod, inp, out, nm=nm, s=s: hd.__setitem__((nm, s), out.detach()[0]))
with torch.no_grad(): y = net(x)[0][0]          # [11, 2100]：框 4、信心 1、拳心 xyv、杖頭 xyv
conf = y[4].numpy(); best = int(conf.argmax())
sizes = [40, 20, 10]; strides = [8, 16, 32]; offs = [0, 1600, 2000]
sc = 0 if best < 1600 else 1 if best < 2000 else 2; cell = best - offs[sc]; gy, gx = divmod(cell, sizes[sc]); st = strides[sc]
kr = hd[('cv4', sc)][:, gy, gx].numpy()           # 拳心 x,y,v、杖頭 x,y,v 的原始值
bx = hd[('cv2', sc)][:, gy, gx].reshape(4, 16)     # 框的四邊，各 16 格機率分布（DFL）
cr = float(hd[('cv3', sc)][0, gy, gx])
dec = lambda r, g: (r * 2 + g) * st                # 關鍵點解碼：(原始值×2＋格子座標)×步長
G = (dec(kr[0], gx), dec(kr[1], gy)); T = (dec(kr[3], gx), dec(kr[4], gy))
sig = lambda v: 1 / (1 + math.exp(-v))
assert abs(G[0] - float(y[5, best])) < 0.5 and abs(T[1] - float(y[9, best])) < 0.5, '解碼和模型輸出不一致'
Gs, Ts = ((G[0] - px) / k, (G[1] - py) / k), ((T[0] - px) / k, (T[1] - py) / k)

# ───── 2. 畫圖工具 ─────
def canvas(): return Image.new('RGB', (VW, VH), BG)
def txt(d, xy, s, sz=24, c=FG, b=False, anchor='la'): d.text(xy, s, font=F(sz, b), fill=c, anchor=anchor)
def lines(d, x0, y0, ls, sz=24, gap=1.5, c=FG):
    for s in ls:
        if isinstance(s, tuple): txt(d, (x0, y0), s[0], sz, s[1], s[2] if len(s) > 2 else False)
        else: txt(d, (x0, y0), s, sz, c)
        y0 += int(sz * gap)
    return y0
def paste(im, bgr, xy, w=None, h=None, interp=cv2.INTER_NEAREST):
    if w or h: bgr = cv2.resize(bgr, (w or int(bgr.shape[1] * h / bgr.shape[0]), h or int(bgr.shape[0] * w / bgr.shape[1])), interpolation=interp)
    im.paste(Image.fromarray(np.ascontiguousarray(bgr[:, :, ::-1])), xy); return bgr.shape[1], bgr.shape[0]
STEPS = ['鏡頭畫面', '補成正方形', '轉成數字', '骨幹', '頸部', '預測頭', '挑最高分', '解碼兩點', '換回座標', '遊戲處理']
def bar(d, cur):
    w = VW / len(STEPS)
    for i, s in enumerate(STEPS):
        x0 = int(i * w); on = i == cur; d.rectangle([x0 + 3, VH - 44, int(x0 + w) - 3, VH - 8], fill=(60, 50, 20) if on else (34, 37, 44), outline=ACC if on else None)
        txt(d, (x0 + w / 2, VH - 26), f'{i + 1}.{s}', 18, ACC if on else DIM, on, 'mm')
def title(d, s, sub=None):
    txt(d, (40, 26), s, 38, ACC, True)
    if sub: txt(d, (40, 80), sub, 22, DIM)
def cmap(a, lo=None, hi=None, cm=cv2.COLORMAP_VIRIDIS):
    a = a.astype(np.float32); lo = a.min() if lo is None else lo; hi = a.max() if hi is None else hi
    return cv2.applyColorMap(np.uint8(np.clip((a - lo) / (hi - lo + 1e-6), 0, 1) * 255), cm)
def fgrid(fm, n=16, cols=4, tile=118):
    v = fm.flatten(1).std(1); idx = v.argsort(descending=True)[:n].tolist()
    g = np.full((((n + cols - 1) // cols) * (tile + 4), cols * (tile + 4), 3), 40, np.uint8)
    for j, c in enumerate(idx):
        t = cv2.resize(cmap(fm[c].numpy()), (tile, tile), interpolation=cv2.INTER_NEAREST); r, q = divmod(j, cols)
        g[r * (tile + 4):r * (tile + 4) + tile, q * (tile + 4):q * (tile + 4) + tile] = t
    return g
def dot(bgr, p, col, r=5):
    cv2.circle(bgr, (int(p[0]), int(p[1])), r + 2, (255, 255, 255), -1, cv2.LINE_AA); cv2.circle(bgr, (int(p[0]), int(p[1])), r, col[::-1], -1, cv2.LINE_AA); return bgr

# ───── 3. 寫影片（每個畫面停幾秒，畫面之間淡入淡出） ─────
tmp = OUT.replace('.mp4', '_raw.avi'); vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'MJPG'), FPS, (VW, VH)); last = None
def show(im, sec):
    global last
    a = np.array(im)[:, :, ::-1]
    if last is not None:
        for t in range(1, 9): vw.write(cv2.addWeighted(last, 1 - t / 9, a, t / 9, 0))
    for _ in range(int(sec * FPS)): vw.write(a)
    last = a

# 片頭
im = canvas(); d = ImageDraw.Draw(im)
txt(d, (VW / 2, 200), 'AI 棍子模型怎麼算？', 60, ACC, True, 'mm'); txt(d, (VW / 2, 275), '拿一張畫面，用真的模型一步一步算給你看', 30, FG, False, 'mm')
lines(d, 330, 360, [f'模型：YOLO11n-pose（自己用 3D 手合成資料訓練）', f'參數：{NP:,} 個數字（約 {NP / 1e6:.1f} 百萬）',
                    f'計算量：每張約 {GF:.2f} G 次乘加（320×320 輸入）' if GF else '輸入 320×320', '輸出：拳心、杖頭 兩個點＋信心分數'], 26)
show(im, 4.5)

# 1. 鏡頭畫面
im = canvas(); d = ImageDraw.Draw(im); title(d, '第 1 步：鏡頭畫面', '遊戲先把鏡頭畫面縮成 320×240 的小圖（越小算越快）'); bar(d, 0)
paste(im, src, (60, 130), w=640, interp=cv2.INTER_LINEAR)
lines(d, 740, 150, [f'這張：{sw}×{sh} 像素', '共 76,800 個像素，每個像素有', '紅、綠、藍 3 個數字（0～255）', '', ('畫面裡有：', ACC), '・握著深色細棍的手', '・一段手臂（也是長條）', '・好幾條背景直線（干擾）', '', '模型要找出「拿在手上的那根」'], 26)
show(im, 5.5)

# 2. 補成正方形
for stage in range(2):
    im = canvas(); d = ImageDraw.Draw(im); title(d, '第 2 步：補成正方形', '模型只吃 320×320 的正方形，上下各補一條灰色（數值 114）'); bar(d, 1)
    v = lb.copy() if stage else np.full((320, 320, 3), 21, np.uint8)
    if not stage: v[py:py + nh, px:px + nw] = cv2.resize(src, (nw, nh))
    paste(im, v, (60, 120), w=540)
    if stage:
        d.rectangle([60, 120, 600, 120 + int(py * 540 / 320)], outline=ACC, width=3); d.rectangle([60, 120 + int((py + nh) * 540 / 320), 600, 660], outline=ACC, width=3)
    lines(d, 660, 150, ['原本 320×240（長方形）', f'上面補 {py} 列、下面補 {320 - py - nh} 列灰色' if stage else '', '→ 變成 320×320' if stage else '', '',
                        '為什麼不直接拉成正方形？', '拉長會讓棍子變形、角度變掉；', '補邊（letterbox）形狀不變。', '', ('之後要記得：', ACC), f'座標要扣掉上方補的 {py} 像素'], 26)
    show(im, 3 if not stage else 5)

# 3. 轉成數字
im = canvas(); d = ImageDraw.Draw(im); title(d, '第 3 步：圖片變成一堆數字', '每個像素的紅綠藍各除以 255，變成 0～1 之間的小數'); bar(d, 2)
cy, cx = int(G[1]) - 4, int(G[0]) - 4; patch = lb[cy:cy + 8, cx:cx + 8]
paste(im, patch, (60, 130), w=320)
for r in range(8):
    for c in range(8): v = patch[r, c, ::-1]; txt(d, (60 + c * 40 + 20, 130 + r * 40 + 20), f'{v[0]}', 12, (255, 255, 255) if v.mean() < 140 else (0, 0, 0), False, 'mm')
txt(d, (60, 465), '↑ 拳心附近 8×8 放大', 20, DIM); txt(d, (60, 492), '（格子裡的數字＝紅色值）', 18, DIM)
for i, (nm, col) in enumerate([('紅', 2), ('綠', 1), ('藍', 0)]):
    paste(im, cv2.cvtColor(lb[:, :, col], cv2.COLOR_GRAY2BGR), (420 + i * 200, 140), w=180); txt(d, (420 + i * 200 + 90, 335), f'{nm}色通道', 20, FG, False, 'mm')
lines(d, 420, 380, ['拆成紅、綠、藍 3 張灰階圖', '張量形狀：[1, 3, 320, 320]', f'＝ 3×320×320 ＝ 307,200 個數字', ('這 30 萬個數字就是模型的輸入', ACC)], 26)
show(im, 6)

# 4. 骨幹：每一層
DESC = {0: ('卷積 3×3、步長 2', '找最基本的東西：亮暗邊緣、顏色變化'), 1: ('卷積 3×3、步長 2', '邊緣組合成線條、角'), 2: ('C3k2 區塊', '把附近的線條連起來看'),
        3: ('卷積、步長 2', '再縮小一半，看更大的範圍'), 4: ('C3k2 區塊', '開始像「細長條」「手指」的形狀'), 5: ('卷積、步長 2', '縮成 20×20'),
        6: ('C3k2 區塊', '組合成手、棍子、手臂這種大東西'), 7: ('卷積、步長 2', '縮成 10×10，一格看 32×32 像素'), 8: ('C3k2 區塊', '最抽象：整個畫面的大結構'),
        9: ('SPPF 空間金字塔', '同時看小、中、大範圍，抓整體'), 10: ('C2PSA 注意力', '讓每一格去「看」其他格，找出彼此的關係')}
for i in range(11):
    fm = feats[i]; C, h, w = fm.shape
    im = canvas(); d = ImageDraw.Draw(im); title(d, f'第 4 步：骨幹（Backbone）第 {i} 層／共 11 層', f'{DESC[i][0]}　→　{C} 張 {h}×{w} 的特徵圖（只顯示變化最大的 16 張）'); bar(d, 3)
    paste(im, fgrid(fm), (60, 120))
    lines(d, 590, 140, [('這一層在做什麼：', ACC), DESC[i][1], '', f'輸出形狀：{C} × {h} × {w}', f'＝ {C * h * w:,} 個數字', '',
                        '每張小圖＝一個「偵測器」的反應', '亮（黃）＝這裡很像它要找的東西', '暗（紫）＝不像', '',
                        ('越往後：圖越小、張數越多、越抽象', DIM)], 24)
    paste(im, lb, (1040, 470), w=180, interp=cv2.INTER_AREA); txt(d, (1130, 660), '輸入', 18, DIM, False, 'mm')
    show(im, 2.6 if i not in (0, 6, 10) else 3.6)

# 5. 頸部：三種尺度
im = canvas(); d = ImageDraw.Draw(im); title(d, '第 5 步：頸部（Neck）', '把「細節多的大圖」和「看得懂的小圖」合在一起，做出三種大小的結果'); bar(d, 4)
for j, (li, nm) in enumerate([(16, '小格 40×40（每格 8 像素）'), (19, '中格 20×20（每格 16 像素）'), (22, '大格 10×10（每格 32 像素）')]):
    fm = feats[li]; paste(im, fgrid(fm, 4, 2, 120), (60 + j * 400, 130)); txt(d, (60 + j * 400 + 124, 400), nm, 22, ACC, False, 'mm'); txt(d, (60 + j * 400 + 124, 430), f'{fm.shape[0]} 張 {fm.shape[1]}×{fm.shape[2]}', 20, DIM, False, 'mm')
lines(d, 60, 480, ['做法：小圖放大（上採樣）→ 跟前面同大小的圖疊在一起 → 再算一次；然後反方向再走一遍', '細棍子要靠「小格」看清楚，大的手臂、遠近要靠「大格」判斷', ('三種格子加起來：40×40 ＋ 20×20 ＋ 10×10 ＝ 2,100 個候選位置', ACC)], 24)
show(im, 7)

# 6. 預測頭：每個位置的信心
im = canvas(); d = ImageDraw.Draw(im); title(d, '第 6 步：預測頭（Head）', '2,100 個位置，每一個都回答：「這裡是不是魔杖的中心？」（0～1 的信心）'); bar(d, 5)
for j in range(3):
    cm = 1 / (1 + np.exp(-hd[('cv3', j)][0].numpy())); hm = cv2.resize(cmap(cm, 0, 1, cv2.COLORMAP_INFERNO), (320, 320), interpolation=cv2.INTER_NEAREST)
    ov = cv2.addWeighted(lb, 0.45, hm, 0.75, 0); paste(im, ov, (60 + j * 400, 130), w=360)
    txt(d, (60 + j * 400 + 180, 510), f'{sizes[j]}×{sizes[j]} 格：最高 {cm.max():.2f}', 22, ACC, False, 'mm')
lines(d, 60, 545, ['每一格還同時算出：框的四個邊（每邊 16 格機率分布）、拳心 x,y,看得見程度、杖頭 x,y,看得見程度',
                    f'每格 64＋1＋6 ＝ 71 個數字，2,100 格共 {2100 * 71:,} 個數字　（亮＝信心高；背景直線、手臂都是暗的）'], 22)
show(im, 7)

# 7. 挑最高分
order = np.argsort(-conf)[:6]
im = canvas(); d = ImageDraw.Draw(im); title(d, '第 7 步：挑分數最高的那一格', '遊戲每張畫面只要一根魔杖，所以直接拿信心最高的；低於 0.4 就當作沒拿東西'); bar(d, 6)
y0 = 150
for r, j in enumerate(order):
    s_ = 0 if j < 1600 else 1 if j < 2000 else 2; c_ = j - offs[s_]; yy, xx = divmod(c_, sizes[s_])
    txt(d, (60, y0), f'第 {r + 1} 名：{sizes[s_]}×{sizes[s_]} 格的 ({xx}, {yy})　信心 {conf[j]:.3f}', 24, ACC if r == 0 else FG, r == 0)
    d.rectangle([700, y0 + 4, 700 + int(conf[j] * 400), y0 + 26], fill=ACC if r == 0 else (90, 96, 110)); y0 += 44
v = lb.copy(); cv2.rectangle(v, (gx * st, gy * st), ((gx + 1) * st, (gy + 1) * st), (70, 200, 255), 2); paste(im, v, (700, 430), w=240)
lines(d, 60, 440, [f'冠軍：{sizes[sc]}×{sizes[sc]} 格第 ({gx}, {gy}) 格，信心 {conf[best]:.3f}', f'（原始分數 {cr:.2f} → 經過 sigmoid 壓到 0～1 ＝ {sig(cr):.3f}）',
                    f'沒拿東西時最高分通常 < 0.4；門檻 0.4 是遊戲裡的設定', ('接下來只用這一格的 71 個數字', ACC)], 22)
show(im, 7)

# 8. 解碼兩點
im = canvas(); d = ImageDraw.Draw(im); title(d, '第 8 步：把這一格的數字解碼成兩個點', f'關鍵點公式：位置 ＝（原始值 × 2 ＋ 格子座標）× 步長 {st}'); bar(d, 7)
lines(d, 60, 135, [('拳心（藍點）', BLUE, True), f'x ＝（{kr[0]:+.3f} × 2 ＋ {gx}）× {st} ＝ {G[0]:.1f}', f'y ＝（{kr[1]:+.3f} × 2 ＋ {gy}）× {st} ＝ {G[1]:.1f}', f'看得見程度 ＝ sigmoid({kr[2]:.2f}) ＝ {sig(kr[2]):.2f}', '',
                   ('杖頭（紅點）', RED, True), f'x ＝（{kr[3]:+.3f} × 2 ＋ {gx}）× {st} ＝ {T[0]:.1f}', f'y ＝（{kr[4]:+.3f} × 2 ＋ {gy}）× {st} ＝ {T[1]:.1f}', f'看得見程度 ＝ sigmoid({kr[5]:.2f}) ＝ {sig(kr[5]):.2f}'], 24)
# 框：每邊 16 格機率（DFL），期望值 × 步長 ＝ 距離
pr = torch.softmax(bx, 1).numpy(); ds = (pr * np.arange(16)).sum(1) * st
for j, nm in enumerate(['左', '上', '右', '下']):
    x0_, y0_ = 60 + j * 150, 520
    for b in range(16): hgt = int(pr[j, b] * 90); d.rectangle([x0_ + b * 8, y0_ + 90 - hgt, x0_ + b * 8 + 6, y0_ + 90], fill=ACC)
    txt(d, (x0_ + 64, y0_ + 108), f'{nm}邊 {ds[j]:.0f} 像素', 18, FG, False, 'mm')
txt(d, (60, 490), '框（DFL）：每邊 16 格機率 → 取期望值 × 步長 ＝ 離中心多遠', 20, DIM)
v = lb.copy(); cxp, cyp = (gx + 0.5) * st, (gy + 0.5) * st
cv2.rectangle(v, (int(cxp - ds[0]), int(cyp - ds[1])), (int(cxp + ds[2]), int(cyp + ds[3])), (80, 220, 80), 2)
cv2.line(v, (int(G[0]), int(G[1])), (int(T[0]), int(T[1])), (60, 230, 255), 2, cv2.LINE_AA); dot(v, G, BLUE); dot(v, T, RED); paste(im, v, (720, 130), w=500)
show(im, 9)

# 9. 換回畫面座標
im = canvas(); d = ImageDraw.Draw(im); title(d, '第 9 步：換回原本畫面的座標', f'扣掉上方補的 {py} 像素，再除以縮放比例 {k:.2f}'); bar(d, 8)
v = src.copy(); cv2.line(v, (int(Gs[0]), int(Gs[1])), (int(Ts[0]), int(Ts[1])), (60, 230, 255), 2, cv2.LINE_AA); dot(v, Gs, BLUE); dot(v, Ts, RED); paste(im, v, (60, 130), w=640, interp=cv2.INTER_LINEAR)
lines(d, 740, 150, [('拳心', BLUE, True), f'({G[0]:.1f}, {G[1]:.1f}) → ({Gs[0]:.1f}, {Gs[1]:.1f})', ('杖頭', RED, True), f'({T[0]:.1f}, {T[1]:.1f}) → ({Ts[0]:.1f}, {Ts[1]:.1f})', '',
                    '再換成 0～1 的比例：', f'杖頭 ＝ ({Ts[0] / sw:.3f}, {Ts[1] / sh:.3f})', '', '鏡頭是自拍鏡像的話，', '畫到螢幕上時左右翻過來'], 26)
show(im, 7)

# 10. 遊戲處理（光點）
for stage in range(2):
    im = canvas(); d = ImageDraw.Draw(im); title(d, '第 10 步：遊戲拿到杖頭之後', '模型每張畫面給一個點；遊戲再讓它穩定、好看'); bar(d, 9)
    v = src.copy()
    if stage:
        glow = np.zeros_like(v, np.float32)
        for r_, a_ in [(26, 0.25), (14, 0.5), (6, 1.0)]: cv2.circle(glow, (int(Ts[0]), int(Ts[1])), r_, (80 * a_, 210 * a_, 255 * a_), -1, cv2.LINE_AA)
        v = np.clip(v.astype(np.float32) * 0.55 + cv2.GaussianBlur(glow, (0, 0), 6) * 255 / 255 * 1.6, 0, 255).astype(np.uint8)
    paste(im, v, (60, 130), w=640, interp=cv2.INTER_LINEAR)
    lines(d, 740, 150, ['① 連續 0.5 秒都找到才出光點', '　（避免一閃而過的誤認）', '② 一下跳太遠的點先不理', '③ OneEuro 濾波：慢動作時很穩、', '　快揮時跟得上', '④ 畫出金色光點、留下光痕', '⑤ 光痕的形狀拿去比對咒語', '',
                        (f'瀏覽器裡：WebGPU 或 WASM 執行', DIM), (f'這台電腦 WASM 約 60 ms／張', DIM)], 25)
    show(im, 3 if not stage else 5)

# 片尾總結
im = canvas(); d = ImageDraw.Draw(im); txt(d, (VW / 2, 110), '整個流程一次看完', 44, ACC, True, 'mm')
lines(d, 170, 190, ['320×240 畫面 → 補成 320×320 → 307,200 個數字', '→ 骨幹 11 層：越算越小、越抽象（邊緣 → 線條 → 手、棍子）', '→ 頸部：合成 40×40、20×20、10×10 三種格子', '→ 預測頭：2,100 格各給 71 個數字',
                    f'→ 挑信心最高的一格（這張 {conf[best]:.2f}）→ 公式解碼出拳心、杖頭', '→ 扣掉補邊、換回畫面座標 → 遊戲平滑後畫出光點', '',
                    ('它不是「找直線」：是從 3 萬多張合成圖學會「手裡拿著的細長東西」長什麼樣子', ACC)], 28, 1.6)
show(im, 7)
vw.release()
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', OUT], check=True); os.remove(tmp)
print('完成', OUT, f'信心 {conf[best]:.3f} 格 {sizes[sc]}x{sizes[sc]}({gx},{gy}) 拳心 {Gs} 杖頭 {Ts}')
