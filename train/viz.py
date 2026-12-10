# 把標註畫在圖上檢查：python train/viz.py <輸出圖> [張數] [資料夾] [起始偏移]
import cv2, glob, os, sys, numpy as np
D = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(__file__), 'data'); fs = sorted(glob.glob(D + '/images/train/*.jpg'))[int(sys.argv[4]) if len(sys.argv) > 4 else 0:][:int(sys.argv[2]) if len(sys.argv) > 2 else 24]
tiles = []
for f in fs:
    im = cv2.imread(f); h, w = im.shape[:2]; lb = f.replace('images', 'labels').replace('.jpg', '.txt')
    for ln in open(lb).read().split('\n'):
        v = ln.split()
        if len(v) < 11: continue
        c, x, y, bw, bh, fx, fy, fv, tx, ty, tv = map(float, v)
        cv2.rectangle(im, (int((x - bw / 2) * w), int((y - bh / 2) * h)), (int((x + bw / 2) * w), int((y + bh / 2) * h)), (0, 255, 0), 1)
        if fv: cv2.circle(im, (int(fx * w), int(fy * h)), 4, (255, 0, 0), -1)
        if tv: cv2.circle(im, (int(tx * w), int(ty * h)), 4, (0, 0, 255), -1)
        if fv and tv: cv2.line(im, (int(fx * w), int(fy * h)), (int(tx * w), int(ty * h)), (0, 255, 255), 1)
    tiles.append(im)
NC = int(os.environ.get("VIZCOLS", 6))
while len(tiles) % NC: tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + NC]) for i in range(0, len(tiles), NC)]
cv2.imwrite(sys.argv[1], np.vstack(rows))
