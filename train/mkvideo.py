# 把驗證圖片做成假攝影機影片（y4m，每張停 20 幀），並輸出每張的正確答案 → 給 e2e.js 測遊戲的 AI 模式
import cv2, glob, os, json, numpy as np
import sys; H = os.path.dirname(os.path.abspath(__file__)); DD = sys.argv[1] if len(sys.argv) > 1 else 'data'; fs = sorted(glob.glob(H + '/' + DD + '/images/val/*.jpg'))
out, ans = open(H + '/data/fake.y4m', 'wb'), []
out.write(b'YUV4MPEG2 W320 H240 F30:1 Ip A1:1 C420jpeg\n')
for f in fs[:60]:
    lb = open(f.replace('images', 'labels').replace('.jpg', '.txt')).read().split()
    ans.append([float(lb[8]), float(lb[9]), float(lb[10])] if len(lb) >= 11 else None)   # 杖頭 x, y, 有沒有在畫面裡；None＝沒拿棍子
    yuv = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2YUV_I420).tobytes()
    for _ in range(20): out.write(b'FRAME\n' + yuv)
out.close(); json.dump(ans, open(H + '/data/fake.json', 'w')); print(len(ans), '張')
