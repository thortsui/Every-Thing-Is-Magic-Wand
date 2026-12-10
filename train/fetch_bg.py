# 下載訓練用背景：Poly Haven 的 HDRI 全景縮圖（CC0），室內優先，存成 JPG 到 train/bg/
import json, os, random, urllib.request, io, sys
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
D = os.path.join(os.path.dirname(__file__), 'bg'); os.makedirs(D, exist_ok=True)
UA = {'User-Agent': 'asset-fetch'}
get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read()
A = json.loads(get('https://api.polyhaven.com/assets?type=hdris'))
ind = [k for k, v in A.items() if 'indoor' in v.get('categories', [])]
urb = [k for k, v in A.items() if 'urban' in v.get('categories', []) and k not in ind]
oth = [k for k in A if k not in ind and k not in urb]
random.seed(1); N = int(sys.argv[1]) if len(sys.argv) > 1 else 160
ids = random.sample(ind, min(len(ind), N * 6 // 10)) + random.sample(urb, N * 3 // 10) + random.sample(oth, N // 10)
def one(k):
    p = os.path.join(D, k + '.jpg')
    if os.path.exists(p): return 0
    try:
        b = get(f'https://cdn.polyhaven.com/asset_img/thumbs/{k}.png?width=2048&height=1024')
        im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR); cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 88]); return 1
    except Exception as e: print('失敗', k, e); return 0
with ThreadPoolExecutor(8) as ex: n = sum(ex.map(one, ids))
print('下載', n, '張，共', len(os.listdir(D)))
