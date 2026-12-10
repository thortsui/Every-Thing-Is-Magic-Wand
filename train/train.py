# 訓練魔杖兩點模型（YOLO 關鍵點：拳心、杖頭），輸出 ONNX 給遊戲用
# 用法：python train/train.py [epochs] [model] [資料夾] [名稱]   預設 80 回合、yolo11n-pose（最小，手機也能跑）、train/data、wand
# 接著上一輪練：python train/train.py 50 train/runs/wand/weights/best.pt data2 wand2
import os, sys, shutil
from ultralytics import YOLO
H = os.path.dirname(os.path.abspath(__file__))
if __name__ == '__main__':
    ep = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    DD = sys.argv[3] if len(sys.argv) > 3 else 'data'; NM = sys.argv[4] if len(sys.argv) > 4 else 'wand'
    m = YOLO(sys.argv[2] if len(sys.argv) > 2 else 'yolo11n-pose.pt')
    r = m.train(data=os.path.join(H, DD, 'data.yaml'), imgsz=320, epochs=ep, batch=128, workers=2, project=os.path.join(H, 'runs'), name=NM, exist_ok=True,
                fliplr=0.5, degrees=10, scale=0.5, translate=0.1, mosaic=1.0, close_mosaic=10, patience=30, plots=False, verbose=False)
    best = os.path.join(H, 'runs', NM, 'weights', 'best.pt')
    onnx = YOLO(best).export(format='onnx', imgsz=320, opset=17, simplify=True, dynamic=False)
    os.makedirs(os.path.join(H, '..', 'models'), exist_ok=True)
    shutil.copy(onnx, os.path.join(H, '..', 'models', 'wand.onnx'))
    print('完成：models/wand.onnx', os.path.getsize(onnx) // 1024, 'KB')
