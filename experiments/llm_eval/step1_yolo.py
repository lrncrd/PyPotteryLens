"""Step 1: the PyPotteryLens YOLO detector on every gold page, with the same
settings as the app (conf 0.5, retina masks, same polygon simplification)."""
import argparse

import cv2
import numpy as np
import torch
from PIL import Image

from common import YOLO_WEIGHTS, gold_pages, load_pred, log, poly_box, save_pred

ap = argparse.ArgumentParser()
ap.add_argument('--limit', type=int)
ap.add_argument('--conf', type=float, default=0.5)
ap.add_argument('--tag', default='yolo', help='method name to save under')
args = ap.parse_args()

from ultralytics import YOLO
model = YOLO(str(YOLO_WEIGHTS))
device = 'cuda' if torch.cuda.is_available() else 'cpu'
pages = gold_pages(args.limit)
log(f'YOLO on {len(pages)} pages')
for k, pg in enumerate(pages, 1):
    if load_pred(args.tag, pg['project'], pg['page']):
        continue
    img = Image.open(pg['image'])
    res = model.predict(img, conf=args.conf, retina_masks=True, device=device, verbose=False)[0]
    inst = []
    if res.masks is not None:
        for xy, conf in zip(res.masks.xy, res.boxes.conf.cpu().numpy()):
            if len(xy) < 3:
                continue
            pts = np.array(xy, dtype=np.float32).reshape(-1, 1, 2)
            approx = cv2.approxPolyDP(pts, max(3.5, 0.007 * cv2.arcLength(pts, True)), True)
            poly = approx.reshape(-1, 2).round(1).tolist()
            if len(poly) >= 3:
                inst.append({'polys': [poly], 'box': poly_box([poly]), 'score': float(conf)})
    save_pred(args.tag, pg['project'], pg['page'], inst)
    if k % 25 == 0:
        log(f'yolo {k}/{len(pages)}')
log('YOLO done')
