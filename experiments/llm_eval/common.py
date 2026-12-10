"""Shared pieces of the overnight vessel-extraction experiment.

Gold: ArchaeoVision/projects_eval, 6 publications, 244 reviewed pages. Every
instance on a reviewed page is gold (see ArchaeoVision eval notes). Classes are
mapped to: pot (the target), metal (Metal, Bronze), part (Section, Handle*,
Decoration*: pieces drawn apart from a vessel) and other.

Predictions are stored one JSON per page and method:
    out/preds/<method>/<project>/<page>.json
    {"instances": [{"polys": [[[x, y], ...], ...], "box": [x1, y1, x2, y2]}, ...]}
in full-resolution pixel coordinates; an instance may have several polygons.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
LENS = HERE.parents[1]                         # PyPotteryLens/
LAB = LENS.parent
GOLD_ROOT = Path(os.environ.get('GOLD_ROOT', LAB / 'ArchaeoVision' / 'projects_eval'))
OUT = Path(os.environ.get('EXP_OUT', HERE / 'out'))
HF_CACHE = os.environ.get('LENS_HF_CACHE', str(LAB / 'ArchaeoVision' / 'models_vision' / 'gemma4'))
SAM2_CKPT = LAB / 'ArchaeoVision' / 'models_vision' / 'sam2.1_hiera_large.pt'
SAM2_CFG = 'configs/sam2.1/sam2.1_hiera_l.yaml'
SAM2_LORA = LAB / 'ArchaeoVision' / 'best_lora.pt'
YOLO_WEIGHTS = LENS / 'models_vision' / 'BasicModelv8_v01.pt'
YOLO_TRAIN_SOURCES = {'QF'}   # publications that are also in the YOLO training data

sys.path.insert(0, str(LENS))


def category(cls: str) -> str:
    c = (cls or '').lower()
    if c == 'pot':
        return 'pot'
    if c in ('metal', 'bronze'):
        return 'metal'
    if c.startswith(('section', 'handle', 'decoration')):
        return 'part'
    return 'other'


def gold_pages(limit=None, projects=None):
    """[{project, page, image, width, height, gold: [{cat, cls, polys, box}]}]"""
    pages = []
    for f in sorted(GOLD_ROOT.glob('*/fewshot/*/batch_predictions.json')):
        proj_dir, page = f.parents[2], f.parent.name
        project = proj_dir.name.split('_2026')[0]
        if projects and project not in projects:
            continue
        imgs = [p for p in (proj_dir / 'images').glob(f'{page}.*')]
        if not imgs:
            continue
        d = json.loads(f.read_text())
        gold = []
        for it in d['instances']:
            contour = it['contour'] if isinstance(it['contour'], list) else json.loads(it['contour'])
            box = it['bbox'] if isinstance(it['bbox'], list) else json.loads(it['bbox'])
            gold.append({'cat': category(it['class']), 'cls': it['class'],
                         'polys': [contour], 'box': [float(b) for b in box],
                         'corrected': bool(it.get('corrected'))})
        pages.append({'project': project, 'page': page, 'image': str(imgs[0]),
                      'width': d['width'], 'height': d['height'], 'gold': gold})
    if limit:
        # a few pages from every project, so a smoke test touches all of them
        by = {}
        for p in pages:
            by.setdefault(p['project'], []).append(p)
        pages = [p for ps in by.values() for p in ps[:limit]]
    return pages


def pred_path(method, project, page) -> Path:
    return OUT / 'preds' / method / project / f'{page}.json'


def save_pred(method, project, page, instances, **extra):
    p = pred_path(method, project, page)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps({'instances': instances, **extra}))
    tmp.replace(p)          # atomic: a killed run never leaves half a file


def load_pred(method, project, page):
    p = pred_path(method, project, page)
    return json.loads(p.read_text()) if p.exists() else None


def poly_box(polys):
    pts = np.concatenate([np.asarray(p, dtype=np.float32).reshape(-1, 2) for p in polys])
    return [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]


def box_poly(b):
    x1, y1, x2, y2 = b
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def mask_to_polys(mask: np.ndarray, min_frac=0.01):
    """Outer contours of a binary mask (holes filled), small specks dropped."""
    m = mask.astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return []
    areas = [cv2.contourArea(c) for c in cs]
    big = max(areas)
    out = []
    for c, a in zip(cs, areas):
        if a >= min_frac * big and len(c) >= 3:
            peri = cv2.arcLength(c, True)
            c = cv2.approxPolyDP(c, max(2.0, 0.003 * peri), True)
            if len(c) >= 3:
                out.append(c.reshape(-1, 2).astype(float).round(1).tolist())
    return out


def raster(polys, shape, scale):
    m = np.zeros(shape, dtype=np.uint8)
    for p in polys:
        pts = (np.asarray(p, dtype=np.float32).reshape(-1, 2) * scale).round().astype(np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(m, [pts], 1)
    return m.astype(bool)


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def log(*a):
    import time
    print(time.strftime('%H:%M:%S'), *a, flush=True)
