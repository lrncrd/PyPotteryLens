"""Step 5a: YOLO detections at every confidence >= 0.1, with the deterministic
axis score and whether each one is a gold pot (mask IoU >= 0.5, greedy over all
detections of the page, higher confidence first).

Writes out/checks/candidates.json: one record per detection
  {project, page, idx, score, band: 'accepted' (>= 0.5) | 'low' (0.1-0.5, not
   overlapping an accepted one) | 'overlap' (low, but on top of an accepted one),
   axis, gold_pot (bool), gold_cat (what it hits best)}
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from common import OUT, gold_pages, load_pred, log, raster

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import lens_checks  # noqa: E402

PROJECTS = ['CALES', 'CRUST', 'PDG', 'QF']   # Morano and Monte_Bibele: gold too noisy
LOW, HIGH = 0.1, 0.5


def overlaps(a, b):
    it = np.logical_and(a, b).sum()
    return it / max(a.sum(), 1) > 0.5 or it / max(np.logical_or(a, b).sum(), 1) > 0.3


recs = []
for pg in gold_pages(projects=PROJECTS):
    lo = load_pred('yolo_lo', pg['project'], pg['page'])
    inst = [p for p in lo['instances'] if p['score'] >= LOW]
    W, H = pg['width'], pg['height']
    s = 1000 / max(W, H)
    shape = (int(H * s) + 1, int(W * s) + 1)
    pm = [raster(p['polys'], shape, s) for p in inst]
    gm = [raster(g['polys'], shape, s) for g in pg['gold']]
    M = np.zeros((len(pm), len(gm)))
    for i, a in enumerate(pm):
        for j, b in enumerate(gm):
            it = np.logical_and(a, b).sum()
            M[i, j] = it / max(np.logical_or(a, b).sum(), 1)
    pots = {j for j, g in enumerate(pg['gold']) if g['cat'] == 'pot'}
    order = sorted(range(len(inst)), key=lambda i: -inst[i]['score'])
    used, is_pot = set(), {}
    for i in order:                      # greedy, by confidence
        js = [j for j in pots if j not in used and M[i, j] >= 0.5]
        if js:
            j = max(js, key=lambda j: M[i, j])
            used.add(j); is_pot[i] = True
    acc = [i for i in range(len(inst)) if inst[i]['score'] >= HIGH]
    gray = np.array(Image.open(pg['image']).convert('L'))
    for i, p in enumerate(inst):
        if p['score'] >= HIGH:
            band = 'accepted'
        else:
            band = 'overlap' if any(overlaps(pm[i], pm[k]) for k in acc) else 'low'
        j = int(M[i].argmax()) if len(gm) else -1
        recs.append(dict(project=pg['project'], page=pg['page'], idx=i, score=round(p['score'], 4),
                         band=band, axis=round(lens_checks.axis_score(gray, p['polys'][0]), 3),
                         gold_pot=bool(is_pot.get(i)),
                         gold_cat=pg['gold'][j]['cat'] if j >= 0 and M[i, j] >= 0.3 else 'none',
                         polys=p['polys'], box=p['box']))
(OUT / 'checks').mkdir(parents=True, exist_ok=True)
(OUT / 'checks' / 'candidates.json').write_text(json.dumps(recs))
log(f'{len(recs)} detections written')
