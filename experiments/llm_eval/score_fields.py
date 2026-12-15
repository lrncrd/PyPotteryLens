"""Accuracy of the fields read on pages with a hand-made field gold.

usage: score_fields.py GOLD.json META_DIR [META_DIR ...] [--ref MASKS_DIR]
META_DIR holds <page>_vessel_meta.json (a project's masks/ or a backup of it).
Gold ids are outline ids of the project the gold was made on. With --ref (that
project's masks/), each gold outline is matched to the outline of META_DIR that
overlaps it most (IoU >= 0.5, from <page>_polygons.json), so the score still
holds after outlines were added or dropped.
Gold values are [number, context] or [number, context, type]. Per directory:
accuracy of each field over the gold vessels (null values are not scored),
per page and overall.
"""
import json
import re
import sys
from pathlib import Path


def norm(t):
    return re.sub(r'[^0-9a-z]', '', str(t or '').lower())


def polys(d, page):
    f = Path(d) / f'{page}_polygons.json'
    return json.loads(f.read_text())['polygons'] if f.exists() else []


def iou(a, b):
    import cv2
    import numpy as np
    pa, pb = (np.asarray(p, np.float32).reshape(-1, 2) for p in (a, b))
    lo, hi = np.minimum(pa.min(0), pb.min(0)), np.maximum(pa.max(0), pb.max(0))
    s = 0.25
    shape = (int((hi[1] - lo[1]) * s) + 2, int((hi[0] - lo[0]) * s) + 2)
    ma, mb = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    cv2.fillPoly(ma, [((pa - lo) * s).round().astype(np.int32)], 1)
    cv2.fillPoly(mb, [((pb - lo) * s).round().astype(np.int32)], 1)
    u = (ma | mb).sum()
    return (ma & mb).sum() / u if u else 0.0


args = sys.argv[1:]
ref = None
if '--ref' in args:
    k = args.index('--ref')
    ref = args[k + 1]
    del args[k:k + 2]
gold = {k: v for k, v in json.loads(Path(args[0]).read_text()).items() if not k.startswith('_')}
for d in args[1:]:
    tot = {'number': [0, 0], 'context': [0, 0], 'type': [0, 0]}
    line = []
    for page, g in gold.items():
        f = Path(d) / f'{page}_vessel_meta.json'
        meta = json.loads(f.read_text()) if f.exists() else {}
        ves = meta.get('vessels') or []
        ok = {'number': [0, 0], 'context': [0, 0], 'type': [0, 0]}
        if ref:
            rp, dp = polys(ref, page), polys(d, page)
        for i, vals in g.items():
            num, ctx, typ = (list(vals) + [None])[:3]
            j = int(i)
            if ref:
                best = max(range(len(dp)), key=lambda q: iou(rp[j], dp[q]), default=None)
                j = best if best is not None and iou(rp[j], dp[best]) >= 0.5 else 10 ** 6
            v = ves[j] if j < len(ves) and isinstance(ves[j], dict) else {}
            ctx_read = v.get('context') or (meta.get('page_fields') or {}).get('context')
            for k, want, got in (('number', num, v.get('number')), ('context', ctx, ctx_read),
                                 ('type', typ, v.get('type'))):
                if want is None:
                    continue
                ok[k][1] += 1; tot[k][1] += 1
                if norm(want) == norm(got):
                    ok[k][0] += 1; tot[k][0] += 1
        line.append(f"{page.split('_')[-1]}: " + ' '.join(f"{k[:3]} {a}/{b}" for k, (a, b) in ok.items() if b))
    print(f"{d}\n  " + '  '.join(f"{k} {a}/{b}" for k, (a, b) in tot.items()) + '\n    ' + '\n    '.join(line))
