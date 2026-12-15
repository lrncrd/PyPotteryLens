"""Cheap image measurements of every vessel card, for two free decisions: is it a drawing at all (blank cards,
section-line arrows) and on which side of the axis is the section (mirror). No model.
    card_features.py LIBRARY_DIR ORIENT_DIR     -> ORIENT_DIR/features.csv
The card is measured AS ORIENTED: when orient_auto.csv turned it, the turned copy is read.
Measures, on the ink mask (gray < 140) after scaling the ink box to 320 px height:
  ink        share of the card covered by ink
  thin       share of ink pixels whose distance to the background is <= 1.5 px (lines, not filled areas)
  fill_l/r   filled ink (distance > 2.5 px: black sections, solid paint) left / right of the axis
  dens_l/r   all ink left / right of the axis (hatching, decoration)
  axis       x of the vertical axis line as a share of the ink width (-1 if none), axis_run its length share
  holes      white areas fully enclosed (an arrow head is filled, a vessel profile encloses its body)
"""
import csv, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import cv2

L, O = Path(sys.argv[1]), Path(sys.argv[2])
H = 320


def measure(item):
    card, oriented = item
    src = O / oriented if oriented else L / 'projects' / card
    im = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
    if im is None:
        return [card, 'unreadable'] + [''] * 10
    ink = im < 140
    tot = float(ink.mean())
    ys, xs = np.nonzero(ink)
    if len(xs) < 30:
        return [card, 'ok', round(tot, 5)] + [''] * 9
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    box = ink[y0:y1, x0:x1].astype(np.uint8)
    s = H / box.shape[0]
    w = max(4, int(round(box.shape[1] * s)))
    box = cv2.resize(box, (w, H), interpolation=cv2.INTER_NEAREST)
    dt = cv2.distanceTransform(box, cv2.DIST_L2, 3)
    n = box.sum() or 1
    thin = float(((dt > 0) & (dt <= 1.5)).sum() / n)
    # axis: the column, in the middle 20-80 % of the width, with the longest vertical ink run
    best, bx = 0, -1
    for x in range(int(w * .2), max(int(w * .2) + 1, int(w * .8))):
        col = box[:, x]
        if not col.any():
            continue
        d = np.diff(np.concatenate([[0], col, [0]]))
        st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        run = (en - st).max()
        if run > best:
            best, bx = run, x
    run = best / H
    ax = bx if run >= 0.35 else w // 2
    fill = dt > 2.5
    fl, fr = float(fill[:, :ax].sum() / n), float(fill[:, ax + 1:].sum() / n)
    dl, dr = float(box[:, :ax].sum() / n), float(box[:, ax + 1:].sum() / n)
    cnts, hier = cv2.findContours(box, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = 0 if hier is None else int(sum(1 for h, c in zip(hier[0], cnts) if h[3] >= 0 and cv2.contourArea(c) > 50))
    return [card, 'ok', round(tot, 5), round(thin, 4), round(fl, 4), round(fr, 4), round(dl, 4), round(dr, 4),
            round(bx / w, 3) if run >= 0.35 else -1, round(run, 3), holes, round(w / H, 3)]


if __name__ == '__main__':
    items = [(r['card'], r['oriented_card']) for r in csv.DictReader(open(O / 'orient_auto.csv'))]
    with Pool(24) as p, open(O / 'features.csv', 'w', newline='') as g:
        w = csv.writer(g)
        w.writerow(['card', 'status', 'ink', 'thin', 'fill_l', 'fill_r', 'dens_l', 'dens_r', 'axis', 'axis_run', 'holes', 'aspect'])
        for i, row in enumerate(p.imap(measure, items, chunksize=200)):
            w.writerow(row)
            if i % 20000 == 0:
                print(i, flush=True)
    print('FEATURES DONE', len(items))
