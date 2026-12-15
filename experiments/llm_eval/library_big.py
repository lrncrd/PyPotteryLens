"""Second look at 640 px at the library pages with a large box (the 1280 px detector cannot draw a box over ~.375 of the
page's long side: large vessels come out cut). Rule mix2 tested in pots_2026/big_test2.py. Replaced outlines stay in
masks/<page>_detect.json with kept = false, replaced = true. Safe to launch again: pages already done are skipped.
    library_big.py            second look, then the cards of the changed projects, then OUT/vessels.csv
"""
import os, sys, json, csv, time
os.environ['YOLO_OFFLINE'] = 'true'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from collections import Counter
import multiprocessing as mp
sys.path.insert(0, str(Path(__file__).resolve().parent))
from library import OUT, WEIGHTS, KEEP, LOW, _cards, dump

ar = lambda a: max(0, a[2] - a[0]) * max(0, a[3] - a[1])
inter = lambda a, b: ar([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
big_side = lambda b: max(b[2] - b[0], b[3] - b[1])


def mix2(A, B, M, big=.3, th=.4):
    """A = kept 1280 px detections, B = 640 px ones, M = long side of the page. Returns (A kept, A dropped, B taken)"""
    A, drop, take = list(A), [], []
    for d in sorted(B, key=lambda d: -d['score']):
        c, b = d['score'], d['box']; s = big_side(b) / M
        if c < th or s < big: continue
        now = A + take
        ins = [x for x in now if inter(x['box'], b) > .6 * ar(x['box'])]
        cut = [x for x in ins if big_side(x['box']) / M > .33 and x not in take]
        whole = [x for x in ins if x not in cut and x['score'] > .6 and ar(x['box']) > .04 * ar(b)]
        if not cut and len(whole) > 1: continue
        if not ins:
            if any(inter(x['box'], b) > .3 * min(ar(x['box']), ar(b)) for x in now): continue
            if s >= .33 and c >= .5: take.append(d)
            continue
        if len(ins) == 1 and ar(b) < 1.1 * ar(ins[0]['box']): continue
        if not cut and len(whole) == 1 and ar(whole[0]['box']) < .5 * ar(b) and c < .7: continue
        gone = [x for x in ins if x in cut or ar(x['box']) > .12 * ar(b) or x['score'] < .6]
        drop += [x for x in gone if x in A]; A = [x for x in A if x not in gone]; take = [x for x in take if x not in gone] + [d]
    return A, drop, take


def look():
    import cv2, numpy as np
    from ultralytics import YOLO
    m = YOLO(WEIGHTS); todo = []
    for f in sorted((OUT / 'projects').glob('*/masks/*_detect.json')):
        j = json.loads(f.read_text())
        if 'second' not in j and any(d['score'] >= LOW and big_side(d['box']) > .28 * max(j['size']) for d in j['detections']): todo.append(f)
    print(len(todo), 'pages to look at again', flush=True); changed = set(); n = Counter(); t0 = time.time()

    def load(f):
        im = cv2.imread(str(f.parent.parent / 'images' / f.name.replace('_detect.json', '.jpg')))
        s = min(1, 2000 / max(im.shape)); return f, s, cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im
    with ThreadPoolExecutor(8) as ex:
        for i in range(0, len(todo), 64):
            for f, s, im in ex.map(load, todo[i:i + 64]):
                r = m.predict(im, conf=KEEP, imgsz=640, device=0, retina_masks=True, verbose=False, max_det=300)[0]; B = []
                if r.masks is not None:
                    for X, b, c in zip(r.masks.data, r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                        cs, _ = cv2.findContours(cv2.dilate(X.cpu().numpy().astype(np.uint8), np.ones((9, 9), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if not cs: continue
                        a = [cv2.contourArea(x) for x in cs]; cs = [x for x, t in zip(cs, a) if t > 0 and t >= .08 * max(a)]
                        if not cs: continue
                        q = (cs[0] if len(cs) == 1 else cv2.convexHull(np.vstack(cs))).astype(np.float32)
                        q = cv2.approxPolyDP(q, max(1.5, .004 * cv2.arcLength(q, True)), True).reshape(-1, 2)
                        if len(q) >= 3: B.append({'poly': (q / s).round(1).tolist(), 'box': [round(v / s, 1) for v in b], 'score': round(c, 4), 'kept': True, 'look': 640})
                j = json.loads(f.read_text()); M = max(j['size']); A0 = [d for d in j['detections'] if d['kept']]
                A, gone, take = mix2(A0, B, M); j['second'] = {'dropped': len(gone), 'taken': len(take)}
                for d in gone: d['kept'] = False; d['replaced'] = True
                for d in A:   # near the limit of the first look and not seen by the second
                    if big_side(d['box']) > .33 * M and not any(inter(d['box'], b['box']) > .5 * ar(d['box']) for b in B): d['unconfirmed'] = True; n['unconfirmed'] += 1
                if take or gone:
                    j['detections'] += take; h = j['size'][1]
                    j['detections'].sort(key=lambda d: (round(d['box'][1] / (h * .06)), d['box'][0]))
                    page = f.name.replace('_detect.json', '')
                    (f.parent / f'{page}_polygons.json').write_text(json.dumps({'image': page, 'polygons': [d['poly'] for d in j['detections'] if d['kept']], 'expansion_px': 20}))
                    changed.add(f.parent.parent.name); n['pages changed'] += 1; n['dropped'] += len(gone); n['taken'] += len(take)
                    with open(OUT / 'big_changed.txt', 'a') as o: o.write(f'{f.parent.parent.name}\t{page}\n')
                f.write_text(json.dumps(j))
            if i % 640 == 0: print(time.strftime('%T'), i, dict(n), f'{time.time() - t0:.0f}s', flush=True)
    print('LOOK DONE', dict(n), len(changed), 'projects', flush=True)


def recut():
    ixp = OUT / 'index.json'; ix = json.loads(ixp.read_text()); log = OUT / 'big_changed.txt'; t0 = time.time()
    ch = {l.split('\t')[0] for l in log.read_text().splitlines()} if log.exists() else set()
    by = {str(OUT / 'projects' / x['project']): x for x in ix.values() if x.get('project') in ch}
    with ProcessPoolExecutor(14, mp_context=mp.get_context('spawn')) as ex:
        for p, c, err in ex.map(_cards, sorted(by, key=lambda p: -by[p]['vessels'])):
            x = by[p]; x['vessels'] = sum(d['kept'] for f in (Path(p) / 'masks').glob('*_detect.json') for d in json.loads(f.read_text())['detections'])
            x['cards'] = c
            if err: x['cards_error'] = err; print(p, err, flush=True)
    dump(ixp, ix); print('RECUT DONE', len(by), 'projects,', sum(x.get('cards', 0) for x in ix.values()), f'cards in all, {time.time() - t0:.0f}s', flush=True)


def _rows(a):
    import cv2, numpy as np
    pdf, pid = a; R = []; pd = OUT / 'projects' / pid
    for f in sorted((pd / 'masks').glob('*_detect.json')):
        j = json.loads(f.read_text()); page = f.name.replace('_detect.json', ''); g = None
        for i, d in enumerate([d for d in j['detections'] if d['kept']]):
            card = pd / 'cards' / f'{page}_mask_layer_{i}.png'; why = []
            if d['score'] < .5: why.append('incerto')
            if d.get('unconfirmed'): why.append('grande non confermato')
            b = [int(v) for v in d['box']]
            if d['score'] < .5 or d.get('unconfirmed'):
                if g is None: g = cv2.imread(str(pd / 'images' / f'{page}.jpg'), 0)
                c = g[max(0, b[1]):b[3], max(0, b[0]):b[2]]
                if not c.size or (c < np.median(c) - 60).mean() < .002: why.append('vuoto')
            R.append([pdf, pid, page, int(page.rsplit('_', 1)[1]) + 1, i, d['score'], *b, card.name if card.exists() else '', '; '.join(why)])
    return R


def table():
    ix = json.loads((OUT / 'index.json').read_text()); n = Counter(); tot = 0
    with open(OUT / 'vessels.csv', 'w', newline='') as o, ProcessPoolExecutor(14, mp_context=mp.get_context('spawn')) as ex:
        w = csv.writer(o); w.writerow('pdf project page pdf_page id score x0 y0 x1 y1 card doubt'.split())
        for R in ex.map(_rows, [(k, x['project']) for k, x in ix.items() if x.get('vessels')]):
            for r in R: w.writerow(r); tot += 1; n[r[-1]] += 1; n['no card'] += not r[-2]
    print('TABLE DONE', tot, 'vessels', dict(n), flush=True)


if __name__ == '__main__':
    look(); recut(); table()
