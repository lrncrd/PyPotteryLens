"""Why does YOLO miss vessels? Diagnosis on the gold pages, before trying fixes.

For every gold 'Pot' that YOLO at conf 0.5 does not match (mask IoU >= 0.5):
  low_conf    YOLO had it, below the threshold (yolo_lo run at conf 0.05)
  merged      covered by a YOLO mask that also covers another gold pot
  bad_shape   a YOLO mask overlaps it (IoU 0.1-0.5) but cuts or overflows it
  gemma_only  YOLO has nothing, Gemma 1120 + ink snap has it (IoU >= 0.5)
  missed      nobody has it
Also: the false positives of YOLO by confidence, and P/R/F1 by threshold.
Output: out/results/diag_yolo.md, diag_yolo_misses.csv
"""
import csv
from collections import Counter, defaultdict

import numpy as np

from common import OUT, YOLO_TRAIN_SOURCES, gold_pages, load_pred, raster


def iou_matrix(pm, gm):
    M = np.zeros((len(pm), len(gm)))
    C = np.zeros((len(pm), len(gm)))   # fraction of the gold instance covered
    for i, a in enumerate(pm):
        sa = a.sum()
        for j, b in enumerate(gm):
            sb = b.sum()
            it = np.logical_and(a, b).sum()
            if sa + sb:
                M[i, j] = it / (sa + sb - it)
            if sb:
                C[i, j] = it / sb
    return M, C


def greedy(M, thr):
    pairs = sorted(((M[i, j], i, j) for i in range(M.shape[0]) for j in range(M.shape[1])
                    if M[i, j] >= thr), reverse=True)
    ui, uj, out = set(), set(), []
    for v, i, j in pairs:
        if i not in ui and j not in uj:
            ui.add(i); uj.add(j); out.append((i, j, v))
    return out


misses, fps, sweep = [], [], defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
THRS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8]
n_pots = Counter()
for pg in gold_pages():
    lo = load_pred('yolo_lo', pg['project'], pg['page'])
    if lo is None:
        continue
    split = 'QF' if pg['project'] in YOLO_TRAIN_SOURCES else 'independent'
    W, H = pg['width'], pg['height']
    s = 1000 / max(W, H)
    shape = (int(H * s) + 1, int(W * s) + 1)
    gold = pg['gold']
    gm = [raster(g['polys'], shape, s) for g in gold]
    pots = [k for k, g in enumerate(gold) if g['cat'] == 'pot']
    n_pots[split] += len(pots)
    inst = lo['instances']
    pm = [raster(p['polys'], shape, s) for p in inst]
    score = np.array([p['score'] for p in inst])
    M, C = iou_matrix(pm, gm)

    # threshold sweep (per project, so it can be cross-validated)
    for t in THRS:
        keep = [i for i in range(len(inst)) if score[i] >= t]
        Mp = M[np.ix_(keep, pots)] if keep and pots else np.zeros((len(keep), len(pots)))
        tp = len(greedy(Mp, 0.5))
        c = sweep[pg['project']][t]
        c[0] += tp; c[1] += len(keep) - tp; c[2] += len(pots) - tp

    base = [i for i in range(len(inst)) if score[i] >= 0.5]
    Mb = M[np.ix_(base, pots)] if base and pots else np.zeros((len(base), len(pots)))
    match = greedy(Mb, 0.5)
    hit_gold = {pots[j] for _, j, _ in match}
    hit_pred = {base[i] for i, _, _ in match}

    # false positives of the base run
    for i in base:
        if i in hit_pred:
            continue
        j = int(M[i].argmax()) if M.shape[1] else -1
        kind = 'background'
        if j >= 0 and M[i, j] >= 0.3 and gold[j]['cat'] != 'pot':
            kind = gold[j]['cat']
        elif pots and M[i, pots].max() >= 0.1:
            covered = sum(C[i, k] >= 0.5 for k in pots)
            kind = 'merged' if covered >= 2 else 'pot_bad'
        fps.append(dict(project=pg['project'], page=pg['page'], split=split,
                        score=round(float(score[i]), 3), kind=kind,
                        box=[round(b) for b in inst[i]['box']]))

    gem = load_pred('gemma1120_snap', pg['project'], pg['page'])
    gmasks = [raster(p['polys'], shape, s) for p in gem['instances']] if gem else []
    for k in pots:
        if k in hit_gold:
            continue
        g = gold[k]
        area = g['box'] and (g['box'][2] - g['box'][0]) * (g['box'][3] - g['box'][1]) / (W * H)
        low = [i for i in range(len(inst)) if score[i] < 0.5 and M[i, k] >= 0.5]
        cover = [i for i in base if C[i, k] >= 0.5 and sum(C[i, q] >= 0.5 for q in pots) >= 2]
        shape_ = [i for i in base if M[i, k] >= 0.1]
        if low:
            cause, info = 'low_conf', max(score[i] for i in low)
        elif cover:
            cause, info = 'merged', len(cover)
        elif shape_:
            cause, info = 'bad_shape', max(M[i, k] for i in shape_)
        elif gmasks and max(np.logical_and(a, gm[k]).sum() / np.logical_or(a, gm[k]).sum()
                            for a in gmasks) >= 0.5:
            cause, info = 'gemma_only', ''
        else:
            cause, info = 'missed', ''
        misses.append(dict(project=pg['project'], page=pg['page'], split=split, gold_idx=k,
                           cause=cause, info=round(float(info), 3) if info != '' else '',
                           area_frac=round(float(area), 4), corrected=g['corrected'],
                           box=[round(b) for b in g['box']]))

res = OUT / 'results'
for name, rows_ in (('misses', misses), ('fps', fps)):
    for uid, r in enumerate(rows_):
        r['uid'] = uid
    with open(res / f'diag_yolo_{name}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_[0]))
        w.writeheader(); w.writerows(rows_)

L = ['# Perché YOLO sbaglia: diagnosi sul gold', '']
for split in ('independent', 'QF'):
    ms = [m for m in misses if m['split'] == split]
    L += [f'## {split}: {len(ms)} vasi mancati su {n_pots[split]}', '',
          '| causa | n | % dei mancati |', '|---|---|---|']
    for c, n in Counter(m['cause'] for m in ms).most_common():
        L.append(f'| {c} | {n} | {100 * n / max(len(ms), 1):.0f} |')
    lc = sorted(m['info'] for m in ms if m['cause'] == 'low_conf')
    if lc:
        L.append(f'\nlow_conf, confidenza: mediana {np.median(lc):.2f}, '
                 f'>=0.25: {sum(x >= 0.25 for x in lc)}, >=0.1: {sum(x >= 0.1 for x in lc)}')
    L += ['', '| pubblicazione | mancati | low_conf | merged | bad_shape | gemma_only | missed |',
          '|---|---|---|---|---|---|---|']
    for p in sorted({m['project'] for m in ms}):
        c = Counter(m['cause'] for m in ms if m['project'] == p)
        L.append(f'| {p} | {sum(c.values())} | ' + ' | '.join(
            str(c.get(k, 0)) for k in ('low_conf', 'merged', 'bad_shape', 'gemma_only', 'missed')) + ' |')
    f_ = [x for x in fps if x['split'] == split]
    L += ['', f'Falsi positivi a 0.5: {len(f_)}', '', '| tipo | n | confidenza mediana |', '|---|---|---|']
    for c, n in Counter(x['kind'] for x in f_).most_common():
        L.append(f'| {c} | {n} | {np.median([x["score"] for x in f_ if x["kind"] == c]):.2f} |')
    L += ['', '| soglia | P | R | F1 |', '|---|---|---|---|']
    projs = [p for p in sweep if (p in YOLO_TRAIN_SOURCES) == (split == 'QF')]
    for t in THRS:
        tp, fp, fn = (sum(sweep[p][t][i] for p in projs) for i in range(3))
        P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        L.append(f'| {t} | {100 * P:.1f} | {100 * R:.1f} | {200 * P * R / max(P + R, 1e-9):.1f} |')
    L.append('')

# leave-one-publication-out choice of the threshold (independent only)
ind = [p for p in sweep if p not in YOLO_TRAIN_SOURCES]
L += ['## Soglia scelta lasciando fuori una pubblicazione', '',
      '| pubblicazione esclusa | soglia scelta sulle altre | F1 a 0.5 | F1 alla soglia scelta |',
      '|---|---|---|---|']
def f1(c):
    tp, fp, fn = c
    return 2 * tp / max(2 * tp + fp + fn, 1)
for out in ind:
    rest = [p for p in ind if p != out]
    best = max(THRS, key=lambda t: f1([sum(sweep[p][t][i] for p in rest) for i in range(3)]))
    L.append(f'| {out} | {best} | {100 * f1(sweep[out][0.5]):.1f} | {100 * f1(sweep[out][best]):.1f} |')
(res / 'diag_yolo.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L))
