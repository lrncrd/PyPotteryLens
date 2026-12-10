"""Step 4: fusion variants, metrics against the gold, report and overlays.

Fusion of YOLO with a Gemma variant G (no model, only geometry):
  a YOLO instance is "supported" when some Gemma box overlaps it
  (box IoU >= 0.3, or >= 60 % of the YOLO box inside the Gemma box and >= 25 %
  of the Gemma box covered); a Gemma box is "unexplained" when it supports no
  YOLO instance.
    fuse_drop_G   YOLO minus unsupported instances (Gemma as a false-positive filter)
    fuse_add_G    YOLO plus unexplained Gemma boxes, snapped (Gemma finds the misses)
    fuse_full_G   both
    fuse_full_G+sam   both, added vessels segmented by SAM2 zero-shot

Metrics, per method, on gold 'Pot' instances: masks rasterised at ~1000 px on
the long side, greedy one-to-one matching at mask IoU >= 0.5 (and, as a
secondary measure, box IoU >= 0.5). False positives are labelled by what they
hit: a metal object, a part (section/handle/decoration), 'other', a pot matched
badly (merged/split/partial), or nothing. 95 % CIs by bootstrap over pages.
"""
import argparse
import csv
import json
import random
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

from common import (OUT, YOLO_TRAIN_SOURCES, box_iou, gold_pages, load_pred, log, raster,
                    save_pred)

ap = argparse.ArgumentParser()
ap.add_argument('--limit', type=int)
ap.add_argument('--boot', type=int, default=2000)
args = ap.parse_args()
pages = gold_pages(args.limit)


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def supports(yb, gb):
    i = inter(yb, gb)
    return box_iou(yb, gb) >= 0.3 or (area(yb) and i / area(yb) >= 0.6 and area(gb) and i / area(gb) >= 0.25)


# ---------------------------------------------------------------- fusion
methods_dir = OUT / 'preds'
gemmas = sorted({d.name.split('_')[0] for d in methods_dir.glob('gemma*_snap')}) if methods_dir.exists() else []
for g in gemmas:
    for pg in pages:
        y = load_pred('yolo', pg['project'], pg['page'])
        gs = load_pred(f'{g}_snap', pg['project'], pg['page'])
        if not y or not gs:
            continue
        gsam = load_pred(f'{g}_snap+sam_zs', pg['project'], pg['page'])
        yi, gi = y['instances'], gs['instances']
        sup = [any(supports(a['box'], b['gemma_box']) for b in gi) for a in yi]
        expl = [any(supports(a['box'], b['gemma_box']) for a in yi) for b in gi]
        kept = [a for a, s in zip(yi, sup) if s]
        added = [b for b, e in zip(gi, expl) if not e]
        save_pred(f'fuse_drop_{g}', pg['project'], pg['page'], kept)
        save_pred(f'fuse_add_{g}', pg['project'], pg['page'], yi + added)
        save_pred(f'fuse_full_{g}', pg['project'], pg['page'], kept + added)
        if gsam:
            added_sam = [s for s, e in zip(gsam['instances'], expl) if not e]
            save_pred(f'fuse_full_{g}+sam', pg['project'], pg['page'], kept + added_sam)

methods = sorted(d.name for d in methods_dir.iterdir() if d.is_dir()) if methods_dir.exists() else []
log(f'evaluating {len(methods)} methods on {len(pages)} pages: {methods}')


# ---------------------------------------------------------------- scoring
def greedy(M, thr):
    pairs = sorted(((M[i, j], i, j) for i in range(M.shape[0]) for j in range(M.shape[1])
                    if M[i, j] >= thr), reverse=True)
    ui, uj, out = set(), set(), []
    for v, i, j in pairs:
        if i not in ui and j not in uj:
            ui.add(i); uj.add(j); out.append((i, j, v))
    return out


rows = []
gold_cache = {}
for pg in pages:
    W, H = pg['width'], pg['height']
    s = 1000 / max(W, H)
    shape = (int(H * s) + 1, int(W * s) + 1)
    gm = [raster(g['polys'], shape, s) for g in pg['gold']]
    gold_cache[(pg['project'], pg['page'])] = (s, shape, gm)
    pots = [k for k, g in enumerate(pg['gold']) if g['cat'] == 'pot']
    for m in methods:
        pred = load_pred(m, pg['project'], pg['page'])
        if pred is None:
            continue
        inst = pred['instances']
        pm = [raster(p['polys'], shape, s) for p in inst]
        # mask IoU against every gold instance
        M = np.zeros((len(pm), len(gm)))
        for i, a in enumerate(pm):
            sa = a.sum()
            for j, b in enumerate(gm):
                u = sa + b.sum()
                if u:
                    it = np.logical_and(a, b).sum()
                    M[i, j] = it / (u - it)
        Mp = M[:, pots] if pots else np.zeros((len(pm), 0))
        match = greedy(Mp, 0.5)
        matched_p = {i for i, _, _ in match}
        fp = defaultdict(int)
        for i in range(len(pm)):
            if i in matched_p:
                continue
            j = int(M[i].argmax()) if M.shape[1] else -1
            best = M[i, j] if j >= 0 else 0
            if best >= 0.3 and pg['gold'][j]['cat'] != 'pot':
                fp['fp_' + pg['gold'][j]['cat']] += 1
            elif Mp.shape[1] and Mp[i].max() >= 0.1:
                fp['fp_pot_bad'] += 1
            else:
                fp['fp_background'] += 1
        # box-level, secondary
        B = np.array([[box_iou(p['box'], pg['gold'][k]['box']) for k in pots] for p in inst]) \
            if inst and pots else np.zeros((len(inst), len(pots)))
        tp_box = len(greedy(B, 0.5))
        rows.append(dict(method=m, project=pg['project'], page=pg['page'],
                         split='QF (in YOLO training)' if pg['project'] in YOLO_TRAIN_SOURCES
                         else 'independent',
                         n_pred=len(pm), n_gold=len(pots), tp=len(match),
                         fp=len(pm) - len(match), fn=len(pots) - len(match),
                         iou_sum=float(sum(v for _, _, v in match)),
                         tp_box=tp_box, **{k: fp.get(k, 0) for k in
                                           ('fp_metal', 'fp_part', 'fp_other', 'fp_pot_bad',
                                            'fp_background')}))

(OUT / 'results').mkdir(parents=True, exist_ok=True)
with open(OUT / 'results' / 'per_page.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


# ---------------------------------------------------------------- aggregation
def agg(rs):
    tp = sum(r['tp'] for r in rs); fp = sum(r['fp'] for r in rs); fn = sum(r['fn'] for r in rs)
    p = tp / (tp + fp) if tp + fp else 0.0
    r_ = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r_ / (p + r_) if p + r_ else 0.0
    tpb = sum(r['tp_box'] for r in rs); npred = sum(r['n_pred'] for r in rs)
    ngold = sum(r['n_gold'] for r in rs)
    pb = tpb / npred if npred else 0.0
    rb = tpb / ngold if ngold else 0.0
    return dict(pages=len(rs), gold=ngold, pred=npred, tp=tp, fp=fp, fn=fn,
                precision=p, recall=r_, f1=f1,
                miou=sum(r['iou_sum'] for r in rs) / tp if tp else 0.0,
                f1_box=2 * pb * rb / (pb + rb) if pb + rb else 0.0,
                **{k: sum(r[k] for r in rs) for k in
                   ('fp_metal', 'fp_part', 'fp_other', 'fp_pot_bad', 'fp_background')})


rng = random.Random(0)


def boot(rs, key, ref=None):
    """95 % percentile CI of agg()[key] (or of its difference with the paired ref rows)."""
    if not rs:
        return (float('nan'), float('nan'))
    idx = list(range(len(rs)))
    vals = []
    for _ in range(args.boot):
        sample = [rng.choice(idx) for _ in idx]
        v = agg([rs[i] for i in sample])[key]
        if ref is not None:
            v -= agg([ref[i] for i in sample])[key]
        vals.append(v)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


by = defaultdict(list)
for r in rows:
    by[(r['method'], r['split'])].append(r)
summary = []
for (m, split), rs in sorted(by.items()):
    a = agg(rs)
    a.update(method=m, split=split)
    for key in ('precision', 'recall', 'f1'):
        a[key + '_ci'] = boot(rs, key)
    yolo = {(r['project'], r['page']): r for r in by.get(('yolo', split), [])}
    paired = [(r, yolo[(r['project'], r['page'])]) for r in rs if (r['project'], r['page']) in yolo]
    if m != 'yolo' and paired:
        a['f1_vs_yolo'] = agg([p for p, _ in paired])['f1'] - agg([q for _, q in paired])['f1']
        a['f1_vs_yolo_ci'] = boot([p for p, _ in paired], 'f1', [q for _, q in paired])
    summary.append(a)
with open(OUT / 'results' / 'summary.json', 'w') as f:
    json.dump(summary, f, indent=1, default=str)

per_project = defaultdict(dict)
for r in rows:
    per_project[r['method']].setdefault(r['project'], []).append(r)


# ---------------------------------------------------------------- report
def pct(x):
    return f'{100 * x:.1f}'


def ci(c):
    return f'[{pct(c[0])}, {pct(c[1])}]'


lines = ['# Estrazione dei vasi: YOLO, Gemma 4, SAM2 e combinazioni', '',
         f'Gold: ArchaeoVision `projects_eval`, {len(pages)} pagine revisionate, '
         'target = istanze di classe "Pot". Abbinamento greedy su IoU delle maschere >= 0,5. '
         'Intervalli al 95 % con bootstrap sulle pagine. QF è anche nei dati di training di YOLO, '
         'quindi è riportato a parte.', '',
         '**Attenzione sulla forma delle maschere.** Il gold di ArchaeoVision sono le predizioni '
         'del suo SAM2 + LoRA, accettate o corrette a mano: '
         f'{sum(g["corrected"] for p in pages for g in p["gold"] if g["cat"] == "pot")} vasi su '
         f'{sum(g["cat"] == "pot" for p in pages for g in p["gold"])} sono marcati come corretti a mano. '
         "L'IoU delle maschere (mIoU) favorisce quindi per costruzione i metodi `+sam_lora`. "
         'Il confronto sul rilevamento (P, R, F1, e F1 sui riquadri) non ha questo problema.', '']
for split in ('independent', 'QF (in YOLO training)'):
    ss = sorted([a for a in summary if a['split'] == split], key=lambda a: -a['f1'])
    if not ss:
        continue
    lines += [f'## {split}', '',
              '| metodo | pagine | P % | R % | F1 % [IC 95] | ΔF1 vs YOLO [IC 95] | mIoU | F1 box % |',
              '|---|---|---|---|---|---|---|---|']
    for a in ss:
        d = (f"{'+' if a['f1_vs_yolo'] >= 0 else ''}{pct(a['f1_vs_yolo'])} {ci(a['f1_vs_yolo_ci'])}"
             if 'f1_vs_yolo' in a else '—')
        lines.append(f"| {a['method']} | {a['pages']} | {pct(a['precision'])} | {pct(a['recall'])} | "
                     f"{pct(a['f1'])} {ci(a['f1_ci'])} | {d} | {a['miou']:.2f} | {pct(a['f1_box'])} |")
    lines += ['', 'Falsi positivi per tipo:', '',
              '| metodo | FP | metallo | parti | altro | vaso mal segmentato | sfondo |',
              '|---|---|---|---|---|---|---|']
    for a in ss:
        lines.append(f"| {a['method']} | {a['fp']} | {a['fp_metal']} | {a['fp_part']} | "
                     f"{a['fp_other']} | {a['fp_pot_bad']} | {a['fp_background']} |")
    lines.append('')
projects = sorted({p['project'] for p in pages})
lines += ['## F1 % per pubblicazione', '', '| metodo | ' + ' | '.join(projects) + ' |',
          '|---|' + '---|' * len(projects)]
for m in methods:
    cells = [pct(agg(per_project[m][p])['f1']) if p in per_project[m] else '—' for p in projects]
    lines.append(f'| {m} | ' + ' | '.join(cells) + ' |')

# Gemma run facts: time, errors, what it read
for g in gemmas:
    secs, errs, n = [], 0, 0
    fields_rows = []
    for pg in pages:
        p = load_pred(f'{g}_snap', pg['project'], pg['page'])
        if not p:
            continue
        n += 1
        secs.append(p.get('seconds', 0))
        errs += 'error' in p
        fields_rows.append(dict(project=pg['project'], page=pg['page'],
                                page_fields=json.dumps(p.get('page_fields', {}), ensure_ascii=False),
                                numbers=json.dumps([i['fields'].get('number') for i in p['instances']],
                                                   ensure_ascii=False),
                                n_vessels=len(p['instances']), error=p.get('error', '')))
    if fields_rows:
        with open(OUT / 'results' / f'{g}_fields.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(fields_rows[0]))
            w.writeheader()
            w.writerows(fields_rows)
    if secs:
        lines += ['', f'**{g}**: {n} pagine, {np.mean(secs):.0f} s/pagina in media '
                      f'(totale {sum(secs) / 3600:.1f} h), {errs} pagine con risposta non valida. '
                      f'Dati letti in `results/{g}_fields.csv`.']
(OUT / 'results' / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
log('report written:', OUT / 'results' / 'summary.md')

# ---------------------------------------------------------------- overlays
show = [m for m in ['yolo', 'gemma280_snap', 'gemma280_snap+sam_zs', 'gemma280_snap+sam_lora',
                    'fuse_drop_gemma280', 'fuse_full_gemma280', 'gemma1120_snap',
                    'fuse_full_gemma1120'] if m in methods]
odir = OUT / 'overlays'
odir.mkdir(exist_ok=True)
pick = random.Random(1)
COL = {'pot': (0, 170, 0), 'metal': (0, 90, 255), 'part': (255, 150, 0), 'other': (160, 160, 160)}
for proj in projects:
    pp = [p for p in pages if p['project'] == proj]
    for pg in pick.sample(pp, min(3, len(pp))):
        base = Image.open(pg['image']).convert('RGB')
        base.thumbnail((700, 700))
        sc = base.width / pg['width']
        panels = []
        for m in ['gold'] + show:
            im = base.copy()
            d = ImageDraw.Draw(im)
            for g in pg['gold']:
                for poly in g['polys']:
                    pts = [(x * sc, y * sc) for x, y in poly]
                    if len(pts) > 2:
                        d.line(pts + pts[:1], fill=COL[g['cat']] if m == 'gold' else (120, 220, 120),
                               width=3 if m == 'gold' else 1)
            if m != 'gold':
                pred = load_pred(m, pg['project'], pg['page'])
                for inst in (pred or {}).get('instances', []):
                    for poly in inst['polys']:
                        pts = [(x * sc, y * sc) for x, y in poly]
                        if len(pts) > 2:
                            d.line(pts + pts[:1], fill=(220, 0, 0), width=3)
            d.rectangle([0, 0, im.width, 22], fill=(255, 255, 255))
            d.text((5, 4), m, fill=(0, 0, 0))
            panels.append(im)
        sheet = Image.new('RGB', (sum(p.width for p in panels), max(p.height for p in panels)), 'white')
        x = 0
        for p in panels:
            sheet.paste(p, (x, 0))
            x += p.width
        sheet.save(odir / f'{proj}_{pg["page"]}.jpg', quality=85)
log('overlays written:', odir)
