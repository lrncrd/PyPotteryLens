"""Step 5c: do the checks stop YOLO's mistakes? Evaluation of step 5a/5b.

Publications: test = CALES, CRUST, PDG (independent of YOLO, gold clean enough);
dev = QF (in YOLO training; used only to choose the axis threshold).
Morano and Monte_Bibele are left out: 40 % and 17 % of their gold disagreements
were gold errors (metal objects as Pot, vessels as other; see diag_yolo.py).

Methods (YOLO detections from step 5a; accepted = conf >= 0.5, low = 0.1-0.5
not lying on an accepted one):
  yolo              accepted (the app's default)
  thr_0.25/thr_0.1  plain lower threshold, for reference
  rescue_axis       accepted + low with a vertical axis (axis >= tau, tau chosen on dev)
  rescue_gemma      accepted + low that Gemma calls pottery on the crop
  rescue_and/or     both / either check
  filter_gemma      accepted minus those Gemma calls not pottery
  filter+rescue_and the two together
and, when step3 has been run on them, the same + SAM2 LoRA (box + point).

Review flags (which pages should a person look at?), on YOLO's errors:
  low       the page has a low-band candidate (deterministic, free)
  gemma     the read-mode page check reports missing / not_pottery / merged
"""
import json
import random
from collections import defaultdict

import numpy as np

from common import OUT, gold_pages, load_pred, log, raster, save_pred

TEST, DEV = ['CALES', 'CRUST', 'PDG'], ['QF']
C = OUT / 'checks'
recs = json.loads((C / 'candidates.json').read_text())
verify = json.loads((C / 'verify.json').read_text())
pcheck = {}
for f in (C / 'pagecheck').glob('*.json'):
    d = json.loads(f.read_text())
    pcheck[d['page']] = d
for r in recs:
    v = verify.get(f"{r['page']}#{r['idx']}", {})
    r['gemma'] = v.get('pottery')
pages = [p for p in gold_pages(projects=TEST + DEV)]
split_of = {p: ('test' if p in TEST else 'dev') for p in TEST + DEV}
by_page = defaultdict(list)
for r in recs:
    by_page[r['page']].append(r)


def select(page, rule):
    return [r for r in by_page[page] if rule(r)]


acc = lambda r: r['band'] == 'accepted'  # noqa: E731
low = lambda r: r['band'] == 'low'       # noqa: E731


def methods(tau):
    return {
        'yolo': acc,
        'thr_0.25': lambda r: r['score'] >= 0.25,
        'thr_0.1': lambda r: True,
        'rescue_axis': lambda r: acc(r) or (low(r) and r['axis'] >= tau),
        'rescue_gemma': lambda r: acc(r) or (low(r) and r['gemma'] is True),
        'rescue_and': lambda r: acc(r) or (low(r) and r['axis'] >= tau and r['gemma'] is True),
        'rescue_or': lambda r: acc(r) or (low(r) and (r['axis'] >= tau or r['gemma'] is True)),
        'filter_gemma': lambda r: acc(r) and r['gemma'] is not False,
        'filter+rescue_and': lambda r: (acc(r) and r['gemma'] is not False)
        or (low(r) and r['axis'] >= tau and r['gemma'] is True),
    }


# ---------------------------------------------------------------- scoring
gcache = {}
for pg in pages:
    W, H = pg['width'], pg['height']
    s = 1000 / max(W, H)
    shape = (int(H * s) + 1, int(W * s) + 1)
    gcache[pg['page']] = (s, shape, [raster(g['polys'], shape, s) for g in pg['gold']
                                     if g['cat'] == 'pot'])


def greedy(M, thr=0.5):
    pairs = sorted(((M[i, j], i, j) for i in range(M.shape[0]) for j in range(M.shape[1])
                    if M[i, j] >= thr), reverse=True)
    ui, uj, out = set(), set(), []
    for v, i, j in pairs:
        if i not in ui and j not in uj:
            ui.add(i); uj.add(j); out.append((i, j, v))
    return out


def score_page(page, insts):
    s, shape, gm = gcache[page]
    pm = [raster(p['polys'], shape, s) for p in insts]
    M = np.zeros((len(pm), len(gm)))
    for i, a in enumerate(pm):
        for j, b in enumerate(gm):
            it = np.logical_and(a, b).sum()
            M[i, j] = it / max(np.logical_or(a, b).sum(), 1)
    tp = len(greedy(M))
    return dict(tp=tp, fp=len(pm) - tp, fn=len(gm) - tp)


def f1(rows):
    tp = sum(r['tp'] for r in rows); fp = sum(r['fp'] for r in rows); fn = sum(r['fn'] for r in rows)
    return dict(tp=tp, fp=fp, fn=fn, P=tp / max(tp + fp, 1), R=tp / max(tp + fn, 1),
                F1=2 * tp / max(2 * tp + fp + fn, 1))


rng = random.Random(0)


def boot_diff(a, b, n=2000):
    idx = list(range(len(a)))
    vals = sorted(f1([a[i] for i in smp])['F1'] - f1([b[i] for i in smp])['F1']
                  for smp in ([rng.choice(idx) for _ in idx] for _ in range(n)))
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def run(rule_by_method, which_pages, save=False):
    res = {}
    for m, rule in rule_by_method.items():
        rows = []
        for pg in which_pages:
            insts = [{'polys': r['polys'], 'box': r['box'], 'score': r['score']}
                     for r in select(pg['page'], rule)]
            if save:
                save_pred(f'chk_{m}', pg['project'], pg['page'], insts)
            rows.append(score_page(pg['page'], insts))
        res[m] = rows
    return res


# ---------------------------------------------------------------- tau on dev only
dev_pages = [p for p in pages if split_of[p['project']] == 'dev']
test_pages = [p for p in pages if split_of[p['project']] == 'test']
grid = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
dev_f1 = {t: f1(run({'a': methods(t)['rescue_axis']}, dev_pages)['a'])['F1'] for t in grid}
tau = max(grid, key=lambda t: (round(dev_f1[t], 6), t))
log(f'tau chosen on dev: {tau}  ({ {t: round(v, 4) for t, v in dev_f1.items()} })')

M = methods(tau)
res = {'test': run(M, test_pages, save=True), 'dev': run(M, dev_pages, save=True)}

# + SAM2 LoRA, where step3 has run
for split, pl in (('test', test_pages), ('dev', dev_pages)):
    for m in list(M):
        name = f'chk_{m}+sam_lora_pt'
        preds = [load_pred(name, p['project'], p['page']) for p in pl]
        if all(preds):
            res[split][f'{m}+sam'] = [score_page(p['page'], d['instances']) for p, d in zip(pl, preds)]


def pct(x):
    return f'{100 * x:.1f}'


L = ['# Controlli contro gli errori di YOLO', '',
     'Test: CALES, CRUST, PDG (indipendenti da YOLO). Sviluppo: QF (nel training di YOLO; serve solo '
     'a scegliere la soglia dell\'asse). Morano e Monte Bibele esclusi: gold troppo rumoroso '
     '(diag_yolo.md). Abbinamento su IoU delle maschere >= 0,5 con i "Pot" del gold; IC 95 % '
     'bootstrap sulle pagine, appaiato con YOLO.', '',
     f'Soglia dell\'asse scelta su QF: **{tau}** (F1 su QF per soglia: '
     + ', '.join(f'{t}: {pct(v)}' for t, v in dev_f1.items()) + ').', '']
for split, pl in (('test', test_pages), ('dev', dev_pages)):
    L += [f'## {split} ({len(pl)} pagine, {sum(r["tp"] + r["fn"] for r in res[split]["yolo"])} vasi)', '',
          '| metodo | P % | R % | F1 % | ΔF1 vs YOLO [IC 95] | TP | FP | FN |', '|---|---|---|---|---|---|---|---|']
    base = res[split]['yolo']
    for m, rows in sorted(res[split].items(), key=lambda kv: -f1(kv[1])['F1']):
        a = f1(rows)
        d = '—' if m == 'yolo' else (
            f"{100 * (a['F1'] - f1(base)['F1']):+.1f} "
            f"[{100 * boot_diff(rows, base)[0]:+.1f}, {100 * boot_diff(rows, base)[1]:+.1f}]")
        L.append(f"| {m} | {pct(a['P'])} | {pct(a['R'])} | {pct(a['F1'])} | {d} | "
                 f"{a['tp']} | {a['fp']} | {a['fn']} |")
    L.append('')

# ---------------------------------------------------------------- Gemma as a verifier
L += ['## Gemma sul ritaglio: quanto sbaglia', '',
      '"vaso" = il rilevamento corrisponde a un Pot del gold.', '',
      '| split | fascia | vasi detti "sì" | vasi detti "no" | non-vasi detti "sì" | non-vasi detti "no" | senza risposta |',
      '|---|---|---|---|---|---|---|']
for split in ('test', 'dev'):
    for band in ('accepted', 'low'):
        rs = [r for r in recs if split_of[r['project']] == split and r['band'] == band]
        c = lambda pot, g: sum(r['gold_pot'] == pot and r['gemma'] is g for r in rs)  # noqa: E731
        L.append(f'| {split} | {band} | {c(True, True)} | {c(True, False)} | {c(False, True)} | '
                 f'{c(False, False)} | {sum(r["gemma"] is None for r in rs)} |')
secs = [v['seconds'] for v in verify.values() if 'seconds' in v]
L += ['', f'Tempo: {np.median(secs):.1f} s per ritaglio (mediana).', '']

# ---------------------------------------------------------------- review flags
L += ['## Quali pagine far rivedere', '',
      'Errori di YOLO (soglia 0,5) secondo il gold. Una bandierina è utile se le pagine segnalate '
      'sono poche e contengono la maggior parte degli errori.', '',
      '| split | bandierina | pagine segnalate | pagine con errori segnalate | vasi mancati su pagine segnalate | FP su pagine segnalate |',
      '|---|---|---|---|---|---|']
for split, pl in (('test', test_pages), ('dev', dev_pages)):
    base = dict(zip([p['page'] for p in pl], res[split]['yolo']))
    flags = {
        'low (deterministica)': lambda p: any(low(r) for r in by_page[p]),
        'gemma: missing': lambda p: bool(pcheck.get(p, {}).get('check', {}).get('missing')),
        'gemma: not_pottery': lambda p: bool(pcheck.get(p, {}).get('check', {}).get('not_pottery')),
        'gemma: merged': lambda p: bool(pcheck.get(p, {}).get('check', {}).get('merged')),
        'gemma: qualsiasi': lambda p: bool(pcheck.get(p, {}).get('check', {}).get('flag')),
        'low o gemma': lambda p: any(low(r) for r in by_page[p])
        or bool(pcheck.get(p, {}).get('check', {}).get('flag')),
    }
    err_pages = [p for p, r in base.items() if r['fp'] + r['fn']]
    fn_tot = sum(r['fn'] for r in base.values()); fp_tot = sum(r['fp'] for r in base.values())
    for name, fl in flags.items():
        fp_ = [p for p in base if fl(p)]
        L.append(f'| {split} | {name} | {len(fp_)}/{len(base)} | '
                 f'{sum(p in fp_ for p in err_pages)}/{len(err_pages)} | '
                 f'{sum(base[p]["fn"] for p in fp_)}/{fn_tot} | {sum(base[p]["fp"] for p in fp_)}/{fp_tot} |')
    L.append('')
ps = [d['seconds'] for d in pcheck.values()]
errs = sum(1 for d in pcheck.values() if d.get('error'))
L += [f'Controllo di pagina: {len(pcheck)} pagine, {np.median(ps):.0f} s per pagina (mediana), '
      f'{errs} risposte non valide.', '']
(OUT / 'results' / 'checks.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
print('\n'.join(L))
