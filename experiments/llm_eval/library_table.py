"""The cards of the whole library as two tables, from what library_batch.py final wrote.
    library_table.py LIBRARY_DIR
LIBRARY_DIR/projects/*/llm_views/*_proposal.json (fields, check), masks/*_polygons.json (outlines),
LIBRARY_DIR/vessels.csv (project -> pdf). Writes in LIBRARY_DIR:
  schede_vasi.csv            one row per vessel
  pagine_da_controllare.csv  one row per page the check flagged
"""
import csv, json, re, sys
from pathlib import Path

L = Path(sys.argv[1])
pdf_of = {}
with open(L / 'vessels.csv', newline='') as f:
    for r in csv.DictReader(f):
        pdf_of.setdefault(r['project'], r['pdf'])
FIELDS = ('page', 'plate', 'figure', 'number', 'context', 'group', 'type', 'scale')


def ids(xs):
    """ids from the check's lists (ints, or strings like "3" / "3: reason")"""
    out = set()
    for x in xs or []:
        m = re.match(r'\s*(\d+)\b', str(x))
        if m: out.add(int(m.group(1)))
    return out


V = open(L / 'schede_vasi.csv', 'w', newline='')
P = open(L / 'pagine_da_controllare.csv', 'w', newline='')
wv = csv.writer(V); wp = csv.writer(P)
wv.writerow(['pdf', 'project', 'page_id', 'pdf_page', 'vessel_id', 'printed_page', 'plate', 'figure', 'number',
             'context', 'group', 'type', 'scale', 'recovered', 'not_pottery', 'merged', 'x0', 'y0', 'x1', 'y1'])
wp.writerow(['pdf', 'project', 'page_id', 'pdf_page', 'printed_page', 'missing', 'not_pottery', 'merged',
             'recovered', 'refused', 'check'])
nv = npg = 0
for f in sorted((L / 'projects').glob('*/llm_views/*_proposal.json')):
    proj = f.parents[1].name; page = f.name[:-len('_proposal.json')]
    d = json.loads(f.read_text()); a = d['annotation']; ch = d.get('check') or {}
    pf = a.get('page_fields') or {}; fb = a.get('fields_by_id') or {}
    polys = json.loads((f.parents[1] / 'masks' / f'{page}_polygons.json').read_text())['polygons']
    m = re.search(r'_page_(\d+)$', page); pdf_page = int(m.group(1)) + 1 if m else ''   # page ids count from 0
    n_rec = len(ch.get('recovered') or []); first_rec = len(polys) - n_rec
    notp, merged = ids(ch.get('not_pottery')), ids(ch.get('merged'))
    pdf = pdf_of.get(proj, '')
    for i, poly in enumerate(polys):
        v = fb.get(str(i), {})
        g = lambda k: v.get(k) or pf.get(k) or ''
        xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
        wv.writerow([pdf, proj, page, pdf_page, i, g('page'), g('plate'), g('figure'), v.get('number') or '',
                     v.get('context') or '', g('group'), g('type'), g('scale'),
                     int(i >= first_rec), int(i in notp), int(i in merged),
                     round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys))])
        nv += 1
    if ch.get('flag'):
        wp.writerow([pdf, proj, page, pdf_page, pf.get('page') or '', ' | '.join(map(str, ch.get('missing') or [])),
                     ' | '.join(map(str, ch.get('not_pottery') or [])), ' | '.join(map(str, ch.get('merged') or [])),
                     n_rec, len(ch.get('refused') or []), pf.get('check') or ''])
        npg += 1
V.close(); P.close()
print('vessels', nv, 'pages to check', npg)
