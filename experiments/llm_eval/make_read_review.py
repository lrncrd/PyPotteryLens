"""What Gemma read in read mode (step 5b page checks), for a person to look at.

Writes out/read_review/
  read_fields.csv   one row per vessel: page data + vessel fields + page check
  index.html        each page with YOLO's numbered outlines next to what was read
  img/<page>.jpg    the outlined pages
"""
import csv
import html
import json
import sys
from pathlib import Path

from PIL import Image

from common import OUT, gold_pages

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import lens_vlm  # noqa: E402

R = OUT / 'read_review'
(R / 'img').mkdir(parents=True, exist_ok=True)
recs = json.loads((OUT / 'checks' / 'candidates.json').read_text())
pages = {p['page']: p for p in gold_pages(projects=sorted({r['project'] for r in recs}))}
FIELDS = list(lens_vlm.DEFAULT_FIELDS)

rows, sections = [], []
for f in sorted((OUT / 'checks' / 'pagecheck').glob('*.json')):
    d = json.loads(f.read_text())
    page = d['page']
    pg = pages[page]
    parsed = d.get('parsed') or {}
    pf = parsed.get('page_fields') or {}
    by_id = {v.get('id'): v for v in parsed.get('vessels') or [] if isinstance(v, dict)}
    chk = d['check']
    chk_txt = '; '.join(f'{k}: {", ".join(map(str, v))}' for k, v in chk.items() if k != 'flag' and v)
    acc = sorted([r for r in recs if r['page'] == page and r['band'] == 'accepted'],
                 key=lambda r: (r['box'][1], r['box'][0]))   # same order as step 5b
    img = lens_vlm.render_outlined(Image.open(pg['image']), [r['polys'][0] for r in acc], max_side=1100)
    img.save(R / 'img' / f'{page}.jpg', quality=82)
    trs = []
    for i in range(d['n']):
        v = {**pf, **{k: x for k, x in by_id.get(i, {}).items() if k != 'id'}}
        rows.append({'project': pg['project'], 'page_image': page, 'id': i,
                     **{k: v.get(k) for k in FIELDS}, 'check': chk_txt})
        trs.append('<tr><td>{}</td>{}</tr>'.format(
            i, ''.join(f'<td>{html.escape(str(v.get(k) or ""))}</td>' for k in FIELDS)))
    head = ''.join(f'<th>{k}</th>' for k in FIELDS)
    flag = f'<p class="flag">⚑ {html.escape(chk_txt)}</p>' if chk['flag'] else ''
    sections.append(f'''<section id="{page}"><h2>{page} <small>{pg["project"]}</small></h2>{flag}
<div class="row"><img src="img/{page}.jpg" loading="lazy">
<table><tr><th>id</th>{head}</tr>{"".join(trs) or "<tr><td colspan=9>nessun vaso</td></tr>"}</table></div></section>''')

with open(R / 'read_fields.csv', 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
nflag = sum('⚑' in s for s in sections)
(R / 'index.html').write_text(f'''<!DOCTYPE html><html lang="it"><head><meta charset="utf-8">
<title>Dati letti da Gemma 4 (read mode)</title><style>
body{{font-family:system-ui,sans-serif;margin:24px;color:#222}} h2{{margin:28px 0 6px}} small{{color:#888;font-weight:normal}}
.row{{display:flex;gap:18px;align-items:flex-start}} img{{width:560px;border:1px solid #ccc}}
table{{border-collapse:collapse;font-size:14px}} td,th{{border:1px solid #ddd;padding:3px 8px;text-align:left}}
th{{background:#f3f3f3}} .flag{{color:#b00;margin:4px 0}} nav a{{margin-right:8px}}
</style></head><body><h1>Dati letti da Gemma 4 (read mode)</h1>
<p>{len(sections)} pagine, {len(rows)} vasi. Contorni di YOLO (soglia 0,5) numerati come li ha visti Gemma.
⚑ = pagina segnalata dal controllo ({nflag}). Tabella completa: <code>read_fields.csv</code>.</p>
<nav>{" ".join(f'<a href="#{s.split(chr(34))[1]}">{s.split(chr(34))[1]}</a>' for s in sections)}</nav>
{"".join(sections)}</body></html>''', encoding='utf-8')
print(f'{len(sections)} pages, {len(rows)} vessels, {nflag} flagged ->', R / 'index.html')
