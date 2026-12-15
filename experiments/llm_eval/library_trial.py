"""Muse trial on the library: 20 publications x 5 pages with vessels, copied out of
library_lens/projects into ROOT (the library itself is not touched). Reading: small_pdfs.py read ROOT.
    library_trial.py pick ROOT
"""
import sys, json, csv, random, shutil, collections
from pathlib import Path
L = Path('/mnt/ssd_lavoro/LAB_AI_PC/library_lens'); M = json.load(open('/mnt/ssd_lavoro/LAB_AI_PC/library_md/mode.json'))
root = Path(sys.argv[2]).resolve()
pages = collections.defaultdict(lambda: collections.defaultdict(list))
for r in csv.DictReader(open(L / 'vessels.csv', encoding='utf-8')):
    pages[r['pdf']][r['page']].append(r)
# a publication counts if it has >= 5 pages with vessels, most of them not doubtful; Capestrano already measured
ok = {n: {p: v for p, v in P.items() if sum(not x['doubt'] for x in v) >= 1} for n, P in pages.items() if 'Capestrano' not in n}
ok = {n: P for n, P in ok.items() if len(P) >= 5}
random.seed(12)
pick = random.sample(sorted(n for n in ok if M[n]['mode'] == 'ocr'), 10) + random.sample(sorted(n for n in ok if M[n]['mode'] == 'txt'), 10)
root.mkdir(parents=True, exist_ok=False)
for n in pick:
    src = L / 'projects' / pages[n][next(iter(pages[n]))][0]['project']; dst = root / src.name
    (dst / 'images').mkdir(parents=True); (dst / 'masks').mkdir()
    shutil.copy(src / 'project.json', dst)
    for p in sorted(random.sample(sorted(ok[n]), 5)):
        for f in (src / 'images').glob(p + '.*'): shutil.copy(f, dst / 'images')
        for s in ('_polygons.json', '_detect.json'):
            if (src / 'masks' / (p + s)).exists(): shutil.copy(src / 'masks' / (p + s), dst / 'masks')
    print(M[n]['mode'], M[n]['pages'], n[:90])
