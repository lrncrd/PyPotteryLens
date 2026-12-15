"""Dry run of the locate pass (lens_vlm.locate_missing) on pages whose read-mode
check listed drawings without an outline. Nothing is written to the project.

usage: try_locate.py PROJECT_DIR OUT_DIR PAGE...
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import lens_core as core  # noqa: E402
import lens_vlm  # noqa: E402

pdir, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
summary = {}
for page in sys.argv[3:]:
    page = page if page.startswith(pdir.name.split('_')[0]) else f'{pdir.name.split("_")[0]}_page_{page}'
    prop = json.loads((pdir / core.VIEWS_DIR / f'{page}_proposal.json').read_text())
    missing = (prop.get('check') or {}).get('missing') or []
    if not missing:
        continue
    view = core.render_page(pdir, page, max_side=1792, grid=False, overlay=True,
                            out=out / f'{page}_view.png')
    image = Image.open(view['image']).convert('RGB')
    page_img = Image.open(core.page_image_path(pdir, page)).convert('L')
    polys = core._polygons(pdir, page)[0]
    t = time.time()
    acc, rej, raw = lens_vlm.locate_missing(
        image, missing,
        lambda im, p: lens_vlm.call_local(im, p, max_soft_tokens=1120),
        'yxyx', np.array(page_img), polys)
    dt = time.time() - t
    vis = page_img.convert('RGB')
    d = ImageDraw.Draw(vis)
    for p in polys:
        d.polygon([tuple(x) for x in p], outline=(0, 90, 255), width=4)
    for a in acc:
        d.polygon([tuple(x) for x in a['poly']], outline=(0, 170, 0), width=8)
        x, y = np.asarray(a['poly']).min(0)
        d.text((x, y - 40), f"{a['label']} {a['fields']}", fill=(0, 130, 0), font=core._font(34))
    for r in rej:
        if 'box_px' in r:
            d.rectangle(r['box_px'], outline=(220, 0, 0), width=6)
            d.text((r['box_px'][0], r['box_px'][3] + 4), f"{r['label']}: {r['reason']}",
                   fill=(200, 0, 0), font=core._font(34))
    vis.thumbnail((1400, 1400))
    vis.save(out / f'{page}_locate.png')
    summary[page] = {'missing': missing, 'accepted': [(a['label'], a['fields']) for a in acc],
                     'rejected': rej, 'seconds': round(dt), 'raw': raw}
    print(page, f'{dt:.0f}s', 'missing', len(missing), 'accepted', len(acc), 'rejected',
          [(r.get('label'), r['reason']) for r in rej], flush=True)
(out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))
