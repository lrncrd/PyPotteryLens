"""Replay the locate pass from saved answers (no VLM call): the filters of
lens_checks.accept_new_drawing and the SAM2 redraw with the shrink guard, on
the outlines of the original project. Draws the result; writes nothing to
either project.

usage: replay_locate.py ORIG_PROJECT RUN_PROJECT OUT_DIR PAGE...
RUN_PROJECT holds llm_views/<page>_proposal.json with raw.locate.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import lens_core as core  # noqa: E402
import lens_vlm  # noqa: E402

orig, run, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
import lens_sam  # noqa: E402
for p in sys.argv[4:]:
    page = f'Capestrano_page_{p}'
    prop = json.loads((run / core.VIEWS_DIR / f'{page}_proposal.json').read_text())
    raw = (prop.get('raw') or {}).get('locate')
    if not raw:
        continue
    polys = core._polygons(orig, page)[0]
    img = Image.open(core.page_image_path(orig, page))
    gray = np.array(img.convert('L'))
    acc, rej, _ = lens_vlm.locate_missing(None, [], lambda im, q: raw, 'yxyx', gray, polys)
    ink = [a['poly'] for a in acc]
    sam, _ = lens_sam.refine_page(img, ink) if ink else ([], 0)
    final = [s if core._area(s) >= 0.7 * core._area(i) else i for s, i in zip(sam, ink)]
    vis = img.convert('RGB')
    d = ImageDraw.Draw(vis)
    for q in polys:
        d.polygon([tuple(x) for x in q], outline=(0, 90, 255), width=6)
    for a, q, s in zip(acc, final, sam):
        d.polygon([tuple(x) for x in q], outline=(0, 170, 0), width=9)
        x, y = np.asarray(q).min(0)
        d.text((x, y - 45), f"{a['label']}{' (ink)' if q is not s else ''}", fill=(0, 130, 0),
               font=core._font(40))
    for r in rej:
        if 'box_px' in r:
            d.rectangle(r['box_px'], outline=(220, 0, 0), width=6)
            d.text((r['box_px'][0], r['box_px'][3] + 4), f"{r['label']}: {r['reason'][:20]}",
                   fill=(200, 0, 0), font=core._font(36))
    vis.thumbnail((1100, 1100))
    vis.save(out / f'{p}.png')
    print(p, 'accepted', [a['label'] for a in acc], 'ink kept', [a['label'] for a, q, s in zip(acc, final, sam) if q is not s],
          'refused', [(r.get('label'), r['reason'][:25]) for r in rej])
