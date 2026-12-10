"""Step 2: Gemma 4 finds the vessels and reads the page (detect mode, the same
prompt as `lens_cli.py vlm --mode detect`). Writes two methods per variant:
    gemma<tokens>_box   the model's rectangles
    gemma<tokens>_snap  rectangles snapped to the ink (lens_core.refine_box)
<tokens> is Gemma 4's image-token budget: 280 (default, ~670x960 px) or 1120
(~4x the pixels).
and keeps the raw answer, page fields and catalogue numbers in the JSON."""
import argparse
import os
import time

import numpy as np
import torch
from PIL import Image

from common import HF_CACHE, gold_pages, load_pred, log, poly_box, save_pred, box_poly

ap = argparse.ArgumentParser()
ap.add_argument('--limit', type=int)
ap.add_argument('--tokens', type=int, default=280, choices=[70, 140, 280, 560, 1120])
ap.add_argument('--quant', type=int, default=8)
ap.add_argument('--model', default='google/gemma-4-12B-it')
ap.add_argument('--wait-hours', type=float, default=3.0,
                help='wait this long for enough free VRAM before falling back to 4-bit')
args = ap.parse_args()
os.environ['LENS_HF_CACHE'] = HF_CACHE
import lens_core as core
import lens_vlm

tag = f'gemma{args.tokens}'
pages = gold_pages(args.limit)
todo = [p for p in pages if not load_pred(f'{tag}_snap', p['project'], p['page'])]
log(f'{tag}: {len(todo)} of {len(pages)} pages to do')
if not todo:
    raise SystemExit(0)

# 8-bit needs ~14 GB: wait for the GPU to be free enough, else go 4-bit
need = 14.5e9 if args.quant == 8 else 9e9
quant = args.quant
deadline = time.time() + args.wait_hours * 3600
while torch.cuda.mem_get_info()[0] < need:
    if time.time() > deadline:
        log(f'still only {torch.cuda.mem_get_info()[0]/1e9:.1f} GB free: falling back to 4-bit')
        quant = 4
        break
    log(f'waiting for VRAM ({torch.cuda.mem_get_info()[0]/1e9:.1f} GB free, need {need/1e9:.1f})')
    time.sleep(300)

prompt = lens_vlm.build_prompt('detect', box_order='yxyx', grid=False)
for k, pg in enumerate(todo, 1):
    t = time.time()
    W, H = pg['width'], pg['height']
    img = Image.open(pg['image']).convert('RGB')
    gray = np.array(img.convert('L'))
    view = img.copy()
    view.thumbnail((2048, 2048), Image.LANCZOS)   # the processor fits it to the token budget
    extra = {'quant': quant, 'model': args.model, 'tokens': args.tokens}
    raw = ''
    try:
        raw = lens_vlm.call_local(view, prompt, args.model, quant=quant,
                                   max_soft_tokens=args.tokens)
        ann, warnings = lens_vlm.sanitize(lens_vlm.parse_json(raw), 0, box_order='yxyx')
        extra.update(raw=raw, page_fields=ann.get('page_fields', {}), warnings=warnings)
    except Exception as e:
        log(f'{tag} {pg["project"]}/{pg["page"]}: {type(e).__name__}: {str(e)[:200]}')
        if isinstance(e, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
            continue          # not saved: the second pass of the chain retries it
        ann = {'vessels': []}
        extra.update(error=f'{type(e).__name__}: {e}', raw=raw)
    boxes, snaps = [], []
    for v in ann['vessels']:
        b = core._to_px(v['box'], W, H)
        fields = {k2: v2 for k2, v2 in v.items() if k2 != 'box'}
        boxes.append({'polys': [box_poly(b)], 'box': b, 'fields': fields})
        poly, found = core.refine_box(gray, b)
        snaps.append({'polys': [poly], 'box': poly_box([poly]), 'fields': fields,
                      'snap_found_ink': found, 'gemma_box': b})
    extra['seconds'] = round(time.time() - t, 1)
    save_pred(f'{tag}_box', pg['project'], pg['page'], boxes, **extra)
    save_pred(f'{tag}_snap', pg['project'], pg['page'], snaps, **extra)
    log(f'{tag} {k}/{len(todo)} {pg["project"]}/{pg["page"]}: {len(boxes)} vessels, {extra["seconds"]}s')
log(f'{tag} done')
