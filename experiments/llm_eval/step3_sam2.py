"""Step 3: SAM2.1-large turns boxes into masks, as ArchaeoVision does.

For each box source (YOLO boxes, Gemma boxes snapped to the ink) and each SAM
setting, writes method  <source>+<sam>:
    sam_zs        zero-shot SAM2, box prompt
    sam_lora      SAM2 + ArchaeoVision's LoRA (best_lora.pt), box prompt
    sam_lora_pt   SAM2 + LoRA, box + centre point (ArchaeoVision's deployed prompt)
"""
import argparse

import numpy as np
import torch
from PIL import Image

from common import (SAM2_CFG, SAM2_CKPT, SAM2_LORA, gold_pages, load_pred, log,
                    mask_to_polys, poly_box, save_pred)

ap = argparse.ArgumentParser()
ap.add_argument('--limit', type=int)
ap.add_argument('--sources', nargs='+', default=['yolo', 'gemma280_snap'])
ap.add_argument('--settings', nargs='+', default=['sam_zs', 'sam_lora', 'sam_lora_pt'])
ap.add_argument('--projects', nargs='+')
args = ap.parse_args()


def apply_lora(model, path, alpha=32.0):
    """Same merge as ArchaeoVision utils._apply_lora_weights."""
    ck = torch.load(str(path), map_location='cpu', weights_only=True)
    pairs = {}
    for k, t in ck.items():
        for suf, key in (('.lora_A', 'A'), ('.lora_B', 'B')):
            if k.endswith(suf):
                pairs.setdefault(k[:-len(suf)], {})[key] = t
    n = 0
    for path_, m in pairs.items():
        mod = model
        try:
            for part in path_.split('.'):
                mod = getattr(mod, part)
        except AttributeError:
            continue
        A = m['A'].to(mod.weight.dtype).to(mod.weight.device)
        B = m['B'].to(mod.weight.dtype).to(mod.weight.device)
        mod.weight.data += (alpha / A.shape[0]) * (B @ A)
        n += 1
    log(f'LoRA merged {n}/{len(pairs)} modules')


def predictor(lora):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    m = build_sam2(SAM2_CFG, str(SAM2_CKPT), device=torch.device('cuda'))
    if lora:
        apply_lora(m, SAM2_LORA)
    return SAM2ImagePredictor(m)


pages = gold_pages(args.limit, projects=args.projects)
settings = [s for s in [('sam_zs', False, False), ('sam_lora', True, False), ('sam_lora_pt', True, True)]
            if s[0] in args.settings]
for name, lora, point in settings:
    jobs = [(pg, s) for pg in pages for s in args.sources
            if load_pred(s, pg['project'], pg['page'])
            and not load_pred(f'{s}+{name}', pg['project'], pg['page'])]
    if not jobs:
        log(f'{name}: nothing to do')
        continue
    pred = predictor(lora)
    log(f'{name}: {len(jobs)} page x source jobs')
    current = None
    for k, (pg, src) in enumerate(jobs, 1):
        if current != pg['image']:
            img = np.array(Image.open(pg['image']).convert('RGB'))
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                pred.set_image(img)
            current = pg['image']
        out = []
        for inst in load_pred(src, pg['project'], pg['page'])['instances']:
            x1, y1, x2, y2 = inst['box']
            kw = dict(box=np.array([x1, y1, x2, y2]), multimask_output=False)
            if point:
                kw.update(point_coords=np.array([[(x1 + x2) / 2, (y1 + y2) / 2]]),
                          point_labels=np.array([1]))
            try:
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    masks, scores, _ = pred.predict(**kw)
                polys = mask_to_polys(masks[0] > 0)
            except Exception as e:
                log(f'{name} {pg["page"]}: {e}')
                polys = []
            if not polys:            # SAM gave nothing: keep the prompt box's own polygon
                polys = inst['polys']
            out.append({'polys': polys, 'box': poly_box(polys), 'fields': inst.get('fields', {})})
        save_pred(f'{src}+{name}', pg['project'], pg['page'], out)
        if k % 50 == 0:
            log(f'{name} {k}/{len(jobs)}')
    del pred
    torch.cuda.empty_cache()
log('SAM2 done')
