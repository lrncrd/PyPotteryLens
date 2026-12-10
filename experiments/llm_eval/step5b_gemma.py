"""Step 5b: Gemma 4 checks, on the detections of step 5a.

  verify     every YOLO detection >= 0.1 (accepted and low band) on its own crop:
             "is the drawing outlined in red pottery?" (lens_checks.verify_pottery)
  pagecheck  every page with YOLO's accepted outlines (>= 0.5) drawn on it, the
             production read-mode prompt: page data + missing / not_pottery / merged

Same model and settings as production: gemma-4-12B-it, 8-bit, image budget 280
tokens for crops (640 px) and 1120 for pages (1792 px). Resumable: what is
already in out/checks/ is skipped.
"""
import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

from PIL import Image

from common import HF_CACHE, OUT, gold_pages, log

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import lens_checks  # noqa: E402
import lens_vlm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--only', choices=['verify', 'pagecheck'])
ap.add_argument('--limit', type=int)
args = ap.parse_args()

C = OUT / 'checks'
recs = json.loads((C / 'candidates.json').read_text())
pages = {p['page']: p for p in gold_pages(projects=sorted({r['project'] for r in recs}))}
call = partial(lens_vlm.call_local, cache_dir=HF_CACHE, quant=8, max_tokens=256)


def load(path):
    return json.loads(path.read_text()) if path.exists() else {}


if args.only in (None, 'verify'):
    out_f = C / 'verify.json'
    done = load(out_f)
    todo = [r for r in recs if r['band'] in ('accepted', 'low') and f"{r['page']}#{r['idx']}" not in done]
    todo = todo[:args.limit] if args.limit else todo
    log(f'verify: {len(todo)} crops to do, {len(done)} done')
    img, cur, t0 = None, None, time.time()
    for k, r in enumerate(todo, 1):
        if r['page'] != cur:
            cur, img = r['page'], Image.open(pages[r['page']]['image']).convert('RGB')
        t = time.time()
        res = lens_checks.verify_pottery(img, r['polys'][0], partial(call, max_soft_tokens=280))
        res['seconds'] = round(time.time() - t, 2)
        done[f"{r['page']}#{r['idx']}"] = res
        if k % 20 == 0 or k == len(todo):
            out_f.write_text(json.dumps(done))
            log(f'verify {k}/{len(todo)}  {(time.time() - t0) / k:.1f} s/crop')

if args.only in (None, 'pagecheck'):
    pc = C / 'pagecheck'
    pc.mkdir(exist_ok=True)
    plist = sorted({r['page'] for r in recs})
    todo = [p for p in plist if not (pc / f'{p}.json').exists()]
    todo = todo[:args.limit] if args.limit else todo
    log(f'pagecheck: {len(todo)} pages to do')
    for k, page in enumerate(todo, 1):
        acc = [r for r in recs if r['page'] == page and r['band'] == 'accepted']
        acc.sort(key=lambda r: (r['box'][1], r['box'][0]))
        img = lens_vlm.render_outlined(Image.open(pages[page]['image']), [r['polys'][0] for r in acc])
        prompt = lens_vlm.build_prompt('read', n_existing=len(acc))
        t = time.time()
        raw = call(img, prompt, max_soft_tokens=1120, max_tokens=2048) if acc else ''
        try:
            parsed = lens_vlm.parse_json(raw) if acc else {}
            err = None
        except Exception as e:
            parsed, err = {}, f'{type(e).__name__}: {e}'
        (pc / f'{page}.json').write_text(json.dumps({
            'page': page, 'idx': [r['idx'] for r in acc], 'n': len(acc),
            'check': lens_vlm.page_check(parsed, len(acc)), 'parsed': parsed, 'error': err,
            'raw': raw, 'seconds': round(time.time() - t, 1)}, ensure_ascii=False))
        if k % 10 == 0 or k == len(todo):
            log(f'pagecheck {k}/{len(todo)}')
log('step5b done')
