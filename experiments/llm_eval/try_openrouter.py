"""Read-mode trial of a remote model on a few pages, in a throw-away copy of a project.

usage: try_openrouter.py MODEL PROJECT_DIR MASKS_DIR OUT_DIR PAGE... [--effort medium] [--fake]

MASKS_DIR: the outlines to read (e.g. runs/Capestrano/backup_v4/masks, the ones
the field gold was made on). The key comes from $OPENROUTER_API_KEY or
~/.openrouter_key. --fake: no network, a canned answer (to test the plumbing).
"""
import argparse
import base64
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import lens_core as core  # noqa: E402
import lens_vlm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('model')
ap.add_argument('project', type=Path)
ap.add_argument('masks', type=Path)
ap.add_argument('out', type=Path)
ap.add_argument('pages', nargs='+')
ap.add_argument('--effort', default='medium')
ap.add_argument('--fake', action='store_true')
a = ap.parse_args()

BASE = 'https://openrouter.ai/api/v1'
key_file = Path.home() / '.openrouter_key'
key = os.environ.get('OPENROUTER_API_KEY') or (key_file.read_text().strip() if key_file.exists() else '')
if not key and not a.fake:
    sys.exit(f'No key: set OPENROUTER_API_KEY or write it to {key_file}')

copy = a.out / a.project.name
(copy / 'masks').mkdir(parents=True, exist_ok=True)
(copy / 'images').mkdir(exist_ok=True)
(copy / core.VIEWS_DIR).mkdir(exist_ok=True)
shutil.copy(a.project / 'project.json', copy)
for p in a.pages:
    for f in (a.project / 'images').glob(f'{p}.*'):
        shutil.copy(f, copy / 'images')
    for f in a.masks.glob(f'{p}_*'):
        if not f.name.endswith('_vessel_meta.json'):   # nothing Gemma read may leak in
            shutil.copy(f, copy / 'masks')
    (copy / 'masks' / f'{p}_vessel_meta.json').unlink(missing_ok=True)

log, current = [], None


def call(image, prompt, base_url, model, api_key, max_tokens=30000):
    """lens_vlm.call_vlm for a model whose reasoning cannot be switched off."""
    if a.fake:
        return '{"page": {}, "vessels": [{"id": 0, "fields": {"number": "1"}}]}'
    from openai import OpenAI
    buf = io.BytesIO()
    image.save(buf, format='PNG')
    url = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
    t = time.time()
    r = OpenAI(base_url=BASE, api_key=key, max_retries=5, timeout=600).chat.completions.create(
        model=a.model, max_tokens=max_tokens, temperature=0,
        messages=[{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': url}}, {'type': 'text', 'text': prompt}]}],
        extra_body={'reasoning': {'effort': a.effort}})
    if not getattr(r, 'choices', None):
        raise core.LensError(f'No answer: {getattr(r, "error", None)}')
    u = r.usage
    det = u and getattr(u, 'completion_tokens_details', None)
    log.append({'page': current, 'seconds': round(time.time() - t, 1), 'provider': getattr(r, 'provider', None),
                'in': u and u.prompt_tokens, 'out': u and u.completion_tokens,
                'reasoning': det and det.reasoning_tokens, 'cost': u and getattr(u, 'cost', None),
                'finish': r.choices[0].finish_reason})
    print('   call', log[-1], flush=True)
    text = r.choices[0].message.content or ''
    if not text.strip():
        raise core.LensError(f'Empty answer (finish_reason={r.choices[0].finish_reason})')
    return text


lens_vlm.call_vlm = call
res = {}
for p in a.pages:
    t, current = time.time(), p
    try:
        # same view as Gemma gets (1792 px, no grid)
        res[p] = lens_vlm.annotate_page(copy, p, mode='read', backend='openai', base_url=BASE,
                                        model=a.model, api_key=key or 'fake', max_side=1792,
                                        grid=False, force=True)
    except Exception as e:  # one bad page must not stop the others
        res[p] = {'error': f'{type(e).__name__}: {e}'}
    print(p, f'{time.time() - t:.0f}s', json.dumps(
        {k: v for k, v in res[p].items() if k in ('error', 'proposed_vessels', 'check', 'warnings')},
        ensure_ascii=False)[:900], flush=True)
(a.out / 'result.json').write_text(json.dumps({'calls': log, 'pages': res}, ensure_ascii=False, indent=1, default=str))
