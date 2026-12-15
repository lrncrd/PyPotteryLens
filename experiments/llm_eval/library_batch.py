"""Read mode through a batch API: annotate_page runs with call_vlm answered from a cache.
    library_batch.py collect ROOT [STATE [VESSELS_CSV]]   run every page; each question with no cached answer is written to ROOT/pending/
                                    (dry run: apply=False). Run, submit, fetch, repeat until nothing is pending.
    library_batch.py final ROOT     last run with every answer cached: writes fields and the recovered outlines
Answers: STATE/batch_cache.json {key: text} (STATE defaults to ROOT); the batch itself: anthropic_batch.py
(another env, has the SDK). With VESSELS_CSV (library_big.py's vessels.csv), pages whose vessels are all
doubtful (doubt column not empty) are skipped. SHARD=i/n in the environment: only every n-th project from
the i-th (several processes side by side); while collecting, STATE/collecting_i exists, so anthropic_batch.py
keeps waiting for more questions.
"""
import os, sys, json, io, hashlib
os.environ['YOLO_OFFLINE'] = 'true'
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import lens_core as core, lens_vlm
cmd, root = sys.argv[1], Path(sys.argv[2]).resolve()
state = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else root; state.mkdir(exist_ok=True)
keep = None
if len(sys.argv) > 4:
    import csv
    keep = {(r['project'], r['page']) for r in csv.DictReader(open(sys.argv[4], encoding='utf-8')) if not r['doubt']}
cache_f = state / 'batch_cache.json'; cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
pend = state / 'pending'; pend.mkdir(exist_ok=True)
DUMMY = '{"vessels": []}'
miss = []

def encode(image):
    b = io.BytesIO(); image.save(b, format='PNG'); d, t = b.getvalue(), 'image/png'
    if len(d) > 3_500_000:
        b = io.BytesIO(); image.convert('RGB').save(b, format='JPEG', quality=90); d, t = b.getvalue(), 'image/jpeg'
    return d, t

def call(image, prompt, base_url, model, api_key, max_tokens=4096):
    d, t = encode(image); k = hashlib.sha1(d + prompt.encode()).hexdigest()
    if k in cache: return cache[k]
    if cmd == 'final': raise core.LensError(f'no cached answer {k}')
    if not (pend / f'{k}.json').exists():   # image first, then the .json (atomic): the submitter reads .json files
        (pend / f'{k}.{t.split("/")[1]}').write_bytes(d)
        tmp = pend / f'{k}.tmp'; tmp.write_text(json.dumps({'prompt': prompt, 'media_type': t, 'page': cur[0]}, ensure_ascii=False))
        tmp.replace(pend / f'{k}.json')
    miss.append(k); return DUMMY
lens_vlm.call_vlm = call
cur = [None]; out = {}
si, sn = map(int, os.environ.get('SHARD', '0/1').split('/'))
flag = state / f'collecting_{si}'
if cmd == 'collect': flag.touch()
projects = sorted(d for d in root.iterdir() if (d / 'project.json').exists())[si::sn]
for pdir in projects:
    (pdir / core.VIEWS_DIR).mkdir(exist_ok=True)
    for p in core.page_ids(pdir):
        if keep is not None and (pdir.name, p) not in keep: continue
        if not core.get_vessels(pdir, p)['vessels']: continue
        cur[0] = p
        if len(out) % 500 == 0: print(cmd, len(out), 'pages', pdir.name[:50], flush=True)
        try:
            r = lens_vlm.annotate_page(pdir, p, mode='read', backend='openai', base_url='batch', model='claude-haiku-5-5',
                                       api_key='x', max_side=1792, grid=False, force=True, apply=(cmd == 'final'),
                                       cell_context=os.environ.get('CELL_CONTEXT', 'fill'))
            out[p] = {k: r.get(k) for k in ('proposed_vessels', 'check', 'added_ids')}
        except Exception as e:
            out[p] = {'error': f'{type(e).__name__}: {str(e)[:300]}'}; print('ERR', p, out[p]['error'], flush=True)
flag.unlink(missing_ok=True)
print(cmd, 'pages', len(out), 'questions without answer', len(set(miss)), 'pending files', len(list(pend.glob('*.json'))))
if cmd == 'final': (state / f'result_{si}.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
