"""Message Batches for library_batch.py (run with a Python that has the anthropic SDK).
    anthropic_batch.py run STATE [MODEL]   submit STATE/pending in batches, wait, put the answers in STATE/batch_cache.json

The pending questions are cut into batches of at most MAX_MB of request data (the API takes 256 MB) and
MAX_N requests; up to IN_FLIGHT batches wait at Anthropic at once. Every batch sent is written to
STATE/batches.json with its custom ids before anything else, so a run that is stopped and started again
fetches the batches already sent instead of sending their questions twice. While library_batch.py is still
collecting (STATE/collecting_* exists) new questions are picked up as they come, and only full batches go.
"""
import sys, json, time, base64
from pathlib import Path
import anthropic
MAX_MB, MAX_N, IN_FLIGHT = 150, 5000, 8
root = Path(sys.argv[2]).resolve(); model = sys.argv[3] if len(sys.argv) > 3 else 'claude-haiku-5-5'
pend = root / 'pending'; cache_f = root / 'batch_cache.json'; sent_f = root / 'batches.json'
c = anthropic.Anthropic(api_key=(Path.home() / '.anthropic_key').read_text().strip(), max_retries=8)
cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
sent = json.loads(sent_f.read_text()) if sent_f.exists() else {}   # batch id -> {ids, done}
fails_f = root / 'failed_requests.json'; fails = json.loads(fails_f.read_text()) if fails_f.exists() else {}
tot = {'in': 0, 'out': 0, 'bad': 0, 'stop': 0}


def save(path, obj):
    t = path.with_suffix('.tmp'); t.write_text(json.dumps(obj, ensure_ascii=False)); t.replace(path)


def log(*a):
    line = ' '.join(map(str, a)); print(time.strftime('%F %T'), line, flush=True)
    (root / 'batches.log').open('a').write(f'{time.strftime("%F %T")} {line}\n')


def request(stem):
    m = json.loads((pend / f'{stem}.json').read_text()); img = next(pend.glob(stem + '.*[!n]'))  # .png/.jpeg
    return {'custom_id': stem, 'params': {'model': model, 'max_tokens': 16000, 'messages': [{'role': 'user', 'content': [
        {'type': 'image', 'source': {'type': 'base64', 'media_type': m['media_type'],
                                     'data': base64.b64encode(img.read_bytes()).decode()}},
        {'type': 'text', 'text': m['prompt']}]}]}}


def collect(bid):
    for r in c.messages.batches.results(bid):
        if r.result.type == 'succeeded':
            msg = r.result.message; tot['in'] += msg.usage.input_tokens; tot['out'] += msg.usage.output_tokens
            if msg.stop_reason not in ('end_turn', 'stop_sequence'):
                tot['stop'] += 1; log('stop', r.custom_id, msg.stop_reason)
            cache[r.custom_id] = ''.join(x.text for x in msg.content if x.type == 'text')
        else:
            tot['bad'] += 1; log('FAILED', r.custom_id, r.result.type, str(getattr(r.result, 'error', ''))[:300])
            fails[r.custom_id] = fails.get(r.custom_id, 0) + 1
    save(cache_f, cache); save(fails_f, fails)                       # answers first, then the pending files go
    for cid in sent[bid]['ids']:
        if cid in cache:
            for f in pend.glob(cid + '.*'): f.unlink()
    sent[bid]['done'] = True; save(sent_f, sent)


def scan():
    """pending questions not answered and not in a batch that is still open"""
    busy = {i for b in sent.values() if not b['done'] for i in b['ids']}
    return [f.stem for f in sorted(pend.glob('*.json')) if f.stem not in cache and f.stem not in busy
            and fails.get(f.stem, 0) < 3]   # a question that failed 3 times is left for later


def est(stem):   # request size without reading the image: base64 is 4/3 of it
    return sum(f.stat().st_size for f in pend.glob(stem + '.*')) * 1.37 + 2000


collecting = lambda: any(root.glob('collecting_*'))
todo = scan(); log('pending', len(todo), 'answers in cache', len(cache), 'collecting', collecting())
while todo or collecting() or any(not b['done'] for b in sent.values()):
    open_ = [bid for bid, b in sent.items() if not b['done']]
    for bid in open_:
        b = c.messages.batches.retrieve(bid)
        if b.processing_status == 'ended':
            log('ended', bid, b.request_counts); collect(bid)
    open_ = [bid for bid, b in sent.items() if not b['done']]
    todo = scan(); still = collecting()
    while todo and len(open_) < IN_FLIGHT and (not still or sum(map(est, todo[:400])) > 0.9 * MAX_MB * 1e6):
        reqs, size = [], 0
        while todo and len(reqs) < MAX_N:
            r = request(todo[0]); n = len(json.dumps(r))
            if reqs and size + n > MAX_MB * 1e6: break
            reqs.append(r); size += n; todo.pop(0)
        try:
            b = c.messages.batches.create(requests=reqs)
        except anthropic.RateLimitError as e:
            todo = [r['custom_id'] for r in reqs] + todo; log('rate limit, waiting:', str(e)[:200]); break
        sent[b.id] = {'ids': [r['custom_id'] for r in reqs], 'done': False}; save(sent_f, sent)
        open_.append(b.id); log('sent', b.id, len(reqs), 'requests', round(size / 1e6), 'MB;', len(todo), 'left')
    time.sleep(60)
log('ALL ANSWERED: answers', len(cache), 'failed', tot['bad'], 'not finished', tot['stop'], 'tokens in', tot['in'],
    'out', tot['out'], 'cost at batch price $', round(tot['in'] * .05e-6 + tot['out'] * .25e-6, 3))
