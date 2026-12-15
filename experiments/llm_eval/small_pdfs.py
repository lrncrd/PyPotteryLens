"""Trial on small PDFs: old + new YOLO together outline the vessels, a remote model reads them.

small_pdfs.py detect ROOT PDF...     CPU only: one project per PDF under ROOT
small_pdfs.py read ROOT              OpenRouter (key in ~/.openrouter_key), one thread per project
"""
import os, sys, json, time, base64, io, threading
os.environ['YOLO_OFFLINE'] = 'true'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import lens_core as core
P26 = Path('/mnt/ssd_lavoro/LAB_AI_PC/YOLO_profile/pots_2026')
MODEL = os.environ.get('OR_MODEL', 'meta/muse-ember-1.1:free')
BASE = 'https://openrouter.ai/api/v1'
cmd, root = sys.argv[1], Path(sys.argv[2]).resolve()


def overlap(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return x / max(1, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def detect(pdfs):
    import cv2, numpy as np, torch
    from PIL import Image
    from ultralytics import YOLO
    from utils import write_polygons_sidecar
    torch.set_num_threads(12)
    new, old = YOLO(str(P26 / 'runs/finale_v8x/weights/best.pt')), YOLO(str(P26 / 'in/v8_old.pt'))
    root.mkdir(parents=True, exist_ok=True)
    for pdf in pdfs:
        name = ' '.join(Path(pdf).stem.split()[:3]).replace(',', '')
        pid = core.create_project(name, '', root)['project_id']
        pdir = core.project_dir(pid, root)
        core.ingest_pdf(pdir, pdf)
        tot, pages = 0, 0
        for page in core.page_ids(pdir):
            im = cv2.cvtColor(np.array(Image.open(core.page_image_path(pdir, page)).convert('RGB')), cv2.COLOR_RGB2BGR)
            got = []
            for m, th, z in ((new, .25, 1280), (old, .5, 800)):
                r = m.predict(im, conf=th, imgsz=z, device='cpu', retina_masks=True, verbose=False, max_det=100)[0]
                if r.masks is None:
                    continue
                for xy, b, c in sorted(zip(r.masks.xy, r.boxes.xyxy.tolist(), r.boxes.conf.tolist()), key=lambda t: -t[2]):
                    if len(xy) < 3 or any(overlap(b, g[0]) > .5 for g in got):
                        continue
                    pts = np.array(xy, np.float32).reshape(-1, 1, 2)
                    ap = cv2.approxPolyDP(pts, max(3.5, .004 * cv2.arcLength(pts, True)), True).reshape(-1, 2)
                    if len(ap) >= 3:
                        got.append((b, [[round(float(x), 1), round(float(y), 1)] for x, y in ap]))
            # reading order: rows, then left to right
            h = im.shape[0]
            got.sort(key=lambda g: (round(g[0][1] / (h * .06)), g[0][0]))
            write_polygons_sidecar(pdir / 'masks', page, [g[1] for g in got], expansion_px=20)
            tot += len(got); pages += bool(got)
        print(f'{name}: {len(core.page_ids(pdir))} pages, {pages} with vessels, {tot} vessels', flush=True)


def read():
    import lens_vlm
    key = (Path.home() / '.openrouter_key').read_text().strip()
    log, lock, loc = [], threading.Lock(), threading.local()

    def call(image, prompt, base_url, model, api_key, max_tokens=30000):
        from openai import OpenAI
        buf = io.BytesIO(); image.save(buf, format='PNG')
        url = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
        t = time.time()
        r = OpenAI(base_url=BASE, api_key=key, max_retries=6, timeout=600).chat.completions.create(
            model=MODEL, max_tokens=max_tokens, temperature=0,
            messages=[{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': url}}, {'type': 'text', 'text': prompt}]}],
            extra_body={'reasoning': {'effort': 'medium'}})
        if not getattr(r, 'choices', None):
            raise core.LensError(f'No answer: {getattr(r, "error", None)}')
        u = r.usage
        with lock:
            log.append({'page': loc.page, 's': round(time.time() - t, 1), 'in': u and u.prompt_tokens,
                        'out': u and u.completion_tokens, 'cost': u and getattr(u, 'cost', None), 'finish': r.choices[0].finish_reason})
        text = r.choices[0].message.content or ''
        if not text.strip():
            raise core.LensError(f'Empty answer ({r.choices[0].finish_reason})')
        return text
    lens_vlm.call_vlm = call

    def one(pdir):
        out = {}
        for p in core.page_ids(pdir):
            if not core.get_vessels(pdir, p)['vessels'] or (pdir / 'llm_views' / f'{p}_proposal.json').exists():
                continue
            loc.page, t = p, time.time()
            for k in range(2):
                try:
                    out[p] = lens_vlm.annotate_page(pdir, p, mode='read', backend='openai', base_url=BASE,
                                                    model=MODEL, api_key=key, max_side=1792, grid=False, force=True)
                    break
                except Exception as e:
                    out[p] = {'error': f'{type(e).__name__}: {str(e)[:300]}'}
                    time.sleep(20)
            print(pdir.name[:30], p, f'{time.time() - t:.0f}s', json.dumps({k: v for k, v in out[p].items() if k in ('error', 'proposed_vessels', 'check')}, ensure_ascii=False)[:500], flush=True)
        return pdir.name, out
    (root / 'x').parent.mkdir(exist_ok=True)
    ps = sorted(d for d in root.iterdir() if (d / 'project.json').exists())
    for d in ps:
        (d / core.VIEWS_DIR).mkdir(exist_ok=True)
    with ThreadPoolExecutor(6) as ex:
        res = dict(ex.map(one, ps))
    (root / 'result.json').write_text(json.dumps({'calls': log, 'pages': res}, ensure_ascii=False, indent=1, default=str))
    print('calls', len(log), 'cost', sum(c['cost'] or 0 for c in log))
    print('READ DONE')


detect(sys.argv[3:]) if cmd == 'detect' else read()
