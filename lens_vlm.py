"""Vision-LLM backend: a multimodal model finds the vessels on a page and reads
their data, and lens_core writes the result as polygons + metadata.

Two backends:
  local   a Hugging Face vision model loaded in this process with transformers
          (default google/gemma-4-12B-it, 4-bit, about 8 GB of VRAM). Weights are
          looked up in $LENS_HF_CACHE (or the usual Hugging Face cache).
  openai  any OpenAI-compatible chat endpoint with image input: OpenRouter, a
          vLLM / llama.cpp server, Anthropic's OpenAI-compatible endpoint.
          Configure with arguments or LENS_VLM_BASE_URL, LENS_VLM_MODEL and
          LENS_VLM_API_KEY (OPENROUTER_API_KEY is also read).

Three modes:
  detect  the model sees the bare page and returns a box per vessel
  review  the model sees the vessels already there (YOLO or earlier passes),
          numbered, and keeps, drops or adds vessels
  read    the model sees the vessels already there and only reads the page
          data and each vessel's fields; the segmentation is never changed.
          This is the recommended mode: YOLO segments, the LLM reads.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw

import lens_core as core

DEFAULT_FIELDS = {
    'page': 'page number printed on the publication page (same for all drawings)',
    'plate': 'plate/table identifier, e.g. "Tav. III", "Pl. 12" (same for all drawings)',
    'figure': 'figure identifier, e.g. "Fig. 3", "Abb. 5"',
    'number': 'catalogue number printed next to or inside THIS drawing, e.g. "1", "14", "2a"',
    'group': 'letter or label of the panel/group THIS drawing belongs to, e.g. "A", "B"',
    'context': 'find context of THIS drawing as given by the caption (tomb, layer, US, '
               'site), e.g. "tomba 2"',
    'scale': 'drawing scale of THIS drawing from the caption or a scale note, e.g. "1:3"',
}

_COMMON = """This is a page from an archaeological publication. The image has a light-blue grid
whose labels are page coordinates from 0 to 1000 (x to the right, y downwards); use
those units for every box, as {box_desc}.

A vessel is ONE pottery drawing: profile, section and any views of the same object
drawn together. Draw each box tight around the drawing itself; leave out scale bars,
captions, page headers and isolated numbers. A drawing nested inside another one
is a separate vessel with its own box. {other}
A page with no pottery drawings has "vessels": [].

For each vessel also read these fields (null when absent):
{fields}
Fields that are the same for every drawing on the page go once in "page_fields".
"""

_DETECT = """{common}
Return ONLY a JSON object, ordered as the catalogue numbers run:
{{"page_fields": {{"page": "45", "plate": "Tav. III"}},
 "vessels": [{{"box": {box_example}, "figure": "Fig. 5", "number": "1"}}, ...]}}
"""

_REVIEW = """{common}
An automatic detector already outlined {n} vessels, drawn as coloured shapes with a
white number on a coloured tag (these tags are software labels, NOT catalogue numbers).
Check them: keep correct ones by their id, drop wrong ones (text, scale bars, two
vessels merged into one shape, half a vessel) by leaving them out, and add every
missing vessel, or the parts of a wrongly merged one, with a new box.

Return ONLY a JSON object listing ALL vessels the page should have, ordered as the
catalogue numbers run:
{{"page_fields": {{"page": "45", "plate": "Tav. III"}},
 "vessels": [{{"id": 0, "number": "1"}}, {{"box": {box_example}, "number": "2"}}, ...]}}
Each vessel has either "id" (an existing outline you keep) or "box" (a new one).
"""

_READ = """This is a page from an archaeological publication. An automatic detector has
already outlined {n} pottery drawings, each drawn as a coloured shape with a white
number on a coloured tag (ids 0 to {last}). These tags are software labels, NOT
catalogue numbers. Do not add, remove or move any drawing: only read the text.

For each outlined drawing read these fields (null when absent or unreadable):
{fields}
Fields that are the same for every drawing on the page go once in "page_fields".
Copy text exactly as printed; do not guess numbers you cannot read.

Then check the outlines against the page:
- "missing": catalogue numbers (or short descriptions) of pottery drawings that have
  NO outline; [] if every pottery drawing is outlined
- "not_pottery": ids of outlines that are not a pottery drawing (metal objects,
  text, scale bars, plans); []
- "merged": ids of outlines that contain more than one pottery drawing; []

Return ONLY a JSON object with one entry per id:
{{"page_fields": {{"page": "45", "plate": "Tav. III"}},
 "vessels": [{{"id": 0, "number": "1"}}, {{"id": 1, "number": "2"}}, ...],
 "missing": [], "not_pottery": [], "merged": []}}
"""


def page_check(ann: dict, n_existing: int) -> dict:
    """The read-mode checks as {missing, not_pottery, merged, flag}: flag is True
    when the model reports anything a person should look at."""
    def ids(v):
        out = []
        for x in v if isinstance(v, list) else []:
            try:
                i = int(x.get('id') if isinstance(x, dict) else x)
            except (TypeError, ValueError):
                continue
            if 0 <= i < n_existing and i not in out:
                out.append(i)
        return out
    missing = [str(x) for x in (ann.get('missing') or []) if x not in (None, '')] \
        if isinstance(ann.get('missing'), list) else []
    out = {'missing': missing, 'not_pottery': ids(ann.get('not_pottery')),
           'merged': ids(ann.get('merged'))}
    out['flag'] = bool(out['missing'] or out['not_pottery'] or out['merged'])
    return out


def render_outlined(page: Image.Image, polys, max_side=1792) -> Image.Image:
    """A page with vessel outlines (page-pixel polygons) drawn as read mode shows them."""
    img = page.convert('RGB')
    s = min(1.0, max_side / max(img.size))
    img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)
    draw = ImageDraw.Draw(img, 'RGBA')
    core.draw_outlines(draw, [[(x * s, y * s) for x, y in p] for p in polys], img.width,
                       core._font(max(12, img.width // 70)))
    return img



def to_fields_only(ann: dict, n_existing: int) -> tuple[dict, list]:
    """A read-mode answer as page_fields + fields_by_id: geometry untouched."""
    warnings, by_id = [], {}
    for v in ann.get('vessels', []):
        if 'box' in v:
            warnings.append(f'read mode: box {v["box"]} ignored (geometry is not changed)')
            continue
        fields = {k: x for k, x in v.items() if k != 'id'}
        if fields:
            by_id[str(v['id'])] = fields
    missing = sorted(set(range(n_existing)) - {int(i) for i in by_id})
    if missing:
        warnings.append(f'read mode: no fields for ids {missing}')
    return {'page_fields': ann.get('page_fields', {}), 'fields_by_id': by_id}, warnings


BOX_FORMATS = {
    'xyxy': ('[x1, y1, x2, y2] (left, top, right, bottom)', '[x1, y1, x2, y2]'),
    'yxyx': ('[ymin, xmin, ymax, xmax] (top, left, bottom, right)', '[ymin, xmin, ymax, xmax]'),
}
OTHER_FINDS = {
    False: 'Only pottery counts: metal objects (fibulae, pins, rings, blades), beads, stone\n'
           'tools and other non-ceramic finds are NOT vessels, and neither are separate\n'
           'details of decoration.',
    True: 'Other finds drawn on the page (metal objects, beads, stone tools...) also count,\n'
          'one box each; separate details of decoration do not.',
}
LOCAL_DEFAULT = 'google/gemma-4-12B-it'
_local_models = {}


def call_local(image: Image.Image, prompt: str, model_id=LOCAL_DEFAULT, max_tokens=2048,
               quant=8, cache_dir=None, max_soft_tokens=None) -> str:
    """Run a Hugging Face vision model in this process (loaded once, kept loaded).

    As in ArchaeoVision: the vision tower and lm_head stay out of quantisation
    (a quantised patch embedding turns pixel values into int8 and crashes), and
    everything is pinned to GPU 0 (quantised kernels do not run on CPU).
    ``max_soft_tokens`` is Gemma 4's image-token budget (70, 140, 280 default,
    560, 1120): the image is resized to fit it, so it sets the real resolution."""
    import tempfile
    import torch
    cache_dir = cache_dir or os.environ.get('LENS_HF_CACHE')
    key = (model_id, quant, cache_dir)
    if key not in _local_models:
        import transformers
        from transformers import AutoProcessor, BitsAndBytesConfig
        skip = ['model.embed_vision', 'model.vision_tower', 'lm_head']
        qcfg = None
        quant = None if quant in (16, None) else quant
        if quant == 8:
            qcfg = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)
        elif quant == 4:
            qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                      bnb_4bit_use_double_quant=True,
                                      bnb_4bit_compute_dtype=torch.bfloat16,
                                      llm_int8_skip_modules=skip)
        print(f'[vlm] loading {model_id} ({quant or 16}-bit)...', file=sys.stderr)
        proc = AutoProcessor.from_pretrained(model_id, cache_dir=cache_dir)
        last = None
        for cls in ('AutoModelForMultimodalLM', 'AutoModelForImageTextToText'):
            if not hasattr(transformers, cls):
                continue
            try:
                model = getattr(transformers, cls).from_pretrained(
                    model_id, cache_dir=cache_dir, quantization_config=qcfg,
                    dtype=torch.bfloat16,
                    device_map={'': 0} if torch.cuda.is_available() else 'cpu')
                break
            except (ValueError, KeyError) as e:  # architecture not mapped to this class
                last = e
        else:
            raise core.LensError(f'Cannot load {model_id}: {last}')
        model.eval()
        _local_models[key] = (model, proc)
    model, proc = _local_models[key]
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
        image.save(tmp.name)
    try:
        messages = [{'role': 'user', 'content': [{'type': 'image', 'url': tmp.name},
                                                 {'type': 'text', 'text': prompt}]}]
        inputs = build_inputs(proc, messages, image, max_soft_tokens).to(model.device)
        for k, v in list(inputs.items()):
            if torch.is_tensor(v) and v.dtype in (torch.uint8, torch.int8) \
                    and 'ids' not in k and 'mask' not in k:
                inputs[k] = v.to(torch.bfloat16)
        n_in = inputs['input_ids'].shape[-1]
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        raw = proc.decode(out[0][n_in:], skip_special_tokens=False)
    finally:
        os.unlink(tmp.name)
    try:
        parsed = proc.parse_response(raw)
        if isinstance(parsed, dict) and parsed.get('content'):
            return parsed['content']
    except Exception:
        pass
    return proc.decode(out[0][n_in:], skip_special_tokens=True)


def build_inputs(proc, messages, image, max_soft_tokens=None):
    if not max_soft_tokens:
        return proc.apply_chat_template(messages, tokenize=True, return_dict=True,
                                        return_tensors='pt', add_generation_prompt=True,
                                        enable_thinking=False)
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
    return proc(text=text, images=[image], return_tensors='pt',
                images_kwargs={'max_soft_tokens': max_soft_tokens})


def unload_local():
    _local_models.clear()
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _config(base_url=None, model=None, api_key=None):
    base_url = base_url or os.environ.get('LENS_VLM_BASE_URL') or 'https://openrouter.ai/api/v1'
    model = model or os.environ.get('LENS_VLM_MODEL')
    if not model:
        raise core.LensError('No vision model given (--model or LENS_VLM_MODEL)')
    api_key = (api_key or os.environ.get('LENS_VLM_API_KEY')
               or os.environ.get('OPENROUTER_API_KEY') or 'none')
    return base_url, model, api_key


def call_vlm(image: Image.Image, prompt: str, base_url, model, api_key, max_tokens=4096) -> str:
    from openai import OpenAI
    buf = io.BytesIO()
    image.save(buf, format='PNG')
    url = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
    kwargs = {}
    if 'openrouter' in base_url:
        kwargs['extra_body'] = {'reasoning': {'enabled': False}}
    resp = OpenAI(base_url=base_url, api_key=api_key).chat.completions.create(
        model=model, max_tokens=max_tokens, temperature=0,
        messages=[{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': url}},
            {'type': 'text', 'text': prompt}]}], **kwargs)
    text = resp.choices[0].message.content or ''
    if not text.strip():
        raise core.LensError(f'Empty answer from {model} (finish_reason='
                             f'{resp.choices[0].finish_reason})')
    return text


def parse_json(text: str) -> dict:
    """The first JSON object in a model answer (tolerates fences, smart quotes,
    trailing commas)."""
    t = text.strip()
    t = re.sub(r'^```[a-zA-Z]*\n?|\n?```\s*$', '', t)
    t = t.replace('“', '"').replace('”', '"')
    s = t.find('{')
    if s == -1:
        raise core.LensError(f'No JSON in answer: {text[:300]}')
    depth, in_str, esc, end = 0, False, False, None
    for i in range(s, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    cand = t[s:end] if end else t[s:]
    for attempt in (cand, re.sub(r',\s*([}\]])', r'\1', cand)):
        try:
            return json.loads(attempt)
        except json.JSONDecodeError:
            pass
    raise core.LensError(f'Answer is not valid JSON (truncated?): {text[:300]}')


def sanitize(ann: dict, n_existing: int, coords='norm1000', view_size=None,
             box_order='xyxy') -> tuple[dict, list]:
    """Drop what cannot be applied, and say what was dropped."""
    warnings = []
    out = {'page_fields': {k: v for k, v in (ann.get('page_fields') or {}).items() if v is not None}}
    vessels, seen = [], set()
    for n, v in enumerate(ann.get('vessels') or []):
        if not isinstance(v, dict):
            warnings.append(f'vessels[{n}] is not an object: dropped')
            continue
        fields = {k: x for k, x in v.items() if k not in ('id', 'box') and x is not None}
        if 'box' in v and 'id' not in v:
            box = v['box']
            try:
                if box_order == 'yxyx':
                    box = [box[1], box[0], box[3], box[2]]
                if coords == 'pixel':
                    vw, vh = view_size
                    box = [box[0] * 1000 / vw, box[1] * 1000 / vh, box[2] * 1000 / vw, box[3] * 1000 / vh]
                box = [float(b) for b in box]
                if len(box) != 4 or min(box) < -20 or max(box) > 1020:
                    raise core.LensError('outside the page')
                box = [min(1000.0, max(0.0, b)) for b in box]
                core._check_box(box)
            except (core.LensError, TypeError, ValueError, IndexError) as e:
                warnings.append(f'vessels[{n}] bad box {v.get("box")!r}: dropped ({e})')
                continue
            vessels.append({'box': [round(b, 1) for b in box], **fields})
        elif 'id' in v:
            i = v['id']
            if isinstance(i, str) and i.isdigit():
                i = int(i)
            if not isinstance(i, int) or not 0 <= i < n_existing or i in seen:
                warnings.append(f'vessels[{n}] unknown or repeated id {v["id"]!r}: dropped')
                continue
            seen.add(i)
            vessels.append({'id': i, **fields})
        else:
            warnings.append(f'vessels[{n}] has neither id nor box: dropped')
    out['vessels'] = vessels
    return out, warnings


def preview(pdir: Path, page: str, ann: dict, out: Path) -> str:
    """The proposed boxes drawn on the page, before anything is written."""
    img = Image.open(core.page_image_path(pdir, page)).convert('RGB')
    img.thumbnail((1600, 1600))
    W, H = img.size
    d = ImageDraw.Draw(img)
    font = core._font(max(12, W // 70))
    existing = {v['id']: v['box'] for v in core.get_vessels(pdir, page)['vessels']}
    for k, v in enumerate(ann.get('vessels', [])):
        box = v.get('box') or existing.get(v.get('id'))
        if not box:
            continue
        x1, y1, x2, y2 = (box[0] * W / 1000, box[1] * H / 1000, box[2] * W / 1000, box[3] * H / 1000)
        color = (0, 160, 0) if 'id' in v else (220, 0, 0)
        d.rectangle([x1, y1, x2, y2], outline=color, width=3)
        d.text((x1 + 3, y1 + 3), f"{k}:{v.get('number', '')}", fill=color, font=font)
    img.save(out)
    return str(out.resolve())


def build_prompt(mode='detect', fields=None, box_order='yxyx', grid=False, include_other=False,
                 n_existing=0, extra_prompt='') -> str:
    """The prompt sent with a page: what a vessel is, the box format, the fields to read."""
    field_desc = dict(DEFAULT_FIELDS)
    for f in fields or []:
        name, _, desc = f.partition('=')
        field_desc[name.strip()] = desc.strip() or f'the value of "{name.strip()}"'
    box_desc, box_example = BOX_FORMATS[box_order]
    common = _COMMON.format(fields='\n'.join(f'- "{k}": {v}' for k, v in field_desc.items()),
                            box_desc=box_desc,
                            other=OTHER_FINDS[bool(include_other)])
    if not grid:
        common = common.replace('The image has a light-blue grid\nwhose labels are page coordinates',
                                'Give positions as page coordinates')
    if mode == 'read':
        prompt = _READ.format(n=n_existing, last=max(n_existing - 1, 0),
                              fields='\n'.join(f'- "{k}": {v}' for k, v in field_desc.items()))
    elif mode == 'detect':
        prompt = _DETECT.format(common=common, box_example=box_example)
    else:
        prompt = _REVIEW.format(common=common, n=n_existing, box_example=box_example)
    if extra_prompt:
        prompt += f'\nNotes on this publication: {extra_prompt}\n'
    return prompt


def annotate_page(pdir: Path, page: str, mode='auto', fields=None, extra_prompt='',
                  backend='local', base_url=None, model=None, api_key=None, apply=True,
                  coords='norm1000', box_order=None, max_side=None, grid=None,
                  quant=8, include_other=False, force=False, refine=True,
                  image_tokens=None) -> dict:
    """``image_tokens``: local backend only, Gemma 4's image-token budget. The
    overnight eval (experiments/llm_eval) found 1120 far better than the default
    280 at the same speed, so 1120 is used unless another value is given."""
    if backend == 'local':
        model = model or os.environ.get('LENS_VLM_MODEL') or LOCAL_DEFAULT
        box_order = box_order or 'yxyx'   # the Gemma/PaliGemma detection convention
        image_tokens = image_tokens or 1120
        # the processor resizes to the token budget: send enough pixels for it
        max_side = max_side or (896 if image_tokens <= 280 else 1792)
        grid = False if grid is None else grid
    else:
        base_url, model, api_key = _config(base_url, model, api_key)
        box_order = box_order or 'xyxy'
        max_side = max_side or 1600
        grid = True if grid is None else grid
    n_existing = len(core.get_vessels(pdir, page)['vessels'])
    if mode == 'auto':
        mode = 'review' if n_existing else 'detect'
    if mode in ('review', 'read') and not n_existing:
        if mode == 'read':
            return {'page': page, 'mode': mode, 'skipped': 'no vessels on this page'}
        mode = 'detect'
    prompt = build_prompt(mode, fields, box_order, grid, include_other, n_existing, extra_prompt)

    view = core.render_page(pdir, page, max_side=max_side, grid=grid and mode != 'read',
                            overlay=(mode in ('review', 'read')))
    image = Image.open(view['image']).convert('RGB')
    if backend == 'local':
        raw = call_local(image, prompt, model, quant=quant, max_soft_tokens=image_tokens)
    else:
        raw = call_vlm(image, prompt, base_url, model, api_key)
    parsed = parse_json(raw)
    ann, warnings = sanitize(parsed, n_existing if mode in ('review', 'read') else 0,
                             coords, view['view_size_px'], box_order)
    check = None
    if mode == 'read':
        ann, more = to_fields_only(ann, n_existing)
        warnings += more
        check = page_check(parsed, n_existing)
        # in the cards' table, so flagged pages can be found and reviewed
        ann['page_fields']['check'] = '; '.join(
            f'{k}: {", ".join(map(str, v))}' for k, v in check.items() if k != 'flag' and v) or None

    views = pdir / core.VIEWS_DIR
    (views / f'{page}_proposal.json').write_text(json.dumps(
        {'model': model, 'mode': mode, 'box_order': box_order, 'annotation': ann,
         'check': check, 'warnings': warnings, 'raw': raw},
        ensure_ascii=False, indent=1), encoding='utf-8')
    shown = ann if mode != 'read' else {'vessels': [
        {'id': int(i), **f} for i, f in ann['fields_by_id'].items()]}
    result = {'page': page, 'mode': mode, 'model': model,
              'proposed_vessels': len(shown['vessels']), 'warnings': warnings,
              **({'check': check} if check else {}),
              'preview': preview(pdir, page, shown, views / f'{page}_proposal.png')}
    if apply:
        result['applied'] = core.apply_page_annotation(pdir, page, ann, actor=f'vlm:{model}',
                                                       refine=refine, force=force)
    return result
