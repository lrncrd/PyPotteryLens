"""Checks that catch detector errors before a person has to.

YOLO's real errors on the evaluation pages (experiments/llm_eval, diag_yolo.py)
are few and of two kinds: clear vessels it saw with low confidence (0.1-0.5,
dropped by the 0.5 threshold) and faint fragments it does not see at all.
These checks target them:

  axis_score      deterministic: a pottery drawing has a vertical axis line
                  between section and exterior view; metal objects, beads and
                  text do not. Used to accept low-confidence detections.
  verify_pottery  a vision LLM looks at one detection on a crop and says
                  whether it is pottery. NOT RECOMMENDED: in the evaluation Gemma 4
                  said "pottery" to 28 of 29 non-pottery detections (metal included),
                  so it filters nothing. Kept for testing other models.

Evaluation (test = CALES, CRUST, PDG, 487 vessels): YOLO F1 95.6; with the axis
rescue 95.9 (+0.3, CI 0.0-0.7); with SAM2 LoRA as well 96.5 (+1.0, CI 0.1-2.0).

The page-level check (catalogue numbers without an outline, outlines that are
not pottery or hold two drawings) is part of lens_vlm's read mode.
"""
from __future__ import annotations

import json
import re

import cv2

import numpy as np
from PIL import Image, ImageDraw

AXIS_HEIGHT = 400   # crops are scaled to this height before measuring


def axis_score(gray: np.ndarray, poly) -> float:
    """Longest near-vertical ink line in the central 60 % of a drawing's box, as
    a fraction of the box height (0 = none, ~0.9 = an axis through the vessel).
    ``gray`` is the page as uint8, ``poly`` the outline in page pixels."""
    pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    x1, y1 = np.floor(pts.min(0)).astype(int)
    x2, y2 = np.ceil(pts.max(0)).astype(int)
    H, W = gray.shape
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if y2 - y1 < 20 or x2 - x1 < 10:
        return 0.0
    crop = gray[y1:y2, x1:x2]
    s = AXIS_HEIGHT / crop.shape[0]
    crop = cv2.resize(crop, (max(10, round(crop.shape[1] * s)), AXIS_HEIGHT),
                      interpolation=cv2.INTER_AREA)
    ink = (crop < 160).astype(np.uint8)
    ink = cv2.dilate(ink, np.ones((1, 5), np.uint8))          # tolerate a slight tilt
    vert = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((AXIS_HEIGHT // 8, 1), np.uint8))
    w = vert.shape[1]
    band = vert[:, int(0.2 * w):max(int(0.2 * w) + 1, int(0.8 * w))]
    return float(band.sum(axis=0).max() / AXIS_HEIGHT) if band.size else 0.0


def crop_for_check(page: Image.Image, poly, margin=0.2, side=640) -> Image.Image:
    """The detection outlined in red on a crop with some context around it."""
    pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    (x1, y1), (x2, y2) = pts.min(0), pts.max(0)
    m = margin * max(x2 - x1, y2 - y1) + 20
    box = (max(0, int(x1 - m)), max(0, int(y1 - m)),
           min(page.width, int(x2 + m)), min(page.height, int(y2 + m)))
    crop = page.crop(box).convert('RGB')
    s = side / max(crop.size)
    crop = crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))), Image.LANCZOS)
    d = ImageDraw.Draw(crop)
    d.polygon([((x - box[0]) * s, (y - box[1]) * s) for x, y in pts],
              outline=(230, 0, 0), width=3)
    return crop


VERIFY_PROMPT = """This crop comes from an archaeological publication. Look at the drawing
outlined in red. Is it a pottery vessel or a pottery fragment (a ceramic find)?
Metal objects (bronze, iron), tools, beads, stone, glass, plans, sections of
structures, text, numbers and scale bars are not pottery.
Return ONLY a JSON object: {"pottery": true or false, "what": "a few words"}"""


def verify_pottery(page: Image.Image, poly, call) -> dict:
    """Ask a vision LLM whether one detection is pottery. ``call(image, prompt)``
    returns the model's text (e.g. a partial of lens_vlm.call_local).
    Returns {"pottery": bool or None, "what": str, "raw": str}."""
    import lens_vlm
    raw = call(crop_for_check(page, poly), VERIFY_PROMPT)
    try:
        ans = lens_vlm.parse_json(raw)
        val = ans.get('pottery')
        if isinstance(val, str):
            val = val.strip().lower() in ('true', 'yes')
        return {'pottery': None if val is None else bool(val),
                'what': str(ans.get('what', ''))[:80], 'raw': raw}
    except Exception:
        return {'pottery': None, 'what': '', 'raw': raw}


# ---------------------------------------------------------------- detection with rescue
ACCEPT, LOW = 0.5, 0.1
DEFAULT_TAU = 0.9   # chosen on QF (dev); experiments/llm_eval/out/results/checks.md


def _raster(poly, shape, s):
    m = np.zeros(shape, np.uint8)
    pts = (np.asarray(poly, np.float32).reshape(-1, 2) * s).round().astype(np.int32)
    if len(pts) >= 3:
        cv2.fillPoly(m, [pts], 1)
    return m.astype(bool)


def select_detections(dets, page: Image.Image, rule='axis', tau=0.6, call=None,
                      accept=ACCEPT, low=LOW) -> list:
    """Which YOLO detections to keep. ``dets`` = [{"poly", "score"}] at conf >= low.
    Detections >= accept are kept. Those in [low, accept) that do not lie on a kept
    one (> 50 % inside it or IoU > 0.3) are rescued when they pass ``rule``:
      'none'   never (the plain threshold)
      'axis'   axis_score >= tau
      'gemma'  the vision LLM calls the crop pottery (needs ``call``)
      'and'    both          'or'  either
    Returns the input records with "kept", "rescued", "axis", "gemma" filled in."""
    W, H = page.size
    s = 1000 / max(W, H)
    shape = (int(H * s) + 1, int(W * s) + 1)
    gray = np.array(page.convert('L'))
    masks = [_raster(d['poly'], shape, s) for d in dets]
    kept = [i for i, d in enumerate(dets) if d['score'] >= accept]
    for i, d in enumerate(dets):
        d.update(kept=d['score'] >= accept, rescued=False, axis=None, gemma=None)
        if d['kept'] or d['score'] < low:
            continue
        m = masks[i]
        if any(np.logical_and(m, masks[k]).sum() / max(m.sum(), 1) > 0.5
               or np.logical_and(m, masks[k]).sum() / max(np.logical_or(m, masks[k]).sum(), 1) > 0.3
               for k in kept):
            continue
        if rule == 'none':
            continue
        d['axis'] = round(axis_score(gray, d['poly']), 3)
        ok_axis = d['axis'] >= tau
        if rule == 'axis':
            ok = ok_axis
        else:
            if rule == 'and' and not ok_axis:
                continue
            if rule == 'or' and ok_axis:
                ok = True
            else:
                if call is None:
                    raise ValueError(f'rule {rule!r} needs a vision model (call)')
                d['gemma'] = verify_pottery(page, d['poly'], call)['pottery']
                ok = d['gemma'] is True
        if ok:
            d['kept'] = d['rescued'] = True
    return dets


# ---------------------------------------------------------------- drawings the detector missed

def only_lettering(gray: np.ndarray, poly) -> bool:
    """True when every ink mark inside the outline is no bigger than a letter."""
    import cv2
    H, W = gray.shape
    pts = np.asarray(poly, np.float32).reshape(-1, 2)
    x1, y1 = np.maximum(np.floor(pts.min(0)).astype(int), 0)
    x2, y2 = np.ceil(pts.max(0)).astype(int)
    m = np.zeros((y2 - y1 + 1, x2 - x1 + 1), np.uint8)
    cv2.fillPoly(m, [(pts - [x1, y1]).round().astype(np.int32)], 1)
    crop = gray[y1:y2 + 1, x1:x2 + 1]
    ink = ((crop < 200) & (m[:crop.shape[0], :crop.shape[1]] > 0)).astype(np.uint8)
    ink = cv2.dilate(ink, np.ones((5, 5), np.uint8))   # faint, broken lines hold together
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    big = max((max(st[k, cv2.CC_STAT_HEIGHT], st[k, cv2.CC_STAT_WIDTH]) for k in range(1, n)
               if st[k, cv2.CC_STAT_AREA] > 20), default=0)
    return big < 1.2 * TEXT_HEIGHT * H


def accept_new_drawing(gray: np.ndarray, polys, box_px, pottery=None):
    """Check a box the VLM gave for a drawing without an outline.

    The box is snapped to the ink inside it (lens_core.refine_box). It is
    refused when the model says it is not pottery, when there is no ink, when
    the result is mostly on an outline already on the page (or on another
    new one: ``polys`` holds both), or when it is implausibly large or small.
    Returns (ok, polygon in page px, reason)."""
    import lens_core
    if pottery is False:
        return False, None, 'not pottery'
    H, W = gray.shape
    # wide margin: a box the model cut short still gets the whole drawing
    poly, found = lens_core.refine_box(gray, box_px, margin_frac=0.3)
    if not found:
        return False, None, 'no drawing inside the box'
    if only_lettering(gray, poly):
        return False, None, 'only lettering (a number or caption, not a drawing)'
    s = 0.25
    shape = (int(H * s) + 1, int(W * s) + 1)
    new = _raster(poly, shape, s)
    area = new.sum()
    if not area:
        return False, None, 'empty'
    frac = area / (shape[0] * shape[1])
    if frac > 0.35:
        return False, None, f'too large ({frac:.0%} of the page)'
    if frac < 0.0003:
        return False, None, 'too small'
    for p in polys:
        old = _raster(p, shape, s)
        inter = (new & old).sum()
        if inter > 0.3 * area or inter > 0.5 * max(old.sum(), 1):
            return False, None, 'on an existing outline'
    return True, poly, ''


# ---------------------------------------------------------------- the same drawing twice

DUP_INSIDE, DUP_AREA = 0.9, 0.5
TEXT_HEIGHT = 0.015   # share of page height: ink no taller than this is lettering


def duplicate_outlines(gray: np.ndarray, polys) -> tuple[list, list]:
    """Outlines that repeat another one: at least 90 % inside a larger outline
    and at least half its area (the detector boxed a vessel and its neck, and
    SAM2 grew both to the same shape). A small drawing nested in a larger one
    is not touched.

    Of each pair one is dropped. The larger is kept unless what it holds beyond
    the smaller is only lettering (a caption swallowed by the outline): then
    the smaller is kept. Returns (ids to drop, notes)."""
    import cv2
    H, W = gray.shape
    s = 0.25
    shape = (int(H * s) + 1, int(W * s) + 1)
    R = [_raster(p, shape, s) for p in polys]
    A = [r.sum() for r in R]
    drop, notes = set(), []
    order = sorted(range(len(polys)), key=lambda i: A[i])
    for a, i in enumerate(order):           # i smaller than j
        for j in order[a + 1:]:
            if i in drop or j in drop or not A[i] or A[i] < DUP_AREA * A[j]:
                continue
            if (R[i] & R[j]).sum() < DUP_INSIDE * A[i]:
                continue
            extra = cv2.resize((R[j] & ~R[i]).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            ink = ((gray < 160) & (extra > 0)).astype(np.uint8)
            n, _, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
            tallest = max((st[k, cv2.CC_STAT_HEIGHT] for k in range(1, n)
                           if st[k, cv2.CC_STAT_AREA] > 20), default=0)
            if 0 < tallest < TEXT_HEIGHT * H:
                drop.add(j)
                notes.append(f'outline {j} repeats {i} plus lettering: {j} dropped')
            else:
                drop.add(i)
                notes.append(f'outline {i} repeats part of {j}: {i} dropped')
    return sorted(drop), notes


# ---------------------------------------------------------------- one spelling per context

_UNIT = re.compile(r'^(?P<pre>.*?)[\s,;]*\b(?P<tok>t\.|tb\.|tomba|tomb|grave)\s*(?P<num>\d+[a-zA-Z]?)\b(?P<rest>.*)$',
                   re.IGNORECASE)
_CAT_NO = re.compile(r'[\s,;]*\bn(?:r|o)?\.\s*\d+[a-zA-Z]?\s*\)?\s*$', re.IGNORECASE)


def normalise_contexts(values: list) -> list:
    """One spelling for each tomb across a publication.

    Plates often label a group "T. 168" while typology figures cite the same
    find as "FSC 2003-2009, t. 168". The series prefix whose tomb numbers
    largely coincide with the unprefixed ones (at least 60 %, at least 3
    tombs) is the publication's own: it is dropped, and so is any prefix
    spelled almost like it (a misread year). Other series keep their prefix.
    Every tomb is then written "<prefix>, T. <n><rest>", with the tomb
    abbreviation the unprefixed labels use most. Values that are not a tomb
    are returned unchanged."""
    from difflib import SequenceMatcher
    parsed = [(_UNIT.match(str(v).strip()) if v not in (None, '') else None) for v in values]
    by_pre, toks = {}, {}
    for m in parsed:
        if m:
            pre = m['pre'].strip(' ,;')
            by_pre.setdefault(pre, set()).add(m['num'].lower())
            if not pre:
                tok = m['tok'][0].upper() + m['tok'][1:].lower()
                toks[tok] = toks.get(tok, 0) + 1
    plain = by_pre.get('', set())
    tok = max(toks, key=toks.get) if toks else 'T.'
    home = [p for p, s in by_pre.items()
            if p and len(s) >= 3 and plain and len(s & plain) >= 0.6 * len(s)]
    home += [p for p in by_pre if p and p not in home and len(by_pre[p] - plain) == 0
             and any(SequenceMatcher(None, p, h).ratio() >= 0.85 for h in home)]
    out = []
    for v, m in zip(values, parsed):
        if not m:
            out.append(v)
            continue
        pre = m['pre'].strip(' ,;')
        rest = _CAT_NO.sub('', m['rest']).rstrip(' ,;')   # "t. 1, n. 1": the n. is the number
        unit = f'{tok} {m["num"]}{rest}'
        out.append(unit if (not pre or pre in home) else f'{pre}, {unit}')
    return out


# ---------------------------------------------------------------- context by page cells

LINE_H, LINE_V = 0.30, 0.15   # separator lines: at least this share of page width / height


def page_cells(gray: np.ndarray, polys) -> np.ndarray:
    """Split the page into cells along its separator lines (long straight
    lines that are not part of a drawing). Returns an int label map, 0 on the
    lines themselves. Without separators the whole page is one cell."""
    import cv2
    H, W = gray.shape
    ink = (gray < 180).astype(np.uint8)
    hl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (int(LINE_H * W), 1)))
    vl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(LINE_V * H))))
    # a drawing's axis or straight side is not a separator
    inside = np.zeros_like(ink)
    for p in polys:
        cv2.fillPoly(inside, [np.asarray(p, np.float32).reshape(-1, 2).round().astype(np.int32)], 1)
    inside = cv2.dilate(inside, np.ones((61, 61), np.uint8))
    # what is left away from the drawings must still be a long line (an axis
    # running on past its drawing, or two stacked axes, is not)
    hl = cv2.morphologyEx(hl & (1 - inside), cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (int(LINE_H * W), 1)))
    vl = cv2.morphologyEx(vl & (1 - inside), cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(LINE_V * H))))
    # separators stop short of the page edge: a horizontal one runs across the
    # page, a vertical one up and down to the next horizontal one or the edge
    barrier = np.zeros_like(ink)
    n, _, st, _ = cv2.connectedComponentsWithStats(hl, connectivity=8)
    for i in range(1, n):
        y, h = st[i, cv2.CC_STAT_TOP], st[i, cv2.CC_STAT_HEIGHT]
        barrier[y:y + h, :] = 1
    rows = barrier[:, 0].astype(bool)
    # cut vertical lines at the horizontal ones, then each piece must be long on its own
    cut = cv2.dilate(barrier, np.ones((9, 1), np.uint8))
    vl = cv2.morphologyEx(vl & (1 - cut), cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(LINE_V * H))))
    n, _, st, _ = cv2.connectedComponentsWithStats(vl, connectivity=8)
    for i in range(1, n):
        x, y, w, h = (st[i, k] for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        above = np.nonzero(rows[:y])[0]
        below = np.nonzero(rows[y + h:])[0]
        top = above[-1] if above.size else 0
        bottom = y + h + below[0] if below.size else H
        barrier[top:bottom, x:x + w] = 1
    barrier = cv2.dilate(barrier, np.ones((7, 7), np.uint8))
    _, cells = cv2.connectedComponents((1 - barrier).astype(np.uint8), connectivity=4)
    return cells


HEADER_BAND, FOOTER_BAND = 0.07, 0.05   # share of page height holding running heads / page numbers
_ONE_DRAWING = re.compile(r'^\d+[a-zA-Z]?\s*[(:]')   # "8 (olla n. 1 della tomba 125)"


def context_label_filter(labels, height, fields_by_id):
    """Drop labels the model listed as group contexts that are not: a running
    head or footer ("Capestrano, I" at the top of every plate), a section
    heading that is some drawing's group, a caption of one numbered drawing.
    Returns (kept, [(text, why) of the dropped ones])."""
    groups = {_norm(f.get('group')) for f in fields_by_id.values() if f.get('group')}
    kept, dropped = [], []
    for lab in labels:
        y1, y2 = lab['box'][1], lab['box'][3]
        why = ('in the page header' if y2 < HEADER_BAND * height else
               'in the page footer' if y1 > (1 - FOOTER_BAND) * height else
               'a group heading' if _norm(lab['text']) in groups else
               'the caption of one drawing' if _ONE_DRAWING.match(lab['text']) else None)
        if why:
            dropped.append((lab['text'], why))
        else:
            kept.append(lab)
    return kept, dropped


def clean_context(fields_by_id, dropped_texts=()):
    """A context equal to the drawing's group, or to a label dropped by
    context_label_filter, is not a context. Returns notes."""
    bad = {_norm(t) for t in dropped_texts}
    notes = []
    for i, f in fields_by_id.items():
        c = f.get('context')
        if c and (_norm(c) == _norm(f.get('group') or '') or _norm(c) in bad):
            notes.append(f'context of {i}: {c!r} dropped (a heading, not a context)')
            f.pop('context')
    return notes


def _cell_at(cells, x, y, r=15):
    H, W = cells.shape
    x, y = int(min(max(x, 0), W - 1)), int(min(max(y, 0), H - 1))
    win = cells[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1]
    v = win[win > 0]
    return int(np.bincount(v).argmax()) if v.size else 0


def _norm(t):
    return re.sub(r'[^0-9a-z]', '', str(t).lower())


_CAPTION = re.compile(r'^\W*(fig|tav|taf|abb|pl|plate|planche|tab)', re.I)


def short_label(t, n=40):
    """A label short enough to be a context ("T. 12", "US 118"), not a caption."""
    return len(str(t)) <= n and not _CAPTION.match(str(t))


def assign_context(gray: np.ndarray, polys, labels, fields_by_id: dict, only_fill=False):
    """Give each drawing the context label of its page cell.

    labels: [{text, box: [x1, y1, x2, y2] page px}] (from the VLM). A drawing in
    a cell with exactly one label gets that label. With several labels in its
    cell the model's own reading is kept if it is one of them, else the nearest
    label is used. In a cell without labels nothing changes.
    only_fill: keep every context the model read; give the cell's label only
    to drawings without one, and only a short label (short_label), not a
    caption. On the 1,110-PDF library replacing the model's reading made it
    worse ("Tomba 56" -> "Tav. 48 - Tomba 56 (v. anche ...). Ril. 1:2.").
    Returns (fields_by_id, notes)."""
    import cv2
    cells = page_cells(gray, polys)
    for lab in labels:
        x1, y1, x2, y2 = lab['box']
        lab['cell'] = _cell_at(cells, (x1 + x2) / 2, (y1 + y2) / 2)
        lab['c'] = ((x1 + x2) / 2, (y1 + y2) / 2)
    out, notes = {k: dict(v) for k, v in fields_by_id.items()}, []
    for i, p in enumerate(polys):
        pts = np.asarray(p, np.float32).reshape(-1, 2)
        m = np.zeros(cells.shape, np.uint8)
        cv2.fillPoly(m, [pts.round().astype(np.int32)], 1)
        v = cells[(m > 0) & (cells > 0)]
        if not v.size:
            continue
        cell = int(np.bincount(v).argmax())
        here = [lab for lab in labels if lab['cell'] == cell]
        if not here:
            continue
        f = out.setdefault(str(i), {})
        had = f.get('context')
        if only_fill:
            if had:
                continue
            here = [lab for lab in here if short_label(lab['text'])]
            if not here:
                continue
        if len(here) == 1:
            new = here[0]['text']
        elif had and _norm(had) in {_norm(lab['text']) for lab in here}:
            continue
        else:
            cx, cy = pts.mean(0)
            new = min(here, key=lambda lab: (lab['c'][0] - cx) ** 2 + (lab['c'][1] - cy) ** 2)['text']
        if _norm(new) != _norm(had or ''):
            notes.append(f'context of {i}: {had!r} -> {new!r} (label in its page cell)')
            f['context'] = new
    return out, notes
