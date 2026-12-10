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
