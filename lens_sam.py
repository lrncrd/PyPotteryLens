"""SAM2 refinement of vessel outlines: each existing outline's box (plus its
centre point) prompts SAM2.1-large with ArchaeoVision's LoRA, and the mask
replaces the outline. Vessel order and count do not change, so the metadata
read by the LLM stays aligned.

In experiments/llm_eval (test = CALES, CRUST, PDG) this added +0.6 F1 on top of
YOLO and +1.0 together with the axis rescue (out/results/checks.md).

Weights (sam2 package needed in the environment):
  LENS_SAM2_CKPT  default ../ArchaeoVision/models_vision/sam2.1_hiera_large.pt
  LENS_SAM2_LORA  default ../ArchaeoVision/best_lora.pt
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import lens_core as core

_AV = core.APP_DIR.parent / 'ArchaeoVision'
SAM2_CFG = 'configs/sam2.1/sam2.1_hiera_l.yaml'
LORA_ALPHA = 32.0
_predictor = None


def _paths():
    ckpt = Path(os.environ.get('LENS_SAM2_CKPT', _AV / 'models_vision' / 'sam2.1_hiera_large.pt'))
    lora = Path(os.environ.get('LENS_SAM2_LORA', _AV / 'best_lora.pt'))
    for p, var in ((ckpt, 'LENS_SAM2_CKPT'), (lora, 'LENS_SAM2_LORA')):
        if not p.exists():
            raise core.LensError(f'SAM2 weights not found: {p} (set {var})')
    return ckpt, lora


def _apply_lora(model, path, alpha=LORA_ALPHA):
    """Same merge as ArchaeoVision utils._apply_lora_weights."""
    import torch
    ck = torch.load(str(path), map_location='cpu', weights_only=True)
    pairs = {}
    for k, t in ck.items():
        for suf, key in (('.lora_A', 'A'), ('.lora_B', 'B')):
            if k.endswith(suf):
                pairs.setdefault(k[:-len(suf)], {})[key] = t
    n = 0
    for name, m in pairs.items():
        mod = model
        try:
            for part in name.split('.'):
                mod = getattr(mod, part)
        except AttributeError:
            continue
        A = m['A'].to(mod.weight.dtype).to(mod.weight.device)
        B = m['B'].to(mod.weight.dtype).to(mod.weight.device)
        mod.weight.data += (alpha / A.shape[0]) * (B @ A)
        n += 1
    if not n:
        raise core.LensError(f'LoRA {path}: no module matched')
    print(f'[sam] LoRA merged into {n}/{len(pairs)} modules', file=sys.stderr)


def predictor():
    global _predictor
    if _predictor is None:
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        ckpt, lora = _paths()
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        m = build_sam2(SAM2_CFG, str(ckpt), device=dev)
        _apply_lora(m, lora)
        _predictor = SAM2ImagePredictor(m)
    return _predictor


def unload():
    global _predictor
    _predictor = None
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


def mask_to_poly(mask: np.ndarray):
    """The largest outer contour of a mask (holes filled), simplified, or None."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, max(2.0, 0.003 * cv2.arcLength(c, True)), True)
    pts = c.reshape(-1, 2)
    return [[round(float(x), 1), round(float(y), 1)] for x, y in pts] if len(pts) >= 3 else None


def refine_page(image: Image.Image, polys) -> tuple[list, int]:
    """New outlines for ``polys`` (page pixels). An outline SAM gives nothing for
    is kept as it was. Returns (polygons, number changed)."""
    import torch
    pred = predictor()
    arr = np.array(image.convert('RGB'))
    cuda = torch.cuda.is_available()
    ctx = (lambda: torch.autocast('cuda', dtype=torch.bfloat16)) if cuda else None
    with torch.inference_mode():
        if ctx:
            with ctx():
                pred.set_image(arr)
        else:
            pred.set_image(arr)
    out, changed = [], 0
    for poly in polys:
        pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
        (x1, y1), (x2, y2) = pts.min(0), pts.max(0)
        kw = dict(box=np.array([x1, y1, x2, y2]), multimask_output=False,
                  point_coords=np.array([[(x1 + x2) / 2, (y1 + y2) / 2]]),
                  point_labels=np.array([1]))
        new = None
        try:
            with torch.inference_mode():
                if ctx:
                    with ctx():
                        masks, _, _ = pred.predict(**kw)
                else:
                    masks, _, _ = pred.predict(**kw)
            new = mask_to_poly(masks[0] > 0)
        except Exception as e:  # one vessel must not stop the page
            print(f'[sam] {e}', file=sys.stderr)
        if new:
            changed += 1
        out.append(new or poly)
    return out, changed
