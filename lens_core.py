"""Headless core of PyPotteryLens.

Every pipeline step as a plain function that takes a project folder and returns
JSON-serialisable dicts: no Flask, no state shared with app.py. It is what the
command-line interface (lens_cli.py) exposes to an LLM agent, and what the
vision-LLM backend (lens_vlm.py) writes through.

Pipeline: ingest_pdf -> [detect_yolo] -> render_page / apply_page_annotation
-> extract_cards -> classify_cards -> export_project.

Coordinates exchanged with an LLM are always normalised to 0-1000 on the whole
page (x to the right, y downwards), whatever the pixel size of the page or of
the rendered view. Views carry a grid labelled in those units.

A vessel on a page is a polygon in ``masks/<page>_polygons.json`` (the same file
the GUI and the YOLO step write); its id is its index in that list, and the card
extracted from it is ``cards/<page>_mask_layer_<id>.png``. Per-vessel metadata
written by an LLM lives next to it in ``masks/<page>_vessel_meta.json``, aligned
by index, and is merged into ``cards/mask_info.csv`` at extraction. Every change
made through this module is appended to ``edits.jsonl`` in the project folder.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

APP_DIR = Path(__file__).resolve().parent
NORM = 1000
IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
POLYGONS_SUFFIX = '_polygons.json'
META_SUFFIX = '_vessel_meta.json'
EDIT_LOG = 'edits.jsonl'
VIEWS_DIR = 'llm_views'
CARD_RE = re.compile(r'^(?P<page>.+)_mask_layer_(?P<id>\d+)$')


class LensError(Exception):
    """An error the caller (an agent) can act on; the message says what to fix."""


def natural_key(s):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', str(s))]


# ============================================================================
# Projects
# ============================================================================

def projects_root(root=None) -> Path:
    return Path(root or os.environ.get('LENS_PROJECTS_ROOT') or APP_DIR / 'projects')


def _manager(root: Path):
    from project_manager import ProjectManager
    return ProjectManager(str(root))


def project_dir(ref, root=None) -> Path:
    """Resolve a project from its folder path, its id, or a unique prefix of its id."""
    p = Path(str(ref)).expanduser()
    if (p / 'project.json').exists():
        return p.resolve()
    base = projects_root(root)
    if (base / str(ref) / 'project.json').exists():
        return (base / str(ref)).resolve()
    matches = [d for d in base.iterdir() if d.is_dir() and d.name.startswith(str(ref))
               and (d / 'project.json').exists()] if base.exists() else []
    if len(matches) == 1:
        return matches[0].resolve()
    if len(matches) > 1:
        raise LensError(f"'{ref}' matches several projects: {[d.name for d in matches]}")
    raise LensError(f"Project not found: '{ref}' (projects root: {base})")


def _meta(pdir: Path) -> dict:
    with open(pdir / 'project.json', encoding='utf-8') as f:
        return json.load(f)


def _update_status(pdir: Path, updates: dict):
    _manager(pdir.parent).update_workflow_status(pdir.name, updates)


def list_projects(root=None) -> list:
    base = projects_root(root)
    out = []
    for d in sorted(base.iterdir() if base.exists() else [], key=lambda d: d.name):
        if (d / 'project.json').exists():
            m = _meta(d)
            out.append({'project_id': d.name, 'name': m.get('project_name'),
                        'path': str(d.resolve()), 'created_at': m.get('created_at')})
    return out


def create_project(name: str, description: str = '', root=None) -> dict:
    meta = _manager(projects_root(root)).create_project(name, description)
    return {'project_id': meta['project_id'],
            'path': str((projects_root(root) / meta['project_id']).resolve())}


def status(pdir: Path) -> dict:
    """Where the project stands and which step comes next."""
    m = _meta(pdir)
    pages = page_ids(pdir)
    masks = pdir / 'masks'
    with_geometry = [p for p in pages if _has_geometry(masks, p)]
    with_meta = [p for p in pages if (masks / f'{p}{META_SUFFIX}').exists()]
    detector_ran = bool(m['workflow_status'].get('model_applied'))
    # after detect, a page where it found nothing needs no reading (vlm read skips it)
    with_vessels = [p for p in with_geometry if _polygons(pdir, p)[0]]
    empty = [p for p in with_geometry if p not in with_vessels] if detector_ran else []
    pending = [p for p in pages if p not in with_meta and p not in empty]
    cards = sorted((pdir / 'cards').glob('*_mask_layer_*.png'))
    class_csv = pdir / 'cards_modified' / 'classifications.csv'

    def newest(files):
        return max((f.stat().st_mtime for f in files), default=0)

    sidecars = [f for f in masks.glob('*') if f.name.endswith((POLYGONS_SUFFIX, META_SUFFIX))] \
        if masks.exists() else []
    cards_stale = bool(cards) and newest(sidecars) > newest([pdir / 'cards' / 'mask_info.csv'])
    class_stale = class_csv.exists() and newest(cards) > class_csv.stat().st_mtime
    if not pages:
        nxt = 'ingest a PDF (ingest)'
    elif pending:
        nxt = (f'{len(pending)} pages have no LLM annotation (vessels + data) yet: '
               '`vlm --pending`, or `view` + `annotate` page by page'
               + ('' if detector_ran else ' (optionally run `detect` first and review its vessels)'))
    elif not cards or cards_stale:
        nxt = 'extract cards (extract)' + (' - vessels changed since the last extraction' if cards_stale else '')
    elif not class_csv.exists() or class_stale:
        nxt = 'classify cards (classify)'
    else:
        nxt = 'check cards (cards), then export (export)'
    return {
        'project_id': pdir.name, 'name': m.get('project_name'), 'path': str(pdir),
        'pages': len(pages), 'detector_ran': detector_ran,
        'pages_with_vessels': len(with_vessels),
        'pages_without_vessels_after_detect': len(empty),
        'pages_with_llm_annotation': len(with_meta),
        'pages_reviewed_by_human': len(m['workflow_status'].get('reviewed_images', [])),
        'cards': len(cards), 'cards_stale': cards_stale,
        'classified': class_csv.exists() and not class_stale, 'next_step': nxt,
    }


# ============================================================================
# Pages
# ============================================================================

def page_ids(pdir: Path) -> list:
    d = pdir / 'images'
    if not d.exists():
        return []
    return sorted((f.stem for f in d.iterdir() if f.suffix.lower() in IMAGE_EXTS), key=natural_key)


def resolve_page(pdir: Path, ref) -> str:
    """A page by its image stem, or by the number at the end of it ('12' -> 'X_page_12')."""
    ref = str(ref)
    pages = page_ids(pdir)
    if ref in pages:
        return ref
    stem = Path(ref).stem
    if stem in pages:
        return stem
    hits = [p for p in pages if p.endswith(f'_{ref}')]
    if len(hits) == 1:
        return hits[0]
    raise LensError(f"Page not found: '{ref}'. Use the page ids from `pages`.")


def page_image_path(pdir: Path, page: str) -> Path:
    for ext in IMAGE_EXTS:
        p = pdir / 'images' / f'{page}{ext}'
        if p.exists():
            return p
    raise LensError(f'Image for page {page} not found')


def _has_geometry(masks: Path, page: str) -> bool:
    return any((masks / f'{page}{s}').exists()
               for s in (POLYGONS_SUFFIX, '_mask_layer.png', '_vessels.json'))


def _reviewed(pdir: Path) -> set:
    return set(_meta(pdir)['workflow_status'].get('reviewed_images', []))


def list_pages(pdir: Path) -> list:
    masks = pdir / 'masks'
    reviewed = _reviewed(pdir)
    out = []
    for p in page_ids(pdir):
        entry = {'page': p, 'reviewed_by_human': p in reviewed,
                 'has_metadata': (masks / f'{p}{META_SUFFIX}').exists()}
        entry['n_vessels'] = len(_polygons(pdir, p)[0]) if _has_geometry(masks, p) else None
        out.append(entry)
    return out


def _polygons(pdir: Path, page: str):
    from utils import read_polygons_sidecar
    data = read_polygons_sidecar(pdir / 'masks', page)
    return data.get('polygons', []), data.get('expansion_px', 20)


def _read_page_meta(pdir: Path, page: str) -> dict:
    f = pdir / 'masks' / f'{page}{META_SUFFIX}'
    if f.exists():
        with open(f, encoding='utf-8') as fh:
            return json.load(fh)
    return {'page_fields': {}, 'vessels': []}


def _to_norm(box_px, w, h):
    x1, y1, x2, y2 = box_px
    return [round(x1 * NORM / w), round(y1 * NORM / h), round(x2 * NORM / w), round(y2 * NORM / h)]


def _to_px(box_norm, w, h):
    x1, y1, x2, y2 = box_norm
    return [x1 * w / NORM, y1 * h / NORM, x2 * w / NORM, y2 * h / NORM]


def get_vessels(pdir: Path, page: str) -> dict:
    polys, _ = _polygons(pdir, page)
    with Image.open(page_image_path(pdir, page)) as im:
        w, h = im.size
    meta = _read_page_meta(pdir, page)
    vessels = []
    for i, poly in enumerate(polys):
        pts = np.array(poly, dtype=np.float32)
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        fields = meta['vessels'][i] if i < len(meta.get('vessels', [])) else {}
        vessels.append({'id': i, 'box': _to_norm((x1, y1, x2, y2), w, h),
                        'area_pct': round(100 * cv2.contourArea(pts) / (w * h), 2),
                        'fields': fields})
    return {'page': page, 'size_px': [w, h], 'page_fields': meta.get('page_fields', {}),
            'vessels': vessels}


# ============================================================================
# Views for a vision model
# ============================================================================

_COLORS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (128, 128, 0), (0, 128, 128), (170, 110, 40)]


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_outlines(draw, polys, view_width, font):
    """Vessel outlines as a vision model sees them: tinted fill, coloured edge and
    the vessel id on a coloured tag at the top-left of its box. ``polys`` are in
    the coordinates of the image being drawn on; ``draw`` is an RGBA ImageDraw."""
    for i, pts in enumerate(polys):
        if len(pts) < 3:
            continue
        c = _COLORS[i % len(_COLORS)]
        pts = [tuple(p) for p in pts]
        draw.polygon(pts, fill=c + (40,), outline=c + (255,), width=max(2, view_width // 500))
        bx, by = min(p[0] for p in pts), min(p[1] for p in pts)
        label = str(i)
        tb = draw.textbbox((bx, by), label, font=font)
        draw.rectangle([tb[0] - 3, tb[1] - 3, tb[2] + 3, tb[3] + 3], fill=c + (230,))
        draw.text((bx, by), label, fill=(255, 255, 255), font=font)


def render_page(pdir: Path, page: str, out=None, region=None, max_side=1600,
                grid=True, overlay=True) -> dict:
    """Render a page (or a region of it, to zoom on small numbers) as a PNG for a
    vision model: grid labelled in page-normalised 0-1000 units, existing vessels
    outlined with their id. Returns the file path and how to read it."""
    img = Image.open(page_image_path(pdir, page)).convert('RGB')
    W, H = img.size
    if region:
        rx1, ry1, rx2, ry2 = _check_box(region, 'region')
    else:
        rx1, ry1, rx2, ry2 = 0, 0, NORM, NORM
    crop_px = [int(rx1 * W / NORM), int(ry1 * H / NORM), int(rx2 * W / NORM), int(ry2 * H / NORM)]
    view = img.crop(crop_px)
    s = min(1.0, max_side / max(view.size))
    view = view.resize((max(1, round(view.width * s)), max(1, round(view.height * s))), Image.LANCZOS)
    vw, vh = view.size

    def to_view(xn, yn):
        return ((xn - rx1) / (rx2 - rx1) * vw, (yn - ry1) / (ry2 - ry1) * vh)

    draw = ImageDraw.Draw(view, 'RGBA')
    font = _font(max(12, vw // 70))
    small = _font(max(10, vw // 90))
    vessels = get_vessels(pdir, page)['vessels'] if overlay else []
    if overlay:
        polys, _ = _polygons(pdir, page)
        draw_outlines(draw, [[to_view(x * NORM / W, y * NORM / H) for x, y in poly] for poly in polys],
                      vw, font)
    if grid:
        span = max(rx2 - rx1, ry2 - ry1)
        step = 100 if span > 500 else 50 if span > 250 else 25 if span > 100 else 10
        for g in range((int(rx1) // step + 1) * step, int(rx2), step):
            x, _ = to_view(g, 0)
            draw.line([(x, 0), (x, vh)], fill=(0, 120, 255, 90), width=1)
            draw.text((x + 2, 2), str(g), fill=(0, 90, 220, 255), font=small)
        for g in range((int(ry1) // step + 1) * step, int(ry2), step):
            _, y = to_view(0, g)
            draw.line([(0, y), (vw, y)], fill=(0, 120, 255, 90), width=1)
            draw.text((2, y + 2), str(g), fill=(0, 90, 220, 255), font=small)
    if out is None:
        d = pdir / VIEWS_DIR
        d.mkdir(exist_ok=True)
        tag = '' if not region else '_zoom_' + '_'.join(str(int(v)) for v in (rx1, ry1, rx2, ry2))
        out = d / f'{page}{tag}.png'
    view.save(out)
    return {'image': str(Path(out).resolve()), 'page': page, 'view_size_px': [vw, vh],
            'region': [rx1, ry1, rx2, ry2],
            'coordinates': 'grid labels are page-normalised units 0-1000 (x right, y down); '
                           'give boxes as [x1, y1, x2, y2] in these units',
            'vessels': [{'id': v['id'], 'box': v['box']} for v in vessels]}


def render_cards(pdir: Path, start=1, count=40, cols=8, out=None, which='auto') -> dict:
    """Contact sheet of extracted cards, each labelled with its number n in the
    natural order: the n of <ACRONYM>_<n> in the export (when no card is excluded).
    ``start`` is 1-based."""
    folder = pdir / 'cards_modified' if which == 'modified' or (
        which == 'auto' and list((pdir / 'cards_modified').glob('*.png'))) else pdir / 'cards'
    files = sorted(folder.glob('*_mask_layer_*.png'), key=lambda f: natural_key(f.name))
    start = max(1, int(start))
    sel = files[start - 1:start - 1 + count]
    if not sel:
        raise LensError(f'No cards in {folder.name} from number {start} (total {len(files)})')
    cell = 220
    rows = (len(sel) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * cell, rows * (cell + 18)), 'white')
    draw = ImageDraw.Draw(sheet)
    font = _font(13)
    for k, f in enumerate(sel):
        with Image.open(f) as im:
            im = im.convert('RGB')
            im.thumbnail((cell - 8, cell - 8))
            x, y = (k % cols) * cell, (k // cols) * (cell + 18)
            sheet.paste(im, (x + (cell - im.width) // 2, y + 18 + (cell - im.height) // 2))
            draw.rectangle([x, y, x + cell - 1, y + cell + 17], outline=(200, 200, 200))
            draw.text((x + 4, y + 2), f'{start + k}', fill=(200, 0, 0), font=font)
    if out is None:
        d = pdir / VIEWS_DIR
        d.mkdir(exist_ok=True)
        out = d / f'cards_{folder.name}_{start}_{start + len(sel) - 1}.png'
    sheet.save(out)
    return {'image': str(Path(out).resolve()), 'folder': folder.name, 'total_cards': len(files),
            'cards': [{'n': start + k, 'card': f.stem} for k, f in enumerate(sel)]}


# ============================================================================
# Writing vessels and metadata
# ============================================================================

def _check_box(box, what='box'):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise LensError(f'{what} must be [x1, y1, x2, y2], got {box!r}')
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        raise LensError(f'{what} must contain numbers, got {box!r}')
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    if not (0 <= x1 and 0 <= y1 and x2 <= NORM and y2 <= NORM):
        raise LensError(f'{what} {box!r} is outside 0-{NORM} (page-normalised units)')
    if x2 - x1 < 2 or y2 - y1 < 2:
        raise LensError(f'{what} {box!r} is degenerate')
    return x1, y1, x2, y2


def refine_box(gray: np.ndarray, box_px, margin_frac=0.04) -> tuple[list, bool]:
    """Turn an approximate box around a drawing into a polygon hugging its ink.

    Ink components are kept when most of their area falls inside the box, so a
    box cut a little short still gets the whole drawing while a neighbouring
    drawing that only grazes the box is left out. Returns (polygon, found):
    with no ink in the box the polygon is the box itself and found is False.
    """
    H, W = gray.shape
    x1, y1, x2, y2 = box_px
    m = margin_frac * max(x2 - x1, y2 - y1) + 4
    cx1, cy1 = int(max(0, x1 - m)), int(max(0, y1 - m))
    cx2, cy2 = int(min(W, x2 + m)), int(min(H, y2 + m))
    rect = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    sub = gray[cy1:cy2, cx1:cx2]
    if sub.size == 0:
        return rect, False
    ink = (sub < 200).astype(np.uint8)
    k = max(3, round(min(H, W) / 400))
    ink = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    inside = np.zeros_like(ink, dtype=bool)
    inside[int(y1 - cy1):int(y2 - cy1), int(x1 - cx1):int(x2 - cx1)] = True
    box_area = (x2 - x1) * (y2 - y1)
    keep = np.zeros_like(ink, dtype=np.uint8)
    for i in range(1, n):
        comp = lab == i
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 0.002 * box_area:
            continue
        if (comp & inside).sum() / area >= 0.6:
            keep[comp] = 1
    if keep.sum() < 0.01 * box_area:
        return rect, False
    pts = cv2.findNonZero(keep)
    hull = cv2.convexHull(pts).reshape(-1, 2)
    return [[round(float(x + cx1), 1), round(float(y + cy1), 1)] for x, y in hull], True


def _append_log(pdir: Path, record: dict):
    record = {'time': datetime.now().isoformat(timespec='seconds'), **record}
    with open(pdir / EDIT_LOG, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')


def apply_page_annotation(pdir: Path, page: str, ann: dict, actor: str = 'agent',
                          refine: bool = True, force: bool = False) -> dict:
    """Write what an LLM saw on a page.

    ``ann`` is::

        {"page_fields": {"plate": "Tav. 3", "page": "45"},      # shared by every vessel
         "vessels": [{"id": 0, "number": "1"},                   # keep existing vessel 0
                     {"box": [x1, y1, x2, y2], "number": "2a"}]} # new vessel, 0-1000 units

    When "vessels" is given it is the complete list for the page, in the order
    the cards should take: existing vessels not listed are removed, and
    "vessels": [] means the page has no drawings. Without "vessels" the geometry
    is left alone and only "page_fields" (and "fields_by_id") are updated.
    """
    if not isinstance(ann, dict):
        raise LensError('annotation must be a JSON object')
    unknown = set(ann) - {'page_fields', 'vessels', 'fields_by_id', 'note'}
    if unknown:
        raise LensError(f'unknown annotation keys {sorted(unknown)}; '
                        'allowed: page_fields, vessels, fields_by_id, note')
    if page in _reviewed(pdir) and not force and 'vessels' in ann:
        raise LensError(f'Page {page} was reviewed by a person in the GUI; '
                        'its vessels are not changed without --force')
    from utils import write_polygons_sidecar
    old_polys, expansion = _polygons(pdir, page)
    meta = _read_page_meta(pdir, page)
    old_fields = meta.get('vessels', [])
    old_fields += [{}] * (len(old_polys) - len(old_fields))
    page_fields = {**meta.get('page_fields', {}), **(ann.get('page_fields') or {})}
    with Image.open(page_image_path(pdir, page)) as im:
        W, H = im.size
        gray = np.array(im.convert('L')) if refine else None

    def fields_of(item):
        return {k: v for k, v in item.items() if k not in ('id', 'box')}

    if 'vessels' in ann:
        items = ann['vessels']
        if not isinstance(items, list):
            raise LensError('"vessels" must be a list')
        new_polys, new_fields, kept, added, warnings = [], [], [], 0, []
        for n, item in enumerate(items):
            if not isinstance(item, dict) or ('id' in item) == ('box' in item):
                raise LensError(f'vessels[{n}] must have exactly one of "id" (existing) or "box" (new)')
            if 'id' in item:
                i = item['id']
                if not isinstance(i, int) or not 0 <= i < len(old_polys):
                    raise LensError(f'vessels[{n}]: no existing vessel with id {i!r} '
                                    f'(page has {len(old_polys)})')
                if i in kept:
                    raise LensError(f'vessel id {i} listed twice')
                kept.append(i)
                new_polys.append(old_polys[i])
                new_fields.append({**old_fields[i], **fields_of(item)})
            else:
                box_px = _to_px(_check_box(item['box'], f'vessels[{n}].box'), W, H)
                if refine:
                    poly, found = refine_box(gray, box_px)
                    if not found:
                        warnings.append(f'vessels[{n}] box {item["box"]}: no drawing found inside, '
                                        'kept as a plain rectangle; check it in `view`')
                else:
                    poly = [[box_px[0], box_px[1]], [box_px[2], box_px[1]],
                            [box_px[2], box_px[3]], [box_px[0], box_px[3]]]
                new_polys.append([[round(float(x), 1), round(float(y), 1)] for x, y in poly])
                new_fields.append(fields_of(item))
                added += 1
        removed = [i for i in range(len(old_polys)) if i not in kept]
        write_polygons_sidecar(pdir / 'masks', page, new_polys, expansion)
    else:
        new_polys, new_fields, kept, removed, added, warnings = (
            old_polys, old_fields, list(range(len(old_polys))), [], 0, [])
    for k, v in (ann.get('fields_by_id') or {}).items():
        i = int(k)
        if not 0 <= i < len(new_fields):
            raise LensError(f'fields_by_id: no vessel {i} after this annotation')
        new_fields[i] = {**new_fields[i], **v}

    (pdir / 'masks').mkdir(exist_ok=True)
    with open(pdir / 'masks' / f'{page}{META_SUFFIX}', 'w', encoding='utf-8') as f:
        json.dump({'page': page, 'page_fields': page_fields, 'vessels': new_fields,
                   'source': actor}, f, ensure_ascii=False, indent=1)
    _append_log(pdir, {'actor': actor, 'op': 'annotate_page', 'page': page,
                       'vessels_before': len(old_polys), 'vessels_after': len(new_polys),
                       'removed_ids': removed, 'added': added, 'warnings': warnings,
                       'annotation': ann})
    return {'page': page, 'vessels': len(new_polys), 'kept_ids': kept,
            'removed_ids': removed, 'added': added, 'warnings': warnings,
            'note': 'vessel ids are now 0..n-1 in the order given; re-run `view` to check'}


# ============================================================================
# Pipeline steps
# ============================================================================

def ingest_pdf(pdir: Path, pdf: str, split_pages=False) -> dict:
    import shutil
    from utils import PDFProcessor, PDFConfig
    pdf = Path(pdf)
    if not pdf.exists() or pdf.suffix.lower() != '.pdf':
        raise LensError(f'Not a PDF: {pdf}')
    src = pdir / 'pdf_source'
    existing = list(src.glob('*.pdf'))
    if existing:
        raise LensError(f'Project already has a PDF ({existing[0].name}); one PDF per project')
    target = src / pdf.name
    shutil.copy2(pdf, target)
    PDFProcessor(PDFConfig(output_dir=APP_DIR / 'pdf2img_outputs')).process_pdf_to_folder(
        str(target), str(pdir / 'images'), split_pages, project_name=_meta(pdir).get('project_name'))
    n = len(page_ids(pdir))
    _update_status(pdir, {'pdf_processed': True, 'pdf_count': 1,
                          'images_extracted': n, 'total_images': n})
    _append_log(pdir, {'actor': 'cli', 'op': 'ingest_pdf', 'pdf': pdf.name, 'pages': n})
    return {'pages': n}


def detect_yolo(pdir: Path, model='BasicModelv8_v01.pt', confidence=0.5, pages=None,
                force=False, rescue=None, rescue_tau=None) -> dict:
    """Run the YOLO detector. It overwrites the vessels of the pages it runs on,
    so pages reviewed by a person are skipped unless force=True.

    ``rescue`` ('axis', 'gemma', 'and', 'or'): also keep detections between 0.1
    and ``confidence`` that pass that check (lens_checks.select_detections); every
    detection's score and checks are written to masks/<page>_detect.json."""
    allp = page_ids(pdir)
    target = [resolve_page(pdir, p) for p in pages] if pages else allp
    reviewed = _reviewed(pdir)
    skipped = [p for p in target if p in reviewed and not force]
    target = [p for p in target if p not in skipped]
    if rescue:
        return _detect_with_rescue(pdir, model, confidence, target, skipped, rescue, rescue_tau)
    from utils import ModelProcessor, ModelConfig
    exts = {p: page_image_path(pdir, p).name for p in allp}
    excluded = [exts[p] for p in allp if p not in target]
    msg = ModelProcessor(ModelConfig(models_dir=APP_DIR / 'models_vision',
                                     pred_output_dir=APP_DIR / 'outputs')).apply_model_to_project(
        str(pdir / 'images'), str(pdir / 'masks'), model, float(confidence), False,
        excluded_images=excluded)
    if msg.startswith(('Error', 'Model not found', 'Images folder')):
        raise LensError(msg)
    for p in target:  # metadata was aligned to the old vessels
        (pdir / 'masks' / f'{p}{META_SUFFIX}').unlink(missing_ok=True)
    _update_status(pdir, {'model_applied': True})
    _append_log(pdir, {'actor': 'cli', 'op': 'detect_yolo', 'model': model,
                       'confidence': confidence, 'pages': target})
    return {'pages_processed': len(target), 'skipped_reviewed': skipped, 'message': msg}


def _detect_with_rescue(pdir, model_name, confidence, target, skipped, rule, tau):
    import cv2
    import lens_checks
    from ultralytics import YOLO
    from utils import write_polygons_sidecar
    tau = lens_checks.DEFAULT_TAU if tau is None else tau
    call = None
    if rule in ('gemma', 'and', 'or'):
        import functools
        import lens_vlm
        call = functools.partial(lens_vlm.call_local, max_soft_tokens=280, max_tokens=256)
    model = YOLO(str(APP_DIR / 'models_vision' / model_name))
    kept_total = rescued_total = 0
    for page in target:
        img = Image.open(page_image_path(pdir, page)).convert('RGB')
        res = model.predict(img, conf=lens_checks.LOW, retina_masks=True, verbose=False)[0]
        dets = []
        if res.masks is not None:
            for xy, sc in zip(res.masks.xy, res.boxes.conf.cpu().numpy()):
                if len(xy) < 3:
                    continue
                pts = np.array(xy, dtype=np.float32).reshape(-1, 1, 2)
                approx = cv2.approxPolyDP(pts, max(3.5, 0.007 * cv2.arcLength(pts, True)), True)
                poly = [[round(float(x), 1), round(float(y), 1)] for x, y in approx.reshape(-1, 2)]
                if len(poly) >= 3:
                    dets.append({'poly': poly, 'score': round(float(sc), 4)})
        lens_checks.select_detections(dets, img, rule=rule, tau=tau, call=call, accept=confidence)
        keep = [d['poly'] for d in dets if d['kept']]
        write_polygons_sidecar(pdir / 'masks', page, keep, expansion_px=20)
        (pdir / 'masks' / f'{page}_detect.json').write_text(json.dumps(
            {'model': model_name, 'accept': confidence, 'rescue': rule, 'tau': tau,
             'detections': [{k: v for k, v in d.items() if k != 'poly'} for d in dets]}))
        (pdir / 'masks' / f'{page}{META_SUFFIX}').unlink(missing_ok=True)
        kept_total += len(keep)
        rescued_total += sum(d['rescued'] for d in dets)
    _update_status(pdir, {'model_applied': True})
    _append_log(pdir, {'actor': 'cli', 'op': 'detect_yolo', 'model': model_name,
                       'confidence': confidence, 'rescue': rule, 'tau': tau, 'pages': target})
    return {'pages_processed': len(target), 'skipped_reviewed': skipped, 'vessels': kept_total,
            'rescued': rescued_total}


def append_outlines(pdir: Path, page: str, polys, actor='agent') -> list:
    """Add vessel outlines (page pixels) after the existing ones; returns
    their ids. Metadata of the existing vessels is untouched."""
    from utils import write_polygons_sidecar
    old, expansion = _polygons(pdir, page)
    write_polygons_sidecar(pdir / 'masks', page, old + [list(map(list, p)) for p in polys],
                           expansion_px=expansion)
    ids = list(range(len(old), len(old) + len(polys)))
    _append_log(pdir, {'actor': actor, 'op': 'append_outlines', 'page': page, 'ids': ids})
    return ids


def _area(poly) -> float:
    p = np.asarray(poly, np.float64).reshape(-1, 2)
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))


def refine_sam(pdir: Path, pages=None, force=False, ids=None, dedupe=True,
               min_kept=None) -> dict:
    """Redraw every vessel outline with SAM2 + LoRA (lens_sam). Vessel order and
    count stay the same, so LLM metadata stays aligned. Pages reviewed by a
    person are skipped unless force=True. ``ids`` ({page: [ids]}) limits the
    redrawing to those vessels. With ``dedupe`` an outline that repeats another
    (lens_checks.duplicate_outlines) is dropped afterwards. With ``min_kept``
    (e.g. 0.7) a new outline smaller than that share of the old one is
    refused: on a drawing in several pieces (a cauldron and its handle, the
    views of a lamp) SAM2 keeps only one piece."""
    import lens_sam
    from utils import write_polygons_sidecar
    target = [resolve_page(pdir, p) for p in pages] if pages else page_ids(pdir)
    reviewed = _reviewed(pdir)
    skipped = [p for p in target if p in reviewed and not force]
    done, changed_total, dropped = [], 0, {}
    for page in target:
        if page in skipped:
            continue
        polys, expansion = _polygons(pdir, page)
        if not polys:
            continue
        sel = [i for i in (range(len(polys)) if ids is None else ids.get(page, [])) if i < len(polys)]
        if not sel:
            continue
        redrawn, changed = lens_sam.refine_page(Image.open(page_image_path(pdir, page)),
                                                [polys[i] for i in sel])
        new = list(polys)
        for i, p in zip(sel, redrawn):
            if min_kept and _area(p) < min_kept * _area(polys[i]):
                changed -= 1
                continue
            new[i] = p
        write_polygons_sidecar(pdir / 'masks', page, new, expansion_px=expansion)
        if dedupe:
            import lens_checks
            gray = np.array(Image.open(page_image_path(pdir, page)).convert('L'))
            drop, notes = lens_checks.duplicate_outlines(gray, new)
            if drop:
                _drop_outlines(pdir, page, drop)
                dropped[page] = notes
        done.append(page)
        changed_total += changed
    _append_log(pdir, {'actor': 'cli', 'op': 'refine_sam', 'pages': done, 'duplicates': dropped})
    return {'pages_refined': len(done), 'outlines_changed': changed_total,
            'duplicates_dropped': sum(map(len, dropped.values())), 'duplicates': dropped,
            'skipped_reviewed': skipped}


def _drop_outlines(pdir: Path, page: str, ids):
    """Remove vessels by id, outline and metadata together."""
    from utils import write_polygons_sidecar
    polys, expansion = _polygons(pdir, page)
    keep = [i for i in range(len(polys)) if i not in set(ids)]
    write_polygons_sidecar(pdir / 'masks', page, [polys[i] for i in keep], expansion_px=expansion)
    meta_path = pdir / 'masks' / f'{page}{META_SUFFIX}'
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        v = meta.get('vessels', [])
        meta['vessels'] = [v[i] if i < len(v) else {} for i in keep]
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')


def extract_cards(pdir: Path, expansion_px=None, clean=True) -> dict:
    """Cut a card for every vessel of every page and merge LLM metadata into
    cards/mask_info.csv. Previous cards are deleted first, so the card files
    always match the current vessels."""
    from utils import MaskExtractor, MaskExtractionConfig
    cards = pdir / 'cards'
    cards.mkdir(exist_ok=True)
    stale = list(cards.glob('*_mask_layer_*.png'))
    for f in stale:
        f.unlink()
    msg = MaskExtractor(MaskExtractionConfig(pdfimg_output_dir=APP_DIR / 'pdf2img_outputs',
                                             pred_output_dir=APP_DIR / 'outputs')
                        ).extract_masks_from_project(str(pdir / 'masks'), str(cards),
                                                     default_expansion_px=expansion_px,
                                                     clean_artifacts=clean)
    if msg.startswith('Error'):
        raise LensError(msg)
    merged = _merge_metadata(pdir)
    n = len(list(cards.glob('*_mask_layer_*.png')))
    _update_status(pdir, {'cards_extracted': n})
    _append_log(pdir, {'actor': 'cli', 'op': 'extract_cards', 'cards': n})
    return {'cards': n, 'previous_cards_removed': len(stale),
            'cards_with_metadata': merged, 'message': msg}


def _merge_metadata(pdir: Path) -> int:
    csv_path = pdir / 'cards' / 'mask_info.csv'
    if not csv_path.exists():
        return 0
    df = pd.read_csv(csv_path, dtype=str).fillna('')
    rows, hit = [], 0
    cache = {}
    for _, r in df.iterrows():
        m = CARD_RE.match(str(r.get('mask_file', '')))
        extra = {}
        if m:
            page, i = m['page'], int(m['id'])
            if page not in cache:
                cache[page] = _read_page_meta(pdir, page)
            meta = cache[page]
            extra = dict(meta.get('page_fields', {}))
            if i < len(meta.get('vessels', [])):
                extra.update(meta['vessels'][i])
            if extra:
                hit += 1
        rows.append({**r.to_dict(), **{k: ('' if v is None else str(v)) for k, v in extra.items()}})
    out = pd.DataFrame(rows)
    if 'context' in out:
        # one spelling per tomb ("FSC 2003-2009, t. 168" = "T. 168"); the text
        # as printed stays in context_printed where it differs
        import lens_checks
        printed = out['context'].fillna('').astype(str)
        out['context'] = lens_checks.normalise_contexts(list(printed))
        out['context_printed'] = [p if p != c else '' for p, c in zip(printed, out['context'])]
    out.to_csv(csv_path, index=False)
    return hit


def classify_cards(pdir: Path, flip_vertical=True, flip_horizontal=True, processor=None,
                   progress=None, cancel=None) -> dict:
    """ENT/FRAG classification and automatic orientation of every card
    (writes cards_modified/ and cards_modified/classifications.csv)."""
    if processor is None:
        from utils import SecondStepProcessor, SecondStepConfig
        processor = SecondStepProcessor(SecondStepConfig(
            pred_output_dir=APP_DIR / 'outputs',
            model_path=APP_DIR / 'models_classifier' / 'model_classifier.pth'))
    if processor.model is None:
        raise LensError('Classifier model not loaded (models_classifier/model_classifier.pth)')
    processor.set_flip_options(flip_vertical, flip_horizontal)
    cards, out = pdir / 'cards', pdir / 'cards_modified'
    out.mkdir(exist_ok=True)
    files = sorted([f for f in cards.iterdir() if f.suffix.lower() in ('.png', '.jpg', '.jpeg')],
                   key=lambda f: natural_key(f.name)) if cards.exists() else []
    if not files:
        raise LensError('No cards to classify: run extract first')
    # images of cards that no longer exist (an earlier extract) would end up in the export
    current = {f.name for f in files}
    for f in out.iterdir():
        if f.suffix.lower() in ('.png', '.jpg', '.jpeg') and f.name not in current:
            f.unlink()
    results, cancelled = [], False
    for k, f in enumerate(files):
        if cancel and cancel():
            cancelled = True
            break
        if progress:
            progress(k + 1, len(files), f.stem)
        try:
            t, pos, rot, img = processor.process_image(str(f))
        except Exception as e:
            print(f'Error processing {f.name}: {e}')
            continue
        if all((t, pos, rot)) and img:
            img.save(out / f.name)
            results.append({'filename': f.name, 'type': t, 'position': pos, 'rotation': rot})
    if results:
        pd.DataFrame(results).to_csv(out / 'classifications.csv', index=False)
    counts = pd.Series([r['type'] for r in results]).value_counts().to_dict() if results else {}
    return {'count': len(results), 'types': counts, 'cancelled': cancelled}


# ============================================================================
# Export
# ============================================================================

def write_metadata_csv(df, path):
    """Write the export CSV so any reader gets one row per record: every field
    quoted, embedded line breaks flattened, UTF-8 BOM so Excel keeps accents."""
    df.replace(r'\s*[\r\n]+\s*', ' ', regex=True).to_csv(
        path, index=False, encoding='utf-8-sig', quoting=csv.QUOTE_ALL, lineterminator='\r\n')


def read_excluded_cards(cards_modified_dir) -> list:
    path = Path(cards_modified_dir) / 'excluded_cards.json'
    if not path.exists():
        return []
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, list) else data.get('excluded', [])
    except Exception as e:
        print(f'Error reading excluded_cards.json: {e}')
        return []


def _strip_ext(series):
    return series.astype(str).str.replace(r'\.(png|jpe?g)$', '', regex=True, case=False)


def export_project(pdir: Path, acronym: str, include_xlsx=False, out_dir=None) -> dict:
    """Build <acronym>.zip: cards renamed <acronym>_<n> in natural page order plus
    one metadata CSV (tabular data merged with the classifications)."""
    from utils import PDF_RENDER_DPI
    if not acronym or not acronym.replace('_', '').isalnum():
        raise LensError('Acronym is required and can only contain letters, numbers and underscores')
    cards_path, mod_path = pdir / 'cards', pdir / 'cards_modified'
    if not cards_path.exists():
        raise LensError('No cards folder found')

    combined_csv = cards_path / 'mask_info.csv'
    class_csv = mod_path / 'classifications.csv'
    merged_path = mod_path / 'merged_annotations.csv'
    if combined_csv.exists():
        try:
            combined_df = pd.read_csv(combined_csv, dtype=str)
            mod_path.mkdir(exist_ok=True)
            if class_csv.exists():
                class_df = pd.read_csv(class_csv, dtype=str)
                key_col = next((c for c in ('mask_file', 'filename') if c in combined_df.columns), None)
                if key_col and 'filename' in class_df.columns:
                    combined_df['filename_base'] = _strip_ext(combined_df[key_col])
                    class_df['filename_base'] = _strip_ext(class_df['filename'])
                    merged = pd.merge(combined_df, class_df, on='filename_base', how='left',
                                      suffixes=('', '_class'))
                    if 'filename_class' in merged.columns:
                        merged = merged.drop('filename_class', axis=1)
                    merged.drop('filename_base', axis=1).to_csv(merged_path, index=False)
                else:
                    combined_df.to_csv(merged_path, index=False)
            else:
                combined_df.to_csv(merged_path, index=False)
        except Exception as e:
            print(f'Warning: Auto-merge failed: {e}')

    export_folder = mod_path if mod_path.exists() and any(mod_path.iterdir()) else cards_path
    metadata_df = (pd.read_csv(merged_path, dtype=str) if merged_path.exists()
                   else pd.read_csv(combined_csv, dtype=str) if combined_csv.exists() else None)
    class_df = pd.read_csv(class_csv, dtype=str) if class_csv.exists() else None

    excluded_set = set(read_excluded_cards(mod_path))
    all_cards = [f for f in export_folder.iterdir() if f.suffix.lower() in ('.png', '.jpg', '.jpeg')]
    card_images = sorted([f for f in all_cards if f.name not in excluded_set],
                         key=lambda f: natural_key(f.name))
    excluded_count = len(all_cards) - len(card_images)

    exclude_cols = ['mask_file', 'filename', 'Filename', 'filename_base', 'file', 'ID', 'id',
                    'position', 'rotation']
    final_rows = []
    for idx, img_file in enumerate(card_images, 1):
        row_data = {'id': f'{acronym}_{idx}{img_file.suffix}'}
        if metadata_df is not None:
            for col in ['mask_file', 'filename', 'Filename', 'file']:
                if col in metadata_df.columns:
                    mask = metadata_df[col] == img_file.name
                    if not mask.any():
                        mask = (metadata_df[col].str.replace('.png', '').str.replace('.jpg', '')
                                .str.replace('.jpeg', '') == img_file.stem)
                    if mask.any():
                        row = metadata_df[mask].iloc[0]
                        for c in metadata_df.columns:
                            if c not in exclude_cols:
                                row_data[c] = row[c]
                        break
        if class_df is not None and 'type' not in row_data:
            for col in ['filename', 'Filename']:
                if col in class_df.columns:
                    mask = (class_df[col].str.replace('.png', '').str.replace('.jpg', '')
                            .str.replace('.jpeg', '') == img_file.stem)
                    if mask.any():
                        cr = class_df[mask].iloc[0]
                        if 'type' in cr:
                            row_data['type'] = cr['type']
                    break
        final_rows.append(row_data)

    final_df = pd.DataFrame(final_rows)
    cols = ['id'] + (['type'] if 'type' in final_df.columns else [])
    cols += sorted(c for c in final_df.columns if c not in cols)
    final_df = final_df[cols].astype(str).replace({'nan': '', 'None': ''})

    out_dir = Path(out_dir) if out_dir else Path(tempfile.mkdtemp())
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f'{acronym}.zip'
    with tempfile.TemporaryDirectory() as tmp:
        csv_tmp = Path(tmp) / f'{acronym}_metadata.csv'
        write_metadata_csv(final_df, csv_tmp)
        xlsx_tmp = Path(tmp) / f'{acronym}_metadata.xlsx'
        if include_xlsx:
            final_df.to_excel(xlsx_tmp, index=False)
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for idx, img_file in enumerate(card_images, 1):
                with Image.open(img_file) as im:
                    buf = io.BytesIO()
                    fmt = 'JPEG' if img_file.suffix.lower() in ('.jpg', '.jpeg') else 'PNG'
                    im.save(buf, format=fmt, dpi=(PDF_RENDER_DPI, PDF_RENDER_DPI))
                    zf.writestr(f'{acronym}_{idx}{img_file.suffix}', buf.getvalue())
            zf.write(csv_tmp, f'{acronym}_metadata.csv')
            if include_xlsx:
                zf.write(xlsx_tmp, f'{acronym}_metadata.xlsx')
    return {'zip_path': str(zip_path), 'total': len(all_cards), 'exported': len(card_images),
            'excluded': excluded_count, 'columns': list(final_df.columns)}
