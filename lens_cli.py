#!/usr/bin/env python
"""PyPotteryLens from the command line, for LLM agents and scripts.

Every command prints one JSON object on stdout ({"ok": true, ...} or
{"ok": false, "error": ...}, exit code 1); progress and library logs go to
stderr. See AGENTS.md for the workflow.

    python lens_cli.py status PROJECT
    python lens_cli.py view PROJECT PAGE            # PNG to look at, with a 0-1000 grid
    python lens_cli.py annotate PROJECT PAGE --data '{"vessels": [...]}'
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys

import lens_core as core


def _load_json(args):
    if args.data is not None:
        text = args.data
    elif args.json == '-':
        text = sys.stdin.read()
    elif args.json:
        with open(args.json, encoding='utf-8') as f:
            text = f.read()
    else:
        raise core.LensError('give the annotation with --data JSON, --json FILE or --json -')
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise core.LensError(f'annotation is not valid JSON: {e}')


def _pages(pdir, args):
    if getattr(args, 'all', False):
        return core.page_ids(pdir)
    if getattr(args, 'pending', False):
        return [p['page'] for p in core.list_pages(pdir) if not p['has_metadata']]
    if not args.pages:
        raise core.LensError('give page ids, or --all / --pending')
    return [core.resolve_page(pdir, p) for p in args.pages]


def run(args) -> dict:
    root = args.root
    c = args.cmd
    if c == 'projects':
        return {'projects': core.list_projects(root)}
    if c == 'create':
        return core.create_project(args.name, args.description, root)

    pdir = core.project_dir(args.project, root)
    if c == 'status':
        return core.status(pdir)
    if c == 'ingest':
        return core.ingest_pdf(pdir, args.pdf, args.split)
    if c == 'pages':
        pages = core.list_pages(pdir)
        if args.pending:
            pages = [p for p in pages if not p['has_metadata']]
        return {'pages': pages}
    if c == 'view':
        page = core.resolve_page(pdir, args.page)
        return core.render_page(pdir, page, out=args.out, region=args.region,
                                max_side=args.max_side, grid=not args.no_grid,
                                overlay=not args.no_overlay)
    if c == 'vessels':
        return core.get_vessels(pdir, core.resolve_page(pdir, args.page))
    if c == 'annotate':
        page = core.resolve_page(pdir, args.page)
        return core.apply_page_annotation(pdir, page, _load_json(args), actor=args.actor,
                                          refine=not args.no_refine, force=args.force)
    if c == 'refine':
        return core.refine_sam(pdir, args.pages or None, args.force)
    if c == 'detect':
        return core.detect_yolo(pdir, args.model, args.confidence, args.pages or None, args.force,
                                rescue=None if args.rescue == 'none' else args.rescue,
                                rescue_tau=args.rescue_tau)
    if c == 'vlm':
        import lens_vlm
        results, errors = [], []
        pages = _pages(pdir, args)
        backend = args.backend or ('openai' if args.base_url or os.environ.get('LENS_VLM_BASE_URL')
                                   else 'local')
        for k, page in enumerate(pages, 1):
            try:
                results.append(lens_vlm.annotate_page(
                    pdir, page, mode=args.mode, fields=args.field, extra_prompt=args.prompt,
                    backend=backend, base_url=args.base_url, model=args.model,
                    apply=not args.dry_run, coords=args.coords, box_order=args.box_order,
                    max_side=args.max_side, grid=False if args.no_grid else None,
                    quant=args.quant, include_other=args.include_other,
                    force=args.force, refine=not args.no_refine,
                    image_tokens=args.image_tokens, recover=not args.no_recover))
                state = 'done'
            except Exception as e:  # one bad page must not stop the batch
                errors.append({'page': page, 'error': f'{type(e).__name__}: {e}'})
                state = 'error'
            print(f'[vlm] {k}/{len(pages)} {page}: {state}', file=sys.stderr)
        out = {'results': results, 'errors': errors}
        # drawings read mode added: SAM2 redraws their ink-snapped outlines
        added = {r['page']: r['added_ids'] for r in results if r.get('added_ids')}
        if added:
            out['added'] = sum(map(len, added.values()))
            if not args.no_sam:
                lens_vlm.unload_local()
                try:
                    out['refined'] = core.refine_sam(pdir, list(added), args.force, ids=added,
                                                    dedupe=False, min_kept=0.7)
                except Exception as e:  # no sam2 / weights: keep the ink outlines
                    out['refined'] = {'error': f'{type(e).__name__}: {e}'}
        return out
    if c == 'extract':
        return core.extract_cards(pdir, args.expansion, not args.no_clean)
    if c == 'classify':
        return core.classify_cards(pdir, not args.no_flip_v, not args.no_flip_h)
    if c == 'cards':
        return core.render_cards(pdir, args.start, args.count, out=args.out)
    if c == 'export':
        return core.export_project(pdir, args.acronym, args.xlsx, args.out or pdir / 'exports')
    raise core.LensError(f'unknown command {c}')


def build_parser():
    p = argparse.ArgumentParser(prog='lens_cli.py', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', help='projects folder (default: ./projects or $LENS_PROJECTS_ROOT)')
    sub = p.add_subparsers(dest='cmd', required=True)

    sub.add_parser('projects', help='list projects')
    s = sub.add_parser('create', help='create a project')
    s.add_argument('name')
    s.add_argument('--description', default='')

    def proj(name, help):
        s = sub.add_parser(name, help=help)
        s.add_argument('project', help='project id, unique id prefix, or folder')
        return s

    proj('status', 'where the project stands and the next step')
    s = proj('ingest', 'convert a PDF into page images')
    s.add_argument('pdf')
    s.add_argument('--split', action='store_true', help='split double-page scans')
    s = proj('pages', 'pages with vessel counts and review state')
    s.add_argument('--pending', action='store_true', help='only pages without metadata')

    s = proj('view', 'render a page (or a zoomed region) as PNG with a 0-1000 grid')
    s.add_argument('page')
    s.add_argument('--region', type=float, nargs=4, metavar=('X1', 'Y1', 'X2', 'Y2'),
                   help='zoom on this region, page units 0-1000')
    s.add_argument('--max-side', type=int, default=1600)
    s.add_argument('--no-grid', action='store_true')
    s.add_argument('--no-overlay', action='store_true', help='hide existing vessels')
    s.add_argument('--out')

    s = proj('vessels', 'vessels of a page: id, box (0-1000), fields')
    s.add_argument('page')

    s = proj('annotate', 'write the vessels and data of a page (see AGENTS.md)')
    s.add_argument('page')
    s.add_argument('--data', help='annotation JSON as a string')
    s.add_argument('--json', help='annotation JSON file, or - for stdin')
    s.add_argument('--actor', default='agent', help='who made it, written to edits.jsonl')
    s.add_argument('--no-refine', action='store_true', help='keep boxes as rectangles')
    s.add_argument('--force', action='store_true', help='also on pages reviewed by a person')

    s = proj('refine', 'redraw vessel outlines with SAM2 + LoRA (after detect, before extract)')
    s.add_argument('pages', nargs='*')
    s.add_argument('--force', action='store_true', help='also pages reviewed by a person')

    s = proj('detect', 'YOLO detection (overwrites vessels of the pages it runs on)')
    s.add_argument('pages', nargs='*')
    s.add_argument('--model', default='BasicModelv8_v01.pt')
    s.add_argument('--confidence', type=float, default=0.5)
    s.add_argument('--rescue', choices=['none', 'axis', 'gemma', 'and', 'or'], default='axis',
                   help='keep detections between 0.1 and --confidence that pass this check '
                        '(default axis: a vertical axis line; none = plain threshold as in the GUI)')
    s.add_argument('--rescue-tau', type=float, help='axis threshold for --rescue axis/and/or')
    s.add_argument('--force', action='store_true')

    s = proj('vlm', 'let a vision LLM annotate pages (OpenAI-compatible endpoint)')
    s.add_argument('pages', nargs='*')
    s.add_argument('--all', action='store_true')
    s.add_argument('--pending', action='store_true', help='pages without metadata yet')
    s.add_argument('--mode', choices=['auto', 'detect', 'review', 'read'], default='auto',
                   help='read = keep the segmentation, only read page data (recommended after detect)')
    s.add_argument('--backend', choices=['local', 'openai'],
                   help='local = transformers in this process (default unless a base URL is set); '
                        'openai = OpenAI-compatible endpoint')
    s.add_argument('--model', help='default $LENS_VLM_MODEL, local: google/gemma-4-12B-it')
    s.add_argument('--image-tokens', type=int, choices=[70, 140, 280, 560, 1120],
                   help='local backend: Gemma image-token budget (default 1120)')
    s.add_argument('--quant', type=int, choices=[4, 8, 16], default=8,
                   help='local backend: bitsandbytes bits (16 = no quantisation)')
    s.add_argument('--base-url', help='openai backend: default $LENS_VLM_BASE_URL or OpenRouter')
    s.add_argument('--box-order', choices=['xyxy', 'yxyx'],
                   help='order the model gives box coordinates in (default: yxyx local, xyxy openai)')
    s.add_argument('--max-side', type=int, help='longest side of the image sent to the model')
    s.add_argument('--no-grid', action='store_true',
                   help='send the page without the coordinate grid (always off for local)')
    s.add_argument('--include-other', action='store_true',
                   help='also box non-ceramic finds (metal objects, beads...)')
    s.add_argument('--field', action='append', default=[],
                   help='extra field, "name=description" (repeatable)')
    s.add_argument('--prompt', default='', help='notes on this publication')
    s.add_argument('--no-recover', action='store_true',
                   help='read mode: do not box the drawings the page check finds without an outline')
    s.add_argument('--no-sam', action='store_true',
                   help='read mode: keep the ink outlines of recovered drawings (no SAM2 redraw)')
    s.add_argument('--coords', choices=['norm1000', 'pixel'], default='norm1000',
                   help='coordinates the model answers in')
    s.add_argument('--dry-run', action='store_true', help='write proposal + preview only')
    s.add_argument('--no-refine', action='store_true')
    s.add_argument('--force', action='store_true')

    s = proj('extract', 'cut the cards and merge metadata into cards/mask_info.csv')
    s.add_argument('--expansion', type=int, help='padding around each polygon, px')
    s.add_argument('--no-clean', action='store_true')

    s = proj('classify', 'ENT/FRAG classification and orientation')
    s.add_argument('--no-flip-v', action='store_true')
    s.add_argument('--no-flip-h', action='store_true')

    s = proj('cards', 'contact sheet of extracted cards')
    s.add_argument('--start', type=int, default=1, help='first card number (1-based)')
    s.add_argument('--count', type=int, default=40)
    s.add_argument('--out')

    s = proj('export', 'ZIP of cards + metadata CSV')
    s.add_argument('acronym')
    s.add_argument('--xlsx', action='store_true')
    s.add_argument('--out', help='output folder (default: project/exports)')
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    out = sys.stdout
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = run(args)
        payload = {'ok': True, **result}
        code = 0
    except core.LensError as e:
        payload, code = {'ok': False, 'error': str(e)}, 1
    except Exception as e:  # keep stdout parseable whatever happens
        payload, code = {'ok': False, 'error': f'{type(e).__name__}: {e}'}, 1
    out.write(json.dumps(payload, ensure_ascii=False, indent=1, default=str) + '\n')
    return code


if __name__ == '__main__':
    sys.exit(main())
