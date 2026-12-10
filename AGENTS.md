# PyPotteryLens for LLM agents

PyPotteryLens turns a scanned publication (PDF) into one image per pottery
drawing ("card") plus a metadata table. People use the web GUI (`app.py`);
agents use `lens_cli.py`, which does the same work on the same project folders.

Run everything from this folder, in the environment that has
`requirements.txt` installed (e.g. `conda run -n pypottery python lens_cli.py ...`).
Each command prints one JSON object on stdout (`"ok": true|false`); logs go to
stderr. Projects live in `./projects` (or `--root DIR`, or `$LENS_PROJECTS_ROOT`).
A project can be named by its id, a unique prefix of it, or its folder path; a
page by its id (`PDG_page_12`) or the number at its end (`12`).

## Workflow

```bash
python lens_cli.py create "Site X 1962"            # -> project_id
python lens_cli.py ingest SITE path/to/book.pdf    # one image per page
python lens_cli.py status SITE                     # counts + next_step, at any time
python lens_cli.py pages SITE --pending            # pages not yet annotated
```

Then, for each page (or let a vision model do it, see `vlm` below):

1. `view SITE PAGE` writes a PNG and returns its path. Open the image. It has a
   light-blue grid labelled 0–1000 on both axes: **all coordinates are page
   units 0–1000** (x right, y down), whatever the image size. Vessels already on
   the page (from `detect` or earlier passes) are coloured shapes with their id
   on a coloured tag.
2. To read small catalogue numbers, zoom: `view SITE PAGE --region x1 y1 x2 y2`
   (grid labels stay in page units, so boxes read off a zoom are valid as-is).
3. Write the page with `annotate SITE PAGE --data '<json>'` (or `--json file`):

```json
{"page_fields": {"page": "27", "plate": "Tav. 8"},
 "vessels": [
   {"id": 0, "number": "1", "context": "tomba 26"},
   {"box": [545, 215, 850, 330], "number": "2", "context": "tomba 26"}
 ]}
```

- `vessels` is the **complete** list for the page, in catalogue order. Each item
  is either `{"id": k, ...}` (keep existing vessel k) or `{"box": [x1,y1,x2,y2], ...}`
  (new vessel). Existing vessels not listed are removed. `"vessels": []` = no drawings.
- Boxes can be approximate: they are snapped to the ink of the drawing (a
  drawing slightly cut by the box is still taken whole). `--no-refine` keeps rectangles.
- Every other key of a vessel is a metadata column (free names; keep them
  consistent across pages). `page_fields` apply to every vessel of the page.
- Without `vessels`, only `page_fields` (and `fields_by_id: {"2": {...}}`) are updated.
- After writing, ids become 0..n-1 in the order given. `view` again to check.
- Pages a person marked as reviewed in the GUI are refused unless `--force`.

What counts as a vessel: one pottery drawing (profile, section and views of the
same object). Not scale bars, captions, isolated numbers; metal objects, maps
and photographs only if the user wants them. A drawing nested inside another is
its own vessel. When two vessels are merged into one shape, drop that id and
give one box per vessel.

Then:

```bash
python lens_cli.py extract SITE        # cut cards; metadata merged into cards/mask_info.csv
python lens_cli.py classify SITE       # ENT/FRAG + orientation (cards_modified/)
python lens_cli.py cards SITE --start 1 --count 40   # contact sheet, labelled like the export ids
python lens_cli.py export SITE ACRONYM [--xlsx]      # projects/<id>/exports/ACRONYM.zip
```

`extract` rebuilds all cards from the current vessels (old card files are
deleted), so re-run it, and then `classify`, after any change to pages.
`status` says when cards or classifications are stale.

## Optional: detector first

`detect SITE [PAGES...]` runs the YOLO model. It is fast and good at outlines but
merges touching drawings and catches stray marks; reviewing its output (step 3,
keeping good ids) is usually cheaper and more precise than boxing from scratch.
It overwrites the vessels and LLM metadata of the pages it runs on.

## Recommended: YOLO segments, a vision model reads the pages

```bash
python lens_cli.py detect SITE                 # YOLO + axis rescue of low-confidence vessels
python lens_cli.py refine SITE                 # SAM2 + LoRA redraws the outlines
python lens_cli.py vlm SITE --all --mode read  # Gemma 4 (local): page data, never the outlines
python lens_cli.py extract SITE                # cards + data in cards/mask_info.csv
python lens_cli.py classify SITE
python lens_cli.py export SITE --acronym SITE
```

`detect` keeps YOLO detections >= 0.5 and rescues those between 0.1 and 0.5 that
have a vertical axis line (`--rescue none` for the GUI behaviour); scores and
checks per detection go to `masks/<page>_detect.json`.

`refine` redraws every outline with SAM2.1-large + ArchaeoVision's LoRA (box +
centre prompt); weights from `LENS_SAM2_CKPT` / `LENS_SAM2_LORA`, by default in
`../ArchaeoVision`. Evaluation (CALES, CRUST, PDG): YOLO F1 95.6, + axis rescue +
SAM2 96.5 (+1.0, CI 0.1-2.0).

`--mode read` also checks the page: catalogue numbers with no outline, outlines
that are not pottery or hold two drawings. Flagged pages get a `check` column in
`cards/mask_info.csv`: review those first (in the evaluation a quarter of the pages
were flagged and they held about half of YOLO's misses).

`--mode read` shows the model the YOLO outlines and asks only for the page data:
page, plate, figure, catalogue number, group letter, context (tomb, layer...)
from the caption, and scale. Add fields with `--field "name=description"` and
publication-specific hints with `--prompt`. The geometry is never touched, so it
also runs on pages a person reviewed. In the evaluation in
`experiments/llm_eval` (244 gold pages) YOLO found vessels better (F1 90) than
Gemma 4 boxing them itself (81-85), hence this split.

## Optional: a vision model does the pages

`vlm SITE --pending` sends each page to a multimodal model, local (Gemma 4 12B,
8-bit, default) or on an OpenAI-compatible endpoint, and writes its answer
through the same `annotate` path. `--mode read` only reads data (above),
`--mode detect` boxes from scratch, `--mode review` checks existing vessels,
`auto` (default) picks detect or review by whether the page has vessels. The
local backend uses Gemma's 1120 image-token budget (`--image-tokens`): at the
default 280 it saw too little and found twice the false positives.

```bash
export LENS_VLM_BASE_URL=https://openrouter.ai/api/v1   # or a local vLLM / llama.cpp server
export LENS_VLM_MODEL=<vision-model-id>                # any model that accepts images
export LENS_VLM_API_KEY=...
python lens_cli.py vlm SITE 12 13 --dry-run      # proposal + preview PNG only, nothing written
python lens_cli.py vlm SITE --pending --field "context=tomb or context number in the caption"
```

`--coords pixel` for models that answer in pixels of the image they were sent
(e.g. Qwen2.5-VL) instead of 0–1000. Proposals and previews are kept in
`projects/<id>/llm_views/<page>_proposal.{json,png}`.

## Traceability

Every change made through the CLI is appended to `projects/<id>/edits.jsonl`
(time, actor, page, ids removed/added, the annotation itself). Pass
`--actor "agent:<model>"` to `annotate` so the record says who did it.
