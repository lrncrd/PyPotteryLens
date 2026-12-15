#!/bin/bash
# Full pipeline on a new PDF: create, ingest, detect (+axis rescue), refine (SAM2),
# vlm read (Gemma), extract, classify, export, status.
# usage: run_pdf.sh NAME PDF   (projects go to the GUI's default projects folder)
# JSON of every step and the log go to experiments/llm_eval/out/runs/NAME/
set -u
NAME=$1; PDF=$2
cd "$(dirname "$0")/../.."
export HF_HUB_OFFLINE=1 LENS_HF_CACHE=/mnt/ssd_lavoro/LAB_AI_PC/ArchaeoVision/models_vision/gemma4
PY=/home/lcardarelli/miniconda3/envs/pypottery/bin/python
J=experiments/llm_eval/out/runs/$NAME; mkdir -p "$J"
step() { local n=$1; shift; echo "=== $(date "+%F %T") $n"; "$@" > "$J/$n.json" || { echo "FAILED $n"; cat "$J/$n.json"; exit 1; }; }
step create $PY lens_cli.py create "$NAME"
P=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['project_id'])" "$J/create.json")
echo "project $P"
step ingest $PY lens_cli.py ingest "$P" "$PDF"
step detect $PY lens_cli.py detect "$P" --force
step refine $PY lens_cli.py refine "$P" --force
step vlm $PY lens_cli.py vlm "$P" --all --mode read
step extract $PY lens_cli.py extract "$P"
step classify $PY lens_cli.py classify "$P"
step export $PY lens_cli.py export "$P" "$NAME" --xlsx
step status $PY lens_cli.py status "$P"
echo "=== $(date "+%F %T") ALL DONE"
