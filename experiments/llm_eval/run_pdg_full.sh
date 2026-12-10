#!/bin/bash
# Full agent pipeline on a copy of the PDG project (out/pdg_full), every page
# automatic (--force also redoes the 4 pages a person reviewed in the GUI).
cd "$(dirname "$0")/../.."
export LENS_PROJECTS_ROOT="$PWD/experiments/llm_eval/out/pdg_full" HF_HUB_OFFLINE=1 \
       LENS_HF_CACHE=/mnt/ssd_lavoro/LAB_AI_PC/ArchaeoVision/models_vision/gemma4
PY=/home/lcardarelli/miniconda3/envs/pypottery/bin/python
J=$LENS_PROJECTS_ROOT/json; mkdir -p $J
step() { local n=$1; shift; echo "=== $(date "+%F %T") $n"; "$@" > $J/$n.json || { echo "FAILED $n"; exit 1; }; }
step detect  $PY lens_cli.py detect PDG --force
step refine  $PY lens_cli.py refine PDG --force
step vlm     $PY lens_cli.py vlm PDG --all --mode read
step extract $PY lens_cli.py extract PDG
step classify $PY lens_cli.py classify PDG
step export  $PY lens_cli.py export PDG PDG --xlsx
step status  $PY lens_cli.py status PDG
echo "=== $(date '+%F %T') ALL DONE"
