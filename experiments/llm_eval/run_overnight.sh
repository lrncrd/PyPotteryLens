#!/usr/bin/env bash
# Overnight chain: YOLO -> Gemma 4 (280 tokens) -> SAM2 -> first report
#                  -> Gemma 4 (1120 tokens) -> SAM2 -> final report.
# Every step resumes where it stopped (one JSON per page), so the chain can be
# relaunched at any time. A failed step does not stop the chain.
cd "$(dirname "$0")"
PY=/home/lcardarelli/miniconda3/envs/pypottery/bin/python
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LENS_HF_CACHE=/mnt/ssd_lavoro/LAB_AI_PC/ArchaeoVision/models_vision/gemma4
export EXP_OUT="${EXP_OUT:-$PWD/out}"
EXTRA="$*"    # e.g. --limit 1 for a smoke test

run() {
    echo "=== $(date '+%F %T') START $*"
    "$PY" "$@" $EXTRA
    local rc=$?
    echo "=== $(date '+%F %T') END $1 (exit $rc)"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed 's/^/    GPU used: /'
}

run step1_yolo.py
run step2_gemma.py --tokens 280
run step2_gemma.py --tokens 280            # second pass: pages that hit out-of-memory
run step3_sam2.py --sources yolo gemma280_snap
run step4_eval.py                          # first report: usable even if the rest fails
run step2_gemma.py --tokens 1120
run step2_gemma.py --tokens 1120
run step3_sam2.py --sources gemma1120_snap
run step4_eval.py
echo "=== $(date '+%F %T') ALL DONE"
