#!/bin/bash
# Chain for the detector checks: waits for step5b (Gemma), then evaluates,
# segments every variant with SAM2 LoRA and evaluates again.
cd "$(dirname "$0")"
PY=/home/lcardarelli/miniconda3/envs/pypottery/bin/python
export HF_HUB_OFFLINE=1
while pgrep -f "^[^ ]*python[0-9.]* step5b_gemma.py" >/dev/null; do sleep 30; done
echo "=== $(date '+%F %T') step5b finished"
$PY step5b_gemma.py || exit 1          # resumes anything left (no-op if complete)
$PY step5c_eval.py > /dev/null || exit 1
SRC=$(ls out/preds | grep '^chk_' | grep -v '+sam')
$PY step3_sam2.py --sources $SRC --settings sam_lora_pt --projects CALES CRUST PDG QF || exit 1
$PY step5c_eval.py
echo "=== $(date '+%F %T') ALL DONE"
