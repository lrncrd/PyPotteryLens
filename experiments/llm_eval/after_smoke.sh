#!/usr/bin/env bash
# Wait for the smoke test to end, then start the full run if its first steps worked.
cd "$(dirname "$0")"
S=out_smoke
while kill -0 "$(cat $S/overnight.pid)" 2>/dev/null; do sleep 30; done
ok=1
grep -q "END step1_yolo.py (exit 0)" $S/overnight.log || ok=0
grep -q "END step2_gemma.py (exit 0)" $S/overnight.log || ok=0
[ "$(ls $S/preds/gemma280_snap/*/*.json 2>/dev/null | wc -l)" -ge 3 ] || ok=0
if [ $ok = 1 ]; then
    echo "$(date '+%F %T') smoke test ok: starting the full run"
    ./launch.sh
else
    echo "$(date '+%F %T') smoke test FAILED: full run not started, see $S/overnight.log" | tee SMOKE_FAILED.txt
fi
