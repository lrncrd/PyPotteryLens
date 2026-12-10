#!/usr/bin/env bash
# Start the overnight chain detached from the terminal (survives SSH logout).
#   ./launch.sh             full run, output in out/
#   ./launch.sh --limit 1   smoke test (set EXP_OUT to keep it apart)
cd "$(dirname "$0")"
OUTDIR="${EXP_OUT:-$PWD/out}"
mkdir -p "$OUTDIR"
if [ -f "$OUTDIR/overnight.pid" ] && kill -0 "$(cat "$OUTDIR/overnight.pid")" 2>/dev/null; then
    echo "already running (pid $(cat "$OUTDIR/overnight.pid"))"; exit 1
fi
EXP_OUT="$OUTDIR" nohup setsid ./run_overnight.sh "$@" > "$OUTDIR/overnight.log" 2>&1 < /dev/null &
echo $! > "$OUTDIR/overnight.pid"
echo "started pid $(cat "$OUTDIR/overnight.pid"); log: $OUTDIR/overnight.log"
