#!/bin/bash
# Haiku read mode over the whole library through Anthropic batches. Usage: run_full.sh ROOT STATE VESSELS_CSV [SHARDS]
# collect (SHARDS processes) with the submitter alongside, again until no question is left, then final.
R=$1; ST=$2; V=$3; N=${4:-6}
PB=/home/lcardarelli/miniconda3/envs/pypottery/bin/python; PA=/home/lcardarelli/miniconda3/envs/mineru4/bin/python
cd "$(dirname "$0")"; mkdir -p "$ST/logs"
for round in 1 2 3 4; do
  echo "$(date '+%F %T') round $round collect" >> "$ST/run.log"
  for ((i=0; i<N; i++)); do SHARD=$i/$N $PB library_batch.py collect "$R" "$ST" "$V" > "$ST/logs/collect_${round}_$i.log" 2>&1 & done
  sleep 20
  $PA -I anthropic_batch.py run "$ST" >> "$ST/logs/submit.log" 2>&1
  wait
  left=$(ls "$ST/pending" | grep -c '\.json$')
  echo "$(date '+%F %T') round $round done, questions still pending: $left" >> "$ST/run.log"
  # the submitter may have ended before the last questions came: send them
  [ "$left" != 0 ] && $PA -I anthropic_batch.py run "$ST" >> "$ST/logs/submit.log" 2>&1
  # a new collect asks nothing new when every answer is cached: stop
  new=$(grep -h "questions without answer" "$ST"/logs/collect_${round}_*.log | awk '{s+=$7} END {print s+0}')
  echo "$(date '+%F %T') round $round questions without answer at collect: $new" >> "$ST/run.log"
  [ "$new" = 0 ] && break
done
echo "$(date '+%F %T') final" >> "$ST/run.log"
for ((i=0; i<N; i++)); do SHARD=$i/$N $PB library_batch.py final "$R" "$ST" "$V" > "$ST/logs/final_$i.log" 2>&1 & done
wait
echo "$(date '+%F %T') ALL DONE" >> "$ST/run.log"
