#!/bin/bash
# Data run now (prod up), then the training night right after, not before 22:00 UTC (23:00 Danish time).
S=/root/tune/q4/SUMMARY.md; D=/root/drafter
/bin/bash $D/night_gen.sh
rows=$(wc -l < $D/data-n1.jsonl 2>/dev/null || echo 0)
if (( rows < 2000 )); then
  echo "- $(date -u +%T) [drafter-run] only $rows rows of data, training NOT started" >> $S; exit 1
fi
t=$(date -d "2026-12-05 22:00 UTC" +%s); n=$(date +%s)
(( n < t )) && { echo "- $(date -u +%T) [drafter-run] $rows rows; training waits until 22:00 UTC" >> $S; sleep $(( t - n )); }
/bin/bash $D/night_train.sh
