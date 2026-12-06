#!/bin/bash
# stall.sh NAME ENV - 10x 4K and 10x 16K fresh prefills on a running server; TTFT spread + disk reads of EngineCore
N=$1; ENVF=/etc/qwen4/$2.env; S=/root/tune/q4/SUMMARY.md; cd /root/tune
REUSE=1 /root/tune/q4/round.sh $N $ENVF startonly || exit 2
pid=$(pgrep -f "^VLLM::EngineCore" | head -1); [ -z "$pid" ] && pid=$(pgrep -f EngineCore | head -1)
rb() { awk "/^read_bytes/{print \$2}" /proc/$pid/io; }
for sz in 4096 16384; do
  r0=$(rb); out=$(PERF_SIZES=$sz /opt/qwen4/venv/bin/python -I perf_exact.py $N 18020 $(grep ^MODEL= $ENVF | cut -d= -f2) 10 16 2>&1); r1=$(rb)
  echo "$out" >> /root/tune/q4/r/$N-stall.txt
  echo "$out" | grep "^{" | python3 -c "
import sys, json, statistics as st
t=[json.loads(l)[\"ttft\"] for l in sys.stdin]
print(f\"stall $sz x{len(t)}: TTFT median {st.median(t):.2f} s, min {min(t):.2f}, max {max(t):.2f}, runs >1.5x median: {sum(x>1.5*st.median(t) for x in t)} | EngineCore disk read {($r1-$r0)/1e9:.2f} GB\")" | sed "s/^/- $(date -u +%T) [$N] /" >> $S
done
