#!/bin/bash
# After q4-post: does effort change tool eagerness? BFCL irrelevance + live_irrelevance at xhigh and off.
S=/root/tune/q4/SUMMARY.md
while systemctl is-active -q q4-post; do sleep 20; done
cd /root/qeval
for eff in xhigh off; do
  python3 run_eval.py run --bench bfcl --bfcl-spec irrelevance:100,live_irrelevance:150 \
    --endpoint http://127.0.0.1:18020 --model qwen4-35b-a3b --tag qwen4-w8a8 --effort "$eff" \
    --temperature 1.0 --top-p 0.95 --top-k 20 --out /root/qeval/results --suffix _irr \
    --concurrency 8 --budget-min 25 > /root/tune/q4/r/irr-$eff.log 2>&1
  f=/root/qeval/results/qwen4-w8a8/$eff/bfcl_irr.summary.json
  line=$(python3 -c "import json,sys;d=json.load(open('$f'));print(' '.join(f\"{k} {v['correct']}/{v['n']}\" for k,v in d['by_subset'].items()))" 2>&1)
  echo "- $(date -u +%T) [irr] effort $eff: $line" >> $S
done
echo "IRR DONE" >> $S
