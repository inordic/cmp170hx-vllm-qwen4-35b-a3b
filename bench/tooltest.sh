#!/bin/bash
# tooltest.sh - does one system-prompt line fix tool eagerness? Same 600 BFCL items (same order and seeds) on production,
# without and with the line; paired compare. Runs after ram48 so the two do not disturb each other.
S=/root/tune/q4/SUMMARY.md; cd /root/qeval
while systemctl is-active -q q4-ram48; do sleep 15; done
LINE="If none of the available tools fits the request, answer directly without calling a tool."
SPEC=irrelevance:100,live_irrelevance:150,live_simple:100,live_multiple:150,multiple:100
echo "- $(date -u +%T) [tooltest] start: BFCL $SPEC, effort high, without / with system line: $LINE" >> $S
for v in base line; do
  if [ $v = line ]; then export QEVAL_TOOL_SYSTEM="$LINE"; else unset QEVAL_TOOL_SYSTEM; fi
  python3 run_eval.py run --bench bfcl --bfcl-spec $SPEC --endpoint http://127.0.0.1:18020 --model qwen4-35b-a3b \
    --tag qwen4-tool-$v --effort high --temperature 1.0 --top-p 0.95 --top-k 20 --out /root/qeval/results \
    --concurrency 8 --budget-min 60 > /root/tune/q4/r/tooltest-$v.log 2>&1
  f=/root/qeval/results/qwen4-tool-$v/high/bfcl.summary.json
  line=$(python3 -c "import json;d=json.load(open(\"$f\"));print(\" \".join(f\"{k} {v[\"correct\"]}/{v[\"n\"]}\" for k,v in d[\"by_subset\"].items()))" 2>&1)
  echo "- $(date -u +%T) [tooltest] $v: $line" >> $S
done
unset QEVAL_TOOL_SYSTEM
python3 run_eval.py compare results/qwen4-tool-base/high results/qwen4-tool-line/high --labels base,line \
  --json-out results/compare_tool_base_vs_line.json > results/compare_tool_base_vs_line.txt 2>&1
echo "- $(date -u +%T) [tooltest] TOOLTEST DONE, compare: /root/qeval/results/compare_tool_base_vs_line.txt" >> $S
