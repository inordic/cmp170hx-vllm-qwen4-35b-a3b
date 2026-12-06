#!/bin/bash
# final.sh BASE_ENV TAG - production candidate: start, warm-up, full round, quality suite (localhost only)
B=$1; TAG=$2; S=/root/tune/q4/SUMMARY.md; cd /etc/qwen4
sed "/^#/d" $B.env | grep -v "^SERVED=" > final.env
echo "SERVED=qwen4-35b-a3b" >> final.env
/root/tune/q4/round.sh final /etc/qwen4/final.env startonly || exit 2
python3 /opt/qwen4/warmup.py 18020 > /root/tune/q4/r/final-warmup1.txt 2>&1; echo "- $(date -u +%T) [final] warm-up 1: $(tail -1 /root/tune/q4/r/final-warmup1.txt)" >> $S
python3 /opt/qwen4/warmup.py 18020 > /root/tune/q4/r/final-warmup2.txt 2>&1; echo "- $(date -u +%T) [final] warm-up 2: $(tail -1 /root/tune/q4/r/final-warmup2.txt)" >> $S
REUSE=1 /root/tune/q4/round.sh final /etc/qwen4/final.env full
python3 /root/tune/q4/effort_check.py 18020 2>&1 | tail -1 | sed "s/^/- $(date -u +%T) [final] /" >> $S
python3 /root/tune/q4/vision_check.py 18020 >/dev/null 2>&1; /opt/qwen4/venv/bin/python /root/tune/q4/vision_check.py 18020 2>&1 | tail -1 | sed "s/^/- $(date -u +%T) [final] /" >> $S
curl -s http://127.0.0.1:18020/v1/models | python3 -c "import json,sys; print(\"- [final] models:\", [m[\"id\"] for m in json.load(sys.stdin)[\"data\"]])" >> $S
python3 /root/tune/q4/agent_check.py 18020 2 4 > /root/tune/q4/r/final-agent.txt 2>&1
grep -E "^[|] |^TOTAL|AGENT CHECK" /root/tune/q4/r/final-agent.txt | sed "s/^/- $(date -u +%T) [final] agent: /" >> $S
BFCL_SPEC="simple_python:100,multiple:100,parallel:100,parallel_multiple:100,irrelevance:100,live_simple:100,live_multiple:150,live_parallel:16,live_parallel_multiple:24,live_irrelevance:150,multi_turn_base:100,multi_turn_miss_func:30,multi_turn_miss_param:30,multi_turn_long_context:30" \
  SUITE_MIN=165 B_EVALPLUS=25 B_BFCL=48 B_LCB=55 B_LONGCTX=30 /root/tune/q4/quality.sh $TAG
echo "FINAL DONE" >> $S
