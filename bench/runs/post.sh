#!/bin/bash
# post.sh - after the quality suite: production switch, EvalPlus at xhigh, agent check x5 on production
S=/root/tune/q4/SUMMARY.md
while systemctl is-active -q q4-final; do sleep 20; done
/root/tune/q4/prod.sh
cd /root/qeval
ENDPOINT=http://127.0.0.1:18020 KEY_FILE=/root/llm-api-key MODEL=qwen4-35b-a3b TAG=qwen4-w8a8 REASONING_EFFORT=xhigh \
  CONCURRENCY=8 OUT=/root/qeval/results PHASES=evalplus SUITE_MIN=30 B_EVALPLUS=28 ./run_tonight.sh > /root/tune/q4/quality-xhigh.log 2>&1
echo "- $(date -u +%T) [xhigh] $(grep "summary" /root/tune/q4/quality-xhigh.log | tail -1 | cut -c1-200)" >> $S
python3 run_eval.py compare results/qwen4-w8a8/high results/qwen4-w8a8/xhigh --labels qwen4-high,qwen4-xhigh > results/compare_qwen4_efforts.txt 2>&1
python3 /root/tune/q4/agent_check.py 18020 5 4 > /root/tune/q4/r/prod-agent.txt 2>&1
grep -E "^[|] |^TOTAL|AGENT CHECK" /root/tune/q4/r/prod-agent.txt | sed "s/^/- $(date -u +%T) [prod] agent x5: /" >> $S
python3 /root/tune/q4/effort_check.py 18020 2>&1 | tail -1 | sed "s/^/- $(date -u +%T) [prod] /" >> $S
echo "POST DONE" >> $S
