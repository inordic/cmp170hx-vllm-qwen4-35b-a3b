#!/bin/bash
# EvalPlus + BFCL on the uncensored production build (resumes items already done), then the paired compare.
S=/root/tune/q4/SUMMARY.md
log() { echo "- $(date -u +%T) [unc-q] $*" >> $S; }
cd /root/qeval
ENDPOINT=http://127.0.0.1:18020 KEY_FILE=/root/llm-api-key MODEL=qwen4-35b-a3b TAG=qwen4-unc REASONING_EFFORT=high \
  CONCURRENCY=8 OUT=/root/qeval/results PHASES="evalplus bfcl" SUITE_MIN=90 B_EVALPLUS=30 B_BFCL=50 ./run_tonight.sh > /root/tune/q4/quality-unc2.log 2>&1
grep "summary" /root/tune/q4/quality-unc2.log | while read -r l; do log "$l"; done
python3 run_eval.py compare results/qwen4-w8a8/high results/qwen4-unc/high --labels qwen4-stock,qwen4-unc \
  --json-out results/compare_qwen4_unc.json > results/compare_qwen4_unc.txt 2>&1
log "compare written: /root/qeval/results/compare_qwen4_unc.txt"
echo "UNC QUALITY DONE" >> $S
