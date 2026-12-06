#!/bin/bash
# quality.sh TAG - full qeval suite on whatever qwen4-server runs now (localhost:18020), then its score table.
set -u
TAG=$1; S=/root/tune/q4/SUMMARY.md; cd /root/qeval
log() { echo "- $(date -u +%T) $*" | tee -a $S; }
curl -sf -o /dev/null http://127.0.0.1:18020/health || { log "[quality $TAG] server not healthy"; exit 2; }
M=$(curl -s http://127.0.0.1:18020/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
log "[quality $TAG] start, model $M, env $(readlink /etc/qwen4/active.env)"
ENDPOINT=http://127.0.0.1:18020 KEY_FILE=/root/llm-api-key MODEL=$M TAG=$TAG REASONING_EFFORT=${EFFORT:-high} \
  CONCURRENCY=8 LONGCTX_CONCURRENCY=4 OUT=/root/qeval/results \
  SUITE_MIN=${SUITE_MIN:-185} B_EVALPLUS=${B_EVALPLUS:-25} B_BFCL=${B_BFCL:-40} B_LCB=${B_LCB:-75} B_LONGCTX=${B_LONGCTX:-35} ./run_tonight.sh > /root/tune/q4/quality-$TAG.log 2>&1
log "[quality $TAG] $(grep -E 'summary' /root/tune/q4/quality-$TAG.log | sed 's/^.*\[\([a-z]*\)\] summary: /\1 /' | tr '\n' ';' | cut -c1-700)"
python3 run_eval.py compare results/$TAG/${EFFORT:-high} --labels $TAG \
  --json-out results/scores_$TAG.json > results/scores_$TAG.txt 2>&1
log "[quality $TAG] scores written: /root/qeval/results/scores_$TAG.txt"
log "[quality $TAG] QUALITY DONE"
