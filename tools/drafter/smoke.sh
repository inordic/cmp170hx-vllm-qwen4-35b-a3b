#!/bin/bash
# Drafter pipeline smoke test: ~60 self-distilled samples from production, then (production stopped) vLLM feature
# export + trainer eval at step 0 + 20 training steps. Production restarts at the end.
S=/root/tune/q4/SUMMARY.md; L=/root/drafter/smoke.log
log() { echo "- $(date -u +%T) [drafter-smoke] $*" >> $S; }
restart_to() {
  local n; n=$(grep -c "warmup done" /var/log/qwen4-warmup.log)
  ln -sfn "$1" /etc/qwen4/active.env
  systemctl restart qwen4-server
  for i in $(seq 1 120); do
    (( $(grep -c "warmup done" /var/log/qwen4-warmup.log) > n )) && return 0
    sleep 10
  done
  return 1
}
finish() {
  if restart_to /etc/qwen4/prod.env; then log "prod up: $(tail -1 /var/log/qwen4-warmup.log); spec: $(grep -o '"num_speculative_tokens":[0-9]' /etc/qwen4/prod.env)"
  else log "PROD DID NOT COME BACK - check now"; fi
  echo "DRAFTER SMOKE DONE" >> $S
}
while systemctl is-active -q q4-cert-k3 || systemctl is-active -q q4-stock-acc; do sleep 20; done
cd /root/drafter; rm -rf smoke.jsonl feat-smoke ckpt-smoke
/opt/drafter/venv/bin/python -I gen_data.py smoke.jsonl 60 8 > $L 2>&1
log "gen: $(tail -1 $L); $(wc -l < smoke.jsonl) samples"
trap finish EXIT
systemctl stop qwen4-server
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ]; do sleep 3; done
/opt/qwen4/venv/bin/python -I extract.py smoke.jsonl feat-smoke >> $L 2>&1
log "extract: $(grep -E "EXTRACT DONE|MISMATCH|Error|error" $L | tail -2 | tr "\n" " ")"
grep -q "EXTRACT DONE" $L || exit 1
/opt/drafter/venv/bin/python -I train.py --shards feat-smoke --out ckpt-smoke --steps 20 --accum 2 --eval-frac 0.25 --eval-every 20 >> $L 2>&1
log "train: $(grep -E "^EVAL|^step 20/|TRAIN DONE|Error|error|out of memory" $L | tail -4 | tr "\n" " ")"
