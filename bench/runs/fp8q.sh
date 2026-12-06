#!/bin/bash
# Is the EvalPlus score the model's or our quantization's? EvalPlus at effort high on the official FP8 checkpoint, then back to prod.
S=/root/tune/q4/SUMMARY.md
log() { echo "- $(date -u +%T) [fp8q] $*" >> $S; }
while systemctl is-active -q q4-irr; do sleep 20; done
restart_to() {  # $1 = env file; waits for health and a new "warmup done"
  local n; n=$(grep -c "warmup done" /var/log/qwen4-warmup.log)
  ln -sfn "$1" /etc/qwen4/active.env
  systemctl restart qwen4-server
  for i in $(seq 1 120); do
    (( $(grep -c "warmup done" /var/log/qwen4-warmup.log) > n )) && return 0
    sleep 10
  done
  return 1
}
sed -e 's/^SERVED=.*//' /etc/qwen4/v19-fp8-official.env > /etc/qwen4/q-fp8.env
echo "SERVED=qwen4-35b-a3b" >> /etc/qwen4/q-fp8.env
log "switching to the official FP8 checkpoint (q-fp8.env)"
if restart_to /etc/qwen4/q-fp8.env; then
  log "FP8 up: $(tail -1 /var/log/qwen4-warmup.log)"
  cd /root/qeval
  python3 run_eval.py run --bench evalplus --endpoint http://127.0.0.1:18020 --model qwen4-35b-a3b --tag qwen4-fp8 \
    --effort high --temperature 1.0 --top-p 0.95 --top-k 20 --out /root/qeval/results --concurrency 8 --budget-min 30 \
    > /root/tune/q4/r/fp8q-evalplus.log 2>&1
  log "FP8 $(grep summary /root/tune/q4/r/fp8q-evalplus.log | tail -1)"
  python3 run_eval.py compare results/qwen4-w8a8/high results/qwen4-w8a8/xhigh results/qwen4-fp8/high \
    --labels qwen4-w8a8-high,qwen4-w8a8-xhigh,qwen4-fp8-high --json-out results/compare_qwen4_w8a8_vs_fp8.json \
    > results/compare_qwen4_w8a8_vs_fp8.txt 2>&1
else
  log "FP8 did not come up; see /var/log/qwen4-server.log"
fi
log "back to production (prod.env)"
if restart_to /etc/qwen4/prod.env; then
  log "prod up: $(tail -1 /var/log/qwen4-warmup.log); models: $(curl -s http://127.0.0.1:18020/v1/models | grep -o '"id":"qwen[^"]*"'); active.env -> $(readlink /etc/qwen4/active.env)"
else
  log "PROD DID NOT COME BACK - check now"
fi
echo "FP8Q DONE" >> $S
