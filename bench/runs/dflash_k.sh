#!/bin/bash
# DFlash2 with fewer draft tokens (k=4, k=3): quick rounds on the sm80-patched uncensored build, localhost only.
# On an MoE every extra verified token routes to its own experts, so a shorter draft may beat k=7. Prod restarts at the end.
S=/root/tune/q4/SUMMARY.md
log() { echo "- $(date -u +%T) [dflash-k] $*" >> $S; }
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
  if restart_to /etc/qwen4/prod.env; then
    log "prod up: $(tail -1 /var/log/qwen4-warmup.log); models: $(curl -s http://127.0.0.1:18020/v1/models | grep -o "\"id\":\"qwen[^\"]*\""); active.env -> $(readlink /etc/qwen4/active.env)"
  else log "PROD DID NOT COME BACK - check now"; fi
  echo "DFLASH K DONE" >> $S
}
while systemctl is-active -q q4-dflash2; do sleep 20; done
trap finish EXIT
for k in 4 3; do
  E=/etc/qwen4/dflash-k$k.env
  sed -e "s/\"num_speculative_tokens\":7/\"num_speculative_tokens\":$k/" /etc/qwen4/dflash.env > $E
  /root/tune/q4/round.sh dflash-k$k $E startonly || { log "k=$k did not start"; continue; }
  for w in 1 2; do python3 /opt/qwen4/warmup.py 18020 > /root/tune/q4/r/dflash-k$k-warmup$w.txt 2>&1; done
  REUSE=1 /root/tune/q4/round.sh dflash-k$k $E quick
done
