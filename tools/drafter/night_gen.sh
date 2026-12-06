#!/bin/bash
# Night data run for the drafter: production answers ~10K prompts (gen_data.py) while still serving users.
# MAX_SEQS goes 8 -> 32 for the run (falls back to 16, then 8, if the server does not come up), back to 8 after.
# Concurrency is 3/4 of MAX_SEQS so users keep free slots. Hard stop after 9 h; rerunning continues data-n1.jsonl.
S=/root/tune/q4/SUMMARY.md; L=/root/drafter/night_gen.log
log() { echo "- $(date -u +%T) [drafter-gen] $*" >> $S; }
restart_to() {
  local n; n=$(grep -c "warmup done" /var/log/qwen4-warmup.log)
  ln -sfn "$1" /etc/qwen4/active.env
  systemctl reset-failed qwen4-server 2>/dev/null
  systemctl restart qwen4-server
  for i in $(seq 1 120); do
    (( $(grep -c "warmup done" /var/log/qwen4-warmup.log) > n )) && return 0
    sleep 10
  done
  return 1
}
finish() {
  sed -i "s/^MAX_SEQS=.*/MAX_SEQS=8/" /etc/qwen4/prod.env
  if restart_to /etc/qwen4/prod.env; then log "prod back to MAX_SEQS=8: $(tail -1 /var/log/qwen4-warmup.log)"
  else log "PROD DID NOT COME BACK - check now"; fi
  echo "DRAFTER GEN DONE" >> $S
}
trap finish EXIT
SEQS=8
for s in 32 16; do
  sed -i "s/^MAX_SEQS=.*/MAX_SEQS=$s/" /etc/qwen4/prod.env
  if restart_to /etc/qwen4/prod.env; then SEQS=$s; break; fi
  log "MAX_SEQS=$s did not come up: $(journalctl -u qwen4-server -n 200 --no-pager | grep -E 'Error|error' | tail -1 | cut -c1-200)"
done
if [ "$SEQS" = 8 ]; then
  sed -i "s/^MAX_SEQS=.*/MAX_SEQS=8/" /etc/qwen4/prod.env
  restart_to /etc/qwen4/prod.env || { log "prod did not come up at 8 either"; exit 1; }
fi
CONC=$(( SEQS * 3 / 4 ))
log "prod up with MAX_SEQS=$SEQS; data run at concurrency $CONC"
cd /root/drafter
timeout 9h /opt/drafter/venv/bin/python -I gen_data.py data-n1.jsonl 10000 $CONC >> $L 2>&1
rc=$?
log "gen exit $rc$([ $rc = 124 ] && echo ' (9 h stop, resumable)'): $(grep -E "^DONE|items \(" $L | tail -2 | tr "\n" " "); $(wc -l < data-n1.jsonl) samples, $(du -h data-n1.jsonl | cut -f1)"
