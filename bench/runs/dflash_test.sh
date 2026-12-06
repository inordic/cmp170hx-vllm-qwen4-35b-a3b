#!/bin/bash
# DFlash2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2, 7 proposals/step) instead of MTP-2, on the sm80-patched vLLM with the
# uncensored production build, localhost only. Needs the sm80 patch (its [t2w-dflash-taps] feed the drafter). Production
# restarts on prod.env (MTP) at the end; switching it is a separate decision after reading the numbers.
S=/root/tune/q4/SUMMARY.md; N=dflash-fa2; E=/etc/qwen4/dflash.env
log() { echo "- $(date -u +%T) [$N] $*" >> $S; }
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
  echo "DFLASH FA2 DONE" >> $S
}
while systemctl is-active -q q4-sm80 || systemctl is-active -q q4-dflash; do sleep 20; done
trap finish EXIT
grep -q "\[sm80\] KEEPING the patch" $S || { log "sm80 patch not kept - DFlash2 taps missing, not testing"; exit 1; }
{ grep -v -E "^(HOST|MTP_N|SPEC_JSON)=" /etc/qwen4/prod.env
  echo HOST=127.0.0.1; echo MTP_N=0
  echo "SPEC_JSON={\"method\":\"dflash\",\"model\":\"/opt/qwen4/models/Qwen4-35B-A3B-Dflash2\",\"num_speculative_tokens\":7,\"attention_backend\":\"FLASH_ATTN\",\"kv_cache_dtype\":\"bfloat16\"}"; } > $E
/root/tune/q4/round.sh $N $E startonly || { log "server did not start with DFlash2: $(grep -a -E "Error|error" /var/log/qwen4-server.log | grep -v -i warn | tail -2 | cut -c1-300 | tr "\n" " ")"; exit 1; }
grep -a -i -E "dflash|speculative|draft" /root/tune/q4/r/$N-startlog.txt | grep -v -i warn | cut -c1-250 | head -6 | while read -r l; do log "start: $l"; done
cd /root/tune/q4
for w in 1 2; do python3 /opt/qwen4/warmup.py 18020 > r/$N-warmup$w.txt 2>&1; log "warm-up $w: $(tail -1 r/$N-warmup$w.txt)"; done
REUSE=1 /root/tune/q4/round.sh $N $E full
/root/tune/q4/sampler.sh $N
/opt/qwen4/venv/bin/python -I /root/tune/q4/needle_long.py 18020 $(grep ^MODEL= $E | cut -d= -f2) 250000,900000 2>&1 | grep -E "needle|corpus|NEEDLE" | while read -r l; do log "$l"; done
python3 agent_check.py 18020 2 4 > r/$N-agent.txt 2>&1; log "agent: $(grep -E "TOTAL" r/$N-agent.txt) $(grep -oE "AGENT CHECK [A-Z]+" r/$N-agent.txt)"
log "$(python3 effort_check.py 18020 2>&1 | tail -1)"
log "$(/opt/qwen4/venv/bin/python vision_check.py 18020 2>&1 | tail -1)"
log "spec metrics: $(curl -s http://127.0.0.1:18020/metrics | grep -E "^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total" | awk "{print \$1\"=\"\$2}" | sed "s/{[^}]*}//" | tr "\n" " ")"
