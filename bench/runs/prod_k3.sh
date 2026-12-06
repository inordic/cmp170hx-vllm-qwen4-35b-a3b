#!/bin/bash
# Production -> DFlash2 k=3 (drafter on FA2 + BF16 KV, target FP8 KV), checks against the live server, automatic
# rollback to MTP-2 (prod-mtp.env) if any check fails.
S=/root/tune/q4/SUMMARY.md
log() { echo "- $(date -u +%T) [prod-k3] $*" >> $S; }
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
cp -p /etc/qwen4/prod.env /etc/qwen4/prod-mtp.env
{ grep -v -E "^(MTP_N|SPEC_JSON)=" /etc/qwen4/prod-mtp.env; echo MTP_N=0
  echo "SPEC_JSON={\"method\":\"dflash\",\"model\":\"/opt/qwen4/models/Qwen4-35B-A3B-Dflash2\",\"num_speculative_tokens\":3,\"attention_backend\":\"FLASH_ATTN\",\"kv_cache_dtype\":\"bfloat16\"}"; } > /etc/qwen4/prod.env.new
mv /etc/qwen4/prod.env.new /etc/qwen4/prod.env
log "prod.env -> DFlash2 k=3 (MTP config saved as prod-mtp.env)"
if ! restart_to /etc/qwen4/prod.env; then
  log "DFlash2 k=3 did not come up - rolling back"; cp -p /etc/qwen4/prod-mtp.env /etc/qwen4/prod.env; restart_to /etc/qwen4/prod.env
  log "rolled back: $(tail -1 /var/log/qwen4-warmup.log)"; echo "PROD K3 DONE" >> $S; exit 1; fi
log "up: $(tail -1 /var/log/qwen4-warmup.log); $(grep -a -o -E "GPU KV cache size: [0-9,]+ tokens" /var/log/qwen4-server.log | tail -1)"
cd /root/tune
ok=1
f=$(python3 -I func_check.py 18020 2>&1 | tail -1); log "func: $f"; echo "$f" | grep -q "FUNC ALL PASS" || ok=0
m=$(python3 -I multiturn_check.py 18020 2 20000 2>&1 | tail -1); log "multiturn: $m"; echo "$m" | grep -q "MULTITURN ALL PASS" || ok=0
t=$(python3 -I tool_stream_check.py prod-k3 18020 48 4 2>&1 | tail -1); log "toolstream: $t"; echo "$t" | grep -q "TOOLSTREAM PASS" || ok=0
cd /root/tune/q4
python3 agent_check.py 18020 2 4 > r/prod-k3-agent.txt 2>&1; log "agent: $(grep TOTAL r/prod-k3-agent.txt) $(grep -oE "AGENT CHECK [A-Z]+" r/prod-k3-agent.txt)"; grep -q "AGENT CHECK PASS" r/prod-k3-agent.txt || ok=0
e=$(python3 effort_check.py 18020 2>&1 | tail -1); log "$e"; echo "$e" | grep -q "EFFORT CHECK PASS" || ok=0
v=$(/opt/qwen4/venv/bin/python vision_check.py 18020 2>&1 | tail -1); log "$v"; echo "$v" | grep -q "VISION PASS" || ok=0
log "spec metrics: $(curl -s http://127.0.0.1:18020/metrics | grep -E "^vllm:spec_decode_num_(drafts|accepted_tokens)_total" | sed "s/{[^}]*}//" | awk "{printf \"%s=%s \", \$1, \$2}")"
if [ $ok = 1 ]; then
  log "ALL CHECKS PASS - production stays on DFlash2 k=3"
else
  log "a check FAILED - rolling back to MTP"; cp -p /etc/qwen4/prod-mtp.env /etc/qwen4/prod.env; restart_to /etc/qwen4/prod.env
  log "rolled back: $(tail -1 /var/log/qwen4-warmup.log)"
fi
log "final: active.env -> $(readlink /etc/qwen4/active.env); models: $(curl -s http://127.0.0.1:18020/v1/models | grep -o "\"id\":\"qwen[^\"]*\""); spec: $(grep -E "^(MTP_N|SPEC_JSON)=" /etc/qwen4/prod.env | tr "\n" " ")"
echo "PROD K3 DONE" >> $S
