#!/bin/bash
# Test snailbrainx/qwen4-35b-sm80 (patches/sm80.diff @ c6db5b56c) on the uncensored production build, localhost only.
# Keeps the patch only if every functional check passes and KL vs the unpatched run stays near noise; then production restarts.
S=/root/tune/q4/SUMMARY.md
log() { echo "- $(date -u +%T) [sm80] $*" >> $S; }
SP=/opt/qwen4/venv/lib/python3.12/site-packages
FILES="vllm/model_executor/kernels/linear/cute_dsl/_skinny_gemm.py vllm/model_executor/models/config.py vllm/model_executor/models/qwen3_dflash2.py vllm/models/qwen4_exp/nvidia/hyperconnection.py vllm/models/qwen4_exp/nvidia/low_latency_gemm.py vllm/models/qwen4_exp/nvidia/model.py vllm/models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_fma.py vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py vllm/models/qwen4_exp/nvidia/ops/hc.py vllm/models/qwen4_exp/nvidia/ops/qsa.py"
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
revert() { tar xzf /root/tune/q4/sm80-orig.tgz -C $SP && log "patch reverted (original files restored)"; }
finish() {
  if [ "${KEEP:-0}" = 1 ]; then log "KEEPING the patch"; else revert; fi
  if restart_to /etc/qwen4/prod.env; then
    log "prod up: $(tail -1 /var/log/qwen4-warmup.log); models: $(curl -s http://127.0.0.1:18020/v1/models | grep -o '"id":"qwen[^"]*"'); active.env -> $(readlink /etc/qwen4/active.env)"
  else log "PROD DID NOT COME BACK - check now"; fi
  echo "SM80 DONE" >> $S
}
while systemctl is-active -q q4-unc-quality; do sleep 20; done
cd $SP
[ -f /root/tune/q4/sm80-orig.tgz ] || tar czf /root/tune/q4/sm80-orig.tgz $FILES
trap finish EXIT
if ! patch -p1 -F3 --no-backup-if-mismatch < /root/tune/q4/sm80.diff > /root/tune/q4/r/sm80-patch.txt 2>&1; then
  log "patch failed: $(grep -i fail /root/tune/q4/r/sm80-patch.txt | head -2 | tr '\n' ' ')"; exit 1; fi
log "patch applied ($(grep -c '^patching file' /root/tune/q4/r/sm80-patch.txt) files)"
sed -e 's|^HOST=.*|HOST=127.0.0.1|' /etc/qwen4/prod.env > /etc/qwen4/sm80.env
/root/tune/q4/round.sh sm80 /etc/qwen4/sm80.env startonly || { log "server did not start with the patch"; exit 1; }
cd /root/tune/q4
for w in 1 2; do python3 /opt/qwen4/warmup.py 18020 > r/sm80-warmup$w.txt 2>&1; log "warm-up $w: $(tail -1 r/sm80-warmup$w.txt)"; done
REUSE=1 /root/tune/q4/round.sh sm80 /etc/qwen4/sm80.env full
python3 kld_probe.py sm80 18020 2>&1 | tail -1 | while read -r l; do log "$l"; done
K=$(python3 kld_compare.py unc sm80 2>&1 | tail -1); log "[kld] $K"
python3 agent_check.py 18020 2 4 > r/sm80-agent.txt 2>&1; log "agent: $(grep -E 'TOTAL' r/sm80-agent.txt) $(grep -oE 'AGENT CHECK [A-Z]+' r/sm80-agent.txt)"
E=$(python3 effort_check.py 18020 2>&1 | tail -1); log "$E"
V=$(/opt/qwen4/venv/bin/python vision_check.py 18020 2>&1 | tail -1); log "$V"
KL=$(echo "$K" | grep -oE "approx KL mean [0-9.]+" | awk '{print $4}')
R=$(grep "\[sm80\]" $S)
ok=1
for need in "FUNC ALL PASS" "MULTITURN ALL PASS" "TOOLSTREAM PASS" "ROUND DONE (full)"; do echo "$R" | grep -q "$need" || { ok=0; log "gate: missing '$need'"; }; done
grep -q "AGENT CHECK PASS" r/sm80-agent.txt || { ok=0; log "gate: agent check failed"; }
echo "$E" | grep -q "EFFORT CHECK PASS" || { ok=0; log "gate: effort check failed"; }
echo "$V" | grep -q "VISION PASS" || { ok=0; log "gate: vision failed"; }
awk -v k="${KL:-9}" 'BEGIN{exit !(k < 0.02)}' || { ok=0; log "gate: KL vs unpatched ${KL:-n/a} not below 0.02"; }
[ $ok = 1 ] && KEEP=1
log "gate: $([ $ok = 1 ] && echo PASS || echo FAIL)"
