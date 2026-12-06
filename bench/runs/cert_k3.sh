#!/bin/bash
# Re-certify DFlash2 k=3 with 100 agent tasks on the live server (the first 40-task check had 1 step-cap loop + 1 extra
# tool call at effort off). Keep it if: no malformed-call faults, <= 2 step-cap loops, >= 95% solved. Then run the
# acceptance variants (acc_test.sh, based on prod-k3.env). Otherwise production returns to MTP (prod-mtp.env).
S=/root/tune/q4/SUMMARY.md
log() { echo "- $(date -u +%T) [cert-k3] $*" >> $S; }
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
{ grep -v -E "^(MTP_N|SPEC_JSON)=" /etc/qwen4/prod-mtp.env; echo MTP_N=0
  echo 'SPEC_JSON={"method":"dflash","model":"/opt/qwen4/models/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":3,"attention_backend":"FLASH_ATTN","kv_cache_dtype":"bfloat16"}'; } > /etc/qwen4/prod-k3.env
cp -p /etc/qwen4/prod-k3.env /etc/qwen4/prod.env
log "prod.env -> DFlash2 k=3 again for a 100-task agent certification"
restart_to /etc/qwen4/prod.env || { log "did not come up - back to MTP"; cp -p /etc/qwen4/prod-mtp.env /etc/qwen4/prod.env; restart_to /etc/qwen4/prod.env; echo "CERT K3 DONE" >> $S; exit 1; }
cd /root/tune/q4
python3 agent_check.py 18020 5 4 > r/cert-k3-agent.txt 2>&1
R=$(python3 - r/cert-k3-agent.txt <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
ok = sum(r["ok"] for r in rows); caps = sum(f == "step cap" for r in rows for f in r["faults"])
bad = [f for r in rows for f in r["faults"] if f != "step cap"]
fails = [f'{r["scenario"]}/{r["effort"]}' for r in rows if not r["ok"]]
keep = ok >= 0.95 * len(rows) and caps <= 2 and not bad
print(f"{'KEEP' if keep else 'REJECT'} {ok}/{len(rows)} solved, {caps} step-cap, {len(bad)} malformed {bad[:3]}, failed: {' '.join(fails)}")
PY
)
log "agent x5: $(grep TOTAL r/cert-k3-agent.txt) -> $R"
if [ "${R%% *}" = KEEP ]; then
  log "production stays on DFlash2 k=3"; echo "CERT K3 DONE" >> $S
  exec /root/tune/q4/acc_test.sh
else
  cp -p /etc/qwen4/prod-mtp.env /etc/qwen4/prod.env; restart_to /etc/qwen4/prod.env
  log "back on MTP: $(tail -1 /var/log/qwen4-warmup.log)"; echo "CERT K3 DONE" >> $S; echo "ACC DONE" >> $S
fi
