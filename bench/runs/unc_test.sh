#!/bin/bash
# Certify the uncensored W8A8 build (localhost only), then put production back on prod.env.
S=/root/tune/q4/SUMMARY.md
log() { echo "- $(date -u +%T) [unc] $*" >> $S; }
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
restore() {
  log "back to production (prod.env)"
  if restart_to /etc/qwen4/prod.env; then
    log "prod up: $(tail -1 /var/log/qwen4-warmup.log); models: $(curl -s http://127.0.0.1:18020/v1/models | grep -o '"id":"qwen[^"]*"'); active.env -> $(readlink /etc/qwen4/active.env)"
  else
    log "PROD DID NOT COME BACK - check now"
  fi
  echo "UNC TEST DONE" >> $S
}
trap restore EXIT
sed -e 's|^MODEL=.*|MODEL=/opt/qwen4/models/Qwen4-35B-A3B-W8A8-INT8-unc-vision|' -e 's|^HOST=.*|HOST=127.0.0.1|' /etc/qwen4/prod.env > /etc/qwen4/unc.env
log "switching to the uncensored build (unc.env, localhost only)"
restart_to /etc/qwen4/unc.env || { log "uncensored build did not come up; see /var/log/qwen4-server.log"; exit 1; }
log "up: $(tail -1 /var/log/qwen4-warmup.log)"
cd /root/tune/q4
python3 refusal_check.py 18020 unc 2>&1 | grep REFUSAL | while read -r l; do log "$l"; done
python3 kld_probe.py unc 18020 2>&1 | tail -1 | while read -r l; do log "$l"; done
python3 kld_compare.py v18-1m-vision v18-1m-vision-b unc 2>&1 | while read -r l; do log "[kld] $l"; done
cd /root/tune
c=$(python3 -I decode_code.py unc 18020 768 2>&1); echo "$c" > q4/r/unc-code.txt; log "code: $(echo "$c" | grep "^| " | cut -d"|" -f3,4)"
c=$(python3 -I copy_decode.py unc 18020 2>&1); echo "$c" > q4/r/unc-copy.txt; log "copy: $(echo "$c" | grep "^| " | cut -d"|" -f3,4)"
cd /root/tune/q4
python3 agent_check.py 18020 3 4 > r/unc-agent.txt 2>&1; grep -E "^\| |TOTAL|AGENT" r/unc-agent.txt | while read -r l; do log "agent: $l"; done
python3 effort_check.py 18020 2>&1 | tail -1 | while read -r l; do log "$l"; done
/opt/qwen4/venv/bin/python vision_check.py 18020 2>&1 | tail -1 | while read -r l; do log "$l"; done
cd /root/qeval
ENDPOINT=http://127.0.0.1:18020 KEY_FILE=/root/llm-api-key MODEL=qwen4-35b-a3b TAG=qwen4-unc REASONING_EFFORT=high \
  CONCURRENCY=8 OUT=/root/qeval/results PHASES="evalplus bfcl" SUITE_MIN=85 B_EVALPLUS=28 B_BFCL=48 ./run_tonight.sh > /root/tune/q4/quality-unc.log 2>&1
grep "summary" /root/tune/q4/quality-unc.log | while read -r l; do log "quality: $l"; done
python3 run_eval.py compare results/qwen4-w8a8/high results/qwen4-unc/high results/qwen4-fp8/high --labels qwen4-w8a8,qwen4-unc,qwen4-fp8 > results/compare_qwen4_unc.txt 2>&1
log "compare written: /root/qeval/results/compare_qwen4_unc.txt"
