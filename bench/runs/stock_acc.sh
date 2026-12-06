#!/bin/bash
# Stock (censored) W8A8 weights with the DFlash2 k=3 drafter, LOCALHOST ONLY: does the uncensored edit cost drafter acceptance?
# (Original header of acc_test.sh follows.) Every variant is lossless (same output distribution), so it
# is served on the production port while measured; each one must pass func_check first. Production (prod.env) restarts at
# the end. Variants:
#   base   k=3 as in production (same-session reference)
#   prob   draft_sample_method=probabilistic: drafts sampled from the drafter's distribution, ratio test on full logits
#   block  rejection_sample_method=block: block verification (Sun et al.), jointly verifies the draft
#   tap    QWEN4_DFLASH_TAP=streams_mean: drafter reads the mean of the 4 hyper-connection streams instead of the block input
S=/root/tune/q4/SUMMARY.md
log() { echo "- $(date -u +%T) [stock-acc] $*" >> $S; }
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
    log "prod up: $(tail -1 /var/log/qwen4-warmup.log); models: $(curl -s http://127.0.0.1:18020/v1/models | grep -o '"id":"qwen[^"]*"'); active.env -> $(readlink /etc/qwen4/active.env)"
  else log "PROD DID NOT COME BACK - check now"; fi
  echo "STOCK ACC DONE" >> $S
}
perpos() {
  curl -s http://127.0.0.1:18020/metrics | python3 -c '
import re, sys
t = sys.stdin.read()
d = re.search(r"^vllm:spec_decode_num_drafts_total\S* (\S+)", t, re.M)
p = sorted((int(m.group(1)), float(m.group(2))) for m in re.finditer(r"^vllm:spec_decode_num_accepted_tokens_per_pos_total\{[^}]*position=\"(\d+)\"[^}]*\} (\S+)", t, re.M))
if d and p:
    n = float(d.group(1))
    print("per-position acceptance " + " ".join(f"{100*v/n:.0f}%" for _, v in p) + f" | drafts {n:.0f} | mean accepted {sum(v for _, v in p)/n:.2f}")
'
}
variant() {  # NAME SPEC_ADDITION EXTRA_ENV_LINE
  local name=$1 add=$2 extra=$3 E=/etc/qwen4/stock-$1.env
  python3 - "$add" "$extra" > $E <<'PY'
import sys
add, extra = sys.argv[1], sys.argv[2]
for line in open("/etc/qwen4/stock-k3-base.env").read().splitlines():
    if line.startswith("SPEC_JSON=") and add:
        line = line[:-1] + "," + add + "}"
    print(line)
if extra:
    print(extra)
PY
  /root/tune/q4/round.sh stock-$name $E startonly || { log "$name did not start"; return; }
  for w in 1 2; do python3 /opt/qwen4/warmup.py 18020 > /dev/null 2>&1; done
  cd /root/tune
  local f; f=$(python3 -I func_check.py 18020 2>&1 | tail -1)
  echo "$f" | grep -q "FUNC ALL PASS" || { log "$name func FAILED: $f"; return; }
  log "$name: func pass; requests running before measuring: $(curl -s http://127.0.0.1:18020/metrics | grep '^vllm:num_requests_running' | awk '{print $2}')"
  log "$name code: $(python3 -I decode_code.py stock-$name 18020 768 2>&1 | grep '^| ' | cut -d'|' -f3,4)"
  log "$name copy: $(python3 -I copy_decode.py stock-$name 18020 2>&1 | grep '^| ' | cut -d'|' -f3,4)"
  log "$name conc u8: $(python3 -I conc_stagger.py stock-$name 18020 u8-1024 90 2>&1 | grep '^| ' | cut -d'|' -f5,7,8,9)"
  log "$name $(perpos)"
}
while systemctl is-active -q q4-cert-k3; do sleep 20; done
sed -e "s|^MODEL=.*|MODEL=/opt/qwen4/models/Qwen4-35B-A3B-W8A8-INT8-vision|" -e "s|^HOST=.*|HOST=127.0.0.1|" /etc/qwen4/prod-k3.env > /etc/qwen4/stock-k3-base.env
trap finish EXIT
variant k3 "" ""
