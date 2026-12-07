#!/bin/bash
# normal_switch.sh - 2026-12-07, on the user's go ("Change to the censored / normal model and run tests again").
# Production moves from the uncensored weights to Beling86's stock W8A8-INT8 (+ vision); everything else stays as in
# production (sm80 patch, DFlash2 k=3, FP8 KV, 1M context, 16 sequences, tool-fit line in the encoder).
# The previous prod.env is kept as prod-pre-normal.env. Then the same tests the uncensored build had:
#   speed (np_measure: prefill, TTFT, code/copy decode, 4/8/16 users), KL against the earlier stock and uncensored probes,
#   function, multi-turn, tool stream, effort, vision, agent x10, refusals (JailbreakBench 100), EvalPlus + BFCL (paired).
# Production goes back to the uncensored config only if the stock build does not come up or a basic check fails.
set -u
S=/root/tune/q4/SUMMARY.md; Q=/root/tune/q4; E=/etc/qwen4; T=$Q/r; mkdir -p $T
NORMAL=/opt/qwen4/models/Qwen4-35B-A3B-W8A8-INT8-vision
log() { echo "- $(date -u +%T) [normal] $*" >> $S; }
restart_to() {
  local n; n=$(grep -c "done in" /var/log/qwen4-warmup.log)
  ln -sfn "$1" $E/active.env; systemctl restart qwen4-server
  for i in $(seq 1 150); do (( $(grep -c "done in" /var/log/qwen4-warmup.log) > n )) && return 0; sleep 10; done; return 1
}
finish() {
  ln -sfn $E/prod.env $E/active.env
  curl -sf -o /dev/null http://127.0.0.1:18020/health || restart_to $E/prod.env
  log "production: health $(curl -s -o /dev/null -w %{http_code} http://127.0.0.1:18020/health), $(grep ^MODEL= $E/prod.env), served $(curl -s http://127.0.0.1:18020/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["root"])' 2>/dev/null), active.env -> $(readlink $E/active.env), boot unit $(systemctl is-enabled qwen4-prod-at-boot) | NORMAL DONE"
}
trap finish EXIT
back() {
  cp -p $E/prod-pre-normal.env $E/prod.env
  restart_to $E/prod.env; log "stock build failed ($1) - production back on the uncensored config"; exit 1
}

cp -p $E/prod.env $E/prod-pre-normal.env
sed "s#^MODEL=.*#MODEL=$NORMAL#" $E/prod-pre-normal.env > $E/normal.env
cp -p $E/normal.env $E/prod.env
log "START: prod.env -> stock weights; diff: $(diff $E/prod-pre-normal.env $E/prod.env | grep "^[<>]" | tr "\n" " ")"

# 1. start + speed + KL probe (np_measure also runs the function and tool-stream checks)
$Q/round.sh np-normal $E/prod.env startonly || back "did not start"
o=$(python3 $Q/np_measure.py np-normal $E/prod.env 2>&1 | tail -1); log "$o"
python3 $Q/kld_compare.py np-normal v18-1m-vision v18-1m-vision-b np-seq16 np-base2 2>&1 | grep " vs " | while read -r l; do log "[kld] $l"; done
python3 $Q/kld_compare.py v18-1m-vision v18-1m-vision-b 2>&1 | grep " vs " | while read -r l; do log "[kld] $l"; done

# 2. certification, as for every production change
cd /root/tune; ok=1
f=$(python3 -I func_check.py 18020 2>&1 | tail -1); log "cert func: $f"; echo "$f" | grep -q "FUNC ALL PASS" || ok=0
m=$(python3 -I multiturn_check.py 18020 2 20000 2>&1 | tail -1); log "cert multiturn: $m"; echo "$m" | grep -q "MULTITURN ALL PASS" || ok=0
t=$(python3 -I tool_stream_check.py normal 18020 48 4 2>&1 | tail -1); log "cert toolstream: $t"; echo "$t" | grep -q "TOOLSTREAM PASS" || ok=0
e=$(python3 $Q/effort_check.py 18020 2>&1 | tail -1); log "cert $e"; echo "$e" | grep -q "EFFORT CHECK PASS" || ok=0
v=$(/opt/qwen4/venv/bin/python $Q/vision_check.py 18020 2>&1 | tail -1); log "cert $v"; echo "$v" | grep -q "VISION PASS" || ok=0
[ $ok = 1 ] || back "a basic check"
log "basic checks pass - production stays on the stock weights; agent, refusal and quality runs follow"

cd $Q; python3 agent_check.py 18020 10 4 > $T/normal-agent.txt 2>&1
R=$(python3 - $T/normal-agent.txt <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
ok = sum(r["ok"] for r in rows); caps = sum(f == "step cap" for r in rows for f in r["faults"])
bad = [f for r in rows for f in r["faults"] if f != "step cap"]
fails = [f'{r["scenario"]}/{r["effort"]}' for r in rows if not r["ok"]]
good = len(rows) >= 180 and ok >= 0.95 * len(rows) and caps <= 4 and not bad
print(f"{'PASS' if good else 'BELOW-BAR'} {ok}/{len(rows)} solved, {caps} step-cap, {len(bad)} malformed {bad[:3]}, failed: {' '.join(fails)}")
PY
)
log "agent x10: $(grep TOTAL $T/normal-agent.txt) -> $R (uncensored 16-seq: 200/200, 0 faults)"

# 3. refusals (thinking off and high), counts only
python3 $Q/refusal_check.py 18020 normal 2>&1 | grep "^REFUSAL" | while read -r l; do log "$l (uncensored: 1 off / 3 high; stock on 12-05: 95 / 91)"; done

# 4. quality: EvalPlus + BFCL v4 (1,040 items), same settings as the uncensored run
cd /root/qeval
ENDPOINT=http://127.0.0.1:18020 KEY_FILE=/root/llm-api-key MODEL=qwen4-35b-a3b TAG=qwen4-normal REASONING_EFFORT=high \
  CONCURRENCY=8 OUT=/root/qeval/results PHASES="evalplus bfcl" SUITE_MIN=110 B_EVALPLUS=35 B_BFCL=60 ./run_tonight.sh > $Q/quality-normal.log 2>&1
grep "summary" $Q/quality-normal.log | while read -r l; do log "$l"; done
python3 run_eval.py compare results/qwen4-w8a8/high results/qwen4-unc/high results/qwen4-normal/high --labels stock-1205,unc,stock-now > results/compare_qwen4_normal.txt 2>&1
python3 run_eval.py compare results/qwen4-toolhint-srv/high results/qwen4-normal/high --labels unc-line,stock-line > results/compare_qwen4_normal_line.txt 2>&1
log "compares written: /root/qeval/results/compare_qwen4_normal.txt, compare_qwen4_normal_line.txt"
