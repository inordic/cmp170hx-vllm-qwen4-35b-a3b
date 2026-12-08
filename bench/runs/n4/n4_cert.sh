#!/bin/bash
# n4_cert.sh FINAL_ENV - night 4, stage 5: certify the winner and make it production (standing go: the best tested result
# goes to production, boot-safe). Production changes only if every basic check passes; it goes back to the previous
# config if the agent bar is missed or a quality benchmark is significantly worse than today's production.
#   basic: function, multi-turn, tool stream, effort, vision, needles (250K and the full context)
#   then:  agent x10, refusals (counts only), EvalPlus + BFCL v4 1,040 items paired with production's run of 12-07
set -u
Q=/root/tune/q4; N=$Q/n4; E=/etc/qwen4; S=$Q/SUMMARY.md; T=$Q/r
F=$1
log() { echo "- $(date -u +%T) [n4-cert] $*" >> $S; }
restart_to() {
  local n; n=$(grep -c "done in" /var/log/qwen4-warmup.log)
  ln -sfn "$1" $E/active.env; systemctl restart qwen4-server
  for i in $(seq 1 150); do (( $(grep -c "done in" /var/log/qwen4-warmup.log) > n )) && return 0; sleep 10; done; return 1
}
finish() {
  ln -sfn $E/prod.env $E/active.env
  curl -sf -o /dev/null http://127.0.0.1:18020/health || restart_to $E/prod.env
  log "production: health $(curl -s -o /dev/null -w %{http_code} http://127.0.0.1:18020/health), $(grep -E "^(MODEL|PATCHSET|KV_DTYPE|MAX_LEN|MTP_N)=" $E/prod.env | tr "\n" " ")spec $(grep -o '"num_speculative_tokens":[0-9]*' $E/prod.env), active.env -> $(readlink $E/active.env), boot unit $(systemctl is-enabled qwen4-prod-at-boot), patch set on disk matches: $(PS=$(grep ^PATCHSET= $E/prod.env | cut -d= -f2); cd /opt/qwen4/venv/lib/python3.12/site-packages/vllm && sha256sum -c --quiet /opt/qwen4/patchsets/$PS.sha > /dev/null 2>&1 && echo "$PS yes" || echo "$PS NO") | N4 CERT DONE"
}
trap finish EXIT
back() {
  cp -p $E/prod-pre-n4-final.env $E/prod.env
  restart_to $E/prod.env; log "back to the previous production config: $1"; exit 1
}
if cmp -s <(grep -v "^#" $F | sort) <(grep -v "^#" $E/prod.env | sort); then log "the winner is production itself - nothing to certify"; exit 0; fi

cp -p $E/prod.env $E/prod-pre-n4-final.env
grep -v "^#" $F > $E/n4-final.env
cp -p $E/n4-final.env $E/prod.env
log "START: prod.env -> the night-4 winner; diff: $(diff $E/prod-pre-n4-final.env $E/prod.env | grep "^[<>]" | tr "\n" " ")"
$Q/round.sh n4-final $E/prod.env startonly || back "did not start"
TOK=$(grep ^MODEL= $E/prod.env | cut -d= -f2); LEN=$(grep ^MAX_LEN= $E/prod.env | cut -d= -f2)
BIG=$(( LEN >= 1000000 ? 900000 : 500000 ))

cd /root/tune; ok=1
f=$(python3 -I func_check.py 18020 2>&1 | tail -1); log "cert func: $f"; echo "$f" | grep -q "FUNC ALL PASS" || ok=0
m=$(python3 -I multiturn_check.py 18020 2 20000 2>&1 | tail -1); log "cert multiturn: $m"; echo "$m" | grep -q "MULTITURN ALL PASS" || ok=0
t=$(python3 -I tool_stream_check.py n4-final 18020 48 4 2>&1 | tail -1); log "cert toolstream: $t"; echo "$t" | grep -q "TOOLSTREAM PASS" || ok=0
e=$(python3 $Q/effort_check.py 18020 2>&1 | tail -1); log "cert $e"; echo "$e" | grep -q "EFFORT CHECK PASS" || ok=0
v=$(/opt/qwen4/venv/bin/python $Q/vision_check.py 18020 2>&1 | tail -1); log "cert $v"; echo "$v" | grep -q "VISION PASS" || ok=0
/opt/qwen4/venv/bin/python $Q/needle_long.py 18020 $TOK 250000,$BIG > $T/n4-final-needle.txt 2>&1
grep -E "^\||NEEDLE" $T/n4-final-needle.txt | while read -r l; do log "needle $l"; done
grep -q "NEEDLE ALL PASS" $T/n4-final-needle.txt || ok=0
[ $ok = 1 ] || back "a basic check failed"
log "basic checks pass - production stays on the night-4 winner; agent, refusal and quality runs follow"

cd $Q; python3 agent_check.py 18020 10 4 > $T/n4-final-agent.txt 2>&1
R=$(python3 - $T/n4-final-agent.txt <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
ok = sum(r["ok"] for r in rows); caps = sum(f == "step cap" for r in rows for f in r["faults"])
bad = [f for r in rows for f in r["faults"] if f != "step cap"]
fails = [f'{r["scenario"]}/{r["effort"]}' for r in rows if not r["ok"]]
good = len(rows) >= 180 and ok >= 0.95 * len(rows) and caps <= 4 and not bad
print(f"{'PASS' if good else 'BELOW-BAR'} {ok}/{len(rows)} solved, {caps} step-cap, {len(bad)} malformed {bad[:3]}, failed: {' '.join(fails)}")
PY
)
log "agent x10: $(grep TOTAL $T/n4-final-agent.txt) -> $R (production 12-07: 199/200)"
echo "$R" | grep -q "^PASS" || back "agent bar missed: $R"
python3 $Q/refusal_check.py 18020 n4-final 2>&1 | grep "^REFUSAL" | while read -r l; do log "$l (stock W8A8 12-07: 93 off / 95 high)"; done

cd /root/qeval
ENDPOINT=http://127.0.0.1:18020 KEY_FILE=/root/llm-api-key MODEL=qwen4-35b-a3b TAG=qwen4-n4 REASONING_EFFORT=high \
  CONCURRENCY=8 OUT=/root/qeval/results PHASES="evalplus bfcl" SUITE_MIN=110 B_EVALPLUS=35 B_BFCL=60 ./run_tonight.sh > $Q/quality-n4.log 2>&1
grep "summary" $Q/quality-n4.log | while read -r l; do log "$l"; done
python3 run_eval.py compare results/qwen4-normal/high results/qwen4-n4/high --labels prod-1207,n4 > results/compare_qwen4_n4.txt 2>&1
log "compare: $(grep -E "evalplus|bfcl|p=" results/compare_qwen4_n4.txt | tr -s " " | head -6 | tr "\n" " ")"
# a significant loss on either benchmark sends production back (pair rows are "| prod-1207 - n4 | diff | CI | a/b | p |",
# diff = production minus the winner, so a positive diff with p < 0.05 means the winner is worse)
python3 - results/compare_qwen4_n4.txt <<'PY' || back "a quality benchmark is significantly worse"
import sys
worse = []
for l in open(sys.argv[1]):
    c = [x.strip() for x in l.strip().strip("|").split("|")]
    if len(c) == 5 and c[0] == "prod-1207 - n4":
        d, p = float(c[1].split()[0]), float(c[4])
        if d > 0 and p < 0.05:
            worse.append(l.strip())
print("\n".join(worse) or "no significant loss")
sys.exit(1 if worse else 0)
PY
log "quality holds - the night-4 winner stays in production"
