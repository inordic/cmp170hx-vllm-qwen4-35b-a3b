#!/bin/bash
# cert_toolhint.sh - the chat encoder adds the tool-fit line server-side (encoding_qwen4.py). Restart production with it and
# certify: BFCL subset (no client line), function, multi-turn, tool stream, effort, vision, agent x5.
# KEEP if every check passes, BFCL >= 78% and irrelevance >= 70%, agent >= 95/100 with <= 2 step caps and 0 malformed.
# Otherwise the previous encoder goes back and production restarts.
S=/root/tune/q4/SUMMARY.md; Q=/root/tune/q4; D=/opt/qwen4/models/Qwen4-35B-A3B-W8A8-INT8
log() { echo "- $(date -u +%T) [toolhint] $*" >> $S; }
restart_to() {
  local n; n=$(grep -c "warmup done" /var/log/qwen4-warmup.log)
  ln -sfn "$1" /etc/qwen4/active.env; systemctl restart qwen4-server
  for i in $(seq 1 120); do (( $(grep -c "warmup done" /var/log/qwen4-warmup.log) > n )) && return 0; sleep 10; done; return 1
}
revert() {
  cp -p $D/encoding_qwen4.py.pre-toolhint $D/encoding_qwen4.py
  restart_to /etc/qwen4/prod.env && log "REVERTED to the previous encoder ($1); production up: $(tail -1 /var/log/qwen4-warmup.log)" || log "REVERTED ($1) but production did not come up"
  echo "TOOLHINT DONE" >> $S; exit 1
}
# the server was already restarted at 15:59 after the encoder change; wait for its warm-up instead of restarting again
st=$(systemctl show qwen4-server -p ActiveEnterTimestamp --value); up=0
if [ $(date -d "$st" +%s) -gt $(stat -c %Y $D/encoding_qwen4.py) ]; then
  for i in $(seq 1 120); do grep -q "done in" <(tail -1 /var/log/qwen4-warmup.log) && curl -sf -o /dev/null http://127.0.0.1:18020/health && [ $(stat -c %Y /var/log/qwen4-warmup.log) -gt $(date -d "$st" +%s) ] && { up=1; break; }; sleep 10; done
fi
if [ $up = 0 ]; then log "restart production with the tool-fit line in the encoder"; restart_to /etc/qwen4/prod.env || revert "server did not come up"; fi
log "up: $(tail -1 /var/log/qwen4-warmup.log)"
cd /root/tune; ok=1
f=$(python3 -I func_check.py 18020 2>&1 | tail -1); log "func: $f"; echo "$f" | grep -q "FUNC ALL PASS" || ok=0
m=$(python3 -I multiturn_check.py 18020 2 20000 2>&1 | tail -1); log "multiturn: $m"; echo "$m" | grep -q "MULTITURN ALL PASS" || ok=0
t=$(python3 -I tool_stream_check.py toolhint 18020 48 4 2>&1 | tail -1); log "toolstream: $t"; echo "$t" | grep -q "TOOLSTREAM PASS" || ok=0
e=$(python3 $Q/effort_check.py 18020 2>&1 | tail -1); log "$e"; echo "$e" | grep -q "EFFORT CHECK PASS" || ok=0
v=$(/opt/qwen4/venv/bin/python $Q/vision_check.py 18020 2>&1 | tail -1); log "$v"; echo "$v" | grep -q -i "pass" || ok=0
[ $ok = 1 ] || revert "a basic check failed"
cd /root/qeval
python3 run_eval.py run --bench bfcl --bfcl-spec irrelevance:100,live_irrelevance:150,live_simple:100,live_multiple:150,multiple:100 \
  --endpoint http://127.0.0.1:18020 --model qwen4-35b-a3b --tag qwen4-toolhint-srv --effort high --temperature 1.0 --top-p 0.95 --top-k 20 \
  --out /root/qeval/results --concurrency 8 --budget-min 60 > $Q/r/toolhint-bfcl.log 2>&1
B=$(python3 - /root/qeval/results/qwen4-toolhint-srv/high/bfcl.summary.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))["by_subset"]; c = sum(v["correct"] for v in d.values()); n = sum(v["n"] for v in d.values())
irr = d["irrelevance"]["correct"] / d["irrelevance"]["n"]
ok = n >= 590 and c / n >= 0.78 and irr >= 0.70
print(("OK" if ok else "LOW") + f" {100*c/n:.1f}% ({c}/{n}); " + " ".join(f"{k} {v['correct']}/{v['n']}" for k, v in d.items()))
PY
)
log "BFCL with the server-side line: $B (without the line today: 73.7%, irrelevance 54/100)"
[ "${B%% *}" = OK ] || revert "BFCL not better"
cd $Q; python3 agent_check.py 18020 5 4 > r/toolhint-agent.txt 2>&1
R=$(python3 - r/toolhint-agent.txt <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
ok = sum(r["ok"] for r in rows); caps = sum(f == "step cap" for r in rows for f in r["faults"])
bad = [f for r in rows for f in r["faults"] if f != "step cap"]
fails = [f'{r["scenario"]}/{r["effort"]}' for r in rows if not r["ok"]]
keep = len(rows) >= 90 and ok >= 0.95 * len(rows) and caps <= 2 and not bad
print(f"{'KEEP' if keep else 'REJECT'} {ok}/{len(rows)} solved, {caps} step-cap, {len(bad)} malformed {bad[:3]}, failed: {' '.join(fails)}")
PY
)
log "agent x5: $(grep TOTAL r/toolhint-agent.txt) -> $R"
[ "${R%% *}" = KEEP ] || revert "agent check"
log "PRODUCTION keeps the tool-fit line (encoder backup: encoding_qwen4.py.pre-toolhint)"
echo "TOOLHINT DONE" >> $S
