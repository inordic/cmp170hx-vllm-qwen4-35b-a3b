#!/bin/bash
# ab_seq16.sh - 2026-12-07, after night 3: the 16-sequence winner failed certification on 3 malformed calls
# (get_weather with an extra "celsius" argument, weather_parallel/high), a fault never seen in 540 earlier agent tasks.
# A/B with a rule fixed before the runs:
#   (a) KL np-seq16 vs np-base <= max(0.015, 1.5 x KL np-base vs np-base2), else reject;
#   (b) agent x10 (200 tasks, 4 concurrent) on production (MAX_SEQS 8), then on prod-night.env (MAX_SEQS 16);
#   (c) promote 16 only if its 10 runs have >= 95% solved, <= 4 step caps, and malformed == 0 or <= production's malformed.
# Whatever happens, production ends on prod.env and healthy.
set -u
S=/root/tune/q4/SUMMARY.md; Q=/root/tune/q4; E=/etc/qwen4; T=$Q/r
log() { echo "- $(date -u +%T) [ab-seq16] $*" >> $S; }
restart_to() {
  local n; n=$(grep -c "done in" /var/log/qwen4-warmup.log)
  ln -sfn "$1" $E/active.env; systemctl restart qwen4-server
  for i in $(seq 1 150); do (( $(grep -c "done in" /var/log/qwen4-warmup.log) > n )) && return 0; sleep 10; done; return 1
}
finish() {
  [ "$(readlink $E/active.env)" = $E/prod.env ] && curl -sf -o /dev/null http://127.0.0.1:18020/health || restart_to $E/prod.env
  ln -sfn $E/prod.env $E/active.env
  log "production: health $(curl -s -o /dev/null -w %{http_code} http://127.0.0.1:18020/health), active.env -> $(readlink $E/active.env), MAX_SEQS $(grep ^MAX_SEQS= $E/prod.env | cut -d= -f2), boot unit $(systemctl is-enabled qwen4-prod-at-boot) | AB SEQ16 DONE"
}
trap finish EXIT
summ() {  # FILE -> "solved n caps malformed"
python3 - "$1" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
caps = sum(f == "step cap" for r in rows for f in r["faults"]); bad = [f for r in rows for f in r["faults"] if f != "step cap"]
print(sum(r["ok"] for r in rows), len(rows), caps, len(bad), "|", "; ".join(sorted(set(bad)))[:300])
PY
}
cd $Q
kb=$(python3 kld_compare.py np-base np-base2 2>&1 | grep -o "approx KL mean [0-9.]*" | awk '{print $4}')
ks=$(python3 kld_compare.py np-base np-seq16 2>&1 | grep -o "approx KL mean [0-9.]*" | awk '{print $4}')
k2=$(python3 kld_compare.py np-base2 np-seq16 2>&1 | grep -o "approx KL mean [0-9.]*" | awk '{print $4}')
lim=$(python3 -c "print(max(0.015, 1.5*float('${kb:-0.01}')))")
log "START. KL base vs base2 $kb, base vs seq16 $ks, base2 vs seq16 $k2 (limit $lim)"
python3 -c "import sys; sys.exit(0 if float('${ks:-9}') <= $lim else 1)" || { log "reject: seq16 output differs more than restart noise"; exit 0; }
diff <(sort $E/prod.env) <(sort $E/prod-night.env) | grep "^[<>]" | tr "\n" " " | grep -q "MAX_SEQS" || { log "prod-night.env is not prod.env + MAX_SEQS 16, stop"; exit 1; }
[ "$(readlink $E/active.env)" = $E/prod.env ] && curl -sf -o /dev/null http://127.0.0.1:18020/health || restart_to $E/prod.env
python3 agent_check.py 18020 10 4 > $T/ab-seq8-agent.txt 2>&1; read -r ps pn pc pm _ <<< "$(summ $T/ab-seq8-agent.txt)"
log "production (8): $(grep TOTAL $T/ab-seq8-agent.txt) | $(summ $T/ab-seq8-agent.txt)"
restart_to $E/prod-night.env || { log "seq16 did not come up"; exit 1; }
python3 agent_check.py 18020 10 4 > $T/ab-seq16-agent.txt 2>&1; read -r ss sn sc sm _ <<< "$(summ $T/ab-seq16-agent.txt)"
log "seq16: $(grep TOTAL $T/ab-seq16-agent.txt) | $(summ $T/ab-seq16-agent.txt)"
if [ "$sn" -ge 180 ] && [ $((ss * 100)) -ge $((95 * sn)) ] && [ "$sc" -le 4 ] && { [ "$sm" -eq 0 ] || [ "$sm" -le "$pm" ]; }; then
  cp -p $E/prod.env $E/prod-pre-seq16.env; cp -p $E/prod-night.env $E/prod.env
  restart_to $E/prod.env || { cp -p $E/prod-pre-seq16.env $E/prod.env; log "seq16 as prod.env did not come up - back"; exit 1; }
  log "PRODUCTION -> MAX_SEQS 16 (prod.env; previous kept as prod-pre-seq16.env): seq16 $ss/$sn solved, $sc caps, $sm malformed vs production $ps/$pn, $pc caps, $pm malformed"
else
  log "seq16 stays rejected: seq16 $ss/$sn solved, $sc caps, $sm malformed vs production $ps/$pn, $pc caps, $pm malformed"
fi
