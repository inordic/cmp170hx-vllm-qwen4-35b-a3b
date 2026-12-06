#!/bin/bash
# night_perf.sh - night run 2026-12-06/07. Production is down while it runs.
#   base  production as is; run first and again later as base2, to measure restart-to-restart noise
#   ram   lookup table (PLE, 38 GB) in pinned host RAM instead of reading rows from disk each step (ENGRAM disk_offload false)
#   thp   ram + transparent huge pages for the table
#   moe   best of the above + the A100 Triton MoE config under our device name (only the 4 BF16-expert layers use Triton)
#   seq16 best so far with MAX_SEQS 16 instead of 8 (from PixelML's 170HX setup: 16 sequences, c=16 ~1,040 tok/s)
# Skipped after research: SGLang (no CUDA W8A8-INT8 MoE, no SM80 support) and the newest vLLM nightly (sm80 patch: 6 hunks fail).
# Winners (rules in decide()) are combined and certified: function, multi-turn, tool stream, effort, vision, agent x5.
# If certified they become prod.env (old one kept as prod-pre-night.env). Whatever happens, production ends on prod.env, boot-safe.
set -u
S=/root/tune/q4/SUMMARY.md; Q=/root/tune/q4; E=/etc/qwen4; T=$Q/r; mkdir -p $T
log() { echo "- $(date -u +%T) [night-perf] $*" >> $S; }
PROD_UP=0
restart_to() {
  local n; n=$(grep -c "done in" /var/log/qwen4-warmup.log)
  ln -sfn "$1" $E/active.env; systemctl restart qwen4-server
  for i in $(seq 1 150); do (( $(grep -c "done in" /var/log/qwen4-warmup.log) > n )) && return 0; sleep 10; done; return 1
}
finish() {
  if [ $PROD_UP != 1 ] || [ "$(readlink $E/active.env)" != $E/prod.env ]; then restart_to $E/prod.env; fi
  ln -sfn $E/prod.env $E/active.env
  log "production: health $(curl -s -o /dev/null -w %{http_code} http://127.0.0.1:18020/health), active.env -> $(readlink $E/active.env), boot unit $(systemctl is-enabled qwen4-prod-at-boot), warm-up: $(tail -1 /var/log/qwen4-warmup.log | cut -c1-60) | NIGHT PERF DONE"
}
trap finish EXIT
: > $T/night-perf.jsonl.cur

variant() {  # NAME ENVFILE
  local n=$1 ef=$2 o
  /root/tune/q4/round.sh np-$n $ef startonly || { log "$n did not start: $(grep "\[np-$n\]" $S | tail -1 | cut -c1-300)"; return 1; }
  o=$(python3 $Q/np_measure.py np-$n $ef 2>&1 | tail -1); log "$o"
  grep -q "\"name\": \"np-$n\"" <(tail -1 $T/night-perf.jsonl) && tail -1 $T/night-perf.jsonl >> $T/night-perf.jsonl.cur
  return 0
}
mkenv() {  # NAME ENGRAM-JSON
  { grep -v -E "^(ENGRAM|VLLM_TUNED_CONFIG_FOLDER)=" $E/prod.env; echo "ENGRAM=$2"; } > $E/np-$1.env
}
memok() { awk '/MemAvailable/{exit !($2 > 42 * 1048576)}' /proc/meminfo; }
decide() {  # STAGE (engram|moe) [BEST] -> "WINNER | reasons"
python3 - "$1" $T/night-perf.jsonl.cur "${2:-np-base}" <<'PY'
import json, re, statistics as st, subprocess, sys
stage, path, best = sys.argv[1], sys.argv[2], sys.argv[3]
R = {}
for l in open(path):
    if l.strip():
        d = json.loads(l); R[d["name"]] = d
def kl(a, b):
    o = subprocess.run(["python3", "/root/tune/q4/kld_compare.py", a, b], capture_output=True, text=True, cwd="/root/tune/q4").stdout
    m = re.search(r"approx KL mean ([0-9.]+)", o)
    return float(m.group(1)) if m else None
bases = [R[n] for n in ("np-base", "np-base2") if n in R]
ref = {k: st.mean(b[k] for b in bases) for k in ("pp_geo", "ttft16k", "ttft4k", "code", "copy", "u8")}
noise = kl("np-base", "np-base2") if len(bases) == 2 else None
klmax = max(0.015, 1.5 * (noise or 0.01))
why = []
def ok_vs(r, b):
    bad = [] if r.get("checks_ok") else ["func/tool checks"]
    for k, f in (("code", .98), ("copy", .97), ("u8", .95), ("pp_geo", .97)):
        if not r.get(k) or r[k] < f * b[k]:
            bad.append(f"{k} {r.get(k)} < {f} x {b[k]:.0f}")
    if bad:
        why.append(f"{r['name']}: " + ", ".join(bad))
    return not bad
if stage == "engram":
    win = "np-base"
    if "np-ram" in R:
        r = R["np-ram"]; k = kl("np-base", "np-ram")
        if ok_vs(r, ref) and r["ttft16k"] <= 0.9 * ref["ttft16k"] and k is not None and k <= klmax:
            win = "np-ram"
        else:
            why.append(f"np-ram: TTFT 16K {r['ttft16k']} vs {ref['ttft16k']:.2f}, KL {k} (max {klmax:.4f})")
    if win == "np-ram" and "np-thp" in R:
        r, b = R["np-thp"], R["np-ram"]
        if ok_vs(r, ref) and (r["pp_geo"] >= 1.03 * b["pp_geo"] or r["ttft16k"] <= 0.95 * b["ttft16k"]):
            win = "np-thp"
        else:
            why.append(f"np-thp: prefill {r['pp_geo']} vs ram {b['pp_geo']}, TTFT 16K {r['ttft16k']} vs {b['ttft16k']}")
elif stage == "seq16":
    win = best
    if "np-seq16" in R and best in R:
        r, b = R["np-seq16"], R[best]
        g16 = (r.get("u16") or 0) / max(1e-9, b.get("u16") or 0)
        if ok_vs(r, b) and r["u8"] >= 0.97 * b["u8"] and g16 >= 1.15:
            win = "np-seq16"
        else:
            why.append(f"np-seq16: 16 users {r.get('u16')} vs {b.get('u16')} ({g16:.2f}x, needs 1.15), u8 {r['u8']} vs {b['u8']}")
else:
    win = best
    if "np-moe" in R and best in R:
        r, b = R["np-moe"], R[best]
        gain = st.mean(r[k] / b[k] for k in ("code", "u8", "pp_geo"))
        if ok_vs(r, b) and gain >= 1.02:
            win = "np-moe"
        else:
            why.append(f"np-moe: mean gain over {best} {gain:.3f} (needs 1.02)")
print(win, f"| ref = mean of {len(bases)} base runs: " + ", ".join(f"{k} {v:.2f}" for k, v in ref.items()),
      f"| KL base vs base2 {noise} |", "; ".join(why) or "all rules met")
PY
}

cp -p $E/prod.env $E/prod-pre-night.env
PROD_ENGRAM=$(grep "^ENGRAM=" $E/prod.env | cut -d= -f2-)
log "START: base, ram, thp, base2, then moe and seq16 on the best; prod.env saved as prod-pre-night.env; RAM $(free -g | awk '/^Mem/{print $2" GB, "$7" GB available"}')"

mkenv base "$PROD_ENGRAM"; variant base $E/np-base.env || exit 1
mkenv ram '{"disk_offload":false}'
if memok; then variant ram $E/np-ram.env; else log "ram skipped: less than 42 GB available ($(free -g | awk '/^Mem/{print $7}') GB)"; fi
mkenv thp '{"disk_offload":false,"use_thp":true}'
if grep -q '"name": "np-ram"' $T/night-perf.jsonl.cur && memok; then variant thp $E/np-thp.env; else log "thp skipped (ram did not run, or not enough memory)"; fi
mkenv base2 "$PROD_ENGRAM"; variant base2 $E/np-base2.env
python3 $Q/kld_compare.py np-base np-base2 np-ram np-thp 2>&1 | grep " vs " | while read -r l; do log "[kld] $l"; done

D1=$(decide engram); WIN1=${D1%% *}; log "lookup-table decision: $D1"
{ grep -v "^VLLM_TUNED_CONFIG_FOLDER=" $E/$WIN1.env; echo "VLLM_TUNED_CONFIG_FOLDER=/opt/qwen4/moe-configs"; } > $E/np-moe.env
variant moe $E/np-moe.env
D2=$(decide moe "$WIN1"); WIN2=${D2%% *}; log "MoE-config decision: $D2"
{ grep -v "^MAX_SEQS=" $E/$WIN2.env; echo "MAX_SEQS=16"; } > $E/np-seq16.env
variant seq16 $E/np-seq16.env
D3=$(decide seq16 "$WIN2"); WIN2=${D3%% *}; log "16-sequence decision: $D3"

if [ "$WIN2" = np-base ]; then log "no winner tonight - production stays as it was"; exit 0; fi
cp -p $E/$WIN2.env $E/prod-night.env
log "candidate $WIN2 -> certification as production: $(diff <(sort $E/prod-pre-night.env) <(sort $E/prod-night.env) | grep "^[<>]" | tr "\n" " ")"
cp -p $E/prod-night.env $E/prod.env
back() { cp -p $E/prod-pre-night.env $E/prod.env; restart_to $E/prod.env && PROD_UP=1; log "certification failed ($1) - back on the previous production config"; exit 1; }
restart_to $E/prod.env || back "did not come up"
cd /root/tune; ok=1
f=$(python3 -I func_check.py 18020 2>&1 | tail -1); log "cert func: $f"; echo "$f" | grep -q "FUNC ALL PASS" || ok=0
m=$(python3 -I multiturn_check.py 18020 2 20000 2>&1 | tail -1); log "cert multiturn: $m"; echo "$m" | grep -q "MULTITURN ALL PASS" || ok=0
t=$(python3 -I tool_stream_check.py prod-night 18020 48 4 2>&1 | tail -1); log "cert toolstream: $t"; echo "$t" | grep -q "TOOLSTREAM PASS" || ok=0
e=$(python3 $Q/effort_check.py 18020 2>&1 | tail -1); log "cert $e"; echo "$e" | grep -q "EFFORT CHECK PASS" || ok=0
v=$(/opt/qwen4/venv/bin/python $Q/vision_check.py 18020 2>&1 | tail -1); log "cert $v"; echo "$v" | grep -q "VISION PASS" || ok=0
[ $ok = 1 ] || back "a basic check"
cd $Q; python3 agent_check.py 18020 5 4 > $T/night-agent.txt 2>&1
R=$(python3 - $T/night-agent.txt <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
ok = sum(r["ok"] for r in rows); caps = sum(f == "step cap" for r in rows for f in r["faults"])
bad = [f for r in rows for f in r["faults"] if f != "step cap"]
fails = [f'{r["scenario"]}/{r["effort"]}' for r in rows if not r["ok"]]
keep = len(rows) >= 90 and ok >= 0.95 * len(rows) and caps <= 2 and not bad
print(f"{'KEEP' if keep else 'REJECT'} {ok}/{len(rows)} solved, {caps} step-cap, {len(bad)} malformed {bad[:3]}, failed: {' '.join(fails)}")
PY
)
log "cert agent x5: $(grep TOTAL $T/night-agent.txt) -> $R"
[ "${R%% *}" = KEEP ] || back "agent check"
PROD_UP=1
log "PRODUCTION -> $WIN2 (prod.env; previous config kept as prod-pre-night.env)"
