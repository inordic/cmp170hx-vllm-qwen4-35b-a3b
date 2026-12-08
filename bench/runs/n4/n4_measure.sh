#!/bin/bash
# n4_measure.sh NAME ENVFILE [qref] - start a profile and measure it the same way for every variant of night 4:
#   np_measure.py: memory, fresh TTFT 4K/16K, prefill 1K-250K with the decode after each document (temperature 0.6,
#     thinking on), code and copy decode, 4/8/16 users, function + tool-stream checks, KL probe
#   snail_bench.py: the patch author's test (temperature 0, thinking off, 400 tokens; 1/8/16 users)
#   qref: prompt log-probs of a fixed quality corpus (scored against BF16 on a second machine afterwards)
# One JSON line per variant goes to n4/results.jsonl.
set -u
Q=/root/tune/q4; N=$Q/n4; S=$Q/SUMMARY.md
log() { echo "- $(date -u +%T) [n4] $*" >> $S; }
n=$1; e=$2
if ! $Q/round.sh $n $e startonly; then
  log "[$n] did not start"; echo "{\"name\": \"$n\", \"failed\": \"start\"}" >> $N/results.jsonl; exit 2
fi
grep -a -i -E "sm80|humming|marlin_v3|lossless|draft lm_head|W8A16" $Q/r/$n-startlog.txt | grep -a -v -i "warn" | cut -c1-300 | head -30 > $N/$n-patchlog.txt
o=$(python3 $Q/np_measure.py $n $e 2>&1 | tail -1); log "$o"
b=$(cd $Q && python3 -I snail_bench.py 18020 1,8,16 2>&1 | tee $N/$n-snail.txt | grep "^SNAIL")
log "[$n] patch author's test: ${b#SNAIL }"
k=$(python3 $Q/kld_compare.py np-normal $n 2>&1 | grep " vs "); log "[$n] [kld] $k"
if [ "${3:-}" = qref ]; then
  (cd /root/qref && python3 -I qref_fetch.py corpus.jsonl $n 18020 1500 > fetch-$n.log 2>&1)
  log "[$n] qref fetched: $(ls /root/qref/$n | wc -l) files, $(tail -1 /root/qref/fetch-$n.log)"
fi
python3 - "$n" "$e" "${b#SNAIL }" "$k" <<'PY' >> $N/results.jsonl
import json, re, statistics as st, sys
n, e, snail, kld = sys.argv[1:5]
perf = [json.loads(l) for l in open("/root/tune/q4/r/night-perf.jsonl") if f'"name": "{n}"' in l][-1]
ex = json.load(open(f"/root/tune/exact-{n}.json"))
perf["doc"] = round(st.median(r["tg"] for r in ex), 1)
perf["doc_by_size"] = {str(s): round(st.median(r["tg"] for r in ex if r["size"] == s), 1) for s in sorted({r["size"] for r in ex})}
try:
    perf["snail"] = json.loads(snail)
except Exception:
    perf["snail"] = None
m = re.search(r"top-1 agreement ([0-9.]+)% \| approx KL mean ([0-9.]+)", kld)
perf["kl_vs_prod"] = [float(m.group(1)), float(m.group(2))] if m else None
log = open(f"/root/tune/q4/r/{n}-startlog.txt", errors="ignore").read()
m = re.search(r"GPU KV cache size: ([0-9,]+) tokens", log)
perf["kv_pool"] = int(m.group(1).replace(",", "")) if m else None
perf["env_lines"] = [l.strip() for l in open(e) if l.strip() and not l.startswith("#")]
print(json.dumps(perf))
PY
log "[$n] MEASURED"
