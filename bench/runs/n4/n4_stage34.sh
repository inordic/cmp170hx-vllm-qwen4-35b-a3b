#!/bin/bash
# n4_stage34.sh WINNER_ENV MTP_MODEL - night 4, stages 3 and 4, on the winner of stages 1-2 (weights chosen on speed
# and on divergence from BF16). Measurements only: production (prod.env) is back at the end.
#   stage 3: BF16 KV cache at 512K context against FP8 KV at 1M (500K is acceptable if it buys speed). It is taken only
#            if it is clearly faster: speed score >= 1.03, or prefill >= +8% with the speed score >= 0.99
#   stage 4: Qwen's updated MTP head (12-07) drafting 2 / 3 (/ 4 if 3 beats 2) tokens against DFlash2, on that profile
# Writes n4/stage34.md and n4/final.env (the best profile of all stages; BASE if nothing won).
set -u
Q=/root/tune/q4; N=$Q/n4; E=/etc/qwen4; S=$Q/SUMMARY.md
W=$1; MTPM=$2
log() { echo "- $(date -u +%T) [n4] $*" >> $S; }
restore() {
  if [ "$(readlink $E/active.env)" != "$E/prod.env" ] || ! curl -sf -o /dev/null http://127.0.0.1:18020/health; then
    $Q/round.sh n4-restore $E/prod.env startonly > /dev/null 2>&1; fi
  log "production: health $(curl -s -o /dev/null -w %{http_code} http://127.0.0.1:18020/health), active.env -> $(readlink $E/active.env), boot unit $(systemctl is-enabled qwen4-prod-at-boot) | STAGE34 DONE"
}
trap restore EXIT
wn=$(basename $W .env)
score() {  # NAME -> "speed_score prefill_ratio" against $wn
  python3 - "$1" "$wn" <<'PY'
import json, math, sys
rows = {}
for l in open("/root/tune/q4/n4/results.jsonl"):
    r = json.loads(l); rows[r["name"]] = r
r, b = rows.get(sys.argv[1]), rows[sys.argv[2]]
if not r or r.get("failed") or not r.get("checks_ok"):
    print("0 0"); sys.exit()
s = math.exp(sum(math.log(r[k] / b[k]) for k in ("code", "copy", "doc", "u8", "u16")) / 5)
print(f"{s:.4f} {r['pp_geo'] / b['pp_geo']:.4f}")
PY
}

log "STAGE 3: BF16 KV at 512K on $wn"
sed -e "s#^KV_DTYPE=.*#KV_DTYPE=#" -e "s#^MAX_LEN=.*#MAX_LEN=524288#" $W > $E/n4-bf16kv.env
$N/n4_measure.sh n4-bf16kv $E/n4-bf16kv.env qref
read s p <<< "$(score n4-bf16kv)"
B=$W
if python3 -c "import sys; s,p=$s,$p; sys.exit(0 if (s >= 1.03 or (p >= 1.08 and s >= 0.99)) else 1)"; then
  B=$E/n4-bf16kv.env; log "stage 3: BF16 KV at 512K taken (speed score $s, prefill x$p)"
else
  log "stage 3: FP8 KV at 1M stays (BF16 KV at 512K: speed score $s, prefill x$p)"
fi
bn=$(basename $B .env)

log "STAGE 4: Qwen's updated MTP head on $bn"
mk() { grep -v -E "^(SPEC_JSON|MTP_N)=" $B | sed "s#^MODEL=.*#MODEL=$MTPM#" > $E/$1.env; echo "MTP_N=$2" >> $E/$1.env; }
mk n4-mtp2 2; mk n4-mtp3 3; mk n4-mtp4 4
$N/n4_measure.sh n4-mtp2 $E/n4-mtp2.env
$N/n4_measure.sh n4-mtp3 $E/n4-mtp3.env
read s2 p2 <<< "$(score n4-mtp2)"; read s3 p3 <<< "$(score n4-mtp3)"
if python3 -c "import sys; sys.exit(0 if $s3 > $s2 else 1)"; then $N/n4_measure.sh n4-mtp4 $E/n4-mtp4.env; fi

# the best of: the stage-3 profile and the MTP variants, by speed score against the stage-2 winner
python3 $N/n4_pick.py $wn $bn n4-mtp2 n4-mtp3 n4-mtp4 > $N/stage34.md 2>&1
F=$(python3 - "$wn" "$bn" <<'PY'
import json, math, sys
rows = {}
for l in open("/root/tune/q4/n4/results.jsonl"):
    r = json.loads(l); rows[r["name"]] = r
w, b = sys.argv[1], sys.argv[2]
sc = lambda r: math.exp(sum(math.log(r[k] / rows[w][k]) for k in ("code", "copy", "doc", "u8", "u16")) / 5)
best, bs = b, sc(rows[b]) * 1.02  # MTP has to beat the DFlash2 profile by 2%
for n in ("n4-mtp2", "n4-mtp3", "n4-mtp4"):
    r = rows.get(n)
    if r and not r.get("failed") and r.get("checks_ok") and sc(r) > bs:
        best, bs = n, sc(r)
print(best)
PY
)
cp -p $E/$F.env $N/final.env
log "stages 3-4 pick: $F -> n4/final.env ($(grep -E "^(MODEL|KV_DTYPE|MAX_LEN|MTP_N|SPEC_JSON|PATCHSET)=" $E/$F.env | tr "\n" " "))"
