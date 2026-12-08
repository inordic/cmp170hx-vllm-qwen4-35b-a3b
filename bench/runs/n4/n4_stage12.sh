#!/bin/bash
# n4_stage12.sh - night 4 (2026-12-08), stages 1 and 2. Measurements only: production (prod.env) is back at the end.
#   stage 1: snailbrainx's sm80 patch set v4 (12-08) on the production weights, DFlash2 drafting 3 / 5 / 7 tokens,
#            against production itself (patch set v1) measured the same night
#   stage 2: with v4 and the best draft length of stage 1: Qwen's official FP8 weights (table on disk, then the 20.5 GB
#            FP8 table in pinned RAM), and our W8A8 weights with that FP8 table in RAM
set -u
Q=/root/tune/q4; N=$Q/n4; E=/etc/qwen4; S=$Q/SUMMARY.md; M=/opt/qwen4/models
log() { echo "- $(date -u +%T) [n4] $*" >> $S; }
restore() {
  if [ "$(readlink $E/active.env)" != "$E/prod.env" ] || ! curl -sf -o /dev/null http://127.0.0.1:18020/health; then
    $Q/round.sh n4-restore $E/prod.env startonly > /dev/null 2>&1; fi
  log "production: health $(curl -s -o /dev/null -w %{http_code} http://127.0.0.1:18020/health), active.env -> $(readlink $E/active.env), $(grep -E "^(MODEL|PATCHSET)=" $E/prod.env | tr "\n" " ")boot unit $(systemctl is-enabled qwen4-prod-at-boot) | STAGE12 DONE"
}
trap restore EXIT

log "STAGE 1: sm80 patch set v4 on the production weights, DFlash2 3/5/7 tokens, against production (v1)"
for n in n4-base n4-v4k3 n4-v4k5 n4-v4k7; do $N/n4_measure.sh $n $E/$n.env; done
python3 $N/n4_pick.py n4-base n4-v4k3 n4-v4k5 n4-v4k7 > $N/stage1.md 2>&1
log "stage 1 picked: $(tail -1 $N/stage1.md)"

K=$(python3 - <<'PY'
import json, math
rows = {}
for l in open("/root/tune/q4/n4/results.jsonl"):
    r = json.loads(l); rows[r["name"]] = r
b = rows.get("n4-base")
best, bs = 3, 0
for k in (3, 5, 7):
    r = rows.get(f"n4-v4k{k}")
    if not b or not r or r.get("failed") or not r.get("checks_ok"):
        continue
    s = math.exp(sum(math.log(r[x] / b[x]) for x in ("code", "copy", "doc", "u8", "u16")) / 5)
    if s > bs:
        best, bs = k, s
print(best)
PY
)
log "STAGE 2: weights and table location, with v4 and $K draft tokens"
mkenv() {  # NAME MODEL ENGRAM
  sed -e "s#^MODEL=.*#MODEL=$2#" -e "s#^ENGRAM=.*#ENGRAM=$3#" $E/n4-v4k$K.env > $E/$1.env
}
mkenv n4-fp8-disk $M/Qwen4-35B-A3B-FP8-prod '{"disk_offload":true}'
mkenv n4-fp8-ram $M/Qwen4-35B-A3B-FP8-prod '{"disk_offload":false}'
mkenv n4-w8fp8t-ram $M/Qwen4-35B-A3B-W8A8-INT8-fp8ple '{"disk_offload":false}'
$N/n4_measure.sh n4-fp8-disk $E/n4-fp8-disk.env qref
START_TIMEOUT=1500 $N/n4_measure.sh n4-fp8-ram $E/n4-fp8-ram.env
if grep -q '"name": "n4-fp8-ram", "failed"' $N/results.jsonl; then
  log "n4-w8fp8t-ram skipped: the FP8 table did not come up in pinned RAM with the smaller weights either"
else
  START_TIMEOUT=1500 $N/n4_measure.sh n4-w8fp8t-ram $E/n4-w8fp8t-ram.env qref
fi
python3 $N/n4_pick.py n4-base n4-v4k$K n4-fp8-disk n4-fp8-ram n4-w8fp8t-ram > $N/stage2.md 2>&1
log "stage 2 speed: $(tail -1 $N/stage2.md) (quality of the weights is scored against BF16 on a second machine next)"
