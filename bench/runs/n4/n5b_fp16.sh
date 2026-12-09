#!/bin/bash
# n5b_fp16.sh - the whole model in FP16 (so the KV cache is FP16 too) against production (BF16), asked 2026-12-09.
# vLLM refuses an FP16 KV cache with a BF16 model ("incompatible with dtype"). start.sh passes --dtype bfloat16;
# a later --dtype float16 in EXTRA_ARGS wins. Baseline: n5-bf16kv, production re-measured at 07:26 the same morning.
set -u
Q=/root/tune/q4; N=$Q/n4; E=/etc/qwen4; S=$Q/SUMMARY.md
log() { echo "- $(date -u +%T) [n5b] $*" >> $S; }
restore() {
  if [ "$(readlink $E/active.env)" != "$E/prod.env" ] || ! curl -sf -o /dev/null http://127.0.0.1:18020/health; then
    ln -sf $E/prod.env $E/active.env; systemctl restart qwen4-server
    t0=$(date +%s)
    until curl -sf -o /dev/null http://127.0.0.1:18020/health; do
      sleep 10; [ $(( $(date +%s)-t0 )) -gt 2700 ] && { log "production NOT healthy after 45 min"; break; }
    done
    log "production restored"
  fi
  log "N5B DONE"
}
trap restore EXIT
log "START: the whole model in FP16 (FP16 KV cache) against production in BF16"
sed -e "s#^KV_DTYPE=.*#KV_DTYPE=#" -e "s#^EXTRA_ARGS=.*#EXTRA_ARGS=--enable-chunked-prefill --dtype float16#" $E/prod.env > $E/n5-fp16.env
grep -q "^EXTRA_ARGS=--enable-chunked-prefill --dtype float16$" $E/n5-fp16.env || { log "env edit failed"; exit 1; }
$N/n4_measure.sh n5-fp16 $E/n5-fp16.env
grep -a -m3 -iE "dtype=torch|dtype float16|float16" $Q/r/n5-fp16-startlog.txt | cut -c1-250 | while read -r l; do log "[startlog] $l"; done
for p in "n5-bf16kv n5-fp16" "n4-mtp3 n5-fp16"; do
  log "[kld] $(python3 $Q/kld_compare.py $p 2>&1 | grep -E ' vs |Error' | head -1)"
done
python3 - <<'PY' >> $S
import json, math
rows = {}
for l in open("/root/tune/q4/n4/results.jsonl"):
    r = json.loads(l)
    if r.get("name") in ("n4-mtp3", "n5-bf16kv", "n5-fp16"):
        rows[r["name"]] = r
b = rows.get("n5-bf16kv")
K = ["code", "copy", "doc", "u8", "u16"]
geo = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
for n in ("n4-mtp3", "n5-bf16kv", "n5-fp16"):
    r = rows.get(n)
    if not r or "code" not in r:
        print(f"- [n5b] {n}: no result ({(r or {}).get('failed', 'missing')})"); continue
    sc = geo([r[k] / b[k] for k in K])
    sn = geo([r["snail"][k][0] / b["snail"][k][0] for k in b["snail"]]) if r.get("snail") and b.get("snail") else float("nan")
    print(f"- [n5b] {n}: KV pool {r.get('kv_pool') or 0:,} | prefill geo {r['pp_geo']:,} | TTFT16K {r['ttft16k']} s | "
          f"code {r['code']} copy {r['copy']} docs {r['doc']} | u4/u8/u16 {r['u4']}/{r['u8']}/{r['u16']} | "
          f"checks {'ok' if r.get('checks_ok') else 'FAIL'} | score vs n5-bf16kv {sc:.3f} | author's test vs n5-bf16kv {sn:.3f}")
PY
