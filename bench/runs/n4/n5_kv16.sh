#!/bin/bash
# n5_kv16.sh - FP16 against BF16 KV cache on the production profile (asked 2026-12-09).
# Same weights, table in RAM, patch v4, MTP-3, 512K; only KV_DTYPE differs.
# Order: FP16 first, then production itself (BF16) re-measured in the same session as the fair baseline.
# Measuring prod.env last also restores production; the trap restarts it if anything went wrong.
set -u
Q=/root/tune/q4; N=$Q/n4; E=/etc/qwen4; S=$Q/SUMMARY.md
log() { echo "- $(date -u +%T) [n5] $*" >> $S; }
restore() {
  if [ "$(readlink $E/active.env)" != "$E/prod.env" ] || ! curl -sf -o /dev/null http://127.0.0.1:18020/health; then
    ln -sf $E/prod.env $E/active.env; systemctl restart qwen4-server
    t0=$(date +%s)
    until curl -sf -o /dev/null http://127.0.0.1:18020/health; do
      sleep 10; [ $(( $(date +%s)-t0 )) -gt 2700 ] && { log "production NOT healthy after 45 min"; break; }
    done
    log "production restored"
  fi
  log "N5 DONE"
}
trap restore EXIT
log "START: FP16 against BF16 KV cache on the production profile"
sed "s#^KV_DTYPE=.*#KV_DTYPE=float16#" $E/prod.env > $E/n5-fp16kv.env
grep -q "^KV_DTYPE=float16$" $E/n5-fp16kv.env || { log "env edit failed"; exit 1; }
$N/n4_measure.sh n5-fp16kv $E/n5-fp16kv.env
$N/n4_measure.sh n5-bf16kv $E/prod.env
for p in "n4-mtp3 n5-bf16kv" "n4-mtp3 n5-fp16kv" "n5-bf16kv n5-fp16kv"; do
  log "[kld] $(python3 $Q/kld_compare.py $p 2>&1 | grep -E ' vs |Error|No such' | head -1)"
done
python3 - <<'PY' >> $S
import json, math
rows = {}
for l in open("/root/tune/q4/n4/results.jsonl"):
    r = json.loads(l)
    if r.get("name") in ("n4-mtp3", "n5-bf16kv", "n5-fp16kv"):
        rows[r["name"]] = r
b = rows.get("n5-bf16kv")
K = ["code", "copy", "doc", "u8", "u16"]
geo = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
for n in ("n4-mtp3", "n5-bf16kv", "n5-fp16kv"):
    r = rows.get(n)
    if not r or "code" not in r:
        print(f"- [n5] {n}: no result ({(r or {}).get('failed', 'missing')})"); continue
    sc = geo([r[k] / b[k] for k in K]) if b and "code" in b else float("nan")
    sn = geo([r["snail"][k][0] / b["snail"][k][0] for k in b["snail"]]) if b and r.get("snail") and b.get("snail") else float("nan")
    print(f"- [n5] {n}: KV pool {r.get('kv_pool') or 0:,} | prefill geo {r['pp_geo']:,} | TTFT16K {r['ttft16k']} s | "
          f"code {r['code']} copy {r['copy']} docs {r['doc']} | u4/u8/u16 {r['u4']}/{r['u8']}/{r['u16']} | "
          f"checks {'ok' if r.get('checks_ok') else 'FAIL'} | score vs n5-bf16kv {sc:.3f} | author's test vs n5-bf16kv {sn:.3f}")
PY
