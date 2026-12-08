#!/usr/bin/env python3
"""n4_pick.py BASE NAME [NAME...] - table of night-4 variants against BASE, and the best one.
Speed score = geometric mean of code, copy, decode after documents, 8 users and 16 users (our test: temperature 0.6,
thinking on), relative to BASE. The patch author's test (temperature 0, thinking off) is scored the same way over its
9 numbers (lists/code/prose x 1/8/16 users, whole request). Variants that failed to start or failed a check are out.
Prints the table, then 'BEST <name> <score>' (BASE if nothing beats it by more than 2%)."""
import json, math, sys

rows = {}
for l in open("/root/tune/q4/n4/results.jsonl"):
    r = json.loads(l)
    rows[r["name"]] = r  # the latest line per name wins
base, names = sys.argv[1], sys.argv[1:]
KEYS = ["code", "copy", "doc", "u8", "u16"]


def geo(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def score(r):
    b = rows[base]
    return geo([r[k] / b[k] for k in KEYS])


def snail(r):
    b = rows[base]
    if not r.get("snail") or not b.get("snail"):
        return None
    return geo([r["snail"][k][0] / b["snail"][k][0] for k in b["snail"]])


print(f"| variant | KV pool | prefill geo | TTFT 16K | code | copy | after docs | 4u | 8u | 16u | speed score | "
      f"author's test 1u code/prose | 16u code | author score | KL vs prod |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
best, bs = base, 1.02
for n in names:
    r = rows.get(n)
    if not r or r.get("failed"):
        print(f"| {n} | did not start | | | | | | | | | | | | | |")
        continue
    s, a = score(r), snail(r)
    sn = r.get("snail") or {}
    ok = r.get("checks_ok")
    print(f"| {n} | {r.get('kv_pool') or 0:,} | {r['pp_geo']:,} | {r['ttft16k']} | {r['code']} | {r['copy']} | {r['doc']} | "
          f"{r['u4']} | {r['u8']} | {r['u16']} | {s:.3f}{'' if ok else ' CHECK FAIL'} | "
          f"{sn.get('1u-code', [0, 0])[1]} / {sn.get('1u-prose', [0, 0])[1]} | {sn.get('16u-code', [0])[0]} | "
          f"{a if a is None else round(a, 3)} | {r.get('kl_vs_prod')} |")
    if ok and n != base and s > bs:
        best, bs = n, s
print(f"BEST {best} {bs if best != base else 1.0:.3f}")
