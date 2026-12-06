#!/usr/bin/env python3
"""kld_probe.py NAME PORT [N_SLICES] [SLICE_CHARS]: prompt log-probabilities (top 10 + actual token) for fixed text
slices from the tuning corpus, so two server configs can be compared token by token (ΔNLL, top-1 agreement, KL).
Output: /root/tune/q4/kld/NAME.json"""
import json, os, sys, time, urllib.request
from pathlib import Path

NAME, PORT = sys.argv[1], int(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 16
CH = int(sys.argv[4]) if len(sys.argv) > 4 else 6000
B = f"http://127.0.0.1:{PORT}/v1"
M = json.load(urllib.request.urlopen(f"{B}/models"))["data"][0]["id"]

# fixed, varied slices: every file in the corpus sorted by path, take N evenly spaced files, CH chars from the middle
files = sorted(p for p in Path("/root/tune/corpus").rglob("*") if p.is_file() and p.stat().st_size > 3 * CH)
pick = [files[i * len(files) // N] for i in range(N)]
out = []
t0 = time.time()
for f in pick:
    txt = f.read_text(errors="ignore")
    mid = len(txt) // 2
    s = txt[mid - CH // 2: mid + CH // 2]
    body = {"model": M, "prompt": s, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 10}
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"{B}/completions", data=json.dumps(body).encode(),
                                                                headers={"Content-Type": "application/json"}), timeout=600))
    pos = []
    for d in r["choices"][0]["prompt_logprobs"][1:]:
        items = {int(k): (v["logprob"], v["rank"]) for k, v in d.items()}
        act = next(iter(d))  # first key is the actual prompt token
        pos.append({"a": int(act), "top": {k: lp for k, (lp, rk) in items.items() if rk <= 10}, "alp": d[act]["logprob"]})
    out.append({"file": str(f.relative_to("/root/tune/corpus")), "pos": pos})
os.makedirs("/root/tune/q4/kld", exist_ok=True)
Path(f"/root/tune/q4/kld/{NAME}.json").write_text(json.dumps(out))
n = sum(len(x["pos"]) for x in out)
nll = sum(-p["alp"] for x in out for p in x["pos"]) / n
print(f"KLD PROBE {NAME}: {len(out)} slices, {n} positions, mean NLL {nll:.4f}, {time.time() - t0:.0f}s")
