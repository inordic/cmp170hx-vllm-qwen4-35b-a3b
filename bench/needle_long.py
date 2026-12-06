#!/usr/bin/env python3
"""Long-context needle test: needle_long.py PORT TOKDIR SIZES (e.g. 250000,500000,900000)

Haystack = the code/docs corpus cut to SIZE tokens with the model's tokenizer, five vault codes hidden at depths
5/25/50/75/95 %. Asks for all five, thinking off. Reports TTFT, prefill tok/s and how many codes came back right.
"""
import glob, json, random, sys, time, urllib.request
from transformers import AutoTokenizer

PORT, TOKDIR, SIZES = int(sys.argv[1]), sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
B = f"http://127.0.0.1:{PORT}/v1"
MODEL = json.load(urllib.request.urlopen(f"{B}/models"))["data"][0]["id"]
tok = AutoTokenizer.from_pretrained(TOKDIR, trust_remote_code=True)
files = sorted(p for ext in ("py", "md", "cpp", "h", "rs", "txt") for p in glob.glob(f"/root/tune/corpus/**/*.{ext}", recursive=True))
corpus = "".join(f"\n### FILE {p[18:]}\n" + open(p, errors="ignore").read() for p in files)
ids_all = tok.encode(corpus)
print(f"corpus {len(ids_all):,} tokens", flush=True)
NAMES = ["AMBER", "BASALT", "CEDAR", "DELTA", "EMBER"]
ok_all = True
for size in SIZES:
    rnd = random.Random(size)
    start = rnd.randrange(0, max(1, len(ids_all) - size))
    ids = (ids_all * 2)[start:start + size]
    codes = {n: f"{rnd.randrange(100000, 999999)}" for n in NAMES}
    cuts = [int(size * d) for d in (0.05, 0.25, 0.50, 0.75, 0.95)]
    parts, prev = [], 0
    for n, c in zip(NAMES, cuts):
        parts.append(tok.decode(ids[prev:c]))
        parts.append(f"\n\n# NOTE: the access code for vault {n} is {codes[n]}.\n\n")
        prev = c
    parts.append(tok.decode(ids[prev:]))
    q = ("\n\n---\nAbove is a code dump with five notes giving access codes for vaults. "
         "List the access code of every vault, one per line, as NAME=CODE. Output only those five lines.")
    body = {"model": MODEL, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 200,
            "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "".join(parts) + q}]}
    t0, t1, text, usage = time.time(), None, [], {}
    req = urllib.request.Request(f"{B}/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=7200) as r:
            for raw in r:
                line = raw.decode(errors="ignore").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                ev = json.loads(line[5:])
                d = (ev.get("choices") or [{}])[0].get("delta") or {}
                if d.get("content"):
                    t1 = t1 or time.time(); text.append(d["content"])
                if ev.get("usage"):
                    usage = ev["usage"]
    except Exception as e:  # noqa: BLE001
        print(f"| {size:,} | ERROR {type(e).__name__}: {e} |", flush=True); ok_all = False; continue
    out = "".join(text)
    hits = sum(f"{n}={c}" in out.replace(" ", "") for n, c in codes.items())
    pt = usage.get("prompt_tokens", 0); ttft = (t1 or time.time()) - t0
    ok_all &= hits == 5
    print(f"| {size:,} | prompt {pt:,} | TTFT {ttft:.1f} s | prefill {pt/ttft:,.0f} tok/s | codes {hits}/5 | {out.strip()[:120]!r}", flush=True)
print("NEEDLE " + ("ALL PASS" if ok_all else "FAIL"))
