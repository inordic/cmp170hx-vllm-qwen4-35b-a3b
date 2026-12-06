#!/usr/bin/env python3
"""Split gen_data.py output for drafter training.

  split.py DATA.jsonl MAX_CHUNK_TOKENS [EVAL_PCT=3]

Writes eval.jsonl (holdout picked by item id, so both turns of a conversation and both steps of a tool item stay on
the same side) and train.jsonl next to DATA, keeping only rows extract.py can use. train.jsonl is shuffled (fixed seed),
so every chunk is a fair mix of all sources and lengths. Chunks are equal-sized: the fewest chunks of at most about
MAX_CHUNK_TOKENS stored tokens. Prints one line per training chunk, 'START END STORED_TOKENS PREFILL_TOKENS' (row range
in train.jsonl; stored = prompt capped at the 2056-token context extract.py keeps + output; prefill = what the export
has to run through the model), and to stderr one summary line 'TOTAL <train samples> <stored tokens> eval <n>'.
"""
import json, math, os, random, sys, zlib

src, chunk = sys.argv[1], int(sys.argv[2])
pct = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
CTX = int(os.environ.get("DFLASH_CTX", "2056"))
MAX_LEN = 32768
d = os.path.dirname(os.path.abspath(src))
train, n_eval = [], 0
with open(src) as f, open(f"{d}/eval.jsonl", "w") as fe:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        p, o = r.get("prompt_ids"), r.get("out_ids")
        if not p or not o or len(p) + len(o) > MAX_LEN - 1:
            continue
        if zlib.crc32(r["id"].encode()) % 1000 < pct * 10:
            fe.write(line)
            n_eval += 1
        else:
            train.append(((min(len(p), CTX) if CTX else len(p)) + len(o), len(p) + len(o), line))
random.Random(20261205).shuffle(train)
with open(f"{d}/train.jsonl", "w") as ft:
    for _, _, line in train:
        ft.write(line)
total = sum(t[0] for t in train)
target = total / max(1, math.ceil(total / chunk)) if total else chunk
start, acc, pf = 0, 0, 0
for i, (n, m, _) in enumerate(train):
    acc += n
    pf += m
    if acc >= target:
        print(start, i + 1, acc, pf)
        start, acc, pf = i + 1, 0, 0
if start < len(train):
    print(start, len(train), acc, pf)
print(f"TOTAL {len(train)} {total} eval {n_eval}", file=sys.stderr)
