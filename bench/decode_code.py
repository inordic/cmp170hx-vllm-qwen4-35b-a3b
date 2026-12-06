#!/usr/bin/env python3
"""Decode speed on coding work (what MTP depth is for): single stream, code-writing prompts.

Per request: decode tok/s over the whole answer (reasoning + code), first token excluded. Also reads vLLM's spec
decode counters before/after for the mean acceptance length (accepted tokens per draft step + 1).

usage: decode_code.py NAME PORT [GEN]       results: /root/tune/decode-NAME.json
"""
import json, statistics, sys, time, urllib.request
from pathlib import Path

NAME, PORT = sys.argv[1], int(sys.argv[2])
GEN = int(sys.argv[3]) if len(sys.argv) > 3 else 768
BASE = f"http://127.0.0.1:{PORT}"
KEY = Path("/root/llm-api-key").read_text().strip()
HDR = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
MODEL = json.load(urllib.request.urlopen(urllib.request.Request(f"{BASE}/v1/models", headers=HDR)))["data"][0]["id"]
SRC = Path("/root/tune/corpus/Strata/serve/server.py").read_text(errors="ignore")
TASKS = [
    "Write a complete Python module implementing an LRU cache with TTL expiry, thread safety and unit tests.",
    "Write a TypeScript Express server with JWT auth middleware, input validation with zod and three CRUD routes.",
    "Write a Rust function that parses an INI file into a HashMap<String, HashMap<String, String>>, with tests.",
    "Write a bash script that rotates logs in a directory: gzip files older than 1 day, delete older than 14 days.",
    "Refactor this function to be clearer and add type hints and a docstring:\n\n" + SRC[20000:23000],
    "Write a SQL schema for a multi-tenant ticketing system plus 5 example queries with indexes explained.",
]


def metric(name: str) -> float:
    body = urllib.request.urlopen(f"{BASE}/metrics", timeout=10).read().decode()
    return sum(float(l.split()[-1]) for l in body.splitlines() if l.startswith(name + "{") or l.startswith(name + " "))


def one(task: str) -> dict:
    body = {"model": MODEL, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": GEN,
            "temperature": 0.6, "messages": [{"role": "user", "content": task}]}
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", data=json.dumps(body).encode(), headers=HDR)
    t_first = t_last = None
    usage = {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode(errors="ignore").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            d = (ev.get("choices") or [{}])[0].get("delta") or {}
            if d.get("content") or d.get("reasoning") or d.get("reasoning_content"):
                t_first = t_first or time.time()
                t_last = time.time()
            if ev.get("usage"):
                usage = ev["usage"]
    c = usage["completion_tokens"]
    return {"gen": c, "tg": round((c - 1) / max(1e-6, t_last - t_first), 1)}


one("Say hello.")
a0, d0 = metric("vllm:spec_decode_num_accepted_tokens_total"), metric("vllm:spec_decode_num_drafts_total")
rows = []
for rep in range(2):
    for t in TASKS:
        rows.append(one(t))
        print(json.dumps(rows[-1]), flush=True)
a1, d1 = metric("vllm:spec_decode_num_accepted_tokens_total"), metric("vllm:spec_decode_num_drafts_total")
acc = 1 + (a1 - a0) / max(1, d1 - d0)
Path(f"/root/tune/decode-{NAME}.json").write_text(json.dumps({"rows": rows, "acceptance_length": acc}, indent=1))
tgs = [r["tg"] for r in rows]
print(f"| {NAME} | decode tok/s median {statistics.median(tgs):.1f} (min {min(tgs)}, max {max(tgs)}) | "
      f"mean acceptance length {acc:.2f} | {sum(r['gen'] for r in rows)} tokens |")
print("DECODE DONE")
