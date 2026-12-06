#!/usr/bin/env python3
"""Decode speed on answers that copy the prompt (quoting, code edits), single stream.

Each task gives a source file and asks for the whole file back with one small change, thinking off, greedy, so
most of the answer can be drafted by prompt lookup. Per request: decode tok/s, first token excluded. Mean acceptance
length from vLLM's spec decode counters.

usage: copy_decode.py NAME PORT        results: /root/tune/copy-NAME.json
"""
import json, statistics, sys, time, urllib.request
from pathlib import Path

NAME, PORT = sys.argv[1], int(sys.argv[2])
BASE = f"http://127.0.0.1:{PORT}"
KEY = Path("/root/llm-api-key").read_text().strip()
HDR = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
MODEL = json.load(urllib.request.urlopen(urllib.request.Request(f"{BASE}/v1/models", headers=HDR)))["data"][0]["id"]
SRC = Path("/root/tune/corpus/Strata/serve/server.py").read_text(errors="ignore")


def cut(a: int, n: int) -> str:
    """n characters of SRC starting at the first line break after a, ending on a line break"""
    a = SRC.index("\n", a) + 1
    b = SRC.rindex("\n", a, a + n) + 1
    return SRC[a:b]


TASKS = [
    "Here is a file:\n\n```python\n" + cut(0, 9000) + "```\n\nReturn the complete file exactly as it is, with one change: "
    "add the comment `# reviewed` as the first line. Output only the file in one code block.",
    "Here is a file:\n\n```python\n" + cut(30000, 6000) + "```\n\nReturn the complete file with every `print(` call "
    "replaced by `log.info(` and nothing else changed. Output only the file in one code block.",
    "Quote the following text back word for word, then add one sentence summarising it:\n\n" + cut(60000, 9000),
]


def metric(name: str) -> float:
    body = urllib.request.urlopen(f"{BASE}/metrics", timeout=10).read().decode()
    return sum(float(l.split()[-1]) for l in body.splitlines() if l.startswith(name + "{") or l.startswith(name + " "))


def one(task: str) -> dict:
    body = {"model": MODEL, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 3500,
            "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": task}]}
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", data=json.dumps(body).encode(), headers=HDR)
    t0, t_first, t_last, usage = time.time(), None, None, {}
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
    return {"prompt": usage["prompt_tokens"], "gen": c, "ttft": round(t_first - t0, 2),
            "tg": round((c - 1) / max(1e-6, t_last - t_first), 1)}


one("Say hello.")
a0, d0 = metric("vllm:spec_decode_num_accepted_tokens_total"), metric("vllm:spec_decode_num_drafts_total")
rows = []
for rep in range(2):
    for t in TASKS:
        rows.append(one(t))
        print(json.dumps(rows[-1]), flush=True)
a1, d1 = metric("vllm:spec_decode_num_accepted_tokens_total"), metric("vllm:spec_decode_num_drafts_total")
acc = 1 + (a1 - a0) / max(1, d1 - d0)
Path(f"/root/tune/copy-{NAME}.json").write_text(json.dumps({"rows": rows, "acceptance_length": acc}, indent=1))
tgs = [r["tg"] for r in rows]
print(f"| {NAME} | copy decode tok/s median {statistics.median(tgs):.1f} (min {min(tgs)}, max {max(tgs)}) | "
      f"mean acceptance length {acc:.2f} | {sum(r['gen'] for r in rows)} tokens |")
print("COPY DONE")
