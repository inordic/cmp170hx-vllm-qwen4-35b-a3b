#!/usr/bin/env python3
# snail_bench.py - the patch author's decode test, rebuilt from the README of snailbrainx/qwen4-35b-sm80:
# lists = "count from 1 to 200", code = one Python task per user, prose = an explanation of hash maps;
# 400 tokens, temperature 0, thinking off. "whole" = tokens / total time (TTFT included),
# "stream" = tokens after the first / time after the first token. Totals over all users.
# usage: snail_bench.py PORT USERS[,USERS...]
import json, os, sys, time, threading, urllib.request

PORT = sys.argv[1]
USERS = [int(u) for u in sys.argv[2].split(",")]
KEY = open("/root/llm-api-key").read().strip() if os.path.exists("/root/llm-api-key") else ""
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
CODE = ["Write a Python function that parses an ISO 8601 date string and returns a datetime, with tests.",
        "Write a Python class implementing an LRU cache with get and put, with tests.",
        "Write a Python function that merges overlapping intervals, with tests.",
        "Write a Python script that counts word frequencies in a text file and prints the top 20.",
        "Write a Python function that validates a Sudoku board, with tests.",
        "Write a Python implementation of Dijkstra's shortest path on an adjacency list, with tests.",
        "Write a Python function that flattens an arbitrarily nested list, with tests.",
        "Write a Python async function that fetches several URLs concurrently with aiohttp and a timeout.",
        "Write a Python function that converts a Roman numeral to an integer and back, with tests.",
        "Write a Python CLI with argparse that renames files in a folder by a regex pattern.",
        "Write a Python function that computes the Levenshtein distance, with tests.",
        "Write a Python class for a thread-safe bounded queue using threading.Condition.",
        "Write a Python function that tokenizes and evaluates arithmetic expressions with + - * / and parentheses.",
        "Write a Python function that reads a CSV file and returns per-column statistics.",
        "Write a Python implementation of a trie with insert, search and prefix listing, with tests.",
        "Write a Python decorator that retries a function with exponential backoff, with tests."]
TASKS = {"lists": lambda i: "Count from 1 to 200, one number per line.",
         "code": lambda i: CODE[i % len(CODE)],
         "prose": lambda i: "Explain how hash maps work: hashing, buckets, collisions, resizing and their costs."}


def one(prompt, out):
    body = json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": 400, "min_tokens": 400, "temperature": 0, "stream": True,
                       "stream_options": {"include_usage": True},
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    h = {"Content-Type": "application/json"}
    if KEY:
        h["Authorization"] = "Bearer " + KEY
    t0 = time.time(); first = None; n = 0
    with urllib.request.urlopen(urllib.request.Request(URL, body, h), timeout=600) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("choices") and d["choices"][0]["delta"].get("content") and first is None:
                first = time.time()
            if d.get("usage"):
                n = d["usage"]["completion_tokens"]
    out.append((t0, first or time.time(), time.time(), n))


def run(task, users):
    out = []; th = [threading.Thread(target=one, args=(TASKS[task](i), out)) for i in range(users)]
    for t in th: t.start()
    for t in th: t.join()
    t0 = min(o[0] for o in out); t1 = max(o[2] for o in out); f0 = max(o[1] for o in out)
    tok = sum(o[3] for o in out)
    whole = tok / (t1 - t0)
    stream = sum((o[3] - 1) / max(o[2] - o[1], 1e-6) for o in out)
    return whole, stream, tok / users


def counters():
    m = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=30).read().decode()
    g = lambda k: sum(float(l.split()[-1]) for l in m.splitlines() if l.startswith(k))
    return g("vllm:spec_decode_num_draft_tokens_total"), g("vllm:spec_decode_num_accepted_tokens_total"), \
        g("vllm:spec_decode_num_drafts_total")


for task in TASKS:  # warmup
    run(task, 1)
res = {}
for u in USERS:
    for task in TASKS:
        d0, a0, s0 = counters()
        best = max((run(task, u) for _ in range(2)), key=lambda x: x[0])
        d1, a1, s1 = counters()
        acc = (a1 - a0) / max(s1 - s0, 1) + 1
        res[f"{u}u-{task}"] = [round(best[0]), round(best[1]), round(best[2]), round(acc, 2)]
        print(f"{u:2d} users {task:5s}: whole {best[0]:7.0f}  stream {best[1]:7.0f}  tok/req {best[2]:4.0f}  "
              f"mean accepted length {acc:.2f}", flush=True)
print("SNAIL " + json.dumps(res))
