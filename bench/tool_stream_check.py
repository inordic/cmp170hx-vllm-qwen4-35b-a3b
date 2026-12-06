#!/usr/bin/env python3
"""Streaming tool-call envelope check: N streaming chat requests with tools, C at a time.

A request counts as a LEAK when Qwen3 XML tool-call tags show up in delta.content, MISSING when the ask needs a tool
and no tool_calls arrived, BADARGS when a call's arguments are not a JSON object. A quarter of the requests carry a
~20K-token document first (long-prompt admissions next to tool traffic) and a quarter use tool_choice "required".

usage: tool_stream_check.py NAME PORT [N] [C]       results: /root/tune/toolstream-NAME.json
"""
import json, random, sys, threading, urllib.request
from pathlib import Path

NAME, PORT = sys.argv[1], int(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 48
C = int(sys.argv[4]) if len(sys.argv) > 4 else 4
BASE = f"http://127.0.0.1:{PORT}/v1"
KEY = Path("/root/llm-api-key").read_text().strip()
HDR = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
MODEL = json.load(urllib.request.urlopen(urllib.request.Request(f"{BASE}/models", headers=HDR)))["data"][0]["id"]
TEXT = "".join(p.read_text(errors="ignore") for pat in ("src/**/*.cpp", "docs/*.md", "serve/*.py")
               for p in sorted(Path("/root/tune/corpus/Strata").glob(pat)))
TAGS = ("<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "</parameter>")


def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}


TOOLS = [
    fn("get_weather", "Current weather for a city.",
       {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, ["city"]),
    fn("read_file", "Read a file from the repository.", {"path": {"type": "string"}}, ["path"]),
    fn("search_web", "Search the web.",
       {"query": {"type": "string"}, "max_results": {"type": "integer", "minimum": 1, "maximum": 10}}, ["query"]),
    fn("create_event", "Create a calendar event.",
       {"title": {"type": "string"}, "start": {"type": "string", "description": "ISO 8601"},
        "end": {"type": "string", "description": "ISO 8601"},
        "attendees": {"type": "array", "items": {"type": "string"}}}, ["title", "start", "end"]),
]
ASKS = [
    "What's the weather in Gothenburg and in Oslo right now, in celsius?",
    "Open src/app/config.py and tell me which port the server listens on.",
    "Search the web for the latest vLLM release notes, 3 results.",
    "Create an event 'Design review' on 2026-12-03 from 10:00 to 11:00 UTC with ana@example.com and bo@example.com.",
    "Read README.md and docs/setup.md, then tell me how to install the project.",
    "Find the weather in Tokyo in fahrenheit and search the web for 'Tokyo events this weekend'.",
]
lock = threading.Lock()
rows = []


def one(i: int) -> None:
    rnd = random.Random(f"{NAME}-{i}")
    ask = ASKS[i % len(ASKS)]
    if i % 4 == 1:
        off = rnd.randrange(0, len(TEXT) - 66000)
        ask = "Background document:\n\n" + TEXT[off:off + 65000] + "\n\n" + ask
    body = {"model": MODEL, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 4096,
            "temperature": 0.7, "seed": i, "tools": TOOLS, "messages": [{"role": "user", "content": ask}]}
    if i % 4 == 2:
        body["tool_choice"] = "required"
    content, calls, err = [], {}, ""
    try:
        req = urllib.request.Request(f"{BASE}/chat/completions", data=json.dumps(body).encode(), headers=HDR)
        with urllib.request.urlopen(req, timeout=1800) as r:
            for raw in r:
                line = raw.decode(errors="ignore").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                ev = json.loads(line[5:])
                d = (ev.get("choices") or [{}])[0].get("delta") or {}
                if d.get("content"):
                    content.append(d["content"])
                for tc in d.get("tool_calls") or []:
                    c = calls.setdefault(tc.get("index", 0), {"name": "", "args": ""})
                    f = tc.get("function") or {}
                    c["name"] += f.get("name") or ""
                    c["args"] += f.get("arguments") or ""
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    text = "".join(content)
    bad = 0
    for c in calls.values():
        try:
            bad += not isinstance(json.loads(c["args"] or "{}"), dict)
        except ValueError:
            bad += 1
    rec = {"i": i, "required": i % 4 == 2, "long": i % 4 == 1, "leak": any(t in text for t in TAGS),
           "missing": not calls and not err, "badargs": bad, "calls": [c["name"] for c in calls.values()],
           "err": err, "content_tail": text[-200:]}
    with lock:
        rows.append(rec)


idx = list(range(N))
threads = []
for k in range(C):
    t = threading.Thread(target=lambda k=k: [one(i) for i in idx[k::C]])
    t.start()
    threads.append(t)
for t in threads:
    t.join()
rows.sort(key=lambda r: r["i"])
Path(f"/root/tune/toolstream-{NAME}.json").write_text(json.dumps(rows, indent=1))
leaks = sum(r["leak"] for r in rows)
miss = sum(r["missing"] for r in rows)
bad = sum(r["badargs"] for r in rows)
errs = sum(bool(r["err"]) for r in rows)
print(f"| {NAME} | tool stream: {len(rows)} req (C={C}) | leaked tags {leaks} | no tool call {miss} | "
      f"bad args {bad} | errors {errs} |")
print("TOOLSTREAM " + ("PASS" if leaks == 0 and bad == 0 and errs == 0 else "FAIL"))
