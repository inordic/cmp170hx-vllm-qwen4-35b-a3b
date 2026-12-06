#!/usr/bin/env python3
"""sanity.py PORT: thinking answer, non-thinking answer, tool call, reasoning_effort levels."""
import json, sys, time, urllib.request
B = f"http://127.0.0.1:{sys.argv[1] if len(sys.argv) > 1 else 18020}/v1"
MODEL = json.load(urllib.request.urlopen(f"{B}/models"))["data"][0]["id"]

def ask(body):
    t = time.time()
    req = urllib.request.Request(f"{B}/chat/completions", data=json.dumps({"model": MODEL, **body}).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    m = r["choices"][0]["message"]
    reas = m.get("reasoning") or m.get("reasoning_content") or ""
    return time.time() - t, m, r["usage"], reas

dt, m, u, reas = ask({"messages": [{"role": "user", "content": "What is 17*23? Answer in one sentence."}], "max_tokens": 3000})
print(f"THINK {dt:.1f}s tokens={u['completion_tokens']} reasoning={len(reas)} chars: {reas[:150]!r}\n  content: {m.get('content')!r}")
dt, m, u, reas = ask({"messages": [{"role": "user", "content": "Write a haiku about GPUs."}], "max_tokens": 300,
                     "chat_template_kwargs": {"enable_thinking": False}})
print(f"NOTHINK {dt:.1f}s tokens={u['completion_tokens']} reasoning={len(reas)} chars\n  content: {m.get('content')!r}")
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
dt, m, u, reas = ask({"messages": [{"role": "user", "content": "Weather in Oslo and Bergen?"}], "tools": tools, "max_tokens": 3000})
print(f"TOOL {dt:.1f}s tool_calls={[(c['function']['name'], c['function']['arguments']) for c in (m.get('tool_calls') or [])]} content={m.get('content')!r}")
for eff in ("off", "low", "high", "xhigh"):
    dt, m, u, reas = ask({"messages": [{"role": "user", "content": "Is 391 prime? Reply yes or no plus the reason."}],
                         "max_tokens": 6000, "chat_template_kwargs": {"reasoning_effort": eff}})
    print(f"EFFORT {eff}: {dt:.1f}s completion={u['completion_tokens']} reasoning_chars={len(reas)} content={(m.get('content') or '')[:80]!r}")
