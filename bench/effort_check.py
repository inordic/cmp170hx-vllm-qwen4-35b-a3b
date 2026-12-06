#!/usr/bin/env python3
"""effort_check.py PORT: Qwen3-style effort values (as the console UI sends them) must work after the compat patch."""
import json, sys, time, urllib.error, urllib.request
B = f"http://127.0.0.1:{sys.argv[1] if len(sys.argv) > 1 else 18020}/v1"
M = json.load(urllib.request.urlopen(f"{B}/models"))["data"][0]["id"]
ok = True
for th, eff in [(True, "medium"), (False, "medium"), (None, "medium"), (True, "high"), (True, "low"), (True, "xhigh"),
                (False, None), (None, "none")]:
    kw = {"reasoning_effort": eff} if eff else {}
    if th is not None:
        kw["enable_thinking"] = th
    body = {"model": M, "max_tokens": 1500, "messages": [{"role": "user", "content": "What is 12*13? Answer briefly."}],
            "chat_template_kwargs": kw}
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(
            f"{B}/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}),
            timeout=300))
        m = r["choices"][0]["message"]
        rc = m.get("reasoning") or m.get("reasoning_content") or ""
        good = "156" in (m.get("content") or "")
        ok &= good
        verdict = "OK" if good else "WRONG"
        print(f"thinking={th} effort={eff}: {verdict}, reasoning {len(rc)} chars, "
              f"prompt {r['usage']['prompt_tokens']} tok, {time.time() - t:.1f}s")
    except urllib.error.HTTPError as e:
        ok = False
        print(f"thinking={th} effort={eff}: HTTP {e.code} {e.read().decode()[:200]}")
print("EFFORT CHECK", "PASS" if ok else "FAIL")
