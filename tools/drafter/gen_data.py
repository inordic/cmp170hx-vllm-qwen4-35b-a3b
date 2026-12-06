#!/usr/bin/env python3
"""Self-distillation data for the DFlash2 drafter: the production model answers a prompt mix and we keep the exact
token ids it saw and produced (return_token_ids), so training needs no re-tokenisation.

  gen_data.py OUT.jsonl TOTAL CONCURRENCY [ENDPOINT]

TOTAL scales the mix below (designed for 10,000 prompt items; tool items make two requests, chained chats up to two).
Resumable: items whose id is already in OUT are skipped. One JSON line per request:
  id, src, kind, turn, temp, effort, prompt_ids, out_ids, finish, content, reasoning, tool_calls, secs
"""
import glob, json, os, random, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

OUT, TOTAL, CONC = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
BASE = sys.argv[4] if len(sys.argv) > 4 else "http://127.0.0.1:18020/v1"
D = "/root/drafter/data"
MAX_TOKENS = 4096
rng = random.Random(20261205)

MIX = {  # perfectblend source -> items per 10,000
    "mlabonne/ultrachat_200k_sft": 1600,
    "mlabonne/lmsys-arena-human-preference-55k-sharegpt": 1600,
    "HuggingFaceH4/ultrafeedback_binarized": 1000,
    "Post-training-Data-Flywheel/AutoIF-instruct-61k": 600,
    "theblackcat102/evol-codealpaca-v1": 1500,
    "openbmb/UltraInteract_sft": 900,
    "meta-math/MetaMathQA": 300,
    "HuggingFaceH4/orca-math-word-problems-200k": 300,
}
N_TOOLS, N_JSON, N_LONG = 1000, 300, 600  # per 10,000
ROLE = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "system": "system", "tool": "tool"}
LONG_TASKS = [
    "Summarise what the code above does, module by module.",
    "Explain the overall architecture of the code above and how the parts interact.",
    "Review the code above: list concrete bugs or risky spots, with the file and function for each.",
    "Write developer documentation for the most important functions in the code above.",
    "Which configuration options does the code above read, and what does each one change?",
    "Suggest three refactorings for the code above and show the changed code for the first one.",
]


def scale(n):
    return max(1, round(n * TOTAL / 10000))


def sampling():
    temp = rng.choices([0.6, 0.7, 1.0], [0.4, 0.3, 0.3])[0]
    effort = rng.choices(["high", "none", "low"], [0.55, 0.3, 0.15])[0]
    return temp, effort


def build_items():
    items = []
    frames = [pd.read_parquet(f) for f in sorted(glob.glob(f"{D}/perfectblend-*.parquet"))]
    t = pd.concat(frames)
    for src, n in MIX.items():
        convs = t[t["source"] == src]["conversations"].tolist()
        for i in rng.sample(range(len(convs)), min(scale(n), len(convs))):
            msgs = [{"role": ROLE.get(m["from"], "user"), "content": m["value"]} for m in convs[i]]
            system = [m for m in msgs if m["role"] == "system"][:1]
            users = [m["content"] for m in msgs if m["role"] == "user"]
            if not users or len(users[0]) > 24000:
                continue
            chain = users[:2] if len(users) > 1 and rng.random() < 0.4 else users[:1]
            items.append({"id": f"pb-{src.split('/')[-1]}-{i}", "src": src, "kind": "chat", "system": system,
                          "users": chain})
    tools = json.load(open(f"{D}/hermes-func-calling.json"))
    for i in rng.sample(range(len(tools)), min(scale(N_TOOLS), len(tools))):
        c = tools[i]
        try:
            tl = json.loads(c["tools"]) if isinstance(c["tools"], str) else c["tools"]
        except Exception:
            continue
        conv = [{"role": ROLE.get(m["from"], "user"), "content": m["value"]} for m in c["conversations"]]
        users = [m for m in conv if m["role"] == "user"]
        if not users or not tl:
            continue
        items.append({"id": f"tool-{c['id']}", "src": "hermes-func-calling", "kind": "tool", "tools": tl,
                      "user": users[0]["content"], "conv": conv})
    js = json.load(open(f"{D}/hermes-json-mode-agentic.json"))
    for i in rng.sample(range(len(js)), min(scale(N_JSON), len(js))):
        conv = [{"role": ROLE.get(m["from"], "user"), "content": m["value"]} for m in js[i]["conversations"]]
        items.append({"id": f"json-{js[i]['id']}", "src": "hermes-json-mode", "kind": "chat",
                      "system": [m for m in conv if m["role"] == "system"][:1],
                      "users": [m["content"] for m in conv if m["role"] == "user"][:1]})
    files = sorted(p for ext in ("py", "md", "ts", "js", "tsx", "go", "rs", "sh", "txt")
                   for p in glob.glob(f"/root/tune/corpus/**/*.{ext}", recursive=True))
    blobs = [(p, open(p, errors="ignore").read()) for p in files]
    for j in range(scale(N_LONG)):
        want = rng.randint(3000, 24000) * 3.5  # characters, about 3.5 per token
        start = rng.randrange(len(blobs))
        parts, size, k = [], 0, start
        while size < want and k < start + len(blobs):
            p, text = blobs[k % len(blobs)]
            parts.append(f"### FILE {p[18:]}\n{text}\n")
            size += len(text)
            k += 1
        doc = "".join(parts)[: int(want)]
        items.append({"id": f"long-{j}", "src": "corpus", "kind": "chat", "system": [],
                      "users": [doc + "\n\n" + rng.choice(LONG_TASKS)]})
    rng.shuffle(items)
    return items


def call(messages, temp, effort, tools=None):
    body = {"model": MODEL, "messages": messages, "temperature": temp, "top_p": 0.95, "max_tokens": MAX_TOKENS,
            "return_token_ids": True}
    if effort != "high":
        body["reasoning_effort"] = effort
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(f"{BASE}/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(5 * (attempt + 1))
    raise err


lock = threading.Lock()
stats = {"req": 0, "tok": 0, "err": 0, "t0": time.time()}


def record(fh, item, turn, temp, effort, resp, secs):
    ch = resp["choices"][0]
    msg = ch["message"]
    row = {"id": item["id"], "src": item["src"], "kind": item["kind"], "turn": turn, "temp": temp, "effort": effort,
           "prompt_ids": resp.get("prompt_token_ids"), "out_ids": ch.get("token_ids"),
           "finish": ch.get("finish_reason"), "content": msg.get("content"), "reasoning": msg.get("reasoning"),
           "tool_calls": msg.get("tool_calls"), "secs": round(secs, 2)}
    with lock:
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        stats["req"] += 1
        stats["tok"] += len(row["out_ids"] or [])
    return msg


def run(item, fh):
    temp, effort = sampling()
    try:
        if item["kind"] == "tool":
            msgs = [{"role": "user", "content": item["user"]}]
            t0 = time.time()
            msg = record(fh, item, 0, temp, effort, call(msgs, temp, effort, item["tools"]), time.time() - t0)
            # second step: the dataset's own call + tool result, then our model's answer
            conv = item["conv"]
            k = next((i for i, m in enumerate(conv) if m["role"] == "tool"), None)
            if k is not None and k + 1 <= len(conv):
                prior = [m for m in conv[:k] if m["role"] != "system"]
                tool_msg = conv[k]["content"]
                hist = prior[:-1] + [{"role": "assistant", "content": prior[-1]["content"]},
                                     {"role": "user", "content": "<tool_response>\n" + tool_msg + "\n</tool_response>"}]
                t0 = time.time()
                record(fh, item, 1, temp, effort, call(hist, temp, effort, item["tools"]), time.time() - t0)
        else:
            msgs = list(item["system"])
            for turn, u in enumerate(item["users"]):
                msgs.append({"role": "user", "content": u})
                t0 = time.time()
                msg = record(fh, item, turn, temp, effort, call(msgs, temp, effort), time.time() - t0)
                msgs.append({"role": "assistant", "content": msg.get("content") or ""})
    except Exception as e:  # noqa: BLE001
        with lock:
            stats["err"] += 1
            print(f"ERR {item['id']}: {str(e)[:200]}", flush=True)


def progress(n_items):
    while True:
        time.sleep(120)
        with lock:
            dt = time.time() - stats["t0"]
            print(f"{time.strftime('%H:%M:%S')} {stats['req']} requests, {stats['tok']:,} output tokens, "
                  f"{stats['tok'] / dt:.0f} tok/s, {stats['err']} errors (of {n_items} items)", flush=True)


MODEL = json.load(urllib.request.urlopen(f"{BASE}/models"))["data"][0]["id"]
items = build_items()
done = set()
if os.path.exists(OUT):
    done = {json.loads(l)["id"] for l in open(OUT) if l.strip()}
todo = [it for it in items if it["id"] not in done]
print(f"{len(items)} items ({sum(i['kind'] == 'tool' for i in items)} tool, "
      f"{sum(i['src'] == 'corpus' for i in items)} long), {len(done)} done, {len(todo)} to run, model {MODEL}", flush=True)
threading.Thread(target=progress, args=(len(todo),), daemon=True).start()
with open(OUT, "a") as fh, ThreadPoolExecutor(CONC) as ex:
    for it in todo:
        ex.submit(run, it, fh)
print(f"DONE {stats['req']} requests, {stats['tok']:,} output tokens, {stats['err']} errors, "
      f"{(time.time() - stats['t0']) / 3600:.2f} h", flush=True)
