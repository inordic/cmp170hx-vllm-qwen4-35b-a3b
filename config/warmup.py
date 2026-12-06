#!/usr/bin/env python3
"""Warm up qwen4-server after start: run every request shape once so Triton kernels are compiled or loaded
from cache and the PLE pages are touched before real traffic arrives. Standard library only.
Usage: warmup.py [PORT]   (log goes to stdout; the unit appends it to /var/log/qwen4-warmup.log)"""
import base64, json, random, struct, sys, threading, time, urllib.request, zlib

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18020
B = f"http://127.0.0.1:{PORT}"
T0 = time.time()


def log(msg):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime())} warmup {msg}", flush=True)


def get(path, timeout=10):
    return urllib.request.urlopen(B + path, timeout=timeout).read()


def chat(body, timeout=900):
    req = urllib.request.Request(B + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


# wait for the server (first start after boot can take 10+ minutes)
deadline = time.time() + 3000
while True:
    try:
        get("/health", 5)
        break
    except Exception:  # noqa: BLE001
        if time.time() > deadline:
            log("server never became healthy, giving up")
            sys.exit(1)
        time.sleep(5)
MODEL = json.loads(get("/v1/models"))["data"][0]["id"]
log(f"server healthy after {time.time() - T0:.0f}s, model {MODEL}")

rng = random.Random(time.time_ns())
WORDS = ("alpha river stone cloud market engine signal harbor copper meadow lantern orbit pepper quartz "
         "ribbon saddle timber velvet walnut yellow zephyr anchor bridge candle dragon ember falcon garden "
         "hammer island jacket kettle ladder magnet needle oyster pillow quiver rocket silver tunnel umbrella "
         "violet window xylem yogurt zipper").split()


def text(n_tokens):  # ~1.3 tokens per word for this vocabulary; unique per boot, so no prefix-cache hits
    return " ".join(rng.choice(WORDS) for _ in range(int(n_tokens / 1.3)))


def run(name, body):
    t = time.time()
    try:
        r = chat(body)
        u = r.get("usage", {})
        log(f"{name}: {time.time() - t:.2f}s, prompt {u.get('prompt_tokens')} gen {u.get('completion_tokens')}")
        return r
    except Exception as e:  # noqa: BLE001
        log(f"{name}: ERROR {type(e).__name__}: {str(e)[:200]}")
        return None


def msg(content, **kw):
    b = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": 32,
         "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
    b.update(kw)
    return b


run("short, no thinking", msg("Say hello in five words."))
run("short, thinking low", msg("What is 17*23?", max_tokens=256,
                               chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "low"}))
for n in (1000, 4000, 12000, 20000, 40000):  # one chunk, several chunks (MNBT 16K), long
    run(f"prefill {n}", msg(text(n) + "\n\nCount the word 'river' above. Answer with a number."))

# multi-turn: second turn hits the prefix cache (cache checkpoint and PLE conv paths)
first = text(3000) + "\n\nSummarise the list above in one sentence."
r = run("turn 1", msg(first, max_tokens=64))
if r:
    ans = r["choices"][0]["message"].get("content") or "ok"
    run("turn 2 (prefix hit)", {**msg(first), "messages": [
        {"role": "user", "content": first}, {"role": "assistant", "content": ans},
        {"role": "user", "content": "Now list three words that appeared most often."}], "max_tokens": 64})

tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
run("tool call", msg("What is the weather in Copenhagen? Use the tool.", tools=tools, max_tokens=128))

# concurrent decode: batch sizes 2..8 with speculative decoding
for n in (2, 4, 8):
    ths = [threading.Thread(target=run, args=(f"concurrent {n} #{i}", msg(
        "Write a short poem about " + rng.choice(WORDS) + ".", max_tokens=160))) for i in range(n)]
    [t.start() for t in ths]
    [t.join() for t in ths]


# image (only if the server has the vision tower; an error here is expected for text-only)
def png(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


img = base64.b64encode(png(256, 256, (200, 30, 30))).decode()
run("image", msg([{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}},
                  {"type": "text", "text": "What colour is this image? One word."}]))
log(f"done in {time.time() - T0:.0f}s")
