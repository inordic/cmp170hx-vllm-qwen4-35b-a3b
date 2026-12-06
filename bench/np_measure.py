#!/usr/bin/env python3
"""np_measure.py NAME ENVFILE - measure the server running on :18020 (started by round.sh ... startonly).

Appends one JSON line to /root/tune/q4/r/night-perf.jsonl and prints a one-line summary.
Measures: memory, fresh-prompt TTFT (10x 4K, 10x 16K) with EngineCore disk reads, prefill 1K-250K (2 runs),
code and copy decode, 4 and 8 users (8 users twice), function + tool-stream checks, KL probe.
"""
import json, math, os, re, statistics as st, subprocess, sys, time

NAME, ENVF = sys.argv[1], sys.argv[2]
TUNE, Q = "/root/tune", "/root/tune/q4"
PY = "/opt/qwen4/venv/bin/python"
MODEL = next(l.split("=", 1)[1].strip() for l in open(ENVF) if l.startswith("MODEL="))
R = {"name": NAME, "env": ENVF, "t": time.strftime("%H:%M:%S", time.gmtime())}


def sh(cmd, env=None, cwd=TUNE, timeout=3600):
    e = dict(os.environ, **(env or {}))
    p = subprocess.run(cmd, shell=True, cwd=cwd, env=e, capture_output=True, text=True, timeout=timeout)
    return p.stdout + p.stderr


def engine_pid():
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                if open(f"/proc/{d}/cmdline", "rb").read().startswith(b"VLLM::EngineCore"):
                    return int(d)
            except OSError:
                pass
    return None


def read_bytes(pid):
    try:
        return int(next(l.split()[1] for l in open(f"/proc/{pid}/io") if l.startswith("read_bytes")))
    except Exception:
        return 0


def status_gb(pid, key):
    try:
        return round(int(next(l.split()[1] for l in open(f"/proc/{pid}/status") if l.startswith(key))) / 1048576, 1)
    except Exception:
        return None


def meminfo():
    m = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
    return {k: round(m.get(v, 0) / 1048576, 1) for k, v in
            [("total", "MemTotal"), ("avail", "MemAvailable"), ("cached", "Cached")]} | \
        {"swap_used": round((m.get("SwapTotal", 0) - m.get("SwapFree", 0)) / 1048576, 1)}


def jrows(out):
    return [json.loads(l) for l in out.splitlines() if l.startswith("{")]


pid = engine_pid()
R["mem"] = meminfo() | {"engine_rss": status_gb(pid, "VmRSS"), "engine_locked": status_gb(pid, "VmLck")}

# fresh prompts: TTFT + disk reads
for sz in (4096, 16384):
    r0 = read_bytes(pid)
    rows = jrows(sh(f"{PY} -I perf_exact.py {NAME}-st 18020 {MODEL} 10 16", {"PERF_SIZES": str(sz)}))
    r1 = read_bytes(pid)
    t = [r["ttft"] for r in rows]
    R[f"ttft{sz // 1024}k"] = round(st.median(t), 3) if t else None
    R[f"ttft{sz // 1024}k_max"] = round(max(t), 3) if t else None
    R[f"disk{sz // 1024}k_gb"] = round((r1 - r0) / 1e9, 2)

# prefill 1K-250K, 2 runs each
rows = jrows(sh(f"{PY} -I perf_exact.py {NAME} 18020 {MODEL} 2 256",
                {"PERF_SIZES": "1024,4096,16384,65536,131072,250000"}))
pp = {}
for r in rows:
    pp.setdefault(r["size"], []).append(r["pp"])
R["pp"] = {str(k): round(st.median(v)) for k, v in sorted(pp.items())}
R["pp_geo"] = round(math.exp(st.mean(math.log(v) for v in R["pp"].values()))) if R["pp"] else None


def num(pat, s):
    m = re.search(pat + r"\s+([0-9.]+)", s)
    return float(m.group(1)) if m else None


def users(spec):
    m = re.search(r"([0-9.]+) tok/s total", sh(f"python3 -I conc_stagger.py {NAME} 18020 {spec} 90"))
    return float(m.group(1)) if m else None


R["code"] = num("median", sh(f"python3 -I decode_code.py {NAME} 18020 768"))
R["copy"] = num("median", sh(f"python3 -I copy_decode.py {NAME} 18020"))
R["u4"] = users("u4-1024")
u8 = [x for x in (users("u8-1024"), users("u8-1024")) if x is not None]
R["u16"] = users("u16-1024")
R["u8"] = round(st.mean(u8), 1) if u8 else None
R["u8_runs"] = u8

f = sh("python3 -I func_check.py 18020").strip().splitlines()
t = sh(f"python3 -I tool_stream_check.py {NAME} 18020 48 4").strip().splitlines()
R["func"] = f[-1] if f else ""
R["tools"] = t[-1] if t else ""
R["checks_ok"] = "FUNC ALL PASS" in R["func"] and "TOOLSTREAM PASS" in R["tools"]

sh(f"python3 kld_probe.py {NAME} 18020", cwd=Q)
R["mem_after"] = meminfo() | {"engine_rss": status_gb(pid, "VmRSS")}

open(f"{Q}/r/night-perf.jsonl", "a").write(json.dumps(R) + "\n")
print(f"{NAME}: prefill {R['pp']} (geo {R['pp_geo']}) | fresh TTFT 4K {R['ttft4k']} s 16K {R['ttft16k']} s "
      f"(disk {R['disk4k_gb']} / {R['disk16k_gb']} GB) | code {R['code']} copy {R['copy']} u4 {R['u4']} u8 {R['u8']} "
      f"{u8} u16 {R['u16']} | checks {'OK' if R['checks_ok'] else 'FAIL'} | mem {R['mem']} after {R['mem_after']}")
