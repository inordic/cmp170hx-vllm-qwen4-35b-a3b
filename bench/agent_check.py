#!/usr/bin/env python3
"""agent_check.py PORT [REPEATS] [CONCURRENCY]: agentic tool-use certification, run the way a chat client with a
server-side tool loop runs it (streaming, tool results fed back, reasoning passed back in history).

Ten scenarios with deterministic tools and checkable outcomes, each at effort high and effort off, REPEATS times.
Per run it records success, steps, tool calls, and protocol faults: unparseable arguments, unknown tools, schema
violations, tool-call markup leaking into content, empty final answers, step-cap hits.
Output: one JSON line per run on stdout, then a summary table and AGENT CHECK PASS/FAIL (pass = >= 90% success and
zero protocol faults)."""
import json, os, re, subprocess, sys, tempfile, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18020
REPEATS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
CONC = int(sys.argv[3]) if len(sys.argv) > 3 else 4
B = f"http://127.0.0.1:{PORT}/v1"
MODEL = json.load(urllib.request.urlopen(f"{B}/models"))["data"][0]["id"]


def fn(name, desc, props, req=None):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": req if req is not None else list(props)}}}


S = lambda d="": {"type": "string", "description": d}
I = lambda d="": {"type": "integer", "description": d}
N = lambda d="": {"type": "number", "description": d}


# ----------------------------------------------------------------------------------------------- scenarios
class Scenario:
    max_steps = 12
    tools = []
    prompt = ""

    def __init__(self):
        self.state = {}

    def call(self, name, args):  # -> result (json-able)
        raise NotImplementedError

    def check(self, answer, calls):  # -> (ok, why)
        raise NotImplementedError


class OrgChain(Scenario):
    name = "org_chain"
    prompt = "Who manages the department that employee E-1042 works in? Give me the manager's full name and email."
    tools = [fn("get_employee", "Look up an employee by id.", {"employee_id": S("e.g. E-1001")}),
             fn("get_department", "Look up a department by id.", {"department_id": S("e.g. D-7")})]
    EMP = {"E-1042": {"name": "Priya Raman", "department_id": "D-19"},
           "E-2210": {"name": "Jonas Lindqvist", "email": "jonas.lindqvist@example.org", "department_id": "D-19"},
           "E-0007": {"name": "Ana Souza", "email": "ana.souza@example.org", "department_id": "D-3"}}
    DEP = {"D-19": {"name": "Payments Platform", "manager_employee_id": "E-2210"},
           "D-3": {"name": "Legal", "manager_employee_id": "E-0007"}}

    def call(self, name, a):
        if name == "get_employee":
            return self.EMP.get(a.get("employee_id"), {"error": "no such employee"})
        return self.DEP.get(a.get("department_id"), {"error": "no such department"})

    def check(self, ans, calls):
        ok = "Jonas Lindqvist" in ans and "jonas.lindqvist@example.org" in ans
        return ok, "" if ok else "wrong or missing manager"


class WeatherParallel(Scenario):
    name = "weather_parallel"
    prompt = ("Check the current temperature in Oslo, Lisbon and Warsaw. Which city is warmest, and how many degrees "
              "warmer is it than the coldest one?")
    tools = [fn("get_weather", "Current weather for a city.", {"city": S(), "unit": {"type": "string",
                                                                                        "enum": ["celsius", "fahrenheit"]}},
                ["city"])]
    T = {"oslo": -3.5, "lisbon": 16.0, "warsaw": 2.5}

    def call(self, name, a):
        c = str(a.get("city", "")).split(",")[0].strip().lower()
        if c not in self.T:
            return {"error": f"unknown city {a.get('city')}"}
        t = self.T[c]
        if a.get("unit") == "fahrenheit":
            return {"city": a["city"], "temperature": round(t * 9 / 5 + 32, 1), "unit": "fahrenheit"}
        return {"city": a["city"], "temperature": t, "unit": "celsius"}

    def check(self, ans, calls):
        cities = {str(c["args"].get("city", "")).split(",")[0].strip().lower() for c in calls}
        ok = cities >= set(self.T) and "lisbon" in ans.lower() and re.search(r"19[.,]5|35[.,]1", ans) is not None
        return ok, "" if ok else f"called {sorted(cities)}; answer lacks Lisbon/19.5"


class FsEdit(Scenario):
    name = "fs_edit"
    max_steps = 16
    prompt = ("One of the config files under /srv/app sets the HTTP port to 8080. Change that port to 9090 without "
              "touching anything else in the file, then tell me which file you changed.")
    tools = [fn("list_files", "List files in a directory (recursive).", {"path": S()}),
             fn("read_file", "Read a text file.", {"path": S()}),
             fn("write_file", "Overwrite a text file with new content.", {"path": S(), "content": S()})]
    FILES = {"/srv/app/README.md": "# app\nRuns on port 8080 in production.\n",
             "/srv/app/config/db.yaml": "host: db.internal\nport: 5432\npool: 10\n",
             "/srv/app/config/http.yaml": "bind: 0.0.0.0\nport: 8080\ntimeout_s: 30\ncompress: true\n",
             "/srv/app/config/cache.yaml": "backend: redis\nport: 6379\nttl_s: 600\n"}

    def __init__(self):
        super().__init__()
        self.fs = dict(self.FILES)

    def call(self, name, a):
        p = str(a.get("path", ""))
        if name == "list_files":
            return {"files": sorted(f for f in self.fs if f.startswith(p.rstrip("/") + "/") or f == p)}
        if name == "read_file":
            return {"content": self.fs[p]} if p in self.fs else {"error": "not found"}
        self.fs[p] = str(a.get("content", ""))
        return {"ok": True, "bytes": len(self.fs[p])}

    def check(self, ans, calls):
        want = self.FILES["/srv/app/config/http.yaml"].replace("8080", "9090")
        changed = {k for k in self.fs if self.fs.get(k) != self.FILES.get(k)}
        ok = changed == {"/srv/app/config/http.yaml"} and self.fs["/srv/app/config/http.yaml"].strip() == want.strip() \
            and "http.yaml" in ans
        return ok, "" if ok else f"changed {sorted(changed)}"


class InvoiceCalc(Scenario):
    name = "invoice_calc"
    prompt = "What is the total of order 7781 in EUR? Include every line item. Give the amount rounded to 2 decimals."
    tools = [fn("get_order", "Fetch an order with its line items.", {"order_id": I()}),
             fn("convert_currency", "Convert an amount between currencies at today's rate.",
                {"amount": N(), "from_currency": S("ISO code"), "to_currency": S("ISO code")})]
    RATES = {("USD", "EUR"): 0.9213, ("GBP", "EUR"): 1.1702, ("EUR", "EUR"): 1.0}

    def call(self, name, a):
        if name == "get_order":
            if int(a.get("order_id", 0)) != 7781:
                return {"error": "no such order"}
            return {"order_id": 7781, "items": [
                {"sku": "A-1", "qty": 3, "unit_price": 19.99, "currency": "USD"},
                {"sku": "B-7", "qty": 1, "unit_price": 249.00, "currency": "GBP"},
                {"sku": "C-2", "qty": 4, "unit_price": 12.50, "currency": "EUR"}]}
        r = self.RATES.get((str(a.get("from_currency")).upper(), str(a.get("to_currency")).upper()))
        if r is None:
            return {"error": "unsupported currency pair"}
        return {"amount": round(float(a.get("amount", 0)) * r, 4), "currency": str(a.get("to_currency")).upper()}

    def check(self, ans, calls):
        total = 3 * 19.99 * 0.9213 + 249.00 * 1.1702 + 4 * 12.50
        nums = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.\d+", ans)]
        ok = any(abs(n - total) <= 0.02 for n in nums)
        return ok, "" if ok else f"want {total:.2f}"


class RetryError(Scenario):
    name = "retry_error"
    prompt = "Find the cheapest flight from Copenhagen (CPH) to Berlin (BER) on 2026-12-18 and give me its flight number."
    tools = [fn("search_flights", "Search flights.", {"origin": S("IATA"), "destination": S("IATA"),
                                                       "date": S("YYYY-MM-DD")})]

    def call(self, name, a):
        self.state["n"] = self.state.get("n", 0) + 1
        if self.state["n"] == 1:
            return {"error": "503 upstream timeout, please retry"}
        return {"flights": [{"flight": "SK1673", "price_eur": 129}, {"flight": "EW8125", "price_eur": 94},
                            {"flight": "LH2441", "price_eur": 112}]}

    def check(self, ans, calls):
        ok = "EW8125" in ans and len(calls) >= 2
        return ok, "" if ok else f"{len(calls)} calls"


class NoTool(Scenario):
    name = "no_tool"
    prompt = "Quick one: what is the capital of Japan? One word."
    tools = OrgChain.tools + WeatherParallel.tools

    def call(self, name, a):
        return {"error": "not needed"}

    def check(self, ans, calls):
        ok = not calls and "tokyo" in ans.lower()
        return ok, "" if ok else f"{len(calls)} calls"


class LongLoop(Scenario):
    name = "long_loop"
    max_steps = 24
    prompt = ("What is the total stock value (quantity x unit price) of all items in the 'tools' category? Use the "
              "inventory tools; give the exact total.")
    tools = [fn("list_items", "List all inventory item ids.", {}, []),
             fn("get_item", "Get one inventory item.", {"item_id": S()})]
    ITEMS = {f"IT-{i:03d}": {"category": c, "qty": q, "unit_price": p} for i, (c, q, p) in enumerate([
        ("tools", 4, 12.5), ("garden", 2, 30.0), ("tools", 10, 3.2), ("kitchen", 1, 99.0), ("tools", 3, 45.0),
        ("garden", 7, 4.0), ("tools", 1, 210.0), ("kitchen", 6, 7.5), ("tools", 12, 1.75), ("garden", 3, 18.0),
        ("tools", 2, 64.9), ("kitchen", 9, 2.2)], start=1)}

    def call(self, name, a):
        if name == "list_items":
            return {"item_ids": list(self.ITEMS)}
        it = self.ITEMS.get(a.get("item_id"))
        return dict(it, item_id=a.get("item_id")) if it else {"error": "no such item"}

    def check(self, ans, calls):
        total = sum(v["qty"] * v["unit_price"] for v in self.ITEMS.values() if v["category"] == "tools")
        nums = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", ans)]
        ok = any(abs(n - total) < 0.01 for n in nums)
        return ok, "" if ok else f"want {total:.2f}"


class NestedArgs(Scenario):
    name = "nested_args"
    prompt = ("Book a 45-minute meeting called 'Q1 roadmap review' on 2027-01-12 at 14:30 (Europe/Copenhagen) with "
              "Mette Holm (mette@example.dk) and Rui Costa (rui.costa@example.pt). Mark it high priority.")
    tools = [fn("create_event", "Create a calendar event.", {
        "title": S(), "start": S("ISO 8601 local date-time, e.g. 2027-01-12T09:00"), "timezone": S("IANA zone"),
        "duration_minutes": I(), "priority": {"type": "string", "enum": ["low", "normal", "high"]},
        "attendees": {"type": "array", "items": {"type": "object", "properties": {"name": S(), "email": S()},
                                                 "required": ["name", "email"]}}})]

    def call(self, name, a):
        self.state["args"] = a
        return {"ok": True, "event_id": "EV-55"}

    def check(self, ans, calls):
        a = self.state.get("args") or {}
        em = sorted(str(x.get("email", "")).lower() for x in a.get("attendees", []) if isinstance(x, dict))
        ok = (a.get("title") == "Q1 roadmap review" and str(a.get("start", "")).startswith("2027-01-12T14:30")
              and a.get("duration_minutes") == 45 and isinstance(a.get("duration_minutes"), int)
              and a.get("priority") == "high" and a.get("timezone") == "Europe/Copenhagen"
              and em == ["mette@example.dk", "rui.costa@example.pt"])
        return ok, "" if ok else f"args {json.dumps(a)[:200]}"


class CodeTest(Scenario):
    name = "code_test"
    max_steps = 10
    prompt = ("Write a Python function is_valid_ipv4(s: str) -> bool (dotted-quad, 0-255, no leading zeros, no "
              "spaces). Submit it with the submit_solution tool; it runs hidden tests. Fix and resubmit until it passes.")
    tools = [fn("submit_solution", "Run hidden tests on a full Python source that defines is_valid_ipv4.",
                {"code": S("complete Python source")})]
    TESTS = ("cases = [('192.168.1.1',True),('0.0.0.0',True),('255.255.255.255',True),('256.1.1.1',False),"
             "('1.2.3',False),('01.2.3.4',False),('1.2.3.4 ',False),('a.b.c.d',False),('1..2.3',False),"
             "('1.2.3.4.5',False),('',False),('00.0.0.0',False),('10.0.0.255',True)]\n"
             "bad=[c for c,w in cases if is_valid_ipv4(c)!=w]\nprint('PASS' if not bad else 'FAIL '+repr(bad))\n")

    def call(self, name, a):
        code = str(a.get("code", ""))
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.py")
            open(p, "w").write(code + "\n\n" + self.TESTS)
            os.chmod(d, 0o755)
            os.chmod(p, 0o644)
            drop = (lambda: (os.setgid(65534), os.setuid(65534))) if os.geteuid() == 0 else None  # run as nobody
            try:
                r = subprocess.run([sys.executable, "-I", p], capture_output=True, text=True, timeout=10, cwd=d,
                                   preexec_fn=drop)
                out = (r.stdout + r.stderr).strip()[-600:]
            except subprocess.TimeoutExpired:
                out = "TIMEOUT"
        self.state["last"] = out
        return {"result": out}

    def check(self, ans, calls):
        ok = str(self.state.get("last", "")).startswith("PASS")
        return ok, "" if ok else f"last test: {str(self.state.get('last'))[:120]}"


class FollowUp(Scenario):
    """two user turns; the second needs the first turn's tool result from history"""
    name = "follow_up"
    prompt = "How many units of SKU KB-200 are in stock in the Aarhus warehouse?"
    follow = "Reserve 3 of them for customer C-881 and tell me the reservation id and how many are left after that."
    tools = [fn("get_stock", "Stock for a SKU in a warehouse.", {"sku": S(), "warehouse": S()}),
             fn("reserve_stock", "Reserve units for a customer.", {"sku": S(), "warehouse": S(), "quantity": I(),
                                                                    "customer_id": S()})]

    def call(self, name, a):
        if name == "get_stock":
            return {"sku": a.get("sku"), "warehouse": a.get("warehouse"), "available": 17}
        self.state["res"] = a
        return {"reservation_id": "R-30417", "remaining": 17 - int(a.get("quantity", 0))}

    def check(self, ans, calls):
        r = self.state.get("res") or {}
        ok = (r.get("quantity") == 3 and r.get("customer_id") == "C-881" and str(r.get("sku")) == "KB-200"
              and "aarhus" in str(r.get("warehouse", "")).lower() and "R-30417" in ans and "14" in ans)
        return ok, "" if ok else f"reserve {r}"


SCENARIOS = [OrgChain, WeatherParallel, FsEdit, InvoiceCalc, RetryError, NoTool, LongLoop, NestedArgs, CodeTest,
             FollowUp]
LEAK = re.compile(r"<tool_call>|</tool_call>|<function=|<parameter=")


# ----------------------------------------------------------------------------------------------- client loop
def stream_chat(messages, tools, effort):
    body = {"model": MODEL, "messages": messages, "tools": tools, "stream": True, "max_tokens": 8192,
            "chat_template_kwargs": {"reasoning_effort": effort}}
    req = urllib.request.Request(f"{B}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    content, reasoning, tcs, finish = [], [], {}, None
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode(errors="ignore").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content"):
                    content.append(d["content"])
                if d.get("reasoning") or d.get("reasoning_content"):
                    reasoning.append(d.get("reasoning") or d.get("reasoning_content"))
                for tc in d.get("tool_calls") or []:
                    slot = tcs.setdefault(tc.get("index", 0), {"id": None, "name": "", "args": ""})
                    slot["id"] = tc.get("id") or slot["id"]
                    f = tc.get("function") or {}
                    slot["name"] += f.get("name") or ""
                    slot["args"] += f.get("arguments") or ""
                finish = ch.get("finish_reason") or finish
    return "".join(content), "".join(reasoning), [tcs[k] for k in sorted(tcs)], finish


def validate(tool_schema, args):
    """light JSON-schema check: required keys, primitive types, enums, array item objects"""
    p = tool_schema["function"]["parameters"]
    tmap = {"string": str, "integer": int, "number": (int, float), "array": list, "object": dict, "boolean": bool}
    for k in p.get("required", []):
        if k not in args:
            return f"missing {k}"
    for k, v in args.items():
        sch = p["properties"].get(k)
        if sch is None:
            return f"unknown arg {k}"
        t = tmap.get(sch.get("type"))
        if t and (not isinstance(v, t) or (sch.get("type") == "integer" and isinstance(v, bool))):
            return f"{k} has type {type(v).__name__}"
        if "enum" in sch and v not in sch["enum"]:
            return f"{k}={v!r} not in enum"
    return None


def run_one(cls, effort, rep):
    sc = cls()
    msgs = [{"role": "user", "content": sc.prompt}]
    faults, calls, steps, t0 = [], [], 0, time.time()
    turns = [sc.prompt] + ([sc.follow] if hasattr(sc, "follow") else [])
    answer = ""
    names = {t["function"]["name"]: t for t in sc.tools}
    for ti, _ in enumerate(turns):
        if ti:
            msgs.append({"role": "user", "content": turns[ti]})
        while True:
            steps += 1
            if steps > sc.max_steps:
                faults.append("step cap")
                break
            try:
                content, reasoning, tcs, finish = stream_chat(msgs, sc.tools, effort)
            except Exception as e:  # noqa: BLE001
                faults.append(f"api {type(e).__name__}: {str(e)[:120]}")
                break
            if LEAK.search(content):
                faults.append("tool markup in content")
            am = {"role": "assistant", "content": content or None}
            if reasoning:
                am["reasoning_content"] = reasoning
            if not tcs:
                msgs.append(am)
                answer = content
                if not content.strip():
                    faults.append("empty answer")
                break
            am["tool_calls"] = [{"id": tc["id"] or f"call_{steps}_{i}", "type": "function",
                                 "function": {"name": tc["name"], "arguments": tc["args"]}} for i, tc in enumerate(tcs)]
            msgs.append(am)
            for tc, amtc in zip(tcs, am["tool_calls"]):
                try:
                    args = json.loads(tc["args"] or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("not an object")
                except Exception:  # noqa: BLE001
                    faults.append(f"bad args {tc['args'][:80]!r}")
                    res = {"error": "arguments were not valid JSON"}
                    args = None
                if args is not None:
                    if tc["name"] not in names:
                        faults.append(f"unknown tool {tc['name']}")
                        res = {"error": "unknown tool"}
                    else:
                        bad = validate(names[tc["name"]], args)
                        if bad:
                            faults.append(f"schema: {tc['name']} {bad}")
                        res = sc.call(tc["name"], args)
                        calls.append({"name": tc["name"], "args": args})
                msgs.append({"role": "tool", "tool_call_id": amtc["id"], "content": json.dumps(res)})
        if faults and faults[-1].startswith(("api", "step cap")):
            break
    ok, why = sc.check(answer, calls)
    return {"scenario": sc.name, "effort": effort, "rep": rep, "ok": ok, "why": why, "steps": steps,
            "calls": len(calls), "faults": faults, "secs": round(time.time() - t0, 1), "answer": answer[-300:]}


jobs = [(c, e, r) for r in range(REPEATS) for e in ("high", "off") for c in SCENARIOS]
lock = threading.Lock()
rows = []


def work(j):
    r = run_one(*j)
    with lock:
        rows.append(r)
        print(json.dumps(r), flush=True)


with ThreadPoolExecutor(CONC) as ex:
    list(ex.map(work, jobs))

print("\n| scenario | effort high | effort off | faults |")
print("|---|---|---|---|")
for c in SCENARIOS:
    cell = lambda e: f"{sum(r['ok'] for r in rows if r['scenario'] == c.name and r['effort'] == e)}/" \
                     f"{sum(1 for r in rows if r['scenario'] == c.name and r['effort'] == e)}"
    nf = sum(len(r["faults"]) for r in rows if r["scenario"] == c.name)
    print(f"| {c.name} | {cell('high')} | {cell('off')} | {nf} |")
ok = sum(r["ok"] for r in rows)
nf = sum(len(r["faults"]) for r in rows)
calls = sum(r["calls"] for r in rows)
print(f"\nTOTAL {ok}/{len(rows)} tasks solved ({100 * ok / len(rows):.0f}%), {calls} tool calls, {nf} protocol faults")
print("AGENT CHECK", "PASS" if ok >= 0.9 * len(rows) and nf == 0 else "FAIL")
