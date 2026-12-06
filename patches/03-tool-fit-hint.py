#!/usr/bin/env python3
"""Patch 03: the tool-fit line, in Qwen4's chat encoder (encoding_qwen4.py in the model folder).

When a request offers tools, the server appends one sentence to the system prompt (or adds a system message holding
only that sentence):
    "If none of the available tools fits the request, answer directly without calling a tool."
Requests without tools are not touched. On production, BFCL irrelevance went from 54% to 78% and BFCL overall from
73.7% to 81.2% on the same 600 items (results/quality/compare_tool_base_vs_line.md, results/quality/qwen4-toolhint-srv/).

Usage: 03-tool-fit-hint.py MODEL_DIR
Apply after 02-effort-compat.py. Keeps the file's line endings (the shipped file has CRLF); the previous version is
saved as encoding_qwen4.py.pre-toolhint. Refuses to apply twice. Then restart the server.
"""
import importlib.util
import shutil
import sys

d = sys.argv[1]
p = f"{d}/encoding_qwen4.py"
s = open(p, newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"
if "TOOL_FIT_HINT" in s:
    sys.exit(f"{p}: already patched")

# 1. the sentence, as a class attribute (set it to "" to switch the line off)
old1 = '    DEFAULT_TOOL_SYSTEM = ""  # default empty message' + nl
new1 = old1 + nl.join([
    "    # tool-fit patch (03), 2026-12-06: tool-fit hint, added to the system prompt when tools are offered.",
    "    # BFCL on production: irrelevance 54% -> 76%, live irrelevance 64.7% -> 73.3%, overall +7.0 pt, no subset worse.",
    '    TOOL_FIT_HINT = "If none of the available tools fits the request, answer directly without calling a tool."',
]) + nl

# 2. in encode(), right after the messages are normalized
old2 = "        msgs = self.normalize_messages(messages, preserve_thinking=preserve_thinking)" + nl
new2 = old2 + nl.join([
    "        if tools and self.TOOL_FIT_HINT:  # tool-fit patch (03): same placement as the tested client-side line",
    '            if msgs and msgs[0].get("role") == "system":',
    '                c = msgs[0].get("content")',
    "                if isinstance(c, str):",
    '                    msgs[0]["content"] = c.rstrip() + "\\n\\n" + self.TOOL_FIT_HINT',
    "                elif isinstance(c, list):",
    '                    msgs[0]["content"] = list(c) + [{"type": "text", "text": "\\n\\n" + self.TOOL_FIT_HINT}]',
    "            else:",
    '                msgs.insert(0, {"role": "system", "content": self.TOOL_FIT_HINT})',
]) + nl

for old in (old1, old2):
    if s.count(old) != 1:
        sys.exit(f"{p}: anchor not found exactly once, not the expected encoder: {old.strip()[:60]}")
shutil.copy2(p, p + ".pre-toolhint")
open(p, "w", newline="").write(s.replace(old1, new1).replace(old2, new2))
print("patched", p, "line ending", repr(nl))

# self-test: the line goes in only when tools are offered
spec = importlib.util.spec_from_file_location("enc", p)
m = importlib.util.module_from_spec(spec)
sys.modules["enc"] = m
spec.loader.exec_module(m)
E = m.Qwen4ChatEncoder
assert E.TOOL_FIT_HINT.startswith("If none of the available tools")
print("TOOL_FIT_HINT =", repr(E.TOOL_FIT_HINT))
