#!/usr/bin/env python3
"""Patch 02: effort compatibility for Qwen4's chat encoder (encoding_qwen4.py in the model folder).
Accept the effort names Qwen3.x clients send (medium -> high, none/minimal -> off); enable_thinking=False means off.
Usage: 02-effort-compat.py MODEL_DIR   (keeps the file's line endings; original saved as encoding_qwen4.py.orig)"""
import importlib.util
import shutil
import sys

d = sys.argv[1]
p = f"{d}/encoding_qwen4.py"
s = open(p, newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"
if "effort compat patch" not in s:
    shutil.copy2(p, p + ".orig")
    old = '        """Validate and normalize the thinking control values."""' + nl
    lines = [
        "        # effort compat patch (02): accept effort names sent by Qwen3.x clients (medium/none/minimal),",
        '        # and treat enable_thinking=False as "off" whatever effort comes with it.',
        "        if isinstance(reasoning_effort, str):",
        '            reasoning_effort = {"medium": "high", "none": "off", "minimal": "off"}.get(',
        "                reasoning_effort, reasoning_effort",
        "            )",
        "        if enable_thinking is False:",
        '            reasoning_effort = "off"',
    ]
    new = old + nl.join(lines) + nl
    assert s.count(old) == 1
    open(p, "w", newline="").write(s.replace(old, new))
    print("patched", p, "line ending", repr(nl))

spec = importlib.util.spec_from_file_location("enc", p)
m = importlib.util.module_from_spec(spec)
sys.modules["enc"] = m
spec.loader.exec_module(m)
E = m.Qwen4ChatEncoder
for a in [(None, "medium"), (True, "medium"), (False, "medium"), (None, "high"), (False, None),
          (True, "xhigh"), (None, None), (True, "low"), (None, "none")]:
    print(a, "->", E.normalize_thinking_controls(*a))
