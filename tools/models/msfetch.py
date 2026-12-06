#!/usr/bin/env python3
"""msfetch.py REPO DIR: ModelScope file list -> DIR.aria2 (missing/partial files) and DIR.sha256."""
import json, os, sys, urllib.request
repo, d = sys.argv[1], sys.argv[2]
api = f"https://www.modelscope.cn/api/v1/models/{repo}/repo/files?Recursive=true"
fs = json.load(urllib.request.urlopen(api))["Data"]["Files"]
todo, sums, total = [], [], 0
for f in fs:
    if f.get("Type") == "tree":
        continue
    p, size = f["Path"], f.get("Size", 0)
    if f.get("Sha256"):
        sums.append(f"{f['Sha256']}  {p}")
    lp = os.path.join(d, p)
    if not os.path.exists(lp) or os.path.getsize(lp) != size or os.path.exists(lp + ".aria2"):
        todo.append(p); total += size
with open(f"{d}.aria2", "w") as fh:
    for p in todo:
        fh.write(f"https://www.modelscope.cn/models/{repo}/resolve/master/{p}\n  dir={d}\n  out={p}\n")
with open(f"{d}.sha256", "w") as fh:
    fh.write("\n".join(sums) + "\n")
print(f"{repo}: {len(todo)} files to fetch ({total/1e9:.1f} GB), {len(sums)} checksums")
