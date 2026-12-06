#!/usr/bin/env python3
"""fetch.py REPO DIR: list repo files missing (or wrong size) in DIR, write DIR.aria2 (aria2c input) and DIR.sha256."""
import json, os, sys, urllib.request
repo, d = sys.argv[1], sys.argv[2]
tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true"))
todo, sums, total = [], [], 0
for e in tree:
    if e["type"] != "file":
        continue
    p, size = e["path"], e.get("size", 0)
    lfs = e.get("lfs") or {}
    if lfs:
        sums.append(f"{lfs['oid']}  {p}")
    f = os.path.join(d, p)
    if not os.path.exists(f) or os.path.getsize(f) != size or os.path.exists(f + ".aria2"):
        todo.append(p); total += size
with open(f"{d}.aria2", "w") as fh:
    for p in todo:
        fh.write(f"https://huggingface.co/{repo}/resolve/main/{p}\n  dir={d}\n  out={p}\n")
with open(f"{d}.sha256", "w") as fh:
    fh.write("\n".join(sums) + "\n")
print(f"{repo}: {len(todo)} files to fetch ({total/1e9:.1f} GB), {len(sums)} LFS checksums")
