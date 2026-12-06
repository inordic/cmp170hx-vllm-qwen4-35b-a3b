#!/usr/bin/env python3
"""Build W8A8-INT8 + FP8 PLE hybrid: W8A8 (+vision) weights, PLE table from the official FP8 checkpoint."""
import json, os, sys
from safetensors import safe_open
from safetensors.torch import save_file

M = "/opt/qwen4/models"
BASE = f"{M}/Qwen4-35B-A3B-W8A8-INT8-vision"   # W8A8 + vision tensors (symlinks) + vision config
FP8 = f"{M}/Qwen4-35B-A3B-FP8"
OUT = f"{M}/Qwen4-35B-A3B-W8A8-INT8-fp8ple"
os.makedirs(OUT, exist_ok=True)

bidx = json.load(open(f"{BASE}/model.safetensors.index.json"))
fidx = json.load(open(f"{FP8}/model.safetensors.index.json"))["weight_map"]

is_shard = lambda k: ".ngram_embedding.shard_" in k
wm = {k: f for k, f in bidx["weight_map"].items() if not is_shard(k)}
dropped = len(bidx["weight_map"]) - len(wm)

# FP8 PLE: shards + global scale
ple = {k: f for k, f in fidx.items() if is_shard(k) or k.endswith("ngram_embedding.weight_scale")}
byfile = {}
for k, f in ple.items():
    byfile.setdefault(f, []).append(k)

for f, keys in sorted(byfile.items()):
    others = [k for k, ff in fidx.items() if ff == f and k not in ple]
    if not others:
        name = "ple-fp8-" + f
        dst = f"{OUT}/{name}"
        if not os.path.lexists(dst):
            os.symlink(f"{FP8}/{f}", dst)
    else:
        name = "ple-fp8-extract-" + f
        dst = f"{OUT}/{name}"
        if not os.path.exists(dst):
            tensors = {}
            with safe_open(f"{FP8}/{f}", "pt") as sf:
                for k in keys:
                    tensors[k] = sf.get_tensor(k)
            save_file(tensors, dst + ".tmp", metadata={"format": "pt"})
            os.rename(dst + ".tmp", dst)
    for k in keys:
        wm[k] = name

# link every non-PLE file the index still uses, plus all non-safetensors files
for f in set(wm.values()):
    if f.startswith("ple-fp8-"):
        continue
    dst = f"{OUT}/{f}"
    if not os.path.lexists(dst):
        os.symlink(os.path.realpath(f"{BASE}/{f}"), dst)
for f in os.listdir(BASE):
    if f.endswith(".safetensors") or f in ("model.safetensors.index.json", "config.json"):
        continue
    dst = f"{OUT}/{f}"
    if not os.path.lexists(dst):
        os.symlink(os.path.realpath(f"{BASE}/{f}"), dst)

json.dump({"metadata": bidx.get("metadata", {}), "weight_map": wm},
          open(f"{OUT}/model.safetensors.index.json", "w"), indent=1)

cfg = json.load(open(f"{BASE}/config.json"))
tc = cfg.get("text_config", cfg)
tc["ple_embedding_dtype"] = "float8_e4m3fn"
json.dump(cfg, open(f"{OUT}/config.json", "w"), indent=2)

n_sh = sum(1 for k in wm if is_shard(k))
print(f"dropped {dropped} BF16 shards, added {n_sh} FP8 shards, scale={'yes' if any(k.endswith('weight_scale') and 'ngram' in k for k in wm) else 'NO'}")
print("files:", len(set(wm.values())))
