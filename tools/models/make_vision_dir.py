#!/usr/bin/env python3
"""make_vision_dir.py BASE FP8 OUT: add Qwen's vision tower to a text-only Qwen4-35B-A3B checkpoint.

Beling86's W8A8-INT8 build ships without the vision tower. This makes OUT with:
  - every file of BASE as a symlink (weights, tokenizer, encoder, so encoder patches in BASE apply to OUT too);
  - model-visual.safetensors: the 333 `model.visual.*` tensors copied unchanged from Qwen's FP8 release (0.9 GB);
  - config.json with "language_model_only": false (vision_config is already in BASE's config);
  - model.safetensors.index.json with the visual tensors mapped to model-visual.safetensors.
Serve OUT with LANG_ONLY=0. Vision costs 0.85 GB of VRAM (about 80K tokens of KV pool) and no measurable speed.
This reproduces /opt/qwen4/models/Qwen4-35B-A3B-W8A8-INT8-vision as production uses it (made by hand on 2026-12-04).
"""
import json
import os
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

base, fp8, out = (Path(a) for a in sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)

for p in base.iterdir():
    if p.name in ("config.json", "model.safetensors.index.json", "__pycache__") or p.name.startswith(".") \
            or p.name.endswith((".orig", ".pre-toolhint")):
        continue
    if not (out / p.name).exists():
        (out / p.name).symlink_to(p.resolve())

fidx = json.load(open(fp8 / "model.safetensors.index.json"))["weight_map"]
vis = sorted(k for k in fidx if k.startswith("model.visual."))
tensors = {}
for shard in sorted({fidx[k] for k in vis}):
    with safe_open(fp8 / shard, "pt") as f:
        for k in vis:
            if fidx[k] == shard:
                tensors[k] = f.get_tensor(k)
save_file(tensors, out / "model-visual.safetensors", metadata={"format": "pt"})

cfg = json.load(open(base / "config.json"))
fcfg = json.load(open(fp8 / "config.json"))
assert cfg.get("vision_config") == fcfg.get("vision_config"), "vision_config differs from the FP8 release"
cfg["language_model_only"] = False
json.dump(cfg, open(out / "config.json", "w"), indent=2)

idx = json.load(open(base / "model.safetensors.index.json"))
for k in vis:
    idx["weight_map"][k] = "model-visual.safetensors"
json.dump(idx, open(out / "model.safetensors.index.json", "w"), indent=2)
print(f"{out}: {len(vis)} visual tensors, {os.path.getsize(out / 'model-visual.safetensors') / 1e9:.2f} GB")
