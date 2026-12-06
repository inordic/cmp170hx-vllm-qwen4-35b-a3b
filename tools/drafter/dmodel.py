"""Shared helpers: build the RadixArk DFlash2 drafter as a NeMo Qwen3DFlash2DraftModel and load the target's frozen
embedding + lm_head (both BF16 in our W8A8 checkpoint)."""
import json
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import Qwen3Config
from nemo_automodel.components.speculative.dflash.draft_qwen3_dflash2 import Qwen3DFlash2DraftModel

DRAFT = "/opt/qwen4/models/Qwen4-35B-A3B-Dflash2"
TARGET = "/opt/qwen4/models/Qwen4-35B-A3B-W8A8-INT8"


def build_draft(path=DRAFT, attn="flex_attention", dtype=torch.float32):
    cfg_d = json.load(open(f"{path}/config.json"))
    cfg = Qwen3Config.from_dict(cfg_d)
    cfg.num_target_layers = 40          # RadixArk ships null; NeMo evaluates it eagerly
    cfg.dflash_config = dict(cfg_d["dflash_config"], num_target_layers=40)
    cfg._attn_implementation = attn
    model = Qwen3DFlash2DraftModel(cfg)
    sd = load_file(f"{path}/model.safetensors")
    res = model.load_state_dict(sd, strict=True)
    return model.to(dtype), cfg, res


def target_heads(device="cpu", dtype=torch.bfloat16):
    idx = json.load(open(f"{TARGET}/model.safetensors.index.json"))["weight_map"]
    names = {"embed": next(k for k in idx if k.endswith("embed_tokens.weight") and "mtp" not in k and "visual" not in k),
             "lm_head": "lm_head.weight"}
    out = {}
    for key, name in names.items():
        with safe_open(f"{TARGET}/{idx[name]}", "pt", device="cpu") as f:
            out[key] = f.get_tensor(name)
    v, h = out["embed"].shape
    embed = torch.nn.Embedding(v, h, _weight=out["embed"].to(dtype)).to(device).requires_grad_(False)
    head = torch.nn.Linear(h, v, bias=False).to(device=device, dtype=dtype)
    head.weight.data.copy_(out["lm_head"].to(dtype))
    head.requires_grad_(False)
    return embed, head, names
