#!/usr/bin/env python3
"""graft_mtp.py SRC_DIR DST_DIR - put Qwen's updated MTP head (Qwen/Qwen4-35B-A3B @ e45bb95, 2026-12-07) into a copy of
a checkpoint that already carries the MTP head in BF16 under the same names (Beling86 W8A8-INT8).

Only the bytes of the 31 mtp.* tensors are fetched (HTTP range requests, about 1.7 GB). Every shard of SRC that holds
mtp.* tensors is rewritten into DST with those tensors replaced (names, dtypes and shapes must match exactly); all other
files of SRC are symlinked. The index is unchanged."""
import json, os, struct, sys, time, urllib.request

import torch
from safetensors import safe_open
from safetensors.torch import save_file

REPO, REV = "Qwen/Qwen4-35B-A3B", "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
SHARDS = [f"model-{i:05d}-of-00033.safetensors" for i in (31, 32, 33)]
DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
SRC, DST = sys.argv[1], sys.argv[2]


def get(url, a, b):
    for t in range(5):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}", "User-Agent": "python-urllib"})
            data = urllib.request.urlopen(req, timeout=300).read()
            if len(data) == b - a + 1:
                return data
            print(f"short read {len(data)} of {b - a + 1}, retry", flush=True)
        except Exception as e:
            print(f"range {a}-{b} try {t}: {e}", flush=True)
        time.sleep(5 * (t + 1))
    sys.exit("download failed")


# 1. the new MTP tensors
new, t0, nbytes = {}, time.time(), 0
for sh in SHARDS:
    url = f"https://huggingface.co/{REPO}/resolve/{REV}/{sh}"
    hl = struct.unpack("<Q", get(url, 0, 7))[0]
    hdr = json.loads(get(url, 8, 7 + hl))
    for k, v in hdr.items():
        if not k.startswith("mtp."):
            continue
        a, b = v["data_offsets"]
        raw = get(url, 8 + hl + a, 8 + hl + b - 1)
        nbytes += len(raw)
        new[k] = torch.frombuffer(bytearray(raw), dtype=DT[v["dtype"]]).reshape(v["shape"]).clone()
print(f"fetched {len(new)} mtp tensors, {nbytes / 1e9:.2f} GB in {time.time() - t0:.0f} s", flush=True)

# 2. rewrite the shards of SRC that hold mtp tensors
idx = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]
old_mtp = sorted(k for k in idx if k.startswith("mtp."))
assert sorted(new) == old_mtp, f"tensor names differ: {set(new) ^ set(old_mtp)}"
os.makedirs(DST, exist_ok=True)
targets = sorted({idx[k] for k in old_mtp})
changed = 0
for sh in targets:
    src = os.path.realpath(os.path.join(SRC, sh))
    out = {}
    with safe_open(src, "pt") as f:
        meta = f.metadata()
        for k in f.keys():
            t = f.get_tensor(k)
            if k in new:
                assert t.dtype == new[k].dtype and tuple(t.shape) == tuple(new[k].shape), (k, t.dtype, t.shape)
                changed += int(not torch.equal(t, new[k]))
                t = new[k]
            out[k] = t
    tmp = os.path.join(DST, sh + ".tmp")
    save_file(out, tmp, metadata=meta)
    os.replace(tmp, os.path.join(DST, sh))
    print(f"wrote {sh}: {len(out)} tensors", flush=True)
print(f"{changed} of {len(new)} mtp tensors differ from the old head", flush=True)

# 3. everything else as symlinks
for f in os.listdir(SRC):
    if f in targets or f.startswith("."):
        continue
    d = os.path.join(DST, f)
    if not os.path.lexists(d):
        os.symlink(os.path.realpath(os.path.join(SRC, f)), d)
print("GRAFT DONE", flush=True)
