import sys, collections, torch
sys.path.insert(0, "/root/tune/q4")
import build_unc as B
from pathlib import Path
L = 35
cache = B.WORK / "ou_L35_experts.pt"
if cache.exists():
    E = torch.load(cache)
else:
    E = B.experts_out_in(B.ou_tensor(f"{B.P}{L}.mlp.experts.down_proj")); torch.save(E, cache)
ratios = collections.Counter()
allr = []
for e in range(256):
    w = E[e].float()
    amax = w.abs().amax(1)
    bs = B.base_tensor(f"{B.P}{L}.mlp.experts.{e}.down_proj.weight_scale").float().reshape(-1)
    r = (bs * 127 / amax)
    allr.append(r)
    for x in r.tolist():
        ratios[round(x, 4)] += 1
r = torch.cat(allr)
print("channels", r.numel(), "ratio min/max", r.min().item(), r.max().item())
print("most common ratios:", ratios.most_common(40))
