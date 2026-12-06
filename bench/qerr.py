import sys, torch
sys.path.insert(0, "/root/tune/q4")
import build_unc as B
E = torch.load(B.WORK / "ou_L35_experts.pt")
def minmax(w):
    x = w.float(); s = x.abs().amax(1, keepdim=True) / 127.0
    return torch.round(x / s).clamp(-128, 127).to(torch.int8), s
tot = {"beling": 0.0, "minmax": 0.0, "mse 1/.98": 0.0, "mse .01 grid": 0.0}
ref = 0.0
per_exp_098 = []
for e in range(256):
    w = E[e].float(); ref += w.square().sum().item()
    bq = B.base_tensor(f"{B.P}35.mlp.experts.{e}.down_proj.weight").float()
    bs = B.base_tensor(f"{B.P}35.mlp.experts.{e}.down_proj.weight_scale").float().reshape(-1, 1)
    tot["beling"] += (bq * bs - w).square().sum().item()
    per_exp_098.append(int(((bs * 127 / w.abs().amax(1, keepdim=True)) < 0.99).sum()))
    q, s = minmax(E[e]); tot["minmax"] += (q.float() * s - w).square().sum().item()
    q, s = B.quant(E[e], ((1.0, 0.98), "amax*r/127")); tot["mse 1/.98"] += (q.float() * s - w).square().sum().item()
    q, s = B.quant(E[e], (B.GRIDS["1..0.90 step .01"], "amax*r/127")); tot["mse .01 grid"] += (q.float() * s - w).square().sum().item()
for k, v in tot.items():
    print(f"{k:14s} relative weight error {(v / ref) ** 0.5:.6f}")
import collections
print("channels clipped to 0.98 per expert (Beling86), distribution:", collections.Counter(per_exp_098).most_common(8))
