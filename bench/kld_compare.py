#!/usr/bin/env python3
"""kld_compare.py REF OTHER [OTHER...]: token-by-token comparison of kld_probe outputs against REF.
ΔNLL on the actual tokens, top-1 agreement, and an approximate KL(REF||OTHER) over REF's top-10
(missing OTHER entries get OTHER's 10th logprob, which makes the KL a slight underestimate)."""
import json, math, statistics, sys

load = lambda n: json.load(open(f"/root/tune/q4/kld/{n}.json"))
ref_name = sys.argv[1]
ref = load(ref_name)
for other_name in sys.argv[2:]:
    oth = load(other_name)
    kls, d_nll, agree, n = [], [], 0, 0
    for a, b in zip(ref, oth):
        assert a["file"] == b["file"]
        for p, q in zip(a["pos"], b["pos"]):
            if p["a"] != q["a"]:
                continue
            n += 1
            d_nll.append(-q["alp"] + p["alp"])
            pt = {int(k): v for k, v in p["top"].items()}
            qt = {int(k): v for k, v in q["top"].items()}
            if max(pt, key=pt.get) == max(qt, key=qt.get):
                agree += 1
            floor = min(qt.values())
            kls.append(sum(math.exp(lp) * (lp - qt.get(t, floor)) for t, lp in pt.items()))
    kls.sort()
    print(f"{other_name} vs {ref_name}: {n} tokens | mean NLL diff {statistics.mean(d_nll):+.4f} ± {1.96 * statistics.stdev(d_nll) / math.sqrt(len(d_nll)):.4f} | "
          f"top-1 agreement {100 * agree / n:.2f}% | approx KL mean {statistics.mean(kls):.4f} "
          f"median {kls[len(kls) // 2]:.5f} p99 {kls[int(len(kls) * 0.99)]:.3f}")
