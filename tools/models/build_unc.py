#!/usr/bin/env python3
"""build_unc.py: apply OpenUncensored's refusal edit (layers 8-33 residual writers) to the Beling86 W8A8-INT8 build.

Edited tensors are read with HTTP range requests straight from OpenUncensored/Qwen4-35B-A3B-Uncensored (BF16) and
written in Beling86's own format: BF16 where Beling86 keeps BF16, INT8 per-channel symmetric minmax where it quantized.
The quantizer is first checked against an unedited layer (35), whose OU tensors equal Qwen's originals.

Phases (argv[1]): verify | edits | shards | assemble | all
"""
import json, os, re, sys, time, struct, urllib.request
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file, load_file

REPO = "OpenUncensored/Qwen4-35B-A3B-Uncensored"
REV = os.environ.get("OU_REV", "main")
BASE = Path("/opt/qwen4/models/Qwen4-35B-A3B-W8A8-INT8")
VIS = Path("/opt/qwen4/models/Qwen4-35B-A3B-W8A8-INT8-vision")
OUT = Path("/opt/qwen4/models/Qwen4-35B-A3B-W8A8-INT8-unc")
OUTV = Path("/opt/qwen4/models/Qwen4-35B-A3B-W8A8-INT8-unc-vision")
WORK = Path("/opt/qwen4/work/unc")
EDIT_LAYERS = range(8, 34)
BF16_EXPERT_LAYERS = {0, 6, 7, 22}  # Beling86 keeps these layers' experts in BF16 (config "ignore")
P = "model.language_model.layers."
LOG = WORK / "build.log"
DT = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "I8": torch.int8, "F8_E4M3": torch.float8_e4m3fn}


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a") as f:
        f.write(s + "\n")


def url(fn):
    return f"https://huggingface.co/{REPO}/resolve/{REV}/{fn}"


def get_range(fn, a, b, tries=6):  # inclusive range
    for t in range(tries):
        try:
            req = urllib.request.Request(url(fn), headers={"Range": f"bytes={a}-{b}", "User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=300) as r:
                data = r.read()
            if len(data) != b - a + 1:
                raise IOError(f"short read {len(data)} != {b - a + 1}")
            return data
        except Exception as e:
            log(f"  retry {t + 1} {fn} {a}-{b}: {e}")
            time.sleep(3 * (t + 1))
    raise SystemExit(f"download failed {fn}")


_hdr = {}


def header(fn):
    if fn not in _hdr:
        n = struct.unpack("<Q", get_range(fn, 0, 7))[0]
        h = json.loads(get_range(fn, 8, 8 + n - 1))
        h.pop("__metadata__", None)
        _hdr[fn] = (8 + n, h)
    return _hdr[fn]


OU_MAP = None


def ou_tensor(name):
    global OU_MAP
    if OU_MAP is None:
        OU_MAP = json.loads(urllib.request.urlopen(url("model.safetensors.index.json"), timeout=120).read())["weight_map"]
    fn = OU_MAP[name]
    off, h = header(fn)
    m = h[name]
    a, b = m["data_offsets"]
    buf = bytearray()
    CH = 64 << 20
    for s in range(a, b, CH):
        e = min(b, s + CH)
        buf += get_range(fn, off + s, off + e - 1)
    return torch.frombuffer(buf, dtype=DT[m["dtype"]]).reshape(m["shape"]).clone()


BASE_MAP = json.load(open(BASE / "model.safetensors.index.json"))["weight_map"]
_open = {}


def base_tensor(name):
    fn = BASE_MAP[name]
    if fn not in _open:
        _open[fn] = safe_open(BASE / fn, "pt")
    return _open[fn].get_tensor(name)


def writer_names(L):
    """Names of layer L's residual writers in OU (fused experts) and the attention writer present in the base."""
    att = f"{P}{L}.linear_attn.out_proj.weight"
    if att not in BASE_MAP:
        att = f"{P}{L}.self_attn.o_proj.weight"
    return att, f"{P}{L}.mlp.shared_expert.down_proj.weight", f"{P}{L}.mlp.experts.down_proj"


def experts_out_in(t):
    """OU fused experts -> [E, out=2048, in=512]."""
    if t.shape[1] == 2048:
        return t
    if t.shape[2] == 2048:
        return t.transpose(1, 2).contiguous()
    raise SystemExit(f"unexpected fused expert shape {tuple(t.shape)}")


# --- quantizer: Beling86 recipe = int8 symmetric per output channel, fp32 scale = r * amax / 127, with an MSE search
# over clip ratios r (quant_manifest: stat_mode absmax, mse_clip true). Stored scales show only r in {1.0, 0.98}.
def quant(w, variant):
    """w: [out, in] bf16. Returns (int8 [out,in], fp32 scale [out,1])."""
    grid, form = variant
    x = w.float()
    amax = x.abs().amax(dim=1, keepdim=True)
    best_q = best_s = best_e = None
    for r in grid:
        s = (amax * r) / 127.0 if form == "amax*r/127" else (amax / 127.0) * r
        s = torch.where(s == 0, torch.full_like(s, torch.finfo(torch.float32).eps), s)
        q = torch.round(x / s).clamp(-128, 127)
        e = (q * s - x).square().sum(dim=1, keepdim=True)
        if best_e is None:
            best_q, best_s, best_e = q, s, e
        else:
            m = e < best_e
            best_q = torch.where(m, q, best_q); best_s = torch.where(m, s, best_s); best_e = torch.where(m, e, best_e)
    return best_q.to(torch.int8), best_s


GRIDS = {"1/.98": (1.0, 0.98), "1..0.80 step .02": tuple(round(1 - 0.02 * i, 2) for i in range(11)),
         "1..0.90 step .01": tuple(round(1 - 0.01 * i, 2) for i in range(11))}
VARIANTS = [(g, f) for g in GRIDS.values() for f in ("amax*r/127", "amax/127*r")]


def verify():
    L = 35
    att, sh, ex = writer_names(L)
    for n in (att, sh):
        a, b = ou_tensor(n), base_tensor(n)
        log(f"verify L{L} {n.split('layers.')[1]}: shape {tuple(a.shape)} equal={torch.equal(a, b)}")
        if not torch.equal(a, b):
            raise SystemExit("base BF16 tensor differs from OU on an unedited layer")
    cache = WORK / "ou_L35_experts.pt"
    E = torch.load(cache) if cache.exists() else experts_out_in(ou_tensor(ex))
    s_dtype = base_tensor(f"{P}{L}.mlp.experts.0.down_proj.weight_scale").dtype
    log(f"verify L{L} experts: OU {tuple(E.shape)} {E.dtype}; base scale dtype {s_dtype}")
    best = None
    for v in VARIANTS:
        eq_q = eq_s = tot_q = tot_s = 0
        for e in range(0, 256, 4):
            q, s = quant(E[e], v)
            bq = base_tensor(f"{P}{L}.mlp.experts.{e}.down_proj.weight")
            bs = base_tensor(f"{P}{L}.mlp.experts.{e}.down_proj.weight_scale")
            eq_q += (q == bq).sum().item(); tot_q += q.numel()
            eq_s += (s.to(bs.dtype).reshape(bs.shape) == bs).sum().item(); tot_s += bs.numel()
        r = (eq_q / tot_q, eq_s / tot_s)
        log(f"  variant grid={v[0]} form={v[1]}: int8 equal {r[0]:.6%}, scale equal {r[1]:.4%}")
        if best is None or r > best[0]:
            best = (r, v)
    (rq, rs), v = best
    log(f"best variant {v}: int8 {rq:.6%}, scale {rs:.4%}")
    if rq < 0.9999 or rs < 0.999:
        raise SystemExit("quantizer does not reproduce Beling86's experts closely enough; stop")
    json.dump({"grid": list(v[0]), "form": v[1], "int8_equal": rq, "scale_equal": rs},
              open(WORK / "quant_variant.json", "w"))
    return v


def load_variant():
    j = json.load(open(WORK / "quant_variant.json"))
    return (tuple(j["grid"]), j["form"])


def rank_report(new, old, label):
    """The OU edit is W' = (I - 1.5 B B^T) W with rank-2 B, rounded once to BF16. So new - old must be rank 2 plus
    BF16 rounding noise. A base that is not Qwen's original BF16 would leave a large full-rank residual."""
    d = (new.float() - old.float())
    sv = torch.linalg.svdvals(d)
    w = old.float().norm().item()
    rel = d.norm().item() / w
    resid = sv[2:].square().sum().sqrt().item() / w
    log(f"  {label}: rel change {rel:.4f}, rank-2 part {sv[:2].square().sum().sqrt().item() / w:.4f}, residual {resid:.5f}")
    return resid


def edits():
    v = load_variant()
    for L in EDIT_LAYERS:
        outp = WORK / f"edits_L{L}.safetensors"
        if outp.exists():
            continue
        t0 = time.time()
        att, sh, ex = writer_names(L)
        res = {}
        for n in (att, sh):
            a, b = ou_tensor(n), base_tensor(n)
            if a.shape != b.shape or a.dtype != b.dtype:
                raise SystemExit(f"shape/dtype mismatch {n}")
            resid = rank_report(a, b, f"L{L} {n.split('.')[-2]}")
            if resid > 0.005:
                raise SystemExit(f"edit on {n} is not rank 2 vs base: base BF16 differs from Qwen's original?")
            res[n] = a
        raw = ou_tensor(ex)
        bf16 = L in BF16_EXPERT_LAYERS
        worst = 0.0
        if bf16:  # Beling86 keeps this layer's experts fused in BF16, same name and layout as Qwen/OU
            old = base_tensor(ex)
            if old.shape != raw.shape or old.dtype != raw.dtype:
                raise SystemExit(f"fused expert mismatch L{L}: {tuple(raw.shape)}/{raw.dtype} vs {tuple(old.shape)}/{old.dtype}")
            Eo, Eb = experts_out_in(raw), experts_out_in(old)
            for e in (0, 97, 255):
                r = rank_report(Eo[e], Eb[e], f"L{L} expert {e}")
                if r > 0.005:
                    raise SystemExit(f"L{L} expert {e} edit is not rank 2 vs base")
            res[ex] = raw
        E = experts_out_in(raw)
        for e in (range(256) if not bf16 else ()):
            wn = f"{P}{L}.mlp.experts.{e}.down_proj.weight"
            if True:
                q, s = quant(E[e], v)
                bs = base_tensor(wn + "_scale")
                res[wn] = q
                res[wn + "_scale"] = s.to(bs.dtype).reshape(bs.shape)
                if e % 32 == 0:  # sanity: the change vs base should be small and mostly in the edit directions
                    deq_new = q.float() * s.float()
                    deq_old = base_tensor(wn).float() * bs.float().reshape(-1, 1)
                    worst = max(worst, ((deq_new - deq_old).norm() / deq_old.norm()).item())
        if bf16:
            log(f"  L{L} experts kept BF16 (hot layer)")
        else:
            log(f"  L{L} experts INT8 requantized, max rel change vs base (sampled) {worst:.4f}")
        save_file(res, str(outp), metadata={"format": "pt"})
        log(f"L{L} done: {len(res)} tensors in {time.time() - t0:.0f}s")


def shards():
    """Rewrite each affected base shard in place-of-copy: same tensors, same shapes and dtypes, so the byte layout is
    identical and only the replaced tensors' byte ranges change. Low memory."""
    import shutil
    OUT.mkdir(parents=True, exist_ok=True)
    src = {}
    for L in EDIT_LAYERS:
        with safe_open(WORK / f"edits_L{L}.safetensors", "pt") as f:
            for k in f.keys():
                src[k] = WORK / f"edits_L{L}.safetensors"
    log(f"replacement tensors: {len(src)}")
    files = sorted({BASE_MAP[k] for k in src})
    log(f"shards to rewrite: {files}")
    done = 0
    eo = {}
    for fn in files:
        dst = OUT / fn
        keys = [k for k in src if BASE_MAP[k] == fn]
        if dst.exists() and not dst.is_symlink():
            log(f"  {fn} exists, skip"); done += len(keys); continue
        tmp = OUT / (fn + ".tmp")
        shutil.copyfile(BASE / fn, tmp)
        with open(tmp, "r+b") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n)); h.pop("__metadata__", None)
            for k in keys:
                m = h[k]
                if src[k] not in eo:
                    eo[src[k]] = safe_open(src[k], "pt")
                t = eo[src[k]].get_tensor(k).contiguous()
                if list(t.shape) != m["shape"] or DT[m["dtype"]] != t.dtype:
                    raise SystemExit(f"replacement mismatch {k}: {tuple(t.shape)}/{t.dtype} vs {m['shape']}/{m['dtype']}")
                a, b = m["data_offsets"]
                raw = t.flatten().view(torch.uint8).numpy().tobytes()
                if len(raw) != b - a:
                    raise SystemExit(f"byte size mismatch {k}")
                fh.seek(8 + n + a); fh.write(raw); done += 1
        # check: replaced tensors read back equal, and a few untouched ones equal the base
        with safe_open(tmp, "pt") as f, safe_open(BASE / fn, "pt") as g:
            for k in keys[:: max(1, len(keys) // 8)]:
                assert torch.equal(f.get_tensor(k), eo[src[k]].get_tensor(k)), k
            other = [k for k in f.keys() if k not in src]
            for k in other[:: max(1, len(other) // 8)]:
                assert torch.equal(f.get_tensor(k), g.get_tensor(k)), k
        os.replace(tmp, dst)
        log(f"  wrote {fn}: {len(keys)} tensors replaced ({dst.stat().st_size / 1e9:.2f} GB)")
    if done != len(src):
        raise SystemExit(f"replaced {done} of {len(src)} tensors")
    log(f"all {done} replacements written")


def assemble():
    # text-only dir: everything from BASE as links, rewritten shards as files
    for p in BASE.iterdir():
        if p.name in ("__pycache__",):
            continue
        dst = OUT / p.name
        if not dst.exists():
            dst.symlink_to(p)
    # vision dir: same layout as the production -vision dir, shard links repointed where rewritten
    OUTV.mkdir(parents=True, exist_ok=True)
    for p in VIS.iterdir():
        if p.name in ("__pycache__",):
            continue
        dst = OUTV / p.name
        if dst.exists() or dst.is_symlink():
            continue
        if p.is_symlink():
            tgt = Path(os.readlink(p))
            new = OUT / tgt.name
            if tgt.parent == BASE and new.exists() and not new.is_symlink():
                dst.symlink_to(new)
            else:
                dst.symlink_to(tgt)
        else:
            if p.name == "model-visual.safetensors":
                dst.symlink_to(p)
            else:
                dst.write_bytes(p.read_bytes())
    n_new = sum(1 for p in OUTV.iterdir() if p.is_symlink() and Path(os.readlink(p)).parent == OUT)
    log(f"assembled {OUT} and {OUTV}; vision dir links {n_new} rewritten shards")


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    ph = sys.argv[1] if len(sys.argv) > 1 else "all"
    torch.set_num_threads(6)
    if ph in ("verify", "all"):
        verify()
    if ph in ("edits", "all"):
        edits()
    if ph in ("shards", "all"):
        shards()
    if ph in ("assemble", "all"):
        assemble()
    log(f"PHASE {ph} DONE")
