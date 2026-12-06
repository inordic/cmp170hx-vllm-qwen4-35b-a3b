#!/usr/bin/env python3
"""Fine-tune the RadixArk DFlash2 drafter on our model's own features (drafter venv, needs the GPU alone).

  train.py --shards DIR[,DIR...] --out DIR [--eval-shards DIR] [--init DIR] [--resume STATE] [--total N] [--steps N]
           [--epochs E] [--lr 2e-5] [--anchors 256] [--accum 8] [--eval-every 200] [--eval-max 150]
           [--eval-only] [--skip-eval0] [--no-save]

Loss and model are NeMo AutoModel's DFlash2 (block CE + candidate-selector CE). Master weights stay fp32 (bf16 autocast),
so small fine-tuning updates are not rounded away. One invocation trains one pass (x epochs) over --shards; a run over
many feature chunks calls it once per chunk with --resume OUT/train_state.pt (fp32 weights, optimizer, LR schedule,
step) and the same --total (optimizer steps of the whole run, which sets the cosine schedule).
Eval set: --eval-shards (a fixed holdout), else --eval-frac of --shards.
Output: OUT/config.json (unchanged drafter config) and OUT/model.safetensors (bf16, the same 81 keys as the RadixArk
checkpoint, loadable by vLLM's dflash method), plus OUT/train_state.pt.
"""
import argparse, glob, json, math, os, random, shutil, sys, time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dmodel import DRAFT, build_draft, target_heads  # noqa: E402
from nemo_automodel.components.speculative.dflash.dflash2_core import DFlash2TrainerModule  # noqa: E402
from nemo_automodel.components.speculative.dflash.core import NoValidAnchorsError  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shards", default="")
ap.add_argument("--eval-shards", default="")
ap.add_argument("--out", default="")
ap.add_argument("--init", default=DRAFT)
ap.add_argument("--resume", default="", help="train_state.pt of an earlier chunk (fp32 weights, optimizer, step)")
ap.add_argument("--total", type=int, default=0, help="optimizer steps of the whole run (LR schedule)")
ap.add_argument("--steps", type=int, default=0, help="stop this invocation after N optimizer steps")
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--anchors", type=int, default=256)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--eval-frac", type=float, default=0.03)
ap.add_argument("--eval-every", type=int, default=200)
ap.add_argument("--eval-max", type=int, default=150)
ap.add_argument("--eval-only", action="store_true")
ap.add_argument("--skip-eval0", action="store_true")
ap.add_argument("--no-save", action="store_true")
ap.add_argument("--keep-best", action="store_true",
                help="write model.safetensors only when the holdout accept_len beats OUT/best.json (else --best-floor); "
                     "train_state.pt (for --resume) is always the latest")
ap.add_argument("--best-floor", type=float, default=-1.0, help="with --keep-best: accept_len a checkpoint must beat")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
torch.manual_seed(args.seed)
dev = torch.device("cuda")


BLOCK = json.load(open(f"{args.init}/config.json"))["dflash_config"]["block_size"]
# A sample with fewer than 16 anchor positions (supervised tokens with a full block after them) gives a draft query of
# fewer than 16 * 8 = 128 tokens; torch then picks the flex *decoding* kernel, which fails with this block mask
# ("Invalid FlexAttention decode kernel options"). Such samples are only very short answers (~0.5%), so they are left out.
MIN_ANCHORS = 16


class Samples:
    """Index over flat shards; loads one sample's tensors on demand (memory-mapped safetensors)."""

    def __init__(self, dirs):
        self.items = []
        self.dropped = 0
        for d in dirs:
            for p in sorted(glob.glob(f"{d}/shard-*.safetensors")):
                with safe_open(p, "pt") as f:
                    off = f.get_tensor("offsets").tolist()
                    lm = f.get_tensor("loss_mask")
                ids = json.load(open(p[:-12] + ".json"))
                for i in range(len(off) - 1):
                    a, b = off[i], off[i + 1]
                    if int((lm[a: a + max(b - a - BLOCK, 0) + 1] > 0).sum()) < MIN_ANCHORS:
                        self.dropped += 1
                        continue
                    self.items.append((p, a, b, ids[i]))
        self.handles = {}

    def get(self, k):
        p, a, b, sid = self.items[k]
        f = self.handles.get(p) or self.handles.setdefault(p, safe_open(p, "pt"))
        return (f.get_slice("input_ids")[a:b], f.get_slice("loss_mask")[a:b].to(torch.long),
                f.get_slice("hidden")[a:b], sid)


train = Samples([d for d in args.shards.split(",") if d])
if args.eval_shards:
    ev = Samples(args.eval_shards.split(","))
    eval_set = [(ev, k) for k in range(len(ev.items))][: args.eval_max]
    train_idx = list(range(len(train.items)))
else:
    order = list(range(len(train.items)))
    random.Random(0).shuffle(order)
    n_eval = max(1, int(len(order) * args.eval_frac))
    eval_set = [(train, k) for k in order[:n_eval][: args.eval_max]]
    train_idx = order[n_eval:]
random.Random(args.seed + len(train_idx)).shuffle(train_idx)
print(f"{len(train_idx)} train samples, {len(eval_set)} eval samples (left out < {MIN_ANCHORS} anchors: train "
      f"{train.dropped}, eval {ev.dropped if args.eval_shards else 0})", flush=True)

draft, cfg, res = build_draft(args.init, attn="flex_attention", dtype=torch.float32)
state = None
if args.resume:
    state = torch.load(args.resume, map_location="cpu", weights_only=False)
    draft.load_state_dict(state["master"], strict=True)
    print(f"resumed fp32 weights + optimizer from {args.resume} at step {state['step']}", flush=True)
draft.to(dev)
embed, head, _ = target_heads(device=dev)
tm = DFlash2TrainerModule(draft, head, embed, mask_token_id=cfg.dflash_config["mask_token_id"],
                          block_size=cfg.dflash_config["block_size"], attention_backend="flex_attention",
                          num_anchors=args.anchors, loss_decay_gamma=4.0, selector_loss_weight=1.0,
                          sliding_window=cfg.sliding_window).to(dev)


def batch(src, k):
    ids, lm, hs, sid = src.get(k)
    return ids[None].to(dev), hs[None].to(dev, torch.bfloat16), lm[None].to(dev), sid


def forward(ids, hs, lm):
    """tm() on one sample; None for a sample that cannot be used (backstop for the MIN_ANCHORS filter)."""
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return tm(ids, hs, lm)
    except NoValidAnchorsError:
        return None
    except Exception as e:  # noqa: BLE001 - only the flex decoding kernel failure is skipped, anything else is raised
        if "FlexAttention" in str(e):
            print(f"skipped a sample of {ids.shape[1]} tokens: FlexAttention kernel error", flush=True)
            return None
        raise


LAST_AL = None


@torch.no_grad()
def evaluate():
    global LAST_AL
    tm.eval()
    tot = {"loss": 0.0, "acc_sum": 0.0, "valid": 0.0, "al_sum": 0.0, "blocks": 0.0, "bal_sum": 0.0, "recall": 0.0}
    n = 0
    for src, k in eval_set:
        ids, hs, lm, _ = batch(src, k)
        m = forward(ids, hs, lm)
        if m is None:
            continue
        n += 1
        tot["loss"] += m.loss.item()
        tot["acc_sum"] += m.correct_tokens.item()
        tot["valid"] += m.valid_tokens.item()
        tot["al_sum"] += m.accept_len_sum.item()
        tot["blocks"] += m.valid_blocks.item()
        tot["bal_sum"] += m.base_accept_len_sum.item()
        tot["recall"] += m.candidate_recall.item()
    tm.train()
    n = max(n, 1)
    LAST_AL = tot["al_sum"] / max(tot["blocks"], 1)
    return (f"loss {tot['loss'] / n:.4f} token acc {tot['acc_sum'] / max(tot['valid'], 1):.4f} "
            f"accept_len (block 8) {tot['al_sum'] / max(tot['blocks'], 1):.3f}; "
            f"backbone accept_len {tot['bal_sum'] / max(tot['blocks'], 1):.3f}, top-k recall {tot['recall'] / n:.3f}")


def save(step):
    if args.no_save:
        return
    os.makedirs(args.out, exist_ok=True)
    sd = draft.state_dict()
    bf = f"{args.out}/best.json"
    write_model = True
    if args.keep_best:
        best = json.load(open(bf))["accept_len"] if os.path.exists(bf) else args.best_floor
        write_model = LAST_AL is not None and LAST_AL > best
    if write_model:
        save_file({k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in sd.items()},
                  f"{args.out}/model.safetensors.tmp", metadata={"format": "pt"})
        os.replace(f"{args.out}/model.safetensors.tmp", f"{args.out}/model.safetensors")
        shutil.copy(f"{DRAFT}/config.json", f"{args.out}/config.json")
        if args.keep_best:
            json.dump({"accept_len": LAST_AL, "step": step}, open(bf + ".tmp", "w"))
            os.replace(bf + ".tmp", bf)
    torch.save({"step": step, "master": {k: v.detach().float().cpu() for k, v in sd.items()},
                "opt": opt.state_dict(), "sched": sched.state_dict()}, f"{args.out}/train_state.pt.tmp")
    os.replace(f"{args.out}/train_state.pt.tmp", f"{args.out}/train_state.pt")
    print(f"saved {args.out} at step {step}: "
          f"{'model + train state (best holdout so far)' if args.keep_best and write_model else 'model + train state' if write_model else 'train state only (holdout not better)'}", flush=True)


start_step = state["step"] if state else 0
if not args.skip_eval0:
    t0 = time.time()
    print(f"EVAL step {start_step}: {evaluate()} [{time.time() - t0:.0f}s]", flush=True)
if args.eval_only:
    sys.exit()

params = [p for p in draft.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
total = args.total or math.ceil(len(train_idx) * args.epochs / args.accum)
warm = max(1, int(0.03 * total))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
step = start_step
if state:
    opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"])
    del state
# Each pass over the shards gets its own shuffle (pass 0 keeps the order above), so a second pass is not a replay.
stream = []
for p in range(math.ceil(args.epochs)):
    o = train_idx[:]
    if p:
        random.Random(args.seed + len(train_idx) + 7919 * p).shuffle(o)
    stream += o
stream = stream[: int(len(train_idx) * args.epochs)]
if args.steps:
    stream = stream[: args.steps * args.accum]
stream = stream[: max(0, total - step) * args.accum]
stream = stream[: len(stream) // args.accum * args.accum]
print(f"training {len(stream) // args.accum} optimizer steps (run step {step} -> {step + len(stream) // args.accum} "
      f"of {total}) x {args.accum} samples, lr {args.lr}, anchors {args.anchors}", flush=True)
tm.train()
run = {"loss": 0.0, "al": 0.0, "n": 0, "tok": 0}
skipped = 0
t0 = time.time()
for i, k in enumerate(stream):
    ids, hs, lm, _ = batch(train, k)
    m = forward(ids, hs, lm)  # None: skip the sample, the optimizer step below still happens
    if m is None:
        skipped += 1
        if skipped > 50:
            raise RuntimeError(f"more than 50 samples could not be used (last at stream position {i})")
    else:
        (m.loss / args.accum).backward()
        run["loss"] += m.loss.item(); run["al"] += m.accept_len.item(); run["n"] += 1; run["tok"] += ids.shape[1]
    if (i + 1) % args.accum:
        continue
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    step += 1
    if step % 20 == 0:
        dt = time.time() - t0
        run["n"] = max(run["n"], 1)
        print(f"step {step}/{total} loss {run['loss'] / run['n']:.4f} accept_len {run['al'] / run['n']:.3f} "
              f"gnorm {gn:.3f} lr {sched.get_last_lr()[0]:.2e} {run['tok'] / dt:,.0f} tok/s "
              f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        run = {"loss": 0.0, "al": 0.0, "n": 0, "tok": 0}; t0 = time.time()
    if step % args.eval_every == 0 and (i + 1) < len(stream):
        print(f"EVAL step {step}: {evaluate()}", flush=True)
        save(step)
if stream:
    print(f"EVAL step {step}: {evaluate()}", flush=True)
    save(step)
print(f"TRAIN DONE step {step}/{total} (skipped {skipped} samples in training)", flush=True)
